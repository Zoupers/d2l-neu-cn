# 进一步阅读（Further Reading）
:label:`sec_transformers-further-reading`

本章所构建的架构共享同一套设计：前置归一化（pre-norm）残差流（residual stream）（:numref:`sec_transformer-block`），因果或双向的多头注意力（multi-head attention）（:numref:`sec_gpt`、:numref:`sec_transformer`），沿注意力头（attention head）、词元（token）或通道（channel）压缩的键值缓存（key–value cache, KV cache）（:numref:`sec_kv-cache`），以及前馈网络（feed-forward network, FFN）层（layer），这些层要么按稠密（dense）方式扩展规模（:numref:`sec_scaling-laws`），要么通过稀疏（sparse）专家（expert）路由来扩展（:numref:`sec_moe`）。本节综述建立在这些基础之上的重要架构变体与研究方向。

## 归一化放置与残差流变体（Normalization Placement and Residual Stream Variants）

前置归一化（在每个子层之前放置 `RMSNorm`，即均方根归一化（root mean square normalization, RMSNorm））是大多数现代 Transformer 的默认选择，因为它保留了一条从输出回到第一层、不被衰减的恒等路径（:numref:`sec_transformer-block`）。然而，在非常深的模型里，或在很长的 FP16/BF16 训练（training）中，未经归一化（normalization）的残差流会沿深度累积很大的激活范数，同时注意力得分（score）的幅度可能向上漂移，直到 softmax 饱和。有两类改进针对这一点（:numref:`fig_norm-taxonomy`）：

![围绕子层 $f$ 放置归一化的四种方式：后置的层归一化（layer normalization, LayerNorm）（post-LN）归一化残差流本身；前置的层归一化（pre-LN）只归一化子层输入；子层后归一化（post-sublayer normalization，OLMo 2）只在加回残差流之前归一化子层输出；Peri-LN（Sandwich-LN，Gemma 3）同时归一化子层输入与子层输出。](../img/mdl-transformers-norm-taxonomy.svg)
:label:`fig_norm-taxonomy`

- **子层输出归一化（Sandwich-LN / Peri-LN）与后置归一化（post-norm）变体。**同时归一化每个子层的输入与输出（$x + \operatorname{Norm}(f(\operatorname{Norm}(x)))$），可以约束每一次残差更新的幅度，同时保持恒等跳跃连接完好；CogView :cite:`Ding.Yang.Hong.ea.2021` 与 Gemma 2/3 :cite:`Gemma.Team.2024,Gemma.Team.2025` 采用了这一模式。OLMo 2 :cite:`OLMo.2025` 则把 RMSNorm 移到每个子层的输出（$x + \operatorname{Norm}(f(x))$），并把它与查询–键归一化（query–key normalization, QK-Norm）结合起来，从而约束残差流的增长，而又不用在相加之后做归一化来门控恒等路径。
- **查询–键归一化。**在计算 $QK^\top / \sqrt{d_h}$ 之前，对每个头的查询（query）与键（key）施加 RMSNorm（:numref:`subsec_qk-norm`），可以借助柯西–施瓦茨（Cauchy–Schwarz）不等式约束 softmax 之前的 logit，而不论残差流如何增长 :cite:`Henry.Dachapally.Pawar.ea.2020,Dehghani.Djolonga.Mustafa.ea.2023`。它是 ViT-22B、Gemma 3、Qwen3 与 OLMo 2 中的标准配置。
- **随深度缩放的后置归一化与软截断 logit。**DeepNorm :cite:`Wang.Ma.Dong.ea.2024` 保留 Post-LN 块，但用一个显式依赖于深度的常数上调其跳跃路径，$\operatorname{Norm}(\alpha x + f(x))$，其中 $\alpha = (2L)^{1/4}$，同时把分支权重（weight）的初始化缩小为 $\beta = (8L)^{-1/4}$。二者都使每次更新相对于流很小，从而把 Post-LN 的 Transformer 稳定到 1,000 层。另一种做法是，Gemma 2 用平滑的 tanh 软截断（$c \tanh(z / c)$）约束注意力 logit 与最终 logit；不过在更新的模型里，查询–键归一化在很大程度上取代了对注意力 logit 的软截断。

## 前馈网络与激活函数（Feed-Forward Networks and Activation Functions）

最初的 Transformer 使用中间宽度为 $d_{\textrm{ff}} = 4d$ 的双矩阵 ReLU 前馈网络 :cite:`Vaswani.Shazeer.Parmar.ea.2017`。GPT-2 与 BERT 用激活函数（activation function）GELU 替换了 ReLU :cite:`Hendrycks.Gimpel.2016`。遵循 :citet:`Shazeer.2020`，几乎所有现代语言模型（language model）都使用门控线性单元 :cite:`Dauphin.Fan.Auli.ea.2017`，要么是 **SwiGLU**（SiLU 门），要么是 **GeGLU**（GELU 门），中间宽度取 $d_{\textrm{ff}} \approx \frac{8}{3}d$，并舍入到 128 或 256 的、对硬件友好的倍数，使得三个投影矩阵（$W_{\textrm{gate}}, W_{\textrm{up}}, W_{\textrm{down}}$）与无门控的 $4d$ 前馈网络在 $8d^2$ 的参数（parameter）和浮点运算（FLOP）预算上相匹配（:numref:`sec_transformer-block`）。在极大的宽度下，**并行的 Transformer 块（Transformer block）**（PaLM :cite:`chowdhery2022palm`，ViT-22B :cite:`Dehghani.Djolonga.Mustafa.ea.2023`）从同一个归一化输入并行地计算注意力与前馈网络（$x + \operatorname{Attn}(\operatorname{Norm}(x)) + \operatorname{FFN}(\operatorname{Norm}(x))$），从而可以把注意力与前馈网络的输入投影融合成一次大的矩阵乘法。

## 长上下文推理与缓存压缩（Long-Context Inference and Cache Compression）

由于解码（decode）受显存带宽限制（:numref:`subsec_kv-cache-prefill-decode`），减少键值缓存的访存量（memory traffic）是高效服务的核心：

- **分组查询注意力（grouped-query attention, GQA）与多头潜变量注意力（multi-head latent attention, MLA）。**多查询注意力（multi-query attention, MQA） :cite:`Shazeer.2019` 与分组查询注意力 :cite:`Ainslie.Lee-Thorp.Jong.ea.2023` 让一组查询头共享键头与值（value）头（:numref:`sec_kv-cache-reduction`）。**多头潜变量注意力**由 DeepSeek-V2 :cite:`DeepSeek-AI.2024` 引入，并保留在 DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` 之中。它推广了低秩键值压缩（:numref:`subsec_kv-cache-low-rank`）：把键与值联合投影到单个缓存在显存中的低维潜向量 $c_t^{\textrm{KV}} \in \mathbb{R}^{d_c}$（$d_c \ll H d_h$），并配上一个解耦的低维旋转位置编码（rotary position embedding, RoPE）键向量，使旋转位置编码在解码期间仍与权重吸收兼容。
- **滑动窗口、注意力下沉（attention sink）与混合栈。**在最近词元的滚动窗口之外还保留最初的提示词元（**StreamingLLM** :cite:`Xiao.Tian.Chen.ea.2024`，:numref:`subsec_kv-cache-sinks`），可以在流式推理（inference）中保持生成质量，因为 softmax 的分母会把多余的概率质量吸收到最初的下沉词元上。若干近期架构把局部滑动窗口注意力（sliding-window attention）层与完整的全局因果注意力层交错排列（Gemma 3 中每五个局部层配一个全局层，gpt-oss 中则逐层交替），或者把注意力层与线性时间的状态空间层或循环（recurrent）层交错排列（:numref:`chap_modern_rnn`）。
- **推测解码（speculative decoding）。**由于并行验证 $m$ 个候选词元的显存带宽成本与解码单个词元几乎相同（:numref:`subsec_kv-cache-prefill-decode`），**推测解码** :cite:`Leviathan.Kalman.Matias.2023,Chen.Borgeaud.Irving.ea.2023` 用一个快速的草稿模型（或接在目标模型上的额外多词元预测头）提出 $m$ 个词元，并在目标模型的一次前向传播中，用一条保持精确目标分布的拒绝采样规则验证它们。

## 编码器、交叉注意力（cross-attention）与视觉骨干（Encoders, Cross-Attention, and Vision Backbones）

- **双向编码器与检索。**尽管因果解码器（decoder）主导着开放式生成，双向编码器（encoder）仍是稠密文本嵌入（embedding）、重排序与词元级分类的主力（:numref:`sec_transformer`）。RoBERTa :cite:`Liu.Ott.Goyal.ea.2019` 与 DeBERTa :cite:`He.Liu.Gao.ea.2021` 改进了 BERT 的掩码语言建模（masked language modeling, MLM）预训练（pretraining）方案，而 ModernBERT :cite:`Warner.Chaffin.Clavie.ea.2024` 把现代的前置归一化、旋转位置编码、SwiGLU 以及不做填充（padding）的 FlashAttention 栈带进了双向编码器。
- **视觉 Transformer（Vision Transformer, ViT）与层次化混合架构。**要在中等数据规模上有效地训练视觉 Transformer，依赖于强的数据增广与正则化（DeiT :cite:`touvron2021training`）、自监督的掩码图像块（patch）预测（MAE :cite:`he2022masked`）或自蒸馏（DINOv2 :cite:`Oquab.Darcet.Moutakanni.ea.2024`），以及二维旋转位置嵌入（positional embedding）。对于需要多尺度特征（feature）图的稠密预测任务（检测、分割），Swin Transformer :cite:`liu2021swin` 把自注意力（self-attention）限制在层次化金字塔之中、经过移位的局部二维窗口内，而 ConvNeXt :cite:`liu2022convnet` 则把 Transformer 块的设计选择搬回纯粹的深度可分离卷积神经网络（convolutional neural network）。

## 缩放定律与混合专家设计（Scaling Laws and Mixture-of-Experts Design）

- **计算最优（compute-optimal）与面向推理的缩放。**:citet:`kaplan2020scaling` 首先建立了语言模型交叉熵（cross-entropy）损失（loss）随模型规模 $N$、数据集（dataset）规模 $D$ 与计算量 $C$ 变化的幂律，即缩放定律（scaling law）。:citet:`hoffmann2022training`（Chinchilla）借助等浮点运算次数（FLOPs）的 IsoFLOP 曲线表明：在预训练计算量固定时，当 $N$ 与 $D$ 按相同比例扩展（$D \approx 20 N$），训练损失达到最小。现代开放权重模型（例如在 15T 词元上训练的 Llama 3 8B，或 Qwen3）故意把较小的模型训练到远远超过 Chinchilla 比例（:numref:`sec_scaling-laws`），以便用训练计算去摊销整个生命周期的推理成本 :cite:`Sardana.Portes.Doubov.ea.2024`。
- **稀疏混合专家（mixture of experts, MoE）。**在 Top-$K$ 带噪门控 :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017`、GShard :cite:`Lepikhin.Lee.Xu.ea.2021` 与 Switch Transformer :cite:`fedus2022switch` 的基础上，现代混合专家模型的差别主要在粒度（:numref:`sec_moe`）：Mixtral 8x7B :cite:`Jiang.Sablayrolles.Roux.ea.2024` 把每个词元路由到 8 个全宽专家中的 2 个，而 Qwen3 :cite:`Yang.Li.Yang.ea.2025` 与 DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` 则从一百多个窄专家中选出 8 个。DeepSeek-V3 还加入一个始终激活的共享专家 :cite:`Dai.Deng.Zhao.ea.2024`，并主要通过动态的、逐专家的路由器（router）偏置（bias）来做负载均衡（load balancing） :cite:`Wang.Gao.Zeng.ea.2024`，只留下非常小的辅助损失（auxiliary loss）。稠密检查点（checkpoint）也可以经由**稀疏升级（sparse upcycling）** :cite:`Komatsuzaki.Puigcerver.Lee-Thorp.ea.2023` 转换成混合专家模型：在继续预训练之前，用已经训练好的稠密前馈网络初始化每一个专家。

[讨论](https://d2l.discourse.group/t/36853)
