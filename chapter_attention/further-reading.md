# 延伸阅读（Further Reading）
:label:`sec_attention-further-reading`

前面各节为每个层（layer）组件给出了一种有代表性的设计：softmax 查找（:numref:`sec_queries-keys-values`）、缩放点积（dot-product）得分与掩码（mask）（:numref:`sec_attention-scoring-functions`）、多头注意力（multi-head attention）与分组查询注意力（grouped-query attention, GQA）形式的自注意力（self-attention）（:numref:`sec_multihead-attention`）、位置编码（positional encoding）（:numref:`sec_positional-information`）、分块的在线 softmax（online softmax）（:numref:`sec_attention-at-scale`）、滑动窗口注意力（sliding-window attention）与线性注意力（linear attention）（:numref:`sec_windowed-linear-attention`），以及机制回路（:numref:`sec_what-attention-computes`）。本节综述密切相关的变体、现代开放权重（weight）模型里的架构细化，以及原始文献。

## 查找及其归一化（The Lookup and Its Normalization）

### 作为联想记忆的注意力（Attention as Associative Memory）

:citet:`Ramsauer.Schafl.Lehner.ea.2021` 把 softmax 注意力（attention）与经典的联想记忆联系起来，表明 softmax 注意力的一步对应于连续*现代 Hopfield 网络*的一次更新，其所存储的模式就是键（key）/值（value）行。逆温度（核（kernel）回归里的 $1/\sigma^2$，点积注意力里的 $1/\sqrt{d}$）决定不动点是个别已存储模式（逆温度高）还是多个模式上的亚稳态平均（逆温度低）。借助这一视角，他们观察到，在 BERT 这类预训练（pretraining）编码器（encoder）中，较早的层主要处在宽平均区间，而较深的层处在尖锐检索区间。自适应的核带宽（bandwidth） :cite:`Silverman86` 对应于随查询（query）或注意力头（attention head）变化的 softmax 温度。

### 单调对齐（Monotone Alignment）

在 :citet:`Bahdanau.Cho.Bengio.2014` 为机器翻译引入无约束的、基于内容的对齐的前一年，:citet:`Graves.2013` 为手写合成引入了一种可微的*单调*、基于位置的注意力机制（attention mechanism），把一组高斯窗口的混合参数化，使其均值位置随每一笔单调前进：这一归纳偏置适用于语音和手写（:cite:`rabiner1993fundamentals`），但对于翻译中的词序颠倒则过于受限（:numref:`subsec_learned-alignment`）。

### 不必和为 1 的权重（Weights That Need Not Sum to One）
:label:`subsec_attention-fr-sinks`

因为 softmax 的一行必须和为 1，没有相关键的查询常常把概率质量倒在起始词元（token）上，这就是 :numref:`subsec_cross-attention-alignment` 与 :numref:`sec_what-attention-computes` 里的*注意力汇聚*（attention sink）（另见 :numref:`subsec_kv-cache-sinks`）。:citet:`Sun.Chen.Kolter.ea.2024` 把注意力汇聚与残差流（residual stream）中充当隐式偏置（bias）项的巨大离群激活联系起来，而 :citet:`Barbero.Arroyo.Gu.ea.2025` 认为，注意力汇聚通过提供一个空操作目标，防止深度长上下文（context）Transformer 里的表示坍缩。

若干近期设计放宽了和为 1 的约束，使注意力头可以在没有输入词元充当注意力汇聚的情况下空转：

* **sigmoid 注意力** :cite:`Ramapuram.Danieli.Dhekane.ea.2025` 用逐元素的 logistic sigmoid 取代按行的 softmax，并平移 $-\log n$，把权重初始化在 $1/(n + 1)$ 附近。
* **门控注意力** :cite:`Qiu.Wang.Zheng.ea.2025`，用于 Qwen3-Next :cite:`Qwen.Team.2025`，把每个头的 softmax 输出乘以一个依赖于输入的 sigmoid 门。
* **可学习的汇聚 logit**，用于 `gpt-oss` :cite:`OpenAI.2025`，向 softmax 的分母追加一个可训练的虚拟键得分（score），而没有配套的值向量。
* **差分注意力** :cite:`Ye.Dong.Xia.ea.2025` 在每个头里把两个 softmax 分布相减，以抵消无关键上的共模背景权重。

## 自注意力与头（Self-Attention and Heads）

### 起源与头的冗余（Origins and Head Redundancy）

自注意力从*内部注意力*（intra-attention）递推 :cite:`Cheng.Dong.Lapata.2016`、用于自然语言推断的无循环可分解注意力 :cite:`Parikh.Tackstrom.Das.ea.2016`，以及带多样性惩罚的多行句子嵌入（embedding） :cite:`Lin.Feng.Santos.ea.2017` 演化而来，此后 :citet:`Vaswani.Shazeer.Parmar.ea.2017` 在 Transformer 中统一了经过投影的多头自注意力。

虽然多个头对于克服单一混合瓶颈是必不可少的（:numref:`subsec_one-mixture-bottleneck`），训练好的模型在测试时往往表现出相当大的头冗余：:citet:`Michel.Levy.Neubig.2019` 与 :citet:`Voita.Talbot.Moiseev.ea.2019` 表明，BERT 和神经机器翻译（NMT）模型里很大一部分头可以事后剪枝，而性能几乎不下降，留下位置头、句法头和稀有词头这一核心。在现代架构中，参数（parameter）与缓存的效率在训练（training）之前就通过分组查询注意力实现（:numref:`subsec_kv-head-sharing`，:numref:`sec_kv-cache-reduction`）。

## 位置（Positions）

### 学习得到的相对位置（Learned Relative Positions）

在旋转位置编码（rotary position embedding, RoPE）之前，相对位置（relative position）偏移是经由可训练的逐偏移键嵌入 :cite:`shaw2018self`、Music Transformer 里斜向索引的相对 logit :cite:`huang2018music`，或 T5 里对数距离桶上的标量偏置 :cite:`raffel2020exploring` 注入的。线性偏置注意力（Attention with Linear Biases, ALiBi）用固定的线性斜率取代了学习得到的桶，而 RoPE 通过无参数的坐标旋转，使得分精确地只依赖于偏移。

### 训练模型中的 RoPE（RoPE in Trained Models）
:label:`subsec_attention-fr-rope`

开放权重模型逐步提高 RoPE 的基频 $b$，以支持更长的上下文：从 Llama 2 里的 $b = 10^4$，到 Llama 2 Long :cite:`Xiong.Liu.Molybog.ea.2024` 和 Llama 3 :cite:`Grattafiori.Dubey.Jauhri.ea.2024` 里的 $5 \times 10^5$，以及 Gemma 3 全局层里的 $10^6$ :cite:`Gemma.Team.2025`。增大 $b$ 会把更多坐标对移入慢区间，其波长超过训练窗口（:numref:`subsec_pos-context-extension`）。:citet:`Barbero.Vitvitskyi.Perivolaropoulos.ea.2025` 表明，训练好的模型把高频 RoPE 对用于位置头（例如前一个词元的头），把低频对用作几乎与位置无关的语义通道（channel），这促成了 *p-RoPE*：它把最低频率完全置零，使语义通道在极端距离上不会漂移。对于超出 YaRN :cite:`Peng.Quesnelle.Fan.ea.2024` 的训练后上下文扩展，*LongRoPE* :cite:`Ding.Zhang.Zhang.ea.2024` 通过对每个维度的缩放因子做进化搜索，把上下文窗口扩展到至多 2M 个词元。

### 长度泛化（generalization）与长上下文的利用（Length Generalization and Long-Context Utilization）

:citet:`Chi.Fan.Rudnicky.ea.2023` 分析了 ALiBi 的有效感受野（receptive field），印证了我们在 :numref:`subsec_pos-experiment` 中的发现：平坦的困惑度（perplexity）外推反映的是局部开窗，而不是长程检索。对于没有位置编码的因果模型（NoPE，:cite:`Haviv.Ram.Press.ea.2022`），:citet:`Wang.Ji.Wu.ea.2024` 表明注意力熵随序列（sequence）长度增长，并且可以用逐头的温度缩放来抵消，这一机制在 Llama 4 的 NoPE 全局层中于推理（inference）时被使用 :cite:`Meta.2025`。最后，长文档上较低的总体困惑度并不能保证在整个窗口上都能有效检索：:citet:`Liu.Lin.Hewitt.ea.2024` 展示了*“迷失在中间”*现象，即当相关事实出现在长上下文的中部、而不是靠近开头或结尾时，准确率（accuracy）会显著下降[（见 :numref:`sec_lm_long_context`）]{.content-visible when-profile="staging"}。

## 代价（Cost）

### 早期的线性复杂度近似（Early Linear-Complexity Approximations）

在 FlashAttention 之前，许多架构近似 $n \times n$ 的注意力矩阵：*Performer* :cite:`Choromanski.Likhosherstov.Dohan.ea.2021` 用正的正交随机特征（feature）来近似指数核；*Linformer* :cite:`Wang.Li.Khabsa.ea.2020` 采用低秩的序列投影；*Reformer* :cite:`Kitaev.Kaiser.Levskaya.2020` 使用局部敏感哈希；*Longformer* :cite:`beltagy2020longformer` 与 *Sparse Transformer* :cite:`child2019generating` 把局部窗口与跨步（stride）词元或全局词元结合起来（:citet:`Tay.Dehghani.Bahri.ea.2020` 作了综述）。

### 已发布模型中的窗口与按内容自适应的稀疏性（Windows and Content-Adaptive Sparsity in Released Models）

尽管 Mistral 7B :cite:`Jiang.Sablayrolles.Mensch.ea.2023` 在每一层都使用了滑动窗口（后来在 :cite:`Mistral.AI.2023` 中被去掉），后续架构把局部窗口与周期性的全局层交错：Gemma 2 中为 1:1 :cite:`Gemma.Team.2024`，Gemma 3 中为 5:1（$w = 1{,}024$，:cite:`Gemma.Team.2025`），`gpt-oss` 中为 1:1 且 $w = 128$ :cite:`OpenAI.2025`，Llama 4 中则是分块局部层与 NoPE 全局层配对 :cite:`Meta.2025`。

在固定的位置窗口之外，与硬件对齐的*基于内容的稀疏（sparse）注意力*已经出现，用于长上下文的训练与解码（decode）[（:numref:`sec_lm_sparse_attention`）]{.content-visible when-profile="staging"}，包括*原生稀疏注意力*（Native Sparse Attention，NSA，:cite:`Yuan.Gao.Dai.ea.2025`）、*块注意力混合*（Mixture of Block Attention，MoBA，:cite:`Lu.Jiang.Liu.ea.2025`），以及 *DeepSeek 稀疏注意力* :cite:`Liu.Mei.Lin.ea.2025`。

### FlashAttention-2、FlashAttention-3 与 FlexAttention（FlashAttention-2, FlashAttention-3, and FlexAttention）

继 FlashAttention :cite:`Dao.Fu.Ermon.ea.2022` 之后，*FlashAttention-2* :cite:`Dao.2024` 沿查询序列维度并行，并把归一化（normalization）推迟到键循环的末尾。在 Hopper GPU 上，*FlashAttention-3* :cite:`Shah.Bikshandi.Zhang.ea.2024` 把异步 Tensor Core 矩阵乘法与按 warp 专门化的 softmax 指数运算重叠，并通过非相干的正交预旋转支持 FP8。*FlexAttention* :cite:`Dong.Feng.Guessous.ea.2025` 把任意的得分修改闭包和块掩码编译成融合的 Triton 计算核（kernel），而并行的键值缓存（key–value cache, KV cache）解码计算核[（:numref:`sec_lm_decode_kernels`）]{.content-visible when-profile="staging"}拆分键轴，并通过在线 softmax 归约部分状态 $(m_B, s_B, \mathbf{o}_B)$。

### 门控递推与混合架构（Gated Recurrences and Hybrids）
:label:`subsec_attention-fr-gated`

现代线性注意力的后继者，通过 :numref:`chap_modern_rnn` 中所讲授的两项升级来应对内存容量：（1）依赖于数据的遗忘门（*门控线性注意力*，:cite:`Yang.Wang.Shen.ea.2024`，:numref:`sec_matrix-state`）；（2）带纠错的 delta 更新（*DeltaNet*，:cite:`Schlag.Irie.Schmidhuber.2021,Yang.Wang.Zhang.ea.2024`，以及 *Gated DeltaNet*，:cite:`Yang.Kautz.Hatamizadeh.2024`，:numref:`sec_deltanet`）。生产架构把这些循环层与周期性的完整 softmax 注意力层结合起来（通常是每 4 层到每 8 层中有 1 层），以保持精确的联想回忆 :cite:`Qwen.Team.2025,Kimi.Team.2025b,MiniMax.2025`（:numref:`sec_hybrids`）。

## 大模型中的回路（Circuits in Large Models）

### 激活修补、叠加与解释（Activation Patching, Superposition, and Explanation）

为了超越零值消融与均值消融（ablation）（:numref:`subsec_head-ablation`），*激活修补*把一次干净运行中的激活代入一次被破坏的运行，以分离因果通路 :cite:`Meng.Bau.Andonian.ea.2022,Wang.Variengien.Conmy.ea.2023`，并可通过 ACDC :cite:`Conmy.MavorParker.Lynch.ea.2023` 或一阶*归因修补*来自动化 :cite:`Nanda.2023,Kramar.Lieberum.Shah.ea.2024,Zhang.Nanda.2024,Heimersheim.Nanda.2024`。当特征数目超过残差流的维度时（*叠加*，:cite:`Elhage.Hume.Olsson.ea.2022`），*稀疏自编码器*和归因图把多义方向拆成单义特征[（:numref:`sec_lm_interpretability`）]{.content-visible when-profile="staging"} :cite:`Bricken.Templeton.Batson.ea.2023,Cunningham.Ewart.Riggs.ea.2024,Ameisen.Lindsey.Pearce.ea.2025`。这些干预工具也化解了 :citet:`Jain.Wallace.2019` 与 :citet:`Wiegreffe.Pinter.2019` 之间、关于注意力权重（attention weight）是否构成忠实解释的经典争论。

### 作为算法的上下文学习（In-Context Learning as an Algorithm）

与归纳头（induction head）的复制 :cite:`Olsson.Elhage.Nanda.ea.2022` 一道，在上下文学习（in-context learning）的回归族上训练的 Transformer 可以在前向传播中直接实现梯度下降（gradient descent）、岭回归和最小二乘求解器 :cite:`Garg.Tsipras.Liang.ea.2022,Oswald.Niklasson.Randazzo.ea.2023,Akyurek.Schuurmans.Andreas.ea.2023`，不过一般的文本预训练在多大程度上会诱导出隐式的梯度下降，仍有争议 :cite:`Shen.Mishra.Khashabi.2024`。

## 推荐资源（Recommended Resources）

* **可视化入门：**3Blue1Brown，[*《Transformer 中的注意力，逐步讲解》（Attention in Transformers, Step-by-Step）*](https://www.3blue1brown.com/lessons/attention)（2024）；Jay Alammar，[*《图解 Transformer》（The Illustrated Transformer）*](https://jalammar.github.io/illustrated-transformer/)（2018）；Peter Bloem，[*《从零实现 Transformer》（Transformers from Scratch）*](https://peterbloem.nl/blog/transformers)（2019）；Lilian Weng，[*《Transformer 家族 2.0》（The Transformer Family Version 2.0）*](https://lilianweng.github.io/posts/2023-01-27-the-transformer-family-v2/)（2023）。
* **基础文献与回路专著：**Elhage 等人，[*《Transformer 回路的数学框架》（A Mathematical Framework for Transformer Circuits）*](https://transformer-circuits.pub/2021/framework/index.html)（2021）；Olsson 等人，[*《上下文学习与归纳头》（In-Context Learning and Induction Heads）*](https://transformer-circuits.pub/2022/in-context-learning-and-induction-heads/index.html)（2022）；Weiss、Goldberg 与 Yahav，[*《像 Transformer 一样思考》（Thinking Like Transformers）*](https://arxiv.org/abs/2106.06981)（2021），以及 Sasha Rush 的配套 [*《Transformer 谜题》（Transformer Puzzles）*](https://github.com/srush/Transformer-Puzzles)。

[讨论](https://d2l.discourse.group/t/36852)
