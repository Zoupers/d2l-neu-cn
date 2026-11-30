# Transformer
:label:`chap_transformers`

:numref:`chap_attention` 建立了多头注意力（multi-head attention）层（layer）、位置编码（positional encoding），以及能够扩展到长上下文（context）的注意力（attention）变体。然而，注意力本身只是一个词元（token）混合算子：若没有逐词元的非线性变换、残差连接（residual connection）和归一化（normalization），把注意力层堆叠起来并不能得到可训练的深度网络。本章把注意力组装成完整的 **Transformer** 架构 :cite:`Vaswani.Shazeer.Parmar.ea.2017`，并研究它们如何训练（training）、如何提供服务、如何扩展规模。

我们从零开始构建并训练因果（causal）栈。:numref:`sec_transformer-block` 在前置归一化（pre-norm）残差流（residual stream）中，把多头注意力与逐位置前馈网络（feed-forward network, FFN）配对（使用 `RMSNorm`，即均方根归一化（root mean square normalization, RMSNorm），以及 `SwiGLU`），说明为何对残差投影作 $1/\sqrt{2L}$ 的缩放，再加上查询–键归一化（query–key normalization, QK-Norm），能使信号范数与注意力 logit 沿深度保持有界。:numref:`sec_gpt` 把这些因果块堆叠在词元嵌入（embedding）与权重绑定（weight tying）的语言模型（language model）头之间，在 WikiText-103 上对照一个匹配的循环（recurrent）基线（baseline）训练字节级 GPT，加载预训练（pretraining）的 GPT-2 权重（`124M`），以考察温度与 top-$k$ 采样，并提炼出现代开放权重大语言模型（large language model, LLM）所共享的架构配方（:numref:`sec_modern-recipe`）。由于朴素的自回归生成在每一步都重算整个前缀，:numref:`sec_kv-cache` 引入键值缓存（key–value cache, KV cache），在硬件屋顶线（roofline）上对比计算受限的预填充（prefill）与显存带宽受限的解码（decode），并沿注意力头（attention head）数量（分组查询注意力（grouped-query attention, GQA）与多查询注意力（multi-query attention, MQA））、通道（channel）宽度（低秩键值投影）以及序列（sequence）长度（带注意力下沉（attention sink）的滑动窗口）来压缩该缓存。

并非每一项任务都是因果文本生成。:numref:`sec_transformer` 把因果解码器（decoder），与经由掩码语言建模（masked language modeling, MLM）训练的双向编码器（encoder） :cite:`Devlin.Chang.Lee.ea.2018`，以及由交叉注意力（cross-attention）耦合的序列到序列编码器–解码器（encoder–decoder）加以对照，其中包括固定大小的潜变量瓶颈 :cite:`Jaegle.Gimeno.Brock.ea.2021`。:numref:`sec_vision-transformer` 随后把双向编码器直接用于图像，将互不重叠的图像块（patch）投影为词元嵌入 :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`，并把学到的二维位置结构与数据效率，同参数（parameter）量匹配的 ResNet 进行比较。

最后，我们转向规模扩展与条件计算。:numref:`sec_scaling-laws` 统计参数量（$N \approx 12 L d^2$）与训练浮点运算次数（FLOPs）（$C \approx 6 N D$），训练一个由 15 个模型组成的网格，用已发表的 Chinchilla 幂律拟合 :cite:`kaplan2020scaling,hoffmann2022training` 画出等浮点运算（IsoFLOP）曲线与计算最优（compute-optimal）划分，并解释为何终身推理（inference）成本会推动现代预训练走向更小的模型，其训练远远超过 Chinchilla 的每参数词元比。:numref:`sec_moe` 用一组经路由的专家（expert）替换稠密（dense）前馈网络，从而把所存储的参数容量与逐词元浮点运算次数解耦 :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017,fedus2022switch`，并比较辅助损失（auxiliary loss）负载均衡（load balancing）与无损失的路由器（router）偏置（bias）控制 :cite:`Wang.Gao.Zeng.ea.2024`；:numref:`sec_transformers-further-reading` 则综述归一化放置、潜变量注意力与推测解码（speculative decoding）等方面的扩展。

```toc
:maxdepth: 2

transformer-block
gpt
kv-cache
encoders-decoders
vision-transformer
scaling-laws
moe
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §11]{.kicker}

Transformer：从单个块到前沿架构<br>**残差流 · 前置归一化与 SwiGLU · GPT · 键值缓存与屋顶线 · 编码器与视觉 Transformer（Vision Transformer, ViT） · 缩放定律（scaling law） · 混合专家（mixture of experts, MoE）**
:::
:::

::: {.slide title="为何单靠注意力并不够"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **缺少逐词元非线性：**若没有逐位置的前馈网络，堆叠起来的注意力层无法在每个词元向量内部合成层次化的非线性特征。
- **深度不稳定与带宽墙：**深层堆叠需要前置归一化残差流，而生成时要把全部 $12 L d^2$ 的块权重以及键值缓存从高带宽显存（high-bandwidth memory, HBM）中流出。
:::

::: {.col .fig .big}
@fig:ch11-tf-why-block
:::
:::
:::

::: {.slide title="第 §{num:chap_transformers} 章的四个架构支柱"}
[架构路线图]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 构建与训练（§§{sec_transformer-block}–§{num:sec_gpt}）：**前置归一化、`RMSNorm`、`QK-Norm`、$1/\sqrt{2L}$ 缩放、`SwiGLU`，以及仅解码器的 GPT 预训练。
- **2. 服务与压缩（§{sec_kv-cache}）：**键值缓存、屋顶线分析、分组查询注意力、低秩多头潜变量注意力（multi-head latent attention, MLA），以及注意力下沉。
- **3. 重接与扩展（§§{sec_transformer}–§{num:sec_moe}）：**编码器、交叉注意力、视觉 Transformer 的图像块、Chinchilla 缩放定律，以及稀疏（sparse）混合专家。
:::

::: {.col .fig .big}
@fig:ch11-tf-four-pillars
:::
:::
:::

::: {.slide title="贯穿第 §{num:chap_transformers} 章的具体单 GPU 基准"}
[运行示例]{.kicker}

::: {.cols .vc}
::: {.col}
- 本章每一种架构机制，都在可复现的模型上得到验证；这些模型能在单块 GPU 上于数分钟内完成训练或性能剖析：
- **端到端（end-to-end）验证：**从 32 层的初始化审计与字节级 WikiText-103 预训练，到 RTX 4090 上的屋顶线剖析、15 个模型的缩放网格，以及 8 个专家的混合专家路由。
:::

::: {.col .fig .big}
@fig:ch11-tf-benchmarks
:::
:::
:::

::: {.slide title="从 2017 年的 Transformer 到现代配方"}
[现代配方]{.kicker}

::: {.cols .vc}
::: {.col}
- 本章的每个模型都是同一个参数化构造器的实例，其默认值与前沿开放权重的大语言模型一致（`RMSNorm`、`RoPE`（旋转位置编码（rotary position embedding, RoPE））、`SwiGLU`、分组查询注意力/多头潜变量注意力、混合专家）。
- **下一节（§{sec_transformer-block} Transformer 块（Transformer block））：**前置归一化的放置、`RMSNorm`、`QK-Norm` 与 `SwiGLU` 如何防止词元坍缩，并让梯度（gradient）在整个深度上保持良好行为。
:::

::: {.col .fig .big}
@fig:ch11-tf-modern-recipe
:::
:::
:::
