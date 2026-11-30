# 注意力（Attention）
:label:`chap_attention`

:numref:`chap_rnn` 的循环神经网络（recurrent neural network, RNN）一次读取序列（sequence）中的一个词元（token），并把已经看到的一切压缩进一个固定大小的隐藏状态（hidden state）。如果长文档临近末尾的一次预测依赖于第一段中的某个细节，循环神经网络就必须在还不知道会用到该细节之前，早就把它写入隐藏状态。与其把历史压缩进单一向量，网络能否在每个位置保留一个表示，并且只检索当前预测所需要的内容？

注意力正是在做这件事。每次查找时，表示当前位置所寻求内容的查询（query）向量，会与每个候选位置上的键（key）向量计算得分（score）。softmax 把这些得分转换成和为 1 的非负注意力权重（attention weight），该层（layer）返回存储在这些位置上的值（value）向量的加权平均。由于加权平均是光滑的，梯度下降（gradient descent）可以端到端（end-to-end）地训练产生查询、键和值的投影。并行运行若干次这样的查找，就得到多头注意力（multi-head attention）。注意力最初为神经机器翻译而引入，使解码器（decoder）能够直接查阅每一个源语言词 :cite:`Bahdanau.Cho.Bengio.2014`，后来成为 Transformer 中唯一的位置混合运算 :cite:`Vaswani.Shazeer.Parmar.ea.2017`。

用全对查找取代循环，会带来三个新的挑战：

1. **顺序盲（order blindness）：**加权和对其输入的置换不变，因此必须显式注入位置信息。
2. **二次增长：**对 $n$ 个词元的所有配对计算得分，需要 $O(n^2)$ 的运算和内存，这既推动了 IO 感知的精确计算核（kernel），也推动了次二次近似。
3. **机制解释：**注意力权重显示一个注意力头（attention head）*在何处*读取，而不是它跨层所计算的*是什么*函数。

前三节构造这一层：可微的键值查找（:numref:`sec_queries-keys-values`）、缩放点积（dot-product）得分与布尔掩码（mask）（:numref:`sec_attention-scoring-functions`），以及多头自注意力（self-attention）（:numref:`sec_multihead-attention`）。:numref:`sec_positional-information` 通过绝对位置编码（positional encoding）、旋转位置编码（rotary position embedding, RoPE），以及相对位置（relative position）上的线性偏置注意力（Attention with Linear Biases, ALiBi）来处理序列顺序。接下来的两节处理计算规模：:numref:`sec_attention-at-scale` 推导分块的在线 softmax（online softmax）计算核（FlashAttention），以避免物化 $n \times n$ 的得分矩阵；:numref:`sec_windowed-linear-attention` 考察滑动窗口注意力（sliding-window attention）与线性注意力（linear attention）变体。最后，:numref:`sec_what-attention-computes` 经由残差流（residual stream）、QK 回路（QK circuit）/ OV 回路（OV circuit）分解以及两层归纳头（induction head）来分析训练得到的注意力回路，:numref:`sec_attention-further-reading` 则综述各种扩展与原始文献。

直接前往 :numref:`chap_transformers` 的读者，只需要前四节以及 :numref:`sec_what-attention-computes` 开头的残差流表述；关于计算代价的各节可以与 :numref:`sec_kv-cache` 和 :numref:`chap_modern_rnn` 一起阅读。

```toc
:maxdepth: 2

queries-keys-values
attention-scoring
multihead-attention
positional-information
attention-at-scale
windowed-linear-attention
what-attention-computes
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §10]{.kicker}

注意力机制（attention mechanism）：可微的基于内容的检索<br>**查询、键与值 · 缩放点积 · 多头注意力与分组查询注意力（grouped-query attention, GQA） · RoPE 与 ALiBi · FlashAttention · 线性注意力 · 回路**
:::
:::

::: {.slide title="从固定大小的状态瓶颈到直接查找"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **循环瓶颈：**宽度为 $d = 768$ 的模型（GPT-2 small）在读取 $n = 1{,}024$ 个词元时，把 $1{,}024 \times 768 \approx 786{,}000$ 个历史数值挤进 $768$ 个浮点数，并穿过一条 $O(n)$ 步的梯度（gradient）链。
- **基于内容的检索：**在每个位置保留一个表示，并按需检索相关的上下文（context）。
- **可微的软查找：**用所存值的 softmax 加权平均取代不连续的数据库匹配，从而可以通过反向传播（backpropagation）端到端地训练。
:::

::: {.col .fig .big}
@fig:ch10-attn-rnn-vs-lookup
:::
:::
:::

::: {.slide title="核心原语：查询、键和值"}
[核心机制]{.kicker}

::: {.cols .vc}
::: {.col}
- **三种不同的角色：**每次查找把一个**查询** $\mathbf{q} \in \mathbb{R}^d$（当前位置所寻求的内容）与 $m$ 个**键** $\mathbf{k}_i \in \mathbb{R}^d$（每个候选位置所提供的内容）相比较。
- **值的凸组合（convex combination）：**相容性得分 $a(\mathbf{q}, \mathbf{k}_i)$ 经过 softmax，形成和为 $1$ 的非负权重 $\alpha_i$：
  $$\textrm{Attention}(\mathbf{q}, \mathcal{D}) = \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i$$
- **并行的头：**一次查找构成一个注意力**头**；并排运行 $H$ 个头，使一个词元能够一次检索多个对象。
:::

::: {.col .fig}
![软查找将查询与各键打分，并返回各值的凸组合。](../img/mdl-attention-soft-lookup.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="全对查找带来的三个挑战"}
[架构权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 顺序盲：**加权和 $\sum_i \alpha_i \mathbf{v}_i$ 对置换不变，并且忽略词序，因此需要绝对位置表、**RoPE** 或 **ALiBi**（**§{sec_positional-information}**）。
- **2. 二次代价：**对 $n$ 个词元的所有配对打分，花费 $\Theta(n^2 d)$ 次浮点运算次数（FLOPs）和 $O(n^2)$ 的朴素内存（$n=128\text{K}$ 时为 $64\text{ GiB}$），因而催生 **FlashAttention**（**§{sec_attention-at-scale}**）、窗口以及**线性注意力**（**§{sec_windowed-linear-attention}**）。
- **3. 机制不透明：**注意力权重显示头*看向何处*，而不是它经由 **QK/OV 回路**在残差流上所计算的*是什么*函数（**§{sec_what-attention-computes}**）。
:::

::: {.col .fig .big}
@fig:ch10-attn-three-challenges
:::
:::
:::

::: {.slide title="第 §{num:chap_attention} 章的架构与路线图"}
[本章路线图]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 1 部分：构建这一层（§§{sec_queries-keys-values}–§{num:sec_multihead-attention}）：**软键值查找、Nadaraya–Watson 核（kernel）池化、$1/\sqrt{d}$ 的缩放点积得分、布尔掩码代数，以及多头注意力与分组查询注意力。
- **第 2 部分：序列顺序（§{sec_positional-information}）：**置换等变性（permutation equivariance）、正弦位置编码（sinusoidal encoding）的旋转、**RoPE**、**ALiBi**，以及零样本上下文扩展。
- **第 3 与第 4 部分：规模与回路（§§{sec_attention-at-scale}–§{num:sec_what-attention-computes}）：**分块在线 softmax（**FlashAttention**）、滑动窗口、线性注意力递推，以及两层**归纳头**。
:::

::: {.col .fig .big}
@fig:ch10-attn-roadmap
:::
:::
:::

::: {.slide title="可运行基准与学习指南"}
[教学主线]{.kicker}

每一节都在一个可执行基准上检验其论断，并在一个参考的 GPT-2 small 头（$d = 768, H = 12, d_h = 64$）上精确统计浮点运算次数与字节数：

| 节 | 可执行基准 / 模型 | 关键定量结论 |
| :--- | :--- | :--- |
| **§{sec_queries-keys-values}–§{num:sec_attention-scoring-functions}** | Nadaraya–Watson 一维回归；`ToyAligner` 置换任务 | 带宽（bandwidth） $\sigma$ 与 $1/\sqrt{d}$ 充当 softmax 的温度，防止梯度饱和 |
| **§{sec_multihead-attention}** | *“Alice 把书给了 Bob”*；高斯 **copy-both**（两者都复制）任务 | 一个头的相对均方误差（mean squared error）为 $\ge 1/2$；两个头在相同的 $4d^2$ 个参数（parameter）下达到 $\sim 10^{-7}$ |
| **§{sec_positional-information}** | WikiText-103 字节上的 `TinyCharLM`（$n = 128$ $\to$ $512$） | RoPE 给出最低的范围内困惑度（perplexity）（$7.3$）；慢速对插值修复 $4\times$ 的上下文 |
| **§{sec_attention-at-scale}–§{num:sec_windowed-linear-attention}** | 分块在线 softmax；融合的 Flash/FlexAttention，直至 $n = 32\text{K}$ | 在线 softmax 把内存从 $O(n^2)$ 降到 $O(n)$；窗口 $w = 128$ 带来 $> 30\times$ 的加速 |
| **§{sec_what-attention-computes}** | 变周期重复随机模式上的 `TinyCharLM` | 两个块学会上下文中的归纳（准确率（accuracy） $\sim 90\%$）；一个块停滞在 $\sim 10\%$ |

::: {.d2l-note}
**通往第 §{num:chap_transformers} 章（Transformers）的快速路径：**阅读 **§{sec_queries-keys-values}–§{num:sec_positional-information}** 以及 **§{sec_what-attention-computes}** 开头的残差流部分；把 **§{sec_attention-at-scale}–§{num:sec_windowed-linear-attention}** 与键值缓存（key–value cache, KV cache）和现代循环神经网络放在一起学习。
:::
:::
