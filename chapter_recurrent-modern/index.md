# 状态空间模型（State Space Models）
:label:`chap_modern_rnn`

:numref:`chap_rnn` 的循环网络（recurrent network）一个词元（token）接一个词元地读入文本，并把读过的内容放进一个固定大小的*状态*（state）。因此，生成第一百万个词元的代价与生成第十个相同。:numref:`chap_transformers` 的 Transformer 则把每个词元都留着：回答关于一份长报告的问题，就要为报告的每个词元持有一个键（key）和一个值（value）（:numref:`sec_kv-cache`），于是内存（memory）和每个词元的计算量都随上下文（context）长度增长。然而在 :numref:`sec_gpt` 里，一个与我们的 GPT 同样大的普通循环网络，在上下文的前几个字节之后就落后了，而且再也没有追上来。更好的循环网络能不能补上这个差距？注意力（attention）不断增长的代价，又从多长开始变得要紧？

路上有两个障碍。经典循环网络非线性（nonlinear）地更新状态，迫使训练（training）一步一步进行，GPU 的大部分因此闲置。固定大小的状态又必须遗忘，所以它得选择留下什么。答案来自三个方向：1990 年代的门（gate） :cite:`Hochreiter.Schmidhuber.1997,Gers.Schmidhuber.Cummins.2000`，控制论（control theory）里的线性动力系统（linear dynamical system） :cite:`Kalman.1960`，作为可训练的层（layer）被带进深度学习（deep learning） :cite:`Gu.Dao.Ermon.ea.2020,Gu.Goel.Re.2022`，以及不用 softmax 的注意力 :cite:`Katharopoulos.Vyas.Pappas.ea.2020`。它们会合在能够并行（parallel）训练、并计算一种线性注意力（linear attention）的循环层里。本章的每一个循环层都有一个状态、一个把每个词元折进去的*更新*（update），以及一个算出输出的*读出*（readout）。控制工程师把这样的系统称为*状态空间模型*（state space model）；章名在这个宽泛的意义上使用这个名字，而 :numref:`sec_ssm` 则在连续时间（continuous time）线性系统这一狭义上使用它。

我们从门开始——门让网络学会留下什么——也从 2014 年的编码器–解码器（encoder–decoder）开始，它那单个状态向量（vector）造成一个我们可以测量的瓶颈（bottleneck）。随后三处改动使状态变得又快、又有选择性（selective）：一种可以在所有位置上并行求值、并拿来与注意力比时间的线性更新（:numref:`subsec_linear-recurrence-cost`）；从连续时间离散化（discretization）得到的多时间尺度（timescale）衰减（decay）；以及依赖输入的步长（step size），让每个词元自己决定写入（write）多少、遗忘多少。把状态从向量扩成矩阵（matrix），它就变成键值对（key–value pair）的联想记忆（associative memory），其容量（capacity）可以算出来，其写入规则可以用 delta 规则（delta rule）磨锐。最后，交错插入少数几层完整的注意力，恢复任何固定状态都不具备的精确回忆（recall）——这是若干生产环境中的语言模型（language model）所采用的混合（hybrid）模式 :cite:`Lieber.Lenz.Bata.ea.2024,Qwen.Team.2025`。

初读时，:numref:`sec_seq2seq`、:numref:`sec_ssm` 里的连续时间推导，以及 :numref:`sec_matrix-state` 和 :numref:`sec_deltanet` 的分块（chunk）算法，都可以先放下。小型合成任务各自用来隔离一种记忆能力，以检验这些机制；:numref:`sec_gpt` 的字节级（byte-level）文本基准（benchmark）则检验每一种混合器（mixer）在语言上的表现。

```toc
:maxdepth: 2

lstm
seq2seq
linear-recurrence
ssm
mamba
matrix-state
deltanet
hybrids
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §12]{.kicker}

状态空间模型与现代循环架构（State Space Models and Modern Recurrent Architectures）<br>**门控循环 · 并行结合扫描 · 结构化与选择性状态空间模型 · 矩阵记忆 · delta 规则 · 混合**
:::
:::

::: {.slide title="长上下文的两难：键值缓存与固定状态（The Long-Context Dilemma: KV Cache vs. Fixed State）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **因果注意力（$O(T)$ 键值缓存）：** 键值缓存（key–value cache, KV cache）每个词元存 4 KB（$8$ 个键值头 $\times 128$ fp16），在 $T = 128\text{K}$ 时增至每层 **$512\text{ MB}$**，得分的浮点运算（FLOP）为 $O(T^2 d)$。
- **循环状态（$O(1)$ 内存）：** 把历史压缩进固定的 **$2\text{ MB}$** 状态（$d=4{,}096$ 的 Mamba-2），在 $T = 512$ 个词元处与键值缓存相交。
- **核心问题：** 一个 $O(1)$ 状态能否在 GPU 上并行训练，并在回忆上赶上 Transformer？
:::

::: {.col .fig .big}
@fig:ch12-mrnn-kv-vs-state
:::
:::
:::

::: {.slide title="把循环网络现代化的两个障碍（Two Obstacles to Modernizing Recurrent Networks）"}
[核心挑战]{.kicker}

::: {.cols .vc}
::: {.col}
- **障碍 1 — $O(T)$ 的顺序深度：** 非线性的 $\tanh(\mathbf{W}_{\textrm{hh}}\mathbf{h}_{t-1})$ 挡住 GPU 的并行；仿射（affine）转移（§{sec_linear-recurrence}–§{num:sec_mamba}）在 $O(\log_2 T)$ 轮并行扫描（parallel scan）中跑完。
- **障碍 2 — 固定向量的衰减：** 一维状态 $\mathbf{h}_t \in \mathbb{R}^d$ 会把事实抹糊；多时间尺度的 $\Delta_t$、矩阵状态 $\mathbf{S}_t \in \mathbb{R}^{d_v \times d_k}$，以及 delta 规则（§{sec_ssm}–§{num:sec_deltanet}）补上键值寻址（key–value addressing）。
- **统一的状态空间视角：** 每一种混合器都有**状态**、**写入更新**和**读出**。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-two-obstacles
:::
:::
:::

::: {.slide title="第 §{num:chap_modern_rnn} 章的架构进阶（Architectural Progression Across Chapter §{num:chap_modern_rnn}）"}
[本章路线图]{.kicker}

::: {.cols .vc}
::: {.col}
- **从门到线性扫描（§{sec_lstm}–§{num:sec_mamba}）：** 从顺序的长短期记忆（long short-term memory, LSTM）/门控循环单元（gated recurrent unit, GRU）的门，以及序列到序列（sequence-to-sequence, seq2seq）的瓶颈，进到并行的最小 GRU（minGRU）扫描、多时间尺度的 `S4D`，以及选择性的 `Mamba`。
- **从向量到矩阵记忆（§{sec_matrix-state}–§{num:sec_deltanet}）：** 把状态扩展成外积（outer product）键值矩阵（门控线性注意力（gated linear attention, GLA）），再用在线（online）的先读后写误差校正（error correction）把它磨锐（门控 DeltaNet（GatedDeltaNet））。
- **稀疏注意力混合（§{sec_hybrids}）：** 每 3 个循环层交错插入 1 个完整注意力层，以突破 Welch 重叠上限（Welch overlap ceiling）。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-roadmap
:::
:::
:::

::: {.slide title="合成压力测试与语言基准（Synthetic Stress Tests and the Language Benchmark）"}
[实证方法]{.kicker}

::: {.cols .vc}
::: {.col}
- **五项针对性的能力探测：** 延迟回忆（delayed recall）（半衰期（half-life）视界）、字符串反转（string reversal）（每浮点数比特的容量）、选择性复制（selective copying）（依赖词元的 $\Delta_t$）、联想回忆（associative recall）（Welch 秩限制（Welch rank limit）），以及键的重新绑定（rebinding）（delta 规则的擦除）。
- **统一的语言基准（`SeqLM`）：** 每一种序列混合器（sequence mixer）都放在字节级 WikiText-103 上完全相同的 4 块前置归一化（pre-norm）残差（residual）栈里评估。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-stress-tests
:::
:::
:::

::: {.slide title="如何阅读第 §{num:chap_modern_rnn} 章（How to Navigate Chapter §{num:chap_modern_rnn}）"}
[学习指南]{.kicker}

::: {.cols}
::: {.col}
- **核心架构线：** 沿 **§{sec_lstm}（门）** $\to$ **§{sec_linear-recurrence}（线性循环（linear recurrence）与并行扫描）** $\to$ **§{sec_mamba}（选择性状态空间模型（selective state space model）/ Mamba）** $\to$ **§{sec_matrix-state}–§{num:sec_deltanet}（矩阵记忆与 DeltaNet）** $\to$ **§{sec_hybrids}（混合架构）**。
- **历史与信息论基础（§{sec_seq2seq}）：** 重访 2014 年的编码器–解码器与翻译指标（`chrF`、`BLEU`），测量单个状态向量随输入变长而饱和得有多快。
:::

::: {.col}
- **初读可以先放下的数学推导：** **§{sec_ssm}** 中连续时间的零阶保持离散化（zero-order-hold discretization），以及 **§{sec_matrix-state}–§{num:sec_deltanet}** 中块半可分（block-semiseparable）的分块算法。
- **受控的代码比较：** 每一种混合器都插进同一个前置归一化残差 `SeqLM` 骨干（backbone），并用 LeCun 初始化（LeCun initialization），因此差别只反映序列混合器本身。
:::
:::

::: {.d2l-note}
**下一节（§{sec_lstm} 门控循环网络（Gated Recurrent Networks））：** sigmoid 门如何构成一条学到的逐元素（elementwise）衰减路径——以及门的偏置（bias）初始化为何决定训练能否发现长程记忆。
:::
:::

