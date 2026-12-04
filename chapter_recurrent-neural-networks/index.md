# 序列模型（Sequence Models）
:label:`chap_rnn`

讨论过两章图像之后，我们转向序列（sequence）数据，为本书这一部分收尾。到目前为止，我们构建的每一个模型都假定输入具有固定形状（fixed shape），例如由属性组成的表格向量（vector），或一张 $28 \times 28$ 的像素网格，并且认为各个样本相互独立。一个句子、一段录音、一段视频，或一串传感器测量则很不一样：长度随样本而变，其中各项强烈地彼此依赖，也依赖于它们到达的顺序。不妨看 H. G. Wells 的 *The Time Machine* 的开篇第一句，这部作品是贯穿本章的数据集（dataset）：“The Time Traveller (for so it will be convenient to speak of him) was expounding a recondite matter to us.” 要猜出最后一个词，就必须按顺序读过它前面的十九个词。当前面的文本可能任意长时，单个模型如何作出这一预测（prediction）？

Claude Shannon 把这个问题表述成一场猜测游戏 :cite:`Shannon.1951`：他让人类读者一次一个字符（character）地猜测一段文字，借此估计印刷英语（printed English）的可预测性（predictability）。*语言模型*（language model）玩的是同一个游戏：它为下一个*词元*（token）赋予一个概率（probability）——这个词元可以是字符、子词（subword），也可以是整个词——条件是此前出现的那些词元；把每次选定的词元再送回去作为下一步的输入，它就可以生成新的文本。

已经读过的历史会随着每一步变长，因此若只保留最近词元的一个固定窗口（fixed window），更早的一切都会被丢掉。*循环神经网络*（recurrent neural network, RNN）则维护一个固定大小的*隐藏状态*（hidden state），用来概括迄今读过的序列，并在每个词元之后用同一组参数（parameter）更新这个状态。即便现代的大语言模型（large language model）用注意力（attention）（:numref:`chap_attention`）或结构化状态空间模型（structured state space model）（:numref:`chap_modern_rnn`）取代了循环，本章的核心机制——子词词元化（subword tokenization）、困惑度（perplexity）与每字节比特（bits per byte）评估，以及自回归（autoregressive）解码（decoding）——仍然原样沿用。

我们首先形式化自回归序列预测（sequence forecasting），并观察为什么多步展开（multistep rollout）比一步预测退化得快得多（:numref:`sec_sequence`）。接下来，我们经由字节级（byte-level）字节对编码（byte pair encoding, BPE），把原始文本转换成子词词元序列（:numref:`sec_text-sequence`），同时建立基于计数的 $n$ 元语法（n-gram）语言模型，并以困惑度与每字节比特为指标（metric）（:numref:`sec_language-model`）。然后我们从零开始（from scratch），并用高层 API（high-level API），形式化并实现循环神经网络语言模型（:numref:`sec_rnn`），以梯度裁剪（gradient clipping）稳定训练（training），并把学到的表征（representation）与 Kneser--Ney $n$ 元语法作比较。最后，:numref:`sec_bptt` 推导通过时间的反向传播（backpropagation through time, BPTT），解释普通循环神经网络（vanilla RNN）为什么会出现梯度消失（vanishing gradient）或梯度爆炸（exploding gradient）；:numref:`sec_decoding` 则研究生成文本时的贪心搜索（greedy search）、束搜索（beam search）与截断采样（truncated sampling）。

```toc
:maxdepth: 2

sequence
text-sequence
language-model
rnn
bptt
decoding
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §8]{.kicker}

序列模型与循环神经网络（Sequence Models and Recurrent Neural Networks）<br>**自回归 · 字节对编码的子词词元化 · 语言模型 · 困惑度与每字节比特 · 循环神经网络 · 通过时间的反向传播 · 解码**
:::
:::

::: {.slide title="固定形状的前馈模型为何在序列上失效（Why Fixed-Shape Feedforward Models Fail on Sequences）"}
[动机与核心问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **无界因果上下文（unbounded causal context）：** 要补全 H. G. Wells 的 *The Time Machine* 中那句 20 个词的开篇，就必须严格按照时间顺序整合前面的十九个词。
- **上下文的组合爆炸（combinatorial explosion）：** 在含 1,024 个词元的词表（vocabulary）上追踪 20 个词元，会得到 $1024^{20} \approx 10^{60}$ 种上下文；即便是 3 个词的三元组（$n = 3$），留出（held-out）三元组里仍有 $87\%$ 从未在训练中出现。
- **有界状态压缩（bounded-state compression）：** 序列模型必须把任意长的前缀（prefix）$x_{<t} = (x_1, \ldots, x_{t-1})$ 压缩成一个固定大小的表征，参数量为常数，每一步的计算量为 $O(1)$。
:::

::: {.col .fig .big}
@fig:ch08-rnn-fixed-vs-seq
:::
:::
:::

::: {.slide title="第 §{num:chap_rnn} 章路线图：从时间序列到解码（Chapter §{num:chap_rnn} Roadmap: From Time Series to Decoding）"}
[架构递进]{.kicker}

::: {.cols .vc}
::: {.col}
- **数据与表征（§§{sec_sequence}–§{num:sec_text-sequence}）：** 形式化链式法则（chain rule）下的自回归，也就是 $m$ 步窗口对比潜在状态（latent state）$\mathbf{h}_t$，并经由预词元化（pre-tokenized）的字节对编码，把原始 UTF-8 字符串转换成子词编号。
- **概率评分与循环神经网络（§§{sec_language-model}–§{num:sec_rnn}）：** 用与分词器（tokenizer）无关的每字节比特（$\textrm{bpb}$）为 Kneser–Ney $n$ 元语法做基准（benchmark），再以共享权重（shared weight）的 $\tanh$ 循环单元（recurrent cell）取代计数表，并用全局梯度裁剪使之稳定。
- **信用分配（credit assignment）与解码（§§{sec_bptt}–§{num:sec_decoding}）：** 推导通过时间的反向传播，解释梯度为何消失或爆炸，并把束搜索与截断采样器（truncated sampler）作比较，即 $\text{top-}k$、$\text{top-}p$ 与 $\text{min-}p$。
:::

::: {.col .fig}
@fig:ch08-rnn-roadmap
:::
:::
:::

::: {.slide title="在 Wells 中篇小说上的端到端定量基准（End-to-End Quantitative Benchmarks on Wells' Novella）"}
[实证锚点]{.kicker}

::: {.cols .vc}
::: {.col}
- **展开漂移与子词压缩（§§{sec_sequence}–§{num:sec_text-sequence}）：** 线性自回归 AR($4$) 在含噪正弦波上的一步均方误差（mean squared error, MSE）为 $0.05$，但在 64 步展开上退化 $5\times$，达到 $0.25$；BPE-1024 把 *The Time Machine* 压缩到每词元 $2.72$ 字节，词表外词元（out-of-vocabulary, OOV）为零。
- **计数模型与神经语言模型（§§{sec_language-model}–§{num:sec_rnn}）：** Kneser–Ney 把词三元语法（trigram）的困惑度从 $2{,}481 \to 300$（在小写后的 BPE-1024 文本上为 $1.90$ bpb）；在原始文本上，经梯度裁剪的 `RNNLMScratch`，状态为 $512$ 字节，参数的 $89\%$ 在词表层（layer），达到 $2.12$ bpb，与 Kneser–Ney 三元语法（$2.09$）持平。
- **梯度视野（gradient horizon）与生成（§§{sec_bptt}–§{num:sec_decoding}）：** 尽管 $\rho(\mathbf{W}_{\textrm{hh}}) \approx 1.80$，$\tanh'$ 的收缩（contraction）$\approx 0.27$，仍使梯度在 $8$ 步之内衰减到 $1\%$ 以下；截断采样器把 `distinct-3` 恢复到 $\approx 0.99$。
:::

::: {.col .fig}
@fig:ch08-rnn-wells-benchmarks
:::
:::
:::

::: {.slide title="概念检查：设计一个端到端语言模型（Concept Check: Designing an End-to-End Language Model）"}
[检查你的理解]{.kicker}

在进入 §{sec_sequence} 之前，先检验序列建模流水线（pipeline）的各个组件如何相互作用：

1. **分词器与困惑度：** 模型 A 使用 27 个字符的词表，测试困惑度达到 $\textrm{PPL} = 6.5$。模型 B 使用 1,024 个词元的 BPE 词表（每词元 $2.78$ 字节），困惑度达到 $\textrm{PPL} = 60.0$。以每字节比特衡量，哪个模型把测试文本压缩得更好？
2. **状态内存与序列长度：** 一个有 $h = 128$ 个隐藏单元（hidden unit）的单层 `float32` 循环神经网络，处理 32 个词元的窗口，与处理一本 1,000,000 个词元的书，各需要多少字节的隐藏状态内存（memory）？
3. **训练与推理（inference）的错配：** 为什么自回归模型在教师强制（teacher forcing）训练时可以取得很低的一步交叉熵损失（cross-entropy loss），到了自由生成（free generation）却退化成重复或离题的文本？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **模型 B 胜出：** 字符模型 A（每字符 1 字节）为 $\log_2(6.5) / 1.0 \approx 2.70$ 每字节比特，而 BPE 模型 B 为 $\log_2(60.0) / 2.78 \approx 5.91 / 2.78 \approx 2.13$ 每字节比特。原始困惑度在不同的词元粒度（granularity）之间不可比较。
2. **相同（$512$ 字节）：** 无论长度 $T$ 如何，每条序列都是 $128 \times 4\text{ bytes} = 512\text{ bytes}$，因为每一步 $\mathbf{h}_t$ 都就地（in place）覆盖 $\mathbf{h}_{t-1}$。
3. **暴露偏差（exposure bias）与展开复合（rollout compounding）：** 教师强制始终喂入真实（ground truth）前缀 $x_{<t}$，而生成时反馈的是自己采样的词元 $\hat{x}_t$；一个低概率的尾部（tail）词元，或一个确定性循环（cycle），就会把状态 $\mathbf{h}_t$ 推出训练分布（training distribution）。
:::
:::

::: {.slide title="要点：序列建模流水线（Key Takeaways: The Sequence Modeling Pipeline）"}
[本章综合]{.kicker}

::: {.cols .vc}
::: {.col}
- **通用子词与不变评分（§§{sec_text-sequence}–§{num:sec_language-model}）：** 预词元化的字节级 BPE 消除 `<unk>` 词元，同时把特殊编号保留在 $|\mathcal{V}_{\textrm{BPE}}|$ 之上；每字节比特（$\textrm{bpb}$）在同一个无损压缩（lossless compression）的尺度上比较任何一种词元化。
- **常数内存的循环与通过时间的反向传播（§§{sec_rnn}–§{num:sec_bptt}）：** 共享权重以每步 $O(1)$ 更新固定大小的状态 $\mathbf{H}_t \in \mathbb{R}^{b \times h}$；截断通过时间的反向传播（truncated BPTT）把内存限制在 $O(T_0 bh)$，全局范数裁剪（global norm clipping）则防止梯度爆炸的更新步。
- **受控的自回归解码（§{sec_decoding}）：** 长度归一化（length normalization）的束搜索用于受约束的任务，而温度（temperature）加上 $\text{top-}p / \text{min-}p$ 的尾部截断，则消除开放式生成（open-ended generation）中的重复循环。
:::

::: {.col .fig .big}
@fig:ch08-rnn-pipeline-summary
:::
:::
:::
