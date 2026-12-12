# 延伸阅读（Further Reading）
:label:`sec_ssm-further-reading`

读完本章，你已经搭好现代长上下文（context）模型与注意力（attention）配对使用的循环层（layer），把它们的源头追溯到长短期记忆（long short-term memory, LSTM），并测量固定大小的状态（fixed-size state）在何处耗尽容量（capacity）。这批文献大多不到五年，也不会全部留存下来。本节综述本章略去的扩展与开放问题，以及参考实现和教程。

## 循环与注意力并用（Recurrence and Attention Together）

### 实践中的混合模型（Hybrid Models in Practice）

:numref:`sec_hybrids` 在练习里问过，混合架构（hybrid architecture）需要多少注意力、又该放在栈的什么位置；第三个问题是，滑动窗口注意力（sliding-window attention）能否取代全局注意力。:citet:`Waleffe.Byeon.Riach.ea.2024` 在参数（parameter）量对齐的 80 亿参数比较中，把 24 层 Mamba-2 与 4 层注意力混合（连同多层感知机（multilayer perceptron, MLP）在内，约占全部层的 8%），把一层 Mamba-2 放在最前，从而不必使用位置嵌入（positional embedding），并把注意力层均匀隔开。在这个比例下，混合模型在全部十二项标准基准上与 Transformer 持平或超过它，而纯 Mamba 模型在五样本（five-shot）MMLU 和电话簿查找上落后。

生产模型的具体配比各不相同：Qwen3-Next :cite:`Qwen.Team.2025` 与 Kimi Linear :cite:`Kimi.Team.2025b` 在 delta 规则（delta rule）循环周围每四层用一层注意力（:numref:`sec_deltanet`），Jamba :cite:`Lieber.Lenz.Bata.ea.2024,Jamba.Team.2024` 每八层用一层，Nemotron-H :cite:`NVIDIA.2025` 则保留 Mamba-2 层。Griffin :cite:`De.Smith.Fernando.ea.2024` 完全去掉全局注意力，把两层门控对角循环与一层滑动窗口注意力交错（:numref:`sec_windowed-linear-attention`）；由于窗口只保留它最后的 $w$ 个词元（token），一旦上下文超出窗口宽度，精确查找就会变差。

### 从 Transformer 蒸馏（Distillation from Transformers）

与其从零预训练（pretraining）一个循环模型或混合模型，也可以转换一个预训练好的 Transformer：用它的注意力投影（projection）初始化矩阵状态层（:numref:`sec_matrix-state`），再做蒸馏（distillation）。:citet:`Wang.Paliotta.May.ea.2024` 保留一部分注意力层以构成混合模型，而 :citet:`Bick.Li.Xing.ea.2024` 用 30 亿到 50 亿个词元，逐步对齐注意力图、隐藏状态（hidden state）和最终输出——不到原始预训练预算的 1%。

### 介于固定状态与完整缓存之间（Between a Fixed State and a Full Cache）

有两种设计插在固定大小的状态与完整的键值缓存（key–value cache, KV cache）之间。Based :cite:`Arora.Eyuboglu.Zhang.ea.2024` 把 $\exp(\mathbf{q}^\top\mathbf{k})$ 的二阶泰勒近似与精确的滑动窗口注意力配对，直接拿状态大小换回忆（recall）。对数线性注意力 :cite:`Guo.Yang.Goel.ea.2025` 为每一个二进（dyadic）历史块维护一份矩阵状态（越往过去，块长加倍），于是内存按 $O(\log T)$ 增长，并且可以直接用到 Mamba-2 与门控 DeltaNet（Gated DeltaNet）上。

## 写入矩阵记忆（Writing to a Matrix Memory）

### 固定状态模型的表达能力（Expressivity of Fixed-State Models）

有些顺序（sequential）任务，无论状态多大，对角的或时不变的线性循环（linear recurrence）都够不着。考虑在一串交换之下跟踪五只杯子里的球——在对称群 $S_5$ 里复合置换。:citet:`Merrill.Petty.Sabharwal.2024` 证明，带对角或固定转移的状态空间模型（state space model）（包括 S4 与 Mamba）和 Transformer 一样，只能计算常数深度阈值电路类 $\mathsf{TC}^0$ 中的函数。五个或更多元素的置换复合对 $\mathsf{NC}^1$（对数深度电路）是完备的，因此除非 $\mathsf{TC}^0 = \mathsf{NC}^1$，它落在 $\mathsf{TC}^0$ 之外。（三只或四只杯子时，对称群可解，仍然留在 $\mathsf{TC}^0$ 内。）

由于 delta 规则的转移 $\mathbf{I} - \beta_t \mathbf{k}_t\mathbf{k}_t^\top$ 依赖于输入且非对角，这道 $\mathsf{TC}^0$ 障碍并不把它排除在外。然而 :citet:`Grazzi.Siems.Franke.ea.2025` 表明，在有限精度下，任何转移特征值（eigenvalue）严格落在 $[0, 1]$ 内的线性循环都不能计算奇偶性（parity），因而也不能在任意长度上跟踪交换。标准的 `GatedDeltaNet` 用 sigmoid 给出 $\beta_t \in (0, 1)$，落在这条限制之下。允许 $\beta_t \in (0, 2)$ 让转移能够取到负特征值：当 $\beta_t = 2$ 且键（key）为 $(\mathbf{e}_i - \mathbf{e}_j)/\sqrt{2}$ 时，$\mathbf{I} - 2\mathbf{k}_t\mathbf{k}_t^\top$ 是一次反射，交换坐标 $i$ 与 $j$。:numref:`subsec_dn-state-tracking` 在奇偶性上训练这个变体。

### 广义 delta 规则、指数门与网络记忆（Generalized Delta Rules, Exponential Gates, and Network Memories）

- **广义 delta 规则。** RWKV-7 :cite:`Peng.Zhang.Goldstein.ea.2025` 解开 delta 规则的秩一投影：每个坐标按自己的速率衰减（decay），沿一个键向量擦除，再沿另一个不同的键向量写入，得到能够识别任何正则语言的非对称转移。DeltaProduct :cite:`Siems.Carstensen.Zela.ea.2025` 对每个词元复合多次反射 $\prod_i (\mathbf{I} - \beta_i\mathbf{k}_i\mathbf{k}_i^\top)$，使一步就能表示更高秩的置换。
- **指数门。** sigmoid 输入门（input gate）把任一单个词元的写入权重封顶在 $1$。xLSTM 的 mLSTM :cite:`Beck.Poppel.Spanring.ea.2024,Beck.Poppel.Lippe.ea.2025` 使用指数输入门，配上一个持续更新的归一化（normalization）状态，以及 :numref:`sec_attention-at-scale` 的在线（online）log-max 稳定化。
- **网络记忆。** TTT :cite:`Sun.Li.Dalal.ea.2024` 与 Titans :cite:`Behrouz.Zhong.Mirrokni.2025` 推广 :numref:`sec_deltanet` 的在线梯度（gradient）视角，用一个线性层或小型多层感知机替换矩阵 $\mathbf{S}_t$，并以逐词元的梯度步（gradient step）更新（Titans 中还带动量（momentum）与权重衰减（weight decay））。非线性快速权重（fast weight）按状态的每一字节所能回忆的关联，是否多于参数个数相同的一张矩阵，仍是开放问题。

## 状态空间模型与长卷积（State Space Models and Long Convolutions）

### 借助多项式投影的记忆（Memory by Polynomial Projection）

:numref:`sec_ssm` 把 S4D 的速率初始化为 $\lambda_n = -n$。这一选择源自 HiPPO :cite:`Gu.Dao.Ermon.ea.2020`：它维护输入历史 $x(s)$（$s \le t$）的最佳 $N - 1$ 次正交多项式逼近的系数。这些系数满足一条线性常微分方程，其系数矩阵是固定的下三角 HiPPO 矩阵 $\mathbf{A}$。S4 :cite:`Gu.Goel.Re.2022` 使系统时不变（对应于指数弯曲的历史上的 Legendre 多项式 :cite:`Gu.Johnson.Timalsina.ea.2023`），并把 $\mathbf{A}$ 分解为一个正规矩阵加上一项低秩修正，以便快速求核（kernel）。S4D :cite:`Gu.Gupta.Goel.Re.2022` 表明，只保留对角元（复特征值，或实对角 $-1, \ldots, -N$），用一小部分机制就能恢复几乎相同的性能。S5 :cite:`Smith.Warrington.Linderman.2023` 用单个经由并行扫描（parallel scan）求值的多输入、多输出对角状态空间模型，替换逐通道（channel）的标量状态空间模型（:numref:`subsec_parallel-scans`），Gu 的学位论文 :cite:`Gu.2023` 综合了这条工作线。

### Mamba 的后继、直接的线性循环与长卷积（Successors of Mamba, Direct Linear Recurrences, and Long Convolutions）

- **Mamba-2 与 Mamba-3。** Mamba-2 :cite:`Dao.Gu.2024` 在每个注意力头（attention head）内共享一个标量衰减，从而把训练（training）写成 :numref:`sec_matrix-state` 的矩阵乘法分块形式。Mamba-3 :cite:`Lahoti.Li.Chen.ea.2026` 引入梯形离散化（discretization）、用于旋转跟踪的复状态，以及在自回归（autoregressive）解码（decoding）期间提高算术强度的多输入更新。
- **线性循环单元（Linear Recurrent Unit, LRU）。** :citet:`Orvieto.Smith.Gu.ea.2023` 直接参数化一条离散的对角循环，用单位圆盘内的复特征值，以及输入归一化 $\sqrt{1 - |\lambda|^2}$，在 Long Range Arena 上与连续时间（continuous time）状态空间模型相当，并促成了 Griffin 中使用的实值 RG-LRU。
- **长卷积。** H3 :cite:`Fu.Dao.Saab.ea.2023` 把一个移位状态空间模型与一个乘法结合（associative）状态空间模型串起来，Hyena :cite:`Poli.Massaroli.Nguyen.ea.2023` 则用一个隐式参数化的全长滤波器（filter）完全替换状态空间模型的核，经由快速傅里叶变换（FFT）以 $O(T \log T)$ 求值。因为一般的长卷积没有可供 $O(1)$ 解码的紧凑循环状态，语言模型（language model）大体上偏向循环状态空间模型，而长卷积在基因组学中仍然常用。

## 语言之外（Beyond Language）

在语言建模之外，图像块（patch）上的双向扫描支撑着 Vision Mamba :cite:`Zhu.Liao.Zhang.ea.2024` 与 VMamba :cite:`Liu.Tian.Zhao.ea.2024`；多尺度的 S4 堆叠在 SaShiMi :cite:`Goel.Gu.Donahue.ea.2022` 中为原始音频波形建模；百万核苷酸的基因组上下文则用 HyenaDNA :cite:`Nguyen.Poli.Faizi.ea.2023` 里的长卷积，或 Caduceus :cite:`Schiff.Kao.Gokaslan.ea.2024` 里反向互补等变的双向 Mamba 层来建模。

## 参考实现与教程（Reference Implementations and Tutorials）

- **实现：** [《带注释的 S4》（The Annotated S4）](https://srush.github.io/annotated-s4/)（Rush 与 Karamcheti，2022）逐行搭出完整的 S4；[state-spaces/mamba](https://github.com/state-spaces/mamba)（Gu 与 Dao）提供 Mamba 与 Mamba-2 的参考实现 `ssd_minimal`，而 [mamba-minimal](https://github.com/johnma2006/mamba-minimal) 给出单文件的 PyTorch Mamba（:numref:`sec_mamba`）；[flash-linear-attention](https://github.com/fla-org/flash-linear-attention) 为门控线性注意力（gated linear attention, GLA）、DeltaNet 与 Gated DeltaNet 提供 Triton 计算核（:numref:`sec_matrix-state` 与 :numref:`sec_deltanet`）；[《线性注意力中的门控 DeltaNet》（Gated DeltaNet for Linear Attention）](https://github.com/rasbt/LLMs-from-scratch/tree/main/ch04/08_deltanet)（Raschka，2025）提供一份从零开始的 Gated DeltaNet 混合架构教程；[zoology](https://github.com/HazyResearch/zoology) 提供 :numref:`sec_matrix-state` 与 :numref:`sec_hybrids` 所用的合成联想回忆（associative recall）套件。
- **讲解与综述：** [《状态空间模型与 Transformer 的权衡》（On the Tradeoffs of SSMs and Transformers）](https://goombalab.github.io/blog/2025/tradeoffs/) 与 [《状态空间对偶（Mamba-2），第 I–IV 部分》（State Space Duality (Mamba-2), parts I–IV)](https://goombalab.github.io/blog/2024/mamba2-part1-model/)（Gu 与 Dao，2024–2025）；[《Mamba 与状态空间模型图解》（A Visual Guide to Mamba and State Space Models）](https://newsletter.maartengrootendorst.com/p/a-visual-guide-to-mamba-and-state)（Grootendorst，2024）；[《DeltaNet 讲解，第 I–III 部分》（DeltaNet Explained, parts I–III）](https://sustcsonglin.github.io/blog/2024/deltanet-1/)（Yang，2024）；以及 [《测试时回归》（Test-Time Regression）](https://arxiv.org/abs/2501.12352)（Wang、Shi 与 Fox，2025），对应 :numref:`sec_deltanet` 末尾把记忆统一成回归（regression）的视角。

[讨论](https://d2l.discourse.group/t/36786)
