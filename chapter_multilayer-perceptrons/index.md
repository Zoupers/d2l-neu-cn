# 多层感知机（Multilayer Perceptrons）
:label:`chap_perceptrons`

本章介绍你的第一个*深度*神经网络（deep neural network）。在 :numref:`chap_classification` 中，softmax 回归（softmax regression）为 Fashion-MNIST 服装图像的 784 个像素各指定一个固定的权重（weight），再把证据加总，于是每个像素无论周围是什么，都向类别（class）投出相同的一票。然而，一个亮像素可能属于袖子、手提包带或衣领，只有它的邻居才能分辨。哪怕只有四个二值点，单个线性层（linear layer）也无法计算两个比特（bit）的异或（XOR）；这正是 Marvin Minsky 与 Seymour Papert 在 1969 年针对 Frank Rosenblatt 的单层*感知机*（perceptron）所指出的局限。

*多层感知机*（multilayer perceptron, MLP）越过这道线性壁垒：在输出层（output layer）之前堆叠一个或多个全连接（fully connected）*隐藏层*（hidden layer）——每一层把仿射变换（affine transformation）与非线性（nonlinear）激活函数（activation function）结合——再通过*反向传播*（backpropagation）联合训练（training）所有层 :cite:`Rumelhart.Hinton.Williams.ea.1988`。我们首先说明：线性模型（linear model）为何在异或这类特征（feature）交互上失败；隐藏层如何随深度（depth）把输入空间（input space）折叠成指数级多的线性区域（linear region）；常见激活函数在微分（differentiation）下如何表现，包括修正线性单元（rectified linear unit, ReLU）、GELU、sigmoid 与 $\tanh$（:numref:`sec_mlp`）。在 Fashion-MNIST 上从零开始（from scratch）并以简洁方式实现一个含 256 个隐藏单元（hidden unit）的 ReLU 多层感知机（:numref:`sec_mlp-implementation`），能在几乎相同的 GPU 每轮（epoch）时间内，消除 softmax 回归大约五分之一的分类（classification）错误（准确率（accuracy）$\sim 87\%$ 对 $\sim 84\%$），用局部对比检测器取代模糊的整件服装模板。

增加隐藏层，也提出深度学习（deep learning）的三个基础问题，它们占据本章的其余篇幅。首先，:numref:`sec_backprop` 推导多层感知机上反向模式微分（reverse-mode differentiation）的三条矩阵微积分（matrix calculus）法则，对照自动微分（automatic differentiation）检验到机器精度（machine precision），并核算训练的激活值内存（activation memory）与浮点运算（FLOP）预算。其次，:numref:`sec_numerical_stability` 追踪信号（signal）与梯度（gradient）的方差（variance）随 $K$ 层如何变化，推导 *Xavier* 初始化（Xavier initialization）与 *He* 初始化（He initialization），以防止 10 层的多层感知机出现梯度消失（vanishing gradient）与梯度爆炸（exploding gradient），并说明为何需要随机权重来打破隐藏单元的对称性（symmetry）。第三，:numref:`sec_generalization_deep` 与 :numref:`sec_dropout` 考察高度过参数化（overparameterized）的网络为何仍能泛化（generalization）——涵盖随机标签记忆（random-label memorization）、双下降（double descent）、梯度下降（gradient descent）的隐式偏置（implicit bias）、早停（early stopping），以及经由*暂退法*（dropout）实现的乘性噪声（multiplicative noise）正则化（regularization）——随后 :numref:`sec_kaggle_house` 把整套工具用于 Kaggle 的 Ames Housing 回归基准（benchmark）。

```toc
:maxdepth: 2

mlp
mlp-implementation
backprop
numerical-stability-and-init
generalization-deep
dropout
kaggle-house-price
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §4]{.kicker}

多层感知机：打破线性壁垒（Multilayer Perceptrons: Breaking the Linear Barrier）<br>
**隐藏层 · 反向传播 · 保方差初始化（variance-preserving initialization） · 泛化 · 暂退法 · Kaggle**
:::
:::

::: {.slide title="线性分类器为何在真实任务上触及天花板（Why Linear Classifiers Hit a Ceiling on Real Tasks）"}
[核心问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **没有特征交互（XOR）：** 在异或中翻转输入比特 $x_1$ 会反转输出，而结果取决于 $x_2$；没有一个超平面（hyperplane）能分开 $\{0, 1\}^2$ 的全部四个角。
- **无视上下文的像素权重：** 在 Fashion-MNIST 中，一个亮像素无论邻居构成衣领、袖子还是手提包带，向类别投出的票都完全相同，线性准确率因此被限制在 $\sim 84\%$。
- **深度学习的解法：** 插入隐藏层 $\mathbf{H} = \phi(\mathbf{X}\mathbf{W}^{(1)} + \mathbf{b}^{(1)})$，与输出分类器（classifier）一同学习非线性的特征组合（准确率 $\sim 87\%$）。
:::

::: {.col .fig .big}
@fig:ch04-mlp-xor-ceiling
:::
:::
:::

::: {.slide title="深度网络的三项根本挑战（Three Fundamental Challenges of Deep Networks）"}
[深度带来的问题]{.kicker}

::: {.cols .vc}
::: {.col}
1. **高效计算梯度：** 有限差分（finite difference）每一步需要 $203{,}530$ 次前向传播（forward pass）；*反向传播*把前向激活值缓存在 GPU 内存中，一次反向扫描就能算出每一个梯度。
2. **跨深度的数值稳定性（numerical stability）：** 穿过 $K$ 层时，信号与梯度要经过 $K$ 个权重矩阵（matrix）与斜率（slope）矩阵的乘积，因此需要保方差的 *Xavier* 与 *He* 初始化。
3. **越过插值（interpolation）之后的泛化：** 过参数化的多层感知机可以记住随机噪声，同时仍能凭借随机梯度下降（stochastic gradient descent, SGD）的隐式偏置、早停与*暂退法*，在真实数据上泛化。
:::

::: {.col .fig .big}
@fig:ch04-mlp-three-challenges
:::
:::
:::

::: {.slide title="贯穿本章的运行基准：Fashion-MNIST（Running Benchmark: Fashion-MNIST Across the Chapter）"}
[运行示例]{.kicker}

::: {.cols .vc}
::: {.col}
- **softmax 基线（baseline）（$784 \to 10$）：** $7{,}850$ 个参数（parameter）（激活值占 $0.8\textrm{ MB}$，此时 $n = 256$），验证（validation）准确率停滞在 $\sim 84\%$。
- **一个隐藏层与两个隐藏层的 ReLU 多层感知机：** 参数增至 $203{,}530$–$269{,}322$，准确率达到 $\sim 87\%$，每轮的 GPU 墙钟时间（wall-clock time）几乎完全相同。
- **10 层深度测试（$795{,}658$ 个参数）：** 会冻结在随机猜测水平 $10\%$（初始化为 $\mathcal{N}(0, 0.01^2)$），但能顺利训练到 $85\text{--}87\%$（He 初始化，$\tau = \sqrt{2/n_{\textrm{in}}}$）。
:::

::: {.col .fig .big}
@fig:ch04-mlp-benchmark-ladder
:::
:::
:::

::: {.slide title="本章的架构与数学路线图（Architectural & Mathematical Roadmap of the Chapter）"}
[本章路线图]{.kicker}

::: {.cols .vc}
::: {.col}
- **表示（representation）与特征：** 非线性激活避免线性坍缩（linear collapse），随深度把空间折成 $2^m$ 块，并学到对比模式，以取代整件服装模板。
- **优化（optimization）与稳定性：** 三条局部向量–雅可比积（vector–Jacobian product, VJP）法则（$\mathbf{X}^\top\mathbf{G}$、$\mathbf{G}\mathbf{W}^\top$、$\odot\,\phi'$）的计算量约为前向浮点运算次数（FLOPs）的 $\sim 2\times$；令 $h\tau^2\mathbb{E}[\phi'(z)^2] = 1$ 可防止乘积消失或爆炸。
- **泛化与表格机器学习（tabular machine learning）：** 双下降、最小范数（minimum-norm）隐式偏置、倒置暂退（inverted dropout）$h' = \xi h / (1 - p)$，以及无数据泄漏（data leakage）的 5 折 Kaggle 交叉验证（cross-validation）。
:::

::: {.col .fig .big}
@fig:ch04-mlp-chapter-roadmap
:::
:::
:::

::: {.slide title="本章的概念检查与学习指南（Concept Check & Study Guide for the Chapter）"}
[检查与综合]{.kicker}

在进入第一节之前，先用两个把后续各节串起来的基础问题检验你的直觉：

1. **线性坍缩：** 若把 10 个宽度为 $256$ 的全连接层堆在一起，且不使用激活函数（$\phi(z) = z$），网络的表达能力（expressive power）是否强于单个 $784 \times 10$ 的线性层？
2. **内存与参数：** 用大小为 $n = 256$ 的小批量（minibatch）训练深度网络时，为何即使每个隐藏层都比输入更窄，激活值内存仍很容易超过参数内存？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **否：** $(\mathbf{X}\mathbf{W}^{(1)})\mathbf{W}^{(2)}\cdots\mathbf{W}^{(10)}$ 乘开后只剩单个矩阵 $\mathbf{X}\mathbf{W}$，其秩（rank）至多为 $256$（输出处至多为 $10$）。要防止代数坍缩（algebraic collapse），非线性激活必不可少。
2. **批量缩放（batch scaling）：** 权重矩阵 $\mathbf{W}^{(k)} \in \mathbb{R}^{h \times h}$ 存储 $h^2$ 个浮点数（float），与批量大小无关；而其缓存的前向激活 $\mathbf{H}^{(k)} \in \mathbb{R}^{n \times h}$ 每层存储 $nh$ 个浮点数，总量因而随批量大小 $n$ 与深度 $K$ 线性增长。
:::
:::

