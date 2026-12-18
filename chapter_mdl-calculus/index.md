# 微积分与自动微分（Calculus and Automatic Differentiation）
:label:`chap_mdl-calculus`

本书里，训练一个神经网络（neural network）始终是同一个节奏：算出损失（loss），向框架（framework）索取它的梯度（gradient），再把每一个权重（weight）往下坡轻轻推进一步。我们一直依赖这个循环，却没有停下来问两个关于它如何运作的自然问题。第一，假设我们把学习率（learning rate）加倍之后，一次训练（training）突然发散（diverge）。梯度本身仍然是对的，但这一步已经把我们带出了局部斜率（slope）能够可靠预测损失的那个小邻域（neighborhood）。这种线性近似（linear approximation）可以信任到多远？第二，请注意梯度便宜得有多么惊人。若把一亿个权重逐个扰动来估计每一处斜率，需要一亿次前向传播（forward pass）；然而一次反向调用（backward call）却能以大约几次前向传播的代价，把它们全部返回。这怎么可能？

这两个问题都属于微积分（calculus）。这门学科诞生于十七世纪，当时 Newton 与 Leibniz 追问如何度量连续变化，以及如何把无穷多块微小的片段加起来。他们的两件工具，导数（derivative）与积分（integral），原来彼此互为逆（inverse）。在深度学习（deep learning）里，导数给出当前权重附近损失曲面（loss surface）最好的线性模型（model）；除损失值本身之外，它是优化器（optimizer）唯一看得到的信息。一旦数据或权重是随机的，积分便进入：一个概率（probability）或一份期望损失（expected loss）是曲线下的面积，而策略梯度（policy gradient）这类方法（:numref:`sec_policygradient`）必须针对它们采样（sample）所用的那个分布本身，对这个积分求导。

本书前面已经陈述了微分（differentiation）的基本法则（:numref:`sec_calculus`），并把自动微分（automatic differentiation）当成一件现成的工具（:numref:`sec_autograd`）。正文各章到此为止就够了，所以这一附录章是选读，面向想弄清这套机制为何工作、它的保证从何而来的读者。承担绝大部分工作的是三则结果：下降引理（descent lemma）把曲率（curvature）的一个界，转化成 :numref:`sec_gd` 里引用的安全步长（step size）规则；写成雅可比矩阵（Jacobian）之积的链式法则（chain rule），从损失往回乘时要便宜得多，由此得到反向传播（backpropagation）（:numref:`sec_backprop`）；以及期望（expectation）梯度的两种互补估计器（estimator），它们在一般性（generality）与方差（variance）之间取舍。

本章分三部分展开。我们首先建立函数的线性近似与二次近似（quadratic approximation），先是一个变量（variable）（:numref:`sec_mdl-single_variable_calculus`），然后是许多个变量（:numref:`sec_mdl-multivariable_calculus`），以便给安全步长定界，并把极小值（minimum）与鞍点（saddle point）区分开。接下来，我们跟随链式法则，从计算图（computation graph）里对路径求和（:numref:`sec_mdl-chain-rule-graphs`），到各层（layer）雅可比矩阵的乘积（:numref:`sec_mdl-matrix-calculus`），最后到自动完成这些乘法的算法（:numref:`sec_mdl-matrix-calculus-autodiff`）。收尾的部分引入积分（:numref:`sec_mdl-integral_calculus`），并把采样与求导合在一起，用来估计期望的梯度（:numref:`sec_mdl-expectation-gradients`）。

如果你已经熟悉初等微积分，尽可略读若干节开头的那些热身页。梯度以外的向量微积分（vector calculus）（例如散度（divergence）和 Stokes 定理（Stokes' theorem））以及测度论（measure theory），我们都略去；微分方程（differential equation）见 :numref:`chap_mdl-dynamics`。

```toc
:maxdepth: 2

mdl-single-variable-calculus
mdl-multivariable-calculus
mdl-chain-rule-graphs
mdl-matrix-calculus
mdl-matrix-calculus-autodiff
mdl-integral-calculus
mdl-expectation-gradients
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §34]{.kicker}

微积分与自动微分：从局部模型到反向传播（Calculus and Automatic Differentiation: From Local Models to Backpropagation）<br>**泰勒近似（Taylor approximation） · 下降引理 · 梯度与海森矩阵（Hessian） · 计算图 · 矩阵微积分（matrix calculus） · 自动微分 · 期望的梯度**
:::
:::

::: {.slide title="每一步训练背后的两个核心问题（Two Core Questions Behind Every Training Step）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 局部斜率可以信任到多远？** 梯度 $\nabla\ell(\mathbf{w})$ 是一阶线性模型；曲率把损失弯离该模型的快慢，决定哪些学习率 $\eta$ 是安全的。
- **2. 为什么 $10^8$ 个权重的梯度如此便宜？** 把 $10^8$ 个权重逐个扰动大约要 12 天，而一次反向传播能在约 30 ms 内返回全部 $10^8$ 个精确的偏导数（partial derivative）。
:::

::: {.col .fig .big}
@fig:ch34-calc-two-questions
:::
:::
:::

::: {.slide title="承载深度学习微积分的三根支柱（Three Pillars Carrying Deep Learning Calculus）"}
[统一原则]{.kicker}

::: {.cols .vc}
::: {.col}
- **支柱 1：下降引理（§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-multivariable_calculus}）：** 泰勒的拉格朗日余项（Lagrange remainder）把曲率界 $|f''| \le L$ 转化成安全步长 $0 < \eta < 2/L$（$\eta^\star = 1/L$）。
- **支柱 2：反向模式（reverse mode）的雅可比乘积（§§{sec_mdl-chain-rule-graphs}–§{num:sec_mdl-matrix-calculus-autodiff}）：** 从输出往回结合 $((\mathbf{u}^\top\mathbf{J}_K)\mathbf{J}_{K-1})\cdots\mathbf{J}_1$，用 $O(1)$ 次扫描算出全部梯度。
- **支柱 3：对期望求导（§§{sec_mdl-integral_calculus}–§{num:sec_mdl-expectation-gradients}）：** 得分函数（score function）（REINFORCE）与路径式（pathwise）重参数化（reparameterization）在一般性与蒙特卡洛（Monte Carlo）方差之间取舍。
:::

::: {.col .fig .big}
@fig:ch34-calc-three-pillars
:::
:::
:::

::: {.slide title="第 §{num:chap_mdl-calculus} 章路线图：从一维切片到采样（Chapter §{num:chap_mdl-calculus} Roadmap: From 1D Slices to Sampling）"}
[结构递进]{.kicker}

::: {.cols .vc}
::: {.col}
- **第一部分：局部模型（§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-multivariable_calculus}）：** 泰勒多项式（Taylor polynomial）、拉格朗日余项、下降引理、梯度 $\nabla f \perp$ 水平集（level set），以及对称的海森矩阵 $\mathbf{H}_f$。
- **第二部分：链式法则与自动微分（§§{sec_mdl-chain-rule-graphs}–§{num:sec_mdl-matrix-calculus-autodiff}）：** 有向无环图（directed acyclic graph, DAG）上的路径求和、微分法（differential method） $df = \langle \nabla f, d\mathbf{X}\rangle$、对偶数（dual number）、Wengert 带（Wengert tape）、$2\sqrt{T}$ 的检查点（checkpointing）、海森–向量积（Hessian-vector product, HVP），以及隐式微分（implicit differentiation）。
- **第三部分：积分与期望（§§{sec_mdl-integral_calculus}–§{num:sec_mdl-expectation-gradients}）：** 黎曼和（Riemann sum）、微积分基本定理（fundamental theorem of calculus）、Fubini、流（flow）中的 $|\det\mathbf{J}_{\boldsymbol{\phi}}|$、莱布尼茨法则（Leibniz rule）、REINFORCE，以及路径式梯度。
:::

::: {.col .fig .big}
@fig:ch34-calc-roadmap-three-parts
:::
:::
:::

::: {.slide title="锚定各节的运行基准（Running Benchmarks Anchoring Each Section）"}
[具体的教学线索]{.kicker}

::: {.cols .vc}
::: {.col}
- **局部模型与矩阵模型（§§{sec_mdl-single_variable_calculus}–§{num:sec_mdl-matrix-calculus}）：** 逻辑损失（logistic loss） $\ell(w) = \log(1+e^{-w})$（$L = 1/4$）、$(0, \log 2)$ 处的对数和指数（log-sum-exp）（$\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$）、四输入的整数有向无环图（$\bar{w} = 73{,}472$），以及 2-2-1 的修正线性单元（rectified linear unit, ReLU）多层感知机（multilayer perceptron）。
- **自动微分与随机微积分（§§{sec_mdl-matrix-calculus-autodiff}–§{num:sec_mdl-expectation-gradients}）：** 从零实现的 `Dual`/`Var` 引擎（$802$ 对 $80{,}200$ 次运算）、极坐标（polar）高斯积分 $\sqrt{2\pi}$，以及 $\mathbb{E}[X^2]$ 的方差（$\sigma = 2.0$ 对 $7.18$）。
:::

::: {.col .fig .big}
@fig:ch34-calc-running-benchmarks
:::
:::
:::

::: {.slide title="如何阅读第 §{num:chap_mdl-calculus} 章（How to Navigate Chapter §{num:chap_mdl-calculus}）"}
[学习指南]{.kicker}

::: {.cols}
::: {.col}
- **若你已熟悉初等微积分：** 略读 §{sec_mdl-single_variable_calculus} 里的求导表，以及 §{sec_mdl-integral_calculus} 里对黎曼和与原函数（antiderivative）的复习，然后直接进入**中值定理（mean value theorem）、拉格朗日余项与下降引理**（§{sec_mdl-single_variable_calculus}）和 **$\mathbb{R}^n$ 中的换元（change of variables）**（§{sec_mdl-integral_calculus}）。
- **对深度学习的理论与推导必不可少：** 掌握 §{sec_mdl-matrix-calculus} 里的**微分法** $df = \langle \nabla f, d\mathbf{X}\rangle$ 和迹（trace）的搬运规则——它取代了多达上百条的矩阵导数表，并防止方阵（square matrix）上悄无声息的转置（transpose）错误。
:::

::: {.col}
- **对系统与现代机器学习（machine learning）必不可少：** 学习 **§{sec_mdl-matrix-calculus-autodiff}（自动微分）**，弄清反向模式为何大约只花 3 次前向传播的代价、激活检查点（activation checkpointing）如何把内存从 $O(T)$ 降到 $2\sqrt{T}$、前向套反向（forward-over-reverse）如何在不物化一块 4 TB 海森矩阵的情况下算出 $\mathbf{H}\mathbf{v}$，以及 **§{sec_mdl-expectation-gradients}** 里蒙特卡洛梯度的方差。
:::
:::

::: {.d2l-note}
**接下来（§{sec_mdl-single_variable_calculus} 一元微积分（Single-Variable Calculus））：** 一阶导数与二阶导数如何建立局部的线性模型与二次模型、给近似误差定界，并为梯度下降（gradient descent）核定安全步长。
:::
:::
