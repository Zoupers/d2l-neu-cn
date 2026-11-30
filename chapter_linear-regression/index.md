# 线性回归（Linear Regression）
:label:`chap_regression`

*回归*（regression）是定量预测的主力：只要目标是一个有意义的数，而不是离散的类别，它就派得上用场。根据建筑面积和房龄估计房屋售价，根据生命体征预测患者的住院时长，或者预测下一季度的用电需求，都是如此。它也是深度学习（deep learning）理想的试验场。神经网络（neural network）训练（training）的几乎每一种成分——参数化的前向传播（forward pass）、植根于最大似然（maximum likelihood）的损失函数（loss function）、小批量（minibatch）随机梯度下降（stochastic gradient descent, SGD）、可复用的训练脚手架（training harness）、泛化（generalization）诊断，以及权重范数正则化（weight-norm regularization）——都以最简单、最透明的形式出现在*线性回归*（linear regression）之中。

我们从 :numref:`sec_linear_regression` 开始，建立仿射（affine）模型（model）与平方误差（squared error）损失，既通过正交投影（orthogonal projection）以闭式（closed form）求解，也通过小批量随机梯度下降迭代求解，并把平方损失与高斯（Gaussian）最大似然联系起来。在接触真实数据之前，:numref:`sec_synthetic-regression-data` 构造一个合成（synthetic）基准（benchmark），其真实（ground-truth）参数（parameter） $(\mathbf{w}^*, b^*)$ 与噪声（noise）水平 $\sigma$ 均为已知，从而给我们一个精确的目标，用来检验代码。接下来的三节分阶段搭建训练流水线（pipeline）：先从原始张量（tensor）和自动微分（automatic differentiation）做起（:numref:`sec_linear_scratch`），再分解为支撑本书其余部分的可复用 `Module`、`DataModule` 与 `Trainer` 类（:numref:`sec_oo-design`），最后用高层的框架（framework）层（layer）和优化器（optimizer）以寥寥数行表达出来（:numref:`sec_linear_concise`）。

拟合训练数据只是问题的一半。借助多项式（polynomial）曲线拟合（curve fitting），:numref:`sec_generalization_basics` 把训练误差（training error）与泛化误差分开，把期望（expectation）测试误差（test error）分解为偏差（bias）的平方、方差（variance）和噪声，并展示验证（validation）划分与 $K$ 折交叉验证（cross-validation）如何在不窥视测试数据的情况下选择模型复杂度。最后，:numref:`sec_weight_decay` 通过加入平方 $\ell_2$ 惩罚（penalty），驯服高维中的过拟合（overfitting），并展示权重衰减（weight decay）如何有选择地收缩那些由训练输入决定得很差的方向。

```toc
:maxdepth: 2

linear-regression
synthetic-regression-data
linear-regression-scratch
oo-design
linear-regression-concise
generalization
weight-decay
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §2]{.kicker}

用于回归的线性神经网络<br>
**仿射模型 · 平方损失 · 正规方程（normal equations） · 小批量 SGD · 泛化 · 权重衰减**
:::
:::

::: {.slide title="线性回归是微缩的深度学习"}
[试验场]{.kicker}

::: {.cols .vc}
::: {.col}
- **参数化的前向传播与损失：**经由 $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$ 作出预测，并经由 $L(\mathbf{w}, b) = \frac{1}{2n}\|\mathbf{X}\mathbf{w} + b - \mathbf{y}\|_2^2$ 为失配计分，其依据是高斯最大似然。
- **精确闭式与可扩展的迭代：**正规方程 $\mathbf{X}^\top\mathbf{X}\mathbf{w}^* = \mathbf{X}^\top\mathbf{y}$ 以 $O(nd^2 + d^3)$ 把 $\mathbf{y}$ 正交地投影出去，而小批量 SGD 每步以 $O(|\mathcal{B}|d)$ 更新。
- **两种反复出现的失效模式：**一个无声的形状错误（$(32,) - (32, 1) \to 32 \times 32$）仍会降低损失，而一个插值了 20 个带噪声点的高次多项式，会在新数据上失败。
:::

::: {.col .fig .big}
@fig:ch02-lr-miniature
:::
:::
:::

::: {.slide title="从第一性原理到可复用的训练流水线"}
[架构路线图]{.kicker}

::: {.cols .vc}
::: {.col}
- **理论与合成先知：**建立仿射模型、平方损失、正规方程和小批量 SGD，再对照已知的真实值 $(\mathbf{w}^*, b^*)$ 与噪声底 $\sigma^2/2$ 加以检验。
- **三层实现：**从零开始（from scratch）构建张量自动微分循环，解耦为 `Module` / `DataModule` / `Trainer`，并换入框架的稠密层（dense layer）与优化器。
- **泛化与权重衰减：**经由偏差–方差与 $K$ 折交叉验证诊断欠拟合（underfitting）与过拟合，并用 $\ell_2$ 岭（ridge）收缩来抑制共线（collinear）噪声。
:::

::: {.col .fig .big}
@fig:ch02-lr-roadmap
:::
:::
:::

::: {.slide title="贯穿全章的具体运行基准"}
[定量锚点]{.kicker}

::: {.cols .vc}
::: {.col}
- **投影与合成试验台：**三点直线 $(0,1),(1,1),(2,0)$ 给出 $\hat{\mathbf{w}} = (7/6, -1/2)^\top$，且 $\mathbf{X}^\top\mathbf{r} = \mathbf{0}$；在 $n = 1{,}000$ 个样例（example）上，取 $\mathbf{w}^* = (2, -3.4)^\top, b^* = 4.2, \sigma = 0.01$，损失从 $16.6$ 降到 $\sigma^2/2 = 5 \times 10^{-5}$。
- **多项式曲线拟合（$n = 20$）：**一条三次曲线的带噪声样本（sample）（$\sigma = 0.1$）：$1$ 次欠拟合，$3$ 次达到 $\sigma^2 = 0.01$，$19$ 次则爆炸。
- **高维岭回归（$d = 200, n = 300$）：**先验（prior）惩罚 $\lambda = \sigma^2/(n\tau^2) = 1/3$ 把有效参数收缩到 $\operatorname{df} \approx 127$。
:::

::: {.col .fig .big}
@fig:ch02-lr-benchmarks
:::
:::
:::

::: {.slide title="完整的监督学习循环"}
[端到端的视角]{.kicker}

本书其余部分的每一个模型——从多层感知机（multilayer perceptron）到 Transformer——都复用我们在本章构造的同一条流水线：

::: {.cols .vc}
::: {.col}
- **前向与损失（`Module`）：**把小批量输入 $\mathbf{X} \in \mathbb{R}^{|\mathcal{B}| \times d}$ 映射为预测 $\hat{\mathbf{y}}$，并计算带惩罚的经验损失（empirical loss） $L_{\mathcal{B}}(\mathbf{w}, b) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2$。
- **反向与更新（`Trainer`）：**经由反向模式（reverse-mode）自动微分对 $L_{\mathcal{B}}$ 求导，并按 $(\mathbf{w}, b) \leftarrow (\mathbf{w}, b) - \eta \nabla L_{\mathcal{B}}$ 更新参数。
- **验证与选择（`DataModule`）：**每一轮（epoch）之后跟踪留出风险（held-out risk），以便在不泄漏测试数据的情况下调节超参数（hyperparameter） $(\eta, |\mathcal{B}|, \lambda)$。
:::

::: {.col .fig}
![](../img/singleneuron.svg){.nostretch width=100%}
:::
:::

::: {.d2l-note .rule}
从神经网络的角度看，线性回归是单个全连接层（fully connected layer），具有 $d$ 个输入和 $1$ 个线性输出神经元（neuron）。
:::
:::
