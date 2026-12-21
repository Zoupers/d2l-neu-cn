# 优化（Optimization）
:label:`chap_mdl-optimization`

本书里的每一个神经网络（neural network）都由同一个基本循环训练：算出损失（loss）的梯度（gradient），朝相反方向迈一步，再重复。在 :numref:`chap_optimization` 里，我们从经验上看到了动量（momentum）、自适应步长（adaptive step size）和学习率调度（learning-rate schedule）在真实网络上对这个循环做了什么，留下三个问题没有回答。为什么学习率（learning rate）存在一个硬上限？为什么一步明明安全地低于这个上限，进展仍然慢得令人痛苦？以及为什么梯度噪声（gradient noise）会让一次训练（training）安定不下来？

优化理论把每一个问题都系到目标的几何上。最陡的曲率（curvature）决定最大的安全步长（step size）；最陡曲率与最平曲率之比决定迭代次数；而凸性（convexity）决定一个驻点（stationary point）是否全局最优。贯穿本章，我们回到那只窄碗 $\tfrac12(x_1^2 + 1000\,x_2^2)$，它在一个方向上比另一个方向陡一千倍：沿陡壁保持安全的步长，几乎推不动迭代点（iterate）沿平坦山谷前进。:numref:`chap_optimization` 侧重实践与测量，本章则给出自洽的证明与背后的几何。

本章分三部分展开。在精确梯度下，:numref:`sec_mdl-gradient-based-optimization` 证明步长上限与迭代次数，并说明动量如何用曲率比的平方根取代曲率比本身，而 :numref:`sec_mdl-convexity` 确立驻点何时是全局极小值（global minimum）；介于二者之间，:numref:`sec_mdl-curvature-methods` 覆盖主动建模曲率的牛顿法（Newton's method）、拟牛顿法（quasi-Newton）与信赖域（trust-region）方法。转向带噪声的梯度，:numref:`sec_mdl-stochastic-gradient-methods` 说明固定步长的随机梯度下降（stochastic gradient descent, SGD）为何停在与步长成正比的噪声底（noise floor）上，而 :numref:`sec_mdl-adaptive-stochastic-methods` 则对照重球动量（heavy-ball momentum）检验逐坐标缩放与 AdamW。最后，:numref:`sec_mdl-constrained-optimization-duality` 与 :numref:`sec_mdl-lagrangian-duality` 展开 KKT 条件（KKT conditions）、投影（projection）、近端步（proximal step），以及范数预算背后的对偶（duality）（:numref:`sec_weight_decay`），而 :numref:`sec_mdl-numerical-stability-conditioning` 分析浮点精度、相消（cancellation）与条件性（conditioning）（:numref:`sec_numerics`）。

我们假定读者熟悉梯度与海森矩阵（Hessian）（:numref:`sec_mdl-multivariable_calculus`）以及特征分解（eigendecomposition）（:numref:`sec_mdl-eigendecompositions`）。因为深度网络的损失既不是全局光滑的，也不是凸的，我们的定理充当局部模型（local model），每一节都会明确指出它们的限度；内点法（interior-point method）与算子分裂（operator-splitting）方法在 :numref:`sec_mdl-optimization-further-reading` 中综述。

```toc
:maxdepth: 2

mdl-gradient-based-optimization
mdl-curvature-methods
mdl-convexity
mdl-stochastic-gradient-methods
mdl-adaptive-stochastic-methods
mdl-constrained-optimization-duality
mdl-lagrangian-duality
mdl-numerical-stability-conditioning
further-reading
```

## 符号（Notation） {.unnumbered}

贯穿本章，我们沿用 :numref:`tab_mdl-opt-notation` 所汇总的约定。每一节会重述它最常用的符号，而只属于某一节的记号，则在它首次出现处引入。

:优化章的符号。星号 $\star$ 标记一个最优，星号 $*$ 标记一个凸共轭。矩阵用黑体。
:label:`tab_mdl-opt-notation`

| 符号 | 含义 |
|:--|:--|
| $f$, $\ell(\mathbf{w})$ | 目标；作为权重函数的训练损失 |
| $\mathbf{x}^\star$, $f^\star$ | 一个极小化点与最小值 |
| $\nabla f$, $\nabla^2 f$, $\mathbf{g}_k$ | 梯度、海森矩阵；第 $k$ 步所用的梯度（或一个随机梯度） |
| $L$, $\mu$ | 光滑性与强凸性常数，$\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$ |
| $\kappa = L/\mu$; $\kappa(\mathbf{A})$ | 问题的条件数（condition number）；矩阵的条件数，$\sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$ |
| $\lambda_i$, $\lambda_{\max}(\mathbf{A})$ | 海森矩阵或二次型矩阵 $\mathbf{A}$ 的特征值（eigenvalue） |
| $\eta$, $\beta$ | 步长（学习率）；动量系数 |
| $k$, $t$ | 迭代指标；自适应方法里的优化器（optimizer）步 |
| $\epsilon$ | 目标精度；在 Adam 里，使除法保持有限的常数 |
| $n$, $d$, $\mathcal{B}$, $b$ | 样本数；变量数；一个小批量（minibatch）及其大小 |
| $\boldsymbol{\Sigma}$ | 逐样本梯度的协方差（covariance） |
| $\mathbf{m}_t$, $\mathbf{v}_t$; $\beta_1$, $\beta_2$ | Adam 的一阶矩与二阶矩估计；它们的衰减率 |
| $\mathbf{P}$ | 预条件子（preconditioner）：步是 $-\eta\,\mathbf{P}^{-1}\mathbf{g}$ |
| $g_i$, $h_j$ | 不等式约束 $g_i(\mathbf{x}) \le 0$；等式约束 $h_j(\mathbf{x}) = 0$ |
| $\lambda$, $\nu$ | 不等式约束与等式约束的乘子；$\lambda$ 也给衰减项 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 加权 |
| $\mathcal{L}$, $q$ | 拉格朗日函数（Lagrangian）；对偶函数（dual function） |
| $p^\star$, $d^\star$ | 原问题与对偶问题的最优值 |
| $f^*$ | $f$ 的凸共轭（convex conjugate） |
| $\Pi_C$, $\mathrm{prox}_\psi$ | 到集合 $C$ 上的欧氏投影；$\psi$ 的近端算子（proximal operator） |
| $u$, $\varepsilon_{\mathrm{mach}}$ | 一种浮点格式的单位舍入（unit roundoff）与机器精度（machine epsilon），$u = \varepsilon_{\mathrm{mach}}/2$ |

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35]{.kicker}

深度学习的数学：优化（Mathematics for Deep Learning: Optimization）<br>**光滑性 · 条件数 · 动量 · 曲率 · 凸性 · 随机噪声 · 预条件 · 对偶 · 数值**
:::
:::

::: {.slide title="每一个训练循环留下的三个问题（Three Questions Every Training Loop Leaves Open）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么存在一个硬性的步长上限？** 沿最陡方向迈过 $2/L$，会越过山谷壁并增大损失。
- **为什么安全的步仍在爬行？** 当曲率相差 $\kappa = L/\mu$ 时，最陡的壁给 $\eta$ 设上限，而最平的方向停滞。
- **为什么小批量噪声停在 $f^\star$ 之上？** 恒定步长的 SGD 安定进一个平稳的噪声球（noise ball），损失 $\propto \eta\sigma^2/b$。
:::

::: {.col .fig .big}
@fig:ch35-opt-three-questions
:::
:::
:::

::: {.slide title="贯穿基准：一条病态山谷（The Running Benchmark: An Ill-Conditioned Valley）"}
[统一线索]{.kicker}

::: {.cols .vc}
::: {.col}
我们把每一条定理都对照 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$（$\mu = 1, L = 1000, \kappa = 1000$）来检验：

- **一阶缩放：** 固定步长的梯度下降（gradient descent）需要 $6{,}908$ 步（$O(\kappa)$），而重球与 Nesterov 动量需要 $315$–$508$ 步（$O(\sqrt{\kappa})$）。
- **预条件对旋转：** 精确的牛顿法 $1$ 步完成。对齐的 Adam 在 $22$–$48$ 步内达到 $f < 10^{-8}$，这项测试梯度下降要 $6{,}160$ 步，但 $45^\circ$ 旋转会破坏对角缩放。
- **随机噪声底：** 恒定步长的 SGD（$\eta = 10^{-3}, \sigma^2 = 1$）停在损失 $7.5 \times 10^{-4}$。
:::

::: {.col .fig .big}
@fig:ch35-opt-benchmark-valley
:::
:::
:::

::: {.slide title="第 §{num:chap_mdl-optimization} 章的架构：三个核心部分（Architecture of Chapter §{num:chap_mdl-optimization}: Three Core Parts）"}
[本章路线图]{.kicker}

::: {.cols .vc}
::: {.col}
- **第一部分：精确梯度与几何（§§{sec_mdl-gradient-based-optimization}–§{num:sec_mdl-convexity}）：** $L$-光滑（$L$-smooth）的下降引理（descent lemma）、$\kappa$ 对 $\sqrt{\kappa}$ 的动量定律、牛顿法/BFGS/信赖域，以及凸性保证。
- **第二部分：随机与自适应方法（§§{sec_mdl-stochastic-gradient-methods}–§{num:sec_mdl-adaptive-stochastic-methods}）：** $1/b$ 方差定律、平稳噪声底、Robbins–Monro 调度、AdamW，以及矩阵预条件（K-FAC、Muon）。
- **第三部分：约束、对偶与数值（§§{sec_mdl-constrained-optimization-duality}–§{num:sec_mdl-numerical-stability-conditioning}）：** KKT 条件、投影、近端 ISTA、Fenchel 对偶，以及浮点条件性。
:::

::: {.col .fig .big}
@fig:ch35-opt-chapter-architecture
:::
:::
:::

::: {.slide title="核心数学量与符号（Core Mathematical Quantities and Notation）"}
[符号参考]{.kicker}

::: {.cols}
::: {.col}
- **曲率与条件性：**
  - $L$, $\mu$：光滑性上限与强凸性下限，$\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$。
  - $\kappa = L/\mu$：问题的条件数；对矩阵 $\mathbf{A}$，$\kappa(\mathbf{A}) = \sigma_{\max}(\mathbf{A})/\sigma_{\min}(\mathbf{A})$。
  - $\mathbf{P}$：把步重新缩放为 $-\eta \mathbf{P}^{-1}\mathbf{g}_k$ 的预条件子矩阵。
- **随机与自适应状态：**
  - $\boldsymbol{\Sigma}$, $b$：逐样本梯度协方差与小批量大小（噪声功率 $\operatorname{tr}\boldsymbol{\Sigma}/b$）。
  - $\mathbf{m}_t, \mathbf{v}_t$：带衰减因子 $\beta_1, \beta_2$ 的一阶矩与二阶矩移动平均。
:::

::: {.col}
- **约束、对偶与算子：**
  - $g_i(\mathbf{x}) \le 0$, $h_j(\mathbf{x}) = 0$：带乘子 $\lambda_i \ge 0$ 与 $\nu_j$ 的不等式约束与等式约束。
  - $\mathcal{L}$, $q$, $p^\star$, $d^\star$：拉格朗日函数、对偶函数、原最优与对偶最优（$d^\star \le p^\star$）。
  - $f^*$, $\Pi_C$, $\mathrm{prox}_\psi$：凸共轭、到 $C$ 上的欧氏投影，以及近端算子。
- **浮点精度：**
  - $\varepsilon_{\mathrm{mach}} = 2^{-p}$, $u = 2^{-p-1}$：$p$ 位尾数（mantissa）下的机器精度与单位舍入。
:::
:::
:::

::: {.slide title="如何阅读本章（How to Navigate This Chapter）"}
[学习指南]{.kicker}

::: {.cols .vc}
::: {.col}
- **必不可少的核心（§{sec_mdl-gradient-based-optimization} 与 §{sec_mdl-convexity}）：** 从这里开始，掌握 $2/L$ 步长上限、$\sqrt{\kappa}$ 动量加速、切线下界、Jensen 不等式，以及全局收敛速率。
- **深度学习的主力（§{sec_mdl-stochastic-gradient-methods} 与 §{sec_mdl-adaptive-stochastic-methods}）：** 接着阅读 SGD 噪声底、余弦/WSD 调度、Adam 的尺度不变性、解耦的 AdamW，以及 Muon。
- **按需深入（§{sec_mdl-curvature-methods}、§§{sec_mdl-constrained-optimization-duality}–§{num:sec_mdl-numerical-stability-conditioning}）：** 查阅 L-BFGS/信赖域、KKT/投影/ISTA、Fenchel 对偶，以及 `bf16` 数值稳定性（numerical stability）。
:::

::: {.col .fig .big}
@fig:ch35-opt-study-roadmap
:::
:::
:::
