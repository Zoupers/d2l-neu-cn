# 优化算法（Optimization Algorithms）
:label:`chap_optimization`

前面各章中的每一个深度网络（deep network），都是用一套标准的训练配方（training recipe）训练出来的——例如带动量（momentum）$0.9$ 的小批量（minibatch）随机梯度下降（stochastic gradient descent, SGD），或者带线性预热（warmup）与余弦衰减（cosine decay）的 AdamW（:numref:`sec_training_recipes`）。一次训练（training）若发散到 `nan`，我们就降低学习率（learning rate）；进展若停滞，我们就调整调度（schedule）或批量大小（batch size）。本章打开优化器（optimizer）的黑箱，回答三个实际问题：是什么决定了最大的安全学习率，以及低于它时的收敛（convergence）速度；现代训练配方的每一个组成部分如何重塑更新步（update step）；随着模型（model）和批量大小增长，这些超参数（hyperparameter）必须如何缩放（scale）。

梯度下降（gradient descent）本身早于现代计算：Augustin-Louis Cauchy 在 1847 年提出它，用来计算行星轨道；1951 年，Herbert Robbins 与 Sutton Monro 分析了带噪声观测下的求根（root-finding），其步长（step size）逐步衰减。不论经典设定还是现代设定，任何基于梯度的优化器都受两个根本障碍的限制：

1. **病态条件（ill-conditioning）：** 当曲率（curvature）不均时，损失（loss）曲面在某些方向上弯得很陡、在另一些方向上弯得很缓；学习率只要小到能沿最陡方向保持稳定（stable），沿最平方向的进展就会极其缓慢。
2. **梯度噪声（gradient noise）：** 梯度是从有限的小批量估计出来的，而不是来自完整的数据集（dataset），因此每一次更新都带有采样方差（sampling variance），恒定步长的迭代点（iterate）也就无法在最小值（minimum）处安定下来。

![这两个障碍出现在同一条山谷上，横穿方向的曲率是沿谷方向的 $20$ 倍（$\kappa = 20$）。左：梯度下降在陡方向上来回折返，沿平方向缓缓爬行。右：梯度带有噪声，步长又保持恒定，迭代点能够到达最小值，却从不安下来；它们在噪声球（noise ball）里游荡（虚线椭圆：两个标准差（standard deviation））。](../img/mdl-opt-two-obstacles.svg)
:label:`fig_opt_two_obstacles`

:numref:`fig_opt_two_obstacles` 在同一条二维山谷上展示了这两个障碍。现代优化器的每一项设计都针对其中之一，途径是下面三根杠杆（lever）：

* **步方向（step direction）：** 动量（:numref:`sec_momentum`）、自适应（adaptive）逐坐标（coordinate-wise）方法，例如自适应矩估计（Adam）与 AdamW（:numref:`sec_adam`），以及矩阵（matrix）级的正交化（orthogonalization）方法，例如 Muon（:numref:`sec_muon`），都用经过预条件（preconditioning）或平滑处理的方向取代原始梯度，从而沿病态山谷行进得更快。
* **步长调度（step-size schedule）：** 学习率预热、余弦或线性衰减，以及预热–平稳–衰减（warmup–stable–decay, WSD）调度（:numref:`sec_scheduler`），用以在早期的快速穿越与最终的低噪声之间权衡（trade-off）。
* **小批量大小与缩放：** 临界批量大小（critical batch size）（:numref:`sec_batch_size`）决定更大的小批量从何时起不再减少优化步数；极大更新参数化（Maximal Update Parametrization）（$\mu\text{P}$，:numref:`sec_scaling`）则使在小型代理模型（proxy model）上调好的学习率，得以直接迁移（transfer）到宽得多的网络。

我们建立每一种方法时，都把一个解析（analytical）模型与系统的实证测量配对：模型是一条条件数（condition number）为 $\kappa = 20$ 的二维二次（quadratic）山谷，测量则来自 :numref:`sec_test_models` 引入的两个神经网络（neural network）基准（benchmark），即卷积分类器（convolutional classifier）`FashionCNN` 与字节级（byte-level）Transformer 语言模型（language model）`TinyLM`。最后，:numref:`sec_practice` 把梯度裁剪（gradient clipping）、权重平均（weight averaging）和超参数缩放组合成一套端到端（end-to-end）方案，用来配置并诊断大规模训练运行。

本章假定读者已经熟悉梯度、对称（symmetric）矩阵的特征值（eigenvalue），以及基本的小批量随机梯度下降（:numref:`subsec_linear-regression-minibatch-sgd`）。在能直接指导超参数选择的地方，我们给出简明推导，并把更长的数学证明留到 :numref:`chap_mdl-optimization`。教科书、论文与实践者手册的带注参考文献，集中收录在 :numref:`sec_optimization-further-reading`。

```toc
:maxdepth: 2

gd
sgd
test-models
momentum
adam
muon
lr-scheduler
batch-size
scaling
practice
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9]{.kicker}

优化算法：几何、随机性与缩放（Optimization Algorithms: Geometry, Stochasticity, and Scaling）<br>**病态条件 · 梯度噪声 · 动量 · AdamW 与 Muon · 调度 · 临界批量大小 · μP**
:::
:::

::: {.slide title="两个障碍限制着每一个深度学习优化器（Two Obstacles Limit Every Deep Learning Optimizer）"}
[核心问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **障碍 1 — 病态条件（$\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$）：**
  - 在 $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$（$\lambda_1 = 0.2, \lambda_2 = 4, \kappa = 20$）上，沿 $x_2$ 的稳定性把步长上限定为 $\eta < 2/\lambda_2 = 0.5$，迫使 $x_1$ 每步收缩 $<10\%$，误差（error）降到 $1\%$ 需要 $47$ 步。
- **障碍 2 — 小批量梯度噪声（$\operatorname{tr}(\boldsymbol{\Sigma})/b$）：**
  - 抽取 $b$ 个样本，会把恒定学习率下的迭代点困在一个平稳（stationary）的**噪声球**里，其方差为 $\eta\sigma^2 / (2\lambda b)$。
- **本章论点：** 现代优化器的每一根杠杆都针对这两个瓶颈（bottleneck）之一。
:::

::: {.col .fig .big}
@fig:ch09-opt-two-obstacles
:::
:::
:::

::: {.slide title="现代训练配方的三根设计杠杆（Three Design Levers of a Modern Training Recipe）"}
[架构框架]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 步方向与预条件（§§{sec_momentum}–§{num:sec_muon}）：**
  - 用动量速度（velocity）（$\mathbf{v}_t$）、逐坐标均方根归一化（root mean square normalization, RMS）（AdamW），或谱（spectral）正交化（$\mathbf{U}\mathbf{V}^\top$，Muon）取代 $-\nabla f(\mathbf{x})$。
- **2. 步长调度 $\eta_t$（§{sec_scheduler}）：**
  - 在预热期间抬升 $\eta_t$，将其引导到 $2/\eta_0$ 之下，维持较高的行进预算（travel budget）$B_T = \sum_t \eta_t$，并衰减至 $\eta_T \to 0$。
- **3. 批量大小、宽度（width）缩放与防护（§§{sec_batch_size}–§{num:sec_practice}）：**
  - 令 $b$ 与 $b_{\text{noise}}$ 相匹配，经由 $\mu\text{P}$（$\eta/m$）在不同宽度之间迁移学习率，并用全局范数裁剪（global-norm clipping）与权重指数移动平均（exponential moving average, EMA）加以防护。
:::

::: {.col .fig .big}
@fig:ch09-opt-three-levers
:::
:::
:::

::: {.slide title="从精确解析模型到神经基准（From Exact Analytical Models to Neural Benchmarks）"}
[教学方法]{.kicker}

::: {.cols .vc}
::: {.col}
- **解析二次函数与线性数据（§§{sec_gd}–§{num:sec_sgd}）：**
  - 在 $\kappa=20$ 的山谷与 NASA 翼型（airfoil）数据集（$n=1{,}500, d=6$）上，解出精确的稳定性上限（stability ceiling）、$\sqrt{\kappa}$ 临界阻尼（critical damping），以及额外损失（excess loss）$\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$。
- **两个互补的神经网络（§§{sec_test_models}–§{num:sec_practice}）：**
  - **`FashionCNN`（$421\text{K}$ 个参数）：** 多轮（epoch）图像分类（image classification），在 $b = 256$ 下 $2{,}000$ 步对应 $8.5$ 轮，并带有留出（held-out）测试准确率（accuracy）。
  - **`TinyLM`（$471\text{K}$ / $3.3\text{M}$ 个参数）：** WikiText-103 上的单遍（single-pass）字节级 Transformer，层间梯度差异（layer gradient spread）达 $40\times$。
:::

::: {.col .fig .big}
@fig:ch09-opt-four-testbeds
:::
:::
:::

::: {.slide title="第 §{num:chap_optimization} 章路线图：各节与核心不变量（Chapter §{num:chap_optimization} Roadmap: Sections and Core Invariants）"}
[本章地图]{.kicker}

::: {.cols .vc}
::: {.col}
- **基础与基准（§§{sec_gd}–§{num:sec_test_models}）：**
  - 稳定性 $\eta < 2/\lambda_{\max}$，稳定性边界（edge of stability）$\lambda_{\max} \approx 2/\eta$，噪声球 $\frac{\eta\sigma^2}{2\lambda b}$，计数地标（count landmark），以及 $3\times$ 多种子（multi-seed）阈值。
- **预条件方向（§§{sec_momentum}–§{num:sec_muon}）：**
  - 动量 $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$（$O(\sqrt{\kappa})$），AdamW 的时间尺度（timescale）$\tau = \frac{1}{\eta\lambda}$，以及 Muon 的 5 步 Newton–Schulz 正交化 $-\eta\mathbf{U}\mathbf{V}^\top$。
- **调度、缩放与操作（§§{sec_scheduler}–§{num:sec_practice}）：**
  - 预热加 WSD/余弦预算 $B_T$，临界批量大小 $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$，$\mu\text{P}$ 的隐藏层（hidden layer）学习率 $\eta/m$，裁剪（$\theta=1$），以及权重指数移动平均。
:::

::: {.col .fig .big}
@fig:ch09-opt-roadmap
:::
:::
:::

::: {.slide title="如何阅读第 §{num:chap_optimization} 章与数学附录（How to Navigate Chapter §{num:chap_optimization} and the Math Appendix）"}
[学习指南]{.kicker}

::: {.cols}
::: {.col}
- **实践者核心顺序（§{sec_gd}–§{sec_adam}、§{sec_scheduler}–§{sec_batch_size}、§{sec_practice}）：**
  - 掌握两个瓶颈（**§{sec_gd}–§{sec_sgd}**）、实验基准（**§{sec_test_models}**）、动量与 AdamW（**§{sec_momentum}–§{sec_adam}**）、学习率调度（learning-rate schedule）（**§{sec_scheduler}**）、临界批量大小（**§{sec_batch_size}**），以及生产诊断（production diagnostics）（**§{sec_practice}**）。
- **进阶缩放与矩阵方法（§{sec_muon}、§{sec_scaling}）：**
  - 阅读 **§{sec_muon}（Muon）** 中经由 Newton–Schulz 多项式（polynomial）实现的谱范数最速下降（spectral-norm steepest descent），以及 **§{sec_scaling}（规模放大（Scaling Up））** 中经由 $\mu\text{P}$ 跨宽度的零样本学习率迁移（zero-shot learning-rate transfer）。
:::

::: {.col}
- **与后续各章及证明的联系：**
  - `TinyLM`、它的 WikiText-103 字节加载器（byte loader），以及它的 AdamW/调度训练套件（harness），会在注意力（attention）、Transformer、状态空间模型（state space model）与性能（Performance）各章中再次出现。
  - 能直接指导超参数选择的简明推导写在正文里；完整的收敛证明与凸分析（convex analysis）则在 **第 §{num:chap_mdl-optimization} 章（*深度学习的数学：优化（Mathematics for Deep Learning: Optimization）*）**。
:::
:::

::: {.d2l-note}
**下一节（§{sec_gd} 地形与梯度下降（Landscapes and Gradient Descent））：** 方向曲率与条件数 $\kappa = \lambda_{\max}/\lambda_{\min}$ 如何决定最大稳定步长，以及稳定性边界。
:::
:::

