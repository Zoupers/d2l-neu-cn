# 线性代数（Linear Algebra）
:label:`chap_mdl-linear-algebra`

本书中的每一个神经网络（neural network），都由矩阵乘积搭建而成：线性层（linear layer）把它的输入乘上一个权重矩阵（weight matrix），注意力（attention）把查询（query）乘以键（key），循环网络（recurrent network）则在每一步把隐藏状态（hidden state）乘以同一个矩阵（matrix）。在 :numref:`sec_linear-algebra` 中，我们计算了这些乘积，却没有追问一个矩阵对它所作用的向量（vector）实际上*做*了什么。这个可选章节接手这个几何问题，证明也包括在内；正文没有任何一处依赖它，然而看见矩阵乘积背后的几何，会改变你阅读本书中几乎每一个模型（model）的方式。

考虑一幅映射到 256 个特征（feature）的 784 像素 Fashion-MNIST 图像。两幅图像有多相似，这一层丢掉多少信息，以及把同一个线性映射（linear map）连续施加五十次，又会发生什么？因为我们无法在 784 维中作图，答案来自把平面几何带进任意维度的代数。

一个复杂的矩阵，一旦沿着正确的方向去看，就会变得透明。1810 年前后，Gauss 用最小二乘（least squares）把小行星 Pallas 的轨道拟合到比未知量更多的观测之上；我们的第一节求解这个问题，最后一节又回到它。在标准正交（orthonormal）轴上，长度和角度归结为点积（dot product）；沿着特征向量（eigenvector），一个方阵（square matrix）把每个方向按单独一个标量（scalar）缩放；而在一对奇异基（singular basis）上，*任何*矩阵都分解成相互独立的拉伸。这些想法解释了注意力为什么把得分（score）除以 $\sqrt{d}$（:numref:`sec_attention-scoring-functions`），循环的梯度（gradient）何时爆炸（:numref:`sec_bptt`），以及一个低秩适配器（low-rank adapter）能够表示什么。

本章分两个阶段推进。首先，我们把矩阵施加一次：:numref:`sec_mdl-geometry-linear-algebraic-ops` 把长度、角度和正交投影（orthogonal projection）推广开来（给出一个子空间（subspace）中的最近点），而 :numref:`sec_mdl-linear-maps` 追踪哪些方向塌缩到零，以及一个映射何时可逆（invertible）。接下来，我们选择为这个矩阵量身定制的坐标：特征向量，以及对称（symmetric）矩阵的谱定理（spectral theorem）（:numref:`sec_mdl-eigendecompositions`），仅靠特征值（eigenvalue）会漏掉的非正规（non-normal）行为（:numref:`sec_mdl-spectra-in-practice`），以及对任意形状都成立的奇异向量（singular vector）与最优低秩（low-rank）截断（:numref:`sec_mdl-svd-low-rank`）。两个小矩阵贯穿全章，把我们按在具体例子上：$\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 有复特征值，剪切（shear） $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 的特征向量则张不成（span）整个平面。

初读时，尽可略过 $n$ 维行列式（determinant），以及 :numref:`sec_mdl-spectra-in-practice` 中关于 Gershgorin 圆盘（Gershgorin disc）、PageRank 和伪谱（pseudospectrum）的讨论。数值特征求解器（eigensolver）和线性求解器（linear solver）的综述见 :numref:`sec_mdl-linear-algebra-further-reading`。

```toc
:maxdepth: 2

mdl-geometry-linear-algebraic-ops
mdl-linear-maps
mdl-eigendecomposition
mdl-spectra-in-practice
mdl-svd-low-rank
further-reading
```

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §33]{.kicker}

线性代数：几何、谱与低秩结构（Linear Algebra: Geometry, Spectra, and Low-Rank Structure）<br>**投影 · 线性映射 · 特征分解 · 谱稳定性 · 奇异值分解**
:::
:::

::: {.slide title="深度学习为什么需要几何化的线性代数（Why Deep Learning Needs Geometric Linear Algebra）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **超越机械的乘法：** 从几何上看 $\mathbf{X}\mathbf{W}$，会揭示一层在 $\mathbb{R}^d$ 中保留、塌缩或放大了什么。
- **高维直觉：** 点积把长度、角度和正交阴影带进 784 像素的图像，或 4096 维的嵌入（embedding）。
- **选择自然的轴：** 矩阵沿着子空间的标准正交基、特征向量或奇异向量去看，就会变得透明。
:::

::: {.col .fig .big}
@fig:ch33-la-motivation-axes
:::
:::
:::

::: {.slide title="两阶段路线图：从单次映射到自然的轴（Two-Stage Roadmap: Single Maps to Natural Axes）"}
[章节结构]{.kicker}

::: {.cols .vc}
::: {.col}
- **阶段 1：标准坐标（§§{sec_mdl-geometry-linear-algebraic-ops}–§{num:sec_mdl-linear-maps}）：** 度量相似性，投影到子空间（$\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$，$\mathbf{A} = \mathbf{Q}\mathbf{R}$），并追踪幸存的维与塌缩的维（$\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$，$\det\mathbf{A}$）。
- **阶段 2：为矩阵量身定制的坐标（§§{sec_mdl-eigendecompositions}–§{num:sec_mdl-svd-low-rank}）：** 把反复施加的方阵映射对角化（diagonalize）（$\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$），分析幂迭代（power iteration）与非正规增长，并把任意 $m \times n$ 矩阵经由奇异值分解（singular value decomposition, SVD）作因子分解（$\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$）。
:::

::: {.col .fig .big}
@fig:ch33-la-roadmap-two-stage
:::
:::
:::

::: {.slide title="第 §{num:chap_mdl-linear-algebra} 章的三条标志性定理（Three Landmark Theorems of Chapter §{num:chap_mdl-linear-algebra}）"}
[核心理论]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 正交投影（$\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$）：** $S$ 中的最近点留下残差（residual） $\mathbf{y} - \mathbf{P}\mathbf{y} \perp S$，从而把最小二乘变成一个直角三角形。
- **2. 谱定理（$\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$）：** 每一个实对称矩阵都有实特征值，以及一组标准正交的特征基（eigenbasis）。
- **3. Eckart–Young–Mirsky（$\mathbf{A}_k$）：** 把奇异值分解在秩（rank） $k$ 处截断，就在谱范数（spectral norm）和 Frobenius 范数（Frobenius norm）下给出最优的秩 $k$ 逼近。
:::

::: {.col .fig .big}
@fig:ch33-la-three-theorems
:::
:::
:::

::: {.slide title="贯穿全章的矩阵与实证基准（Running Matrices and Empirical Benchmarks）"}
[教学线索]{.kicker}

::: {.cols .vc}
::: {.col}
- **具体的 $2 \times 2$ 测试矩阵：** 贯穿矩阵 $\mathbf{A}$（复 $\lambda = 2 \pm i$，$\det = 5$），亏损（defective）剪切 $\mathbf{T}$（$g = 1 < a = 2$，线性漂移），以及秩 $1$ 的奇异矩阵（singular matrix） $\mathbf{B}$。
- **真实的高维数据：** $\mathbb{R}^{784}$ 中的 Fashion-MNIST（最近均值超平面（hyperplane）达到 $92\%$；余弦并非各向同性），以及一张 $400 \times 500$ 的猫照片（秩 $20$ 的奇异值分解只占 $9\%$ 的存储，误差为 $8\%$）。
:::

::: {.col .fig .big}
@fig:ch33-la-running-benchmarks
:::
:::
:::

::: {.slide title="如何阅读本章（How to Navigate This Chapter）"}
[学习指南]{.kicker}

::: {.cols}
::: {.col}
- **第一遍的要点：** 把重点放在正交投影和 $1/\sqrt{d}$ 的注意力缩放（§{sec_mdl-geometry-linear-algebraic-ops}），列空间（column space）/ 零空间（null space）与秩–零化度（rank–nullity）（§{sec_mdl-linear-maps}），谱定理与正定性（positive definiteness）（§{sec_mdl-eigendecompositions}），幂迭代与瞬态增长（transient growth）（§{sec_mdl-spectra-in-practice}），以及完整的奇异值分解 / LoRA / 条件（conditioning）工作流（§{sec_mdl-svd-low-rank}）。
- **初读可以略过的部分：** 公理化的 $n$ 维置换行列式（§{sec_mdl-linear-maps}），以及 Gershgorin 圆盘、PageRank 和 $\varepsilon$-伪谱（§{sec_mdl-spectra-in-practice}），略过它们并不会丢掉主线。
:::

::: {.col}
- **实空间与复空间：** 我们全程在实向量空间 $\mathbb{R}^d$ 中工作，只在旋转或 $\mathbf{A}$ 这样的实矩阵迫使特征值成为复数时，才引入复数 $\mathbb{C}$。
- **数值上的心态：** 每一节都把精确的定理与浮点现实配在一起——为什么要把余弦裁剪到 $[-1, 1]$，为什么用 QR 分解（QR decomposition）/ 奇异值分解而不是正规方程（normal equation），为什么调用 `solve` 而不是 `inv`，以及为什么要对极小的奇异值（singular value）设阈值。
:::
:::

::: {.d2l-note}
**下一节（§{sec_mdl-geometry-linear-algebraic-ops} 向量、角度与投影（Vectors, Angles, and Projections））：** 点积如何把平面上的长度、角度、正交阴影和分离超平面推广到 784 维。
:::
:::
