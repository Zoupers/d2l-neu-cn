# 动力学：微分方程与生成流（Dynamics: Differential Equations and Generative Flows）
:label:`chap_mdl-dynamics`

残差网络（residual network）在每一层给输入加上一小段更新，梯度下降（gradient descent）一步一步把权重往下坡推，扩散模型（diffusion model）则沿一条学到的向量场（vector field）把噪声变成图像。这三者都在离散化微分方程（differential equation）——规定状态变化有多快的规则。由此立刻引出两个实际问题：采样器（sampler）最少能走多少步，以及怎样只凭示例图像就学到速度或得分（score）的方向？

逐步给训练图像加噪声，从反方向回答了第二个问题。尽管每一个含噪粒子都在不可预测地游荡，整团云的密度（density）却按确定性方式演化，而把这一演化倒过来，就能把高斯噪声变回数据。前面各章在这套机制前停住了：反向传播（backpropagation）对固定的计算图（computation graph）求导，而不是对常微分方程（ordinary differential equation, ODE）的解求导；静态概率并不跟踪移动中的密度；量级为 $\sqrt{\Delta t}$ 的布朗增量（Brownian increment）还会破坏普通的链式法则（chain rule）。

本章分三个阶段展开。第一，确定性常微分方程精确地、也数值地推动单个状态：衰减最快的模态（mode）给梯度下降和每一种显式 Runge–Kutta 求解器（explicit Runge–Kutta solver）的步长（step size）设了上限（:numref:`sec_mdl-euler-runge-kutta`），而更直的传输路径（transport path）则使少步生成成为可能（:numref:`sec_mdl-rectified-flow`）。途中，受驱动的线性常微分方程给出状态空间模型（state space model）的循环（recurrence）（:numref:`subsec_mdl-ode-driven-linear`，:numref:`sec_ssm`），深层残差网络（:numref:`sec_resnet`）则过渡到神经常微分方程（neural ODE）与连续正规化流（continuous normalizing flow）（:numref:`sec_mdl-neural-odes-cnf`）。第二，随机微积分（stochastic calculus）修好链式法则（:numref:`sec_mdl-sdes`），并通过 Fokker–Planck 方程（Fokker–Planck equation）跟踪云的密度，表明时间反演（time reversal）只需要*得分* $\nabla \log p_t$（:numref:`sec_mdl-fokker-planck-probability-flow`）。第三，对含噪对或插值对做最小二乘回归（least-squares regression），无需真实场标签，就能直接学到得分或边缘速度（marginal velocity）（:numref:`sec_mdl-score-matching-diffusion-flow`，:numref:`sec_mdl-flow-matching-transport`）。

直接奔向 :numref:`chap_diffusion` 的读者，第一遍可以跳过连续伴随方法（continuous adjoint method）（:numref:`sec_mdl-adjoint-method`）和最优传输（optimal transport）（:numref:`sec_mdl-ot-connection`）。这里的大多数实验在闭式向量场上检验采样器，以便干净地分离离散化误差（discretization error）。我们假定读者熟悉特征分解（eigendecomposition）（:numref:`sec_mdl-eigendecompositions`）、雅可比矩阵（Jacobian）（:numref:`subsec_mdl-jacobian`）以及高斯条件化（Gaussian conditioning），不要求测度论（measure theory）。

```toc
:maxdepth: 2

mdl-odes-solvers
mdl-numerical-solvers
mdl-neural-odes
mdl-sdes
mdl-fokker-planck-probability-flow
mdl-score-matching-diffusion-flow
mdl-flow-matching-transport
further-reading
```

## 符号（Notation） {.unnumbered}

:numref:`tab_mdl-dyn-notation` 列出从一节反复用到下一节的符号。每一节会重述它所需要的那些，并定义它只用一次的字母。表中某个字母若有两种含义，该行会说明每一种在何处成立。

:动力学一章的符号。
:label:`tab_mdl-dyn-notation`

| 符号 | 含义 | 首次使用 |
|----------|----------------|------|
| $\mathbf x(t)\in\mathbb R^d$, $\dot{\mathbf x}$ | 状态，及其对时间的导数 | :numref:`sec_mdl-odes-solvers` |
| $\mathbf x_0$ | $t=0$ 时的状态：一条轨迹（trajectory）的起点；对加噪过程，是一个数据点 | :numref:`sec_mdl-odes-solvers` |
| $\mathbf f(\mathbf x,t)$ | 常微分方程的向量场；随机微分方程（stochastic differential equation, SDE）的漂移（drift） | :numref:`sec_mdl-odes-solvers`；:numref:`sec_mdl-sdes` |
| $\Phi_t$; $\Phi_{s\to t}$ | 流映射（flow map），$\Phi_t(\mathbf x_0)=\mathbf x(t)$；从时刻 $s$ 的状态到时刻 $t$ 的状态的映射 | :numref:`sec_mdl-odes-solvers` |
| $L$ | $\mathbf f$ 的 Lipschitz 常数（Lipschitz constant） | :numref:`sec_mdl-odes-solvers` |
| $T$ | 终点时刻（时域，horizon） | :numref:`sec_mdl-odes-solvers` |
| $\mathbf A$; $\lambda_j=a_j+\mathrm i\,b_j$; $\mathbf V$, $\boldsymbol\Lambda$ | 线性场 $\dot{\mathbf x}=\mathbf A\mathbf x$ 的矩阵；它的特征值（eigenvalue）；特征向量（eigenvector）矩阵，特征值对角矩阵 | :numref:`sec_mdl-odes-solvers` |
| $\lambda$ | $\mathbf A$ 或某个雅可比矩阵的特征值；对逆向时间采样器，是它们注入的噪声幅度的倍数 $\lambda g$ | :numref:`sec_mdl-odes-solvers`；:numref:`sec_mdl-fokker-planck-probability-flow` |
| $\mathbf K$ | 旋转 $\dot{\mathbf x}=\mathbf K\mathbf x$ 的矩阵 $\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ | :numref:`sec_mdl-odes-solvers` |
| $\mathbf J$ | $\mathbf f$ 的雅可比矩阵 | :numref:`sec_mdl-odes-solvers` |
| $\mathbf x^\star$ | 场的不动点（fixed point），$\mathbf f(\mathbf x^\star)=\mathbf 0$；对梯度流（gradient flow），是损失的临界点（critical point） | :numref:`sec_mdl-odes-solvers` |
| $\mathbf u(t)$, $\mathbf B$ | 输入及其矩阵，出现在 $\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t)$ 中 | :numref:`sec_mdl-odes-solvers` |
| $h$, $t_n=nh$, $\mathbf x_n$ | 步长（在 :numref:`sec_mdl-sdes` 与 :numref:`sec_mdl-fokker-planck-probability-flow` 中写作 $\Delta t$）、时间网格、时刻 $t_n$ 的状态（精确值，或求解器的迭代点（iterate）） | :numref:`sec_mdl-odes-solvers`；:numref:`sec_mdl-euler-runge-kutta` |
| $\bar{\mathbf A}$, $\bar{\mathbf B}$ | 输入在 $h$ 上保持不变的精确一步，$\mathbf x_{n+1}=\bar{\mathbf A}\mathbf x_n+\bar{\mathbf B}\mathbf u_n$ | :numref:`sec_mdl-odes-solvers` |
| $R(z)$, $z=h\lambda$ | 求解器的稳定性函数（stability function） | :numref:`sec_mdl-euler-runge-kutta` |
| $\varepsilon_n$ | 全局误差（global error）$\lVert\mathbf x_n-\mathbf x(t_n)\rVert$ | :numref:`sec_mdl-euler-runge-kutta` |
| $\mathcal L$, $\eta$, $\mathbf H$ | 损失（loss）、学习率（learning rate）、海森矩阵（Hessian） | :numref:`sec_mdl-odes-solvers`；:numref:`sec_mdl-euler-runge-kutta` |
| $N$ | 走到终点时刻的步数：求解器步 $n=1,\ldots,N$，且 $Nh=T$（前两节也用 $n$ 表示这个数）；在 :numref:`sec_mdl-score-matching-diffusion-flow` 中还表示 DDPM 的噪声水平（noise level）$t=1,\ldots,N$ | :numref:`sec_mdl-neural-odes-cnf` |
| $\boldsymbol\theta$ | 网络参数（parameter） | :numref:`sec_mdl-neural-odes-cnf` |
| $\mathbf a(t)$ | 伴随状态（adjoint state） | :numref:`sec_mdl-neural-odes-cnf` |
| $p_t$ | 时刻 $t$ 状态的密度 | :numref:`sec_mdl-neural-odes-cnf` |
| $\boldsymbol\epsilon$ | 在 :numref:`sec_mdl-neural-odes-cnf` 中，迹估计器（trace estimator）的随机探针；从 :numref:`sec_mdl-sdes` 起，标准高斯噪声，如 $\mathbf x_t=\alpha_t\mathbf x_0+\sigma_t\boldsymbol\epsilon$，:numref:`sec_mdl-flow-matching-transport` 也把它写作 $\mathbf x_1$，即噪声端点 | :numref:`sec_mdl-neural-odes-cnf`；:numref:`sec_mdl-sdes` |
| $\mathbf X_t$（一维时为 $X_t$） | 随机过程（stochastic process）在时刻 $t$ 的状态，一个随机变量（random variable）；$\mathbf x$ 是它取到的一个值 | :numref:`sec_mdl-sdes` |
| $\mathbf W_t$ | 布朗运动（Brownian motion） | :numref:`sec_mdl-sdes` |
| $g$, $g(t)$; $\mathbf G$ | 随机微分方程的噪声幅度（它的扩散系数，diffusion coefficient），恒定或随时间变化；噪声矩阵 | :numref:`sec_mdl-sdes` |
| $\theta$ | OU 过程 $dX=-\theta X\,dt+g\,dW$ 的速率；在 :numref:`sec_mdl-neural-odes-cnf` 的标量例子里，是 $\dot x=\theta x$ 的参数 | :numref:`sec_mdl-neural-odes-cnf`；:numref:`sec_mdl-sdes` |
| $\alpha_t$, $\sigma_t$ | 给定 $\mathbf X_0$ 时 $\mathbf X_t$ 的均值因子与标准差（standard deviation）；$\sigma_t$ 是噪声水平 | :numref:`sec_mdl-sdes` |
| $\phi$ | 状态的光滑函数：Itô 公式（Itô's lemma）里的函数，以及 Fokker–Planck 方程背后的测试函数（test function）（别处表示角度） | :numref:`sec_mdl-sdes` |
| $\psi$ | 向量微积分（vector calculus）预备知识里的光滑标量场 | :numref:`sec_mdl-fokker-planck-probability-flow` |
| $\mathbf s_t=\nabla\log p_t$; $\mathbf s_{\boldsymbol\theta}$ | 得分；学到的得分 | :numref:`sec_mdl-fokker-planck-probability-flow`；:numref:`sec_mdl-score-matching-diffusion-flow` |
| $\mathbf u_t$; $\mathbf u_{\boldsymbol\theta}$ | 输运 $p_t$ 的速度（概率流速度），与输入 $\mathbf u(t)$ 无关；学到的速度 | :numref:`sec_mdl-fokker-planck-probability-flow`；:numref:`sec_mdl-flow-matching-transport` |
| $\mathbf j$ | 概率流密度（probability current） | :numref:`sec_mdl-fokker-planck-probability-flow` |
| $\bar t=T-t$ | 倒转的时钟 | :numref:`sec_mdl-fokker-planck-probability-flow` |
| $w_k$, $r_k(\mathbf x)$, $v_k$ | 混合权重（mixture weight）、责任（responsibility）、分量方差（component variance） | :numref:`sec_mdl-fokker-planck-probability-flow` |
| $\beta(t)$; $\beta_t$, $\bar\alpha_t$ | 方差保持（variance-preserving）随机微分方程的速率；DDPM 的噪声调度（noise schedule），约为 $\beta(t)$ 乘以步长（在 :numref:`sec_mdl-sdes` 中写作 $\beta_k$），及其连乘 $\bar\alpha_t=\prod_{s\le t}(1-\beta_s)$，即我们的 $\alpha_t^2$ | :numref:`sec_mdl-sdes`；:numref:`sec_mdl-score-matching-diffusion-flow` |
| $\bar{\mathbf x}_t$, $\bar\sigma_t$ | DDIM 坐标：重缩放后的点 $\mathbf x_t/\sqrt{\bar\alpha_t}$，以及它的噪声对信号之比 $\sqrt{(1-\bar\alpha_t)/\bar\alpha_t}$ | :numref:`sec_mdl-score-matching-diffusion-flow` |
| $w(t)$; $\gamma$ | 损失中噪声水平 $t$ 的权重；引导尺度（guidance scale） | :numref:`sec_mdl-score-matching-diffusion-flow` |
| $\pi$ | 耦合（coupling）：数据与噪声成对的联合律，也称配对（pairing） | :numref:`sec_mdl-flow-matching-transport` |
| $\mathrm i$, $\mathbf I$ | 虚数单位（正体），单位矩阵（identity matrix） | 贯穿全章 |

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §38]{.kicker}

动力学：微分方程、随机流与传输（Dynamics: Differential Equations, Stochastic Flows, and Transport）<br>**常微分方程与求解器 · 神经常微分方程 · Itô 随机微分方程 · Fokker–Planck 偏微分方程 · 得分匹配 · 流匹配**
:::
:::

::: {.slide title="深度学习为什么需要连续时间动力学（Why Deep Learning Needs Continuous-Time Dynamics）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **架构与优化器作为 Euler 步：** ResNet 块 $\mathbf{x}_{l+1} = \mathbf{x}_l + \mathbf{f}(\mathbf{x}_l)$（$h=1$）与梯度下降 $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla\mathcal{L}$（$h=\eta$）都是常微分方程的前向 Euler 步，上限为 $\eta < 2/\lambda_{\max}(\mathbf{H})$。
- **通过反转噪声做生成采样：** 加入布朗踢（$\sim \sqrt{dt}$）会经由 Fokker–Planck 偏微分方程（partial differential equation, PDE）确定性地平滑 $p_t(\mathbf{x})$，该方程可以从 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 反转到 $p_{\text{data}}$。
:::

::: {.col .fig .big}
@fig:ch38-dyn-unified-primitives
:::
:::
:::

::: {.slide title="第 §{num:chap_mdl-dynamics} 章的三阶段数学路线图（The Three-Stage Mathematical Roadmap of Chapter §{num:chap_mdl-dynamics}）"}
[本章架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **阶段 1：确定性常微分方程与流（§§{sec_mdl-odes-solvers}–§{num:sec_mdl-neural-odes-cnf}）：** Picard–Lindelöf 唯一性、矩阵指数（matrix exponential）$e^{\mathbf{A}t}$、Runge–Kutta 稳定性 $R(h\lambda)$、连续伴随常微分方程，以及 Liouville 迹法则 $\frac{d}{dt}\log p_t = -\operatorname{tr}\mathbf{J}$。
- **阶段 2：随机微积分与密度流（§§{sec_mdl-sdes}–§{num:sec_mdl-fokker-planck-probability-flow}）：** 二次变差（quadratic variation）$(dW)^2 = dt$、Itô 公式、OU 高斯核、Fokker–Planck 偏微分方程、Anderson 逆向随机微分方程，以及概率流常微分方程（probability-flow ODE）。
- **阶段 3：学习生成场（§§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}）：** Vincent 去噪得分匹配（denoising score matching）、Tweedie 公式（Tweedie's formula）、DDPM/DDIM、条件流匹配（Conditional Flow Matching），以及 Reflow。
:::

::: {.col .fig .big}
@fig:ch38-dyn-three-stage-roadmap
:::
:::
:::

::: {.slide title="锚定本章的具体运行基准（Concrete Running Benchmarks Anchoring the Chapter）"}
[教学线索]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性与刚性常微分方程：** 平面螺旋汇（$\lambda = -0.5 \pm \mathrm{i}$）与刚性双模态衰减（$\mathrm{diag}(-50, -1)$）检验 $e^{\mathbf{A}t}$、RK4 的阶、伴随，以及显式步长上限。
- **随机与多峰基准：** Ornstein–Uhlenbeck 随机微分方程（$dX = -\theta X\,dt + g\,dW$）与双峰高斯混合检验精确转移核（transition kernel）、得分、逆向随机微分方程，以及 DDIM 跨步。
- **二维传输基准：** 与 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 配对的双月（two-moons）检验交叉线段、条件流匹配地板 $C$，以及 Reflow 拉直。
:::

::: {.col .fig .big}
@fig:ch38-dyn-five-benchmarks
:::
:::
:::

::: {.slide title="统一方程：粒子、密度、反演（Unifying Equations: Particles, Densities, Reversal）"}
[核心词典]{.kicker}

::: {.cols .vc}
::: {.col}
- **正向与逆向随机微分方程：** $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ 经由 $d\mathbf{X} = [\mathbf{f} - g^2\nabla\log p_t]\,dt + g\,d\bar{\mathbf{W}}$ 反转。
- **确定性概率流常微分方程：** $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\nabla\log p_t(\mathbf{x})$ 共享全部边缘分布 $p_t(\mathbf{x})$。
- **关键恒等式：** 把 $\tfrac12 g^2\Delta p_t = \nabla\cdot(p_t \cdot \tfrac12 g^2\nabla\log p_t)$ 改写，就把拉普拉斯扩散（Laplacian diffusion）变成沿得分场的确定性传输。
:::

::: {.col .fig .big}
@fig:ch38-dyn-four-equations-bridge
:::
:::
:::

::: {.slide title="第 §{num:chap_mdl-dynamics} 章的预备知识与阅读路径（Prerequisites and Reading Paths Through Chapter §{num:chap_mdl-dynamics}）"}
[学习指南]{.kicker}

::: {.cols}
::: {.col}
- **数学预备知识：** 特征分解与谱范数（spectral norm）（§{chap_mdl-linear-algebra}），多元雅可比矩阵、散度（divergence）与分部积分（integration by parts）（§{chap_mdl-calculus}），以及高斯条件期望（§{chap_mdl-probability-statistics}）。不要求测度论。
- **优化与状态空间模型路径（§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}）：** 覆盖状态空间模型（Mamba/S4）的精确零阶保持（zero-order hold）离散化、动量（momentum）中的非正规瞬态增长，以及梯度下降中的数值刚性（numerical stiffness）。
:::

::: {.col}
- **通往扩散与流模型的快车道：** 阅读 **§{sec_mdl-odes-solvers}–§{num:sec_mdl-euler-runge-kutta}** 以了解流与 Runge–Kutta 求解器，阅读 **§{sec_mdl-sdes}** 以了解 Itô 公式与 Ornstein–Uhlenbeck 核，阅读 **§{sec_mdl-fokker-planck-probability-flow}** 以了解逆向时间随机微分方程与概率流常微分方程，并阅读 **§{sec_mdl-score-matching-diffusion-flow}–§{num:sec_mdl-flow-matching-transport}** 以了解得分匹配（score matching）与流匹配（flow matching）。
- **可选深入：** 第一遍走向图像生成时，可以跳过连续伴随方法（**§{sec_mdl-neural-odes-cnf}**）和 Wasserstein 最优传输理论（**§{sec_mdl-flow-matching-transport}**）。
:::
:::
:::
