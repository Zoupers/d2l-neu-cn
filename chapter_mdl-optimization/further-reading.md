# 进一步阅读（Further Reading）
:label:`sec_mdl-optimization-further-reading`

本节指向本章之外，其主题也并非同样紧迫。其中五个直接关系到训练神经网络（neural network），因此我们把它们放在各自标题下最先：稳定性边界（edge of stability）、迭代点平均（iterate averaging）、插值（interpolation）、费舍尔矩阵（Fisher matrix），以及鞍点方法（saddle-point method）。其余主题来自经典优化与数值分析，随后是一般性的教科书、课程与综述；:numref:`sec_optimization-further-reading` 综述训练的实践一侧。书中其他地方都不依赖本节，尽可有选择地浏览。

## 梯度方法（Gradient Methods）

### 稳定性边界上的自稳定（Self-Stabilization at the Edge of Stability）

当你用全批量（full-batch）梯度下降（gradient descent）训练一个神经网络时，会发生一件出人意料的事：损失（loss）的锐度（sharpness）（它最大的海森矩阵（Hessian）特征值（eigenvalue））爬升到稳定性极限 $2/\eta$，然后就在它附近徘徊，而不是发散（diverge）:cite:`Cohen.Kaur.Li.ea.2021`。:numref:`subsec_mdl-edge-of-stability` 里的二次模型解释了这一行为的前一半，说明为什么一旦锐度越过 $2/\eta$，最高特征模态就会增长；然而纯粹的二次模型预言无界发散，无法解释是什么把锐度拉回来。:citet:`Damian.Nichani.Lee.2023` 通过在泰勒展开（Taylor expansion）里多保留一项来解开这个谜：沿最高特征向量（eigenvector）的三次项。一旦振荡沿该方向建立起来，这个三次耦合就把迭代点（iterate）推向锐度本身的梯度（gradient）。这把锐度重新压回 $2/\eta$ 之下，让振荡衰减，直到循环重复。没有三次项，振荡就会不受约束地增长。

### 最优多项式与共轭梯度（Optimal Polynomials and Conjugate Gradients）

考虑极小化一个二次函数 $f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$，其特征值落在 $[\mu, L]$ 里，极小化点（minimizer）是 $\mathbf{0}$。任何一阶方法，只要它的第 $k$ 步停留在迄今所见梯度的张成（span）之内，就会产生形如 $\mathbf{x}_k = p_k(\mathbf{A})\mathbf{x}_0$ 的迭代点，其中 $p_k$ 是次数至多为 $k$ 且满足 $p_k(0) = 1$ 的多项式。这样看来，在二次函数上设计一个快速梯度方法，等价于选择一个在区间 $[\mu, L]$ 上尽可能小的多项式。在整个区间上达到最小最大值的多项式，是一个缩放后的切比雪夫多项式（Chebyshev polynomial），其峰值是 $2\rho^k/(1 + \rho^{2k}) \approx 2\rho^k$，收缩因子恰好就是重球（heavy ball）里出现的那个 $\rho = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$（:numref:`subsec_mdl-momentum-acceleration`）。当维数 $d$ 相对 $k$ 很大时，特征值可以铺满整个区间，因此这个家族里没有任何方法能胜过那个最坏情形速率。共轭梯度（conjugate gradient）方法在实践中做得更好：每一步它都自动找出对*实际*矩阵 $\mathbf{A}$ 与起点 $\mathbf{x}_0$ 极小化 $f$ 的多项式，从不需要知道 $\mu$ 或 $L$，并且在精确算术下至多 $d$ 步终止。:citet:`Nocedal.Wright.2006`（第 5 章）推导了标准方法及其预条件（preconditioned）变体。

### 由半定规划认证的速率（Rates Certified by Semidefinite Programs）

用手证明紧的收敛速率出了名地精细。我们在 :numref:`subsec_mdl-convergence-rates` 里的手证给出每步收缩因子 $1 - \mu/L$，而该节引用的精确因子是 $(1 - \mu/L)^2$，它把所需步数减半。那个更紧的界来自一种称为*性能估计*（performance estimation）的技术。:citet:`Drori.Teboulle.2014` 不去用手寻找巧妙的代数技巧，而是把一个算法在全部 $L$-光滑（$L$-smooth）凸函数上的最坏情形性能，铸成关于其迭代点与梯度的格拉姆矩阵（Gram matrix）（全部两两点积的表）的一个优化问题。给该问题定界会引出一个小型半定规划（semidefinite program），其对偶解字面上产生一份可供人核验的证明。:citet:`Taylor.Hendrickx.Glineur.2018` 正是这样得到那个平方因子的。从控制论视角出发，:citet:`Lessard.Recht.Packard.2016` 把梯度看成一个线性动力系统内部未知的非线性，只受 $\mu$ 与 $L$ 约束，并用一个规模与步数无关、保持固定的半定规划来认证收敛速率。值得注意的是，同一套机器也会揭出反例：他们正是这样发现了重球方法不能收敛的那个函数（:numref:`subsec_mdl-momentum-acceleration`）。

## 随机与自适应方法（Stochastic and Adaptive Methods）

### 恒定步长下的平均（Averaging with a Constant Step）

如我们在 :numref:`subsec_mdl-stochastic-gradients` 所见，恒定步长的随机梯度下降（stochastic gradient descent, SGD）安定进一个与步长 $\eta$ 成正比的噪声底（noise floor）。随时间缩小 $\eta$ 会消除那个底，但也会放慢后期进展，并使调度对调参敏感。平均迭代点提供一条更干净的出路：单个迭代点继续在最小值附近弹跳，而它们的运行平均则抵消零均值噪声。:citet:`Polyak.Juditsky.1992` 表明，对步长衰减慢于 $1/k$ 所得到的迭代点做平均，达到渐近最优的协方差（covariance）。对最小二乘（least squares），:citet:`Bach.Moulines.2013` 更进一步，表明一个*恒定*步长已经足够：平均后的迭代点在 $n$ 个样本之后达到 $1/n$ 阶的误差，即便没有强凸性（strong convexity）。

### 插值（Interpolation）

经典随机优化假定，在最优点处，单个训练样本把参数拉向彼此冲突的方向，从而造成一个无法避免的噪声底。现代过参数化（overparameterized）神经网络常常运行在很不相同的体制里：当一个模型精确拟合每一个训练样本时，每一个逐样本梯度在极小化点处都消失。噪声底随之消失，而在强凸损失上，恒定步长的 SGD 无需任何方差缩减（variance reduction）就线性收敛（:numref:`sec_mdl-variance-reduction`）。:citet:`Ma.Bassily.Belkin.2018` 分析了最小二乘的这种插值体制，并识别出更大的小批量（minibatch）不再加速训练的临界批量大小（critical batch size）；耐人寻味的是，那个阈值由逐样本曲率（curvature）与全批量曲率之比支配，而不是由梯度噪声支配。在一条相关的*强增长条件*（strong growth condition）下——梯度方差按完整梯度范数（norm）的平方成比例缩小——SGD 甚至可以被加速到匹配动量速率 :cite:`Vaswani.Bach.Schmidt.2019`。

### 费舍尔矩阵与高斯–牛顿矩阵（The Fisher and the Gauss–Newton Matrix）

诸如 K-FAC 这样的二阶近似（:numref:`subsec_mdl-preconditioning-ladder`）旨在近似费舍尔信息矩阵（Fisher information matrix）
$\mathbf{F} = \mathbb{E}[\nabla\log p\,\nabla\log p^\top]$，其中期望（expectation）从模型自身的预测分布抽取标签 :cite:`Amari.1998,Martens.Grosse.2015`。对 softmax 交叉熵（cross-entropy）与平方误差这类标准损失，$\mathbf{F}$ 与高斯–牛顿矩阵（Gauss–Newton matrix） $\mathbf{J}^\top\mathbf{H}_{\mathrm{out}}\mathbf{J}$ 重合，其中 $\mathbf{H}_{\mathrm{out}}$ 是损失关于网络输出的海森矩阵。更一般地，只要网络输出参数化一个指数族似然的自然参数，这条恒等式就成立（:numref:`sec_mdl-exponential-family`）。实践中一个常见陷阱是代入*经验*费舍尔，它对同样的外积（outer product）按真实数据集标签平均，而不是从模型抽样。它计算更便宜，并且在代码库里常常被标成“Fisher”，然而一般说来它既不等于真正的费舍尔，也不等于高斯–牛顿矩阵 :cite:`Martens.2020`。

### 镜像下降（Mirror Descent）

在 AdaGrad 的度量观点里（:numref:`subsec_mdl-per-coordinate`），步长用一个二次欧氏范数来度量。那种几何适合像 $\mathbb{R}^d$ 这样的无约束空间，那里所有方向看起来都一样；但在概率单纯形（probability simplex）上就显得别扭，那里坐标必须保持非负并且和为一，乘法更新远更自然。镜像下降（mirror descent）通过把梯度步近端形式里的平方距离 $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ 换成一个 Bregman 散度（Bregman divergence）
$D_\phi(\mathbf{x}, \mathbf{y}) = \phi(\mathbf{x}) - \phi(\mathbf{y}) - \nabla\phi(\mathbf{y})^\top(\mathbf{x} - \mathbf{y})$
来改写梯度下降的几何 :cite:`Nemirovski.Yudin.1983,Beck.Teboulle.2003`。把 $\phi$ 选成负熵，就把更新变成指数梯度法则 $x_i \leftarrow x_i e^{-\eta g_i} / \sum_j x_j e^{-\eta g_j}$。当梯度逐坐标有界时，这一选择把 :numref:`subsec_mdl-per-coordinate` 里定义的遗憾（regret），在 $d$ 维单纯形上从投影梯度下降的 $\sqrt{d}$ 缩放，改进到温和得多的 $\sqrt{\log d}$。

## 约束与对偶（Constraints and Duality）

### 鞍点方法（Saddle-Point Methods）

我们在拉格朗日对偶（Lagrangian duality）里遇到的鞍点（saddle point）（:numref:`subsec_mdl-strong-duality`）也直接作为双人博弈的均衡出现，包括生成对抗网络（GAN）训练（:numref:`sec_basic_gan`）。不幸的是，对一方同时做梯度下降、对另一方做梯度上升的朴素策略表现很差：在简单的双线性博弈 $xy$ 上，对每一个正步长它都从鞍点向外螺旋（练习 :exref:`ex_mdl-lagrangian-duality-descent-ascent`）。外梯度（extragradient）方法通过向前看一步来打破这种螺旋：它先走一个试探步，在那个前瞻点求梯度，再从原来的迭代点施加那个梯度。在梯度 Lipschitz 的凸–凹问题上，其平均迭代点以速率 $O(1/k)$ 收敛 :cite:`Nemirovski.2004`。乐观方法以一半的梯度代价达到类似的稳定效果，办法是把上一步的梯度当作试探梯度的廉价代理来复用；:citet:`Daskalakis.Ilyas.Syrgkanis.ea.2018` 把这个想法成功地用于稳定 GAN 训练。

### 问题类别与内点法（Problem Classes and Interior-Point Methods）

我们在 :numref:`subsec_mdl-worked-duals` 里用手求解的对偶问题是二次规划（quadratic program），它们位于凸优化类别的一条标准嵌套层级之内：线性规划（linear program）、二次规划、二阶锥规划（second-order cone program），以及半定规划。现代内点法（interior-point method）以多项式时间把所有这些类别求解到高精度。它们并不直接处理不等式 $g_i(\mathbf{x}) \le 0$，而是给目标加上一个光滑的对数障碍 $-\tfrac1s\sum_i \log(-g_i(\mathbf{x}))$，并在 $s$ 增长时跟踪无约束极小化点，描出通向边界的*中心路径*（central path）。沿这条路径的每一点，量 $-1/(s\,g_i(\mathbf{x}))$ 自动构成对偶可行乘子，对 $m$ 个约束认证一个 $m/s$ 的对偶间隙（duality gap）。这给出我们在 :numref:`sec_mdl-lagrangian-duality` 里用手建造的最优性证书的自动化版本 :cite:`Boyd.Vandenberghe.2004,Nesterov.2018`。

### 算子分裂与 ADMM（Operator Splitting and ADMM）

:numref:`subsec_mdl-proximal-operators` 的近端梯度步处理一个光滑损失加上单独一个简单的非光滑惩罚。许多结构化问题则具有复合形式 $\min_{\mathbf{x}} f(\mathbf{x}) + h(\mathbf{A}\mathbf{x})$，其中两项都凸并且可能非光滑；它的 Fenchel 对偶是 $\max_{\mathbf{y}} -f^*(-\mathbf{A}^\top\mathbf{y}) - h^*(\mathbf{y})$ :cite:`Rockafellar.1970`。为了把两项解耦以便各自单独处理，我们引入辅助变量 $\mathbf{z} = \mathbf{A}\mathbf{x}$，并给拉格朗日函数（Lagrangian）加上二次惩罚 $\tfrac{\tau}{2}\|\mathbf{A}\mathbf{x} - \mathbf{z}\|^2$。交替地对 $\mathbf{x}$ 极小化、再对 $\mathbf{z}$ 极小化（这归结为对 $h$ 的一个近端步），最后对 $\mathbf{y}$ 走一个对偶上升步，就得到交替方向乘子法（alternating direction method of multipliers, ADMM），它对每一个 $\tau > 0$ 都收敛。:citet:`Boyd.Parikh.Chu.ea.2011` 表明这种分裂如何自然地把大型优化问题分布到多台机器上，而 :citet:`Parikh.Boyd.2014` 提供常见正则化子与约束的闭式近端算子（proximal operator）的一份方便目录。

### Frank–Wolfe 方法（The Frank–Wolfe Method）

投影梯度下降要求在每一次迭代都投影到约束集上。对一个盒子或一个 $\ell_2$ 球这毫不费力，但在一个核范数球（nuclear-norm ball）上（奇异值（singular value）之和至多为给定界的矩阵），一次投影就要花一次完整的奇异值分解（singular value decomposition, SVD）。Frank–Wolfe 方法 :cite:`Frank.Wolfe.1956` 完全避开投影，改为在约束集上极小化目标的一个线性近似：它找出 $\mathbf{s}_k = \operatorname{argmin}_{\mathbf{s} \in C} \nabla f(\mathbf{x}_k)^\top\mathbf{s}$，并取凸组合（convex combination） $\mathbf{x}_{k+1} = (1 - \gamma_k)\mathbf{x}_k + \gamma_k\mathbf{s}_k$，步长 $\gamma_k = 2/(k + 2)$。在核范数球上，这个线性子问题只需要梯度的最高奇异向量对，而在概率单纯形上它归结为找出单独一个最小坐标。该方法在直径为 $D$ 的集合上以速率 $O(LD^2/k)$ 收敛，并且作为额外好处，量 $\nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{s}_k)$ 在每一步都给出 $f(\mathbf{x}_k) - f^\star$ 的一个上界，无需额外计算 :cite:`Jaggi.2013`。

## 浮点（Floating Point）

### 概率舍入误差分析（Probabilistic Rounding-Error Analysis）

:numref:`subsec_mdl-catastrophic-cancellation` 里的最坏情形求和界，在 $n$ 项依次相加时按 $nu$ 线性增长，然而实践中测得的舍入误差通常小得多。原因是最坏情形分析假定每一个单独的舍入误差都推向同一个对抗方向。:citet:`Higham.Mary.2019` 改为把单个舍入误差建模为独立、零均值的随机变量，并证明以高概率成立的 $\sqrt{n}\,u$ 阶界，与实验中通常见到的随机游走相消相符。同样重要的是，他们的分析澄清了乐观的 $\sqrt{n}\,u$ 行为何时垮掉：每当舍入误差强相关时，正如该小节里 $10^7$ 个 $0.1$ 的和，那里很长一段加法都朝同一方向舍入。

### 增长因子与迭代精化（Growth Factors and Iterative Refinement）

在 :numref:`subsec_mdl-conditioning-revisited` 里，我们指出带部分主元的 LU 分解在实践中是后向稳定的。严格说来，它的后向误差被 $n$ 的一个低次多项式乘以 $\rho_n u$ 所界，其中*增长因子*（growth factor） $\rho_n$ 度量消元过程中产生的最大中间元素与 $\mathbf{A}$ 的最大元素之比。在最坏情形下，Wilkinson 那个著名的病态矩阵把 $\rho_n$ 一直推到 $2^{n-1}$。然而对真实计算中遇到的几乎每一个矩阵，$\rho_n$ 都保持适中；如果你需要铁一般的保证，QR 分解以大约两倍的算术代价彻底消除指数增长 :cite:`Higham.2002,Trefethen.Bau.1997`。要在不必处处支付双精度的情况下恢复高精度，混合精度迭代精化在 fp32 里便宜地分解 $\mathbf{A}$，在 fp64 里求残差，并用低精度因子求解一个校正；:numref:`sec_mdl-numerical-stability-conditioning` 的最后一道练习确定 $\mathbf{A}$ 可以病态到何种程度，这个基本循环才会停滞。把低精度因子改用作 GMRES 内部的预条件子（preconditioner）——GMRES 是一般线性系统的一种迭代求解器——能把混合精度精化推到条件数（condition number）严重得多的矩阵 :cite:`Carson.Higham.2018`。

## 一般优化资源（General Optimization Resources）

**书籍**

- [Convex Optimization — Boyd & Vandenberghe](https://web.stanford.edu/~boyd/cvxbook/)：凸集与凸函数、对偶（duality），以及内点法，并有免费 [PDF](https://web.stanford.edu/~boyd/cvxbook/bv_cvxbook.pdf)；:numref:`sec_mdl-convexity`、:numref:`sec_mdl-constrained-optimization-duality` 与 :numref:`sec_mdl-lagrangian-duality` 的参考。
- [Numerical Optimization — Nocedal & Wright (2nd ed., Springer)](https://doi.org/10.1007/978-0-387-40065-5)：线搜索（line search）、信赖域（trust region）、拟牛顿法与共轭梯度方法，以及约束优化，比 :numref:`sec_mdl-gradient-based-optimization`、:numref:`sec_mdl-curvature-methods` 与 :numref:`sec_mdl-constrained-optimization-duality` 更深入。
- [Lectures on Convex Optimization — Nesterov (2nd ed., Springer)](https://doi.org/10.1007/978-3-319-91578-4)：复杂度界与加速一阶方法，以及 :numref:`sec_mdl-gradient-based-optimization` 与 :numref:`sec_mdl-convexity` 所引用的一般证明。
- [Optimization for Data Analysis — Wright & Recht (Cambridge, 2022)](https://www.cambridge.org/core/books/optimization-for-data-analysis/C02C3708905D236AA354D1CE1739A6A2)：面向数据分析的梯度、加速、随机与坐标方法，是 :numref:`sec_mdl-gradient-based-optimization` 到 :numref:`sec_mdl-adaptive-stochastic-methods` 的配套读物。
- [Accuracy and Stability of Numerical Algorithms — Higham (2nd ed., SIAM)](https://doi.org/10.1137/1.9780898718027)：舍入误差分析、求和，以及线性系统与最小二乘的条件性（conditioning）（:numref:`sec_mdl-numerical-stability-conditioning`）。
- [Mathematics for Machine Learning — Deisenroth, Faisal & Ong](https://mml-book.github.io/)：关于梯度下降、约束优化与凸性的一章免费、自洽的内容。

**课程与视频讲座**

- [Stanford EE364a: Convex Optimization I — Boyd](https://web.stanford.edu/class/ee364a/)：Boyd 与 Vandenberghe 教材的幻灯片、作业与软件，并有 [2023 年讲座视频](https://www.youtube.com/playlist?list=PLoROMvodv4rMJqxxviPa4AmDClvcbHi6h)（:numref:`sec_mdl-convexity`、:numref:`sec_mdl-lagrangian-duality`）。
- [CMU 10-725: Convex Optimization — Tibshirani](https://www.stat.cmu.edu/~ryantibs/convexopt/)：面向机器学习的幻灯片与课堂笔记，覆盖次梯度（subgradient）、近端与随机方法、对偶，以及 ADMM，并有 [2016 年秋季讲座视频](https://www.youtube.com/playlist?list=PLjbUi5mgii6AVdvImLB9-Hako68p9MpIC)（:numref:`sec_mdl-stochastic-gradient-methods`、:numref:`sec_mdl-constrained-optimization-duality`、:numref:`sec_mdl-lagrangian-duality`）。

**教程、笔记与综述**

- [Why Momentum Really Works — Goh (Distill)](https://distill.pub/2017/momentum/)：动量在凸二次函数上的交互图（:numref:`subsec_mdl-momentum-acceleration`）。
- [Optimization Methods for Large-Scale Machine Learning — Bottou, Curtis & Nocedal](https://arxiv.org/abs/1606.04838)：大规模学习中随机梯度方法的理论（:numref:`sec_mdl-stochastic-gradient-methods`）。
- [An overview of gradient descent optimization algorithms — Ruder](https://www.ruder.io/optimizing-gradient-descent/)：动量、Nesterov 加速、AdaGrad、RMSProp 与 Adam 并排比较（:numref:`sec_mdl-adaptive-stochastic-methods`）。
- [What Every Computer Scientist Should Know About Floating-Point Arithmetic — Goldberg](https://doi.org/10.1145/103162.103163)：IEEE 格式、舍入与相消（cancellation）（:numref:`sec_mdl-numerical-stability-conditioning`）。
- [Optimization (Chapter 5), Patterns, Predictions, and Actions — Hardt & Recht](https://mlstory.org/optimization.html)：监督学习中优化的一份简明叙述（:numref:`sec_mdl-gradient-based-optimization`、:numref:`sec_mdl-stochastic-gradient-methods`）。

[讨论](https://d2l.discourse.group/t/36861)
