# 进一步阅读（Further Reading）
:label:`sec_mdl-linear-algebra-further-reading`

这一节把本章发展的线性代数接到数值分析、随机矩阵理论和深度学习的应用上，随后是一份经过挑选的教材与课程清单，覆盖本章的核心材料。如果你的主要兴趣是深度学习，就从随机投影、迭代求解器、随机矩阵与可训练深度，以及草图开始，然后跳到最后两条，关于低秩（low-rank）注意力和谱范数（spectral norm）优化器。本书其他地方都不依赖这一节。

## 几何与线性映射（Geometry and Linear Maps）

### 其他内积：核方法（Other Inner Products: Kernel Methods）

:numref:`subsec_mdl-nearest-mean` 的最近均值规则通过单独一次点积（dot product），把一幅测试图像与两个类平均比较，从而对它分类，这迫使决策边界是一张平坦的超平面（hyperplane）。只要一个类是弯曲的，或者分裂成若干簇，这种简单性就垮掉，区分 T 恤（t-shirt）与衬衫（shirt）时就是这样。核方法（kernel method）保持完全相同的几何规则，只改变内积（inner product）：我们把 $\mathbf{x}\cdot\mathbf{x}_i$ 换成一个相似函数 $k(\mathbf{x},\mathbf{x}_i)$，它对应于某个另外的、可能无穷维的特征空间里的一个真正的内积。类平均变成那个隐藏空间里的一个均值，每一个训练样本以权重 $k(\mathbf{x},\mathbf{x}_i)$ 投票，而得到的边界可以在原来的输入空间里自由弯曲。追问哪些训练点实际上需要非零权重，就直接通向支持向量机（support vector machine）。:citet:`Scholkopf.Smola.2002` 用这个分类器开启他们的书，并从它建立起核方法的完整理论。

### 随机投影（Random Projections）

在 :numref:`sec_mdl-geometry-linear-algebraic-ops` 中，我们看到高维空间 $\mathbb{R}^d$ 里的随机方向几乎彼此正交（orthogonal）。令人惊讶的是，这个几何上的怪癖让我们不必看数据就能缩小一个数据集的维数。Johnson–Lindenstrauss 引理 :cite:`Johnson.Lindenstrauss.1984` 保证，对任何一组 $n$ 个点，乘上一个适当缩放的随机高斯（Gaussian）矩阵，映到量级为 $\varepsilon^{-2}\log n$ 的 $k$ 维，就以很高的概率把全部 $\binom{n}{2}$ 个成对距离保持在 $1\pm\varepsilon$ 的因子之内。与主成分分析（principal component analysis，PCA）（:numref:`subsec_mdl-pca`）不同，随机投影（random projection）完全与数据无关，而它的目标维数 $k$ 甚至不依赖于所处的环境维数 $d$。因此当 $d$ 远远大于 $\varepsilon^{-2}\log n$ 时，这个技巧最划算。:citet:`Dasgupta.Gupta.2003` 给出一个短得惊人的证明，常数是显式的，而 :citet:`Vershynin.2018` 把这条引理放进随机向量的集中理论的更广背景里。

### 大规模地求解线性方程组（Solving Linear Systems at Scale）

在 :numref:`subsec_mdl-numerical-issues` 中，我们经由 LU 分解（LU factorization）求解线性方程组，并指出一个大的稀疏（sparse）矩阵的逆（inverse）通常是稠密（dense）的。为什么带部分选主元（partial pivoting）的高斯消元（Gaussian elimination）在浮点（floating-point）算术里如此可靠，尽管存在病态的最坏情形矩阵？:citet:`Trefethen.Bau.1997` 对最坏情形与实践稳定性之间的这道鸿沟给出一个发人深省的解释，而 :citet:`Higham.2002` 提供权威的舍入误差分析。

在大规模上，稀疏求解器从不构造 $\mathbf{A}^{-1}$，并且常常完全避免构造稠密的 LU 因子。稀疏直接法仔细地重排未知数，使消元引入尽可能少的新非零元。迭代法再进一步，只通过矩阵–向量乘积 $\mathbf{A}\mathbf{x}$ 来访问矩阵，很像幂迭代（power iteration）（:numref:`subsec_mdl-power-iteration`）。当 $\mathbf{A}$ 是对称正定（positive definite）时，:citet:`Hestenes.Stiefel.1952` 的共轭梯度（conjugate gradient）法在 $k$ 步之后，把误差在 $\mathbf{A}$ 所诱导的范数（norm）里至少缩小一个因子 $2\bigl((\sqrt\kappa-1)/(\sqrt\kappa+1)\bigr)^k$，其中 $\kappa$ 是 :numref:`subsec_mdl-condition-number` 中的条件数（condition number）。:citet:`Golub.Van-Loan.1996` 详尽地处理共轭梯度及其亲属。

### 缩并顺序与张量分解（Contraction Order and Tensor Decompositions）

:numref:`subsec_mdl-einsum` 的 `einsum` 记号指定若干张量（tensor）缩并（contraction）的数学结果，但它把成对缩并按什么顺序执行留了下来。这个选择可以造成巨大的差别：对 $n\times n$ 矩阵，计算 $(\mathbf{A}\mathbf{B})\mathbf{x}$ 大约要 $n^3$ 次乘法，而 $\mathbf{A}(\mathbf{B}\mathbf{x})$ 只要 $2n^2$ 次。当涉及许多因子时，选择最便宜的顺序变成对加括号方式的一次搜索，`np.einsum(..., optimize=True)` 和 `opt_einsum` 包 :cite:`Smith.Gray.2018` 把这件事自动化。

低秩近似的想法也从矩阵延伸到更高阶的张量，尽管有一个令人清醒的陷阱。一个三路张量可以写成秩一外积（outer product）之和 $\mathbf{a}_i\otimes\mathbf{b}_i\otimes\mathbf{c}_i$（CP 分解），写成一个小的核心张量沿每个模乘上一个因子矩阵（Tucker 分解），或者写成一串三路核心（:citet:`Oseledets.2011` 的张量列（tensor train））。不幸的是，一般而言没有任何像 Eckart–Young 定理那样干净的东西对张量成立：确定 CP 秩是 NP 难的，而给定 CP 秩的最佳近似甚至可能不存在。:citet:`Kolda.Bader.2009` 的综述是 CP 与 Tucker 分解及其算法的标准指南。

## 特征值与谱（Eigenvalues and Spectra）

### 在实践中计算特征值（Computing Eigenvalues in Practice）

五次或更高次的一般多项式的根没有根式公式，因此每一个实用的特征求解器都必须迭代。更糟的是，没有任何生产用的库去构造 :numref:`subsec_mdl-finding-eigenvalues` 的特征多项式（characteristic polynomial），因为一个多项式的根可以对其系数里微小的舍入误差异常敏感。取而代之的是，`eig` 先施加正交的相似（similar）变换，把矩阵化成 Hessenberg 形（Hessenberg form）（第一条次对角线之下处处为零），这要 $O(n^3)$ 次运算。然后它运行移位 QR 算法：把 $\mathbf{H}-\mu\mathbf{I}=\mathbf{Q}\mathbf{R}$ 分解，构造 $\mathbf{R}\mathbf{Q}+\mu\mathbf{I}$，再重复。每一步都是一次相似变换，因此特征值（eigenvalue）从不改变，而次对角元缩向零，对角线揭示谱（一个实矩阵的复共轭对落进 $2\times 2$ 的对角块）。对对称（symmetric）矩阵，Hessenberg 形是三对角的，而 `eigh` 利用这个结构取得大幅加速。:citet:`Trefethen.Bau.1997` 从子空间上的幂迭代干净地导出 QR 算法，:citet:`Golub.Van-Loan.1996` 提供生产工程的细节。

### 伪谱与 Kreiss 矩阵定理（Pseudospectra and the Kreiss Matrix Theorem）

在 :numref:`subsec_mdl-pseudospectra` 中，我们看到对一个非正规矩阵，单位圆盘内部的特征值并不阻止 $\|\mathbf{A}^k\|_2$ 里大的暂态增长。Kreiss 矩阵定理把伪谱（pseudospectrum）的视觉直觉变成一个定量的界。把 Kreiss 常数定义为 $K(\mathbf{A})=\sup_{|z|>1}(|z|-1)\|(z\mathbf{I}-\mathbf{A})^{-1}\|_2$，这条定理为任何一个 $n\times n$ 矩阵的最坏情形幂范数加括号：$K(\mathbf{A})\le\sup_k\|\mathbf{A}^k\|_2\le e\,n\,K(\mathbf{A})$。你可以在 :numref:`sec_mdl-spectra-in-practice` 的一道练习里证明下界；上界保证，一个伪谱紧紧贴着单位圆盘的矩阵不可能经历无界的暂态增长。:citet:`Trefethen.Embree.2005` 彻底发展这套理论，包括它在流体中的经典应用：即使每一个线性化的特征值都严格稳定，流动仍会转捩到湍流。

### 混合时间与谱隙（Mixing Times and the Spectral Gap）

在 :numref:`sec_mdl-eigendecompositions` 的两页马尔可夫链里，到平稳分布的距离每点击一次就缩小一个因子 4，因为第二个特征值是 $1/4$。一条一般的马尔可夫链需要多少步才能混合？对一条可逆链，令 $\lambda_\star$ 是除 $1$ 以外全部特征值中最大的模。到达平稳分布的全变差（total variation）距离 $\varepsilon$ 之内所需的步数，从上和从下都被 $1/(1-\lambda_\star)$ 的倍数界定，其中常数依赖于 $\varepsilon$ 和最小的平稳概率。对一条懒链——以至少 $1/2$ 的概率停留在当前状态的链——全部特征值都是非负的，因此 $\lambda_\star$ 不过是第二个特征值 $\lambda_2$。于是 Cheeger 不等式从两侧把谱隙（spectral gap） $1-\lambda_2$ 联系到这条链的*导率*（conductance），即离开任何一个子集的最小概率流相对于它的平稳质量。换句话说，你可以直接从图的瓶颈读出收敛速率。:citet:`Levin.Peres.2017` 把这套理论讲得非常清楚，同时还摆着 :numref:`subsec_mdl-pagerank` 从 :citet:`Horn.Johnson.2012` 引用的收敛结果。

### 随机矩阵与可训练深度（Random Matrices and Trainable Depth）

在 :numref:`subsec_mdl-jacobian-products` 中，我们观察到单个层的雅可比矩阵（Jacobian）的谱半径（spectral radius）并不控制一长串雅可比矩阵乘积的行为。那么，是什么决定一个非常深的网络能否从初始化开始训练？:citet:`Saxe.McClelland.Ganguli.2014` 精确求解深层线性网络的学习动力学，并表明正交的初始权重使训练时间与深度无关，而缩放的高斯权重使学习随深度增长而变慢。把分析推广到非线性网络，:citet:`Pennington.Schoenholz.Ganguli.2017` 用自由概率（free probability）计算输入–输出雅可比矩阵的完整奇异值（singular value）分布。他们表明，*动力等距*（dynamical isometry），即全部奇异值紧紧聚在 $1$ 附近的那个状态，可以用正交权重和 $\tanh$ 激活达到，但不能用 ReLU，而且在这个状态里初始化的网络在大深度上训练得快得多。

### 训练后权重的谱（Spectra of Trained Weights）

:numref:`subsec_mdl-sample-covariance-mp` 的 Marchenko–Pastur 定律描述一个纯粹独立噪声矩阵的奇异值谱，一个刚刚初始化的网络的权重矩阵就是这个样子。:citet:`Martin.Mahoney.2021` 把训练后的神经网络权重的谱与这条随机矩阵基线比较，并观察到训练既产生尖锐的离群值，也产生一条重的幂律（power law）尾。他们把尾的指数解释为隐式自正则的一个标志。尽管这种对 Marchenko–Pastur 的偏离在许多架构上一致地出现，用尾指数在不于测试数据上评估的情况下给模型质量排名，仍然是一种经验相关，而不是一条已证明的定理。

## 截断 SVD 之外的低秩（Low Rank Beyond the Truncated SVD）

### 矩阵补全与核范数（Matrix Completion and the Nuclear Norm）

一个电影评分矩阵可能只有百分之几的元素被观测到，而 Eckart–Young 定理（:numref:`subsec_mdl-eckart-young`）要求事先知道整个矩阵。矩阵补全弥合这道鸿沟，办法是最小化*核范数*（nuclear norm） $\|\mathbf{Z}\|_*=\sum_i\sigma_i$，它作为矩阵秩（rank）的一个凸替代，正如 $\ell_1$ 范数替代向量的稀疏性，同时受制于配上全部被观测的元素。:citet:`Candes.Recht.2009` 证明，这个凸优化问题以很高的概率，从远少于 $n^2$ 个随机观测的元素精确恢复一个底层的低秩矩阵，只要它的奇异向量（singular vector）铺在各个坐标上，而不是集中在少数尖峰上。Soft-Impute :cite:`Mazumder.Hastie.Tibshirani.2010` 求解这个问题的惩罚形式，交替一次填补步与奇异值的软阈值。

### CUR 分解与草图（CUR Decompositions and Sketching）

尽管截断奇异值分解（singular value decomposition, SVD）在近似误差上是最优的，它的奇异向量把所有的行和列混在一起，使它们难以解释，而计算一个 $m\times n$ 矩阵的完整 SVD 花费 $O(mn\min(m,n))$ 次运算。CUR 分解（CUR decomposition）改为用数据矩阵的实际列 $\mathbf{C}$ 和实际行 $\mathbf{R}$ 来构造近似，由一个小的核心矩阵 $\mathbf{U}$ 连接。在 :numref:`subsec_mdl-eckart-young` 中，我们看到挑选范数最大的列这种朴素策略输给截断 SVD 很多。:citet:`Mahoney.Drineas.2009` 表明如何补救：按列和行的*杠杆得分*（leverage score）抽样，即它们到前几个奇异向量上的投影（projection）长度的平方，就以很高的概率达到 Eckart–Young 误差的一个小的常数因子之内。

更广地说，:numref:`subsec_mdl-spectrum-control` 的随机值域寻找器 :cite:`Halko.Martinsson.Tropp.2011` 是*草图*（sketching）的一个例子：把一个大矩阵乘上一个薄的随机矩阵，并在小得多的草图上求解问题。:citet:`Woodruff.2014` 综述同一个想法如何加速最小二乘（least squares）和回归，从一个行数远少于原始数据集的草图返回一个最优的 $1+\varepsilon$ 因子之内的解。

### 适配器的变体（Adapter Variants）

LoRA（:numref:`subsec_mdl-low-rank-updates`）把它的低秩更新 $\mathbf{B}\mathbf{A}$ 初始化为 $\mathbf{B}=\mathbf{0}$ 和一个随机的 $\mathbf{A}$，这意味着最早的梯度步只通过一个与预训练权重无关的随机 $k$ 维子空间（subspace）看见输入。若干变体以简单的方式改变这个初始化或参数化。PiSSA :cite:`Meng.Wang.Zhang.2024` 把 $\mathbf{B}\mathbf{A}$ 初始化为预训练权重的秩为 $k$ 的截断 SVD，并冻结残差，因此微调立刻去适配原矩阵的主方向。DoRA :cite:`Liu.Wang.Yin.ea.2024` 把每一个权重列分解成一个标量幅度和一个单位方向，直接训练幅度，并且只把低秩更新用到方向上。

### 注意力中的低秩（Low Rank in Attention）

对一串 $n$ 个词元的自注意力（self-attention）形成一个 $n\times n$ 的分数矩阵，而注意力各章里的若干高效架构把那个矩阵或其键–值缓存换成一个低秩分解。线性注意力（:numref:`sec_windowed-linear-attention`）把注意力分数表达成特征的点积 $\phi(\mathbf{q})\cdot\phi(\mathbf{k})$，把分数矩阵的秩封顶在特征维数。多头潜变量注意力（:numref:`subsec_kv-cache-low-rank`） :cite:`DeepSeek-AI.2024` 压缩缓存，办法是每个词元存储单独一个低维潜向量，而不是为每一个头分别存储键和值。Linformer :cite:`Wang.Li.Khabsa.ea.2020` 从经验观察出发，即训练后的注意力矩阵的奇异值迅速衰减，并沿序列维把键和值投影到一个固定的长度。

### 其他范数下的最速下降（Steepest Descent under Other Norms）

在 :numref:`subsec_mdl-orthogonalized-updates` 中，我们计算了一个梯度矩阵的极因子 $\mathbf{U}\mathbf{V}^\top$。几何上，当步长用谱范数而不是欧几里得范数来度量时，这个矩阵就是最速下降（steepest descent）方向。:citet:`Bernstein.Newhouse.2024` 把这个观察变成深度学习优化器的一面统一的透镜：关掉它们的移动平均之后，Adam 化为符号下降（sign descent）（$\ell_\infty$ 范数下的最速下降），而 Shampoo 化为谱范数下的最速下降。从这个观点看，为每一层选择正确的范数是核心的设计决定，而更新规则自动跟着来。建立在这个想法上的谱范数优化器在 :numref:`sec_muon` 中展开。

## 书、课程与笔记（Books, Courses, and Notes）

**书**

- [机器学习中的数学（Mathematics for Machine Learning）](https://mml-book.github.io/) ，Deisenroth、Faisal 与 Ong 著：一本免费教材，其第 2 章（线性代数）、第 3 章（解析几何）和第 4 章（矩阵分解）从机器学习的视角覆盖本章的材料。
- [应用线性代数导论：向量、矩阵与最小二乘（Introduction to Applied Linear Algebra: Vectors, Matrices, and Least Squares）](https://web.stanford.edu/~boyd/vmls/) ，Boyd 与 Vandenberghe 著：一本免费的书，配有围绕最小二乘和数据组织的幻灯片与代码，与 :numref:`sec_mdl-geometry-linear-algebraic-ops` 和 :numref:`sec_mdl-svd-low-rank` 配合得很好。
- [线性代数导论，第 6 版（Introduction to Linear Algebra, 6th ed.）](https://math.mit.edu/~gs/linearalgebra/ila6/indexila6.html) 与 [线性代数与从数据中学习（Linear Algebra and Learning from Data）](https://math.mit.edu/~gs/learningfromdata/) ，Gilbert Strang 著：围绕列图像（column picture）和四个基本子空间搭建的经典导论，以及它以 SVD 为中心、面向数据分析和优化的配套。
- [线性代数应该这样学，第 4 版（Linear Algebra Done Right, 4th ed.）](https://linear.axler.net/) ，Sheldon Axler 著：对特征值、算子和谱定理（spectral theorem）（:numref:`sec_mdl-eigendecompositions`）的一种免费的、不用行列式（determinant）的处理。
- [数值线性代数（Numerical Linear Algebra）](https://people.maths.ox.ac.uk/trefethen/text.html) ，Trefethen 与 Bau 著：对条件、稳定性、QR 分解（QR decomposition），以及 `solve`、`eig` 和 `svd` 背后的浮点算法的一种易读的处理。

**课程与教程**

- [MIT 18.06 线性代数（MIT 18.06 Linear Algebra）](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/) 与 [MIT 18.065 数据分析、信号处理与机器学习中的矩阵方法（MIT 18.065 Matrix Methods in Data Analysis, Signal Processing, and Machine Learning）](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/) ，Gilbert Strang 讲授：完整的讲课课程，配有笔记和习题集。
- [线性代数的本质（Essence of Linear Algebra）](https://www.youtube.com/playlist?list=PLZHQObOWTQDPD3MizzM2xVFitgF8hE_ab) ，3Blue1Brown 制作，以及 [奇异值分解（Singular Value Decomposition）](https://www.youtube.com/playlist?list=PLMrJAkhIeNNSVjnsviglFoY2nXildDCcv) ，Steve Brunton 制作：关于线性映射、行列式、特征向量（eigenvector）和 SVD 的可视化讲座。
- [线性代数复习与参考（Linear Algebra Review and Reference）](https://cs229.stanford.edu/section/cs229-linalg.pdf) ，Kolter 与 Do 编写（Stanford CS229），以及 [沉浸式线性代数（Immersive Linear Algebra）](http://immersivemath.com/ila/index.html) ，Ström、Åström 与 Akenine-Möller 编写。

[讨论](https://d2l.discourse.group/t/36856)
