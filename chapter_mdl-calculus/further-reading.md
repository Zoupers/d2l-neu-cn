# 进一步阅读（Further Reading）
:label:`sec_mdl-calculus-further-reading`

贯穿本章，我们在干净的假设下证明了主要结果，而深度学习的实践经常把这些假设弯过去：一个 ReLU 网络里满是尖锐的折点（kink），一条反向模式（reverse mode）的带很容易超出 GPU 内存，而一个千维的积分（integral）无法放到网格上。下面的短注总结这些假设垮掉时会发生什么，随后是一份精选的教科书、课程与教程，覆盖本章的核心材料。两个主题直接关系到日常训练，值得先读：保守场（conservative field），它解释穿过折点的反向传播（backpropagation）在什么意义上仍然合法；以及递归检查点（recursive checkpointing），它让长计算的内存保持可控。书中其他地方都不依赖本节。

## 折点处的导数（Derivatives at Kinks）

### 保守场（Conservative Fields）

如 :numref:`sec_mdl-single_variable_calculus` 所说明的，采用标准约定 $\mathrm{ReLU}'(0)=0$ 会导致一个古怪的反常：若把恒等函数写成 $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)=x$，反向传播在 $x=0$ 处返回斜率（slope） $0$，这个数既不是真导数（derivative），甚至也不是 $x$ 的一个合法次梯度（subgradient）。经典的次微分（subdifferential）解释不了这种行为，因为一旦组成函数不再凸，它们的和法则与链式法则（chain rule）只作为集合包含成立。为了填上这个缺口，:citet:`Bolte.Pauwels.2021` 引入*保守场*，即导数的集值推广，它们按构造服从链式法则，并在一个测度为零的集合之外处处与普通梯度（gradient）一致。在每个折点处任取一个固定的斜率，反向传播总是返回这样一个场的一个元素。为什么这个例外的折点集合小到无害？由拉德马赫定理（Rademacher's theorem）:cite:`Rademacher.1919`，$\mathbb R^n$ 上的每一个 Lipschitz 函数几乎处处可微，因此 ReLU 网络损失的折点占据一个测度为零的集合。

同一项工作解决了实践中的问题：由这些反向传播值驱动的随机梯度下降是否仍然收敛。对由标准神经网络层构成的损失，假设迭代有界，并且步长（step size）与梯度噪声满足通常的条件，迭代收敛到保守场包含零的临界点（critical point）集合。这个保证在精确算术下成立，而在有限精度浮点里，迭代实际上会落在折点上。:numref:`sec_mdl-single_variable_calculus` 报告这件事在三种数值精度下发生得多频繁，测量来自 :citet:`Bertoin.Bolte.Gerchinovitz.ea.2021`，并在他们 2023 年的勘误里作了更正，同时表明 $\mathrm{ReLU}'(0)$ 的选择最终对训练影响多么小。

### 次梯度方法（Subgradient Methods）

光滑优化依赖下降引理（descent lemma），它保证逆着梯度走一小步会降低目标。非光滑函数打破这个保证：在 $|x|$ 的极小值处，合法的次梯度 $\tfrac12$ 实际上指向上坡，如 :numref:`sec_mdl-single_variable_calculus` 所示。值得注意的是，次梯度方法仍然收敛，因为它的分析跟踪到一个极小化点的欧氏距离，而不是目标值本身。在递减步长满足 $\sum_t\eta_t=\infty$ 与 $\sum_t\eta_t^2<\infty$ 时，迄今见过的最好目标值收敛到最小值。要得到最优收敛速率，需要另一种调度：对一个凸函数，其次梯度的范数（norm）至多为 $G$，从距离一个极小化点 $R$ 处出发，常数步长 $R/(G\sqrt T)$ 使 $T$ 次迭代里最好的一次落在最小值的 $RG/\sqrt T$ 之内。当维数超过 $T$ 时，任何只依赖次梯度的方法都不能把这个速率改进超过一个常数因子 :cite:`Nesterov.2018`。次微分演算的系统发展，包括和法则何时以等式成立的精确条件，见 :citet:`Rockafellar.1970`。

## 向量与矩阵映射的导数（Derivatives of Vector and Matrix Maps）

### 向量值映射的中值定理（The Mean Value Theorem for Vector-Valued Maps）

在一维，:numref:`sec_mdl-single_variable_calculus` 的中值定理（mean value theorem）保证存在一个中间点 $\xi$，使得 $f(b)-f(a)=f'(\xi)(b-a)$。人们很容易以为同一条等式对向量值曲线 $\boldsymbol\gamma:\mathbb R\to\mathbb R^n$ 也成立，但它完全失败。取单位圆 $\boldsymbol\gamma(t)=(\cos t,\sin t)$：在 $t=2\pi$ 转完一圈后，曲线回到起点，因此 $\boldsymbol\gamma(2\pi)-\boldsymbol\gamma(0)=\mathbf 0$，然而速度 $\boldsymbol\gamma'(\xi)$ 具有单位长度，对任何 $\xi$ 都不是 $\mathbf 0$。在更高维里留下来的，只有*中值不等式*（mean value inequality），$\|\boldsymbol\gamma(b)-\boldsymbol\gamma(a)\|\le\sup_\xi\|\boldsymbol\gamma'(\xi)\|\,|b-a|$（:citet:`Rudin.1976` 的定理 5.19）。幸运的是，:numref:`sec_mdl-multivariable_calculus` 里的泰勒界从不需要这条定理的向量版本，因为它们把标量值损失限制到一条线段上，那里普通的单变量定理直接适用。

### 矩阵值映射的雅可比矩阵（Jacobians of Matrix-Valued Maps）

在 :numref:`sec_mdl-matrix-calculus` 里，我们对标量损失求导，因此每一个梯度都恰好与它的矩阵变量同形。然而一旦我们对一个矩阵值函数关于矩阵输入求导，完整的导数就变成一个四指标数组。保持代数线性而熟悉的标准办法，是用列堆叠算子 $\operatorname{vec}$ 把两个矩阵都展平，把四指标张量变成一个普通的雅可比矩阵（Jacobian）。在这份展平下，矩阵微分 $d\mathbf F=\mathbf A\,d\mathbf X\,\mathbf B$ 变成 $d\operatorname{vec}\mathbf F=(\mathbf B^\top\otimes\mathbf A)\,d\operatorname{vec}\mathbf X$，链式法则只是把克罗内克积（Kronecker product）乘起来。:citet:`Giles.2008b` 提供矩阵乘积、逆、行列式（determinant）以及标准矩阵分解的前向与反向微分法则的一份方便目录。

## 自动微分（Automatic Differentiation）

### 最优的雅可比累积（Optimal Jacobian Accumulation）

如 :numref:`sec_mdl-matrix-calculus` 所示，仅仅改变我们乘一条雅可比链的顺序，就可以把计算代价改变大约一个层宽的因子。对 $K$ 个因子的一条直线链，寻找最便宜的加括号方式是经典的矩阵链乘法问题，动态规划以 $O(K^3)$ 时间解决它。带分支与跳跃连接的一般计算图（computation graph）打开大得多的消元顺序空间：每一个中间节点都可以由把它入边与出边上的偏导数（partial derivative）乘起来来消去，顺序任意。寻找乘法次数最少的消元顺序原来是 NP 完全的 :cite:`Naumann.2008`。因此深度学习框架并不试图全局优化消元顺序；它们提供前向模式（forward mode）、反向模式，以及二者的复合，把模式的选择留给用户。:citet:`Griewank.Walther.2008` 在完全的一般性下发展顶点、边与面的消元，并评述导数编译器所用的启发式。

### 递归检查点（Recursive Checkpointing）

:numref:`sec_mdl-matrix-calculus-autodiff` 里的一层检查点方案把峰值激活内存降到 $T/s+s$ 个存储的状态，在最优块大小 $s$ 处达到 $2\sqrt T$，代价是额外一次前向传播（forward pass）:cite:`Chen.Xu.Zhang.ea.2016`。对很长的序列或展开的迭代求解器，即使 $O(\sqrt T)$ 的内存也可能太多。把同一个想法在每一段重算的片段内部递归地用下去，把内存一路降到 $O(\log T)$，同时需要 $O(T\log T)$ 的重算 :cite:`Griewank.1992`。当每一步的代价相同时，Griewank 的二项式检查点调度对任何固定的内存预算都可证最优 :cite:`Griewank.Walther.2008`。实践中，检查点工具对每一个标记的块实现一层检查点。

:begin_tab:`pytorch`
PyTorch 提供 `torch.utils.checkpoint`。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 提供 `tf.recompute_grad`。
:end_tab:

:begin_tab:`jax`
JAX 提供 `jax.checkpoint`；把这些块嵌套起来，就可以手工建造一份递归调度。
:end_tab:

### 泰勒模式（Taylor Mode）

把前向模式自动微分嵌套 $k$ 次来计算第 $k$ 阶方向导数（directional derivative）是浪费的，因为每一次嵌套都把状态加倍，每个值携带 $2^k$ 个分量。*泰勒模式*（Taylor mode）用截断幂级数 $a_0+a_1\varepsilon+\cdots+a_k\varepsilon^k$（满足 $\varepsilon^{k+1}=0$）代替对偶数（dual number），从而避免这次指数爆炸。每一个初等运算在一次扫描里传播全部 $k+1$ 个系数：乘法以 $O(k^2)$ 次运算对两条系数序列做卷积，而 $\exp$、$\log$ 与 $\sin$ 这样的超越函数来自同样 $O(k^2)$ 代价的递推 :cite:`Griewank.Walther.2008`。:numref:`sec_mdl-matrix-calculus-autodiff` 里关于在一次前向扫描中计算二阶导数的练习，就是 $k=2$ 的情形。

:begin_tab:`jax`
`jax.experimental.jet` 对任意阶 $k$ 实现泰勒模式。
:end_tab:

### 前向梯度（Forward Gradients）

反向模式微分要求存储一条中间值的带，而前向模式避开这条带，但每个输入参数需要一次扫描。:citet:`Baydin.Pearlmutter.Syme.ea.2022` 用一次沿着随机高斯切量（tangent） $\mathbf v\sim\mathcal N(\mathbf 0,\mathbf I)$ 的前向扫描，并取 $(\nabla\ell^\top\mathbf v)\,\mathbf v$ 作为随机梯度估计，从而同时避开两种代价。因为 $\mathbb{E}[\mathbf v\mathbf v^\top]=\mathbf I$，这个估计无偏，而对 $n$ 个参数，它的均方误差是 $(n+1)\|\nabla\ell\|^2$。内存带完全消失，但权衡很尖锐：典型的估计误差大约是真梯度范数的 $\sqrt n$ 倍，对小模型可以应付，在现代神经网络的规模上则贵得用不起。

## 积分（Integration）

### 勒贝格积分（The Lebesgue Integral）

黎曼积分（Riemann integral）把定义域划分成区间，这个策略在剧烈不连续的函数上垮掉：如 :numref:`sec_mdl-integral_calculus` 所示，有理数的指示函数的带标记的和永远安定不下来，甚至黎曼可积函数的逐点极限也不必仍然黎曼可积。勒贝格的洞察是切片值域而不是定义域：度量 $f$ 超过每一个高度水平的集合的大小，再把这些测度加起来。测度为零的集合，例如有理数，或极坐标里的射线 $\theta=0$，完全没有贡献，因此有理数的指示函数干净地积分为 $0$。:numref:`sec_mdl-integral_calculus` 与 :numref:`sec_mdl-expectation-gradients` 都不加证明地调用这套理论的三条主力定理：Fubini–Tonelli、 $n$ 维换元（change of variables），以及在无穷区域上的积分号下求导。三者都建立在单调收敛定理与控制收敛定理上，它们规定何时可以把极限与积分交换：若 $f_k\to f$ 逐点，并且 $|f_k|\le g$ 对单独一个可积函数 $g$ 成立，则 $\int f_k\to\int f$ :cite:`Folland.1999`。

### 拟蒙特卡洛（Quasi-Monte Carlo）

在 :numref:`subsec_mdl-monte-carlo` 里，我们比较了二阶网格（其误差按 $N^{-2/d}$ 衰减）与蒙特卡洛（Monte Carlo）积分（其误差按 $N^{-1/2}$ 衰减，与维数无关）。然而纯粹随机的样本不可避免地留下偶然的团块与空的缺口。*低偏差*（low-discrepancy）点集（例如 Sobol 序列、Halton 序列与格点法则）被构造来远更均匀地填满单位立方体，对有界变差（Hardy 与 Krause 的意义下）的被积函数达到误差 $O(N^{-1}(\log N)^d)$。纯粹作为最坏情形的保证，这个界令人清醒：忽略常数，它只有在 $d=2$ 时越过几千个点、在 $d=5$ 时越过 $10^{15}$ 个点之后，才降到 $N^{-1/2}$ 以下。实践中，拟蒙特卡洛即使在高维也常常胜过普通蒙特卡洛，通常是因为真实的被积函数一次主要只依赖于少数有效坐标。因为确定性点集不提供内建的误差条，*随机化拟蒙特卡洛*随机地平移或打乱这些点，使独立的重复给出无偏的方差（variance）估计。:citet:`Owen.2013` 在第 15–17 章覆盖确定性与随机化两种方法。

### 超出得分与路径式的梯度估计（Gradient Estimators beyond Score and Pathwise）

在 :numref:`sec_mdl-expectation-gradients` 里，我们推导了得分函数（score function）估计与路径式（pathwise）估计，并用常数基线（baseline）降低得分函数估计的方差。更精细的控制变量（control variate）利用模型本身的结构：REBAR :cite:`Tucker.Mnih.Maddison.ea.2017` 从得分函数估计里减去一个连续松弛的路径式梯度，再加回它的解析期望（expectation），在对离散随机变量保持估计无偏的同时降低方差。连续松弛本身，例如 Gumbel-softmax :cite:`Jang.Gu.Poole.2017,Maddison.Mnih.Teh.2017` 与直通估计（straight-through estimator）:cite:`Bengio.Leonard.Courville.2013`，以相对于原始离散目标引入偏差为代价，提供低方差。第三条途径，*测度值导数*（measure-valued derivative），把概率密度的导数表示成两个密度的缩放差，并通过从两者抽样来估计梯度。:citet:`Mohamed.Rosca.Figurnov.ea.2020` 把三个家族统一在一个框架里，并写明每一个适用的条件。

## 书籍、课程与教程（Books, Courses, and Tutorials）

**书籍**

- Deisenroth、Faisal 与 Ong 的 [Mathematics for Machine Learning](https://mml-book.github.io/)：第 5 章（“Vector Calculus”）涵盖机器学习里的梯度、雅可比矩阵与链式法则（:numref:`sec_mdl-single_variable_calculus` 与 :numref:`sec_mdl-multivariable_calculus`）。
- Gilbert Strang 的 [Calculus](https://ocw.mit.edu/courses/res-18-001-calculus-fall-2023/)（MIT OpenCourseWare）：一本免费教科书，其中关于积分、微积分基本定理（fundamental theorem of calculus）与多重积分的各章配合 :numref:`sec_mdl-integral_calculus`。
- Petersen 与 Pedersen 的 [The Matrix Cookbook](https://archive.org/details/imm3274)：一份矩阵导数恒等式的参考表，用于核实用微分法推导的结果（:numref:`sec_mdl-matrix-calculus`）。
- Griewank 与 Walther 的 [Evaluating Derivatives: Principles and Techniques of Algorithmic Differentiation](https://epubs.siam.org/doi/book/10.1137/1.9780898717761)，以及 Naumann 的 [The Art of Differentiating Computer Programs](https://epubs.siam.org/doi/book/10.1137/1.9781611972078)：关于前向模式与反向模式、向量–雅可比积（vector–Jacobian product, VJP）与雅可比–向量积（Jacobian–vector product, JVP）、检查点以及导数编译器的标准专著（:numref:`sec_mdl-matrix-calculus-autodiff`）。

**课程与教程**

- 3Blue1Brown 的 [Essence of Calculus](https://www.3blue1brown.com/topics/calculus)，以及 MIT OpenCourseWare 上的 [Single Variable Calculus (18.01SC)](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/) 与 [Multivariable Calculus (18.02SC)](https://ocw.mit.edu/courses/18-02sc-multivariable-calculus-fall-2010/)。
- Edelman 与 Johnson 的 [Matrix Calculus for Machine Learning and Beyond (18.S096)](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/)（MIT OCW），Parr 与 Howard 的 [The Matrix Calculus You Need For Deep Learning](https://explained.ai/matrix-calculus/)，以及 Laue、Mitterreiter 与 Giesen 的 [matrixcalculus.org](https://www.matrixcalculus.org/)。
- Christopher Olah 的 [Calculus on Computational Graphs: Backpropagation](https://colah.github.io/posts/2015-08-Backprop/)，Baydin 等人的 [Automatic Differentiation in Machine Learning: a Survey](https://www.jmlr.org/papers/volume18/17-468/17-468.pdf)，JAX 文档里的 [The Autodiff Cookbook](https://docs.jax.dev/en/latest/notebooks/autodiff_cookbook.html) 与 [Autodidax](https://docs.jax.dev/en/latest/autodidax.html)（:numref:`sec_mdl-matrix-calculus-autodiff`），以及 Mohamed 等人的 [Monte Carlo Gradient Estimation in Machine Learning](https://jmlr.org/papers/v21/19-346.html)，讨论得分函数（REINFORCE）估计、路径式重参数化（reparameterization），以及用控制变量降低方差（:numref:`sec_mdl-expectation-gradients`）。

[讨论](https://d2l.discourse.group/t/36858)
