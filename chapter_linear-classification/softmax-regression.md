# softmax 回归（Softmax Regression）
:label:`sec_softmax`

回归（regression）是我们回答*有多少？*或*是多少？*时所用的工具。然而许多监督学习（supervised learning）问题问的却是*属于哪一类？*：垃圾邮件过滤器把邮件分成两个类别（class），临床工具在若干候选诊断中作选择，语言模型（language model）则要从一个含数万个词的词表（vocabulary）里预测下一个词元（token）。

假设一家在线零售商想把商品照片分进十个服装类别：T恤、裤子、套衫、连衣裙、外套、凉鞋、衬衫、运动鞋、包和短靴。为什么不把这些类别编号为 $1$ 到 $10$，再直接做线性回归（linear regression）？因为无序类别的整数代号只是任意的名字，并不是数值量：预测 $5.5$ 会把一张照片放在外套和凉鞋的正中间，而平方误差（squared error）对把 T恤（$1$）错认成短靴（$10$）的惩罚，是把它错认成裤子（$2$）的 $81$ 倍。况且，即便我们最终需要的是一次*硬指派*（hard assignment）（只选出一个类别），也几乎总希望模型（model）输出*软指派*（soft assignment）（为每个候选类别给出一个经过校准（calibrated）的概率），好让下游决策能够在置信度（confidence）和误判代价之间权衡。

*softmax 回归*（softmax regression）（也称*多项逻辑回归*（multinomial logistic regression））把两个问题都解决得很干净：它为每个类别计算一个仿射（affine）得分（score），再经由 softmax 算子把这些得分映成一个合法的概率分布（probability distribution）。沿用 :numref:`sec_linear_regression` 的最大似然（maximum likelihood）做法，最小化观测类别的负对数似然（negative log-likelihood），得到的就是*交叉熵损失*（cross-entropy loss）。

## 模型（The Model）

### 类别标签（Class Labels）
:label:`subsec_classification-problem`

我们从一个具体的 $2 \times 2$ 灰度图像分类（classification）问题讲起。它有四个标量（scalar）像素特征（feature）$x_1, x_2, x_3, x_4$，以及三个类别：猫（$1$）、鸡（$2$）和狗（$3$）。一般地，共有 $q$ 个类别时，一个样例（example）的标签（label）是整数 $y \in \{1, \ldots, q\}$。

为了表示无序类别，同时又不强加虚假的数值次序，统计学家使用*独热编码*（one-hot encoding）：向量（vector）$\mathbf{y} \in \{0, 1\}^q$ 在真实类别的坐标上为 $1$（$y_y = 1$），其余坐标为 $0$。在这个三类别的例子里，猫是 $(1, 0, 0)$，鸡是 $(0, 1, 0)$，狗是 $(0, 0, 1)$。此时每一对不同类别的欧氏距离（Euclidean distance）都是 $\sqrt{2}$，而 $\mathbf{y}$ 本身就是一个合法的概率分布——把全部质量放在真实类别上的退化分布（degenerate distribution）——因此可以直接拿来和模型预测的分布 $\hat{\mathbf{y}}$ 比较。（公式里使用从 $1$ 起计的类别下标 $y$ 和独热向量 $\mathbf{y}$；Python 代码里则直接存储从 $0$ 起计的整数下标。）

### 线性得分（Linear Scores）

为了同时给全部 $q$ 个类别打分，softmax 回归让每个类别 $j \in \{1, \ldots, q\}$ 各有一个关于输入特征的仿射函数。把连接特征 $k$ 与类别 $j$ 的权重（weight）记为 $w_{kj}$，把类别 $j$ 的偏置（bias）记为 $b_j$，这个 $2 \times 2$ 图像分类器（classifier）算出三个未归一化（unnormalized）的得分，也就是 logit：

$$
\begin{aligned}
o_1 &= x_1 w_{11} + x_2 w_{21} + x_3 w_{31} + x_4 w_{41} + b_1,\\
o_2 &= x_1 w_{12} + x_2 w_{22} + x_3 w_{32} + x_4 w_{42} + b_2,\\
o_3 &= x_1 w_{13} + x_2 w_{23} + x_3 w_{33} + x_4 w_{43} + b_3.
\end{aligned}
$$

从神经网络（neural network）的角度看（:numref:`fig_softmaxreg`），softmax 回归是一个单层全连接网络（fully connected network），有 $d$ 个输入和 $q$ 个输出单元（$d \cdot q$ 个权重、$q$ 个偏置）。

![softmax 回归是一个单层全连接神经网络。每个输入 $x_k$ 经由权重 $w_{kj}$ 连到每个输出 logit $o_j$。](../img/softmaxreg.svg)
:label:`fig_softmaxreg`

把权重收成矩阵（matrix）$\mathbf{W} \in \mathbb{R}^{d \times q}$（每个特征一行，每个类别对应一列 $\mathbf{w}_j \in \mathbb{R}^d$），把偏置收成 $\mathbf{b} \in \mathbb{R}^q$，输入 $\mathbf{x} \in \mathbb{R}^d$ 的 logit 向量就可以紧凑地写成

$$\mathbf{o} = \mathbf{W}^\top \mathbf{x} + \mathbf{b},$$

其中 $o_j = \mathbf{w}_j^\top \mathbf{x} + b_j$。在 :numref:`sec_fashion_mnist` 里要分类的 $28 \times 28$ Fashion-MNIST 服装图像上，$d = 784$、$q = 10$，一共是 $7{,}840$ 个权重和 $10$ 个偏置。

### softmax（The Softmax）
:label:`subsec_softmax_operation`

假设线性层（layer）对猫、鸡、狗输出的 logit 是 $\mathbf{o} = (1.0, 2.2, 0.3)$。鸡的得分最高，可是原始 logit 并不是概率：它们的和是 $3.5$ 而不是 $1$，也没有任何东西阻止一个仿射得分变成负数或超过 $1$。要把任意实向量 $\mathbf{o} \in \mathbb{R}^q$ 变成合法的概率分布 $\hat{\mathbf{y}}$（$q$ 个加起来等于 $1$ 的正数），同时保持得分的高低次序，*softmax* 函数对每个 logit 取指数，再除以这些指数之和：

$$\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o}) \quad \textrm{where} \quad \hat{y}_j = \frac{\exp(o_j)}{\sum_{k=1}^q \exp(o_k)}.$$
:eqlabel:`eq_softmax_y_and_o`

对 $\mathbf{o} = (1.0, 2.2, 0.3)$，三个指数是 $(2.72, 9.03, 1.35)$，和为 $13.09$，于是 $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$：鸡的预测概率是 $69\%$。因为 $\exp$ 严格递增，softmax 保持 logit 的次序，所以概率最大的类别永远是 logit 最大的类别：

$$\operatorname*{argmax}_j \hat{y}_j = \operatorname*{argmax}_j o_j.$$

在推理（inference）时，如果只需要排名第一的类别，可以完全省掉指数运算，直接取 $\operatorname{argmax}_j o_j$。

为什么用指数，而不用别的取正值的递增函数？因为指数把加法变成乘法，于是 softmax 有三条基本性质：

1. **平移不变性（shift invariance）（起作用的只是 logit 之差）：** 给 $\mathbf{o}$ 的每一项加上任意标量常数 $c$，:eqref:`eq_softmax_y_and_o` 的分子和分母会同时乘上 $\exp(c)$，概率不变：$\mathrm{softmax}(\mathbf{o} + c\mathbf{1}) = \mathrm{softmax}(\mathbf{o})$。等价地，任意两个 logit 之差就是它们预测概率的对数几率比（log-odds ratio）：
   $$o_i - o_j = \log \frac{\hat{y}_i}{\hat{y}_j}.$$
   在这个例子里，$o_2 - o_1 = 1.2$，所以鸡的可能性是猫的 $e^{1.2} \approx 3.3$ 倍（$0.69 / 0.21$）。平移不变性还带来一道关键的数值保护（:numref:`sec_softmax_scratch`）：取指数之前先减去 $o_{\max} = \max_k o_k$，可以避免浮点溢出（floating-point overflow），结果却完全不变。
2. **当 $q = 2$ 时退化为逻辑回归（logistic regression）：** 只有两个类别时，概率只取决于单个差值 $o = o_1 - o_2$：
   $$\hat{y}_1 = \frac{\exp(o_1)}{\exp(o_1) + \exp(o_2)} = \frac{1}{1 + \exp(-o)} = \sigma(o),$$
   :eqlabel:`eq_softmax_to_sigmoid`
   其中 $\sigma(o)$ 是*逻辑 sigmoid*（logistic sigmoid）。因此两类 softmax 回归与经典的*逻辑回归*是一回事，而 $o = \log(\hat{y}_1 / \hat{y}_2)$ 就是对数几率（log-odds）——*logit* 一词的历史由来。
3. **最大似然下的梯度很干净：** 如下所示，softmax 里的指数与似然里的对数配在一起，损失的梯度（gradient）就坍缩成残差（residual）$\hat{\mathbf{y}} - \mathbf{y}$。

### 小批量（Minibatches）
:label:`subsec_softmax_vectorization`

要把含 $d$ 个特征的 $n$ 个样例组成的小批量（minibatch）向量化（vectorization），就把输入叠成 $\mathbf{X} \in \mathbb{R}^{n \times d}$，权重叠成 $\mathbf{W} \in \mathbb{R}^{d \times q}$，偏置叠成 $\mathbf{b} \in \mathbb{R}^{1 \times q}$：

$$
\begin{aligned}
\mathbf{O} &= \mathbf{X} \mathbf{W} + \mathbf{b},\\
\hat{\mathbf{Y}} &= \mathrm{softmax}(\mathbf{O}),
\end{aligned}
$$
:eqlabel:`eq_minibatch_softmax_reg`

其中 $\mathbf{b}$ 广播（broadcast）到 $\mathbf{O} \in \mathbb{R}^{n \times q}$ 的 $n$ 行上，而 $\mathrm{softmax}$ *按行*作用（对 $\mathbf{O}$ 取指数，再让每一行除以自己的行和）。

### 决策区域（Decision Regions）

因为 softmax 保持仿射 logit $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ 的次序，softmax 回归把输入空间 $\mathbb{R}^d$ 划分成棱面平坦的凸多面体（convex polyhedron）（:numref:`fig_mdl-clf-decision-regions`）。类别 $j$ 在对所有 $k \neq j$ 都有 $o_j \geq o_k$ 的地方胜出，这块区域是 $q - 1$ 个半空间（halfspace）$(\mathbf{w}_j - \mathbf{w}_k)^\top\mathbf{x} + (b_j - b_k) \geq 0$ 的交集；相邻类别则在两条 logit 打成平手的超平面（hyperplane）上相接。和线性回归一样，类别之间的边界永远是*平坦的*超平面；要划出弯曲或非凸的决策区域，就得有隐藏层（hidden layer）（:numref:`chap_perceptrons`）。

![$\mathbb{R}^2$ 中 softmax 回归的决策区域。左：三个类别时，平面分成三个凸区域，沿成对 logit 打成平手的直线交汇。右：两个类别时，常概率 $\hat{y}_1 = \sigma(o)$ 的等高线是垂直于 $\mathbf{w}_1 - \mathbf{w}_2$ 的平行直线，决策边界（decision boundary）在 $\hat{y}_1 = 1/2$。](../img/mdl-clf-decision-regions.svg)
:label:`fig_mdl-clf-decision-regions`

请记住这里的核心结构假设：每个样例*恰好*属于一个*无序*集合中的一个类别。当多个标签可以同时用在同一个输入上时（*多标签分类*（multi-label classification）），对每个标签使用一个独立（independent）的二元 sigmoid，而不是让各类在 softmax 里互相竞争 :cite:`Tsoumakas.Katakis.2007`；当类别有自然的等级次序时（*有序回归*（ordinal regression）），专门的阈值模型（threshold model）会利用这种次序 :cite:`Moon.Smola.Chang.ea.2010`。

## 交叉熵损失（The Cross-Entropy Loss）
:label:`subsec_softmax-regression-loss-func`

### 最大似然（Maximum Likelihood）

应当如何度量预测概率分布 $\hat{\mathbf{y}}$ 和观测标签 $y$ 之间的差距？遵循 :numref:`sec_linear_regression` 的最大似然原理，我们把 $\hat{y}_j = P(y = j \mid \mathbf{x})$ 理解为类别 $j$ 的条件概率（conditional probability）。利用独热向量 $\mathbf{y} \in \{0, 1\}^q$，观测类别 $y$ 所分到的概率可以写成

$$P(y \mid \mathbf{x}) = \hat{y}_y = \prod_{j=1}^q \hat{y}_j^{y_j}.$$

在 $n$ 个相互独立的训练（training）样例上，负对数似然就是各样例损失之和：

$$
\begin{aligned}
-\log \prod_{i=1}^n P(y^{(i)} \mid \mathbf{x}^{(i)}) &= \sum_{i=1}^n l(\mathbf{y}^{(i)}, \hat{\mathbf{y}}^{(i)}), \\
\textrm{where} \quad l(\mathbf{y}, \hat{\mathbf{y}}) &= -\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y.
\end{aligned}
$$
:eqlabel:`eq_l_cross_entropy`

这个目标就是*交叉熵损失*。注意它的表现：

- 因为 $\hat{y}_y \in (0, 1)$，始终有 $l(\mathbf{y}, \hat{\mathbf{y}}) > 0$。$\hat{y}_y \to 1$ 时它趋近 $0$，$\hat{y}_y \to 0$ 时它发散到 $+\infty$（对自信的错误惩罚很重）。
- 对 logit 为 $(1.0, 2.2, 0.3)$、概率为 $(0.21, 0.69, 0.10)$ 的这张图像，若真实标签是鸡（$y = 2$），损失是 $-\log 0.69 \approx 0.37$ 奈特（nat）；若其实是狗（$y = 3$），损失增加到六倍，变成 $-\log 0.10 \approx 2.30$ 奈特。

### 梯度（The Gradient）
:label:`subsec_softmax_and_derivatives`

下面求交叉熵损失对 logit $\mathbf{o}$ 的导数（derivative）。把 :eqref:`eq_softmax_y_and_o` 代入 :eqref:`eq_l_cross_entropy`，并用 $\sum_{j=1}^q y_j = 1$，损失就可以直接用 $\mathbf{o}$ 写出来：

$$
\begin{aligned}
l(\mathbf{y}, \hat{\mathbf{y}}) &= -\sum_{j=1}^q y_j \log \frac{\exp(o_j)}{\sum_{k=1}^q \exp(o_k)} \\
&= \sum_{j=1}^q y_j \log \sum_{k=1}^q \exp(o_k) - \sum_{j=1}^q y_j o_j \\
&= \log \sum_{k=1}^q \exp(o_k) - o_y.
\end{aligned}
$$

第一项 $\log \sum_{k=1}^q \exp(o_k)$ 是*对数求和指数*（log-sum-exp）函数，也就是 $\max_k o_k$ 的一个光滑凸上界（upper bound），它比 $\max_k o_k$ 至多多出 $\log q$（练习 :exref:`ex_softmax-regression-realsoftmax`）。对 $o_j$ 求导，得到

$$
\begin{aligned}
\frac{\partial l}{\partial o_j} &= \frac{\exp(o_j)}{\sum_{k=1}^q \exp(o_k)} - y_j = \mathrm{softmax}(\mathbf{o})_j - y_j, \\
\textrm{or} \quad \nabla_{\mathbf{o}}\, l &= \hat{\mathbf{y}} - \mathbf{y}.
\end{aligned}
$$

正如平方损失（squared loss）下的线性回归，**关于自然参数（natural parameter）$\mathbf{o}$ 的梯度就是预测减去观测，$\hat{\mathbf{y}} - \mathbf{y}$**（这是指数族（exponential family）广义线性模型（generalized linear model）的普遍性质；见 :numref:`subsec_mdl-glm`）。在这张鸡的图像上（$\mathbf{y} = (0, 1, 0)$），$\nabla_{\mathbf{o}}\, l = (0.21, -0.31, 0.10)$：梯度下降（gradient descent）走一步，会抬高鸡的 logit，并严格按照每个竞争类别错误占据的概率质量，压低猫和狗的 logit。按链式法则（chain rule）经过 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$，关于 $\mathbf{W}$ 的小批量梯度是 $\frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}} - \mathbf{Y})$，而且这个损失关于 $(\mathbf{W}, \mathbf{b})$ 是全局凸的（它关于 $\mathbf{o}$ 的黑塞矩阵（Hessian）是从 $\hat{\mathbf{y}}$ 做一次类别（categorical）抽样的协方差矩阵（covariance matrix）；见练习 :exref:`ex_softmax-regression-hessian`）。

| | 线性回归 | softmax 回归 |
|:--|--|--|
| **目标** | 连续的 $y \in \mathbb{R}$ | 类别 $y \in \{1, \ldots, q\}$，独热 $\mathbf{y}$ |
| **预测** | $\hat{y} = \mathbf{w}^\top \mathbf{x} + b$ | $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{W}^\top \mathbf{x} + \mathbf{b})$ |
| **概率模型** | 高斯（Gaussian）$\mathcal{N}(\hat{y}, \sigma^2)$ | 类别 $\mathrm{Cat}(\hat{\mathbf{y}})$ |
| **损失（负对数似然）** | $\frac{1}{2}(\hat{y} - y)^2$ | $-\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$ |
| **梯度** | $\hat{y} - y$（关于 $\hat{y}$） | $\hat{\mathbf{y}} - \mathbf{y}$（关于 $\mathbf{o}$） |

### 熵与交叉熵（Entropy and Cross-Entropy）
:label:`subsec_info_theory_basics`

*交叉熵*这个名字来自 Claude Shannon 的信息论（information theory）（:numref:`sec_mdl-information_theory`）。当一个概率为 $p$ 的结果发生时，Shannon 把它的*惊异度*（surprisal）（也就是信息量（information content））定义为 $-\log p$（用自然对数时单位是*奈特*，用 $\log_2$ 时单位是*比特*（bit），并且 $1\textrm{ nat} = 1/\log 2 \approx 1.44\textrm{ bits}$）。对 $q$ 个类别上的真实分布 $\mathbf{p} = (p_1, \ldots, p_q)$，惊异度的期望（expectation）就是它的*熵*（entropy）：

$$H(\mathbf{p}) = -\sum_{j=1}^q p_j \log p_j,$$

其取值从 $0$（某一个结果确定发生）一直到 $\log q$（$q$ 个结果同样可能）。如果观测者改用一套为模型分布 $\hat{\mathbf{p}}$ 优化的编码，去编码从 $\mathbf{p}$ 中抽出的结果，平均码长（期望惊异度）就是*交叉熵*：

$$H(\mathbf{p}, \hat{\mathbf{p}}) = -\sum_{j=1}^q p_j \log \hat{p}_j.$$

由 *Gibbs 不等式*（Gibbs' inequality），$H(\mathbf{p}, \hat{\mathbf{p}}) \geq H(\mathbf{p})$，等号成立当且仅当 $\hat{\mathbf{p}} = \mathbf{p}$（二者之差是 Kullback--Leibler 散度（Kullback--Leibler divergence）$D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}}) = H(\mathbf{p}, \hat{\mathbf{p}}) - H(\mathbf{p}) \geq 0$）。把 $H(\mathbf{p}, \hat{\mathbf{p}})$ 和 :eqref:`eq_l_cross_entropy` 对照，逐样例损失 $l(\mathbf{y}, \hat{\mathbf{y}}) = H(\mathbf{y}, \hat{\mathbf{y}})$ 正是经验标签分布 $\mathbf{y}$ 与预测分布 $\hat{\mathbf{y}}$ 之间的交叉熵。更进一步，若输入本身就有歧义，比如一张模糊照片有 $60\%$ 的可能是衬衫、$40\%$ 的可能是 T恤，Gibbs 不等式保证：当模型报告真实的校准概率 $(0.6, 0.4)$、而不是一次过度自信的猜测时，期望交叉熵损失达到唯一的最小值。

## 准确率与置信度（Accuracy and Confidence）

### 错误率（The Error Rate）

虽然我们用*准确率*（accuracy）（或*错误率*（error rate）$= 1 - \textrm{accuracy}$）来评价分类器，却不能靠对 0-1 误差（zero-one error）直接求导来训练。把一个样例的*间隔*（margin）定义成真实类别的 logit 减去最高的那个竞争 logit：

$$m = o_y - \max_{j \neq y} o_j.$$

分类器是犯错（$m < 0$）还是预测正确（$m > 0$），取决于 $m$ 的一个不连续阶跃函数（step function）（:numref:`fig_mdl-clf-margin-losses`）。这个函数在导数存在之处导数全是零，梯度下降因此得不到任何学习信号。交叉熵用一个光滑、严格递减的凸替代（surrogate）换掉这个平坦阶跃（$q = 2$ 时为 $\log(1 + e^{-m})$）。它是 0-1 误差的上界（用比特度量时要再除以 $\log 2$），并且给每一个样例都提供非零梯度。

![0-1 分类误差，以及两类交叉熵损失（以比特计，$\log_2(1 + e^{-m})$），二者都是间隔 $m = o_y - \max_{j \neq y} o_j$ 的函数。](../img/mdl-clf-margin-losses.svg)
:label:`fig_mdl-clf-margin-losses`

### 校准与温度（Calibration and Temperature）

注意 :numref:`fig_mdl-clf-margin-losses` 中那条光滑曲线的一个后果：即使 $m > 0$、分类决策已经正确，交叉熵仍会继续下降。如果训练数据集（dataset）是*线性可分*（linearly separable）的，也就是存在某组 $(\mathbf{W}, \mathbf{b})$ 把每一个训练样例都分对（对所有 $i$ 都有 $m^{(i)} > 0$），那么把 $(\mathbf{W}, \mathbf{b})$ 乘以任意尺度因子 $c > 1$，每个间隔都会乘上 $c$，训练损失被无界地推向零（练习 :exref:`ex_softmax-regression-separable`），所有预测概率都被推向 $0$ 和 $1$，决策边界却完全不动。

更一般地，在施加 softmax 之前，把全部 logit 除以一个正的*温度*（temperature）$T > 0$，

$$\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o} / T),$$

当 $T \to 0$ 时分布变尖，趋向独热形式的 argmax；当 $T \to \infty$ 时分布变平，趋向均匀分布（uniform distribution）$(1/q, \ldots, 1/q)$（:numref:`fig_mdl-clf-temperature`）。logit 的次序保持不变，因此分类器的准确率也不变。训练好的模型，其预测概率是否对得上真实的经验准确率（这就是*校准*），是一个经验问题；我们在 :numref:`sec_classification` 里用留出数据（held-out data）来检验。

![logit $\mathbf{o} = (1.0, 2.2, 0.3)$ 在三个温度下的 softmax 概率：$T = 0.25$（尖峰）、$T = 1$（标准 softmax）和 $T = 4$（近乎均匀）。](../img/mdl-clf-temperature.svg)
:label:`fig_mdl-clf-temperature`

## 小结

softmax 回归为每个类别计算一个仿射 logit $\mathbf{o} = \mathbf{W}^\top\mathbf{x} + \mathbf{b}$，再归一化成概率 $\hat{y}_j = \exp(o_j)/\sum_k \exp(o_k)$，用来预测无序的离散类别，并把输入空间划分成由超平面围成的凸多面体决策区域。softmax 算子只依赖成对 logit 之差 $o_i - o_j = \log(\hat{y}_i/\hat{y}_j)$，因此对 $\mathbf{o}$ 的均匀平移不变，并且在 $q = 2$ 时退化为二元逻辑回归。最大化独热目标 $\mathbf{y}$ 的类别似然，得到凸的交叉熵损失 $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y = \log\sum_k \exp(o_k) - o_y$。它是 0-1 分类误差的光滑上界，对 logit 的梯度坍缩为残差 $\hat{\mathbf{y}} - \mathbf{y}$。把 logit 除以温度 $T > 0$，就能在确定性的 argmax 和均匀分布之间调节预测置信度，而不改变类别次序或准确率。

## 练习

1. **softmax 与 sigmoid。** 由 :eqref:`eq_softmax_to_sigmoid`，逻辑回归就是两类 softmax 回归去掉一个冗余 logit。一位同事交给你一个已经拟合好的逻辑模型 $P(y = 1 \mid x) = \sigma(\hat\beta_0 + \hat\beta_1 x)$，其中 $\hat\beta_0 = 2$、$\hat\beta_1 = -1$。
    1. 刻画所有这样的两类 softmax 系数（coefficient）$(w_1, b_1)$ 与 $(w_2, b_2)$：它们对每一个 $x$ 的预测都与该逻辑模型一致，并指出满足 $o_2 \equiv 0$ 的那一对。
    1. 证明：在两类 softmax 模型的交叉熵损失上做梯度下降，永远不会改变 $w_1 + w_2$ 或 $b_1 + b_2$。假设梯度下降从 $w_1 = w_2 = b_1 = b_2 = 0$ 出发，用的是这位同事的训练数据，并且收敛到能复现该逻辑模型的系数。确定它到达的是哪一对。

    *改编自 James、Witten、Hastie 与 Tibshirani，[An Introduction to Statistical Learning](https://www.statlearning.com/)，习题 4.12。*

1. **softmax 的黑塞矩阵。** 如同 :numref:`subsec_softmax_and_derivatives`，把交叉熵损失写成 logit 的函数 $l(\mathbf{y}, \mathbf{o}) = g(\mathbf{o}) - \mathbf{y}^\top \mathbf{o}$，其中 $g(\mathbf{o}) = \log \sum_k \exp(o_k)$。
    1. 计算黑塞矩阵 $\partial^2_{\mathbf{o}}\, l(\mathbf{y}, \mathbf{o})$，并证明它不依赖于 $\mathbf{y}$。
    1. 设 $\mathbf{e}_Y$ 是从 $\mathrm{softmax}(\mathbf{o})$ 抽出的类别 $Y$ 的独热向量。计算 $\mathbf{e}_Y$ 的协方差矩阵，并证明它等于上一步的黑塞矩阵。
    1. 由此得出 $g$ 是凸的，而且交叉熵损失关于 logit 是凸的。
   :exlabel:`ex_softmax-regression-hessian`

1. **Bradley--Terry 模型（Bradley--Terry model）。** [Bradley--Terry 模型](https://en.wikipedia.org/wiki/Bradley%E2%80%93Terry_model) :cite:`Bradley.Terry.1952` 用逻辑模型刻画偏好。一个在苹果和橙子之间做选择的用户，以两个得分 $o_{\textrm{apple}}$ 与 $o_{\textrm{orange}}$ 的 softmax 所给出的概率挑选其中一项。现在加上一个两样都不选的默认选项，其得分固定为 $o_{\textrm{none}} = 0$。
    1. 判断给 $o_{\textrm{apple}}$ 和 $o_{\textrm{orange}}$ 加上同一个常数会不会改变选择概率：先不考虑默认选项，再考虑它。由此说明，在每一个模型里，观测到的选择能够确定哪些得分。
    1. 比较有默认选项和没有默认选项时的比值 $P(\textrm{apple}) / P(\textrm{orange})$。描述一种真实用户不会让这个比值保持不变的选择情境。

1. **对数求和指数。** 函数 $\mathrm{lse}(a, b) = \log(\exp(a) + \exp(b))$ 就是 :numref:`subsec_softmax_and_derivatives` 里取两个自变量的对数求和指数，因此它的梯度是 $(a, b)$ 的 softmax。
    1. 证明
       $$\max(a, b) < \mathrm{lse}(a, b) \leq \max(a, b) + \log 2,$$
       右边的等号恰好在 $a = b$ 时成立，并证明它与 $\max(a, b)$ 的差距可以任意小。提示：不失一般性，设 $b = 0$ 且 $a \geq 0$。
    1. 证明对每一个 $\lambda > 0$，
       $$\max(a, b) < \lambda^{-1} \mathrm{lse}(\lambda a, \lambda b) \leq \max(a, b) + \lambda^{-1} \log 2,$$
       并由此得出，当 $\lambda \to \infty$ 时 $\lambda^{-1} \mathrm{lse}(\lambda a, \lambda b) \to \max(a, b)$。
    1. 构造一个类似的光滑最小值。
    1. 把定义和两个界推广到 $q$ 个数，证明与 $\max_i a_i$ 的差距至多是 $\log q$。
   :exlabel:`ex_softmax-regression-realsoftmax`

1. **温度。** 设 $P = \mathrm{softmax}(\mathbf{o})$，温度为 $T$ 时的分布是 $\mathrm{softmax}(\mathbf{o}/T)$。假设另取一个分布 $Q$，对 $\alpha > 0$ 满足 $Q(i) \propto P(i)^\alpha$。
    1. $\alpha$ 取什么值相当于把温度加倍？取什么值相当于把温度减半？
    1. 假设 $q$ 个 logit 里恰好有 $s$ 个达到最大值。求 $T \to 0$ 时 $\mathrm{softmax}(\mathbf{o}/T)$ 的极限。
    1. 设 $\bar{o} = \frac{1}{q}\sum_j o_j$ 为 logit 的平均。证明当 $T$ 很大时
       $$\mathrm{softmax}(\mathbf{o}/T)_i = \frac{1}{q} + \frac{o_i - \bar{o}}{qT} + O(T^{-2}).$$
    1. 温度缩放（temperature scaling）在分类器的 logit 保持固定时，通过在留出集上最小化交叉熵来拟合单独一个 $T$。证明这个交叉熵是 $\beta = 1/T$ 的凸函数，因此该拟合是一个一维凸问题。提示：用练习 :exref:`ex_softmax-regression-hessian` 里 $g$ 的凸性。
   :exlabel:`ex_softmax-regression-temperature`

1. **可分数据。** ● 假设某组参数 $(\mathbf{W}, \mathbf{b})$ 把每一个训练样例都分对，而且没有平局：在每个样例上，真实类别的 logit 都严格大于其他每一个 logit。考虑缩放后的参数 $(c\mathbf{W}, c\mathbf{b})$，$c > 0$。
    1. 证明每个训练样例的交叉熵损失都随着 $c$ 增大而严格下降，并且当 $c \to \infty$ 时趋向 $0$。
    1. 由此得出训练损失没有极小点，而且每一列训练损失趋向 $0$ 的参数，其范数（norm）都无界。
    1. 把 :numref:`sec_weight_decay` 的权重衰减（weight decay）惩罚同时加到权重和偏置上，即 $\frac{\lambda}{2}(\|\mathbf{W}\|^2 + \|\mathbf{b}\|^2)$，其中 $\lambda > 0$，加进训练损失。证明加惩罚之后的损失存在极小点。
   :exlabel:`ex_softmax-regression-separable`

1. **概率上的平方误差。** 除了交叉熵，也可以用平方损失 $\frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|^2$ 把预测概率去拟合独热标签。
    1. 证明 softmax 的导数是 $\partial \hat{y}_k / \partial o_j = \hat{y}_k(\mathbf{1}(j = k) - \hat{y}_j)$，并用它们计算平方损失关于 logit 的梯度。
    1. 对两个类别，把两种损失都写成间隔 $m$ 的函数，并计算它们关于 $m$ 的导数。证明当 $m \to -\infty$，也就是一次自信的错误时，平方损失的导数趋向 0，而交叉熵的导数趋向 $-1$。
    1. 解释这一差别对一个以自信的错误预测开始训练的模型意味着什么。

1. [code] **Gumbel-max 技巧（Gumbel-max trick）。** ● 假设标签是这样生成的：给每个 logit 加上独立的噪声，再报告扰动后得分最大的类别，$y = \operatorname*{argmax}_i \, (o_i + \gamma_i)$。高斯噪声给出 probit 模型（probit model），其类别概率没有闭式（closed form）；另有一种噪声分布能分毫不差地复现 softmax 概率。设 $\gamma_1, \ldots, \gamma_q$ 是标准 [Gumbel 分布](https://en.wikipedia.org/wiki/Gumbel_distribution) 的独立同分布（independent and identically distributed, i.i.d.）抽样，其累积分布函数（cumulative distribution function, CDF）为 $P(\gamma \leq z) = \exp(-\exp(-z))$。
    1. 证明 $P(o_k + \gamma_k \leq z) = \exp(-\exp(o_k)\exp(-z))$。
    1. 证明
       $P\left(\operatorname{argmax}_i \, (o_i + \gamma_i) = k\right) = \mathrm{softmax}(\mathbf{o})_k$。
       提示：对 $o_k + \gamma_k$ 的取值取条件，并作代换 $u = \exp(-z)$。
    1. 由此得出，把噪声缩放为 $\gamma_i \mapsto T\gamma_i$，抽到的就是 $\mathrm{softmax}(\mathbf{o}/T)$。
    1. 用数值验证你的结果：对 $\mathbf{o} = (1.0, 2.2, 0.3)$ 和 $T \in \{0.25, 1, 4\}$，抽取 $\operatorname{argmax}_i (o_i + T\gamma_i)$ 的 $10^5$ 个样本，并确认标签频率在蒙特卡洛（Monte Carlo）误差范围内与 $\mathrm{softmax}(\mathbf{o}/T)$ 相符。
   :exlabel:`ex_softmax-regression-gumbel-max-trick`

[讨论](https://d2l.discourse.group/t/46)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §3.1]{.kicker}

softmax 回归：类别概率的线性模型<br>**独热编码 · 仿射 logit · softmax · 平移不变性 · 交叉熵 · $\hat{\mathbf{y}} - \mathbf{y}$ 梯度 · 温度**
:::
:::

::: {.slide title="标量回归为什么在无序类别上失败"}
[动机与失效模式]{.kicker}

::: {.cols .vc}
::: {.col}
用连续的标量回归把服装照片分进 $q = 10$ 个无序类别，立刻就会失效：

- **任意的度量次序：** 预测 $\hat{y} = 5.5$，会把一张照片放在外套（$5$）和凉鞋（$6$）的正中间，强加一种虚假的数值次序。
- **被扭曲的平方误差惩罚：** 在 $\frac{1}{2}(\hat{y} - y)^2$ 下，把 T恤（$1$）错认成短靴（$10$）的代价，是把它错认成裤子（$2$）的 $(10 - 1)^2 = 81\times$。
- **需要经过校准的分布：** 下游决策需要全部 $q$ 个候选类别上的完整概率向量 $\hat{\mathbf{y}} \in \Delta^q$。
:::

::: {.col .fig .big}
@fig:ch03-cls-ordinal-trap
:::
:::
:::

::: {.slide title="独热编码把类别表示成分布"}
[目标表示]{.kicker}

::: {.cols .vc}
::: {.col}
考虑一张 $2 \times 2$ 的灰度图像，四个像素特征 $(x_1, x_2, x_3, x_4)$，$q = 3$ 个类别——猫（$1$）、鸡（$2$）和狗（$3$）：

- **独热标签向量：** 把类别 $y \in \{1, \ldots, q\}$ 编码成 $\mathbf{y} \in \{0, 1\}^q$，其中 $y_y = 1$、其余为 $0$：猫 $(1, 0, 0)$，鸡 $(0, 1, 0)$，狗 $(0, 0, 1)$。
- **对称的单纯形（simplex）顶点：** 每一对不同类别的欧氏距离都恰好是 $\|\mathbf{e}_i - \mathbf{e}_j\|_2 = \sqrt{2}$，从而去掉任何人造次序。
- **存储约定：** 数学用独热的 $\mathbf{y} \in \{0, 1\}^q$；代码把整数下标 $y \in \{0, \ldots, q-1\}$ 存在 $O(1)$ 的空间里。
:::

::: {.col .fig .big}
@fig:ch03-cls-onehot-simplex
:::
:::
:::

::: {.slide title="每个候选类别一个仿射得分（logit）"}
[线性层]{.kicker}

softmax 回归给每个类别 $j \in \{1, \ldots, q\}$ 各自的权重向量 $\mathbf{w}_j \in \mathbb{R}^d$ 和偏置 $b_j \in \mathbb{R}$：

::: {.cols .vc}
::: {.col}
- **未归一化的类别得分：** 对输入 $\mathbf{x} \in \mathbb{R}^d$，类别 $j$ 得到仿射得分 $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$。
- **矩阵形式：** 把各列 $\mathbf{w}_j$ 叠成 $\mathbf{W} \in \mathbb{R}^{d \times q}$，把偏置叠成 $\mathbf{b} \in \mathbb{R}^q$，得到
  $$\mathbf{o} = \mathbf{W}^\top \mathbf{x} + \mathbf{b}$$
- **参数个数：** 一张 $2\times 2$ 的图像（$d=4, q=3$）用 $4\times 3 + 3 = 15$ 个参数；一张 $28\times 28$ 的 Fashion-MNIST 图像（$d=784, q=10$）用 $7{,}840 + 10 = 7{,}850$ 个参数。
:::

::: {.col .fig}
![](../img/softmaxreg.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="softmax 算子把 logit 映成概率"}
[概率归一化]{.kicker}

::: {.cols .vc}
::: {.col}
**softmax** 算子对每个 logit 取指数，再除以它们的配分和（partition sum）：

$$\hat{y}_j = \mathrm{softmax}(\mathbf{o})_j = \frac{\exp(o_j)}{\sum_{k=1}^q \exp(o_k)}$$

- **具体演算：** logit $\mathbf{o} = (1.0, 2.2, 0.3)$ 取指数后是 $(2.72, 9.03, 1.35)$（和为 $13.09$），得到 $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$。
- **落在单纯形内，并保持次序：** 每个 $\hat{y}_j \in (0, 1)$，$\sum_j \hat{y}_j = 1$，而且 $\operatorname{argmax}_j \hat{y}_j = \operatorname{argmax}_j o_j$。
:::

::: {.col .fig}
@fig:ch03-cls-softmax-pipe
:::
:::
:::

::: {.slide title="平移不变性与对数几率比"}
[softmax 的结构性质]{.kicker}

::: {.cols .vc}
::: {.col}
指数把可加的平移变成一个公因子，再在比值里消掉：

$$\mathrm{softmax}(\mathbf{o} + c\mathbf{1})_j = \frac{\exp(c)\exp(o_j)}{\exp(c)\sum_{k=1}^q \exp(o_k)} = \mathrm{softmax}(\mathbf{o})_j$$

- **logit 之差就是对数几率：** $o_i - o_j = \log(\hat{y}_i / \hat{y}_j)$，因此鸡（$2.2$）相对猫（$1.0$）的几率是 $e^{1.2} \approx 3.3\times$。
- **防溢出：** 减去 $c = \max_k o_k$，每个指数都 $\le 0$，从而避免 `float32` 溢出（$o > 88.7$）。
:::

::: {.col .fig}
@fig:ch03-cls-shift-invariance
:::
:::
:::

::: {.slide title="两类 softmax 退化为逻辑回归"}
[与二分类的联系]{.kicker}

::: {.cols .vc}
::: {.col}
当 $q = 2$ 时，平移不变性意味着两个概率只取决于标量差 $o = o_1 - o_2$：

$$\hat{y}_1 = \frac{1}{1 + \exp(-(o_1 - o_2))} = \sigma(o_1 - o_2)$$

- **与逻辑 sigmoid 等价：** 这里 $\sigma(o) = (1 + e^{-o})^{-1}$，并且 $\hat{y}_2 = 1 - \hat{y}_1 = \sigma(-o)$。
- **冗余的参数化：** 参数 $(\mathbf{w}_1, b_1), (\mathbf{w}_2, b_2)$ 坍缩成单个差向量 $(\mathbf{w}_1 - \mathbf{w}_2, b_1 - b_2)$，对数几率是 $o = \log(\hat{y}_1 / \hat{y}_2)$。
:::

::: {.col .fig}
@fig:ch03-cls-two-class-sigmoid
:::
:::
:::

::: {.slide title="在小批量上把 softmax 向量化"}
[批量矩阵形式]{.kicker}

::: {.cols .vc}
::: {.col}
在代码里，一次通用矩阵乘（GEMM）再接一个按行 softmax，就处理完含 $d$ 个特征的 $n$ 个样例的小批量：

$$\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}, \qquad \hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{O})$$

- **张量（tensor）形状：** $\mathbf{X} \in \mathbb{R}^{n \times d}$ 乘 $\mathbf{W} \in \mathbb{R}^{d \times q}$，再加上广播来的 $\mathbf{b} \in \mathbb{R}^{1 \times q}$，得到 $\mathbf{O} \in \mathbb{R}^{n \times q}$。
- **按行归一化：** 第 $i$ 行除以它自己的配分和 $\sum_{k=1}^q \exp(O_{ik})$（`axis=1, keepdims=True`）。
:::

::: {.col .fig}
@fig:ch03-cls-batched-softmax
:::
:::
:::

::: {.slide title="softmax 决策区域的几何"}
[线性决策边界]{.kicker}

因为 softmax 保持 logit 的次序，类别 $j$ 在对所有 $k \neq j$ 都有 $o_j \ge o_k$ 的地方胜出：

::: {.cols .vc}
::: {.col}
- **半空间的交集：** 条件 $o_j \ge o_k$ 展开成 $(\mathbf{w}_j - \mathbf{w}_k)^\top\mathbf{x} + (b_j - b_k) \ge 0$，所以每个决策区域都是 $q - 1$ 个半空间相交得到的、棱面平坦的**凸多面体**。
- **成对的超平面边界：** 相邻类别 $j$ 和 $k$ 在 logit 相等（$o_j = o_k$）的那张平坦超平面上相接。
- **适用范围：** 相互竞争的 softmax 输出假定类别*互斥（mutually exclusive）且无序*（多标签任务对每个标签使用独立的二元 sigmoid）。
:::

::: {.col .fig .big}
![](../img/mdl-clf-decision-regions.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="最大似然给出交叉熵损失"}
[概率损失的推导]{.kicker}

::: {.cols .vc}
::: {.col}
在 $\hat{y}_j = P(y = j \mid \mathbf{x})$ 下，观测到真实类别 $y$（独热 $\mathbf{y} \in \{0, 1\}^q$）的负对数似然就是**交叉熵损失**：

$$l(\mathbf{y}, \hat{\mathbf{y}}) = -\sum_{j=1}^q y_j \log \hat{y}_j = -\log \hat{y}_y$$

- **边界上的行为：** $\hat{y}_y \to 1$ 时 $l \to 0$，$\hat{y}_y \to 0$ 时发散到 $+\infty$，对自信的错误惩罚很重。
- **在 $(0.21, 0.69, 0.10)$ 上的具体演算：** 真实是鸡（$y = 2$）时代价为 $-\log 0.69 \approx 0.37\text{ nats}$；真实是狗（$y = 3$）时增加到六倍，$-\log 0.10 \approx 2.30\text{ nats}$。
:::

::: {.col .fig}
@fig:ch03-cls-ce-surprisal
:::
:::
:::

::: {.slide title="平方误差为什么在 softmax 概率上失败"}
[优化陷阱：大错上的梯度消失（vanishing gradient）]{.kicker}

::: {.cols .vc}
::: {.col}
在 softmax 的输出上最小化平方误差 $\frac{1}{2}\|\hat{\mathbf{y}} - \mathbf{y}\|_2^2$，会在自信的大错上停住：

- **softmax 的雅可比（Jacobian）饱和：** 因为 $\partial \hat{y}_k / \partial o_j = \hat{y}_k(\mathbf{1}_{j=k} - \hat{y}_j)$ 带有一个 $\hat{y}_k$ 因子，任何 $\hat{y}_y \to 0$ 的类别，其 logit 导数都会趋于消失。
- **交叉熵里对数消掉了指数：** 对两类间隔 $m = o_y - o_{\text{other}} \ll 0$，平方损失的梯度 $-2\sigma(m)(1-\sigma(m))^2 \to 0$，而交叉熵的梯度 $-(1-\sigma(m)) \to -1$，给出整整一个单位的拉回力。
:::

::: {.col .fig .big}
@fig:ch03-cls-mse-vs-ce-grad
:::
:::
:::

::: {.slide title="对数求和指数形式与残差梯度"}
[精确梯度的推导]{.kicker}

::: {.cols .vc}
::: {.col}
借助**对数求和指数**，把交叉熵直接写成 logit $\mathbf{o}$ 的函数：

$$l(\mathbf{y}, \hat{\mathbf{y}}) = \log \sum_{k=1}^q \exp(o_k) - o_y$$

对 $o_j$ 求导，得到精确的残差向量：

$$\nabla_{\mathbf{o}}\, l = \hat{\mathbf{y}} - \mathbf{y}$$

- **预测减去观测：** 对 $\hat{\mathbf{y}} = (0.21, 0.69, 0.10)$ 和真实的鸡 $\mathbf{y} = (0, 1, 0)$，$\nabla_{\mathbf{o}}\, l = (0.21, -0.31, 0.10)$ 会抬高鸡，并按比例压低竞争者。
:::

::: {.col .fig}
@fig:ch03-cls-residual-grad
:::
:::
:::

::: {.slide title="权重梯度与全局凸性"}
[由链式法则到参数]{.kicker}

::: {.cols .vc}
::: {.col}
沿着 $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$ 反向传播（backpropagation），得到小批量的参数梯度：

$$\nabla_{\mathbf{W}} L = \frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}} - \mathbf{Y}), \qquad \nabla_{\mathbf{b}} L = \frac{1}{n}(\hat{\mathbf{Y}} - \mathbf{Y})^\top\mathbf{1}_n$$

- **拨动模板：** 对单个样例 $\mathbf{x}$，$-\nabla_{\mathbf{w}_j} l = (y_j - \hat{y}_j)\mathbf{x}$ 把真实类别的模板（template）$\mathbf{w}_y$ 拉向 $\mathbf{x}$，并把竞争模板 $\mathbf{w}_{j \neq y}$ 推开。
- **全局凸：** logit 的黑塞矩阵 $\nabla^2_{\mathbf{o}}\, l = \mathrm{diag}(\hat{\mathbf{y}}) - \hat{\mathbf{y}}\hat{\mathbf{y}}^\top \succeq \mathbf{0}$ 是一次类别抽样的协方差矩阵，因此 $L(\mathbf{W}, \mathbf{b})$ 全局凸。
:::

::: {.col .fig}
@fig:ch03-cls-template-nudge
:::
:::
:::

::: {.slide title="信息论观点：惊异度、熵与 KL"}
[为什么叫交叉熵]{.kicker}

::: {.cols .vc}
::: {.col}
在 Shannon 的信息论里，概率为 $p$ 的事件携带**惊异度** $-\log p$：

- **分解成熵加上 KL 散度：**
  $$H(\mathbf{p}, \hat{\mathbf{p}}) = -\sum_{j=1}^q p_j \log \hat{p}_j = H(\mathbf{p}) + D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}})$$
- **Gibbs 不等式（$D_{\mathrm{KL}} \ge 0$）：** 由于 $D_{\mathrm{KL}}(\mathbf{p} \,\|\, \hat{\mathbf{p}}) = 0 \iff \hat{\mathbf{p}} = \mathbf{p}$，当预测概率等于真实条件分布 $\hat{\mathbf{p}} = \mathbf{p}$ 时，期望交叉熵被唯一地最小化（恰当评分规则（proper scoring rule））。
:::

::: {.col .fig}
@fig:ch03-cls-entropy-kl
:::
:::
:::

::: {.slide title="交叉熵是 0–1 误差的光滑替代"}
[准确率与可微训练]{.kicker}

把一个样例的分类**间隔**定义成真实类别的 logit 减去最高竞争 logit，$m = o_y - \max_{j \neq y} o_j$：

::: {.cols .vc}
::: {.col}
- **0-1 误差不可微：** 分类器在 $m < 0$ 时犯错，在 $m > 0$ 时正确。这个阶跃函数在导数存在的地方导数为 $0$，梯度信号为零。
- **凸上界：** 以比特计的两类交叉熵 $\log_2(1 + e^{-m})$，是 $0\text{--}1$ 误差的一个光滑、严格递减的凸上界。
- **犯错的下界：** 每个被分错的样例（$m \le 0$）至少带来 $\log 2 \approx 0.693\text{ nats}$（$1\text{ bit}$）的交叉熵损失。
:::

::: {.col .fig}
![](../img/mdl-clf-margin-losses.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="可分数据、无界权重与温度"}
[置信度与决策边界]{.kicker}

因为 $m > 0$ 时交叉熵还在下降，最小化它会把预测概率推向 $0$ 和 $1$，即便每一个决定都已经正确：

::: {.cols .vc}
::: {.col}
- **线性可分数据上的权重失控：** 若 $(\mathbf{W}, \mathbf{b})$ 把每个训练点都分对（$m^{(i)} > 0$），把 $(c\mathbf{W}, c\mathbf{b})$ 的尺度 $c \to \infty$ 会把损失无界地推向 $0$，决策边界却不变；权重衰减（$\frac{\lambda}{2}\|\mathbf{W}\|_F^2$）重新给出一个有限的极小点。
- **温度缩放：** 在 softmax 之前把 logit 除以 $T > 0$：
  $$\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o} / T)$$
  $T \to 0$ 时变尖、趋向 argmax，$T \to \infty$ 时变平、趋向 $(1/q, \ldots, 1/q)$，却不改变 $\operatorname{argmax}_j o_j$ 或准确率。
:::

::: {.col .fig}
![](../img/mdl-clf-temperature.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="概念检查：softmax 的不变性与交叉熵"}
[概念检查]{.kicker}

请根据 softmax 和交叉熵的性质，解答下面三个问题：

1. **平移不变性：** 已知 $\mathrm{softmax}(2, 0, 0) \approx (0.79, 0.11, 0.11)$，因为 $e^2 \approx 7.39$。那么 $\mathrm{softmax}(102, 100, 100)$ 是多少，类别 $1$ 比类别 $2$ 的可能性大多少倍？
2. **诚实的校准（Gibbs 不等式）：** 对那些有 $60\%$ 的时候是衬衫、$40\%$ 的时候是 T恤的含糊图像，哪个常数预测的期望交叉熵更低：$(0.6, 0.4)$ 还是 $(0.9, 0.1)$？
3. **替代误差的上界：** 若一个分类器在 $60{,}000$ 张训练图像上的平均交叉熵损失是 $0.10\text{ nats}$，它最多能分错多少张训练图像？

::: {.d2l-note .fragment .fade-up}
**解答：** **（1）** 每个 logit 减去 $100$，得到 $\mathrm{softmax}(2, 0, 0) \approx (0.79, 0.11, 0.11)$，比值是 $e^{102-100} = e^2 \approx 7.39$。**（2）** $(0.6, 0.4)$ 给出 $H(\mathbf{p}) = -0.6\log 0.6 - 0.4\log 0.4 \approx 0.67\text{ nats}$，低于 $(0.9, 0.1)$ 的 $-0.6\log 0.9 - 0.4\log 0.1 \approx 0.98\text{ nats}$。**（3）** 总损失是 $60{,}000 \times 0.10 = 6{,}000\text{ nats}$，每次错误（$m \le 0$）至少花费 $\log 2 \approx 0.693\text{ nats}$，因此最多 $6{,}000 / 0.693 \approx 8{,}656$ 次错误（$14.4\%$）。
:::
:::

::: {.slide title="小结：softmax 回归的要点"}
[本节小结]{.kicker}

| 概念 | 数学形式 | 关键性质 / 实践作用 |
|:--|:--|:--|
| **独热目标** | $\mathbf{y} \in \{0, 1\}^q,\; y_y = 1,\; \sum_j y_j = 1$ | 每一对类别的距离都是 $\sqrt{2}$；本身是合法的类别分布 |
| **批量仿射 logit** | $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b} \in \mathbb{R}^{n \times q}$ | $d \cdot q + q$ 个参数（Fashion-MNIST 上是 $7{,}850$ 个）；边界是平坦超平面 |
| **softmax 算子** | $\hat{y}_j = \exp(o_j) / \sum_{k=1}^q \exp(o_k)$ | 保持次序（$\operatorname{argmax} \hat{y}_j = \operatorname{argmax} o_j$）；平移不变（$\mathrm{softmax}(\mathbf{o}+c\mathbf{1}) = \mathrm{softmax}(\mathbf{o})$） |
| **对数几率与 $q=2$ 的极限** | $o_i - o_j = \log(\hat{y}_i / \hat{y}_j),\; \hat{y}_1 = \sigma(o_1 - o_2)$ | logit 之差就是对数几率；两类 softmax 等于二元逻辑回归 |
| **交叉熵损失** | $l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y = \log\sum_k \exp(o_k) - o_y$ | 负对数似然；关于 $(\mathbf{W}, \mathbf{b})$ 凸；是 $0\text{--}1$ 误差的上界（犯错时 $\ge \log 2$） |
| **logit 梯度与权重梯度** | $\nabla_{\mathbf{o}} l = \hat{\mathbf{y}} - \mathbf{y},\; \nabla_{\mathbf{W}} L = \frac{1}{n}\mathbf{X}^\top(\hat{\mathbf{Y}}-\mathbf{Y})$ | 预测减去目标；在自信的错误上不会消失（平方误差则会） |
| **温度缩放** | $\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o} / T),\; T > 0$ | 调节置信度（$T \to 0$ 为 argmax，$T \to \infty$ 为均匀），不改变类别预测 |
:::
