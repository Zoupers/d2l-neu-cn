# 进一步阅读（Further Reading）
:label:`sec_mdl-probability-statistics-further-reading`

本节末尾的书单收集了配合本章所教内容的书籍与课程。我们先转向本章略去的内容。顺着本章的顺序，每一则短注都从我们讲过的某个方法的局限出发，说明文献如何越过它。其中两个想法，共形预测（conformal prediction）与置信序列（confidence sequence），在实践中立刻有用：它们在真实实验的杂乱条件下，修补 :numref:`sec_mdl-statistics` 的区间与检验。另一些，例如 VC 维（VC dimension），主要具有理论兴趣；还有一些，例如梯度（gradient）噪声是否真是重尾（heavy-tailed），仍在激烈争论。书中后面没有任何内容依赖本节，因此把它当作继续探索的地图即可。

## 概率模型（Probability Models）

我们从对分布（distribution）处理的三个推广开始：一类悄悄夹在离散与连续之间的微妙分布、方差（variance）无穷的平均所服从的极限律（limiting law），以及选项彼此相似时 softmax 的一个经典怪癖。

### 既无原子也无密度的分布（Distributions Without Atoms or Densities）

在 :numref:`sec_mdl-random_variables` 里，我们指出具有密度（density）的随机变量（random variable）没有点质量（原子，atom），并把每一个分布当作离散、具有密度的连续，或二者的混合。令人惊讶的是，逆命题并不成立：没有原子并不足以保证存在密度。要看清原因，在 $[0, 1]$ 上用三进制构造一个随机数，只用数字 $0$ 与 $2$，每一位独立地用一枚公平硬币选取。它的累积分布函数（cumulative distribution function）处处连续，因此没有任何单点携带正概率，然而它的全部质量都坐落在康托尔集（Cantor set）上，而该集的总长度为零。没有任何密度函数能在一个长度为零的集合上积分到 $1$。

*勒贝格分解*（Lebesgue decomposition）完成这一分类：实直线上的每一个概率（probability）分布，都是离散部分、具有密度的部分，以及像康托尔分布那样的*奇异连续*（singular continuous）部分的混合。具有密度，恰好对应于关于长度*绝对连续*（absolutely continuous）；此时 Radon–Nikodym 定理给出这份密度。:citet:`Billingsley.1995` 在这一测度论（measure theory）基础上展开概率，那里期望（expectation）变成对分布的一次积分，而本章的求和与积分只是两个特例。

### 重尾与稳定律（Heavy Tails and Stable Laws）

如 :numref:`sec_mdl-random_variables` 所指出，独立柯西（Cauchy）抽取的平均仍服从完全相同的柯西分布，而练习 :exref:`ex_mdl-random-variables-heavy-tail-averages` 表明，具有幂律尾的变量的平均，稳定下来的速度远慢于熟悉的 $1/\sqrt{n}$ 速率。如果它们并不趋向高斯（Gaussian），它们收敛到什么？当尾部 $P(|X| > x)$ 按 $x^{-\alpha}$ 衰减且 $0 < \alpha < 2$ 时，方差无穷，适当中心化的和若按 $n^{1/\alpha}$ 而不是 $\sqrt{n}$ 缩放，便收敛到一个 *$\alpha$-稳定*（$\alpha$-stable）律。柯西分布是 $\alpha = 1$ 的对称稳定律，而高斯坐落在边界 $\alpha = 2$。:citet:`Gnedenko.Kolmogorov.1954` 展开这些极限律的经典理论。

在深度学习（deep learning）里，重尾既在小批量（minibatch）梯度噪声中引起注意——:citet:`Simsekli.Sagun.Gurbuzbalaban.2019` 把它建模为 $\alpha$-稳定——也出现在训练后权重矩阵的特征值（eigenvalue）谱中 :cite:`Martin.Mahoney.2021`。不过请备好一撮盐：这类经验主张都依赖估计尾指数 $\alpha$，而那些估计会随你往尾部看多远而剧烈变动。

### 选择模型与无关选项（Choice Models and Irrelevant Alternatives）

在 :numref:`subsec_mdl-softmax-origins` 里，我们通过给每个选项的得分加上独立的 Gumbel 噪声来推出 softmax。这一独立性（independence）的一个后果是，任意两个选择之间的赔率比 $p_i / p_j = e^{z_i - z_j}$ 忽略菜单上的每一个其他选项。一旦两个选项几乎是复制品，这一性质就垮掉。设想一位通勤者在开车与乘坐红色巴士之间均匀分流。如果城市再加一辆完全相同的蓝色巴士，通勤者仍应有一半时间开车，并把剩下的一半在两辆巴士之间分流。然而在 softmax 下，三个选项各自得到概率 $\tfrac{1}{3}$。

允许相似选项的噪声相关（例如嵌套 logit 模型，或带相关高斯噪声的 probit 模型），能把汽车的概率保持在 $\tfrac{1}{2}$ 附近，代价是失去闭式（closed form）的选择概率。:citet:`McFadden.1974` 从 Gumbel 噪声推出 logit，并指出这一限制——称为 Luce 的*无关选项独立性*（independence of irrelevant alternatives）——是它的核心建模局限。

## 估计与检验（Estimation and Testing）

:numref:`sec_mdl-statistics` 的置信区间（confidence interval）与假设检验（hypothesis test）依赖三件便利：高斯近似、误差的已知模型，或在看见数据之前就固定的样本量。下面三个主题各自表明，当我们放弃其中一根拐杖时会发生什么。

### 更好的自助法区间（Better Bootstrap Intervals）

:numref:`sec_mdl-statistics` 的简单百分位自助法（bootstrap）继承了重采样估计中的任何偏差（bias）或偏斜（skewness），因此在小样本或偏斜统计量上，它的实际覆盖率可以明显低于名义水平。两处改进补上大部分缺口。*学生化*（studentized）自助法重采样的是自归一化枢轴 $(\hat\theta^* - \hat\theta)/\widehat{\textrm{se}}^*$，而不是 $\hat\theta^*$ 本身；而 *BCa*（偏差校正与加速，bias-corrected and accelerated）区间移动百分位截断，以同时计入偏差以及标准误（standard error）随 $\theta$ 变化的方式。对单侧区间，这两处改进都把覆盖误差从 $1/\sqrt{n}$ 阶降到 $1/n$ 阶 :cite:`Hall.1992`。在数千个测试样本上报告准确率（accuracy）时很少需要它们，但在小型评估集或错误率之比上，它们立刻见效。:citet:`DiCiccio.Efron.1996` 对这些方法给出清晰的综述。

### 共形预测（Conformal Prediction）

训练好的神经网络（neural network）交给我们一个点预测，但除非我们愿意假定一个参数化误差模型，它并不给出带有保证覆盖的预测区间。*分裂共形预测*（split conformal prediction）完全绕开建模假设。用 $n$ 个留出的校准点，我们给模型在每一点上错得多厉害打分，例如用残差 $|y - f(\mathbf{x})|$。对新的输入，我们随后返回每一个得分不超过第 $\lceil(n+1)(1-\alpha)\rceil$ 小校准得分的标签（label）。

只要校准点与测试点可交换，所得预测集就以至少 $1 - \alpha$ 的概率包含真实标签，对*任何*模型和*任何*数据分布都成立。证明用的是置换检验（permutation test）背后的同一对称性：在可交换性下，测试得分在全部 $n + 1$ 个得分中的秩是均匀的。实践中有一条告诫要紧：该保证对输入平均成立，而不是对每一个单独输入条件成立。:citet:`Vovk.Gammerman.Shafer.2022` 展开完整理论，:citet:`Angelopoulos.Bates.2023` 提供一份易读教程，并附分类与回归的代码。

### 置信序列（Confidence Sequences）

:numref:`sec_mdl-statistics` 的 $z$ 检验假定你在看见任何一个结果之前就选定了样本量 $n$。如果你改为在每一批之后偷看正在进行的实验，并在 $p < 0.05$ 的那一刻停下，那么只要看得足够久，虚警几乎必然发生。练习 :exref:`ex_mdl-statistics-peeking` 构造一个高斯混合鞅检验，无论你检查多少次都保持有效。*置信序列*把这一想法推到完整区间：它们在每一个样本量 $n$ 上同时成立，适用于任何有界或次高斯（sub-Gaussian）数据，而不只是单一参数模型。这份自由的代价是更宽的区间，不过对最尖锐的边界，额外宽度增长得异常缓慢，只像 $\sqrt{\log\log n}$。:citet:`Howard.Ramdas.McAuliffe.ea.2021` 从非负上鞅构造这些序列，:citet:`Johari.Koomen.Pekelis.ea.2017` 描述始终有效的 $p$ 值（$p$-value）如何部署在一个商业 A/B 测试平台上。

## 用后验计算（Computing with Posteriors）

在 :numref:`sec_mdl-bayesian-computation` 里，我们在一个两参数后验（posterior）上使用单条马尔可夫链，即随机游走 Metropolis 算法。真实的贝叶斯模型有成千上万乃至数百万个参数，这要求更锐利的采样器与可扩展的近似。

### Gibbs 采样与哈密顿蒙特卡洛（Gibbs Sampling and Hamiltonian Monte Carlo）

随机游走 Metropolis（:numref:`sec_mdl-bayes-mcmc`）需要在每一个方向上调节提议尺度，并以微小的扩散步向前挪。当后验是高维或紧密相关时，链把大部分时间浪费在来回游荡上。*Gibbs 采样*（Gibbs sampling）通过一次从精确条件分布更新一个坐标来避开提议调节，因此每一步都被接受；代价是那些条件分布必须容易采样，而坐标之间的强相关仍会拖慢它 :cite:`Geman.Geman.1984`。

*哈密顿蒙特卡洛*（Hamiltonian Monte Carlo）采取更物理的做法：它把 $-\log\tilde{p}$ 当作势能，注入一个随机动量，并用梯度（gradient）模拟所得轨迹许多步。因为动力学几乎守恒能量，一次提议就可以在后验上滑过很远，仍以高概率被接受。:citet:`Neal.2011` 对该方法及其调节给出清晰的介绍，:citet:`Hoffman.Gelman.2014` 用 No-U-Turn 采样器自动选择轨迹长度，后者成为 Stan 背后的默认引擎。

### 神经网络的后验（Posteriors of Neural Networks）

:numref:`sec_mdl-bayesian-computation` 里的每一个算法，每一步都要在整个数据集上评估完整的对数联合，而拉普拉斯近似（Laplace approximation）需要存储并求逆一个 $d \times d$ 的海森矩阵（Hessian）。对一个有数百万参数、数百万训练样本的神经网络，二者都不可行。*随机梯度朗之万动力学*（stochastic-gradient Langevin dynamics）改写练习 :exref:`ex_mdl-bayesian-computation-mala` 的未调整朗之万更新：插入小批量梯度与递减步长，用与普通随机梯度下降（stochastic gradient descent, SGD）相同的每步代价，换掉 Metropolis 接受检查 :cite:`Welling.Teh.2011`。拉普拉斯近似以另一种方式放大：只保留曲率中信息最多的那一片——每层一块克罗内克分解（Kronecker-factored）的块，或仅仅最后一层的海森矩阵。:citet:`Daxberger.Kristiadi.Immer.ea.2021` 表明，这些轻量近似常常以极小一部分计算，匹配代价高得多的贝叶斯方法。

## 集中与学习理论（Concentration and Learning Theory）

下面前两个主题把 :numref:`sec_mdl-concentration-generalization` 与 :numref:`sec_mdl-generalization-bounds` 的工具推广到简单平均与 Rademacher 复杂度（Rademacher complexity）之外。后两个接手我们理论各节收尾时留下的谜题：如何为算法实际找到的那个特定解证明保证，而不是为它的假设类里潜伏的最坏函数。

### 有界差分与 Lipschitz 函数（Bounded Differences and Lipschitz Functions）

:numref:`sec_mdl-concentration-generalization` 的 Chernoff 方法依赖独立项之和。我们关心的许多量，例如整个模型类上真实风险与经验风险之间的最大间隙，依赖独立输入，却并不是简单的和。*McDiarmid 不等式*（McDiarmid's inequality）把 Hoeffding 界推广到这类函数：把“每一项落在长度为 $c_i$ 的区间里”换成“只改动输入 $i$ 至多把函数移动 $c_i$”，同一条尾界 $e^{-2t^2/\sum_i c_i^2}$ 仍然成立；证明把矩母函数（moment generating function）之积换成一个鞅。

高斯向量享有更干净的性质：对任意维数 $d$ 的标准高斯向量，每一个 $L$-Lipschitz 函数 $f$ 都满足 $P(|f - \mathbb{E}f| \ge t) \le 2e^{-t^2/(2L^2)}$。因为欧氏范数（norm）是 $1$-Lipschitz 的，它围绕薄壳的涨落保持 $1$ 阶，无论 $d$ 长到多大。:citet:`Boucheron.Lugosi.Massart.2013` 对这两则结果及其背后的机制给出全面处理。

### VC 维与覆盖数（VC Dimension and Covering Numbers）

在 :numref:`sec_mdl-generalization-bounds` 里，我们通过 Rademacher 复杂度控制无穷假设类。经典的替代办法，是数一个类在有限点集上能产生多少种不同的标记。假设一个二分类器族无法实现任何 $d+1$ 个点的全部 $2^{d+1}$ 种标记（例如，$\mathbb{R}^m$ 中的线性半空间有 $d = m + 1$）。Sauer 引理于是保证，该类在任何 $n \ge d$ 个点上至多产生 $(en/d)^d$ 种标记，而对这些标记取联合界（union bound），得到 $\sqrt{d \log n / n}$ 阶的泛化间隙，这就是 :citet:`Vapnik.Chervonenkis.1971` 的著名论证。对实值函数类，人们改为在每个分辨率 $\epsilon$ 上用有限多个代表覆盖该类；一种称为*链化*（chaining）的技术跨尺度求和，并削掉多余的 $\log n$ 因子 :cite:`Vershynin.2018`。

### PAC-Bayes 界（PAC-Bayes Bounds）

:numref:`sec_mdl-generalization-bounds` 里的每一条界，都防范在看见数据之前就固定的假设类中的最坏函数。*PAC-Bayes* 界转换视角：它评估一个在观察数据*之后*选定的函数上的后验分布 $Q$，并对照事先固定的先验（prior） $P$ 来度量。类复杂度项于是被平方根下的 $D_{\textrm{KL}}(Q\|P)/n$ 取代 :cite:`McAllester.1999`。即便完整假设类巨大，一个始终靠近先验的后验也只付出很小的复杂度惩罚。在这一想法之上，:citet:`Dziugaite.Roy.2017` 围绕随机梯度下降找到的权重优化一个高斯后验，并在一项二元 MNIST 任务上，对参数远多于训练样本的随机网络给出非空洞的泛化界。

### 算法稳定性（Algorithmic Stability）

随机标签实验（:numref:`subsec_random_labels`）清楚表明，神经网络*能够*表示的函数类，远远大于随机梯度下降在真实数据上实际走到的那个子集。*算法稳定性*（algorithmic stability）给学习算法定界，而不是给假设类定界。如果换掉任何一个训练样本，至多把学到的模型在任何测试点上的损失（loss）移动 $\beta$，那么期望泛化间隙也是 $\beta$ 阶，而 McDiarmid 不等式把这一期望提升为高概率界 :cite:`Bousquet.Elisseeff.2002`。对光滑、Lipschitz 的凸损失，随机梯度下降是稳定的，且 $\beta$ 正比于步长之和除以 $n$；当训练步数更少或步长更小时，这给出更紧的保证 :cite:`Hardt.Recht.Singer.2016`。

## 由计数得到的分类器（Classifiers from Counts）

我们以 :numref:`sec_mdl-naive_bayes` 的两个延续收尾：当单一温度不够时修补未校准的概率，以及用生成式分类器从未标注数据中学习——纯粹判别式拟合无法直接做到这一点。

### 超越单一温度的校准（Calibration Beyond One Temperature）

温度缩放（temperature scaling）（练习 :exref:`ex_mdl-naive-bayes-temperature-scaling`）在分类器的得分准确到只差一个乘性尺度时有效。当畸变更复杂时，更丰富的映射有帮助。*Platt 缩放*（Platt scaling）在把二元得分映射到概率的逻辑曲线内部同时拟合斜率与偏移 :cite:`Platt.1999`，而保序回归（isotonic regression）拟合任何非减函数；:citet:`Zadrozny.Elkan.2002` 把保序回归用于校准朴素贝叶斯（naive Bayes）与其他分类器。权衡是熟悉的：更灵活的校准器需要更多留出数据以免过拟合（overfitting），而对现代深度网络，单一温度往往同样有效 :cite:`Guo.Pleiss.Sun.Weinberger.2017`。

### 半监督朴素贝叶斯（Semi-Supervised Naive Bayes）

在许多真实问题里，标注样本昂贵，而未标注输入充足。因为朴素贝叶斯建模每个类别如何生成其特征，未标注样本可以自然地进入似然（likelihood）：把它缺失的类别当作潜变量（latent variable）。:numref:`sec_mdl-latent-em-elbo` 的期望最大化（expectation–maximization, EM）算法随后在两步之间交替：为未标注样本计算类别后验，并用这些后验作为分数标签来更新词或像素计数。:citet:`Nigam.McCallum.Thrun.ea.2000` 表明，当只有少数文档被标注时，文本分类的准确率有实质提升，同时也警告：当生成模型拟合数据很差时，未标注数据可能有害。

## 概率与统计学的一般资源（General Probability and Statistics Resources）

**书籍**

- [Introduction to Probability — Blitzstein & Hwang](https://probabilitybook.net/)：对随机变量、期望、条件化以及 :numref:`sec_mdl-random_variables` 与 :numref:`sec_mdl-distributions` 的具名分布作引人入胜的介绍；哈佛 Stat 110 附有免费 PDF。
- [Mathematics for Machine Learning — Deisenroth, Faisal & Ong](https://mml-book.github.io/)：第 6 章对概率与分布作自成一体的复习，包括 :numref:`sec_mdl-exponential-family` 的指数族（exponential family）。
- [All of Statistics — Wasserman](https://www.stat.cmu.edu/~larry/all-of-statistics/)：对估计、检验、置信区间与自助法作简洁、便于计算机科学家阅读的处理，覆盖 :numref:`sec_mdl-statistics` 与 :numref:`sec_mdl-maximum_likelihood`；配套页面包括勘误、代码与数据集。
- [Computer Age Statistical Inference — Efron & Hastie](https://hastie.su.domains/CASI/)：探讨自助法、大规模检验，以及频率学派与贝叶斯推断的关系，补充 :numref:`sec_mdl-statistics`。
- [Pattern Recognition and Machine Learning — Bishop](https://www.microsoft.com/en-us/research/publication/pattern-recognition-machine-learning/)：覆盖指数族、混合模型与期望最大化（:numref:`sec_mdl-latent-em-elbo`），以及 :numref:`sec_mdl-bayesian-computation` 的拉普拉斯与变分近似；Microsoft Research 提供免费 PDF。
- [Probabilistic Machine Learning: An Introduction — Murphy](https://probml.github.io/pml-book/book1.html)：经由概率与决策理论展开机器学习（machine learning），包括最大后验（maximum a posteriori, MAP）估计（:numref:`sec_mdl-maximum_likelihood`）与生成式分类器（:numref:`sec_mdl-naive_bayes`），并有免费草稿与可运行笔记本（notebook）。
- [Information Theory, Inference, and Learning Algorithms — MacKay](https://www.inference.org.uk/itila/book.html)：把推断与信息论（information theory）织在一起；其中关于拉普拉斯方法、蒙特卡洛（Monte Carlo）方法与变分推断（variational inference）的章节配合 :numref:`sec_mdl-bayesian-computation`。
- [Bayesian Data Analysis — Gelman et al.](https://sites.stat.columbia.edu/gelman/book/)：覆盖先验、后验、带诊断的马尔可夫链蒙特卡洛（Markov chain Monte Carlo），以及 :numref:`sec_mdl-bayesian-computation` 的实用贝叶斯工作流；第三版有免费 PDF。
- [High-Dimensional Probability — Vershynin](https://www.math.uci.edu/~rvershyn/papers/HDP-book/HDP-book.html)：展开集中不等式（concentration inequality）、次高斯变量与高维几何，延伸 :numref:`sec_mdl-concentration-generalization`。
- [Understanding Machine Learning: From Theory to Algorithms — Shalev-Shwartz & Ben-David](https://www.cs.huji.ac.il/~shais/UnderstandingMachineLearning/)：如 :numref:`sec_mdl-generalization-bounds` 那样推导一致收敛（uniform convergence）、Rademacher 复杂度与间隔界；作者提供免费 PDF。

**课程与视频讲座**

- [Statistics 110: Probability — Harvard (Blitzstein)](https://stat110.hsites.harvard.edu/)：为 :numref:`sec_mdl-random_variables` 与 :numref:`sec_mdl-distributions` 提供讲座视频、习题集，以及 250 多道带解答的练习题。
- [Stat 110 lecture videos — YouTube](https://stat110.hsites.harvard.edu/youtube)：包含关于概率、分布与条件化的完整讲座系列。

**教程与笔记**

- [Probability Theory Review — Stanford CS229 (Maleki & Do)](https://cs229.stanford.edu/section/cs229-prob.pdf)：复习面向机器学习的随机变量、期望、方差、高斯分布与多元概率，作为 :numref:`sec_mdl-random_variables` 的简明配套。

[讨论](https://d2l.discourse.group/t/36864)
