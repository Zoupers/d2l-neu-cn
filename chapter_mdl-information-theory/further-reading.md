# 进一步阅读（Further Reading）
:label:`sec_mdl-information-theory-further-reading`

本章的主要各节只停留在我们能干净地证明、
并能在小例子上核对的结果上。下面每一则短注都从某一节
停下的地方接着讲，覆盖没有进入核心路径的邻近想法。如果你
时间紧，先读日常实践里最直接出现的
三个主题：模型校准（model calibration）、缩放定律（scaling law）里那个不可约损失（irreducible loss）
常数，以及互信息（mutual information）估计器（estimator）的偏差–方差（bias--variance）权衡。
比特回传编码（bits-back coding）也值得一读，只因为这个技巧实在
巧妙。信道容量（channel capacity）与信息几何（information geometry）完全可以稍后再看，本书
后文也不依赖这一页。

## 熵与损失（Entropy and Losses）

### 训练之后的校准（Calibration after Training）

原则上，最小化总体对数损失（population log-loss）会恢复真实的条件
类别概率（conditional class probability）（:numref:`subsec_mdl-irreducible-loss`），而这些概率
自动就是校准的。然而，训练好的神经网络（neural network）很少停在那个
最优处。正如 :citet:`Guo.Pleiss.Sun.Weinberger.2017` 指出的，现代
网络倾向于朝一个特定方向出错：它们过自信（overconfident）。
独热（one-hot）训练标签是一个主要原因。因为它们奖励把
胜出的 logit 推到无穷远、甩开其余各项
（:numref:`sec_mdl-information_theory`），一旦网络把训练集（training set）
分类得完美无缺，它继续降低损失的唯一办法，就是把各个
logit 推得越来越开。训练后期，同一批作者看到
留出（held-out）对数损失开始上升，即便留出分类错误（classification error）
保持平坦：网络过拟合（overfitting）的是它的概率估计，而不是
它的决策。温度缩放（temperature scaling）（:numref:`sec_classification`）用一个
在留出验证集（validation set）上拟合的标量，修好了其中很大一部分。它就是
蒸馏（distillation）里用的同一个温度参数，在这里被改用来软化
过自信的预测。

这样一种事后再校准能走多远？令
$\bar{\mathbf{p}}(\mathbf{q})$ 表示模型（model）输出概率向量
$\mathbf{q}$ 的全部输入上，实际的经验类别频率（empirical class frequency）。
由于任何交叉熵（cross-entropy）都分解成一项熵（entropy）加上一项 KL
散度（KL divergence），把这条恒等式在每一个预测向量
$\mathbf{q}$ 上条件地用下去，就把留出对数损失拆成两块：

$$
\mathbb{E}\big[-\log q_y\big]
= \mathbb{E}_{\mathbf{q}}\big[D_{\textrm{KL}}\big(\bar{\mathbf{p}}(\mathbf{q}) \,\|\, \mathbf{q}\big)\big]
+ \mathbb{E}_{\mathbf{q}}\big[H\big(\bar{\mathbf{p}}(\mathbf{q})\big)\big].
$$

第一项以奈特（nat）度量误校准（miscalibration）：当且仅当
事件实际发生的频率与模型预测概率所声称的一样时，它才消失。
第二项是即便我们已经知道模型的预测之后，关于真实标签
仍然剩下的不确定性。对预测概率的任何事后
重映射（remapping）都可以把第一项推向零，却永远
减不了第二项。温度缩放不过是这类
重映射的一个单参数族，这使它简单得漂亮，尽管单个标量
修不好一个在某些类别上过自信、在另一些类别上欠自信（underconfident）的
模型。更一般地，每一个恰当评分规则（proper scoring rule）都有类似的
分解，拆成一项散度与一项熵
:cite:`Gneiting.Raftery.2007`。

### 相对于参考的熵（Entropy Relative to a Reference）

在 :numref:`subsec_mdl-differential-entropy` 里，我们看到
微分熵（differential entropy）的一个别扭怪癖：把单位从米换成厘米，它会向上平移
$\ln 100$。相比之下，KL 散度纹丝不动，因为比值里的两个
密度按同一个因子重新缩放。我们可以让熵获得
同样的坐标不变性（coordinate invariance）：对着一个参考密度（reference density） $m$
来度量它，定义 $-\int p \log(p/m)\,dx = -D_{\textrm{KL}}(p\|m)$。普通的
微分熵 $h$ 只是我们碰巧选用的单位下 $m = 1$
的特例。因为每米为一的均匀密度与每厘米为一的均匀密度不是同一个
测度，那个 $\ln 100$ 的平移其实是一次隐藏的参考
更换。:citet:`Jaynes.1968` 把这种相对形式推导为
越来越细的网格上离散熵的极限；有了它，最大熵
原理（maximum-entropy principle）就取自然的形式：“在约束允许的范围内，尽量靠近参考测度。”
差一个符号，变分
自编码器（variational autoencoder）（:numref:`subsec_mdl-variational-bottleneck`）里的 KL 惩罚就是这种
熵，其中先验（prior）扮演 $m$ 的角色，这也是它在潜空间（latent space）的
光滑重参数化（reparameterization）下保持不变的原因。

## 编码与压缩（Codes and Compression）

### 没有模型的压缩（Compression without a Model）

:numref:`sec_mdl-coding-compression` 里的每一个压缩器（compressor）都依赖一个显式的
概率模型（probabilistic model）来预测下一个符号（symbol）。Lempel–Ziv 家族完全
甩掉了这个要求。LZ77 :cite:`Ziv.Lempel.1977` 把
任何重复的子串换成一个指回更早出现处的短指针，
而 LZ78 :cite:`Ziv.Lempel.1978` 在扫描文件时当场建起一部短语
字典。引人注目的是，两个算法都是*通用的*（universal）：对任何
平稳遍历信源（stationary ergodic source）（粗略地说，其长期统计量由
单独一个长样本揭示的信源），随着文件增长，它们的平均码长逼近真正的熵率（entropy rate），尽管事先没有人告诉它们关于
信源的任何事情。然而实践中，向那个极限的收敛很慢。在
《时间机器》（*The Time Machine*）上，`zlib`（它把 LZ77 与 Huffman 编码（Huffman coding）配对）用 $2.84$
每字符比特（bit），而 :numref:`subsec_mdl-lm-compressor` 的简单计数模型（counting model）
——它从前面三个字符预测每一个字符——已经降到 $2.55$。

### 比特回传编码（Bits-Back Coding）

像变分自编码器这样的潜变量模型（latent-variable model），无法直接
驱动 :numref:`subsec_mdl-arithmetic-coding` 的算术编码器（arithmetic coder）。算术编码（arithmetic coding）需要精确的边际概率（marginal probability） $p(x)$，而模型只
给我们证据下界（evidence lower bound, ELBO）（:numref:`sec_mdl-latent-em-elbo`），一个由
近似后验（approximate posterior） $q(z \mid x)$ 构成的、关于
$\log p(x)$ 的下界。令人惊讶的是，
这个下界仍然对应一个可达到的文件长度，靠的是一个
巧妙的对偶（duality）：解码一条压缩流，在数学上与
采样（sampling）是同一件事。如果你把随机比特喂进一个为 $q(z \mid x)$ 设计的解码器（decoder），
它大约消耗 $\log_2 1/q(z \mid x)$ 比特，并输出一个从 $q$ 抽出的潜变量样本
$z$。

*比特回传编码*把这个观察变成一套实用方案。假定
发送方已经有一份装着更早数据点的压缩文件；因为好的
压缩去掉冗余，那份文件末尾的比特看起来
与随机抛硬币无法区分。为了编码一个新数据点 $x$，
发送方从文件末尾借来 $\log_2 1/q(z \mid x)$ 比特，并用
$q(z \mid x)$ “解码”它们，抽出一个潜变量 $z$。然后发送方
用 $p(x \mid z)$ 编码 $x$，用先验 $p(z)$ 编码 $z$，把两者都
追加到文件上。要解开 $x$，接收方把过程反过来：它从
先验解码 $z$，从 $p(x \mid z)$ 解码 $x$，然后用
$q(z \mid x)$ *重新编码* $z$，这就把借来的比特放回原处。
总体上，文件增长了 $\log_2 1/p(x \mid z) + \log_2 1/p(z)$ 比特，
又缩小了 $\log_2 1/q(z \mid x)$ 比特，因此在
$q$ 下它的期望（expectation）净增长就是负的 ELBO。因为接收方必须按
后进先出的顺序撤销发送方的操作，底下的编码器（coder）必须表现得
像一个栈（stack）。比特回传论证本身可以追溯到
:citet:`Wallace.1990` 与 :citet:`Hinton.Van-Camp.1993`，而
:citet:`Frey.Hinton.1997` 在
传统算术编码之上用它造出了第一个能工作的编码器，传统算术编码则表现得像一个队列（queue）。非对称数字系统（asymmetric numeral systems） :cite:`Duda.2013` 天生
基于栈，:citet:`Townsend.Bird.Barber.2019` 用它们演示了
用一个小变分自编码器压缩 MNIST，速率就在其
负 ELBO 附近。

### 超出两部码的描述长度（Description Length beyond Two-Part Codes）

:numref:`subsec_mdl-mdl` 的两部码（two-part code）以某个选定的精度显式
编码模型参数（parameter），这使得总描述长度（description length）
对参数空间离散化（discretize）得有多细很敏感。*预序贯*（prequential）码完全避免发送任何参数。相反，它用
拟合到迄今所见各点的模型来编码每一个数据点，就像
:numref:`subsec_mdl-lm-compressor` 里的自适应计数模型，因此学习
模型的代价被直接吸收进数据码长。
:citet:`Blier.Ollivier.2018` 用预序贯编码压缩深度神经网络的训练
标签，得到的码远短于
两部码或变分码（variational code）（后者把比特回传编码用到
网络权重（weight）上）。即便一个严重过参数化（overparameterized）的网络，用这种方式度量时也会压缩它的
标签。:citet:`Grunwald.2007` 同时发展了
预序贯码与归一化最大似然（normalized maximum likelihood），后者是
相对于事后选定的类中最好模型、最小化最坏情形遗憾（worst-case regret）的那种
码。把这种压缩观点推到理论极端，就通向
Kolmogorov 复杂度（Kolmogorov complexity），即输出这些数据的最短计算机程序的
长度，它统一了所有这些想法，尽管它以
不可计算著称 :cite:`Li.Vitanyi.2019`。

### 缩放定律的常数（The Constant of a Scaling Law）

在 :numref:`sec_scaling-laws` 里，许多尺度上语言模型（language model）的
留出损失被建模成一个常数 $E$ 加上两项幂律（power-law），一项
随参数个数衰减，另一项随
训练词元（token）个数衰减 :cite:`hoffmann2022training`。人们很容易把 $E$ 读成
自然文本的真正熵，而在最好的情形下，$E$ 确实对应
每词元熵率（:numref:`subsec_mdl-entropy-rate`），也就是
任何期望损失（expected loss）都不能落到其下的地板。然而实践中，$E$ 只是一个
拟合出来的回归常数，从全部都远高于
它的那些损失外推而来，并不是对熵率的直接测量。:citet:`kaplan2020scaling`
更早的工作拟合了类似的缩放曲线，完全没有加性
常数，这个近似在足够大的尺度上终将垮掉，因为损失不能落到熵地板以下。也请
记住，$E$ 是按词元测量的：在不同
分词器（tokenizer）下拟合的常数，要等到两者都换算成每字节比特（bits per byte）
（:numref:`subsec_bits-per-byte`）之后，才能直接比较。

## 比较分布（Comparing Distributions）

### Rényi 散度与隐私（Rényi Divergences and Privacy）

当我们反复运行一个随机化算法（randomized algorithm）时，它关于单独一条训练记录
泄漏多少？差分隐私（differential privacy）把这种泄漏形式化为
算法在仅相差那一条记录的两个数据集上的输出分布之间的一个
散度。因为差分隐私的随机梯度下降（stochastic gradient descent, SGD）在每一个
梯度（gradient）步注入噪声，并且跑成千上万次迭代，我们需要一个
能在独立步骤之间干净复合的散度。阶为 $\alpha$ 的 Rényi
散度（Rényi divergence） :cite:`Renyi.1961`，

$$
D_\alpha(P\|Q) = \frac{1}{\alpha - 1}\log\sum_x p(x)^\alpha q(x)^{1-\alpha},
$$

具有这个性质。注意对数坐在求和的*外面*，
而 f-散度（f-divergence）把它的凸函数（convex function）用在里面。因为求和
在独立坐标上分解，对数把那个乘积变成
求和，因此 $D_\alpha$ 在独立步骤上干净地相加，正如 KL
散度那样，而不像 $\chi^2$ 或全变差距离（total variation distance）。Rényi
差分隐私（Rényi differential privacy） :cite:`Mironov.2017` 对单独一个带噪声的
步骤界定 $D_\alpha$，再把那个界在整次训练运行上加起来。虽然 KL
散度也跨步骤相加，它只在平均意义上控制对数密度比（log-density ratio）
$\log(p(x)/q(x))$。因为 $D_\alpha$ 随
$\alpha$ 单调增加，从 $\alpha \to 1$ 时的 KL 散度插值到 $\alpha \to \infty$ 时的最坏情形
对数比，选择更大的阶 $\alpha$ 也能
防住稀有的高泄漏输出。
:citet:`Van-Erven.Harremoes.2014` 提供这些极限
与不等式的一份详尽目录，而
:numref:`sec_mdl-divergences-distances` 的习题
:exref:`ex_mdl-divergences-distances-recover-kl-reverse-kl`d
把 $D_\alpha$ 接到
$\alpha$-散度（α-divergence）上。

### 信息几何（Information Geometry）

在 :numref:`sec_mdl-divergences-distances` 里，一次快速的泰勒展开（Taylor expansion）表明，
$q_{\boldsymbol\theta + \mathbf{h}}$
与 $q_{\boldsymbol\theta}$ 之间的每一个光滑 f-散度，到二阶都化为费舍尔信息矩阵（Fisher information matrix）里的二次型（quadratic form）
$\tfrac12 f''(1)\, \mathbf{h}^\top \mathbf{I}(\boldsymbol\theta)\, \mathbf{h}$。
这看起来也许像一个代数
巧合，然而 Chentsov 定理表明事情不可能以
别的方式发生。一个正定（positive definite）二次型给每一个
无穷小步 $\mathbf{h}$ 指定一个长度，把分布空间变成一个
黎曼流形（Riemannian manifold）（度量局部步长，而
:numref:`sec_mdl-what-is-a-divergence` 的那些度量则度量两个
分布之间的全局距离）。对有限集上的分布，Chentsov 证明，
费舍尔信息（Fisher information）在相差一个正常数的意义下，是把原始数据换成一个充分统计量（sufficient statistic）时仍然保持不变的*唯一*黎曼度量（Riemannian metric）
:cite:`Cencov.1982`。每一个 f-散度都共享这种不变性：
因为数据可以从一个充分统计量重新抽样而不必知道
$\boldsymbol\theta$，:numref:`subsec_mdl-f-div-data-processing` 的数据处理
不等式（data processing inequality）在两个方向上都适用，从而迫使
等式成立。因此，任何光滑
f-散度的局部二次近似都必须是费舍尔信息的一个倍数。按这种几何度量长度来走梯度步，就得到自然梯度（natural gradient），
K-FAC 用每层一个克罗内克积（Kronecker product）来近似它
（:numref:`subsec_mdl-preconditioning-ladder`），而
:numref:`sec_ppo` 的 KL 信任域（trust region）到二阶就是这种度量里的一个球。
:citet:`Amari.2016` 充分发展了这种几何视角，表明
最大似然（maximum likelihood）以及期望最大化算法（expectation-maximization algorithm, EM）
（:numref:`sec_mdl-latent-em-elbo`）的两步，都可以理解成正交投影（orthogonal projection）。

### Sinkhorn 散度与切片 Wasserstein（Sinkhorn Divergences and Sliced Wasserstein）

把一个最优传输（optimal transport）距离变成高维
小批量（minibatch）上的实用损失，会碰上两个障碍：计算代价与统计偏差（bias）。
熵正则化（entropic regularization）（:numref:`subsec_mdl-sinkhorn`）解决了
计算问题，却引入一个微妙的偏差：一个分布到它自身的正则化
传输代价严格非零，因此被训练来最小化它的模型
倾向于收缩到一个比数据更窄的分布。
:numref:`sec_mdl-test-functions-transport` 里习题
:exref:`ex_mdl-divergences-distances-sinkhorn-divergences`
的 Sinkhorn 散度（Sinkhorn divergence）通过减去
两个自传输代价的平均来修好这一点。那道习题之外，还有使
它成为一个可信训练目标的定理：在有界域上，用
欧氏距离（Euclidean distance）或其平方作为地面代价（ground cost），Sinkhorn 散度
非负，当且仅当两个分布一致时等于零，并且
当且仅当模型按分布收敛到
数据时收敛到零 :cite:`Feydy.Sejourne.Vialard.ea.2019`。

*切片*（sliced）Wasserstein 距离走一条完全不同的路。如果我们
把两份高维样本投影到单独一条一维直线上，
最优传输就化为简单地对投影值排序
（:numref:`sec_mdl-optimal-transport`）。把这个一维代价
在许多随机方向上平均，就得到切片 Wasserstein 距离
:cite:`Bonneel.Rabin.Peyre.ea.2015`。高维里的麻烦在于，一个
随机方向很少对准两个分布
真正有差异的那个子空间。为了绕开这一点，:citet:`Deshpande.Zhang.Schwing.2018`
训练一个判别器（discriminator）来抽取有信息的特征（feature），并在那个学到的特征空间里、
而不是在原始像素上计算切片
Wasserstein 距离。

### Wasserstein GAN 里的 Lipschitz 评论家（Lipschitz Critics in Wasserstein GANs）

:numref:`sec_mdl-optimal-transport` 里的 Kantorovich–Rubinstein 对偶
在 1-Lipschitz 函数上优化，这是一个普通神经网络开箱即用不满足的约束。:numref:`sec_gan_objectives`
比较强制它的三种主要办法（权重裁剪（weight clipping）、谱
归一化（spectral normalization）与梯度惩罚（gradient penalty）），而 :numref:`sec_gan_convergence`
详细考察梯度惩罚。特别地，
:citet:`Gulrajani.Ahmed.Arjovsky.ea.2017` 的惩罚把评论家（critic）的梯度范数（norm）
推向一，位置取在真实样本与生成样本之间插值出来的随机点上，
这反映一个几何事实：最优评论家沿着连接匹配点的
运输射线具有单位斜率（slope）（
:numref:`sec_mdl-test-functions-transport` 的习题
:exref:`ex_mdl-test-functions-transport-optimal-critics`d）。

### Stein 变分梯度下降（Stein Variational Gradient Descent）

从一个只通过其得分（score） $s_Q$ 已知的分布 $Q$
抽样，通常需要跑一条很长的随机游走（stochastic random walk）
（:numref:`sec_mdl-scores`）。在 :numref:`sec_mdl-ksd` 里，我们看到核
Stein 差异（kernel Stein discrepancy）度量一个样本分布 $P$ 离这样一个
模型 $Q$ 有多远。Stein 变分梯度下降（Stein variational gradient descent） :cite:`Liu.Wang.2016` 把那个
差异变成一个确定性算法，主动把一组
粒子（particle）运向 $Q$。从任何具有
分布 $P$ 的初始点云出发，每一个粒子 $y$ 沿着速度场（velocity field）

$$
v(y) = \mathbb{E}_{x \sim P}\big[k(x, y)\, s_Q(x) + \nabla_x k(x, y)\big].
$$

走小步。期望里面的两项扮演互补的角色。第一项是
$y$ 附近得分的核加权平均，它把粒子往概率密度（probability density）
更高的区域向上坡引导。第二项是一个排斥力，
把 $y$ 推离它的邻居，接过 Langevin 动力学（Langevin dynamics）里随机噪声的
角色；没有它，每一个粒子都会坍缩到单独一个
模式（mode）上。当归一化到 :numref:`sec_mdl-ksd` 的再生核希尔伯特空间（reproducing kernel Hilbert space）
的单位球时，这个速度场是
$D_{\textrm{KL}}(P\|Q)$ 的最速下降（steepest descent）
方向，以速率
$\|v\| = \mathrm{KSD}(P, Q)$ 降低 KL 散度。引人注目的是，同一个 Stein 算子既充当
拟合优度检验（goodness-of-fit test），又充当粒子运输规则。尽管
粒子仍然需要许多小步，更新是确定性的，并且
粒子合作地散开，这使得该方法很适合
用只有几十个粒子来近似一个后验，例如原论文里
一个小神经网络的权重。

## 互信息（Mutual Information）

### 逼近容量的码（Codes That Approach Capacity）

Shannon 的信道编码定理（channel coding theorem）（:numref:`subsec_mdl-channel-capacity`）
保证，在低于信道容量的每一个速率上可靠通信都是可能的，
但他的证明依赖随机码本（codebook），解码要花指数
时间。弥合那条存在性定理与实用
硬件之间的鸿沟花了几十年。低密度奇偶校验码（low-density parity-check code, LDPC），通过
沿一个稀疏因子图（factor graph）传递消息来高效解码，在实践中非常
接近容量 :cite:`Richardson.Urbanke.2008`。极化码（polar code）
:cite:`Arikan.2009` 更进一步：它们是第一个被证明
在对称二元输入信道上达到容量的显式码族，对分组长度
$n$，编码与解码都在 $O(n \log n)$ 次运算里运行。现代 5G 无线标准把两个家族都投入使用。

### 学到的有损压缩（Learned Lossy Compression）

在 :numref:`subsec_mdl-rate-distortion` 里，我们推导了高斯信源的精确率–失真（rate--distortion）
曲线。对自然照片，没有已知的闭式（closed-form）
率–失真函数，因此任何学到的图像编解码器（codec）都代表
那条未知前沿上方某处的一个实用工作点。
:citet:`Balle.Laparra.Simoncelli.2017` 联合训练三个部件：一个
编码器（encoder）、一个解码器，以及一个*熵模型*（entropy model），后者在量化后的
潜表征（latent representation）上定义一个学到的概率
分布。因为舍入几乎处处梯度为零，他们在训练期间用加性
均匀噪声替换量化（quantization）。他们的目标最小化 $R + \lambda D$，
其中速率 $R$ 是潜变量在
熵模型下的算术编码长度（:numref:`sec_mdl-coding-compression`），$D$ 是
解码图像的重建失真（reconstruction distortion）；改变 $\lambda$ 就通过选取斜率为
$-\lambda$ 的点，描出编解码器的率–失真曲线。在后续工作里，:citet:`Balle.Minnen.Singh.ea.2018` 把
熵模型条件在第二个更小的潜变量上，称为*超先验*（hyperprior），它
捕捉图像复杂度的空间变化，并在同样的视觉质量下大幅降低
比特率（bit rate）。

## 估计互信息（Estimating Mutual Information）

### 上界（Upper Bounds）

:numref:`sec_mdl-mi-estimation` 里发展的每一个变分估计器都是
互信息的一个*下*界。当你想最大化
共享信息时这很有用，但它无法认证一个学到的表征对它本应
丢掉的敏感或受保护属性只保留
*很少*信息。要得到真正的上界，需要访问条件
密度（conditional density） $p(z \mid x)$，而一个随机编码器（stochastic encoder）提供它。变分
信息瓶颈（variational information bottleneck）（:numref:`subsec_mdl-variational-bottleneck`）就是
这样一个上界，使用一个固定的边缘近似（marginal approximation） $r(z)$。对比
对数比上界（contrastive log-ratio upper bound），或称 CLUB :cite:`Cheng.Hao.Dai.ea.2020`，完全去掉了对
$r(z)$ 的需要：它在一个
小批量里对匹配对平均 $\log p(z \mid x)$，再减去对错配对的平均。当 $p(z \mid x)$
是真正的编码器密度时，CLUB 在期望意义上是一个上界。然而在一个
表征与一个受保护属性之间，没有解析的条件
密度可用，因此必须拟合一个神经网络来代替它。这时上界仅当拟合的条件分布在 KL 散度下更接近
真正的联合分布（joint distribution）、而不是边缘之积时才成立，而这个条件
无法在没有我们一开始就缺失的那个密度的情况下被
验证。

### 这些界的偏差与方差（Bias and Variance of the Bounds）

即便给定精确的最优评论家，变分界也面临尖锐的
权衡：NWJ 平均无偏，但方差（variance）很高，而
InfoNCE 方差低，却被封顶在 $\log N$
（:numref:`subsec_mdl-exact-critics`）。:citet:`Poole.Oord.Alemi.ea.2019`
引入单独一个混合参数，在两个
界之间光滑插值，让你可以沿着这条权衡拨动。更糟的是，
:citet:`Song.Ermon.2020b` 证明方差爆炸是根本性的，
而不是任何一个目标的伪迹：对 NWJ 与
Donsker–Varadhan 界，即便有精确评论家，估计器方差也随
真正的互信息指数增长。他们提出的修补裁剪
评论家的密度比（density ratio），以引入偏差为代价驯服方差。简言之，每一种可用的补救都是在
方差与偏差之间挪动误差，而不是消除它。

因为真实数据上很少知道真实互信息，同一批
作者建议不需要已知答案的自洽性（self-consistency）健全性检查：一个
可靠的估计器，在把一个变量的确定性函数
追加到该变量上时应当保持不变，并且在把单独一
对 $(X, Y)$ 换成它自己的两份独立副本时应当加倍。在图像
数据集上，他们评估的标准估计器通不过这些基本测试。作为一条
实用的经验法则，始终把报告的若干
奈特的互信息估计与批量大小（batch size）的对数比较，并且只有在你自己的数据上验证它通过这些
一致性检查之后，才信任一个估计器。

### 带噪声的网络与瓶颈观点（Noisy Networks and the Bottleneck View）

:numref:`subsec_mdl-compression-debate` 的压缩争论始于
:citet:`Tishby.Zaslavsky.2015` 提议把神经网络的
每一层对着信息瓶颈（information bottleneck）前沿
（:numref:`sec_mdl-information-bottleneck`）作图，该前沿跟踪对给定 $I(X; Z)$
可达到的最大 $I(Y; Z)$。然而如我们在那一小节所见，这个
想法碰上一个数学障碍：在一个喂入连续
输入的确定性网络里，$I(X; Z)$ 形式上是无穷，没有有限的压缩曲线
可跟踪。:citet:`Goldfeld.Berg.Greenewald.ea.2019` 通过向隐藏激活（hidden activation）注入小的高斯噪声，使问题成为
适定的，从而使 $I(X; Z)$ 有限。在这个带噪声的模型下，$I(X; Z)$ 确实可以
在训练期间下降，作者把那次下降追溯到几何
聚类（clustering）：同一类别的隐藏表征彼此靠得更近。
他们论证，这种聚类正是更早在确定性网络上的分箱互信息
估计一直真正捡到的东西。

## 一般信息论资源（General Information Theory Resources）

**书籍**

- [Elements of Information Theory — Cover & Thomas](https://onlinelibrary.wiley.com/doi/book/10.1002/047174882X)：经典的研究生参考书，从第一原理发展熵、KL 散度（这里称为相对熵（relative entropy））、互信息及其链式法则（chain rule），同时覆盖信源编码（source coding）、信道容量与率–失真理论；配合 :numref:`sec_mdl-information_theory`、:numref:`sec_mdl-coding-compression` 与 :numref:`sec_mdl-mutual-information`。
- [Information Theory, Inference, and Learning Algorithms — David MacKay](https://www.inference.org.uk/mackay/itila/)：可在线免费获取；全书把信息论与机器学习（machine learning）织在一起，其中关于符号码（symbol code）与流码（stream code）（包括算术编码）的各章配合 :numref:`sec_mdl-coding-compression`。
- [Information Theory: From Coding to Learning — Polyanskiy & Wu](https://www.cambridge.org/9781108832908)：一部面向统计学与机器学习的现代研究生教材，其对 f-散度、变分表示（variational representation）与数据处理（data processing）的处理配合 :numref:`sec_mdl-divergences-distances` 与 :numref:`sec_mdl-mutual-information`；该书从中生长出来的 [MIT 6.441 lecture notes](https://ocw.mit.edu/courses/6-441-information-theory-spring-2016/pages/lecture-notes/) 可免费获取。
- [Computational Optimal Transport — Peyré & Cuturi](https://optimaltransport.github.io/book/)：覆盖数据科学里的 Wasserstein 距离、熵正则化与 Sinkhorn 迭代，支撑 :numref:`sec_mdl-test-functions-transport` 的传输那一半；全文也在 [arXiv](https://arxiv.org/abs/1803.00567) 上。
- [The Minimum Description Length Principle — Peter Grünwald](https://mitpress.mit.edu/9780262072816/the-minimum-description-length-principle/)：通过两部码与通用码把统计学习发展为数据压缩，扩展 :numref:`subsec_mdl-mdl` 的最小描述长度（minimum description length）；核心想法也呈现在一份 [freely available tutorial](https://arxiv.org/abs/math/0406077) 里。

**课程、教程与软件**

- [Stanford EE376A Information Theory — Tsachy Weissman](https://web.stanford.edu/class/ee376a/)：一门易读的课程，配有公开的、由学生记录的 [lecture notes](https://web.stanford.edu/class/ee376a/files/scribes/lecture_notes.pdf)，覆盖熵、前缀码（prefix code）与典型集（typical set），配合 :numref:`sec_mdl-information_theory` 与 :numref:`sec_mdl-coding-compression`。
- [Visual Information Theory — Christopher Olah](https://colah.github.io/posts/2015-09-Visual-Information/)：一份直观的可视化引言，从码字（codeword）长度建到熵、交叉熵与互信息；配合 :numref:`sec_mdl-information_theory`、:numref:`sec_mdl-coding-compression` 与 :numref:`sec_mdl-mutual-information`。
- [From GAN to WGAN — Lilian Weng](https://lilianweng.github.io/posts/2017-08-20-gan/)：一份清晰的导读，比较生成模型（generative model）的 KL、Jensen–Shannon 与 Wasserstein 损失，平行于 :numref:`sec_mdl-divergences-distances` 与 :numref:`sec_mdl-test-functions-transport`。
- [POT: Python Optimal Transport — Flamary et al.](https://pythonot.github.io/)：一个开源 Python 库，为精确最优传输与熵正则化的 Sinkhorn 迭代都提供求解器，便于在你自己的数据集上计算 :numref:`sec_mdl-optimal-transport` 的那些距离。
- [Generative Modeling by Estimating Gradients of the Data Distribution — Yang Song](https://yang-song.net/blog/2021/score/)：一份易读的教程，解释得分函数（score function）为何避开归一化常数，以及得分匹配（score matching）如何把它们拟合到数据（覆盖 :numref:`sec_mdl-scores`），然后进入采样与扩散模型（diffusion model）。

**基础论文**

- [Language Modeling Is Compression — Delétang et al.](https://arxiv.org/abs/2309.10668)：把一个算术编码器与语言模型的下一词元概率配对，正是 :numref:`subsec_mdl-lm-compressor` 演示的那个想法。
- [f-GAN: Training Generative Neural Samplers using Variational Divergence Minimization — Nowozin et al.](https://arxiv.org/abs/1606.00709)：表明任何 f-散度都通过其 Fenchel 共轭（Fenchel conjugate）下界给出一个对抗训练目标，如 :numref:`sec_mdl-f-gan-dual` 所推导。
- [A Kernel Two-Sample Test — Gretton et al.](https://jmlr.org/papers/v13/gretton12a.html)：引入最大均值差异（maximum mean discrepancy）、它的无偏两样本估计器，以及由此得到的 :numref:`sec_mdl-ipm-mmd` 的假设检验（hypothesis test）。
- [Wasserstein GAN — Arjovsky et al.](https://arxiv.org/abs/1701.07875)：用 Wasserstein-1 距离替换 Jensen–Shannon 散度，使即便支撑不重叠时梯度仍然有信息；配合 :numref:`sec_mdl-optimal-transport`。
- [Estimation of Non-Normalized Statistical Models by Score Matching — Aapo Hyvärinen](https://jmlr.org/papers/v6/hyvarinen05a.html)：通过把对数密度的梯度匹配到数据的梯度，并经由分部积分（integration by parts）消去未知的数据得分，来拟合未归一化（unnormalized）模型，这是 :numref:`sec_mdl-scores` 的两个关键步骤。
- [A Kernelized Stein Discrepancy for Goodness-of-fit Tests — Liu, Lee & Jordan](https://proceedings.mlr.press/v48/liub16.html)：用成对的核求值，检验一份样本是否来自一个只通过其得分已知的模型，如 :numref:`sec_mdl-ksd` 所呈现。
- [The Information Bottleneck Method — Tishby, Pereira & Bialek](https://arxiv.org/abs/physics/0004057)：形式化在保留关于 $Y$ 的信息的同时压缩 $X$ 的问题，即 :numref:`sec_mdl-information-bottleneck` 所研究的框架。
- [Estimating Mutual Information — Kraskov, Stögbauer & Grassberger](https://arxiv.org/abs/cond-mat/0305641)：从近邻距离估计连续变量的互信息，即 :numref:`subsec_mdl-ksg` 的估计器，scikit-learn 的 [`mutual_info_regression`](https://scikit-learn.org/stable/modules/generated/sklearn.feature_selection.mutual_info_regression.html) 就建立在它上面。
- [On Variational Bounds of Mutual Information — Poole et al.](https://arxiv.org/abs/1905.06922)：在一个框架里统一 Barber–Agakov、Donsker–Varadhan、NWJ 与 InfoNCE 界，并分析它们的偏差–方差权衡，配合 :numref:`sec_mdl-mi-variational-bounds`。
- [Representation Learning with Contrastive Predictive Coding — van den Oord et al.](https://arxiv.org/abs/1807.03748)：引入 InfoNCE 损失作为自监督表征学习（self-supervised representation learning）里互信息的一个下界，如 :numref:`sec_mdl-infonce` 所发展。

[讨论](https://d2l.discourse.group/t/36867)
