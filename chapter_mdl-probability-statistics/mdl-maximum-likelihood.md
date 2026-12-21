# 最大似然（Maximum Likelihood）
:label:`sec_mdl-maximum_likelihood`

假设我们把一枚硬币抛了十三次，看见九次正面、四次反面。
谁都会把正面的概率（probability）估成 $9/13\approx 0.69$。可是两个
自然的问题立刻跟着来：为什么偏偏是这个数，我们又该在多大程度上
相信它？这枚硬币会不会仍然是公平的？

有一条原则同时回答这两个问题：选择使观测数据最可能出现的那些参数。这就是*最大似然*（maximum likelihood）原则，本书里几乎每一个训练损失（training loss）都以它为基础。对这枚
硬币，它给出 $9/13$。对一个神经网络（neural network），它把关于目标里
噪声的一项假设，变成我们要最小化的损失：平方误差（squared error）与
交叉熵（cross-entropy）——前面各章采用它们，是因为它们好用——都
以这种方式产生。更值得注意的是，同一个损失还告诉我们，数据把参数
钉得有多紧。损失在极小值附近弯得越尖，误差条（error bar）就越小；对我们这枚硬币，这份曲率（curvature）会告诉我们，十三次抛掷够不够排除一枚公平硬币。

早先，:numref:`sec_mdl-statistics` 度量了以
闭式（closed form）给出的估计量（estimator）的误差，例如样本均值（sample mean）或样本比例（sample proportion）。这里的
估计量由一个优化（optimization）问题定义，它的误差条直接从损失本身读出。我们先说明，前面各章的标准损失如何从最大似然推出。然后转向
本节的核心：最大似然估计有多准？它的主要结果——
随着样本增大，估计误差变成高斯（Gaussian）的，方差（variance）
由损失的曲率决定——是应当记住的那一条。最后，看见
连续三次正面，说明数据稀少时会出什么问题，以及看见数据之前就持有的
一份先验（prior）信念如何变成正则化项（regularizer）。每一次观测里有一部分被藏起来的模型，见
:numref:`sec_mdl-latent-em-elbo`。

```{.python .input #maximum-likelihood-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #maximum-likelihood-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #maximum-likelihood-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #maximum-likelihood-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 最大似然原理（The Maximum Likelihood Principle）

一个概率模型（probabilistic model）给它可能生成的每一个数据集（dataset）都赋一个概率。数据到手之后，我们把这个视角倒过来：把
观测数据固定住，问在参数的每一种候选设定下，它们有多可能。

设 $\boldsymbol{\theta}$ 表示一个模型的参数，$X$ 表示
观测数据集。**似然**（likelihood）是把观测数据的概率
（对连续数据，则是它的密度（density））看成参数的函数，
即 $P(X\mid\boldsymbol{\theta})$。**最大似然估计**（maximum likelihood estimate, MLE）是
使这个函数取最大的那组参数，

$$
\hat{\boldsymbol{\theta}}
 = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}}
   P(X \mid \boldsymbol{\theta}).
$$
:eqlabel:`eq_mdl-mle`

在所有候选参数里，MLE 是使我们
实际观测到的东西最可能出现的那一组。注意，这条规则把
$\boldsymbol{\theta}$ 当成未知常数，而不是随机变量（random variable）：它
给数据集赋概率，从不给参数值赋概率。等到我们在 :numref:`subsec_mdl-map` 引入先验时，这个
区分会变得要紧。

### 硬币（The Coin）

一枚有偏（biased）硬币，是我们能把这条原则从头走到尾的最简单模型。它唯一的参数是正面的概率 $\theta$。在
:numref:`sec_mdl-distributions` 里我们把这个数叫作 $p$；现在它是一个
待估计的未知量，我们改写成 $\theta$。因为各次抛掷独立，
它们的概率相乘，所以一条具体序列若有 $n_H$ 次正面和
$n_T$ 次反面，其概率为

$$
P(X \mid \theta) = \theta^{n_H}(1-\theta)^{n_T}.
$$
:eqlabel:`eq_mdl-coin-like`

把这个式子看成 $\theta$ 的函数，它就是似然。对我们那条
十三次抛掷的序列 HHHTHTTHHHHHT，$n_H=9$ 次正面、$n_T=4$ 次反面，它
就是 $\theta^9(1-\theta)^4$。一枚公平硬币给这条序列赋的概率是
$2^{-13}\approx 1.2\times10^{-4}$，而 $\theta=9/13$ 的硬币给它
$3.3\times10^{-4}$，大约是前者的 $2.7$ 倍。

要定位最大值，我们先取对数。因为对数
严格递增，它不改变最大值的位置，同时
把乘积变成一个求导毫不费力的和。令
导数（derivative）为零，得到

$$
\frac{d}{d\theta}\Big[9\log\theta + 4\log(1-\theta)\Big]
  = \frac{9}{\theta} - \frac{4}{1-\theta} = 0
  \quad\Longrightarrow\quad 9(1-\theta) = 4\theta
  \quad\Longrightarrow\quad \hat\theta = \frac{9}{13}.
$$

端点 $\theta=0$ 与 $\theta=1$ 给任何同时含有正面和反面的
序列都赋概率零，因此最大值必须落在
内部 $(0,1)$，而这个驻点（stationary point）确实是全局极大值点。
对一般的似然
:eqref:`eq_mdl-coin-like` 重复同一计算，得到

$$
\frac{n_H}{\theta} - \frac{n_T}{1-\theta} = 0
\quad\Longrightarrow\quad
\hat\theta = \frac{n_H}{n_H+n_T}.
$$

一枚硬币偏倚（bias）的 MLE，就是观测到的正面频率，正如
直觉所要求的。不过请仔细看那个导数：把每次抛掷编码成
$x\in\{0,1\}$（正面取 $x=1$，反面取 $x=0$），导数就是
每次抛掷一项的和，$x/\theta-(1-x)/(1-\theta)$。每一项都是
单次观测的对数概率的梯度（gradient），等到我们度量 $\hat\theta$ 的精度时，它会走到
舞台中央。

现在假设同样的频率来自十倍的抛掷次数，$130$ 次里有 $90$
次正面。点估计（point estimate）不会变，因为它只依赖于
比值。变的是数据把它挑出来有多尖。下面我们画出两条
似然，各自除以自己的最大值，使两条曲线共用
一根纵轴。

```{.python .input #maximum-likelihood-a-concrete-example}
theta = np.linspace(0.001, 0.999, 999)

def likelihood(theta, n_H, n_T):  # divided by its maximum
    lik = theta**n_H * (1 - theta)**n_T
    return lik / lik.max()

d2l.plot(theta, [likelihood(theta, 9, 4), likelihood(theta, 90, 40)], 'theta',
         'likelihood / max', legend=['9 of 13', '90 of 130'])
```

两条曲线都在 $9/13\approx 0.69$ 处达到峰值，但第二条大约窄了
三倍。本节稍后，我们会把这个峰的宽度变成一条
精确的误差条。

### 负对数似然（The Negative Log-Likelihood）
:label:`subsec_mdl-nll`

硬币给了我们一个闭式答案。一个有数百万参数的模型没有
闭式，所以我们必须做数值优化，而在浮点算术里，
原始似然根本用不了。有 $n$ 个独立数据点时，它是
$n$ 个概率的乘积，

$$
P(X\mid\boldsymbol{\theta}) = \prod_{i=1}^n p(x_i\mid\boldsymbol{\theta}),
$$

每一个都落在 $[0,1]$ 里。十亿个接近 $1/2$ 的因子乘起来大约是
$(1/2)^{10^9}$，在我们还能算出梯度之前，它早就在每一种浮点格式里下溢（underflow）成零。

取对数把那个乘积变成一个舒适地留在
范围内的和：

$$
\log\!\big((1/2)^{10^9}\big) = 10^9 \cdot \log(1/2) \approx -6.93\times10^{8}.
$$

因此，最大化似然等价于最大化
*对数似然*（log-likelihood）$\log P(X\mid\boldsymbol{\theta})$。因为优化
程序写成最小化损失，而不是最大化目标，我们
把符号翻过来，定义**负对数似然**（negative log-likelihood, NLL）：

$$
\ell(\boldsymbol{\theta}) = -\log P(X\mid\boldsymbol{\theta})
  = -\sum_{i=1}^n \log p(x_i\mid\boldsymbol{\theta}).
$$
:eqlabel:`eq_mdl-nll`

NLL 是每次观测一项的和，度量模型在每个数据点上的惊奇（surprise）。对硬币，它读作
$\ell(\theta) = -\big(n_H\log\theta + n_T\log(1-\theta)\big)$，没有什么
阻止我们用梯度下降（gradient descent）去最小化它，仿佛闭式并不存在。
下面，我们在将近九百万次抛掷上跑梯度下降，并把
结果与 $n_H/(n_H+n_T)$ 比较。

```{.python .input #maximum-likelihood-numerical-optimization-and-the-negative-log-likelihood}
#@tab mxnet
n_H = 8675309
n_T = 256245
theta = mnp.array(0.5)
theta.attach_grad()
lr = 1e-9
for _ in range(100):
    with autograd.record():
        loss = -(n_H * mnp.log(theta) + n_T * mnp.log(1 - theta))
    loss.backward()
    theta -= lr * theta.grad
theta, n_H / (n_H + n_T)
```

```{.python .input #maximum-likelihood-numerical-optimization-and-the-negative-log-likelihood}
#@tab pytorch
n_H = 8675309
n_T = 256245
theta = torch.tensor(0.5, requires_grad=True)
lr = 1e-9
for _ in range(100):
    loss = -(n_H * torch.log(theta) + n_T * torch.log(1 - theta))
    loss.backward()
    with torch.no_grad():
        theta -= lr * theta.grad
    theta.grad.zero_()
theta, n_H / (n_H + n_T)
```

```{.python .input #maximum-likelihood-numerical-optimization-and-the-negative-log-likelihood}
#@tab tensorflow
n_H = 8675309
n_T = 256245
theta = tf.Variable(0.5)
lr = 1e-9
for _ in range(100):
    with tf.GradientTape() as t:
        loss = -(n_H * tf.math.log(theta) + n_T * tf.math.log(1 - theta))
    theta.assign_sub(lr * t.gradient(loss, theta))
theta, n_H / (n_H + n_T)
```

```{.python .input #maximum-likelihood-numerical-optimization-and-the-negative-log-likelihood}
#@tab jax
n_H = 8675309
n_T = 256245
theta = jnp.float32(0.5)

def nll(theta):
    return -(n_H * jnp.log(theta) + n_T * jnp.log(1 - theta))

grad_nll = jax.grad(nll)
lr = 1e-9
for _ in range(100):
    theta = theta - lr * grad_nll(theta)
theta, n_H / (n_H + n_T)
```

梯度下降落到 $0.9713$，与观测频率在打印出的每一位上都相符。学习率（learning rate）$10^{-9}$ 看起来很小，而对损失求和
逼着我们用它：将近九百万次抛掷上求和的损失，其梯度
带着一个因子 $n$，因此最大稳定步长（step size）按比例缩小
（:numref:`subsec_mdl-quadratic-model`）。这就是为什么本书通篇的小批量（minibatch）损失对样本取平均，而不是求和。

取对数还让梯度有一个干净的可加形式，

$$
\nabla_{\boldsymbol{\theta}}\, \ell(\boldsymbol{\theta})
  = -\sum_{i=1}^n \frac{\nabla_{\boldsymbol{\theta}}\, p(x_i\mid\boldsymbol{\theta})}{p(x_i\mid\boldsymbol{\theta})},
$$

每个样本一项、彼此独立；而若直接对似然用乘积法则（product rule），会产生 $n$ 个各含 $n-1$ 个因子的乘积。结果是，一个随机小批量给出
$\nabla\ell$ 的无偏（unbiased）估计，这正是随机梯度下降（stochastic gradient descent, SGD）得以成立的原因。

## 作为负对数似然的损失（Losses as Negative Log-Likelihoods）

对硬币，我们直接从一个概率模型推出了 NLL。相比之下，在
前面各章里，我们直接写下平方
误差和交叉熵这类训练损失，并用它们，因为它们好用。这些标准损失里的大多数，原来都是伪装起来的负对数似然，
这意味着选择一个损失函数（loss function），就是选择一个关于数据的概率
模型。

### 交叉熵与熵下限（Cross-Entropy and the Entropy Floor）
:label:`subsec_mdl-nll-crossentropy`

分类器（classifier）的训练损失是平均 NLL，它的训练曲线常常
在一个正值处走平，而不是降到零。要理解
那个值代表什么、它最低能到哪里，让我们把
平均 NLL 改写成对互不相同的结果求和，而不是对单个
样本求和。设 $\hat p_{\textrm{data}}$ 是样本的*经验分布*（empirical distribution）：一个在 $n$ 次观测里出现 $n_x$ 次的结果 $x$
得到概率 $\hat p_{\textrm{data}}(x) = n_x/n$，即它的观测
频率。对我们那条硬币序列，$\hat p_{\textrm{data}}(\textrm{H}) = 9/13$，
$\hat p_{\textrm{data}}(\textrm{T}) = 4/13$。

现在我们把对数据点的求和，重组成对*互不相同的结果*求和，
把所有 $x_i = x$ 的观测并在一起。在硬币上，九次正面并成
九份 $\log p_{\boldsymbol{\theta}}(\textrm{H})$，因此正面
以权重 $9/13$ 进入平均，反面以权重 $4/13$ 进入。一般地，

$$
\begin{aligned}
\frac{1}{n}\,\ell(\boldsymbol{\theta})
  &= -\frac{1}{n}\sum_{i=1}^n \log p_{\boldsymbol{\theta}}(x_i)
  = -\sum_{x} \frac{n_x}{n}\,\log p_{\boldsymbol{\theta}}(x) \\
  &= -\sum_{x} \hat p_{\textrm{data}}(x)\,\log p_{\boldsymbol{\theta}}(x)
  = \textrm{CE}\!\left(\hat p_{\textrm{data}},\, p_{\boldsymbol{\theta}}\right).
\end{aligned}
$$

右端是从经验分布到
模型的*交叉熵*，$\textrm{CE}(p,q)=-\sum_x p(x)\log q(x)$。因为乘上
正常数 $1/n$ 并不移动极小化点，离散结果上的最大似然
就等价于最小化交叉熵。一行
重组，就解释了为什么分类损失带着这个名字。

这个交叉熵最低能到哪里？它干净地拆成一块由
数据固定的部分，和一块由模型控制的部分。回想
:numref:`subsec_mdl-max-entropy-derivation`：有限集上分布
$p$ 的熵（entropy）是 $H(p) = -\sum_x p(x)\log p(x)$，即它的平均惊奇。
Kullback–Leibler（KL）散度（Kullback–Leibler divergence）
$D_{\textrm{KL}}(p\,\|\,q) = \sum_x p(x)\log\frac{p(x)}{q(x)}$ 度量
在 $p$ 成立时改用 $q$ 所多出来的平均惊奇
（:numref:`sec_mdl-information_theory` 把两者都充分展开）。通篇我们
用自然对数，因此这三个量都以*奈特*（nat）计量。加上
再减去 $\sum_x p(x)\log p(x)$，得到

$$
\textrm{CE}(p, q) = -\sum_x p(x)\log q(x)
  = -\sum_x p(x)\log p(x) + \sum_x p(x)\log\frac{p(x)}{q(x)}
  = H(p) + D_{\textrm{KL}}(p\,\|\,q).
$$

注意，熵只依赖于 $p$；只有 KL 散度依赖于
模型 $q$。由 Gibbs 不等式（Gibbs' inequality）（:numref:`subsec_mdl-max-entropy-derivation`），
KL 散度永不取负，并且只在 $q=p$ 时消失。

令 $p=\hat p_{\textrm{data}}$、$q=p_{\boldsymbol{\theta}}$，我们看到
训练损失永远不能降到观测
频率的熵之下，并且只有当模型族能精确再现
那些频率时，它才碰到这条下限。训练所能降低的，只是从
经验频率到模型的 KL 散度。对我们这枚硬币，下限是
$H(9/13) = -\tfrac{9}{13}\log\tfrac{9}{13}-\tfrac{4}{13}\log\tfrac{4}{13} =
0.617$ 奈特。公平硬币模型的交叉熵是 $\log 2 = 0.693$ 奈特，
留下 $0.076$ 奈特的 KL 缺口；$\theta=0.9$ 的模型留下
$0.164$ 奈特的缺口。:numref:`fig_mdl-mle-kl` 画出整条曲线。

![硬币数据（$9$ 次正面、$4$ 次反面）的每次抛掷交叉熵，作为模型偏倚 $\theta$ 的函数。损失永不落到观测频率的熵 $0.617$ 奈特（虚线）之下，在 MLE $9/13$ 处碰到这条下限，并在任何其他 $\theta$ 处以从数据频率到模型的 KL 散度（橙色）超出它：$\theta=1/2$ 时为 $0.076$ 奈特，$\theta=0.9$ 时为 $0.164$ 奈特。](../img/mdl-prob-mle-kl.svg)
:label:`fig_mdl-mle-kl`

同一恒等式也适用于分类器。分类器建模
$p_{\boldsymbol{\theta}}(y\mid\mathbf x)$，它的平均 NLL 在训练集（training set）上对
$-\log p_{\boldsymbol{\theta}}(y_i\mid\mathbf x_i)$ 取平均。
按输入把样本分组，就在每个互不相同的输入处恢复交叉熵分解，该输入处的经验标签频率
扮演 $\hat p_{\textrm{data}}$ 的角色（练习
:exref:`ex_mdl-maximum-likelihood-cross-entropy-floor`）。对独热（one-hot）标签
和 softmax 输出，这个平均 NLL 恰好就是
:numref:`sec_softmax` 的 softmax 交叉熵
损失。在典型数据集里，每个训练输入
只出现一次，因此每个输入处的经验标签分布是
独热的，训练损失的下限是零，无论标签有多噪。
实践者遇到的那条不可约下限出现在留出（held-out）
数据上，那里的期望损失不能降到给定输入时标签的条件熵（conditional entropy）之下（:numref:`subsec_mdl-irreducible-loss`）。

语言模型（language model）就是同一个分类器，只是标签集合非常大：
输入是到目前为止的文本，标签是下一个词元（token），训练最小化
每词元的平均 NLL。它通常通过自己的指数，即
*困惑度*（perplexity）（:numref:`subsec_perplexity`）来报告，困惑度是会造成同样平均惊奇的、等可能词元的个数。这里留出
下限远不是零。大多数句子可以以许多合理的方式继续，
因此下一词元的条件熵很大，无论模型
多大，都不能把留出损失压到它之下。

### 密度（Densities）
:label:`subsec_mdl-mle-densities`

对连续数据，定义似然还要多走一步。观测到任何一个精确实数的
概率是零，因此按字面理解，似然对每一个 $\boldsymbol{\theta}$ 都会是 $0$，
也就无法把一种参数设定与另一种区分开。于是我们改而要求
每次观测只在一个小容差 $\epsilon$ 之内匹配，然后
注意到 $\epsilon$ 会从优化里掉出去。

对密度为
$p(x\mid\boldsymbol{\theta})$ 的独立同分布（independent and identically distributed, i.i.d.）观测 $x_1,\ldots,x_n$，每一个 $X_i$ 都落在
$x_i$ 周围宽度为 $\epsilon$ 的区间里的概率，对 $\epsilon$ 的一阶是

$$
P\big(X_i \in [x_i, x_i+\epsilon]\ \forall i \mid \boldsymbol{\theta}\big)
  \approx \epsilon^n \prod_{i=1}^n p(x_i\mid\boldsymbol{\theta}).
$$

取负对数得到

$$
-\log P\big(X_i \in [x_i, x_i+\epsilon]\ \forall i\mid\boldsymbol{\theta}\big)
  \approx -n\log\epsilon - \sum_{i} \log p(x_i\mid\boldsymbol{\theta}).
$$

容差 $\epsilon$ 只通过可加常数
$-n\log\epsilon$ 进入，而这个常数不依赖于 $\boldsymbol{\theta}$。要求
四位精度还是四百位，只是移动那个常数，并不移动
极小化点，因此我们把它丢掉，最小化
$-\sum_i \log p(x_i\mid\boldsymbol{\theta})$，与离散情形一样。
请记住，密度值本身不是概率：只有
乘积 $\epsilon\, p(x_i\mid\boldsymbol{\theta})$ 近似一个概率，
所以 $p$ 带着 $x$ 的逆单位，并且可以超过 $1$。

交叉熵恒等式的总体（population）形式直接搬到
连续数据上。样本上的平均负对数密度仍然是我们的
目标，它在真实数据生成密度
$p_\star$ 下的期望（expectation）是

$$
\begin{aligned}
\mathbb{E}_{x\sim p_\star}\big[-\log p(x\mid\boldsymbol{\theta})\big]
  &= h(p_\star) + D_{\textrm{KL}}(p_\star\,\|\,p_{\boldsymbol{\theta}}), \\
h(p_\star) &= -\int p_\star(x)\log p_\star(x)\,dx,
\end{aligned}
$$

用的是同一套加减论证，只是把求和换成积分（integral）。因为
*微分熵*（differential entropy）$h(p_\star)$ 不依赖于
$\boldsymbol{\theta}$，总体水平上的最大似然仍然
最小化一个 KL 散度。离散情形的有限样本恒等式
没有连续对应物，因为 $n$ 个互不相同的
实数的经验分布不是一份密度。

### 高斯噪声与平方误差（Gaussian Noise and Squared Error）
:label:`subsec_mdl-gaussian-mse`

只要我们为目标里的噪声指定一个模型，标准的回归（regression）损失就从同一条原则里出来。
:numref:`subsec_normal_distribution_and_squared_loss` 为线性回归推出了这条联系，而那次推导里没有任何一步依赖模型
是线性的。假设每个目标等于模型的预测加上*固定*方差的高斯
噪声，$y_i \sim \mathcal{N}(\hat y_i, \sigma^2)$，其中
$\hat y_i = f_{\boldsymbol{\theta}}(\mathbf{x}_i)$。把高斯密度
$(2\pi\sigma^2)^{-1/2}\exp\!\big(-(y-\hat y)^2/(2\sigma^2)\big)$ 的负对数
在 $n$ 个独立样本上求和，得到

$$
-\log \prod_{i=1}^n \mathcal{N}(y_i;\,\hat y_i,\,\sigma^2)
  = \frac{1}{2\sigma^2}\sum_{i=1}^n (y_i-\hat y_i)^2 + \frac{n}{2}\log(2\pi\sigma^2).
$$
:eqlabel:`eq_mdl-gaussian-nll`

因为方差 $\sigma^2$ 固定，第二项对
$\boldsymbol{\theta}$ 是常数，而领头因子 $1/(2\sigma^2)$ 是一个正常数。因此最小化这个 NLL 等价于最小化
$\sum_i (y_i-\hat y_i)^2$：平方误差回归就是在高斯残差（residual）假设下的最大似然。同一套配方把许多
熟悉的损失——包括下面列出的四个——连到条件
分布 $p(y\mid\mathbf x)$ 的 NLL。每一行都是对分布取负
对数，并丢掉不依赖于
$\boldsymbol{\theta}$ 的常数而得到的。

| 噪声模型 $p(y\mid\mathbf x)$ | 负对数似然 $-\log p(y\mid\mathbf x)$ | 深度学习损失 |
|----|----|----|
| 高斯，固定方差 $\sigma^2$ | $\tfrac{1}{2\sigma^2}(y-\hat y)^2 + \textrm{const}$ | 均方误差（mean squared error, MSE） |
| 伯努利（Bernoulli） | $-\,y\log\hat p - (1-y)\log(1-\hat p)$ | 二元交叉熵（binary cross-entropy, BCE） |
| 类别分布（Categorical，独热 $y$） | $-\sum_k y_k \log \hat p_k$ | softmax 交叉熵 |
| 拉普拉斯（Laplace），固定尺度 $s$ | $\tfrac{1}{s}\lvert y-\hat y\rvert + \textrm{const}$ | 平均绝对误差（mean absolute error, MAE） |

对所有这些损失，选择一个损失函数就是选择一个噪声模型。
不过，并不是每一个有用的损失都这样产生：支持向量机（support vector machine）的铰链损失（hinge loss）没有一个不依赖于模型输出的归一化常数，
因此它不是任何条件分布的 NLL，即便只差一个可加
常数也不行（练习 :exref:`ex_mdl-maximum-likelihood-losses-not-likelihoods`）。

一旦数据里进入一个离群点（outlier），噪声模型的选择就立刻要紧。
假设我们用一个常数 $c$ 去拟合五个传感器读数
$\{1,2,3,4,100\}$，其中最后一个读数来自一只坏掉的传感器。在
高斯噪声下，我们最小化 $\tfrac12\sum_i(y_i-c)^2$，它的导数
$-\sum_i(y_i-c)$ 在样本均值 $c=22$ 处为零。在拉普拉斯噪声下，我们
最小化 $\sum_i\lvert y_i-c\rvert$，这是一串 V 形曲线，它们在
$c$ 处的斜率（slope）等于低于 $c$ 的读数个数减去高于 $c$ 的个数。那个斜率
在中位数（median）左侧为负、右侧为正，因此
极小值落在中位数 $c=3$。若第五个读数是 $5$，两种噪声
模型都会给出 $3$。如 :numref:`fig_mdl-mle-gauss-laplace`
所示，那个坏读数把高斯拟合一路拖到 $22$，
而拉普拉斯拟合纹丝不动。

![用单个常数 $c$ 拟合读数 $1, 2, 3, 4, 100$。(a) 每个样本的负对数似然作为残差的函数：高斯噪声下是二次的，拉普拉斯噪声下是 V 形的。(b) 求和后的平方损失形成一条抛物线，其极小值即均值（mean） $22$，被远远拉向离群点。(c) 求和后的绝对损失在每个读数处有一个折点（kink）（黑色刻度），并在中位数 $3$ 处达到极小值；无论离得多远，每个点都以一个单位的斜率拉着 $c$。](../img/mdl-prob-mle-gauss-laplace.svg)
:label:`fig_mdl-mle-gauss-laplace`

## 最大似然估计的精度（Accuracy of the Maximum Likelihood Estimate）
:label:`subsec_mdl-mle-estimator-theory`

现在我们可以回到开篇的问题：我们对 $9/13$ 该有多确定？
对样本比例，:numref:`sec_mdl-statistics` 给出了标准误（standard error）
$\sqrt{\hat\theta(1-\hat\theta)/n}$，它估计的是
$\hat\theta$ 在重复样本上的标准差（standard deviation）。然而在一般模型里，MLE
不是一个简单的样本平均，因此我们需要一种一般的办法，直接从损失上读出误差条。两样材料就能做成这件事：我们在硬币上见过的逐样本梯度，以及 NLL 的曲率。

### 得分与费舍尔信息（The Score and Fisher Information）

单次观测的**得分函数**（score function）是它的对数概率
对参数的梯度，

$$
s(x;\boldsymbol{\theta}) = \nabla_{\boldsymbol{\theta}} \log p(x\mid\boldsymbol{\theta}).
$$

这把硬币的逐次抛掷梯度推广到任何概率模型，而
方程 $\sum_i s(x_i;\hat{\boldsymbol{\theta}}) = \mathbf 0$ 就是
定位 MLE 的一阶最优性条件（first-order optimality condition）。

得分有一条值得注意的性质：在真参数处，它的
期望值为零。要看出为什么，在积分号下对归一化条件
$\int p(x\mid\boldsymbol{\theta})\,dx = 1$ 求导：

$$
\begin{aligned}
\mathbf 0
  &= \nabla_{\boldsymbol{\theta}} \int p(x\mid\boldsymbol{\theta})\,dx
  = \int \nabla_{\boldsymbol{\theta}}\, p(x\mid\boldsymbol{\theta})\,dx \\
  &= \int s(x;\boldsymbol{\theta})\, p(x\mid\boldsymbol{\theta})\,dx
  = \mathbb{E}_{\boldsymbol{\theta}}\!\big[\,s(x;\boldsymbol{\theta})\,\big],
\end{aligned}
$$

其中第三个等号用了对数导数恒等式（log-derivative identity）
$\nabla_{\boldsymbol{\theta}}\, p = p\,\nabla_{\boldsymbol{\theta}} \log p = p\,s$。
用文字来说，对从模型里抽出的数据取平均，对数似然的梯度在生成这些数据的参数处消失。因为
得分的均值为零，它的协方差矩阵（covariance matrix）就等于它的二阶矩（second moment）。那份
协方差（covariance）就是**费舍尔信息**（Fisher information）:cite:`Fisher.1925`，

$$
\begin{aligned}
I(\boldsymbol{\theta}) &= \textrm{Var}_{\boldsymbol{\theta}}\!\big[\,s(x;\boldsymbol{\theta})\,\big]
  = \mathbb{E}_{\boldsymbol{\theta}}\!\big[\,s(x;\boldsymbol{\theta})\,s(x;\boldsymbol{\theta})^\top\,\big] \\
  &= -\,\mathbb{E}_{\boldsymbol{\theta}}\!\big[\nabla^2_{\boldsymbol{\theta}} \log p(x\mid\boldsymbol{\theta})\big].
\end{aligned}
$$
:eqlabel:`eq_mdl-fisher`

中间那个等号反映均值为零的性质。最后一个等号是
*信息恒等式*（information identity）：得分的方差等于 NLL 的期望
曲率（expected curvature）。它由再对
$\mathbb{E}_{\boldsymbol{\theta}}[s]=\mathbf 0$ 求一次导得出，仍然把
导数移进积分里面。乘积法则把导数拆成
两项，

$$
\begin{aligned}
\mathbf 0
  &= \nabla_{\boldsymbol{\theta}} \int s(x;\boldsymbol{\theta})\,p(x\mid\boldsymbol{\theta})\,dx \\
  &= \int \nabla^2_{\boldsymbol{\theta}} \log p(x\mid\boldsymbol{\theta})\; p(x\mid\boldsymbol{\theta})\,dx
  + \int s(x;\boldsymbol{\theta})\,\big(\nabla_{\boldsymbol{\theta}}\, p(x\mid\boldsymbol{\theta})\big)^\top dx.
\end{aligned}
$$

在第二个积分里代入 $\nabla_{\boldsymbol{\theta}}\, p = p\,s$，
把它变成 $\mathbb{E}_{\boldsymbol{\theta}}[\,s\,s^\top]$，留下

$$
\mathbb{E}_{\boldsymbol{\theta}}\!\big[\nabla^2_{\boldsymbol{\theta}} \log p(x\mid\boldsymbol{\theta})\big]
  + \mathbb{E}_{\boldsymbol{\theta}}\!\big[\,s\,s^\top\,\big] = \mathbf 0,
$$

整理后直接得到 :eqref:`eq_mdl-fisher` 的最后一个等号。
直观上，一条弯得很尖的 NLL 把参数钉得很紧，而一条
平坦的 NLL 让它松松地定不下来。费舍尔信息度量
单次观测的 NLL 的曲率，再对从模型里抽出的数据取平均。

两处推导都没有作说明就把导数移进了积分。后面的
结果依赖一份简短的*正则性条件*（regularity conditions）清单，我们
在这里一次收齐：

- 密度对 $\boldsymbol{\theta}$ 二次连续可微；
- 它的支撑（support），即满足 $p(x\mid\boldsymbol{\theta})>0$ 的 $x$ 的集合，不
  依赖于 $\boldsymbol{\theta}$；
- 求导与积分可以交换（这是
  :numref:`sec_mdl-expectation-gradients` 的工具），它为上面每处推导里的第二个
  等号提供理由，也是支撑一旦移动就会
  打断的那一步；
- 真参数落在参数空间的内部；
- 费舍尔信息有限且非奇异（nonsingular）。

练习 :exref:`ex_mdl-maximum-likelihood-relu-symmetries` 与
:exref:`ex_mdl-maximum-likelihood-moving-support` 具体展示，当费舍尔信息奇异，或支撑随
参数移动时，会坏掉什么。

让我们在三个越来越丰富的模型上计算 $I(\theta)$。首先，对
硬币，单次抛掷 $x\in\{0,1\}$ 的对数似然是
$\log p(x\mid\theta) = x\log\theta + (1-x)\log(1-\theta)$，因此它的得分与
二阶导数是

$$
s(x;\theta) = \frac{x}{\theta} - \frac{1-x}{1-\theta},
\qquad
\frac{d}{d\theta}\, s(x;\theta) = -\frac{x}{\theta^2} - \frac{1-x}{(1-\theta)^2}.
$$

取 $-\mathbb{E}[\,\cdot\,]$ 并用 $\mathbb{E}[x]=\theta$，得到每次抛掷的
费舍尔信息，以及它的逆再除以 $n$，

$$
I(\theta) = \frac{1}{\theta} + \frac{1}{1-\theta} = \frac{1}{\theta(1-\theta)},
\qquad
\frac{I(\theta)^{-1}}{n} = \frac{\theta(1-\theta)}{n}.
$$
:eqlabel:`eq_mdl-coin-fisher`

注意，每次抛掷的信息在 $\theta = 1/2$ 处最小：一枚公平
硬币最难钉住，因为每次抛掷携带的关于偏倚的
信息最少。

接下来，一个两参数模型说明矩阵形式。对均值为 $\mu$、标准差为 $\sigma$ 的高斯，一次观测的 NLL
在差一个常数的意义下是
$\log\sigma + (x-\mu)^2/(2\sigma^2)$。它对 $\mu$ 的二阶导数
是 $1/\sigma^2$，而对
$\sigma$ 的二阶导数是 $-1/\sigma^2+3(x-\mu)^2/\sigma^4$，其
期望为 $2/\sigma^2$。混合导数 $2(x-\mu)/\sigma^3$ 的
期望为零，因此非对角元消失，
$I(\mu,\sigma)=\operatorname{diag}(1/\sigma^2,\,2/\sigma^2)$。NLL 在 $\sigma$ 方向上比在 $\mu$ 方向上弯得
尖一倍，这意味着数据把尺度
钉得比均值更紧。:numref:`fig_mdl-prob-mle-fisher` 画出 $30$ 次抽取下的这个碗。

![从 $\mathcal{N}(1, 1.5^2)$ 抽取 $n=30$ 次时，高斯参数 $(\mu,\sigma)$ 的负对数似然，MLE 由圆点标出。虚线椭圆表示 $I(\hat\mu,\hat\sigma)^{-1}/n$：它紧贴最内层等高线，那里 NLL 比其极小值高出一半，并且沿 $\mu$ 比沿 $\sigma$ 更宽。](../img/mdl-prob-mle-fisher.svg)
:label:`fig_mdl-prob-mle-fisher`

对硬币和高斯，MLE 都是样本平均，因此我们本可以
不用费舍尔信息就算出它的散布。一个 MLE
不是平均的模型，才显示出这套理论多加了什么。*柯西位置
模型*（Cauchy location
model）的密度是

$$
p(x\mid\theta) = \frac{1}{\pi\big(1+(x-\theta)^2\big)},
$$

一条以 $\theta$ 为中心的对称钟形，尾部重到如
:numref:`sec_mdl-random_variables` 所示，它的均值并不存在。写下
$u = x-\theta$，得分是 $s = 2u/(1+u^2)$，它的导数是
$\partial_\theta s = -2(1-u^2)/(1+u^2)^2$。我们可以用三角换元一眼看出费舍尔信息：令 $u=\tan\varphi$。因为
$d\varphi = du/(1+u^2)$，标准柯西变量的角 $\varphi$ 在 $(-\pi/2,\pi/2)$ 上
均匀（uniform），并且

$$
s = \frac{2\tan\varphi}{1+\tan^2\varphi} = \sin 2\varphi,
\qquad\textrm{so}\qquad
I = \mathbb{E}\big[\sin^2 2\varphi\big] = \frac12 .
$$

因此每一次柯西观测携带半个单位的关于其中心的信息，与 $\sigma^2=2$ 的一次高斯观测相同。还请注意，
得分的绝对值从不超过 $1$，并且对远处的
点衰减到零，这就是极端离群点几乎推不动 MLE 的原因。

即便没有闭式技巧，自动微分（automatic differentiation）也能直接算出
$I$ 的两种形式。下面的单元在
$\theta^\star=0$ 处抽取 $10{,}000$ 个柯西观测，并打印平均得分、得分的方差，以及
负的平均曲率。用均匀角表示，这三个估计的蒙特卡洛（Monte
Carlo）标准误大约是 $0.007$、$0.004$ 和
$0.008$。

```{.python .input #maximum-likelihood-fisher-information}
#@tab mxnet
def score(theta, x):  # per-example score of the Cauchy location model
    theta = theta.copy()
    theta.attach_grad()
    with autograd.record():
        log_p = -mnp.log1p((x - theta)**2) - np.log(np.pi)
    log_p.backward()
    return theta.grad

x = mnp.array(np.random.default_rng().standard_cauchy(10_000))  # theta* = 0
theta, eps = mnp.zeros_like(x), 1e-3
s = score(theta, x)
h = (score(theta + eps, x) - score(theta - eps, x)) / (2 * eps)  # curvature
print(f'mean score {s.mean():.3f}, variance of score {s.var():.3f}, '
      f'-mean curvature {-h.mean():.3f}')
```

```{.python .input #maximum-likelihood-fisher-information}
#@tab pytorch
def log_p(theta, x):  # log density of the Cauchy location model
    return -torch.log1p((x - theta)**2) - np.log(np.pi)

x = torch.tensor(np.random.default_rng().standard_cauchy(10_000),
                 dtype=torch.float32)  # theta* = 0
score = torch.func.vmap(torch.func.grad(log_p), in_dims=(None, 0))
curv = torch.func.vmap(torch.func.grad(torch.func.grad(log_p)),
                       in_dims=(None, 0))
s, h = score(torch.tensor(0.0), x), curv(torch.tensor(0.0), x)
print(f'mean score {s.mean():.3f}, variance of score {s.var():.3f}, '
      f'-mean curvature {-h.mean():.3f}')
```

```{.python .input #maximum-likelihood-fisher-information}
#@tab tensorflow
x = tf.constant(np.random.default_rng().standard_cauchy(10_000),
                tf.float32)  # theta* = 0
theta = tf.Variable(tf.zeros_like(x))  # one copy of theta per example
with tf.GradientTape() as outer:
    with tf.GradientTape() as inner:
        log_p = -tf.math.log1p((x - theta)**2) - np.log(np.pi)
    s = inner.gradient(log_p, theta)  # per-example score
h = outer.gradient(s, theta)  # per-example curvature
print(f'mean score {tf.reduce_mean(s):.3f}, '
      f'variance of score {tf.math.reduce_variance(s):.3f}, '
      f'-mean curvature {-tf.reduce_mean(h):.3f}')
```

```{.python .input #maximum-likelihood-fisher-information}
#@tab jax
def log_p(theta, x):  # log density of the Cauchy location model
    return -jnp.log1p((x - theta)**2) - jnp.log(jnp.pi)

x = np.random.default_rng().standard_cauchy(10_000)  # theta* = 0
score = jax.vmap(jax.grad(log_p), in_axes=(None, 0))
curv = jax.vmap(jax.grad(jax.grad(log_p)), in_axes=(None, 0))
s, h = score(0.0, x), curv(0.0, x)
print(f'mean score {s.mean():.3f}, variance of score {s.var():.3f}, '
      f'-mean curvature {-h.mean():.3f}')
```

:begin_tab:`mxnet`
MXNet 的自动微分（autograd）不能对这个得分再求一次导，因此该单元
把曲率取成两个自动微分得分的中心差分（central difference），分别在 $\theta\pm10^{-3}$ 处。
:end_tab:

:begin_tab:`pytorch`
`torch.func.grad` 对一次观测的对数密度求导，
`vmap` 把它映射到全部 $10{,}000$ 次观测上；把 `grad` 用两次就得到
曲率。
:end_tab:

:begin_tab:`tensorflow`
每次观测得到自己的一份 $\theta$，因此求和后的
对数密度对该向量的梯度，就是逐样本得分组成的向量；
第二张带再对得分求一次导。
:end_tab:

:begin_tab:`jax`
`jax.grad` 对一次观测的对数密度求导，`vmap` 把它映射到全部 $10{,}000$ 次观测上；把 `grad` 用两次就得到
曲率。
:end_tab:

三个样本估计都落在它们的
理论值 $0$、$0.5$ 和 $0.5$ 的两三个标准误之内。

### 硬币的误差条（The Error Bar of the Coin）
:label:`subsec_mdl-coin-error-bar`

费舍尔信息给了我们本节开头所要的 $9/13$ 的误差条。在下一小节里，我们将证明，对大的
$n$，MLE 的方差近似为 $1/\big(nI(\theta)\big)$。先暂时信任那个
结果，我们可以立刻把它用上。对硬币，
由 :eqref:`eq_mdl-coin-fisher` 有 $1/(nI)=\theta(1-\theta)/n$，再把未知的 $\theta$ 换成
$\hat\theta$，得到估计的标准误

$$
\widehat{\textrm{se}} = \sqrt{\frac{\hat\theta(1-\hat\theta)}{n}}
  = \sqrt{\frac{(9/13)(4/13)}{13}} = 0.128.
$$

于是 $\hat\theta = 0.69 \pm 0.13$。近似的 $95\%$ 置信区间（confidence interval）
$\hat\theta\pm1.96\,\widehat{\textrm{se}}=[0.44,\,0.94]$ 舒适地包含
$1/2$，因此十三次抛掷无法把这枚硬币与一枚公平硬币区分开。要在 $95\%$ 置信度（confidence）下把
$\theta$ 钉到 $\pm0.05$，大约需要
$1.96^2\,\hat\theta(1-\hat\theta)/0.05^2 = 1.96^2\cdot 0.213/0.05^2\approx 330$
次抛掷。

关键在于，完全同一个数直接从损失本身出来。硬币 NLL 在 $\hat\theta$ 处求值的二阶导数是

$$
\ell''(\hat\theta) = \frac{n_H}{\hat\theta^2} + \frac{n_T}{(1-\hat\theta)^2}
  = \frac{9}{(9/13)^2} + \frac{4}{(4/13)^2} = 61.0,
$$

而 $1/\sqrt{61.0} = 0.128$。对硬币，这份相符是精确的：因为
$n_H=n\hat\theta$ 且 $n_T=n(1-\hat\theta)$，观测曲率（observed curvature）等于
$n/\big(\hat\theta(1-\hat\theta)\big) = nI(\hat\theta)$。对任何满足我们正则性条件的模型，同样的关系在
大 $n$ 时近似成立。拟合一个模型之后，我们可以计算 NLL
在其极小值处的曲率（它的海森矩阵（Hessian）），并取平方根的倒数作为误差条。
对一个参数向量，各个误差条是逆海森矩阵对角元的平方根。深度神经网络
违反这些正则性条件，:numref:`subsec_mdl-mle-limits` 说明这套配方在那里还剩下什么。曲率也解释了
本节开头的那张似然图：十倍的数据把曲率乘以十，
并把峰收窄 $\sqrt{10}\approx 3.2$。

### 相合性与渐近正态性（Consistency and Asymptotic Normality）

为什么 MLE 的方差近似为 $1/(nI)$？要回答这个问题，我们
首先需要保证 MLE 至少会走向正确的值，
然后需要描述它如何在那个目标附近起伏。前面各节的三件工具
做成这件事。从 :numref:`sec_mdl-statistics` 我们用
相合性（consistency）（$\hat{\boldsymbol{\theta}}\xrightarrow{P}\boldsymbol{\theta}^\star$）
以及弱大数定律（weak law of large numbers）。从
:numref:`sec_mdl-distributions` 我们用中心极限定理（central limit theorem），它说
$n$ 个独立同分布、均值为零、方差为 $v$ 的项之和，除以
$\sqrt n$，依分布收敛（$\xrightarrow{d}$）到 $\mathcal N(0,v)$。

:numref:`subsec_mdl-nll-crossentropy` 的交叉熵恒等式解释了
为什么 MLE 会逼近真参数。假设数据从
真参数为 $\boldsymbol{\theta}^\star$ 的模型里抽出。因为平均 NLL
是独立同分布项的平均，大数定律（law of large numbers）意味着它
收敛到总体 NLL，

$$
\mathbb{E}_{\boldsymbol{\theta}^\star}\big[-\log p(x\mid\boldsymbol{\theta})\big]
  = H(p_{\boldsymbol{\theta}^\star})
  + D_{\textrm{KL}}\big(p_{\boldsymbol{\theta}^\star}\,\|\,p_{\boldsymbol{\theta}}\big),
$$

对连续密度，用微分熵 $h$ 替换 $H$
（:numref:`subsec_mdl-mle-densities`）。由 Gibbs 不等式
（:numref:`subsec_mdl-max-entropy-derivation`），这个目标在
KL 散度消失处取得极小值，也就是在 $\boldsymbol{\theta}=\boldsymbol{\theta}^\star$。
若模型是**可识别的**（identifiable），即不同的
参数向量总是定义不同的分布，那个极小化点就是唯一的。神经网络
不可识别：把一层的隐藏单元（hidden unit）连同它们
进出的权重一起置换，会改变参数向量，却不改变
所计算的函数。对这类模型，相合性是关于
拟合分布、或关于产生它的参数等价类（equivalence class）的陈述，
而不是关于单独一个参数向量。

我们不加证明地陈述相合性保证 :cite:`Wasserman.2013`。
当四个条件成立时，MLE 是相合的：数据独立同分布于
$p_{\boldsymbol{\theta}^\star}$；模型可识别；总体
最优被良好分离，因此没有远离
$\boldsymbol{\theta}^\star$ 的 $\boldsymbol{\theta}$ 能任意接近最优值（在
带连续目标的紧（compact）参数集上，唯一性就够了）；以及
平均 NLL 对
$\boldsymbol{\theta}$ 一致收敛（uniform convergence）到总体 NLL。一致收敛是那条容易被
忽略的微妙要求：大数定律保证在每一个固定的
$\boldsymbol{\theta}$ 处收敛，而仅仅逐点收敛（pointwise convergence）并不能迫使
极小化点收敛。当然，对硬币并不需要定理：
由大数定律直接有
$\hat\theta = n_H/n\to\theta^\star$。

相合性告诉我们 $\hat{\boldsymbol{\theta}}$ 落在哪里。要得到误差
条，我们需要它在
$\boldsymbol{\theta}^\star$ 附近起伏的大小与形状。对标量参数 $\theta$，推导
走三小步，它唯一巧妙的想法是对
一阶最优性条件做泰勒展开（Taylor expansion），而不是对 NLL 本身。记
$S_n(\theta)=\sum_i s(x_i;\theta)$ 为总得分。

**I.** 按定义，MLE 求解 $S_n(\hat\theta)=0$。把
$S_n(\hat\theta)$ 在 $\theta^\star$ 附近展开到一阶，得到

$$
0 = S_n(\hat\theta) \approx S_n(\theta^\star) + S_n'(\theta^\star)\,(\hat\theta-\theta^\star).
$$

**II.** 解出估计误差并乘以 $\sqrt n$，把它
写成两个平均的比值，

$$
\sqrt n\,(\hat\theta-\theta^\star) \approx
\frac{S_n(\theta^\star)/\sqrt n}{-S_n'(\theta^\star)/n}.
$$

**III.** 分子是 $n$ 个独立同分布得分之和，每个均值为零、
方差为 $I(\theta^\star)$，再除以 $\sqrt n$；由中心极限定理
它依分布收敛到 $\mathcal N\big(0, I(\theta^\star)\big)$。
分母是 $n$ 个独立同分布项
$-\partial_\theta s(x_i;\theta^\star)$ 的平均，由信息恒等式，它们的期望是 $I(\theta^\star)$；由大数定律它收敛到
$I(\theta^\star)$。把方差为 $I$ 的高斯除以常数 $I$，
得到方差为 $I/I^2=1/I$ 的高斯。

注意费舍尔信息的两种形式在这里相遇得多么干净：
分子用的是得分的方差，而分母用的是
期望曲率。信息恒等式使两者等于同一个
数 $I$，这就是最终公式如此简单的原因。向量情形
用矩阵走完全相同的代数，得到协方差
$I^{-1}II^{-1}=I^{-1}$。严格证明还要控制泰勒余项（Taylor remainder），
这正是下面命题里那个可积曲率界的角色。

**命题（渐近正态性）。** *在正则性条件、
上面的相合性条件，以及一个界
$\lVert\nabla^2_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta})\rVert\le M(x)$
且对 $\boldsymbol{\theta}^\star$ 附近的一切
$\boldsymbol{\theta}$ 有 $\mathbb{E}_{\boldsymbol{\theta}^\star}[M(x)]<\infty$ 之下，*

$$
\sqrt{n}\,\big(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\star\big)
  \;\xrightarrow{d}\; \mathcal{N}\!\big(\mathbf{0},\; I(\boldsymbol{\theta}^\star)^{-1}\big)
$$
:eqlabel:`eq_mdl-asymptotic-normality`

:cite:`Wasserman.2013`。我们不会在上面三步之外再证明它，
但它是本节的中心结果：误差条、MLE 的
有效性（efficiency），以及理论的局限，全都靠它。用平实的话说，MLE 的
估计误差近似高斯，以
$1/\sqrt n$ 的速率收缩，协方差由逆费舍尔信息给出。在
有限的 $n$ 处，我们用近似
$\textrm{Cov}(\hat{\boldsymbol{\theta}})\approx I(\boldsymbol{\theta}^\star)^{-1}/n$，
这就是我们用到硬币上的那条误差条。特别地，要把
误差条减半，需要四倍的数据。当模型被误指定（misspecified）时，
$I$ 的方差形式与曲率形式不再重合，协方差
变成 :numref:`subsec_mdl-mle-limits` 的“三明治”（sandwich）公式。

要在一个非平凡的设定里检验渐近正态性，我们需要一个
MLE 不是样本均值的模型，柯西位置模型正好合用。它的
似然方程（likelihood equation） $\sum_i 2u_i/(1+u_i^2)=0$ 没有闭式解，因此
我们用 **费舍尔计分**（Fisher scoring）数值求解它，也就是把牛顿法（Newton's method）里的
观测曲率换成期望曲率 $nI=n/2$：

$$
\theta \leftarrow \theta + \frac{S_n(\theta)}{nI} = \theta + \frac{2}{n}\,S_n(\theta).
$$

把观测曲率换成 $nI$ 不只是图方便：
期望曲率总是正的，而柯西 NLL 的观测曲率
在远离极小值处可以变成负的，使普通的牛顿
步往上坡走。我们把每次运行初始化在样本中位数，它
已经接近解，并在 $\theta^\star=0$ 处拟合 $4{,}000$ 个各含 $n=100$
次观测的数据集，每个用十步计分。若
渐近近似在 $n=100$ 时已经准确，$\sqrt n\,\hat\theta$ 的直方图（histogram）
应当与 $\mathcal N(0, 1/I)=\mathcal N(0,2)$ 相符。

```{.python .input #mdl-maximum-likelihood-estimator-theory-why-maximum-likelihood-works}
reps, n = 4000, 100
x = np.random.default_rng().standard_cauchy((reps, n))  # theta* = 0
theta = np.median(x, axis=1)
for _ in range(10):  # Fisher scoring: theta += S_n / (n I) with I = 1/2
    u = x - theta[:, None]
    theta += (2 / n) * (2 * u / (1 + u**2)).sum(axis=1)
z = np.sqrt(n) * theta  # sqrt(n) (theta_hat - theta*)
hist, edges = np.histogram(z, bins=40, range=(-5, 5), density=True)
grid = np.linspace(-5, 5, 201)
d2l.plot([(edges[:-1] + edges[1:]) / 2, grid],
         [hist, np.exp(-grid**2 / 4) / np.sqrt(4 * np.pi)],
         'sqrt(n) * theta_hat', 'density', legend=['4,000 data sets', 'N(0, 2)'])
print(f'standard deviation of sqrt(n) * theta_hat: {z.std():.2f}')
```

直方图在中心、宽度和高度上都跟着预测曲线。各次
运行里，$\sqrt n\,\hat\theta$ 的标准差大约落在
$1.40$ 与 $1.47$ 之间，接近渐近极限 $\sqrt2\approx 1.41$；在
$n=100$ 时，方差仍比其极限值高出几个百分点。

### Cramér–Rao 界（The Cramér--Rao Bound）
:label:`subsec_mdl-cramer-rao`

方差 $1/(nI)$ 算好，还是一个更聪明的估计量能打败它？结果是，费舍尔信息也设下一条硬下限，任何
平均上正确的估计量都穿不过去。回想
:numref:`sec_mdl-statistics`：若对每一个 $\theta$ 都有
$\mathbb{E}_\theta[\tilde\theta]=\theta$，估计量 $\tilde\theta$ 就是*无偏*的。

**命题（Cramér–Rao 界）。** *在正则性条件下，由 $n$ 次独立同分布
观测得到的、标量参数的任何
无偏估计量 $\tilde\theta$ 满足*

$$
\textrm{Var}\big(\tilde\theta\big) \;\ge\; \frac{1}{n\,I(\theta)}
$$
:eqlabel:`eq_mdl-cramer-rao`

:cite:`Cramer.1946,Radhakrishna-Rao.1945`。换句话说，没有无偏
估计量能比似然的曲率所允许的更精确。
证明只要三行，它唯一的想法是把
估计量与得分相关起来。

**证明。** 设 $S_n=\partial_\theta\log P(X\mid\theta)$ 是
整个数据集的得分，即 $n$ 个独立的逐样本得分之和；它的均值为零、
方差为 $nI(\theta)$。无偏性说的是
$\int\tilde\theta(X)\,P(X\mid\theta)\,dX=\theta$。在积分号下对两边求导，并代入 $\partial_\theta P = P\,S_n$，得到

$$
1 = \int \tilde\theta(X)\,S_n\,P(X\mid\theta)\,dX
  = \mathbb{E}\big[\tilde\theta\,S_n\big]
  = \textrm{Cov}\big(\tilde\theta,\,S_n\big),
$$

其中最后一个等号用了 $\mathbb{E}[S_n]=0$。对协方差应用
柯西–施瓦茨不等式（Cauchy--Schwarz inequality），得到
$1\le\textrm{Var}(\tilde\theta)\textrm{Var}(S_n)=\textrm{Var}(\tilde\theta)\,nI(\theta)$。
$\blacksquare$

无偏性通过左端的那个“$1$”进入，而固定
支撑则在我们于积分号下求导时进入；练习
:exref:`ex_mdl-maximum-likelihood-moving-support` 给出一个无偏
估计量，当支撑随 $\theta$ 移动时它打败这条界。对
向量参数，这条界在半正定（positive semidefinite）序下推广为
$\textrm{Cov}(\tilde{\boldsymbol{\theta}}) \succeq I(\boldsymbol{\theta})^{-1}/n$。

MLE 的极限方差 :eqref:`eq_mdl-asymptotic-normality` 恰好碰到这条
下限，使 MLE *渐近有效*（asymptotically efficient）：在大样本
极限里，没有无偏估计量能达到更小的方差。对硬币，这条
下限在每一个有限的 $n$ 处都达到，而不只是在极限里，因为
$n_H/n$ 是无偏的样本均值，方差为 $\theta(1-\theta)/n = 1/(nI)$。
不过一般而言，MLE 只在 $n\to\infty$ 时才到达下限。在有限
$n$ 处它可以有偏，这时这条界对它不适用，正如我们
接下来对高斯方差将看到的。

渐近有效性在实践中有多要紧？在柯西位置
模型上，样本中位数是一个自然的竞争者，样本均值则是
朴素的那个；由对称性，MLE 与中位数都无偏。
$n$ 倍方差的 Cramér–Rao 下限是 $1/I=2$，而
中位数的渐近理论预言 $\pi^2/4\approx 2.47$。在读
下面的输出之前，先停下来猜猜样本均值会怎样。该单元复用
我们那 $4{,}000$ 个数据集。

```{.python .input #mdl-maximum-likelihood-the-cram-r-rao-bound}
print(f'n Var(MLE) = {n * theta.var():.2f}, '
      f'n Var(median) = {n * np.median(x, axis=1).var():.2f}, '
      f'n Var(mean) = {n * x.mean(axis=1).var():.3g}')
```

MLE 大约落在 $1.9$ 与 $2.2$ 之间，就在下限 $2$ 附近，
而中位数坐在 $2.5$ 附近；MLE 用大约少 $20\%$ 的观测达到同样的误差条。与此同时，样本均值表现出
巨大的方差，并且从一次运行到另一次剧烈起伏：$n$ 个
独立柯西变量的平均仍然是柯西的，因此平均根本帮不上忙。

### 理论的局限（Limits of the Theory）
:label:`subsec_mdl-mle-limits`

上面的保证在所述正则性条件以及
极限 $n\to\infty$ 下成立。下面前四种情形各自打断其中一条
条件，并在练习里展开。第五种情形，误指定的
模型，是每一位深度学习实践者都生活其中的体制，因此我们
在这里考察它。

- *有限样本偏差（finite-sample bias）。* 高斯方差的 MLE 把
  残差平方和除以 $n$，平均上以因子 $(n-1)/n$ 低估 $\sigma^2$
  （:numref:`sec_mdl-statistics`）。MLE 在
  极限里最优，而不是在每一个 $n$ 处都无偏。
- *边界（boundary）。* 当真参数坐在其范围的边缘附近时，例如
  偏倚为 $0.95$ 的硬币，高斯近似需要多得多的数据
  才变得准确：支配它的是稀有
  结果的期望计数，而不只是 $n$。在边界本身上，MLE 甚至可能不存在
  （练习 :exref:`ex_mdl-maximum-likelihood-small-samples-boundary`）。
- *随参数移动的支撑。* 对 $[0,\theta]$ 上的均匀分布，MLE 是 $\max_i x_i$。它的误差以速率 $1/n$
  而不是 $1/\sqrt n$ 收缩，并且一个无偏的重标定（rescaling）打败 Cramér–Rao
  下限（练习 :exref:`ex_mdl-maximum-likelihood-moving-support`）。
- *奇异信息（singular information）。* ReLU 网络的重标定对称性给
  费舍尔矩阵 $I$ 一个零向量（null vector），因此 $I^{-1}$ 不存在（练习
  :exref:`ex_mdl-maximum-likelihood-relu-symmetries`）。

*误指定（misspecification）。* 当模型族里没有成员 $p_{\boldsymbol{\theta}}$
匹配真实的数据生成分布（data-generating distribution）时，MLE 收敛到
使到真相的 KL 散度最小的那个参数 :cite:`White.1982`。
期望得分在那个极限处仍然消失，但得分的
方差 $B$ 与 NLL 的期望曲率 $A$ 不再一致。
于是我们推导的第 III 步给出方差 $B/A^2$，而不是 $1/I$，或者
写成矩阵形式的*三明治*协方差
$\mathbf A^{-1}\mathbf B\mathbf A^{-1}$（练习
:exref:`ex_mdl-maximum-likelihood-sandwich`）。例如，考虑把速率为 $\lambda$ 的
泊松（Poisson）模型拟合到过离散（overdispersed）计数上，这些计数的均值为 $m$、
方差为 $m+m^2/\alpha$。因为泊松 MLE 是样本均值，它
仍然恢复 $m$，真实方差为 $(m+m^2/\alpha)/n$。然而泊松
模型的费舍尔信息 $I=1/\lambda$ 预言方差 $m/n$，小了
因子 $1+m/\alpha$；当 $m=4$、$\alpha=2$ 时，这个因子是 $3$。

深度神经网络既误指定又不可识别，因此我们不能
给单个权重挂上经典的误差条。理论仍然
支持的，是关于拟合预测分布（predictive distribution）的陈述，参数对称性不改变这份分布。费舍尔矩阵本身稍后会在
本书里再出现两次：作为参数族里相邻分布之间 KL
散度的局部曲率（海森矩阵）
（:numref:`sec_mdl-divergences-distances`），以及作为
自然梯度（natural-gradient）优化所用的预条件子（preconditioner）（:numref:`sec_mdl-adaptive-stochastic-methods`）。

## MAP 估计与正则化（MAP Estimation and Regularization）
:label:`subsec_mdl-map`

十三次抛掷给了我们一个说得通的估计；三次抛掷可以把最大
似然彻底弄坏。假设三次抛掷都是 HHH。MLE 是
$\hat\theta=3/3=1$，它给反面赋概率零，因此我们后来观测到的第一次
反面就会招来无穷大的 NLL。任何基于计数的分类器，只要
遇到训练时从未见过的特征（feature）–类别组合，都会面对
完全相同的病态（pathology）。凡是摸过硬币的人，都不会相信三次
正面就证明反面不可能。我们需要一种有原则的办法，在
看见任何数据之前就表达：硬币很少完全偏向一边。

参数上的一个概率分布，捕捉这样的先验知识。
最大似然没有给它留位置，因为它只给
数据集赋概率。引入一个**先验** $p(\boldsymbol{\theta})$，贝叶斯法则（Bayes' rule）
把先验与似然结合起来，产生给定观测数据时
参数上的一个分布：

$$
p(\boldsymbol{\theta}\mid X)
  = \frac{P(X\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta})}{P(X)},
\qquad
P(X) = \int P(X\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta})\,d\boldsymbol{\theta}.
$$
:eqlabel:`eq_mdl-bayes-theta`

左端是**后验**（posterior），表示看见数据之后我们更新了的信念。分母是**证据**（evidence），即对所有参数值平均后数据的边缘概率（marginal probability）；关键在于，它不依赖于
$\boldsymbol{\theta}$。**最大后验**（maximum a posteriori, MAP）估计是
后验的众数（mode，即峰）。因为证据对
$\boldsymbol{\theta}$ 是常数，最大化后验并取负对数
得到

$$
\begin{aligned}
\hat{\boldsymbol{\theta}}_{\textrm{MAP}}
  &= \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}}\, P(X\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta}) \\
  &= \mathop{\mathrm{argmin}}_{\boldsymbol{\theta}}\,
    \Big[\underbrace{-\textstyle\sum_i \log p(x_i\mid\boldsymbol{\theta})}_{\textrm{data fit (NLL)}}
       \;\underbrace{-\log p(\boldsymbol{\theta})}_{\textrm{penalty}}\Big].
\end{aligned}
$$
:eqlabel:`eq_mdl-map`

因此 MAP 估计最小化熟悉的 NLL 加上一个可加惩罚，
即负对数先验。一个给极端
参数值赋低概率的先验会惩罚它们，扮演的正是正则化项的角色。对
HHH，一个等价于加上一次假想（imaginary）正面和一次假想反面的先验
（下面的 $\mathrm{Beta}(2,2)$ 先验）给出
$\hat\theta_{\textrm{MAP}}=(3+1)/(3+2)=4/5$。随后一次反面的代价是
$-\log(1/5)=1.6$ 奈特，是一份有限的惊奇，而不是无穷大。

### 高斯先验与权重衰减（Gaussian Prior and Weight Decay）
:label:`subsec_mdl-gaussian-prior-weight-decay`

权重衰减（weight decay），深度学习里的标准正则化项，是
高斯先验的 MAP 惩罚。这对 $L_2$ 惩罚形式的权重衰减成立；
与 Adam 一起用的解耦（decoupled）变体（:numref:`sec_adamw`）不再
恰好是 MAP 惩罚。:numref:`sec_weight_decay` 为线性回归推出了这份对应；这里我们用本节的记号，对任何
带高斯目标噪声的模型陈述它。假设每个参数先验地小且
独立，$\theta_j \sim \mathcal{N}(0,\tau^2)$，其中 $\tau$ 反映我们预期的
典型量级。先验密度正比于
$\exp\!\big(-\lVert\boldsymbol{\theta}\rVert_2^2/(2\tau^2)\big)$，因此它的
负对数在差一个常数的意义下等于 $\lVert\boldsymbol{\theta}\rVert_2^2/(2\tau^2)$。把它与高斯 NLL :eqref:`eq_mdl-gaussian-nll` 合在一起，
MAP 目标 :eqref:`eq_mdl-map` 变成

$$
\hat{\boldsymbol{\theta}}_{\textrm{MAP}}
  = \mathop{\mathrm{argmin}}_{\boldsymbol{\theta}}\;
    \frac{1}{2\sigma^2}\sum_{i}(y_i-\hat y_i)^2
      + \frac{1}{2\tau^2}\lVert\boldsymbol{\theta}\rVert_2^2 .
$$

通乘正常数 $\sigma^2/n$ 不改变极小化点，并恢复 :numref:`sec_weight_decay` 的权重衰减目标，

$$
\frac{1}{n}\sum_{i=1}^n \frac12\big(y_i-\hat y_i\big)^2 + \frac{\lambda}{2}\lVert\boldsymbol{\theta}\rVert_2^2,
\qquad \lambda = \frac{\sigma^2}{n\tau^2}.
$$

让偏置（bias）$b$ 不受惩罚——本书通常如此——对应于
$b$ 上的平坦先验（flat prior）。注意，平均
损失里的惩罚权重 $\lambda$ 按 $1/n$ 收缩：先验在数据稀少时最要紧，并随着样本增大而
淡出。:numref:`subsec_mdl-weight-decay-duality` 把
同一惩罚等价地解释为对权重范数（norm）的约束。

把高斯先验换成尺度为 $s$ 的*拉普拉斯*先验
$p(\boldsymbol{\theta})\propto e^{-\lVert\boldsymbol{\theta}\rVert_1/s}$，
产生 $L_1$ 惩罚 $\lVert\boldsymbol{\theta}\rVert_1/s$，
它在零处的尖折点鼓励精确的零，从而得到稀疏（sparse）的参数
向量。:numref:`fig_mdl-prob-map-prior` 在一维里画出这场拔河：NLL 把估计拉向 MLE，负对数先验把它拉向
先验均值，MAP 估计停在两者之间。

![最大后验在数据与先验之间做平衡。负对数似然（蓝色）在 MLE 处最小；加上以先验均值为中心的高斯先验的负对数（橙色虚线），得到 MAP 目标（绿色），把极小值从 MLE 拉向先验均值。更紧的先验（更小的 $\tau$）拉得更狠；而当 $\tau\to\infty$ 时先验变平，MAP 退回 MLE。](../img/mdl-prob-map-prior.svg)
:label:`fig_mdl-prob-map-prior`

同一张图让两种极限情形立刻可见。当先验变平
（$\tau\to\infty$ 或 $s\to\infty$）时，惩罚消失；而当样本
量 $n$ 增大时，NLL 按 $n$ 加深，先验保持
固定。在任一极限里，MAP 都收敛回 MLE。

### Beta 先验与伪计数（Beta Prior and Pseudo-Counts）
:label:`subsec_mdl-beta-map`

对硬币，参数 $\theta$ 住在 $[0,1]$ 上，使 Beta 族
成为自然的先验。$a,b>0$ 的 $\mathrm{Beta}(a,b)$ 先验，密度
正比于 $\theta^{a-1}(1-\theta)^{b-1}$。乘上硬币
似然 :eqref:`eq_mdl-coin-like`，只是把观测计数加到
指数上，因此后验仍留在 Beta 族里，这就是
:numref:`sec_mdl-exponential-family` 的共轭更新（conjugate update）：

$$
p(\theta\mid X) \;\propto\; \theta^{\,n_H + a - 1}\,(1-\theta)^{\,n_T + b - 1}.
$$

这份后验具有带
$n_H+a-1$ 次正面和 $n_T+b-1$ 次反面的硬币似然的精确函数形式。只要两个指数都为正，
最大化它就等同于求硬币的 MLE：“正面指数除以总
指数”：

$$
\hat\theta_{\textrm{MAP}} \;=\; \frac{n_H + a - 1}{n + a + b - 2},
\qquad n = n_H + n_T.
$$
:eqlabel:`eq_mdl-beta-map`

于是对后验众数，先验扮演的是在取经验
频率之前，往样本上追加 $a-1$ 次假想正面和
$b-1$ 次假想反面。这与 :numref:`sec_mdl-exponential-family` 的约定一致：
$a$ 与 $b$ 是后验均值的*伪计数*（pseudo-counts），而 $a-1$ 与
$b-1$ 是后验众数的伪计数。$\mathrm{Beta}(2,2)$ 先验给众数加上每种结果各一次
假想抛掷，把我们的 $9/13\approx 0.692$
移到 $(9+1)/(13+2) = 2/3$，并把 HHH 移到 $4/5$。一个很强的 $\mathrm{Beta}(30,30)$
先验把 MAP 估计锚在 $1/2$ 附近，直到观测到的抛掷压过
它那 $58$ 次假想抛掷。

这两个汇总在一条经典公式里相遇。在平坦先验
$\mathrm{Beta}(1,1)$ 下，后验均值是拉普拉斯的继承规则（Laplace's rule of succession），
$(n_H+1)/(n+2)$ :cite:`Laplace.1814`，在基于计数的分类器里广为人知，称为
加一平滑（add-one smoothing）。同一个比值是
$\mathrm{Beta}(2,2)$ 下的 MAP 估计，而平坦 $\mathrm{Beta}(1,1)$ 先验下的 MAP
只是返回普通的 MLE。因此加一平滑是平坦先验下的后验均值，
而不是平坦先验的 MAP 估计。

### 后验众数与后验分布（Posterior Mode and Posterior Distribution）
:label:`subsec_mdl-map-vs-posterior`

后验众数有一个微妙的弱点：它依赖于我们如何参数化
模型。在非线性换元（change of variables）下，概率密度要
乘上一个雅可比因子（Jacobian factor），这会移动它的峰，尽管所有区域的
概率都保持相同。$\mathrm{Beta}(1,1)$ 先验在 $\theta$ 里是
平坦的，然而用对数几率（log-odds）
$\eta=\log\frac{\theta}{1-\theta}$ 表达的完全同一份信念并不平坦，在
$\eta$ 里取 MAP 估计得到的是 $10/15$ 而不是 $9/13$（练习
:exref:`ex_mdl-maximum-likelihood-map-log-odds`）。似然没有
雅可比因子，因为它的值是直接挂在参数空间里各点上的数据概率。因此，MLE 是**等变的**（equivariant）：若 $\hat\theta$
是 $\theta$ 的 MLE，则对任何一一变换 $g$，$g(\hat\theta)$ 都是 $g(\theta)$ 的 MLE
:cite:`Wasserman.2013`。例如，硬币对数几率的 MLE
就是 $\log\frac{9/13}{4/13}=\log\frac94$。这就是为什么
最大似然被定义成不带先验，而不是定义成“带平坦
先验的 MAP”——后者的答案会在我们改写参数时移动。
等变性自己也有一份权衡：如同一练习所示，没有
估计量能在每一种重参数化（reparameterization）下既等变又无偏。

一个更深的局限是，MAP 与 MLE 一样，把我们的
知识坍缩成单独一个参数向量。完整的后验
$p(\boldsymbol{\theta}\mid X)$ 捕捉看见数据之后参数还剩下多少不确定。通过对那份不确定性取平均来做预测，
$\int p(x\mid\boldsymbol{\theta})\,p(\boldsymbol{\theta}\mid X)\,d\boldsymbol{\theta}$，
会把参数不确定性算进去，而把众数插进去则把它丢掉。
因为这样的积分很少有闭式，逼近它们是
:numref:`sec_mdl-bayesian-computation` 的焦点。

还有一个更直接的障碍先到来。本节里的一切都假定
我们能把每次观测的概率直接写成
参数的函数。当每个数据点来自若干隐藏
来源之一、而我们并不观测是哪一个时，那个概率变成对
隐藏可能性的求和，而一个和的对数不再干净地
拆成简单的项。:numref:`sec_mdl-latent-em-elbo` 说明那时该优化
什么。

## 小结

最大似然选择使观测数据最可能出现的参数；在实践中，这意味着最小化负对数似然，
即逐样本惊奇之和。大多数标准训练损失都以这种方式
从噪声模型的选择里产生：平方误差来自高斯噪声，绝对
误差来自拉普拉斯噪声，交叉熵来自离散结果，那里
平均损失永远不能降到经验频率的熵之下。
同一损失的曲率量化精度：在正则性
条件下，MLE 的误差近似高斯，方差为 $1/(nI)$，
其中费舍尔信息 $I$ 既是得分的方差，也是
NLL 的期望曲率，并与无偏估计量的 Cramér–Rao 下界相符。当模型
误指定或不可识别时，这些经典保证垮掉，而深度神经网络两者都是。最后，
引入先验把 MAP 估计变成 NLL 加上一个正则化项：
高斯先验给出权重衰减，Beta 先验加上伪计数，尽管
MAP 估计仍然把后验缩成单独一个点。

## 练习

1. **交叉熵下限。** 对离散结果，平均 NLL
   由 :numref:`subsec_mdl-nll-crossentropy` 等于
   $H(\hat p_{\textrm{data}})+D_{\textrm{KL}}(\hat p_{\textrm{data}}\,\|\,p_{\boldsymbol{\theta}})$，
   因此它不能降到
   经验熵（empirical entropy）之下。
    1. 对 $9$ 次正面、$4$ 次反面的硬币序列，以奈特计算这条下限，以及公平硬币模型 $\theta=1/2$ 的 KL 缺口。
    1. 一个分类器建模 $p(y\mid\mathbf x)$，并能对每个互不相同的输入分别表示标签上的任何
       分布。证明
       它在训练集上可达到的最小平均 NLL 是
       经验条件熵
       $\sum_{\mathbf x}\hat p_{\textrm{data}}(\mathbf x)\,H\big(\hat p_{\textrm{data}}(\cdot\mid\mathbf x)\big)$。
       对一个二元任务计算它：其中 $100$ 个互不相同的输入
       各出现 $10$ 次，并且恰好在其中一次出现时带着错误标签。
    1. 现在每个训练输入只出现一次，如同典型的图像数据集。
       (b) 的下限是什么？为什么接近零的训练损失这时
       对标签有多噪什么也说明不了？我们能
       测量的哪个量，以总体条件熵 $H(Y\mid X)$ 为它的
       下限？
   :exlabel:`ex_mdl-maximum-likelihood-cross-entropy-floor`

1. **学到的噪声方差。** 高斯 NLL :eqref:`eq_mdl-gaussian-nll`
   把方差 $\sigma^2$ 固定住。这里方差也被学习。
    1. 设一个共享的 $\sigma^2$ 与
       $\boldsymbol{\theta}$ 一起作为参数。对固定的
       $\boldsymbol{\theta}$，在 $\sigma^2$ 上最小化 NLL，并证明剩下的目标是
       $\tfrac n2\log\big(\tfrac1n\sum_i(y_i-\hat y_i)^2\big)$ 加上一个
       常数。对 $\boldsymbol{\theta}$ 的极小化点是否仍是
       最小二乘（least-squares）拟合？
    1. 一个网络对每个输入输出均值 $\hat y(\mathbf x)$ 和方差
       $\hat\sigma^2(\mathbf x)>0$。在差一个可加
       常数的意义下，它在训练集上的 NLL 是

       $$\sum_{i=1}^n\Big[\frac{(y_i-\hat y(\mathbf x_i))^2}{2\hat\sigma^2(\mathbf x_i)}+\frac12\log\hat\sigma^2(\mathbf x_i)\Big].$$

       证明：若网络能精确拟合
       一个训练点并同时收缩它的方差，这个目标就无下界。
       :numref:`sec_mdl-latent-em-elbo` 里高斯混合（Gaussian mixture）似然的哪条性质有同样的原因？
    1. 计算样本 $i$ 那一项对
       $\hat y(\mathbf x_i)$ 的梯度。假设预测方差跟踪
       平方残差，$\hat\sigma^2(\mathbf x_i)\approx r_i^2$，其中
       $r_i=y_i-\hat y(\mathbf x_i)$。这时梯度的大小如何
       依赖于 $|r_i|$，它与平方误差相比如何？这种加权对当前拟合较差的区域里均值的拟合做了什么
       :cite:`Seitzer.Tavakoli.Antic.ea.2022`？
   :exlabel:`ex_mdl-maximum-likelihood-learned-noise-variance`

1. **不是似然的损失。** 设 $\phi(y,o)$ 是标签
   $y$ 与模型输出 $o$ 的一个损失，并设 $Z(o)=\sum_y e^{-\phi(y,o)}$。若
   $Z(o)$ 不依赖于 $o$，则 $e^{-\phi(y,o)}/Z$ 是给定 $o$ 时 $y$ 的条件
   分布，其 NLL 是 $\phi$ 加上一个常数，因此
   最小化 $\phi$ 就是最大似然。
    1. 对标签 $y\in\{-1,+1\}$，证明逻辑损失（logistic loss）
       $\phi(y,o)=\log(1+e^{-yo})$ 有 $Z(o)=1$，并指出
       模型赋给 $y=+1$ 的概率。
    1. 对支持向量机的铰链损失 $\phi(y,o)=\max(0,1-yo)$，分别对 $|o|\le1$ 与 $|o|>1$ 计算 $Z(o)$。由此得出
       铰链损失不是任何给定 $o$ 时 $y$ 的条件分布的 NLL，即便只差一个常数也不行。必须给
       铰链损失加上哪一项，才能得到 $e^{-\phi(y,o)}/Z(o)$ 的 NLL，并且当 $|o|$ 增大时那一项如何表现？
    1. 对实值目标 $y$ 与预测 $\hat y$，取任何残差的损失
       $\phi(y,\hat y)=\rho(y-\hat y)$，且
       $\int e^{-\rho(r)}\,dr<\infty$，例如 Huber 损失（Huber loss）。证明
       $Z(\hat y)=\int e^{-\rho(y-\hat y)}\,dy$ 不依赖于 $\hat y$。
       为什么本题的条件对这类回归
       损失是自动的，而对分类损失却是限制性的？
   :exlabel:`ex_mdl-maximum-likelihood-losses-not-likelihoods`

1. [code] **边界：可分数据与稀有结果。** 当最佳参数坐在其
   范围的边缘时，最大
   似然会出问题。
    1. 两个带标签的点，$x=-1$ 配 $y=0$、$x=+1$ 配 $y=1$，由
       没有偏置的逻辑回归（logistic regression）$P(y=1\mid x)=\operatorname{sigmoid}(wx)$ 拟合。证明 NLL 是 $2\log(1+e^{-w})$，它对
       每一个 $w$ 都递减并趋于 $0$，并且没有有限的 $w$ 能达到它。正文里哪条
       硬币序列有同样的问题，对一个新点 $x=0.1$，$w\to\infty$ 预言什么？
    1. 加上先验 $w\sim\mathcal N(0,\tau^2)$。证明 MAP 估计
       求解 $2\operatorname{sigmoid}(-w)=w/\tau^2$，并对
       $\tau=1$ 数值求解它。推广：对任何线性可分（linearly separable）的数据
       集，逻辑 NLL 的下确界（infimum）是 $0$ 且没有极小化点，而高斯
       先验恢复一个有限的 MAP 估计。
    1. 对硬币，$\hat\theta=n_H/n$ 的偏度（skewness）是
       $(1-2\theta)/\sqrt{n\theta(1-\theta)}$。在 $n=400$ 处对 $\theta=0.7$
       与 $\theta=0.95$ 计算它，并找出使
       $\theta=0.95$ 达到 $\theta=0.7$ 在 $n=400$ 处所具偏度的那个 $n$。
       对接近 $1$ 的 $\theta$，用反面的期望
       次数 $n(1-\theta)$ 表达偏度。为什么决定高斯极限是否准确的是那个计数，而不是 $n$？
    1. 模拟 $20{,}000$ 个各含 $n=400$ 次抛掷的数据集
       （`rng.binomial(n, theta, 20000) / n`），并对 $\theta=0.7$ 与 $\theta=0.95$
       画出 $\sqrt n(\hat\theta-\theta)$ 的直方图，对照 $\mathcal N\big(0,\theta(1-\theta)\big)$。描述
       $\theta=0.95$ 的直方图如何偏离那条曲线。
   :exlabel:`ex_mdl-maximum-likelihood-small-samples-boundary`

1. **对数几率里的 MAP。** 用对数几率
   $\eta=\log\frac{\theta}{1-\theta}$ 参数化硬币，于是
   $\theta=\operatorname{sigmoid}(\eta)$，并且
   $\frac{d\theta}{d\eta}=\theta(1-\theta)$。保持 $\theta$ 上的均匀先验
   $\mathrm{Beta}(1,1)$，以及 $9$ 次正面、$4$ 次反面的序列。
    1. 用密度的换元公式
       $p_\eta(\eta)=p_\theta(\theta)\,\lvert d\theta/d\eta\rvert$
       （:numref:`sec_mdl-joint-distributions`），求出这份信念所蕴含的 $\eta$ 的先验密度。证明它是逻辑密度（logistic density）
       $e^{-\eta}/(1+e^{-\eta})^2$，即均匀 $U$ 的 $\log\frac{U}{1-U}$ 的分布，并用逆变换采样（inverse-transform sampling）解释这个结果，
       不必计算。
    1. 求 $\eta$ 的 MAP 估计，并把它映回 $\theta$。把它与
       $\theta$ 参数化下的 MAP 估计、
       :numref:`subsec_mdl-map-vs-posterior` 的 MLE $\log\frac94$，以及
       拉普拉斯的继承规则比较。
    1. 对一般的先验 $\mathrm{Beta}(a,b)$ 与计数
       $n_H,n_T$ 重复 (b)。对数几率的 MAP 估计再现的是 $\theta$ 上后验的哪一个汇总？
    1. MLE 是等变的，因此 $\theta^2$ 的 MLE 是 $\hat\theta^2$。
       证明它的偏差是
       $\mathbb{E}[\hat\theta^2]-\theta^2=\textrm{Var}(\hat\theta)=\theta(1-\theta)/n$，
       并在 $\theta=9/13$、$n=13$ 处求值。由此得出，没有估计量
       能在一切光滑的一一
       重参数化下既等变，又对它们全部无偏。
   :exlabel:`ex_mdl-maximum-likelihood-map-log-odds`

1. **ReLU 网络的对称性。** ● 考虑网络
   $f_{\boldsymbol{\theta}}(x)=\sum_{j=1}^h a_j\,\mathrm{ReLU}(w_jx)$，标量输入 $x$，参数
   $\boldsymbol{\theta}=(a_1,w_1,\ldots,a_h,w_h)$，以及回归模型
   $y\sim\mathcal N(f_{\boldsymbol{\theta}}(x),\sigma^2)$，其中
   $\sigma^2$ 固定。可识别性（identifiability）定义于
   :numref:`subsec_mdl-mle-estimator-theory`。
    1. 证明：对任何 $c>0$，把 $(a_j,w_j)$ 换成 $(c\,a_j,\,w_j/c)$
       不改变 $f_{\boldsymbol{\theta}}$。当没有两个单元重合时，置换隐藏
       单元会产生多少个函数相同、参数向量不同的向量？
    1. 由 :eqref:`eq_mdl-fisher` 证明，这个
       模型的费舍尔信息是
       $I(\boldsymbol{\theta})=\mathbb{E}_x\big[\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(x)\,\nabla_{\boldsymbol{\theta}}f_{\boldsymbol{\theta}}(x)^\top\big]/\sigma^2$。
       在 $c=1$ 处对 (a) 的重标定关于 $c$ 求导，找出一个非零向量 $\mathbf v$，使得
       $I(\boldsymbol{\theta})\mathbf v=\mathbf 0$。
       :eqref:`eq_mdl-asymptotic-normality` 背后的哪条假设失败了？
    1. 均方误差
       $\tfrac1n\sum_i(y_i-f_{\boldsymbol{\theta}}(x_i))^2$ 对
       $a_j$ 的海森矩阵元是 $\tfrac2n\sum_i\mathrm{ReLU}(w_jx_i)^2$。在 (a) 的重标定下，这个元如何
       变化？计算对 $w_j$ 的那个元，并
       解释为什么对一个 ReLU 单元，它不含残差项（在
       折点 $w_jx_i=0$ 之外）。它在重标定下如何变化？这对
       基于海森矩阵特征值（eigenvalue）的极小值平坦度度量意味着什么
       :cite:`Dinh.Pascanu.Bengio.ea.2017`？
   :exlabel:`ex_mdl-maximum-likelihood-relu-symmetries`

1. **移动的支撑。** ● 设 $x_1,\ldots,x_n$ 独立且在 $[0,\theta]$ 上
   均匀，$\theta>0$ 未知。这个模型违反
   :numref:`subsec_mdl-mle-estimator-theory` 的正则性条件之一。
    1. 把似然写成 $\theta$ 的函数，并证明 MLE
       是 $\hat\theta=\max_i x_i$。为什么令导数为零
       找不到它？
    1. 证明对 $0\le t\le n\theta$ 有
       $P\big(n(\theta-\hat\theta)>t\big)=\big(1-\tfrac{t}{n\theta}\big)^n$，
       并求 $n\to\infty$ 时的极限。误差以 $n$ 的什么
       速率收缩，极限是高斯的吗？
    1. 在支撑上，得分是 $s(x;\theta)=-1/\theta$。计算
       $\mathbb{E}_\theta[s]$。均值为零的得分的推导里，哪一步失败了（对照
       :numref:`sec_mdl-expectation-gradients` 的练习
       :exref:`ex_mdl-integral-calculus-moving-support`）？
    1. 无偏估计量 $\tfrac{n+1}{n}\hat\theta$ 的方差是
       $\theta^2/(n(n+2))$。把它与 :eqref:`eq_mdl-cramer-rao` 会作为下限给出的值
       $1/(n\,\mathbb{E}_\theta[s^2])$ 比较。这里这条界的证明里哪一步失败了？
   :exlabel:`ex_mdl-maximum-likelihood-moving-support`

1. [extended] **误指定与三明治。** ●● 本题在费舍尔信息的两种形式不同时，完成渐近正态性的启发式推导。当模型族里没有成员是
   数据生成律（data-generating law）时，MLE 收敛到使总体 KL 散度最小的伪真参数（pseudo-true parameter）
   $\boldsymbol{\theta}^\dagger$
   （:numref:`subsec_mdl-mle-limits`），它的散布不再是 $I^{-1}/n$
   :cite:`White.1982`。记
   $\mathbf A=-\mathbb{E}\big[\nabla^2_{\boldsymbol{\theta}}\log p(x\mid\boldsymbol{\theta}^\dagger)\big]$
   与
   $\mathbf B=\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\,s(x;\boldsymbol{\theta}^\dagger)^\top\big]$，
   期望在数据生成律下取。
    1. 把一阶条件
       $\sum_i s(x_i;\hat{\boldsymbol{\theta}})=\mathbf 0$ 在 $\boldsymbol{\theta}^\dagger$ 附近展开到一阶，并对 $\tfrac{1}{\sqrt n}\sum_i s(x_i;\boldsymbol{\theta}^\dagger)$
       应用中心极限定理，论证

       $$\sqrt n\,\big(\hat{\boldsymbol{\theta}}-\boldsymbol{\theta}^\dagger\big)\xrightarrow{d}\mathcal N\big(\mathbf 0,\ \mathbf A^{-1}\mathbf B\mathbf A^{-1}\big).$$

       尽管模型是错的，为什么 $\mathbb{E}\big[s(x;\boldsymbol{\theta}^\dagger)\big]=\mathbf 0$
       仍然成立？证明当模型
       正确时，协方差退回到
       :eqref:`eq_mdl-asymptotic-normality` 里的那一个。
    1. 把速率为 $\lambda$ 的泊松模型拟合到来自负二项分布（negative binomial distribution）的计数，该分布均值为 $m$、形状为 $\alpha$，方差
       为 $m+m^2/\alpha$。求 $\hat\lambda$、$\lambda^\dagger$、$\mathbf A$
       与 $\mathbf B$。逆费舍尔信息以哪个因子
       低估 $\hat\lambda$ 的方差？
    1. 用牛顿法拟合带一个特征的泊松回归（Poisson regression） $\log\lambda(x)=w_0+w_1x$，对该模型牛顿法读作
       $\mathbf w\leftarrow\mathbf w+(\mathbf Z^\top\operatorname{diag}(\lambda_i)\mathbf Z)^{-1}\mathbf Z^\top(\mathbf y-\boldsymbol\lambda)$，
       其中 $\mathbf Z$ 的行是 $(1, x_i)$，$\lambda_i=\lambda(x_i)$。一次
       观测现在是一对 $(x_i,y_i)$，并且
       $\log p(y_i\mid x_i,\mathbf w)$ 取代
       $\mathbf A$ 与 $\mathbf B$ 里的
       $\log p(x\mid\boldsymbol{\theta})$；
       在拟合得到的 $\hat{\mathbf w}$ 处用样本平均估计两者。
       生成 $2{,}000$ 个各含 $n=500$ 对的数据集，其中
       $x\sim\mathcal N(0,1)$、$\mathbf w=(1,0.5)$，
       以及 $\alpha=2$ 的负二项计数：先从形状为 $\alpha$、均值为 $\lambda(x)$ 的
       伽马分布（Gamma distribution）抽取一个速率，再以该速率抽取一个
       泊松计数。比较 $\hat w_1$ 的三种标准误：来自逆费舍尔信息的、来自三明治的，
       以及来自 $\hat w_1$ 在各数据集上散布的。前两者名义上的 $95\%$ 区间里，有多大比例覆盖 $w_1=0.5$？
       用 $\alpha=10^6$ 重复。
    1. :numref:`sec_mdl-exponential-family` 的练习 :exref:`ex_mdl-distributions-poisson-regression`c 表明，当计数过离散时，泊松拟合仍然
       恢复 $\mathbf w$。模型的哪一部分必须是错的，$\mathbf w^\dagger$ 才会
       不同于 $\mathbf w$？在那种情形里，(c) 的三明治区间
       覆盖哪个参数？
   :exlabel:`ex_mdl-maximum-likelihood-sandwich`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/416)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1096)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1097)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1097)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.6]{.kicker}

最大似然、费舍尔信息与 MAP 估计（Maximum Likelihood, Fisher Information, and MAP Estimation）<br>**似然与 NLL · KL 下限 · 噪声模型 · 得分与费舍尔信息 · Cramér–Rao 界 · MAP 与先验**
:::
:::

::: {.slide title="十三次抛掷里九次正面：为什么是 9/13？（Nine Heads in Thirteen Flips: Why 9/13?）"}
[动机与核心问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **哪条原则挑出 $\hat{\theta} = 9/13 \approx 0.692$？** 为什么经验频率是对的估计量，同一条原则又如何为 $10^9$ 参数的网络定义损失？
- **$13$ 次抛掷把 $\theta$ 钉得有多紧？** 曲率 $1/\sqrt{nI(\hat{\theta})} \approx 0.128$ 给出 $95\%$ 区间 $[0.44, 0.94]$，它仍然跨过一枚公平硬币（$\theta = 0.5$）。
- **若 $3$ 次抛掷都是 $\mathrm{HHH}$ 呢？** 最大后验用先验对小样本做正则化，使反面永远不会被宣布为不可能（$\hat{\theta} = 1$）。
:::

::: {.col .fig .big}
@fig:ch36-prob-coin-three-q
:::
:::
:::

::: {.slide title="最大似然原理（The Maximum Likelihood Principle）"}
[似然函数]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{\boldsymbol{\theta}}_{\mathrm{MLE}} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} P(X \mid \boldsymbol{\theta})$$

- **概率与似然：** 固定 $\boldsymbol{\theta}$、变动 $X$，得到数据集上的归一化分布；固定观测到的 $X$、变动 $\boldsymbol{\theta}$，得到**似然**（它在 $\boldsymbol{\theta}$ 上的积分不是 $1$）。
- **频率派（frequentist）观点：** $\boldsymbol{\theta}$ 是固定的未知常数；MLE 挑出使观测数据集 $X$ 最可能出现的那个参数向量。
:::

::: {.col .fig}
@fig:ch36-prob-lik-vs-prob
:::
:::
:::

::: {.slide title="演算示例：硬币似然（Worked Example: The Coin Likelihood）"}
[伯努利最大似然]{.kicker}

::: {.cols .vc}
::: {.col}
- **独立抛掷相乘：** 对 $n_H$ 次正面和 $n_T$ 次反面，似然是 $P(X \mid \theta) = \theta^{n_H}(1-\theta)^{n_T}$。
- **对数保持峰值：** 对 $\log P(X \mid \theta) = n_H \log \theta + n_T \log(1-\theta)$ 求导给出：
  $$\frac{n_H}{\theta} - \frac{n_T}{1-\theta} = 0 \implies \hat{\theta} = \frac{n_H}{n_H + n_T}$$
- **样本量使曲率变尖：** 从 $9/13$ 放大到 $90/130$，峰值仍在 $\hat{\theta} = 9/13 \approx 0.69$，但似然曲线收窄 $\sqrt{10} \approx 3.2\times$。
:::

::: {.col .fig}
@!maximum-likelihood-a-concrete-example
:::
:::
:::

::: {.slide title="浮点下溢与 NLL（Floating-Point Underflow and the NLL）"}
[数值稳定性]{.kicker}

::: {.cols .vc}
::: {.col}
$$\ell(\boldsymbol{\theta}) = -\log P(X \mid \boldsymbol{\theta}) = -\sum_{i=1}^n \log p(x_i \mid \boldsymbol{\theta})$$

- **乘积下溢：** 把 $10^9$ 个接近 $1/2$ 的因子相乘，在 `float32` 与 `float64` 里得到 $(1/2)^{10^9} = \texttt{0.0}$，毁掉全部梯度信号。
- **可加的 NLL 与 SGD：** 取 $-\log$ 把乘积变成一个良态（well-conditioned）的和，其梯度拆成无偏的小批量平均。
:::

::: {.col .fig}
@fig:ch36-prob-underflow-nll
:::
:::
:::

::: {.slide title="用梯度下降最小化 NLL（Minimizing the NLL by Gradient Descent）"}
[数值优化]{.kicker}

即便存在闭式解，我们仍可在 $n_H = 8{,}675{,}309$ 次正面和 $n_T = 256{,}245$ 次反面上，数值最小化硬币 NLL $\ell(\theta) = -\bigl(n_H \log \theta + n_T \log(1-\theta)\bigr)$：

@!maximum-likelihood-numerical-optimization-and-the-negative-log-likelihood

::: {.d2l-note .warn}
**系统陷阱（求和损失与平均损失）：** 因为 $\ell(\theta)$ 在 $n \approx 8.9 \times 10^6$ 次抛掷上*求和*，它的梯度带着因子 $n$，迫使学习率小到 `lr = 1e-9`。除以 $n$ 去最小化*平均* NLL $\frac{1}{n}\ell(\boldsymbol{\theta})$，使稳定步长与批量或数据集大小无关。
:::
:::

::: {.slide title="交叉熵与经验熵下限（Cross-Entropy and the Empirical Entropy Floor）"}
[信息论视角]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{1}{n}\ell(\boldsymbol{\theta}) = \mathrm{CE}(\hat{p}_{\mathrm{data}}, p_{\boldsymbol{\theta}}) = H(\hat{p}_{\mathrm{data}}) + D_{\mathrm{KL}}\bigl(\hat{p}_{\mathrm{data}} \,\|\, p_{\boldsymbol{\theta}}\bigr)$$

- **为什么训练曲线在零以上走平：** 经验熵 $H(\hat{p}_{\mathrm{data}})$ 由数据固定（$9/13$ 正面时为 $0.617$ 奈特）。
- **作为前向 KL（forward KL）投影的 MLE：** 最小化平均 NLL，等价于把 $D_{\mathrm{KL}}(\hat{p}_{\mathrm{data}} \,\|\, p_{\boldsymbol{\theta}}) \ge 0$ 尽量压向零，直到模型族所允许的程度。
:::

::: {.col .fig}
@fig:ch36-prob-ce-kl-split
:::
:::
:::

::: {.slide title="作为前向 KL 散度最小化的 MLE（MLE as Forward KL Divergence Minimization）"}
[交叉熵的几何]{.kicker}

::: {.cols .vc}
::: {.col}
- **不可约的数据下限：** 对 $9$ 次正面和 $4$ 次反面，经验熵下限是 $H(9/13) = 0.617$ 奈特，只在 $\hat{\theta} = 9/13$ 处碰到。
- **误指定参数的 KL 惩罚：** 公平硬币（$\theta = 0.5$）招来 $\log 2 = 0.693$ 奈特（$0.076$ 奈特的 KL 散度）；$\theta = 0.9$ 招来 $0.164$ 奈特的 KL 缺口。
- **分类的训练下限与测试下限：** 当每个训练输入 $\mathbf{x}_i$ 都唯一时，它的经验标签分布是独热的（$H = 0$），因此过参数化（overparameterized）的网络可以把训练 NLL 压到 $0$，而留出测试 NLL 仍以 $H(Y \mid X)$ 为下界。
:::

::: {.col .fig}
@fig:mdl-prob-mle-kl
:::
:::
:::

::: {.slide title="连续数据与微分熵（Continuous Data and Differential Entropy）"}
[连续似然]{.kicker}

对从密度 $p(x \mid \boldsymbol{\theta})$ 抽出的连续观测 $x_1, \dots, x_n$，命中任何一个精确实数的概率是零。我们改而要求每次观测在一个小容差 $\epsilon > 0$ 之内匹配：

$$-\log P\bigl(X_i \in [x_i, x_i + \epsilon]\ \forall i \mid \boldsymbol{\theta}\bigr) \approx -n\log\epsilon - \sum_{i=1}^n \log p(x_i \mid \boldsymbol{\theta})$$

- **精度容差掉出去：** 可加常数 $-n\log\epsilon$ 不依赖于 $\boldsymbol{\theta}$，因此最小化负对数密度 $-\sum_i \log p(x_i \mid \boldsymbol{\theta})$ 与 $\epsilon$ 无关。
- **密度可以超过 $1$（NLL 可以为负）：** 因为只有 $\epsilon\,p(x \mid \boldsymbol{\theta})$ 是无量纲的概率，方差 $\sigma^2 \ll 1$ 的窄密度有 $p(x \mid \boldsymbol{\theta}) > 1$ 以及 $\log p > 0$。
- **总体 KL 目标：** 在真实密度 $p_\star$ 下的总体水平上，$\mathbb{E}_{x \sim p_\star}[-\log p(x \mid \boldsymbol{\theta})] = h(p_\star) + D_{\mathrm{KL}}(p_\star \,\|\, p_{\boldsymbol{\theta}})$，其中 $h(p_\star) = -\int p_\star(x)\log p_\star(x)\,dx$ 是微分熵。
:::

::: {.slide title="噪声模型决定训练损失（Noise Models Dictate Training Losses）"}
[概率损失函数]{.kicker}

假设目标服从 $y_i = f_{\boldsymbol{\theta}}(\mathbf{x}_i) + \varepsilon_i$，高斯噪声 $\varepsilon_i \sim \mathcal{N}(0, \sigma^2)$，得到 $-\log \prod_i \mathcal{N}(y_i; \hat{y}_i, \sigma^2) = \frac{1}{2\sigma^2}\sum_i (y_i - \hat{y}_i)^2 + \frac{n}{2}\log(2\pi\sigma^2)$。每一个标准训练损失都对应一个条件噪声分布 $p(y \mid \mathbf{x})$：

| 噪声模型 $p(y \mid \mathbf{x})$ | 逐样本 NLL $-\log p(y \mid \mathbf{x})$ | 深度学习损失 |
| :--- | :--- | :--- |
| **高斯**（固定 $\sigma^2$） | $\tfrac{1}{2\sigma^2}(y - \hat{y})^2 + \tfrac{1}{2}\log(2\pi\sigma^2)$ | 均方误差 |
| **伯努利**（$y \in \{0, 1\}$） | $-y\log \hat{p} - (1-y)\log(1-\hat{p})$ | 二元交叉熵 |
| **类别分布**（独热 $\mathbf{y}$） | $-\sum_{k=1}^K y_k \log \hat{p}_k$ | softmax 交叉熵 |
| **拉普拉斯**（固定尺度 $s$） | $\tfrac{1}{s}\lvert y - \hat{y}\rvert + \log(2s)$ | 平均绝对误差（$L_1$） |

::: {.d2l-note}
并非每一个损失都是负对数似然：SVM 铰链损失 $\max(0, 1 - y\hat{y})$ 缺少一个不依赖于模型输出 $\hat{y}$ 的有限归一化常数 $Z(\hat{y}) = \sum_{y \in \{\pm 1\}} e^{-\phi(y,\hat{y})}$。
:::
:::

::: {.slide title="离群点下的高斯噪声与拉普拉斯噪声（Gaussian vs. Laplace Noise Under Outliers）"}
[稳健性与尾部行为]{.kicker}

::: {.cols .vc}
::: {.col}
- **传感器读数 $\{1, 2, 3, 4, 100\}$：** 假设第五个读数是被污染的离群点，我们用单个常数 $c$ 去拟合。
- **高斯 NLL（二次）：** 最小化 $\frac{1}{2}\sum_i (y_i - c)^2$ 令 $\sum_i (c - y_i) = 0$，把估计拉到**样本均值** $c = 22$，因为梯度随残差线性增长。
- **拉普拉斯 NLL（分段线性）：** 最小化 $\sum_i \lvert y_i - c\rvert$ 给每个点单位斜率 $\pm 1$，无论距离多远，把估计锚在**样本中位数** $c = 3$。
:::

::: {.col .fig}
![](../img/mdl-prob-mle-gauss-laplace.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="得分函数的期望为零（The Score Function Has Zero Expectation）"}
[一阶最优性]{.kicker}

::: {.cols .vc}
::: {.col}
$$s(x; \boldsymbol{\theta}) = \nabla_{\boldsymbol{\theta}} \log p(x \mid \boldsymbol{\theta}), \qquad \mathbb{E}_{\boldsymbol{\theta}}\bigl[s(x; \boldsymbol{\theta})\bigr] = \mathbf{0}$$

- **一阶最优性：** MLE $\hat{\boldsymbol{\theta}}$ 求解 $\sum_{i=1}^n s(x_i; \hat{\boldsymbol{\theta}}) = \mathbf{0}$。
- **为什么平均得分在 $\boldsymbol{\theta}^\star$ 处消失：** 用 $\nabla_{\boldsymbol{\theta}} p = p\,\nabla_{\boldsymbol{\theta}} \log p$，在积分号下对 $\int p(x \mid \boldsymbol{\theta})\,dx = 1$ 求导，得到 $\mathbb{E}_{\boldsymbol{\theta}}[s(x; \boldsymbol{\theta})] = \nabla_{\boldsymbol{\theta}} 1 = \mathbf{0}$。
:::

::: {.col .fig}
@fig:ch36-prob-score-zero
:::
:::
:::

::: {.slide title="费舍尔信息与曲率恒等式（Fisher Information and the Curvature Identity）"}
[二阶几何]{.kicker}

::: {.cols .vc}
::: {.col}
$$I(\boldsymbol{\theta}) = \operatorname{Var}_{\boldsymbol{\theta}}\bigl[s(x; \boldsymbol{\theta})\bigr] = -\mathbb{E}_{\boldsymbol{\theta}}\bigl[\nabla^2_{\boldsymbol{\theta}} \log p(x \mid \boldsymbol{\theta})\bigr]$$

- **信息恒等式：** 用乘积法则再对 $\int s(x;\boldsymbol{\theta})p(x\mid\boldsymbol{\theta})\,dx = \mathbf{0}$ 求一次导，证明 $\mathbb{E}[\nabla^2 \log p] + \mathbb{E}[s\,s^\top] = \mathbf{0}$。
- **对偶：** 费舍尔信息同时等于**逐样本梯度的方差**和 **NLL 的期望曲率（海森矩阵）**。
:::

::: {.col .fig}
@fig:ch36-prob-fisher-duality
:::
:::
:::

::: {.slide title="三个模型上的费舍尔信息（Fisher Information Across Three Models）"}
[具体的费舍尔矩阵]{.kicker}

::: {.cols .vc}
::: {.col}
- **伯努利硬币：** $s(x;\theta) = \frac{x}{\theta} - \frac{1-x}{1-\theta}$ 且 $-s'(x;\theta) = \frac{x}{\theta^2} + \frac{1-x}{(1-\theta)^2}$，因此用 $\mathbb{E}[x] = \theta$ 取期望给出：
  $$I(\theta) = \frac{1}{\theta(1-\theta)}$$
- **高斯 $\mathcal{N}(\mu, \sigma^2)$：** $I(\mu, \sigma) = \operatorname{diag}\bigl(\frac{1}{\sigma^2},\, \frac{2}{\sigma^2}\bigr)$，因此 NLL 沿 $\sigma$ 比沿 $\mu$ 弯得尖一倍。
- **柯西位置：** 对 $p(x\mid\theta) = \frac{1}{\pi(1+(x-\theta)^2)}$，令 $x-\theta = \tan\varphi$ 得到 $s = \sin 2\varphi$ 以及 $I(\theta) = \mathbb{E}[\sin^2 2\varphi] = \frac{1}{2}$。
:::

::: {.col .fig}
![](../img/mdl-prob-mle-fisher.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="用自动微分核验信息恒等式（Verifying the Information Identity via Autodiff）"}
[自动微分]{.kicker}

当闭式积分繁琐时，对得分及其导数做逐样本自动微分，直接在 $\theta^\star = 0$ 处的 $10{,}000$ 次柯西抽取上求值费舍尔信息的两种形式：

@!maximum-likelihood-fisher-information

::: {.d2l-note}
尽管柯西分布的尾部重到均值和方差都不存在，它的得分 $s(x;\theta) = \frac{2(x-\theta)}{1+(x-\theta)^2}$ 有界于 $[-1, 1]$，给出有限的费舍尔信息 $I = 0.5$，并自动压低极端离群点的权重。
:::
:::

::: {.slide title="从 NLL 曲率读出误差条（Reading Error Bars from NLL Curvature）"}
[实践中的不确定性]{.kicker}

::: {.cols .vc}
::: {.col}
$$\widehat{\mathrm{se}}(\hat{\theta}) = \frac{1}{\sqrt{\ell''(\hat{\theta})}} = \sqrt{\frac{\hat{\theta}(1-\hat{\theta})}{n}} = 0.128$$

- **观测曲率规则：** 在 $\hat{\theta} = 9/13$ 处，$\ell''(\hat{\theta}) = 61.0 \implies \widehat{\mathrm{se}} = 1/\sqrt{61.0} = 0.128$。
- **公平硬币并未被排除：** $95\%$ 置信区间 $[0.44, 0.94]$ 包含 $\theta = 0.5$；要把半宽收到 $\pm 0.05$，需要 $n \approx 330$ 次抛掷。
:::

::: {.col .fig}
@fig:ch36-prob-nll-se-readout
:::
:::
:::

::: {.slide title="最大似然估计量的相合性（Consistency of the Maximum Likelihood Estimator）"}
[大样本收敛]{.kicker}

在分析 $\boldsymbol{\theta}^\star$ 附近的起伏之前，我们必须确保当 $n \to \infty$ 时 $\hat{\boldsymbol{\theta}}_n \xrightarrow{P} \boldsymbol{\theta}^\star$。由大数定律，经验平均 NLL 收敛到总体交叉熵：

$$\frac{1}{n}\ell(\boldsymbol{\theta}) \xrightarrow{P} \mathbb{E}_{\boldsymbol{\theta}^\star}\bigl[-\log p(x \mid \boldsymbol{\theta})\bigr] = H(p_{\boldsymbol{\theta}^\star}) + D_{\mathrm{KL}}\bigl(p_{\boldsymbol{\theta}^\star} \,\|\, p_{\boldsymbol{\theta}}\bigr)$$

- **相合性的四个条件：** (1) 来自 $p_{\boldsymbol{\theta}^\star}$ 的独立同分布数据，(2) **可识别性**（$p_{\boldsymbol{\theta}} = p_{\boldsymbol{\theta}^\star} \implies \boldsymbol{\theta} = \boldsymbol{\theta}^\star$），(3) 良好分离的总体极小值，以及 (4) $\frac{1}{n}\ell(\boldsymbol{\theta})$ 在 $\boldsymbol{\theta}$ 上的**一致收敛**。
- **为什么逐点收敛不够：** 大数定律在每一个固定的 $\boldsymbol{\theta}$ 处成立，但要保证随机曲线的*极小化点*收敛到极限曲线的极小化点，需要一致收敛。
- **深度网络里的不可识别性：** 置换隐藏单元或重标定 ReLU 层会改变 $\boldsymbol{\theta}$，却不改变预测分布 $p_{\boldsymbol{\theta}}(y \mid \mathbf{x})$。
:::

::: {.slide title="MLE 的渐近正态性（Asymptotic Normality of the MLE）"}
[三步推导]{.kicker}

::: {.cols .vc}
::: {.col}
$$\sqrt{n}\bigl(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\star\bigr) \approx \frac{S_n(\boldsymbol{\theta}^\star)/\sqrt{n}}{-S_n'(\boldsymbol{\theta}^\star)/n} \xrightarrow{d} \mathcal{N}\bigl(\mathbf{0},\, I(\boldsymbol{\theta}^\star)^{-1}\bigr)$$

- **1. 在 $\boldsymbol{\theta}^\star$ 处线性化得分：** $0 = S_n(\hat{\theta}) \approx S_n(\theta^\star) + S_n'(\theta^\star)(\hat{\theta} - \theta^\star)$。
- **2. 中心极限定理除以大数定律：** 由中心极限定理，$S_n(\theta^\star)/\sqrt{n} \xrightarrow{d} \mathcal{N}(0, I(\theta^\star))$；由大数定律，$-S_n'(\theta^\star)/n \xrightarrow{P} I(\theta^\star)$，得到方差 $I / I^2 = 1/I$。
:::

::: {.col .fig}
@fig:ch36-prob-asymptotic-norm
:::
:::
:::

::: {.slide title="柯西位置模型上的费舍尔计分（Fisher Scoring on the Cauchy Location Model）"}
[经验核验]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么普通牛顿法在柯西上失败：** 远离极小值时，观测到的柯西二阶导数 $\frac{2(1-u^2)}{(1+u^2)^2}$ 在 $\lvert u\rvert > 1$ 时变成负的，把牛顿步送上坡。
- **费舍尔计分：** 把观测曲率换成期望曲率 $nI = n/2 > 0$，得到稳定更新 $\theta \leftarrow \theta + \frac{2}{n}S_n(\theta)$。
- **$n = 100$ 时已经很接近：** 在 $4{,}000$ 个数据集上，$\sqrt{n}(\hat{\theta} - \theta^\star)$ 的直方图跟着 $\mathcal{N}(0, 1/I) = \mathcal{N}(0, 2)$（各次运行标准差 $\approx 1.40$–$1.47$，对照极限 $\sqrt{2} \approx 1.41$）。
:::

::: {.col .fig}
@!mdl-maximum-likelihood-estimator-theory-why-maximum-likelihood-works
:::
:::
:::

::: {.slide title="Cramér–Rao 下界与有效性（The Cramér–Rao Lower Bound and Efficiency）"}
[MLE 的最优性]{.kicker}

有没有无偏估计量（对一切 $\theta$ 有 $\mathbb{E}_\theta[\tilde{\theta}] = \theta$）能达到比 $\frac{1}{nI(\theta)}$ 更小的方差？在积分号下对 $\int \tilde{\theta}(X)\,P(X \mid \theta)\,dX = \theta$ 求导，并用 $\partial_\theta P = P\,S_n$，得到：

$$1 = \mathbb{E}_\theta\bigl[\tilde{\theta}\,S_n\bigr] = \operatorname{Cov}_\theta\bigl(\tilde{\theta},\, S_n\bigr) \le \sqrt{\operatorname{Var}(\tilde{\theta})\,\operatorname{Var}(S_n)} = \sqrt{\operatorname{Var}(\tilde{\theta})\cdot nI(\theta)}$$

两边平方就建立 **Cramér–Rao 界** $\operatorname{Var}(\tilde{\theta}) \ge \frac{1}{nI(\theta)}$，证明 MLE 是**渐近有效**的。在我们那 $4{,}000$ 个数据集上比较三个柯西位置估计量，确认了这个差距：

@!mdl-maximum-likelihood-the-cram-r-rao-bound
:::

::: {.slide title="经典 MLE 理论何时垮掉（When Classical MLE Theory Breaks Down）"}
[统计陷阱与误指定]{.kicker}

渐近正态性与 Cramér–Rao 界背后的每一条正则性条件，都可能在真实工作流里失败：

- **有限样本偏差与边界：** 高斯方差的 MLE 除以 $n$（$\mathbb{E}[\hat{\sigma}^2] = \frac{n-1}{n}\sigma^2$）；在线性可分的逻辑回归数据或 $\mathrm{HHH}$ 硬币抛掷上，NLL 的下确界坐在 $\pm\infty$ 或边界上。
- **依赖于参数的支撑：** 对 $\mathrm{Uniform}(0, \theta)$，$\hat{\theta} = \max_i x_i$ 以速率 $1/n$ 而不是 $1/\sqrt{n}$ 收敛，并且 $\frac{n+1}{n}\hat{\theta}$ 达到方差 $O(1/n^2)$，打败形式上的 Cramér–Rao 公式，因为在移动边界 $x = \theta$ 处，积分号下求导失败。
- **ReLU 网络里奇异的费舍尔矩阵：** 重标定 $(a_j, w_j) \mapsto (c a_j, w_j/c)$ 使 $a_j \mathrm{ReLU}(w_j x)$ 不变，在 $I(\boldsymbol{\theta})$ 里造出零特征值，因此 $I(\boldsymbol{\theta})^{-1}$ 不存在。
- **误指定与三明治协方差：** 当真实数据律（data law） $p_\star \notin \{p_{\boldsymbol{\theta}}\}$ 时，MLE 收敛到 KL 投影 $\boldsymbol{\theta}^\dagger$，但得分方差 $\mathbf{B} = \mathbb{E}[s\,s^\top]$ 不再等于期望曲率 $\mathbf{A} = -\mathbb{E}[\nabla^2 \log p]$，得到 **Huber–White 三明治协方差** $\sqrt{n}(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\dagger) \xrightarrow{d} \mathcal{N}(\mathbf{0}, \mathbf{A}^{-1}\mathbf{B}\mathbf{A}^{-1})$。
:::

::: {.slide title="小样本病态与 MAP 估计（Small-Sample Pathology and MAP Estimation）"}
[作为正则化项的先验]{.kicker}

::: {.cols .vc}
::: {.col}
$$\hat{\boldsymbol{\theta}}_{\mathrm{MAP}} = \mathop{\mathrm{argmin}}_{\boldsymbol{\theta}} \Bigl[-\sum_{i=1}^n \log p(x_i \mid \boldsymbol{\theta}) - \log p(\boldsymbol{\theta})\Bigr]$$

- **MLE 的零计数坍缩：** 在 $3$ 次正面（$\mathrm{HHH}$）上，$\hat{\theta}_{\mathrm{MLE}} = 3/3 = 1$，给未来第一次反面赋无穷大的 NLL（$-\log 0 = \infty$）。
- **MAP 正则化：** $\mathrm{Beta}(2,2)$ 先验加上 $1$ 次虚拟正面和 $1$ 次虚拟反面，把 $\hat{\theta}_{\mathrm{MAP}}$ 拉到 $4/5 = 0.80$（未来一次反面 $1.61$ 奈特）。
:::

::: {.col .fig}
@fig:ch36-prob-map-hhh
:::
:::
:::

::: {.slide title="高斯与拉普拉斯先验给出 L2 与 L1 惩罚（Gaussian and Laplace Priors Yield L2 and L1 Penalties）"}
[权重衰减与稀疏性]{.kicker}

::: {.cols .vc}
::: {.col}
- **高斯先验 $\to$ $L_2$ 权重衰减：** 各向同性（isotropic）先验 $\theta_j \sim \mathcal{N}(0, \tau^2)$ 加上 $-\log p(\boldsymbol{\theta}) = \frac{1}{2\tau^2}\|\boldsymbol{\theta}\|_2^2 + \mathrm{const}$。与高斯目标噪声 $\mathcal{N}(\hat{y}_i, \sigma^2)$ 合在一起，并按 $\sigma^2 / n$ 缩放：
  $$\frac{1}{n}\sum_{i=1}^n \frac{1}{2}(y_i - \hat{y}_i)^2 + \frac{\lambda}{2}\|\boldsymbol{\theta}\|_2^2, \quad \lambda = \frac{\sigma^2}{n\tau^2}$$
- **拉普拉斯先验 $\to$ $L_1$ 稀疏性：** $p(\boldsymbol{\theta}) \propto e^{-\|\boldsymbol{\theta}\|_1 / s}$ 加上 $\frac{1}{s}\|\boldsymbol{\theta}\|_1$，它在 $0$ 处的折点把小权重推到精确的零。
- **渐近淡出：** 当 $n \to \infty$ 或 $\tau \to \infty$ 时，$\lambda \to 0$，MAP 收敛回 MLE。
:::

::: {.col .fig}
@fig:mdl-prob-map-prior
:::
:::
:::

::: {.slide title="Beta 先验、伪计数与重参数化（Beta Priors, Pseudo-Counts, and Reparameterization）"}
[共轭先验与等变性]{.kicker}

把硬币似然 $\theta^{n_H}(1-\theta)^{n_T}$ 乘上共轭 $\mathrm{Beta}(a,b)$ 先验 $\propto \theta^{a-1}(1-\theta)^{b-1}$，得到 $\mathrm{Beta}(n_H + a,\, n_T + b)$ 后验 $\propto \theta^{n_H+a-1}(1-\theta)^{n_T+b-1}$：

$$\hat{\theta}_{\mathrm{MAP}} = \frac{n_H + a - 1}{n + a + b - 2} \qquad \text{vs.} \qquad \mathbb{E}[\theta \mid X] = \frac{n_H + a}{n + a + b}$$

- **加一平滑是后验均值：** 在平坦先验 $\mathrm{Beta}(1,1)$ 下，后验均值是拉普拉斯的继承规则 $\frac{n_H+1}{n+2}$，而平坦先验的 MAP 估计只是原始 MLE $\frac{n_H}{n}$（要达到 $\frac{n_H+1}{n+2}$ 需要 $\mathrm{Beta}(2,2)$）。
- **MAP 对重参数化并不不变：** 在换元 $\eta = g(\theta)$ 下，后验密度捡起雅可比因子 $\lvert d\theta / d\eta\rvert$。$\theta$ 里平坦的 $\mathrm{Beta}(1,1)$ 先验，在对数几率 $\eta = \log\frac{\theta}{1-\theta}$ 里变成逻辑密度 $e^{-\eta}/(1+e^{-\eta})^2$，把 $9/13$ 的 MAP 估计移到 $10/15 = 2/3$。
- **MLE 是等变的：** 因为似然没有雅可比因子，$g(\theta)$ 的 MLE 总是 $g(\hat{\theta}_{\mathrm{MLE}})$。
:::

::: {.slide title="概念检查：最大似然、费舍尔与 MAP（Concept Check: Maximum Likelihood, Fisher, and MAP）"}
[检查你的理解]{.kicker}

1. **由费舍尔曲率求样本量：** 一枚硬币在 $13$ 次抛掷里出现 $9$ 次正面（$\hat{\theta} \approx 0.69$）。要把 $95\%$ 置信区间 $\hat{\theta} \pm 1.96/\sqrt{nI(\hat{\theta})}$ 收到半宽 $\pm 0.05$，需要多少次抛掷？
2. **$\mathrm{HHH}$ 之后的三个估计量：** 对 $3$ 次抛掷里 $3$ 次正面，MLE、$\mathrm{Beta}(2,2)$ 下的 MAP 估计，以及 $\mathrm{Beta}(1,1)$ 下的后验均值各是什么？
3. **误指定的费舍尔信息：** 假设我们把泊松模型（$\operatorname{Var}(X) = \lambda$）拟合到过离散计数上，真实均值 $m = 4$，方差 $m + m^2/\alpha = 12$（$\alpha = 2$）。$(nI)^{-1}$ 以什么因子低估 $\operatorname{Var}(\hat{\lambda}_{\mathrm{MLE}})$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 令 $1.96\sqrt{0.69(0.31)/n} = 0.05$，得到 $n = \frac{1.96^2 \cdot 0.2139}{0.05^2} \approx 329$ 次抛掷——要把误差条收 $5\times$，大约需要 $25\times$ 的数据。
2. $\hat{\theta}_{\mathrm{MLE}} = 1$；$\hat{\theta}_{\mathrm{MAP}} = \frac{3+2-1}{3+2+2-2} = \frac{4}{5}$；以及 $\mathbb{E}[\theta \mid X] = \frac{3+1}{3+1+1} = \frac{4}{5}$（拉普拉斯的继承规则）。
3. 泊松 MLE 是 $\bar{X}$，真实方差为 $12/n$，而泊松费舍尔信息 $I = 1/\lambda$ 预言 $4/n$——以因子 $1 + m/\alpha = 3$ 低估真实方差（由三明治方差 $B/A^2$ 修正）。
:::
:::

::: {.slide title="小结：最大似然、费舍尔与 MAP（Summary: Maximum Likelihood, Fisher, and MAP）"}
[要点]{.kicker}

| 概念 | 数学公式 | 统计学与深度学习中的角色 |
| :--- | :--- | :--- |
| **负对数似然** | $\ell(\boldsymbol{\theta}) = -\sum_{i=1}^n \log p(x_i \mid \boldsymbol{\theta})$ | 防止下溢；把乘积变成可加的小批量损失 |
| **熵–KL 分解** | $\frac{1}{n}\ell(\boldsymbol{\theta}) = H(\hat{p}_{\mathrm{data}}) + D_{\mathrm{KL}}(\hat{p}_{\mathrm{data}} \,\|\, p_{\boldsymbol{\theta}})$ | MLE 在数据熵下限之上最小化前向 KL 散度 |
| **噪声 $\to$ 训练损失** | $\mathcal{N}(\hat{y}, \sigma^2) \to \mathrm{MSE}$；$\mathrm{Laplace}(\hat{y}, s) \to \mathrm{MAE}$ | 损失函数的选择编码关于目标残差尾部的一项假设 |
| **得分与费舍尔信息** | $I(\boldsymbol{\theta}) = \operatorname{Var}[s] = -\mathbb{E}[\nabla^2 \log p(x \mid \boldsymbol{\theta})]$ | 把梯度起伏连到损失碗的期望曲率 |
| **渐近正态性与 CRLB** | $\sqrt{n}(\hat{\boldsymbol{\theta}} - \boldsymbol{\theta}^\star) \xrightarrow{d} \mathcal{N}\bigl(\mathbf{0}, I(\boldsymbol{\theta}^\star)^{-1}\bigr)$ | 当 $n \to \infty$ 时 MLE 达到 Cramér–Rao 方差下界 |
| **MAP 估计** | $\operatorname{argmin}_{\boldsymbol{\theta}} [\ell(\boldsymbol{\theta}) - \log p(\boldsymbol{\theta})]$ | 高斯先验给出 $L_2$ 权重衰减（$\lambda = \frac{\sigma^2}{n\tau^2}$）；Beta 加上伪计数 |
:::
