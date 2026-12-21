# 分布（Distributions）
:label:`sec_mdl-distributions`

在 :numref:`sec_mdl-random_variables` 与 :numref:`sec_mdl-joint-distributions` 里，我们为随机量建立了一套通用语言：概率质量函数（probability mass function）、密度（density）、期望（expectation）与方差（variance）。深度学习（deep learning）里每一个预测模型都说这门语言，无论它是否明说。一个二分类器（binary classifier）输出单独一个数，即标签（label）为 $1$ 的概率（probability）。一个语言模型（language model）为词表（vocabulary）里的每一个词元（token）输出一个概率，并约束它们之和为一。一个回归（regression）网络预测一个实数，并通过最小化平方误差（squared error）来训练。每一种情形里，模型都在暗中为它的标签选择一份概率分布（probability distribution），而这一选择就固定了它所最小化的损失函数（loss function）。这些分布是什么，它们从哪里来，我们又如何计算它们的均值（mean）与方差？

出人意料的是，单独一次抛硬币几乎就能带我们走完整个答案。假设一枚硬币在 $13$ 次抛掷中有 $9$ 次正面朝上。若硬币是公平的，这个结果有多不寻常？回答这个问题需要反复抛掷中正面次数的分布，而这恰好就是支配一个分类器（classifier）答对多少个测试样本的同一份分布。我们很快会看到，看到 $9$ 次正面的概率大约是 $9\%$。

本节的中心想法是：一小把基本分布全都从那一次抛硬币长出来。在固定次数的抛掷里计数正面，给出二项分布（binomial distribution）。取许多次各自很少出现正面的抛掷，引出泊松分布（Poisson distribution），而等到下一个稀有事件的等待时间给出指数分布（exponential distribution）。把许多次普通抛掷加起来再重新缩放，产生高斯分布（Gaussian）。因为每一份分布都由更简单的部件建成，它的均值与方差直接从构造得出，每一次都靠一段短而揭示本质的论证。

选择正确的分布并不只是记号问题。例如，一个方差过小的计数模型，会让由它算出的每一根误差条（error bar）都虚假地狭窄。本节有三个结果远远超出本节本身：泊松极限及其等待时间、中心极限定理（central limit theorem），以及高斯向量的条件化（conditioning）公式。相比之下，离散均匀分布（discrete uniform distribution）、伽马分布（Gamma distribution）与拉普拉斯分布（Laplace distribution）初读时可以略过。

:numref:`fig_mdl-prob-family-tree` 画出我们将要研究的分布如何彼此构造出来。

![本节的每一份分布都从单独一次抛硬币长出来。实线箭头构造一份新分布（通过求和、等待时间、随机符号、坐标向量，或相等概率），而虚线箭头在试验次数或点数增长时取极限。泊松分布与指数分布描述同一条事件流，分别在窗口里计数、并在到达之间计时。](../img/mdl-prob-family-tree.svg)
:label:`fig_mdl-prob-family-tree`

```{.python .input #distributions-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #distributions-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #distributions-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #distributions-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 离散分布（Discrete Distributions）

一个离散随机变量（random variable）在可数集上取值，例如 $\{0,1\}$ 或 $\{0,1,2,\dots\}$。它的分布由一份概率质量函数（probability mass function, pmf） $P(X=k)\ge0$ 指定，并满足 $\sum_k P(X=k)=1$。它的均值是 $\mathbb{E}[X]=\sum_k k\,P(X=k)$，方差是 $\textrm{Var}(X)=\mathbb{E}[X^2]-\mathbb{E}[X]^2$。
:numref:`fig_mdl-prob-discrete-pmfs` 预览我们将在这一部分遇到的离散分布，并在我们的贯穿例子上求值。

![贯穿例子上的四份概率质量函数。伯努利$(9/13)$：一次与观测到的正面频率相匹配的抛硬币。二项$(13,\frac{1}{2})$：$13$ 次公平抛掷中的正面次数，橙色茎突出 $P(X=9)=715/8192\approx0.087$。泊松$(4)$：平均速率为每分钟四次的服务器请求。由 logit $(2, 1, 0.1, -1)$ 产生的四个类别上的类别分布，对照均匀概率 $1/4$ 画出。二项分布与泊松分布在各自均值附近达到峰值（$6.5$ 与 $4$）并共用一条竖直尺度；结果较少的两个面板共用另一条。](../img/mdl-prob-discrete-pmfs.svg)
:label:`fig_mdl-prob-discrete-pmfs`

### 伯努利分布（Bernoulli）

最简单的随机量只有两个结果：硬币正面或反面朝上，用户点击广告或忽略它，分类器把一个样本答对或答错。单独一个数就完整描述这次实验：我们标为 $1$ 的那个结果的概率 $p$。

一个*伯努利*（Bernoulli）随机变量 $X\sim\mathrm{Bernoulli}(p)$ 以概率 $p$ 取值 $1$，以概率 $1-p$ 取值 $0$，其中 $0\le p\le1$。两种情形干净地合成一个公式：

$$
P(X=x) = p^{x}(1-p)^{1-x}, \qquad x\in\{0,1\}.
$$
:eqlabel:`eq_mdl-bernoulli_pmf`

这里指数充当开关：当 $x=1$ 时公式化成 $p$，当 $x=0$ 时化成 $1-p$。

矩（moment）容易计算（如 :numref:`sec_prob`）。均值不过是 $\mathbb{E}[X]=1\cdot p + 0\cdot(1-p)=p$。因为 $X$ 只取值 $0$ 与 $1$，我们有 $X^2=X$，因此同样有 $\mathbb{E}[X^2]=p$。于是方差是 $\textrm{Var}(X)=p-p^2=p(1-p)$，即两个结果概率之积。当结果确定时它消失（$p=0$ 或 $p=1$），并在公平硬币（$p=\tfrac12$）处达到最大值 $\tfrac14$。

在深度学习里，一个二分类器输出标签 $y$ 等于 $1$ 的概率的一个估计 $\hat p$。由 :eqref:`eq_mdl-bernoulli_pmf`，它赋给观测标签的负对数概率是 $-\log P(y)=-y\log\hat p-(1-y)\log(1-\hat p)$，这就是*二元交叉熵*（binary cross-entropy）损失。因此，用二元交叉熵训练分类器，等价于给每一个标签拟合一份伯努利分布。

下文会出现两枚不同的硬币，把它们分开是值得的。我们的开篇问题问的是一枚公平硬币，$p=\tfrac12$。相比之下，概率匹配我们观测数据的那枚硬币有 $p=9/13\approx0.69$，而它的一次抛掷具有方差 $\tfrac{9}{13}\cdot\tfrac{4}{13}\approx0.21$。

### 二项分布（Binomial）

回到我们的开篇谜题，我们想知道 $13$ 次公平抛掷中正面次数的分布，特别是看到 $9$ 次有多可能。

让我们从最小的非平凡情形开始，两次抛掷。四个可能结果是 TT、HT、TH 与 HH，给出

$$
P(X=0)=(1-p)^2,\qquad P(X=1)=2p(1-p),\qquad P(X=2)=p^2 .
$$

$P(X=1)$ 里的因子 $2$ 计数把一次正面与一次反面排开的两种方式，而由二项展开，三个概率之和为 $(p+1-p)^2=1$。

一般地，$n$ 次抛掷中的正面次数是 $n$ 个指示变量（indicator）之和，每次抛掷一个。若抛掷 $X_1,\dots,X_n$ 独立，并且各自服从具有同一个 $p$ 的 $\mathrm{Bernoulli}(p)$，则它们的和服从*二项*分布：

$$
X = \sum_{i=1}^{n} X_i \sim \mathrm{Binomial}(n,p).
$$
:eqlabel:`eq_mdl-binomial_sum`

从 $n$ 次抛掷里选出哪 $k$ 次落到正面，有 $\binom nk$ 种方式，而由独立性，每一种具体顺序的概率是 $p^k(1-p)^{n-k}$。把顺序的个数乘以任何一种顺序的概率，就得到二项概率质量函数：

$$
P(X=k) = \binom{n}{k}\,p^k(1-p)^{n-k}, \qquad k=0,1,\dots,n.
$$
:eqlabel:`eq_mdl-binomial_pmf`

对 $n=2$，这再现上面的三个概率。对我们的公平硬币，$13$ 次抛掷中 $9$ 次正面可以出现在 $\binom{13}{9}=715$ 种不同顺序里，每一种的概率是 $2^{-13}=1/8192$，因此

$$
P(X=9) = \frac{715}{8192} \approx 0.087 .
$$

看到 $9$ 次正面*或更多*的概率是 $(715+286+78+13+1)/8192$，等于 $1093/8192\approx0.133$。$13.3\%$ 的尾概率是否足以怀疑硬币的公平性，是一个统计学（statistics）问题，我们暂且放下。

**均值与方差。** 直接从概率质量函数计算 $\sum_k k\,P(X=k)$ 会很繁琐。相反，和表示 :eqref:`eq_mdl-binomial_sum` 用一行就给出两个矩。因为期望对任何一组随机变量都是线性的，无论它们是否相依，

$$
\mathbb{E}[X] = \sum_{i=1}^n \mathbb{E}[X_i] = np .
$$

对方差，回忆 :numref:`sec_mdl-joint-distributions`：独立变量的协方差（covariance）为零，因此*独立*变量之和的方差是它们方差之和：

$$
\textrm{Var}(X) = \sum_{i=1}^n \textrm{Var}(X_i) = np(1-p).
$$

于是 $n$ 次独立抛掷具有单次抛掷 $n$ 倍的均值与 $n$ 倍的方差。对 $13$ 次公平抛掷，均值是 $6.5$，方差是 $3.25$，标准差（standard deviation）是 $\sqrt{3.25}\approx1.80$。看到 $9$ 次正面，把我们放在均值之上 $(9-6.5)/1.80\approx1.4$ 个标准差处。

注意两个矩公式依赖不同的假设，这一区分容易被忽略。均值 $np$ 即便抛掷相依也成立，并且若第 $i$ 次抛掷有自己的概率 $p_i$，均值就简单地变成 $\sum_i p_i$。然而方差公式关键地需要独立性。若我们的 $13$ 次“抛掷”实际上是把单独一次公平抛掷复制 $13$ 次，$X$ 就只会取值 $0$ 或 $13$，而它的方差会是 $13^2\cdot\tfrac14=42.25$，比 $np(1-p)$ 大十三倍。

**相继比。** 直接求值 :eqref:`eq_mdl-binomial_pmf` 涉及阶乘，当 $n$ 很大时它们很快溢出。幸运的是，我们可以通过观察相邻概率之比来计算整份概率质量函数，而不用单独一个阶乘，那里所有阶乘都约掉：

$$
\frac{\binom{n}{k+1}}{\binom nk}
= \frac{k!\,(n-k)!}{(k+1)!\,(n-k-1)!} = \frac{n-k}{k+1},
\qquad\text{so}\qquad
\frac{P(X=k+1)}{P(X=k)} = \frac{n-k}{k+1}\cdot\frac{p}{1-p}.
$$

这个比有直接的组合意义。从一个有 $k$ 次正面的集合出发，我们可以挑出剩下 $n-k$ 次反面中的任何一次并把它翻成正面；每一个所得的 $k+1$ 次正面的集合都以 $k+1$ 种方式到达，而因子 $p/(1-p)$ 把一次反面的概率换成一次正面的概率。从 $P(X=0)=(1-p)^n$ 出发，反复乘以这个比，就生成整份概率质量函数。此外，当 $k+1<(n+1)p$ 时这个比超过 $1$，此后降到 $1$ 以下，从而证明二项概率质量函数平滑地升到均值附近的单独一个峰，然后下降。

这条递推只需三行 Python。我们把它包装成一个可复用函数，因为下面我们会把泊松极限与高斯钟形都拿来与它比较。

```{.python .input #distributions-binomial}
def binomial_pmf(n, p, kmax):
    """P(X=k) for k = 0..kmax, built from P(X=0) by the successive ratio."""
    pmf = [(1 - p) ** n]
    for k in range(kmax):
        pmf.append(pmf[-1] * max(n - k, 0) / (k + 1) * p / (1 - p))
    return np.array(pmf)

n, p = 13, 0.5
pmf = binomial_pmf(n, p, n)
print(f'P(X=9): by the ratio {pmf[9]:.4f}, by counting {math.comb(13, 9) / 2**13:.4f}')
print(f'P(X>=9) = {pmf[9:].sum():.4f}')
print(f'mean np = {n * p}, variance np(1-p) = {n * p * (1 - p)}')
```

如所预期，比递推再现 $715/8192\approx0.0873$ 以及尾概率 $0.1334$。

### 泊松分布（Poisson）

许多现实世界的计数没有自然的上限 $n$。假设一台网络服务器以平均速率 $\lambda=4$ 每分钟接收请求，对可能到达多少次没有固定上限。完全寂静的一分钟，或突然爆发 $10$ 次或更多请求，有多可能？

要把这与我们的抛硬币机制连起来，想象把这一分钟分成 $n$ 个微小的子区间。我们的模型作出两条简化假设：每个子区间短到两个请求从不落在同一切片里，并且这些切片充当具有相等到达概率 $4/n$ 的独立试验。在这些假设下，一分钟里的总计数服从 $\mathrm{Binomial}(n,4/n)$。对每一个 $n$，它的均值都是 $n\cdot\tfrac4n=4$，而它的方差 $4(1-\tfrac4n)$ 稳步爬向 $4$。寂静一分钟的概率是 $(1-\tfrac4n)^n$，在 $n=20$ 时等于 $0.0115$，在 $n=100$ 时等于 $0.0169$，在 $n=1000$ 时等于 $0.0182$，收敛到 $e^{-4}\approx0.0183$。随着切片变得更细，概率安定下来，指向一份干净的极限分布。

**极限的推导。** 对固定计数 $k$，当 $n\to\infty$ 时考虑 $\mathrm{Binomial}(n,\lambda/n)$。改写二项概率质量函数露出四个因子，其中三个有初等极限：

$$
\begin{aligned}
\binom{n}{k}\Bigl(\frac\lambda n\Bigr)^k\Bigl(1-\frac\lambda n\Bigr)^{n-k}
&= \underbrace{\frac{n(n-1)\cdots(n-k+1)}{n^k}}_{\to\,1}
  \cdot \frac{\lambda^k}{k!} \\
&\quad\cdot \underbrace{\Bigl(1-\frac\lambda n\Bigr)^{n}}_{\to\,e^{-\lambda}}
  \cdot \underbrace{\Bigl(1-\frac\lambda n\Bigr)^{-k}}_{\to\,1} .
\end{aligned}
$$

第一个因子是 $k$ 个各自趋近 $1$ 的分数之积；第三个是定义指数函数的经典极限 $(1-\lambda/n)^n\to e^{-\lambda}$；最后一个趋近 $1$，因为 $k$ 保持固定。同一论证对任何满足 $np_n\to\lambda$ 的成功概率序列 $p_n$ 都有效，因为 $(1-p_n)^n\to e^{-\lambda}$ 仍然成立。这一结果称为*稀有事件定律*（law of rare events），而幸存下来的因子给出速率 $\lambda>0$ 的*泊松*概率质量函数：

$$
P(X=k) = \frac{\lambda^k e^{-\lambda}}{k!}, \qquad k=0,1,2,\dots
$$
:eqlabel:`eq_mdl-poisson_pmf`

我们写 $X\sim\mathrm{Poisson}(\lambda)$。每当一个计数来自许多独立机会、每一个单独都不太可能、并且期望总数固定为 $\lambda$ 时，泊松分布就出现。由泰勒级数（Taylor series） $\sum_{k\ge0}\lambda^k/k!=e^{\lambda}$，它的概率立刻加起来等于一。

**均值与方差。** 我们可以直接从概率质量函数读出两个矩。在 $\mathbb{E}[X]$ 的和里，$k=0$ 项消失，因子 $k$ 与 $k!$ 约掉，并把指标平移到 $j=k-1$ 后，留下一个泊松变量的总概率：

$$
\mathbb{E}[X] = \sum_{k\ge1} k\,\frac{e^{-\lambda}\lambda^k}{k!}
= \lambda\sum_{k\ge1}\frac{e^{-\lambda}\lambda^{k-1}}{(k-1)!}
= \lambda\sum_{j\ge0}\frac{e^{-\lambda}\lambda^{j}}{j!} = \lambda .
$$

把完全相同的技巧用到 $k(k-1)$ 上，得到 $\mathbb{E}[X(X-1)]=\lambda^2$，由此方差随之而来：

$$
\textrm{Var}(X) = \mathbb{E}[X(X-1)] + \mathbb{E}[X] - \mathbb{E}[X]^2
= \lambda^2+\lambda-\lambda^2 = \lambda .
$$

泊松分布的一个定义性标志是它的均值与方差相等。对我们的网络服务器，$P(X=0)=e^{-4}\approx0.018$，$P(X=4)=\tfrac{4^4}{4!}e^{-4}\approx0.195$，以及 $P(X\ge10)\approx0.008$：寂静的一分钟大约每小时发生一次，而十次或更多请求的爆发大约每两小时发生一次。均值与方差的这一相等也是一个尖锐的诊断。若许多分钟上观测到的请求计数显示出比它们的均值大好几倍的方差，那么我们的建模假设至少有一条已经垮掉（或许流量在这一小时里波动，或请求触发级联的后续请求），而来自泊松模型的误差条会危险地狭窄。标准补救——让泊松速率本身随机——在练习 :exref:`ex_mdl-distributions-gamma-poisson-mixture` 里探讨。

**泊松过程。** 把我们的切片图景以单位时间速率 $\lambda$ 延伸到整条时间轴，就得到连续时间里事件到达的一个模型。任何长度为 $t$ 的窗口包含 $nt$ 个切片，因此它的事件计数是 $\mathrm{Binomial}(nt,\lambda/n)$，它收敛到 $\mathrm{Poisson}(\lambda t)$。互不重叠的窗口从不相交的切片抽取，使它们的计数独立。这条连续时间的事件流就是速率 $\lambda$ 的*泊松过程*（Poisson process）。在下一部分，我们将看到它的事件之间的等待时间服从指数分布。

与二项分布一样，泊松概率质量函数服从一条简单的相继比，$P(X=k+1)/P(X=k)=\lambda/(k+1)$。让我们用它计算我们的服务器概率，并对照 $100{,}000$ 个模拟分钟核对矩。

```{.python .input #distributions-poisson}
rng = np.random.default_rng()

def poisson_pmf(lam, kmax):
    """P(X=k) for k = 0..kmax, built from P(X=0) = e^-lam by the ratio lam/(k+1)."""
    pmf = [math.exp(-lam)]
    for k in range(kmax):
        pmf.append(pmf[-1] * lam / (k + 1))
    return np.array(pmf)

pmf = poisson_pmf(4.0, 60)
print(f'P(0) = {pmf[0]:.3f}, P(4) = {pmf[4]:.3f}, P(X>=10) = {pmf[10:].sum():.3f}')
counts = rng.poisson(4.0, 100000)
print(f'100,000 simulated minutes: mean {counts.mean():.2f}, '
      f'variance {counts.var(ddof=1):.2f}')
```

模拟计数的均值与方差都在 $4$ 附近。

**从二项到泊松的极限。** $\mathrm{Binomial}(n,4/n)$ 收敛到 $\mathrm{Poisson}(4)$ 有多快？让我们把它们的概率质量函数叠在一起，并用*全变差距离*（total-variation distance） $\tfrac12\sum_k|P_{\mathrm{Bin}}(k)-P_{\mathrm{Poi}}(k)|$ 度量差异，它等于两份分布赋给任何事件的概率之间的最大差。

```{.python .input #distributions-binomial-to-poisson}
ns, ks = (5, 20, 100), np.arange(15)
d2l.plot(ks, [binomial_pmf(n, 4 / n, 14) for n in ns] + [poisson_pmf(4.0, 14)],
         xlabel='k', ylabel='P(X=k)', fmts=('o-', 's--', '^-.', 'k*:'),
         legend=[f'Binomial({n}, 4/{n})' for n in ns] + ['Poisson(4)'],
         figsize=(5, 3))
for n in (20, 100, 1000):
    tv = 0.5 * np.abs(binomial_pmf(n, 4 / n, 60) - poisson_pmf(4.0, 60)).sum()
    print(f'n = {n:4d}: total-variation distance {tv:.3f}')
```

在 $n=5$ 时，二项分布不能超过五次请求，并且它的峰明显过高。到 $n=100$ 时，两份概率质量函数在视觉上无法区分。全变差距离从 $n=20$ 时的 $0.056$ 降到 $n=100$ 时的 $0.010$，再到 $n=1000$ 时的 $0.001$，大致按 $1/n$ 成比例缩小。

### 类别分布与多项分布（Categorical and Multinomial）

一个有 $K$ 个类别（class）的分类器，或一个从词表预测下一个词元的语言模型，要在多于两个结果之间选择。类别分布不过是一枚 $K$ 面硬币。

一个*类别*（categorical）随机变量在 $\{1,\dots,K\}$ 上取值，概率由向量 $\mathbf p=(p_1,\dots,p_K)$ 指定，其中 $p_k\ge0$ 且 $\sum_k p_k=1$：

$$
P(X=k) = p_k .
$$
:eqlabel:`eq_mdl-categorical_pmf`

当 $K=2$ 时，这化成伯努利分布。在神经网络（neural network）里，我们很少直接预测概率；相反，网络输出无约束的实值得分 $z_1,\dots,z_K$，称为 *logit*，并通过 *softmax* 函数把它们转换成一份类别分布：

$$
p_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}} .
$$
:eqlabel:`eq_mdl-softmax`

取指数保证每一个条目为正，再除以和确保它们加起来等于一。例如，logit $\mathbf z=(2,1,0.1,-1)$ 产生 $\mathbf p\approx(0.638,0.235,0.095,0.032)$。把真实类别写成独热（one-hot）向量 $\mathbf y$，赋给观测标签的负对数概率是 $-\log p_y=-\sum_k y_k\log p_k$，这就是 :numref:`subsec_softmax-regression-loss-func` 的 *softmax 交叉熵*（softmax cross-entropy）损失。正如二元交叉熵拟合一份伯努利分布，softmax 交叉熵给每一个标签拟合一份类别分布。

**离散均匀分布。** 最简单的类别分布给每一个结果相同的概率。在 $\{1,\dots,n\}$ 上取 $p_k=1/n$，这就是*离散均匀*分布 $\mathrm{Unif}\{1,\dots,n\}$：一枚公平骰子，或一个均匀随机抽出的指标。它的均值与方差由标准求和 $\sum_{i=1}^n i=\tfrac{n(n+1)}2$ 与 $\sum_{i=1}^n i^2=\tfrac{n(n+1)(2n+1)}6$ 得出：

$$
\begin{aligned}
\mathbb{E}[X] &= \frac1n\sum_{i=1}^n i = \frac{n+1}{2}, \\
\textrm{Var}(X) &= \frac{(n+1)(2n+1)}{6} - \frac{(n+1)^2}{4} \\
&= \frac{(n+1)\bigl(2(2n+1)-3(n+1)\bigr)}{12} = \frac{n^2-1}{12}.
\end{aligned}
$$

均值正好坐在中点，而方差像 $n^2$ 那样增长，因为结果跨越长度为 $n-1$ 的范围。对一枚公平的六面骰子，均值是 $3.5$，方差是 $35/12\approx2.92$。

**多项分布。** 正如把一次伯努利试验重复 $n$ 次得到二项分布，从一份类别分布抽取 $n$ 个独立样本并清点每个类别出现多少次，得到*多项*分布。计数向量 $\mathbf x=(x_1,\dots,x_K)$，受 $\sum_k x_k=n$ 约束，具有概率质量函数

$$
P(\mathbf x) = \frac{n!}{x_1!\cdots x_K!}\,\prod_{k=1}^{K} p_k^{x_k}.
$$
:eqlabel:`eq_mdl-multinomial_pmf`

与二项分布一样，前面的多项系数计数产生计数 $\mathbf x$ 的 $n$ 次抽取的顺序个数，而乘积给出任何单独一种顺序的概率。对 $K=2$，系数化成 $\binom{n}{x_1}$，我们恢复二项分布（$13!/(9!\,4!)=715$）。单独看任何一个类别 $k$，每次抽取要么落入类别 $k$ 要么不落入，因此 $x_k\sim\mathrm{Binomial}(n,p_k)$，并且 $\mathbb{E}[x_k]=np_k$、$\textrm{Var}(x_k)=np_k(1-p_k)$。在所有类别联合起来看，计数向量具有均值 $n\mathbf p$ 与协方差矩阵（covariance matrix） $n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$，在练习 :exref:`ex_mdl-distributions-multinomial-covariance` 里导出。注意每一个非对角元都是负的：因为抽取总数 $n$ 固定，一个类别里多出来的计数必须以其他类别为代价。当 $n=1$ 时，计数向量不过是单独一次类别抽取的独热编码。

让我们为我们的示例 logit 计算 softmax 概率，并从所得类别分布抽取 $10{,}000$ 个样本，以核对经验频率。

```{.python .input #distributions-categorical}
z = np.array([2.0, 1.0, 0.1, -1.0])          # logits for K = 4 classes
p_cat = np.exp(z) / np.exp(z).sum()           # softmax
draws = rng.choice(4, size=10000, p=p_cat)
print('softmax p   =', p_cat.round(3))
print('frequencies =', (np.bincount(draws, minlength=4) / 10000).round(3))
```

经验频率与 $\mathbf p$ 相符到大约一个百分点以内。

## 连续分布（Continuous Distributions）

一个连续随机变量由一份概率密度函数（probability density function） $p(x)\ge0$ 描述，并满足 $\int p(x)\,dx=1$。概率是密度曲线下方的面积，而期望与方差是积分（integral），如 :numref:`sec_mdl-random_variables`。我们从指数分布开始，因为泊松过程已经把它交到我们手里。

### 指数分布（Exponential）

让我们回到网络服务器。泊松分布告诉我们一分钟里到达多少请求。一位配置超时的工程师，对同一条流量问一个密切相关的问题：等到下一个请求到达，我们要等多久？

值得注意的是，两个问题共享一个答案。等待下一个请求超过一分钟，与在那一分钟里观测到零次请求，是完全相同的事件，因此 $P(\text{wait}>1)=P(N=0)=e^{-4}\approx0.018$，即我们已经算过的泊松概率。:numref:`fig_mdl-prob-poisson-timeline` 说明两份分布如何描述单独一条事件流。

![以平均每分钟四次到达的一条请求流，从两种方式观看。(a) 三分钟上的事件时刻：单位窗口分别包含 $N = 4$、$2$ 与 $5$ 次请求，而 $T_1$、$T_2$ 与 $T_3$ 是前三个等待时间。(b) 一分钟里的请求次数服从泊松$(4)$，因此寂静一分钟的概率是 $e^{-4}\approx0.018$。(c) 一次等待超过 $t$ 分钟的概率是 $e^{-4t}$，在对数轴上是一条直线；等待超过一分钟与看到寂静一分钟是同一事件。](../img/mdl-prob-poisson-timeline.svg)
:label:`fig_mdl-prob-poisson-timeline`

完全相同的推理适用于任何时长 $t\ge0$。在速率 $\lambda$ 的泊松过程里，从时刻 $0$ 到第一个事件的等待时间 $T$ 超过 $t$，当且仅当区间 $[0,t]$ 包含零个事件。由于 $[0,t]$ 里的计数服从 $\mathrm{Poisson}(\lambda t)$，我们得到

$$
P(T>t) = P\bigl(N(t)=0\bigr) = e^{-\lambda t}, \qquad t\ge0 .
$$

因此累积分布函数（cumulative distribution function）是 $F(t)=1-e^{-\lambda t}$，对它求导给出速率 $\lambda>0$ 的*指数*分布的密度：

$$
p(t) = \lambda e^{-\lambda t}\quad (t\ge0),
\qquad
p(t) = 0\quad (t<0),
\qquad
F(t) = 1 - e^{-\lambda t},
\qquad T\sim\mathrm{Exp}(\lambda).
$$
:eqlabel:`eq_mdl-exponential_pdf`

换句话说，密度度量空窗口的概率衰减的速率。因为泊松过程在任何一次到达之后的未来切片都是新鲜的独立试验，每个事件之后的等待时间具有相同分布：相邻到达之间的间隔是独立的 $\mathrm{Exp}(\lambda)$ 随机变量。

**均值与方差。** 两次快速的分部积分（integration by parts）给出矩。利用 $\int_0^\infty u\,e^{-u}\,du=[-ue^{-u}]_0^\infty+\int_0^\infty e^{-u}\,du=1$ 与 $\int_0^\infty u^2e^{-u}\,du=[-u^2e^{-u}]_0^\infty+2\int_0^\infty u\,e^{-u}\,du=2$，代入 $u=\lambda t$ 得到

$$
\mathbb{E}[T] = \int_0^\infty t\,\lambda e^{-\lambda t}\,dt = \frac1\lambda,
\qquad
\mathbb{E}[T^2] = \frac{2}{\lambda^2},
\qquad
\textrm{Var}(T) = \frac{2}{\lambda^2}-\frac1{\lambda^2} = \frac1{\lambda^2}.
$$

正如直觉所要求的，更高的到达速率意味着更短的等待。在每分钟四次请求时，平均等待是 $\tfrac14$ 分钟，即 $15$ 秒。中位数（median） $m$ 求解 $F(m)=\tfrac12$，给出 $m=\log2/\lambda\approx10.4$ 秒：尽管均值是 $15$，全部等待里有一半持续不到大约 $10$ 秒。因为密度在 $t=0$ 处达到峰值，并拖出一条长的右尾，均值被拉到远高于中位数。

**无记忆性。** 假设你已经等了 $s$ 分钟而没有看到请求。你还得再等至少 $t$ 分钟的概率是什么？

$$
P(T>s+t \mid T>s)
= \frac{P(T>s+t)}{P(T>s)}
= \frac{e^{-\lambda(s+t)}}{e^{-\lambda s}}
= e^{-\lambda t}
= P(T>t).
$$

已经花掉的等待时间完全不告诉你关于剩余等待的任何事。在 $(0,\infty)$ 上的所有连续分布之中，指数分布是唯一具有这一*无记忆*（memoryless）性质的，如练习 :exref:`ex_mdl-distributions-memoryless-converse` 所证明。无记忆性也标出模型适用之处的边界。一只灯丝随使用而磨损的灯泡，越老就越可能在下一小时里失效，因此它的寿命不是指数的。

**伽马分布。** 若我们问直到第 $k$ 次请求到达的时间 $T_k$ 呢？由于 $T_k$ 是 $k$ 次独立指数等待之和，期望的线性与独立性立刻给出它的均值 $k/\lambda$ 与方差 $k/\lambda^2$。它的密度也直接从泊松过程掉出来：第 $k$ 次到达发生在时刻 $t$ 之后，当且仅当 $[0,t]$ 里至多发生 $k-1$ 个事件，因此

$$
P(T_k>t) = P\bigl(N(t)\le k-1\bigr) = \sum_{j=0}^{k-1} e^{-\lambda t}\frac{(\lambda t)^j}{j!}.
$$

当我们关于 $t$ 对第 $j$ 项求导时，乘积法则（product rule）产生 $-\lambda e^{-\lambda t}\frac{(\lambda t)^j}{j!}+\lambda e^{-\lambda t}\frac{(\lambda t)^{j-1}}{(j-1)!}$。注意第二块如何约掉前一项的第一块。整个和望远镜式相消，只留下最后一项（$j=k-1$）的第一块：

$$
p(t) = -\frac{d}{dt}P(T_k>t) = \frac{\lambda^k\,t^{k-1}e^{-\lambda t}}{(k-1)!},
\qquad t>0 .
$$

对 $k=1$，我们恢复指数密度。要把这个家族延伸到整数 $k$ 之外，我们把 $(k-1)!$ 换成*伽马函数*（Gamma function） $\Gamma(z)=\int_0^\infty u^{z-1}e^{-u}\,du$，对 $z>0$。分部积分表明 $\Gamma(z+1)=z\,\Gamma(z)$，又因为 $\Gamma(1)=1$，对每一个非负整数 $n$ 我们有 $\Gamma(n+1)=n!$。这定义了形状 $\alpha>0$、速率 $\beta>0$ 的*伽马分布*：

$$
p(t) = \frac{\beta^{\alpha}\,t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)},
\qquad t>0,
\qquad T\sim\mathrm{Gamma}(\alpha,\beta).
$$
:eqlabel:`eq_mdl-gamma_pdf`

代入 $u=\beta t$ 把 $p(t)$ 的积分化成 $\Gamma(\alpha)/\Gamma(\alpha)=1$，而同一代入给出 $\mathbb{E}[T]=\Gamma(\alpha+1)/(\beta\,\Gamma(\alpha))=\alpha/\beta$ 与 $\textrm{Var}(T)=\alpha/\beta^2$。当 $\alpha=k$ 且 $\beta=\lambda$ 时，这些与第 $k$ 次等待时间的矩相符。对我们的网络服务器，第 $4$ 次请求平均在 $1$ 分钟之后到达，标准差为 $0.5$ 分钟，并且 $P(T_4>1)=P(N(1)\le3)\approx0.43$：在 $43\%$ 的分钟里，到达的请求少于四次，即便四次是平均值。

**采样。** 回忆 :numref:`sec_mdl-random_variables`：逆变换（inverse-transform）方法把一次均匀抽取 $U$ 转换成来自任何具有可逆累积分布函数 $F$ 的连续分布的样本，办法是计算 $X=F^{-1}(U)$。对指数分布，$F^{-1}(q)=-\log(1-q)/\lambda$，因此 $T=-\log(1-U)/\lambda$。尽管 $1-U$ 与 $U$ 具有相同分布，写下 $1-U$ 在实践中要紧：随机数生成器返回 $[0,1)$ 里的值，那里 $U=0$ 可以发生，而 $-\log U$ 会溢出到无穷。

若我们在泊松过程与指数分布之间的联系是严密的，我们就应当能够把构造倒过来跑：生成独立的指数间隔，把它们累积成到达时刻，并恢复每分钟的泊松计数。让我们用速率 $4$ 的 $60{,}000$ 个间隔检验这一点，并检查前 $10{,}000$ 分钟。

```{.python .input #distributions-exponential}
lam = 4.0                                       # requests per minute
gaps = -np.log(1 - rng.random(60000)) / lam     # inverse transform: Exp(lam)
times = np.cumsum(gaps)                         # event times, about 15,000 min
counts = np.bincount(times[times < 10000].astype(int), minlength=10000)
print(f'requests per minute: mean {counts.mean():.2f}, variance {counts.var(ddof=1):.2f}')
print(f'silent minutes {np.mean(counts == 0):.4f},   waits over 1 min '
      f'{np.mean(gaps > 1):.4f},   e^-4 = {math.exp(-4):.4f}')
print(f'mean wait {gaps.mean():.3f} min,   minutes with at most 3 requests '
      f'{np.mean(counts <= 3):.3f}')
```

模拟计数确实具有接近 $4$ 的均值与方差。寂静分钟的比例与长于一分钟的等待的比例都坐在 $e^{-4}$ 附近，而至多三次请求的分钟比例与伽马预测 $P(T_4>1)\approx0.43$ 相符。生成指数间隔再现泊松计数。

### 均匀分布（Uniform）

本节的每一个采样器都从同一种原材料出发：从 $[0,1)$ 均匀随机抽出的一个数。那份分布推广到任何有限区间，就是连续均匀分布。

区间 $[a,b]$（$a<b$）上的*均匀*分布 $U(a,b)$ 具有常密度，由它积分为一的要求固定：

$$
p(x) = \begin{cases}\frac{1}{b-a} & x\in[a,b],\\ 0 & \text{otherwise.}\end{cases}
$$
:eqlabel:`eq_mdl-cont_uniform_pdf`

每一个等长的子区间接收相同的概率，即它的长度除以 $b-a$。两个矩都由直接积分得出。对方差，更干净的做法是把区间中心化到它的中点，使它从 $-c$ 跑到 $c$，其中 $c=\tfrac{b-a}2$：

$$
\mathbb{E}[X] = \int_a^b \frac{x}{b-a}\,dx = \frac{b^2-a^2}{2(b-a)} = \frac{a+b}{2},
\qquad
\textrm{Var}(X) = \int_{-c}^{c} \frac{y^2}{2c}\,dy = \frac{c^2}{3} = \frac{(b-a)^2}{12}.
$$

特别地，$U(0,1)$ 具有均值 $\tfrac12$ 与方差 $\tfrac1{12}$，而 $U(-\sqrt3,\sqrt3)$ 具有方差 $(2\sqrt3)^2/12=1$。注意这个公式如何成为离散均匀分布的连续极限：$n$ 个间距为 $h$ 的等可能点具有方差 $h^2(n^2-1)/12$，当这些点以 $nh=b-a$ 填满 $[a,b]$ 时，它收敛到 $(b-a)^2/12$。通过逆变换，$U(0,1)$ 可以重塑成任何连续分布，正如我们刚刚对指数分布所做的。视觉上，均匀分布具有平坦密度、硬边缘，并且完全没有尾，因此它看起来一点也不像高斯。这使它成为理想的试验情形，当我们在下面观看中心极限定理把均匀之和变成钟形曲线时。

### 高斯分布（Gaussian）
:label:`subsec_mdl-gaussian-clt`

我们的相继比以高精度计算任何二项概率，却并不告诉我们分布作为整体看起来什么样。在峰附近，它的形状有没有一个简单的闭式（closed form）表达式？值得注意的是，有，并且只有硬币的均值与方差出现在里面。这把我们带到概率与机器学习（machine learning）里最重要的分布。

**均值附近的对数比。** 令 $q=1-p$，并用计数距均值的距离 $x$ 来度量它，因此 $k=np+x$。把它代入二项分布的相继比，得到

$$
\frac{P(X=k+1)}{P(X=k)} = \frac{(n-k)\,p}{(k+1)\,q}
= \frac{(nq-x)\,p}{(np+x+1)\,q}
= \frac{1-x/(nq)}{1+(x+1)/(np)} .
$$

当 $x$ 是标准差 $\sqrt{npq}$ 的量级并且 $n$ 很大时，$x/(nq)$ 与 $(x+1)/(np)$ 都很小。取对数并应用线性近似 $\log(1+\epsilon)\approx\epsilon$，得到

$$
\log\frac{P(X=k+1)}{P(X=k)} \approx -\frac{x}{nq}-\frac{x+1}{np}
= -\frac{x}{npq}-\frac{1}{np},
$$

其中我们用 $\frac1{nq}+\frac1{np}=\frac{p+q}{npq}=\frac{1}{npq}$ 合并了分数。到主导阶，从 $\log P(X=k)$ 到 $\log P(X=k+1)$ 的每一步都随距均值的距离 $x$ 线性变化，斜率为 $-1/(npq)$。什么样的函数具有线性变化的步长？一条抛物线。的确，抛物线 $-x^2/(2npq)$ 在 $x$ 增加 $1$ 时变化

$$
-\frac{(x+1)^2-x^2}{2npq} = -\frac{x}{npq}-\frac{1}{2npq}
$$

这与 $\log P$ 的步长相符，只差一个微小常数 $(p-q)/(2npq)$，它对公平硬币完全消失，并且一般地在峰周围的 $\sqrt{npq}$ 步上只累积到 $O(1/\sqrt n)$。我们得出结论

$$
\log P(X=np+x) \approx C-\frac{x^2}{2npq}
$$

对某个常数 $C$，在均值几个标准差之内的每一个计数 $k=np+x$ 处成立，无论 $np$ 是否为整数（对我们的 $13$ 次抛掷，$np=6.5$）。两边取指数，我们看到在峰附近二项分布取钟形曲线的形状，$e^{C}e^{-x^2/(2npq)}$，以均值为中心，宽度由它的标准差 $\sqrt{npq}$ 设定。因为我们非正式地丢掉了高阶余项，这是一份推导草图而不是严格证明；严格版本是 *de Moivre–Laplace 定理*（de Moivre–Laplace theorem），中心极限定理最早的形式。

**归一化因子。** 为确定常数 $C$，我们使用概率必须加起来等于一这一事实。由于整数计数间距为 $1$，钟形在所有 $k$ 上的和被积分 $e^C\int_{-\infty}^\infty e^{-x^2/(2npq)}\,dx$ 紧密近似。因此一切都化成求值 $I=\int_{-\infty}^\infty e^{-x^2/2}\,dx$。乍一看这个积分显得无望，因为 $e^{-x^2/2}$ 没有初等原函数（antiderivative）。经典技巧是改算 $I^2$：作为平面上的二重积分（double integral），换到极坐标 $x=r\cos\theta$、$y=r\sin\theta$，面积元 $dx\,dy=r\,dr\,d\theta$，使被积函数成为初等的：

$$
\begin{aligned}
I^2 &= \int_{-\infty}^{\infty}\!\int_{-\infty}^{\infty} e^{-(x^2+y^2)/2}\,dx\,dy
= \int_0^{2\pi}\!\!\int_0^\infty e^{-r^2/2}\,r\,dr\,d\theta \\
&= 2\pi\,\Bigl[-e^{-r^2/2}\Bigr]_0^\infty = 2\pi .
\end{aligned}
$$

因此 $I=\sqrt{2\pi}$。来自极坐标雅可比矩阵（Jacobian）的额外因子 $r$，给 $r\,e^{-r^2/2}$ 带来初等原函数 $-e^{-r^2/2}$，而单独的 $e^{-x^2/2}$ 缺少它。再经 $x=\sqrt{npq}\,u$ 换元（change of variables），得到 $\int_{-\infty}^\infty e^{-x^2/(2npq)}\,dx=\sqrt{2\pi npq}$，固定 $e^C=1/\sqrt{2\pi npq}$，并留下

$$
P(X=np+x)\approx \frac{1}{\sqrt{2\pi npq}}\,e^{-x^2/(2npq)} .
$$

让我们在我们的 $13$ 次公平抛掷上检验这一点，那里 $npq=3.25$，而 $k=9$ 对应 $x=2.5$：钟形给出 $e^{-2.5^2/6.5}/\sqrt{2\pi\cdot3.25}\approx0.0846$，即便对如此小的 $n$，也出人意料地接近精确值 $0.0873$。下面，我们度量随着 $n$ 增长，钟形近似锐化得有多快。

```{.python .input #mdl-distributions-gaussian-2}
for n in (13, 100, 1000):
    k = np.arange(n + 1)
    bell = np.exp(-(k - n / 2)**2 / (n / 2)) / np.sqrt(np.pi * n / 2)
    exact = binomial_pmf(n, 0.5, n)
    peak = n // 2
    print(f'n = {n:4d}: relative error at the peak {abs(bell[peak] / exact[peak] - 1):.2%}')
print(f'n = 13, k = 9: bell {np.exp(-2.5**2 / 6.5) / np.sqrt(np.pi * 6.5):.4f},'
      f' exact {binomial_pmf(13, 0.5, 13)[9]:.4f}')
```

在 $n=13$ 与 $k=9$ 处，钟形只偏低大约 $3\%$，而它在峰处的相对误差从 $n=13$ 时的 $1.7\%$ 降到 $n=100$ 时的 $0.25\%$，再到 $n=1000$ 时的 $0.03\%$，大致像 $1/n$ 那样缩小。

**标准高斯。** 抛物线指数暗示一种自然的重新缩放。标准化计数 $Y^{(n)}=(X-np)/\sqrt{npq}$ 对每一个 $n$ 具有均值 $0$ 与方差 $1$，并且它的可能取值间距为 $1/\sqrt{npq}$。在这些单位里，我们的钟形近似在 $y=(k-np)/\sqrt{npq}$ 处读作 $P(X=k)\approx\phi(y)/\sqrt{npq}$：一份光滑密度 $\phi(y)$ 乘以网格间距，其中

$$
\phi(y) = \frac{1}{\sqrt{2\pi}}\,e^{-y^2/2}.
$$

这是*标准高斯*（standard Gaussian） $\mathcal N(0,1)$ 的密度，即标准化二项分布的极限分布。它积分为一，因为 $I=\sqrt{2\pi}$，并且由关于原点的对称性，它的均值是 $0$。对方差，用 $u=x$ 与 $dv=x\,e^{-x^2/2}\,dx$ 分部积分，得到

$$
\int_{-\infty}^{\infty} x^2\,\frac{e^{-x^2/2}}{\sqrt{2\pi}}\,dx
= \frac{1}{\sqrt{2\pi}}\Bigl(\bigl[-x\,e^{-x^2/2}\bigr]_{-\infty}^{\infty}
+ \int_{-\infty}^{\infty} e^{-x^2/2}\,dx\Bigr) = 0 + 1 = 1 .
$$

因此标准高斯具有方差 $1$。把 $Y$ 平移 $\mu$ 并缩放 $\sigma>0$，产生 $X=\mu+\sigma Y$。由 :numref:`sec_mdl-joint-distributions` 的换元公式，它的密度是 $\phi((x-\mu)/\sigma)/\sigma$，这定义了一般的*高斯*（或正态）分布：

$$
p(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\,\exp\!\Bigl(-\frac{(x-\mu)^2}{2\sigma^2}\Bigr),
\qquad X\sim\mathcal N(\mu,\sigma^2).
$$
:eqlabel:`eq_mdl-gaussian_pdf`

因为 $X=\mu+\sigma Y$，它的均值是 $\mu$，方差是 $\sigma^2$：两个参数直接就是前两个矩，其中 $\sigma$ 控制钟形的宽度。

**中心极限定理。** 回头看我们的推导，除了均值与方差之外，抛硬币出人意料地很少进入最终形状。事实上，一般定理不需要别的。设 $X_1,X_2,\dots$ 是独立同分布（independent and identically distributed, i.i.d.）的随机变量，具有均值 $\mu$ 与有限方差 $0<\sigma^2<\infty$，并令 $S_n=\sum_{i=1}^n X_i$。则对每一个实数 $y$，

$$
\lim_{n\to\infty} P\Bigl(\frac{S_n-n\mu}{\sigma\sqrt n}\le y\Bigr) = \Phi(y)
= \int_{-\infty}^{y}\phi(u)\,du .
$$
:eqlabel:`eq_mdl-clt`

用平常的话说，*任何*方差有限的分布的许多独立副本的标准化和，收敛到标准高斯。对伯努利加项，这就是 de Moivre–Laplace 定理；一般证明见 :cite:`Wasserman.2013`。极限里只幸存各个加项的均值与方差，这就是为什么由许多微小独立效应建成的量，例如传感器或测量噪声，如此可靠地看起来像高斯。

**均匀之和。** 当看着中心极限定理实际发生时，它甚至更惊人。让我们从 $U(0,1)$ 出发，它完全平坦、边缘尖锐、尾为零，把 $n$ 次独立抽取加起来，用均值 $n/2$ 与标准差 $\sqrt{n/12}$ 标准化，并把所得直方图（histogram）与 $\phi$ 比较。

```{.python .input #mdl-distributions-gaussian-1}
ns, x = (1, 2, 8, 32), np.arange(-4, 4, 0.01)
curves = []
for n in ns:                                   # standardized sums of n uniforms
    s = (rng.random((100000, n)).sum(1) - n / 2) / np.sqrt(n / 12)
    hist, edges = np.histogram(s, bins=80, range=(-4, 4), density=True)
    curves.append(np.interp(x, (edges[:-1] + edges[1:]) / 2, hist))
curves.append(np.exp(-x**2 / 2) / np.sqrt(2 * np.pi))     # N(0, 1) density
d2l.plot(x, curves, xlabel='standardized sum', ylabel='density',
         legend=[f'n = {n}' for n in ns] + ['N(0, 1)'])
```

在 $n=1$ 时我们看到均匀分布的平坦高原，在 $n=2$ 时是一个尖锐的三角形。已经到 $n=8$ 时，直方图紧密跟随高斯钟形，而到 $n=32$ 时，两条曲线在图的分辨率下无法区分。

然而，有限方差假设不能丢掉。如我们在 :numref:`sec_mdl-random_variables` 所见，无论我们平均多少样本，柯西（Cauchy）抽取的平均从不安定下来，而 $n$ 个标准高斯的平均服从 $\mathcal N(0,1/n)$，并紧紧集中在零附近。

**高斯噪声与平方误差。** 当一个回归网络预测 $\hat y$，并把观测标签建模为 $y\sim\mathcal N(\hat y,\sigma^2)$ 时，它赋给 $y$ 的负对数概率是 $-\log p(y)=(y-\hat y)^2/(2\sigma^2)+\tfrac12\log(2\pi\sigma^2)$。在相差一个正的尺度因子与一个可加常数的意义下，这就是平方误差损失（:numref:`subsec_normal_distribution_and_squared_loss`）。

### 拉普拉斯分布（Laplace）

因为平方误差按二次增长，残差（residual）为 $10$ 所受的惩罚比残差为 $1$ 重一百倍，使一小把离群点就能把拟合拉得远远偏离航向。一种只按线性增长的损失，即绝对误差，对应一份尾更重的噪声分布（:numref:`subsec_linreg-loss-menu`）。

要构造它，取一个公平随机符号 $S$，满足 $P(S=1)=P(S=-1)=\tfrac12$，连同一个独立的均值为 $b>0$（速率 $1/b$）的指数变量 $E$，并令 $X=\mu+SE$。每当 $S=1$ 时，$X$ 落在 $\mu$ 之上且 $X-\mu=E$，因此对 $x>\mu$ 密度是 $\tfrac12\cdot\tfrac1b e^{-(x-\mu)/b}$。由对称性，同一表达式在 $\mu$ 之下成立，只需把 $x-\mu$ 换成 $|x-\mu|$。这给出*拉普拉斯*分布：

$$
p(x) = \frac{1}{2b}\,e^{-|x-\mu|/b},
\qquad X\sim\mathrm{Laplace}(\mu,b).
$$
:eqlabel:`eq_mdl-laplace_pdf`

分布的每一半携带一份指数分布质量的一半。密度关于 $\mu$ 对称，在那里达到一个尖锐的峰，并在两侧按指数衰减。

**均值与方差。** 两个矩都立刻从 $X=\mu+SE$ 得出。由独立性，$\mathbb{E}[SE]=\mathbb{E}[S]\,\mathbb{E}[E]=0$，因此 $\mathbb{E}[X]=\mu$。又因为 $S^2=1$ 始终成立，方差不过是指数分布的二阶矩，在 $\lambda=1/b$ 时为 $2/\lambda^2$：

$$
\textrm{Var}(X) = \mathbb{E}\bigl[S^2E^2\bigr] = \mathbb{E}[E^2] = 2b^2 .
$$

**拉普拉斯噪声与绝对误差。** 若一个回归网络把标签建模为 $y\sim\mathrm{Laplace}(\hat y,b)$，它的负对数概率是 $-\log p(y)=|y-\hat y|/b+\log 2b$，这在相差缩放与一个常数的意义下就是绝对误差。用作模型权重上的先验（prior），拉普拉斯密度产生 LASSO 的 $\ell_1$ 惩罚 $\|\mathbf w\|_1$ :cite:`Tibshirani.1996`。此外，当把位置参数 $\mu$ 拟合到数据 $x_1,\dots,x_m$ 时，最大化拉普拉斯概率就最小化 $\sum_i|x_i-\mu|$，而这在样本中位数处达到。一个单独被污染的点可以把样本均值拖到任意远，而它把中位数至多移动一个名次。

**尾。** :numref:`fig_mdl-prob-continuous-pdfs` 比较缩放到具有相同方差的均匀、高斯与拉普拉斯密度。在匹配方差 $\sigma^2=2b^2$ 时，一个拉普拉斯变量落到距其中心超过三个标准差的概率是 $P(|X-\mu|>3\sigma)=e^{-3\sigma/b}=e^{-3\sqrt2}\approx0.014$，而高斯是 $0.0027$：大约五倍的尾质量。

![三份单位方差的密度：$[-\sqrt{3},\sqrt{3}]$ 上的均匀分布、标准高斯，以及 $b=1/\sqrt{2}$ 的拉普拉斯分布。(a) 线性尺度上的密度。(b) 对数尺度上的同一组密度，那里高斯是一条抛物线，拉普拉斯形成两条直线，而均匀分布是一条在 $\pm\sqrt{3}$ 处结束的平坦高原。超过三个标准差之后，拉普拉斯携带大约五倍于高斯的尾概率。](../img/mdl-prob-continuous-pdfs.svg)
:label:`fig_mdl-prob-continuous-pdfs`

让我们通过从其构造（一个随机符号乘以一个指数变量）对拉普拉斯采样，并计数抽取超过三个标准差的频率，直接核验这一尾部比较。

```{.python .input #distributions-laplace}
b, m = 1.0, 200000
lap = rng.choice([-1.0, 1.0], m) * rng.exponential(b, m)   # S * E
sigma = math.sqrt(2) * b                                    # matched sd
gau = rng.normal(0.0, sigma, m)
print(f'sample variances: Laplace {lap.var(ddof=1):.2f}, '
      f'Gaussian {gau.var(ddof=1):.2f}   (2b^2 = 2)')
print(f'P(|X| > 3 sd): Laplace {np.mean(np.abs(lap) > 3 * sigma):.4f}, '
      f'Gaussian {np.mean(np.abs(gau) > 3 * sigma):.4f}')
```

两个样本方差都落在 $2$ 附近，而超过三个标准差的尾部分数分别出来接近 $0.014$ 与 $0.003$。

## 多元高斯分布（The Multivariate Gaussian）

在深度学习里，随机量很少是标量：图像噪声、生成式（generative）模型里的潜在表征，以及一批输入上的预测，全都是坐标相互作用的向量。多元高斯是相关向量上唯一一份在我们关心的几乎每一种运算下仍然解析可处理的分布。作为我们的贯穿例子，考虑一对坐标，各自方差为 $2$、协方差为 $1$：

$$
\boldsymbol\Sigma = \begin{pmatrix}2&1\\1&2\end{pmatrix}.
$$

### 等值线与特征向量（Contours and Eigenvectors）
:label:`subsec_mdl-mvn-contours`

$\mathbb R^d$ 上的*多元高斯* $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ 由均值向量 $\boldsymbol\mu$ 与一个对称、正定（positive definite）的协方差矩阵 $\boldsymbol\Sigma$ 参数化。它的密度是

$$
p(\mathbf x) = \frac{1}{(2\pi)^{d/2}|\boldsymbol\Sigma|^{1/2}}
\exp\!\Bigl(-\tfrac12(\mathbf x-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf x-\boldsymbol\mu)\Bigr),
$$
:eqlabel:`eq_mdl-mvn_pdf`

其中 $|\boldsymbol\Sigma|$ 表示 $\boldsymbol\Sigma$ 的行列式（determinant）。当 $d=1$ 时，这化成 :eqref:`eq_mdl-gaussian_pdf`。因为 $\mathbf x$ 只通过指数里的二次型进入密度，密度在该二次型为常数的水平集（level set）上是常数。这些等值线具有什么几何？

**用手算贯穿例子。** 取 $\boldsymbol\mu=\mathbf 0$，并把坐标轴旋转 $45^\circ$，进入和与差坐标 $u=(x_1+x_2)/\sqrt2$ 与 $w=(x_1-x_2)/\sqrt2$。它们的方差与协方差直接从 $\boldsymbol\Sigma$ 的条目得出：

$$
\textrm{Var}(u) = \frac{2+2+2\cdot1}{2} = 3,
\qquad
\textrm{Var}(w) = \frac{2+2-2\cdot1}{2} = 1,
\qquad
\textrm{Cov}(u,w) = \frac{2-2}{2} = 0 .
$$

在这些旋转坐标里，协方差矩阵是对角的。新轴不过是 $\boldsymbol\Sigma$ 的特征向量（eigenvector） $\mathbf v_1=(1,1)/\sqrt2$ 与 $\mathbf v_2=(1,-1)/\sqrt2$，特征值为 $\gamma_1=3$ 与 $\gamma_2=1$（的确，$\boldsymbol\Sigma\mathbf v_1=(3,3)/\sqrt2=3\mathbf v_1$）。

**一般情形。** 由谱定理（spectral theorem），每一个对称矩阵都承认一组特征向量的标准正交基，$\boldsymbol\Sigma=\mathbf V\operatorname{diag}(\gamma_1,\dots,\gamma_d)\mathbf V^\top$，其中 $\mathbf V^\top\mathbf V=\mathbf I$，而正定性保证每一个特征值（eigenvalue）满足 $\gamma_i>0$。转到特征坐标 $\mathbf u=\mathbf V^\top(\mathbf x-\boldsymbol\mu)$，把二次型变成一个简单的加权平方和：

$$
(\mathbf x-\boldsymbol\mu)^\top\boldsymbol\Sigma^{-1}(\mathbf x-\boldsymbol\mu)
= \mathbf u^\top\operatorname{diag}(\gamma_1^{-1},\dots,\gamma_d^{-1})\,\mathbf u
= \sum_{i=1}^d \frac{u_i^2}{\gamma_i}.
$$

这个和等于 $r^2$ 的水平集是一个与特征向量 $\mathbf v_i$ 对齐的椭球，半轴长度为 $r\sqrt{\gamma_i}$。因此任何多元高斯的等值线都是椭球，其主轴是 $\boldsymbol\Sigma$ 的特征向量，并按标准差 $\sqrt{\gamma_i}$ 成比例拉伸。对我们的贯穿例子，它们是倾斜 $45^\circ$、轴比为 $\sqrt3:1$ 的椭圆（:numref:`fig_mdl-prob-mvn-contours`，左）。因为 $|\boldsymbol\Sigma|=\prod_i\gamma_i$，密度在 $\mathbf u$ 里也拆成 $d$ 个一维高斯之积：沿特征向量方向，坐标独立，方差为 $\gamma_i$。在特例 $\boldsymbol\Sigma=\sigma^2\mathbf I$ 里，等值线是球面，并且原来的坐标已经独立。

![协方差 $\boldsymbol{\Sigma}$ 的两行为 $(2, 1)$ 与 $(1, 2)$ 的贯穿二元高斯。(a) $400$ 个样本，以及指数里的二次型等于 $1$、$4$ 与 $9$ 的三条密度等值线。椭圆轴沿 $\boldsymbol{\Sigma}$ 的特征向量，半长与 $\sqrt{\gamma_1} = \sqrt{3}$ 和 $\sqrt{\gamma_2} = 1$ 成比例；箭头 $\mathbf{v}_1$ 与 $\mathbf{v}_2$ 到达中间那条等值线。(b) 观测到 $x_2 = 2$ 沿虚线切开密度，得到 $x_1$ 的条件密度 $\mathcal{N}(1, \frac{3}{2})$。在所有切片上，条件均值沿 $x_1 = x_2/2$，而条件方差固定在 $3/2$。](../img/mdl-prob-mvn-contours.svg)
:label:`fig_mdl-prob-mvn-contours`

有一条告诫值得早早标出。在高维里，我们关于一条集中在均值附近的钟形的低维直觉可能误导人：$\mathbb R^d$ 里的一个标准高斯向量几乎总是具有接近 $\sqrt d$ 的范数（norm），并且两次独立抽取几乎正交（orthogonal）。我们在 :numref:`sec_mdl-concentration-generalization` 里证明这两个事实。

### 线性映射与采样（Linear Maps and Sampling）
:label:`subsec_mdl-mvn-linear-maps`

实践中，我们例行地通过混合坐标或投影到一个子空间，从已有的高斯向量建造新的高斯向量。两者都是线性映射，而高斯如此方便的一个关键原因是线性映射保持高斯性。我们先对可逆方阵证明这一点，这对采样已经够用；矩形投影将在下一小节跟上，一旦我们表明高斯的任何子向量本身是高斯的。

**命题（可逆线性映射）。** *设 $\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ 在 $\mathbb R^d$ 里，设 $\mathbf A$ 是一个可逆的 $d\times d$ 矩阵，并设 $\mathbf b\in\mathbb R^d$。则*

$$
\mathbf A\mathbf x+\mathbf b\sim\mathcal N\bigl(\mathbf A\boldsymbol\mu+\mathbf b,\;\mathbf A\boldsymbol\Sigma\mathbf A^\top\bigr).
$$

**证明。** 由期望的线性，所述均值与协方差对任何具有有限二阶矩的分布都成立：
$\mathbb{E}[(\mathbf A\mathbf x-\mathbf A\boldsymbol\mu)(\mathbf A\mathbf x-\mathbf A\boldsymbol\mu)^\top]$
等于 $\mathbf A\,\mathbb{E}[(\mathbf x-\boldsymbol\mu)(\mathbf x-\boldsymbol\mu)^\top]\,\mathbf A^\top
=\mathbf A\boldsymbol\Sigma\mathbf A^\top$。剩下只需检查变换后的密度是高斯的。由
:numref:`sec_mdl-joint-distributions` 的换元公式，
$\mathbf y=\mathbf A\mathbf x+\mathbf b$ 的密度是
$p_{\mathbf y}(\mathbf y)=p_{\mathbf x}(\mathbf A^{-1}(\mathbf y-\mathbf b))/|\det\mathbf A|$。
令 $\mathbf c=\mathbf y-\mathbf A\boldsymbol\mu-\mathbf b$，指数
改写成
$-\tfrac12\mathbf c^\top\mathbf A^{-\top}\boldsymbol\Sigma^{-1}\mathbf A^{-1}\mathbf c
=-\tfrac12\mathbf c^\top(\mathbf A\boldsymbol\Sigma\mathbf A^\top)^{-1}\mathbf c$，
而归一化因子满足
$|\det\mathbf A|\,|\boldsymbol\Sigma|^{1/2}=|\mathbf A\boldsymbol\Sigma\mathbf A^\top|^{1/2}$。
因此 $p_{\mathbf y}$ 是具有所声称均值与协方差的高斯密度。$\blacksquare$

可逆性在这里是必要的。若 $\mathbf A=\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$，两个输出坐标始终相同，并且 $\mathbf A\boldsymbol\Sigma\mathbf A^\top=\left(\begin{smallmatrix}6&6\\6&6\end{smallmatrix}\right)$ 是奇异的。所得随机向量完全生活在直线 $y_1=y_2$ 上，并且在平面上没有二维密度。

**用矩阵因子采样。** 当我们的随机数生成器只产生独立的标准正态时，如何从 $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ 抽取？把 $d$ 次独立抽取堆成 $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I_d)$，其联合密度是 $d$ 份 $\phi$ 的乘积。对任何满足 $\mathbf L\mathbf L^\top=\boldsymbol\Sigma$ 的方阵 $\mathbf L$，$\mathbf L$ 必然可逆（因为 $\boldsymbol\Sigma$ 正定），而我们的命题保证 $\mathbf x=\boldsymbol\mu+\mathbf L\mathbf z$ 是高斯的，均值为 $\boldsymbol\mu$、协方差为 $\mathbf L\,\mathbf I\,\mathbf L^\top=\boldsymbol\Sigma$。

简言之，乘以一个矩阵因子把独立噪声变成相关噪声。因为对固定的抽取 $\mathbf z$，$\mathbf x$ 是 $\boldsymbol\mu$ 与 $\mathbf L$ 的光滑可微函数，这同一构造就是让变分自编码器（variational autoencoder）穿过随机层反向传播（backpropagation）的*重参数化技巧*（reparameterization trick）（:numref:`subsec_mdl-stochastic-gradient-estimators`）。计算最快的因子是 *Cholesky 因子*（Cholesky factor）：每一个对称正定矩阵都承认唯一分解 $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$，其中 $\mathbf L$ 是对角元为正的下三角矩阵。对我们的贯穿例子，把 $\mathbf L\mathbf L^\top$ 的条目逐一与 $\boldsymbol\Sigma$ 匹配，得到 $L_{11}=\sqrt2$，然后 $L_{21}=\Sigma_{21}/L_{11}=1/\sqrt2$，最后 $L_{22}=\sqrt{\Sigma_{22}-L_{21}^2}=\sqrt{3/2}$；的确，$L_{21}^2+L_{22}^2=\tfrac12+\tfrac32=2$。

任何其他平方根因子同样有效，例如特征因子 $\mathbf V\operatorname{diag}(\sqrt{\gamma_1},\dots,\sqrt{\gamma_d})$。如练习 :exref:`ex_mdl-distributions-two-factors` 所示，同一个 $\boldsymbol\Sigma$ 的任何两个因子只相差一个正交矩阵。实践中，库采样器各不相同：许多使用 Cholesky 因子，而 NumPy 的 `multivariate_normal` 默认使用从奇异值分解（singular value decomposition）得到的因子。

与其调用库采样器，让我们直接实现 Cholesky 配方，以便看见机制在工作，并核验样本协方差及其特征值。

```{.python .input #distributions-mvn}
Sigma = np.array([[2.0, 1.0], [1.0, 2.0]])
L = np.linalg.cholesky(Sigma)                   # Sigma = L L^T
x = rng.standard_normal((400000, 2)) @ L.T      # each row is x = L z
C = np.cov(x.T)
print('L =', L.round(3).tolist())
print('sample covariance =', C.round(2).tolist())
print('its eigenvalues   =', np.linalg.eigvalsh(C).round(2))
```

Cholesky 因子与我们的手算相符，经验协方差与 $\boldsymbol\Sigma$ 相符到大约 $0.01$ 以内，并且它的特征值坐在接近 $1$ 与 $3$ 处。

### 条件化（Conditioning）
:label:`subsec_mdl-mvn-conditioning`

我们常常观测到一个高斯向量的某些坐标，并想推断其余坐标。在我们的贯穿例子里，若我们观测到 $x_2=2$，我们应当预期 $x_1$ 落在何处？把向量分成两块 $\mathbf x=(\mathbf x_1,\mathbf x_2)$，并把它的均值与协方差相应地分块：

$$
\boldsymbol\mu = \begin{pmatrix}\boldsymbol\mu_1\\\boldsymbol\mu_2\end{pmatrix},
\qquad
\boldsymbol\Sigma = \begin{pmatrix}\boldsymbol\Sigma_{11} & \boldsymbol\Sigma_{12}\\
\boldsymbol\Sigma_{21} & \boldsymbol\Sigma_{22}\end{pmatrix}.
$$

高斯条件化背后的技巧是几何的并且干净：从 $\mathbf x_1$ 减去基于 $\mathbf x_2$ 对 $\mathbf x_1$ 的线性预测。剩下的是一个残差，它携带关于 $\mathbf x_2$ 的零信息。

**命题（残差与边缘）。** *令 $\mathbf B=\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}$。则残差 $\mathbf r=\mathbf x_1-\mathbf B\mathbf x_2$ 与 $\mathbf x_2$ 独立，并且第二块的边缘分布（marginal distribution）是 $\mathbf x_2\sim\mathcal N(\boldsymbol\mu_2,\boldsymbol\Sigma_{22})$。*

**证明。** 因为 $\boldsymbol\Sigma_{22}$ 是一个正定矩阵的主对角块，它是正定的，因而可逆。由构造，残差与 $\mathbf x_2$ 不相关：$\textrm{Cov}(\mathbf r,\mathbf x_2)=\boldsymbol\Sigma_{12}-\mathbf B\boldsymbol\Sigma_{22}=\mathbf 0$。线性映射 $\mathbf x\mapsto(\mathbf r,\mathbf x_2)$ 对应方块矩阵 $\left(\begin{smallmatrix}\mathbf I&-\mathbf B\\\mathbf 0&\mathbf I\end{smallmatrix}\right)$，其行列式为 $1$，因此由我们关于可逆线性映射的命题，$(\mathbf r,\mathbf x_2)$ 是联合高斯的。由于它的非对角协方差块消失（$\textrm{Cov}(\mathbf r,\mathbf x_2)=\mathbf 0$），它的协方差矩阵是分块对角的。结果是，逆协方差也是分块对角的，指数里的二次型干净地拆成一个 $\mathbf r$ 的函数加上一个 $\mathbf x_2$ 的函数，并且行列式分解成两个块行列式之积。因此联合密度分解成 $\mathbf r$ 里的一份高斯密度乘以 $\mathbf x_2$ 里的一份高斯密度：两块独立，并且 $\mathbf x_2$ 具有均值 $\boldsymbol\mu_2$ 与协方差 $\boldsymbol\Sigma_{22}$。$\blacksquare$

整个证明取决于选择 $\mathbf B$ 使残差与 $\mathbf x_2$ 不相关。作为额外收获，第二条断言证明高斯向量的任何边缘子向量本身是高斯的（对第一块，只需交换块的顺序，这是一个可逆线性映射）。这立刻了结我们先前推迟的矩形线性映射。

**推论（宽矩阵）。** *若 $\mathbf A$ 是一个满行秩 $m\le d$ 的 $m\times d$ 矩阵，并且 $\mathbf b\in\mathbb R^m$，则 $\mathbf A\mathbf x+\mathbf b\sim\mathcal N(\mathbf A\boldsymbol\mu+\mathbf b,\mathbf A\boldsymbol\Sigma\mathbf A^\top)$。的确，我们可以用 $d-m$ 个额外的行扩充 $\mathbf A$，形成一个可逆的 $d\times d$ 矩阵；它在 $\mathbf x$ 上的像是高斯的，而 $\mathbf A\mathbf x+\mathbf b$ 不过是那个像的第一块。*

现在对 $\mathbf x_2$ 条件化毫不费力。因为 $\mathbf x_1=\mathbf r+\mathbf B\mathbf x_2$ 并且 $\mathbf r$ 与 $\mathbf x_2$ 独立，固定 $\mathbf x_2$ 不过是把高斯变量 $\mathbf r$ 平移已知向量 $\mathbf B\mathbf x_2$。残差具有均值 $\boldsymbol\mu_1-\mathbf B\boldsymbol\mu_2$ 与协方差 $\boldsymbol\Sigma_{11}-\mathbf B\boldsymbol\Sigma_{21}-\boldsymbol\Sigma_{12}\mathbf B^\top+\mathbf B\boldsymbol\Sigma_{22}\mathbf B^\top$，它等于 $\boldsymbol\Sigma_{11}-\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$，因此 $\mathbf x_1\mid\mathbf x_2$ 是具有如下参数的高斯：

$$
\begin{aligned}
\boldsymbol\mu_{1\mid 2} &= \boldsymbol\mu_1 + \boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}(\mathbf x_2-\boldsymbol\mu_2), \\
\boldsymbol\Sigma_{1\mid 2} &= \boldsymbol\Sigma_{11} - \boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}.
\end{aligned}
$$
:eqlabel:`eq_mdl-mvn_conditional`

:eqref:`eq_mdl-mvn_conditional` 有两个特征突出：条件均值是观测块 $\mathbf x_2$ 的仿射函数，而条件协方差完全不依赖观测值。在我们的贯穿例子里，$\mathbf B=\tfrac12$，因此观测到 $x_2=2$ 给出条件均值 $\tfrac12\cdot2=1$ 与条件方差 $2-1\cdot\tfrac12\cdot1=\tfrac32$。于是 $x_1\mid x_2=2\sim\mathcal N(1,\tfrac32)$，与 :numref:`fig_mdl-prob-mvn-contours`（右）所示 $x_2=2$ 处的水平切片相符。

注意 $\mathbf B$ 如何成为从 $\mathbf x_2$ 预测 $\mathbf x_1$ 的线性回归（linear regression）矩阵：那个 $\mathbf x_2$ 的倍数，其减去留下零相关。在多元高斯里，条件期望*就是*从协方差矩阵直接读出的线性回归。同时，条件协方差——在线性代数里称为 $\boldsymbol\Sigma_{22}$ 的 *Schur 补*（Schur complement）（:numref:`subsec_mdl-block-matrices`）——从不超出 $\boldsymbol\Sigma_{11}$，因为被减去的项 $\boldsymbol\Sigma_{12}\boldsymbol\Sigma_{22}^{-1}\boldsymbol\Sigma_{21}$ 是半正定（positive semidefinite）的。观测到 $x_2$ 把我们对 $x_1$ 的不确定性从方差 $2$ 收缩到 $\tfrac32$。当 $\mathbf x_2$ 表示一个未知函数的观测值、而 $\mathbf x_1$ 表示它在新测试输入处的值时，这个公式成为高斯过程回归（Gaussian process regression）（:numref:`chap_gp`）。

细心的读者可能反对：零协方差一般并不蕴含独立性。这是对的，而我们的证明依赖更强的东西：$(\mathbf r,\mathbf x_2)$ 是*联合*高斯的。没有联合高斯性，结论就垮掉。例如，令 $Z\sim\mathcal N(0,1)$，并令 $S$ 是一个独立的公平随机符号。则 $SZ$ 在边缘上也是 $\mathcal N(0,1)$，并且满足 $\textrm{Cov}(SZ,Z)=\mathbb{E}[S]\,\mathbb{E}[Z^2]=0$，然而 $|SZ|=|Z|$，因此两个变量强烈相依。

我们也可以直接在我们的 Cholesky 样本上检查高斯条件化，而不用任何矩阵公式：只需留下 $x_2$ 落在距 $2$ 为 $0.05$ 以内的那些样本，检查它们的 $x_1$ 值的分布，并检查残差 $r=x_1-\tfrac12x_2$。

```{.python .input #mdl-distributions-conditioning}
r = x[:, 0] - 0.5 * x[:, 1]                     # residual x1 - B x2, B = 1/2
print(f'Cov(r, x2) = {np.cov(r, x[:, 1])[0, 1]:.3f},  Var(r) = {r.var(ddof=1):.3f}')
near = x[np.abs(x[:, 1] - 2) < 0.05, 0]         # x1 of samples with x2 near 2
print(f'{near.size} samples with x2 near 2: mean of x1 {near.mean():.2f}, '
      f'variance {near.var(ddof=1):.2f}')
```

如所预言，残差与 $x_2$ 的协方差接近 $0$，方差接近 $\tfrac32$。大约四千个样本落入切片，并且它们的 $x_1$ 值具有接近 $1$ 的均值与接近 $\tfrac32$ 的方差，与 $\mathcal N(1,\tfrac32)$ 相符。

两个自然的问题仍然开放。第一，我们遇到的几乎所有分布共享一个单一的代数模板，:numref:`sec_mdl-exponential-family` 利用它来统一它们的损失、梯度（gradient）与共轭更新（conjugate update）。第二，我们开篇对 $715/8192$ 的计算假定硬币是公平的；从 $13$ 次抛掷推断未知偏差（bias）并量化我们关于它的不确定性，是 :numref:`sec_mdl-statistics` 的主题。

## 小结

下表收集本节引入的分布，按它们出现的顺序。在类别分布与多项分布那两行，每一次抽取表示为一个独热向量，与交叉熵（cross-entropy）损失编码类别标签的方式相符。

| 分布 | 概率质量函数或概率密度函数 | 均值 | 方差 | 模型假设 |
|:----------|:------------|:----|:-------|:------------|
| $\mathrm{Bernoulli}(p)$ | $p^x(1-p)^{1-x}$ | $p$ | $p(1-p)$ | 一次是/否结果 |
| $\mathrm{Binomial}(n,p)$ | $\binom nk p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ | $n$ 固定、独立试验、一个 $p$ |
| $\mathrm{Poisson}(\lambda)$ | $\lambda^k e^{-\lambda}/k!$ | $\lambda$ | $\lambda$ | 许多稀有独立机会；均值等于方差 |
| $\mathrm{Categorical}(\mathbf p)$ | $p_k$ | $\mathbf p$ | $\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$ | $K$ 个结果之一 |
| $\mathrm{Multinomial}(n,\mathbf p)$ | :eqref:`eq_mdl-multinomial_pmf` | $n\mathbf p$ | $n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$ | $n$ 固定、独立抽取 |
| $\mathrm{Unif}\{1,\dots,n\}$ | $1/n$ | $(n+1)/2$ | $(n^2-1)/12$ | 等可能取值 |
| $\mathrm{Exp}(\lambda)$ | $\lambda e^{-\lambda t}$，$t\ge0$ | $1/\lambda$ | $1/\lambda^2$ | 恒定事件速率（无老化） |
| $\mathrm{Gamma}(\alpha,\beta)$ | $\beta^\alpha t^{\alpha-1}e^{-\beta t}/\Gamma(\alpha)$ | $\alpha/\beta$ | $\alpha/\beta^2$ | 第 $\alpha$ 个事件的时刻（整数 $\alpha$） |
| $U(a,b)$ | $[a,b]$ 上 $1/(b-a)$ | $(a+b)/2$ | $(b-a)^2/12$ | 等长区间等可能 |
| $\mathcal N(\mu,\sigma^2)$ | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ | 许多微小独立效应之和，方差有限 |
| $\mathrm{Laplace}(\mu,b)$ | $\frac{1}{2b}e^{-\lvert x-\mu\rvert/b}$ | $\mu$ | $2b^2$ | 对称、指数尾 |
| $\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ | :eqref:`eq_mdl-mvn_pdf` | $\boldsymbol\mu$ | $\boldsymbol\Sigma$ | 联合高斯坐标 |

本章其他地方还出现若干其他重要分布：柯西分布在 :numref:`sec_mdl-random_variables`，对数正态分布在 :numref:`sec_mdl-joint-distributions`，Beta 与狄利克雷（Dirichlet）分布在 :numref:`sec_mdl-exponential-family`，以及负二项、几何与 Student $t$ 分布在练习 :exref:`ex_mdl-distributions-gamma-poisson-mixture`、:exref:`ex_mdl-distributions-memoryless-converse` 与 :exref:`ex_mdl-distributions-student-t`。

一个紧凑的分布家族为大多数机器学习系统的标签与噪声建模，并且每一份分布的负对数概率产生一种标准训练损失。它们全都经由求和、极限、等待时间、随机符号或相关向量，从单独一次抛硬币长出来。那些构造用短短几行就给我们每一份分布的均值、方差与采样算法。中心极限定理解释为什么每当许多微小、独立、方差有限的效应加在一起时，高斯就出现。最后，多元高斯在线性变换与条件化下保持封闭，那里把一块对另一块条件化直接化成线性回归。

## 练习

1. **伽马–泊松混合。** 令泊松速率本身随机，$\lambda\sim\mathrm{Gamma}(\alpha,\beta)$，密度为 :eqref:`eq_mdl-gamma_pdf`，并令 $X\mid\lambda\sim\mathrm{Poisson}(\lambda)$。
    1. 用全期望定律（law of total expectation） $\mathbb{E}[X]=\mathbb{E}\bigl[\mathbb{E}[X\mid\lambda]\bigr]$ 与全方差定律（law of total variance）

       $$
       \textrm{Var}(X)=\mathbb{E}\bigl[\textrm{Var}(X\mid\lambda)\bigr]+\textrm{Var}\bigl(\mathbb{E}[X\mid\lambda]\bigr)
       $$

       计算 $\mathbb{E}[X]$ 与 $\textrm{Var}(X)$。把方差用均值 $m=\alpha/\beta$ 与形状 $\alpha$ 写出。在 $\alpha$ 与 $\beta$ 的哪一种极限下泊松分布重新出现？
    1. 借助伽马归一化因子对 $\lambda$ 积分，证明 $X$ 具有*负二项*（negative binomial）概率质量函数

       $$P(X=k)=\frac{\Gamma(k+\alpha)}{k!\,\Gamma(\alpha)}\Bigl(\frac{\beta}{1+\beta}\Bigr)^{\alpha}\Bigl(\frac{1}{1+\beta}\Bigr)^{k},\qquad k=0,1,2,\dots,$$
    1. 一份计数数据集具有样本均值 $2$ 与样本方差（sample variance） $6$。选择 $\alpha$ 与 $\beta$ 使模型同时匹配两者。所得的具名分布是哪一个？
   :exlabel:`ex_mdl-distributions-gamma-poisson-mixture`

1. **无记忆性的逆命题。** ● 指数分布是无记忆的。这个问题证明逆命题。
    1. 设 $X>0$ 是一个连续随机变量，其生存函数（survival function） $G(t)=P(X>t)$ 对所有 $s,t\ge0$ 满足 $G(s+t)=G(s)\,G(t)$。证明对某个 $\lambda>0$ 有 $G(t)=e^{-\lambda t}$。从 $G(1)$ 出发，把公式延伸到有理 $t$，然后使用 $G$ 非增。为什么 $G(1)$ 既不能是 $0$ 也不能是 $1$？
    1. 设 $X$ 在 $\{1,2,\dots\}$ 上取值，并对所有整数 $s,t\ge0$ 满足 $P(X>s+t\mid X>s)=P(X>t)$。证明 $X$ 是几何的，$P(X>t)=(1-p)^t$，对某个 $p\in(0,1]$。
   :exlabel:`ex_mdl-distributions-memoryless-converse`

1. [extended] **词计数的突发性。** ●● :citet:`Church.Gale.1995` 发现文本中的词计数在文档之间的变化超过泊松模型所允许的，并且像负二项这样的泊松混合拟合它们更好。在《时间机器》（*The Time Machine*）（:numref:`sec_text-sequence`）上以小规模再现这一发现。用 `d2l.download(d2l.DATA_URL + 'timemachine.txt')` 下载文本，像 `d2l.TimeMachine._preprocess` 那样只保留字母，把它拆成词，并把词序列切成连续的 $L=500$ 个词的块，它们扮演文档的角色。
    1. 对词 "the"、"and"、"of"、"time"、"traveller"、"weena" 与 "morlocks" 中的每一个，计数它在每一个块里的出现次数，并计算计数的样本方差与样本均值之比。泊松模型预言哪一个比？哪些词偏离它最多？
    1. 用最大似然（maximum likelihood）把一份泊松模型与一份负二项模型（问题 :exref:`ex_mdl-distributions-gamma-poisson-mixture`b）拟合到每个词的计数，并比较最大化的对数似然（log-likelihood）。用均值 $m$ 与形状 $\alpha$ 参数化负二项分布。最大似然的 $m$ 是样本均值，因此只有 $\alpha$ 需要一次一维搜索，例如在对数网格上。
    1. 对每个词，把不含该词的块的经验比例，以及经验*适应*（adaptation） $P(X\ge2\mid X\ge1)$，与两份拟合模型的预测相比较。适应度量什么，为什么泊松模型对像 "traveller" 这样的名字会低估它？
    1. 对块长度 $L\in\{100,250,500,2000\}$ 重复 (a)。假定一个词在一块里的速率是 $L$ 乘以从一个固定形状的伽马分布抽出的每词速率。用问题 :exref:`ex_mdl-distributions-gamma-poisson-mixture`a 预言方差对均值之比如何随 $L$ 增长，并把预言与你的测量相比较。
   :exlabel:`ex_mdl-distributions-word-burstiness`

1. **作为伽马尺度混合的 Student-$t$。** ● 一个精度（precision）（逆方差）本身随机的高斯，具有比任何高斯都更重的尾。结果是 Student $t$ 分布，:numref:`sec_mdl-statistics` 用它处理小样本的均值。令 $\tau\sim\mathrm{Gamma}(\nu/2,\nu/2)$，密度为 :eqref:`eq_mdl-gamma_pdf`（形状与速率都是 $\nu/2$，对某个 $\nu>0$），并令 $X\mid\tau\sim\mathcal N(\mu,1/\tau)$。
    1. 把 $\tau$ 积掉，证明 $X$ 具有密度

       $$p(x)=\frac{\Gamma\bigl(\frac{\nu+1}{2}\bigr)}{\sqrt{\pi\nu}\,\Gamma\bigl(\frac{\nu}{2}\bigr)}\Bigl(1+\frac{(x-\mu)^2}{\nu}\Bigr)^{-(\nu+1)/2},$$

       即具有 $\nu$ 个自由度（degrees of freedom）的 *Student $t$ 分布*（Student's $t$ distribution）。*提示：* 对 $a,c>0$，$\int_0^\infty\tau^{a-1}e^{-c\tau}\,d\tau=\Gamma(a)/c^a$。
    1. 证明 $p(x)$ 像 $|x|^{-(\nu+1)}$ 那样衰减，因此 $\mathbb{E}|X-\mu|^k$ 仅对 $k<\nu$ 有限。:numref:`sec_mdl-random_variables` 的哪一份分布是 $\nu=1$ 的情形？
    1. 用全方差定律

       $$
       \textrm{Var}(X)=\mathbb{E}\bigl[\textrm{Var}(X\mid\tau)\bigr]+\textrm{Var}\bigl(\mathbb{E}[X\mid\tau]\bigr).
       $$

       证明对 $\nu>2$ 有 $\textrm{Var}(X)=\nu/(\nu-2)$。
    1. [code] 用混合配方（先 $\tau$，再 $X$）对 $\nu=3$ 与 $\mu=0$ 抽取 $10^5$ 个样本，并把 $|X|>3$ 的比例与高斯的 $0.0027$ 相比较。然后抽取 $10^4$ 个样本均值，每个来自 $20$ 次抽取，并把它们的标准差与 $\sqrt{3/20}$ 相比较。
   :exlabel:`ex_mdl-distributions-student-t`

1. **一份协方差的两个因子。** ● 令 $\boldsymbol\Sigma=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$。
    1. 用手计算 Cholesky 因子 $\mathbf L$，以及从正文找到的特征向量与特征值得到的特征因子 $\mathbf M=\mathbf V\operatorname{diag}(\sqrt{\gamma_1},\sqrt{\gamma_2})$。验证 $\mathbf L\mathbf L^\top=\mathbf M\mathbf M^\top=\boldsymbol\Sigma$。
    1. 证明任何两个满足 $\mathbf M_1\mathbf M_1^\top=\mathbf M_2\mathbf M_2^\top$ 的可逆因子满足 $\mathbf M_2=\mathbf M_1\mathbf Q$，其中 $\mathbf Q$ 正交（*提示：* 令 $\mathbf Q=\mathbf M_1^{-1}\mathbf M_2$）。对 $\mathbf z\sim\mathcal N(\mathbf 0,\mathbf I)$，$\mathbf Q\mathbf z$ 的分布是什么？得出结论：$\boldsymbol\mu+\mathbf M_1\mathbf z$ 与 $\boldsymbol\mu+\mathbf M_2\mathbf z$ 具有相同分布。
    1. *白化*（whitening）。证明当 $\mathbf x\sim\mathcal N(\boldsymbol\mu,\boldsymbol\Sigma)$ 时，$\mathbf z=\mathbf L^{-1}(\mathbf x-\boldsymbol\mu)$ 具有协方差 $\mathbf I$。解释为什么一旦 $\mathbf L$ 已知，对一个 $\mathbf x$ 计算 $\mathbf z$ 大约需要 $d^2$ 次运算，而计算 $\mathbf L$ 大约需要 $d^3/3$。
    1. [code] 用每一个因子采样 $10{,}000$ 个点，打印两份经验协方差，用一次三角求解白化 Cholesky 样本，并打印结果的协方差。
   :exlabel:`ex_mdl-distributions-two-factors`

1. **叠加、稀疏化与到达顺序。** ● 请求从两个独立来源到达一台服务器，它们是速率为 $\lambda_1$ 与 $\lambda_2$ 的泊松过程。
    1. 证明合并后的流是速率为 $\lambda_1+\lambda_2$ 的泊松过程。使用切片图景，或用二项式定理证明独立的 $\mathrm{Poisson}(\lambda_1)$ 与 $\mathrm{Poisson}(\lambda_2)$ 计数之和是 $\mathrm{Poisson}(\lambda_1+\lambda_2)$。
    1. 速率 $\lambda$ 过程的每一次请求以概率 $q$ 独立地被记录。证明被记录的请求形成一个速率为 $q\lambda$ 的泊松过程：对请求个数条件化，并把一个二项分布对一个泊松分布求和。取 $\lambda=4$ 每分钟且 $q=\tfrac14$，一分钟什么也不记录的概率是什么？
    1. 给定恰好 $n$ 个事件落入 $[0,t]$，证明它们的时刻具有 $n$ 次独立 $U(0,t)$ 抽取再排序后的分布。使用切片图景：每一个切片同样可能持有一个事件。
    1. [code] 用指数间隔模拟一个速率 $4$ 的过程 $1{,}000$ 分钟，用 $q=\tfrac14$ 稀疏化它，并检查稀疏化后每分钟计数的均值与方差接近 $1$。收集恰好有三个事件的那些分钟里事件在该分钟内的位置，并检查它们的直方图是平坦的。
   :exlabel:`ex_mdl-distributions-poisson-process`

1. **多项分布的协方差。** ● 把多项计数向量写成 $\mathbf x=\sum_{i=1}^n\mathbf e_{Y_i}$，即 $n$ 个独立独热向量之和，其中 $P(Y_i=k)=p_k$。
    1. 证明 $\mathbb{E}[\mathbf e_Y]=\mathbf p$ 与 $\textrm{Cov}(\mathbf e_Y)=\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top$，从而 $\mathbb{E}[\mathbf x]=n\mathbf p$ 与 $\textrm{Cov}(\mathbf x)=n\bigl(\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top\bigr)$。读出 $\textrm{Var}(x_k)=np_k(1-p_k)$，以及对 $j\ne k$ 的 $\textrm{Cov}(x_j,x_k)=-np_jp_k$。为什么每一个协方差都是负的？
    1. 证明 $\textrm{Cov}(\mathbf x)\mathbf 1=\mathbf 0$，并用约束 $\sum_kx_k=n$ 解释这一点。
    1. 对一枚公平骰子的 $12$ 次投掷，计算 $\textrm{Var}(x_k)$、$\textrm{Cov}(x_j,x_k)$，以及两个计数之间的相关系数（correlation）。
    1. 通过把其他 $K-1$ 个类别归成一类，证明单独的 $x_k$ 是 $\mathrm{Binomial}(n,p_k)$。
   :exlabel:`ex_mdl-distributions-multinomial-covariance`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/417)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1098)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1099)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1099)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.3]{.kicker}

常见概率分布：从一次抛硬币到多元高斯（Common Probability Distributions: From a Single Coin Flip to the Multivariate Gaussian）<br>**伯努利与二项 · 泊松与指数 · 类别分布与 softmax · 高斯与中心极限定理 · 拉普拉斯 · 多元高斯与条件化**
:::
:::

::: {.slide title="每一个训练损失都是一份概率分布（Every Training Loss Is a Probability Distribution）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **损失 = 负对数似然（negative log-likelihood）：** 每一个预测网络都暗中为它的目标选择一份分布 $p(y \mid \hat{y})$，并最小化 $-\log p(y \mid \hat{y})$。
- **四种典范配对：** 伯努利 $\to$ 二元交叉熵；类别分布 $\to$ 多类交叉熵；高斯 $\to$ 平方误差（$L_2$）；拉普拉斯 $\to$ 绝对误差（$L_1$）。
- **超出点预测：** 误设方差（例如对突发计数用泊松）使置信区间（confidence interval）危险地过度自信。
:::

::: {.col .fig .big}
@fig:ch36-prob-loss-dist-map
:::
:::
:::

::: {.slide title="一次抛硬币生成整棵家族树（One Coin Flip Generates the Entire Family Tree）"}
[生成谱系]{.kicker}

::: {.cols .vc}
::: {.col}
- 本节的每一份分布都从单独一次 $\mathrm{Bernoulli}(p)$ 抛硬币构造出来：
  - **$n$ 次抛掷的有限和：** $\mathrm{Binomial}(n, p)$。
  - **稀有事件极限（$n \to \infty, np \to \lambda$）：** $\mathrm{Poisson}(\lambda)$。
  - **泊松流中的等待时间：** $\mathrm{Exp}(\lambda)$（第 $1$ 次到达）与 $\mathrm{Gamma}(k, \lambda)$（第 $k$ 次到达）。
  - **随机符号 $\times$ 指数：** $\mathrm{Laplace}(\mu, b)$。
  - **标准化和（$n \to \infty$）：** $\mathcal{N}(\mu, \sigma^2)$（中心极限定理）以及相关向量 $\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$。
:::

::: {.col .fig .big}
@fig:mdl-prob-family-tree
:::
:::
:::

::: {.slide title="贯穿例子上的四份离散分布（Four Discrete Distributions on Our Running Examples）"}
[离散概率质量函数]{.kicker}

::: {.cols .vc}
::: {.col}
- 一份离散概率质量函数给可数结果分配质量 $P(X = k) \ge 0$，并且 $\sum_k P(X = k) = 1$：
  1. **$\mathrm{Bernoulli}(9/13)$：** 一次匹配经验硬币频率的抛掷（$0.692$ 对 $0.308$）。
  2. **$\mathrm{Binomial}(13, 1/2)$：** $13$ 次公平抛掷中的正面次数，在 $6$ 与 $7$ 处达到峰值（$\mu = 6.5$）。
  3. **$\mathrm{Poisson}(4)$：** 速率 $\lambda = 4$ 的网络服务器每分钟请求，在 $\{0, 1, 2, \dots\}$ 上无界。
  4. **$\mathrm{Categorical}(\mathbf{p})$：** 来自 logit $\mathbf{z} = (2, 1, 0.1, -1)$ 的四类 softmax 分布。
:::

::: {.col .fig .big}
@fig:mdl-prob-discrete-pmfs
:::
:::
:::

::: {.slide title="伯努利分布：一次二元试验（The Bernoulli Distribution: One Binary Trial）"}
[单独的 0/1 结果]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(X = x) = p^x(1 - p)^{1 - x}, \qquad x \in \{0, 1\}$$

- **经由 $X^2 = X$ 的矩：** $\mathbb{E}[X] = p$ 以及 $\mathrm{Var}(X) = \mathbb{E}[X^2] - p^2 = p(1 - p)$。
- **方差抛物线：** $\mathrm{Var}(X) = p(1-p)$ 在 $p \in \{0, 1\}$ 处消失，并在公平硬币（$p = 1/2$）处达到峰值 **$1/4 = 0.25$**，相比之下在 $p = 9/13$ 处为 $0.213$。
:::

::: {.col .fig}
@fig:ch36-prob-bernoulli-var
:::
:::
:::

::: {.slide title="二项分布：计数 n 次抛掷中的正面（The Binomial Distribution: Counting Heads in n Flips）"}
[独立伯努利试验之和]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(X = k) = \binom{n}{k} p^k (1 - p)^{n - k}, \qquad k \in \{0, 1, \dots, n\}$$

- **组合结构：** $k$ 次正面与 $n-k$ 次反面的 $\binom{n}{k}$ 种不同顺序，每一种的概率是 $p^k(1-p)^{n-k}$。
- **来自 $X = \sum_{i=1}^n X_i$ 的矩：** $\mathbb{E}[X] = np$，并且由独立性，$\mathrm{Var}(X) = np(1 - p)$（若全部 $13$ 次抛掷复制一次公平抛掷，方差会从 $3.25$ 跳 $13\times$ 到 $42.25$）。
:::

::: {.col .fig}
@fig:ch36-prob-binomial-grid
:::
:::
:::

::: {.slide title="经由比的无阶乘二项求值（Factorial-Free Binomial Evaluation via Ratios）"}
[数值稳定性与单峰性]{.kicker}

对 $n > 170$，求值 $n!$ 会使 $64$ 位浮点数溢出。取相邻概率之比约掉所有阶乘：

$$\frac{P(X = k + 1)}{P(X = k)} = \frac{n - k}{k + 1}\cdot\frac{p}{1 - p}, \qquad P(X = 0) = (1 - p)^n$$

- **组合意义与峰：** 从 $k$ 次正面出发，剩下 $n - k$ 次反面中的任何一次都可以用 $k + 1$ 种等价方式翻成正面；该比超过 $1$ 当且仅当 $k + 1 < (n + 1)p$，从而证明二项分布升到 $np$ 附近的单独一个峰。
:::

::: {.slide title="经由比的无阶乘二项求值（续）（Factorial-Free Binomial Evaluation via Ratios (cont.)）"}
[数值稳定性与单峰性]{.kicker}

@distributions-binomial
:::

::: {.slide title="稀有事件定律：从二项到泊松（The Law of Rare Events: From Binomial to Poisson）"}
[连续时间里的无界计数]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(X = k) = \lim_{n \to \infty} \binom{n}{k}\left(\frac{\lambda}{n}\right)^k\left(1 - \frac{\lambda}{n}\right)^{n-k} = \frac{\lambda^k e^{-\lambda}}{k!}$$

- **切片连续时间：** 把一分钟分成 $n$ 个到达概率为 $p_n = \lambda/n$ 的微小槽；当 $n \to \infty$ 时，$(1 - \lambda/n)^n \to e^{-\lambda}$ 并且 $\binom{n}{k}n^{-k} \to 1/k!$。
- **均值等于方差：** 对 $X \sim \mathrm{Poisson}(\lambda)$，$\mathbb{E}[X] = \mathrm{Var}(X) = \lambda$。
:::

::: {.col .fig}
@fig:ch36-prob-poisson-slicing
:::
:::
:::

::: {.slide title="收敛到泊松极限与过度离散（Convergence to the Poisson Limit & Overdispersion）"}
[近似速率与建模诊断]{.kicker}

::: {.cols .vc}
::: {.col}
- **收敛速率：** 全变差距离 $\frac{1}{2}\sum_k |P_{\mathrm{Bin}}(k) - P_{\mathrm{Poi}}(k)|$ 按 $O(1/n)$ 缩小（$n=20$ 时 $0.056$ $\to$ $n=100$ 时 $0.010$ $\to$ $n=1000$ 时 $0.001$）。
- **$\lambda = 4\text{ req/min}$ 的服务器流量：**
  - 寂静分钟：$P(X = 0) = e^{-4} \approx 0.0183$。
  - 峰值计数：$P(X = 4) = \frac{4^4}{4!}e^{-4} \approx 0.195$。
  - 爆发（$\ge 10$）：$P(X \ge 10) \approx 0.008$。
- **过度离散（overdispersion）诊断：** 若经验计数方差超过均值（$\mathrm{Var} \gg \mathbb{E}$），到达速率在波动或聚类（改用伽马–泊松 / 负二项混合）。
:::

::: {.col .fig}
@!distributions-binomial-to-poisson
:::
:::
:::

::: {.slide title="类别、softmax 与多项分布（Categorical, Softmax, and Multinomial Distributions）"}
[多类标签与词元计数]{.kicker}

一个 $K$ 类分类器或语言模型把伯努利硬币推广到 $K$ 个结果：

::: {.cols .vc}
::: {.col}
- **类别分布与 softmax（$n = 1$ 次抽取）：** 把无约束 logit $\mathbf{z} \in \mathbb{R}^K$ 映到概率 $P(X = k) = p_k$：
  $$p_k = \frac{e^{z_k}}{\sum_{j=1}^K e^{z_j}}, \qquad -\log P(\mathbf{y}) = -\sum_{k=1}^K y_k \log p_k$$
- **离散均匀（$\mathrm{Unif}\{1, \dots, n\}$）：** $p_k = 1/n$ 具有均值 $\frac{n+1}{2}$ 与方差 $\frac{n^2 - 1}{12}$（对骰子是 $3.5$ 与 $\frac{35}{12}$）。
- **多项分布（$n$ 次独立抽取）：** 清点向量 $\mathbf{x} = (x_1, \dots, x_K)$，满足 $\sum_k x_k = n$，具有概率质量函数 $\frac{n!}{x_1!\cdots x_K!}\prod_{k=1}^K p_k^{x_k}$、均值 $n\mathbf{p}$，以及协方差 $n(\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)$（非对角元 $-np_j p_k < 0$）。
:::

::: {.col}
在 logit $\mathbf{z} = (2, 1, 0.1, -1)$ 上求值 softmax，并在 $10{,}000$ 次抽取上核验频率：

@distributions-categorical
:::
:::
:::

::: {.slide title="泊松过程与指数等待时间（The Poisson Process and Exponential Waiting Times）"}
[窗口里的计数对到达之间的间隔]{.kicker}

::: {.cols .vc}
::: {.col}
- 在速率 $\lambda$ 的连续时间**泊松过程**里，任何长度为 $t$ 的窗口中的计数是 $N(t) \sim \mathrm{Poisson}(\lambda t)$。
- **基本对偶：** 直到第一个请求的等待时间 $T$ 超过 $t$，*当且仅当* $[0, t]$ 里到达零次请求：
  $$P(T > t) = P\bigl(N(t) = 0\bigr) = e^{-\lambda t}, \quad t \ge 0$$
- 对 $F(t) = 1 - e^{-\lambda t}$ 求导得到**指数分布** $T \sim \mathrm{Exp}(\lambda)$：
  $$p(t) = \lambda e^{-\lambda t} \quad (t \ge 0), \qquad \mathbb{E}[T] = \frac{1}{\lambda}, \qquad \mathrm{Var}(T) = \frac{1}{\lambda^2}$$
- 在 $\lambda = 4\text{/min}$ 时：平均等待是 $15\text{ s}$，而中位数等待 $F^{-1}(0.5) = \frac{\log 2}{\lambda}$ 是 $10.4\text{ s}$。
:::

::: {.col .fig}
@fig:mdl-prob-poisson-timeline
:::
:::
:::

::: {.slide title="无记忆性、伽马等待与采样（Memorylessness, Gamma Waits, and Sampling）"}
[连续时间流的核验]{.kicker}

- **无记忆性质：** 过去的等待时间 $s$ 不传达关于剩余等待 $t$ 的任何信息：
  $$P(T > s + t \mid T > s) = \frac{P(T > s + t)}{P(T > s)} = \frac{e^{-\lambda(s+t)}}{e^{-\lambda s}} = e^{-\lambda t} = P(T > t)$$
- **第 $k$ 次到达的时刻（$T_k \sim \mathrm{Gamma}(k, \lambda)$）：** 由于 $T_k > t \iff N(t) \le k - 1$，对 $\sum_{j=0}^{k-1} e^{-\lambda t}\frac{(\lambda t)^j}{j!}$ 求导望远镜式相消成**伽马密度** $p(t) = \frac{\beta^\alpha t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)}$，均值为 $\frac{\alpha}{\beta}$、方差为 $\frac{\alpha}{\beta^2}$。
- **逆变换采样（$T = -\log(1 - U)/\lambda$）：** 写下 $1 - U$ 而不是 $U \in [0, 1)$，防止 $-\log(0) = \infty$：

@!distributions-exponential
:::

::: {.slide title="连续均匀分布（The Continuous Uniform Distribution）"}
[常密度与矩]{.kicker}

::: {.cols .vc}
::: {.col}
$$p(x) = \frac{1}{b - a} \mathbf{1}_{x \in [a, b]}, \qquad \mathbb{E}[X] = \frac{a + b}{2}, \qquad \mathrm{Var}(X) = \frac{(b - a)^2}{12}$$

- **通过中心化求方差：** 把 $[a, b]$ 平移到 $[-c, c]$，其中 $c = (b-a)/2$，给出 $\mathrm{Var}(X) = \int_{-c}^c \frac{y^2}{2c}\,dy = \frac{c^2}{3} = \frac{(b-a)^2}{12}$。
- **关键基准：** $U(0, 1)$ 具有方差 $1/12$；$U(-\sqrt{3}, \sqrt{3})$ 具有均值 $0$ 与单位方差 $1$。
:::

::: {.col .fig}
@fig:ch36-prob-uniform-center
:::
:::
:::

::: {.slide title="从二项比到高斯抛物线（From the Binomial Ratio to the Gaussian Parabola）"}
[de Moivre–Laplace 推导]{.kicker}

$\mathrm{Binomial}(n, p)$ 在其均值 $np$ 附近取什么形状？令 $q = 1 - p$，用计数 $k = np + x$ 距均值的偏移 $x$ 来度量它，并用 $\log(1 + \epsilon) \approx \epsilon$ 取相继比的对数：

$$\log\frac{P(X = k + 1)}{P(X = k)} = \log\frac{1 - x/(nq)}{1 + (x + 1)/(np)} \approx -\frac{x}{nq} - \frac{x + 1}{np} = -\frac{x}{npq} - \frac{1}{np}$$

- **线性斜率 $\implies$ 抛物线对数概率：** 因为 $x$ 的每一步把 $\log P$ 改变 $-\frac{x}{npq}$，把步长加起来积分成抛物线 $\log P(X = np + x) \approx C - \frac{x^2}{2npq}$，或 $P(X = np + x) \approx \frac{1}{\sqrt{2\pi npq}}e^{-x^2/(2npq)}$：

@!mdl-distributions-gaussian-2
:::

::: {.slide title="高斯归一化因子、矩与平方损失（Gaussian Normalizer, Moments, and Squared Loss）"}
[极坐标积分技巧]{.kicker}

为归一化标准高斯密度 $\phi(y) = \frac{1}{\sqrt{2\pi}}e^{-y^2/2}$，我们通过把它平方成一个二维积分并换到极坐标 $(x, y) = (r\cos\theta, r\sin\theta)$，其中 $dx\,dy = r\,dr\,d\theta$，来求值 $I = \int_{-\infty}^\infty e^{-x^2/2}\,dx$：

$$I^2 = \int_{-\infty}^{\infty}\!\int_{-\infty}^{\infty} e^{-(x^2 + y^2)/2}\,dx\,dy = \int_0^{2\pi}\!\!\int_0^{\infty} e^{-r^2/2}\,r\,dr\,d\theta = 2\pi\bigl[-e^{-r^2/2}\bigr]_0^{\infty} = 2\pi \implies I = \sqrt{2\pi}$$

- **用分部积分得到单位方差（$u = x, dv = xe^{-x^2/2}dx$）：**
  $$\int_{-\infty}^{\infty} x^2 \phi(x)\,dx = \frac{1}{\sqrt{2\pi}}\left(\bigl[-xe^{-x^2/2}\bigr]_{-\infty}^{\infty} + \int_{-\infty}^{\infty} e^{-x^2/2}\,dx\right) = 0 + 1 = 1$$
- **一般高斯 $X = \mu + \sigma Y \sim \mathcal{N}(\mu, \sigma^2)$：** 换元给出 $p(x) = \frac{1}{\sqrt{2\pi\sigma^2}}\exp\!\left(-\frac{(x-\mu)^2}{2\sigma^2}\right)$，其负对数似然 $-\log p(y \mid \hat{y}) = \frac{(y - \hat{y})^2}{2\sigma^2} + \frac{1}{2}\log(2\pi\sigma^2)$ 就是**平方误差损失**。
:::

::: {.slide title="行动中的中心极限定理（The Central Limit Theorem in Action）"}
[标准化和的普遍收敛]{.kicker}

::: {.cols .vc}
::: {.col}
- **中心极限定理（CLT）：** 对*任何*独立同分布序列 $X_1, X_2, \dots$，具有均值 $\mu$ 与有限方差 $0 < \sigma^2 < \infty$，标准化和 $S_n = \sum_{i=1}^n X_i$ 依分布收敛到 $\mathcal{N}(0, 1)$：
  $$\lim_{n \to \infty} P\!\left(\frac{S_n - n\mu}{\sigma\sqrt{n}} \le y\right) = \Phi(y) = \int_{-\infty}^y \phi(u)\,du$$
- **看着均匀变成高斯：** 单独一个 $U(0, 1)$（$n=1$）是一个平坦盒子；$n=2$ 是一个三角形；到 $n=8$ 与 $n=32$ 时，标准化和在视觉上与 $\phi(y)$ 无法区分。
- **为什么有限方差是强制的：** 柯西抽取（$\sigma^2 = \infty$）在平均下从不收敛。
:::

::: {.col .fig}
@!mdl-distributions-gaussian-1
:::
:::
:::

::: {.slide title="拉普拉斯分布、L1 损失与重尾（The Laplace Distribution, L1 Loss, and Heavy Tails）"}
[一个随机符号乘以一个指数变量]{.kicker}

::: {.cols .vc}
::: {.col}
- **构造：** 把一个独立的公平符号 $S \in \{\pm 1\}$ 乘以一个指数变量 $E \sim \mathrm{Exp}(1/b)$，并平移 $\mu$，得到 $X = \mu + SE \sim \mathrm{Laplace}(\mu, b)$：
  $$p(x) = \frac{1}{2b}\exp\!\left(-\frac{|x - \mu|}{b}\right)$$
- **来自 $X = \mu + SE$ 的矩：** 由于 $S^2 = 1$ 且 $\mathbb{E}[S] = 0$，$\mathbb{E}[X] = \mu$ 并且 $\mathrm{Var}(X) = \mathbb{E}[E^2] = 2b^2$。
- **在深度学习里的角色：**
  - 负对数密度是 **$L_1$ / MAE 损失** $|y - \hat{y}|/b$（由对离群点稳健的样本中位数最小化）。
  - 作为权重先验，它产生 **LASSO $\ell_1$ 正则化** $\|\mathbf{w}\|_1$。
:::

::: {.col .fig}
@fig:mdl-prob-continuous-pdfs
:::
:::
:::

::: {.slide title="模拟拉普拉斯与高斯的尾质量（Simulating Laplace vs. Gaussian Tail Mass）"}
[超过 3σ 的概率多五倍]{.kicker}

在匹配方差 $\sigma^2 = 2b^2$ 时，拉普拉斯尾按 $e^{-|x|/\sigma \cdot \sqrt{2}}$ 衰减而不是 $e^{-x^2/(2\sigma^2)}$，把 $P(|X - \mu| > 3\sigma) = e^{-3\sqrt{2}} \approx 1.43\%$ 放在 $3\sigma$ 之外，而高斯是 $0.27\%$（重 $5.3\times$）：

@distributions-laplace

::: {.d2l-note}
**为什么平方损失对离群点敏感：** 在一个 $10\sigma$ 离群点上，高斯负对数似然招致惩罚 $\frac{1}{2}(10)^2 = 50$，而拉普拉斯负对数似然招致 $10\sqrt{2} \approx 14.1$，并且具有有界的常数梯度 $\pm 1/b$。
:::
:::

::: {.slide title="多元高斯与特征椭球（The Multivariate Gaussian and Eigen-Ellipsoids）"}
[相关随机向量的几何]{.kicker}

::: {.cols .vc}
::: {.col}
- $\mathbb{R}^d$ 里的向量 $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$，具有对称正定协方差 $\boldsymbol{\Sigma} \succ \mathbf{0}$，密度为：
  $$p(\mathbf{x}) = \frac{1}{(2\pi)^{d/2}|\boldsymbol{\Sigma}|^{1/2}}\exp\!\left(-\frac{1}{2}(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu})\right)$$
- **谱对角化：** 写下 $\boldsymbol{\Sigma} = \mathbf{V}\mathrm{diag}(\gamma_1, \dots, \gamma_d)\mathbf{V}^\top$ 并旋转到 $\mathbf{u} = \mathbf{V}^\top(\mathbf{x} - \boldsymbol{\mu})$，把指数解耦成独立的一维高斯：
  $$(\mathbf{x}-\boldsymbol{\mu})^\top\boldsymbol{\Sigma}^{-1}(\mathbf{x}-\boldsymbol{\mu}) = \sum_{i=1}^d \frac{u_i^2}{\gamma_i}$$
- **贯穿例子 $\boldsymbol{\Sigma} = \begin{pmatrix}2&1\\1&2\end{pmatrix}$：** 特征向量 $\mathbf{v}_{1,2} = \frac{1}{\sqrt{2}}(1, \pm 1)^\top$ 具有特征值 $\gamma_1 = 3, \gamma_2 = 1$（$45^\circ$ 椭圆，半轴 $\propto \sqrt{3} : 1$）。
:::

::: {.col .fig}
@fig:mdl-prob-mvn-contours
:::
:::
:::

::: {.slide title="线性映射与 Cholesky 重参数化（Linear Maps and the Cholesky Reparameterization）"}
[仿射封闭与相关向量采样]{.kicker}

**命题（仿射封闭）：** 若 $\mathbf{x} \sim \mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$ 在 $\mathbb{R}^d$ 里，并且 $\mathbf{A} \in \mathbb{R}^{m \times d}$ 具有满行秩 $m \le d$，则

$$\mathbf{A}\mathbf{x} + \mathbf{b} \sim \mathcal{N}\bigl(\mathbf{A}\boldsymbol{\mu} + \mathbf{b},\ \mathbf{A}\boldsymbol{\Sigma}\mathbf{A}^\top\bigr)$$

- **经由 Cholesky 分解采样（$\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$）：** 抽取标准正态噪声 $\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}_d)$ 并令 $\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{z}$，其中 $\mathbf{L}$ 是下三角的（$\mathbf{L}\mathbf{I}\mathbf{L}^\top = \boldsymbol{\Sigma}$）。对 $\boldsymbol{\Sigma} = \begin{pmatrix}2&1\\1&2\end{pmatrix}$，$\mathbf{L} = \begin{pmatrix}\sqrt{2} & 0 \\ 1/\sqrt{2} & \sqrt{3/2}\end{pmatrix}$。
- **变分自编码器重参数化技巧：** 因为对固定的 $\mathbf{z}$，$\mathbf{x} = \boldsymbol{\mu} + \mathbf{L}\mathbf{z}$ 关于 $\boldsymbol{\mu}$ 与 $\mathbf{L}$ 可微，梯度干净地穿过随机高斯层反向传播。

@!distributions-mvn
:::

::: {.slide title="对高斯条件化就是线性回归（Conditioning a Gaussian Is Linear Regression）"}
[正交残差技巧与 Schur 补]{.kicker}

把 $\mathbf{x} = (\mathbf{x}_1, \mathbf{x}_2)$ 分块，均值为 $(\boldsymbol{\mu}_1, \boldsymbol{\mu}_2)$，分块协方差为 $\boldsymbol{\Sigma} = \begin{pmatrix}\boldsymbol{\Sigma}_{11} & \boldsymbol{\Sigma}_{12} \\ \boldsymbol{\Sigma}_{21} & \boldsymbol{\Sigma}_{22}\end{pmatrix}$。选择回归矩阵 $\mathbf{B} = \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}$，使残差 $\mathbf{r} = \mathbf{x}_1 - \mathbf{B}\mathbf{x}_2$ 与 $\mathbf{x}_2$ 不相关：

$$\mathrm{Cov}(\mathbf{r}, \mathbf{x}_2) = \boldsymbol{\Sigma}_{12} - \mathbf{B}\boldsymbol{\Sigma}_{22} = \mathbf{0} \implies \mathbf{r} \perp \mathbf{x}_2 \quad \text{(by joint Gaussianity!)}$$

- 由于 $\mathbf{x}_1 = \mathbf{r} + \mathbf{B}\mathbf{x}_2$ 并且 $\mathbf{r} \perp \mathbf{x}_2$，对 $\mathbf{x}_2$ 条件化不过是把 $\mathbf{r}$ 平移 $\mathbf{B}\mathbf{x}_2$，得到 $\mathbf{x}_1 \mid \mathbf{x}_2 \sim \mathcal{N}(\boldsymbol{\mu}_{1\mid 2}, \boldsymbol{\Sigma}_{1\mid 2})$：
  $$\boldsymbol{\mu}_{1\mid 2} = \boldsymbol{\mu}_1 + \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}(\mathbf{x}_2 - \boldsymbol{\mu}_2), \qquad \boldsymbol{\Sigma}_{1\mid 2} = \boldsymbol{\Sigma}_{11} - \boldsymbol{\Sigma}_{12}\boldsymbol{\Sigma}_{22}^{-1}\boldsymbol{\Sigma}_{21}$$
- **贯穿例子（$x_2 = 2$，$B = 1/2$）：** $x_1 \mid x_2 = 2 \sim \mathcal{N}\!\left(0 + \frac{1}{2}(2),\ 2 - \frac{1^2}{2}\right) = \mathcal{N}\!\left(1,\ \frac{3}{2}\right)$：

@!mdl-distributions-conditioning
:::

::: {.slide title="概念检查：泊松等待、中心极限定理与条件化（Concept Check: Poisson Waits, CLT & Conditioning）"}
[检查你的理解]{.kicker}

用分布目录里的三个计算检验你的直觉：

1. **泊松计数对指数等待：** 请求以泊松速率 $\lambda = 4$ 每分钟到达。寂静一分钟（$0$ 次请求）的概率是什么，以及等待下一个请求超过 $30$ 秒（$t = 0.5\text{ min}$）的概率是什么？
2. **二元高斯条件化：** 设 $(X_1, X_2)$ 联合高斯，均值为 $\mathbf{0}$，单位方差 $\Sigma_{11} = \Sigma_{22} = 1$，相关系数 $\rho \in (-1, 1)$。条件分布 $X_1 \mid X_2 = x_2$ 是什么？
3. **为什么联合高斯性要紧：** 若 $Z \sim \mathcal{N}(0, 1)$ 并且 $S \in \{\pm 1\}$ 是一个公平随机符号，则 $Z$ 与 $Y = SZ$ 在边缘上都是 $\mathcal{N}(0, 1)$，并且 $\mathrm{Cov}(Y, Z) = 0$。为什么 $Y \mid Z = 2$ 不服从 $\mathcal{N}(0, 1)$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $P(N(1) = 0) = \mathbf{e^{-4} \approx 0.0183}$。等待超过 $t = 0.5\text{ min}$ 是事件 $N(0.5) = 0$，其概率为 $e^{-4(0.5)} = \mathbf{e^{-2} \approx 0.1353}$。
2. 这里 $B = \Sigma_{12}\Sigma_{22}^{-1} = \rho$，因此 **$X_1 \mid X_2 = x_2 \sim \mathcal{N}(\rho x_2,\ 1 - \rho^2)$**。注意条件方差 $1 - \rho^2$ 从不依赖观测值 $x_2$。
3. $(Y, Z)$ **不是联合高斯的**（全部质量坐在两条直线 $y = \pm z$ 上）。给定 $Z = 2$，$Y$ 只能取值 $+2$ 或 $-2$，各以概率 $1/2$。
:::
:::

::: {.slide title="小结：离散概率分布（Summary: Discrete Probability Distributions）"}
[要点（第一部分）]{.kicker}

| 分布 | 概率质量函数 $P(X = k)$ | 均值 $\mathbb{E}[X]$ | 方差 $\mathrm{Var}(X)$ | 深度学习与建模角色 |
| :--- | :--- | :--- | :--- | :--- |
| **$\mathrm{Bernoulli}(p)$** | $p^x(1-p)^{1-x}$，$x \in \{0,1\}$ | $p$ | $p(1-p)$ | 二元分类与二元交叉熵 |
| **$\mathrm{Binomial}(n, p)$** | $\binom{n}{k}p^k(1-p)^{n-k}$ | $np$ | $np(1-p)$ | $n$ 个样本的测试集上的正确预测 |
| **$\mathrm{Poisson}(\lambda)$** | $\lambda^k e^{-\lambda}/k!$，$k \ge 0$ | $\lambda$ | $\lambda$ | 稀有事件到达计数与计数回归 |
| **$\mathrm{Categorical}(\mathbf{p})$** | $p_k = e^{z_k}/\sum_j e^{z_j}$ | $\mathbf{p}$（独热） | $\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ | 多类 softmax 与大语言模型（large language model, LLM）词元预测 |
| **$\mathrm{Multinomial}(n, \mathbf{p})$** | $\frac{n!}{x_1!\cdots x_K!}\prod_{k=1}^K p_k^{x_k}$ | $n\mathbf{p}$ | $n(\mathrm{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)$ | 词袋直方图与类别计数清点 |
| **$\mathrm{Unif}\{1, \dots, n\}$** | $1/n$ | $\frac{n+1}{2}$ | $\frac{n^2 - 1}{12}$ | 随机小批量索引与打乱 |
:::

::: {.slide title="小结：连续概率分布（Summary: Continuous Probability Distributions）"}
[要点（第二部分）]{.kicker}

| 分布 | 密度 $p(x)$ | 均值 $\mathbb{E}[X]$ | 方差 $\mathrm{Var}(X)$ | 深度学习与建模角色 |
| :--- | :--- | :--- | :--- | :--- |
| **$\mathrm{Exp}(\lambda)$** | $\lambda e^{-\lambda t}$（$t \ge 0$） | $1/\lambda$ | $1/\lambda^2$ | 无记忆的到达间隔等待时间 |
| **$\mathrm{Gamma}(\alpha, \beta)$** | $\frac{\beta^\alpha t^{\alpha-1}e^{-\beta t}}{\Gamma(\alpha)}$（$t > 0$） | $\alpha/\beta$ | $\alpha/\beta^2$ | $\alpha$ 次等待之和；速率的共轭先验 |
| **$\mathrm{Unif}(a, b)$** | $[a, b]$ 上 $\frac{1}{b-a}$ | $\frac{a+b}{2}$ | $\frac{(b-a)^2}{12}$ | 逆变换采样的基础随机数种子 |
| **$\mathcal{N}(\mu, \sigma^2)$** | $\frac{1}{\sqrt{2\pi\sigma^2}}e^{-(x-\mu)^2/(2\sigma^2)}$ | $\mu$ | $\sigma^2$ | 中心极限定理极限、平方误差损失与权重初始化 |
| **$\mathrm{Laplace}(\mu, b)$** | $\frac{1}{2b}e^{-\|x-\mu\|/b}$ | $\mu$ | $2b^2$ | 稳健的 $L_1$ / MAE 损失与 LASSO $\ell_1$ 稀疏性 |
| **$\mathcal{N}(\boldsymbol{\mu}, \boldsymbol{\Sigma})$** | $(2\pi)^{-d/2}\|\boldsymbol{\Sigma}\|^{-1/2}e^{-\frac{1}{2}\|\mathbf{x}-\boldsymbol{\mu}\|_{\boldsymbol{\Sigma}^{-1}}^2}$ | $\boldsymbol{\mu}$ | $\boldsymbol{\Sigma}$ | 变分自编码器 Cholesky 重参数化与高斯过程条件化 |
:::
