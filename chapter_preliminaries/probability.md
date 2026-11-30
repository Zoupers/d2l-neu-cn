```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 概率与统计（Probability and Statistics）
:label:`sec_prob`

机器学习（machine learning）处理的就是不确定性下的推理：预测一位患者心脏病发作的可能性有多大，判断一次传感器读数是否异常，或者分辨准确率（accuracy）从 $0.90$（$230/256$ 张测试图像）变到下一批小批量（minibatch）上的 $0.87$，究竟是真实的变化，还是随机抽样（sampling）的波动。

概率论最干净的思想实验仍然是抛硬币：如果一枚硬币在 $100$ 次投掷中有 $56$ 次正面朝上，我们是否应当怀疑它有偏（biased）？即便公平（fair）的硬币也很少恰好正面朝上 $50$ 次，因此必须追问，$6$ 次正面的偏离是否已经大于偶然性通常会造成的偏离。*概率*（probability）从已知的模型（model）——一枚公平硬币——正向推出各结果的可能性；*统计学*（statistics）则从观测数据（$100$ 次投掷中有 $56$ 次正面）反向推断底层过程的性质。

在本节中，我们模拟抛硬币来观察抽样波动如何展开，引入样本空间（sample space）、事件（event）、随机变量（random variable）、联合分布（joint distribution）与独立性（independence），并经由期望（expectation）与方差（variance）推导*标准误*（standard error）$\sigma/\sqrt{n}$，以回答抛硬币的问题。随后，我们在一项两步的医学诊断检测上展开条件概率（conditional probability）与贝叶斯定理（Bayes' theorem）。

```{.python .input #probability-probability-and-statistics}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #probability-probability-and-statistics}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #probability-probability-and-statistics}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #probability-probability-and-statistics}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #probability-probability-and-statistics-1}
%%tab mxnet, jax
import random
```

```{.python .input #probability-probability-and-statistics-1}
%%tab pytorch
import random
from torch.distributions.multinomial import Multinomial
```

```{.python .input #probability-probability-and-statistics-1}
%%tab tensorflow
import random
from tensorflow_probability import distributions as tfd
```

## 抽样（Sampling）

### 模拟抛硬币（Simulated Coin Tosses）

对于一枚*公平*硬币，正面与反面的对称性意味着 $P(\textrm{heads}) = 0.5$。从一个随机过程抽取实现（realization）称为*抽样*：下面先模拟 $100$ 次投掷，方法是检验来自 $[0, 1)$ 的均匀（uniform）抽取是否超过 $0.5$，再用本框架（framework）的*多项分布*（multinomial）采样器，取 $n = 100$、概率为 $(0.5, 0.5)$：

```{.python .input #probability-a-simple-example-tossing-coins-1}
num_tosses = 100
heads = sum([random.random() > 0.5 for _ in range(num_tosses)])
tails = num_tosses - heads
print("heads, tails: ", [heads, tails])
```

:begin_tab:`jax`
在 JAX 中，我们把一个以 `random` 为种子的显式伪随机数生成器（pseudorandom number generator, PRNG）密钥拆开，使每次运行都产生新的计数。
:end_tab:

```{.python .input #probability-a-simple-example-tossing-coins-2}
%%tab mxnet
fair_probs = [0.5, 0.5]
mnp.random.multinomial(100, fair_probs)
```

```{.python .input #probability-a-simple-example-tossing-coins-2}
%%tab pytorch
fair_probs = torch.tensor([0.5, 0.5])
Multinomial(100, fair_probs).sample()
```

```{.python .input #probability-a-simple-example-tossing-coins-2}
%%tab tensorflow
fair_probs = tf.constant([0.5, 0.5])
tfd.Multinomial(100, probs=fair_probs).sample()
```

```{.python .input #probability-a-simple-example-tossing-coins-2}
%%tab jax
key = jax.random.key(random.getrandbits(32))  # A new seed on each run
key, subkey = jax.random.split(key)
fair_probs = jnp.array([0.5, 0.5])
jax.random.multinomial(subkey, 100, fair_probs)
```

### 频率与概率（Frequencies and Probabilities）

把观测到的计数除以 $n$，就得到经验*频率*（empirical frequency）$\hat{p}$，它是真实概率 $p = P(\textrm{heads}) = 0.5$ 的*估计量*（estimator）。把这次 100 次投掷的实验同时重复五次，会得到一个 $5 \times 2$ 的经验频率矩阵，这些频率在 $0.5$ 附近有明显的波动：

```{.python .input #probability-a-simple-example-tossing-coins-3}
%%tab mxnet
mnp.random.multinomial(100, fair_probs, size=5) / 100
```

```{.python .input #probability-a-simple-example-tossing-coins-3}
%%tab pytorch
Multinomial(100, fair_probs).sample((5,)) / 100
```

```{.python .input #probability-a-simple-example-tossing-coins-3}
%%tab tensorflow
tfd.Multinomial(100, probs=fair_probs).sample(5) / 100
```

```{.python .input #probability-a-simple-example-tossing-coins-3}
%%tab jax
key, subkey = jax.random.split(key)
jax.random.multinomial(subkey, 100, fair_probs, shape=(5,)) / 100
```

把样本量增大一百倍、达到 $n = 10{,}000$ 次投掷，会使典型的抽样误差缩小 $\sqrt{100} = 10$ 倍，从而把正面与反面的经验频率拉得更接近 $(0.5, 0.5)$：

```{.python .input #probability-a-simple-example-tossing-coins-4}
%%tab mxnet
mnp.random.multinomial(10000, fair_probs) / 10000
```

```{.python .input #probability-a-simple-example-tossing-coins-4}
%%tab pytorch
Multinomial(10000, fair_probs).sample() / 10000
```

```{.python .input #probability-a-simple-example-tossing-coins-4}
%%tab tensorflow
tfd.Multinomial(10000, probs=fair_probs).sample() / 10000
```

```{.python .input #probability-a-simple-example-tossing-coins-4}
%%tab jax
key, subkey = jax.random.split(key)
jax.random.multinomial(subkey, 10000, fair_probs) / 10000
```

用 `cumsum` 跟踪从 $1$ 到 $10{,}000$ 每一次投掷之后的累积频率，说明了*大数定律*（law of large numbers）（:numref:`sec_mdl-statistics`），它保证当 $n \to \infty$ 时 $\hat{p} \to p$：

```{.python .input #probability-a-simple-example-tossing-coins-5}
%%tab mxnet
n = 10000
tosses = (mnp.random.uniform(size=n) < 0.5).astype(mnp.float32)  # 1 is heads
estimates = tosses.cumsum() / mnp.arange(1, n + 1)
d2l.plot(mnp.arange(1, n + 1), [estimates, mnp.full(n, 0.5)], 'tosses',
         'frequency of heads', legend=['running frequency', 'P(heads)'],
         xscale='log', figsize=(4.5, 3))
```

```{.python .input #probability-a-simple-example-tossing-coins-5}
%%tab pytorch
n = 10000
tosses = (torch.rand(n) < 0.5).to(torch.float32)  # 1 is heads, 0 is tails
estimates = tosses.cumsum(dim=0) / torch.arange(1, n + 1)
d2l.plot(torch.arange(1, n + 1), [estimates, torch.full((n,), 0.5)],
         'tosses', 'frequency of heads',
         legend=['running frequency', 'P(heads)'], xscale='log',
         figsize=(4.5, 3))
```

```{.python .input #probability-a-simple-example-tossing-coins-5}
%%tab tensorflow
n = 10000
tosses = tf.cast(tf.random.uniform((n,)) < 0.5, tf.float32)  # 1 is heads
estimates = tf.cumsum(tosses) / tf.range(1, n + 1, dtype=tf.float32)
d2l.plot(tf.range(1, n + 1), [estimates, tf.fill((n,), 0.5)], 'tosses',
         'frequency of heads', legend=['running frequency', 'P(heads)'],
         xscale='log', figsize=(4.5, 3))
```

```{.python .input #probability-a-simple-example-tossing-coins-5}
%%tab jax
n = 10000
key, subkey = jax.random.split(key)
tosses = jax.random.uniform(subkey, (n,)) < 0.5  # True is heads
estimates = tosses.cumsum() / jnp.arange(1, n + 1)
d2l.plot(jnp.arange(1, n + 1), [estimates, jnp.full(n, 0.5)], 'tosses',
         'frequency of heads', legend=['running frequency', 'P(heads)'],
         xscale='log', figsize=(4.5, 3))
```

要知道 $\hat{p}$ *以多快的速度*稳定下来，以及 $56/100$ 是否可疑，我们现在把随机变量及其散布形式化。

## 事件与随机变量（Events and Random Variables）

### 样本空间与事件（Sample Spaces and Events）

随机实验一切可能结果的集合，就是它的*样本空间* $\mathcal{S}$（掷一次骰子时，$\mathcal{S} = \{1, 2, 3, 4, 5, 6\}$）。*事件*是任一子集 $\mathcal{A} \subseteq \mathcal{S}$（例如“掷出偶数”，$\mathcal{A} = \{2, 4, 6\}$，或者“至少为 $5$”，$\mathcal{B} = \{5, 6\}$）。*概率*函数 $P$ 依照柯尔莫哥洛夫（Kolmogorov）的三条公理 :cite:`Kolmogorov.1933`，给每一个事件 $\mathcal{A} \subseteq \mathcal{S}$ 指定一个实数：

* **非负性（nonnegativity）：**$P(\mathcal{A}) \geq 0$；
* **规范性（normalization）：**$P(\mathcal{S}) = 1$；
* **可数可加性（countable additivity）：**对于互斥（mutually exclusive）的事件 $\mathcal{A}_1, \mathcal{A}_2, \ldots$（当 $i \neq j$ 时 $\mathcal{A}_i \cap \mathcal{A}_j = \emptyset$），$P(\bigcup_i \mathcal{A}_i) = \sum_i P(\mathcal{A}_i)$。

由这些公理可以得到补事件规则（complement rule）$P(\mathcal{A}') = 1 - P(\mathcal{A})$、$P(\emptyset) = 0$，以及容斥公式（inclusion–exclusion formula）（:numref:`fig_prob_venn`）：

$$P(\mathcal{A} \cup \mathcal{B}) = P(\mathcal{A}) + P(\mathcal{B}) - P(\mathcal{A} \cap \mathcal{B}).$$

![样本空间 $\mathcal{S}$ 中的两个事件 $\mathcal{A}$ 与 $\mathcal{B}$。和 $P(\mathcal{A}) + P(\mathcal{B})$ 把重叠部分 $\mathcal{A} \cap \mathcal{B}$ 计算了两次。](../img/probability-venn.svg)
:label:`fig_prob_venn`

### 随机变量与分布（Random Variables and Distributions）

*随机变量* $X$ 把 $\mathcal{S}$ 中的结果映射为数值（例如，$100$ 次抛硬币中的正面次数，把 $2^{100}$ 条序列（sequence）映射到 $\{0, \ldots, 100\}$）。*离散*（discrete）随机变量给每个取值 $v$ 指定概率质量（probability mass）$P(X = v)$（这就是它的*分布*（distribution）$P(X)$）。*连续*（continuous）随机变量（例如一个人的精确身高）则改由*概率密度*（probability density）$p(x)$ 来描述（:numref:`fig_prob_density`），落入 $[a, b]$ 的概率是密度曲线下的面积，$P(a \leq X \leq b) = \int_a^b p(x)\,dx$（:numref:`sec_mdl-random_variables`）。

![离散随机变量把概率放在各个单独的取值上（左）。连续随机变量具有密度，一个区间的概率就是密度曲线下的面积（右）。](../img/probability-density.svg)
:label:`fig_prob_density`

### 联合分布、边缘分布与独立分布（Joint, Marginal, and Independent Distributions）

两个随机变量的*联合分布* $P(X = x, Y = y)$ 给出 $X = x$ 与 $Y = y$ 同时发生的概率。例如，在随机的一天里，下雨（$X$）与带伞（$Y$）：

| $P(X, Y)$ | 带伞 | 不带伞 |
|:--|--:|--:|
| 下雨 | 0.25 | 0.05 |
| 不下雨 | 0.10 | 0.60 |

把其中一个变量加总去掉，就恢复另一个变量的*边缘分布*（marginal distribution）（*边缘化*（marginalization），:numref:`fig_prob_joint`）：

$$P(X = x) = \sum_y P(X = x, Y = y),$$

因此 $P(\textrm{rain}) = 0.25 + 0.05 = 0.30$，而 $P(\textrm{umbrella}) = 0.25 + 0.10 = 0.35$。

![联合分布 $P(X, Y)$ 排成一张表。把一行或一列加总，就得到边缘分布。把一行除以它的和，就得到条件分布（conditional distribution），这里是 $P(Y \mid X = x_2)$。](../img/probability-joint-grid.svg)
:label:`fig_prob_joint`

两个随机变量 $X$ 与 $Y$ 是*独立*的（$X \perp Y$），如果它们的联合分布分解成各自边缘分布的乘积：

$$P(X, Y) = P(X) P(Y).$$

相继的抛硬币是独立的，而下雨与雨伞则不是（$0.25 \neq 0.30 \cdot 0.35 = 0.105$）。

## 期望与方差（Expectation and Variance）

### 期望（Expectation）

离散随机变量 $X$ 的*期望*（或*均值*（mean））是它按概率加权的平均：

$$\mathbb{E}[X] = \sum_x x \, P(X = x),$$

并且对任意函数 $f$，有 $\mathbb{E}[f(X)] = \sum_x f(x)\,P(X = x)$。一项投资以概率 $0.5$ 返回 $0\times$、以概率 $0.4$ 返回 $2\times$、以概率 $0.1$ 返回 $10\times$，则 $\mathbb{E}[X] = 0.5(0) + 0.4(2) + 0.1(10) = 1.8$。对于抛硬币的指示变量（indicator）$X = \mathbf{1}(\textrm{heads}) \in \{0, 1\}$，$\mathbb{E}[X] = 1\cdot p + 0\cdot(1-p) = p$。

期望始终是*线性*（linear）的：无论 $X$ 与 $Y$ 是否独立，$\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$ 都成立。因此，样本频率 $\hat{p} = \frac{1}{n}\sum_{i=1}^n X_i$ 满足 $\mathbb{E}[\hat{p}] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[X_i] = p$，从而使 $\hat{p}$ 成为 $p$ 的*无偏*（unbiased）估计量。

### 方差与独立变量之和（Variance and Sums of Independent Variables）

为了度量围绕 $\mu = \mathbb{E}[X]$ 的散布，*方差*对平方偏差取平均，而*标准差*（standard deviation）$\sigma = \sqrt{\textrm{Var}(X)}$ 把单位恢复成原来的单位：

$$\textrm{Var}(X) = \mathbb{E}\left[(X - \mu)^2\right] = \mathbb{E}[X^2] - \mu^2, \qquad \textrm{Var}(aX + b) = a^2\,\textrm{Var}(X).$$

对我们的投资，$\mathbb{E}[X^2] = 0.5(0) + 0.4(4) + 0.1(100) = 11.6$，因此 $\textrm{Var}(X) = 11.6 - 1.8^2 = 8.36$（$\sigma \approx 2.9$）。对于单次抛硬币的指示变量 $X \in \{0, 1\}$，有 $X^2 = X$，因此 $\textrm{Var}(X) = p - p^2 = p(1 - p)$，它在 $p = 0.5$ 时达到最大值 $1/4$。像 :numref:`sec_pandas` 中那样，用 $n$ 个观测围绕其样本均值来估计方差时，除以 $n - 1$（*贝塞尔校正*（Bessel's correction））可以补偿除以 $n$ 所带来的轻微向下偏倚。

对两个随机变量之和，把 $\mathbb{E}[(X - \mu_X + Y - \mu_Y)^2]$ 展开，得到

$$
\begin{aligned}
\textrm{Var}(X + Y) &= \textrm{Var}(X) + \textrm{Var}(Y) + 2\,\textrm{Cov}(X, Y), \\
\textrm{Cov}(X, Y) &= \mathbb{E}\left[(X - \mu_X)(Y - \mu_Y)\right],
\end{aligned}
$$

其中*协方差*（covariance）$\textrm{Cov}(X, Y)$ 与无量纲的*相关系数*（correlation）$\rho = \textrm{Cov}(X, Y)/(\sigma_X\sigma_Y) \in [-1, 1]$ 度量线性的协同变动（:numref:`fig_prob_covariance`）。更一般地，对于均值为 $\boldsymbol{\mu} = \mathbb{E}[\mathbf{x}]$ 的随机向量（random vector）$\mathbf{x} \in \mathbb{R}^d$，把全部成对协方差 $\Sigma_{ij} = \textrm{Cov}(x_i, x_j)$ 收集起来，就构成对称的 $d \times d$ *协方差矩阵* $\boldsymbol{\Sigma} = \mathbb{E}[(\mathbf{x}-\boldsymbol{\mu})(\mathbf{x}-\boldsymbol{\mu})^\top]$，并且任一线性组合 $\mathbf{v}^\top\mathbf{x}$ 的方差为 $\textrm{Var}(\mathbf{v}^\top\mathbf{x}) = \mathbf{v}^\top\boldsymbol{\Sigma}\mathbf{v}$。

![三对随机变量的样本，协方差分别为正、接近于零和负。](../img/probability-covariance.svg)
:label:`fig_prob_covariance`

当 $X$ 与 $Y$ *独立*时，它们的期望可以分解，于是 $\textrm{Cov}(X, Y) = \mathbb{E}[X - \mu_X]\mathbb{E}[Y - \mu_Y] = 0$，并且**独立变量的方差可以相加**：

$$\textrm{Var}(X + Y) = \textrm{Var}(X) + \textrm{Var}(Y).$$

然而，协方差为零并不意味着独立：若 $X$ 以相等的概率取值 $-1, 0, +1$，且 $Y = X^2$，则 $Y$ 完全由 $X$ 决定，但由对称性有 $\mathbb{E}[X] = 0$ 以及 $\mathbb{E}[XY] = \mathbb{E}[X^3] = 0$，从而 $\textrm{Cov}(X, Y) = 0$。

## 估计误差（Estimation Error）

### 频率的标准误（The Standard Error of a Frequency）

因为 $n$ 次独立的抛硬币各自具有方差 $p(1 - p)$，它们的和具有方差 $np(1 - p)$，而除以 $n$ 会把方差乘上 $1/n^2$：

$$\textrm{Var}(\hat{p}) = \frac{p(1-p)}{n}.$$
:eqlabel:`eq_prob_var_phat`

取平方根，就得到 $\hat{p}$ 的*标准误*：$\sqrt{p(1-p)/n}$。对于公平硬币（$p = 0.5$），它等于 $0.5/\sqrt{n}$（$n = 100$ 时为 $0.05$；$n = 10{,}000$ 时为 $0.005$）。由于收敛速率是 $1/\sqrt{n}$，把误差减半需要 $4\times$ 的数据。更一般地，任意 $n$ 次方差为 $\sigma^2$ 的独立抽取，其平均值的标准误是 $\sigma/\sqrt{n}$。在每个 $n \in \{10, 100, 1000, 10000\}$ 上模拟 $1000$ 次重复，证实了那条斜率为 $-1/2$ 的 $0.5/\sqrt{n}$ 直线：

```{.python .input #probability-a-simple-example-tossing-coins-6}
%%tab mxnet
ns = [10, 100, 1000, 10000]
stds = [float((mnp.random.uniform(size=(1000, n)) < 0.5)
              .astype(mnp.float32).mean(axis=1).std()) for n in ns]
d2l.plot(ns, [stds, [0.5 / n ** 0.5 for n in ns]], 'tosses n',
         'std of frequency', legend=['simulation', r'$0.5/\sqrt{n}$'],
         xscale='log', yscale='log', fmts=('o', '-'))
```

```{.python .input #probability-a-simple-example-tossing-coins-6}
%%tab pytorch
ns = [10, 100, 1000, 10000]
stds = [float((torch.rand(1000, n) < 0.5).to(torch.float32)
              .mean(dim=1).std()) for n in ns]
d2l.plot(ns, [stds, [0.5 / n ** 0.5 for n in ns]], 'tosses n',
         'std of frequency', legend=['simulation', r'$0.5/\sqrt{n}$'],
         xscale='log', yscale='log', fmts=('o', '-'))
```

```{.python .input #probability-a-simple-example-tossing-coins-6}
%%tab tensorflow
ns = [10, 100, 1000, 10000]
stds = [float(tf.math.reduce_std(tf.reduce_mean(
    tf.cast(tf.random.uniform((1000, n)) < 0.5, tf.float32), axis=1)))
    for n in ns]
d2l.plot(ns, [stds, [0.5 / n ** 0.5 for n in ns]], 'tosses n',
         'std of frequency', legend=['simulation', r'$0.5/\sqrt{n}$'],
         xscale='log', yscale='log', fmts=('o', '-'))
```

```{.python .input #probability-a-simple-example-tossing-coins-6}
%%tab jax
ns = [10, 100, 1000, 10000]
key, *subkeys = jax.random.split(key, len(ns) + 1)
stds = [float((jax.random.uniform(k, (1000, n)) < 0.5).mean(axis=1).std())
        for k, n in zip(subkeys, ns)]
d2l.plot(ns, [stds, [0.5 / n ** 0.5 for n in ns]], 'tosses n',
         'std of frequency', legend=['simulation', r'$0.5/\sqrt{n}$'],
         xscale='log', yscale='log', fmts=('o', '-'))
```

### 偏倚与不确定性的检验（Testing for Bias and Uncertainty）

现在可以回答抛硬币的问题了。在 $100$ 次投掷中，$\hat{p} = 0.56$ 距离 $0.5$ 有 $0.06 / 0.05 = 1.2$ 个标准误；在 $10{,}000$ 次投掷中，同一个频率 $\hat{p} = 0.56$（$5{,}600$ 次正面）则远离了 $0.06 / 0.005 = 12$ 个标准误。模拟 $1000$ 次公平硬币实验，可以看出一枚公平硬币至少偏离这么远的机会有多大（由此估计*p 值*（p-value））：

```{.python .input #probability-is-the-coin-biased}
%%tab mxnet
def fraction_as_far(heads, n, num_experiments=1000):
    """Fraction of fair-coin experiments at least as far from n/2 as heads."""
    tosses = mnp.random.uniform(size=(num_experiments, n)) < 0.5
    counts = tosses.astype(mnp.float32).sum(axis=1)
    return (mnp.abs(counts - n / 2) >= abs(heads - n / 2)).mean()

fraction_as_far(56, 100), fraction_as_far(5600, 10000)
```

```{.python .input #probability-is-the-coin-biased}
%%tab pytorch
def fraction_as_far(heads, n, num_experiments=1000):
    """Fraction of fair-coin experiments at least as far from n/2 as heads."""
    counts = (torch.rand(num_experiments, n) < 0.5).sum(dim=1)
    far = (counts - n / 2).abs() >= abs(heads - n / 2)
    return far.to(torch.float32).mean()

fraction_as_far(56, 100), fraction_as_far(5600, 10000)
```

```{.python .input #probability-is-the-coin-biased}
%%tab tensorflow
def fraction_as_far(heads, n, num_experiments=1000):
    """Fraction of fair-coin experiments at least as far from n/2 as heads."""
    tosses = tf.random.uniform((num_experiments, n)) < 0.5
    counts = tf.reduce_sum(tf.cast(tosses, tf.float32), axis=1)
    far = tf.abs(counts - n / 2) >= abs(heads - n / 2)
    return tf.reduce_mean(tf.cast(far, tf.float64))  # no float32 print noise

float(fraction_as_far(56, 100)), float(fraction_as_far(5600, 10000))
```

```{.python .input #probability-is-the-coin-biased}
%%tab jax
def fraction_as_far(key, heads, n, num_experiments=1000):
    """Fraction of fair-coin experiments at least as far from n/2 as heads."""
    counts = (jax.random.uniform(key, (num_experiments, n)) < 0.5).sum(axis=1)
    far = jnp.abs(counts - n / 2) >= abs(heads - n / 2)
    return far.sum().item() / num_experiments

key, k1, k2 = jax.random.split(key, 3)
fraction_as_far(k1, 56, 100), fraction_as_far(k2, 5600, 10000)
```

在公平硬币的 100 次投掷实验中，大约四分之一会偏离 $6$ 次或更多正面，因此 $56/100$ 并不是有偏的迹象；而在 $1000$ 次公平硬币的 10,000 次投掷实验中，没有一次接近 $5{,}600$。两条一般性的定理量化了这些尾部概率：*切比雪夫不等式*（Chebyshev's inequality）（:numref:`sec_mdl-random_variables`）保证，对任何方差有限的分布，都有 $P(|X - \mu| \geq k\sigma) \leq 1/k^2$；而*中心极限定理*（central limit theorem）（:numref:`sec_mdl-distributions`）表明，独立抽取的平均值会趋近一条高斯（Gaussian）钟形曲线，大约有 $95\%$ 的时间落在 $2$ 个标准误之内。同一套算术也支配着模型评估：真实准确率为 $0.9$ 的分类器（classifier），在单批 $256$ 张图像的小批量上，标准误为 $\sqrt{0.9 \cdot 0.1 / 256} \approx 0.019$（因此 $\pm 2\%$ 的摆动只是寻常的噪声（noise）），而在 $10{,}000$ 张图像的测试集（test set）上则为 $0.003$。

最后请注意，收集更多数据会缩小*认知不确定性*（epistemic uncertainty）（即关于模型参数（parameter）$p$ 的不确定性，它按 $1/\sqrt{n}$ 衰减），但永远不会减小*偶然不确定性*（aleatoric uncertainty）（下一次抛硬币本身内在的 50/50 随机性，或者一张本质上就含糊的图像） :cite:`Der-Kiureghian.Ditlevsen.2009`。

## 条件概率（Conditional Probability）

### 条件化、贝叶斯定理与条件独立（Conditioning, Bayes' Theorem, and Conditional Independence）

只考虑 $X = x$（$P(X = x) > 0$）的那些结果，再重新归一化，就定义了给定 $X = x$ 时 $Y = y$ 的*条件概率*：

$$P(Y = y \mid X = x) = \frac{P(X = x, Y = y)}{P(X = x)} \quad \Longrightarrow \quad P(X, Y) = P(Y \mid X) P(X).$$

在我们的天气表里，以下雨为条件，会把下雨那一行 $(0.25, 0.05)$ 除以 $0.30$ 重新缩放，得到 $P(\textrm{umbrella} \mid \textrm{rain}) = 0.25/0.30 \approx 0.83$（而无条件时是 $0.35$）。把联合概率按两种次序写出来，$P(X, Y) = P(Y \mid X)P(X) = P(X \mid Y)P(Y)$，再除以 $P(Y) = \sum_x P(Y \mid X = x)P(X = x)$，就得到*贝叶斯定理* :cite:`Bayes.1763`：

$$P(X \mid Y) = \frac{P(Y \mid X) P(X)}{P(Y)}.$$

对于假设 $H$ 与观测数据 $D$，贝叶斯定理借助*似然*（likelihood）$P(D \mid H)$ 与证据（evidence）$P(D)$ 来更新*先验*（prior）$P(H)$，从而得到*后验*（posterior）$P(H \mid D) \propto P(D \mid H)P(H)$。

两个变量 $X$ 与 $Y$ 在给定 $Z$ 时是*条件独立*（conditionally independent）的（$X \perp Y \mid Z$），如果 $P(X, Y \mid Z) = P(X \mid Z)P(Y \mid Z)$。条件化（conditioning）既可以消除相依（dependence），也可以引入相依（:numref:`fig_prob_explaining_away`）：观测到一个*共同原因*（common cause）$Z$（例如孩子的年龄），会消除鞋码与阅读水平之间的相关；在一条*马尔可夫链*（Markov chain）$X \to Y \to Z$ 中观测当前状态 $Y$，会使过去的 $X$ 与未来的 $Z$ 相互独立；反过来，以一个*共同结果*（common effect）$Z$ 为条件（*解释消除*（explaining away）），会把两个独立的原因耦合起来，例如得知一位住院患者有骨折，就会降低其因肺癌而入院的概率。

![条件化会改变相依关系。共同原因 $Z$ 使 $X$ 与 $Y$ 相依，而观测到 $Z$ 则消除这种相依。在一条链中，给定 $Y$ 时 $X$ 与 $Z$ 相互独立。共同结果 $Z$，一旦观测到 $Z$，就会使其原本独立的原因变得相依。](../img/probability-explaining-away.svg)
:label:`fig_prob_explaining_away`

### 示例：诊断检测（Example: Diagnostic Testing）
:label:`subsec_probability_hiv_app`

设一位患者接受一项 HIV 筛查 $D_1 \in \{0, 1\}$，其真实的 HIV 状态为 $H \in \{0, 1\}$。这项检测的灵敏度（sensitivity）为 $100\%$，假阳性率（false-positive rate）为 $1\%$：

| $P(D_1 \mid H)$ | $H=1$（HIV） | $H=0$（健康） |
|:--|--:|--:|
| 检测呈阳性，$D_1 = 1$ | 1.00 | 0.01 |
| 检测呈阴性，$D_1 = 0$ | 0.00 | 0.99 |

若人群患病率（prevalence）为 $P(H = 1) = 0.0015$（$P(H = 0) = 0.9985$），并且患者检测呈阳性（$D_1 = 1$），边缘化给出 $P(D_1 = 1) = 0.01(0.9985) + 1(0.0015) = 0.011485$，贝叶斯定理给出

$$P(H = 1 \mid D_1 = 1) = \frac{P(D_1=1 \mid H=1) P(H=1)}{P(D_1=1)} = \frac{0.0015}{0.011485} = 0.1306.$$

在 $10{,}000$ 人中（:numref:`fig_prob_natural_freq`），全部 $15$ 名感染者都检测呈阳性，但 $9{,}985$ 名健康人中也有 $1\%$ 呈阳性（$\approx 100$ 次假警报），因此阳性检测里只有 $15 / 115 \approx 13\%$ 是真正的感染。

![这项 HIV 检测施加于 10,000 人。15 名感染者检测呈阳性，9,985 名健康人中也大约有 100 人呈阳性，因此大约 115 个阳性结果里只有 15 个是正确的。](../img/probability-natural-frequencies.svg)
:label:`fig_prob_natural_freq`

现设一项后续检测 $D_2$（$P(D_2 = 1 \mid H = 1) = 0.98$，假阳性率 $P(D_2 = 1 \mid H = 0) = 0.03$）也同样呈阳性。假定 $D_1$ 与 $D_2$ 在给定 $H$ 时条件独立，联合假阳性率就降到 $0.01 \cdot 0.03 = 0.0003$，而灵敏度为 $1 \cdot 0.98 = 0.98$。边缘化给出 $P(D_1 = 1, D_2 = 1) = 0.0003(0.9985) + 0.98(0.0015) = 0.00176955$，贝叶斯定理把感染的后验概率（:numref:`fig_prob_update`）提高到

$$P(H = 1 \mid D_1 = 1, D_2 = 1) = \frac{0.98 \cdot 0.0015}{0.00176955} = 0.8307.$$

模拟两百万名虚拟患者，在 $\approx 3{,}500$ 名双阳性患者上得到的经验比例大约是 $0.82\text{--}0.83$，与精确值 $0.8307$ 的差距落在两个 $\pm 0.006$ 标准误（$\sqrt{0.83 \cdot 0.17 / 3500}$）之内：

![患者感染 HIV 的概率：先验、一次阳性检测之后，以及两次条件独立的阳性检测之后。](../img/probability-bayes-update.svg)
:label:`fig_prob_update`

```{.python .input #probability-worked-example-hiv-testing-1}
%%tab mxnet
n = 2000000
H = mnp.random.uniform(size=n) < 0.0015
D1 = mnp.random.uniform(size=n) < mnp.where(H, 1.00, 0.01)
D2 = mnp.random.uniform(size=n) < mnp.where(H, 0.98, 0.03)
H[D1 & D2].astype(mnp.float32).mean()  # Exact value: 0.8307
```

```{.python .input #probability-worked-example-hiv-testing-1}
%%tab pytorch
n = 2000000
H = torch.rand(n) < 0.0015
D1 = torch.rand(n) < torch.where(H, 1.00, 0.01)
D2 = torch.rand(n) < torch.where(H, 0.98, 0.03)
H[D1 & D2].to(torch.float32).mean()  # Exact value: 0.8307
```

```{.python .input #probability-worked-example-hiv-testing-1}
%%tab tensorflow
n = 2000000
H = tf.random.uniform((n,)) < 0.0015
D1 = tf.random.uniform((n,)) < tf.where(H, 1.00, 0.01)
D2 = tf.random.uniform((n,)) < tf.where(H, 0.98, 0.03)
fraction = tf.reduce_mean(tf.cast(H[D1 & D2], tf.float32))
round(float(fraction), 4)  # Exact value: 0.8307
```

```{.python .input #probability-worked-example-hiv-testing-1}
%%tab jax
n = 2000000
key, k1, k2, k3 = jax.random.split(key, 4)
H = jax.random.uniform(k1, (n,)) < 0.0015
D1 = jax.random.uniform(k2, (n,)) < jnp.where(H, 1.00, 0.01)
D2 = jax.random.uniform(k3, (n,)) < jnp.where(H, 0.98, 0.03)
H[D1 & D2].mean()  # Exact value: 0.8307
```

## 小结

概率从一个模型正向推理，得到各结果的可能性；统计学则从观测数据反向推理，以推断底层过程的性质。建立在柯尔莫哥洛夫三条公理之上的联合分布 $P(X, Y)$，通过把变量加总去掉来做边缘化，并在变量独立时分解为 $P(X)P(Y)$。期望 $\mathbb{E}[X]$ 始终是线性的，而方差 $\textrm{Var}(X) = \mathbb{E}[(X-\mu)^2]$ 在独立变量之间相加，于是 $n$ 次独立抽取的平均值具有标准误 $\sigma/\sqrt{n}$：用标准误来度量偏离，可以看出为什么 $56/100$ 次正面（$1.2$ 个标准误）只是寻常的偶然，而 $5{,}600/10{,}000$（$12$ 个标准误）则是决定性的，也可以看出为什么收集更多数据会按 $1/\sqrt{n}$ 缩小*认知*不确定性，同时让*偶然*不确定性保持不变。最后，贝叶斯定理 $P(H \mid D) = P(D \mid H)P(H)/P(D)$ 根据证据更新先验信念，这解释了为什么针对一种罕见状况的单次阳性检测（患病率 $0.15\%$，假阳性率 $1\%$）只给出 $13.1\%$ 的后验，直到第二次条件独立的检测才把它提高到 $83.1\%$。

## 练习

1. **投资组合的收益与风险。**假设你管理一个由 $n$ 只股票组成的投资组合（portfolio），其收益 $\mathbf{s} \in \mathbb{R}^n$ 是随机的，均值为 $\boldsymbol{\mu} = \mathbb{E}[\mathbf{s}]$，协方差矩阵为 $\boldsymbol{\Sigma}$。你把资本的一个比例 $\alpha_i \geq 0$ 投入股票 $i$，且 $\sum_i \alpha_i = 1$。
    1. 计算投资组合 $\boldsymbol{\alpha}$ 的期望收益，以及该收益的方差。
    1. 假设每只股票的方差都是 $\sigma^2$，并且每对不相同的股票之间的相关系数都是 $\rho \geq 0$。计算各项权重（weight）相等的投资组合 $\alpha_i = 1/n$ 的方差，以及它在 $n \to \infty$ 时的极限。把 $\rho = 0$ 的情形与 :eqref:`eq_prob_var_phat` 相比较。
    1. （可选。）表述一个优化问题：在把方差约束到某个上界之内的同时，最大化期望收益。这就是[马科维茨投资组合](https://en.wikipedia.org/wiki/Markowitz_model)问题 :cite:`Markowitz.1952`。这类约束问题的处理方法在 :numref:`sec_mdl-constrained-optimization-duality` 中展开。

1. [code] **抛硬币估计量的切比雪夫不等式。** :eqref:`eq_prob_var_phat` 给出 $n$ 次投掷之后正面频率 $\hat{p}$ 的方差。
    1. 对于公平硬币且 $n = 100$，用切比雪夫不等式给出 $P(|\hat{p} - p| \geq 0.1)$ 的上界。
    1. 通过模拟 10,000 次重复、每次 100 次投掷来估计同一个概率，把它与该上界比较，并解释两者的差距。
    1. 确定切比雪夫不等式需要多少次投掷，才能对公平硬币保证 $P(|\hat{p} - p| \geq 0.01) \leq 0.05$，并与标准误 $\sqrt{p(1-p)/n}$ 本身等于 $0.01$ 时的那个 $n$ 相比较。

1. **比较两个分类器。** ● 两个分类器在同一个有 $n = 10{,}000$ 张图像的测试集上接受评估。分类器 A 判对了 9,050 张图像，分类器 B 判对了 9,000 张。把这些测试图像看作独立抽取。
    1. 计算每个准确率的标准误。
    1. 假设两个准确率相互独立，计算它们之差的标准误。$0.005$ 的差别与噪声相比算大吗？
    1. 两个准确率是在相同的图像上测得的，因此它们并不独立。设两个分类器在 300 张图像上给出了不同的判断，其中 A 在 175 张上正确，B 在 125 张上正确。对图像 $i$，若只有 A 正确，令 $Z_i = 1$；若只有 B 正确，令 $Z_i = -1$；否则令 $Z_i = 0$。于是准确率之差就是这些 $Z_i$ 的平均。计算这个平均值的标准误，并把它与上一问的答案相比较。
    1. 用 $\textrm{Var}(X - Y) = \textrm{Var}(X) + \textrm{Var}(Y) - 2\,\textrm{Cov}(X, Y)$ 来解释这一差别。两个分类器在同一张图像上是否判断正确，它们之间的协方差取什么符号？为什么？

1. **分解一条链。**设 $X$、$Y$ 与 $Z$ 是随机变量，并且给定 $Y$ 时 $Z$ 条件独立于 $X$，正如 :numref:`fig_prob_explaining_away` 里的那条链。
    1. 把联合概率 $P(X, Y, Z)$ 写成若干因子（factor）的乘积，使得每个因子至多涉及这三个变量中的两个。
    1. 推广到序列 $X_1, \ldots, X_T$，其中每个 $X_t$ 对更早变量的依赖都只通过 $X_{t-1}$。若每个 $X_t$ 取 $k$ 个值，确定这个联合分布需要多少个数？与 $T$ 个此类变量的任意一个联合分布相比又如何？

1. **以共同结果为条件。**投掷两枚独立的公平硬币，令 $X, Y \in \{0, 1\}$ 表示各自是否为正面。令 $Z = \max(X, Y)$ 表示至少有一枚硬币正面朝上。计算 $P(X = 1)$、$P(X = 1 \mid Z = 1)$ 与 $P(X = 1 \mid Z = 1, Y = 1)$。用这些数值判断，在给定 $Z = 1$ 时 $X$ 与 $Y$ 是否条件独立，并把从第二个数值到第三个数值的变化与 :numref:`fig_prob_explaining_away` 联系起来。

1. **第二项相关的检测。** ● 回到 :numref:`subsec_probability_hiv_app`，现在有两项新的检测：对 HIV 感染者，两项结果条件独立，但对健康人则不然。单独任何一项检测的假阳性率都是 10%，假阴性率（false-negative rate）都是 1%：

   $$P(D_i = 1 \mid H = 0) = 0.1, \quad P(D_i = 0 \mid H = 1) = 0.01 \quad \textrm{for } i = 1, 2.$$

   当 $H = 1$ 时，联合分布分解为 $P(D_1, D_2 \mid H = 1) = P(D_1 \mid H = 1)\, P(D_2 \mid H = 1)$。当 $H = 0$ 时，两次结果经由 $P(D_1 = D_2 = 1 \mid H = 0) = 0.02$ 耦合在一起。基线（baseline）概率与前面相同，为 $P(H = 1) = 0.0015$。
    1. 求出给定 $H = 0$ 时 $D_1$ 与 $D_2$ 的联合概率表。
    1. 推导第一项检测返回阳性、尚未进行第二项检测时，患者感染 HIV 的概率。
    1. 推导两项检测都返回阳性时，患者感染 HIV 的概率。
    1. 若检测在给定 $H = 0$ 时也同样条件独立，重复上一问的计算，并解释这两个后验为什么不同。

1. **一位辩护律师的统计学。**一名嫌疑人有虐待其现已遇害的妻子的书面记录。他的律师争辩说，从统计上看，每一千名虐待妻子的人中只有一人会进而谋杀自己的妻子，因此这段虐待史是薄弱的证据，陪审团应当宣判无罪。用 $M$ 表示“该嫌疑人谋杀了自己的妻子”，用 $K$ 表示“他的妻子被杀害”，用 $B$ 表示“他有虐待她的历史”。
    1. 用这些符号表达律师所说的千分之一这一数字，以及有罪的后验概率，并指出律师把哪一个概率与哪一个概率混淆了。
    1. 假设在律师这一统计数字所指的时间跨度内，一位受虐的妻子被丈夫以外的人谋杀的概率是 $10^{-5}$。计算有罪的后验概率，并把它与律师给出的数字相比较。

    *改编自 MIT 18.05，[习题集 7](https://ocw.mit.edu/courses/18-05-introduction-to-probability-and-statistics-spring-2022/mit18_05_s22_pset07_sol.pdf)，第 4 题。*

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/36)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/37)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/198)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17971)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §1.6]{.kicker}

概率与统计：机器学习中不确定性下的推理<br>**偶然不确定性与认知不确定性 · 分布与条件化 · 贝叶斯定理 · 期望与协方差 · $\sigma/\sqrt{n}$ 误差条（error bar）**
:::
:::

::: {.slide title="为什么概率与统计是机器学习的语言（Why Probability and Statistics Are the Language of Machine Learning）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **校准（calibrated）的预测与损失（loss）：**softmax 的输出 $P(Y \mid \mathbf{x})$ 量化预测风险；交叉熵（cross-entropy）与均方误差（mean squared error, MSE）直接来自最大似然（maximum likelihood）$P(\mathcal{D} \mid \mathbf{w})$。
- **蒙特卡洛（Monte Carlo）训练（training）与评估：**小批量随机梯度下降（stochastic gradient descent, SGD）由 $B = 256$ 个样本估计 $\nabla \mathbb{E}[\ell]$，而标准误 $\sigma/\sqrt{n}$ 把真正的提升与测试集上的噪声分开。
- **正向与逆向的对偶：**概率由已知的 $\boldsymbol{\theta}$ 预测数据；统计学由数据 $\mathcal{D}$ 推断 $\hat{\boldsymbol{\theta}}$ 与误差条。
:::

::: {.col .fig .big}
@fig:probability-forward-inverse
:::
:::
:::

::: {.slide title="不确定性的两个来源：偶然与认知（Two Sources of Uncertainty: Aleatoric vs. Epistemic）"}
[不确定性的分类]{.kicker}

::: {.cols .vc}
::: {.col}
- **数据（偶然）不确定性——*不可约*：**观测本身内在的随机性或含糊。
  - 即便我们知道硬币是公平的（$p = 0.5$），下一次投掷仍然是 50/50。
  - 一张模糊的 $28 \times 28$ Fashion-MNIST 图像，人类以 60/40 的比例在*套衫*（pullover）与*外套*（coat）之间分歧，无论收集多少训练图像，它都仍然含糊。
- **模型（认知）不确定性——*可约*：**由于样本量 $n$ 有限，而对真实参数（$p$，或者权重 $\mathbf{w}$）一无所知。
  - 随着我们收集更多数据，它以 **$1/\sqrt{n}$** 的速率缩小。
:::

::: {.col .fig .big}
@fig:probability-uncertainty
:::
:::
:::

::: {.slide title="抽样与经验频率（Sampling and Empirical Frequencies）"}
[从模型到数据]{.kicker}

从一个分布 $P$ 中抽取实现，称为**抽样**。对一枚公平硬币做 $n$ 次独立投掷，$P = (0.5, 0.5)$，计数向量服从**多项分布**：

::: {.cols .vc}
::: {.col}
- 把观测到的计数除以 $n$，得到经验**频率** $\hat{P}_n = \textrm{counts}/n$，它是真实概率 $P = (0.5, 0.5)$ 的一个估计量。
- 在单次 $100$ 次投掷的试验里，计数经常会偏离 $(50, 50)$ 若干次正面：

@probability-a-simple-example-tossing-coins-2
:::

::: {.col}
- 在五次相互独立的 $100$ 次投掷实验中，$\hat{p}_n$ 在 $0.50$ 附近有明显波动（而当 $n = 10{,}000$ 时，波动收紧十倍，到 $\approx \pm 0.005$）：

@probability-a-simple-example-tossing-coins-3
:::
:::
:::

::: {.slide title="大数定律：累积频率的收敛（The Law of Large Numbers: Convergence of Running Frequencies）"}
[渐近相合性]{.kicker}

::: {.cols .vc}
::: {.col}
- 用 `cumsum` 跟踪每一次投掷 $n = 1, 2, \ldots, 10{,}000$ 之后的累积频率 $\hat{p}_n = \frac{1}{n}\sum_{i=1}^n X_i$，说明了**大数定律（LLN）**：
  $$\hat{p}_n = \frac{1}{n}\sum_{i=1}^n X_i \xrightarrow{n \to \infty} p = 0.5$$
- $n < 100$ 时早期的摆动很大，但当 $n \to 10{,}000$ 时，经验曲线锁定在 $P(\textrm{heads}) = 0.5$。

::: {.d2l-note}
**还缺的一块：**大数定律保证当 $n \to \infty$ 时*最终*会收敛，但并没有告诉我们，在有限的 $n$ 上估计误差**以多快的速度**缩小。
:::
:::

::: {.col .fig .big}
@!probability-a-simple-example-tossing-coins-5
:::
:::
:::

::: {.slide title="经验估计以多快的速度收敛？1/√n 包络（How Fast Do Empirical Estimates Converge? The 1/√n Envelope）"}
[收敛速率]{.kicker}

::: {.cols .vc}
::: {.col}
- 在每个样本量 $n \in \{10, 100, 1{,}000, 10{,}000\}$ 上模拟 $1{,}000$ 次实验，在双对数（log–log）图上呈现出一条**斜率为 $-1/2$** 的直线：
  $$\textrm{std}(\hat{p}_n) = \frac{0.5}{\sqrt{n}}$$
- **精度的二次代价：**
  - 把误差缩小 **$2\times$**，需要 **$4\times$** 的评估样本。
  - 把误差缩小 **$10\times$**，需要 **$100\times$** 的样本（$n = 100 \to \pm 5\%$；$n = 10{,}000 \to \pm 0.5\%$）。
- 要从基本原理推出这条 $1/\sqrt{n}$ 定律，我们把事件、随机变量、期望与方差形式化。
:::

::: {.col .fig .big}
@!probability-a-simple-example-tossing-coins-6
:::
:::
:::

::: {.slide title="样本空间、事件与柯尔莫哥洛夫公理（Sample Spaces, Events, and Kolmogorov's Axioms）"}
[概率的基础]{.kicker}

::: {.cols .vc}
::: {.col}
- 随机实验有一个由全部可能结果组成的**样本空间** $\mathcal{S}$；**事件**是任一子集 $\mathcal{A} \subseteq \mathcal{S}$。
- **柯尔莫哥洛夫的三条公理**（1933）：
  1. **非负性：**对每一个 $\mathcal{A} \subseteq \mathcal{S}$，都有 $P(\mathcal{A}) \ge 0$。
  2. **规范性：**$P(\mathcal{S}) = 1$（并且 $P(\emptyset) = 0$）。
  3. **可加性（additivity）：**对于互斥事件（$\mathcal{A}_i \cap \mathcal{A}_j = \emptyset$），$P(\bigcup_i \mathcal{A}_i) = \sum_i P(\mathcal{A}_i)$。
- **补事件（$P(\mathcal{A}^\complement) = 1 - P(\mathcal{A})$）与容斥：**
  $$P(\mathcal{A} \cup \mathcal{B}) = P(\mathcal{A}) + P(\mathcal{B}) - P(\mathcal{A} \cap \mathcal{B})$$
:::

::: {.col .fig}
@fig:probability-venn

*掷骰子（$\mathcal{S} = \{1,\ldots,6\}$）：*对于 $\mathcal{A} = \{2, 4, 6\}$（偶数）与 $\mathcal{B} = \{5, 6\}$（$\ge 5$），$\mathcal{A} \cap \mathcal{B} = \{6\}$，因此 $P(\mathcal{A} \cup \mathcal{B}) = \frac{3}{6} + \frac{2}{6} - \frac{1}{6} = \frac{2}{3}$。
:::
:::
:::

::: {.slide title="离散随机变量与连续随机变量（Discrete vs. Continuous Random Variables）"}
[随机变量与分布]{.kicker}

::: {.cols .vc}
::: {.col}
- **随机变量** $X: \mathcal{S} \to \mathbb{R}$ 把结果映射为数（例如，把 $2^{100}$ 条硬币序列映射为 $\{0, \ldots, 100\}$ 次正面）。
- **离散（概率质量函数（probability mass function））：**给各个取值指定质量 $P(X = v) \ge 0$，并且 $\sum_v P(X = v) = 1$（例如，类别上或词表（vocabulary）中词元（token）上的 softmax）。
- **连续（概率密度函数（probability density function））：**由密度 $p(x) \ge 0$ 描述，概率是**曲线下的面积**：
  $$P(a \le X \le b) = \int_a^b p(x)\,dx, \quad \int_{-\infty}^{\infty} p(x)\,dx = 1$$
  请注意：$p(x)$ 可以超过 $1$，而在任何一个单点上都有 $P(X = x) = 0$。
:::

::: {.col .fig .big}
@fig:probability-density
:::
:::
:::

::: {.slide title="联合概率、边缘概率与条件概率（Joint, Marginal, and Conditional Probability）"}
[求和法则与乘积法则]{.kicker}

::: {.cols .vc}
::: {.col}
- **联合分布 $P(X = x, Y = y)$：**$X = x$ 与 $Y = y$ 同时发生的概率（一张各项相加为 $1$ 的二维表）。
- **求和法则（sum rule）（边缘化）：**沿一条轴把多余变量或潜变量（latent variable）加总去掉（`sum(axis=1)`）：
  $$P(X = x) = \sum_y P(X = x, Y = y)$$
- **条件化与乘积（链式）法则（product rule, chain rule）：**限制到行 $X = x$ 上，并除以 $P(X = x)$ 重新归一化：
  $$P(Y \mid X) = \frac{P(X, Y)}{P(X)} \iff P(X, Y) = P(Y \mid X)\,P(X)$$
  反复使用乘积法则，可以把自回归（autoregressive）语言模型（language model）分解为：$P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$。
:::

::: {.col .fig}
@fig:probability-joint-grid
:::
:::
:::

::: {.slide title="贝叶斯定理：颠倒条件（Bayes' Theorem: Reversing Conditioning）"}
[逆概率]{.kicker}

::: {.cols .vc}
::: {.col}
- 把联合分布按两种次序写出，$P(H, D) = P(D \mid H)P(H) = P(H \mid D)P(D)$，再除以 $P(D)$，就得到**贝叶斯定理**：
  $$P(H \mid D) = \frac{P(D \mid H)\,P(H)}{P(D)} = \frac{\textrm{likelihood} \times \textrm{prior}}{\textrm{evidence}}$$
  其中 $P(D) = \sum_h P(D \mid H = h)\,P(H = h)$ 在全部假设上把后验归一化。
- **正向模型 $\to$ 逆向推断：**生成模型（generative model）规定隐藏的原因或标签（label）$H$ 如何产生观测到的特征（feature）或检测结果 $D$（$P(D \mid H)$）；贝叶斯定理把它反过来，用来推断 $P(H \mid D)$。
:::

::: {.col .fig}
@fig:probability-bayes-update
:::
:::
:::

::: {.slide title="相依、独立与“解释消除”（Dependence, Independence, and 'Explaining Away'）"}
[图结构与条件化]{.kicker}

::: {.cols .vc}
::: {.col}
- **边缘独立（$X \perp Y$）：**$P(X, Y) = P(X)P(Y)$。
- **条件独立（$X \perp Y \mid Z$）：**$P(X, Y \mid Z) = P(X \mid Z)P(Y \mid Z)$。条件化既可以*破坏*相依，也可以*制造*相依：
  1. **共同原因（$X \leftarrow Z \to Y$）：**边缘上相依，但一旦观测到共同原因 $Z$ 就独立。
  2. **马尔可夫链（$X \to Y \to Z$）：**给定现在的 $Y$，过去的 $X \perp$ 未来的 $Z$。
  3. **共同结果（$X \to Z \leftarrow Y$，*解释消除*）：**独立的原因（下雨 $\perp$ 洒水器）在观测到共同结果 $Z = 1$（草地是湿的）之后，变成**负向相依**。
:::

::: {.col .fig}
@fig:probability-explaining-away
:::
:::
:::

::: {.slide title="期望：质心与无偏估计量（Expectation: Center of Mass and Unbiased Estimators）"}
[一阶矩]{.kicker}

::: {.cols .vc}
::: {.col}
- **期望**（均值 $\mu = \mathbb{E}[X]$）是按概率加权的质心（center of mass）：
  $$\mathbb{E}[X] = \sum_x x\,P(X = x), \qquad \mathbb{E}[f(X)] = \sum_x f(x)\,P(X = x)$$
- *例子：*投资收益 $0.5(0) + 0.4(2) + 0.1(10) = 1.8$；伯努利（Bernoulli）指示变量 $X \in \{0, 1\}$ 满足 $\mathbb{E}[X] = p$。
- **期望的线性（始终成立，即便 $X, Y$ 相依）：**
  $$\mathbb{E}[aX + bY] = a\,\mathbb{E}[X] + b\,\mathbb{E}[Y]$$
  因此 $\mathbb{E}[\hat{p}_n] = \frac{1}{n}\sum_{i=1}^n \mathbb{E}[X_i] = p$：样本频率与小批量随机梯度下降的梯度（gradient）都是**无偏**估计量。
:::

::: {.col .fig}
@fig:probability-expectation
:::
:::
:::

::: {.slide title="方差与标准差：度量散布（Variance and Standard Deviation: Measuring Spread）"}
[二阶中心矩]{.kicker}

::: {.cols .vc}
::: {.col}
- **方差**度量围绕 $\mu = \mathbb{E}[X]$ 的期望平方偏差；**标准差** $\sigma = \sqrt{\mathrm{Var}(X)}$ 恢复 $X$ 原来的单位：
  $$\mathrm{Var}(X) = \mathbb{E}\!\left[(X - \mu)^2\right] = \mathbb{E}[X^2] - (\mathbb{E}[X])^2$$
- **平移不变性（shift invariance）与二次缩放（quadratic scaling）：**$\mathrm{Var}(aX + b) = a^2\,\mathrm{Var}(X)$。
- *投资收益：*$\mathbb{E}[X^2] = 0.5(0) + 0.4(4) + 0.1(100) = 11.6$，因此 $\mathrm{Var}(X) = 11.6 - 1.8^2 = 8.36$（$\sigma \approx 2.9$）。
- *伯努利指示变量 $X \in \{0, 1\}$：*由于 $X^2 = X$，有 $\mathrm{Var}(X) = p - p^2 = p(1 - p) \le \frac{1}{4}$（在 $p = 0.5$ 时达到最大）。
:::

::: {.col .fig}
@fig:probability-spread
:::
:::
:::

::: {.slide title="协方差、相关系数与平均值的方差（Covariance, Correlation, and the Variance of an Average）"}
[协同变动与 1/√n 缩放]{.kicker}

::: {.cols .vc}
::: {.col}
- **协方差与相关系数**（$\rho = \frac{\mathrm{Cov}(X, Y)}{\sigma_X \sigma_Y} \in [-1, 1]$）量化线性的协同变动：
  $$\mathrm{Cov}(X, Y) = \mathbb{E}\!\left[(X - \mu_X)(Y - \mu_Y)\right]$$
- **和的方差：**把 $\mathbb{E}[(X - \mu_X + Y - \mu_Y)^2]$ 展开，得到
  $$\mathrm{Var}(X + Y) = \mathrm{Var}(X) + \mathrm{Var}(Y) + 2\,\mathrm{Cov}(X, Y)$$
- **为什么取平均会把方差除以 $n$：**对于 $n$ 次独立抽取（$\mathrm{Cov} = 0$），方差相加（$\mathrm{Var}(\sum_{i=1}^n X_i) = n\sigma^2$），再除以 $n$ 会把方差乘上 $1/n^2$：
  $$\mathrm{Var}(\bar{X}_n) = \frac{\sigma^2}{n} \implies \mathrm{SE}(\bar{X}_n) = \frac{\sigma}{\sqrt{n}}$$
:::

::: {.col .fig}
@fig:probability-covariance
:::
:::
:::

::: {.slide title="切比雪夫不等式、中心极限定理与偏倚检验（Chebyshev's Inequality, the Central Limit Theorem, and Bias Testing）"}
[统计显著性]{.kicker}

::: {.cols .vc}
::: {.col}
- 对于公平硬币（$p = 0.5$），$\mathrm{SE}(\hat{p}_n) = \sqrt{p(1-p)/n} = 0.5/\sqrt{n}$。在两个样本量上比较 $\hat{p} = 0.56$：
  - **$56/100$ 次投掷（$\mathrm{SE} = 0.05$）：**偏离 $0.06$ 是 **$1.2\,\mathrm{SE}$**（$p\text{-value} \approx 0.27$，寻常的偶然波动）。
  - **$5{,}600/10{,}000$ 次投掷（$\mathrm{SE} = 0.005$）：**偏离 $0.06$ 是 **$12\,\mathrm{SE}$**（$p\text{-value} \approx 0$，有偏的决定性证据）。
- **切比雪夫不等式（任意分布）：**$P(|X - \mu| \ge k\sigma) \le 1/k^2$（当 $k=2$ 时，尾部 $\le 25\%$）。
- **中心极限定理（平均值的高斯尾部）：**$\bar{X}_n$ 落在 $\pm 1\sigma / \pm 2\sigma / \pm 3\sigma$ 之内的概率是 **$68\% / 95\% / 99.7\%$**（$95\%$ 置信区间（confidence interval, CI）：$\hat{p} \pm 1.96\,\mathrm{SE}$）。
:::

::: {.col}
@probability-is-the-coin-biased
:::
:::
:::

::: {.slide title="评估分类器：小批量噪声与成对比较（Evaluating Classifiers: Minibatch Noise vs. Paired Comparisons）"}
[机器学习评估与误差条]{.kicker}

::: {.cols .vc}
::: {.col}
每次测试预测都是伯努利的，且 $\mathrm{SE}(\hat{p}_n) = \sqrt{p(1-p)/n}$：

- **小批量（$n = 256$）与测试集（$n = 10{,}000$），在 $p = 0.90$ 时：**小批量 $\mathrm{SE} \approx \mathbf{1.9\%}$（下降 $3\%$ 是正常噪声），而测试集 $\mathrm{SE} = \mathbf{0.30\%}$。
- **为什么在*同一*测试集上做成对评估会赢：**在 $10{,}000$ 张共享图像上，$9{,}700$ 次一致会相互抵消（$\mathrm{Cov} > 0$），把 $\mathrm{SE}(\hat{p}_A - \hat{p}_B)$ 从 $0.42\%$ 降到 **$\mathbf{0.17\%}$**（$+0.5\%$ 的提升 $= 2.9\,\mathrm{SE}$）。
:::

::: {.col .fig}
@fig:probability-paired-comparison
:::
:::
:::

::: {.slide title="演算示例：医学与异常筛查中的基率忽视（Worked Example: Base-Rate Neglect in Medical & Anomaly Screening）"}
[实践中的贝叶斯定理]{.kicker}

::: {.cols .vc}
::: {.col}
- 一项针对 HIV 状态 $H \in \{0, 1\}$ 的诊断检测 $D_1 \in \{0, 1\}$ 具有 **$100\%$ 的灵敏度**（$P(D_1{=}1 \mid H{=}1) = 1.00$）和 **$99\%$ 的特异度（specificity）**（$P(D_1{=}1 \mid H{=}0) = 0.01$），患病率 $P(H{=}1) = 0.0015$。
- 由求和法则，$P(D_1{=}1) = 1.00(0.0015) + 0.01(0.9985)$ $= 0.011485$。贝叶斯定理给出：
  $$P(H{=}1 \mid D_1{=}1) = \frac{0.0015}{0.011485} = \mathbf{0.1306} \;(13.1\%)$$
- **为什么这么低？**在 $10{,}000$ 人中，全部 $15$ 名感染者都检测呈阳性，但 $9{,}985$ 名健康人中有 $1\%$ 造成了 **$\approx 100$ 次假警报**（$15 / 115 \approx 13.1\%$）。
:::

::: {.col .fig}
@fig:probability-natural-frequencies
:::
:::
:::

::: {.slide title="序贯贝叶斯更新与相关的证据（Sequential Bayesian Updating and Correlated Evidence）"}
[两阶段筛查与蒙特卡洛]{.kicker}

::: {.cols .vc}
::: {.col}
- **后续检测 $D_2$**（灵敏度 $0.98$，假阳性率（FPR）$0.03$）：在条件独立 $D_1 \perp D_2 \mid H$ 下，联合假阳性降到 $0.01 \times 0.03 = 0.0003$：
  $$P(H{=}1 \mid D_1{=}1, D_2{=}1) = \frac{0.00147}{0.00147 + 0.00030} = \mathbf{0.8307}$$
- **相关的误差：**如果共同的生物化学把假阳性耦合起来（$P(D_1{=}1, D_2{=}1 \mid H{=}0) > 0.0003$），假警报就会成倍增加，后验随之下降（例如，若联合假阳性率升高十倍、达到 $0.003$，后验会降到 $32.9\%$）。
:::

::: {.col .fig}
@fig:probability-bayes-update

@probability-worked-example-hiv-testing-1
:::
:::
:::

::: {.slide title="概念检查：标准误与贝叶斯更新（Concept Check: Standard Errors & Bayesian Updating）"}
[检查你的理解]{.kicker}

用三个实际的机器学习设计问题检验你的直觉：

1. **确定测试集的规模：**你的分类器准确率 $p \approx 0.90$。要把标准误做到 $\mathrm{SE}(\hat{p}_n) = 0.005$（$0.5\%$），需要多少个测试样本 $n$？要把 $\mathrm{SE} = 0.0025$ 做到，又需要多少？
2. **解释消除：**投掷两枚独立的公平硬币 $X, Y \in \{0, 1\}$，并且我们观测到 $Z = \max(X, Y) = 1$（至少一次正面）。$P(X = 1 \mid Z = 1)$ 是多少？如果接着观测到 $Y = 1$，它会如何变化？
3. **移动先验：**若第一项 HIV 检测（灵敏度 $100\%$，假阳性率 $1\%$）用在一家高风险诊所，那里的患病率是 $P(H = 1) = 0.01$（$1\%$），而不是 $0.15\%$，那么 $P(H = 1 \mid D_1 = 1)$ 是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $\sqrt{0.9 \times 0.1 / n} = 0.005 \implies n = 0.09 / 0.000025 = \mathbf{3{,}600}$ 张图像。把 $\mathrm{SE}$ 减半到 $0.0025$，需要 $4\times$ 的数据：**$\mathbf{14{,}400}$** 张图像。
2. $P(X = 1 \mid Z = 1) = \mathbf{2/3}$（在 $\{(1,0), (0,1), (1,1)\}$ 之中）。观测到 $Y = 1$ 会*解释消除* $Z = 1$，使 $P(X = 1 \mid Z = 1, Y = 1)$ 回到 **$\mathbf{1/2}$**。
3. $P(H = 1 \mid D_1 = 1) = \frac{1.00 \times 0.01}{1.00(0.01) + 0.01(0.99)} = \frac{0.01}{0.0199} \approx \mathbf{50.3\%}$（真阳性与假阳性现在是 $1{:}1$）。
:::
:::

::: {.slide title="小结：概率工具及其在深度学习中的作用（Summary: Probabilistic Tools and Their Deep Learning Roles）"}
[要点]{.kicker}

| 概念 / 法则 | 数学形式 | 缩放 / 表现 | 在深度学习（deep learning）中的主要作用 |
| :--- | :--- | :--- | :--- |
| **边缘化（求和法则）** | $P(X) = \sum_y P(X, Y)$ | 沿一条轴折叠（`sum(axis=...)`） | 对潜变量与集成（ensemble）取平均 |
| **链式法则（乘积法则）** | $P(X, Y) = P(Y \mid X)\,P(X)$ | 任意联合分布 $P(\mathbf{x})$ 的精确分解 | 自回归大语言模型（large language model, LLM）$\prod_t P(x_t \mid x_{<t})$ |
| **贝叶斯定理** | $P(H \mid D) = \frac{P(D \mid H)P(H)}{P(D)}$ | 后验 $\propto$ 似然 $\times$ 先验 | 最大后验（maximum a posteriori, MAP）估计，异常与医学筛查 |
| **期望的线性** | $\mathbb{E}[aX + bY] = a\mathbb{E}[X] + b\mathbb{E}[Y]$ | 即便 $X, Y$ 相依也成立 | 无偏的小批量随机梯度下降梯度估计 |
| **均值的标准误** | $\mathrm{SE}(\bar{X}_n) = \sigma / \sqrt{n}$ | $4\times$ 的数据 $\to \frac{1}{2}$ 的误差；$100\times$ 的数据 $\to \frac{1}{10}$ 的误差 | 确定测试集规模，以及成对的模型比较 |
| **偶然与认知** | 数据噪声与对参数的无知 | 偶然：不可约；认知：$\propto 1/\sqrt{n}$ | softmax 校准，以及主动收集数据 |
:::

