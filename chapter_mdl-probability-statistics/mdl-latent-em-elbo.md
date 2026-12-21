# 潜变量、期望最大化与证据下界（Latent Variables, EM, and the ELBO）
:label:`sec_mdl-latent-em-elbo`

我们在 :numref:`sec_mdl-maximum_likelihood` 里遇到的每一个似然（likelihood），都是干净的因子之积，每个观测（observation）一个因子，因此取对数就把它变成一个可以逐项求导的和。这份便利建立在一个安静的假设上：模型生成的一切，我们都能观测到。

实践中，我们常常缺少数据里关键的一块。设想收集从两个不同总体（population）抽出的 $500$ 个测量，其中一个总体 $300$ 个、另一个 $200$ 个，却发现没有人记录哪一个测量来自哪一个总体。如果那些标签（label）还在，拟合模型只需每个总体一行：一个混合比例、一个均值（mean）和一个方差（variance）。没有它们，每个测量的概率（probability）变成对它可能来自的两个总体求和。不幸的是，和的对数拆不开；每一个参数（parameter）都缠进每一项，而把梯度（gradient）设为零，留下没有闭式（closed form）解的方程。每当一个模型通过隐藏结构解释观测——顾客所属的簇（cluster）、文档的主题，或生成器（generator）变成图像的随机编码——同样的障碍就会出现。这类未被观测的量称为*潜变量*（latent variable）。

本节的中心想法简单而惊人地有效：用概率而不是硬标签去猜测我们看不见的东西，然后仿佛那些软猜测就是真实数据那样拟合模型。使这一想法成立的，是我们的猜测甚至不必正确。对*任何*概率猜测，所得的容易目标都落在真实对数似然（log-likelihood）之下，并且恰好在猜测等于隐藏标签上的后验（posterior）分布时触及对数似然。这条下界是要记住的关键结果。期望最大化（expectation--maximization, EM）直接沿着它攀升，而变分推断（variational inference）与变分自编码器（variational autoencoder）则在精确后验够不着时近似地沿着它攀升。

我们将从头到尾展开这一个想法：先建立混合模型（mixture model），再推出下界并度量它的间隙，最后在我们的 $500$ 个点上运行所得算法，一次从一个能恢复两个总体的起点出发，一次从一个对称起点出发，那里它会卡住。


```{.python .input #mdl-latent-em-elbo-latent-variables-em-and-the-elbo}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-latent-em-elbo-latent-variables-em-and-the-elbo}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-latent-em-elbo-latent-variables-em-and-the-elbo}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-latent-em-elbo-latent-variables-em-and-the-elbo}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 混合模型（Mixture Models）

让我们把这个缺失标签的谜题译成符号。带有潜变量 $z$ 的概率模型，指定隐藏变量（hidden variable）与观测量上的联合分布（joint distribution），

$$
p(x, z\mid\boldsymbol{\theta}) = p(z\mid\boldsymbol{\theta})\, p(x \mid z, \boldsymbol{\theta}),
$$

而我们只观测到 $x$。要计算我们实际看见的东西的似然，必须把隐藏变量的所有可能取值加总去掉（当 $z$ 连续时则积分掉），得到*边缘似然*（marginal likelihood）：

$$
p(x\mid\boldsymbol{\theta}) = \sum_{z} p(z\mid\boldsymbol{\theta})\, p(x\mid z, \boldsymbol{\theta}).
$$
:eqlabel:`eq_mdl-marginal-lik`

用话说，模型对 $x$ 的概率，把模型可能生成 $x$ 的每一种方式加起来，隐藏变量的每一个取值对应一项。

典型例子是**高斯混合模型**（Gaussian mixture model, GMM）。这里潜变量 $z \in \{1,\ldots,K\}$ 以混合概率（mixing probability） $\pi_k$ 选取分量（component） $k$，观测随后从该分量的高斯（Gaussian）抽出，$x \mid z{=}k \sim \mathcal{N}(\mu_k, \sigma_k^2)$。把 $n$ 个观测放在一起，负对数似然（negative log-likelihood, NLL）是

$$
\ell(\boldsymbol{\theta})
  = -\sum_{i=1}^n \log\Big(\sum_{k=1}^K \pi_k\, \mathcal{N}(x_i;\, \mu_k, \sigma_k^2)\Big),
\qquad \boldsymbol{\theta} = (\pi_k, \mu_k, \sigma_k)_{k=1}^K.
$$

全部麻烦来自那个坐在对数*里面*的和。对数停在混合处，从未到达各个高斯密度（density），否则它会抵消指数并留下一个简单的二次式。把这与*完全数据*（complete-data）问题比较：如果一位神谕（oracle）把每一个标签 $z_i$ 交给我们，似然会按分量干净地分开，最大似然（maximum likelihood）会化成我们已经知道的估计量（estimator）。每个混合权重 $\pi_k$ 不过是属于分量 $k$ 的点的比例，正如 :numref:`sec_mdl-maximum_likelihood` 里的硬币偏差（bias）估计量 $\hat\theta = n_H/n$，而 $\mu_k$ 与 $\sigma_k^2$ 会是那些点的普通样本均值（sample mean）与样本方差（sample variance）。因为问题只在标签缺失时才难，一个自然的策略自己浮现出来：把缺失标签估计成概率，然后求解容易的完全数据问题。

对单个点，这样的概率猜测是什么样子？考虑两个等权分量 $\mathcal{N}(-1, 1)$ 与 $\mathcal{N}(1, 1)$ 下位于 $x = 0.5$ 的一个观测。它们在 $x = 0.5$ 处的密度正比于 $e^{-(1.5)^2/2} = e^{-1.125}$ 与 $e^{-(0.5)^2/2} = e^{-0.125}$，因此贝叶斯法则（Bayes' rule）把左分量的后验概率赋为

$$
\frac{e^{-1.125}}{e^{-1.125}+e^{-0.125}} = \frac{1}{1+e} = 0.27.
$$

贝叶斯法则并不强迫硬选择，而是把该点按 $27\%$ 对 $73\%$ 分给两个分量。把观测远远移到右边，比如到 $x = 3$，后验就以 $99.8\%$ 的把握认定它属于右分量；把它放在中点 $x = 0$，分裂就是均匀的 $50\%$--$50\%$。软猜测在数据清楚处有把握，在分量重叠处则恰当地拿不定主意（:numref:`fig_mdl-prob-soft-resp`）。

![作为密度高度之比的软分配（soft assignment），针对两个等权分量 $\mathcal{N}(-1,1)$ 与 $\mathcal{N}(1,1)$。(a) 在 $x=0.5$ 处密度高度为 $h_1$ 与 $h_2$，左分量得到份额 $r_1=h_1/(h_1+h_2)=0.27$。(b) 两个后验概率 $r_1(x)$ 与 $r_2(x)$：在 $x=0$ 处均匀分裂，在 $x=0.5$ 处 $0.27$ 对 $0.73$，在 $x=3$ 处右分量得到 $0.998$。](../img/mdl-prob-soft-resp.svg)
:label:`fig_mdl-prob-soft-resp`

## 证据下界（The Evidence Lower Bound）

要把这一直观策略变成带有数学保证的算法，我们构造对数似然的一条下界，其中对数重新移回和的里面。设 $q(z)$ 是潜变量上的*任何*概率分布（probability distribution），代表我们的软猜测。我们在边缘似然内部乘上并除以 $q(z)$，并应用 Jensen 不等式（Jensen's inequality）：因为对数是凹（concave）的，$\log \mathbb{E}[\cdot] \ge \mathbb{E}[\log(\cdot)]$（:numref:`subsec_mdl-jensen`）。这给出

$$
\log p(x\mid\boldsymbol{\theta})
  = \log \sum_z q(z)\, \frac{p(x,z\mid\boldsymbol{\theta})}{q(z)}
  \;\ge\; \sum_z q(z) \log \frac{p(x,z\mid\boldsymbol{\theta})}{q(z)}
  \;=:\; \mathcal{L}(q, \boldsymbol{\theta}).
$$
:eqlabel:`eq_mdl-elbo`

这里的求和遍历所有满足 $q(z) > 0$ 的 $z$。如果 $q$ 碰巧在联合分布为正的某个 $z$ 上放了零概率，第一个等式就简单地变成 $\ge$，因此该界仍然成立。注意，边缘 $p(x\mid\boldsymbol{\theta})$ 对潜变量 $z$ 所扮演的角色，与证据 $P(X)$（:numref:`subsec_mdl-map` 里贝叶斯法则的分母）对模型参数所扮演的角色相同：它是把一切未被观测的量加总去掉之后，观测数据的概率。因此它也称为*证据*（evidence），而右边 $\mathcal{L}(q, \boldsymbol{\theta})$ 称为**证据下界**（evidence lower bound, **ELBO**）。把比值的对数拆开，就把 ELBO 分成两块透明的部分：

$$
\mathcal{L}(q,\boldsymbol{\theta})
  = \mathbb{E}_{q}\big[\log p(x,z\mid\boldsymbol{\theta})\big] + H(q).
$$

第一项是期望（expectation）的*完全数据*对数似然，也就是我们那个容易的目标按软猜测 $q$ 取平均。第二项是猜测的熵（entropy），它完全不依赖 $\boldsymbol{\theta}$。更好的是，我们可以度量 ELBO 与真实对数似然之间的精确间隙：它是一个 KL 散度（KL divergence），而 EM 与变分推断都建立在这一个恒等式上。

**命题（ELBO 间隙是一个 KL 散度）。** *对每一个 $\boldsymbol{\theta}$，以及每一个在后验 $p(z\mid x,\boldsymbol{\theta})$ 的支撑（support）之外不放质量的分布 $q$，*

$$
\log p(x\mid\boldsymbol{\theta})
  = \mathcal{L}(q,\boldsymbol{\theta})
  + D_{\textrm{KL}}\big(q(z)\,\|\,p(z\mid x,\boldsymbol{\theta})\big).
$$
:eqlabel:`eq_mdl-elbo-gap`

*因此 $\mathcal{L}(q,\boldsymbol{\theta}) \le \log p(x\mid\boldsymbol{\theta})$，等号成立当且仅当 $q$ 等于后验 $p(z\mid x,\boldsymbol{\theta})$。*

**证明。** 把贝叶斯法则 $p(z\mid x,\boldsymbol{\theta}) = p(x,z\mid\boldsymbol{\theta})/p(x\mid\boldsymbol{\theta})$ 直接代入 KL 散度的定义：

$$
D_{\textrm{KL}}\big(q \,\|\, p(z\mid x,\boldsymbol{\theta})\big)
  = \mathbb{E}_q\!\left[\log \frac{q(z)\, p(x\mid\boldsymbol{\theta})}{p(x,z\mid\boldsymbol{\theta})}\right]
  = \log p(x\mid\boldsymbol{\theta}) - \mathcal{L}(q,\boldsymbol{\theta}),
$$

其中 $\log p(x\mid\boldsymbol{\theta})$ 直接从期望里提出来，因为它不依赖 $z$。整理即得 :eqref:`eq_mdl-elbo-gap`。由 Gibbs 不等式（Gibbs' inequality）（:numref:`subsec_mdl-max-entropy-derivation`），KL 散度始终非负，并且当且仅当它的两个自变量相同时消失。$\blacksquare$

让我们在上一小节的具体例子 $x = 0.5$ 上检验这一恒等式。那里真实的对数证据是 $\log p(x) = -1.42$。如果我们使用拿不定主意的猜测 $q = (\tfrac{1}{2}, \tfrac{1}{2})$，ELBO 算出 $-1.54$，而缺失的 $0.12$ 奈特（nat）恰好是从 $(\tfrac{1}{2}, \tfrac{1}{2})$ 到后验 $(0.27, 0.73)$ 的 KL 散度。换句话说，该界比对数证据短的量，恰好是我们的猜测与真实后验之间的失配，此外别无其他。:numref:`fig_mdl-prob-elbo` 说明当 $\boldsymbol{\theta}$ 变化时这条下界如何表现。

![证据及其下界。对固定的猜测 $q$，ELBO $\mathcal{L}(q,\theta)$ 在每一个 $\theta$ 处都落在证据 $\log p(x\mid\theta)$ 之下，而两条曲线之间的竖直间隙是从 $q$ 到后验 $p(z\mid x,\theta)$ 的 KL 散度。在 EM 中，E 步（E-step）把 $q$ 设为当前迭代 $\theta^{(t)}$ 处的后验，合上间隙，使该界在那里触及证据；M 步（M-step）随后沿着该界攀到它的峰 $\theta^{(t+1)}$。因为该界在 $\theta^{(t)}$ 处触及证据并且从不升到它之上，$\theta^{(t+1)}$ 处的证据保证至少与 $\theta^{(t)}$ 处一样高。](../img/mdl-prob-elbo.svg)
:label:`fig_mdl-prob-elbo`

## 期望最大化（Expectation--Maximization）

ELBO 恒等式把我们困难的优化问题变成 $\mathcal{L}(q, \boldsymbol{\theta})$ 上的**坐标上升**（coordinate ascent）：固定另一个自变量，对一个自变量最大化，交换角色，再重复。给定独立观测的数据集（dataset） $X = \{x_1,\ldots,x_n\}$，该界分别适用于每个观测，并在数据集上求和，每个数据点一个猜测 $q_i$。EM 算法在这两个坐标之间交替 :cite:`Dempster.Laird.Rubin.1977`：

* **E 步。** 固定 $\boldsymbol{\theta}^{(t)}$，对猜测 $q_i$ 最大化。由 :eqref:`eq_mdl-elbo-gap` 的等号条件，每个点的最优选择是它的精确后验，$q_i^{(t)}(z) = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$。这把每一个 KL 间隙驱到零，并使该界在当前参数处*紧*：$\sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t)}) = \log P(X\mid\boldsymbol{\theta}^{(t)})$。
* **M 步。** 固定猜测 $q_i^{(t)}$，对参数 $\boldsymbol{\theta}$ 最大化：

  $$
  \boldsymbol{\theta}^{(t+1)} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} \sum_i \mathbb{E}_{q_i^{(t)}}\big[\log p(x_i, z\mid\boldsymbol{\theta})\big],
  $$

  其中熵项 $H(q_i^{(t)})$ 掉出去，因为它们不依赖 $\boldsymbol{\theta}$。我们回到容易的完全数据目标，用软概率代替缺失的神谕标签。

为什么我们可以信任这一交替过程？因为 :numref:`fig_mdl-prob-elbo` 里的几何保证，每一步都改进（或至多保持）真实的对数似然。

**命题（EM 从不降低似然）。** *每一次 EM 迭代都满足 $\log P(X\mid\boldsymbol{\theta}^{(t+1)}) \ge \log P(X\mid\boldsymbol{\theta}^{(t)})$。*

**证明。** 把三则一行的事实串起来：

$$
\log P(X\mid\boldsymbol{\theta}^{(t+1)})
  \;\ge\; \sum_i \mathcal{L}\big(q_i^{(t)}, \boldsymbol{\theta}^{(t+1)}\big)
  \;\ge\; \sum_i \mathcal{L}\big(q_i^{(t)}, \boldsymbol{\theta}^{(t)}\big)
  \;=\; \log P(X\mid\boldsymbol{\theta}^{(t)}).
$$

第一个不等式是在新参数处评估的 ELBO 界 :eqref:`eq_mdl-elbo`，第二个成立是因为 M 步对 $\boldsymbol{\theta}$ 最大化该界，而最后的等式是 E 步所保证的紧性。$\blacksquare$

对我们的高斯混合模型，两步都以闭式出现。E 步计算**责任度**（responsibility），即点 $i$ 由分量 $k$ 生成的后验概率，正如我们对 $x = 0.5$ 手算的那样：

$$
r_{ik} = \frac{\pi_k\, \mathcal{N}(x_i;\, \mu_k, \sigma_k^2)}
              {\sum_{j} \pi_j\, \mathcal{N}(x_i;\, \mu_j, \sigma_j^2)}.
$$

M 步随后用责任度加权的计数与平均重新拟合每个分量。把 $n_k = \sum_i r_{ik}$ 写成分配给分量 $k$ 的有效点数，我们得到

$$
\pi_k = \frac{n_k}{n}, \qquad
\mu_k = \frac{1}{n_k}\sum_{i} r_{ik}\, x_i, \qquad
\sigma_k^2 = \frac{1}{n_k}\sum_{i} r_{ik}\,(x_i - \mu_k)^2.
$$
:eqlabel:`eq_mdl-gmm-mstep`

注意这些公式多么熟悉：它们就是普通的完全数据估计量（混合比例、样本均值与样本方差），只是被软化了。每个数据点不再为单一分量投一张硬票，而是按它的责任度把票分给各个分量。事实上，如果我们强迫所有分量共享一个固定方差 $\sigma^2$，并让 $\sigma^2 \to 0$，责任度就硬化成对最近均值的 $0/1$ 分配，EM 直接化成 K-means 算法。

整个算法只需十几行代码。让我们从 $\mathcal{N}(-2, 0.8^2)$ 生成 $300$ 个点、从 $\mathcal{N}(1.5, 0.6^2)$ 生成 $200$ 个点，并为一个 $K$ 个高斯的一维混合写一个短函数 `em`，它在每一步记录对数似然，并给出最终拟合的参数。

```{.python .input #maximum-likelihood-em-gmm}
rng = np.random.default_rng()
x = np.concatenate([rng.normal(-2.0, 0.8, 300), rng.normal(1.5, 0.6, 200)])

def gauss(x, mu, sigma):
    return np.exp(-0.5 * ((x - mu) / sigma)**2) / (sigma * np.sqrt(2 * np.pi))

def em(x, pi, mu, sigma, steps):
    """EM for a 1-D Gaussian mixture: log-likelihood trace and final fit."""
    pi, mu, sigma = (np.array(v, dtype=float) for v in (pi, mu, sigma))
    lls = []
    for _ in range(steps):
        joint = pi * gauss(x[:, None], mu, sigma)  # (n, K)
        lls.append(np.log(joint.sum(axis=1)).sum())
        r = joint / joint.sum(axis=1, keepdims=True)  # E-step
        n_k = r.sum(axis=0)  # M-step
        pi, mu = n_k / len(x), (r * x[:, None]).sum(axis=0) / n_k
        sigma = np.sqrt((r * (x[:, None] - mu)**2).sum(axis=0) / n_k)
    return np.array(lls), pi, mu, sigma
```

我们的命题保证对数似然从不下降，但它对 EM 攀升有多快什么也没说。让我们从一个相当差的初始猜测出发检验它：两个严重重叠、中心在 $\pm 0.5$ 的单位方差分量，运行 $30$ 次迭代，并查看前六个对数似然值以及最后一步。

```{.python .input #mdl-maximum-likelihood-expectation-maximization-1}
lls, pi, mu, sigma = em(x, [0.5, 0.5], [-0.5, 0.5], [1, 1], 30)
print('steps 0-5:', lls[:6].round(1), ' step 29:', lls[-1].round(1))
print(f'pi = {pi.round(2)}, mu = {mu.round(2)}, sigma = {sigma.round(2)}')
```

对数似然大约攀升 $400$ 奈特，从大约 $-1{,}280$ 升到大约 $-860$（两个数字都随随机样本变动几十奈特）。值得注意的是，几乎全部增益立刻发生：仅仅六步之后，对数似然已经落在最终值的大约一奈特之内，而恢复的权重、均值与尺度落在真实生成参数 $(0.6, 0.4)$、$(-2, 1.5)$ 与 $(0.8, 0.6)$ 的大约 $0.2$ 之内。

尽管收敛干净，EM 有四条值得知道的局限。第一条无害：置换 $K$ 个分量的标签，会产生每个极大值的 $K!$ 份相同副本。这种*标签切换*（label switching）与我们置换神经网络（neural network）隐藏单元（hidden unit）时所遇到的不可识别性（non-identifiability）相同，它并不使任何一个解比另一个更差。

第二条局限更有后果：EM 停在它碰到的第一个驻点（stationary point），无论该点是否为全局极大值。对称初始化（initialization）尖锐地说明这一点。在运行下一个单元格之前，先停下来预测：如果两个分量以完全相同的均值与尺度起步，EM 会做什么。

```{.python .input #mdl-maximum-likelihood-expectation-maximization-2}
lls2, pi2, mu2, sigma2 = em(x, [0.5, 0.5], [0, 0], [1, 1], 30)
print(f'log-likelihood {lls2[0]:.1f} -> {lls2[-1]:.1f}, '
      f'{lls[-1] - lls2[-1]:.1f} below the previous fit')
print(f'pi = {pi2.round(2)}, mu = {mu2.round(2)}, sigma = {sigma2.round(2)}')
print(f'mean of x = {x.mean():.2f}, standard deviation of x = {x.std():.2f}')
```

两个分量从未分开。因为它们起步时完全相同，它们在每一个数据点上都收到相同的责任度，因此 M 步把它们锁在一起。EM 落入单高斯拟合，也就是整个数据集的总体均值与标准差（standard deviation），比两簇解低 $100$ 奈特以上。EM 的每一个不动点都是似然的驻点，而不一定是极大值，这就是实践者从若干随机初始化重新启动 EM 的原因。随机初始化打破神经网络一层里隐藏单元之间完全相同的对称（:numref:`sec_numerical_stability`）：起步相等的单元收到相等的梯度，并永远保持相等。

第三条局限是连续混合的一个怪癖：似然本身无界。把第二个分量直接放在第一个数据点上，$\mu_2 = x_1$，权重 $\pi_2 = 1/n$，标准差 $\epsilon$。它在 $x_1$ 处的密度是 $\tfrac{1}{n}(2\pi)^{-1/2}\epsilon^{-1}$，而第一个分量继续覆盖其余 $n - 1$ 个点，给出

$$
\ell(\boldsymbol{\theta}) \le \log\big(n\sqrt{2\pi}\big) + \log\epsilon + \textrm{const},
$$

其中常数收集其余 $n - 1$ 个点的贡献。当 $\epsilon \to 0$ 时，负对数似然跌到 $-\infty$：全局最大似然“解”不过是栖在单个数据点上的一根无限尖锐的尖峰（:numref:`fig_mdl-prob-gmm-spikes`）。给方差施加一个下限，或在它们之上放一个先验（prior），就能消除这些退化尖峰。一旦至少与起点一样好的参数集是紧致（compact）的，EM 的每一个极限点（limit point）都保证是正则化问题的驻点 :cite:`Wu.1983`。

![高斯混合似然的退化极大值。第一个分量（蓝色）覆盖 $n-1$ 个数据点（圆点）。第二个（橙色）坐在剩下的那个点上，$\mu_2=x_1$，标准差 $\sigma_2=\epsilon$。当 $\epsilon$ 从 $0.3$ 缩到 $0.1$ 再到 $0.03$ 时，它在 $x_1$ 处的密度按 $1/\epsilon$ 增长，似然随之无界增长。](../img/mdl-prob-gmm-spikes.svg)
:label:`fig_mdl-prob-gmm-spikes`

第四条局限把我们带出 EM 本身。我们的单调性证明依赖把*精确*后验插入 E 步；每当我们必须满足于近似的 E 步，那一保证就消失。例如，*变分自编码器* :cite:`Kingma.Welling.2014` 保留完全相同的 ELBO 目标，但用一个与解码器（decoder）联合训练的编码器（encoder）神经网络 $q_{\boldsymbol{\phi}}(z\mid x)$ 替换每个点的精确后验，因为深层非线性生成器没有闭式后验。它不用精确的 EM 步，而是用随机梯度攀升 ELBO。

这里，这条界长过了引入它的算法。ELBO 里没有任何东西要求隐藏变量 $z$ 是一个簇标签：如果我们把模型参数本身放到 $z$ 的位置，E 步所要的后验就是参数上的后验，正是我们在 :numref:`sec_mdl-maximum_likelihood` 末尾仍想要的那个对象。那个后验也很少以闭式可得，因此 :numref:`sec_mdl-bayesian-computation` 转向我们用来近似它并从中采样的实用方法。

## 小结

当模型包含隐藏变量时，它的边缘似然把一个和困在对数里面，把本会是简单计数与平均的事情，变成一个没有闭式的优化问题。引入隐藏变量上的概率猜测 $q$，就把容易的完全数据目标恢复为一条下界：ELBO 比对数证据低的量，恰好是从 $q$ 到真实潜后验的 KL 散度。EM 在合上那个间隙（E 步）与对参数最大化所得下界（M 步）之间交替。尽管每一次迭代都保证从不降低似然，EM 可能停在非最优的驻点，需要方差下限或先验来防止连续混合中的退化尖峰，并且需要精确后验才能保住它的单调性保证。

## 练习

1. [code] **EM 速度与缺失信息。** ● 考虑混合 $p(x\mid\pi)=\pi f_0(x)+(1-\pi)f_1(x)$，其中分量 $f_0=\mathcal N(\cdot\,;0,1)$ 与 $f_1=\mathcal N(\cdot\,;\Delta,1)$ 已知，只有混合权重 $\pi$ 未知。
    1. 证明 EM 按 $\pi^{(t+1)}=M(\pi^{(t)})$ 更新权重，其中 $M(\pi)=\tfrac1n\sum_i r_i(\pi)$，责任度为 $r_i(\pi)=\pi f_0(x_i)/p(x_i\mid\pi)$。
    1. 在不动点 $\hat\pi=M(\hat\pi)$ 附近，每一次迭代大约把误差乘以 $M'(\hat\pi)$。在 $\hat\pi$ 处定义观测信息（observed information） $I_{\textrm{obs}}=-\frac{d^2}{d\pi^2}\sum_i\log p(x_i\mid\pi)$，以及若标签被观测到它们会携带的完全数据信息（complete-data information） $I_{\textrm{com}}=n/(\hat\pi(1-\hat\pi))$（比较 :numref:`sec_mdl-maximum_likelihood`）。证明

       $$M'(\hat\pi)=1-\frac{I_{\textrm{obs}}}{I_{\textrm{com}}}.$$

       用责任度表达两边，并使用 $\sum_i r_i(\hat\pi)=n\hat\pi$。:citet:`Dempster.Laird.Rubin.1977` 证明这一结果的一般形式：EM 的收敛速率（convergence rate）由潜变量所隐藏的信息比例支配。
    1. 对每个 $\Delta\in\{0.5,1,2,4\}$，以 $\pi=0.3$ 抽取 $n=10{,}000$ 个点，从 $\pi^{(0)}=0.5$ 运行 EM，并把测得的相继误差之比与 (b) 的预测比较。从一次长运行取出 $\hat\pi$，每个 $\Delta$ 需要多少次迭代才能把误差降到 $10^{-6}$ 以下？
    1. 比值 $I_{\textrm{obs}}/I_{\textrm{com}}$ 对 $\hat\pi$ 的标准误（standard error）意味着什么，与一份同样大小、标签被观测到的数据集相比？
   :exlabel:`ex_mdl-maximum-likelihood-em-missing-information`

1. **用手算这条界。** 取正文中的单个观测 $x=0.5$ 以及两个等权分量 $\mathcal N(-1,1)$ 与 $\mathcal N(1,1)$。
    1. 计算 $\log p(x)$，以及均匀猜测 $q=(\tfrac12,\tfrac12)$ 与后验 $q=(0.27,0.73)$ 的 ELBO :eqref:`eq_mdl-elbo`，验证正文引用的数值。
    1. 直接计算 KL 散度，对均匀猜测验证 :eqref:`eq_mdl-elbo-gap`。
    1. 硬猜测把全部 $q$ 放在右分量上。计算它的 ELBO 与它的间隙。一个在硬猜测与 M 步之间交替的算法仍然从不降低 ELBO；为什么它的对数似然不再保证增加？
   :exlabel:`ex_mdl-latent-elbo-by-hand`

1. **作为极限的 K-means。** 设高斯混合的全部 $K$ 个分量共享相等权重与单一固定方差 $\sigma^2$，因此只拟合均值。
    1. 把责任度 $r_{ik}$ 写成 $-(x_i-\mu_k)^2/(2\sigma^2)$ 在 $k$ 上的 softmax。哪个量扮演温度（temperature）的角色？证明当 $\sigma^2\to0$ 时，只要最近均值唯一，最近均值的责任度就趋于 $1$。
    1. 证明 M 步 :eqref:`eq_mdl-gmm-mstep` 随后把每个均值设为分配给它的点的平均，并且两步合在一起从不增加 $\sum_i (x_i-\mu_{z_i})^2$，其中 $z_i$ 是分配给点 $i$ 的分量。
    1. 在正文的对称起步中，两个均值从同一点开始。K-means 从这样的起步会做什么，这对实现应当如何打破平局意味着什么？
   :exlabel:`ex_mdl-latent-kmeans-limit`

[讨论](https://d2l.discourse.group/t/36881)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.7]{.kicker}

潜变量模型、期望最大化与证据下界（Latent Variable Models, EM, and the ELBO）<br>**混合模型 · 边缘对数似然 · 软责任度 · 证据下界 · 坐标上升 · 陷阱**
:::
:::

::: {.slide title="来自两个总体的 500 个点，标签丢失（500 Points from Two Populations, Labels Lost）"}
[动机与核心问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **有观测标签（完全数据）：** 拟合 $K$ 个高斯总体，只需每个簇的闭式样本比例、均值与方差。
- **没有标签（潜变量）：** 每个观测的概率对隐藏总体求和，把一个和困在似然的对数里面。
- **统一策略：** 用软后验概率 $q(z)$ 替换缺失标签，并最大化**证据下界（ELBO）**。
:::

::: {.col .fig .big}
@fig:ch36-prob-lost-labels
:::
:::
:::

::: {.slide title="带潜变量的联合似然与边缘似然（Joint and Marginal Likelihoods with Latent Variables）"}
[生成结构]{.kicker}

::: {.cols .vc}
::: {.col}
$$p(x, z \mid \boldsymbol{\theta}) = p(z \mid \boldsymbol{\theta})\,p(x \mid z, \boldsymbol{\theta}), \qquad p(x \mid \boldsymbol{\theta}) = \sum_{z} p(x, z \mid \boldsymbol{\theta})$$

- **生成故事（$z \to x$）：** 先抽取隐藏原因 $z \sim p(z \mid \boldsymbol{\theta})$，再生成观测 $x \sim p(x \mid z, \boldsymbol{\theta})$。
- **边缘似然（证据）：** 因为只观测到 $x$，$p(x \mid \boldsymbol{\theta})$ 对每一个可能的潜状态 $z$ 求和或积分。
:::

::: {.col .fig}
@fig:ch36-prob-latent-dag
:::
:::
:::

::: {.slide title="完全数据神谕与观测数据混合负对数似然（Complete-Data Oracle vs. Observed-Data Mixture NLL）"}
[高斯混合模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$\ell(\boldsymbol{\theta}) = -\sum_{i=1}^n \log \Biggl(\sum_{k=1}^K \pi_k\,\mathcal{N}(x_i;\, \mu_k, \sigma_k^2)\Biggr)$$

- **完全数据神谕（$z_i$ 已知）：** 对数直接打到 $\mathcal{N}(x_i; \mu_{z_i}, \sigma_{z_i}^2)$，解耦成 $K$ 个闭式二次式。
- **观测混合（$z_i$ 隐藏）：** 和 $\sum_{k=1}^K$ 坐在 $\log(\cdot)$ *里面*，把全部 $3K$ 个参数在每一个数据点上耦合起来。
:::

::: {.col .fig}
@fig:ch36-prob-oracle-vs-mixture
:::
:::
:::

::: {.slide title="经由贝叶斯法则的软概率猜测（Soft Probabilistic Guesses via Bayes' Rule）"}
[后验责任度]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(z = 1 \mid x = 0.5) = \frac{0.5\,e^{-(0.5 + 1)^2 / 2}}{0.5\,e^{-(0.5 + 1)^2 / 2} + 0.5\,e^{-(0.5 - 1)^2 / 2}} = \frac{1}{1 + e} \approx 0.27$$

- **分数责任度：** 在 $0.5\,\mathcal{N}(-1, 1) + 0.5\,\mathcal{N}(1, 1)$ 下，贝叶斯法则把 $x = 0.5$ 软分配（$27\%$ 给分量 $1$，$73\%$ 给分量 $2$）。
- **平滑的不确定性：** 责任度在 $x = 0$ 处按 $50/50$ 分裂，到 $x = 3$ 处锐化到 $0.2\% / 99.8\%$。
:::

::: {.col .fig}
@fig:ch36-prob-soft-resp
:::
:::
:::

::: {.slide title="推导证据下界（Deriving the Evidence Lower Bound (ELBO)）"}
[Jensen 不等式]{.kicker}

::: {.cols .vc}
::: {.col}
$$\log p(x \mid \boldsymbol{\theta}) = \log \sum_{z} q(z)\,\frac{p(x, z \mid \boldsymbol{\theta})}{q(z)} \ge \sum_{z} q(z) \log \frac{p(x, z \mid \boldsymbol{\theta})}{q(z)} =: \mathcal{L}(q, \boldsymbol{\theta})$$

- **把 $\log$ 推进和的里面：** 对潜状态上的*任何*分布 $q(z)$，$\log$ 的凹性（$\log \mathbb{E}_q[Y] \ge \mathbb{E}_q[\log Y]$）给出一条全局下界。
- **可处理的联合对数密度：** 在 $\mathcal{L}(q, \boldsymbol{\theta})$ 里面，对数直接作用在完全数据乘积 $p(x, z \mid \boldsymbol{\theta})$ 上。
:::

::: {.col .fig}
@fig:ch36-prob-jensen-elbo
:::
:::
:::

::: {.slide title="证据下界的解剖：能量加熵（Anatomy of the ELBO: Energy Plus Entropy）"}
[分解下界]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathcal{L}(q, \boldsymbol{\theta}) = \mathbb{E}_{q(z)}\bigl[\log p(x, z \mid \boldsymbol{\theta})\bigr] + H(q)$$

- **期望完全数据对数似然（$\mathbb{E}_q[\log p(x, z \mid \boldsymbol{\theta})]$）：** 由软概率 $q(z)$ 加权的可处理神谕目标。
- **香农熵奖励（Shannon entropy bonus，$H(q) = -\sum_z q(z)\log q(z)$）：** 奖励铺开的猜测 $q(z)$，并在对 $\boldsymbol{\theta}$ 优化时掉出去。
:::

::: {.col .fig}
@fig:ch36-prob-elbo-anatomy
:::
:::
:::

::: {.slide title="基本的证据下界–KL 分解（The Fundamental ELBO–KL Decomposition）"}
[精确间隙恒等式]{.kicker}

::: {.cols .vc}
::: {.col}
- **间隙的精确恒等式：** 把 $p(x, z \mid \boldsymbol{\theta}) = p(z \mid x, \boldsymbol{\theta})\,p(x \mid \boldsymbol{\theta})$ 代入 $\mathcal{L}(q, \boldsymbol{\theta})$ 证明：
  $$\log p(x \mid \boldsymbol{\theta}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\mathrm{KL}}\bigl(q(z) \,\|\, p(z \mid x, \boldsymbol{\theta})\bigr)$$
- **非负性与紧性：** 因为 $D_{\mathrm{KL}} \ge 0$，处处有 $\mathcal{L}(q, \boldsymbol{\theta}) \le \log p(x \mid \boldsymbol{\theta})$，等号（$\mathcal{L} = \log p$）成立当且仅当 $q(z) = p(z \mid x, \boldsymbol{\theta})$。
- **几何相切：** 把 $q$ 设为 $\boldsymbol{\theta}^{(t)}$ 处的后验，使下界曲线在 $\boldsymbol{\theta}^{(t)}$ 处与真实对数似然曲线相切。
:::

::: {.col .fig}
@fig:mdl-prob-elbo
:::
:::
:::

::: {.slide title="算例：用手度量证据下界间隙（Worked Example: Measuring the ELBO Gap by Hand）"}
[在 x = 0.5 处的数值验证]{.kicker}

::: {.cols .vc}
::: {.col}
- **在 $x = 0.5$ 处的精确恒等式（$\log p(x) = -1.42$）：** 对每一个猜测 $q(z)$，$\mathcal{L}(q) + D_{\mathrm{KL}}(q \,\|\, p(z \mid x)) = -1.42$ 奈特。
- **精确后验 $q = (0.27, 0.73)$：** 达到 $\mathcal{L} = -1.42$，KL 间隙为零。
- **为什么硬分配 $(0, 1)$ 比均匀 $(0.5, 0.5)$ 损失两倍：** 设 $q = (0, 1)$ 放弃熵奖励（$H(q) = 0$），招致 $0.31$ 奈特的 KL 间隙，而 $(0.5, 0.5)$ 为 $0.12$ 奈特。
:::

::: {.col .fig .big}
@fig:ch36-prob-elbo-gap-bars
:::
:::
:::

::: {.slide title="作为坐标上升的期望最大化（Expectation–Maximization as Coordinate Ascent）"}
[EM 算法]{.kicker}

::: {.cols .vc}
::: {.col}
- **E 步（期望）：** 固定 $\boldsymbol{\theta}^{(t)}$，并把每个 $q_i^{(t)}(z) = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$，把 KL 间隙合到零，使 ELBO 触及 $\log P(X \mid \boldsymbol{\theta}^{(t)})$。
- **M 步（最大化）：** 固定责任度 $q_i^{(t)}$，并对 $\boldsymbol{\theta}$ 最大化期望完全数据对数似然：
  $$\boldsymbol{\theta}^{(t+1)} = \mathop{\mathrm{argmax}}_{\boldsymbol{\theta}} \sum_{i=1}^n \mathbb{E}_{q_i^{(t)}(z)}\bigl[\log p(x_i, z \mid \boldsymbol{\theta})\bigr]$$
:::

::: {.col .fig}
@fig:ch36-prob-em-loop
:::
:::
:::

::: {.slide title="定理：期望最大化单调改进似然（Theorem: EM Monotonically Improves Likelihood）"}
[收敛保证]{.kicker}

为什么 EM 的一步从不降低真实的观测数据对数似然 $\log P(X \mid \boldsymbol{\theta})$？把三个关系串起来，一行就证明单调性：

$$\log P(X \mid \boldsymbol{\theta}^{(t+1)}) \ge \sum_{i=1}^n \mathcal{L}\bigl(q_i^{(t)}, \boldsymbol{\theta}^{(t+1)}\bigr) \ge \sum_{i=1}^n \mathcal{L}\bigl(q_i^{(t)}, \boldsymbol{\theta}^{(t)}\bigr) = \log P(X \mid \boldsymbol{\theta}^{(t)})$$

1. **全局下界（$\ge$）：** 对任何 $q_i^{(t)}$，ELBO 在新参数 $\boldsymbol{\theta}^{(t+1)}$ 处都是 $\log P(X \mid \boldsymbol{\theta})$ 的有效下界。
2. **M 步优化（$\ge$）：** 选择 $\boldsymbol{\theta}^{(t+1)}$ 来最大化该界，保证 $\sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t+1)}) \ge \sum_i \mathcal{L}(q_i^{(t)}, \boldsymbol{\theta}^{(t)})$。
3. **E 步紧性（$=$）：** 因为 $q_i^{(t)}$ 被设为 $\boldsymbol{\theta}^{(t)}$ 处的精确后验，$\boldsymbol{\theta}^{(t)}$ 处的 KL 间隙为零。

::: {.d2l-note .rule}
**为什么精确后验要紧：** 如果一个算法用硬 $0/1$ 分配替换 E 步，它仍然单调攀升 ELBO，但因为第三步不再是等式，真实对数似然 $\log P(X \mid \boldsymbol{\theta})$ 不再保证增加。
:::
:::

::: {.slide title="高斯混合的闭式期望最大化更新（Closed-Form EM Updates for Gaussian Mixtures）"}
[软计数与平均]{.kicker}

把 E 步与 M 步用到 $K$ 分量高斯混合模型上，得到简单的责任度加权样本统计量：

- **E 步（后验责任度 $r_{ik} = q_i(z=k)$）：**
  $$r_{ik} = \frac{\pi_k\,\mathcal{N}(x_i;\, \mu_k, \sigma_k^2)}{\sum_{j=1}^K \pi_j\,\mathcal{N}(x_i;\, \mu_j, \sigma_j^2)}$$
- **M 步（加权计数、均值与方差，其中 $n_k = \sum_{i=1}^n r_{ik}$）：**
  $$\pi_k \leftarrow \frac{n_k}{n}, \qquad \mu_k \leftarrow \frac{1}{n_k}\sum_{i=1}^n r_{ik}\,x_i, \qquad \sigma_k^2 \leftarrow \frac{1}{n_k}\sum_{i=1}^n r_{ik}(x_i - \mu_k)^2$$
- **作为零方差极限的 K-means：** 当 $\pi_k = 1/K$ 且所有分量共享固定方差 $\sigma^2 \to 0$ 时，softmax 责任度 $r_{ik} \propto \exp\bigl(-(x_i-\mu_k)^2/(2\sigma^2)\bigr)$ 硬化成对最近质心（centroid）的 $0/1$ 指示变量（indicator）。
:::

::: {.slide title="在 NumPy 中实现一维高斯混合期望最大化（Implementing 1D Gaussian Mixture EM in NumPy）"}
[代码实现]{.kicker}

在向量化的 NumPy 里，对来自 $0.6\,\mathcal{N}(-2.0, 0.8^2) + 0.4\,\mathcal{N}(1.5, 0.6^2)$ 的 $n = 500$ 个观测，整个 EM 循环只需十几行：

@maximum-likelihood-em-gmm
:::

::: {.slide title="在 NumPy 中实现一维高斯混合期望最大化（续）（Implementing 1D Gaussian Mixture EM in NumPy (cont.)）"}
[代码实现]{.kicker}

::: {.d2l-note}
把形状为 `(n, 1)` 的 `x[:, None]` 与形状为 `(K,)` 的参数数组广播，一步算出 `(n, K)` 的联合密度矩阵 `joint`；沿行归一化得到 `r`（E 步），沿列求和得到 `n_k`（M 步）。
:::
:::

::: {.slide title="从非对称初始化出发的快速收敛（Rapid Convergence from an Asymmetric Initialization）"}
[经验轨迹]{.kicker}

从两个严重重叠、中心在 $\mu = (-0.5, 0.5)$、等权 $\pi = (0.5, 0.5)$ 的单位方差分量出发，我们运行 $30$ 次 EM 迭代：

@!mdl-maximum-likelihood-expectation-maximization-1

- **单调攀升：** 对数似然大约攀升 $400$ 奈特（从 $\approx -1{,}280$ 到 $\approx -860$），几乎全部增益在前 $6$ 步取得。
- **缺失信息支配速度：** 在不动点附近，EM 的线性收敛速率等于 $1 - I_{\mathrm{obs}}/I_{\mathrm{com}}$——被缺失标签隐藏的费舍尔信息（Fisher information）比例。分离良好的簇（$I_{\mathrm{obs}} \approx I_{\mathrm{com}}$）在几步内收敛。
:::

::: {.slide title="陷阱 1：标签切换与对称陷阱（Pitfall 1: Label Switching and Symmetry Traps）"}
[不可识别性与鞍点]{.kicker}

置换 $K$ 个分量指标，产生 $K!$ 个相同的全局极大值（*标签切换*）。危险得多的是把两个分量相同地初始化在 $\mu = (0, 0)$ 与 $\sigma = (1, 1)$：

@!mdl-maximum-likelihood-expectation-maximization-2

- **锁住的责任度：** 因为两个分量起步相同，它们在每一个观测 $x_i$ 上收到相同的责任度 $r_{i1} = r_{i2} = 0.5$，因此 M 步把它们永远更新到完全相同的总体均值与标准差。
- **驻点，不是极大值：** EM 被困在一个单高斯鞍点（saddle point），比两簇拟合低 $100$ 奈特以上——与神经网络一层里隐藏单元用相同权重初始化时发生的完全相同的对称陷阱。
:::

::: {.slide title="陷阱 2：无界似然与方差尖峰（Pitfall 2: Unbounded Likelihood and Variance Spikes）"}
[退化的全局极大值]{.kicker}

::: {.cols .vc}
::: {.col}
$$\ell(\boldsymbol{\theta}) \le \log\bigl(n\sqrt{2\pi}\bigr) + \log\epsilon + \mathrm{const} \xrightarrow{\epsilon \to 0} -\infty$$

- **方差尖峰的机制：** 把分量 $2$ 中心放在单个点上（$\mu_2 = x_1$）并让 $\sigma_2 = \epsilon \to 0$，把它的密度 $\frac{1}{\sqrt{2\pi}\epsilon} \to \infty$ 驱向无穷（正如异方差（heteroscedastic）回归负对数似然在 $\hat{y}_i = y_i$ 且 $\hat{\sigma}_i \to 0$ 时那样）。
- **实用修补：** 强制方差下限 $\sigma_k^2 \ge \sigma_{\min}^2 > 0$，或在 $\sigma_k^2$ 上放一个逆伽马先验（inverse-gamma prior）。
:::

::: {.col .fig}
@fig:ch36-prob-gmm-spikes
:::
:::
:::

::: {.slide title="从精确期望最大化到变分自编码器（From Exact EM to Variational Autoencoders (VAEs)）"}
[摊销变分推断（amortized variational inference）]{.kicker}

::: {.cols .vc}
::: {.col}
- **难以处理的深层后验：** 当连续潜编码 $z \in \mathbb{R}^d$ 穿过深层非线性解码器 $p_{\boldsymbol{\theta}}(x \mid z)$ 时，精确后验 $p(z \mid x, \boldsymbol{\theta})$ 没有闭式。
- **摊销（amortized）编码器 $q_{\boldsymbol{\phi}}(z \mid x)$：** 一个神经网络直接从 $x$ 预测 $(\boldsymbol{\mu}_{\boldsymbol{\phi}}(x), \log\boldsymbol{\sigma}_{\boldsymbol{\phi}}(x))$。
- **在证据下界上的联合随机梯度下降：** 重参数化（reparameterization） $z = \boldsymbol{\mu} + \boldsymbol{\sigma} \odot \boldsymbol{\epsilon}$，通过反向传播穿过 $\sum_i \mathcal{L}(q_{\boldsymbol{\phi}}(\cdot \mid x_i), \boldsymbol{\theta})$，联合训练 $(\boldsymbol{\theta}, \boldsymbol{\phi})$。
:::

::: {.col .fig .big}
@fig:ch36-prob-vae-amortized
:::
:::
:::

::: {.slide title="统一期望最大化、变分自编码器与贝叶斯变分推断（Unifying EM, VAEs, and Bayesian Variational Inference）"}
[一条界的三个实例]{.kicker}

分解 $\log \text{Evidence} = \mathrm{ELBO}(q) + D_{\mathrm{KL}}(q \,\|\, \text{Posterior})$ 统一了统计学习与深度生成建模中的三个主要算法：

| 方法 | 未观测变量 | 变分分布 $q$ | 如何最大化 $\mathrm{ELBO}$ | KL 间隙是否合到 $0$？ |
| :--- | :--- | :--- | :--- | :--- |
| **EM 算法** | 每个样本的离散簇 $z_i \in \{1,\dots,K\}$ | 每个点的精确表格分布 $q_i(z_i)$ | 坐标上升（闭式 E 步与 M 步） | **是**（每次 E 步之后 $q_i = p(z_i \mid x_i, \boldsymbol{\theta}^{(t)})$） |
| **变分自编码器** | 每个样本的连续编码 $\mathbf{z}_i \in \mathbb{R}^d$ | 摊销编码器网络 $q_{\boldsymbol{\phi}}(\mathbf{z}_i \mid \mathbf{x}_i)$ | 经由重参数化对 $(\boldsymbol{\theta}, \boldsymbol{\phi})$ 做联合随机梯度下降 | **否**（受编码器族容量限制） |
| **贝叶斯变分推断（§{sec_mdl-bayesian-computation}）** | 全局模型参数 $\boldsymbol{\theta} \in \mathbb{R}^p$ | 参数族 $q_{\boldsymbol{\psi}}(\boldsymbol{\theta})$（例如高斯） | 对变分 $\boldsymbol{\psi}$ 在 $\mathcal{L}(\boldsymbol{\psi})$ 上做梯度上升 | **否**（最小化反向 KL $D_{\mathrm{KL}}(q_{\boldsymbol{\psi}} \,\|\, p(\boldsymbol{\theta}\mid\mathcal{D}))$） |
:::

::: {.slide title="概念检查：潜变量、期望最大化与证据下界（Concept Check: Latent Variables, EM, and the ELBO）"}
[检验你的理解]{.kicker}

1. **证据下界里的熵奖励：** 在 $x = 0.5$ 处真实后验是 $(0.27, 0.73)$，为什么硬猜测 $q = (0, 1)$ 的证据下界间隙（$0.31$ 奈特）大于拿不定主意的 $50/50$ 猜测（$0.12$ 奈特）？
2. **高斯混合期望最大化的温度极限：** 如果全部 $K$ 个高斯分量有相等混合权重 $\pi_k = 1/K$ 与共享固定方差 $\sigma^2$，当 $\sigma^2 \to 0$ 时，E 步责任度 $r_{ik}$ 与 M 步均值 $\mu_k$ 会发生什么？
3. **为什么硬期望最大化可能降低似然：** 如果一个算法用硬分配 $q_i(z) = \mathbf{1}\{z = k^*(x_i)\}$ 替换 E 步，它仍然单调增加证据下界。为什么真实对数似然 $\log P(X \mid \boldsymbol{\theta})$ 可能下降？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 硬猜测在分量 $1$ 上放零质量（$H(q) = 0$），并招致 $D_{\mathrm{KL}} = 1 \cdot \log\frac{1}{0.73} = 0.31$ 奈特，而 $50/50$ 猜测保留 $H(q) = \log 2 = 0.69$ 奈特的熵，并且在 KL 散度上更接近 $(0.27, 0.73)$。
2. 责任度 $r_{ik} = \frac{\exp(-(x_i-\mu_k)^2/(2\sigma^2))}{\sum_j \exp(-(x_i-\mu_j)^2/(2\sigma^2))}$ 构成温度为 $2\sigma^2$ 的 softmax；当 $\sigma^2 \to 0$ 时，对最近质心 $\mu_k$ 有 $r_{ik} \to 1$，把期望最大化直接化成 **K-means**。
3. 因为硬分布 $q_i$ 从不等于软后验 $p(z \mid x_i, \boldsymbol{\theta}^{(t)})$，KL 间隙 $D_{\mathrm{KL}}(q_i \,\|\, p) > 0$ 在 $\boldsymbol{\theta}^{(t)}$ 处不消失，打破相切等式 $\mathcal{L}(q^{(t)}, \boldsymbol{\theta}^{(t)}) = \log P(X \mid \boldsymbol{\theta}^{(t)})$。
:::
:::

::: {.slide title="小结：潜变量、期望最大化与证据下界（Summary: Latent Variables, EM, and the ELBO）"}
[要点]{.kicker}

| 概念 | 数学形式 | 统计学与深度学习中的角色 |
| :--- | :--- | :--- |
| **边缘对数似然** | $\log p(x \mid \boldsymbol{\theta}) = \log \sum_z p(z \mid \boldsymbol{\theta})\,p(x \mid z, \boldsymbol{\theta})$ | $\log$ 里面的和耦合全部参数，并挡住闭式最大似然估计 |
| **证据下界** | $\mathcal{L}(q, \boldsymbol{\theta}) = \mathbb{E}_q[\log p(x, z \mid \boldsymbol{\theta})] + H(q)$ | 经由 Jensen 不等式把 $\log$ 移回联合密度 |
| **精确 KL 间隙恒等式** | $\log p(x \mid \boldsymbol{\theta}) = \mathcal{L}(q, \boldsymbol{\theta}) + D_{\mathrm{KL}}\bigl(q(z) \,\|\, p(z \mid x, \boldsymbol{\theta})\bigr)$ | 表明处处 $\mathcal{L} \le \log p$，等号成立当且仅当 $q$ 是真实后验 |
| **期望最大化坐标上升** | E 步：$q_i^{(t)} = p(z \mid x_i, \boldsymbol{\theta}^{(t)})$；M 步：$\operatorname{argmax}_{\boldsymbol{\theta}} \sum_i \mathcal{L}$ | 每一次迭代都单调增加 $\log P(X \mid \boldsymbol{\theta})$ |
| **高斯混合软计数** | $r_{ik} \propto \pi_k \mathcal{N}(x_i; \mu_k, \sigma_k^2)$；$\mu_k = \frac{1}{n_k}\sum_i r_{ik}x_i$ | 软化神谕估计量；当共享 $\sigma^2 \to 0$ 时化成 K-means |
| **期望最大化陷阱** | 对称陷阱（$\mu_1 = \mu_2$）与方差尖峰（$\sigma_k \to 0$） | 需要随机重启，以及方差下限或 $\sigma_k^2$ 上的先验 |
:::
