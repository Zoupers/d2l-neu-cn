# 去噪与得分（Denoising and the Score）
:label:`sec_diffusion-denoising`

用平方误差（squared error）训练的网络，学到的是给定输入时其目标的条件期望（conditional expectation）（:numref:`sec_gan_beyond`）。把干净数据点 $\mathbf{x}_0 \sim p$ 用各向同性（isotropic）的高斯噪声 $\sigma \boldsymbol\epsilon$ 腐蚀成 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma \boldsymbol\epsilon$，最优的最小二乘去噪器（least-squares denoiser）因此就是后验均值（posterior mean）$\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$。按 *Tweedie 公式*（Tweedie's formula） :cite:`Robbins.1956,Miyasawa.1961,Efron.2011`，这个后验均值直接由含噪数据对数密度的梯度 $\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$ 决定，该梯度称为*得分*（score）函数。此外，:citet:`Vincent.2011` 证明：把网络回归到高斯扰动核（perturbation kernel）的得分上，就能拟合 $\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$，而不必接触底层数据密度 $p$。

学得分而不是密度本身，就绕开了基于能量的模型（energy-based model）所要求的、难以计算的归一化常数（normalizing constant），同时又给出经基于梯度的马尔可夫链蒙特卡洛（Markov chain Monte Carlo, MCMC）——例如 Langevin 动力学（Langevin dynamics）——生成样本所需要的向量场（vector field）。本节先引入一个二维高斯混合（Gaussian mixture），它的密度（density）、得分和后验均值在每一个噪声水平（noise level）上都是精确的。我们用这个基准（benchmark）核对 Tweedie 公式，考察为什么在任何一个单一噪声水平 $\sigma$ 上训练的得分模型，不能同时分辨局部的模式（mode）结构与全局的模式权重，最后把单水平的去噪（denoising）用到 Fashion-MNIST 图像上。

```{.python .input #denoising-denoising-score-matching}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #denoising-denoising-score-matching}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #denoising-denoising-and-the-score-1}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

## 贯穿全章的例子（The Running Example）

我们要一个分布，使本章的每一个量在每一个噪声水平上都是精确的，从而每一个学到的场和每一个采样器（sampler）都能对照真相来检查。平面上的高斯混合就够了。我们的混合有三个分量，均值是 $(-2.5, -1.5)$、$(2.5, -1.5)$ 和 $(0, 2.5)$，混合权重 $\pi_k = 0.5, 0.3, 0.2$，每个坐标共用标准差（standard deviation）$s = 0.5$。模式之间的距离远大于它们的宽度，所以密度在它们之间有深谷，而不相等的权重让采样器有机会出错。

密度 $p$ 的*得分*是它的对数的梯度 $\nabla \log p(\mathbf{x})$，一个指向密度增长最快方向的向量场。对混合 $p(\mathbf{x}) = \sum_k \pi_k\, \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I})$，它写成

$$
\begin{aligned}
\nabla \log p(\mathbf{x}) &= \sum_k r_k(\mathbf{x})\, \frac{\boldsymbol\mu_k - \mathbf{x}}{s^2}, \\
r_k(\mathbf{x}) &= \frac{\pi_k\, \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I})}{p(\mathbf{x})}.
\end{aligned}
$$
:eqlabel:`eq_diffusion-mixture-score`

每个分量把点拉向自己的均值，这些拉力按*责任*（responsibility）$r_k(\mathbf{x})$ 平均，也就是 $\mathbf{x}$ 来自分量 $k$ 的后验概率（:numref:`fig_diffusion-score-field`）。权重 $\pi_k$ 只通过责任进入。靠近一个模式时，无论权重如何，总有一个责任接近一，所以权重只在谷里改变得分，而谷里点很少。这句话看起来无害，它却将决定得分模型能学到什么。

![得分是对数密度的梯度。左：一维的双峰密度（上）及其得分（下），在两个模式处以及它们之间的谷处为零。右：贯穿全章的例子，密度画成阴影等高线，得分场画成指向模式的箭头（箭头长度作了截断）。](../img/mdl-diffusion-score-field.svg)
:label:`fig_diffusion-score-field`

噪声让高斯的混合仍然是高斯的混合。给一次抽取加上标准差为 $\sigma$ 的高斯噪声，就是给每个分量的方差加上 $\sigma^2$，于是 $s^2$ 变成 $s^2 + \sigma^2$，密度、得分和后验均值在每一个噪声水平上都有闭式。下面的类计算这三者；它的参数 `alpha` 是干净点上的一个尺度，在下一节之前保持为一。

```{.python .input #denoising-the-running-example-1}
%%tab pytorch
class GaussianMixture:  #@save
    """A mixture of isotropic Gaussians, exact at every noise level."""
    def __init__(self, means, weights, std, device=None):
        self.means = torch.tensor(means, dtype=torch.float32, device=device)
        self.weights = torch.tensor(weights, dtype=torch.float32,
                                    device=device)
        self.std = std

    @staticmethod
    def three_modes(device=None):
        """The chapter's running example, with mode weights 0.5/0.3/0.2."""
        return GaussianMixture([[-2.5, -1.5], [2.5, -1.5], [0.0, 2.5]],
                               [0.5, 0.3, 0.2], 0.5, device)

    def sample(self, n):
        """n draws from the mixture."""
        k = torch.multinomial(self.weights, n, replacement=True)
        return self.means[k] + self.std * torch.randn(
            n, self.means.shape[1], device=self.means.device)

    def _modes(self, x, alpha, sigma):
        """Per-mode log densities, offsets x - alpha mu_k, variances, alpha."""
        a, s = (torch.as_tensor(v, dtype=x.dtype, device=x.device)
                .reshape(-1, 1, 1) for v in (alpha, sigma))
        var = (a * self.std) ** 2 + s ** 2
        r = x[:, None] - a * self.means
        log_p = (torch.log(self.weights) - (r ** 2).sum(-1) / (2 * var[..., 0])
                 - x.shape[1] / 2 * torch.log(2 * torch.pi * var[..., 0]))
        return log_p, r, var, a

    def log_prob(self, x, alpha=1.0, sigma=0.0):
        """log p(x) for x = alpha x0 + sigma eps."""
        return torch.logsumexp(self._modes(x, alpha, sigma)[0], 1)

    def score(self, x, alpha=1.0, sigma=0.0):
        """The gradient of log p(x) for x = alpha x0 + sigma eps."""
        log_p, r, var, _ = self._modes(x, alpha, sigma)
        return -(torch.softmax(log_p, 1)[..., None] * r / var).sum(1)

    def posterior_mean(self, x, alpha, sigma):
        """E[x0 | x]; finite at alpha = 0 and at sigma = 0."""
        log_p, r, var, a = self._modes(x, alpha, sigma)
        return (torch.softmax(log_p, 1)[..., None]
                * (self.means + a * self.std ** 2 / var * r)).sum(1)
```

```{.python .input #denoising-the-running-example-1}
%%tab jax
class GaussianMixture:  #@save
    """A mixture of isotropic Gaussians, exact at every noise level."""
    def __init__(self, means, weights, std):
        self.means = jnp.array(means, dtype=jnp.float32)
        self.weights = jnp.array(weights, dtype=jnp.float32)
        self.std = std

    @staticmethod
    def three_modes():
        """The chapter's running example, with mode weights 0.5/0.3/0.2."""
        return GaussianMixture([[-2.5, -1.5], [2.5, -1.5], [0.0, 2.5]],
                               [0.5, 0.3, 0.2], 0.5)

    def sample(self, key, n):
        """n draws from the mixture."""
        k1, k2 = jax.random.split(key)
        k = jax.random.choice(k1, len(self.weights), (n,), p=self.weights)
        return self.means[k] + self.std * jax.random.normal(
            k2, (n, self.means.shape[1]))

    def _modes(self, x, alpha, sigma):
        """Per-mode log densities, offsets x - alpha mu_k, variances, alpha."""
        a, s = (jnp.asarray(v, x.dtype).reshape(-1, 1, 1)
                for v in (alpha, sigma))
        var = (a * self.std) ** 2 + s ** 2
        r = x[:, None] - a * self.means
        log_p = (jnp.log(self.weights) - (r ** 2).sum(-1) / (2 * var[..., 0])
                 - x.shape[1] / 2 * jnp.log(2 * jnp.pi * var[..., 0]))
        return log_p, r, var, a

    def log_prob(self, x, alpha=1.0, sigma=0.0):
        """log p(x) for x = alpha x0 + sigma eps."""
        return jax.nn.logsumexp(self._modes(x, alpha, sigma)[0], 1)

    def score(self, x, alpha=1.0, sigma=0.0):
        """The gradient of log p(x) for x = alpha x0 + sigma eps."""
        log_p, r, var, _ = self._modes(x, alpha, sigma)
        return -(jax.nn.softmax(log_p, 1)[..., None] * r / var).sum(1)

    def posterior_mean(self, x, alpha, sigma):
        """E[x0 | x]; finite at alpha = 0 and at sigma = 0."""
        log_p, r, var, a = self._modes(x, alpha, sigma)
        return (jax.nn.softmax(log_p, 1)[..., None]
                * (self.means + a * self.std ** 2 / var * r)).sum(1)
```

本章里，这个混合上的采样器都用同一套尺度来评判：它们的点在真实密度下的平均负对数似然（negative log-likelihood），以及 `summary` 给出的三个数。*模式权重*（mode weight）按每个点最近的均值来计数。*游离点*（stray）是离每一个均值都远于 $3s = 1.5$ 的点所占的比例。*散布*（spread）是其余的点到其最近均值的均方距离；因为它不计游离点，所以永远不超过 $(3s)^2 = 2.25$，而一个宽得过分的采样器主要表现成游离点。

```{.python .input #denoising-the-running-example-3}
%%tab pytorch
@d2l.add_to_class(GaussianMixture)  #@save
def nll(self, x):
    """Mean negative log-likelihood of clean points, in nats."""
    return -self.log_prob(x).mean()

@d2l.add_to_class(GaussianMixture)  #@save
def summary(self, x):
    """Mode weights by nearest mean, stray fraction, spread of the rest."""
    d2 = ((x[:, None] - self.means) ** 2).sum(-1)
    near, k = d2.min(1)
    inside = near < (3 * self.std) ** 2
    weights = torch.bincount(k, minlength=len(self.weights)) / len(x)
    return dict(weights=[round(w, 3) for w in weights.tolist()],
                stray=round(1 - inside.float().mean().item(), 4),
                spread=round(near[inside].mean().item(), 3))
```

```{.python .input #denoising-the-running-example-3}
%%tab jax
@d2l.add_to_class(GaussianMixture)  #@save
def nll(self, x):
    """Mean negative log-likelihood of clean points, in nats."""
    return -self.log_prob(x).mean()

@d2l.add_to_class(GaussianMixture)  #@save
def summary(self, x):
    """Mode weights by nearest mean, stray fraction, spread of the rest."""
    d2 = ((x[:, None] - self.means) ** 2).sum(-1)
    near, k = d2.min(1), d2.argmin(1)
    inside = near < (3 * self.std) ** 2
    weights = jnp.bincount(k, length=len(self.weights)) / len(x)
    return dict(weights=[round(float(w), 3) for w in weights],
                stray=round(1 - float(inside.mean()), 4),
                spread=round(float(near[inside].mean()), 3))
```

要把二维点云和这些数值摘要放在一起看，`scatter_panels` 把一组或多组样本画在共用的坐标轴上并排比较（可选地把参照数据集 `data` 以浅灰色叠在上面）：

```{.python .input #denoising-the-running-example-2}
%%tab pytorch, jax
def scatter_panels(samples, titles=None, data=None, lim=4.5,  #@save
                   size=3.0):
    """Scatter 2-D point sets side by side on equal, shared axes."""
    _, axes = d2l.plt.subplots(1, len(samples), squeeze=False,
                               figsize=(size * len(samples), size))
    for i, (ax, pts) in enumerate(zip(axes[0], samples)):
        if data is not None:
            ax.scatter(*d2l.numpy(data).T, s=2, c='lightgray')
        ax.scatter(*d2l.numpy(pts).T, s=2)
        ax.set(xlim=(-lim, lim), ylim=(-lim, lim), aspect='equal')
        if titles:
            ax.set_title(titles[i])
    return axes[0]
```

一个完美的采样器该印出什么？权重 $0.5$、$0.3$ 和 $0.2$，再加减抽样噪声。在二维里，一次高斯抽取到其均值的平方距离服从均值为 $2s^2 = 0.5$ 的指数分布，所以有比例 $e^{-(3s)^2/(2s^2)} = e^{-4.5} \approx 1\%$ 的点成为游离点，其余点的散布略低于 $0.5$。我们在 $2{,}000$ 次抽取上核对这一点，这就是本节二维实验的训练集（training set）。

```{.python .input #denoising-the-running-example-4}
%%tab pytorch
torch.manual_seed(0)
mix = d2l.GaussianMixture.three_modes()
data = mix.sample(2000)
print(mix.summary(data), f'NLL {mix.nll(data):.3f}')
d2l.scatter_panels([data], ['2,000 draws']);
```

```{.python .input #denoising-the-running-example-4}
%%tab jax
mix = d2l.GaussianMixture.three_modes()
data = mix.sample(jax.random.key(0), 2000)
print(mix.summary(data), f'NLL {mix.nll(data):.3f}')
d2l.scatter_panels([data], ['2,000 draws']);
```

这些抽取印出的正是我们预言的。这就是混合上每一个采样器要瞄准的数值。负对数似然需要多说一句。每点大约 $2.5$ 奈特（nat）是这个混合的熵（entropy）：没有任何密度模型能让新数据的平均得分更低，而一个正确采样器的点在 $p$ 下大约也是这个数。对采样器来说它是一个目标，不是一个要去打破的界：挤在模式上的点得分更低，落在谷里的点得分更高。

## 最优去噪器（The Optimal Denoiser）

开篇那个回归有两个自然的目标：干净点，以及一个指向它的向量。把它们的极小化子联系起来的那个恒等式，是本节最重要的结果。

### 噪声与回归目标（Noise and the Regression Target）

取一个噪声水平 $\sigma > 0$，抽一个干净点 $\mathbf{x}_0 \sim p$ 和标准高斯噪声 $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，形成含噪点 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma \boldsymbol\epsilon$。它的密度 $p_\sigma$ 是数据密度被宽度为 $\sigma$ 的高斯模糊之后的结果，即便 $p$ 本身不是，它也处处为正、处处光滑。去噪器 $D$ 被训练来极小化 $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$。平方误差的极小化子是给定输入时目标的条件均值，也就是本节开头回忆的那件事（:numref:`sec_gan_beyond`），所以最优去噪器是*后验均值* $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$：所有可能产生 $\tilde{\mathbf{x}}$ 的干净点的平均，每一个按它有多可能产生这一点来加权。

同一个回归可以瞄准另一个目标。给定干净点，含噪点是围绕它的高斯，而这个条件密度的得分是

$$
\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)
= \frac{\mathbf{x}_0 - \tilde{\mathbf{x}}}{\sigma^2}
= -\frac{\boldsymbol\epsilon}{\sigma},
$$
:eqlabel:`eq_diffusion-conditional-score`

一个从含噪点指回干净点的向量。*去噪得分匹配*（denoising score matching）把一个向量场 $\mathbf{s}_{\boldsymbol\theta}$ 回归到它上面 :cite:`Vincent.2011`：

$$
\begin{aligned}
J_{\mathrm{DSM}}(\boldsymbol\theta)
&= \tfrac12\, \mathbb{E}_{\mathbf{x}_0, \boldsymbol\epsilon}
\Big\| \mathbf{s}_{\boldsymbol\theta}(\mathbf{x}_0 + \sigma \boldsymbol\epsilon) + \frac{\boldsymbol\epsilon}{\sigma} \Big\|^2.
\end{aligned}
$$
:eqlabel:`eq_diffusion-dsm`

极小化子又是一个条件均值，这一次是条件得分的条件均值，而 Vincent 定理把它认出来：*含噪数据的得分，就是条件得分的后验均值*，

$$
\mathbb{E}\Big[ -\frac{\boldsymbol\epsilon}{\sigma} \,\Big|\, \tilde{\mathbf{x}} \Big] = \nabla \log p_\sigma(\tilde{\mathbf{x}}).
$$
:eqlabel:`eq_diffusion-posterior-mean-score`

证明是两行贝叶斯法则（Bayes' rule）。含噪密度是干净密度被噪声模糊的结果，$p_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}_0)\, p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\, d\mathbf{x}_0$。在积分号下求导，把核的梯度写成核乘以其对数的梯度，再除以 $p_\sigma(\tilde{\mathbf{x}})$：

$$
\begin{aligned}
\nabla \log p_\sigma(\tilde{\mathbf{x}})
&= \int \frac{p(\mathbf{x}_0)\, p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)}{p_\sigma(\tilde{\mathbf{x}})}\, \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\, d\mathbf{x}_0.
\end{aligned}
$$

这个分数就是后验 $p(\mathbf{x}_0 \mid \tilde{\mathbf{x}})$ 的贝叶斯法则，所以右端是条件得分的后验均值，也就是 :eqref:`eq_diffusion-posterior-mean-score`。这两行没有用到噪声是高斯的；梯度可以移进积分号的条件见 :numref:`sec_mdl-denoising-score-matching`。

因此，在逐对目标上的回归拟合的是 $p_\sigma$ 的得分，而我们从未把这个得分写下来。这就是本章之所以能用回归来训练生成器的原因：我们算不出数据的得分，却算得出我们自己加上去的噪声的得分。

### Tweedie 公式（Tweedie's Formula）

这两个回归，一个对着干净点，一个对着 $-\boldsymbol\epsilon/\sigma$，它们的目标由映射 $\mathbf{x}_0 \mapsto (\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2$ 联系起来。$\tilde{\mathbf{x}}$ 一旦给定，这个映射就是仿射（affine）的，所以它们的极小化子——两个条件均值——由同一个映射联系起来。解出后验均值，就得到 *Tweedie 公式* :cite:`Efron.2011`，

$$
\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2\, \nabla \log p_\sigma(\tilde{\mathbf{x}}).
$$
:eqlabel:`eq_diffusion-tweedie`

最好的去噪器，是沿含噪密度的得分向上走一步，步长为 $\sigma^2$（:numref:`fig_mdl-dyn-tweedie`）。因此去噪器、得分和噪声预测器，是同一个后验均值的三种写法：

$$
\begin{aligned}
\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) &= \tilde{\mathbf{x}} + \sigma^2\, \hat{\mathbf{s}}(\tilde{\mathbf{x}}), \\
\hat{\boldsymbol\epsilon}(\tilde{\mathbf{x}}) &= \frac{\tilde{\mathbf{x}} - \hat{\mathbf{x}}_0(\tilde{\mathbf{x}})}{\sigma} = -\sigma\, \hat{\mathbf{s}}(\tilde{\mathbf{x}}).
\end{aligned}
$$
:eqlabel:`eq_diffusion-three-predictions`

训练来输出这三者中任何一个的网络，就给出另外两个。

最小的情形说明这一步在做什么。设数据是高斯 $\mathcal{N}(\boldsymbol\mu, v\mathbf{I})$。则 $p_\sigma = \mathcal{N}(\boldsymbol\mu, (v + \sigma^2)\mathbf{I})$ 的得分是 $-(\tilde{\mathbf{x}} - \boldsymbol\mu)/(v + \sigma^2)$，Tweedie 公式给出

$$
\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \boldsymbol\mu + \frac{v}{v + \sigma^2}\, (\tilde{\mathbf{x}} - \boldsymbol\mu).
$$

去噪器把含噪的、偏离均值的偏移按因子 $v/(v + \sigma^2)$ 收缩，每个坐标的后验方差是 $v\sigma^2/(v + \sigma^2)$。取 $v = s^2 = 0.25$、$\sigma = 0.3$，这个因子是 $0.74$，每个坐标的平方误差从 $\sigma^2 = 0.09$ 降到 $0.066$。在谷以外，贯穿全章的例子的后验均值就是朝最近均值的这种收缩，所以在一个点的两个坐标上，去噪应当把平方误差从 $0.18$ 降到大约 $0.13$。

### 训练出来的得分（A Trained Score）

学到的得分能不能达到这个最好的去噪器？要弄清楚，需要一个网络，而本章所有二维实验用的是同一个小的多层感知机（multilayer perceptron, MLP）。除了这个点，它还读入噪声水平的正弦和余弦（从下一节起，读的是沿一条从数据到噪声的路径上、时间 $t \in [0, 1]$ 的正弦和余弦）。这里水平是固定的，这些特征什么也不做。从下一节起，一个网络要服务于每一档，并且必须把相邻的档分开，所以频率从每单位 $t$ 的 $1$ 弧度排到 $64$ 弧度，最快的特征在 $[0, 1]$ 上大约走完十个周期。:numref:`sec_positional-information` 的位置编码（positional encoding）是为成千上万的整数词元（token）位置造的，在这个区间上会几乎是常数或线性的。:numref:`sec_diffusion-few-step` 的少步生成器会把频率再降低，原因留到那里说。

```{.python .input #denoising-noise-and-the-regression-target}
%%tab pytorch
def time_embedding(t, dim, freqs=(1.0, 64.0)):  #@save
    """Sines and cosines of t at dim / 2 frequencies, geometric from freqs[0]
    to freqs[1] radians per unit of t (t in [0, 1])."""
    f = torch.exp(torch.linspace(math.log(freqs[0]), math.log(freqs[1]),
                                 dim // 2, device=t.device))
    args = t.float()[:, None] * f
    return torch.cat([args.sin(), args.cos()], 1)

class TimeMLP(nn.Module):  #@save
    """An MLP on a point x and the time features of one or more times;
    time_freqs: see time_embedding."""
    def __init__(self, hidden=256, depth=3, *, dim=2, num_times=1,
                 time_dim=64, time_freqs=(1.0, 64.0)):
        super().__init__()
        self.time_dim, self.time_freqs = time_dim, time_freqs
        self.embed = d2l.make_mlp([time_dim * num_times, hidden, hidden],
                                  nn.SiLU())
        self.inp = nn.Linear(dim, hidden)
        self.body = nn.Sequential(  # depth layers, each after a SiLU
            nn.SiLU(), d2l.make_mlp([hidden] * depth + [dim], nn.SiLU()))

    def forward(self, x, *ts):
        feats = [time_embedding(t, self.time_dim, self.time_freqs) for t in ts]
        return self.body(self.inp(x) + self.embed(torch.cat(feats, 1)))
```

```{.python .input #denoising-noise-and-the-regression-target}
%%tab jax
def time_embedding(t, dim, freqs=(1.0, 64.0)):  #@save
    """Sines and cosines of t at dim / 2 frequencies, geometric from freqs[0]
    to freqs[1] radians per unit of t (t in [0, 1])."""
    f = jnp.exp(jnp.linspace(math.log(freqs[0]), math.log(freqs[1]), dim // 2))
    args = jnp.asarray(t, jnp.float32)[:, None] * f
    return jnp.concatenate([jnp.sin(args), jnp.cos(args)], 1)

class TimeMLP(nnx.Module):  #@save
    """An MLP on a point x and the time features of one or more times;
    time_freqs: see time_embedding."""
    def __init__(self, hidden=256, depth=3, *, dim=2, num_times=1,
                 time_dim=64, time_freqs=(1.0, 64.0), rngs):
        self.time_dim, self.time_freqs = time_dim, time_freqs
        self.embed = d2l.make_mlp([time_dim * num_times, hidden, hidden],
                                  nnx.silu, rngs=rngs)
        self.inp = d2l.Linear(dim, hidden, rngs=rngs)
        self.body = nnx.Sequential(  # depth layers, each after a SiLU
            nnx.silu,
            d2l.make_mlp([hidden] * depth + [dim], nnx.silu, rngs=rngs))

    def __call__(self, x, *ts):
        feats = [time_embedding(t, self.time_dim, self.time_freqs) for t in ts]
        return self.body(self.inp(x) + self.embed(jnp.concatenate(feats, 1)))
```

一个训练循环服务于全章：每一步都用新的小批量（minibatch）和新的噪声跑 Adam。它还保留权重的指数移动平均（exponential moving average, EMA），这从 :numref:`sec_diffusion-images` 起才要紧；它的文档字符串列出了其余选项。

```{.python .input #gaussian-paths-experiments-on-the-running-example}
%%tab pytorch
def train_regression(model, loss_fn, batch_fn, num_steps, *,  #@save
                     lr=1e-3, cosine=False, ema_half_life=1000,
                     compiled=True):
    """Adam on loss_fn(model, batch_fn()) -> (model, EMA model, losses).

    The learning rate is constant or, with cosine=True, decays to zero along
    a cosine. The EMA model averages the weights (d2l.EMA): the weights of
    ema_half_life updates ago count half as much as the current ones. On a
    GPU, Adam is fused into one kernel and, with compiled=True, the loss and
    its gradient run as CUDA graphs: the networks of this chapter are so
    small that launching their kernels one at a time would cost more time
    than running them."""
    params = list(model.parameters())
    opt = torch.optim.Adam(params, lr=lr, fused=params[0].is_cuda)
    sched = (torch.optim.lr_scheduler.CosineAnnealingLR(opt, num_steps)
             if cosine else None)
    if compiled and params[0].is_cuda:  # loss and gradient as CUDA graphs
        loss_fn = torch.compile(loss_fn, mode='reduce-overhead',
                                dynamic=False)
    ema, losses = d2l.EMA(model, ema_half_life), []
    for _ in range(num_steps):
        loss = loss_fn(model, batch_fn())
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched:
            sched.step()
        ema.update(model)
        losses.append(loss.detach().clone())  # the graph reuses its output
    return model, ema.model, torch.stack(losses)
```

```{.python .input #gaussian-paths-experiments-on-the-running-example}
%%tab jax
def train_regression(model, loss_fn, batch_fn, num_steps, key, *,  #@save
                     lr=1e-3, cosine=False, ema_half_life=1000, chunk=500):
    """Adam on loss_fn(model, batch_fn(k1), k2) -> model, EMA model, losses.

    The learning rate is constant or, with cosine=True, decays to zero along
    a cosine. The EMA model averages the weights (d2l.EMA): the weights of
    ema_half_life updates ago count half as much as the current ones. Each
    chunk of updates is one jitted scan, a single dispatch to the device:
    the networks of this chapter are so small that dispatching their
    updates one at a time would cost more time than running them."""
    schedule = optax.cosine_decay_schedule(lr, num_steps) if cosine else lr
    opt = nnx.Optimizer(model, optax.adam(schedule), wrt=nnx.Param)
    ema = d2l.EMA(model, ema_half_life)

    @nnx.jit
    def run(model, opt, avg, batches, keys):
        @nnx.scan(in_axes=(nnx.Carry, 0, 0), out_axes=(nnx.Carry, 0))
        def step(carry, batch, key):
            model, opt, avg = carry
            loss, grads = nnx.value_and_grad(loss_fn)(model, batch, key)
            opt.update(model, grads)
            ema.average(avg, model, ema.decay)    # on the carried copy
            return (model, opt, avg), loss
        return step((model, opt, avg), batches, keys)[1]

    chunks = [min(chunk, num_steps - i)           # steps per jitted dispatch
              for i in range(0, num_steps, chunk)]
    losses = []
    for key, n in zip(jax.random.split(key, len(chunks)), chunks):
        k1, k2 = jax.random.split(key)            # batches drawn outside jit
        batches = jax.vmap(batch_fn)(jax.random.split(k1, n))
        losses.append(run(model, opt, ema.model, batches,
                          jax.random.split(k2, n)))
    return model, ema.model, jnp.concatenate(losses)
```

对这个混合，一个有两层、每层 $128$ 个单元的隐藏层的网络，把 :eqref:`eq_diffusion-dsm` 极小化 $2{,}000$ 步，每一步用 $2{,}000$ 个训练点中的 $256$ 个，并配上新的噪声，我们把训练好的得分留成只依赖于这个点的函数。

```{.python .input #denoising-noise-and-the-regression-target-1}
%%tab pytorch
def dsm_loss(net, x, sigma):
    """Denoising score matching at one noise level: regress onto -eps/sigma."""
    eps = torch.randn_like(x)
    s = net(x + sigma * eps, torch.full((len(x),), sigma))
    return 0.5 * ((s + eps / sigma) ** 2).sum(1).mean()

def fit_score(data, sigma, seed=1, num_steps=2000):
    """Train a score network at one noise level and return it as a function."""
    torch.manual_seed(seed)
    batch_fn = lambda: data[torch.randint(0, len(data), (256,))]
    net, _, _ = d2l.train_regression(
        d2l.TimeMLP(128, 2), lambda net, x: dsm_loss(net, x, sigma),
        batch_fn, num_steps)
    return lambda x: net(x, torch.full((len(x),), sigma)).detach()
```

```{.python .input #denoising-noise-and-the-regression-target-1}
%%tab jax
def dsm_loss(net, x, key, sigma):
    """Denoising score matching at one noise level: regress onto -eps/sigma."""
    eps = jax.random.normal(key, x.shape)
    s = net(x + sigma * eps, jnp.full((len(x),), sigma))
    return 0.5 * ((s + eps / sigma) ** 2).sum(1).mean()

def fit_score(data, sigma, seed=1, num_steps=2000):
    """Train a score network at one noise level and return it as a function."""
    batch_fn = lambda key: data[jax.random.randint(key, (256,), 0, len(data))]
    net, _, _ = d2l.train_regression(
        d2l.TimeMLP(128, 2, rngs=nnx.Rngs(seed)),
        lambda net, x, key: dsm_loss(net, x, key, sigma), batch_fn,
        num_steps, jax.random.key(seed))
    return lambda x: net(x, jnp.full((len(x),), sigma))
```

在 $\sigma = 0.3$，我们给 $20{,}000$ 个新点加噪，并比较对干净点的三种猜测：含噪点本身、精确的后验均值，以及用训练好的得分走的 Tweedie 步。

```{.python .input #denoising-tweedie-s-formula}
%%tab pytorch
sigma = 0.3
score = fit_score(data, sigma)
x0 = mix.sample(20000)
xt = x0 + sigma * torch.randn_like(x0)
exact = mix.posterior_mean(xt, 1.0, sigma)
for name, x0_hat in (('noisy point', xt), ('posterior mean', exact),
                     ('Tweedie, trained score', xt + sigma ** 2 * score(xt))):
    print(f'{name}: squared error {((x0_hat - x0) ** 2).sum(1).mean():.4f}')
```

```{.python .input #denoising-tweedie-s-formula}
%%tab jax
sigma = 0.3
score = fit_score(data, sigma)
k1, k2 = jax.random.split(jax.random.key(1))
x0 = mix.sample(k1, 20000)
xt = x0 + sigma * jax.random.normal(k2, x0.shape)
exact = mix.posterior_mean(xt, 1.0, sigma)
for name, x0_hat in (('noisy point', xt), ('posterior mean', exact),
                     ('Tweedie, trained score', xt + sigma ** 2 * score(xt))):
    print(f'{name}: squared error {((x0_hat - x0) ** 2).sum(1).mean():.4f}')
```

精确的后验均值把平方误差从 $0.18$ 降到大约 $0.13$，正如高斯情形所预言的，而用训练好的得分走的 Tweedie 步与它相差大约一个百分点。在 $2{,}000$ 个点上走了 $2{,}000$ 步之后，这个网络几乎是最优的去噪器，因此也是一个可用的得分。

作为得分，它比听上去要差一点。得分进入去噪器时要乘上 $\sigma^2 = 0.09$，而 Tweedie 步高出后验均值的超出误差，在期望上恰好是 $\sigma^4$ 乘以得分的均方误差；交叉项消失，是因为给定 $\tilde{\mathbf{x}}$ 时后验均值的误差平均为零。大约 $0.001$ 的差距，因此对应着得分误差 $\tfrac12\mathbb{E}\|\hat{\mathbf{s}} - \nabla \log p_\sigma\|^2$ 大约为 $0.06$。一个去噪器可以看起来近乎完美，而它的得分明显偏离，采样器跟着走的却是得分。

### 得分与归一化常数（Scores and Normalizers）

为什么学得分而不是密度？一个标量输出为 $E_{\boldsymbol\theta}$ 的网络，称为*能量*（energy），经由一个*基于能量的模型*定义一个密度，

$$
p_{\boldsymbol\theta}(\mathbf{x}) = \frac{\exp(-E_{\boldsymbol\theta}(\mathbf{x}))}{Z_{\boldsymbol\theta}},
\qquad
Z_{\boldsymbol\theta} = \int \exp(-E_{\boldsymbol\theta}(\mathbf{x}))\, d\mathbf{x}.
$$
:eqlabel:`eq_diffusion-ebm`

归一化常数之所以让学习有意义，是因为总质量固定，在训练点上抬高密度，就会在别处把它压低。不幸的是 $Z_{\boldsymbol\theta}$ 是对整个输入空间的积分，每一次更新都会变，而对数似然（log-likelihood）的梯度含有 $\nabla_{\boldsymbol\theta} \log Z_{\boldsymbol\theta} = -\mathbb{E}_{p_{\boldsymbol\theta}}[\nabla_{\boldsymbol\theta} E_{\boldsymbol\theta}]$，这个期望必须靠从模型里抽样来估计，实践中用一条马尔可夫链（Markov chain）。得分完全看不见 $Z_{\boldsymbol\theta}$，因为 $Z_{\boldsymbol\theta}$ 不依赖于 $\mathbf{x}$：$\nabla_{\mathbf{x}} \log p_{\boldsymbol\theta} = -\nabla_{\mathbf{x}} E_{\boldsymbol\theta}$。

一个场 $\mathbf{s}$ 与数据的比较用的是 *Fisher 散度*（Fisher divergence），即数据所在之处两个场的均方距离：

$$
D_{\mathrm{F}}(p, \mathbf{s}) = \tfrac12\, \mathbb{E}_{\mathbf{x} \sim p} \big\| \mathbf{s}(\mathbf{x}) - \nabla \log p(\mathbf{x}) \big\|^2.
$$
:eqlabel:`eq_diffusion-esm`

它含有未知的数据得分，*Hyvärinen 恒等式*（Hyvärinen's identity） :cite:`Hyvarinen.2005` 用分部积分（integration by parts）把它消掉：相差一个常数，$D_{\mathrm{F}}$ 等于 $\mathbb{E}_{p}[\tfrac12\|\mathbf{s}\|^2 + \nabla \cdot \mathbf{s}]$，这是在数据上的平均，没有归一化常数，也没有链（:numref:`sec_mdl-score-matching`）。它的第二项 $\nabla \cdot \mathbf{s}$，即 $\mathbf{s}$ 的雅可比矩阵（Jacobian）的迹，每个输入维度要一次反向传播（backward pass），对图像来说太多了。去噪把这个代价也去掉：按 Vincent 定理，:eqref:`eq_diffusion-dsm` 相差一个常数就是到 $p_\sigma$ 的 Fisher 散度。

## 单一噪声水平的限度（Limits of a Single Noise Level）

在一个噪声水平上训练的去噪器，给出的是一个被模糊的分布 $p_\sigma$ 的得分。要采样 $p$，我们要的是 $p$ 的得分，所以第一个问题是 $\sigma$ 该选哪一个。

### 选择噪声水平（Choosing the Noise Level）

小的噪声水平有两个问题。第一个是统计上的。对密度光滑的数据，例如贯穿全章的例子，目标 $-\boldsymbol\epsilon/\sigma$ 像 $1/\sigma$ 那样增长，而它平均所到的得分保持有界，所以 $\sigma$ 小时目标大部分是噪声，网络拟合得很差。即便精确的得分，也把目标围绕其条件均值的方差留在损失里，而在 $d$ 维里这个底（floor）随 $\sigma$ 缩小像 $d/\sigma^2$ 那样增长（:numref:`sec_mdl-denoising-score-matching`）。因此一条去噪损失平在远高于零的地方，并不是网络不好的迹象。

第二个问题对图像最要紧。人们相信图像靠近像素空间里的一个低维集合 :cite:`Bengio.Courville.Vincent.2013`。取极端情形：数据落在平面里的一条直线上。噪声把直线加厚成一条带，横跨这条带时 $p_\sigma$ 是方差为 $\sigma^2$ 的高斯，所以在离直线距离 $\tilde{x}_2$ 处，横跨带的得分是 $-\tilde{x}_2/\sigma^2$（练习 :exref:`ex_denoising-data-on-a-line`）。它的斜率 $-1/\sigma^2$ 在 $\sigma \to 0$ 时无界地增长。横跨带时，目标 $-\epsilon_2/\sigma$ 恰好等于这个得分，所以那里的麻烦不是噪声：网络必须表示一个跨过数据集就变成悬崖的场，而沿着数据集，目标大部分是噪声。

大的噪声水平有相反的问题。回归是良态的（well conditioned），可它的答案是 $p_\sigma$ 的得分，不是 $p$ 的。对 $d$ 维里的一个高斯分量 $\mathcal{N}(\boldsymbol\mu, s^2\mathbf{I})$，两个得分分别是 $-(\mathbf{x} - \boldsymbol\mu)/(s^2 + \sigma^2)$ 与 $-(\mathbf{x} - \boldsymbol\mu)/s^2$，把它们之差的平方范数在 $p$ 上平均，就得到偏差（bias）

$$
\begin{aligned}
\tfrac12\, \mathbb{E}_p \big\| \nabla \log p_\sigma - \nabla \log p \big\|^2
&= \frac{d\, \sigma^4}{2 s^2 (s^2 + \sigma^2)^2}.
\end{aligned}
$$

偏差起初像 $\sigma^4$ 那样增长。对 $s = 0.5$、$d = 2$，它在 $\sigma = 0.05$ 是 $0.0004$，在 $\sigma = 0.3$ 是 $0.28$，在 $\sigma = 1$ 是 $2.6$，而分得很开的混合几乎有同样的数值。除以干净得分的大小 $\tfrac12 \mathbb{E}_p\|\nabla \log p\|^2 = d/(2s^2)$，它变成 $(\sigma^2/(s^2 + \sigma^2))^2$，只依赖于 $\sigma/s$。在均方根（root-mean-square）的意义下，平滑后的得分在 $\sigma < s/3 \approx 0.17$ 时保持在干净得分的 $10\%$ 以内，所以我们应当预期偏差大约从那里开始要紧。

两个问题之间应当有一个最好的水平。我们在从 $0.05$ 到 $1$ 的七个水平上各训练一个网络，用两个随机种子（seed），并在 $20{,}000$ 个测试点上估计每一个相对干净得分的 Fisher 散度 :eqref:`eq_diffusion-esm`，旁边放上精确的平滑得分的偏差。

```{.python .input #denoising-the-loss-floor-and-the-noise-level}
%%tab pytorch
sigmas, seeds = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0], (1, 2)
scores = {(sg, seed): fit_score(data, sg, seed)
          for seed in seeds for sg in sigmas}
x_test = mix.sample(20000)
target = mix.score(x_test)                     # the clean score
def score_error(score, x, target):
    return 0.5 * ((score(x) - target) ** 2).sum(1).mean().item()
learned = {seed: [score_error(scores[sg, seed], x_test, target)
                  for sg in sigmas] for seed in seeds}
bias = [score_error(lambda x: mix.score(x, 1.0, sg), x_test, target)
        for sg in sigmas]
for seed in seeds:
    print(f'trained, seed {seed}:', [round(e, 3) for e in learned[seed]])
print('exact smoothed: ', [round(e, 4) for e in bias])
d2l.plot(sigmas, [*learned.values(), bias], 'sigma',
         'error against the clean score', xscale='log', yscale='log',
         legend=[f'network, seed {seed}' for seed in seeds]
         + ['exact score of p_sigma'])
```

```{.python .input #denoising-the-loss-floor-and-the-noise-level}
%%tab jax
sigmas, seeds = [0.05, 0.1, 0.15, 0.2, 0.3, 0.5, 1.0], (1, 2)
scores = {(sg, seed): fit_score(data, sg, seed)
          for seed in seeds for sg in sigmas}
x_test = mix.sample(jax.random.key(2), 20000)
target = mix.score(x_test)                     # the clean score
def score_error(score, x, target):
    return float(0.5 * ((score(x) - target) ** 2).sum(1).mean())
learned = {seed: [score_error(scores[sg, seed], x_test, target)
                  for sg in sigmas] for seed in seeds}
bias = [score_error(lambda x: mix.score(x, 1.0, sg), x_test, target)
        for sg in sigmas]
for seed in seeds:
    print(f'trained, seed {seed}:', [round(e, 3) for e in learned[seed]])
print('exact smoothed: ', [round(e, 4) for e in bias])
d2l.plot(sigmas, [*learned.values(), bias], 'sigma',
         'error against the clean score', xscale='log', yscale='log',
         legend=[f'network, seed {seed}' for seed in seeds]
         + ['exact score of p_sigma'])
```

学到的误差画出一个 U。向右，从 $\sigma = 0.5$ 起它跟偏差线相差大约 $0.1$ 以内：网络把模糊的目标拟合得很好，而那些目标是错的。向左，尽管偏差消失，它又升上去，因为目标大部分是噪声，第二个种子把那里的某些误差改变一半甚至更多。最好的水平位于 $\sigma = 0.1$ 与 $0.2$ 之间，是分量宽度的五分之一到五分之二，大约在偏差那条规则的 $s/3$ 处，误差大约 $0.15$ 到 $0.25$。这就是单一水平的规则：用数据的尺度去度量 $\sigma$，并在网络仍然拟合得了的前提下把它取得尽量小。

### 对模式权重视而不见（Blindness to Mode Weights）

Fisher 散度上 $0.2$ 的误差听起来很小，可是相对于什么而言小？把贯穿全章的例子和它的等权副本比较。一个用了这些错误权重的模型，每点丢掉 $0.07$ 奈特的似然，即它们的 KL 散度（Kullback--Leibler divergence）。然而它的得分与真实得分的差别，只经由 :eqref:`eq_diffusion-mixture-score` 里的责任，而责任只在谷里不同，那里 $p$ 几乎为零，所以作为 $p$ 下平均的 Fisher 散度几乎看不见这个差别。

我们在 $721 \times 721$ 的网格上用求积（quadrature）计算这两个散度，而不是用抽样，因为 Fisher 的被积函数住在谷里，蒙特卡洛（Monte Carlo）抽取很少落到那里；然后用被同一份噪声模糊的两个混合把比较再做一遍。

```{.python .input #denoising-blindness-to-mode-weights}
%%tab pytorch
mix_eq = d2l.GaussianMixture(mix.means.tolist(), [1 / 3] * 3, mix.std)
g = torch.linspace(-9, 9, 721)
grid = torch.stack(torch.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2)
area = (g[1] - g[0]) ** 2                      # of one grid cell
for sigma in (0.0, 0.5, 1.0):
    log_p = mix.log_prob(grid, 1.0, sigma)
    diff = mix.score(grid, 1.0, sigma) - mix_eq.score(grid, 1.0, sigma)
    fisher = area * (log_p.exp() * 0.5 * (diff ** 2).sum(1)).sum()
    kl = area * (log_p.exp()
                 * (log_p - mix_eq.log_prob(grid, 1.0, sigma))).sum()
    print(f'sigma = {sigma}: Fisher divergence {fisher:.1e}, KL {kl:.3f} nats')
```

```{.python .input #denoising-blindness-to-mode-weights}
%%tab jax
mix_eq = d2l.GaussianMixture(mix.means.tolist(), [1 / 3] * 3, mix.std)
g = jnp.linspace(-9, 9, 721)
grid = jnp.stack(jnp.meshgrid(g, g, indexing='ij'), -1).reshape(-1, 2)
area = (g[1] - g[0]) ** 2                      # of one grid cell
for sigma in (0.0, 0.5, 1.0):
    log_p = mix.log_prob(grid, 1.0, sigma)
    diff = mix.score(grid, 1.0, sigma) - mix_eq.score(grid, 1.0, sigma)
    fisher = area * (jnp.exp(log_p) * 0.5 * (diff ** 2).sum(1)).sum()
    kl = area * (jnp.exp(log_p)
                 * (log_p - mix_eq.log_prob(grid, 1.0, sigma))).sum()
    print(f'sigma = {sigma}: Fisher divergence {fisher:.1e}, KL {kl:.3f} nats')
```

在两个干净混合之间，Fisher 散度大约是 $10^{-5}$，比训练出的网络的误差低四个数量级——那些网络没有一个降到 $0.1$ 以下——而 KL 散度是 $0.07$ 奈特。因此，在干净数据附近训练的得分模型学不会权重：一个权重错误的场，和一个权重正确的场拟合得一样好（:numref:`sec_mdl-fisher-divergence`；:numref:`sec_mdl-scores` 的练习 :exref:`ex_mdl-divergences-distances-score-blindness`）。得分可以在数据附近极好，却对每个模式出现得有多频繁一无所知。

噪声让权重变得看得见。$\sigma$ 增长时，分量铺进谷里（:numref:`fig_diffusion-noise-ladder`），责任在 $p_\sigma$ 有质量的地方变得不同，Fisher 散度在 $\sigma = 0.5$ 升到大约 $10^{-3}$，在 $\sigma = 1$ 升到 $10^{-2}$，而 KL 散度几乎不变。即便在 $\sigma = 1$，这个 Fisher 散度仍比那次扫描里的任何一个误差小十倍以上，所以单靠噪声并不会让权重变得容易学。它首先改变的是：链可以跨过这些谷。

![贯穿全章的例子被标准差 $\sigma$ 逐渐增大的高斯噪声模糊；叉号标出分量的均值。$\sigma$ 增大时，模式之间的谷被填上，直到 $\sigma = 2$ 时只剩一个宽阔的鼓包。](../img/mdl-diffusion-noise-ladder.svg)
:label:`fig_diffusion-noise-ladder`

### 用得分来采样（Sampling with a Score）

有了得分就足以抽取样本，而最简单的做法已经超过一个世纪。Paul Langevin 在 1908 年为流体中的一个粒子写下了这类方程：粒子被一个力推动，又被周围的分子随机踢一下。写成离散形式，*Langevin 动力学*从任意一点出发并反复做

$$
\mathbf{x} \leftarrow \mathbf{x} + \frac{h}{2}\, \mathbf{s}(\mathbf{x}) + \sqrt{h}\, \boldsymbol\xi,
\qquad \boldsymbol\xi \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$
:eqlabel:`eq_diffusion-langevin`

步长 $h$ 很小。漂移（drift）让点沿对数密度向上移动，噪声则不让它塌缩到一个模式上。在连续时间的极限里，只要 $\mathbf{s} = \nabla \log p$，$p$ 就是平稳分布（stationary distribution）（:numref:`sec_mdl-langevin-sampling`），一条跑得够久的链会忘掉自己的起点。离散更新略有偏差：对方差为 $v$ 的高斯，它的平稳方差是 $v/(1 - h/(4v))$，对我们的分量在 $h = 0.05$ 时大约多出百分之五。更新里没有任何一处提到密度，所以任何向量场都能驱动它，包括一个并不是任何函数之梯度的、训练出来的场。

```{.python .input #denoising-sampling-with-a-score}
%%tab pytorch
@torch.no_grad()  #@save
def langevin(score_fn, x, step, num_steps):
    """Langevin steps x <- x + step / 2 * score + sqrt(step) * noise."""
    for _ in range(num_steps):
        x = x + step / 2 * score_fn(x) + step ** 0.5 * torch.randn_like(x)
    return x
```

```{.python .input #denoising-sampling-with-a-score}
%%tab jax
def langevin(score_fn, x, step, num_steps, key):  #@save
    """Langevin steps x <- x + step / 2 * score + sqrt(step) * noise."""
    def move(x, key):
        noise = jax.random.normal(key, x.shape)
        return x + step / 2 * score_fn(x) + step ** 0.5 * noise, None
    return jax.lax.scan(move, x, jax.random.split(key, num_steps))[0]
```

我们从 $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$ 出发跑 $2{,}000$ 条链，使每个模式大约分到三分之一，并以 $h = 0.05$ 跑 $2{,}000$ 步，用五个场： $p$ 的精确得分；$\sigma = 1$ 与 $\sigma = 0.3$ 处 $p_\sigma$ 的精确得分，印作 `p_1` 与 `p_0.3`；以及扫描中在 $\sigma = 0.3$ 训练的两个网络，把它们当作 $p$ 的得分来用。$0.3$ 处的精确场正是这些网络被训练去模仿的那个，所以它告诉我们，它们的行为里哪些属于噪声水平，哪些属于它们自己。

用 $p$ 的精确得分，这些链是否应当以权重 $0.5$、$0.3$ 和 $0.2$ 结束？应当，如果 $2{,}000$ 步长到足以让一条链忘掉起点。$\sigma = 1$ 的链应当采样 $p_\sigma$，其分量每个坐标的方差是 $s^2 + \sigma^2 = 1.25$，是 $p$ 的五倍。把完美采样器的计算里的 $2s^2$ 换成 $2 \cdot 1.25$，预言游离点约为 $e^{-2.25/2.5} \approx 41\%$，散布接近 $1$，大约只是数据的两倍。

```{.python .input #denoising-sampling-with-a-score-1}
%%tab pytorch
torch.manual_seed(2)
x_init = 3 * torch.randn(2000, 2)
fields = {'p': mix.score,                     # exact scores of p, p_1, p_0.3
          'p_1': lambda x: mix.score(x, 1, 1),
          'p_0.3': lambda x: mix.score(x, 1, 0.3),
          'net 0.3, seed 1': scores[0.3, 1],   # trained at sigma = 0.3
          'net 0.3, seed 2': scores[0.3, 2]}
samples = [d2l.langevin(f, x_init, 0.05, 2000) for f in fields.values()]
print(f'{"start":>15}:', mix.summary(x_init))
print(f'{"data":>15}:', mix.summary(data))
for name, x in zip(fields, samples):
    print(f'{name:>15}:', mix.summary(x))
d2l.scatter_panels(samples, list(fields), data=data, size=2.3);
```

```{.python .input #denoising-sampling-with-a-score-1}
%%tab jax
fields = {'p': mix.score,                     # exact scores of p, p_1, p_0.3
          'p_1': lambda x: mix.score(x, 1, 1),
          'p_0.3': lambda x: mix.score(x, 1, 0.3),
          'net 0.3, seed 1': scores[0.3, 1],   # trained at sigma = 0.3
          'net 0.3, seed 2': scores[0.3, 2]}
key, *keys = jax.random.split(jax.random.key(2), len(fields) + 1)
x_init = 3 * jax.random.normal(key, (2000, 2))
samples = [d2l.langevin(f, x_init, 0.05, 2000, k)
           for f, k in zip(fields.values(), keys)]
print(f'{"start":>15}:', mix.summary(x_init))
print(f'{"data":>15}:', mix.summary(data))
for name, x in zip(fields, samples):
    print(f'{name:>15}:', mix.summary(x))
d2l.scatter_panels(samples, list(fields), data=data, size=2.3);
```

$p$ 的精确得分把每一条链驱进一个模式，局部散布是对的，但模式权重停在它们的初始值（各约 $1/3$）。因为模式之间的谷在 $-\log p$ 里高出模式 $10$ 到 $12$ 奈特，期望的 Kramers 逃逸时间在 $h = 0.05$ 时是 $10^6$ 步这个量级（练习 :exref:`ex_denoising-escaping-mode`）；$2{,}000$ 步跨不过模式。反过来，在 $\sigma = 1$ 噪声填上了谷，链得以混合并恢复真实权重 $(0.5, 0.3, 0.2)$，但它们采样的是宽分布 $p_1$（分量方差 $s^2 + \sigma^2 = 1.25$，给出约 $41\%$ 的游离点和接近 $1$ 的散布）。

在 $\sigma = 0.3$ 训练的网络逼近 $p_{0.3}$ 的得分（分量方差 $0.34$，游离点约 $4\%$，散布 $\approx 0.6$）。尽管 $p_{0.3}$ 的精确得分在 $2{,}000$ 步里几乎跨不过它那 $7$ 到 $9$ 奈特的势垒（最重的模式至多移动 $0.03$），学到的网络却在模式之间搬动更多的质量，因为它们在数据稀疏的谷里的逼近误差造出了人为的漂移通道。

因此，单一噪声水平面对一个根本的权衡（trade-off）：小的 $\sigma$ 保住尖锐的模式，却把链困住，并让 Fisher 散度对模式权重视而不见；大的 $\sigma$ 在模式之间迅速混合，采样到的却是被严重平滑的密度。:numref:`sec_diffusion-gaussian-paths` 用从粗到细、跨过所有噪声水平的退火来解开这一点。

## 图像上去噪（Denoising Images）

这些结论出了平面还成立吗？去噪损失里没有任何一处依赖于数据的维数，所以它原样适用于图像。我们失去的是那把尺子：图像的后验均值算不出来，所以我们把网络和我们算得出的最好去噪器——一个线性的——来比较。我们用 Fashion-MNIST（:numref:`sec_fashion_mnist`），像素值缩放到 $[-1, 1]$，由两个小的辅助函数载入并显示，噪声的标准差为 $\sigma = 0.5$。网络是四层 $3 \times 3$ 卷积（convolution），$32$ 个通道（channel），SiLU 激活，用与得分网络相同的循环训练 $600$ 步，小批量是 $128$ 张图像，每一批都是新的噪声。我们从两个种子各训练一次，于是它达到的任何结果旁边都有第二次运行。它预测噪声 $\boldsymbol\epsilon$，所以按 :eqref:`eq_diffusion-three-predictions`，它的输出除以 $-\sigma$ 就是这些含噪图像在 $784$ 维上的一个得分，而我们从未写下任何密度；$\tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}$ 就是去噪后的图像。

```{.python .input #denoising-denoising-images}
%%tab pytorch
def load_fashion_mnist_pm1(binary=False):  #@save
    """Fashion-MNIST (X, y, X_test, y_test), images in [-1, 1] or binary."""
    data, device = d2l.FashionMNIST(), d2l.try_gpu()  # on the GPU if any
    def prep(X):  # (n, 1, 28, 28) floats or (n, 28, 28) binary pixels
        return (X > 127).long() if binary else X[:, None].float() / 127.5 - 1
    return (prep(data.train.data).to(device), data.train.targets.to(device),
            prep(data.val.data).to(device), data.val.targets.to(device))

def show_gray(imgs, num_rows, num_cols, titles=None, scale=1.0):  #@save
    """Show images (n, 1, h, w) in [-1, 1], or binary (n, h, w), in gray."""
    imgs = imgs.detach().cpu()
    imgs = ((imgs[:, 0] + 1) / 2).clamp(0, 1) if imgs.is_floating_point() \
        else imgs.float()
    return d2l.show_images(imgs[..., None].expand(-1, -1, -1, 3), num_rows,
                           num_cols, titles, scale)
```

```{.python .input #denoising-denoising-images}
%%tab jax
def load_fashion_mnist_pm1(binary=False):  #@save
    """Fashion-MNIST (X, y, X_test, y_test), images in [-1, 1] or binary."""
    data = d2l.FashionMNIST()
    def prep(X):  # (n, 28, 28, 1) floats or (n, 28, 28) binary pixels
        return (jnp.asarray(X > 127, jnp.int32) if binary
                else jnp.asarray(X[..., None], jnp.float32) / 127.5 - 1)
    return (prep(data.train[0]), jnp.asarray(data.train[1], jnp.int32),
            prep(data.val[0]), jnp.asarray(data.val[1], jnp.int32))

def show_gray(imgs, num_rows, num_cols, titles=None, scale=1.0):  #@save
    """Show images (n, h, w, 1) in [-1, 1], or binary (n, h, w), in gray."""
    imgs = jnp.asarray(imgs)
    imgs = jnp.clip((imgs[..., 0] + 1) / 2, 0, 1) \
        if jnp.issubdtype(imgs.dtype, jnp.floating) else imgs.astype(float)
    return d2l.show_images(jnp.repeat(imgs[..., None], 3, -1), num_rows,
                           num_cols, titles, scale)
```

有了这两个辅助函数，我们载入 $[-1, 1]$ 上的 Fashion-MNIST 图像，在 $\sigma = 0.5$ 定义噪声预测目标 `noise_loss`，并用 `d2l.train_regression` 把这个四层卷积去噪器的两个种子各训练 $600$ 步：

```{.python .input #denoising-denoising-images-1}
%%tab pytorch
X, _, X_test, _ = d2l.load_fashion_mnist_pm1()
sigma = 0.5
def noise_loss(net, x, sigma):
    """Squared error of the predicted noise; the score is -net / sigma."""
    eps = torch.randn_like(x)
    return ((net(x + sigma * eps) - eps) ** 2).mean()

batch_fn = lambda: X[torch.randint(0, len(X), (128,), device=X.device)]
nets = {}
for seed in (0, 1):
    torch.manual_seed(seed)
    net = nn.Sequential(nn.Conv2d(1, 32, 3, padding=1), nn.SiLU(),
                        nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                        nn.Conv2d(32, 32, 3, padding=1), nn.SiLU(),
                        nn.Conv2d(32, 1, 3, padding=1)).to(X.device)
    nets[seed], _, losses = d2l.train_regression(
        net, lambda net, x: noise_loss(net, x, sigma), batch_fn, 600)
    print(f'seed {seed}: last training loss {losses[-50:].mean():.3f}')
```

```{.python .input #denoising-denoising-images-1}
%%tab jax
X, _, X_test, _ = d2l.load_fashion_mnist_pm1()
sigma = 0.5
def noise_loss(net, x, key, sigma):
    """Squared error of the predicted noise; the score is -net / sigma."""
    eps = jax.random.normal(key, x.shape)
    return ((net(x + sigma * eps) - eps) ** 2).mean()

batch_fn = lambda key: X[jax.random.randint(key, (128,), 0, len(X))]
nets = {}
for seed in (0, 1):
    rngs = nnx.Rngs(seed)
    net = nnx.Sequential(nnx.Conv(1, 32, (3, 3), rngs=rngs), nnx.silu,
                         nnx.Conv(32, 32, (3, 3), rngs=rngs), nnx.silu,
                         nnx.Conv(32, 32, (3, 3), rngs=rngs), nnx.silu,
                         nnx.Conv(32, 1, (3, 3), rngs=rngs))
    nets[seed], _, losses = d2l.train_regression(
        net, lambda net, x, key: noise_loss(net, x, key, sigma), batch_fn,
        600, jax.random.key(seed))
    print(f'seed {seed}: last training loss {losses[-50:].mean():.3f}')
```

损失，也就是预测噪声的逐像素平方误差，两个种子都平在 $0.12$ 附近，远高于零。乘上 $\sigma^2 = 0.25$，它就是去噪后图像的平方误差，大约每像素 $0.03$；下面的测试在网络没有见过的图像上确认这一点。

现在是参照：最好的*线性*去噪器。若图像是均值为 $\boldsymbol\mu$、协方差（covariance）为 $\boldsymbol\Sigma$ 的高斯，Tweedie 公式就会给出上面高斯情形的那种收缩，沿 $\boldsymbol\Sigma$ 的每一个特征向量（eigenvector）用它自己的因子 $\lambda/(\lambda + \sigma^2)$：

$$
D_{\mathrm{lin}}(\tilde{\mathbf{x}}) = \boldsymbol\mu + \boldsymbol\Sigma (\boldsymbol\Sigma + \sigma^2 \mathbf{I})^{-1} (\tilde{\mathbf{x}} - \boldsymbol\mu).
$$
:eqlabel:`eq_diffusion-wiener`

这个 *Wiener 滤波器*（Wiener filter）保留图像的变化大于噪声的那些方向，并压掉其余方向；对任何具有这个均值和协方差的分布，它都是最好的仿射去噪器（练习 :exref:`ex_denoising-linear-denoiser`）。我们从 $60{,}000$ 张训练图像估计 $\boldsymbol\mu$ 与 $\boldsymbol\Sigma$，并在 $1{,}000$ 张测试图像上比较含噪输入、Wiener 滤波器和两个网络的逐像素平方误差；每个平均数旁边，单元格印出它在这些图像上的标准误（standard error）。图中各行依次是干净图像、它们的含噪版本、滤波器的输出，以及第一个网络的输出。

```{.python .input #denoising-denoising-images-2}
%%tab pytorch
Xf = X.reshape(len(X), -1)
mu = Xf.mean(0)
Sigma = (Xf - mu).T @ (Xf - mu) / len(Xf)      # (784, 784) pixel covariance
A = torch.linalg.solve(Sigma + sigma ** 2 * torch.eye(784, device=X.device),
                       Sigma)                  # (Sigma + sigma^2 I)^-1 Sigma
torch.manual_seed(1)
with torch.no_grad():
    x = X_test[:1000]
    xt = x + sigma * torch.randn_like(x)
    x_lin = (mu + (xt.reshape(1000, -1) - mu) @ A).reshape(x.shape)
    x_net = {seed: xt - sigma * net(xt)        # Tweedie: xt + sigma^2 * score
             for seed, net in nets.items()}
outputs = {'noisy': xt, 'Wiener': x_lin,
           **{f'network, seed {seed}': xh for seed, xh in x_net.items()}}
for name, xh in outputs.items():               # error of each of 1,000 images
    err = ((xh - x) ** 2).flatten(1).mean(1)
    print(f'{name:>16}: per-pixel squared error {err.mean():.4f} '
          f'(standard error {err.std() / math.sqrt(len(err)):.4f})')
d2l.show_gray(torch.cat([x[:8], xt[:8], x_lin[:8], x_net[0][:8]]), 4, 8);
```

```{.python .input #denoising-denoising-images-2}
%%tab jax
Xf = X.reshape(len(X), -1)
mu = Xf.mean(0)
Sigma = (Xf - mu).T @ (Xf - mu) / len(Xf)      # (784, 784) pixel covariance
A = jnp.linalg.solve(Sigma + sigma ** 2 * jnp.eye(784),
                     Sigma)                    # (Sigma + sigma^2 I)^-1 Sigma
x = X_test[:1000]
xt = x + sigma * jax.random.normal(jax.random.key(1), x.shape)
x_lin = (mu + (xt.reshape(1000, -1) - mu) @ A).reshape(x.shape)
x_net = {seed: xt - sigma * net(xt)            # Tweedie: xt + sigma^2 * score
         for seed, net in nets.items()}
outputs = {'noisy': xt, 'Wiener': x_lin,
           **{f'network, seed {seed}': xh for seed, xh in x_net.items()}}
for name, xh in outputs.items():               # error of each of 1,000 images
    err = ((xh - x) ** 2).reshape(len(x), -1).mean(1)
    print(f'{name:>16}: per-pixel squared error {err.mean():.4f} '
          f'(standard error {err.std() / math.sqrt(len(err)):.4f})')
d2l.show_gray(jnp.concatenate([x[:8], xt[:8], x_lin[:8], x_net[0][:8]]), 4, 8);
```

含噪输入的逐像素平方误差是 $\sigma^2 = 0.25$，最优的线性（Wiener）滤波器达到 $\approx 0.045$，两个四层卷积网络都达到 $\approx 0.031$（误差低 $30\%$，相差超过 $20$ 个标准误）。Wiener 滤波器把每一张图像收向单独一个全局线性子空间（linear subspace），留下模糊的边缘和背景里的颗粒，而卷积网络把含噪点投向服装图像的非线性流形（manifold）（对照练习 :exref:`ex_denoising-data-on-a-line`）。然而，因为后验均值是对所有与 $\tilde{\mathbf{x}}$ 相容的干净图像取平均，被噪声毁掉的精细高频纹理仍然被一个光滑平均替换掉。要把一个去噪器变成保持锐度的生成器，就得跨噪声水平做积分（:numref:`sec_diffusion-gaussian-paths` 与 :numref:`sec_diffusion-integration`）。

## 小结

对 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ 极小化平方去噪误差 $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$，恢复的是后验均值 $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$。按 Vincent 定理和 Tweedie 公式，$\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$，所以预测干净点 $\hat{\mathbf{x}}_0$、噪声 $\hat{\boldsymbol\epsilon}$ 和得分 $\hat{\mathbf{s}} = -\hat{\boldsymbol\epsilon}/\sigma$，是同一个条件期望的仿射重参数化（affine reparameterization）。学得分，既避开了基于能量的模型那个难以计算的归一化常数 $Z_{\boldsymbol\theta}$，也避开了显式得分匹配里雅可比的迹 $\nabla \cdot \mathbf{s}$。然而单一噪声水平 $\sigma$ 面对一个尖锐的权衡：小的 $\sigma$ 带来高方差的目标、低维数据流形附近陡峭的梯度、Fisher 散度对模式权重的盲视，以及不混合的 Langevin 链；大的 $\sigma$ 混合得快、能恢复模式权重，采样到的却只是被严重平滑的密度 $p_\sigma$。

## 练习

1. **不用归一化的学习。** 考虑一维模型 $\tilde{p}(x) = \exp(-E(x))$，其中 $E(x) = (x - \mu)^2 / (2 \tau^2)$，去拟合至少取两个不同值的数据 $x_1, \ldots, x_n$。
    1. 在不归一化的情况下，对 $\mu$ 和 $\tau$ 极大化 $\sum_i \log \tilde{p}(x_i)$。当目标趋近它的上确界时，$\tilde{p}$ 在远离数据的地方看起来是什么样？
    1. 对归一化后的模型 $\tilde{p} / Z$ 再做一遍。目标里的哪一项阻止了第一问的失败，极大化子又是什么？
    1. 网络的能量通常结束于一个带输出偏置（bias）$c$ 的线性层。证明归一化密度 :eqref:`eq_diffusion-ebm` 不依赖于 $c$。只对 $-\sum_i E_{\boldsymbol{\theta}}(\mathbf{x}_i)$ 做梯度上升，会对 $c$ 做什么？
   :exlabel:`ex_denoising-learning-without-normalization`
1. [code] **估计归一化常数。** 直接计算一个能量的归一化常数 $Z = \int e^{-E(\mathbf{x})}\, d\mathbf{x}$ 的办法是重要性采样（importance sampling）（:numref:`sec_mdl-bayes-importance`）：从提议分布（proposal）$q$ 抽取 $\mathbf{x}_1, \ldots, \mathbf{x}_n$，并平均权重 $w_i = e^{-E(\mathbf{x}_i)} / q(\mathbf{x}_i)$，其均值就是 $Z$。取 $E(\mathbf{x}) = \|\mathbf{x} - \mathbf{m}\|^2 / 2$，于是目标在归一化之前是 $\mathcal{N}(\mathbf{m}, \mathbf{I})$，提议为 $q = \mathcal{N}(\mathbf{0}, \mathbf{I})$。
    1. 推导 $w / Z = \exp(\mathbf{m}^\top \mathbf{x} - \|\mathbf{m}\|^2 / 2)$，并用高斯的矩母函数（moment generating function）证明 $\mathbb{E}_q[w / Z] = 1$ 与 $\mathbb{E}_q[(w / Z)^2] = \exp(\|\mathbf{m}\|^2)$。由此得出：$n$ 个样本的估计的相对标准误是 $\sqrt{(e^{\|\mathbf{m}\|^2} - 1) / n}$。当 $\|\mathbf{m}\|^2 = 20$ 时，多少个样本给出 $0.1$ 的相对误差？
    1. 设 $\mathbf{m}$ 是 $d$ 维的全一向量，于是提议在每个坐标上只偏了一个标准差。取 $n = 10^5$，对 $d \in \{2, 4, 8, 16, 32\}$ 估计 $Z$，报告估计与真实 $Z = (2\pi)^{d/2}$ 之比，以及*有效样本量*（effective sample size）$(\sum_i w_i)^2 / \sum_i w_i^2$，并把两者与第一问的预言比较（有效样本量应当接近 $n\, e^{-\|\mathbf{m}\|^2}$）。$d$ 变大之后它为什么会超过自己的预言，这对把它当作诊断意味着什么？
    1. 一张图像有几十万个坐标。你的结果对估计一个图像上的基于能量的模型的归一化常数说明了什么，对用最大似然（maximum likelihood）训练这样一个模型又说明了什么？
   :exlabel:`ex_denoising-log-normal-weight`
1. **直线上的数据。** 设数据落在 $\mathbb{R}^2$ 的第一条坐标轴上，$\mathbf{x}_0 = (u, 0)$，$u \sim q$，$q$ 是 $\mathbb{R}$ 上光滑的正密度，于是 $p$ 在 $\mathbb{R}^2$ 上没有密度。
    1. 证明 $p_\sigma(\tilde{\mathbf{x}}) = q_\sigma(\tilde{x}_1)\, \mathcal{N}(\tilde{x}_2;\, 0, \sigma^2)$，其中 $q_\sigma$ 是 $q$ 被 $\mathcal{N}(0, \sigma^2)$ 模糊的结果，并写出资得 $\nabla \log p_\sigma$。
    1. 证明得分的第二个分量在 $p_\sigma$ 下的均方是 $1 / \sigma^2$，并且对 $\tilde{x}_2$ 的斜率是 $-1 / \sigma^2$。$\sigma \to 0$ 时两者会怎样？这对一个必须在小噪声水平上表示得分的网络意味着什么？
    1. 用 Tweedie 公式 :eqref:`eq_diffusion-tweedie`。最优去噪器对 $\tilde{\mathbf{x}}$ 的每个坐标做什么，它施行的是哪一种几何操作？
    1. 改为让数据落在 $\mathbb{R}^d$ 的一个 $k$ 维线性子空间上。计算得分里与该子空间正交的那个分量的均方。
   :exlabel:`ex_denoising-data-on-a-line`
1. **两点数据与损失底。** 设一维上 $p = \tfrac12 \delta_{-1} + \tfrac12 \delta_{+1}$，在水平 $\sigma$ 上加噪。
    1. 用贝叶斯法则计算后验均值 $\mathbb{E}[x_0 \mid \tilde{x}]$，并证明它等于 $\tilde{x} + \sigma^2 \frac{d}{d\tilde{x}} \log p_\sigma(\tilde{x})$，正如 Tweedie 公式 :eqref:`eq_diffusion-tweedie` 所要求的。
    1. 最优去噪器对 $\tilde{x} = 0$ 返回什么？为什么在平方误差下这是最好的答案，尽管它并不是一个可能的干净值？
    1. 把 :eqref:`eq_diffusion-dsm` 的最小值写成 $\frac{1}{2 \sigma^4}\, \mathbb{E}\big[\operatorname{tr} \textrm{Cov}(\mathbf{x}_0 \mid \tilde{\mathbf{x}})\big]$，并证明：只要数据分布不是集中在单点上，它就是正的。
    1. 对这两点数据，把最小值写成对 $\tilde{x}$ 的一维积分，并对 $\sigma \in \{0.25, 0.5, 1, 2\}$ 用求积求它的值。每个值乘上 $2\sigma^2$，换成噪声预测损失的单位。解释这个重缩放后的底为什么在 $\sigma \to 0$ 时消失，又为什么在 $\sigma \to \infty$ 时也消失。
   :exlabel:`ex_denoising-regression-identity`
1. [code] **最好的线性去噪器。**
    1. 证明 Wiener 滤波器 :eqref:`eq_diffusion-wiener` 在所有仿射映射 $D$ 中极小化 $\mathbb{E}\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2$，对每一个均值为 $\boldsymbol{\mu}$、协方差为 $\boldsymbol{\Sigma}$ 的数据分布都如此；并证明它的逐像素平方误差是 $\frac{1}{d} \sum_i \sigma^2 \lambda_i / (\lambda_i + \sigma^2)$，其中 $\lambda_1, \ldots, \lambda_d$ 是 $\boldsymbol{\Sigma}$ 的特征值（eigenvalue）。
    1. 在 $\sigma = 0.5$ 由 `Sigma` 算出这个预言，并与印出的 `x_lin` 的误差比较。
    1. 对 $\sigma \in \{0.25, 0.5, 1\}$ 数一数 `Sigma` 里高于 $\sigma^2$ 的特征值有多少，并把对应的若干特征向量画成图像。滤波器在每个噪声水平上保留的是什么？
   :exlabel:`ex_denoising-linear-denoiser`
1. [code] **逃出一个模式。** ● 用 $\mathcal{N}(-2.5, 0.25)$ 与 $\mathcal{N}(2.5, 0.25)$ 的等权混合，在一维上给贯穿全章的例子下方两个模式之间的谷建模，势为 $U = -\log p$，阱在 $a = \pm 2.5$，势垒在 $b = 0$。当势垒高度 $\Delta U = U(b) - U(a)$ 比一大得多时，Kramers 公式 :cite:`Kramers.1940` 给出扩散 $dX = -\tfrac12 U'(X)\, dt + dW$——即 :eqref:`eq_diffusion-langevin` 的连续时间极限——从一个阱到另一个阱的期望时间：

$$
   \tau \approx \frac{4 \pi}{\sqrt{U''(a)\, |U''(b)|}}\, e^{\Delta U}.
   $$

1. 计算 $\Delta U$、$U''(a)$ 与 $U''(b)$，并把 $\tau$ 换成 $h = 0.05$ 时的 Langevin 步数。
    1. 贯穿全章的例子的模式 3 离模式 1（以及模式 2）大约 $4.7$，比下方两个模式之间的 $5$ 更近。沿两个均值之间的线段计算贯穿全章的例子的 $U = -\log p$，读出势垒高度，并用同样的方法估计跨越时间。$2{,}000$ 条链里，有多少条应当在 $2{,}000$ 步内从模式 1 跨到模式 3？
    1. 对 $\sigma = 0.3$ 和 $\sigma = 1$ 的 $p_\sigma$ 重复第一问；$\Delta U$ 很小时把结果当作一个数量级，并用它解释 $\sigma = 1$ 那些链的权重。在 $\sigma = 0.3$，$2{,}000$ 条链里有多少条应当在 $2{,}000$ 步内跨越，印出的 `p_0.3` 那一行是否相符？在 $\sigma = 0.3$ 训练的网络至少多搬了一倍的质量。这对模式之间学到的场说明了什么？
   :exlabel:`ex_denoising-escaping-mode`

[讨论](https://d2l.discourse.group/t/36818)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17.1]{.kicker}

去噪与得分函数（Denoising and the Score Function）<br>**后验均值 · 去噪得分匹配 · Tweedie 公式 · Fisher 散度的盲视 · Langevin 动力学**
:::
:::

::: {.slide title="为什么去噪是通向生成建模的入口（Why Denoising Is the Gateway to Generative Modeling）"}
[动机]{.kicker}

用最小二乘去掉高斯噪声 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$，是在教网络数据的局部几何：

::: {.cols .vc}
::: {.col}
- **非线性流形投影：** 在噪声水平 $\sigma = 0.5$（逐像素平方误差 $\textrm{MSE} = 0.25$）上，一个 4 层卷积网络把 Fashion-MNIST 的测试误差降到 **$0.031$**——比最优的 $784 \times 784$ 线性 Wiener 滤波器（$0.045$）低 $30\%$。
- **去噪 $\iff$ 得分估计：** 按 Tweedie 公式，最优最小二乘去噪器 $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ 等于 $\tilde{\mathbf{x}} + \sigma^2\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$：它对 $\tilde{\mathbf{x}}$ 的修正是得分的 $\sigma^2$ 倍。
- **单一水平的问题：** 若去噪器隐含地学到了得分向量场 $\nabla \log p_\sigma$，我们能不能从噪声出发、沿着这个场往上走，来生成新的图像？
:::

::: {.col .fig}
@!denoising-denoising-images-2
:::
:::
:::

::: {.slide title="得分向量场指向对数密度的上坡（The Score Vector Field Points Uphill in Log-Density）"}
[运行基准：二维高斯混合]{.kicker}

为了拿学到的去噪器和采样器去对照精确的真相，我们用 $\mathbb{R}^2$ 里的一个三模式高斯混合，均值 $(-2.5, -1.5)$、$(2.5, -1.5)$、$(0, 2.5)$，权重 $\pi_k = (0.5, 0.3, 0.2)$，宽度 $s = 0.5$：

::: {.cols .vc}
::: {.col}
- **精确得分场：** 得分 $\nabla_{\mathbf{x}} \log p(\mathbf{x})$ 按后验责任 $r_k(\mathbf{x}) = \pi_k \mathcal{N}(\mathbf{x}; \boldsymbol\mu_k, s^2\mathbf{I}) / p(\mathbf{x})$，给每个模式拉回其均值的力加权：
  $$\nabla_{\mathbf{x}} \log p(\mathbf{x}) = \sum_{k=1}^3 r_k(\mathbf{x})\,\frac{\boldsymbol\mu_k - \mathbf{x}}{s^2}$$
- **高斯卷积的闭式：** 加上各向同性噪声 $\sigma\boldsymbol\epsilon$，只是把每个分量的方差从 $s^2$ 胀到 $s^2 + \sigma^2$。
- **模式权重所在之处：** 靠近模式 $k$ 时，不论 $\pi_k$ 如何都有 $r_k(\mathbf{x}) \approx 1$；混合权重*只*在模式之间的低密度谷里改变得分。
:::

::: {.col .fig}
![](../img/mdl-diffusion-score-field.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="三模式混合上的定量尺度（Quantitative Yardsticks on the Three-Mode Mixture）" layout="tight"}
[评估二维采样器]{.kicker}

::: {.cols .vc}
::: {.col}
- **模式权重（`weights`）：** 按最近均值把点分到每个模式的比例；一个校准过的采样器在二项误差（binomial error）之内恢复 $[0.500, 0.300, 0.200]$（$\pm 0.011$）。
- **游离点比例（`stray`）：** 离每一个模式中心都远于 $3s = 1.5$ 的点；对二维高斯，径向距离的平方服从指数分布，尾部为 $e^{-4.5} \approx 1.1\%$。
- **模式内散布（`spread`）：** 非游离点到其最近均值的均方距离（$\approx 2s^2 = 0.50$，上限 $2.25$）。
- **负对数似然（`NLL`）：** 真实混合的熵约为每点 $2.47$ 奈特（要去匹配的目标，因为塌到模式中心会人为地压低负对数似然）。
:::

::: {.col}
本章每一个二维实验，都在 $2{,}000$ 次抽取上，用四个真相基准来评估生成的点集：

@!denoising-the-running-example-4
:::
:::
:::

::: {.slide title="最小二乘去噪学到的是后验均值（Least-Squares Denoising Learns the Posterior Mean）"}
[最优去噪]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\big[\|D(\tilde{\mathbf{x}}) - \mathbf{x}_0\|^2 \,\big|\, \tilde{\mathbf{x}}\big] = \big\|D(\tilde{\mathbf{x}}) - \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]\big\|^2 + \operatorname{tr}\mathrm{Cov}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$$

- **正交分解（orthogonal decomposition）：** 对 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ 取条件后，交叉项由累次期望（iterated expectation）消失。
- **贝叶斯最优去噪器：** 在每个 $\tilde{\mathbf{x}}$ 上，平方误差被**后验均值** $D^\star(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ 唯一地极小化。
:::

::: {.col .fig}
@fig:ch17-diff-mse-posterior
:::
:::
:::

::: {.slide title="去噪得分匹配：Vincent 恒等式（Denoising Score Matching: Vincent's Identity）"}
[从条件得分到边际得分]{.kicker}

::: {.cols .vc}
::: {.col}
$$J_{\mathrm{DSM}}(\boldsymbol\theta) = \frac{1}{2}\mathbb{E}_{\mathbf{x}_0, \boldsymbol\epsilon}\!\left[\Big\|\mathbf{s}_{\boldsymbol\theta}(\mathbf{x}_0 + \sigma\boldsymbol\epsilon) + \frac{\boldsymbol\epsilon}{\sigma}\Big\|^2\right]$$

- **已知的条件得分：** 对 $p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0) = \mathcal{N}(\mathbf{x}_0, \sigma^2\mathbf{I})$，条件得分是 $\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0) = (\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2 = -\boldsymbol\epsilon/\sigma$。
- **Vincent 定理（2011）：** 对 $p_\sigma(\tilde{\mathbf{x}}) = \int p(\mathbf{x}_0)p_\sigma(\tilde{\mathbf{x}} \mid \mathbf{x}_0)\,d\mathbf{x}_0$ 求导，得到 $\nabla_{\tilde{\mathbf{x}}}\log p_\sigma(\tilde{\mathbf{x}}) = \mathbb{E}[-\boldsymbol\epsilon/\sigma \mid \tilde{\mathbf{x}}]$，所以回归到 $-\boldsymbol\epsilon/\sigma$ 恰好拟合 $\nabla\log p_\sigma$。
:::

::: {.col .fig}
@fig:ch17-diff-vincents-dsm
:::
:::
:::

::: {.slide title="Tweedie 公式与预测词典（Tweedie's Formula and the Prediction Dictionary）"}
[去噪器、得分与噪声的等价]{.kicker}

因为条件得分 $(\mathbf{x}_0 - \tilde{\mathbf{x}})/\sigma^2$ 在 $\tilde{\mathbf{x}}$ 固定时是 $\mathbf{x}_0$ 的仿射函数，取条件期望就得到 **Tweedie 公式**：

::: {.cols .vc}
::: {.col}
$$\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}})$$

- **几何解释：** 最优去噪器沿被模糊的密度 $p_\sigma$ 的得分，以步长 $\sigma^2$ 向上走确定性的一步。
- **三种等价的参数化：** 任何一个训练好的预测器立刻决定另外两个：
  $$\hat{\mathbf{x}}_0(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} + \sigma^2 \hat{\mathbf{s}}(\tilde{\mathbf{x}}) = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}(\tilde{\mathbf{x}})$$
:::

::: {.col .fig}
![](../img/mdl-dyn-tweedie.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="算例：高斯上的解析收缩（Worked Example: Analytical Shrinkage on Gaussians）"}
[闭式中的 Tweedie 公式]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} - \frac{\sigma^2}{v + \sigma^2}(\tilde{\mathbf{x}} - \boldsymbol\mu) = \boldsymbol\mu + \frac{v}{v + \sigma^2}(\tilde{\mathbf{x}} - \boldsymbol\mu)$$

- **James–Stein / Wiener 收缩：** 对 $\mathbf{x}_0 \sim \mathcal{N}(\boldsymbol\mu, v\mathbf{I})$，Tweedie 步按信号对总方差之比 $v/(v + \sigma^2)$，把含噪偏移收向模式中心 $\boldsymbol\mu$。
- **定量检验（$v = s^2 = 0.25, \sigma = 0.3$）：** 收缩因子是 $0.25/0.34 = \mathbf{0.735}$，把二维点的平方误差从 $2\sigma^2 = 0.180$ 降到 $0.132$，即降低 $27\%$。
:::

::: {.col .fig}
@fig:ch17-diff-gaussian-shrinkage
:::
:::
:::

::: {.slide title="用训练好的得分多层感知机核对 Tweedie 步（Verifying Tweedie's Step with a Trained Score MLP）"}
[实证核对]{.kicker}

我们在 $\sigma = 0.3$ 上把一个 2 层多层感知机（`TimeMLP(128, 2)`）对 $J_{\mathrm{DSM}}$ 用 Adam 训练 $2{,}000$ 步，并在 $20{,}000$ 次新的测试抽取上求 Tweedie 公式的值：

@denoising-tweedie-s-formula

::: {.d2l-note .warn}
**得分误差的隐蔽放大：** 高出精确后验均值的那部分去噪平方误差是 $\mathbb{E}\|\sigma^2(\hat{\mathbf{s}} - \nabla \log p_\sigma)\|^2 = \sigma^4\,\mathbb{E}\|\hat{\mathbf{s}} - \nabla \log p_\sigma\|^2$。因为 $\sigma^4 = 0.0081$，微小的 $0.001$ 去噪差距掩盖了 **$0.06$ 的 Fisher 得分误差**。
:::
:::

::: {.slide title="为什么学得分，而不是一个能量密度？（Why Learn a Score Instead of an Energy Density?）"}
[绕开归一化常数]{.kicker}

基于能量的模型（EBM）用一个标量网络 $E_{\boldsymbol\theta}(\mathbf{x})$ 定义密度 $p_{\boldsymbol\theta}(\mathbf{x}) = \exp(-E_{\boldsymbol\theta}(\mathbf{x})) / Z_{\boldsymbol\theta}$：

::: {.cols .vc}
::: {.col}
- **难以计算的归一化常数 $Z_{\boldsymbol\theta}$：** 要让总概率质量等于 $1$，就得在整个 $\mathbb{R}^d$ 上积分：
  $$Z_{\boldsymbol\theta} = \int \exp(-E_{\boldsymbol\theta}(\mathbf{x}))\,d\mathbf{x}$$
- **昂贵的似然梯度：** 极大化 $\log p_{\boldsymbol\theta}(\mathbf{x})$ 需要 $\nabla_{\boldsymbol\theta} \log Z_{\boldsymbol\theta} = -\mathbb{E}_{p_{\boldsymbol\theta}}[\nabla_{\boldsymbol\theta} E_{\boldsymbol\theta}]$，这要求在每一次梯度步内部做昂贵的马尔可夫链蒙特卡洛抽样。
- **得分的不变性：** 把 $\log p_{\boldsymbol\theta}(\mathbf{x})$ 对 $\mathbf{x}$ 求导，就把 $\log Z_{\boldsymbol\theta}$ 完全消掉：$\nabla_{\mathbf{x}} \log p_{\boldsymbol\theta}(\mathbf{x}) = -\nabla_{\mathbf{x}} E_{\boldsymbol\theta}(\mathbf{x})$。
:::

::: {.col .fig}
![](../img/mdl-diffusion-energy-density.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="三种得分匹配目标的比较（Three Score-Matching Objectives Compared）"}
[从 Fisher 散度到去噪]{.kicker}

::: {.cols .vc}
::: {.col}
- **精确 Fisher 散度 $D_{\mathrm{F}}(p, \mathbf{s}_{\boldsymbol\theta}) = \frac{1}{2}\mathbb{E}_p[\|\mathbf{s}_{\boldsymbol\theta} - \nabla\log p\|^2]$：** 理想的目标，但难以计算，因为真相的数据得分 $\nabla\log p(\mathbf{x})$ 未知。
- **显式得分匹配（Hyvärinen，2005）：** 用分部积分消掉 $\nabla\log p$，但雅可比散度 $\nabla \cdot \mathbf{s}_{\boldsymbol\theta}$ 需要 $O(d)$ 次反向传播。
- **去噪得分匹配（Vincent，2011）：** 在任何维数 $d$ 上都是一次 $O(1)$ 的噪声回归，用尺度为 $\sigma$ 的、可控的平滑偏差换掉雅可比的迹。
:::

::: {.col .fig .big}
@fig:ch17-diff-three-sm-losses
:::
:::
:::

::: {.slide title="单一噪声水平的两难：方差对偏差（The Single-Noise-Level Dilemma: Variance vs. Bias）"}
[$\sigma$ 上的统计权衡]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{Bias}(\sigma) = \frac{1}{2}\mathbb{E}_p\big[\|\nabla \log p_\sigma - \nabla \log p\|^2\big] = \frac{d\,\sigma^4}{2s^2(s^2 + \sigma^2)^2}$$

- **小 $\sigma$（目标方差爆炸）：** 条件目标 $-\boldsymbol\epsilon/\sigma$ 的方差在 $\sigma \to 0$ 时 $d/\sigma^2 \to \infty$，抬高估计量的方差，并把链困在局部模式里。
- **大 $\sigma$（平滑偏差）：** 回归是良态的，但 $\nabla\log p_\sigma$ 低估了尖锐的干净得分 $\nabla\log p$（偏差从 $\sigma = 0.05$ 的 $0.0004$ 爬到 $\sigma = 1.0$ 的 $2.6$）。
:::

::: {.col .fig}
@fig:ch17-diff-sigma-dilemma
:::
:::
:::

::: {.slide title="低维流形附近的病态梯度（Pathological Gradients Near Low-Dimensional Manifolds）"}
[小 $\sigma$ 处的几何崩溃]{.kicker}

::: {.cols .vc}
::: {.col}
$$\nabla_{\tilde{\mathbf{x}}} \log p_\sigma(\tilde{\mathbf{x}}) = \begin{bmatrix} \partial_{\tilde{x}_1} \log q_\sigma(\tilde{x}_1) \\ -\tilde{x}_2 / \sigma^2 \end{bmatrix}$$

- **各向异性（anisotropic）的高斯加厚：** 对落在 $\mathbb{R}^2$ 里直线 $x_2 = 0$ 上的数据，切向（tangential）得分 $\partial_{\tilde{x}_1}\log q_\sigma$ 是 $O(1)$，法向（normal）得分是 $-\tilde{x}_2/\sigma^2$。
- **流形上的悬崖：** $\sigma \to 0$ 时，网络必须拟合一道无限陡的法向悬崖（斜率 $-1/\sigma^2$），同时把沿流形切向的 $O(1/\sigma)$ 噪声平均掉。
:::

::: {.col .fig}
@fig:ch17-diff-manifold-cliff
:::
:::
:::

::: {.slide title="得分估计误差跨 $\sigma$ 的 U 形曲线（The U-Curve of Score Estimation Error Across σ）" layout="tight"}
[实证的偏差–方差扫描]{.kicker}

在七个噪声水平 $\sigma \in [0.05, 1.0]$ 上训练 `TimeMLP`，再相对干净得分 $\nabla \log p$ 评估它们的 Fisher 散度，就露出一条经典的 U 形曲线：

::: {.cols .vc}
::: {.col}
- **偏差主导的区间（$\sigma \ge 0.5$）：** 两个训练种子都落在解析平滑偏差曲线大约 $0.1$ 以内——网络准确地学到了 $\nabla \log p_\sigma$，但 $p_\sigma \neq p$。
- **方差主导的区间（$\sigma < 0.1$）：** 平滑偏差消失，但 $1/\sigma$ 的目标噪声使测试误差急剧回升，并且在种子之间差得很开。
- **单一水平的最好位置：** 误差在 $\sigma \approx s/3 \in [0.1, 0.2]$ 附近最小（大约 $0.15$–$0.25$）。
:::

::: {.col}
@!denoising-the-loss-floor-and-the-noise-level
:::
:::
:::

::: {.slide title="为什么 Fisher 散度对模式权重视而不见（Why the Fisher Divergence Is Blind to Mode Weights）"}
[局部得分的结构限度]{.kicker}

在 $721 \times 721$ 的网格上用二维数值求积，把真实混合 $\pi = (0.5, 0.3, 0.2)$ 与等权混合 $\pi_{\textrm{eq}} = (1/3, 1/3, 1/3)$ 比较：

::: {.cols .vc}
::: {.col}
@!denoising-blindness-to-mode-weights

- **比网络误差低四个数量级：** 在 $\sigma = 0$，KL 散度是 $0.069$ 奈特，Fisher 散度却只有 **$1.5 \times 10^{-5}$**（我们最好的训练多层感知机则 $\ge 0.15$）。
- **原因：** 在每个模式 $k$ 内部，$\nabla \log p(\mathbf{x}) \approx (\boldsymbol\mu_k - \mathbf{x})/s^2$ 与 $\pi_k$ 无关；得分只在 $p(\mathbf{x}) \approx 0$ 的空谷里不同。
:::

::: {.col .fig}
![](../img/mdl-diffusion-noise-ladder.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Langevin 动力学：只用一个得分场来采样（Langevin Dynamics: Sampling with Only a Score Field）"}
[基于得分的马尔可夫链蒙特卡洛]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_{k+1} = \mathbf{x}_k + \frac{h}{2}\,\mathbf{s}(\mathbf{x}_k) + \sqrt{h}\,\boldsymbol\xi_k, \qquad \boldsymbol\xi_k \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$$

- **平稳性保证与步长膨胀：** $h \to 0$ 且 $\mathbf{s} = \nabla\log p$ 时，上坡的漂移与布朗（Brownian）噪声平衡，使 $p(\mathbf{x})$ 保持不变（而有限的 $h$ 把方差胀到 $v/(1 - h/4v)$）。
- **Kramers 势垒这个瓶颈：** 跨过模式之间 $\Delta U \approx 10\text{--}12$ 奈特的谷，期望时间是 $\tau \propto e^{\Delta U} \approx 10^6$ 步。
:::

::: {.col .fig}
@fig:ch17-diff-langevin-step
:::
:::
:::

::: {.slide title="精确得分场与学到的得分场上的 Langevin 链（Langevin Chains on Exact vs. Learned Score Fields）"}
[实证的混合检验]{.kicker}

从 $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$ 出发（每个模式约 $1/3$）跑 $2{,}000$ 条链，在五个得分场上各做 $2{,}000$ 步 Langevin（$h = 0.05$）：

@!denoising-sampling-with-a-score-1
:::

::: {.slide title="诊断单一水平的采样崩溃（Diagnosing the Single-Level Sampling Breakdown）"}
[混合与锐度]{.kicker}

::: {.cols .vc}
::: {.col}
- **精确的干净得分（$\nabla\log p$）：** 产生尖锐的模式（$\text{spread} \approx 0.50$，$\text{strays} = 1\text{--}2\%$），但 $10\text{--}12$ 奈特的谷把链困在各自大约三分之一的初始比例里。
- **宽的模糊得分（$\nabla\log p_{1.0}$）：** 填上谷，把权重恢复到接近真实的 $[0.5, 0.3, 0.2]$，但把模式内散布加倍到 $\approx 0.97$（$\text{strays} = 41\text{--}42\%$）。
- **训练出的多层感知机得分（$\sigma = 0.3$）：** 仍被 $7\text{--}9$ 奈特的势垒挡住；模式之间的漂移多半来自空谷里的逼近误差。
:::

::: {.col .fig .big}
@fig:ch17-diff-single-level-table
:::
:::
:::

::: {.slide title="高维去噪：卷积网络与 Wiener（High-Dimensional Denoising: Convnets vs. Wiener）"}
[放大到 784 维的服装图像]{.kicker}

::: {.cols .vc}
::: {.col}
$$D_{\mathrm{lin}}(\tilde{\mathbf{x}}) = \boldsymbol\mu + \boldsymbol\Sigma(\boldsymbol\Sigma + \sigma^2\mathbf{I})^{-1}(\tilde{\mathbf{x}} - \boldsymbol\mu)$$

- **线性子空间对弯曲的流形（Fashion-MNIST 上 $\sigma = 0.5$）：** 最优的 $784 \times 784$ Wiener 滤波器把每个主成分分析（principal component analysis, PCA）分量按 $\lambda_i/(\lambda_i + \sigma^2)$ 收缩（$\textrm{MSE} = 0.045$），而我们的 4 层卷积网络投向服装的非线性流形（$\textrm{MSE} \approx 0.031$，低出超过 20 个标准误）。
- **为什么一步去噪不是生成：** 噪声很高时，$\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ 把所有相容的服装平均成一片模糊。
:::

::: {.col .fig}
@fig:ch17-diff-wiener-vs-cnn
:::
:::
:::

::: {.slide title="概念核对：Tweedie 公式与噪声尺度（Concept Check: Tweedie's Formula & Noise Scales）"}
[检查你的理解]{.kicker}

在三道基础的得分匹配计算上检验你的直觉：

1. **从噪声换到得分和干净点：** 在噪声水平 $\sigma = 0.5$，一个预测噪声的网络对含噪输入 $\tilde{\mathbf{x}} = (1.0, 1.0)$ 输出 $\hat{\boldsymbol\epsilon} = (0.6, -0.3)$。它所蕴含的得分 $\hat{\mathbf{s}}(\tilde{\mathbf{x}})$ 和 Tweedie 去噪估计 $\hat{\mathbf{x}}_0(\tilde{\mathbf{x}})$ 是什么？
2. **计算平滑偏差：** 对宽度 $s = 0.5$ 的二维高斯分量（$d = 2$），$\sigma = 0.5$ 处的解析 Fisher 偏差 $\frac{1}{2}\mathbb{E}_p\|\nabla \log p_\sigma - \nabla \log p\|^2$ 是多少，$\sigma \to \infty$ 时它趋于什么？
3. **单一水平的权衡：** 为什么没有任何一个噪声水平 $\sigma$ 能在 Langevin 动力学下同时给出准确的全局模式权重和尖锐的局部样本？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **得分：** $\hat{\mathbf{s}} = -\hat{\boldsymbol\epsilon}/\sigma = \mathbf{(-1.2, 0.6)}$。**去噪后的点：** $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon} = \tilde{\mathbf{x}} + \sigma^2\hat{\mathbf{s}} = (1, 1) - (0.3, -0.15) = \mathbf{(0.7, 1.15)}$。
2. **$\sigma = s = 0.5$ 处的偏差：** $\frac{d\sigma^4}{2s^2(s^2+\sigma^2)^2} = \frac{2(0.0625)}{2(0.25)(0.5)^2} = \mathbf{1.0}$。$\sigma \to \infty$ 时 $\nabla \log p_\sigma \to \mathbf{0}$，所以偏差饱和在完整的干净得分范数 $d/(2s^2) = \mathbf{4.0}$。
3. $\sigma$ 小时，低密度的谷把模式隔开（$D_{\mathrm{F}}$ 对权重视而不见，Kramers 逃逸要 $\sim 10^6$ 步）；$\sigma$ 大时谷被填上，链得以混合，但平稳样本跟的是宽分布 $p_\sigma$。
:::
:::

::: {.slide title="小结：去噪、得分与单一水平的限度（Summary: Denoising, Scores, and Single-Level Limits）"}
[要点]{.kicker}

| 概念 / 工具 | 数学形式 | 行为 / 复杂度 | 在生成扩散中的角色 |
| :--- | :--- | :--- | :--- |
| **最优平方误差去噪器** | $D^\star(\tilde{\mathbf{x}}) = \mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}]$ | 对干净点的后验平均 | 用直接回归替换对抗博弈（adversarial game） |
| **去噪得分匹配** | $\frac{1}{2}\mathbb{E}\big[\|\mathbf{s}_{\boldsymbol\theta}(\mathbf{x}_0 + \sigma\boldsymbol\epsilon) + \boldsymbol\epsilon/\sigma\|^2\big]$ | $O(1)$ 次反向传播；没有 $Z_{\boldsymbol\theta}$，也没有雅可比的迹 | 拟合被模糊的边际（marginal）得分 $\nabla \log p_\sigma(\tilde{\mathbf{x}})$ |
| **Tweedie 公式** | $\hat{\mathbf{x}}_0 = \tilde{\mathbf{x}} + \sigma^2\hat{\mathbf{s}} = \tilde{\mathbf{x}} - \sigma\hat{\boldsymbol\epsilon}$ | 把 $\hat{\mathbf{x}}_0$、$\hat{\mathbf{s}}$ 与 $\hat{\boldsymbol\epsilon}$ 连起来的仿射映射 | 把去噪、噪声和得分预测器统一起来 |
| **小 $\sigma$ 区间** | 目标 $-\boldsymbol\epsilon/\sigma$，法向斜率 $-1/\sigma^2$ | 损失的底 $\propto d/\sigma^2$；Kramers 时间 $\propto e^{\Delta U}$ | 局部模式尖锐，但链被困住并错过权重 |
| **大 $\sigma$ 区间** | 模糊密度 $p_\sigma = p * \mathcal{N}(\mathbf{0}, \sigma^2\mathbf{I})$ | 得分偏差 $\propto \sigma^4$；模式方差 $s^2 + \sigma^2$ | 全局模式混合得快，但样本被严重模糊 |
| **下一节（§{sec_diffusion-gaussian-paths} 路径）** | $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$（$t \in [0, 1]$） | 从纯噪声（$t=1$）退火到数据（$t=0$） | 把粗水平的混合和细水平的锐度合在一起 |
:::
