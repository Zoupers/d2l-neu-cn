# 生成对抗网络（Generative Adversarial Networks）
:label:`sec_basic_gan`

:citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` 提出*生成对抗网络*（generative adversarial network, GAN），把生成器（generator）网络与一个二元分类器（binary classifier）配在一起。这个分类器称为*判别器*（discriminator）或*评论家*（critic），它学习把真实数据与生成样本（sample）区分开，很像 :numref:`subsec_covariate-shift-correction` 里用于校正协变量偏移（covariate shift）的域分类器（domain classifier）。

立刻出现两个根本问题：

1. 若生成器骗过了判别器，它是否真的学会了去匹配数据分布（distribution）$p$？
2. 当判别器能够轻易把生成样本与真实数据分开时，它的梯度（gradient）是否仍然把生成器引向 $p$？

因为固定生成器时的最优判别器可以写成闭式（closed form），这两个问题都能解析地回答。随后我们在一个二维高斯问题上核验这一分析，那里精确的密度（density）和 KL 散度（divergence）都有闭式；最后在 Fashion-MNIST 图像上训练一个多层感知机（multilayer perceptron）生成器。

```{.python .input #gan-generative-adversarial-networks}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #gan-generative-adversarial-networks}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 从似然到两样本比较（From Likelihood to Two-Sample Comparison）

### 隐式生成器（Implicit Generators）

最大似然（maximum likelihood）估计要求在每一个观测上计算模型的对数密度（log-density）$\log p_\theta(x)$。相比之下，本章的生成器是*隐式*（implicit）的：它们抽取一个潜在向量（latent vector）$z \sim \mathcal{N}(0, I_{d_z})$，再送进一个确定性网络 $x' = G(z)$。当潜在维数 $d_z$ 小于数据维数 $d_x$ 时，生成样本落在一张低维流形（manifold）上，相对于 $\mathbb{R}^{d_x}$ 上的 Lebesgue 测度并不具有密度。即便 $d_z = d_x$，用变量替换（change of variables）公式计算诱导密度，也要求 $G$ 可逆，并且雅可比（Jacobian）行列式易于处理。

此外，很高的测试对数似然（log-likelihood）并不保证样本看起来真实 :cite:`Theis.Oord.Bethge.2016`。考虑真实数据分布与均匀噪声或高斯噪声的一个混合：

$$
\tilde p \;=\; 0.01\, p_{\textrm{data}} + 0.99\, p_{\textrm{noise}}.
$$
:eqlabel:`eq_gan_noise_mixture`

因为处处有 $\tilde p(x) \geq 0.01\, p_{\textrm{data}}(x)$，它的期望对数似然比真实数据分布至多低 $\log 100 \approx 4.6$ 奈特（nat）——对对数似然高达数千奈特的图像来说，这点差别可以忽略。然而从 $\tilde p$ 抽出的样本有 $99\%$ 是纯噪声。因此，评估一个样本生成器必须直接查看它的样本。

### 把真实样本与生成样本区分开（Discriminating Real from Generated Samples）

*两样本检验*（two-sample test）检查两组样本是否来自同一分布，一种自然的实现是训练二元分类器把它们分开。GAN 用这个分类器给生成器提供梯度。设 $y \sim \textrm{Bernoulli}(\tfrac12)$ 是等权的来源标签（source label）：若 $y = 1$，从数据分布抽取 $x \sim p$；若 $y = 0$，从生成器分布抽取 $x \sim q$。$x$ 的边际分布（marginal distribution）是等权混合（balanced mixture）$m = (p + q)/2$。

*评论家*（或*判别器*）是函数 $D: \mathcal{X} \to \mathbb{R}$，它输出*真实度*（realness）logit，于是 $\sigma(D(x)) = 1/(1 + e^{-D(x)})$ 估计后验概率（posterior probability）$P(y = 1 \mid x)$。沿用 :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014`，代码里用 `net_D` 和 `update_D` 表示判别器网络，正文也用*评论家*一词，以涵盖本章后面那些不输出概率的打分网络。（请注意，GAN 的评论家不同于演员–评论家（actor--critic）强化学习里那个价值函数（value function）评论家，:numref:`sec_actorcritic`。）

如 :numref:`fig_gan` 所示，训练在两个网络之间交替：更新判别器，以分开真实小批量（minibatch）与生成小批量；再经由穿过判别器反向传播（backpropagation）的梯度更新生成器，使它的样本更难被判成假的。

![对抗训练。生成器 $G$ 把潜在抽样 $z$ 映成生成样本，评论家 $D$ 同时给生成样本和真实样本打分。评论家在真实数据上最大化自己的分数，在生成样本上最小化它；生成器则利用穿过 $D$ 的梯度，使两个分布无法区分。](../img/mdl-gan-architecture.svg)
:label:`fig_gan`

## 对数损失目标（The Log-Loss Objective）

用二元交叉熵（cross-entropy）（对数损失（log loss））在等权的真实样本与生成样本上训练判别器，得到 :citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` 的极小极大（minimax）价值函数：

$$
V(D) \;=\; \mathbb{E}_{x \sim p}\big[\log \sigma(D(x))\big] + \mathbb{E}_{x' \sim q}\big[\log \sigma(-D(x'))\big].
$$
:eqlabel:`eq_gan_V`

判别器最大化 $V(D)$，生成器只影响第二项，并寻求最小化 $V(D)$，于是得到极小极大问题 $\min_G \max_D V(D)$。

### 最优评论家（The Optimal Critic）

对固定的生成器分布 $q$，最大化 :eqref:`eq_gan_V` 在各个 $x$ 上逐点解开。在每一点 $x$，被积函数是 $p(x) \log \sigma(D(x)) + q(x) \log \sigma(-D(x))$。记 $u = \sigma(D(x)) \in (0, 1)$，由一阶条件 $p/u = q/(1-u)$ 最大化严格凹函数 $p \log u + q \log(1-u)$，得到唯一最优：

$$
\begin{aligned}
\sigma(D^\star(x)) &= \frac{p(x)}{p(x) + q(x)} = P(y = 1 \mid x), \\
D^\star(x) &= \log \frac{p(x)}{q(x)} = \lambda(x).
\end{aligned}
$$
:eqlabel:`eq_gan_dstar`

因此，最优判别器输出贝叶斯后验（Bayes posterior）$P(y = 1 \mid x)$，它的 logit $D^\star(x)$ 等于*对数密度比*（log density ratio）$\lambda(x) = \log \rho(x)$，其中 $\rho(x) = p(x)/q(x)$。即便 $q(x)$ 没有闭式密度，二元分类也直接从样本估计 $\log(p/q)$。此外，对数损失目标唯一地钉住 $D^\star$ 的加性常数：把 $D^\star$ 平移任何非零常数 $b$ 都会严格减小 $V$（练习 :exref:`ex_gan-log-loss-game-identifies`），所以 $D^\star(x) > 0$ 恰好出现在 $p(x) > q(x)$ 的地方。

例如，对两个单位方差的高斯 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$，最优 logit 对 $x$ 是仿射的：

$$
\lambda(x) = -\frac{x^2}{2} + \frac{(x - \mu)^2}{2} = \mu \Big(\frac{\mu}{2} - x\Big),
$$

它在中点 $\mu/2$ 变号。当 $p$ 与 $q$ 的协方差（covariance）矩阵不同时，$\lambda(x)$ 对 $x$ 是二次的，需要一个非线性判别器。

### 与 Jensen--Shannon 散度的联系（Connection to Jensen–Shannon Divergence）

把最优判别器 $\sigma(D^\star) = p/(2m)$ 与 $\sigma(-D^\star) = q/(2m)$ 代回 :eqref:`eq_gan_V`，就看出生成器在最优判别器面前最小化的是什么：

$$
\begin{aligned}
V(D^\star) &= \int p \log \frac{p}{2m} + \int q \log \frac{q}{2m} \\
&= D_{\textrm{KL}}(p \,\|\, m) + D_{\textrm{KL}}(q \,\|\, m) - 2 \log 2 .
\end{aligned}
$$

用 Jensen--Shannon 散度的定义，$\mathrm{JS}(p, q) = \tfrac12 D_{\textrm{KL}}(p \,\|\, m) + \tfrac12 D_{\textrm{KL}}(q \,\|\, m)$，得到：

$$
\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2 \log 2 .
$$
:eqlabel:`eq_gan_js_value`

因为 $\mathrm{JS}(p, q) \geq 0$，且等号当且仅当 $q = p$ 时成立，最小化 $\max_D V(D)$ 在全局最小值 $-2\log 2$ 处唯一地恢复数据分布 $q = p$（此时处处 $D^\star(x) = 0$，判别器退化为随机猜测）。

把 $D_{\textrm{KL}}(p \,\|\, m)$ 与 $D_{\textrm{KL}}(q \,\|\, m)$ 展开成微分熵（differential entropy），就得到一个信息论的解释：

$$
\mathrm{JS}(p, q) \;=\; H(m) - \frac{H(p) + H(q)}{2} \;=\; I(x; y).
$$
:eqlabel:`eq_gan_entropy_gap`

也就是说，$\mathrm{JS}(p, q)$ 等于样本 $x \sim m$ 与它的二元来源标签 $y$ 之间的互信息（mutual information）$I(x; y)$。因为一个二元标签至多携带 $\log 2$ 奈特的信息，$0 \leq \mathrm{JS}(p, q) \leq \log 2$，并且只要 $p$ 与 $q$ 的支撑（support）不相交就达到 $\log 2$。

### 支撑集不相交与梯度消失（Disjoint Supports and Vanishing Gradients）
:label:`subsec_gan_disjoint_supports`

因为 $\mathrm{JS}(p, q)$ 在 $\log 2$ 处饱和，只要 $p$ 与 $q$ 的支撑不重叠，极小极大目标就变成常数。例如，若 $p = \delta_0$ 与 $q_\theta = \delta_\theta$ 是 $\mathbb{R}$ 上的点质量（point mass），则对每一个 $\theta \neq 0$ 都有 $\mathrm{JS}(p, q_\theta) = \log 2$，关于 $\theta$ 的梯度为零，不论 $\theta$ 离 $0$ 有多近。即便支撑在尾部重叠，如 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$，$\mathrm{JS}(p, q)$ 在 $\mu = 1, 2, 4$ 处等于 $0.11$、$0.34$ 和 $0.63$ 奈特，而在 $\mu = 8$ 处与 $\log 2 \approx 0.6931$ 的差距不到 $10^{-4}$。:numref:`fig_gan_js_saturation` 画出整条曲线：在两个高斯于任何形式意义下停止重叠之前很久，它就已经平了。

![$p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$ 之间的 Jensen--Shannon 散度，作为平移 $\mu$ 的函数。散度在几个标准差之内就到达上界 $\log 2$。过了那里曲线是平的，平的曲线不给生成器任何梯度。](../img/mdl-gan-js-saturation.svg)
:label:`fig_gan_js_saturation`

在高维里，支撑不相交是常态而不是例外：自然图像，以及 $d_z \ll d_x$ 的生成器 $G: \mathbb{R}^{d_z} \to \mathbb{R}^{d_x}$ 的输出，都集中在低维流形上，其交的测度通常为零 :cite:`Arjovsky.Bottou.2017`。当判别器把它们完美分开时，极小极大值就饱和。

最直接的补救是让支撑重叠。设在判别器看到之前，给每一个真实样本和每一个生成样本加上尺度为 $s$ 的独立高斯噪声。判别器比较的就是两个处处为正的平滑密度。对上面的点质量，它们是 $\mathcal{N}(0, s^2)$ 与 $\mathcal{N}(\theta, s^2)$，散度就是 :numref:`fig_gan_js_saturation` 的曲线在 $\mu = \theta/s$ 处的读数：只要 $\theta$ 落在 $s$ 的几倍之内，生成器就有梯度。这就是*实例噪声*（instance noise）:cite:`Sonderby.Caballero.Theis.ea.2017,Arjovsky.Bottou.2017`。可惜生成器现在匹配的是模糊后的数据而不是数据本身，因此训练中必须把 $s$ 退火（anneal）到零。这个想法在 :numref:`sec_gan_beyond` 里回来，那里的样本由扩散（diffusion）模型加噪。

## 生成器的梯度（The Generator's Gradient）

实践中，生成器对着一个固定的判别器 $D$ 做梯度步，而不是直接最小化 $\max_D V(D)$。我们来看生成器目标的梯度。

### 饱和权重与非饱和权重（Saturating versus Non-Saturating Weights）

在字面的极小极大表述里，生成器关于自己的参数（parameter）$\theta$ 最小化 $\mathbb{E}_z[\log \sigma(-D(G(z)))]$。用 $\tfrac{d}{du} \log \sigma(-u) = -\sigma(u)$ 以及 $x' = G(z)$，梯度是：

$$
\begin{aligned}
&\nabla_\theta \, \mathbb{E}_z\big[\log \sigma(-D(G(z)))\big] \\
&\qquad = -\,\mathbb{E}_z\big[\sigma(D(x'))\, \nabla_\theta D(G(z))\big].
\end{aligned}
$$

每一个生成样本 $x'$ 都沿 $\nabla_\theta D(G(z))$ 被往上推，权重是 $\sigma(D(x'))$——判别器估计 $x'$ 为真实的概率。当判别器自信地拒绝一个样本（$D(x') \ll 0$）时，这个权重 $\sigma(D(x')) \approx e^{D(x')}$ 变得指数地小，使生成器梯度恰好在生成器最需要改进时*饱和*（saturate）。

为了避开这种饱和，:citet:`Goodfellow.Pouget-Abadie.Mirza.ea.2014` 训练生成器去最大化自己的样本被判为真实的对数概率，即最小化 $-\mathbb{E}_z[\log \sigma(D(G(z)))]$。由于 $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$，它的梯度是：

$$
\begin{aligned}
&\nabla_\theta \Big({-\mathbb{E}_z\big[\log \sigma(D(G(z)))\big]}\Big) \\
&\qquad = -\,\mathbb{E}_z\big[\sigma(-D(x'))\, \nabla_\theta D(G(z))\big].
\end{aligned}
$$

两个目标都把每个样本推向同一个方向 $\nabla_\theta D(G(z))$，差别只在逐样本的标量权重：

$$
\begin{aligned}
w_{\textrm{sat}}(x') &= \sigma(D(x')), \\
w_{\textrm{ns}}(x') &= \sigma(-D(x')) = 1 - \sigma(D(x')).
\end{aligned}
$$
:eqlabel:`eq_gan_weights`

如 :numref:`fig_gan_weights` 所示，*非饱和*（non-saturating）权重 $w_{\textrm{ns}}(x')$ 对自信拒绝的样本（$D(x') \ll 0$）趋近 $1$，而 $w_{\textrm{sat}}(x')$ 按 $e^{D(x')}$ 衰减（比值 $w_{\textrm{ns}}/w_{\textrm{sat}} = e^{-D(x')}$，在 $D = -3$ 处为 $20$ 倍，在 $D = -5$ 处为 $148$ 倍）。

![逐样本的生成器梯度权重，作为判别器 logit $D(x')$ 的函数，纵轴为对数尺度。对自信拒绝的样本（$D(x') \ll 0$），饱和权重 $\sigma(D)$ 指数衰减，而非饱和权重 $\sigma(-D)$ 保持在 $1$ 附近。](../img/mdl-gan-weights.svg)
:label:`fig_gan_weights`

### 非饱和损失的有效散度（Effective Divergence of the Non-Saturating Loss）

当判别器停在最优响应 $D = \lambda = \log(p/q)$ 时，非饱和生成器损失下降的是哪一种散度？利用 $\log \sigma(-D) - \log \sigma(D) = -D$，可以把非饱和目标分解为：

$$
\begin{aligned}
&-\mathbb{E}_{x'}\big[\log \sigma(D(x'))\big] \\
&\qquad = \mathbb{E}_{x'}\big[-D(x')\big] - \mathbb{E}_{x'}\big[\log \sigma(-D(x'))\big].
\end{aligned}
$$

把 $D$ 固定在 $\lambda$，右端第一项关于 $q$ 的梯度与反向 KL 散度 $D_{\textrm{KL}}(q \,\|\, p) = \mathbb{E}_q[\log(q/p)]$ 相同，第二项则是极小极大损失的相反数，由包络定理（envelope theorem），它的梯度就是 $2\,\mathrm{JS}(p, q) = D_{\textrm{KL}}(p \,\|\, m) + D_{\textrm{KL}}(q \,\|\, m)$ 的梯度 :cite:`Arjovsky.Bottou.2017`（练习 :exref:`ex_gan-generator-weight-divergences`）。用 $\log(q/p) - \log(q/m) = \log(m/p)$ 以及 $p + q = 2m$ 合并这些积分，得到：

$$
\begin{aligned}
&D_{\textrm{KL}}(q \,\|\, p) - D_{\textrm{KL}}(p \,\|\, m) - D_{\textrm{KL}}(q \,\|\, m) \\
&\qquad = \int q \log \frac{m}{p} + \int p \log \frac{m}{p} \\
&\qquad = \int (p + q) \log \frac{m}{p} \;=\; 2\, D_{\textrm{KL}}(m \,\|\, p).
\end{aligned}
$$
:eqlabel:`eq_gan_ns_divergence`

因此，对着最优评论家，非饱和生成器下降的是 $2\,D_{\textrm{KL}}(m \,\|\, p)$，即*软化的反向 KL 散度*（softened reverse KL divergence）:cite:`Shannon.Poole.Mariooryad.ea.2020`，它与数据有同一个唯一的全局最小值 $q = p$。

查看 $2\,D_{\textrm{KL}}(m \,\|\, p)$，可以看出误差被惩罚的方式并不对称：

- 在 $q(x) > 0$ 但 $p(x) = 0$ 处（数据支撑之外的虚假样本），$m(x) > 0 = p(x)$，于是 $D_{\textrm{KL}}(m \,\|\, p) = \infty$，对不真实的样本惩罚很重。
- 在 $p(x) > 0$ 但 $q(x) = 0$ 处（数据中被丢掉的模式（mode）），$m(x) = p(x)/2$，被积函数只贡献 $p(x) \log \tfrac12$，是一个很小的有限惩罚。

### 模式丢弃（Mode Dropping）
:label:`subsec_gan_mode_dropping`

当生成器只覆盖多峰分布 $p$ 的一部分模式时，它表现出*模式丢弃*（mode dropping）（或*模式坍塌*（mode collapse））。设 $p$ 是两个不相交模式的等权混合，$q$ 完美匹配其中一个、完全丢掉另一个。在被覆盖的模式上 $p = q/2$，因此 $D_{\textrm{KL}}(q \,\|\, p) = \log 2 \approx 0.69$ 奈特，$\mathrm{JS}(p, q) \approx 0.22$ 奈特，$2\,D_{\textrm{KL}}(m \,\|\, p) \approx 0.26$ 奈特。丢掉一半数据分布只花费四分之一奈特。相比之下，最大似然最小化的是正向 KL 散度 $D_{\textrm{KL}}(p \,\|\, q)$，只要 $p$ 的任何一部分被赋以零密度，它就是无穷。

更糟的是，在被覆盖的模式上，最优判别器响应 $D^\star(x) = \log(p(x)/q(x)) = -\log 2$，$D^\star$ 在 $q$ 的支撑上是常数，所以 $\nabla_\theta D^\star(G(z)) = 0$：被覆盖模式上的局部梯度消失，没有指向缺失模式的信号。即便判别器不完美，例如给被覆盖模式上的生成样本赋 $D = 3$、给未覆盖模式上的真实样本赋 $D = 5$，每个生成样本也只经由 $\sigma(-3) \approx 0.05$ 对着固定的零阈值被加权，未覆盖真实模式上更高的分数永远进不了生成器的更新。:numref:`sec_gan_relativistic` 考察直接把生成分数与真实分数比较，是否有助于处理这个问题。

## 在二维高斯上核验理论（Verifying the Theory on a 2D Gaussian）

为了定量检验理论预言，我们先在二维高斯数据上训练一个线性生成器。那里 $p$、$q$、$\lambda(x) = \log(p(x)/q(x))$ 以及 $D_{\textrm{KL}}(q \,\|\, p)$ 都能写成闭式。

### 交替的更新规则（Alternating Update Rules）

我们定义 `update_D`、`update_G` 以及交替的训练循环 `train_gan`，一次写好并保存进 `d2l`，供本章复用。首先，`update_D` 做一步判别器更新，最大化 :eqref:`eq_gan_V`（最小化二元交叉熵：真实样本的标签为 $1$，被 detach 的生成样本的标签为 $0$）。把求和损失除以批量大小，估计的是 $-V(D)$；当 $D = 0$ 时它等于 $2\log 2 \approx 1.386$。

```{.python .input #gan-the-update-rules-1}
%%tab pytorch
#@save
def update_D(X, Z, net_D, net_G, trainer_D):
    """Update the critic; return its log loss summed over both batches
    (per sample, the sum of two means: 2 log 2 at equilibrium)."""
    trainer_D.zero_grad()
    real_Y = net_D(X)
    # The generator is the fixed player here: detach its output
    fake_Y = net_D(net_G(Z).detach())
    loss_D = (F.binary_cross_entropy_with_logits(
                  real_Y, torch.ones_like(real_Y), reduction='sum') +
              F.binary_cross_entropy_with_logits(
                  fake_Y, torch.zeros_like(fake_Y), reduction='sum'))
    loss_D.backward()
    trainer_D.step()
    return loss_D
```

```{.python .input #gan-the-update-rules-1}
%%tab jax
#@save
@nnx.jit
def update_D(X, Z, net_D, net_G, optimizer_D):
    """Update the critic; return its log loss summed over both batches
    (per sample, the sum of two means: 2 log 2 at equilibrium)."""
    batch_size = X.shape[0]
    fake_X = net_G(Z)  # computed outside the loss: no gradient to net_G
    def loss_D_fn(model_D):
        real_Y = model_D(X).squeeze()
        fake_Y = model_D(fake_X).squeeze()
        return (jnp.sum(optax.sigmoid_binary_cross_entropy(
                    real_Y, jnp.ones(batch_size))) +
                jnp.sum(optax.sigmoid_binary_cross_entropy(
                    fake_Y, jnp.zeros(batch_size))))
    loss_D, grads_D = nnx.value_and_grad(loss_D_fn)(net_D)
    optimizer_D.update(net_D, grads_D)
    return loss_D
```

接下来，`update_G` 做一步生成器更新，最小化非饱和损失 $-\mathbb{E}[\log \sigma(D(G(z)))]$。实现上，是对重新计算的判别器分数 `net_D(net_G(Z))` 做二元交叉熵，目标标签为 $1$；当 $D = 0$ 时，每个样本等于 $\log 2 \approx 0.693$：

```{.python .input #gan-the-update-rules-2}
%%tab pytorch
#@save
def update_G(Z, net_D, net_G, trainer_G):
    """Update the generator on the non-saturating loss; return its sum."""
    trainer_G.zero_grad()
    # net_D changed in its half-step, so recompute the scores
    fake_Y = net_D(net_G(Z))
    loss_G = F.binary_cross_entropy_with_logits(
        fake_Y, torch.ones_like(fake_Y), reduction='sum')
    loss_G.backward()  # also fills net_D's .grad (update_D zeroes it)
    trainer_G.step()
    return loss_G
```

```{.python .input #gan-the-update-rules-2}
%%tab jax
#@save
@nnx.jit
def update_G(Z, net_D, net_G, optimizer_G):
    """Update the generator on the non-saturating loss; return its sum."""
    # Both networks are arguments, so critics with mutable state (batch
    # norm) work too; argnums=0 differentiates the generator only
    def loss_G_fn(model_G, model_D):
        fake_Y = model_D(model_G(Z)).squeeze()
        return jnp.sum(optax.sigmoid_binary_cross_entropy(
            fake_Y, jnp.ones(Z.shape[0])))
    loss_G, grads_G = nnx.value_and_grad(loss_G_fn, argnums=0)(net_G, net_D)
    optimizer_G.update(net_G, grads_G)
    return loss_G
```

`train_gan` 用 $\beta_1 = 0.5$ 的 Adam 在各个小批量上交替 `update_D` 与 `step_G` :cite:`Radford.Metz.Chintala.2015`，使动量（momentum）能很快适应不断变化的目标。它也支持可选的逐轮回调 `on_epoch`，以及指数移动平均（exponential moving average）`ema`。

```{.python .input #gan-training-1}
%%tab pytorch
#@save
def train_gan(net_D, net_G, data_iter, num_epochs, latent_dim, lr_D, lr_G,
              step_G=update_G, seed=None, on_epoch=None, ema=None):
    """Alternate update_D and step_G over the minibatches with Adam
    (beta_1 = 0.5), calling ema.update(net_G) after every generator step
    and on_epoch(epoch) after each epoch if given; return each epoch's
    per-sample losses (loss_D, the sum of the critic's two batch means,
    and loss_G)."""
    if seed is not None:
        torch.manual_seed(seed)
    trainer_D = torch.optim.Adam(net_D.parameters(), lr=lr_D,
                                 betas=(0.5, 0.999))
    trainer_G = torch.optim.Adam(net_G.parameters(), lr=lr_G,
                                 betas=(0.5, 0.999))
    history = []
    for epoch in range(1, num_epochs + 1):
        loss_D, loss_G, n = 0, 0, 0  # summed on the device, read once
        for X, *_ in data_iter:  # labels, if any, are ignored
            Z = torch.randn(X.shape[0], latent_dim, device=X.device)
            loss_D += update_D(X, Z, net_D, net_G, trainer_D).detach()
            loss_G += step_G(Z, net_D, net_G, trainer_G).detach()
            if ema is not None:
                ema.update(net_G)
            n += X.shape[0]
        history.append(torch.stack([loss_D, loss_G]) / n)
        if on_epoch is not None:
            on_epoch(epoch)
    return torch.stack(history).cpu().numpy()
```

```{.python .input #gan-training-1}
%%tab jax
#@save
def train_gan(net_D, net_G, data_iter, num_epochs, latent_dim, lr_D, lr_G,
              step_G=update_G, seed=None, on_epoch=None, ema=None):
    """Alternate update_D and step_G over the minibatches with Adam
    (beta_1 = 0.5), calling ema.update(net_G) after every generator step
    and on_epoch(epoch) after each epoch if given; return each epoch's
    per-sample losses (loss_D, the sum of the critic's two batch means,
    and loss_G)."""
    key = d2l.get_key() if seed is None else jax.random.key(seed)
    optimizer_D = nnx.Optimizer(net_D, optax.adam(lr_D, b1=0.5),
                                wrt=nnx.Param)
    optimizer_G = nnx.Optimizer(net_G, optax.adam(lr_G, b1=0.5),
                                wrt=nnx.Param)
    history = []
    for epoch in range(1, num_epochs + 1):
        loss_D, loss_G, n = 0.0, 0.0, 0  # summed on the device, read once
        for X, *_ in data_iter:  # labels, if any, are ignored
            key, subkey = jax.random.split(key)
            Z = jax.random.normal(subkey, (X.shape[0], latent_dim))
            loss_D += update_D(X, Z, net_D, net_G, optimizer_D)
            loss_G += step_G(Z, net_D, net_G, optimizer_G)
            if ema is not None:
                ema.update(net_G)
            n += X.shape[0]
        history.append((loss_D / n, loss_G / n))
        if on_epoch is not None:
            on_epoch(epoch)
    return np.array(history)
```

### 密度已知的线性生成器（A Linear Generator with Known Densities）
:label:`subsec_gan_training`

我们从 $x = z A + b$、$z \sim \mathcal{N}(0, I_2)$ 生成 $1{,}000$ 个训练点，于是真实数据分布是倾斜的椭圆高斯 $p = \mathcal{N}(b, A^\top A)$。

```{.python .input #gan-data-and-models-1}
%%tab pytorch
torch.manual_seed(0)
Z = torch.normal(0.0, 1.0, (1000, 2))
A = torch.tensor([[1.0, 2.0], [-0.1, 0.5]])
b = torch.tensor([1.0, 2.0])
data = Z @ A + b
print(f'covariance of the data distribution:\n{A.T @ A}')
```

```{.python .input #gan-data-and-models-1}
%%tab jax
Z = jax.random.normal(jax.random.key(0), (1000, 2))
A = jnp.array([[1.0, 2.0], [-0.1, 0.5]])
b = jnp.array([1.0, 2.0])
data = Z @ A + b
print(f'covariance of the data distribution:\n{A.T @ A}')
```

生成器是单个线性层 $G(z) = z A_q + \mu_q$，它诱导高斯分布 $q = \mathcal{N}(\mu_q, A_q^\top A_q)$。因为协方差不同的两个高斯之间的对数密度比对 $x$ 是二次的，判别器用一个 3 层 MLP，两个隐藏层各有 16 个泄漏 ReLU（leaky ReLU）单元（负斜率 $0.2$；练习 :exref:`ex_gan-dead-critic` 考察改用会饱和的 $\tanh$ 激活时会发生什么）。

```{.python .input #gan-data-and-models-2}
%%tab pytorch
def make_nets(seed=7):
    """The linear generator and the critic, all weights and offsets drawn
    from N(0, 0.02^2) by a generator seeded with seed."""
    gen = torch.Generator().manual_seed(seed)
    net_G = nn.Sequential(nn.Linear(2, 2))
    net_D = nn.Sequential(nn.Linear(2, 16), nn.LeakyReLU(0.2),
                          nn.Linear(16, 16), nn.LeakyReLU(0.2),
                          nn.Linear(16, 1))
    for w in [*net_G.parameters(), *net_D.parameters()]:
        nn.init.normal_(w, 0, 0.02, generator=gen)
    return net_G, net_D
```

```{.python .input #gan-data-and-models-2}
%%tab jax
def make_nets(seed=7):
    """The linear generator and the critic, all weights and offsets drawn
    from N(0, 0.02^2) with keys from seed."""
    normal = nnx.initializers.normal(0.02)
    dense = lambda m, n, rngs: nnx.Linear(m, n, kernel_init=normal,
                                          bias_init=normal, rngs=rngs)
    leaky = lambda x: nnx.leaky_relu(x, 0.2)
    rngs_G, rngs_D = nnx.Rngs(seed), nnx.Rngs(seed + 1)
    net_G = nnx.Sequential(dense(2, 2, rngs_G))
    net_D = nnx.Sequential(dense(2, 16, rngs_D), leaky,
                           dense(16, 16, rngs_D), leaky,
                           dense(16, 1, rngs_D))
    return net_G, net_D
```

我们训练 20 轮（epoch），批量大小为 8，取 `lr_D=0.05`、`lr_G=0.005`，使判别器在生成器移动时跟上自己的最优响应。

```{.python .input #gan-training-2}
%%tab pytorch
data_iter = d2l.load_array((data,), batch_size=8)
net_G, net_D = make_nets()
history = train_gan(net_D, net_G, data_iter, num_epochs=20, latent_dim=2,
                    lr_D=0.05, lr_G=0.005, seed=1)
with torch.no_grad():
    fake = net_G(torch.normal(0, 1, (200, 2)))
```

```{.python .input #gan-training-2}
%%tab jax
data_iter = d2l.ArrayLoader((data,), batch_size=8, shuffle=True,
                            key=jax.random.key(6))
net_G, net_D = make_nets()
history = train_gan(net_D, net_G, data_iter, num_epochs=20, latent_dim=2,
                    lr_D=0.05, lr_G=0.005, seed=1)
fake = net_G(jax.random.normal(jax.random.key(4), (200, 2)))
```

现在把 `history` 里逐轮的评论家损失和生成器损失，对着它们的理论均衡值（$2\log 2$ 与 $\log 2$）画出来，并在旁边画出真实样本（`data`）与生成样本（`fake`）的散点图：

```{.python .input #gan-training-3}
%%tab pytorch, jax
fig, axes = d2l.plt.subplots(1, 2, figsize=(9, 3.2))
epochs = list(range(1, len(history) + 1))
d2l.plot(epochs, [history[:, 0], history[:, 1], [2 * math.log(2)] * len(epochs),
                  [math.log(2)] * len(epochs)],
         'epoch', 'loss',
         legend=['critic', 'generator', '2 log 2', 'log 2'],
         fmts=('C0-', 'C1--', 'C0:', 'C1:'), axes=axes[0])
d2l.plot([data[:100, 0], fake[:100, 0]], [data[:100, 1], fake[:100, 1]],
         legend=['real', 'generated'], fmts=('C0.', 'C1.'), axes=axes[1])
fig.tight_layout()
```

在 10 轮之内，判别器损失升到均衡值 $2\log 2$，生成器损失落到 $\log 2$，生成的点云与目标椭圆重合。

### 用奈特量化拟合（Quantifying the Fit in Nats）
:label:`subsec_gan_fit`

因为 $G(z) = z A_q + \mu_q$ 定义高斯 $q = \mathcal{N}(\mu_q, \Sigma_q)$，$\Sigma_q = A_q^\top A_q$，我们可以在 $d_x$ 维上计算精确的 KL 散度 $D_{\textrm{KL}}(q \,\|\, p)$ :cite:`Kullback.1959`：

$$
\begin{aligned}
&D_{\textrm{KL}}\big(\mathcal{N}(\mu_0, \Sigma_0) \,\|\, \mathcal{N}(\mu_1, \Sigma_1)\big) \\
&\qquad = \tfrac12 \Big[ \operatorname{tr}(\Sigma_1^{-1} \Sigma_0)
+ (\mu_1 - \mu_0)^\top \Sigma_1^{-1} (\mu_1 - \mu_0) \\
&\qquad\qquad - d_x + \log \tfrac{\det \Sigma_1}{\det \Sigma_0} \Big].
\end{aligned}
$$
:eqlabel:`eq_gan_mvn_kl`

```{.python .input #gan-quantifying-the-fit}
%%tab pytorch
def generator_gaussian(net_G):
    A_qT, b_q = net_G[0].weight.detach(), net_G[0].bias.detach()
    return b_q, A_qT @ A_qT.T  # nn.Linear stores A_q.T

def kl_gaussians(mu0, S0, mu1, S1):
    diff = mu1 - mu0
    return 0.5 * (torch.trace(torch.linalg.solve(S1, S0))
                  + diff @ torch.linalg.solve(S1, diff) - len(mu0)
                  + torch.logdet(S1) - torch.logdet(S0))

mu_p, Sigma_p = b, A.T @ A
for name, net in [('at initialization', make_nets()[0]),
                  ('after training   ', net_G)]:
    mu_q, Sigma_q = generator_gaussian(net)
    print(f'KL(q || p) {name}: '
          f'{kl_gaussians(mu_q, Sigma_q, mu_p, Sigma_p):.3f} nats')
```

```{.python .input #gan-quantifying-the-fit}
%%tab jax
def generator_gaussian(net_G):
    A_q, b_q = net_G.layers[0].kernel[...], net_G.layers[0].bias[...]
    return b_q, A_q.T @ A_q

def kl_gaussians(mu0, S0, mu1, S1):
    diff = mu1 - mu0
    return 0.5 * (jnp.trace(jnp.linalg.solve(S1, S0))
                  + diff @ jnp.linalg.solve(S1, diff) - len(mu0)
                  + jnp.linalg.slogdet(S1)[1] - jnp.linalg.slogdet(S0)[1])

mu_p, Sigma_p = b, A.T @ A
for name, net in [('at initialization', make_nets()[0]),
                  ('after training   ', net_G)]:
    mu_q, Sigma_q = generator_gaussian(net)
    print(f'KL(q || p) {name}: '
          f'{kl_gaussians(mu_q, Sigma_q, mu_p, Sigma_p):.3f} nats')
```

对抗训练从不计算 $q$ 的密度，就把 $D_{\textrm{KL}}(q \,\|\, p)$ 从初始化时的约 $8$ 奈特（主要由初始 $\mathcal{N}(0, 0.02^2)$ 权重的低熵主导）降到百分之几奈特。

### 核验学到的对数密度比（Verifying the Learned Log Density Ratio）
:label:`subsec_gan_verify_critic`

为了检验训练好的判别器是否准确恢复 $\lambda(x) = \log(p(x)/q(x))$（:eqref:`eq_gan_dstar`），我们固定一个生成器 $q$，取 $A_q = [[1, 2], [-0.5, 0.5]]$、$\mu_q = (1.5, 1.5)$（$D_{\textrm{KL}}(q \,\|\, p) \approx 3.4$ 奈特），并对着这个冻住的 $q$ 把一个新的判别器训练 $2{,}000$ 步。

```{.python .input #gan-verifying-the-optimal-critic-1}
%%tab pytorch
net_G_q, net_D_q = make_nets()  # a fresh critic
with torch.no_grad():  # the hand-set generator; nn.Linear stores A_q.T
    net_G_q[0].weight.copy_(torch.tensor([[1.0, -0.5], [2.0, 0.5]]))
    net_G_q[0].bias.copy_(torch.tensor([1.5, 1.5]))
trainer_D = torch.optim.Adam(net_D_q.parameters(), lr=0.01)
torch.manual_seed(2)
for _ in range(2000):  # critic-only steps against the frozen generator
    X = data[torch.randint(0, len(data), (256,))]
    Zb = torch.normal(0, 1, (256, 2))
    update_D(X, Zb, net_D_q, net_G_q, trainer_D)
```

```{.python .input #gan-verifying-the-optimal-critic-1}
%%tab jax
net_G_q, net_D_q = make_nets()  # a fresh critic
net_G_q.layers[0].kernel[...] = jnp.array([[1.0, 2.0], [-0.5, 0.5]])  # A_q
net_G_q.layers[0].bias[...] = jnp.array([1.5, 1.5])  # b_q
optimizer_D = nnx.Optimizer(net_D_q, optax.adam(0.01), wrt=nnx.Param)
key = jax.random.key(2)
for _ in range(2000):  # critic-only steps against the frozen generator
    key, k1, k2 = jax.random.split(key, 3)
    X = data[jax.random.randint(k1, (256,), 0, len(data))]
    Zb = jax.random.normal(k2, (256, 2))
    update_D(X, Zb, net_D_q, net_G_q, optimizer_D)
```

我们在 200 个真实点和 200 个生成点上同时计算判别器 logit $D(x)$ 与精确的对数密度比 $\lambda(x)$，并报告它们的相关（correlation）与解释方差（explained variance）$R^2$。

```{.python .input #gan-verifying-the-optimal-critic-2}
%%tab pytorch
def gaussian_logpdf(x, mu, Sigma):
    diff = x - mu
    sol = torch.linalg.solve(Sigma, diff.T).T
    return -0.5 * ((diff * sol).sum(1)
                   + torch.logdet(2 * torch.pi * Sigma))

mu_q, Sigma_q = generator_gaussian(net_G_q)
with torch.no_grad():
    xs = torch.cat([data[:200], net_G_q(torch.normal(0, 1, (200, 2)))])
    lam = (gaussian_logpdf(xs, b, A.T @ A)
           - gaussian_logpdf(xs, mu_q, Sigma_q))
    D_out = net_D_q(xs).squeeze()
r2 = 1 - ((D_out - lam) ** 2).mean() / ((lam - lam.mean()) ** 2).mean()
print(f'correlation {torch.corrcoef(torch.stack([lam, D_out]))[0, 1]:.3f}, '
      f'R^2 {r2:.3f}')
```

```{.python .input #gan-verifying-the-optimal-critic-2}
%%tab jax
def gaussian_logpdf(x, mu, Sigma):
    diff = x - mu
    sol = jnp.linalg.solve(Sigma, diff.T).T
    return -0.5 * ((diff * sol).sum(1)
                   + jnp.linalg.slogdet(2 * jnp.pi * Sigma)[1])

mu_q, Sigma_q = generator_gaussian(net_G_q)
key, subkey = jax.random.split(key)
xs = jnp.concatenate([data[:200],
                      net_G_q(jax.random.normal(subkey, (200, 2)))])
lam = (gaussian_logpdf(xs, b, A.T @ A)
       - gaussian_logpdf(xs, mu_q, Sigma_q))
D_out = net_D_q(xs).squeeze()
r2 = 1 - ((D_out - lam) ** 2).mean() / ((lam - lam.mean()) ** 2).mean()
print(f'correlation {jnp.corrcoef(jnp.stack([lam, D_out]))[0, 1]:.3f}, '
      f'R^2 {r2:.3f}')
```

把评论家 logit `D_out` 对精确的对数密度比 `lam` 作图，横跨 200 个真实样本和 200 个生成样本，可以看出 $D(x)$ 多么紧地贴着恒等线 $D = \lambda$：

```{.python .input #gan-the-learned-density-ratio-1}
%%tab pytorch, jax
lims = [float(lam.min()), float(lam.max())]
d2l.plot([lam[:200], lam[200:], lims], [D_out[:200], D_out[200:], lims],
         r'analytic $\lambda = \log(p/q)$', 'critic output $D$',
         legend=['at real samples', 'at generated samples', r'$D = \lambda$'],
         fmts=('C0.', 'C1.', 'k--'), figsize=(4.2, 3.4))
```

学到的 logit 紧贴真实的对数密度比（$\text{correlation} \approx 0.98$，$R^2 > 0.90$）。偏差只出现在 $\lambda$ 极负的地方（$p(x) \approx 0$ 的生成样本）：分段线性的泄漏 ReLU 网络在尾部作线性而不是二次外推；又因为 $D \ll 0$ 时 $\tfrac{d}{dD}[-\log \sigma(-D)] = \sigma(D) \ll 1$，一旦判别器已经自信，对数损失几乎不再给出梯度去把它变得更陡。

### 饱和与非饱和的生成器损失（Saturating versus Non-Saturating Generator Loss）
:label:`subsec_gan_saturation`

为了在生成器起步远离数据时比较饱和权重与非饱和权重（:eqref:`eq_gan_weights`），我们把生成器的初始偏置平移 $(-6, 6)$（离数据均值约 $8$ 个单位，$D_{\textrm{KL}}(q \,\|\, p) \approx 345$ 奈特），并比较 `update_G` 与 `update_G_saturating`。后者直接最小化 $\mathbb{E}_z[\log \sigma(-D(G(z)))]$。

```{.python .input #gan-saturating-and-non-saturating-losses-compared-2}
%%tab pytorch
def update_G_saturating(Z, net_D, net_G, trainer_G):
    trainer_G.zero_grad()
    fake_Y = net_D(net_G(Z))
    # log sigma(-D) is minus the cross-entropy under the label zero
    loss_G = -F.binary_cross_entropy_with_logits(
        fake_Y, torch.zeros_like(fake_Y), reduction='sum')
    loss_G.backward()
    trainer_G.step()
    return loss_G
```

```{.python .input #gan-saturating-and-non-saturating-losses-compared-2}
%%tab jax
@nnx.jit
def update_G_saturating(Z, net_D, net_G, optimizer_G):
    def loss_G_fn(model_G, model_D):
        fake_Y = model_D(model_G(Z)).squeeze()
        # log sigma(-D) is minus the cross-entropy under the label zero
        return -jnp.sum(optax.sigmoid_binary_cross_entropy(
            fake_Y, jnp.zeros(Z.shape[0])))
    loss_G, grads_G = nnx.value_and_grad(loss_G_fn, argnums=0)(net_G, net_D)
    optimizer_G.update(net_G, grads_G)
    return loss_G
```

每一种生成器目标都从相同的初始化和相同的小批量出发，跑三个随机种子（`lr_G=0.01`，`lr_D=0.05`）。

```{.python .input #gan-saturating-versus-non-saturating-training-1}
%%tab pytorch
def far_start():
    """make_nets with the generator's offset moved by (-6, 6)."""
    net_G, net_D = make_nets()
    with torch.no_grad():
        net_G[0].bias += torch.tensor([-6.0, 6.0])
    return net_G, net_D

mu_q, Sigma_q = generator_gaussian(far_start()[0])
print(f'start of every run: KL(q || p) = '
      f'{kl_gaussians(mu_q, Sigma_q, mu_p, Sigma_p):.2f} nats')
torch.manual_seed(3)
Z_show = torch.randn(200, 2)  # one latent sample for every snapshot
runs = {}  # name: (losses, snapshots) of the first run, for the plot
for name, step in [('non-saturating', update_G),
                   ('saturating', update_G_saturating)]:
    kls = []
    for seed in (1, 2, 3):  # both arms see the same minibatches and draws
        net_G_ab, net_D_ab = far_start()
        snaps = {}  # epoch: generated samples
        hist = train_gan(net_D_ab, net_G_ab, data_iter, num_epochs=20,
                         latent_dim=2, lr_D=0.05, lr_G=0.01, step_G=step,
                         seed=seed, on_epoch=lambda epoch: snaps.update(
                             {epoch: net_G_ab(Z_show).detach()}))
        runs.setdefault(name, (hist, snaps))
        mu_q, Sigma_q = generator_gaussian(net_G_ab)
        kls.append(f'{kl_gaussians(mu_q, Sigma_q, mu_p, Sigma_p):.2f}')
    print(f'{name}: final KL(q || p) = {", ".join(kls)} nats')
```

```{.python .input #gan-saturating-versus-non-saturating-training-1}
%%tab jax
def far_start():
    """make_nets with the generator's offset moved by (-6, 6)."""
    net_G, net_D = make_nets()
    net_G.layers[0].bias[...] += jnp.array([-6.0, 6.0])
    return net_G, net_D

mu_q, Sigma_q = generator_gaussian(far_start()[0])
print(f'start of every run: KL(q || p) = '
      f'{kl_gaussians(mu_q, Sigma_q, mu_p, Sigma_p):.2f} nats')
Z_show = jax.random.normal(jax.random.key(5), (200, 2))  # for every snapshot
runs = {}  # name: (losses, snapshots) of the first run, for the plot
for name, step in [('non-saturating', update_G),
                   ('saturating', update_G_saturating)]:
    kls = []
    for seed in (1, 2, 3):  # both arms see the same minibatches and draws
        net_G_ab, net_D_ab = far_start()
        data_iter_ab = d2l.ArrayLoader((data,), batch_size=8, shuffle=True,
                                       key=jax.random.key(seed - 1))
        snaps = {}  # epoch: generated samples
        hist = train_gan(net_D_ab, net_G_ab, data_iter_ab, num_epochs=20,
                         latent_dim=2, lr_D=0.05, lr_G=0.01, step_G=step,
                         seed=seed, on_epoch=lambda epoch: snaps.update(
                             {epoch: net_G_ab(Z_show)}))
        runs.setdefault(name, (hist, snaps))
        mu_q, Sigma_q = generator_gaussian(net_G_ab)
        kls.append(f'{kl_gaussians(mu_q, Sigma_q, mu_p, Sigma_p):.2f}')
    print(f'{name}: final KL(q || p) = {", ".join(kls)} nats')
```

为了看出最终的 KL 散度为什么差得这么远，我们对每个目标画出第 5 轮和第 20 轮的生成点云 `snaps`，并在旁边画出它们的评论家损失轨迹：

```{.python .input #gan-saturating-and-non-saturating-losses-compared-1}
%%tab pytorch, jax
fig, axes = d2l.plt.subplots(1, 3, figsize=(10.5, 3.2))
for ax, (name, (hist, snaps)) in zip(axes[:2], runs.items()):
    d2l.plot([data[:150, 0], snaps[5][:, 0], snaps[20][:, 0]],
             [data[:150, 1], snaps[5][:, 1], snaps[20][:, 1]],
             legend=['real', 'epoch 5', 'epoch 20'],
             fmts=('C0.', 'C1+', 'C1.'), axes=ax)
    ax.set_title(name)
epochs = list(range(1, 21))
d2l.plot(epochs, [runs['non-saturating'][0][:, 0],
                  runs['saturating'][0][:, 0], [2 * math.log(2)] * 20],
         'epoch', 'critic loss', legend=['non-saturating', 'saturating',
                                         '2 log 2'],
         fmts=('-', '--', 'k:'), axes=axes[2])
fig.tight_layout()
```

头两轮里，两个判别器都轻易把远处的生成点与数据分开，把判别器损失压到接近零，并且 $D(x') \ll 0$。因为 $w_{\textrm{sat}}(x') = \sigma(D(x')) \approx 0$，饱和生成器完全停住（20 轮之后离数据仍有 $335\text{--}340$ 奈特）。相比之下，非饱和权重 $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ 保住了判别器的空间梯度 $\nabla_\theta D(G(z))$，在 20 轮内把生成器拉到数据分布上（$D_{\textrm{KL}}(q \,\|\, p)$ 只有百分之几奈特）。请注意，$w_{\textrm{ns}}$ 只是重缩放 $\nabla_\theta D$；它依赖泄漏 ReLU 判别器在 $x'$ 处有非零的空间斜率。

## 在 Fashion-MNIST 上训练 MLP GAN（Training an MLP GAN on Fashion-MNIST）
:label:`subsec_gan_fashion_mnist`

在图像上，$p(x)$ 与 $q(x)$ 都没有闭式，因此必须同时看样本质量和训练损失。作为第一个图像实验，我们在 Fashion-MNIST 的 $60{,}000$ 张 $28 \times 28$ 灰度图像上训练两个泄漏 ReLU 的 MLP（:numref:`sec_fashion_mnist`），像素缩放到 $[-1, 1]$。生成器把 $100$ 维潜在向量经过 256 与 512 单元的隐藏层映到 784 个像素，输出激活为 $\tanh$；判别器把 784 个像素经过 512 与 256 单元映到一个 logit。我们把构造简单 MLP 的辅助函数 `make_mlp` 保存下来，供后面几节使用。

```{.python .input #gan-garments-from-noise-5}
%%tab pytorch
#@save
def make_mlp(sizes, act):
    """Linear layers of the given widths with the activation module act
    between them; weights uniform in +-1/sqrt(fan_in), zero biases."""
    layers = []
    for d_in, d_out in zip(sizes[:-1], sizes[1:]):
        linear = nn.Linear(d_in, d_out)  # weights uniform by default
        nn.init.zeros_(linear.bias)
        layers += [linear, act]
    return nn.Sequential(*layers[:-1])
```

```{.python .input #gan-garments-from-noise-5}
%%tab jax
#@save
def make_mlp(sizes, act, *, rngs):
    """Linear layers of the given widths with the activation function act
    between them; weights uniform in +-1/sqrt(fan_in), zero biases."""
    init = nnx.initializers.variance_scaling(1 / 3, 'fan_in', 'uniform')
    layers = []
    for d_in, d_out in zip(sizes[:-1], sizes[1:]):
        layers += [nnx.Linear(d_in, d_out, kernel_init=init, rngs=rngs), act]
    return nnx.Sequential(*layers[:-1])
```

用 `make_mlp`，我们把 $60{,}000$ 张 Fashion-MNIST 训练图像缩放到 $[-1, 1]$ 里的 $784$ 维向量，建好小批量加载器 `image_iter`，并实例化生成器 `net_G_img`（以 `tanh` 结尾）和判别器 `net_D_img`：

```{.python .input #gan-garments-from-noise-1}
%%tab pytorch
torch.manual_seed(0)
fmnist = d2l.FashionMNIST()
# All 60,000 training images as rows of 784 pixels in [-1, 1]
images = fmnist.train.data.reshape(-1, 784).float() / 127.5 - 1
image_iter = d2l.load_array((images,), batch_size=64)
leaky = nn.LeakyReLU(0.2)
net_G_img = nn.Sequential(make_mlp([100, 256, 512, 784], leaky), nn.Tanh())
net_D_img = make_mlp([784, 512, 256, 1], leaky)
```

```{.python .input #gan-garments-from-noise-1}
%%tab jax
fmnist = d2l.FashionMNIST()
# All 60,000 training images as rows of 784 pixels in [-1, 1]
images = fmnist.train[0].reshape(-1, 784).astype(np.float32) / 127.5 - 1
image_iter = d2l.ArrayLoader((images,), batch_size=64, shuffle=True,
                             key=jax.random.key(3))
rngs = nnx.Rngs(0)
leaky = lambda x: nnx.leaky_relu(x, 0.2)
net_G_img = nnx.Sequential(make_mlp([100, 256, 512, 784], leaky, rngs=rngs),
                           jnp.tanh)
net_D_img = make_mlp([784, 512, 256, 1], leaky, rngs=rngs)
```

两个网络都以学习率（learning rate）$2 \times 10^{-4}$、批量大小 64 训练 20 轮（约 $18{,}750$ 步）。

```{.python .input #gan-garments-from-noise-2}
%%tab pytorch, jax
history_img = train_gan(net_D_img, net_G_img, image_iter, num_epochs=20,
                        latent_dim=100, lr_D=2e-4, lr_G=2e-4, seed=1)
print(f'last epoch: critic loss {history_img[-1, 0]:.2f}, '
      f'generator loss {history_img[-1, 1]:.2f}')
```

训练之后，我们从 $\mathcal{N}(0, I_{100})$ 抽取 30 个潜在向量，送进 `net_G_img`，再把输出重排成 $28 \times 28$ 的图像，查看生成的衣物：

```{.python .input #gan-garments-from-noise-3}
%%tab pytorch
with torch.no_grad():
    fake_img = net_G_img(torch.randn(30, 100))
d2l.show_images(fake_img.reshape(30, 28, 28), 2, 15, scale=0.9, cmap='gray');
```

```{.python .input #gan-garments-from-noise-3}
%%tab jax
fake_img = net_G_img(jax.random.normal(jax.random.key(2), (30, 100)))
d2l.show_images(fake_img.reshape(30, 28, 28), 2, 15, scale=0.9, cmap='gray');
```

我们也把 `history_img` 里逐轮的评论家损失和生成器损失对着参考水平 $2\log 2$ 与 $\log 2$ 画出来：

```{.python .input #gan-garments-from-noise-4}
%%tab pytorch, jax
epochs = list(range(1, len(history_img) + 1))
fig, axes = d2l.plt.subplots(1, 2, figsize=(9, 3), sharex=True)
for ax, loss, ref, name, ref_name, fmt in zip(
        axes, history_img.T, (2 * math.log(2), math.log(2)),
        ('critic', 'generator'), ('2 log 2', 'log 2'), ('C0-', 'C1--')):
    d2l.plot(epochs, [loss, [ref] * len(epochs)], 'epoch', f'{name} loss',
             legend=[name, ref_name], fmts=(fmt, 'k:'), axes=ax)
fig.tight_layout()
```

生成的图像能看出认得出来的衣物轮廓（衬衫、裤子、鞋、包），不过因为 MLP 缺少卷积（convolution）的空间归纳偏置（inductive bias），像素噪声呈颗粒状。请注意，即便经过 20 轮，判别器损失（约 $1.05$）仍低于均衡值 $2\log 2 \approx 1.39$，生成器损失（约 $1.4$）仍高于 $\log 2 \approx 0.69$。与二维高斯设定不同，图像上单看损失曲线，既分不清生成不完善与判别器过拟合（overfitting）（练习 :exref:`ex_gan-finite-sample-critic`），也看不出各类衣物是否被同等覆盖（练习 :exref:`ex_gan-class-coverage`）。

## 小结

生成对抗网络把一个没有显式似然的隐式生成器 $x' = G(z)$ 与一个判别器（或评论家）$D$ 配在一起训练，$D$ 把真实数据 $x \sim p$ 与生成样本 $x' \sim q$ 分开。在二元对数损失下，最优判别器的 logit 恢复对数密度比 $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$，最优价值函数化为 $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$，其中 $\mathrm{JS}(p, q) = I(x; y) \in [0, \log 2]$ 是来自 $m = (p + q)/2$ 的样本与其来源标签之间的互信息。当生成样本被自信拒绝（$D(x') \ll 0$）时，字面极小极大的生成器权重 $w_{\textrm{sat}}(x') = \sigma(D(x'))$ 指数地消失，而非饱和生成器损失 $-\mathbb{E}[\log \sigma(D(G(z)))]$ 保持接近单位的权重 $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$。对着最优判别器，非饱和损失下降 $2\,D_{\textrm{KL}}(m \,\|\, p)$：它对支撑之外的样本惩罚很重，对丢掉的模式只给有界的惩罚。

## 练习

1. **超额损失与加性常数。** 设 $\eta = p / (p + q)$，并设 $D_{\textrm{b}}(a \,\|\, u)$ 是参数为 $a$ 与 $u$ 的 Bernoulli 分布之间的 KL 散度。
    1. 证明每一个评论家都满足 $V(D^\star) - V(D) = 2\, \mathbb{E}_{m}\big[D_{\textrm{b}}(\eta \,\|\, \sigma(D))\big]$，因此在 $m$-零测集之外，$D^\star$ 是 :eqref:`eq_gan_V` 的唯一最大化元。
    1. 由此得出，对每一个常数 $b \neq 0$，都有 $V(D^\star + b) < V(D^\star)$。
    1. 对 $b$ 展开到二阶，证明

       $$V(D^\star + b) - V(D^\star) = -\frac{b^2}{2} \int \frac{p q}{p + q}\, dx + O(b^3),$$

       系数落在 $[0, \tfrac12]$ 里。当 $p$ 与 $q$ 近乎不相交时，有限样本把 $D$ 的加性常数钉得多紧？
   :exlabel:`ex_gan-log-loss-game-identifies`

1. **测度为零的支撑。**
    1. 生成器 $G(z) = z v + \mu_q$ 的潜变量 $z \in \mathbb{R}$ 是一维的，它的样本落在 $\mathbb{R}^2$ 的一条直线上。证明：对每一个 $v$ 与 $\mu_q$，相对二维高斯数据分布 $p = \mathcal{N}(\mu_p, A^\top A)$ 都有 $\mathrm{JS}(p, q) = \log 2$。
    1. 证明：对 $1{,}000$ 个训练点的经验分布 $\hat p$，以及每一个连续密度 $q$（包括 $q = p$），都有 $\mathrm{JS}(\hat p, q) = \log 2$。
    1. 对一个 $\kappa$-Lipschitz 的评论家 $D$，用 Kantorovich--Rubinstein 对偶（:numref:`sec_mdl-optimal-transport`）证明：在 :eqref:`eq_gan_V` 里用 $\hat p$ 替换 $p$，至多把 $V(D)$ 改变 $\kappa\, W_1(\hat p, p)$。为什么限制 Lipschitz 常数，能使在经验样本上的训练变得有信息？
   :exlabel:`ex_gan-measure-zero-supports`

1. [code] **会饱和的评论家激活。** ● 把 `make_nets` 里的泄漏 ReLU 换成 $\tanh$ 单元，隐藏宽度取 5 和 3。
    1. 把 :numref:`subsec_gan_saturation` 的非饱和那一支重跑五个随机种子，记录最终的 $D_{\textrm{KL}}(q \,\|\, p)$ 和评论家损失。
    1. 对一次停住的运行，检查隐藏激活，以及在真实样本和生成样本处的 $\|\nabla_x D(x)\|$。为什么让评论家的隐藏单元饱和，会阻止非饱和生成器损失恢复？
    1. 收敛的生成器（$q = p$）和常数评论家（$D(x) = 0$）都给出评论家损失 $2\log 2$。本节的哪一项诊断能把二者分开？
   :exlabel:`ex_gan-dead-critic`

1. [code] **Fashion-MNIST 生成器的类别覆盖。** ●
    1. 在 Fashion-MNIST 上训练 LeNet（:numref:`sec_lenet`），对 `net_G_img` 的 $1{,}000$ 个样本分类，并把预测的类别直方图与均匀的数据分布比较。
    1. 对训练了 5 轮和 40 轮的生成器重复。更长的训练是否让类别分布更均匀？
    1. 当有些生成图像模糊或含糊时，强制分进 10 个类会怎样偏置直方图？把你的发现与模式丢弃联系起来（:numref:`subsec_gan_mode_dropping`）。
   :exlabel:`ex_gan-class-coverage`

1. **生成器权重与它们的散度。** ●● 固定评论家 $D$ 时，生成器损失 $\mathbb{E}_z[g(D(G(z)))]$ 的梯度是 $-\mathbb{E}_z[w(D)\, \nabla_\theta D(G(z))]$，其中 $w = -g'$。假设 $D$ 停在当前生成器 $q_{\theta_0}$ 的最优对数密度比 $\lambda = \log(p / q_{\theta_0})$，并记 $\rho = e^D = p / q_{\theta_0}$。
    1. 用 $\int \nabla_\theta q_\theta = 0$，证明无权损失 $\mathbb{E}_z[-D(G(z))]$（$w = 1$）在 $\theta = \theta_0$ 处的梯度是 $\nabla_\theta D_{\textrm{KL}}(q_\theta \,\|\, p)$。
    1. 对 $f$-散度 $D_f(p \,\|\, q_\theta) = \mathbb{E}_{q_\theta}[f(p/q_\theta)]$（:numref:`sec_mdl-f-divergences`），证明 $\nabla_\theta D_f\big|_{\theta_0} = -\mathbb{E}_z\big[\rho^2 f''(\rho)\, \nabla_\theta D(G(z))\big]$，因此权重函数 $w$ 对应满足 $\rho^2 f''(\rho) = w(\log \rho)$ 的那个 $f$-散度。
    1. 认出 $w_{\textrm{sat}}$、$w = 1$、$w(t) = e^t$ :cite:`Goodfellow.2016` 以及 $w_{\textrm{ns}}$ 所对应的散度（:citet:`Arjovsky.Bottou.2017` 的定理 2.5）。
    1. 用 :eqref:`eq_gan_ns_divergence` 计算 $p$ 有 $K$ 个等权不相交模式、而 $q$ 只覆盖其中一个时的 $2\,D_{\textrm{KL}}(m \,\|\, p)$，并把它随 $K$ 的增长与 $D_{\textrm{KL}}(q \,\|\, p) = \log K$ 比较。

   *改编自 Stefano Ermon 与 Aditya Grover 的 [CS236: Deep Generative Models](https://cs236.stanford.edu)。*
   :exlabel:`ex_gan-generator-weight-divergences`

1. [extended] **有限样本与评论家容量。** ●● 当样本量以 $\tilde O(1/\epsilon^2)$ 的因子超过评论家参数个数时，经验的评论家值集中在总体值的 $\epsilon$ 之内 :cite:`Arora.Ge.Liang.ea.2017`。把生成器固定为真实数据分布（$G(z) = z A + \mu_p$，于是 $q = p$）。
    1. 在来自 $p$ 的 $n \in \{100, 1000, 10000\}$ 个固定训练点上，训练宽度为 4、16、128 和 $1{,}024$ 的两隐藏层评论家（Adam，学习率 $10^{-3}$，批量大小 256，共 $4{,}000$ 步）。把训练损失与在新抽样上的总体损失之间的泛化差距，对参数个数作图。
    1. :numref:`subsec_gan_fashion_mnist` 里的 Fashion-MNIST 评论家约有 $530{,}000$ 个参数，在 $60{,}000$ 张图像上训练。用 Fashion-MNIST 测试集设计并运行一次检验，看它低于 $2\log 2$ 的损失反映的是对训练集的记忆，还是 $p$ 与 $q$ 之间真实的差异。
   :exlabel:`ex_gan-finite-sample-critic`

[讨论](https://d2l.discourse.group/t/36808)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §16.1]{.kicker}

生成对抗网络：双人极小极大博弈<br>**隐式生成器 · 二元对数损失评论家 · 最优对数密度比 · Jensen--Shannon 饱和 · 非饱和损失与模式丢弃**
:::
:::

::: {.slide title="隐式生成器，以及为什么似然会误导（Implicit Generators and Why Likelihood Misleads）"}
[动机]{.kicker}

最大似然估计要求在每一个训练观测上计算 $\log q_\theta(x)$，而**隐式生成器**直接用抽样程序 $x' = G_\theta(z)$、$z \sim \mathcal{N}(0, I_{d_z})$ 定义一个分布：

::: {.cols .vc}
::: {.col}
- **奇异支撑（$d_z \ll d_x$）：** 把 $d_z = 100$ 个高斯数映到 $d_x = 784$ 个 Fashion-MNIST 像素上，使 $q_\theta$ 集中在 $\mathbb{R}^{784}$ 上没有密度的 $100$ 维流形上（也没有易于处理的雅可比行列式）。
- **高似然 $\neq$ 真实样本（Theis et al., 2016）：** 混合 $\tilde{p}(x) = 0.01\,p_{\textrm{data}}(x) + 0.99\,p_{\textrm{noise}}(x)$ 满足 $\log \tilde{p}(x) \ge \log p_{\textrm{data}}(x) - \log 100$，比真实分布至多低 **$4.6$ 奈特**，同时产生 **$99\%$ 的噪声**。
:::

::: {.col .fig}
@!gan-garments-from-noise-3
:::
:::
:::

::: {.slide title="经由二元分类器的两样本比较（Two-Sample Comparison via a Binary Classifier）"}
[极小极大架构]{.kicker}

正如域分类器检测训练输入与测试输入之间的协变量偏移，GAN 训练一个二元的**判别器（评论家）** $D: \mathcal{X} \to \mathbb{R}$，把真实数据与生成样本分开：

::: {.cols .vc}
::: {.col}
- **等权混合的规程：** 抽取来源标签 $y \sim \textrm{Bernoulli}(\frac{1}{2})$。若 $y = 1$，抽样 $x \sim p$（真实数据）；若 $y = 0$，抽样 $x' = G(z) \sim q$（生成器）。合并后的样本服从 $m(x) = \frac{1}{2}(p(x) + q(x))$。
- **真实度 logit $D(x)$：** 逻辑斯谛 sigmoid $\sigma(t) = 1/(1 + e^{-t})$ 把不受约束的评论家分数 $D(x)$ 映成后验 $P(y = 1 \mid x)$ 的估计。
- **交替更新：** $D$ 更新权重，以分类真实与假的小批量；$G$ 用穿过 $D$ 反向传播的梯度更新自己的权重。
:::

::: {.col .fig}
![](../img/mdl-gan-architecture.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="二元对数损失的极小极大目标（The Binary Log-Loss Minimax Objective）"}
[表述]{.kicker}

::: {.cols .vc}
::: {.col}
$$V(D) = \mathbb{E}_{x \sim p}\big[\log \sigma(D(x))\big] + \mathbb{E}_{x' \sim q}\big[\log \sigma(-D(x'))\big]$$

- **判别器（$\max_D V(D)$）：** 在真实数据 $x \sim p$ 上把 $D(x)$ 推向正，在生成样本 $x' \sim q$ 上把 $D(x')$ 推向负。
- **生成器（$\min_G \max_D V(D)$）：** 让 $x' = G(z)$ 沿 $D$ 上坡移动，使生成抽样与真实数据无法区分。
- **随机猜测的基线（$D = 0$）：** 处处预测 $\sigma(0) = \frac{1}{2}$，给出 $V(0) = -2\log 2 \approx -1.386$。
:::

::: {.col .fig}
@fig:ch16-gan-bce-game
:::
:::
:::

::: {.slide title="推导最优评论家：对数密度比（Deriving the Optimal Critic: Log Density Ratio）"}
[逐点最优]{.kicker}

::: {.cols .vc}
::: {.col}
$$\sigma\big(D^\star(x)\big) = \frac{p(x)}{p(x) + q(x)}, \qquad D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$$

- **逐点解开：** 令 $u = \sigma(D(x)) \in (0, 1)$，最大化 $p(x)\log u + q(x)\log(1 - u)$ 得到 $\frac{p(x)}{u} = \frac{q(x)}{1 - u}$。
- **精确的对数密度比：** 对逻辑斯谛 sigmoid 取逆，恢复 $D^\star(x) = \log(p(x)/q(x)) = \lambda(x)$。
- **被钉住的零阈值：** $D^\star(x) > 0 \iff p(x) > q(x)$，并且处处 $D^\star(x) = 0$ 当且仅当 $q = p$。
:::

::: {.col .fig}
@fig:ch16-gan-pointwise-opt
:::
:::
:::

::: {.slide title="算例：两个高斯的最优评论家（Worked Example: Optimal Critic for Two Gaussians）"}
[解析直觉]{.kicker}

::: {.cols .vc}
::: {.col}
$$D^\star(x) = -\frac{x^2}{2} + \frac{(x - \mu)^2}{2} = \mu\!\left(\frac{\mu}{2} - x\right)$$

- **等方差平移（$p = \mathcal{N}(0, 1)$，$q = \mathcal{N}(\mu, 1)$）：** 二次项 $x^2/2$ 抵消，留下一个在中点 $x = \mu/2$ 变号的**仿射**评论家。
- **协方差不等（$\Sigma_p \neq \Sigma_q$）：** 对数密度比保留二次项 $-\frac{1}{2}x^\top(\Sigma_p^{-1} - \Sigma_q^{-1})x$，需要一个**非线性**神经网络（例如泄漏 ReLU 的 MLP）。
:::

::: {.col .fig}
@fig:ch16-gan-gaussian-ratio
:::
:::
:::

::: {.slide title="极小极大值与 Jensen--Shannon 散度（Minimax Value and the Jensen–Shannon Divergence）"}
[总体目标]{.kicker}

::: {.cols .vc}
::: {.col}
$$\max_D V(D) = D_{\textrm{KL}}(p \,\|\, m) + D_{\textrm{KL}}(q \,\|\, m) - 2\log 2 = 2\,\mathrm{JS}(p, q) - 2\log 2$$

- **代入 $\sigma(D^\star) = \frac{p}{2m}$：** 混合为 $m = \frac{1}{2}(p + q)$ 时，最优价值函数化为 **Jensen--Shannon 散度** $\mathrm{JS}(p, q)$。
- **唯一的全局均衡（$q = p$）：** 因为 $\mathrm{JS}(p, q) \ge 0$，等号当且仅当 $q = p$，最小化 $\max_D V(D)$ 在值 $-2\log 2$ 处唯一地恢复 $q = p$。
:::

::: {.col .fig}
@fig:ch16-gan-js-mixture
:::
:::
:::

::: {.slide title="信息论观点与 JS 饱和（Information-Theoretic View and JS Saturation）"}
[支撑集不相交的隐患]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathrm{JS}(p, q) = H(m) - \frac{H(p) + H(q)}{2} = I(x; y) \in [0, \log 2]$$

- **互信息恒等式：** $\mathrm{JS}(p, q)$ 等于抽样 $x \sim m$ 与它的二元来源标签 $y \in \{0, 1\}$ 之间的互信息 $I(x; y)$。
- **为什么 $\mathrm{JS}$ 在高维饱和：** 当 $p$ 与 $q$ 落在不相交的低维流形上时，每一个样本都确定地暴露自己的标签 $y$，把 $\mathrm{JS}(p, q)$ 冻在 $\log 2 \approx 0.6931$ 奈特，斜率为零。
:::

::: {.col .fig}
@fig:ch16-gan-js-saturation
:::
:::
:::

::: {.slide title="饱和与非饱和的生成器梯度（Saturating vs. Non-Saturating Generator Gradients）"}
[梯度重缩放]{.kicker}

实践中，生成器对着固定的评论家 $D$ 走一步梯度。两种生成器损失都把每个样本 $x' = G_\theta(z)$ 沿同一个空间方向 $\nabla_\theta D(G_\theta(z))$ 推，差别只在标量权重：

::: {.cols .vc}
::: {.col}
- **饱和的极小极大损失**（$\min_\theta \mathbb{E}_z[\log \sigma(-D(x'))]$）：
  $$\nabla_\theta \mathcal{L}_{\textrm{sat}} = -\mathbb{E}_z\Big[\underbrace{\sigma(D(x'))}_{w_{\textrm{sat}}(x')}\,\nabla_\theta D(G_\theta(z))\Big]$$
  当 $D$ 拒绝 $x'$（$D(x') \ll 0$）时，$w_{\textrm{sat}}(x') \approx e^{D(x')} \to 0$。
- **非饱和损失**（$\min_\theta -\mathbb{E}_z[\log \sigma(D(x'))]$）：
  $$\nabla_\theta \mathcal{L}_{\textrm{ns}} = -\mathbb{E}_z\Big[\underbrace{\sigma(-D(x'))}_{w_{\textrm{ns}}(x')}\,\nabla_\theta D(G_\theta(z))\Big]$$
  对被拒绝的样本，$w_{\textrm{ns}}(x') \to 1$（$w_{\textrm{ns}}/w_{\textrm{sat}} = e^{-D(x')}$，在 $D = -3$ 处多给 $20$ 倍权重，在 $D = -5$ 处多给 $148$ 倍）。
:::

::: {.col .fig}
![](../img/mdl-gan-weights.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="非饱和损失的有效散度（Effective Divergence of the Non-Saturating Loss）"}
[软化的反向 KL]{.kicker}

::: {.cols .vc}
::: {.col}
$$D_{\textrm{KL}}(q \,\|\, p) - 2\,\mathrm{JS}(p, q) = 2\,D_{\textrm{KL}}(m \,\|\, p)$$

- **包络定理恒等式：** 在 $D = \lambda = \log(p/q)$ 处用 $-\log\sigma(D) = -D - \log\sigma(-D)$，非饱和生成器损失下降的是**软化的反向 KL** $2\,D_{\textrm{KL}}(m \,\|\, p)$。
- **不对称的惩罚：** 虚假样本（$p = 0$ 处 $q > 0$）付出**无穷**代价（$m\log(m/0) = \infty$），而丢掉的数据模式（$p > 0$ 处 $q = 0$）只贡献有限的被积项 $\tfrac{p}{2}\log\tfrac{1}{2}$，因此丢掉两个模式中的一个只花费约 $0.26$ 奈特。
:::

::: {.col .fig}
@fig:ch16-gan-soft-rev-kl
:::
:::
:::

::: {.slide title="模式丢弃：为什么丢掉一半数据很便宜（Mode Dropping: Why Losing Half the Data Is Cheap）"}
[失效模式分析]{.kicker}

::: {.cols .vc}
::: {.col}
- **丢掉两个等权模式中的一个（模式 1 上 $q = 2p$，模式 2 上 $q = 0$）：**
  - 最大似然 $D_{\textrm{KL}}(p \,\|\, q) = \infty$ 严格禁止丢掉一个模式。
  - 非饱和 GAN 丢掉一半数据集只收取 $2\,D_{\textrm{KL}}(m \,\|\, p) \approx 0.262$ 奈特（以及 $\mathrm{JS} \approx 0.216$ 奈特）。
- **局部恢复梯度为零：** 在被覆盖的模式上，$D^\star(x) = \log(p/2p) = -\log 2$ 在 $\operatorname{supp}(q)$ 上是常数，因此 $\nabla_x D^\star(G(z)) = \mathbf{0}$，对缺失的模式没有任何拉力。
:::

::: {.col .fig .big}
@fig:ch16-gan-mode-drop
:::
:::
:::

::: {.slide title="实现交替的评论家步与生成器步（Implementing Alternating Critic and Generator Steps）" layout="tight"}
[框架实现]{.kicker}

`update_D` 把生成样本分离出去，使梯度不流入 `net_G`；`update_G` 则在 `net_D` 的半步之后重新计算评论家分数，并以目标标签 $1$ 最小化非饱和交叉熵：

@gan-the-update-rules-1

:::

::: {.slide title="实现交替的评论家步与生成器步（续）（Implementing Alternating Critic and Generator Steps (cont.)）" layout="tight"}
[框架实现]{.kicker}

@gan-the-update-rules-2

:::

::: {.slide title="交替的 GAN 训练循环（The Alternating GAN Training Loop）" only="pytorch"}
[训练基础设施]{.kicker}

`train_gan` 在各个小批量上交替 `update_D` 与 `step_G`，使用动量降到 $\beta_1 = 0.5$ 的 Adam（Radford et al., 2015），使一阶矩估计能很快适应不断变化的对手：

@-gan-training-1[1-15]
:::

::: {.slide title="交替的 GAN 训练循环（续）（The Alternating GAN Training Loop (cont.)）" only="pytorch"}
[训练基础设施]{.kicker}

每一个小批量都抽取新的潜变量，走一步评论家、一步生成器，并在设备上把损失加起来：

@gan-training-1[16-]
:::

::: {.slide title="交替的 GAN 训练循环（The Alternating GAN Training Loop）" only="jax"}
[训练基础设施]{.kicker}

`train_gan` 在各个小批量上交替 `update_D` 与 `step_G`，使用动量降到 $\beta_1 = 0.5$ 的 Adam（Radford et al., 2015），使一阶矩估计能很快适应不断变化的对手：

@-gan-training-1[1-14]
:::

::: {.slide title="交替的 GAN 训练循环（续）（The Alternating GAN Training Loop (cont.)）" only="jax"}
[训练基础设施]{.kicker}

每一个小批量都抽取新的潜变量，走一步评论家、一步生成器，并在设备上把损失加起来：

@gan-training-1[15-]
:::

::: {.slide title="基准 1：二维倾斜高斯上的线性生成器（Benchmark 1: Linear Generator on a 2D Tilted Gaussian）"}
[闭式核验]{.kicker}

为了定量检验理论预测，我们从 $x = zA + b$（$z \sim \mathcal{N}(0, I_2)$）生成 $1{,}000$ 个点，使 $p = \mathcal{N}(b, A^\top A)$，并训练单层线性层 $G(z) = zA_q + \mu_q$：

::: {.cols .vc}
::: {.col}
- **精确闭式的高斯 $q$：** 因为 $G$ 是线性的，$q = \mathcal{N}(\mu_q, A_q^\top A_q)$ 在每一步训练都有精确的均值和协方差——尽管训练从不计算 $q(x)$。
- **需要非线性评论家：** 因为 $\Sigma_p \neq \Sigma_q$，真实的对数密度比 $\lambda(x) = \log(p(x)/q(x))$ 对 $x$ 是二次的，需要一个三层泄漏 ReLU 的 MLP 评论家（$2 \to 16 \to 16 \to 1$，斜率 $0.2$）。
:::

::: {.col .fig}
@gan-data-and-models-2
:::
:::
:::

::: {.slide title="在二维高斯上收敛到均衡（Convergence to Equilibrium on the 2D Gaussian）"}
[实验核验]{.kicker}

以批量大小 $8$ 训练 $20$ 轮（`lr_D = 0.05`，`lr_G = 0.005`，使评论家跟上自己的最优响应），两种损失都在 $10$ 轮内到达理论均衡值：

::: {.cols .vc}
::: {.col}
- **均衡损失水平：** 评论家损失 $-V(D)$ 升到 $2\log 2 \approx 1.386$（随机猜测），生成器损失落到 $\log 2 \approx 0.693$。
- **用奈特度量的精确拟合：** 计算闭式的多元高斯 KL 散度，确认 $D_{\textrm{KL}}(q \,\|\, p)$ 从初始化时的 $7.5\text{--}7.9$ 奈特降到 $0.02\text{--}0.06$ 奈特：

@!gan-quantifying-the-fit
:::

::: {.col .fig}
@!gan-training-3
:::
:::
:::

::: {.slide title="训练出的评论家是否恢复了 log(p/q)？（Does the Trained Critic Recover log(p/q)?）"}
[核对密度比]{.kicker}

把一个扰动过的生成器 $q$ 冻住（$D_{\textrm{KL}}(q \,\|\, p) \approx 3.4$ 奈特），再对着它训练一个新的泄漏 ReLU 评论家 $2{,}000$ 步，检验 $D(x)$ 是否恢复解析的对数密度比 $\lambda(x) = \log(p(x)/q(x))$：

::: {.cols .vc}
::: {.col}
- **样本重叠处精度很高：** 在 $200$ 个真实点和 $200$ 个生成点上，$D(x)$ 跟踪 $\lambda(x)$ 的相关约 $0.98$，解释方差 $R^2 > 0.90$：

@!gan-verifying-the-optimal-critic-2

- **为什么极负的尾部变平（$\lambda \ll 0$）：** 分段线性的泄漏 ReLU 网络在尾部做的是线性外推而不是二次外推；一旦 $D(x') \ll 0$，评论家的对数损失梯度 $\sigma(D(x')) \approx e^{D(x')}$ 就消失了。
:::

::: {.col .fig}
@!gan-the-learned-density-ratio-1
:::
:::
:::

::: {.slide title="从远处出发的饱和与非饱和损失（Saturating vs. Non-Saturating Loss from a Far Start）"}
[受控消融]{.kicker}

把生成器的初始偏移移动 $(-6, 6)$，使 $q$ 离数据大约 $8$ 个单位（$D_{\textrm{KL}}(q \,\|\, p) \approx 345$ 奈特）。每种目标在相同小批量下跑三个种子，把生成器权重的效应孤立出来：

::: {.cols .vc}
::: {.col}
@!gan-saturating-versus-non-saturating-training-1

- 到第 $2$ 轮，两个评论家都轻易把远处的点云分开（$D(x') \ll 0$，评论家损失 $\approx 0$）。
- **饱和生成器（$w_{\textrm{sat}} = \sigma(D(x')) \approx 0$）：** 在起点附近完全停住（20 轮后仍有 $335\text{--}340$ 奈特）。
- **非饱和生成器（$w_{\textrm{ns}} = \sigma(-D(x')) \approx 1$）：** 保住泄漏 ReLU 评论家的空间斜率 $\nabla_x D(x')$，收敛到百分之几奈特之内。
:::

::: {.col .fig}
@!gan-saturating-and-non-saturating-losses-compared-1
:::
:::
:::

::: {.slide title="放大尺度：Fashion-MNIST 图像上的 MLP GAN（Scaling Up: MLP GAN on Fashion-MNIST Images）"}
[高维合成]{.kicker}

在 $60{,}000$ 张 Fashion-MNIST 图像上（$28 \times 28 = 784$ 个像素，缩放到 $[-1, 1]$），我们训练泄漏 ReLU 的 MLP（$G$：$100 \to 256 \to 512 \to 784$，带 $\tanh$；$D$：$784 \to 512 \to 256 \to 1$）共 $20$ 轮（Adam，$\text{lr} = 2 \times 10^{-4}$，$\beta_1 = 0.5$，批量大小 $64$）：

::: {.cols .vc}
::: {.col}
- **视觉质量：** MLP 生成器抓住了认得出来的衣物轮廓（裤子、衬衫、鞋、包），不过因为全连接层忽略二维空间局部性，像素纹理呈颗粒状。
- **离均衡的差距持续存在：** $20$ 轮之后，评论家损失（约 $1.05$）仍低于 $2\log 2 \approx 1.39$，生成器损失（约 $1.4$）仍高于 $\log 2 \approx 0.69$。
- **诊断上的含糊：** 没有闭式密度时，单看损失曲线分不清生成不完善、评论家记忆，还是丢掉了衣物类别。
:::

::: {.col .fig}
@!gan-garments-from-noise-4
:::
:::
:::

::: {.slide title="概念检查：最优评论家与梯度权重（Concept Check: Optimal Critics and Gradient Weights）"}
[检查你的理解]{.kicker}

检验你对经典极小极大 GAN 分析的理解：

1. **梯度权重比：** 一个生成样本得到判别器 logit $D(x') = -5$。它在非饱和损失下的逐样本梯度权重，比饱和极小极大损失大多少倍？
2. **读一个处于均衡的评论家损失：** 一次训练结束时，判别器损失读数是 $2\log 2 \approx 1.386$。这能否证明生成器分布 $q$ 与数据分布 $p$ 相符？
3. **会饱和的评论家隐藏单元：** 在远处出发的高斯问题上，若把评论家的泄漏 ReLU 换成 $\tanh$ 单元，为什么连非饱和生成器也会停住？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 权重比是 $\frac{w_{\textrm{ns}}(x')}{w_{\textrm{sat}}(x')} = \frac{\sigma(-D(x'))}{\sigma(D(x'))}$ $= e^{-D(x')} = e^5 \approx \mathbf{148.4\times}$（在 $D(x') = -3$ 处 $e^3 \approx 20.1\times$）。
2. **不能。** 任何一个常数零评论家 $D(x) = 0$（例如训练不足、已死、或被重罚的评论家）都得到损失 $2\log 2$，无论 $q$ 离 $p$ 多远。必须直接看样本或特征距离。
3. 非饱和权重 $w_{\textrm{ns}}(x') = \sigma(-D(x')) \approx 1$ 只重缩放空间梯度 $\nabla_\theta D(G_\theta(z))$。若评论家内部的 $\tanh$ 隐藏单元饱和在 $\pm 1$，则 $\nabla_x D(x') \approx \mathbf{0}$，于是 $1 \times \mathbf{0} = \mathbf{0}$。
:::
:::

::: {.slide title="小结：经典的极小极大 GAN 框架（Summary: The Classic Minimax GAN Framework）"}
[要点]{.kicker}

| 概念 / 组件 | 数学表达式 | 均衡 / 范围 | 实际作用与陷阱 |
| :--- | :--- | :--- | :--- |
| **极小极大价值函数** | $V(D) = \mathbb{E}_p[\log\sigma(D(x))] + \mathbb{E}_q[\log\sigma(-D(x'))]$ | $V(D^\star) = -2\log 2 \approx -1.386$ | 等权真实/假抽样上的二元交叉熵 |
| **最优评论家 logit** | $D^\star(x) = \log \frac{p(x)}{q(x)} = \lambda(x)$ | $D^\star(x) = 0 \iff q(x) = p(x)$ | 只从样本估计对数密度比 |
| **总体散度** | $\max_D V(D) = 2\,\mathrm{JS}(p, q) - 2\log 2$ | $\mathrm{JS}(p, q) = I(x; y) \in [0, \log 2]$ | 支撑不相交时饱和在 $\log 2$ |
| **饱和的 $G$ 权重** | $w_{\textrm{sat}}(x') = \sigma(D(x'))$ | $D = 0$ 处 $w_{\textrm{sat}} = \frac{1}{2}$ | $D(x') \ll 0$ 时按 $e^{D(x')} \to 0$ 衰减；远离数据时停住 |
| **非饱和的 $G$ 损失** | $-\mathbb{E}_z[\log\sigma(D(G(z)))]$, $\;w_{\textrm{ns}}(x') = \sigma(-D(x'))$ | 在 $D^\star$ 处下降 $2\,D_{\textrm{KL}}(m \,\|\, p)$ | $D(x') \ll 0$ 时保持单位权重；实践中的标准做法 |
| **模式丢弃** | $q$ 只覆盖 $p$ 的一部分模式 | 丢掉一半 $p$ 只花费约 $0.26$ 奈特 | 被覆盖模式上 $\nabla_x D^\star = \mathbf{0}$，对缺失模式没有拉力 |
:::
