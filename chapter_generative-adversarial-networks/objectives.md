# 对抗目标与散度（Adversarial Objectives and Divergences）
:label:`sec_gan_objectives`

大多数 GAN 实现都提供若干可以互换的训练目标：非饱和（non-saturating）逻辑斯谛损失（logistic loss）、最小二乘（least squares）（LSGAN）、合页损失（hinge loss），以及 Wasserstein 损失。:numref:`sec_basic_gan` 分析了逻辑斯谛目标，表明它的最优判别器（discriminator）恢复对数密度比（log density ratio）$\lambda(x) = \log(p(x)/q(x))$，而它的极小极大（minimax）值就是 Jensen--Shannon 散度（divergence）——一旦 $p$ 与 $q$ 的支撑（support）不再重叠，这个量就会饱和。其他目标度量的是哪些散度？当生成样本（sample）离数据很远时，消失的梯度（gradient）来自损失函数（loss function）、评论家（critic）的架构，还是底层的散度？

这一族里的每一个目标，改的要么是施加在评论家输出上的打分函数，要么是评论家在其上优化的函数类 $\mathcal{T}$。不受约束的评论家配上分类损失，计算的是 $f$-散度（$f$-divergence），它只依赖于逐点的密度比（density ratio）$p(x)/q(x)$。若把评论家限制在一个带线性收益（payoff）的光滑函数类里，得到的则是*积分概率度量*（integral probability metric, IPM），例如最大均值差异（Maximum Mean Discrepancy, MMD）和 Wasserstein-1 距离（$W_1$）；即便支撑集不相交，它们对空间距离仍然敏感。下面我们推导这两族，并在分开的一维高斯和二维高斯混合上比较它们的行为。

```{.python .input #objectives-setup}
%%tab jax
# Deterministic GPU kernels; JAX reads XLA_FLAGS once, before the imports
import os
os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') +
                           ' --xla_gpu_deterministic_ops=true').strip()
```

```{.python .input #objectives-adversarial-objectives-and-divergences}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #objectives-adversarial-objectives-and-divergences}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #objectives-adversarial-objectives-and-divergences-1}
%%tab pytorch
from torch.nn.functional import relu, softplus
```

```{.python .input #objectives-adversarial-objectives-and-divergences-1}
%%tab jax
from jax.nn import relu, softplus
```

## 一般模板（A General Template）

在 :numref:`sec_basic_gan` 中，评论家在真实样本 $x \sim p$ 上得到 $\log \sigma(D(x))$，在生成样本 $x' \sim q$ 上得到 $\log \sigma(-D(x'))$。把这些对数似然（log-likelihood）项换成评论家类（critic class）$\mathcal{T}$ 上的一般收益函数 $\ell_p$ 与 $\ell_q$，就得到一般的对抗差异（adversarial discrepancy）：

$$
\begin{aligned}
d(p, q) &= \sup_{T \in \mathcal{T}} \Big\{ \mathbb{E}_{x \sim p}\big[\ell_p(T(x))\big] \\
&\qquad\qquad + \mathbb{E}_{x' \sim q}\big[\ell_q(T(x'))\big] \Big\}.
\end{aligned}
$$
:eqlabel:`eq_gan_template`

取 $\ell_p(t) = \log \sigma(t)$、$\ell_q(t) = \log \sigma(-t)$，且 $\mathcal{T}$ 不受约束，就恢复 $2\,\mathrm{JS}(p, q) - 2\log 2$。本节中，评论家最大化期望收益之和（等价地，最小化负收益，我们称之为评论家损失）。

:numref:`tab_gan_objective_families` 沿两根轴整理本章的目标：评论家打的是单个样本，还是真实–生成配对；评论家类 $\mathcal{T}$ 是不受约束，还是被正则化。

:按评论家输入与函数类约束给对抗目标分类。
:label:`tab_gan_objective_families`

| | 不受约束的评论家 | 受约束或带惩罚的评论家 |
|:---|:---|:---|
| **单样本评论家** | 分类损失（逻辑斯谛、最小二乘、合页）$\to$ $p/q$ 的 $f$-散度 | RKHS 球上的线性收益（MMD）或 Lipschitz 球（$W_1$）；带谱归一化（spectral normalization）的合页损失 |
| **成对评论家** | 相对配对损失（RpGAN，:numref:`sec_gan_relativistic`） | 带零中心梯度惩罚（gradient penalty）$R_1 + R_2$ 的配对损失（R3GAN，:numref:`sec_gan_convergence`，:numref:`sec_dcgan`） |

请注意，对任何固定的评论家 $T$，:eqref:`eq_gan_template` 里的期望对分布 $q$ 是线性的。一族线性泛函的上确界是凸的，因此对固定的 $p$，$d(p, q)$ 对概率测度（probability measure）$q$ 总是凸的。然而，由神经网络（neural network）$G_\theta$ 参数化的分布集合 $\{q_\theta\}$ 并不凸，所以分布空间里的凸性并不蕴涵生成器参数（parameter）$\theta$ 上的凸性（练习 :exref:`ex_objectives-convexity-parameterization`）。

## 分类损失与 $f$-散度（Classification Losses and $f$-Divergences）

### 一个二元结果的例子（A Two-Outcome Example）

考虑一个二元结果空间（正面与反面），数据分布 $p = (\tfrac34, \tfrac14)$，生成器分布 $q = (\tfrac14, \tfrac34)$，以相等的先验概率（prior probability）$\tfrac12$ 抽样。给定一个结果，它来自 $p$ 的贝叶斯后验概率（Bayes posterior）是 $\eta = p/(p + q)$，正面为 $\tfrac34$，反面为 $\tfrac14$。盲目预测（$D = 0$）不论结果如何都预测 $\tfrac12$。观察到结果之后期望损失下降多少，取决于分类损失：

- *对数损失*：最优预测 $\eta$ 达到二元熵（binary entropy）$H_b(\tfrac34) = 0.562$ 奈特（nat），盲目猜测则为 $\log 2 = 0.693$ 奈特，省下 $0.131\text{ nats} = \mathrm{JS}(p, q)$。
- *概率上的平方误差*（squared error）：预测 $\eta$ 的期望损失是 $\tfrac34 \cdot \tfrac14 = \tfrac{3}{16}$，预测 $\tfrac12$ 则为 $\tfrac14$，省下 $\tfrac{1}{16}$。
- *分数 $t$ 上的合页损失*：最优分数 $t = +1$（正面）与 $t = -1$（反面）的期望损失是 $2 \cdot \tfrac14 = \tfrac12$，而 $t = 0$ 时为 $1$，省下 $\tfrac12 = \mathrm{TV}(p, q) = \tfrac12 \sum |p - q|$。

每一种损失都依据同一个后验 $\eta$，给同一对 $(p, q)$ 派一个不同的非负散度。下面说明，每一种基于间隔（margin）的分类损失都定义一个 $f$-散度。

### 贝叶斯风险差（The Bayes-Risk Gap）

对称的分类损失把同一个间隔收益（margin payoff）$\ell$ 用在真实样本的 $D(x)$ 上，以及生成样本的 $-D(x')$ 上（$\ell_p(t) = \ell(t)$，$\ell_q(t) = \ell(-t)$）：

$$
V_\ell(D) \;=\; \mathbb{E}_{x \sim p}\big[\ell(D(x))\big] + \mathbb{E}_{x' \sim q}\big[\ell(-D(x'))\big].
$$
:eqlabel:`eq_gan_margin`

这里的带符号分数 $t$（真实数据上为 $+D(x)$，生成数据上为 $-D(x')$）就是分类的*间隔*。在每一点 $x$，$p(x)\ell(t) + q(x)\ell(-t) = 2m(x)\big[\eta(x)\ell(t) + (1 - \eta(x))\ell(-t)\big]$，其中 $m = (p+q)/2$，$\eta(x) = p(x)/(p(x)+q(x))$。后验 $\eta$ 处的最小逐点期望损失是*条件贝叶斯风险*（conditional Bayes risk）：

$$
L(\eta) \;=\; \inf_{t} \Big\{ \eta \, \big({-\ell(t)}\big) + (1 - \eta)\, \big({-\ell(-t)}\big) \Big\}.
$$
:eqlabel:`eq_gan_bayes_risk`

作为 $\eta$ 的仿射函数的下确界，$L(\eta)$ 在 $[0, 1]$ 上是凹的。常数评论家（$t = 0$）达到风险 $L(\tfrac12)$。观察到 $x$ 之后风险的下降就是*贝叶斯风险差*（Bayes-risk gap）：

$$
\Delta_\ell(p, q) \;=\; L(\tfrac12) - \mathbb{E}_{x \sim m}\big[L(\eta(x))\big],
$$
:eqlabel:`eq_gan_bayes_gap`

它决定最优值 $\sup_D V_\ell(D) = 2\Delta_\ell(p, q) - 2L(\tfrac12)$。由 Jensen 不等式以及 $\mathbb{E}_m[\eta] = \tfrac12$，有 $\Delta_\ell(p, q) \geq 0$。

### 作为 $f$-散度的贝叶斯风险差（Bayes-Risk Gaps as $f$-Divergences）

回忆 :numref:`sec_mdl-f-divergences`：一个 $f$-散度是在 $q$ 下对密度比 $\rho(x) = p(x)/q(x)$ 的凸函数 $f$（$f(1) = 0$）取平均，$D_f(p \,\|\, q) = \mathbb{E}_{x \sim q}[f(\rho(x))]$。

**命题（Proposition）。** *若条件贝叶斯风险 $L$ 在 $[0, 1]$ 上有限，则*

$$
\begin{aligned}
\Delta_\ell(p, q) &= D_f(p \,\|\, q) \\
\textrm{with}\quad f(u) &= L(\tfrac12) - \frac{u+1}{2}\, L\!\left(\frac{u}{u+1}\right),
\end{aligned}
$$

*其中 $f$ 在 $[0, \infty)$ 上凸，且 $f(1) = 0$。*

**证明（Proof）。** 代入 $u = \rho = p/q$，得到 $m = q\,(u+1)/2$ 与 $\eta = u/(u+1)$，因此

$$
\mathbb{E}_{x \sim m}\big[L(\eta(x))\big] = \int q \, \frac{u+1}{2}\, L\!\left(\frac{u}{u+1}\right),
$$

再把 $L(\tfrac12) = \int q\, L(\tfrac12)$ 移进积分，得到 $\Delta_\ell(p, q) = \mathbb{E}_q[f(\rho)]$。把凹函数 $L(v) = \inf_j \{\alpha_j v + \beta_j\}$ 写成它的切线的下包络，可以看出 $(u+1)L(u/(u+1)) = \inf_j \{\alpha_j u + \beta_j(u+1)\}$ 对 $u$ 是凹的；因此 $f(u)$ 是凸的，并且 $f(1) = L(\tfrac12) - L(\tfrac12) = 0$。$\blacksquare$

于是，每一种带不受约束评论家的对称分类损失计算的都是一个 $f$-散度，它的最优评论家 $D^\star(x)$ 是对数密度比 $\lambda(x) = \log(p(x)/q(x))$ 的一个单调*连接函数*（link function）。

### 常见分类损失的散度（Divergences of Common Classification Losses）

:numref:`tab_gan_loss_divergences` 汇总四种标准分类损失、它们的条件贝叶斯风险 $L(\eta)$、贝叶斯风险差 $\Delta_\ell(p, q)$、最优评论家连接 $D^\star(\lambda)$，以及与之配套的实用生成器损失。

:不受约束评论家下的分类损失：间隔损失 $-\ell(t)$、贝叶斯风险 $L(\eta)$、贝叶斯风险差 $\Delta_\ell(p, q)$、最优评论家连接 $D^\star(\lambda)$，以及在 $D = D(x')$ 上的实用生成器损失。
:label:`tab_gan_loss_divergences`

| 损失 | 间隔损失 $-\ell(t)$ | 贝叶斯风险 $L(\eta)$ | 差 $\Delta_\ell(p,q)$ | 最优评论家连接 | 生成器损失 |
|:---|:---|:---|:---|:---|:---|
| 逻辑斯谛 | $\log(1 + e^{-t})$ | $H_b(\eta)$ | $\mathrm{JS}(p,q)$ | $\lambda$ | $-\log \sigma(D)$ |
| 最小二乘（LSGAN） | $\tfrac14 (1 - t)^2$, $t = 2D - 1$ | $\eta(1-\eta)$ | $\tfrac{1}{8}\int \frac{(p-q)^2}{p+q}$ | $\sigma(\lambda)$ | $\tfrac12 (D - 1)^2$ |
| 平方合页 | $\max(0, 1 - t)^2$ | $4\eta(1-\eta)$ | $\tfrac{1}{2}\int \frac{(p-q)^2}{p+q}$ | $\tanh(\lambda/2)$ | $-D$ |
| 合页 | $\max(0, 1 - t)$ | $2\min(\eta, 1-\eta)$ | $\mathrm{TV}(p,q)$ | $\operatorname{sign} \lambda$ | $-D$ |

在 LSGAN :cite:`Mao.Li.Xie.ea.2017` 中，评论家回归到目标 $1$（真实）和 $0$（假），在 $t = 2D - 1$ 下这对应于平方间隔损失 $\tfrac14(1 - t)^2$，计算的是 Vincze--Le Cam 散度 $\chi^2(p \,\|\, m) = \tfrac12 \int (p-q)^2/(p+q)$ 的四分之一。合页损失 :cite:`Lim.Ye.2017` 计算总变差（total variation）$\mathrm{TV}(p, q) = \tfrac12 \int |p - q|$，它的最优评论家输出 $\operatorname{sign} \lambda$（在 $\eta = \tfrac12$ 处，$[-1, 1]$ 里的任何值都最优）。平方合页损失共用合页的间隔和生成器目标 $-D(x')$，但它光滑的连接 $\tanh(\lambda/2)$ 保留了 $\lambda$ 的大小。实践中，每一种损失都使用非饱和的生成器目标（最后一列），它们共享均衡（equilibrium）$q = p$。

### Fenchel--Young 变分界（$f$-GAN）（The Fenchel–Young Variational Bound ($f$-GAN)）

因为 :eqref:`eq_gan_margin` 对 $D$ 和 $-D$ 使用同一个收益，它的贝叶斯风险满足 $L(\eta) = L(1 - \eta)$，所以每一个分类差 $\Delta_\ell(p, q)$ 对 $p$ 与 $q$ 对称，并且被 $L(\tfrac12)$ 从上界住（练习 :exref:`ex_objectives-divergences-a-loss-can-reach`）。要达到非对称或无界的 $f$-散度，例如正向 KL 散度 $D_{\textrm{KL}}(p \,\|\, q)$，需要非对称的收益 $\ell_p \neq \ell_q$。

设 $f^*(t) = \sup_u \{ut - f(u)\}$ 是凸散度函数 $f$ 的*凸共轭*（convex conjugate）。由 Fenchel--Young 不等式，对所有 $u, t$ 有 $f(u) \geq ut - f^*(t)$，当 $t = f'(u)$ 时等号成立。取 $u = \rho(x) = p(x)/q(x)$、$t = T(x)$，再在 $q$ 下取期望（用 $\mathbb{E}_q[\rho\, T] = \mathbb{E}_p[T]$），就得到 $f$-GAN 的变分下界 :cite:`Nowozin.Cseke.Tomioka.2016`（:numref:`sec_mdl-f-gan-dual`）：

$$
D_f(p \,\|\, q) \;\geq\; \mathbb{E}_{x \sim p}\big[T(x)\big] - \mathbb{E}_{x' \sim q}\big[f^*(T(x'))\big].
$$
:eqlabel:`eq_gan_fgan_bound`

这与模板 :eqref:`eq_gan_template` 在 $\ell_p(t) = t$、$\ell_q(t) = -f^*(t)$ 时相符，并且在最优评论家 $T^\star(x) = f'(\rho(x))$ 处取等（练习 :exref:`ex_objectives-variational-bound-eqref-eq`）。对正向 KL 散度，$f(u) = u \log u$ 的共轭是 $f^*(t) = e^{t-1}$，最优评论家是 $T^\star(x) = 1 + \log \rho(x) = 1 + \lambda(x)$。

### 用实验核验评论家的连接函数（Verifying Critic Link Functions Empirically）
:label:`subsec_gan_objectives_critics`

现在核验：在逻辑斯谛、最小二乘、合页和正向 KL 目标下训练的评论家，学到的分别是 $\lambda(x)$ 的理论连接函数 $\lambda$、$\sigma(\lambda)$、$\operatorname{sign} \lambda$ 和 $1 + \lambda$。我们把 $p$ 定义为三个二维高斯的均匀混合，并构造一个扰动过的三分量混合 $q$，使 $\lambda(x)$ 处处有解析式。

```{.python .input #objectives-one-testbed-four-losses-1}
%%tab pytorch, jax
#@save
mu_p = np.array([[0.0, 2.4], [-2.1, -1.2], [2.1, -1.2]])     # data
A_p = np.stack([0.7 * np.eye(2)] * 3)

mu_q = np.array([[0.2, 2.6], [-2.3, -1.0], [2.0, -1.3]])     # hand-set q
A_q = np.stack([np.diag([0.8, 0.55]), np.diag([0.5, 0.6]),
                np.array([[0.65, 0.2], [-0.1, 0.7]])])

#@save
def mixture_logpdf(x, mus, As):
    """Log density of the uniform mixture of Gaussians N(mu_k, A_k^T A_k)."""
    comps = []
    for mu, A in zip(mus, As):
        Sigma, diff = A.T @ A, x - mu
        sol = np.linalg.solve(Sigma, diff.T).T
        comps.append(-0.5 * ((diff * sol).sum(1)
                             + np.linalg.slogdet(2 * np.pi * Sigma)[1]))
    return np.logaddexp.reduce(np.stack(comps) - np.log(len(mus)), axis=0)

#@save
def sample_mixture(n, mus, As, rng):
    """n draws from the uniform mixture of Gaussians mu_k + z A_k."""
    k = rng.integers(0, len(mus), n)
    z = rng.standard_normal((n, 2))
    return np.einsum('ni,nij->nj', z, As[k]) + mus[k]
```

在固定网格上，求积给出这种形式的任意混合 $q$ 的 $\mathrm{JS}(p, q)$。本节后面，同一个函数在每一步之后给训练中的生成器打分。

```{.python .input #objectives-js-by-quadrature}
%%tab pytorch, jax
#@save
grid_1d = np.linspace(-7.0, 7.0, 281)
grid_2d = np.stack([g.ravel() for g in np.meshgrid(grid_1d, grid_1d)], axis=1)
cell_area = (grid_1d[1] - grid_1d[0]) ** 2

#@save
def js_mixtures(mus_q, As_q, mus_p=mu_p, As_p=A_p):
    """JS(p, q) between two known mixtures, p the data by default, by
    quadrature on grid_2d."""
    logp = mixture_logpdf(grid_2d, mus_p, As_p)
    logq = mixture_logpdf(grid_2d, mus_q, As_q)
    p, q = np.exp(logp), np.exp(logq)
    logm = np.log(np.maximum((p + q) / 2, 1e-300))
    return 0.5 * (p * (logp - logm) + q * (logq - logm)).sum() * cell_area

print(f'JS(p, q) for the hand-set q: {js_mixtures(mu_q, A_q):.3f} nats')
```

手设的 $q$ 离数据只有百分之几奈特，这是生成器在训练后期才会遇到的失配量级。评论家是一个小的泄漏 ReLU 网络，两个隐藏层各 64 个单元。

```{.python .input #objectives-one-testbed-four-losses-3}
%%tab pytorch
#@save
TRUNC_STD = 0.8796  # standard deviation of N(0, 1) truncated at +-2

#@save
def make_critic():
    """Leaky-ReLU MLP with LeCun-normal weights and zero biases."""
    D = nn.Sequential(nn.Linear(2, 64), nn.LeakyReLU(0.2),
                      nn.Linear(64, 64), nn.LeakyReLU(0.2), nn.Linear(64, 1))
    for layer in D[::2]:  # weight std 1/sqrt(fan_in) after truncation
        s = layer.in_features ** -0.5 / TRUNC_STD
        nn.init.trunc_normal_(layer.weight, std=s, a=-2 * s, b=2 * s)
        nn.init.zeros_(layer.bias)
    return D
```

```{.python .input #objectives-one-testbed-four-losses-3}
%%tab jax
#@save
def make_critic(rngs):
    """Leaky-ReLU MLP; nnx.Linear gives LeCun-normal weights, zero biases."""
    leaky = lambda x: nnx.leaky_relu(x, 0.2)
    return nnx.Sequential(nnx.Linear(2, 64, rngs=rngs), leaky,
                          nnx.Linear(64, 64, rngs=rngs), leaky,
                          nnx.Linear(64, 1, rngs=rngs))
```

每一种损失存成一对：评论家损失，以及 :numref:`tab_gan_loss_divergences` 里的生成器损失，二者都写在评论家对真实批量的分数 `r` 和对生成批量的分数 `f` 上。

```{.python .input #objectives-loss-pairs}
%%tab pytorch, jax
losses = {  # name: (critic loss, generator loss), both on the scores r, f
    'logistic': (lambda r, f: (softplus(-r) + softplus(f)).mean(),
                 lambda r, f: softplus(-f).mean()),
    'least squares': (lambda r, f: ((r - 1) ** 2 + f ** 2).mean() / 2,
                      lambda r, f: ((f - 1) ** 2).mean() / 2),
    'hinge': (lambda r, f: (relu(1 - r) + relu(1 + f)).mean(),
              lambda r, f: -f.mean()),
    'squared hinge': (lambda r, f: (relu(1 - r) ** 2 + relu(1 + f) ** 2).mean(),
                      lambda r, f: -f.mean()),
}
```

连接函数描述的是对固定 $q$ 的最优响应，因此我们在三种损失下对着这个手设的 $q$ 各训练一个新评论家，第四个则最大化正向 KL 的界 $\mathbb{E}_p[T] - \mathbb{E}_q[e^{T-1}]$。

```{.python .input #objectives-what-each-critic-estimates}
%%tab pytorch
#@save
to_t = lambda a: torch.tensor(a, dtype=torch.float32)

def best_response(critic_loss, seed=0, steps=3000, batch=512, lr=1e-3):
    """Fresh critic trained against the fixed q, as a NumPy function."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    D = make_critic()
    opt = torch.optim.Adam(D.parameters(), lr)
    for _ in range(steps):
        X = to_t(sample_mixture(batch, mu_p, A_p, rng))
        Y = to_t(sample_mixture(batch, mu_q, A_q, rng))
        opt.zero_grad()
        critic_loss(D(X), D(Y)).backward()
        opt.step()
    return lambda x: D(to_t(x)).squeeze(-1).detach().numpy()

kl_dual = lambda r, f: -(r.mean() - torch.exp(f - 1).mean())
critics = {name: best_response(losses[name][0])
           for name in ('logistic', 'least squares', 'hinge')}
critics['forward KL'] = best_response(kl_dual)
```

```{.python .input #objectives-what-each-critic-estimates}
%%tab jax
@nnx.jit(static_argnums=0)
def best_response_step(critic_loss, D, opt, X, Y):
    opt.update(D, nnx.grad(lambda D_: critic_loss(D_(X), D_(Y)))(D))

def best_response(critic_loss, seed=0, steps=3000, batch=512, lr=1e-3):
    """Fresh critic trained against the fixed q, as a NumPy function."""
    rng = np.random.default_rng(seed)
    D = make_critic(nnx.Rngs(seed))
    opt = nnx.Optimizer(D, optax.adam(lr), wrt=nnx.Param)
    for _ in range(steps):
        X = jnp.asarray(sample_mixture(batch, mu_p, A_p, rng), jnp.float32)
        Y = jnp.asarray(sample_mixture(batch, mu_q, A_q, rng), jnp.float32)
        best_response_step(critic_loss, D, opt, X, Y)
    return lambda x: np.asarray(D(jnp.asarray(x, jnp.float32))).squeeze(-1)

kl_dual = lambda r, f: -(r.mean() - jnp.exp(f - 1).mean())
critics = {name: best_response(losses[name][0])
           for name in ('logistic', 'least squares', 'hinge')}
critics['forward KL'] = best_response(kl_dual)
```

我们在来自 $p$ 的 300 个点和来自 $q$ 的 300 个点上评估每一个训练好的评论家，把它的输出对着真实的对数密度比 $\lambda(x)$ 画出来，旁边是理论连接函数（虚线）。

```{.python .input #objectives-critic-links-1}
%%tab pytorch, jax
rng = np.random.default_rng(7)
pts = np.concatenate([sample_mixture(300, mu_p, A_p, rng),
                      sample_mixture(300, mu_q, A_q, rng)])
lam = mixture_logpdf(pts, mu_p, A_p) - mixture_logpdf(pts, mu_q, A_q)
lam_line = np.linspace(lam.min(), lam.max(), 200)
links = {'logistic': lambda l: l, 'least squares': lambda l: 1 / (1 + np.exp(-l)),
         'hinge': np.sign, 'forward KL': lambda l: 1 + l}
fig, axes = d2l.plt.subplots(1, 4, figsize=(12, 3))
for ax, (name, link) in zip(axes, links.items()):
    out = critics[name](pts)
    d2l.plot([lam[:300], lam[300:], lam_line],
             [out[:300], out[300:], link(lam_line)], xlabel=r'$\lambda$',
             fmts=('.', '.', 'k--'), axes=ax,
             legend=['x ~ p', "x' ~ q", 'link'] if name == 'logistic' else None)
    ax.set_title(name)
axes[0].set_ylabel('critic output')
fig.tight_layout()
```

四个网络都跟上了 $\lambda(x)$ 各自被预言的理论连接：恒等 $\lambda$、sigmoid $\sigma(\lambda)$、阶跃函数 $\operatorname{sign} \lambda$，以及平移后的恒等 $1 + \lambda$。请注意合页评论家在 $\lambda = 0$ 附近散得更开：那里 $[-1, 1]$ 里的任意输出都达到最小条件风险。

## 积分概率度量（Integral Probability Metrics）

$f$-散度把不受约束的评论家与非线性收益配在一起，而*积分概率度量*（integral probability metric, IPM）用线性收益 $\ell_p(t) = t$ 与 $\ell_q(t) = -t$，同时把评论家限制在一个对称的函数类 $\mathcal{F}$ 里（:numref:`sec_mdl-ipm-mmd`）：

$$
d_{\mathcal{F}}(p, q) \;=\; \sup_{T \in \mathcal{F}} \Big\{ \mathbb{E}_{x \sim p}\big[T(x)\big] - \mathbb{E}_{x' \sim q}\big[T(x')\big] \Big\}.
$$
:eqlabel:`eq_gan_ipm`

若不对 $\mathcal{F}$ 加约束，只要 $p \neq q$，把 $T$ 乘上任意正常数都会把期望之差送到 $+\infty$。当 $\mathcal{F}$ 由光滑函数组成时，$d_{\mathcal{F}}(p, q)$ 依赖 $\mathcal{X}$ 的空间几何，而不只是逐点的比 $p(x)/q(x)$。

### 最大均值差异（Maximum Mean Discrepancy, MMD）

给定一个正定核 $k(x, x')$，例如带宽为 $s$ 的高斯 RBF 核 $k(x, x') = \exp(-\|x - x'\|^2/(2s^2))$，把 $\mathcal{F}$ 取成与 $k$ 相伴的再生核希尔伯特空间（reproducing kernel Hilbert space, RKHS）的单位球，就得到*最大均值差异* :cite:`Gretton.Borgwardt.Rasch.ea.2012`（:numref:`sec_mdl-ipm-mmd`），其平方有用成对核期望写出的闭式：

$$
\begin{aligned}
\mathrm{MMD}^2(p, q)
&= \mathbb{E}_{x, \tilde x \sim p}\big[k(x, \tilde x)\big] + \mathbb{E}_{x', \tilde x' \sim q}\big[k(x', \tilde x')\big] \\
&\quad - 2\, \mathbb{E}_{x \sim p,\, x' \sim q}\big[k(x, x')\big].
\end{aligned}
$$
:eqlabel:`eq_gan_mmd2`

最优的检验函数（至多差一个缩放）是*见证函数* $w(x) = \mathbb{E}_{\tilde x \sim p}[k(x, \tilde x)] - \mathbb{E}_{\tilde x' \sim q}[k(x, \tilde x')]$，它度量一个点对 $p$ 的平均相似度与对 $q$ 的平均相似度之差。因为 :eqref:`eq_gan_mmd2` 不需要评论家网络，生成器可以直接最小化无偏的有限样本估计量 `mmd2_unbiased`（:numref:`sec_dcgan` 里计算 KID 也用它）。

```{.python .input #objectives-maximum-mean-discrepancy}
%%tab pytorch, jax
#@save
def mmd2_unbiased(K_pp, K_qq, K_pq):
    """Unbiased MMD^2 from the kernel matrices within p, within q, and
    across; the diagonals (a point with itself) are left out."""
    m, n = len(K_pp), len(K_qq)
    return ((K_pp.sum() - K_pp.diagonal().sum()) / (m * (m - 1))
            + (K_qq.sum() - K_qq.diagonal().sum()) / (n * (n - 1))
            - 2 * K_pq.mean())
```

### Wasserstein-1 距离（$W_1$）

把 $\mathcal{F}$ 取成*1-Lipschitz* 函数类（对所有 $x, y$ 有 $|T(x) - T(y)| \leq \|x - y\|$），经 Kantorovich--Rubinstein 对偶（:numref:`sec_mdl-optimal-transport`）就得到 *Wasserstein-1*（或*推土机*（Earth Mover's））距离：

$$
W_1(p, q) \;=\; \inf_{\pi \in \Pi(p, q)} \mathbb{E}_{(x, x') \sim \pi}\big[\|x - x'\|\big],
$$

其中 $\Pi(p, q)$ 是边际为 $p$ 与 $q$ 的联合运输计划的集合。最优的 1-Lipschitz 评论家（一个 *Kantorovich 势*（Kantorovich potential））沿从 $q$ 到 $p$ 的最优运输射线有单位梯度范数。在一维，$W_1(p, q) = \int_{-\infty}^\infty |F_p(t) - F_q(t)|\,dt$，因此把一个分布平移 $\mu$ 给出 $W_1(p, q) = |\mu|$，在任何间隔上都是常数的单位斜率。

在更高维，Wasserstein GAN（WGAN）用三种主要机制逼近神经网络评论家 $T$ 上的 1-Lipschitz 约束：

1. *权重裁剪*（weight clipping）:cite:`Arjovsky.Chintala.Bottou.2017` 把权重夹到 $[-c, c]$，对一个依赖架构的常数 $\kappa$ 强制 $\kappa$-Lipschitz，代价是限制容量。
2. *梯度惩罚*（WGAN-GP）:cite:`Gulrajani.Ahmed.Arjovsky.ea.2017` 在真实样本与生成样本之间的随机插值 $\tilde x = u x + (1-u)x'$ 上加上 $\gamma\,\mathbb{E}[(\|\nabla_x T(\tilde x)\| - 1)^2]$。
3. *谱归一化* :cite:`Miyato.Kataoka.Koyama.ea.2018` 用最大奇异值 $\sigma_{\max}(W)$ 归一化每一个权重矩阵，把每一层线性层的 Lipschitz 常数界在 $1$。

请注意合页损失把两个家族接了起来：当 $|D(x)| \leq 1$ 时，它的收益是线性的，因此不受约束的合页评论家对应于 $|D(x)| \leq 1$ 的函数上的 IPM（取值为 $2\,\mathrm{TV}(p, q) - 2$）。把合页损失与谱归一化合在一起（使 $D$ 既有界又是 $\kappa$-Lipschitz，如 SAGAN 与 BigGAN），得到的评论家其值像 $\kappa\,W_1$ 一样线性增长，直到间隔 $2/\kappa$，然后饱和。

### 高维中的样本复杂度（Sample Complexity in High Dimensions）
:label:`subsec_gan_objectives_estimation`

固定核的 MMD 与经验的 $W_1$ 在样本复杂度上差得很远：无偏的 $\mathrm{MMD}^2$ 估计量以与维数无关的速率 $O(n^{-1/2})$ 收敛 :cite:`Gretton.Borgwardt.Rasch.ea.2012`（不过被估计的那个量，即固定核下一次给定平移的 $\mathrm{MMD}^2$，本身可以随维数增长而缩小 :cite:`Ramdas.Reddi.Poczos.ea.2015`），而维数 $d_x > 2$ 时插入的经验 $W_1$ 距离受维数灾难之害，速率为 $O(n^{-1/d_x})$ :cite:`Weed.Bach.2019`。与此同时，当 $\rho = p/q$ 很大时，变分的 $f$-散度估计量方差可以很高：例如在正向 KL 的对偶界里，$e^{T^\star(x') - 1} = \rho(x')$ 在 $q$ 下的方差等于 $\chi^2(p \,\|\, q)$，即使 $D_{\textrm{KL}}(p \,\|\, q) < \infty$ 它也可以发散（练习 :exref:`ex_objectives-estimation-and-dimension`）。

## 远离数据与靠近数据时的梯度（Gradients Far from and Near the Data）
:label:`subsec_gan_objectives_gradients`

### 散度斜率与间隔（Divergence Slope versus Separation）
:label:`subsec_gan_objectives_separation`

为了看出总体散度在两个分布分开时如何表现，考虑 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$ 作为间隔 $\mu > 0$ 的函数。这里 $W_1(p, q) = \mu$ 的导数恒为 $1$，$\mathrm{JS}(p, q)$ 可以数值积分，带宽为 $s$ 的高斯 RBF 核下的 $\mathrm{MMD}^2(p, q)$ 有精确的高斯积分：

$$
\mathrm{MMD}^2(p, q) \;=\; \frac{2s}{\sqrt{s^2 + 2}} \left( 1 - \exp\!\left( -\frac{\mu^2}{2(s^2 + 2)} \right) \right),
$$
:eqlabel:`eq_gan_mmd_gauss`

它对 $\mu$ 的导数在 $\mu = \sqrt{s^2 + 2}$（$s = 4$ 时约 $4.2$）处达到峰值，然后按 $e^{-\mu^2/(2(s^2+2))}$ 衰减。

```{.python .input #objectives-divergence-against-separation}
%%tab pytorch, jax
xs = np.linspace(-10.0, 30.0, 8001)           # fixed quadrature grid

def normal_pdf(x, mu, sigma=1.0):
    return np.exp(-(x - mu) ** 2 / (2 * sigma ** 2)) / np.sqrt(
        2 * np.pi * sigma ** 2)

def js_gap(p, q):
    """log 2 - JS(p, q) on xs, accurate even when tiny: the integral of
    (p log(1 + q/p) + q log(1 + p/q)) / 2, with log(1 + e^a) computed as
    logaddexp(0, a)."""
    a = np.log(q) - np.log(p)
    return 0.5 * np.trapezoid(p * np.logaddexp(0, a) + q * np.logaddexp(0, -a),
                              xs)

def js_1d(p, q):
    return np.log(2) - js_gap(p, q)

s = 4.0                                        # RBF kernel bandwidth
mus = np.linspace(0.1, 20.0, 200)              # separations mu
gaps = np.array([js_gap(normal_pdf(xs, 0.0), normal_pdf(xs, mu))
                 for mu in mus])
mmd2 = 2 * s / np.sqrt(s ** 2 + 2) * (1 - np.exp(-mus ** 2
                                                 / (2 * (s ** 2 + 2))))
slopes = [-np.gradient(gaps, mus), np.gradient(mmd2, mus),
          np.ones_like(mus)]                   # W1 = |mu| has slope one
for mu in (1.0, 7.0, 20.0):
    js = js_1d(normal_pdf(xs, 0.0), normal_pdf(xs, mu))
    print(f'mu = {mu:2.0f}: JS slope {np.interp(mu, mus, slopes[0]):.4g}, '
          f'JS / log 2 = {js / np.log(2):.4f}, '
          f'MMD^2 slope {np.interp(mu, mus, slopes[1]):.4g}')
peak = slopes[1].argmax()
print(f'MMD^2 slope peaks at mu = {mus[peak]:.1f} with {slopes[1][peak]:.3f}')
d2l.plot(mus, slopes, xlabel=r'separation $\mu$', ylabel='slope',
         legend=['JS', 'MMD$^2$', '$W_1$'], yscale='log', figsize=(5, 3))
```

如图以及 :numref:`fig_gan_critics_separated` 所示，$\mathrm{JS}(p, q)$ 的导数到 $\mu = 7$ 时下降两个数量级以上（$0.0013$，而 $\mu = 1$ 时为 $0.20$），到 $\mu = 20$ 时达到 $1.5 \times 10^{-22}$。相比之下，$W_1$ 在每一个距离上都保持单位斜率，$\mathrm{MMD}^2$ 则把强梯度保持到与核带宽 $s$ 同量级的间隔。

![$p$（蓝）与 $q$（橙）支撑不相交时的最优评论家。左：JS 最优评论家 $\log(p/q)$ 在 $\operatorname{supp}(p)$ 上取 $+\infty$，在 $\operatorname{supp}(q)$ 上取 $-\infty$，两边斜率都为零。中：$W_1$ 的 Kantorovich 势是单位斜率的线性斜坡。右：MMD 见证函数 $\mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$ 是核凸起的光滑差，其尾部朝 $p$ 倾斜。](../img/mdl-gan-critics-separated.svg)
:label:`fig_gan_critics_separated`

### 从分开的起点训练评论家（Trained Critics from a Separated Start）
:label:`subsec_gan_objectives_separated_start`

理论的散度曲线假设评论家在全体可测函数上最优。实践中，评论家是一个有限的神经网络，每一次生成器更新只训练几步。为了检验训练出的评论家从远处的初始化如何表现，我们拟合一个一维位置生成器 $q_\theta = \mathcal{N}(\theta, 1)$（$x' = \theta + z$），从 $\theta_0 = 6$ 出发去拟合 $p = \mathcal{N}(0, 1)$，用普通 SGD 更新 $\theta$（于是步长直接反映梯度大小），对着一个每步生成器更新 5 次的两隐藏层 ReLU 评论家。

```{.python .input #objectives-separated-start-losses}
%%tab pytorch
def mmd2_loss(x, y, bandwidths=(0.5, 1.0, 2.0)):
    """Unbiased MMD^2 under the sum of RBF kernels of the given bandwidths."""
    def kernel(a, b):
        sq_dist = torch.cdist(a, b) ** 2
        return sum(torch.exp(-sq_dist / (2 * s ** 2)) for s in bandwidths)
    return mmd2_unbiased(kernel(x, x), kernel(y, y), kernel(x, y))

def mmd2_median(x, y):
    """MMD^2 with one RBF kernel, its bandwidth the median pairwise distance
    of the pooled batch, held constant in the gradient."""
    xy = torch.cat([x, y])
    return mmd2_loss(x, y, (torch.cdist(xy, xy).median().detach(),))

#@save
def gradient_penalty(D, X, fake, u, one_sided=False):
    """Mean (|D'(x)| - 1)^2 at the points u X + (1 - u) fake (inputs 1-D);
    one-sided, only slopes steeper than one pay: max(0, |D'(x)| - 1)^2."""
    x = (u * X + (1 - u) * fake).requires_grad_()
    grad, = torch.autograd.grad(D(x).sum(), x, create_graph=True)
    excess = grad.abs() - 1
    return ((excess.clamp(min=0) if one_sided else excess) ** 2).mean()
```

```{.python .input #objectives-separated-start-losses}
%%tab jax
def mmd2_loss(x, y, bandwidths=(0.5, 1.0, 2.0)):
    """Unbiased MMD^2 under the sum of RBF kernels of the given bandwidths."""
    def kernel(a, b):
        sq_dist = ((a[:, None] - b[None]) ** 2).sum(-1)
        return sum(jnp.exp(-sq_dist / (2 * s ** 2)) for s in bandwidths)
    return mmd2_unbiased(kernel(x, x), kernel(y, y), kernel(x, y))

def mmd2_median(x, y):
    """MMD^2 with one RBF kernel, its bandwidth the median pairwise distance
    of the pooled batch, held constant in the gradient."""
    xy = jnp.concatenate([x, y])
    dist = jnp.sqrt(((xy[:, None] - xy[None]) ** 2).sum(-1))
    return mmd2_loss(x, y, (jax.lax.stop_gradient(jnp.median(dist)),))

#@save
def gradient_penalty(D, X, fake, u, one_sided=False):
    """Mean (|D'(x)| - 1)^2 at the points u X + (1 - u) fake (inputs 1-D);
    one-sided, only slopes steeper than one pay: max(0, |D'(x)| - 1)^2."""
    grad = jax.grad(lambda x: D(x).sum())(u * X + (1 - u) * fake)
    excess = jnp.abs(grad) - 1
    return ((jnp.maximum(excess, 0) if one_sided else excess) ** 2).mean()
```

`train_shift` 每走一步生成器就给评论家五步 Adam，使它靠近自己的最优响应。生成器走普通梯度步，学习率 $0.01$：Adam 会把每一步重缩放到大约自己的学习率，把梯度的大小藏起来，而这正是我们想看见的。函数在每一步记录 $\theta$ 和生成器的梯度。正的 `gp` 把梯度惩罚加进评论家损失，`one_sided=True` 只对陡于一的斜率收费，即 $\max(0, |T'| - 1)^2$；把 `critic_loss` 设成 `None` 时，生成器最小化两个批量上的 `gen_loss`。

```{.python .input #objectives-separated-start-train}
%%tab pytorch
#@save
class Shift(nn.Module):
    """The generator x' = theta + z."""
    def __init__(self, theta0):
        super().__init__()
        self.theta = nn.Parameter(torch.tensor(theta0))

    def forward(self, z):
        return self.theta + z

#@save
def train_shift(critic_loss, gen_loss, seed, gp=0.0, one_sided=False,
                theta0=6.0, steps=1500, n_critic=5, batch=256, lr_D=1e-2,
                lr_G=1e-2):
    """Fit x' = theta + z to N(0, 1) by plain gradient steps on theta; return
    theta0 and theta after every step, the gradient of every step, and the
    critic."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    G, D = Shift(theta0), d2l.make_mlp([1, 32, 32, 1], nn.ReLU())
    opt_G = torch.optim.SGD(G.parameters(), lr_G)
    opt_D = torch.optim.Adam(D.parameters(), lr_D, betas=(0.5, 0.9))
    n = n_critic if critic_loss else 0
    thetas, grads = [theta0], []
    for _ in range(steps):
        X, Z = (to_t(rng.standard_normal((n + 1, batch, 1))) for _ in range(2))
        U = to_t(rng.uniform(size=(n, batch, 1)))   # interpolation weights
        for i in range(n):
            fake = G(Z[i]).detach()
            loss = critic_loss(D(X[i]), D(fake))
            if gp:
                loss = loss + gp * gradient_penalty(D, X[i], fake, U[i],
                                                    one_sided)
            opt_D.zero_grad()
            loss.backward()
            opt_D.step()
        fake = G(Z[-1])
        loss = (gen_loss(X[-1], fake) if critic_loss is None
                else gen_loss(D(X[-1]), D(fake)))
        opt_G.zero_grad()
        loss.backward()
        grads.append(G.theta.grad.item())
        opt_G.step()
        thetas.append(G.theta.item())
    return np.array(thetas), np.array(grads), D
```

```{.python .input #objectives-separated-start-train}
%%tab jax
#@save
class Shift(nnx.Module):
    """The generator x' = theta + z."""
    def __init__(self, theta0):
        self.theta = nnx.Param(jnp.array(theta0))

    def __call__(self, z):
        return self.theta + z

#@save
@nnx.jit(static_argnums=(0, 1, 2, 3))
def shift_step(critic_loss, gen_loss, gp, one_sided, G, D, opt_G, opt_D, X, Z,
               U):
    """One critic step per row of U, then one generator step; returns the
    generator's gradient."""
    for i in range(len(U)):
        fake = G(Z[i])
        def d_loss(D_):
            loss = critic_loss(D_(X[i]), D_(fake))
            if gp:
                loss = loss + gp * gradient_penalty(D_, X[i], fake, U[i],
                                                    one_sided)
            return loss
        opt_D.update(D, nnx.grad(d_loss)(D))
    def g_loss(G_):
        fake = G_(Z[-1])
        return (gen_loss(X[-1], fake) if critic_loss is None
                else gen_loss(D(X[-1]), D(fake)))
    grad = nnx.grad(g_loss)(G)
    opt_G.update(G, grad)
    return grad.theta[...]

#@save
def train_shift(critic_loss, gen_loss, seed, gp=0.0, one_sided=False,
                theta0=6.0, steps=1500, n_critic=5, batch=256, lr_D=1e-2,
                lr_G=1e-2):
    """Fit x' = theta + z to N(0, 1) by plain gradient steps on theta; return
    theta0 and theta after every step, the gradient of every step, and the
    critic."""
    rng = np.random.default_rng(seed)
    G = Shift(theta0)
    D = d2l.make_mlp([1, 32, 32, 1], nnx.relu, rngs=nnx.Rngs(seed))
    opt_G = nnx.Optimizer(G, optax.sgd(lr_G), wrt=nnx.Param)
    opt_D = nnx.Optimizer(D, optax.adam(lr_D, 0.5, 0.9), wrt=nnx.Param)
    n = n_critic if critic_loss else 0
    thetas, grads = [theta0], []
    for _ in range(steps):
        X, Z = (jnp.asarray(rng.standard_normal((n + 1, batch, 1)),
                            jnp.float32) for _ in range(2))
        U = jnp.asarray(rng.uniform(size=(n, batch, 1)), jnp.float32)
        grad = shift_step(critic_loss, gen_loss, gp, one_sided, G, D, opt_G,
                          opt_D, X, Z, U)
        grads.append(grad)                      # device scalars,
        thetas.append(G.theta[...])             # converted once below
    return np.asarray(jnp.stack(thetas)), np.asarray(jnp.stack(grads)), D
```

我们比较六种配置，每种三个随机种子：饱和逻辑斯谛、非饱和逻辑斯谛、合页、WGAN-GP（$\gamma = 10$，双侧惩罚 $(|T'| - 1)^2$）、带单侧惩罚 $\max(0, |T'| - 1)^2$ 的 WGAN-GP，以及中位带宽的 MMD。每一次运行报告前 100 步生成器梯度大小的中位数、$\theta$ 的轨迹、*到达*步（第一次 $|\theta| < 0.5$），以及到达之后最远的偏离 $\max |\theta|$。

```{.python .input #objectives-separated-start-runs}
%%tab pytorch, jax
w1 = (lambda r, f: f.mean() - r.mean(), lambda r, f: -f.mean())
arms = {'logistic, sat.': (losses['logistic'][0],
                           lambda r, f: -softplus(f).mean(), {}),
        'logistic, NS': (*losses['logistic'], {}),
        'hinge': (*losses['hinge'], {}),
        'W1 + GP': (*w1, dict(gp=10.0)),
        'W1 + 1-sided GP': (*w1, dict(gp=10.0, one_sided=True)),
        'MMD, median': (None, mmd2_median, {})}
steps, w1_runs = (0, 100, 300, 1000, 1500), []  # (arm, seed, theta, critic)
print(f'{"":17s}|grad|   theta at steps {", ".join(map(str, steps))}'
      '  arrival  farthest')
for name, (critic_loss, gen_loss, kwargs) in arms.items():
    for seed in range(3):
        thetas, grads, D = train_shift(critic_loss, gen_loss, seed, **kwargs)
        if name.startswith('W1'):
            w1_runs.append((name, seed, thetas[-1], D))
        hit = np.flatnonzero(np.abs(thetas) < 0.5)  # arrival: hit[0]
        print(f'{name:16s}{seed}{np.median(np.abs(grads[:100])):7.3f} '
              + ''.join(f'{thetas[t]:7.2f}' for t in steps)
              + (f'{hit[0]:9d}{np.abs(thetas[hit[0]:]).max():10.2f}'
                 if len(hit) else '  not reached'))
```

结果说明，实践中的神经网络评论家与不受约束的理论最优差在哪里：

- **饱和与非饱和逻辑斯谛：** 如 :numref:`sec_basic_gan`，饱和生成器的梯度很小（约 $0.01$），$\theta$ 从 $6.0$ 几乎只移到 $5.76$；非饱和生成器则得到强梯度（约 $3$），在第 400 步之前到达目标。
- **合页评论家：** 尽管理论最优的合页评论家 $\operatorname{sign} \lambda$ 在两团云的内部斜率为零，有限的 ReLU MLP 以斜率 $1.1\text{--}1.7$ 光滑地跨过间隙插值，在第 $700\text{--}950$ 步把生成器赶到目标。
- **中位带宽的 MMD：** 除了饱和那一支，只有它到第 $1{,}500$ 步还没到达，那时 $\theta \approx 1.3$。这里生成器慢，但没有停住。因为中位数启发式把带宽保持在与间隔相当的尺度，梯度从不消失。约 $0.2$ 的梯度大约是下一条里 $W_1$ 评论家斜率的六分之一，大小为 $0.01$ 的普通梯度步相应地需要更久。
- **双侧与单侧的 WGAN-GP：** 两支 $W_1$ 都以斜率约 $1.26$ 把生成器向内拉（最小化 $-ad + 10(a-1)^2$ 给出 $a = 1 + d/20$），大约在第 500 步到达。到达之后，每一次双侧的 `W1 + GP` 运行都严重冲过头（`farthest` $> 1$，直到 $> 7$），而没有任何一次单侧运行走出比到达点更远的地方（`farthest` $\le 0.5$），到第 $1{,}000$ 步每一次都在原点的 $0.06$ 之内。为什么？一旦 $\theta$ 越过 $0$，评论家必须把斜率从负反转到正。因为双侧惩罚 $(|T'| - 1)^2$ 对平坦的评论家（$T' = 0$）罚 $\gamma$，它在零斜率处造出一道势垒，把评论家困在旧的斜率符号上（$1 - d/20$），或者让所有 ReLU 单元死去。下面在第 $1{,}500$ 步检查评论家斜率与活跃 ReLU 个数，证实了这一点：

```{.python .input #objectives-separated-start-w1-critics}
%%tab pytorch
def slope_and_units(D, x):
    """D'(x) and, per hidden layer, the number of ReLU units active at x."""
    x = h = torch.tensor([[x]], dtype=torch.float32, requires_grad=True)
    active = []
    for layer in D:
        h = layer(h)
        if isinstance(layer, nn.ReLU):
            active.append(int((h > 0).sum()))
    slope, = torch.autograd.grad(h.sum(), x)
    return slope.item(), active

print(f"{'':19s}theta D'(theta)  active    D'(0)  active"
      '  (of 32 units per layer)')
for name, seed, theta, D in w1_runs:
    (s_t, a_t), (s_0, a_0) = (slope_and_units(D, x) for x in (theta, 0.0))
    print(f'{name:16s}{seed}{theta:7.2f}{s_t:10.2f}{a_t[0]:5d}{a_t[1]:3d}'
          f'{s_0:9.2f}{a_0[0]:5d}{a_0[1]:3d}')
```

```{.python .input #objectives-separated-start-w1-critics}
%%tab jax
def slope_and_units(D, x):
    """D'(x) and, per hidden layer, the number of ReLU units active at x."""
    def forward(x):
        h, active = x, []
        for layer in D.layers:
            h = layer(h)
            if not isinstance(layer, nnx.Linear):  # an activation
                active.append((h > 0).sum())
        return h.sum(), active
    slope, active = jax.grad(forward, has_aux=True)(jnp.array([[x]]))
    return float(slope.squeeze()), [int(a) for a in active]

print(f"{'':19s}theta D'(theta)  active    D'(0)  active"
      '  (of 32 units per layer)')
for name, seed, theta, D in w1_runs:
    (s_t, a_t), (s_0, a_0) = (slope_and_units(D, x) for x in (theta, 0.0))
    print(f'{name:16s}{seed}{theta:7.2f}{s_t:10.2f}{a_t[0]:5d}{a_t[1]:3d}'
          f'{s_0:9.2f}{a_0[0]:5d}{a_0[1]:3d}')
```

单侧惩罚 $\max(0, |T'| - 1)^2$ 在 $|T'| \leq 1$ 时不施加惩罚，使评论家在 $\theta$ 到达数据时可以自由穿过零斜率。:numref:`sec_gan_convergence` 分析零中心的惩罚（$R_1$ 与 $R_2$），它们在均衡处主动把评论家斜率拉向零。

### 在二维高斯混合上比较五种目标（Comparing Five Objectives on a 2D Gaussian Mixture）
:label:`subsec_gan_objectives_testbed`

接下来比较生成器支撑与数据支撑重叠时的五种目标：非饱和逻辑斯谛、最小二乘、合页、平方合页，以及多带宽 MMD（$s \in \{0.5, 1.0, 2.0\}$）。生成器 `MixtureGenerator` 参数化一个三分量高斯混合，用移位后的均值 `mu_0` 和更窄的尺度 `A_0 = 0.4 * I` 初始化（$\mathrm{JS}(p, q_0) \approx 0.53$ 奈特）。

```{.python .input #objectives-five-losses-on-a-gaussian-mixture-1}
%%tab pytorch, jax
#@save
mu_0 = np.array([[1.0, -1.0], [-4.3, -2.0], [-1.0, 3.8]])  # off the modes
A_0 = np.stack([0.4 * np.eye(2)] * 3)      # below the data's scale of 0.7

print(f'JS(p, q) at the start: {js_mixtures(mu_0, A_0):.3f} nats')
```

起点离数据大约半奈特。MMD 那一支最小化三个 RBF 核之和下的无偏小批量 $\mathrm{MMD}^2$，带宽为 $0.5$、$1$ 和 $2$，这个核在多个尺度上都敏感。

```{.python .input #objectives-one-testbed-four-losses-2}
%%tab pytorch
#@save
class MixtureGenerator(nn.Module):
    """x = mu_k + z A_k for a uniformly drawn component k."""
    def __init__(self, mu, A):
        super().__init__()
        self.mu = nn.Parameter(to_t(mu))
        self.A = nn.Parameter(to_t(A))

    def forward(self, z, k):
        return torch.einsum('ni,nij->nj', z, self.A[k]) + self.mu[k]

    def params_np(self):
        return (self.mu.detach().numpy().copy(),
                self.A.detach().numpy().copy())

losses['MMD'] = (None, mmd2_loss)   # no critic: MMD^2 to the real batch
```

```{.python .input #objectives-one-testbed-four-losses-2}
%%tab jax
#@save
class MixtureGenerator(nnx.Module):
    """x = mu_k + z A_k for a uniformly drawn component k."""
    def __init__(self, mu, A):
        self.mu = nnx.Param(jnp.asarray(mu, jnp.float32))
        self.A = nnx.Param(jnp.asarray(A, jnp.float32))

    def __call__(self, z, k):
        return jnp.einsum('ni,nij->nj', z, self.A[k]) + self.mu[k]

    def params_np(self):
        return np.asarray(self.mu[...]), np.asarray(self.A[...])

losses['MMD'] = (None, mmd2_loss)   # no critic: MMD^2 to the real batch
```

`train_toy` 把两种损失当作参数，交替一步评论家与一步生成器。MMD 那一支把评论家损失存成 `None`，只走生成器步，作用在 `mmd2_loss(X, fake)` 上，而不是评论家的分数上。每 200 步它记录精确的 $\mathrm{JS}(p, q_t)$。

```{.python .input #objectives-one-testbed-four-losses-4}
%%tab pytorch
#@save
def train_toy(critic_loss, gen_loss, seed=0, steps=6000, batch=256, lr=1e-3):
    """Fit a MixtureGenerator from (mu_0, A_0) to the data mixture, one
    critic step per generator step. The losses act on the critic's scores of
    the real and generated batch; with critic_loss None, gen_loss acts on the
    two batches. Returns the exact JS(p, q_t) every 200 steps."""
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    G, D = MixtureGenerator(mu_0, A_0), make_critic()
    opt_G = torch.optim.Adam(G.parameters(), lr)
    opt_D = torch.optim.Adam(D.parameters(), 2 * lr)
    trace = []
    for t in range(steps):
        X = to_t(sample_mixture(batch, mu_p, A_p, rng))
        z = to_t(rng.standard_normal((batch, 2)))
        k = torch.tensor(rng.integers(0, 3, batch))
        if critic_loss is not None:
            opt_D.zero_grad()
            critic_loss(D(X), D(G(z, k).detach())).backward()
            opt_D.step()
        opt_G.zero_grad()
        fake = G(z, k)
        loss = (gen_loss(X, fake) if critic_loss is None
                else gen_loss(D(X), D(fake)))
        loss.backward()
        opt_G.step()
        if t % 200 == 0:
            trace.append(js_mixtures(*G.params_np()))
    return np.array(trace)
```

```{.python .input #objectives-one-testbed-four-losses-4}
%%tab jax
#@save
@nnx.jit(static_argnums=(0, 1))
def train_toy_step(critic_loss, gen_loss, G, D, opt_G, opt_D, X, z, k):
    """A critic step (unless critic_loss is None), then a generator step."""
    if critic_loss is not None:            # the generator is fixed here
        fake = G(z, k)
        opt_D.update(D, nnx.grad(lambda D_: critic_loss(D_(X), D_(fake)))(D))
    def g_loss(G_):
        fake = G_(z, k)
        return (gen_loss(X, fake) if critic_loss is None
                else gen_loss(D(X), D(fake)))
    opt_G.update(G, nnx.grad(g_loss)(G))

#@save
def train_toy(critic_loss, gen_loss, seed=0, steps=6000, batch=256, lr=1e-3):
    """Fit a MixtureGenerator from (mu_0, A_0) to the data mixture, one
    critic step per generator step. The losses act on the critic's scores of
    the real and generated batch; with critic_loss None, gen_loss acts on the
    two batches. Returns the exact JS(p, q_t) every 200 steps."""
    rng = np.random.default_rng(seed)
    G, D = MixtureGenerator(mu_0, A_0), make_critic(nnx.Rngs(seed))
    opt_G = nnx.Optimizer(G, optax.adam(lr), wrt=nnx.Param)
    opt_D = nnx.Optimizer(D, optax.adam(2 * lr), wrt=nnx.Param)
    trace = []
    for t in range(steps):
        X = jnp.asarray(sample_mixture(batch, mu_p, A_p, rng), jnp.float32)
        z = jnp.asarray(rng.standard_normal((batch, 2)), jnp.float32)
        k = jnp.asarray(rng.integers(0, 3, batch))
        train_toy_step(critic_loss, gen_loss, G, D, opt_G, opt_D, X, z, k)
        if t % 200 == 0:
            trace.append(js_mixtures(*G.params_np()))
    return np.array(trace)
```

每个目标三个随机种子，我们报告最后 $2{,}000$ 步上 $\mathrm{JS}(p, q_t)$ 的中位数，以及第一次达到 $\mathrm{JS}(p, q_t) < 0.1$ 和 $< 0.01$ 奈特的步。

```{.python .input #objectives-one-testbed-four-losses-6}
%%tab pytorch, jax
def first_below(trace, level):
    """First recorded step (one record per 200 steps) with JS below level."""
    hits = np.flatnonzero(trace < level)
    return f'{200 * hits[0]:6d}' if len(hits) else '   n/a'

runs = {name: [train_toy(*pair, seed=seed) for seed in range(3)]
        for name, pair in losses.items()}
print(f'{"three runs:":14s}{"median JS, last 2,000 steps":>27s}'
      f'{"first JS < 0.1":>21s}{"first JS < 0.01":>21s}')
for name, traces in runs.items():
    medians = [np.median(trace[-2000 // 200:]) for trace in traces]
    print(f'{name:14s}   ' + ''.join(f'{m:8.4f}' for m in medians)
          + '   ' + ''.join(first_below(trace, 0.1) for trace in traces)
          + '   ' + ''.join(first_below(trace, 0.01) for trace in traces))
d2l.plot(np.arange(len(runs['logistic'][0])) * 200,
         [traces[0] for traces in runs.values()], xlabel='step',
         ylabel='JS(p, q_t)', yscale='log', legend=list(runs), figsize=(5, 3))
```

五种目标都把 $\mathrm{JS}(p, q_t)$ 从 $0.53$ 奈特降到千分之几奈特或更低。直接最小化 MMD（它不跟踪一个移动的评论家）得到最紧的最终拟合（$0.0001$ 奈特），而合页损失停在略高处（$0.003\text{--}0.007$ 奈特），高于光滑连接的目标（逻辑斯谛、最小二乘与平方合页，都 $\leq 0.0024$ 奈特；练习 :exref:`ex_objectives-plateaus-lag`）。接下来，:numref:`sec_gan_relativistic` 考察成对比较真实样本与生成样本的评论家，而不是孤立地给每个样本打分。

## 小结

每一个单样本对抗目标都在一个评论家类 $\mathcal{T}$ 上对期望收益取上确界（:eqref:`eq_gan_template`），因此它对分布 $q$ 是凸的，尽管对生成器参数 $\theta$ 仍然非凸。评论家不受约束时，对称的间隔分类损失计算由贝叶斯风险差 $\Delta_\ell(p, q)$ 决定的那个 $f$-散度（:numref:`tab_gan_loss_divergences`），最优评论家输出 $\lambda = \log(p/q)$ 的单调连接；Fenchel--Young 变分界（:eqref:`eq_gan_fgan_bound`）把这个对偶推广到不对称的 $f$-散度。把非线性收益换成受约束函数类 $\mathcal{F}$ 上的线性期望，定义的则是积分概率度量，尤其是 RKHS 单位球上的最大均值差异，以及 1-Lipschitz 函数上的 Wasserstein-1。支撑分开时，$f$-散度饱和，而 $W_1$ 保持单位斜率，$\mathrm{MMD}^2$ 把有信息的梯度提供到核带宽的尺度；实践中，只要配上非饱和的生成器损失，有限的神经网络评论家就会光滑地跨过间隙插值。

## 练习

1. [code] **分布空间中的凸性与参数空间中的凸性。** 形如 :eqref:`eq_gan_template` 的每一个目标对 $q$ 都是凸的，但参数化的生成器改变的是 $\theta$ 而不是直接改变 $q$。使用 `normal_pdf`、`js_1d` 和 `xs`。
    1. 设 $p = \mathcal{N}(0, 1)$，$q_0 = \mathcal{N}(8, 1)$。沿线性混合路径 $q_t = (1 - t)\, q_0 + t\, p$，用二阶差分验证 $\mathrm{JS}(p, q_t)$ 对 $t \in [0, 1]$ 是凸的。
    1. 现在设 $p = 0.7\, \mathcal{N}(-4, 1) + 0.3\, \mathcal{N}(4, 1)$，$q_\theta = \mathcal{N}(\theta, 1)$。对 $\theta \in [-6, 6]$ 画出 $\mathrm{JS}(p, q_\theta)$，并认出它的局部极小与极大。
    1. 为什么 $\theta$ 上的这些非凸特征并不与对 $q$ 的凸性矛盾？
   :exlabel:`ex_objectives-convexity-parameterization`

1. **Jensen--Shannon 的凸共轭。** 两倍的 Jensen--Shannon 散度对应散度函数 $f(u) = u \log u - (u + 1) \log \frac{u + 1}{2}$。
    1. 推导它的凸共轭 $f^*(t) = -\log(2 - e^t)$，定义域为 $t < \log 2$。
    1. 证明在重参数化 $T(x) = \log(2 \sigma(D(x)))$ 下，最优评论家 $T^\star = f'(\rho)$ 对应 $D^\star = \lambda$，并且变分界 :eqref:`eq_gan_fgan_bound` 变成 $2 \log 2 + V(D)$，其中 $V(D)$ 是 :numref:`sec_basic_gan` 里经典的对数损失 GAN 目标。
   :exlabel:`ex_objectives-variational-bound-eqref-eq`

1. [code] **高斯混合上的生成器权重与评论家滞后。** ● 使用 `train_toy` 和 :numref:`subsec_gan_objectives_testbed` 的五种目标。
    1. 把逻辑斯谛评论家损失与线性生成器损失 $-D(x')$（权重 $w = 1$）配在一起，并与非饱和损失 $-\log \sigma(D(x'))$ 比较：三个随机种子上，第一次 $\mathrm{JS}(p, q_t) < 0.1$ 奈特的步。用它们的逐样本权重解释差别。
    1. 检验合页损失略高的最终 $\mathrm{JS}$ 是来自评论家滞后还是小批量噪声：在三个种子上跑两个对照，（i）每次生成器更新做 5 次评论家更新，（ii）评论家批量大小放大 $4$ 倍。
   :exlabel:`ex_objectives-plateaus-lag`

1. [code] **样本复杂度与维数。** ● 设 $p = \mathcal{N}(\mathbf{0}, \mathbf{I}_{d_x})$，$q = \mathcal{N}(\boldsymbol{\mu}, \mathbf{I}_{d_x})$，且 $\|\boldsymbol{\mu}\| = 1$，因此在每一个维数 $d_x$ 上都有 $W_1(p, q) = 1$。
    1. 用最优线性指派（`scipy.optimize.linear_sum_assignment`），从两个大小为 $n$ 的样本估计 $W_1$，取 $d_x \in \{1, 2, 10, 50\}$ 与 $n \in \{100, 400, 1600\}$，并在双对数轴上把相对误差对 $n$ 作图。与带宽 $s = \sqrt{d_x}$ 的 RBF 核下的无偏 $\mathrm{MMD}^2$ 估计量比较。
    1. 在维数 $d_x = 50$ 上，度量从*同一个*分布 $p$ 抽出的两个独立样本（大小 $n = 256$）之间的经验 $W_1$ 距离。
    1. 在 `grid_2d` 上用求积计算 `critics['forward KL']` 的正向 KL 变分界 :eqref:`eq_gan_fgan_bound`，并与真实的 $D_{\textrm{KL}}(p \,\|\, q) \approx 0.16$ 奈特以及大小为 512 的小批量估计比较。为什么当 $T(x')$ 在 $q(x')$ 很小的区域超过 $1 + \lambda(x')$ 时，来自 $q$ 的有限小批量会高估这个界？
   :exlabel:`ex_objectives-estimation-and-dimension`

1. **由分类损失得到的对称 $f$-散度。** ●● 每一个间隔分类损失 :eqref:`eq_gan_margin` 都有对称的贝叶斯风险 $L(\eta) = L(1 - \eta)$，因此计算的是对称的 $f$-散度。反过来（:citet:`Nguyen.Wainwright.Jordan.2009`，推论 3），设 $f$ 在 $(0, \infty)$ 上凸，$f(1) = 0$，$f(u) = u f(1/u)$，且 $f(0) = \lim_{u \to 0} f(u) < \infty$，并定义

   $$
   L(\eta) = 2 f(0) - 2 (1 - \eta)\, f\!\left( \frac{\eta}{1 - \eta} \right), \qquad 0 < \eta < 1.
   $$

    1. 证明 $L(\eta)$ 是凹的，关于 $\tfrac12$ 对称，在 $\eta \to 0$ 或 $1$ 时消失，并且贝叶斯风险差为 $\Delta_\ell(p, q) = D_f(p \,\|\, q)$。
    1. 对可微的 $L$ 与 $\hat\eta = \sigma(t)$，定义真实样本损失 $-\ell(t) = L(\hat\eta) + (1 - \hat\eta) L'(\hat\eta)$。证明 $-\ell(-t) = L(\hat\eta) - \hat\eta L'(\hat\eta)$，条件风险在 $\hat\eta = \eta$ 处取到最小值 $L(\eta)$，并且 $-\ell(t) \geq 0$。
    1. 验证把这个构造用到 Jensen--Shannon 散度上，恢复的是逻辑斯谛损失。
   :exlabel:`ex_objectives-divergences-a-loss-can-reach`

[讨论](https://d2l.discourse.group/t/36809)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §16.2]{.kicker}

对抗目标与散度<br>**分类收益与 $f$-散度 · 最优评论家连接 · Fenchel--Young 的 $f$-GAN 对偶 · MMD 与 Wasserstein-1 的 IPM · 支撑分开时的梯度**
:::
:::

::: {.slide title="为什么 GAN 代码库提供一整份目标菜单（Why GAN Codebases Offer a Menu of Objectives）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 总体散度饱和：** 支撑分开时（例如 $\mathcal{N}(0, 1)$ 对 $\mathcal{N}(7, 1)$），$\mathrm{JS}(p, q)$ 落在 $\log 2$ 的 $0.1\%$ 之内，导数为 $0.0013$。
- **2. 评论家函数类的几何（$\mathcal{T}$）：** 评论家 $D \in \mathcal{T}$ 是在支撑之间不连续地跳，还是在空的间隙上保持非零的空间梯度 $\nabla_x D(x')$？
- **3. 生成器损失的加权：** 生成器损失是把 $\nabla_x D(x')$ 传过去（`w_ns ≈ 1`），还是乘上一个指数消失的权重（`w_sat ≈ e^D → 0`）？
:::

::: {.col .fig .big}
@fig:ch16-gan-three-stall
:::
:::
:::

::: {.slide title="对抗差异的一般模板（A General Template for Adversarial Discrepancies）"}
[统一表述]{.kicker}

::: {.cols .vc}
::: {.col}
$$d(p, q) = \sup_{T \in \mathcal{T}} \Big\{ \mathbb{E}_{x \sim p}\big[\ell_p(T(x))\big] + \mathbb{E}_{x' \sim q}\big[\ell_q(T(x'))\big] \Big\}$$

- **分类收益（$\mathcal{T}$ 不受约束）：** 非线性的间隔损失 $(\ell_p, \ell_q)$ 估计 $\lambda(x) = \log(p/q)$ 的单调连接，并计算 **$f$-散度**（配对时则是乘积空间上的 JS）。
- **积分概率度量（$\mathcal{T}$ 受约束）：** 线性收益 $\ell_p(t) = t, \ell_q(t) = -t$，作用在 RKHS 球（**MMD**）或 1-Lipschitz 球（**$W_1$**）上。
- **测度空间中的凸性：** 作为对 $q$ 的线性期望的上确界，$d(p, q)$ 对 $q$ 总是凸的（尽管对生成器权重 $\theta$ 非凸）。
:::

::: {.col .fig}
@fig:ch16-gan-general-sup
:::
:::
:::

::: {.slide title="从后验概率到贝叶斯风险差（From Posterior Probability to Bayes-Risk Gaps）"}
[二元结果的直觉]{.kicker}

::: {.cols .vc}
::: {.col}
- **两状态的例子（$p = (\frac{3}{4}, \frac{1}{4})$，$q = (\frac{1}{4}, \frac{3}{4})$）：** 每一种分类损失打的都是同一个贝叶斯后验 $\eta(x) = \frac{p(x)}{p(x) + q(x)}$（正面 $\frac{3}{4}$，反面 $\frac{1}{4}$），对照盲目猜测的基线 $\eta = \frac{1}{2}$。
- **由贝叶斯风险差 $\Delta_\ell = L(\frac{1}{2}) - \mathbb{E}_m[L(\eta)]$ 诱导出的散度：**
  - **逻辑斯谛：** $\log 2 - H_b(\frac{3}{4}) \approx 0.131$ 奈特 $= \mathrm{JS}(p, q)$。
  - **平方（LSGAN）：** $\frac{1}{4} - \frac{3}{16} = \frac{1}{16} = \frac{1}{4}\chi^2(p \,\|\, m)$。
  - **合页：** $1 - \frac{1}{2} = \frac{1}{2} = \mathrm{TV}(p, q)$。
:::

::: {.col .fig .big}
@fig:ch16-gan-bayes-risk-gap
:::
:::
:::

::: {.slide title="定理：每一种分类损失都是一个 f-散度（Theorem: Every Classification Loss Is an f-Divergence）"}
[贝叶斯风险差]{.kicker}

::: {.cols .vc}
::: {.col}
$$\Delta_\ell(p, q) = D_f(p \,\|\, q), \qquad f(u) = L(\tfrac{1}{2}) - \frac{u + 1}{2}\,L\!\left(\frac{u}{u + 1}\right)$$

- **凹的条件贝叶斯风险：** $L(\eta) = \inf_t \{-\eta\,\ell(t) - (1 - \eta)\,\ell(-t)\}$ 作为 $\eta$ 的仿射函数的下确界，在 $[0, 1]$ 上是凹的。
- **凸的 $f$-散度生成元：** 换成密度比 $u = p(x)/q(x)$（其中 $\eta = u/(u+1)$），使 $f(u)$ 在 $[0, \infty)$ 上凸，且 $f(1) = 0$。
- **单调的评论家连接 $D^\star(\lambda)$：** 逐点最优的评论家是对数密度比 $\lambda = \log(p/q)$ 的单调函数。
:::

::: {.col .fig}
@fig:ch16-gan-f-divergence
:::
:::
:::

::: {.slide title="标准分类损失与评论家连接（Standard Classification Losses and Critic Links）"}
[间隔损失的分类]{.kicker}

每一种间隔损失给出一个散度差 $\Delta_\ell$ 和一个最优评论家 $D^\star$，即 $\lambda = \log(p/q)$ 的单调**连接**：

| 目标 | 间隔损失 $-\ell(t)$ | 贝叶斯风险 $L(\eta)$ | 差 $\Delta_\ell(p, q)$ | 最优连接 $D^\star(\lambda)$ | 实践中的 $G$ 损失 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **逻辑斯谛** | $\log(1 + e^{-t})$ | $H_b(\eta)$ | $\mathrm{JS}(p, q)$ | $\lambda$ | $-\log \sigma(D)$ |
| **最小二乘** | $\tfrac{1}{4}(1 - t)^2$（$t = 2D - 1$） | $\eta(1 - \eta)$ | $\tfrac{1}{8}\int \frac{(p-q)^2}{p+q}$ | $\sigma(\lambda)$ | $\tfrac{1}{2}(D - 1)^2$ |
| **平方合页** | $\max(0, 1 - t)^2$ | $4\eta(1 - \eta)$ | $\tfrac{1}{2}\int \frac{(p-q)^2}{p+q}$ | $\tanh(\lambda / 2)$ | $-D$ |
| **合页** | $\max(0, 1 - t)$ | $2\min(\eta, 1 - \eta)$ | $\mathrm{TV}(p, q)$ | $\operatorname{sign}(\lambda)$ | $-D$ |

@objectives-loss-pairs
:::

::: {.slide title="Fenchel--Young 变分界（f-GAN）（The Fenchel–Young Variational Bound (f-GAN)）"}
[不对称且无界的散度]{.kicker}

::: {.cols .vc}
::: {.col}
$$D_f(p \,\|\, q) \ge \mathbb{E}_{x \sim p}\big[T(x)\big] - \mathbb{E}_{x' \sim q}\big[f^*(T(x'))\big]$$

- **为什么需要不对称的收益 $\ell_p \neq \ell_q$：** 任何对称的间隔损失都有有界的差 $\Delta_\ell \le L(\frac{1}{2})$，不能表示正向 KL $D_{\textrm{KL}}(p \,\|\, q)$ 这种无界的不对称散度。
- **Fenchel 共轭 $f^*(t) = \sup_u \{ut - f(u)\}$：** 在 $T^\star(x) = f'(p(x)/q(x))$ 处取等；对正向 KL（$f(u) = u\log u$），$f^*(t) = e^{t-1}$，且 $T^\star(x) = 1 + \lambda(x)$。
:::

::: {.col .fig}
@fig:ch16-gan-fenchel-dual
:::
:::
:::

::: {.slide title="用实验核验评论家的连接函数（Empirical Verification of Critic Link Functions）"}
[二维高斯混合基准]{.kicker}

我们对着一个固定的三分量二维高斯混合 $q$（$\mathrm{JS}(p, q) = 0.033$ 奈特，$\lambda(x) = \log(p(x)/q(x))$ 有闭式）训练新的三层泄漏 ReLU MLP 评论家（$2 \to 64 \to 64 \to 1$），共 $3{,}000$ 步：

::: {.cols .vc}
::: {.col}
- **精确恢复连接：** 在 $300$ 个真实抽样和 $300$ 个生成抽样上评估，四个训练好的网络都跟上 $\lambda$ 的理论连接函数：
  - **逻辑斯谛：** 恒等 $D^\star(\lambda) = \lambda$
  - **最小二乘：** sigmoid $D^\star(\lambda) = \sigma(\lambda)$
  - **合页：** 阶跃函数 $D^\star(\lambda) = \operatorname{sign}(\lambda)$（在 $\lambda = 0$ 附近散得更开，那里 $[-1, 1]$ 里的任意 $D$ 都达到最优风险）
  - **正向 KL：** 平移后的直线 $T^\star(\lambda) = 1 + \lambda$
:::

::: {.col .fig .big}
@!objectives-critic-links-1
:::
:::
:::

::: {.slide title="积分概率度量（IPM）与 MMD（Integral Probability Metrics (IPMs) and MMD）"}
[约束评论家类]{.kicker}

$f$-散度把不受约束的评论家与非线性收益配在一起，**积分概率度量（IPM）**则在受约束的对称函数类 $\mathcal{F}$ 上使用线性收益 $\ell_p(t) = t$ 与 $\ell_q(t) = -t$：

::: {.cols .vc}
::: {.col}
- **IPM 的定义：**
  $$d_{\mathcal{F}}(p, q) = \sup_{T \in \mathcal{F}} \Big\{ \mathbb{E}_{x \sim p}\big[T(x)\big] - \mathbb{E}_{x' \sim q}\big[T(x')\big] \Big\}$$
- **最大均值差异（MMD；Gretton et al., 2012）：** 把 $\mathcal{F}$ 取成带正定核 $k(x, x')$ 的 RKHS 单位球（例如高斯 RBF $e^{-\|x - x'\|^2 / (2s^2)}$），得到不需要评论家网络的闭式平方距离：
  $$\mathrm{MMD}^2(p, q) = \mathbb{E}_{p,p}[k(x, \tilde{x})] + \mathbb{E}_{q,q}[k(x', \tilde{x}')] - 2\mathbb{E}_{p,q}[k(x, x')]$$
:::

::: {.col .fig}
@objectives-maximum-mean-discrepancy
:::
:::
:::

::: {.slide title="Wasserstein-1 距离与 Lipschitz 评论家（Wasserstein-1 Distance and Lipschitz Critics）"}
[最优运输对偶]{.kicker}

::: {.cols .vc}
::: {.col}
$$W_1(p, q) = \sup_{\|T\|_{\mathrm{Lip}} \le 1} \Big\{ \mathbb{E}_{x \sim p}\big[T(x)\big] - \mathbb{E}_{x' \sim q}\big[T(x')\big] \Big\}$$

- **Kantorovich--Rubinstein 对偶：** 把 IPM 的见证函数类 $\mathcal{F}$ 限制为 **1-Lipschitz 函数**（$|T(x) - T(y)| \le \|x - y\|$），恢复推土机距离 $W_1(p, q)$。
- **三种神经网络强制机制：** 权重裁剪（限制容量）、WGAN-GP 沿射线的梯度惩罚（双侧的单位斜率目标在 $q = p$ 处造出一道势垒），以及谱归一化（$W \leftarrow W/\sigma_{\max}(W)$）。
:::

::: {.col .fig}
@fig:ch16-gan-w1-lipschitz
:::
:::
:::

::: {.slide title="高维中的样本复杂度：MMD 对 W₁（Sample Complexity in High Dimensions: MMD vs. W₁）"}
[统计缩放的陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **固定核的 MMD（任意维数下 $O(n^{-1/2})$）：** 无偏的 U 统计量估计量 `mmd2_unbiased` 以与 $d_x$ 无关的参数速率 $O(n^{-1/2})$ 收敛。
- **经验的 $W_1$（$d_x > 2$ 时 $O(n^{-1/d_x})$）：** 真正的经验最优运输受维数灾难之害（Weed & Bach, 2019）；WGAN 在实践中能工作，是因为它光滑的神经网络架构充当参数化的见证函数。
- **变分 $f$-GAN 的方差爆炸：** 在正向 KL 对偶里，$e^{T^\star(x')-1} = p(x')/q(x')$ 的方差是 $\chi^2(p \,\|\, q)$，即使 $D_{\textrm{KL}}(p \,\|\, q) < \infty$ 它也可以发散。
:::

::: {.col .fig .big}
@fig:ch16-gan-sample-complexity
:::
:::
:::

::: {.slide title="总体散度的斜率与间隔（Population Divergence Slope vs. Separation）" layout="tight"}
[远离数据时的梯度]{.kicker}

::: {.cols .vc}
::: {.col}
比较一维单位方差高斯 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$ 在间隔 $\mu > 0$ 上的表现，可以看出每一种总体散度在分布分开时如何响应：

- **Wasserstein-1（$W_1(p, q) = \mu$）：** 在每一个间隔 $\mu$ 上保持常数的单位导数 $\frac{d}{d\mu}W_1 = 1$。
- **高斯核的 $\mathrm{MMD}^2$（带宽 $s = 4$）：**
  $$\mathrm{MMD}^2(\mu) = \frac{2s}{\sqrt{s^2 + 2}}\!\left(1 - \exp\!\left(-\frac{\mu^2}{2(s^2 + 2)}\right)\right)$$
  它的斜率在 $\mu = \sqrt{s^2 + 2} \approx 4.2$ 处达到峰值，然后在高斯尾部衰减。
- **Jensen--Shannon 的 $\mathrm{JS}(p, q)$：** 斜率从 $\mu = 1$ 时的 $0.20$ 降到 $\mu = 7$ 时的 $0.0013$，以及 $\mu = 20$ 时的 $1.5 \times 10^{-22}$。
:::

::: {.col}
@!objectives-divergence-against-separation
:::
:::
:::

::: {.slide title="支撑不相交时最优评论家的几何（Geometry of Optimal Critics on Disjoint Supports）"}
[为什么光滑的评论家能提供梯度]{.kicker}

![](../img/mdl-gan-critics-separated.svg){.nostretch width=82%}

- **左（不受约束的 JS 评论家 $\log(p/q)$）：** 在 $\operatorname{supp}(p)$ 上取 $+\infty$，在 $\operatorname{supp}(q)$ 上取 $-\infty$，两团云上的空间斜率都为零。
- **中（$W_1$ 的 Kantorovich 势）：** 把 $q$ 连到 $p$ 的单位斜率线性斜坡，在间隙上提供常数的恢复梯度。
- **右（MMD 见证函数 $w(x) = \mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$）：** 核凸起的光滑差，其尾部在与带宽 $s$ 相当的距离上朝 $p$ 倾斜。
:::

::: {.slide title="实现 MMD 与 WGAN-GP 梯度惩罚（Implementing MMD and WGAN-GP Gradient Penalties）" layout="tight"}
[代码原语]{.kicker}

`mmd2_loss` 把若干带宽上的 RBF 核加起来；`mmd2_median` 把其中一个带宽设成合并小批量的成对距离的中位数：

@-objectives-separated-start-losses[1-14]
:::

::: {.slide title="实现 MMD 与 WGAN-GP 梯度惩罚（续）（Implementing MMD and WGAN-GP Gradient Penalties (cont.)）" layout="tight"}
[代码原语]{.kicker}

`gradient_penalty` 在随机插值 $\tilde{x} = uX + (1 - u)X'$ 上计算双侧的 WGAN-GP 惩罚 $(|D'(x)| - 1)^2$，或单侧的 Lipschitz 惩罚 $\max(0, |D'(x)| - 1)^2$：

@objectives-separated-start-losses[15-]
:::

::: {.slide title="从分开的起点训练神经网络评论家（Trained Neural Critics from a Separated Start）" layout="code"}
[理论与神经网络实践]{.kicker}

我们拟合一个一维位置生成器 $q_\theta = \mathcal{N}(\theta, 1)$（$x' = \theta + z$），从 $\theta_0 = 6.0$ 出发去拟合 $p = \mathcal{N}(0, 1)$，对 $\theta$ 用普通 SGD（于是步长直接反映梯度大小），对着一个每步生成器更新 $5$ 次的两层 ReLU MLP 评论家：

@!objectives-separated-start-runs

::: {.d2l-note}
**为什么有限的神经网络评论家在逻辑斯谛和合页损失下也会动：** 尽管*不受约束*的最优合页评论家 $\operatorname{sign}(\lambda)$ 在两团云上都是平的，有限的 ReLU MLP 以斜率 $1.1\text{--}1.7$ 线性地跨过间隙插值。远处的生成器会移动，只要训练出的评论家在 $x'$ 处斜率非零，**并且**生成器损失不饱和（`logistic, NS` 在第 $400$ 步之前到达；`logistic, sat.` 停在 $5.76$）。
:::
:::

::: {.slide title="为什么双侧 WGAN-GP 在均衡处冲过头（Why Two-Sided WGAN-GP Overshoots at Equilibrium）"}
[单位斜率势垒的陷阱]{.kicker}

两支 $W_1$ 都在第 $500$ 步附近把生成器拉到 $|\theta| < 0.5$，然而每一次双侧的 `W1 + GP` 运行随后都冲过头（$|\theta| > 1.1$，直到 $> 7$），而每一次单侧的 `W1 + 1-sided GP` 运行都停在原点的 $0.06$ 之内：

@!objectives-separated-start-w1-critics

- **零斜率势垒：** 一旦 $\theta$ 越过 $0$，评论家必须把斜率 $D'$ 从负反转到正。因为双侧惩罚 $\gamma(|D'| - 1)^2$ 在 $D' = 0$ 处收取 $\gamma$，评论家要么困在旧的斜率符号上（把 $\theta$ 向外推），要么杀死所有隐藏 ReLU 单元（`active = 0`）。
- **单侧的补救：** 惩罚 $\gamma\max(0, |D'| - 1)^2$ 在 $|D'| \le 1$ 时不收费，使评论家斜率在 $q$ 到达 $p$ 时可以自由穿过零。
:::

::: {.slide title="在二维高斯混合上比较五种目标（Comparing Five Objectives on a 2D Gaussian Mixture）" layout="tight"}
[支撑重叠的基准]{.kicker}

::: {.cols .vc}
::: {.col}
当初值生成器已经与数据重叠时（我们的三分量二维高斯混合上 $\mathrm{JS}(p, q_0) = 0.529$ 奈特），我们在 $6{,}000$ 步交替更新上比较五种目标，每种三个种子：

- **五种非饱和目标都收敛：** 每一支都把 $\mathrm{JS}(p, q_t)$ 从 $0.529$ 奈特降到千分之几奈特或更低。
- **直接的多带宽 MMD（$s \in \{0.5, 1, 2\}$）：** 不需要评论家网络，最终拟合最紧（$0.0001$ 奈特）。
- **光滑连接与合页阶跃连接：** 逻辑斯谛、最小二乘与平方合页都达到 $\le 0.0024$ 奈特，而不连续的合页连接（$\operatorname{sign}\lambda$）停在略高处（$0.003\text{--}0.007$ 奈特）。
:::

::: {.col}
@!objectives-one-testbed-four-losses-6[out=2]
:::
:::
:::

::: {.slide title="在二维高斯混合上比较五种目标（续）（Comparing Five Objectives on a 2D Gaussian Mixture (cont.)）"}
[支撑重叠的基准]{.kicker}

对每个目标与每个种子，最后 $2{,}000$ 步的 JS 中位数，以及 JS 降到 $0.1$ 与 $0.01$ 以下的第一步：

@!objectives-one-testbed-four-losses-6[out=1]
:::

::: {.slide title="概念检查：散度、连接与评论家（Concept Check: Divergences, Links, and Critics）"}
[检查你的理解]{.kicker}

检验你对对抗目标与积分概率度量的理解：

1. **0--1 损失与正向 KL：** $0\text{--}1$ 分类损失的条件贝叶斯风险是 $L(\eta) = \min(\eta, 1 - \eta)$。它的贝叶斯风险差 $\Delta_\ell(p, q)$ 是什么？为什么没有任何对称的非负分类损失能计算正向 KL 散度 $D_{\textrm{KL}}(p \,\|\, q)$？
2. **MMD 梯度最大的距离：** 对一维单位高斯 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$，在带宽 $s = 4$ 的高斯 RBF 核下，梯度 $\frac{d}{d\mu}\mathrm{MMD}^2(p, q)$ 在哪个间隔 $\mu$ 最大？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $L(\frac{1}{2}) - \mathbb{E}_m[\min(\eta, 1 - \eta)]$ $= \frac{1}{2}\int |p - q|\,\frac{dx}{2}$ $= \mathbf{\frac{1}{2}\mathrm{TV}(p, q)}$（合页差的一半）。任何非负损失都有 $L(\eta) \ge 0$，因此它的差上界为 $\Delta_\ell(p, q) \le L(\frac{1}{2}) < \infty$，而 $D_{\textrm{KL}}(p \,\|\, q)$ 无界且不对称。
2. 把 $1 - \exp(-\mu^2 / (2(s^2 + 2)))$ 对 $\mu$ 求导，得到与 $\mu\exp(-\mu^2 / (2(s^2 + 2)))$ 成正比的量，它在 $\mu = \sqrt{s^2 + 2} = \sqrt{18} \approx \mathbf{4.24}$ 处达到峰值。
:::
:::

::: {.slide title="概念检查：散度、连接与评论家（续）（Concept Check: Divergences, Links, and Critics (cont.)）"}
[检查你的理解]{.kicker}

3. **为什么合页评论家仍能推动分开的生成器：** 在理论最优 $D^\star(x) = \operatorname{sign}(\lambda(x))$ 处，合页评论家除了决策边界上，导数处处为 $0$。为什么我们训练出的合页评论家仍把 $\theta_0 = 6$ 赶到 $0$？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. 用有限步训练的有限分段线性 ReLU 网络不会从 $+1$ 不连续地跳到 $-1$；它以斜率约 $1.1\text{--}1.7$ 线性地跨过两团云之间的间隙插值，线性生成器损失 $-D(x')$ 把这个斜率直接传给 $\theta$。
:::
:::

::: {.slide title="小结：对抗目标与散度（Summary: Adversarial Objectives and Divergences）"}
[要点]{.kicker}

| 目标族 | 评论家损失 / 约束 | 总体差异 | 最优评论家 $D^\star$ | 支撑分开时的表现 |
| :--- | :--- | :--- | :--- | :--- |
| **逻辑斯谛（非饱和）** | $\operatorname{softplus}(-D(x)) + \operatorname{softplus}(D(x'))$ | $\mathrm{JS}(p, q)$（$G$ 下降 $2\,D_{\textrm{KL}}(m \,\|\, p)$） | $\lambda(x) = \log \frac{p(x)}{q(x)}$ | 总体 $\mathrm{JS}$ 饱和；神经网络评论家 + $w_{\textrm{ns}}$ 推动 $G$ |
| **最小二乘（LSGAN）** | $\frac{1}{2}(D(x) - 1)^2 + \frac{1}{2}D(x')^2$ | $\frac{1}{8}\int \frac{(p - q)^2}{p + q}$（$\frac{1}{4}\chi^2(p \,\|\, m)$） | $\sigma(\lambda(x)) = \frac{p(x)}{p(x) + q(x)}$ | 有界连接 $\sigma(\lambda) \in (0, 1)$ 在远处的尾部变平 |
| **合页 / 平方合页** | $\max(0, 1 - D(x)) + \max(0, 1 + D(x'))$ | $\mathrm{TV}(p, q)$（平方合页则为 $\chi^2(p \,\|\, m)$） | $\operatorname{sign}(\lambda(x))$（或 $\tanh \frac{\lambda}{2}$） | 配上 $\kappa$-Lipschitz 评论家时，线性斜率延伸到 $2/\kappa$ |
:::

::: {.slide title="小结：对抗目标与散度（续）（Summary: Adversarial Objectives and Divergences (cont.)）"}
[要点]{.kicker}

| 目标族 | 评论家损失 / 约束 | 总体差异 | 最优评论家 $D^\star$ | 支撑分开时的表现 |
| :--- | :--- | :--- | :--- | :--- |
| **$f$-GAN 对偶界** | $-\mathbb{E}_p[T(x)] + \mathbb{E}_q[f^*(T(x'))]$ | 任意 $f$-散度 $D_f(p \,\|\, q)$ | $f'(p(x)/q(x))$ | 可以瞄准正向 KL（$1 + \lambda$），但估计量方差高 |
| **核 MMD** | 闭式 U 统计量（无评论家网络） | RKHS 球中的 $\mathrm{MMD}^2(p, q)$ | 见证函数 $\mathbb{E}_p[k(x, \cdot)] - \mathbb{E}_q[k(x, \cdot)]$ | 任意维数下 $O(n^{-1/2})$；强斜率保持到带宽 $s$ |
| **Wasserstein-1（$W_1$）** | $\mathbb{E}_q[T(x')] - \mathbb{E}_p[T(x)]$ + Lipschitz 正则 | $W_1(p, q)$（推土机距离） | Kantorovich 势（$\|\nabla T^\star\| = 1$） | 所有距离上单位斜率；双侧 GP 在 $q = p$ 处冲过头 |
:::
