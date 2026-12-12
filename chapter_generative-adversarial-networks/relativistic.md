# 相对目标（Relativistic Objectives）
:label:`sec_gan_relativistic`

标准的分类器评论家（critic）把每个样本（sample）对着一个固定的零阈值来打分（$D(x') > 0$）。然而在许多设定里，成对比较比绝对分数更自然——很像 Bradley--Terry 偏好模型（:numref:`sec_regularized`），它们把两个候选之间的分数差变成获胜概率。:citet:`Jolicoeur-Martineau.2019` 引入了*相对的*（relativistic）GAN 评论家：取一个真实样本 $x \sim p$ 和一个生成样本 $x' \sim q$，由它们的分数差 $D(x) - D(x')$ 预测哪一个是真实的。

我们在 :numref:`sec_gan_convergence` 里构建、并在本章其余部分使用的 R3GAN 配方依赖这个成对目标，因此这里分析三个问题：

1. 最优的成对排序评论家是否仍然恢复对数密度比（log density ratio）$\lambda(x) = \log(p(x)/q(x))$？
2. 成对目标在其最优点度量的是哪一种散度（divergence），它与 $\mathrm{JS}(p, q)$ 相比如何？
3. 在什么条件下，成对排序能消除模式丢弃（mode dropping）的局部极小？

```{.python .input #relativistic-relativistic-objectives}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #relativistic-relativistic-objectives}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #relativistic-relativistic-objectives-1}
%%tab pytorch, jax
import itertools
```

## 给配对打分（Scoring Pairs）

### Bradley--Terry 配对评论家（The Bradley–Terry Pairing Critic）

给定独立的一对 $(x, x')$，$x \sim p$、$x' \sim q$，*相对配对*（relativistic pairing）目标（RpGAN，:citet:`Jolicoeur-Martineau.2019,Jolicoeur-Martineau.2020`）用 Bradley--Terry 似然 $\sigma(D(x) - D(x'))$ 来建模 $x$ 比 $x'$ 更真实的概率 :cite:`Bradley.Terry.1952`：

$$
\Phi(D) \;=\; \mathbb{E}_{x \sim p,\; x' \sim q}\big[\log \sigma\big(D(x) - D(x')\big)\big].
$$
:eqlabel:`eq_gan_rp`

评论家最大化 $\Phi(D)$（最小化 $-\Phi(D)$）。在一个小批量（minibatch）上，`rpgan_loss_D` 对对齐的配对 $(x_i, x'_i)$ 平均 $-\log \sigma(D(x_i) - D(x'_i)) = \operatorname{softplus}(D(x'_i) - D(x_i))$，而 `rpgan_loss_G` 通过交换自变量实现非饱和（non-saturating）生成器损失：

```{.python .input #relativistic-the-bradley-terry-critic}
%%tab pytorch
#@save
def rpgan_loss_D(critic, real, fake):
    """Relativistic pairing critic loss -E[log sigma(D(x) - D(x'))]."""
    return F.softplus(critic(fake) - critic(real)).mean()

#@save
def rpgan_loss_G(critic, real, fake):
    """Non-saturating pairing loss for the generator."""
    return F.softplus(critic(real) - critic(fake)).mean()
```

```{.python .input #relativistic-the-bradley-terry-critic}
%%tab jax
#@save
def rpgan_loss_D(critic, real, fake):
    """Relativistic pairing critic loss -E[log sigma(D(x) - D(x'))]."""
    return jax.nn.softplus(critic(fake) - critic(real)).mean()

#@save
def rpgan_loss_G(critic, real, fake):
    """Non-saturating pairing loss for the generator."""
    return jax.nn.softplus(critic(real) - critic(fake)).mean()
```

### 移位不变性与最优评论家（Shift Invariance and the Optimal Critic）
:label:`subsec_gan_rp_optimal_critic`

单样本分类器的零阈值由对数损失（log loss）固定，成对排序目标则只依赖于差 $D(x) - D(x')$（:numref:`fig_gan_pairing`）。给 $D$ 加上任何常数 $b$，都有 $\Phi(D + b) = \Phi(D)$ 不变。因此单个分数 $D(x')$ 的符号是任意的；自然的准确率指标是成对排序准确率（ranking accuracy）$P(D(x) > D(x'))$。

![单样本阈值（左）与成对差分打分（右）。把全部评论家分数平移一个常数 $b$，会改变相对零的单样本分类，但成对差分 $D(x) - D(x')$ 保持不变。](../img/mdl-gan-pairing.svg)
:label:`fig_gan_pairing`

在单样本对数损失目标里，最大化 $V(D)$ 在各个 $x$ 上逐点解开。在 :eqref:`eq_gan_rp` 中，所有点通过差 $D(x) - D(x')$ 耦合在一起，但凹性仍然给出闭式最优。

**命题（Proposition）。** *$\Phi(D)$ 对 $D$ 是凹的；当 $p$ 与 $q$ 有相同的支撑（support）时，它被 $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$ 最大化，并且在加性常数的意义下唯一。*

**证明（Proof）。** 因为 $D \mapsto D(x) - D(x')$ 是线性的，而 $\log \sigma$ 严格凹，$\Phi(D)$ 对 $D$ 是凹的，对分数差则严格凹。对 $\Phi(D)$ 取关于 $D(t)$ 的泛函导数（$t$ 既作为真实样本 $x$ 出现，也作为生成样本 $x'$ 出现），并用 $\tfrac{d}{du} \log \sigma(u) = \sigma(-u)$，得到：

$$
\begin{aligned}
\frac{\delta \Phi}{\delta D(t)}
&= p(t)\, \mathbb{E}_{x' \sim q}\big[\sigma(D(x') - D(t))\big] \\
&\quad - q(t)\, \mathbb{E}_{x \sim p}\big[\sigma(D(t) - D(x))\big].
\end{aligned}
$$
:eqlabel:`eq_gan_rp_stationarity`

在 $D = \lambda = \log \rho$（其中 $\rho = p/q$）处求值，得到 $\sigma(\lambda(x') - \lambda(t)) = \rho(x')/(\rho(x') + \rho(t))$。利用 $q\rho = p$，:eqref:`eq_gan_rp_stationarity` 中的两项都等于 $p(t) \int \frac{p(x)}{\rho(x) + \rho(t)}\,dx$，因此处处 $\frac{\delta \Phi}{\delta D(t)} = 0$。由 $\log \sigma$ 对分数差的严格凹性，$D^\star = \lambda + c$ 是在常数平移 $c$ 意义下的唯一最大化元。$\blacksquare$

## 配对散度（The Pairing Divergence）

### 一个两状态的例子（A Two-State Example）

为了看出 $\Phi(D)$ 的最优值与 Jensen--Shannon 散度的关系，考虑两状态空间 $\{0, 1\}$，$p = (0.8, 0.2)$，$q = (0.2, 0.8)$。真实样本在前的有序对 $(a_1, a_2)$ 服从乘积分布（product distribution）$P(a_1, a_2) = p(a_1)q(a_2)$，真实样本在后的配对则服从 $Q(a_1, a_2) = q(a_1)p(a_2)$：

| 配对 $(a_1, a_2)$ | $(0, 0)$ | $(1, 1)$ | $(0, 1)$ | $(1, 0)$ |
|:--|:--|:--|:--|:--|
| $P = p \otimes q$（真实在前） | 0.16 | 0.16 | 0.64 | 0.04 |
| $Q = q \otimes p$（真实在后） | 0.16 | 0.16 | 0.04 | 0.64 |

打平的配对 $(0, 0)$ 与 $(1, 1)$ 不携带哪一个元素为真实的信息，而混合配对 $(0, 1)$ 与 $(1, 0)$ 以后验概率 $0.64/(0.64 + 0.04) = 16/17 \approx 0.94$ 认出真实元素（只观察单个样本时是 $0.80$）。在最优分数差 $d = D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$ 处，相对随机猜测（$\Phi(0) = -\log 2$）的增益是 $\sup_D \Phi(D) + \log 2 = 0.68\big(\log 2 - H_b(\tfrac{1}{17})\big) \approx 0.319$ 奈特——比 $\mathrm{JS}(p, q) = \log 2 - H_b(0.8) \approx 0.193$ 奈特大 $1.66$ 倍，并且恰好等于两个配对分布 $P$ 与 $Q$ 之间的 $\mathrm{JS}(P, Q)$：

```{.python .input #relativistic-two-atoms-by-hand}
%%tab pytorch, jax
def entropy(v):
    v = v[v > 0]                       # the convention 0 log 0 = 0
    return -(v * np.log(v)).sum()

def js(a, b):
    return entropy((a + b) / 2) - (entropy(a) + entropy(b)) / 2

p, q = np.array([0.8, 0.2]), np.array([0.2, 0.8])
P, Q = np.outer(p, q), np.outer(q, p)  # P[i, j]: real sample at i, generated at j
lam = np.log(p / q)                    # the optimal critic: lam[0] - lam[1] = log 16
U = lam[:, None] - lam[None, :]        # U[i, j] = D(i) - D(j)
phi = (P * -np.logaddexp(0, -U)).sum() # Phi = E_P[log sigma(D(a_1) - D(a_2))]
print(f'JS(p, q) = {js(p, q):.3f}   JS(P, Q) = {js(P.ravel(), Q.ravel()):.3f}   '
      f'sup Phi + log 2 = {phi + np.log(2):.3f}')
```

### 提升到乘积测度（Lifting to Product Measures）

把有序对 $(a_1, a_2) \in \mathcal{X} \times \mathcal{X}$ 看成从 $P = p \otimes q$（真实在前）或从 $Q = q \otimes p$（真实在后）抽出的一次观测，再考虑 :numref:`sec_basic_gan` 的标准对数损失目标在 $\mathcal{X} \times \mathcal{X}$ 上、配上配对评论家 $\mathcal{D}(a_1, a_2)$，就可以一般地证明这个等价：

$$
\begin{aligned}
V_{P,Q}(\mathcal{D})
&= \mathbb{E}_{(a_1, a_2) \sim P}\big[\log \sigma(\mathcal{D}(a_1, a_2))\big] \\
&\quad + \mathbb{E}_{(a_1, a_2) \sim Q}\big[\log \sigma(-\mathcal{D}(a_1, a_2))\big].
\end{aligned}
$$

**引理（提升到乘积空间）（Lemma (Lifting to Product Space)）。** *设 $P = p \otimes q$、$Q = q \otimes p$。则：*

1. *乘积空间上的对数密度比加性地分开：$\log \frac{dP}{dQ}(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$。*
2. *每一个反对称的差分评论家 $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$ 都满足 $V_{P,Q}(\mathcal{D}) = 2\,\Phi(D)$。*
3. *把 $\mathcal{D}$ 限制为差分评论家 $D(a_1) - D(a_2)$ 并不降低上确界：$\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = \sup_{D} V_{P,Q}\big(D(a_1) - D(a_2)\big)$。*

**证明（Proof）。** (1) 直接由 $\frac{dP}{dQ}(a_1, a_2) = \frac{p(a_1)q(a_2)}{q(a_1)p(a_2)} = \frac{\rho(a_1)}{\rho(a_2)}$ 得到。对 (2)，在 $Q$ 下 $(a_1, a_2) \sim q \otimes p$，且 $-\mathcal{D}(a_1, a_2) = D(a_2) - D(a_1)$，因此 $V_{P,Q}(\mathcal{D})$ 里的两个期望都等于 $\Phi(D)$。对 (3)，$V_{P,Q}(\mathcal{D})$ 的无约束最大化元是 $\mathcal{D}^\star(a_1, a_2) = \log \frac{dP}{dQ}(a_1, a_2)$，由 (1) 它已经具有差分形式 $\lambda(a_1) - \lambda(a_2)$。$\blacksquare$

（请注意，性质 3 专门依赖逻辑斯谛收益的对数连接；对最小二乘等其他收益，最优配对评论家是 $\lambda(a_1) - \lambda(a_2)$ 的一个非线性函数，并不能加性分开；见练习 :exref:`ex_relativistic-separability-choice-loss-replace`。）

**定理（Theorem）。** *校准后的配对散度 $d_{\mathrm{Rp}}(p, q) := \sup_D \Phi(D) + \log 2$ 满足*

$$
\begin{aligned}
d_{\mathrm{Rp}}(p, q)
&= \mathrm{JS}\big(p \otimes q,\; q \otimes p\big) \\
&= H\Big(\tfrac{1}{2}\big(p \otimes q + q \otimes p\big)\Big) - H(p) - H(q).
\end{aligned}
$$
:eqlabel:`eq_gan_rp_value`

**证明（Proof）。** 把提升引理的第 2、3 部分与 Jensen--Shannon 极小极大恒等式 $\sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$（:numref:`sec_basic_gan`）合在一起，得到 $2\sup_D \Phi(D) = \sup_{\mathcal{D}} V_{P,Q}(\mathcal{D}) = 2\,\mathrm{JS}(P, Q) - 2\log 2$，这证明了第一个等式。再用熵差恒等式 $\mathrm{JS}(P, Q) = H(\tfrac{1}{2}(P + Q)) - \tfrac{1}{2}(H(P) + H(Q))$（:numref:`sec_basic_gan`），以及 $H(p \otimes q) = H(q \otimes p) = H(p) + H(q)$，得到第二个等式。$\blacksquare$

把 $D^\star = \lambda$ 直接代入 :eqref:`eq_gan_rp`，也得到显式的期望形式：

$$
\begin{aligned}
d_{\mathrm{Rp}}(p, q)
&= \log 2 - \mathbb{E}_{x \sim p,\; x' \sim q}\Big[\log\Big(1 + \frac{q(x)\, p(x')}{p(x)\, q(x')}\Big)\Big],
\end{aligned}
$$
:eqlabel:`eq_gan_rp_explicit`

配对空间上的互信息恒等式 $\mathrm{JS}(P, Q) = I((a_1, a_2); y)$（:numref:`sec_basic_gan`）表明，对一个随机排序的配对 $(a_1, a_2)$ 及其顺序标签 $y \in \{0, 1\}$，

$$
\begin{aligned}
d_{\mathrm{Rp}}(p, q) &= I\big((a_1, a_2);\, y\big) = \log 2 - H\big(y \mid a_1, a_2\big).
\end{aligned}
$$
:eqlabel:`eq_gan_rp_mi`

### 信息界（Information Bounds）
:label:`subsec_gan_rp_bounds`

用 :eqref:`eq_gan_rp_mi`，可以把 $d_{\mathrm{Rp}}(p, q)$ 直接联系到 $\mathrm{JS}(p, q)$。随机排序的配对里，每一个边际元素 $a_k$ 的分布是 $m = (p+q)/2$，关于顺序标签 $y$ 携带 $I(a_k; y) = \mathrm{JS}(p, q)$ 奈特；而给定 $y$ 时 $a_1$ 与 $a_2$ 条件独立（$H(a_2 \mid a_1, y) = H(a_2 \mid y)$）。由互信息的链式法则：

$$
\begin{aligned}
d_{\mathrm{Rp}}(p, q) &= I(a_1; y) + I(a_2; y \mid a_1) \\
&= I(a_1; y) + I(a_2; y) - I(a_1; a_2) \\
&= 2\, \mathrm{JS}(p, q) - I(a_1; a_2).
\end{aligned}
$$

因为 $I(a_2; y \mid a_1) \geq 0$、$I(a_1; a_2) \geq 0$，并且 $d_{\mathrm{Rp}}(p, q) \leq \log 2$，我们得到紧的夹逼界：

$$
\begin{aligned}
\mathrm{JS}(p, q) &\leq d_{\mathrm{Rp}}(p, q) \leq \min\big(2\,\mathrm{JS}(p, q),\, \log 2\big).
\end{aligned}
$$

靠近均衡（$q \to p$）时，$I(a_1; a_2)$ 对 $p - q$ 是四阶的，而 $\mathrm{JS}(p, q)$ 是二阶的，因此 $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$（练习 :exref:`ex_relativistic-gap-twice-js`）。当 $p$ 与 $q$ 支撑不相交时，$\mathrm{JS}(p, q)$ 与 $d_{\mathrm{Rp}}(p, q)$ 都饱和在 $\log 2$。

## 排序与模式覆盖（Ranking and Mode Coverage）

### 相对的秩权重（The Relativistic Rank Weight）

把 $\Phi(D)$ 经由 $x' = G(z)$ 对生成器参数 $\theta$ 求导，得到：

$$
\begin{aligned}
\nabla_\theta \Phi &= -\,\mathbb{E}_{z}\big[w_{\textrm{Rp}}(G(z))\, \nabla_\theta D(G(z))\big], \\
w_{\textrm{Rp}}(x') &= \mathbb{E}_{x \sim p}\big[\sigma\big(D(x') - D(x)\big)\big].
\end{aligned}
$$
:eqlabel:`eq_gan_rp_weights`

在饱和的零和表述里（最小化 $\Phi$），每一个生成样本都沿 $\nabla_\theta D(G(z))$ 被推，权重为 $w_{\textrm{Rp}}(x')$——$x'$ 胜过随机抽出的真实样本 $x \sim p$ 的软化概率。在非饱和表述里（`rpgan_loss_G`，最小化 $-\mathbb{E}[\log \sigma(D(x') - D(x))]$），权重变成 $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x) - D(x'))]$。与只把 $D(x')$ 和零比较的单样本权重 $\sigma(\pm D(x'))$ 不同，相对权重把 $D(x')$ 与真实分数 $D(x)$ 的分布比较，并且对 $D$ 的常数移位不变。

### 固定配对与全配对的景观（Fixed-Pairing versus All-Pairs Landscapes）
:label:`subsec_gan_rp_landscapes`

成对排序是否消除模式丢弃的局部极小？:citet:`Sun.Fang.Schwing.2020` 分析了离散设定：$n$ 个互不相同的真实点 $x_1, \ldots, x_n$，以及 $n$ 个可自由移动的生成点 $x'_1, \ldots, x'_n$，在精确的最优响应评论家 $D$ 上取值：

$$
\begin{aligned}
\mathcal{E}_{\mathrm{GAN}} &= \sup_D \tfrac{1}{2n} \textstyle\sum_{i} \big[\log \sigma(D(x_i)) + \log \sigma(-D(x'_i))\big],\\
\mathcal{E}_{\mathrm{diag}} &= \sup_D \tfrac{1}{n} \textstyle\sum_{i} \log \sigma\big(D(x_i) - D(x'_i)\big),\\
\mathcal{E}_{\mathrm{all}} &= \sup_D \tfrac{1}{n^2} \textstyle\sum_{i, j} \log \sigma\big(D(x_i) - D(x'_j)\big).
\end{aligned}
$$
:eqlabel:`eq_gan_rp_landscape`

这里 $\mathcal{E}_{\mathrm{GAN}}$ 是经典的单样本目标，$\mathcal{E}_{\mathrm{diag}}$ 是*固定配对*目标（真实点 $x_i$ 永久地与生成点 $x'_i$ 配对），$\mathcal{E}_{\mathrm{all}}$ 则对全部 $n^2$ 个真实–生成配对取平均。所有 $x'_i$ 都落在真实点上、但至少有两个重合（于是某个真实点没被覆盖）的构型，称为一次*碰撞*。:citet:`Sun.Fang.Schwing.2020` 证明，每一次碰撞（共 $n^n - n!$ 个）都是 $\mathcal{E}_{\mathrm{GAN}}$ 的严格局部极小，而 $\mathcal{E}_{\mathrm{diag}}$ 从每一次碰撞都有一条不增的逃逸路径，通向全局极小 $-\log 2$。

对 $n = 2$ 与 $n = 3$ 可以直接核验。用经验分布 $\hat p$ 与 $\hat q$，$\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat p, \hat q) - \log 2$，$\mathcal{E}_{\mathrm{all}} = \mathrm{JS}(\hat p \otimes \hat q, \hat q \otimes \hat p) - \log 2$，而 $\mathcal{E}_{\mathrm{diag}}$ 等于 $-\log 2$ 乘以落在环上的有向边 $i \to \text{gen}[i]$ 所占的比例（练习 :exref:`ex_relativistic-random-repairing`）。

```{.python .input #relativistic-paired-landscapes-1}
%%tab pytorch, jax
def on_cycle(i, gen):
    """Does the arrow from real point i to its partner's position close a cycle?"""
    j = gen[i]
    for _ in range(len(gen)):
        if j == i:
            return True
        if j not in range(len(gen)):  # a position that holds no data point
            return False
        j = gen[j]                    # follow the arrow of the real point at j
    return False

def losses(gen):
    """Best-response classical, all-pairs and paired losses of a configuration."""
    n = len(gen)
    support = sorted(set(range(n)) | set(gen))
    p_hat = np.isin(support, range(n)) / n
    q_hat = np.array([gen.count(s) for s in support]) / n
    P, Q = np.outer(p_hat, q_hat).ravel(), np.outer(q_hat, p_hat).ravel()
    paired = -np.log(2) * np.mean([on_cycle(i, gen) for i in range(n)])
    return np.array([js(p_hat, q_hat) - np.log(2), js(P, Q) - np.log(2), paired])

print('gen         classical, all pairs, paired: nats, multiples of log 2')
for gen in ([0, 0], [0, 0.1]):   # both on x_1; then x'_2 steps off it
    value = losses(gen)
    print(f'{str(gen):12s}{np.round(value, 3)}  {np.round(value / np.log(2), 2)}')
```

把 $x'_2$ 从 $0$ 移到 $0.1$，抬高了经典损失与全配对损失（确认碰撞 `[0, 0]` 对二者都是严格局部极小），而固定配对损失停在 $-\frac{1}{2}\log 2$ 不变。为了系统地检查全部 $n^n$ 个构型，`count_bad_minima(n)` 把每一个指派对着来自 `small_moves(gen)` 的局部扰动来检验：

```{.python .input #relativistic-paired-landscapes-2}
%%tab pytorch, jax
def small_moves(gen):
    """Each generated point stays or steps to one of n fresh positions next to it."""
    n = len(gen)
    for steps in itertools.product(range(n + 1), repeat=n):
        if any(steps):
            yield [g + k / 10 if k else g for g, k in zip(gen, steps)]

def count_bad_minima(n):
    """Suboptimal strict local minima among the assignments, per loss."""
    best, count = losses(list(range(n))), np.zeros(3, dtype=int)
    for gen in itertools.product(range(n), repeat=n):
        value = losses(list(gen))
        rises = np.all([losses(m) > value + 1e-9 for m in small_moves(list(gen))],
                       axis=0)
        count += rises & (value > best + 1e-9)
    return count
```

对 $n \in \{2, 3\}$ 运行 `count_bad_minima`，把每种目标下次优的严格局部极小个数与理论碰撞数 $n^n - n!$ 比较：

```{.python .input #relativistic-paired-landscapes-3}
%%tab pytorch, jax
for n in (2, 3):
    c = count_bad_minima(n)
    print(f'n = {n}: classical {c[0]}, all pairs {c[1]}, paired {c[2]};  '
          f'n^n - n! = {n**n - math.factorial(n)}')
```

关键在于，枚举表明：固定耦合损失 $\mathcal{E}_{\mathrm{diag}}$ 的碰撞极小个数为零，而全配对损失 $\mathcal{E}_{\mathrm{all}}$ 拥有全部 $n^n - n!$ 个碰撞极小——与 $\mathcal{E}_{\mathrm{GAN}}$ 一样。因为标准的小批量训练在每一步都重新抽取独立的真实小批量与生成小批量，它对随机配对的期望目标是 $\mathcal{E}_{\mathrm{all}}$，不是 $\mathcal{E}_{\mathrm{diag}}$（练习 :exref:`ex_relativistic-random-repairing`）。因此 :citet:`Sun.Fang.Schwing.2020` 的景观定理只适用于固定的一一耦合，小批量 RpGAN 在模式覆盖上的任何好处都必须用实验检验（:numref:`sec_gan_convergence`）。

### 训练中的饱和配对与非饱和配对（Saturating versus Non-Saturating Pairing in Training）
:label:`subsec_gan_rp_trained`

饱和的生成器损失（$\Phi$）与非饱和的生成器损失（`rpgan_loss_G`）共享全局极小 $q = p$。当 $p$ 与 $q$ 已经重叠时，如 :numref:`subsec_gan_objectives_testbed` 的三模式高斯混合基准，两种变体都收敛到千分之几奈特之内：

```{.python .input #relativistic-pairing-on-the-mixture-testbed}
%%tab pytorch, jax
scores = lambda s: s   # train_toy passes scores, so the critic is the identity
arms = {'non-saturating': (lambda r, f: d2l.rpgan_loss_D(scores, r, f),
                           lambda r, f: d2l.rpgan_loss_G(scores, r, f)),
        'saturating': (lambda r, f: d2l.rpgan_loss_D(scores, r, f),
                       lambda r, f: -d2l.rpgan_loss_D(scores, r, f))}

def first_step_below(trace, level=0.01, every=200):
    below = np.flatnonzero(trace < level)
    return f'{every * below[0]:5d}' if len(below) else ' none'

print('pairing critic; generator loss, runs 0, 1, 2')
for name, (critic_loss, gen_loss) in arms.items():
    traces = [d2l.train_toy(critic_loss, gen_loss, seed) for seed in range(3)]
    medians = ' '.join(f'{np.median(t[-2000 // 200:]):.4f}' for t in traces)
    firsts = ' '.join(first_step_below(t) for t in traces)
    print(f'{name:15s} median JS {medians}   first JS < 0.01 {firsts}')
```

两支都拟合到千分之几奈特或更低。非饱和的运行在第 $2{,}200$ 到 $2{,}600$ 步之间越过 $0.01$ 奈特，和 :numref:`sec_gan_objectives` 的逻辑斯谛损失一样，因此配对在拟合上没有损失；饱和的那一支权重在数据附近并不小，每一次运行都更早越过，在第 $1{,}800$ 步。

然而，当生成器从远离数据处出发时（:numref:`subsec_gan_objectives_separated_start` 里 `d2l.train_shift` 的 $\theta_0 = 6$），每一个生成样本的排序都远低于每一个真实样本（$D(x') \ll D(x)$），把饱和的秩权重 $w_{\textrm{Rp}}(x')$ 赶到零：

```{.python .input #relativistic-pairing-on-the-separated-start}
%%tab pytorch, jax
steps = (0, 100, 300, 1000, 1500)
print(f'{"":20s}|gradient|   theta at steps {steps}   first |theta| < 0.5')
for name, (critic_loss, gen_loss) in arms.items():
    for seed in range(3):
        thetas, grads, _ = d2l.train_shift(critic_loss, gen_loss, seed)
        hit = np.flatnonzero(np.abs(thetas) < 0.5)
        print(f'{name:15s} {seed}   {np.median(np.abs(grads[:100])):8.3f}   '
              + ''.join(f'{thetas[t]:7.2f}' for t in steps) + '   '
              + (f'{hit[0]:5d}' if len(hit) else 'not reached'))
```

从 $\theta_0 = 6$ 出发，饱和配对生成器的梯度中位数低于 $5 \times 10^{-4}$，经过 $1{,}500$ 步仍卡在 $\theta \approx 6.00$；而非饱和配对生成器（`rpgan_loss_G`）得到约 $3$ 的梯度，所有种子都在大约第 330 步达到 $|\theta| < 0.5$。因此本章其余部分都使用非饱和的配对损失。

## 小结

相对配对目标（RpGAN）最大化把真实样本排在生成样本之上的 Bradley--Terry 对数似然 $\Phi(D) = \mathbb{E}_{x \sim p, x' \sim q}[\log \sigma(D(x) - D(x'))]$，在相差一个加性常数的意义下恢复对数密度比 $D^\star(x) = \lambda(x) = \log(p(x)/q(x))$。把 $(a_1, a_2)$ 提升到乘积空间 $\mathcal{X} \times \mathcal{X}$，表明校准后的最优值 $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ 等于 $\mathrm{JS}(p \otimes q, q \otimes p) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$，它满足 $\mathrm{JS}(p, q) \leq d_{\mathrm{Rp}}(p, q) \leq \min(2\,\mathrm{JS}(p, q), \log 2)$。永久的一一耦合 $\mathcal{E}_{\mathrm{diag}}$ 在最优响应评论家处消除离散的模式丢弃碰撞极小，但独立地重新抽取小批量会平均回全配对目标 $\mathcal{E}_{\mathrm{all}}$，那些极小仍然留下。最后，当生成样本远离数据时，饱和的秩权重 $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ 消失，而非饱和权重 $1 - w_{\textrm{Rp}}(x')$ 停在 $1$ 附近，保住生成器梯度。

## 练习

1. [code] **饱和与非饱和的秩权重。** 考虑一个五状态的离散空间，数据分布 $p = (0.35, 0.25, 0.20, 0.12, 0.08)$，生成器分布 $q = (0.02, 0.05, 0.13, 0.30, 0.50)$。
    1. 用两状态那一格里的 `js` 计算 $\mathrm{JS}(p, q)$ 与 $d_{\mathrm{Rp}}(p, q)$，验证 25 个配对状态上的 $\mathrm{JS}(P, Q)$ 与 $D = \lambda$ 处的 $\sup_D \Phi(D) + \log 2$ 相符（约 $0.234$ 与 $0.377$）。
    1. 在 $D = \lambda$ 下，于每一个状态计算饱和权重 $w_{\mathrm{Rp}}$（:eqref:`eq_gan_rp_weights`）与非饱和权重 $1 - w_{\mathrm{Rp}}$，并比较它们的 $q$-期望。
    1. 在 $D = \lambda$ 处证明 $\mathbb{E}_{x' \sim q}[w_{\mathrm{Rp}}(x')] = \iint \frac{P Q}{P + Q}\, da_1\, da_2 \leq \tfrac12$，等号当且仅当 $q = p$，并且当 $p$ 与 $q$ 的支撑分开时它消失。
    1. 用配对评论家和两种生成器损失，从初始偏移 `theta0` $\in \{1, 2, 3, 4\}$ 运行 `d2l.train_shift`（每种三个种子），找出饱和生成器停住的那个间隔。
   :exlabel:`ex_relativistic-zero-sum-weights`

1. **$d_{\mathrm{Rp}}$ 与 $2\,\mathrm{JS}(p, q)$ 之间的间隙。** ● 考虑 :eqref:`eq_gan_rp_mi` 里随机排序的配对 $(a_1, a_2)$ 及其顺序标签 $y$。
    1. 证明给定 $y$ 时 $a_1$ 与 $a_2$ 条件独立，并且对 $k \in \{1, 2\}$ 有 $I(a_k; y) = \mathrm{JS}(p, q)$。
    1. 当 $p$ 与 $q$ 支撑不相交时，从配对混合 $\tfrac12(P + Q)$ 直接计算 $I(a_1; a_2)$，并验证 $I(a_1; a_2) = \mathrm{JS}(p, q) = \log 2$。
    1. 对局部扰动 $q = p\,(1 + \epsilon v)$ 且 $\mathbb{E}_p[v] = 0$，证明 $\mathrm{JS}(p, q) = \Theta(\epsilon^2)$，而 $I(a_1; a_2) = \Theta(\epsilon^4)$，因此当 $\epsilon \to 0$ 时 $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) \to 2$。
    1. 在练习 :exref:`ex_relativistic-zero-sum-weights` 的五状态分布上，数值验证 $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$。
   :exlabel:`ex_relativistic-gap-twice-js`

1. **两个高斯。** 设 $p = \mathcal{N}(0, I_d)$，$q = \mathcal{N}(\mu, I_d)$，定义在 $\mathbb{R}^d$ 上。
    1. 证明 $\lambda(x)$ 对 $x$ 是仿射的，并且 :eqref:`eq_gan_rp_explicit` 里的 $u = \lambda(x') - \lambda(x)$ 是高斯的；求出它的均值与方差。
    1. 把 $\mathrm{JS}(p, q)$ 写成同样的形式，并找出缩放常数 $c$，使对所有 $\mu$ 都有 $\mathrm{JS}\big(p, \mathcal{N}(c\mu, I_d)\big) = d_{\mathrm{Rp}}(p, q)$。
    1. 对 $\|\mu\| \in \{0.1, 1, 2, 4\}$ 用一维求积计算 $d_{\mathrm{Rp}}(p, q)$ 与 $\mathrm{JS}(p, q)$，并把它们的比与局部极限、大间隔极限比较。
   :exlabel:`ex_relativistic-two-gaussians`

1. **配对评论家的可分性。** ● 把 :eqref:`eq_gan_rp` 里的 $\log \sigma$ 换成一般的凹收益 $\ell$，得到 $\Phi_\ell(D) = \mathbb{E}_{x \sim p, x' \sim q}[\ell(D(x) - D(x'))]$。
    1. 对最小二乘收益 $\ell(t) = -(1 - t)^2$，证明 $\mathcal{X} \times \mathcal{X}$ 上不受约束的最优配对评论家是 $2\eta - 1 = \tanh\big(\tfrac{\lambda(a_1) - \lambda(a_2)}{2}\big)$，其中 $\eta = P/(P + Q)$，它不能加性地分成 $D(a_1) - D(a_2)$。
    1. 在练习 :exref:`ex_relativistic-zero-sum-weights` 的五状态例子上，计算不受约束的配对最优与 $\sup_{D \in \mathbb{R}^5} 2\,\Phi_\ell(D)$ 之间的间隙。
    1. 在逻辑斯谛收益与不平衡的顺序先验 $\alpha \neq \tfrac12$ 下，推导贝叶斯最优的配对评论家，并说明差类 $D(a_1) - D(a_2)$ 必须怎样增广才能达到它。
   :exlabel:`ex_relativistic-separability-choice-loss-replace`

1. [code] **固定耦合与随机重新配对。** ●●
    1. 证明 `losses` 里用于 $\mathcal{E}_{\mathrm{diag}}$ 的环规则：在任何有向无环的边上，评论家可以让 $D(x_i) - D(x'_i) \to +\infty$，使那一项损失消失；而绕着一个 $k$-环，这些差的和为零，$\log \sigma$ 的凹性在分数相等处给出最大值 $-k\log 2$。
    1. 把 `count_bad_minima` 扩展到 $n = 4$（256 个构型），并核验 $\mathcal{E}_{\mathrm{GAN}}$、$\mathcal{E}_{\mathrm{all}}$ 与 $\mathcal{E}_{\mathrm{diag}}$ 的计数。
    1. 定义对置换取平均的最优响应目标 $\frac{1}{n!} \sum_\pi \sup_D \frac{1}{n} \sum_i \log \sigma(D(x_i) - D(x'_{\pi(i)}))$，并数出 $n = 3$ 时它的严格次优局部极小。把这个体制与一个在许多随机配对小批量上适应得很慢的评论家比较（它面对的是 $\mathcal{E}_{\mathrm{all}}$）。
   :exlabel:`ex_relativistic-random-repairing`

[讨论](https://d2l.discourse.group/t/36810)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §16.3]{.kicker}

相对目标与成对排序<br>**Bradley--Terry 配对评论家 · 移位不变性 · 乘积测度上的 JS 散度 · 信息界 · 固定配对与随机配对的景观**
:::
:::

::: {.slide title="从绝对阈值到成对排序（From Absolute Thresholds to Pairwise Ranking）"}
[动机]{.kicker}

单样本判别器把每一个观测 $x$ 对着固定的零阈值打分（$D(x) \gtrless 0$），而成对偏好模型，例如 RLHF 里的 Bradley--Terry 奖励模型，从分数之差预言两个候选中哪一个更好：

::: {.cols .vc}
::: {.col}
- **分数移位下阈值很脆弱：** 给所有评论家分数加上常数 $b$，就会翻转对着 $0$ 的单样本阈值判决，尽管真实样本与生成样本的相对顺序并没有变。
- **相对配对（RpGAN；Jolicoeur-Martineau, 2019）：** 把真实样本 $x \sim p$ 与生成样本 $x' \sim q$ 配成一对，从它们的差 $D(x) - D(x')$ 预言哪一个是真实的。
- **三个核心问题：**（1）最优的排序者是否仍估计 $\lambda(x) = \log(p(x)/q(x))$？（2）它度量的是哪一种散度？（3）成对排序何时防止模式坍塌？
:::

::: {.col .fig}
![](../img/mdl-gan-pairing.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Bradley--Terry 配对目标（RpGAN）（The Bradley–Terry Pairing Objective (RpGAN)）"}
[表述与实现]{.kicker}

给定独立配对 $(x, x')$，$x \sim p$、$x' \sim q$，相对配对目标用 **Bradley--Terry 似然** $\sigma(D(x) - D(x'))$ 建模 $x$ 胜过 $x'$ 的概率：

$$\Phi(D) = \mathbb{E}_{x \sim p,\; x' \sim q}\Big[\log \sigma\big(D(x) - D(x')\big)\Big]$$

- 评论家最大化 $\Phi(D)$（在对齐的小批量配对 $(x_i, x'_i)$ 上最小化 $-\Phi(D) = \mathbb{E}[\operatorname{softplus}(D(x') - D(x))]$），而实践中的非饱和生成器损失 `rpgan_loss_G` 把两个参数对调：

@relativistic-the-bradley-terry-critic
:::

::: {.slide title="移位不变性与最优配对评论家（Shift Invariance and the Optimal Pairing Critic）"}
[最优性定理]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\delta \Phi}{\delta D(t)} = 0 \quad \Longleftrightarrow \quad D^\star(x) = \log \frac{p(x)}{q(x)} + c = \lambda(x) + c$$

- **移位不变性：** 对任意常数 $b \in \mathbb{R}$，$\Phi(D + b) = \Phi(D)$。单个分数 $D(x')$ 的符号是任意的；要看的是**成对排序准确率** $P(D(x) > D(x'))$。
- **唯一的最优排序者：** 因为 $\log \sigma$ 严格凹，把泛函导数 $\delta \Phi / \delta D(t)$ 设为零，在相差一个加性移位 $c$ 的意义下唯一地认出 $D^\star(x) = \lambda(x) + c$。
:::

::: {.col .fig}
@fig:ch16-gan-shift-invariance
:::
:::
:::

::: {.slide title="算例：两个状态上的成对排序（Worked Example: Pairwise Ranking on Two States）"}
[具体计算]{.kicker}

考虑两状态空间 $\{0, 1\}$，$p = (0.8, 0.2)$，$q = (0.2, 0.8)$。比较乘积分布 $P = p \otimes q$（真实样本在前）与 $Q = q \otimes p$（真实样本在后）：

| 有序配对 $(a_1, a_2)$ | $(0, 0)$（平局） | $(1, 1)$（平局） | $(0, 1)$（混合） | $(1, 0)$（混合） |
| :--- | :--- | :--- | :--- | :--- |
| **$P = p \otimes q$（真实在前）** | $0.16$ | $0.16$ | **$0.64$** | $0.04$ |
| **$Q = q \otimes p$（真实在后）** | $0.16$ | $0.16$ | $0.04$ | **$0.64$** |

- 平局配对 $(0, 0)$ 与 $(1, 1)$ 不携带顺序信息，而混合配对 $(0, 1)$ 以后验概率 $\frac{0.64}{0.64 + 0.04} = \frac{16}{17} \approx 94.1\%$ 认出真实的那一个（单样本只有 $80\%$）。
- 在 $D^\star(0) - D^\star(1) = \lambda(0) - \lambda(1) = \log 16$ 处，增益 $\sup_D \Phi(D) + \log 2 \approx 0.319$ 奈特等于 $\mathrm{JS}(P, Q)$（比 $\mathrm{JS}(p, q) \approx 0.193$ 奈特大 $1.66$ 倍）：

@!relativistic-two-atoms-by-hand
:::

::: {.slide title="提升到乘积空间：为什么差就够了（Lifting to Product Space: Why Differences Suffice）"}
[提升引理]{.kicker}

::: {.cols .vc}
::: {.col}
$$\log \frac{dP}{dQ}(a_1, a_2) = \log \frac{p(a_1)\,q(a_2)}{q(a_1)\,p(a_2)} = \lambda(a_1) - \lambda(a_2)$$

- **乘积空间上的对数损失博弈：** 把有序配对 $(a_1, a_2)$ 看成从 $P = p \otimes q$（真实在前）对 $Q = q \otimes p$（真实在后）的一次抽样。
- **限制的间隙为零：** 因为不受约束的配对最大化元 $\mathcal{D}^\star(a_1, a_2) = \lambda(a_1) - \lambda(a_2)$ 已经是差的形式，把评论家限制为 $\mathcal{D}(a_1, a_2) = D(a_1) - D(a_2)$ 就达到精确的上确界 $V_{P,Q} = 2\,\Phi(D)$。
:::

::: {.col .fig}
@fig:ch16-gan-lifting-product
:::
:::
:::

::: {.slide title="定理：校准后的配对散度（Theorem: The Calibrated Pairing Divergence）"}
[乘积空间上的 Jensen--Shannon]{.kicker}

::: {.cols .vc}
::: {.col}
$$d_{\mathrm{Rp}}(p, q) := \sup_D \Phi(D) + \log 2 = \mathrm{JS}\big(p \otimes q,\; q \otimes p\big)$$

- **熵与显式期望形式：** 等于 $H(\frac{1}{2}(p \otimes q + q \otimes p)) - H(p) - H(q) = \log 2 - \mathbb{E}_{p,q}[\log(1 + \frac{q(x)p(x')}{p(x)q(x')})]$。
- **互信息的解释：** 对随机排序的配对 $(a_1, a_2)$ 及其顺序标签 $y \in \{0, 1\}$，$d_{\mathrm{Rp}}(p, q) = I((a_1, a_2); y)$ 是这个配对关于哪一个成员是真实的所携带的信息。
:::

::: {.col .fig}
@fig:ch16-gan-drp-entropy
:::
:::
:::

::: {.slide title="信息界：比较 d_Rp 与 JS（Information Bounds: Comparing d_Rp and JS）"}
[互信息的链式法则]{.kicker}

::: {.cols .vc}
::: {.col}
$$d_{\mathrm{Rp}}(p, q) = I(a_1; y) + I(a_2; y \mid a_1) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$$

- **靠近均衡（$q \to p$）：** 冗余 $I(a_1; a_2) = \Theta(\|p - q\|^4)$ 消失得比 $\mathrm{JS}(p, q) = \Theta(\|p - q\|^2)$ 更快，因此 $d_{\mathrm{Rp}}(p, q) \approx 2\,\mathrm{JS}(p, q)$。
- **一般的夹逼界：** $\mathrm{JS}(p, q) \le d_{\mathrm{Rp}}(p, q) \le \min(2\,\mathrm{JS}(p, q), \log 2)$，在不相交的支撑上仍饱和在 $\log 2$。
:::

::: {.col .fig}
@fig:ch16-gan-mi-sandwich
:::
:::
:::

::: {.slide title="生成器更新中的相对秩权重（The Relativistic Rank Weight in Generator Updates）"}
[逐样本的梯度加权]{.kicker}

::: {.cols .vc}
::: {.col}
$$\nabla_\theta \Phi = -\mathbb{E}_z\Big[w_{\textrm{Rp}}(G_\theta(z))\,\nabla_\theta D(G_\theta(z))\Big], \quad w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}\Big[\sigma\big(D(x') - D(x)\big)\Big]$$

- **饱和与非饱和的秩权重：** $w_{\textrm{Rp}}(x')$ 是 $x'$ 对真实数据 $x \sim p$ 的期望获胜概率；当 $D(x') \ll D(x)$ 时，`rpgan_loss_G` 使用 $1 - w_{\textrm{Rp}}(x') = \mathbb{E}_p[\sigma(D(x) - D(x'))] \approx 1$。
- **移位不变的比较：** 把 $D(x')$ 与真实分数 $D(x)$ 的当前分布比较，而不是与固定的零阈值比较。
:::

::: {.col .fig}
@fig:ch16-gan-rank-weight
:::
:::
:::

::: {.slide title="离散的模式覆盖景观：三种目标（Discrete Mode-Coverage Landscapes: Three Objectives）"}
[Sun、Fang 与 Schwing 的分析]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathcal{E}_{\mathrm{diag}} = \sup_D \frac{1}{n}\sum_{i=1}^n \log\sigma\big(D(x_i) - D(x'_i)\big), \qquad \mathcal{E}_{\mathrm{all}} = \sup_D \frac{1}{n^2}\sum_{i,j=1}^n \log\sigma\big(D(x_i) - D(x'_j)\big)$$

- **三种耦合体制：** $\mathcal{E}_{\mathrm{GAN}} = \mathrm{JS}(\hat{p}, \hat{q}) - \log 2$（单样本），$\mathcal{E}_{\mathrm{diag}}$（永久的一一耦合 $x_i \leftrightarrow x'_i$），以及 $\mathcal{E}_{\mathrm{all}} = d_{\mathrm{Rp}}(\hat{p}, \hat{q}) - \log 2$（全部 $n^2$ 个配对）。
- **碰撞（$n^n - n!$ 个构型）：** 每一个 $x'_i$ 都坐在某个真实点 $\{x_1, \ldots, x_n\}$ 上，但至少有两个重合，留下一个真实模式没被覆盖。
:::

::: {.col .fig}
@fig:ch16-gan-collision-graphs
:::
:::
:::

::: {.slide title="走下一次碰撞：固定配对对全配对（Stepping Off a Collision: Fixed vs. All-Pairs）"}
[有向图上的环规则]{.kicker}

在固定配对 $\mathcal{E}_{\mathrm{diag}}$ 下，从每一个真实指标 $i$ 向它配对的生成点 $x'_i$ 所在的位置画一条有向箭头。绕着任何一个有向环，分数差 $\sum (D(x_i) - D(x'_i)) = 0$ 抵消，因此 $\log\sigma$ 的凹性迫使分数打平（每条环边 $-\log 2$）；在无环的箭头上，$D(x_i) - D(x'_i) \to +\infty$ 达到 $0$：

@!relativistic-paired-landscapes-1

- 当两个生成点都撞在 $x_1$ 上（`[0, 0]`），而 $x'_2$ 朝 $x_2$ 迈出一步（`[0, 0.1]`）时，$\mathcal{E}_{\mathrm{GAN}}$ 与 $\mathcal{E}_{\mathrm{all}}$ 都严格**上升**（从 $-0.477$ 与 $-0.347$ 到 $-0.347$ 与 $-0.173$），把 $x'_2$ 困在碰撞处。
- 在固定配对 $\mathcal{E}_{\mathrm{diag}}$ 下，自环 $1 \to 1$ 停在打平的 $-\log 2$，无环边 $2 \to x'_2$ 停在 $0$，因此损失一路到 $x_2$ 都**完全平坦**地停在 $-0.5\log 2 \approx -0.347$。
:::

::: {.slide title="枚举次优的碰撞极小（Enumerating Suboptimal Collision Minima）"}
[固定耦合与小批量重新配对]{.kicker}

在 $\{0, \ldots, n-1\}^n$（$n = 2, 3$）的全部指派上，数出那些是严格局部极小的碰撞：

@relativistic-paired-landscapes-2

@!relativistic-paired-landscapes-3
:::

::: {.slide title="为什么小批量训练面对全配对碰撞（Why Minibatch Training Faces All-Pairs Collisions）"}
[实践中的陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **Sun et al. (2020) 证明了什么：** 固定的一一耦合目标 $\mathcal{E}_{\mathrm{diag}}$ 有 **$0$** 个次优的碰撞局部极小（$0$ 对 $n^n - n!$），因为任何一个不在有向环上的碰撞点 $x'_i$ 都可以沿平坦的平台移向 $x_i$。
- **小批量重新配对时发生什么：** 每一步从 $p$ 与 $q$ 抽取新的独立小批量，对随机配对取平均，计算的是**全配对期望** $\mathcal{E}_{\mathrm{all}} = d_{\mathrm{Rp}}(\hat{p}, \hat{q}) - \log 2$（它保留全部 $n^n - n!$ 个碰撞极小）。
- **要点：** 在 §{sec_gan_convergence}，我们在 25 个高斯上的 $2 \times 2$ 实验确认，推动模式覆盖的是 $R_1 + R_2$ 梯度惩罚，而不是单靠配对。
:::

::: {.col .fig}
@fig:ch16-gan-minibatch-repair
:::
:::
:::

::: {.slide title="靠近数据时的饱和配对与非饱和配对（Saturating vs. Non-Saturating Pairing Near Data）"}
[重叠混合的基准]{.kicker}

当 $p$ 与 $q$ 已经重叠时，如三分量二维高斯混合基准（$\mathrm{JS}(p, q_0) = 0.529$ 奈特），饱和的配对生成器损失（$\min_G \Phi(D)$，权重 $w_{\textrm{Rp}}$）与非饱和的配对损失（`rpgan_loss_G`，权重 $1 - w_{\textrm{Rp}}$）都收敛到千分之几奈特之内：

@!relativistic-pairing-on-the-mixture-testbed

- 靠近数据分布时，生成样本经常胜过真实样本（$w_{\textrm{Rp}}(x') \approx \frac{1}{2}$），因此两种权重都不饱和，饱和那一支实际上略早越过 $\mathrm{JS} < 0.01$ 奈特（第 $1{,}800$ 步，对 $2{,}200\text{--}2{,}600$）。
:::

::: {.slide title="离开六个单位：饱和配对停住（Six Units Away: Saturating Pairing Stalls）"}
[分开起点的基准]{.kicker}

在一维高斯平移问题上，从远离数据的 $\theta_0 = 6.0$ 初始化时（$p = \mathcal{N}(0, 1)$，$q_\theta = \mathcal{N}(\theta, 1)$），每一个生成样本的排序都远低于每一个真实样本（$D(x') \ll D(x)$），把 $w_{\textrm{Rp}}(x') = \mathbb{E}_p[\sigma(D(x') - D(x))]$ 赶到 $0$：

@!relativistic-pairing-on-the-separated-start

::: {.d2l-note}
**为什么我们始终使用 `rpgan_loss_G`：** 在 $\theta_0 = 6.0$，饱和配对生成器的梯度中位数低于 $5 \times 10^{-4}$，经过 $1{,}500$ 步仍卡在 $\theta = 6.00$；而非饱和配对生成器（$1 - w_{\textrm{Rp}} \approx 1$）得到梯度约 $3.1$，大约在第 $330$ 步达到 $|\theta| < 0.5$。
:::
:::

::: {.slide title="概念检查：相对评论家与配对（Concept Check: Relativistic Critics and Pairings）"}
[检查你的理解]{.kicker}

检验你对相对成对目标的理解：

1. **散度比 $d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q)$ 的行为：** 在我们的两状态例子上，$d_{\mathrm{Rp}}(p, q) / \mathrm{JS}(p, q) = 0.319 / 0.193 \approx 1.66$。当 $q \to p$ 时这个比趋向什么值？当 $p$ 与 $q$ 支撑不相交时它趋向什么值？
2. **固定配对下的逃逸路径：** 对 $n = 2$，固定配对 $x_1 \leftrightarrow x'_1$ 与 $x_2 \leftrightarrow x'_2$，假设两个生成点都撞在 $x_1$ 上（$x'_1 = x'_2 = x_1$）。最优响应的配对损失 $\mathcal{E}_{\mathrm{diag}}$ 是多少？当 $x'_2$ 从 $x_1$ 连续移到 $x_2$ 时它如何变化？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 由 $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$：当 $q \to p$ 时，$I(a_1; a_2) = \Theta(\|p - q\|^4)$ $\ll$ $\mathrm{JS}(p, q) = \Theta(\|p - q\|^2)$，因此这个比趋向 **$2$**。在不相交的支撑上，$d_{\mathrm{Rp}}$ 与 $\mathrm{JS}$ 都饱和在 $\log 2$，因此这个比趋向 **$1$**。
2. 在 $x'_1 = x'_2 = x_1$ 处，边 $1 \to 1$ 形成一个 1-环（贡献 $-\frac{1}{2}\log 2$），边 $2 \to 1$ 无环（贡献 $0$），给出 $\mathcal{E}_{\mathrm{diag}} = -\frac{1}{2}\log 2 \approx -0.347$。当 $x'_2$ 穿过空的空间移向 $x_2$ 时，$\mathcal{E}_{\mathrm{diag}}$ **完全平坦**地停在 $-\frac{1}{2}\log 2$，一旦 $x'_2$ 落到 $x_2$ 上（闭合第二个 1-环 $2 \to 2$）就降到 $-\log 2$。
:::
:::

::: {.slide title="概念检查：相对评论家与配对（续）（Concept Check: Relativistic Critics and Pairings (cont.)）"}
[检查你的理解]{.kicker}

3. **解读单个评论家分数：** 训练完一个 RpGAN 评论家之后，你在一张生成图像上算出 $D(x') = +3.5$。$D(x') > 0$ 是否意味着评论家把 $x'$ 判成更可能是真实的而不是生成的？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. **不是。** 因为 $\Phi(D + b) = \Phi(D)$ 是移位不变的，$D$ 的零水平是任意的。有意义的只有成对的差 $D(x) - D(x')$（或排序准确率 $P(D(x) > D(x'))$）。
:::
:::

::: {.slide title="小结：相对配对目标（Summary: Relativistic Pairing Objectives）"}
[要点]{.kicker}

| 概念 / 性质 | 数学表达式 | 与经典对数损失 GAN 的关系 | 实际含义 |
| :--- | :--- | :--- | :--- |
| **Bradley--Terry 评论家（$\Phi$）** | $\Phi(D) = \mathbb{E}_{x \sim p,\, x' \sim q}[\log\sigma(D(x) - D(x'))]$ | 用成对排序替换阈值 $D(x) \gtrless 0$ | 对常数移位 $D \mapsto D + b$ 不变 |
| **最优排序评论家** | $D^\star(x) = \lambda(x) + c = \log \frac{p(x)}{q(x)} + c$ | 除移位 $c$ 外是同一个对数密度比 | 看的是成对准确率 $P(D(x) > D(x'))$，不是符号 |
| **校准后的配对散度** | $d_{\mathrm{Rp}}(p, q) = \sup_D \Phi(D) + \log 2$ $= \mathrm{JS}(p \otimes q, q \otimes p)$ | $d_{\mathrm{Rp}}(p, q) = 2\,\mathrm{JS}(p, q) - I(a_1; a_2)$ | $\mathrm{JS} \le d_{\mathrm{Rp}} \le \min(2\,\mathrm{JS}, \log 2)$；饱和在 $\log 2$ |
| **相对秩权重** | $w_{\textrm{Rp}}(x') = \mathbb{E}_{x \sim p}[\sigma(D(x') - D(x))]$ | 把 $D(x')$ 与真实分布 $D(x)$ 比较 | 使用非饱和权重 $1 - w_{\textrm{Rp}}(x')$（`rpgan_loss_G`） |
| **固定与全配对的景观** | $\mathcal{E}_{\mathrm{diag}}$（固定 $x_i \leftrightarrow x'_i$）对 $\mathcal{E}_{\mathrm{all}}$（$n^2$ 个配对） | $\mathcal{E}_{\mathrm{diag}}$ 有 $0$ 个碰撞极小；$\mathcal{E}_{\mathrm{all}}$ 有 $n^n - n!$ | 随机的小批量重新配对平均到 $\mathcal{E}_{\mathrm{all}}$ |
:::
