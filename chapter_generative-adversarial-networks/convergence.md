# 梯度惩罚与收敛（Gradient Penalties and Convergence）
:label:`sec_gan_convergence`

在 :numref:`sec_basic_gan` 的 Fashion-MNIST 实验里，判别器（discriminator）损失和生成器（generator）损失都没有落到各自的理论均衡（equilibrium）值。交替梯度下降（gradient descent）是收敛得慢，还是可以绕着一个均衡转个不停、永远到不了？:numref:`sec_basic_gan`–:numref:`sec_gan_relativistic` 的总体散度（divergence）分析刻画的是评论家（critic）恰好停在最优 $D^\star$ 时的极小极大（minimax）目标；实践里两个网络却都在走很小的同步或交替梯度步，每一次更新都挪动另一个网络的目标。

为了直接分析梯度训练的动力学，:citet:`Mescheder.Geiger.Nowozin.2018` 引入了 *Dirac-GAN*：数据是一个点质量（point mass），生成器也是一个点质量，评论家是线性的，一共只有两个参数。即便在这个两参数系统上，不加正则的梯度下降也不收敛；惩罚评论家输入梯度的平方范数（$R_1$ 与 $R_2$）之后，均衡才局部渐近稳定（locally asymptotically stable）。把这些零中心的梯度惩罚（zero-centered gradient penalty）和 :numref:`sec_gan_relativistic` 的相对配对目标（relativistic pairing objective）合在一起，就得到本章其余部分所用的 R3GAN 配方 :cite:`Huang.Gokaslan.Kuleshov.ea.2024`。

```{.python .input #convergence-gradient-penalties-and-convergence}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #convergence-gradient-penalties-and-convergence}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## Dirac-GAN（The Dirac-GAN）

### 两参数极小极大系统（A Two-Parameter Minimax System）

设数据分布是原点处的点质量 $p = \delta_0$，生成器把一个点质量放在 $\theta \in \mathbb{R}$，$q_\theta = \delta_\theta$（因此 $q_\theta = p$ 当且仅当 $\theta = 0$），评论家是无偏置（bias）的线性函数 $D_\psi(x) = \psi x$。在对称间隔目标（margin objective）$V_\ell(D) = \mathbb{E}_{x \sim p}[\ell(D(x))] + \mathbb{E}_{x' \sim q}[\ell(-D(x'))]$（:numref:`sec_gan_objectives`）下，两个期望都退化成单点求值：

$$
\begin{aligned}
V(\theta, \psi) &= \ell\big(D_\psi(0)\big) + \ell\big({-D_\psi(\theta)}\big) \\
&= \ell(0) + \ell(-\psi\theta).
\end{aligned}
$$
:eqlabel:`eq_gan_dirac_value`

我们取 logistic 收益（logistic payoff）$\ell(t) = \log \sigma(t)$，它满足 $\ell'(t) = \sigma(-t) > 0$、$\ell''(t) = -\sigma(t)\sigma(-t) < 0$，且 $\ell'(0) = \tfrac12$、$\ell''(0) = -\tfrac14$。

对任意 $\theta \neq 0$，$p$ 与 $q_\theta$ 的支撑（support）不相交：对 $\psi$ 最大化 $V(\theta, \psi)$ 会把 $\psi\theta$ 送到 $-\infty$，于是对所有 $\theta \neq 0$ 都得到常数 $\sup_\psi V(\theta, \psi) = \ell(0)$，对 $\theta$ 的梯度（gradient）为零。

### 连续时间里无阻尼的振荡（Undamped Oscillations in Continuous Time）

梯度训练并不去解 $\sup_\psi V(\theta, \psi)$，而是从当前值出发，一小步一小步地更新 $\theta$ 和 $\psi$。:eqref:`eq_gan_dirac_value` 唯一的驻点（stationary point）就是均衡 $(\theta, \psi) = (0, 0)$。在同步的连续时间梯度流（gradient flow）下（$\dot\theta = -\partial_\theta V$，$\dot\psi = +\partial_\psi V$），

$$
\begin{aligned}
\dot\theta &= -\partial_\theta V = \psi\, \ell'(-\psi\theta), \\
\dot\psi &= +\partial_\psi V = -\theta\, \ell'(-\psi\theta).
\end{aligned}
$$
:eqlabel:`eq_gan_dirac_flow`

速度向量 $\mathbf{u}(\theta, \psi) = \ell'(-\psi\theta)\,(\psi, -\theta)$ 处处与状态向量（vector）$(\theta, \psi)$ 正交，因此到原点的平方距离守恒：

$$
\begin{aligned}
\frac{d}{dt}\big(\theta^2 + \psi^2\big)
&= 2\theta\psi\,\ell'(-\psi\theta) - 2\psi\theta\,\ell'(-\psi\theta) = 0 .
\end{aligned}
$$

对任何严格递增的收益 $\ell$，每一条轨迹都是绕 $(0, 0)$、半径恒定的闭圆：生成器参数（parameter）$\theta$ 在 $0$ 两侧来回振荡，永远不收敛。

把 :eqref:`eq_gan_dirac_flow` 在 $(\theta, \psi) = (0, 0)$ 附近线性化（:numref:`subsec_mdl-ode-linearization`），得到雅可比矩阵（Jacobian）与特征值（eigenvalue）：

$$
J = \begin{pmatrix} 0 & \ell'(0) \\ -\ell'(0) & 0 \end{pmatrix},
\qquad
\nu_{1,2} = \pm\, i\, \ell'(0).
$$
:eqlabel:`eq_gan_dirac_eigs`

纯虚特征值对应一个线性*中心*（center）（双线性鞍点问题 $\min_\theta \max_\psi \theta\psi$，:citet:`Daskalakis.Ilyas.Syrgkanis.ea.2018`）。注意标量因子 $\ell'(-\psi\theta) = \sigma(D_\psi(\theta)) = w_{\textrm{sat}}$ 同时乘在两个分量上，因此只沿圆周重新标度角速度。

### 离散时间里的外旋与极限环（Outward Spirals and Limit Cycles in Discrete Time）

离散时间里，步长 $h > 0$ 的同步梯度下降把 $(\theta, \psi)$ 映到 $(\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$。因为 $\mathbf{u}(\theta, \psi) \perp (\theta, \psi)$，勾股定理给出：

$$
\begin{aligned}
\big\| (\theta, \psi) + h\, \mathbf{u} \big\|^2
&= \big\| (\theta, \psi) \big\|^2 + h^2 \big\| \mathbf{u} \big\|^2 .
\end{aligned}
$$

因此，对任意 $h > 0$，每一次同步的离散步都严格*增大*到均衡的距离，迭代向外旋出（练习 :exref:`ex_convergence-discrete-simultaneous-update-dirac`）。

交替梯度更新（先更新 $\psi$，再用更新后的 $\psi$ 更新 $\theta$）略好一些：在 $(0, 0)$ 附近，每半步都是保面积的线性剪切（shear），复合雅可比矩阵的行列式为 $1$。当 $h\,\ell'(0) \leq 2$ 时，两个特征值都落在单位圆上 :cite:`Mescheder.Geiger.Nowozin.2018`，于是交替迭代在原点周围的一条有界带里绕圈，并不收敛（练习 :exref:`ex_convergence-alternating-updates`）。非饱和（non-saturating）生成器损失（它在原点与这里有同一个线性化 $J$）和相对配对损失（$\ell(D_\psi(0) - D_\psi(\theta)) = \ell(-\psi\theta)$，梯度场完全相同）都不改变这些局部特征值。

## 零中心的梯度惩罚（Zero-Centered Gradient Penalties）

要使均衡 $(\theta, \psi) = (0, 0)$ 局部渐近稳定，必须把雅可比矩阵的特征值从虚轴移进开的左半平面 $\operatorname{Re}(\nu) < 0$。均衡处的评论家必须是平的（$q = p$ 时 $\nabla_x D^\star(x) = 0$），因此惩罚评论家输入梯度的平方范数，给评论家加上阻尼（damping），却不挪动均衡 $q = p$。

:citet:`Mescheder.Geiger.Nowozin.2018` 定义了两个*零中心的梯度惩罚*：$R_1$（在真实数据 $x \sim p$ 上求值）和 $R_2$（在生成样本 $x' \sim q$ 上求值）：

$$
\begin{aligned}
R_1 &= \frac{\gamma}{2}\, \mathbb{E}_{x \sim p}\Big[ \big\| \nabla_x D(x) \big\|^2 \Big], \\
R_2 &= \frac{\gamma}{2}\, \mathbb{E}_{x' \sim q}\Big[ \big\| \nabla_{x'} D(x') \big\|^2 \Big],
\end{aligned}
$$
:eqlabel:`eq_gan_r1r2`

惩罚权重 $\gamma > 0$。评论家最大化 $V_\ell(D) - R_1 - R_2$，生成器的目标不变。记 $m = (p + q)/2$，二者之和是混合分布下梯度范数平方的期望（expectation）：

$$
\begin{aligned}
R_1 + R_2 &= \gamma\, \mathbb{E}_{x \sim m}\Big[ \big\| \nabla_x D(x) \big\|^2 \Big],
\qquad m = \frac{p + q}{2}.
\end{aligned}
$$
:eqlabel:`eq_gan_r1r2_sum`

### 给 Dirac-GAN 加阻尼（Damping the Dirac-GAN）

对线性评论家 $D_\psi(x) = \psi x$，处处有 $\nabla_x D_\psi(x) = \psi$，因此 $R_1 = R_2 = \tfrac{\gamma}{2}\psi^2$。从评论家目标里减去 $\tfrac{\gamma}{2}\psi^2$，就给 $\dot\psi$ 加上线性阻尼项 $-\gamma\psi$（若 $R_1$ 与 $R_2$ 都计入，则是 $-2\gamma\psi$）：

$$
\dot\theta = \psi\,\ell'(-\psi\theta),
\qquad
\dot\psi = -\theta\,\ell'(-\psi\theta) - \gamma\psi .
$$

$(0, 0)$ 处的雅可比矩阵及其特征值为：

$$
J_\gamma = \begin{pmatrix} 0 & \ell'(0) \\ -\ell'(0) & -\gamma \end{pmatrix},
\qquad
\nu_{1,2} \;=\; -\frac{\gamma}{2} \pm \sqrt{ \frac{\gamma^2}{4} - \ell'(0)^2 } .
$$
:eqlabel:`eq_gan_dirac_pen`

对每一个 $\gamma > 0$，两个特征值的实部都严格为负（$\operatorname{Re}(\nu_{1,2}) < 0$），因此均衡 $(0, 0)$ 局部指数稳定（locally exponentially stable）。特征多项式 $\nu^2 + \gamma\nu + \ell'(0)^2 = 0$ 与阻尼谐振子（damped harmonic oscillator）（:numref:`subsec_mdl-ode-linearization`）相同，分成三种状态：

1. *欠阻尼*（underdamped）（$\gamma < 2\ell'(0)$）：共轭复特征值，实部为 $-\gamma/2$；轨迹向内旋入（同步 Euler 步在 $h < \gamma / \ell'(0)^2$ 时收敛，练习 :exref:`ex_convergence-discrete-simultaneous-update-dirac`）。
2. *临界阻尼*（critically damped）（$\gamma = 2\ell'(0)$，即 logistic 损失下 $\gamma = 1$）：重实特征值 $\nu = -\ell'(0)$，给出最快的非振荡衰减。
3. *过阻尼*（overdamped）（$\gamma > 2\ell'(0)$）：两个负实特征值，慢模态 $\nu \approx -\ell'(0)^2/\gamma$ 随 $\gamma$ 增大而衰减得更慢。

### 相图（Phase Portraits）

我们从 $(\theta_0, \psi_0) = (1, 1)$（初始半径 $\sqrt{2} \approx 1.41$）积分 :eqref:`eq_gan_dirac_flow`，用四阶 Runge–Kutta（`rk4_step`）、同步前向 Euler（`euler_step`）和交替梯度更新（`alt_step`），来核验这四种状态。

```{.python .input #convergence-phase-portraits}
%%tab pytorch, jax
def dirac_field(theta, psi, gamma=0.0):
    """Simultaneous gradient field of the Dirac-GAN with the logistic loss."""
    w = 1.0 / (1.0 + np.exp(-psi * theta))      # l'(-psi theta) = w_sat
    return np.array([psi * w, -theta * w - gamma * psi])

def euler_step(x, h, gamma):                     # one simultaneous step
    return x + h * dirac_field(*x, gamma)

def alt_step(x, h, gamma):                       # critic first, then generator
    theta, psi = x
    psi = psi + h * dirac_field(theta, psi, gamma)[1]
    return np.array([theta + h * dirac_field(theta, psi, gamma)[0], psi])

def rk4_step(x, h, gamma):                       # one RK4 step of the ODE
    k1 = dirac_field(*x, gamma)
    k2 = dirac_field(*(x + h / 2 * k1), gamma)
    k3 = dirac_field(*(x + h / 2 * k2), gamma)
    k4 = dirac_field(*(x + h * k3), gamma)
    return x + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)

def trajectory(step, x0, h, steps, gamma=0.0):
    xs = [np.array(x0)]
    for _ in range(steps):
        xs.append(step(xs[-1], h, gamma))
    return np.stack(xs)
```

所有路径都从红点 $(\theta, \psi) = (1, 1)$ 出发，到黑色十字处的均衡距离为 $\sqrt 2 \approx 1.41$。左图是流。中图是步长 $h = 0.2$ 的 300 步同步更新和 2,000 步交替更新。右图是同样步长、带惩罚的 300 步同步更新，欠阻尼区取 $\gamma = 0.3$，临界值取 $\gamma = 1$。

```{.python .input #convergence-phase-portraits-1}
%%tab pytorch, jax
x0 = np.array([1.0, 1.0])
panels = {'flow': {'RK4': trajectory(rk4_step, x0, 0.05, 800)},
          'steps': {'simultaneous': trajectory(euler_step, x0, 0.2, 300),
                    'alternating': trajectory(alt_step, x0, 0.2, 2000)},
          'penalized': {
              'gamma = 0.3': trajectory(euler_step, x0, 0.2, 300, gamma=0.3),
              'gamma = 1': trajectory(euler_step, x0, 0.2, 300, gamma=1.0)}}
fig, axes = d2l.plt.subplots(1, 3, figsize=(9.5, 3.4))
for ax, (title, paths) in zip(axes, panels.items()):
    for name, P in paths.items():
        r = np.linalg.norm(P, axis=1)            # distance to the equilibrium
        late = r[len(r) // 2:]
        print(f'{title}, {name}: {r[0]:.3g} -> {r[-1]:.3g} in {len(r) - 1} '
              f'steps; second half in [{late.min():.3g}, {late.max():.3g}]')
    lim = 1.25 * max(np.abs(P).max() for P in paths.values())
    d2l.plot([P[:, 0] for P in paths.values()] + [x0[:1], [0.0]],
             [P[:, 1] for P in paths.values()] + [x0[1:], [0.0]],
             r'$\theta$', r'$\psi$', list(paths) if len(paths) > 1 else None,
             xlim=(-lim, lim), ylim=(-lim, lim), axes=ax,
             fmts=('C0-', 'C1-')[:len(paths)] + ('C3o', 'k+'),
             legend_loc='lower right' if title == 'penalized' else None)
    ax.set_title(title)
    ax.set_aspect('equal')
fig.tight_layout()
```

相图证实了全部四条预言：连续流（`RK4`）在半径 $1.41$ 的圆上绕行；同步 Euler 步经过 300 步向外旋到半径 $2.87$；交替步在 $[1.34, 1.42]$ 内绕行；加上零中心的惩罚后，同步 Euler 步直接走向原点（欠阻尼 $\gamma = 0.3$ 时为 $6.5 \times 10^{-4}$，临界阻尼 $\gamma = 1$ 时为 $7 \times 10^{-12}$）。

### 一般网络的局部收敛，以及惩罚的比较（Local Convergence for General Networks and Comparison of Penalties）

:citet:`Mescheder.Geiger.Nowozin.2018` 把这一局部稳定性分析从两参数的 Dirac-GAN 推广到一般神经网络：在生成器表示数据分布 $p$、且评论家在 $\operatorname{supp}(p)$ 上为平的那个均衡附近，带 $R_1$ 或 $R_2$ 的同步与交替梯度更新（损失严格凹，且 $\ell'(0) \neq 0, \ell''(0) < 0$）指数收敛到均衡流形（equilibrium manifold），只要评论家有足够的局部容量，能察觉生成器的一阶扰动（:citet:`Huang.Gokaslan.Kuleshov.ea.2024` 为相对配对目标建立了类似的局部定理）。

这一分析也解释了两个实践中的设计选择：

- **零中心（$R_1, R_2$）对一中心（WGAN-GP）的惩罚：** WGAN-GP 惩罚 $(\|\nabla_x D\| - 1)^2$，迫使评论家即便在 $q = p$ 时也保持单位斜率。在线性收益 $\ell(t) = t$ 的 Dirac-GAN 上，一中心的惩罚（one-centered penalty）使生成器到不了 $\theta = 0$。$\gamma \geq 2$ 时，生成器停在 $|\theta| = \gamma$，Wasserstein 梯度与惩罚平衡；$\gamma$ 更小时，生成器冲过这一点并继续打转（练习 :exref:`ex_convergence-one-centered-dynamics`）。
- **同时用 $R_1$ 与 $R_2$，还是只用 $R_1$：** 在 $q = p$ 附近，$R_1$ 与 $R_2$ 等价。离均衡远的时候，$R_1$ 只在真实数据点 $x \sim p$ 上惩罚评论家的斜率，生成点 $x' \sim q$ 上的斜率不受约束（例如 $D_c(x) = -cx^2$ 在 $p = \delta_0$ 处斜率为零，故 $R_1 = 0$，于是 $c \to \infty$，在 $x' = 1$ 处生成器梯度爆炸；练习 :exref:`ex_convergence-one-sided-penalty`）。加上 $R_2$，生成样本处的评论家梯度也被界住。

## 梯度惩罚对价值函数的影响（Effect of Gradient Penalties on the Value Function）

零中心的惩罚 $R_1 + R_2 = \gamma\,\mathbb{E}_m[\|\nabla_x D\|^2]$ 怎样改变生成器在均衡附近所最小化的散度？

### 局部二次近似与高斯平移（Local Quadratic Approximation and Gaussian Shift）

在 $q = p$ 附近，最优评论家 $D$ 很小。把 $\ell(t) \approx \ell(0) + \ell'(0)t - \tfrac12|\ell''(0)|t^2$ 在 $V_\ell(D)$ 里对 $D$ 展开到二阶，得到：

$$
\begin{aligned}
V_\ell(D) &\approx 2\ell(0) + \ell'(0)\, \langle p - q,\, D \rangle - |\ell''(0)| \int m\, D^2 ,
\end{aligned}
$$

其中 $\langle p - q, D \rangle = \mathbb{E}_p[D] - \mathbb{E}_q[D]$。考虑两个单位方差（variance）的高斯 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$，彼此只差一个小平移 $\mu$，以及线性评论家 $D(x) = cx$。对 $\mu$ 的领头阶，$\langle p - q, D \rangle = -c\mu$，$\int m\,D^2 \approx c^2$，惩罚为 $\gamma\int m\,\|\nabla_x D\|^2 = \gamma c^2$。对 $c$ 最大化凹二次式 $-\ell'(0)\mu c - (|\ell''(0)| + \gamma)c^2$，得到最优斜率 $c^\star = -\frac{\ell'(0)\mu}{2(|\ell''(0)| + \gamma)}$ 与价值：

$$
\begin{aligned}
\frac{\ell'(0)^2 \mu^2}{4\,(|\ell''(0)| + \gamma)} &= \frac{\mu^2}{4 + 16\gamma} \\
&\text{for the logistic loss, at slope } c^\star = -\frac{\mu}{1 + 4\gamma} .
\end{aligned}
$$

因此，惩罚把评论家的斜率和局部价值都按因子 $1 + 4\gamma$ 缩小。$\gamma = 0$ 时，我们回到 $\mu^2/4 \approx 2\,\mathrm{JS}(p, q)$；$\gamma$ 很大时，价值按 $\mu^2/(16\gamma) = \tfrac{\ell'(0)^2}{4\gamma} W_2(p, q)^2$ 缩放。下面我们在一维网格上用牛顿法（Newton's method）算出精确的受罚最优，来核对这个闭式近似。

```{.python .input #convergence-a-gaussian-shift}
%%tab pytorch, jax
def penalized_value(p, q, gamma, x, newton_steps=30):
    """Value of the logistic game minus gamma E_m[D'^2], on a grid."""
    dx, m = x[1] - x[0], (p + q) / 2
    diff = np.diff(np.eye(len(x)), axis=0) / dx       # D -> D'
    K = 2 * gamma * dx * diff.T @ (((m[1:] + m[:-1]) / 2)[:, None] * diff)
    D = np.zeros_like(x)
    for _ in range(newton_steps):                     # Newton ascent on D
        s = 1 / (1 + np.exp(-D))                      # sigma(D)
        grad = (p * (1 - s) - q * s) * dx - K @ D     # gradient of the value
        neg_hess = np.diag(2 * m * s * (1 - s) * dx) + K  # minus its Hessian
        D = D + np.linalg.solve(neg_hess, grad)
    value = -(p * np.logaddexp(0, -D) + q * np.logaddexp(0, D)).sum() * dx
    return value - D @ K @ D / 2 + 2 * np.log(2)       # minus 2 l(0)

x = np.linspace(-8, 8, 401)
for mu in (0.2, 1, 3):
    p, q = [np.exp(-(x - c) ** 2 / 2) / np.sqrt(2 * np.pi) for c in (0, mu)]
    for gamma in (0, 0.01, 1, 10):
        exact = penalized_value(p, q, gamma, x)
        local = mu ** 2 / (4 + 16 * gamma)
        large = mu ** 2 / (16 * gamma) if gamma else np.inf
        print(f'mu {mu:>3}, gamma {gamma:>4}: exact {exact:.3e}, local '
              f'{local:.3e} ({local / exact:.2f}x), large-gamma {large:.3e} '
              f'({large / exact:.2f}x)')
```

小平移（$\mu = 0.2$）时，二次公式 $\mu^2/(4 + 16\gamma)$ 在所有 $\gamma$ 上都与精确数值解相差不到 $1\%$。

### 对偶 Sobolev 范数与低通滤波（Dual Sobolev Norm and Low-Pass Filtering）

对均衡附近的一般分布 $p$ 与 $q$，分部积分把梯度惩罚写成 $\int m\,\|\nabla_x D\|^2 = \langle D, \mathcal{L}_m D \rangle$，其中 $\mathcal{L}_m D = -\nabla \cdot (m \nabla D)$ 是 $m$ 加权的拉普拉斯算子（Laplacian）。在所有函数 $D$ 上最大化局部二次近似，得到（练习 :exref:`ex_convergence-prove-eqref-eq-gan`）：

$$
\begin{aligned}
&\sup_{D} \Big\{ \ell'(0)\, \langle p - q,\, D \rangle - |\ell''(0)| \int m\, D^2 - \gamma \int m\, \| \nabla_x D \|^2 \Big\} \\
&\qquad = \frac{\ell'(0)^2}{4}\, \big\langle p - q,\, \big(|\ell''(0)|\, m + \gamma \mathcal{L}_m\big)^{-1} (p - q) \big\rangle .
\end{aligned}
$$
:eqlabel:`eq_gan_local_value`

$\gamma \to 0$ 时，它化为 $\tfrac{\ell'(0)^2}{4|\ell''(0)|} \int (p - q)^2/m \approx 2\,\mathrm{JS}(p, q)$。$\gamma \to \infty$ 时，它趋近平方*对偶 Sobolev 范数* $\dot H^{-1}(m)$ 的一个倍数：

$$
\begin{aligned}
&\frac{\ell'(0)^2}{4\gamma}\, \big\| p - q \big\|^2_{\dot H^{-1}(m)}, \\
&\|v\|_{\dot H^{-1}(m)} = \sup\Big\{ \langle v, D\rangle : \int m \|\nabla_x D\|^2 \leq 1 \Big\}.
\end{aligned}
$$
:eqlabel:`eq_gan_sobolev`

在 $m$ 近似均匀的区域，$\mathcal{L}_m$ 把波数（wavenumber）$\omega$ 的傅里叶模态乘上 $m\omega^2$，该模态的权重从 $|\ell''(0)|^{-1}$ 变成 $(|\ell''(0)| + \gamma\omega^2)^{-1}$。因此 $R_1 + R_2$ 是作用在 $p - q$ 上的空间*低通滤波器*（low-pass filter），截止长度尺度为 $\sqrt{\gamma / |\ell''(0)|}$（logistic 损失下为 $2\sqrt{\gamma}$）。因为 $\nabla_x D$ 的单位是长度的倒数，$\gamma$ 的单位是长度的平方，并随数据分辨率和范数缩放。还要注意，$R_1 + R_2$ 只在 $m = (p+q)/2$ 的支撑上惩罚 $\nabla_x D$；不相交支撑之间的空白处，梯度仍靠神经网络评论家的光滑性（练习 :exref:`ex_convergence-penalized-best-response`）。

## R3GAN 配方（The R3GAN Recipe）

R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` 把相对配对损失（:numref:`sec_gan_relativistic` 的 `d2l.rpgan_loss_D` 与 `d2l.rpgan_loss_G`）和两个零中心的梯度惩罚 $R_1$、$R_2$ 合在一起。

### 损失与惩罚的实现（Implementation of the Losses and Penalties）

为了对照，我们也保存 `gan_loss_D` 与 `gan_loss_G`，它们实现 :numref:`sec_basic_gan` 的经典 logistic 判别器损失和非饱和生成器损失，签名同为 `(critic, real, fake)`。

```{.python .input #convergence-the-loss-in-code}
%%tab pytorch
#@save
def gan_loss_D(critic, real, fake):
    """Logistic critic loss -E[log sigma(D(x))] - E[log sigma(-D(x'))]: the
    sum of two batch means, 2 log 2 at equilibrium, as update_D."""
    return F.softplus(-critic(real)).mean() + F.softplus(critic(fake)).mean()

#@save
def gan_loss_G(critic, real, fake):
    """Non-saturating generator loss -E[log sigma(D(x'))]; real is unused."""
    return F.softplus(-critic(fake)).mean()
```

```{.python .input #convergence-the-loss-in-code}
%%tab jax
#@save
def gan_loss_D(critic, real, fake):
    """Logistic critic loss -E[log sigma(D(x))] - E[log sigma(-D(x'))]: the
    sum of two batch means, 2 log 2 at equilibrium, as update_D."""
    return (jax.nn.softplus(-critic(real)).mean()
            + jax.nn.softplus(critic(fake)).mean())

#@save
def gan_loss_G(critic, real, fake):
    """Non-saturating generator loss -E[log sigma(D(x'))]; real is unused."""
    return jax.nn.softplus(-critic(fake)).mean()
```

惩罚函数在因子 $\gamma/2$ 之前，返回两个批量（batch）上逐样本的输入梯度平方。它对评论家得分之*和*关于输入批量求导：每个得分只依赖自己那一行，因此一次反向传播（backward pass）就给出每个样本的输入梯度（会混合各行的批量归一化（batch normalization）会破坏这一点）。输入梯度留在自动微分（autograd）图里，优化器（optimizer）才能对评论家的参数求导这个惩罚。样本保持为常数。第二次求导使一次受罚的评论家步大约花费两次反向传播。

:begin_tab:`pytorch`
`create_graph=True` 把输入梯度的图留住，供第二次求导；`detach` 把样本变成常数。
:end_tab:

:begin_tab:`jax`
对得分之和做 `jax.grad` 就得到输入梯度；再对惩罚关于评论家求导，是在它外面再套一层梯度，`jax.lax.stop_gradient` 把样本变成常数。
:end_tab:

```{.python .input #convergence-the-loss-in-code-2}
%%tab pytorch
#@save
def r1_r2_penalty(critic, real, fake):
    """Per-sample squared critic input gradients on real (R1) and fake (R2),
    before the gamma/2 scale."""
    def sq_grad_norm(x):
        x = x.detach().requires_grad_(True)
        grad, = torch.autograd.grad(critic(x).sum(), x, create_graph=True)
        return grad.reshape(x.shape[0], -1).pow(2).sum(dim=1)
    return sq_grad_norm(real), sq_grad_norm(fake)
```

```{.python .input #convergence-the-loss-in-code-2}
%%tab jax
#@save
def r1_r2_penalty(critic, real, fake):
    """Per-sample squared critic input gradients on real (R1) and fake (R2),
    before the gamma/2 scale."""
    def sq_grad_norm(x):
        # Rows are independent, so the gradient of the sum is per-sample
        grad = jax.grad(lambda x: critic(x).sum())(jax.lax.stop_gradient(x))
        return (grad.reshape(x.shape[0], -1) ** 2).sum(axis=1)
    return sq_grad_norm(real), sq_grad_norm(fake)
```

### 训练步（The Training Steps）

训练循环让双方各走一步。`critic_step` 在评论家损失加上 $\gamma/2$ 乘两项惩罚上走一步优化器，生成批量保持不动，并返回损失以及真实样本和生成样本上输入梯度平方的批量均值（因子 $\gamma/2$ 之前的 $R_1$ 与 $R_2$），循环才能记下评论家的陡度。`generator_step` 接着对着更新后的评论家，在生成器损失上走一步。可选标签 `y` 留给 :numref:`sec_gan_conditional` 的条件评论家。

```{.python .input #convergence-the-loss-in-code-1}
%%tab pytorch
#@save
def critic_step(net_D, opt_D, loss_D, real, fake, gamma, y=None):
    """One critic step on loss_D + gamma/2 (R1 + R2); return the loss and
    the batch means of R1 and R2."""
    critic = net_D if y is None else lambda x: net_D(x, y)
    fake = fake.detach()  # the generator is held fixed
    r1, r2 = r1_r2_penalty(critic, real, fake)
    loss = loss_D(critic, real, fake)
    opt_D.zero_grad()
    (loss + gamma / 2 * (r1 + r2).mean()).backward()
    opt_D.step()
    return loss.detach(), r1.mean().detach(), r2.mean().detach()

#@save
def generator_step(net_G, opt_G, loss_G, net_D, real, z, y=None):
    """One generator step on loss_G against the critic; return the loss."""
    critic = net_D if y is None else lambda x: net_D(x, y)
    loss = loss_G(critic, real, net_G(z) if y is None else net_G(z, y))
    opt_G.zero_grad()
    loss.backward()
    opt_G.step()
    return loss.detach()
```

```{.python .input #convergence-the-loss-in-code-1}
%%tab jax
#@save
@nnx.jit(static_argnums=2)
def critic_step(net_D, opt_D, loss_D, real, fake, gamma, y=None):
    """One critic step on loss_D + gamma/2 (R1 + R2); return the loss and
    the batch means of R1 and R2."""
    def objective(net_D):
        critic = net_D if y is None else lambda x: net_D(x, y)
        r1, r2 = r1_r2_penalty(critic, real, fake)
        loss = loss_D(critic, real, fake)
        return (loss + gamma / 2 * (r1 + r2).mean(),
                (loss, r1.mean(), r2.mean()))
    (_, logs), grads = nnx.value_and_grad(objective, has_aux=True)(net_D)
    opt_D.update(net_D, grads)
    return logs

#@save
@nnx.jit(static_argnums=2)
def generator_step(net_G, opt_G, loss_G, net_D, real, z, y=None):
    """One generator step on loss_G against the critic; return the loss."""
    def objective(net_G):
        critic = net_D if y is None else lambda x: net_D(x, y)
        return loss_G(critic, real, net_G(z) if y is None else net_G(z, y))
    loss, grads = nnx.value_and_grad(objective)(net_G)
    opt_G.update(net_G, grads)
    return loss
```

:begin_tab:`jax`
损失函数是编译后的步的静态参数，因此每一对损失只编译一次，而 $\gamma$ 被跟踪，改变它不必重新编译。
:end_tab:

### 25 个高斯网格上的模式覆盖（Mode Coverage on a 25-Gaussian Grid）
:label:`subsec_gan_25_gaussians`

为了检验 $R_1 + R_2$ 和成对排序怎样影响神经网络里的模式覆盖（mode coverage），我们在 $5 \times 5$ 的二维高斯网格上（间距 $2.0$，标准差 $\sigma = 0.05$）训练一个 3 层多层感知机（multilayer perceptron, MLP）生成器（64 维潜变量，两个隐藏层各 256 个 ReLU 单元）和一个 3 层泄漏 ReLU（leaky ReLU）的 MLP 评论家。我们用四项指标评估 10,000 个生成样本：

1. *覆盖的模式*：落在模式上的样本里，至少拿到均等份额（$1/25$）的 $1/5$ 的模式个数。
2. *在模式上的比例*：距最近模式中心在 $3\sigma = 0.15$ 以内的样本比例（真实分布为 $98.9\%$）。
3. *平均距离*：到最近中心的平均距离（真实分布约为 $0.06$）。
4. *评论家陡度*：生成样本上的 $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$。

```{.python .input #convergence-mode-coverage-on-25-gaussians-1}
%%tab pytorch
def grid_centers(side=5, spacing=2.0):
    coords = (torch.arange(side, dtype=torch.float32) - (side - 1) / 2)
    gx, gy = torch.meshgrid(coords * spacing, coords * spacing, indexing='ij')
    return torch.stack([gx.reshape(-1), gy.reshape(-1)], dim=1)

def sample_modes(centers, n, width=0.05):
    idx = torch.randint(0, centers.shape[0], (n,), device=centers.device)
    return centers[idx] + width * torch.randn(n, 2, device=centers.device)
```

```{.python .input #convergence-mode-coverage-on-25-gaussians-1}
%%tab jax
def grid_centers(side=5, spacing=2.0):
    coords = (jnp.arange(side) - (side - 1) / 2) * spacing
    gx, gy = jnp.meshgrid(coords, coords, indexing='ij')
    return jnp.stack([gx.reshape(-1), gy.reshape(-1)], axis=1)

def sample_modes(key, centers, n, width=0.05):
    k1, k2 = jax.random.split(key)
    idx = jax.random.randint(k1, (n,), 0, centers.shape[0])
    return centers[idx] + width * jax.random.normal(k2, (n, 2))
```

为了按网格 `centers` 给生成的点云打分，`mode_stats` 把每个样本分到最近的模式中心，并返回覆盖的模式数、$3\sigma$ 以内的样本比例，以及到最近中心的平均距离：

```{.python .input #convergence-mode-coverage-on-25-gaussians-5}
%%tab pytorch, jax
def mode_stats(x, centers, width=0.05):
    """Modes covered (each holds a fifth of an even share of the on-mode
    samples), fraction within three widths, mean distance."""
    dist = np.linalg.norm(x[:, None] - centers[None], axis=-1)
    near, idx = dist.min(axis=1), dist.argmin(axis=1)
    on = near <= 3 * width
    counts = np.bincount(idx[on], minlength=len(centers))
    covered = (counts >= on.sum() / len(centers) / 5).sum()
    return covered, on.mean(), near.mean()
```

`train_grid` 交替调用 `critic_step` 与 `generator_step`，共 10,000 步（批量大小 1,024），用 Adam，$\beta_1 = 0$（依 R3GAN：旋转向量场里正的一阶矩动量会缩小稳定区域），学习率（learning rate）按余弦从 $2 \times 10^{-3}$ 衰减到 $2 \times 10^{-4}$。

```{.python .input #convergence-mode-coverage-on-25-gaussians-3}
%%tab pytorch
def train_grid(centers, loss_D, loss_G, gamma, steps=10000, lr=2e-3,
               batch=1024, latent=64, seed=0, checkpoints=8):
    """Alternate critic and generator steps; at each checkpoint record the
    on-mode fraction of 2,000 samples, and the critic loss and E_q|grad D|^2
    averaged over the steps since the previous checkpoint."""
    torch.manual_seed(seed)
    dev, grid = centers.device, centers.cpu().numpy()
    net_G = d2l.make_mlp([latent, 256, 256, 2], nn.ReLU()).to(dev)
    net_D = d2l.make_mlp([2, 256, 256, 1], nn.LeakyReLU(0.2)).to(dev)
    opt_G, opt_D = [torch.optim.Adam(net.parameters(),  # lr on the device
                                     torch.tensor(lr, device=dev),
                                     betas=(0.0, 0.99),
                                     capturable=dev.type == 'cuda')
                    for net in (net_G, net_D)]
    scheds = [torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, lr / 10)
              for opt in (opt_G, opt_D)]
    logs, every = torch.zeros(2, device=dev), steps // checkpoints

    def step():
        real = sample_modes(centers, batch)
        with torch.no_grad():
            fake = net_G(torch.randn(batch, latent, device=dev))
        loss, _, grad_q = critic_step(net_D, opt_D, loss_D, real, fake, gamma)
        logs.add_(torch.stack([loss, grad_q]))  # summed on the device
        z = torch.randn(batch, latent, device=dev)
        generator_step(net_G, opt_G, loss_G, net_D,
                       sample_modes(centers, batch), z)

    step, trace = d2l.cuda_graphed(step, dev), []
    for t in range(1, steps + 1):
        step()
        for sched in scheds:
            sched.step()
        if t % every == 0:                   # checkpoint
            with torch.no_grad():
                x = net_G(torch.randn(2000, latent, device=dev)).cpu().numpy()
            trace.append((mode_stats(x, grid)[1], *(logs / every).tolist()))
            logs.zero_()
    return net_G, trace
```

```{.python .input #convergence-mode-coverage-on-25-gaussians-3}
%%tab jax
def train_grid(centers, loss_D, loss_G, gamma, steps=10000, lr=2e-3,
               batch=1024, latent=64, seed=0, checkpoints=8):
    """Alternate critic and generator steps; at each checkpoint record the
    on-mode fraction of 2,000 samples, and the critic loss and E_q|grad D|^2
    averaged over the steps since the previous checkpoint."""
    rngs = nnx.Rngs(seed)
    net_G = d2l.make_mlp([latent, 256, 256, 2], nnx.relu, rngs=rngs)
    net_D = d2l.make_mlp([2, 256, 256, 1], lambda x: nnx.leaky_relu(x, 0.2),
                         rngs=rngs)
    adam = optax.adam(optax.cosine_decay_schedule(lr, steps, alpha=0.1),
                      b1=0.0, b2=0.99)
    opt_G, opt_D = (nnx.Optimizer(net, adam, wrt=nnx.Param)
                    for net in (net_G, net_D))

    @nnx.jit
    def step(net_G, net_D, opt_G, opt_D, key, logs):
        k1, k2 = jax.random.split(key)
        z = jax.random.normal(k1, (2, batch, latent))    # critic, generator
        real = sample_modes(k2, centers, 2 * batch).reshape(2, batch, 2)
        fake = net_G(z[0])
        loss, _, grad_q = critic_step(net_D, opt_D, loss_D, real[0], fake,
                                      gamma)
        generator_step(net_G, opt_G, loss_G, net_D, real[1], z[1])
        return logs + jnp.stack([loss, grad_q])          # summed on the device

    step = nnx.cached_partial(step, net_G, net_D, opt_G, opt_D)
    trace, every, grid = [], steps // checkpoints, np.asarray(centers)
    keys = jax.random.split(rngs(), steps).reshape(checkpoints, every)
    for chunk in keys:                                   # one checkpoint each
        logs = jnp.zeros(2)
        for key in chunk:
            logs = step(key, logs)
        x = np.asarray(net_G(jax.random.normal(rngs(), (2000, latent))))
        trace.append((mode_stats(x, grid)[1], *(logs / every).tolist()))
    return net_G, trace
```

我们做一次 $2 \times 2$ 的析因实验，把两个目标（经典非饱和 `NS` 对 `pairing`）与 $\gamma = 0$（无惩罚）和 $\gamma = 1$（$R_1 + R_2$）交叉，每个格子三个随机种子（seed），另加一次 $\gamma = 10$ 的过阻尼运行。

```{.python .input #convergence-mode-coverage-on-25-gaussians-4}
%%tab pytorch
centers, latent = grid_centers().to(d2l.try_gpu()), 64
ns, pairing = (gan_loss_D, gan_loss_G), (d2l.rpgan_loss_D, d2l.rpgan_loss_G)
arms = {'NS': (*ns, 0.0, 3), 'NS + R1 + R2': (*ns, 1.0, 3),
        'pairing': (*pairing, 0.0, 3), 'pairing + R1 + R2': (*pairing, 1.0, 3),
        'pairing + R1 + R2, gamma=10': (*pairing, 10.0, 1)}
runs = {name: [] for name in arms}               # per run: samples, trace
for name, (loss_D, loss_G, gamma, n_runs) in arms.items():
    for seed in range(n_runs):
        net_G, trace = train_grid(centers, loss_D, loss_G, gamma,
                                  latent=latent, seed=seed)
        with torch.no_grad():
            z = torch.randn(10000, latent, device=centers.device)
            runs[name].append((net_G(z).cpu().numpy(), trace))
grid = centers.cpu().numpy()
```

```{.python .input #convergence-mode-coverage-on-25-gaussians-4}
%%tab jax
centers, latent = grid_centers(), 64
ns, pairing = (gan_loss_D, gan_loss_G), (d2l.rpgan_loss_D, d2l.rpgan_loss_G)
arms = {'NS': (*ns, 0.0, 3), 'NS + R1 + R2': (*ns, 1.0, 3),
        'pairing': (*pairing, 0.0, 3), 'pairing + R1 + R2': (*pairing, 1.0, 3),
        'pairing + R1 + R2, gamma=10': (*pairing, 10.0, 1)}
runs, key = {name: [] for name in arms}, jax.random.key(1)  # samples, trace
for name, (loss_D, loss_G, gamma, n_runs) in arms.items():
    for seed in range(n_runs):
        net_G, trace = train_grid(centers, loss_D, loss_G, gamma,
                                  latent=latent, seed=seed)
        key, subkey = jax.random.split(key)
        z = jax.random.normal(subkey, (10000, latent))
        runs[name].append((np.asarray(net_G(z)), trace))
grid = np.asarray(centers)
```

现在对每次运行的 10,000 个生成样本列出 `mode_stats`，并附上评论家最终的平方梯度范数 $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$：

```{.python .input #convergence-mode-coverage-on-25-gaussians-2}
%%tab pytorch, jax
print(f'{"arm":28} run  modes  on-mode  distance  E_q|grad D|^2')
for name, results in runs.items():
    for seed, (x, trace) in enumerate(results):
        modes, on, dist = mode_stats(x, grid)
        print(f'{name:28} {seed:3}  {modes:2}/25  {on:7.2f}  {dist:8.2f}'
              f'  {trace[-1][2]:13.1e}')
```

把四支主要实验臂（arm）第一次运行的 3,000 个生成样本，对着 25 个模式中心（`grid`）画出来，模式覆盖的差别就直接看得见：

```{.python .input #convergence-mode-coverage-on-25-gaussians-7}
%%tab pytorch, jax
fig, axes = d2l.plt.subplots(1, 4, figsize=(10, 2.9))
for ax, name in zip(axes, list(runs)[:4]):
    x = runs[name][0][0][:3000]               # run 0; centers drawn last
    d2l.plot([x[:, 0], grid[:, 0]], [x[:, 1], grid[:, 1]],
             fmts=('C1.', 'C0x'), xlim=(-5, 5), ylim=(-5, 5), axes=ax)
    ax.set_title(name)
    ax.set_aspect('equal')
fig.tight_layout()
```

结果把梯度惩罚和配对损失各自的作用分开了：

- **梯度惩罚推动模式覆盖：** 没有惩罚（$\gamma = 0$）时，评论家梯度仍然很陡（$\mathbb{E}_q\|\nabla_x D\|^2 \in [0.7, 17]$），模式覆盖不可靠（视种子落到 12–25 个模式）。$\gamma = 1$ 的 $R_1 + R_2$ 把评论家梯度压低三个数量级（$\sim 10^{-3}$），`NS` 和 `pairing` 的每一次运行都覆盖全部 25 个模式。
- **$\gamma$ 很大时的过阻尼：** 把 $\gamma$ 加到 $10$，评论家被压得过平（$\sim 10^{-4}$），收敛变慢，10,000 步之后只有 20–30% 的样本落在某个模式的 $3\sigma$ 以内。

最后，查看检查点（checkpoint）轨迹就能看出，为什么一条平静的评论家损失曲线必须小心解读：

```{.python .input #convergence-mode-coverage-on-25-gaussians-6}
%%tab pytorch, jax
traces = {name: np.array(results[0][1]) for name, results in runs.items()}
for col, stat in enumerate(['on-mode fraction', 'critic loss']):
    print(f'{stat} of run 0 at every 1,250 steps')
    for name, trace in traces.items():         # trace: (checkpoint, stat)
        print(f'  {name:28}', ' '.join(f'{v:4.2f}' for v in trace[:, col]))
```

在受罚的运行里，评论家损失从第一个检查点起就停在均衡值附近（`NS` 为 $2\log 2 \approx 1.39$，`pairing` 为 $\log 2 \approx 0.69$），即便那时只有 1–3% 的生成样本落在模式上，因为梯度惩罚让 $D(x)$ 处处都很小。均衡的评论家损失说明评论家是平的，并不说明生成器已经收敛。

## 小结

在两参数的 Dirac-GAN 上（$p = \delta_0, q_\theta = \delta_\theta, D_\psi(x) = \psi x$），连续时间梯度流在半径恒定的圆上绕行，同步离散步向外旋出，交替离散步困在一条有界带里。减去零中心的梯度惩罚 $R_1 = \frac{\gamma}{2}\mathbb{E}_p[\|\nabla_x D(x)\|^2]$ 与 $R_2 = \frac{\gamma}{2}\mathbb{E}_q[\|\nabla_{x'} D(x')\|^2]$，对每一个 $\gamma > 0$ 都把雅可比特征值移进开的左半平面（$\operatorname{Re}(\nu_{1,2}) < 0$），均衡因而局部指数稳定。均衡附近，$R_1 + R_2$ 是作用在 $p - q$ 上的空间低通滤波器，logistic 损失下截止长度尺度为 $2\sqrt{\gamma}$，在大尺度上的 $2\,\mathrm{JS}(p, q)$ 和细尺度上的平方对偶 Sobolev 范数 $\|p - q\|_{\dot H^{-1}(m)}^2$ 之间插值。经验上，在 25 高斯网格上，$\gamma = 1$ 的 $R_1 + R_2$ 把评论家陡度压低三个数量级，并且在经典 logistic 目标和相对配对目标下都得到完全的模式覆盖。

## 练习

1. [code] **Dirac-GAN 的离散时间稳定性。** 步长为 $h$ 的同步梯度下降把 $(\theta, \psi)$ 映到 $(\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$。
    1. 证明 $\gamma = 0$ 时，离散更新在 $(0, 0)$ 处的雅可比矩阵有特征值 $1 \pm i\,h\,\ell'(0)$，对每一个 $h > 0$ 其模为 $\sqrt{1 + h^2\ell'(0)^2} > 1$。
    1. $\gamma > 0$ 时，特征值为 $1 + h\nu_{1,2}$，$\nu_{1,2}$ 来自 :eqref:`eq_gan_dirac_pen`。证明在欠阻尼区 $\gamma < 2\ell'(0)$，离散更新局部稳定（$|1 + h\nu_{1,2}| < 1$）当且仅当 $h < \gamma / \ell'(0)^2$。
    1. 在 $\gamma = 0.3$（$\ell'(0) = \tfrac12$，阈值 $h = 1.2$）处核验这个阈值：以 $h = 1.1$ 和 $h = 1.3$ 运行 `trajectory(euler_step, (0.1, 0.1), h, 3000, gamma=0.3)`。
   :exlabel:`ex_convergence-discrete-simultaneous-update-dirac`

1. **Dirac-GAN 上受罚的最优反应。** 考虑 Dirac-GAN 上 $\ell = \log \sigma$ 时的 $V_\gamma(\theta) = \sup_\psi \{V(\theta, \psi) - \gamma\psi^2\}$。
    1. 证明 $\theta$ 很小时，最大化的斜率为 $\psi^\star \approx -\ell'(0)\theta / (2\gamma)$，且 $V_\gamma(\theta) = 2\ell(0) + \frac{\ell'(0)^2}{4\gamma}\theta^2 + O(\theta^4)$，与 :eqref:`eq_gan_sobolev` 相符，其中 $W_2(\delta_0, \delta_\theta) = |\theta|$。
    1. 现在让 $D$ 取遍所有可微函数，惩罚为 $\gamma\int m\,\|\nabla_x D\|^2$。证明对点质量 $p = \delta_0$ 与 $q_\theta = \delta_\theta$（$\theta \neq 0$），$\sup_D \{V_\ell(D) - R_1 - R_2\} = 2\sup_t \ell(t)$ 与 $\theta$ 无关。一个有限的神经网络评论家为什么仍能在空隙上给出非零梯度？
   :exlabel:`ex_convergence-penalized-best-response`

1. **只惩罚 $R_1$，对照 $R_1 + R_2$。** 设 $p = \delta_0$、$q = \delta_1$、$\ell = \log \sigma$，并考虑二次评论家 $D_c(x) = -cx^2$（$c \geq 0$）。
    1. 对 $D_c$ 算出 $R_1$ 与 $R_2$，并证明 $V_\ell(D_c) - R_1$ 对 $c$ 严格递增，因此没有有限的最大化点。
    1. 证明在非饱和生成器损失 $-\log \sigma(D_c(x'))$ 下，$x' = 1$ 处生成器梯度的大小随 $c$ 无界增长，而减去 $R_1 + R_2$ 则给出有限的最大化点 $c^\star < 1/(8\gamma)$。
   :exlabel:`ex_convergence-one-sided-penalty`

1. [code] **Dirac-GAN 上的交替更新。** ● 交替更新先做 $\psi_{k+1} = \psi_k + h\,u_\psi(\theta_k, \psi_k)$，再做 $\theta_{k+1} = \theta_k + h\,u_\theta(\theta_k, \psi_{k+1})$。
    1. 在 $(0, 0)$ 处对 $\gamma = 0$ 把复合更新线性化，证明其雅可比矩阵的行列式为 $1$，且特征值落在单位圆上当且仅当 $h\,\ell'(0) \leq 2$。
    1. 对 $h \in \{0.2, 1, 3, 5\}$ 在 $\gamma = 0$ 运行 `trajectory(alt_step, (0.1, 0.1), h, 10**5)`，记下最后 $10^4$ 步的最小与最大半径，并与 $\gamma = 0.3$、$h = 0.2$ 比较。
   :exlabel:`ex_convergence-alternating-updates`

1. [code] **局部二次价值与低通滤波。** ● 记 $\mathcal{A} = |\ell''(0)|\,m + \gamma\mathcal{L}_m$，其中 $\mathcal{L}_m D = -\nabla \cdot (m \nabla D)$。
    1. 用分部积分证明

       $$|\ell''(0)|\int m\,D^2 + \gamma\int m\,\|\nabla_x D\|^2 = \langle D, \mathcal{A}D \rangle$$

       并用沿射线 $t D_0$ 的最大化以及 Cauchy–Schwarz 不等式推出 :eqref:`eq_gan_local_value`。
    1. 设 $p = \mathcal{N}(0, 1)$，$q(x) = p(x)(1 + 0.1\sin(\omega x))$。用 `penalized_value`，对 $\omega \in \{0.5, 2, 8\}$ 计算 $\gamma \in \{0.01, 0.1, 1\}$ 处受罚价值与 $\gamma = 0$ 处未受罚价值之比，并与 $m$ 均匀时的傅里叶衰减因子 $(1 + 4\gamma\omega^2)^{-1}$ 比较。
   :exlabel:`ex_convergence-prove-eqref-eq-gan`

1. [code] **Dirac-GAN 上一中心惩罚的动力学。** ● 考虑 WGAN 的线性收益 $\ell(t) = t$（$\ell'(0) = 1$），并从评论家目标里减去一中心的惩罚 $\frac{\gamma}{2}(|\psi| - 1)^2$。
    1. 证明 $\psi \neq 0$ 时同步梯度场永不消失，并找出 $\psi \to 0^\pm$ 时其单侧极限消失的生成器位置 $\theta$。
    1. 把 `dirac_field` 改成一中心的惩罚，从 $(1, 1)$ 出发、以 $h = 0.01$ 跑 `trajectory` 40,000 步，取 $\gamma = 1$ 与 $\gamma = 3$，核验 $\gamma = 3$ 时生成器停在 $\theta = 3$。
   :exlabel:`ex_convergence-one-centered-dynamics`

[讨论](https://d2l.discourse.group/t/36811)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §16.4]{.kicker}

极小极大博弈的动力学与梯度惩罚<br>**Dirac-GAN · 旋转向量场 · 外旋与极限环 · 零中心的 $R_1$ 与 $R_2$ 惩罚 · 对偶 Sobolev 滤波 · R3GAN**
:::
:::

::: {.slide title="均衡的存在对梯度收敛（Equilibrium Existence vs. Gradient Convergence）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **静态最优对耦合动力学：** §{num:sec_basic_gan}–§{num:sec_gan_relativistic} 假定 $D$ 停在 $D^\star$，实践里双方却都在走增量梯度步，彼此挪动对方的目标。
- **最小的反例（Mescheder et al., 2018）：** 即便在唯一均衡为 $(0, 0)$ 的两参数极小极大博弈上，从 $(1, 1)$ 走 $300$ 步同步梯度（$h = 0.2$），到 $(0, 0)$ 的距离也从 $1.41$ **加倍**到 $2.87$。
- **关键问题：** 零中心的惩罚（$R_1, R_2$）怎样让均衡局部指数稳定？
:::

::: {.col .fig .big}
@fig:ch16-gan-equilibrium-spiral
:::
:::
:::

::: {.slide title="Dirac-GAN：两参数极小极大系统（The Dirac-GAN: A Two-Parameter Minimax System）"}
[最小解析模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$V(\theta, \psi) = \ell\big(D_\psi(0)\big) + \ell\big(-D_\psi(\theta)\big) = \ell(0) + \ell(-\psi\theta)$$

- **两个标量参数（Mescheder et al., 2018）：** 真实数据 $p = \delta_0$，生成器 $q_\theta = \delta_\theta$（$q_\theta = p \iff \theta = 0$），线性评论家 $D_\psi(x) = \psi x$。
- **不连续的最优反应：** 对任意 $\theta \neq 0$，对 $\psi$ 最大化把 $\psi\theta$ 送到 $-\infty$，得到平坦的价值 $\sup_\psi V(\theta, \psi) = \ell(0)$，斜率为零。
:::

::: {.col .fig}
@fig:ch16-gan-dirac-setup
:::
:::
:::

::: {.slide title="连续时间梯度流在圆上绕行（Continuous-Time Gradient Flow Orbits on Circles）"}
[旋转向量场]{.kicker}

::: {.cols .vc}
::: {.col}
$$\dot{\theta} = -\partial_\theta V = \psi\,\ell'(-\psi\theta), \qquad \dot{\psi} = +\partial_\psi V = -\theta\,\ell'(-\psi\theta)$$

- **半径严格守恒：** 速度 $\mathbf{u}(\theta, \psi) = \ell'(-\psi\theta)(\psi, -\theta)$ 与 $(\theta, \psi)$ 正交，故 $\frac{d}{dt}(\theta^2 + \psi^2) = 0$。
- **虚的雅可比特征值：** 在 $(0, 0)$ 线性化得到 $J = \left(\begin{smallmatrix} 0 & \ell'(0) \\ -\ell'(0) & 0 \end{smallmatrix}\right)$，特征值 $\nu_{1,2} = \pm i\,\ell'(0)$——一个线性**中心**，轨迹永远在圆上绕。
:::

::: {.col .fig}
@fig:ch16-gan-circular-flow
:::
:::
:::

::: {.slide title="离散时间：外旋对有界带（Discrete Time: Outward Spirals vs. Limit Bands）"}
[离散化的隐患]{.kicker}

::: {.cols .vc}
::: {.col}
$$\|(\theta, \psi) + h\,\mathbf{u}\|^2 = \|(\theta, \psi)\|^2 + h^2\|\mathbf{u}\|^2 > \|(\theta, \psi)\|^2$$

- **同步 Euler 步对所有 $h > 0$ 都向外旋：** 由于 $\mathbf{u} \perp (\theta, \psi)$，每一步都增大半径（特征值 $1 \pm i\,h\,\ell'(0)$ 的模 $> 1$）。
- **交替步保面积：** 把 $\psi$ 与 $\theta$ 的两个半步复合，得到行列式为 $1$ 的 $2 \times 2$ 矩阵，迭代困在一条有界环带里，并不收敛。
:::

::: {.col .fig}
@fig:ch16-gan-euler-vs-alt
:::
:::
:::

::: {.slide title="无惩罚与受罚流的相图（Phase Portraits of Unpenalized and Penalized Flow）"}
[数值积分]{.kicker}

从 $(\theta_0, \psi_0) = (1, 1)$（初始半径 $\sqrt{2} \approx 1.41$）积分 Dirac-GAN，四种动力学状态都得到证实：

::: {.cols .vc}
::: {.col}
- **左（`flow`）：** 连续 RK4 积分在半径 $1.41$ 的圆上绕行。
- **中（`steps`，$h = 0.2$）：** $300$ 步同步更新向外旋到半径 $2.87$，而 $2{,}000$ 步交替更新在 $[1.34, 1.42]$ 内绕行。
- **右（`penalized`，$h = 0.2$）：** 加上零中心的评论家惩罚，同步 Euler 步直接走向 $(0, 0)$（$\gamma = 0.3$ 时半径到 $6.5 \times 10^{-4}$，$\gamma = 1.0$ 时到 $7 \times 10^{-12}$）。
:::

::: {.col .fig .big}
@!convergence-phase-portraits-1
:::
:::
:::

::: {.slide title="零中心的梯度惩罚（R₁ 与 R₂）（Zero-Centered Gradient Penalties (R₁ and R₂)）"}
[给评论家加阻尼]{.kicker}

::: {.cols .vc}
::: {.col}
$$R_1 = \frac{\gamma}{2}\,\mathbb{E}_{x \sim p}\Big[\big\|\nabla_x D(x)\big\|^2\Big], \qquad R_2 = \frac{\gamma}{2}\,\mathbb{E}_{x' \sim q}\Big[\big\|\nabla_{x'} D(x')\big\|^2\Big]$$

- **为什么惩罚输入梯度？** $q = p$ 时，最优对数比评论家 $D^\star(x) = \log(p/q) = 0$ **完全是平的**（$\nabla_x D^\star = \mathbf{0}$），因此惩罚 $\|\nabla_x D\|^2$ 并不挪动均衡 $q = p$。
- **混合惩罚：** 最大化 $V_\ell(D) - R_1 - R_2$ 减去的是 $R_1 + R_2 = \gamma\,\mathbb{E}_{x \sim m}[\|\nabla_x D(x)\|^2]$。
:::

::: {.col .fig}
@fig:ch16-gan-r1-r2-flat
:::
:::
:::

::: {.slide title="特征值与谐振子的三种阻尼状态（Eigenvalues and Three Oscillator Damping Regimes）"}
[阻尼谐振子]{.kicker}

::: {.cols .vc}
::: {.col}
$$J_\gamma = \begin{pmatrix} 0 & \ell'(0) \\ -\ell'(0) & -\gamma \end{pmatrix}, \qquad \nu_{1,2} = -\frac{\gamma}{2} \pm \sqrt{\frac{\gamma^2}{4} - \ell'(0)^2}$$

- **对所有 $\gamma > 0$ 都局部指数稳定：** 三种振子状态里都有 $\operatorname{Re}(\nu_{1,2}) < 0$（欠阻尼 $0 < \gamma < 2\ell'(0)$，临界阻尼 $\gamma = 2\ell'(0)$，过阻尼 $\gamma > 2\ell'(0)$）。
- **过阻尼的陷阱（$\gamma \gg 1$）：** 慢特征值 $\nu_{\textrm{slow}} \approx -\ell'(0)^2/\gamma \to 0$，在 $\gamma$ 过大时拖慢生成器的收敛。
:::

::: {.col .fig}
@fig:ch16-gan-damping-regimes
:::
:::
:::

::: {.slide title="网络的局部收敛与惩罚设计（Local Network Convergence and Penalty Design）"}
[推广与设计规则]{.kicker}

::: {.cols .vc}
::: {.col}
- **局部指数收敛（Mescheder et al., 2018）：** 在 $q_{\theta^\star} = p$ 且 $D_{\psi^\star}$ 于 $\operatorname{supp}(p)$ 上为平的附近，带 $R_1$/$R_2$ 的同步与交替更新指数收敛。
- **零中心（$R_1, R_2$）对一中心（WGAN-GP）：** WGAN-GP 即便在 $q = p$ 也强迫单位斜率 $\|\nabla_x D\| = 1$。Dirac-GAN 于是永远到不了原点：$\gamma \geq 2$ 时停在 $|\theta| = \gamma$，更小的 $\gamma$ 则打转。
- **为什么 $R_1 + R_2$ 胜过只用 $R_1$：** 离均衡远时（$p = \delta_0, q = \delta_1$），二次评论家 $D_c(x) = -cx^2$ 在 $x = 0$ 处 $R_1 = 0$，于是 $c \to \infty$；加上 $R_2$ 把 $c^\star$ 封在 $1/(8\gamma)$ 以下。
:::

::: {.col .fig .big}
@fig:ch16-gan-zero-vs-one-gp
:::
:::
:::

::: {.slide title="惩罚对局部价值函数的影响（Effect of Penalties on the Local Value Function）"}
[二次展开与高斯平移]{.kicker}

减去 $R_1 + R_2 = \gamma\int m\,\|\nabla_x D\|^2$ 怎样改变均衡附近的散度？把 $\ell(t) \approx \ell(0) + \ell'(0)t - \frac{1}{2}|\ell''(0)|t^2$ 对 $D$ 展开到二阶，得到：

$$V_\ell(D) - R_1 - R_2 \approx 2\ell(0) + \ell'(0)\,\langle p - q,\, D\rangle - |\ell''(0)|\int m\,D^2 - \gamma\int m\,\|\nabla_x D\|^2$$

- **一维高斯平移（$p = \mathcal{N}(0, 1)$，$q = \mathcal{N}(\mu, 1)$，线性评论家 $D(x) = cx$）：** $\mu$ 很小时，在 logistic 损失下（$\ell'(0) = \frac{1}{2}, |\ell''(0)| = \frac{1}{4}$）最大化 $-\ell'(0)\mu c - (|\ell''(0)| + \gamma)c^2$，把最优斜率和局部价值都按 $1 + 4\gamma$ 缩小：
  $$c^\star = -\frac{\mu}{1 + 4\gamma}, \qquad V_\gamma(D^\star) - 2\ell(0) \approx \frac{\mu^2}{4 + 16\gamma}$$
:::

::: {.slide title="惩罚对局部价值函数的影响（核对）（Effect of Penalties on the Local Value Function (check)）" layout="tall-output"}
[二次展开与高斯平移]{.kicker}

在网格上精确求解受罚博弈（对 $D$ 做牛顿上升），并与局部价值 $\mu^2/(4 + 16\gamma)$ 和大 $\gamma$ 价值 $\mu^2/(16\gamma)$ 比较：

@!convergence-a-gaussian-shift
:::

::: {.slide title="对偶 Sobolev 范数与空间低通滤波（Dual Sobolev Norm and Spatial Low-Pass Filtering）"}
[多尺度解释]{.kicker}

::: {.cols .vc}
::: {.col}
$$\sup_D V_\gamma(D) - 2\ell(0) \approx \frac{\ell'(0)^2}{4}\Big\langle p - q,\; \big(|\ell''(0)|\,m + \gamma\mathcal{L}_m\big)^{-1}(p - q)\Big\rangle$$

- **在 JS 与对偶 Sobolev 范数之间插值：** 取 $\mathcal{L}_m D = -\nabla \cdot (m\nabla D)$，局部价值在 $\gamma \to 0$ 时从 $2\,\mathrm{JS}(p, q)$ 过渡到 $\gamma \to \infty$ 时的 $\frac{\ell'(0)^2}{4\gamma}\|p - q\|_{\dot{H}^{-1}(m)}^2$。
- **空间低通滤波器：** 把傅里叶波数 $\omega$ 按 $(|\ell''(0)| + \gamma\omega^2)^{-1}$ 衰减，截止长度尺度为 $2\sqrt{\gamma}$（$\gamma$ 的单位是**长度的平方**）。
:::

::: {.col .fig}
@fig:ch16-gan-sobolev-filter
:::
:::
:::

::: {.slide title="实现可微的 R₁ + R₂ 惩罚（Implementing Differentiable R₁ + R₂ Penalties）"}
[高阶自动微分]{.kicker}

每个样本的评论家得分 $D(x_i)$ 只依赖行 $x_i$（前提是不用批量归一化），因此把和 $\sum_i D(x_i)$ 对输入批量 $x$ 求导，一次反向传播就算出每个样本的输入梯度 $\nabla_{x_i} D(x_i)$：

@convergence-the-loss-in-code-2

::: {.d2l-note}
**计算代价：** 把输入梯度留在自动微分图里，优化器才能对评论家参数求导 $\|\nabla_x D(x)\|^2$，于是每一次受罚的评论家更新大约花费**两次反向传播**。
:::
:::

::: {.slide title="R3GAN 的评论家与生成器步函数（The R3GAN Critic and Generator Step Functions）" layout="tight"}
[代码里的训练配方]{.kicker}

R3GAN（Huang et al., 2024）把相对配对损失（`rpgan_loss_D`、`rpgan_loss_G`）与 $R_1 + R_2$ 配在一起。`critic_step` 在 `loss_D + gamma / 2 * (r1 + r2).mean()` 上更新 `net_D`，并返回未缩放的 $R_1$ 与 $R_2$ 批量均值供记录：

@-convergence-the-loss-in-code-1[1-14]
:::

::: {.slide title="R3GAN 的评论家与生成器步函数（续）（The R3GAN Critic and Generator Step Functions (cont.)）" layout="tight"}
[代码里的训练配方]{.kicker}

`generator_step` 对着当前评论家，在生成器损失上走一步：

@convergence-the-loss-in-code-1[15-]
:::

::: {.slide title="模式覆盖基准：5×5 网格上的 25 个高斯（Mode-Coverage Benchmark: 25 Gaussians on a 5×5 Grid）"}
[实验设置]{.kicker}

::: {.cols .vc}
::: {.col}
- **$5 \times 5$ 高斯网格（间距 $2.0$，$\sigma = 0.05$）：** 3 层 ReLU 的 MLP 生成器（$64 \to 256 \to 256 \to 2$）和泄漏 ReLU 评论家，用 Adam **$\beta_1 = 0, \beta_2 = 0.99$** 训练 $10{,}000$ 步。
- **$2 \times 2$ 析因设计（每支实验臂 3 个种子）：** 把目标（`NS` 对 `pairing`）与惩罚（$\gamma = 0$ 对 $\gamma = 1$）交叉，另加过阻尼的 $\gamma = 10$ 对照。
- **四项定量指标：** 覆盖的模式（共 $25$ 个）、在模式上的比例（$3\sigma = 0.15$ 以内）、到最近中心的平均距离，以及评论家陡度 $\mathbb{E}_q[\|\nabla_x D(x')\|^2]$。
:::

::: {.col .fig .big}
@fig:ch16-gan-25g-factorial
:::
:::
:::

::: {.slide title="25 高斯的结果：惩罚推动覆盖（25-Gaussian Results: Penalties Drive Coverage）" layout="code"}
[定量比较]{.kicker}

在第 $10{,}000$ 步评估 $10{,}000$ 个样本，就把每种成分的作用分开了：

@!convergence-mode-coverage-on-25-gaussians-2

- **梯度惩罚（$\gamma = 1$ 的 $R_1 + R_2$）推动模式覆盖：** 没有惩罚（$\gamma = 0$）时，评论家梯度仍然很陡（$\mathbb{E}_q\|\nabla_x D\|^2 \in [0.7, 17]$），模式覆盖不可靠（$12\text{--}25$ 个模式）。$\gamma = 1$ 时，评论家陡度下降三个数量级（$\sim 10^{-3}$），`NS` 和 `pairing` 下**每一次运行都覆盖全部 $25$ 个模式**。
:::

::: {.slide title="看见模式覆盖与过阻尼（Visualizing Mode Coverage and Overdamping）"}
[空间分布]{.kicker}

@!convergence-mode-coverage-on-25-gaussians-7

- **受罚对无惩罚：** 两支 $\gamma = 1$ 的实验臂（`NS + R1 + R2` 与 `pairing + R1 + R2`）都填满全部 $25$ 个网格中心，无惩罚的运行则丢掉模式，或让团簇疏密不均。
- **细丝为什么连着相邻模式：** 连续的 ReLU 生成器把连通的高斯潜空间 $\mathcal{N}(0, I_{64})$ 映到一张连通曲面上，模式之间留下细桥。
- **过阻尼（$\gamma = 10$）：** 把评论家压得过平（$\mathbb{E}_q\|\nabla_x D\|^2 \sim 10^{-4}$）会拖慢收敛，$10{,}000$ 步之后只有 $20\text{--}30\%$ 的样本落在某个模式的 $3\sigma$ 以内。
:::

::: {.slide title="诊断陷阱：平静的损失什么也证明不了（Diagnostic Pitfall: Calm Losses Certify Nothing）" layout="tall-output"}
[监测上的隐患]{.kicker}

把在模式上的样本比例和评论家损失，在全部 $8$ 个检查点上对照（每 $1{,}250$ 步一次），就露出一个要紧的监测隐患：

@!convergence-mode-coverage-on-25-gaussians-6

::: {.d2l-note .warn}
**为什么均衡的评论家损失证明不了收敛：** 每一次受罚的运行里，评论家损失从第 $1{,}250$ 步的第一个检查点起就停在精确的均衡值（`NS` 为 $2\log 2 \approx 1.39$；`pairing` 为 $\log 2 \approx 0.69$）——那时只有 **$1\text{--}3\%$** 的生成样本落在模式上。因为 $R_1 + R_2$ 迫使 $D(x)$ 几乎处处保持平坦，均衡的评论家损失只确认评论家被阻尼住了，绝不说明 $q$ 已经匹配 $p$。
:::
:::

::: {.slide title="概念检查：极小极大动力学与惩罚（Concept Check: Minimax Dynamics and Penalties）"}
[检查你的理解]{.kicker}

检验你对极小极大旋转动力学和零中心梯度惩罚的理解：

1. **离散 Euler 的稳定阈值：** 在 logistic 损失的受罚 Dirac-GAN 上（$\ell'(0) = \frac{1}{2}$），欠阻尼区 $\gamma < 1$ 的连续雅可比特征值为 $\nu_{1,2} = -\frac{\gamma}{2} \pm i\sqrt{\ell'(0)^2 - \gamma^2/4}$。同步离散 Euler 步收敛（$|1 + h\nu_{1,2}| < 1$）的最大步长 $h$ 是多少？$\gamma = 0.3$ 时它的数值是多少？
2. **受罚的高斯平移：** 对 $p = \mathcal{N}(0, 1)$ 与 $q = \mathcal{N}(\mu, 1)$，小平移 $\mu = 0.2$，logistic 损失下，$\gamma = 1$ 把最优线性评论家斜率 $c^\star$ 相对 $\gamma = 0$ 缩小多少倍？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 因为 $\nu_1 \nu_2 = |\nu|^2 = \ell'(0)^2$ 且 $2\operatorname{Re}(\nu) = -\gamma$，有 $|1 + h\nu|^2 = 1 - h\gamma + h^2\ell'(0)^2 < 1$ $\iff$ $h < \frac{\gamma}{\ell'(0)^2} = \mathbf{4\gamma}$。$\gamma = 0.3$ 时，同步 Euler 步在 **$h < 1.2$** 时收敛。
2. 因为 $c^\star = -\frac{\mu}{1 + 4\gamma}$，取 $\gamma = 1$ 把评论家斜率和局部二次价值 $\frac{\mu^2}{4 + 16\gamma}$ 都缩小 $1 + 4(1) = \mathbf{5\times}$。
:::
:::

::: {.slide title="概念检查：极小极大动力学与惩罚（续）（Concept Check: Minimax Dynamics and Penalties (cont.)）"}
[检查你的理解]{.kicker}

3. **Dirac-GAN 上的配对：** 把单样本 logistic 损失换成相对配对损失 $\ell(D_\psi(0) - D_\psi(\theta))$，无惩罚 Dirac-GAN 的向量场会变吗？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. **不会。** 因为 $D_\psi(0) = 0$，配对目标 $\ell(D_\psi(0) - D_\psi(\theta)) = \ell(-\psi\theta)$ 与单样本目标 $\ell(0) + \ell(-\psi\theta)$ 只差常数 $\ell(0)$，给出完全相同的旋转向量场。
:::
:::

::: {.slide title="小结：动力学、梯度惩罚与 R3GAN（Summary: Dynamics, Gradient Penalties, and R3GAN）"}
[要点]{.kicker}

| 动力学状态 / 机制 | 数学形式 | 雅可比特征值 / 价值 | 训练行为与实际作用 |
| :--- | :--- | :--- | :--- |
| **无惩罚的 Dirac-GAN 流** | $\dot{\theta} = \psi\ell'(-\psi\theta)$，$\dot{\psi} = -\theta\ell'(-\psi\theta)$ | $\nu_{1,2} = \pm i\,\ell'(0)$（线性中心） | $\frac{d}{dt}(\theta^2 + \psi^2) = 0$；在半径恒定的圆上绕行 |
| **离散同步步** | $(\theta, \psi) \mapsto (\theta, \psi) + h\,\mathbf{u}(\theta, \psi)$ | $1 \pm i\,h\,\ell'(0)$（$|\lambda| = \sqrt{1 + h^2\ell'(0)^2} > 1$） | 对每一个步长 $h > 0$ 都向外旋出 |
| **离散交替步** | 评论家半步 $\to$ 生成器半步 | $\det = 1$；$h\ell'(0) \le 2$ 时在单位圆上 | 保面积的剪切；在有界带里绕行 |
| **零中心的惩罚（$R_1, R_2$）** | $R_1 + R_2 = \gamma\,\mathbb{E}_m[\|\nabla_x D(x)\|^2]$ | $\nu_{1,2} = -\frac{\gamma}{2} \pm \sqrt{\frac{\gamma^2}{4} - \ell'(0)^2}$（$\operatorname{Re} < 0$） | 对所有 $\gamma > 0$ 都局部指数收敛 |
| **局部受罚价值** | $\frac{\ell'(0)^2}{4}\langle p - q, (|\ell''(0)|m + \gamma\mathcal{L}_m)^{-1}(p - q)\rangle$ | 把高斯平移缩小 $1 + 4\gamma$ | 在截止尺度 $2\sqrt{\gamma}$ 以下对 $p - q$ 做低通滤波（$\dot{H}^{-1}(m)$） |
| **R3GAN 配方** | $\operatorname{softplus}(D(x') - D(x)) + \frac{\gamma}{2}(R_1 + R_2)$ | 配上 Adam $\beta_1 = 0$，且不用批量归一化 | 把评论家陡度压低 $1000\times$；覆盖全部 $25$ 个模式 |
:::

