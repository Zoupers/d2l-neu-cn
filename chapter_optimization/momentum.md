# 动量（Momentum）
:label:`sec_momentum`

在 :numref:`sec_gd` 中，我们看到普通梯度下降（gradient descent）为什么在病态（ill-conditioned）山谷里难以推进：最陡的曲率（curvature）$\lambda_{\max}$ 规定了稳定性上限（stability ceiling）$\eta < 2/\lambda_{\max}$，于是最平坦的方向 $\lambda_{\min}$ 每一步至多收缩 $O(1/\kappa)$，其中 $\kappa = \lambda_{\max}/\lambda_{\min}$ 是条件数（condition number）。普通梯度下降慢，是因为每一步只依靠瞬时梯度 $\mathbf{g}_t$。然而近期梯度的历史带着清楚的几何信息：沿着谷底，相继的梯度始终指向同一方向；横跨陡壁时，迭代点（iterate）从一侧冲到另一侧，梯度的符号则来回交替。

:citet:`Polyak.1964` 提出沿着过去梯度的指数加权和（exponentially weighted sum）迈步，这个和称为**速度（velocity）**，使平坦方向上持续的分量累积起来，陡方向上振荡的分量相互抵消。这好比一颗重球在槽中滚下、同时对抗摩擦。**重球动量（heavy-ball momentum）**把二次碗（quadratic bowl）上最坏情况的迭代次数从 $O(\kappa)$ 降到 $O(\sqrt{\kappa})$，代价只是给每个参数（parameter）存一份速度缓冲区（buffer）。

本节分析速度的递推、它的有效步长（effective step size）与记忆时间尺度（memory timescale），以及经由临界阻尼（critical damping）得到的 $\sqrt{\kappa}$ 加速（acceleration）律。随后，我们在全批量（full-batch）softmax 回归（softmax regression）上，以及 `FashionCNN` 的小批量（minibatch）训练上检验动量，介绍带前瞻（look-ahead）的 Nesterov 动量（Nesterov momentum），并建立调节 $\beta$ 与 $\eta$ 的实用规则。

```{.python .input #momentum}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #momentum}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #momentum-1}
%%tab pytorch
import random
```

## 动量法（The Momentum Method）

### 速度与有效步长（Velocity and Effective Step Size）

给定第 $t$ 步的梯度 $\mathbf{g}_t$（精确梯度或小批量梯度），重球动量维护一个速度向量（vector）$\mathbf{v}_t$，初始化为 $\mathbf{v}_0 = \mathbf{0}$，并按下面的方式更新：

$$
\begin{aligned}
\mathbf{v}_t &= \beta\, \mathbf{v}_{t-1} + \mathbf{g}_t, \\
\mathbf{x}_{t+1} &= \mathbf{x}_t - \eta\, \mathbf{v}_t,
\end{aligned}
$$
:eqlabel:`eq_momentum`

其中 $\beta \in [0, 1)$ 是动量系数（momentum coefficient）（$\beta = 0$ 时退回梯度下降）。把递推展开，速度就是全部过去梯度的指数加权和：

$$\mathbf{v}_t = \sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k} = \mathbf{g}_t + \beta\, \mathbf{g}_{t-1} + \beta^2\, \mathbf{g}_{t-2} + \cdots + \beta^{t-1}\, \mathbf{g}_1.$$

考虑这个加权和对山谷 $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$（$\lambda_1 = 0.2, \lambda_2 = 4$）的两个坐标做了什么。取 $\eta = 0.6$——已经高于普通梯度下降的稳定性极限 $2/\lambda_2 = 0.5$，普通梯度下降沿 $x_2$ 每一步乘以 $1 - 4(0.6) = -1.4$，因而发散（diverge）。加上动量 $\beta = 0.5$ 后，轨迹稳住了，两个坐标在 $20$ 步内都进入离原点 $0.01$ 的范围：

```{.python .input #momentum-the-momentum-method-1}
%%tab pytorch, jax
h1, h2 = d2l.VALLEY_CURVATURES
f_valley, valley_grad = d2l.f_valley, d2l.valley_grad

def momentum_2d(x1, x2, v1, v2, f_grad, eta, beta):
    g1, g2 = f_grad(x1, x2)
    v1, v2 = beta * v1 + g1, beta * v2 + g2
    return x1 - eta * v1, x2 - eta * v2, v1, v2

d2l.show_trace_2d(f_valley, d2l.train_2d(momentum_2d, valley_grad, eta=0.6,
                                         beta=0.5))
```

两种极限情形说明，动量为什么能同时加快平坦坐标、并稳住陡峭坐标：

* **持续的梯度（平坦谷底）：** 当相继梯度几乎保持不变（$\mathbf{g}_{t-k} \approx \mathbf{g}$）时，速度积累到 $\mathbf{v}_t \approx (1 + \beta + \beta^2 + \cdots)\mathbf{g} = \frac{1}{1-\beta}\mathbf{g}$，从而给出**有效步长**
  $$\eta_\textrm{eff} = \frac{\eta}{1-\beta}.$$
* **交替的梯度（陡壁）：** 当相继梯度符号交替（$\mathbf{g}_{t-k} \approx (-1)^k \mathbf{g}$）时，几何级数（geometric series）求和为 $1 - \beta + \beta^2 - \cdots = \frac{1}{1+\beta}$，有效步长被阻尼到 $\frac{\eta}{1+\beta}$。

:numref:`fig_opt_momentum_gain` 对单位大小的梯度画出了这两种情形。

![速度 $v_t = \beta v_{t-1} + g_t$（蓝色）在 $\beta = 0.5$ 时对单位梯度 $g_t$（灰色条）的响应。左：同号梯度相加，$v_t$ 趋近 $1/(1-\beta) = 2$。右：符号交替的梯度大体相互抵消，$v_t$ 落入振幅为 $1/(1+\beta) = 2/3$ 的振荡。](../img/mdl-opt-momentum-gain.svg)
:label:`fig_opt_momentum_gain`

在 $\eta = 0.6$、$\beta = 0.5$ 时，动量把沿谷底的进展放大到 $\eta_{\text{eff}} = 0.6 / 0.5 = 1.2$，同时把横跨陡壁的振荡阻尼到 $0.6 / 1.5 = 0.4 < 0.5$。因此，曲率 $\lambda$ 的稳定性上限从 $\eta\lambda < 2$ 提高到 $\eta\lambda < 2(1 + \beta)$（习题 :exref:`ex_momentum-stability`）。

### $\beta$ 的时间尺度与小批量噪声（The Timescale of $\beta$ and Minibatch Noise）
:label:`subsec_momentum-timescale`

因为权 $1, \beta, \beta^2, \ldots$ 之和为 $1/(1-\beta)$，速度的有效记忆窗口（memory window）是 $\tau = 1/(1-\beta)$ 步，半衰期（half-life）是 $\log(1/2)/\log\beta$ 步：

```{.python .input #momentum-effective-sample-weight}
%%tab pytorch, jax
print('beta   window   half-life   weight inside the window')
for beta in [0.5, 0.9, 0.99]:
    window = 1 / (1 - beta)
    half_life = np.log(0.5) / np.log(beta)
    inside = 1 - beta ** window
    print(f'{beta:4}   {window:6.0f}   {half_life:9.1f}   {inside:24.2f}')
```

把 $\beta$ 从 $0.9$ 提高到 $0.99$，记忆视野（memory horizon）和有效步长 $\eta_{\text{eff}} = \eta/(1-\beta)$ 都会扩大十倍（从 $10$ 步到 $100$ 步）。

在随机梯度（stochastic gradient）$\mathbf{g}_t = \nabla f(\mathbf{x}_t) + \boldsymbol{\xi}_t$ 之下，对 $1/(1-\beta)$ 步取平均，会不会缩小 :numref:`sec_sgd` 里的平稳（stationary）噪声球（noise ball）？不会。每一次噪声扰动（perturbation）$\boldsymbol{\xi}_t$ 都以权 $1$ 进入 $\mathbf{v}_t$，并在随后的步骤里按 $\beta^k$ 衰减，贡献的累积位移是 $\eta(1 + \beta + \beta^2 + \cdots)\boldsymbol{\xi}_t = \eta_{\text{eff}}\boldsymbol{\xi}_t$。因此，只要有效步长相同，都是 $\eta_{\text{eff}} = \eta/(1-\beta)$，带动量与不带动量的随机梯度下降（stochastic gradient descent, SGD）会落入方差（variance）几乎相同的平稳噪声球（习题 :exref:`ex_momentum-momentum-under-minibatch-noise`）。所以，在噪声受限（noise-limited）的运行里提高 $\beta$ 时，应把 $\eta$ 按与 $1 - \beta$ 成正比来缩小，使 $\eta_{\text{eff}}$ 保持不变。

## 加速与临界阻尼（Acceleration and Critical Damping）
:label:`subsec_momentum_acceleration`

在特征值（eigenvalue）满足 $\lambda_{\min} \le \cdots \le \lambda_{\max}$、条件数为 $\kappa = \lambda_{\max}/\lambda_{\min}$ 的二次函数上，$(\eta, \beta)$ 怎样选才最优？:citet:`Polyak.1964` 证明，取

$$
\eta^\star = \frac{4}{\left(\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}\right)^2},
\qquad
\beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^{2}
$$
:eqlabel:`eq_momentum-optimal`

可以达到最坏情况下的逐步收缩因子（contraction factor）

$$\rho^\star = \sqrt{\beta^\star} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}},$$

把达到相对精度（relative accuracy）$\epsilon$ 所需的步数，从 $\frac{\kappa}{2}\log(1/\epsilon)$ 降到 $\frac{\sqrt{\kappa}}{2}\log(1/\epsilon)$（:numref:`subsec_mdl-momentum-acceleration`）。

要看出收缩因子为什么等于 $\sqrt{\beta^\star}$，把 $\eta v_t = x_t - x_{t+1}$ 代入沿曲率为 $\lambda$ 的特征向量（eigenvector）所做的一维速度更新，得到二阶线性递推（linear recurrence）

$$x_{t+1} = (1 + \beta - \eta\lambda)\, x_t - \beta\, x_{t-1},$$
:eqlabel:`eq_momentum-recurrence`

其特征多项式（characteristic polynomial）为 $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$。由韦达公式（Vieta's formulas），两根之积为 $z_1 z_2 = \beta$。只要判别式（discriminant）$\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta$ 非正（对一切 $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$ 都是如此），两根就是一对共轭复数（complex conjugate），模（modulus）同为 $|z_1| = |z_2| = \sqrt{\beta}$，与曲率 $\lambda$ 无关（:numref:`fig_opt_critical_damping`）。

![重球动量沿曲率 $\lambda$ 的逐步收缩因子随 $\beta$ 的变化。收敛（convergence）在临界阻尼阈值 $\beta_\textrm{c} = (1 - \sqrt{\eta\lambda})^2$ 处最快；低于 $\beta_\textrm{c}$ 时该模态（mode）过阻尼（overdamped），高于 $\beta_\textrm{c}$ 时则以模 $\sqrt{\beta}$ 振荡。](../img/mdl-opt-critical-damping.svg)
:label:`fig_opt_critical_damping`

最优参数 :eqref:`eq_momentum-optimal` 让最平坦与最陡特征值的临界阻尼阈值相等，$(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$，于是两个极端模态都被临界阻尼，同时每一个中间特征值 $\lambda \in [\lambda_{\min}, \lambda_{\max}]$ 都落在欠阻尼（underdamped）的复根区域，以速率 $\sqrt{\beta^\star}$ 收缩。

在我们的山谷（$\kappa = 20$）上，:eqref:`eq_momentum-optimal` 给出 $\eta^\star \approx 0.668, \beta^\star \approx 0.403$，把渐近（asymptotic）收缩因子从 $0.905$ 降到 $\sqrt{\beta^\star} \approx 0.635$，并把达到 $10^{-6}$ 相对误差（relative error）的步数从 $139$ 降到 $40$：

```{.python .input #momentum-acceleration-and-damping-1}
%%tab pytorch, jax
def steps_to(tol, eta, beta, steps=400):
    """Steps after which |x1|, |x2| stay below tol times their start."""
    x1, x2, v1, v2, last = -5.0, -2.0, 0.0, 0.0, 0
    for t in range(1, steps + 1):
        x1, x2, v1, v2 = momentum_2d(x1, x2, v1, v2, valley_grad, eta, beta)
        if abs(x1) > 5 * tol or abs(x2) > 2 * tol:
            last = t
    return last + 1

def contraction(eta, beta):
    return max(abs(np.roots([1, -(1 + beta - eta * lam), beta])).max()
               for lam in (h1, h2))

eta_opt = 4 / (np.sqrt(h2) + np.sqrt(h1)) ** 2
beta_opt = ((np.sqrt(h2 / h1) - 1) / (np.sqrt(h2 / h1) + 1)) ** 2
print('  eta   beta   factor   steps to 1%   steps to 1e-6')
for eta, beta in [(2 / (h1 + h2), 0), (0.6, 0.5), (eta_opt, beta_opt),
                  (0.3, 0.8)]:
    print(f'{eta:5.3f}  {beta:5.3f}  {contraction(eta, beta):7.3f}  '
          f'{steps_to(1e-2, eta, beta):12d}  {steps_to(1e-6, eta, beta):14d}')
```

注意第四行（$\eta = 0.3, \beta = 0.8$）：把 $\beta$ 取得远高于临界阈值 $\beta_{\text{c}}$，两个坐标都会欠阻尼，模为 $\sqrt{0.8} \approx 0.894$，轨迹因而冲过原点，并在周围来回振荡：

```{.python .input #momentum-acceleration-and-damping}
%%tab pytorch, jax
d2l.show_trace_2d(f_valley, d2l.train_2d(momentum_2d, valley_grad, eta=0.3,
                                         beta=0.8))
```

## 数据上的动量（Momentum on Data）

我们的分析预言，在数据上训练时有两种截然不同的机制：

1. **曲率受限机制（curvature-limited regime）（梯度准确、$\kappa$ 大）：** 动量允许更大的有效步长 $\eta_{\text{eff}}$，并把所需迭代次数减少一个很大的因子。
2. **噪声受限机制（小批量很小）：** 平稳噪声下限（noise floor）由 $\eta_{\text{eff}} = \eta/(1-\beta)$ 决定，因此取 $\beta = 0.9$ 会把最优学习率（learning rate）下移一个因子 $1 - \beta = 0.1$，同时收敛得差不多一样快。

我们在 Fashion-MNIST 上检验这两种机制，比较 $\beta = 0$ 与 $\beta = 0.9$ 在下面两处的表现：(1) 全批量 softmax 回归（$b = 60{,}000$，精确梯度；像素（pixel）强度非负，因而病态）；(2) 小批量很小的 `FashionCNN`（:numref:`subsec_fashioncnn`，$b = 32$）。首先，把归一化（normalization）后的 Fashion-MNIST 张量（tensor）预加载到加速器（accelerator）上，放进一个内存中的 `Batches` 加载器：

```{.python .input #momentum-momentum-on-a-network-1}
%%tab pytorch
fashion = d2l.FashionMNIST()
X = fashion.train.data[:, None].to(d2l.try_gpu()) / 255  # NCHW
y = fashion.train.targets.to(d2l.try_gpu())

class Batches:
    """The examples X, y on the GPU, in a new random order on every pass."""
    def __init__(self, X, y, batch_size):
        self.X, self.y, self.batch_size = X, y, batch_size

    def train_dataloader(self):
        order = torch.randperm(len(self.y), device=self.y.device)
        return ((self.X[i], self.y[i])
                for i in order.view(-1, self.batch_size))
```

```{.python .input #momentum-momentum-on-a-network-1}
%%tab jax
fashion = d2l.FashionMNIST()
X = jnp.asarray(fashion.train[0][..., None], jnp.float32) / 255  # NHWC
y = jnp.asarray(fashion.train[1], jnp.int32)

class Batches:
    """The examples X, y on the device, in a new random order on every pass."""
    def __init__(self, X, y, batch_size):
        self.X, self.y, self.batch_size = X, y, batch_size
        self.key = d2l.get_key()  # Advanced on every pass

    def train_dataloader(self):
        self.key, key = jax.random.split(self.key)
        order = jax.random.permutation(key, len(self.y))
        return ((self.X[i], self.y[i])
                for i in order.reshape(-1, self.batch_size))
```

接下来定义零初始化的线性 `softmax_regression` 模型（model），以及按动量系数来构造随机梯度下降的 `make_sgd(beta)`：

```{.python .input #momentum-momentum-on-data-1}
%%tab pytorch
def softmax_regression():
    """A linear layer from the pixels to the logits, starting at zero."""
    net = nn.Sequential(nn.Flatten(), nn.Linear(28 * 28, 10))
    nn.init.zeros_(net[1].weight)
    nn.init.zeros_(net[1].bias)
    return net

make_sgd = lambda beta: lambda model, lr: torch.optim.SGD(
    model.parameters(), lr, momentum=beta)
new_seed = lambda: random.getrandbits(31)
```

```{.python .input #momentum-momentum-on-data-1}
%%tab jax
def softmax_regression(rngs):
    """A linear layer from the pixels to the logits, starting at zero."""
    return nnx.Sequential(lambda X: X.reshape(len(X), -1),
                          nnx.Linear(28 * 28, 10, rngs=rngs,
                                     kernel_init=nnx.initializers.zeros))

make_sgd = lambda beta: lambda lr: optax.sgd(lr, momentum=beta)
new_seed = d2l.get_seed
```

现在对两个模型在 $\beta \in \{0.0, 0.9\}$ 上，用 `d2l.lr_sweep` 扫描 `grids`，记录每种配置的最佳学习率、到达目标损失（loss）的步数，以及最终损失：

```{.python .input #momentum-momentum-on-a-network-2}
%%tab pytorch, jax
# Model, batch size, steps, target loss
setups = {'softmax regression': (softmax_regression, 60000, 1000, 0.5),
          'FashionCNN': (d2l.FashionCNN, 32, 3000, 0.3)}
grids = {('softmax regression', 0.0): [0.0625, 0.125, 0.25, 0.5, 1],
         ('softmax regression', 0.9): [0.1, 0.2, 0.4, 0.8],
         ('FashionCNN', 0.0): [0.05, 0.1, 0.2, 0.4],
         ('FashionCNN', 0.9): [0.005, 0.01, 0.02, 0.04]}
best = {}
for (name, beta), lrs in grids.items():
    make_model, b, num_steps, target = setups[name]
    curves, _ = d2l.lr_sweep(make_model, make_sgd(beta), Batches(X, y, b),
                             lrs, new_seed(), num_steps, verbose=False)
    best[name, beta] = min(lrs, key=lambda lr: d2l.final_loss(curves[lr]))
    c = curves[best[name, beta]]
    print(f'{name:<18}  beta={beta}  best lr {best[name, beta]:<5g}  steps to '
          f'{target}: {d2l.steps_to_reach(c, target)}  final loss '
          f'{d2l.final_loss(c):.3f}')
```

两个预言在数量上都成立：

* 在全批量 **softmax 回归**上，加入动量 $\beta = 0.9$ 把最优学习率从 $\eta = 0.125$ 提高到 $\eta = 0.4$（$\eta_{\text{eff}} = 4.0$，有效步长增大到 $32\times$），把到达损失 $0.5$ 所需的步数削减超过 $6\times$（$625 \to 100$ 步），并把最终损失从 $0.472$ 降到 $0.365$。
* 在小批量的 **`FashionCNN`**（$b = 32$）上，运行是噪声受限的：最优学习率从 $\beta = 0$ 时的 $\eta \approx 0.1$–$0.2$ 降到 $\beta = 0.9$ 时的 $\eta \approx 0.02$–$0.04$（因子为 $5$–$10$，使有效步长 $\eta_{\text{eff}}$ 与它在 $\beta = 0$ 时的取值落在二倍网格的相邻一格之内），两种配置都到达损失 $0.3$，最终损失为 $0.26$–$0.30$，处在 :numref:`sec_test_models` 单次随机种子（seed）波动的范围之内。

## Nesterov 动量（Nesterov Momentum）

在那次欠阻尼运行（$\eta = 0.3, \beta = 0.8$）里，重球动量冲过了最小值，因为它在当前位置 $\mathbf{x}_t$ 计算梯度，而不是在速度即将把它带去的那个点上计算。:citet:`Nesterov.1983` 提出在**前瞻点** $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ 处计算梯度（:numref:`fig_opt_nesterov_lookahead`）：

$$
\begin{aligned}
\mathbf{v}_t &= \beta\, \mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta \beta\, \mathbf{v}_{t-1}), \\
\mathbf{x}_{t+1} &= \mathbf{x}_t - \eta\, \mathbf{v}_t.
\end{aligned}
$$
:eqlabel:`eq_nesterov`

![从同一迭代点、同一速度出发，重球动量与 Nesterov 动量各走一步。重球动量在 $\mathbf{x}_t$ 处计算梯度，因而冲过最小值；Nesterov 动量在前瞻点 $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ 处计算梯度，立刻施加一个拉回来的修正。](../img/mdl-opt-nesterov-lookahead.svg)
:label:`fig_opt_nesterov_lookahead`

在前瞻点计算梯度，引入了前瞻阻尼（anticipatory damping），抑制陡方向上的振荡。理论保证也比重球动量更广。取常数 $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$，Nesterov 动量在每一个光滑（smooth）、强凸（strongly convex）的函数上都达到 $\sqrt{\kappa}$ 速率，而不只是在二次函数上。取递增调度（schedule）$\beta_t = (t-1)/(t+2)$，它在一般的光滑凸目标上达到最优的 $O(1/t^2)$ 收敛速率 :cite:`Nesterov.2018`（:numref:`subsec_mdl-momentum-acceleration`）。这里我们使用常数 $\beta$：

```{.python .input #momentum-nesterov-momentum-1}
%%tab pytorch, jax
def nesterov_2d(x1, x2, v1, v2, f_grad, eta, beta):
    g1, g2 = f_grad(x1 - eta * beta * v1,  # Gradient at the look-ahead
                    x2 - eta * beta * v2)  # point, not at (x1, x2)
    v1, v2 = beta * v1 + g1, beta * v2 + g2
    return x1 - eta * v1, x2 - eta * v2, v1, v2

d2l.show_trace_2d(f_valley, d2l.train_2d(nesterov_2d, valley_grad, eta=0.3,
                                         beta=0.8))
```

实践中，$\beta = 0.9$ 对大多数架构（architecture）都是稳妥的默认值，学习率则按有效步长 $\eta_{\text{eff}} = \eta/(1-\beta)$ 来调。不过动量对所有坐标仍然只用同一个标量（scalar）步长。当各层（layer）的梯度尺度相差几个数量级时，例如在 Transformer 里，就需要逐坐标的自适应缩放（per-coordinate adaptive scaling）（:numref:`sec_adam`）。

## 小结

重球动量沿着指数衰减的速度 $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t$ 更新参数，记忆视野为 $1/(1-\beta)$：持续的梯度方向被放大到有效步长 $\eta_{\text{eff}} = \eta/(1-\beta)$，符号交替的方向被阻尼到 $\eta/(1+\beta)$，稳定性上限则提高到 $\eta\lambda < 2(1+\beta)$。在条件数为 $\kappa$ 的二次碗上，于 $(\eta^\star, \beta^\star)$ 对极端特征值做临界阻尼，把迭代复杂度（iteration complexity）从 $O(\kappa)$ 降到 $O(\sqrt{\kappa})$。Nesterov 动量在前瞻点 $\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$ 处计算梯度，以前瞻阻尼抑制欠阻尼振铃（ringing），并把加速推广到一般的光滑凸函数。在小批量噪声下，只要有效步长都取 $\eta_{\text{eff}} = \eta/(1-\beta)$，动量就保持同一个平稳噪声球，因此在曲率受限机制里大幅加快，而在噪声受限机制里则要求 $\eta \propto 1 - \beta$。

## 练习

1. [code] **动量与学习率网格。** 在 `f_valley` 上，对 $\beta \in \{0, 0.25, 0.5, 0.8\}$ 与 $\eta \in \{0.1, 0.3, 0.6, 1.0\}$ 运行 `momentum_2d`，最多 $1{,}000$ 步。用表格列出到达 $\|\mathbf{x}_t\| \le 10^{-3}$ 所需的步数（或发散），并把每个 $\eta$ 上的经验最优，与 $\beta^\star$ :eqref:`eq_momentum-optimal` 以及 $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$ 相比较。
   :exlabel:`ex_momentum-momentum-learning-rate-together`

1. **速度的噪声信号比。** 设 $\mathbf{g}_t = \mathbf{g} + \boldsymbol{\xi}_t$，其中噪声独立同分布（independent and identically distributed, i.i.d.）、均值为零，每个坐标的方差为 $\sigma^2$。证明 :eqref:`eq_momentum` 中的 $\mathbf{v}_t$ 具有平稳均值 $\mathbf{g}/(1-\beta)$ 与平稳方差 $\sigma^2/(1-\beta^2)$，从而把速度的噪声信号比（noise-to-signal ratio）缩小为原来的 $\sqrt{(1-\beta)/(1+\beta)}$。
   :exlabel:`ex_momentum-velocity-noise`

1. **Nesterov 动量的等价形式与稳定性。**
    1. 用归纳法（induction）证明：库中的形式（library form）$\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{y}_t)$、$\mathbf{y}_{t+1} = \mathbf{y}_t - \eta(\nabla f(\mathbf{y}_t) + \beta\mathbf{v}_t)$ 产生的速度与 :eqref:`eq_nesterov` 完全相同，其中 $\mathbf{y}_t = \mathbf{x}_t - \eta\beta\mathbf{v}_{t-1}$。
       :exlabel:`ex_momentum-two-forms-nesterov-momentum`
    1. 由 :eqref:`eq_momentum-recurrence` 证明：当 $0 \le \beta < 1$ 时，$z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$ 的两个根都严格落在单位圆（unit circle）之内，当且仅当 $0 < \eta\lambda < 2(1+\beta)$。
       :exlabel:`ex_momentum-stability`

1. **指数平均形式的动量。** 把 :eqref:`eq_momentum` 与 Adam（:numref:`sec_adam`）所用的归一化指数移动平均（exponential moving average, EMA）形式 $\mathbf{m}_t = \beta\mathbf{m}_{t-1} + (1-\beta)\mathbf{g}_t$、$\mathbf{x}_{t+1} = \mathbf{x}_t - \alpha\mathbf{m}_t$ 作比较。证明 $\mathbf{m}_t = (1-\beta)\mathbf{v}_t$，因此当 $\alpha = \eta/(1-\beta) = \eta_{\text{eff}}$ 时，两条轨迹重合。
   :exlabel:`ex_momentum-averaged-form`

1. [code] **不同批量大小下，小批量噪声中的动量。** ●
    1. 在 $f(x) = \frac{\lambda}{2}x^2$ 上，噪声梯度为 $g_t = \lambda x_t + \xi_t$。对 $\alpha\lambda \in \{0.05, 0.2\}$，比较普通随机梯度下降在步长 $\alpha$ 下的平稳迭代点方差，与动量（$\beta = 0.9$）在 $\eta = (1-\beta)\alpha$ 下的平稳迭代点方差。
    1. 以匹配的有效步长 $\eta/(1-\beta) = 0.2$，在批量大小 $b \in \{32, 500, 6000\}$、$\beta \in \{0, 0.9\}$ 下把 `d2l.FashionCNN` 训练 $1{,}000$ 步；再在 $b = 6000$ 上扫描 $\eta$，验证一旦批量大小大到进入曲率受限机制，动量就会加快训练。
   :exlabel:`ex_momentum-momentum-under-minibatch-noise`

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1070)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1071)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9.4]{.kicker}

动量与 Nesterov 加速梯度<br>**速度递推 · 有效步长 · 记忆时间尺度 · 临界阻尼与 √κ 加速 · Nesterov 前瞻**
:::
:::

::: {.slide title="为什么无记忆的梯度下降在山谷里步履维艰（Why Memoryless Gradient Descent Struggles on Valleys）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **无记忆的 $O(\kappa)$ 瓶颈：** 在 $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$（$\kappa = 20$）上，普通梯度下降到达 $1\%$ 误差要 $47$ 步（到达 $10^{-6}$ 要 $139$ 步），因为它忽略了梯度在时间上是否对齐：
  - **沿平坦谷底（$x_1$）：** 梯度**持续指向同一方向**。
  - **横跨陡壁（$x_2$）：** 梯度**每一步都符号交替**。
- **Polyak 的重球想法（1964）：** 累积一份指数衰减的速度和，让谷底的梯度相互加强，陡壁上的振荡相互抵消。
:::

::: {.col .fig .big}
@fig:ch09-opt-mom-persistent-vs-alt
:::
:::
:::

::: {.slide title="重球动量：速度递推（Heavy-Ball Momentum: The Velocity Recursion）"}
[更新方程]{.kicker}

::: {.cols .vc}
::: {.col}
- **速度更新（$\beta \in [0, 1)$，$\mathbf{v}_0 = \mathbf{0}$）：**
  $$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \mathbf{g}_t, \qquad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\mathbf{v}_t$$
- **展开后的几何历史：**
  $$\mathbf{v}_t = \sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$$
- **物理类比：** 一颗重球沿着 $f(\mathbf{x})$ 滚下，惯性为 $\beta$，黏性摩擦为 $1 - \beta$，记忆窗口为 $\tau = \frac{1}{1-\beta}$。
:::

::: {.col .fig}
@fig:ch09-opt-mom-velocity-unroll
:::
:::
:::

::: {.slide title="动量稳住发散的学习率（η = 0.6）（Momentum Stabilizes a Divergent Learning Rate (η = 0.6)）"}
[山谷轨迹]{.kicker}

::: {.cols .vc}
::: {.col}
- 当 $\eta = 0.6 > 2/\lambda_2 = 0.5$ 时，普通梯度下降在陡壁上剧烈发散，因为 $x_2$ 每一步都乘以 $1 - 4(0.6) = -1.4$（$1.4^{20} \approx 837$）。
- 在*完全相同*的 $\eta = 0.6$ 上加入 **$\beta = 0.5$** 的重球动量，会阻尼横向的壁面振荡，并在 **$20$ 步**内把两个坐标都带到离原点 $1\%$ 以内。
- **表面上的悖论：** 把过去的梯度加起来，会加长沿谷底的总步长——它怎样*同时*稳住陡壁？

@!momentum-the-momentum-method-1[out=1]
:::

::: {.col .fig}
@!momentum-the-momentum-method-1[out=2]
:::
:::
:::

::: {.slide title="持续放大与交替抵消（Persistent Amplification vs. Alternating Cancellation）"}
[有效步长]{.kicker}

::: {.cols .vc}
::: {.col}
- **持续的谷底模态（$\mathbf{g}_{t-k} \approx \mathbf{g}$）：** 几何和 $\sum_{k \ge 0}\beta^k = \frac{1}{1-\beta}$ 给出有效步长 **$\eta_{\text{eff}} = \frac{\eta}{1-\beta}$**（$\eta=0.6, \beta=0.5$ 时为 $1.2$）。
- **交替的壁面模态（$\mathbf{g}_{t-k} \approx (-1)^k\mathbf{g}$）：** 交错和 $\sum_{k \ge 0}(-\beta)^k = \frac{1}{1+\beta}$ 把步长阻尼到 **$\eta_{\text{alt}} = \frac{\eta}{1+\beta}$**（$0.4 < 0.5$，稳定）。
- **放宽后的稳定性上限：** $\eta\lambda_{\max} < 2(1+\beta)$，使谷底步长可以达到普通梯度下降的 $\frac{1+\beta}{1-\beta}$ 倍。
:::

::: {.col .fig .big}
@fig:ch09-opt-mom-dual-filter
:::
:::
:::

::: {.slide title="动量如何抬高稳定性上限（How Momentum Expands the Stability Ceiling）"}
[稳定性与最大加速比]{.kicker}

因为符号翻转的模态 $x_t \propto (-1)^t$ 感受到的是阻尼后的步长 $\frac{\eta}{1+\beta}$，稳定性阈值 $\frac{\eta}{1+\beta}\lambda < 2$ 提高了一个 $1 + \beta$ 的因子：

| 优化器（optimizer） | 符号翻转的步长 | 曲率 $\lambda$ 的稳定性上限 | 山谷上的上限（$\lambda_{\max} = 4$） | 谷底的最大稳定步长 $\eta_{\text{eff}}$ |
| :--- | :---: | :---: | :---: | :---: |
| **普通梯度下降（$\beta = 0$）** | $\eta$ | $\eta\lambda < 2$ | $\eta < 0.50$ | $0.50$ |
| **重球动量（$\beta$）** | $\frac{\eta}{1 + \beta}$ | **$\eta\lambda < 2(1 + \beta)$** | $\eta < 0.75$（$\beta = 0.5$ 时） | **$\frac{2(1+\beta)}{(1-\beta)\lambda_{\max}} = 1.50$**（$\beta = 0.5$ 时） |

- 在 $\beta = 0.5$ 时，动量沿谷底所能取的有效步长，最大可以达到普通梯度下降最大稳定步长的 $\frac{1+\beta}{1-\beta} = 3\times$。
:::

::: {.slide title="β 的记忆时间尺度与半衰期（The Memory Timescale and Half-Life of β）"}
[指数视野]{.kicker}

::: {.cols .vc}
::: {.col}
- 因为几何权 $1, \beta, \beta^2, \ldots$ 之和为 $\frac{1}{1-\beta}$，速度所覆盖的特征**记忆窗口**是：
  $$\tau = \frac{1}{1 - \beta} \text{ steps}$$
- **半衰期：** 一份梯度的权 $\beta^k$ 经过 $k_{1/2} = \frac{\ln 0.5}{\ln\beta} \approx 0.693\,\tau$ 步后降到 $0.5$，而且前 $\tau$ 步始终捕获 $1 - \beta^{1/(1-\beta)} \approx 1 - e^{-1} \approx 63\text{--}75\%$ 的总权。
- 把 $\beta$ 从 $0.9 \to 0.99$，会把 $\tau$ 和 $\eta_{\text{eff}}$ **都扩大十倍**（$10 \to 100$ 步）。
:::

::: {.col .fig}
@!momentum-effective-sample-weight
:::
:::
:::

::: {.slide title="小批量噪声下的动量：同样的噪声下限（Momentum Under Minibatch Noise: Same Noise Floor）"}
[与随机噪声的相互作用]{.kicker}

::: {.cols .vc}
::: {.col}
- **单次噪声冲击 $\boldsymbol{\xi}_t$ 的积分冲量：** 它以权 $\beta^k$ 留在 $\mathbf{v}_{t+k}$ 里，贡献的总累积位移为：
  $$-\eta\,(1 + \beta + \beta^2 + \cdots)\,\boldsymbol{\xi}_t = -\frac{\eta}{1 - \beta}\,\boldsymbol{\xi}_t = -\eta_{\text{eff}}\,\boldsymbol{\xi}_t$$
- **有效步长匹配时，噪声球不会凭空缩小：** 动量把每一次噪声冲击摊到 $\tau = \frac{1}{1-\beta}$ 步上，落入与步长取 $\eta_{\text{eff}}$ 的普通随机梯度下降相同的平稳方差。
- **调节规则：** 在噪声受限的运行里启用 $\beta = 0.9$ 时，把 $\eta$ 按 $1 - \beta = 0.1$ 缩小。
:::

::: {.col .fig}
@fig:ch09-opt-mom-noise-impulse
:::
:::
:::

::: {.slide title="最优的二次加速：从 O(κ) 到 O(√κ)（Optimal Quadratic Acceleration: From O(κ) to O(√κ)）"}
[Polyak 的加速律]{.kicker}

::: {.cols .vc}
::: {.col}
- **Polyak 的最优调节（1964）：**
  $$\eta^\star = \frac{4}{\left(\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}\right)^2}, \qquad \beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^2$$
- **从 $O(\kappa)$ 步到 $O(\sqrt{\kappa})$ 步：** 收缩因子从 $\frac{\kappa-1}{\kappa+1} \approx 1 - \frac{2}{\kappa}$（普通梯度下降）改善到 **$\sqrt{\beta^\star} = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1} \approx 1 - \frac{2}{\sqrt{\kappa}}$**（$\kappa = 1{,}400$ 时步数少 $37\times$）。
- **为什么是 $\sqrt{\beta}$？** 当 $\beta \ge \beta_{\text{c}}(\lambda) = (1-\sqrt{\eta\lambda})^2$ 时，特征根 $z_1, z_2$ 是共轭复数，且 $z_1 z_2 = \beta \implies |z| = \sqrt{\beta}$。
:::

::: {.col .fig}
@fig:ch09-opt-mom-sqrt-kappa
:::
:::
:::

::: {.slide title="二阶递推与 √β 复根律（Second-Order Recurrence and the √β Complex-Root Law）"}
[为什么收缩因子等于 √β]{.kicker}

为什么*所有*中间特征模态都以与曲率 $\lambda$ 无关的同一速率 $\sqrt{\beta^\star}$ 收缩？

- 沿曲率为 $\lambda$ 的特征向量（$g_t = \lambda x_t$），把 $\eta v_{t-1} = x_{t-1} - x_t$ 代入 $x_{t+1} = x_t - \eta(\beta v_{t-1} + \lambda x_t)$，得到二阶线性递推：
  $$x_{t+1} - (1 + \beta - \eta\lambda)\,x_t + \beta\,x_{t-1} = 0$$
- **特征多项式：** 试探 $x_t = z^t$，得到 $z^2 - (1 + \beta - \eta\lambda)z + \beta = 0$，两根满足韦达的乘积公式 **$z_1 z_2 = \beta$**。
- **共轭复数区域：** 只要判别式 $\Delta = (1 + \beta - \eta\lambda)^2 - 4\beta \le 0$（对一切 $\beta \ge \beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2$ 成立），根 $z_1, z_2 = z_1^*$ 就是模相同的共轭复数：
  $$|z_1| = |z_2| = \sqrt{z_1 z_2} = \sqrt{\beta}$$
:::

::: {.slide title="过阻尼、临界阻尼与欠阻尼模态（Overdamped, Critically Damped, and Underdamped Modes）"}
[临界阻尼的几何]{.kicker}

::: {.cols .vc}
::: {.col}
- **曲率为 $\lambda$ 的模态有三种阻尼机制：**
  - **过阻尼（$\beta < \beta_{\text{c}}$）：** 两个不同的实根；较大的那个根缓慢爬向零，并不振荡。
  - **临界阻尼（$\beta = \beta_{\text{c}} = (1 - \sqrt{\eta\lambda})^2$）：** 两根在 $z_1 = z_2 = \sqrt{\beta_{\text{c}}}$ 处相遇，给出该模态尽可能快的收缩。
  - **欠阻尼（$\beta > \beta_{\text{c}}$）：** 复根一边振荡，一边以包络速率 $\sqrt{\beta}$ 衰减。
- **Polyak 的最优调节 $(\eta^\star, \beta^\star)$** 让 $\lambda_{\min}$ 与 $\lambda_{\max}$ 的临界阈值相等：$(1 - \sqrt{\eta^\star\lambda_{\min}})^2 = (\sqrt{\eta^\star\lambda_{\max}} - 1)^2 = \beta^\star$。
:::

::: {.col .fig}
![](../img/mdl-opt-critical-damping.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="κ = 20 的山谷上的定量检验（Quantitative Verification on the κ = 20 Valley）"}
[40 步对 139 步]{.kicker}

::: {.cols .vc}
::: {.col}
- 在我们的山谷上（$\lambda_1 = 0.2, \lambda_2 = 4.0, \kappa = 20$）：
  - 最优调节给出 $\eta^\star \approx 0.668$ 与 $\beta^\star \approx 0.403$。
  - 逐步收缩因子从 $0.905$（普通梯度下降）降到 $\sqrt{\beta^\star} \approx 0.635$。
  - 到达 $10^{-6}$ 相对误差的步数 **下降 $3.5\times$**，从 **$139$ 步降到 $40$ 步**。
:::

::: {.col .fig}
@!momentum-acceleration-and-damping-1
:::
:::
:::

::: {.slide title="β 超过临界阻尼时的欠阻尼振铃（Underdamped Ringing When β Exceeds Critical Damping）"}
[过冲的风险]{.kicker}

::: {.cols .vc}
::: {.col}
- 若在 $\eta = 0.3$ 时取 $\beta = 0.8$——远高于两个坐标的临界阻尼阈值（$\beta_{\text{c}}(\lambda_1) = 0.57, \beta_{\text{c}}(\lambda_2) = 0.01$）——会发生什么？
- 两个坐标都深处于欠阻尼的复根区域，模为 $\sqrt{0.8} \approx 0.894$（只比普通梯度下降的 $0.905$ 略快一点）。
- 因为速度记得 $\tau = \frac{1}{1-0.8} = 5$ 步的下坡推动，迭代点冲过原点，并沿两条轴来回振荡。
:::

::: {.col .fig}
@!momentum-acceleration-and-damping
:::
:::
:::

::: {.slide title="真实数据上的两种机制：曲率与噪声（Two Regimes on Real Data: Curvature vs. Noise）"}
[Fashion-MNIST 上的实证检验]{.kicker}

::: {.cols .vc}
::: {.col}
我们的理论预言，在 Fashion-MNIST 上比较 $\beta = 0$ 与 $\beta = 0.9$，会有两种对照鲜明的结果：

- **1. 曲率受限（全批量 softmax 回归，$b = 60{,}000$）：** 精确梯度，像素协方差（covariance）病态。加入 $\beta = 0.9$ 把最优有效步长提高 $32\times$（$\eta_{\text{eff}}: 0.125 \to 4.0$），并把到达损失 $0.5$ 的步数削减 **$6.25\times$**（$625 \to 100$ 步）。
- **2. 噪声受限（`FashionCNN`，小批量 $b = 32$）：** 最优 $\eta$ 下降 $\sim 10\times$（$0.2 \to 0.02$），以保持 $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$，步数与损失都相近。
:::

::: {.col .fig}
@!momentum-momentum-on-a-network-2
:::
:::
:::

::: {.slide title="Nesterov 加速梯度：前瞻修正（Nesterov Accelerated Gradient: Look-Ahead Correction）"}
[前瞻阻尼]{.kicker}

::: {.cols .vc}
::: {.col}
- 欠阻尼的重球动量为什么会冲过最小值？因为它在当前位置计算 $\nabla f(\mathbf{x}_t)$，而不是在动量步 $-\eta\beta\mathbf{v}_{t-1}$ 即将把它带去的地方计算。
- **Nesterov 动量（1983）** 在**前瞻点** $\tilde{\mathbf{x}}_t = \mathbf{x}_t - \eta\beta\,\mathbf{v}_{t-1}$ 处计算梯度：
  $$\mathbf{v}_t = \beta\,\mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta\beta\,\mathbf{v}_{t-1})$$
- 在前瞻点评估曲率，会在过冲发生*之前*刹住速度；再配合调度 $\beta_t = (t-1)/(t+2)$，便在一般的光滑凸函数上达到最优的 $O(1/t^2)$ 速率。
:::

::: {.col .fig}
![](../img/mdl-opt-nesterov-lookahead.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Nesterov 前瞻抑制欠阻尼振铃（Nesterov Look-Ahead Suppresses Underdamped Ringing）"}
[重球动量与 Nesterov 动量]{.kicker}

::: {.cols .vc}
::: {.col}
- 在山谷上，用完全相同的欠阻尼超参数（hyperparameter）（$\eta = 0.3, \beta = 0.8$）运行 Nesterov 动量，立刻看得出前瞻阻尼：
  - 沿 $x_2$ 的陡壁振荡在 $20$ 步内衰减到 $|x_2| < 10^{-4}$ 以下（重球动量下为 $-0.25$）。
  - 沿 $x_1$ 的纵向过冲减少了将近一半。
- 实践中，$\beta = 0.9$（重球或 Nesterov 前瞻）是标准默认值，通过 $\eta_{\text{eff}} = \frac{\eta}{1-\beta}$ 来调节。
:::

::: {.col .fig}
@!momentum-nesterov-momentum-1
:::
:::
:::

::: {.slide title="概念检查：有效步长、时间尺度与 √κ（Concept Check: Effective Step, Timescales, and √κ）"}
[检验你的理解]{.kicker}

对下面每一种动量情形，算出定量的答案：

1. **改变 $\beta$ 时怎样调整 $\eta$：** 一次小批量随机梯度下降在 $\eta = 0.02$、$\beta = 0.9$ 时训练得很好。若把动量提高到 $\beta = 0.98$，怎样的学习率 $\eta$ 能保持有效步长 $\eta_{\text{eff}}$ 与平稳噪声球，记忆窗口 $\tau$ 又如何变化？
2. **$\sqrt{\kappa}$ 加速：** 对于条件数 $\kappa = 10{,}000$ 的二次函数，最优动量 $\beta^\star$ 是多少？与最优的普通梯度下降相比，把误差缩小为原来的 $10^{-2}$ 时，所需步数少到原来的几分之一？
3. **批量大小的转变：** 为什么加入 $\beta = 0.9$ 在全批量 softmax 回归（$b = 60{,}000$）上把步数削减了 $6\times$，在 $b = 32$ 的 `FashionCNN` 上却没有？
:::

::: {.slide title="概念检查：有效步长、时间尺度与 √κ（答案）（Concept Check: Effective Step, Timescales, and √κ (answers)）"}
[检验你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. 在 $\beta = 0.9$ 时，$\eta_{\text{eff}} = \frac{0.02}{1 - 0.9} = 0.2$，$\tau = 10$ 步。在 $\beta = 0.98$（$1 - \beta = 0.02$）时，要保持 $\eta_{\text{eff}} = 0.2$，需要 **$\eta = 0.2 \times 0.02 = 0.004$**（小 $5\times$），记忆窗口则 **扩大 $5\times$，从 $10 \to 50$ 步**。
2. 因为 $\sqrt{\kappa} = 100$，**$\beta^\star = (99/101)^2 \approx 0.9608$**，所需步数减少 **$\frac{\kappa}{\sqrt{\kappa}} = \sqrt{\kappa} = 100\times$**（$\approx 230$ 步对 $23{,}000$ 步）。
3. 在 $b = 32$ 时，训练是**噪声受限**的（$b \ll b_{\text{crit}}$），因此 $\eta_{\text{eff}}$ 被噪声球封顶；在全批量（$b = 60{,}000$）时梯度噪声为零，训练是**曲率受限**的，动量那 $32\times$ 更大的 $\eta_{\text{eff}}$ 才能用上。
:::
:::

::: {.slide title="小结：重球动量与 Nesterov 动量（Summary: Heavy-Ball and Nesterov Momentum）"}
[要点]{.kicker}

| 概念 / 规则 | 数学表达式 | 关键性质 | 实用准则 |
| :--- | :--- | :--- | :--- |
| **重球速度** | $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \mathbf{g}_t,\; \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\mathbf{v}_t$ | 展开为 $\sum_{k=0}^{t-1} \beta^k \mathbf{g}_{t-k}$ | 默认 $\beta = 0.9$；每个参数增加 1 份状态（state）缓冲区 |
| **有效步长与窗口** | $\eta_{\text{eff}} = \frac{\eta}{1-\beta},\quad \tau = \frac{1}{1-\beta}$ | 把交替步长阻尼到 $\frac{\eta}{1+\beta}$；上限 $\eta\lambda < 2(1+\beta)$ | 有噪声时改变 $\beta$，按 $\eta \propto (1-\beta)$ 缩放 $\eta$ |
| **临界阻尼与 $\sqrt{\kappa}$** | $\beta_{\text{c}}(\lambda) = (1 - \sqrt{\eta\lambda})^2,\; \rho^\star = \frac{\sqrt{\kappa}-1}{\sqrt{\kappa}+1}$ | $\beta \ge \beta_{\text{c}}$ 时复根的模为 $|z| = \sqrt{\beta}$ | 把曲率受限的步数复杂度从 $O(\kappa)$ 降到 $O(\sqrt{\kappa})$ |
| **Nesterov 前瞻** | $\mathbf{v}_t = \beta\mathbf{v}_{t-1} + \nabla f(\mathbf{x}_t - \eta\beta\mathbf{v}_{t-1})$ | 在预测位置 $\tilde{\mathbf{x}}_t$ 处评估曲率 | 抑制欠阻尼振铃；构成 Muon（§{sec_muon}）的基础 |
:::

