# 用积分采样（Sampling by Integration）
:label:`sec_diffusion-integration`

沿一条高斯路径（Gaussian path）训练的网络，在每一个噪声水平（noise level）$t \in [0, 1]$ 上预测边缘速度（marginal velocity）$\mathbf{u}_t(\mathbf{x})$（等价地，预测得分（score）$\nabla \log p_t(\mathbf{x})$）。为什么把这个确定性的向量场（vector field）从 $\mathbf{x}_1 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 出发、在 $t = 1$ 逆向积分到 $t = 0$，得到的样本服从 $p_0$，而且模式权重（mode weight）恰好是固定噪声水平的 Langevin 链（Langevin chain）没能取到的 $0.5, 0.3, 0.2$？

保证来自概率输运（probability transport）的*连续性方程*（continuity equation）。每一团条件（conditional）高斯云 $p_t(\mathbf{x} \mid \mathbf{x}_0)$ 在其条件速度下满足质量守恒（conservation of mass），对 $p(\mathbf{x}_0)$ 取平均便表明，边缘密度（marginal density）$p_t$ 由后验均值速度（posterior-mean velocity）$\mathbf{u}_t(\mathbf{x})$ 输运。:citet:`song2021score` 经由这条*概率流常微分方程*（probability-flow ODE）表述确定性采样，而 :citet:`ho2020denoising` 则经由一条随机的逆向马尔可夫链（reverse Markov chain）来采样；我们将证明，去噪扩散（DDPM）的每一步祖先步（ancestral step）在一阶上分解为概率流常微分方程的一步 Euler 步（Euler step），再加上当前噪声水平上的一步 Langevin 步。本节推导这两种采样器（sampler），把常微分方程写成与路径无关（path-agnostic）的 $(\bar{\mathbf{x}}, \bar\sigma)$ 坐标，并在三模式混合上把训练好的网络与精确的神谕（oracle）加以比较。

```{.python .input #integration-sampling-by-integration-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #integration-sampling-by-integration-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #integration-sampling-by-integration-2}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

每一节各自作为一本笔记本（notebook）运行，因此下面的单元格从 :numref:`sec_diffusion-gaussian-paths` 重建本节需要的东西：三模式混合，以及它的两条路径，方差保持（variance-preserving, VP）路径和线性路径（linear path）。它还定义混合在任意一点、任意噪声水平上的精确后验均值（posterior mean）$(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$，代码像上一节那样称之为 `oracle`。然后它重新训练两个网络，分别对应本节的两种采样器：线性路径上的速度模型（velocity model）用于这条流（flow），VP 路径上的噪声模型（noise model）用于 DDPM 的链。配方与上一节相同，步数减半，两万步就够了。为说明这一点，单元格打印最后一千步的平均训练损失（training loss），以便与上一节的地板（floor）比较，速度约 $4.9$，噪声约 $0.54$。两次训练加在一起，在一块 GPU 上大约一分钟。

```{.python .input #integration-sampling-by-integration-3}
%%tab pytorch
device = d2l.try_gpu()
mix = d2l.GaussianMixture.three_modes(device)
vp, linear = d2l.GaussianPath.vp(), d2l.GaussianPath.linear()

def oracle(x, alpha, sigma):
    """The exact posterior means (x0_hat, eps_hat) of the mixture at x."""
    x0_hat = mix.posterior_mean(x, alpha, sigma)
    a, s = (torch.as_tensor(v, device=x.device).reshape(-1, 1)
            for v in (alpha, sigma))
    return x0_hat, (x - a * x0_hat) / s

num_steps = 20_000
torch.manual_seed(1)
_, ema_v, losses_v = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), d2l.regression_loss(linear, 'velocity'),
    lambda: mix.sample(512), num_steps, cosine=True, ema_half_life=700)
torch.manual_seed(2)
_, ema_eps, losses_eps = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), d2l.regression_loss(vp, 'eps'),
    lambda: mix.sample(512), num_steps, cosine=True, ema_half_life=700)
print(f'loss over the last 1,000 steps: velocity '
      f'{losses_v[-1000:].mean().item():.3f}, '
      f'noise {losses_eps[-1000:].mean().item():.3f}')
```

```{.python .input #integration-sampling-by-integration-3}
%%tab jax
key = jax.random.key(0)
mix = d2l.GaussianMixture.three_modes()
vp, linear = d2l.GaussianPath.vp(), d2l.GaussianPath.linear()

def oracle(x, alpha, sigma):
    """The exact posterior means (x0_hat, eps_hat) of the mixture at x."""
    x0_hat = mix.posterior_mean(x, alpha, sigma)
    a, s = (jnp.reshape(jnp.asarray(v), (-1, 1)) for v in (alpha, sigma))
    return x0_hat, (x - a * x0_hat) / s

num_steps = 20_000
_, ema_v, losses_v = d2l.train_regression(
    d2l.TimeMLP(256, 3, rngs=nnx.Rngs(1)),
    d2l.regression_loss(linear, 'velocity'), lambda k: mix.sample(k, 512),
    num_steps, jax.random.key(1), cosine=True, ema_half_life=700)
_, ema_eps, losses_eps = d2l.train_regression(
    d2l.TimeMLP(256, 3, rngs=nnx.Rngs(2)), d2l.regression_loss(vp, 'eps'),
    lambda k: mix.sample(k, 512), num_steps, jax.random.key(2), cosine=True,
    ema_half_life=700)
print(f'loss over the last 1,000 steps: velocity '
      f'{float(losses_v[-1000:].mean()):.3f}, '
      f'noise {float(losses_eps[-1000:].mean()):.3f}')
```

两项损失都落在各自的地板上：两个网络从回归（regression）里都没剩下多少可学的。它们在真正要紧的地方、也就是样本上，离神谕有多近，是本节最后一部分的主题。

## 概率质量的输运（Transport of Probability Mass）

先看速度场（velocity field）对密度做什么。取一团按 $p_t$ 分布的点，让每一点在短时间内以它所在位置的速度 $\mathbf{u}_t(\mathbf{x})$ 移动。没有点被创造或消灭，因此 $\mathbf{x}$ 处的密度只能因流入的质量减去流出的质量而改变。单位时间穿过一小扇窗口的质量是密度乘速度，$p_t \mathbf{u}_t$。这股流净流出 $\mathbf{x}$ 周围小盒子、且按单位体积计的量，是它的散度（divergence）$\nabla \cdot (p_t \mathbf{u}_t) = \sum_i \partial (p_t u_{t,i}) / \partial x_i$，那里的密度正好以这个速率下降。这就是流体力学（fluid mechanics）里的*连续性方程*：

$$
\frac{\partial p_t(\mathbf{x})}{\partial t} = -\nabla \cdot \big(p_t(\mathbf{x})\, \mathbf{u}_t(\mathbf{x})\big).
$$

当一个密度和一个场满足它时，跟随这个场的点在每一时刻都保持路径上的密度，正向或逆向皆然。:numref:`sec_diffusion-gaussian-paths` 的边缘速度与 $p_t$ 一起满足它吗？

先取一个干净点（clean point）$\mathbf{x}_0$。它的带噪版本构成高斯云（Gaussian cloud）$\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$，云中每一点以条件速度 $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$ 移动，其中 $\boldsymbol\epsilon = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$ 是把它放到 $\mathbf{x}$ 的噪声。把这个场记作 $\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)$，它正确地移动这一团云：保持噪声 $\boldsymbol\epsilon$ 不变的点在每一时刻都位于 $\alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$，正是从云中的一次抽取，因此云和它的场满足连续性方程。边缘密度 $p_t$ 是这些云对数据的平均，而方程对密度是线性的，所以把各云的方程平均起来，就得到 $p_t$ 的方程，右边是平均后的质量流。由 Bayes 法则（Bayes' rule），$p(\mathbf{x}_0)\, p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})\, p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$，因此这股流是

$$
\begin{aligned}
\mathbb{E}_{\mathbf{x}_0}\big[p_t(\mathbf{x} \mid \mathbf{x}_0)\, \mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)\big]
&= p_t(\mathbf{x})\, \mathbb{E}\big[\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon \,\big|\, \mathbf{x}_t = \mathbf{x}\big] \\
&= p_t(\mathbf{x})\, \mathbf{u}_t(\mathbf{x}).
\end{aligned}
$$

中间的后验平均正是边缘速度的定义方式。于是所有云合在一起穿过 $\mathbf{x}$ 的质量，就是那里的密度乘边缘速度，$p_t$ 与 $\mathbf{u}_t$ 满足连续性方程。后面几节的采样器都建立在这个结果上。:numref:`sec_mdl-flow-matching-transport` 在所需条件下证明了它。

读者也许会反对：平均后的速度并不给出平均后的轨迹（trajectory），这个反对是对的。条件路径（conditional path）（在线性路径上是直线）在每一时刻穿过每一点，并且处处相交，而同一个场的两条轨迹永远不会在同一时刻相遇，因为一个点在给定时刻只有一个速度。跟随 $\mathbf{u}_t$ 的样本根本不跟随任何一条条件路径。:numref:`fig_diffusion-crossing-paths` 为一维上两个高斯的混合画出了这两种曲线：橙色画出的噪声属于右侧模式里的一个干净点，它的轨迹却终止在左侧模式。上面的论证对单条轨迹只字未提；它说的是，这个场在每一时刻复现*密度*，而采样器需要的全部就是密度。

![线性路径上的条件路径与轨迹，对象是一维上两个高斯的混合。时间从 $t = 0$ 的数据（下）走到 $t = 1$ 的噪声（上），阴影是密度 $p_t$。(a) 九对干净点 $\mathbf{x}_0$（叉）与噪声 $\boldsymbol\epsilon$（点）的条件路径是直线，并且相交。(b) 边缘场 $\mathbf{u}_t$ 从同样九个噪声出发的轨迹永不相遇。橙色噪声沿条件路径终止在右侧模式，沿轨迹终止在左侧模式。](../img/mdl-diffusion-crossing-paths.svg)
:label:`fig_diffusion-crossing-paths`

这就回答了我们的问题。精确求解时，这条流不可能把模式权重弄错，因为它在每一瞬间都守恒质量：一半的噪声必须终止在权重为一半的模式里。Langevin 链一旦到达数据分布就会把它保持在原地，可是没有任何东西把它们送过那些谷。退火阶梯（annealed ladder）在粗的层级上越过这些谷，那里噪声把谷填平了，可是需要多少层、多少步，要靠我们去猜。这条流从一个它已知的密度、即标准高斯（standard Gaussian）出发，并带着保证把它移到数据上。仍可能出错的有两件事：我们的步只是解的近似，我们的网络只是场的近似。本节余下的部分测量这两者。

于是采样器抽取 $\mathbf{x}$，其分布为 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$，并求解常微分方程（ordinary differential equation）

$$
\frac{d\mathbf{x}}{dt} = \mathbf{u}_t(\mathbf{x}), \qquad \textrm{from } t = 1 \textrm{ down to } t = 0.
$$
:eqlabel:`eq_diffusion-flow-ode`

它的解在每一时刻都是从 $p_t$ 的一次抽取，在 $t = 0$ 则是从数据的一次抽取。:citet:`song2021score` 称之为*概率流常微分方程*（:numref:`sec_mdl-probability-flow-ode`）。起点之后不再有任何随机：一个样本的全部随机性都在它的起点里。

## 概率流常微分方程上的 Euler 法（Euler's Method on the Probability-Flow ODE）

常微分方程的数值解由许多小的直线步组成。*Euler 法*（Euler's method）（:numref:`sec_mdl-euler-runge-kutta`）把从 $1$ 到 $0$ 的时间切成 $K$ 个等步，每一步逆着速度移动这个点，$\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/K$，时刻为 $t = 1, 1 - 1/K, \ldots, 1/K$。这条流需要多少步？一般的数据很难推理，所以我们从让答案显而易见的数据出发，再逐步搭建，一如 :citet:`Nakkiran.Bradley.Zhou.ea.2025` 所做的。

### 从单点到数据均值（From One Point to the Data Mean）

设数据是单个点 $\mathbf{x}_0$。在线性路径上（$\alpha_t = 1 - t$，$\sigma_t = t$），点 $\mathbf{x}$ 在时刻 $t$ 携带噪声 $\boldsymbol\epsilon = (\mathbf{x} - (1 - t)\mathbf{x}_0)/t$，并以速度 $\boldsymbol\epsilon - \mathbf{x}_0 = (\mathbf{x} - \mathbf{x}_0)/t$ 移动。每一条轨迹都是以恒定速度进入 $\mathbf{x}_0$ 的直线，而长度为一步的单次 Euler 步 $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_1(\mathbf{x}) = \mathbf{x}_0$ 是精确的。有两个数据点时，场是两个这样的直线场以后验为权的平均，轨迹在后验从一个点切换到另一个点的地方弯曲（:numref:`subsec_mdl-fm-two-point`）。

任何分布都是点质量（point mass）的混合，它的轨迹在后验拿不定主意的地方弯曲。在 $t = 1$ 它完全拿不定主意。一个纯噪声点对它来自哪个干净点毫无信息，因此后验就是先验（prior），并且

$$
\mathbf{u}_1(\mathbf{x}) = \mathbb{E}\big[\boldsymbol\epsilon - \mathbf{x}_0 \,\big|\, \mathbf{x}_1 = \mathbf{x}\big] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0].
$$

因此长度为一步的单次 Euler 步把每一个起点送到数据的均值。对我们的混合，不必运行任何东西就能预言结果：$0.5\,(-2.5, -1.5) + 0.3\,(2.5, -1.5) + 0.2\,(0, 2.5) = (-0.5, -0.7)$，一个落在模式之间的点，离最近的模式超过四个标准差（standard deviation）。为看更多步做什么，我们在线性路径上对混合的精确场 `mix.velocity` 运行 Euler 法，从五个固定起点出发，即原点以及距它 $1.5$ 的四个点，分别用一步、十步和一百步。

```{.python .input #gaussian-paths-the-probability-flow-ode-and-euler-s-method}
%%tab pytorch
@torch.no_grad()
def euler(net, x, steps):
    """Euler's method on dx/dt = net(x, t), from t = 1 down to t = 0."""
    for k in range(steps, 0, -1):
        t = torch.full((len(x),), k / steps, device=x.device)
        x = x - net(x, t) / steps
    return x

starts = torch.tensor([[0.0, 0.0], [1.5, 0.0], [-1.5, 0.0], [0.0, 1.5],
                       [0.0, -1.5]], device=device)
ends = torch.stack([starts] + [euler(mix.velocity, starts, steps)
                               for steps in (1, 10, 100)], 1)
print('start          1 step          10 steps        100 steps')
for row in ends.tolist():
    print('  '.join(f'({x:5.2f}, {y:5.2f})' for x, y in row))
```

```{.python .input #gaussian-paths-the-probability-flow-ode-and-euler-s-method}
%%tab jax
def euler(net, x, steps):
    """Euler's method on dx/dt = net(x, t), from t = 1 down to t = 0."""
    for k in range(steps, 0, -1):
        t = jnp.full((len(x),), k / steps)
        x = x - net(x, t) / steps
    return x

starts = jnp.array([[0.0, 0.0], [1.5, 0.0], [-1.5, 0.0], [0.0, 1.5],
                    [0.0, -1.5]])
ends = jnp.stack([starts] + [euler(mix.velocity, starts, steps)
                             for steps in (1, 10, 100)], 1)
print('start          1 step          10 steps        100 steps')
for row in ends.tolist():
    print('  '.join(f'({x:5.2f}, {y:5.2f})' for x, y in row))
```

一步那一列就是这个预言：五个起点全都落在 $(-0.50, -0.70)$，那里没有数据。十步已经把每一个起点放进某个模式，离一百步的终点大约 $0.2$ 以内，并且总在近侧，更靠近数据均值；粗的步还留着一点一步的误差。现在看每个起点到达*哪一个*模式。原点、它下方的起点和它左方的起点都终止在最重的模式，右方的起点终止在右侧模式，上方的终止在顶部模式。这就是质量守恒在起作用：标准高斯的一半必须终止在权重为一半的模式里，因此那个模式收集最大的一块起点区域，这里包括高斯的中心。终点也不坐在模式中心上。原点终止在 $(-1.98, -1.30)$，离该模式中心大约一个模式的标准差。这条流是从噪声到数据的一个映射，每一个起点都有它自己的样本。

### 适用于每一条路径的坐标（Coordinates for Every Path）

$t$ 上的 Euler 步依赖于路径。在 VP 路径上，噪声水平仍是 $\sigma_t = 0.96$（在 $t = 0.5$），并降到 $0.32$（到 $t = 0.1$）（:numref:`sec_diffusion-gaussian-paths`）：前一半时间几乎不去除噪声，三分之二的噪声在接下来五分之二的时间里去掉。$t$ 上的一步以它在起点处看到的速率移动，在这样的曲线上，长步会偏得很厉害（练习 :exref:`ex_integration-coordinates`）。因此库里的采样器改在使每一条高斯路径看起来相同的坐标里取步。把路径除以 $\alpha_t$：

$$
\bar{\mathbf{x}} = \frac{\mathbf{x}_t}{\alpha_t} = \mathbf{x}_0 + \bar\sigma\, \boldsymbol\epsilon,
\qquad \bar\sigma = \frac{\sigma_t}{\alpha_t}.
$$

在这些坐标里，数据保持自己的尺度，只有噪声在增长，从数据处的 $\bar\sigma = 0$ 到纯噪声处的 $\bar\sigma = \infty$。每一条路径都变成 :numref:`sec_diffusion-gaussian-paths` 的方差爆炸（variance-exploding, VE）路径，也就是退火阶梯走下来的那一条，$\bar\sigma$ 是它的噪声水平。:citet:`Karras.Aittala.Aila.ea.2022` 对所有路径都这样采样。这里的横杠表示除以 $\alpha_t$，而不是 DDPM 里 $\bar\alpha_t = \alpha_t^2$ 那个平方（:numref:`tab_diffusion-notation`）。沿一条条件路径，$\bar{\mathbf{x}}$ 在 $\bar\sigma$ 里以斜率 $\boldsymbol\epsilon$ 沿直线移动。边缘场是这些斜率的后验平均，也就是噪声预测（noise prediction）：

$$
\frac{d\bar{\mathbf{x}}}{d\bar\sigma} = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}).
$$

对第一个方程取后验均值，得到 $\bar{\mathbf{x}}_t = \hat{\mathbf{x}}_0 + \bar\sigma_t \hat{\boldsymbol\epsilon}$，因此从 $\bar\sigma_t$ 下行到 $\bar\sigma_s$ 的 Euler 步是 $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon} = \hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$，再乘上 $\alpha_s$，

$$
\mathbf{x}_s = \alpha_s\, \hat{\mathbf{x}}_0 + \sigma_s\, \hat{\boldsymbol\epsilon}.
$$

于是一步既预测干净点和噪声，又把它们放到下一层。:numref:`sec_diffusion-samplers` 将以 DDIM 这个名字再次遇到这个更新。在线性路径上，它就是 $t$ 本身上的 Euler 步，把 $\mathbf{x}_t = (1 - t)\hat{\mathbf{x}}_0 + t\hat{\boldsymbol\epsilon}$ 代入 $\mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$ 即可看出。在其他路径上它是另一种方法，而对由单点构成的数据，任意步长都是精确的；上面那段 VP 步幅上、$t$ 中的 Euler 步则差得很远（练习 :exref:`ex_integration-coordinates`）。

`ode_sample` 沿着一列水平 $\bar\sigma$ 取这些步，而 `sigma_bars` 从路径在 $t$ 上的网格算出这一列。在纯噪声处 $\bar\sigma$ 为无穷，$\bar{\mathbf{x}}$ 没有定义，可是这一步只需要 $\hat{\mathbf{x}}_0$ 和 $\hat{\boldsymbol\epsilon}$，预测器从噪声本身算出它们，因此第一步从 $\mathbf{x}$ 出发。

```{.python .input #samplers-second-order-and-the-step-grid}
%%tab pytorch
@d2l.add_to_class(d2l.GaussianPath)  #@save
def sigma_bars(self, steps):
    """sigma_bar = sigma / alpha on the grid of steps; inf where alpha = 0."""
    a, s = self.grid(steps)
    return [s_k / a_k if a_k > 0 else math.inf for a_k, s_k in zip(a, s)]

def pred_bar(pred, xb, r):  #@save
    """pred at x = alpha x_bar, sigma_bar = r; at r = inf, x_bar is noise."""
    if math.isinf(r):
        return pred(xb, 0.0, 1.0)
    a = 1 / math.sqrt(1 + r ** 2)
    return pred(xb * a, a, r * a)

@torch.no_grad()  #@save
def ode_sample(pred, x, sigma_bars):
    """Euler (= DDIM) on d x_bar / d sigma_bar = eps, from x to data; x is the
    noisy point at the first level, unit-variance scale (noise if inf)."""
    r0 = sigma_bars[0]
    xb = x if math.isinf(r0) else x * math.sqrt(1 + r0 ** 2)  # x / alpha
    for r_t, r_s in zip(sigma_bars[:-1], sigma_bars[1:]):
        x0, eps = pred_bar(pred, xb, r_t)
        xb = x0 + r_s * eps                    # the Euler (= DDIM) step
    return xb
```

```{.python .input #samplers-second-order-and-the-step-grid}
%%tab jax
@d2l.add_to_class(d2l.GaussianPath)  #@save
def sigma_bars(self, steps):
    """sigma_bar = sigma / alpha on the grid of steps; inf where alpha = 0."""
    a, s = self.grid(steps)
    with jax.ensure_compile_time_eval():         # constants, even under jit
        return s / a

def pred_bar(pred, xb, r):  #@save
    """pred at x = alpha x_bar, sigma_bar = r; at r = inf, x_bar is noise."""
    finite = jnp.isfinite(r)
    a = jnp.where(finite, 1 / jnp.sqrt(1 + r ** 2), 0.0)
    return pred(xb * jnp.where(finite, a, 1.0), a,
                jnp.where(finite, r * a, 1.0))

def ode_sample(pred, x, sigma_bars):  #@save
    """Euler (= DDIM) on d x_bar / d sigma_bar = eps, from x to data; x is the
    noisy point at the first level, unit-variance scale (noise if inf)."""
    with jax.ensure_compile_time_eval():         # the grid is a constant
        r = jnp.asarray(sigma_bars)
        from_inf = bool(jnp.isinf(r[0]))
    def step(xb, r):
        r_t, r_s = r
        x0, eps = pred_bar(pred, xb, r_t)
        return x0 + r_s * eps, None              # the Euler (= DDIM) step
    xb = x if from_inf else x * jnp.sqrt(1 + r[0] ** 2)  # x / alpha
    return jax.lax.scan(step, xb, (r[:-1], r[1:]))[0]
```

采样器需要 $\hat{\mathbf{x}}_0$ 和 $\hat{\boldsymbol\epsilon}$，在任意 $(\alpha, \sigma)$ 上，`make_pred` 把任意一种训练好的网络变成这样的预测器。本节里每个网络都在自己的路径上运行，`make_pred` 只把它的预测转换成这一对。后面几节把网络放到另一条路径的网格上；那时 `make_pred` 先用二分法（bisection）（在 `time_at` 里）找出网络自己的路径上对数信噪比（log signal-to-noise ratio, log-SNR）相同的时刻，再把点重缩放到那条路径。噪声模型有一处盲区。在纯噪声处 $\alpha = 0$，干净点 $\hat{\mathbf{x}}_0 = (\mathbf{x} - \sigma\hat{\boldsymbol\epsilon})/\alpha$ 没有定义，因此噪声模型不能在线性路径上启动采样器；在 VP 路径上 $\alpha$ 保持为正，大约是 $0.007$（在 $t = 1$），我们就是在那里用它。

```{.python .input #gaussian-paths-four-targets-one-oracle-1}
%%tab pytorch
@d2l.add_to_class(d2l.GaussianPath)  #@save
def time_at(self, log_snr):
    """The time with a given log-SNR, by bisection (lambda_t falls in t)."""
    lo, hi = torch.zeros_like(log_snr), torch.ones_like(log_snr)
    for _ in range(50):
        mid = (lo + hi) / 2
        later = self.log_snr(mid) > log_snr      # the answer lies after mid
        lo, hi = torch.where(later, mid, lo), torch.where(later, hi, mid)
    return (lo + hi) / 2

def make_pred(net, path, kind):  #@save
    """pred(x, alpha, sigma) -> (x0, eps) from net(x, t) of a kind on path."""
    def pred(x, alpha, sigma):
        log_snr = 2 * math.log(alpha / sigma) if alpha > 0 else -math.inf
        t = path.time_at(torch.tensor(log_snr, dtype=torch.float64))
        x = x * (path.sigma(t).item() / sigma)  # the same point on our path
        t = torch.full((len(x),), t.item(), device=x.device)
        return path.x0_eps(kind, net(x, t), x, t)
    return pred
```

```{.python .input #gaussian-paths-four-targets-one-oracle-1}
%%tab jax
@d2l.add_to_class(d2l.GaussianPath)  #@save
def time_at(self, log_snr):
    """The time with a given log-SNR, by bisection (lambda_t falls in t)."""
    def halve(_, interval):
        lo, hi = interval
        mid = (lo + hi) / 2
        later = self.log_snr(mid) > log_snr      # the answer lies after mid
        return jnp.where(later, mid, lo), jnp.where(later, hi, mid)
    lo, hi = jax.lax.fori_loop(0, 50, halve, (jnp.zeros_like(log_snr),
                                              jnp.ones_like(log_snr)))
    return (lo + hi) / 2

def make_pred(net, path, kind):  #@save
    """pred(x, alpha, sigma) -> (x0, eps) from net(x, t) of a kind on path."""
    def pred(x, alpha, sigma):
        log_snr = jnp.where(alpha > 0, 2 * jnp.log(alpha / sigma), -jnp.inf)
        t = path.time_at(jnp.asarray(log_snr, jnp.float32))
        x = x * (path.sigma(t) / sigma)         # the same point on our path
        t = jnp.full((len(x),), t)
        return path.x0_eps(kind, net(x, t), x, t)
    return pred
```

### 学到的场（The Learned Field）

训练好的速度网络是否表现得像精确的场，一步之后落在数据均值上，十步之后落进模式？我们从 $2{,}000$ 个标准高斯起点出发，用 `ode_sample` 跑一步、十步和一百步。另外两行让数字好读：$2{,}000$ 个从数据本身抽取的点，也就是图里的灰点，以及神谕从同样的起点走同样的十步。最后，单元格用神谕跑 `ode_sample`，对照用 `mix.velocity` 的普通 Euler 循环。在线性路径上两者取完全相同的步，因此除舍入外应当一致。

```{.python .input #gaussian-paths-the-probability-flow-ode-and-euler-s-method-1}
%%tab pytorch
torch.manual_seed(3)
x_T = torch.randn(2000, 2, device=device)
pred_v = make_pred(ema_v, linear, 'velocity')
samples = [ode_sample(pred_v, x_T, linear.sigma_bars(steps))
           for steps in (1, 10, 100)]
data = mix.sample(2000)
print('one step: mean', [round(v, 3) for v in samples[0].mean(0).tolist()],
      'std', [round(v, 3) for v in samples[0].std(0).tolist()])
print(f'{"data":>18}:', mix.summary(data))
for steps, x in zip((10, 100), samples[1:]):
    print(f'{steps:>3} steps, network:', mix.summary(x))
print('  10 steps, oracle:',
      mix.summary(ode_sample(oracle, x_T, linear.sigma_bars(10))))
exact = (ode_sample(oracle, x_T, linear.sigma_bars(100))
         - euler(mix.velocity, x_T, 100)).abs().max().item()
print(f'ode_sample against the loop on the exact field: {exact:.0e}')
d2l.scatter_panels(samples, ['1 step', '10 steps', '100 steps'], data=data);
```

```{.python .input #gaussian-paths-the-probability-flow-ode-and-euler-s-method-1}
%%tab jax
key, k_T = jax.random.split(key)
x_T = jax.random.normal(k_T, (2000, 2))
pred_v = make_pred(ema_v, linear, 'velocity')
samples = [ode_sample(pred_v, x_T, linear.sigma_bars(steps))
           for steps in (1, 10, 100)]
key, k_data = jax.random.split(key)
data = mix.sample(k_data, 2000)
print('one step: mean', [round(v, 3) for v in samples[0].mean(0).tolist()],
      'std', [round(v, 3) for v in samples[0].std(0).tolist()])
print(f'{"data":>18}:', mix.summary(data))
for steps, x in zip((10, 100), samples[1:]):
    print(f'{steps:>3} steps, network:', mix.summary(x))
print('  10 steps, oracle:',
      mix.summary(ode_sample(oracle, x_T, linear.sigma_bars(10))))
exact = float(jnp.abs(ode_sample(oracle, x_T, linear.sigma_bars(100))
                      - euler(mix.velocity, x_T, 100)).max())
print(f'ode_sample against the loop on the exact field: {exact:.0e}')
d2l.scatter_panels(samples, ['1 step', '10 steps', '100 steps'], data=data);
```

单步把每一个初始点坍缩到数据均值 $\approx (-0.5, -0.7)$ 上（在 $t = 1$ 处，网络近似误差只有百分之几）。十步 Euler 把三个模式分开，权重接近 $0.5, 0.3, 0.2$，但留下 $\approx 3\%$ 的游离点（stray）（真实数据是 $1.1\%$–$1.5\%$），并把模式内散布（spread）略微收窄（$0.45$ 对 $0.48$–$0.49$）。用精确的 `oracle` 跑 10 步 Euler，得到相同的模式权重（相差在 $0.003$ 以内）和 $0.46$ 的散布。精确的场把模式收窄得几乎和网络一样，因此收窄来自求解器（solver）。游离点有两个来源：神谕留下 $2\%$–$3\%$，多于数据、少于网络，因此求解器和网络都有份。到 100 步 Euler，学到的网络在 Monte Carlo 误差以内对齐真实数据的游离点（$\approx 1.3\%$）、散布和模式权重，而精确神谕上的 `ode_sample` 与显式 Euler 循环一致到单精度浮点精度（$10^{-4}$）。

## 祖先链与逆向时间的随机微分方程（The Ancestral Chain and the Reverse SDE）

DDPM 的采样方式不同。它运行 :numref:`fig_diffusion-forward-reverse` 的逆向链，一次一个带噪步，从 $t = 1$ 到 $t = 0$。一串带噪步为什么居然能工作，它又和这条流是什么关系？

### 祖先步（The Ancestral Step）

一小步前向步的逆几乎是高斯的 :cite:`sohl2015deep`，而在给定干净点时它恰好是高斯的。对 $s < t$，Bayes 法则使 $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ 正比于 $\mathbf{x}_s$ 上两个高斯的乘积，即前向步 $q(\mathbf{x}_t \mid \mathbf{x}_s)$ 与加噪 $q(\mathbf{x}_s \mid \mathbf{x}_0)$，因此它是高斯，均值对 $\mathbf{x}_t$ 和 $\mathbf{x}_0$ 线性。Ho 等人的步把 $\hat{\mathbf{x}}_0$ 放进该均值以代替 $\mathbf{x}_0$，并加上方差为 $\beta = 1 - \alpha_t^2/\alpha_s^2$ 的新鲜噪声，这正是从 $s$ 到 $t$ 的前向步所加的方差。它称为*祖先*的，因为每一个 $\mathbf{x}_s$ 是在给定其父节点 $\mathbf{x}_t$ 的条件下抽取的，如同图模型（graphical model）里的祖先采样（ancestral sampling）。在 VP 路径上，把 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ 和得分 $\nabla \log p_t = -\hat{\boldsymbol\epsilon}/\sigma_t$ 代入均值并化简，这一步写成

$$
\mathbf{x}_s = \frac{\mathbf{x}_t + \beta\, \nabla \log p_t(\mathbf{x}_t)}{\sqrt{1 - \beta}} + \sqrt{\beta}\, \mathbf{z},
\qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}).
$$
:eqlabel:`eq_diffusion-ancestral-score`

这是一种新的采样器，还是旧的采样器加上了噪声？把 $1/\sqrt{1 - \beta} \approx 1 + \beta/2$ 展开，并保留 $\beta$ 的一阶项，连同噪声 $\sqrt\beta\, \mathbf{z}$，是有益的。这一步于是分成两截：

$$
\begin{aligned}
\mathbf{x}_s &\approx \Big[ \mathbf{x}_t + \tfrac{\beta}{2} \nabla \log p_t(\mathbf{x}_t) + \sqrt{\beta}\, \mathbf{z} \Big] \\
&\quad + \tfrac{\beta}{2} \big( \mathbf{x}_t + \nabla \log p_t(\mathbf{x}_t) \big).
\end{aligned}
$$

方括号是 Langevin 步 $\mathbf{x} \leftarrow \mathbf{x} + \frac{h}{2} \nabla \log p + \sqrt{h}\, \boldsymbol\xi$（:numref:`sec_diffusion-denoising`），步长为 $h = \beta$，作用在密度 $p_t$ 上：它把 $p_t$ 留在原地，并把游离点拉回来。第二项是概率流常微分方程从 $t$ 回到 $s$ 的一步 Euler 步。在 VP 路径上，边缘速度是 $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$：这就是 :numref:`sec_diffusion-gaussian-paths` 的得分–速度恒等式（score–velocity identity），其中 $\dot\alpha_t/\alpha_t = -\beta(t)/2$，且 $\alpha_t^2 + \sigma_t^2 = 1$。这里 $\beta(t) = 0.1 + 19.9\, t$ 是 VP 调度（schedule）的速率，短步有 $\beta \approx \beta(t)\, (t - s)$。因此从 $t$ 回到 $s$ 的 Euler 步把点移动 $-(t - s)\, \mathbf{u}_t = \tfrac12 \beta(t)\, (t - s)\, (\mathbf{x}_t + \nabla \log p_t) \approx \tfrac{\beta}{2} (\mathbf{x}_t + \nabla \log p_t)$，正是第二项。一步祖先步是一步流的步，加上当前噪声水平上的一次 Langevin 校正。这条链做常微分方程所做的事，它的 Langevin 那一半把点拉回 $p_t$，从而可以撤销早先误差的一部分；实践中是否如此，在 :numref:`sec_diffusion-samplers` 里测量，那里 :numref:`fig_diffusion-two-samplers` 从相同的起点画出确定性轨迹和带噪轨迹。

### 逆向时间的随机微分方程（The Reverse SDE）

在连续时间里，这个逆变得精确。本节没有代码需要那个极限，但论文用它的记号写采样器，因此值得记下这一小段记号。*随机微分方程*（stochastic differential equation, SDE）$d\mathbf{x} = \mathbf{f}(\mathbf{x}, t)\, dt + g(t)\, d\mathbf{W}$ 是如下这些步在 $\Delta t \to 0$ 时的极限的简写

$$
\mathbf{x} \leftarrow \mathbf{x} + \mathbf{f}\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}, \qquad \mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}):
$$

即一个确定性的*漂移*（drift）$\mathbf{f}$，加上方差随时间步成比例增长的高斯噪声。DDPM 的前向链（forward chain）就是这样的一步，其中 $\Delta t = 1/T$，$\mathbf{f} = -\tfrac12 \beta(t)\, \mathbf{x}$，$g^2 = \beta(t)$，因为 $\sqrt{1 - \beta_k} \approx 1 - \beta_k/2$ 且 $\beta_k \approx \beta(t)\, \Delta t$。:citet:`Anderson.1982` 证明，这样的过程从 $t = 1$ 下行到 $t = 0$，由步 $\mathbf{x} \leftarrow \mathbf{x} - [\mathbf{f} - g^2 \nabla \log p_t(\mathbf{x})]\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$ 在 $\Delta t \to 0$ 的极限下反演：在该极限下，它们与前向过程（forward process）有相同的边缘分布（marginal）$p_t$。论文把这个逆写成时间向后走的随机微分方程，

$$
\begin{aligned}
d\mathbf{x} &= \big[ \mathbf{f} - g^2 \nabla \log p_t(\mathbf{x}) \big]\, dt + g\, d\bar{\mathbf{W}}, \\
\textrm{with the same marginals as}\quad
\frac{d\mathbf{x}}{dt} &= \mathbf{f} - \tfrac12 g^2 \nabla \log p_t(\mathbf{x}),
\end{aligned}
$$
:eqlabel:`eq_diffusion-reverse`

其中 $d\bar{\mathbf{W}}$ 表示每一步向后的步里的新鲜噪声。为什么两者共享边缘分布？它们的向后步相差 $\tfrac12 g^2 \nabla \log p_t\, \Delta t + g \sqrt{\Delta t}\, \mathbf{z}$，这是大小为 $h = g^2 \Delta t$、作用在 $p_t$ 上的一步 Langevin 步，而 Langevin 步把 $p_t$ 留在原地：正是祖先步的那次分裂，放到连续时间里。对 VP 路径，右边的常微分方程是 $\mathbf{u}_t = -\tfrac12 \beta(t)\, (\mathbf{x} + \nabla \log p_t)$，即该路径的概率流常微分方程 :eqref:`eq_diffusion-flow-ode`。逆过来的步写成 $\mathbf{x} + \tfrac12 \beta(t) \Delta t\, \mathbf{x} + \beta(t) \Delta t\, \nabla \log p_t + \sqrt{\beta(t) \Delta t}\, \mathbf{z}$，也就是 $\beta = \beta(t)\, \Delta t$ 时展开后的祖先步：祖先链在一阶上是逆向时间的随机微分方程最简单的离散化（discretization），即 Euler--Maruyama 法（:numref:`sec_mdl-euler-maruyama`）。在不加噪声的常微分方程和随机微分方程之间，有整整一族共享边缘分布的采样器：采样器注入的噪声越多，其漂移里把多出来的散布拉回来的得分项就越强（:numref:`sec_mdl-time-reversal`，:numref:`fig_mdl-dyn-lambda-family`）。

`ancestral_sample` 取的是精确的步，而不是它的一阶形式，适用于任意路径和任意预测器 `pred(x, alpha, sigma) -> (x0, eps)`。它移到 $\mathbf{x}_s$ 在给定 $\mathbf{x}_t$ 与 $\hat{\mathbf{x}}_0$ 时的均值，并加上方差为 $\sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$ 的噪声，这是从 $s$ 到 $t$ 的前向步的方差，在 VP 路径上就是 $\beta$。

```{.python .input #gaussian-paths-the-reverse-sde-and-the-ancestral-chain}
%%tab pytorch
@torch.no_grad()  #@save
def ancestral_sample(pred, x, path, steps, *, t_start=1.0):
    """Ho et al.'s sampler from x at t_start (1 is noise) to data at t = 0."""
    a, s = path.grid(steps, t_start)
    for i in range(steps):
        x0, eps = pred(x, a[i], s[i])
        ratio = s[i + 1] * a[i] / (a[i + 1] * s[i])
        x = a[i + 1] * x0 + s[i + 1] * ratio * eps      # the posterior mean
        if s[i + 1] > 0:                                # no noise at t = 0
            var = s[i] ** 2 - (a[i] / a[i + 1] * s[i + 1]) ** 2  # forward step
            x = x + math.sqrt(var) * torch.randn_like(x)
    return x
```

```{.python .input #gaussian-paths-the-reverse-sde-and-the-ancestral-chain}
%%tab jax
def ancestral_sample(pred, x, path, steps, key, *, t_start=1.0):  #@save
    """Ho et al.'s sampler from x at t_start (1 is noise) to data at t = 0."""
    a, s = path.grid(steps, t_start)
    a_t, s_t, a_s, s_s = a[:-1], s[:-1], a[1:], s[1:]
    ratio = s_s * a_t / (a_s * s_t)
    var = jnp.maximum(s_t ** 2 - (a_t / a_s * s_s) ** 2, 0)  # forward step
    noise = jnp.where(s_s > 0, jnp.sqrt(var), 0)             # none at t = 0
    def step(x, inputs):
        a_t, s_t, a_s, c_eps, c_noise, key = inputs
        x0, eps = pred(x, a_t, s_t)
        x = a_s * x0 + c_eps * eps                      # the posterior mean
        return x + c_noise * jax.random.normal(key, x.shape), None
    return jax.lax.scan(step, x, (a_t, s_t, a_s, s_s * ratio, noise,
                                  jax.random.split(key, steps)))[0]
```

我们用噪声模型把这条链跑两百步，起点与这条流的那 $2{,}000$ 个相同。Ho 等人对图像取了一千步；在平面上两百步绰绰有余。

```{.python .input #gaussian-paths-the-reverse-sde-and-the-ancestral-chain-1}
%%tab pytorch
pred_eps = make_pred(ema_eps, vp, 'eps')
print(mix.summary(ancestral_sample(pred_eps, x_T, vp, 200)))
```

```{.python .input #gaussian-paths-the-reverse-sde-and-the-ancestral-chain-1}
%%tab jax
pred_eps = make_pred(ema_eps, vp, 'eps')
key, k_anc = jax.random.split(key)
print(mix.summary(ancestral_sample(pred_eps, x_T, vp, 200, k_anc)))
```

这条链以正确的权重恢复三个模式，误差不超过 $2{,}000$ 个点的采样误差（sampling error），它的游离点停留在大约百分之一或更低，像一百步的流那样。

## 两种采样器的样本（Samples from Both Samplers）

到目前为止每种采样器在 $2{,}000$ 个点上只跑了一次，太少，分不清网络的误差和抽取的运气。现在我们在相同条件下比较网络与神谕：$20{,}000$ 个起点，噪声模型的两百步祖先步，以及速度模型的一百步 Euler 步，每一次都用 `oracle` 替换网络、从相同起点重复，对链而言还注入相同的噪声。网络一行与它的神谕一行之间的每一处差别，就都是网络造成的。在这个样本量下，一个模式权重的标准误差（standard error）大约是 $0.0035$。单元格还数一数网络和神谕送到不同模式的起点。

```{.python .input #gaussian-paths-samples-from-both-samplers}
%%tab pytorch
torch.manual_seed(5)
x_T = torch.randn(20_000, 2, device=device)
runs = {'data': mix.sample(20_000)}
for name, pred in (('network', pred_eps), ('oracle', oracle)):
    torch.manual_seed(6)                       # the same noise for both
    runs[f'ancestral, {name}'] = ancestral_sample(pred, x_T, vp, 200)
for name, pred in (('network', pred_v), ('oracle', oracle)):
    runs[f'Euler, {name}'] = ode_sample(pred, x_T, linear.sigma_bars(100))
for name, x in runs.items():
    print(f'{name:>18}:', mix.summary(x))
print('standard error of a weight:', [round(math.sqrt(w * (1 - w) / 20_000), 4)
                                      for w in mix.weights.tolist()])
mode = lambda x: ((x[:, None] - mix.means) ** 2).sum(-1).argmin(1)
for s in ('ancestral', 'Euler'):
    moved = mode(runs[s + ', network']) != mode(runs[s + ', oracle'])
    print(f'{s}: network and oracle end in different modes for '
          f'{moved.float().mean().item():.2%} of the starts')
d2l.scatter_panels([runs[k][:2000] for k in runs],
                   list(runs), lim=4.5, size=2.4);
```

```{.python .input #gaussian-paths-samples-from-both-samplers}
%%tab jax
key, k_T, k_data, k_noise = jax.random.split(key, 4)
x_T = jax.random.normal(k_T, (20_000, 2))
runs = {'data': mix.sample(k_data, 20_000)}
for name, pred in (('network', pred_eps), ('oracle', oracle)):
    runs[f'ancestral, {name}'] = ancestral_sample(  # the same noise for both
        pred, x_T, vp, 200, k_noise)
for name, pred in (('network', pred_v), ('oracle', oracle)):
    runs[f'Euler, {name}'] = ode_sample(pred, x_T, linear.sigma_bars(100))
for name, x in runs.items():
    print(f'{name:>18}:', mix.summary(x))
print('standard error of a weight:', [round(math.sqrt(w * (1 - w) / 20_000), 4)
                                      for w in mix.weights.tolist()])
mode = lambda x: ((x[:, None] - mix.means) ** 2).sum(-1).argmin(1)
for s in ('ancestral', 'Euler'):
    moved = mode(runs[s + ', network']) != mode(runs[s + ', oracle'])
    print(f'{s}: network and oracle end in different modes for '
          f'{float(moved.mean()):.2%} of the starts')
d2l.scatter_panels([runs[k][:2000] for k in runs],
                   list(runs), lim=4.5, size=2.4);
```

在两种采样器里，训练好的网络和精确神谕只把 20,000 个初始点中的 $0.2\%$ 到 $0.5\%$ 送到不同的模式，网络一次运行的每一个模式权重都落在与之配对的神谕运行的 $0.004$ 以内（与二项（binomial）标准误差 $\approx 0.0035$ 同一量级）。两种采样器也对齐真实数据的散布（相差在 $0.01$ 以内）和游离比例（$\approx 1.1\%$，即 $3s$ 以外的高斯尾）。

在混合上取 100–200 步时，确定性的常微分方程和随机的祖先链达到几乎相同的分布精度。它们的差别在结构性质上：概率流常微分方程在噪声 $\mathbf{x}_1$ 与数据 $\mathbf{x}_0$ 之间定义一个确定性的、可逆的双射（bijection），从而可以做潜在插值（latent interpolation）和精确的似然（likelihood）计算，而祖先链注入的 Langevin 噪声可以沿轨迹阻尼离散化误差或得分误差（:numref:`sec_diffusion-samplers`）。:numref:`tab_diffusion_models` 汇总本章的主要生成模型如何把一条路径、一个目标和一个采样器组合起来。

:本章的模型：训练网络的目标与路径，以及产生数据的采样器。
:label:`tab_diffusion_models`

| 模型 | 目标与路径 | 采样器 | 何处 |
|:--|:--|:--|:--|
| 去噪得分模型（denoising score model） | 得分 $-\boldsymbol\epsilon/\sigma$，在单一水平上 | Langevin 动力学（Langevin dynamics） | :numref:`sec_diffusion-denoising` |
| 噪声条件得分网络（noise-conditional score network） | VE 路径上阶梯每一层的得分，以 $\tilde\sigma^2$ 加权 | 退火 Langevin 动力学 | :numref:`sec_diffusion-gaussian-paths` |
| DDPM | VP 路径上的 $\boldsymbol\epsilon$ | 祖先链或概率流常微分方程 | :numref:`sec_diffusion-gaussian-paths`，本节 |
| 流匹配（flow matching），整流流（rectified flow） | 线性路径上的 $\boldsymbol\epsilon - \mathbf{x}_0$ | 概率流常微分方程上的 Euler 步 | :numref:`sec_diffusion-gaussian-paths`，本节 |
| $\mathbf{v}$ 预测（v-prediction） | 余弦路径（cosine path）上的 $\mathbf{v}$ | 两者皆可 | :numref:`sec_diffusion-gaussian-paths`，:numref:`sec_diffusion-design-space` |
| EDM | VE 路径上的干净点，按噪声水平重缩放 | 概率流常微分方程的二阶求解器（second-order solver） | :numref:`sec_diffusion-samplers`，:numref:`sec_diffusion-design-space` |

在 :numref:`sec_diffusion-images` 里，我们从二维走到 $28 \times 28$ 的图像，那里没有精确的神谕，每一次函数求值都要穿过一个卷积 U-Net 做一次前向传播（forward pass）。

## 小结

边缘速度 $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon \mid \mathbf{x}_t = \mathbf{x}]$ 满足连续性方程 $\partial_t p_t + \nabla \cdot (p_t \mathbf{u}_t) = 0$，其中边缘密度为 $p_t$，因此把概率流常微分方程 $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ 从 $t = 1$ 积分到 $t = 0$，把 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 输运到 $p_0$ 上，并保持模式权重。尽管从 $t = 1$ 到 $t = 0$ 的单步 Euler 把每一个起点坍缩到数据均值 $\mathbb{E}[\mathbf{x}_0]$ 上，改在重缩放坐标 $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ 与 $\bar\sigma = \sigma_t/\alpha_t$ 里工作，就把每一条高斯路径放进共同的常微分方程 $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$，它的 Euler 步写成 $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$。对步方差 $\beta$ 的一阶，DDPM 的随机祖先步分解为这一步概率流 Euler 步，加上 $p_t$ 上的一步 Langevin 步，对应 Anderson 的逆向时间随机微分方程的 Euler–Maruyama 离散化。

## 练习

1. **两种坐标系里的一步。**
    1. 在线性路径上，证明步 $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$ 等于 Euler 步 $\mathbf{x}_t - (t - s)\, \mathbf{u}_t(\mathbf{x}_t)$，这个步是在 $t$ 上取的。
    1. 设数据是单个点 $\mathbf{x}_0 = \mathbf{0}$，在任意高斯路径上。证明 $\hat{\boldsymbol\epsilon} = \mathbf{x}/\sigma_t$，穿过 $\mathbf{x}_t$ 的精确轨迹是 $\mathbf{x}_s = (\sigma_s/\sigma_t)\, \mathbf{x}_t$，并且第一部分的步对每一个 $s < t$ 都精确地跟随它。
    1. 在 VP 路径上，这些数据的边缘速度是 $\mathbf{u}_t(\mathbf{x}) = (\dot\sigma_t/\sigma_t)\, \mathbf{x}$，其中 $d\sigma_t^2/dt = \beta(t)\, \alpha_t^2$，且 $\beta(t) = 0.1 + 19.9\, t$。从 $t = 0.5$ 取一步，那里 $\alpha_t \approx 0.28$、$\sigma_t \approx 0.96$，到 $s = 0.1$，那里 $\sigma_s \approx 0.32$。$t$ 上的 Euler 步把 $\mathbf{x}$ 乘以什么因子，又应当乘以什么因子？这对步数很少的采样器应当在哪种坐标里工作有什么启示？
   :exlabel:`ex_integration-coordinates`
1. **对高斯数据，祖先步到一阶。** ● 设数据是 $\mathcal{N}(\mathbf{0}, v_0 \mathbf{I})$，因此在 VP 路径上 $p_t = \mathcal{N}(\mathbf{0}, v_t \mathbf{I})$，其中 $v_t = \alpha_t^2 v_0 + \sigma_t^2$。
    1. 证明，从 $t$ 到 $s$、用精确得分且 $\beta = 1 - \alpha_t^2/\alpha_s^2$ 的一步祖先步 :eqref:`eq_diffusion-ancestral-score` 把 $p_t$ 映到 $\mathcal{N}\big(\mathbf{0}, (v_s + \delta)\mathbf{I}\big)$，其中 $\delta = \beta^2 (1/v_t - 1)/(1 - \beta)$。
    1. 对哪些数据这一步是精确的？对于比标准高斯更窄的数据，例如混合的一个分量 $v_0 = 0.25$，方差是太大还是太小？
    1. 把网格加密到两倍的步数、每一步的 $\beta$ 大约减半时，沿链累积的误差怎样变化？
   :exlabel:`ex_gaussian-paths-ancestral-first-order`
1. **步长与高斯逆转。** ● 祖先链使用高斯转移，这只对小步有根据。本题度量要多小。记 $\sigma_{t|s}^2 = \sigma_t^2 - (\alpha_t/\alpha_s)^2 \sigma_s^2$ 为从 $s$ 到 $t > s$ 的前向步的方差。
    1. 证明精确的逆是混合 $q(\mathbf{x}_s \mid \mathbf{x}_t) = \mathbb{E}_{\mathbf{x}_0 \mid \mathbf{x}_t}\big[q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)\big]$，并且它的协方差是 $\tau^2 \mathbf{I} + c^2\, \textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$，其中 $\tau^2 = \sigma_{t|s}^2 \sigma_s^2/\sigma_t^2$ 是 $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ 的方差，$c = \alpha_s \sigma_{t|s}^2/\sigma_t^2$ 是 $\mathbf{x}_0$ 在其均值里的系数。
    1. 设数据在一维上以相等概率取 $\pm 1$，并令 $x_t = 0$。证明这个逆是 $\mathcal{N}(\pm c, \tau^2)$ 的等权混合，恰在 $\zeta^2 = c^2/\tau^2$ 超过 1 时为双峰，并且 $\zeta^2 = \alpha_s^2 \sigma_{t|s}^2 / (\sigma_t^2 \sigma_s^2)$。$\zeta$ 怎样随着步 $t - s$ 被加密而缩小？
    1. 在 VP 路径上计算 $\zeta$：从 $t = 0.5$ 到 $s = 0.495$、$0.45$ 和 $0.3$，以及从 $t = 0.3$ 到 $s = 0$ 的一步。哪些逆是双峰的？在最后一种情形，均值最优的高斯转移在 $x_t = 0$ 处产生什么，又应当产生什么？
   :exlabel:`ex_gaussian-paths-gaussian-reversal`
1. [code] **承诺时刻。** ● 样本沿路径在什么时候决定它的模式？:citet:`Biroli.Bonnaire.deBortoli.ea.2024` 用克隆来度量：从 $p_t$ 的一个点出发，用独立的噪声跑逆向链的两份拷贝，并记录它们是否终止在同一个模式。
    1. 抽取 $2{,}000$ 个干净点，在 VP 路径上把它们加噪到 $\mathbf{x}_t$，取 $t = 0.9, 0.7, 0.5, 0.4, 0.3, 0.2, 0.1$，并从每一个点跑两份 `ancestral_sample(pred_eps, x_t, vp, steps, t_start=t)`，步数大约是 $200\, t$。画出终点具有相同最近均值的对的比例 $\varphi(t)$。$\varphi$ 在 $t \to 1$ 时趋向哪个值，为什么？
    1. 令 $\Lambda$ 为数据协方差的最大特征值。Biroli 等人用 $\alpha_t^2 \Lambda = 1$ 定义物种形成时刻，在那里沿最大主方向的信号不再压过噪声。对这个混合算出它，并与你的曲线、以及 :numref:`sec_diffusion-gaussian-paths` 的退火阶梯比较，那条阶梯的粗层级决定了模式权重。练习 :exref:`ex_mdl-flow-matching-transport-late-decisions`（:numref:`sec_mdl-flow-matching-transport`）与练习 :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`（:numref:`sec_mdl-fokker-planck-probability-flow`）对一维上的两个模式算出同一个问题。
   :exlabel:`ex_gaussian-paths-commitment-time`
1. **相同的比值，相同的流。** ● 设两条高斯路径的系数由 $\alpha^B_t = c_t\, \alpha^A_t$ 与 $\sigma^B_t = c_t\, \sigma^A_t$ 联系，其中 $c_t$ 是光滑的正函数，因此它们在每一时刻有相同的对数信噪比。
    1. 证明 $p^B_t(\mathbf{y}) = c_t^{-d}\, p^A_t(\mathbf{y}/c_t)$。用 :numref:`sec_diffusion-gaussian-paths` 的得分–速度恒等式 $\mathbf{u}_t(\mathbf{x}) = (\dot\alpha_t/\alpha_t)\, \mathbf{x} - \big(\sigma_t \dot\sigma_t - \sigma_t^2 \dot\alpha_t/\alpha_t\big) \nabla \log p_t(\mathbf{x})$，证明 $\mathbf{u}^B_t(\mathbf{y}) = (\dot c_t / c_t)\, \mathbf{y} + c_t\, \mathbf{u}^A_t(\mathbf{y}/c_t)$。由此得出，概率流常微分方程的轨迹由 $\mathbf{y}_t = c_t\, \mathbf{x}_t$ 联系。
    1. 设 $\tau(t)$ 递增。证明路径 $p_{\tau(t)}$ 由场 $\dot\tau(t)\, \mathbf{u}_{\tau(t)}$ 生成，轨迹与 $\mathbf{u}$ 的相同。
    1. 求时间变换 $\tau(t)$，使得余弦路径 $(\cos\frac{\pi\tau}{2}, \sin\frac{\pi\tau}{2})$ 在时刻 $\tau(t)$ 具有线性路径在时刻 $t$ 的对数信噪比，并证明 $c_t = 1/\sqrt{(1 - t)^2 + t^2}$。沿路径何处重缩放最大？
    1. 余弦路径的概率流常微分方程对服从 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 的数据做什么，为什么？线性路径的那一条对同样的数据做什么？
   :exlabel:`ex_gaussian-paths-same-ratio-same-flow`

[讨论](https://d2l.discourse.group/t/36889)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17.3]{.kicker}

逆向时间积分：常微分方程与祖先链<br>**连续性方程 · 概率流常微分方程 · Euler 步与数据均值 · 与路径无关的坐标 · 祖先链与逆向时间的随机微分方程**
:::
:::

::: {.slide title="为什么跟随速度场能恢复模式权重（Why Following a Velocity Field Recovers Mode Weights）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **固定水平的 Langevin 失败：** 局部得分 $\nabla\log p(\mathbf{x})$ 一旦到达 $p$ 就把它保持为平稳，但跨过把模式隔开的 $10\text{--}12$ 奈特（nat）深谷时，不提供任何全局通量。
- **从已知先验出发的连续输运：** 逆向时间积分把已知先验 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 沿 $p_t$ 连续地运到 $p_0$。
- **概率质量守恒：** 因为没有轨迹被创造或消灭，落进模式 $k$ 的高斯起点所占的比例等于 $\pi_k$。
:::

::: {.col .fig .big}
@fig:ch17-diff-transport-weights
:::
:::
:::

::: {.slide title="我们训练的两个预测器与精确神谕（Our Two Trained Predictors and the Exact Oracle）"}
[实验设置]{.kicker}

为把离散化误差和神经网络的近似误差分开，我们用两个训练好的 `TimeMLP(256, 3)` 模型对照精确混合 `oracle` 做基准：

@!integration-sampling-by-integration-3

- **线性路径速度网络（`ema_v`）：** 在 $\boldsymbol\epsilon - \mathbf{x}_0$ 上、沿 $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ 训练；达到速度的理论地板（$\approx 4.91$）。
- **VP 路径噪声网络（`ema_eps`）：** 沿方差保持调度在 $\boldsymbol\epsilon$ 上训练；达到噪声的理论地板（$\approx 0.54$）。
- **精确后验神谕（`oracle`）：** 计算闭式的混合后验均值 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$，在任意 $(\mathbf{x}, \alpha_t, \sigma_t)$ 上。
:::

::: {.slide title="质量守恒与连续性方程（Conservation of Mass and the Continuity Equation）"}
[概率输运]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial p_t(\mathbf{x})}{\partial t} = -\nabla \cdot \big(p_t(\mathbf{x})\,\mathbf{u}_t(\mathbf{x})\big)$$

- **质量通量向量 $\mathbf{J}_t = p_t(\mathbf{x})\mathbf{u}_t(\mathbf{x})$：** 度量单位时间穿过单位曲面的概率质量；它的散度取负，就是密度增加的速率。
- **精确的边缘输运定理：** 若 $(p_t, \mathbf{u}_t)$ 满足连续性方程，则从 $\mathbf{x}_1 \sim p_1$ 出发、按 $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$ 演化的粒子具有精确边缘密度 $\mathbf{x}_t \sim p_t$，对一切 $t \in [0, 1]$ 皆然。
:::

::: {.col .fig}
@fig:ch17-diff-continuity-flux
:::
:::
:::

::: {.slide title="证明：边缘速度满足连续性（Proof: The Marginal Velocity Satisfies Continuity）"}
[从条件云到边缘密度]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}_{\mathbf{x}_0}\big[p_t(\mathbf{x} \mid \mathbf{x}_0)\,\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)\big] = p_t(\mathbf{x})\,\mathbf{u}_t(\mathbf{x})$$

- **第 1 步：条件守恒：** 对每一个固定的 $\mathbf{x}_0$，高斯云 $p_t(\mathbf{x} \mid \mathbf{x}_0)$ 满足 $\partial_t p_t(\mathbf{x} \mid \mathbf{x}_0) = -\nabla \cdot \big(p_t(\mathbf{x} \mid \mathbf{x}_0)\mathbf{u}_t(\mathbf{x} \mid \mathbf{x}_0)\big)$。
- **第 2 步：用 Bayes 法则平均：** 利用 $p(\mathbf{x}_0)p_t(\mathbf{x} \mid \mathbf{x}_0) = p_t(\mathbf{x})p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$ 把 $p_t(\mathbf{x})$ 从期望里提出来，由线性得到 $\partial_t p_t = -\nabla \cdot (p_t\mathbf{u}_t)$。
:::

::: {.col .fig}
@fig:ch17-diff-continuity-proof
:::
:::
:::

::: {.slide title="为什么常微分方程的轨迹从不与条件直线相交（Why ODE Trajectories Never Cross Conditional Lines）"}
[概率流常微分方程的几何]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{d\mathbf{x}}{dt} = \mathbf{u}_t(\mathbf{x}), \qquad t: 1 \to 0$$

- **条件直线处处相交：** 来自不同模式的直线弦 $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol\epsilon$ 在整个 $\mathbb{R}^d \times (0, 1)$ 里相交。
- **边缘常微分方程的轨迹永不相交：** 因为 $\mathbf{u}_t(\mathbf{x})$ 给每一个 $(\mathbf{x}, t)$ 只指定一个速度向量，Picard–Lindelöf 唯一性把轨迹在交点周围弯成一个光滑双射 $\mathcal{N}(\mathbf{0}, \mathbf{I}) \leftrightarrow p_0$。
:::

::: {.col .fig}
@fig:ch17-diff-noncrossing-ode
:::
:::
:::

::: {.slide title="Euler 法与单步均值坍缩（Euler's Method and the Single-Step Mean Collapse）"}
[离散化概率流常微分方程]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0] \quad \Longrightarrow \quad \mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1) = \mathbb{E}[\mathbf{x}_0]$$

- **Euler 离散化：** $\mathbf{x}_{t_{k-1}} = \mathbf{x}_{t_k} - \frac{1}{K}\mathbf{u}_{t_k}(\mathbf{x}_{t_k})$，一共 $K$ 步。
- **为什么 $K = 1$ 在一般数据上会坍缩：** 在 $t = 1$，$\mathbf{x}_1 = \boldsymbol\epsilon$ 与 $\mathbf{x}_0$ 独立，因此后验均值是全局数据均值 $\mathbb{E}[\mathbf{x}_0]$，单次 Euler 跳跃把**每一个起点**送到 $\mathbb{E}[\mathbf{x}_0] = (-0.50, -0.70)$。
:::

::: {.col .fig}
@fig:ch17-diff-euler-mean-collapse
:::
:::
:::

::: {.slide title="跟踪五个起点在 1、10、100 步 Euler 下的去向（Tracing Five Starts Under 1, 10, and 100 Euler Steps）"}
[精确速度场的轨迹]{.kicker}

从五个固定初始点，即原点 $(0, 0)$ 与 $(\pm 1.5, 0), (0, \pm 1.5)$，积分精确混合场 `mix.velocity`，可以看出多步的曲率如何划分先验：

@!gaussian-paths-the-probability-flow-ode-and-euler-s-method

- **1 步：** 五个起点全都同样坍缩到模式之间空谷里的 $\mathbb{E}[\mathbf{x}_0] = (-0.50, -0.70)$。
- **10 步对 100 步：** 到 10 步，每一条轨迹都已承诺一个模式（离它的 100 步终点在 $\approx 0.2$ 以内，略偏向全局均值）。
- **守恒质量的吸引域：** 五个起点中的三个（包括原点）流入最重的模式（$\pi_1 = 0.5$，位于 $(-2.5, -1.5)$），而 $(1.5, 0)$ 流入模式 2，$(0, 1.5)$ 流入模式 3。
:::

::: {.slide title="与路径无关的坐标：用 α_t 重缩放（Path-Agnostic Coordinates: Rescaling by α_t）"}
[把各调度上的常微分方程积分统一起来]{.kicker}

::: {.cols .vc}
::: {.col}
$$\bar{\mathbf{x}}_t = \frac{\mathbf{x}_t}{\alpha_t} = \mathbf{x}_0 + \bar\sigma_t\,\boldsymbol\epsilon, \qquad \frac{d\bar{\mathbf{x}}}{d\bar\sigma} = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$$

- **通用的 VE 坐标（Karras 等人，2022）：** 把 $\mathbf{x}_t$ 除以 $\alpha_t$，噪声比为 $\bar\sigma_t = \sigma_t/\alpha_t = e^{-\lambda_t/2}$，吸收掉线性漂移，于是每一条路径都服从 $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$。
- **与路径无关的 Euler 更新（即 $\eta = 0$ 的 DDIM）：** 从 $\bar\sigma_t$ 步进到 $\bar\sigma_s$ 再乘上 $\alpha_s$，得到 $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$。
:::

::: {.col .fig}
@fig:ch17-diff-ve-coordinates
:::
:::
:::

::: {.slide title="实现与路径无关的常微分方程采样（Implementing Path-Agnostic ODE Sampling）"}
[通用预测器与 Euler 循环]{.kicker}

把 `make_pred`（它把任意网络输出映射成对数信噪比相匹配处的 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$）与 `ode_sample` 配在一起，任何求解器就能在任何调度上积分任何训练好的模型：

::: {.cols}
::: {.col}
- **处理纯噪声（$\alpha_1 = 0, \bar\sigma_1 = \infty$）：** 在线性路径的 $t = 1$ 上，$\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$ 为无穷，但更新 $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ 只需要 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$，在 $(\mathbf{x}_1, \alpha_1 = 0, \sigma_1 = 1)$ 处求值即可。
- **为什么噪声模型需要 $\alpha_1 > 0$：** 因为 `'eps'` 用 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t\hat{\boldsymbol\epsilon})/\alpha_t$ 恢复干净点，它不能从 $\alpha_1 = 0$ 起步；在 VP 路径上，$\alpha_1 \approx 0.007 > 0$。
:::

::: {.col}
- **在线性路径上的等价：** 代入 $\alpha_s = 1 - s$ 与 $\sigma_s = s$，得到 $\mathbf{x}_s = (1 - s)\hat{\mathbf{x}}_0 + s\hat{\boldsymbol\epsilon} = \mathbf{x}_t - (t - s)(\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0)$，这与 $t$ 上的显式 Euler 相同。
- **在单点数据上精确：** 与 VP 路径上 $t$ 中的 Euler 不同，$\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$ 对任意步长都以零离散化误差积分单点数据。
:::
:::
:::

::: {.slide title="以 1、10、100 步采样学到的速度场（Sampling the Learned Velocity Field at 1, 10, 100 Steps）"}
[经验上的常微分方程收敛]{.kicker}

从 $2{,}000$ 个高斯起点运行 `ode_sample`，对象是我们训练好的线性速度网络 `ema_v`，可以看出离散化误差如何随 $K$ 增大而消失：

@!gaussian-paths-the-probability-flow-ode-and-euler-s-method-1
:::

::: {.slide title="把离散化误差与网络误差拆开（Disentangling Discretization Error from Network Error）"}
[分析 10 步与 100 步的运行]{.kicker}

::: {.cols .vc}
::: {.col}
- **10 步 Euler（训练好的 MLP 对精确神谕）：** 两者都收窄模式内散布（$0.45$ 与 $0.46$，数据是 $0.48\text{--}0.49$），因此收窄是求解器的离散化，不是网络误差。游离点升到 $\approx 3\%$（网络）和 $2\text{--}3\%$（神谕），数据则是 $1.1\text{--}1.5\%$。
- **100 步 Euler：** 在采样误差以内对齐数据的模式权重、散布（$0.48$）和游离点（$\approx 1.3\%$）。
:::

::: {.col .fig .big}
@fig:ch17-diff-disentangle-error
:::
:::
:::

::: {.slide title="DDPM 祖先采样：一阶分解（DDPM Ancestral Sampling: First-Order Decomposition）"}
[随机的逆向马尔可夫链]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_s \approx \underbrace{\Big[\mathbf{x}_t + \frac{\beta}{2}\nabla \log p_t + \sqrt{\beta}\,\mathbf{z}\Big]}_{\text{Langevin step } (h = \beta)} + \underbrace{\frac{\beta}{2}\big(\mathbf{x}_t + \nabla \log p_t\big)}_{\text{Flow ODE Euler step}}$$

- **一阶展开（$1/\sqrt{1-\beta} \approx 1 + \beta/2$）：** 拆开 DDPM 逆向步的漂移，露出两个同时进行的更新。
- **结构上的洞察：** 每一步祖先步都是**概率流常微分方程的 1 步 Euler**（把 $p_t \to p_s$ 输运过去）加上**1 步 Langevin MCMC**（阻尼游离的漂移误差）。
:::

::: {.col .fig}
@fig:ch17-diff-ancestral-split
:::
:::
:::

::: {.slide title="连续时间：逆向时间的随机微分方程对概率流常微分方程（Continuous Time: Reverse SDE vs. Probability-Flow ODE）"}
[Anderson 的时间反演定理（1982）]{.kicker}

::: {.cols .vc}
::: {.col}
$$d\mathbf{x} = \big[\mathbf{f}(\mathbf{x}, t) - g(t)^2\nabla_{\mathbf{x}} \log p_t(\mathbf{x})\big]\,dt + g(t)\,d\bar{\mathbf{W}}$$

- **逆向时间的随机微分方程（随机）：** 由 DDPM 的祖先链离散化；新鲜的布朗噪声（Brownian noise）$g(t)\,d\bar{\mathbf{W}}$ 不断地混合轨迹并阻尼得分误差。
- **概率流常微分方程（确定性）：** 丢掉 $g\,d\bar{\mathbf{W}}$，并把得分项减半（$g^2 \to \frac{1}{2}g^2$），从而定义一个可逆双射 $\mathbf{x}_1 \leftrightarrow \mathbf{x}_0$，与前向过程共享完全相同的边缘 $p_t(\mathbf{x})$。
:::

::: {.col .fig}
@fig:ch17-diff-sde-vs-ode
:::
:::
:::

::: {.slide title="配对基准：20,000 个起点对精确神谕（Paired Benchmark: 20,000 Starts vs. Exact Oracle）"}
[祖先链对概率流常微分方程]{.kicker}

我们跑 $200$ 步祖先步（VP 上的 `ema_eps`）和 $100$ 步 Euler 常微分方程步（线性路径上的 `ema_v`），从 $20{,}000$ 个共享的高斯起点 $\mathbf{x}_1$ 出发，并与使用相同初始点和注入噪声的精确 `oracle` 运行配对：

@!gaussian-paths-samples-from-both-samplers
:::

::: {.slide title="在混合上比较常微分方程与祖先采样器（Comparing ODE and Ancestral Samplers on the Mixture）"}
[解读两万个样本的实验]{.kicker}

在 $N = 20{,}000$ 个样本下，模式权重的二项标准误差是 $\sqrt{w(1-w)/N} \approx 0.0035$，因而可以对分布精度做一次锐利的检验：

- **与精确神谕的模式不一致低于 1%：** 在 $99.5\%$ 到 $99.8\%$ 的 $20{,}000$ 个起点上，训练好的神经网络和精确的解析后验均值把轨迹送到**完全相同的模式**。
- **模式权重落在采样噪声以内：** 200 步祖先链和 100 步 Euler 常微分方程都在 $\le 0.004$（$\approx 1\,\mathrm{SE}$）以内对齐神谕的模式权重，模式内散布在 $0.01$ 以内，游离比例为 $\approx 1.1\%$。
- **确定性映射对随机校正：** 常微分方程把每一个初始 $\mathbf{x}_1$ 确定性地映到唯一的 $\mathbf{x}_0$（从而可以在 §{sec_diffusion-samplers} 里做反演和潜在插值），而祖先链在每一步注入 Langevin 噪声。
:::

::: {.slide title="综合：第 §{num:chap_diffusion} 章的生成模型（Synthesis: The Generative Models of Chapter §{num:chap_diffusion}）"}
[把路径、目标与采样器统一起来]{.kicker}

文献里每一个扩散模型和流匹配模型，都由三个可模块化的选择规定：一条前向路径、一个回归目标，以及一个逆向积分器：

| 模型族 | 前向路径 | 训练目标 | 逆向采样器 | 本章的节 |
| :--- | :--- | :--- | :--- | :--- |
| **单水平 DSM** | 固定模糊 $\mathbf{x}_0 + \sigma\boldsymbol\epsilon$ | 得分 $-\boldsymbol\epsilon/\sigma$ | 固定 $\sigma$ 的 Langevin MCMC | §{sec_diffusion-denoising} |
| **NCSN**（Song 与 Ermon，2019） | 几何的 VE 阶梯 $\tilde\sigma_i$ | 得分 $-\boldsymbol\epsilon/\tilde\sigma_i$（权重 $\tilde\sigma_i^2$） | 退火 Langevin 阶梯 | §{sec_diffusion-gaussian-paths} |
| **DDPM**（Ho 等人，2020） | 线性 $\beta$ 的 VP（$\alpha_t^2 + \sigma_t^2 = 1$） | 噪声 $\boldsymbol\epsilon$ | 祖先链（逆向时间的随机微分方程） | §{sec_diffusion-gaussian-paths}–§{num:sec_diffusion-integration} |
| **流匹配 / 整流流** | 线性 $(1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ | 速度 $\boldsymbol\epsilon - \mathbf{x}_0$ | 流的常微分方程上的 Euler / Heun | §{sec_diffusion-gaussian-paths}–§{num:sec_diffusion-samplers} |
| **$\mathbf{v}$ 预测**（Salimans 与 Ho） | 余弦 VP（$\cos\frac{\pi t}{2}, \sin\frac{\pi t}{2}$） | 角速度 $\mathbf{v} = \alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ | 常微分方程或祖先采样器 | §{sec_diffusion-gaussian-paths}，§{sec_diffusion-design-space} |
| **EDM**（Karras 等人，2022） | VE 坐标 $\bar{\mathbf{x}} = \mathbf{x}_0 + \bar\sigma\boldsymbol\epsilon$ | 预条件后的干净点 $\hat{\mathbf{x}}_0$ | $\bar\sigma^{1/\rho}$ 网格上的二阶 Heun | §{sec_diffusion-samplers}–§{num:sec_diffusion-design-space} |
:::

::: {.slide title="概念检查：输运、Euler 步与随机微分方程的分裂（Concept Check: Transport, Euler Steps & SDE Split）"}
[检查你的理解]{.kicker}

检验你对逆向时间积分和采样器机制的理解：

1. **从纯噪声出发的单步 Euler：** 在我们的三模式混合上，均值是 $(-2.5, -1.5)$、$(2.5, -1.5)$、$(0, 2.5)$，权重是 $(0.5, 0.3, 0.2)$，一步 Euler $\mathbf{x}_0 = \mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1)$ 把任意初始点 $\mathbf{x}_1$ 送到哪里？
2. **纯噪声附近的误差放大：** 在线性路径上，$\hat{\mathbf{x}}_0 = (\mathbf{x}_t - t\hat{\boldsymbol\epsilon})/(1 - t)$。若噪声预测器 $\hat{\boldsymbol\epsilon}$ 有误差 $\boldsymbol\delta$，发生在 $t = 0.95$，速度 $\mathbf{u}_t = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$ 里由此产生的误差有多大？
3. **为什么逆向时间的随机微分方程和流的常微分方程共享边缘：** 两者的向后步相差哪一项，为什么那一项不改变 $p_t$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 因为 $\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0]$，每一个起点 $\mathbf{x}_1$ 都坍缩到全局数据均值 $\mathbb{E}[\mathbf{x}_0] = 0.5(-2.5, -1.5) + 0.3(2.5, -1.5) + 0.2(0, 2.5) = \mathbf{(-0.50, -0.70)}$。
2. 因为 $\mathbf{u}_t = (\hat{\boldsymbol\epsilon} - \mathbf{x}_t)/(1 - t)$，误差 $\boldsymbol\delta$（出在 $\hat{\boldsymbol\epsilon}$ 里）被放大 $1/(1 - t) = 1/0.05 = \mathbf{20\times}$（即 $\mathbf{20\,\boldsymbol\delta}$），并在 $t = 1$（$\alpha_1 = 0$）处发散。
3. 它们的向后步相差 $\frac{1}{2}g(t)^2\nabla \log p_t(\mathbf{x})\,\Delta t + g(t)\sqrt{\Delta t}\,\mathbf{z}$，这是步长为 $h = g(t)^2\Delta t$ 的无穷小 **Langevin 步**，其平稳分布是 $p_t$。
:::
:::

::: {.slide title="小结：逆向时间积分的机制（Summary: Reverse-Time Integration Mechanics）"}
[要点]{.kicker}

| 概念 / 采样器 | 数学方程 | 结构上的保证 | 实践中的行为 |
| :--- | :--- | :--- | :--- |
| **连续性方程** | $\partial_t p_t = -\nabla \cdot (p_t \mathbf{u}_t)$ | 守恒总的概率质量 | 保证 $\mathbf{u}_t = \mathbb{E}[\dot{\mathbf{x}}_t \mid \mathbf{x}_t]$ 恢复精确的模式权重 |
| **概率流常微分方程** | $d\mathbf{x}/dt = \mathbf{u}_t(\mathbf{x})$（$t: 1 \to 0$） | 光滑的确定性双射 $\mathbf{x}_1 \leftrightarrow \mathbf{x}_0$ | 可复现的样本、潜码、精确的似然 |
| **一步 Euler 坍缩** | $\mathbf{x}_1 - \mathbf{u}_1(\mathbf{x}_1) = \mathbb{E}[\mathbf{x}_0]$ | $t = 1$ 处的切线指向先验均值 | 把所有起点坍缩到 $\mathbb{E}[\mathbf{x}_0]$；弯曲的路径需要 $\ge 10$ 步 |
| **重缩放的 VE 坐标** | $\bar{\mathbf{x}} = \mathbf{x}/\alpha_t, \;\bar\sigma = \sigma_t/\alpha_t$ | 在任意路径上 $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$ | Euler 步 $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$（即 $\eta = 0$ 的 DDIM） |
| **DDPM 祖先步** | $\frac{\mathbf{x}_t + \beta\nabla \log p_t}{\sqrt{1-\beta}} + \sqrt{\beta}\mathbf{z}$ | $= \text{Flow ODE Euler step} + \text{Langevin step}$ | 离散化 Anderson 的逆向时间随机微分方程；阻尼漂移误差 |
:::
