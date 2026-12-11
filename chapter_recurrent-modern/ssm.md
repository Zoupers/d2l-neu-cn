# 状态空间模型（State Space Models）
:label:`sec_ssm`

记忆该持续多久？一个句子的主语只在几个词里要紧，一段话的话题在几百个词里要紧，而小说里一个人物的身份则在整本书里都要紧。原则上，:numref:`sec_linear-recurrence` 的最小 GRU（minGRU）可以学会其中任何一种时间尺度（timescale），但它的门（gate）从 $\sigma(0) = 1/2$ 附近起步（半衰期（half-life）只有一步）。要把一个符号（symbol）保留过 1,000 步，衰减（decay）得接近 $0.999$（半衰期 693 步）；而梯度（gradient）穿过初始为 $1/2$ 的衰减反向传回 1,000 步，会缩小 $2^{-1000}$，在单精度（single precision）里下溢成零。均匀的门初始化，也不会从一开始就给每个通道（channel）备好一组多样的时间尺度。

连续时间（continuous time）的动力系统（dynamical system）为多时间尺度的衰减提供了一种自然的参数化（parameterization）。*状态空间模型*（state space model, SSM）把每个通道的记忆看成一组成衰减率各不相同的连续时间线性微分方程（linear differential equation），再按离散的步长（step size）$\Delta$ 采样。把这个系统离散化（discretization），就得到一个线性循环（linear recurrence），其每一步的衰减由状态速率与通道步长的乘积决定——于是我们可以在训练开始之前就初始化很宽的半衰期谱，让每个通道一次拥有 $N$ 个时间尺度，并把时不变（time-invariant）的动力学作为因果卷积（causal convolution），经由快速傅里叶变换（fast Fourier transform, FFT）并行求值。下面我们推导精确的零阶保持（zero-order hold）离散化，实现 :citet:`Gu.Gupta.Goel.Re.2022` 的对角（diagonal）S4D 层（layer），并在 1,000 步的延迟回忆（delayed recall）上检验：多时间尺度的初始化，是不是长程记忆的关键成分。

```{.python .input #ssm-linear-recurrence-and-state-space-models}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #ssm-linear-recurrence-and-state-space-models}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 从连续时间到循环（From Continuous Time to a Recurrence）

### 连续时间动力学（Continuous-Time Dynamics）
:label:`subsec_state-space`

从一个以速率 $\lambda$ 衰减、同时被输入信号 $x(t)$ 驱动的标量（scalar）状态（state）$h(t)$ 出发：

$$h'(t) = \lambda\, h(t) + x(t).$$
:eqlabel:`eq_ssm_scalar`

$x(t) = 0$ 时，解是 $h(t) = e^{\lambda t} h(0)$。稳定性（stability）要求 $\lambda < 0$，这样 $h(t)$ 就指数衰减（$\lambda = -1$ 时，经过一个单位的连续时间，还剩下比例 $e^{-1} \approx 0.37$）；而 $\lambda > 0$ 则会无界地增长。要紧的是，$\lambda$ 是*每单位时间*的衰减率，不是每个词元（token）步的。

*状态空间模型*把 :eqref:`eq_ssm_scalar` 推广到一个 $N$ 维的状态向量（vector）$\mathbf{h}(t) \in \mathbb{R}^N$，由标量输入 $x(t)$ 驱动，并投影（projection）成标量输出 $y(t)$：

$$
\begin{aligned}
\mathbf{h}'(t) &= \mathbf{A}\, \mathbf{h}(t) + \mathbf{B}\, x(t), \\
y(t) &= \mathbf{C}\, \mathbf{h}(t) + D\, x(t),
\end{aligned}
$$
:eqlabel:`eq_ssm_cont`

其中 $\mathbf{B} \in \mathbb{R}^N$ 把输入投影进状态，*状态矩阵*（state matrix）$\mathbf{A} \in \mathbb{R}^{N \times N}$ 演化这个状态，$\mathbf{C} \in \mathbb{R}^{1 \times N}$ 把它读出（readout），$D \in \mathbb{R}$ 是一条直接的跳跃连接（skip connection）。

我们把 $\mathbf{A} = \textrm{diag}(\lambda_1, \ldots, \lambda_N)$ 限制成对角的，于是 :eqref:`eq_ssm_cont` 化成 :eqref:`eq_ssm_scalar` 的 $N$ 份独立副本，各自以速率 $\lambda_1, \ldots, \lambda_N$ 演化，再由 $\mathbf{C}$ 线性组合。稠密（dense）的 $\mathbf{A}$ 每步要 $O(N^2)$，每次结合扫描（associative scan）的合并要 $O(N^3)$，而对角的 $\mathbf{A}$ 只要 $O(N)$ 次标量运算。在复数上，几乎每一个矩阵都可以对角化，$\mathbf{B}$ 和 $\mathbf{C}$ 又吸收了特征向量（eigenvector）的换基，因此对角结构几乎不牺牲表达能力（expressivity）:cite:`Gu.Gupta.Goel.Re.2022`。改用*实*速率 $\lambda_n < 0$，会丢掉振荡模态（$\lambda = -\alpha + i\omega$，留到练习里再看），换来的是纯实数运算。

一个状态空间模型层处理 $d$ 维输入序列（sequence）时，在每个坐标（*通道*）上独立运行这样一个 $N$ 状态的系统，于是整层的状态一共是 $d \times N$ 个数——比宽度为 $d$ 的 minGRU 大 $N$ 倍。

### 离散化（Discretization）
:label:`subsec_zoh`

要把 :eqref:`eq_ssm_cont` 用到离散的词元序列上，我们按步长 $\Delta$ 的间隔对系统采样，于是第 $t$ 步对应连续时间 $t\Delta$。在区间 $((t-1)\Delta, t\Delta]$ 上把输入保持为常数 $x_t$（*零阶保持*，简称 ZOH），就可以把 :eqref:`eq_ssm_scalar` 精确地积出来。由于 $\frac{\textrm{d}}{\textrm{d}t}(h + x_t/\lambda) = \lambda(h + x_t/\lambda)$，平移后的状态 $h + x_t/\lambda$ 在一步之内按 $e^{\Delta\lambda}$ 衰减：$h_t + x_t/\lambda = e^{\Delta\lambda}(h_{t-1} + x_t/\lambda)$。整理之后，就得到精确的离散线性循环：

$$
\begin{aligned}
h_t &= \bar{a}\, h_{t-1} + \bar{b}\, x_t, \\
\bar{a} &= e^{\Delta \lambda}, \qquad
\bar{b} = \frac{e^{\Delta \lambda} - 1}{\lambda}.
\end{aligned}
$$
:eqlabel:`eq_zoh`

$\lambda = -1$ 时，$\bar{b} = 1 - \bar{a}$，于是 :eqref:`eq_zoh` 变成凸组合（convex combination）$h_t = \bar{a}\, h_{t-1} + (1 - \bar{a})\, x_t$，与 minGRU 的更新完全相同（:numref:`subsec_mingru`），其中 $\bar{a} = e^{-\Delta}$ 起着更新门（update gate）的作用。步长 $\Delta$ 直接控制记忆有多长：$\lambda = -1$ 时，$\Delta = 0.01$ 给出 $\bar{a} = 0.990$（半衰期 69 步），$\Delta = 0.1$ 给出 $\bar{a} = 0.905$（半衰期 7 步），$\Delta = 1$ 给出 $\bar{a} = 0.37$。

把参数取成 $\lambda = -e^\theta < 0$ 且 $\Delta > 0$，就保证 $\bar{a} = e^{\Delta\lambda} \in (0, 1)$，和 sigmoid 门一样。新的地方在于半衰期 $\ln 2 / (\Delta|\lambda|)$ 是分解开的（:numref:`fig_ssm_discretization`）：$N$ 个速率 $\lambda_1, \ldots, \lambda_N$ 把一个通道里的各个状态铺到不同的相对时间尺度上，而那一个通道步长 $\Delta$ 则把全部 $N$ 个时间尺度一起拉长或压短。

![零阶保持把实速率 $\lambda < 0$ 变成每步衰减 $\bar{a} = e^{-\Delta|\lambda|}$，它只依赖于乘积 $\Delta|\lambda|$。标注给出以步计的半衰期 $\ln 2 / (\Delta|\lambda|)$。阴影带是 S4D 初始化所覆盖的范围，$\Delta$ 在 0.001 与 0.1 之间，$|\lambda|$ 在 1 与 16 之间。](../img/mdl-modernrnn-discretization.svg)
:label:`fig_ssm_discretization`

对对角的 $\mathbf{A}$，ZOH 逐元素（elementwise）作用：$\bar{a}_n = e^{\Delta \lambda_n}$，$\bar{b}_n = (e^{\Delta \lambda_n} - 1) b_n / \lambda_n$（经由 `expm1` 计算，以免 $\Delta\lambda_n$ 很小时发生灾难性抵消（catastrophic cancellation）；稠密矩阵指数 $\bar{\mathbf{A}} = e^{\Delta\mathbf{A}}$ 见 :numref:`subsec_mdl-ode-driven-linear`）。

实值 S4D 取 $\lambda_n = -n$（$n = 1, \ldots, N$），也就是 HiPPO 的 Legendre 投影矩阵的对角元 :cite:`Gu.Dao.Ermon.ea.2020`，并把每个通道的步长 $\Delta$ 在 $[0.001, 0.1]$ 上按对数均匀（log-uniform）抽取。$N = 16$ 时，初始半衰期从不到半步（$\Delta = 0.1$，$\lambda = -16$）一直覆盖到 693 步（$\Delta = 0.001$，$\lambda = -1$），在走出任何一次梯度步（gradient step）之前，就已经盖住 :numref:`fig_ssm_discretization` 的阴影带。

### 卷积形式（The Convolutional Form）
:label:`subsec_ssm-conv`

当 $\bar{a}_n$、$\bar{b}_n$ 和 $\mathbf{C}$ 都不随词元位置 $t$ 变化时，系统是*线性时不变*的（linear time-invariant, LTI）。从 $\mathbf{h}_0 = \mathbf{0}$ 把 :eqref:`eq_zoh` 展开，可以看到状态 $n$ 累积 $\sum_{k \ge 0} \bar{a}_n^k \bar{b}_n x_{t-k}$，而读出 $\mathbf{C}$ 把 $N$ 个状态加总，成为一次*因果卷积*：

$$
\begin{aligned}
y_t &= \sum_{k=0}^{t-1} K_k\, x_{t-k} + D x_t, \\
K_k &= \sum_{n=1}^{N} c_n \bar{a}_n^k \bar{b}_n.
\end{aligned}
$$
:eqlabel:`eq_ssm_kernel`

每个通道的冲激响应（impulse response）$\mathbf{K} = (K_0, K_1, \ldots)$ 是 $N$ 条衰减指数的线性组合。因此，一个时不变的状态空间模型有三种等价的看法（:numref:`fig_ssm_views`）：

1. **连续时间的常微分方程**（ordinary differential equation, ODE），其中参数指定速率和步长；
2. **离散循环**，自回归（autoregressive）生成（generation）时，每个词元只用 $O(1)$ 的时间和状态；
3. **因果卷积**，经由快速傅里叶变换，在全部 $T$ 个训练（training）位置上以 $O(T \log T)$ 的工作量求值。S4 :cite:`Gu.Goel.Re.2022` 用的就是这种卷积看法，解了 16,384 步的 Path-X 基准（benchmark）。要注意，卷积看法要求动力学是时不变的，而 :numref:`sec_linear-recurrence` 的并行扫描（parallel scan）即使衰减逐词元变化也仍然可用。

![一个状态空间模型的三种形式。左：连续时间的状态对一次输入脉冲作出响应。中：离散化之后的系统是线性循环，每个词元一步。右：展开之后，同一个系统是因果卷积，它的核（kernel）就是对单次脉冲的响应。](../img/mdl-modernrnn-ssm-views.svg)
:label:`fig_ssm_views`

### 时间尺度与学到的核（Timescales and Learned Kernels）

多状态的对角状态空间模型，比起把 minGRU 的初始门偏置（bias）设得与 S4D 的衰减一致，还多带来什么？第一，每个通道只有一个步长 $\Delta$，它把全部 $N$ 个时间尺度一起缩放（scaling），而 :numref:`sec_mamba` 将使这个步长依赖于输入。第二，经由读出 $\mathbf{C}$ 把 $N$ 个状态组合起来，每个通道就能塑造一个核 $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$，它是 $N$ 条指数之和，而不再是单条单调衰减。

$N$ 条实指数，能把一个非单调的延迟核逼近到多近？假设某个通道需要去读 20 步之前的输入：要么是一根尖峰（$K_{20} = 1$，其余为零），要么是滞后（lag）20 附近的一个光滑高斯（Gaussian）隆起。单个状态（$N = 1$）的峰总是落在滞后 0。下面我们用最小二乘（least squares），去拟合 $N \in \{1, 4, 16\}$ 个状态的读出权重 $\mathbf{c}$（速率取 S4D 的 $\lambda_n = -n$，步长固定为 $\Delta = 0.05$），并查看相对残差 $\|\mathbf{K} - \textrm{target}\| / \|\textrm{target}\|$，以及所需读出权重的幅度 $|\mathbf{c}|_\infty$。

```{.python .input #ssm-what-the-continuous-time-view-adds}
%%tab pytorch, jax
def fit_kernel(N, target, dt=0.05):
    """Fit the readout c of N states at S4D's rates to a target kernel."""
    rate = -np.arange(1., N + 1)
    a_bar, b_bar = np.exp(dt * rate), np.expm1(dt * rate) / rate
    basis = a_bar ** np.arange(len(target))[:, None] * b_bar  # K = basis @ c
    c = np.linalg.lstsq(basis, target, rcond=None)[0]
    K = basis @ c
    return K, c, np.linalg.norm(K - target) / np.linalg.norm(target)

k = np.arange(100)
spike = (k == 20).astype(float)      # Exactly the input 20 steps back
bump = np.exp(-(k - 20) ** 2 / 32)   # About 20 steps back, give or take 4
print(' N  peak  spike |c|  spike residual  bump |c|  bump residual')
for N in [1, 4, 16]:
    K, c, spike_error = fit_kernel(N, spike)
    _, c_bump, bump_error = fit_kernel(N, bump)
    print(f'{N:2d}  {K.argmax():4d}  {np.abs(c).max():9.0e}  '
          f'{spike_error:14.2f}  {np.abs(c_bump).max():8.0e}  '
          f'{bump_error:13.2f}')
```

$N = 1$ 时，核的峰在滞后 0，两个目标都没对上。$N = 16$ 时，峰移到滞后 20，光滑隆起被拟合到 0.03 的相对误差，而那根尖峰仍然很差（误差 0.89）。可是看 `|c|`：要用实指数做到这一拟合，读出权重得在 $10^{11}$ 上下，并且正负交替、几乎互相抵消，因为实指数 $e^{-n\Delta k}$ 作为一组基（basis）病态（ill-conditioned）得厉害。从一阶量级（order-one）的权重出发，梯度下降（gradient descent）到不了这种抵消，因此实值状态空间模型的核始终是时间窗上的宽平均（复振荡速率 $\lambda = -\alpha + i\omega$ 则给出一组类似傅里叶（Fourier）的正交基；见练习 3）。

## 对角的状态空间层（A Diagonal State Space Layer）
:label:`subsec_s4d`

### S4D 层（The S4D Layer）

`S4D` 层为它的 $d$ 个通道各保存 $N$ 个实状态。它把速率参数化成 $\lambda_n = -e^{\theta_n} < 0$（`log_neg_rate`），步长则经过 `log_dt`，把 $\mathbf{B} = \mathbf{1}$ 固定下来（因为进入 :eqref:`eq_ssm_kernel` 的只有乘积 $b_n c_n$，而 $\mathbf{C}$ 是学出来的），并在 `discretize` 里按 :eqref:`eq_zoh` 算出 $(\bar{\mathbf{a}}, \bar{\mathbf{b}})$。

```{.python .input #ssm-the-s4d-layer-1}
%%tab pytorch
class S4D(nn.Module):  #@save
    """A diagonal state space layer: N states per channel, fixed dynamics."""
    def __init__(self, num_hiddens, num_states=16, dt_min=1e-3, dt_max=1e-1):
        super().__init__()
        d, N = num_hiddens, num_states
        # lambda_n = -n for n = 1..N, stored as log(-lambda) to stay negative
        self.log_neg_rate = nn.Parameter(
            torch.log(torch.arange(1., N + 1)).repeat(d, 1))
        self.log_dt = nn.Parameter(  # Log-uniform in [dt_min, dt_max]
            torch.rand(d, 1) * math.log(dt_max / dt_min) + math.log(dt_min))
        self.C = nn.Parameter(torch.randn(d, N) / math.sqrt(N))
        self.D = nn.Parameter(torch.ones(d))

    def discretize(self):
        """Zero-order hold with B = 1: decays a_bar and input weights b_bar."""
        rate = -torch.exp(self.log_neg_rate)  # (d, N)
        dt_rate = torch.exp(self.log_dt) * rate
        return torch.exp(dt_rate), torch.expm1(dt_rate) / rate
```

```{.python .input #ssm-the-s4d-layer-1}
%%tab jax
class S4D(nnx.Module):  #@save
    """A diagonal state space layer: N states per channel, fixed dynamics."""
    def __init__(self, num_hiddens, num_states=16, dt_min=1e-3, dt_max=1e-1,
                 *, rngs):
        d, N = num_hiddens, num_states
        # lambda_n = -n for n = 1..N, stored as log(-lambda) to stay negative
        self.log_neg_rate = nnx.Param(
            jnp.tile(jnp.log(jnp.arange(1., N + 1)), (d, 1)))
        self.log_dt = nnx.Param(  # Log-uniform in [dt_min, dt_max]
            rngs.params.uniform((d, 1)) * math.log(dt_max / dt_min)
            + math.log(dt_min))
        self.C = nnx.Param(rngs.params.normal((d, N)) / math.sqrt(N))
        self.D = nnx.Param(jnp.ones(d))

    def discretize(self):
        """Zero-order hold with B = 1: decays a_bar and input weights b_bar."""
        rate = -jnp.exp(self.log_neg_rate[...])  # (d, N)
        dt_rate = jnp.exp(self.log_dt[...]) * rate
        return jnp.exp(dt_rate), jnp.expm1(dt_rate) / rate
```

训练时，前向传播（forward pass）为每个通道形成长度 $T$ 的核 :eqref:`eq_ssm_kernel`，再经由补零到长度 $2T$ 的 FFT 做因果卷积，以免发生循环卷绕（circular wrap-around）。

```{.python .input #ssm-the-s4d-layer-2}
%%tab pytorch
@d2l.add_to_class(S4D)  #@save
def forward(self, X):  # X: (batch_size, num_steps, d)
    T = X.shape[1]
    a_bar, b_bar = self.discretize()
    # All powers a_bar^k for k < T: d * N * T numbers held in memory
    powers = a_bar.unsqueeze(-1) ** torch.arange(T, device=X.device)
    K = ((self.C * b_bar).unsqueeze(-1) * powers).sum(1)  # Kernel, (d, T)
    Y = torch.fft.irfft(torch.fft.rfft(X, n=2 * T, dim=1) *
                        torch.fft.rfft(K.T, n=2 * T, dim=0), n=2 * T, dim=1)
    return Y[:, :T] + self.D * X
```

```{.python .input #ssm-the-s4d-layer-2}
%%tab jax
@d2l.add_to_class(S4D)  #@save
def __call__(self, X):  # X: (batch_size, num_steps, d)
    T = X.shape[1]
    a_bar, b_bar = self.discretize()
    # All powers a_bar^k for k < T: d * N * T numbers held in memory
    powers = a_bar[..., None] ** jnp.arange(T)
    K = ((self.C[...] * b_bar)[..., None] * powers).sum(1)  # Kernel, (d, T)
    Y = jnp.fft.irfft(jnp.fft.rfft(X, n=2 * T, axis=1) *
                      jnp.fft.rfft(K.T, n=2 * T, axis=0), n=2 * T, axis=1)
    return Y[:, :T] + self.D[...] * X
```

自回归生成时，`step` 以 $O(dN)$ 的时间和常数内存，把 $d \times N$ 的循环状态向前推进一个词元。

```{.python .input #ssm-the-s4d-layer-3}
%%tab pytorch
@d2l.add_to_class(S4D)  #@save
def step(self, x, h):
    """One step: x is (batch_size, d); the state h is (batch_size, d, N)."""
    a_bar, b_bar = self.discretize()
    h = a_bar * h + b_bar * x.unsqueeze(-1)
    return (h * self.C).sum(-1) + self.D * x, h
```

```{.python .input #ssm-the-s4d-layer-3}
%%tab jax
@d2l.add_to_class(S4D)  #@save
def step(self, x, h):
    """One step: x is (batch_size, d); the state h is (batch_size, d, N)."""
    a_bar, b_bar = self.discretize()
    h = a_bar * h + b_bar * x[..., None]
    return (h * self.C[...]).sum(-1) + self.D[...] * x, h
```

让我们核对：FFT 卷积、并行的 `linear_scan`，以及顺序的 `step` 求值，三者在单精度浮点的容差内一致。

```{.python .input #ssm-the-s4d-layer-4}
%%tab pytorch
layer = S4D(8, num_states=4)
X = torch.randn(2, 50, 8)  # (batch_size, num_steps, d)
with torch.no_grad():
    a_bar, b_bar = layer.discretize()
    H = d2l.linear_scan(a_bar, b_bar * X.unsqueeze(-1))  # (batch, T, d, N)
    Y_scan = (H * layer.C).sum(-1) + layer.D * X
    h, Y_step = torch.zeros(2, 8, 4), []
    for x in X.unbind(1):
        y, h = layer.step(x, h)
        Y_step.append(y)
    Y_conv = layer(X)
Y_step = torch.stack(Y_step, 1)
print(f'convolution vs scan: {(Y_conv - Y_scan).abs().max():.1e}, '
      f'convolution vs steps: {(Y_conv - Y_step).abs().max():.1e}')
```

```{.python .input #ssm-the-s4d-layer-4}
%%tab jax
layer = S4D(8, num_states=4, rngs=nnx.Rngs(0))
X = jax.random.normal(jax.random.key(1), (2, 50, 8))  # (batch, T, d)
a_bar, b_bar = layer.discretize()
H = d2l.linear_scan(a_bar, b_bar * X[..., None])  # (batch, T, d, N)
Y_scan = (H * layer.C[...]).sum(-1) + layer.D[...] * X
h, Y_step = jnp.zeros((2, 8, 4)), []
for x in jnp.unstack(X, axis=1):
    y, h = layer.step(x, h)
    Y_step.append(y)
Y_conv = layer(X)
Y_step = jnp.stack(Y_step, 1)
print(f'convolution vs scan: {jnp.abs(Y_conv - Y_scan).max():.1e}, '
      f'convolution vs steps: {jnp.abs(Y_conv - Y_step).max():.1e}')
```

三种看法相符到 $\sim 10^{-7}$。注意，对 LTI 层来说，FFT 卷积不必在整个批量（batch）上把四维的中间状态张量（tensor）$(B, T, d, N)$ 具体摆出来，只需要核的那些 $(d, N, T)$ 次幂。

### 长程回忆（Long-Range Recall）

为了检验是不是初始的时间尺度在支配长程记忆，我们回到 :numref:`sec_lstm` 的延迟回忆基准，延迟取 $T = 100$ 和 $T = 1{,}000$ 步，并使用相同的空白填充（`blank_fillers=True`），让这个任务检验的是纯粹能保留多久，而不是基于内容的过滤（:numref:`sec_mamba`）。

我们比较四种配置，把层和它的初始时间尺度交叉起来（:numref:`fig_ssm-recall-design`）：

1. **默认的 minGRU**，它的门从 $1/2$ 附近起步；
2. **默认的 `S4D`**（$d = 64$，$N = 16$，$\Delta \in [0.001, 0.1]$，半衰期最长到 693 步）；
3. **`S4D, short timescales`**，用 $\Delta \in [0.1, 1.0]$ 初始化，于是没有任何一条初始半衰期超过 7 步；
4. **`minGRU, S4D timescales`**，它的更新门偏置由 `init_timescales` 来初始化，使得 $\sigma(b) = e^{-\Delta}$，其中 $\Delta \in [0.001, 0.1]$（$b = -\log(e^\Delta - 1)$），与每个 S4D 通道里最慢的那个状态对齐。

![长程回忆实验的四种配置：两种层（minGRU 与 S4D），各自配上短的和长的初始时间尺度。每一格给出初始化时最慢的半衰期，以及这个最慢的状态在 1,000 步延迟之后仍然持有的存储值所占的比例。若是时间尺度决定结果，各列就会不同；若是层决定结果，各行就会不同。](../img/mdl-modernrnn-recall-grid.svg)
:label:`fig_ssm-recall-design`

```{.python .input #ssm-long-range-recall-1}
%%tab pytorch
def init_timescales(layer, dt_min=1e-3, dt_max=1e-1):  #@save
    """Start a minGRU's gates at the decays exp(-dt) of S4D."""
    dt = dt_min * (dt_max / dt_min) ** torch.rand(layer.W_z.bias.shape)
    with torch.no_grad():  # sigmoid(b) = exp(-dt)
        layer.W_z.bias.copy_(-torch.log(torch.expm1(dt)))
    return layer
```

```{.python .input #ssm-long-range-recall-1}
%%tab jax
def init_timescales(layer, dt_min=1e-3, dt_max=1e-1, *, rngs):  #@save
    """Start a minGRU's gates at the decays exp(-dt) of S4D."""
    dt = dt_min * (dt_max / dt_min) ** rngs.params.uniform(
        layer.W_z.bias.shape)
    layer.W_z.bias[...] = -jnp.log(jnp.expm1(dt))  # sigmoid(b) = exp(-dt)
    return layer
```

我们用 `d2l.train_delayed_recall` 把每个模型训练两个随机种子（seed）（Adam，学习率（learning rate）$3 \times 10^{-3}$，共 1,500 步），并打印两种 S4D 变体在训练之后最慢的半衰期 $\ln 2 / \min_{d,n}(\Delta|\lambda_n|)$。

```{.python .input #ssm-long-range-recall-2}
%%tab pytorch
# (layer, embedding width): S4D keeps its width; the minGRUs map 32 to 64
layers = {
    'minGRU': lambda: (d2l.MinGRU(32, 64), 32),
    'S4D': lambda: (S4D(64), 64),
    'S4D, short timescales': lambda: (S4D(64, dt_min=0.1, dt_max=1.0), 64),
    'minGRU, S4D timescales': lambda: (
        init_timescales(d2l.MinGRU(32, 64)), 32)}

def recall(make_layer, T):
    """Train a fresh model at delay T; return its test accuracy and layer."""
    layer, num_inputs = make_layer()
    model = d2l.RecallModel(layer, 64, num_inputs=num_inputs)
    return d2l.train_delayed_recall(model, T, blank_fillers=True), layer

def slowest_half_life(layer):  # ln 2 / min(dt |lambda|), in steps
    rates = torch.exp(layer.log_dt + layer.log_neg_rate).detach()
    return math.log(2) / rates.min().item()

runs = {name: {T: [recall(make_layer, T) for _ in range(2)]  # Two runs each
               for T in [100, 1000]} for name, make_layer in layers.items()}
print(f"{'accuracy':23s} {'T=100':^11s}  {'T=1000':^11s}")
for name, by_T in runs.items():
    print(f'{name:23s}', '  '.join(' '.join(f'{acc:5.2f}' for acc, _ in r)
                                   for r in by_T.values()))
print('slowest half-life after training, in steps')
for name in ['S4D', 'S4D, short timescales']:
    print(f'{name:23s}', '  '.join(' '.join(
        f'{slowest_half_life(layer):5.0f}' for _, layer in r)
        for r in runs[name].values()))
```

```{.python .input #ssm-long-range-recall-2}
%%tab jax
# (layer, embedding width): S4D keeps its width; the minGRUs map 32 to 64
layers = {
    'minGRU': lambda rngs: (d2l.MinGRU(32, 64, rngs=rngs), 32),
    'S4D': lambda rngs: (S4D(64, rngs=rngs), 64),
    'S4D, short timescales': lambda rngs: (
        S4D(64, dt_min=0.1, dt_max=1.0, rngs=rngs), 64),
    'minGRU, S4D timescales': lambda rngs: (init_timescales(
        d2l.MinGRU(32, 64, rngs=rngs), rngs=rngs), 32)}

def recall(make_layer, T):
    """Train a fresh model at delay T; return its test accuracy and layer."""
    rngs = nnx.Rngs(d2l.get_key())
    layer, num_inputs = make_layer(rngs)
    model = d2l.RecallModel(layer, 64, num_inputs=num_inputs, rngs=rngs)
    return d2l.train_delayed_recall(model, T, blank_fillers=True), layer

def slowest_half_life(layer):  # ln 2 / min(dt |lambda|), in steps
    rates = jnp.exp(layer.log_dt[...] + layer.log_neg_rate[...])
    return math.log(2) / rates.min().item()

runs = {name: {T: [recall(make_layer, T) for _ in range(2)]  # Two runs each
               for T in [100, 1000]} for name, make_layer in layers.items()}
print(f"{'accuracy':23s} {'T=100':^11s}  {'T=1000':^11s}")
for name, by_T in runs.items():
    print(f'{name:23s}', '  '.join(' '.join(f'{acc:5.2f}' for acc, _ in r)
                                   for r in by_T.values()))
print('slowest half-life after training, in steps')
for name in ['S4D', 'S4D, short timescales']:
    print(f'{name:23s}', '  '.join(' '.join(
        f'{slowest_half_life(layer):5.0f}' for _, layer in r)
        for r in runs[name].values()))
```

结果跟着初始时间尺度走，而不是跟着层的类别：在 $T = 1{,}000$ 时，`S4D` 和 `minGRU, S4D timescales` 在每一次运行里都达到 100% 的准确率（accuracy），而默认的 minGRU 和 `S4D, short timescales` 则停在随机水平（chance）（$0.12$）。要注意 `S4D, short timescales` 为什么在 $T = 100$ 时仍然成功：尽管它最慢的初始半衰期只有 7 步，99 步上的衰减是 $e^{-0.1 \times 99} \approx 5 \times 10^{-5}$，仍高于 float32 的精度，并给 Adam 留下足够的梯度信号，把最慢的半衰期拉到 100–200 步。可是到了 999 步，$e^{-100} \approx 10^{-44}$ 已经掉到机器精度以下，最慢的半衰期就冻在 7 步附近。

可是时不变的动力学有一个根本的盲区：滞后为 $k$ 的每一个词元都得到完全相同的权重 $K_k$，不论那个词元是关键符号，还是没有信息的填充（filler）。在 :numref:`sec_mamba` 里，我们把 S4D 的多时间尺度状态组与依赖于输入的选择（selection）合在一起，让每个词元自己挑选步长 $\Delta_t$。

## 小结

把速率 $\lambda_n < 0$ 的连续时间对角状态空间模型 $\mathbf{h}'(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t)$，在步长 $\Delta$ 下按零阶保持离散化，就得到衰减为 $\bar{a}_n = e^{\Delta\lambda_n}$、半衰期为 $\ln 2 / (\Delta|\lambda_n|)$ 的线性循环。取 $\lambda_n = -n$，并把 $\Delta$ 在 $[0.001, 0.1]$ 上对数均匀地抽取，`S4D` 的每个通道就备有 $N$ 个指数衰减的状态，半衰期从不到 1 步一直覆盖到将近 700 步。因为它的参数（parameter）是时不变的，`S4D` 在推理（inference）时可以等价地当成 $O(1)$ 状态的循环来求值，训练时则可以当成经由 FFT 的因果卷积来求值。在 1,000 步的延迟回忆上，从长时尺度的衰减起步（无论放在 `S4D` 里，还是挪到 minGRU 的门偏置上）才是让学习成为可能的决定因素；不过，固定下来的动力学仍然不能有选择地忽略无关的输入。

## 练习

1. [code] **离散化规则。** 零阶保持只是把 :eqref:`eq_ssm_scalar`
   变成循环的若干办法之一。前向欧拉（forward Euler）规则取
   $\bar{a} = 1 + \Delta\lambda$，后向欧拉规则取
   $\bar{a} = 1/(1 - \Delta\lambda)$，双线性（bilinear）规则取 $\bar{a} = (1 +
   \Delta\lambda/2)/(1 - \Delta\lambda/2)$
   （:numref:`sec_mdl-stiffness-implicit` 把两种欧拉规则当作
   微分方程的求解器来研究）。
    1. 对每一种规则，找出那些步长 $\Delta$，使得每一个
       $\lambda < 0$ 都给出 $|\bar{a}| < 1$。哪一种规则会把一个稳定的
       连续系统变成不稳定的？
    1. 证明 $\lambda = -1$ 时，后向欧拉给出更新 $h_t =
       z h_{t-1} + (1 - z) x_t$，其中 $z = \sigma(-\log\Delta)$，
       也就是 GRU 的那种混合：它的更新门把步长的负对数当作
       自己的预激活（pre-activation）。
    1. 对 $\lambda = -1$ 和 $\Delta \in \{0.1, 1, 3\}$，模拟每种规则对
       单位阶跃输入的响应，并与精确解 $1 - e^{-t}$ 比较。

1. [code] **延迟与核。** 用 `fit_kernel` 研究 $N$ 条实指数能够表示哪些记忆。
    1. 用 $N = 16$ 个状态和 $\Delta = 0.05$，拟合延迟为 5、20 和 50 的
       单位尖峰。误差怎样随延迟变化？把你的答案与最慢、最快那个状态的
       半衰期联系起来。
    1. 对介于 0.01 和 0.2 之间的步长 $\Delta$，拟合延迟 20 处的尖峰。
       哪个 $\Delta$ 拟合得最好？若一个训练好的 S4D 需要某个通道记住
       一段特定的长度，这对它应当如何设置步长说明了什么？
    1. 改从零出发、用梯度下降拟合 $\mathbf{c}$（Adam，几千步），
       而不是最小二乘。对隆起、对尖峰，你能离最小二乘的误差多近？
       最小二乘拟合里的权重预示了什么？

1. [code] **复速率。** 速率为复数 $\lambda =
   -\alpha + i\omega$、且 $\alpha > 0$ 的状态，一边衰减一边旋转。
    1. 证明零阶保持给出 $\bar{a} = e^{-\alpha\Delta}
       e^{i\omega\Delta}$，并且速率、输入权重和读出权重都互为共轭的
       两个状态，贡献一个实的核 $K_k = r\,
       e^{-\alpha\Delta k} \cos(\omega\Delta k + \varphi)$，其中某个 $r \ge 0$、
       某个 $\varphi$。这样一对有多少个实参数，一对实状态又有多少个？
    1. 这样的对能够表示哪些实速率表示不了的核？想一想以固定周期重复的输入。
    1. 把 `fit_kernel` 改成使用复速率 $\lambda_m = -1/2 + i\pi
       m$（$m = 0, \ldots, N-1$，即 :citet:`Gu.Gupta.Goel.Re.2022` 的
       S4D-Lin 初始化），并拟合核的实部。对延迟 20 的尖峰，把误差和权重的
       大小与实速率的拟合相比较，并解释其中的差别。

1. [code] **用 FFT 做卷积。** `S4D` 的前向传播在做 FFT 之前，
   把序列和核都补到长度 $2T$。
    1. 去掉这段补零，让 FFT 的长度就是 $T$，再与 `step` 的输出比较。
       哪些输出是错的，它们上面被加上了什么？
    1. 要得到精确的因果卷积，最短的补零长度是多少？为什么实现里常常
       把它向上取整到二的幂？

[讨论](https://d2l.discourse.group/t/36781)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §12.4]{.kicker}

结构化状态空间模型（S4D）（Structured State Space Models (S4D)）<br>**连续时间动力学 · 零阶保持离散化 · 常微分方程–循环–卷积三位一体 · 多时间尺度初始化**
:::
:::

::: {.slide title="为什么多时间尺度的记忆需要有结构的衰减（Why Multi-Timescale Memory Needs Structured Decays）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **三个数量级：** 语言跨越 10 个词元的句法（syntax）、200 个词元的段落话题，以及 1,000 个词元以上才消散的实体。
- **零偏置的下溢：** 门取 $\sigma(0) = 0.5$ 时，会把一路 1,000 步的信号衰减成 `float32` 里的 $2^{-1000} = 0$。
- **有结构的状态组：** 连续时间的状态空间模型给每个通道 $N$ 个衰减率 $\lambda_n = -n$，再用一个对数均匀的步长 $\Delta$ 去缩放。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-timescale-hierarchy
:::
:::
:::

::: {.slide title="连续时间的线性状态空间模型（常微分方程看法）（Continuous-Time Linear State Space Models (ODE View)）"}
[连续时间动力学]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{h}'(t) = \mathbf{A}\,\mathbf{h}(t) + \mathbf{B}\,x(t), \qquad y(t) = \mathbf{C}\,\mathbf{h}(t) + D\,x(t)$$

- **指数稳定性：** 负实部 $\textrm{Re}(\lambda_n) < 0$ 保证齐次解（homogeneous solution）$e^{\lambda_n t}$ 平滑地衰减，不会爆炸。
- **四个算子：** 写入向量 $\mathbf{B}$、状态演化矩阵 $\mathbf{A} \in \mathbb{C}^{N \times N}$、读出 $\mathbf{C}$，以及跳跃项 $D$。
:::

::: {.col .fig}
@fig:ch12-mrnn-continuous-ssm-block
:::
:::
:::

::: {.slide title="对角的状态矩阵：每个通道 N 个泄漏积分器（Diagonal State Matrices: N Leaky Integrators/Channel）"}
[对角结构]{.kicker}

::: {.cols .vc}
::: {.col}
$$h_n'(t) = \lambda_n\, h_n(t) + b_n\, x(t), \quad y(t) = \sum_{n=1}^{N} c_n\, h_n(t) + D\, x(t)$$

- **解耦的 $O(N)$ 状态组：** 对角的 $\mathbf{A} = \textrm{diag}(\lambda_1, \ldots, \lambda_N)$ 把一个 $O(N^2)$ 的矩阵常微分方程，变成每个通道上 $N$ 个并行的标量泄漏积分器（leaky integrator），总状态为 $d \times N$。
- **实对角与复对角：** 实速率 $\lambda_n = -e^{\theta_n}$ 给出光滑的衰减窗口；复速率再添上振荡。
:::

::: {.col .fig}
@fig:ch12-mrnn-diagonal-ode-bank
:::
:::
:::

::: {.slide title="经由零阶保持的精确离散化（Exact Discretization via Zero-Order Hold (ZOH)）"}
[从连续到离散]{.kicker}

::: {.cols .vc}
::: {.col}
$$h_t = \bar{a}\, h_{t-1} + \bar{b}\, x_t, \quad \bar{a} = e^{\Delta\lambda}, \quad \bar{b} = \frac{e^{\Delta\lambda} - 1}{\lambda}$$

- **零阶保持：** 在 $((t-1)\Delta, t\Delta]$ 上把 $x(\tau) \equiv x_t$ 保持为常数，线性常微分方程就有闭式（closed form）的积分。
- **数值稳定性（numerical stability）：** 用 `expm1(dt * rate) / rate` 来计算 $\bar{b}$，以免 $\Delta|\lambda| \ll 1$ 时发生抵消。
:::

::: {.col .fig}
@fig:ch12-mrnn-zoh-step-hold
:::
:::
:::

::: {.slide title="步长 Δ 充当时间尺度的伸缩门（The Step Size Δ Acts as a Timescale Dilation Gate）"}
[步长与更新门]{.kicker}

::: {.cols .vc}
::: {.col}
$$h_t = e^{-\Delta}\, h_{t-1} + (1 - e^{-\Delta})\, x_t, \qquad \tau_{1/2} = \frac{\ln 2}{\Delta|\lambda|}$$

- **精确的凸组合（$\lambda = -1$）：** 离散后的 ZOH 与 GRU、minGRU 的更新一致，保留门为 $\bar{a} = e^{-\Delta}$。
- **时间尺度的反比：** 把 $\Delta$ 从 $1.0$ 缩小到 $0.001$，离散记忆的半衰期就从 $0.7$ 步拉长到 $693$ 步。
:::

::: {.col .fig}
@fig:ch12-mrnn-delta-dilation-table
:::
:::
:::

::: {.slide title="分解开的半衰期与 S4D 的初始化带（Factored Half-Lives and the S4D Initialization Band）"}
[多时间尺度初始化]{.kicker}

::: {.cols .vc}
::: {.col}
- **分解开的半衰期：** $\lambda_n < 0$ 且通道步长 $\Delta_c > 0$ 时，状态 $(c, n)$ 的半衰期为
  $$\tau_{1/2}(c, n) = \frac{\ln 2}{\Delta_c\, |\lambda_n|}$$
- **实 S4D 的初始化：** 对 $n = 1, \ldots, 16$ 取 $\lambda_n = -n$（HiPPO 的 Legendre 矩阵的对角线，Gu 等人，2020），并把 $\Delta_c$ 在 $[0.001, 0.1]$ 上对数均匀地抽取。
- **第 0 步的谱：** 初始半衰期从 $\ln 2 / (0.1 \times 16) = \mathbf{0.43\text{ 步}}$ 覆盖到 $\ln 2 / (0.001 \times 1) = \mathbf{693\text{ 步}}$。
:::

::: {.col .fig}
![](../img/mdl-modernrnn-discretization.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="时不变状态空间模型的卷积看法（The Convolutional View of Time-Invariant SSMs）"}
[线性时不变的对偶]{.kicker}

::: {.cols .vc}
::: {.col}
$$y_t = \sum_{k=0}^{t-1} K_k\, x_{t-k} + D\, x_t, \qquad K_k = \sum_{n=1}^{N} c_n\, \bar{a}_n^k\, \bar{b}_n$$

- **冲激滤波器：** $(\bar{a}_n, \bar{b}_n, c_n)$ 时不变时，把循环展开就得到一个长度为 $T$ 的因果滤波器（filter）$\mathbf{K}$。
- **$O(T \log T)$ 的 FFT 训练：** 把 $\mathbf{X}$ 和 $\mathbf{K}$ 补零到长度 $2T$，就经由 `rfft` / `irfft` 并行求出全部 $T$ 个输出。
:::

::: {.col .fig}
@fig:ch12-mrnn-fft-conv-pipeline
:::
:::
:::

::: {.slide title="一个系统，三种看法：常微分方程、循环、卷积（One System, Three Views: ODE, Recurrence, Convolution）"}
[状态空间模型的三位一体]{.kicker}

![](../img/mdl-modernrnn-ssm-views.svg){.nostretch width=82%}

| 表示 | 数学形式 | 在深度学习中的主要角色 |
| :--- | :--- | :--- |
| **1. 连续时间常微分方程** | $\mathbf{h}'(t) = \mathbf{A}\mathbf{h}(t) + \mathbf{B}x(t)$ | 有依据的多时间尺度初始化（$\lambda_n, \Delta$），以及分辨率不变性（resolution invariance） |
| **2. 离散循环** | $\mathbf{h}_t = \bar{\mathbf{a}} \odot \mathbf{h}_{t-1} + \bar{\mathbf{b}} x_t$ | 自回归生成词元又快、状态又是 $O(1)$、工作量又是 $O(dN)$（`step`） |
| **3. 因果卷积** | $y = \mathbf{K} * x + D x$ | 补零到长度 $2T$ 的 FFT，以 $O(Td\log T)$ 完成线性时不变层的并行训练 |
:::

::: {.slide title="N 条实指数能够逼近什么、不能逼近什么（What N Real Exponentials Can and Cannot Approximate）"}
[核的表达能力与条件]{.kicker}

$N$ 条单调的实指数之和 $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$（$\lambda_n = -n$，$\Delta = 0.05$），能否在滞后 $k = 20$ 处形成峰值，从而读到过去的一个词元？我们用最小二乘把 $\mathbf{c} \in \mathbb{R}^N$ 拟合到一根尖锐的滞后 20 **尖峰**，以及一个光滑的滞后 20 **高斯隆起**：

@!ssm-what-the-continuous-time-view-adds

::: {.d2l-note .warn}
**看 `bump |c|`（$\mathbf{8 \times 10^{10}}$）：** $N = 16$ 条实指数虽然能在最小二乘意义下拟合滞后 20 的隆起（误差 $0.03$），但为此需要量级约 $10^{11}$、正负交替、要抵消到小数点后 10 位的读出权重。
:::
:::

::: {.slide title="陷阱：实指数基的病态（Pitfall: Ill-Conditioning of Real Exponential Bases）"}
[为什么实值状态空间模型只做窗口平均]{.kicker}

::: {.cols .vc}
::: {.col}
- **范德蒙德（Vandermonde）病态：** 实模态 $e^{-n\Delta k}$ 单调衰减；要在 $k^*=20$ 处形成一个延迟的隆起，就得把几乎共线（colinear）的曲线相减，而且 $\|\mathbf{c}\|_\infty \sim 10^{11}$。
- **共轭复速率（`S4D-Lin`）：** 加上虚部 $\lambda_m = -1/2 \pm i\pi m$，就得到正交的阻尼余弦（damped cosine）$e^{-\Delta k/2}\cos(\omega_m \Delta k)$，用 $O(1)$ 的权重便能拟合延迟的尖峰。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-real-vs-complex-basis
:::
:::
:::

::: {.slide title="实现 S4D：离散化、FFT 与 step（Implementing S4D: Discretization, FFT, and Step）"}
[S4D 的代码架构]{.kicker}

`S4D` 把 `log_neg_rate`（$\lambda_n = -e^{\theta_n} < 0$）和 `log_dt`（$\Delta = e^\phi > 0$）参数化，把 $\mathbf{B} = \mathbf{1}$ 固定（因为进入 $K_k$ 的只有 $b_n c_n$），并同时支持 FFT 训练和 $O(1)$ 状态的生成：

@-ssm-the-s4d-layer-2

- **线性时不变训练时的内存优势：** FFT 这条路每个批量只形成一次 $(d, N, T)$ 的幂张量，而不必沿序列把四维的 $(B, T, d, N)$ 状态具体摆出来。
:::

::: {.slide title="卷积、扫描与 step 在数值上等价（Numerical Equivalence of Convolution, Scan, and Step）"}
[S4D 层已核对]{.kicker}

我们的 `S4D` 模块保存 `log_neg_rate`（$\lambda_n = -e^{\theta_n} < 0$）、`log_dt`（$\Delta = e^{\phi} > 0$）、读出 `C` 和跳跃 `D`（$\mathbf{B}$ 固定为 $\mathbf{1}$，因为进入 $K_k$ 的只有 $b_n c_n$）。在 $T = 50$ 上比较 FFT 的 `forward`、`linear_scan` 和逐词元的 `step`：

@!ssm-the-s4d-layer-4

::: {.d2l-note .rule}
三种求值算法算出的是同一个数学函数，差别只在 `float32` 的舍入（$\sim 10^{-7}$）。
:::
:::

::: {.slide title="在回忆任务上把时间尺度和架构拆开（Disentangling Timescales from Architecture on Recall）"}
[有对照的消融设计]{.kicker}

::: {.cols .vc}
::: {.col}
- **$2\times 2$ 的实验矩阵：** 把架构（$N=1$ 的 minGRU 对 $N=16$ 的 `S4D`）与初始半衰期的谱（$\le 7$ 步对 $693$ 步）交叉，做在延迟回忆上（$T \in \{100, 1{,}000\}$）。
- **把 S4D 的时间尺度挪到门上：** 取 $b_c = -\log(e^{\Delta_c} - 1)$，就让 minGRU 的初始门 $\sigma(b_c) = e^{-\Delta_c}$ 与 S4D 的对数均匀视界（horizon）对齐。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-recall-2x2-grid
:::
:::
:::

::: {.slide title="1,000 步的延迟回忆：起决定作用的是初始时间尺度（1,000-Step Delayed Recall: Initial Timescales Decide）"}
[长程回忆的结果]{.kicker}

测试准确率（随机水平 $= 0.125$）以及训练之后最慢的半衰期（$\ln 2 / \min(\Delta|\lambda_n|)$），两个随机种子，$T = 100$ 与 $T = 1{,}000$：

@!ssm-long-range-recall-2

::: {.d2l-note .rule}
**对照互换了位置：** 在 $T = 1{,}000$ 时，用 S4D 的时间尺度初始化的 minGRU 达到 **$1.00$ 的准确率**，而用短时间尺度（$\le 7$ 步）初始化的 `S4D` 掉到 **$0.12$（随机水平）**。
:::
:::

::: {.slide title="为什么 7 步的初始半衰期在 100 步成功、在 1000 步不行（Why 7-Step Initial Half-Lives Succeed at 100, Not 1000）"}
[浮点梯度的视界]{.kicker}

仔细看输出表最下面几行（`slowest half-life after training`）：

- **在 $T = 100$（`S4D, short timescales` 成功）：** 最慢的初始速率为 $\Delta|\lambda_1| = 0.1$ 时，初始信号在 $99$ 个填充步上的衰减是 $e^{-0.1 \times 99} = e^{-9.9} \approx \mathbf{5 \times 10^{-5}}$。因为 $5 \times 10^{-5}$ 远高于 `float32` 的精度（$\sim 10^{-7}$），Adam 收到的梯度不是零，并把最慢的半衰期从 **$7$ 步**拉到大约 **$100$–$200$ 步**。
- **在 $T = 1{,}000$（`S4D, short timescales` 冻住）：** 越过 $999$ 步，初始衰减是 $e^{-0.1 \times 999} \approx \mathbf{4 \times 10^{-44}}$——`float32` 的梯度累加完全下溢，于是最慢的半衰期冻在 **$7$ 步**。
:::

::: {.slide title="线性时不变模型的盲区：对内容视而不见（The Blind Spot of LTI Models: Content Blindness）"}
[从线性时不变到选择性]{.kicker}

为什么在 $1{,}000$ 步的 S4D 回忆测试里，我们用的是*完全相同的空白填充*（`blank_fillers=True`）？

- **固定的滞后权重：** 在时不变卷积 $y_t = \sum_{k=0}^{t-1} K_k x_{t-k} + D x_t$ 里，权重 $K_k$ **只依赖于距离 $k$**，从不依赖于词元 $x_{t-k}$ 本身。
- **既不能忽略嘈杂的填充，也不能应付变化的滞后：** 如果显著词元出现在不可预测的位置上，周围又是各种各样的填充词元，任何一个固定的滤波器 $K_k$ 都会用固定的权重把目标词元和填充噪声混在一起。

::: {.d2l-note}
**接下来（§{sec_mamba} 选择性状态空间模型）：** 让步长 $\boldsymbol{\Delta}_t$、写入向量 $\mathbf{B}_t$ 和读向量（read vector）$\mathbf{C}_t$ 都成为输入词元 $\mathbf{x}_t$ 的函数——把 S4D 的多时间尺度状态组，与 minGRU 基于内容的门控合在一起。
:::
:::

::: {.slide title="概念检查：零阶保持离散化与 FFT 补零（Concept Check: ZOH Discretization and FFT Padding）"}
[检验理解]{.kicker}

用这三个问题检验你对连续时间状态空间模型的掌握：

1. 一个连续时间状态的速率为 $\lambda = -2$，怎样的步长 $\Delta$ 能在零阶保持下给出 $500$ 个词元步的离散半衰期？
2. 为什么 `S4D.forward` 在调用 `rfft` 和 `irfft` 之前，要把输入序列 $\mathbf{X}$ 和核 $\mathbf{K}$ 都从长度 $T$ 补到长度 $2T$？
3. 怎样把 S4D 的初始衰减谱 $\bar{a} = e^{-\Delta}$（$\Delta \in [0.001, 0.1]$）搬到一个标准 sigmoid 门 $\sigma(b)$ 的更新门偏置 $b$ 上？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $\tau_{1/2} = \ln 2 / (\Delta|\lambda|) = 500 \implies \Delta = \ln 2 / (2 \times 500) \approx \mathbf{0.000693}$。
2. 离散傅里叶变换频域里的乘法计算的是周期为 $N_{\text{FFT}}$ 的**循环卷积（circular convolution）**；若不至少补零到 $2T - 1$（向上取整为 $2T$），$t \approx T$ 附近的靠后词元就会卷回来，污染 $t \approx 0$ 附近的早期输出（因果性就被破坏了）。
3. 解 $\sigma(b) = 1/(1 + e^{-b}) = e^{-\Delta} \implies e^{-b} = e^\Delta - 1 \implies \mathbf{b = -\log(e^\Delta - 1)}$（用 `-log(expm1(dt))` 来算）。
:::
:::

::: {.slide title="小结：结构化状态空间模型（S4D）（Summary: Structured State Space Models (S4D)）"}
[要点]{.kicker}

| 概念 / 部件 | 数学形式 | 实践与系统中的角色 |
| :--- | :--- | :--- |
| **对角的常微分方程组** | $h_n'(t) = \lambda_n h_n(t) + x(t)$，$\lambda_n = -e^{\theta_n} < 0$ | 每个通道 $N$ 个独立速率；状态与每步工作量都是 $O(dN)$ |
| **零阶保持（ZOH）** | $\bar{a}_n = e^{\Delta \lambda_n}$，$\bar{b}_n = (e^{\Delta \lambda_n} - 1)/\lambda_n$ | 对步长 $\Delta$ 上分段为常数的输入，给出精确的离散循环 |
| **分解开的半衰期** | $\tau_{1/2} = \ln 2 / (\Delta|\lambda_n|)$ | 速率 $\lambda_n = -n$ 把各个状态分开；$\Delta \in [10^{-3}, 10^{-1}]$ 把半衰期缩放到 $693$ 步 |
| **卷积对偶** | $K_k = \sum_{n=1}^N c_n \bar{a}_n^k \bar{b}_n$，$y = \mathbf{K} * x + D x$ | 补零到长度 $2T$ 的 FFT，以 $O(Td\log T)$ 完成线性时不变的训练 |
| **实速率与复速率** | $\lambda_n \in \mathbb{R}_-$ 对 $\lambda_n = -\alpha + i\omega$ | 实速率形成光滑的窗口平均；复速率能拟合尖锐的延迟尖峰 |
| **线性时不变的局限** | 固定的滞后权重 $K_k$ 与 $x_{t-k}$ 无关 | 解得了 $1{,}000$ 步的固定滞后回忆，但目标位置一变就失败（§{sec_mamba}） |
:::
