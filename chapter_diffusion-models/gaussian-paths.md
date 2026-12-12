# 高斯路径：扩散与流匹配（Gaussian Paths: Diffusion and Flow Matching）
:label:`sec_diffusion-gaussian-paths`

正如 :numref:`sec_diffusion-denoising` 所示，单一噪声水平（noise level）$\sigma$ 无法同时兼顾混合（mixing）与锐利的生成：$\sigma$ 小时，Langevin 链困在自己的初始模式（mode）里；$\sigma$ 大时，链能跨过模式混合，采到的却是严重模糊的密度（density）。办法是沿一条连续的*高斯路径*（Gaussian path）$\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$，把 $t = 0$ 的数据分布接到 $t = 1$ 的单位高斯，再从高噪声走到零噪声。

去噪扩散概率模型（denoising diffusion probabilistic models, DDPM） :cite:`ho2020denoising`、基于得分（score）的模型 :cite:`song2019generative,song2021score`，以及流匹配（flow matching） :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023`，都用最小二乘回归（least-squares regression），在各个水平 $t \in [0, 1]$ 上训练同一个时间条件（time-conditioned）网络。常见的训练目标——干净点 $\mathbf{x}_0$、噪声 $\boldsymbol\epsilon$、得分 $\nabla \log p_t(\mathbf{x}_t)$、速度（velocity）$\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$，以及角速度（angular velocity）$\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$——每一个都是 $\mathbf{x}_t$ 与后验均值（posterior mean）$\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 的仿射（affine）函数，因此在任何一个目标上训练出的网络，就决定了其余全部。本节定义标准的高斯路径，以及它们共用的对数信噪比（log signal-to-noise ratio, log-SNR）时钟；在精确得分上核对退火 Langevin 采样（annealed Langevin sampling）；推导条件流匹配（conditional flow matching）与目标换算词典（dictionary）；再在三模式混合上，拿训练好的网络去对照精确的损失底（loss floor）。

```{.python .input #gaussian-paths-gaussian-paths-diffusion-and-flow-matching}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #gaussian-paths-gaussian-paths-diffusion-and-flow-matching}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #gaussian-paths-gaussian-paths-diffusion-and-flow-matching-1}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

## 从数据到噪声的路径（Paths from Data to Noise）

要把所有噪声水平走一遍，这些水平就得排成一行，每一档标上一个时间。

### 信号、噪声与对数信噪比（Signal, Noise and the Log-SNR）

上一节的含噪点 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$，一旦 $\sigma$ 随时间增长，就成了一条路径。这条路径让数据保持满尺度，噪声一直长到数据可以忽略。它的方差无界地增长，因此叫做*方差爆炸*（variance-exploding, VE）路径。其上的网络看到的输入随噪声变大，同一组权重既要对付尺度为一的输入，在 Song 与 Ermon 的 CIFAR-10 图像模型里还要对付大五十倍的输入。因此大多数模型在噪声增长时把数据缩小，使每个输入都靠近单位尺度。一条*高斯路径*是 $t \in [0, 1]$ 上的一对函数 $\alpha_t$ 与 $\sigma_t$，由它们定义含噪点

$$
\mathbf{x}_t = \alpha_t\, \mathbf{x}_0 + \sigma_t\, \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$
:eqlabel:`eq_diffusion-gaussian-path`

从 $(\alpha_0, \sigma_0) = (1, 0)$ 出发。与方差爆炸路径不同，常用的两条路径都结束在纯噪声，$(\alpha_1, \sigma_1) = (0, 1)$，或与之非常接近。

DDPM 的*方差保持*（variance-preserving, VP）路径 :cite:`ho2020denoising` 保持 $\alpha_t^2 + \sigma_t^2 = 1$，于是单位方差的数据仍是单位方差。速率（rate）$\beta(t) = \beta_{\min} + (\beta_{\max} - \beta_{\min})\, t$ 从 $\beta_{\min} = 0.1$ 线性增到 $\beta_{\max} = 20$，规定它忘掉数据有多快。在每一瞬间 $dt$，信号（signal）失去其方差的份额 $\beta(t)\, dt$，于是留下来的份额，是积分速率取负之后的指数：

$$
\begin{aligned}
\bar\alpha_t &:= \alpha_t^2 = \exp\Big(-\int_0^t \beta(r)\, dr\Big), \\
\log \bar\alpha_t &= -\big(0.1\, t + 9.95\, t^2\big).
\end{aligned}
$$

$0.1$ 与 $20$ 这两个数并非随意。它们是 DDPM 第一步与最后一步的方差 $10^{-4}$ 和 $0.02$，乘上它的 $1{,}000$ 步；下一小节说明这些步怎样变成一个速率。路径终点 $\bar\alpha_1 = e^{-10.05} \approx 4 \cdot 10^{-5}$，对任何用途都足够接近纯噪声。沿时间跟下去，方差保持路径上的一个点做的是 Ornstein--Uhlenbeck 过程，也就是被拉向原点的随机游走（random walk）（:numref:`sec_mdl-ornstein-uhlenbeck`），而时钟在加快：拉力与噪声的方差都按 $\beta(t)$ 缩放，终点比起点大两百倍。

流匹配与整流流（rectified flow）的*线性*路径 :cite:`Lipman.Chen.BenHamu.ea.2022,Liu.Gong.Liu.2022,Albergo.Boffi.VandenEijnden.2023` 从每个干净点到它的噪声画一条直线：

$$
\alpha_t = 1 - t, \qquad \sigma_t = t.
$$
:eqlabel:`eq_diffusion-linear-path`

它是恰好结束在噪声上的最简单路径，每个样本沿自己的直线以恒定速度行进。这份简单，使它成了本章默认模型的路径，也成了 2024 年以来许多图像生成器的路径 :cite:`Esser.Kulal.Blattmann.ea.2024`。

两条路径在不同的时刻，什么时候对一个去噪器（denoiser）说的是同一件事？去噪器能从 $\mathbf{x}_t$ 推断出什么，只取决于信号与噪声之比，度量就是*对数信噪比* $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$。要看出原因，把含噪点乘上 $c = 1/(\alpha_t + \sigma_t)$。$c\alpha_t \mathbf{x}_0 + c\sigma_t \boldsymbol\epsilon$ 的系数加起来等于一，所以结果是线性路径上、时间为 $\sigma_t/(\alpha_t + \sigma_t)$ 的一个点，信号与噪声之比相同。乘一个已知的数并不丢掉信息，因此重缩放后的点与 $\mathbf{x}_t$ 携带同样的信息。

于是，两条路径在 $\lambda$ 相等的时刻读出来，关于干净点持有同样的信息，对数信噪比就是所有路径共用的一只时钟。它从数据处的 $+\infty$ 走到纯噪声处的 $-\infty$。线性路径覆盖全程，方差保持路径停在 $\lambda = -10$ 附近。选定一条路径，也就是选定这只时钟走多快，从而决定训练（training）和采样把时间花在哪里。

`GaussianPath` 保存 $\alpha_t$ 与 $\sigma_t$，计算对数信噪比，并抽取 $\mathbf{x}_t$。它的构造函数建出方差保持路径、线性路径，以及第三条、下文才会遇到的余弦路径（cosine path）。

```{.python .input #gaussian-paths-signal-noise-and-the-log-snr-clock}
%%tab pytorch
class GaussianPath:  #@save
    """x_t = alpha(t) x0 + sigma(t) eps, data at t = 0 and noise at t = 1."""
    def __init__(self, alpha, sigma):
        self.alpha, self.sigma = alpha, sigma

    @staticmethod
    def vp(beta_min=0.1, beta_max=20.0):
        """Variance preserving, Ho et al.'s linear beta in continuous time."""
        log_abar = lambda t: -(beta_min * t + (beta_max - beta_min) * t**2 / 2)
        return GaussianPath(lambda t: torch.exp(log_abar(t) / 2),
                            lambda t: torch.sqrt(-torch.expm1(log_abar(t))))

    @staticmethod
    def linear():
        """The straight line of flow matching and rectified flow."""
        return GaussianPath(lambda t: 1 - t, lambda t: t)

    @staticmethod
    def cosine(s=0.008):
        """Variance preserving, Nichol and Dhariwal's cosine schedule."""
        c = lambda t: torch.cos(math.pi / 2 * (t + s) / (1 + s))
        g = lambda t: c(t) / c(torch.zeros_like(t))   # exactly 1 at t = 0
        # and exactly 0 at t = 1 (cos(pi/2) is not), keeping the slope
        f = lambda t: torch.where(t < 1, g(t), g(t) - g(t).detach())
        return GaussianPath(f, lambda t: torch.sqrt(1 - f(t) ** 2))

    def log_snr(self, t):
        """lambda_t = log(alpha_t^2 / sigma_t^2), falling from +inf at 0."""
        return 2 * (torch.log(self.alpha(t)) - torch.log(self.sigma(t)))

    def sample(self, x0, t, eps):
        """x_t for per-example times t of shape (n,)."""
        t = t.reshape(-1, *[1] * (x0.dim() - 1))
        return self.alpha(t) * x0 + self.sigma(t) * eps
```

```{.python .input #gaussian-paths-signal-noise-and-the-log-snr-clock}
%%tab jax
class GaussianPath:  #@save
    """x_t = alpha(t) x0 + sigma(t) eps, data at t = 0 and noise at t = 1."""
    def __init__(self, alpha, sigma):
        self.alpha, self.sigma = alpha, sigma

    @staticmethod
    def vp(beta_min=0.1, beta_max=20.0):
        """Variance preserving, Ho et al.'s linear beta in continuous time."""
        log_abar = lambda t: -(beta_min * t + (beta_max - beta_min) * t**2 / 2)
        return GaussianPath(lambda t: jnp.exp(log_abar(t) / 2),
                            lambda t: jnp.sqrt(-jnp.expm1(log_abar(t))))

    @staticmethod
    def linear():
        """The straight line of flow matching and rectified flow."""
        return GaussianPath(lambda t: 1 - t, lambda t: t)

    @staticmethod
    def cosine(s=0.008):
        """Variance preserving, Nichol and Dhariwal's cosine schedule."""
        c = lambda t: jnp.cos(math.pi / 2 * (t + s) / (1 + s))
        g = lambda t: c(t) / c(jnp.zeros_like(t))     # exactly 1 at t = 0
        # and exactly 0 at t = 1 (cos(pi/2) is not), keeping the slope
        f = lambda t: jnp.where(t < 1, g(t),
                                g(t) - jax.lax.stop_gradient(g(t)))
        return GaussianPath(f, lambda t: jnp.sqrt(1 - f(t) ** 2))

    def log_snr(self, t):
        """lambda_t = log(alpha_t^2 / sigma_t^2), falling from +inf at 0."""
        return 2 * (jnp.log(self.alpha(t)) - jnp.log(self.sigma(t)))

    def sample(self, x0, t, eps):
        """x_t for per-example times t of shape (n,)."""
        t = t.reshape(-1, *[1] * (x0.ndim - 1))
        return self.alpha(t) * x0 + self.sigma(t) * eps
```

在 $t = 0.5$，线性路径上信号与噪声各占一半，$\lambda = 0$。方差保持路径在哪里？

```{.python .input #gaussian-paths-signal-noise-and-the-log-snr-clock-1}
%%tab pytorch
vp, linear = GaussianPath.vp(), GaussianPath.linear()
t = torch.tensor([0.1, 0.5, 0.9])
r2 = lambda v: [round(u, 2) for u in v.tolist()]
for name, path in (('vp', vp), ('linear', linear)):
    print(f'{name:>6}: alpha {r2(path.alpha(t))} sigma {r2(path.sigma(t))} '
          f'log-SNR {r2(path.log_snr(t))}')
```

```{.python .input #gaussian-paths-signal-noise-and-the-log-snr-clock-1}
%%tab jax
vp, linear = GaussianPath.vp(), GaussianPath.linear()
t = jnp.array([0.1, 0.5, 0.9])
r2 = lambda v: [round(float(u), 2) for u in v]
for name, path in (('vp', vp), ('linear', linear)):
    print(f'{name:>6}: alpha {r2(path.alpha(t))} sigma {r2(path.sigma(t))} '
          f'log-SNR {r2(path.log_snr(t))}')
```

时间走到一半，方差保持路径已经大部分是噪声，$\alpha = 0.28$、$\lambda \approx -2.5$；到 $t = 0.9$，它只留下百分之二的信号，线性路径还留着百分之十。它在 $t = 0.26$ 附近穿过 $\lambda = 0$，因此四分之三的时间花在噪声占优之处（:numref:`fig_diffusion-paths`）。

![同一只时钟上的两条高斯路径。(a) 方差保持路径（$\beta(t)$ 从 $0.1$ 升到 $20$）与线性路径的信号系数 $\alpha_t$（实线）和噪声系数 $\sigma_t$（虚线）。(b) 它们的对数信噪比 $\lambda_t$，截到 $[-10, 10]$。方差保持路径早得多就进入以噪声为主的区间。](../img/mdl-diffusion-paths.svg)
:label:`fig_diffusion-paths`

对小图像来说，这是浪费。:citet:`Nichol.Dhariwal.2021` 观察到，边长为 $32$ 和 $64$ 像素的图像上，DDPM 调度（schedule）的最后一段贡献很少，因为图像远在 $t = 1$ 之前就已经消失。他们的*余弦路径*取 $\alpha_t = \cos\frac{\pi t}{2}$，在数据附近加一个小偏移，并取 $\sigma_t = \sin\frac{\pi t}{2}$。它仍是一条方差保持路径，但 $\bar\alpha_t$ 在中段几乎线性下降，两端变化很慢，于是花在图像已经消失之处的时间更少。

::: {.callout-important title="时钟（The Clock）"}
全书里数据都在 $t = 0$、噪声都在 $t = 1$，每个采样器（sampler）都从 $t = 1$ 跑到 $0$。流匹配论文把时间反过来（:numref:`fig_mdl-dyn-time-conventions`）：把它们的 $t$ 换成 $1 - t$，把它们的噪声 $\mathbf{x}_0$ 读成我们的 $\boldsymbol\epsilon$、它们的数据 $\mathbf{x}_1$ 读成我们的 $\mathbf{x}_0$，并把每一个速度变号。
:::

扩散方面的论文用好几套记号写同样的量。:numref:`tab_diffusion-notation` 供查阅：它汇集本章从此往后使用的符号，以及论文怎样写它们。初读可以跳过，等一篇论文的记号碍事时再来查。

:扩散一章的记号。后文各节在用到之处再补上自己的几个符号。
:label:`tab_diffusion-notation`

| 符号 | 含义 | 论文里的写法 |
|:--|:--|:--|
| $t \in [0, 1]$ | 沿路径的时间：数据在 $0$，噪声在 $1$ | 流匹配里数据在 $t = 1$；DDPM 里是整数步 |
| $\mathbf{x}_0$, $\boldsymbol\epsilon$, $\mathbf{x}_t$ | 一个干净点、标准高斯噪声、含噪点 | 流匹配里 $\mathbf{x}_1$ 是数据，$\mathbf{x}_0$ 是噪声 |
| $\alpha_t$, $\sigma_t$ | 路径的信号系数与噪声系数 | DDPM 里的 $\sqrt{\bar\alpha_t}$、$\sqrt{1 - \bar\alpha_t}$，而它的 $\alpha_t$ 是 $1 - \beta_t$ |
| $\bar\alpha_t = \alpha_t^2$, $\beta(t)$ | 方差保持路径的信号系数平方，及其速率 | |
| $k$, $T$, $\beta_k$ | DDPM 链的一步、步数、第 $k$ 步加入的方差 | 用 $t$ 表示 $k$ |
| $\lambda_t$ | 对数信噪比，$\log(\alpha_t^2 / \sigma_t^2)$ | VDM 里的 $-\gamma(t)$ |
| $\sigma$, $\tilde\sigma_i$ | 方差爆炸路径的一个噪声水平；阶梯的第 $i$ 档 | 用 $\sigma_i$ 表示 $\tilde\sigma_i$ |
| $p_t$, $\nabla \log p_t$ | $\mathbf{x}_t$ 的密度，及其得分 | |
| $\hat{\mathbf{x}}_0$, $\hat{\boldsymbol\epsilon}$ | 给定 $\mathbf{x}_t$ 时 $\mathbf{x}_0$ 与 $\boldsymbol\epsilon$ 的后验均值；加下标 $\boldsymbol\theta$ 则是网络对它们的预测 | $D_{\boldsymbol\theta}$（一个去噪器），$\boldsymbol\epsilon_{\boldsymbol\theta}$ |
| $\mathbf{u}_t$, $\mathbf{u}_{\boldsymbol\theta}$ | 路径的边际速度（marginal velocity）；预测它的网络 | 流匹配里的 $u_t$、$v_t$，符号相反 |
| $\mathbf{v}$ | $\alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$，即 $\mathbf{v}$-预测（v-prediction）的目标 | |
| $\pi_k$, $\boldsymbol\mu_k$, $s$ | 混合各分量的权重、均值与标准差（这里的 $k$ 给分量编号） | |

### DDPM 链（The DDPM Chain）

方差保持路径并不是作为路径诞生的。:citet:`ho2020denoising` 定义了一条 $T$ 个小步的马尔可夫链（Markov chain），每一步把点稍微缩小，再加一点噪声，

$$
\mathbf{x}_k = \sqrt{1 - \beta_k}\, \mathbf{x}_{k-1} + \sqrt{\beta_k}\, \boldsymbol{\epsilon}_k,
\qquad k = 1, \ldots, T,
$$
:eqlabel:`eq_diffusion-forward`

其中 $\boldsymbol\epsilon_k$ 是独立的标准高斯，步方差 $\beta_k \in (0, 1)$。每一步把单位方差映到单位方差；又因为这些噪声是独立高斯，$k$ 步合成一次抽取，

$$
\mathbf{x}_k = \sqrt{\bar\alpha_k}\, \mathbf{x}_0 + \sqrt{1 - \bar\alpha_k}\, \boldsymbol{\epsilon},
\qquad \bar\alpha_k = \prod_{j=1}^{k} (1 - \beta_j),
$$
:eqlabel:`eq_diffusion-marginal`

其中留下来的信号，是到目前为止所有步的因子之积（:numref:`sec_mdl-ddpm-discretized-sde` 给出归纳）。这个闭式就是训练从不模拟这条链的原因：任何一个 $\mathbf{x}_k$ 离 $\mathbf{x}_0$ 都只差一次高斯抽取。

把这些步放在时刻 $t_k = k/T$，并取 $\beta_k = 1 - \bar\alpha_{t_k} / \bar\alpha_{t_{k-1}}$。乘积叠缩成 $\bar\alpha_{t_k}$，这条链就是在网格上读取的方差保持路径。网格足够细时 $\beta_k \approx \beta(t_k)/T$，于是步方差与速率是同一个量，一个按步计数，一个按单位时间计数。:numref:`fig_diffusion-forward-reverse` 画出前向链，以及生成所跑的逆向链。

![扩散模型的图模型（graphical model）。前向过程（forward process）（上）是一条固定的马尔可夫链，高斯转移从数据 $\mathbf{x}_0$ 走到噪声 $\mathbf{x}_T$；逆向过程（reverse process）（下）是一条学到的高斯转移链，其均值由网络预测。](../img/mdl-diffusion-forward-reverse.svg)
:label:`fig_diffusion-forward-reverse`

`grid` 列出从噪声到数据、均匀间隔的时刻上的 $\alpha$ 与 $\sigma$，这是本章采样器的默认网格。

```{.python .input #gaussian-paths-the-chain-view}
%%tab pytorch
@d2l.add_to_class(GaussianPath)  #@save
def grid(self, steps, t_start=1.0, t_end=0.0):
    """Lists of alpha and sigma at steps + 1 even times, t_start to t_end."""
    t = torch.linspace(t_start, t_end, steps + 1, dtype=torch.float64)
    return self.alpha(t).tolist(), self.sigma(t).tolist()
```

```{.python .input #gaussian-paths-the-chain-view}
%%tab jax
@d2l.add_to_class(GaussianPath)  #@save
def grid(self, steps, t_start=1.0, t_end=0.0):
    """Arrays of alpha and sigma at steps + 1 even times, t_start to t_end."""
    with jax.ensure_compile_time_eval():         # constants, even under jit
        t = jnp.linspace(t_start, t_end, steps + 1)
        return self.alpha(t), self.sigma(t)
```

我们的路径在 $T = 1000$ 时给出哪些步方差？由 $\beta_k \approx \beta(t_k)/T$，第一步大约是 $10^{-4}$，最后一步大约是 $0.02$。网格从噪声一端列起时刻，所以它的头几项属于最后一步。

```{.python .input #gaussian-paths-the-chain-view-1}
%%tab pytorch, jax
a, _ = vp.grid(1000)
print(f'beta_1 = {1 - (a[-2] / a[-1]) ** 2:.1e}, '
      f'beta_T = {1 - (a[0] / a[1]) ** 2:.4f}, alpha_bar_T = {a[0] ** 2:.1e}')
```

这些步从 $1.1 \cdot 10^{-4}$ 增到 $0.0198$，接近 Ho 等人从 $10^{-4}$ 到 $0.02$ 的线性调度。一千步之后，数据还留下一个因子 $\sqrt{\bar\alpha_T} \approx 0.007$。

### 穿过各噪声水平的退火（Annealing through Noise Levels）

走过许多噪声水平，能不能做到单一水平做不到的事？模糊混合的得分是精确知道的，所以我们可以在训练任何网络之前检验这一点，沿上一节的方差爆炸路径往下走。我们跑 :numref:`sec_diffusion-denoising` 的 Langevin 更新 $\mathbf{x} \leftarrow \mathbf{x} + \tfrac{h}{2}\nabla \log p(\mathbf{x}) + \sqrt{h}\,\boldsymbol\xi$，每步用新的高斯噪声 $\boldsymbol\xi$，沿一条十档噪声水平 $\tilde\sigma_i$ 的*阶梯*（ladder）向下，各档在对数尺度上从 $3$ 均匀排到 $0.05$。每一档在精确得分上走 $100$ 步，并从上一档停下的地方起步。步长 $h_i = 0.1\, \tilde\sigma_i^2$ 随该档的平方缩小，于是每步的噪声 $\sqrt{h_i} \approx 0.3\, \tilde\sigma_i$ 保持为当前模糊宽度的一个固定比例。

对照实验把同样的 $1{,}000$ 步全部花在最细的一档，步长用上一节的 $h = 0.05$。这一步比阶梯在同一档上的步长大两百倍，给对照实验充分的机会跨过一道谷。两者从同一批 $2{,}000$ 个、抽自 $\mathcal{N}(\mathbf{0}, 9\mathbf{I})$ 的点出发。若这个想法成立，阶梯会落在权重 $0.5$、$0.3$ 和 $0.2$ 附近，对照则各接近三分之一。

```{.python .input #gaussian-paths-annealing-through-noise-levels}
%%tab pytorch
torch.manual_seed(0)
device = d2l.try_gpu()
mix = d2l.GaussianMixture.three_modes(device)
x_init = 3 * torch.randn(2000, 2, device=device)
x = x_init
for sig in torch.logspace(math.log10(3), math.log10(0.05), 10).tolist():
    x = d2l.langevin(lambda z: mix.score(z, 1.0, sig), x, 0.1 * sig ** 2, 100)
control = d2l.langevin(lambda z: mix.score(z, 1.0, 0.05), x_init, 0.05, 1000)
print('finest level only:', mix.summary(control))
print('ten levels:       ', mix.summary(x))
d2l.scatter_panels([control, x], ['finest level only', 'ten levels'],
                   data=mix.sample(2000));
```

```{.python .input #gaussian-paths-annealing-through-noise-levels}
%%tab jax
key = jax.random.key(0)
mix = d2l.GaussianMixture.three_modes()
key, k_init, k_ctrl, k_data = jax.random.split(key, 4)
x_init = 3 * jax.random.normal(k_init, (2000, 2))
x = x_init
for sig in jnp.logspace(math.log10(3), math.log10(0.05), 10).tolist():
    key, k = jax.random.split(key)
    x = d2l.langevin(lambda z: mix.score(z, 1.0, sig), x, 0.1 * sig ** 2, 100,
                     k)
control = d2l.langevin(lambda z: mix.score(z, 1.0, 0.05), x_init, 0.05, 1000,
                       k_ctrl)
print('finest level only:', mix.summary(control))
print('ten levels:       ', mix.summary(x))
d2l.scatter_panels([control, x], ['finest level only', 'ten levels'],
                   data=mix.sample(k_data, 2000));
```

阶梯落在权重的大约 $0.03$ 以内，游离点（stray）——离每一个模式都很远的点——占百分之一到百分之二，而数据本身大约是百分之一。对照在每个模式周围有正确的散布（spread），却保持着起点的权重，大约各三分之一。比例是在粗档上决定的，那里平滑后的密度没有谷；细档只把每个模式削尖。扩散模型沿自己的路径，以同样的方式把这件事分开做。没有网络参与，所以这个实验只检验想法本身，往后出的错都是网络的错。

这种*退火 Langevin 动力学*（annealed Langevin dynamics）采样了这一类里的第一个生成器，即 :citet:`song2019generative` 的噪声条件得分网络（noise-conditional score network）。一个网络把噪声水平当作输入，并在阶梯的每一档上用去噪得分匹配（denoising score matching）训练，权重为 $\tilde\sigma_i^2$（:numref:`sec_mdl-score-based-generative-modeling`）。它的各档、步长和步数都是手工设定的，这在高维里很精细（练习 :exref:`ex_gaussian-paths-ladder-spacing`）。一条路径用连续统替换这十档，一个网络必须把它们全部学会。

## 回归到边际场（Regression onto the Marginal Field）

一个网络要服务于路径上的每一个点。我们先决定它在那里该学什么，再找一个不必知道答案的回归来教它。

### 条件目标与边际场（Conditional Targets and Marginal Fields）

上一节的网络在一个噪声水平上学会了得分，并经由 Tweedie 公式（Tweedie's formula）一并得到干净点的后验均值 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$。在每一个时刻，这一个对象既给出得分，也告诉含噪点该往哪边动。它依赖整个数据分布，而且未知。再对干净点取条件，问题就变得平凡：给定 $\mathbf{x}_0$，对 $\mathbf{x}_0$ 的最佳猜测就是 $\mathbf{x}_0$ 本身。

采样器需要知道含噪点该往哪边动，所以我们让网络直接回答这件事。一个干净点与一次噪声抽取以*条件速度*（conditional velocity）$\dot{\mathbf{x}}_t = \dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$ 移动，在线性路径上它是常数 $\boldsymbol\epsilon - \mathbf{x}_0$。许多这样的点在时刻 $t$ 穿过给定的 $\mathbf{x}$，各自朝自己的方向走，而这团点作为整体，以它们的平均速度在那里移动，

$$
\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\big[\dot\alpha_t\, \mathbf{x}_0 + \dot\sigma_t\, \boldsymbol\epsilon \,\big|\, \mathbf{x}_t = \mathbf{x}\big],
$$
:eqlabel:`eq_diffusion-marginal-velocity`

这就是*边际速度*。若只有一个干净点能产生 $\mathbf{x}$，它就是该点的速度；若有好几个可以，它就是它们的平均，按每一个有多可能来加权。

对这个混合，该场是精确的。给定模式，$\mathbf{x}_0$ 与 $\boldsymbol\epsilon$ 同 $\mathbf{x}_t$ 联合为高斯，所以它们的条件均值对 $\mathbf{x}_t$ 是线性的，`velocity` 再用各模式的后验概率，对各个模式取平均。

```{.python .input #gaussian-paths-conditional-targets-and-marginal-fields-1}
%%tab pytorch
@d2l.add_to_class(d2l.GaussianMixture)  #@save
def velocity(self, x, t):
    """E[eps - x0 | x_t] on the linear path x_t = (1 - t) x0 + t eps."""
    log_p, r, var, a = self._modes(x, 1 - t, t)
    eps = (1 - a) * r / var                        # E[eps | x_t, mode k]
    x0 = self.means + a * self.std ** 2 / var * r  # E[x0 | x_t, mode k]
    return (torch.softmax(log_p, 1)[..., None] * (eps - x0)).sum(1)
```

```{.python .input #gaussian-paths-conditional-targets-and-marginal-fields-1}
%%tab jax
@d2l.add_to_class(d2l.GaussianMixture)  #@save
def velocity(self, x, t):
    """E[eps - x0 | x_t] on the linear path x_t = (1 - t) x0 + t eps."""
    log_p, r, var, a = self._modes(x, 1 - t, t)
    eps = (1 - a) * r / var                        # E[eps | x_t, mode k]
    x0 = self.means + a * self.std ** 2 / var * r  # E[x0 | x_t, mode k]
    return (jax.nn.softmax(log_p, 1)[..., None] * (eps - x0)).sum(1)
```

对真实数据我们算不出这个场，却可以学会它。最小二乘恢复的是条件均值，所以条件期望是靠回归它里面的那个量来学的。去噪得分匹配就是这样恢复得分的。对速度而言，这个回归给出*条件流匹配*损失，它与朝未知边际场做的回归只差一个不依赖网络的常数 $C$：

$$
\begin{aligned}
&\mathbb{E}_{t,\, \mathbf{x}_0,\, \boldsymbol\epsilon}\, \big\| \mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - (\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon) \big\|^2 \\
&\qquad = \mathbb{E}_{t,\, \mathbf{x}_t}\, \big\| \mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - \mathbf{u}_t(\mathbf{x}_t) \big\|^2 + C.
\end{aligned}
$$
:eqlabel:`eq_diffusion-cfm-loss`

两边有同一个极小化子，所以在逐样本速度上训练的网络学到的是边际速度（证明见 :numref:`sec_mdl-flow-matching`）。学习它从不需要 $\mathbf{u}_t$，正如去噪器从不需要得分。:numref:`fig_diffusion-blueprint` 在混合上画出两种看法。$\mathbf{x}_t = \mathbf{x}$ 固定时，线性路径的条件速度 $\boldsymbol\epsilon - \mathbf{x}_0$ 等于 $(\mathbf{x} - \mathbf{x}_0)/t$，图中画的是它的相反数，也就是采样器移动的方向。

![线性路径在混合上的条件看法与边际看法，均为精确计算。(a) 最重的模式里一个干净点 $\mathbf{x}_0$ 的条件路径：$0$ 到 $1$ 的五个时刻上，以 $\alpha_t\mathbf{x}_0$ 为心、半径 $2\sigma_t$ 的圆。(b) 边际路径：相同时刻上 $p_t$ 的等高线。(c) $t = 0.5$ 处的条件场 $-(\mathbf{x} - \mathbf{x}_0)/t$，指向那一个点。(d) 边际场 $-\mathbf{u}_{0.5}(\mathbf{x})$，即各条件场的后验平均。](../img/mdl-diffusion-blueprint.svg)
:label:`fig_diffusion-blueprint`

`target` 在任意路径上计算逐样本目标，下面的训练向它要的是速度。`rates` 用前向模式微分（forward-mode differentiation）为它提供 $\dot\alpha_t$ 与 $\dot\sigma_t$，因此没有一条路径需要手写导数。其余种类，以及把一次预测换回 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ 的 `x0_eps`，留到下一小节。

```{.python .input #gaussian-paths-four-targets-one-oracle}
%%tab pytorch
@d2l.add_to_class(GaussianPath)  #@save
def rates(self, t):
    """The time derivatives (alpha'(t), sigma'(t)), by forward-mode AD."""
    ones = torch.ones_like(t)
    return (torch.func.jvp(self.alpha, (t,), (ones,))[1],
            torch.func.jvp(self.sigma, (t,), (ones,))[1])

@d2l.add_to_class(GaussianPath)  #@save
def target(self, kind, x0, eps, t):
    """The regression target of a kind: eps, x0, v, score or velocity."""
    t = t.reshape(-1, *[1] * (x0.dim() - 1))
    a, s = self.alpha(t), self.sigma(t)
    if kind == 'eps': return eps
    if kind == 'x0': return x0
    if kind == 'v': return a * eps - s * x0
    if kind == 'score': return -eps / s
    if kind != 'velocity': raise ValueError(f'unknown kind {kind!r}')
    da, ds = self.rates(t)                      # velocity = d x_t / dt
    return da * x0 + ds * eps

@d2l.add_to_class(GaussianPath)  #@save
def x0_eps(self, kind, out, x, t):
    """The (x0, eps) that a prediction `out` of a kind implies at (x, t)."""
    t = t.reshape(-1, *[1] * (x.dim() - 1))
    a, s = self.alpha(t), self.sigma(t)
    if kind == 'eps': return (x - s * out) / a, out
    if kind == 'x0': return out, (x - a * out) / s
    if kind == 'v': return ((a * x - s * out) / (a**2 + s**2),
                            (s * x + a * out) / (a**2 + s**2))
    if kind == 'score': return (x + s ** 2 * out) / a, -s * out
    if kind != 'velocity': raise ValueError(f'unknown kind {kind!r}')
    da, ds = self.rates(t)
    det = a * ds - s * da
    return (ds * x - s * out) / det, (a * out - da * x) / det
```

```{.python .input #gaussian-paths-four-targets-one-oracle}
%%tab jax
@d2l.add_to_class(GaussianPath)  #@save
def rates(self, t):
    """The time derivatives (alpha'(t), sigma'(t)), by forward-mode AD."""
    ones = jnp.ones_like(t)
    return (jax.jvp(self.alpha, (t,), (ones,))[1],
            jax.jvp(self.sigma, (t,), (ones,))[1])

@d2l.add_to_class(GaussianPath)  #@save
def target(self, kind, x0, eps, t):
    """The regression target of a kind: eps, x0, v, score or velocity."""
    t = t.reshape(-1, *[1] * (x0.ndim - 1))
    a, s = self.alpha(t), self.sigma(t)
    if kind == 'eps': return eps
    if kind == 'x0': return x0
    if kind == 'v': return a * eps - s * x0
    if kind == 'score': return -eps / s
    if kind != 'velocity': raise ValueError(f'unknown kind {kind!r}')
    da, ds = self.rates(t)                      # velocity = d x_t / dt
    return da * x0 + ds * eps

@d2l.add_to_class(GaussianPath)  #@save
def x0_eps(self, kind, out, x, t):
    """The (x0, eps) that a prediction `out` of a kind implies at (x, t)."""
    t = t.reshape(-1, *[1] * (x.ndim - 1))
    a, s = self.alpha(t), self.sigma(t)
    if kind == 'eps': return (x - s * out) / a, out
    if kind == 'x0': return out, (x - a * out) / s
    if kind == 'v': return ((a * x - s * out) / (a**2 + s**2),
                            (s * x + a * out) / (a**2 + s**2))
    if kind == 'score': return (x + s ** 2 * out) / a, -s * out
    if kind != 'velocity': raise ValueError(f'unknown kind {kind!r}')
    da, ds = self.rates(t)
    det = a * ds - s * da
    return (ds * x - s * out) / det, (a * out - da * x) / det
```

这个方法现在放得进一个单元格。每一步从混合里新抽 $512$ 个点，各配一个时间和一份噪声，并把 `TimeMLP`——上一节那个小网络，读入这个点以及时间的正弦特征——回归到线性路径的条件速度。训练跑 $40{,}000$ 步 Adam，学习率（learning rate）按余弦衰减，并保留权重的移动平均，半衰期（half-life）为 $700$ 步。平均后的权重抹平最后几步的噪声，下面评估用的就是它们。因为每一批都是新的，没有训练集（training set）可以去记，这与上一节那固定的 $2{,}000$ 个点不同（练习 :exref:`ex_gaussian-paths-memorization` 问的是：有训练集时会怎样）。每个网络在一块 GPU 上训练一两分钟。

```{.python .input #gaussian-paths-conditional-targets-and-marginal-fields}
%%tab pytorch
def regression_loss(path, kind):  #@save
    """Squared error of net(x_t, t) against the target of a kind, t ~ U(0, 1)."""
    def loss_fn(net, x0):
        t = torch.rand(len(x0), device=x0.device)
        eps = torch.randn_like(x0)
        error = net(path.sample(x0, t, eps), t) - path.target(kind, x0, eps, t)
        return (error ** 2).flatten(1).sum(1).mean()  # ||error||^2 per example
    return loss_fn

torch.manual_seed(1)
num_steps = 40_000
net_v, ema_v, losses_v = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), regression_loss(linear, 'velocity'),
    lambda: mix.sample(512), num_steps, cosine=True, ema_half_life=700)
d2l.plot(torch.arange(100) * num_steps // 100,
         losses_v.reshape(100, -1).mean(1).cpu(), 'step', 'loss')
```

```{.python .input #gaussian-paths-conditional-targets-and-marginal-fields}
%%tab jax
def regression_loss(path, kind):  #@save
    """Squared error of net(x_t, t) against the target of a kind, t ~ U(0, 1)."""
    def loss_fn(net, x0, key):
        k_t, k_eps = jax.random.split(key)
        t = jax.random.uniform(k_t, (len(x0),))
        eps = jax.random.normal(k_eps, x0.shape)
        error = net(path.sample(x0, t, eps), t) - path.target(kind, x0, eps, t)
        return (error ** 2).reshape(len(x0), -1).sum(1).mean()  # per example
    return loss_fn

num_steps = 40_000
net_v, ema_v, losses_v = d2l.train_regression(
    d2l.TimeMLP(256, 3, rngs=nnx.Rngs(1)), regression_loss(linear, 'velocity'),
    lambda k: mix.sample(k, 512), num_steps, jax.random.key(1), cosine=True,
    ema_half_life=700)
d2l.plot(jnp.arange(100) * num_steps // 100,
         losses_v.reshape(100, -1).mean(1), 'step', 'loss')
```

曲线上每个点平均 $400$ 步。损失在几千步之内平在 $5$ 附近，远高于零。网络是不是卡住了？我们将看到，没有任何网络能好上很多。

### 等价目标（Equivalent Targets）

DDPM 的网络预测噪声，另一些网络预测干净点。这个选择会改变网络学到的东西吗？在固定的 $\mathbf{x}_t$ 上，它们并不是不同的量。对 :eqref:`eq_diffusion-gaussian-path` 的两边取后验均值，得到 $\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0 + \sigma_t \hat{\boldsymbol\epsilon}$，其中 $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$，于是每一个都决定另一个。

得分是同一对象的第三种看法。上一节的 Tweedie 公式说，对 $\tilde{\mathbf{x}} = \mathbf{x}_0 + \sigma\boldsymbol\epsilon$ 有 $\mathbb{E}[\mathbf{x}_0 \mid \tilde{\mathbf{x}}] = \tilde{\mathbf{x}} + \sigma^2 \nabla \log p_\sigma(\tilde{\mathbf{x}})$。我们把 $\alpha_t \mathbf{x}_0$ 放在干净点的位置、把 $\sigma_t$ 当作噪声水平来用它。于是 $\alpha_t \hat{\mathbf{x}}_0 = \mathbf{x}_t + \sigma_t^2 \nabla \log p_t(\mathbf{x}_t)$，得分便是

$$
\nabla \log p_t(\mathbf{x}_t) = \frac{\alpha_t \hat{\mathbf{x}}_0 - \mathbf{x}_t}{\sigma_t^2} = -\frac{\hat{\boldsymbol\epsilon}}{\sigma_t}.
$$
:eqlabel:`eq_diffusion-score-eps`

得分从 $\mathbf{x}_t$ 指向缩放后的后验均值，它等于噪声预测除以 $-\sigma_t$。

边际速度 :eqref:`eq_diffusion-marginal-velocity` 是 $\dot\alpha_t \hat{\mathbf{x}}_0 + \dot\sigma_t \hat{\boldsymbol\epsilon}$。在它与得分之间消去 $\hat{\mathbf{x}}_0$，就得到得分–速度恒等式

$$
\mathbf{u}_t(\mathbf{x}) = \frac{\dot\alpha_t}{\alpha_t}\, \mathbf{x} - \Big(\sigma_t \dot\sigma_t - \sigma_t^2 \frac{\dot\alpha_t}{\alpha_t}\Big) \nabla \log p_t(\mathbf{x}).
$$
:eqlabel:`eq_diffusion-score-velocity`

在线性路径上 $\dot\alpha_t = -1$、$\dot\sigma_t = 1$，它写成

$$
\mathbf{u}_t(\mathbf{x}) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0 = -\frac{\mathbf{x} + t\, \nabla \log p_t(\mathbf{x})}{1 - t}.
$$
:eqlabel:`eq_diffusion-linear-dictionary`

速度是该点的一个已知倍数，加上得分的一个已知倍数，两者都由路径固定。速度模型是披着另一层外衣的得分模型。

许多图像模型用第五个目标，*$\mathbf{v}$-预测* :cite:`Salimans.Ho.2022`，其中 $\mathbf{v} = \alpha_t \boldsymbol\epsilon - \sigma_t \mathbf{x}_0$。在方差保持路径上可以写 $\alpha_t = \cos\phi_t$、$\sigma_t = \sin\phi_t$，于是 $\mathbf{v} = d\mathbf{x}_t/d\phi_t$ 是按单位角度、而不是按单位时间计的速度。在去掉那个小偏移的余弦路径上，$\phi_t = \pi t/2$，$\mathbf{v}$ 是速度的 $2/\pi$ 倍（练习 :exref:`ex_gaussian-paths-v-to-velocity`）。Salimans 与 Ho 引入它，是为了步数极少的采样器：那些采样器大多在低信噪比处查询网络。那里，噪声预测要除以一个很小的 $\alpha_t$ 才得到干净点，而 $\mathbf{v}$ 不用任何除法就得到它。

五个目标都是 $\mathbf{x}_t$ 与一个后验均值的仿射函数，系数只依赖路径与时间。我们把精确的后验均值叫做*神谕*（oracle），也就是无论目标为何、一个完美网络都会学到的那个预测器，并把目标之间的换算叫做*词典*。:numref:`tab_mdl-score-noise-velocity` 把这本词典完整列出来。`target` 沿一个方向读它，从 $(\mathbf{x}_0, \boldsymbol\epsilon)$ 到任一种类的目标；上面与它并列定义的 `x0_eps` 沿反方向读，从任一种类的预测回到 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$。因此，在一个目标上训练的网络定义了全部五个目标；在另一条路径上、于对数信噪比相等的时刻去读的网络，也一样。

我们在一个点上把词典走一遍。对这个混合，`oracle` 返回精确的 $\hat{\mathbf{x}}_0$ 与 $\hat{\boldsymbol\epsilon}$，于是任何损失或采样器都可以拿它代替网络。取方差保持路径在 $t = 0.5$ 的点 $(0.5, -0.5)$，那里 $\alpha = 0.28$、$\sigma = 0.96$，我们打印每一个目标。最后一行按 $1/(\alpha + \sigma)$ 把该点重缩放到对数信噪比相同的线性路径，时刻为 $t = 0.773$，并在那里计算精确场 `velocity`——另一个点上的另一个公式。它应当返回 $\hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$，而前两行让我们可以事先把这个差算出来。

```{.python .input #gaussian-paths-four-targets-one-oracle-3}
%%tab pytorch
def oracle(x, alpha, sigma):
    """The exact posterior means (x0_hat, eps_hat) of the mixture at x."""
    x0_hat = mix.posterior_mean(x, alpha, sigma)
    a, s = (torch.as_tensor(v, device=x.device).reshape(-1, 1)
            for v in (alpha, sigma))
    return x0_hat, (x - a * x0_hat) / s

x = torch.tensor([[0.5, -0.5]], device=device)   # one noisy point
t = torch.tensor([0.5], device=device)           # VP: alpha 0.28, sigma 0.96
x0_hat, eps_hat = oracle(x, vp.alpha(t), vp.sigma(t))
for kind in ('x0', 'eps', 'score', 'v', 'velocity'):
    print(f'{kind:>8} on vp:', r2(vp.target(kind, x0_hat, eps_hat, t)[0]))
c = 1 / (vp.alpha(t) + vp.sigma(t))     # linear path, same alpha / sigma
print(f'velocity on linear at t = {(c * vp.sigma(t)).item():.3f}:',
      r2(mix.velocity(c * x, c * vp.sigma(t))[0]),
      ' eps_hat - x0_hat:', r2((eps_hat - x0_hat)[0]))
```

```{.python .input #gaussian-paths-four-targets-one-oracle-3}
%%tab jax
def oracle(x, alpha, sigma):
    """The exact posterior means (x0_hat, eps_hat) of the mixture at x."""
    x0_hat = mix.posterior_mean(x, alpha, sigma)
    a, s = (jnp.reshape(jnp.asarray(v), (-1, 1)) for v in (alpha, sigma))
    return x0_hat, (x - a * x0_hat) / s

x = jnp.array([[0.5, -0.5]])                     # one noisy point
t = jnp.array([0.5])                             # VP: alpha 0.28, sigma 0.96
x0_hat, eps_hat = oracle(x, vp.alpha(t), vp.sigma(t))
for kind in ('x0', 'eps', 'score', 'v', 'velocity'):
    print(f'{kind:>8} on vp:', r2(vp.target(kind, x0_hat, eps_hat, t)[0]))
c = 1 / (vp.alpha(t) + vp.sigma(t))     # linear path, same alpha / sigma
print(f'velocity on linear at t = {float((c * vp.sigma(t))[0]):.3f}:',
      r2(mix.velocity(c * x, c * vp.sigma(t))[0]),
      ' eps_hat - x0_hat:', r2((eps_hat - x0_hat)[0]))
```

干净点被预测在 $(0.29, -0.98)$，落在三个均值 $(-2.5, -1.5)$、$(2.5, -1.5)$ 与 $(0, 2.5)$ 围成的三角形内部，而且哪个都不靠近，因为 $\alpha = 0.28$ 时后验仍然铺在全部三个模式上。得分是噪声预测除以 $-0.96$，线性路径的场返回 $(0.15, 0.75) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0$。两条路径上的五个目标，出自同一个后验均值。

那么该训练哪个目标？一个已经达到神谕的网络不会在意。真实的网络达不到，于是两件实际的事来作决定。第一，噪声预测器在纯噪声处对干净点什么也说不出，那里 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ 要除以零，所以它该用在 $\alpha_t$ 保持为正的路径上，例如方差保持路径。第二，这些目标给各个时刻的权重不同。在线性路径上，速度损失等于噪声损失乘以 $1/(1 - t)^2$，也等于干净点损失乘以 $1/t^2$（练习 :exref:`ex_gaussian-paths-prediction-targets`），因此速度上相等的平方误差，意味着靠近噪声端时噪声的误差小，靠近数据端时干净点的误差小。实践里占主导的是三对：线性路径上的速度、余弦路径上的 $\mathbf{v}$，以及方差保持路径上的噪声。三者都没有错，词典负责在它们之间换算。

DDPM 的*简单损失*（simple loss） :cite:`ho2020denoising` 回归到噪声上，

$$
\begin{aligned}
L_{\textrm{simple}}(\boldsymbol\theta)
&= \mathbb{E}_{t,\, \mathbf{x}_0,\, \boldsymbol\epsilon}\, \big\| \boldsymbol\epsilon - \boldsymbol\epsilon_{\boldsymbol\theta}(\alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon,\, t) \big\|^2 .
\end{aligned}
$$
:eqlabel:`eq_diffusion-simple-loss`

逐样本的得分，也就是给定 $\mathbf{x}_0$ 时 $\mathbf{x}_t$ 的条件密度 $\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ 的得分，等于 $-\boldsymbol\epsilon/\sigma_t$，因此简单损失就是在每一档上做去噪得分匹配，权重为 $\sigma_t^2$（:numref:`sec_mdl-ddpm-discretized-sde`）。Ho 等人从一个关于似然的变分界（variational bound）导出它，随后丢掉这个界在 $t$ 上的权重，因为去掉之后样本看起来更好。我们的第二个模型采取 DDPM 的选择，即方差保持路径上的噪声目标，其余一概不改。

```{.python .input #gaussian-paths-four-targets-one-oracle-2}
%%tab pytorch
torch.manual_seed(2)
net_eps, ema_eps, losses_eps = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), regression_loss(vp, 'eps'),
    lambda: mix.sample(512), num_steps, cosine=True, ema_half_life=700)
```

```{.python .input #gaussian-paths-four-targets-one-oracle-2}
%%tab jax
net_eps, ema_eps, losses_eps = d2l.train_regression(
    d2l.TimeMLP(256, 3, rngs=nnx.Rngs(2)), regression_loss(vp, 'eps'),
    lambda k: mix.sample(k, 512), num_steps, jax.random.key(2), cosine=True,
    ema_half_life=700)
```

若两个网络都训练得好，词典说：尽管路径和目标不同，它们持有的是同一个后验均值。损失底让我们能把这件事核对照。

### 损失底（The Loss Floor）

速度损失为什么平在 $5$ 附近？目标里含着它自己那个样本的噪声，没有任何网络能从 $\mathbf{x}_t$ 把它预测出来。即便神谕也留着目标的条件方差，再沿路径取平均。这个*损失底*，上一节在单一噪声水平上遇到过，就是 :eqref:`eq_diffusion-cfm-loss` 中的常数 $C$。$\mathbf{x}_t$ 一旦固定，噪声就是 $(\mathbf{x}_t - \alpha_t \mathbf{x}_0)/\sigma_t$，所以每个目标都是 $c_t \mathbf{x}_0$ 加上 $\mathbf{x}_t$ 的一个函数，它在时刻 $t$ 的底是

$$
c_t^2\; \mathbb{E}\, \textrm{tr}\, \textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t].
$$

干净点有 $c_t = 1$，噪声有 $c_t = -\alpha_t/\sigma_t$，线性路径的速度有 $c_t = -1/t$。这些目标的差别，只在于它们把同一个后验方差放大多少。

靠近数据时，这个数可以事先算出来。在 $t = 0.1$，各模式相对于噪声仍然离得很远，所以后验就是单个高斯模式的后验，每个坐标的方差为 $s^2 \sigma_t^2 / (\alpha_t^2 s^2 + \sigma_t^2)$。乘上 $c_t^2$ 再对两个坐标求和，就得到噪声底 $2\alpha_t^2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$，以及线性路径的速度底 $2 s^2/(\alpha_t^2 s^2 + \sigma_t^2)$，其中 $\sigma_t = t$。取 $s = 0.5$，方差保持路径（$\alpha = 0.95$、$\sigma = 0.32$）的噪声底约为 $1.37$，线性路径（$\alpha = 0.9$、$\sigma = 0.1$）的速度底为 $2.35$。

这个单元格在一百万次抽取上测量每个底，分别在三个时刻上以及沿 $t$ 平均，并给出它的标准误（standard error）。任一网络的损失都拆成这个底，加上它的预测与神谕之间的均方距离，因为神谕的误差与 $\mathbf{x}_t$ 的每一个函数都不相关。因此单元格把平均网络超出底的部分，直接量成那个距离（列 `excess`，即超出量（excess）），并把最后 $1{,}000$ 步的训练损失印在旁边（列 `train loss`）。最后一行把速度网络读成方差保持路径上的一个噪声预测器：`eps_from_velocity` 把每个点移到对数信噪比相同的线性路径上，在那里询问速度网络，再用 `x0_eps` 把它的回答换成 $\hat{\boldsymbol\epsilon}$。

```{.python .input #gaussian-paths-the-loss-floor}
%%tab pytorch
@torch.no_grad()
def floor_and_excess(path, kind, net, x0, eps, t):
    """The floor E||target - E[target | x_t]||^2 with its standard error, and
    the network's loss minus the floor, E||net(x_t, t) - E[target | x_t]||^2."""
    x = path.sample(x0, t, eps)
    best = path.target(kind, *oracle(x, path.alpha(t), path.sigma(t)), t)
    err = ((path.target(kind, x0, eps, t) - best) ** 2).sum(1)
    out = torch.cat([net(x[i:i + 100_000], t[i:i + 100_000])  # in chunks
                     for i in range(0, len(x), 100_000)])
    return (err.mean().item(), err.std().item() / math.sqrt(len(err)),
            ((out - best) ** 2).sum(1).mean().item())

def eps_from_velocity(x, t):
    """ema_v as a noise predictor on the VP path, read at the linear-path
    time with the same alpha / sigma (the same posterior mean)."""
    c = 1 / (vp.alpha(t) + vp.sigma(t))
    t_lin, x_lin = c * vp.sigma(t), c[:, None] * x
    return linear.x0_eps('velocity', ema_v(x_lin, t_lin), x_lin, t_lin)[1]

n = 1_000_000
x0, eps = mix.sample(n), torch.randn(n, 2, device=device)
times = [torch.full((n,), t, device=device) for t in (0.1, 0.5, 0.9)]
times.append(torch.rand(n, device=device))             # t ~ U(0, 1)
print('target, path      t=0.1  t=0.5  t=0.9  t~U(0,1)    s.e.'
      '  train loss   excess')
for name, path, kind, net, losses in (
        ('noise, vp', vp, 'eps', ema_eps, losses_eps),
        ('velocity, linear', linear, 'velocity', ema_v, losses_v)):
    rows = [floor_and_excess(path, kind, net, x0, eps, t) for t in times]
    print(f'{name:16}' + ''.join(f'{r[0]:7.3f}' for r in rows[:3])
          + f'{rows[3][0]:10.3f}{rows[3][1]:8.4f}'
          + f'{losses[-1000:].mean().item():12.3f}{rows[3][2]:9.4f}')
floor, _, gap = floor_and_excess(vp, 'eps', eps_from_velocity, x0, eps,
                                 times[3])
print(f'velocity net read as a noise model on vp: loss {floor + gap:.3f},'
      f' excess {gap:.4f}')
```

```{.python .input #gaussian-paths-the-loss-floor}
%%tab jax
def floor_and_excess(path, kind, net, x0, eps, t):
    """The floor E||target - E[target | x_t]||^2 with its standard error, and
    the network's loss minus the floor, E||net(x_t, t) - E[target | x_t]||^2."""
    x = path.sample(x0, t, eps)
    best = path.target(kind, *oracle(x, path.alpha(t), path.sigma(t)), t)
    err = ((path.target(kind, x0, eps, t) - best) ** 2).sum(1)
    out = jnp.concatenate([net(x[i:i + 100_000], t[i:i + 100_000])  # chunks
                           for i in range(0, len(x), 100_000)])
    return (float(err.mean()), float(err.std()) / math.sqrt(len(err)),
            float(((out - best) ** 2).sum(1).mean()))

def eps_from_velocity(x, t):
    """ema_v as a noise predictor on the VP path, read at the linear-path
    time with the same alpha / sigma (the same posterior mean)."""
    c = 1 / (vp.alpha(t) + vp.sigma(t))
    t_lin, x_lin = c * vp.sigma(t), c[:, None] * x
    return linear.x0_eps('velocity', ema_v(x_lin, t_lin), x_lin, t_lin)[1]

n = 1_000_000
key, k_x0, k_eps, k_t = jax.random.split(key, 4)
x0, eps = mix.sample(k_x0, n), jax.random.normal(k_eps, (n, 2))
times = [jnp.full((n,), t) for t in (0.1, 0.5, 0.9)]
times.append(jax.random.uniform(k_t, (n,)))            # t ~ U(0, 1)
print('target, path      t=0.1  t=0.5  t=0.9  t~U(0,1)    s.e.'
      '  train loss   excess')
for name, path, kind, net, losses in (
        ('noise, vp', vp, 'eps', ema_eps, losses_eps),
        ('velocity, linear', linear, 'velocity', ema_v, losses_v)):
    rows = [floor_and_excess(path, kind, net, x0, eps, t) for t in times]
    print(f'{name:16}' + ''.join(f'{r[0]:7.3f}' for r in rows[:3])
          + f'{rows[3][0]:10.3f}{rows[3][1]:8.4f}'
          + f'{float(losses[-1000:].mean()):12.3f}{rows[3][2]:9.4f}')
floor, _, gap = floor_and_excess(vp, 'eps', eps_from_velocity, x0, eps,
                                 times[3])
print(f'velocity net read as a noise model on vp: loss {floor + gap:.3f},'
      f' excess {gap:.4f}')
```

$t = 0.1$ 处的底与单模式的解析估计相差在 $0.01$ 以内。沿路径，两个底朝相反方向变化：噪声底在 $t = 0$ 附近最大（那里很小的噪声与模式内部的方差无法区分），到 $t = 0.9$ 降到 $0.002$；速度底则在 $t = 0.9$ 升到 $\approx 9$，然后在 $t = 1$ 落到 $\operatorname{tr}\textrm{Cov}[\mathbf{x}_0]$（练习 :exref:`ex_gaussian-paths-loss-floor`）。对 $t \sim U(0, 1)$ 取平均后，两个底相差一个数量级（噪声为 $0.54$，速度为 $4.9$），原因是目标的缩放 $c_t^2$，以及两条路径的时钟不同。

两个训练好的网络都达到了各自的理论底：相对精确神谕的均方误差，噪声网络的超出量是 $0.0002$，速度网络是 $0.001$，都远低于底本身的蒙特卡洛（Monte Carlo）标准误。此外，把线性路径的速度网络经由 `eps_from_velocity` 当作方差保持路径上的噪声预测器来查询时，它得到与直接在方差保持噪声目标上训练的网络相同的损失（$0.540$）和超出量（$0.0002$）。两个网络学到的是同一个底层的后验均值。（原始的得分目标 $-\boldsymbol\epsilon/\sigma_t$ 会把噪声底除以 $\sigma_t^2$，并在 $t \to 0$ 时发散，这就是得分网络要把去噪得分匹配的目标乘上 $\sigma_t^2$、从而把它化成噪声预测的原因。）把这些学到的场变成样本，是 :numref:`sec_diffusion-integration` 的内容。

## 小结

高斯路径 $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ 在 $t = 0$ 的干净数据与 $t = 1$ 的高斯噪声之间插值，所有这样的路径共用一只由对数信噪比 $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ 给出的典范时钟。跨噪声水平做退火，化解了单一水平的两难：高噪声水平在被抹平的谷上建立起全局的模式权重，低噪声水平则把每个模式削尖。回归到逐样本的条件目标（$\mathbf{x}_0$、$\boldsymbol\epsilon$、$-\boldsymbol\epsilon/\sigma_t$、$\mathbf{v}$，或 $\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon$），是在训练网络输出给定 $\mathbf{x}_t$ 时相应的条件期望；由于五个目标都是 $\mathbf{x}_t$ 与 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 的仿射函数，一个训练好的预测器就在任何高斯路径上决定了全部五个。最后，每一个逐样本的回归目标都有正的损失底 $c_t^2\, \mathbb{E}\operatorname{tr}\textrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]$，它来自未被观测到的那一次噪声实现，因此预测器的准确程度要用高出这个底的超出损失来衡量，而不是用原始的训练损失。

## 练习

1. **从 $\mathbf{v}$ 到速度。** 在方差保持路径 $t = 0.5$ 的点 $\mathbf{x} = (0.5, -0.5)$ 上，$\alpha_t = 0.28$、$\sigma_t = 0.96$，正文印出了精确预测 $\hat{\mathbf{v}} = (-0.15, 0.88)$。
    1. 方差保持路径上 $\alpha_t^2 + \sigma_t^2 = 1$。证明 $\hat{\mathbf{x}}_0 = \alpha_t \mathbf{x} - \sigma_t \hat{\mathbf{v}}$ 以及 $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x} + \alpha_t \hat{\mathbf{v}}$，并手算出印出的 $\hat{\mathbf{x}}_0$ 与 $\hat{\boldsymbol\epsilon}$。把输入四舍五入到两位，大约会差 $0.01$。
    1. 写 $\alpha_t = \cos\phi_t$、$\sigma_t = \sin\phi_t$。证明速度是 $\mathbf{u}_t = \dot\phi_t\, \mathbf{v}$，因而 $\mathbf{v}$ 是按单位角度计的速度，并推出余弦路径上的因子 $2/\pi$。
    1. 对本节的方差保持路径，证明 $\dot\phi_t = \beta(t)\, \alpha_t / (2 \sigma_t)$。在 $t = 0.5$ 处求值，并由 $\hat{\mathbf{v}}$ 恢复印出的速度 $(-0.22, 1.29)$，误差不超过第一问的舍入。
   :exlabel:`ex_gaussian-paths-v-to-velocity`
1. **速度、噪声与干净点目标。** 在线性路径上，对 $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ 取后验均值。
    1. 证明边际速度既等于 $(\mathbf{x} - \hat{\mathbf{x}}_0)/t$，也等于 $(\hat{\boldsymbol\epsilon} - \mathbf{x})/(1 - t)$。
    1. 由第一问，$\hat{\mathbf{x}}_0$ 上的误差传到速度时要除以 $t$，$\hat{\boldsymbol\epsilon}$ 上的误差要除以 $1 - t$。每一种预测在路径的哪一端会成为速度的糟糕来源？这又怎样解释为什么噪声模型从不在 $\alpha = 0$ 处被查询？（:numref:`sec_mdl-flow-matching-transport` 的练习 :exref:`ex_mdl-flow-matching-transport-target-conditioning` 算清了余弦路径上各目标之间误差的传播。）
    1. 证明 $\mathbf{u}_{\boldsymbol\theta} = (\mathbf{x} - \hat{\mathbf{x}}_{0,\boldsymbol\theta})/t$ 的速度损失，等于干净点损失 $\mathbb{E}\|\hat{\mathbf{x}}_{0,\boldsymbol\theta} - \mathbf{x}_0\|^2$ 乘以权重 $1/t^2$；而 $\mathbf{u}_{\boldsymbol\theta} = (\hat{\boldsymbol\epsilon}_{\boldsymbol\theta} - \mathbf{x})/(1 - t)$ 的速度损失，等于噪声损失乘以权重 $1/(1 - t)^2$。相对于这两个不加权的损失，流匹配强调哪些时刻？
   :exlabel:`ex_gaussian-paths-prediction-targets`
1. [code] **损失底。** 使用 `oracle` 与 `floor_and_excess`。
    1. 在 $(0, 1)$ 的网格上，对 $t$ 画出线性路径上速度目标的底，以及方差保持路径上噪声目标的底。各自在哪里最大？印出的训练损失是 $1{,}000$ 个、每个 $512$ 点的小批量（minibatch）上的平均；由 `losses_v` 估计它的标准误，并与印出的训练损失和底之间的差距比较。
    1. 设 $\boldsymbol\Sigma$ 是混合的协方差矩阵（covariance matrix），特征值为 $\kappa_1, \kappa_2$。对具有这个协方差的高斯数据，证明线性路径在时刻 $t$ 的速度底是 $\sum_i \kappa_i / \big((1 - t)^2 \kappa_i + t^2\big)$。把这条曲线加到图上，并解释它为什么不能低于混合的底。为什么两条底在路径的两端一致？
    1. 得分目标 $-\boldsymbol\epsilon/\sigma_t$ 的底，是噪声目标的底除以 $\sigma_t^2$。在方差保持路径的 $t = 0.01$、$0.1$ 和 $0.5$ 处求它的值，并解释为什么没有网络在 $t$ 均匀取自 $(0, 1)$ 时训练这个目标。
    1. 噪声模型的训练损失大约是速度模型的十分之一。它是更好的模型吗？在方差保持的时刻 $t \in \{0.1, 0.5, 0.9\}$，用同一个单位 $\mathbb{E}\|\hat{\mathbf{x}}_0 - \hat{\mathbf{x}}_0^\star\|^2$ 测量每个网络相对神谕的误差，其中 $\hat{\mathbf{x}}_0^\star$ 来自 `oracle`。用 `vp.x0_eps` 换算 `ema_eps`，用 `eps_from_velocity` 再接 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon})/\alpha_t$ 换算 `ema_v`。用正文中的因子 $c_t$ 解释原始损失为什么差这么多。哪一种比较给两个模型排序：原始损失、它们高出底的超出量，还是同一个单位下的误差？

*第 (d) 问改编自 CMU 10-799 的 [作业 2](https://kellyyutonghe.github.io/10799S26/assets/pdf/hw2.pdf)（2026 年春季），第 3(a) 题。*
   :exlabel:`ex_gaussian-paths-loss-floor`
1. **高维中的阶梯间距。** ● 设数据是 $\mathbb{R}^d$ 原点处的一个单点，于是 $p_{\tilde\sigma} = \mathcal{N}(\mathbf{0}, \tilde\sigma^2 \mathbf{I})$，并设阶梯是公比 $q = \tilde\sigma_{i-1}/\tilde\sigma_i > 1$ 的几何阶梯。
    1. 证明对 $\mathbf{x} \sim p_{\tilde\sigma}$，$r = \|\mathbf{x}\|$ 满足 $\mathbb{E}[r^2] = d\tilde\sigma^2$ 与 $\textrm{Var}[r^2] = 2d\tilde\sigma^4$，并由此得出：$d$ 很大时，$r$ 近似为 $\mathcal{N}(\tilde\sigma\sqrt d, \tilde\sigma^2/2)$。
    1. 一条带着 $p_{\tilde\sigma_{i-1}}$ 的样本离开第 $i - 1$ 档的链，进入第 $i$ 档时，其半径以很高的概率落在 $\tilde\sigma_{i-1}(\sqrt d \pm 3/\sqrt 2)$ 里。证明 $p_{\tilde\sigma_i}$ 放在这个区间上的质量是 $\Phi\big(\sqrt{2d}(q - 1) + 3q\big) - \Phi\big(\sqrt{2d}(q - 1) - 3q\big)$，其中 $\Phi$ 是标准正态分布函数。质量接近零，为什么意味着这条链是在网络几乎没见过训练输入的地方开始这一档？
    1. :citet:`Song.Ermon.2020` 选取 $q$，使这个质量大约是二分之一。在 $d = 3072$、即 CIFAR-10 图像的维数上解出 $q$，并数一数从 $\tilde\sigma = 50$ 降到 $0.01$ 有多少档。与他们 CIFAR-10 模型的 $232$ 档比较。
    1. 最粗的一档也必须粗到能把模式合并。两个等权高斯分量位于 $\pm\mu$、方差为 $v$ 时，恰好在 $\mu^2 \le v$ 时只有一个模式（:numref:`sec_mdl-fokker-planck-probability-flow` 的练习 :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`）。用这个判据估计混合下方两个模式合并时的噪声水平，并与阶梯最顶档的 $3$ 比较。
   :exlabel:`ex_gaussian-paths-ladder-spacing`

:begin_tab:`pytorch`
5. [code] **精确最优会记住。** 有限训练集本身是一个分布，即一堆点质量的混合，它的精确速度场是已知的。:citet:`Bertrand.Gagneux.Massias.ea.2025` 的出发点是：从噪声出发跟着这个场走，会复现训练点；他们问的是，训练出的网络为什么反而会泛化（generalize）。
    1. 从混合中抽 $64$ 个点，并用只从这些点里抽的批量，以 `regression_loss(linear, 'velocity')` 训练 `TimeMLP(256, 3)`。
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)` 是经验分布（empirical distribution）（还要传入 `device`），它的 `velocity` 方法是 $t > 0$ 时的精确场。从同样的 $2{,}000$ 个标准高斯起点出发，跟着它和训练好的网络走，用 $100$ 步直线 $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$，时刻为 $t = 1, 0.99, \ldots, 0.01$。对两组样本，都画出到最近训练点的距离的直方图。
    1. 哪一个场复现训练集，哪一个产生新的点？Bertrand 等人认为，使网络泛化的并不是回归目标里的噪声。用 $1{,}024$ 个训练点重复前两问，并描述两张直方图怎样变化。
   :exlabel:`ex_gaussian-paths-memorization`
:end_tab:

:begin_tab:`jax`
5. [code] **精确最优会记住。** 有限训练集本身是一个分布，即一堆点质量的混合，它的精确速度场是已知的。:citet:`Bertrand.Gagneux.Massias.ea.2025` 的出发点是：从噪声出发跟着这个场走，会复现训练点；他们问的是，训练出的网络为什么反而会泛化。
    1. 从混合中抽 $64$ 个点，并用只从这些点里抽的批量，以 `regression_loss(linear, 'velocity')` 训练 `TimeMLP(256, 3)`。
    1. `d2l.GaussianMixture(points.tolist(), [1/64] * 64, 0.0)` 是经验分布，它的 `velocity` 方法是 $t > 0$ 时的精确场。从同样的 $2{,}000$ 个标准高斯起点出发，跟着它和训练好的网络走，用 $100$ 步直线 $\mathbf{x} \leftarrow \mathbf{x} - \mathbf{u}_t(\mathbf{x})/100$，时刻为 $t = 1, 0.99, \ldots, 0.01$。对两组样本，都画出到最近训练点的距离的直方图。
    1. 哪一个场复现训练集，哪一个产生新的点？Bertrand 等人认为，使网络泛化的并不是回归目标里的噪声。用 $1{,}024$ 个训练点重复前两问，并描述两张直方图怎样变化。
   :exlabel:`ex_gaussian-paths-memorization`
:end_tab:

[讨论](https://d2l.discourse.group/t/36888)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17.2]{.kicker}

高斯概率路径：扩散与流匹配（Gaussian Probability Paths: Diffusion and Flow Matching）<br>**方差保持、线性与余弦调度 · 对数信噪比时钟 · 退火 Langevin 阶梯 · 条件流匹配 · 目标词典 · 损失底**
:::
:::

::: {.slide title="为什么需要连续的噪声水平（Why We Need a Continuum of Noise Levels）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **高噪声（$\sigma \gg s$）决定全局权重：** 高斯模糊填上模式之间 $10\text{--}12$ 奈特（nat）的谷之后，轨迹（trajectory）建立起真实的 $0.5 / 0.3 / 0.2$ 模式比例。
- **低噪声（$\sigma \ll s$）分辨局部几何：** $\sigma \to 0$ 时 $\nabla\log p_\sigma \to \nabla\log p$，把点紧紧拉向每个模式的中心。
- **用一条连续路径统一：** 在 $t \in [0, 1]$ 上插值 $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$，并训练**一个时间条件网络**覆盖所有尺度。
:::

::: {.col .fig .big}
@fig:ch17-diff-continuum-scales
:::
:::
:::

::: {.slide title="精确得分上的退火 Langevin 动力学（Annealed Langevin Dynamics on Exact Scores）"}
[训练之前的概念验证]{.kicker}

在训练任何网络之前，我们用混合的精确得分 $\nabla \log p_{\tilde\sigma}$，沿一条 10 档噪声水平 $\tilde\sigma_i \in [3.0, 0.05]$ 的几何阶梯做多尺度退火（每档 $100$ 步，步长 $h_i = 0.1\tilde\sigma_i^2$）：

::: {.cols .vc}
::: {.col}
- **单一细档（在 $\tilde\sigma = 0.05$ 上 $1{,}000$ 步）：** 链困在初始模式里，返回相等的权重 $\approx [0.33, 0.33, 0.33]$。
- **十档退火（$10 \times 100$ 步）：** 粗档跨过被抹平的谷混合，细档把每个模式削尖，在 $\pm 0.03$ 以内恢复 $[0.50, 0.30, 0.20]$，游离点约 $1.5\%$。
- **为什么从阶梯改成连续路径：** 在高维里手工调离散档 $\tilde\sigma_i$ 和步长 $h_i$ 很脆弱；连续路径 $t \in [0, 1]$ 用一条光滑的常微分方程（ordinary differential equation, ODE）或随机微分方程（stochastic differential equation, SDE）替换这架阶梯。
:::

::: {.col .fig}
@!gaussian-paths-annealing-through-noise-levels
:::
:::
:::

::: {.slide title="高斯概率路径：方差爆炸、方差保持与线性（Gaussian Probability Paths: VE, VP, and Linear）"}
[前向插值调度]{.kicker}

方差爆炸路径 $\tilde{\mathbf{x}}_t = \mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ 会让输入范数增大五十倍，而现代调度在噪声 $\sigma_t$ 增长时缩小信号系数 $\alpha_t$，使输入保持 $O(1)$：

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon, \qquad t \in [0, 1]$$

- **方差保持（VP / DDPM）：** 用线性噪声速率 $\beta(t) = 0.1 + 19.9t$ 强制 $\alpha_t^2 + \sigma_t^2 = 1$：
  $$\bar\alpha_t = \alpha_t^2 = \exp\!\Big(-\int_0^t \beta(r)\,dr\Big)$$
- **线性路径（流匹配 / 整流流）：** 在 $t \in [0, 1]$ 上以恒定速度用直线把 $\mathbf{x}_0$ 接到 $\boldsymbol\epsilon$：$\alpha_t = 1 - t$，$\sigma_t = t$。
:::

::: {.col .fig}
![](../img/mdl-diffusion-paths.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="共用的时钟：对数信噪比（The Shared Clock: Log Signal-to-Noise Ratio）"}
[各调度之间的等价]{.kicker}

::: {.cols .vc}
::: {.col}
$$\lambda_t = \log\!\left(\frac{\alpha_t^2}{\sigma_t^2}\right), \qquad c\,\mathbf{x}_t = (1 - t_{\textrm{lin}})\,\mathbf{x}_0 + t_{\textrm{lin}}\,\boldsymbol\epsilon$$

- **精确重缩放到线性路径：** 把 $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol\epsilon$ 除以 $\alpha_t + \sigma_t$（$c = 1/(\alpha_t + \sigma_t)$），就落到线性路径的 $t_{\textrm{lin}} = \sigma_t/(\alpha_t + \sigma_t)$ 上，对数信噪比 $\lambda_t$ 相同。
- **调度等于时间重参数化（time reparameterization）：** 所有高斯路径走过的，是由 $\lambda \in (-\infty, +\infty)$ 编号的同一族分布，差别只在时钟的快慢。
:::

::: {.col .fig}
@fig:ch17-diff-log-snr-clock
:::
:::
:::

::: {.slide title="在代码里比较方差保持、线性与余弦时钟（Comparing VP, Linear, and Cosine Clocks in Code）"}
[调度的步调]{.kicker}

在 $t \in \{0.1, 0.5, 0.9\}$ 上计算 `GaussianPath.vp()` 与 `GaussianPath.linear()`，可以看出它们把时间分配到对数信噪比上的方式差多少：

@gaussian-paths-signal-noise-and-the-log-snr-clock-1

::: {.d2l-note}
**Nichol 与 Dhariwal（2021）为什么引入余弦调度：** 线性 $\beta$ 的方差保持路径在 $t \approx 0.26$ 穿过 $\lambda_t = 0$（信号与噪声相等），把 $74\%$ 的时间花在噪声占优之处。**余弦路径** $\alpha_t \approx \cos(\pi t / 2)$ 把对数信噪比的下降在 $[0, 1]$ 上铺得均匀得多。
:::
:::

::: {.slide title="DDPM 马尔可夫链是网格上的方差保持路径（The DDPM Markov Chain Is the VP Path on a Grid）"}
[离散时间的前向过程]{.kicker}

Ho 等人（2020）把 DDPM 定义成一条 $T$ 步的马尔可夫链，每一步 $k = 1, \ldots, T$ 把状态缩小 $\sqrt{1 - \beta_k}$，并注入独立高斯噪声 $\sqrt{\beta_k}\,\boldsymbol\epsilon_k$：

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_k = \sqrt{1 - \beta_k}\,\mathbf{x}_{k-1} + \sqrt{\beta_k}\,\boldsymbol\epsilon_k$$

- **$k$ 步边际的闭式：** 独立高斯的方差相加，把 $k$ 步叠缩成从 $\mathbf{x}_0$ 出发的一次抽取，其中 $\bar\alpha_k = \prod_{j=1}^k (1 - \beta_j)$：
  $$\mathbf{x}_k = \sqrt{\bar\alpha_k}\,\mathbf{x}_0 + \sqrt{1 - \bar\alpha_k}\,\boldsymbol\epsilon$$
- **不模拟链的训练：** 训练从不模拟 $k$ 个顺序的步——任何一个 $\mathbf{x}_k$ 都在 $O(1)$ 时间内从 $(\mathbf{x}_0, \boldsymbol\epsilon)$ 抽出。
:::

::: {.col .fig}
![](../img/mdl-diffusion-forward-reverse.svg){.nostretch width=100%}

@!gaussian-paths-the-chain-view-1
:::
:::
:::

::: {.slide title="条件速度与边际速度场（Conditional Velocity vs. Marginal Velocity Fields）"}
[流匹配的表述]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\big[\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon \,\big|\, \mathbf{x}_t = \mathbf{x}\big] = \dot\alpha_t \hat{\mathbf{x}}_0(\mathbf{x}) + \dot\sigma_t \hat{\boldsymbol\epsilon}(\mathbf{x})$$

- **条件速度 $\dot{\mathbf{x}}_t = \dot\alpha_t\mathbf{x}_0 + \dot\sigma_t\boldsymbol\epsilon$：** 单对样本的速度（线性路径上是 $\boldsymbol\epsilon - \mathbf{x}_0$）；不同对的弦在整个空间里相交。
- **边际速度场 $\mathbf{u}_t(\mathbf{x})$：** 所有穿过 $(\mathbf{x}, t)$ 的轨迹的后验平均速度，定义一个输运 $p_t$ 的单值向量场（vector field）。
:::

::: {.col .fig}
@fig:ch17-diff-cond-vs-marg-vel
:::
:::
:::

::: {.slide title="画出条件场与边际场（Visualizing Conditional vs. Marginal Fields）"}
[二维混合上的几何蓝图]{.kicker}

在我们的三模式混合上，单点的条件路径 $p_t(\mathbf{x} \mid \mathbf{x}_0)$ 和完整的边际速度场 $\mathbf{u}_t(\mathbf{x})$ 都可以用闭式画出来：

::: {.cols .vc}
::: {.col}
- **(a) 条件路径：** 对单个数据点 $\mathbf{x}_0$，以 $\alpha_t\mathbf{x}_0$ 为心、半径 $2\sigma_t$ 向外扩的圆。
- **(b) 边际密度 $p_t$：** $t$ 从 $0$ 到 $1$，三个尖锐的模式并成一个单位高斯 $\mathcal{N}(\mathbf{0}, \mathbf{I})$。
- **(c) 条件场 $-(\mathbf{x} - \mathbf{x}_0)/t$：** 直指那一个训练样本 $\mathbf{x}_0$。
- **(d) 边际场 $-\mathbf{u}_t(\mathbf{x})$：** 对所有可能的干净点按 $p(\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x})$ 加权平均，光滑地指向三个模式。
:::

::: {.col .fig}
![](../img/mdl-diffusion-blueprint.svg){.nostretch width=70%}
:::
:::
:::

::: {.slide title="条件流匹配（CFM）回归（Conditional Flow Matching (CFM) Regression）"}
[不必知道边际场的训练]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}_{t, \mathbf{x}_0, \boldsymbol\epsilon}\big[\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - (\dot\alpha_t \mathbf{x}_0 + \dot\sigma_t \boldsymbol\epsilon)\|^2\big] = \mathbb{E}_{t, \mathbf{x}_t}\big[\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - \mathbf{u}_t(\mathbf{x}_t)\|^2\big] + C$$

- **条件流匹配恒等式（Lipman 等人，2022）：** 对 $\mathbf{x}_t$ 取条件，把损失拆成边际场的误差，加上一个不依赖 $\boldsymbol\theta$ 的方差底 $C$。
- **梯度相同：** 因为 $\nabla_{\boldsymbol\theta} C = \mathbf{0}$，在随机对 $(\mathbf{x}_0, \boldsymbol\epsilon)$ 上的随机梯度下降（stochastic gradient descent, SGD），与回归到未知神谕 $\mathbf{u}_t(\mathbf{x}_t)$ 有完全相同的期望梯度。
:::

::: {.col .fig}
@fig:ch17-diff-cfm-identity
:::
:::
:::

::: {.slide title="五行代码训练一个速度网络（Training a Velocity Network in Five Lines of Code）"}
[实现与收敛]{.kicker}

在线性路径上训练 `TimeMLP(256, 3)`，每次新抽 $512$ 个混合点的批量、均匀时间 $t \sim U(0, 1)$ 和噪声 $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$，共 $40{,}000$ 步 Adam：

::: {.cols .vc}
::: {.col}
- **逐样本目标：** 在线性路径上，`path.target('velocity', x0, eps, t)` 就是 `eps - x0`。
- **正弦时间特征：** `TimeMLP` 把 $t \in [0, 1]$ 嵌在从 $1$ 到 $64\,\text{rad}$ 的几何频率上，使相邻的噪声水平仍然分得开。
- **损失为什么平在 $4.9$ 附近？** 训练曲线迅速下降，然后在远高于零的地方变平——不是训练停住了，而是因为不可约的方差底 $C$。
:::

::: {.col .fig}
@!gaussian-paths-conditional-targets-and-marginal-fields
:::
:::
:::

::: {.slide title="目标词典：一个神谕的五种看法（The Target Dictionary: Five Views of One Oracle）"}
[得分、噪声、干净点、v 与速度]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_t = \alpha_t \hat{\mathbf{x}}_0(\mathbf{x}_t) + \sigma_t \hat{\boldsymbol\epsilon}(\mathbf{x}_t)$$

- **一个后验神谕，五种坐标：** 条件期望是线性的，所以后验均值 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 与 $\hat{\boldsymbol\epsilon} = \mathbb{E}[\boldsymbol\epsilon \mid \mathbf{x}_t]$ 决定全部五个目标：
  - **得分：** $\nabla\log p_t(\mathbf{x}_t) = -\hat{\boldsymbol\epsilon}/\sigma_t$
  - **角速度：** $\hat{\mathbf{v}} = \alpha_t\hat{\boldsymbol\epsilon} - \sigma_t\hat{\mathbf{x}}_0$
  - **边际速度：** $\mathbf{u}_t = \dot\alpha_t\hat{\mathbf{x}}_0 + \dot\sigma_t\hat{\boldsymbol\epsilon}$
:::

::: {.col .fig}
@fig:ch17-diff-target-dictionary
:::
:::
:::

::: {.slide title="跨路径的得分–速度恒等式（The Score–Velocity Identity Across Paths）"}
[把得分模型与流匹配接起来]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{u}_t(\mathbf{x}) = \frac{\dot\alpha_t}{\alpha_t}\,\mathbf{x} - \Big(\sigma_t\dot\sigma_t - \sigma_t^2\frac{\dot\alpha_t}{\alpha_t}\Big)\nabla_{\mathbf{x}} \log p_t(\mathbf{x})$$

- **线性路径（$\alpha_t = 1 - t, \sigma_t = t$）：** $\mathbf{u}_t(\mathbf{x}) = \hat{\boldsymbol\epsilon} - \hat{\mathbf{x}}_0 = -\frac{\mathbf{x} + t\nabla\log p_t(\mathbf{x})}{1 - t}$。
- **方差保持路径（$\alpha_t^2 + \sigma_t^2 = 1$）：** $\mathbf{u}_t(\mathbf{x}) = -\frac{1}{2}\beta(t)\big(\mathbf{x} + \nabla\log p_t(\mathbf{x})\big)$。
- **要点：** 流匹配的速度网络与基于得分的扩散模型，学的是同一个对象，只是坐标不同。
:::

::: {.col .fig}
@fig:ch17-diff-score-velocity-id
:::
:::
:::

::: {.slide title="在单个点上核对目标词典（Verifying the Target Dictionary at a Single Point）"}
[代码里的跨路径换算]{.kicker}

在方差保持路径 $t = 0.5$ 的 $\mathbf{x} = (0.5, -0.5)$ 上（$\alpha_t = 0.28, \sigma_t = 0.96$），我们向混合的精确 `oracle` 查询全部五个目标，并把该点换算到线性路径上：

@!gaussian-paths-four-targets-one-oracle-3
:::

::: {.slide title="实际的数值条件：哪个目标配哪条路径（Practical Conditioning: Which Target Fits Which Path?）"}
[数值与加权上的差别]{.kicker}

::: {.cols .vc}
::: {.col}
- **纯噪声处的除零奇异（$\alpha_1 = 0$）：** 噪声预测（`'eps'`）用 $\hat{\mathbf{x}}_0 = (\mathbf{x}_t - \sigma_t\hat{\boldsymbol\epsilon})/\alpha_t$ 重建，在到达精确纯噪声的调度上要除以 $\alpha_t \to 0$（因此 `'eps'` 需要 $\alpha_1 \approx 0.007 > 0$ 的方差保持路径）。
- **良态的速度与 $\mathbf{v}$-预测：** 线性速度（$\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\hat{\mathbf{u}}$）和余弦 $\mathbf{v}$-预测（$\hat{\mathbf{x}}_0 = \alpha_t\mathbf{x}_t - \sigma_t\hat{\mathbf{v}}$）重建 $\hat{\mathbf{x}}_0$ 时不用除以 $\alpha_t$。
:::

::: {.col .fig .big}
@fig:ch17-diff-target-conditioning
:::
:::
:::

::: {.slide title="DDPM 的简单损失与得分匹配的加权（DDPM's Simple Loss vs. Score Matching Weighting）"}
[历史上的统一]{.kicker}

每一个里程碑式的生成扩散家族，都对应着选定一条路径、词典里的一个目标，以及一种时间加权：

| 生成模型家族 | 前向路径 | 回归目标 | 与去噪得分匹配的关系 |
| :--- | :--- | :--- | :--- |
| **NCSN**（噪声条件得分网络；Song 与 Ermon，2019） | 方差爆炸（$\alpha_t = 1, \tilde\sigma_i$） | 得分 $-\boldsymbol\epsilon/\tilde\sigma_i$ | 乘以 $\tilde\sigma_i^2$，使损失成为 $\mathbb{E}\|\tilde\sigma_i\mathbf{s}_{\boldsymbol\theta} + \boldsymbol\epsilon\|^2$ |
| **DDPM**（Ho 等人，2020） | 方差保持（$\alpha_t^2 + \sigma_t^2 = 1$） | 噪声 $\boldsymbol\epsilon$ | $L_{\textrm{simple}} = \mathbb{E}\|\boldsymbol\epsilon - \boldsymbol\epsilon_{\boldsymbol\theta}(\mathbf{x}_t, t)\|^2 = \mathbb{E}\big[\sigma_t^2\|\mathbf{s}_{\boldsymbol\theta} + \boldsymbol\epsilon/\sigma_t\|^2\big]$ |
| **$\mathbf{v}$-预测**（Salimans 与 Ho，2022） | 余弦方差保持（$\cos\frac{\pi t}{2}$） | 角速度 $\mathbf{v} = \alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ | 等于 $(2/\pi)\,\mathbf{u}_t$；在 $\alpha_1 = 0$ 处仍良态 |
| **流匹配**（Lipman 等人，2022） | 线性（$1 - t, t$） | 速度 $\boldsymbol\epsilon - \mathbf{x}_0$ | 等于 $\frac{1}{(1-t)^2}\|\hat{\boldsymbol\epsilon} - \boldsymbol\epsilon\|^2$；沿直线速度恒定 |
:::

::: {.slide title="目标与时间上的解析损失底（Analytical Loss Floors Across Targets and Times）"}
[训练损失为什么到不了零]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathrm{floor}(t) = c_t^2\,\mathbb{E}\big[\operatorname{tr}\mathrm{Cov}[\mathbf{x}_0 \mid \mathbf{x}_t]\big]$$

- **每个目标在 $\mathbf{x}_t$ 固定时都是 $c_t\mathbf{x}_0 + f(\mathbf{x}_t)$：** 因此每个目标不可约的损失底，是 $c_t^2$ 乘以后验协方差的迹。
- **解释 $9\times$ 的平台差距（$4.91$ 对 $0.54$）：** 线性速度（$c_t = -1/t$）平在 $\approx 4.91$，方差保持的噪声（$c_t = -\alpha_t/\sigma_t$）平在 $\approx 0.54$：目标被不同的 $c_t^2$ 缩放，两条路径又跑在不同的时钟上。
:::

::: {.col .fig}
@fig:ch17-diff-loss-floors
:::
:::
:::

::: {.slide title="测量高出精确神谕之底的超出损失（Measuring Excess Loss Above the Exact Oracle Floor）"}
[核对跨路径等价]{.kicker}

用 $10^6$ 次蒙特卡洛抽取，我们把训练好的线性速度网络（`ema_v`）和方差保持噪声网络（`ema_eps`）的损失，拆成精确的神谕底，加上网络的超出误差 $\mathbb{E}\|\text{net} - \text{oracle}\|^2$：

@!gaussian-paths-the-loss-floor

::: {.d2l-note}
**两个网络学到的是完全相同的后验均值：** 它们高出神谕的超出误差 $\le 0.001$（小于蒙特卡洛标准误），而把线性路径的速度网络经由 `eps_from_velocity` 当作方差保持噪声预测器来查询，与 `ema_eps` 在四位小数上一致（损失 $0.540$，超出量 $0.0002$）。
:::
:::

::: {.slide title="陷阱：跨目标比较原始训练损失（Pitfall: Comparing Raw Training Losses Across Targets）"}
[实践中的诊断]{.kicker}

因为损失底随 $c_t^2$ 缩放，扩散与流匹配里的原始训练损失带着三个反直觉的诊断陷阱：

- **陷阱 1：平台高 $\neq$ 欠拟合（underfitting）：** 平在 $4.9$ 的速度流匹配损失，和平在 $0.54$ 的 DDPM 噪声损失，*都*在贝叶斯最优（Bayes-optimal）神谕的 $0.001$ 以内。
- **陷阱 2：原始损失更低 $\neq$ 模型更好：** $4.9$ 与 $0.54$ 之间的 $9\times$ 来自放大因子 $c_t^2$（$1/t^2$ 对 $\alpha_t^2/\sigma_t^2$），以及两条路径不同的时钟。在不同目标或调度上训练的模型，必须在**同一个目标单位**里比较（例如在配平的对数信噪比 $\lambda$ 上比较 $\mathbb{E}\|\hat{\mathbf{x}}_0 - \mathbf{x}_0\|^2$），或者用样本质量比较。
- **陷阱 3：有限数据集上的记忆：** $N$ 个点的小数据集上的经验最优，是 $N$ 个 Dirac $\delta$ 质量的精确后验均值，它会逐字记住训练样本（练习 17.2.5）；神经网络之所以泛化，是因为架构上的归纳偏置（inductive bias）把速度场在空间里抹平。
:::

::: {.slide title="概念核对：对数信噪比时钟与目标换算（Concept Check: Log-SNR Clock & Target Conversions）"}
[检查你的理解]{.kicker}

检验你对高斯概率路径和目标词典的掌握：

1. **一半信号、一半噪声的时刻（$\lambda_t = 0$）：** 在线性路径上，以及在 $\log \bar\alpha_t = -(0.1t + 9.95t^2)$ 的方差保持路径上，$t \in [0, 1]$ 的哪个时刻信号方差等于噪声方差（$\alpha_t^2 = \sigma_t^2$，因而 $\lambda_t = 0$）？
2. **跨路径重缩放：** 在 $t = 0.5$，方差保持路径有 $\alpha_{0.5} = 0.28$、$\sigma_{0.5} = 0.96$。哪个线性路径时刻 $t_{\textrm{lin}}$ 有相同的对数信噪比？方差保持路径上的点 $\mathbf{x}_{0.5}$ 必须乘上哪个标量 $c$，才能落到线性路径上？
3. **端点的噪声底：** 在二维混合（$d = 2$）上，为什么方差保持的噪声预测底在 $t \to 0$ 时趋于 $2$，在 $t \to 1$ 时趋于 $0$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **线性：** $1 - t = t \implies \mathbf{t = 0.50}$。**方差保持：** $\bar\alpha_t = 0.5 \implies 0.1t + 9.95t^2 = \log 2 \approx 0.693 \implies \mathbf{t \approx 0.26}$（方差保持把 $74\%$ 的时间花在噪声占优的区间）。
2. **配平的线性时刻：** $t_{\textrm{lin}} = \frac{\sigma}{\alpha + \sigma} = \frac{0.96}{0.28 + 0.96} \approx \mathbf{0.773}$，重缩放因子 $c = \frac{1}{\alpha + \sigma} = \frac{1}{1.24} \approx \mathbf{0.806}$。
3. $t \to 1$ 时 $\mathbf{x}_t \approx \boldsymbol\epsilon$，所以 $\boldsymbol\epsilon$ 几乎精确已知（$\text{floor} \to \mathbf{0}$）。$t \to 0$ 时，微小噪声 $\sigma_t\boldsymbol\epsilon$ 与模式内部的散布无法区分，于是 $\hat{\boldsymbol\epsilon} \to \mathbf{0}$，而 $\mathbb{E}\|\boldsymbol\epsilon - \mathbf{0}\|^2 = d = \mathbf{2}$。
:::
:::

::: {.slide title="小结：高斯路径与等价目标（Summary: Gaussian Paths and Equivalent Targets）"}
[要点]{.kicker}

| 概念 / 路径 | 数学定义 | 关键性质 / 不变量 | 在扩散中的实际角色 |
| :--- | :--- | :--- | :--- |
| **方差保持（VP）** | $\mathbf{x}_t = \sqrt{\bar\alpha_t}\mathbf{x}_0 + \sqrt{1 - \bar\alpha_t}\boldsymbol\epsilon$ | $\alpha_t^2 + \sigma_t^2 = 1$；网格上的离散 DDPM 链 | 让单位方差的输入保持单位方差；$\alpha_1 \approx 0.007 > 0$ |
| **线性路径（流匹配）** | $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\boldsymbol\epsilon$ | 直线条件路径；速度 $\boldsymbol\epsilon - \mathbf{x}_0$ | 以恒定速度到达精确纯噪声 $(\alpha_1 = 0, \sigma_1 = 1)$ |
| **对数信噪比时钟** | $\lambda_t = \log(\alpha_t^2 / \sigma_t^2)$ | 从 $+\infty$ 单调降到 $-\infty$ | 用 $c = 1/(\alpha_t + \sigma_t)$ 把所有高斯路径对齐的典范时钟 |
| **条件流匹配** | $\mathbb{E}\big[\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t) - (\dot\alpha_t\mathbf{x}_0 + \dot\sigma_t\boldsymbol\epsilon)\|^2\big]$ | 等于边际误差 $\mathbb{E}\|\mathbf{u}_{\boldsymbol\theta} - \mathbf{u}_t\|^2 + C$ | 从逐样本的对学到边际速度 $\mathbf{u}_t(\mathbf{x})$ |
| **目标词典** | $\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon}, \nabla \log p_t, \hat{\mathbf{v}}, \mathbf{u}_t$ | 全都是 $\mathbf{x}_t$ 与 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t]$ 的仿射函数 | 在目标与调度之间换算任何一个训练好的预测器 |
| **不可约损失底** | $c_t^2\,\mathbb{E}[\operatorname{tr}\mathrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t)]$ | $\approx 0.54$（方差保持噪声）对 $\approx 4.9$（线性速度） | 解释很高的损失平台；按高出底的超出量给模型排序 |
:::
