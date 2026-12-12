# 采样器、反演与编辑（Samplers, Inversion and Editing）
:label:`sec_diffusion-samplers`

扩散采样器的每一步都把得分（score）或速度（velocity）网络求值一次，因此生成一幅图像的计算代价随步数线性增长。在 :numref:`sec_diffusion-images` 里，概率流常微分方程的 50 步 Euler 以二十分之一的代价接近了 1,000 步祖先链的 Fréchet 距离（Fréchet distance, FD）。因为 :numref:`sec_diffusion-gaussian-paths` 的训练回归只依赖于 $\mathbf{x}_t$ 在单个时刻 $t$ 的边缘分布，而不依赖于多步联合分布，一个训练好的网络就支撑起一族连续的随机与确定性逆向过程 :cite:`Song.Meng.Ermon.2020`。

本节我们推导*去噪扩散隐式模型*（denoising diffusion implicit model, DDIM）族，说明它的确定性成员（$\eta = 0$）与概率流常微分方程在 $(\bar{\mathbf{x}}, \bar\sigma)$ 坐标里的 Euler 法重合，并在不同的步数预算与时间网格上比较一阶（Euler/DDIM）、二阶（Heun）与多步（Adams--Bashforth / DPM-Solver++）求解器。最后，我们利用确定性常微分方程的可逆性做图像到噪声的反演（inversion）、潜在插值（latent interpolation）、部分加噪编辑，以及零样本图像补全（zero-shot inpainting）。

```{.python .input #samplers-samplers-inversion-and-editing}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #samplers-samplers-inversion-and-editing}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #samplers-samplers-inversion-and-editing-1}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

## 确定性采样器与随机采样器（Deterministic and Stochastic Samplers）

:numref:`sec_diffusion-integration` 的两种采样器，祖先链与 Euler 法，以同样的方式读取网络，尽管一个在每一步加入新鲜噪声，另一个一点也不加。在高斯路径的一点 $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$ 上，网络给出干净点的估计 $\hat{\mathbf{x}}_0$ 和噪声的估计 $\hat{\boldsymbol\epsilon}$，而二者互相决定：

$$\hat{\mathbf{x}}_0 = \frac{\mathbf{x}_t - \sigma_t \hat{\boldsymbol\epsilon}}{\alpha_t}.$$
:eqlabel:`eq_diffusion-x0-hat`

无论网络被训练来预测什么，`d2l.make_pred`（:numref:`sec_diffusion-integration`）都把它变成函数 `pred(x, alpha, sigma)`，在任意噪声水平上返回这一对，而本节的采样器不读取别的东西。

### DDIM 族与 Euler 法（The DDIM Family and Euler's Method）

取时刻 $t$ 和更早的时刻 $s < t$。从 $t$ 到 $s$ 的采样器步必须把一个像 $\mathbf{x}_t$ 那样分布的点变成像 $\mathbf{x}_s$ 那样分布的点；回归除此之外不加约束。写下 $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$，选取噪声尺度 $\tilde\sigma$，介于 $0$ 与 $\sigma_s$ 之间，并令

$$\mathbf{x}_s = \alpha_s \mathbf{x}_0 + \sqrt{\sigma_s^2 - \tilde\sigma^2}\, \boldsymbol\epsilon + \tilde\sigma\, \boldsymbol\xi, \qquad \boldsymbol\xi \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),$$
:eqlabel:`eq_diffusion-ddim-family`

其中 $\boldsymbol\xi$ 与 $\boldsymbol\epsilon$ 独立。两个噪声方差加起来是 $\sigma_s^2$，因此给定 $\mathbf{x}_0$，$\mathbf{x}_s$ 对每一个 $\tilde\sigma$ 都有正确的分布，又因为 $\boldsymbol\epsilon = (\mathbf{x}_t - \alpha_t \mathbf{x}_0) / \sigma_t$，每一个 $\tilde\sigma$ 都定义了从 $\mathbf{x}_t$ 到 $\mathbf{x}_s$ 的一步。采样器用网络的估计代替 $\mathbf{x}_0$ 和 $\boldsymbol\epsilon$：

$$\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sqrt{\sigma_s^2 - \tilde\sigma^2}\, \hat{\boldsymbol\epsilon} + \tilde\sigma\, \boldsymbol\xi.$$
:eqlabel:`eq_diffusion-ddim-step`

这一步把预测的干净点连同预测的噪声一起移到水平 $s$，并用新鲜噪声替换掉该噪声的一部分。:citet:`Song.Meng.Ermon.2020` 用强度 $\eta \geq 0$ 度量新鲜的那一部分，

$$\tilde\sigma = \eta\, \sigma_s \sqrt{1 - \kappa^2}, \qquad \kappa = \frac{\sigma_s \alpha_t}{\alpha_s \sigma_t}.$$
:eqlabel:`eq_diffusion-ddim-eta`

这里 $\kappa^2 = \mathrm{SNR}_t / \mathrm{SNR}_s < 1$，其中 $\mathrm{SNR} = \alpha^2 / \sigma^2$。在 $\eta = 1$ 时，$\tilde\sigma^2$ 是 $\mathbf{x}_s$ 在给定 $\mathbf{x}_t$ 与 $\mathbf{x}_0$ 条件下、:numref:`sec_diffusion-gaussian-paths` 的加噪链中的方差（练习 :exref:`ex_samplers-forward-step`）。于是这一步采样该链的后验，用估计代替真值。在 $\eta = 0$ 时没有新鲜噪声进入，这一步是确定性的。这就是 DDIM，称为隐式，因为它用从噪声出发的一个映射来定义样本，而不是用一链密度。

`ddim_sample` 在 `path.grid` 的网格上运行 DDIM 族，预测器为任意的 `pred(x, alpha, sigma) -> (x0, eps)`，在 `t_end` 处停止（默认是数据），以便循环能在各水平之间对样本采取动作。

```{.python .input #samplers-ddim-is-euler-s-method}
%%tab pytorch
@torch.no_grad()  #@save
def ddim_sample(pred, x, path, steps, eta=0.0, *, t_start=1.0, t_end=0.0):
    """DDIM from x at t_start (1 is noise) to t_end; eta = 0 is deterministic.
    eta = 1 draws the posterior variance: not the ancestral sampler's."""
    a, s = path.grid(steps, t_start, t_end)
    for i in range(steps):
        x0, eps = pred(x, a[i], s[i])
        ratio = s[i + 1] * a[i] / (a[i + 1] * s[i])     # kappa of the text
        var = (eta * s[i + 1]) ** 2 * (1 - ratio ** 2)   # fresh noise
        x = a[i + 1] * x0 + math.sqrt(s[i + 1] ** 2 - var) * eps
        if var > 0:
            x = x + math.sqrt(var) * torch.randn_like(x)
    return x
```

```{.python .input #samplers-ddim-is-euler-s-method}
%%tab jax
def ddim_sample(pred, x, path, steps, eta=0.0, key=None, *,  #@save
                t_start=1.0, t_end=0.0):
    """DDIM from x at t_start (1 is noise) to t_end; eta > 0 needs a key.
    eta = 1 draws the posterior variance: not the ancestral sampler's."""
    if eta > 0 and key is None:
        raise ValueError('ddim_sample with eta > 0 draws noise: pass a key')
    a, s = path.grid(steps, t_start, t_end)
    a_t, s_t, a_s, s_s = a[:-1], s[:-1], a[1:], s[1:]
    ratio = s_s * a_t / (a_s * s_t)                     # kappa of the text
    var = (eta * s_s) ** 2 * (1 - ratio ** 2)           # fresh noise
    def step(x, inputs):
        a_t, s_t, a_s, c_eps, c_noise, key = inputs
        x0, eps = pred(x, a_t, s_t)
        x = a_s * x0 + c_eps * eps
        if eta > 0:
            x = x + c_noise * jax.random.normal(key, x.shape)
        return x, None
    keys = (jax.random.split(key, steps) if eta > 0
            else jnp.zeros(steps))                      # unused at eta = 0
    return jax.lax.scan(step, x, (a_t, s_t, a_s, jnp.sqrt(s_s ** 2 - var),
                                  jnp.sqrt(var), keys))[0]
```

长的确定性跨步会造成多大的误差？取本身就是标准高斯的数据，放在方差保持（variance-preserving, VP）路径上。于是 $\mathbf{x}_t$ 在每一时刻都是标准高斯，因此精确的采样器不应当移动任何点。精确的估计是 $\hat{\mathbf{x}}_0 = \alpha_t \mathbf{x}_t$ 与 $\hat{\boldsymbol\epsilon} = \sigma_t \mathbf{x}_t$，而从 $t = 1$ 到 $t = 0$ 的一次确定性跨步返回 $\hat{\mathbf{x}}_0 = \alpha_1 \mathbf{x}_1$：由于 $\alpha_1 \approx 0.0066$，整朵云坍缩到它的均值上。这一步把噪声估计在跨步上保持固定，而沿精确轨迹它是变化的。

在 $\eta = 0$ 时，这一步是 $\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \hat{\boldsymbol\epsilon}$，也就是 `ode_sample` 在 :numref:`sec_diffusion-integration` 里所取的那一步。在那里导出的坐标 $\bar{\mathbf{x}} = \mathbf{x} / \alpha_t$ 与 $\bar\sigma_t = \sigma_t / \alpha_t$ 中，它写成

$$\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\, \hat{\boldsymbol\epsilon},$$

这是概率流常微分方程 $d\bar{\mathbf{x}} / d\bar\sigma = \hat{\boldsymbol\epsilon}$ 的一步 Euler，而上面的比 $\kappa$ 就是 $\bar\sigma_s / \bar\sigma_t$。因此在每一条高斯路径上，DDIM 就是 Euler 法，并且在 $\eta = 0$ 时，`ddim_sample` 与 `ode_sample` 在相同的水平上、在两套坐标系里计算同一个函数。:numref:`sec_mdl-ddim-guidance` 证明了这个等价，连同两个极端情形：单个数据点被任意长度的跨步无误差地积分，因为那时 $\hat{\boldsymbol\epsilon}$ 沿每条轨迹为常数，而高斯数据在每一次跨步上都收缩（:numref:`fig_mdl-dyn-ddim-strides`）。

### 新鲜噪声与长步（Fresh Noise and Long Steps）

如果一个网络服务于每一个 $\eta$，我们该用哪个强度？令 $f = \tilde\sigma^2 / \sigma_s^2$，步 :eqref:`eq_diffusion-ddim-step` 写成

$$\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sigma_s \Big(\sqrt{1 - f}\, \hat{\boldsymbol\epsilon} + \sqrt{f}\, \boldsymbol\xi\Big), \qquad f = \eta^2 \Big(1 - \frac{\mathrm{SNR}_t}{\mathrm{SNR}_s}\Big).$$

每一个成员都以同样的方式把干净估计放到水平 $s$；伴随噪声方差中有比例 $f$ 是新鲜的。在细网格上 $f$ 即使在 $\eta = 1$ 也很小；在十步的网格上，$\eta = 1$ 的采样器在每一步替换掉大部分噪声。

新鲜噪声有一个好理由。:numref:`sec_diffusion-integration` 的祖先步在一阶上分裂成一步 Langevin 步，它把当前分布 $p_t$ 留在原地并把游离点拉回来，以及概率流常微分方程的一步 Euler；每一个注入噪声并保持边缘的逆向过程都以同样的方式分裂（:numref:`sec_mdl-time-reversal`）。因此随机采样器持续把它的状态拉向模型的分布，某一步造成的误差可能在下一步被部分忘掉。确定性采样器把每一个误差都带到终点。

反对它的理由同样好。Langevin 的拉力是关于短步的陈述。跨过长步，精确的逆向转移远非高斯（练习 :exref:`ex_gaussian-paths-gaussian-reversal`，见 :numref:`sec_diffusion-integration`），而长的随机步会自己加上一份误差。确定性采样器应当在小预算上胜出；步一旦变短，随机的那个是否会追上它，我们在 :numref:`subsec_diffusion-samplers-quality` 的图像上测量。:numref:`fig_diffusion-two-samplers` 展示了这个族在混合上的两端。

![DDIM 族的两端，用精确预测器在三模式混合上、沿方差保持路径从三个 $t = 1$ 处的起点（圆）走到 $t = 0$（叉），共 200 步；训练数据为灰色。(a) 在 $\eta = 0$ 时，每个起点沿光滑曲线进入一个模式。(b) 在 $\eta = 1$ 时，路径呈锯齿状，并且这里三个中的两个终点模式与 (a) 不同；每条路径的前半段噪声占主导，画得较淡。两者在 $t = 0$ 产生相同的分布。](../img/mdl-diffusion-two-samplers.svg)
:label:`fig_diffusion-two-samplers`

两种随机采样器必须分开。祖先链加上前向步的方差 $\sigma_t^2 - (\alpha_t / \alpha_s)^2 \sigma_s^2$，而 $\eta = 1$ 加上后验方差，小一个因子 $\sigma_s^2 / \sigma_t^2$。两者移到同一个均值。因此祖先链不是这个族的成员：它保留的噪声与它加上的噪声，方差之和超过 $\sigma_s^2$。哪个方差是对的？一般而言都不是。当数据是单个点时后验方差是精确的，因为那时 $\mathbf{x}_t$ 对 $\mathbf{x}_0$ 不留疑问，而前向步方差对方差保持路径上的标准高斯数据是精确的。对于比噪声更窄的数据，每个坐标的方差低于一，最好的高斯方差落在二者之间；对于更宽的数据，它甚至可以超过前向步的方差（练习 :exref:`ex_samplers-optimal-variance`）。在千步网格上，除了最后几步（那里两个方差都极小）这个因子接近一，因此选择几乎无关紧要；在五十步上则不然。

## 更少的步（Fewer Steps）

一阶方法的误差与步长成正比，因此跳步以可预计的方式损失精度。我们先在能精确计算的地方测量这份损失，再问更好的方法和放得更好的步能挽回多少。预先警告：我们在图像上得到的数字属于一个小模型，不会转移到下一个模型。找出它们的过程会。

### 在运行示例上跳步（Skipping Steps on the Running Example）

我们回到三模式混合 `mix`（:numref:`sec_diffusion-denoising`），它的后验均值、以及随之而来的精确对 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$，我们可以在每一个水平上计算；`pred_exact` 把这一对包进采样器的接口。我们抽取 20,000 个起点和同样多的数据点，并打印数据的*散布*（spread），即一个点到最近模式中心的均方距离（:numref:`sec_diffusion-denoising`）。每个模式每个坐标的方差是 $0.25$，因此散布略低于 $0.5$。

```{.python .input #samplers-skipping-steps-on-the-running-example-1}
%%tab pytorch
mix = d2l.GaussianMixture.three_modes()
vp, lin = d2l.GaussianPath.vp(), d2l.GaussianPath.linear()

def pred_exact(x, alpha, sigma):
    """The mixture's exact (x0, eps) at x = alpha x0 + sigma eps."""
    x0 = mix.posterior_mean(x, alpha, sigma)
    return x0, (x - alpha * x0) / sigma

torch.manual_seed(0)
z, data = torch.randn(20_000, 2), mix.sample(20_000)
print(f'data: spread {mix.summary(data)["spread"]:.3f}')
```

```{.python .input #samplers-skipping-steps-on-the-running-example-1}
%%tab jax
mix = d2l.GaussianMixture.three_modes()
vp, lin = d2l.GaussianPath.vp(), d2l.GaussianPath.linear()

def pred_exact(x, alpha, sigma):
    """The mixture's exact (x0, eps) at x = alpha x0 + sigma eps."""
    x0 = mix.posterior_mean(x, alpha, sigma)
    return x0, (x - alpha * x0) / sigma

k_z, k_data, k_eta = jax.random.split(jax.random.key(0), 3)  # k_eta: per n
z, data = jax.random.normal(k_z, (20_000, 2)), mix.sample(k_data, 20_000)
print(f'data: spread {mix.summary(data)["spread"]:.3f}')
```

用精确预测器时，同一起点的十步样本与千步样本之间的任何差别都是跨步的误差，而对一阶方法，步数每翻一倍它应当减半。我们在方差保持网格上以 5 到 1,000 步运行 DDIM，并打印到千步样本的平均距离和散布；$\eta = 0$ 的散布旁边，是 $\eta = 1$ 的和从相同起点出发的祖先链的。

```{.python .input #samplers-skipping-steps-on-the-running-example}
%%tab pytorch
samples = {n: d2l.ddim_sample(pred_exact, z, vp, n)
           for n in (5, 10, 20, 50, 200, 1000)}
spread = lambda pts: f'{mix.summary(pts)["spread"]:.3f}'
for n, x in samples.items():
    gap = (x - samples[1000]).norm(dim=1).mean()
    eta1 = d2l.ddim_sample(pred_exact, z, vp, n, eta=1.0)
    chain = d2l.ancestral_sample(pred_exact, z, vp, n)
    print(f'{n:4d} steps: distance to 1,000 steps {gap:.3f}, spread '
          f'{spread(x)} (eta = 1: {spread(eta1)}, ancestral: {spread(chain)})')
d2l.scatter_panels([samples[10][:2000], samples[200][:2000]],
                   ['10 steps', '200 steps'], data=data[:2000]);
```

```{.python .input #samplers-skipping-steps-on-the-running-example}
%%tab jax
samples = {n: d2l.ddim_sample(pred_exact, z, vp, n)
           for n in (5, 10, 20, 50, 200, 1000)}
spread = lambda pts: f'{mix.summary(pts)["spread"]:.3f}'
for n, x in samples.items():
    gap = jnp.linalg.norm(x - samples[1000], axis=1).mean()
    k1, k2 = jax.random.split(jax.random.fold_in(k_eta, n))
    eta1 = d2l.ddim_sample(pred_exact, z, vp, n, 1.0, k1)
    chain = d2l.ancestral_sample(pred_exact, z, vp, n, k2)
    print(f'{n:4d} steps: distance to 1,000 steps {gap:.3f}, spread '
          f'{spread(x)} (eta = 1: {spread(eta1)}, ancestral: {spread(chain)})')
d2l.scatter_panels([samples[10][:2000], samples[200][:2000]],
                   ['10 steps', '200 steps'], data=data[:2000]);
```

距离在步数每翻一倍时减半，正如所料：五步大约 0.4，十步 0.2，五十步 0.04，而模式之间大约相隔五个单位。误差还有方向。十步时确定性样本的散布大约是 0.38，数据是 0.47 到 0.48，左图里的云明显比背后的数据更紧。跨步把噪声估计保持在起点处的值，对高斯数据这总是去掉过多的噪声（练习 :exref:`ex_samplers-gaussian-data`），而一旦噪声小到能把模式分开，混合的每个模式就像每个坐标方差为 $0.25$ 的高斯数据。

随机采样器在两个方向上都偏了。十步时 $\eta = 1$ 把模式收得更紧，散布大约 0.32，而祖先链把它们铺到大约 0.52，超出数据。乍一看令人惊讶：$\eta = 1$ 加了噪声，结果却比一点也不加的 $\eta = 0$ 更紧。每一个成员把同一个预算 $\sigma_s^2$ 分给保留的噪声和新鲜噪声。对高斯数据，干净估计和噪声估计都是 $\mathbf{x}_t$ 的正倍数，因此保留的噪声与干净估计排成一线，并通过交叉项增加它的散布。新鲜噪声与二者都独立，只加上自己的方差，别无其他。把预算从保留的噪声移到新鲜噪声，正如 $\eta = 1$ 在粗网格上所做的，因此收窄样本（练习 :exref:`ex_samplers-gaussian-data` 证明了这一点）。祖先链保留的噪声与 $\eta = 1$ 一样多，但在预算之外再加新鲜噪声，多出来的部分适合与噪声一样宽的数据，而不适合比噪声更窄的模式。在细网格上三种采样器都达到数据的散布。一个可以向任一方向出错的统计量不能按它的大小给采样器排序，因此在图像上我们用一个对任一方向的误差都惩罚的分数。

### 二阶与步网格（Second Order and the Step Grid）

Euler 法把斜率在一步上保持固定，因此整次运行的误差只与步长成比例地下降。Heun 法（:numref:`sec_mdl-euler-runge-kutta`）把 Euler 步当作试探，在试探点上再求一次斜率，并以两个斜率的平均移动：

$$
\begin{aligned}
\bar{\mathbf{x}}' &= \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\, \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_t, \bar\sigma_t), \\
\bar{\mathbf{x}}_s &= \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\, \frac{\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_t, \bar\sigma_t) + \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}', \bar\sigma_s)}{2}.
\end{aligned}
$$

它的误差随步长的平方下降，每步两次求值。对标准高斯数据，噪声估计是 $\hat{\boldsymbol\epsilon} = \bar\sigma \bar{\mathbf{x}} / (1 + \bar\sigma^2)$，而精确的流把 $\bar{\mathbf{x}}$ 乘以 $\sqrt{(1 + \bar\sigma_s^2) / (1 + \bar\sigma_t^2)}$。从 $\bar\sigma_t = 1$ 到 $\bar\sigma_s = 0.5$，精确因子是 $0.791$，Euler 步给出 $0.75$，Heun 给出 $0.80$：误差为 $0.041$ 与 $0.009$，大约是两倍求值下误差的四分之一。两步取不出第二条斜率。在 $\bar\sigma = 0$ 没有剩下的噪声可估计，而从 $\bar\sigma = \infty$ 出发的一步无限长，只能写成 $\hat{\mathbf{x}}_0 + \bar\sigma_s \hat{\boldsymbol\epsilon}$ 的形式。因此到 $\bar\sigma = 0$ 的最后一步，以及从 $\bar\sigma = \infty$ 出发的第一步，都是 Euler 步，而 `heun_sample` 花费 $2n - 1$ 次求值，用在 $n$ 步上，或者在线性路径上从纯噪声出发花费 $2n - 2$ 次。

第二次求值有没有帮助，取决于步放在哪里。在一维混合上用精确的场，均匀网格上的 Heun 法在大约四十次求值以下输给 Euler 法，而在向数据端挤密的网格上它在每一个预算都赢，并且同样的挤密把 Euler 法的误差提高一倍以上（:numref:`sec_mdl-sampling-learned-dynamics`）。:citet:`Karras.Aittala.Aila.ea.2022` 把早先的采样器合在一起做的两个选择分开了，即方法的阶与步的放置，并通过把 $\bar\sigma^{1/\rho}$ 均匀隔开把步挤密，

$$\bar\sigma_i = \Big(\bar\sigma_{\max}^{1/\rho} + \tfrac{i}{n - 1}\big(\bar\sigma_{\min}^{1/\rho} - \bar\sigma_{\max}^{1/\rho}\big)\Big)^{\rho}, \qquad i = 0, \ldots, n - 1,$$

再接上到 $\bar\sigma = 0$ 的最后一步，取 $\bar\sigma_{\max} = 80$，$\bar\sigma_{\min} = 0.002$，$\rho = 7$，用于 $[-1, 1]$ 中的图像。网格是采样器的选择，与训练路径分开，因为 `make_pred` 把任意水平翻译成网络自己的时刻。`edm_grid` 返回这些水平，`heun_sample` 沿任意一列水平做 Heun 步。我们打印三种选择的十步网格：方差保持路径上时间均匀、线性路径上时间均匀，以及 Karras 等人的网格，我们按其论文称之为 EDM 网格，*Elucidating the Design Space of Diffusion-Based Generative Models*。

```{.python .input #samplers-second-order-and-the-step-grid}
%%tab pytorch
def edm_grid(steps, sigma_max=80.0, sigma_min=0.002, rho=7):  #@save
    """Karras et al.'s levels sigma_bar: even in sigma_bar^(1/rho), then 0."""
    hi, lo = sigma_max ** (1 / rho), sigma_min ** (1 / rho)
    return [(hi + i / (steps - 1) * (lo - hi)) ** rho
            for i in range(steps)] + [0.0]

@torch.no_grad()  #@save
def heun_sample(pred, x, sigma_bars):
    """Heun on d x_bar / d sigma_bar = eps: an Euler trial, then the average
    of the two slopes; from x at the first level to data, as ode_sample."""
    r0 = sigma_bars[0]
    xb = x if math.isinf(r0) else x * math.sqrt(1 + r0 ** 2)  # x / alpha
    for r_t, r_s in zip(sigma_bars[:-1], sigma_bars[1:]):
        x0, eps = d2l.pred_bar(pred, xb, r_t)
        x_next = x0 + r_s * eps                       # the Euler step
        if r_s > 0 and not math.isinf(r_t):           # no slope at 0 or inf
            x_next = xb + (r_s - r_t) * (
                eps + d2l.pred_bar(pred, x_next, r_s)[1]) / 2
        xb = x_next
    return xb

for name, levels in (('VP', vp.sigma_bars(10)), ('linear', lin.sigma_bars(10)),
                     ('EDM', d2l.edm_grid(10))):
    print(f'{name:7s}', ' '.join(f'{r:7.3g}' for r in levels))
```

```{.python .input #samplers-second-order-and-the-step-grid}
%%tab jax
def edm_grid(steps, sigma_max=80.0, sigma_min=0.002, rho=7):  #@save
    """Karras et al.'s levels sigma_bar: even in sigma_bar^(1/rho), then 0."""
    hi, lo = sigma_max ** (1 / rho), sigma_min ** (1 / rho)
    return [(hi + i / (steps - 1) * (lo - hi)) ** rho
            for i in range(steps)] + [0.0]

def heun_sample(pred, x, sigma_bars):  #@save
    """Heun on d x_bar / d sigma_bar = eps: an Euler trial, then the average
    of the two slopes; from x at the first level to data, as ode_sample."""
    with jax.ensure_compile_time_eval():          # the grid is a constant
        r = jnp.asarray(sigma_bars)
        from_inf = bool(jnp.isinf(r[0]))
    def step(xb, r):
        r_t, r_s = r
        x0, eps = d2l.pred_bar(pred, xb, r_t)
        x_next = x0 + r_s * eps                   # the Euler step
        correct = lambda _: xb + (r_s - r_t) * (
            eps + d2l.pred_bar(pred, x_next, r_s)[1]) / 2
        heun = jnp.isfinite(r_t) & (r_s > 0)      # no slope at inf or 0
        return jax.lax.cond(heun, correct, lambda _: x_next, None), None
    xb = x if from_inf else x * jnp.sqrt(1 + r[0] ** 2)  # x / alpha
    return jax.lax.scan(step, xb, (r[:-1], r[1:]))[0]

for name, levels in (('VP', vp.sigma_bars(10)), ('linear', lin.sigma_bars(10)),
                     ('EDM', d2l.edm_grid(10))):
    print(f'{name:7s}', ' '.join(f'{float(r):7.3g}' for r in levels))
```

时间上均匀的网格在 $\bar\sigma$ 里看起来毫不相似。方差保持网格把十步中的四步花在 $152$ 与 $6.1$ 之间，并从 $0.34$ 到达数据。线性网格用从无穷出发的单步覆盖 $9$ 以上的一切，并把七步花在 $4$ 与 $0.11$ 之间。EDM 网格从 $80$ 出发，同样把四步花在 $4$ 以上，并把最后三个水平挤到 $0.12$ 以下。哪种分配适合一个模型，不能从水平本身读出；我们在下面的图像上测量。

### 指数积分器与多步求解器（Exponential Integrators and Multistep Solvers）

Heun 法要达到二阶，每步需要第二次求值。一条更省的路线从我们一直在用的坐标出发，而其实我们一直就在这条路上。在 $\mathbf{x}$ 里，概率流常微分方程有一部分对 $\mathbf{x}$ 线性，并且不欠网络任何东西：例如在方差保持路径上，漂移收缩 $\mathbf{x}$，速率为 $\tfrac12\beta(t)$，无论得分是什么，其中 $\beta(t)$ 是噪声调度（noise schedule）的速率。这个线性部分的精确解是指数衰减，这里的因子是 $\alpha_t$，除以 $\alpha_t$ 就把它去掉。剩下的 $d\bar{\mathbf{x}} / d\bar\sigma = \hat{\boldsymbol\epsilon}$ 只含网络。把线性部分精确积分、只近似网络的项，这就是*指数积分器*（exponential integrator）的想法 :cite:`Zhang.Chen.2023,Lu.Zhou.Bao.ea.2022`。DDIM 在一步上把 $\hat{\boldsymbol\epsilon}$ 保持为常数，是它的一阶成员，因此那个让 DDIM 看起来像 Euler 法的坐标变换，正是这些求解器的主要想法。更高阶的成员只在如何让 $\hat{\boldsymbol\epsilon}$ 跨步变化上有所不同。DPM-Solver :cite:`Lu.Zhou.Bao.ea.2022` 把它再求值一次，在 $\log \bar\sigma$ 中这一步的中点处（练习 :exref:`ex_samplers-dpm-solver`）。

第二次求值可以避免。上一步已经在我们刚离开的水平上求过 $\hat{\boldsymbol\epsilon}$，*多步*（multistep）方法把它复用：它把 $\hat{\boldsymbol\epsilon}$ 从上两次估计线性外推到当前步的中点。令当前步的 $\Delta = \bar\sigma_s - \bar\sigma_t$，上一步为 $\Delta'$，它们起点处的估计为 $\hat{\boldsymbol\epsilon}_t$ 与 $\hat{\boldsymbol\epsilon}'$，二阶 Adams--Bashforth 步是

$$\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + \Delta \Big(\hat{\boldsymbol\epsilon}_t + \frac{\Delta}{2\Delta'}\big(\hat{\boldsymbol\epsilon}_t - \hat{\boldsymbol\epsilon}'\big)\Big).$$

当噪声估计从一步到下一步不变时，这就是 DDIM；否则修正跟随变化，每步一次求值。第一步没有先前的估计，是 Euler 步，从 $\bar\sigma = \infty$ 出发之后的那一步也是，那里 $\Delta'$ 为无穷。DPM-Solver++(2M) :cite:`Lu.Zhou.Bao.ea.2025` 把同样的想法用到干净图像估计上，并在 $\log \bar\sigma$ 里外推；它和它的同类是十到二十五次求值时的通常选择。`multistep_sample` 沿任意一列水平取上面的步。

```{.python .input #samplers-second-order-and-the-step-grid-1}
%%tab pytorch
@torch.no_grad()
def multistep_sample(pred, x, sigma_bars):
    """Second-order Adams-Bashforth on d x_bar / d sigma_bar = eps: one
    evaluation per step, the slope extrapolated from the last two."""
    r = sigma_bars
    xb = x if math.isinf(r[0]) else x * math.sqrt(1 + r[0] ** 2)  # x / alpha
    eps_prev = 0
    for k in range(len(r) - 1):
        x0, eps = d2l.pred_bar(pred, xb, r[k])
        c = ((r[k + 1] - r[k]) ** 2 / (2 * (r[k] - r[k - 1]))
             if k > 0 and math.isfinite(r[k - 1]) else 0.0)  # 0: Euler
        xb = x0 + r[k + 1] * eps + c * (eps - eps_prev)
        eps_prev = eps
    return xb
```

```{.python .input #samplers-second-order-and-the-step-grid-1}
%%tab jax
def multistep_sample(pred, x, sigma_bars):
    """Second-order Adams-Bashforth on d x_bar / d sigma_bar = eps: one
    evaluation per step, the slope extrapolated from the last two."""
    with jax.ensure_compile_time_eval():          # the grid is a constant
        r = [float(v) for v in sigma_bars]
    c = [0.0] + [(r[k + 1] - r[k]) ** 2 / (2 * (r[k] - r[k - 1]))
                 if math.isfinite(r[k - 1]) else 0.0     # 0: Euler
                 for k in range(1, len(r) - 1)]
    def step(carry, inputs):
        xb, eps_prev = carry
        r_t, r_s, c = inputs
        x0, eps = d2l.pred_bar(pred, xb, r_t)
        return (x0 + r_s * eps + c * (eps - eps_prev), eps), None
    xb = x if math.isinf(r[0]) else x * math.sqrt(1 + r[0] ** 2)  # x / alpha
    return jax.lax.scan(step, (xb, jnp.zeros_like(xb)),
                        (jnp.array(r[:-1]), jnp.array(r[1:]),
                         jnp.array(c)))[0][0]
```

### 图像上质量对求值次数（Quality against Evaluations on Images）
:label:`subsec_diffusion-samplers-quality`

在图像上场是学来的。我们在线性路径的速度上训练 :numref:`sec_diffusion-images` 的类条件 U-Net（大约 120 万个参数），一万次更新，在一块 GPU 上几分钟。它的标签有十分之一被换成空标签（null label），我们从其权重的滑动平均采样。这一个网络服务于本节的其余部分。无引导的采样器（下面的 $\gamma = 1$）对每一个类问得一样频繁（样本 $i$ 对应类 $i$ mod 10），有引导的（$\gamma > 1$）也求值空标签，反演与编辑则给每幅图像它自己的标签。

```{.python .input #samplers-quality-against-evaluations-on-images-1}
%%tab pytorch
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()
loss = d2l.regression_loss(lin, 'velocity')

def batch_fn():
    i = torch.randint(0, len(X), (128,), device=X.device)
    drop = torch.rand(128, device=X.device) < 0.1   # label dropout
    return X[i], torch.where(drop, 10, y[i])        # 10 is the null label

def loss_fn(net, batch):  # the regression loss of the labeled field
    x0, c = batch
    return loss(d2l.conditional(net, c), x0)

torch.manual_seed(0)
net = d2l.UNet(ch=64, num_classes=10).to(X.device)
net, ema, _ = d2l.train_regression(net, loss_fn, batch_fn, 10_000)
```

```{.python .input #samplers-quality-against-evaluations-on-images-1}
%%tab jax
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()
loss = d2l.regression_loss(lin, 'velocity')

def batch_fn(key):
    k1, k2 = jax.random.split(key)
    i = jax.random.randint(k1, (128,), 0, len(X))
    drop = jax.random.uniform(k2, (128,)) < 0.1     # label dropout
    return X[i], jnp.where(drop, 10, y[i])          # 10 is the null label

def loss_fn(net, batch, key):  # the regression loss of the labeled field
    x0, c = batch
    return loss(d2l.conditional(net, c), x0, key)

net = d2l.UNet(ch=64, num_classes=10, rngs=nnx.Rngs(0))
net, ema, _ = d2l.train_regression(net, loss_fn, batch_fn, 10_000,
                                   jax.random.key(0))
```

我们用 1,000 个样本到 1,000 张测试图像在 `d2l.FeatureCNN` 特征里的 FD 给它们打分（:numref:`sec_diffusion-images`）。在这个规模上，两套真实图像互相对打已经略低于 1，而分数从一次图像抽取到下一次会移动 0.15 到 0.2（:numref:`subsec_diffusion-fd-reference`）。因此每一次测量都在三份 1,000 张噪声图像的抽取上重复，所有采样器共享这些抽取，使每一次比较都是配对的，并报告为均值加减极差的一半；地板把测试图像与另外三套真实集比较。落在半极差以内的差别不算差别。`fd_runs` 还接受引导尺度 $\gamma$，我们在下一小节使用它；$\gamma = 1$ 是不加修饰的条件场。

```{.python .input #samplers-quality-against-evaluations-on-images-2}
%%tab pytorch
cnn = d2l.fashion_feature_cnn(X, y)
features = lambda imgs: d2l.fd_features(cnn, imgs)
f_test = features(X_test[:1000])
floors = [d2l.fid_score(features(X_test[k:k + 1000]), f_test)
          for k in (1000, 2000, 3000)]
labels = torch.arange(1000, device=X.device) % 10   # sample i has class i % 10
gen = torch.Generator(X.device).manual_seed(1)
noises = [torch.randn(1000, 1, 28, 28, device=X.device, generator=gen)
          for _ in range(3)]                        # shared by every sampler

def fd_runs(sampler, n, gamma=1.0):
    """FD of sampler(pred, noise, n) on each noise draw, field cfg(gamma)."""
    pred = d2l.make_pred(d2l.cfg(ema, labels, gamma), lin, 'velocity')
    return [d2l.fid_score(features(sampler(pred, z, n).clamp(-1, 1)), f_test)
            for z in noises]

def mean_range(fds):  # the mean, plus or minus half the range of the draws
    return f'{np.mean(fds):5.2f}±{(max(fds) - min(fds)) / 2:.2f}'

print('floor, 1,000 real images against 1,000 others: FD', mean_range(floors))
```

```{.python .input #samplers-quality-against-evaluations-on-images-2}
%%tab jax
cnn = d2l.fashion_feature_cnn(X, y)
features = lambda imgs: d2l.fd_features(cnn, imgs)
f_test = features(X_test[:1000])
floors = [d2l.fid_score(features(X_test[k:k + 1000]), f_test)
          for k in (1000, 2000, 3000)]
labels = jnp.arange(1000) % 10                      # sample i has class i % 10
k_noise, k_run = jax.random.split(jax.random.key(1))
noises = [jax.random.normal(k, (1000, 28, 28, 1))   # shared by every sampler
          for k in jax.random.split(k_noise, 3)]
run_keys = iter(jax.random.split(k_run, 1000))      # fresh noise of the samplers

@nnx.jit(static_argnums=(0, 1, 2))  # one trace per sampler, step count, gamma
def sample(sampler, n, gamma, model, c, z, key):
    pred = d2l.make_pred(d2l.cfg(model, c, gamma), lin, 'velocity')
    return sampler(pred, z, n, key).clip(-1, 1)

def fd_runs(sampler, n, gamma=1.0):
    """FD of sampler(pred, noise, n, key) on each noise draw, field cfg(gamma)."""
    keys = jax.random.split(next(run_keys), len(noises))
    return [d2l.fid_score(features(sample(sampler, n, gamma, ema, labels, z, k)),
                          f_test) for z, k in zip(noises, keys)]

def mean_range(fds):  # the mean, plus or minus half the range of the draws
    return f'{np.mean(fds):5.2f}±{(max(fds) - min(fds)) / 2:.2f}'

print('floor, 1,000 real images against 1,000 others: FD', mean_range(floors))
```

地板大约是 0.9。第一张表解决上面留下的问题，在方差保持路径上、时间步均匀，因此 $\eta = 0$ 的 DDIM 就是上面打印的第一张网格上的 Euler 法。如果噪声能纠正确定性采样器带到终点的误差，$\eta = 1$ 和祖先链应当在步变短时逼近 $\eta = 0$，并在一千步之前超过它。

```{.python .input #samplers-quality-against-evaluations-on-images-3}
%%tab pytorch
vp_samplers = {  # the DDIM family and the ancestral chain, even steps on VP
    'DDIM, eta = 0': lambda p, z, n: d2l.ddim_sample(p, z, vp, n),
    'DDIM, eta = 1': lambda p, z, n: d2l.ddim_sample(p, z, vp, n, eta=1.0),
    'ancestral': lambda p, z, n: d2l.ancestral_sample(p, z, vp, n)}
steps = (10, 20, 50, 100, 200, 1000)
torch.manual_seed(2)  # the fresh noise of the stochastic samplers
fd_vp = {name: [fd_runs(f, n) for n in steps]
         for name, f in vp_samplers.items()}
print('steps        ', ''.join(f'{n:>11d}' for n in steps))
for name, row in fd_vp.items():
    print(f'{name:13s}', ''.join(f'{mean_range(v):>11s}' for v in row))
```

```{.python .input #samplers-quality-against-evaluations-on-images-3}
%%tab jax
vp_samplers = {  # the DDIM family and the ancestral chain, even steps on VP
    'DDIM, eta = 0': lambda p, z, n, k: d2l.ddim_sample(p, z, vp, n),
    'DDIM, eta = 1': lambda p, z, n, k: d2l.ddim_sample(p, z, vp, n, 1.0, k),
    'ancestral': lambda p, z, n, k: d2l.ancestral_sample(p, z, vp, n, k)}
steps = (10, 20, 50, 100, 200, 1000)
fd_vp = {name: [fd_runs(f, n) for n in steps]
         for name, f in vp_samplers.items()}
print('steps        ', ''.join(f'{n:>11d}' for n in steps))
for name, row in fd_vp.items():
    print(f'{name:13s}', ''.join(f'{mean_range(v):>11s}' for v in row))
```

它们逼近它，但从未超过它。到两百步为止，$\eta = 0$ 在每一个预算上的分数都比 $\eta = 1$ 低三分之一到将近一半，远在半极差之外；到一千步时三者落在彼此大约 0.2 以内，大约在 1.3 与 1.5 之间。在这个模型上新鲜噪声从未有帮助：在任何预算上，随机采样器都没有以超过半极差的幅度打败 $\eta = 0$，而在一千步时祖先链只是与它打平。到一百步为止祖先链输得最多，五十步时大约 8 到 11，比十步的 DDIM 更差（略高于 5）。它的前向步方差适合与噪声一样宽的数据，但一件服装一旦噪声变小就几乎被确定，多余的方差应当表现为麻点；下一小节末尾的图像行显示了这一点。DDIM 本身在一百步之后只变化大约十分之一，而在五十步时它离千步链大约三分之一以内，求值次数只有二十分之一，这是 :citet:`Song.Meng.Ermon.2020` 的核心结果。

关于新鲜噪声的结论属于这个模型，不应当搬到大模型上。在 $64 \times 64$ 像素的 ImageNet 上，:citet:`Karras.Aittala.Aila.ea.2022` 发现，在每一步 Heun 之前加入少量、调好的噪声，改进了他们的确定性采样器，:citet:`song2021score` 的预测–校正采样器在求解器步之间插入 Langevin 步，效果相同，而 Restart 采样 :cite:`Xu.Deng.Cheng.ea.2023` 在大预算上获益最多。机制就是上面描述的 Langevin 拉力。困难数据上的大模型会犯后来的噪声仍能纠正的错误，而在步数足够时，纠正超过噪声所加的方差。

第二张表数的是网络求值而不是步，因为那才是一个样本的代价。它在大约 10 到 100 次求值上、在三张网格上运行 Euler 法、Heun 法与多步采样器：线性网格、Karras 等人取 $\rho = 7$ 的 EDM 网格，以及取 $\rho = 3$ 的同一网格，后者把水平从数据端移向高噪声。Heun 法的步数大约只有一半，而在从有限水平出发的 EDM 网格上，求值次数比预算少一次。

```{.python .input #samplers-quality-against-evaluations-on-images-6}
%%tab pytorch
grids = {'linear': lin.sigma_bars, 'EDM': d2l.edm_grid,
         'EDM, rho = 3': lambda n: d2l.edm_grid(n, rho=3)}
solvers = {'Euler': d2l.ode_sample, 'Heun': d2l.heun_sample,
           'multistep': multistep_sample}
budgets = (10, 20, 50, 100)  # network evaluations per sample

def on_grid(solver, grid):  # a sampler (pred, noise, steps)
    return lambda p, z, n: solver(p, z, grid(n))

def num_steps(s, g, b):  # Heun skips its second slope only at sigma = inf, 0:
    # b // 2 + 1 steps on the linear grid (b evaluations, the first level is
    # infinite), b // 2 on the EDM grids (b - 1)
    return (b // 2 + (g == 'linear')) if s == 'Heun' else b

fd_ode = {(s, g): [fd_runs(on_grid(solver, grid), num_steps(s, g, b))
                   for b in budgets]
          for s, solver in solvers.items() for g, grid in grids.items()}
print('evaluations            ', ''.join(f'{b:>11d}' for b in budgets))
for (s, g), row in fd_ode.items():
    print(f'{s + ", " + g:23s}', ''.join(f'{mean_range(v):>11s}' for v in row))
```

```{.python .input #samplers-quality-against-evaluations-on-images-6}
%%tab jax
grids = {'linear': lin.sigma_bars, 'EDM': d2l.edm_grid,
         'EDM, rho = 3': lambda n: d2l.edm_grid(n, rho=3)}
solvers = {'Euler': d2l.ode_sample, 'Heun': d2l.heun_sample,
           'multistep': multistep_sample}
budgets = (10, 20, 50, 100)  # network evaluations per sample

def on_grid(solver, grid):  # a sampler (pred, noise, steps, key)
    return lambda p, z, n, k: solver(p, z, grid(n))

def num_steps(s, g, b):  # Heun skips its second slope only at sigma = inf, 0:
    # b // 2 + 1 steps on the linear grid (b evaluations, the first level is
    # infinite), b // 2 on the EDM grids (b - 1)
    return (b // 2 + (g == 'linear')) if s == 'Heun' else b

fd_ode = {(s, g): [fd_runs(on_grid(solver, grid), num_steps(s, g, b))
                   for b in budgets]
          for s, solver in solvers.items() for g, grid in grids.items()}
print('evaluations            ', ''.join(f'{b:>11d}' for b in budgets))
for (s, g), row in fd_ode.items():
    print(f'{s + ", " + g:23s}', ''.join(f'{mean_range(v):>11s}' for v in row))
```

两张表在哪里会合？图把第一张表的采样器和线性网格上的三种求解器放在网络求值的同一根轴上。

```{.python .input #samplers-quality-against-evaluations-on-images-4}
%%tab pytorch, jax
curves = {**{name: (steps, row) for name, row in fd_vp.items()},
          **{f'{s}, linear': (budgets, fd_ode[s, 'linear']) for s in solvers}}
d2l.plot([x for x, _ in curves.values()] + [[10, 1000]],
         [[np.mean(v) for v in row] for _, row in curves.values()]
         + [[np.mean(floors)] * 2], 'network evaluations', 'FD',
         legend=list(curves) + ['floor'], xscale='log', yscale='log',
         figsize=(6, 4), fmts=('o-', 's-', '^-', 'v--', 'D--', 'x-.', 'k:'))
```

二阶方法最先到达模型的渐近 FD 平台（$\approx 1.1$–$1.3$，大约比有限样本地板高出 $0.3$）：线性网格上的 Heun 法在 20 次函数求值时到达 $\approx 1.2$–$1.3$，二阶多步求解器到 50 次到达，Euler 法需要 50 到 100 次。

步的放置与求解器的阶同样要紧。在 10 次求值时，Euler 法在线性网格上得分 $\approx 3.2$，在 VP 网格上 $\approx 5$，以及 $\approx 6.5$，在 EDM（$\rho = 7$）网格上，而 Heun 法在线性网格上得分 $\approx 1.6$，在 EDM 上则是 $12$–$15$。把 $\rho$ 降到 $3$（这把步从数据端移向高噪声）使 10 次与 20 次求值的表现进一步变差。在 $\bar\sigma \approx 4$ 以上（像素标准差 $\approx 0.7$ 的数倍），带噪图像几乎是纯高斯噪声，轨迹几乎是直的；线性网格用两步穿过 $\bar\sigma > 4$（$\infty \to 9 \to 4$），而 10 步 EDM 网格在那里花四步，给服装结构形成的中间区间留下的步太少。

### 积分误差、引导与采样器的选择（Integration Error, Guidance and the Choice of a Sampler）

到目前为止只有 FD 在评判采样器，而 FD 给的是一组样本的分数。它不说明每个样本离精确积分该场、从同一张噪声图像出发会到达的那个点有多远。为了看出求解器在 FD 注意到的之外还损失了什么，我们用 Heun 法的 200 次求值积分每一张噪声图像作为参照，并测量每个求解器到它的每像素均方根（root-mean-square）距离。

我们做这件事，是因为引导改变被积分的场。无分类器引导（classifier-free guidance）（:numref:`subsec_diffusion-images-guided`）从无标签预测外推到有标签预测，$\tilde{\mathbf{u}} = \mathbf{u}_\varnothing + \gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$，因此 $\gamma = 1$ 是条件场，而每次有引导的求值花费两次网络传播。一个外推到两部分之外的场，沿轨迹也应当变得更快，我们预期每一个求解器在 $\gamma = 2$ 时都需要更多求值才能跟上它。

```{.python .input #samplers-quality-against-evaluations-on-images-7}
%%tab pytorch
def endpoints(solver, n, gamma):
    """Samples of a solver with n steps on the linear grid, per noise draw."""
    pred = d2l.make_pred(d2l.cfg(ema, labels, gamma), lin, 'velocity')
    return [solver(pred, z, lin.sigma_bars(n)).clamp(-1, 1) for z in noises]

for gamma in (1.0, 2.0):
    refs = endpoints(d2l.heun_sample, 101, gamma)    # 200 evaluations
    fds = [d2l.fid_score(features(x), f_test) for x in refs]
    print(f'gamma = {gamma:.0f}, reference: FD {mean_range(fds)}; '
          'FD and RMS distance to it')
    print('evaluations', ''.join(f'{b:>18d}' for b in (10, 20, 50)))
    for s, solver in solvers.items():
        cols = []
        for b in (10, 20, 50):
            xs = endpoints(solver, b // 2 + 1 if s == 'Heun' else b, gamma)
            fds = [d2l.fid_score(features(x), f_test) for x in xs]
            rms = np.mean([((x - r) ** 2).mean().sqrt().item()
                           for x, r in zip(xs, refs)])
            cols.append(f'  {mean_range(fds)} {rms:.3f}')
        print(f'  {s:9s}', ''.join(cols))
```

```{.python .input #samplers-quality-against-evaluations-on-images-7}
%%tab jax
def endpoints(solver, n, gamma):
    """Samples of a solver with n steps on the linear grid, per noise draw."""
    keys = jax.random.split(next(run_keys), len(noises))  # unused: no noise
    return [sample(on_grid(solver, lin.sigma_bars), n, gamma, ema, labels,
                   z, k) for z, k in zip(noises, keys)]

for gamma in (1.0, 2.0):
    refs = endpoints(d2l.heun_sample, 101, gamma)    # 200 evaluations
    fds = [d2l.fid_score(features(x), f_test) for x in refs]
    print(f'gamma = {gamma:.0f}, reference: FD {mean_range(fds)}; '
          'FD and RMS distance to it')
    print('evaluations', ''.join(f'{b:>18d}' for b in (10, 20, 50)))
    for s, solver in solvers.items():
        cols = []
        for b in (10, 20, 50):
            xs = endpoints(solver, b // 2 + 1 if s == 'Heun' else b, gamma)
            fds = [d2l.fid_score(features(x), f_test) for x in xs]
            rms = np.mean([float(jnp.sqrt(((x - r) ** 2).mean()))
                           for x, r in zip(xs, refs)])
            cols.append(f'  {mean_range(fds)} {rms:.3f}')
        print(f'  {s:9s}', ''.join(cols))
```

两种度量不一致，而这不一致教给我们关于 FD 的一点东西。在十次求值、无引导时，Heun 的样本离参照比 Euler 更远（距离 0.12 到 0.13，对大约 0.1），然而它们的 FD 是 Euler 的一半（大约 1.6 对大约 3.2）。FD 给的是样本分布的分数，不是每一个样本的误差：求解器可以对给定的噪声图像画出错误的服装，却仍然画出一套真实的样本。

引导使场更难跟随，正如预期。在 $\gamma = 2$ 时参照本身得分大约 2.1 到 2.3，因为引导用真实性换取与类的一致。在二十次求值时每个求解器仍比它高 0.4 到 1；到五十次，多步采样器已到达参照的范围或它的边缘，而 Heun 法比它高 0.15 到 0.2，Euler 大约高 0.3。距离只部分证实了那个预言。在二十次求值时，Heun 到参照的距离比无引导时大三分之一到一半，但 Euler 和多步采样器的移动了六分之一或更少，而在十次和二十次求值时多步采样器是三者中最近的。因此在引导下，只有多步采样器到五十次求值、也就是一百次网络传播时到达平台；Heun 法和 Euler 法需要更多，而表没有说需要多少。

积分误差也可以看见。下面是四种采样器各自的八幅图像，来自同样的八张噪声图像和标签：50 步的祖先链、10 步与 50 步的 DDIM，以及线性网格上 20 次求值的 Heun 法。

```{.python .input #samplers-quality-against-evaluations-on-images-5}
%%tab pytorch
z8 = noises[0][:8]
pred8 = d2l.make_pred(d2l.conditional(ema, labels[:8]), lin, 'velocity')
rows = [d2l.ancestral_sample(pred8, z8, vp, 50),
        d2l.ddim_sample(pred8, z8, vp, 10), d2l.ddim_sample(pred8, z8, vp, 50),
        d2l.heun_sample(pred8, z8, lin.sigma_bars(11))]
d2l.show_gray(torch.cat(rows).clamp(-1, 1), 4, 8);
```

```{.python .input #samplers-quality-against-evaluations-on-images-5}
%%tab jax
z8 = noises[0][:8]
pred8 = d2l.make_pred(d2l.conditional(ema, labels[:8]), lin, 'velocity')
rows = [d2l.ancestral_sample(pred8, z8, vp, 50, next(run_keys)),
        d2l.ddim_sample(pred8, z8, vp, 10), d2l.ddim_sample(pred8, z8, vp, 50),
        d2l.heun_sample(pred8, z8, lin.sigma_bars(11))]
d2l.show_gray(jnp.concatenate(rows).clip(-1, 1), 4, 8);
```

三行确定性的结果逐列吻合，因为确定性采样器逼近从噪声到图像的同一个映射；十步抹掉细节，例如印花和边缘，而五十步与 Heun 法在这些细节上一致。祖先那一行是颗粒状的，背景和纹理上有麻点。这就是第一张表里多余的方差，被显示出来了。

那么，对一个我们没有测量过的模型，应当怎样选择采样器？固定一组噪声图像和一个分数，从模型自己的训练路径的网格上的确定性求解器开始，把求值次数翻倍，直到分数的移动不再超过它各次运行之间的极差。剩下的是模型的误差；采样器能做的最好的事，就是不再加上自己的。在这个模型上，这个过程停在图中曲线变平的地方，Heun 法大约二十次求值，而新鲜噪声从未有帮助。在引导下它停得更晚，多步采样器大约五十次求值，它每步一次求值、积分误差最小，在那里是更好的默认。从论文里取来的网格应当通过同样的检验，然后才替换训练网格。在十次求值时没有求解器到达平台，而在一两步内到达它需要另一类模型（:numref:`sec_diffusion-few-step`）。

## 反演与编辑（Inversion and Editing）

确定性采样器积分一个微分方程，而微分方程可以沿任一方向运行。把它反过来跑，给每幅图像一幅噪声图像，即它的*码*（code），采样器从中再现该图像。码允许在图像之间插值。同一个采样器，从部分加噪的图像出发，或在每一步受到约束，就能编辑和做图像补全，全部不必重新训练。

### 潜码（The Latent Code）

`ddim_invert` 把确定性采样器向上跑，从 $t = 0$ 处的一幅图像走向噪声。每一步从水平 $t$ 走到下一个水平 $t' > t$，用的是 Euler 步

$$\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar\sigma_{t'} - \bar\sigma_t)\, \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_t, \bar\sigma_t),$$

噪声估计读在下端，那是编码器仅有的一点。第一步在 $\bar\sigma = 0$，预测器在那里没有定义，于是改用下一水平的噪声水平来读这幅图像。

```{.python .input #samplers-the-latent-code}
%%tab pytorch
@torch.no_grad()  #@save
def ddim_invert(pred, x, path, steps, t_end=1.0):
    """Deterministic DDIM run backwards, from data x at t = 0 to t_end."""
    a, s = path.grid(steps, 0.0, t_end)
    for i in range(steps):
        j = max(i, 1)  # at t = 0 (sigma = 0) x is read at the next level
        eps = pred(x, a[j], s[j])[1]
        x = a[i + 1] * (x - s[i] * eps) / a[i] + s[i + 1] * eps
    return x
```

```{.python .input #samplers-the-latent-code}
%%tab jax
def ddim_invert(pred, x, path, steps, t_end=1.0):  #@save
    """Deterministic DDIM run backwards, from data x at t = 0 to t_end."""
    a, s = path.grid(steps, 0.0, t_end)
    j = np.maximum(np.arange(steps), 1)  # at t = 0 x is read at the next level
    def step(x, inputs):
        a_t, s_t, a_s, s_s, a_j, s_j = inputs
        eps = pred(x, a_j, s_j)[1]
        return a_s * (x - s_t * eps) / a_t + s_s * eps, None
    return jax.lax.scan(step, x, (a[:-1], s[:-1], a[1:], s[1:], a[j], s[j]))[0]
```

解码器用读在上端的 $\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_{t'}, \bar\sigma_{t'})$ 走回来。两个估计相差 $\hat{\boldsymbol\epsilon}$ 在一步上的变化，因此即使场是精确的，往返也不精确，而它的误差应当像任何一阶误差那样随步长缩小。往返在两个方向上跑同一个场，因此它的误差是那个场上各步的误差，不论这个场对不对。学到的场仍可能做到的，是沿它的轨迹比精确的场变得更快；那时它的往返会比穿过精确场的往返收敛得更慢。我们把 100 张测试图像各按其自己的标签编码再解码，在线性路径上用 10 到 200 步，并把 20,000 个混合点用精确的场送过同样的往返。

```{.python .input #samplers-the-latent-code-1}
%%tab pytorch
x0 = X_test[:100]
pred = d2l.make_pred(d2l.conditional(ema, y_test[:100]), lin, 'velocity')
codes = {n: d2l.ddim_invert(pred, x0, lin, n) for n in (10, 20, 50, 100, 200)}
recon = {n: d2l.ddim_sample(pred, code, lin, n) for n, code in codes.items()}
for n in codes:  # the mixture's points through its exact field, for contrast
    back = d2l.ddim_sample(pred_exact, d2l.ddim_invert(pred_exact, data, lin, n),
                           lin, n)
    print(f'{n:3d} steps: squared error per pixel '
          f'{((recon[n] - x0) ** 2).mean():.4f}, code std {codes[n].std():.2f}; '
          f'mixture {((back - data) ** 2).mean():.4f}')
d2l.show_gray(torch.cat([x0[:8], recon[10][:8], recon[50][:8]]), 3, 8);
```

```{.python .input #samplers-the-latent-code-1}
%%tab jax
x0 = X_test[:100]
pred = d2l.make_pred(d2l.conditional(ema, y_test[:100]), lin, 'velocity')
codes = {n: d2l.ddim_invert(pred, x0, lin, n) for n in (10, 20, 50, 100, 200)}
recon = {n: d2l.ddim_sample(pred, code, lin, n) for n, code in codes.items()}
for n in codes:  # the mixture's points through its exact field, for contrast
    back = d2l.ddim_sample(pred_exact, d2l.ddim_invert(pred_exact, data, lin, n),
                           lin, n)
    print(f'{n:3d} steps: squared error per pixel '
          f'{((recon[n] - x0) ** 2).mean():.4f}, code std {codes[n].std():.2f}; '
          f'mixture {((back - data) ** 2).mean():.4f}')
d2l.show_gray(jnp.concatenate([x0[:8], recon[10][:8], recon[50][:8]]), 3, 8);
```

两次往返都不精确，而且两种误差都稳定下降：从十步到一百步，均方根误差在两边都大约缩小六倍，远不到一阶误差的十倍，而从五十步起图像的误差下降至少和混合一样快。因此学到的场沿它的轨迹并不比精确的场更粗糙，剩下的是各步的误差。在五十步时，在从 $-1$ 到 $1$ 的尺度上，每像素是 0.05 到 0.06，第三行接近原图；在十步时大约是 0.19，第二行失去细节，例如最后一件衬衫的格子图案。

这些码不那么令人满意。它们的标准差（standard deviation）在十步时大约是 0.7，到两百步仍低于 0.9，因此一个能再现其图像的码，比采样器被设计来从中出发的噪声更窄。因此码不是标准高斯噪声的一次典型抽取，而每当我们在码之间插值或在它们附近抽取新的码时，都必须小心。

通过码来编辑真实照片的方法遇到第二个、彼此分开的困难。反演跟随一个场的轨迹，而有引导的采样器积分的是另一个场，因此从码出发的有引导采样离开那条轨迹，不再返回该图像。空文本反演（null-text inversion）:cite:`Mokady.Hertz.Aberman.ea.2023` 通过在每一步优化空标签嵌入来修补这一点，直到有引导的采样器从其码再现该图像。

因为采样器是其码的连续函数，我们可以在两幅图像之间移动，办法是在它们的码之间插值。直线是一条糟糕的路径。在两个范数同为 $r$、夹角为 $\omega$ 的码的中点，范数是 $r \cos(\omega/2)$，当码几乎正交时小一个大约 $\sqrt{2}$ 的因子，而独立的噪声图像正是如此，解码器从未从这么短的码出发过。球面插值（spherical interpolation）改为沿两个码之间的大圆移动，

$$
\begin{aligned}
\mathbf{z}_u &= \frac{\sin\big((1 - u)\omega\big)\, \mathbf{z}_0 + \sin(u \omega)\, \mathbf{z}_1}{\sin \omega}, \\
\cos \omega &= \frac{\mathbf{z}_0^\top \mathbf{z}_1}{\|\mathbf{z}_0\| \|\mathbf{z}_1\|},
\end{aligned}
$$

这保持端点的范数。我们在测试图像中两只短靴的 50 步码之间解码八个点；整行用一个类，让解码器使用一个标签。

```{.python .input #samplers-the-latent-code-2}
%%tab pytorch
i, j = torch.nonzero(y_test[:100] == y_test[0])[:2, 0]  # one class: one field
z0, z1 = codes[50][i], codes[50][j]
omega = torch.arccos(((z0 * z1).sum() / (z0.norm() * z1.norm())).clamp(-1, 1))
u = torch.linspace(0, 1, 8, device=z0.device).reshape(-1, 1, 1, 1)
zs = (torch.sin((1 - u) * omega) * z0 + torch.sin(u * omega) * z1
      ) / torch.sin(omega)
pred_i = d2l.make_pred(d2l.conditional(ema, y_test[i].repeat(8)), lin,
                       'velocity')
d2l.show_gray(d2l.ddim_sample(pred_i, zs, lin, 50), 1, 8);
```

```{.python .input #samplers-the-latent-code-2}
%%tab jax
i, j = jnp.nonzero(y_test[:100] == y_test[0])[0][:2]  # one class: one field
z0, z1 = codes[50][i], codes[50][j]
omega = jnp.arccos(jnp.clip(
    (z0 * z1).sum() / (jnp.linalg.norm(z0) * jnp.linalg.norm(z1)), -1, 1))
u = jnp.linspace(0, 1, 8).reshape(-1, 1, 1, 1)
zs = (jnp.sin((1 - u) * omega) * z0 + jnp.sin(u * omega) * z1
      ) / jnp.sin(omega)
pred_i = d2l.make_pred(d2l.conditional(ema, jnp.full(8, y_test[i])), lin,
                       'velocity')
d2l.show_gray(d2l.ddim_sample(pred_i, zs, lin, 50), 1, 8);
```

形状从一只靴子逐渐变成另一只，但中间的帧看起来更像两只靴子的叠合，而不像第三只。球面插值把码保持在正确的范数上；没有任何东西让解码器把两只靴子之间的码映到第三只靴子。

### 用部分加噪编辑（Editing by Partial Noising）

反演找出能精确再现一幅图像的噪声。做编辑时我们要的是相反的东西：一个忘掉输入细节、保留其布局的起点。:citet:`Meng.He.Song.ea.2022` 因此直接用新鲜噪声给粗略输入 $\mathbf{y}$（例如草图或粗糙的拼贴）加噪，加到中间时刻 $t_0$，即 $\mathbf{x}_{t_0} = \alpha_{t_0} \mathbf{y} + \sigma_{t_0} \boldsymbol\epsilon$，再把采样器从 $t_0$ 跑回数据。噪声藏起真实图像所没有的输入细节，采样器用真实图像确实有的细节替换它们，而粗布局留了下来。时刻 $t_0$ 设定对输入的保真与真实性之间的平衡。这个平衡能有多好？

我们的粗略输入是十张类均值图像，模糊的轮廓，没有一件真实服装看起来像它们，每一张加噪一百次到 $t_0 \in \{0.3, 0.5, 0.7, 1\}$，再在其类标签下用 25 步 DDIM 积回来。我们打印到输入的每像素平方距离（保真）和 1,000 个输出的 FD（真实性）；$t_0 = 0$ 那一行放的是输入。

```{.python .input #samplers-editing-by-partial-noising}
%%tab pytorch
means = torch.stack([X[y == c].mean(0) for c in range(10)])
inputs = means.repeat(100, 1, 1, 1)                  # 1,000 inputs, class i % 10
pred = d2l.make_pred(d2l.conditional(ema, labels), lin, 'velocity')
torch.manual_seed(2)
eps = torch.randn_like(inputs)
edits = {0.0: inputs}
for t0 in (0.3, 0.5, 0.7, 1.0):
    x_t0 = lin.sample(inputs, torch.full((1000,), t0, device=X.device), eps)
    edits[t0] = d2l.ddim_sample(pred, x_t0, lin, 25, t_start=t0).clamp(-1, 1)
for t0, x in edits.items():
    print(f't0 = {t0:.1f}: squared distance to the input '
          f'{((x - inputs) ** 2).mean():.3f}, '
          f'FD {d2l.fid_score(features(x), f_test):.2f}')
d2l.show_gray(torch.cat([x[:10] for x in edits.values()]), 5, 10);
```

```{.python .input #samplers-editing-by-partial-noising}
%%tab jax
means = jnp.stack([X[y == c].mean(0) for c in range(10)])
inputs = jnp.tile(means, (100, 1, 1, 1))             # 1,000 inputs, class i % 10
pred = d2l.make_pred(d2l.conditional(ema, labels), lin, 'velocity')
eps = jax.random.normal(jax.random.key(2), inputs.shape)
edits = {0.0: inputs}
for t0 in (0.3, 0.5, 0.7, 1.0):
    x_t0 = lin.sample(inputs, jnp.full((1000,), t0), eps)
    edits[t0] = d2l.ddim_sample(pred, x_t0, lin, 25, t_start=t0).clip(-1, 1)
for t0, x in edits.items():
    print(f't0 = {t0:.1f}: squared distance to the input '
          f'{((x - inputs) ** 2).mean():.3f}, '
          f'FD {d2l.fid_score(features(x), f_test):.2f}')
d2l.show_gray(jnp.concatenate([x[:10] for x in edits.values()]), 5, 10);
```

输入的 FD 是 85 到 87；随着 $t_0$ 增大，到输入的距离增大，FD 下降。在 $t_0 = 0.3$ 时输出比均值图像更锐利，但斑驳，它们大约 30 的 FD 是十步祖先链的水平，离任何确定性采样器都很远。在 $0.5$ 时它们看起来像带奇怪纹理的服装（11 到 12）。只有在 $0.7$ 时 FD 大约 4，接近十步确定性采样器，而到那时输入留下的只是轮廓和姿态。在 $t_0 = 1$ 时输入消失了：每个输出都是其类的一个新鲜样本，FD 低于 2，并且因为两行从相同的噪声图像出发，$0.7$ 与 $1$ 的行常常看起来相像。对于像类均值这样粗糙的输入，真实性只在一个几乎不留下输入的 $t_0$ 上到来。

### 图像补全（Inpainting）

假设我们知道一幅图像的一部分，比如说上半部分，并想让模型补上其余部分。用 $\mathbf{m}$ 表示在已知像素上为 1 的掩码，$\mathbf{y}$ 表示它们的值。在每一个水平上，我们知道 $\mathbf{x}_s$ 的已知像素应当是什么样子：$\alpha_s \mathbf{y}$ 加上尺度为 $\sigma_s$ 的噪声。替换式图像补全（replacement inpainting）:cite:`song2021score,Lugmayr.Danelljan.Romero.ea.2022` 因此照常取每一步采样器步，然后用新水平上 $\mathbf{y}$ 的一份新鲜的带噪副本覆盖已知像素，

$$\mathbf{x}_s \leftarrow \mathbf{m} \odot \big(\alpha_s \mathbf{y} + \sigma_s \boldsymbol\xi\big) + (\mathbf{1} - \mathbf{m}) \odot \mathbf{x}_s.$$

替换是一种近似。每一步先把所有像素当作已知的那些是自由的那样移动，再用对这一步把它们带到哪里一无所知的噪声覆盖已知的那些。未知像素只通过网络下一次看这张带噪图像才了解到已知像素，因此采样器并不是精确地从给定已知像素时它们的分布中抽取它们。`inpaint` 一次一步地运行采样器，以便给覆盖留出位置。

```{.python .input #samplers-inpainting-and-posterior-sampling-1}
%%tab pytorch
@torch.no_grad()
def inpaint(pred, known, mask, path, steps):
    """DDIM from noise that resets the known pixels (mask 1) at each level."""
    a, s = path.grid(steps)
    x = torch.randn_like(known)
    for i in range(steps):
        x0, eps = pred(x, a[i], s[i])
        x = a[i + 1] * x0 + s[i + 1] * eps            # one DDIM step, eta = 0
        noised = a[i + 1] * known + s[i + 1] * torch.randn_like(x)
        x = mask * noised + (1 - mask) * x            # keep the known pixels
    return x
```

```{.python .input #samplers-inpainting-and-posterior-sampling-1}
%%tab jax
def inpaint(pred, known, mask, path, steps, key):
    """DDIM from noise that resets the known pixels (mask 1) at each level."""
    a, s = path.grid(steps)
    def step(x, inputs):
        a_t, s_t, a_s, s_s, key = inputs
        x0, eps = pred(x, a_t, s_t)
        x = a_s * x0 + s_s * eps                     # one DDIM step, eta = 0
        noised = a_s * known + s_s * jax.random.normal(key, x.shape)
        return mask * noised + (1 - mask) * x, None   # keep the known pixels
    keys = jax.random.split(key, steps + 1)
    x = jax.random.normal(keys[0], known.shape)
    return jax.lax.scan(step, x, (a[:-1], s[:-1], a[1:], s[1:], keys[1:]))[0]
```

我们保留八张测试图像的上半部分，并在每幅图像的标签下、从不同的噪声为每一张要三份补全。各行显示已知的半幅、三份补全和原图。

```{.python .input #samplers-inpainting-and-posterior-sampling-2}
%%tab pytorch
mask = torch.zeros(1, 1, 28, 28, device=X.device)
mask[..., :14, :] = 1                                # the upper half is known
pred = d2l.make_pred(d2l.conditional(ema, y_test[:8].repeat(3)), lin,
                     'velocity')
torch.manual_seed(3)
fills = inpaint(pred, X_test[:8].repeat(3, 1, 1, 1), mask, lin, 50)
d2l.show_gray(torch.cat([X_test[:8] * mask, fills, X_test[:8]]), 5, 8);
```

```{.python .input #samplers-inpainting-and-posterior-sampling-2}
%%tab jax
mask = jnp.zeros((1, 28, 28, 1)).at[:, :14].set(1)  # the upper half is known
pred = d2l.make_pred(d2l.conditional(ema, jnp.tile(y_test[:8], 3)), lin,
                     'velocity')
fills = inpaint(pred, jnp.tile(X_test[:8], (3, 1, 1, 1)), mask, lin, 50,
                jax.random.key(3))
d2l.show_gray(jnp.concatenate([X_test[:8] * mask, fills, X_test[:8]]), 5, 8);
```

大多数补全把已知的半幅延续成其类的一件可信服装，而一幅图像的三份补全彼此不同。近似在接缝处显现：在若干份补全里，衬衫最明显，下半部分的纹理或色调与上半部分不同（练习 :exref:`ex_samplers-repaint` 测量并修补这一点）。

本节的每一个采样器积分的是同一个训练好的场，差别只在于如何积分。这个场本身我们是凭信任接受的：它来自我们选定的目标上的未加权平方误差。下一节问为什么这个损失是对的，以及目标、路径和加权的选择改变了什么。

## 小结

因为训练只依赖于 $\mathbf{x}_t$ 在每个时刻 $t$ 的边缘分布，一个训练好的网络就支撑起由随机性强度 $\eta \ge 0$ 参数化的整个 DDIM 采样器族。在 $\eta = 0$ 时，DDIM 是确定性的，并与概率流常微分方程 $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ 上的 Euler 法重合，所用坐标是重缩放后的 $(\bar{\mathbf{x}}, \bar\sigma) = (\mathbf{x}/\alpha_t, \sigma_t/\alpha_t)$。在我们的 Fashion-MNIST 模型上，确定性常微分方程求解器在小预算和中等预算上始终优于随机采样器（$\eta = 1$ 与祖先链）：线性网格上 Heun 的二阶方法大约用 20 次求值到达模型的 FD 平台，而二阶 Adams–Bashforth 多步求解器以每步一次求值、到 50 次求值时到达有引导的平台。把确定性常微分方程反过来跑（`ddim_invert`）把任意图像映到一个潜在噪声码，从而支持球面潜在插值、部分加噪的图像编辑，以及不必重新训练的替换式图像补全。

## 练习

1. **前向步与马尔可夫成员。** ● 给定 $\mathbf{x}_0$，抽取 $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$，以及来自 :eqref:`eq_diffusion-ddim-family` 的 $\mathbf{x}_s$，使用同一个 $\boldsymbol\epsilon$。
    1. 通过对联合高斯做条件化，计算 $\mathbf{x}_t$ 的均值和协方差，条件是 $\mathbf{x}_s$ 与 $\mathbf{x}_0$。
    1. 证明均值依赖于 $\mathbf{x}_0$，除非 $\tilde\sigma$ 取它在 $\eta = 1$ 处的值，并且那时条件分布就是加噪链的前向步 $\mathbf{x}_t = (\alpha_t / \alpha_s) \mathbf{x}_s + \sqrt{\sigma_t^2 - (\alpha_t / \alpha_s)^2 \sigma_s^2}\, \boldsymbol\nu$，该链见 :numref:`sec_diffusion-gaussian-paths`，并得出这条链是这个族中前向过程为马尔可夫的唯一成员。
    1. 证明，若每一步都取 $\tilde\sigma = 0$，则前向过程是 $\mathbf{x}_t = \alpha_t \mathbf{x}_0 + \sigma_t \boldsymbol\epsilon$，其中同一个 $\boldsymbol\epsilon$ 为所有时刻共享。为什么回归不能把这些前向过程区分开？
   :exlabel:`ex_samplers-forward-step`
1. **高斯数据。** 设数据是一维的，分布为 $\mathcal{N}(0, v)$。
    1. 在坐标 $(\bar x, \bar\sigma)$ 中，证明精确的噪声估计是 $\hat\epsilon = \bar\sigma \bar x / (v + \bar\sigma^2)$，从 $\bar\sigma$ 到 $\bar\sigma'$ 的一次确定性跨步把 $\bar x$ 乘以 $(v + \bar\sigma \bar\sigma') / (v + \bar\sigma^2)$，而精确的流把它乘以 $\sqrt{(v + \bar\sigma'^2) / (v + \bar\sigma^2)}$。
    1. 证明跨步的因子从不大于精确的那个，仅当 $\bar\sigma' = \bar\sigma$ 时相等。这对任意网格上高斯数据的确定性样本的方差意味着什么？
    1. 现在取族 :eqref:`eq_diffusion-ddim-step` 中 $0 \leq \eta \leq 1$、估计精确的任一成员。把 $x_s$ 的方差，这一步从 $x_t \sim \mathcal{N}(0, \alpha_t^2 v + \sigma_t^2)$ 出发，写成 $c = \sqrt{\sigma_s^2 - \tilde\sigma^2}$ 的函数，并用 Cauchy--Schwarz 不等式证明它保持在精确的 $\alpha_s^2 v + \sigma_s^2$ 之下，并随 $\eta$ 增大而下降。这解释了本节打印的哪些散布？
    1. 取 $v = 0.25$，即 `mix` 一个模式的一个坐标的方差。计算确定性样本的标准差 $s$，它们来自 $x_1 \sim \mathcal{N}(0, 1)$，网格是步数为 200、50、20、10 和 5 的方差保持网格。把 $2s^2$（每个坐标具有这一标准差的二维云的散布）与数据的 $0.5$、以及本节打印的散布比较。一个高斯模式所预言的，是混合的收缩、更多，还是更少？
   :exlabel:`ex_samplers-gaussian-data`
1. [extended] **对数信噪比中的二阶采样器。** ●● DPM-Solver-2 :cite:`Lu.Zhou.Bao.ea.2022` 用两次求值从 $\bar\sigma$ 走到 $\bar\sigma'$，第二次在中点 $\bar\sigma_m = \sqrt{\bar\sigma \bar\sigma'}$，位于 $\log \bar\sigma$ 中：$\bar{\mathbf{x}}_m = \bar{\mathbf{x}} + (\bar\sigma_m - \bar\sigma)\, \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$，以及 $\bar{\mathbf{x}}' = \bar{\mathbf{x}} + (\bar\sigma' - \bar\sigma)\, \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_m, \bar\sigma_m)$。
    1. 令 $h = \log(\bar\sigma / \bar\sigma')$。把 $\bar{\mathbf{x}}$ 在这一步上的精确变化写成沿轨迹对 $\hat{\boldsymbol\epsilon}$ 的积分，并证明更新的局部误差是 $O(\bar\sigma h^3)$，而 Euler 步的是 $O(\bar\sigma h^2)$。假设 $\hat{\boldsymbol\epsilon}$ 沿轨迹是 $\log \bar\sigma$ 的光滑函数，并且对 $\mathbf{x} = \bar{\mathbf{x}} / \sqrt{1 + \bar\sigma^2}$ 是 Lipschitz 的，因此常数的量级是 $1/\bar\sigma$，作用在 $\bar{\mathbf{x}}$ 上，当 $\bar\sigma$ 很大时。
    1. 用接口 `pred(x, alpha, sigma)` 实现这个更新，取 $\alpha = 1 / \sqrt{1 + \bar\sigma^2}$ 与 $\sigma = \bar\sigma \alpha$，并用 Euler 法把最后一步走到 $\bar\sigma = 0$。在大约 11、21 和 51 次求值上把它与 `ode_sample`、`heun_sample` 和 `multistep_sample` 比较：在混合上用 `pred_exact`，以到 1,000 步参照的距离来比，在图像上用 FD 来比。
    1. 用在 80 与 0.002 之间按 $\log \bar\sigma$ 均匀隔开的水平重复。在每个预算上，方法和网格的哪种组合最好？
   :exlabel:`ex_samplers-dpm-solver`
1. **最优的逆向方差。** ● 从 $t$ 到 $s$ 的随机步移到后验均值 $\alpha_s \hat{\mathbf{x}}_0 + \sigma_s \kappa \hat{\boldsymbol\epsilon}$，并加上每个坐标方差为 $v$ 的高斯噪声。:citet:`ho2020denoising` 试过前向步方差和后验方差；:citet:`Bao.Li.Zhu.ea.2022` 对任意数据找出了最好的 $v$。假设估计精确，并令 $\bar e_t = \mathbb{E}\|\boldsymbol\epsilon - \hat{\boldsymbol\epsilon}\|^2 / d$ 为时刻 $t$、在 $d$ 维中的精确噪声估计的每坐标误差。
    1. 练习 :exref:`ex_gaussian-paths-gaussian-reversal`a（:numref:`sec_diffusion-integration`）表明，真实的逆向转移 $q(\mathbf{x}_s \mid \mathbf{x}_t)$ 的协方差是 $\tau^2 \mathbf{I} + c^2 \textrm{Cov}(\mathbf{x}_0 \mid \mathbf{x}_t)$，其中 $c$ 是 $\mathbf{x}_0$ 在 $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ 的均值里的系数。把该均值写成 $\alpha_s \mathbf{x}_0 + \sigma_s \kappa \boldsymbol\epsilon$，其中 $\boldsymbol\epsilon = (\mathbf{x}_t - \alpha_t \mathbf{x}_0)/\sigma_t$，并得出 $\tau^2 = \tilde\sigma^2$，即后验方差，以及 $c = k = \alpha_s - \sigma_s \kappa\, \alpha_t / \sigma_t$。真实逆向转移的均值是什么？
    1. 证明，使期望 KL 散度最小的 $v$，这个散度是从 $q(\mathbf{x}_s \mid \mathbf{x}_t)$ 到这一高斯步的，等于 $v^\star = \tilde\sigma^2 + k^2 \bar\sigma_t^2 \bar e_t$，并且 $\bar e_t = 1 - \sigma_t^2\, \mathbb{E}\|\nabla \log p_t(\mathbf{x}_t)\|^2 / d$，因此 $v^\star$ 只由得分得出。
    1. 证明，当数据是一个点时 $v^\star$ 是后验方差，当数据是方差保持路径上的标准高斯时它是前向步方差。
    1. （可选，代码。）用 `pred_exact` 在 50 步方差保持网格上估计混合的 $\bar e_t$，并比较随机步的 20,000 个样本在三种方差下的散布。
   :exlabel:`ex_samplers-optimal-variance`
1. [code] **带协调的图像补全。** ● `inpaint` 的补全可能沿边界与已知的半幅不一致。
    1. 测量接缝：补全的第 13 行与第 14 行之间的平均绝对差，对照真实测试图像的同一量。
    1. RePaint :cite:`Lugmayr.Danelljan.Romero.ea.2022` 让两半交换信息：每一步从 $t$ 到 $s$ 之后，它用前向步把结果加噪回 $t$ 并重复这一步，每个水平 $r$ 次。用 $r \in \{1, 5, 10\}$ 在 50 个水平上实现它，并再次测量接缝。每次重复的代价是什么？
    1. 对每个 $r$ 画一张测试图像的五份补全。它们的变化有多大？
   :exlabel:`ex_samplers-repaint`
1. [code] **朝另一个类编辑。** 用本节的类条件模型，并以 `d2l.make_pred(d2l.cfg(ema, c, gamma), lin, 'velocity')` 来驾驭，其中 `c` 为每幅图像保存一个标签。
    1. 把 100 张裤子的测试图像加噪到 $t_0 \in \{0.3, 0.5, 0.7, 0.9\}$，再用 25 步 DDIM 积回连衣裙的标签，取 $\gamma = 1$ 与 $\gamma = 2$。报告被 `cnn` 分类为连衣裙的输出比例，以及到输入的每像素平方距离，如同编辑那一格。
    1. 从纯噪声出发，用裤子的标签和 $\gamma = 1$ 从 $t = 1$ 采样到 $t^*$，再用连衣裙的标签和 (a) 的两个尺度采样到 $t = 0$（`ddim_sample` 接受 `t_start` 与 `t_end`），其中 $t^* \in \{0.3, 0.5, 0.7, 0.9\}$。画出被分类为连衣裙的比例对 $t^*$ 的曲线，旁边是 (a) 对 $t_0$ 的曲线，并把两者与练习 :exref:`ex_gaussian-paths-commitment-time`（:numref:`sec_diffusion-integration`）在混合上的承诺时刻比较。
    1. 证明，用精确的网络时，两个实验在相同的 $\gamma$ 与 $t_0 = t^*$ 下产生具有相同分布的输出。两条曲线之间还剩下哪些差别，它们从哪里来？

    *（a）改编自 Berkeley CS180/280A 的
    [Project 5A](https://cal-cs180.github.io/fa25/hw/proj5/parta.html)
    （2025 年秋季），第 1.7.3 节。*
   :exlabel:`ex_samplers-class-edit`

[讨论](https://d2l.discourse.group/t/36890)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17.5]{.kicker}

快速扩散采样器、反演与编辑<br>**DDIM 族（η） · Heun 与多步常微分方程求解器 · 步网格的放置 · 常微分方程反演与球面插值 · 部分加噪编辑 · 图像补全**
:::
:::

::: {.slide title="为什么一个训练好的网络支撑许多采样器（Why One Trained Network Supports Many Samplers）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **训练只依赖于单时刻边缘 $p_t(\mathbf{x}_t)$：** 回归损失从不依赖于联合转移 $q(\mathbf{x}_s, \mathbf{x}_t \mid \mathbf{x}_0)$，那是两个噪声水平 $s < t$ 之间的。
- **非马尔可夫逆向族（Song、Meng 与 Ermon，2020）：** 任何从 $t \to s$、保持边缘 $\mathcal{N}(\alpha_s\mathbf{x}_0, \sigma_s^2\mathbf{I})$ 的转移，都与训练好的预测器 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ 一致。
- **快速采样的三根杠杆：** 随机性 $\eta$、更高阶的常微分方程求解器（Heun / 多步），以及步网格的放置（$\bar\sigma_i$）。
:::

::: {.col .fig .big}
@fig:ch17-diff-one-net-many-samplers
:::
:::
:::

::: {.slide title="DDIM 族：拆分噪声预算（The DDIM Family: Splitting the Noise Budget）"}
[保持边缘的逆向步]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_s = \alpha_s \hat{\mathbf{x}}_0 + \sqrt{\sigma_s^2 - \tilde\sigma^2}\,\hat{\boldsymbol\epsilon} + \tilde\sigma\,\boldsymbol\xi, \qquad \tilde\sigma = \eta\,\sigma_s\sqrt{1 - \kappa^2}$$

- **对一切 $\tilde\sigma \in [0, \sigma_s]$ 保持边缘：** 在给定 $\mathbf{x}_0$ 时，正交的保留噪声项与新鲜噪声项的方差是 $(\sigma_s^2 - \tilde\sigma^2) + \tilde\sigma^2 = \sigma_s^2$。
- **DDIM 随机性参数 $\eta \ge 0$：** 把 $\tilde\sigma$ 相对于前向后验的标准差来缩放，所用的是 $\kappa = \bar\sigma_s/\bar\sigma_t < 1$。
:::

::: {.col .fig}
@fig:ch17-diff-ddim-noise-split
:::
:::
:::

::: {.slide title="比较 DDIM（η = 0、1）与祖先链（Comparing DDIM (η = 0, 1) and the Ancestral Chain）"}
[确定性常微分方程对随机链]{.kicker}

令 $\eta = 0$、$\eta = 1$，或使用 Ho 等人的祖先方差，就从完全相同的网络预测 $(\hat{\mathbf{x}}_0, \hat{\boldsymbol\epsilon})$ 定义出三个不同的逆向过程：

::: {.cols .vc}
::: {.col}
- **$\eta = 0$（确定性 DDIM = Euler 常微分方程）：** $\tilde\sigma = 0$，因此 $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sigma_s\hat{\boldsymbol\epsilon}$，或 $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon}$，即 $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}$ 的一步精确 Euler。
- **$\eta = 1$（后验方差 DDIM）：** $\tilde\sigma^2 = \sigma_s^2(1 - \kappa^2)$ 是 $q(\mathbf{x}_s \mid \mathbf{x}_t, \mathbf{x}_0)$ 的精确条件方差（当数据是单个点时精确）。
- **祖先链：** 使用更大的前向步方差 $\sigma_t^2(1 - \kappa^2) = (\sigma_t^2/\sigma_s^2)\tilde\sigma_{\eta=1}^2$（对 VP 上的 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 数据精确）。
:::

::: {.col .fig}
![](../img/mdl-diffusion-two-samplers.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="二维混合上的一阶跨步误差（First-Order Stride Error on the 2D Mixture）" layout="tight"}
[跨步数预算的精确预测器]{.kicker}

::: {.cols .vc}
::: {.col}
运行 DDIM（$\eta = 0, 1$）和祖先链，使用精确混合预测器 `pred_exact`，从 $20{,}000$ 个起点、跨 $N \in \{5, 10, 20, 50, 200, 1000\}$ 步，就把纯粹的离散化误差分离出来：

- **$O(1/N)$ 的一阶收敛：** 平均 $L_2$ 距离，对 $\eta = 0$ 的样本到 1,000 步轨迹，在 $N$ 每翻一倍时减半（$0.40$，在 $5$ 步 $\to$ $0.21$，在 $10$ $\to$ $0.04$，在 $50$）。
- **粗步上系统性的模式收缩：** 在 $N = 10$ 步时，确定性 DDIM（$\eta = 0$）把模式内散布收到 **$0.38$**（真实数据是 $0.48$），因为把 $\hat{\boldsymbol\epsilon}$ 在跨步上保持常数会去掉过多的噪声。
:::

::: {.col .fig}
@!samplers-skipping-steps-on-the-running-example[out=2]
:::
:::
:::

::: {.slide title="二维混合上的一阶跨步误差（续）（First-Order Stride Error on the 2D Mixture (cont.)）" layout="tight"}
[跨步数预算的精确预测器]{.kicker}

@!samplers-skipping-steps-on-the-running-example[out=1]

- **为什么 $\eta = 1$ 收得更紧（$0.32$）：** 用正交的新鲜噪声替换相关的保留噪声 $\hat{\boldsymbol\epsilon}$，换成 $\boldsymbol\xi$，消去了与 $\hat{\mathbf{x}}_0$ 的正交叉项，而祖先链把散布过度膨胀到 **$0.52$**。
:::

::: {.slide title="二阶积分：Heun 的预测–校正（Second-Order Integration: Heun's Predictor–Corrector）"}
[把离散化误差从 O(h) 降到 O(h²)]{.kicker}

::: {.cols .vc}
::: {.col}
$$\bar{\mathbf{x}}' = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\,\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_t, \bar\sigma_t), \qquad \bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\,\frac{\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_t, \bar\sigma_t) + \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}', \bar\sigma_s)}{2}$$

- **梯形斜率平均：** 取一步 Euler 试探到 $\bar{\mathbf{x}}'$，并平均起点与终点的斜率（每步 $2$ 次网络函数求值（network function evaluation, NFE）），把局部误差从 $O(\Delta^2)$ 降到 $O(\Delta^3)$。
- **在 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 上的定量检验（$\bar\sigma: 1 \to 0.5$）：** 精确因子是 $0.7906$；Euler 给出 $0.7500$（误差 $-0.0406$），而 Heun 给出 $0.8000$（$4.3\times$ 更小的误差 $+0.0094$）。
:::

::: {.col .fig}
@fig:ch17-diff-heun-2nd-order
:::
:::
:::

::: {.slide title="指数积分器与多步求解器（Exponential Integrators and Multistep Solvers）"}
[每步一次求值的二阶精度]{.kicker}

::: {.cols .vc}
::: {.col}
$$\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + \Delta\!\left(\hat{\boldsymbol\epsilon}_t + \frac{\Delta}{2\Delta'}\big(\hat{\boldsymbol\epsilon}_t - \hat{\boldsymbol\epsilon}'\big)\right)$$

- **指数积分器坐标（$\bar{\mathbf{x}} = \mathbf{x}/\alpha_t$）：** 把线性漂移解析地积分掉，留下 $d\bar{\mathbf{x}}/d\bar\sigma = \hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}, \bar\sigma)$，完全由神经网络驱动。
- **二阶 Adams–Bashforth（`multistep_sample` / DPM-Solver++）：** 复用缓存的斜率 $\hat{\boldsymbol\epsilon}'$，来自上一步 $\Delta'$，线性外推到中点，**每步 1 次 NFE**。
:::

::: {.col .fig}
@fig:ch17-diff-multistep-ab2
:::
:::
:::

::: {.slide title="步网格的放置：线性、VP 与 EDM 网格（Step-Grid Placement: Linear vs. VP vs. EDM Grids）"}
[求解器应当把求值花在哪里？]{.kicker}

Karras 等人（2022）把**采样步网格** $\{\bar\sigma_0, \ldots, \bar\sigma_N\}$ 与训练调度解耦，提出多项式的 **EDM 网格**，在 $\bar\sigma^{1/\rho}$ 上均匀隔开（$\bar\sigma_{\max} = 80, \bar\sigma_{\min} = 0.002, \rho = 7$）：

$$\bar\sigma_i = \Big(\bar\sigma_{\max}^{1/\rho} + \frac{i}{N - 1}\big(\bar\sigma_{\min}^{1/\rho} - \bar\sigma_{\max}^{1/\rho}\big)\Big)^\rho, \qquad i = 0, \ldots, N - 1, \quad \bar\sigma_N = 0$$

@!samplers-second-order-and-the-step-grid

- **$\bar\sigma = \sigma/\alpha$ 分配上的对照：** 在 10 步预算上，VP 与 EDM 网格把 $4$ 步花在很高的噪声上（$\bar\sigma > 4$，那里图像几乎是纯高斯噪声、轨迹是直的），而线性网格跳过 $\infty \to 9 \to 4$，并把 **$7$ 步（共 $10$ 步）放在结构形成的关键带 $\bar\sigma \in [0.11, 4.0]$**。
:::

::: {.slide title="服装上的确定性采样器与随机采样器（Deterministic vs. Stochastic Samplers on Garments）"}
[跨步数的经验基准]{.kicker}

在我们训练好的类条件 Fashion-MNIST U-Net 上，我们在三份配对的噪声抽取上评估 1,000 样本的 FD（均值 $\pm$ 半极差；真实对真实的地板大约是 $0.9$，半极差为 $0.15$–$0.2$）：

@!samplers-quality-against-evaluations-on-images-3

- **确定性 DDIM（$\eta = 0$）在每一个 $\le 200$ 步的预算上都占优：** 比 $\eta = 1$ 的 FD 低三分之一到将近一半，跨 $10$–$200$ 步，并且在 $50$ 步（$\approx 1.7$–$1.8$）已经接近 $1{,}000$ 步的平台（$\approx 1.3$）。
- **为什么祖先链在 $\le 100$ 步时失败：** 它的前向步方差 $\sigma_t^2(1 - \kappa^2)$ 在粗网格上为图像注入了远远过多的噪声，得分 $\mathrm{FD} \approx 8$–$11$，在 $50$ 步（比大约 $5.4$ 的 10 步 DDIM 更差），并且只与 $\eta = 0$ 打平，在 $1{,}000$ 步时。
:::

::: {.slide title="相等求值次数下的求解器阶与步网格（Solver Order vs. Step Grid at Equal Evaluations）"}
[为 Euler、Heun 与多步求解器做基准]{.kicker}

在相等的**网络函数求值**上比较 Euler、Heun（每步 $2$ 次 NFE）和二阶 Adams–Bashforth 多步（每步 $1$ 次 NFE），跨三张网格，表明网格放置与求解器的阶强烈地相互作用：

@!samplers-quality-against-evaluations-on-images-6
:::

::: {.slide title="FD 收敛对网络函数求值（FD Convergence vs. Network Function Evaluations）"}
[到达模型的渐近平台]{.kicker}

把 FD 对总网络求值画在双对数轴上，显示每个求解器多快饱和于模型的渐近质量天花板（$\mathrm{FD} \approx 1.15$–$1.30$）：

::: {.cols .vc}
::: {.col}
- **20 次求值配上二阶 Heun 就够：** 在线性网格上，Heun 到达 $\mathrm{FD} \approx 1.2$–$1.3$，仅仅 $20$ 次求值（$11$ 步），对齐 $1{,}000$ 步祖先，计算量是 **$1/50\text{th}$**。
- **多步 50 次，Euler 50 到 100：** 多步求解器在线性网格上到达 $\approx 1.2$–$1.3$，到 $50$ 次求值时；Euler 在那里仍是 $\approx 1.4$–$1.5$。
- **为什么 EDM 网格在这里的 $10$–$20$ 次 NFE 上落后：** 把 $40\%$ 的步花在 $\bar\sigma > 4$，饿着了 $28 \times 28$ 的服装形成的中间区间。
:::

::: {.col .fig}
@!samplers-quality-against-evaluations-on-images-4
:::
:::
:::

::: {.slide title="引导下的轨迹误差与 FD（γ = 1、2）（Trajectory Error vs. FD Under Guidance (γ = 1, 2)）"}
[对照 200 次 NFE 参照比较求解器]{.kicker}

更低的 FD 是否总意味着更小的逐图像常微分方程积分误差？我们测量到 200 次 NFE 的 Heun 参照的每像素均方根距离，并与 FD 并列，在 $\gamma = 1$（无引导的条件）和 $\gamma = 2$（无分类器引导）处：

@!samplers-quality-against-evaluations-on-images-7

- **分布的 FD 对逐点轨迹精度：** 在 $10$ 次 NFE（$\gamma = 1$）时，Heun 的逐点均方根误差*大于* Euler（$0.12$–$0.13$ 对大约 $0.1$），然而 FD **只有一半**（大约 $1.6$ 对大约 $3.2$）：Euler 把图像模糊向均值，而 Heun 画出略微越过精确轨迹的锐利服装。
- **在引导下（$\gamma = 2$），多步胜出：** 外推 $(1-\gamma)\mathbf{u}_\varnothing + \gamma\mathbf{u}_c$ 使常微分方程变刚；二阶多步既取得最低的均方根轨迹误差，又到达 $\gamma = 2$ 的 FD 平台，在 $50$ 次求值时。
:::

::: {.slide title="从共享噪声看采样器的瑕疵（Visualizing Sampler Artifacts from Shared Noise）"}
[确定性收敛对祖先麻点]{.kicker}

从完全相同的初始噪声 $\mathbf{z}$ 和类标签、用四种采样器生成八件服装，让那张定量的表一眼可见：

::: {.cols .vc}
::: {.col}
- **第 1 行（祖先，50 步）：** 多余的前向步方差在背景和织物上留下可见的椒盐麻点。
- **第 2 行（DDIM，10 步）：** 抹掉细小的印花和领口边缘。
- **第 3 与第 4 行（DDIM 50 对 Heun 20 次 NFE）：** 在姿态、明暗和锐利细节上逐列吻合，证实两者收敛到同一个确定性常微分方程映射。
:::

::: {.col .fig}
@!samplers-quality-against-evaluations-on-images-5
:::
:::
:::

::: {.slide title="选择采样器的实用规程（Practical Protocol for Selecting a Sampler）"}
[如何为新模型调节采样]{.kicker}

因为最优步数依赖于图像分辨率、训练调度和引导尺度 $\gamma$，部署新模型时使用配对的翻倍规程：

1. **固定配对的噪声种子和一个校准过的度量：** 抽取固定的验证噪声张量 $\mathbf{Z}$（$n \ge 1{,}000$），并在同样的 $n$ 上对照真实对真实的参照地板测量 FD。
2. **在模型原生的训练网格上从确定性开始：** 对 $\gamma = 1$ 用二阶 Heun，对有引导的生成 $\gamma > 1$ 用二阶多步 / DPM-Solver++(2M)，网格用训练路径的。
3. **把 NFE 翻倍，直到 FD 的变化小于各次运行之间的散布：** 一旦把求值翻倍（$10 \to 20 \to 50 \to 100$）使 FD 的移动小于多种子的极差，求解器的离散化误差就可忽略，剩下的到真实地板的差距是模型容量或训练误差。
:::

::: {.slide title="确定性常微分方程反演：图像到潜码（Deterministic ODE Inversion: Image to Latent Code）"}
[把概率流常微分方程向前跑]{.kicker}

因为概率流常微分方程是确定性且可逆的，从 $t = 0$ 到 $1$ 向上做 Euler 步（`ddim_invert`）把任意真实图像 $\mathbf{x}_0$ 编码成潜在噪声码 $\mathbf{z} = \mathbf{x}_1$：

$$\bar{\mathbf{x}}_{t'} = \bar{\mathbf{x}}_t + (\bar\sigma_{t'} - \bar\sigma_t)\,\hat{\boldsymbol\epsilon}(\bar{\mathbf{x}}_t, \bar\sigma_t), \qquad t' > t$$

@!samplers-the-latent-code-1
:::

::: {.slide title="分析往返反演误差与码的范数（Analyzing Round-Trip Inversion Error and Code Norm）"}
[为什么反演得到的码比 N(0, I) 更窄]{.kicker}

::: {.cols .vc}
::: {.col}
- **局部斜率不匹配：** 向前的 Euler（$t \to t'$）求值 $\hat{\boldsymbol\epsilon}$，在下端 $t$，而逆向的 Euler（$t' \to t$）求值 $\hat{\boldsymbol\epsilon}$，在上端 $t'$。
- **离散化误差，不是场的粗糙：** 随着步数增加 $10 \to 50 \to 200$，往返均方误差下降超过 $100\times$（$\approx 0.035 \to \approx 0.003 \to 0.0002$），在我们的 U-Net 上和精确的二维神谕上都是如此。
- **码范数的收缩（`std` $\approx 0.7$–$0.85 < 1$）：** 向前的 Euler 在弯曲路径上对方差放大不足。
:::

::: {.col .fig .big}
@fig:ch17-diff-roundtrip-inversion
:::
:::
:::

::: {.slide title="潜在空间中的球面插值（Slerp）（Spherical Interpolation (Slerp) in Latent Space）"}
[在两幅真实图像之间穿行]{.kicker}

为什么不能线性插值（$(1 - u)\mathbf{z}_0 + u\mathbf{z}_1$），对象是两个反演得到的噪声码 $\mathbf{z}_0, \mathbf{z}_1 \in \mathbb{R}^{784}$？

- **高维范数坍缩的危险：** $d = 784$ 维中两个独立的高斯向量几乎正交（$\omega \approx \pi/2$），范数 $r \approx \sqrt{d}$。它们的线性中点 $\frac{1}{2}(\mathbf{z}_0 + \mathbf{z}_1)$ 的范数是 $r / \sqrt{2} \approx 0.71\,r$，完全落在去噪器受训练的 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 壳之外。
- **球面线性插值（spherical linear interpolation, Slerp）：** 沿常半径 $r$ 的大圆旋转，它连接 $\mathbf{z}_0$ 与 $\mathbf{z}_1$，夹角为 $\cos\omega = \frac{\mathbf{z}_0^\top \mathbf{z}_1}{\|\mathbf{z}_0\|\|\mathbf{z}_1\|}$：
  $$\mathbf{z}_u = \frac{\sin\big((1 - u)\omega\big)\,\mathbf{z}_0 + \sin(u\omega)\,\mathbf{z}_1}{\sin\omega}, \qquad u \in [0, 1]$$

@!samplers-the-latent-code-2
:::

::: {.slide title="用部分加噪编辑（SDEdit）（Editing by Partial Noising (SDEdit)）" layout="tight"}
[用输入保真换样本真实性]{.kicker}

::: {.cols .vc}
::: {.col}
给定粗略的用户草图或模糊合成 $\mathbf{y}$（这里是 10 张模糊的类均值轮廓，$\mathrm{FD} \approx 87$），**SDEdit**（Meng 等人，2022）把 $\mathbf{y}$ 腐蚀到中间时刻 $t_0 \in (0, 1]$，并从 $t_0$ 向后积分到 $0$：

$$\mathbf{x}_{t_0} = \alpha_{t_0}\mathbf{y} + \sigma_{t_0}\boldsymbol\epsilon \implies \hat{\mathbf{x}}_0$$

- **小的 $t_0 = 0.3$（高保真，真实性差）：** 把到输入的像素均方误差保持得很小（$\approx 0.02$），但噪声太弱，抹不掉不自然的模糊（$\mathrm{FD} \approx 30$）。
- **合适的点 $t_0 = 0.7$：** 噪声抹掉高频模糊，同时 $\alpha_{0.7} = 0.3$ 保留粗略的姿态和轮廓，合成锐利的纹理（$\mathrm{FD} \approx 4$）。
- **完全的噪声 $t_0 = 1.0$：** 完全忘掉 $\mathbf{y}$（$\mathrm{FD}$ 低于 $2$）。
:::

::: {.col .fig}
@!samplers-editing-by-partial-noising[out=2]
:::
:::
:::

::: {.slide title="用部分加噪编辑（SDEdit）（续）（Editing by Partial Noising (SDEdit) (cont.)）"}
[用输入保真换样本真实性]{.kicker}

随着 $t_0$ 增大，到输入 $\mathbf{y}$ 的距离上升，而 FD 下降：

@!samplers-editing-by-partial-noising[out=1]
:::

::: {.slide title="零样本替换式图像补全（Zero-Shot Replacement Inpainting）"}
[在部分像素观测上条件化]{.kicker}

给定已知像素 $\mathbf{y}$，位于二值掩码 $\mathbf{m} \in \{0, 1\}^{28 \times 28}$ 上（这里是图像的上半部分），**替换式图像补全**（Song 等人，2021）运行标准 DDIM 步，并在每一个水平 $s$ 用 $\mathbf{y}$ 的一份新鲜带噪副本覆盖被掩的区域：

::: {.cols .vc}
::: {.col}
$$\mathbf{x}_s \leftarrow \mathbf{m} \odot \big(\alpha_s\mathbf{y} + \sigma_s\boldsymbol\xi\big) + (\mathbf{1} - \mathbf{m}) \odot \mathbf{x}_s$$

- **不必重新训练：** 不同的初始噪声抽取产生多样的下半部分补全。
- **边界接缝的限制：** 因为未掩的步和覆盖是分开发生的，纹理不匹配可能出现在第 14 行的接缝（由 RePaint 的来回重采样步补救；Lugmayr 等人，2022）。
:::

::: {.col .fig}
@!samplers-inpainting-and-posterior-sampling-2
:::
:::
:::

::: {.slide title="概念检查：DDIM、Heun 与 Slerp 几何（Concept Check: DDIM, Heun, and Slerp Geometry）"}
[检查你的理解]{.kicker}

检验你对快速扩散求解器和确定性反演的理解：

1. **$\eta = 1$ 时的噪声替换比例：** 在 10 步 VP 网格上，第一步从 $\bar\sigma_t = 152$ 降到 $\bar\sigma_s = 59$。由于 $\mathrm{SNR} = 1/\bar\sigma^2$，有多大比例 $f = 1 - \mathrm{SNR}_t/\mathrm{SNR}_s$，针对水平 $s$ 的噪声方差，被新鲜噪声 $\boldsymbol\xi$ 替换，当 $\eta = 1$ 时？
2. **为什么祖先采样在 50 步时起麻点：** 为什么 50 步祖先链产生颗粒状图像（$\mathrm{FD} \approx 8$–$11$），而 50 步 DDIM（$\eta = 0$）是清晰的（$\mathrm{FD} \approx 1.7$–$1.8$），尽管两者在 $1{,}000$ 步时打平？
3. **DDIM 往返反演何时精确？** 在精确的速度神谕下，对什么样的数据分布，`ddim_sample(ddim_invert(x0))` 在仅仅 $1$ 步内精确，以及为什么两个码 $\mathbf{z}_0, \mathbf{z}_1$ 之间的线性插值会失败？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $\kappa^2 = \mathrm{SNR}_t / \mathrm{SNR}_s = (\bar\sigma_s / \bar\sigma_t)^2 = (59 / 152)^2 \approx 0.151$，因此 $f = 1 - \kappa^2 \approx \mathbf{84.9\%}$ 的噪声方差被新鲜噪声替换。
2. 祖先链注入前向步方差 $\sigma_t^2(1 - \kappa^2) = (\sigma_t^2/\sigma_s^2)\tilde\sigma_{\eta=1}^2$。在低噪声的 50 步网格上，$\sigma_t^2/\sigma_s^2 \gg 1$，在服装已经几乎被确定时注入过多噪声；在 $1{,}000$ 步时，$\sigma_t^2/\sigma_s^2 \approx 1$。
3. 当 $\hat{\boldsymbol\epsilon}$ 沿轨迹为常数时（单个数据点），反演在 1 步内精确。对两个范数为 $r$ 的正交码，线性中点 $\frac{1}{2}(\mathbf{z}_0 + \mathbf{z}_1)$ 的范数收缩到 $r/\sqrt{2} \approx 0.71r$，落到单位高斯壳之外。
:::
:::

::: {.slide title="小结：快速采样器、反演与编辑（Summary: Fast Samplers, Inversion, and Editing）"}
[要点]{.kicker}

| 方法 / 工具 | $(\bar{\mathbf{x}}, \bar\sigma) = (\mathbf{x}/\alpha, \sigma/\alpha)$ 中的更新规则 | 每步的阶与代价 | 关键的经验结果与角色 |
| :--- | :--- | :--- | :--- |
| **DDIM（$\eta = 0$）** | $\bar{\mathbf{x}}_s = \bar{\mathbf{x}}_t + (\bar\sigma_s - \bar\sigma_t)\hat{\boldsymbol\epsilon}_t$ | 一阶（$O(h)$），1 次 NFE | 流常微分方程上的精确 Euler；需要 $50$–$100$ 次 NFE 才能到达平台 |
| **随机 DDIM（$\eta > 0$）** | $\mathbf{x}_s = \alpha_s\hat{\mathbf{x}}_0 + \sqrt{\sigma_s^2 - \tilde\sigma^2}\hat{\boldsymbol\epsilon} + \tilde\sigma\boldsymbol\xi$ | 一阶随机微分方程，1 次 NFE | $\eta = 1$ 使用后验方差；落后于 $\eta = 0$，在 $\le 200$ 步时 |
| **Heun 法** | 起点斜率与试探斜率的 Euler 平均 | 二阶（$O(h^2)$），2 次 NFE | 在线性网格上用 **$20$ 次 NFE** 到达渐近 FD 平台 |
| **多步（AB2 / DPM++）** | $\bar{\mathbf{x}}_t + \Delta\big(\hat{\boldsymbol\epsilon}_t + \frac{\Delta}{2\Delta'}(\hat{\boldsymbol\epsilon}_t - \hat{\boldsymbol\epsilon}')\big)$ | 二阶（$O(h^2)$），1 次 NFE | 复用先前的斜率；无分类器引导下最好的求解器（$\gamma = 2$） |
| **DDIM 反演与 Slerp** | 向前 Euler $t: 0 \to 1$；大圆弧 | 往返误差 $O(h)$ | 把真实图像编码成噪声码 $\mathbf{z}$，同时保持 $\|\mathbf{z}\|$ |
| **SDEdit 与图像补全** | 从 $t_0 \in (0, 1)$ 出发，或覆盖掩码 $\mathbf{m}$ | 零样本（不必重新训练） | $t_0$ 在保真与真实性之间权衡；掩码覆盖填上缺失区域 |
:::
