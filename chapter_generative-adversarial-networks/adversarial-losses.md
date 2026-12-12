# 生成对抗网络之外的对抗损失（Adversarial Losses Beyond GANs）
:label:`sec_gan_beyond`

预测房价这样的单个标量时，最小化均方误差（$L_2$ 损失）是常规做法。在条件图像生成问题上，例如超分辨率（super-resolution）（把低分辨率缩略图 $c$ 映成高分辨率图像 $x$）或草图到照片的翻译（pix2pix，:citet:`Isola.Zhu.Zhou.ea.2017`），逐像素的 $L_2$ 和 $L_1$ 回归损失会给出模糊的输出。许多彼此不同的高分辨率纹理对应同一个低分辨率输入，最小化逐像素平方误差会迫使网络输出它们的条件均值（conditional mean）$\mathbb{E}[x \mid c]$，这块模糊不属于任何一张说得通的清晰图像。把回归损失和一个判别器（discriminator）$D(x, c)$ 配在一起——它给“这张输出对条件 $c$ 是否真实”打分——就能把尖锐的高频细节找回来。

这个机制说明，为什么即便扩散（diffusion）和流匹配（flow-matching）模型（:numref:`chap_diffusion`）已经在通用图像合成里取代了单独的生成对抗网络（generative adversarial network, GAN），对抗损失仍然用得很广。学到的判别器仍然在训练从多步扩散模型蒸馏（distill）出来的一步生成器、潜扩散模型所依赖的图像自编码器（图像分词器，tokenizer），以及从频谱图（spectrogram）重建语音波形的神经声码器（vocoder）。下面我们在一个最小的双峰（bimodal）回归问题上分析条件均值的平均效应，说明为什么从高噪声去噪教师做一步蒸馏、若没有判别器，就会坍到条件均值，并总结对抗损失在现代生成管线里用在哪里。

```{.python .input #adversarial-losses-adversarial-losses-beyond-gans}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #adversarial-losses-adversarial-losses-beyond-gans}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 条件均值与多峰目标（Conditional Means and Multimodal Targets）

### 条件均值分解（The Conditional-Mean Decomposition）

令 $g(c)$ 是给定条件 $c$ 时对 $x$ 的确定性预测器，令 $\mu(c) = \mathbb{E}[x \mid c]$ 表示条件均值。在 $\mathbb{E}[\|x - g(c)\|^2]$ 里加上再减去 $\mu(c)$，交叉项 $2\,\mathbb{E}[\langle x - \mu(c), \mu(c) - g(c) \rangle] = 0$ 就消去了（按给定 $c$ 的迭代期望），留下正交分解：

$$
\begin{aligned}
\mathbb{E}\big[(x - g(c))^2\big]
&= \mathbb{E}\big[(x - \mu(c))^2\big] + \mathbb{E}\big[(\mu(c) - g(c))^2\big].
\end{aligned}
$$
:eqlabel:`eq_beyond_condmean`

第一项是不可约的条件方差 $\operatorname{Var}(x \mid c)$，第二项是 $g(c)$ 到 $\mu(c)$ 的平方距离。于是平方误差被条件均值 $g^\star(c) = \mu(c)$ 唯一最小化。当 $p(x \mid c)$ 是单峰且集中时，$\mu(c)$ 是一个有代表性的目标；当 $p(x \mid c)$ 是多峰（multimodal）时，$\mu(c)$ 落在模式之间的低密度区域。把 $L_2$ 换成 $L_1$ 损失 $\mathbb{E}[|x - g(c)|]$，只是把条件均值换成逐坐标的条件中位数（conditional median）（练习 :exref:`ex_adversarial-losses-mean-and-median`），它同样落在对称双峰分布的支撑之外。

### 双峰两带基准（A Bimodal Two-Band Benchmark）
:label:`subsec_gan_beyond_capacity`

考虑一个一维条件分布，$c \sim \textrm{Uniform}[-1, 1]$，两条平行的数据带（band）中间隔着一条空走廊（empty corridor）：

$$
\begin{aligned}
x &= c + b + 0.05\,\xi, \\
b &\in \{-1, +1\} \textrm{ with probability } \tfrac12 \textrm{ each},
\quad \xi \sim \mathcal{N}(0, 1).
\end{aligned}
$$
:eqlabel:`eq_beyond_twoband`

条件均值 $\mu(c) = c$ 沿着两条带 $x = c \pm 1$ 之间的空走廊走下去，达到 $\mathbb{E}[(x - \mu(c))^2] = 1 + 0.05^2 = 1.0025$。对照之下，承诺走上带 $g(c) = c + 1$ 的预测器，平方误差是 $\tfrac12(0) + \tfrac12(2^2) + 0.05^2 = 2.0025$——是它的两倍。所以平方误差会惩罚“承诺到一个有效数据模式上”这件事。

可是条件判别器 $D(x, c)$ 估计的是对数密度比（:numref:`sec_gan_conditional`）：

$$
D^\star(x, c) = \log \frac{p(x, c)}{q(x, c)}.
$$

在 $p(x, c) \approx 0$ 的空走廊里，$D^\star(x, c)$ 是很强的负数，所以最小化非饱和对抗损失 $-\log \sigma(D(\hat x, c))$，会把预测器 $\hat x = g(c)$ 推到其中一条高密度数据带上。

我们用同一个实验来检验：从同一组初始权重训练两个一样的、两层隐藏层的 $\tanh$ 多层感知机（`g_mse` 与 `g_adv`）。`g_mse` 最小化平方误差，`g_adv` 则对着一个泄漏 ReLU（leaky ReLU）判别器 $D(x, c)$ 训练，用的是 `d2l.gan_loss_D` 和 `d2l.gan_loss_G`（:numref:`sec_gan_convergence`）。

```{.python .input #adversarial-losses-the-capacity-argument-1}
%%tab pytorch
def make_bands(n):
    """Draw n pairs (c, x) from the two bands x = c + b + 0.05 xi."""
    c = torch.rand(n, 1) * 2 - 1
    b = torch.randint(0, 2, (n, 1)) * 2.0 - 1.0
    return c, c + b + 0.05 * torch.randn(n, 1)

torch.manual_seed(0)
g_mse = d2l.make_mlp([1, 32, 32, 1], nn.Tanh())
g_adv = d2l.make_mlp([1, 32, 32, 1], nn.Tanh())
g_adv.load_state_dict(g_mse.state_dict())  # both students start alike
D = d2l.make_mlp([2, 32, 32, 1], nn.LeakyReLU(0.2))
c_data, x_data = make_bands(200)  # a data sample for the plot
```

```{.python .input #adversarial-losses-the-capacity-argument-1}
%%tab jax
def make_bands(key, n):
    """Draw n pairs (c, x) from the two bands x = c + b + 0.05 xi."""
    k_c, k_b, k_xi = jax.random.split(key, 3)
    c = jax.random.uniform(k_c, (n, 1), minval=-1, maxval=1)
    b = jax.random.rademacher(k_b, (n, 1), dtype=jnp.float32)
    return c, c + b + 0.05 * jax.random.normal(k_xi, (n, 1))

rngs = nnx.Rngs(0)
g_mse = d2l.make_mlp([1, 32, 32, 1], nnx.tanh, rngs=rngs)
g_adv = nnx.clone(g_mse)  # both students start alike
D = d2l.make_mlp([2, 32, 32, 1], lambda h: nnx.leaky_relu(h, 0.2), rngs=rngs)
key_mse, key_adv, key_data = jax.random.split(rngs(), 3)
c_data, x_data = make_bands(key_data, 200)  # a data sample for the plot
```

第一个学生（student）用 Adam 最小化平方误差，学习率沿余弦从 0.01 衰减到零，共 2,000 步。它停在哪里不用做实验也知道：按 :eqref:`eq_beyond_condmean`，它应当跟着直线 $x = c$ 走，离每条带都是一个单位。它是第二个学生的对照。

```{.python .input #adversarial-losses-two-bands-1}
%%tab pytorch
def train_mse(g, num_steps=2000, batch_size=128, lr=0.01):
    opt = torch.optim.Adam(g.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, num_steps)
    for _ in range(num_steps):
        c, x = make_bands(batch_size)  # a fresh batch at every step
        opt.zero_grad()
        ((g(c) - x) ** 2).mean().backward()
        opt.step()
        sched.step()

train_mse(g_mse)
```

```{.python .input #adversarial-losses-two-bands-1}
%%tab jax
@nnx.jit(static_argnums=3)
def mse_step(g, opt, key, batch_size):
    c, x = make_bands(key, batch_size)  # a fresh batch at every step
    opt.update(g, nnx.grad(lambda g_: ((g_(c) - x) ** 2).mean())(g))

def train_mse(g, key, num_steps=2000, batch_size=128, lr=0.01):
    schedule = optax.cosine_decay_schedule(lr, num_steps)
    opt = nnx.Optimizer(g, optax.adam(schedule), wrt=nnx.Param)
    for k in jax.random.split(key, num_steps):
        mse_step(g, opt, k, batch_size)

train_mse(g_mse, key_mse)
```

第二个学生玩的是对数损失博弈，损失是 :numref:`sec_gan_convergence` 的 `d2l.gan_loss_D` 和 `d2l.gan_loss_G`。每一步，评论家（critic）在真实对 $(x, c)$ 对预测对 $(\hat x, c)$ 上走一步 logistic 回归，然后学生对着更新后的评论家，在 $-\log \sigma\big(D(\hat x, c)\big)$ 上走一步。预测带着数据的观测噪声进入博弈，$\hat x = g(c) + 0.05\,\xi'$，其中 $\xi' \sim \mathcal{N}(0, 1)$ 是新抽的，所以两个分布的差别在质量放在哪里，不在有多光滑。一场博弈比一次回归慢，所以这个学生走 8,000 步；平方误差的学生在 2,000 步时已经在最优点，再走也不会动。

```{.python .input #adversarial-losses-two-bands-2}
%%tab pytorch
def train_adversarial(g, D, num_steps=8000, batch_size=128):
    opt_G = torch.optim.Adam(g.parameters(), lr=1e-3)
    opt_D = torch.optim.Adam(D.parameters(), lr=2e-3)
    for _ in range(num_steps):
        c, x = make_bands(batch_size)
        x_hat = g(c) + 0.05 * torch.randn(batch_size, 1)  # the data's noise
        real, fake = torch.cat([c, x], 1), torch.cat([c, x_hat], 1)
        opt_D.zero_grad()
        d2l.gan_loss_D(D, real, fake.detach()).backward()
        opt_D.step()
        opt_G.zero_grad()
        d2l.gan_loss_G(D, real, fake).backward()
        opt_G.step()

train_adversarial(g_adv, D)
```

```{.python .input #adversarial-losses-two-bands-2}
%%tab jax
@nnx.jit(static_argnums=5)
def adversarial_step(g, D, opt_G, opt_D, key, batch_size):
    k_data, k_xi = jax.random.split(key)
    c, x = make_bands(k_data, batch_size)
    xi = jax.random.normal(k_xi, (batch_size, 1))  # the data's noise
    real = jnp.concatenate([c, x], 1)
    fake = lambda g_: jnp.concatenate([c, g_(c) + 0.05 * xi], 1)
    loss_D = lambda D_: d2l.gan_loss_D(D_, real, fake(g))
    opt_D.update(D, nnx.grad(loss_D)(D))
    loss_G = lambda g_: d2l.gan_loss_G(D, real, fake(g_))
    opt_G.update(g, nnx.grad(loss_G)(g))

def train_adversarial(g, D, key, num_steps=8000, batch_size=128):
    opt_G = nnx.Optimizer(g, optax.adam(1e-3), wrt=nnx.Param)
    opt_D = nnx.Optimizer(D, optax.adam(2e-3), wrt=nnx.Param)
    for k in jax.random.split(key, num_steps):
        adversarial_step(g, D, opt_G, opt_D, k, batch_size)

train_adversarial(g_adv, D, key_adv)
```

三个数在 201 个输入的网格上概括每个学生：它的曲线到较近那条带的平均距离，到条件均值 $x = c$ 的平均距离，以及曲线离两条带都超过 0.25 的输入所占的比例。

```{.python .input #adversarial-losses-the-capacity-argument-2}
%%tab pytorch
cs = torch.linspace(-1, 1, 201).reshape(-1, 1)
with torch.no_grad():
    curves = {'squared error': g_mse(cs), 'adversarial': g_adv(cs)}
for name, x_hat in curves.items():
    to_band = torch.minimum((x_hat - cs - 1).abs(), (x_hat - cs + 1).abs())
    print(f'{name}: {to_band.mean():.2f} from the nearer band, '
          f'{(x_hat - cs).abs().mean():.2f} from x = c, '
          f'{(to_band > 0.25).float().mean():.0%} off the bands')
```

```{.python .input #adversarial-losses-the-capacity-argument-2}
%%tab jax
cs = jnp.linspace(-1, 1, 201).reshape(-1, 1)
curves = {'squared error': g_mse(cs), 'adversarial': g_adv(cs)}
for name, x_hat in curves.items():
    to_band = jnp.minimum(jnp.abs(x_hat - cs - 1), jnp.abs(x_hat - cs + 1))
    print(f'{name}: {to_band.mean():.2f} from the nearer band, '
          f'{jnp.abs(x_hat - cs).mean():.2f} from x = c, '
          f'{(to_band > 0.25).mean():.0%} off the bands')
```

把 `curves` 里学到的两条曲线，和训练样本 `(c_data, x_data)` 以及虚线条件均值 $x = c$ 画在一起，回归和对抗训练的差别就立刻看得见：

```{.python .input #adversarial-losses-the-capacity-argument-3}
%%tab pytorch, jax
d2l.plot([c_data, cs, cs, cs],
         [x_data, curves['squared error'], curves['adversarial'], cs],
         '$c$', '$x$', ['data', 'squared-error student',
                        'adversarial student', '$x = c$'],
         ylim=(-2.2, 3.6), fmts=('C0.', 'C2-', 'C1-', 'k--'),
         figsize=(5.5, 3.2))
```

正如所料，平方误差模型 `g_mse` 跟着条件均值 $\mu(c) = c$ 走进空走廊（离任一条带大约一个单位，$100\%$ 的预测都不在带上）。对抗模型 `g_adv` 承诺到有效的数据带上（平均离最近的带只有百分之几，穿过走廊的点至多 $2\%$）。

注意这里根本的感知–失真权衡（perception–distortion trade-off）:cite:`Blau.Michaeli.2017`：即便一个理想的随机采样器 $\hat x \sim p(x \mid c)$，期望平方误差也是 $2\,\operatorname{Var}(x \mid c)$——是模糊条件均值 $\mu(c)$ 的均方误差的两倍（或者说峰值信噪比（peak signal-to-noise ratio, PSNR）低 $3\text{ dB}$）（练习 :exref:`ex_adversarial-losses-perfect-sampler`）。此外，因为确定性函数 $g(c)$ 对每个输入 $c$ 只能输出一个值，要同时盖住*两条*带，就必须在 $c$ 旁边再传入一个随机潜变量 $z$：$\hat x = g(c, z)$（练习 :exref:`ex_adversarial-losses-latent-bit`）。

## 扩散蒸馏里的判别器（Discriminators in Diffusion Distillation）

### 作为条件均值的去噪器（Denoisers as Conditional Means）

扩散和流匹配模型（:numref:`chap_diffusion`）用平方误差训练一个去噪器（denoiser）网络，从带噪输入 $x_\tau = x_0 + \tau\xi$（$\xi \sim \mathcal{N}(0, I)$）预测干净数据 $x_0$。按 :eqref:`eq_beyond_condmean`，最优去噪器计算的是后验条件均值 $\mathbb{E}[x_0 \mid x_\tau]$（:numref:`sec_diffusion-denoising`）。噪声水平 $\tau$ 很大时，许多干净图像都和 $x_\tau$ 相容，所以 $\mathbb{E}[x_0 \mid x_\tau]$ 是一块模糊的平均；多步采样器从高噪声一小步一小步走到 $\tau \to 0$，从而避免把这块平均交出去。

把多步扩散教师（teacher）*蒸馏*成一个快速的一步学生生成器时（:numref:`sec_diffusion-few-step`），一种常见做法是给学生对输出 $\hat x$ 加上噪声 $\tau\xi$，再把 $\hat x$ 回归到冻结教师的去噪估计 $\mathbb{E}[x_0 \mid \hat x + \tau\xi]$。可是在高噪声 $\tau$ 处，教师的去噪目标本身就是一个条件均值——除非再加一个对抗评论家，否则会把一步学生拉回那块模糊的平均。

### 两带基准上的闭式蒸馏（Closed-Form Distillation on the Two-Band Benchmark）
:label:`subsec_gan_beyond_distillation`

在两带问题 :eqref:`eq_beyond_twoband` 上，噪声水平 $\tau$ 处精确的贝叶斯最优去噪教师有闭式。给定带 $b \in \{-1, +1\}$ 上某一点的带噪观测 $\tilde x = x + \tau\xi$，有 $\tilde x \mid c, b \sim \mathcal{N}(c + b, \tau^2 + 0.05^2)$。按贝叶斯法则，$b = +1$ 对 $b = -1$ 的后验对数优势比（log-odds）是 $2(\tilde x - c)/(\tau^2 + 0.05^2)$，由此得到后验均值的带中心：

$$
\mathbb{E}[c + b \mid \tilde x, c] \;=\; c + \tanh\Big(\frac{\tilde x - c}{\tau^2 + 0.05^2}\Big).
$$
:eqlabel:`eq_beyond_teacher`

现在我们给每个学生 $g(c, z)$ 配一个一维高斯潜变量 $z \sim \mathcal{N}(0, 1)$，使它有能力盖住两条带，并在教师噪声水平 $\tau = 2$ 处比较三个训练目标：

1. *只有回归*：最小化 $\|\hat x - \operatorname{stop\_grad}(\text{teacher}(\hat x + \tau\xi, c, \tau))\|^2$。因为 :eqref:`eq_beyond_teacher` 对 $\tilde x$ 的斜率至多 $(\tau^2 + 0.05^2)^{-1} \approx \tfrac14 < 1$（$\tau = 2$ 时），偏移 $u = g(c, z) - c$ 的不动点方程 $u = \mathbb{E}_\xi[\tanh((u + \sqrt{\tau^2 + 0.05^2}\,\xi)/(\tau^2 + 0.05^2))]$ 有唯一的收缩不动点 $u = 0$（空走廊）。
2. *只有评论家*：用 `d2l.gan_loss_D` 和 `d2l.gan_loss_G`，让 $g(c, z)$ 对着条件判别器 $D(x, c)$ 训练。
3. *评论家加回归*：把对抗损失和教师回归损失以相等权重相加（如对抗扩散蒸馏（Adversarial Diffusion Distillation, ADD），:citet:`Sauer.Lorenz.Blattmann.ea.2023`）。

```{.python .input #adversarial-losses-distillation-on-two-bands-1}
%%tab pytorch
def teacher(x_tilde, c, tau):
    """Posterior mean of the band center c + b given x_tilde = x + tau xi."""
    return c + torch.tanh((x_tilde - c) / (tau ** 2 + 0.05 ** 2))

def train_student(g, D, lam, tau=2.0, num_steps=4000, batch_size=128):
    """Train g(c, z) on the critic's loss if D is given, plus lam times the
    squared error toward the teacher's estimate at noise level tau."""
    opt_G = torch.optim.Adam(g.parameters(), lr=1e-3)
    if D is not None:
        opt_D = torch.optim.Adam(D.parameters(), lr=2e-3)
    for _ in range(num_steps):
        c, x = make_bands(batch_size)
        z = torch.randn(batch_size, 1)  # the student's latent
        x_hat = g(torch.cat([c, z], 1)) + 0.05 * torch.randn(batch_size, 1)
        real, fake = torch.cat([c, x], 1), torch.cat([c, x_hat], 1)
        loss_G = 0
        if D is not None:
            opt_D.zero_grad()
            d2l.gan_loss_D(D, real, fake.detach()).backward()
            opt_D.step()
            loss_G = d2l.gan_loss_G(D, real, fake)
        with torch.no_grad():  # the teacher's estimate is a fixed target
            target = teacher(x_hat + tau * torch.randn(batch_size, 1), c, tau)
        loss_G = loss_G + lam * ((x_hat - target) ** 2).mean()
        opt_G.zero_grad()
        loss_G.backward()
        opt_G.step()
```

```{.python .input #adversarial-losses-distillation-on-two-bands-1}
%%tab jax
def teacher(x_tilde, c, tau):
    """Posterior mean of the band center c + b given x_tilde = x + tau xi."""
    return c + jnp.tanh((x_tilde - c) / (tau ** 2 + 0.05 ** 2))

@nnx.jit(static_argnums=7)
def student_step(g, D, opt_G, opt_D, key, lam, tau, batch_size):
    k_data, k_z, k_xi, k_tau = jax.random.split(key, 4)
    c, x = make_bands(k_data, batch_size)
    z = jax.random.normal(k_z, (batch_size, 1))  # the student's latent
    xi = jax.random.normal(k_xi, (batch_size, 1))  # the data's noise
    sample = lambda g_: g_(jnp.concatenate([c, z], 1)) + 0.05 * xi
    real = jnp.concatenate([c, x], 1)
    fake = lambda g_: jnp.concatenate([c, sample(g_)], 1)
    if D is not None:
        loss_D = lambda D_: d2l.gan_loss_D(D_, real, fake(g))
        opt_D.update(D, nnx.grad(loss_D)(D))
    noise = tau * jax.random.normal(k_tau, (batch_size, 1))
    def loss_G(g_):
        x_hat = sample(g_)  # the teacher's estimate is a fixed target
        target = jax.lax.stop_gradient(teacher(x_hat + noise, c, tau))
        loss = lam * ((x_hat - target) ** 2).mean()
        if D is not None:
            loss += d2l.gan_loss_G(D, real, fake(g_))
        return loss
    opt_G.update(g, nnx.grad(loss_G)(g))

def train_student(g, D, lam, key, tau=2.0, num_steps=4000, batch_size=128):
    """Train g(c, z) on the critic's loss if D is given, plus lam times the
    squared error toward the teacher's estimate at noise level tau."""
    opt_G = nnx.Optimizer(g, optax.adam(1e-3), wrt=nnx.Param)
    opt_D = (None if D is None
             else nnx.Optimizer(D, optax.adam(2e-3), wrt=nnx.Param))
    for k in jax.random.split(key, num_steps):
        student_step(g, D, opt_G, opt_D, k, lam, tau, batch_size)
```

学生现在在每个 $c$ 处是一个输出分布。函数 `band_shares` 在第一次实验的 201 个输入上、以及潜变量的 64 个等距分位数上评估它，并返回到较近那条带的平均距离，以及输出落在上带、下带 0.25 以内的份额。

```{.python .input #adversarial-losses-distillation-on-two-bands-2}
%%tab pytorch
def band_shares(g, cs):
    """Mean distance of g(c, z) to the nearer band, and its shares on the
    upper and the lower band, over the inputs cs and 64 quantiles z."""
    zs = torch.special.ndtri((torch.arange(64) + 0.5) / 64)
    c, z = (v.reshape(-1, 1) for v in torch.meshgrid(
        cs.flatten(), zs, indexing='ij'))
    with torch.no_grad():
        u = g(torch.cat([c, z], 1)) - c  # offset from the corridor
    to_band = torch.minimum((u - 1).abs(), (u + 1).abs())
    return (to_band.mean(), ((u - 1).abs() < 0.25).float().mean(),
            ((u + 1).abs() < 0.25).float().mean())
```

```{.python .input #adversarial-losses-distillation-on-two-bands-2}
%%tab jax
def band_shares(g, cs):
    """Mean distance of g(c, z) to the nearer band, and its shares on the
    upper and the lower band, over the inputs cs and 64 quantiles z."""
    zs = jax.scipy.special.ndtri((jnp.arange(64) + 0.5) / 64)
    c, z = (v.reshape(-1, 1) for v in jnp.meshgrid(
        cs.flatten(), zs, indexing='ij'))
    u = g(jnp.concatenate([c, z], 1)) - c  # offset from the corridor
    to_band = jnp.minimum(jnp.abs(u - 1), jnp.abs(u + 1))
    return (to_band.mean(), (jnp.abs(u - 1) < 0.25).mean(),
            (jnp.abs(u + 1) < 0.25).mean())
```

每个学生从三个种子训练。同一个种子里，三个学生从同一组权重出发，看到同一批数据。

```{.python .input #adversarial-losses-distillation-on-two-bands-3}
%%tab pytorch
students = {'regression': (False, 1.0), 'critic': (True, 0.0),
            'critic + regression': (True, 1.0)}
for name, (has_critic, lam) in students.items():
    for seed in range(3):
        torch.manual_seed(seed)
        g = d2l.make_mlp([2, 32, 32, 1], nn.Tanh())
        D = d2l.make_mlp([2, 32, 32, 1], nn.LeakyReLU(0.2))
        train_student(g, D if has_critic else None, lam)
        dist, upper, lower = band_shares(g, cs)
        print(f'{name}, seed {seed}: {dist:.2f} from the nearer band, '
              f'{upper:.0%} upper, {lower:.0%} lower, '
              f'{1 - upper - lower:.0%} off the bands')
```

```{.python .input #adversarial-losses-distillation-on-two-bands-3}
%%tab jax
students = {'regression': (False, 1.0), 'critic': (True, 0.0),
            'critic + regression': (True, 1.0)}
for name, (has_critic, lam) in students.items():
    for seed in range(3):
        rngs = nnx.Rngs(seed)
        g = d2l.make_mlp([2, 32, 32, 1], nnx.tanh, rngs=rngs)
        D = d2l.make_mlp([2, 32, 32, 1], lambda h: nnx.leaky_relu(h, 0.2),
                         rngs=rngs)
        train_student(g, D if has_critic else None, lam, rngs())
        dist, upper, lower = band_shares(g, cs)
        print(f'{name}, seed {seed}: {dist:.2f} from the nearer band, '
              f'{upper:.0%} upper, {lower:.0%} lower, '
              f'{1 - upper - lower:.0%} off the bands')
```

三个种子的结果证实了不动点分析：

- *回归到高噪声教师*把 $100\%$ 的输出坍进空走廊（离任一条带大约一个单位），潜变量 $z$ 被忽略。
- *只有评论家*和*评论家加回归*都把 $98\text{--}99\%$ 的输出直接放在两条数据带上（平均距离只有百分之几，始终低于 $0.1$），并经由潜变量 $z$ 把概率质量在上带和下带之间均分（$\sim 49\% / 49\%$）。因为带很窄，$\sigma = 0.05$，最优评论家的恢复斜率（$\delta / 0.05^2 = 400\delta$）轻易压过高噪声教师那股温和的向内拉力。

### 大规模的蒸馏、自编码器与声码器（Distillation, Autoencoders, and Vocoders at Scale）

回归或感知锚点（perceptual anchor）再加一个对抗判别器，这个组合出现在现代生成系统的三大类里：

1. **对抗扩散蒸馏（ADD 与 DMD2）：** ADD :cite:`Sauer.Lorenz.Blattmann.ea.2023` 训练一步图像生成器，把去噪教师的回归损失和一个建在冻结 DINOv2 特征上的判别器合在一起，得到的排序和我们上面的实验一样（只有教师回归会给出模糊图像，加上判别器则给出清晰的一步样本）。分布匹配蒸馏（Distribution Matching Distillation, DMD，:citet:`Yin.Gharbi.Zhang.ea.2024`）用冻结教师的得分（score）$\nabla_x \log p_\tau$ 与一个伪造分布扩散模型的得分 $\nabla_x \log q_\tau$ 之差，来下降 $D_{\textrm{KL}}(q_\tau \,\|\, p_\tau)$。这个差我们见过：$\nabla_x \log p_\tau - \nabla_x \log q_\tau = \nabla_x \lambda_\tau$ 就是最优评论家 $\lambda_\tau = \log(p_\tau/q_\tau)$ 在两个带噪分布之间的输入梯度。所以 DMD 的生成器更新，就是练习 :exref:`ex_gan-generator-weight-divergences` 里无权（$w = 1$）的反向 KL 更新，评论家的斜率由两个得分网络提供，而不是由一个判别器提供。因为两个分布都被加了噪，它们的支撑在每一个噪声水平 $\tau > 0$ 都重叠，这就是 :numref:`subsec_gan_disjoint_supports` 的实例噪声（instance noise）。DMD2 :cite:`Yin.Gharbi.Park.ea.2024` 再加一个对着真实图像的对抗判别器，于是一步学生可以超过教师的质量。
2. **潜图像自编码器（图像分词器）：** 潜扩散模型（:numref:`sec_diffusion-latent`）用自编码器（autoencoder）（例如 VQGAN 或 Stable Diffusion 的变分自编码器（variational autoencoder, VAE），:citet:`Esser.Rombach.Ommer.2021,Rombach.Blattmann.Lorenz.ea.2022`）把图像压进更低维的潜空间。因为压缩后的潜码把细粒度的局部纹理留成欠定的，训练解码器时，在逐像素 $L_1/L_2$ 和感知（LPIPS）损失之外，还加上一个图像块级判别器（PatchGAN），以保证高频纹理清晰。
3. **神经语音声码器：** 文本转语音管线通常先预测梅尔频谱（mel-spectrogram）（它规定帧级的频率幅度，却丢掉相位（phase）），再用 HiFi-GAN :cite:`Kong.Kim.Bae.2020` 这样的声码器把频谱图反演成音频波形。因为正弦波 $\sin(\omega n + \vartheta)$ 对未知相位 $\vartheta \sim \textrm{Uniform}[-a, a]$ 的期望会把振幅缩到 $\sin(a)/a$（当 $\vartheta \sim \textrm{Uniform}[-\pi, \pi]$ 时完全消失，练习 :exref:`ex_adversarial-losses-phase`），波形回归会坍成静音；HiFi-GAN 则把梅尔频谱的 $L_1$ 损失、判别器激活上的特征匹配（feature matching）损失，和多周期、多尺度的波形判别器配在一起。

## 比较本章的对抗目标（Comparing the Adversarial Objectives of This Chapter）
:label:`subsec_gan_beyond_verdict`

:numref:`tab_gan_games` 沿三个维度，把本章研究过的六种对抗形式合在一起：最优评论家估计什么，它怎样给输入打分，以及评论家的函数类怎样被正则化。

:本章所分析的对抗目标小结。
:label:`tab_gan_games`

| 目标 | 最优评论家的估计 | 评分规则 | 评论家约束 / 正则 | 支撑不相交时的行为（最优评论家处） |
|:--|:--|:--|:--|:--|
| 对数损失 / $f$-GAN（:numref:`sec_basic_gan`，:numref:`sec_gan_objectives`） | $\log(p/q)$，或 $f'(p/q)$ | 单样本分类 | 无约束 | 饱和 |
| 合页（hinge）（:numref:`sec_gan_objectives`） | $\operatorname{sign}\log(p/q)$ | 间隔分类 | 无约束（或谱范数） | 饱和（$\kappa$-Lipschitz 评论家时，直到 $2/\kappa$ 为线性） |
| 最大均值差异（maximum mean discrepancy, MMD）（:numref:`sec_gan_objectives`） | 经核平滑的 $p - q$（见证函数（witness）） | 均值之差 | 再生核希尔伯特空间（reproducing kernel Hilbert space, RKHS）单位球 | 在核带宽 $s$ 内梯度非零 |
| Wasserstein-1（:numref:`sec_gan_objectives`） | Kantorovich 势 | 均值之差 | 1-Lipschitz 球（例如 WGAN-GP） | 任意间隔处都是单位斜率 |
| RpGAN（:numref:`sec_gan_relativistic`） | $\log(p/q) + c$ | 成对 Bradley–Terry 排序 | 无约束 | 饱和 |
| R3GAN：RpGAN + $R_1 + R_2$（:numref:`sec_gan_convergence`） | $\log(p/q)$ 在尺度 $2\sqrt{\gamma}$ 之下做了低通滤波 | 成对 Bradley–Terry 排序 | 对 $p$ 和 $q$ 的零中心输入梯度惩罚 | 受罚网络把间隙平滑地插过去 |

和迭代的扩散与流模型（:numref:`chap_diffusion`）相比，对抗生成器提供单次前向的推断，并在欠定逆问题上给出清晰输出，与此相权衡的是四个固有的困难：（i）没有显式的似然评估，（ii）两个网络耦合的极小极大动力学，需要调好的梯度惩罚，（iii）对丢掉的模式只有很弱的内在惩罚（:numref:`subsec_gan_mode_dropping`），（iv）大规模时可能训练不稳定 :cite:`Brock.Donahue.Simonyan.2019`。下一章（:numref:`chap_diffusion`）我们转向扩散和流匹配模型，它们用多步迭代去噪取代极小极大训练。

## 小结

最小化平方误差 $\mathbb{E}[\|x - g(c)\|^2]$ 把预测器推向条件均值 $\mu(c) = \mathbb{E}[x \mid c]$（:eqref:`eq_beyond_condmean`），只要目标 $x$ 在给定 $c$ 时是含糊的，它就在不同模式之间取平均。给预测器配上估计 $\log(p(x, c)/q(x, c))$ 的条件判别器 $D(x, c)$，会惩罚落在模式之间低密度走廊里的预测，并把输出推到数据流形上，用至多两倍的均方误差（峰值信噪比上的 $3\text{ dB}$）换感知上的真实感 :cite:`Blau.Michaeli.2017`。因为扩散去噪器同样计算后验均值 $\mathbb{E}[x_0 \mid x_\tau]$，用直接回归到高噪声去噪器的办法蒸馏一步生成器，会把预测收缩向那块模糊的平均，除非加进一个对抗评论家。出于同一个原因，对抗判别器仍然是潜图像自编码器、神经语音声码器和一步蒸馏扩散生成器里必不可少的部分。

## 练习

1. **理想采样器的感知–失真权衡。** 令 $\hat x \sim p(x \mid c)$ 在给定 $c$ 时独立于 $x$ 抽取，于是预测器与真实条件分布 $p(x \mid c)$ 精确吻合 :cite:`Blau.Michaeli.2017`。
    1. 用 :eqref:`eq_beyond_condmean` 证明 $\mathbb{E}\big[(x - \hat x)^2\big] = 2\, \mathbb{E}\big[(x - \mu(c))^2\big]$。相对条件均值 $\mu(c)$，精确采样器损失多少分贝的峰值信噪比（$10 \log_{10}(x_{\max}^2 / \text{MSE})$）？
    1. 在两带分布 :eqref:`eq_beyond_twoband` 上，把精确采样器的期望平方误差和 $\mu(c) = c$（$1.0025$）以及单带预测器 $g(c) = c + 1$（$2.0025$）比较。三者之中，哪一个不能被最优评论家 $D(x, c)$ 与真实数据区分开？
    1. 令 $x \sim \mathcal{N}(0, 1)$，$c = x + \tau\xi$，其中 $\xi \sim \mathcal{N}(0, 1)$ 独立。证明确定性线性预测器 $\hat x = c / \sqrt{1 + \tau^2}$ 匹配 $x$ 的边缘分布 $\mathcal{N}(0, 1)$，并计算它的均方误差与条件均值 $\mathbb{E}[x \mid c]$ 的均方误差之比，$\tau \in \{0.1, 1, 10\}$。
   :exlabel:`ex_adversarial-losses-perfect-sampler`

1. [code] **条件均值对条件中位数（$L_2$ 对 $L_1$）。** 最小化绝对误差 $\mathbb{E}[|x - g(c)|]$ 得到条件中位数 $x_{\textrm{med}}(c)$，满足 $P(x \leq x_{\textrm{med}}(c) \mid c) = \tfrac12$。
    1. 若 :eqref:`eq_beyond_twoband` 里的偏移 $b$ 以概率 $(\tfrac13, \tfrac13, \tfrac13)$ 或 $(\tfrac14, \tfrac14, \tfrac12)$ 取值 $(-1, 0, +1)$，求出每种情形的条件均值和条件中位数，并说明每一个是否落在某条数据带上。
    1. 在先验不对称、$P(b = +1) = r$ 的两带问题上，把条件均值写成 $r$ 的函数，证明 $r = \tfrac34$ 时条件中位数落在上带，并刻画 $r = \tfrac12$ 时走廊 $g(c) - c \in (-1, 1)$ 上的 $L_1$ 风险。
    1. 在 (a) 和 (b) 的设置上用 $L_1$ 损失训练一份 `g_mse`，并把学到的曲线和你的解析预言比较。
   :exlabel:`ex_adversarial-losses-mean-and-median`

1. [code] **加上一个二元潜变量。** ● 给 :numref:`subsec_gan_beyond_capacity` 里的学生加上一个独立的均匀二元潜变量 $z \in \{-1, +1\}$，使 $\hat x = g(c, z)$，而评论家仍然给 $(x, c)$ 对打分。
    1. 一个学生用平方误差训练，一个用对抗方式训练，检查 $z = -1$ 和 $z = +1$ 各映到哪条带。为什么平方误差的学生会忽略 $z$？
    1. 隐式最大似然估计（Implicit Maximum Likelihood Estimation, IMLE，:citet:`Li.Malik.2018`）在没有评论家时最小化 $\mathbb{E}_{(c, x)}[\min_{z \in \{-1, +1\}} (g(c, z) - x)^2]$。用这个损失训练一个学生，并解释为什么对每个数据点对 $z$ 取最小，会迫使两个潜状态盖住不同的带。
   :exlabel:`ex_adversarial-losses-latent-bit`

1. **直接判别优化（Direct Discriminative Optimization, DDO）。** DDO :cite:`Zheng.Chen.Chen.ea.2025` 对着一份冻结的参考副本 $q_{\textrm{ref}}$ 微调似然模型 $q_\theta$，办法是把评论家直接参数化成对数似然比 $D_\theta(x) = \log(q_\theta(x) / q_{\textrm{ref}}(x))$，并从 $\theta = \theta_{\textrm{ref}}$ 出发最小化 logistic 判别器损失 $J(\theta) = -\mathbb{E}_{x \sim p}[\log \sigma(D_\theta(x))] - \mathbb{E}_{x \sim q_{\textrm{ref}}}[\log \sigma(-D_\theta(x))]$。
    1. 证明若 $q_\theta = p$，则 $D_\theta(x)$ 等于 $p$ 与 $q_{\textrm{ref}}$ 之间的最优评论家 $D^\star(x)$。
    1. 利用 $\mathbb{E}_{x \sim q_\theta}[\nabla_\theta \log q_\theta(x)] = 0$，证明在初始化处（$\theta = \theta_{\textrm{ref}}$，此时 $D_\theta(x) = 0$），梯度 $\nabla_\theta J(\theta)$ 等于负对数似然梯度 $-\nabla_\theta \mathbb{E}_{x \sim p}[\log q_\theta(x)]$ 的 $\tfrac12$。
   :exlabel:`ex_adversarial-losses-ddo-plays-log-loss`

1. **语音声码器里的相位含糊与波形平均。** 把长度为 $N$ 的单个音频帧建成正弦波 $x_n = \sin(\omega n + \vartheta)$，$n = 0, \ldots, N - 1$，其中频率 $\omega$ 由频谱图已知，相位 $\vartheta \sim \textrm{Uniform}[-a, a]$（$0 < a \leq \pi$）未被观测到。
    1. 证明条件均值波形 $\mathbb{E}_\vartheta[x_n] = \frac{\sin a}{a}\sin(\omega n)$ 的振幅被 $\frac{\sin a}{a}$ 衰减（$a = \pi$ 时消失成静音）。
    1. 对 $\omega = 2\pi k / N$（$0 < k < N/2$），证明离散傅里叶变换（Discrete Fourier Transform）的幅度 $|\hat x_m|$ 与 $\vartheta$ 无关。
    1. 若相邻两帧用独立的相位 $\vartheta_1 \neq \vartheta_2$ 生成，帧级离散傅里叶变换幅度损失在每一帧上各自为零。帧边界上出现什么伪影，为什么时域波形判别器能发现它？
   :exlabel:`ex_adversarial-losses-phase`

[讨论](https://d2l.discourse.group/t/36814)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §16.7]{.kicker}

生成对抗网络之外的对抗损失<br>**条件均值造成的模糊 · 感知–失真权衡 · 扩散蒸馏（ADD 与 DMD2） · VQGAN 的图像块评论家 · HiFi-GAN 语音声码器**
:::
:::

::: {.slide title="为什么逐像素回归会把多峰目标变模糊（Why Pixelwise Regression Blurs Multimodal Targets）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **逐点损失的平均失败：** 在每个条件 $c$ 有多种说得通的输出 $x$ 的任务上（超分辨率、图像补全（inpainting）、频谱图反演），最小化逐像素 $L_2$ 或 $L_1$ 会迫使预测器 $g(c)$ 输出**条件均值**或中位数——一块不属于任何模式的模糊。
- **对抗评论家今天仍然必不可少的地方：** （1）一步扩散蒸馏（ADD / SDXL-Turbo、DMD2），（2）潜图像自编码器（VQGAN、Stable Diffusion 的 VAE），（3）神经语音声码器（HiFi-GAN）。
:::

::: {.col .fig .big}
@fig:ch16-gan-multimodal-blur
:::
:::
:::

::: {.slide title="条件均值的正交分解（The Conditional-Mean Orthogonal Decomposition）"}
[为什么 $L_2$ 会对含糊取平均]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\big[(x - g(c))^2\big] = \underbrace{\mathbb{E}\big[(x - \mu(c))^2\big]}_{\mathrm{Var}(x \mid c)} + \underbrace{\mathbb{E}\big[(\mu(c) - g(c))^2\big]}_{\text{minimized at } g(c) = \mu(c)}$$

- **唯一的 $L_2$ 最小化器：** 加上再减去 $\mu(c) = \mathbb{E}[x \mid c]$，交叉项按迭代期望消去，从而逐像素证明 $g^\star(c) = \mu(c)$。
- **多峰之间的空隙：** 当 $p(x \mid c)$ 是双峰时，条件均值 $\mu(c)$（$L_2$）和条件中位数（$L_1$）都坐在模式之间空的低密度空隙里。
:::

::: {.col .fig}
@fig:ch16-gan-orth-decomp
:::
:::
:::

::: {.slide title="双峰两带基准（The Bimodal Two-Band Benchmark）"}
[最小的解析基准]{.kicker}

::: {.cols .vc}
::: {.col}
$$x = c + b + 0.05\,\xi, \qquad b \in \{-1, +1\}\text{ w.p. }\tfrac{1}{2}$$

- **条件均值 $\mu(c) = c$（空走廊）：** 离每一个数据点都有 $20\sigma$，却达到可能的最小均方误差 **$1.0025$**。
- **在带上的预测器 $g(c) = c + 1$：** 始终落在有效数据上，均方误差却是 **$2.0025$**（大 $2\times$）。
- **对抗评论家 $D(x, c)$：** 惩罚空走廊（$D^\star = \log(p/q) \ll 0$），并把预测推到一条有效的带上。
:::

::: {.col .fig}
@fig:ch16-gan-two-bands
:::
:::
:::

::: {.slide title="训练平方误差预测器对对抗预测器（Training Squared-Error vs. Adversarial Predictors）" only="pytorch"}
[有控制的代码比较]{.kicker}

我们从同一组初始权重训练两个一样的、两层隐藏层的 $\tanh$ 多层感知机（`g_mse` 与 `g_adv`，$1 \to 32 \to 32 \to 1$）。`g_adv` 加上数据的观测噪声 $0.05\,\xi'$，并经由 `gan_loss_D` 和 `gan_loss_G` 对着泄漏 ReLU 评论家 $D(x, c)$ 训练：

::: {.cols}
::: {.col}
@adversarial-losses-two-bands-1
:::

::: {.col}
@adversarial-losses-two-bands-2
:::
:::
:::

::: {.slide title="训练平方误差预测器对对抗预测器（Training Squared-Error vs. Adversarial Predictors）" only="jax"}
[有控制的代码比较]{.kicker}

我们从同一组初始权重训练两个一样的、两层隐藏层的 $\tanh$ 多层感知机（`g_mse` 与 `g_adv`，$1 \to 32 \to 32 \to 1$）。`g_adv` 加上数据的观测噪声 $0.05\,\xi'$，并经由 `gan_loss_D` 和 `gan_loss_G` 对着泄漏 ReLU 评论家 $D(x, c)$ 训练：

@adversarial-losses-two-bands-1
:::

::: {.slide title="训练平方误差预测器对对抗预测器（续）（Training Squared-Error vs. Adversarial Predictors (cont.)）" only="jax"}
[有控制的代码比较]{.kicker}

`g_adv` 改为对着评论家训练，每个批量走一步 `gan_loss_D`、一步 `gan_loss_G`：

@adversarial-losses-two-bands-2
:::

::: {.slide title="两带上的结果：走廊对承诺到模式（Two-Band Results: Corridor vs. Mode Commitment）"}
[经验核验]{.kicker}

在 $201$ 个输入 $c \in [-1, 1]$ 上评估两个训好的预测器，证实我们的解析预言：

::: {.cols .vc}
::: {.col}
@!adversarial-losses-the-capacity-argument-2

- **平方误差的学生（`g_mse`）：** 跟着条件均值 $x = c$ 走进空走廊（离任一条带大约一个单位；$100\%$ 的预测都不在带上）。
- **对抗的学生（`g_adv`）：** 承诺到一条有效的数据带上（平均离较近的带只有百分之几；至多 $2\%$ 的点不在带上，那是连续曲线换支的地方）。
:::

::: {.col .fig}
@!adversarial-losses-the-capacity-argument-3
:::
:::
:::

::: {.slide title="感知–失真权衡（The Perception–Distortion Trade-Off）"}
[Blau 与 Michaeli 的定理]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\big[(x - \hat{x})^2\big] = \mathbb{E}\big[(x - \mu(c))^2\big] + \mathbb{E}\big[(\mu(c) - \hat{x})^2\big] = 2\,\mathbb{E}\big[(x - \mu(c))^2\big]$$

- **均方误差上精确的因子 2：** 对理想随机采样器 $\hat{x} \sim p(x \mid c)$，它与条件数据分布完美吻合（$q = p$），期望平方误差是条件均值 $\mu(c)$ 的**两倍**（$2.0050$ 对 $1.0025$）。
- **3 dB 的峰值信噪比代价（Blau 与 Michaeli，2018）：** 完美的感知真实感，相对模糊的条件均值，在峰值信噪比上固有地至多付出 $10\log_{10} 2 \approx 3.01\text{ dB}$。
:::

::: {.col .fig}
@fig:ch16-gan-perception-distortion
:::
:::
:::

::: {.slide title="目标含糊对模型容量（Target Ambiguity vs. Model Capacity）"}
[为什么必须有潜变量]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 目标含糊（偶然不确定性（aleatoric uncertainty））：** 因为 $c$ 关于带的符号 $b \in \{-1, +1\}$ 携带的信息是零比特，*任何*确定性函数 $g(c)$，无论多宽多深，都不能在同一个 $c$ 上盖住两条带。
- **2. 模型容量的限制：** 即便存在确定性映射（例如一条扩散常微分方程），一个小的一步网络在 $L_2$ 回归下仍会对尖锐的跳跃取平均。
- **随机潜变量分流：** 给学生配上 $z \sim \mathcal{N}(0, 1)$，就让 $\hat{x} = g(c, z)$ 把 $z > 0$ 和 $z < 0$ 均匀地分流到两条数据带。
:::

::: {.col .fig .big}
@fig:ch16-gan-latent-routing
:::
:::
:::

::: {.slide title="扩散去噪器与一步蒸馏（Diffusion Denoisers and One-Step Distillation）"}
[为什么高噪声教师会变模糊]{.kicker}

::: {.cols .vc}
::: {.col}
$$D_\tau^\star(x_\tau) = \arg\min_g \mathbb{E}\big[\|x_0 - g(x_\tau)\|^2\big] = \mathbb{E}\big[x_0 \mid x_\tau\big]$$

- **低噪声（$\tau \ll 1$）对高噪声（$\tau \gg 1$）：** 低噪声时，$x_\tau = x_0 + \tau\xi$ 把 $x_0$ 定住，所以 $\mathbb{E}[x_0 \mid x_\tau]$ 是清晰的；高噪声时，许多干净图像都和 $x_\tau$ 相符，所以 $\mathbb{E}[x_0 \mid x_\tau]$ 是一块模糊的平均。
- **一步蒸馏的隐患：** 把一步学生 $\hat{x} = g(c, z)$ 直接回归到冻结的高噪声教师 $\mathbb{E}[x_0 \mid \hat{x} + \tau\xi]$，会把学生径直拉向条件均值。
:::

::: {.col .fig}
@fig:ch16-gan-high-noise-blur
:::
:::
:::

::: {.slide title="两带上的闭式去噪教师（Closed-Form Denoising Teacher on the Two Bands）"}
[解析的蒸馏模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}\big[c + b \mid \tilde{x}, c\big] = c + \tanh\!\left(\frac{\tilde{x} - c}{\tau^2 + 0.05^2}\right)$$

- **精确的后验教师：** 对 $\tilde{x} = x + \tau\xi$ 用贝叶斯法则，最优去噪器施加斜率为 $(\tau^2 + 0.05^2)^{-1}$ 的 $\tanh$。
- **$\tau = 2$ 时收缩到空走廊：** 因为斜率处处 $\le (4.0025)^{-1} \approx 0.25 < 1$，不动点方程 $u = \mathbb{E}_\xi[\tanh(\frac{u + \sqrt{\tau^2 + 0.05^2}\xi}{\tau^2 + 0.05^2})]$ 把每一个潜变量 $z$ 收缩到唯一不动点 $u^\star = 0$（空走廊）。
:::

::: {.col .fig}
@fig:ch16-gan-tanh-contraction
:::
:::
:::

::: {.slide title="实现带评论家的一步蒸馏（Implementing One-Step Distillation with a Critic）" only="pytorch"}
[代码实验]{.kicker}

`train_student` 训练一个随机学生 $g(c, z)$（$z \sim \mathcal{N}(0, 1)$），用的要么是冻结去噪教师的回归损失（$\tau = 2.0$），要么是对抗评论家 $D(x, c)$，要么两者合用（`critic + regression`）：

@-adversarial-losses-distillation-on-two-bands-1[1-10]
:::

::: {.slide title="实现带评论家的一步蒸馏（续）（Implementing One-Step Distillation with a Critic (cont.)）" only="pytorch"}
[代码实验]{.kicker}

每一步先更新评论家（如果有），再把学生推向评论家，以及推向教师的固定估计：

@adversarial-losses-distillation-on-two-bands-1[11-]
:::

::: {.slide title="实现带评论家的一步蒸馏（Implementing One-Step Distillation with a Critic）" only="jax"}
[代码实验]{.kicker}

`train_student` 训练一个随机学生 $g(c, z)$（$z \sim \mathcal{N}(0, 1)$），用的要么是冻结去噪教师的回归损失（$\tau = 2.0$），要么是对抗评论家 $D(x, c)$，要么两者合用（`critic + regression`）：

@-adversarial-losses-distillation-on-two-bands-1[1-16]
:::

::: {.slide title="实现带评论家的一步蒸馏（续）（Implementing One-Step Distillation with a Critic (cont.)）" only="jax"}
[代码实验]{.kicker}

学生的损失把评论家的项，加到指向教师固定估计的平方误差的 $\lambda$ 倍上：

@adversarial-losses-distillation-on-two-bands-1[17-]
:::

::: {.slide title="蒸馏结果：评论家把两条带都找回来（Distillation Results: Critic Restores Both Bands）"}
[三个种子的比较]{.kicker}

在 $201$ 个输入 $c$ 和 $64$ 个潜分位数 $z$ 上、跨三个随机种子评估全部三种学生配置，证实我们的不动点分析：

@!adversarial-losses-distillation-on-two-bands-3

- **1. 只有教师回归：** 把 $100\%$ 的输出坍进空走廊（离任一条带大约一个单位），$z$ 被忽略。
- **2. 只有评论家，以及评论家加回归：** 两者都把 **$98\text{--}99\%$** 的输出直接放在两条数据带上（距离只有百分之几），并经由 $z$ 把概率质量在上带和下带之间均分（$\sim 49\% / 49\%$）。因为带宽 $\sigma = 0.05$，评论家尖锐的恢复力（$\sim \delta / 0.05^2 = 400\delta$）轻易压过高噪声教师那股温和的向内拉力（$\delta \approx 0.008$）。
:::

::: {.slide title="对抗扩散蒸馏（ADD 与 DMD2）（Adversarial Diffusion Distillation (ADD & DMD2)）"}
[一步基础模型蒸馏]{.kicker}

::: {.cols .vc}
::: {.col}
- **ADD / SDXL-Turbo（Sauer et al., 2023）：** 把指向冻结扩散教师去噪估计的平方误差回归，和一个建在冻结 **DINOv2** 视觉特征上的条件判别器配在一起。
- **DMD 与 DMD2（Yin et al., 2024）：** DMD 用冻结教师得分 $\nabla_x \log p_\tau$ 减去伪造得分 $\nabla_x \log q_\tau$，让学生样本沿 $\nabla_x \log(p_\tau/q_\tau)$ 移动（这正是最优对数损失评论家的输入梯度），DMD2 再加一个真实图像的 GAN 评论家，以防模式丢弃。
:::

::: {.col .fig .big}
@fig:ch16-gan-add-dmd2
:::
:::
:::

::: {.slide title="潜图像分词器（VQGAN）与 PatchGAN（Latent Image Tokenizers (VQGAN) and PatchGAN）"}
[给潜扩散用的自编码器]{.kicker}

::: {.cols .vc}
::: {.col}
- **$8\times$ 的空间潜压缩：** 潜扩散模型（Stable Diffusion、Flux）经由自编码器（VQGAN 或 KL-VAE；Esser et al., 2021；Rombach et al., 2022）把 $H \times W \times 3$ 的图像压成紧凑的潜网格。
- **三种互补的解码器损失：**
  1. **逐像素 $L_1$/$L_2$** 锚定低频的颜色和布局。
  2. **感知 LPIPS** 匹配中层 VGG 特征统计。
  3. **PatchGAN 评论家** 给局部 $N \times N$ 图像块打分，以强制高频纹理清晰。
:::

::: {.col .fig .big}
@fig:ch16-gan-vqgan-patchgan
:::
:::
:::

::: {.slide title="语音声码器（HiFi-GAN）与相位含糊（Speech Vocoders (HiFi-GAN) and Phase Ambiguity）"}
[为什么波形回归会坍成静音]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbb{E}_\vartheta\big[\sin(\omega n + \vartheta)\big] = \frac{\sin a}{a}\,\sin(\omega n) \xrightarrow{a = \pi} 0$$

- **时域 $L_2$ 波形回归为什么失败：** 梅尔频谱规定频率幅度 $\omega$，却丢掉相位 $\vartheta \sim \textrm{Uniform}[-\pi, \pi]$（$a = \pi$），所以条件均值波形是**完全的静音**（$\frac{\sin\pi}{\pi} = 0$）。
- **HiFi-GAN（Kong et al., 2020）：** 把梅尔频谱的 $L_1$ 损失和多周期、多尺度的时域波形评论家配在一起，以强制各帧之间的相位相干。
:::

::: {.col .fig}
@fig:ch16-gan-hifigan-phase
:::
:::
:::

::: {.slide title="综合：第 §{num:chap_gans} 章的每一种对抗博弈（Synthesis: Every Adversarial Game of Chapter §{num:chap_gans}）"}
[比较这六种形式]{.kicker}

| 对抗形式 | 最优评论家的估计 | 评分机制 | 评论家约束 / 惩罚 | 支撑不相交时的梯度（在 $D^\star$ 处） |
| :--- | :--- | :--- | :--- | :--- |
| **Logistic / $f$-GAN（§{sec_basic_gan}–§{num:sec_gan_objectives}）** | $\log(p/q)$ 或 $f'(p/q)$ | 单样本分类 | 无约束 | 饱和（$\mathrm{JS} = \log 2$） |
| **合页（§{sec_gan_objectives}）** | $\operatorname{sign}(\log(p/q))$ | 间隔分类 | 无约束或谱范数 | 饱和（$\kappa$-Lip 时直到 $2/\kappa$ 为线性） |
| **MMD（§{sec_gan_objectives}）** | 经核平滑的 $p - q$ | 均值之差 | RKHS 单位球（没有评论家网络） | 在核带宽 $s$ 内非零 |
| **Wasserstein-1（§{sec_gan_objectives}）** | Kantorovich 势 | 均值之差 | 1-Lipschitz 球（WGAN-GP） | 在一切距离上斜率恒为 1 |
| **RpGAN（§{sec_gan_relativistic}）** | $\log(p/q) + c$ | 成对 Bradley–Terry 排序 | 无约束 | 饱和（$d_{\mathrm{Rp}} = \log 2$） |
| **R3GAN（§{sec_gan_convergence}–§{num:sec_gan_conditional}）** | $\log(p/q)$ 在尺度 $2\sqrt{\gamma}$ 之下做了低通滤波 | 成对 Bradley–Terry 排序 | 对 $p, q$ 的零中心 $R_1 + R_2$ | 经阻尼后的评论家做平滑插值 |
:::

::: {.slide title="概念检查：模糊、蒸馏与相位（Concept Check: Blurring, Distillation, and Phase）"}
[检查你的理解]{.kicker}

检验你对条件均值造成的模糊、以及现代生成管线里对抗损失的理解：

1. **精确采样的峰值信噪比代价：** 用 Blau 与 Michaeli 的恒等式 $\mathbb{E}[\|x - \hat{x}\|^2] = 2\,\mathbb{E}[\|x - \mu(c)\|^2]$（理想采样器 $\hat{x} \sim p(x \mid c)$），一个完全真实的生成器相对模糊的条件均值 $\mu(c)$，损失多少分贝的峰值信噪比（$\mathrm{PSNR} = 10\log_{10}(x_{\max}^2 / \mathrm{MSE})$）？
2. **声码器里的部分相位不确定性：** 在正弦音频帧模型 $x_n = \sin(\omega n + \vartheta)$ 里，相位 $\vartheta \sim \textrm{Uniform}[-\pi/2, \pi/2]$，$L_2$ 波形回归把信号缩到真实振幅的多少？若声码器只最小化帧级离散傅里叶变换幅度误差、没有时域波形评论家，会出现什么伪影？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 把均方误差加倍，使 $\mathrm{PSNR} = 10\log_{10}(x_{\max}^2 / \mathrm{MSE})$ 降低 $10\log_{10}(2) \approx \mathbf{3.01\text{ dB}}$。
2. $a = \pi / 2$ 时，振幅缩到 $\frac{\sin(\pi/2)}{\pi/2} = \mathbf{\frac{2}{\pi} \approx 0.637}$。只最小化帧级离散傅里叶变换幅度误差，会让每一帧的相位 $\vartheta_k$ 彼此独立，在每个帧边界上造成**相位不连续的爆音（click）**，时域波形判别器会立刻惩罚它。
:::
:::

::: {.slide title="概念检查：模糊、蒸馏与相位（续）（Concept Check: Blurring, Distillation, and Phase (cont.)）"}
[检查你的理解]{.kicker}

3. **选择合适的训练范式：** 在（a）从头预训练一个通用的文本生成图像基础模型（foundation model）、（b）把 50 步扩散模型蒸馏成一步生成器、（c）训练潜扩散图像分词器的解码器之中，哪些任务今天用对抗评论家？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. **（a）** 用多步扩散/流回归（为了覆盖广、缩放稳），而 **（b）** 一步扩散蒸馏（ADD/DMD2）和 **（c）** 潜自编码器解码器（VQGAN/SD-VAE）都把回归或感知锚点和一个**对抗评论家**配在一起，以防条件均值造成的模糊。
:::
:::

::: {.slide title="小结：生成对抗网络之外的对抗损失（Summary: Adversarial Losses Beyond GANs）"}
[要点]{.kicker}

| 应用 / 概念 | 核心数学恒等式 | 为什么只有回归会失败 | 对抗评论家的作用 |
| :--- | :--- | :--- | :--- |
| **条件均值分解** | $\mathbb{E}[(x - g(c))^2] = \mathrm{Var}(x \mid c)$ $+ \mathbb{E}[(\mu(c) - g(c))^2]$ | 唯一的 $L_2$ 最小化器 $\mu(c) = \mathbb{E}[x \mid c]$ 在不同模式之间取平均 | 惩罚低密度走廊（$D^\star = \log\frac{p}{q} \ll 0$），以迫使承诺到模式上 |
| **感知–失真权衡** | $\mathrm{MSE}(\hat{x} \sim p(\cdot \mid c)) = 2\,\mathrm{MSE}(\mu(c))$ | 优化峰值信噪比/均方误差（精确样本为 $-3\text{ dB}$）会奖赏模糊的平均 | 用逐点失真换分布上的真实感（$q(x \mid c) = p(x \mid c)$） |
| **一步扩散蒸馏** | $D_\tau^\star(x_\tau) = \mathbb{E}[x_0 \mid x_\tau]$（教师的后验均值） | 高噪声教师的目标把一步学生收缩进条件均值 | ADD 与 DMD2 把教师/得分回归和一个真实图像上的特征评论家配在一起 |
| **图像分词器（VQGAN / VAE）** | $\mathcal{L}_{L_1} + \lambda_{\textrm{perc}}\mathcal{L}_{\textrm{LPIPS}}$ $+ \lambda_{\textrm{adv}}\mathcal{L}_{\textrm{PatchGAN}}$ | $8\times$ 的潜瓶颈让细局部纹理在 $L_1$/LPIPS 下含糊 | PatchGAN 评论家在局部图像块上强制清晰的高频纹理 |
| **语音声码器（HiFi-GAN）** | $\mathbb{E}_\vartheta[\sin(\omega n + \vartheta)] = \frac{\sin a}{a}\sin(\omega n)$ | 未知相位（$a = \pi$）把 $L_2$ 波形预测坍成静音（$0$） | 多周期与多尺度波形评论家强制振幅和相位连续 |
:::
