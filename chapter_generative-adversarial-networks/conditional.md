# 条件生成（Conditional Generation）
:label:`sec_gan_conditional`

:numref:`sec_basic_gan` 和 :numref:`sec_dcgan` 里的生成器（generator）是*无条件的*：它们从边缘数据分布 $p(x)$ 里抽随机样本，没有办法指定想要的类别、文本提示或输入图像。原版生成对抗网络（generative adversarial network, GAN）论文之后不久，:citet:`Mirza.Osindero.2014` 把条件变量 $c$ 同时送进生成器 $G(z, c)$ 和判别器（discriminator）$D(x, c)$，提出了*条件生成对抗网络*（conditional GAN, cGAN）。

本节处理三个问题：

1. 条件形式优化的是什么目标，它的最优评论家（critic）估计的是什么？
2. 条件变量 $c$ 应当怎样装进生成器和判别器的架构？
3. 怎样把条件生成器的条件对齐、样本保真度和类内多样性分开来评估？

我们在 CIFAR-10 的 10 个类上训练并评估一个类条件生成器，用来说明这些概念。

```{.python .input #conditional-conditional-generation}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #conditional-conditional-generation}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 条件目标（The Conditional Objective）

### 最优条件评论家（The Optimal Conditional Critic）

令数据–条件对 $(x, c) \sim p(x, c)$ 抽自联合数据分布，其中 $c$ 可以是离散类别标签、文本嵌入（embedding）或一张图像。为了匹配条件的边缘 $p(c)$，我们从真实数据抽 $c \sim p(c)$，再生成 $x' = G(z, c) \sim q(\cdot \mid c)$，由此得到生成的联合分布 $q(x, c) = p(c)\,q(x \mid c)$。条件对数损失（log-loss）目标把经典的二元对数损失形式（:numref:`sec_basic_gan`）用到对 $(x, c)$ 上：

$$
\begin{aligned}
V(D) &= \mathbb{E}_{(x, c) \sim p}\big[\log \sigma(D(x, c))\big] \\
&\quad + \mathbb{E}_{c \sim p(c),\; x' \sim q(\cdot \mid c)}\big[\log \sigma(-D(x', c))\big].
\end{aligned}
$$
:eqlabel:`eq_gan_cond_V`

因为对 $D(x, c)$ 的逐点优化，和积空间 $\mathcal{X} \times \mathcal{C}$ 上的无条件推导完全一样，最优条件评论家就是联合密度的对数比，共享的边缘 $p(c)$ 从中消去：

$$
\begin{aligned}
D^\star(x, c)
&= \log \frac{p(x, c)}{q(x, c)}
= \log \frac{p(c)\, p(x \mid c)}{p(c)\, q(x \mid c)}
= \log \frac{p(x \mid c)}{q(x \mid c)} .
\end{aligned}
$$
:eqlabel:`eq_gan_cond_dstar`

于是对每一个条件 $c$，最优评论家计算的是条件分布 $p(\cdot \mid c)$ 与 $q(\cdot \mid c)$ 之间的对数密度比。把 $D^\star(x, c)$ 代回 :eqref:`eq_gan_cond_V`，就得到期望的条件 Jensen–Shannon 散度：

$$
\begin{aligned}
\max_D V(D)
&= \mathbb{E}_{c \sim p(c)}\Big[\, 2\, \mathrm{JS}\big(p(\cdot \mid c),\, q(\cdot \mid c)\big) \Big] - 2 \log 2 .
\end{aligned}
$$
:eqlabel:`eq_gan_cond_value`

它达到全局最小值 $-2\log 2$，当且仅当对每一个满足 $p(c) > 0$ 的条件 $c$ 都有 $q(\cdot \mid c) = p(\cdot \mid c)$。

### 条件匹配对边缘匹配（Conditional versus Marginal Matching）

让每一个条件切片（slice）都满足 $q(\cdot \mid c) = p(\cdot \mid c)$，严格强于匹配边缘图像分布 $q(x) = p(x)$。例如，设一个 CIFAR-10 生成器能产出真实的图像，却把全部类别标签循环平移（$q(\cdot \mid c) = p(\cdot \mid c + 1)$）。因为 10 个类的先验概率都是 $p(c) = 1/10$，它的边缘图像分布 $q(x)$ 与 $p(x)$ 精确吻合，无条件散度达到最小值 $\mathrm{JS}(p(x), q(x)) = 0$。可在条件目标 :eqref:`eq_gan_cond_value` 里，每一个切片都在和错位的类比较（$\mathrm{JS}(p(\cdot \mid c), p(\cdot \mid c+1)) \approx \log 2$），条件散度接近最大（练习 :exref:`ex_conditional-verify-decomposition-eqref-eq`）。

反过来，注意 :eqref:`eq_gan_cond_value` 里每一个条件 $c$ 按其先验频率 $p(c)$ 加权：概率为 $p(c) = \epsilon$ 的稀有条件对目标的贡献至多 $2\epsilon \log 2$，所以不平衡的数据集往往需要按类均衡的抽样，以免生成器忽略稀有类。

## 条件化架构（Conditioning Architectures）

### 三种条件化机制（Three Conditioning Mechanisms）

:numref:`fig_gan_conditioning` 画出把条件 $c$ 送进生成器或判别器的三种主要办法：

1. *拼接*（concatenation）:cite:`Mirza.Osindero.2014` 把 $c$ 嵌成向量 $e_c$，再和潜向量 $z$ 拼在一起（或广播后与空间特征图拼接）。
2. *特征调制*（feature modulation）用 $c$ 的学得函数，缩放并平移中间特征图 $h$ 的每一个通道：$a(c) \odot h + b(c)$。若先把 $h$ 归一化，这就是*条件批量归一化*（conditional batch normalization）:cite:`De-Vries.Strub.Mary.ea.2017,Brock.Donahue.Simonyan.2019`（或 AdaIN / FiLM），在生成器的每一个分辨率上注入条件。
3. *投影判别器头*（projection discriminator head）:cite:`Miyato.Koyama.2018` 取类别嵌入 $e_c$ 与判别器池化后的特征向量 $\phi(x)$ 的内积，再加一个无条件得分 $\psi_0(x)$。

![生成对抗网络的三种条件化机制。左：拼接把嵌入 $e_c$ 接到输入或特征图上。中：特征调制施加依赖于条件的逐通道缩放与平移 $a(c) \odot h + b(c)$。右：投影判别器头计算 $e_c^\top \phi(x) + \psi_0(x)$。](../img/mdl-gan-conditioning.svg)
:label:`fig_gan_conditioning`

下面我们实现 `Modulate`，用按类的缩放和平移嵌入表，初始化为 $a(c) = 1$、$b(c) = 0$（恒等映射），并核验：对类 3 走一步梯度，只更新嵌入表的第 3 行。

```{.python .input #conditional-three-ways-in-1}
%%tab pytorch
class Modulate(nn.Module):
    """Scale and shift each channel of h by a(c) and b(c), one row per class."""
    def __init__(self, num_classes, channels):
        super().__init__()
        self.a = nn.Embedding(num_classes, channels)
        self.b = nn.Embedding(num_classes, channels)
        nn.init.ones_(self.a.weight)   # a(c) = 1, b(c) = 0: the identity
        nn.init.zeros_(self.b.weight)

    def forward(self, h, c):
        return self.a(c)[:, :, None, None] * h + self.b(c)[:, :, None, None]
```

```{.python .input #conditional-three-ways-in-1}
%%tab jax
class Modulate(nnx.Module):
    """Scale and shift each channel of h by a(c) and b(c), one row per class."""
    def __init__(self, num_classes, channels, *, rngs):
        # a(c) = 1, b(c) = 0: the identity
        self.a = nnx.Embed(num_classes, channels, rngs=rngs,
                           embedding_init=nnx.initializers.ones)
        self.b = nnx.Embed(num_classes, channels, rngs=rngs,
                           embedding_init=nnx.initializers.zeros)

    def __call__(self, h, c):
        return self.a(c)[:, None, None, :] * h + self.b(c)[:, None, None, :]
```

跑这一层之前，可以先预言两件事。初始化时，无论类别是什么，输出必须等于输入。而在一个只请求类 3（按下面所用的 CIFAR-10 顺序，是猫）的批量上走一步梯度，必须只改每一张表的第 3 行、不改其他行，因为嵌入查找只把梯度传给它读过的行。这次检查就朝着玩具目标 $2h + 1$ 走这样一步。

```{.python .input #conditional-three-ways-in-2}
%%tab pytorch
torch.manual_seed(0)
mod = Modulate(10, 8)
h = torch.randn(10, 8, 4, 4)  # one feature map per class
with torch.no_grad():
    print('at initialization: max |out - h| =',
          float((mod(h, torch.arange(10)) - h).abs().max()))
a0, b0 = mod.a.weight.detach().clone(), mod.b.weight.detach().clone()
c3 = torch.full((10,), 3)  # a batch that requests class 3 only
loss = ((mod(h, c3) - (2 * h + 1)) ** 2).mean()
loss.backward()
torch.optim.SGD(mod.parameters(), lr=0.1).step()
rows = lambda w, w0: (w != w0).any(1).nonzero().flatten().tolist()
print('after one step on class 3: rows changed in a', rows(mod.a.weight, a0),
      'and in b', rows(mod.b.weight, b0))
```

```{.python .input #conditional-three-ways-in-2}
%%tab jax
mod = Modulate(10, 8, rngs=nnx.Rngs(0))
h = jax.random.normal(jax.random.key(0), (10, 4, 4, 8))  # one map per class
print('at initialization: max |out - h| =',
      float(jnp.abs(mod(h, jnp.arange(10)) - h).max()))
a0, b0 = mod.a.embedding[...], mod.b.embedding[...]
c3 = jnp.full(10, 3)  # a batch that requests class 3 only
grads = nnx.grad(lambda m: ((m(h, c3) - (2 * h + 1)) ** 2).mean())(mod)
nnx.Optimizer(mod, optax.sgd(0.1), wrt=nnx.Param).update(mod, grads)
rows = lambda w, w0: np.nonzero(np.any(w != w0, axis=1))[0].tolist()
print('after one step on class 3: rows changed in a',
      rows(mod.a.embedding[...], a0), 'and in b',
      rows(mod.b.embedding[...], b0))
```

### 用贝叶斯法则推导投影头（Deriving the Projection Head via Bayes' Rule）

把贝叶斯法则（Bayes' rule）$p(x \mid c) = p(c \mid x)p(x)/p(c)$ 用到 :eqref:`eq_gan_cond_dstar` 的分子和分母上（共享先验 $p(c)$），就把最优条件评论家分解成两项：

$$
\log \frac{p(x \mid c)}{q(x \mid c)}
\;=\; \log \frac{p(c \mid x)}{q(c \mid x)} + \log \frac{p(x)}{q(x)} .
$$
:eqlabel:`eq_gan_cond_bayes`

第一项度量*类别对齐*（class alignment）（$x$ 处真实类后验与生成类后验的对数比），第二项度量*无条件的样本真实感*。若把两个类后验都建成共享特征表示 $\phi(x)$ 上的 softmax 分类器，即 $p(c \mid x) \propto \exp(u_c^\top \phi(x))$、$q(c \mid x) \propto \exp(w_c^\top \phi(x))$，它们的对数比就是 $(u_c - w_c)^\top \phi(x)$，再加一个与 $c$ 无关的对数配分差。把对数配分差和 $\log(p(x)/q(x))$ 吸收进单独一个标量头 $\psi_0(x)$，并令 $e_c = u_c - w_c$，就得到 :citet:`Miyato.Koyama.2018` 的*投影判别器*（练习 :exref:`ex_conditional-projection-derivation-modeled-both`；并与练习 :exref:`ex_conditional-auxiliary-classifier-bias` 里的辅助分类器生成对抗网络比较）：

$$
D(x, c) \;=\; e_c^\top \phi(x) + \psi_0(x).
$$
:eqlabel:`eq_gan_cond_projection`

## CIFAR-10 上的类条件生成（Class-Conditional Generation on CIFAR-10）

现在我们在 CIFAR-10 的 50,000 张带标签的 $32 \times 32$ 训练图像上训练一个类条件生成器（每类 5,000 张，经 `d2l.load_cifar10_arrays` 载入）。

```{.python .input #conditional-class-conditional-cifar-10}
%%tab pytorch
classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']
device = d2l.try_gpu()
train_X, train_y, test_X, test_y = d2l.load_cifar10_arrays()
first = [int((train_y == c).nonzero()[0]) for c in range(10)]
d2l.show_images(train_X[first].cpu().permute(0, 2, 3, 1) / 2 + 0.5,
                num_rows=2, num_cols=5, titles=classes);
```

```{.python .input #conditional-class-conditional-cifar-10}
%%tab jax
classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']
train_X, train_y, test_X, test_y = d2l.load_cifar10_arrays()
first = [int(np.nonzero(np.asarray(train_y) == c)[0][0]) for c in range(10)]
d2l.show_images(np.asarray(train_X[np.array(first)]) / 2 + 0.5,
                num_rows=2, num_cols=5, titles=classes);
```

### 条件生成器与投影评论家（Conditional Generator and Projection Critic）

我们把 `d2l.Generator` 和 `d2l.Discriminator`（:numref:`sec_dcgan`）扩到 $32 \times 32$ 分辨率：

- `CondGenerator` 把一个 64 维、单位方差的类别嵌入广播成 $4 \times 4 \times 64$，送进生成器的 `extra` 输入槽（练习 :exref:`ex_conditional-modulated-generator` 把这种输入拼接和逐块的 `Modulate` 层比较）。
- `ProjectionCritic` 把 $4 \times 4$ 的特征图 `self.phi(x)` 在空间上求和，得到 $\phi(x)$，再计算 $e_c^\top \phi(x) + \psi_0(\phi(x))$（:eqref:`eq_gan_cond_projection`），并把 $e_c = 0$ 作为初始化，于是评论家起步时是一个无条件判别器。

```{.python .input #conditional-a-conditional-backbone-at-32-by-32-1}
%%tab pytorch
class CondGenerator(d2l.Generator):
    """The backbone generator with a class embedding as extra 4x4 maps."""
    def __init__(self, latent_dim, resolution, base_ch, embed_dim=64,
                 num_classes=10):
        super().__init__(latent_dim, resolution, base_ch, extra_ch=embed_dim)
        self.embed = nn.Embedding(num_classes, embed_dim)  # unit variance

    def forward(self, z, y):
        ec = self.embed(y)[:, :, None, None].expand(-1, -1, 4, 4)
        return super().forward(z, ec)
```

```{.python .input #conditional-a-conditional-backbone-at-32-by-32-1}
%%tab jax
class CondGenerator(d2l.Generator):
    """The backbone generator with a class embedding as extra 4x4 maps."""
    def __init__(self, latent_dim, resolution, base_ch, embed_dim=64,
                 num_classes=10, *, rngs):
        super().__init__(latent_dim, resolution, base_ch, extra_ch=embed_dim,
                         rngs=rngs)
        self.embed = nnx.Embed(num_classes, embed_dim, rngs=rngs,
                               embedding_init=nnx.initializers.normal(1.0))

    def __call__(self, z, y):
        e = self.embed(y)[:, None, None, :]
        ec = jnp.broadcast_to(e, (z.shape[0], 4, 4, e.shape[-1]))
        return super().__call__(z, ec)
```

:begin_tab:`jax`
`nnx.Embed` 的默认初始化把条目的标准差取成嵌入宽度平方根的倒数，这里是八分之一，所以代码显式要求单位方差。
:end_tab:

`ProjectionCritic` 实现 :eqref:`eq_gan_cond_projection`。基类的 `phi` 返回混合卷积之后的 $4 \times 4$ 特征图；对位置求和就得到 $\phi(x)$。$\phi(x)$ 上的线性头给出 $\psi_0(x)$，并换掉读取展平特征图的基类头；一张表为每个类存一个嵌入 $e_c$。表从零起步，所以评论家开始时是无条件评论家，再从数据里学标签项。

```{.python .input #conditional-a-conditional-backbone-at-32-by-32-2}
%%tab pytorch
class ProjectionCritic(d2l.Discriminator):
    """The backbone critic with a projection head: e_c . phi(x) + psi_0(x)."""
    def __init__(self, resolution, base_ch, num_classes=10):
        super().__init__(resolution, base_ch)
        width = self.mix.out_channels
        self.head = nn.Linear(width, 1)  # psi_0 on the pooled features
        d2l.fan_in_init(self.head)
        self.embed = nn.Embedding(num_classes, width)
        nn.init.zeros_(self.embed.weight)  # start as an unconditional critic

    def forward(self, x, y):
        phi = self.phi(x).sum(dim=(2, 3))  # sum over the 4x4 positions
        return (self.embed(y) * phi).sum(dim=1) + self.head(phi).squeeze(-1)

net_G, net_D = CondGenerator(100, 32, 256), ProjectionCritic(32, 64)
print(net_G(torch.zeros(2, 100), torch.zeros(2, dtype=torch.long)).shape)
print(net_D(torch.zeros(2, 3, 32, 32),
            torch.zeros(2, dtype=torch.long)).shape)
```

```{.python .input #conditional-a-conditional-backbone-at-32-by-32-2}
%%tab jax
class ProjectionCritic(d2l.Discriminator):
    """The backbone critic with a projection head: e_c . phi(x) + psi_0(x)."""
    def __init__(self, resolution, base_ch, num_classes=10, *, rngs):
        super().__init__(resolution, base_ch, rngs=rngs)
        width = self.mix.out_features
        self.head = nnx.Linear(width, 1, kernel_init=d2l.fan_in_init,
                               rngs=rngs)  # psi_0 on the pooled features
        self.embed = nnx.Embed(num_classes, width, rngs=rngs,
                               embedding_init=nnx.initializers.zeros)

    def __call__(self, x, y):
        phi = self.phi(x).sum(axis=(1, 2))  # sum over the 4x4 positions
        return (self.embed(y) * phi).sum(axis=1) + self.head(phi).squeeze(-1)

net_G = CondGenerator(100, 32, 256, rngs=nnx.Rngs(0))
net_D = ProjectionCritic(32, 64, rngs=nnx.Rngs(0))
print(net_G(jnp.zeros((2, 100)), jnp.zeros(2, dtype=jnp.int32)).shape)
print(net_D(jnp.zeros((2, 32, 32, 3)), jnp.zeros(2, dtype=jnp.int32)).shape)
```

### 用同类对训练（Training with Same-Class Pairs）

我们用 `d2l.train_r3gan`（:numref:`sec_dcgan`）训练 15,000 步，批量大小 128，梯度惩罚权重 $\gamma = 0.5$。每一个小批量里，生成图像都以真实小批量的类别标签 $y$ 为条件，所以相对配对损失 $\log \sigma(D(x, c) - D(x', c))$ 始终在比较*同一个*类 $c$ 的一张真实图像和一张生成图像。注意，因为比较完全发生在类内，$D(x, c)$ 对每个类各自的加性常数 $\zeta_c$ 移位不变（shift-invariant）（练习 :exref:`ex_conditional-critic-classifier`）；在 512 对测试样本上记下的留出成对排序准确率 $\hat P(D(x, c) > D(x', c))$，对这些逐类移位不变。

```{.python .input #conditional-training-with-the-chapter-s-loss-2}
%%tab pytorch
torch.manual_seed(0)  # the initialization
net_G = CondGenerator(100, 32, 256).to(device)
net_D = ProjectionCritic(32, 64).to(device)
gamma = 0.5
ema_G, history = d2l.train_r3gan(
    net_G, net_D, d2l.rpgan_loss_D, d2l.rpgan_loss_G, gamma, 15000, train_X,
    train_y, eval_images=test_X, eval_labels=test_y, eval_size=512,
    batch_size=128, seed=1)
```

```{.python .input #conditional-training-with-the-chapter-s-loss-2}
%%tab jax
rngs = nnx.Rngs(0)  # the initialization
net_G = CondGenerator(100, 32, 256, rngs=rngs)
net_D = ProjectionCritic(32, 64, rngs=rngs)
gamma = 0.5
ema_G, history = d2l.train_r3gan(
    net_G, net_D, d2l.rpgan_loss_D, d2l.rpgan_loss_G, gamma, 15000, train_X,
    train_y, eval_images=test_X, eval_labels=test_y, eval_size=512,
    batch_size=128, seed=1)
```

我们对最后 5,000 步的日志取平均，成对准确率也对前 2,000 步取平均。

```{.python .input #conditional-training-with-the-chapter-s-loss-3}
%%tab pytorch, jax
loss_D, loss_G, pen, acc = (np.mean(v[-5000 // 250:]) for v in (
    history['loss_D'], history['loss_G'], history['R1'] + history['R2'],
    history['accuracy']))
acc_early = history['accuracy'][history['step'] <= 2000].mean()
print(f'last 5,000 steps: critic loss {loss_D:.2f} (+ penalty '
      f'{gamma / 2 * pen:.3f}), generator loss {loss_G:.2f}, '
      f'pair accuracy {acc:.2f}')
print(f'first 2,000 steps: pair accuracy {acc_early:.2f}')
```

把 `loss_D`、`loss_G` 和留出 `accuracy` 在全部 15,000 步上的轨迹画出来，就能看出投影评论家和条件生成器多快进入一场稳定的博弈：

```{.python .input #conditional-training-with-the-chapter-s-loss-4}
%%tab pytorch, jax
steps = history['step']
fig, axes = d2l.plt.subplots(1, 2, figsize=(9, 3.2))
d2l.plot(steps, [history['loss_D'], history['loss_G'],
                 np.full_like(steps, np.log(2))], 'step', 'loss',
         legend=['critic (pairing part)', 'generator', 'log 2'],
         fmts=('-', '--', 'k:'), yscale='log', axes=axes[0])
d2l.plot(steps, [history['accuracy'], np.full_like(steps, 0.5)], 'step',
         'held-out pair accuracy', ylim=[0.3, 1], fmts=('-', 'k:'),
         axes=axes[1]);
```

一段初始暂态之后，评论家的配对损失稳定在 $0.52$ 附近（低于 $\log 2 \approx 0.69$），留出的同类成对排序准确率落在 $0.80$ 左右。

### 按类条件的样本（Class-Conditioned Samples）

下面我们从 `ema_G` 为 CIFAR-10 的 10 个类各生成 9 个样本。

```{.python .input #conditional-training-with-the-chapter-s-loss-5}
%%tab pytorch
torch.manual_seed(42)
z = torch.randn(90, 100, device=device)
y = torch.arange(10, device=device).repeat_interleave(9)  # nine per class
with torch.no_grad():
    imgs = ema_G(z, y)
panels = [d2l.tile_images(imgs[9 * c:9 * (c + 1)], 3) for c in range(10)]
d2l.show_images(panels, 2, 5, titles=classes, scale=2);
```

```{.python .input #conditional-training-with-the-chapter-s-loss-5}
%%tab jax
z = jax.random.normal(jax.random.key(42), (90, 100))
y = jnp.repeat(jnp.arange(10), 9)  # nine per class
imgs = ema_G(z, y)
panels = [d2l.tile_images(imgs[9 * c:9 * (c + 1)], 3) for c in range(10)]
d2l.show_images(panels, 2, 5, titles=classes, scale=2);
```

每一块 $3 \times 3$ 都反映出所请求类别的视觉特征（例如飞机和船的蓝天与水面，青蛙和鹿的绿色植被，汽车和卡车的路面背景），同时 9 次潜抽样之间的姿态和颜色各不相同。

## 评估条件生成器（Evaluating a Conditional Generator）

条件生成器可以沿三条不同的轴失败：

1. *类别错误*（条件对齐差），
2. *图像不真实*（样本保真度差），或
3. *类内多样性不足*（每个类内部的模式丢弃（mode dropping））。

如 :numref:`tab_gan_cond_failures` 所总结的，没有单一指标能抓住全部三种失败模式。所以我们把*裁判分类器*（referee classifier）（度量类别对齐）和边缘特征距离（FD 与 $\mathrm{MMD}^2$）以及*逐类*的 $K$ 近邻精确率（precision）与召回率（recall）合在一起用。

:评价指标对条件生成失败模式的敏感度。
:label:`tab_gan_cond_failures`

| 失败模式 | 类别对齐 | 边缘 FD、$\mathrm{MMD}^2$ | 逐类精确率 | 逐类召回率 |
|:--|:--|:--|:--|:--|
| 类别错误 | 能检出 | 看不见（blind） | 能检出 | 能检出 |
| 图像保真度差 | 部分 | 能检出 | 能检出 | 部分 |
| 类内多样性低 | 看不见（还可能奖赏） | 能检出 | 看不见（还可能奖赏） | 能检出 |

### 裁判分类器与类别对齐（Referee Classifier and Class Alignment）

我们把 3 块的 CIFAR-10 分类器 `d2l.FeatureCNN`（:numref:`sec_dcgan`）训 15 轮，当作独立的裁判（测试准确率约 $78\%$），并用它的类别预测和 128 维倒数第二特征层。

```{.python .input #conditional-measuring-condition-alignment-1}
%%tab pytorch
torch.manual_seed(0)
cnn = d2l.FeatureCNN(resolution=32).to(device)
d2l.train_feature_cnn(cnn, train_X, train_y, shift=4)
pred = d2l.batched(cnn, test_X).argmax(1)
cls_acc = [float((pred[test_y == c] == c).float().mean())
           for c in range(10)]
print(f'CIFAR-10 test accuracy: {float((pred == test_y).float().mean()):.3f}')
```

```{.python .input #conditional-measuring-condition-alignment-1}
%%tab jax
cnn = d2l.FeatureCNN(resolution=32, rngs=nnx.Rngs(1))
d2l.train_feature_cnn(cnn, train_X, train_y, shift=4)
pred = d2l.batched(cnn, test_X).argmax(1)
cls_acc = [float((pred[test_y == c] == c).mean()) for c in range(10)]
print(f'CIFAR-10 test accuracy: {float((pred == test_y).mean()):.3f}')
```

我们从 `ema_G` 每类生成 500 张图像，把裁判在生成图像上的分类准确率（*对齐*）和它在每一类真实测试图像上的准确率比较。

```{.python .input #conditional-alignment-per-class-1}
%%tab pytorch
def generate(seed, n=500):
    """n images of each class from the EMA generator, in class order."""
    torch.manual_seed(seed)
    z = torch.randn(10 * n, 100, device=device)
    y = torch.arange(10, device=device).repeat_interleave(n)
    with torch.no_grad():
        return torch.cat([ema_G(z_k, y_k) for z_k, y_k in
                          zip(z.split(1000), y.split(1000))])

raw = generate(7)
gen = raw.clamp(-1, 1)
yg = np.repeat(np.arange(10), 500)  # the requested classes
pred_gen = d2l.batched(cnn, gen).argmax(1).cpu().numpy()
align = [float((pred_gen[yg == c] == c).mean()) for c in range(10)]
```

```{.python .input #conditional-alignment-per-class-1}
%%tab jax
def generate(seed, n=500):
    """n images of each class from the EMA generator, in class order."""
    z = jax.random.normal(jax.random.key(seed), (10 * n, 100))
    y = jnp.repeat(jnp.arange(10), n)
    return jnp.concatenate([ema_G(z[i:i + 1000], y[i:i + 1000])
                            for i in range(0, 10 * n, 1000)])

raw = generate(7)
gen = jnp.clip(raw, -1, 1)
yg = np.repeat(np.arange(10), 500)  # the requested classes
pred_gen = np.asarray(d2l.batched(cnn, gen).argmax(1))
align = [float((pred_gen[yg == c] == c).mean()) for c in range(10)]
```

把 `align` 和裁判在真实测试图像上的准确率 `cls_acc` 按 10 个类列成表，就能看出 `ema_G` 在多大程度上尊重所请求的类别标签：

```{.python .input #conditional-measuring-condition-alignment-2}
%%tab pytorch, jax
print(f'{"class":12s}{"alignment":>11s}{"real":>7s}{"gap":>7s}')
for name, a, r in zip(classes + ['mean'], align + [np.mean(align)],
                      cls_acc + [np.mean(cls_acc)]):
    print(f'{name:12s}{a:11.2f}{r:7.2f}{a - r:+7.2f}')
```

10 个类上的平均类别对齐是 $0.72\text{--}0.74$，只比裁判在真实 CIFAR-10 测试图像上的准确率（$0.78$）低 $4\text{--}6$ 个百分点。

### 保真度与类内多样性（Fidelity and Within-Class Diversity）

接下来，我们把每类 1,000 张测试图像分成 500 张的参考集（`f_real`）和 500 张的真实下限集（`f_real2`），并计算边缘 FD 与 $\mathrm{MMD}^2$（`d2l.fid_score`、`d2l.kid_score`），以及逐类的 $K$ 近邻精确率与召回率（`d2l.precision_recall`，$K = 3$）。

```{.python .input #conditional-fidelity-and-within-class-diversity-1}
%%tab pytorch
features = lambda imgs: d2l.batched(cnn.features, imgs).cpu().numpy()
out_of_range = float((raw.abs() > 1).float().mean())
idx = test_y.argsort(stable=True).reshape(10, 1000)  # row c: class c
f_real = features(test_X[idx[:, :500].flatten()])    # the reference
f_real2 = features(test_X[idx[:, 500:].flatten()])   # the floor
f_gen = features(gen)
f_gen2 = features(generate(8).clamp(-1, 1))          # a second draw
idx, pred_real = idx.cpu().numpy(), pred.cpu().numpy()
```

```{.python .input #conditional-fidelity-and-within-class-diversity-1}
%%tab jax
features = lambda imgs: np.asarray(d2l.batched(cnn.features, imgs))
out_of_range = float((jnp.abs(raw) > 1).mean())
idx = jnp.argsort(test_y, stable=True).reshape(10, 1000)  # row c: class c
f_real = features(test_X[idx[:, :500].flatten()])    # the reference
f_real2 = features(test_X[idx[:, 500:].flatten()])   # the floor
f_gen = features(gen)
f_gen2 = features(jnp.clip(generate(8), -1, 1))      # a second draw
idx, pred_real = np.asarray(idx), np.asarray(pred)
```

现在我们把边缘特征距离（`d2l.fid_score`）和平方 MMD（`d2l.kid_score`）对着参考集 `f_real`，比较真实测试下限 `f_real2` 和两批生成样本（`f_gen`、`f_gen2`），并检查原始像素值落在范围外的比例 `out_of_range`：

```{.python .input #conditional-measuring-condition-alignment-4}
%%tab pytorch, jax
draws = {'real (the floor)': f_real2, 'generated': f_gen,
         'generated, second draw': f_gen2}
print(f'{"against the reference":24s}{"FD (CIFAR-CNN)":>16s}'
      f'{"MMD^2 (CIFAR-CNN)":>19s}')
for name, f in draws.items():
    print(f'{name:24s}{d2l.fid_score(f, f_real):16.2f}'
          f'{d2l.kid_score(f, f_real):19.3f}')
print(f'generated values outside [-1, 1]: {out_of_range:.3f}')
```

在 FD 上，生成集离参考集的距离是下限的十到十二倍，第二批抽样让 FD 的移动不到十分之一，所以这段距离属于生成器，不属于这一次抽样。在 $\mathrm{MMD}^2$ 上，下限在其噪声之内坐在零，生成集大约在 0.11。截断之前，大约每一百个原始值里有一个落在 $[-1, 1]$ 之外，所以截断改动的像素很少，也藏不住什么。

这些距离把一切差异折进一个数。逐类精确率和召回率把两种差异分开：生成图像不像它那个类的任何真实图像，以及真实图像不像任何生成图像。在每个特征向量周围，画一个伸到它在自己那一组里第三近邻的球（:numref:`subsec_gan_precision_recall`）。*精确率*是类 $c$ 的生成图像里、落进类 $c$ 某个真实球的比例，*召回率*是类 $c$ 的真实图像里、落进某个生成球的比例。这个单元格对每个类对着参考集把两者都算出来，印出它们在类上的均值和最差的类，最后给出类内特征方差：每个类内部特征的方差，再对特征和类取平均。

```{.python .input #conditional-fidelity-and-within-class-diversity-2}
%%tab pytorch, jax
by_class = lambda f: np.asarray(f).reshape(10, -1, f.shape[-1])

def pr_by_class(f):
    """Precision and recall of each class of f against the reference."""
    return np.array([d2l.precision_recall(r, g) for r, g in
                     zip(by_class(f_real), by_class(f))])

print(f'{"per class, k = 3":24s}{"precision":>10s}{"worst class":>17s}'
      f'{"recall":>8s}{"worst class":>17s}')
for name, f in draws.items():
    pr = pr_by_class(f)
    lo = pr.argmin(0)
    print(f'{name:24s}{pr[:, 0].mean():10.2f}{classes[lo[0]]:>12s}'
          f'{pr[lo[0], 0]:5.2f}{pr[:, 1].mean():8.2f}'
          f'{classes[lo[1]]:>12s}{pr[lo[1], 1]:5.2f}')
# Variance within each class, averaged over features and classes
cvar = lambda f: float(by_class(f).astype(np.float64).var(1).mean())
print(f'within-class feature variance: generated {cvar(f_gen):.3f}, '
      f'real {cvar(f_real):.3f}, the floor {cvar(f_real2):.3f}')
```

逐类精确率对生成图像（$0.90$）实际上*高于*真实下限（$0.85$），说明生成特征稳稳落在真实类簇内部；逐类召回率则低得多（$0.58$ 对 $0.83$，同时类内特征方差低约 20%），说明生成器聚在每个类的模式附近，而没有盖住它们的全部多样性。

### 质心原型基线（A Centroid-Prototype Baseline）

为了看出高对齐和高精确率怎样掩盖多样性的不足，我们构造一个*原型基线*（prototype baseline）：每类选出特征最靠近该类质心（centroid）的 100 张真实下限图像，再和每类 100 张随机真实下限图像、100 张生成图像比较。

```{.python .input #conditional-a-prototype-baseline}
%%tab pytorch, jax
floor = by_class(f_real2)  # test images 500-999 of each class
dist = ((floor - floor.mean(1, keepdims=True)) ** 2).sum(-1)
near = np.argsort(dist, axis=1)[:, :100]  # 100 distinct images per class
rows = np.arange(10)[:, None]
sets = {  # 100 images per class: features and the referee's predictions
    'real, random': (floor[:, :100], pred_real[idx[:, 500:600]]),
    'real, nearest centroid': (floor[rows, near],
                               pred_real[idx[:, 500:][rows, near]]),
    'generated': (by_class(f_gen)[:, :100],
                  pred_gen.reshape(10, 500)[:, :100])}
print(f'{"100 per class":24s}{"alignment":>10s}{"FD":>7s}{"MMD^2":>8s}'
      f'{"precision":>10s}{"recall":>8s}')
for name, (f, p) in sets.items():
    f = f.reshape(1000, -1)
    prec, rec = pr_by_class(f).mean(0)
    print(f'{name:24s}{(p == rows).mean():10.2f}'
          f'{d2l.fid_score(f, f_real):7.2f}{d2l.kid_score(f, f_real):8.3f}'
          f'{prec:10.2f}{rec:8.2f}')
```

正如 :numref:`tab_gan_cond_failures` 所预言的，最近质心原型的对齐接近完美（约 $0.9$，高于随机真实图像），精确率也很高（约 $0.97$），可召回率严重变差（不到 $0.4$，对照约 $0.85$），FD 也更差（约 $3$，对照 $0.43$），因为它们的特征协方差被人为收缩了。BigGAN 的*截断技巧*（truncation trick）故意把潜分布 $z$ 朝零截断，用召回率换更高的精确率和对齐（练习 :exref:`ex_conditional-biggan-s-truncation-trick`）。

## 小结

把生成器 $G(z, c)$ 和评论家 $D(x, c)$ 都条件化在 $c \sim p(c)$ 上，得到逐切片最优评论家 $D^\star(x, c) = \log(p(x \mid c)/q(x \mid c))$，并最小化期望条件散度 $\mathbb{E}_{c \sim p(c)}[2\,\mathrm{JS}(p(\cdot \mid c), q(\cdot \mid c))] - 2\log 2$。用贝叶斯法则把 $D^\star(x, c)$ 分解成类别对齐项 $\log(p(c \mid x)/q(c \mid x))$ 和无条件真实感项 $\log(p(x)/q(x))$，由此得到投影判别器头 $D(x, c) = e_c^\top \phi(x) + \psi_0(x)$ :cite:`Miyato.Koyama.2018`。评估条件生成器，要把条件对齐（经由独立的裁判分类器）、样本保真度（逐类精确率）和类内多样性（逐类召回率与特征距离）分开。没有召回率指标时，一个只发出典型类原型的生成器可以同时得到很高的分类器对齐和很高的精确率，同时把类内多样性坍塌掉。

## 练习

1. [code] **密度已知的两片高斯。** 令 $c \in \{1, 2\}$ 等概率，$p(\cdot \mid 1) = \mathcal{N}(-2, 1)$，$p(\cdot \mid 2) = \mathcal{N}(2, 1)$，并设 $q(\cdot \mid 1) = \mathcal{N}(0, 1)$，而 $q(\cdot \mid 2) = \mathcal{N}(2, 1)$。
    1. 用一维数值积分计算理论值 :eqref:`eq_gan_cond_value`。
    1. 在 $(x, \text{one\_hot}(c))$ 上训练一个小的多层感知机评论家，最大化 :eqref:`eq_gan_cond_V`，核验收敛后的目标与 (a) 相符，并把 $D(x, c)$ 对两片上精确的对数密度比 :eqref:`eq_gan_cond_dstar` 画出来。
    1. 现在设生成器把两个类对调：$q(\cdot \mid 1) = \mathcal{N}(2, 1)$，$q(\cdot \mid 2) = \mathcal{N}(-2, 1)$。同时计算条件价值 :eqref:`eq_gan_cond_value` 和忽略 $c$ 的边缘无条件价值，并用训练核验。
   :exlabel:`ex_conditional-verify-decomposition-eqref-eq`

1. **投影判别器头的表达力。** :eqref:`eq_gan_cond_projection` 的推导假定 $p(c \mid x)$ 和 $q(c \mid x)$ 共享特征图 $\phi(x)$。
    1. 若 $p(c \mid x) \propto \exp(u_c^\top \phi_p(x))$ 与 $q(c \mid x) \propto \exp(w_c^\top \phi_q(x))$ 用的是不同的特征图，证明所得的最优评论家在拼接特征向量 $(\phi_p(x), \phi_q(x))$ 上仍然具有投影形式 :eqref:`eq_gan_cond_projection`。
    1. 对 $K$ 个离散类，证明只要 $\dim(\phi(x)) \geq K$，*任何*函数 $D(x, c)$ 都可以写成 $e_c^\top \phi(x) + \psi_0(x)$ 的形式。
   :exlabel:`ex_conditional-projection-derivation-modeled-both`

1. [short-code] **把投影评论家当作分类器。** 训好的投影评论家 `net_D` 给每张图像 $x_i$ 十个得分 $S_{ic} = D(x_i, c)$。
    1. 用 :eqref:`eq_gan_cond_bayes` 把 $D^\star(x, c) - D^\star(x, c')$ 用 $p(c \mid x)$ 和 $q(c \mid x)$ 表示出来。为什么 $\arg\max_c D^\star(x, c)$ 不同于贝叶斯分类器 $\arg\max_c p(c \mid x)$？
    1. 因为同类配对在 $D(x, c)$ 里留下任意的逐类平移 $\zeta_c$，把 $\hat\zeta_c$ 估计成类 $c$ 生成图像上的平均评论家得分，并在 `test_X` 上比较原始 $\arg\max_c S_{ic}$ 与平移校正后的 $\arg\max_c (S_{ic} - \hat\zeta_c)$ 的分类准确率。
    1. 为什么当 $q(\cdot \mid c) \to p(\cdot \mid c)$ 时，平移校正后的评论家准确率必须趋向随机猜测（$1/10$）？
   :exlabel:`ex_conditional-critic-classifier`

1. [code] **调制生成器对输入拼接。** ● 搭一个条件生成器，类别信息在每一个卷积块之后经由 `Modulate` 层进入，而不是输入拼接。
    1. 初始化时（$a(c) = 1, b(c) = 0$），调制生成器的输出与 $c$ 无关。追踪：对 $a(c)$ 和 $b(c)$ 的非零梯度，怎样在第一步生成器更新里从投影评论家产生出来。
    1. 把调制生成器和 `CondGenerator` 各用两个种子训 4,000 步，比较它们的平均类别对齐和逐类召回率。
   :exlabel:`ex_conditional-modulated-generator`

1. [code] **截断技巧与精确率–召回率权衡。** 截断技巧 :cite:`Brock.Donahue.Simonyan.2019` 把每个潜坐标从一个截断到 $[-\tau, \tau]$ 的标准正态分布里抽样。
    1. 对 100 维潜向量和 $\tau \in \{0.5, 1, 2\}$，计算截断抽样下的期望平方范数 $\mathbb{E}[\|z\|^2]$，并与训练时的 $\mathbb{E}[\|z\|^2] = 100$ 比较。
    1. 在截断抽样 $\tau \in \{0.5, 1, 2, \infty\}$ 下评估 `ema_G`，报告类别对齐、逐类精确率与召回率，以及对着 `f_real` 的 FD。核验减小 $\tau$ 是用召回率换更高的对齐和精确率，把生成器推向质心原型的状态。

   *改编自 Simon Prince，《[Understanding Deep Learning](https://udlbook.github.io/udlbook/)》，习题 15.6。*
   :exlabel:`ex_conditional-biggan-s-truncation-trick`

1. **辅助分类器生成对抗网络（AC-GAN）的偏差。** ● AC-GAN :cite:`Odena.Olah.Shlens.2017` 训练一个辅助分类器 $C(c \mid x)$，并把交叉熵 $-\mathbb{E}_{c \sim p(c), x \sim q(\cdot \mid c)}[\log C(c \mid x)]$ 加进生成器损失。
    1. 证明这个辅助生成器损失等于

       $$\mathbb{E}_{x \sim q}\Big[H\big(q(\cdot \mid x)\big) + D_{\textrm{KL}}\big(q(\cdot \mid x) \,\|\, C(\cdot \mid x)\big)\Big].$$

    1. 当 $C(c \mid x) = p(c \mid x)$ 且各类有重叠（$H(p(\cdot \mid x)) > 0$）时，解释为什么最小化这一项会鼓励生成器避开数据分布的重叠区域，从而比投影判别器（:eqref:`eq_gan_cond_bayes`）降低类内多样性。
   :exlabel:`ex_conditional-auxiliary-classifier-bias`

[讨论](https://d2l.discourse.group/t/36813)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §16.6]{.kicker}

条件生成与投影判别器<br>**条件极小极大博弈 · 逐切片的 JS 散度 · 特征调制 · Miyato–Koyama 投影头 · 对齐对多样性的评估**
:::
:::

::: {.slide title="为什么无条件生成对抗网络不能听从类别请求（Why Unconditional GANs Cannot Obey Class Requests）"}
[动机]{.kicker}

无条件生成器从边缘图像分布 $p(x)$ 里抽随机样本，没有任何机制去请求一个特定的类 $c$（例如*“鸟”*或*“船”*）、文本说明或源图像：

::: {.cols .vc}
::: {.col}
- **边缘匹配 $\neq$ 条件对齐：** 设一个 10 类的 CIFAR-10 生成器能产出真实图像，却把每个标签循环平移：$q(x \mid c) = p(x \mid c + 1 \bmod 10)$。
- 因为全部 $10$ 个类的先验都是 $p(c) = \frac{1}{10}$，它的边缘分布 $q(x) = \sum_c p(c)q(x \mid c) = p(x)$ 与数据**精确**吻合（$\mathrm{JS}(p(x), q(x)) = 0$），尽管每一次类别请求返回的都是错误的物体。
- **办法（Mirza 与 Osindero，2014）：** 把条件 $c$ **同时**送给生成器 $G(z, c)$ 和判别器 $D(x, c)$。
:::

::: {.col .fig}
@!conditional-class-conditional-cifar-10
:::
:::
:::

::: {.slide title="(x, c) 对上的条件极小极大博弈（The Conditional Minimax Game on (x, c) Pairs）"}
[形式化与最优评论家]{.kicker}

::: {.cols .vc}
::: {.col}
$$D^\star(x, c) = \log \frac{p(x, c)}{q(x, c)} = \log \frac{p(c)\,p(x \mid c)}{p(c)\,q(x \mid c)} = \log \frac{p(x \mid c)}{q(x \mid c)}$$

- **联合的真实对对生成对：** 把真实对 $(x, c) \sim p(x, c)$ 和生成对比较，后者的 $c \sim p(c)$ 抽自真实边缘，$x' = G(z, c) \sim q(\cdot \mid c)$。
- **共享先验 $p(c)$ 消去：** 在 $\mathcal{X} \times \mathcal{C}$ 上的逐点优化把分子和分母里的 $p(c)$ 消去，收回精确的逐切片对数密度比。
:::

::: {.col .fig}
@fig:ch16-gan-cond-game
:::
:::
:::

::: {.slide title="期望的条件 JS 散度与稀有类（Expected Conditional JS Divergence and Rare Classes）"}
[总体价值与类别不平衡]{.kicker}

::: {.cols .vc}
::: {.col}
$$\max_D V(D) = \mathbb{E}_{c \sim p(c)}\Big[2\,\mathrm{JS}\big(p(\cdot \mid c),\; q(\cdot \mid c)\big)\Big] - 2\log 2$$

- **每个条件切片 $c$ 上的独立博弈：** 达到全局最小值 $-2\log 2$，当且仅当对每一个满足 $p(c) > 0$ 的 $c$ 都有 $q(\cdot \mid c) = p(\cdot \mid c)$（循环的标签平移会立刻被发现）。
- **稀有类的隐患：** 因为切片 $c$ 按 $p(c)$ 加权，$p(c) = 10^{-3}$ 的稀有类贡献至多 $0.0014$ 奈特（nat）——这促使小批量按类均衡抽样。
:::

::: {.col .fig}
@fig:ch16-gan-slice-js
:::
:::
:::

::: {.slide title="条件化的三种架构机制（Three Architectural Mechanisms for Conditioning）"}
[生成器与评论家的条件化]{.kicker}

![](../img/mdl-gan-conditioning.svg){.nostretch width=88%}

1. **拼接（Mirza 与 Osindero，2014）：** 把 $c \mapsto e_c$ 嵌入，再和潜向量 $z$ 拼接，或在空间特征图上广播（例如 $4 \times 4 \times d_e$）。
2. **特征调制（条件批量归一化 / AdaIN / FiLM）：** 在生成器各处的卷积之后，施加依赖于条件的逐通道缩放与平移 $a(c) \odot h + b(c)$。
3. **投影判别器头（Miyato 与 Koyama，2018）：** 计算类别嵌入 $e_c$ 与评论家池化后的特征向量 $\phi(x)$ 的内积 $e_c^\top \phi(x) + \psi_0(x)$。
:::

::: {.slide title="逐通道特征调制层（Channelwise Feature Modulation Layer）"}
[恒等初始化与稀疏梯度]{.kicker}

`Modulate` 存放按类的缩放 $a(c)$ 和平移 $b(c)$ 嵌入表，初始化为恒等变换 $a(c) = \mathbf{1}, b(c) = \mathbf{0}$。因为嵌入查找只把梯度反传给小批量里读过的行，对类 $3$ 走一步只更新第 $3$ 行：

::: {.cols}
::: {.col}
@conditional-three-ways-in-1
:::

::: {.col}
@!conditional-three-ways-in-2
:::
:::
:::

::: {.slide title="用贝叶斯法则推导投影头（Deriving the Projection Head via Bayes' Rule）"}
[Miyato 与 Koyama 的分解]{.kicker}

::: {.cols .vc}
::: {.col}
$$\log \frac{p(x \mid c)}{q(x \mid c)} = \log \frac{p(c \mid x)}{q(c \mid x)} + \log \frac{p(x)}{q(x)} \implies D(x, c) = e_c^\top \phi(x) + \psi_0(x)$$

- **加性分解：** 贝叶斯法则把条件对数比拆成**类别对齐** $\log(p(c \mid x)/q(c \mid x))$ 加上**无条件真实感** $\log(p(x)/q(x))$。
- **内积头（Miyato 与 Koyama，2018）：** 把 $p(c \mid x)$ 和 $q(c \mid x)$ 建成评论家特征 $\phi(x)$ 上的 softmax 分类器，它们的对数比就对 $\phi(x)$ 线性，类别嵌入为 $e_c = u_c - w_c$。
:::

::: {.col .fig}
@fig:ch16-gan-projection-head
:::
:::
:::

::: {.slide title="投影判别器对辅助分类器（Projection Discriminator vs. Auxiliary Classifier）"}
[为什么不强迫类别熵变低？]{.kicker}

::: {.cols .vc}
::: {.col}
$$-\mathbb{E}_{c, x'}\big[\log C(c \mid x')\big] = \mathbb{E}_{x' \sim q}\Big[H\big(q(\cdot \mid x')\big) + D_{\textrm{KL}}\big(q(\cdot \mid x') \,\|\, C(\cdot \mid x')\big)\Big]$$

- **AC-GAN 的熵削减偏差（Odena et al., 2017）：** 最小化 $H(q(\cdot \mid x'))$ 会惩罚生成器把样本放在真实类别重叠的地方（$H(p(\cdot \mid x)) > 0$），把类内多样性坍向夸张的典型原型。
- **无偏的投影评论家：** 估计 $\log(p(c \mid x)/q(c \mid x))$，它在 $q(\cdot \mid c) = p(\cdot \mid c)$ 时变为零，并不强迫条件熵为零。
:::

::: {.col .fig}
@fig:ch16-gan-acgan-bias
:::
:::
:::

::: {.slide title="实现 CondGenerator 与 ProjectionCritic（Implementing CondGenerator and ProjectionCritic）"}
[32×32 的 CIFAR-10 骨干]{.kicker}

::: {.cols}
::: {.col}
@conditional-a-conditional-backbone-at-32-by-32-1
:::

::: {.col}
@-conditional-a-conditional-backbone-at-32-by-32-2[1-13]
:::
:::
:::

::: {.slide title="实现 CondGenerator 与 ProjectionCritic（续）（Implementing CondGenerator and ProjectionCritic (cont.)）"}
[32×32 的 CIFAR-10 骨干]{.kicker}

一次形状检查：生成器把 100 维潜变量和标签映成 $32 \times 32$ 的 RGB 图像，评论家对每张图像返回一个得分：

@conditional-a-conditional-backbone-at-32-by-32-2[15-]
:::

::: {.slide title="CIFAR-10 上的同类相对配对（Same-Class Relativistic Pairing on CIFAR-10）"}
[训练协议与移位不变性]{.kicker}

我们用 `train_r3gan` 在 $50{,}000$ 张 CIFAR-10 图像（$32 \times 32$）上把 `CondGenerator` 和 `ProjectionCritic` 训 $15{,}000$ 步（批量大小 $128$，$\gamma = 0.5$），把每张真实图像和一张**同类 $c$** 的生成图像配对：

::: {.cols .vc}
::: {.col}
@!conditional-training-with-the-chapter-s-loss-3

- **同类配对损失：** $-\mathbb{E}_{c}[\log \sigma(D(x, c) - D(x', c))]$ 稳定在 $0.52$ 附近（低于 $\log 2 \approx 0.69$），留出的同类排序准确率落在 $0.80$ 左右。
- **逐类移位不变性：** 因为比较只发生在每个类 $c$ 内部，把 $D(x, c) \mapsto D(x, c) + \zeta_c$ 加上任意的、依赖于类的常数 $\zeta_c$，配对损失不变。
:::

::: {.col .fig}
@!conditional-training-with-the-chapter-s-loss-4
:::
:::
:::

::: {.slide title="按类条件的 CIFAR-10 样本（Class-Conditioned CIFAR-10 Samples）"}
[把请求的 10 个类画出来]{.kicker}

从指数移动平均生成器 `ema_G` 为所请求的 $10$ 个 CIFAR-10 类各生成 $9$ 次随机潜抽样：

@!conditional-training-with-the-chapter-s-loss-5
:::

::: {.slide title="评估里三条正交的失败轴（Three Orthogonal Failure Axes in Evaluation）"}
[评估的分类]{.kicker}

::: {.cols .vc}
::: {.col}
- **轴 1：类别错误（$q(\cdot \mid c) = p(\cdot \mid c')$）：** 独立的**裁判分类器**立刻能发现，而若边缘混合对得上，边缘 FD 和 $\mathrm{MMD}^2$ 则完全看不见。
- **轴 2：样本保真度差（模糊/伪影）：** 由**边缘 FD** 和**逐类 $K$ 近邻精确率**发现。
- **轴 3：类内多样性低（原型坍塌）：** 裁判准确率和精确率实际上*奖赏*典型原型；要抓住类 $c$ 内部的模式丢弃，必须用**逐类 $K$ 近邻召回率**。
:::

::: {.col .fig .big}
@fig:ch16-gan-three-eval-axes
:::
:::
:::

::: {.slide title="用裁判 CNN 度量类别对齐（Measuring Class Alignment with a Referee CNN）" layout="tall-output"}
[轴 1：条件对齐]{.kicker}

我们把 3 块的 CIFAR-10 分类器 `FeatureCNN`（带水平翻转和 4 像素平移）训 $15$ 轮，当作独立裁判（测试准确率 $78\%$），并在每类 $500$ 张生成图像上评估它的准确率：

::: {.cols .vc}
::: {.col}
@!conditional-measuring-condition-alignment-1

- **接近真实照片：** $10$ 个类上的平均类别对齐是 **$0.72\text{--}0.74$**，只比裁判在真实 CIFAR-10 测试图像上的准确率（$0.78$）低 $4\text{--}6$ 个百分点。
- 真实图像和生成图像都觉得*猫*最难（$0.51\text{--}0.58$），*汽车/船/卡车*最容易（$\ge 0.79$）。
:::

::: {.col}
@!conditional-measuring-condition-alignment-2
:::
:::
:::

::: {.slide title="边缘特征距离对真实测试下限（Marginal Feature Distances vs. Real Test Floor）"}
[轴 2：边缘分布是否匹配]{.kicker}

把 $10{,}000$ 张 CIFAR-10 测试图像分成 $5{,}000$ 张的参考集（`f_real`，每类 $500$）和 $5{,}000$ 张的真实下限（`f_real2`，每类 $500$），就在裁判的 128 维特征空间里给我们的 $5{,}000$ 张生成图像定了基准：

@!conditional-measuring-condition-alignment-4

- 生成集得分 $\mathrm{FD} \approx 1.6\text{--}2.0$（有限样本真实下限 $\approx 0.15$ 的 $10\text{--}12\times$），$\mathrm{MMD}^2 \approx 0.11$，第二批潜抽样让 FD 的移动 $< 0.1$。截断之前，原始生成器输出落在 $[-1, 1]$ 之外的不到 $1\%$。
:::

::: {.slide title="CIFAR-10 上的逐类精确率与召回率（Per-Class Precision and Recall on CIFAR-10）"}
[轴 3：类内覆盖]{.kicker}

在**每个类 $c$ 内部**对着该类 $500$ 张参考测试图像计算 3 近邻精确率和召回率，就把样本真实感和类内多样性分开了：

@!conditional-fidelity-and-within-class-diversity-2

- **精确率高于真实下限（$0.90$ 对 $0.85$）：** 生成特征稳稳落在每个真实类簇的高密度核心里。
- **召回率更低（$0.58$ 对 $0.83$），类内方差低 $20\%$：** 大约 $42\%$ 的真实测试图像在它们的 3 近邻球里没有生成邻居——说明生成器聚在典型的类模式附近，而没有盖住每个类的全部多样性。
:::

::: {.slide title="原型陷阱：对齐会奖赏坍塌（The Prototype Trap: Alignment Rewards Collapse）"}
[质心原型基线]{.kicker}

为了证明高的分类器对齐和高精确率可以掩盖多样性的坍塌，我们构造一个**原型基线**：每类选出特征最靠近该类质心的 $100$ 张真实下限图像：

@!conditional-a-prototype-baseline

::: {.d2l-note .warn}
**原型悖论：** 每类只选 $100$ 张最典型的真实图像，把**类别对齐**抬到 $\approx 0.9$（胜过约 $\approx 0.8$ 的随机真实图像），把**精确率**抬到 $\approx 0.97$，同时把**召回率**从 $\approx 0.85$ 打到 $\approx 0.37$，并把 **FD** 恶化七倍（$0.43 \to \approx 3$）。BigGAN 的*截断技巧*故意利用这个权衡，把 $z$ 截断到 $[-\tau, \tau]$。
:::
:::

::: {.slide title="概念检查：条件评论家与指标（Concept Check: Conditional Critics and Metrics）"}
[检查你的理解]{.kicker}

检验你对条件生成对抗网络架构和评估的理解：

1. **跨类比较评论家得分：** 在 CIFAR-10 上做完同类 RpGAN 训练后，你的投影评论家在真实的猫上平均得分 $+4.2$，在真实的卡车上是 $-1.5$。这是否意味着评论家觉得猫比卡车更真实？
2. **潜截断的效果（$\tau \downarrow$）：** BigGAN 的截断技巧把每个潜坐标从一个截断到 $[-\tau, \tau]$ 的标准正态里抽样。当 $\tau$ 从 $\infty$ 降向 $0.5$ 时，类别对齐、逐类精确率、逐类召回率和 FD 会朝哪个方向动？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **不会。** 因为同类配对只在同一个类 $c$ 内部计算差值 $D(x, c) - D(x', c)$，加上任意的逐类偏移 $\zeta_c$ 不改变目标。不同类上的得分不在同一个尺度上。
2. 截断 $z$ 把生成样本拉向每个类的高密度质心，模仿**最近质心原型基线**：**类别对齐和精确率上升**，而**逐类召回率下降**，**FD 变差（增大）**。
:::
:::

::: {.slide title="概念检查：条件评论家与指标（续）（Concept Check: Conditional Critics and Metrics (cont.)）"}
[检查你的理解]{.kicker}

3. **事后把评论家当作分类器：** 为什么当生成器收敛（$q(\cdot \mid c) \to p(\cdot \mid c)$）时，平移校正后的最优条件评论家 $D^\star(x, c) = \log(p(x \mid c)/q(x \mid c))$ 的分类准确率必须掉到随机猜测（$1/10$）？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. 由贝叶斯法则，$D^\star(x, c) - D^\star(x, c')$ $= \log \frac{p(c \mid x)}{p(c' \mid x)} - \log \frac{q(c \mid x)}{q(c' \mid x)}$。当 $q(\cdot \mid c) \to p(\cdot \mid c)$ 时，生成后验与真实后验吻合，$D^\star(x, c)$ 对每一个类 $c$ 都趋于 $0$。
:::
:::

::: {.slide title="小结：条件生成对抗网络与评估（Summary: Conditional GANs and Evaluation）"}
[要点]{.kicker}

| 组成部分 / 指标 | 数学形式 | 关键不变性或盲区 | 在条件生成对抗网络里的实际作用 |
| :--- | :--- | :--- | :--- |
| **条件对数损失博弈** | $\max_D V = \mathbb{E}_c[2\,\mathrm{JS}(p(\cdot \mid c), q(\cdot \mid c))] - 2\log 2$ | 最优评论家 $D^\star(x, c) = \log \frac{p(x \mid c)}{q(x \mid c)}$ | 匹配每一个条件切片 $q(\cdot \mid c) = p(\cdot \mid c)$ |
| **特征调制层** | $\mathrm{Modulate}(h, c) = a(c) \odot h + b(c)$ | 初始化 $a = \mathbf{1}, b = \mathbf{0}$（恒等）；稀疏的行梯度 | 在每一个生成器块注入类别、文本描述或时间步 |
| **投影评论家头** | $D(x, c) = e_c^\top \phi(x) + \psi_0(x)$, $\;e_c = u_c - w_c$ | 由 $\log\frac{p(c \mid x)}{q(c \mid x)} + \log\frac{p(x)}{q(x)}$ 导出 | 无偏的条件评论家（避开 AC-GAN 的熵偏差） |
| **同类 RpGAN 配对** | $-\mathbb{E}_c[\log\sigma(D(x, c) - D(x', c))]$ | 对逐类平移 $D(x, c) + \zeta_c$ 不变 | 监测留出的类内成对准确率 $\hat{P}(D(x,c) > D(x',c))$ |
| **裁判对齐与精确率** | $\hat{P}(\text{referee}(G(z, c)) = c)$ 与 3 近邻真实球覆盖 | 对类内坍塌看不见（奖赏原型） | 度量是否服从类别，以及逐样本真实感 |
| **逐类 3 近邻召回率与 FD** | 类 $c$ 的真实测试集落进生成球的比例 | 对样本集大小 $n$ 敏感 | 检出类内模式丢弃和原型坍塌 |
:::
