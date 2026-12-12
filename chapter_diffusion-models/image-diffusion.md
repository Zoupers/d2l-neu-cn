# 用于图像的扩散（Diffusion for Images）
:label:`sec_diffusion-images`

:numref:`sec_diffusion-gaussian-paths` 与 :numref:`sec_diffusion-integration` 的速度（velocity）回归、概率流常微分方程（probability-flow ODE）和祖先链（ancestral chain），在任意维 $d$ 都适用。从平面（$d = 2$）放大到 $28 \times 28$ 的 Fashion-MNIST 图像（$d = 784$），要引入四件实际的构件：

1. **架构：** 多分辨率的 U-Net :cite:`Ronneberger.Fischer.Brox.2015,ho2020denoising`，用粗的 $7 \times 7$ 瓶颈（bottleneck）抓住全局图像结构，用全分辨率的跳跃连接（skip connection）保住细的空间细节，并在每个残差块（residual block）里以时间嵌入与类别嵌入（embedding）为条件。
2. **训练配方：** 对模型参数（parameter）做指数移动平均（exponential moving average, EMA），训练（training）时随机做*标签暂退*（label dropout），使同一个网络既学到条件（conditional）速度场，也学到无条件（unconditional）速度场。
3. **评估：** 领域分类器（domain classifier）抽出的真实特征（feature）分布与生成特征分布之间的 Fréchet 距离（Fréchet distance, FD） :cite:`Heusel.Ramsauer.Unterthiner.ea.2017`，对照其有限样本参考下限（reference floor）来校准。
4. **引导：** *无分类器引导*（classifier-free guidance, CFG） :cite:`Dhariwal.Nichol.2021,Ho.Salimans.2022` 沿条件预测与无条件预测之差外推，用样本多样性换类别典型性（typicality）。

我们在 Fashion-MNIST 上实现并度量这四件，用的是一个 120 万参数、单块图形处理器（graphics processing unit, GPU）就能训练的 U-Net。

```{.python .input #image-diffusion-diffusion-models-for-images}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #image-diffusion-diffusion-models-for-images}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #image-diffusion-diffusion-for-images-1}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

## 去噪 U-Net（The Denoising U-Net）

### 跳跃、分辨率与时间嵌入（Skips, Resolutions and the Time Embedding）

:numref:`sec_diffusion-gaussian-paths` 的网络 `TimeMLP` 读入一个点和一个时间，返回同样大小的一个点。图像网络守着这个约定：进去的是含噪图像 $\mathbf{x}_t$ 和时间 $t$，出来的是同样形状的预测，这里是速度。卷积（convolution）适合图像，可是在全分辨率上堆一叠 $3 \times 3$ 卷积，每个输出像素就只依赖输入的一小窗；而噪声高的时候，网络必须凭整张图像判断一团模糊是鞋还是包。

U-Net 在若干个分辨率上工作。编码器（encoder）把分辨率减半两次，从 $28 \times 28$ 到 $14 \times 14$ 再到 $7 \times 7$，并把通道（channel）从 64 加倍一次到 128，于是底部的 $3 \times 3$ 卷积能看到图像的大部分；解码器（decoder）再上采样（up-sampling）回 $28 \times 28$。单靠瓶颈会丢掉细部，袖边或者运动鞋上的条纹，因此每个分辨率上的解码器还收到编码器在该分辨率的特征，拼到自己的特征上。这些*跳跃连接*给网络以 U 形（:numref:`fig_diffusion-unet`）。Ronneberger 等人设计它，是为了分割显微镜图像里的结构，那项任务要求每个像素一个标签：输出与输入一样大，既依赖整张图像，也依赖每个像素处的细节。去噪器（denoiser）要的也是这个。

![本节的 U-Net。两个下采样（down-sampling）阶段，瓶颈在 $7 \times 7$，两个上采样阶段，跳跃连接在同一分辨率上把编码器特征拼到解码器特征上。时间和类别标签被嵌入，经过一个小的多层感知机（multilayer perceptron, MLP），再加进每一个块。](../img/mdl-diffusion-unet.svg)
:label:`fig_diffusion-unet`

一个网络在每一个噪声水平（noise level）上去噪，而最好的预测随水平改变：靠近 $t = 0$ 时干净图像几乎就是输入，在 $t = 1$ 只能猜成许多图像的平均。因此时间进入每一个块。`d2l.time_embedding`（:numref:`sec_diffusion-denoising`）把 $t$ 映到 64 个频率上的正弦与余弦，频率从每单位时间 1 弧度到 64 弧度按几何间距排开。这就是 :numref:`sec_positional-information` 的位置编码（positional encoding）那种构造，只是频率为 0 到 1 之间的时间而选，不是为多达数千的位置，于是相邻的噪声水平得到明显不同的特征。一个两层 MLP 把它们变成一个向量，每个块再把这个向量的一个学到的投影加到自己的特征图（feature map）上，每个通道一个偏置（bias）。

每个块做两次带组归一化（group normalization, GroupNorm）的 $3 \times 3$ 卷积，在两次之间加上条件嵌入的一个投影，并在两者外围留一条残差连接（residual connection）。组归一化在一张图像内部、按通道分组计算统计量，因此与批量归一化（batch normalization）不同，它不会把处在不同噪声水平上的图像的统计量混在一起。

:begin_tab:`jax`
`d2l.Conv` 是 `nnx.Conv`，权重（weight）和偏置取自 $U(-a, a)$，$a = 1/\sqrt{\textrm{fan-in}}$，与 `d2l.Linear` 对全连接层（dense layer）的做法一样，用来替换 Flax 默认的 LeCun 正态权重和零偏置。
:end_tab:

```{.python .input #image-diffusion-skips-resolutions-and-the-time-embedding-1}
%%tab pytorch
class UNetBlock(nn.Module):  #@save
    """Two 3x3 convolutions with group norm, a residual, and an embedding."""
    def __init__(self, c_in, c_out, emb_dim=None):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, c_in)
        self.conv1 = nn.Conv2d(c_in, c_out, 3, padding=1)
        self.emb = nn.Linear(emb_dim, c_out) if emb_dim else None
        self.norm2 = nn.GroupNorm(8, c_out)
        self.conv2 = nn.Conv2d(c_out, c_out, 3, padding=1)
        self.skip = (nn.Conv2d(c_in, c_out, 1) if c_in != c_out
                     else nn.Identity())

    def forward(self, x, emb=None):
        h = self.conv1(F.silu(self.norm1(x)))
        if self.emb is not None:
            h = h + self.emb(emb)[:, :, None, None]
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)
```

```{.python .input #image-diffusion-skips-resolutions-and-the-time-embedding-1}
%%tab jax
class Conv(nnx.Conv):  #@save
    """nnx.Conv (kernel_size a tuple), all weights from U(+-1/sqrt(fan_in))."""
    def __init__(self, in_features, out_features, kernel_size, *, rngs,
                 **kwargs):
        a = (in_features * math.prod(kernel_size)) ** -0.5
        init = lambda key, shape, dtype=jnp.float32: jax.random.uniform(
            key, shape, dtype, -a, a)
        super().__init__(in_features, out_features, kernel_size,
                         kernel_init=init, bias_init=init, rngs=rngs,
                         **kwargs)

class UNetBlock(nnx.Module):  #@save
    """Two 3x3 convolutions with group norm, a residual, and an embedding."""
    def __init__(self, c_in, c_out, emb_dim=None, *, rngs):
        norm = lambda c: nnx.GroupNorm(c, num_groups=8, epsilon=1e-5,
                                       use_fast_variance=False, rngs=rngs)
        self.norm1, self.norm2 = norm(c_in), norm(c_out)
        self.conv1 = d2l.Conv(c_in, c_out, (3, 3), rngs=rngs)
        self.emb = d2l.Linear(emb_dim, c_out, rngs=rngs) if emb_dim else None
        self.conv2 = d2l.Conv(c_out, c_out, (3, 3), rngs=rngs)
        self.skip = (d2l.Conv(c_in, c_out, (1, 1), rngs=rngs)
                     if c_in != c_out else None)

    def __call__(self, x, emb=None):
        h = self.conv1(nnx.silu(self.norm1(x)))
        if self.emb is not None:
            h = h + self.emb(emb)[:, None, None, :]
        h = self.conv2(nnx.silu(self.norm2(h)))
        return h + (x if self.skip is None else self.skip(x))
```

U-Net 用两个步幅（stride）为 2 的卷积降到 $7 \times 7$，再用最近邻（nearest-neighbor）上采样回到每个跳跃连接的尺寸。

```{.python .input #image-diffusion-skips-resolutions-and-the-time-embedding-2}
%%tab pytorch
class UNet(nn.Module):  #@save
    """A small U-Net on an image x (n, c, h, w), times t (n,) and labels y.

    y = num_classes is the null label. cond (n, emb_dim), if given, is added
    to the time features; the flow map of the few-step section passes the
    embedding of its step size there. time_freqs: see time_embedding."""
    def __init__(self, ch=64, num_classes=None, in_channels=1,
                 out_channels=1, emb_dim=128, time_freqs=(1.0, 64.0)):
        super().__init__()
        self.emb_dim, self.num_classes = emb_dim, num_classes
        self.time_freqs = time_freqs
        self.label_emb = (nn.Embedding(num_classes + 1, emb_dim)
                          if num_classes else None)
        self.emb_mlp = d2l.make_mlp([emb_dim] * 3, nn.SiLU())
        self.inc = nn.Conv2d(in_channels, ch, 3, padding=1)
        self.down1 = UNetBlock(ch, ch, emb_dim)                   # 28 x 28
        self.pool1 = nn.Conv2d(ch, ch, 3, stride=2, padding=1)    # 14 x 14
        self.down2 = UNetBlock(ch, 2 * ch, emb_dim)
        self.pool2 = nn.Conv2d(2 * ch, 2 * ch, 3, stride=2, padding=1)  # 7 x 7
        self.mid = UNetBlock(2 * ch, 2 * ch, emb_dim)
        self.up1 = UNetBlock(4 * ch, ch, emb_dim)                 # 14 x 14
        self.up0 = UNetBlock(2 * ch, ch, emb_dim)                 # 28 x 28
        self.outc = nn.Sequential(nn.GroupNorm(8, ch), nn.SiLU(),
                                  nn.Conv2d(ch, out_channels, 3, padding=1))

    def forward(self, x, t, y=None, cond=None):
        emb = d2l.time_embedding(t, self.emb_dim, self.time_freqs)
        if y is not None:
            emb = emb + self.label_emb(y)
        if cond is not None:
            emb = emb + cond
        emb = self.emb_mlp(emb)
        up = lambda h, skip: torch.cat([F.interpolate(
            h, size=skip.shape[-2:], mode='nearest-exact'), skip], 1)
        h1 = self.down1(self.inc(x), emb)
        h2 = self.down2(self.pool1(h1), emb)
        h = self.mid(self.pool2(h2), emb)
        h = self.up1(up(h, h2), emb)  # skip connection
        h = self.up0(up(h, h1), emb)  # skip connection
        return self.outc(h)
```

```{.python .input #image-diffusion-skips-resolutions-and-the-time-embedding-2}
%%tab jax
class UNet(nnx.Module):  #@save
    """A small U-Net on an image x (n, h, w, c), times t (n,) and labels y.

    y = num_classes is the null label. cond (n, emb_dim), if given, is added
    to the time features; the flow map of the few-step section passes the
    embedding of its step size there. time_freqs: see time_embedding."""
    def __init__(self, ch=64, num_classes=None, in_channels=1,
                 out_channels=1, emb_dim=128, time_freqs=(1.0, 64.0), *,
                 rngs):
        self.emb_dim, self.num_classes = emb_dim, num_classes
        self.time_freqs = time_freqs
        init = nnx.initializers.normal(1.0)  # N(0, 1), as in PyTorch
        self.label_emb = (nnx.Embed(num_classes + 1, emb_dim, rngs=rngs,
                                    embedding_init=init)
                          if num_classes else None)
        self.emb_mlp = d2l.make_mlp([emb_dim] * 3, nnx.silu, rngs=rngs)
        conv = lambda a, b, **kw: d2l.Conv(a, b, (3, 3), rngs=rngs, **kw)
        self.inc = conv(in_channels, ch)
        self.down1 = UNetBlock(ch, ch, emb_dim, rngs=rngs)        # 28 x 28
        self.pool1 = conv(ch, ch, strides=2, padding=1)           # 14 x 14
        self.down2 = UNetBlock(ch, 2 * ch, emb_dim, rngs=rngs)
        self.pool2 = conv(2 * ch, 2 * ch, strides=2, padding=1)   # 7 x 7
        self.mid = UNetBlock(2 * ch, 2 * ch, emb_dim, rngs=rngs)
        self.up1 = UNetBlock(4 * ch, ch, emb_dim, rngs=rngs)      # 14 x 14
        self.up0 = UNetBlock(2 * ch, ch, emb_dim, rngs=rngs)      # 28 x 28
        self.norm = nnx.GroupNorm(ch, num_groups=8, epsilon=1e-5,
                                  use_fast_variance=False, rngs=rngs)
        self.outc = conv(ch, out_channels)

    def __call__(self, x, t, y=None, cond=None):
        emb = d2l.time_embedding(t, self.emb_dim, self.time_freqs)
        if y is not None:
            emb = emb + self.label_emb(y)
        if cond is not None:
            emb = emb + cond
        emb = self.emb_mlp(emb)
        up = lambda h, skip: jnp.concatenate([jax.image.resize(
            h, h.shape[:1] + skip.shape[1:3] + h.shape[3:], 'nearest'),
            skip], -1)
        h1 = self.down1(self.inc(x), emb)
        h2 = self.down2(self.pool1(h1), emb)
        h = self.mid(self.pool2(h2), emb)
        h = self.up1(up(h, h2), emb)  # skip connection
        h = self.up0(up(h, h1), emb)  # skip connection
        return self.outc(nnx.silu(self.norm(h)))
```

这样的网络把参数放在哪里，计算又发生在哪里？$3 \times 3$ 卷积在任何分辨率上权重都相同，但每个像素都要算一次，因此同一层在 $28 \times 28$ 上的代价是 $7 \times 7$ 上的十六倍。我们按全分辨率 64 个通道、十个类别来建这个网络，并在每个分辨率上把参数和算术量都数一遍。

```{.python .input #image-diffusion-skips-resolutions-and-the-time-embedding-3}
%%tab pytorch
torch.manual_seed(0)
dev = d2l.try_gpu()
net = UNet(ch=64, num_classes=10).to(dev)
levels = {28: ['inc', 'down1', 'up0', 'outc'], 14: ['pool1', 'down2', 'up1'],
          7: ['pool2', 'mid']}  # the blocks whose output has each size
for side, names in levels.items():
    params = [p for n in names for p in getattr(net, n).parameters()]
    kernels = sum(p.numel() for p in params if p.dim() == 4)  # convolutions
    print(f'{side} x {side}: {sum(p.numel() for p in params):,} parameters, '
          f'{kernels * side ** 2 / 1e6:.0f}M multiply-adds per image')
print(f'total: {d2l.num_params(net):,} parameters')
```

```{.python .input #image-diffusion-skips-resolutions-and-the-time-embedding-3}
%%tab jax
net = UNet(ch=64, num_classes=10, rngs=nnx.Rngs(0))
levels = {28: ['inc', 'down1', 'up0', 'norm', 'outc'],
          14: ['pool1', 'down2', 'up1'], 7: ['pool2', 'mid']}
for side, names in levels.items():  # the blocks whose output has each size
    params = [p for n in names
              for p in jax.tree.leaves(nnx.state(getattr(net, n), nnx.Param))]
    kernels = sum(p.size for p in params if p.ndim == 4)  # convolutions
    print(f'{side} x {side}: {sum(p.size for p in params):,} parameters, '
          f'{kernels * side ** 2 / 1e6:.0f}M multiply-adds per image')
print(f'total: {d2l.num_params(net):,} parameters')
```

较低的两层握着五分之四的参数，算术量只占五分之二；全分辨率那一层参数占六分之一，算术量却超过一半。在 $7 \times 7$，瓶颈用 38% 的权重只摊到 8% 的乘加（multiply-add）。低分辨率上的深度很便宜，所以 U-Net 把最宽的层放在底部。网络求值一次大约要两亿五千万次乘加。数一个样本要多少次求值时，这个数要记在心里。

这是一个故意从简的 U-Net。它的 120 万参数，是 :citet:`ho2020denoising` 那个 CIFAR-10 模型 3570 万参数的三十分之一。那个模型用四个分辨率，每个分辨率两个残差块，并在 $16 \times 16$ 加上自注意力（self-attention）和暂退法；它公开的代码还把每个块的最后一个卷积在初始化（initialization）时设为零，使每个块一开始就等于自己的跳跃支路（skip path）。这些我们都不用，下面的样本仍然是认得出来的衣物。自 2024 年以来，多数新的大型图像生成器已经用压缩图像的图像块（patch）上的 Transformer 换掉 U-Net，条件是文本提示（prompt）而不是类别（:numref:`sec_diffusion-latent`）；本节其余内容原样沿用。

### 按类别调节（Conditioning on a Class）

类别标签是又一个输入，而 U-Net 已经有放这种输入的地方：每个块加到自己特征上的那个嵌入。一张表为每个类别提供一个学到的向量，在 MLP 之前加到时间特征上。这张表多出一行，*空标签*（null label）$\varnothing$（这里的索引是 10），表示「未给出类别」。

训练时我们以概率 $0.1$ 把每个标签换成空标签，这一步叫做*标签暂退*。同一个网络于是学到两个预测：$\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, c)$，即类别 $c$ 的图像的速度，以及 $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, \varnothing)$，即整个 Fashion-MNIST 的速度，十个例子里用一个来训练。为什么要教网络忽略给它的标签？本节末尾的引导（:numref:`subsec_diffusion-images-guided`）需要无标签的预测，作为有标签预测的基线（baseline），而标签暂退在同一个网络里几乎不花代价就把它提供出来。:citet:`Ho.Salimans.2022` 发现暂退率 $0.1$ 和 $0.2$ 比 $0.5$ 更好：基线需要的数据，比它所服务的那些预测更少。

采样器（sampler）积分的场只含 $(\mathbf{x}, t)$。`conditional` 固定一个批量（batch）的标签 $c$，把网络变成场 $(\mathbf{x}, t) \mapsto \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t, c)$。

```{.python .input #image-diffusion-conditioning-on-a-class}
%%tab pytorch, jax
def conditional(net, c):  #@save
    """The field (x, t) -> net(x, t, c) with the labels c fixed."""
    return lambda x, t: net(x, t, c)
```

## 训练与采样（Training and Sampling）

### 损失与代价（The Loss and the Cost）

损失（loss）就是 :numref:`sec_diffusion-gaussian-paths` 的那个，只是把点换成图像。我们抽一张干净图像 $\mathbf{x}_0$，落在 $[-1, 1]$ 里，连同它的标签；再抽一个时间 $t$，在 $[0, 1]$ 上均匀，以及噪声 $\boldsymbol{\epsilon}$，并在线性路径（linear path）上形成 $\mathbf{x}_t = (1 - t)\, \mathbf{x}_0 + t\, \boldsymbol{\epsilon}$。网络的输出回归到条件速度 $\boldsymbol{\epsilon} - \mathbf{x}_0$，平方误差（squared error）在像素上取平均。唯一的增添是标签暂退，由 `batch_fn` 作用到每个 128 张图像的批量上。

```{.python .input #image-diffusion-one-trainer-1}
%%tab pytorch
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()
path = d2l.GaussianPath.linear()

def batch_fn():
    i = torch.randint(0, len(X), (128,), device=X.device)
    drop = torch.rand(128, device=X.device) < 0.1   # label dropout
    return X[i], torch.where(drop, 10, y[i])        # 10 is the null label

def loss_fn(net, batch):
    x0, c = batch
    t, eps = torch.rand(len(x0), device=x0.device), torch.randn_like(x0)
    x_t = path.sample(x0, t, eps)
    return ((net(x_t, t, c) - path.target('velocity', x0, eps, t)) ** 2).mean()
```

```{.python .input #image-diffusion-one-trainer-1}
%%tab jax
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()
path = d2l.GaussianPath.linear()

def batch_fn(key):
    k1, k2 = jax.random.split(key)
    i = jax.random.randint(k1, (128,), 0, len(X))
    drop = jax.random.uniform(k2, (128,)) < 0.1     # label dropout
    return X[i], jnp.where(drop, 10, y[i])          # 10 is the null label

def loss_fn(net, batch, key):
    x0, c = batch
    k1, k2 = jax.random.split(key)
    t, eps = jax.random.uniform(k1, (len(x0),)), jax.random.normal(k2, x0.shape)
    x_t = path.sample(x0, t, eps)
    return ((net(x_t, t, c) - path.target('velocity', x0, eps, t)) ** 2).mean()
```

`d2l.train_regression`（:numref:`sec_diffusion-denoising`）在这个损失上跑 Adam，返回训练好的网络、其权重的移动平均，以及损失。我们用常数学习率（learning rate）$10^{-3}$，更新 15,000 次；:citet:`ho2020denoising` 用 $2 \cdot 10^{-4}$ 训练了 800,000 次更新，是我们的五十倍以上。

训练是本节里更便宜的部分。它把 $15{,}000 \times 128
\approx 1.9$ 百万张图像前向并反向地送过网络。下面抽的样本，有的每张一千步，大约要两千万次求值：算术量是训练的三倍半，其中一次反向传播（backward pass）计成两次前向传播（forward pass）。从扩散模型里抽样本，可以比教会它去抽更贵，本章其余很大一部分就是在谈怎样把这个代价降下来。在一块 RTX 4090 上，本节不到一小时跑完；在 CPU 上要许多个小时。没有 GPU 的读者可以只评估 1,000 个样本，而不是 5,000 个，并对照我们下面算出的、1,000 张图像处的参考值（reference value）来读这个结果。

```{.python .input #image-diffusion-one-trainer-2}
%%tab pytorch
num_steps = 15_000
net, ema, losses = d2l.train_regression(net, loss_fn, batch_fn, num_steps)
d2l.plot(torch.arange(100, num_steps + 1, 100),
         losses.reshape(-1, 100).mean(1).cpu(), 'update', 'loss', yscale='log')
```

```{.python .input #image-diffusion-one-trainer-2}
%%tab jax
num_steps = 15_000
net, ema, losses = d2l.train_regression(net, loss_fn, batch_fn, num_steps,
                                        jax.random.key(0))
d2l.plot(jnp.arange(100, num_steps + 1, 100),
         losses.reshape(-1, 100).mean(1), 'update', 'loss', yscale='log')
```

每像素的损失，按 100 次更新分成的块取平均，从大约 0.5 降到大约 0.2，大半发生在前一千次更新之内。它在远高于零的地方平下来，因为它的底是速度目标的条件方差（conditional variance）（:numref:`sec_diffusion-gaussian-paths`）：$t$ 大时，许多干净图像都与同一张含噪图像相容。

### 样本与预测（Samples and Predictions）

要采样，`d2l.make_pred`（:numref:`sec_diffusion-integration`）把一个场变成干净图像与噪声的预测器，`d2l.ode_sample` 把概率流常微分方程从 $t = 1$ 积分到 $t = 0$，这里用 50 步 Euler。`generate` 把场当作参数，默认是 `conditional`；引导会传入另一个。它抽 $n$ 张图像，第 $i$ 张属于类别 $i \bmod 10$，分成若干块。初始噪声来自一个种子（seed），除非另作说明就是 0，因此种子相同的两次调用，差别只在我们在其间改动的东西。

```{.python .input #image-diffusion-one-trainer-3}
%%tab pytorch
euler50 = lambda pred, x: d2l.ode_sample(pred, x, path.sigma_bars(50))

def generate(model, field=conditional, sampler=euler50, n=5000, chunk=500,
             seed=0):
    """n samples of field(model, c) from the noise of a seed; the i-th
    requests class i % 10."""
    gen = torch.Generator(dev).manual_seed(seed)
    z = torch.randn(n, 1, 28, 28, device=dev, generator=gen)
    c = torch.arange(n, device=z.device) % 10
    out = [sampler(d2l.make_pred(field(model, c_k), path, 'velocity'), z_k)
           for z_k, c_k in zip(z.split(chunk), c.split(chunk))]
    return torch.cat(out).clamp(-1, 1)

names = d2l.FashionMNIST().text_labels(range(10))
d2l.show_gray(generate(ema, n=40), 4, 10, titles=names + [''] * 30);
```

```{.python .input #image-diffusion-one-trainer-3}
%%tab jax
euler50 = lambda pred, x, key: d2l.ode_sample(pred, x, path.sigma_bars(50))

@nnx.jit(static_argnums=(1, 5))  # Python functions: one trace for each
def sample_chunk(model, field, c, z, key, sampler):
    return sampler(d2l.make_pred(field(model, c), path, 'velocity'), z, key)

def generate(model, field=conditional, sampler=euler50, n=5000, chunk=500,
             seed=0):
    """n samples of field(model, c) from the noise of a seed; the i-th
    requests class i % 10."""
    kz, ks = jax.random.split(jax.random.key(seed))
    z, c = jax.random.normal(kz, (n, 28, 28, 1)), jnp.arange(n) % 10
    out = [sample_chunk(model, field, c[i:i + chunk], z[i:i + chunk],
                        jax.random.fold_in(ks, i), sampler)
           for i in range(0, n, chunk)]
    return jnp.concatenate(out).clip(-1, 1)

names = d2l.FashionMNIST().text_labels(range(10))
d2l.show_gray(generate(ema, n=40), 4, 10, titles=names + [''] * 30);
```

每一列是同一个类别的四个样本。多数认得出来是所要求的类别，形状、花纹和深浅各不相同；有些走了形，衬衫、套头衫和外套难以分辨，真实图像里也是如此。

采样器在每一个噪声水平上都问网络同一个问题：这张图背后是哪一张干净图像？为了看出它在每个水平上还能回答什么，下面第一行把一张测试图像——一只踝靴——在线性路径的六个时刻上加噪。第二行是网络在给定标签时，于每个时刻所隐含的干净图像 $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t, c)$。第二行的两端我们都能事先说出来。$t = 0$ 时输入就是这张图像。$t = 1$ 时它是纯噪声，而用平方误差训练的网络，预测的是在剩下的信息——标签——条件下的后验均值（posterior mean）（:numref:`sec_diffusion-denoising`）：该类别的平均训练图像。印出的前两行，给出每个 $\hat{\mathbf{x}}_0$ 相对这张图像、以及相对那个平均的逐像素均方根（root-mean-square）距离。

第三行转到采样器本身。它从新的噪声出发，用 `euler50` 的 50 步 Euler 走向一只踝靴，并在 $t = 1, 0.8, \ldots, 0.2$ 记下沿途网络所隐含的干净图像。$t = 0$ 这一列是完成的样本，印出的最后一行给出每个预测到它的距离。

```{.python .input #image-diffusion-one-trainer-4}
%%tab pytorch
torch.manual_seed(0)
ts = torch.linspace(0, 1, 6, device=dev)
x0, c = X_test[:1].expand(6, -1, -1, -1), y_test[:1].expand(6)
x_t = path.sample(x0, ts, torch.randn_like(x0[:1]).expand_as(x0))
with torch.no_grad():
    x0_hat = path.x0_eps('velocity', ema(x_t, ts, c), x_t, ts)[0]
rms = lambda a, b: ((a - b) ** 2).mean((1, 2, 3)).sqrt().tolist()
for name, ref in (('image', x0), ('class mean', X[y == c[0]].mean(0))):
    print(f'RMS from the {name}:', ' '.join(f'{e:.2f}' for e in rms(x0_hat, ref)))
x, grid, traj = torch.randn_like(x0[:1]), torch.linspace(1, 0, 51), []
with torch.no_grad():  # one sample of the class: 50 Euler steps from noise
    for i in range(50):
        t = grid[i].item()
        u = ema(x, torch.full((1,), t, device=dev), c[:1])
        if i % 10 == 0:                        # t = 1.0, 0.8, ..., 0.2
            traj.append(x - t * u)             # its predicted clean image
        x = x + (grid[i + 1].item() - t) * u
traj = torch.cat([x] + traj[::-1])             # from t = 0 (the sample) to 1
print('RMS from the sample:', ' '.join(f'{e:.2f}' for e in rms(traj, x)))
d2l.show_gray(torch.cat([x_t, x0_hat, traj]), 3, 6,
              titles=[f't = {t:.1f}' for t in ts.tolist()] + [''] * 12);
```

```{.python .input #image-diffusion-one-trainer-4}
%%tab jax
ts = jnp.linspace(0, 1, 6)
x0, c = jnp.repeat(X_test[:1], 6, 0), jnp.repeat(y_test[:1], 6)
eps = jax.random.normal(jax.random.key(1), x0[:1].shape)
x_t = path.sample(x0, ts, jnp.repeat(eps, 6, 0))
x0_hat = path.x0_eps('velocity', ema(x_t, ts, c), x_t, ts)[0]
rms = lambda a, b: jnp.sqrt(((a - b) ** 2).mean((1, 2, 3))).tolist()
for name, ref in (('image', x0), ('class mean', X[y == c[0]].mean(0))):
    print(f'RMS from the {name}:', ' '.join(f'{e:.2f}' for e in rms(x0_hat, ref)))
x = jax.random.normal(jax.random.key(2), x0[:1].shape)
grid, traj = jnp.linspace(1, 0, 51), []
for i in range(50):  # one sample of the class: 50 Euler steps from noise
    t = float(grid[i])
    u = ema(x, jnp.full((1,), t), c[:1])
    if i % 10 == 0:                            # t = 1.0, 0.8, ..., 0.2
        traj.append(x - t * u)                 # its predicted clean image
    x = x + (float(grid[i + 1]) - t) * u
traj = jnp.concatenate([x] + traj[::-1])       # from t = 0 (the sample) to 1
print('RMS from the sample:', ' '.join(f'{e:.2f}' for e in rms(traj, x)))
d2l.show_gray(jnp.concatenate([x_t, x0_hat, traj]), 3, 6,
              titles=[f't = {t:.1f}' for t in ts.tolist()] + [''] * 12);
```

两端都如所料：在 $t = 1$，预测落在平均踝靴的 0.07 以内，离这张图像则超过 0.4。中间，网络比我们的眼睛看得更清楚。在 $t = 0.6$，噪声里很难找到这只靴子，预测却仍有它的轮廓，离这只靴子不到 0.2，离平均的那只则超过 0.4。细节先消失，轮廓最后才消失。

采样器按相反的顺序访问这些水平，第三行显示这个顺序做了什么。在 $t = 1$，预测是模糊的平均靴子，离它将要变成的样本有 0.3 到 0.4。到 $t = 0.6$，它与那个样本相距 0.12 到 0.14，而且已经有了最终的轮廓，而计算它所用的图像仍是六成噪声、四成靴子。剩下的步把边缘削尖，并加上阴影和纹理。样本早早定下形状，很晚才定下表面；练习 :exref:`ex_image-diffusion-guidance-interval` 会用到这一点。

### 移动平均（The Moving Average）

我们从 `ema` 采样，它是权重的移动平均，而不是最后一次更新的权重。学习率恒定时，Adam 的迭代并不安定：每次更新都带着自己小批量（minibatch）的噪声，于是迭代在一块好区域周围的一团云里游走，而近期迭代的平均更靠近它的中心 :cite:`Polyak.Juditsky.1992`。`d2l.EMA`（:numref:`sec_dcgan`）保持一份指数移动平均。每次更新之后，它把平均朝当前权重挪一小步，

$$\bar{\boldsymbol{\theta}} \leftarrow \bar{\boldsymbol{\theta}} + \big(1 - 2^{-1/n_{1/2}}\big)\, (\boldsymbol{\theta} - \bar{\boldsymbol{\theta}}),$$

于是 $n_{1/2}$ 次更新之前的权重，分量只有当前权重的一半；$n_{1/2}$ 就是*半衰期*（half-life）。我们取 $n_{1/2} = 1000$，每次更新合上差距的 0.07%。论文和程序库指定的是*衰减*（decay）$2^{-1/n_{1/2}}$，这里是 0.9993，所以换算一下有帮助。

半衰期得跟这次训练相配。太短，平均就留着最后几步的噪声；太长，它会伸回到仍远离好区域的早期权重。:citet:`ho2020denoising` 用的衰减是 0.9999，在 800,000 次的训练里半衰期大约是 7,000 次更新。一旦有了度量，平均到底帮了多少，就是我们要测的第一件事。

## 度量样本质量（Measuring Sample Quality）

### 学到特征中的 Fréchet 距离（Fréchet Distance in Learned Features）

四十个样本排成的网格，能看出样本是否像样。它说不出 5,000 个样本的多样性对不对，包是不是太多、凉鞋是不是太少，也说不出两个看起来都不错的模型哪一个更好。为此我们需要一个数，来比较样本的分布和真实图像的分布。

像素不是做这种比较的合适空间：把一只运动鞋平移两个像素，图像在欧氏距离（Euclidean distance）上移动很远，画面却没有变。因此我们在分类器的特征空间里比较图像，内容相近的图像在那里靠得很近。:citet:`Heusel.Ramsauer.Unterthiner.ea.2017` 的 *Fréchet 距离*给真实图像与生成图像的特征各拟合一个高斯（Gaussian）$\mathcal{N}(\boldsymbol{\mu}_p, \boldsymbol{\Sigma}_p)$ 与 $\mathcal{N}(\boldsymbol{\mu}_q, \boldsymbol{\Sigma}_q)$，并报告二者之间的平方 Wasserstein-2 距离（squared Wasserstein-2 distance），公式见 :numref:`sec_dcgan`：

$$\mathrm{FD} = \|\boldsymbol{\mu}_p - \boldsymbol{\mu}_q\|^2 + \mathrm{tr}\Big(\boldsymbol{\Sigma}_p + \boldsymbol{\Sigma}_q - 2\big(\boldsymbol{\Sigma}_p^{1/2} \boldsymbol{\Sigma}_q \boldsymbol{\Sigma}_p^{1/2}\big)^{1/2}\Big).$$
:eqlabel:`eq_diffusion-fd`

第一项在平均样本不同于平均真实图像时变大，例如某个类别生成得太频繁；第二项在散布不同时变大，例如生成的外套全都一个样子。两项都只有在两个高斯重合时才消失。

发表出来的分数叫做 FID，用的是在 ImageNet 上训练的 Inception 网络的特征。与 :numref:`sec_dcgan` 一样，我们改为训练自己的：`d2l.FeatureCNN`（:numref:`subsec_utils_feature_cnn`），一个有 128 个特征的小型卷积分类器，在 Fashion-MNIST 上训练 15 轮（epoch），灰度通道重复三次。因为特征网络是我们自己的，我们把这个分数叫做 FD，绝不拿它和发表的数值比较。`fashion_feature_cnn` 训练它，`fd_features` 计算图像的特征，一次 1,000 张；网络的头（head）给每张图像指定一个类别。

```{.python .input #image-diffusion-fr-chet-distance-in-learned-features-1}
%%tab pytorch
def fashion_feature_cnn(X, y):  #@save
    """The feature network that judges Fashion-MNIST samples in this chapter."""
    cnn = d2l.FeatureCNN(resolution=28).to(X.device)
    d2l.train_feature_cnn(cnn, X.expand(-1, 3, -1, -1), y)
    return cnn

def fd_features(cnn, imgs):  #@save
    """Features of gray images (n, 1, 28, 28) in [-1, 1], on the CPU."""
    rgb = lambda x: x.clamp(-1, 1).expand(-1, 3, -1, -1)
    return d2l.batched(lambda x: cnn.features(rgb(x)), imgs).cpu()

cnn = fashion_feature_cnn(X, y)
f_test = fd_features(cnn, X_test)
c_test = cnn.head(f_test.to(dev)).argmax(1)
print(f'test accuracy {(c_test == y_test).float().mean():.3f}')
```

```{.python .input #image-diffusion-fr-chet-distance-in-learned-features-1}
%%tab jax
def fashion_feature_cnn(X, y):  #@save
    """The feature network that judges Fashion-MNIST samples in this chapter."""
    cnn = d2l.FeatureCNN(resolution=28, rngs=nnx.Rngs(0))
    d2l.train_feature_cnn(cnn, jnp.repeat(X, 3, -1), y)
    return cnn

@nnx.jit  #@save
def gray_features(cnn, x):
    """Features of gray images (n, 28, 28, 1), clipped to [-1, 1]."""
    return cnn.features(jnp.repeat(jnp.clip(x, -1, 1), 3, -1))

def fd_features(cnn, imgs):  #@save
    """Features of gray images (n, 28, 28, 1) in [-1, 1]."""
    return d2l.batched(lambda x: gray_features(cnn, x), imgs)

cnn = fashion_feature_cnn(X, y)
f_test = fd_features(cnn, X_test)
c_test = cnn.head(f_test).argmax(1)
print(f'test accuracy {(c_test == y_test).mean():.3f}')
```

特征网络把大约 93% 的测试图像分对，因此它的特征能把类别分开。`fd_and_agreement` 计算一组样本相对参考特征的 FD，以及它们的*类别一致率*（class agreement），即特征网络把样本分到所要求类别的比例。我们对照前 5,000 张测试图像，评估 5,000 个样本。

```{.python .input #image-diffusion-fr-chet-distance-in-learned-features-2}
%%tab pytorch
def fd_and_agreement(cnn, imgs, f_ref):
    """FD to the reference features, and the fraction of samples that the
    feature network assigns to the requested class i % 10."""
    f = fd_features(cnn, imgs)
    cls = cnn.head(f.to(imgs.device)).argmax(1)
    agree = (cls == torch.arange(len(imgs), device=cls.device) % 10)
    return d2l.fid_score(f, f_ref), agree.float().mean().item()

fd_ema, agree_ema = fd_and_agreement(cnn, generate(ema), f_test[:5000])
print(f'5,000 samples: FD {fd_ema:.2f}, class agreement {agree_ema:.3f}')
```

```{.python .input #image-diffusion-fr-chet-distance-in-learned-features-2}
%%tab jax
def fd_and_agreement(cnn, imgs, f_ref):
    """FD to the reference features, and the fraction of samples that the
    feature network assigns to the requested class i % 10."""
    f = fd_features(cnn, imgs)
    agree = (cnn.head(f).argmax(1) == jnp.arange(len(imgs)) % 10).mean()
    return d2l.fid_score(f, f_ref), float(agree)

fd_ema, agree_ema = fd_and_agreement(cnn, generate(ema), f_test[:5000])
print(f'5,000 samples: FD {fd_ema:.2f}, class agreement {agree_ema:.3f}')
```

样本的 FD 大约是 0.8，特征网络把将近 90% 的样本分到它们所要求的类别。FD 为 0.8 算好吗？这个数取决于特征网络，也取决于图像的数目，单看它什么也说明不了；下一小节给出一把尺度。

### Fréchet 距离的参考值（A Reference Value for the Fréchet Distance）
:label:`subsec_diffusion-fd-reference`

两套真实图像的 FD 也是正的。它们的样本均值和协方差（covariance）因偶然而不同，:eqref:`eq_diffusion-fd` 的插入估计（plug-in estimate）向上有偏，主要偏在迹项，偏的量大致正比于 $1/n$，每套有 $n$ 张图像。为了看出这个量有多大，我们拿五套不相交的真实训练图像，去对照样本所用的参考集，也就是前 $n$ 张测试图像，分别在 $n = 1{,}000$ 和 $n = 5{,}000$ 上评估。我们把结果叫做该规模上 FD 的*参考值*。若偏差按 $1/n$ 走，5,000 张处的值应当大约是 1,000 张处的五分之一。旁边我们印出 :citet:`Binkowski.Sutherland.Arbel.ea.2018` 的核 Inception 距离（kernel inception distance, KID），它是同一批特征上、带三次核（kernel）的平方最大均值差异（maximum mean discrepancy）的无偏估计（:numref:`sec_dcgan`），对两套真实图像，它在每一个 $n$ 上的期望都是零。

```{.python .input #image-diffusion-reading-the-number-1}
%%tab pytorch, jax
f_real = fd_features(cnn, X[:25_000])  # five disjoint sets of 5,000
for n in (1000, 5000):
    sets = [f_real[i * n:(i + 1) * n] for i in range(5)]
    fd = np.array([float(d2l.fid_score(f, f_test[:n])) for f in sets])
    kid = np.array([float(d2l.kid_score(f, f_test[:n])) for f in sets])
    print(f'{n:,} real images, five sets: FD {fd.mean():.2f} '
          f'({fd.min():.2f} to {fd.max():.2f}), KID {kid.mean():.4f} '
          f'({kid.min():.4f} to {kid.max():.4f})')
```

预言成立：参考值在 1,000 张时略低于 0.9，在 5,000 张时约为 0.17，是前者的五分之一。KID 没有这种偏差，但它很吵：在 1,000 张时五个值散布在零的两侧，跨度大约几个百分之一，因此单看一个值说明不了什么；在 5,000 张时跨度大约千分之几。论文报告的是 FD，所以本章也报告 FD，并用比较而不是用公式来修正它的偏差。

本章其余部分只在图像数目相同、特征网络相同的时候比较 FD。它把 5,000 张图像上相差不到大约 0.05——五套真实集合的散布——的两个 FD 看成相等；在 1,000 张时这个散布是 0.15 到 0.2。后面几节在分数旁边印出参考值，当作*下限*，也就是一个完美生成器平均会达到的分数。

我们的样本大约是 0.8，在 5,000 张上大约是参考值的五倍；这段差距就是我们模型的误差。然而两套 1,000 张的真实图像彼此对照，分数也差不多这么大。不带图像数目的 Fréchet 距离没有意义。

有了尺度，就可以问移动平均帮了多少，以及一千步的采样器是否胜过五十步 Euler。这个一千步的采样器，就是 :numref:`sec_diffusion-integration` 的祖先链，跑在 :citet:`ho2020denoising` 的方差保持（variance-preserving）路径上。我们的网络是在线性路径上训练的，但这不要紧：`make_pred` 在网络自己的路径上找出信噪比（signal-to-noise ratio）相同的时刻，再重缩放，因此任何一个训练好的网络都能用于任何一条路径。比较是配对的：三个采样器都从同一份初始噪声出发，于是各次噪声抽取的差别进不了比较，我们再对三次抽取重复它。

```{.python .input #image-diffusion-reading-the-number-2}
%%tab pytorch
vp = d2l.GaussianPath.vp()
ancestral1000 = lambda pred, x: d2l.ancestral_sample(pred, x, vp, 1000)
```

```{.python .input #image-diffusion-reading-the-number-2}
%%tab jax
vp = d2l.GaussianPath.vp()
ancestral1000 = lambda pred, x, key: d2l.ancestral_sample(pred, x, vp, 1000,
                                                          key)
```

在三个共享的初始噪声种子上，我们现在用 `euler50` 从 EMA 权重生成 5,000 张图像，从原始的最终权重 `net` 再用 `euler50` 生成，并用 `ancestral1000` 从 EMA 权重生成，对照 `f_test[:5000]` 比较它们的 Fréchet 距离：

```{.python .input #image-diffusion-reading-the-number-3}
%%tab pytorch, jax
for seed in range(3):  # three draws of the initial noise
    fd = [fd_and_agreement(cnn, generate(model, sampler=sampler, seed=seed),
                           f_test[:5000])[0]
          for model, sampler in ((ema, euler50), (net, euler50),
                                 (ema, ancestral1000))]
    print(f'noise {seed}: Euler 50 average {fd[0]:.2f}, last weights '
          f'{fd[1]:.2f} ({fd[1] - fd[0]:+.2f}); chain with 1,000 steps '
          f'{fd[2]:.2f} ({fd[2] - fd[0]:+.2f})')
```

在这个网络上，最后一次更新的权重在每一次抽取里都比它们的平均更差，高出 0.4 到 0.6，而平均的 FD 在各次抽取之间只动几个百分之一。差多少，取决于最后一次更新碰巧落在它那团云的哪里，另一次训练会落在别处。对最后几千次更新取平均，对这种运气的依赖小得多，这就是要从它采样的理由。一千步的链比五十步 Euler 低 0.1 到 0.2，同样每一次抽取都是如此。它一次改了路径、采样器和步数，所以量到的是这三者合在一起，而不是其中单独哪一个。求值次数是二十倍，增益却不大，从此我们用五十步 Euler 来度量。

## 引导（Guidance）

### 得分上的 Bayes 法则（Bayes' Rule on Scores）

我们的条件样本已经有将近 90% 的时候属于自己的类别。有些不是：衬衫、套头衫和外套本来就难分辨。引言里的滑块还想要得更多，要一个比训练好的网络更紧跟标签的采样器。为了看出这样的采样器可以从哪里来，我们看标签对得分做了什么。时刻 $t$ 的 Bayes 法则写成 $p_t(\mathbf{x} \mid c) = p_t(\mathbf{x})\, p_t(c \mid \mathbf{x})
/ p(c)$，其中 $p_t(c \mid \mathbf{x})$ 是含噪图像 $\mathbf{x}$ 在时刻 $t$ 来自类别 $c$ 的一张干净图像的概率，而 $p(c)$ 在对数的梯度里消掉：

$$\nabla_{\mathbf{x}} \log p_t(\mathbf{x} \mid c) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) + \nabla_{\mathbf{x}} \log p_t(c \mid \mathbf{x}).$$
:eqlabel:`eq_diffusion-bayes-score`

类别的得分，是全体数据的得分，加上一个分类器对数概率的梯度。*分类器引导*（classifier guidance）
:cite:`Dhariwal.Nichol.2021` 用一个单独的分类器 $p_{\boldsymbol{\phi}}(c \mid \mathbf{x}, t)$ 提供第二项，并乘上一个*引导尺度*（guidance scale）$\gamma$：

$$\tilde{\mathbf{s}}(\mathbf{x}, t) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) + \gamma\, \nabla_{\mathbf{x}} \log p_{\boldsymbol{\phi}}(c \mid \mathbf{x}, t).$$
:eqlabel:`eq_diffusion-classifier-guidance`

$\gamma = 1$ 时这就是 Bayes 法则；:citet:`Dhariwal.Nichol.2021` 发现，$\gamma > 1$ 时样本与自己的类别符合得好得多。分类器必须在含噪图像上训练，因为采样器在 $\mathbf{x}_t$ 处求它的梯度，而干净图像的分类器给出的梯度没有意义。附录在一个一维混合上处理这条法则（:numref:`sec_mdl-ddim-guidance`）；练习 :exref:`ex_image-diffusion-clean-classifier-guide` 则在我们的图像上跑它。

### 无分类器引导（Classifier-Free Guidance）
:label:`subsec_diffusion-images-guided`

分类器引导需要第二个在含噪图像上训练的网络，它有自己的误差。:citet:`Ho.Salimans.2022` 改为把 :eqref:`eq_diffusion-bayes-score` 从右往左读：

$$\nabla_{\mathbf{x}} \log p_t(c \mid \mathbf{x}) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x} \mid c) - \nabla_{\mathbf{x}} \log p_t(\mathbf{x}).$$

分类器的梯度是条件得分与无条件得分之差，而用标签暂退训练的网络把两者都提供了。把它的两个得分 $\mathbf{s}_c$ 与 $\mathbf{s}_\varnothing$ 代入 :eqref:`eq_diffusion-classifier-guidance`，就得到引导得分 $\tilde{\mathbf{s}} = \mathbf{s}_\varnothing + \gamma(\mathbf{s}_c -
\mathbf{s}_\varnothing)$：这仍是分类器引导，只是分类器隐含在网络里。

我们的网络预测的是速度，不是得分，但在固定的点 $(\mathbf{x}, t)$ 上，速度是得分的仿射（affine）函数。在线性路径上，:numref:`sec_diffusion-gaussian-paths` 的词典（dictionary）给出

$$\mathbf{u}_t(\mathbf{x}) = -\frac{\mathbf{x} + t\, \nabla_{\mathbf{x}} \log p_t(\mathbf{x})}{1 - t}.$$

项 $-\mathbf{x}/(1-t)$ 不依赖于标签，而权重 $1 - \gamma$ 与 $\gamma$ 加起来等于一，因此它原样穿过这个组合，引导速度就是两个速度的同一个组合：

$$\tilde{\mathbf{u}}(\mathbf{x}, t) = \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing) + \gamma \big(\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t, c) - \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t, \varnothing)\big).$$
:eqlabel:`eq_diffusion-cfg`

`cfg` 计算这条规则。它在一个加倍的批量上求网络的值，图像一次带自己的标签、一次带空标签，因此一个有引导的样本每一步花费两次求值。在 $\gamma = 1$ 时规则退化为条件场，`cfg` 返回 `conditional(net, c)`，不再用批量的后一半。

```{.python .input #image-diffusion-classifier-free-guidance}
%%tab pytorch
def cfg(net, c, gamma):  #@save
    """Classifier-free guidance: (x, t) -> u + gamma (u_c - u), u unlabeled.

    gamma is a Python number; at gamma = 1 this is conditional(net, c)."""
    if gamma == 1:
        return d2l.conditional(net, c)
    null = torch.full_like(c, net.num_classes)
    def guided(x, t):  # one doubled batch: labeled, then unlabeled
        out_c, out = net(torch.cat([x, x]), torch.cat([t, t]),
                         torch.cat([c, null])).chunk(2)
        return out + gamma * (out_c - out)
    return guided
```

```{.python .input #image-diffusion-classifier-free-guidance}
%%tab jax
def cfg(net, c, gamma):  #@save
    """Classifier-free guidance: (x, t) -> u + gamma (u_c - u), u unlabeled.

    gamma is a Python number; at gamma = 1 this is conditional(net, c)."""
    if gamma == 1:
        return d2l.conditional(net, c)
    null = jnp.full_like(c, net.num_classes)
    def guided(x, t):  # one doubled batch: labeled, then unlabeled
        out_c, out = jnp.split(net(jnp.concatenate([x, x]),
                                   jnp.concatenate([t, t]),
                                   jnp.concatenate([c, null])), 2)
        return out + gamma * (out_c - out)
    return guided
```

这个仿射论证对词典的每一个目标都成立（练习 :exref:`ex_image-diffusion-equivalent-guidance`）。:citet:`Ho.Salimans.2022` 把规则写成 $(1 + w)\, \mathbf{u}_c - w\, \mathbf{u}_\varnothing$，因此他们的 $w$ 就是我们的 $\gamma - 1$。:numref:`fig_diffusion-guidance` 在一直沿用的例子上画出这条规则：$\gamma > 1$ 时，引导预测落在穿过无条件预测与条件预测的直线上，并且越过条件预测。

![一个噪声水平上、三模式（mode）混合上的无分类器引导。从含噪点 $\mathbf{x}_t$ 出发，箭头指向全体数据的后验均值 $\hat{\mathbf{x}}_0^{\varnothing}$、给定最上方模式时的后验均值 $\hat{\mathbf{x}}_0^{c}$，以及引导预测 $\hat{\mathbf{x}}_0^{\varnothing} + \gamma(\hat{\mathbf{x}}_0^{c} - \hat{\mathbf{x}}_0^{\varnothing})$，取在 $\gamma = 2$，它落在 $\hat{\mathbf{x}}_0^{c}$ 的更远处。等高线画出加噪后的密度，以及最上方模式的加噪密度。](../img/mdl-diffusion-guidance.svg)
:label:`fig_diffusion-guidance`

为了看出 $\gamma$ 对样本做了什么，我们从同一份噪声出发，在七个尺度上各生成 5,000 个样本。FD 度量它们覆盖真实图像分布的程度，类别一致率度量它们紧跟自己标签的程度。

```{.python .input #image-diffusion-classifier-free-guidance-1}
%%tab pytorch, jax
guided = lambda gamma: lambda net, c: cfg(net, c, gamma)
samples = {gamma: generate(ema, guided(gamma))
           for gamma in (0.0, 1.0, 1.25, 1.5, 2.0, 3.0, 4.0)}
for gamma, imgs in samples.items():
    fd, agree = fd_and_agreement(cnn, imgs, f_test[:5000])
    print(f'gamma {gamma:.2f}: FD {fd:5.2f}, class agreement {agree:.3f}')
```

没有类别条件时（$\gamma = 0$），类别一致率是 $10\%$（随机水平），FD 升到 $2.7$–$2.8$，是 $\gamma = 1$ 处条件 FD 的三倍以上（$\approx 0.8$，类别一致率将近 $90\%$）。为了把 $\gamma = 0$ 这次 FD 上升里有多少来自偏斜的类别比例、有多少来自每个类别内部变差的图像质量分开，下一个单元格比较 $\|\boldsymbol{\mu}_p - \boldsymbol{\mu}_q\|^2$，也就是 :eqref:`eq_diffusion-fd` 的均值项，查看生成的类别直方图，并计算 5,000 张真实训练图像按 $\gamma = 0$ 的类别比例重采样之后的 FD。

```{.python .input #image-diffusion-classifier-free-guidance-3}
%%tab pytorch
for gamma in (0.0, 1.0):
    f = fd_features(cnn, samples[gamma])
    mean_term = ((f.mean(0) - f_test[:5000].mean(0)) ** 2).sum()
    print(f'gamma {gamma:.1f}: mean term {mean_term:.2f} of FD '
          f'{d2l.fid_score(f, f_test[:5000]):.2f}')
share = lambda cls: torch.bincount(cls, minlength=10) / len(cls)
cls = cnn.head(fd_features(cnn, samples[0.0]).to(dev)).argmax(1)
for name, s_test, s_0 in zip(names, share(c_test), share(cls)):
    print(f'{name:>11}: test images {s_test:.3f}, gamma 0 {s_0:.3f}')
# real training images, 5,000 in the class mix of the gamma = 0 samples
counts, y_real = torch.bincount(cls, minlength=10).tolist(), y[:25_000].cpu()
mixed = torch.cat([torch.nonzero(y_real == k)[:n, 0]
                   for k, n in enumerate(counts)])
for name, f in (('uniform', f_real[:5000]), ('gamma 0', f_real[mixed])):
    mean_term = ((f.mean(0) - f_test[:5000].mean(0)) ** 2).sum()
    print(f'real images, {name} class mix: mean term {mean_term:.2f} of FD '
          f'{d2l.fid_score(f, f_test[:5000]):.2f}')
```

```{.python .input #image-diffusion-classifier-free-guidance-3}
%%tab jax
for gamma in (0.0, 1.0):
    f = fd_features(cnn, samples[gamma])
    mean_term = ((f.mean(0) - f_test[:5000].mean(0)) ** 2).sum()
    print(f'gamma {gamma:.1f}: mean term {mean_term:.2f} of FD '
          f'{d2l.fid_score(f, f_test[:5000]):.2f}')
share = lambda cls: jnp.bincount(cls, length=10) / len(cls)
cls = cnn.head(fd_features(cnn, samples[0.0])).argmax(1)
for name, s_test, s_0 in zip(names, share(c_test), share(cls)):
    print(f'{name:>11}: test images {s_test:.3f}, gamma 0 {s_0:.3f}')
# real training images, 5,000 in the class mix of the gamma = 0 samples
counts, y_real = jnp.bincount(cls, length=10).tolist(), np.asarray(y[:25_000])
mixed = np.concatenate([np.flatnonzero(y_real == k)[:n]
                        for k, n in enumerate(counts)])
for name, f in (('uniform', f_real[:5000]), ('gamma 0', f_real[mixed])):
    mean_term = ((f.mean(0) - f_test[:5000].mean(0)) ** 2).sum()
    print(f'real images, {name} class mix: mean term {mean_term:.2f} of FD '
          f'{d2l.fid_score(f, f_test[:5000]):.2f}')
```

尽管无条件采样器过多生成套头衫（$13\%$–$14\%$）、过少生成凉鞋（$6\%$–$7\%$），把同样的类别偏斜加到真实图像上，FD 只上升 $0.2$–$0.3$（从 $0.19$ 到 $0.4$–$0.5$），不到 $1.9$ 这个 FD 差距的六分之一，这段差距介于 $\gamma = 1$ 与 $\gamma = 0$ 之间。剩下的差距是因为无条件场 $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$ 只在小批量的 $10\%$ 上训练，而且同时跨着全部十个类别，于是生成了更多走形或含糊的衣物。因为 :eqref:`eq_diffusion-cfg` 可以写成 $\mathbf{u}_c + (\gamma - 1)(\mathbf{u}_c - \mathbf{u}_\varnothing)$，无条件基线 $\mathbf{u}_\varnothing$ 的任何误差都以权重 $1 - \gamma$ 进入有引导的样本。

把 $\gamma$ 增加到 $1$ 以上，就看出多样性–典型性的权衡。温和的引导（$\gamma = 1.25$）把类别一致率提高大约五个百分点（到 $93\%$–$94\%$），FD 的增加不超过逐次运行的噪声。对 $\gamma \ge 1.5$，类别一致率爬过 $96\%$（超过 $99\%$，出现在 $\gamma = 3$ 与 $4$，高于分类器在真实测试图像上的准确率），而 FD 稳步升到 $5.5$–$6$，因为类内多样性塌缩到高对比的典范原型上：

```{.python .input #image-diffusion-classifier-free-guidance-2}
%%tab pytorch, jax
for gamma in (0.0, 4.0):
    d2l.show_gray(generate(ema, guided(gamma), n=40), 4, 10,
                  titles=names + [''] * 30)
```

实践中，文本生成图像（text-to-image）系统用很大的引导尺度，因为人评估的是单张图像对提示的依从和视觉上的清晰，而不是一批 5,000 个样本的协方差。

### 有引导的采样器所跟随的分布（The Distribution a Guided Sampler Follows）

在 $\gamma = 1$ 时采样器从该类别抽取，在 $\gamma = 0$ 时从全部图像抽取；在任何其他尺度上，:eqref:`eq_diffusion-cfg` 的规则从来不是从一个分布导出的。我们仍然去找一个。引导得分 $\nabla \log p_t(\mathbf{x}) + \gamma\, \nabla \log p_t(c \mid \mathbf{x})$ 是*倾斜*密度（tilted density）的对数的梯度

$$\tilde{p}_t(\mathbf{x}) \propto p_t(\mathbf{x})\, p_t(c \mid \mathbf{x})^{\gamma} \propto p_t(\mathbf{x})^{1 - \gamma}\, p_t(\mathbf{x} \mid c)^{\gamma}.$$

$\gamma > 1$ 时，分类器的概率被抬到一个幂上，这把质量移向分类器最有把握的那些图像；等价地，无条件密度被除掉一部分，这把样本推离该类别与其他类别共享的区域。

这个效应有多大？最小的情形用闭式回答。设类别 $c$ 的图像服从 $\mathcal{N}(\boldsymbol{\mu}_c, s^2\mathbf{I})$，再用一个更宽的高斯 $\mathcal{N}(\mathbf{0}, S^2\mathbf{I})$、$S^2 > s^2$，把全体图像夸张地概括进去。这是本节最大胆的假设，因为十个类别的混合并不是高斯；它也是让每个答案都精确的那个假设。高斯的对数是二次的，因此干净图像的倾斜，$\gamma \log p(\mathbf{x} \mid c) + (1 - \gamma) \log
p(\mathbf{x})$，相差一个常数，再次是一个高斯的对数。收集它的二次项与一次项，就得到逆方差 $1/v$ 和均值，

$$\frac{1}{v} = \frac{\gamma}{s^2} - \frac{\gamma - 1}{S^2}, \qquad \textrm{mean} = \frac{\gamma v}{s^2}\, \boldsymbol{\mu}_c.$$

类别的逆方差被计 $\gamma$ 次，全体图像的逆方差被减 $\gamma - 1$ 次。$\gamma > 1$ 时，结果比 $1/s^2$ 高出 $(\gamma - 1)(1/s^2 - 1/S^2) > 0$，而 $\boldsymbol{\mu}_c$ 前面的因子超过一：引导把类别收窄，并把它推离全体图像的均值。在一维，取 $\mu_c = 1$、$s = 0.5$、$S^2 = 2$，尺度 $\gamma = 4$ 把类别的标准差（standard deviation）从 0.5 收到 0.26，并把均值从 1 移到 1.10。这就是用多样性换典型性，写成一个公式。

有引导的采样器至少会停在这个更窄的高斯上吗？不会，而且差别很大。在一维，这个例子的引导速度对 $x$ 是仿射的，在每一个 $t$ 上都如此，因此概率流常微分方程把高斯带到高斯，其均值和方差可以精确积分。结果是，采样器连倾斜本身也过冲（overshoot）了：从纯噪声出发、$\gamma = 4$ 时，它停在均值 1.23、标准差 0.02，类别收缩了二十倍以上，不到倾斜高斯宽度的十分之一。

$t = 0$ 处的倾斜并不是采样器所跟随的分布，因为 $t > 0$ 处的倾斜密度并不是它的加噪版本，也不是任何其他干净分布的加噪版本。把方差为 $\sigma_t^2$ 的高斯噪声加上去得到的密度，弯曲不能比噪声本身更尖锐：$-\nabla^2 \log p_t$ 的特征值（eigenvalue）没有一个超过 $1/\sigma_t^2$（证明见 :numref:`sec_mdl-denoising-score-matching`）。在线性路径上 $\sigma_t = t$，两个高斯保持为高斯，方差分别是 $(1 - t)^2 s^2 + t^2$ 与 $(1 - t)^2 S^2 + t^2$。与 $t = 0$ 相同的计算表明，倾斜在 $t = 1$ 附近打破这个界，只要 $\gamma > S^2/(S^2 - s^2)$，在我们的例子里这个阈值是 $8/7$。$\gamma = 1.5$ 时，它对 0.47 以上的每一个 $t$ 都打破界；$\gamma = 4$ 时，对 0.24 以上的每一个 $t$ 都打破（练习 :exref:`ex_image-diffusion-gaussian-guidance`）。在路径的很大一段上，有引导的采样器跟随的场，拉得比任何加噪分布所能拉的更狠，而且拉力逐步叠加。附录对一维的两个类别得到同样的结论（:numref:`sec_mdl-ddim-guidance`）。

麻烦出在高噪声处，于是 :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` 在那里关掉引导，只在中间一段噪声水平上引导，这样保住一致率的大部分增益，多样性的损失更小；练习 :exref:`ex_image-diffusion-guidance-interval` 在我们的模型上试这一点。:citet:`Karras.Aittala.Kynkaanniemi.ea.2024` 改的则是基线：他们用条件模型的一个更小、或训练得更少的版本，替换无条件预测，其误差与被引导的模型相似，因此朝远离它的方向外推，去掉的是误差而不是多样性。

这一切都很贵。上面每个有引导的样本花费一百次网络求值，即加倍批量的五十步，而一千步的链也只比五十步好一点点。多少次求值才够，是 :numref:`sec_diffusion-samplers` 的问题。

## 小结

去噪 U-Net 把低分辨率的瓶颈层和全分辨率的跳跃连接配在一起：瓶颈层用大部分参数和一小部分算术量抓住全局上下文，跳跃连接保住锐利的空间边缘，并把时间嵌入与类别嵌入注入每一个残差块。从权重的指数移动平均采样，比用最后一次 Adam 迭代，能实质性地降低 Fréchet 距离；而 Fréchet 距离本身带有正的 $O(1/n)$ 有限样本偏差，必须始终对照同样大小 $n$ 的、不相交真实集合之间的参考下限来读。最后，随机标签暂退在同一个网络里训练条件场与无条件场，使无分类器引导 $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing + \gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$ 能够引导生成：温和的尺度（$\gamma \approx 1.25$）提高类别一致率而不损害 FD，更大的尺度（$\gamma > 1.5$）则用样本多样性换典型性，因为高噪声处的倾斜得分把方差收得比任何经高斯卷积得到的密度都更尖锐。

## 练习

1. **等价的引导规则。** 设网络的两个速度是精确的，因此按
   :numref:`sec_diffusion-gaussian-paths` 的词典，它们是得分
   $\nabla \log p_t(\mathbf{x} \mid c)$ 与
   $\nabla \log p_t(\mathbf{x})$ 的仿射函数，并且分类器就是含噪图像的精确类别后验
   $p_t(c \mid \mathbf{x})$。
    1. 证明分类器引导
       :eqref:`eq_diffusion-classifier-guidance` 在尺度 $\gamma$ 上，与无分类器引导
       :eqref:`eq_diffusion-cfg` 在同一个 $\gamma$ 上，
       给出同一个引导速度。
    1. 词典的每一个目标（噪声、干净图像、得分、
       $\mathbf{v}$ 和速度），在固定的 $(\mathbf{x}, t)$ 上，都是仿射函数
       $a(\mathbf{x}, t) + b(t)\, \hat{\mathbf{x}}_0$，后验均值是 $\hat{\mathbf{x}}_0$。证明，把这条规则用到
       任意一个目标上再换算，得到的引导预测与用到任何另一个目标上相同。论证用到了权重 $1 - \gamma$
       与 $\gamma$ 的哪一条性质？
    1. 若网络预测的 $\hat{\mathbf{x}}_0$ 被截断到 $[-1, 1]$，这条规则对每一个目标是否仍然相同？
   :exlabel:`ex_image-diffusion-equivalent-guidance`
1. [code] **用干净分类器作引导。** ● 分类器引导需要一个
   含噪图像的分类器，但也可以用干净图像的分类器来引导，把它用到网络对干净图像的估计上。
    1. 报告特征网络 `cnn` 的准确率（accuracy）：测试图像被加噪到
       $\mathbf{x}_t$，时刻取线性路径的 $t \in \{0.25, 0.5, 0.75\}$。
       这些准确率怎样解释正文为什么要求分类器在含噪图像上训练？
    1. 改为把无条件预测（`cfg(ema, c, 0.0)`）的后验均值 $\hat{\mathbf{x}}_0(\mathbf{x}_t)$ 当作分类器的
       输入，并把
       $\gamma\, \nabla_{\mathbf{x}_t} \log p_{\textrm{cnn}}(c \mid \hat{\mathbf{x}}_0(\mathbf{x}_t))$
       加到无条件得分上，再用词典换成速度。在 $\gamma \in \{1, 3, 10\}$、用
       50 步 Euler 抽取 1,000 张图像。
    1. 用 `fd_and_agreement` 给样本打分。类别一致率现在由引导采样器的同一个网络来度量。用另一个种子再训练一个
       `d2l.FeatureCNN`，也用它给样本打分。
       这个比较对「用同一个分类器既引导又评估」说了什么？
   :exlabel:`ex_image-diffusion-clean-classifier-guide`
1. [code] **有限区间上的引导。**
   :citet:`Kynkaanniemi.Aittala.Karras.ea.2024` 只在一段噪声水平内使用引导，其余地方用 $\gamma = 1$。他们用
   $\bar\sigma_t = \sigma_t / \alpha_t$ 度量噪声水平，并发现
   $0.28 < \bar\sigma_t \leq 2.9$ 对他们的一个 ImageNet 模型最好。
    1. 求出线性路径上的时刻 $t$，使 $\bar\sigma_t$ 等于
       $0.28$ 与 $2.9$。
    1. 写一个 `cfg` 的变体，尺度 $\gamma$ 只用于给定区间内的 $t$。在 $\gamma = 4$，对高噪声区间、中间区间和低噪声区间上的引导，各计算 5,000 个样本的 FD 与类别
       一致率，并与每一步都引导、以及与 $\gamma = 1$ 比较。
    1. 哪一段区间解释了一致率的大部分增益，哪一段解释了 FD 的大部分上升？把答案联系到样本承诺自己类别的时刻，练习
       :exref:`ex_gaussian-paths-commitment-time`（:numref:`sec_diffusion-integration`），以及本节预测条带的第三行。练习
       :exref:`ex_mdl-score-matching-diffusion-flow-guidance-levels`（:numref:`sec_mdl-score-matching-diffusion-flow`）对一维的两个类别问的是同一个问题。
   :exlabel:`ex_image-diffusion-guidance-interval`
1. [code] **跳跃连接。** 写一个 `UNet` 的变体，去掉它的两条
   跳跃连接，使 `up1` 和 `up0` 只收到上采样后的
   特征，从而它们的输入宽度缩成 `2 * ch` 和 `ch`。
    1. 训练之前，先预言跳跃连接在哪些时刻 $t$ 最要紧，在哪些时刻几乎不要紧。
    1. 两个网络都训练 5,000 次更新。对 1,000 张测试图像，
       计算每个网络的速度所隐含的干净图像的平方误差，$\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \hat{\mathbf{u}}$，
       时刻取 $t \in \{0.1, 0.3, 0.5, 0.7, 0.9\}$，并把两条曲线都画出来。
    1. 比较每个网络 5,000 个样本的 FD。（b）的误差
       曲线能否预言这个差别？
   :exlabel:`ex_image-diffusion-skip-connections`
1. [code] **截断预测图像。** ● 引导速度在线性路径上隐含一张
   干净图像 $\hat{\mathbf{x}}_0 = \mathbf{x}_t - t\, \tilde{\mathbf{u}}$。:citet:`saharia2022photorealistic` 把大引导尺度下的
   饱和样本追溯到落在数据范围之外的预测
   $\hat{\mathbf{x}}_0$。
    1. 对 $\gamma \in \{1, 4, 16\}$，在每一个 Euler 步记下 $\hat{\mathbf{x}}_0$ 落在 $[-1, 1]$ 之外的像素比例，并把它对
       $t$ 画出来。预测在路径的何处离开这个
       范围，$\gamma$ 又怎样改变这一点？
    1. *静态截断*（static thresholding）在步之前把 $\hat{\mathbf{x}}_0$ 截到 $[-1, 1]$；*动态截断*（dynamic thresholding）对每张图像把 $m$ 设成
       $1$ 与 $|\hat{\mathbf{x}}_0|$ 的第 99.5 百分位数（percentile）中较大的那个，
       截到 $[-m, m]$ 再除以 $m$。改写 Euler 步，使速度由截断后的 $\hat{\mathbf{x}}_0$ 形成，并把两种都实现出来。
    1. 把一组图像的*饱和*（saturation）定义成钳制（clamping）之后等于 $1$ 的像素所占比例。比较三个采样器在 $\gamma \in \{4, 8, 16\}$ 的饱和、FD 和类别
       一致率。
   :exlabel:`ex_image-diffusion-thresholding`
1. **高斯类别上的引导。** ● 取本节的高斯类别：类别 $c$ 服从
   $\mathcal{N}(\boldsymbol{\mu}_c, s^2 \mathbf{I})$，全体图像服从
   $\mathcal{N}(\mathbf{0}, S^2 \mathbf{I})$，其中 $S^2 > s^2$，并在
   线性路径上加噪。
    1. 推导正文给出的、倾斜高斯在 $t = 0$ 的逆方差与均值。然后证明，在每一个 $t$，引导
       得分 $\gamma \nabla \log p_t(\mathbf{x} \mid c) + (1 - \gamma) \nabla \log p_t(\mathbf{x})$
       都是一个高斯的得分，求出它的方差，并证明它降到 $t^2$ 以下，就在 $t = 1$ 附近，当且仅当 $\gamma > S^2/(S^2 - s^2)$。
    1. 在一维，取 $\mu_c = 1$、$s^2 = 0.25$ 与 $S^2 = 2$，引导速度对 $x$ 是仿射的，在每一个 $t$ 上都如此。写下均值和方差的常微分方程，从
       $\mathcal{N}(0, 1)$ 出发，在 $t = 0.999$ 积分到 $t = 0$，$\gamma \in \{1, 2, 4\}$ 取
       这三个值，并核对正文在 $\gamma = 4$ 的终点（均值 1.23，标准差 0.02）。把每个
       终点与 $t = 0$ 处的倾斜高斯比较，并用正文的界解释这个
       差别。
    1. 练习
       :exref:`ex_conditional-biggan-s-truncation-trick`（见
       :numref:`sec_gan_conditional`）的截断技巧（truncation trick），用在生成器
       $\boldsymbol{\mu}_c + s \mathbf{z}$ 上，以及从
       $p(\mathbf{x} \mid c)^{1/T}$ 抽样、温度（temperature）为 $T < 1$，也会把类别收窄。三种方法里哪一种还会移动类别均值，
       为什么？
   :exlabel:`ex_image-diffusion-gaussian-guidance`

[讨论](https://d2l.discourse.group/t/36822)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17.4]{.kicker}

图像扩散的架构、评估与引导（Image Diffusion Architectures, Evaluation, and Guidance）<br>**多尺度 U-Net · 时间与类别条件 · EMA 权重 · Fréchet 距离与 1/n 下限 · 无分类器引导（CFG）**
:::
:::

::: {.slide title="从二维平面把扩散放大到 784 维图像（Scaling Diffusion from the 2D Plane to 784-D Images）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 多分辨率 U-Net：** 全局 $28 \times 28$ 感受野（receptive field），用在高噪声（$t \to 1$）；全分辨率跳跃连接，用在低噪声（$t \to 0$）。
- **2. 权重 EMA 与标签暂退：** EMA 压低小批量随机梯度下降（stochastic gradient descent, SGD）的噪声；$10\%$ 的随机标签暂退在一个网络里训练条件场与无条件场。
- **3. 校准过的 FD 与无分类器引导：** 用 $5{,}000$ 个样本对照 $1/n$ 的真实对真实下限，并从 $\mathbf{u}_\varnothing$ 外推到 $\mathbf{u}_c$，尺度是 $\gamma$。
:::

::: {.col .fig .big}
@fig:ch17-diff-scaling-4pillars
:::
:::
:::

::: {.slide title="按时间与类别调节的去噪 U-Net（The Time- and Class-Conditioned Denoising U-Net）"}
[多分辨率骨干]{.kicker}

全分辨率的 $3 \times 3$ 卷积要堆 $14$ 层，一个像素的感受野才跨得过 $28$ 个像素。**U-Net**（Ronneberger 等人，2015；Ho 等人，2020）把粗的全局上下文和细的空间跳跃连接结合起来：

::: {.cols .vc}
::: {.col}
- **编码器–解码器的层次：** 两个步幅为 2 的卷积把分辨率减半两次（$28 \times 28 \to 14 \times 14 \to 7 \times 7$），同时把通道加倍（$64 \to 128$），于是瓶颈处的 $3 \times 3$ 卷积核能看到图像的大部分。
- **全分辨率跳跃连接：** 把编码器特征图拼到解码器各阶段，保住会被 $7 \times 7$ 瓶颈涂糊的锐利边缘。
- **逐块条件（`UNetBlock`）：** 组归一化（8 组，避免跨噪声水平把批量混在一起）+ SiLU + $3 \times 3$ 卷积，把时间加标签的嵌入的线性投影，当作每个通道的偏置加上去。
:::

::: {.col .fig}
![](../img/mdl-diffusion-unet.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="参数落在何处，浮点运算花在何处（Where Parameters Live vs. Where FLOPs Are Spent）" layout="tight"}
[U-Net 的系统剖面]{.kicker}

::: {.cols .vc}
::: {.col}

- **低分辨率握着容量：** $14 \times 14$ 与 $7 \times 7$ 两级握着 **$80\%$（参数一共 $1.20\text{M}$）**（其中 $38\%$ 在 $7 \times 7$ 瓶颈里，计算只占 $8\%$）。
- **全分辨率主导算术量：** $28 \times 28$ 的块握着权重的 $18\%$，却消耗 **$57\%$ 的乘加，共计 $266\text{M}$**（大约多出 $15\times$，相对 $7 \times 7$ 上每个权重的计算）。
:::

::: {.col .fig}
@fig:ch17-diff-unet-profile
:::
:::
:::

::: {.slide title="参数落在何处，浮点运算花在何处（代码）（Where Parameters Live vs. Where FLOPs Are Spent (Code)）" layout="tight"}
[U-Net 的系统剖面]{.kicker}

@image-diffusion-skips-resolutions-and-the-time-embedding-3

:::

::: {.slide title="用随机标签暂退做联合条件（Joint Conditioning via Random Label Dropout）"}
[一个网络，两个向量场]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathcal{L}(\boldsymbol\theta) = \mathbb{E}_{\mathbf{x}_0, c, t, \boldsymbol\epsilon}\Big[\big\|\mathbf{u}_{\boldsymbol\theta}\big((1-t)\mathbf{x}_0 + t\boldsymbol\epsilon,\; t,\; \tilde{c}\big) - (\boldsymbol\epsilon - \mathbf{x}_0)\big\|^2\Big]$$

- **空标签词元（token）（$\varnothing = 10$）：** 在每一个 $128$ 张图像的小批量里，$10\%$ 的类别标签被随机换成 $\varnothing = 10$，那是一张 $11 \times$ `emb_dim` 的标签嵌入表的第 11 行。
- **共享的表示：** 一个 U-Net 同时学到类别条件速度 $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, c)$（$90\%$）和无条件速度 $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$（$10\%$），参数开销为零。
:::

::: {.col .fig}
@fig:ch17-diff-label-dropout
:::
:::
:::

::: {.slide title="图像扩散里的训练代价与采样代价（Training Cost vs. Sampling Cost in Image Diffusion）"}
[训练动态与计算预算]{.kicker}

我们用 Adam 训练这个 $1.2\text{M}$ 参数的 U-Net（$\text{lr} = 10^{-3}$，批量大小 $128$，EMA 半衰期 $1{,}000$），共 $15{,}000$ 次更新：

::: {.cols .vc}
::: {.col}
- **迅速收敛到速度底：** 逐像素的速度均方误差从 $\approx 0.50$ 降到 $\approx 0.20$，就在前 $1{,}000$ 步之内，然后在条件方差的底上进入平台。
- **为什么采样可以比训练更贵：** $15{,}000$ 次更新处理 $1.92\text{M}$ 张训练图像（$\approx 5.8\text{M}$ 次前向等价（forward-equivalent passes）），而生成本节那些 $5{,}000$ 张图像的评估套件要 **$\approx 20\text{M}$ 次 U-Net 求值**（训练算术量的 $3.5\times$）。
:::

::: {.col .fig}
@!image-diffusion-one-trainer-2
:::
:::
:::

::: {.slide title="50 步生成类别条件的衣物（Class-Conditional Garment Generation in 50 Steps）"}
[Euler 常微分方程样本]{.kicker}

用 $50$ 步 Euler（线性路径上的 `ode_sample`）积分 EMA U-Net 的速度场，生成 $40$ 件类别条件的衣物（每列一个类别）：

@!image-diffusion-one-trainer-3
:::

::: {.slide title="由粗到细的轨迹：形状在先，细节在后（Coarse-to-Fine Trajectory: Shape Early, Detail Late）"}
[沿时间查看隐含的干净图像]{.kicker}

速度隐含干净图像的后验均值 $\hat{\mathbf{x}}_0(\mathbf{x}_t) = \mathbf{x}_t - t\,\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, c)$；前向加噪（第 1–2 行）对照一条 50 步的逆向轨迹（第 3 行），显示结构在何时形成：

::: {.cols .vc}
::: {.col}
- **纯噪声处（$t = 1.0$）：** 只知道标签「踝靴」，均方误差最优的预测 $\hat{\mathbf{x}}_0$ 就是模糊的类别平均靴子（离类别均值 $\textrm{RMS} = 0.07$）。
- **轮廓在 $t = 0.6$ 前承诺：** 即便状态 $\mathbf{x}_{0.6}$ 有 $60\%$ 是高斯噪声，$\hat{\mathbf{x}}_0$ 也已经锁定最终样本的轮廓（$\textrm{RMS} \le 0.14$，相对完成的 $t = 0$ 样本）。
- **后期的步（$t < 0.4$）：** 修高频边缘、阴影和纹理。
:::

::: {.col .fig}
@!image-diffusion-one-trainer-4
:::
:::
:::

::: {.slide title="模型权重的指数移动平均（Exponential Moving Average (EMA) of Model Weights）"}
[稳住随机梯度迭代]{.kicker}

::: {.cols .vc}
::: {.col}
$$\bar{\boldsymbol\theta}_k = \beta_{\textrm{EMA}}\,\bar{\boldsymbol\theta}_{k-1} + (1 - \beta_{\textrm{EMA}})\,\boldsymbol\theta_k, \qquad \beta_{\textrm{EMA}} = 2^{-1 / n_{1/2}}$$

- **半衰期的参数化（$n_{1/2} = 1{,}000$）：** $1{,}000$ 次更新之前的权重，分量是当前迭代的一半（$\beta_{\textrm{EMA}} \approx 0.9993$），压低随机小批量 $(t, \boldsymbol\epsilon)$ 的抖动。
- **按预算来定 $n_{1/2}$ 的大小：** 太短就留着 SGD 的噪声；太长就把欠拟合（underfit）的早期权重拖进来。
:::

::: {.col .fig}
@fig:ch17-diff-ema-smoothing
:::
:::
:::

::: {.slide title="评估样本分布：Fréchet 距离（Evaluating Sample Distributions: Fréchet Distance）"}
[分类器特征里的 Wasserstein-2 距离]{.kicker}

像素空间的欧氏距离量不出感知质量（把一只运动鞋平移 2 个像素，会产生巨大的 $L_2$ 误差）。**Fréchet 距离**（Heusel 等人，2017）拟合高斯 $\mathcal{N}(\boldsymbol\mu_p, \boldsymbol\Sigma_p)$ 与 $\mathcal{N}(\boldsymbol\mu_q, \boldsymbol\Sigma_q)$，用的是领域分类器抽出的 $128$ 维特征（`FeatureCNN`，测试准确率大约 $93\%$）：

$$\mathrm{FD}(p, q) = \underbrace{\|\boldsymbol\mu_p - \boldsymbol\mu_q\|^2}_{\text{mean shift (e.g., class skew)}} + \underbrace{\operatorname{tr}\!\Big(\boldsymbol\Sigma_p + \boldsymbol\Sigma_q - 2\big(\boldsymbol\Sigma_p^{1/2}\boldsymbol\Sigma_q\boldsymbol\Sigma_p^{1/2}\big)^{1/2}\Big)}_{\text{covariance mismatch (e.g., mode collapse or blur)}}$$

@image-diffusion-fr-chet-distance-in-learned-features-2
:::

::: {.slide title="校准 FD：1/n 有限样本下限（Calibrating FD: The 1/n Finite-Sample Floor）" layout="tight"}
[为什么原始的 FD 数字需要一把参考尺度]{.kicker}

::: {.cols .vc}
::: {.col}

- **为什么不相交的真实集合会得到 $> 0$：** 样本协方差以 $O(1/\sqrt{n})$ 波动，造成向上的 $+O(1/n)$ 偏差，途径是 $(\boldsymbol\Sigma_p^{1/2}\boldsymbol\Sigma_q\boldsymbol\Sigma_p^{1/2})^{1/2}$。
- **两条铁律：** （1）绝不要跨不同的样本量 $n$ 比较 FD（真实下限下降 $5\times$，从 $0.87$（在 $n = 1{,}000$）到 $0.17$（在 $n = 5{,}000$））；（2）小于多种子噪声底（noise floor）的差别忽略不计（$\pm 0.05$，在 $n = 5{,}000$）。
:::

::: {.col .fig}
@fig:ch17-diff-fd-floor
:::
:::
:::

::: {.slide title="校准 FD：1/n 有限样本下限（代码）（Calibrating FD: The 1/n Finite-Sample Floor (Code)）" layout="tight"}
[为什么原始的 FD 数字需要一把参考尺度]{.kicker}

@image-diffusion-reading-the-number-1

:::

::: {.slide title="配对消融：EMA 权重与 1,000 步的链（Paired Ablation: EMA Weights vs. 1,000-Step Chain）"}
[在共享噪声上度量 EMA 与步数]{.kicker}

在三份共享的、各 $5{,}000$ 个噪声张量的抽取上：EMA 权重（`ema`）与原始最终迭代（`net`）各做 50 步 Euler，以及 1,000 步的方差保持祖先步（经由 `make_pred`）：

@image-diffusion-reading-the-number-3

- **EMA 带来 $\approx +0.5$ 的大幅 FD 收益：** 每一次抽取里，原始最终权重是 $\approx 1.3$–$1.5$，EMA 是 $\approx 0.8$，而 EMA 跨噪声种子只变动 $\pm 0.02$。
- **1,000 步祖先链的 FD 再好 $\approx 0.15$：** 达到 $\approx 0.65$ 的 FD，计算代价是 50 步 Euler 的 **$20\times$**（这也是 §{sec_diffusion-samplers} 里快速高阶求解器的动机）。
:::

::: {.slide title="得分上的 Bayes 法则与分类器引导（Bayes' Rule on Scores and Classifier Guidance）"}
[把生成推向一个类别]{.kicker}

怎样才能把样本推向类别 $c$，比标准条件分布 $p_t(\mathbf{x} \mid c)$ 更强？在噪声水平 $t$ 写下 Bayes 法则，$p_t(\mathbf{x} \mid c) = p_t(\mathbf{x})\,p_t(c \mid \mathbf{x}) / p(c)$，再取 $\nabla_{\mathbf{x}} \log(\cdot)$，先验 $p(c)$ 就被消掉：

$$\nabla_{\mathbf{x}} \log p_t(\mathbf{x} \mid c) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) + \nabla_{\mathbf{x}} \log p_t(c \mid \mathbf{x})$$

- **分类器引导（Dhariwal 与 Nichol，2021）：** 把一个感知噪声的外部分类器 $p_{\boldsymbol\phi}(c \mid \mathbf{x}, t)$ 的对数似然梯度放大，乘上**引导尺度** $\gamma \ge 0$：
  $$\tilde{\mathbf{s}}(\mathbf{x}, t, c) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}) + \gamma\,\nabla_{\mathbf{x}} \log p_{\boldsymbol\phi}(c \mid \mathbf{x}, t)$$
- **外部分类器引导的缺点：** 要单独训练一个以噪声为条件的分类器 $p_{\boldsymbol\phi}(c \mid \mathbf{x}_t, t)$，遍及全部 $t \in [0, 1]$，而且沿 $\nabla_{\mathbf{x}} \log p_{\boldsymbol\phi}$ 上升会利用分类器的对抗（adversarial）方向。
:::

::: {.slide title="无分类器引导：隐式导向（Classifier-Free Guidance (CFG): Implicit Steering）"}
[去掉外部分类器]{.kicker}

::: {.cols .vc}
::: {.col}
$$\tilde{\mathbf{u}}(\mathbf{x}, t, c) = \mathbf{u}_{\boldsymbol\theta}(\mathbf{x}, t, \varnothing) + \gamma\,\big(\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}, t, c) - \mathbf{u}_{\boldsymbol\theta}(\mathbf{x}, t, \varnothing)\big)$$

- **隐含的 Bayes 分类器梯度（Ho 与 Salimans，2022）：** 把 Bayes 法则反过来，于是 $\nabla_{\mathbf{x}}\log p_t(c \mid \mathbf{x}) = \mathbf{s}_c(\mathbf{x}, t) - \mathbf{s}_\varnothing(\mathbf{x}, t)$。
- **词典的普遍不变性：** 因为 $(1 - \gamma) + \gamma = 1$，同一个线性外推原样适用于 $\hat{\mathbf{x}}_0$、$\hat{\boldsymbol\epsilon}$、$\hat{\mathbf{v}}$、得分和速度的预测。
:::

::: {.col .fig}
@fig:ch17-diff-cfg-derivation
:::
:::
:::

::: {.slide title="CFG 的几何与批量实现（Geometry and Batched Implementation of CFG）"}
[外推到条件均值之外]{.kicker}

$\gamma > 1$ 时，$\hat{\mathbf{x}}_0^\gamma = \hat{\mathbf{x}}_0^\varnothing + \gamma(\hat{\mathbf{x}}_0^c - \hat{\mathbf{x}}_0^\varnothing)$ 外推到类别后验均值的更远处：

::: {.cols .vc}
::: {.col}
@image-diffusion-classifier-free-guidance

- **每一步加倍的批量：** $\gamma \neq 1$ 时，`cfg` 把 $[\mathbf{x}, \mathbf{x}]$ 与标签 $[c, \varnothing]$ 拼在一起，每一步的计算加倍（$100$ 次 U-Net 前向，对应 $50$ 步 Euler）。
:::

::: {.col .narrow}
![](../img/mdl-diffusion-guidance.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="引导的权衡：多样性与典型性（The Guidance Trade-Off: Diversity vs. Typicality）"}
[每个引导尺度 γ 各 5,000 个样本，噪声共享]{.kicker}

引导用覆盖（FD）换对类别的依从：

::: {.cols .vc}
::: {.col}
@!image-diffusion-classifier-free-guidance-1
:::

::: {.col}
- **$\gamma = 0$：** 一致率在随机水平（10%），FD 接近 $2.7$。
- **$\gamma \approx 1$：** FD 最低（大约 $0.8$）；一致率接近 $90\%$，靠近特征网络在真实测试图像上的 $93\%$。
- **$\gamma \ge 3$：** 一致率高于 $99\%$，但 FD 升到 $4$–$6$，样本塌缩到类别原型上。
:::
:::
:::

::: {.slide title="对照无条件（γ = 0）与有引导（γ = 4）（Visualizing Unconditional (γ = 0) vs. Guided (γ = 4)）" layout="tight"}
[典范原型与含糊样本]{.kicker}

同一份 $40$ 个初始噪声，$\gamma = 0$ 在左、$\gamma = 4$ 在右，说明为什么人们常常宁可要高的 $\gamma$，尽管它的 FD 更差：

::: {.cols}
::: {.col .fig}
@!image-diffusion-classifier-free-guidance-2[out=1]
:::

::: {.col .fig}
@!image-diffusion-classifier-free-guidance-2[out=2]
:::
:::
:::

::: {.slide title="诊断无条件（γ = 0）时 FD 的变差（Diagnosing the Unconditional (γ = 0) FD Degradation）" layout="code"}
[类别偏斜与类内样本质量]{.kicker}

为什么无条件的 FD（$\gamma = 0$，$\mathrm{FD} \approx 2.75$）比条件的 FD（$\gamma = 1$，$\mathrm{FD} \approx 0.82$）高出三倍以上？我们检验偏斜的类别比例能否解释这个差距：

@!image-diffusion-classifier-free-guidance-3

- **类别偏斜解释的不到差距的六分之一：** 尽管 $\gamma = 0$ 过多生成套头衫（$13\%$–$14\%$）、过少生成凉鞋（$6\%$–$7\%$），把 $5{,}000$ 张真实图像重采样成那个精确的偏斜直方图，真实 FD 只上升 $0.2$–$0.3$（从 $0.19$ 到 $0.4$–$0.5$）。
- **真正的原因（差距的六分之五以上）：** 只在小批量的 $10\%$ 上训练、又没有类别提示，$\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t, \varnothing)$ 会生成更含糊、混在一起的衣物——它的误差以权重 $(1 - \gamma)$ 进入每一个有引导的步。
:::

::: {.slide title="理论：有引导的常微分方程轨迹为何过冲倾斜（Theory: Why Guided ODE Trajectories Overshoot the Tilt）"}
[高斯类别上的精确分析]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{1}{v} = \frac{\gamma}{s^2} - \frac{\gamma - 1}{S^2} > \frac{1}{s^2}, \qquad \boldsymbol\mu_{\textrm{tilt}} = \frac{\gamma v}{s^2}\,\boldsymbol\mu_c$$

- **静态倾斜与动态常微分方程过冲（$\mu_c = 1, s = 0.5, S^2 = 2, \gamma = 4$）：**
  - 静态的 $t = 0$ 倾斜密度 $\tilde{p}_0 \propto p_0^{1-\gamma}p_0(\cdot \mid c)^\gamma$ 把宽度收到 $2\times$（$0.50 \to 0.26$），并把均值移到 $1.10$。
  - 把引导常微分方程从 $t = 1 \to 0$ 积分，宽度收到 **大约 $23\times$，到 $0.02$**，均值移到 $1.23$。
:::

::: {.col .fig}
@fig:ch17-diff-guided-overshoot
:::
:::
:::

::: {.slide title="高噪声引导为何打破曲率界（Why High-Noise Guidance Breaks the Curvature Bound）"}
[路径的不一致与现代补救]{.kicker}

::: {.cols .vc}
::: {.col}
- **高斯卷积的曲率上限：** 任何合法的边际密度 $p_t = p_0 * \mathcal{N}(\mathbf{0}, \sigma_t^2\mathbf{I})$ 都满足 $-\nabla^2\log p_t(\mathbf{x}) \preceq (1/\sigma_t^2)\mathbf{I}$。
- **高噪声处的违反：** 当 $\gamma > S^2/(S^2 - s^2) = 8/7$ 时，引导精度（precision）$1/v_t$ 超过 $1/t^2$，就在 $t = 1$ 附近（违反这个界的范围是 $t \in (0.24, 1]$，出现在 $\gamma = 4$）。
- **现代的补救：** 只在中间一段**引导区间**（guidance interval）里使用 $\gamma > 1$（Kynkäänniemi 等人，2024），或对一个更弱的条件模型使用**自引导**（autoguidance）（Karras 等人，2024）。
:::

::: {.col .fig .big}
@fig:ch17-diff-curvature-ceiling
:::
:::
:::

::: {.slide title="概念检查：感受野、FD 下限与 CFG（Concept Check: Receptive Fields, FD Floors & CFG）"}
[检验你的理解]{.kicker}

检验你对 U-Net 设计、Fréchet 距离校准和无分类器引导的掌握：

1. **U-Net 下采样与感受野：** 每个 $3 \times 3$ 卷积把一个像素的感受野扩大 $2$ 个像素（$1 + 2k$，在 $k$ 层之后）。需要多少层 $k$，才能跨过 $28$ 个像素（全分辨率），对照 $7 \times 7$ 的瓶颈？
2. **跨样本量比较 FD：** 模型 A 得到 $\mathrm{FD} = 0.85$，评估用了 $n = 1{,}000$ 张图像；模型 B 得到 $\mathrm{FD} = 0.80$，评估用了 $n = 5{,}000$ 张图像（用的是同一个 `FeatureCNN`）。哪个模型更接近真实分布？
3. **高斯引导的计算：** 类别 $\mathcal{N}(1, 0.5^2)$ 落在 $\mathcal{N}(0, 2)$ 里，引导尺度 $\gamma = 2$，静态倾斜方差 $v$、标准差 $\sqrt{v}$ 和均值各是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 在 $28 \times 28$，$1 + 2k \ge 28 \implies \mathbf{k = 14}$ 层。在 $7 \times 7$（每个位置覆盖一个 $4 \times 4$ 的图像块），$1 + 2k \ge 7 \implies \mathbf{k = 3}$ 层。
2. **模型 A 好得多：** 在 $n = 1{,}000$，真实对真实的参考下限是 $\approx 0.87$，因此模型 A（$0.85$）与真实数据无法区分。在 $n = 5{,}000$，真实下限是 $\approx 0.17$，因此模型 B（$0.80$）几乎高出下限 $5\times$。
3. $1/v = \gamma/s^2 - (\gamma - 1)/S^2 = 2/0.25 - 1/2 = 7.5 \implies v = 2/15 \approx 0.133$（**宽度 $\sqrt{v} \approx \mathbf{0.37} < 0.5$**），以及 **$\text{mean} = \gamma v / s^2 = 2(2/15)/0.25 \approx \mathbf{1.07} > 1$**。
:::
:::

::: {.slide title="小结：图像扩散、评估与引导（Summary: Image Diffusion, Evaluation, and Guidance）"}
[要点]{.kicker}

| 构件 | 机制 / 公式 | Fashion-MNIST 上的定量结果 | 实践准则 |
| :--- | :--- | :--- | :--- |
| **去噪 U-Net** | $28 \to 14 \to 7$ 编码器–解码器 + 跳跃 | 低分辨率处参数占 $80\%$；乘加占 $57\%$，在 $28 \times 28$ | 把通道容量放在低分辨率；用组归一化 |
| **权重 EMA** | $\bar{\boldsymbol\theta} \leftarrow \bar{\boldsymbol\theta} + (1 - 2^{-1/n_{1/2}})(\boldsymbol\theta - \bar{\boldsymbol\theta})$ | 相对最终迭代，FD 降低 **$0.4$–$0.6$** | 始终从 EMA 权重采样（$n_{1/2} \approx 10^3$–$10^4$） |
| **Fréchet 距离（FD）** | $\|\boldsymbol\mu_p - \boldsymbol\mu_q\|^2 + \operatorname{tr}(\boldsymbol\Sigma_p + \boldsymbol\Sigma_q - 2(\boldsymbol\Sigma_p^{1/2}\boldsymbol\Sigma_q\boldsymbol\Sigma_p^{1/2})^{1/2})$ | 真实下限下降 $5\times$，从 $0.87$（$1\text{k}$）到 $0.17$（$5\text{k}$） | 始终报告样本量 $n$ 以及真实对真实的下限 |
| **标签暂退** | 把标签 $c \leftarrow \varnothing$ 换掉，用 $p_{\textrm{drop}} = 0.1$ | 联合训练 $\mathbf{u}_c$（$90\%$）与 $\mathbf{u}_\varnothing$（$10\%$） | $p_{\textrm{drop}} \in [0.1, 0.2]$ 就够无条件基线用 |
| **无分类器引导** | $\tilde{\mathbf{u}} = \mathbf{u}_\varnothing + \gamma(\mathbf{u}_c - \mathbf{u}_\varnothing)$ | $\gamma = 1.25$ 把一致率提升 $89\% \to 94\%$，FD 持平 | 分布的 FD 用温和的 $\gamma \approx 1.25$；典型性用 $\gamma > 2$ |
:::
