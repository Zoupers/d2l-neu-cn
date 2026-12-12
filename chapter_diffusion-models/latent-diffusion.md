# 潜在扩散与 Transformer（Latent Diffusion and Transformers）
:label:`sec_diffusion-latent`

直接在像素空间（pixel space）里运行扩散模型（diffusion model），会在每一个采样步（sampling step）上、对每一个像素评估去噪网络（denoising network）。$28 \times 28$ 的灰度图像只有 $784$ 个数，一张 $512 \times 512$ 的 RGB 照片则有 $786{,}432$ 个；正如 :numref:`subsec_diffusion-design-space-scales` 所示，这些高频（high-frequency）维度大多承载着察觉不到的细纹理。*潜在扩散*（latent diffusion）:cite:`Rombach.Blattmann.Lorenz.ea.2022` 把感知压缩（perceptual compression）和语义生成（semantic generation）分开：变分自编码器（variational autoencoder）先把每张图像压成更低维的*潜变量*（latent）空间网格，扩散模型再在这个潜在空间（latent space）里训练和采样，每步浮点运算次数（FLOPs）只占一小部分，解码器（decoder）对每个生成样本只运行一次。

第二处架构上的转变，是用*扩散 Transformer*（Diffusion Transformer, DiT）:cite:`Peebles.Xie.2023` 换掉卷积（convolution）U-Net。它把图像或潜变量网格当成一串图像块（patch）词元（token）来处理，由零初始化自适应层归一化（`adaLN-Zero`）调制。本节在 Fashion-MNIST 上训练一个 KL 正则的卷积自编码器（autoencoder），在它的 $7 \times 7 \times 4$ 潜变量上做速度（velocity）流匹配（flow matching），诊断解码器失真（distortion）与潜变量可建模性（modelability）:cite:`Dieleman.2025` 之间的权衡，并在不同计算规模上比较 U-Net 与 DiT 这两种骨干（backbone）。

```{.python .input #latent-diffusion-latent-diffusion-and-transformers}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #latent-diffusion-latent-diffusion-and-transformers}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #latent-diffusion-latent-diffusion-and-transformers-1}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

## 感知压缩（Perceptual Compression）

### 像素的代价（The Cost of Pixels）

每一个采样步都在整张图像上评估网络。一次卷积把它的卷积核（kernel）用到每一个像素上，因此 U-Net 的代价随像素数增长；注意力（attention）把每个位置和其余每一个比较，因此代价随位置数的平方增长。一张 $512 \times 512$ 的彩色图像有 $512 \cdot 512 \cdot 3 = 786{,}432$ 个数，五十步的采样器对每一个都要碰五十次。这些数大多在描述细节。把图像写进傅里叶基（Fourier basis）：不超过每幅图像 $k$ 个周期的频率，其个数像 $k^2$ 那样增长，因此大多数坐标属于细的频率；在 :numref:`subsec_diffusion-design-space-scales` 里，Fashion-MNIST 图像的功率从每幅图像一个周期到十四个周期下降了三个数量级。那许多细坐标几乎不占图像的功率。

率–失真理论（rate–distortion theory）给出该丢掉什么的词汇：对每一个失真水平，率–失真函数是一个码（code）每张图像所需的最少比特（:numref:`subsec_mdl-rate-distortion`）。观看者会错过哪些比特，问的是人，不是平方误差（squared error），:citet:`Rombach.Blattmann.Lorenz.ea.2022` 凭观察作了回答：自然图像的似然模型（likelihood model）把大部分比特花在曲线低失真的一端，花在没有人察觉的细节上。他们把这种*感知压缩*留给自编码器，把*语义压缩*（semantic compression）——对图像所示内容的建模——留给扩散模型。Stable Diffusion 的自编码器把一张 $512 \times 512 \times 3$ 的图像映射到 $64 \times 64 \times 4$ 的潜变量，个数少到四十八分之一。每一个扩散步都在潜变量上工作，解码器对每个样本只运行一次。

什么样的潜变量才好？它必须留够解码器还原图像所需的信息，又要让扩散模型容易学，而这两件事彼此拉扯：一个存下每一个像素的潜变量会完美重建，也和像素一样难建模。:citet:`Dieleman.2025` 给这个权衡起了三个量的名字。*率*是潜变量有多少个数，*失真*是解码器丢掉多少，*可建模性*是潜变量上的生成模型做得有多好。我们的自编码器把 784 个数映射到四个通道的 $7 \times 7$ 网格，率是 196 个数（:numref:`fig_diffusion-latent-pipeline`）。

![潜在扩散。编码器（encoder）把图像映射到更小的潜变量，扩散模型在潜变量上训练并采样，解码器把采样得到的潜变量映射回图像。上：我们的自编码器，从 $28 \times 28 \times 1$（784 个数）到 $7 \times 7 \times 4$（196）。下：Stable Diffusion 的，从 $512 \times 512 \times 3$（786,432）到 $64 \times 64 \times 4$（16,384）。](../img/mdl-diffusion-latent-pipeline.svg)
:label:`fig_diffusion-latent-pipeline`

### 自编码器（The Autoencoder）

可建模性是三者里最不明显的，所以先说扩散模型向一个潜变量要什么。它要一个已知的尺度，高斯路径（Gaussian path）的噪声对照它来标定；不要孤立的离群点（outlier）；邻近的潜变量要解成相似的图像，这样稍微有误的潜变量仍然给出一张说得通的图像。只为重建而训练的自编码器，这三样一件也不保证。没有什么阻止它把编码存在一千的尺度上，或者把两个相邻的编码解成一只鞋和一件衬衫。

变分自编码器 :cite:`Kingma.Welling.2014` 对三样都给了补救。编码器对 196 个潜变量数的每一个输出均值 $\boldsymbol\mu$ 和标准差 $\mathbf{s}$，潜变量按 $\mathbf{z} = \boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi$ 抽取，其中 $\boldsymbol\xi$ 是标准正态，解码器把 $\mathbf{z}$ 映射成重建 $\hat{\mathbf{x}}$。损失在重建误差上，再加一项，把每个潜变量数拉向标准正态：

$$\mathcal{L}(\mathbf{x}) = \frac{1}{784}\,\|\mathbf{x} - \hat{\mathbf{x}}\|^2 + \frac{\beta}{196} \sum_{j=1}^{196} \tfrac{1}{2}\left(\mu_j^2 + s_j^2 - 1 - \log s_j^2\right).$$

这个和是 Kullback–Leibler 散度（Kullback–Leibler divergence）$D_{\mathrm{KL}}\big(\mathcal{N}(\boldsymbol\mu, \mathrm{diag}(\mathbf{s}^2))
\,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I})\big)$，也就是证据下界（evidence lower bound）里的那一项（:numref:`sec_mdl-latent-em-elbo`），$\beta$ 是它的权重（不是调度的 $\beta_k$）。对照那三个需要来读，这项损失做两件事。把每个 $\mu_j$ 拉向零、每个 $s_j$ 拉向一，就固定了尺度，并惩罚离群点。训练时抽取 $\mathbf{z}$，噪声的大小是 $\mathbf{s}$，于是解码器见到大约游走 $\mathbf{s}$ 的编码，学会把它们解得相像，这是第三个需要。

这其中有多少发生，取决于 $\beta$。取我们的选择 $\beta = 10^{-4}$，重建仍做主。在这个权重上，KL 项固定尺度，并让编码器的噪声不坍缩到零，但远远太弱，还不能让邻近的潜变量解成相像的图像。这是否要紧并不显然，我们在下面测量。

大型系统的自编码器还多加几样。它们通常带着一个给图像块打分的评论家（critic），以及一项感知损失（perceptual loss）来训练，因为平方误差会把说得通的纹理平均成一片模糊（:numref:`sec_gan_beyond`）；最近的一个大型自编码器 ViTok-v2，在放大时丢掉了评论家，改用固定的感知损失 :cite:`Hansen-Estruch.Chen.Ramanujan.ea.2026`。我们的自编码器两者都不需要，因为它保留的是黑背景上一张小灰度图像四分之一的数值，而 Stable Diffusion 保留的是一张照片的四十八分之一。另一些自编码器把潜变量量化（quantize）成离散词元 :cite:`Esser.Rombach.Ommer.2021,Chang.Zhang.Jiang.ea.2022`，从而得到一个有界的码，没有需要标定的尺度，也正是掩码扩散（masked diffusion）（:numref:`sec_diffusion-discrete`）所处理的那种输入。

我们的自编码器把 U-Net 的残差块（residual block）叠起来，不带嵌入（embedding），宽度为 64 和 128；编码器把分辨率（resolution）减半两次，得到一个 $7 \times 7$ 网格，每个潜变量通道有一个均值和一个对数方差（log variance），解码器与它镜像。

```{.python .input #latent-diffusion-the-autoencoder}
%%tab pytorch
class Autoencoder(nn.Module):  #@save
    """Residual convolutional autoencoder from 28x28x1 images to a 7x7
    Gaussian latent and back; returns the reconstruction and the KL term."""
    def __init__(self, latent_channels=4, ch=64, num_blocks=2):
        super().__init__()
        blocks = lambda a, b: [d2l.UNetBlock(a, b)] + [
            d2l.UNetBlock(b, b) for _ in range(num_blocks - 1)]
        down = lambda c: nn.Conv2d(c, c, 3, stride=2, padding=1)
        head = lambda a, b: [nn.GroupNorm(8, a), nn.SiLU(),
                             nn.Conv2d(a, b, 3, padding=1)]
        self.encoder = nn.Sequential(
            nn.Conv2d(1, ch, 3, padding=1), *blocks(ch, ch),
            down(ch), *blocks(ch, 2 * ch),                       # 14 x 14
            down(2 * ch), *blocks(2 * ch, 2 * ch),               # 7 x 7
            *head(2 * ch, 2 * latent_channels))  # mean and log variance
        self.decoder = nn.Sequential(
            nn.Conv2d(latent_channels, 2 * ch, 3, padding=1),
            *blocks(2 * ch, 2 * ch),
            nn.Upsample(scale_factor=2), *blocks(2 * ch, ch),    # 14 x 14
            nn.Upsample(scale_factor=2), *blocks(ch, ch),        # 28 x 28
            *head(ch, 1))

    def encode(self, x):
        mean, log_var = self.encoder(x).chunk(2, dim=1)
        return mean, log_var.clamp(-30, 20)

    def forward(self, x):
        mean, log_var = self.encode(x)
        z = mean + (0.5 * log_var).exp() * torch.randn_like(mean)
        kl = 0.5 * (mean ** 2 + log_var.exp() - 1 - log_var).mean()
        return self.decoder(z), kl
```

```{.python .input #latent-diffusion-the-autoencoder}
%%tab jax
class Autoencoder(nnx.Module):  #@save
    """Residual convolutional autoencoder from 28x28x1 images to a 7x7
    Gaussian latent and back; returns the reconstruction and the KL term."""
    def __init__(self, latent_channels=4, ch=64, num_blocks=2, *, rngs):
        blocks = lambda a, b: [d2l.UNetBlock(a, b, rngs=rngs)] + [
            d2l.UNetBlock(b, b, rngs=rngs) for _ in range(num_blocks - 1)]
        conv = lambda a, b, **kw: d2l.Conv(a, b, (3, 3), rngs=rngs, **kw)
        down = lambda c: conv(c, c, strides=2, padding=1)
        up = lambda x: jnp.repeat(jnp.repeat(x, 2, axis=1), 2, axis=2)
        head = lambda a, b: [nnx.GroupNorm(a, num_groups=8, epsilon=1e-5,
                                           use_fast_variance=False,
                                           rngs=rngs), nnx.silu, conv(a, b)]
        self.encoder = nnx.Sequential(
            conv(1, ch), *blocks(ch, ch),
            down(ch), *blocks(ch, 2 * ch),                       # 14 x 14
            down(2 * ch), *blocks(2 * ch, 2 * ch),               # 7 x 7
            *head(2 * ch, 2 * latent_channels))  # mean and log variance
        self.decoder = nnx.Sequential(
            conv(latent_channels, 2 * ch), *blocks(2 * ch, 2 * ch),
            up, *blocks(2 * ch, ch),                             # 14 x 14
            up, *blocks(ch, ch),                                 # 28 x 28
            *head(ch, 1))

    def encode(self, x):
        mean, log_var = jnp.split(self.encoder(x), 2, axis=-1)
        return mean, jnp.clip(log_var, -30, 20)

    def __call__(self, x, key):
        mean, log_var = self.encode(x)
        z = mean + jnp.exp(0.5 * log_var) * jax.random.normal(key, mean.shape)
        kl = 0.5 * (mean ** 2 + jnp.exp(log_var) - 1 - log_var).mean()
        return self.decoder(z), kl
```

我们用 `d2l.train_regression`（:numref:`sec_diffusion-denoising`）把它训练 20,000 次更新：该函数在一个损失上跑 Adam，返回训练好的模型、其权重的移动平均（moving average）以及各次损失。学习率（learning rate）沿余弦衰减到零，因此最终权重不必再平均。动手之前先说一句代价：本节训练两个自编码器和十四个扩散模型，每一个 20,000 次更新；在一块 RTX 4090 上，整个笔记本大约要一个半小时，在 CPU 上则久得多。

```{.python .input #latent-diffusion-the-autoencoder-1}
%%tab pytorch
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()
dev = X.device

def batch_fn():
    return X[torch.randint(0, len(X), (128,), device=dev)]

def ae_loss(ae, x, beta=1e-4):
    x_hat, kl = ae(x)
    return ((x_hat - x) ** 2).mean() + beta * kl

torch.manual_seed(1)
ae, _, _ = d2l.train_regression(d2l.Autoencoder().to(dev), ae_loss, batch_fn,
                                20_000, cosine=True)
print(f'{d2l.num_params(ae) / 1e6:.2f}M parameters')
```

```{.python .input #latent-diffusion-the-autoencoder-1}
%%tab jax
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()

def batch_fn(key):
    return X[jax.random.randint(key, (128,), 0, len(X))]

def ae_loss(ae, x, key, beta=1e-4):
    x_hat, kl = ae(x, key)
    return ((x_hat - x) ** 2).mean() + beta * kl

ae, _, _ = d2l.train_regression(d2l.Autoencoder(rngs=nnx.Rngs(1)), ae_loss,
                                batch_fn, 20_000, jax.random.key(1),
                                cosine=True)
print(f'{d2l.num_params(ae) / 1e6:.2f}M parameters')
```

第一行是八张测试图像，第二行是解码器对它们的潜变量均值的输出。

```{.python .input #latent-diffusion-the-autoencoder-2}
%%tab pytorch
with torch.no_grad():
    x_hat = ae.decoder(ae.encode(X_test[:8])[0])
d2l.show_gray(torch.cat([X_test[:8], x_hat]), 2, 8);
```

```{.python .input #latent-diffusion-the-autoencoder-2}
%%tab jax
encode = nnx.jit(lambda ae, x: ae.encode(x))      # mean and log variance
decoder = nnx.jit(lambda ae, z: ae.decoder(z))
x_hat = decoder(ae, encode(ae, X_test[:8])[0])
d2l.show_gray(jnp.concatenate([X_test[:8], x_hat]), 2, 8);
```

重建很难与原图分辨。为了测量，我们用 :numref:`sec_diffusion-images` 的 Fréchet 距离（Fréchet distance, FD），也就是一个小分类器（classifier）`d2l.FeatureCNN` 从两组图像抽出的特征上，所拟合的两个高斯之间的距离。两组真实图像也会因偶然而不同，因此我们把不相交的两批、各 5,000 张测试图像之间的 FD 印成*下限*（floor）。本节所有 FD 都用 5,000 张图像；到 1,000 张时，下限大约高五倍（:numref:`subsec_diffusion-fd-reference`）。

```{.python .input #latent-diffusion-the-autoencoder-3}
%%tab pytorch
cnn = d2l.fashion_feature_cnn(X, y)
f_ref = d2l.fd_features(cnn, X_test[:5000])

def fd(imgs):
    """FD of images against the first 5,000 test images."""
    return d2l.fid_score(d2l.fd_features(cnn, imgs), f_ref)

print(f'floor, the other 5,000 test images: FD {fd(X_test[5000:]):.2f}')
```

```{.python .input #latent-diffusion-the-autoencoder-3}
%%tab jax
cnn = d2l.fashion_feature_cnn(X, y)
f_ref = d2l.fd_features(cnn, X_test[:5000])

def fd(imgs):
    """FD of images against the first 5,000 test images."""
    return d2l.fid_score(d2l.fd_features(cnn, imgs), f_ref)

print(f'floor, the other 5,000 test images: FD {fd(X_test[5000:]):.2f}')
```

用 `fd`，我们现在分批编码并解码其余 5,000 张测试图像 `X_test[5000:]`，同时测量逐像素的平方重建误差和重建的 Fréchet 距离 `fd_rec`：

```{.python .input #latent-diffusion-the-autoencoder-4}
%%tab pytorch
x_hat = d2l.batched(lambda x: ae.decoder(ae.encode(x)[0]), X_test[5000:])
fd_rec = fd(x_hat)
print(f'reconstructions: squared error {((x_hat - X_test[5000:]) ** 2).mean():.4f}'
      f' per pixel, FD {fd_rec:.2f}')
```

```{.python .input #latent-diffusion-the-autoencoder-4}
%%tab jax
x_hat = d2l.batched(lambda x: decoder(ae, encode(ae, x)[0]), X_test[5000:])
fd_rec = fd(x_hat)
print(f'reconstructions: squared error {((x_hat - X_test[5000:]) ** 2).mean():.4f}'
      f' per pixel, FD {fd_rec:.2f}')
```

重建的 FD 是 0.6 到 0.8，对照 0.17 的下限，每像素平方误差大约 0.004。这是自编码器的失真，也是一个完美潜变量模型会得到的分数：若扩散模型抽出的潜变量与编码器产生的完全一样，解码器就会把它们变成重建，差别只在编码器的那一点小噪声之内。下面每一个潜变量模型都对照这个数来读。它是一个参考值（reference），不是下界（lower bound），原因是下面的扰动检验（perturbation test）会表明的。

我们把训练集编码一次，并打印潜变量的标准差（standard deviation）、编码器 $\mathbf{s}$ 的平均，以及全部潜变量值的超额峰度（excess kurtosis）：它对正态分布（normal distribution）为零，少数值离得很远时则很大。

```{.python .input #latent-diffusion-the-autoencoder-5}
%%tab pytorch
encoded = d2l.batched(lambda x: torch.cat(ae.encode(x), 1), X)
mu, log_var = encoded.chunk(2, dim=1)       # mean and log variance
s = (0.5 * log_var).exp()
z = mu + s * torch.randn_like(mu)
scale = 1 / z.std().item()
kurtosis = (((z - z.mean()) * scale) ** 4).mean() - 3
print(f'latent std {z.std():.2f} (scale factor {scale:.2f}), encoder std '
      f'{s.mean():.3f}, excess kurtosis {kurtosis:.2f}')
```

```{.python .input #latent-diffusion-the-autoencoder-5}
%%tab jax
encoded = d2l.batched(lambda x: jnp.concatenate(encode(ae, x), -1), X)
mu, log_var = jnp.split(encoded, 2, axis=-1)  # mean and log variance
s = jnp.exp(0.5 * log_var)
z = mu + s * jax.random.normal(jax.random.key(2), mu.shape)
scale = 1 / float(z.std())
kurtosis = (((z - z.mean()) * scale) ** 4).mean() - 3
print(f'latent std {z.std():.2f} (scale factor {scale:.2f}), encoder std '
      f'{s.mean():.3f}, excess kurtosis {kurtosis:.2f}')
```

潜变量的标准差略低于一，因此我们乘上大约 1.05 的因子 $c$，把它们带到路径噪声的单位方差；超额峰度接近零或为负：没有重尾（heavy tail）。三个需要满足了两个。编码器的标准差是 0.02 到 0.03，因此训练时解码器见到的每个编码，都被大约相当于潜变量散布百分之三的量模糊掉，几乎从不超过十分之一。第三个需要——稍微有误的潜变量仍解成说得通的图像——正是这个很弱的 KL 项没有供给的。

## 潜在空间中的扩散（Diffusion in the Latent Space）

### 潜变量上的同一回归（The Same Regression on Latents）

自编码器固定之后，变的只有数据，这正是这套方案吸引人的地方：前面各节建好的一切都照样用得上。每个批量抽取 128 张训练图像的潜变量 $\mathbf{z}_0 =
c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi)$，像 :citet:`Rombach.Blattmann.Lorenz.ea.2022` 那样每次从编码器的分布里新抽。我们在 :numref:`sec_diffusion-gaussian-paths` 的线性路径（linear path）上训练：构造 $\mathbf{z}_t = (1 - t)\,\mathbf{z}_0 + t\,\boldsymbol\epsilon$，并把网络的输出回归到速度 $\boldsymbol\epsilon - \mathbf{z}_0$。

尺度因子（scale factor）要紧，因为这条路径把数据与单位方差的噪声混合。标准差为五的潜变量，会在每个时刻把对数信噪比（log-SNR）平移 $\log 25$（练习 :exref:`ex_latent-scale-factor`），Stable Diffusion 为此把潜变量乘以 0.18215。网络是 :numref:`sec_diffusion-images` 的 U-Net，四个输入通道、四个输出通道，一个 `loss_fn` 同时服务于图像和潜变量。

```{.python .input #latent-diffusion-the-same-regression-on-latents-1}
%%tab pytorch
path = d2l.GaussianPath.linear()
loss_fn = d2l.regression_loss(path, 'velocity')  # for images or latents

def latent_batch_fn():
    i = torch.randint(0, len(mu), (128,), device=dev)
    return (mu[i] + s[i] * torch.randn_like(mu[i])) * scale

torch.manual_seed(3)
_, unet_latent, _ = d2l.train_regression(
    d2l.UNet(ch=64, in_channels=4, out_channels=4).to(dev), loss_fn,
    latent_batch_fn, 20_000)
```

```{.python .input #latent-diffusion-the-same-regression-on-latents-1}
%%tab jax
path = d2l.GaussianPath.linear()
loss_fn = d2l.regression_loss(path, 'velocity')  # for images or latents

def latent_batch_fn(key):
    k1, k2 = jax.random.split(key)
    i = jax.random.randint(k1, (128,), 0, len(mu))
    return (mu[i] + s[i] * jax.random.normal(k2, mu[i].shape)) * scale

_, unet_latent, _ = d2l.train_regression(
    d2l.UNet(ch=64, in_channels=4, out_channels=4, rngs=nnx.Rngs(3)),
    loss_fn, latent_batch_fn, 20_000, jax.random.key(3))
```

作为参照，我们在像素上训练同一个 U-Net。两次运行都做 20,000 次更新，是 :numref:`sec_diffusion-samplers` 预算的两倍，因为下面的 Transformer 需要更长的训练，而这个像素模型也是它们的参照。

```{.python .input #latent-diffusion-the-same-regression-on-latents-2}
%%tab pytorch
torch.manual_seed(4)
_, unet_pixel, _ = d2l.train_regression(d2l.UNet(ch=64).to(dev), loss_fn,
                                        batch_fn, 20_000)
```

```{.python .input #latent-diffusion-the-same-regression-on-latents-2}
%%tab jax
_, unet_pixel, _ = d2l.train_regression(d2l.UNet(ch=64, rngs=nnx.Rngs(4)),
                                        loss_fn, batch_fn, 20_000,
                                        jax.random.key(4))
```

`sample` 用 `d2l.ode_sample`（:numref:`sec_diffusion-integration`）的 50 步 Euler，从固定噪声抽取 5,000 个样本；`decode` 去掉尺度因子并解码潜变量。下面第一行是像素模型的样本，第二行是潜变量模型解码后的样本。

```{.python .input #latent-diffusion-the-same-regression-on-latents-3}
%%tab pytorch
def sample(net, shape, n=5000):
    """n samples by 50 Euler steps from fixed noise, 1,000 at a time."""
    gen = torch.Generator(dev).manual_seed(0)
    noise = torch.randn(n, *shape, device=dev, generator=gen)
    pred = d2l.make_pred(net, path, 'velocity')
    return d2l.batched(lambda x: d2l.ode_sample(pred, x, path.sigma_bars(50)),
                       noise)

def decode(z):
    return d2l.batched(lambda z_k: ae.decoder(z_k / scale), z)

latent_shape, image_shape = (4, 7, 7), (1, 28, 28)
x_pixel = sample(unet_pixel, image_shape)
x_latent = decode(sample(unet_latent, latent_shape))
fd_pixel, fd_latent = fd(x_pixel), fd(x_latent)
print(f'FD: pixel U-Net {fd_pixel:.2f}, latent U-Net {fd_latent:.2f}')
d2l.show_gray(torch.cat([x_pixel[:8], x_latent[:8]]), 2, 8);
```

```{.python .input #latent-diffusion-the-same-regression-on-latents-3}
%%tab jax
@nnx.jit
def euler50(net, noise):
    pred = d2l.make_pred(net, path, 'velocity')
    return d2l.ode_sample(pred, noise, path.sigma_bars(50))

def sample(net, shape, n=5000):
    """n samples by 50 Euler steps from fixed noise, 1,000 at a time."""
    noise = jax.random.normal(jax.random.key(0), (n, *shape))
    return d2l.batched(lambda x: euler50(net, x), noise)

def decode(z):
    return d2l.batched(lambda z_k: decoder(ae, z_k / scale), z)

latent_shape, image_shape = (7, 7, 4), (28, 28, 1)
x_pixel = sample(unet_pixel, image_shape)
x_latent = decode(sample(unet_latent, latent_shape))
fd_pixel, fd_latent = fd(x_pixel), fd(x_latent)
print(f'FD: pixel U-Net {fd_pixel:.2f}, latent U-Net {fd_latent:.2f}')
d2l.show_gray(jnp.concatenate([x_pixel[:8], x_latent[:8]]), 2, 8);
```

两行都是认得出的衣物。潜变量模型的 FD 大约是 2（2.0 到 2.2），像素模型大约是 1.5。两者都是无条件（unconditional）的，本节所有模型都是，因此都不能与 :numref:`sec_diffusion-images` 那个类别条件（class-conditional）的 0.8 比较。

潜变量模型省下了什么？`train_step_gflops` 计算一个训练步的浮点运算（floating-point operation），对 128 个输入做前向和反向，以十亿计（GFLOP）。

```{.python .input #latent-diffusion-the-same-regression-on-latents-5}
%%tab pytorch
def train_step_gflops(net, loss_fn, shape, batch_size=128):  #@save
    """GFLOP of one training step, forward and backward, on a batch of zeros
    of the given shape."""
    # A local import, so that d2l needs nothing beyond its header's imports
    from torch.utils.flop_counter import FlopCounterMode
    x = torch.zeros(batch_size, *shape, device=next(net.parameters()).device)
    with FlopCounterMode(display=False) as counter:
        loss_fn(net, x).backward()
    return counter.get_total_flops() / 1e9
```

```{.python .input #latent-diffusion-the-same-regression-on-latents-5}
%%tab jax
def train_step_gflops(net, loss_fn, shape, batch_size=128):  #@save
    """GFLOP of one training step, forward and backward, on a batch of zeros
    of the given shape: XLA's estimate for the step lowered for the CPU (for
    a GPU it leaves out the convolutions)."""
    graphdef, params, rest = nnx.split(net, nnx.Param, ...)
    grad = jax.grad(lambda p, r, x, key: loss_fn(nnx.merge(graphdef, p, r),
                                                 x, key))
    args = jax.device_put((params, rest, jnp.zeros((batch_size, *shape)),
                           jax.random.key(0)), jax.devices('cpu')[0])
    return jax.jit(grad).lower(*args).cost_analysis()['flops'] / 1e9
```

计算 `train_step_gflops`，对象是四通道的潜在 U-Net（`latent_shape`）和单通道的像素 U-Net（`image_shape`），就直接比较它们每步的算术代价：

```{.python .input #latent-diffusion-the-same-regression-on-latents-4}
%%tab pytorch
gflops_latent = d2l.train_step_gflops(
    d2l.UNet(ch=64, in_channels=4, out_channels=4).to(dev), loss_fn,
    latent_shape)
gflops_pixel = d2l.train_step_gflops(d2l.UNet(ch=64).to(dev), loss_fn,
                                     image_shape)
print(f'GFLOP per training step: latent U-Net {gflops_latent:.0f}, '
      f'pixel U-Net {gflops_pixel:.0f}')
```

```{.python .input #latent-diffusion-the-same-regression-on-latents-4}
%%tab jax
gflops_latent = d2l.train_step_gflops(
    d2l.UNet(ch=64, in_channels=4, out_channels=4, rngs=nnx.Rngs(0)), loss_fn,
    latent_shape)
gflops_pixel = d2l.train_step_gflops(d2l.UNet(ch=64, rngs=nnx.Rngs(0)),
                                     loss_fn, image_shape)
print(f'GFLOP per training step: latent U-Net {gflops_latent:.0f}, '
      f'pixel U-Net {gflops_pixel:.0f}')
```

潜在 U-Net 每步大约需要十几 GFLOP，像素 U-Net 大约 200。潜变量网络的每一次求值，无论在训练中还是在每个采样步上，算术量都不到像素网络的十分之一。

### 解码器容差与模型误差（Decoder Tolerance and Model Error）

于是潜变量模型便宜得多，也差一些：它的 FD 大约是像素模型的 1.4 倍，大约是重建的三倍。用 Dieleman 的话说，196 个数的率带着 0.6 到 0.8 的失真，从那里到样本的距离度量的是可建模性。这个差距从何而来？可以想到两个原因。潜变量模型可能抽到与编码器不一样的潜变量，那是它自己的误差。或者它抽到的潜变量只是稍微偏了一点，而一个在大约为散布百分之三的挪动上训练出来的解码器，可能把它们变成糟糕的图像。很弱的 KL 项让第二个原因说得通。

为了把二者分开，我们造一个能容忍错误编码的解码器，先核验它确实如此，再在它的潜变量上训练潜变量模型。如果差距来自不容差，它们的样本就应当向重建靠拢。候选是第二个自编码器，用十倍的 KL 权重来训练。检验故意去解错误的潜变量：另外 5,000 张测试图像的潜变量均值，加上 $\sigma$ 倍于潜变量标准差的高斯噪声。我们先预言结果：第二个编码器应当把编码模糊得更厉害，因此它的解码器应当容忍更大的误差，重建也更差。

```{.python .input #latent-diffusion-reading-the-result-1}
%%tab pytorch
torch.manual_seed(9)
ae_10, _, _ = d2l.train_regression(
    d2l.Autoencoder().to(dev), lambda ae, x: ae_loss(ae, x, beta=1e-3),
    batch_fn, 20_000, cosine=True)
```

```{.python .input #latent-diffusion-reading-the-result-1}
%%tab jax
ae_10, _, _ = d2l.train_regression(
    d2l.Autoencoder(rngs=nnx.Rngs(9)),
    lambda ae, x, key: ae_loss(ae, x, key, beta=1e-3), batch_fn, 20_000,
    jax.random.key(9), cosine=True)
```

`perturbed_decodes` 打印编码器标准差相对于潜变量标准差的倍数、重建误差和 FD，并对每个 $\sigma$ 打印解码图像的均方变化及其 FD。

```{.python .input #latent-diffusion-reading-the-result-2}
%%tab pytorch
def perturbed_decodes(ae, x, sigmas=(0.1, 0.3, 0.5)):
    """Decode the latent means of x, and the means plus Gaussian noise of
    sigma times their standard deviation."""
    mu, log_var = d2l.batched(lambda x: torch.cat(ae.encode(x), 1),
                              x).chunk(2, dim=1)
    x_rec = d2l.batched(ae.decoder, mu)
    print(f'  encoder std {(0.5 * log_var).exp().mean() / mu.std():.3f}, '
          f'reconstructions: error {((x_rec - x) ** 2).mean():.4f}, '
          f'FD {fd(x_rec):.2f}')
    gen = torch.Generator(dev).manual_seed(0)
    eps = torch.randn(mu.shape, device=dev, generator=gen)
    for sigma in sigmas:
        x_noisy = d2l.batched(ae.decoder, mu + sigma * mu.std() * eps)
        print(f'  sigma {sigma}: change {((x_noisy - x_rec) ** 2).mean():.4f} '
              f'per pixel, FD {fd(x_noisy):.2f}')

for beta, model in ((1e-4, ae), (1e-3, ae_10)):
    print(f'beta {beta:g}')
    perturbed_decodes(model, X_test[5000:])
```

```{.python .input #latent-diffusion-reading-the-result-2}
%%tab jax
def perturbed_decodes(ae, x, sigmas=(0.1, 0.3, 0.5)):
    """Decode the latent means of x, and the means plus Gaussian noise of
    sigma times their standard deviation."""
    mu, log_var = jnp.split(
        d2l.batched(lambda x: jnp.concatenate(encode(ae, x), -1), x), 2,
        axis=-1)
    x_rec = d2l.batched(lambda z: decoder(ae, z), mu)
    print(f'  encoder std {jnp.exp(0.5 * log_var).mean() / mu.std():.3f}, '
          f'reconstructions: error {((x_rec - x) ** 2).mean():.4f}, '
          f'FD {fd(x_rec):.2f}')
    eps = jax.random.normal(jax.random.key(0), mu.shape)
    for sigma in sigmas:
        x_noisy = d2l.batched(lambda z: decoder(ae, z),
                              mu + sigma * mu.std() * eps)
        print(f'  sigma {sigma}: change {((x_noisy - x_rec) ** 2).mean():.4f} '
              f'per pixel, FD {fd(x_noisy):.2f}')

for beta, model in ((1e-4, ae), (1e-3, ae_10)):
    print(f'beta {beta:g}')
    perturbed_decodes(model, X_test[5000:])
```

两个预言都成立。十倍的权重让编码器把每个编码模糊到潜变量散布的大约五分之一，是先前的七倍，重建大约差 0.3。在一半散布处，弱解码器的 FD 跳到 3 以上，能容忍的那个停在 1.3 附近。然而两边解码图像的变化差不多一样大，每像素 0.053 到 0.055，对照 0.061 到 0.062。更强的 KL 项并没有教会解码器忽略一个错误的编码。它教会解码器把错误的编码解成另一件说得通的衣物，而这正是 Fréchet 距离所奖励的。

打印结果里还有一点小意外。对两个自编码器，一点噪声都会把 FD 降到重建之下（两者都在 $\sigma = 0.1$，能容忍的那个在 $\sigma = 0.3$ 还进一步下降），尽管解码图像离开了原图。一个说得通的原因是：解码每个编码的均值，得到的图像稍微过于光滑，那是解码器在训练中见过的那些编码上的平均，而一点噪声恢复了真实图像的一部分变化；这里没有单元格去检验这一点。不论哪一种，印出的数字都定下了要紧的那一点：重建 FD 是参考值，不是潜变量模型越不过去的界。

更能容忍的解码器会给出更好的样本吗？`latent_unet_fd` 把上面的配方用到给定自编码器的潜变量上：潜在 U-Net 训练 20,000 次更新，用 50 步 Euler 采样，返回解码样本的 FD。每个自编码器我们从两个随机种子（seed）训练两个。

```{.python .input #latent-diffusion-reading-the-result-3}
%%tab pytorch
def latent_unet_fd(ae, seed):
    """FD of a latent U-Net trained on the latents of ae as above."""
    mu, log_var = d2l.batched(lambda x: torch.cat(ae.encode(x), 1),
                              X).chunk(2, dim=1)
    s = (0.5 * log_var).exp()
    c = 1 / (mu + s * torch.randn_like(mu)).std()   # the scale factor

    def latent_batch():
        i = torch.randint(0, len(mu), (128,), device=dev)
        return (mu[i] + s[i] * torch.randn_like(mu[i])) * c

    torch.manual_seed(seed)
    _, net, _ = d2l.train_regression(
        d2l.UNet(ch=64, in_channels=4, out_channels=4).to(dev), loss_fn,
        latent_batch, 20_000)
    z = sample(net, latent_shape)
    return fd(d2l.batched(lambda z_k: ae.decoder(z_k / c), z))

for beta, model in ((1e-4, ae), (1e-3, ae_10)):
    fds = [latent_unet_fd(model, seed) for seed in (10, 11)]
    print(f'beta {beta:g}: latent U-Net FD {fds[0]:.2f} and {fds[1]:.2f}')
```

```{.python .input #latent-diffusion-reading-the-result-3}
%%tab jax
def latent_unet_fd(ae, seed):
    """FD of a latent U-Net trained on the latents of ae as above."""
    mu, log_var = jnp.split(
        d2l.batched(lambda x: jnp.concatenate(encode(ae, x), -1), X), 2,
        axis=-1)
    s = jnp.exp(0.5 * log_var)
    key_z, key_train = jax.random.split(jax.random.key(seed))
    c = 1 / (mu + s * jax.random.normal(key_z, mu.shape)).std()  # scale

    def latent_batch(key):
        k1, k2 = jax.random.split(key)
        i = jax.random.randint(k1, (128,), 0, len(mu))
        return (mu[i] + s[i] * jax.random.normal(k2, mu[i].shape)) * c

    _, net, _ = d2l.train_regression(
        d2l.UNet(ch=64, in_channels=4, out_channels=4, rngs=nnx.Rngs(seed)),
        loss_fn, latent_batch, 20_000, key_train)
    z = sample(net, latent_shape)
    return fd(d2l.batched(lambda z_k: decoder(ae, z_k / c), z))

for beta, model in ((1e-4, ae), (1e-3, ae_10)):
    fds = [latent_unet_fd(model, seed) for seed in (10, 11)]
    print(f'beta {beta:g}: latent U-Net FD {fds[0]:.2f} and {fds[1]:.2f}')
```

并不会。十倍权重上的每一个潜在 U-Net，都比弱权重上的每一个更差，大约半分（0.4 到 0.8）。这至少是任一自编码器两粒种子之间差距的两倍半，十倍自编码器的样本也离它自己的重建更远。如果原因是不容差，能容忍的解码器本应把差距缩小；没有任何一次运行是这样。扰动检验添上第二条线索。潜变量散布一半的噪声，让能容忍的解码器只付出大约 1.3 的 FD，而在它的潜变量上训练的潜变量模型却得到 2.6 到 2.8。因此这些模型弄错的，并不是正确潜变量上的一个小随机误差：它们的误差比这更大，或者是另一种。在我们的规模上，这个差距是潜变量模型自己的误差。

这并没有因此放过自编码器。同一个 U-Net，用同一套配方，在一个编码器的潜变量上明显差于另一个，因此是编码器决定了潜变量模型的活儿有多难。这就是 Dieleman 的可建模性：自编码器的一个性质，只有训练好的扩散模型才能量出来。KL 权重因此是一个真实的选择，而在这里小的那个才对：更强的 KL 项让重建和样本都变差。练习 :exref:`ex_latent-bottleneck` 把权重往两个方向再推。

那么，是什么让潜变量容易建模？2024 年以来的工作，指向的与其说是 KL 权重，不如说是潜变量代表什么。REPA :cite:`Yu.Kwak.Jang.ea.2025` 加上一项损失，把扩散模型的隐藏状态（hidden state）与一个预训练图像编码器的特征对齐，例如 DINOv2，达到给定样本质量要快上好几倍。表示自编码器（representation autoencoder）:cite:`Zheng.Ma.Tong.ea.2026` 走得更远，干脆去掉 KL 正则的编码器：一个冻结的预训练编码器提供潜变量，只训练解码器来求它的逆。这样的潜变量，通道比压缩型的多得多，按上面的推理本该算作不利，扩散模型却学得更容易。在这些潜变量里，邻近的点代表相似的物体，而不是相似的像素。一个按意义组织的潜变量，看来比一个仅仅又小又光滑的更要紧。

在 $28 \times 28$ 上，这笔交换并不划算。像素模型本来就便宜，自编码器还要单独训练一次，潜变量样本的分数也更差。

## Transformer 骨干（The Transformer Backbone）

U-Net 把卷积网络的假设建在里面：近处的像素最要紧，同一组特征可以出现在任何地方。:numref:`sec_vision-transformer` 的视觉 Transformer（Vision Transformer）少做这样的假设；在图像分类上，数据少时它落后于卷积网络，预训练数据很多时则超过它们。:citet:`Peebles.Xie.2023` 问的是，扩散是不是也这样。

### 图像块与词元（Patches and Tokens）

DiT 像视觉 Transformer 那样读输入。它把图像切成 $p \times p$ 的图像块，把每一块映到宽度 $d$ 的向量，映射是线性的（卷积核大小与步长都是 $p$ 的卷积），加上学到的位置嵌入（position embedding），再把词元送进前置归一化（pre-norm）的 Transformer 块（Transformer block）（:numref:`sec_transformer-block`）。$p = 4$ 时，一张 $28 \times 28$ 的图像变成 49 个词元，每个 16 个像素；在我们的潜变量上取 $p = 1$，49 个网格位置各自是一个四个数的词元。

输出与分类器的不同。去噪器（denoiser）返回一个与输入同形状的预测，因此 DiT 用最后的线性层把每个词元映射到它那个图像块的值，再把图像块拼回去。每个词元预测自己图像块的速度，并经由注意力得知其余所有词元。若一个像素一个词元，图像的词元会多到 16 倍，注意力的代价会多到 256 倍。

### 自适应层归一化（Adaptive Layer Norm）

Transformer 还需要时间 $t$，可能还需要一个标签。:numref:`sec_diffusion-images` 的 U-Net 的做法，是把嵌入后的时间与标签的一个学到的投影，加到每个块的特征图（feature map）上，每个通道一个移位（shift）。自适应层归一化保留这个移位，并加上缩放（scale）和门（gate）。

层归一化（layer norm）把每个词元标准化，并施加学到的缩放和移位。在*自适应层归一化*里，缩放 $\mathbf{a}$ 和移位 $\mathbf{b}$ 由条件 $\mathbf{c}$ 算出，它是时间嵌入与标签嵌入之和；这个条件还为每个子层（sublayer）的输出设定一个*门* $\mathbf{g}$。一个块计算

$$
\begin{aligned}
\mathbf{X} &\leftarrow \mathbf{X} + \mathbf{g}_1 \odot \mathrm{Attention}\big(\mathrm{LN}(\mathbf{X}) \odot (1 + \mathbf{a}_1) + \mathbf{b}_1\big),\\
\mathbf{X} &\leftarrow \mathbf{X} + \mathbf{g}_2 \odot \mathrm{MLP}\big(\mathrm{LN}(\mathbf{X}) \odot (1 + \mathbf{a}_2) + \mathbf{b}_2\big),
\end{aligned}
$$

其中 $\mathrm{LN}$ 自己没有缩放或移位，六个向量来自作用在 $\mathrm{SiLU}(\mathbf{c})$ 上的一个线性层，为一张图像的全部词元所共享。于是每张图像一次小小的矩阵乘积，就把每个子层的每个特征调高或调低，而且每个噪声水平（noise level）都不一样。

线性层从零开始，名称 adaLN-Zero 即由此而来。全部门于是都是零，每个块算的都是恒等映射（identity），最后一层同样为零，输出零。训练从一个处处预测零速度的网络出发，每个块随着自己的门变大而开始起作用（:numref:`fig_diffusion-dit-block`）。块里的一切之中，从零开始的门才是该记住的细节。:citet:`Peebles.Xie.2023` 把这个设计与把条件作为额外词元接上去、对条件做交叉注意力（cross-attention）、以及不带门的自适应层归一化作了比较，adaLN-Zero 给出四者里最好的样本。练习 :exref:`ex_latent-zero-gate` 表明，从零开始对前两千次更新做了什么。

一个时间或一个标签是每张图像一个向量，这适合自适应层归一化。图注（caption）是一串向量，来自冻结文本编码器的每个词元一个，对它而言交叉注意力是自然的途径。在*交叉注意力*里，$m$ 个图像词元提供查询（query），$n$ 个图注词元提供键（key）和值（value），因此输出对每个图像词元有一行，也就是图像的形状 :cite:`Rombach.Blattmann.Lorenz.ea.2022`；:citet:`Esser.Kulal.Blattmann.ea.2024` 的多模态（multimodal）DiT 则把图像词元和图注词元放进同一个序列。训练时随机丢掉图注，使空图注成为无分类器引导（classifier-free guidance）的空标签（null label）（:numref:`subsec_diffusion-images-guided`）。

![扩散 Transformer。左：$4 \times 4$ 的图像块成为 49 个带学到位置的词元。中：一个 DiT 块；条件 $\mathbf{c}$ 是时间嵌入与标签嵌入之和，为每个子层设定一个移位、一个缩放和一个门，门从零开始。右：最后的自适应层归一化与一个零初始化的线性层，把每个词元映射到它的图像块。](../img/mdl-diffusion-dit-block.svg)
:label:`fig_diffusion-dit-block`

`DiTBlock` 在 `ViTBlock`（:numref:`sec_vision-transformer`）上构建这个块，以 `ada` 为那个线性映射。

```{.python .input #latent-diffusion-adaptive-layer-norm-1}
%%tab pytorch
class DiTBlock(d2l.ViTBlock):  #@save
    """ViTBlock with adaLN-Zero: the condition c sets a shift, a scale and a
    gate for each sublayer; the gates start at zero."""
    def __init__(self, num_hiddens, mlp_num_hiddens, num_heads):
        super().__init__(num_hiddens, mlp_num_hiddens, num_heads, dropout=0.0,
                         use_bias=True)
        ln = lambda: nn.LayerNorm(num_hiddens, elementwise_affine=False,
                                  eps=1e-6)
        self.norm1, self.norm2 = ln(), ln()
        self.ada = nn.Sequential(nn.SiLU(),
                                 nn.Linear(num_hiddens, 6 * num_hiddens))
        nn.init.zeros_(self.ada[1].weight), nn.init.zeros_(self.ada[1].bias)

    def forward(self, X, c):
        shift1, scale1, gate1, shift2, scale2, gate2 = (
            self.ada(c)[:, None].chunk(6, dim=-1))
        X_mod = self.norm1(X) * (1 + scale1) + shift1
        X = X + gate1 * self.attention(X_mod, X_mod, X_mod)
        return X + gate2 * self.ffn(self.norm2(X) * (1 + scale2) + shift2)
```

```{.python .input #latent-diffusion-adaptive-layer-norm-1}
%%tab jax
class DiTBlock(d2l.ViTBlock):  #@save
    """ViTBlock with adaLN-Zero: the condition c sets a shift, a scale and a
    gate for each sublayer; the gates start at zero."""
    def __init__(self, num_hiddens, mlp_num_hiddens, num_heads, *, rngs):
        super().__init__(num_hiddens, mlp_num_hiddens, num_heads, 0.0,
                         use_bias=True, rngs=rngs)
        ln = lambda: nnx.LayerNorm(num_hiddens, epsilon=1e-6, use_scale=False,
                                   use_bias=False, rngs=rngs)
        self.norm1, self.norm2 = ln(), ln()
        zeros = nnx.initializers.zeros
        self.ada = nnx.Linear(num_hiddens, 6 * num_hiddens, kernel_init=zeros,
                              bias_init=zeros, rngs=rngs)

    def __call__(self, X, c):
        shift1, scale1, gate1, shift2, scale2, gate2 = jnp.split(
            self.ada(nnx.silu(c))[:, None], 6, axis=-1)
        X_mod = self.norm1(X) * (1 + scale1) + shift1
        X = X + gate1 * self.attention(X_mod, X_mod, X_mod)
        return X + gate2 * self.ffn(self.norm2(X) * (1 + scale2) + shift2)
```

`DiT` 加上图像块嵌入、学到的位置、时间与标签的嵌入，以及最后的自适应层归一化和线性层。

```{.python .input #latent-diffusion-adaptive-layer-norm-2}
%%tab pytorch
class DiT(nn.Module):  #@save
    """Diffusion transformer conditioned on a time t in [0, 1] and, with
    num_classes, on a label y; label num_classes means no label."""
    def __init__(self, img_size=28, patch_size=4, num_channels=1, width=256,
                 depth=6, num_heads=4, num_classes=None):
        super().__init__()
        self.width, self.num_classes = width, num_classes
        self.p, self.g = patch_size, img_size // patch_size
        self.patch = d2l.PatchEmbedding(img_size, patch_size, width,
                                        num_channels)
        self.pos = nn.Parameter(0.02 * torch.randn(1, self.g ** 2, width))
        self.time_mlp = d2l.make_mlp([width] * 3, nn.SiLU())
        self.label_emb = (nn.Embedding(num_classes + 1, width)
                          if num_classes else None)
        self.blks = nn.ModuleList([DiTBlock(width, 4 * width, num_heads)
                                   for _ in range(depth)])
        self.ln = nn.LayerNorm(width, elementwise_affine=False, eps=1e-6)
        self.ada = nn.Sequential(nn.SiLU(), nn.Linear(width, 2 * width))
        self.out = nn.Linear(width, patch_size ** 2 * num_channels)
        for m in (self.ada[1], self.out):
            nn.init.zeros_(m.weight), nn.init.zeros_(m.bias)

    def forward(self, x, t, y=None):
        c = self.time_mlp(d2l.time_embedding(t, self.width))
        if y is not None:
            c = c + self.label_emb(y)
        X = self.patch(x) + self.pos
        for blk in self.blks:
            X = blk(X, c)
        shift, scale = self.ada(c)[:, None].chunk(2, dim=-1)
        X = self.out(self.ln(X) * (1 + scale) + shift)  # (n, g*g, p*p*c)
        n, g, p = len(x), self.g, self.p  # tokens back to pixels
        X = X.reshape(n, g, g, p, p, -1).permute(0, 5, 1, 3, 2, 4)
        return X.reshape(n, -1, g * p, g * p)
```

```{.python .input #latent-diffusion-adaptive-layer-norm-2}
%%tab jax
class DiT(nnx.Module):  #@save
    """Diffusion transformer (NHWC) conditioned on a time t in [0, 1] and,
    with num_classes, on a label y; label num_classes means no label."""
    def __init__(self, img_size=28, patch_size=4, num_channels=1, width=256,
                 depth=6, num_heads=4, num_classes=None, *, rngs):
        self.width, self.num_classes = width, num_classes
        self.p, self.g = patch_size, img_size // patch_size
        self.patch = d2l.PatchEmbedding(img_size, patch_size, width,
                                        num_channels, rngs=rngs)
        self.pos = nnx.Param(
            0.02 * rngs.params.normal((1, self.g ** 2, width)))
        self.time_mlp = d2l.make_mlp([width] * 3, nnx.silu, rngs=rngs)
        init = nnx.initializers.normal(1.0)  # N(0, 1), as in PyTorch
        self.label_emb = (nnx.Embed(num_classes + 1, width, rngs=rngs,
                                    embedding_init=init)
                          if num_classes else None)
        self.blks = nnx.List([DiTBlock(width, 4 * width, num_heads, rngs=rngs)
                              for _ in range(depth)])
        self.ln = nnx.LayerNorm(width, epsilon=1e-6, use_scale=False,
                                use_bias=False, rngs=rngs)
        zeros = nnx.initializers.zeros
        self.ada = nnx.Linear(width, 2 * width, kernel_init=zeros,
                              bias_init=zeros, rngs=rngs)
        self.out = nnx.Linear(width, patch_size ** 2 * num_channels,
                              kernel_init=zeros, bias_init=zeros, rngs=rngs)

    def __call__(self, x, t, y=None):
        c = self.time_mlp(d2l.time_embedding(t, self.width))
        if y is not None:
            c = c + self.label_emb(y)
        X = self.patch(x) + self.pos[...]
        for blk in self.blks:
            X = blk(X, c)
        shift, scale = jnp.split(self.ada(nnx.silu(c))[:, None], 2, axis=-1)
        X = self.out(self.ln(X) * (1 + scale) + shift)  # (n, g*g, p*p*c)
        n, g, p = x.shape[0], self.g, self.p  # tokens back to pixels
        X = X.reshape(n, g, g, p, p, -1).transpose(0, 1, 3, 2, 4, 5)
        return X.reshape(n, g * p, g * p, -1)
```

我们构建一个宽度 256、深度 6、四个头的 DiT，并把八张图像和八个时刻送进去。

```{.python .input #latent-diffusion-adaptive-layer-norm-3}
%%tab pytorch
dit = d2l.DiT().to(dev)       # width 256, depth 6, 4 heads, 4 x 4 patches
x, t = X[:8], torch.rand(8, device=dev)
with torch.no_grad():
    tokens, out = dit.patch(x), dit(x, t)
print('images', tuple(x.shape), '-> tokens', tuple(tokens.shape),
      '-> output', tuple(out.shape))
print(f'parameters: DiT {d2l.num_params(dit) / 1e6:.2f}M, '
      f'U-Net {d2l.num_params(d2l.UNet(ch=64)) / 1e6:.2f}M')
print('output at initialization all zero:', bool((out == 0).all()))
```

```{.python .input #latent-diffusion-adaptive-layer-norm-3}
%%tab jax
dit = d2l.DiT(rngs=nnx.Rngs(0))  # width 256, depth 6, 4 heads, 4 x 4 patches
x, t = X[:8], jax.random.uniform(jax.random.key(5), (8,))
tokens, out = dit.patch(x), dit(x, t)
print('images', x.shape, '-> tokens', tokens.shape, '-> output', out.shape)
print(f'parameters: DiT {d2l.num_params(dit) / 1e6:.2f}M, U-Net '
      f'{d2l.num_params(d2l.UNet(ch=64, rngs=nnx.Rngs(0))) / 1e6:.2f}M')
print('output at initialization all zero:', bool((out == 0).all()))
```

未训练的输出恰好是零，正如所说。DiT 有 7.39 百万个参数，是 U-Net 的六倍，然而下面的缩放实验发现二者每步的算术量大约相等。差别在于各自怎么用权重：卷积把少数权重用在很多位置的每一个上，DiT 把很多权重只用在 49 个词元上。

### 随计算量缩放（Scaling with Compute）

Transformer 比 U-Net 更好吗？只看一个尺寸，这个问题没有一般的答案，因为无论哪一种，更大的网络都胜过更小的。要紧的是各自随着长大怎么改进。:citet:`Peebles.Xie.2023` 训练了四种尺寸的 DiT，每种三个图像块大小。在固定的训练步数上，每次前向的算术量增长，FID 就稳步下降，无论这算术量来自更大的网络还是更小的图像块。他们最大的模型训练了七百万步，在 $256 \times 256$ 的类别条件 ImageNet 上创下新的最佳 FID。

我们在自己的规模上、对两种骨干重复这一测量。两个 DiT 的宽度和深度一起增长，每个头 64 维，与论文里大多数模型一样：DiT-S（宽度 128，深度 4，两个头）和 DiT-M，即上面那个模型。两个 U-Net 把通道数加倍，从 `ch=32` 到上面像素模型的 `ch=64`。每一个都在像素上、用同样的损失和配方训练 20,000 次更新，从不同的种子做两次，我们用一个训练步的浮点运算次数来度量它的大小。

```{.python .input #latent-diffusion-scaling-with-compute-1}
%%tab pytorch
sizes = {'DiT-S': dict(width=128, depth=4, num_heads=2),
         'DiT-M': dict(width=256, depth=6, num_heads=4)}
nets = {'DiT-S': lambda: d2l.DiT(**sizes['DiT-S']),
        'DiT-M': lambda: d2l.DiT(**sizes['DiT-M']),
        'U-Net 32': lambda: d2l.UNet(ch=32),
        'U-Net 64': lambda: d2l.UNet(ch=64)}
seeds = {'DiT-S': (5, 12), 'DiT-M': (6, 13), 'U-Net 32': (7, 14),
         'U-Net 64': (15,)}  # the first U-Net 64 is the pixel model above
runs = {name: dict(fd=[]) for name in nets}
runs['U-Net 64'].update(fd=[fd_pixel], imgs=x_pixel[:8])
for name, make_net in nets.items():
    for seed in seeds[name]:
        torch.manual_seed(seed)
        net = make_net().to(dev)
        _, ema, _ = d2l.train_regression(net, loss_fn, batch_fn, 20_000)
        imgs = sample(ema, image_shape)
        runs[name]['fd'].append(fd(imgs))
        runs[name].setdefault('imgs', imgs[:8])
    runs[name].update(params=d2l.num_params(net), gflops=d2l.train_step_gflops(
        net, loss_fn, image_shape))
for name, run in runs.items():
    print(f'{name:8} {run["params"] / 1e6:5.2f}M parameters '
          f'{run["gflops"]:4.0f} GFLOP per step   FD '
          + ', '.join(f'{v:.2f}' for v in run['fd']))
```

```{.python .input #latent-diffusion-scaling-with-compute-1}
%%tab jax
sizes = {'DiT-S': dict(width=128, depth=4, num_heads=2),
         'DiT-M': dict(width=256, depth=6, num_heads=4)}
nets = {'DiT-S': lambda rngs: d2l.DiT(**sizes['DiT-S'], rngs=rngs),
        'DiT-M': lambda rngs: d2l.DiT(**sizes['DiT-M'], rngs=rngs),
        'U-Net 32': lambda rngs: d2l.UNet(ch=32, rngs=rngs),
        'U-Net 64': lambda rngs: d2l.UNet(ch=64, rngs=rngs)}
seeds = {'DiT-S': (5, 12), 'DiT-M': (6, 13), 'U-Net 32': (7, 14),
         'U-Net 64': (15,)}  # the first U-Net 64 is the pixel model above
runs = {name: dict(fd=[]) for name in nets}
runs['U-Net 64'].update(fd=[fd_pixel], imgs=x_pixel[:8])
for name, make_net in nets.items():
    for seed in seeds[name]:
        net = make_net(nnx.Rngs(seed))
        _, ema, _ = d2l.train_regression(net, loss_fn, batch_fn, 20_000,
                                         jax.random.key(seed))
        imgs = sample(ema, image_shape)
        runs[name]['fd'].append(fd(imgs))
        runs[name].setdefault('imgs', imgs[:8])
    runs[name].update(params=d2l.num_params(net), gflops=d2l.train_step_gflops(
        net, loss_fn, image_shape))
for name, run in runs.items():
    print(f'{name:8} {run["params"] / 1e6:5.2f}M parameters '
          f'{run["gflops"]:4.0f} GFLOP per step   FD '
          + ', '.join(f'{v:.2f}' for v in run['fd']))
```

我们把每个模型两次运行的平均 FD，对着它每步的浮点运算次数，画在对数轴上。

```{.python .input #latent-diffusion-scaling-with-compute-2}
%%tab pytorch, jax
curves = [[runs['DiT-S'], runs['DiT-M']], [runs['U-Net 32'], runs['U-Net 64']]]
d2l.plot([[run['gflops'] for run in curve] for curve in curves],
         [[sum(run['fd']) / 2 for run in curve] for curve in curves],
         'GFLOP per training step', 'FD (5,000 samples)',
         legend=['DiT-S, DiT-M', 'U-Net ch=32, 64'], xscale='log',
         yscale='log', fmts=('o-', 'D-'))
```

下面的每一个差别，都至少是它所涉及的每个模型两次运行之间差距的两倍，因此三处读数是稳的。第一处是意外。DiT-S 的参数量和 `ch=64` 的 U-Net 一样多，1.26 百万对 1.20 百万，FD 却是它的三倍；DiT-M 的参数量是六倍，仍然落后。在 $28 \times 28$ 的衣物上，建在卷积里的那些假设，比参数量增到六倍更值钱。

按计算量来量，U-Net 在两档上仍然领先，只是领先得少一些。小的一端，`ch=32` 的 U-Net 每步大约 50 GFLOP，分数大约 2.5；DiT-S 的算术量少三分之一，分数是 4.5 到 4.9。200 GFLOP 附近，U-Net 大约 1.5，DiT-M 是 1.7 到 1.9。然而 Transformer 长大时增益更多：5.8 倍的计算量把 DiT 的 FD 除以 2.5 到 2.8，四倍的计算量只把 U-Net 的大约除以 1.65。图上它的那条线更陡。

下面几行是 DiT-S、DiT-M 和两个 U-Net 的前八个样本，抽自同一噪声。

```{.python .input #latent-diffusion-scaling-with-compute-3}
%%tab pytorch
d2l.show_gray(torch.cat([run['imgs'] for run in runs.values()]), 4, 8);
```

```{.python .input #latent-diffusion-scaling-with-compute-3}
%%tab jax
d2l.show_gray(jnp.concatenate([run['imgs'] for run in runs.values()]), 4, 8);
```

四个模型在每一列大多画出同一件衣物，因为每一个都在积分一条把一张噪声图像送到一张图像的常微分方程（ordinary differential equation, ODE）；有一两列里衣物本身变了。这八列里几乎看不出，最上面一行的 FD 是最下面一行的三倍。Fréchet 距离经由分类器的特征比较成千上万个样本；我们的眼睛比较八个。

我们的四个点展示不了那个让 Transformer 在大规模上成为骨干的主张：它在计算量的多个数量级上持续变好，配方简单到只是把它做得更宽、更深。那个趋势是 Peebles 和 Xie 的，不是我们的。我们的图有更陡的斜率，但两条线没有交叉。趋势之外让 Transformer 吸引人的，是它的算术跑成大矩阵乘积，因此把语言模型（language model）做到大规模的那些方法可以照搬过来。

## 表示与骨干的选择（Choice of Representation and Backbone）

本节的两半在最后一个实验里会合。Transformer 在潜在空间里有帮助吗？我们在潜变量上训练 DiT-M，图像块大小为 1，使它看到 49 个词元，与在像素上时一样，每步算术量也相同，是潜在 U-Net 的十二到十七倍。

```{.python .input #latent-diffusion-scaling-with-compute-4}
%%tab pytorch
torch.manual_seed(8)
net = d2l.DiT(img_size=7, patch_size=1, num_channels=4,
              **sizes['DiT-M']).to(dev)
_, dit_latent, _ = d2l.train_regression(net, loss_fn, latent_batch_fn, 20_000)
gflops = d2l.train_step_gflops(net, loss_fn, latent_shape)
print(f'latent DiT-M, {gflops:.0f} GFLOP per step: FD '
      f'{fd(decode(sample(dit_latent, latent_shape))):.2f}; latent U-Net '
      f'{fd_latent:.2f}; reconstructions {fd_rec:.2f}')
```

```{.python .input #latent-diffusion-scaling-with-compute-4}
%%tab jax
net = d2l.DiT(img_size=7, patch_size=1, num_channels=4, **sizes['DiT-M'],
              rngs=nnx.Rngs(8))
_, dit_latent, _ = d2l.train_regression(net, loss_fn, latent_batch_fn, 20_000,
                                        jax.random.key(8))
gflops = d2l.train_step_gflops(net, loss_fn, latent_shape)
print(f'latent DiT-M, {gflops:.0f} GFLOP per step: FD '
      f'{fd(decode(sample(dit_latent, latent_shape))):.2f}; latent U-Net '
      f'{fd_latent:.2f}; reconstructions {fd_rec:.2f}')
```

潜在 DiT-M 的 FD 大约是 2（1.8 到 2.2），与潜在 U-Net（1.9 到 2.2）大约相同，并且像它们一样落在重建 FD 的大约三倍。潜变量在这里也没有帮上 Transformer：在相等的计算量上，潜在 DiT-M 并不比像素上的那个更好，而最好的像素模型胜过本节的每一个潜变量模型。

那么，潜变量什么时候配得上它的自编码器？它省下的随像素数增长，它的代价——自编码器的失真，以及更难的建模——却不增长。在 $512 \times 512$ 上，Stable Diffusion 潜变量上的 U-Net 处理的位置少到六十四分之一，算术量大约也按这个因子下降：我们的像素 U-Net 位置是十六倍，算术量是潜在那个的 13 到 18 倍。这份节省用在每一次训练更新上，也用在五十个采样步的每一步上，到了那个尺寸，它盖过自编码器的代价。

对 Transformer，算术是另一回事。在 $64 \times 64 \times 4$ 的潜变量上用大小为 2 的图像块，DiT 看到 1,024 个词元；在像素上用大小为 16 的图像块，它以几乎相同的代价看到同样的 1,024 个词元（练习 :exref:`ex_latent-compression-arithmetic`）。自编码器并没有为 Transformer 省下词元。它用一个学到的非线性（nonlinear）嵌入，换掉 $16 \cdot 16 \cdot 3 =
768$ 个原始像素值的线性嵌入。那么多个值的线性嵌入很难对付噪声：噪声填满全部 768 个维度，图像却靠近一个维数低得多的集合。两个最近的设计围着这个问题来造像素 Transformer。:citet:`Li.He.2026` 保留大图像块，预测干净图像而不是噪声或速度（练习 :exref:`ex_latent-large-patches`），沙漏 Transformer（hourglass transformer）:cite:`Crowson.Baumann.Birch.ea.2024` 则采取 U-Net 的多分辨率（multi-resolution）形状，在细的层级上只做局部注意力，使代价只随像素线性增长。

总而言之：对像素空间扩散放得进计算预算的低分辨率图像，直接用 U-Net 扩散像素。对高分辨率图像，用轻度 KL 正则的自编码器给出的潜变量来做扩散，把自编码器当作生成流水线里同时管着重建失真和潜变量可建模性的核心部分，并在跨很大的计算预算去缩放时使用 DiT 骨干。

## 小结

潜在扩散经由 KL 正则的自编码器，把图像压进更低维的空间网格，把潜变量重缩放到单位标准差，并在潜在空间里做标准的扩散或流匹配回归。自编码器在率（潜变量维数）、失真（重建 FD）和可建模性（扩散模型学习潜变量分布有多容易）之间取得平衡：提高 KL 权重 $\beta$，解码器更能容忍随机的潜变量扰动，重建质量和生成样本的 FD 却都变差。对去噪骨干本身，扩散 Transformer（DiT）把图像或潜变量网格切成图像块词元，并经由 `adaLN-Zero`，即带零初始化残差门的自适应层归一化，注入条件。在 $28 \times 28$ 图像的小计算预算上，卷积 U-Net 在相等的浮点运算次数下胜过 DiT，而随着每步计算量放大，DiT 的改进斜率更陡。

## 练习

1. **潜变量的尺度。** 线性路径把数据与单位方差的噪声混合。
    1. 设每个潜变量值的标准差是 $\varsigma$ 而不是一。证明它在时刻 $t$ 的信噪比（signal-to-noise ratio）是 $\varsigma^2 (1 - t)^2 / t^2$，因此对数信噪比在每个时刻都平移 $\log \varsigma^2$。
    1. $\varsigma = 5$ 的潜变量在哪个时刻，具有 $\varsigma = 1$ 的潜变量在 $t = \tfrac12$ 时的信噪比？均匀抽取的训练时刻里，有多大比例落在信号仍然压过噪声的地方？
    1. [code] 在乘以 $5c$ 而不是 $c$ 的潜变量上训练潜在 U-Net，并比较解码后的 FD。把结果与调度如何随分辨率平移联系起来（:numref:`subsec_diffusion-design-space-scales`）。
   :exlabel:`ex_latent-scale-factor`
1. **高分辨率下的词元。** Stable Diffusion 的自编码器把 $512 \times 512 \times 3$ 的图像映射到 $64 \times 64 \times 4$。
    1. 图像块大小为 2 时，DiT 在潜变量上看到多少词元；图像块大小为 16 时，在像素上看到多少？两种情形下每个词元各携带多少个数？
    1. 宽度为 $d$ 的 DiT 块大约有 $12 d^2$ 个权重，一个训练步对每个权重、每个词元大约花费六次浮点运算，外加注意力。估计宽度 1,152、深度 28、图像块为 2 的 DiT，在潜变量上、批量为 256 时一个训练步的浮点运算次数。其中注意力占多大？
    1. 对像素上大小为 16 的图像块重复这一估计。这一步的代价里，自编码器为 Transformer 省下多少，又为代价随位置数增长的 U-Net 省下多少？
   :exlabel:`ex_latent-compression-arithmetic`
1. [code] **自编码器的宽度与权重。** 率与 KL 权重是自编码器的两个设定。
    1. 训练潜变量通道数为 2、4 和 8 的自编码器，报告各自的重建 FD，以及在每一个上训练的潜在 U-Net 解码后的 FD。这两个数哪一个动得更多，潜变量变大时二者的差距是否合上？这对 Stable Diffusion 自编码器的四个通道，以及后来的 16 个或更多通道，说明什么？
    1. 把本节的扰动潜变量检验推广到 $\beta \in \{0, 10^{-2}\}$，并同时打印潜变量的标准差、编码器的标准差和超额峰度。$\beta = 0$ 时，没有东西把潜变量的尺度拴在一上。为什么尺度因子 $c$ 仍然使它们可用？
    1. 在两个新的自编码器上训练潜在 U-Net。正文里较小的 KL 权重给出更好的样本，这个排序是否延续到 $\beta = 0$？
   :exlabel:`ex_latent-bottleneck`
1. [code] **为什么从零开始。** 把 `ada` 层在 `d2l.DiTBlock` 与 `d2l.DiT` 中的零初始化，换成框架的默认初始化。
    1. 对两种初始化，打印未训练网络输出的大小。
    1. 把两个 DiT-M 都训练 2,000 次更新并画出损失。借助初始化时的恒等来解释差别。
   :exlabel:`ex_latent-zero-gate`
1. **把交叉注意力看成一次查找。** 图像词元 $\mathbf{Y} \in \mathbb{R}^{m \times d}$ 查询图注词元 $\mathbf{X} \in \mathbb{R}^{n \times d}$：查询是 $\mathbf{Q} = \mathbf{Y}\mathbf{W}_q$，键是 $\mathbf{K} = \mathbf{X}\mathbf{W}_k$，值是 $\mathbf{V} = \mathbf{X}\mathbf{W}_v$，该层输出 $\mathrm{softmax}(\mathbf{Q}\mathbf{K}^\top / \sqrt{d})\,\mathbf{V}$。
    1. 证明每个图像位置得到的是图注值向量的一个凸组合（convex combination）。对只有一个词元的空图注，证明每个位置得到同一个向量，因此引导的无条件预测把交叉注意力看成一个学到的常数移位。
    1. 设值改由图像计算，$\mathbf{V} = \mathbf{Y}\mathbf{W}_v$。当 $m \neq n$ 时形状出了什么问题，当 $m = n$ 时这样一层会计算什么？
    1. 在交叉注意力里，图注的键和值不依赖于 $\mathbf{x}_t$；在多模态 DiT 里，图注词元在每个块中都被图像词元更新。对 77 个词元的图注、1,024 个图像词元、以及带引导的 50 步，交叉注意力模型有哪些图注一侧的计算可以对每个样本只做一次，多模态 DiT 的词元计算里有多大比例属于图注？

    *第 (b) 问改编自 CMU 10-423/623，
    [《生成式 AI》（Generative AI）](https://www.cs.cmu.edu/~mgormley/courses/10423/)，
    作业 4 第 2.3 题（2026 年春季）。*
   :exlabel:`ex_latent-cross-attention`
1. [code] **大图像块与干净图像目标。** ● 在像素上训练 `DiT`，取 `patch_size=7`，使它的 16 个词元各自携带 49 个像素值；宽度 32、一个头，以及宽度 256，各训练 10,000 次更新。在同一个速度损失下，给每个宽度两种输出参数化：网络输出速度，或者输出 $\hat{\mathbf{x}}_0$，速度则写成 $(\mathbf{x}_t - \hat{\mathbf{x}}_0)/t$，其中 $t$ 从下方钳在 $0.05$。
    1. 用一张 $2 \times 2$ 的表报告四个模型的 FD。
    1. 在宽度 32、一个词元携带的值比网络的通道还多时，干净图像的输出有没有帮助，到宽度 256 时差距是否合上？
    1. 用 :numref:`sec_diffusion-design-space` 的论证来解释：图像靠近一个维数远低于其像素数的集合，而噪声填满每一个维度。与 :citet:`Li.He.2026` 的发现比较。
   :exlabel:`ex_latent-large-patches`

[讨论](https://d2l.discourse.group/t/36892)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17.7]{.kicker}

潜在扩散与扩散 Transformer（DiT）（Latent Diffusion and Diffusion Transformers (DiT)）<br>**感知压缩（变分自编码器） · 率–失真–可建模性 · 潜变量重缩放 · 图像块词元与 adaLN-Zero · U-Net 与 DiT 的缩放**
:::
:::

::: {.slide title="为什么像素空间扩散撞上计算量的墙（Why Pixel-Space Diffusion Hits a Compute Wall）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **二次与四次的空间缩放：** 一张 $512 \times 512 \times 3$ 的图像有 $786{,}432$ 个数（$1{,}000\times$，多于 $28 \times 28$）；自注意力（self-attention）按 $(HW)^2$ 缩放，贯穿全部 $50$ 个采样步。
- **察觉不到的高频比特：** 大多数像素维度携带的是人眼几乎注意不到的细颗粒。
- **两项突破：** 用感知自编码器压进潜变量（Rombach 等人，2022），并用图像块词元的扩散 Transformer 换掉 U-Net（Peebles 与 Xie，2023）。
:::

::: {.col .fig .big}
@fig:ch17-diff-pixel-compute-wall
:::
:::
:::

::: {.slide title="感知压缩对语义压缩（Perceptual vs. Semantic Compression）"}
[潜在扩散的流水线]{.kicker}

潜在扩散把图像生成分解成一个冻结的**感知自编码器** $(\mathcal{E}, \mathcal{D})$，以及一个在 $\mathbf{z}_0 = \mathcal{E}(\mathbf{x}_0)$ 上训练的**潜在扩散模型**：

::: {.cols .vc}
::: {.col}
- **空间压缩比：**
  - *我们的 Fashion-MNIST 基准：* $28 \times 28 \times 1$（$784$ 个像素）$\to$ $7 \times 7 \times 4$（$196$ 个潜变量，$4\times$ 压缩，空间位置少 $16\times$）。
  - *Stable Diffusion：* $512 \times 512 \times 3$（$786{,}432$ 个数）$\to$ $64 \times 64 \times 4$（$16{,}384$ 个潜变量，**$48\times$ 压缩**，空间位置少 $64\times$）。
- **三方权衡（Dieleman，2025）：**
  - **率：** 潜变量维数（$196$）。
  - **失真：** 解码器的重建损失 $\mathcal{D}(\mathcal{E}(\mathbf{x}_0))$ 相对 $\mathbf{x}_0$。
  - **可建模性：** 扩散模型学习潜变量分布有多容易。
:::

::: {.col .fig}
![](../img/mdl-diffusion-latent-pipeline.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="正则化自编码器的潜在空间（Regularizing the Autoencoder Latent Space）"}
[普通自编码器为何做不了扩散]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathcal{L}_{\textrm{AE}}(\mathbf{x}) = \frac{1}{784}\|\mathbf{x} - \mathcal{D}(\mathbf{z})\|^2 + \frac{\beta}{196}\sum_{j=1}^{196} \frac{1}{2}\big(\mu_j^2 + s_j^2 - 1 - \log s_j^2\big)$$

- **可供扩散的潜变量要满足的三件事：**（1）单位尺度，与 $\boldsymbol\epsilon \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 相符，（2）没有重尾离群点，（3）经由 $\mathbf{z} = \boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi$ 得到光滑的解码流形（manifold）。
- **轻的 KL 加权（$\beta = 10^{-4}$）：** 把尺度锚定在 $1$ 附近，并让编码器的噪声不坍缩到零（$s_j \to 0$），同时保住锐利的重建。
:::

::: {.col .fig}
@fig:ch17-diff-kl-vae-reg
:::
:::
:::

::: {.slide title="实现 KL 正则的自编码器（Implementing the KL-Regularized Autoencoder）" only="pytorch"}
[残差卷积编码器与解码器]{.kicker}

我们的 `Autoencoder` 下采样 $28 \times 28 \times 1 \to 14 \times 14 \to 7 \times 7 \times 8$（拆成 $4$ 个均值通道和 $4$ 个截断后的对数方差通道），并在解码器里镜像这一层级：

```{.python #latent-diffusion-exercises}
class Autoencoder(nn.Module):
    def encode(self, x):
        mean, log_var = self.encoder(x).chunk(2, dim=1)
        return mean, log_var.clamp(-30, 20)

    def forward(self, x):
        mean, log_var = self.encode(x)
        z = mean + (0.5 * log_var).exp() * torch.randn_like(mean)
        kl = 0.5 * (mean ** 2 + log_var.exp() - 1 - log_var).mean()
        return self.decoder(z), kl
```
:::

::: {.slide title="实现 KL 正则的自编码器（Implementing the KL-Regularized Autoencoder）" only="jax"}
[残差卷积编码器与解码器]{.kicker}

我们的 `Autoencoder` 下采样 $28 \times 28 \times 1 \to 14 \times 14 \to 7 \times 7 \times 8$（拆成 $4$ 个均值通道和 $4$ 个截断后的对数方差通道），并在解码器里镜像这一层级：

```py
class Autoencoder(nnx.Module):
    def encode(self, x):
        mean, log_var = jnp.split(self.encoder(x), 2, axis=-1)
        return mean, jnp.clip(log_var, -30, 20)

    def __call__(self, x, key):
        mean, log_var = self.encode(x)
        z = mean + jnp.exp(0.5 * log_var) * jax.random.normal(key, mean.shape)
        kl = 0.5 * (mean ** 2 + jnp.exp(log_var) - 1 - log_var).mean()
        return self.decoder(z), kl
```
:::

::: {.slide title="自编码器重建与失真参考（Autoencoder Reconstructions & Distortion Reference）"}
[在 Fashion-MNIST 上测量重建质量]{.kicker}

我们把残差卷积 `Autoencoder`（$2.4\text{M}$ 个参数）用余弦衰减的 Adam 训练 $20{,}000$ 次更新，取 $\beta = 10^{-4}$，并把 $5{,}000$ 张测试重建对照 $5{,}000$ 张图像的真实对真实 FD 下限（$0.17$）来打分：

@!latent-diffusion-the-autoencoder-2

@latent-diffusion-the-autoencoder-4

::: {.d2l-note}
**重建参考（$\mathrm{FD} \approx 0.65$–$0.80$）：** 若一个潜在扩散模型生成的正是编码器的潜变量分布，解码它的样本就会得到这个重建 FD。
:::
:::

::: {.slide title="标定潜变量尺度与尾部峰度（Calibrating Latent Scale and Tail Kurtosis）"}
[对准单位方差的噪声调度]{.kicker}

::: {.cols .vc}
::: {.col}
@latent-diffusion-the-autoencoder-5

- **必须的尺度因子 $c = 1/\mathrm{std}(\mathbf{z})$：** 未缩放、标准差为 $\varsigma$ 的潜变量把对数信噪比平移 $+\log \varsigma^2$（Stable Diffusion 的 $\varsigma \approx 5.5$ 使用 $c = 0.18215$，以避免 $+3.4\text{ nat}$ 的平移）。
- **亚高斯尾：** 超额峰度 $\le 0$ 表明 KL 惩罚去掉了重尾离群点。
:::

::: {.col .fig}
@fig:ch17-diff-latent-scale-factor
:::
:::
:::

::: {.slide title="像素 U-Net 与潜在 U-Net：质量与浮点运算（Pixel U-Net vs. Latent U-Net: Quality and FLOPs）"}
[在潜在空间里做同样的流匹配]{.kicker}

在重缩放后的潜变量 $\mathbf{z}_0 = c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi) \in \mathbb{R}^{4 \times 7 \times 7}$ 上，速度回归损失 $\mathbb{E}\|\mathbf{u}_{\boldsymbol\theta}(\mathbf{z}_t, t) - (\boldsymbol\epsilon - \mathbf{z}_0)\|^2$ 和 50 步 Euler 常微分方程采样器照原样运行：

::: {.cols .vc}
::: {.col}
@!latent-diffusion-the-same-regression-on-latents-4

- **每步计算量削减 $>13\times$：** 潜在 U-Net（$7 \times 7$ 输入）每个训练步只需 **$\approx 12$–$15\text{ GFLOP}$**，对照像素 U-Net 的 **$\approx 200\text{ GFLOP}$**（$28 \times 28$ 输入）。
- **$28 \times 28$ 上的可建模性差距：** 解码后的潜变量样本为 $\mathrm{FD} \approx 2.0$–$2.2$，像素 U-Net 为 $\approx 1.5$，自编码器重建为 $\approx 0.7$。
:::

::: {.col .fig}
@!latent-diffusion-the-same-regression-on-latents-3
:::
:::
:::

::: {.slide title="诊断潜变量差距：解码器对扩散误差（Diagnosing the Latent Gap: Decoder vs. Diffusion Error）"}
[检验十倍更强的 KL 权重（β = 10⁻³）]{.kicker}

解码后的潜在扩散样本为什么是 $\mathrm{FD} \approx 2.0$，重建却是 $\approx 0.7$？我们训练第二个自编码器 `ae_10`，KL 权重高出 $10\times$（$\beta = 10^{-3}$），来检验两个互相竞争的假设：

- **假设 A：解码器不容差。** 在 $\beta = 10^{-4}$ 时，编码器把编码只模糊了 $\mathbf{s}/\mathrm{std}(\boldsymbol\mu) \approx 3\%$，因此解码器可能会把扩散模型产生的、稍微偏离流形的潜变量打散。
- **假设 B：潜在扩散的建模误差。** 扩散 U-Net 自己就在压缩后的 $7 \times 7 \times 4$ 潜变量编码上，犯下很大的分布误差。

@!latent-diffusion-reading-the-result-2
:::

::: {.slide title="扰动容差与端到端样本质量（Perturbation Tolerance vs. End-to-End Sample Quality）"}
[Dieleman 的可建模性权衡]{.kicker}

在每个自编码器的潜变量上训练两个潜在 U-Net（种子 10 与 11），就可以确定是哪一个假设造成了差距：

@!latent-diffusion-reading-the-result-3

- **$\beta = 10^{-3}$ 使解码器能容忍随机噪声：** 给真实测试潜变量加上 $\sigma = 0.5$ 的高斯噪声，只把 `ae_10` 退化到 $\mathrm{FD} \approx 1.3$（而 $\beta = 10^{-4}$ 的解码器跳到 $\mathrm{FD} > 3.0$）。
- **然而 $\beta = 10^{-3}$ 给出*更差*的端到端（end-to-end）扩散样本（$\mathrm{FD} \approx 2.7$ 对 $2.1$）：** 因为 $50\%$ 的随机潜变量扰动加在 `ae_10` 上只付出 $1.3$ 的 FD，而训练好的潜在 U-Net 大约是 $2.7$，这个差距是**潜在扩散的建模误差**，不是解码器的脆弱。
- **要点：** 把自编码器的 KL 权重保持得轻（$\beta = 10^{-4}$），重建才锐利，潜变量通道才容易建模。
:::

::: {.slide title="扩散 Transformer（DiT）：把图像切成图像块（Diffusion Transformers (DiT): Patchifying Images）"}
[用序列注意力替换卷积]{.kicker}

::: {.cols .vc}
::: {.col}
- **图像块切成词元（`PatchEmbedding`）：** 步长为 $p$ 的 $p \times p$ 卷积把 $H \times W \times C$ 分成 $L = (H/p)(W/p)$ 个维数为 $d$ 的词元（$L = 49$，即 $28 \times 28$ 像素在 $p = 4$ 时，或 $7 \times 7$ 潜变量在 $p = 1$ 时）。
- **由 $p$ 支配的二次注意力：** 自注意力按 $L^2 = (HW/p^2)^2$ 缩放（$p = 1$ 在 $28 \times 28$ 像素上多出 $256\times$ 的注意力浮点运算，相对于 $p = 4$）。
- **线性还原图像块头：** 把每个词元按 $\mathbb{R}^d \to \mathbb{R}^{p^2 C}$ 投影，再重排回 $(H, W, C)$。
:::

::: {.col .fig .big}
@fig:ch17-diff-dit-patchify
:::
:::
:::

::: {.slide title="经由 adaLN-Zero 为 Transformer 注入条件（Conditioning Transformers via adaLN-Zero）"}
[带零初始化门的自适应层归一化]{.kicker}

时间 $t$ 和类别标签 $y$ 该怎样调控每一个 Transformer 块？Peebles 与 Xie（2023）发现，**带零初始化门的自适应层归一化（`adaLN-Zero`）**胜过交叉注意力和词元拼接：

::: {.cols .vc}
::: {.col}
$$\mathbf{X} \leftarrow \mathbf{X} + \mathbf{g}_1 \odot \mathrm{Attn}\!\Big(\mathrm{LN}(\mathbf{X}) \odot (\mathbf{1} + \mathbf{a}_1) + \mathbf{b}_1\Big)$$

$$\mathbf{X} \leftarrow \mathbf{X} + \mathbf{g}_2 \odot \mathrm{MLP}\!\Big(\mathrm{LN}(\mathbf{X}) \odot (\mathbf{1} + \mathbf{a}_2) + \mathbf{b}_2\Big)$$

- **每个块六个调制向量：** 一个线性层作用在 $\mathrm{SiLU}(\mathbf{c})$ 上，输出 $(\mathbf{b}_1, \mathbf{a}_1, \mathbf{g}_1, \mathbf{b}_2, \mathbf{a}_2, \mathbf{g}_2) \in \mathbb{R}^{6d}$，为全部 $L$ 个词元所共享。
- **恒等初始化（`Zero`）：** 把 `ada` 线性层和最后的输出投影初始化为**零**，就使 $\mathbf{g}_1 = \mathbf{g}_2 = \mathbf{0}$，于是每个块一开始都是精确的恒等映射，未训练的网络处处输出 $\mathbf{0}$。
:::

::: {.col .fig}
![](../img/mdl-diffusion-dit-block.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="用 adaLN-Zero 实现 DiTBlock（Implementing DiTBlock with adaLN-Zero）"}
[用零初始化调制扩展 ViTBlock]{.kicker}

`DiTBlock` 关掉 `LayerNorm` 内建的仿射参数，并预测六个调制向量 `(shift1, scale1, gate1, shift2, scale2, gate2)`，它们来自条件向量 `c`：

@latent-diffusion-adaptive-layer-norm-1
:::

::: {.slide title="文本条件：交叉注意力与多模态 DiT（Text Conditioning: Cross-Attention vs. Multimodal DiT）"}
[条件化在变长词元序列上]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathrm{CrossAttn}(\mathbf{Y}, \mathbf{X}_{\textrm{text}}) = \mathrm{softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d}}\right)\mathbf{V} \in \mathbb{R}^{m \times d}$$

- **交叉注意力查找（Rombach 等人，2022）：** 图像词元提供查询 $\mathbf{Q}$；冻结的文本嵌入提供键和值 $\mathbf{K}, \mathbf{V}$（在 50 步采样循环之外，对每个提示（prompt）预先算一次）。
- **联合多模态 DiT（MM-DiT；Esser 等人，2024）：** 把 $m$ 个图像词元和 $n$ 个文本词元拼成一条长度为 $m + n$ 的序列，在每个块里做双向自注意力。
:::

::: {.col .fig}
@fig:ch17-diff-cross-vs-mmdit
:::
:::
:::

::: {.slide title="核验 DiT 的形状、参数与零初始化（Verifying DiT Shapes, Parameters, and Zero Init）"}
[卷积与 Transformer 的权重复用]{.kicker}

把一批 $8$ 张图像送进我们这个 6 块、宽度 256 的 `DiT`（`patch_size = 4`，$4$ 个头），以核验词元形状和确切的零初始化：

@latent-diffusion-adaptive-layer-norm-3

- **为什么 DiT-M 在相近的浮点运算次数下，参数比 U-Net 多 $6\times$（$7.39\text{M}$ 对 $1.20\text{M}$）：** 全分辨率的 U-Net 卷积把一个小小的 $3 \times 3$ 核复用到 $28 \times 28 = 784$ 个空间位置上，而 DiT 把大的 $d \times 4d$ 稠密矩阵只用在 $L = 49$ 个图像块词元上。
:::

::: {.slide title="缩放比较：像素扩散上的 U-Net 与 DiT（Scaling Comparison: U-Net vs. DiT on Pixel Diffusion）"}
[Fashion-MNIST 上每步的参数量与 GFLOP]{.kicker}

我们训练两种 Transformer 尺寸（`DiT-S`：宽度 128，深度 4；`DiT-M`：宽度 256，深度 6）和两种 U-Net 宽度（`ch = 32` 与 `ch = 64`），在像素上各用两个种子训练 $20{,}000$ 次更新：

@!latent-diffusion-scaling-with-compute-1

- **小规模上，卷积的归纳偏置（inductive bias）胜出：** `DiT-S`（$1.26\text{M}$ 个参数）与 `U-Net 64`（$1.20\text{M}$ 个参数）参数量相当，FD 却**高出 $3\times$**（$\approx 4.7$ 对 $1.5$）。
- **DiT 的计算缩放斜率更陡：** 把 DiT 的计算量放大 $5.8\times$，FD 下降 **$2.7\times$**（$4.7 \to 1.8$），而把 U-Net 的计算量放大 $4\times$，FD 只下降 **$1.65\times$**（$2.5 \to 1.5$）。
:::

::: {.col .fig}
@!latent-diffusion-scaling-with-compute-2
:::
:::
:::

::: {.slide title="跨骨干与规模看样本（Visualizing Samples Across Backbones and Scales）"}
[比较 DiT-S、DiT-M、U-Net 32 与 U-Net 64]{.kicker}

四个像素模型从同一初始噪声抽出的八个样本，显示出它们的常微分方程轨迹是对齐的：

@!latent-diffusion-scaling-with-compute-3

- **共用的常微分方程映射：** 几乎每一列里，两个 DiT 和两个 U-Net 都把同一个初始噪声映射到同一件衣物、同一个姿态：四个模型逼近的是同一条概率流常微分方程（probability-flow ODE）。
- **为什么人眼需要 FD：** 第 1 行（`DiT-S`，$\mathrm{FD} \approx 4.7$）与第 4 行（`U-Net 64`，$\mathrm{FD} \approx 1.5$）的 8 张缩略图看起来差不多，但 $5{,}000$ 个样本上的 FD 能查出细微的边缘失真和协方差漂移。
:::

::: {.slide title="潜变量与 Transformer 合在一起：各自何时胜出（Combining Latents and Transformers: When Each Wins）" layout="tight"}
[架构决策矩阵]{.kicker}

::: {.cols .vc}
::: {.col}

- **低分辨率（$\le 64^2$）：** 用**像素 U-Net**；像素上的浮点运算便宜，也避开自编码器的可建模性差距（$\mathrm{FD} \approx 1.5$ 对 $2.0$）。
- **大规模上的高分辨率（$512^2+$）：** 用**潜在 DiT（$p=2$）**；空间位置削减 $64\times$，同时 Transformer 词元随 GFLOP 干净地缩放。
- **大图像块的像素 DiT（Li 与 He，2026）：** 预测干净的 $\hat{\mathbf{x}}_0$，把高维正交噪声投影掉。
:::

::: {.col .fig}
@fig:ch17-diff-backbone-matrix
:::
:::
:::

::: {.slide title="潜变量与 Transformer 合在一起：各自何时胜出（代码）（Combining Latents and Transformers: When Each Wins (Code)）" layout="tight"}
[架构决策矩阵]{.kicker}

@latent-diffusion-scaling-with-compute-4

:::

::: {.slide title="概念核对：潜变量缩放、adaLN-Zero 与词元（Concept Check: Latent Scaling, adaLN-Zero & Tokens）"}
[检验你的理解]{.kicker}

检验你对潜在扩散自编码器和扩散 Transformer 的理解：

1. **Stable Diffusion 的 $0.18215$ 尺度因子：** Stable Diffusion 在加入单位方差高斯噪声之前，把自编码器的潜变量乘以 $c = 0.18215$。原始潜变量的标准差 $\varsigma$ 是多少，省掉 $c$ 会把对数信噪比 $\lambda_t$ 平移多少奈特（nat）？
2. **DiT 里的部分零初始化：** 设每个 `DiTBlock` 的 `ada` 门从零开始，最后的归一化调制也从零开始，*只有*最后的线性输出层 `self.out` 用框架的标准随机初始化。未训练的 DiT 在时刻 $t$ 输出什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 原始潜变量的标准差是 $\varsigma = 1 / 0.18215 \approx \mathbf{5.49}$（方差 $\varsigma^2 \approx 30.1$）。省掉 $c$ 会把信号方差放大 $30\times$，在每一个 $t$ 上都如此，并使 $\lambda_t$ 向上平移 $+\log(30.1) \approx \mathbf{+3.4\text{ nats}}$。
2. 每个 `DiTBlock` 计算的都是精确的恒等（$\mathbf{g}_1 = \mathbf{g}_2 = \mathbf{0}$），因此网络输出 `self.out(self.ln(patch(x) + pos))`，也就是归一化后的输入图像块的一个**非零**线性投影，并且完全**与时刻 $t$ 无关**。
:::
:::

::: {.slide title="概念核对：潜变量缩放、adaLN-Zero 与词元（续）（Concept Check: Latent Scaling, adaLN-Zero & Tokens (cont.)）"}
[检验你的理解]{.kicker}

3. **$1024 \times 1024$ 上的词元数与注意力缩放：** 用 $8\times$ 下采样（downsampling）的自编码器和 $2 \times 2$ 的潜变量图像块（$p = 2$），DiT 处理的词元数 $L$ 在一张 $1024 \times 1024$ 的图像上、相对 $512 \times 512$ 是多少，自注意力的代价增加到多少倍？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. 潜变量网格是 $128 \times 128 \times 4$，因此 $p = 2$ 给出 $L = 64^2 = \mathbf{4{,}096\text{ tokens}}$（$4\times$，即 $1{,}024$ 个词元之于 $512^2$），使二次自注意力的代价 $O(L^2)$ 增加到 **$16\times$**。
:::
:::

::: {.slide title="小结：潜在扩散与 Transformer 骨干（Summary: Latent Diffusion and Transformer Backbones）"}
[要点]{.kicker}

| 组件 / 概念 | 数学 / 架构形式 | §{sec_diffusion-latent} 中的经验发现 | 设计建议 |
| :--- | :--- | :--- | :--- |
| **感知自编码器** | $\frac{1}{d}\|\mathbf{x} - \hat{\mathbf{x}}\|^2 + \frac{\beta}{d_z}D_{\mathrm{KL}}(\mathcal{N}(\boldsymbol\mu, \mathbf{s}^2) \,\|\, \mathcal{N}(\mathbf{0}, \mathbf{I}))$ | $\beta = 10^{-4}$ 给出 $\mathrm{FD}_{\textrm{rec}} \approx 0.7$，超额峰度 $\le 0$ | 把 KL 权重保持得轻（$\beta \approx 10^{-4}$），以保住可建模性 |
| **潜变量重缩放** | $\mathbf{z}_0 = c\,(\boldsymbol\mu + \mathbf{s} \odot \boldsymbol\xi), \quad c = 1 / \mathrm{std}(\mathbf{z})$ | 这里 $c \approx 1.05$（Stable Diffusion 中为 $c = 0.18215$） | 必须如此，潜变量的信号方差才与单位噪声 $\boldsymbol\epsilon$ 相符 |
| **潜在 U-Net（$7 \times 7 \times 4$）** | 在 $\mathbf{z}_t$ 上做标准的速度流匹配 | 每步计算量削减 **$13\text{--}17\times$**（$200 \to 12\text{ GFLOP}$） | 对高分辨率（$512^2+$）的卷积模型必不可少 |
| **DiT 图像块化** | 步长 $p$ 的卷积 $\to L = (H/p)(W/p)$ 个词元 | $p = 4$ 把 $28 \times 28$ 映成 $L = 49$ 个词元（每个 $16$ 个像素） | 选择 $p$，以平衡二次的 $O(L^2)$ 注意力与图像块维数 |
| **`adaLN-Zero` 调制** | $\mathbf{X} + \mathbf{g} \odot f\big(\mathrm{LN}(\mathbf{X}) \odot (\mathbf{1} + \mathbf{a}) + \mathbf{b}\big)$ | 未训练输出恒为 $\mathbf{0}$；稳住深层 DiT | 把全部条件门和最后的输出层零初始化 |
| **U-Net 与 DiT 的缩放** | 卷积层级对各向同性（isotropic）词元 | U-Net 在 $\le 200\text{ GFLOP}$ 及以下领先；DiT 的斜率更陡 | 小预算用 U-Net；放大计算量时用 DiT |
:::
