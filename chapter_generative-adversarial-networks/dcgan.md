# 对抗式图像生成（Adversarial Image Generation）
:label:`sec_dcgan`

:numref:`sec_basic_gan` 里的多层感知机（multilayer perceptron）生成出认得出来的 $28 \times 28$ Fashion-MNIST 剪影，可纹理发糙，因为全连接层（fully connected layer）不管空间局部性（spatial locality）。要生成一张 $64 \times 64$ 的 RGB 图像，得从一个 100 维潜向量（latent vector）产出 $12{,}288$ 个像素值。于是有两个问题：

1. 什么样的卷积（convolution）架构能把对抗式图像生成训练稳？
2. 没有似然（likelihood）可用时，怎样定量地评估和比较图像生成器（generator）？

卷积生成器和判别器（discriminator）第一次把生成对抗网络（generative adversarial network, GAN）扩到自然图像，靠的是 :citet:`Radford.Metz.Chintala.2015` 的深度卷积生成对抗网络（Deep Convolutional GAN, DCGAN）。扩散模型（diffusion model）（:numref:`chap_diffusion`）后来成了通用图像合成的主要方法，可卷积判别器和特征空间里的评价指标，仍是现代图像分词器（image tokenizer）和一步蒸馏生成器的核心（:numref:`sec_gan_beyond`）。

本节在 40,597 张 $64 \times 64$ 的宝可梦精灵图（sprite）上训练。我们先实现 2015 年的经典 DCGAN 架构，再搭一个受 R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` 启发的、极简的无归一化（normalization-free）卷积骨干（backbone）。把这个无归一化骨干放在三个目标下训练（无惩罚的经典 logistic 损失、带 $R_1 + R_2$ 惩罚的经典 logistic 损失，以及带 $R_1 + R_2$ 惩罚的相对配对损失），检验零中心的梯度惩罚（zero-centered gradient penalty）（:numref:`sec_gan_convergence`）能否取代批量归一化（batch normalization）和其他架构上的经验法则。然后我们实现标准的特征空间评价指标，即弗雷歇距离（Fréchet Distance, FID）、核起始距离（Kernel Inception Distance, KID），以及 $k$ 近邻精确率（precision）与召回率（recall），并考察潜空间插值（latent interpolation）和判别器的过拟合（overfitting）。

```{.python .input #dcgan-setup}
%%tab jax
# Deterministic GPU kernels; JAX reads XLA_FLAGS once, before the imports
import os
os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') +
                           ' --xla_gpu_deterministic_ops=true').strip()
```

```{.python .input #dcgan-adversarial-image-generation}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #dcgan-adversarial-image-generation}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #dcgan-adversarial-image-generation-1}
%%tab pytorch
import torchvision
```

## DCGAN 架构（The DCGAN Architecture）

DCGAN :cite:`Radford.Metz.Chintala.2015` 保留 :numref:`sec_basic_gan` 的经典非饱和（non-saturating）logistic 目标，并用一组架构约定把卷积训练稳住：

- 生成器里的空间上采样用*转置卷积*（transposed convolution）（分数步幅卷积），判别器里的下采样（downsampling）用步幅卷积，不用池化（pooling）层。
- *批量归一化*加在每一次卷积之后，生成器的输出层和判别器的输入层除外。
- 生成器的隐藏激活用 ReLU，输出激活用 $\tanh$（像素值落在 $[-1, 1]$）；判别器全程用泄漏 ReLU（leaky ReLU）（$\text{slope} = 0.2$），以免出现梯度为零的死区（dead zone）。
- 权重从 $\mathcal{N}(0, 0.02^2)$ 初始化，Adam 用减小了的动量（momentum）$\beta_1 = 0.5$。

### 宝可梦精灵图数据集（The Pokémon Sprite Dataset）

数据集是来自 [pokemondb.net](https://pokemondb.net/sprites) 的 721 种宝可梦、共 40,597 张 RGB 精灵图，缩放到 $64 \times 64$，再缩放到 $[-1, 1]$。整个数据集放得进内存，所以 `load_pokemon` 把它解码成单独一个张量（tensor）。

```{.python .input #dcgan-the-pokemon-sprites-1}
%%tab pytorch
#@save
d2l.DATA_HUB['pokemon'] = (d2l.DATA_URL + 'pokemon.zip',
                           'c065c0e2593b8b161a2d7873e42418bf6a21106c')

#@save
def load_pokemon(resolution=64):
    """All Pokemon sprites as one (n, 3, h, w) tensor in [-1, 1]."""
    import warnings
    transform = torchvision.transforms.Compose([
        torchvision.transforms.Resize((resolution, resolution)),
        torchvision.transforms.PILToTensor()])
    dataset = torchvision.datasets.ImageFolder(
        d2l.download_extract('pokemon'), transform=transform)
    loader = torch.utils.data.DataLoader(
        dataset, batch_size=512, num_workers=d2l.get_dataloader_workers())
    with warnings.catch_warnings():  # palette sprites with transparency
        warnings.filterwarnings('ignore', message='Palette images')
        return torch.cat([X for X, _ in loader]).float() / 127.5 - 1

images = load_pokemon()
images.shape
```

```{.python .input #dcgan-the-pokemon-sprites-1}
%%tab jax
#@save
d2l.DATA_HUB['pokemon'] = (d2l.DATA_URL + 'pokemon.zip',
                           'c065c0e2593b8b161a2d7873e42418bf6a21106c')

#@save
def load_pokemon(resolution=64):
    """All Pokemon sprites as one (n, h, w, 3) array in [-1, 1]."""
    import warnings
    from PIL import Image
    data_dir = d2l.download_extract('pokemon')
    files = sorted(os.path.join(root, f)
                   for root, _, names in os.walk(data_dir) for f in names
                   if f.lower().endswith(('.png', '.jpg', '.jpeg')))
    def load(path):
        img = Image.open(path).convert('RGB')
        return np.asarray(img.resize((resolution, resolution), Image.BILINEAR),
                          dtype=np.float32)
    with warnings.catch_warnings():  # palette sprites with transparency
        warnings.filterwarnings('ignore', message='Palette images')
        return np.stack([load(f) for f in files]) / 127.5 - 1

images = load_pokemon()
images.shape
```

一个固定的置换留出十分之一的图像，训练从不用它们。它们是给生成图像打分时的真实样本，也用来看评论家（critic）给训练图像的分数是否高于没见过的图像。划分按图像而不是按物种，所以同一种的不同变体可以落在两边，复制一张训练精灵图的生成器，可能落在它某个留出（held-out）变体的近旁。

```{.python .input #dcgan-the-pokemon-sprites-2}
%%tab pytorch
device = d2l.try_gpu()
perm = np.random.default_rng(12345).permutation(len(images))
n_holdout = len(images) // 10
train_imgs = images[perm[n_holdout:]].to(device)
holdout_imgs = images[perm[:n_holdout]].to(device)
print(f'{len(train_imgs)} training and {len(holdout_imgs)} held-out images')
d2l.show_images(train_imgs[:20].cpu().permute(0, 2, 3, 1) / 2 + 0.5,
                num_rows=4, num_cols=5);
```

```{.python .input #dcgan-the-pokemon-sprites-2}
%%tab jax
perm = np.random.default_rng(12345).permutation(len(images))
n_holdout = len(images) // 10
train_imgs = jnp.asarray(images[perm[n_holdout:]])
holdout_imgs = jnp.asarray(images[perm[:n_holdout]])
print(f'{len(train_imgs)} training and {len(holdout_imgs)} held-out images')
d2l.show_images(np.asarray(train_imgs[:20]) / 2 + 0.5,
                num_rows=4, num_cols=5);
```

### 转置卷积与批量归一化（Transposed Convolutions and Batch Normalization）

要把一张 100 通道的 $1 \times 1$ 特征图（feature map）上采样成 $64 \times 64$ 的图像，DCGAN 用*转置卷积*（:numref:`sec_transposed_conv`）。核大小为 $k$、步幅（stride）为 $s$、填充（padding）为 $p$ 的转置卷积，把 $n \times n$ 的空间网格映到边长为

$$s(n - 1) + k - 2p.$$

$k = 4, s = 2, p = 1$ 时，每一层把空间分辨率加倍（$n \to 2n$）；起始层（$k = 4, s = 1, p = 0$）把 $1 \times 1$ 的输入扩成 $4 \times 4$。反过来，$k = 4, s = 2, p = 1$ 的步幅卷积把空间分辨率减半。

如 :numref:`fig_gan_dcgan`，DCGAN 生成器把五次转置卷积串起来，分辨率走过 $1 \to 4 \to 8 \to 16 \to 32 \to 64$，每一级把通道（channel）宽度减半，最后输出 3 个 RGB 通道。判别器用步幅卷积把这套层次倒过来，收到单独一个 $1 \times 1$ 的 logit。

![DCGAN 架构 :cite:`Radford.Metz.Chintala.2015`（基础通道宽度 512，$4 \times 4$ 卷积核）。生成器把 100 维潜向量经转置卷积映成 $64 \times 64$ 的 RGB 图像；评论家用步幅卷积把这套层次倒过来。除生成器输出层和评论家输入块外，每一块都用批量归一化。](../img/mdl-gan-dcgan.svg)
:label:`fig_gan_dcgan`

```{.python .input #dcgan-generator-1}
%%tab pytorch
def G_block(c_in, c_out, stride=2, padding=1):
    """Transposed convolution (kernel 4), batch norm, ReLU."""
    return nn.Sequential(
        nn.ConvTranspose2d(c_in, c_out, 4, stride, padding, bias=False),
        nn.BatchNorm2d(c_out), nn.ReLU())

def D_block(c_in, c_out, norm=True):
    """Strided convolution (kernel 4), batch norm, leaky ReLU."""
    return nn.Sequential(
        nn.Conv2d(c_in, c_out, 4, 2, 1, bias=False),
        nn.BatchNorm2d(c_out) if norm else nn.Identity(), nn.LeakyReLU(0.2))
```

```{.python .input #dcgan-generator-1}
%%tab jax
conv_init = nnx.initializers.normal(0.02)  # DCGAN: kernels from N(0, 0.02^2)

def bn_scale_init(key, shape, dtype=jnp.float32):
    return 1 + 0.02 * jax.random.normal(key, shape, dtype)  # N(1, 0.02^2)

def batch_norm(c, rngs):
    # Running averages decay 0.9; the variance is computed in two passes
    return nnx.BatchNorm(c, momentum=0.9, use_fast_variance=False,
                         scale_init=bn_scale_init, rngs=rngs)

def G_block(c_in, c_out, rngs, stride=2, padding='SAME'):
    """Transposed convolution (kernel 4), batch norm, ReLU."""
    return nnx.Sequential(
        nnx.ConvTranspose(c_in, c_out, (4, 4), strides=(stride, stride),
                          padding=padding, use_bias=False,
                          kernel_init=conv_init, rngs=rngs),
        batch_norm(c_out, rngs), nnx.relu)

def D_block(c_in, c_out, rngs, norm=True):
    """Strided convolution (kernel 4), batch norm, leaky ReLU."""
    return nnx.Sequential(
        nnx.Conv(c_in, c_out, (4, 4), strides=(2, 2), padding='SAME',
                 use_bias=False, kernel_init=conv_init, rngs=rngs),
        batch_norm(c_out, rngs) if norm else (lambda x: x),
        lambda x: nnx.leaky_relu(x, 0.2))
```

把四个 `G_block` 级和一个最后的转置卷积以及 `tanh` 叠起来，就构成 `net_G`；四个 `D_block` 级（第一块省去批量归一化）再加一次 $4 \times 4$ 卷积构成 `net_D`。对两个 100 维潜向量做一次前向传播，用来核对它们的输出形状：

```{.python .input #dcgan-generator-3}
%%tab pytorch
torch.manual_seed(0)
net_G = nn.Sequential(                                   # (100,)
    nn.Unflatten(1, (100, 1, 1)),                        # (100, 1, 1)
    G_block(100, 512, stride=1, padding=0),              # (512, 4, 4)
    G_block(512, 256), G_block(256, 128), G_block(128, 64),  # (64, 32, 32)
    nn.ConvTranspose2d(64, 3, 4, 2, 1, bias=False), nn.Tanh()).to(device)
net_D = nn.Sequential(                                   # (3, 64, 64)
    D_block(3, 64, norm=False),                          # (64, 32, 32)
    D_block(64, 128), D_block(128, 256), D_block(256, 512),  # (512, 4, 4)
    nn.Conv2d(512, 1, 4, bias=False)).to(device)         # (1, 1, 1)
X = net_G(torch.zeros(2, 100, device=device))
print(X.shape, net_D(X).shape)
```

```{.python .input #dcgan-generator-3}
%%tab jax
rngs = nnx.Rngs(0)
net_G = nnx.Sequential(                                  # (100,)
    lambda z: z.reshape(-1, 1, 1, 100),                  # (1, 1, 100)
    G_block(100, 512, rngs, stride=1, padding='VALID'),  # (4, 4, 512)
    G_block(512, 256, rngs), G_block(256, 128, rngs),
    G_block(128, 64, rngs),                              # (32, 32, 64)
    nnx.ConvTranspose(64, 3, (4, 4), strides=(2, 2), padding='SAME',
                      use_bias=False, kernel_init=conv_init, rngs=rngs),
    nnx.tanh)                                            # (64, 64, 3)
net_D = nnx.Sequential(                                  # (64, 64, 3)
    D_block(3, 64, rngs, norm=False),                    # (32, 32, 64)
    D_block(64, 128, rngs), D_block(128, 256, rngs),
    D_block(256, 512, rngs),                             # (4, 4, 512)
    nnx.Conv(512, 1, (4, 4), padding='VALID', use_bias=False,
             kernel_init=conv_init, rngs=rngs))          # (1, 1, 1)
X = net_G(jnp.zeros((2, 100)))
print(X.shape, net_D(X).shape)
```

### 用经典损失训练（Training with the Classic Loss）

:numref:`sec_basic_gan` 的循环 `d2l.train_gan` 让评论家走一步 logistic 回归、生成器走一步非饱和更新，用到图像上不用改。我们采用 DCGAN 的设置，只是小批量（minibatch）更大，256 张而不是论文里的 128：学习率（learning rate）$2 \cdot 10^{-4}$，$\beta_1 = 0.5$，卷积核从 $\mathcal{N}(0, 0.02^2)$ 抽取。批量归一化的缩放从 $\mathcal{N}(1, 0.02^2)$ 起步，偏移为零，与作者发布的代码一致。

```{.python .input #dcgan-training-with-the-classic-loss-1}
%%tab pytorch
def dcgan_init(module):
    if isinstance(module, (nn.Conv2d, nn.ConvTranspose2d)):
        nn.init.normal_(module.weight, 0, 0.02)
    elif isinstance(module, nn.BatchNorm2d):
        nn.init.normal_(module.weight, 1, 0.02)
        nn.init.zeros_(module.bias)

for net in (net_D, net_G):
    net.apply(dcgan_init)
dataset = torch.utils.data.TensorDataset(train_imgs)
# Sample whole minibatches of indices, so that the GPU tensor is indexed
# once per minibatch rather than once per image
sampler = torch.utils.data.BatchSampler(
    torch.utils.data.RandomSampler(dataset), 256, drop_last=True)
data_iter = torch.utils.data.DataLoader(dataset, sampler=sampler,
                                        batch_size=None)
```

```{.python .input #dcgan-training-with-the-classic-loss-1}
%%tab jax
# The training images from the host array: the loader keeps them there
data_iter = d2l.ArrayLoader((images[perm[n_holdout:]],), 256, shuffle=True,
                            drop_last=True, key=jax.random.key(3))
```

我们从生成器近期权重的平均里采样，而不是从最后一次的权重。`EMA` 保持参数的指数移动平均（exponential moving average, EMA），每一步之后按

$$\bar\theta \leftarrow \beta\, \bar\theta + (1 - \beta)\, \theta, \qquad \beta = 2^{-1/n_{1/2}},$$

更新，于是过去某一步的权重每 $n_{1/2}$ 步减半，这个 $n_{1/2}$ 就是*半衰期*（half-life）。博弈的迭代绕着均衡（equilibrium）转（:numref:`sec_gan_convergence`），所以它们的平均比它们自己更靠近均衡。批量归一化的统计量不是参数，平均网络从正在训练的网络把它们抄过来。抄来的统计量属于活的权重，不属于平均后的权重，所以训练结束后我们重新估计它们。

```{.python .input #dcgan-training-with-the-classic-loss-4}
%%tab pytorch
#@save
class EMA:
    """Exponential moving average of a model's parameters, given as a
    half-life in steps. Buffers such as batch-norm statistics are copied;
    the average is kept in evaluation mode."""
    def __init__(self, model, half_life):
        import copy  # the d2l library preamble does not import it
        self.model = copy.deepcopy(model).requires_grad_(False).eval()
        self.decay = 0.5 ** (1 / half_life)

    def update(self, model):
        with torch.no_grad():
            for avg, p in zip(self.model.parameters(), model.parameters()):
                avg.lerp_(p, 1 - self.decay)
            for avg, b in zip(self.model.buffers(), model.buffers()):
                avg.copy_(b)
```

```{.python .input #dcgan-training-with-the-classic-loss-4}
%%tab jax
#@save
class EMA:
    """Exponential moving average of a model's parameters, given as a
    half-life in steps. Other state such as batch-norm statistics is copied;
    the average is kept in evaluation mode."""
    def __init__(self, model, half_life):
        self.model = nnx.clone(model)
        self.model.eval()
        self.decay = 0.5 ** (1 / half_life)

    def update(self, model):
        self.average(self.model, model, self.decay)

    @staticmethod
    @nnx.jit
    def average(avg, model, decay):
        """Move the parameters of avg toward those of model, in place."""
        params = jax.tree.map(lambda a, p: decay * a + (1 - decay) * p,
                              nnx.state(avg, nnx.Param),
                              nnx.state(model, nnx.Param))
        nnx.update(avg, params, nnx.state(model, nnx.Not(nnx.Param)))
```

本节后面的运行对 32,000 张图像做平均，批量大小 64 时半衰期是 500 步。批量大小 256 时，同样的 32,000 张图像只要 125 步，不到这次运行 2,840 步（20 轮（epoch），每轮 142 步）的二十分之一。

印出来的评论家损失是 :numref:`sec_basic_gan` 里两个批量均值之和，均衡处等于 $2 \log 2 \approx 1.39$；生成器损失在那里会等于 $\log 2 \approx 0.69$。

```{.python .input #dcgan-training-with-the-classic-loss-2}
%%tab pytorch
ema = EMA(net_G, half_life=125)  # 32,000 images, as in the later runs
history = d2l.train_gan(net_D, net_G, data_iter, num_epochs=20,
                        latent_dim=100, lr_D=0.0002, lr_G=0.0002, seed=1,
                        ema=ema)
loss_D, loss_G = history[-1]
print(f'last epoch: loss_D {loss_D:.3f}, loss_G {loss_G:.3f}')
```

```{.python .input #dcgan-training-with-the-classic-loss-2}
%%tab jax
ema = EMA(net_G, half_life=125)  # 32,000 images, as in the later runs
history = d2l.train_gan(net_D, net_G, data_iter, num_epochs=20,
                        latent_dim=100, lr_D=0.0002, lr_G=0.0002, seed=1,
                        ema=ema)
loss_D, loss_G = history[-1]
print(f'last epoch: loss_D {loss_D:.3f}, loss_G {loss_G:.3f}')
```

下一个单元格让平均后的生成器在训练模式下跑 100 个新的潜码（latent code）批量，重新估计批量归一化统计量。滑动平均每个批量以 0.1 的速率遗忘，所以抄来的值只剩下权重 $0.9^{100} \approx 3 \cdot 10^{-5}$，也就是没有了。

```{.python .input #dcgan-training-with-the-classic-loss-5}
%%tab pytorch
ema.model.train()  # batch-norm statistics for the averaged weights
with torch.no_grad():  # 100 batches; running averages forget at rate 0.1
    for _ in range(100):
        ema.model(torch.randn(256, 100, device=device))
ema.model.eval();
```

```{.python .input #dcgan-training-with-the-classic-loss-5}
%%tab jax
ema.model.train()  # batch-norm statistics for the averaged weights
# 100 batches; running averages forget at rate 0.1
for key in jax.random.split(jax.random.key(4), 100):
    ema.model(jax.random.normal(key, (256, 100)))
ema.model.eval()
```

我们在评估模式下采样，于是每张图像只依赖它自己的潜码。

```{.python .input #dcgan-training-with-the-classic-loss-3}
%%tab pytorch
with torch.no_grad():
    fake = ema.model(torch.randn(20, 100, device=device))
d2l.show_images(fake.cpu().permute(0, 2, 3, 1) / 2 + 0.5,
                num_rows=4, num_cols=5);
```

```{.python .input #dcgan-training-with-the-classic-loss-3}
%%tab jax
fake = ema.model(jax.random.normal(jax.random.key(2), (20, 100)))
d2l.show_images(np.asarray(fake) / 2 + 0.5, num_rows=4, num_cols=5);
```

生成的精灵图在白底上有多样的剪影和配色，纹理则有些斑驳。注意判别器损失（$\sim 0.25\text{--}0.45$）一直远低于 $2\log 2 \approx 1.39$，却没有造成模式坍塌（mode collapse）。

## 无归一化骨干（A Normalization-Free Backbone）
:label:`subsec_gan_r3gan_principles`

DCGAN 之后的那些年里，大规模图像 GAN 积累了许多架构稳定器（StyleGAN2 :cite:`Karras.Laine.Aittala.ea.2020` 就合用了十种不同的技术）。R3GAN :cite:`Huang.Gokaslan.Kuleshov.ea.2024` 表明，一旦目标用 $R_1 + R_2$ 梯度惩罚和相对配对损失正则化，那些临时的架构装置就可以去掉。特别是，用 $R_1$ 和 $R_2$ 时必须从判别器里拿掉批量归一化，因为批量归一化把一个小批量里的样本耦在一起，逐样本的输入梯度就不再成立。

### 架构与扇入初始化（Architecture and Fan-In Initialization）

我们搭一个极简的卷积骨干（:numref:`fig_gan_backbone`），没有归一化层，输出也不用 $\tanh$：

- 生成器把一个学到的 $4 \times 4 \times 128$ 常数张量，和 $z$ 的线性投影（$4 \times 4 \times 100$，外加 :numref:`sec_gan_conditional` 里做类别条件时用的可选额外通道）拼在一起，再经双线性（bilinear）插值、$3 \times 3$ 卷积和泄漏 ReLU（$\text{slope} = 0.2$）上采样四次（$4 \to 8 \to 16 \to 32 \to 64$）。先双线性上采样再做 $3 \times 3$ 卷积，避开转置卷积重叠不均造成的棋盘格（checkerboard）伪影（:numref:`fig_gan_transposed_overlap`）:cite:`Odena.Dumoulin.Olah.2016`。
- 评论家用 $3 \times 3$ 卷积、泄漏 ReLU 和双线性下采样把这套结构倒过来，收到 $4 \times 4$ 的特征图 $\phi(x)$，再接一个线性头。
- 为了在没有批量归一化时保住各层激活的方差（variance），全部权重用 He 扇入初始化（He fan-in initialization）:cite:`He.Zhang.Ren.ea.2015`，并按斜率 $0.2$ 的泄漏 ReLU 缩放：方差 $2 / ((1 + 0.2^2)\,n_{\mathrm{in}})$。

![无归一化的卷积骨干。生成器把学到的 $4 \times 4 \times 128$ 常数和投影后的潜向量合在一起，再做四级双线性上采样、$3 \times 3$ 卷积和泄漏 ReLU。评论家用双线性下采样把这套层次倒过来，收到一个线性头。](../img/mdl-gan-backbone.svg)
:label:`fig_gan_backbone`

![步幅为 2 的转置卷积的重叠次数。每个输入像素把卷积核的一份副本盖到输出上，每个数字是盖住该输出像素的副本数，不计边界。两个相邻副本用框标出。$3 \times 3$ 卷积核（左）的次数在 4、2、1 之间交替，于是即便权重是常数也会画出棋盘格。$4 \times 4$ 卷积核（右）的大小是步幅的倍数，每个像素都被盖住四次。](../img/mdl-gan-transposed-overlap.svg)
:label:`fig_gan_transposed_overlap`

```{.python .input #dcgan-a-modern-minimal-backbone-1}
%%tab pytorch
#@save
def fan_in_init(module):
    """Fan-in normal weights with the leaky-ReLU gain, zero offsets."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight, a=0.2)
        nn.init.zeros_(module.bias)

#@save
class Generator(nn.Module):
    """Learned 4x4 constant + projected latent (+ extra 4x4 input maps),
    bilinearly upsampled to resolution x resolution; no normalization."""
    def __init__(self, latent_dim, resolution, base_ch, *, extra_ch=0,
                 const_ch=128):
        super().__init__()
        self.latent_dim = latent_dim
        self.const = nn.Parameter(torch.randn(1, const_ch, 4, 4))
        self.z_proj = nn.Linear(latent_dim, 16 * latent_dim)
        self.mix = nn.Conv2d(const_ch + latent_dim + extra_ch, base_ch, 3,
                             padding=1)
        num_stages = int(np.log2(resolution / 4))       # 64: four doublings
        chans = [base_ch // 2 ** i for i in range(num_stages + 1)]
        self.stages = nn.ModuleList(
            [nn.Conv2d(c_in, c_out, 3, padding=1)
             for c_in, c_out in zip(chans[:-1], chans[1:])])
        self.to_rgb = nn.Conv2d(chans[-1], 3, 3, padding=1)
        self.act = nn.LeakyReLU(0.2)
        self.apply(fan_in_init)

    def forward(self, z, extra=None):
        zc = self.z_proj(z).reshape(-1, self.latent_dim, 4, 4)
        const = self.const.expand(z.shape[0], -1, -1, -1)
        maps = [const, zc] + ([] if extra is None else [extra])
        x = self.act(self.mix(torch.cat(maps, dim=1)))
        for conv in self.stages:                     # 4 -> 8 -> ... -> 64
            x = F.interpolate(x, scale_factor=2, mode='bilinear')
            x = self.act(conv(x))
        return self.to_rgb(x)                        # no tanh: raw output
```

```{.python .input #dcgan-a-modern-minimal-backbone-1}
%%tab jax
#@save
# Fan-in initialization with the leaky-ReLU gain (normal, not truncated)
fan_in_init = nnx.initializers.variance_scaling(2 / (1 + 0.2 ** 2),
                                                'fan_in', 'normal')

#@save
class Generator(nnx.Module):
    """Learned 4x4 constant + projected latent (+ extra 4x4 input maps),
    bilinearly upsampled to resolution x resolution; no normalization."""
    def __init__(self, latent_dim, resolution, base_ch, *, extra_ch=0,
                 const_ch=128, rngs):
        self.latent_dim = latent_dim
        self.const = nnx.Param(
            jax.random.normal(rngs.params(), (1, 4, 4, const_ch)))
        self.z_proj = nnx.Linear(latent_dim, 16 * latent_dim,
                                 kernel_init=fan_in_init, rngs=rngs)
        self.mix = nnx.Conv(const_ch + latent_dim + extra_ch, base_ch,
                            (3, 3), padding='SAME', kernel_init=fan_in_init,
                            rngs=rngs)
        num_stages = int(np.log2(resolution / 4))       # 64: four doublings
        chans = [base_ch // 2 ** i for i in range(num_stages + 1)]
        self.stages = nnx.List(
            [nnx.Conv(c_in, c_out, (3, 3), padding='SAME',
                      kernel_init=fan_in_init, rngs=rngs)
             for c_in, c_out in zip(chans[:-1], chans[1:])])
        self.to_rgb = nnx.Conv(chans[-1], 3, (3, 3), padding='SAME',
                               kernel_init=fan_in_init, rngs=rngs)

    def __call__(self, z, extra=None):
        zc = self.z_proj(z).reshape(-1, 4, 4, self.latent_dim)
        const = jnp.broadcast_to(self.const[...],
                                 (z.shape[0],) + self.const.shape[1:])
        maps = [const, zc] + ([] if extra is None else [extra])
        x = nnx.leaky_relu(self.mix(jnp.concatenate(maps, axis=-1)), 0.2)
        for conv in self.stages:                     # 4 -> 8 -> ... -> 64
            b, h, w, c = x.shape
            x = jax.image.resize(x, (b, 2 * h, 2 * w, c), method='bilinear')
            x = nnx.leaky_relu(conv(x), 0.2)
        return self.to_rgb(x)                        # no tanh: raw output
```

评论家是生成器的镜像。四级卷积、泄漏 ReLU 和双线性下采样把 $64 \times 64$ 的图像收到 $4 \times 4$，一次混合卷积和一个线性头给出一个得分。

```{.python .input #dcgan-a-modern-minimal-backbone-2}
%%tab pytorch
#@save
class Discriminator(nn.Module):
    """Critic that mirrors the generator: conv + leaky ReLU + bilinear
    downsampling to a 4x4 feature map phi(x), then a linear head on the
    flattened map."""
    def __init__(self, resolution, base_ch):
        super().__init__()
        num_stages = int(np.log2(resolution / 4))
        chans = [3] + [base_ch * 2 ** i for i in range(num_stages)]
        self.stages = nn.ModuleList(
            [nn.Conv2d(c_in, c_out, 3, padding=1)
             for c_in, c_out in zip(chans[:-1], chans[1:])])
        self.mix = nn.Conv2d(chans[-1], 2 * chans[-1], 3, padding=1)
        self.head = nn.Linear(2 * chans[-1] * 4 * 4, 1)
        self.act = nn.LeakyReLU(0.2)
        self.apply(fan_in_init)

    def phi(self, x):
        for conv in self.stages:                     # 64 -> 32 -> ... -> 4
            x = F.interpolate(self.act(conv(x)), scale_factor=0.5,
                              mode='bilinear', antialias=True)
        return self.act(self.mix(x))

    def forward(self, x):
        return self.head(self.phi(x).flatten(1))

for net in (Generator(latent_dim=100, resolution=64, base_ch=512),
            Discriminator(resolution=64, base_ch=32)):
    print(f'{type(net).__name__}: {d2l.num_params(net)} parameters')
```

```{.python .input #dcgan-a-modern-minimal-backbone-2}
%%tab jax
#@save
class Discriminator(nnx.Module):
    """Critic that mirrors the generator: conv + leaky ReLU + bilinear
    downsampling to a 4x4 feature map phi(x), then a linear head on the
    flattened map."""
    def __init__(self, resolution, base_ch, *, rngs):
        num_stages = int(np.log2(resolution / 4))
        chans = [3] + [base_ch * 2 ** i for i in range(num_stages)]
        self.stages = nnx.List(
            [nnx.Conv(c_in, c_out, (3, 3), padding='SAME',
                      kernel_init=fan_in_init, rngs=rngs)
             for c_in, c_out in zip(chans[:-1], chans[1:])])
        self.mix = nnx.Conv(chans[-1], 2 * chans[-1], (3, 3),
                            padding='SAME', kernel_init=fan_in_init,
                            rngs=rngs)
        self.head = nnx.Linear(2 * chans[-1] * 4 * 4, 1,
                               kernel_init=fan_in_init, rngs=rngs)

    def phi(self, x):
        for conv in self.stages:                     # 64 -> 32 -> ... -> 4
            x = nnx.leaky_relu(conv(x), 0.2)
            b, h, w, c = x.shape
            x = jax.image.resize(x, (b, h // 2, w // 2, c),
                                 method='bilinear')
        return nnx.leaky_relu(self.mix(x), 0.2)

    def __call__(self, x):
        return self.head(self.phi(x).reshape(x.shape[0], -1))

for net in (Generator(100, 64, 512, rngs=nnx.Rngs(0)),
            Discriminator(64, 32, rngs=nnx.Rngs(0))):
    print(f'{type(net).__name__}: {d2l.num_params(net)} parameters')
```

生成器约有 $2.8\text{M}$ 个参数，评论家约有 $1.6\text{M}$ 个参数。

## 有控制的损失比较（A Controlled Loss Comparison）

### 三支实验臂（Three Experimental Arms）

我们从同一组初始权重出发，把无归一化骨干训练三次，用 Adam（$\beta_1 = 0, \beta_2 = 0.99, \text{lr} = 2 \times 10^{-4}$），批量大小 64，随机水平翻转，以及 EMA（半衰期 $= 500$ 步），只改训练目标：

$$L(D) + \frac{\gamma}{2}\Big(\mathbb{E}_x\big[\|\nabla_x D(x)\|^2\big] + \mathbb{E}_{x'}\big[\|\nabla_{x'} D(x')\|^2\big]\Big),$$

其中 $L(D)$ 要么是经典 logistic 损失（`d2l.gan_loss_D`），要么是相对配对损失（`d2l.rpgan_loss_D`），生成器用对应的非饱和损失：

| 实验臂 | 评论家损失 | 梯度惩罚 | 步数 |
|:--|:--|:--|--:|
| `NS` | 经典 logistic | $\gamma = 0$（无） | 6,000 |
| `NS + R1 + R2` | 经典 logistic | $\gamma = 10$ | 12,000 |
| `RpGAN + R1 + R2` | 相对配对 | $\gamma = 10$ | 12,000 |

比较前两支实验臂（arm），就单独看出 $R_1 + R_2$ 梯度惩罚的作用（无惩罚的那支在 6,000 步停掉，因为它远在那之前就已经坍塌）；比较第二支和第三支，就单独看出成对排序的作用（练习 :exref:`ex_dcgan-penalty-weight-resolution` 分析 $\gamma$ 怎样随图像分辨率缩放）。训练循环靠两个保存下来的辅助函数：`sample_real` 抽取带水平翻转的随机小批量，`pair_stats` 计算成对排序准确率（accuracy）$\hat P(D(x) > D(x'))$ 以及平均相对排序权重（rank weight）$w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$。

```{.python .input #dcgan-a-modern-minimal-backbone-3}
%%tab pytorch
#@save
def sample_real(images, n, labels=None):
    """Draw a training batch with random horizontal flips; return it with
    its labels (None without labels)."""
    idx = torch.randint(0, len(images), (n,), device=images.device)
    batch = images[idx]
    flip = torch.rand(n, device=images.device) < 0.5
    batch = torch.where(flip.view(-1, 1, 1, 1), batch.flip(-1), batch)
    return batch, (None if labels is None else labels[idx])

#@save
def pair_stats(net_D, real, fake, y=None):
    """Ranking accuracy P(D(x) > D(x')) and mean rank weight
    E[sigma(D(x') - D(x))] over aligned (real, generated) pairs; given
    labels y, the critic is D(., y)."""
    critic = net_D if y is None else lambda x: net_D(x, y)
    with torch.no_grad():
        diff = critic(fake) - critic(real)
    return float((diff < 0).float().mean()), float(torch.sigmoid(diff).mean())
```

```{.python .input #dcgan-a-modern-minimal-backbone-3}
%%tab jax
#@save
def sample_real(key, images, n, labels=None):
    """Draw a training batch with random horizontal flips; return it with
    its labels (None without labels)."""
    k1, k2 = jax.random.split(key)
    idx = jax.random.randint(k1, (n,), 0, len(images))
    batch = images[idx]
    flip = jax.random.bernoulli(k2, 0.5, (n,))
    batch = jnp.where(flip[:, None, None, None], batch[:, :, ::-1, :], batch)
    return batch, (None if labels is None else labels[idx])

#@save
def pair_stats(net_D, real, fake, y=None):
    """Ranking accuracy P(D(x) > D(x')) and mean rank weight
    E[sigma(D(x') - D(x))] over aligned (real, generated) pairs; given
    labels y, the critic is D(., y)."""
    critic = net_D if y is None else lambda x: net_D(x, y)
    diff = critic(fake) - critic(real)
    return float((diff < 0).mean()), float(jax.nn.sigmoid(diff).mean())
```

:begin_tab:`jax`
在 JAX 里，我们先编译 `r3gan_step`，把 `d2l.critic_step` 和 `d2l.generator_step` 合成每一次训练迭代里的一次即时编译调用：
:end_tab:

```{.python .input #dcgan-three-arms}
%%tab jax
#@save
@nnx.jit(static_argnums=(4, 5))
def r3gan_step(net_G, net_D, opt_G, opt_D, loss_D, loss_G, gamma,
               X, z, y, X2, z2, y2):
    """One critic step on X against G(z), one generator step on (X2, z2);
    generated images take the labels y, y2 (None: unconditional). Return
    the critic loss, R1, R2 and the generator loss."""
    fake = net_G(z) if y is None else net_G(z, y)
    loss_d, r1, r2 = d2l.critic_step(net_D, opt_D, loss_D, X, fake, gamma, y)
    loss_g = d2l.generator_step(net_G, opt_G, loss_G, net_D, X2, z2, y2)
    return loss_d, r1, r2, loss_g
```

保存下来的循环 `train_r3gan` 在翻转过的真实批量上交替调用 :numref:`sec_gan_convergence` 的 `d2l.critic_step` 与 `d2l.generator_step`，并在每一步之后更新 EMA 生成器。评论家步返回 $R_1$ 与 $R_2$ 的批量均值，所以每一支实验臂都记下评论家在真实图像上的陡度 $\mathbb{E}_x\|\nabla_x D(x)\|^2$（第一支的权重 $\gamma = 0$）。每 250 步，循环还对 256 对新样本调用 `pair_stats`：

```{.python .input #dcgan-loss-a-b-on-one-backbone-1}
%%tab pytorch
#@save
def train_r3gan(net_G, net_D, loss_D, loss_G, gamma, num_steps, images,
                labels=None, *, eval_images=None, eval_labels=None,
                eval_size=256, batch_size=64, lr=2e-4, half_life=500,
                log_every=250, seed=None):
    """Train with Adam (beta_1 = 0), alternating critic_step and
    generator_step on flipped real batches; a generated batch takes the
    labels of its real batch, if any. Every log_every steps, log the losses,
    R1, R2 and pair_stats on fresh pairs from eval_images (default: images).
    Return the EMA of the generator and the history, a dict of arrays."""
    if seed is not None:
        torch.manual_seed(seed)
    if eval_images is None:
        eval_images, eval_labels = images, labels
    opt_G, opt_D = [torch.optim.Adam(net.parameters(), lr, betas=(0.0, 0.99))
                    for net in (net_G, net_D)]
    noise = lambda n: torch.randn(n, net_G.latent_dim, device=images.device)
    generate = lambda z, y: net_G(z) if y is None else net_G(z, y)
    ema = EMA(net_G, half_life)
    history = {k: [] for k in ('step', 'loss_D', 'loss_G', 'R1', 'R2',
                               'accuracy', 'rank_weight')}
    for step in range(1, num_steps + 1):
        X, y = sample_real(images, batch_size, labels)
        with torch.no_grad():
            fake = generate(noise(batch_size), y)
        loss_d, r1, r2 = d2l.critic_step(net_D, opt_D, loss_D, X, fake,
                                         gamma, y)
        X, y = sample_real(images, batch_size, labels)
        loss_g = d2l.generator_step(net_G, opt_G, loss_G, net_D, X,
                                    noise(batch_size), y)
        ema.update(net_G)
        if step % log_every == 0:  # fresh pairs of real and generated images
            X, y = sample_real(eval_images, eval_size, eval_labels)
            with torch.no_grad():
                fake = generate(noise(eval_size), y)
            acc, weight = pair_stats(net_D, X, fake, y)
            logs = (step, loss_d, loss_g, r1, r2, acc, weight)
            for k, v in zip(history, logs):
                history[k].append(float(v))
    return ema.model, {k: np.array(v) for k, v in history.items()}
```

```{.python .input #dcgan-loss-a-b-on-one-backbone-1}
%%tab jax
#@save
def train_r3gan(net_G, net_D, loss_D, loss_G, gamma, num_steps, images,
                labels=None, *, eval_images=None, eval_labels=None,
                eval_size=256, batch_size=64, lr=2e-4, half_life=500,
                log_every=250, seed=None):
    """Train with Adam (beta_1 = 0), alternating critic_step and
    generator_step on flipped real batches; a generated batch takes the
    labels of its real batch, if any. Every log_every steps, log the losses,
    R1, R2 and pair_stats on fresh pairs from eval_images (default: images).
    Return the EMA of the generator and the history, a dict of arrays."""
    key = d2l.get_key() if seed is None else jax.random.key(seed)
    if eval_images is None:
        eval_images, eval_labels = images, labels
    opt_G, opt_D = [nnx.Optimizer(net, optax.adam(lr, b1=0.0, b2=0.99),
                                  wrt=nnx.Param) for net in (net_G, net_D)]
    noise = lambda key, n: jax.random.normal(key, (n, net_G.latent_dim))
    generate = lambda z, y: net_G(z) if y is None else net_G(z, y)
    ema = EMA(net_G, half_life)
    history = {k: [] for k in ('step', 'loss_D', 'loss_G', 'R1', 'R2',
                               'accuracy', 'rank_weight')}
    for step in range(1, num_steps + 1):
        key, kx, kz, kx2, kz2 = jax.random.split(key, 5)
        X, y = sample_real(kx, images, batch_size, labels)
        X2, y2 = sample_real(kx2, images, batch_size, labels)
        loss_d, r1, r2, loss_g = r3gan_step(
            net_G, net_D, opt_G, opt_D, loss_D, loss_G, gamma,
            X, noise(kz, batch_size), y, X2, noise(kz2, batch_size), y2)
        ema.update(net_G)
        if step % log_every == 0:  # fresh pairs of real and generated images
            key, kx, kz = jax.random.split(key, 3)
            X, y = sample_real(kx, eval_images, eval_size, eval_labels)
            fake = generate(noise(kz, eval_size), y)
            acc, weight = pair_stats(net_D, X, fake, y)
            logs = (step, loss_d, loss_g, r1, r2, acc, weight)
            for k, v in zip(history, logs):
                history[k].append(float(v))
    return ema.model, {k: np.array(v) for k, v in history.items()}
```

`train_arm` 在每一支实验臂里用同一个随机种子（seed）搭建两个网络，训练它们，并返回评论家的训练–留出差距：它在 1,024 张训练图像和 1,024 张留出图像上的平均得分之差。

```{.python .input #dcgan-three-arms-1}
%%tab pytorch
def train_arm(loss_D, loss_G, gamma, num_steps):
    torch.manual_seed(0)  # the same initialization in every arm
    net_G = Generator(100, 64, 512).to(device)
    net_D = Discriminator(64, 32).to(device)
    ema_G, history = train_r3gan(net_G, net_D, loss_D, loss_G, gamma,
                                 num_steps, train_imgs, seed=1)
    with torch.no_grad():
        gap = (net_D(train_imgs[:1024]).mean()
               - net_D(holdout_imgs[:1024]).mean())
    return ema_G, history, float(gap)
```

```{.python .input #dcgan-three-arms-1}
%%tab jax
def train_arm(loss_D, loss_G, gamma, num_steps):
    rngs = nnx.Rngs(0)  # the same initialization in every arm
    net_G = Generator(100, 64, 512, rngs=rngs)
    net_D = Discriminator(64, 32, rngs=rngs)
    ema_G, history = train_r3gan(net_G, net_D, loss_D, loss_G, gamma,
                                 num_steps, train_imgs, seed=1)
    gap = (net_D(train_imgs[:1024]).mean()
           - net_D(holdout_imgs[:1024]).mean())
    return ema_G, history, float(gap)
```

受罚的一步比不受罚的一步贵，因为惩罚要对评论家的输入梯度再求一次导。每次运行之后，我们印出评论家的损失和惩罚，对最后 2,000 步的八次检查取平均，以及训练–留出差距。

```{.python .input #dcgan-loss-a-b-on-one-backbone-2}
%%tab pytorch, jax
arms = {'NS': (d2l.gan_loss_D, d2l.gan_loss_G, 0, 6000),
        'NS + R1 + R2': (d2l.gan_loss_D, d2l.gan_loss_G, 10, 12000),
        'RpGAN + R1 + R2': (d2l.rpgan_loss_D, d2l.rpgan_loss_G, 10, 12000)}
runs = {}
for name, (loss_D, loss_G, gamma, num_steps) in arms.items():
    ema_G, hist, gap = train_arm(loss_D, loss_G, gamma, num_steps)
    runs[name] = (ema_G, hist)
    loss, r1, r2 = (hist[k][-2000 // 250:].mean()  # the last 2,000 steps
                    for k in ('loss_D', 'R1', 'R2'))
    print(f'{name:16s} critic loss {loss:.2f}, '
          f'penalty {gamma / 2 * (r1 + r2):.3f}, train-holdout gap {gap:+.2f}')
```

两支受罚的评论家都适度地停在均衡值之下（经典 logistic 为 $1.04$，对照 $2\log 2 \approx 1.39$；配对为 $0.47\text{--}0.51$，对照 $\log 2 \approx 0.69$），无惩罚的评论家则掉到 $0.57\text{--}0.58$。

### 训练轨迹与生成样本（Training Traces and Generated Samples）

每 250 步画出评论家的输入梯度平方 $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$、成对排序准确率 $\hat P(D(x) > D(x'))$，以及相对排序权重 $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$，就能看出梯度惩罚怎样稳住训练：

```{.python .input #dcgan-loss-a-b-on-one-backbone-4}
%%tab pytorch, jax
fig, axes = d2l.plt.subplots(1, 3, figsize=(12, 3.2))
hists = [hist for _, hist in runs.values()]
for ax, key, ylabel, yscale in zip(
        axes, ('R1', 'accuracy', 'rank_weight'),
        (r'$E\,\|\nabla_x D(x)\|^2$', 'ranking accuracy',
         r'rank weight $w_{\mathrm{Rp}}$'),
        ('log', 'linear', 'linear')):
    d2l.plot([h['step'] for h in hists], [h[key] for h in hists], 'step',
             ylabel, yscale=yscale, axes=ax)
axes[0].legend(list(runs), loc='center right')
fig.tight_layout()
```

没有 $R_1 + R_2$ 时，评论家的平方梯度范数爬高两个数量级（到 $1\text{--}8$，受罚的评论家约为 $0.01$）。三个评论家都能把 $> 90\%$ 的对排对，可受罚的评论家保持很小的得分间隔（$w_{\mathrm{Rp}} \in [0.25, 0.40]$，对应的 logit 差中位数大约 $0.7$），无惩罚的评论家则把 $w_{\mathrm{Rp}}$ 压到 $0.15$ 以下。

为了在视觉上比较样本质量，我们先定义辅助函数 `tile_images`，把一批落在 $[-1, 1]$ 的图像排成一张 $[0, 1]$ 的网格：

```{.python .input #dcgan-samples-of-the-three-arms-1}
%%tab pytorch
#@save
def tile_images(imgs, num_rows):
    """Tile images (n, 3, h, w) in [-1, 1] into one (rows * h, cols * w, 3)
    array in [0, 1]."""
    n, c, h, w = imgs.shape
    grid = (imgs.clamp(-1, 1) + 1) / 2
    grid = grid.reshape(num_rows, n // num_rows, c, h, w)
    grid = grid.permute(0, 3, 1, 4, 2)  # (rows, h, cols, w, c)
    return grid.reshape(num_rows * h, -1, c).cpu().numpy()
```

```{.python .input #dcgan-samples-of-the-three-arms-1}
%%tab jax
#@save
def tile_images(imgs, num_rows):
    """Tile images (n, h, w, 3) in [-1, 1] into one (rows * h, cols * w, 3)
    array in [0, 1]."""
    n, h, w, c = imgs.shape
    grid = (jnp.clip(imgs, -1, 1) + 1) / 2
    grid = grid.reshape(num_rows, n // num_rows, h, w, c)
    grid = grid.transpose(0, 2, 1, 3, 4)  # (rows, h, cols, w, c)
    return np.asarray(grid.reshape(num_rows * h, -1, c))
```

现在在同一组 64 个潜向量 `z_show` 上评估全部四个 EMA 生成器——DCGAN 和三支无归一化实验臂——并把输出排成 $8 \times 8$ 的网格：

```{.python .input #dcgan-loss-a-b-on-one-backbone-3}
%%tab pytorch
torch.manual_seed(42)
z_show = torch.randn(64, 100, device=device)
gens = {'DCGAN': ema.model,
        **{name: ema_G for name, (ema_G, _) in runs.items()}}
with torch.no_grad():
    grids = [tile_images(G(z_show), 8) for G in gens.values()]
d2l.show_images(grids, 1, 4, titles=list(gens), scale=3.4);
```

```{.python .input #dcgan-loss-a-b-on-one-backbone-3}
%%tab jax
z_show = jax.random.normal(jax.random.key(42), (64, 100))
gens = {'DCGAN': ema.model,
        **{name: ema_G for name, (ema_G, _) in runs.items()}}
grids = [tile_images(G(z_show), 8) for G in gens.values()]
d2l.show_images(grids, 1, 4, titles=list(gens), scale=3.4);
```

没有批量归一化、也没有梯度惩罚时，`NS` 实验臂完全模式坍塌（64 个潜码全都是一块均匀的灰；见练习 :exref:`ex_dcgan-rerun-arm-classic-loss`）。加上 $R_1 + R_2$（`NS + R1 + R2` 与 `RpGAN + R1 + R2`）就防止了坍塌，在干净的白底上生成多样的、居中的精灵图剪影。

## 定量评价指标（Quantitative Evaluation Metrics）

肉眼很容易看出灾难性的坍塌，可要比较两个还能用的生成器，就得有定量指标。标准的 GAN 评估把 $n$ 张真实图像和 $n$ 张生成图像送进一个预训练的特征提取器 $\phi(x) \in \mathbb{R}^d$，再用 :numref:`sec_gan_objectives` 的闭式距离，度量两个经验特征分布之间的差异。

### FID 与 KID（FID and KID）

1. **弗雷歇起始距离（Fréchet Inception Distance, FID）** :cite:`Heusel.Ramsauer.Unterthiner.ea.2017` 给真实特征云和生成特征云各拟合一个多元高斯 $\mathcal{N}(\mu_p, \Sigma_p)$ 与 $\mathcal{N}(\mu_q, \Sigma_q)$，并计算它们之间的平方 Wasserstein-2 距离 :cite:`Dowson.Landau.1982,Givens.Shortt.1984`：

   $$
   \begin{aligned}
   \mathrm{FID}
   &= \big\| \mu_p - \mu_q \big\|^2 \\
   &\quad + \operatorname{tr}\!\Big( \Sigma_p + \Sigma_q
   - 2 \big( \Sigma_p^{1/2}\, \Sigma_q\, \Sigma_p^{1/2} \big)^{1/2} \Big).
   \end{aligned}
   $$
   :eqlabel:`eq_gan_fid`

   FID 只依赖特征分布的前两阶矩（moment），它的插入样本协方差估计在有限样本下有正的 $O(1/n)$ 偏差（练习 :exref:`ex_dcgan-measure-finite-sample-bias`）。

2. **核起始距离（KID）** :cite:`Binkowski.Sutherland.Arbel.ea.2018` 用三次多项式核 $k(u, v) = (u^\top v / d + 1)^3$ 计算无偏的平方最大均值差异（maximum mean discrepancy, MMD）（`d2l.mmd2_unbiased`，:numref:`sec_gan_objectives`），比较到三阶为止的特征矩（练习 :exref:`ex_dcgan-moments-fid-kid`）：

   $$
   \begin{aligned}
   \widehat{\mathrm{MMD}}^2
   &= \frac{1}{n_p(n_p-1)} \sum_{i \neq i'} k\big(\phi(x_i), \phi(x_{i'})\big) \\
   &\quad + \frac{1}{n_q(n_q-1)} \sum_{j \neq j'} k\big(\phi(x'_j), \phi(x'_{j'})\big) \\
   &\quad - \frac{2}{n_p n_q} \sum_{i,j} k\big(\phi(x_i), \phi(x'_j)\big).
   \end{aligned}
   $$
   :eqlabel:`eq_gan_kid`

```{.python .input #dcgan-measuring-sample-quality}
%%tab pytorch, jax
#@save
def fid_score(feat_p, feat_q):
    """Frechet distance between Gaussians fitted to two feature sets."""
    feat_p = np.asarray(feat_p, np.float64)
    feat_q = np.asarray(feat_q, np.float64)
    mu_p, mu_q = feat_p.mean(0), feat_q.mean(0)
    C_p = np.cov(feat_p, rowvar=False)
    C_q = np.cov(feat_q, rowvar=False)
    lam, U = np.linalg.eigh(C_p)
    sqrt_C_p = (U * np.sqrt(np.maximum(lam, 0))) @ U.T
    M = sqrt_C_p @ C_q @ sqrt_C_p
    cross = np.linalg.eigvalsh((M + M.T) / 2)   # symmetric up to rounding
    return (((mu_p - mu_q) ** 2).sum() + np.trace(C_p) + np.trace(C_q)
            - 2 * np.sqrt(np.maximum(cross, 0)).sum())

#@save
def kid_score(feat_p, feat_q):
    """Unbiased MMD^2 between two feature sets, cubic polynomial kernel."""
    d = feat_p.shape[1]
    kernel = lambda a, b: (a @ b.T / d + 1) ** 3
    return d2l.mmd2_unbiased(kernel(feat_p, feat_p), kernel(feat_q, feat_q),
                             kernel(feat_p, feat_q))
```

### 一个特征网络（A Feature Network）

标准基准用 ImageNet 预训练的 Inception-v3 的 2,048 维特征，或自监督的 DINOv2 特征来算 FID 和 KID :cite:`Stein.Cresswell.Hosseinzadeh.ea.2023,Oquab.Darcet.Moutakanni.ea.2024`。为了让这本笔记本（notebook）自洽，我们在 $32 \times 32$ 分辨率上把一个轻量的 3 块 CIFAR-10 分类器 `d2l.FeatureCNN`（:numref:`subsec_utils_feature_cnn`）训练 15 轮，用它 128 维的倒数第二层当作 $\phi$（$64 \times 64$ 的精灵图经 $2 \times 2$ 平均池化下采样到 $32 \times 32$）。

```{.python .input #dcgan-a-feature-network-1}
%%tab pytorch
#@save
def batched(f, X, batch_size=1000):
    """Apply f to X in batches, without gradients, and concatenate."""
    with torch.no_grad():
        return torch.cat([f(X_k) for X_k in X.split(batch_size)])
```

```{.python .input #dcgan-a-feature-network-1}
%%tab jax
#@save
def batched(f, X, batch_size=1000):
    """Apply f to X in batches and concatenate."""
    return jnp.concatenate([f(X[i:i + batch_size])
                            for i in range(0, len(X), batch_size)])
```

用 `batched` 做省内存的评估：载入 CIFAR-10，在 $32 \times 32$ 分辨率上以随机 4 像素平移训练 `d2l.FeatureCNN`，并核验它在测试集上的分类准确率：

```{.python .input #dcgan-a-feature-network-trained-in-the-notebook-2}
%%tab pytorch
cifar_X, cifar_y, test_X, test_y = d2l.load_cifar10_arrays()
torch.manual_seed(0)
cnn = d2l.FeatureCNN(resolution=32).to(device)
d2l.train_feature_cnn(cnn, cifar_X, cifar_y, shift=4)
pred = batched(cnn, test_X).argmax(1)
print(f'CIFAR-10 test accuracy: {float((pred == test_y).float().mean()):.3f}')
```

```{.python .input #dcgan-a-feature-network-trained-in-the-notebook-2}
%%tab jax
cifar_X, cifar_y, test_X, test_y = d2l.load_cifar10_arrays()
cnn = d2l.FeatureCNN(resolution=32, rngs=nnx.Rngs(1))
d2l.train_feature_cnn(cnn, cifar_X, cifar_y, shift=4)
pred = batched(cnn, test_X).argmax(1)
print(f'CIFAR-10 test accuracy: {float((pred == test_y).mean()):.3f}')
```

### 精确率与召回率（Precision and Recall）
:label:`subsec_gan_precision_recall`

FID 或 KID 这样的单一距离把两种不同的失败混在一起：*保真度差*（生成的图像不真实，落在 $p$ 的支撑之外）和*覆盖差*（模式丢弃（mode dropping），盖不住 $p$ 的某些部分）。:citet:`Kynkaanniemi.Karras.Laine.ea.2019` 用特征空间里的 $K$ 近邻球把它们分开。在每个真实特征 $\phi(x_i)$ 周围，令 $B(\phi(x_i), r_i)$ 为伸到它第 $K$ 近真实邻居的欧氏球；在生成特征里类似地定义 $B(\phi(x'_j), r'_j)$（我们取 $K = 3$）。于是：

$$
\begin{aligned}
\mathrm{precision} &= \frac{1}{n_q} \sum_{j=1}^{n_q} \mathbb{1}\Big[\phi(x'_j) \in \textstyle\bigcup_i B\big(\phi(x_i), r_i\big)\Big], \\
\mathrm{recall} &= \frac{1}{n_p} \sum_{i=1}^{n_p} \mathbb{1}\Big[\phi(x_i) \in \textstyle\bigcup_j B\big(\phi(x'_j), r'_j\big)\Big].
\end{aligned}
$$

*精确率*是落进估计出来的真实特征支撑里的生成样本比例，*召回率*是被估计出来的生成特征支撑盖住的真实样本比例。生成器坍塌成单一输出时，它的 $K$ 近邻半径 $r'_j$ 缩到零，召回率就被赶到 $0$。

```{.python .input #dcgan-precision-and-recall}
%%tab pytorch, jax
#@save
def precision_recall(feat_real, feat_gen, k=3, chunk=1000):
    """k-NN precision and recall of two feature sets: the fraction of each
    set inside the union of the other set's balls, each ball reaching to its
    center's k-th nearest neighbor; return (precision, recall)."""
    P = np.asarray(feat_real, np.float64)
    Q = np.asarray(feat_gen, np.float64)
    def dists(A, B):  # (len(A), len(B)) Euclidean distances
        sq = (A ** 2).sum(1)[:, None] - 2 * A @ B.T + (B ** 2).sum(1)
        return np.sqrt(np.maximum(sq, 0))
    def chunks(A):
        return (A[i:i + chunk] for i in range(0, len(A), chunk))
    def radii(A):  # sorted distances start with the point itself, at 0
        return np.concatenate([np.partition(dists(a, A), k, axis=1)[:, k]
                               for a in chunks(A)])
    def covered(A, B, r_B):  # is each row of A inside some ball of B?
        return np.concatenate([(dists(a, B) <= r_B).any(1)
                               for a in chunks(A)])
    return (float(covered(Q, P, radii(P)).mean()),
            float(covered(P, Q, radii(Q)).mean()))
```

### 给各次运行打分（Scoring the Runs）

我们对每个生成器的移动平均取 $n = 4{,}059$ 个样本，对着全部 4,059 张留出精灵图打分。每个生成器在两批潜码上打分，于是第二行看出分数在只换样本时动多少。作为下限（floor），我们把两批互不相交的、各 4,059 张的训练图像彼此打分：它们之间的任何距离都是估计器噪声，对 FD 来说还有有限样本偏差。特征网络是我们自己的，所以分数称作 FD 和 $\mathrm{MMD}^2$，而不称作 FID 和 KID；它们也不能和发表的数值比，那些数值用的样本还要多十二倍。骨干没有 tanh，所以打分前先把输出截断；最后两列报告原始像素值高于 $+1$ 和低于 $-1$ 的比例。

```{.python .input #dcgan-scoring-the-runs-1}
%%tab pytorch
features = lambda imgs: batched(  # 2 x 2 averages: 64 x 64 -> 32 x 32
    cnn.features, F.avg_pool2d(imgs, 2)).cpu().numpy()
n = len(holdout_imgs)
zs = []
for seed in (7, 8):  # a second latent draw gives the sampling range
    torch.manual_seed(seed)
    zs.append(torch.randn(n, 100, device=device))
z_score = zs[0]
feat_gen, out_of_range = {}, {}  # out_of_range: fractions above +1, below -1
for name, G in gens.items():
    for row, z in zip((name, '  second draw'), zs):
        x = batched(G, z)
        out_of_range[(name, row)] = (float((x > 1).float().mean()),
                                     float((x < -1).float().mean()))
        feat_gen[(name, row)] = features(x.clamp(-1, 1))
feat_real = features(holdout_imgs)
feat_a, feat_b = features(train_imgs[:n]), features(train_imgs[n:2 * n])
white = float((holdout_imgs == 1).float().mean())
```

```{.python .input #dcgan-scoring-the-runs-1}
%%tab jax
features = lambda imgs: np.asarray(batched(  # 2 x 2 averages: 64 -> 32
    cnn.features, nnx.avg_pool(imgs, (2, 2), strides=(2, 2))))
n = len(holdout_imgs)
zs = [jax.random.normal(jax.random.key(seed), (n, 100))
      for seed in (7, 8)]  # a second latent draw gives the sampling range
z_score = zs[0]
feat_gen, out_of_range = {}, {}  # out_of_range: fractions above +1, below -1
for name, G in gens.items():
    for row, z in zip((name, '  second draw'), zs):
        x = batched(G, z)
        out_of_range[(name, row)] = (float((x > 1).mean()),
                                     float((x < -1).mean()))
        feat_gen[(name, row)] = features(jnp.clip(x, -1, 1))
feat_real = features(holdout_imgs)
feat_a, feat_b = features(train_imgs[:n]), features(train_imgs[n:2 * n])
white = float((holdout_imgs == 1).mean())
```

每一组特征都和留出精灵图的特征比较；第一行是下限。

```{.python .input #dcgan-scoring-the-two-runs}
%%tab pytorch, jax
print(f'{"run":17s}{"FD":>7s}{"MMD^2":>8s}{"precision":>11s}{"recall":>8s}'
      f'{"> +1":>7s}{"< -1":>7s}')
scored = {(None, 'real vs. real'): (feat_a, feat_b),
          **{key: (feat_real, feat) for key, feat in feat_gen.items()}}
for key, (ref, feat) in scored.items():
    precision, recall = precision_recall(ref, feat)
    oor = ''.join(f'{v:7.3f}' for v in out_of_range.get(key, ()))
    print(f'{key[1]:17s}{fid_score(ref, feat):7.2f}{kid_score(ref, feat):8.3f}'
          f'{precision:11.2f}{recall:8.2f}{oor}')
print(f'real pixel values equal to +1: {white:.0%}')
```

这张表突出几条主要的教训：

1. **真实对真实的基线下限：** 两批互不相交的、各 $4{,}059$ 张真实精灵图得分 $\text{FD} \approx 0.2$（来自有限样本的协方差偏差），$\widehat{\mathrm{MMD}}^2 \approx 0.000$，精确率/召回率为 $0.95$。再抽一批潜码，FD 的变动 $\leq 0.2$。
2. **坍塌对受罚训练：** 坍塌了的无惩罚 `NS` 实验臂得分 $\text{FD} \approx 64\text{--}72$，且 $\text{recall} = 0.00$、$\text{precision} \leq 0.07$。加上 $R_1 + R_2$ 把 FD 降低一个数量级（$\sim 3.5\text{--}5.5$），并把精确率抬到 $\sim 0.35\text{--}0.4$、召回率抬到 $\sim 0.4$。
3. **特征空间的敏感性（DCGAN 对受罚骨干）：** 尽管受罚骨干在 $64 \times 64$ 上轮廓更干净、背景更白，2015 年的 DCGAN 在我们 $32 \times 32$ 的 CIFAR-10 分类器特征里 FD 更低（$\sim 2$），$\widehat{\mathrm{MMD}}^2$ 也更低，因为 $2 \times 2$ 下采样把 DCGAN 的高频斑块抹平了。特征空间指标始终反映的是底层特征网络的不变性和分辨率。

## 潜空间插值与评论家过拟合（Latent Interpolation and Critic Overfitting）

### 潜空间插值（Latent Space Interpolation）

为了检查生成器学到的是从潜码到图像的光滑映射，而不是记住离散模板，我们在 64 对潜向量之间线性插值，$t \in [0, 1]$ 时 $z_t = (1 - t)z_0 + t z_1$，并把生成图像 $G(z_t)$ 和逐像素交叉淡化（cross-fade）$(1 - t)G(z_0) + t G(z_1)$ 比较。

```{.python .input #dcgan-latent-interpolation}
%%tab pytorch
G = runs['RpGAN + R1 + R2'][0]
torch.manual_seed(0)
z0, z1 = torch.randn(2, 64, 1, 100, device=device)  # 64 pairs of codes
t = torch.linspace(0, 1, 8, device=device).view(1, 8, 1)
path = batched(G, ((1 - t) * z0 + t * z1).reshape(-1, 100)).clamp(-1, 1)
path = path.reshape(64, 8, 3, 64, 64)               # (pair, step, image)
t = t.view(1, 8, 1, 1, 1)
fade = (1 - t) * path[:, :1] + t * path[:, -1:]     # pixel cross-fades
inner = lambda x: features(x[:, 1:-1].flatten(0, 1))
print(f'precision of the inner steps: latent walk '
      f'{precision_recall(feat_real, inner(path))[0]:.2f}, '
      f'cross-fade {precision_recall(feat_real, inner(fade))[0]:.2f}')
d2l.show_images([tile_images(x[:8].flatten(0, 1), 8) for x in (path, fade)],
                1, 2, titles=['latent walk', 'pixel cross-fade'], scale=4.5);
```

```{.python .input #dcgan-latent-interpolation}
%%tab jax
G = runs['RpGAN + R1 + R2'][0]
z0, z1 = jax.random.normal(jax.random.key(0), (2, 64, 1, 100))  # 64 pairs
t = jnp.linspace(0, 1, 8).reshape(1, 8, 1)
path = jnp.clip(batched(G, ((1 - t) * z0 + t * z1).reshape(-1, 100)), -1, 1)
path = path.reshape(64, 8, 64, 64, 3)               # (pair, step, image)
t = t.reshape(1, 8, 1, 1, 1)
fade = (1 - t) * path[:, :1] + t * path[:, -1:]     # pixel cross-fades
inner = lambda x: features(x[:, 1:-1].reshape(-1, 64, 64, 3))
print(f'precision of the inner steps: latent walk '
      f'{precision_recall(feat_real, inner(path))[0]:.2f}, '
      f'cross-fade {precision_recall(feat_real, inner(fade))[0]:.2f}')
d2l.show_images([tile_images(x[:8].reshape(-1, 64, 64, 3), 8)
                 for x in (path, fade)],
                1, 2, titles=['latent walk', 'pixel cross-fade'], scale=4.5);
```

中间的潜空间插值保持与随机生成样本相同的特征精确率（$\sim 0.35\text{--}0.38$），形状和颜色平滑过渡；逐像素交叉淡化则产生重影的双重曝光，精确率掉到一半（$\sim 0.18\text{--}0.21$）。

### 评论家过拟合与不泄漏的增广（Critic Overfitting and Non-Leaking Augmentation）

评论家有 $1.6\text{M}$ 个参数，训练精灵图有 $36{,}538$ 张，12,000 步里每张训练图像大约被看到 20 次。受罚的评论家表现出很小的训练–留出得分差（$+0.02$ 到 $+0.05$，对照真实对生成的间隔约 $0.7$；练习 :exref:`ex_dcgan-scale-free-overfitting-statistic`）。可是在更小的数据集或更长的运行上，判别器记住训练集会让 FID 变差 :cite:`Karras.Aittala.Hellsten.ea.2020`。标准的补救是自适应判别器增广（Adaptive Discriminator Augmentation, ADA，:citet:`Karras.Aittala.Hellsten.ea.2020`）和 DiffAugment :cite:`Zhao.Liu.Lin.ea.2020`：在梯度路径内部，对真实图像和生成图像都施加可逆的、*不泄漏*（non-leaking）的增广（只增广真实图像，像我们的水平翻转那样，会把生成器训向增广后的分布；练习 :exref:`ex_dcgan-augmentation-leaks`）。

## 小结

DCGAN 靠转置卷积和步幅卷积、批量归一化、很小的权重初始化（$\sigma = 0.02$），以及 $\beta_1 = 0.5$ 的 Adam，在经典 logistic 损失下把卷积对抗训练稳住。拿掉批量归一化和架构稳定器，无惩罚的 logistic 损失就完全坍塌；加上零中心的梯度惩罚（$R_1 + R_2$）则把评论家梯度压低两个数量级，并让一个极简的双线性重采样骨干能够可靠地训练。对生成器权重做指数移动平均进一步阻尼极小极大（minimax）振荡，前提是批量归一化的滑动统计量在存在时被重新校准。最后，定量的图像评估经由弗雷歇距离（:eqref:`eq_gan_fid`）、核起始距离（:eqref:`eq_gan_kid`）以及 $K$ 近邻精确率与召回率，比较真实特征云和生成特征云，并且始终用真实对真实的有限样本下限来校准。

## 练习

1. **梯度惩罚的权重与图像分辨率。** 因为 $\nabla_x D(x)$ 的单位是长度的倒数，惩罚权重 $\gamma$ 依赖于图像分辨率和像素缩放。
    1. 令 $U$ 把 $64 \times 64$ 的图像 $x$ 上采样到 $128 \times 128$，办法是把每个像素复制成一个 $2 \times 2$ 的块；令 $A$ 对每个 $2 \times 2$ 的块取平均，使 $D' = D \circ A$ 满足 $D'(Ux) = D(x)$。把 $\|\nabla D'(Ux)\|^2$ 用 $\|\nabla D(x)\|^2$ 表示出来，并找出使 $128 \times 128$ 的惩罚等于 $64 \times 64$ 的惩罚的权重 $\gamma'$。
    1. 若像素值归一化到 $[0, 1]$ 而不是 $[-1, 1]$，$\gamma$ 必须怎样重新缩放？
    1. 把 (a) 的结果和 StyleGAN2-ADA 所用的经验法则 $\gamma \propto r^2 / B$（分辨率 $r$，批量大小 $B$）联系起来 :cite:`Karras.Aittala.Hellsten.ea.2020`。
   :exlabel:`ex_dcgan-penalty-weight-resolution`

1. [code] **无尺度的评论家过拟合统计量。** 为了在得分尺度不同的目标之间比较评论家的记忆，:citet:`Karras.Aittala.Hellsten.ea.2020` 定义

   $$
   \begin{aligned}
   r_v &= \frac{\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{holdout}}]}{\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{generated}}]}, \\
   r_t &= \mathbb{E}\big[\operatorname{sign}(D_{\textrm{train}})\big].
   \end{aligned}
   $$

    1. 证明 $r_v$ 对正的仿射变换 $D \mapsto aD + c$（$a > 0$）不变，而原始差距 $\mathbb{E}[D_{\textrm{train}}] - \mathbb{E}[D_{\textrm{holdout}}]$ 随 $a$ 缩放，$r_t$ 则依赖偏移 $c$。
    1. 对一个偏移不变的配对评论家，$\mathbb{E}[\operatorname{sign}(D_{\textrm{train}} - D_{\textrm{holdout}})]$ 在 $D$ 的哪些变换下不变？训练得分和留出得分分布相同时，它取什么值？
    1. 修改 `train_arm`，让它返回 `net_D`，并对三支实验臂各在 1,024 张图像上计算 $r_v$ 和 $\mathbb{E}[\operatorname{sign}(D_{\textrm{train}} - D_{\textrm{holdout}})]$。
   :exlabel:`ex_dcgan-scale-free-overfitting-statistic`

1. [code] **FID 对 KID 的有限样本偏差。**
    1. 对 $n \in \{250, 500, 1000, 2000, 4059\}$，各做五次随机划分，计算两批互不相交的、各 $n$ 张训练精灵图之间的真实对真实 FD 和 $\widehat{\mathrm{MMD}}^2$。
    1. 把 FD 对 $1/n$ 做线性回归，并外推到 $1/n \to 0$（:citet:`Chong.Forsyth.2020`）。$n = 500$ 和 $n = 4{,}059$ 时有限样本偏差有多大？
    1. 对 `RpGAN + R1 + R2` 生成器对着留出精灵图重复这个 $1/n$ 线性拟合。因为 $1/n$ 的斜率依赖生成器的特征协方差，说明小 $n$ 处的有限样本偏差怎样能把两个生成器的名次倒过来。
   :exlabel:`ex_dcgan-measure-finite-sample-bias`

1. [code] **权重初始化与模式坍塌。** ● 把样本多样性定义成：`z_show` 上生成图像的平均成对特征距离，除以 64 张留出精灵图的平均成对特征距离。
    1. 对无惩罚的 `NS` 实验臂，在 He 扇入初始化和 $\sigma \in \{0.01, 0.02, 0.05\}$ 的 $\mathcal{N}(0, \sigma^2)$ 初始化下，于 5,000 步里每 500 步记下样本多样性和 $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$。评论家梯度范数的尖峰是否先于多样性的下跌？
    1. 把扇入那一次运行在三个种子上重复，并测量坍塌所在的步在种子之间变动多大。
   :exlabel:`ex_dcgan-rerun-arm-classic-loss`

1. **FID 与 KID 抓住的矩。** ●
    1. 用二项式定理展开三次 KID 核 $k(u, v) = (u^\top v / d + 1)^3$，证明总体 $\mathrm{MMD}^2(p, q)$ 等于

       $$\sum_{j=1}^{3} \binom{3}{j} d^{-j}\, \big\| \mathbb{E}_p[u^{\otimes j}] - \mathbb{E}_q[u^{\otimes j}] \big\|_F^2,$$

       因而比较的是特征分布的前三阶矩。
    1. 在一维（$d = 1$）里，计算 $p = \mathcal{N}(0, 1)$ 与下列分布之间的总体 FID 和三次核 $\mathrm{MMD}^2$：（i）平移后的指数分布 $X - 1$，$X \sim \textrm{Exp}(1)$（均值 $0$，方差 $1$，偏度 $2$）；（ii）对称混合 $\tfrac12\mathcal{N}(-a, 1 - a^2) + \tfrac12\mathcal{N}(a, 1 - a^2)$（$0 < a < 1$）。
   :exlabel:`ex_dcgan-moments-fid-kid`

1. **不泄漏的数据增广。** ● 令 $F$ 为水平翻转算子，$T_\rho r = (1 - \rho)r + \rho\,F_\# r$ 为以概率 $\rho$ 翻转 $r$ 的样本所得的分布。
    1. 只以 $\rho = \tfrac12$ 翻转真实图像时（如 `sample_real`），生成器被训向 $T_{1/2} p$。若真实精灵图里有比例 $\alpha$ 朝左、且没有朝右的对应物，最优生成器的样本里朝右的比例是多少？
    1. 当 $T_\rho$ 在评论家内部同时作用于真实图像和生成图像时，用 $F^2 = I$ 证明：只要 $\rho \neq \tfrac12$，就有 $T_\rho q = T_\rho p \implies q = p$（*不泄漏*，:citet:`Karras.Aittala.Hellsten.ea.2020`）；而 $\rho = \tfrac12$ 时，任何与 $p$ 共享翻转对称化密度的分布都和 $p$ 无法区分。
   :exlabel:`ex_dcgan-augmentation-leaks`

[讨论](https://d2l.discourse.group/t/36812)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §16.5]{.kicker}

深度卷积生成对抗网络与架构稳定化<br>**转置卷积 · DCGAN 约定 · 指数移动平均与批量归一化重校准 · 无归一化的 R3GAN 骨干 · FID、KID 与精确率/召回率**
:::
:::

::: {.slide title="从平坦向量扩到 64×64 的 RGB 图像（Scaling from Flat Vectors to 64×64 RGB Images）"}
[动机]{.kicker}

全连接多层感知机生成器（§{sec_basic_gan}）不管二维局部性，给出的是发糙的 $28 \times 28$ 剪影；$64 \times 64$ 的 RGB 更难：

::: {.cols .vc}
::: {.col}
- **高维空间合成：** 一张 $64 \times 64$ 的 RGB 图像含有 $3 \times 64 \times 64 = 12{,}288$ 个相关像素，来自 100 维潜抽样 $z \sim \mathcal{N}(0, I_{100})$。
- **基准数据集（$40{,}597$ 张宝可梦精灵图）：** 缩放到 $64 \times 64$ 并缩放到 $[-1, 1]$，分成 $36{,}538$ 张训练精灵图和 $4{,}059$ 张留出测试精灵图，供定量评估。
- **两个引导问题：** （1）零中心的梯度惩罚（$R_1 + R_2$）能否取代批量归一化和架构稳定器？（2）没有似然时，怎样给图像保真度和模式覆盖打分？
:::

::: {.col .fig}
@!dcgan-the-pokemon-sprites-2
:::
:::
:::

::: {.slide title="用转置卷积做空间上采样（Spatial Upsampling via Transposed Convolutions）"}
[分辨率加倍]{.kicker}

::: {.cols .vc}
::: {.col}
$$n_{\textrm{out}} = s(n - 1) + k - 2p$$

- **分辨率加倍的层次：** 第 1 级（$k = 4, s = 1, p = 0$）把 $1 \times 1$ 投到 $4 \times 4$；第 2–5 级（$k = 4, s = 2, p = 1$）把空间宽度沿 $4 \to 8 \to 16 \to 32 \to 64$ 加倍。
- **棋盘格重叠的隐患（Odena et al., 2016）：** 卷积核大小 $k$ 不能被步幅 $s$ 整除时（例如 $k = 3, s = 2$），相邻输出像素收到交替的重叠次数（$2, 1, 2, 1$），印出棋盘格伪影。
:::

::: {.col .fig}
@fig:ch16-gan-transposed-conv
:::
:::
:::

::: {.slide title="2015 年的 DCGAN 架构与稳定器（The 2015 DCGAN Architecture and Stabilizers）"}
[架构约定]{.kicker}

Radford、Metz 与 Chintala（2015）用五条架构约定，把无惩罚的非饱和 logistic 损失稳住：

::: {.cols .vc}
::: {.col}
1. **全卷积层次：** 用 $G$ 里的转置卷积（$512 \to 256 \to 128 \to 64 \to 3$）和 $D$ 里的步幅卷积，换掉全部池化层和全连接层。
2. **批量归一化：** 每次卷积之后归一化激活，*生成器输出层和判别器输入块除外*。
3. **激活、初始化与 Adam：** $G$ 用 ReLU 加输出 $\tanh$；$D$ 全程用泄漏 ReLU（$\text{slope} = 0.2$）；权重从 $\mathcal{N}(0, 0.02^2)$ 抽取；Adam 用减小了的动量 $\beta_1 = 0.5$。
:::

::: {.col .fig .big}
![](../img/mdl-gan-dcgan.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现 DCGAN 的生成器块与评论家块（Implementing DCGAN Generator and Critic Blocks）" only="pytorch"}
[代码构造]{.kicker}

::: {.cols}
::: {.col}
@dcgan-generator-1
:::

::: {.col}
@dcgan-generator-3
:::
:::
:::

::: {.slide title="实现 DCGAN 的生成器块与评论家块（Implementing DCGAN Generator and Critic Blocks）" only="jax"}
[代码构造]{.kicker}

DCGAN 的初始化：卷积核来自 $\mathcal{N}(0, 0.02^2)$，批量归一化的缩放来自 $\mathcal{N}(1, 0.02^2)$，滑动平均以 $0.9$ 衰减：

@-dcgan-generator-1[1-9]
:::

::: {.slide title="实现 DCGAN 的生成器块与评论家块（续）（Implementing DCGAN Generator and Critic Blocks (cont.)）" only="jax"}
[代码构造]{.kicker}

生成器块用转置卷积上采样；评论家块用步幅卷积下采样：

@-dcgan-generator-1[11-]
:::

::: {.slide title="实现 DCGAN 的生成器块与评论家块（网络）（Implementing DCGAN Generator and Critic Blocks (networks)）" only="jax"}
[代码构造]{.kicker}

把这些块叠起来，把 100 维潜向量映成 $64 \times 64$ 的 RGB 图像，再映回单独一个得分：

@dcgan-generator-3
:::

::: {.slide title="指数移动平均的权重平均与批量归一化重校准（EMA Weight Averaging and BatchNorm Recalibration）" only="pytorch"}
[阻尼旋转轨道]{.kicker}

因为极小极大梯度迭代绕着均衡转（§{sec_gan_convergence}），它们的质心比最后一次迭代更靠近解。所以我们从生成器参数的**指数移动平均**里采样：

::: {.cols .vc}
::: {.col}
- **半衰期参数化（$n_{1/2}$ 步，$\beta = 2^{-1/n_{1/2}}$）：**
  $$\bar{\theta} \leftarrow \beta\,\bar{\theta} + (1 - \beta)\,\theta$$
  半衰期设为 $32{,}000$ 张图像（批量大小 $256$ 时 $n_{1/2} = 125$ 步；批量大小 $64$ 时 $500$ 步）。
- **隐患：过期的批量归一化统计量：** 从活网络抄来的滑动均值/方差缓冲，和平均后的权重 $\bar{\theta}$ 对不上。训练结束后，我们在 `train()` 模式下跑 $100$ 个新的前向批量（$0.9^{100} \approx 3 \times 10^{-5}$），为 $\bar{\theta}$ 重校准批量归一化缓冲。
:::

::: {.col .fig}
@dcgan-training-with-the-classic-loss-4
:::
:::
:::

::: {.slide title="指数移动平均的权重平均与批量归一化重校准（EMA Weight Averaging and BatchNorm Recalibration）" only="jax"}
[阻尼旋转轨道]{.kicker}

因为极小极大梯度迭代绕着均衡转（§{sec_gan_convergence}），它们的质心比最后一次迭代更靠近解。所以我们从生成器参数的**指数移动平均**里采样：

::: {.cols .vc}
::: {.col}
- **半衰期参数化（$n_{1/2}$ 步，$\beta = 2^{-1/n_{1/2}}$）：**
  $$\bar{\theta} \leftarrow \beta\,\bar{\theta} + (1 - \beta)\,\theta$$
  半衰期设为 $32{,}000$ 张图像（批量大小 $256$ 时 $n_{1/2} = 125$ 步；批量大小 $64$ 时 $500$ 步）。
- **隐患：过期的批量归一化统计量：** 从活网络抄来的滑动均值/方差缓冲，和平均后的权重 $\bar{\theta}$ 对不上。训练结束后，我们在 `train()` 模式下跑 $100$ 个新的前向批量（$0.9^{100} \approx 3 \times 10^{-5}$），为 $\bar{\theta}$ 重校准批量归一化缓冲。
:::

::: {.col .fig}
@-dcgan-training-with-the-classic-loss-4[1-12]
:::
:::
:::

::: {.slide title="指数移动平均的权重平均与批量归一化重校准（续）（EMA Weight Averaging and BatchNorm Recalibration (cont.)）" only="jax"}
[阻尼旋转轨道]{.kicker}

`average` 是一次编译好的更新：它把副本的每个参数推向活模型，并抄过其余状态，例如批量归一化统计量：

@dcgan-training-with-the-classic-loss-4[13-]
:::

::: {.slide title="宝可梦精灵图上的 DCGAN 训练结果（DCGAN Training Results on Pokémon Sprites）"}
[20 轮基线]{.kicker}

用经典非饱和 logistic 损失把 DCGAN 训 $20$ 轮（批量大小 $256$ 时 $2{,}840$ 步，$\text{lr} = 2 \times 10^{-4}, \beta_1 = 0.5$），得到认得出来的、多样的精灵图：

::: {.cols .vc}
::: {.col}
@!dcgan-training-with-the-classic-loss-2

- **目视检查：** 生成的精灵图在白底上有多样的剪影和配色，不过带高频斑驳纹理。
- **均衡之下的评论家损失：** 即便 `loss_D`（$\sim 0.25\text{--}0.45$）一直远低于随机猜测水平 $2\log 2 \approx 1.39$，批量归一化和 $\mathcal{N}(0, 0.02^2)$ 初始化仍防止了模式坍塌。
:::

::: {.col .fig}
@!dcgan-training-with-the-classic-loss-3
:::
:::
:::

::: {.slide title="为什么拿掉批量归一化？R3GAN 的极简骨干（Why Strip BatchNorm? The R3GAN Minimalist Backbone）"}
[从经验法则到受罚目标]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么 $R_1 + R_2$ 要拿掉批量归一化？** 批量归一化把一个小批量里的全部样本耦在一起，于是 $R_1$ 和 $R_2$ 所惩罚的、彼此独立的逐样本输入梯度 $\nabla_{x_i} D(x_i)$ 不再成立。
- **极简的无归一化架构（受 R3GAN 启发，Huang et al., 2024）：**
  - **双线性重采样加 $3 \times 3$ 卷积：** 换掉 $4 \times 4$ 的转置/步幅卷积，以避开棋盘格伪影。
  - **没有归一化层，输出也不用 $\tanh$：** $G$（$2.8\text{M}$ 个参数，从学到的 $4 \times 4 \times 128$ 常数加投影后的 $z$ 起步）和 $D$（$1.6\text{M}$ 个参数）都用泄漏 ReLU（$\text{slope} = 0.2$），并做 He 扇入初始化 $\mathrm{Var}(w) = \frac{2}{(1 + 0.2^2)\,n_{\mathrm{in}}}$。
:::

::: {.col .fig}
![](../img/mdl-gan-backbone.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现无归一化生成器（Implementing the Normalization-Free Generator）" layout="tight"}
[代码架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **$4\times 4$ 茎（stem）加 4 级双线性：** 把学到的 $4 \times 4 \times 128$ 常数张量和投影后的潜向量拼在一起，再经双线性重采样、$3 \times 3$ 卷积和泄漏 ReLU 上采样：

:::

::: {.col .fig}
@fig:ch16-gan-normfree-gen
:::
:::
:::

::: {.slide title="实现无归一化生成器（代码）（Implementing the Normalization-Free Generator (Code)）" layout="tight"}
[代码架构]{.kicker}

@dcgan-a-modern-minimal-backbone-1

:::

::: {.slide title="实现无归一化评论家（Implementing the Normalization-Free Critic）" layout="tight"}
[代码架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **彼此独立的批量行：** 用四级 $3 \times 3$ 卷积、泄漏 ReLU 和双线性下采样镜像 $G$，收到 $4 \times 4$ 的特征图 $\phi(x)$，不用批量归一化：

:::

::: {.col .fig}
@fig:ch16-gan-normfree-critic
:::
:::
:::

::: {.slide title="实现无归一化评论家（代码）（Implementing the Normalization-Free Critic (Code)）" layout="tight"}
[代码架构]{.kicker}

@-dcgan-a-modern-minimal-backbone-2

:::

::: {.slide title="有控制的三实验臂目标消融（A Controlled Three-Arm Objective Ablation）"}
[实验设计]{.kicker}

我们从同一组初始权重出发，把无归一化骨干训练三次（Adam $\beta_1 = 0$，$\beta_2 = 0.99$，$\text{lr} = 2 \times 10^{-4}$，批量大小 $64$，水平翻转，指数移动平均半衰期 $500$ 步），一次只改目标里的一项：

| 实验臂 | 评论家损失 $L(D)$ | 梯度惩罚 $\frac{\gamma}{2}(R_1 + R_2)$ | 训练步数 | 所检验的假设 |
| :--- | :--- | :--- | :--- | :--- |
| **`NS`** | 经典 logistic（`gan_loss_D`） | $\gamma = 0$（无） | $6{,}000$ | 没有批量归一化、也没有惩罚时，这个朴素骨干训得起来吗？ |
| **`NS + R1 + R2`** | 经典 logistic（`gan_loss_D`） | $\gamma = 10$ | $12{,}000$ | 零中心的惩罚 $R_1 + R_2$ 能否取代批量归一化？ |
| **`RpGAN + R1 + R2`** | 相对配对（`rpgan_loss_D`） | $\gamma = 10$ | $12{,}000$ | 成对排序能否优于受罚的经典对数损失？ |

@!dcgan-loss-a-b-on-one-backbone-2
:::

::: {.slide title="评论家陡度、成对准确率与排序权重（Critic Steepness, Pair Accuracy, and Rank Weights）" layout="tight"}
[训练动力学轨迹]{.kicker}

每 $250$ 步记下 $\mathbb{E}_x[\|\nabla_x D(x)\|^2]$、成对排序准确率 $\hat{P}(D(x) > D(x'))$，以及相对排序权重 $w_{\mathrm{Rp}} = \mathbb{E}[\sigma(D(x') - D(x))]$，就能解释无惩罚的那次运行为什么坍塌：

::: {.cols .vc}
::: {.col}
- **评论家陡度（$\mathbb{E}_x\|\nabla_x D\|^2$，左）：** 没有 $R_1 + R_2$ 时，评论家梯度范数爬高 $100\times$（$1\text{--}8$，两支受罚实验臂约为 $0.01$）。
- **准确率对排序权重（中与右）：** 三个评论家都能把 $> 90\%$ 的对排对，所以单看排序准确率发现不了坍塌。可无惩罚的评论家把 $w_{\mathrm{Rp}}$ 压到 $0.15$ 以下，受罚的评论家则保持很小的 logit 间隔（$w_{\mathrm{Rp}} \in [0.25, 0.40]$，中位差 $\approx 0.7$）。
:::

::: {.col}
@!dcgan-loss-a-b-on-one-backbone-4
:::
:::
:::

::: {.slide title="视觉比较：惩罚防止坍塌（Visual Comparison: Penalties Prevent Collapse）"}
[生成的精灵图网格]{.kicker}

在同一组 $64$ 个潜向量 `z_show` 上评估全部四个指数移动平均生成器：

@!dcgan-loss-a-b-on-one-backbone-3

- 没有批量归一化、也没有 $R_1 + R_2$ 时，无惩罚的 `NS` 实验臂完全坍塌成均匀的灰纹理，而两支受罚实验臂（`NS + R1 + R2` 与 `RpGAN + R1 + R2`）在干净的白底上生成清晰、多样的精灵图剪影。
:::

::: {.slide title="特征空间评估：FID 与 KID（Feature-Space Evaluation: FID and KID）" layout="tight"}
[定量质量指标]{.kicker}

为了定量比较生成器，我们用预训练特征提取器 $\phi(x) \in \mathbb{R}^d$ 嵌入真实图像和生成图像，并计算特征分布之间的闭式距离：

- **弗雷歇起始距离（FID；Heusel et al., 2017）：** 给真实特征和生成特征各拟合高斯 $\mathcal{N}(\mu_p, \Sigma_p)$ 与 $\mathcal{N}(\mu_q, \Sigma_q)$，并计算它们的平方 $W_2$ 距离：
  $$\mathrm{FID} = \|\mu_p - \mu_q\|^2 + \operatorname{tr}\!\Big(\Sigma_p + \Sigma_q - 2\big(\Sigma_p^{1/2}\Sigma_q\Sigma_p^{1/2}\big)^{1/2}\Big)$$
  只抓住前两阶矩；带正的 $O(1/n)$ 有限样本协方差偏差。
- **核起始距离（KID；Bińkowski et al., 2018）：** 用三次多项式核 $k(u, v) = (u^\top v / d + 1)^3$ 的无偏 $\widehat{\mathrm{MMD}}^2$（比较到三阶矩；在任意样本量 $n$ 下无偏）。
:::

::: {.slide title="特征空间评估：FID 与 KID（代码）（Feature-Space Evaluation: FID and KID (Code)）" layout="tight"}
[定量质量指标]{.kicker}

@dcgan-measuring-sample-quality

:::

::: {.slide title="保真度对覆盖：$k$ 近邻精确率与召回率（Fidelity vs. Coverage: k-NN Precision and Recall）" layout="tight"}
[$k$ 近邻支撑估计]{.kicker}

FID 或 KID 这样的单一距离把**保真度差**（不真实的伪影）和**覆盖差**（模式丢弃）混在一起。Kynkäänniemi et al.（2019）用特征空间里的 $K$ 近邻球（$K = 3$）把它们分开：

- 在每个真实特征 $\phi(x_i)$ 周围，画伸到它第 $K$ 近真实邻居的欧氏球 $B(\phi(x_i), r_i)$；在生成特征里类似地定义 $B(\phi(x'_j), r'_j)$：
  $$\mathrm{precision} = \frac{1}{n_q}\sum_{j=1}^{n_q}\mathbb{1}\!\left[\phi(x'_j) \in \bigcup_i B\big(\phi(x_i), r_i\big)\right]$$
  $$\mathrm{recall} = \frac{1}{n_p}\sum_{i=1}^{n_p}\mathbb{1}\!\left[\phi(x_i) \in \bigcup_j B\big(\phi(x'_j), r'_j\big)\right]$$
- 生成器坍塌成单一输出时，它的半径 $r'_j \to 0$，于是 **$\mathrm{recall} \to 0$**。
:::

::: {.slide title="保真度对覆盖：$k$ 近邻精确率与召回率（代码）（Fidelity vs. Coverage: k-NN Precision and Recall (Code)）" layout="tight"}
[$k$ 近邻支撑估计]{.kicker}

@dcgan-precision-and-recall

:::

::: {.slide title="对照真实对真实下限给各次运行打分（Scoring Runs Against a Real-vs.-Real Floor）" layout="tall-output"}
[给 4,059 张精灵图打分]{.kicker}

用我们 3 块 CIFAR-10 分类器 `FeatureCNN` 的 128 维特征（$64 \times 64$ 的精灵图经平均池化到 $32 \times 32$），我们把 $n = 4{,}059$ 个生成样本对着 $4{,}059$ 张留出精灵图打分，潜码抽了两批彼此独立的：

@!dcgan-scoring-the-two-runs

- **1. 真实对真实的下限：** 两批互不相交的真实集得分 $\mathrm{FD} \approx 0.18$（有限样本协方差偏差），$\widehat{\mathrm{MMD}}^2 \approx 0.000$，精确率/召回率为 $0.95$。
:::

::: {.slide title="对照真实对真实下限给各次运行打分（续）（Scoring Runs Against a Real-vs.-Real Floor (cont.)）"}
[给 4,059 张精灵图打分]{.kicker}

- **2. 坍塌对受罚实验臂：** 无惩罚的 `NS` 得分 $\mathrm{FD} \approx 64\text{--}72$，且 $\mathrm{recall} = 0.00$；加上 $R_1 + R_2$ 把 FD 降低十倍（$\sim 3.5\text{--}5.5$），并把精确率恢复到 $\sim 0.35\text{--}0.4$、召回率恢复到 $\sim 0.4$。
- **3. 特征网络的不变性：** 因为 $2 \times 2$ 池化进 $32 \times 32$ 的 `FeatureCNN` 把 DCGAN 的高频斑块抹平了，DCGAN 的 FD 最低（$\sim 2.0$），尽管它在 $64 \times 64$ 上看起来更斑驳。
:::

::: {.slide title="潜空间插值对逐像素交叉淡化（Latent Space Interpolation vs. Pixel Cross-Fades）"}
[检验流形光滑性]{.kicker}

为了检查 `RpGAN + R1 + R2` 学到的是光滑的图像流形（manifold），而不是记住离散模板，我们在 $64$ 对潜码之间线性插值，$z_t = (1 - t)z_0 + t z_1$（$t \in [0, 1]$），并把 $G(z_t)$ 和逐像素交叉淡化 $(1 - t)G(z_0) + t G(z_1)$ 比较：

::: {.cols .vc}
::: {.col}
- **流形上的过渡：** 中间的潜空间步保持生成器完整的 3 近邻特征精确率（$\sim 0.35\text{--}0.38$），形状和颜色平滑过渡，没有离散跳跃。
- **流形外的交叉淡化：** 逐像素混合产生重影的双重曝光，特征精确率掉到一半（$\sim 0.18\text{--}0.21$）。
:::

::: {.col .fig .big}
@!dcgan-latent-interpolation
:::
:::
:::

::: {.slide title="评论家过拟合与不泄漏的增广（Critic Overfitting and Non-Leaking Augmentation）"}
[小数据上的泛化隐患]{.kicker}

::: {.cols .vc}
::: {.col}
- **小数据集上的过拟合隐患：** 在 $R_1 + R_2$ 下，$36{,}538$ 张精灵图上的训练–留出评论家差距一直很小（$+0.02\text{--}0.05$），可更小的数据集需要数据增广，以免评论家记住训练集。
- **为什么只增广真实图像会泄漏：** 只对真实图像施加随机翻转 $T_\rho$，会把 $G$ 训向去匹配 $T_\rho p$（给严格朝左的精灵图生成朝右的副本）。
- **不泄漏的增广（ADA / DiffAugment）：** 在 $D$ 内部对真实图像和生成图像**都**施加可逆的 $T_\rho$（$\rho \neq \frac{1}{2}$），于是 $T_\rho q = T_\rho p \implies q = p$。
:::

::: {.col .fig .big}
@fig:ch16-gan-nonleaking-aug
:::
:::
:::

::: {.slide title="概念检查：卷积、指标与翻转（Concept Check: Convolutions, Metrics, and Flips）"}
[检查你的理解]{.kicker}

检验你对卷积生成对抗网络架构和评价指标的理解：

1. **$\gamma$ 的分辨率缩放：** 设 $64 \times 64$ 的图像 $x$ 被上采样到 $128 \times 128$，办法是把每个像素复制成一个 $2 \times 2$ 的块（$Ux$），而 $128 \times 128$ 的评论家 $D'(Ux) = D(x)$ 再把每个 $2 \times 2$ 的块平均回去。$\|\nabla D'(Ux)\|^2$ 和 $\|\nabla D(x)\|^2$ 怎样比较，$\gamma'$ 必须怎样随分辨率 $r$ 缩放，惩罚才保持不变？
2. **从精确率和召回率诊断失败模式：** 生成器 A 得到 $(\text{precision}, \text{recall}) = (0.78, 0.01)$，生成器 B 得到 $(\text{precision}, \text{recall}) = (0.12, 0.68)$。每个生成器表现出哪种失败模式？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 因为 $x$ 的每个像素被拆到 $Ux$ 的 $4$ 个像素上、权重各为 $\frac{1}{4}$，有 $\|\nabla D'(Ux)\|^2 = 4 \cdot \frac{1}{16}\|\nabla D(x)\|^2$ $= \mathbf{\frac{1}{4}\|\nabla D(x)\|^2}$。分辨率加倍时要让惩罚保持不变，权重必须变成四倍：**$\gamma' = 4\gamma \propto r^2$**。
2. **生成器 A** 精确率高、召回率接近零：它遭受**模式坍塌**（只从一种或少数几种模式发出真实样本）。**生成器 B** 精确率低、召回率高：它宽泛地盖住数据支撑，但产出许多**低保真 / 有噪声的离群图像**。
:::
:::

::: {.slide title="概念检查：卷积、指标与翻转（续）（Concept Check: Convolutions, Metrics, and Flips (cont.)）"}
[检查你的理解]{.kicker}

3. **会泄漏的水平翻转：** 设真实精灵图里有比例 $\alpha$ 朝左、且没有朝右的对应物，其余精灵图都镜像对称。若训练时只以概率 $\frac{1}{2}$ 翻转真实图像，最优生成器的样本里朝右的比例是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

3. 生成器去匹配翻转对称化后的分布 $T_{1/2}p$，其中不对称的朝左质量 $\alpha$ 有一半被翻成朝右——所以生成样本里有比例 **$\alpha / 2$** 会朝右。
:::
:::

::: {.slide title="小结：卷积生成对抗网络与图像评估（Summary: Convolutional GANs and Image Evaluation）"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **从 DCGAN 的经验法则到 R3GAN：** 双线性重采样加 $3 \times 3$ 卷积消除转置卷积的棋盘格，拿掉批量归一化则让批量行彼此独立，从而得到精确的逐样本 $R_1 + R_2$ 梯度惩罚。
- **指数移动平均的权重平均：** 抹平旋转的极小极大轨道（$\bar{\theta} \leftarrow \beta\bar{\theta} + (1-\beta)\theta$）；批量归一化存在时，需要 $100$ 次新的 `train()` 前向来重校准它的缓冲。
- **互补的特征指标：** 用真实对真实的 $+O(1/n)$ 下限校准 **FID**，用 **KID** 做无偏的有限 $n$ 比较，并报告 **$K$ 近邻精确率与召回率**，把保真度和模式覆盖分开。
:::

::: {.col .fig}
@fig:ch16-gan-eval-summary
:::
:::
:::
