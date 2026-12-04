```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 高效卷积网络（Efficient Convnets）
:label:`sec_efficient_cnns`

我们此前研究的架构（architecture），都是为了用数据中心 GPU 去登上学术准确率（accuracy）排行榜而设计的。可是到了真实的部署（deployment），大量卷积网络（convolutional network）跑在智能手机、智能相机、自动驾驶车辆和嵌入式板上，延迟（latency）、内存占用（memory footprint）和耗电都是硬预算：模型（model）一旦撑破预算，就根本无法交付，基准（benchmark）准确率再高也没有用。设想一部手机要实时（real time）地对相机里的每一帧（frame）做分类（classification）。VGG-16 处理单张 $224 \times 224$ 的帧就要 153 亿次乘加（multiply-accumulate, MAC），按每秒 30 帧算，就是每秒 4600 亿次乘加；与此同时，它的 1.38 亿个单精度（single-precision）参数（parameter）要占 550 MB 内存，和设备上的其他应用挤在一起。怎样才能把一个卷积网络的代价缩小一个数量级（order of magnitude），这又要在准确率上做怎样的权衡（tradeoff）？

本节探讨高效卷积网络（efficient convnet）设计背后的三个主要想法。*分解*（factorization）把每一次稠密卷积（dense convolution）拆成一个轻量的、逐通道的空间滤波器（filter），再配上一个 $1 \times 1$ 的通道（channel）混合器。*缩放与搜索*（scaling and search）先固定一个强的构建块（building block），再系统地优化各阶段（stage）的深度（depth）、宽度（width）和输入分辨率（resolution）。*结构重参数化*（structural re-parameterization）训练一个多分支（multi-branch）架构，让优化变得容易，再把这些分支在代数上合并成单独一个快速卷积，供部署使用。沿途我们直接从准确率和墙钟时间（wall-clock time）两方面衡量分解，并得出一个清醒的教训：理论上的乘加次数很少能讲完速度的全部故事；分解是否胜过单纯把稠密模型收窄（narrow），强烈取决于任务的规模。

```{.python .input #efficient-convnets-imports}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #efficient-convnets-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #efficient-convnets-imports}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #efficient-convnets-imports}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #efficient-convnets-1}
%%tab mxnet
import mxnet as mx
import time
```

```{.python .input #efficient-convnets-1}
%%tab pytorch, tensorflow, jax
import time
```

## 深度可分离网络（Depthwise-Separable Networks）

稠密的空间卷积占去一个卷积网络绝大部分的算术量，因此走向高效最直接的路，就是分解卷积层（convolutional layer）本身。

### 深度可分离卷积（Depthwise-Separable Convolutions）
:label:`sec_depthwise_separable`

标准的稠密卷积按 $c_\textrm{i} c_\textrm{o}$ 缩放，因为每一个输出通道都通过自己的空间滤波器读取每一个输入通道。在 :numref:`subsec_resnext` 里，ResNeXt 的分组卷积（grouped convolution）打破了这种全对全（all-to-all）的耦合：把通道划分成 $g$ 个互不相交的组（group），每个输出组只能读取与它对应的输入组，权重（weight）和乘加因此都除以 $g$。如 :numref:`fig_conv_groups` 所示，分组把稠密的通道连接矩阵变成块对角（block-diagonal）的图案。

![每个输出通道所读取的输入通道，输入、输出各 8 个通道。每个带阴影的格子是一个 $k_\textrm{h}\times k_\textrm{w}$ 的卷积核（kernel）；$g$ 个组只保留其中的 $1/g$。](../img/conv-groups.svg)
:label:`fig_conv_groups`

现在把分组推到尽头：$g = c_\textrm{i} = c_\textrm{o}$，于是每一组只含一个通道。这种*逐通道卷积*（depthwise convolution）对每个输入通道独立地施加一个 $k\times k$ 的空间滤波器，跨通道混合为零，因此恰好与一乘一卷积（1×1 convolution）互补。后者便是 :numref:`subsec_1x1` 里的 $1\times 1$ 卷积：它在每个像素（pixel）上混合全部通道，空间相互作用为零。把逐通道的 $k\times k$ 卷积和*逐点卷积*（pointwise convolution），也就是 $1\times 1$ 卷积，串在一起，就用两个便宜的步骤同时恢复空间滤波和通道混合，得到*深度可分离卷积*（depthwise-separable convolution）:cite:`chollet2017xception,howard2017mobilenet`。:numref:`fig_conv_depthwise` 把这种两阶段分解和它所替换的稠密卷积放在一起对照。

![三个输入通道、三个输出通道，$3\times 3$ 卷积核。上：稠密卷积，每个输出通道都通过属于自己的一叠卷积核读取每一个输入通道。下：逐通道卷积对每个通道分开滤波，而且对全部输出通道只做这一次；逐点卷积再用每个输出通道各自的一叠 $1\times 1$ 卷积核来混合通道。](../img/arch-conv-depthwise.svg)
:label:`fig_conv_depthwise`

我们来把这份节省量化。对 $h\times w$ 的输出和 $k\times k$ 的卷积核，稠密卷积需要 $hw\cdot c_\textrm{i} c_\textrm{o} k^2$ 次乘加，深度可分离的这一对则需要 $hw\cdot c_\textrm{i} k^2$ 次做空间滤波，外加 $hw\cdot c_\textrm{i} c_\textrm{o}$ 次做逐点混合。二者之比是

$$
\frac{h w \cdot c_\textrm{i} k^2 + h w \cdot c_\textrm{i} c_\textrm{o}}{h w \cdot c_\textrm{i} c_\textrm{o} k^2}
= \frac{1}{c_\textrm{o}} + \frac{1}{k^2},
$$
:eqlabel:`eq_depthwise_sep_ratio`

参数个数的比值也完全相同。在 :numref:`fig_conv_depthwise` 里（$c_\textrm{i} = c_\textrm{o} = k = 3$），稠密层用 $3 \cdot 27 = 81$ 个权重，可分离的这一对只用 $27 + 9 = 36$ 个（比值 $1/3 + 1/9 = 4/9$）。再增加一个输出通道，稠密层要新加 27 个权重，可分离层只加 3 个。一旦 $c_\textrm{o}$ 很大且 $k = 3$，比值就趋近 $1/9$：权重和算术量都将近降为原来的九分之一。

当然，这些节省不是白来的——它们来自有效滤波器张量（tensor）上的一个结构约束。可分离的这一对先对输入通道 $c$ 施加单独一个空间滤波器 $\mathbf{D}_c$，再用标量（scalar）的逐点权重 $P_{o,c}$ 把这些滤波后的图线性组合起来，因此它等价于一次稠密卷积，只是其卷积核被强制写成因式形式 $\mathbf{K}_{o,c} = P_{o,c}\,\mathbf{D}_c$。每个输出通道在输入通道 $c$ 上必须共享同一个空间滤波器（最多差一个标量倍数），而稠密卷积可以为每一个 $(o, c)$ 对学到任意的、彼此独立的 $k\times k$ 滤波器。高效网络接受这种秩 1（rank-1）限制，把省下来的预算再投进更深或更宽的阶段。

我们在代码里核验这个参数比。取一个不带偏置（bias）的 $3\times 3$ 层，把 128 个通道映射到 128 个通道。:eqref:`eq_depthwise_sep_ratio` 预言的缩减倍数是 $(1/128 + 1/9)^{-1} \approx 8.4$。

:begin_tab:`tensorflow`
Keras 的层接受通道在后（channels-last）的输入，因此下面的 `X` 形状（shape）为 $(1, 32, 32, c_\textrm{i})$。
:end_tab:

:begin_tab:`jax`
Flax 的层接受通道在后的输入，因此下面的 `X` 形状为 $(1, 32, 32, c_\textrm{i})$。
:end_tab:

```{.python .input #channels-grouped-depthwise-and-depthwise-separable-convolutions}
%%tab mxnet
c_i, c_o, k = 128, 128, 3
X = d2l.normal(0, 1, (1, c_i, 32, 32))
dense = nn.Conv2D(c_o, kernel_size=k, padding=1, use_bias=False)
depthwise = nn.Conv2D(c_i, kernel_size=k, padding=1, groups=c_i,
                      use_bias=False)
pointwise = nn.Conv2D(c_o, kernel_size=1, use_bias=False)
for layer in (dense, depthwise, pointwise):
    layer.initialize()
assert dense(X).shape == pointwise(depthwise(X)).shape
p_dense = dense.weight.data().size
p_sep = depthwise.weight.data().size + pointwise.weight.data().size
p_dense, p_sep, p_dense / p_sep
```

```{.python .input #channels-grouped-depthwise-and-depthwise-separable-convolutions}
%%tab pytorch
c_i, c_o, k = 128, 128, 3
X = d2l.normal(0, 1, (1, c_i, 32, 32))
dense = nn.LazyConv2d(c_o, kernel_size=k, padding=1, bias=False)
depthwise = nn.LazyConv2d(c_i, kernel_size=k, padding=1, groups=c_i,
                          bias=False)
pointwise = nn.LazyConv2d(c_o, kernel_size=1, bias=False)
assert dense(X).shape == pointwise(depthwise(X)).shape
p_dense = dense.weight.numel()
p_sep = depthwise.weight.numel() + pointwise.weight.numel()
p_dense, p_sep, p_dense / p_sep
```

```{.python .input #channels-grouped-depthwise-and-depthwise-separable-convolutions}
%%tab tensorflow
c_i, c_o, k = 128, 128, 3
X = d2l.normal((1, 32, 32, c_i), 0, 1)
dense = tf.keras.layers.Conv2D(c_o, kernel_size=k, padding='same',
                               use_bias=False)
depthwise = tf.keras.layers.DepthwiseConv2D(kernel_size=k, padding='same',
                                            use_bias=False)
pointwise = tf.keras.layers.Conv2D(c_o, kernel_size=1, use_bias=False)
assert dense(X).shape == pointwise(depthwise(X)).shape
p_dense = dense.count_params()
p_sep = depthwise.count_params() + pointwise.count_params()
p_dense, p_sep, p_dense / p_sep
```

```{.python .input #channels-grouped-depthwise-and-depthwise-separable-convolutions}
%%tab jax
c_i, c_o, k = 128, 128, 3
X = jax.random.normal(d2l.get_key(), (1, 32, 32, c_i))
dense = nnx.Conv(c_i, c_o, kernel_size=(k, k), padding='SAME',
                 use_bias=False, rngs=nnx.Rngs(d2l.get_key()))
depthwise = nnx.Conv(c_i, c_i, kernel_size=(k, k), padding='SAME',
                     feature_group_count=c_i, use_bias=False,
                     rngs=nnx.Rngs(d2l.get_key()))
pointwise = nnx.Conv(c_i, c_o, kernel_size=(1, 1), use_bias=False,
                     rngs=nnx.Rngs(d2l.get_key()))
assert dense(X).shape == pointwise(depthwise(X)).shape
p_dense = dense.kernel[...].size
p_sep = depthwise.kernel[...].size + pointwise.kernel[...].size
p_dense, p_sep, p_dense / p_sep
```

稠密层用 147,456 个权重，可分离的这一对只用 17,536 个——恰好是 $8.4\times$ 的削减。

:begin_tab:`mxnet`
在 Gluon 里，`groups=c_i` 把 `nn.Conv2D` 变成逐通道卷积。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 里，`groups=c_i` 把 `nn.Conv2d` 变成逐通道卷积；任何一个能同时整除两个通道数的 `groups`，给出的都是分组卷积。
:end_tab:

:begin_tab:`tensorflow`
Keras 另有一个 `DepthwiseConv2D` 层；分组卷积使用 `Conv2D` 的 `groups` 参数。
:end_tab:

:begin_tab:`jax`
在 Flax 里，`feature_group_count=c_i` 把 `nnx.Conv` 变成逐通道卷积；它就是组数 $g$。
:end_tab:

### MobileNet

*MobileNet* :cite:`howard2017mobilenet` 把深度可分离卷积扩展成一条完整的、移动级的骨干（backbone）。单独一次稠密的茎（stem）卷积之后，每一层都用 :numref:`fig_dws_block` 里的块：逐通道 $3 \times 3$ 卷积后面接逐点 $1 \times 1$ 卷积，每一次卷积都配上批量归一化（batch normalization, BatchNorm）和修正线性单元（rectified linear unit, ReLU）。空间下采样（downsampling）直接交给步幅（stride）为 2 的逐通道卷积（这样就不必另设池化（pooling）层），模型末尾则是 NiN 的全局平均池化（global average pooling）和单独一个线性层（linear layer）（:numref:`sec_nin`）。在 ImageNet 上的回报很醒目：MobileNet 的 top-1 准确率（top-1 accuracy）为 70.6%，与 VGG-16 的 71.5% 相差不到一个百分点，却只用 5.7 亿次乘加和 420 万个参数——算术量少 $27\times$，参数少 $33\times$。

![从 $c_\textrm{i}$ 个通道到 $c_\textrm{o}$ 个通道的深度可分离块。逐通道 $3 \times 3$ 卷积对每个输入通道分开滤波；逐点 $1 \times 1$ 卷积在每个位置上混合通道；每一次卷积之后都接批量归一化和 ReLU。](../img/arch-dws-block.svg)
:label:`fig_dws_block`

### 倒置瓶颈（The Inverted Bottleneck）

回想经典的 ResNet 或 ResNeXt 瓶颈（bottleneck）（:numref:`subsec_resnext`）：它在空间滤波器*之前*先*压缩*通道。一个 $1 \times 1$ 层把很宽的表示挤进一个窄的子空间（subspace），好让昂贵的稠密 $3 \times 3$ 卷积仍然负担得起，第二个 $1 \times 1$ 层再扩回去。可是当这个 $3 \times 3$ 层是*逐通道*的，这套逻辑就完全反过来。逐通道卷积即使作用在很宽的特征图（feature map）上也不贵；而且它每个通道只学一个空间滤波器，跑在高宽度上反而更有好处。

*MobileNetV2* :cite:`sandler2018mobilenetv2` 因此把瓶颈*倒置*过来，得到*倒置瓶颈*（inverted bottleneck）。残差通路（residual highway）保持很窄（比如说 24 个通道）；块的内部，一次 $1 \times 1$ 扩张（expansion）把它提升六倍，达到 144 个通道，逐通道 $3 \times 3$ 卷积在这个扩开的空间里滤波，再由一个线性的 $1 \times 1$ 投影（projection）压回 24 个通道。关键在于，最后这次投影省掉 ReLU：在非常细的瓶颈上施加 ReLU，会把负坐标清零，永久丢掉后面的层无法恢复的信息。:numref:`fig_inverted_bottleneck` 把标准瓶颈和倒置瓶颈并排放在一起。

![ResNet 瓶颈块（左）与 MobileNetV2 倒置瓶颈（右）；输入在下方。瓶颈把 256 个通道收窄到 64，以便做稠密的 $3 \times 3$ 卷积，然后再把它们加宽。倒置瓶颈把 24 个通道加宽到 144，以便做逐通道 $3 \times 3$ 卷积，后者每个通道学一个滤波器，再投影回 24，而且不经过 ReLU；残差连接（residual connection）接在细的两端。](../img/arch-inverted-bottleneck.svg)
:label:`fig_inverted_bottleneck`

因为残差捷径（residual shortcut）连接的是细的两端，而不是宽的内部，块与块之间留在内存里的只有紧凑的张量——这在移动处理器上是一大收获：那里激活（activation）所占的内存，往往比存放权重的闪存（flash storage）更紧。我们在 ConvNeXt（:numref:`sec_convnext`）里会再次遇到完全相同的倒置瓶颈几何，只是把一个更大的 $7 \times 7$ 逐通道卷积核挪到了最前面。

### 一个迷你 MobileNet（A Mini-MobileNet）

为了在 Fashion-MNIST 上亲手检验深度可分离分解，我们用 :numref:`fig_dws_block` 那个干净的块搭一个紧凑的、MobileNetV1 风格的网络，好让分解本身留在最显眼的位置。因为每一次卷积后面都跟着批量归一化，所有卷积都不带偏置，所有卷积权重和线性权重都用 He 初始化（He initialization）（:numref:`sec_numerical_stability`）。

```{.python .input #efficient-convnets-a-mini-mobilenet-1}
%%tab mxnet
def dws_block(in_channels, out_channels, strides=1):
    """Depthwise 3x3 and pointwise 1x1 convolutions, each with BN and ReLU."""
    blk = nn.HybridSequential()
    blk.add(nn.Conv2D(in_channels, kernel_size=3, strides=strides, padding=1,
                      groups=in_channels, use_bias=False),
            nn.BatchNorm(), nn.Activation('relu'),
            nn.Conv2D(out_channels, kernel_size=1, use_bias=False),
            nn.BatchNorm(), nn.Activation('relu'))
    return blk

he_init = init.MSRAPrelu('in', 0)  # Normal with variance 2/n_in
```

```{.python .input #efficient-convnets-a-mini-mobilenet-1}
%%tab pytorch
def dws_block(in_channels, out_channels, stride=1):
    """Depthwise 3x3 and pointwise 1x1 convolutions, each with BN and ReLU."""
    return nn.Sequential(
        nn.Conv2d(in_channels, in_channels, kernel_size=3, stride=stride,
                  padding=1, groups=in_channels, bias=False),
        nn.BatchNorm2d(in_channels), nn.ReLU(),
        nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
        nn.BatchNorm2d(out_channels), nn.ReLU())

def he_init(module):
    """Normal weights with variance 2/n_in and zero biases."""
    if isinstance(module, (nn.Conv2d, nn.Linear)):
        nn.init.kaiming_normal_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
```

```{.python .input #efficient-convnets-a-mini-mobilenet-1}
%%tab tensorflow
def he_init():
    """Normal weights with variance 2/n_in; one instance per layer."""
    return tf.keras.initializers.VarianceScaling(2.0, 'fan_in',
                                                 'untruncated_normal')

def dws_block(out_channels, strides=1):
    """Depthwise 3x3 and pointwise 1x1 convolutions, each with BN and ReLU."""
    return tf.keras.Sequential([
        tf.keras.layers.ZeroPadding2D(1),  # Pad 1 on every side
        tf.keras.layers.DepthwiseConv2D(  # Each unit sees n_in = 3 x 3 inputs
            3, strides, use_bias=False,
            depthwise_initializer=tf.keras.initializers.RandomNormal(
                stddev=math.sqrt(2 / 9))),
        tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
        tf.keras.layers.ReLU(),
        tf.keras.layers.Conv2D(out_channels, 1, use_bias=False,
                               kernel_initializer=he_init()),
        tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
        tf.keras.layers.ReLU()])
```

```{.python .input #efficient-convnets-a-mini-mobilenet-1}
%%tab jax
he_init = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')

def global_avg_pool(X):  # Average over height and width (NHWC)
    return X.mean(axis=(1, 2))

class DWSBlock(nnx.Module):
    """Depthwise 3x3 and pointwise 1x1 convolutions, each with BN and ReLU."""
    def __init__(self, in_channels, out_channels, strides=1, *, rngs):
        self.depthwise = nnx.Conv(
            in_channels, in_channels, (3, 3), strides=strides,
            padding=1, feature_group_count=in_channels, use_bias=False,
            kernel_init=he_init, rngs=rngs)
        self.bn1 = nnx.BatchNorm(in_channels, momentum=0.9,
                                 use_fast_variance=False, rngs=rngs)
        self.pointwise = nnx.Conv(in_channels, out_channels, (1, 1),
                                  use_bias=False, kernel_init=he_init,
                                  rngs=rngs)
        self.bn2 = nnx.BatchNorm(out_channels, momentum=0.9,
                                 use_fast_variance=False, rngs=rngs)

    def __call__(self, X):
        X = nnx.relu(self.bn1(self.depthwise(X)))
        return nnx.relu(self.bn2(self.pointwise(X)))
```

和 VGG（:numref:`sec_vgg`）一样，这个架构被干净地指定为一列 `(out_channels, stride)` 对。步幅为 2 的 $3 \times 3$ 茎把单通道输入提升到 32 个通道，分辨率减半；随后七个深度可分离块把通道数加倍，并把空间分辨率减半三次；全局平均池化再加上一个线性头（head），给出十个类别（class）的 logit。

这里我们还把优化器（optimizer）升级为动量（momentum）0.9 的随机梯度下降（stochastic gradient descent, SGD）。它累加过去梯度（gradient）的指数加权移动平均（exponentially weighted moving average），因此在同一个学习率（learning rate）下，有效步长最多可以达到普通 SGD 一步的十倍（:numref:`sec_momentum`）。因为优化器变了，不要把这里的原始准确率直接拿去和 :numref:`sec_resnet` 里普通 SGD 的 ResNet-18 运行比较。和先前一样，学习率沿着半余弦（half-cosine），在 `num_steps` 个训练步上平滑地退火（anneal）到零（:numref:`sec_alexnet`）（10 轮（epoch）共 4,690 个小批量（minibatch）），这里用的是各框架（framework）自带的余弦调度器（cosine scheduler），并且没有预热（warmup）。

```{.python .input #efficient-convnets-a-mini-mobilenet-2}
%%tab mxnet
class MiniMobileNet(d2l.Classifier):
    def __init__(self, arch=((64, 1), (128, 2), (128, 1), (256, 2), (256, 1),
                             (512, 2), (512, 1)),
                 lr=0.05, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.HybridSequential()
        self.net.add(nn.Conv2D(32, kernel_size=3, strides=2, padding=1,
                               use_bias=False),
                     nn.BatchNorm(), nn.Activation('relu'))
        c = 32
        for c_out, strides in arch:
            self.net.add(dws_block(c, c_out, strides))
            c = c_out
        self.net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
        self.net.initialize(he_init)
        self.net.hybridize()

    def configure_optimizers(self):
        schedule = mx.lr_scheduler.CosineScheduler(self.num_steps, self.lr)
        return gluon.Trainer(self.collect_params(), 'sgd', {
            'learning_rate': self.lr, 'momentum': 0.9,
            'lr_scheduler': schedule})
```

```{.python .input #efficient-convnets-a-mini-mobilenet-2}
%%tab pytorch
class MiniMobileNet(d2l.Classifier):
    def __init__(self, arch=((64, 1), (128, 2), (128, 1), (256, 2), (256, 1),
                             (512, 2), (512, 1)),
                 lr=0.05, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        layers = [nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1,
                            bias=False),
                  nn.BatchNorm2d(32), nn.ReLU()]
        c = 32
        for c_out, stride in arch:
            layers.append(dws_block(c, c_out, stride))
            c = c_out
        layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                   nn.Linear(c, num_classes)]
        self.net = nn.Sequential(*layers)
        self.net.apply(he_init)

    def configure_optimizers(self):
        optim = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=0.9)
        return optim, torch.optim.lr_scheduler.CosineAnnealingLR(
            optim, self.num_steps)  # Stepped after every minibatch
```

```{.python .input #efficient-convnets-a-mini-mobilenet-2}
%%tab tensorflow
class MiniMobileNet(d2l.Classifier):
    def __init__(self, arch=((64, 1), (128, 2), (128, 1), (256, 2), (256, 1),
                             (512, 2), (512, 1)),
                 lr=0.05, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = tf.keras.Sequential([
            tf.keras.layers.ZeroPadding2D(1),
            tf.keras.layers.Conv2D(32, 3, 2, use_bias=False,
                                   kernel_initializer=he_init()),
            tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
            tf.keras.layers.ReLU()])
        for c_out, strides in arch:
            self.net.add(dws_block(c_out, strides))
        self.net.add(tf.keras.layers.GlobalAvgPool2D())
        self.net.add(tf.keras.layers.Dense(num_classes,
                                           kernel_initializer=he_init()))

    def configure_optimizers(self):
        schedule = tf.keras.optimizers.schedules.CosineDecay(self.lr,
                                                             self.num_steps)
        return tf.keras.optimizers.SGD(schedule, momentum=0.9)
```

```{.python .input #efficient-convnets-a-mini-mobilenet-2}
%%tab jax
class MiniMobileNet(d2l.Classifier):
    def __init__(self, arch=((64, 1), (128, 2), (128, 1), (256, 2),
                             (256, 1), (512, 2), (512, 1)),
                 lr=0.05, num_steps=4690, num_classes=10, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        layers = [nnx.Conv(1, 32, (3, 3), strides=2, padding=1,
                           use_bias=False, kernel_init=he_init, rngs=rngs),
                  nnx.BatchNorm(32, momentum=0.9, use_fast_variance=False,
                                rngs=rngs),
                  nnx.relu]
        c = 32
        for c_out, strides in arch:
            layers.append(DWSBlock(c, c_out, strides, rngs=rngs))
            c = c_out
        layers += [global_avg_pool,
                   nnx.Linear(c, num_classes, kernel_init=he_init,
                              rngs=rngs)]
        self.net = nnx.Sequential(*layers)

    def configure_optimizers(self):
        schedule = optax.cosine_decay_schedule(self.lr, self.num_steps)
        return optax.sgd(schedule, momentum=0.9)
```

我们来数一数 `MiniMobileNet` 的可训练参数，并与一个稠密的对照物比较；把 `num_params` 存进 `d2l`，供后面几节复用。

```{.python .input #efficient-convnets-a-mini-mobilenet-3}
%%tab mxnet
def num_params(model):  #@save
    """The number of trainable parameters."""
    return sum(p.data().size for p in model.collect_params().values()
               if p.grad_req != 'null')

model = MiniMobileNet()
assert model(mnp.zeros((1, 1, 96, 96))).shape == (1, 10)
num_params(model)
```

```{.python .input #efficient-convnets-a-mini-mobilenet-3}
%%tab pytorch
def num_params(model):  #@save
    """The number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

model = MiniMobileNet()
assert model(torch.zeros(1, 1, 96, 96)).shape == (1, 10)
num_params(model)
```

```{.python .input #efficient-convnets-a-mini-mobilenet-3}
%%tab tensorflow
def num_params(model):  #@save
    """The number of trainable parameters."""
    return sum(int(tf.size(w)) for w in model.trainable_variables)

model = MiniMobileNet()
assert model(tf.zeros((1, 96, 96, 1))).shape == (1, 10)
num_params(model)
```

```{.python .input #efficient-convnets-a-mini-mobilenet-3}
%%tab jax
def num_params(model):  #@save
    """The number of trainable parameters."""
    return sum(p.size for _, p in nnx.state(model, nnx.Param).flat_state())

model = MiniMobileNet()
assert model(jnp.zeros((1, 96, 96, 1))).shape == (1, 10)
num_params(model)
```

`MiniMobileNet` 含有 542,474 个可训练参数。若把每个可分离块换成同样宽度之间的普通稠密 $3 \times 3$ 卷积，仅仅这七个块就要
$9 \sum_l c_{\textrm{i},l}\, c_{\textrm{o},l} = 4{,}663{,}296$ 个权重——是我们这些可分离层 530,528 个权重的 $8.8\times$，并随着通道宽度达到 512 而趋近渐近的 $9\times$ 上限。

### 算术量、准确率与时间（Arithmetic, Accuracy, and Time）

分解在准确率上让出多少，又在墙钟时间上真正换回多少速度？为了弄清这一点，我们先搭建 `VGGSmall`，一个稠密的 VGG 式网络（:numref:`sec_vgg`），并把它的*参数量*对齐到 `MiniMobileNet`。因为每个稠密 $3 \times 3$ 层所用的权重，大约是一个可分离块的九倍，要对齐参数预算，`VGGSmall` 的通道最多只能到 128，而 `MiniMobileNet` 能到 512。两个模型共用批量归一化、He 初始化、全局平均池化头，以及完全相同的训练方案（training schedule）。要记住：把参数对齐，会让层的类型和通道宽度一起变化。

```{.python .input #efficient-convnets-training-and-comparison-1}
%%tab mxnet
class VGGSmall(d2l.Classifier):
    """A dense VGG-style network with the same parameter budget."""
    def __init__(self, arch=((2, 32), (2, 64), (2, 128), (2, 128)),
                 lr=0.05, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.HybridSequential()
        for num_convs, c_out in arch:
            for _ in range(num_convs):
                self.net.add(nn.Conv2D(c_out, kernel_size=3, padding=1,
                                       use_bias=False),
                             nn.BatchNorm(), nn.Activation('relu'))
            self.net.add(nn.MaxPool2D(2))
        self.net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
        self.net.initialize(he_init)
        self.net.hybridize()

    def configure_optimizers(self):
        schedule = mx.lr_scheduler.CosineScheduler(self.num_steps, self.lr)
        return gluon.Trainer(self.collect_params(), 'sgd', {
            'learning_rate': self.lr, 'momentum': 0.9,
            'lr_scheduler': schedule})
```

```{.python .input #efficient-convnets-training-and-comparison-1}
%%tab pytorch
class VGGSmall(d2l.Classifier):
    """A dense VGG-style network with the same parameter budget."""
    def __init__(self, arch=((2, 32), (2, 64), (2, 128), (2, 128)),
                 lr=0.05, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        layers, c = [], 1
        for num_convs, c_out in arch:
            for _ in range(num_convs):
                layers += [nn.Conv2d(c, c_out, kernel_size=3, padding=1,
                                     bias=False),
                           nn.BatchNorm2d(c_out), nn.ReLU()]
                c = c_out
            layers.append(nn.MaxPool2d(2))
        layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                   nn.Linear(c, num_classes)]
        self.net = nn.Sequential(*layers)
        self.net.apply(he_init)

    def configure_optimizers(self):
        optim = torch.optim.SGD(self.parameters(), lr=self.lr, momentum=0.9)
        return optim, torch.optim.lr_scheduler.CosineAnnealingLR(
            optim, self.num_steps)  # Stepped after every minibatch
```

```{.python .input #efficient-convnets-training-and-comparison-1}
%%tab tensorflow
class VGGSmall(d2l.Classifier):
    """A dense VGG-style network with the same parameter budget."""
    def __init__(self, arch=((2, 32), (2, 64), (2, 128), (2, 128)),
                 lr=0.05, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = tf.keras.Sequential()
        for num_convs, c_out in arch:
            for _ in range(num_convs):
                self.net.add(tf.keras.layers.Conv2D(
                    c_out, 3, padding='same', use_bias=False,
                    kernel_initializer=he_init()))
                self.net.add(tf.keras.layers.BatchNormalization(
                    momentum=0.9, epsilon=1e-5))
                self.net.add(tf.keras.layers.ReLU())
            self.net.add(tf.keras.layers.MaxPool2D(2))
        self.net.add(tf.keras.layers.GlobalAvgPool2D())
        self.net.add(tf.keras.layers.Dense(num_classes,
                                           kernel_initializer=he_init()))

    def configure_optimizers(self):
        schedule = tf.keras.optimizers.schedules.CosineDecay(self.lr,
                                                             self.num_steps)
        return tf.keras.optimizers.SGD(schedule, momentum=0.9)
```

```{.python .input #efficient-convnets-training-and-comparison-1}
%%tab jax
class VGGSmall(d2l.Classifier):
    """A dense VGG-style network with the same parameter budget."""
    def __init__(self, arch=((2, 32), (2, 64), (2, 128), (2, 128)),
                 lr=0.05, num_steps=4690, num_classes=10, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        layers, c = [], 1
        for num_convs, c_out in arch:
            for _ in range(num_convs):
                layers += [nnx.Conv(c, c_out, (3, 3), padding='same',
                                    use_bias=False, kernel_init=he_init,
                                    rngs=rngs),
                           nnx.BatchNorm(c_out, momentum=0.9,
                                         use_fast_variance=False, rngs=rngs),
                           nnx.relu]
                c = c_out
            layers.append(max_pool)
        layers += [global_avg_pool,
                   nnx.Linear(c, num_classes, kernel_init=he_init,
                              rngs=rngs)]
        self.net = nnx.Sequential(*layers)

    def configure_optimizers(self):
        schedule = optax.cosine_decay_schedule(self.lr, self.num_steps)
        return optax.sgd(schedule, momentum=0.9)

def max_pool(X):  # 2x2 windows, stride 2
    return nnx.max_pool(X, (2, 2), (2, 2))
```

开始训练之前，我们先精确盘点 $96 \times 96$ 输入上的乘加次数。在「same」填充（padding）和步幅 $s$ 下，$h \times h$ 的输入映射到边长 $\lceil h/s \rceil$；组数为 $g$ 的 $k \times k$ 分组卷积，每个输出元素花费 $k^2 c_\textrm{i} / g$ 次乘加。

```{.python .input #efficient-convnets-arithmetic-accuracy-and-time-1}
def conv_macs(h, c_in, c_out, k=3, stride=1, groups=1):
    """Output side and multiply-adds of a k x k convolution, 'same' padding."""
    h = -(-h // stride)  # ceil(h / stride)
    return h, h * h * k * k * c_in * c_out // groups

def mobilenet_macs(arch, h=96, num_classes=10):
    h, total = conv_macs(h, 1, 32, stride=2)  # The stem
    c = 32
    for c_out, stride in arch:
        h, depthwise = conv_macs(h, c, c, stride=stride, groups=c)
        h, pointwise = conv_macs(h, c, c_out, k=1)
        total, c = total + depthwise + pointwise, c_out
    return total + c * num_classes

def vgg_macs(arch, h=96, num_classes=10):
    total, c = 0, 1
    for num_convs, c_out in arch:
        for _ in range(num_convs):
            h, macs = conv_macs(h, c, c_out)
            total, c = total + macs, c_out
        h //= 2  # 2 x 2 max-pooling
    return total + c * num_classes

narrow = ((2, 11), (2, 23), (2, 46), (2, 46))  # VGGSmall's widths / 2.8
macs = {'Mini-MobileNet': mobilenet_macs(MiniMobileNet().arch),
        'VGG-style': vgg_macs(VGGSmall().arch),
        'VGG-style, narrow': vgg_macs(narrow)}
macs, macs['VGG-style'] / macs['Mini-MobileNet']
```

尽管参数量已经对齐，`VGGSmall` 每张图像仍要做 3.85 亿次乘加，`MiniMobileNet` 只需要 5000 万次——算术量少 $7.7\times$。这个差距反映的是每个模型把权重*放在哪里*：`VGGSmall` 把稠密滤波器用在从 $96 \times 96$ 一直到 $24 \times 24$ 的高分辨率特征图上，而 `MiniMobileNet` 将近四分之三的权重，坐落在最后两个逐点层里，作用在小小的 $6 \times 6$ 网格上。

在边缘硬件（edge hardware）上，决定性的比较却是*算术量相等*。要把 `VGGSmall` 降到 `MiniMobileNet` 的 5000 万次乘加，我们把每一个通道数缩小约 2.8 倍，变成 `(11, 23, 46, 46)`（上面的 `narrow`），只留下 76,000 个参数——是 `MiniMobileNet` 权重数的七分之一。我们在 $96 \times 96$ 的 Fashion-MNIST 上把三个模型都训练 10 轮。

```{.python .input #efficient-convnets-training-and-comparison-2}
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
num_steps = 10 * len(data.train_dataloader())  # 10 epochs of 469 steps
models = {'Mini-MobileNet': MiniMobileNet(lr=0.05, num_steps=num_steps),
          'VGG-style': VGGSmall(lr=0.05, num_steps=num_steps),
          'VGG-style, narrow': VGGSmall(narrow, lr=0.05, num_steps=num_steps)}
accuracy = {}
for name, model in models.items():
    trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
    trainer.fit(model, data)
    accuracy[name] = trainer.history['val_acc'][-1]
```

运算次数量的是算术，不是流逝的时间。为了看乘加怎样变成真实的延迟，我们在 GPU 上，对 128 张图像组成的批量（batch）测量推理（inference）前向传播（forward pass）——先预热一次，并在读取墙钟之前把设备同步（:numref:`subsec_async_dispatch`）。

```{.python .input #efficient-convnets-training-and-comparison-4}
%%tab mxnet
def forward_ms(model, num_reps=50):
    """Milliseconds per forward pass of a batch of 128 images."""
    X = mnp.random.normal(size=(128, 1, 96, 96), device=d2l.try_gpu())
    model(X)
    npx.waitall()  # Warm up and wait
    start = time.perf_counter()
    for _ in range(num_reps):
        model(X)
    npx.waitall()
    return 1000 * (time.perf_counter() - start) / num_reps

for name, model in models.items():
    print(f'{name}: {num_params(model):,} parameters, '
          f'{macs[name] / 1e6:.1f}M multiply-adds, '
          f'accuracy {accuracy[name]:.3f}, '
          f'{forward_ms(model):.1f} ms/batch')
```

```{.python .input #efficient-convnets-training-and-comparison-4}
%%tab pytorch
def forward_ms(model, num_reps=50):
    """Milliseconds per forward pass of a batch of 128 images."""
    X = torch.randn(128, 1, 96, 96, device=d2l.try_gpu())
    model.eval()
    with torch.inference_mode():
        sync = torch.cuda.synchronize if X.is_cuda else lambda: None
        model(X)
        sync()  # Warm up and wait
        start = time.perf_counter()
        for _ in range(num_reps):
            model(X)
        sync()
    return 1000 * (time.perf_counter() - start) / num_reps

for name, model in models.items():
    print(f'{name}: {num_params(model):,} parameters, '
          f'{macs[name] / 1e6:.1f}M multiply-adds, '
          f'accuracy {accuracy[name]:.3f}, '
          f'{forward_ms(model):.1f} ms/batch')
```

```{.python .input #efficient-convnets-training-and-comparison-4}
%%tab tensorflow
def forward_ms(model, num_reps=50):
    """Milliseconds per forward pass of a batch of 128 images."""
    X = tf.random.normal((128, 96, 96, 1))
    @tf.function
    def forward(X):
        return model(X, training=False)
    forward(X).numpy()  # Trace, warm up, and wait
    start = time.perf_counter()
    for _ in range(num_reps):
        Y = forward(X)
    Y.numpy()  # Wait for the GPU
    return 1000 * (time.perf_counter() - start) / num_reps

for name, model in models.items():
    print(f'{name}: {num_params(model):,} parameters, '
          f'{macs[name] / 1e6:.1f}M multiply-adds, '
          f'accuracy {accuracy[name]:.3f}, '
          f'{forward_ms(model):.1f} ms/batch')
```

```{.python .input #efficient-convnets-training-and-comparison-4}
%%tab jax
def forward_ms(model, num_reps=50):
    """Milliseconds per forward pass of a batch of 128 images."""
    X = jax.random.normal(d2l.get_key(), (128, 96, 96, 1))
    graphdef, state = nnx.split(nnx.view(model, use_running_average=True))
    forward = jax.jit(lambda state, X: nnx.merge(graphdef, state)(X))
    forward(state, X).block_until_ready()  # Compile, warm up, and wait
    start = time.perf_counter()
    for _ in range(num_reps):
        Y = forward(state, X)
    Y.block_until_ready()
    return 1000 * (time.perf_counter() - start) / num_reps

for name, model in models.items():
    print(f'{name}: {num_params(model):,} parameters, '
          f'{macs[name] / 1e6:.1f}M multiply-adds, '
          f'accuracy {accuracy[name]:.3f}, '
          f'{forward_ms(model):.1f} ms/batch')
```

:numref:`tab_dws_vs_dense` 把三个模型在多次运行中的结果汇总到一起，报告验证准确率（validation accuracy），以及每个模型的前向传播延迟相对于 `MiniMobileNet` 的比值。

:Mini-MobileNet 对照一个参数量大致相同的稠密 VGG 式网络，以及一个乘加次数大致相同的窄网络（$96 \times 96$ 的 Fashion-MNIST，10 轮；多次运行上的验证准确率与前向传播时间比）。
:label:`tab_dws_vs_dense`

| 模型 | 参数 | 乘加 | 验证准确率 | 前向时间 |
|---|---:|---:|---:|---:|
| Mini-MobileNet | 542,474 | 50.3 百万 | 91–92% | 1 |
| VGG-style | 583,594 | 384.9 百万 | 93.5–94% | 2–3.5 |
| VGG-style, narrow | 75,854 | 49.1 百万 | 93% | 0.5–0.8 |

从 :numref:`tab_dws_vs_dense` 里可以读出三条教训：

1. **对齐参数并不是对齐计算量：** 参数大约为 55 万时，`VGGSmall` 比 `MiniMobileNet` 大约高出 2 个百分点，同时乘加多出 $7.7\times$（它在开头的阶段保持完整的 $96 \times 96$ 分辨率，并且学习不受限制的稠密卷积核）。
2. **在小数据集上把算术量对齐时，收窄胜过分解：** 把 `VGGSmall` 收到 5000 万次乘加（`VGG-style, narrow`，7.6 万个参数），比 `MiniMobileNet` 大约高出 1 个百分点，*而且*跑得更快。由 :eqref:`eq_depthwise_sep_ratio`，逐通道分解在通道数很宽时回报最大（$c = 11$ 时节省 $5\times$，$c = 512$ 时将近 $9\times$）；10 个类别的 Fashion-MNIST 放进窄的稠密层里绰绰有余，而 1000 个类别的 ImageNet 需要宽的阶段，这时把稠密卷积网络收窄，容量（capacity）就会不足。
3. **乘加是 GPU 墙钟延迟的一个弱代理（proxy）：** 算术量削减 $7.7\times$，加速却只有 $2\text{--}3.5\times$，因为稠密的 $3 \times 3$ 层每读入一个输入就做 $9c_\textrm{o}$ 次乘加（算术强度（arithmetic intensity）高），而逐通道的 $3 \times 3$ 层每读入一个输入只做 9 次乘加，于是 GPU 落在内存带宽受限（memory-bandwidth bound）的一侧。

## 缩放与搜索（Scaling and Searching）

MobileNet 固定一个高效的构建块，再用手选定各阶段的宽度。随之而来有两个自然的问题：当可用的计算变多时，应当怎样把一个基础架构放大；自动的优化能不能比人工试错（trial and error）更好地选定阶段的宽度、深度和分辨率？

### 复合缩放（Compound Scaling）

把计算量数清楚，缩放这个问题立刻就清楚了：卷积网络的算术量随深度线性增长，随通道宽度二次增长（经由 $c_\textrm{i} c_\textrm{o}$），随输入分辨率二次增长（经由 $hw$）。单独推高任何一个维度，很快就会碰到收益递减（diminishing returns）——缩略图上的一个很深的模型没有细部可供分析，而高分辨率图像又需要更多的层，感受野（receptive field）才盖得住大的物体。*复合缩放*（compound scaling）:cite:`tan2019efficientnet` 让三个维度同步变化：每一次缩放把深度乘以 1.2，宽度乘以 1.1，分辨率乘以 1.15，总计算量大约翻倍（$1.2 \cdot 1.1^2 \cdot 1.15^2 \approx 1.92$）。于是单独一个整数旋钮就能生成整整一族：走三步，得到的网络深 $1.7\times$、宽 $1.3\times$，图像大 $1.5\times$，计算量大约是 $7\times$。

### 架构搜索（Architecture Search）

为了设计基础网络本身，EfficientNet 在一叠倒置瓶颈块上做*神经架构搜索*（neural architecture search, NAS），优化的目标在准确率与乘加次数之间取得平衡。正如刚才的 GPU 计时所表明的，去优化理论上的乘加，会误导真实硬件。*EfficientNetV2* :cite:`tan2021efficientnetv2` 在搜索目标里，用测得的训练速度和参数量替换了乘加；值得注意的是，搜索自动把早期高分辨率阶段里的逐通道块换成了标准的稠密 $3 \times 3$ 卷积。它们在加速器（accelerator）上跑得更快，尽管做的算术更多。在两代模型里，都是人设计核心的基本构件（primitive），再由自动搜索把宽度、深度和分辨率分配到各个阶段。

### 挤压–激励门控（Squeeze-and-Excitation Gates）
:label:`subsec_se`

EfficientNet 搜到的倒置瓶颈块，在逐通道卷积紧后面多了一个轻量模块：*挤压–激励*（squeeze-and-excitation, SE）门控（gate）:cite:`Hu.Shen.Sun.2018`。卷积只在一个局部的空间窗口上聚合信息，挤压–激励门控则让网络利用整幅图像的上下文（context），动态地重新加权整个特征通道。它经由全局平均池化，把 $c$ 个通道*挤压*成各自一个标量，再把这个 $c$ 维的摘要送进一个很小的两层瓶颈多层感知机（multilayer perceptron, MLP）（隐藏宽度为 $c/r$，用 ReLU；输出宽度为 $c$，用 sigmoid，这就是*激励*），然后用预测出的、落在 $(0, 1)$ 里的门控去缩放特征图的每一个通道。缩减比（reduction ratio）为 $r$ 时，这个多层感知机只增加大约 $2c^2/r$ 个参数，而且对每张图像只作用在单独一个向量（vector）上，而不是每一个像素，因此算术代价可以忽略。从概念上说，挤压–激励是一种简单的逐通道注意力机制（attention mechanism）——它预示了 :numref:`chap_attention` 里更一般的注意力层。

因为挤压–激励门控以几乎为零的计算代价，稳定地带来准确率上的增益，它们贯穿 MobileNetV3 和 RegNetY（:numref:`sec_cnn-design`，其中习题 :exref:`ex_cnn-design-regnety` 把挤压–激励加到 RegNet 上）。实现一个挤压–激励块只需要很少几行：全局池化、两个线性层，以及逐通道的重新缩放。

```{.python .input #cnn-design-squeeze-and-excitation-gates}
%%tab mxnet
class SE(nn.HybridBlock):
    def __init__(self, num_channels, ratio=4):
        super().__init__()
        self.fc = nn.HybridSequential()
        self.fc.add(nn.Dense(num_channels // ratio, activation='relu'),
                    nn.Dense(num_channels, activation='sigmoid'))

    def forward(self, X):
        s = self.fc(X.mean(axis=(2, 3)))
        return X * npx.reshape(s, (-2, -2, 1, 1))  # Keep any batch size

se = SE(32)
se.initialize()
se(d2l.randn(2, 32, 16, 16)).shape
```

```{.python .input #cnn-design-squeeze-and-excitation-gates}
%%tab pytorch
class SE(nn.Module):
    def __init__(self, num_channels, ratio=4):
        super().__init__()
        self.fc = nn.Sequential(
            nn.LazyLinear(num_channels // ratio), nn.ReLU(),
            nn.LazyLinear(num_channels), nn.Sigmoid())

    def forward(self, X):
        s = self.fc(X.mean(dim=(2, 3)))
        return X * s[:, :, None, None]

SE(32)(d2l.randn(2, 32, 16, 16)).shape
```

```{.python .input #cnn-design-squeeze-and-excitation-gates}
%%tab tensorflow
class SE(tf.keras.Model):
    def __init__(self, num_channels, ratio=4):
        super().__init__()
        self.fc = tf.keras.Sequential([
            tf.keras.layers.Dense(num_channels // ratio, activation='relu',
                                  kernel_initializer=he_init()),
            tf.keras.layers.Dense(num_channels, activation='sigmoid',
                                  kernel_initializer=he_init())])

    def call(self, X):
        s = self.fc(tf.reduce_mean(X, axis=(1, 2)))
        return X * s[:, None, None, :]

SE(32)(tf.random.normal((2, 16, 16, 32))).shape
```

```{.python .input #cnn-design-squeeze-and-excitation-gates}
%%tab jax
class SE(nnx.Module):
    def __init__(self, num_channels, ratio=4, rngs=None):
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.squeeze = nnx.Linear(num_channels, num_channels // ratio,
                                  kernel_init=he_init, rngs=rngs)
        self.excite = nnx.Linear(num_channels // ratio, num_channels,
                                 kernel_init=he_init, rngs=rngs)

    def __call__(self, X):
        s = X.mean(axis=(1, 2))
        s = nnx.relu(self.squeeze(s))
        s = nnx.sigmoid(self.excite(s))
        return X * s[:, None, None, :]

X = jax.random.normal(d2l.get_key(), (2, 16, 16, 32))
SE(32)(X).shape
```

在 $c = 32$、$r = 4$ 时，挤压–激励模块只增加 $2 \cdot 32^2 / 4 = 512$ 个权重和 40 个偏置，同时把张量形状保持得完全不变，因此可以无缝放进任何一个块里。

## 结构重参数化（Structural Re-parameterization）

### RepVGG 块（The RepVGG Block）

ResNet（:numref:`sec_resnet`）已经表明，带捷径的多分支块比单纯的顺序堆叠容易优化得多。可是到了推理的时候，并行分支有实实在在的系统开销：每一条分支都要单独启动，并且一直留在内存里，直到求和的那一点，硬件利用率（hardware utilization）因此下降。反过来，一串单纯的 $3 \times 3$ 卷积对加速器是理想的——每一层一个稠密的、高度优化的计算核（kernel），外加单独一块仍被占用的激活缓冲区（buffer）。*RepVGG* :cite:`ding2021repvgg` 把训练时的拓扑（topology）和推理时的拓扑拆开，从而两边的好处都拿到。训练期间，每一层在 ReLU 之前把三条并行分支加起来：一个 $3 \times 3$ 卷积、一个 $1 \times 1$ 卷积，以及一条恒等路径（identity path），每一条都带自己的批量归一化（:numref:`fig_repvgg_reparam`）。训练一旦结束，每一条分支对于它的输入都是纯线性的，于是三条分支在代数上*融合*成单独一个 $3 \times 3$ 卷积，算出来的函数完全相同。我们训练的是一个多分支残差网络，部署的却是一条快速的、无分支的 VGG 堆叠。

![结构重参数化。训练时，每个 RepVGG 层把三条分支加起来：一个 $3 \times 3$ 卷积、一个 $1 \times 1$ 卷积和一条恒等分支，每一条都带批量归一化。推理时，这些分支被折叠（fold）进一个带偏置的 $3 \times 3$ 卷积；两个网络计算的是同一个函数。](../img/arch-repvgg-reparam.svg)
:label:`fig_repvgg_reparam`

```{.python .input #efficient-convnets-the-repvgg-block}
%%tab mxnet
class RepVGGBlock(nn.Block):
    """Train-time block: 3x3, 1x1, and identity branches, each with BN."""
    def __init__(self, num_channels):
        super().__init__()
        self.conv3 = nn.Conv2D(num_channels, kernel_size=3, padding=1,
                               use_bias=False)
        self.conv1 = nn.Conv2D(num_channels, kernel_size=1, use_bias=False)
        self.bn3, self.bn1, self.bn0 = (nn.BatchNorm() for _ in range(3))

    def forward(self, X):
        return npx.relu(self.bn3(self.conv3(X)) + self.bn1(self.conv1(X))
                        + self.bn0(X))
```

```{.python .input #efficient-convnets-the-repvgg-block}
%%tab pytorch
class RepVGGBlock(nn.Module):
    """Train-time block: 3x3, 1x1, and identity branches, each with BN."""
    def __init__(self, num_channels):
        super().__init__()
        self.conv3 = nn.Conv2d(num_channels, num_channels, kernel_size=3,
                               padding=1, bias=False)
        self.conv1 = nn.Conv2d(num_channels, num_channels, kernel_size=1,
                               bias=False)
        self.bn3, self.bn1, self.bn0 = (nn.BatchNorm2d(num_channels)
                                        for _ in range(3))

    def forward(self, X):
        return F.relu(self.bn3(self.conv3(X)) + self.bn1(self.conv1(X))
                      + self.bn0(X))
```

```{.python .input #efficient-convnets-the-repvgg-block}
%%tab tensorflow
class RepVGGBlock(tf.keras.Model):
    """Train-time block: 3x3, 1x1, and identity branches, each with BN."""
    def __init__(self, num_channels):
        super().__init__()
        self.conv3 = tf.keras.layers.Conv2D(num_channels, 3, padding='same',
                                            use_bias=False)
        self.conv1 = tf.keras.layers.Conv2D(num_channels, 1, use_bias=False)
        self.bn3, self.bn1, self.bn0 = (
            tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5)
            for _ in range(3))

    def call(self, X, training=False):
        return tf.nn.relu(self.bn3(self.conv3(X), training=training)
                          + self.bn1(self.conv1(X), training=training)
                          + self.bn0(X, training=training))
```

```{.python .input #efficient-convnets-the-repvgg-block}
%%tab jax
class RepVGGBlock(nnx.Module):
    """Train-time block: 3x3, 1x1, and identity branches, each with BN."""
    def __init__(self, num_channels, rngs=None):
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.conv3 = nnx.Conv(num_channels, num_channels, (3, 3),
                              padding='same', use_bias=False, rngs=rngs)
        self.conv1 = nnx.Conv(num_channels, num_channels, (1, 1),
                              use_bias=False, rngs=rngs)
        self.bn3, self.bn1, self.bn0 = (
            nnx.BatchNorm(num_channels, momentum=0.9,
                          use_fast_variance=False, rngs=rngs)
            for _ in range(3))

    def __call__(self, X):
        return nnx.relu(self.bn3(self.conv3(X)) + self.bn1(self.conv1(X))
                        + self.bn0(X))
```

### 融合各分支（Fusing the Branches）

把三条分支坍缩成一个卷积，只需要线性代数里简单的三步。首先，推理模式下的批量归一化是一个固定的、逐通道仿射映射（affine map）——减去运行均值（running mean）$\mu_o$，除以 $\sqrt{\sigma_o^2 + \epsilon}$，乘上 $\gamma_o$，再加上 $\beta_o$。把这个仿射映射直接吸进它前面的那个卷积。该卷积的卷积核是 $\mathbf{W}$、偏置是 $b_o$（以下标为 $o$ 的输出通道来索引），就得到等价的融合卷积核与偏置：

$$
\begin{aligned}
\hat{\mathbf{W}}_o &= \frac{\gamma_o}{\sqrt{\sigma_o^2 + \epsilon}}\, \mathbf{W}_o, \\
\hat{b}_o &= \beta_o + \frac{\gamma_o(b_o-\mu_o)}{\sqrt{\sigma_o^2 + \epsilon}}.
\end{aligned}
$$
:eqlabel:`eq_bn_fold`

每个输出通道的卷积核只是按自己的归一化因子缩放，融合后的偏置则吸收全部与输入无关的偏移（例如 $\gamma_o = 2$、$\sigma_o^2 + \epsilon = 16$、$\mu_o = 1$、$\beta_o = 1$、$b_o = 0$，得到 $\hat{\mathbf{W}}_o = \mathbf{W}_o / 2$，以及 $\hat{b}_o = 1 - 0.5 = 0.5$）。由于 `RepVGGBlock` 的卷积不带偏置，下面的 `fuse_bn` 实现的是 $b_o = 0$ 这一情形。要注意，批量归一化的折叠是完全一般的，推理编译器（inference compiler）常规都会把它用到任何一个 `Conv + BN` 对上。

其次，我们把剩下的两条分支写成 $3 \times 3$ 卷积：$1 \times 1$ 卷积核不过是在中心四周用一个像素做了零填充（zero padding）的 $3 \times 3$ 卷积核；恒等映射（identity mapping）则是一个 $3 \times 3$ 卷积，当 $i = o$ 时，它的卷积核 $\mathbf{W}^{\textrm{id}}_{o,i}$ 在中心抽头（center tap）上等于 1，其余地方都是 0。再次，由卷积的线性性（linearity），把同一个输入上三条并行卷积的输出相加，就等同于单独一个卷积，它的卷积核是三个折叠后的卷积核之和，它的偏置是三个折叠后的偏置之和（:numref:`fig_repvgg_kernels`）。

![输出通道 $o$ 作用到输入通道 $i = o$ 上的卷积核。此时批量归一化已经折叠进每一条分支（图中是示意用的数值；折叠之后，恒等分支的中心项是 $\gamma_o/\sqrt{\sigma_o^2+\epsilon}$，而不再是 1）。补过零的 $1 \times 1$ 卷积核和恒等卷积核只在中心处不为零，因此融合后的卷积核只在那里不同于 $3 \times 3$ 分支。当 $i \neq o$ 时，恒等卷积核为零。](../img/arch-repvgg-kernels.svg)
:label:`fig_repvgg_kernels`

```{.python .input #efficient-convnets-fusing-the-branches-1}
%%tab mxnet
def fuse_bn(W, bn, eps=1e-5):
    """Fold inference-mode batch normalization into a bias-free conv."""
    scale = bn.gamma.data() / mnp.sqrt(bn.running_var.data() + eps)
    return (W * scale.reshape(-1, 1, 1, 1),
            bn.beta.data() - bn.running_mean.data() * scale)

def fuse_block(blk):
    c = blk.conv3.weight.shape[0]
    device = blk.conv3.weight.data().device  # Build the fused layer there
    W1 = mnp.zeros((c, c, 3, 3), device=device)
    W1[:, :, 1, 1] = blk.conv1.weight.data().reshape(c, c)
    I = mnp.zeros((c, c, 3, 3), device=device)
    I[:, :, 1, 1] = mnp.eye(c, device=device)
    W3, b3 = fuse_bn(blk.conv3.weight.data(), blk.bn3)
    W1, b1 = fuse_bn(W1, blk.bn1)
    W0, b0 = fuse_bn(I, blk.bn0)
    fused = nn.Conv2D(c, kernel_size=3, padding=1, in_channels=c)
    fused.initialize(device=device)
    fused.weight.set_data(W3 + W1 + W0)
    fused.bias.set_data(b3 + b1 + b0)
    return fused
```

```{.python .input #efficient-convnets-fusing-the-branches-1}
%%tab pytorch
def fuse_bn(W, bn):
    """Fold inference-mode batch normalization into a bias-free conv."""
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return W * scale.reshape(-1, 1, 1, 1), bn.bias - bn.running_mean * scale

@torch.no_grad()
def fuse_block(blk):
    c = blk.conv3.weight.shape[0]
    W3, b3 = fuse_bn(blk.conv3.weight, blk.bn3)
    W1, b1 = fuse_bn(F.pad(blk.conv1.weight, (1, 1, 1, 1)), blk.bn1)
    I = torch.zeros_like(W3)  # On the device of the block
    I[torch.arange(c), torch.arange(c), 1, 1] = 1.0
    W0, b0 = fuse_bn(I, blk.bn0)
    fused = nn.Conv2d(c, c, kernel_size=3, padding=1, device=W3.device)
    fused.weight.copy_(W3 + W1 + W0)
    fused.bias.copy_(b3 + b1 + b0)
    return fused
```

```{.python .input #efficient-convnets-fusing-the-branches-1}
%%tab tensorflow
def fuse_bn(W, bn):
    """Fold inference-mode batch normalization into a bias-free conv."""
    scale = bn.gamma / tf.sqrt(bn.moving_variance + bn.epsilon)
    return W * scale, bn.beta - bn.moving_mean * scale

def fuse_block(blk):
    c = blk.conv3.kernel.shape[-1]
    pad = [[1, 1], [1, 1], [0, 0], [0, 0]]
    W3, b3 = fuse_bn(blk.conv3.kernel, blk.bn3)
    W1, b1 = fuse_bn(tf.pad(blk.conv1.kernel, pad), blk.bn1)
    I = tf.pad(tf.reshape(tf.eye(c), (1, 1, c, c)), pad)
    W0, b0 = fuse_bn(I, blk.bn0)
    fused = tf.keras.layers.Conv2D(c, 3, padding='same')
    fused.build((None, None, None, c))
    fused.set_weights([W3 + W1 + W0, b3 + b1 + b0])
    return fused
```

```{.python .input #efficient-convnets-fusing-the-branches-1}
%%tab jax
def fuse_bn(W, bn):
    """Fold inference-mode batch normalization into a bias-free conv."""
    scale = bn.scale[...] / jnp.sqrt(bn.var[...] + bn.epsilon)
    return W * scale, bn.bias[...] - bn.mean[...] * scale

def fuse_block(blk):
    c = blk.conv3.kernel.shape[-1]
    pad = ((1, 1), (1, 1), (0, 0), (0, 0))
    W3, b3 = fuse_bn(blk.conv3.kernel[...], blk.bn3)
    W1, b1 = fuse_bn(jnp.pad(blk.conv1.kernel[...], pad), blk.bn1)
    I = jnp.pad(jnp.eye(c).reshape(1, 1, c, c), pad)
    W0, b0 = fuse_bn(I, blk.bn0)
    fused = nnx.Conv(c, c, (3, 3), padding='same',
                     rngs=nnx.Rngs(d2l.get_key()))
    fused.kernel[...], fused.bias[...] = W3 + W1 + W0, b3 + b1 + b0
    return fused
```

因为融合依赖的是推理模式下的运行统计量（running statistics），我们严格地检验 `fuse_block`：先把若干个训练批量（均值 1，标准差（standard deviation）2）送过 `RepVGGBlock`，让它的运行统计量离开 0 和 1，再把 $\gamma_o$ 和 $\beta_o$ 随机化，使 :eqref:`eq_bn_fold` 里的每一项都被用到，然后在一批新数据上，比较推理模式下的多分支块与单个融合卷积之间的最大绝对偏差。

:begin_tab:`tensorflow`
TensorFlow 在较新的 NVIDIA GPU 上，默认用降低了精度的 TF32 格式来跑 float32 卷积（:numref:`sec_numerics`）。我们把 TF32 关掉，好让这次检查量的是融合本身，而不是卷积的舍入（rounding）。
:end_tab:

```{.python .input #efficient-convnets-fusing-the-branches-2}
%%tab mxnet
blk = RepVGGBlock(8)
blk.initialize()
for _ in range(4):  # Move the BN running statistics
    with autograd.train_mode():
        blk(mnp.random.normal(1, 2, size=(32, 8, 16, 16)))
for bn in (blk.bn3, blk.bn1, blk.bn0):  # Nontrivial scales and shifts
    bn.gamma.set_data(mnp.random.uniform(0.5, 1.5, size=(8,)))
    bn.beta.set_data(mnp.random.normal(size=(8,)))
fused = fuse_block(blk)
X = mnp.random.normal(1, 2, size=(32, 8, 16, 16))
float(mnp.abs(blk(X) - npx.relu(fused(X))).max())
```

```{.python .input #efficient-convnets-fusing-the-branches-2}
%%tab pytorch
blk = RepVGGBlock(8)
for _ in range(4):  # Move the BN running statistics
    blk(2 * torch.randn(32, 8, 16, 16) + 1)
with torch.no_grad():  # Nontrivial scales and shifts
    for bn in (blk.bn3, blk.bn1, blk.bn0):
        bn.weight.uniform_(0.5, 1.5)
        bn.bias.normal_()
blk.eval()
fused = fuse_block(blk)
X = 2 * torch.randn(32, 8, 16, 16) + 1
with torch.no_grad():
    error = (blk(X) - F.relu(fused(X))).abs().max()
float(error)
```

```{.python .input #efficient-convnets-fusing-the-branches-2}
%%tab tensorflow
tf.config.experimental.enable_tensor_float_32_execution(False)
blk = RepVGGBlock(8)
for _ in range(4):  # Move the BN running statistics
    blk(tf.random.normal((32, 16, 16, 8), 1, 2), training=True)
for bn in (blk.bn3, blk.bn1, blk.bn0):  # Nontrivial scales and shifts
    bn.gamma.assign(tf.random.uniform((8,), 0.5, 1.5))
    bn.beta.assign(tf.random.normal((8,)))
fused = fuse_block(blk)
X = tf.random.normal((32, 16, 16, 8), 1, 2)
float(tf.reduce_max(tf.abs(blk(X, training=False) - tf.nn.relu(fused(X)))))
```

```{.python .input #efficient-convnets-fusing-the-branches-2}
%%tab jax
blk = RepVGGBlock(8)
for _ in range(4):  # Move the BN running statistics
    nnx.view(blk, use_running_average=False)(
        1 + 2 * jax.random.normal(d2l.get_key(), (32, 16, 16, 8)))
for bn in (blk.bn3, blk.bn1, blk.bn0):  # Nontrivial scales and shifts
    bn.scale[...] = jax.random.uniform(d2l.get_key(), (8,), minval=0.5,
                                       maxval=1.5)
    bn.bias[...] = jax.random.normal(d2l.get_key(), (8,))
fused = fuse_block(blk)
X = 1 + 2 * jax.random.normal(d2l.get_key(), (32, 16, 16, 8))
Y = nnx.view(blk, use_running_average=True)(X)
float(jnp.abs(Y - nnx.relu(fused(X))).max())
```

最大偏差在 $10^{-6}$ 这个量级（纯粹是单精度浮点的舍入），从而确认二者在函数上精确等价。权重个数只下降十分之一（从 $10c^2$ 降到 $9c^2$），运行时的执行却大幅简化：一个稠密卷积和一块仍被占用的激活张量，替换掉两个卷积、三次归一化、两次相加，以及三块同时存在的特征缓冲区。

### 融合之后的量化（Quantization after Fusion）

真实的部署还带来一个精确浮点代数覆盖不到的微妙限制。为了省下能耗和内存带宽（memory bandwidth），边缘加速器普遍把权重和激活量化（quantization）到 8 位整数，把每个张量的动态范围（dynamic range）映射到仅仅 256 个均匀间隔的级别上。RepVGG 的融合卷积核把三条各自做过批量归一化的分支加在一起，而这些分支在折叠之后的尺度可以相差几个数量级，因此融合后的权重和激活往往会走出重尾（heavy-tailed）的动态范围，256 个离散的箱（bin）表示不好。影响可以是灾难性的：朴素的训练后量化（post-training quantization）取 8 位，会把融合后的 RepVGG-B0 在 ImageNet 上的 top-1 准确率从 75.1% 降到 40.2%，而一个标准的 ResNet 只损失一个百分点里的一小部分 :cite:`chu2024qarepvgg`。训练期间对各分支的尺度做正则化（regularization），就能解决这个问题，并留下一条重要的工程教训：FP32 里精确的代数等价，并不能保证低精度（low-precision）量化之下的等价。

## 小结

高效卷积网络把延迟、内存和能耗提到与准确率并列的一等设计目标。深度可分离卷积把空间滤波和通道混合拆开，把一层的代价削到稠密卷积的 $1/c_\textrm{o} + 1/k^2$；MobileNetV2 的倒置瓶颈则让残差通路保持很窄，从而压低激活内存的峰值。在 Fashion-MNIST 上，`MiniMobileNet` 比参数量对齐的稠密网络大约低两个百分点，乘加却少 $7.7\times$，但只快 $2\text{--}3.5\times$，因为强度很低的逐通道层被内存带宽卡住；而且，把稠密网络收到同样的算术预算，在这个小任务上，准确率和速度都胜过 `MiniMobileNet`。层的分解之外，复合缩放和延迟感知（latency-aware）的架构搜索把深度、宽度和分辨率分配到各个阶段，挤压–激励门控以可以忽略的算术代价加上全局的通道重加权，结构重参数化则训练多分支块，并在推理时把它们折叠成快速的普通卷积（融合之后的量化需要小心）。我们分别用手工和单模型搜索考察了效率，下一步转向训练配方（training recipe）、ResNet 的系统现代化，以及群体层面的架构设计空间（design space）。

## 练习

1. **组间的通道置换（ShuffleNet）。** ● 分组卷积可以不靠稠密的 $1 \times 1$ 权重就完成通道混合 :cite:`Zhang.Zhou.Lin.ea.2018`。在分组的 $k \times k$ 卷积（$c_\textrm{i} \to c_\textrm{o}$ 个通道，$g$ 个组）之后，接一个对 $c_\textrm{o}$ 个中间通道的固定置换（permutation），再接第二个分组卷积（$c_\textrm{o} \to c_\textrm{o}$，$g$ 个组）。找出 $g$ 与 $c_\textrm{o}$ 需要满足的条件，使得存在一个置换，让第二层的每一个输出通道都依赖于全部 $c_\textrm{i}$ 个输入通道，并把这个置换显式地构造出来。

1. [code] **宽度乘数（Width Multiplier）。** 给 `MiniMobileNet` 加上宽度乘数 $m$，把每个阶段的通道数都乘上 $m$ :cite:`howard2017mobilenet`。预测参数量和乘加怎样随 $m$ 缩放，并用 `num_params` 与 `mobilenet_macs` 在 $m = 0.5$ 处核验你的预测。
   :exlabel:`ex_efficient-convnets-width-multiplier`

1. [code] **折叠带偏置的批量归一化。** 利用 :eqref:`eq_bn_fold`，把 `fuse_bn` 扩展到它前面的卷积带有非零偏置 $b_o$ 的情形，并在数值上验证：推理模式下的 `Conv + BN` 与单个折叠后的卷积，差别在 $10^{-6}$ 以内。为什么当批量归一化运行在*训练*模式时，没有任何固定的卷积核和偏置能够复现 `Conv + BN` 的输出？

1. [code] **MobileNetV2 的倒置瓶颈。** ● MobileNetV2 :cite:`sandler2018mobilenetv2` 用倒置瓶颈替换 :numref:`fig_dws_block` 的块：按因子 $t = 6$ 做 $1 \times 1$ 扩张，逐通道 $3 \times 3$ 卷积，*线性*的 $1 \times 1$ 投影（没有 ReLU），并且当输入与输出的形状一致时加上残差捷径。
    1. 实现 $t = 6$ 的倒置瓶颈块，用它替换 `MiniMobileNet` 的各个块，并选择各阶段的宽度，使参数总量保持在 542,474 附近。在 :numref:`tab_dws_vs_dense` 的设置下训练它，把验证准确率和前向延迟与 `MiniMobileNet` 比较。
    1. 在最后的 $1 \times 1$ 投影之后加上 ReLU。把线性版和 ReLU 版各训练三次，检查在这个规模上，线性投影是否优于 ReLU 投影。
    1. 对 $96 \times 96$ 的输入，把每个块的输入张量、输出张量，以及扩张后的内部张量各有多少个元素列成表。解释：一个推理引擎若按通道把扩张和逐通道滤波融合起来，或者按通道分块（tile）计算，为什么永远不需要在内存里把完整的扩张张量物化（materialize）出来。

1. [code] **算术强度与批量大小。** ● `MiniMobileNet` 的乘加比 `VGGSmall` 少 $7.7\times$，可是它在 :numref:`tab_dws_vs_dense` 里的 GPU 前向传播只快 $2\text{--}3.5\times$。
    1. 把一层的算术强度定义成它的乘加次数，除以它所读入和写出的张量元素总数（权重 + 输入激活 + 输出激活）。对 `MiniMobileNet` 的每一个阶段，计算逐通道卷积、逐点卷积，以及等价的稠密 $3 \times 3$ 卷积的算术强度。逐通道卷积的算术强度在哪些阶段最低？这又怎样解释 EfficientNetV2 :cite:`tan2021efficientnetv2` 用稠密卷积替换早期的逐通道阶段？
    1. 在批量大小 $B \in \{1, 16, 128, 512\}$ 上测量 `MiniMobileNet` 和 `VGGSmall` 的 `forward_ms`，并画出每张图像的延迟对 $B$ 的曲线。它们的速度比怎样随 $B$ 变化，为什么？

1. [code] **训练并量化 RepVGG 块。** ● 既然 `RepVGGBlock` 在推理时会融合成单独一个 $3 \times 3$ 卷积，为什么还要训练一个三分支的块？
    1. 扩展 `RepVGGBlock` 和 `fuse_block`，使它们支持步幅为 2、并且会改变通道宽度的下采样块（当输入与输出的形状不同时，只保留 $3 \times 3$ 和 $1 \times 1$ 两条分支 :cite:`ding2021repvgg`）。用若干 `RepVGGBlock` 搭一个小的卷积网络，再搭一个与之对齐的普通卷积网络，后者在训练期间只保留单独一条 $3 \times 3$ 分支。在 Fashion-MNIST 上训练二者，比较它们的收敛（convergence），并验证：把训练好的 RepVGG 网络融合之后，验证准确率不变。
    1. 用 `fuse_bn` 折叠普通网络的批量归一化，再用对称的按张量缩放，把两个部署网络的权重量化到 8 位整数（$\hat{w} = s \cdot \mathrm{round}(w / s)$，$s = \max |w| / 127$）。比较融合后的 RepVGG 网络与普通网络的准确率下降，并把它与 :citet:`chu2024qarepvgg` 对权重分布的分析联系起来。

[讨论](https://d2l.discourse.group/t/36760)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §7.5]{.kicker}

高效卷积网络<br>**深度可分离分解 · 倒置瓶颈 · 浮点运算次数（FLOPs）与延迟 · 复合缩放 · RepVGG 融合**
:::
:::

::: {.slide title="边缘上的硬预算：为何 150 亿次乘加无法交付（Hard Edge Budgets: Why 15B Multiply-Adds Cannot Ship）"}
[动机与部署约束]{.kicker}

::: {.cols .vc}
::: {.col}
- **数据中心对边缘：** VGG-16 每帧需要 $15.3\textrm{B}$ 次乘加，以及 $550\textrm{ MB}$ 的 fp32 权重；MobileNetV1 的 ImageNet top-1 达到 $70.6\%$（$-0.9\%$），乘加少 **$27\times$**（$0.57\textrm{B}$），权重少 **$33\times$**（$4.2\textrm{M}$）。
- **三大支柱：** 深度可分离分解，复合缩放加上挤压–激励门控，以及 RepVGG 从训练到评估的分支融合。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-edge-budget-gap
:::
:::
:::

::: {.slide title="从分组卷积到逐通道的极限（From Grouped Convolutions to the Depthwise Limit）"}
[通道连接矩阵]{.kicker}

标准的 $k \times k$ 卷积随宽度二次增长（$c_{\textrm{i}} c_{\textrm{o}} k^2$），因为每个输出通道都用一个独立的空间滤波器，与每个输入通道做卷积：

::: {.cols .vc}
::: {.col}
- **分组卷积（$g$ 个组）：** 把通道划分成 $g$ 个互不相交的块，每一块是 $c_{\textrm{i}}/g \to c_{\textrm{o}}/g$，连接矩阵因此变成块对角，权重和乘加都削到 $c_{\textrm{i}} c_{\textrm{o}} k^2 / g$。
- **逐通道的极限（$g = c_{\textrm{i}} = c_{\textrm{o}}$）：** 每一组只含**一个通道**。$c_{\textrm{i}}$ 个通道各自被专用的 $k \times k$ 卷积核滤波（$c_{\textrm{i}} k^2$ 个权重），跨通道混合为零。
:::

::: {.col .fig}
![](../img/conv-groups.svg){.nostretch width=95%}
:::
:::
:::

::: {.slide title="深度可分离卷积：把空间与通道分解开（Depthwise-Separable Convs: Factoring Space and Channels）"}
[两步分解]{.kicker}

把逐通道的 $k \times k$ 空间滤波器和逐点的 $1 \times 1$ 通道混合器串起来，就把一次稠密卷积分解成两个轻量的步骤：

::: {.cols .vc}
::: {.col}
- **第 1 步，逐通道（$k \times k$，$g = c_{\textrm{i}}$）：** 在每个输入通道内部，独立地滤过空间邻域（neighborhood）：$h w c_{\textrm{i}} k^2$ 次乘加。
- **第 2 步，逐点（$1 \times 1$，$c_{\textrm{i}} \to c_{\textrm{o}}$）：** 在每个像素上，把 $c_{\textrm{i}}$ 个滤过的通道做线性组合：$h w c_{\textrm{i}} c_{\textrm{o}}$ 次乘加。
- **表达力上的限制（秩 1 的卷积核分解）：** 等价于把每一个 $(o, c)$ 上的稠密 $k\times k$ 滤波器限制成因式 $\mathbf{K}_{o,c} = P_{o,c}\,\mathbf{D}_c$。
:::

::: {.col .fig}
![](../img/arch-conv-depthwise.svg){.nostretch width=82%}
:::
:::
:::

::: {.slide title="深度可分离的浮点运算与参数之比（The Depthwise-Separable FLOP and Parameter Ratio）"}
[定量的节省]{.kicker}

把两步可分离的代价除以标准稠密卷积的代价，就得到参数与乘加共同的精确削减比：

$$\frac{\text{Depthwise} + \text{Pointwise}}{\text{Dense}} = \frac{h w \cdot c_{\textrm{i}} k^2 + h w \cdot c_{\textrm{i}} c_{\textrm{o}}}{h w \cdot c_{\textrm{i}} c_{\textrm{o}} k^2} = \frac{1}{c_{\textrm{o}}} + \frac{1}{k^2}$$

- **渐近的 $k^2$ 倍加速：** 当 $c_{\textrm{o}} \gg k^2$ 时，$1/c_{\textrm{o}}$ 这一项变得可以忽略，$3\times 3$ 可分离层的代价大约是稠密 $3\times 3$ 层的 **$\approx 1/9$**（便宜 $8\text{--}9\times$）；$7\times 7$ 的可分离层（ConvNeXt）代价为 $\approx 1/49$。
- **在 $c_{\textrm{i}} = c_{\textrm{o}} = 128, k = 3$ 处核验：** $(1/128 + 1/9)^{-1} = 147{,}456 / 17{,}536 \approx \mathbf{8.41\times}$，权重更少：

@!channels-grouped-depthwise-and-depthwise-separable-convolutions
:::

::: {.slide title="MobileNetV1 与深度可分离块（MobileNetV1 and the Depthwise-Separable Block）"}
[MobileNet 的架构]{.kicker}

MobileNetV1 把茎之后的每一个标准卷积层，换成一块 `逐通道 3×3 -> BN -> ReLU -> 逐点 1×1 -> BN -> ReLU`：

::: {.cols .vc}
::: {.col}
- **带步幅的逐通道下采样：** 在逐通道的 $3\times 3$ 卷积上设置 `stride=2`，分辨率减半，而不必另设池化层。
- **$96\times 96$ 的 Fashion-MNIST 上的 Mini-MobileNet：** 步幅为 2、32 个通道的 $3\times 3$ 茎，后面接 7 个可分离块，通道升到 512，一共 **$542{,}474$ 个参数**（若这 7 个块是稠密的 $3\times 3$ 卷积，则有 $4.66\text{M}$ 个权重，削减 $8.8\times$）。
:::

::: {.col .fig}
![](../img/arch-dws-block.svg){.nostretch width=75%}
:::
:::
:::

::: {.slide title="用代码实现一个深度可分离块（Implementing a Depthwise-Separable Block in Code）"}
[Mini-MobileNet 的块]{.kicker}

先做逐通道的 $3\times 3$ 卷积（每个通道一个滤波器），再做 $1\times 1$ 的逐点通道混合：

@efficient-convnets-a-mini-mobilenet-1
:::

::: {.slide title="组装 Mini-MobileNet 并清点参数（Assembling Mini-MobileNet and Counting Parameters）"}
[Mini-MobileNet 的骨干]{.kicker}

::: {.cols .vc}
::: {.col}
@efficient-convnets-a-mini-mobilenet-3
:::

::: {.col .fig}
@fig:ch07-mcnn-mini-mobilenet-pipeline
:::
:::
:::

::: {.slide title="MobileNetV2：倒置瓶颈与线性投影（MobileNetV2: The Inverted Bottleneck & Linear Projection）"}
[倒置瓶颈]{.kicker}

当 $3\times 3$ 滤波器是逐通道的而不是稠密的，它本来就已经便宜——而且每个通道只学一个滤波器，因此需要*宽*的通道空间才有表达力：

::: {.cols .vc}
::: {.col}
- **经典的 ResNet 瓶颈（左）：** 把 $256 \xrightarrow{1\times 1} 64$ $\to$ $\text{dense } 3\times 3$ $\to$ $64 \xrightarrow{1\times 1} 256$，好让昂贵的稠密 $3\times 3$ 跑在较窄的宽度上。
- **倒置瓶颈（右，MobileNetV2）：** 残差流（residual stream）保持很细（$24$ 个通道），用 $1\times 1$ *扩张* $6\times$（$24 \to 144$），在 $144$ 个通道上做逐通道 $3\times 3$，再投影 $144 \to 24$。
- **为什么最后的 $1\times 1$ 投影省掉 ReLU：** 对低维的 24 通道瓶颈施加 ReLU，会毁掉负的坐标；让这条窄的投影保持*线性*，信息才留得住，而细的捷径把块与块之间的静态内存（SRAM）流量压到最低。
:::

::: {.col .fig}
![](../img/arch-inverted-bottleneck.svg){.nostretch width=78%}
:::
:::
:::

::: {.slide title="对照实验：参数对齐与浮点运算对齐（Controlled Benchmark: Parameter-Matched vs. FLOP-Matched）"}
[三方对比]{.kicker}

我们在 $96\times 96$ 的 Fashion-MNIST 上，把 `MiniMobileNet`（$542\text{K}$ 个参数，$50.3\text{M}$ 次乘加）和两个稠密的 VGG 式基线（baseline）做比较：`VGGSmall` 在*参数*上对齐（$584\text{K}$ 个参数，宽度最高到 128），`VGG-style, narrow` 在*乘加*上对齐（$49.1\text{M}$ 次乘加，宽度 $\div 2.8$，$76\text{K}$ 个参数）：

@!efficient-convnets-arithmetic-accuracy-and-time-1

@!efficient-convnets-training-and-comparison-4
:::

::: {.slide title="为何浮点运算少 7.7×，GPU 却只快 2–3.5×（Why 7.7× Fewer FLOPs Yield Only 2–3.5× Faster GPUs）"}
[系统分析：算术强度]{.kicker}

::: {.cols .vc}
::: {.col}
- **参数对齐（`VGGSmall`，385M 次乘加）：** 乘加比 `MiniMobileNet`（$50.3\textrm{M}$）多 $7.7\times$，在 GPU 上却只慢 $2\text{--}3.5\times$（准确率 $93.8\%$ 对 $91.5\%$）。
- **浮点运算对齐（`VGG-style, narrow`，49.1M 次乘加）：** 准确率胜过 `MiniMobileNet`（$93\%$），*而且*跑得更快（时间是 $0.5\text{--}0.8\times$）。
- **屋顶线（roofline）上的瓶颈：** 逐通道 $3 \times 3$ 每次读取只做 $9$ 次乘加，稠密 $3 \times 3$ 则是 $9c_\textrm{o}$。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-arithmetic-intensity-roofline
:::
:::
:::

::: {.slide title="复合缩放与延迟感知的架构搜索（Compound Scaling and Latency-Aware Architecture Search）"}
[EfficientNet 与 EfficientNetV2]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{MACs} \propto d \cdot w^2 \cdot r^2$$

- **复合缩放（Tan 与 Le，2019）：** 每一步 $\phi$ 把 $(d, w, r)$ 按 $(1.2^\phi, 1.1^\phi, 1.15^\phi)$ 缩放，计算量乘以 $\approx 1.92^\phi$。
- **延迟感知的架构搜索（EfficientNetV2）：** 把早期高分辨率的逐通道阶段换成融合的稠密 $3 \times 3$ 卷积，以提高 GPU 上的算术强度。
:::

::: {.col .fig}
@fig:ch07-mcnn-compound-scaling-cube
:::
:::
:::

::: {.slide title="挤压–激励：全局的通道注意力（Squeeze-and-Excitation (SE): Global Channel Attention）"}
[挤压–激励门控]{.kicker}

::: {.cols .vc}
::: {.col}
@cnn-design-squeeze-and-excitation-gates
:::

::: {.col .fig}
@fig:ch07-mcnn-se-channel-gating

- **挤压 $\to$ 激励 $\to$ 重新缩放：** 池化 $(C, H, W) \to (C, 1, 1)$，再跑一个 $C \to C/r \to C$ 的门控多层感知机（$\sigma$），额外乘加 $<0.03\%$。
:::
:::
:::

::: {.slide title="RepVGG：多分支训练，单路径推理（RepVGG: Multi-Branch Training, Single-Path Inference）"}
[结构重参数化]{.kicker}

多分支的残差拓扑在训练时容易优化，而普通的单路径 $3\times 3$ 堆叠在推理时把内存效率和计算效率推到最高。*RepVGG*（Ding 等人，2021）用代数上的融合把两边接起来：

::: {.cols .vc}
::: {.col}
- **训练时的块：** 在 ReLU 之前，把三条并行的、各自做过批量归一化的分支加起来：
  $$\mathbf{Y} = \textrm{ReLU}\bigl(\textrm{BN}_3(\textrm{Conv}_{3\times 3}(\mathbf{X})) + \textrm{BN}_1(\textrm{Conv}_{1\times 1}(\mathbf{X})) + \textrm{BN}_0(\mathbf{X})\bigr)$$
- **部署时的融合：** $\textrm{ReLU}(\cdot)$ 内部的三条分支在推理时都是线性算子，因此在代数上折叠成**一个带偏置的 $3\times 3$ 卷积**，从而去掉两条分支，以及两块仍被占用的激活缓冲区。
:::

::: {.col .fig}
![](../img/arch-repvgg-reparam.svg){.nostretch width=85%}
:::
:::
:::

::: {.slide title="分支融合的三个线性代数步骤（The Three Linear-Algebra Steps of Branch Fusion）"}
[批量归一化的代数折叠，以及卷积核相加]{.kicker}

把训练好的 `RepVGGBlock` 坍缩成一个 $3\times 3$ 层 $(\hat{\mathbf{W}}, \hat{\mathbf{b}})$，对每个输出通道 $o$ 需要三次精确的变换：

::: {.cols .vc}
::: {.col}
- **1. 把推理模式的批量归一化折叠进每一条分支：** 运行统计量 $(\mu_o, \sigma_o^2)$ 与参数 $(\gamma_o, \beta_o)$ 都已冻结：
  $$\hat{\mathbf{W}}_o = \frac{\gamma_o}{\sqrt{\sigma_o^2 + \epsilon}}\,\mathbf{W}_o, \qquad \hat{b}_o = \beta_o + \frac{\gamma_o(b_o - \mu_o)}{\sqrt{\sigma_o^2 + \epsilon}}$$
- **2. 把 $1\times 1$ 和恒等写成 $3\times 3$ 卷积核：** 把 $1\times 1$ 卷积核的每一侧零填充 1 个像素；把通道 $o$ 上的恒等写成一个 $3\times 3$ 卷积核，中心抽头 $(i=o, 1, 1)$ 处为 $1$，其余为 $0$。
- **3. 按线性相加：** $\hat{\mathbf{W}}_{\text{fused}} = \hat{\mathbf{W}}^{(3)} + \hat{\mathbf{W}}^{(1)} + \hat{\mathbf{W}}^{(0)}$，并且 $\hat{\mathbf{b}}_{\text{fused}} = \hat{\mathbf{b}}^{(3)} + \hat{\mathbf{b}}^{(1)} + \hat{\mathbf{b}}^{(0)}$。
:::

::: {.col .fig}
![](../img/arch-repvgg-kernels.svg){.nostretch width=86%}
:::
:::
:::

::: {.slide title="实现分支融合（`fuse_bn` 与 `fuse_block`）（Implementing Branch Fusion (`fuse_bn` and `fuse_block`)）"}
[RepVGG 的融合代码]{.kicker}

把每一条分支的批量归一化折叠进一个 $3\times 3$ 卷积核，再把三个卷积核加进同一个卷积：

@efficient-convnets-fusing-the-branches-1
:::

::: {.slide title="FP32 下的精确等价，以及 INT8 量化的陷阱（Exact FP32 Equivalence vs. The INT8 Quantization Pitfall）"}
[代码核验与部署上的陷阱]{.kicker}

我们实现 `fuse_bn` 和 `fuse_block`，在 `float32` 里核验精确等价，并指出训练后量化的一个关键隐患：

::: {.cols .vc}
::: {.col}
- **精确到 FP32 的舍入（$\sim 10^{-6}$）：** 更新运行统计量并把 $(\gamma, \beta)$ 随机化之后，融合的 $3\times 3$ 层与三分支块的差别在 $10^{-6}$ 以内。
- **陷阱：FP32 等价 $\neq$ 8 位整数（INT8）等价（Chu 等人，2024）：** $\hat{\mathbf{W}}_{\text{fused}}$ 的中心抽头把三条各自归一化、尺度相差极大的分支加在一起（$\gamma_o / \sqrt{\sigma_o^2 + \epsilon}$），融合后的权重就会出现重尾的离群值（outlier）。朴素的 8 位均匀量化（uniform quantization）（256 个箱）让融合后的 RepVGG-B0 在 ImageNet 上从 **$75.1\%$ 跌到 $40.2\%$**（可以靠量化感知训练（quantization-aware training, QAT），或对分支尺度做正则化，再挽回）。
:::

::: {.col .fig}
@!efficient-convnets-fusing-the-branches-2
:::
:::
:::

::: {.slide title="概念检查：可分离的节省、挤压–激励的代价，以及批量归一化折叠（Concept Check: Separable Savings, SE Cost & BN Folding）"}
[概念检查]{.kicker}

请完成下面三项定量的效率检查：

1. **可分离的 $7\times 7$ 能省多少：** 在 ConvNeXt（§{sec_convnext}）里，一个块在宽度 $c_{\textrm{i}} = c_{\textrm{o}} = 96$ 上先做 $7\times 7$ 逐通道卷积，再做 $1\times 1$ 卷积。这一对深度可分离卷积，比 $c = 96$ 处的稠密 $7\times 7$ 卷积便宜多少倍？
2. **挤压–激励的开销：** 在一个有 $c = 256$ 个通道、分辨率为 $14\times 14$ 的阶段上，比较挤压–激励门控（$r = 4$）与一次稠密 $3\times 3$ 卷积（$256 \to 256$）的乘加。
3. **手工折叠批量归一化：** 一个不带偏置的卷积通道（$b_o = 0$），卷积核为 $\mathbf{W}_o$，后面的批量归一化有运行均值 $\mu_o = 0.5$、运行方差 $\sigma_o^2 + \epsilon = 0.25$、缩放 $\gamma_o = 1$、偏移 $\beta_o = 0$。折叠后的卷积核 $\hat{\mathbf{W}}_o$ 和偏置 $\hat{b}_o$ 是什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 削减比是 $1/c_{\textrm{o}} + 1/k^2 = 1/96 + 1/49 \approx 0.0308$，因此**便宜 $32.4\times$**（随着 $c_{\textrm{o}}$ 增大，趋近 $49\times$）。
2. **挤压–激励门控：** $2 c^2 / r = 2(256^2)/4 = 32{,}768$ 次乘加（作用在一个 $1\times 1$ 的池化向量上）。**稠密的 $3\times 3$ 卷积：** $14^2 \cdot 9 \cdot 256^2 \approx 115.6\text{M}$ 次乘加。挤压–激励门控只增加 **$0.028\%$** 的算术开销。
3. 缩放因子 $\gamma_o / \sqrt{\sigma_o^2 + \epsilon} = 1 / \sqrt{0.25} = 2$。因此 $\hat{\mathbf{W}}_o = 2\mathbf{W}_o$，并且 $\hat{b}_o = 0 + 2(0 - 0.5) = -1$。
:::
:::

::: {.slide title="小结：高效卷积网络的要点（Summary: Key Takeaways on Efficient Convnets）"}
[小结]{.kicker}

| 技术 | 数学形式或结构形式 | 效率上的收益，以及实际中要留心的地方 |
|:--|:--|:--|
| **深度可分离卷积** | 逐通道 $k\times k$（$g=c_{\textrm{i}}$）+ 逐点 $1\times 1$（$c_{\textrm{i}}\to c_{\textrm{o}}$） | 把权重和乘加削到 $1/c_{\textrm{o}} + 1/k^2$（$\approx 1/9$，对应 $3\times 3$），但逐通道这一步的算术强度低（每次读取 $9$ 次乘加） |
| **倒置瓶颈（MBConv）** | 细的残差（$c$）$\to$ $1\times 1$（$tc$）$\to$ $\text{DW } 3\times 3$（$tc$）$\to$ 线性的 $1\times 1$（$c$） | 让块与块之间的张量在静态内存里保持很细；省掉最后的 ReLU，以免窄瓶颈里出现秩坍缩（rank collapse） |
| **复合缩放** | $(d, w, r) \leftarrow (\alpha^\phi d, \beta^\phi w, \gamma^\phi r)$，且 $\alpha\beta^2\gamma^2 \approx 2$ | 同时平衡感受野、特征容量和图像细节（EfficientNet） |
| **挤压–激励** | $\mathbf{X} \odot \sigma(\mathbf{W}_2\,\textrm{ReLU}(\mathbf{W}_1\,\textrm{GAP}(\mathbf{X})))$ | 用 $2c^2/r$ 个权重和 $<0.1\%$ 的浮点运算次数，做全局的通道注意力 |
| **RepVGG 的重参数化** | 把 $\textrm{BN}$ 折叠进 $3\times 3, 1\times 1, \mathbf{I}$ 各分支，再加总成一个 $3\times 3$ 卷积 | 训练时有多分支的可训练性（trainability），推理时有单路径的 FP32 速度；做 INT8 量化时要控制各分支的尺度 |
:::

