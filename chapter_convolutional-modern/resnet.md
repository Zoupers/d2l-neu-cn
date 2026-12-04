```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 残差网络（Residual Networks）
:label:`sec_resnet`

到目前为止，在 ImageNet 上，更深的网络始终意味着更高的准确率（accuracy）：从 AlexNet 的 8 层（layer）到 GoogLeNet 的 22 层。批量归一化（batch normalization, BatchNorm）（:numref:`sec_batch_norm`）似乎也扫清了把深度（depth）再往上加的最后一道障碍。人们自然会预期，继续堆叠更多的层，训练误差（training error）会继续下降，最坏也不过是到过拟合（overfitting）出现为止。然而，当 :citet:`He.Zhang.Ren.ea.2016` 加大深度、去训练*普通网络*（plain network）——也就是带批量归一化和修正线性单元（rectified linear unit, ReLU）的 VGG 风格卷积（convolution）堆叠——以检验这一直觉时，他们看到的恰恰相反。在 CIFAR-10 上，56 层普通网络收尾时的*训练*误差，明显高于 20 层网络。它连训练集（training set）都拟合得更差，因此这种*退化*（degradation）并不是过拟合，而是一次优化失败（optimization failure）。谜题很尖锐：原则上，56 层网络完全可以照抄 20 层的解，并在余下的 36 层上做恒等映射（identity mapping），从而保证训练损失（training loss）至少一样低。为什么随机梯度下降（stochastic gradient descent, SGD）找不到这样的解？又该怎样重新设计这个构件（building block），才能让它找得到？

*残差网络*（residual network, ResNet）用一种看似简单的重参数化（reparameterization）解开这个悖论（paradox）。它不再要求每一块从零学出完整的输出变换。残差块（residual block）在输入上加一个学到的修正——把这一修正驱向零，就立刻恢复恒等映射。这一条捷径（shortcut）打开了前所未有的深度。在 ImageNet 上，34 层普通网络落后于 18 层普通网络；34 层 ResNet 却比它对应的 18 层网络高出将近三个百分点，152 层 ResNet 赢得了 2015 年的 ImageNet 竞赛。

本节先用嵌套（nested）的函数类（function class）来框定深度，并设计残差块。接着在 Fashion-MNIST 上并排训练 20 层和 56 层的普通网络与残差网络，直接复现退化：看着它出现，也看着它消失。然后组装并训练 ResNet-18，最后以两个影响很大的后继收尾：*ResNeXt* 用分组卷积（grouped convolution），在开销相当时把块加宽；*DenseNet* 则把特征图（feature map）拼接（concatenation）起来，而不是相加。

```{.python .input #resnet-residual-networks-resnet-and-resnext}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #resnet-residual-networks-resnet-and-resnext}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #resnet-residual-networks-resnet-and-resnext}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #resnet-residual-networks-resnet-and-resnext}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 函数类与深度（Function Classes and Depth）

考虑某个架构（architecture）的*函数类* $\mathcal{F}$，也就是参数（parameter）变动时它所能实现的全部输入–输出映射。更大的架构 $\mathcal{F}'$ 在什么时候保证含有一个训练损失至少和 $\mathcal{F}$ 中最好者一样低的解？只要这些类是*嵌套*的，$\mathcal{F} \subseteq \mathcal{F}'$（:numref:`fig_functionclasses`）。若 $\mathcal{F} \not\subseteq \mathcal{F}'$，更大的类也可能漂离目标 $f^*$。

![逐步变大的函数类。左侧各类并不嵌套：更大的类不必含有更小的类里的函数，也不必更靠近目标 $f^*$。右侧每一类都含有前面的类，因此随着类变大，能取到的最好函数只会更好。](../img/functionclasses.svg)
:label:`fig_functionclasses`

只要新加的那一层能够表示恒等映射 $f(\mathbf{x}) = \mathbf{x}$，加一层就会让函数类嵌套起来。普通块（plain block）$\mathbf{x} \mapsto \textrm{ReLU}(\textrm{BN}(\mathbf{W}\mathbf{x} + \mathbf{b}))$ 在非负输入上*能够*表示恒等映射，所以普通网络本来就落在 :numref:`fig_functionclasses` 右侧那幅嵌套的图里——它们的退化不是容量（capacity）不够，而是优化失败：随机梯度下降很难穿过几十个非线性（nonlinear）层去逼近恒等映射。残差块把这一层重新参数化，使恒等映射落在原点 $g(\mathbf{x}) = 0$，也就是残差支路（branch）的权重（weight）全部为零的地方。

## 残差块（Residual Blocks）
:label:`subsec_residual-blks`

残差块（:numref:`fig_residual_block`）不直接学习目标映射 $f(\mathbf{x})$，而是学习*残差* $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$，再经一条捷径（或者说*跳跃连接*（skip connection））把输入加回去，输出 $\mathbf{x} + g(\mathbf{x})$。要把这一块驱成恒等映射，只需把 $g$ 的最后一层清成零。

![普通块（左）必须直接学习映射 $f(\mathbf{x})$。残差块（右）学习残差映射 $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$，再把输入加回去，因此恒等映射 $f(\mathbf{x}) = \mathbf{x}$ 对应 $g(\mathbf{x}) = 0$。](../img/arch-residual-concept.svg)
:label:`fig_residual_block`

捷径也改变梯度（gradient）的走向。两个叠放的块 $\mathbf{x}_1 = \mathbf{x}_0 + g_1(\mathbf{x}_0)$ 与 $\mathbf{x}_2 = \mathbf{x}_1 + g_2(\mathbf{x}_1)$，其雅可比矩阵（Jacobian）$\partial \mathbf{x}_2 / \partial \mathbf{x}_0 = (\mathbf{I} + \partial g_2 / \partial \mathbf{x}_1)(\mathbf{I} + \partial g_1 / \partial \mathbf{x}_0)$ 展开成单位矩阵（identity matrix）$\mathbf{I}$ 加上各支路项，于是损失梯度到达前面的块时，不必乘遍每一个中间权重矩阵。（从连续时间看，$\mathbf{x}_{l+1} = \mathbf{x}_l + g_l(\mathbf{x}_l)$ 是常微分方程（ordinary differential equation, ODE）$\dot{\mathbf{x}} = g(\mathbf{x}, t)$ 的单位步长 Euler 离散化（Euler discretization），见 :numref:`sec_mdl-neural-odes-cnf`。）

人们很容易以为，普通网络退化是因为梯度消失（vanishing gradient）。其实没有：:citet:`He.Zhang.Ren.ea.2016` 验证过，带批量归一化的普通网络在每一个深度上梯度范数（gradient norm）都是健康的。真正失败的地方更细，后来的研究给出两个互补的说明。在很深的普通网络里，邻近输入上的梯度会随深度去相关（decorrelate），直到像白噪声（white noise），随机梯度下降于是没有一个一致的方向可走；有了捷径，这种相关衰减得慢得多 :cite:`Balduzzi.Frean.Leary.ea.2017`。从权重一侧看，深层普通网络的损失曲面（loss surface）粗糙而混乱，捷径则让它在极小点（minimizer）附近保持光滑 :cite:`Li.Xu.Taylor.ea.2018`。上面的雅可比矩阵说明了原因。把因子 $\mathbf{I} + \partial g_l / \partial \mathbf{x}_{l-1}$ 在 $L$ 个块上展开，乘积是对 $2^L$ 条路径求和，梯度大部分沿着短路径流动，因此 ResNet 训练起来像是一批相当浅的网络组成的集成（ensemble） :cite:`Veit.Wilber.Belongie.2016`。从这样的集成里拿掉单独一块，损害很小；:numref:`sec_training_recipes` 的随机深度（stochastic depth）正是把这件事做成了正则化项（regularizer）。

具体地说，ResNet 的基本 `Residual` 块叠放两个不带偏置（bias）的 $3 \times 3$ 卷积，配上批量归一化和中间一个 ReLU，把捷径输入 $\mathbf{x}$ 加到第二个批量归一化的输出上，再施以最后的 ReLU。令第二个批量归一化的 $\gamma = \beta = 0$，这条支路就被清成零，并在非负输入上恢复 $\textrm{ReLU}(\mathbf{x}) = \mathbf{x}$。大规模配方（recipe）把这一点用作初始化（initialization）：每条残差支路最后的 $\gamma$ 都从 0 开始，于是第一步每一块都是恒等映射，深层网络一开始像一个浅层网络那样训练，各支路再逐渐长出来 :cite:`Goyal.Dollar.Girshick.ea.2017,He.Zhang.Zhang.ea.2019`。我们的网络足够浅，用默认的 $\gamma = 1$ 就能训练，因此保留这个默认值。每当 `use_1x1conv=True` 或 `strides != 1` 改变通道（channel）宽度或空间分辨率（resolution），捷径就施加步幅（stride）与之相配的一乘一卷积（1×1 convolution）和批量归一化，使加法有定义。

```{.python .input #resnet-residual-blocks-1}
%%tab mxnet
class Residual(nn.HybridBlock):  #@save
    """The Residual block of ResNet models."""
    def __init__(self, num_channels, use_1x1conv=False, strides=1):
        super().__init__()
        # No conv biases: the batch normalization after each conv removes them
        self.conv1 = nn.Conv2D(num_channels, kernel_size=3, padding=1,
                               strides=strides, use_bias=False)
        self.conv2 = nn.Conv2D(num_channels, kernel_size=3, padding=1,
                               use_bias=False)
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or strides != 1:
            self.conv3 = nn.Conv2D(num_channels, kernel_size=1,
                                   strides=strides, use_bias=False)
            self.bn3 = nn.BatchNorm()
        else:
            self.conv3 = None
        self.bn1 = nn.BatchNorm()
        self.bn2 = nn.BatchNorm()

    def forward(self, X):
        Y = npx.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3:
            X = self.bn3(self.conv3(X))
        return npx.relu(Y + X)
```

```{.python .input #resnet-residual-blocks-1}
%%tab pytorch
class Residual(nn.Module):  #@save
    """The Residual block of ResNet models."""
    def __init__(self, num_channels, use_1x1conv=False, strides=1):
        super().__init__()
        # No conv biases: the batch normalization after each conv removes them
        self.conv1 = nn.LazyConv2d(num_channels, kernel_size=3, padding=1,
                                   stride=strides, bias=False)
        self.conv2 = nn.LazyConv2d(num_channels, kernel_size=3, padding=1,
                                   bias=False)
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or strides != 1:
            self.conv3 = nn.LazyConv2d(num_channels, kernel_size=1,
                                       stride=strides, bias=False)
            self.bn3 = nn.LazyBatchNorm2d()
        else:
            self.conv3 = None
        self.bn1 = nn.LazyBatchNorm2d()
        self.bn2 = nn.LazyBatchNorm2d()

    def forward(self, X):
        Y = F.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3:
            X = self.bn3(self.conv3(X))
        Y += X
        return F.relu(Y)
```

```{.python .input #resnet-residual-blocks-1}
%%tab tensorflow
class Residual(tf.keras.Model):  #@save
    """The Residual block of ResNet models."""
    def __init__(self, num_channels, use_1x1conv=False, strides=1):
        super().__init__()
        # He initialization, one initializer instance per layer
        he = lambda: tf.keras.initializers.VarianceScaling(
            2.0, 'fan_in', 'untruncated_normal')
        # No conv biases: the batch normalization after each conv removes
        # them. conv1 pads 1 on every side: 'same' pads only right and bottom
        # when the stride is 2 and the sizes are even
        self.conv1 = tf.keras.Sequential([
            tf.keras.layers.ZeroPadding2D(1),
            tf.keras.layers.Conv2D(num_channels, kernel_size=3,
                                   strides=strides, use_bias=False,
                                   kernel_initializer=he())])
        self.conv2 = tf.keras.layers.Conv2D(num_channels, kernel_size=3,
            padding='same', use_bias=False, kernel_initializer=he())
        # Running averages decay 0.9 and epsilon 1e-5 (the Keras defaults are
        # 0.99 and 1e-3)
        bn = lambda: tf.keras.layers.BatchNormalization(momentum=0.9,
                                                        epsilon=1e-5)
        self.conv3 = None
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or strides != 1:
            self.conv3 = tf.keras.layers.Conv2D(num_channels, kernel_size=1,
                strides=strides, use_bias=False, kernel_initializer=he())
            self.bn3 = bn()
        self.bn1, self.bn2 = bn(), bn()

    def call(self, X):
        Y = tf.keras.activations.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3 is not None:
            X = self.bn3(self.conv3(X))
        Y += X
        return tf.keras.activations.relu(Y)
```

```{.python .input #resnet-residual-blocks-1}
%%tab jax
class Residual(nnx.Module):  #@save
    """The Residual block of ResNet models."""
    def __init__(self, num_channels, use_1x1conv=False, strides=(1, 1),
                 in_channels=None, rngs=None):
        in_channels = num_channels if in_channels is None else in_channels
        strides = (strides, strides) if isinstance(strides, int) else strides
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        # He initialization; no conv biases, since the batch normalization
        # after each conv removes them
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        # padding=1 on every side: 'SAME' pads only right and bottom when the
        # stride is 2 and the sizes are even
        self.conv1 = nnx.Conv(in_channels, num_channels, kernel_size=(3, 3),
                              padding=1, strides=strides, use_bias=False,
                              kernel_init=he, rngs=rngs)
        self.conv2 = nnx.Conv(num_channels, num_channels, kernel_size=(3, 3),
                              padding='same', use_bias=False,
                              kernel_init=he, rngs=rngs)
        # Running averages decay 0.9 and a two-pass variance (the Flax
        # defaults are 0.99 and a one-pass variance)
        bn = lambda: nnx.BatchNorm(num_channels, momentum=0.9,
                                   use_fast_variance=False, rngs=rngs)
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or any(s != 1 for s in strides):
            self.conv3 = nnx.Conv(in_channels, num_channels,
                                  kernel_size=(1, 1), strides=strides,
                                  use_bias=False, kernel_init=he, rngs=rngs)
            self.bn3 = bn()
        else:
            self.conv3 = None
        self.bn1, self.bn2 = bn(), bn()

    def __call__(self, X):
        Y = nnx.relu(self.bn1(self.conv1(X)))
        Y = self.bn2(self.conv2(Y))
        if self.conv3:
            X = self.bn3(self.conv3(X))
        Y += X
        return nnx.relu(Y)
```

:begin_tab:`jax`
NNX 的层在构造时就要知道输入通道数，因此 JAX 的 `Residual` 接受 `in_channels`，默认值是 `num_channels`。
:end_tab:

:numref:`fig_resnet_block` 画出两种配置。传入 `use_1x1conv=True`，或把步幅设成大于 1，就会打开右侧的投影捷径（projection shortcut）。

![ResNet 块的两种变体：输入与输出形状（shape）一致时走恒等捷径（identity shortcut）（左）；捷径上则放一个 $1 \times 1$ 卷积和批量归一化，用来调整通道与分辨率，使加法有定义（右）。](../img/arch-resnet-block.svg)
:label:`fig_resnet_block`

下面核验输出形状。输入与输出通道数一致、步幅为 1 时，这一块保持张量（tensor）形状 `(4, 3, 6, 6)`。

```{.python .input #resnet-residual-blocks-2}
%%tab mxnet
blk = Residual(3)
blk.initialize()
X = d2l.randn(4, 3, 6, 6)
blk(X).shape
```

```{.python .input #resnet-residual-blocks-2}
%%tab pytorch
blk = Residual(3)
X = d2l.randn(4, 3, 6, 6)
blk(X).shape
```

```{.python .input #resnet-residual-blocks-2}
%%tab tensorflow
blk = Residual(3)
X = d2l.normal((4, 6, 6, 3))
blk(X).shape
```

```{.python .input #resnet-residual-blocks-2}
%%tab jax
blk = Residual(3)
X = jax.random.normal(d2l.get_key(), (4, 6, 6, 3))
blk(X).shape
```

令 `num_channels=6`、`use_1x1conv=True`、`strides=2`，通道数加倍，高度和宽度同时减半——这正是下面 ResNet 第 2、第 3、第 4 阶段（stage）开头的那个下采样（downsampling）块。

```{.python .input #resnet-residual-blocks-3}
%%tab mxnet
blk = Residual(6, use_1x1conv=True, strides=2)
blk.initialize()
blk(X).shape
```

```{.python .input #resnet-residual-blocks-3}
%%tab pytorch
blk = Residual(6, use_1x1conv=True, strides=2)
blk(X).shape
```

```{.python .input #resnet-residual-blocks-3}
%%tab tensorflow
blk = Residual(6, use_1x1conv=True, strides=2)
blk(X).shape
```

```{.python .input #resnet-residual-blocks-3}
%%tab jax
blk = Residual(6, use_1x1conv=True, strides=(2, 2), in_channels=3)
blk(X).shape
```

## 普通网络与残差网络的对照（Plain and Residual Networks Compared）
:label:`subsec_plain_residual`

能不能在 Fashion-MNIST 上直接复现退化，并看着残差捷径把它消掉？为了做一次干净的对照实验（controlled experiment），我们搭两个网络族，它们*唯一*的差别是有没有捷径连接。把 :citet:`He.Zhang.Ren.ea.2016` 的 CIFAR-10 设计改到 Fashion-MNIST 原生的 $28 \times 28$ 图像上，深层训练仍然很快。*普通块*逐层照搬 `Residual`，只是没有那一次旁路（bypass）相加：两个 $3 \times 3$ 卷积，每一个后面都接批量归一化和 ReLU。

```{.python .input #resnet-plain-and-residual-networks-compared-1}
%%tab mxnet
def plain_block(num_channels, strides=1):
    """The layers of `Residual` without the shortcut."""
    blk = nn.HybridSequential()
    blk.add(nn.Conv2D(num_channels, kernel_size=3, padding=1,
                      strides=strides, use_bias=False),
            nn.BatchNorm(), nn.Activation('relu'),
            nn.Conv2D(num_channels, kernel_size=3, padding=1, use_bias=False),
            nn.BatchNorm(), nn.Activation('relu'))
    return blk
```

```{.python .input #resnet-plain-and-residual-networks-compared-1}
%%tab pytorch
def plain_block(num_channels, strides=1):
    """The layers of `Residual` without the shortcut."""
    return nn.Sequential(
        nn.LazyConv2d(num_channels, kernel_size=3, padding=1, stride=strides,
                      bias=False), nn.LazyBatchNorm2d(), nn.ReLU(),
        nn.LazyConv2d(num_channels, kernel_size=3, padding=1, bias=False),
        nn.LazyBatchNorm2d(), nn.ReLU())
```

```{.python .input #resnet-plain-and-residual-networks-compared-1}
%%tab tensorflow
def he_init():  # He initialization; Keras needs one instance per layer
    return tf.keras.initializers.VarianceScaling(2.0, 'fan_in',
                                                 'untruncated_normal')

def plain_block(num_channels, strides=1):
    """The layers of `Residual` without the shortcut."""
    bn = lambda: tf.keras.layers.BatchNormalization(momentum=0.9,
                                                    epsilon=1e-5)
    return tf.keras.Sequential([
        tf.keras.layers.ZeroPadding2D(1),  # Pad every side, as in Residual
        tf.keras.layers.Conv2D(num_channels, kernel_size=3, strides=strides,
                               use_bias=False, kernel_initializer=he_init()),
        bn(), tf.keras.layers.ReLU(),
        tf.keras.layers.Conv2D(num_channels, kernel_size=3, padding='same',
                               use_bias=False, kernel_initializer=he_init()),
        bn(), tf.keras.layers.ReLU()])
```

```{.python .input #resnet-plain-and-residual-networks-compared-1}
%%tab jax
def plain_block(num_channels, strides, in_channels, rngs):
    """The layers of `Residual` without the shortcut."""
    he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
    bn = lambda: nnx.BatchNorm(num_channels, momentum=0.9,
                               use_fast_variance=False, rngs=rngs)
    return nnx.Sequential(
        nnx.Conv(in_channels, num_channels, kernel_size=(3, 3), padding=1,
                 strides=strides, use_bias=False, kernel_init=he, rngs=rngs),
        bn(), nnx.relu,
        nnx.Conv(num_channels, num_channels, kernel_size=(3, 3), padding=1,
                 use_bias=False, kernel_init=he, rngs=rngs),
        bn(), nnx.relu)
```

每个网络都以一个 16 通道的 $3 \times 3$ 卷积、批量归一化和 ReLU 开头，接着是三个阶段，各有 $n$ 个块，通道数为 16、32 和 64（第 2、第 3 阶段的第一个块以步幅 2 下采样），最后是全局平均池化（global average pooling）和一个线性分类器（linear classifier）。把茎（stem）、每个块里的两个卷积和线性头（head）算进去，总共 $6n + 2$ 层：$n = 3$ 时 20 层，$n = 9$ 时 56 层。把 `plain_block` 或 `Residual` 作为 `block` 传入，就得到这一对互相对应的网络。和前面一样，全部权重用 He 初始化（He initialization）（:numref:`subsec_he_init`），并用峰值学习率（learning rate）为 0.1 的 `d2l.cosine_warmup`（:numref:`sec_alexnet`）来训练。这个学习率在 :numref:`sec_blocks` 里会让未经归一化（normalization）的网络失稳，这里则因为每个卷积之后都有批量归一化（:numref:`sec_batch_norm`）而训练平稳。

```{.python .input #resnet-plain-and-residual-networks-compared-2}
%%tab mxnet
class DeepNet(d2l.Classifier):
    """6n + 2 layers: a 3x3 stem, three stages of n blocks, a linear head."""
    def __init__(self, block, n, lr=0.1, num_steps=2345, num_classes=10):
        super().__init__()
        self.save_hyperparameters(ignore=['block'])
        self.net = nn.HybridSequential()
        self.net.add(nn.Conv2D(16, kernel_size=3, padding=1, use_bias=False),
                     nn.BatchNorm(), nn.Activation('relu'))
        for i, num_channels in enumerate((16, 32, 64)):
            for j in range(n):  # The first block of stages 2 and 3 downsamples
                strides = 2 if i > 0 and j == 0 else 1
                self.net.add(block(num_channels, strides=strides))
        self.net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
        self.net.initialize(init.MSRAPrelu('in', 0))  # He initialization
        self.net.hybridize()  # Compile the network into one graph

    def configure_optimizers(self):
        # MXNet counts the steps from 1
        schedule = lambda t: self.lr * d2l.cosine_warmup(
            t - 1, self.num_steps, self.num_steps // 10)
        return gluon.Trainer(self.collect_params(), 'sgd', {
            'learning_rate': None, 'lr_scheduler': schedule})
```

```{.python .input #resnet-plain-and-residual-networks-compared-2}
%%tab pytorch
class DeepNet(d2l.Classifier):
    """6n + 2 layers: a 3x3 stem, three stages of n blocks, a linear head."""
    def __init__(self, block, n, lr=0.1, num_steps=2345, num_classes=10):
        super().__init__()
        self.save_hyperparameters(ignore=['block'])
        layers = [nn.LazyConv2d(16, kernel_size=3, padding=1, bias=False),
                  nn.LazyBatchNorm2d(), nn.ReLU()]
        for i, num_channels in enumerate((16, 32, 64)):
            for j in range(n):  # The first block of stages 2 and 3 downsamples
                strides = 2 if i > 0 and j == 0 else 1
                layers.append(block(num_channels, strides=strides))
        layers += [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                   nn.LazyLinear(num_classes)]
        self.net = nn.Sequential(*layers)

    def weight_init(self, module):
        # The Trainer calls this after the first minibatch fixed the shapes
        if type(module) in (nn.Linear, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')  # He
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def configure_optimizers(self):
        optim = torch.optim.SGD(self.parameters(), lr=self.lr)
        schedule = torch.optim.lr_scheduler.LambdaLR(optim, lambda t: (
            d2l.cosine_warmup(t, self.num_steps, self.num_steps // 10)))
        return optim, schedule  # The Trainer steps it after every minibatch
```

```{.python .input #resnet-plain-and-residual-networks-compared-2}
%%tab tensorflow
class DeepNet(d2l.Classifier):
    """6n + 2 layers: a 3x3 stem, three stages of n blocks, a linear head."""
    def __init__(self, block, n, lr=0.1, num_steps=2345, num_classes=10):
        super().__init__()
        self.save_hyperparameters(ignore=['block'])
        self.net = tf.keras.Sequential([
            tf.keras.layers.Conv2D(16, kernel_size=3, padding='same',
                use_bias=False, kernel_initializer=he_init()),
            tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
            tf.keras.layers.ReLU()])
        for i, num_channels in enumerate((16, 32, 64)):
            for j in range(n):  # The first block of stages 2 and 3 downsamples
                strides = 2 if i > 0 and j == 0 else 1
                self.net.add(block(num_channels, strides=strides))
        self.net.add(tf.keras.layers.GlobalAvgPool2D())
        self.net.add(tf.keras.layers.Dense(num_classes,
                                           kernel_initializer=he_init()))

    def configure_optimizers(self):
        schedule = lambda: self.lr * d2l.cosine_warmup(
            optim.iterations, self.num_steps, self.num_steps // 10)
        optim = tf.keras.optimizers.SGD(schedule)
        return optim
```

```{.python .input #resnet-plain-and-residual-networks-compared-2}
%%tab jax
class DeepNet(d2l.Classifier):
    """6n + 2 layers: a 3x3 stem, three stages of n blocks, a linear head."""
    def __init__(self, block, n, lr=0.1, num_steps=2345, num_classes=10,
                 rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['block', 'rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        # Fashion-MNIST images have one channel
        layers = [nnx.Conv(1, 16, kernel_size=(3, 3), padding=1,
                           use_bias=False, kernel_init=he, rngs=rngs),
                  nnx.BatchNorm(16, momentum=0.9, use_fast_variance=False,
                                rngs=rngs), nnx.relu]
        in_channels = 16
        for i, num_channels in enumerate((16, 32, 64)):
            for j in range(n):  # The first block of stages 2 and 3 downsamples
                strides = 2 if i > 0 and j == 0 else 1
                layers.append(block(num_channels, strides=strides,
                                         in_channels=in_channels, rngs=rngs))
                in_channels = num_channels
        layers += [global_avg_pool,
                   nnx.Linear(64, num_classes, kernel_init=he, rngs=rngs)]
        self.net = nnx.Sequential(*layers)

    def configure_optimizers(self):
        return optax.sgd(lambda t: self.lr * d2l.cosine_warmup(
            t, self.num_steps, self.num_steps // 10))

def global_avg_pool(X):  # Average over height and width (NHWC)
    return X.mean(axis=(1, 2))
```

:begin_tab:`mxnet`
`init.MSRAPrelu('in', 0)` 是 MXNet 里 He 初始化的名字。网络由 `HybridBlock` 搭成，`hybridize()` 把它编译成单独一张计算图（computational graph），MXNet 跑起来比一次执行一个算子（operator）快上好几倍。
:end_tab:

:begin_tab:`pytorch`
和 :numref:`sec_lenet` 里的 LeNet 一样，`Trainer` 会在第一个小批量（minibatch）把延迟层（lazy layer）的形状固定下来之后，调用模型（model）的 `weight_init` 一次。它对每一个卷积层（convolutional layer）和全连接层（fully connected layer）做 He 初始化（`kaiming_normal_`），包括 `Residual` 块里面的那些层。
:end_tab:

:begin_tab:`tensorflow`
`VarianceScaling(2.0, 'fan_in', 'untruncated_normal')` 就是 He 初始化。没有随机种子（seed）的 Keras 初始化器，一旦同一个实例被共用，就会重复自己的取值，所以每一层都要拿到自己的一份；`Residual` 在内部也是这样做的。
:end_tab:

:begin_tab:`jax`
NNX 的层在构造时就把权重抽出来，因此每一层，包括 `Residual` 内部的层，都把 He 初始化（`variance_scaling(2.0, 'fan_in', 'normal')`）当作自己的 `kernel_init`。
:end_tab:

四种配置全部训练（20 层与 56 层，普通网络对残差网络），各五轮（epoch），批量（batch）大小 128，并记下完整的训练历史。

```{.python .input #resnet-plain-and-residual-networks-compared-3}
data = d2l.FashionMNIST(batch_size=128)
num_steps = 5 * len(data.train_dataloader())
history = {}
for name, block in (('plain', plain_block), ('residual', Residual)):
    for n in (3, 9):
        model = DeepNet(block, n, lr=0.1, num_steps=num_steps)
        trainer = d2l.Trainer(max_epochs=5, num_gpus=1)
        trainer.board.display = False  # We plot the losses ourselves
        trainer.fit(model, data)
        history[f'{name}, {6 * n + 2} layers'] = trainer.history
```

把四条训练损失曲线叠到同一张图上，纵轴取对数（logarithmic）（20 层为蓝，56 层为红；普通网络为虚线，残差网络为实线）。

```{.python .input #resnet-plain-and-residual-networks-compared-4}
d2l.plot(list(range(1, 6)), [h['train_loss'] for h in history.values()],
         'epoch', 'training loss', legend=list(history), yscale='log',
         fmts=('b--', 'r--', 'b-', 'r-'))
```

也查看 `history` 里最后一轮记下的 `train_loss` 和 `val_acc`，四种 20 层与 56 层的配置都看。

```{.python .input #resnet-plain-and-residual-networks-compared-5}
{name: (round(h['train_loss'][-1], 3), round(h['val_acc'][-1], 3))
 for name, h in history.items()}  # Training loss, validation accuracy
```

退化在普通网络里十分清楚。56 层普通网络的训练损失收在大约 0.25--0.30，高于 20 层普通网络的约 0.20，而且每一轮都严格*高于*较浅的那条曲线。它的训练损失更差，过拟合因此被排除。打开残差捷径之后，次序完全倒过来：56 层残差网络降到大约 0.15--0.17，胜过两个 20 层网络（有没有捷径，它们都结束在 0.19 附近）。20 层时捷径几乎看不出来；到了 56 层，多出来的这 36 层是妨碍优化还是改进优化，就由捷径决定。这四次运行只改了深度和捷径连接，捷径无疑就是原因。验证准确率（validation accuracy）更温和地映出同一模式：56 层普通网络落在 88--90%，另外三个在五轮之后紧紧聚在 90.5--91.5% 附近。

## ResNet-18

### 茎、阶段与头（Stem, Stages, and Head）

在完整的 ImageNet 尺度上，ResNet 采用 GoogLeNet 确立的茎–主体（body）–头架构（:numref:`sec_googlenet`）。它的*茎*以一个 64 通道、步幅为 2 的 $7 \times 7$ 卷积开头，接着是批量归一化、ReLU，以及步幅为 2 的 $3 \times 3$ 最大池化（max-pooling），空间尺寸立刻降到原来的四分之一。下面的 `ResNet.stem` 构建的就是这个入口模块。

```{.python .input #resnet-resnet-model-1}
%%tab mxnet
class ResNet(d2l.Classifier):
    def stem(self):
        net = nn.HybridSequential()
        net.add(nn.Conv2D(64, kernel_size=7, strides=2, padding=3,
                          use_bias=False),
                nn.BatchNorm(), nn.Activation('relu'),
                nn.MaxPool2D(pool_size=3, strides=2, padding=1))
        return net
```

```{.python .input #resnet-resnet-model-1}
%%tab pytorch
class ResNet(d2l.Classifier):
    def stem(self):
        return nn.Sequential(
            nn.LazyConv2d(64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.LazyBatchNorm2d(), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1))

    weight_init = DeepNet.weight_init  # He initialization
```

```{.python .input #resnet-resnet-model-1}
%%tab tensorflow
class ResNet(d2l.Classifier):
    def stem(self):
        return tf.keras.models.Sequential([
            tf.keras.layers.ZeroPadding2D(3),  # Pad every side
            tf.keras.layers.Conv2D(64, kernel_size=7, strides=2,
                                   use_bias=False,
                                   kernel_initializer=he_init()),
            tf.keras.layers.BatchNormalization(momentum=0.9, epsilon=1e-5),
            tf.keras.layers.Activation('relu'),
            tf.keras.layers.ZeroPadding2D(1),  # Zeros are safe after a ReLU
            tf.keras.layers.MaxPool2D(pool_size=3, strides=2)])
```

```{.python .input #resnet-resnet-model-1}
%%tab jax
class ResNet(d2l.Classifier):
    def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10,
                 in_channels=1, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.net = self.create_net(in_channels, rngs)

    def stem(self, in_channels, rngs):
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        return nnx.Sequential(
            nnx.Conv(in_channels, 64, kernel_size=(7, 7), strides=(2, 2),
                     padding=3, use_bias=False, kernel_init=he, rngs=rngs),
            nnx.BatchNorm(64, momentum=0.9, use_fast_variance=False,
                          rngs=rngs), nnx.relu, max_pool)

def max_pool(X):  # 3x3 windows, stride 2, padding 1 on every side
    return nnx.max_pool(X, window_shape=(3, 3), strides=(2, 2),
                        padding=((1, 1), (1, 1)))
```

*主体*由四个*阶段*组成，每个阶段在固定的通道宽度上堆 `num_residuals` 个残差块。茎已经把输入的空间分辨率降到四分之一，因此第 1 阶段保持原分辨率和 64 个通道；其后每个阶段都以一个步幅为 2 的投影块开头，高度和宽度减半，通道数加倍。`stage` 方法构造的就是这样一个阶段。

```{.python .input #resnet-resnet-model-2}
%%tab mxnet
@d2l.add_to_class(ResNet)
def stage(self, num_residuals, num_channels, first_block=False):
    blk = nn.HybridSequential()
    for i in range(num_residuals):
        if i == 0 and not first_block:
            blk.add(Residual(num_channels, use_1x1conv=True, strides=2))
        else:
            blk.add(Residual(num_channels))
    return blk
```

```{.python .input #resnet-resnet-model-2}
%%tab pytorch
@d2l.add_to_class(ResNet)
def stage(self, num_residuals, num_channels, first_block=False):
    blk = []
    for i in range(num_residuals):
        if i == 0 and not first_block:
            blk.append(Residual(num_channels, use_1x1conv=True, strides=2))
        else:
            blk.append(Residual(num_channels))
    return nn.Sequential(*blk)
```

```{.python .input #resnet-resnet-model-2}
%%tab tensorflow
@d2l.add_to_class(ResNet)
def stage(self, num_residuals, num_channels, first_block=False):
    blk = tf.keras.models.Sequential()
    for i in range(num_residuals):
        if i == 0 and not first_block:
            blk.add(Residual(num_channels, use_1x1conv=True, strides=2))
        else:
            blk.add(Residual(num_channels))
    return blk
```

```{.python .input #resnet-resnet-model-2}
%%tab jax
@d2l.add_to_class(ResNet)
def stage(self, num_residuals, num_channels, in_channels,
          first_block=False, rngs=None):
    blk = []
    for i in range(num_residuals):
        if i == 0 and not first_block:
            blk.append(Residual(num_channels, use_1x1conv=True,
                                strides=(2, 2), in_channels=in_channels,
                                rngs=rngs))
        else:
            blk.append(Residual(num_channels, in_channels=in_channels,
                                rngs=rngs))
        in_channels = num_channels
    return nnx.Sequential(*blk)
```

模型的收尾是*头*，做法与 NiN 和 GoogLeNet 相同：全局平均池化，再接单独一个线性层（linear layer）。和 `VGG` 一样，参数 `arch` 为每个阶段给出 `(num_residuals, num_channels)`；全部卷积权重和线性权重都用 He 初始化，输出层里那唯一的偏置从零开始。

```{.python .input #resnet-resnet-model-3}
%%tab mxnet
@d2l.add_to_class(ResNet)
def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10):
    super(ResNet, self).__init__()
    self.save_hyperparameters()
    self.net = nn.HybridSequential()
    self.net.add(self.stem())
    for i, b in enumerate(arch):
        self.net.add(self.stage(*b, first_block=(i==0)))
    self.net.add(nn.GlobalAvgPool2D(), nn.Dense(num_classes))
    self.net.initialize(init.MSRAPrelu('in', 0))  # He initialization
    self.net.hybridize()  # Compile the network into one graph
```

```{.python .input #resnet-resnet-model-3}
%%tab pytorch
@d2l.add_to_class(ResNet)
def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10):
    super(ResNet, self).__init__()
    self.save_hyperparameters()
    self.net = nn.Sequential(self.stem())
    for i, b in enumerate(arch):
        self.net.add_module(f'stage{i+1}', self.stage(*b, first_block=(i==0)))
    self.net.add_module('head', nn.Sequential(
        nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
        nn.LazyLinear(num_classes)))
```

```{.python .input #resnet-resnet-model-3}
%%tab tensorflow
@d2l.add_to_class(ResNet)
def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10):
    super(ResNet, self).__init__()
    self.save_hyperparameters()
    self.net = self.stem()
    for i, b in enumerate(arch):
        self.net.add(self.stage(*b, first_block=(i==0)))
    self.net.add(tf.keras.models.Sequential([
        tf.keras.layers.GlobalAvgPool2D(),
        tf.keras.layers.Dense(num_classes, kernel_initializer=he_init())]))
```

```{.python .input #resnet-resnet-model-3}
%%tab jax
@d2l.add_to_class(ResNet)
def create_net(self, in_channels, rngs):
    layers = [self.stem(in_channels, rngs)]
    stage_channels = 64
    for i, (num_residuals, num_channels) in enumerate(self.arch):
        layers.append(self.stage(num_residuals, num_channels, stage_channels,
                                 first_block=(i == 0), rngs=rngs))
        stage_channels = num_channels
    layers.append(nnx.Sequential(
        global_avg_pool,
        nnx.Linear(stage_channels, self.num_classes, rngs=rngs,
                   kernel_init=nnx.initializers.variance_scaling(
                       2.0, 'fan_in', 'normal'))))
    return nnx.Sequential(*layers)
```

四个阶段各放两个残差块，就得到 *ResNet-18*：四个阶段 $\times$ 四个 $3 \times 3$ 卷积（$1 \times 1$ 的捷径投影不计在内），加上 $7 \times 7$ 的茎卷积和最后的线性层，一共 18 个带参数的层。ResNet-34 每个阶段的块数是 `(3, 4, 6, 3)`；更深的几个（ResNet-50、-101 和 -152）改用三层*瓶颈*（bottleneck）块（$1 \times 1 \to 3 \times 3 \to 1 \times 1$），这正好是下面 ResNeXt 块在只有一组时的情形。:numref:`fig_resnet18` 从头到尾画出 ResNet-18。

![ResNet-18：一个 $7\times 7$ 卷积茎，四个阶段、每阶段两个残差块；第 2、第 3、第 4 阶段的第一个块把分辨率减半、通道加倍；头是全局平均池化再加一个全连接层。形状对应 $96 \times 96$ 的输入。](../img/arch-resnet18.svg)
:label:`fig_resnet18`

```{.python .input #resnet-resnet-model-4}
%%tab mxnet, pytorch, tensorflow
class ResNet18(ResNet):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__(((2, 64), (2, 128), (2, 256), (2, 512)),
                         lr, num_steps, num_classes)
```

```{.python .input #resnet-resnet-model-4}
%%tab jax
class ResNet18(ResNet):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10, in_channels=1,
                 rngs=None):
        super().__init__(((2, 64), (2, 128), (2, 256), (2, 512)),
                         lr, num_steps, num_classes, in_channels, rngs)
```

下面追踪一张单通道 $96 \times 96$ 图像穿过 ResNet-18 时的张量形状：分辨率逐级下降，通道宽度则朝着全局平均池化展开。

```{.python .input #resnet-resnet-model-5}
%%tab mxnet, pytorch
ResNet18().layer_summary((1, 1, 96, 96))
```

```{.python .input #resnet-resnet-model-5}
%%tab tensorflow
ResNet18().layer_summary((1, 96, 96, 1))
```

```{.python .input #resnet-resnet-model-5}
%%tab jax
ResNet18().layer_summary((1, 96, 96, 1))
```

### 训练（Training）

训练 `ResNet18` 时，先用 `configure_optimizers` 接上 `DeepNet` 那一套余弦预热（cosine warmup）的随机梯度下降日程（schedule）。

```{.python .input #resnet-training-schedule}
ResNet.configure_optimizers = DeepNet.configure_optimizers  # Same schedule
```

现在把 `ResNet18` 拟合到缩放到 $96 \times 96$ 的 Fashion-MNIST 上，共 10 轮，批量大小 128，峰值学习率 `lr=0.1`。

```{.python .input #resnet-training}
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
model = ResNet18(lr=0.1, num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
```

读出 `trainer.history['val_acc']` 的最后一项，就是这条 10 轮余弦日程结束时的验证准确率。

```{.python .input #resnet-training-readout}
round(trainer.history['val_acc'][-1], 3)  # Validation accuracy after 10 epochs
```

10 轮之后，ResNet-18 的验证准确率大约达到 93%（最后三轮的起伏不到一个百分点）。它和 :numref:`sec_blocks` 里四分之一宽度的 VGG 相当，参数只有四分之一，输入则是 $96 \times 96$ 而不是 $224 \times 224$ 像素（pixel）。和往常一样，不该把一次跨家族比较读得过重：架构、归一化和输入分辨率是一起变的。残差连接（residual connection）到底有什么用，干净的证据在 :numref:`subsec_plain_residual` 那一组 20 层对 56 层的实验里。

也要注意一个典型的过拟合迹象：ResNet-18 把训练损失压到 0.01 以下，验证损失却在开头几轮之后停在 0.27 附近。1120 万个参数、60,000 件灰度（grayscale）服装，记住训练集很容易。要把这个泛化（generalization）缺口收拢，需要更强的数据增广（data augmentation）和正则化（regularization），:numref:`sec_training_recipes` 会系统地处理。

## ResNeXt 与 DenseNet（ResNeXt and DenseNet）

残差连接规定的是一块*如何*把输入送出去：加到这一块学到的变换上。两个突出的后继保留捷径这种接法，同时改块的内部。*ResNeXt* 重做块里的卷积，好在不增加计算的前提下把通道加宽；*DenseNet* 则用通道上的拼接换掉相加的捷径。到 :numref:`sec_cnn-design` 讨论系统的网络设计空间时，还会再看 ResNeXt 块。

### ResNeXt
:label:`subsec_resnext`

更宽的层能学到更丰富的表示（representation），可是把 $c_\textrm{i}$ 个通道映到 $c_\textrm{o}$ 个通道的标准卷积，开销随 $c_\textrm{i} c_\textrm{o}$ 增长（:numref:`sec_channels`），宽度一加倍，权重和运算量都变成四倍。*ResNeXt* :cite:`Xie.Girshick.Dollar.ea.2017` 把 GoogLeNet 的多分支 Inception 想法（:numref:`sec_googlenet`）收成一种完全整齐的结构，每条分支的拓扑（topology）都相同。

具体而言，*分组卷积*把 $c_\textrm{i}$ 个输入通道分成 $g$ 个互不相交的组，每组 $c_\textrm{i}/g$ 个通道，再把每一组单独卷积成 $c_\textrm{o}/g$ 个输出通道（假定 $g$ 同时整除 $c_\textrm{i}$ 和 $c_\textrm{o}$）。每一组的卷积核（kernel）大小为 $(c_\textrm{i}/g) \times (c_\textrm{o}/g) \times k \times k$，全部 $g$ 组的参数和乘加（multiply-add）都缩小 $g$ 倍，从 $c_\textrm{i} c_\textrm{o} k^2$ 降到 $c_\textrm{i} c_\textrm{o} k^2 / g$。（实践里，墙钟时间（wall-clock time）上的加速通常不到 $g$ 倍，因为访存量（memory traffic）并不和运算量按同一比例下降；这个区别留到 :numref:`sec_efficient_cnns`。）历史上，分组卷积最早出现在 AlexNet :cite:`Krizhevsky.Sutskever.Hinton.2012`：它五个卷积层里有三个被拆成两组，以便分到两块 GPU 上。

独立的组自己交换不了信息，所以 ResNeXt 块（:numref:`fig_resnext_block`）用两个稠密（dense）的 $1 \times 1$ 卷积夹住一个分组的 $3 \times 3$ 卷积。第一个把 $c$ 个输入通道投影到 $b$ 个*瓶颈*通道，第二个再投影回 $c$ 个通道，从而在所有组之间混合。两个 $1 \times 1$ 层用 $2cb$ 个权重，分组的 $3 \times 3$ 层用 $9b^2/g$ 个。下采样时，步幅 2 落在 $3 \times 3$ 卷积上，不落在第一个 $1 \times 1$ 投影上；捷径则与 `Residual` 相同。

「开销相当、内部更宽」落到数字上是这样：标准 ResNet-50 瓶颈块（$c = 256$，$b = 64$，$g = 1$）有 $2 \cdot 256 \cdot 64 + 9 \cdot 64^2 = 69{,}632$ 个权重；:numref:`fig_resnext_block` 里的 ResNeXt 块（$b = 128$，$g = 32$）有 $2 \cdot 256 \cdot 128 + 9 \cdot 128^2/32 = 70{,}144$ 个权重——瓶颈宽度加倍，多出来的权重却不到 1%。在 ImageNet 上，这一换法把 ResNet-50 的 top-1 错误率（top-1 error）从 23.9% 降到 22.2% :cite:`Xie.Girshick.Dollar.ea.2017`。

![ResNeXt 块：两个 $1 \times 1$ 卷积之间夹着分成 $\mathit{g}$ 组的 $3 \times 3$ 卷积，这两个 $1 \times 1$ 卷积负责跨组混合信息。图中这一块有 $\mathit{c} = 256$ 个通道、$\mathit{b} = 128$ 个瓶颈通道，以及 $\mathit{g} = 32$ 组、每组四个通道。](../img/arch-resnext-block.svg)
:label:`fig_resnext_block`

下面的 `ResNeXtBlock` 接受输出宽度 `num_channels`（$c$）、组数 `groups`（$g$）和瓶颈倍率 `bot_mul`（$b/c$）。与 `Residual` 一样，传入 `strides=2` 会把高度和宽度减半，并自动打开 $1 \times 1$ 捷径投影。

```{.python .input #resnet-resnext-1}
%%tab mxnet
class ResNeXtBlock(nn.HybridBlock):  #@save
    """The ResNeXt block."""
    def __init__(self, num_channels, groups, bot_mul,
                 use_1x1conv=False, strides=1):
        super().__init__()
        bot_channels = int(round(num_channels * bot_mul))
        # No conv biases: the batch normalization after each conv removes them
        self.conv1 = nn.Conv2D(bot_channels, kernel_size=1, padding=0,
                               strides=1, use_bias=False)
        self.conv2 = nn.Conv2D(bot_channels, kernel_size=3, padding=1,
                               strides=strides, groups=groups, use_bias=False)
        self.conv3 = nn.Conv2D(num_channels, kernel_size=1, padding=0,
                               strides=1, use_bias=False)
        self.bn1 = nn.BatchNorm()
        self.bn2 = nn.BatchNorm()
        self.bn3 = nn.BatchNorm()
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or strides != 1:
            self.conv4 = nn.Conv2D(num_channels, kernel_size=1,
                                   strides=strides, use_bias=False)
            self.bn4 = nn.BatchNorm()
        else:
            self.conv4 = None

    def forward(self, X):
        Y = npx.relu(self.bn1(self.conv1(X)))
        Y = npx.relu(self.bn2(self.conv2(Y)))
        Y = self.bn3(self.conv3(Y))
        if self.conv4:
            X = self.bn4(self.conv4(X))
        return npx.relu(Y + X)
```

```{.python .input #resnet-resnext-1}
%%tab pytorch
class ResNeXtBlock(nn.Module):  #@save
    """The ResNeXt block."""
    def __init__(self, num_channels, groups, bot_mul, use_1x1conv=False,
                 strides=1):
        super().__init__()
        bot_channels = int(round(num_channels * bot_mul))
        # No conv biases: the batch normalization after each conv removes them
        self.conv1 = nn.LazyConv2d(bot_channels, kernel_size=1, stride=1,
                                   bias=False)
        self.conv2 = nn.LazyConv2d(bot_channels, kernel_size=3,
                                   stride=strides, padding=1,
                                   groups=groups, bias=False)
        self.conv3 = nn.LazyConv2d(num_channels, kernel_size=1, stride=1,
                                   bias=False)
        self.bn1 = nn.LazyBatchNorm2d()
        self.bn2 = nn.LazyBatchNorm2d()
        self.bn3 = nn.LazyBatchNorm2d()
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or strides != 1:
            self.conv4 = nn.LazyConv2d(num_channels, kernel_size=1,
                                       stride=strides, bias=False)
            self.bn4 = nn.LazyBatchNorm2d()
        else:
            self.conv4 = None

    def forward(self, X):
        Y = F.relu(self.bn1(self.conv1(X)))
        Y = F.relu(self.bn2(self.conv2(Y)))
        Y = self.bn3(self.conv3(Y))
        if self.conv4:
            X = self.bn4(self.conv4(X))
        return F.relu(Y + X)
```

```{.python .input #resnet-resnext-1}
%%tab tensorflow
class ResNeXtBlock(tf.keras.Model):  #@save
    """The ResNeXt block."""
    def __init__(self, num_channels, groups, bot_mul, use_1x1conv=False,
                 strides=1):
        super().__init__()
        bot_channels = int(round(num_channels * bot_mul))
        # He initialization, one initializer instance per layer; no conv
        # biases, since the batch normalization after each conv removes them
        he = lambda: tf.keras.initializers.VarianceScaling(
            2.0, 'fan_in', 'untruncated_normal')
        self.conv1 = tf.keras.layers.Conv2D(bot_channels, 1, strides=1,
            use_bias=False, kernel_initializer=he())
        self.conv2 = tf.keras.Sequential([  # Pad 1 on every side
            tf.keras.layers.ZeroPadding2D(1),
            tf.keras.layers.Conv2D(bot_channels, 3, strides=strides,
                                   groups=groups, use_bias=False,
                                   kernel_initializer=he())])
        self.conv3 = tf.keras.layers.Conv2D(num_channels, 1, strides=1,
            use_bias=False, kernel_initializer=he())
        # Running averages decay 0.9 and epsilon 1e-5 (the Keras defaults are
        # 0.99 and 1e-3)
        bn = lambda: tf.keras.layers.BatchNormalization(momentum=0.9,
                                                        epsilon=1e-5)
        self.bn1, self.bn2, self.bn3 = bn(), bn(), bn()
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or strides != 1:
            self.conv4 = tf.keras.layers.Conv2D(num_channels, 1,
                strides=strides, use_bias=False, kernel_initializer=he())
            self.bn4 = bn()
        else:
            self.conv4 = None

    def call(self, X):
        Y = tf.keras.activations.relu(self.bn1(self.conv1(X)))
        Y = tf.keras.activations.relu(self.bn2(self.conv2(Y)))
        Y = self.bn3(self.conv3(Y))
        if self.conv4:
            X = self.bn4(self.conv4(X))
        return tf.keras.activations.relu(Y + X)
```

```{.python .input #resnet-resnext-1}
%%tab jax
class ResNeXtBlock(nnx.Module):  #@save
    """The ResNeXt block."""
    def __init__(self, num_channels, groups, bot_mul, use_1x1conv=False,
                 strides=(1, 1), in_channels=None, rngs=None):
        in_channels = num_channels if in_channels is None else in_channels
        strides = (strides, strides) if isinstance(strides, int) else strides
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        bot_channels = int(round(num_channels * bot_mul))
        # He initialization; no conv biases, since the batch normalization
        # after each conv removes them
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        self.conv1 = nnx.Conv(in_channels, bot_channels, kernel_size=(1, 1),
                              strides=(1, 1), use_bias=False,
                              kernel_init=he, rngs=rngs)
        self.conv2 = nnx.Conv(bot_channels, bot_channels,
                              kernel_size=(3, 3), strides=strides,
                              padding=1, feature_group_count=groups,
                              use_bias=False, kernel_init=he, rngs=rngs)
        self.conv3 = nnx.Conv(bot_channels, num_channels, kernel_size=(1, 1),
                              strides=(1, 1), use_bias=False,
                              kernel_init=he, rngs=rngs)
        # Running averages decay 0.9 and a two-pass variance (the Flax
        # defaults are 0.99 and a one-pass variance)
        bn = lambda n: nnx.BatchNorm(n, momentum=0.9, use_fast_variance=False,
                                     rngs=rngs)
        self.bn1, self.bn2 = bn(bot_channels), bn(bot_channels)
        self.bn3 = bn(num_channels)
        # Auto-enable 1x1 conv when downsampling so the residual shape matches.
        if use_1x1conv or any(s != 1 for s in strides):
            self.conv4 = nnx.Conv(in_channels, num_channels,
                                  kernel_size=(1, 1), strides=strides,
                                  use_bias=False, kernel_init=he, rngs=rngs)
            self.bn4 = bn(num_channels)
        else:
            self.conv4 = None

    def __call__(self, X):
        Y = nnx.relu(self.bn1(self.conv1(X)))
        Y = nnx.relu(self.bn2(self.conv2(Y)))
        Y = self.bn3(self.conv3(Y))
        if self.conv4:
            X = self.bn4(self.conv4(X))
        return nnx.relu(Y + X)
```

检查一个 32 通道、16 组、`bot_mul=1` 的块：它应保持输入张量的形状。

```{.python .input #resnet-resnext-2}
%%tab mxnet
blk = ResNeXtBlock(32, 16, 1)
blk.initialize()
X = d2l.randn(4, 32, 96, 96)
blk(X).shape
```

```{.python .input #resnet-resnext-2}
%%tab pytorch
blk = ResNeXtBlock(32, 16, 1)
X = d2l.randn(4, 32, 96, 96)
blk(X).shape
```

```{.python .input #resnet-resnext-2}
%%tab tensorflow
blk = ResNeXtBlock(32, 16, 1)
X = d2l.normal((4, 96, 96, 32))
blk(X).shape
```

```{.python .input #resnet-resnext-2}
%%tab jax
blk = ResNeXtBlock(32, 16, 1)
X = jax.random.normal(d2l.get_key(), (4, 96, 96, 32))
blk(X).shape
```

### DenseNet
:label:`sec_densenet`

残差块把输出加进输入（$\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$），通道宽度不变，新旧特征混在一起。*DenseNet*（稠密卷积网络） :cite:`Huang.Liu.Van-Der-Maaten.ea.2017` 则把每一层的输出沿通道维*拼接*到输入上：

$$
\mathbf{x}_k = \left[\mathbf{x}_{k-1}, f_k(\mathbf{x}_{k-1})\right],
$$

其中 $[\cdot, \cdot]$ 表示沿通道拼接。没有什么会被覆盖掉：$\mathbf{x}_k$ 保留着块的原始输入，以及前面全部 $k$ 层的输出，块里每一层都直接连到更早的每一层。:numref:`fig_densenet_block` 画的是一个两层的稠密块（dense block）。

![生长率（growth rate）为 32 的两层稠密块。每一层把自己的 32 个输出通道接到输入后面，于是 64 通道的输入先变成 96，再变成 128，而且每一层都能看到它之前所有层的输出。](../img/arch-densenet-block.svg)
:label:`fig_densenet_block`

稠密块里每个卷积用预激活（pre-activation）次序（批量归一化 $\to$ ReLU $\to$ 无偏置卷积），下面的练习会在 ResNet 上再看这种次序。每一层新接上的通道数（:numref:`fig_densenet_block` 里是 32）称为*生长率*。稠密块内部的通道宽度线性增长，因此 DenseNet 在相邻块之间插入*过渡层*（transition layer）：用 $1 \times 1$ 卷积压缩通道数，再用步幅为 2 的平均池化（average pooling）把高度和宽度减半。完整的 DenseNet 用过渡层隔开四个稠密块，对应 ResNet-18 的四个阶段（习题 :exref:`ex_resnet-densenet` 会带你把它搭起来并训练）。

DenseNet 用更少的参数达到了与 ResNet 相当的 ImageNet 准确率，作者把这归功于充分的特征复用（feature reuse）。实践上的短处是激活内存（activation memory）。*互不相同*的特征图数目只随块的深度线性增长，可是一种直截了当的实现仍会在每一层分配一份新的、更宽的拼接张量（以及它归一化之后的副本），并为反向传播（backpropagation）把它们存下来。除非用专门的实现在反向时重算中间张量，内存占用会随深度按*平方*增长 :cite:`pleiss2017memory`。加法形式的残差捷径完全没有这份内存开销，这也是加法跳跃连接后来成为整个深度学习（deep learning）里默认选择的一个关键原因。

拼接式的跳跃连接在一个主要的架构族里仍然处于中心：做图像分割（image segmentation）的 *U-Net* :cite:`Ronneberger.Fischer.Brox.2015`。它把图像一个阶段一个阶段地下采样，再上采样（upsampling）回全分辨率，并把每一张上采样后的特征图与编码器（encoder）路径上那张对应的高分辨率图拼在一起。拼接在每个空间尺度上只发生一次，而不是每一层都发生，内存因此仍然不大；同一副 U-Net 骨干（backbone）后来支撑了现代的图像扩散模型（diffusion model）（:numref:`sec_diffusion-images`）。

## 小结

出人意料的是，在带批量归一化的普通网络里再堆层，相对更浅的模型，*训练*损失反而可能*升高*，尽管更深架构的函数类严格包含更浅的那一个。残差块学习一个加法修正 $\mathbf{x} + g(\mathbf{x})$，从而解开这一退化：恒等映射现在落在 $g = 0$，捷径则让梯度在变深时保持相干，损失曲面保持光滑。在 Fashion-MNIST 上，56 层普通网络训练得比 20 层差；加上残差捷径，56 层模型训练得更好。配上批量归一化、排成四个阶段，残差块给出 ResNet-18（Fashion-MNIST 上 10 轮验证准确率约 93%），并且可以干净地扩到 150 层以上。ResNeXt 用分组卷积，在开销相当时把瓶颈块加宽；DenseNet 则用特征拼接换掉加法捷径，内存代价更高。残差连接此后成了几乎每一个现代架构都缺不了的骨干，包括 :numref:`chap_transformers` 里的 Transformer。

## 练习

1. **Inception 与残差块。** 在 GoogLeNet 的 `arch`（:numref:`sec_googlenet`）里，中间那个阶段的第二个块，各分支宽度为 $c_1 = 160$、$c_2 = (112, 224)$、$c_3 = (24, 64)$、$c_4 = 64$，把 512 个输入通道映到 512 个输出通道。拿它和一个带恒等捷径的 512 通道 `Residual` 块比较：
    1. 数出两个块的卷积权重，以及每个输出像素上的乘加（偏置和批量归一化的参数不计）。
    1. 支路输出为零的 `Residual` 块，在非负输入上算的就是恒等映射（这一块只要接在 ReLU 后面，输入就是非负的）。把 `conv2` 清成零，看 `bn2` 在训练模式和预测（prediction）模式下各输出什么，并说明 `bn2` 的哪些参数能让这一块在两种模式下都成为严格的恒等映射。有没有一组参数，能让这个四分支的 Inception 块在非负输入上算出恒等映射？

1. **预激活次序。** :citet:`He.Zhang.Ren.ea.2016*1` 把批量归一化和 ReLU 挪到每个卷积的*前面*（$\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}$），并去掉相加之后的 ReLU，于是每一块计算 $\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$，恒等通路原样保留（:numref:`sec_densenet` 里 DenseNet 块内部用的是同一种次序）。
    1. 对 $K$ 个叠起来的预激活块，用 $\mathbf{x}_0$ 和各支路的输出写出 $\mathbf{x}_K$，并证明雅可比矩阵 $\partial \mathbf{x}_K / \partial \mathbf{x}_0$ 里含有严格的单位矩阵 $\mathbf{I}$，作为其中的一个加项。
    1. 对 $K$ 个标准的后激活（post-activation）`Residual` 块（每块在相加之后再过一个 ReLU），$\partial \mathbf{x}_K / \partial \mathbf{x}_0$ 里代替 $\mathbf{I}$ 的是什么因子？

1. [code] **普通网络的梯度。** ● :citet:`He.Zhang.Ren.ea.2016` 指出，带批量归一化的普通网络虽然随深度退化，却没有梯度消失。在 :numref:`subsec_plain_residual` 的四个 20 层与 56 层网络上验证这一点：
    1. 在初始化时，以及训练 1 轮之后，在一个小批量上计算损失梯度，并对全部四个网络，把每个卷积层权重梯度的 Frobenius 范数（Frobenius norm）对其层号作图。56 层普通网络的梯度会不会朝着输入一侧消失？
    1. 把 56 层普通网络训练 20 轮，而不是 5 轮。它的训练损失追得上 20 层普通网络吗？

1. [code] **ResNet-34 与 ResNet-50 的瓶颈。** ● :citet:`He.Zhang.Ren.ea.2016` 的表 1 用各阶段的深度和块的类型定义了从 ResNet-18 到 ResNet-152 的网络。
    1. 用 `ResNet` 搭建 ResNet-34（`arch=((3, 64), (4, 128), (6, 256), (3, 512))`），把它的参数量和 `ResNet18` 比较。
    1. ResNet-50 用三层瓶颈块替换两层的 `Residual` 块（$1 \times 1$ 把宽度缩小 $4\times$，$3 \times 3$，再 $1 \times 1$ 把宽度恢复——用 `ResNeXtBlock` 取 `groups=1, bot_mul=0.25` 来实现），阶段的输出则宽 $4\times$，为 `(256, 512, 1024, 2048)`。比较一个宽度为 $4c$ 的 ResNet-50 瓶颈块和一个宽度为 $c$ 的 ResNet-34 `Residual` 块，看参数量与乘加，然后在 `ResNet` 的子类里覆盖 `stage`，搭出 ResNet-50，并核验总参数量。

1. [code] **ResNet-D 的下采样捷径。** 在步幅为 2 的 `Residual` 块里，捷径上那个 $1 \times 1$、步幅为 2 的卷积只采样每四个空间位置中的一个，另外三个丢掉。 :citet:`He.Zhang.Zhang.ea.2019` 改成先做步幅为 2 的 $2 \times 2$ 平均池化，再接步幅为 1 的 $1 \times 1$ 卷积和批量归一化。在 `Residual` 的子类里实现这条 ResNet-D 捷径，确认输出形状和参数量都不变，并在若干次运行里，把它 10 轮的 Fashion-MNIST 验证准确率与 `ResNet18` 比较。

1. [code] **预激活的 ResNet-18。** ● 把 :citet:`He.Zhang.Ren.ea.2016*1` 的预激活块做成 `Residual` 的一个变体，在 `ResNet` 的子类里覆盖 `stage` 来堆叠它，并把它的训练曲线和 `ResNet18` 比较。

1. [code] **DenseNet。** ● 搭建并训练 :numref:`sec_densenet` 的 DenseNet，再交代它的参数和激活内存。
    1. 实现一个 `DenseBlock`：它做 `num_convs` 个 $(\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}_{3\times 3}\text{ without bias})$ 单元，并把每个宽度为 `growth_rate` 的输出沿通道轴拼到输入上；再配一个过渡层 $(\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}_{1\times 1}\text{ without bias} \to \textrm{AvgPool}_{2\times 2, s=2})$。用 3 通道输入检查：2 个卷积、生长率 10 的稠密块给出 $3 + 10 + 10 = 23$ 个通道；10 通道的过渡层把通道数减到 10，同时把高度和宽度减半。
    1. 用 `ResNet` 的茎、四个各含 4 个卷积且生长率为 32 的稠密块、在相邻稠密块之间把通道减半的过渡层，以及头之前的 $\textrm{BN} \to \textrm{ReLU}$，组装一个 DenseNet。在 $96 \times 96$ 的 Fashion-MNIST 上训练，并与 `ResNet18` 比较参数量、验证准确率和每一轮的时间。
    1. 考虑一个稠密块，它的 $n$ 个卷积各自在 $c$ 通道的输入上发出 $r$ 个通道；对照是 $n$ 个宽度保持为 $c$ 的 `Residual` 块。若朴素实现为了反向传播留住每一个拼接后的输入张量，第 $i$ 个卷积吃进多少通道，对 $i = 1, \ldots, n$ 求和又是多少？把这个和，与 $n$ 个残差块所保留的 $2nc$ 个通道，以及 :citet:`pleiss2017memory` 所存储的 $c + nr$ 个互不相同的通道相比较，取 $c = 64, r = 32, n = 6$。
   :exlabel:`ex_resnet-densenet`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/85)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/86)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/8737)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/18006)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §7.4]{.kicker}

残差网络：ResNet、ResNeXt 与 DenseNet<br>**退化悖论 · 嵌套函数类 · 加法捷径 · ResNet-18 · 分组卷积与拼接**
:::
:::

::: {.slide title="深层普通网络中的退化悖论（The Degradation Paradox in Deep Plain Networks）"}
[动机与优化谜题]{.kicker}

::: {.cols .vc}
::: {.col}
- **更深的普通网络把训练数据拟合得更差：** 56 层普通卷积网络收尾时的*训练*损失（$\approx 0.28$）高于 20 层普通卷积网络（$0.20$），过拟合因此被排除。
- **构造性的存在证明：** 照抄 20 层网络，并把余下 36 层设成恒等映射 $f(\mathbf{x}) = \mathbf{x}$，就证明存在一个更深的解，其损失 $\le 0.20$。随机梯度下降只是没能在普通的非线性层上逼近 $f(\mathbf{x}) = \mathbf{x}$。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-degradation-paradox
:::
:::
:::

::: {.slide title="嵌套的函数类保证单调变好（Nested Function Classes Guarantee Monotonic Improvement）"}
[理论框架]{.kicker}

考虑一列模型族 $\mathcal{F}_1, \mathcal{F}_2, \ldots, \mathcal{F}_K$，它们都在逼近目标映射 $f^*$：

::: {.cols .vc}
::: {.col}
- **不嵌套的类（$\mathcal{F} \not\subseteq \mathcal{F}'$）：** 加一层时若不保住已有的映射，整个类都可能漂离 $f^*$。
- **嵌套的类（$\mathcal{F} \subseteq \mathcal{F}'$）：** 保证随着深度增加，能达到的最好损失不会变差：
  $$\mathcal{F} \subseteq \mathcal{F}' \implies \min_{f \in \mathcal{F}'} L(f) \le \min_{f \in \mathcal{F}} L(f)$$
- **优化上的缺口：** 普通层 $\textrm{ReLU}(\textrm{BN}(\mathbf{W}\mathbf{x}))$ 在 $\mathbf{x} \ge 0$ 上*能够*表示 $\mathbf{x}$，所以普通网络的函数类在理论上是嵌套的——可是恒等映射坐在一处别扭的、位于内部的权重配置上，随机梯度下降到不了那里。
:::

::: {.col .fig}
![](../img/functionclasses.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="残差块：学习对恒等映射的修正（Residual Blocks: Learning Corrections to the Identity）"}
[残差块]{.kicker}

残差块不强迫叠起来的块直接参数化所需映射 $f(\mathbf{x})$，而是学习*残差*修正 $g(\mathbf{x}) = f(\mathbf{x}) - \mathbf{x}$，再经捷径把输入加回去：

::: {.cols .vc}
::: {.col}
- **恒等映射落在原点（$g(\mathbf{x}) = \mathbf{0}$）：**
  $$f(\mathbf{x}) = \mathbf{x} + g(\mathbf{x})$$
- **把一块驱成恒等映射很直接：** 要把这一块的变换驱向 $\mathbf{x}$，只需把残差支路 $g$ 的权重（或最后那个批量归一化的尺度 $\gamma_2, \beta_2$）推向零。
- **围绕恒等映射做预条件（preconditioning）：** 即便 $g(\mathbf{x}) \neq \mathbf{0}$，在 $\mathbf{x}$ 附近学习小小的扰动修正，条件也比从零去学一个接近恒等的完整坐标变换好得多。
:::

::: {.col .fig}
![](../img/arch-residual-concept.svg){.nostretch width=82%}
:::
:::
:::

::: {.slide title="贯穿深度的恒等梯度通路（The Identity Gradient Highway Across Depth）"}
[反向雅可比分析]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{\partial L}{\partial \mathbf{x}_\ell} = \frac{\partial L}{\partial \mathbf{x}_L} \left(\mathbf{I} + \frac{\partial}{\partial \mathbf{x}_\ell} \sum_{k=\ell+1}^L g_k(\mathbf{x}_{k-1})\right)$$

- **加法单位矩阵 $\mathbf{I}$：** 把 $\mathbf{x}_L = \mathbf{x}_\ell + \sum g_k$ 展开，上游梯度 $\partial L / \partial \mathbf{x}_L$ 直达前面的层 $\mathbf{x}_\ell$，不必乘过中间的权重矩阵。
:::

::: {.col .fig}
@fig:ch07-mcnn-residual-gradient-highway
:::
:::
:::

::: {.slide title="恒等捷径与 1×1 投影捷径（Identity vs. 1×1 Projection Shortcuts）"}
[块的拓扑]{.kicker}

ResNet 的基本 `Residual` 块把两个无偏置的 $3\times 3$ 卷积和批量归一化叠在一起，在第二个 ReLU 之前加上捷径；维度一变，就用 $1\times 1$ 投影：

::: {.cols .vc}
::: {.col}
- **恒等捷径（左，形状相同）：** 当 $c_{\textrm{o}} = c_{\textrm{i}}$ 且步幅 $s = 1$ 时，$\mathbf{x}$ 直接相加，**额外参数为零**。
- **投影捷径（右，下采样）：** 当 $c_{\textrm{o}} \neq c_{\textrm{i}}$ 或步幅 $s = 2$ 时，步幅为 $s$ 的 $1\times 1$ 卷积加上批量归一化，把 $\mathbf{x}$ 投影到相符的空间尺寸和通道宽度。
- **支路为零的条件：** 令第二个批量归一化的 $\gamma_2 = \beta_2 = 0$，残差支路在训练和求值（eval）两种模式下都被清成零，并在 $\mathbf{x} \ge 0$ 上恢复 $\textrm{ReLU}(\mathbf{x}) = \mathbf{x}$。
:::

::: {.col .fig}
![](../img/arch-resnet-block.svg){.nostretch width=92%}
:::
:::
:::

::: {.slide title="实现残差块（Implementing the Residual Block）" except="jax"}
[代码实现]{.kicker}

令 `use_1x1conv` 或 `strides != 1`，就会打开 $1\times 1$ 投影捷径 `conv3` + `bn3`：

@resnet-residual-blocks-1
:::

::: {.slide title="实现残差块：卷积（Implementing the Residual Block: Convolutions）" only="jax"}
[代码实现]{.kicker}

令 `use_1x1conv` 或 `strides != 1`，就会打开 $1\times 1$ 投影捷径 `conv3` + `bn3`：

@-resnet-residual-blocks-1[1-18]
:::

::: {.slide title="实现残差块：捷径与前向传播（Implementing the Residual Block: Shortcut and Forward Pass）" only="jax"}
@resnet-residual-blocks-1[19-]
:::

::: {.slide title="核验形状是否保持，以及步幅为 2 的下采样（Verifying Shape Preservation and Stride-2 Downsampling）"}
[块的形状检查]{.kicker}

::: {.cols .vc}
::: {.col}
@resnet-residual-blocks-2

@resnet-residual-blocks-3
:::

::: {.col .fig}
@fig:ch07-mcnn-residual-shape-transition
:::
:::
:::

::: {.slide title="对照实验：20 层与 56 层的普通网络和 ResNet（Controlled Test: 20- vs. 56-Layer Plain and ResNets）"}
[复现退化]{.kicker}

要在 $28\times 28$ 的 Fashion-MNIST 上干净地检验退化，我们搭建 `DeepNet`（$6n+2$ 层：16 通道的 $3\times 3$ 茎，三个阶段、每阶段 $n$ 个块，宽度 16、32、64，再加一个池化后的线性头），并在 $n=3$（20 层）和 $n=9$（56 层）比较 `plain_block` 与 `Residual`：

::: {.cols .vc}
::: {.col}
- **普通网络会退化（损失 $56 > 20$）：** 56 层普通网络（红色虚线）在每一轮都严格*高于* 20 层普通网络（蓝色虚线），训练损失停在 **$0.25\text{--}0.30$ 对 $0.20$**。
- **残差捷径把次序倒过来（损失 $56 < 20$）：** 加上捷径，主干（trunk）上一个参数都不多，56 层 ResNet（红色实线）降到 **$0.15\text{--}0.17$**，胜过两个 20 层模型（$\approx 0.19$）。
:::

::: {.col .fig}
@!resnet-plain-and-residual-networks-compared-4
:::
:::
:::

::: {.slide title="ResNet-18 的架构：茎、四个阶段、池化头（ResNet-18 Architecture: Stem, Four Stages, Pooled Head）"}
[ResNet-18 的架构]{.kicker}

在完整尺度上，ResNet 把四个残差阶段放进 GoogLeNet 的茎–主体–头模板：

::: {.cols .vc}
::: {.col}
- **空间尺寸降到四分之一的茎（1 个带权重的层）：** 64 通道、$7\times 7$、步幅 2 的卷积（填充（padding）$p=3$）+ 批量归一化 + ReLU + $3\times 3$、步幅 2 的最大池化（$p=1$），映成 $96\times 96 \to 24\times 24$。
- **四个残差阶段（16 个带权重的层）：** 每阶段在宽度 $(64, 128, 256, 512)$ 上叠 2 个 `Residual` 块。第 1 阶段保持 $24\times 24$；第 2–4 阶段以步幅为 2 的投影块开头（$24$ $\to$ $12$ $\to$ $6$ $\to$ $3$）。
- **池化头（1 个带权重的层）：** 全局平均池化，再加 $512 \to 10$ 的线性层（$1 + 16 + 1 = 18$ 层，**11.18M 个参数**）。
:::

::: {.col .fig}
![](../img/arch-resnet18.svg){.nostretch width=48%}
:::
:::
:::

::: {.slide title="ResNet-18 的阶段构造与形状追踪（Stage Construction and Shape Trace in ResNet-18）" layout="tall-output"}
[阶段模板与形状]{.kicker}

在 `ResNet.stage` 里，第 2、第 3、第 4 阶段的第一个块（`not first_block`）把高度和宽度减半，同时把通道加倍：

::: {.cols}
::: {.col}
@resnet-resnet-model-2
:::

::: {.col .fig}
@!resnet-resnet-model-5
:::
:::
:::

::: {.slide title="在 Fashion-MNIST 上训练 ResNet-18（Training ResNet-18 on Fashion-MNIST）"}
[实验证据]{.kicker}

每个卷积后面都有批量归一化，因此 ResNet-18 在 $96\times 96$ 的 Fashion-MNIST 上、以峰值学习率 $\eta_0 = 0.1$ 训练 10 轮，是稳的：

::: {.cols .vc}
::: {.col}
- **权重比 VGG 少 $4\times$，准确率仍然高：** 用 $11.2\text{M}$ 个参数（在 $96\times 96$ 上 $319\text{M}$ 次乘加）达到 **$\approx 93\%$** 的验证准确率，与四分之一宽度的 VGG 相当（后者在 $224\times 224$ 上有 $43.1\text{M}$ 个参数）。
- **没有现代正则化时的记忆缺口：** ResNet-18 把训练损失压到 $0.01$ 以下，验证损失则停在 $0.27$ 附近——这正引出 §{sec_training_recipes} 里的数据增广与正则化配方。
:::

::: {.col .fig}
@!resnet-training
:::
:::
:::

::: {.slide title="ResNeXt：用分组卷积加宽瓶颈（ResNeXt: Wider Bottlenecks via Grouped Convolutions）"}
[ResNeXt 与基数]{.kicker}

通道宽度一加倍，稠密卷积的开销就变成四倍（$c_{\textrm{i}} c_{\textrm{o}} k^2$）。*ResNeXt*（Xie 等人，2017）在开销相当时把内部瓶颈加宽：把 $3\times 3$ 卷积拆成 $g$ 个独立的组（*基数*（cardinality））：

::: {.cols .vc}
::: {.col}
- **分组 $3\times 3$ 省下的量：** 把 $b$ 个瓶颈通道拆成 $g$ 组、每组 $b/g$ 个通道，$3\times 3$ 的权重就缩小 $g$ 倍，从 $9b^2$ 降到 $9(b/g)^2 \cdot g = 9b^2/g$。
- **全对全（all-to-all）的 $1\times 1$ 混合：** 用两个稠密 $1\times 1$ 卷积夹住分组的 $3\times 3$ 层（$c \to b$ 与 $b \to c$，开销 $2cb$ 个权重），于是每一块里各组都会交换信息。
- **开销相当、内部更宽：** ResNet-50（$c=256, b=64, g=1$）用 $2(256)(64) + 9(64^2) = 69{,}632$ 个权重；ResNeXt-50（$b=128, g=32$）把瓶颈宽度加倍到 $128$，用 $2(256)(128) + 9(128^2)/32 = 70{,}144$ 个权重（+0.7%），ImageNet 的 top-1 错误率从 **23.9% 降到 22.2%**。
:::

::: {.col .fig .narrow}
![](../img/arch-resnext-block.svg){.nostretch width=60%}
:::
:::
:::

::: {.slide title="实现 ResNeXt 块（Implementing the ResNeXt Block）" except="jax,tensorflow"}
[ResNeXt 的代码]{.kicker}

`ResNeXtBlock` 把 `Residual` 和 ResNet-50 的瓶颈收成同一个可复用模块：

@resnet-resnext-1
:::

::: {.slide title="实现 ResNeXt 块：卷积（Implementing the ResNeXt Block: Convolutions）" only="jax"}
[ResNeXt 的代码]{.kicker}

`ResNeXtBlock` 把 `Residual` 和 ResNet-50 的瓶颈收成同一个可复用模块：

@-resnet-resnext-1[1-21]
:::

::: {.slide title="实现 ResNeXt 块：捷径与前向传播（Implementing the ResNeXt Block: Shortcut and Forward Pass）" only="jax"}
@resnet-resnext-1[22-]
:::

::: {.slide title="实现 ResNeXt 块：卷积（Implementing the ResNeXt Block: Convolutions）" only="tensorflow"}
[ResNeXt 的代码]{.kicker}

`ResNeXtBlock` 把 `Residual` 和 ResNet-50 的瓶颈收成同一个可复用模块：

@-resnet-resnext-1[1-19]
:::

::: {.slide title="实现 ResNeXt 块：捷径与前向传播（Implementing the ResNeXt Block: Shortcut and Forward Pass）" only="tensorflow"}
@resnet-resnext-1[20-]
:::

::: {.slide title="DenseNet：拼接，以及按平方增长的激活内存（DenseNet: Concatenation vs. Quadratic Activation Memory）"}
[DenseNet 与跳跃连接的拓扑]{.kicker}

*DenseNet*（Huang 等人，2017）并不做求和 $\mathbf{x}_k = \mathbf{x}_{k-1} + g_k(\mathbf{x}_{k-1})$，而是把每一层按*生长率* $r$ 输出的通道，拼到前面全部特征图上：

::: {.cols .vc}
::: {.col}
- **显式的特征复用：**
  $$\mathbf{x}_k = [\mathbf{x}_{k-1},\; f_k(\mathbf{x}_{k-1})]$$
  在 $c$ 通道的输入上走过 $n$ 层之后，张量有 $c + n r$ 个通道；过渡层（$1\times 1$ 卷积加 $2\times 2$ 平均池化）在稠密块之间把宽度压下去。
- **加法捷径为什么在实践中胜出（内存陷阱）：** 朴素的 DenseNet 在每一层 $i=1,\ldots,n$ 都为反向传播新开一块宽度为 $c + (i-1)r$ 的拼接缓冲区（buffer），代价是 $\sum_{i=1}^n (c + (i-1)r) = nc + \frac{n(n-1)}{2}r = \Theta(n^2 r)$ 的激活内存（例如 $n=24, c=64, r=32$ 时为 $10{,}368$ 个通道，ResNet 则是 $3{,}072$）。
:::

::: {.col .fig}
![](../img/arch-densenet-block.svg){.nostretch width=82%}
:::
:::
:::

::: {.slide title="预激活 ResNet 与 U-Net 的跳跃连接（Pre-Activation ResNets and U-Net Skip Connections）"}
[变体与延伸]{.kicker}

::: {.cols .vc}
::: {.col}
- **预激活 ResNet（He 等人，2016b）：** 把 $\textrm{BN} \to \textrm{ReLU} \to \textrm{Conv}$ 放进 $g(\mathbf{x})$，并去掉相加之后的 ReLU，于是任意深度上都有一个严格的 $\mathbf{I}$ 雅可比矩阵。
- **ResNet-D 捷径（He 等人，2019）：** 在步幅为 1 的 $1 \times 1$ 卷积之前加上 $2 \times 2$、步幅为 2 的平均池化，采样到的像素是 100%，而不是 25%。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-post-vs-preactivation
:::
:::
:::

::: {.slide title="概念检查：捷径、ResNeXt 的开销与 DenseNet 的内存（Concept Check: Shortcuts, ResNeXt Cost & DenseNet Memory）"}
[概念检查]{.kicker}

把下面三道设计题算出来：

1. **步幅为 2 的捷径有个坑（ResNet-D）：** 在 $24\times 24$ 的特征图上，步幅为 2 的 `Residual` 块里，`conv3` 是步幅为 2 的 $1\times 1$ 卷积。$24\times 24$ 的输入空间位置里，`conv3` 实际读到的占多少，ResNet-D 又怎样补上？
2. **ResNet-50 与 ResNeXt-50 的块浮点运算次数（FLOPs）：** 取 $c = 512$，验证 ResNet-50 瓶颈（$b = 128, g = 1$）和 ResNeXt-50 块（$b = 256, g = 32$）的参数量几乎一样。
3. **DenseNet 的通道增长：** 稠密块收到 $c = 64$ 个通道，以生长率 $r = 32$ 跑 $n = 4$ 层。输出有多少通道？4 个卷积读进的输入通道一共又是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 步幅为 2 的 $1\times 1$ 卷积核只采样偶数行和偶数列，也就是空间像素的 **$1/4$（25%）**，其余 $75\%$ 丢掉。ResNet-D 在步幅为 1 的 $1\times 1$ 卷积之前加上无参数的、$2\times 2$、步幅为 2 的平均池化，于是每个像素都有贡献。
2. **ResNet-50：** $2(512)(128) + 9(128^2) = 131{,}072 + 147{,}456 = 278{,}528$ 个权重。**ResNeXt-50：** $2(512)(256) + 9(256^2)/32 = 262{,}144 + 18{,}432 = 280{,}576$ 个权重（瓶颈宽度为 $2\times$，差别 $<0.8\%$）。
3. 输出宽度是 $64 + 4(32) = 192$ 个通道。4 层读进的拼接输入通道为 $64 + 96 + 128 + 160 = 448$。
:::
:::

::: {.slide title="小结：残差网络的要点（Summary: Key Takeaways on Residual Networks）"}
[小结]{.kicker}

::: {.cols .vc}
::: {.col}
- **ResNet（$\mathbf{x} + g(\mathbf{x})$）：** 把恒等映射放在 $g=0$（$\mathcal{F} \subseteq \mathcal{F}'$），以 $O(n \cdot c)$ 的激活内存治好深层普通网络的退化。
- **ResNeXt（$g$ 组）：** 把 $3 \times 3$ 的权重降到 $9b^2/g$，在浮点运算次数相当的前提下把瓶颈宽度 $b$ 加倍。
- **DenseNet（$[\mathbf{x}, f(\mathbf{x})]$）：** 以生长率 $r$ 拼接特征，朴素实现的激活内存是 $O(n^2 r)$。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-skip-topology-comparison
:::
:::
:::

