```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 块、瓶颈与分支：VGG、NiN、GoogLeNet（Blocks, Bottlenecks, and Branches: VGG, NiN, GoogLeNet）
:label:`sec_blocks`

AlexNet（:numref:`sec_alexnet`）是逐层（layer）手工搭出来的：这里放一个 $11 \times 11$ 的卷积核（kernel），那里用到 384 个通道（channel），并在第一、第二和第五个卷积（convolution）之后做最大池化（max-pooling）。逐层手工调节，对一个八层的模型（model）还应付得来；要扩到二十层或更多，就得有成体系的设计规则。同样醒目的是，AlexNet 把 4700 万参数（parameter）里的 92% 放进全连接（fully connected）分类头（head）。这些参数只贡献 5% 的算术量，还要靠很重的暂退法（dropout），才不至于把训练集（training set）背下来。2013 年到 2014 年，三个里程碑式的架构（architecture）依次处理这些瓶颈（bottleneck）。今天的从业者已经很少原样部署这几个模型，但它们提出的结构想法，几乎出现在每一个现代卷积神经网络（convolutional neural network, CNN）里。

首先，*VGG* :cite:`Simonyan.Zisserman.2014` 把设计单位从单个层改成可重复的*块*（block）：若干小的 $3 \times 3$ 卷积，后面接池化（pooling），整套架构于是变成一份紧凑的块规格清单。其次，*网络中的网络*（Network in Network, NiN） :cite:`Lin.Chen.Yan.2013` 把臃肿的全连接头整个去掉，在每个像素（pixel）上用一乘一卷积（1×1 convolution）混合通道，并用全局平均池化（global average pooling）把最后的特征图（feature map）直接收成类别（class）得分。第三，*GoogLeNet* :cite:`Szegedy.Liu.Jia.ea.2015` 不再在每一层绑死一种卷积核大小，而是在每个块里并行跑多种滤波器（filter）尺寸，再靠 $1 \times 1$ 的通道缩减瓶颈，让更大的卷积仍然算得起。下面我们把三种架构都搭出来，像对 AlexNet 那样清点参数和乘加（multiply-add），并在同一余弦调度（cosine schedule）下于 Fashion-MNIST 上训练，以便并排比较。

```{.python .input #blocks-imports}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #blocks-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #blocks-imports}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #blocks-imports}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## VGG：以块为设计单位（VGG: Blocks as the Unit of Design）
:label:`sec_vgg`

### 堆叠的 $3 \times 3$ 卷积（Stacks of $3 \times 3$ Convolutions）
:label:`subsec_vgg-blocks`

假如每个卷积层（convolutional layer）后面都接步幅（stride）为 2 的池化，宽度为 $d$ 的输入最多只能撑 $\lfloor\log_2 d\rfloor$ 层，就会塌到 $1 \times 1$（$224 \to 112 \to 56 \to 28 \to 14 \to 7 \to 3 \to 1$）。要再加深，就得在每个空间分辨率（spatial resolution）上，先堆若干步幅为 1、保持形状（shape）的卷积，然后再下采样（downsampling）。

VGG :cite:`Simonyan.Zisserman.2014` 把卷积核统一成 $3 \times 3$，这是能同时看到左右邻居和上下邻居的最小对称滤波器。两层堆叠的 $3 \times 3$，感受野（receptive field）与一层 $5 \times 5$ 相同，权重（weight）却是 $2 \cdot 9c^2 = 18c^2$，而不是 $25c^2$；三层堆叠的 $3 \times 3$ 覆盖 $7 \times 7$ 的窗口，权重是 $27c^2$ 而不是 $49c^2$，并且插入的是三次修正线性单元（rectified linear unit, ReLU）的非线性（nonlinearity），而不是一次。一个 *VGG 块*把 `num_convs` 个带填充（padding）的 $3 \times 3$ 卷积配上 ReLU 堆起来，再接 $2 \times 2$、步幅为 2 的最大池化：

```{.python .input #vgg-vgg-blocks  n=2}
%%tab mxnet
def vgg_block(num_convs, num_channels):
    blk = nn.HybridSequential()
    for _ in range(num_convs):
        blk.add(nn.Conv2D(num_channels, kernel_size=3, padding=1,
                          activation='relu'))
    blk.add(nn.MaxPool2D(pool_size=2, strides=2))
    return blk
```

```{.python .input #vgg-vgg-blocks  n=3}
%%tab pytorch
def vgg_block(num_convs, out_channels):
    layers = []
    for _ in range(num_convs):
        layers.append(nn.LazyConv2d(out_channels, kernel_size=3, padding=1))
        layers.append(nn.ReLU())
    layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
    return nn.Sequential(*layers)
```

```{.python .input #vgg-vgg-blocks  n=4}
%%tab tensorflow
def he():  # A new He-normal initializer for each layer
    return dict(kernel_initializer=tf.keras.initializers.VarianceScaling(
        2.0, 'fan_in', 'untruncated_normal'))

def vgg_block(num_convs, num_channels):
    blk = tf.keras.models.Sequential()
    for _ in range(num_convs):
        blk.add(tf.keras.layers.Conv2D(num_channels, kernel_size=3,
                                       padding='same', activation='relu',
                                       **he()))
    blk.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=2))
    return blk
```

```{.python .input #vgg-vgg-blocks}
%%tab jax
def vgg_block(num_convs, in_channels, out_channels, init):
    layers = []
    for _ in range(num_convs):
        layers.append(nnx.Conv(in_channels, out_channels, kernel_size=(3, 3),
                               padding=(1, 1), **init))
        layers.append(nnx.relu)
        in_channels = out_channels
    layers.append(max_pool)
    return nnx.Sequential(*layers)

def max_pool(x):  # 2x2 windows, stride 2
    return nnx.max_pool(x, window_shape=(2, 2), strides=(2, 2))
```

### VGG 网络（The VGG Network）
:label:`subsec_vgg-network`

一个完整的 VGG 网络把这些块串成一列，再接上 AlexNet 的稠密（dense）分类头：两个宽度为 4096 的隐藏层（hidden layer），带暂退法，然后是输出层（output layer）。:numref:`fig_vgg` 把 VGG-11 和 AlexNet 放在一起对比。五个池化阶段（stage）把 $224 \times 224$ 的输入逐级减半到 $7 \times 7$，通道数则逐阶段加倍，直到 512。

![AlexNet（左）与 VGG-11（右），输入都是单通道的 $224 \times 224$ 图像、共十个类别；输入画在底部。AlexNet 的各层是逐层挑的；VGG 重复同一种块，也就是若干 $3 \times 3$ 卷积再接最大池化，通道数逐级变多。](../img/arch-vgg.svg)
:label:`fig_vgg`

因为每个 VGG 块完全由两个整数规定（卷积个数和输出通道数），整条卷积主干（trunk）可以写成一份 `(num_convs, out_channels)` 元组（tuple）的列表（`arch`）。VGG 定义的不是一套焊死的架构，而是一个*参数化的家族*：VGG-11、VGG-16 和 VGG-19 用的是同一个类，差别只在 `arch`。把网络拓扑（topology）当成可组装的数据，而不是手工焊死的代码，是 VGG 最持久的遗产。和 :numref:`sec_alexnet` 一样，本节所有网络的初始化（initialization）都用 He 正态（He-normal）权重，偏置（bias）为零。

:begin_tab:`mxnet`
和 AlexNet 一样，这些网络用 `HybridSequential` 容器和 `HybridBlock` 搭建，再由 `hybridize()` 编译成一张图。Gluon 的 `Dense` 层会把输入展平（flatten），所以头不需要单独的展平层。
:end_tab:

:begin_tab:`pytorch`
和 AlexNet 一样，`Trainer` 会在第一个小批量（minibatch）定下延迟层（lazy layer）的形状之后，对每一层调用 `weight_init`。
:end_tab:

:begin_tab:`tensorflow`
`he()` 给每一层各自的初始化器（initializer），因为 Keras 里未设随机种子（seed）的初始化器，每次调用都会给出同一套数值。
:end_tab:

:begin_tab:`jax`
字典 `init` 把权重初始化器和随机数流送到每一层。
:end_tab:

```{.python .input #vgg-vgg-network-1  n=5}
%%tab mxnet
class VGG(d2l.Classifier):
    def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.HybridSequential()
        for (num_convs, num_channels) in arch:
            self.net.add(vgg_block(num_convs, num_channels))
        self.net.add(*self.head())
        self.net.initialize(init.MSRAPrelu('in', 0))
        self.net.hybridize()

    def head(self):  # AlexNet's fully connected head
        return [nn.Dense(4096, activation='relu'), nn.Dropout(0.5),
                nn.Dense(4096, activation='relu'), nn.Dropout(0.5),
                nn.Dense(self.num_classes)]
```

```{.python .input #vgg-vgg-network-1  n=5}
%%tab pytorch
class VGG(d2l.Classifier):
    def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        conv_blks = [vgg_block(num_convs, out_channels)
                     for (num_convs, out_channels) in arch]
        self.net = nn.Sequential(*conv_blks, *self.head())

    def head(self):  # AlexNet's fully connected head
        return [nn.Flatten(),
                nn.LazyLinear(4096), nn.ReLU(), nn.Dropout(0.5),
                nn.LazyLinear(4096), nn.ReLU(), nn.Dropout(0.5),
                nn.LazyLinear(self.num_classes)]

    def weight_init(self, module):  # He-normal weights, zero biases
        if type(module) in (nn.Linear, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            nn.init.zeros_(module.bias)
```

```{.python .input #vgg-vgg-network-1  n=5}
%%tab tensorflow
class VGG(d2l.Classifier):
    def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = tf.keras.models.Sequential(
            [vgg_block(num_convs, num_channels)
             for (num_convs, num_channels) in arch] + self.head())

    def head(self):  # AlexNet's fully connected head
        layers = tf.keras.layers
        return [layers.Flatten(),
                layers.Dense(4096, activation='relu', **he()),
                layers.Dropout(0.5),
                layers.Dense(4096, activation='relu', **he()),
                layers.Dropout(0.5),
                layers.Dense(self.num_classes, **he())]
```

```{.python .input #vgg-vgg-network-1  n=5}
%%tab jax
class VGG(d2l.Classifier):
    def __init__(self, arch, lr=0.1, num_steps=4690, num_classes=10,
                 input_shape=(224, 224, 1), rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = (nnx.Rngs(params=d2l.get_key(), dropout=d2l.get_key())
                if rngs is None else rngs)
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        init = dict(kernel_init=he, rngs=rngs)
        conv_blks, in_channels = [], input_shape[-1]
        for num_convs, out_channels in arch:
            conv_blks.append(vgg_block(num_convs, in_channels, out_channels,
                                       init))
            in_channels = out_channels
        # Each block halves the height and the width
        height, width = (n // 2 ** len(arch) for n in input_shape[:2])
        self.net = nnx.Sequential(
            *conv_blks, *self.head((height, width, in_channels), init))

    def head(self, shape, init):  # AlexNet's fully connected head
        return [flatten,
                nnx.Linear(math.prod(shape), 4096, **init), nnx.relu,
                nnx.Dropout(0.5, rngs=init['rngs']),
                nnx.Linear(4096, 4096, **init), nnx.relu,
                nnx.Dropout(0.5, rngs=init['rngs']),
                nnx.Linear(4096, self.num_classes, **init)]

def flatten(x):  # One vector per example
    return x.reshape((x.shape[0], -1))
```

:begin_tab:`jax`
`VGG` 以 `input_shape` 接收图像大小，因为 NNX 的层在构建时就要知道输入尺寸：对一张 $h \times w$ 像素、$c$ 个通道的最终特征图，第一个全连接层读入 $h w c$ 个数。
:end_tab:

VGG-11 是原论文里最小的变体。五个块的卷积层数是 (1, 1, 2, 2, 2)，通道数是 (64, 128, 256, 512, 512)，也就是八个卷积层加三个稠密层，一共 11 个带参数的层。我们来看单张 $224 \times 224$ 图像上，中间张量（tensor）的形状。

```{.python .input #vgg-vgg-network-2  n=6}
%%tab mxnet, pytorch
VGG(arch=((1, 64), (1, 128), (2, 256), (2, 512), (2, 512))).layer_summary(
    (1, 1, 224, 224))
```

```{.python .input #vgg-vgg-network-2  n=7}
%%tab tensorflow, jax
VGG(arch=((1, 64), (1, 128), (2, 256), (2, 512), (2, 512))).layer_summary(
    (1, 224, 224, 1))
```

最后一个卷积块输出 $512 \times 7 \times 7$ 的张量，展平后得到 25,088 个特征（feature），送进稠密头。像 AlexNet 那样逐层加总可以看到，VGG-11 有 1.288 亿个参数，每张图像做 75 亿次乘加，是 AlexNet 计算量的八倍。参数和计算再一次完全不在同一处：稠密头持有全部权重的 93%，光是第一张 $25{,}088 \times 4096$ 的矩阵就占了 1.03 亿个参数。

### 训练（Training）

八倍于 AlexNet 的计算量，对一次 Fashion-MNIST 演示来说过重，因此我们训练一个四分之一宽度的 VGG-11，通道数取 16、32、64、128 和 128。它每张图像做 5.12 亿次乘加，大约是 AlexNet 那 9.38 亿的一半。其余训练设置都与 :numref:`sec_alexnet` 一致：上采样（upsampling）到 $224 \times 224$ 的图像，批量（batch）大小 128，以及 10 轮（epoch）随机梯度下降（stochastic gradient descent, SGD），学习率（learning rate）用 :numref:`sec_alexnet` 的预热（warmup）加余弦调度，并复用 AlexNet 的 `configure_optimizers`。

本节里各网络之间唯一会变的超参数（hyperparameter）是峰值学习率。峰值取 0.1 时，下面几个还没有归一化（normalization）的架构会危险地靠近不稳定，偶尔发散（diverge），或停在随机水平（chance）；那些模型改在 0.03 上训练。我们的四分之一宽度 VGG 在 0.1 上训练得很平稳，比 0.03 高出 1.5 到 2 个百分点，所以就用 0.1。

```{.python .input #blocks-training-1}
%%tab mxnet
@d2l.add_to_class(VGG)
def configure_optimizers(self):
    schedule = lambda t: self.lr * d2l.cosine_warmup(  # MXNet counts from 1
        t - 1, self.num_steps, self.num_steps // 10)
    return gluon.Trainer(self.collect_params(), 'sgd', {
        'learning_rate': None, 'lr_scheduler': schedule})
```

```{.python .input #blocks-training-1}
%%tab pytorch
@d2l.add_to_class(VGG)
def configure_optimizers(self):
    optim = torch.optim.SGD(self.parameters(), lr=self.lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(optim, lambda t: (
        d2l.cosine_warmup(t, self.num_steps, self.num_steps // 10)))
    return optim, schedule  # The Trainer steps it after every minibatch
```

```{.python .input #blocks-training-1}
%%tab tensorflow
@d2l.add_to_class(VGG)
def configure_optimizers(self):
    schedule = lambda: self.lr * d2l.cosine_warmup(
        optim.iterations, self.num_steps, self.num_steps // 10)
    optim = tf.keras.optimizers.SGD(schedule)
    return optim
```

```{.python .input #blocks-training-1}
%%tab jax
@d2l.add_to_class(VGG)
def configure_optimizers(self):
    return optax.sgd(lambda t: self.lr * d2l.cosine_warmup(
        t, self.num_steps, self.num_steps // 10))
```

接上余弦预热调度之后，我们在 $224 \times 224$ 的 Fashion-MNIST 上把这个四分之一宽度的 `VGG` 训练 10 轮，并把验证（validation）轨迹存进 `val_acc['VGG']`。

```{.python .input #vgg-training  n=8}
data = d2l.FashionMNIST(batch_size=128, resize=(224, 224))
model = VGG(arch=((1, 16), (1, 32), (2, 64), (2, 128), (2, 128)), lr=0.1,
            num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
val_acc = {'VGG': trainer.history['val_acc']}  # for the comparison below
```

我们的四分之一宽度 VGG，验证准确率（accuracy）大约到 93%，比 AlexNet 高出两个百分点，算术量大约只有一半。公平地说，这里面有不少要归到更高的学习率：若峰值也取 AlexNet 的 0.03，同一个 VGG 最后略低于 92%，我们稍后会核验。不过要留意，把卷积主干收窄并没有治好另一件事。卷积的参数虽然缩到只有 60 万，稠密头仍把 $128 \times 7 \times 7 = 6272$ 个激活（activation）映到 4096 个隐藏单元（hidden unit），占了模型 4310 万参数中的 4250 万，竟高达 99%。块把网络的主体（body）规范住了，头却和以前一样臃肿。

## NiN：$1 \times 1$ 卷积与全局平均池化（NiN: $1 \times 1$ Convolutions and Global Average Pooling）
:label:`sec_nin`

稠密分类头要吃掉数千万参数，因为它为每个通道的每个空间坐标都单独配一个权重，连向每一个隐藏单元。这么大的容量（capacity）只服务于一件事：把最终特征图汇总成类别 logit。NiN 问的是，能不能把这个稠密头整个拿掉，同时让每个卷积块里的非线性更丰富。回想一下，标准卷积再接 ReLU，对每个局部小块（patch）只施加一个经过阈值处理的线性滤波器。要在同一个空间窗口上算出更丰富的非线性函数，又不把卷积核放大，可以堆上逐像素的通道混合层，这正是 :numref:`subsec_1x1` 引入的一乘一卷积。

### NiN 块（NiN Blocks）

$1 \times 1$ 卷积在每个像素上独立地施加同一个全连接层，因此在一次空间卷积之后再接两个 $1 \times 1$ 卷积（各自配上 ReLU），就等于在每个空间位置放上一个只有一个隐藏层的小型多层感知机（multilayer perceptron, MLP），*网络中的网络*这个名字正是由此而来。:numref:`fig_nin` 把 VGG 的稠密头和 NiN 的末尾放在一起对比。

![VGG 的头（左）与 NiN 的末尾（右），都是十个类别；输入画在底部。VGG 把最后一张特征图展平，送进全连接层。暂退法之后，NiN 的最后一块是一个 $3 \times 3$ 卷积和两个 $1 \times 1$ 卷积，最后一个卷积后面没有 ReLU；每个类别输出一个通道，全局平均池化再把每个通道收成一个得分。](../img/arch-nin.svg)
:label:`fig_nin`

```{.python .input #nin-nin-blocks}
%%tab mxnet
def nin_block(num_channels, kernel_size, strides, padding, num_classes=None):
    blk = nn.HybridSequential()
    blk.add(nn.Conv2D(num_channels, kernel_size, strides, padding,
                      activation='relu'),
            nn.Conv2D(num_channels, kernel_size=1, activation='relu'))
    if num_classes is None:
        blk.add(nn.Conv2D(num_channels, kernel_size=1, activation='relu'))
    else:  # Last block: one map of scores per class, no ReLU
        blk.add(nn.Conv2D(num_classes, kernel_size=1))
    return blk
```

```{.python .input #nin-nin-blocks}
%%tab pytorch
def nin_block(out_channels, kernel_size, strides, padding, num_classes=None):
    layers = [
        nn.LazyConv2d(out_channels, kernel_size, strides, padding), nn.ReLU(),
        nn.LazyConv2d(out_channels, kernel_size=1), nn.ReLU()]
    if num_classes is None:
        layers += [nn.LazyConv2d(out_channels, kernel_size=1), nn.ReLU()]
    else:  # Last block: one map of scores per class, no ReLU
        layers.append(nn.LazyConv2d(num_classes, kernel_size=1))
    return nn.Sequential(*layers)
```

```{.python .input #nin-nin-blocks}
%%tab tensorflow
def nin_block(out_channels, kernel_size, strides, padding, num_classes=None):
    Conv2D = tf.keras.layers.Conv2D
    layers = [Conv2D(out_channels, kernel_size, strides=strides,
                     padding=padding, activation='relu', **he()),
              Conv2D(out_channels, 1, activation='relu', **he())]
    if num_classes is None:
        layers.append(Conv2D(out_channels, 1, activation='relu', **he()))
    else:  # Last block: one map of scores per class, no ReLU
        layers.append(Conv2D(num_classes, 1, **he()))
    return tf.keras.models.Sequential(layers)
```

```{.python .input #nin-nin-blocks}
%%tab jax
def nin_block(in_channels, out_channels, kernel_size, strides, padding,
              init, num_classes=None):
    layers = [
        nnx.Conv(in_channels, out_channels, kernel_size, strides=strides,
                 padding=padding, **init), nnx.relu,
        nnx.Conv(out_channels, out_channels, kernel_size=(1, 1), **init),
        nnx.relu]
    if num_classes is None:
        layers += [nnx.Conv(out_channels, out_channels, kernel_size=(1, 1),
                            **init), nnx.relu]
    else:  # Last block: one map of scores per class, no ReLU
        layers.append(nnx.Conv(out_channels, num_classes, kernel_size=(1, 1),
                               **init))
    return nnx.Sequential(*layers)
```

### 全局平均池化（Global Average Pooling）

在骨干（backbone）上，NiN 沿用 AlexNet 前几层的卷积核大小和通道数：三个块分别以宽度 96、256、384 的 $11 \times 11$、$5 \times 5$ 和 $3 \times 3$ 卷积开头，每个块之后是步幅为 2 的 $3 \times 3$ 最大池化。到了网络顶端，NiN 则与 AlexNet 和 VGG 彻底分开。暂退法之后，第四个 384 通道的 NiN 块以一个 $1 \times 1$ 卷积结束，输出通道数等于类别数（Fashion-MNIST 上是 10）；*全局平均池化*再把这十张特征图沿全部空间坐标取平均，直接得到十个类别 logit。池化头本身一个参数也没有，因此最后这个块必须自己学会：在真实类别对应的通道上，给出较高的空间平均响应（response）。

还有一个要紧的实现细节：把 `num_classes` 传进 `nin_block` 时，最后那个 $1 \times 1$ 卷积不再接 ReLU，因为它的输出就是原始的类别 logit。若在 logit 上放 ReLU，就有把某个类别永久“杀死”的风险：一旦某个类别通道在整个数据集的每个空间位置上都变成负数，它的 logit 和梯度（gradient）会一起变成零，随机梯度下降再也无法把它救回来。

全局平均池化在省参数之外，还有第二点概念上的好处。卷积具有平移等变性（translation equivariance），而对全部空间坐标取平均又对置换（permutation）不变，因此得到的类别得分并不依赖于物体出现在图像的*哪里*（边界效应和步幅带来的效应除外）。反过来，展平后的稠密头给每个空间格（spatial cell）分配不同的权重，必须把每个物体在每个位置上重新学一遍。

```{.python .input #nin-nin-model-1}
%%tab mxnet
class NiN(d2l.Classifier):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.HybridSequential()
        self.net.add(
            nin_block(96, kernel_size=11, strides=4, padding=0),
            nn.MaxPool2D(pool_size=3, strides=2),
            nin_block(256, kernel_size=5, strides=1, padding=2),
            nn.MaxPool2D(pool_size=3, strides=2),
            nin_block(384, kernel_size=3, strides=1, padding=1),
            nn.MaxPool2D(pool_size=3, strides=2),
            nn.Dropout(0.5),
            nin_block(384, kernel_size=3, strides=1, padding=1,
                      num_classes=num_classes),
            nn.GlobalAvgPool2D(),
            nn.Flatten())
        self.net.initialize(init.MSRAPrelu('in', 0))
        self.net.hybridize()
```

```{.python .input #nin-nin-model-1}
%%tab pytorch
class NiN(d2l.Classifier):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nin_block(96, kernel_size=11, strides=4, padding=0),
            nn.MaxPool2d(3, stride=2),
            nin_block(256, kernel_size=5, strides=1, padding=2),
            nn.MaxPool2d(3, stride=2),
            nin_block(384, kernel_size=3, strides=1, padding=1),
            nn.MaxPool2d(3, stride=2),
            nn.Dropout(0.5),
            nin_block(384, kernel_size=3, strides=1, padding=1,
                      num_classes=num_classes),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten())

    weight_init = VGG.weight_init  # He-normal weights, zero biases
```

```{.python .input #nin-nin-model-1}
%%tab tensorflow
class NiN(d2l.Classifier):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = tf.keras.models.Sequential([
            nin_block(96, kernel_size=11, strides=4, padding='valid'),
            tf.keras.layers.MaxPool2D(pool_size=3, strides=2),
            nin_block(256, kernel_size=5, strides=1, padding='same'),
            tf.keras.layers.MaxPool2D(pool_size=3, strides=2),
            nin_block(384, kernel_size=3, strides=1, padding='same'),
            tf.keras.layers.MaxPool2D(pool_size=3, strides=2),
            tf.keras.layers.Dropout(0.5),
            nin_block(384, kernel_size=3, strides=1, padding='same',
                      num_classes=num_classes),
            tf.keras.layers.GlobalAvgPool2D()])
```

```{.python .input #nin-nin-model-1}
%%tab jax
class NiN(d2l.Classifier):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = (nnx.Rngs(params=d2l.get_key(), dropout=d2l.get_key())
                if rngs is None else rngs)
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        init = dict(kernel_init=he, rngs=rngs)

        def max_pool(x):  # 3x3 windows, stride 2
            return nnx.max_pool(x, (3, 3), strides=(2, 2))

        self.net = nnx.Sequential(
            nin_block(1, 96, (11, 11), (4, 4), (0, 0), init), max_pool,
            nin_block(96, 256, (5, 5), (1, 1), (2, 2), init), max_pool,
            nin_block(256, 384, (3, 3), (1, 1), (1, 1), init), max_pool,
            nnx.Dropout(0.5, rngs=rngs),
            nin_block(384, 384, (3, 3), (1, 1), (1, 1), init,
                      num_classes=num_classes),
            global_avg_pool)

def global_avg_pool(x):  # Average over height and width (NHWC)
    return x.mean(axis=(1, 2))
```

我们来追踪单张 $224 \times 224$ 输入上的张量形状。

```{.python .input #nin-nin-model-2}
%%tab mxnet, pytorch
NiN().layer_summary((1, 1, 224, 224))
```

```{.python .input #nin-nin-model-2}
%%tab tensorflow, jax
NiN().layer_summary((1, 224, 224, 1))
```

和 AlexNet 一样，空间尺寸从 224 降到 54、26、12，再到 5；最后的 NiN 块给出十张 $5 \times 5$ 的得分图，全局平均池化把它们收成十个 logit。去掉稠密头之后，参数只剩 340 万，仅为 AlexNet 的 7%；总算术量仍大体相当，每张图像 7.98 亿次乘加（AlexNet 是 9.38 亿），因为多出来的 $1 \times 1$ 卷积把计算挪进了卷积主体。

### 训练 NiN（Training NiN）

我们用与 VGG 相同的优化器（optimizer）调度训练 NiN，峰值学习率取 0.03，因为取 0.1 的运行偶尔会发散。

```{.python .input #nin-training}
NiN.configure_optimizers = VGG.configure_optimizers  # AlexNet's schedule
data = d2l.FashionMNIST(batch_size=128, resize=(224, 224))
model = NiN(lr=0.03, num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
val_acc['NiN'] = trainer.history['val_acc']
```

10 轮之后，NiN 的验证准确率大约到 89%，比 AlexNet 大约低两个点，比我们的四分之一宽度 VGG 低四个点。它的训练损失（loss）停在 0.30 附近（AlexNet 大约是 0.22），验证损失跟得很紧，说明在这 10 轮里 NiN 略有欠拟合（underfitting），而没有过拟合（overfitting）。就架构本身而言，NiN 相对它的算术代价只算中等；它长久的影响来自它推广开的两件可复用构件：做通道混合的 $1 \times 1$ 卷积，以及全局平均池化头。

### 给 VGG 换上池化头（A Pooled Head for VGG）

NiN 同时改了卷积主体和分类头，因此单看它的分数，说不清稠密头到底贡献了多少。为了把头干净地分离出来，我们保留完全相同的四分之一宽度 VGG 主体，只替换 `VGG.head`。在 `PooledVGG` 里，全局平均池化汇总最后一块的 128 个输出通道，单独一个线性层（linear layer）再把这 128 个特征直接映到十个类别，从而削掉网络 4310 万参数中的 4250 万（乘加也少掉同样的数目）。

```{.python .input #nin-training-2}
%%tab mxnet
class PooledVGG(VGG):
    def head(self):  # Global average pooling and one fully connected layer
        return [nn.GlobalAvgPool2D(), nn.Dense(self.num_classes)]
```

```{.python .input #nin-training-2}
%%tab pytorch
class PooledVGG(VGG):
    def head(self):  # Global average pooling and one fully connected layer
        return [nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                nn.LazyLinear(self.num_classes)]
```

```{.python .input #nin-training-2}
%%tab tensorflow
class PooledVGG(VGG):
    def head(self):  # Global average pooling and one fully connected layer
        return [tf.keras.layers.GlobalAvgPool2D(),
                tf.keras.layers.Dense(self.num_classes, **he())]
```

```{.python .input #nin-training-2}
%%tab jax
class PooledVGG(VGG):
    def head(self, shape, init):  # Global average pooling, one linear layer
        return [global_avg_pool,
                nnx.Linear(shape[-1], self.num_classes, **init)]
```

`PooledVGG` 和 `NiN` 一样，在 0.1 上可能发散或塌掉，因此我们把 `VGG` 和 `PooledVGG` 都放在同一个峰值学习率 `lr=0.03` 上训练，并把最终的验证准确率存进 `heads`。

```{.python .input #nin-training-3}
heads = {}  # Both heads at peak 0.03, the rate the pooled head tolerates
for net in (VGG, PooledVGG):
    model = net(arch=((1, 16), (1, 32), (2, 64), (2, 128), (2, 128)),
                lr=0.03, num_steps=10 * len(data.train_dataloader()))
    trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
    trainer.fit(model, data)
    heads[net.__name__] = round(trainer.history['val_acc'][-1], 3)
val_acc['PooledVGG'] = trainer.history['val_acc']
heads
```

`PooledVGG` 的验证准确率停在 89--90%，大约比同一 0.03 峰值下带稠密头的 `VGG`（91--92%）低两个百分点，训练损失也更高（约 0.25 对约 0.20）。因此，对这个在 Fashion-MNIST 上训练 10 轮的窄卷积主体来说，稠密头多出来的容量大约值两个准确率百分点，代价是模型 99% 的参数。

## GoogLeNet：多分支块（GoogLeNet: Multi-Branch Blocks）
:label:`sec_googlenet`

到目前为止，每种架构都迫使设计者在每一层选定单一的卷积核大小：$1 \times 1$ 在局部混合通道，$3 \times 3$ 捕捉细纹理（texture），$5 \times 5$ 覆盖更宽的邻域，而真实照片里的物体却以各种尺度（scale）出现。GoogLeNet 干脆绕开这个选择：它的 *Inception 块*用多种卷积核大小并行处理同一输入，再沿通道轴把输出拼接（concatenate）起来。同时跑多种滤波器尺寸，若直接做，参数和计算都会暴涨，因此 GoogLeNet 借用 NiN 的 $1 \times 1$ 卷积，在每个昂贵的空间滤波器之前放一个降维（dimensionality reduction）瓶颈。

### Inception 块（The Inception Block）

如 :numref:`fig_inception` 所示，每个 Inception 块把输入分到四条并行的分支（branch）上：（1）一个 $1 \times 1$ 卷积；（2）一次 $1 \times 1$ 通道缩减，再接一个 $3 \times 3$ 卷积；（3）一次 $1 \times 1$ 通道缩减，再接一个 $5 \times 5$ 卷积；（4）一个步幅为 1 的 $3 \times 3$ 最大池化，再接一个 $1 \times 1$ 卷积。每条分支都对输入做填充，以保持空间上的高和宽，这样四路输出才能沿通道维干净地拼在一起。各分支的通道数是调节旋钮，用来把容量分给不同的尺度。（这个块的名字俏皮地指向电影 *Inception*，以及深度学习里的那句口头禅 “we need to go deeper”，也就是“我们得再深一点”。）

![Inception 块；输入画在底部。四条并行分支用不同的卷积核大小读取同一输入；$1 \times 1$ 卷积在 $3 \times 3$ 和 $5 \times 5$ 卷积之前减少通道数；各分支的输出沿通道维拼接。图中的形状是 GoogLeNet 在 $224 \times 224$ 输入上的第一个 Inception 块。](../img/arch-inception-block.svg)
:label:`fig_inception`

```{.python .input #googlenet-inception-blocks}
%%tab mxnet
class Inception(nn.HybridBlock):
    # c1--c4 are the numbers of output channels of the four branches
    def __init__(self, c1, c2, c3, c4):
        super().__init__()
        self.b1_1 = nn.Conv2D(c1, kernel_size=1, activation='relu')
        self.b2_1 = nn.Conv2D(c2[0], kernel_size=1, activation='relu')
        self.b2_2 = nn.Conv2D(c2[1], kernel_size=3, padding=1,
                              activation='relu')
        self.b3_1 = nn.Conv2D(c3[0], kernel_size=1, activation='relu')
        self.b3_2 = nn.Conv2D(c3[1], kernel_size=5, padding=2,
                              activation='relu')
        self.b4_1 = nn.MaxPool2D(pool_size=3, strides=1, padding=1)
        self.b4_2 = nn.Conv2D(c4, kernel_size=1, activation='relu')

    def forward(self, x):
        b1 = self.b1_1(x)
        b2 = self.b2_2(self.b2_1(x))
        b3 = self.b3_2(self.b3_1(x))
        b4 = self.b4_2(self.b4_1(x))
        return mnp.concatenate((b1, b2, b3, b4), axis=1)
```

```{.python .input #googlenet-inception-blocks}
%%tab pytorch
class Inception(nn.Module):
    # c1--c4 are the numbers of output channels of the four branches
    def __init__(self, c1, c2, c3, c4):
        super().__init__()
        self.b1_1 = nn.LazyConv2d(c1, kernel_size=1)
        self.b2_1 = nn.LazyConv2d(c2[0], kernel_size=1)
        self.b2_2 = nn.LazyConv2d(c2[1], kernel_size=3, padding=1)
        self.b3_1 = nn.LazyConv2d(c3[0], kernel_size=1)
        self.b3_2 = nn.LazyConv2d(c3[1], kernel_size=5, padding=2)
        self.b4_1 = nn.MaxPool2d(kernel_size=3, stride=1, padding=1)
        self.b4_2 = nn.LazyConv2d(c4, kernel_size=1)

    def forward(self, x):
        b1 = F.relu(self.b1_1(x))
        b2 = F.relu(self.b2_2(F.relu(self.b2_1(x))))
        b3 = F.relu(self.b3_2(F.relu(self.b3_1(x))))
        b4 = F.relu(self.b4_2(self.b4_1(x)))
        return torch.cat((b1, b2, b3, b4), dim=1)
```

```{.python .input #googlenet-inception-blocks}
%%tab tensorflow
class Inception(tf.keras.Model):
    # c1--c4 are the numbers of output channels of the four branches
    def __init__(self, c1, c2, c3, c4):
        super().__init__()
        def Conv2D(*args, **kwargs):  # ReLU, He-normal initializer
            return tf.keras.layers.Conv2D(*args, activation='relu',
                                          **kwargs, **he())
        self.b1_1 = Conv2D(c1, 1)
        self.b2_1 = Conv2D(c2[0], 1)
        self.b2_2 = Conv2D(c2[1], 3, padding='same')
        self.b3_1 = Conv2D(c3[0], 1)
        self.b3_2 = Conv2D(c3[1], 5, padding='same')
        self.b4_1 = tf.keras.layers.MaxPool2D(3, 1, padding='same')
        self.b4_2 = Conv2D(c4, 1)

    def call(self, x):
        b1 = self.b1_1(x)
        b2 = self.b2_2(self.b2_1(x))
        b3 = self.b3_2(self.b3_1(x))
        b4 = self.b4_2(self.b4_1(x))
        return tf.concat((b1, b2, b3, b4), axis=-1)
```

```{.python .input #googlenet-inception-blocks}
%%tab jax
class Inception(nnx.Module):
    # c1--c4 are the numbers of output channels of the four branches
    def __init__(self, in_channels, c1, c2, c3, c4, init):
        self.b1_1 = nnx.Conv(in_channels, c1, kernel_size=(1, 1), **init)
        self.b2_1 = nnx.Conv(in_channels, c2[0], kernel_size=(1, 1), **init)
        self.b2_2 = nnx.Conv(c2[0], c2[1], kernel_size=(3, 3),
                             padding='SAME', **init)
        self.b3_1 = nnx.Conv(in_channels, c3[0], kernel_size=(1, 1), **init)
        self.b3_2 = nnx.Conv(c3[0], c3[1], kernel_size=(5, 5),
                             padding='SAME', **init)
        self.b4_2 = nnx.Conv(in_channels, c4, kernel_size=(1, 1), **init)

    def __call__(self, x):
        b1 = nnx.relu(self.b1_1(x))
        b2 = nnx.relu(self.b2_2(nnx.relu(self.b2_1(x))))
        b3 = nnx.relu(self.b3_2(nnx.relu(self.b3_1(x))))
        pooled = nnx.max_pool(x, window_shape=(3, 3), strides=(1, 1),
                              padding='SAME')
        b4 = nnx.relu(self.b4_2(pooled))
        return jnp.concatenate((b1, b2, b3, b4), axis=-1)
```

GoogLeNet 的第一个 Inception 块，把 $1 \times 1$ 通道缩减省下的计算展示得很清楚。在 $224 \times 224$ 的输入上，它收到的是分辨率 $28 \times 28$、共 192 个通道（:numref:`fig_inception`）。各分支宽度为 $c_1 = 64$、$c_2 = (96, 128)$、$c_3 = (16, 32)$、$c_4 = 32$，于是输出 $64 + 128 + 32 + 32 = 256$ 个通道，分辨率仍是 $28 \times 28$。若直接用 $5 \times 5$ 卷积从 192 个通道连到 32 个，需要 $25 \cdot 192 \cdot 32 = 153{,}600$ 个权重。先把 192 个通道投影（projection）到 16 个，$1 \times 1$ 缩减只花 $192 \cdot 16 = 3{,}072$ 个权重，再加上 $5 \times 5$ 滤波器的 $25 \cdot 16 \cdot 32 = 12{,}800$，一共 15,872 个权重，参数和乘加都将近降到原来的十分之一。在昂贵的空间卷积之前放一个窄的 $1 \times 1$ 投影，就叫做*瓶颈*；它后来成了深度视觉里用得最广的构件之一，并在 :numref:`subsec_resnext` 和 :numref:`sec_efficient_cnns` 里再次出现。

### 茎、主体与头（Stem, Body, and Head）

在宏观层面上，GoogLeNet 确立了几乎所有现代视觉骨干都共用的三段式*茎–主体–头*蓝图。*茎*（stem）用短短一叠标准卷积和池化吃进原始像素（这里是三个卷积和两次最大池化），把空间分辨率迅速降到八分之一，同时扩到 192 个通道。*主体*把九个 Inception 块排成三段，段内分别是两个、五个和两个块，段与段之间用步幅为 2 的最大池化隔开。最后，*头*采用 NiN 的紧凑设计：全局平均池化，再接单独一个线性分类层。

九个 Inception 块里，各分支的宽度是原论文手工调出来的，并不是由一个简单公式推出来的。和 VGG 一样，我们把整份配置编码成结构化数据：一个由各阶段组成的元组，每个阶段里再为每个 Inception 块放一个配置元组：

```{.python .input #blocks-stem-body-and-head-1}
googlenet_arch = (
    ((64, (96, 128), (16, 32), 32), (128, (128, 192), (32, 96), 64)),
    ((192, (96, 208), (16, 48), 64), (160, (112, 224), (24, 64), 64),
     (128, (128, 256), (24, 64), 64), (112, (144, 288), (32, 64), 64),
     (256, (160, 320), (32, 128), 128)),
    ((256, (160, 320), (32, 128), 128), (384, (192, 384), (48, 128), 128)))
```

把 `arch` 传进 `GoogLeNet`，就组装出茎、由最大池化隔开的三个 Inception 阶段，以及全局池化头。

```{.python .input #blocks-stem-body-and-head-2}
%%tab mxnet
class GoogLeNet(d2l.Classifier):
    def __init__(self, arch=googlenet_arch, lr=0.1, num_steps=4690,
                 num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        pool = lambda: nn.MaxPool2D(pool_size=3, strides=2, padding=1)
        stem = nn.HybridSequential()
        stem.add(nn.Conv2D(64, kernel_size=7, strides=2, padding=3,
                           activation='relu'), pool(),
                 nn.Conv2D(64, kernel_size=1, activation='relu'),
                 nn.Conv2D(192, kernel_size=3, padding=1, activation='relu'),
                 pool())
        body = []
        for group in arch:
            blk = nn.HybridSequential()
            blk.add(*[Inception(*c) for c in group])
            body.append(blk)
        self.net = nn.HybridSequential()
        self.net.add(stem, body[0], pool(), body[1], pool(), body[2],
                     nn.GlobalAvgPool2D(), nn.Dense(num_classes))
        self.net.initialize(init.MSRAPrelu('in', 0))
        self.net.hybridize()
```

```{.python .input #blocks-stem-body-and-head-2}
%%tab pytorch
class GoogLeNet(d2l.Classifier):
    def __init__(self, arch=googlenet_arch, lr=0.1, num_steps=4690,
                 num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        pool = lambda: nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        stem = nn.Sequential(
            nn.LazyConv2d(64, kernel_size=7, stride=2, padding=3), nn.ReLU(),
            pool(),
            nn.LazyConv2d(64, kernel_size=1), nn.ReLU(),
            nn.LazyConv2d(192, kernel_size=3, padding=1), nn.ReLU(), pool())
        body = [nn.Sequential(*[Inception(*c) for c in group])
                for group in arch]
        head = nn.Sequential(nn.AdaptiveAvgPool2d((1, 1)), nn.Flatten(),
                             nn.LazyLinear(num_classes))
        self.net = nn.Sequential(stem, body[0], pool(), body[1], pool(),
                                 body[2], head)

    weight_init = VGG.weight_init  # He-normal weights, zero biases
```

```{.python .input #blocks-stem-body-and-head-2}
%%tab tensorflow
class GoogLeNet(d2l.Classifier):
    def __init__(self, arch=googlenet_arch, lr=0.1, num_steps=4690,
                 num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        layers = tf.keras.layers
        # Pad 1 on every side: 'same' pads unevenly at stride 2
        pool = lambda: tf.keras.Sequential([layers.ZeroPadding2D(1),
                                            layers.MaxPool2D(3, strides=2)])
        stem = tf.keras.Sequential([
            layers.ZeroPadding2D(3),
            layers.Conv2D(64, 7, strides=2, activation='relu', **he()),
            pool(),
            layers.Conv2D(64, 1, activation='relu', **he()),
            layers.Conv2D(192, 3, padding='same', activation='relu', **he()),
            pool()])
        body = [tf.keras.Sequential([Inception(*c) for c in group])
                for group in arch]
        head = tf.keras.Sequential([layers.GlobalAvgPool2D(),
                                    layers.Dense(num_classes, **he())])
        self.net = tf.keras.Sequential([stem, body[0], pool(), body[1],
                                        pool(), body[2], head])
```

```{.python .input #blocks-stem-body-and-head-2}
%%tab jax
class GoogLeNet(d2l.Classifier):
    def __init__(self, arch=googlenet_arch, lr=0.1, num_steps=4690,
                 num_classes=10, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        init = dict(kernel_init=he, rngs=rngs)

        def pool(x):  # 3x3 windows, stride 2; 'SAME' would pad unevenly
            return nnx.max_pool(x, window_shape=(3, 3), strides=(2, 2),
                                padding=((1, 1), (1, 1)))

        stem = nnx.Sequential(
            nnx.Conv(1, 64, kernel_size=(7, 7), strides=(2, 2), padding=3,
                     **init), nnx.relu, pool,
            nnx.Conv(64, 64, kernel_size=(1, 1), **init), nnx.relu,
            nnx.Conv(64, 192, kernel_size=(3, 3), padding='SAME', **init),
            nnx.relu, pool)
        body, in_channels = [], 192
        for group in arch:
            blocks = []
            for c1, c2, c3, c4 in group:
                blocks.append(Inception(in_channels, c1, c2, c3, c4, init))
                in_channels = c1 + c2[1] + c3[1] + c4
            body.append(nnx.Sequential(*blocks))
        head = nnx.Sequential(global_avg_pool,
                              nnx.Linear(in_channels, num_classes, **init))
        self.net = nnx.Sequential(stem, body[0], pool, body[1], pool,
                                  body[2], head)
```

步幅为 2 的下采样一共五次：茎里三次（开头的 $7 \times 7$ 卷积，加上两次最大池化），Inception 各阶段之间两次。GoogLeNet 因此把空间分辨率缩到三十二分之一。为了让 Fashion-MNIST 的训练保持轻快，我们把输入缩放到 $96 \times 96$，于是三个 Inception 阶段分别工作在 $12 \times 12$、$6 \times 6$ 和 $3 \times 3$，通道深度则从茎之后的 192 升到 480、832，再到 1024。

```{.python .input #googlenet-googlenet-model-7}
%%tab mxnet, pytorch
GoogLeNet().layer_summary((1, 1, 96, 96))
```

```{.python .input #googlenet-googlenet-model-7}
%%tab tensorflow, jax
GoogLeNet().layer_summary((1, 96, 96, 1))
```

GoogLeNet 远远是本节最深的架构，沿最长路径有 22 个带参数的层（茎里三个，九个 Inception 块每个两层，再加上线性头）。和 NiN 一样，我们把峰值学习率放在 0.03，因为取 0.1 的运行偶尔会停在随机水平。下面的比较要记住一个实验细节：训练用的是 $96 \times 96$ 而不是 $224 \times 224$，因此 GoogLeNet 的 600 万参数，每张图像只需要 2.76 亿次乘加。

```{.python .input #blocks-stem-body-and-head-3}
GoogLeNet.configure_optimizers = VGG.configure_optimizers
data = d2l.FashionMNIST(batch_size=128, resize=(96, 96))
model = GoogLeNet(lr=0.03, num_steps=10 * len(data.train_dataloader()))
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
val_acc['GoogLeNet'] = trainer.history['val_acc']
```

10 轮之后，GoogLeNet 的验证准确率接近 91%，与同一峰值学习率下的 AlexNet 持平，训练损失略低（略低于 0.20），与之对应的验证损失大约是 0.25。

## 比较这些网络（Comparing the Networks）

余弦调度把学习率平滑地衰减到零，因此四个模型最后一轮的验证准确率都很稳，可以直接比较：

```{.python .input #blocks-comparing-the-networks}
{name: round(acc[-1], 3) for name, acc in val_acc.items()}  # After 10 epochs
```

:numref:`tab_blocks_scoreboard` 把 LeNet、AlexNet 和本节的四种架构放在一起，列出输入分辨率、参数量、每张图像的乘加、峰值学习率，以及 Fashion-MNIST 上的验证准确率。

:参数、乘加和 Fashion-MNIST 验证准确率，对象是 :numref:`sec_lenet`、:numref:`sec_alexnet` 与本节的各个网络。乘加按训练时的输入尺寸、对每张图像计算。准确率是在所给峰值学习率下训练 10 轮之后的结果，写成重复运行上的范围；只给一个数，表示各次运行相差不超过半个百分点。LeNet 的数字是在恒定学习率下训练 30 轮之后。
:label:`tab_blocks_scoreboard`

| 网络 | 输入 | 参数 | 乘加 | 峰值学习率 | 验证准确率 |
|:--|:--|--:|--:|--:|:--|
| LeNet | $28 \times 28$ | 0.06M | 0.4M | 2.0 | 88–90%（30 轮） |
| AlexNet | $224 \times 224$ | 46.8M | 938M | 0.03 | 91% |
| VGG，四分之一宽度 | $224 \times 224$ | 43.1M | 512M | 0.1 | 93% |
| VGG，四分之一宽度 | $224 \times 224$ | 43.1M | 512M | 0.03 | 91–92% |
| VGG，四分之一宽度，池化头 | $224 \times 224$ | 0.6M | 470M | 0.03 | 89–90% |
| NiN | $224 \times 224$ | 3.4M | 798M | 0.03 | 89% |
| GoogLeNet | $96 \times 96$ | 6.0M | 276M | 0.03 | 91% |

从 :numref:`tab_blocks_scoreboard` 里，有三条特别突出：

1. **算术量本身并不决定准确率：** 四分之一宽度的 VGG 只用 AlexNet 一半的乘加，准确率却最高；NiN 花的计算几乎和 AlexNet 一样多，结果却低两个点。
2. **瓶颈和茎里的下采样，同时砍掉参数量与像素预算：** GoogLeNet 以少 $8\times$ 的参数（6.0M 对 46.8M）和 $96 \times 96$ 的输入（276M 次乘加；不过在 $224 \times 224$ 上，GoogLeNet 大约要做 ~1.5B 次乘加）达到 AlexNet 的 91%。
3. **全局平均池化用窄主干上的一小段准确率，换来大量的参数节省：** 把 `VGG` 的稠密头换成全局平均池化（`PooledVGG`），去掉 99% 的参数（43.1M $\to$ 0.6M），在 Fashion-MNIST 上的代价大约是 2 个百分点；而在 ImageNet 上，GoogLeNet 更深的主体配上池化头，明显胜过 144M 参数的 VGG 模型。

还要注意这四个网络共同的天花板：都没有归一化中间激活；若没有辅助头或分阶段预训练（pretraining），也都没有超过约 22 层；而且 NiN、`PooledVGG` 和 GoogLeNet 在峰值学习率从 0.03 升到 0.1 时都会变得不稳定。:numref:`sec_batch_norm` 会直接处理这种尺度上的脆弱。

## 小结

AlexNet 之后，深度视觉从逐层手工设计，转到用模块化的块来组装。VGG 引入可重复的、带填充的 $3 \times 3$ 卷积与池化堆叠，表明小卷积核叠起来，就能以更少的权重、更多的非线性覆盖宽的感受野，同时把网络拓扑变成数据。NiN 引入逐像素的 $1 \times 1$ 通道混合，并用没有参数的全局平均池化，换掉巨大的稠密分类头（在 AlexNet 和 VGG 里，这种头持有超过 90% 的权重）。GoogLeNet 把多尺度的并行分支和 $1 \times 1$ 瓶颈放进干净的茎–主体–头布局。在共用的余弦预热调度下，于 Fashion-MNIST 上，四分之一宽度的 VGG 准确率领先，GoogLeNet 以八分之一的参数追平 AlexNet，而把 VGG 的稠密头换成全局平均池化，可以省下 99% 的参数，代价大约是两个百分点。

## 练习

1. **从配置写出 VGG-16。** VGG-16 在五个块里堆了 13 个卷积层，`arch=((2, 64), (2, 128), (3, 256), (3, 512), (3, 512))`，并在 $224 \times 224$ 的红绿蓝（RGB）图像上接三个全连接层，单元数分别是 4096、4096 和 1000。
    1. 用手把参数和乘加算清楚，卷积主体和全连接头分开算，再把总数与 :citet:`Simonyan.Zisserman.2014` 报告的 1.38 亿参数核对。
    1. 单独哪一层的参数最多？哪些层的乘加最多？为什么其中几个卷积层会打成平手？

1. [code] **原始分辨率。** Fashion-MNIST 的图像是 $28 \times 28$，上采样到 $224 \times 224$ 花了计算，却没有多出信息。
    1. 在缩放到 $56 \times 56$ 和 $84 \times 84$ 的图像上训练四分之一宽度的 `VGG`（`arch=((1, 16), (1, 32), (2, 64), (2, 128), (2, 128))`，`lr=0.1`）。说出每种分辨率下、进入稠密头的那张特征图的空间尺寸，并把验证准确率和每轮时间与 $224 \times 224$ 的那次运行比较。
    1. 按现在的写法，`GoogLeNet` 可以接受 $28 \times 28$ 的输入，因为每一次步幅为 2 的操作都会做填充，从而把分辨率减半（向上取整）。计算 $28 \times 28$ 输入上，三个 Inception 阶段各自工作在什么空间分辨率。到了最后一段，$3 \times 3$ 和 $5 \times 5$ 分支算的是什么？

1. **省下来的量从哪来。** ● 用本节给出的层数，以及 :numref:`tab_alexnet_cost`：
    1. 对单通道、$224 \times 224$、10 个类别的图像，把 VGG-11、`NiN` 和 `GoogLeNet` 的参数与乘加拆开，分成卷积层和分类头两部分。
    1. 相对 VGG-11，`NiN` 省下的参数是主体里更多，还是头里更多？`GoogLeNet` 呢？对乘加回答同样的问题，并指出每一项节省对应哪一个设计选择。

1. [code] **单分支的 Inception 消融（ablation）。** ● 做一个 `GoogLeNet` 的变体：它的 Inception 块只保留带 $1 \times 1$ 缩减的那条 $3 \times 3$ 分支，让这个 $3 \times 3$ 卷积输出的通道数等于原来四条分支合在一起的通道数，并选择 $1 \times 1$ 缩减的宽度，使每个块的参数量与原来相差不超过 10%。在 $96 \times 96$ 的 Fashion-MNIST 上训练两个网络，比较验证准确率。这个结果对“在一个块里混合多种卷积核大小”说明了什么？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/77)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/78)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/277)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/18002)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §7.2]{.kicker}

块、瓶颈与分支：VGG、NiN、GoogLeNet<br>**可重复的 $3\times 3$ 块 · $1\times 1$ 通道混合 · 全局平均池化 · 多分支 Inception**
:::
:::

::: {.slide title="AlexNet 逐层设计的两处结构缺陷（Two Structural Flaws in AlexNet's Layer-by-Layer Design）"}
[动机与设计上的瓶颈]{.kicker}

::: {.cols .vc}
::: {.col}
- **没有章法的层清单：** 逐层去挑 $11 \times 11$、$5 \times 5$ 和 $3 \times 3$ 的卷积核，给不出 20 层以上网络一套成体系的模板。
- **43M 参数的稠密头：** 持有 AlexNet 92% 的权重，乘加却只占 5%。
- **三条出路：** **VGG**（$3 \times 3$ 块）、**NiN**（$1 \times 1$ 卷积 + 全局平均池化），以及 **GoogLeNet**（在茎–主体–头的布局里，使用多分支的 $1 \times 1$ 瓶颈）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-blocks-three-solutions
:::
:::
:::

::: {.slide title="为什么堆窄的 3×3 卷积，而不是用大卷积核？（Why Stack Narrow 3×3 Convolutions Over Large Kernels?）"}
[VGG：单位浮点运算的感受野]{.kicker}

::: {.cols .vc}
::: {.col}
- **对齐的感受野：** 两层 $3 \times 3$ 覆盖 $5 \times 5$；三层 $3 \times 3$ 覆盖 $7 \times 7$（$r = 2k+1$）。
- **更少的权重与乘加：** 两层 $3 \times 3$ 用 $18c^2$，对照 $25c^2$（**少 28%**）；三层 $3 \times 3$ 用 $27c^2$，对照 $49c^2$（**少 45%**）。
- **更丰富的非线性：** 放进 $k$ 次 ReLU，而不是 1 次。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-vgg-rf-efficiency
:::
:::
:::

::: {.slide title="实现一个可复用的 VGG 块（Implementing a Reusable VGG Block）" except="tensorflow"}
[VGG：模块化的块代码]{.kicker}

一个 VGG 块把带填充的 $3\times 3$ 卷积重复 `num_convs` 次（$p=1$，保持高和宽），再接 $2\times 2$、步幅为 2 的最大池化，把空间尺寸减半：

@vgg-vgg-blocks
:::

::: {.slide title="实现一个可复用的 VGG 块（Implementing a Reusable VGG Block）" only="tensorflow"}
[VGG：模块化的块代码]{.kicker}

一个 VGG 块把带填充的 $3\times 3$ 卷积重复 `num_convs` 次（`padding='same'`，保持高和宽），再接 $2\times 2$、步幅为 2 的最大池化，把空间尺寸减半：

```{.python #blocks-exercises}
def vgg_block(num_convs, num_channels):
    blk = tf.keras.models.Sequential()
    for _ in range(num_convs):
        blk.add(tf.keras.layers.Conv2D(num_channels, kernel_size=3,
                                       padding='same', activation='relu'))
    blk.add(tf.keras.layers.MaxPool2D(pool_size=2, strides=2))
    return blk
```
:::

::: {.slide title="网络拓扑即数据：VGG 家族（Network Topology as Data: The VGG Family）"}
[VGG：参数化的架构]{.kicker}

每个 VGG 块都由一个 `(num_convs, out_channels)` 元组定义，因此把一份 `arch` 列表交给同一个类，就指定了整个架构家族：

::: {.cols .vc}
::: {.col}
- **VGG-11 的规格：** `arch = ((1, 64), (1, 128), (2, 256), (2, 512), (2, 512))`（8 个卷积 + 3 个稠密层 = 11 层）。
- **分辨率与宽度的配合：** 五次步幅为 2 的池化把 $224$ $\to$ $112$ $\to$ $56$ $\to$ $28$ $\to$ $14$ $\to$ $7$ 逐级减半，通道则 $64$ $\to$ $128$ $\to$ $256$ $\to$ $512$ 逐级加倍，使每层计算量 $h w c^2$ 在各阶段大致保持不变。
- **VGG-16 与 VGG-19：** 只把 `arch` 改成 `(2, 2, 3, 3, 3)` 或 `(2, 2, 4, 4, 4)` 个块，类的代码不用动。
:::

::: {.col .fig}
![](../img/arch-vgg.svg){.nostretch width=56%}
:::
:::
:::

::: {.slide title="VGG-11 的形状，以及 103M 参数的稠密瓶颈（VGG-11 Shapes and the 103M-Parameter Dense Bottleneck）" layout="tall-output"}
[VGG：资源账本]{.kicker}

在 $224\times 224$ 的输入上查看 VGG-11 就会看到：把卷积主干模块化之后，分类头比 AlexNet 的还要臃肿：

::: {.cols}
::: {.col}
- **卷积主干：** 8 层持有 $9.2\text{M}$ 个参数（7%），并完成 $7.43\text{G}$ 次乘加（占计算量的 98%，是 AlexNet 的 $8\times$）。
- **展平后的稠密头：** 最后的 $512 \times 7 \times 7$ 特征图展平成 $25{,}088$ 个特征，于是第一张稠密矩阵是 $25{,}088 \times 4096 = 102.8\text{M}$ 个权重（三个稠密层合计 $119.6\text{M}$，即 **VGG-11 全部 128.8M 参数的 93%**）。
:::

::: {.col .fig}
@!vgg-vgg-network-2
:::
:::
:::

::: {.slide title="在 Fashion-MNIST 上训练四分之一宽度的 VGG-11（Training Quarter-Width VGG-11 on Fashion-MNIST）"}
[VGG：实验证据]{.kicker}

把通道宽度按四倍缩小到 `(16, 32, 64, 128, 128)`，计算量降到 $512\text{M}$ 次乘加（AlexNet 的一半），并且在峰值学习率 $\eta_0 = 0.1$ 上训练得很平稳：

::: {.cols .vc}
::: {.col}
- **准确率与计算量：** 四分之一宽度的 VGG 在 10 轮里达到 **$\approx 93\%$** 的验证准确率，比 AlexNet 高出 2 个点，算术量只有一半（在 AlexNet 的 $\eta_0 = 0.03$ 上则是 $91\text{--}92\%$）。
- **头的问题仍在：** 主干一收窄，卷积权重降到 $0.6\text{M}$，可稠密头（$6272$ $\to$ $4096$ $\to$ $4096$ $\to$ $10$）仍持有 **$43.1\text{M}$ 个参数中的 $42.5\text{M}$（99%）**。
:::

::: {.col .fig}
@!vgg-training
:::
:::
:::

::: {.slide title="NiN：用 1×1 卷积做逐像素的通道混合（NiN: Per-Pixel Channel Mixing with 1×1 Convolutions）"}
[网络中的网络 NiN]{.kicker}

::: {.cols .vc}
::: {.col}
@nin-nin-blocks

- **逐像素共享的多层感知机：** 在每个 $k \times k$ 空间卷积之后，于每一个 $(x, y)$ 上再接两个跨通道的 $1 \times 1$ 卷积和 ReLU。
:::

::: {.col .fig}
@fig:ch07-mcnn-nin-per-pixel-mlp
:::
:::
:::

::: {.slide title="全局平均池化去掉 43M 参数的头（Global Average Pooling Eliminates the 43M-Parameter Head）"}
[NiN：没有参数的分类头]{.kicker}

NiN 不把特征图展平后送进巨大的稠密层，而是让最后一块直接投影到 $K$ 个类别通道，再对每个通道做空间平均：

::: {.cols .vc}
::: {.col}
- **零参数的空间汇总：** 最后的 NiN 块为每个类别给出一张 $h \times w$ 的特征图（$K=10$），*全局平均池化*对每张 $5\times 5$ 的图取平均，得到 $10$ 个类别 logit：
  $$z_k = \frac{1}{h w} \sum_{x=1}^h \sum_{y=1}^w X_{k, x, y}$$
- **内置的平移不变性（translation invariance）：** 对全部 $(x,y)$ 坐标取平均之后，类别得分不再随物体出现的位置而变。
- **参数削减 14×：** 参数总量从 AlexNet 的 $46.8\text{M}$ 降到 **$3.4\text{M}$**（$798\text{M}$ 次乘加）。
:::

::: {.col .fig}
![](../img/arch-nin.svg){.nostretch width=82%}
:::
:::
:::

::: {.slide title="关键陷阱：决不要在最终的 logit 图上放 ReLU（Critical Pitfall: Never Put a ReLU on Final Logit Maps）"}
[NiN：训练与实现上的陷阱]{.kicker}

把 `num_classes` 传给最后的 `nin_block` 时，最后那个 $1\times 1$ 卷积后面必须去掉 ReLU，否则网络训不起来：

::: {.cols .vc}
::: {.col}
- **类别死亡的失效模式：** 若最后的 $1\times 1$ 层后面接了 ReLU，任何一个类别通道只要 $5\times 5$ 个空间位置全部变成负数，就会处处被钳到 $0$，于是 logit $z_k = 0$，梯度 $\partial L / \partial W = 0$ 恒成立，这个类别就被永久杀死。
- **在 Fashion-MNIST 上训练 NiN：** 峰值学习率 $\eta_0 = 0.03$ 时，NiN 的验证准确率达到 $\approx 89\%$（训练损失 $\approx 0.30$，10 轮里略有欠拟合，而没有过拟合）。
:::

::: {.col .fig}
@!nin-training
:::
:::
:::

::: {.slide title="对照消融：在 VGG 上做全局平均池化（Controlled Ablation: Global Average Pooling on VGG）"}
[头的消融：VGG 与 PooledVGG]{.kicker}

::: {.cols .vc}
::: {.col}
@-nin-training-2
:::

::: {.col .fig}
@fig:ch07-mcnn-vgg-vs-pooled-vgg
:::
:::
:::

::: {.slide title="对照消融：在 VGG 上做全局平均池化（续）（Controlled Ablation: Global Average Pooling on VGG (cont.)）"}
[头的消融：VGG 与 PooledVGG]{.kicker}

在峰值学习率 0.03 上训练带稠密头的 `VGG`：

@!nin-training-3[out=1]
:::

::: {.slide title="对照消融：在 VGG 上做全局平均池化（结果）（Controlled Ablation: Global Average Pooling on VGG (result)）"}
[头的消融：VGG 与 PooledVGG]{.kicker}

以同一学习率训练 `PooledVGG`，然后给出两者最终的验证准确率：

@!nin-training-3[out=2-]
:::

::: {.slide title="GoogLeNet：多尺度并行分支与瓶颈（GoogLeNet: Multi-Scale Parallel Branches and Bottlenecks）"}
[GoogLeNet 与 Inception 块]{.kicker}

自然图像里的物体，空间尺度可以差得非常远。GoogLeNet 的 *Inception 块*不为每一层绑死一种卷积核大小，而是跑四条并行分支，再沿通道轴把输出拼接起来：

::: {.cols .vc}
::: {.col}
- **四个并行的空间尺度：**
  1. $1\times 1$ 卷积（$c_1$ 个通道）：逐像素的通道特征。
  2. $1\times 1$ 缩减 $\to$ $3\times 3$ 卷积（$c_{2,1} \to c_{2,2}$ 个通道）。
  3. $1\times 1$ 缩减 $\to$ $5\times 5$ 卷积（$c_{3,1} \to c_{3,2}$ 个通道）。
  4. 步幅为 1 的 $3\times 3$ 最大池化 $\to$ $1\times 1$ 卷积（$c_4$ 个通道）。
- **1×1 的降维瓶颈：** 在昂贵的 $3\times 3$ 与 $5\times 5$ 滤波器之前，把输入通道 $c_{\textrm{i}}$ 挤进一个窄的中间子空间。
:::

::: {.col .fig}
![](../img/arch-inception-block.svg){.nostretch width=88%}
:::
:::
:::

::: {.slide title="实现四分支的 Inception 块（Implementing the Four-Branch Inception Block）"}
[GoogLeNet：块的代码]{.kicker}

`same` 填充让四条分支的输出一样大，以便沿通道拼接：

@googlenet-inception-blocks
:::

::: {.slide title="为什么 1×1 瓶颈把空间滤波器的代价降到十分之一（Why 1×1 Bottlenecks Cut Spatial Filter Cost Tenfold）"}
[GoogLeNet：瓶颈的算术]{.kicker}

::: {.cols .vc}
::: {.col}
- **直接的 $5 \times 5$ 分支（$192 \to 32$）：** 要 $25 \cdot 192 \cdot 32 = 153{,}600$ 个权重（在 $28 \times 28$ 上是 $120.4\textrm{M}$ 次乘加）。
- **带 $1 \times 1$ 瓶颈（$192 \to 16 \to 32$）：** 要 $3{,}072 + 12{,}800 = 15{,}872$ 个权重（$12.4\textrm{M}$ 次乘加），参数和计算都是 **$9.7\times$ 的缩减**。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-inception-bottleneck-math
:::
:::
:::

::: {.slide title="茎–主体–头的宏观蓝图（The Stem–Body–Head Macro Blueprint）"}
[GoogLeNet：宏观架构]{.kicker}

GoogLeNet 确立的三段式宏观模板，后来被 ResNet、MobileNet、ConvNeXt 和 RegNet 沿用：

::: {.cols}
::: {.col}
- **快速下采样的茎：** 一个步幅为 2 的 $7\times 7$ 卷积、一次步幅为 2 的最大池化、一个 $1\times 1$ 卷积、一个 $3\times 3$ 卷积，以及第二次步幅为 2 的最大池化，把空间分辨率缩小 $8\times$，同时扩到 192 个通道。
- **三段的 Inception 主体：** 堆 2 个、5 个、2 个 Inception 块，中间用步幅为 2 的最大池化隔开（通道 $192$ $\to$ $480$ $\to$ $832$ $\to$ $1024$，带权重的层一共 22 个）。
- **全局平均池化头：** 把最后的 $1024$ 个通道平均成一个 1024 维向量，再送进一个 $1024 \to 10$ 的线性层。
:::

::: {.col .fig}
@!googlenet-googlenet-model-7
:::
:::
:::

::: {.slide title="训练 GoogLeNet，并比较全部五种架构（Training GoogLeNet and Comparing All Five Architectures）"}
[实验比较]{.kicker}

在 $96\times 96$ 的 Fashion-MNIST 上、以 $\eta_0 = 0.03$ 训练，GoogLeNet 用少 $8\times$ 的参数（$6.0\text{M}$ 对 $46.8\text{M}$）达到 AlexNet 的 91% 验证准确率：

::: {.cols .vc}
::: {.col}
| 模型 | 输入 | 参数 | 乘加 | 峰值 $\eta_0$ | 验证准确率 |
|:--|:--|--:|--:|--:|--:|
| LeNet（30 轮） | $28^2$ | 0.06M | 0.4M | 2.0 | 88–90% |
| AlexNet | $224^2$ | 46.8M | 938M | 0.03 | 91% |
| 四分之一宽度 VGG | $224^2$ | 43.1M | 512M | 0.1 / 0.03 | 93% / 91–92% |
| PooledVGG | $224^2$ | 0.6M | 470M | 0.03 | 89–90% |
| NiN | $224^2$ | 3.4M | 798M | 0.03 | 89% |
| GoogLeNet | $96^2$ | 6.0M | 276M | 0.03 | 91% |
:::

::: {.col .fig}
@!blocks-stem-body-and-head-3
:::
:::
:::

::: {.slide title="概念检查：块的设计与瓶颈算术（Concept Check: Block Design & Bottleneck Arithmetic）"}
[概念检查]{.kicker}

检验你对块、瓶颈和池化头的理解：

1. **堆叠的 $3\times 3$ 对单层 $7\times 7$：** 一个阶段工作在 $c = 256$ 个通道上。三层 $3\times 3$ 卷积堆起来，和不计偏置的单层 $7\times 7$ 卷积相比，参数各是多少？两者的感受野又各有多大？
2. **Inception 的 $3\times 3$ 瓶颈：** 在 GoogLeNet 的第一个 Inception 块里（$c_{\textrm{i}} = 192$），分支 2 先用 $1\times 1$ 卷积把 $192 \to 96$，再接一个输出 $128$ 个通道的 $3\times 3$ 卷积。相对直接做 $192 \to 128$ 的 $3\times 3$ 卷积，这个 $1\times 1$ 缩减把该分支的权重数缩小了几倍？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 两者的感受野都是 **$7\times 7$**。三层 $3\times 3$ 用 $3 \cdot 9 \cdot 256^2 = 1{,}769{,}472$ 个权重，一层 $7\times 7$ 用 $49 \cdot 256^2 = 3{,}211{,}264$ 个，省下 $1.44\text{M}$ 个权重（$45\%$），并多出两次 ReLU 非线性。
2. 直接的 $3\times 3$：$9 \cdot 192 \cdot 128 = 221{,}184$ 个权重。带 $1\times 1$ 瓶颈：$192 \cdot 96 + 9 \cdot 96 \cdot 128 = 18{,}432 + 110{,}592 = 129{,}024$ 个权重（**缩小 $1.71\times$**）。
:::
:::

::: {.slide title="小结：VGG、NiN 与 GoogLeNet 的要点（Summary: Key Takeaways from VGG, NiN, and GoogLeNet）"}
[小结]{.kicker}

::: {.cols .vc}
::: {.col}
- **VGG（$3 \times 3$ 块）：** 用 `(num_convs, c)` 这种阶段元组把网络拓扑参数化。
- **NiN（$1 \times 1$ + 全局平均池化）：** 逐像素混合通道，并用全局平均池化替换稠密头，从而去掉 $>90\%$ 的权重。
- **GoogLeNet（茎–主体–头）：** 在通用的三段式骨干布局里，用带 $1 \times 1$ 瓶颈的多尺度 Inception 分支。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-stem-body-head-template
:::
:::
:::

