```{.python .input  n=1}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# AlexNet 与学到的图像表征（AlexNet and Learned Image Representations）
:label:`sec_alexnet`

在 :numref:`sec_lenet` 里，LeNet 把流水线（pipeline）的每一个阶段都训练了起来，从卷积滤波器（convolutional filter）一直到最终的分类器（classifier），都是从原始像素（pixel）端到端（end-to-end）学出来的。然而在 LeCun 1989 年的结果之后的二十年里，主流计算机视觉（computer vision）把特征提取（feature extraction）和分类（classification）拆开：SIFT :cite:`Lowe.2004`、SURF :cite:`Bay.Tuytelaars.Van-Gool.2006`、HOG :cite:`Dalal.Triggs.2005` 这样的手工设计描述子（hand-engineered descriptor），以及视觉词袋（bag of visual words） :cite:`Sivic.Zisserman.2003`，把像素映射成固定的特征向量（feature vector），再送进线性分类器或核分类器（kernel classifier）。训练损失（training loss）只更新分类器，从不更新特征，进展便靠人来做特征工程（feature engineering）。

分水岭出现在 2012 年的 ImageNet 挑战赛（1000 个物体类别（class），用*top-5 错误率（top-5 error）*来评价，也就是真实标签（label）落在模型前五个预测之外的验证（validation）图像所占的比例）。*AlexNet* :cite:`Krizhevsky.Sutskever.Hinton.2012` 在原始像素上端到端地训练了一个八层卷积神经网络（convolutional neural network, CNN）。它的竞赛方案是七个这样的网络组成的集成（ensemble），把 top-5 错误率从 26.2%（当时最好的手工设计流水线）一举降到 15.3%，而单个网络就已经达到大约 18%。从架构（architecture）上看，AlexNet 就是放大了的 LeNet，因此这次突然的成功，直接指向 2012 年汇合的三个催化剂：一个有百万张图像、带标签的数据集（dataset），即 ImageNet；快到能在数天而不是数月里训练数千万个权重（weight）的图形处理器（graphics processing unit, GPU）；以及若干关键的建模做法，即修正线性单元（rectified linear unit, ReLU）激活、暂退法（dropout）和数据增广（data augmentation）。这些做法使深度网络（deep network）变得可训练，并且不容易陷入记忆（memorization）。

```{.python .input #alexnet-deep-convolutional-neural-networks-alexnet  n=2}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #alexnet-deep-convolutional-neural-networks-alexnet  n=3}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #alexnet-deep-convolutional-neural-networks-alexnet  n=4}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #alexnet-deep-convolutional-neural-networks-alexnet}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 学到的特征、数据与硬件（Learned Features, Data, and Hardware）

反向传播（backpropagation）在 ImageNet 上发现了哪些手工设计描述子所遗漏的东西？ :numref:`fig_filters` 展示了 AlexNet 第一个卷积层（convolutional layer）学到的 96 个 $11 \times 11$ 卷积核（kernel）：有方向的边缘检测器（edge detector）与频率检测器（frequency detector），旁边还有颜色拮抗团块（color-opponent blob）。它们纯粹来自最小化分类损失（classification loss），再由更深的层组合成纹理（texture）、部件（part）和物体类别。

![AlexNet 第一个卷积层在 ImageNet 上学到的 96 个卷积核。承 :citet:`Krizhevsky.Sutskever.Hinton.2012` 惠允复制。](../img/filters.png)
:width:`400px`
:label:`fig_filters`

### 数据与硬件（Data and Hardware）

拥有 6000 万个参数（parameter）的模型，会很快记住 PASCAL VOC 这样的小型基准（benchmark）（约 $10^4$ 张图像）。2012 年 ImageNet 的训练划分（training split） :cite:`Deng.Dong.Socher.ea.2009,russakovsky2015imagenet` 提供了跨 1000 个类别的 120 万张带标签照片，AlexNet 又用数据增广把有效样本（sample）的多样性成倍放大——从 $256 \times 256$ 的图像中抽取随机的 $224 \times 224$ 裁剪（crop）和水平翻转（horizontal reflection）（每张照片最多 $32 \cdot 32 \cdot 2 = 2{,}048$ 个视图（view））。

硬件补上了这项突破的另一半。让一个滤波器在每一个空间位置和每一个通道（channel）上做卷积（convolution），会执行数百万次彼此独立的乘加（multiply-add）——这正是 GPU 被造出来要跑的工作负载：数百个并行核心，连接着高带宽显存（high-bandwidth memory）。AlexNet 所用的两块 NVIDIA GTX 580 GPU，每一块给出约 1.6 TFLOPS 和 192 GB/s 的内存带宽（memory bandwidth），而同时代的四核 CPU 大约是 0.2 TFLOPS 和 20 GB/s。AlexNet 对一张 $224 \times 224$ 的 RGB 图像做一次前向传播（forward pass），大约要 $10^9$ 次乘加；把一次反向传播按前向传播的两倍来计，并且每次乘加算 2 次浮点运算（FLOP），那么在 120 万张图像上训练 90 轮（epoch）需要

$$10^9 \cdot 3 \cdot 2 \cdot 1.2 \times 10^6 \cdot 90 \approx 6.5 \times 10^{17} \text{ FLOPs}$$

——在两块 GTX 580 上，用 Krizhevsky 定制的 CUDA 计算核（kernel）（[cuda-convnet](https://code.google.com/archive/p/cuda-convnet/)），这需要五到六天；在 CPU 上则远超过一个月。

## AlexNet 的架构（The AlexNet Architecture）

:numref:`fig_alexnet` 把 LeNet（:numref:`sec_lenet`）和下面我们在 Fashion-MNIST 上训练的 AlexNet 变体并排放在一起。两者遵循同一个高层设计：一叠卷积阶段（convolutional stage）送进一个稠密分类头（dense classification head）。但 AlexNet 放大了每一个维度，并把三个关键组件（component）现代化了：激活函数（activation function）、池化（pooling）和正则化（regularization）。

![左为 :numref:`sec_lenet` 中搭建的 LeNet，右为本节搭建的 AlexNet，二者都用于单通道的 Fashion-MNIST 图像和十个类别；输入画在底部。AlexNet 更深、更宽，使用 ReLU 激活和最大池化（max-pooling），并用暂退法正则化它的稠密层。](../img/arch-alexnet.svg)
:label:`fig_alexnet`

### 深度、宽度、ReLU 与暂退法（Depth, Width, ReLU, and Dropout）

AlexNet 把 LeNet 从五个带参数的层扩展到八层——五个卷积层和三个稠密层（:numref:`fig_alexnet`）。因为 $224 \times 224$ 的输入比 $28 \times 28$ 的缩略图宽八倍，第 1 层使用步幅（stride）为 4 的 $11 \times 11$ 卷积核，第 2 层使用 $5 \times 5$ 卷积核，第 3 到第 5 层使用 $3 \times 3$ 卷积核，并在第 1、第 2 和第 5 个卷积之后接上重叠的 $3 \times 3$、步幅为 2 的最大池化。通道宽度从 96 增到 384（LeNet 里是 6 和 16），两个隐藏稠密层则各加宽到 4096 个单元（unit）（LeNet 里是 120 和 84）。我们的实现略去了 2012 年的两件历史遗留：把层拆到两块 3 GB 的 GPU 上，以及局部响应归一化（local response normalization）（它在 :numref:`sec_batch_norm` 里已被批量归一化（batch normalization）取代）。

有三个建模上的选择，让这个更大的网络真正有效。前两个是 AlexNet 自己的，第三个是我们后来对它的更新：

1. **ReLU 激活：** 用 $\textrm{ReLU}(x) = \max(x, 0)$ 替换会饱和（saturating）的 sigmoid（其导数（derivative）$\le 1/4$，会把深层梯度（gradient）衰减到原来的 $4^{-K}$），使活跃单元上的导数保持为 1。到达 25% 的 CIFAR-10 训练错误率，速度比 $\tanh$ 快六倍 :cite:`Krizhevsky.Sutskever.Hinton.2012`。
2. **暂退法：** 在两个 4096 单元的稠密层之后施加暂退法（$p = 0.5$，:numref:`sec_dropout`），防止分类头记住训练集（training set）。
3. **He 初始化（He initialization）：** AlexNet 从一个标准差（standard deviation）固定为 0.01 的高斯分布（Gaussian）里抽取权重。我们改用 :citet:`He.Zhang.Ren.ea.2015` 三年后为 ReLU 网络导出的初始化。因为 ReLU 会把大约一半的输入变成 0，我们从 $\mathcal{N}(0, 2/n_{\textrm{in}})$ 中抽取权重（:numref:`subsec_he_init`，对卷积而言 $n_{\textrm{in}} = c_{\textrm{i}} k^2$），并把偏置（bias）初始化为 0。

:begin_tab:`mxnet`
`init.MSRAPrelu('in', 0)` 抽取方差（variance）为
$2/n_\textrm{in}$ 的正态（normal）权重，也就是用于 ReLU 的 He 初始化（斜率（slope）为 0 的 PReLU）。
网络是一个 `HybridSequential`，`hybridize()` 把它编译成单独一张计算图（computational graph）。
:end_tab:

:begin_tab:`pytorch`
延迟层（lazy layer）在第一个小批量（minibatch）确定形状（shape）之前并没有权重。
和 LeNet 一样，`Trainer` 随后会在每一层上调用模型的 `weight_init`。
:end_tab:

:begin_tab:`tensorflow`
每一层都得到自己的初始化器（initializer），因为未设置随机种子（seed）的 Keras 初始化器在每次调用时都会返回同一套值。
:end_tab:

:begin_tab:`jax`
NNX 的层在构造函数（constructor）里抽取权重，因此每一层都会收到这个初始化器。
:end_tab:

```{.python .input #alexnet-capacity-control-and-preprocessing-1  n=5}
%%tab mxnet
class AlexNet(d2l.Classifier):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.HybridSequential()
        self.net.add(
            nn.Conv2D(96, kernel_size=11, strides=4, activation='relu'),
            nn.MaxPool2D(pool_size=3, strides=2),
            nn.Conv2D(256, kernel_size=5, padding=2, activation='relu'),
            nn.MaxPool2D(pool_size=3, strides=2),
            nn.Conv2D(384, kernel_size=3, padding=1, activation='relu'),
            nn.Conv2D(384, kernel_size=3, padding=1, activation='relu'),
            nn.Conv2D(256, kernel_size=3, padding=1, activation='relu'),
            nn.MaxPool2D(pool_size=3, strides=2),
            nn.Dense(4096, activation='relu'), nn.Dropout(0.5),
            nn.Dense(4096, activation='relu'), nn.Dropout(0.5),
            nn.Dense(num_classes))
        self.net.initialize(init.MSRAPrelu('in', 0))
        self.net.hybridize()  # Compile the network into one graph
```

```{.python .input #alexnet-capacity-control-and-preprocessing-1  n=5}
%%tab pytorch
class AlexNet(d2l.Classifier):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nn.LazyConv2d(96, kernel_size=11, stride=4), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.LazyConv2d(256, kernel_size=5, padding=2), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.LazyConv2d(384, kernel_size=3, padding=1), nn.ReLU(),
            nn.LazyConv2d(384, kernel_size=3, padding=1), nn.ReLU(),
            nn.LazyConv2d(256, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(kernel_size=3, stride=2), nn.Flatten(),
            nn.LazyLinear(4096), nn.ReLU(), nn.Dropout(p=0.5),
            nn.LazyLinear(4096), nn.ReLU(), nn.Dropout(p=0.5),
            nn.LazyLinear(num_classes))

    def weight_init(self, module):
        # The Trainer calls this after the first minibatch fixed the shapes
        if type(module) in (nn.Linear, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            nn.init.zeros_(module.bias)
```

```{.python .input #alexnet-capacity-control-and-preprocessing-1  n=5}
%%tab tensorflow
class AlexNet(d2l.Classifier):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10):
        super().__init__()
        self.save_hyperparameters()
        layers = tf.keras.layers

        def he():  # A new He-normal initializer for each layer
            init = tf.keras.initializers.VarianceScaling(
                2.0, 'fan_in', 'untruncated_normal')
            return dict(kernel_initializer=init)

        self.net = tf.keras.models.Sequential([
            layers.Conv2D(96, kernel_size=11, strides=4, activation='relu',
                          **he()),
            layers.MaxPool2D(pool_size=3, strides=2),
            layers.Conv2D(256, kernel_size=5, padding='same',
                          activation='relu', **he()),
            layers.MaxPool2D(pool_size=3, strides=2),
            layers.Conv2D(384, kernel_size=3, padding='same',
                          activation='relu', **he()),
            layers.Conv2D(384, kernel_size=3, padding='same',
                          activation='relu', **he()),
            layers.Conv2D(256, kernel_size=3, padding='same',
                          activation='relu', **he()),
            layers.MaxPool2D(pool_size=3, strides=2), layers.Flatten(),
            layers.Dense(4096, activation='relu', **he()), layers.Dropout(0.5),
            layers.Dense(4096, activation='relu', **he()), layers.Dropout(0.5),
            layers.Dense(num_classes, **he())])
```

```{.python .input #alexnet-capacity-control-and-preprocessing-1}
%%tab jax
class AlexNet(d2l.Classifier):
    def __init__(self, lr=0.1, num_steps=4690, num_classes=10,
                 rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = (nnx.Rngs(params=d2l.get_key(), dropout=d2l.get_key())
                if rngs is None else rngs)
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        init = dict(kernel_init=he, rngs=rngs)

        def max_pool(x):  # 3x3 windows, stride 2
            return nnx.max_pool(x, window_shape=(3, 3), strides=(2, 2))

        def flatten(x):  # One vector per example
            return x.reshape((x.shape[0], -1))

        self.net = nnx.Sequential(
            nnx.Conv(1, 96, kernel_size=(11, 11), strides=4, padding='VALID',
                     **init), nnx.relu, max_pool,
            nnx.Conv(96, 256, kernel_size=(5, 5), **init), nnx.relu,
            max_pool,
            nnx.Conv(256, 384, kernel_size=(3, 3), **init), nnx.relu,
            nnx.Conv(384, 384, kernel_size=(3, 3), **init), nnx.relu,
            nnx.Conv(384, 256, kernel_size=(3, 3), **init), nnx.relu,
            max_pool,
            flatten,  # 5 x 5 x 256 values per image
            nnx.Linear(5 * 5 * 256, 4096, **init), nnx.relu,
            nnx.Dropout(0.5, rngs=rngs),
            nnx.Linear(4096, 4096, **init), nnx.relu,
            nnx.Dropout(0.5, rngs=rngs),
            nnx.Linear(4096, num_classes, **init))
```

为了核对代码与 :numref:`fig_alexnet` 一致，我们把一张单通道的 $224 \times 224$ 虚拟图像送进 `layer_summary`，并检查每一个输出张量（tensor）的形状。

```{.python .input #alexnet-capacity-control-and-preprocessing-2  n=6}
%%tab mxnet, pytorch
AlexNet().layer_summary((1, 1, 224, 224))
```

```{.python .input #alexnet-capacity-control-and-preprocessing-2  n=7}
%%tab tensorflow, jax
AlexNet().layer_summary((1, 224, 224, 1))
```

每一个维度都符合 :numref:`sec_padding` 里的公式。开头那个步幅为 4 的卷积把 224 映射到 $\lfloor (224 - 11)/4 \rfloor + 1 = 54$，每一个重叠的 $3 \times 3$、步幅为 2 的最大池化层把 $n$ 映射到 $\lfloor (n - 3)/2 \rfloor + 1$（$54 \to 26 \to 12 \to 5$）。因为中间那些加了填充（padding）的卷积保持空间尺寸不变，最后的卷积阶段展平（flatten）成一个 $256 \times 5 \times 5 = 6400$ 个元素的向量（vector），送给稠密分类头。

### 参数与乘加（Parameters and Multiply-Adds）

各层的形状已经核对过，就可以像对 LeNet（:numref:`sec_lenet`）那样清点参数和运算代价：卷积层把它的每一个 $c_\textrm{i} c_\textrm{o} k^2$ 权重都在每一个空间输出位置上复用，而全连接层（fully connected layer）对每个样本只把每个权重乘一次。 :numref:`tab_alexnet_cost` 汇总了我们这个单通道、十个类别的 AlexNet。

:AlexNet 各层在每个样本上的参数与乘加，针对一张单通道的 $224 \times 224$ 图像和十个类别。池化层、激活层和暂退法层没有参数。
:label:`tab_alexnet_cost`

| 层 | 输出 | 参数 | 乘加 |
|:--|:--|--:|--:|
| $11\times11$ 卷积，1 到 96，步幅 4 | 96@54×54 | $11{,}712$ | $33.9$M |
| $5\times5$ 卷积，96 到 256 | 256@26×26 | $614{,}656$ | $415.3$M |
| $3\times3$ 卷积，256 到 384 | 384@12×12 | $885{,}120$ | $127.4$M |
| $3\times3$ 卷积，384 到 384 | 384@12×12 | $1{,}327{,}488$ | $191.1$M |
| $3\times3$ 卷积，384 到 256 | 256@12×12 | $884{,}992$ | $127.4$M |
| 全连接，6400 到 4096 | 4096 | $26{,}218{,}496$ | $26.2$M |
| 全连接，4096 到 4096 | 4096 | $16{,}781{,}312$ | $16.8$M |
| 全连接，4096 到 10 | 10 | $40{,}970$ | $0.04$M |
| 合计 | | $46{,}764{,}746$ | $938.1$M |

参数和计算量的分配，比在 LeNet 里更加悬殊。五个卷积层只占 AlexNet 4700 万个参数中的 8%，却执行了 95% 的乘加。与此同时，三个全连接层用掉 92% 的参数（32 位浮点数（floating point）下大约 170 MB），运算量却只占 5%。与 LeNet 的 61,706 个参数、以及每张图像 416,520 次乘加相比，AlexNet 把参数大约放大了 $760\times$，把运算量放大了 $2{,}250\times$。在 ImageNet 上（3 个 RGB 通道和 1000 个类别），完整模型大约达到 6000 万个参数，并且仍然高度集中在同样这些稠密层里。

## 在 Fashion-MNIST 上训练（Training on Fashion-MNIST）

在现代 GPU 上把 AlexNet 放到 ImageNet 上训练要花数小时，还需要大约 150 GB 的数据集，以及一条够快的输入流水线，才能让这块 GPU 一直有数据可算。因此我们改在 Fashion-MNIST 上训练，让实验保持可交互。Fashion-MNIST 原生的 $28 \times 28$ 图像太小，经不起 $11 \times 11$、步幅为 4 的第一层再加三个池化阶段，所以我们用 `d2l.FashionMNIST` 的 `resize` 参数把它们上采样（upsample）到 $224 \times 224$。在实际应用里，64 倍的上采样不会增加任何视觉信息，计算量却成倍增加；这里我们接受这份开销（overhead），只是为了能运行未经改动的 AlexNet 架构。

我们用小批量随机梯度下降（stochastic gradient descent, SGD）训练 10 轮（LeNet 那 30 轮的三分之一），批量（batch）大小为 128。由于用了 ReLU 激活，梯度在流动时没有 sigmoid 那种衰减，因此一个比 LeNet 的 2.0 小得多的学习率（learning rate）就能顺利地训练。

### 学习率调度（Learning-Rate Schedule）

一个固定的学习率，很少能在训练的两端都最优。训练早期权重还是随机的，过于激进的一步会让优化（optimization）失稳；接近结束时，过大的一步会让参数在某个极小值（minimum）附近来回跳，而不能落进去。AlexNet 的原作者用手调来处理衰减：一旦验证错误率进入平台期（plateau），就把学习率除以 10。我们则采用一种平滑、无需人工干预的调度，它已经成为现代的标准做法——而且本章其余部分会原样复用这同一套调度，好让所有模型能够干净地比较。具体来说，线性*预热（warmup）*在最初的 $t_\textrm{w}$ 步内把学习率从 0 升到它的峰值 $\eta_0$，随后一段半余弦（half-cosine）衰减在最后一步 $T$ 回到 0：

$$
\eta_t = \frac{\eta_0}{2} \left(1 + \cos \frac{\pi (t - t_{\textrm{w}})}{T - t_{\textrm{w}}}\right)
\quad \textrm{for } t \geq t_{\textrm{w}}.
$$
:eqlabel:`eq_cosine_warmup`

在 $t = t_\textrm{w}$ 时，余弦项等于 1，于是 $\eta_t = \eta_0$；衰减进行到一半时，它降到 $\eta_0/2$；在 $t = T$ 时它到达 0。温和地预热，使我们能够使用一个更高的峰值学习率；倘若从第 1 步起就用这个峰值，训练并不安全。这里我们以峰值 $\eta_0 = 0.03$ 训练 AlexNet（:numref:`sec_blocks` 里的每个架构，也同样使用它能够可靠训练的最高峰值）。下面的 `cosine_warmup` 计算第 $t$ 步的乘性调度因子；我们把它存进 `d2l`，供本章各处复用，并在 :numref:`sec_scheduler` 里系统地讨论学习率调度。 :numref:`fig_cosine_warmup` 画出了这套调度的形状。

![本章始终使用的学习率调度。线性预热在最初的 $t_\textrm{w}$ 步内把学习率从 0 升到峰值 $\eta_0$，这里是整个训练的十分之一。随后 :eqref:`eq_cosine_warmup` 的半余弦在最后一步 $T$ 把它降到 0，并在衰减走到一半时经过 $\eta_0/2$。](../img/arch-cosine-warmup.svg)
:label:`fig_cosine_warmup`

```{.python .input #alexnet-training-on-fashion-mnist-1}
%%tab mxnet, pytorch
def cosine_warmup(t, num_steps, warmup_steps):  #@save
    """Learning-rate factor: linear warmup from 0, then a half-cosine to 0."""
    if t < warmup_steps:
        return t / warmup_steps
    progress = min((t - warmup_steps) / (num_steps - warmup_steps), 1)
    return 0.5 * (1 + math.cos(math.pi * progress))
```

```{.python .input #alexnet-training-on-fashion-mnist-1}
%%tab tensorflow
def cosine_warmup(t, num_steps, warmup_steps):  #@save
    """Learning-rate factor: linear warmup from 0, then a half-cosine to 0."""
    t = tf.cast(t, tf.float32)  # Also works on the step counter of a graph
    warmup = tf.where(t < warmup_steps, t / warmup_steps, 1.0)
    progress = tf.clip_by_value(
        (t - warmup_steps) / (num_steps - warmup_steps), 0.0, 1.0)
    return warmup * 0.5 * (1 + tf.cos(math.pi * progress))
```

```{.python .input #alexnet-training-on-fashion-mnist-1}
%%tab jax
def cosine_warmup(t, num_steps, warmup_steps):  #@save
    """Learning-rate factor: linear warmup from 0, then a half-cosine to 0."""
    t = jnp.asarray(t, jnp.float32)  # Arguments may be traced arrays
    warmup = jnp.where(t < warmup_steps, t / warmup_steps, 1.0)
    progress = jnp.clip((t - warmup_steps) / (num_steps - warmup_steps), 0, 1)
    return warmup * 0.5 * (1 + jnp.cos(jnp.pi * progress))
```

`AlexNet` 在每一个小批量之后更新这套调度：`num_steps` 指定整次训练的总步数 $T$，预热占训练的前十分之一（十轮里的一轮）。

```{.python .input #alexnet-training-on-fashion-mnist-2}
%%tab mxnet
@d2l.add_to_class(AlexNet)
def configure_optimizers(self):
    schedule = lambda t: self.lr * cosine_warmup(  # MXNet counts from 1
        t - 1, self.num_steps, self.num_steps // 10)
    return gluon.Trainer(self.collect_params(), 'sgd', {
        'learning_rate': None, 'lr_scheduler': schedule})
```

```{.python .input #alexnet-training-on-fashion-mnist-2}
%%tab pytorch
@d2l.add_to_class(AlexNet)
def configure_optimizers(self):
    optim = torch.optim.SGD(self.parameters(), lr=self.lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(optim, lambda t: (
        cosine_warmup(t, self.num_steps, self.num_steps // 10)))
    return optim, schedule  # The Trainer steps it after every minibatch
```

```{.python .input #alexnet-training-on-fashion-mnist-2}
%%tab tensorflow
@d2l.add_to_class(AlexNet)
def configure_optimizers(self):
    schedule = lambda: self.lr * cosine_warmup(
        optim.iterations, self.num_steps, self.num_steps // 10)
    optim = tf.keras.optimizers.SGD(schedule)
    return optim
```

```{.python .input #alexnet-training-on-fashion-mnist-2}
%%tab jax
@d2l.add_to_class(AlexNet)
def configure_optimizers(self):
    return optax.sgd(lambda t: self.lr * cosine_warmup(
        t, self.num_steps, self.num_steps // 10))
```

### 与 LeNet 的比较（Comparison with LeNet）

在跑训练循环（training loop）之前，先把预期校准一下会有帮助。Fashion-MNIST 既没有让 AlexNet 的 4700 万个参数真正派上用场所需的数据规模，也没有那样的视觉复杂度，因此相对 LeNet，我们只应预期不大的准确率（accuracy）提升——这里的目的，是核对实现、查看它的计算概况，并考察第一层学到了什么。为了能做这种考察，我们在训练开始之前，给最初的 96 个第一层卷积核留一份快照（snapshot），这样才能精确测量优化怎样改动它们。

```{.python .input #alexnet-comparison-with-lenet-1}
%%tab mxnet
def first_kernels(model):
    """The 96 kernels of 11 x 11 weights of the first layer, as NumPy."""
    return d2l.numpy(model.net[0].weight.data())[:, 0]

data = d2l.FashionMNIST(batch_size=128, resize=(224, 224))
model = AlexNet(lr=0.03, num_steps=10 * len(data.train_dataloader()))
model(next(iter(data.train_dataloader()))[0][:1])  # Create the weights now
K0 = first_kernels(model)
```

```{.python .input #alexnet-comparison-with-lenet-1}
%%tab pytorch
def first_kernels(model):
    """The 96 kernels of 11 x 11 weights of the first layer, as NumPy."""
    return d2l.numpy(model.net[0].weight)[:, 0]

data = d2l.FashionMNIST(batch_size=128, resize=(224, 224))
model = AlexNet(lr=0.03, num_steps=10 * len(data.train_dataloader()))
model.apply_init([next(iter(data.train_dataloader()))[0][:1]],
                 model.weight_init)  # Create the weights now
K0 = first_kernels(model)
```

```{.python .input #alexnet-comparison-with-lenet-1}
%%tab tensorflow
def first_kernels(model):
    """The 96 kernels of 11 x 11 weights of the first layer, as NumPy."""
    kernel = d2l.numpy(model.net.layers[0].kernel)  # (11, 11, 1, 96)
    return kernel[:, :, 0].transpose(2, 0, 1)

data = d2l.FashionMNIST(batch_size=128, resize=(224, 224))
model = AlexNet(lr=0.03, num_steps=10 * len(data.train_dataloader()))
model(next(iter(data.train_dataloader()))[0][:1])  # Create the weights now
K0 = first_kernels(model)
```

```{.python .input #alexnet-comparison-with-lenet-1}
%%tab jax
def first_kernels(model):
    """The 96 kernels of 11 x 11 weights of the first layer, as NumPy."""
    kernel = d2l.numpy(model.net.layers[0].kernel[...])  # (11, 11, 1, 96)
    return kernel[:, :, 0].transpose(2, 0, 1)

data = d2l.FashionMNIST(batch_size=128, resize=(224, 224))
model = AlexNet(lr=0.03, num_steps=10 * len(data.train_dataloader()))
K0 = first_kernels(model)
```

最初的 $11 \times 11$ 卷积核已经记在 `K0` 里。现在我们在缩放后的 Fashion-MNIST 数据集 `data` 上，把 `AlexNet` 拟合（fit）10 轮。

```{.python .input #alexnet-training  n=8}
trainer = d2l.Trainer(max_epochs=10, num_gpus=1)
trainer.fit(model, data)
```

10 轮之后，AlexNet 的验证准确率大约达到 91%，训练损失接近 0.22，验证损失接近 0.25。因为余弦调度（cosine schedule）在最后几轮把学习率朝零退火（anneal），准确率在结尾的波动不到一个百分点，所以最后一轮足以可靠地概括这次运行。与 LeNet 在 30 轮之后约 88%--90% 的结果相比，AlexNet 只用三分之一的轮数就领先一到两个百分点，代价是每张图像的运算量多出 $2{,}250\times$——而且即便是这点不大的增益，反映的也是它的 ReLU 激活、He 初始化以及学习率调度，其程度不亚于更大的容量（capacity）。

### 学到的第一层（The Learned First Layer）

LeNet 的 $5 \times 5$ 卷积核小到没法用眼睛读（:numref:`sec_lenet`），AlexNet 这 96 个大小为 $11 \times 11$ 的卷积核则大到可以直接当成小图像来解读，正如 :numref:`fig_filters` 里 ImageNet 上的情形。为了看出我们的模型在 Fashion-MNIST 上学到了什么，我们用训练后的第一层卷积核减去最初的随机权重 `K0`，再把每一个权重差画在它自己的灰度（grayscale）范围上。

```{.python .input #alexnet-what-the-first-layer-learned-1}
change = first_kernels(model) - K0
d2l.show_images(change, 6, 16, scale=0.6, cmap='gray')
print(f'mean size of the change: {np.abs(change).mean() / np.abs(K0).mean():.3f}'
      ' of the mean size of the initial weights')
```

十轮只让第一层权重相对其初始幅度（magnitude）移动了大约 4%，因此若直接画出训练后的原始卷积核，看起来仍会大体像最初的随机噪声（noise）。然而*权重更新*本身的结构却很清楚：平滑的亮度梯度，以及宽的有方向条纹——它们是 :numref:`fig_filters` 里那些锐利的 ImageNet 边缘滤波器的低频对应物。两样缺失的成分（细的高频边缘，以及颜色团块）都直接由输入数据决定：我们的图像是灰度的，而八倍上采样之后，并不存在比大约八个像素更细的真实细节，$11 \times 11$ 的卷积核会把这样的变化看成平缓的梯度。简言之，第一层忠实地适应了它的数据集的空间统计（spatial statistics）。

最后，回想 :numref:`tab_alexnet_cost`：AlexNet 有 92% 的参数待在那个巨大的全连接头里。它贡献的运算很少，却需要很重的暂退法来抑制记忆。下一节我们要问，怎样用可复用的块（block）系统地搭建深度架构——以及那个巨大的稠密头究竟是不是必需的。

## 小结

端到端学到的视觉表征（representation），在 2012 年三个因素对齐的时候，超越了手工设计的特征流水线：大规模的带标签数据集（ImageNet），能够在数天内训练数千万个参数的大规模并行 GPU，以及现代的训练组件（ReLU 激活、暂退法和数据增广）。用这些工具把 LeNet 的基本模板放大之后，AlexNet 的竞赛方案把 ImageNet 的 top-5 错误率从 26.2% 砍到了 15.3%。把各层算清楚，会看到一种鲜明的不对称：卷积主干（trunk）执行 95% 的运算，稠密头则持有 92% 的参数。在用不上如此大容量的 Fashion-MNIST 上，AlexNet 只用三分之一的轮数就超出 LeNet 一到两个百分点，每张图像的运算量大约是 $2{,}250\times$。

## 练习

1. **内存与计算的账本。** 把 :numref:`tab_alexnet_cost` 扩展到 `AlexNet` 在 32 位浮点数下所需要的内存（memory）。
    1. 逐层计算一张 $224 \times 224$ 图像的前向传播所存储的激活个数，把每一个卷积层、池化层和全连接层的输出都计进去。激活所占的内存集中在哪里，参数所占的内存又集中在哪里？
    1. 训练时，参数、它们的梯度，以及整个小批量所存储的激活，都必须放得进内存。批量大小达到多少时，激活所占的内存会超过参数与梯度所占的内存？
    1. 对 ImageNet 版本重做 :numref:`tab_alexnet_cost` 的参数计数（3 个输入通道、1000 个类别、$227 \times 227$ 的输入，于是最后的卷积阶段是 $6 \times 6$ 而不是 $5 \times 5$），再把你的总数与 :citet:`Krizhevsky.Sutskever.Hinton.2012` 报告的 6000 万个参数比较。
   :exlabel:`ex_alexnet-memory-compute-ledger`

1. **靠前几层的感受野。** 一叠核大小（kernel size）为 $k_i$、步幅为 $s_i$ 的层，使其顶层单元的感受野（receptive field）边长为 $r = 1 + \sum_{i} (k_i - 1) \prod_{j<i} s_j$（:numref:`sec_padding`）。把每一个最大池化层也按其自身的核大小和步幅计入，计算 `AlexNet` 五个卷积层之后各一个单元的感受野。每个感受野覆盖 $224 \times 224$ 输入边长的多大比例，是否有任何一个卷积层的单元能看到整张图像？

1. **算术强度。** ● 一层的*算术强度（arithmetic intensity）*，是它每从内存读入一个字节的参数所执行的乘加次数。利用 :numref:`tab_alexnet_cost`：
    1. 计算 `AlexNet` 每一层在批量为 1 张图像和批量为 128 张图像时的算术强度（假设每个参数在每个批量里只被读取一次）。
    1. 考虑一台加速器（accelerator）：它做 10 次乘加所用的时间，等于从内存读取一个字节所用的时间；每一层所花的时间，取计算时间与读取参数的时间中的较大者。把计算吞吐（throughput）加倍，和把内存带宽加倍，哪一个更能加快单张图像的推理（inference）（$B = 1$）？哪一个更能加快 $B = 128$ 时的训练？

1. [code] **批量大小、吞吐与内存。** ● 像本节这样训练 `AlexNet`，只改变批量大小。
    1. 利用习题 :exref:`ex_alexnet-memory-compute-ledger`，预测能放进你的 GPU 内存的最大训练批量。
    1. 从批量大小 32 开始，每次加倍，找出能够训练而不把内存耗尽的最大批量，并解释它和你的预测之间那份差距主要来自哪里。
    1. 在直到该上限的至少四个批量大小上，测量训练吞吐（图像/秒）。吞吐从哪个批量大小起进入平台期，为什么？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/75)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/76)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/276)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/18001)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §7.1]{.kicker}

AlexNet 与学到的图像表征<br>**端到端的特征 · 数据与 GPU · ReLU 与暂退法 · 参数与计算的账本 · 余弦预热**
:::
:::

::: {.slide title="手工设计的视觉流水线在 ImageNet 上停滞了（Hand-Crafted Vision Pipelines Stalled on ImageNet）"}
[动机与历史上的瓶颈]{.kicker}

::: {.cols .vc}
::: {.col}
- **静态描述子（1990 年代–2011）：** SIFT/HOG 加上支持向量机（support vector machine, SVM）只更新线性分类器，特征被冻住，在 ImageNet 上停在 **26.2% 的 top-5 错误率**。
- **2012 年 AlexNet 的突破：** 在 120 万张图像上从像素端到端地训练 8 层，把 top-5 错误率降到 **15.3%**（七个网络的集成；单个网络 $\approx 18\%$）。
- **三个催化剂：** 百万张图像的数据、GPU 的并行，以及不饱和的 ReLU 优化。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-handcrafted-vs-e2e
:::
:::
:::

::: {.slide title="反向传播发现有方向的边缘与颜色团块（Backpropagation Discovers Oriented Edges and Color Blobs）"}
[学到的表征]{.kicker}

单是最小化交叉熵损失（cross-entropy loss），就会迫使靠前的卷积层学到那些与生物视觉和经典小波（wavelet）相对应的空间滤波器：

::: {.cols .vc}
::: {.col}
- **第一层的滤波器（$11\times 11$）：** 学到的 96 个卷积核自然分成有方向的、类似 Gabor 的边缘与频率检测器，以及颜色拮抗团块。
- **层次化的组合：** 更深的层把这些局部基元（primitive）组合成纹理（第 2 层）、物体部件（第 3–4 层）和完整的类别模板（第 5 层）。
- **随任务适应的特征：** 与 SIFT 不同，每一个滤波器的权重都和分类器一起适应，用来分开这个数据集特有的类别边界（class boundary）。
:::

::: {.col .fig}
![](../img/filters.png){.nostretch width=85%}
:::
:::
:::

::: {.slide title="催化剂一：ImageNet 的规模与即时增广（Catalyst 1: ImageNet Scale and On-the-Fly Augmentation）"}
[数据与容量]{.kicker}

::: {.cols .vc}
::: {.col}
- **ILSVRC-2012 的规模：** $1.2 \times 10^6$ 张训练图像，跨 $1{,}000$ 个类别（每类约 $1{,}200$ 张）。
- **几何增广：** 从 $256 \times 256$ 的图像中随机裁出 $224 \times 224$，并做水平翻转，每张图像产生 $32^2 \times 2 = 2{,}048$ 个视图。
- **光度 PCA 抖动（photometric PCA jitter）：** 沿着数据集的特征向量（eigenvector）扰动 RGB 强度，以获得光照不变性（illumination invariance）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-imagenet-augmentation
:::
:::
:::

::: {.slide title="催化剂二：GPU 吞吐与运算预算（Catalyst 2: GPU Throughput and Arithmetic Budget）"}
[硬件扩展]{.kicker}

::: {.cols .vc}
::: {.col}
- **每张图像的代价：** 一次 $224 \times 224$ 的前向传播执行 $\approx 10^9$ 次乘加（$2 \times 10^9$ 次浮点运算）。
- **90 轮的训练预算：** 把反向传播按前向的 $3\times$ 计入，在 $1.2\textrm{M}$ 张图像上合计 $\approx 6.5 \times 10^{17}$ 次浮点运算。
- **CPU 与 GPU：** 两块 GTX 580 GPU（每块 $1.6\textrm{ TFLOPS}$、$192\textrm{ GB/s}$）把 CPU 上远超一个月的运行（按峰值速率约 38 天）缩短到 **5–6 天**。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-gpu-vs-cpu-budget
:::
:::
:::

::: {.slide title="并排比较 LeNet 与 AlexNet（Comparing LeNet and AlexNet Side by Side）"}
[宏观架构]{.kicker}

AlexNet 保留了 LeNet 的宏观模板：一条卷积特征主干送进一个全连接分类头，同时放大深度、宽度和输入分辨率（resolution）：

::: {.cols .vc}
::: {.col}
- **激进的早期下采样（downsampling）：** 因为 $224\times 224$ 的输入比 $28\times 28$ 的缩略图像素多 $64\times$，第 1 层使用步幅为 4 的 $11\times 11$ 卷积核，随后是 $3\times 3$、步幅为 2 的最大池化。
- **三段卷积构成的主体：** 一个 $5\times 5$ 卷积和第二次最大池化之后，是三个连续的、带填充的 $3\times 3$ 卷积（通道 384 $\to$ 384 $\to$ 256），然后是最后一次最大池化。
- **很宽的分类头：** 展平后的 $256\times 5\times 5$ 特征送进两个 4096 单元的稠密层，并加暂退法（$p=0.5$）。
:::

::: {.col .fig}
![](../img/arch-alexnet.svg){.nostretch width=58%}
:::
:::
:::

::: {.slide title="LeNet 与 AlexNet：架构比较（LeNet vs. AlexNet: Architectural Comparison）"}
[结构上的升级]{.kicker}

::: {.cols .vc}
::: {.col}
- **规模跃升：** 输入分辨率增大 $64\times$（$28^2 \to 224^2$），参数增大 $760\times$（$61.7\textrm{K} \to 46.8\textrm{M}$），乘加增大 $2{,}250\times$（$0.42\textrm{M} \to 938\textrm{M}$）。
- **现代化的基本运算：** 重叠的 $3 \times 3$、步幅为 2 的最大池化取代了平均池化（average pooling）；不饱和的 **ReLU** 取代了 sigmoid；**暂退法（$p=0.5$）** 正则化两个 4096 单元的稠密层。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-lenet-vs-alexnet-scale
:::
:::
:::

::: {.slide title="催化剂三：ReLU 与暂退法，再加上 He 初始化（Catalyst 3: ReLU and Dropout, with He Initialization）"}
[优化与正则化]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 不饱和的 ReLU：** 活跃时的斜率 $\textrm{ReLU}'(x) = 1$（$x>0$）消除了 sigmoid 的 $4^{-K}$ 衰减（收敛（convergence）快 $6\times$）。
- **2. He 方差缩放（2015 年，我们的更新）：** $W \sim \mathcal{N}(0, 2/(c_\textrm{i} k^2))$ 补偿了 ReLU 把一半激活置零；AlexNet 本身用的是 $\mathcal{N}(0, 0.01^2)$。
- **3. 暂退法（$p=0.5$）：** 训练时把 4096 个稠密单元中的一半置零（把留下来的单元放大 $2\times$）。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-relu-he-dropout-triad
:::
:::
:::

::: {.slide title="用代码实现 AlexNet（Implementing AlexNet in Code）"}
[模型定义]{.kicker}

五个卷积层、三次重叠的最大池化，以及两个由暂退法正则化的稠密层：

@alexnet-capacity-control-and-preprocessing-1
:::

::: {.slide title="逐层追踪编码器中的空间形状（Tracing Spatial Shapes Through the Encoder）" layout="tall-output"}
[形状核对]{.kicker}

把一个虚拟的 $(1, 1, 224, 224)$ 张量送进 `layer_summary`，可以确认空间尺寸如何收缩、通道如何变多：

::: {.cols}
::: {.col}
- **步幅为 4 的茎（stem）：** 把 $224$ 映射到 $\lfloor(224 - 11)/4\rfloor + 1 = 54$，得到 $96 \times 54 \times 54$。
- **重叠的 $3\times 3$、步幅为 2 的池化：** 每一次池化把边长 $n$ 映射到 $\lfloor(n - 3)/2\rfloor + 1$，分辨率经由 $54$ $\to$ $26$ $\to$ $12$ $\to$ $5$ 下降。
- **带填充的卷积：** 填充 $p = (k-1)/2$（$5\times 5$ 时 $p=2$，$3\times 3$ 时 $p=1$）在各次池化之间保持空间尺寸。
- **展平的边界：** 最后的 $256 \times 5 \times 5$ 特征图（feature map）展平成每张图像 $6{,}400$ 个特征。
:::

::: {.col .fig}
@!alexnet-capacity-control-and-preprocessing-2
:::
:::
:::

::: {.slide title="逐层的参数与计算账本（Layer-by-Layer Parameter and Compute Ledger）"}
[资源核算]{.kicker}

卷积层把它的每一个 $c_{\textrm{i}} c_{\textrm{o}} k^2$ 权重在全部 $h_{\textrm{o}} w_{\textrm{o}}$ 个输出像素上复用，而稠密层对每张图像只使用每个权重一次：

| 层 | 输出形状 | 参数（$c_{\textrm{i}} c_{\textrm{o}} k^2 + c_{\textrm{o}}$） | 乘加（$h_{\textrm{o}} w_{\textrm{o}} c_{\textrm{i}} c_{\textrm{o}} k^2$） |
|:--|:--|--:|--:|
| Conv1（$11\times 11$，$1\to 96$，$s=4$） | $96 \times 54 \times 54$ | $11{,}712$ | $33.9\text{M}$ |
| Conv2（$5\times 5$，$96\to 256$，$p=2$） | $256 \times 26 \times 26$ | $614{,}656$ | $415.3\text{M}$ |
| Conv3（$3\times 3$，$256\to 384$，$p=1$） | $384 \times 12 \times 12$ | $885{,}120$ | $127.4\text{M}$ |
| Conv4（$3\times 3$，$384\to 384$，$p=1$） | $384 \times 12 \times 12$ | $1{,}327{,}488$ | $191.1\text{M}$ |
| Conv5（$3\times 3$，$384\to 256$，$p=1$） | $256 \times 12 \times 12$ | $884{,}992$ | $127.4\text{M}$ |
| Dense1（$6400 \to 4096$）+ Dense2（$4096 \to 4096$） | $4096 \to 4096$ | $26.22\text{M} + 16.78\text{M}$ | $26.2\text{M} + 16.8\text{M}$ |
| Dense3（$4096 \to 10$） | $10$ | $40{,}970$ | $0.04\text{M}$ |
| **合计** | | **$46{,}764{,}746$** | **$938.1\text{M}$** |
:::

::: {.slide title="鲜明的参数与计算不对称（The Stark Parameter vs. Compute Asymmetry）"}
[系统瓶颈]{.kicker}

::: {.cols .vc}
::: {.col}
- **卷积（参数占 8%，乘加占 95.4%）：** 五个卷积层持有 $3.72\textrm{M}$ 个权重（$15\textrm{ MB}$），却执行 $895.1\textrm{M}$ 次乘加。
- **稠密头（参数占 92%，乘加占 4.6%）：** 持有 $43.04\textrm{M}$ 个权重（$172\textrm{ MB}$），却只有 $43.0\textrm{M}$ 次乘加（$B=1$ 时每字节 $0.25$ 次乘加，严重受内存带宽约束（memory-bandwidth bound））。
:::

::: {.col .fig .big}
@fig:ch07-mcnn-alexnet-param-mac-split
:::
:::
:::

::: {.slide title="带线性预热的余弦学习率调度（Cosine Learning-Rate Schedule with Linear Warmup）"}
[优化调度]{.kicker}

::: {.cols .vc}
::: {.col}
@alexnet-training-on-fashion-mnist-1

- **预热（$t < t_\textrm{w}$）：** 在 $T/10$ 步内从 $0$ 线性升到 $\eta_0$。
- **半余弦衰减：** 平滑地把 $\eta_t$ 退火到第 $T$ 步的 0。
:::

::: {.col .fig}
@fig:ch07-mcnn-cosine-warmup-curve
:::
:::
:::

::: {.slide title="按每个小批量推进调度（Stepping the Schedule per Minibatch）"}
[优化器配置]{.kicker}

我们在每一个小批量步之后更新 $\eta_t$（批量大小 128、训练 10 轮时 $T = 10 \times 469 = 4{,}690$ 步），峰值学习率 $\eta_0 = 0.03$：

@alexnet-training-on-fashion-mnist-2

::: {.d2l-note}
因为 ReLU 避免了 LeNet 的 sigmoid 那种 $4^{-K}$ 的梯度衰减，AlexNet 在峰值 $\eta_0 = 0.03$ 下就能顺利训练，而不需要 LeNet 那种激进的 $\eta = 2.0$。
:::
:::

::: {.slide title="在上采样后的 Fashion-MNIST 上训练 AlexNet（Training AlexNet on Upsampled Fashion-MNIST）"}
[实验证据]{.kicker}

我们把 $28\times 28$ 的 Fashion-MNIST 图像上采样到 $224\times 224$，好让它们经得起步幅为 4 的茎和三个池化阶段，然后训练 10 轮：

::: {.cols .vc}
::: {.col}
- **比 LeNet 收敛得更快：** AlexNet 在 10 轮内达到 $\approx 91\%$ 的验证准确率（LeNet 用 30 轮，这里是三分之一），训练损失 $\approx 0.22$，验证损失 $\approx 0.25$。
- **为什么说上采样只是诊断上的方便：** 上采样 $64\times$ 不增加任何视觉信息，计算量相对 LeNet 却乘上 $2{,}250\times$；在这个简单的 10 类数据集上，1–2 个点的准确率优势来自 ReLU、He 初始化和余弦衰减，其程度不亚于模型容量。
:::

::: {.col .fig}
@!alexnet-training
:::
:::
:::

::: {.slide title="第一层在 Fashion-MNIST 上学到了什么（What the First Layer Learned on Fashion-MNIST）"}
[查看权重更新]{.kicker}

用训练后的 $11\times 11$ 第一层滤波器减去最初的随机权重 `K0`，可以看出表征怎样适应数据集的统计：

::: {.cols .vc}
::: {.col}
- **相对位移很小：** 十轮只把第一层权重移动了其初始 He 正态（He-normal）幅度的 $\approx 4\%$，因此原始权重图看起来仍然充满噪声。
- **有结构的低频更新：** 差值 $\mathbf{K}_{\text{trained}} - \mathbf{K}_0$ 形成平滑的亮度斜坡和宽的有方向条纹。
- **分辨率与数据相称：** 因为把 $28\times 28$ 的灰度图像做 $8\times$ 上采样之后，并不包含比 8 个像素更细的真实细节，$11\times 11$ 的滤波器学到的是平缓的梯度，而不是锐利的 ImageNet 边缘。
:::

::: {.col .fig}
@!alexnet-what-the-first-layer-learned-1
:::
:::
:::

::: {.slide title="概念检查：感受野与内存账本（Concept Check: Receptive Fields & Memory Ledger）"}
[概念检查]{.kicker}

请完成下面这两个关于系统和架构的问题：

1. **第一层的算术强度：** Conv1 有 $11{,}712$ 个 float32 参数（$46.8\text{ KB}$），每张图像做 $33.9\text{M}$ 次乘加；Dense1 有 $26.22\text{M}$ 个 float32 参数（$104.9\text{ MB}$），做 $26.22\text{M}$ 次乘加。在批量大小 $B=1$ 时，Conv1 与 Dense1 的「每读入一个字节的权重所做的乘加次数」之比是多少？
2. **空间输出的计算：** 如果把一张 $227\times 227$ 的 RGB 图像（如完整的 ImageNet 版 AlexNet）送进 Conv1（$11\times 11$，步幅 4，填充 0），进入第一个最大池化层的空间网格是什么，第三个最大池化层之后展平的向量有多大？

::: {.d2l-note .fragment .fade-up}
**解答：**

1. **Conv1：** $33.9\text{M} / 46.8\text{ KB} \approx 724$ 次乘加/字节（严重受计算约束（compute-bound））。**Dense1：** $26.22\text{M} / 104.9\text{ MB} = 0.25$ 次乘加/字节（算术强度将近低了 $2{,}900\times$，严重受内存带宽约束）。
2. Conv1 把 $227$ 映射到 $\lfloor(227 - 11)/4\rfloor + 1 = 55$。随后步幅为 2 的 $3\times 3$ 池化把 $55$ $\to$ $27$ $\to$ $13$ $\to$ $6$，因此最后的 $256\times 6\times 6$ 特征图展平为 $9{,}216$ 个单元（于是 Dense1 有 $9216 \times 4096 = 37.7\text{M}$ 个权重）。
:::
:::

::: {.slide title="小结：AlexNet 的要点（Summary: Key Takeaways from AlexNet）"}
[小结]{.kicker}

| 概念 / 组件 | 数学或结构形式 | 作用与系统上的结论 |
|:--|:--|:--|
| **端到端的表征学习** | 反向传播联合更新 Conv1–Conv5 与 Dense1–3 | AlexNet 的竞赛方案把 ImageNet 的 top-5 错误率从 26.2% 降到 15.3%，取代了 SIFT/HOG |
| **ReLU，以及 He 初始化（2015）** | $\max(x, 0)$，且 $W \sim \mathcal{N}(0, 2/(c_{\textrm{i}}k^2))$ | 活跃单元上的导数为 $1$，避免了 sigmoid 梯度的 $4^{-K}$ 衰减 |
| **重叠的最大池化** | $3\times 3$ 窗口，步幅 $2$：$n \mapsto \lfloor(n-3)/2\rfloor + 1$ | 下采样走过 $224$ $\to$ $54$ $\to$ $26$ $\to$ $12$ $\to$ $5$，同时保留最强的激活 |
| **计算与参数的分配** | 卷积：3.7M 个参数（8%），895M 次乘加（95%）<br>稠密头：43.0M 个参数（92%），43M 次乘加（5%） | 卷积在空间上复用权重；稠密头膨胀了内存，并且需要暂退法（$0.5$） |
| **余弦预热调度** | 在 $t_{\textrm{w}}$ 内线性升到 $\eta_0$，随后 $\frac{\eta_0}{2}(1 + \cos\frac{\pi(t-t_{\textrm{w}})}{T-t_{\textrm{w}}})$ | 稳住早期的随机权重，并让最后的迭代干净地安顿下来 |
:::
