```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 多输入通道与多输出通道（Multiple Input and Multiple Output Channels）
:label:`sec_channels`

到目前为止，我们的卷积（convolution）都把一张二维网格映射成另一张二维网格。真实的图像与隐藏表示（hidden representation）在两侧都带有多个*通道*（channel）：一张 RGB 照片是 $3 \times h \times w$ 的张量（tensor），要发现亮度（luminance）相同的红绿边界，就得做跨通道比较；而隐藏层（hidden layer）会并行抽出几十乃至几百张不同的特征图（feature map）。

正如 :numref:`sec_why-conv` 所推导的，具有 $c_\textrm{i}$ 个输入通道（input channel）和 $c_\textrm{o}$ 个输出通道（output channel）的层（layer），为每个输出通道保存一个 $c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}$ 的卷积核（kernel），对全部输入通道做互相关（cross-correlation）后把结果相加。本节实现多通道卷积，并核算取决于乘积 $c_\textrm{i} c_\textrm{o}$ 的参数（parameter）、浮点运算（FLOP）和激活内存（activation memory）代价，同时引入 $1 \times 1$ 瓶颈（bottleneck）式的一乘一卷积（1×1 convolution）。
```{.python .input #channels-multiple-input-and-multiple-output-channels}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #channels-multiple-input-and-multiple-output-channels}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #channels-multiple-input-and-multiple-output-channels}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #channels-multiple-input-and-multiple-output-channels}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 多输入通道（Multiple Input Channels）

我们从输入一侧说起。当输入含有 $c_\textrm{i}$ 个通道时，卷积核必须为每个输入通道提供一个 $k_\textrm{h}\times k_\textrm{w}$ 的滤波器（filter），从而得到形状为 $c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$ 的三阶（third-order）卷积核张量。对每个输入通道 $\mathbf{X}_c$ 与对应的卷积核切片（slice）$\mathbf{K}_c$ 做二维互相关，见 :numref:`sec_conv_layer`（由 `corr2d` 计算），再把这 $c_\textrm{i}$ 张中间网格相加：

$$\mathbf{Y} = \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_c.$$

因此，所得二维输出的每个元素，都是同一空间窗口在全部输入通道上的加权和，合起来是 $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ 次标量（scalar）乘法。:numref:`fig_conv_multi_in` 用两个输入通道说明这一计算，其中阴影标出的左上输出元素等于 $(1\times1+2\times2+4\times3+5\times4)+(0\times0+1\times1+3\times2+4\times3)=56$。

![两个输入通道上的互相关：每个通道做一次互相关，再求和。](../img/conv-multi-in.svg)
:label:`fig_conv_multi_in`

跨通道求和，正是卷积核能比较不同通道所携带信息（例如颜色）的原因。考虑一个 $1\times 1$ 卷积核，红色通道上的权重（weight）为 $+1$，绿色通道上为 $-1$：它在每个像素（pixel）处计算红减绿，红色区域为正，绿色区域为负，中性灰区域为零，与明暗无关。相邻像素之间凡是符号发生翻转的地方，就是红色区域与绿色区域相接之处，即便两处亮度相同；此时一个灰度（grayscale）亮度滤波器根本看不到边缘（edge）。

把多输入互相关写成代码，就是把公式直接写成 Python：每个通道调用一次 `corr2d`，再把结果相加。

```{.python .input #channels-multiple-input-channels-1}
def corr2d_multi_in(X, K):
    """Cross-correlate each channel of X with its channel of K and add."""
    return sum(d2l.corr2d(x, k) for x, k in zip(X, K))
```

我们用 :numref:`fig_conv_multi_in` 中的输入张量与卷积核张量来验证这一实现；左上角的输出元素应为 56。

```{.python .input #channels-multiple-input-channels-2}
X = d2l.tensor([[[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]],
               [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0]]])
K = d2l.tensor([[[0.0, 1.0], [2.0, 3.0]], [[1.0, 2.0], [3.0, 4.0]]])

corr2d_multi_in(X, K)
```

## 多输出通道（Multiple Output Channels）
:label:`subsec_multi-output-channels`

无论一个多输入卷积核读入多少个输入通道，它都只产生一张二维*特征图*（:numref:`subsec_why-conv-channels`）。要同时抽出 $c_\textrm{o}$ 张不同的特征图，卷积层（convolutional layer）就要维护 $c_\textrm{o}$ 个这样的卷积核，每个形状为 $c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$。沿一条新的轴（axis）把它们堆叠起来，就得到形状为 $c_\textrm{o}\times c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$ 的四阶卷积核张量，其中输出通道 $o$ 由下式给出

$$\mathbf{Y}_o = \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_{o,c}, \quad o = 1, \ldots, c_\textrm{o}.$$

请注意，每个输出通道都经由自己的 $k_\textrm{h}\times k_\textrm{w}$ 切片 $\mathbf{K}_{o,c}$ 与*每一个*输入通道相连；这种稠密（dense）的通道全互连（all-to-all）是该层计算代价的主要来源。每个输出通道加上一个标量偏置（bias）$u_o$，就得到 :numref:`sec_why-conv` 所推导的多通道卷积层。在典型的卷积神经网络（convolutional neural network, CNN）架构（architecture）中，步幅（stride）或池化（pooling）降低空间分辨率（spatial resolution）的同时，通道数随之增加：舍弃细粒度的空间布局，换取每个位置上更丰富、并且是联合学习得到的特征描述。

:begin_tab:`mxnet`
Gluon 按通道在前（channels-first）存储卷积核，形状为 $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$。
:end_tab:

:begin_tab:`pytorch`
PyTorch 按通道在前存储卷积核，形状为 $(c_\textrm{o}, c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$。
:end_tab:

:begin_tab:`tensorflow`
Keras 按通道在后（channels-last）存储卷积核，形状为 $(k_\textrm{h}, k_\textrm{w}, c_\textrm{i}, c_\textrm{o})$。
:end_tab:

:begin_tab:`jax`
Flax 按通道在后存储卷积核，形状为 $(k_\textrm{h}, k_\textrm{w}, c_\textrm{i}, c_\textrm{o})$。
:end_tab:
要实现多通道输出的互相关，我们遍历各个输出卷积核，对每个调用 `corr2d_multi_in`，再把得到的特征图沿轴 0 堆叠起来。

```{.python .input #channels-multiple-output-channels-1}
def corr2d_multi_in_out(X, K):
    """Apply corr2d_multi_in once per output channel of K and stack."""
    return d2l.stack([corr2d_multi_in(X, k) for k in K], 0)
```

我们把 `K`、`K + 1` 和 `K + 2` 堆叠成一个具有三个输出通道的卷积核张量，用它来测试这个函数。

```{.python .input #channels-multiple-output-channels-2}
K = d2l.stack((K, K + 1, K + 2), 0)
K.shape
```

把 `corr2d_multi_in_out` 用于双通道输入 `X` 和堆叠后的 $3 \times 2 \times 2 \times 2$ 卷积核 `K`，得到形状为 $(3, 2, 2)$ 的三通道输出张量。

```{.python .input #channels-multiple-output-channels-3}
corr2d_multi_in_out(X, K)
```

第一个输出通道与前面的结果一致，因为它的卷积核就是原来的 `K`。第二个通道可以心算核对：每个卷积核权重都加 1，每个输出元素就会增加它的感受野（receptive field）窗口内、两个输入通道全部元素之和。左上窗口的这个和是 20，因此第二个通道的左上角是 $56 + 20 = 76$。

### 参数与代价（Parameters and Cost）

增加通道给了网络表达能力（expressive power），但内存和计算也会迅速上升。算上每个输出通道的一个标量偏置，卷积层含有

$$c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$$

个可学习参数。靠近网络输入处，这个数目不大：:numref:`sec_why-conv` 中把 3 个 RGB 通道映射到 64 个通道的 $3\times 3$ 层只有 1,792 个参数。然而在网络更深的地方，通道数变得很大：把 256 个通道映射到 256 个通道的 $3\times 3$ 层需要 589,824 个权重，外加 256 个偏置。

再看计算代价。每个输出元素，对其输出通道中的每一个权重，都要做一次乘加（multiply-accumulate, MAC），一共 $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ 次。在空间尺寸为 $h_\textrm{o}\times w_\textrm{o}$、共有 $c_\textrm{o}$ 个输出通道的输出特征图上，该层执行

$$h_\textrm{o} w_\textrm{o} \cdot c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$$

次乘加。用到一张 $56\times 56$ 的特征图上，这个从 256 个通道到 256 个通道的层对单张图像要执行 $56^2\cdot 589{,}824 \approx 1.8\times 10^9$ 次乘加。参数量和算术代价都随乘积 $c_\textrm{i} c_\textrm{o}$ 增长，因此把每一层的宽度（width）加倍，两者都会变成四倍。同一组权重在每个空间位置上都被复用，所以算术代价也与输出面积 $h_\textrm{o} w_\textrm{o}$ 成正比。

第三项资源代价在训练（training）中同样重要，却容易被忽略：*激活内存*。为了在反向传播（backward pass）中计算梯度（gradient），框架（framework）必须保留每一层的输出激活值（activation），每个训练样本存储 $h_\textrm{o} w_\textrm{o} c_\textrm{o}$ 个数（:numref:`subsec_memory_during_training`）。与参数内存不同，激活内存在*最早*的那些层最大：那里空间分辨率最高，尽管参数量很小。例如，从 3 个通道到 64 个通道、并产生 $224\times 224$ 输出的层，每个样本必须缓存 $224^2\cdot 64 \approx 3.2\times 10^6$ 个激活值，个数几乎是它 1,792 个参数的两千倍。

## 一乘一卷积（The $1\times 1$ Convolution）
:label:`subsec_1x1`

乍看之下，$1\times 1$ 卷积（$k_\textrm{h} = k_\textrm{w} = 1$）似乎毫无用处：它的空间窗口只覆盖单个像素，检测不到边缘、角点（corner），也检测不到任何跨越相邻位置的图案。然而一旦存在多个通道，它就做一件非常有用的事，正如前面那个红减绿的颜色滤波器。在每个空间坐标 $(i, j)$ 上，$1\times 1$ 卷积把 $c_\textrm{i}$ 维的通道向量（vector）乘以一个各处共享的 $c_\textrm{o}\times c_\textrm{i}$ 权重矩阵（matrix），得到 $c_\textrm{o}$ 维的输出向量。也就是说，它相当于全连接层（fully connected layer）在每个像素上各做一次，只是权重绑定（weight tying）让同一组权重用于全部空间位置。:numref:`fig_conv_1x1` 画的是一个把 3 个输入通道映射到 2 个输出通道、同时保持高度（height）与宽度不变的 $1\times 1$ 卷积。

![三个输入通道、两个输出通道的 $1\times 1$ 卷积。每个输出元素都是同一位置上各输入元素的线性组合（linear combination）。](../img/conv-1x1.svg)
:label:`fig_conv_1x1`

因为每个像素上作用的线性映射（linear map）完全相同，整次 $1\times 1$ 卷积可以用一次矩阵乘法（matrix multiplication）算完：把输入重塑（reshape）成 $c_\textrm{i}\times hw$ 的矩阵，左乘 $c_\textrm{o}\times c_\textrm{i}$ 的卷积核矩阵，再把输出重塑回 $(c_\textrm{o}, h, w)$。

```{.python .input #channels-1-times-1-convolutional-layer-1}
def corr2d_multi_in_out_1x1(X, K):
    """A 1x1 convolution as one matrix product."""
    c_i, h, w = X.shape
    c_o = K.shape[0]
    Y = d2l.matmul(d2l.reshape(K, (c_o, c_i)), d2l.reshape(X, (c_i, h * w)))
    return d2l.reshape(Y, (c_o, h, w))
```

我们在随机输入上验证：这种矩阵乘法的写法与 `corr2d_multi_in_out` 一致。

```{.python .input #channels-1-times-1-convolutional-layer-2}
%%tab mxnet, pytorch
X = d2l.normal(0, 1, (3, 3, 3))
K = d2l.normal(0, 1, (2, 3, 1, 1))
Y1 = corr2d_multi_in_out_1x1(X, K)
Y2 = corr2d_multi_in_out(X, K)
float(d2l.reduce_sum(d2l.abs(Y1 - Y2)))
```

```{.python .input #channels-1-times-1-convolutional-layer-2}
%%tab tensorflow
X = d2l.normal((3, 3, 3), 0, 1)
K = d2l.normal((2, 3, 1, 1), 0, 1)
Y1 = corr2d_multi_in_out_1x1(X, K)
Y2 = corr2d_multi_in_out(X, K)
float(d2l.reduce_sum(d2l.abs(Y1 - Y2)))
```

```{.python .input #channels-1-times-1-convolutional-layer-2}
%%tab jax
X = jax.random.normal(d2l.get_key(), (3, 3, 3))
K = jax.random.normal(d2l.get_key(), (2, 3, 1, 1))
Y1 = corr2d_multi_in_out_1x1(X, K)
Y2 = corr2d_multi_in_out(X, K)
float(d2l.reduce_sum(d2l.abs(Y1 - Y2)))
```

正如所料，两个结果的差别只在浮点舍入误差（floating-point rounding error）之内。

为什么 $1\times 1$ 卷积在现代架构中如此常见？它们的主要作用是廉价地调整通道维数（dimensionality），从而让昂贵的空间卷积在更窄的表示上运算。回到那个 256 到 256 的 $3\times 3$ 层。不必把 $3\times 3$ 卷积核直接作用在全部 256 个通道上，可以先用一次 $1\times 1$ 卷积把 256 个通道投影（project）到 64，再在这 64 个通道上做 $3\times 3$ 卷积，然后用第二次 $1\times 1$ 卷积扩回 256。三层合在一起只用 $16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$ 个权重，而不是 $589{,}824$，参数和乘加大约都缩减 $8.5\times$。这样的*瓶颈*把中间的空间混合限制在一个 64 通道的子空间（subspace）里；ResNet（:numref:`sec_resnet`）这类架构愿意做这个交换，以换取大得多的深度（depth）。在 $1\times 1$ 卷积之后放上激活函数（activation function），它就成为一个在每个像素上求值的小型非线性（nonlinearity）多层感知机（multilayer perceptron, MLP）:cite:`Lin.Chen.Yan.2013`；若没有非线性，连续的线性卷积会直接坍缩成一个线性映射。

另外两种架构机制通过限制哪些输入通道送入每个输出通道，来削减 $c_\textrm{i} c_\textrm{o}$ 这个因子：由 ResNeXt（:numref:`subsec_resnext`）推广开来的*分组卷积*（grouped convolution），以及支撑轻量移动模型的*深度可分离卷积*（depthwise-separable convolution）（:numref:`sec_depthwise_separable`）。下一章在构建依赖它们的架构时，我们会分别介绍。

还要注意，单靠通道，有一个基本性质仍然不变：输入一平移，卷积输出仍会逐像素地跟着平移。在 :numref:`sec_pooling` 中，我们引入池化层，用来概括局部邻域（neighborhood），并容忍微小的空间平移（shift）。

## 小结

处理多通道输入时，卷积层把每个输入通道与它自己的空间卷积核做互相关，再把结果相加，于是单个滤波器就能整合颜色这类跨通道线索。为了产生 $c_\textrm{o}$ 张输出特征图，该层把 $c_\textrm{o}$ 个这样的多输入卷积核堆成形状为 $c_\textrm{o}\times c_\textrm{i}\times k_\textrm{h}\times k_\textrm{w}$ 的张量，从而有 $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ 个参数和 $h_\textrm{o} w_\textrm{o} c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ 次乘加（二者都与 $c_\textrm{i} c_\textrm{o}$ 成正比）；训练时还必须为每个样本保存 $h_\textrm{o} w_\textrm{o} c_\textrm{o}$ 个激活值。$1\times 1$ 卷积在每个像素上充当共享的全连接层，让架构能够混合通道，并搭出在参数和计算上都省的瓶颈。

## 练习

1. **卷积的复合。** 两个卷积层的步幅都是 1，没有填充（padding），中间也没有非线性，卷积核形状分别为 $c_\textrm{m} \times c_\textrm{i} \times k_1 \times k_1$ 和 $c_\textrm{o} \times c_\textrm{m} \times k_2 \times k_2$。
    1. 证明它们的复合是单独的一次卷积，并给出该卷积核的形状。
    1. 比较这一对层与那一次卷积的权重数量。中间宽度 $c_\textrm{m}$ 取什么值时，这一对更省？
    1. 如 :numref:`sec_conv_layer` 所示，三个堆叠的单通道 $3 \times 3$ 卷积核具有 $7 \times 7$ 的感受野。判断每一个单通道 $7 \times 7$ 卷积核是否都是三个 $3 \times 3$ 卷积核的复合，并说明理由。

1. **三项代价，三层。** 一个处理 $224\times 224$ RGB 图像的网络，开头是四个填充为 1 的 $3\times 3$ 卷积：步幅 1，从 3 个通道到 64 个通道；步幅 2，从 64 到 128；步幅 1，从 128 到 128；步幅 2，从 128 到 256。
    1. 对每一层给出输出形状、权重数量、每张图像的乘加次数，以及训练为反向传播必须保留的输出值个数。
    1. 哪一层的权重最多，哪一层的乘加最多，哪一层保留的输出值最多？解释为什么这是三个不同的层。
    1. 图像换成 $448\times 448$。三项代价中哪些会变，变化的倍数是多少？

1. [code] **多通道 im2col。** 把 :numref:`subsec_conv_matmul` 的图像块（patch）矩阵扩展到多个输入通道和多个输出通道。重新构造 :numref:`fig_conv_multi_in` 的双通道 `X`，以及 :numref:`subsec_multi-output-channels` 中三个输出通道的 `K`，因为本节后面的单元格把二者都覆盖了。构造图像块矩阵，它的每一行是形状为 $c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}$ 的输入图像块，按这个顺序展平；再把 `K` 排成 $c_\textrm{i} k_\textrm{h} k_\textrm{w} \times c_\textrm{o}$ 的卷积核矩阵，各行遵循同一顺序。确认二者的乘积在重排成输出的形状之后，复现 `corr2d_multi_in_out(X, K)`。

    *改编自 Simon Prince，[Understanding Deep Learning](https://udlbook.github.io/udlbook/)，习题 10.6 与 10.7。*

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/69)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/70)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/273)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17998)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §6.4]{.kicker}

多输入通道与多输出通道<br>**多通道卷积核 · 特征图 · 计算与内存缩放 · 一乘一瓶颈**
:::
:::

::: {.slide title="视觉网络为何需要多通道张量（Why Vision Networks Need Multi-Channel Tensors）"}
[动机与通道二次缩放墙]{.kicker}

::: {.cols .vc}
::: {.col}
- **多通道输入（$c_\textrm{i}$）：** RGB 图像每个像素带 3 个通道；隐藏阶段（stage）则带有 $64\text{--}512$ 张并行特征图（$c_\textrm{o}$）。
- **$c_\textrm{i} c_\textrm{o}$ 缩放墙：** 每个输出通道都连接每个输入通道，因此单个 $256 \to 256$ 的 $3 \times 3$ 层在 $56 \times 56$ 上需要 **$590{,}080$ 个参数**和 **$1.85 \times 10^9$ 次乘加**。
- **解法预告：** $1 \times 1$ 瓶颈投影把这两者都削减 $8.5\times$。
:::

::: {.col .fig .big}
@fig:ch06-cnn-channel-scaling-wall
:::
:::
:::

::: {.slide title="多输入通道的互相关（Cross-Correlation with Multiple Input Channels）"}
[每个输入通道一块空间滤波器，然后求和]{.kicker}

当输入 $\mathsf{X}$ 有 $c_\textrm{i}$ 个通道、形状为 $(c_\textrm{i}, n_\textrm{h}, n_\textrm{w})$ 时，单个输出通道的卷积核 $\mathsf{K}$ 必须具有形状 $(c_\textrm{i}, k_\textrm{h}, k_\textrm{w})$。把每个通道 $\mathbf{X}_c$ 与它的滤波器切片 $\mathbf{K}_c$ 做互相关，再对全部 $c_\textrm{i}$ 个通道求和：

::: {.cols .vc}
::: {.col}
$$\mathbf{Y} = \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_c$$

- **每个输出像素上的标量乘法：** 元素 $[\mathbf{Y}]_{i,j}$ 在空间与通道上汇总 $c_\textrm{i} k_\textrm{h} k_\textrm{w}$ 个乘积。
- **阴影标出的左上输出 $(0,0)$（$c_\textrm{i}=2$）：**
  - 通道 0：$0{\cdot}0 + 1{\cdot}1 + 3{\cdot}2 + 4{\cdot}3 = 19$。
  - 通道 1：$1{\cdot}1 + 2{\cdot}2 + 4{\cdot}3 + 5{\cdot}4 = 37$。
  - 和：$19 + 37 = 56$。
:::

::: {.col .fig}
![](../img/conv-multi-in.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="跨通道求和如何检出颜色拮抗（How Cross-Channel Summation Detects Color Opponency）"}
[为何只做空间滤波就看不见等亮度边缘]{.kicker}

::: {.cols .vc}
::: {.col}
$$[\mathbf{Y}]_{i,j} = [\mathbf{X}_{\textrm{R}}]_{i,j} - [\mathbf{X}_{\textrm{G}}]_{i,j}$$

- **拮抗色加权：** 红色配 $+1$、绿色配 $-1$，红色处输出 $+1$，绿色处输出 $-1$，任何明暗的中性灰处输出 $0$。
- **等亮度边缘：** 检出灰度亮度完全平坦的红绿边界。
:::

::: {.col .fig}
@fig:ch06-cnn-color-opponency
:::
:::
:::

::: {.slide title="用代码实现多输入互相关（Implementing Multi-Input Cross-Correlation in Code）"}
[沿通道轴把二维互相关加起来]{.kicker}

在 Python 里，`corr2d_multi_in` 用 `zip` 把 `X` 和 `K` 的通道切片配成对，对每一对调用 `d2l.corr2d(x, k)`，再把得到的二维网格相加：

@channels-multiple-input-channels-1

@channels-multiple-input-channels-2
:::

::: {.slide title="多输出通道：四维卷积核张量（Multiple Output Channels: The 4D Kernel Tensor）"}
[抽出 c_o 张并行特征图]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathbf{Y}_o = u_o + \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_{o, c}, \qquad o = 1, \ldots, c_\textrm{o}$$

- **四维滤波器组（filter bank）$\mathsf{K} \in \mathbb{R}^{c_\textrm{o} \times c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$：** 堆叠 $c_\textrm{o}$ 个独立的三维卷积核，得到 $c_\textrm{o}$ 张输出特征图。
- **存储布局：** 视框架而定，通道轴可以在前，$(B, C, H, W)$，也可以在后，$(B, H, W, C)$；算术完全相同。
:::

::: {.col .fig}
@fig:ch06-cnn-multi-out-4d
:::
:::
:::

::: {.slide title="实现多输入、多输出卷积（Implementing Multi-Input, Multi-Output Convolution）"}
[沿轴 0 堆叠输出特征图]{.kicker}

对四维张量 `K` 中的每个三维卷积核 `k` 迭代调用 `corr2d_multi_in(X, k)`，再沿轴 0 堆叠，得到三维输出张量 $(c_\textrm{o}, h_\textrm{o}, w_\textrm{o})$：

@channels-multiple-output-channels-1

::: {.cols}
::: {.col}
@channels-multiple-output-channels-2
:::

::: {.col}
@channels-multiple-output-channels-3
:::
:::
:::

::: {.slide title="多通道输出的心算核对（Mental-Math Verification of Multi-Channel Outputs）"}
[为何给全部卷积核权重加 1 会让位置 (0,0) 增加 20]{.kicker}

::: {.cols .vc}
::: {.col}
- **卷积核上的线性（linearity）：** 把 $\mathsf{K}$ 的每个权重平移 $+c$，就会把窗口内全部输入元素之和的 $c$ 倍加到输出上。
- **左上 $2 \times 2$ 窗口之和：** $(0+1+3+4) + (1+2+4+5) = 20$。
- **$(0,0)$ 处的精确输出：** 通道 0 给出 $56$，通道 1（$\mathsf{K}+1$）给出 $56 + 20 = 76$，通道 2（$\mathsf{K}+2$）给出 $56 + 40 = 96$。
:::

::: {.col .fig .big}
@fig:ch06-cnn-kernel-shift-linearity
:::
:::
:::

::: {.slide title="卷积层的三项不同资源代价（Three Distinct Resource Costs of a Convolutional Layer）"}
[参数、乘加与激活内存]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 参数：** $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$（与 $H \times W$ 无关）。
- **2. 乘加：** $h_\textrm{o} w_\textrm{o} \cdot c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$（随输出面积 $\times$ 权重数缩放）。
- **3. 激活内存：** 前向传播（forward pass）期间为反向传播缓存 $B \cdot h_\textrm{o} w_\textrm{o} c_\textrm{o}$。
:::

::: {.col .fig .big}
@fig:ch06-cnn-three-resource-budgets
:::
:::
:::

::: {.slide title="系统上的陷阱：内存和计算实际花在哪里（Systems Pitfall: Where Memory and Compute Actually Live）"}
[早期茎与深层高通道层]{.kicker}

::: {.cols .vc}
::: {.col}
- **早期茎（stem，$3 \to 64$，分辨率 $224^2$）：** 权重极少（$1{,}792$ 个参数 = $7\textrm{ KB}$），缓存的激活值极大（$3.21\textrm{M}$ = **$12.8\textrm{ MB/image}**）。
- **深层阶段（$256 \to 256$，分辨率 $56^2$）：** 权重极大（$590\textrm{K}$ 个参数 = **$2.36\textrm{ MB}**），激活值小 $4\times$（$3.2\textrm{ MB/image}$）。
- **训练时的显存不足（out of memory, OOM）规律：** GPU 显存（VRAM）主要由**批量（batch）大小 $\times$ 早期高分辨率特征图**占据。
:::

::: {.col .fig .big}
@fig:ch06-cnn-memory-vs-params-stages
:::
:::
:::

::: {.slide title="一乘一卷积：逐像素的通道多层感知机（The 1×1 Convolution: A Per-Pixel Channel MLP）"}
[混合通道，不做空间聚合]{.kicker}

当 $k_\textrm{h} = k_\textrm{w} = 1$ 时，空间窗口只盖住单个像素 $(i, j)$——$1 \times 1$ 卷积实际上在算什么？

::: {.cols .vc}
::: {.col}
$$[\mathsf{Y}]_{o, i, j} = u_o + \sum_{c=1}^{c_\textrm{i}} [\mathbf{K}]_{o, c}\, [\mathsf{X}]_{c, i, j}$$

- **空间上共享的稠密层：** 在每个像素 $(i, j)$，用同一个 $c_\textrm{o} \times c_\textrm{i}$ 权重矩阵 $\mathbf{K}$ 去乘输入通道组成的 $c_\textrm{i}$ 维向量。
- **作用：** 跨通道混合特征，把通道数向上或向下投影（$c_\textrm{i} \to c_\textrm{o}$），并在后接修正线性单元（rectified linear unit, ReLU）时为每个像素加入非线性。
:::

::: {.col .fig}
![](../img/conv-1x1.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="把一乘一卷积实现成一次矩阵乘积（Implementing 1×1 Convolution as One Matrix Product）"}
[把 (c_i, H, W) 重塑为 (c_i, H*W)，不做 im2col 复制]{.kicker}

::: {.cols .vc}
::: {.col}
@channels-1-times-1-convolutional-layer-1

@channels-1-times-1-convolutional-layer-2
:::

::: {.col .fig}
@fig:ch06-cnn-1x1-matmul-reshape
:::
:::
:::

::: {.slide title="一乘一瓶颈：参数与乘加减至约 1/8.5（1×1 Bottlenecks: 8.5× Fewer Parameters & MACs）"}
[打破宽 3×3 卷积的 c_i c_o 代价]{.kicker}

::: {.cols .vc}
::: {.col}
- **直接的 $3 \times 3$（$256 \to 256$）：** 在 $56 \times 56$ 上花费 $589{,}824$ 个权重和 $1.85 \times 10^9$ 次乘加。
- **瓶颈（$256 \xrightarrow{1\times 1} 64 \xrightarrow{3\times 3} 64 \xrightarrow{1\times 1} 256$）：** 只用 $16{,}384 + 36{,}864 + 16{,}384 = 69{,}632$ 个权重（**缩减 $8.5\times$**）。
- **非线性不可省：** 交错插入 ReLU，才能避免这 3 个线性层坍缩成一个秩（rank）为 64 的矩阵。
:::

::: {.col .fig .big}
@fig:ch06-cnn-1x1-bottleneck-savings
:::
:::
:::

::: {.slide title="一乘一瓶颈之外：分组卷积与逐通道卷积（Beyond 1×1 Bottlenecks: Grouped & Depthwise Convs）"}
[在现代卷积神经网络中分解通道的全互连]{.kicker}

::: {.cols .vc}
::: {.col}
- **分组卷积（$g$ 个组）：** 把通道分成 $g$ 个独立的组，权重和乘加都削减 $g\times$（ResNeXt、RegNet）。
- **深度可分离（$g = c_\textrm{i}$ + $1 \times 1$）：** 把空间滤波（$c_\textrm{i} k^2$）与通道混合（$c_\textrm{o} c_\textrm{i}$）拆开，在 $3 \times 3$ 层上节省 $\approx 8\text{--}9\times$（MobileNet、ConvNeXt）。
:::

::: {.col .fig .big}
@fig:ch06-cnn-grouped-depthwise-preview
:::
:::
:::

::: {.slide title="概念检查：多通道算术与缩放（Concept Check: Multi-Channel Arithmetic & Scaling）"}
[概念检查]{.kicker}

请完成下面三项计算：

1. **手算互相关：** 对前面算过的那个双通道 $3 \times 3$ 输入和 $2 \times 2$ 卷积核，我们已经得到 $[\mathbf{Y}]_{0,0} = 19 + 37 = 56$。请计算第一行、第二列的元素 $[\mathbf{Y}]_{0,1}$。
2. **LeNet 的第二个卷积层：** 在 $14 \times 14$ 的输入上，用无填充的 $5 \times 5$ 卷积核把 $c_\textrm{i} = 6$ 映射到 $c_\textrm{o} = 16$ 个通道。输出形状、参数量和乘加次数各是多少？
3. **分辨率加倍测试：** 若把输入图像分辨率从 $224 \times 224$ 加倍到 $448 \times 448$，卷积层的 (a) 参数、(b) 乘加、(c) 激活内存各精确地变成多少倍？

::: {.d2l-note .fragment .fade-up}
**答案：**
（1）通道 0 的右上窗口：$1{\cdot}0 + 2{\cdot}1 + 4{\cdot}2 + 5{\cdot}3 = 25$。通道 1 的右上窗口：$2{\cdot}1 + 3{\cdot}2 + 5{\cdot}3 + 6{\cdot}4 = 47$。和：$25 + 47 = 72$。
（2）输出形状：$16 \times 10 \times 10$。参数：$16 \times 6 \times 25 + 16 = 2{,}416$。乘加：$10^2 \times 2{,}400 = 240{,}000$。
（3）(a) 参数：**$1\times$**（不变）；(b) 乘加：**$4\times$**（$h_\textrm{o} w_\textrm{o}$ 变为四倍）；(c) 激活内存：**$4\times$**。
:::
:::

::: {.slide title="小结与要点（Summary & Key Takeaways）"}
[本节综合]{.kicker}

| 概念 / 机制 | 数学 / 张量形式 | 缩放代价 | 架构作用 |
|---|---|---|---|
| **多输入卷积** | $\mathbf{Y} = \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_c$ | $\mathsf{K} \in \mathbb{R}^{c_\textrm{i} \times k_\textrm{h} \times k_\textrm{w}}$ | 跨通道融合颜色或多特征线索 |
| **多输出卷积** | $\mathbf{Y}_o = u_o + \sum_{c=1}^{c_\textrm{i}} \mathbf{X}_c \star \mathbf{K}_{o,c}$ | $c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w} + c_\textrm{o}$ 个参数 | 抽出 $c_\textrm{o}$ 张并行特征图；通道数随 $H, W$ 缩小而增加 |
| **计算与内存** | $\textrm{MACs} = h_\textrm{o} w_\textrm{o} c_\textrm{o} c_\textrm{i} k_\textrm{h} k_\textrm{w}$ | $\textrm{Activations} = h_\textrm{o} w_\textrm{o} c_\textrm{o}$ | 早期层主导内存；深层宽层主导参数 |
| **$1 \times 1$ 卷积** | $\mathbf{Y} = \textrm{reshape}(\mathbf{K}\,\textrm{reshape}(\mathsf{X}))$ | $c_\textrm{o} c_\textrm{i} + c_\textrm{o}$ 个参数 | 逐像素的通道多层感知机；瓶颈投影把代价削减 $8.5\times$ |

::: {.d2l-note}
**下一节（§{sec_pooling}）：** 如何概括局部邻域、吸收微小的空间抖动（jitter），并借助**池化层**把空间特征图收成平移不变（translation-invariant）的向量。
:::
:::
