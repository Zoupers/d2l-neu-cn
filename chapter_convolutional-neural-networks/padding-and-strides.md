```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 填充、步幅与空洞（Padding, Stride, and Dilation）
:label:`sec_padding`

未加填充（padding）的 $k \times k$ 卷积（convolution）沿每个轴把输入缩短 $k - 1$ 个像素（:numref:`sec_conv_layer`）。经过十个 $5 \times 5$ 层（layer），一张 $240 \times 240$ 的图像会缩成 $200 \times 200$，沿边界丢掉 30% 的面积。如果每一层都用步幅（stride）1 保持全分辨率，问题正好相反：每个 $3 \times 3$ 层只把一个单元（unit）的感受野（receptive field）加宽两个像素，要横跨一张 $224 \times 224$ 的图像，需要一百多层。在语义分割（semantic segmentation）这类稠密预测（dense prediction）任务里，我们则希望*同时*拥有宽阔的视野（field of view）和完整的空间分辨率，而又不必付出巨大卷积核（kernel）的二次方代价。

有三个几何上的控制量，用来应对这些权衡（trade-off）：*填充*在输入四周加上一圈边，使卷积核能以边缘像素为中心，并保持空间尺寸；*步幅*让窗口一次跨过不止一个像素，从而对特征图（feature map）下采样（downsampling），并加快感受野的增长；*空洞*（dilation）把卷积核的权重（weight）彼此隔开，使小卷积核在全分辨率下有更宽的覆盖范围（footprint）。
```{.python .input #padding-and-strides-padding-and-stride}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #padding-and-strides-padding-and-stride}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #padding-and-strides-padding-and-stride}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #padding-and-strides-padding-and-stride}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 填充（Padding）

### 边界像素（Boundary Pixels）

还没等后面的层把图像四周裁掉，靠近边界的像素就已经远远没有被用足。 :numref:`img_conv_reuse` 统计了不加填充的卷积中，每个像素落在多少个滑动窗口（sliding window）里。对 $k\times k$ 的卷积核，离每一条边界都至少 $k-1$ 步的内部像素会参与 $k^2$ 个窗口，边缘像素最多出现在 $k$ 个窗口里，角上的像素只出现在一个窗口里。对 $5\times 5$ 的卷积核来说，一个内部像素贡献给 25 个输出位置，一个角上的像素只贡献给一个，靠近角落的物体因此在下一层几乎留不下痕迹。若不加处理，每一层都会不成比例地倚重输入的中心。

![当 $1\times 1$、$2\times 2$ 或 $3\times 3$ 的卷积核在不加填充的大块输入上滑动时，含有每个像素的窗口个数。内部像素被覆盖 $k^2$ 次，角上的像素只有一次。每一个被拉长的格子代表离边界那个距离上的全部像素，不论那里实际上有多少个。](../img/conv-reuse.svg)
:label:`img_conv_reuse`

### 零填充（Zero Padding）

最简单的补救，是在卷积核滑过之前用一圈额外的填充像素（通常为零）把输入围起来，这种做法就是*填充*。在 :numref:`img_conv_pad` 里，上下各加一行零、左右各加一列零，把 $3\times 3$ 的输入扩成 $5\times 5$ 的网格，$2\times 2$ 的卷积核于是得到 $4\times 4$ 的输出，而不是 $2\times 2$。涂了阴影的左上角输出把三个填进来的零和原始输入的角点合在一起：$0\times0+0\times1+0\times2+0\times3=0$。

![每一侧有一个像素的零填充（zero padding）时的二维互相关（cross-correlation）。](../img/conv-pad.svg)
:label:`img_conv_pad`

沿用深度学习（deep learning）框架（framework）的惯例，填充按每一侧来计数：输入上方加 $p_\textrm{h}$ 行，下方再加 $p_\textrm{h}$ 行，左右两侧各加 $p_\textrm{w}$ 列。填充后的输入形状（shape）为 $(n_\textrm{h}+2p_\textrm{h})\times(n_\textrm{w}+2p_\textrm{w})$，输出形状则是

$$(n_\textrm{h}+2p_\textrm{h}-k_\textrm{h}+1)\times(n_\textrm{w}+2p_\textrm{w}-k_\textrm{w}+1).$$

每一侧每多一行填充，输出就多一行；每多一列填充，输出就多一列。卷积核会去掉 $k_\textrm{h}-1$ 行和 $k_\textrm{w}-1$ 列，因此取 $p_\textrm{h}=(k_\textrm{h}-1)/2$、$p_\textrm{w}=(k_\textrm{w}-1)/2$，就能恰好保持输入的高和宽。这是实践中最为常见的选择：一叠保形（shape-preserving）的层在每个深度上都维持同一空间分辨率，网络架构（architecture）因此容易设计得多，也更容易分析。

把 $k-1$ 除以二，也就解释了卷积神经网络（convolutional neural network, CNN）为什么几乎总是使用 1、3、5 或 7 这样的奇数卷积核，对应的填充是 0、1、2 或 3。奇数卷积核有明确的中心像素，对称填充（symmetric padding）便让计算输出 `Y[i, j]` 的窗口正好以输入像素 `X[i, j]` 为中心，输入网格与输出网格保持对齐。对偶数卷积核，$k_\textrm{h}-1$ 是奇数，要保持空间尺寸就得使用非对称填充（asymmetric padding）（一侧比另一侧多一行），输出网格相对输入会偏移半个像素。

要在代码里核对这些输出形状公式，我们先定义一个小的辅助函数。内置的卷积层（convolutional layer）期望的是带有批量（batch）轴和通道（channel）轴的四维输入，`comp_conv2d` 便在二维输入两侧插入两个单例（singleton）维度，施加这一层，再从结果里去掉这两个多余的维度。

```{.python .input #padding-and-strides-zero-padding-1}
%%tab mxnet
def comp_conv2d(conv2d, X):
    """Apply a convolutional layer to a single-channel 2D input."""
    conv2d.initialize()
    Y = conv2d(X.reshape((1, 1) + X.shape))  # input (1, 1, h, w)
    return Y.reshape(Y.shape[2:])
```

```{.python .input #padding-and-strides-zero-padding-1}
%%tab pytorch
def comp_conv2d(conv2d, X):
    """Apply a convolutional layer to a single-channel 2D input."""
    Y = conv2d(X.reshape((1, 1) + X.shape))  # input (1, 1, h, w)
    return Y.reshape(Y.shape[2:])
```

```{.python .input #padding-and-strides-zero-padding-1}
%%tab tensorflow
def comp_conv2d(conv2d, X):
    """Apply a convolutional layer to a single-channel 2D input."""
    Y = conv2d(tf.reshape(X, (1,) + X.shape + (1,)))  # input (1, h, w, 1)
    return tf.reshape(Y, Y.shape[1:3])
```

```{.python .input #padding-and-strides-zero-padding-1}
%%tab jax
def comp_conv2d(conv2d, X):
    """Apply a convolutional layer to a single-channel 2D input."""
    Y = conv2d(X.reshape((1,) + X.shape + (1,)))  # input (1, h, w, 1)
    return Y.reshape(Y.shape[1:3])
```

对 $3\times 3$ 卷积核，保形填充需要 $p = (3-1)/2 = 1$（代码里写作 `padding=1`）。把这一层用到 $8\times 8$ 的输入上，空间形状应保持 $8\times 8$ 不变。

```{.python .input #padding-and-strides-padding-1}
%%tab mxnet
X = mnp.random.uniform(size=(8, 8))
conv2d = nn.Conv2D(1, kernel_size=3, padding=1)
comp_conv2d(conv2d, X).shape
```

```{.python .input #padding-and-strides-padding-1}
%%tab pytorch
X = torch.rand(size=(8, 8))
conv2d = nn.LazyConv2d(1, kernel_size=3, padding=1)
comp_conv2d(conv2d, X).shape
```

```{.python .input #padding-and-strides-padding-1}
%%tab tensorflow
X = tf.random.uniform(shape=(8, 8))
conv2d = tf.keras.layers.Conv2D(1, kernel_size=3, padding='same')
comp_conv2d(conv2d, X).shape
```

```{.python .input #padding-and-strides-padding-1}
%%tab jax
X = jax.random.uniform(d2l.get_key(), shape=(8, 8))
conv2d = nnx.Conv(1, 1, kernel_size=(3, 3), padding=1,
                  rngs=nnx.Rngs(d2l.get_key()))
comp_conv2d(conv2d, X).shape
```

:begin_tab:`tensorflow`
Keras 的 `Conv2D` 接受 `padding='valid'`（有效填充（valid padding），即不加填充）或 `padding='same'`（同填充（same padding）；输出大小为 $\lceil n/s \rceil$，在步幅为 1 且 $k$ 为奇数时，这等于对称填充 $(k-1)/2$）。自定义的填充宽度要在 `padding='valid'` 之前使用 `ZeroPadding2D`。输入按通道在后（channels-last）排列：`(batch, height, width, channel)`。
:end_tab:

:begin_tab:`jax`
`nnx.Conv` 默认 `padding='SAME'`，也接受 `'VALID'`、一个整数（或按轴给出的元组）、`'REFLECT'` 或 `'CIRCULAR'`。输入按通道在后排列：`(batch, height, width, channel)`。
:end_tab:
### 填充值（Padding Values）
:label:`subsec_padding_values`

零填充暗中假定，画面之外环绕的是黑色像素。更形式地说，填充指定一种*边界条件*（boundary condition）：在图像边界之外、并没有测量值的地方，按什么规则补上数值。为了看出零填充怎样影响输出，我们给一张元素全为 1 的均匀 $5\times 5$ 图像的每一侧填上一个零像素，再用 :numref:`sec_conv_layer` 里的 `corr2d`，让它与元素全为 1 的 $3\times 3$ 卷积核做互相关。每个输出项于是等于窗口里落进了多少个真正的图像像素。

```{.python .input #padding-and-strides-padding-values}
%%tab mxnet
img = d2l.ones((5, 5))
d2l.corr2d(mnp.pad(img, 1), d2l.ones((3, 3)))
```

```{.python .input #padding-and-strides-padding-values}
%%tab pytorch
img = d2l.ones((5, 5))
d2l.corr2d(F.pad(img, (1, 1, 1, 1)), d2l.ones((3, 3)))
```

```{.python .input #padding-and-strides-padding-values}
%%tab tensorflow
img = d2l.ones((5, 5))
d2l.corr2d(tf.pad(img, [[1, 1], [1, 1]]), d2l.ones((3, 3)))
```

```{.python .input #padding-and-strides-padding-values}
%%tab jax
img = d2l.ones((5, 5))
d2l.corr2d(jnp.pad(img, 1), d2l.ones((3, 3)))
```

内部输出等于 9，边缘输出降到 6，角上输出降到 4：尽管原始图像完全均匀，这一层看到的却是它周围的一圈暗框。这圈人造的框会经后续各层向内传播，网络可能学会把它当作隐含的位置线索；与此同时，边界伪影（artifact）会在靠近边缘处造成盲区，网络在那里响应很弱 :cite:`Alsallakh.Kokhlikyan.Miglani.ea.2020`。两种常见的替代做法都不引入零：*反射填充*（reflect padding）沿边界把像素镜像过去，*复制填充*（replicate padding）则把边界上的值向外重复。二者都把常数图像映射为常数输出，因此在图像生成与图像复原（image restoration）网络里很常用，因为边界变暗会直接出现在生成的像素上。在分类（classification）网络里，零填充仍然是标准选择：它简单，而且快速计算核（kernel）可以隐式完成，不必分配一块更大的已填充张量（tensor）。

## 步幅（Stride）

### 步幅卷积（Strided Convolution）

把 $224\times 224$ 的图像在整个网络中保持全分辨率，代价很高，全局上下文（context）也聚合得很慢：每一层的每个通道都有 50,176 个空间位置，而每个 $3\times 3$ 卷积只把一个单元的视野加宽两个像素，单个单元要看见整幅图像，需要一百多层。让卷积窗口以更大的增量扫过输入，两个问题就一并解决：空间分辨率降下来，获得全局上下文所需的深度也减小。

到目前为止，滑动窗口沿每一行、每一列都是一次前进一个像素。沿高和沿宽的这个步长称为*步幅*。竖直步幅为 $s_\textrm{h}$、水平步幅为 $s_\textrm{w}$ 时，这一层只在每隔 $s_\textrm{h}$ 行、每隔 $s_\textrm{w}$ 列的位置上计算卷积核，输出元素的个数大约变为原来的 $1/(s_\textrm{h} s_\textrm{w})$。 :numref:`img_conv_stride` 在 :numref:`img_conv_pad` 的填充后输入上画出了竖直步幅 3、水平步幅 2（取得不对称，是为了让两个轴容易区分）。每个涂了阴影的输出都与产生它的窗口同色：蓝色那一项等于 $0\times0+0\times1+1\times2+2\times3=8$，来自相对第一个窗口右移两列的窗口；橙色那一项等于 $0\times0+6\times1+0\times2+0\times3=6$，来自下移三行的窗口。再向右迈两列，窗口就会越出填充后输入的右缘，于是每一行只留下两个输出。

![高、宽方向的步幅分别为 3 和 2 的互相关。每个涂了阴影的输出都与产生它的窗口同色。](../img/conv-stride.svg)
:label:`img_conv_stride`

要一般地确定输出的高，注意窗口从填充后输入的第 0 行出发，并且必须整个落在 $n_\textrm{h}+2p_\textrm{h}$ 行已填充的行内。窗口放得下的起始行是 $0, s_\textrm{h}, 2s_\textrm{h}, \ldots$，直到 $n_\textrm{h}+2p_\textrm{h}-k_\textrm{h}$。对宽作同样的推理，输出形状为

$$\left(\left\lfloor\frac{n_\textrm{h}+2p_\textrm{h}-k_\textrm{h}}{s_\textrm{h}}\right\rfloor+1\right)\times\left(\left\lfloor\frac{n_\textrm{w}+2p_\textrm{w}-k_\textrm{w}}{s_\textrm{w}}\right\rfloor+1\right).$$

这里，下取整那一项数的是窗口放好之后还能完整迈出多少步，$+1$ 则计入那个起始位置。核对 :numref:`img_conv_stride`，得到 $\lfloor 3/3\rfloor+1=2$ 行和 $\lfloor 3/2\rfloor+1=2$ 列；再令 $s_\textrm{h}=s_\textrm{w}=1$，就回到前面的填充公式。把步幅配上保形填充（$2p_\textrm{h}=k_\textrm{h}-1$）时，输出的高化简为 $\lfloor (n_\textrm{h}-1)/s_\textrm{h}\rfloor+1=\lceil n_\textrm{h}/s_\textrm{h}\rceil$：步幅 $s$ 把空间分辨率除以 $s$，并向上取整。

ResNet 系列（:numref:`sec_resnet`）里非常常用的一种下采样层，是填充为 1、步幅为 2 的 $3\times 3$ 卷积。用到我们的 $8\times 8$ 输入上，它把两个空间维度都减半，得到 $4\times 4$。

```{.python .input #padding-and-strides-stride-1}
%%tab mxnet
conv2d = nn.Conv2D(1, kernel_size=3, padding=1, strides=2)
comp_conv2d(conv2d, X).shape
```

```{.python .input #padding-and-strides-stride-1}
%%tab pytorch
conv2d = nn.LazyConv2d(1, kernel_size=3, padding=1, stride=2)
comp_conv2d(conv2d, X).shape
```

```{.python .input #padding-and-strides-stride-1}
%%tab tensorflow
conv2d = tf.keras.Sequential([
    tf.keras.layers.ZeroPadding2D(padding=1),
    tf.keras.layers.Conv2D(1, kernel_size=3, padding='valid', strides=2)])
comp_conv2d(conv2d, X).shape
```

```{.python .input #padding-and-strides-stride-1}
%%tab jax
conv2d = nnx.Conv(1, 1, kernel_size=(3, 3), padding=1, strides=2,
                  rngs=nnx.Rngs(d2l.get_key()))
comp_conv2d(conv2d, X).shape
```

:begin_tab:`tensorflow`
在偶数大小的输入上使用步幅 2 时，`padding='same'` 只在下方和右方各填充一行和一列，上方和左方都不填充，因此输出 $i$ 以输入像素 $2i+1$ 为中心，而不是以 $2i$ 为中心。`ZeroPadding2D(1)` 后再接 `padding='valid'`，则两侧都填充 1。
:end_tab:

高和宽不必共用同一个卷积核大小、填充或步幅；输出形状公式对每个轴各自成立。

一个重要的特例出现在步幅等于卷积核大小、并且填充为零的时候：这些窗口把输入划分成互不重叠的小块。例如，步幅为 16 的 $16\times 16$ 卷积把 $224\times 224$ 的图像分成 $14\times 14$ 的图像块（patch）网格，并把每个图像块投影成一个由各通道输出组成的向量（vector）。视觉 Transformer（Vision Transformer）就是靠这种*切块*（patchify）茎（stem）把图像变成词元（token）序列的，若干现代卷积神经网络也以同一运算开头。

当高和宽的设定相同时，我们去掉下标，直接写 $p$ 和 $s$。除非另有说明，卷积层默认步幅为 1，并做零填充（$p=0$）。

:begin_tab:`jax`
不过在 `nnx.Conv` 里，默认是 `padding='SAME'`。
:end_tab:

### 步幅与感受野（Stride and the Receptive Field）
:label:`subsec_stride_rf`

在 :numref:`sec_conv_layer` 里我们看到，步幅为 1 时，每个 $k\times k$ 层沿每个轴把感受野扩大 $k-1$ 个像素，深度增加只带来线性增长。步幅会让这一增长急剧加快。经过步幅为 2 的一层之后，其输出中相邻的项对应原图里相距两个像素的位置；因此接下来的 $3\times 3$ 卷积核把感受野加宽 $(3-1)\cdot 2=4$ 个输入像素，而不再是 2 个。更一般地，在第 $i$ 层的输入上走一步，对应原图上 $\prod_{j<i} s_j$ 个像素，所以在卷积核大小为 $k_i$、步幅为 $s_i$ 的 $L$ 层堆叠顶端，一个单元的感受野宽度为

$$r = 1 + \sum_{i=1}^{L} (k_i - 1) \prod_{j=1}^{i-1} s_j,$$
:eqlabel:`eq_receptive_field`

其中 $i = 1$ 时的空积（empty product）定义为 1。每一层贡献的是以原图像素度量的卷积核跨度；把所有步幅都设为 1，每一项都化为 $k_i-1$，就回到 :numref:`sec_conv_layer` 里的线性计数。注意填充并不进入这个公式：填充决定哪些输出位置存在，而不决定每个单元观察到的区域有多宽。比较两个都由 $3\times 3$ 卷积堆成的三层网络，步幅 $(1, 1, 1)$ 给出 $r = 1+2+2+2 = 7$，步幅 $(2, 2, 1)$ 则把覆盖扩大到两倍以上，达到 $r = 1+2+4+8 = 15$。

因为每一个步幅都是它之上每一层有效覆盖的乘数，只要下采样继续，感受野就按几何级数增长。经过五个步幅为 2 的阶段（在 $224\times 224$ 输入上工作的图像分类器（classifier）里很典型）之后，特征图上走一步就跨过 32 个输入像素，顶层单元只需不多的几层就能看见整幅图像。

## 空洞（Dilation）
:label:`sec_dilation`

### 空洞卷积（Dilated Convolution）

步幅卷积以空间分辨率为代价，换来宽的感受野。有些任务却两者都要：既要宽的上下文，又要在每个输入像素上都有一个输出。单纯把卷积核放大确实看得更宽，但参数（parameter）个数和计算代价随卷积核大小按二次方增长。填充和步幅控制的是卷积核*放在哪里*，空洞改变的则是*卷积核自身的间距*：*空洞卷积*（dilated convolution） :cite:`yu2016dilated` 在相邻权重之间插入空隙，使它们相隔 $d$ 个像素取值，这里的 $d$ 就是*空洞率*（dilation rate）。空洞率为 $d$ 的 $k\times k$ 卷积核仍然只有 $k^2$ 个可学习权重，沿每个轴张开的*有效卷积核大小*（effective kernel size）却是

$$k' = k + (k-1)(d-1) = d(k-1)+1$$

个像素，相邻抽头（tap）之间跳过 $d-1$ 个像素。令 $d=1$，就回到普通的稠密卷积。 :numref:`fig_conv_dilation` 对照了 $d=1$ 和 $d=2$ 时的 $3\times 3$ 卷积核：空洞为 2 时，同样的九个权重隔一个像素取样，覆盖一块 $5\times 5$ 的范围，每个输出位置却仍然只做九次乘法。

![空洞为 1 与空洞为 2 的 $3\times 3$ 卷积核。空洞为 2 时，它的九个权重覆盖一块 $5\times 5$ 的范围。](../img/arch-conv-dilation.svg)
:label:`fig_conv_dilation`

就输出尺寸而言，空洞卷积核与大小为 $k'$ 的稠密卷积核完全一样。在步幅公式里把 $k$ 换成 $k' = d(k-1)+1$，就得到沿一个轴、在任意填充、步幅和空洞之下的统一输出大小

$$\left\lfloor\frac{n+2p-d(k-1)-1}{s}\right\rfloor+1,$$
:eqlabel:`eq_conv_output_shape`

它对高和宽分别成立，各自使用自己的参数 $n$、$k$、$p$、$s$ 和 $d$。令 $d=1$ 就回到步幅公式，再令 $s=1$、$p=0$，便一路回到 $n-k+1$。因此在我们的 $8\times 8$ 输入上，空洞为 2 的 $3\times 3$ 卷积核应当与稠密的 $5\times 5$ 卷积核给出相同的 $4\times 4$ 输出形状。

```{.python .input #padding-and-strides-dilation}
%%tab mxnet
conv2d = nn.Conv2D(1, kernel_size=3, dilation=2)
conv5 = nn.Conv2D(1, kernel_size=5)
comp_conv2d(conv2d, X).shape, comp_conv2d(conv5, X).shape
```

```{.python .input #padding-and-strides-dilation}
%%tab pytorch
conv2d = nn.LazyConv2d(1, kernel_size=3, dilation=2)
conv5 = nn.LazyConv2d(1, kernel_size=5)
comp_conv2d(conv2d, X).shape, comp_conv2d(conv5, X).shape
```

```{.python .input #padding-and-strides-dilation}
%%tab tensorflow
conv2d = tf.keras.layers.Conv2D(1, kernel_size=3, dilation_rate=2)
conv5 = tf.keras.layers.Conv2D(1, kernel_size=5)
comp_conv2d(conv2d, X).shape, comp_conv2d(conv5, X).shape
```

```{.python .input #padding-and-strides-dilation}
%%tab jax
conv2d = nnx.Conv(1, 1, kernel_size=(3, 3), padding='VALID',
                  kernel_dilation=2, rngs=nnx.Rngs(d2l.get_key()))
conv5 = nnx.Conv(1, 1, kernel_size=(5, 5), padding='VALID',
                 rngs=nnx.Rngs(d2l.get_key()))
comp_conv2d(conv2d, X).shape, comp_conv2d(conv5, X).shape
```

### 空洞与感受野（Dilation and the Receptive Field）

步幅为 1 时，空洞层把感受野加宽 $k'-1 = d(k-1)$ 个像素，因此只要把每个 $k_i$ 换成它的有效大小 $k'_i$，:eqref:`eq_receptive_field` 仍然成立。如果每一层把空洞率加倍，$d_i = 1, 2, 4, \ldots, 2^{L-1}$，$L$ 个 $3\times 3$ 卷积核堆起来的感受野宽度就是 $1 + 2(1 + 2 + \cdots + 2^{L-1}) = 2^{L+1}-1$。和步幅堆叠一样，感受野随深度指数增长，而每一层都保持输入的全部空间分辨率。

:numref:`fig_conv_rf_towers` 把这两种策略并排画了出来。图（a）是步幅为 $(2, 2, 1)$ 的步幅堆叠：三层分别给顶层单元的视野加上 2、4 和 8 个像素，一共到达 15 个输入像素。图（b）用步幅 1 和空洞 $(1, 2, 4)$ 得到恰好相同的 15 像素感受野，顶层单元与输入之间的连接模式也完全一样。唯一的差别是空间密度：步幅堆叠只保留每第四个空间位置，空洞堆叠则把每个位置都算出来。事实上，在不加填充并且权重共享（weight sharing）时，即便每一层之后都加上逐元素（elementwise）非线性（nonlinearity），步幅堆叠的输出也就是空洞堆叠输出里的每第四项。因此空洞卷积对*稠密预测*特别有用，例如语义分割：必须给每个像素一个类别（class）标签（label），同时还要借助周围广阔的上下文 :cite:`yu2016dilated`。相应的代价是计算和内存（memory），因为每一层都要处理全分辨率的特征图；另一种做法是先用步幅下采样，再用学到的上采样（upsampling）层把空间分辨率找回来，例如 :numref:`sec_transposed_conv` 中的转置卷积（transposed convolution）。

![卷积核大小为 3 的三层堆叠里，顶层单元在一维上的感受野。格子是每一层计算的位置，涂了阴影的格子是顶层单元所依赖的位置，连线是卷积核的抽头。（a）步幅 2、2、1：第 1 层保留每隔一个位置，第 2 层和第 3 层保留每第四个位置。（b）步幅为 1、空洞为 1、2、4：每一层都保留全部位置。两个顶层单元看到的是同样的 15 个输入像素。](../img/conv-rf-towers.svg)
:label:`fig_conv_rf_towers`

到目前为止，本节每个例子都是单个卷积核作用在单通道输入上。真实图像含有多个颜色通道，有用的隐藏层（hidden layer）会同时检测几十种乃至几百种不同的模式。这两条限制留到 :numref:`sec_channels` 再放开。

## 小结

不加填充时，卷积沿每个轴把输入缩短 $k-1$ 个像素，边界像素被采进的窗口也远少于内部像素。给奇数卷积核的每一侧加上 $(k-1)/2$ 个像素的填充，就能保持输入形状，并使每个输出以对应的输入像素为中心；不过零填充会引入一种深层能够察觉的边界条件。步幅 $s > 1$ 只在每隔 $s$ 个窗口位置上求值，每个轴上的空间分辨率和计算量大约变为原来的 $1/s$，同时使更高层的感受野按几何级数增长。最后，空洞 $d$ 把卷积核的权重铺开到大小为 $d(k-1)+1$ 的有效覆盖范围上，在全分辨率下让感受野指数增长，而且不增加参数。这三种机制都收进同一个输出形状公式，即 :eqref:`eq_conv_output_shape`。

## 练习

1. [code] **镜像填充（mirror padding）。** 镜像填充也称反射填充。它沿边界反射张量的各项来延拓张量，并且不重复边界上的那一项：把向量 $(1, 2, 3)$ 的每一侧各填充一项，得到 $(2, 1, 2, 3, 2)$。
    1. 对二维张量的每一侧做一项镜像填充，并在各项互不相同的 $3 \times 3$ 张量上用手算核对。
    1. 用镜像填充代替零填充，重复 :numref:`subsec_padding_values` 的计算，并解释结果。
    1. 取 $5\times 5$ 的斜坡（ramp）$x_{ij} = j$，以及各项都等于 $\frac{1}{9}$ 的 $3\times 3$ 卷积核。证明内部的输出等于输入。分别在零填充和镜像填充下计算第一列和最后一列的输出，并找出一种能把斜坡原样再现的填充。

2. **空洞与网格化（gridding）。** 一个网络堆叠四个步幅为 1 的 $3 \times 3$ 卷积。空洞率加倍的排程（schedule）$(1, 2, 4, 8)$ 让一个输出元素的感受野边长达到 $31$。把它与恒定排程 $(4, 4, 4, 4)$ 比较。
    1. 把每个卷积核换成它的有效大小，用 :eqref:`eq_receptive_field` 计算恒定排程的感受野。
    1. 对每种排程，确定输出实际上依赖感受野内部的哪些像素，并把它们数出来。若输出只依赖感受野里的一张稀疏格点（lattice），就说该排程出现了*网格化*。
    1. 给出一个理由，说明网格化为何有损于分割这类稠密预测任务。
    1. ● 对一叠步幅为 1 的 $3 \times 3$ 卷积，陈述空洞 $d_1, \ldots, d_L$ 的一个条件，保证输出依赖其感受野中的每一个像素，并证明该条件是充分的。

3. **步幅与空洞。** 考虑 :numref:`fig_conv_rf_towers` 中的两个一维堆叠：不加填充，两个堆叠共用大小为 3 的卷积核 $\mathbf{w}_1, \mathbf{w}_2, \mathbf{w}_3$，并且每一层之后都有逐元素非线性。
    1. 把每个堆叠在位置 $i$ 处的输出写成输入的函数，并证明步幅堆叠在位置 $i$ 的输出等于空洞堆叠在位置 $4i$ 的输出。
    1. 对长度为 $n$ 的输入，不计边界，数出每个堆叠所做的乘法次数。
    1. 推广第一问：哪些空洞能复现步幅为 $s_1, \ldots, s_L$ 的堆叠？

4. **茎里的形状。** 一张 $224\times 224$ 的图像依次经过四层：填充为 3、步幅为 2 的 $7\times 7$ 卷积，填充为 1、步幅为 2 的 $3\times 3$ 卷积，以及两个填充为 1、步幅为 1 的 $3\times 3$ 卷积。
    1. 给出每一层输出的高。
    1. 用 :eqref:`eq_receptive_field` 计算最后一层一个单元的感受野。它看到的宽度占图像宽度的几分之几？
    1. 把前两层换成单个步幅为 4、不加填充的 $4\times 4$ 卷积，也就是本节的切块层。再次给出输出的高和感受野。第一层的相邻窗口是否仍然重叠？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/67)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/68)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/272)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17997)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §6.3]{.kicker}

填充、步幅与空洞<br>**边界控制 · 空间下采样 · 空洞覆盖范围 · 感受野增长**
:::
:::

::: {.slide title="基本卷积的三个几何困境（Three Geometric Dilemmas of Basic Convolutions）"}
[动机与空间权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **边界侵蚀 $\to$ 填充（$p$）：** 十个未加填充的 $5 \times 5$ 层把 $240 \times 240$ 的图像缩到 $200 \times 200$（面积损失 30%）；填充 $p = (k-1)/2$ 保持分辨率。
- **感受野只按线性缓慢增长 $\to$ 步幅（$s$）：** 步幅为 1 的 $3 \times 3$ 层需要 $>110$ 层才能横跨 $224 \times 224$；步幅 $s > 1$ 使覆盖按几何级数增长。
- **全分辨率下的上下文 $\to$ 空洞（$d$）：** 把卷积核抽头彼此隔开 $d$ 个像素，并且不增加参数。
:::

::: {.col .fig .big}
@fig:ch06-cnn-border-erosion
:::
:::
:::

::: {.slide title="为什么未加填充的卷积对边界像素采样不足（Why Unpadded Convolutions Under-Sample Border Pixels）"}
[边界像素的利用]{.kicker}

即便只是单独一层未加填充的 $k \times k$，靠近画面边缘的像素参与的滑动窗口也远少于内部像素：

![](../img/conv-reuse.svg){.nostretch width=62% fig-align="center"}

- **内部与角点的差距：** 与边界的距离 $\ge k-1$ 的内部像素参与 $k^2$ 个窗口（$5 \times 5$ 卷积核有 $25$ 个窗口），边缘像素最多出现在 $k$ 个窗口里，角上的像素**只出现在 1 个窗口里**。
- **累积起来的中心偏向：** 层叠之后，未加填充的卷积会按指数压低位于图像周边的信息。
:::

::: {.slide title="零填充恢复边界与输出尺寸（Zero Padding Restores Borders and Output Dimensions）"}
[按侧对称的填充]{.kicker}

上下两侧各放 $p_\textrm{h}$ 行零、左右两侧各放 $p_\textrm{w}$ 列零，有效输入网格就扩成 $(n_\textrm{h} + 2p_\textrm{h}) \times (n_\textrm{w} + 2p_\textrm{w})$：

::: {.cols .vc}
::: {.col}
$$\textrm{Output shape} = (n_\textrm{h} + 2p_\textrm{h} - k_\textrm{h} + 1) \times (n_\textrm{w} + 2p_\textrm{w} - k_\textrm{w} + 1)$$

- **保形填充（即同填充）：** 取 $p_\textrm{h} = (k_\textrm{h}-1)/2$ 和 $p_\textrm{w} = (k_\textrm{w}-1)/2$，正好抵掉 $k - 1$ 的收缩，使输出等于 $n_\textrm{h} \times n_\textrm{w}$。
- **示例（$3 \times 3$ 输入，$p=1$，$2 \times 2$ 卷积核）：** 填充使 $3 \times 3 \to 5 \times 5$，得到 $4 \times 4$ 的输出，而不是 $2 \times 2$。
:::

::: {.col .fig}
![](../img/conv-pad.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="为什么卷积核几乎总是奇数大小（Why Convolutional Kernels Are Almost Always Odd）"}
[对称填充下的网格对齐]{.kicker}

::: {.cols .vc}
::: {.col}
- **奇数 $k \in \{1, 3, 5, 7\}$：** $k - 1$ 是偶数，所以 $p = (k-1)/2$ 使两侧填充相等，每个窗口都以输入像素 $(i, j)$ 为中心。
- **偶数 $k$ 的不便：** $k - 1$ 是奇数，只能做非对称填充（$p_{\textrm{left}} \ne p_{\textrm{right}}$），层与层之间还会偏移半个像素。
:::

::: {.col .fig .big}
@fig:ch06-cnn-odd-vs-even-kernel
:::
:::
:::

::: {.slide title="在代码里核对保形填充（Verifying Shape-Preserving Padding in Code）"}
[批量与通道的包装辅助函数]{.kicker}

内置的二维卷积层要求输入是带批量轴和通道轴的四维张量。辅助函数 `comp_conv2d` 给二维矩阵（matrix）$(H, W)$ 包上长度为 1 的批量维与通道维，并返回二维空间输出：

@padding-and-strides-zero-padding-1

@padding-and-strides-padding-1
:::

::: {.slide title="边界上的陷阱：零填充成了一圈暗框（Boundary Pitfalls: Zero Padding as a Dark Frame）"}
[隐式的位置泄漏，以及反射填充与复制填充]{.kicker}

::: {.cols .vc}
::: {.col}
@padding-and-strides-padding-values

- **边界变暗（$9 \to 6 \to 4$）：** 零填充造出一圈人造暗框，把绝对的空间位置泄漏给深层。
- **生成时的补救：** 反射填充或复制填充把常数强度一直保持到边界。
:::

::: {.col .fig}
@fig:ch06-cnn-padding-dark-frame
:::
:::
:::

::: {.slide title="步幅卷积：对网格下采样（Strided Convolutions: Downsampling the Grid）"}
[滑动窗口一次跨过 $s > 1$ 个像素]{.kicker}

不再对每个像素都计算卷积核（$s = 1$）。竖直步幅 $s_\textrm{h}$ 与水平步幅 $s_\textrm{w}$ 让窗口每一步移动 $s_\textrm{h}$ 行、$s_\textrm{w}$ 列：

::: {.cols .vc}
::: {.col}
- **示例（在填充后的 $3 \times 3$ 上，$s_\textrm{h} = 3$，$s_\textrm{w} = 2$）：**
  - 左上窗口（灰色）：$0\cdot 0 + 0\cdot 1 + 0\cdot 2 + 0\cdot 3 = 0$。
  - 右移 2 列（蓝色）：$0\cdot 0 + 0\cdot 1 + 1\cdot 2 + 2\cdot 3 = 8$。
  - 下移 3 行（橙色）：$0\cdot 0 + 6\cdot 1 + 0\cdot 2 + 0\cdot 3 = 6$。
- **省下的计算：** 每隔 $s$ 行、每隔 $s$ 列才求一次值，输出激活值（activation）和乘加（multiply-add）的次数变为原来的 $1/(s_\textrm{h} s_\textrm{w})$。
:::

::: {.col .fig}
![](../img/conv-stride.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="推导带步幅的输出形状公式（Deriving the Strided Output-Shape Formula）"}
[有效步数，再加起始位置]{.kicker}

::: {.cols .vc}
::: {.col}
$$h_\textrm{o} = \left\lfloor \frac{n_\textrm{h} + 2p_\textrm{h} - k_\textrm{h}}{s_\textrm{h}} \right\rfloor + 1$$

- **计算步数：** 大小为 $k$ 的第一个窗口放在下标 $0$ 之后，剩下的 $n + 2p - k$ 个像素还能放下 $\lfloor (n+2p-k)/s \rfloor$ 个长度为 $s$ 的步。
- **在同填充下（$2p = k - 1$）：** 化简成 $h_\textrm{o} = \lceil n / s \rceil$，分辨率恰好除以 $s$。
:::

::: {.col .fig}
@fig:ch06-cnn-stride-step-derivation
:::
:::
:::

::: {.slide title="代码与设计模式中的步幅下采样（Strided Downsampling in Code and Design Patterns）"}
[三种典型的填充与步幅设定]{.kicker}

::: {.cols .vc}
::: {.col}
@padding-and-strides-stride-1

- **三种标准设定：** 保持分辨率（$k=3, p=1, s=1$），在阶段交界处把分辨率减半（$k=3, p=1, s=2$），或划分成互不重叠的词元（$p=0, s=k$）。
:::

::: {.col .fig}
@fig:ch06-cnn-three-stride-regimes
:::
:::
:::

::: {.slide title="步幅下感受野的几何增长（Geometric Receptive-Field Growth Under Stride）"}
[靠前的步幅会放大其后每一层卷积核]{.kicker}

::: {.cols .vc}
::: {.col}
$$r = 1 + \sum_{i=1}^{L} (k_i - 1) \prod_{j=1}^{i-1} s_j$$

- **累积乘数 $\prod_{j < i} s_j$：** 靠前的每一步幅都放大它之上所有层的空间覆盖，而且与填充 $p$ 无关。
- **线性覆盖与几何覆盖：** 三个 $3 \times 3$ 层在 $s=(1,1,1)$ 时覆盖 $r = 7$，在 $s=(2,2,1)$ 时覆盖 $r = 15$。
:::

::: {.col .fig}
@fig:ch06-cnn-geometric-rf-stride
:::
:::
:::

::: {.slide title="空洞卷积：步幅为 1 时扩大覆盖范围（Dilated Convolutions: Expanding Footprints at Stride 1）"}
[按空洞率 d 把卷积核抽头隔开]{.kicker}

任务既要宽的感受野、*又不*丢掉空间分辨率时（例如逐像素的语义分割），**空洞**在相邻抽头之间插入 $d - 1$ 个像素的空隙：

::: {.cols .vc}
::: {.col}
- **有效卷积核大小 $k'$：** 空洞率为 $d$ 的 $k \times k$ 卷积核，覆盖范围是
  $$k' = k + (k - 1)(d - 1) = d(k - 1) + 1$$
- **不额外增加参数或浮点运算次数（FLOPs）：** 在 $d = 2$ 时，$3 \times 3$ 卷积核覆盖一块 $5 \times 5$ 的范围（$k' = 2(2)+1 = 5$），每个像素只用 **$9$ 个权重和 $9$ 次乘加**，而不是 $25$ 次。
:::

::: {.col .fig}
![](../img/arch-conv-dilation.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="统一的形状公式：填充、步幅与空洞（Unified Shape Formula: Padding, Stride & Dilation）"}
[代入有效卷积核大小 k' = d(k - 1) + 1]{.kicker}

把步幅输出形状公式里的 $k$ 换成 $k' = d(k - 1) + 1$，就得到沿一个轴管住每一个卷积层的总公式：

$$n_\textrm{out} = \left\lfloor \frac{n + 2p - d(k - 1) - 1}{s} \right\rfloor + 1$$

@padding-and-strides-dilation

- **核对：** 在 $8 \times 8$、未加填充的输入上（$p=0, s=1$），空洞 $d=2$ 的 $3 \times 3$ 卷积核有效大小为 $k' = 5$，给出的 $4 \times 4$ 输出形状与稠密的 $5 \times 5$ 卷积核完全相同。
:::

::: {.slide title="步幅塔与空洞塔：覆盖距离与空间密度（Strided vs. Dilated Towers: Reach vs. Density）"}
[比较步幅 (2, 2, 1) 与空洞 (1, 2, 4)]{.kicker}

在感受野公式里，把 $k_i - 1$ 换成 $k'_i - 1 = d_i(k_i - 1)$。步幅为 1 时若把空洞率加倍成 $d_i = 2^{i-1}$，感受野就**按指数**增长（$3 \times 3$ 卷积核的 $r = 2^{L+1} - 1$）：

![](../img/conv-rf-towers.svg){.nostretch width=60% fig-align="center"}

- **（a）步幅塔（$s = 2, 2, 1$，$d = 1, 1, 1$）：** 达到 $r = 1 + 2 + 4 + 8 = 15$ 个输入像素，并下采样到每第 4 个空间位置（二维下大约便宜 $16\times$）。
- **（b）空洞塔（$s = 1, 1, 1$，$d = 1, 2, 4$）：** 抽头接法相同，达到恰好一样的 $r = 1 + 2(1) + 2(2) + 2(4) = 15$ 个输入像素，同时在全分辨率下计算**每一个空间位置**。
:::

::: {.slide title="系统上的陷阱：空洞的网格化伪影（Systems Pitfall: Dilation Gridding Artifacts）"}
[恒定空洞排程为何会留下盲格点]{.kicker}

::: {.cols .vc}
::: {.col}
- **网格化的危害：** 恒定空洞 $d = (4, 4, 4, 4)$ 只采样偏移 $(i+4a, j+4b)$，在 $33 \times 33$ 的方框里，$1{,}089$ 个像素中只读到 $81$ 个（$7.4\%$）。
- **看不见细结构：** 落在 $4$ 像素格线之间的小物体碰不到任何一个权重。
- **加倍排程的补救：** 排程 $d = (1, 2, 4, 8)$ 补上每一处空隙，达到 $100\%$ 的稠密覆盖（$r = 31$）。
:::

::: {.col .fig .big}
@fig:ch06-cnn-dilation-gridding
:::
:::
:::

::: {.slide title="概念检查：形状与感受野（Concept Check: Shapes and Receptive Fields）"}
[概念检查]{.kicker}

拿统一的形状公式和感受野公式检验一下：

1. **未加填充的堆叠与加了填充的堆叠：** $28 \times 28$ 的图像经过三个未加填充、步幅为 1 的 $5 \times 5$ 层，输出形状是什么？怎样的每侧填充 $p$ 能让这三层之后仍是 $28 \times 28$？
2. **ResNet 式茎：** $224 \times 224$ 的图像先经过一个 $7 \times 7$ 卷积（$p=3, s=2$），再经过一个 $3 \times 3$ 卷积（$p=1, s=2$）。每一层之后的空间形状是什么，第二层之后一个单元的感受野 $r$ 又是多少？
3. **空洞下的保形填充：** 对空洞 $d = 4$、步幅 $s = 1$ 的 $3 \times 3$ 卷积核，每侧填充多少 $p$ 才能保持输入的高和宽？

::: {.d2l-note .fragment .fade-up}
**答案：**
（1）每个未加填充的 $5 \times 5$ 层减去 $4$ 个像素：$28 \to 24 \to 20 \to 16$（$16 \times 16$）。每侧填充 $p = (5-1)/2 = 2$ 保持 $28 \times 28$。
（2）第 1 层输出：$\lfloor(224+6-7)/2\rfloor + 1 = 112 \times 112$。第 2 层输出：$\lfloor(112+2-3)/2\rfloor + 1 = 56 \times 56$。第 2 层之后的感受野：$r = 1 + (7-1)(1) + (3-1)(2) = 1 + 6 + 4 = 11$ 个像素。
（3）有效卷积核大小是 $k' = 4(3-1)+1 = 9$，因此保形填充需要每侧 $p = (k'-1)/2 = 4$ 个像素。
:::
:::

::: {.slide title="小结与要点（Summary & Key Takeaways）"}
[本节综合]{.kicker}

| 超参数（hyperparameter） | 对输出大小 $n_\textrm{out}$ 的影响 | 对感受野 $r$ 的影响 | 在系统与架构中的角色 |
|---|---|---|---|
| **填充（每侧 $p$）** | 给有效输入长度加上 $2p$ | 没有（$r$ 与 $p$ 无关） | 防止边界收缩；在 $s=1$ 时 $p = (k-1)/2$ 保持 $H \times W$ |
| **步幅（$s$）** | 把输出长度除以 $s$（$\approx \lceil n/s \rceil$） | 把它之后每一层的覆盖乘上 $s$ | 激活值与乘加次数按 $s^2$ 减少；感受野按几何级数增长 |
| **空洞（$d$）** | 卷积核由 $k \to k' = d(k-1)+1$ | 给 $r$ 加上 $d(k-1) \prod_{j<i} s_j$ | 全分辨率下感受野指数增长（额外参数为 $0$） |
| **主公式** | $\lfloor (n + 2p - d(k-1) - 1)/s \rfloor + 1$ | $1 + \sum_{i=1}^L d_i(k_i - 1)\prod_{j<i} s_j$ | 管住全部一维、二维与三维的卷积层和池化（pooling）层 |

::: {.d2l-note}
**下一节（§{sec_channels}）：** 把卷积从单通道二维网格推广到输入通道与输出通道堆成的三维结构，计入 $c_\textrm{i} c_\textrm{o}$ 的计算与内存代价，并构造 $1 \times 1$ 的瓶颈层（bottleneck layer）。
:::
:::
