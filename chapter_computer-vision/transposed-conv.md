# 转置卷积（Transposed Convolution）
:label:`sec_transposed_conv`

到目前为止我们见过的 CNN 层，例如卷积层（convolutional layer）（:numref:`sec_conv_layer`）和池化层（pooling layer）（:numref:`sec_pooling`），通常会缩小（下采样（downsampling））输入的空间维度（高和宽），或者保持它们不变。在像素级分类的语义分割（semantic segmentation）里，如果输入和输出的空间维度相同，会很方便。例如，一个输出像素的通道（channel）维就可以存放同一空间位置上那个输入像素的分类结果。

要做到这一点，尤其是在空间维度已经被 CNN 层缩小之后，我们可以使用另一类 CNN 层，它能放大（上采样（upsampling））中间特征图（feature map）的空间维度。本节介绍*转置卷积*（transposed convolution），它也称*分数步幅卷积*（fractionally-strided convolution） :cite:`Dumoulin.Visin.2016`，用来反过来做卷积所做的下采样。

```{.python .input #transposed-conv-transposed-convolution}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #transposed-conv-transposed-convolution}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #transposed-conv-transposed-convolution}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #transposed-conv-transposed-convolution}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 基本运算（Basic Operation）

暂且忽略通道，我们从步幅（stride）为 1、没有填充（padding）的基本转置卷积运算开始。设给定一个 $n_h \times n_w$ 的输入张量（tensor）和一个 $k_h \times k_w$ 的卷积核（kernel）。以步幅 1 滑动卷积核窗口，每一行滑动 $n_w$ 次、每一列滑动 $n_h$ 次，一共得到 $n_h n_w$ 个中间结果。每个中间结果都是一个初始化为零的 $(n_h + k_h - 1) \times (n_w + k_w - 1)$ 张量。为了计算每个中间张量，输入张量里的每个元素都乘以卷积核，使得到的 $k_h \times k_w$ 张量替换每个中间张量中的一块。注意，每个中间张量里被替换的那一块的位置，对应于计算所用的那个输入张量元素的位置。最后，把所有中间结果加起来，就得到输出。

作为一个例子，:numref:`fig_trans_conv` 说明了对一个 $2\times 2$ 的输入张量，如何用 $2\times 2$ 的卷积核计算转置卷积。

![用 $2\times 2$ 卷积核做的转置卷积。阴影部分既是某个中间张量的一块，也是计算所用的输入张量元素和卷积核张量元素。](../img/trans_conv.svg)
:label:`fig_trans_conv`

对输入矩阵 `X` 和卷积核矩阵 `K`，我们可以实现这个基本的转置卷积运算 `trans_conv`。

```{.python .input #transposed-conv-basic-operation-1}
#@tab mxnet, pytorch
def trans_conv(X, K):
    h, w = K.shape
    Y = d2l.zeros((X.shape[0] + h - 1, X.shape[1] + w - 1))
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Y[i: i + h, j: j + w] += X[i, j] * K
    return Y
```

```{.python .input #transposed-conv-basic-operation-1}
#@tab tensorflow
def trans_conv(X, K):
    n_h, n_w = X.shape
    # Add each scaled kernel X[i, j] * K, zero-padded into place at (i, j)
    return tf.add_n([tf.pad(X[i, j] * K, [[i, n_h - 1 - i], [j, n_w - 1 - j]])
                     for i in range(n_h) for j in range(n_w)])
```

```{.python .input #transposed-conv-basic-operation-1}
#@tab jax
def trans_conv(X, K):
    h, w = K.shape
    Y = d2l.zeros((X.shape[0] + h - 1, X.shape[1] + w - 1))
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            Y = Y.at[i: i + h, j: j + w].add(X[i, j] * K)
    return Y
```

与通过卷积核*减少*输入元素的常规卷积（:numref:`sec_conv_layer`）相反，转置卷积通过卷积核*广播*（broadcast）输入元素，从而产生一个比输入更大的输出。我们可以按 :numref:`fig_trans_conv` 构造输入张量 `X` 和卷积核张量 `K`，来验证上面这个基本二维转置卷积运算实现的输出。

```{.python .input #transposed-conv-basic-operation-2}
X = d2l.tensor([[0.0, 1.0], [2.0, 3.0]])
K = d2l.tensor([[0.0, 1.0], [2.0, 3.0]])
trans_conv(X, K)
```

另一种做法是，当输入 `X` 和卷积核 `K` 都是四维张量时，我们可以用高级 API 得到同样的结果。

```{.python .input #transposed-conv-basic-operation-3}
#@tab mxnet
X, K = X.reshape(1, 1, 2, 2), K.reshape(1, 1, 2, 2)
tconv = nn.Conv2DTranspose(1, kernel_size=2)
tconv.initialize(init.Constant(K))
tconv(X)
```

```{.python .input #transposed-conv-basic-operation-3}
#@tab pytorch
X, K = X.reshape(1, 1, 2, 2), K.reshape(1, 1, 2, 2)
tconv = nn.ConvTranspose2d(1, 1, kernel_size=2, bias=False)
tconv.weight.data = K
tconv(X)
```

```{.python .input #transposed-conv-basic-operation-3}
#@tab tensorflow
X, K = tf.reshape(X, (1, 2, 2, 1)), tf.reshape(K, (2, 2, 1, 1))
tconv = tf.keras.layers.Conv2DTranspose(1, kernel_size=2, use_bias=False)
tconv.build(X.shape)
tconv.kernel.assign(K)
tconv(X)
```

```{.python .input #transposed-conv-basic-operation-3}
#@tab jax
X, K = X.reshape(1, 2, 2, 1), K.reshape(2, 2, 1, 1)
# transpose_kernel=True flips the kernel: the transpose of a convolution
tconv = nnx.ConvTranspose(1, 1, kernel_size=(2, 2), padding='VALID',
                          transpose_kernel=True, use_bias=False,
                          rngs=nnx.Rngs(0))
tconv.kernel[...] = K
tconv(X)
```

## 填充、步幅与多通道（Padding, Strides, and Multiple Channels）

与填充加在输入上的常规卷积不同，转置卷积里填充加在输出上。例如，当把高和宽每一侧的填充数指定为 1 时，转置卷积输出的第一行、最后一行、第一列和最后一列都会被去掉。

:begin_tab:`tensorflow`
Keras 的 `Conv2DTranspose` 不接受数值形式的填充，因此我们通过切分它的输出来去掉第一行、最后一行、第一列和最后一列。
:end_tab:

:begin_tab:`jax`
我们使用不带填充的 `nnx.ConvTranspose`（`padding='VALID'`），并通过切分它的输出来去掉第一行、最后一行、第一列和最后一列。
:end_tab:

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-1}
#@tab mxnet
tconv = nn.Conv2DTranspose(1, kernel_size=2, padding=1)
tconv.initialize(init.Constant(K))
tconv(X)
```

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-1}
#@tab pytorch
tconv = nn.ConvTranspose2d(1, 1, kernel_size=2, padding=1, bias=False)
tconv.weight.data = K
tconv(X)
```

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-1}
#@tab tensorflow
# Keras has no numeric padding here: apply, then remove the outer border
tconv(X)[:, 1:-1, 1:-1, :]
```

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-1}
#@tab jax
tconv = nnx.ConvTranspose(1, 1, kernel_size=(2, 2), padding='VALID',
                          transpose_kernel=True, use_bias=False,
                          rngs=nnx.Rngs(0))
tconv.kernel[...] = K
# Apply, then remove the outer border (the effect of padding 1)
tconv(X)[:, 1:-1, 1:-1, :]
```

在转置卷积里，步幅是为中间结果（因而也是为输出）指定的，不是为输入指定的。使用与 :numref:`fig_trans_conv` 相同的输入张量和卷积核张量，把步幅从 1 改成 2，会同时增大中间张量的高和宽，因而也增大 :numref:`fig_trans_conv_stride2` 里的输出张量。

![用 $2\times 2$ 卷积核、步幅为 2 做的转置卷积。阴影部分既是某个中间张量的一块，也是计算所用的输入张量元素和卷积核张量元素。](../img/trans_conv_stride2.svg)
:label:`fig_trans_conv_stride2`

下面这段代码可以验证 :numref:`fig_trans_conv_stride2` 里步幅为 2 的转置卷积输出。

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-2}
#@tab mxnet
tconv = nn.Conv2DTranspose(1, kernel_size=2, strides=2)
tconv.initialize(init.Constant(K))
tconv(X)
```

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-2}
#@tab pytorch
tconv = nn.ConvTranspose2d(1, 1, kernel_size=2, stride=2, bias=False)
tconv.weight.data = K
tconv(X)
```

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-2}
#@tab tensorflow
tconv = tf.keras.layers.Conv2DTranspose(1, kernel_size=2, strides=2,
                                        use_bias=False)
tconv.build(X.shape)
tconv.kernel.assign(K)
tconv(X)
```

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-2}
#@tab jax
tconv = nnx.ConvTranspose(1, 1, kernel_size=(2, 2), strides=(2, 2),
                          padding='VALID', transpose_kernel=True,
                          use_bias=False, rngs=nnx.Rngs(0))
tconv.kernel[...] = K
tconv(X)
```

对于多个输入通道和输出通道，转置卷积的做法与常规卷积相同。设输入有 $c_i$ 个通道，并且转置卷积为每个输入通道指定一个 $k_h\times k_w$ 的卷积核张量。当指定了多个输出通道时，每个输出通道都会有一个 $c_i\times k_h\times k_w$ 的卷积核。

总的来说，如果我们把 $\mathsf{X}$ 送入卷积层 $f$ 以输出 $\mathsf{Y}=f(\mathsf{X})$，并创建一个转置卷积层 $g$，它的超参数（hyperparameter）与 $f$ 相同，只是输出通道数等于 $\mathsf{X}$ 的通道数，那么 $g(Y)$ 就会与 $\mathsf{X}$ 形状（shape）相同。下面的例子可以说明这一点。注意，当步幅大于 1 时，多种输入形状在卷积下都可以映射到同一个输出形状，因此形状匹配在一般情况下并不能保证。这时可以用额外的输出填充来消除这种歧义。

:begin_tab:`mxnet`
`nn.Conv2DTranspose` 通过参数 `output_padding` 接受它。
:end_tab:

:begin_tab:`pytorch`
`nn.ConvTranspose2d` 通过参数 `output_padding` 接受它。
:end_tab:

:begin_tab:`tensorflow`
`tf.keras.layers.Conv2DTranspose` 通过参数 `output_padding` 接受它。
:end_tab:

:begin_tab:`jax`
`nnx.ConvTranspose` 没有参数 `output_padding`；改由显式的 `(low, high)` 填充对来设定输出大小。
:end_tab:

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-3}
#@tab mxnet
X = mnp.random.uniform(size=(1, 10, 16, 16))
conv = nn.Conv2D(20, kernel_size=5, padding=2, strides=3)
tconv = nn.Conv2DTranspose(10, kernel_size=5, padding=2, strides=3)
conv.initialize()
tconv.initialize()
tconv(conv(X)).shape == X.shape
```

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-3}
#@tab pytorch
X = torch.rand(size=(1, 10, 16, 16))
conv = nn.Conv2d(10, 20, kernel_size=5, padding=2, stride=3)
tconv = nn.ConvTranspose2d(20, 10, kernel_size=5, padding=2, stride=3)
tconv(conv(X)).shape == X.shape
```

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-3}
#@tab tensorflow
# Channels last: (batch, height, width, channels)
X = tf.random.uniform((1, 16, 16, 10))
conv = tf.keras.Sequential([tf.keras.layers.ZeroPadding2D(2),
                            tf.keras.layers.Conv2D(20, kernel_size=5,
                                                   strides=3)])
tconv = tf.keras.layers.Conv2DTranspose(10, kernel_size=5, strides=3)
# Padding 2 on the transposed side removes two rows/columns per border
tconv(conv(X))[:, 2:-2, 2:-2, :].shape == X.shape
```

```{.python .input #transposed-conv-padding-strides-and-multiple-channels-3}
#@tab jax
# Channels last: (batch, height, width, channels)
X = jax.random.normal(jax.random.PRNGKey(0), (1, 16, 16, 10))
conv = nnx.Conv(10, 20, kernel_size=(5, 5), padding=2, strides=(3, 3),
                rngs=nnx.Rngs(1))
tconv = nnx.ConvTranspose(20, 10, kernel_size=(5, 5), strides=(3, 3),
                          padding='VALID', transpose_kernel=True,
                          rngs=nnx.Rngs(2))
# Padding 2 on the transposed side removes two rows/columns per border
tconv(conv(X))[:, 2:-2, 2:-2, :].shape == X.shape
```

## 与矩阵转置的联系（Connection to Matrix Transposition）
:label:`subsec-connection-to-mat-transposition`

转置卷积得名于矩阵转置（matrix transposition）。为了说明这一点，我们先看如何用矩阵乘法来实现卷积。在下面的例子里，我们定义一个 $3\times 3$ 的输入 `X` 和一个 $2\times 2$ 的卷积核 `K`，然后用函数 `corr2d` 计算卷积输出 `Y`。

```{.python .input #transposed-conv-connection-to-matrix-transposition-1}
X = d2l.reshape(d2l.arange(9.0), (3, 3))
K = d2l.tensor([[1.0, 2.0], [3.0, 4.0]])
Y = d2l.corr2d(X, K)
Y
```

接下来，我们把卷积核 `K` 改写成一个含有大量零的稀疏权重矩阵 `W`。这个权重矩阵的形状是（$4$，$9$），其中的非零元素来自卷积核 `K`。

```{.python .input #transposed-conv-connection-to-matrix-transposition-2}
#@tab mxnet, pytorch
def kernel2matrix(K):
    k, W = d2l.zeros(5), d2l.zeros((4, 9))
    k[:2], k[3:5] = K[0, :], K[1, :]
    W[0, :5], W[1, 1:6], W[2, 3:8], W[3, 4:] = k, k, k, k
    return W

W = kernel2matrix(K)
W
```

```{.python .input #transposed-conv-connection-to-matrix-transposition-2}
#@tab tensorflow
def kernel2matrix(K):
    k = tf.concat([K[0, :], d2l.zeros(1), K[1, :]], 0)  # length 5
    # Row r holds k shifted right by the r-th window offset 0, 1, 3, 4
    return tf.stack([tf.pad(k, [[s, 4 - s]]) for s in (0, 1, 3, 4)])

W = kernel2matrix(K)
W
```

```{.python .input #transposed-conv-connection-to-matrix-transposition-2}
#@tab jax
def kernel2matrix(K):
    k = jnp.zeros(5)
    k = k.at[:2].set(K[0, :])
    k = k.at[3:5].set(K[1, :])
    W = jnp.zeros((4, 9))
    W = W.at[0, :5].set(k)
    W = W.at[1, 1:6].set(k)
    W = W.at[2, 3:8].set(k)
    W = W.at[3, 4:].set(k)
    return W

W = kernel2matrix(K)
W
```

把输入 `X` 按行拼接起来，得到一个长度为 9 的向量。然后 `W` 与向量化之后的 `X` 的矩阵乘法给出一个长度为 4 的向量。把它重新塑形之后，我们就能得到与上面那个原始卷积运算相同的结果 `Y`：我们刚刚用矩阵乘法实现了卷积。

```{.python .input #transposed-conv-connection-to-matrix-transposition-3}
Y == d2l.reshape(d2l.matmul(W, d2l.reshape(X, (-1, 1))), (2, 2))
```

同样，我们可以用矩阵乘法来实现转置卷积。在下面的例子里，我们把上面常规卷积的 $2 \times 2$ 输出 `Y` 当作转置卷积的输入。要用矩阵相乘来实现这个运算，我们只需要把权重矩阵 `W` 转置，新的形状是 $(9, 4)$。

```{.python .input #transposed-conv-connection-to-matrix-transposition-4}
Z = trans_conv(Y, K)
Z == d2l.reshape(d2l.matmul(d2l.transpose(W), d2l.reshape(Y, (-1, 1))), (3, 3))
```

考虑用矩阵相乘来实现卷积。给定一个输入向量 $\mathbf{x}$ 和一个权重矩阵 $\mathbf{W}$，卷积的前向传播（forward propagation）函数可以通过把输入乘以权重矩阵来实现，并输出一个向量 $\mathbf{y}=\mathbf{W}\mathbf{x}$。由于反向传播（backpropagation）遵循链式法则（chain rule），并且 $\nabla_{\mathbf{x}}\mathbf{y}=\mathbf{W}^\top$，卷积的反向传播函数可以通过把输入乘以转置后的权重矩阵 $\mathbf{W}^\top$ 来实现。因此，转置卷积层正好可以交换卷积层的前向传播函数和反向传播函数：它的前向传播函数和反向传播函数分别把输入向量乘以 $\mathbf{W}^\top$ 和 $\mathbf{W}$。

## 小结

* 与通过卷积核减少输入元素的常规卷积相反，转置卷积通过卷积核广播输入元素，从而产生一个比输入更大的输出。
* 如果我们把 $\mathsf{X}$ 送入卷积层 $f$ 以输出 $\mathsf{Y}=f(\mathsf{X})$，并创建一个转置卷积层 $g$，它的超参数与 $f$ 相同，只是输出通道数等于 $\mathsf{X}$ 的通道数，那么 $g(Y)$ 就会与 $\mathsf{X}$ 形状相同。当步幅为 1 时这一点成立；当步幅大于 1 时，由于多种输入形状可以共用同一个卷积输出形状，可能还需要额外的 `output_padding`。
* 我们可以用矩阵乘法来实现卷积。转置卷积层正好可以交换卷积层的前向传播函数和反向传播函数。


## 练习

1. 在 :numref:`subsec-connection-to-mat-transposition` 里，卷积的输入 `X` 和转置卷积的输出 `Z` 形状相同。它们的值也相同吗？为什么？
1. 用矩阵乘法来实现卷积高效吗？为什么？
1. 根据本节的描述，推导输入高为 $n$、卷积核高为 $k$、填充为 $p$、步幅为 $s$ 的转置卷积的输出高：中间结果相隔 $s$ 行放置，填充在每一边去掉 $p$ 行。在本节的 `conv` 和 `tconv` 上检验这个公式（卷积核 5，填充 2，步幅 3）：对 $16\times 16$ 的输入计算 `conv(X)` 的高，再计算 `tconv(conv(X))` 的高。列出 `conv` 会映射到同一个输出高的所有输入高，并给出 `tconv` 为了恢复其中每一个所需要的额外行数（即 `output_padding`）。
1. 把一个元素全为 1、步幅为 2、没有填充的 $3\times 3$ 卷积核的转置卷积，作用到一个元素全为 1 的 $4\times 4$ 输入上，并报告 $9\times 9$ 的输出。通过数一数每个输出位置有哪些输入元素对它有贡献，解释它的棋盘格图案。证明：对步幅 $s$，输出的内部为常数，当且仅当 $s$ 整除卷积核大小 $k$；并检验卷积核大小 2、3 和 4 里，哪些在步幅为 2 时给出常数的内部。
1. 给 `trans_conv` 加上一个参数 `stride`，并对照 :numref:`fig_trans_conv_stride2` 里的输出做检查。然后说明，同样的输出可以由三步得到：在相邻的输入元素之间，沿行和列各插入 $s-1$ 个零；在结果的每一侧用 $k-1$ 个零做填充；再用旋转 180 度的卷积核调用 `d2l.corr2d`。证明这个等价性，对随机的输入和卷积核做数值验证，并由此解释*分数步幅卷积*这个名称。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/376)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1450)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1450)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1450)
:end_tab:

<!-- slides -->

::: {.slide title="转置卷积（Transposed Convolution）"}
标准的卷积加池化这一叠会降低空间分辨率。对于稠密预测（语义分割、生成模型（generative model）、超分辨率（super-resolution）），我们需要走*另一*个方向——把特征上采样回图像分辨率。

标准的工具是**转置卷积**，也称“反卷积（deconvolution）”（这个叫法并不准确——它并不是真正的逆）。每个输入元素都把*整个卷积核*广播到输出里，来自相邻位置的贡献再加起来：

![一个 $2 \times 2$ 的转置卷积：每个输入元素都把自己的卷积核散布到输出里。](../img/trans_conv.svg){width=68%}

输出形状变大：步幅为 1、卷积核为 $k$、没有填充时，$n_{\text{out}} = n_{\text{in}} + k - 1$。步幅为 $s$ 时，相应地成倍放大。
:::

::: {.slide title="从零实现（From-scratch implementation）"}
@transposed-conv-transposed-convolution

. . .

@transposed-conv-basic-operation-1
:::

::: {.slide title="在一个小例子上验证（Verify on a small example）"}
手写的实现应当与框架的算子一致。如果形状或数值不同，通常的原因是填充的语义或通道的布局：

@transposed-conv-basic-operation-2
:::

::: {.slide title="在一个小例子上验证（续）（Verify on a small example (cont.)）" except="jax,tensorflow"}
通过框架的算子得到同样的结果（PyTorch 的 `ConvTranspose2d` 等）：

@transposed-conv-basic-operation-3
:::

::: {.slide title="在一个小例子上验证（续）（Verify on a small example (cont.)）" only="jax,tensorflow" layout="code"}
通过框架的算子得到同样的结果（PyTorch 的 `ConvTranspose2d` 等）：

@transposed-conv-basic-operation-3
:::

::: {.slide title="填充、步幅、通道（Padding, stride, channels）"}
这里的填充是*去掉*输出的行和列，而不是加上它们——这是反过来的理解：

@transposed-conv-padding-strides-and-multiple-channels-1
:::

::: {.slide title="步幅（Stride）"}
步幅大于 1 会在散布之前，在输入元素*之间*插入零——转置卷积就是这样上采样的：

![步幅为 2 的转置卷积：每个输入元素的卷积核被放到间距加倍的位置上，然后再求和。](../img/trans_conv_stride2.svg){width=68%}
:::

::: {.slide title="步幅（续）（Stride (cont.)）" except="jax,tensorflow"}
步幅为 2 时，$2 \times 2$ 的输入变成 $4 \times 4$ 的输出：

@transposed-conv-padding-strides-and-multiple-channels-2
:::

::: {.slide title="步幅（续）（Stride (cont.)）" only="jax,tensorflow" layout="code"}
步幅为 2 时，$2 \times 2$ 的输入变成 $4 \times 4$ 的输出：

@transposed-conv-padding-strides-and-multiple-channels-2
:::

::: {.slide title="多通道（Multiple channels）"}
多通道的做法正如预期：输入通道经由卷积核做归约求和，输出通道并行地叠在一起：

@transposed-conv-padding-strides-and-multiple-channels-3
:::

::: {.slide title="与矩阵转置的联系（Connection to matrix transposition）"}
标准卷积可以写成一次稀疏矩阵乘法 $\mathbf{y} = \mathbf{K}\mathbf{x}$，其中 $\mathbf{K}$ 编码了卷积核、步幅和填充。

转置卷积乘的是*转置*：$\mathbf{x}' = \mathbf{K}^\top \mathbf{y}$。名称就是由此而来的。

@transposed-conv-connection-to-matrix-transposition-1
:::

::: {.slide title="与矩阵转置的联系（续）（Connection to matrix transposition (cont.)）"}
把 $2 \times 2$ 的卷积核写成一个稀疏的 $4 \times 9$ 矩阵 $\mathbf{W}$，每一行对应一个输出元素：

@transposed-conv-connection-to-matrix-transposition-2
:::

::: {.slide title="矩阵视角（续）（Matrix view (cont.)）"}
@transposed-conv-connection-to-matrix-transposition-3

. . .

@transposed-conv-connection-to-matrix-transposition-4
:::

::: {.slide title="回顾（Recap）"}
- 转置卷积是一种上采样运算；每个输入元素把整个卷积核散布到输出里，重叠的贡献再求和。
- 步幅大于 1 会在输入之间插入零，从而按 $s$ 上采样。
- 在数学上，它是普通卷积的矩阵形式的*转置*（名称由此而来）。
- 它是全卷积网络（fully convolutional network, FCN）、U-Net、GAN 生成器和 VAE 解码器的主力。
- 现代的替代做法是：双线性上采样加上 3×3 卷积——可以避免转置卷积可能产生的棋盘格伪影。
:::
