```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 图像上的卷积（Convolutions for Images）
:label:`sec_conv_layer`

在 :numref:`sec_why-conv` 中，我们在纸面上从两条几何原理推导出了卷积层（convolutional layer）：平移等变性（translation equivariance）与局部性（locality）。现在来看那个公式在一幅图像上实际算出什么，以及梯度下降（gradient descent）能否从数据里自动发现有用的卷积核（kernel）。

考虑定位明亮区域与黑暗区域交界处的垂直边缘。每个像素（pixel）减去它右侧相邻的像素（$[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$），在均匀区域内得到零，在从白过渡到黑处得到 $+1$，在从黑回到白处得到 $-1$。让这个只有两个权重的检测器 $(1, -1)$ 扫过图像上每一个卷积核放得下的位置，就得到一幅*边缘图*（edge map）。本节实现二维互相关（two-dimensional cross-correlation），检验我们手工设计的边缘检测器（edge detector），让梯度下降从数据中直接*学出* $(1, -1)$，说明一次卷积怎样变成单次矩阵乘法（matrix multiplication），即 *im2col*，并推导把层堆叠起来如何加宽一个单元（unit）的感受野（receptive field）。

```{.python .input #conv-layer-convolutions-for-images}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #conv-layer-convolutions-for-images}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #conv-layer-convolutions-for-images}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #conv-layer-convolutions-for-images}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 互相关（Cross-Correlation）

### 运算（The Operation）

此刻先把通道（channel）放在一边。设输入 $\mathbf{X}$ 是一个 $n_\textrm{h} \times n_\textrm{w}$ 的矩阵，卷积核 $\mathbf{K}$ 是一个 $k_\textrm{h} \times k_\textrm{w}$ 的矩阵。卷积核定义了一个形状（shape）为 $k_\textrm{h} \times k_\textrm{w}$ 的滑动*窗口*（window）。把窗口的左上角放在 $(i, j)$，将所覆盖的输入图像块（patch）与 $\mathbf{K}$ 逐元素（elementwise）相乘，再把乘积加起来，就得到 $(i, j)$ 处的输出条目：

$$[\mathbf{Y}]_{i, j} = \sum_{a=0}^{k_\textrm{h}-1} \sum_{b=0}^{k_\textrm{w}-1} [\mathbf{K}]_{a, b}\, [\mathbf{X}]_{i+a, j+b}.$$
:eqlabel:`eq_corr2d`

这就是 $\mathbf{X}$ 与 $\mathbf{K}$ 的*二维互相关*，写成 $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$，用的是与代码一致的、从零开始的下标（zero-based index）。:numref:`sec_why-conv` 把偏移（offset）对称地取在 $-\Delta$ 到 $\Delta$ 之间；把锚点（anchor）放在左上角，只相差 $\Delta$ 的一个固定平移，同时还能自然处理没有中心像素的偶数尺寸卷积核，例如 $2 \times 2$ 的卷积核，或我们这个 $1 \times 2$ 的边缘检测器。

![二维互相关。阴影部分是第一个输出元素，以及计算它时用到的输入元素和卷积核元素：$0\times0+1\times1+3\times2+4\times3=19$。](../img/correlation.svg)
:label:`fig_correlation`

在 :numref:`fig_correlation` 中，我们让一个 $2 \times 2$ 的卷积核在 $3 \times 3$ 的输入上一次移动一个像素，从左到右、从上到下。窗口在四个位置都能整块放下，于是得到 $2 \times 2$ 的输出：

$$
\begin{aligned}
0\times0+1\times1+3\times2+4\times3 &= 19,\\
1\times0+2\times1+4\times2+5\times3 &= 25,\\
3\times0+4\times1+6\times2+7\times3 &= 37,\\
4\times0+5\times1+7\times2+8\times3 &= 43.
\end{aligned}
$$

注意，输出沿每一轴都会略微变小，因为卷积核必须完整地留在输入内部。把宽度为 $k$ 的窗口放进长度为 $n$ 的一段，剩下 $n - k + 1$ 个合法（valid）位置，所以输出形状是

$$(n_\textrm{h}-k_\textrm{h}+1) \times (n_\textrm{w}-k_\textrm{w}+1).$$

于是，$3 \times 3$ 的输入配上 $2 \times 2$ 的卷积核得到 $2 \times 2$，$6 \times 8$ 的图像配上 $1 \times 2$ 的卷积核得到 $6 \times 7$，$28 \times 28$ 的 Fashion-MNIST 图像配上 $5 \times 5$ 的卷积核得到 $24 \times 24$。每当我们希望保持空间维度（spatial dimension）时，就在输入四周补上一圈零，也就是*填充*（padding）。填充与步幅（stride）、空洞（dilation）一起，留到 :numref:`sec_padding` 再讨论。

### 实现（Implementation）

我们在 `corr2d` 中直接实现 :eqref:`eq_corr2d`，用一对循环遍历每一个输出坐标（coordinate）。

```{.python .input #conv-layer-the-cross-correlation-operation-1}
%%tab mxnet
def corr2d(X, K):  #@save
    """Compute 2D cross-correlation."""
    h, w = K.shape
    Y = d2l.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = d2l.reduce_sum((X[i: i + h, j: j + w] * K))
    return Y
```

```{.python .input #conv-layer-the-cross-correlation-operation-1}
%%tab pytorch
def corr2d(X, K):  #@save
    """Compute 2D cross-correlation."""
    h, w = K.shape
    Y = d2l.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y[i, j] = d2l.reduce_sum((X[i: i + h, j: j + w] * K))
    return Y
```

```{.python .input #conv-layer-the-cross-correlation-operation-1}
%%tab tensorflow
def corr2d(X, K):  #@save
    """Compute 2D cross-correlation."""
    h, w = K.shape
    # Build Y from its entries, so that gradients flow through it
    return tf.stack([
        tf.stack([tf.reduce_sum(X[i: i + h, j: j + w] * K)
                  for j in range(X.shape[1] - w + 1)])
        for i in range(X.shape[0] - h + 1)])
```

```{.python .input #conv-layer-the-cross-correlation-operation-1}
%%tab jax
def corr2d(X, K):  #@save
    """Compute 2D cross-correlation."""
    h, w = K.shape
    Y = jnp.zeros((X.shape[0] - h + 1, X.shape[1] - w + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            Y = Y.at[i, j].set((X[i:i + h, j:j + w] * K).sum())
    return Y
```

为了对照 :numref:`fig_correlation` 里的手算来检验 `corr2d`，我们构造 $3 \times 3$ 的输入张量（tensor）`X` 和 $2 \times 2$ 的卷积核 `K`，并计算 `corr2d(X, K)`。

```{.python .input #conv-layer-the-cross-correlation-operation-2}
X = d2l.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
K = d2l.tensor([[0.0, 1.0], [2.0, 3.0]])
corr2d(X, K)
```

输出与 :numref:`fig_correlation` 逐项一致（而且正如 :numref:`sec_why-conv` 所示，用翻转（flip）后的卷积核 $\mathbf{K}'$ 做严格的数学卷积，学到的是完全相同的那一族层，因此我们遵循深度学习（deep learning）的通行术语，把互相关称为“卷积”）。


## 卷积层（Convolutional Layers）

### 层（The Layer）

二维卷积层把输入与一个学到的卷积核做互相关，再加上一个标量（scalar）偏置（bias）。和 :numref:`chap_perceptrons` 中多层感知机（multilayer perceptron, MLP）的权重（weight）一样，我们把卷积核从 $\mathcal{N}(0, 0.01^2)$ 初始化（initialization），把偏置初始化为零。下面的 `Conv2D` 会把这两个参数（parameter）都注册（register）上，并在前向传播（forward pass）中调用 `corr2d`。卷积核高度为 $h$、宽度为 $w$ 的层，称为一个 $h \times w$ 卷积层。

```{.python .input #conv-layer-convolutional-layers}
%%tab mxnet
class Conv2D(nn.Block):
    def __init__(self, kernel_size):
        super().__init__()
        self.weight = gluon.Parameter('weight', shape=kernel_size,
                                      init=init.Normal(0.01))
        self.bias = gluon.Parameter('bias', shape=(1,), init=init.Zero())

    def forward(self, x):
        return corr2d(x, self.weight.data()) + self.bias.data()
```

```{.python .input #conv-layer-convolutional-layers}
%%tab pytorch
class Conv2D(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.weight = nn.Parameter(0.01 * torch.randn(kernel_size))
        self.bias = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return corr2d(x, self.weight) + self.bias
```

```{.python .input #conv-layer-convolutional-layers}
%%tab tensorflow
class Conv2D(tf.keras.layers.Layer):
    def __init__(self, kernel_size):
        super().__init__()
        self.weight = self.add_weight(
            name='w', shape=kernel_size,
            initializer=tf.keras.initializers.RandomNormal(stddev=0.01))
        self.bias = self.add_weight(name='b', shape=(1,), initializer='zeros')

    def call(self, inputs):
        return corr2d(inputs, self.weight) + self.bias
```

```{.python .input #conv-layer-convolutional-layers}
%%tab jax
class Conv2D(nnx.Module):
    def __init__(self, kernel_size, rngs=None):
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.weight = nnx.Param(
            nnx.initializers.normal(stddev=0.01)(rngs.params(), kernel_size))
        self.bias = nnx.Param(jnp.zeros(1))

    def __call__(self, x):
        return corr2d(x, self.weight) + self.bias
```

与全连接层（dense layer）不同，卷积层并不被锁在某个固定的输入分辨率（resolution）上，因为它的参数只依赖于卷积核的大小。完全相同的 $2 \times 2$ 层（参数一共 5 个）既能处理我们的 $3 \times 3$ 张量 `X`，也能处理一幅 $6 \times 8$ 的图像，返回的输出形状分别是 $2 \times 2$ 和 $5 \times 7$：

```{.python .input #conv-layer-the-layer-1}
%%tab mxnet
layer = Conv2D((2, 2))
layer.initialize()
layer(X).shape, layer(d2l.ones((6, 8))).shape
```

```{.python .input #conv-layer-the-layer-1}
%%tab pytorch, tensorflow, jax
layer = Conv2D((2, 2))
layer(X).shape, layer(d2l.ones((6, 8))).shape
```

### 边缘检测（Edge Detection）
:label:`subsec_edge_detection`

现在，把引言里的垂直边缘检测器用到一幅 $6 \times 8$ 的合成图像上。它中间四列是黑（`0`），外侧各列是白（`1`）。

```{.python .input #conv-layer-object-edge-detection-in-images-1}
%%tab mxnet, pytorch
X = d2l.ones((6, 8))
X[:, 2:6] = 0
X
```

```{.python .input #conv-layer-object-edge-detection-in-images-1}
%%tab tensorflow
X = tf.Variable(tf.ones((6, 8)))
X[:, 2:6].assign(tf.zeros(X[:, 2:6].shape))
X
```

```{.python .input #conv-layer-object-edge-detection-in-images-1}
%%tab jax
X = jnp.ones((6, 8))
X = X.at[:, 2:6].set(0)
X
```

我们定义 $1 \times 2$ 的卷积核

$$\mathbf{K} = \begin{bmatrix} 1 & -1 \end{bmatrix}.$$
:eqlabel:`eq_edge_kernel`

在每个位置 $(i, j)$，它计算水平方向的*有限差分*（finite difference）$[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$，也就是亮度（brightness）的水平导数（derivative）的一种离散近似（discrete approximation）（至多差一个正负号）。它在平坦区域里变为零，并在强度（intensity）发生跳跃的地方出现尖峰。

```{.python .input #conv-layer-object-edge-detection-in-images-2}
K = d2l.tensor([[1.0, -1.0]])
```

把 $6 \times 8$ 的条纹图像 `X` 与 $1 \times 2$ 的水平差分卷积核 `K` 做互相关，`corr2d(X, K)` 得到 $6 \times 7$ 的边缘图 `Y`：

```{.python .input #conv-layer-object-edge-detection-in-images-3}
Y = corr2d(X, K)
Y
```

果然，`Y` 在从白到黑的边界上为 `+1`，在从黑到白的边界上为 `-1`，其余地方都是 `0`。把完全相同的卷积核用到转置（transpose）后的图像上（垂直条纹变成水平条纹），得到的全是零：

```{.python .input #conv-layer-object-edge-detection-in-images-4}
corr2d(d2l.transpose(X), K)
```

显然，`[1, -1]` 严格地只对垂直边缘有响应。要检测水平边缘、对角线、角点（corner）或纹理（texture），就得用完全不同的卷积核。

### 学习卷积核（Learning a Kernel）
:label:`subsec_learning_kernel`

在确切知道想要的特征（feature）时，手工写下 `[1, -1]` 很容易；然而没有工程师能靠手工指定一个深层网络里成千上万的中间滤波器（filter）。梯度下降能否只从输入–输出对 `(X, Y)` 就把卷积核 `[1, -1]` 恢复出来？我们用各个框架（framework）内置的二维卷积层来检验（省去偏置，权重从 $\mathcal{N}(0, 0.01^2)$ 初始化），以学习率（learning rate）$0.03$ 做 10 次梯度步，把全部 42 个输出条目上的平方误差（squared error）求和之后再最小化。内置层期望的是包含批量（batch）轴和通道轴的四维张量（:numref:`sec_channels`），所以我们把 `X` 和 `Y` 重塑成相应的形状。

```{.python .input #conv-layer-learning-a-kernel-1}
%%tab mxnet
conv2d = nn.Conv2D(1, kernel_size=(1, 2), use_bias=False,
                   weight_initializer=init.Normal(0.01))
conv2d.initialize()
# Layers take (example, channel, height, width): one example, one channel
X = X.reshape(1, 1, 6, 8)
Y = Y.reshape(1, 1, 6, 7)
lr = 3e-2  # Learning rate

for i in range(10):
    with autograd.record():
        l = ((conv2d(X) - Y) ** 2).sum()
    l.backward()
    conv2d.weight.data()[:] -= lr * conv2d.weight.grad()
    if i % 3 == 0:
        print(f'step {i}, loss {float(l):.3f}')
```

```{.python .input #conv-layer-learning-a-kernel-1}
%%tab pytorch
conv2d = nn.Conv2d(1, 1, kernel_size=(1, 2), bias=False)
nn.init.normal_(conv2d.weight, std=0.01)
# Layers take (example, channel, height, width): one example, one channel
X = X.reshape((1, 1, 6, 8))
Y = Y.reshape((1, 1, 6, 7))
lr = 3e-2  # Learning rate

for i in range(10):
    l = ((conv2d(X) - Y) ** 2).sum()
    conv2d.zero_grad()
    l.backward()
    with torch.no_grad():
        conv2d.weight -= lr * conv2d.weight.grad
    if i % 3 == 0:
        print(f'step {i}, loss {l:.3f}')
```

```{.python .input #conv-layer-learning-a-kernel-1}
%%tab tensorflow
conv2d = tf.keras.layers.Conv2D(
    1, (1, 2), use_bias=False,
    kernel_initializer=tf.keras.initializers.RandomNormal(stddev=0.01))
# Layers take (example, height, width, channel): one example, one channel
X = tf.reshape(X, (1, 6, 8, 1))
Y = tf.reshape(Y, (1, 6, 7, 1))
lr = 3e-2  # Learning rate

for i in range(10):
    with tf.GradientTape() as tape:
        l = tf.reduce_sum((conv2d(X) - Y) ** 2)
    conv2d.kernel.assign_sub(lr * tape.gradient(l, conv2d.kernel))
    if i % 3 == 0:
        print(f'step {i}, loss {l:.3f}')
```

```{.python .input #conv-layer-learning-a-kernel-1}
%%tab jax
# padding='VALID' evaluates only where the window fits, as corr2d does
conv2d = nnx.Conv(1, 1, kernel_size=(1, 2), use_bias=False, padding='VALID',
                  kernel_init=nnx.initializers.normal(stddev=0.01),
                  rngs=nnx.Rngs(d2l.get_key()))
# Layers take (example, height, width, channel): one example, one channel
X = X.reshape((1, 6, 8, 1))
Y = Y.reshape((1, 6, 7, 1))
lr = 3e-2  # Learning rate

def loss(model, X, Y):
    return ((model(X) - Y) ** 2).sum()

for i in range(10):
    l, grads = nnx.value_and_grad(loss)(conv2d, X, Y)
    conv2d.kernel[...] -= lr * grads.kernel[...]
    if i % 3 == 0:
        print(f'step {i}, loss {l:.3f}')
```

一开始损失（loss）在 12 附近（接近零的随机卷积核把全部 12 个 $\pm 1$ 的边缘像素都大约差了 1），而仅仅九步之内就降到 0.01 以下。检查学到的卷积核，就能确认它找到了什么：

```{.python .input #conv-layer-learning-a-kernel-2}
%%tab mxnet
d2l.reshape(conv2d.weight.data(), (1, 2))
```

```{.python .input #conv-layer-learning-a-kernel-2}
%%tab pytorch
d2l.reshape(conv2d.weight.data, (1, 2))
```

```{.python .input #conv-layer-learning-a-kernel-2}
%%tab tensorflow
d2l.reshape(conv2d.kernel, (1, 2))
```

```{.python .input #conv-layer-learning-a-kernel-2}
%%tab jax
conv2d.kernel[...].reshape((1, 2))
```

两个条目都落在与 `[1, -1]` 大约相差 0.02 的范围之内。这个循环对边缘一无所知：只要有损失信号，梯度下降就自己发现了这个滤波器。这里我们用 `Y` 直接监督（supervision）这单独的一层；在深层卷积神经网络（convolutional neural network, CNN）里，反向传播（backpropagation）只凭最终的任务损失，就能端到端（end-to-end）地学出每一层的卷积核。


## 卷积作为矩阵乘法（Convolution as Matrix Multiplication）
:label:`subsec_conv_matmul`

`corr2d` 里的嵌套循环把数学写得很透明，但在 Python 里一次只算一个输出像素，对真实的工作负载（workload）来说就太慢了。一个经典的办法，而且至今仍是各个库会从中挑选的算法（algorithm）之一，是把互相关改写成一次大型的矩阵乘法，而这正是图形处理器（graphics processing unit, GPU）能以峰值速度执行的运算。注意，:numref:`fig_correlation` 中的每一个输出条目，都只是展平（flatten）后、含 $k_\textrm{h} k_\textrm{w}$ 个元素的卷积核，与对应的展平输入窗口的点积（dot product）。把全部 $(n_\textrm{h}-k_\textrm{h}+1)(n_\textrm{w}-k_\textrm{w}+1)$ 个窗口抽出来并按行堆叠，就得到一个图像块矩阵；它乘以展平的卷积核，一次就算完整个互相关。这种标准的布局变换称为*图像展开成矩阵*（im2col），字面是“image to columns”（图像到列），这里则排成行。:numref:`fig_conv_im2col` 在 :numref:`fig_correlation` 的例子上把它做了出来。

![把 :numref:`fig_correlation` 的互相关写成一次矩阵乘积。输入的四个 $2 \times 2$ 窗口各自变成图像块矩阵的一行，再乘以展平的卷积核，就得到展平的输出。阴影单元格从第一个窗口追到它所在的那一行，再追到输出 19。中心像素 4 落在全部四个窗口里，因此每一行都有它。](../img/conv-im2col.svg)
:label:`fig_conv_im2col`

代价是额外的工作区内存，因为每个内部像素都会被复制进至多 $k_\textrm{h} k_\textrm{w}$ 个图像块。下面我们在 :numref:`fig_correlation` 上验证，这一次矩阵乘法与 `corr2d` 完全一致：

```{.python .input #conv-layer-convolution-as-matrix-multiplication-1}
X = d2l.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
K = d2l.tensor([[0.0, 1.0], [2.0, 3.0]])
h, w = K.shape
h_o, w_o = X.shape[0] - h + 1, X.shape[1] - w + 1
patches = d2l.stack([d2l.reshape(X[i:i + h, j:j + w], (-1,))
                     for i in range(h_o) for j in range(w_o)])
Y_mat = d2l.reshape(d2l.matmul(patches, d2l.reshape(K, (-1, 1))), (h_o, w_o))
Y_mat, d2l.reduce_sum(d2l.abs(Y_mat - corr2d(X, K)))
```

差异恒为零：一次矩阵乘积分毫不差地复现了 `corr2d`。

等价地，我们也可以不展开输入，而把*卷积核*展开成一个稀疏（sparse）带状矩阵（banded matrix）$\mathbf{W}$，去乘展平后的图像——这正是 :numref:`fig_why_conv_weight_sharing` 中图 (c) 的二维对应，那里每一行都重复着同样那几个卷积核权重。把卷积看成一个有结构的全连接层，就又绕回到 :numref:`sec_why-conv` 的推导（练习会把 $\mathbf{W}$ 显式构造出来）。

## 特征图与感受野（Feature Maps and Receptive Fields）

单个卷积层只能看到一块与卷积核一样大的区域，而要认出整个物体，就必须在宽得多的范围上把上下文（context）整合起来。回忆 :numref:`subsec_why-conv-channels`：卷积层的输出称为*特征图*（feature map）（就像我们的垂直边缘图 `Y`）。对特征图中的任意元素 $x$，它的*感受野*是输入图像（或更早的一层）里、在前向传播期间其取值能够影响 $x$ 的那一块区域——这个术语借自 :numref:`field_visual` 中的神经生理学（neurophysiology）。

### 堆叠的层（Stacked Layers）

在 :numref:`fig_correlation` 中，带阴影的输出 `19` 的感受野是 $2 \times 2$，覆盖 $\mathbf{X}$ 左上角的四个像素。现在在 $2 \times 2$ 的输出 $\mathbf{Y}$ 上再堆叠*第二个* $2 \times 2$ 卷积层，得到一个标量 $z$：$z$ 依赖于 $\mathbf{Y}$ 的全部四个元素，而这四个元素合在一起又依赖于 $\mathbf{X}$ 的全部九个元素。这些层叠上去之后，感受野就随着深度（depth）平稳变大。

它增长得有多快？每一个 $k \times k$ 卷积层，都比它输入中的单个元素再向外多覆盖 $k - 1$ 个像素，因此把核大小为 $k_1, \ldots, k_L$ 的 $L$ 层堆起来，感受野的边长是

$$r = 1 + \sum_{i=1}^{L} (k_i - 1).$$

连续 $L$ 个 $3 \times 3$ 层堆在一起时，每一层增加 2 个像素，覆盖的输入是 $(2L + 1) \times (2L + 1)$：两层之后是 $5 \times 5$，三层之后是 $7 \times 7$（:numref:`fig_conv_receptive_field`）。这种线性增长其实是一件好事，不必为此去追求很大的卷积核：三个堆叠的 $3 \times 3$ 层，用少得多的参数就能达到与单个 $7 \times 7$ 层相同的 $7 \times 7$ 感受野（每对通道是 $3 \times 9 = 27$ 个权重，而 $7 \times 7$ 是 49 个），同时夹进三次非线性（nonlinearity），而不是一次。

![经过三个核大小为 3 的一维层之后，一个单元的感受野。阴影单元格是顶端单元所依赖的单元，连线把它们各自连到自己的输入。每一层把感受野加宽 2，直到 7 个输入。](../img/conv-receptive-field.svg)
:label:`fig_conv_receptive_field`

### 有效感受野（Effective Receptive Fields）

要记住，$r$ 度量的是*理论感受野*（theoretical receptive field），也就是每一个与某个输出单元之间存在*任意*一条路径的输入像素；它并不说明每个像素实际贡献的强弱。直接测量输入梯度，:citet:`Luo.Li.Urtasun.ea.2016` 表明，*有效*感受野大致呈高斯（Gaussian）钟形，从中心向外急剧衰减，未经训练（training）的网络和训练之后的网络都是如此。深层的单元在理论上可以看见图像中很远的地方，但它们的敏感度（sensitivity）高度集中在中心附近。

数一数路径，就能解释这个钟形。位于感受野边缘的输入，只沿着唯一一条连接链到达输出单元；中心的输入则可以在中间各层里走许多条路。:numref:`fig_conv_rf_paths` 对 :numref:`fig_conv_receptive_field` 里的那一叠层做了计数：中心输入通向顶端单元的路径有七条，每个边缘输入有一条。如果所有权重的量级都差不多，一个输入的影响就随着它的路径条数增长。

![从每个单元到 :numref:`fig_conv_receptive_field` 顶端单元的路径条数（三个核大小为 3 的一维层）。每个计数等于该单元格所馈入的那些单元的计数之和。颜色较深的单元格比同一层的其他单元格有更多路径，柱形则重复输入行的计数：1、3、6、7、6、3、1。](../img/conv-rf-paths.svg)
:label:`fig_conv_rf_paths`

我们这个基本的层还留下两个实际的缺口：每一次不加填充的卷积都会缩小空间维度，同时边界上的像素被用到的次数更少；单个卷积核也只能检测一种模式（pattern）。空间尺寸和边界放在 :numref:`sec_padding` 里处理，多通道特征图放在 :numref:`sec_channels` 里处理。

## 小结

卷积层用学到的卷积核做二维互相关，并加上一个标量偏置，让卷积核在输入的每一个合法窗口上滑动。一个简单的 $1 \times 2$ 有限差分卷积核 `[1, -1]` 能检测图像中任意位置的垂直边缘，梯度下降只凭输入–输出数据就能恢复出这些确切的权重，正如深层 CNN 会端到端地学出滤波器的整个层次。数学上的卷积会把卷积核翻转；一旦卷积核是学出来的，这就没有区别。卷积可以按一次矩阵乘法来求值，即 im2col，而堆叠 $L$ 个卷积层会使每个单元的感受野按每层 $k_i - 1$ 线性变宽。

## 练习

1. [code] **手工设计的卷积核。** 手工设计几个卷积核。
    1. 给定方向向量（directional vector）$\mathbf{v} = (v_1, v_2)$，推导一个边缘检测卷积核，使它检测与 $\mathbf{v}$ 正交（orthogonal）的边缘，也就是方向为 $(v_2, -v_1)$ 的边缘。
    1. 推导二阶导数的一个有限差分算子（operator）。图像里的哪些结构对它响应最强？
    1. 要得到 $d$ 阶导数，卷积核的最小尺寸是多少？
    1. 你会怎样设计一个模糊核（blur kernel）？为什么可能会想用这样的核？
    1. 载入一张照片，转换成单个通道，并下采样（downsampling）到大约 $100 \times 100$ 像素（`corr2d` 在 Python 里是循环）。施加边缘检测器、模糊核，以及名为“两倍单位（identity）减去模糊”的锐化核（sharpening kernel），并把每个结果与原图并排显示。一张照片的边缘图能显示出什么，是那条黑带的边缘图所不能显示的？

    *改编自 Stanford CS231n，
    [作业 2](https://cs231n.github.io/assignments2024/assignment2/)，
    ConvolutionalNetworks 笔记本。*

2. [code] **卷积作为带状矩阵。** :numref:`subsec_conv_matmul` 的图像块矩阵展开的是输入。相反的构造展开的是卷积核。设 $\mathbf{X}$ 为 $4 \times 4$ 的输入，$\mathbf{K}$ 为 $3 \times 3$ 的卷积核，$\textrm{vec}(\cdot)$ 为按行展平。
    1. 构造 $4 \times 16$ 的矩阵 $\mathbf{W}$，使 $\mathbf{W}\,\textrm{vec}(\mathbf{X}) = \textrm{vec}(\mathbf{Y})$，其中 $\mathbf{Y}$ 是 $\mathbf{X}$ 与 $\mathbf{K}$ 的互相关。每一行有多少个非零条目，$\mathbf{W}$ 里出现多少个不同的值？
    1. 用代码从 `K` 构造 $\mathbf{W}$，并确认这个乘积能复现 `corr2d(X, K)`。
    1. 对 $n \times n$ 的输入和 $k \times k$ 的卷积核，分别计算：把 $\mathbf{W}$ 存成稠密（dense）数组时的条目数、$\mathbf{W}$ 的非零条目数，以及图像块矩阵的条目数。每个数如何随 $n$ 增长？
    1. 保持 $\mathbf{W}$ 的稀疏模式（sparsity pattern），但让每一行拥有自己的 $k^2$ 个值。得到的是一个局部连接层（locally connected layer）：也就是 :numref:`sec_why-conv` 里的四阶张量（fourth-order tensor）$\mathsf{V}$，它出现在 $[\mathbf{H}]_{i,j} = [\mathbf{U}]_{i,j} + \sum_{a,b} [\mathsf{V}]_{i,j,a,b}[\mathbf{X}]_{i+a,j+b}$ 中，并且在平移等变性把权重绑在一起之前，偏移 $(a, b)$ 被限制在一个 $k \times k$ 的窗口里。对 $n \times n$ 的输入，分别计算这一层的参数个数、输入与输出形状相同的全连接层的参数个数，以及该卷积的参数个数。

    *改编自 CMU 11-785，
    [作业 2 第 1 部分](https://deeplearning.cs.cmu.edu/S21/index.html)。*

3. [code] **有效感受野。** ● 本节的理论感受野 $r$ 划定哪些输入*可以*影响一个输出；有效感受野度量它们实际上影响了多少 :cite:`Luo.Li.Urtasun.ea.2016`。用 :numref:`subsec_learning_kernel` 的内置层，在 $32 \times 32$ 的输入上堆叠 $L$ 个单通道的 $3 \times 3$ 卷积层，不加填充、不加偏置、也不加非线性。每个卷积核条目都独立地从标准正态分布（standard normal distribution）抽取。
    1. 对 $L = 3$ 和卷积核的一次抽取，从最后一层靠近中心的一个输出单元，把单位梯度反向传播到输入，并画出输入梯度的幅度（magnitude）。把它的支撑（support）与 $7 \times 7$ 的理论感受野相比较，并说明幅度在何处最大。
    1. 对 $L = 3$ 和 $L = 10$，在卷积核的 500 次抽取上，把输入梯度的平方取平均。将每张平均图按行求和，再把得到的列剖面（column profile）归一化（normalization），使其总和为 1。该剖面的标准差（standard deviation）与理论边长 $2L + 1$ 之比如何随深度变化？
    1. :numref:`fig_conv_rf_paths` 给出的是 $L = 3$ 时一维情形的路径计数。证明对一般的 $L$，按行求和之后，输入梯度平方的期望正比于向量 $(1, 1, 1)$ 的 $L$ 重卷积。推导归一化剖面的标准差如何随 $L$ 增长。

4. [code] **卷积的反向传播。** ● 设 $\mathbf{Y}$ 是输入 $\mathbf{X}$ 与卷积核 $\mathbf{K}$ 的单通道互相关，由 `corr2d` 算出，并设 $\ell$ 是一个标量损失，它只通过 $\mathbf{Y}$ 依赖于 $\mathbf{X}$ 和 $\mathbf{K}$。
    1. 仿照 :numref:`sec_backprop` 的反向传播方程，用 $\partial \ell/\partial \mathbf{Y}$ 把 $\partial \ell/\partial \mathbf{K}$ 和 $\partial \ell/\partial \mathbf{X}$ 推导出来。
    1. 对损失 $\ell = \sum_{i,j} G_{ij} Y_{ij}$ 实现你关于 $\partial \ell/\partial \mathbf{K}$ 的表达式，不要使用自动微分（automatic differentiation）。其中 $\mathbf{G}$ 是形状与 $\mathbf{Y}$ 相同的固定随机矩阵。在一个较小的随机 `X` 和 `K` 上，把它与步长为 $10^{-2}$ 的中心有限差分（centered finite difference）梯度比较，并报告最大的相对误差（relative error）。
    1. 把你的 $\partial \ell/\partial \mathbf{K}$ 表达式，与 :numref:`subsec_learning_kernel` 的实验里自动微分算出的卷积核梯度相对照。

    *改编自 Michael Nielsen，
    [神经网络与深度学习](http://neuralnetworksanddeeplearning.com/chap6.html)，
    第 6 章，以及 Stanford CS231n，
    [作业 2](https://cs231n.github.io/assignments2024/assignment2/)，
    ConvolutionalNetworks 笔记本。*

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/65)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/66)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/271)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17996)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §6.2]{.kicker}

图像上的卷积<br>**二维互相关 · 边缘检测 · 学到的卷积核 · im2col · 感受野**
:::
:::

::: {.slide title="检测图像各处的局部边缘（Detecting Local Edges Across an Image）"}
[动机与核心图景]{.kicker}

::: {.cols .vc}
::: {.col}
- **合成的 $6 \times 8$ 测试图像：** 白色的外侧各列（`1`）包围着一条 4 列宽的黑色垂直带（`0`）。
- **水平有限差分：** 让 $\mathbf{K} = [1, -1]$ 扫过，计算 $[\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$，在从白到黑的边缘处为 `+1`，在从黑到白的边缘处为 `-1`。
- **学习与手工设计：** 深层 CNN 经由梯度下降，自动发现成千上万个这样的卷积核。
:::

::: {.col .fig .big}
@fig:ch06-cnn-vertical-edge-motiv
:::
:::
:::

::: {.slide title="二维互相关运算（The 2D Cross-Correlation Operation）"}
[滑动窗口点积]{.kicker}

给定一个 $n_\textrm{h} \times n_\textrm{w}$ 的输入矩阵 $\mathbf{X}$ 和一个 $k_\textrm{h} \times k_\textrm{w}$ 的卷积核 $\mathbf{K}$，二维互相关 $\mathbf{Y} = \mathbf{X} \star \mathbf{K}$ 把窗口的左上角放在 $(i, j)$，再把逐元素的乘积求和：

::: {.cols .vc}
::: {.col}
$$[\mathbf{Y}]_{i, j} = \sum_{a=0}^{k_\textrm{h}-1} \sum_{b=0}^{k_\textrm{w}-1} [\mathbf{K}]_{a, b}\, [\mathbf{X}]_{i+a, j+b}$$

- **左上角锚点：** 从零开始的下标 $a, b \ge 0$ 与代码里的数组索引一致，也能干净地处理偶数尺寸的卷积核（例如 $2 \times 2$ 或 $1 \times 2$）。
- **阴影中的左上输出 $(0,0)$：**
  $0\cdot 0 + 1\cdot 1 + 3\cdot 2 + 4\cdot 3 = 19$。
:::

::: {.col .fig}
![](../img/correlation.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="合法窗口位置与输出的空间形状（Valid Window Positions and Output Spatial Shape）"}
[不加填充的卷积为何缩小网格]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{Output shape} = (n_\textrm{h} - k_\textrm{h} + 1) \times (n_\textrm{w} - k_\textrm{w} + 1)$$

- **合法的窗口位置：** 一个 $k_\textrm{h} \times k_\textrm{w}$ 的窗口在 $n_\textrm{h} \times n_\textrm{w}$ 的网格里，沿每个轴有 $n - k + 1$ 个放得进去的位置。
- **形状的例子：** $3 \times 3 \star 2 \times 2 \to 2 \times 2$（$19, 25, 37, 43$）；$28 \times 28 \star 5 \times 5 \to 24 \times 24$。
:::

::: {.col .fig}
@fig:ch06-cnn-valid-window-shrinkage
:::
:::
:::

::: {.slide title="用代码实现二维互相关（Implementing 2D Cross-Correlation in Code）"}
[直接的嵌套循环实现]{.kicker}

函数 `corr2d` 分配形状为 $(n_\textrm{h} - k_\textrm{h} + 1) \times (n_\textrm{w} - k_\textrm{w} + 1)$ 的输出张量，并把每个条目算成 `X[i:i+h, j:j+w] * K` 之和：

@conv-layer-the-cross-correlation-operation-1

::: {.d2l-note}
每一次迭代都从 `X` 切出一块 $k_\textrm{h} \times k_\textrm{w}$ 的子窗口，与 `K` 逐元素相乘，再通过 `sum` 归约（reduce）。
:::
:::

::: {.slide title="核验 corr2d 与翻转卷积核的等价性（Verifying corr2d and the Flipped-Kernel Equivalence）"}
[互相关与数学卷积]{.kicker}

::: {.cols .vc}
::: {.col}
@conv-layer-the-cross-correlation-operation-2

- **旋转 $180^\circ$ 后的卷积核 $\mathbf{K}'$：** 与 $\mathbf{K}$ 做互相关，等于与 $[\mathbf{K}']_{a,b} = [\mathbf{K}]_{-a,-b}$ 做卷积。
- **可学习的函数类相同：** 各框架计算的是互相关，却称之为卷积。
:::

::: {.col .fig}
@fig:ch06-cnn-flipped-kernel-equiv
:::
:::
:::

::: {.slide title="构造一个二维卷积层模块（Building a 2D Convolutional Layer Module）"}
[可学习的卷积核权重加标量偏置]{.kicker}

卷积层用一个可学习的 $k_\textrm{h} \times k_\textrm{w}$ 权重参数（从 $\mathcal{N}(0, 0.01^2)$ 初始化）和一个标量偏置（初始化为 $0$）把 `corr2d` 包起来：

@conv-layer-convolutional-layers
:::

::: {.slide title="卷积层与分辨率无关（Resolution Independence of Convolutional Layers）"}
[参数固定，输入尺寸任意]{.kicker}

::: {.cols .vc}
::: {.col}
@conv-layer-the-layer-1

- **与 $H \times W$ 解耦（decoupling）：** 完全相同的 5 个参数（$2 \times 2$ 卷积核加 1 个偏置）可以处理 $3 \times 3$、$6 \times 8$，乃至百万像素（megapixel）的输入，而不必重排权重。
:::

::: {.col .fig}
@fig:ch06-cnn-resolution-independence
:::
:::
:::

::: {.slide title="构造一幅合成的垂直边缘图像（Constructing a Synthetic Vertical-Edge Image）"}
[一幅 6×8 的二值测试图]{.kicker}

我们构造这幅二值（binary）的 $6 \times 8$ 测试图像 `X`，左右两侧为 1，中间四列为 0（`X[:, 2:6] = 0`）：

@conv-layer-object-edge-detection-in-images-1

- **分段常数（piecewise-constant）的列：** 强度在第 $0\text{--}1$ 列、$2\text{--}5$ 列和 $6\text{--}7$ 列内为常数（`1` 或 `0`），只在第 $1 \to 2$ 列与第 $5 \to 6$ 列之间跳跃。
:::

::: {.slide title="施加水平有限差分卷积核（Applying the Horizontal Finite-Difference Kernel）"}
[用 K = [1, -1] 检测垂直边缘]{.kicker}

把 `X` 与 $1 \times 2$ 的卷积核 $\mathbf{K} = \begin{bmatrix} 1 & -1 \end{bmatrix}$ 做互相关，就在每一对水平相邻像素上算出 $[\mathbf{Y}]_{i,j} = [\mathbf{X}]_{i,j} - [\mathbf{X}]_{i,j+1}$：

@conv-layer-object-edge-detection-in-images-2

@conv-layer-object-edge-detection-in-images-3

- **带符号（signed）的边缘图：** 下标为 1 的列响应为 `+1`（从白到黑），下标为 5 的列响应为 `-1`（从黑到白），所有内部的常数列都算出 `0`。
:::

::: {.slide title="边缘卷积核的朝向选择性（Orientation Selectivity of Edge Kernels）"}
[一个卷积核为何不能检测所有朝向]{.kicker}

::: {.cols .vc}
::: {.col}
@conv-layer-object-edge-detection-in-images-4

- **看不见水平边缘：** 把 `X` 转置（`X.T`）之后，水平方向上的相邻像素变得相同，于是 $[1, -1]$ 的输出全是零。
- **滤波器组（filter bank）（§{sec_channels}）：** 视觉层会学出平行的通道，分别对应水平、垂直和对角朝向。
:::

::: {.col .fig}
@fig:ch06-cnn-orientation-selectivity
:::
:::
:::

::: {.slide title="用梯度下降学习边缘检测器（Learning an Edge Detector via Gradient Descent）"}
[在 (X, Y) 上监督内置卷积层]{.kicker}

::: {.cols .vc}
::: {.col}
@conv-layer-learning-a-kernel-1
:::

::: {.col .fig .narrow}
@fig:ch06-cnn-learning-edge-loop

- **框架的四维张量：** 把 `X` 和 `Y` 重塑成四维张量，即一个样本（example）、一个通道，并以 $\eta = 0.03$ 最小化 $\mathcal{L} = \|\hat{\mathbf{Y}} - \mathbf{Y}\|_2^2$。
:::

:::
:::

::: {.slide title="查看学到的卷积核权重（Inspecting the Learned Kernel Weights）"}
[初始损失为何是 12，以及卷积核如何收敛到 [1, -1]]{.kicker}

::: {.cols .vc}
::: {.col}
@conv-layer-learning-a-kernel-2

- **损失为何从 $12.0$ 开始：** 接近零的权重预测 $\hat{Y} \approx 0$，于是漏掉 `Y` 里十二个 $\pm 1$ 的边缘像素（$12 \times 1^2 = 12$）。
- **10 步内收敛：** 梯度下降从数据中自动恢复出 $[0.99, -0.99]$。
:::

::: {.col .fig}
@fig:ch06-cnn-kernel-gd-convergence
:::
:::
:::

::: {.slide title="快速执行：把卷积写成矩阵乘法（Fast Execution: Convolution via Matrix Multiplication）"}
[im2col 变换]{.kicker}

::: {.cols .vc}
::: {.col}
@conv-layer-convolution-as-matrix-multiplication-1

- **一次稠密的通用矩阵乘法（general matrix multiply, GEMM）：** 把每个 $k_\textrm{h} \times k_\textrm{w}$ 窗口展平成 `patches` $\in \mathbb{R}^{(h_\textrm{o} w_\textrm{o}) \times (k_\textrm{h} k_\textrm{w})}$ 的一行，再乘以 $\textrm{vec}(\mathbf{K})$。
:::

::: {.col .fig}
@fig:ch06-cnn-im2col-gemm

- **取舍：** 以 $k_\textrm{h} k_\textrm{w}\times$ 的图像块工作区复制为代价，换取 GPU 张量核心（Tensor Core）的峰值速度。
:::
:::
:::

::: {.slide title="对偶视角：把卷积核展开成带状矩阵（Dual View: Unrolling the Kernel into a Banded Matrix）"}
[托普利茨权重矩阵乘法]{.kicker}

不必把输入图像展开成一份份重复的图像块，也可以把*卷积核*展开成稀疏带状矩阵 $\mathbf{W}$，也就是托普利茨（Toeplitz）矩阵，去乘展平的输入向量 $\textrm{vec}(\mathbf{X})$：

![](../img/why-conv-weight-sharing.svg){.nostretch width=46% fig-align="center"}

- **矩阵–向量形式：** $\textrm{vec}(\mathbf{Y}) = \mathbf{W}\,\textrm{vec}(\mathbf{X})$，其中 $\mathbf{W}$ 有 $(n_\textrm{h}-k_\textrm{h}+1)(n_\textrm{w}-k_\textrm{w}+1)$ 行、$n_\textrm{h} n_\textrm{w}$ 列。
- **与 §{sec_why-conv} 及反向传播的联系：** $\mathbf{W}$ 的每一行都放着相同的 $k_\textrm{h} k_\textrm{w}$ 个卷积核条目，只是沿各列错开（图 (c)），因此对 $\mathbf{X}$ 的反向传播就是乘以 $\mathbf{W}^\top$（转置卷积（transposed convolution））。
:::

::: {.slide title="跨深度的特征图与感受野（Feature Maps and Receptive Fields Across Depth）"}
[堆叠层中感受野的线性增长]{.kicker}

一个单元的**感受野**，是原始输入图像中能够在前向传播期间影响该单元激活值（activation）的那些像素所在的区域：

::: {.cols .vc}
::: {.col}
- **单层（$L=1$）：** 一个 $k_1 \times k_1$ 的卷积核看到一块 $k_1 \times k_1$ 的输入区域。
- **堆叠 $L$ 个步幅为 1 的层：** 核大小为 $k_i$ 的第 $i$ 层，沿每一轴都比第 $i-1$ 层的单个元素再向外伸出 $k_i - 1$ 个像素：
  $$r = 1 + \sum_{i=1}^{L} (k_i - 1)$$
- **$L$ 个堆叠的 $3 \times 3$ 层：** 每一层增加 $3 - 1 = 2$ 个像素，边长为 $r = 2L + 1$（$3 \to 5 \to 7$）。
:::

::: {.col .fig}
![](../img/conv-receptive-field.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="为何多层 3×3 卷积核胜过一个大卷积核（Why Deep Stacks of 3×3 Kernels Beat One Large Kernel）"}
[参数效率与非线性表达能力]{.kicker}

::: {.cols .vc}
::: {.col}
- **对齐的 $7 \times 7$ 感受野：** 三个堆叠的 $3 \times 3$ 层（$r = 1 + 2 + 2 + 2 = 7$）看到的 $7 \times 7$ 区域，与一个 $7 \times 7$ 层完全相同。
- **参数少 45%：** 在 $c$ 个通道上，权重是 $3 \times 9 c^2 = 27 c^2$，而不是 $49 c^2$。
- **更丰富的表达能力：** 复合起来的是 **3 次非线性激活**，而不是 1 次（§{sec_blocks} 中 VGG 的核心设计准则）。
:::

::: {.col .fig .big}
@fig:ch06-cnn-stacked-3x3-vs-7x7
:::
:::
:::

::: {.slide title="理论感受野与有效感受野（Theoretical vs. Effective Receptive Fields）"}
[敏感度离开中心后的高斯衰减]{.kicker}

::: {.cols .vc}
::: {.col}
- **理论感受野（$r = 2L+1$）：** 所有与输出单元之间*至少有一条*路径的像素的包围盒（bounding box）。
- **中心极限定理（Central Limit Theorem）：** 中心像素经由指数级那么多的路径相连，角落像素则只经由 **1 条路径**。
- **有效感受野（Luo et al., 2016）：** 输入梯度的幅度 $\partial y / \partial \mathbf{X}$ 按高斯钟形衰减，标准差 $\sigma \propto \sqrt{L}$。
:::

::: {.col .fig .big}
@fig:ch06-cnn-effective-rf-gaussian
:::
:::
:::

::: {.slide title="概念检查：互相关与感受野（Concept Check: Cross-Correlation & Receptive Fields）"}
[概念检查]{.kicker}

检验你对输出形状、`im2col` 以及感受野计算的理解：

1. **im2col 的矩阵维度：** 你通过 `im2col` 把一个不加填充的 $3 \times 3$ 单通道卷积核用到一幅 $10 \times 10$ 的图像上。输出的空间形状是什么？`patches` 矩阵和展平后的卷积核向量，确切维度又是什么？
2. **要多深才能覆盖 Fashion-MNIST：** 步幅为 1 时，需要堆叠多少个 $3 \times 3$ 层，单个单元的理论感受野才能覆盖整幅 $28 \times 28$ 的图像？换成 $5 \times 5$ 的层，又要多少个？
3. **边缘损失随边界移动：** 在我们这个 $6 \times 8$ 的垂直边缘学习实验里，损失为什么从 $\approx 12$ 开始？如果黑带一直延伸到右边缘（`X[:, 2:8] = 0`），初始损失会是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**
(1) 输出形状是 $(10-3+1) \times (10-3+1) = 8 \times 8$（$64$ 个输出）。`patches` 矩阵的形状是 $(64, 9)$，去乘 $(9, 1)$ 的卷积核向量。
(2) 对 $3 \times 3$：$2L + 1 \ge 28 \implies L = 14$ 层。对 $5 \times 5$：$4L + 1 \ge 28 \implies L = 7$ 层。
(3) 6 行中的每一行有两条 $\pm 1$ 的边缘（$6 \times 2 \times 1^2 = 12$）。把黑带延伸到右边界，会去掉右侧那条从黑到白的边缘，每行只留下一条边缘，初始损失减半到 $\approx 6$。
:::
:::

::: {.slide title="小结与要点（Summary & Key Takeaways）"}
[本节综合]{.kicker}

::: {.cols .vc}
::: {.col}
- **二维互相关与边缘学习：** 让 $\mathbf{K}$ 滑过合法窗口（$(n_\textrm{h}-k_\textrm{h}+1)\times(n_\textrm{w}-k_\textrm{w}+1)$）；梯度下降在 10 步内学出 $[1, -1]$。
- **im2col 的矩阵乘法：** 以 $k_\textrm{h} k_\textrm{w}\times$ 的图像块复制，换取 GPU 上 GEMM 的峰值吞吐（throughput）。
- **堆叠的感受野：** 对 $3 \times 3$ 的堆叠，$r = 1 + \sum (k_i - 1) = 2L+1$，敏感度在中心呈高斯形。
:::

::: {.col .fig .big}
@fig:ch06-cnn-conv-layer-summary
:::
:::
:::
