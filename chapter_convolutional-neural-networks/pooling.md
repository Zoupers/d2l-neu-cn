```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 池化（Pooling）
:label:`sec_pooling`

卷积层（convolutional layer）回答的是局部问题（一条边缘是否落在像素 $(i, j)$），分类器（classifier）则必须回答关于整幅图像的全局问题。从局部特征图（feature map）走到全局预测，既需要 :numref:`subsec_stride_rf` 里那种足够宽的空间范围（spatial reach），也要对微小的空间平移（spatial shift）保持稳健，从而使一个像素的相机抖动（jitter）不会改变预测。

*池化层*不增加可学习的参数（parameter），却同时服务于这两个目标：它在每个通道（channel）上独立地滑动一个窗口，并用*最大值*或*平均值*摘要每一个图像块（patch）。只要峰值响应（response）仍留在某个小块内部，该小块上的最大值就不变，因此局部池化（local pooling）对小幅平移提供*容忍（tolerance）*，而覆盖整张特征图的*全局池化（global pooling）*则把空间坐标塌缩成一个逐通道（channel-wise）向量。
```{.python .input #pooling}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #pooling}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #pooling}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #pooling}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #pooling-1}
%%tab tensorflow, jax
from functools import partial
```

## 最大池化与平均池化（Maximum Pooling and Average Pooling）

与卷积层一样，池化算子在输入上滑动一个固定形状（shape）的窗口（即*池化窗口（pooling window）*），并在每个位置算出一个标量（scalar）。不过与卷积（convolution）不同，池化层没有可学习的卷积核（kernel）权重（weight）：它对窗口内的元素做固定的确定性归约（reduction）。*最大池化*（简称 *max-pooling*）返回窗口中最大的那一项，*平均池化*则返回它们的算术平均（arithmetic mean）。

![窗口形状为 $2\times 2$ 的最大池化。阴影部分既是第一个输出元素，也是参与该输出计算的输入张量（tensor）元素：$\max(0, 1, 3, 4)=4$。](../img/pooling.svg)
:label:`fig_pooling`

在 :numref:`fig_pooling` 中，一个 $2\times2$ 的窗口以步幅（stride）1 在 $3\times3$ 的输入上滑动，从左到右、从上到下。窗口沿每个轴都能放进两个位置，因此输出的形状是 $2\times2$，各项分别是对应窗口的最大值：

$$
\begin{aligned}
\max(0, 1, 3, 4) &= 4,\\
\max(1, 2, 4, 5) &= 5,\\
\max(3, 4, 6, 7) &= 7,\\
\max(4, 5, 7, 8) &= 8.
\end{aligned}
$$

九个输入元素里有五个（0、1、2、3 和 6）从来不是任何一个窗口的最大值。把它们稍作扰动，输出完全不变，因为最大池化只取决于每个窗口里胜出的那个元素。同一套滑动窗口（sliding window）构造可以立刻推广到任意 $k_\textrm{h} \times k_\textrm{w}$ 的池化窗口。

下面在 `pool2d` 中实现二维池化的前向传播（forward propagation）。它的嵌套循环与 :numref:`sec_conv_layer` 里的 `corr2d` 相对应，只是把加权内积（weighted inner product）换成 `max` 或 `mean`。我们还加入了 `stride` 参数，以便接下来考察下采样（downsampling）。

```{.python .input #pooling-maximum-pooling-and-average-pooling-1}
%%tab mxnet, pytorch
def pool2d(X, pool_size, mode='max', stride=1):
    k_h, k_w = pool_size
    Y = d2l.zeros(((X.shape[0] - k_h) // stride + 1,
                   (X.shape[1] - k_w) // stride + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            window = X[i * stride: i * stride + k_h,
                       j * stride: j * stride + k_w]
            Y[i, j] = window.max() if mode == 'max' else window.mean()
    return Y
```

```{.python .input #pooling-maximum-pooling-and-average-pooling-1}
%%tab tensorflow
def pool2d(X, pool_size, mode='max', stride=1):
    k_h, k_w = pool_size
    reduce = tf.reduce_max if mode == 'max' else tf.reduce_mean
    # Build Y from its entries, so that gradients flow through it
    return tf.stack([
        tf.stack([reduce(X[i: i + k_h, j: j + k_w])
                  for j in range(0, X.shape[1] - k_w + 1, stride)])
        for i in range(0, X.shape[0] - k_h + 1, stride)])
```

```{.python .input #pooling-maximum-pooling-and-average-pooling-1}
%%tab jax
def pool2d(X, pool_size, mode='max', stride=1):
    k_h, k_w = pool_size
    Y = jnp.zeros(((X.shape[0] - k_h) // stride + 1,
                   (X.shape[1] - k_w) // stride + 1))
    for i in range(Y.shape[0]):
        for j in range(Y.shape[1]):
            window = X[i * stride: i * stride + k_h,
                       j * stride: j * stride + k_w]
            Y = Y.at[i, j].set(window.max() if mode == 'max'
                               else window.mean())
    return Y
```

在 :numref:`fig_pooling` 的 $3\times3$ 张量上测试 `pool2d`，可以确认最大池化给出 4、5、7 和 8。

```{.python .input #pooling-maximum-pooling-and-average-pooling-2}
X = d2l.tensor([[0.0, 1.0, 2.0], [3.0, 4.0, 5.0], [6.0, 7.0, 8.0]])
pool2d(X, (2, 2))
```

对同一输入改用平均池化，得到的四个窗口均值是 2、3、5 和 6。

```{.python .input #pooling-maximum-pooling-and-average-pooling-3}
pool2d(X, (2, 2), 'avg')
```

## 对小幅平移的容忍（Tolerance to Small Shifts）

池化究竟能吸收多大的空间平移？我们用尽可能简单的设定来检验。步幅为 2 的 $2\times2$ 池化层把输入划分成互不重叠的 $2\times2$ 块，并用一个值摘要每一块。想象一张 $4\times4$ 的特征图，其中只有一个取值为 1 的非零响应（好比边缘检测器（edge detector）在一条孤立的边缘上触发），再让这个响应沿第 1 行每次移动一个像素。下面比较连续三个列位置上，最大池化与平均池化的输出。

```{.python .input #pooling-tolerance-to-small-shifts}
def single_response(i, j, n=4):
    """An n x n feature map that is 1 at (i, j) and 0 elsewhere."""
    return d2l.tensor([[float(r == i and c == j) for c in range(n)]
                       for r in range(n)])

for j in range(3):
    Z = single_response(1, j)
    print(f'response at (1, {j}): max',
          d2l.numpy(pool2d(Z, (2, 2), stride=2)).tolist(),
          'avg', d2l.numpy(pool2d(Z, (2, 2), 'avg', stride=2)).tolist())
```

把响应从第 0 列移到第 1 列，两种池化输出都完全不变，因为这两个位置落在同一个 $2\times2$ 块内。再移一个像素到第 2 列，就越过了块的边界，池化后的响应会跳到相邻的输出位置。因此，只要响应仍留在自己的块内（占全部起始列的一半），一个像素的水平平移就会被吸收，否则输出就移动一个位置。局部池化因此使表示（representation）对某些小幅平移具有*容忍*，而不是对它们严格不变（invariant）。 :numref:`fig_pooling_shift` 画出了全部四个列位置上的最大池化输出。

![一个响应在 $4\times4$ 特征图的四列中移动（上），其步幅为 2 的 $2\times2$ 最大池化图（中），以及它的全局最大值（下）。粗线标出池化块。响应留在块内时，池化后的响应停在原地；一旦跨入下一块就发生跳跃；全局最大值从不移动。](../img/pooling-shift.svg)
:label:`fig_pooling_shift`

还要注意，最大池化与平均池化摘要一块的方式并不相同。最大池化在块内任意位置都保留激活（activation）的全部强度（1），实际上是在问该特征是否出现在这个邻域（neighborhood）的某处。平均池化输出 0.25，因为该特征只占四个位置中的一个：它度量的是特征的空间覆盖，并用为零的邻居稀释一个很强的孤立响应。

步幅为 2 的亚采样（subsampling）还会带来一个微妙的信号处理（signal processing）隐患：只要特征越过采样边界，这个隐患就会出现。极端情形下，对高频（high-frequency）交替信号 $1, 0, 1, 0, \ldots$ 每隔一个样本取一个，会因一个像素的平移而得到全 1 或全 0。只要信号变化得比采样率（sampling rate）所能分辨的更快，就会出现这种失真（distortion），称为*混叠（aliasing）*。它影响每一个步幅为 2 的下采样器，无论来自池化还是卷积。在亚采样之前施加一个小的平滑滤波器（smoothing filter），可以减轻混叠 :cite:`zhang2019making`，下面的练习会考察这一做法。

历史上，对平移的容忍是引入池化的首要动机。福岛（Fukushima）的 Neocognitron :cite:`Fukushima.1980` 给每一层特征检测细胞配上类池化的细胞：只要特征出现在局部邻域的任何位置，这些细胞就会发放。最大池化的一个早期版本出现在语音识别（speech recognition）中 :cite:`Yamaguchi.Sakamoto.Akabane.ea.1990`，随后又在计算神经科学（computational neuroscience）里被提出，作为视觉皮层（visual cortex）中层次化证据聚合（hierarchical evidence aggregation）的模型 :cite:`Riesenhuber.Poggio.1999`。

## 全局池化（Global Pooling）

:numref:`sec_why-conv` 里，当我们问 Waldo 是否出现在图像的*任意位置*时，我们所希望的那种完整的平移不变性（translation invariance）又如何呢？正如刚才所见，一个固定的小窗口无法保证这一点。把池化窗口扩大到覆盖每张特征图的*全部*空间范围就可以：对所有空间位置取最大值或均值，无论响应落在何处，都会得到完全相同的标量（见 :numref:`fig_pooling_shift` 最下面一行）。这一运算称为*全局池化*，它把每个通道塌缩成一个数。

然而在一个完整的卷积神经网络（convolutional neural network, CNN）里，全局池化叠在做了零填充（zero padding）的卷积层之上，而这些卷积层只在远离图像边界处才严格平移等变（shift-equivariant，:numref:`sec_why-conv`）。正如 :numref:`subsec_padding_values` 所见，$3 \times 3$ 卷积核的全部九个窗口都会覆盖到一个内部像素，边界像素只被六个窗口覆盖（角落像素只被四个），因此孤立响应的全局最大值在各列之间保持不变，而特征移到填充边界上时，全局平均会下降。于是，以全局池化收尾、步幅为 1 的卷积堆叠，对那些使显著内容远离边界的平移是严格不变的，其余情况则是近似不变的。跨步层（strided layer）会削弱这一保证：由于上面遇到的混叠，此时不变性仅当平移量是各步幅之积的整数倍时才是精确的。

在 :numref:`chap_modern_cnn` 的现代架构（architecture）里，池化的两种角色常常被分开。中间的空间下采样往往交给步幅为 2 的卷积：它们学习如何给每个窗口加权，而不是把归约固定成最大值或平均值；网络则在最终的线性分类器（linear classifier）之前，以*全局平均池化（global average pooling）* :cite:`Lin.Chen.Yan.2013` 收尾。我们下一节要搭建的经典架构 LeNet，比这两种惯例都更早。

## 填充与步幅（Padding and Stride）

因为池化在空间网格上滑动窗口的方式与卷积完全相同，深度学习（deep learning）框架（framework）用同样的窗口形状、填充和步幅参数来规定池化层，输出形状也服从 :numref:`sec_padding` 中的同一公式：在长度为 $n$ 的轴上，每侧填充 $p$ 个像素、窗口大小为 $k$、步幅为 $s$，沿该轴得到 $\lfloor(n+2p-k)/s\rfloor+1$ 个输出。唯一微妙的差别，是填充边界里填入的*值*。为了用内置池化层演示这些行为，我们先构造一个四维张量，其中放着一张元素从 0 到 15 的 $4\times4$ 特征图。

```{.python .input #pooling-padding-and-stride-1}
%%tab mxnet, pytorch
# (example, channel, height, width)
X = d2l.reshape(d2l.arange(16, dtype=d2l.float32), (1, 1, 4, 4))
X
```

```{.python .input #pooling-padding-and-stride-1}
%%tab tensorflow, jax
# (example, height, width, channel), as in the previous sections
X = d2l.reshape(d2l.arange(16, dtype=d2l.float32), (1, 4, 4, 1))
X
```

因为池化通常用来摘要互不重叠的区域，多数框架默认把步幅设成与池化窗口一样大，使窗口无重叠地平铺（tile）输入。在我们的 $4\times4$ 输入上，步幅为 3 的 $3\times3$ 窗口只放得下一次，返回左上角 $3\times3$ 块的最大值（10）。池化没有可学习的权重，因此这一层不需要参数初始化（initialization）。

:begin_tab:`jax`
不过函数 `nnx.max_pool` 的默认步幅是 1，所以我们显式传入 `strides`。
:end_tab:

```{.python .input #pooling-padding-and-stride-2}
%%tab mxnet
pool = nn.MaxPool2D(3)  # The stride defaults to the window shape
pool(X)
```

```{.python .input #pooling-padding-and-stride-2}
%%tab pytorch
pool = nn.MaxPool2d(3)  # The stride defaults to the window shape
pool(X)
```

```{.python .input #pooling-padding-and-stride-2}
%%tab tensorflow
pool = tf.keras.layers.MaxPool2D(3)  # The stride defaults to the window
pool(X)
```

```{.python .input #pooling-padding-and-stride-2}
%%tab jax
# The stride of nnx.max_pool defaults to 1, so we set it to the window shape
nnx.max_pool(X, window_shape=(3, 3), strides=(3, 3))
```

只要想要重叠的窗口或显式的填充，就可以覆盖这些默认值。把填充设为 1、步幅设为 2，沿高度和宽度都会得到大小为 $\lfloor(4+2-3)/2\rfloor+1 = 2$ 的输出。

```{.python .input #pooling-padding-and-stride-3}
%%tab mxnet
pool = nn.MaxPool2D(3, padding=1, strides=2)
pool(X)
```

```{.python .input #pooling-padding-and-stride-3}
%%tab pytorch
pool = nn.MaxPool2d(3, padding=1, stride=2)
pool(X)
```

```{.python .input #pooling-padding-and-stride-3}
%%tab tensorflow
# Keras pooling layers pad only 'valid' or 'same'; tf.nn.max_pool2d takes
# the padding of each axis explicitly
pool = partial(tf.nn.max_pool2d, ksize=3, strides=2,
               padding=[[0, 0], [1, 1], [1, 1], [0, 0]])
pool(X)
```

```{.python .input #pooling-padding-and-stride-3}
%%tab jax
# One (before, after) pair of padding for each spatial axis
pool = partial(nnx.max_pool, window_shape=(3, 3), strides=(2, 2),
               padding=((1, 1), (1, 1)))
pool(X)
```

池化层的填充边界应当填入什么值？在卷积里，零是自然的中性元（neutral element），因为乘以零对加权和毫无贡献。对最大池化而言，中性元却是 $-\infty$：填充单元永远赢不过真实的激活，从而保证每个输出等于其窗口内真实输入元素的最大值。在上面的例子中，这些窗口所覆盖的真实的行与列是 $\{0, 1\}$ 和 $\{1, 2, 3\}$，得到 5、7、13 和 15。用 $-\infty$ 填充还在*取值*上保持平移等变性：给每一个输入元素加上一个常数，每一个池化输出的取值都恰好加上同一个常数。我们可以在 `X - 16` 上验证这一点，它的元素全部严格为负。

```{.python .input #pooling-padding-and-stride-5}
pool(X - 16)
```

正如所料，每个输出都恰好减小 16。倘若这一层改用零来填充，三个碰到边界的窗口都会返回 0，结果就被破坏了，只因为 0 碰巧比所有负的输入都大。

平均池化没有类似的中性常数。把填充的零算进分母，会使边界处的平均偏向 0；更干净的做法是只除以落在每个窗口内的真实输入元素的个数。

:begin_tab:`mxnet, pytorch, jax`
这里的平均池化默认把填充的零也算进去（`count_include_pad=True`）；`count_include_pad=False` 则只对真实元素取平均。
:end_tab:

:begin_tab:`tensorflow`
`padding='same'` 的 `tf.keras.layers.AvgPool2D` 只对每个窗口下的真实元素取平均。
:end_tab:

## 多通道（Multiple Channels）

卷积层通过对所有输入通道求和来混合它们的信息（:numref:`sec_channels`），池化层则在每个通道上独立运算。因此，输出的通道数始终与输入完全相同。为验证这一点，我们沿通道轴把 `X` 与 `X + 1` 拼接（concatenate）起来，得到一个两通道张量。

```{.python .input #pooling-multiple-channels-1}
%%tab mxnet, pytorch
X = d2l.concat((X, X + 1), 1)
X
```

```{.python .input #pooling-multiple-channels-1}
%%tab tensorflow, jax
X = d2l.concat([X, X + 1], 3)  # the channel axis is last
X
```

把前面的池化运算（填充 1、步幅 2）作用上去，得到两个输出通道：第一个复现 5、7、13 和 15，第二个则是这些值各加 1。

```{.python .input #pooling-multiple-channels-2}
pool(X)
```

:begin_tab:`tensorflow, jax`
结果是通道在后（channels-last）的布局，因此两个通道并排出现在最后一个轴上。
:end_tab:

因为池化没有可学习的权重，它自己发现不了任何模式（pattern）；它只能摘要前面的卷积层已经检测到的特征。卷积、填充、步幅、空洞（dilation）、多通道特征图和池化都已齐备，我们现在具备了组装并训练（training）一个完整的卷积神经网络，并把它与早先的多层感知机（multilayer perceptron, MLP）直接比较所需的全部构件。

## 小结

池化层用最大值或平均值摘要输入特征图的每个空间窗口。它们不引入可学习参数，对每个通道独立处理，并遵循与卷积完全相同的填充与步幅输出形状规则；最大池化用 $-\infty$ 填充边界，使填充位置永远不影响最大值。步幅为 2 的 $2\times2$ 池化层把每个轴上的空间分辨率减半，并吸收留在块内的小幅平移，而响应一旦越过块边界，输出仍会跳到相邻位置。最大池化保留邻域内的峰值激活，平均池化则把孤立的峰值在窗口内稀释。最后，全局池化把每一整张特征图塌缩成一个标量。把它叠在步幅为 1 的层之上，对内部模式给出完整的平移不变性（在填充边界附近则是近似不变）；对于跨步层，不变性仅当平移量是各步幅之积的整数倍时才是精确的。

## 练习

1. **池化的替代方案。**
    1. 我们是否需要单独的最小池化（minimum pooling）层，还是它可以由本节已有的某个运算表示出来？
    1. *softmax 池化（softmax pooling）*在温度（temperature）$\tau > 0$ 下，把窗口中的元素 $x_1, \ldots, x_m$ 换成它们的 softmax 加权平均
       $$\sum_{i=1}^m x_i \frac{\exp(x_i / \tau)}{\sum_{j=1}^m \exp(x_j / \tau)}.$$
       求出 $\tau \to 0$ 与 $\tau \to \infty$ 时的极限。给出 softmax 池化相对于最大池化所增加的一项代价。

2. **混叠与模糊池化（blur-pool）。** 朴素（naive）的步幅为 2 的下采样保留输入中每隔一个的元素。以每个输入样本的周期数（cycles per input sample）度量频率（frequency），因此一维信号 $(1, 0, 1, 0, 1, 0)$ 与 $(0, 1, 0, 1, 0, 1)$ 的频率都是 $\tfrac{1}{2}$。
    1. 对这两个彼此只差一个位置的信号做朴素的步幅为 2 的下采样，并比较两个输出。为什么这种行为称为*混叠*？
    1. 步幅为 2 的亚采样器能忠实地表示哪些输入频率？
    1. 模糊池化 :cite:`zhang2019making` 在亚采样之前施加一个小的平均滤波器，用以对抗混叠。算出带两抽头盒式滤波器（two-tap box filter）$(\tfrac{1}{2}, \tfrac{1}{2})$ 的模糊池化在上述两个信号上的结果。它与本节的哪一种池化运算一致？

3. [code] **最大池化的反向传播（backward pass）。** 对窗口为 $k_\textrm{h} \times k_\textrm{w}$、步幅等于窗口大小的二维最大池化，推导它关于输入的梯度（gradient），并在不使用自动微分（automatic differentiation）的情况下把它实现出来。在一个小型随机张量上，对照本节内置最大池化运算经自动微分算出的梯度进行验证，使相对误差（relative error）低于 $10^{-4}$。

    *改编自斯坦福大学 CS231n 的[作业 2](https://cs231n.github.io/assignments2024/assignment2/)：ConvolutionalNetworks，朴素最大池化的反向传播。*

4. **借助修正线性单元（rectified linear unit, ReLU）实现最大池化。** ● 卷积是线性的，因此单靠它自己无法计算最大值。
    1. 只用仿射运算（affine operation）和 $\textrm{ReLU}(x) = \max(0, x)$ 表示 $\max(a, b)$。
    1. 据此把最大池化实现为卷积与 ReLU 层的堆叠。
    1. 对 $2 \times 2$ 窗口和 $3 \times 3$ 窗口，数一数你的构造在每一层使用多少通道，以及用了多少个 ReLU 层。ReLU 层的数目如何随窗口中元素的个数增长？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/71)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/72)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/274)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17999)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §6.5]{.kicker}

池化层<br>**最大池化与平均池化 · 局部平移容忍 · 混叠 · 全局池化 · 用 −∞ 填充**
:::
:::

::: {.slide title="等变特征图为何需要空间聚合（Why Equivariant Feature Maps Need Spatial Aggregation）"}
[动机与平移敏感性]{.kicker}

::: {.cols .vc}
::: {.col}
- **等变性对像素敏感：** 把输入图像平移 1 个像素，每张特征图中的每一处边缘激活都会平移 1 个像素。
- **容忍与下采样：** 分类器需要局部平移的稳定性，以及逐步的空间粗化（coarsening）。
- **无参数的池化：** 对每个通道上的每个 $k \times k$ 图像块，用其**最大值**或**均值**做摘要（$0$ 个可学习权重）。
:::

::: {.col .fig .big}
@fig:ch06-cnn-jitter-sensitivity
:::
:::
:::

::: {.slide title="最大池化与平均池化（Maximum Pooling and Average Pooling）"}
[确定性的滑动窗口归约]{.kicker}

$k_\textrm{h} \times k_\textrm{w}$ 的池化窗口在输入网格上滑动的方式与 `corr2d` 完全相同，但施加的是固定归约（`max` 或 `mean`），而不是加权内积：

::: {.cols .vc}
::: {.col}
$$\begin{aligned}
[\mathbf{Y}^{\textrm{max}}]_{i,j} &= \max_{0 \le a < k_\textrm{h},\, 0 \le b < k_\textrm{w}} [\mathbf{X}]_{i\cdot s + a,\, j\cdot s + b}, \\
[\mathbf{Y}^{\textrm{avg}}]_{i,j} &= \frac{1}{k_\textrm{h} k_\textrm{w}} \sum_{a=0}^{k_\textrm{h}-1} \sum_{b=0}^{k_\textrm{w}-1} [\mathbf{X}]_{i\cdot s + a,\, j\cdot s + b}.
\end{aligned}$$

- **$3 \times 3$ 输入上的 $2 \times 2$ 最大池化（$s=1$）：**
  $\max(0,1,3,4) = 4$，$\max(1,2,4,5) = 5$，$\max(3,4,6,7) = 7$，$\max(4,5,7,8) = 8$。
- **反向传播中的梯度路由（gradient routing）：** 最大池化把上游梯度（upstream gradient）的 100% 送到每个窗口里唯一胜出的元素；平均池化则把它均分（$1 / (k_\textrm{h} k_\textrm{w})$）。
:::

::: {.col .fig}
![](../img/pooling.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="从零实现二维池化（Implementing 2D Pooling from Scratch）"}
[用最大值或均值替换卷积核内积]{.kicker}

函数 `pool2d` 与 `corr2d` 一样，按 `stride` 步进左上角，并用 `.max()` 或 `.mean()` 归约每个 $k_\textrm{h} \times k_\textrm{w}$ 窗口：

@pooling-maximum-pooling-and-average-pooling-1
:::

::: {.slide title="比较最大池化与平均池化的输出（Comparing Max-Pooling vs. Average Pooling Outputs）"}
[峰值激活的保留与空间平均]{.kicker}

::: {.cols .vc}
::: {.col}
@pooling-maximum-pooling-and-average-pooling-2

@pooling-maximum-pooling-and-average-pooling-3
:::

::: {.col .fig}
@fig:ch06-cnn-max-vs-avg-pool
:::
:::
:::

::: {.slide title="用移动的冲激检验平移容忍（Testing Shift Tolerance on a Moving Impulse）"}
[2×2、步幅为 2 的池化如何响应 1 像素平移]{.kicker}

::: {.cols .vc}
::: {.col}
@pooling-tolerance-to-small-shifts
:::

::: {.col .fig .narrow}
@fig:ch06-cnn-block-boundary-shift

- **块内吸收（$j=0 \to 1$）：** 输出 $100\%$ 不变。
- **跨边界跳跃（$j=1 \to 2$）：** 峰值进入右侧的 $2 \times 2$ 块。
:::
:::
:::

::: {.slide title="局部平移容忍与全局不变性（Local Shift Tolerance vs. Global Invariance）"}
[局部池化为何能吸收一半的 1 像素平移]{.kicker}

在 $4 \times 4$ 网格的全部四列上追踪这个冲激，把局部的 $2 \times 2$、步幅为 2 的池化（中）与覆盖整张网格的全局池化（下）作对照：

![](../img/pooling-shift.svg){.nostretch width=48% fig-align="center"}

- **局部池化（$k \times k$，步幅 $k$）：** 只要峰值不位于它所在块的最右一列，1 像素的水平平移就会被吸收，这样的起始列占 $(k - 1)/k$（$k = 2$ 时为 $50\%$，$k = 3$ 时为 $67\%$）。
- **最大与平均的信号强度：** 最大池化在块内任意位置都保留冲激的全部幅度（$1.0$）（*「该特征出现过吗？」*），平均池化则把孤立响应稀释为 $1/k^2 = 0.25$（*「它覆盖了这块的多大比例？」*）。
:::

::: {.slide title="信号处理中的陷阱：亚采样与混叠（Signal-Processing Pitfall: Subsampling & Aliasing）"}
[步幅为 2 的下采样为何会翻转高频信号]{.kicker}

::: {.cols .vc}
::: {.col}
- **奈奎斯特（Nyquist）混叠：** 对 $\mathbf{x} = (1,0,1,0,1,0)$，朴素的步幅为 2 的亚采样输出 $(1,1,1)$，而平移 1 个像素后的 $T_1 \mathbf{x} = (0,1,0,1,0,1)$ 把输出翻成 $(0,0,0)$。
- **模糊池化的修正（Zhang，2019）：** 在步幅为 2 的亚采样之前做低通（low-pass）盒式滤波 $[\tfrac{1}{2}, \tfrac{1}{2}]$（即 $2 \times 2$ 平均池化），两者都变成 $(0.5, 0.5, 0.5)$。
:::

::: {.col .fig .big}
@fig:ch06-cnn-subsampling-aliasing
:::
:::
:::

::: {.slide title="全局池化与边界上的注意点（Global Pooling and Boundary Caveats）"}
[把每张特征图塌缩成一个标量]{.kicker}

::: {.cols .vc}
::: {.col}
- **全局池化（$H \times W \to 1 \times 1$）：** 把每个通道塌缩成一个标量（$c_\textrm{o}$ 维向量），从而去掉稠密头（dense head）里的空间权重。
- **内部的精确不变性：** 无论冲激坐标在何处，全局最大值都是 $1$。
- **零填充边界的注意点：** 前面带填充的卷积对内部像素采样 9 个窗口，对边缘采样 6 个（均值 $9/16$ 对 $6/16$）。
:::

::: {.col .fig .big}
@fig:ch06-cnn-global-pooling-collapse
:::
:::
:::

::: {.slide title="内置池化层：默认的不重叠步幅（Built-In Pooling Layers: Default Non-Overlapping Stride）"}
[框架默认值与四维输入张量]{.kicker}

::: {.cols .vc}
::: {.col}
@pooling-padding-and-stride-1

@pooling-padding-and-stride-2
:::

::: {.col .fig}
@fig:ch06-cnn-nonoverlapping-default-stride
:::
:::
:::

::: {.slide title="池化层中的自定义填充与步幅（Custom Padding and Stride in Pooling Layers）"}
[使用与卷积完全相同的输出形状公式]{.kicker}

把 $3 \times 3$ 窗口的默认值覆盖为 `padding=1` 与 `stride=2`，输出大小为 $\lfloor (n + 2p - k)/s \rfloor + 1 = \lfloor (4 + 2 - 3)/2 \rfloor + 1 = 2 \times 2$：

@pooling-padding-and-stride-3
:::

::: {.slide title="系统层面的陷阱：最大池化为何用 −∞ 填充边界（Systems Pitfall: Why Max-Pooling Pads Borders with −∞）"}
[中性元与激活取值上的平移等变性]{.kicker}

::: {.cols .vc}
::: {.col}
@pooling-padding-and-stride-5

- **中性元 $-\infty$：** 保证填充边界上的单元永远赢不过为负的真实激活（$\max(\mathbf{X}-16) = \max(\mathbf{X})-16$）。
- **平均池化的选项：** 使用 `count_include_pad=False`，只按真实像素的个数做除法。
:::

::: {.col .fig}
@fig:ch06-cnn-neg-inf-padding
:::
:::
:::

::: {.slide title="池化层的通道独立性（Channel Independence in Pooling Layers）"}
[每个通道一次空间归约，通道之间零混合]{.kicker}

::: {.cols .vc}
::: {.col}
@pooling-multiple-channels-1

@pooling-multiple-channels-2
:::

::: {.col .fig}
@fig:ch06-cnn-pooling-channel-indep
:::
:::
:::

::: {.slide title="现代演变：跨步卷积与全局平均池化（Modern Evolution: Strided Convs & Global Avg Pool）"}
[当代架构如何把下采样与不变性分开]{.kicker}

::: {.cols .vc}
::: {.col}
- **中间的下采样：** 现代卷积神经网络（ResNet、ConvNeXt）用**步幅为 2 的卷积**替换阶段（stage）之间固定的局部池化，从而学习下采样的权重。
- **头部聚合：** **全局平均池化**（$c \times h \times w \to c$）加上单个线性层（linear layer），替换多层展平（flatten）的稠密头，从而砍掉 $>75\%$ 的参数。
:::

::: {.col .fig .big}
@fig:ch06-cnn-classical-vs-modern-pooling
:::
:::
:::

::: {.slide title="概念检查：池化的机制与不变性（Concept Check: Pooling Mechanics & Invariance）"}
[概念检查]{.kicker}

检验你对池化形状、计算代价与平移容忍的理解：

1. **LeNet 的第一个池化层：** 取形状为 $6 \times 28 \times 28$ 的特征图，做 $2 \times 2$ 池化，步幅为 $2$、填充为 $0$。输出形状、参数个数，以及（对最大池化而言）成对比较（pairwise comparison）的总次数各是多少？
2. **平移被吸收的概率：** 一个孤立的峰值激活均匀随机地落在一张大特征图的像素 $(i, j)$ 上，并沿对角线平移 $+1$ 行和 $+1$ 列。对于 $3 \times 3$、步幅为 3 的最大池化层，有多大比例的起始位置会使输出保持不变？
3. **表示最小池化与 softmax 池化：** 如何只用最大池化计算最小池化 $\min_{x \in W} x$？softmax 池化 $\sum_i x_i e^{x_i/\tau} / \sum_j e^{x_j/\tau}$ 在温度极限 $\tau \to 0^+$ 与 $\tau \to \infty$ 时分别恢复成什么？

::: {.d2l-note .fragment .fade-up}
**答案：**
(1) 输出形状：$6 \times 14 \times 14$（$1{,}176$ 个值）。参数：**$0$**。比较次数：每个含 4 个数的 $2 \times 2$ 窗口做 $3$ 次比较，合计 $1{,}176 \times 3 = 3{,}528$ 次比较（前一层卷积则有 $117{,}600$ 次乘加（multiply-accumulate, MAC））。
(2) 峰值留在其 $3 \times 3$ 块内，当且仅当它的行属于 $\{0, 1\} \pmod 3$ 且它的列属于 $\{0, 1\} \pmod 3$，这占全部位置的 $(2/3) \times (2/3) = 4/9 \approx 44.4\%$。
(3) $\min(\mathbf{X}) = -\max(-\mathbf{X})$。当 $\tau \to 0^+$ 时，softmax 权重集中到最大的元素上（**最大池化**）；当 $\tau \to \infty$ 时，全部权重趋于 $1/m$（**平均池化**）。
:::
:::

::: {.slide title="小结与要点（Summary & Key Takeaways）"}
[本节综合]{.kicker}

| 池化变体 | 窗口归约 | 填充规则 | 参数与通道规则 | 架构中的角色 |
|---|---|---|---|---|
| **最大池化（$k \times k$）** | $\max_{(a,b) \in W} X_{i\cdot s+a, j\cdot s+b}$ | 用 $-\infty$ 填充 | $0$ 个参数；$c_\textrm{o} = c_\textrm{i}$（逐通道） | 保留峰值特征激活；把梯度路由给胜者 |
| **平均池化（$k \times k$）** | $\frac{1}{|W|}\sum_{(a,b) \in W} X_{i\cdot s+a, j\cdot s+b}$ | 只按真实个数做除法（`count_include_pad=False`） | $0$ 个参数；$c_\textrm{o} = c_\textrm{i}$（逐通道） | 平滑高频混叠；度量面积覆盖 |
| **局部步幅为 $k$ 的池化** | 互不重叠的 $k \times k$ 平铺 | 输出大小 $\lfloor (n+2p-k)/k \rfloor + 1$ | 空间位置数减少 $k^2$ 倍 | 每个轴吸收 1 像素平移中的 $(k-1)/k$（局部容忍） |
| **全局池化（$H \times W$）** | 对全部 $(i,j)$ 取 $\max$ 或 $\textrm{mean}$ | 不需要填充 | 输出形状 $(c_\textrm{i}, 1, 1) \to \mathbb{R}^{c_\textrm{i}}$ | 替换稠密的展平头；对内部平移不变 |

::: {.d2l-note}
**下一节（§{sec_lenet}）：** 我们把卷积、填充、多通道特征图和池化组装成一个完整的端到端（end-to-end）卷积神经网络——**LeNet**——并在像素次序保持原样以及像素被打乱的 Fashion-MNIST 图像上，把它与我们的多层感知机对照。
:::
:::
