```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 数据操作（Data Manipulation）
:label:`sec_ndarray`

要在机器学习（machine learning）里做成任何事，都得有办法在内存中高效地存储和操作数据。我们从 $n$ 维数组开始；在深度学习（deep learning）里，它们叫做*张量（tensor）*。

为什么专用的数组容器不可缺少，看一个例子就明白：一个*小批量（minibatch）*里有 $256$ 张分辨率为 $28 \times 28$ 像素（pixel）的灰度（grayscale）照片，一共是 $256 \times 28 \times 28 = 200{,}704$ 个数。图像文件把每个像素存成 $\{0, \ldots, 255\}$ 里的整数，重新缩放到 $[0, 1]$ 的办法是除以 $255$。用普通 Python，三层嵌套循环会在解释器（interpreter）里分别做 $200{,}704$ 次标量（scalar）除法。在张量库里，单个表达式 `images / 255` 会分派给编译好的 C++ 或 CUDA 计算核（kernel），在 CPU 或 GPU 上并行除完全部 $200{,}704$ 个数。贯穿整个深度学习，我们一次操作整块张量，而不是在 Python 循环里逐个遍历标量元素（element）。

在所有现代的深度学习框架（framework）里，张量类都紧贴 NumPy 的 `ndarray` :cite:`Harris.Millman.Walt.ea.2020`，并多出两项关键能力：

1. **硬件加速（hardware acceleration）：**框架张量在 GPU 和专用 AI 加速器（accelerator）上执行，NumPy 则在 CPU 上运行。
2. **自动微分（automatic differentiation）：**框架跟踪张量上的计算，并通过反向传播（backpropagation）自动算出梯度（gradient）（:numref:`sec_autograd`）。

:begin_tab:`mxnet`
在 MXNet 里，张量类是 `ndarray`。我们把 MXNet 中与 NumPy 兼容的数组模块导入为 `mnp`（把 `np` 留给标准 NumPy），一并导入 `npx`（`numpy_extension`），并调用 `npx.set_np()`，以启用与 NumPy 兼容的张量语义。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 里，张量类是 `torch.Tensor`。我们导入 PyTorch（`torch`）。
:end_tab:

:begin_tab:`tensorflow`
在 TensorFlow 里，张量类是 `tf.Tensor`。我们按惯用别名 `tf` 导入 TensorFlow。
:end_tab:

:begin_tab:`jax`
在 JAX 里，张量类是 `jax.Array`。我们导入 `jax`，以及它那个与 NumPy 兼容的数组接口 `jax.numpy`，记作 `jnp`。
:end_tab:

```{.python .input #ndarray-getting-started-1}
%%tab mxnet
from mxnet import np as mnp, npx
npx.set_np()
```

```{.python .input #ndarray-getting-started-1}
%%tab pytorch
import torch
```

```{.python .input #ndarray-getting-started-1}
%%tab tensorflow
import tensorflow as tf
```

```{.python .input #ndarray-getting-started-1}
%%tab jax
import random
import jax
from jax import numpy as jnp
```

## 张量的创建（Tensor Creation）

### 形状（Shape）

张量把数值沿一条或多条*轴（axis）*排列。只有一条轴的张量是*向量（vector）*，有两条轴的是*矩阵（matrix）*，轴的条数 $k > 2$ 时则是 $k^\textrm{th}$ *阶（order）张量*（轴的条数就是它的*阶*，在代码里由 `ndim` 给出）。贯穿本节的灰度图像小批量是 $4^\textrm{th}$ 阶张量，形状（shape）为 $(256, 1, 28, 28)$：轴 $0$ 用来索引批量（batch）中的那张图像，轴 $1$ 是颜色通道（channel）（灰度时为 $1$，红绿蓝（RGB）时为 $3$），轴 $2$ 是竖直的像素行，轴 $3$ 是水平的像素列。

调用 `arange(n)` 会创建一个一维向量，取值从 $0$（含）到 $n$（不含），等间距排开。新建的张量默认放在主存里，供 CPU 计算；这里我们要求 32 位浮点（floating-point）值（`float32`）：

:begin_tab:`tensorflow`
在 TensorFlow 里，这个函数叫做 `tf.range`。
:end_tab:

```{.python .input #ndarray-getting-started-2}
%%tab mxnet
x = mnp.arange(12)
x
```

```{.python .input #ndarray-getting-started-2}
%%tab pytorch
x = torch.arange(12, dtype=torch.float32)
x
```

```{.python .input #ndarray-getting-started-2}
%%tab tensorflow
x = tf.range(12, dtype=tf.float32)
x
```

```{.python .input #ndarray-getting-started-2}
%%tab jax
x = jnp.arange(12, dtype=jnp.float32)
x
```

张量里的每一个值都是一个元素。我们可以查询 `x` 中的元素总数（它的*大小（size）*）：

:begin_tab:`pytorch`
在 PyTorch 里，元素总数由 `numel()` 返回。
:end_tab:

```{.python .input #ndarray-getting-started-3}
%%tab mxnet, jax
x.size
```

```{.python .input #ndarray-getting-started-3}
%%tab pytorch
x.numel()
```

```{.python .input #ndarray-getting-started-3}
%%tab tensorflow
tf.size(x)
```

接下来用 `x.shape` 查看张量的形状元组，它列出沿每条轴的长度（对我们这个 12 个元素的向量，这里是一元组 `(12,)`）：

```{.python .input #ndarray-getting-started-4}
x.shape
```

:numref:`fig_ndarray_shapes` 画出从 $0$ 阶到 $3$ 阶的张量。单独一个数（*标量*）是形状为空 `()` 的 $0^\textrm{th}$ 阶张量。对任何张量，大小等于其形状元组中各长度的乘积（我们这个图像小批量就是 $256 \times 1 \times 28 \times 28 = 200{,}704$）。

![零个、一个、两个和三个轴的张量。形状列出每条轴的长度，大小是这些长度的乘积：1、4、12 和 24 个元素。](../img/ndarray-rank-ladder.svg)
:label:`fig_ndarray_shapes`

### 数据类型（Data Types）

每个张量都携带一种*数据类型（data type）*（`dtype`），规定每个元素的二进制表示。深度学习模型（model）的大部分算术用 32 位浮点（`float32`，每个元素 $4$ 字节，$\approx 7$ 位十进制精度（precision））或 16 位格式（`float16` / `bfloat16`，每个元素 $2$ 字节；见 :numref:`sec_numerics`）。原始图像像素通常存成 8 位无符号（unsigned）整数（`uint8`，每个像素 $1$ 字节，取值 $\{0, \ldots, 255\}$），因此我们这个 $200{,}704$ 像素的小批量，用 `uint8` 占 $0.2\textrm{ MB}$，用 `float32` 占 $0.8\textrm{ MB}$。

:begin_tab:`mxnet`
MXNet 默认使用 `float32`；用 `x.astype('int32')` 做类型转换（cast）。
:end_tab:

:begin_tab:`pytorch`
`torch.arange` 在参数为整数时默认得到 `int64`；用 `x.to(torch.int32)` 做类型转换。
:end_tab:

:begin_tab:`tensorflow`
`tf.range` 在参数为整数时默认得到 `int32`；用 `tf.cast(x, tf.int32)` 做类型转换。
:end_tab:

:begin_tab:`jax`
`jnp.arange` 在参数为整数时默认得到 `int32`；用 `x.astype(jnp.int32)` 做类型转换。
:end_tab:

### 初始值（Initial Values）

函数 `zeros` 和 `ones` 可以构造任意形状的张量，并用 $0$ 或 $1$ 填满（用于偏置（bias）或缓冲区（buffer））：

```{.python .input #ndarray-getting-started-6}
%%tab mxnet
mnp.zeros((2, 3, 4))
```

```{.python .input #ndarray-getting-started-6}
%%tab pytorch
torch.zeros((2, 3, 4))
```

```{.python .input #ndarray-getting-started-6}
%%tab tensorflow
tf.zeros((2, 3, 4))
```

```{.python .input #ndarray-getting-started-6}
%%tab jax
jnp.zeros((2, 3, 4))
```

神经网络（neural network）的权重（weight）通常这样初始化：独立地从一个概率分布（probability distribution）中抽取每个元素（:numref:`sec_numerical_stability`）。下面从一个标准高斯分布（Gaussian distribution）中抽取 $3 \times 4$ 矩阵（均值（mean） $0$，标准差（standard deviation） $1$）：

```{.python .input #ndarray-getting-started-8}
%%tab mxnet
mnp.random.normal(0, 1, size=(3, 4))
```

```{.python .input #ndarray-getting-started-8}
%%tab pytorch
torch.randn(3, 4)
```

```{.python .input #ndarray-getting-started-8}
%%tab tensorflow
tf.random.normal(shape=[3, 4])
```

```{.python .input #ndarray-getting-started-8}
%%tab jax
# A key determines the sample: the same key always gives the same numbers
key = jax.random.key(random.getrandbits(32))  # A new seed on each run
jax.random.normal(key, (3, 4))
```

计算机生成的随机数是*伪随机（pseudorandom）*的：一个确定性算法从整数*种子（seed）*把它们算出来，因此从同一颗种子重新开始，会复现完全相同的序列（下面的 `a` 和 `c` 一致，`b` 则不同）：

:begin_tab:`mxnet`
MXNet 用 `mnp.random.seed` 重置全局生成器。
:end_tab:

:begin_tab:`pytorch`
PyTorch 用 `torch.manual_seed` 重置全局生成器。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 用 `tf.random.set_seed` 重置全局生成器。
:end_tab:

:begin_tab:`jax`
JAX 是纯函数式的，没有全局随机状态：每个随机函数都接收一个显式的伪随机数生成器（pseudorandom number generator, PRNG）*密钥（key）*，`jax.random.split` 再确定性地派生出新的独立子密钥。下面的 `c` 复用 `key_a`，因此它重复 `a`。
:end_tab:

```{.python .input #ndarray-initial-values-1}
%%tab mxnet
mnp.random.seed(42)
a = mnp.random.normal(size=3)
b = mnp.random.normal(size=3)  # The generator has moved on
mnp.random.seed(42)
c = mnp.random.normal(size=3)  # Same seed: c repeats a
a, b, c
```

```{.python .input #ndarray-initial-values-1}
%%tab pytorch
torch.manual_seed(42)
a = torch.randn(3)
b = torch.randn(3)  # The generator has moved on
torch.manual_seed(42)
c = torch.randn(3)  # Same seed: c repeats a
a, b, c
```

```{.python .input #ndarray-initial-values-1}
%%tab tensorflow
tf.random.set_seed(42)
a = tf.random.normal([3])
b = tf.random.normal([3])  # The generator has moved on
tf.random.set_seed(42)
c = tf.random.normal([3])  # Same seed: c repeats a
print(a, b, c, sep='\n')
```

```{.python .input #ndarray-initial-values-1}
%%tab jax
key_a, key_b = jax.random.split(jax.random.key(42))
a = jax.random.normal(key_a, (3,))
b = jax.random.normal(key_b, (3,))  # A different key
c = jax.random.normal(key_a, (3,))  # Same key: c repeats a
a, b, c
```

如果事先知道一个小张量的每一项，就可以直接用嵌套的 Python 列表构造它（这里创建一个 $3 \times 4$ 矩阵：外层列表给出三行，每个内层列表提供四列）：

```{.python .input #ndarray-getting-started-9}
%%tab mxnet
mnp.array([[2, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
```

```{.python .input #ndarray-getting-started-9}
%%tab pytorch
torch.tensor([[2, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
```

```{.python .input #ndarray-getting-started-9}
%%tab tensorflow
tf.constant([[2, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
```

```{.python .input #ndarray-getting-started-9}
%%tab jax
jnp.array([[2, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
```

最后，我们构造贯穿本节的合成小批量 `images`，形状为 `(256, 1, 28, 28)`，类型为 `uint8`，用 $\{0, \ldots, 255\}$ 中的随机整数填满：

```{.python .input #ndarray-initial-values-2}
%%tab mxnet
# 256 grayscale images of 28 x 28 pixels, each pixel an integer in [0, 255]
images = mnp.random.randint(0, 256, size=(256, 1, 28, 28)).astype('uint8')
images.shape, images.dtype
```

```{.python .input #ndarray-initial-values-2}
%%tab pytorch
# 256 grayscale images of 28 x 28 pixels, each pixel an integer in [0, 255]
images = torch.randint(0, 256, (256, 1, 28, 28), dtype=torch.uint8)
images.shape, images.dtype
```

```{.python .input #ndarray-initial-values-2}
%%tab tensorflow
# 256 grayscale images of 28 x 28 pixels, each pixel an integer in [0, 255];
# TensorFlow draws random integers as int32 or int64, so we cast them
images = tf.random.uniform((256, 1, 28, 28), maxval=256, dtype=tf.int32)
images = tf.cast(images, tf.uint8)
images.shape, images.dtype
```

```{.python .input #ndarray-initial-values-2}
%%tab jax
# 256 grayscale images of 28 x 28 pixels, each pixel an integer in [0, 255]
key, subkey = jax.random.split(key)
images = jax.random.randint(subkey, (256, 1, 28, 28), 0, 256,
                            dtype=jnp.uint8)
images.shape, images.dtype
```

## 改变形状与索引（Reshaping and Indexing）

### 改变形状（Reshaping）

调用 `reshape` 会重新配置张量的各条轴，同时保持元素个数以及它们在内存中的行主序（row-major order）不变（:numref:`fig_ndarray_reshape`）。这里把含 12 个元素的向量 `x` 变成 $3 \times 4$ 矩阵 `X`：

![把含 12 个元素的向量改变形状，得到 $3 \times 4$ 矩阵。元素保持原来的顺序，逐行填进矩阵。](../img/ndarray-reshape.svg)
:label:`fig_ndarray_reshape`

```{.python .input #ndarray-getting-started-5}
%%tab mxnet, pytorch, jax
X = x.reshape(3, 4)
X
```

```{.python .input #ndarray-getting-started-5}
%%tab tensorflow
X = tf.reshape(x, (3, 4))
X
```

因为总的大小是固定的，把其中一个维（dimension）传成 `-1`，框架就会自动推断它的长度；例如，可以把 $(256, 1, 28, 28)$ 的图像小批量展平（flatten）成 $(256, 784)$ 的矩阵，每行一张图像：

:begin_tab:`tensorflow`
在 TensorFlow 里，`reshape` 是函数 `tf.reshape(x, (-1, 4))`。
:end_tab:

```{.python .input #ndarray-reshaping-1}
%%tab mxnet, pytorch, jax
images.reshape(256, -1).shape
```

```{.python .input #ndarray-reshaping-1}
%%tab tensorflow
tf.reshape(images, (256, -1)).shape
```

用 `None` 做索引，会在该位置插入一条长度为 $1$ 的新单例轴（singleton axis），而 `squeeze` 会去掉长度为 $1$ 的轴：

:begin_tab:`pytorch`
在 PyTorch 里，`image.unsqueeze(0)` 也会在位置 `0` 插入一条单例轴。
:end_tab:

:begin_tab:`tensorflow`
在 TensorFlow 里，`squeeze` 以 `tf.squeeze` 的形式调用。
:end_tab:

```{.python .input #ndarray-reshaping-2}
%%tab mxnet, pytorch, jax
image = images[0]
image[None].shape, image.squeeze(0).shape
```

```{.python .input #ndarray-reshaping-2}
%%tab tensorflow
image = images[0]
image[None].shape, tf.squeeze(image, 0).shape
```

一次改变形状会保持元素的原有顺序，只是重新分组，因此它永远不能交换两条轴。有些库要求图像小批量把通道轴放在最后，形如 $(256, 28, 28, 1)$。从我们的 $(256, 1, 28, 28)$ 小批量走到那里，意味着把轴 $1$ 移到末尾。这就是*转置（transpose）*：按新顺序把旧的轴列出来，这里是 $(0, 2, 3, 1)$。矩阵只有一种这样的重排，即交换行与列，写成 `X.T`。我们拿它和一次变成同一形状的 `reshape` 作比较：

:begin_tab:`pytorch`
在 PyTorch 里，重排全部轴的方法叫做 `permute`；`transpose(i, j)` 只交换轴 `i` 和轴 `j`。
:end_tab:

:begin_tab:`tensorflow`
在 TensorFlow 里，`tf.transpose(x, perm)` 以 `perm` 给出轴的新顺序，`tf.transpose(X)` 则相当于 `X.T`。
:end_tab:

```{.python .input #ndarray-reshaping-3}
%%tab mxnet, jax
images.transpose(0, 2, 3, 1).shape, X.reshape(4, 3), X.T
```

```{.python .input #ndarray-reshaping-3}
%%tab pytorch
images.permute(0, 2, 3, 1).shape, X.reshape(4, 3), X.T
```

```{.python .input #ndarray-reshaping-3}
%%tab tensorflow
tf.transpose(images, (0, 2, 3, 1)).shape, tf.reshape(X, (4, 3)), tf.transpose(X)
```

两个矩阵都是 $4 \times 3$，但改变形状之后沿行读到的仍然是 $0, 1, 2, \ldots$，转置则把 `X` 的行变成了列。由于形状一致，在本该写转置的地方写成改变形状并不会报错。它只是把正确的数交到下一层（layer）的错误位置上。

### 索引与切片（Indexing and Slicing）

元素和子张量（sub-tensor）通过从 $0$ 开始的整数索引（indexing）来访问（负下标从末尾往回数），也通过半开切片（slice）`start:stop`（包含 `start`，不包含 `stop`）来访问，各轴之间用逗号隔开：

```{.python .input #ndarray-indexing-and-slicing-1}
X[-1], X[1:3]
```

请注意形状上的差别（:numref:`fig_ndarray_index`）：整数下标（`X[-1]`）会折叠那条轴，返回形状为 `(4,)` 的向量；而切片（`X[1:3]`）会保留那条轴，返回形状为 `(2, 4)` 的矩阵。

![对 $3 \times 4$ 矩阵做索引。整数下标 `X[-1]` 选中最后一行并去掉轴 0，留下形状 $(4,)$。切片 `X[1:3]` 选中第 1 行和第 2 行并保留轴 0，留下形状 $(2, 4)$。](../img/ndarray-index-read.svg)
:label:`fig_ndarray_index`

在我们这个形状为 $(256, 1, 28, 28)$ 的图像小批量上，`images[0]` 取出第一张图像 $(1, 28, 28)$，`images[:32]` 切出前 $32$ 张图像 $(32, 1, 28, 28)$，`images[:, 0, 14, 14]` 则取出全部 $256$ 张图像的中心像素 $(256,)$：

```{.python .input #ndarray-indexing-and-slicing-4}
images[0].shape, images[:32].shape, images[:, 0, 14, 14].shape
```

也可以用*整数索引张量*来索引张量，这叫做*收集（gather）*：传入两个一维整数张量 `rows = (0, 1, 2)` 和 `cols = (3, 0, 2)`，就会选中元素 `(0, 3)`、`(1, 0)` 和 `(2, 2)`：

:begin_tab:`tensorflow`
在 TensorFlow 里，`tf.gather(X, cols, batch_dims=1)` 从 `X` 的每一行 `i` 收集元素 `cols[i]`：
:end_tab:

```{.python .input #ndarray-indexing-and-slicing-5}
%%tab mxnet
rows, cols = mnp.arange(3), mnp.array([3, 0, 2])
X[rows, cols]
```

```{.python .input #ndarray-indexing-and-slicing-5}
%%tab pytorch
rows, cols = torch.arange(3), torch.tensor([3, 0, 2])
X[rows, cols]
```

```{.python .input #ndarray-indexing-and-slicing-5}
%%tab tensorflow
cols = tf.constant([3, 0, 2])
tf.gather(X, cols, batch_dims=1)
```

```{.python .input #ndarray-indexing-and-slicing-5}
%%tab jax
rows, cols = jnp.arange(3), jnp.array([3, 0, 2])
X[rows, cols]
```

类似地，逐元素（elementwise）比较会生成由 `True` / `False` 组成的*布尔掩码（Boolean mask）*（可以用 `&`、`|`、`~` 组合）。用 `X[mask]` 做索引，会把 `mask` 为 `True` 的所有元素抽出来，收成一个展平的一维向量：

:begin_tab:`jax`
因为 `X[mask]` 的输出长度依赖于数据，布尔掩码索引只在即时模式（eager mode）下可用；在经 `jax.jit` 编译的函数内部，请使用 `jnp.where`。
:end_tab:

```{.python .input #ndarray-indexing-and-slicing-6}
mask = (X > 2) & (X < 8)
X[mask]
```

如果反过来想保留 `X` 的 $3 \times 4$ 形状，`where(mask, X, 0)` 会在 `mask` 为 `True` 的位置从 `X` 中取值，并将其余所有位置填为 `0`：

```{.python .input #ndarray-indexing-and-slicing-7}
%%tab mxnet
mnp.where(mask, X, 0)
```

```{.python .input #ndarray-indexing-and-slicing-7}
%%tab pytorch
torch.where(mask, X, 0)
```

```{.python .input #ndarray-indexing-and-slicing-7}
%%tab tensorflow
tf.where(mask, X, 0)
```

```{.python .input #ndarray-indexing-and-slicing-7}
%%tab jax
jnp.where(mask, X, 0)
```

:numref:`fig_ndarray_gather_mask` 把这三种选取并排放在一起。它们的差别在于返回的形状：索引张量每一行给出一个元素，掩码给出一个长度依赖于数据的向量，而 `where` 给出一个形状与 `X` 相同的张量。

![选取 $3 \times 4$ 矩阵 `X` 中的元素。(a) 索引张量 `rows = (0, 1, 2)` 与 `cols = (3, 0, 2)` 从每一行选取一个元素。(b) 掩码 `(X > 2) & (X < 8)` 把介于 $2$ 与 $8$ 之间的五个元素提取成一个向量，而 `where` 保持 `X` 的形状，并在其余位置写入 $0$。](../img/ndarray-gather-mask.svg)
:label:`fig_ndarray_gather_mask`

### 写入元素（Writing Elements）

一个张量能否被就地覆盖，取决于框架的设计：

:begin_tab:`mxnet`
MXNet 张量是*可变（mutable）*的：`X[i, j] = val` 会就地（in-place）覆盖内存。我们把 `17` 赋给 `X[1, 2]`（扁平下标 $6$），并同时查看 `X` 和 `x`：
:end_tab:

:begin_tab:`pytorch`
PyTorch 张量是*可变*的：`X[i, j] = val` 会就地覆盖内存。此外，`reshape` 返回的是共享原始缓冲区的零拷贝（zero-copy）*视图（view）*，因此修改 `X` 也会修改 `x`。我们把 `17` 赋给 `X[1, 2]`（扁平下标 $6$），并同时查看 `X` 和 `x`：
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 张量是*不可变（immutable）*的。可学习的参数（parameter）放在可变的 `tf.Variable` 容器里，通过 `.assign()` 更新：
:end_tab:

:begin_tab:`jax`
JAX 数组是*不可变*的。JAX 提供函数式更新 `X.at[1, 2].set(17)`，返回一个新数组，同时让 `X` 保持不变：
:end_tab:

```{.python .input #ndarray-indexing-and-slicing-2}
%%tab mxnet, pytorch
X[1, 2] = 17
X, x
```

```{.python .input #ndarray-indexing-and-slicing-2}
%%tab tensorflow
X_var = tf.Variable(X)
X_var[1, 2].assign(17)
X_var
```

```{.python .input #ndarray-indexing-and-slicing-2}
%%tab jax
X_new = X.at[1, 2].set(17)  # X is unchanged
X_new
```

:begin_tab:`mxnet`
在 MXNet 里，`x[6]` 仍然是 `6.0`，因为 `reshape` 分配了一份副本。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 里，`x[6]` 变成了 `17.`，因为 `reshape` 返回的视图与 `x` 共享存储。
:end_tab:

把切片写在赋值号的左侧，就会一次赋给整个区块：

```{.python .input #ndarray-indexing-and-slicing-3}
%%tab mxnet, pytorch
X[:2, :] = 12
X
```

```{.python .input #ndarray-indexing-and-slicing-3}
%%tab tensorflow
X_var[:2, :].assign(12)
X_var
```

```{.python .input #ndarray-indexing-and-slicing-3}
%%tab jax
X_new = X_new.at[:2, :].set(12)
X_new
```

## 运算（Operations）

### 逐元素运算（Elementwise Operations）

标准的二元算术算子（`+`、`-`、`*`、`/`、`**`）把标量算术提升到两个形状相同的张量 `x` 和 `y` 上，对每一对相应元素独立地起作用：

```{.python .input #ndarray-operations-2}
%%tab mxnet
x = mnp.array([1.0, 2, 4, 8])
y = mnp.array([2.0, 2, 2, 2])
x + y, x - y, x * y, x / y, x ** y
```

```{.python .input #ndarray-operations-2}
%%tab pytorch
x = torch.tensor([1.0, 2, 4, 8])
y = torch.tensor([2.0, 2, 2, 2])
x + y, x - y, x * y, x / y, x ** y
```

```{.python .input #ndarray-operations-2}
%%tab tensorflow
x = tf.constant([1.0, 2, 4, 8])
y = tf.constant([2.0, 2, 2, 2])
x + y, x - y, x * y, x / y, x ** y
```

```{.python .input #ndarray-operations-2}
%%tab jax
x = jnp.array([1.0, 2, 4, 8])
y = jnp.array([2.0, 2, 2, 2])
x + y, x - y, x * y, x / y, x ** y
```

`exp` 这类一元数学函数同样逐元素作用，对 `x` 的每一个元素计算 $e^{x_i}$：

```{.python .input #ndarray-operations-1}
%%tab mxnet
mnp.exp(x)
```

```{.python .input #ndarray-operations-1}
%%tab pytorch
torch.exp(x)
```

```{.python .input #ndarray-operations-1}
%%tab tensorflow
tf.exp(x)
```

```{.python .input #ndarray-operations-1}
%%tab jax
jnp.exp(x)
```

把 `uint8` 小批量 `images` 除以 `255`，会一次重新缩放全部 $200{,}704$ 个像素，并把结果的类型提升（type promotion）为 `float32`：

```{.python .input #ndarray-elementwise-operations-1}
scaled = images / 255
print(scaled.dtype, images[0, 0, 0, :4], scaled[0, 0, 0, :4], sep='\n')
```

`x == y` 这类关系算子也逐元素作用，返回一个布尔张量，在 `x` 与 `y` 一致的位置上为 `True`（这里只有下标 $1$，两边都等于 `2.0`）：

```{.python .input #ndarray-operations-4}
x == y
```

用 `sum()` 对张量求和，会把它的全部元素折叠成一个标量（对 `x` 来说是 $1 + 2 + 4 + 8 = 15$）；因为 `True` 算作 $1$、`False` 算作 $0$，对布尔掩码求和 `(x == y).sum()` 数出的就是有多少个元素相符：

:begin_tab:`tensorflow`
在 TensorFlow 里，使用 `tf.reduce_sum`（先用 `tf.cast` 转换布尔值）。
:end_tab:

```{.python .input #ndarray-operations-5}
%%tab mxnet, pytorch, jax
x.sum(), (x == y).sum()
```

```{.python .input #ndarray-operations-5}
%%tab tensorflow
tf.reduce_sum(x), tf.reduce_sum(tf.cast(x == y, tf.int32))
```

### 广播（Broadcasting）
:label:`subsec_broadcasting`

我们经常要把*不同*形状的张量组合起来，例如把一个含 4 个元素的偏置向量 `v` 加到 $3 \times 4$ 矩阵 `X` 的每一行上：

```{.python .input #ndarray-broadcasting-4}
%%tab mxnet
X = mnp.arange(12).reshape(3, 4)
v = mnp.array([100.0, 200, 300, 400])
X + v
```

```{.python .input #ndarray-broadcasting-4}
%%tab pytorch
X = torch.arange(12, dtype=torch.float32).reshape(3, 4)
v = torch.tensor([100.0, 200, 300, 400])
X + v
```

```{.python .input #ndarray-broadcasting-4}
%%tab tensorflow
X = tf.reshape(tf.range(12, dtype=tf.float32), (3, 4))
v = tf.constant([100.0, 200, 300, 400])
X + v
```

```{.python .input #ndarray-broadcasting-4}
%%tab jax
X = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
v = jnp.array([100.0, 200, 300, 400])
X + v
```

张量库并不去物化（materialize）物理副本，而是应用一条两步的*广播（broadcasting）*规则：

1. **从右侧对齐形状：**在阶较低的张量的形状元组左侧补上 $1$，直到两个形状一样长。两条对齐的维若彼此相等，或者其中之一为 $1$，就是相容的。
2. **拉伸单例轴：**把任何长度为 $1$ 的轴虚拟地复制到另一张量的长度 $k > 1$，而不复制内存，然后再施加逐元素运算。

为了同时看到两个张量被拉伸（:numref:`fig_ndarray_broadcasting`），我们构造一个 $3 \times 1$ 的列向量 `a` 和一个 $1 \times 2$ 的行向量 `b`：

![广播会拉伸长度为 1 的轴。形状为 $(3, 1)$ 的列 `a` 与形状为 $(1, 2)$ 的行 `b` 都会被扩展到形状 $(3, 2)$（虚线表示虚拟副本），然后再做逐元素加法。](../img/ndarray-broadcasting.svg)
:label:`fig_ndarray_broadcasting`

```{.python .input #ndarray-broadcasting-1}
%%tab mxnet
a = mnp.arange(3).reshape(3, 1)
b = mnp.arange(2).reshape(1, 2)
a, b
```

```{.python .input #ndarray-broadcasting-1}
%%tab pytorch
a = torch.arange(3).reshape(3, 1)
b = torch.arange(2).reshape(1, 2)
a, b
```

```{.python .input #ndarray-broadcasting-1}
%%tab tensorflow
a = tf.reshape(tf.range(3), (3, 1))
b = tf.reshape(tf.range(2), (1, 2))
a, b
```

```{.python .input #ndarray-broadcasting-1}
%%tab jax
a = jnp.arange(3).reshape(3, 1)
b = jnp.arange(2).reshape(1, 2)
a, b
```

`a + b` 会把 `a` 虚拟地复制到两列，把 `b` 虚拟地复制到三行，从而得到 $3 \times 2$ 矩阵，元素为全部成对和 $a_{i0} + b_{0j}$：

```{.python .input #ndarray-broadcasting-2}
a + b
```

如果任何一对对齐的维不相同，而且二者都不是 $1$（例如 `(3, 2)` 和 `(2, 3)`），广播就会报错：

:begin_tab:`mxnet`
我们打印 MXNet 异常的最后一行摘要：
:end_tab:

:begin_tab:`tensorflow`
我们打印异常类的名字：
:end_tab:

```{.python .input #ndarray-broadcasting-3}
%%tab mxnet
try:
    mnp.ones((3, 2)) + mnp.ones((2, 3))
except Exception as e:
    print(str(e).splitlines()[-1].rsplit(': ', 1)[-1])
```

```{.python .input #ndarray-broadcasting-3}
%%tab pytorch
try:
    torch.ones((3, 2)) + torch.ones((2, 3))
except Exception as e:
    print(e)
```

```{.python .input #ndarray-broadcasting-3}
%%tab tensorflow
try:
    tf.ones((3, 2)) + tf.ones((2, 3))
except Exception as e:
    print(type(e).__name__)
```

```{.python .input #ndarray-broadcasting-3}
%%tab jax
try:
    jnp.ones((3, 2)) + jnp.ones((2, 3))
except Exception as e:
    print(e)
```

因此，减去一张 $(28, 28)$ 的均值图像时，形状为 $(256, 1, 28, 28)$ 的 `images` 会干净地按 $(1, 1, 28, 28)$ 广播；而把形状为 $(256,)$ 的逐图像向量加到展平后的图像 $(256, 784)$ 上则会失败，除非先把它改成一列 $(256, 1)$。

能看到报错，其实已经是幸运的结果。按同一套规则，把形状为 $(3,)$ 的标签（label）从形状为 $(3, 1)$ 的预测（prediction）中减掉是合法的，得到的却是全部成对差组成的 $3 \times 3$ 矩阵，而我们想要的只是三个误差（:numref:`fig_ndarray_broadcast_bug`）。对这个矩阵取平均得到的损失（loss）仍然是一个数，所以在模型学不会之前，表面上看不出任何问题。

![没有报错的广播。(a) 形状为 $(3, 1)$ 的预测 `y_hat` 减去形状为 $(3,)$ 的标签 `y`，得到全部九个成对差；只有对角线（实线）上才是我们想要的那三个误差。(b) 一旦把 `y` 改变形状为 $(3, 1)$，同一次减法就只返回这三个误差。](../img/ndarray-broadcast-bug.svg)
:label:`fig_ndarray_broadcast_bug`

### 连结（Concatenation）

`concatenate`（或 `cat` / `concat`）沿一条*已有*的轴把张量首尾相接（其余各轴的长度必须一致）：把两个 $3 \times 4$ 矩阵 `X` 和 `Y` 沿 `axis=0` 相接，它们的行会叠成形状 `(6, 4)`；而 `axis=1` 会把它们的列接成形状 `(3, 8)`：

```{.python .input #ndarray-operations-3}
%%tab mxnet
X = mnp.arange(12).reshape(3, 4)
Y = mnp.array([[2, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
mnp.concatenate([X, Y], axis=0), mnp.concatenate([X, Y], axis=1)
```

```{.python .input #ndarray-operations-3}
%%tab pytorch
X = torch.arange(12, dtype=torch.float32).reshape(3, 4)
Y = torch.tensor([[2.0, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
torch.cat((X, Y), dim=0), torch.cat((X, Y), dim=1)
```

```{.python .input #ndarray-operations-3}
%%tab tensorflow
X = tf.reshape(tf.range(12, dtype=tf.float32), (3, 4))
Y = tf.constant([[2.0, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
tf.concat([X, Y], axis=0), tf.concat([X, Y], axis=1)
```

```{.python .input #ndarray-operations-3}
%%tab jax
X = jnp.arange(12, dtype=jnp.float32).reshape(3, 4)
Y = jnp.array([[2.0, 1, 4, 3], [1, 2, 3, 4], [4, 3, 2, 1]])
jnp.concatenate((X, Y), axis=0), jnp.concatenate((X, Y), axis=1)
```

与此不同，`stack` 沿一条*新*的轴把形状相同的张量堆叠（stack）起来，默认（`axis=0`）把 `X` 和 `Y` 收成形状为 `(2, 3, 4)` 的 $3^\textrm{rd}$ 阶张量，沿 `axis=2` 堆叠时则为 `(3, 4, 2)`：

```{.python .input #ndarray-concatenation-1}
%%tab mxnet
mnp.stack([X, Y]).shape, mnp.stack([X, Y], axis=2).shape
```

```{.python .input #ndarray-concatenation-1}
%%tab pytorch
torch.stack((X, Y)).shape, torch.stack((X, Y), dim=2).shape
```

```{.python .input #ndarray-concatenation-1}
%%tab tensorflow
tf.stack([X, Y]).shape, tf.stack([X, Y], axis=2).shape
```

```{.python .input #ndarray-concatenation-1}
%%tab jax
jnp.stack((X, Y)).shape, jnp.stack((X, Y), axis=2).shape
```

## 内存与转换（Memory and Conversion）

### 分配与就地更新（Allocation and In-Place Updates）
:label:`subsec_saving_memory`

像 `Y = Y + X` 这样的普通表达式会分配（allocation）一块新缓冲区，并把 `Y` 重新绑定（rebind）到新地址，这可以用 Python 的 `id()` 来验证：

```{.python .input #ndarray-saving-memory-1}
before = id(Y)
Y = Y + X
id(Y) == before
```

对于参数达到数 GB 的模型，不必要的分配会浪费内存带宽（memory bandwidth），还可能让其他引用指向已经过期的缓冲区（不过在前向传播（forward pass）内部，绝不能覆盖自动微分仍然需要的激活值（activation）；见 :numref:`sec_autograd`）。

:begin_tab:`mxnet, pytorch`
在 MXNet 和 PyTorch 里，切片赋值 `Z[:] = X + Y` 把结果写入一块已经预先分配的缓冲区 `Z`，因此 `id(Z)` 永远不变：
:end_tab:

:begin_tab:`tensorflow`
在 TensorFlow 里，`Z.assign(X + Y)` 就地更新可变的 `tf.Variable` 缓冲区 `Z`，因此 `id(Z)` 保持不变：
:end_tab:

:begin_tab:`jax`
在 JAX 里，数组是不可变的；在 `@jax.jit` 之下，缓冲区的复用由 XLA 编译器（compiler）自动处理。
:end_tab:

```{.python .input #ndarray-saving-memory-2}
%%tab mxnet
Z = mnp.zeros_like(Y)
before = id(Z)
Z[:] = X + Y
id(Z) == before
```

```{.python .input #ndarray-saving-memory-2}
%%tab pytorch
Z = torch.zeros_like(Y)
before = id(Z)
Z[:] = X + Y
id(Z) == before
```

```{.python .input #ndarray-saving-memory-2}
%%tab tensorflow
Z = tf.Variable(tf.zeros_like(Y))
before = id(Z)
Z.assign(X + Y)
id(Z) == before
```

当不再需要 `X` 的旧值时，增量赋值（augmented assignment）`X += Y` 要求把和写进 `X` 自身；`id(X)` 表明框架是否做到了这一点：

```{.python .input #ndarray-saving-memory-3}
before = id(X)
X += Y
id(X) == before
```

:begin_tab:`mxnet, pytorch`
`id(X) == before` 为 `True`：`X` 被就地更新了。
:end_tab:

:begin_tab:`tensorflow, jax`
因为 `X` 是不可变张量，`id(X) == before` 为 `False`。
:end_tab:

### 转换为其他 Python 对象（Conversion to Other Python Objects）

在与绘图库或数据处理库交接的边界上，框架张量与 NumPy 数组之间的转换是常事，但各框架在转换时究竟共享内存还是复制一份，并不相同：

:begin_tab:`mxnet`
`X.asnumpy()` 和 `mnp.array(A)` 各自分配一份独立的副本，因此下面的写入之后，`X[0, 0]` 和 `B[0, 0]` 都保持不变。
:end_tab:

:begin_tab:`pytorch`
在 CPU 上，`X.numpy()` 和 `torch.from_numpy(A)` **共享完全相同的底层内存缓冲区**，因此就地修改其中一个会立刻改动另一个：下面的写入之后，`X[0, 0]` 和 `B[0, 0]` 都变成 `100.0`。
:end_tab:

:begin_tab:`tensorflow`
`X.numpy()` 和 `tf.constant(A)` 各自分配一份独立的副本，因此下面的写入之后，`X[0, 0]` 和 `B[0, 0]` 都保持不变。
:end_tab:

:begin_tab:`jax`
`jax.device_get(X)` 返回一个只读（read-only）的 NumPy 数组（在 CPU 上有可能是零拷贝），`jax.device_put(A)` 再把它送回设备（device）。因为这个 NumPy 视图是只读的，下面的写入会引发 `ValueError`。
:end_tab:

```{.python .input #ndarray-conversion-to-other-python-objects-1}
%%tab mxnet
A = X.asnumpy()
B = mnp.array(A)
type(A), type(B)
```

```{.python .input #ndarray-conversion-to-other-python-objects-1}
%%tab pytorch
A = X.numpy()
B = torch.from_numpy(A)
type(A), type(B)
```

```{.python .input #ndarray-conversion-to-other-python-objects-1}
%%tab tensorflow
A = X.numpy()
B = tf.constant(A)
type(A), type(B)
```

```{.python .input #ndarray-conversion-to-other-python-objects-1}
%%tab jax
A = jax.device_get(X)
B = jax.device_put(A)
type(A), type(B)
```

我们可以在 NumPy 数组中覆盖 `A[0, 0] = 100`，再查看 `X[0, 0]` 和 `B[0, 0]`，以此验证 `A`、`B` 和 `X` 是否共享内存：

```{.python .input #ndarray-conversion-to-other-python-objects-3}
%%tab mxnet
A[0, 0] = 100  # Write to the NumPy copy
X[0, 0], B[0, 0]
```

```{.python .input #ndarray-conversion-to-other-python-objects-3}
%%tab pytorch
A[0, 0] = 100  # Write to the NumPy array
X[0, 0], B[0, 0]
```

```{.python .input #ndarray-conversion-to-other-python-objects-3}
%%tab tensorflow
A[0, 0] = 100  # Write to the NumPy copy
X[0, 0].numpy(), B[0, 0].numpy()
```

```{.python .input #ndarray-conversion-to-other-python-objects-3}
%%tab jax
try:
    A[0, 0] = 100
except ValueError as e:
    print(e)
```

:begin_tab:`mxnet, pytorch, jax`
要把单个元素的（$0^\textrm{th}$ 阶）张量取出为 Python 的 `float` 或 `int`（例如在记录标量损失时），调用 `.item()`、`float()` 或 `int()`。注意这样做会迫使 CPU 与任何尚未完成的 GPU 计算核同步：
:end_tab:

:begin_tab:`tensorflow`
要把单个元素的（$0^\textrm{th}$ 阶）张量取出为 Python 的 `float` 或 `int`（例如在记录标量损失时），调用 `.numpy()`、`float()` 或 `int()`。注意这样做会迫使 CPU 与任何尚未完成的 GPU 计算核同步：
:end_tab:

```{.python .input #ndarray-conversion-to-other-python-objects-2}
%%tab mxnet
a = mnp.array(3.5)
a, a.item(), float(a), int(a)
```

```{.python .input #ndarray-conversion-to-other-python-objects-2}
%%tab pytorch
a = torch.tensor(3.5)
a, a.item(), float(a), int(a)
```

```{.python .input #ndarray-conversion-to-other-python-objects-2}
%%tab tensorflow
a = tf.constant(3.5)
a, a.numpy(), float(a), int(a)
```

```{.python .input #ndarray-conversion-to-other-python-objects-2}
%%tab jax
a = jnp.array(3.5)
a, a.item(), float(a), int(a)
```

> **提示：探索框架的应用程序接口（API）。**每当遇到不熟悉的模块或函数，就用 `dir(obj)`（或 Tab 补全）列出可用的属性，在 Jupyter 里用 `help(fn)` 或 `fn?` 查看它的签名（signature）和文档字符串（docstring）（用 `fn??` 查看 Python 源码），再用一个你能用手算出期望输出的小型测试输入（input）来核对自己的理解。

## 小结

张量把输入、参数、激活值和梯度存为 $n$ 维数组，由 `shape` 和 `dtype` 来刻画。深度学习的代码一次表达整块张量上的计算，用一次编译好的运算（`images / 255`）重新缩放一个小批量中的全部 $200{,}704$ 个像素。我们用 `reshape` 重新配置各条轴，用整数下标、切片和布尔掩码（`where`）提取或修改子集，用 `concatenate` 和 `stack` 接合张量，并通过*广播*组合形状不同的张量（从右侧对齐形状，并拉伸单例轴）。最后，在张量可变的地方，就地更新（`Z[:] = ...`、`X += Y`）会复用内存；否则就由可变容器或编译器承担这一角色。

## 练习

1. [code] **推断 reshape 的轴。**设一个由 $n$ 张分辨率为 $28 \times 28$ 的灰度图像组成的小批量，以形状 $(n, 1, 28, 28)$ 的张量到来，并且每张图像都必须展平成含 $784$ 个像素值的行向量。请在代码中验证下面的每一个预测：
    1. 预测把该小批量改变形状为 `(-1, 784)` 与 `(256, -1)` 之后的输出形状：先对一个满的、$n = 256$ 张图像的小批量，再对某一轮（epoch）末尾那个更小的、$n = 100$ 张图像的小批量。这两种目标形状里，哪一种对*任意*批量大小 $n$ 都可靠？
    1. 设这些图像被不小心按三通道 RGB 格式载入，形状为 $(n, 3, 28, 28)$。把该张量改变形状为 `(-1, 784)` 时会发生什么？`reshape(-1, 784)` 能抓住通道数的错误，还是会悄悄打乱批量那一维？

:begin_tab:`mxnet, pytorch, jax`
2. [code] **广播的形状与静默错误。**广播从右侧对齐两个形状元组。
    1. 构造两个 $3^\textrm{rd}$ 阶张量 `a` 和 `b`，它们在每一条轴上的长度都不同，却仍然可以互相广播。先用手算出 `a + b` 的形状，再运行代码验证你的预测。
    1. 一个回归（regression）模型对五个样本输出一列预测 `y_hat`，形状为 $(5, 1)$，而这些样本的真值（ground truth）目标 `y` 被存成形状为 $(5,)$ 的一维向量。预测残差（residual）`y_hat - y` 的形状。接下来，让 `y` 取 `[0.0, 1.0, 2.0, 3.0, 4.0]`，并设 `y_hat = y.reshape(5, 1)`，使得每一个预测都与它的真实标签完全相同。计算 `y_hat - y` 各元素平方的均值，解释为什么即便预测是完美的，这个「均方误差（mean squared error）」仍然不为零，并说明如何改变 `y`（或 `y_hat`）的形状，才能让每个预测只与它自己的标签相比较。
:end_tab:

:begin_tab:`tensorflow`
2. [code] **广播的形状与静默错误。**广播从右侧对齐两个形状元组。
    1. 构造两个 $3^\textrm{rd}$ 阶张量 `a` 和 `b`，它们在每一条轴上的长度都不同，却仍然可以互相广播。先用手算出 `a + b` 的形状，再运行代码验证你的预测。
    1. 一个回归模型对五个样本输出一列预测 `y_hat`，形状为 $(5, 1)$，而这些样本的真值目标 `y` 被存成形状为 $(5,)$ 的一维向量。预测残差 `y_hat - y` 的形状。接下来，让 `y` 取 `[0.0, 1.0, 2.0, 3.0, 4.0]`，并设 `y_hat = tf.reshape(y, (5, 1))`，使得每一个预测都与它的真实标签完全相同。计算 `y_hat - y` 各元素平方的均值，解释为什么即便预测是完美的，这个「均方误差」仍然不为零，并说明如何改变 `y`（或 `y_hat`）的形状，才能让每个预测只与它自己的标签相比较。
:end_tab:

3. [code] **数据类型的算术极限。**`images` 中的原始像素以 8 位无符号整数（`uint8`）存储，而神经网络的层则以浮点（`float32`）来计算。
    1. 预测把 `100` 加到一个值为 `200` 的 `uint8` 张量元素上会得到什么数值结果，并在代码中验证你的预测。解释这种回绕（wrap-around）为什么发生，并说明如何把 `images` 的第一张图像提亮 $100$ 个亮度级（截断或提升类型），同时不发生整数溢出（overflow）。
    1. 一个 IEEE 754 的 `float32` 数为有效数字（significand）（尾数（mantissa））的精度分配了 $24$ 位。解释为什么 `float32` 能够精确表示直到 $2^{24} = 16{,}777{,}216$ 为止的每一个连续整数，并在代码中验证：计算 `float32(2**24) + float32(1)` 之后，这个数仍然停在 $16{,}777{,}216$，没有变化。如果一个训练（training）循环用 `float32` 标量计数器累计已经处理的样本数或词元（token）数（每次加上 $1$），那么过了多少个样本之后计数器会完全冻结，又应该改用哪一种数据类型？

:begin_tab:`pytorch`
4. [code] **就地复合。** ● 对两个形状相同的 `float32` 张量 `A` 和 `B`，*不分配任何中间张量*，只用 PyTorch 的就地方法（`add_`、`div_`、`neg_`、`mul_`）或 `out=` 关键字参数，计算 `(A + B) * (-A / 2)`。确认 `A.data_ptr()` 和 `B.data_ptr()` 保持不变，并且最终结果与非就地（out-of-place）表达式 `(A + B) * (-A / 2)` 一致。解释为什么写成 `A[:] = A + B` *并不能*满足零临时分配的要求。

    *改编自 Nicolas P. Rougier，[100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md)，第 35 题。*
:end_tab:

:begin_tab:`mxnet`
4. [code] **就地复合。** ● 对两个形状相同的 `float32` 数组 `A` 和 `B`，*不分配任何中间数组*，只用就地的增量赋值算子 `+=`、`*=` 和 `/=`，计算 `(A + B) * (-A / 2)`。确认最终结果与非就地表达式 `(A + B) * (-A / 2)` 一致，并解释为什么写成 `A[:] = A + B` *并不能*满足零临时分配的要求。

    *改编自 Nicolas P. Rougier，[100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md)，第 35 题。*
:end_tab:

:begin_tab:`tensorflow`
4. [code] **就地复合。** ● 因为普通的 TensorFlow 张量是不可变的，每一个算术算子都会分配一个新张量。把两个形状相同的 `float32` 张量 `A` 和 `B` 包进 `tf.Variable` 容器，并计算 `(A + B) * (-A / 2)`，使最终结果存放在这两个变量之一的内部，使用 `assign`、`assign_add` 以及相关的变量方法。列出计算的每一步，指出在即时执行（eager execution）下哪些步骤仍然会分配临时的 `Tensor`，并解释为什么没有 `@tf.function` 的图编译（graph compilation），即时执行就无法消除这些临时量。

    *改编自 Nicolas P. Rougier，[100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md)，第 35 题。*
:end_tab:

:begin_tab:`jax`
4. [code] **就地复合与编译器融合。** ● 因为 JAX 数组是不可变的，每一次即时算术运算都会分配一个新数组。在 Python 函数 `f(A, B)` 内写下 `(A + B) * (-A / 2)`，并数一数即时求值创建了多少个中间数组。然后用 `jax.jit(f)` 编译 `f`，并通过 `jax.jit(f).lower(A, B).compile().as_text()` 查看降低（lower）之后的 HLO 程序，看还剩下多少个融合（fusion）计算核。把这种编译后的执行，与一份就地覆盖 `A` 的可变 NumPy 实现相比较：`jax.jit` 会自动消除哪些即时中间分配，以及编译后的函数在什么时候仍然会分配一块输出缓冲区（除非指定了 `donate_argnums`）？

    *改编自 Nicolas P. Rougier，[100 numpy exercises](https://github.com/rougier/numpy-100/blob/master/100_Numpy_exercises.md)，第 35 题。*
:end_tab:

5. [code] **Python 循环与广播。** ● 给定一个含 $200$ 个元素的一维向量 `a` 和一个含 $300$ 个元素的一维向量 `b`，我们要计算 $200 \times 300$ 的成对绝对差矩阵 $D$，其元素为 $d_{ij} = |a_i - b_j|$。
    1. 先用两层嵌套的 Python `for` 循环计算 $D$，再在把 `a` 变为 `(200, 1)`、把 `b` 变为 `(1, 300)` 之后用一次广播减法来计算。验证两个矩阵在数值上一致，测量每种方法的墙钟（wall-clock）执行时间，并报告加速比（speedup）。
    1. 尽管广播避免了复制输入 `a` 和 `b`，输出矩阵 $D$ 仍然必须在内存中被物化。$D$ 以 `float32` 存放时占多少兆字节（megabyte），若 `a` 和 `b` 各含 $10{,}000$ 个元素？这对经过广播的外积运算（outer operation）的峰值内存占用（peak memory footprint）有什么教训？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/26)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/27)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/187)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17966)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §1.1]{.kicker}

张量：连续内存、几何视角与并行计算<br>**存储缓冲区 · 形状与数据类型 · 零拷贝视图 · 广播 · 内存控制**
:::
:::

::: {.slide title="为什么要用张量？从 Python 指针到并行计算核"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **批量规模：**一个 256 张图像的 Fashion-MNIST 批量（$28 \times 28$）含有 $200{,}704$ 个像素；现代网络每一步要更新数十亿个参数。
- **Python 列表（`PyObject*`）：**去追逐指向散落各处的 24 字节堆对象的 8 字节指针，会造成缓存未命中（cache miss），以及解释器循环的开销。
- **连续（contiguous）的张量缓冲区：**未装箱（unboxed）的值（`uint8`、`float32`、`bfloat16`）在内存 / 高带宽显存（high-bandwidth memory, HBM）里首尾相接，供给一个向量化（vectorized）的 CPU/GPU 计算核，再加上自动微分（autograd）。
:::

::: {.col .fig .big}
@fig:ndarray-pointers-vs-contiguous
:::
:::
:::

::: {.slide title="统一的心智模型：存储缓冲区加元数据头"}
[系统视角]{.kicker}

::: {.cols .vc}
::: {.col}
每个张量都把一块**一维连续存储缓冲区**和一小段**元数据头（metadata header）**配在一起（`shape`、`strides`、`offset`、`dtype`）：

$$\textrm{index}(i_0, \ldots, i_{k-1}) = \textrm{offset} + \sum_{r=0}^{k-1} i_r s_r$$

- **$O(1)$ 的步幅（stride）视图**（切片 `X[1:3]`、转置、广播时 $s_r = 0$，以及在支持视图的地方对连续存储做 `reshape`）在*同一块*缓冲区上新建一个头。
- **$O(N)$ 的分配**（`X + Y`、收集、掩码、`cat`）会写入一块全新的缓冲区。
:::

::: {.col .fig}
@fig:ndarray-header-buffer
:::
:::
:::

::: {.slide title="轴、阶（秩）与形状"}
[几何]{.kicker}

@fig:ndarray-rank-ladder

- **阶（秩（rank））**是轴的条数；**形状**列出每条轴的长度；**大小**是它们的乘积：
  - **零维标量 `()`**（例如损失 $\mathcal{L}$）$\;\to\;$ **一维向量 `(d,)`**（偏置 $\mathbf{b}$）$\;\to\;$ **二维矩阵 `(n, d)`**（权重 $\mathbf{W}$）。
  - **四维图像批量 `(N, C, H, W)`：**贯穿本节的 Fashion-MNIST 小批量 `(256, 1, 28, 28)` 含有 $256 \times 1 \times 28 \times 28 = 200{,}704$ 个像素。
:::

::: {.slide title="创建张量并检查它的元数据"}
[入门]{.kicker}

::: {.cols}
::: {.col}
- `arange(n)` 在单块连续缓冲区里分配一个一维张量，其中是 $n$ 个依次取值 $[0, 1, \ldots, n-1]$。
- 调试任何模型时，都要检查 `.shape`（各轴长度）和元素个数（`.numel()` 或 `.size`，始终等于 $\prod_r d_r$）。

@ndarray-getting-started-2
:::

::: {.col}
@ndarray-getting-started-4

@ndarray-getting-started-3
:::
:::
:::

::: {.slide title="数据类型决定精度、范围和内存占用"}
[数据类型]{.kicker}

::: {.cols .vc}
::: {.col}
- **`float32`（4 字节）：**主权重、梯度以及损失归约（reduction）的默认类型（$4\text{ GB} / 10^9$ 个参数）。
- **`bfloat16`（2 字节）：**保留 `float32` 的 8 位指数（**动态范围（dynamic range）相同**，从而避免溢出），同时把张量核心（Tensor Core）矩阵乘法（matrix multiplication）的高带宽显存访存量（memory traffic）减半。
- **`uint8`（1 字节）与 `int64`（8 字节）：**紧凑地存放原始图像像素（$0\ldots 255$），以及精确的类别下标和词元下标。

@ndarray-initial-values-2
:::

::: {.col .fig}
@fig:ndarray-dtypes
:::
:::
:::

::: {.slide title="确定性构造与随机的权重初始化"}
[初始化]{.kicker}

::: {.cols .vc}
::: {.col}
- **常数与字面量（literal）：**`zeros` 和 `ones` 为偏置、填充（padding）掩码和累加器分配固定的缓冲区；Python 列表用来构造小型查找表。
- **权重为什么必须随机：**如果一层中的神经元（neuron）都以相同的权重开始，每个神经元都会算出完全相同的激活值，并收到完全相同的梯度。从 $\mathcal{N}(0, 1)$ 中抽样（`randn`）可以打破对称性（symmetry）。
:::

::: {.col}
@ndarray-getting-started-8

@ndarray-getting-started-9
:::
:::
:::

::: {.slide title="可复现的随机性：种子与伪随机数生成器的状态" except="jax"}
[可复现性]{.kicker}

::: {.cols .vc}
::: {.col}
- 训练处处用到随机性：权重初始化、小批量的打乱、暂退法（dropout）的掩码，以及数据增强（data augmentation）。
- 伪随机数生成器是确定性的状态机：重置**种子**，就能复现完全相同的抽样序列，实验因此可以重复。
- **全局状态：**框架每抽取一次，就推进一个有状态的生成器，因此一颗种子固定了其后的整条序列。
:::

::: {.col}
@ndarray-initial-values-1
:::
:::
:::

::: {.slide title="可复现的随机性：种子与伪随机数生成器的状态" only="jax"}
[可复现性]{.kicker}

::: {.cols .vc}
::: {.col}
- 训练处处用到随机性：权重初始化、小批量的打乱、暂退法的掩码，以及数据增强。
- 伪随机数生成器是确定性的状态机：重置**种子**，就能复现完全相同的抽样序列，实验因此可以重复。
- **显式状态：**JAX 拆分一个显式的 `PRNGKey`，而不是去推进全局生成器，因此并行的即时编译（just-in-time compilation, JIT）代码保持为纯函数。
:::

::: {.col}
@ndarray-initial-values-1
:::
:::
:::

::: {.slide title="改变形状按行主序重新解释各条轴"}
[改变形状]{.kicker}

::: {.cols .vc}
::: {.col}
- `x.reshape(3, 4)` 把形状 `(12,)` 换成 `(3, 4)`，而不移动这 12 个元素（**行主序**：列步幅为 $1$，行步幅为 $4$）。
- 对于连续的可变张量，`reshape` 只在 $O(1)$ 的时间内更新形状与步幅这些元数据（只有步幅不连续，或者后端会复制时，才分配一份副本）。

@ndarray-getting-started-5
:::

::: {.col .fig .big}
@fig:ndarray-reshape
:::
:::
:::

::: {.slide title="自动推断维度（-1）与单例轴"}
[流水线中的改变形状]{.kicker}

::: {.cols .vc}
::: {.col}
- **用 `-1` 展平：**`images.reshape(256, -1)` 推断出的行长是 $\textrm{size}/256 = 784$；`reshape(-1, 784)` 推断的则是批量大小，因此也能应付更小的最后一个批量。
- **单例轴（`None` / `squeeze`）：**`None` 插入一条长度为 1 的轴，以便组批量或做广播；`squeeze` 去掉长度为 1 的轴。

@ndarray-reshaping-1
:::

::: {.col .fig}
@fig:ndarray-singleton-axes
:::
:::
:::

::: {.slide title="索引与切片：降阶与保阶"}
[取子集]{.kicker}

::: {.cols .vc}
::: {.col}
- **整数索引会折叠一条轴**（阶下降 1）：`X[-1]` 把最后一行作为一维向量 `(4,)` 返回；`images[0]` 返回一张图像 `(1, 28, 28)`。
- **切片（`start:stop`）保留这条轴**（阶保持不变）：`X[1:3]` 把第 1 行和第 2 行作为 `(2, 4)` 的矩阵视图返回；`images[:32]` 取出一个 32 张图像的子批量。

@ndarray-indexing-and-slicing-4
:::

::: {.col .fig}
@fig:ndarray-index-read
:::
:::
:::

::: {.slide title="概念检查：预测形状与零拷贝视图"}
[检查你的理解]{.kicker}

给定形状为 `(256, 1, 28, 28)` 的 `images`，预测每个表达式的输出形状和内存行为：

1. `images[5]` 与 `images[5:6]`
2. `images[:64, :, ::2, ::2]`
3. 在最后一轮、只有 100 张图像的批量 `(100, 1, 28, 28)` 上，比较 `images.reshape(256, -1)` 与 `images.reshape(-1, 784)`

::: {.d2l-note .fragment .fade-up}
**答案：**

1. `images[5]` 的形状是 **`(1, 28, 28)`**（轴 0 被去掉）；`images[5:6]` 的形状是 **`(1, 1, 28, 28)`**（轴 0 保留，长度为 1）。二者都是 $O(1)$ 的零拷贝视图。
2. **`(64, 1, 14, 14)`**：取出 64 张图像，并通过对空间步幅加倍来每隔一行、每隔一列取样，结果仍然是一个带步幅的切片。
3. `reshape(256, -1)` **会报错**（$100 \times 784$ 不能被 256 整除）；`reshape(-1, 784)` 能安全地推断出 **`(100, 784)`**。
:::
:::

::: {.slide title="机器学习中的整数收集与布尔掩码"}
[选择性索引]{.kicker}

::: {.cols .vc}
::: {.col}
- **整数收集：**把行下标和列下标配成对。交叉熵（cross-entropy）用它取出每个样本的真实类别得分。
- **掩码与 `where`：**掩码把匹配项折叠成一个**一维向量**，而 `where(mask, X, 0)` 保留二维形状，用于 ReLU 和注意力（attention）掩码。

@ndarray-indexing-and-slicing-5
:::

::: {.col .fig}
@fig:ndarray-gather-mask
:::
:::
:::

::: {.slide title="视图与可变性：透过改变形状后的张量写入" only="pytorch"}
[视图与修改]{.kicker}

::: {.cols .vc}
::: {.col}
- 因为 `X = x.reshape(3, 4)` 是与 `x` 共享存储缓冲区的**视图**，`X[1, 2] = 17` 会就地写到偏移（offset）$1 \times 4 + 2 = 6$，于是 `x[6]` 也变成 `17`。

@ndarray-indexing-and-slicing-2
:::

::: {.col .fig}
@fig:ndarray-index-write

@ndarray-indexing-and-slicing-3
:::
:::
:::

::: {.slide title="可变张量上的就地赋值" only="mxnet"}
[视图与修改]{.kicker}

::: {.cols .vc}
::: {.col}
- `=` 左侧的索引会覆盖 `X` 存储缓冲区中的元素（`X[1, 2] = 17`，`X[:2, :] = 12`）。在 MXNet 里，`reshape` 会复制缓冲区，因此 `x` 保持不变。

@ndarray-indexing-and-slicing-2
:::

::: {.col .fig}
@fig:ndarray-index-write

@ndarray-indexing-and-slicing-3
:::
:::
:::

::: {.slide title="函数式纯性：JAX 中的不可变数组与 .at[].set()" only="jax"}
[视图与修改]{.kicker}

::: {.cols .vc}
::: {.col}
- JAX 数组是**不可变**的，因此 XLA 可以安全地融合纯函数并对其求导。更新使用 `X.at[1, 2].set(17)` 和 `X.at[:2, :].set(12)`（在 `@jax.jit` 内部被编译成就地复用缓冲区）。

@ndarray-indexing-and-slicing-2
:::

::: {.col .fig}
@fig:ndarray-index-write@jax

@ndarray-indexing-and-slicing-3
:::
:::
:::

::: {.slide title="不可变张量与可变的 tf.Variable 状态" only="tensorflow"}
[视图与修改]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 TensorFlow 里，`tf.Tensor` 的值是**不可变**的，而可训练参数放在可变的 **`tf.Variable`** 容器中，通过 `.assign(...)` 就地更新。

@ndarray-indexing-and-slicing-2
:::

::: {.col .fig}
@fig:ndarray-index-write@tensorflow
:::
:::
:::

::: {.slide title="向量化的逐元素运算与类型提升" except="tensorflow"}
[逐元素计算]{.kicker}

::: {.cols}
::: {.col}
- 标量算子（`+`、`-`、`*`、`/`、`**`、`exp`）逐个元素作用：$c_i = f(x_i, y_i)$。注意 `x * y` 是**阿达马积（Hadamard product）** $\mathbf{x} \odot \mathbf{y}$，而不是矩阵乘积。

@ndarray-operations-2
:::

::: {.col}
- **类型提升：**把 `uint8` 像素 `images` 除以 `255`，会把输出提升为 $[0, 1]$ 中的 `float32`（$0.8\text{ MB}$），从而可以计算梯度。

@ndarray-elementwise-operations-1
:::
:::
:::

::: {.slide title="向量化的逐元素运算与类型提升" only="tensorflow"}
[逐元素计算]{.kicker}

- 标量算子（`+`、`-`、`*`、`/`、`**`、`exp`）逐个元素作用：$c_i = f(x_i, y_i)$。注意 `x * y` 是**阿达马积** $\mathbf{x} \odot \mathbf{y}$，而不是矩阵乘积。

@ndarray-operations-2
:::

::: {.slide title="向量化的逐元素运算与类型提升（续）" only="tensorflow"}
[逐元素计算]{.kicker}

- **类型提升：**把 `uint8` 像素 `images` 除以 `255`，会把输出提升为 $[0, 1]$ 中的 `float32`（$0.8\text{ MB}$），从而可以计算梯度。

@ndarray-elementwise-operations-1
:::

::: {.slide title="布尔比较与沿轴归约"}
[比较与归约]{.kicker}

::: {.cols .vc}
::: {.col}
- **逐元素比较**（`x == y`、`x < y`、`x >= y`）返回形状完全相同的布尔掩码张量。
- **归约**（`sum`、`mean`、`max`）沿一条轴或全部轴做聚合；对所有轴归约，得到的是一个**零维标量张量** `()`。
- **一次调用得到批量准确率（accuracy）：**由于 `True` 算作 `1`、`False` 算作 `0`，`(predictions == labels).sum()` 不用循环就能数出正确的预测。
:::

::: {.col}
@ndarray-operations-4

@ndarray-operations-5
:::
:::
:::

::: {.slide title="广播：不复制内存的虚拟复制"}
[广播]{.kicker}

::: {.cols .vc}
::: {.col}
当两个形状不同时，**广播**分两步对齐，并虚拟地扩展长度为 1 的轴：

1. **从右侧对齐形状**，并在阶较低的张量前面补上长度为 `1` 的轴：`(3, 4)` 与 `(4,)` 对齐为 `(3, 4)` 与 `(1, 4)`。
2. **匹配或拉伸：**在每一条轴上，长度必须相等，或者其中一条必须是 `1`。

::: {.d2l-note}
**零拷贝的技巧：**把长度为 1 的轴拉伸到长度 $n$，就是把它的**步幅设为 `0`**，于是计算核把同一内存地址读 $n$ 次，而不复制数据。
:::
:::

::: {.col .fig .big}
@fig:ndarray-broadcasting

@ndarray-broadcasting-4
:::
:::
:::

::: {.slide title="广播何时失败，又何时造成静默错误"}
[广播的陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **响亮的报错（`(3, 2)` + `(2, 3)`）：**末尾的轴 $2 \neq 3$ 既不相等，也不等于 `1`。
- **静默错误（`(B, 1)` − `(B,)` $\to$ `(B, B)`）：**右对齐把 `y: (B,)` 看成 `(1, B)`，于是 `y_hat - y` 变成全部 $B^2$ 个成对差。

@ndarray-broadcasting-3
:::

::: {.col .fig}
@fig:ndarray-broadcast-bug
:::
:::
:::

::: {.slide title="接合张量：连结与堆叠"}
[组合张量]{.kicker}

::: {.cols .vc}
::: {.col}
- **`concatenate` / `cat` 沿一条*已有*的轴相接**（阶不变）：
  - `axis=0` 把行叠起来：$(3, 4) + (3, 4) \to (6, 4)$（合并批量）。
  - `axis=1` 把列接起来：$(3, 4) + (3, 4) \to (3, 8)$（融合特征（feature））。
- **`stack` 创建一条*新*轴**（阶 $+1$）：把两个 $(3, 4)$ 矩阵堆叠起来，在 `axis=0` 上得到 $(2, 3, 4)$，在 `axis=2` 上得到 $(3, 4, 2)$。

@ndarray-concatenation-1
:::

::: {.col .fig}
@fig:ndarray-concat
:::
:::
:::

::: {.slide title="控制内存分配：重新绑定与就地更新" except="jax,tensorflow"}
[内存效率]{.kicker}

::: {.cols .vc}
::: {.col}
- **重新绑定（`Y = Y + X`）：**把 `Y + X` 求值到一块**新缓冲区**里，并重新绑定 `Y`（`id(Y)` 会变；每一份临时量花费 $4\text{ GB}$，对应 $10^9$ 个 `float32` 参数）。
- **就地（`Z[:] = X + Y` 或 `X += Y`）：**直接写入已有的缓冲区（`id` 不变）。用于优化器（optimizer）的步进，绝不要用在反向传播仍然需要的激活值上。

@ndarray-saving-memory-2
:::

::: {.col .fig}
@fig:ndarray-saving-memory
:::
:::
:::

::: {.slide title="控制内存分配：变量与不可变张量" only="tensorflow"}
[内存效率]{.kicker}

::: {.cols .vc}
::: {.col}
- **不可变的 `tf.Tensor`（`Y = Y + X` 或 `X += Y`）：**分配一块新缓冲区，并重新绑定这个 Python 名字（`id` 会变）。
- **可变的 `tf.Variable`（`Z.assign(X + Y)`）：**就地更新可训练参数的缓冲区，而不再分配第二份副本。

@ndarray-saving-memory-2
:::

::: {.col .fig}
@fig:ndarray-saving-memory@tensorflow
:::
:::
:::

::: {.slide title="控制内存分配：不可变数组与 XLA 的缓冲区复用" only="jax"}
[内存效率]{.kicker}

::: {.cols .vc}
::: {.col}
- 在即时执行的 Python 里，`Y = Y + X` 和 `X += Y` 都会分配一个新的 JAX 数组，并重新绑定这个名字（`id` 会变）。
- 在 **`@jax.jit`** 内部，XLA 编译器会融合运算，并在旧值不再存活时自动**捐献（donate）并复用输入缓冲区**。

@ndarray-saving-memory-3
:::

::: {.col .fig}
@fig:ndarray-saving-memory@jax
:::
:::
:::

::: {.slide title="与 NumPy 和 Python 标量的零拷贝互操作" only="pytorch"}
[生态衔接]{.kicker}

::: {.cols .vc}
::: {.col}
- **共享的 CPU 缓冲区（`X.numpy()` / `torch.from_numpy(A)`）：**共享同一块连续的内存缓冲区（**零拷贝**），因此修改 `A` 就会修改 `X` 和 `B`。
- **提取标量（`.item()`、`float()`）：**把只有一个元素的张量转成 Python 数（会触发一次 GPU 与 CPU 的同步屏障，所以日志要隔一段时间再记）。

@ndarray-conversion-to-other-python-objects-3
:::

::: {.col .fig}
@fig:ndarray-numpy-share

@ndarray-conversion-to-other-python-objects-2
:::
:::
:::

::: {.slide title="跨越框架与 NumPy 的边界，并提取标量" only="mxnet,tensorflow"}
[生态衔接]{.kicker}

::: {.cols .vc}
::: {.col}
- **转换成 NumPy（`X.asnumpy()` / `X.numpy()`）：**把缓冲区复制成一个独立的 NumPy `ndarray`，供绘图、pandas 或 SciPy 使用（修改 `A` 不会改变 `X` 和 `B`）。
- **提取标量（`.item()`、`float()`、`int()`）：**把只有一个元素的张量取出成 Python 标量（会等待排队中的 GPU 计算核跑完）。

@ndarray-conversion-to-other-python-objects-1
:::

::: {.col}
@ndarray-conversion-to-other-python-objects-3

@ndarray-conversion-to-other-python-objects-2
:::
:::
:::

::: {.slide title="JAX 中的零拷贝只读 NumPy 视图与标量提取" only="jax"}
[生态衔接]{.kicker}

::: {.cols .vc}
::: {.col}
- **`jax.device_get(X)` / `np.asarray(X)`：**把 JAX 数组转换成 NumPy 的 `ndarray`。在 CPU 上它可能共享内存，因此 JAX 把这个 NumPy 视图标成**只读**，以保住不可变性。
- **提取标量（`.item()`、`float()`、`int()`）：**把只有一个元素的数组取出成 Python 数（会同步主机（host）与设备）。

@ndarray-conversion-to-other-python-objects-1
:::

::: {.col}
@ndarray-conversion-to-other-python-objects-3

@ndarray-conversion-to-other-python-objects-2
:::
:::
:::

::: {.slide title="小结：元数据视图与内存分配"}
[要点]{.kicker}

| 运算 | 例子 | 输出形状 | 内存行为 | 在深度学习中的主要作用 |
| :--- | :--- | :--- | :--- | :--- |
| **改变形状 / 展平** | `images.reshape(-1, 784)` | `(256, 784)` | **视图**（连续时为 $O(1)$）或复制 | 把四维空间张量接到二维线性层 |
| **切片 / 步幅** | `images[:32]`、`X[1:3]` | `(32, 1, 28, 28)` | **零拷贝视图**（$O(1)$） | 微批量（micro-batching）、裁剪（cropping）、带步幅的下采样（subsampling） |
| **广播** | `X + b`（`(3, 4) + (4,)`） | `(3, 4)` | **虚拟步幅 $= 0$** | 逐通道偏置、批量归一化（batch normalization） |
| **收集 / 掩码** | `X[rows, cols]`、`X[mask]` | `(3,)`、`(k,)` | **新缓冲区**（$O(k)$ 复制） | 交叉熵的目标对数概率（log-probability）、过滤 |
| **连结 / 堆叠** | `cat([X, Y], 0)`、`stack` | `(6, 4)`、`(2, 3, 4)` | **新缓冲区**（$O(N)$ 复制） | 特征融合（`axis=1`）、组装小批量 |
| **就地更新** | `X += Y`、`Z[:] = X + Y` | 不变 | **复用缓冲区** | 优化器的参数步进（$W \leftarrow W - \eta \nabla \mathcal{L}$） |
:::
