```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 线性代数（Linear Algebra）
:label:`sec_linear-algebra`

把一个图像小批量（minibatch）除以$255$，只是把每个像素（pixel）各自重缩放一遍；而预测模型（model）必须把几百个乃至几千个输入特征（feature）组合成一项决策。*线性代数*是这种加权组合的数学语言，使我们能用一个紧凑的方程写出一整层（layer）在一个小批量上的前向传播（forward pass），并事先读出它的输出形状（shape）和浮点（floating-point）代价。

考虑一个线性图像分类器（classifier），它把$28 \times 28$的灰度（grayscale）服装图像（:numref:`chap_classification`）分成$10$个类别（category）。把每张照片展平（flatten），得到$28 \times 28 = 784$个像素。把含$256$张展平图像的小批量按行堆成数据矩阵（matrix）$\mathbf{X} \in \mathbb{R}^{256 \times 784}$，把$784$个权重（weight）按$10$个类别分别排成$\mathbf{W} \in \mathbb{R}^{784 \times 10}$的各列，再把$10$个类别偏移（offset）收进$\mathbf{b} \in \mathbb{R}^{10}$（共计$7{,}850$个参数（parameter）），则整个小批量上全部$256 \times 10 = 2{,}560$个类别得分（score）由下式给出

$$\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b},$$

其中$\mathbf{b}$经由广播（broadcasting）加到每一行（:numref:`fig_la_matmul`）。

![线性分类器对一个含256张图像、10个类别的小批量给出的得分。第$i$行是$\mathbf{X}$中的图像$i$，第$j$列是$\mathbf{W}$中类别$j$的权重，二者在得分$o_{ij}$处相遇。](../img/linear-algebra-matmul.svg)
:label:`fig_la_matmul`

本节从标量（scalar）、向量（vector）、矩阵和张量（tensor）讲起，经过归约（reduction）、点积（dot-product）和矩阵乘积（matrix product），一直建立到$\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$，最后以*范数*（norm）和*特征值*（eigenvalue）收束（符号（notation）约定汇总于:numref:`chap_notation`）。

```{.python .input #linear-algebra}
%%tab mxnet
from mxnet import np as mnp, npx
npx.set_np()
```

```{.python .input #linear-algebra}
%%tab pytorch
import torch
```

```{.python .input #linear-algebra}
%%tab tensorflow
import tensorflow as tf
```

```{.python .input #linear-algebra}
%%tab jax
import random
import jax
from jax import numpy as jnp
```

## 标量、向量、矩阵与张量（Scalars, Vectors, Matrices, and Tensors）

我们已在:numref:`sec_ndarray`里创建并重塑过$0^\textrm{th}$、$1^\textrm{st}$、$2^\textrm{nd}$和$4^\textrm{th}$阶（order）数组（array）；这里把每一阶（代码中的`ndim`）配上它的标准数学名称和记号。

### 标量（Scalars）

单个的数称为*标量*，用普通的小写斜体字母表示（$x, y, z$）。写成$x \in \mathbb{R}$，是在说$x$是一个实数。在代码里，标量是形状为空`()`的$0^\textrm{th}$阶张量：

```{.python .input #linear-algebra-scalars}
%%tab mxnet
x = mnp.array(3.0)
x, x.shape
```

```{.python .input #linear-algebra-scalars}
%%tab pytorch
x = torch.tensor(3.0)
x, x.shape
```

```{.python .input #linear-algebra-scalars}
%%tab tensorflow
x = tf.constant(3.0)
x, x.shape
```

```{.python .input #linear-algebra-scalars}
%%tab jax
x = jnp.array(3.0)
x, x.shape
```

### 向量（Vectors）

*向量*是由标量组成的、长度固定的一维数组，其中的标量称为它的*元素*（element）或*分量*（component），向量本身用粗体小写字母表示（$\mathbf{x}, \mathbf{y}, \mathbf{w}$）。我们用$\mathbf{x} \in \mathbb{R}^n$表示一个$n$维实向量，并且默认把它当作*列向量*（column vector）：

$$\mathbf{x} =\begin{bmatrix}x_{1} \\ \vdots \\ x_{n}\end{bmatrix},$$
:eqlabel:`eq_vec_def`

或者行内写成$\mathbf{x} = (x_1, \ldots, x_n)$。在代码里，向量是$1^\textrm{st}$阶张量：

```{.python .input #linear-algebra-vectors-1}
%%tab mxnet
x = mnp.arange(3)
x
```

```{.python .input #linear-algebra-vectors-1}
%%tab pytorch
x = torch.arange(3, dtype=torch.float32)
x
```

```{.python .input #linear-algebra-vectors-1}
%%tab tensorflow
x = tf.range(3, dtype=tf.float32)
x
```

```{.python .input #linear-algebra-vectors-1}
%%tab jax
x = jnp.arange(3, dtype=jnp.float32)
x
```

数学记号使用从1开始的索引（1-based indexing）（$x_1, \ldots, x_n$），而Python使用从0开始的索引（0-based indexing），因此第三个分量$x_3$要通过`x[2]`来访问：

```{.python .input #linear-algebra-vectors-2}
x[2]
```

向量的*维数*（dimensionality）$n$（即分量的个数）由Python的内置函数`len(x)`返回，或者作为它那个一元组形状`x.shape`里唯一的一项：

```{.python .input #linear-algebra-vectors-4}
len(x), x.shape
```

为避免“维（dimension）”在非正式说法里引起混淆，我们把*阶*留给张量的轴（axis）数（`ndim`），把*维数*留给向量的分量个数。

### 矩阵（Matrices）

*矩阵*是$2^\textrm{nd}$阶张量，用粗体大写字母表示（$\mathbf{A}, \mathbf{X}, \mathbf{W}$）。写成$\mathbf{A} \in \mathbb{R}^{m \times n}$，表示有$m$行、$n$列（当$m = n$时，$\mathbf{A}$是*方阵*（square matrix）），元素$a_{ij}$位于第$i$行、第$j$列：

$$\mathbf{A}=\begin{bmatrix} a_{11} & a_{12} & \cdots & a_{1n} \\ a_{21} & a_{22} & \cdots & a_{2n} \\ \vdots & \vdots & \ddots & \vdots \\ a_{m1} & a_{m2} & \cdots & a_{mn} \\ \end{bmatrix}.$$
:eqlabel:`eq_matrix_def`

表格形式的、以及展平之后的小批量矩阵$\mathbf{X} \in \mathbb{R}^{n \times d}$每行存放一个样本（example），每列存放一个特征。下面构造一个$2 \times 3$矩阵`A`：

```{.python .input #linear-algebra-matrices-1}
%%tab mxnet
A = mnp.arange(6).reshape(2, 3)
A
```

```{.python .input #linear-algebra-matrices-1}
%%tab pytorch
A = torch.arange(6, dtype=torch.float32).reshape(2, 3)
A
```

```{.python .input #linear-algebra-matrices-1}
%%tab tensorflow
A = tf.reshape(tf.range(6, dtype=tf.float32), (2, 3))
A
```

```{.python .input #linear-algebra-matrices-1}
%%tab jax
A = jnp.arange(6, dtype=jnp.float32).reshape(2, 3)
A
```

交换矩阵的行与列，就得到它的*转置*（transpose）$\mathbf{A}^\top \in \mathbb{R}^{n \times m}$，满足$[\mathbf{A}^\top]_{ij} = a_{ji}$，在代码里通过`.T`取得：

:begin_tab:`tensorflow`
在TensorFlow中，使用`tf.transpose(A)`。
:end_tab:

```{.python .input #linear-algebra-matrices-2}
%%tab mxnet, pytorch, jax
A.T
```

```{.python .input #linear-algebra-matrices-2}
%%tab tensorflow
tf.transpose(A)
```

若$\mathbf{S} = \mathbf{S}^\top$（$s_{ij} = s_{ji}$对所有$i, j$都成立），则这个方阵是*对称*（symmetric）的：

```{.python .input #linear-algebra-matrices-3}
%%tab mxnet
S = mnp.array([[2.0, 1.0], [1.0, 2.0]])
(S == S.T).all()
```

```{.python .input #linear-algebra-matrices-3}
%%tab pytorch
S = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
(S == S.T).all()
```

```{.python .input #linear-algebra-matrices-3}
%%tab tensorflow
S = tf.constant([[2.0, 1.0], [1.0, 2.0]])
tf.reduce_all(S == tf.transpose(S))
```

```{.python .input #linear-algebra-matrices-3}
%%tab jax
S = jnp.array([[2.0, 1.0], [1.0, 2.0]])
(S == S.T).all()
```

### 高阶张量（Higher-Order Tensors）

具有三个或更多轴的张量用无衬线大写字母表示（$\mathsf{X}, \mathsf{Y}, \mathsf{Z}$）。下面生成一个形状为$(256, 1, 28, 28)$、元素取值在$[0, 1]$中的合成四维图像小批量`images`，并把每张图像展平，得到二维矩阵$\mathbf{X} \in \mathbb{R}^{256 \times 784}$：

```{.python .input #linear-algebra-tensors}
%%tab mxnet
images = mnp.random.uniform(size=(256, 1, 28, 28))
X = images.reshape(256, -1)  # One row of 784 pixels per image
images.shape, X.shape
```

```{.python .input #linear-algebra-tensors}
%%tab pytorch
images = torch.rand(256, 1, 28, 28)
X = images.reshape(256, -1)  # One row of 784 pixels per image
images.shape, X.shape
```

```{.python .input #linear-algebra-tensors}
%%tab tensorflow
images = tf.random.uniform((256, 1, 28, 28))
X = tf.reshape(images, (256, -1))  # One row of 784 pixels per image
images.shape, X.shape
```

```{.python .input #linear-algebra-tensors}
%%tab jax
key = jax.random.key(random.getrandbits(32))  # A new seed on each run
key, subkey = jax.random.split(key)
images = jax.random.uniform(subkey, (256, 1, 28, 28))
X = images.reshape(256, -1)  # One row of 784 pixels per image
images.shape, X.shape
```

## 逐元素运算与归约（Elementwise Operations and Reductions）

### 逐元素运算与Hadamard积（Elementwise Operations and the Hadamard Product）

两个形状相同的矩阵$\mathbf{A}, \mathbf{B} \in \mathbb{R}^{m \times n}$的逐元素（elementwise）乘积，就是它们的*Hadamard积*（Hadamard product）$\mathbf{A} \odot \mathbf{B}$，其元素为$[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$，在代码里用`*`计算：

```{.python .input #linear-algebra-basic-properties-of-tensor-arithmetic-1}
A * A
```

### 沿轴的归约（Reductions Along Axes）
:label:`subsec_lin-alg-reduction`

向`.sum()`传入`axis=0`，是沿行求和，得到由各列之和组成的向量（$\sum_{i=1}^m a_{ij}$）；而`axis=1`是沿列求和，得到由各行之和组成的向量（$\sum_{j=1}^n a_{ij}$）；省去`axis`则把全部元素加起来（:numref:`fig_la_reduce`）：

![$2 \times 3$矩阵的归约。沿轴0求和后每列留下一个和，沿轴1求和后每行留下一个和；被归约掉的轴从形状中消失。加上`keepdims=True`时，行和保持形状$(2, 1)$，于是广播把它们拉伸到三列上，除法`A / sum_A`把每一行缩放到和为1。](../img/linear-algebra-reduce-axes.svg)
:label:`fig_la_reduce`

```{.python .input #linear-algebra-reduction-2}
%%tab mxnet, pytorch, jax
A.sum(), A.sum(axis=0), A.sum(axis=1)
```

```{.python .input #linear-algebra-reduction-2}
%%tab tensorflow
tf.reduce_sum(A), tf.reduce_sum(A, axis=0), tf.reduce_sum(A, axis=1)
```

### 为广播保留被归约的轴（Keeping the Reduced Axis for Broadcasting）
:label:`subsec_lin-alg-non-reduction`

要用各自的行和去归一化（normalization）`A`的每一行（形状`(2, 3)`），`A.sum(axis=1)`（形状`(2,)`）无法对`(2, 3)`做广播，因为尾部维度（trailing dimension）$2$和$3$互相冲突。传入`keepdims=True`会把被归约的轴保留成长度$1$，于是`sum_A`的形状为`(2, 1)`：

```{.python .input #linear-algebra-non-reduction-sum-1}
%%tab mxnet, pytorch, jax
sum_A = A.sum(axis=1, keepdims=True)
sum_A, sum_A.shape
```

```{.python .input #linear-algebra-non-reduction-sum-1}
%%tab tensorflow
sum_A = tf.reduce_sum(A, axis=1, keepdims=True)
sum_A, sum_A.shape
```

:begin_tab:`pytorch`
PyTorch同时接受`dim`/`keepdim`，以及NumPy里的别名`axis`/`keepdims`。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow的张量没有`.sum`或`.mean`方法：请改用`tf.reduce_sum(A, axis=1)`和`tf.reduce_mean(X, axis=1)`。
:end_tab:

因为`sum_A`的形状是`(2, 1)`，相除`A / sum_A`会把每个行和广播到全部三列，使所得$2 \times 3$矩阵的每一行都求和为$1$：

```{.python .input #linear-algebra-non-reduction-sum-2}
A / sum_A
```

在我们这个$256 \times 784$的小批量$\mathbf{X}$上，减去逐像素的列均值（mean）（`axis=0`，形状`(784,)`）可以直接广播，而减去逐图像的行均值（`axis=1`）则需要`keepdims=True`（形状`(256, 1)`）：

```{.python .input #linear-algebra-keeping-reduced-axes-1}
%%tab mxnet, pytorch, jax
col_means = X.mean(axis=0)
row_means = X.mean(axis=1, keepdims=True)
col_means.shape, row_means.shape, (X - row_means).shape
```

```{.python .input #linear-algebra-keeping-reduced-axes-1}
%%tab tensorflow
col_means = tf.reduce_mean(X, axis=0)
row_means = tf.reduce_mean(X, axis=1, keepdims=True)
col_means.shape, row_means.shape, (X - row_means).shape
```

要当心：若$\mathbf{X}$恰好是方阵（$784 \times 784$），在`X - X.mean(axis=1)`里省去`keepdims=True`并不会报错，而是悄悄地从每张图像的第$j$列减去图像$j$的均值（练习:exref:`ex_linear-algebra-shape-prediction`）。

## 乘积（Products）

### 点积（Dot Products）

给定两个向量$\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$，它们的*点积*（或*内积*（inner product））$\mathbf{x}^\top \mathbf{y}$（也写成$\langle \mathbf{x}, \mathbf{y} \rangle$）把对应元素的乘积加起来：

$$\mathbf{x}^\top \mathbf{y} = \sum_{i=1}^{d} x_i y_i.$$

在代码里，我们用框架（framework）的`dot`函数直接计算两个一维向量`x`和`y`的点积：

:begin_tab:`tensorflow`
TensorFlow用`tf.tensordot(x, y, axes=1)`来计算。
:end_tab:

```{.python .input #linear-algebra-dot-products-1}
%%tab mxnet
y = mnp.ones(3)
x, y, mnp.dot(x, y)
```

```{.python .input #linear-algebra-dot-products-1}
%%tab pytorch
y = torch.ones(3)
x, y, torch.dot(x, y)
```

```{.python .input #linear-algebra-dot-products-1}
%%tab tensorflow
y = tf.ones(3)
x, y, tf.tensordot(x, y, axes=1)
```

```{.python .input #linear-algebra-dot-products-1}
%%tab jax
y = jnp.ones(3)
x, y, jnp.dot(x, y)
```

等价地，可以先把`x * y`逐元素相乘，再用`sum`把得到的乘积加起来（返回$\sum_i x_i = 0 + 1 + 2 = 3$，此时$\mathbf{y} = \mathbf{1}$）：

```{.python .input #linear-algebra-dot-products-2}
%%tab mxnet
mnp.sum(x * y)
```

```{.python .input #linear-algebra-dot-products-2}
%%tab pytorch
torch.sum(x * y)
```

```{.python .input #linear-algebra-dot-products-2}
%%tab tensorflow
tf.reduce_sum(x * y)
```

```{.python .input #linear-algebra-dot-products-2}
%%tab jax
jnp.sum(x * y)
```

### 矩阵–向量积（Matrix–Vector Products）

把$\mathbf{A} \in \mathbb{R}^{m \times n}$划分成它的$m$个行向量$\mathbf{a}_1^\top, \ldots, \mathbf{a}_m^\top \in \mathbb{R}^n$，则*矩阵–向量积*$\mathbf{A}\mathbf{x}$（其中$\mathbf{x} \in \mathbb{R}^n$）就是由各行点积组成的$m$维向量（:numref:`fig_la_matvec`）：

$$
\mathbf{A}\mathbf{x}
= \begin{bmatrix}
\mathbf{a}^\top_{1} \\
\vdots \\
\mathbf{a}^\top_m \\
\end{bmatrix}\mathbf{x}
= \begin{bmatrix}
 \mathbf{a}^\top_{1} \mathbf{x}  \\
\vdots\\
 \mathbf{a}^\top_{m} \mathbf{x}\\
\end{bmatrix} \in \mathbb{R}^m.
$$

![矩阵–向量积$\mathbf{A}\mathbf{x}$对$\mathbf{A}$的每一行做一个点积，因此一个$2\times3$矩阵把长度为3的向量映成长度为2的向量。第一行给出$0 \cdot 0 + 1 \cdot 1 + 2 \cdot 2 = 5$。](../img/linear-algebra-matvec.svg)
:label:`fig_la_matvec`

:begin_tab:`mxnet, pytorch, jax`
在Python中，中缀运算符（infix operator）`@`既计算矩阵–向量积，也计算矩阵–矩阵积：
:end_tab:

:begin_tab:`tensorflow`
在TensorFlow中，`@`要求二维矩阵，因此矩阵–向量积使用`tf.linalg.matvec(A, x)`：
:end_tab:

```{.python .input #linear-algebra-matrix-vector-products}
%%tab mxnet, pytorch, jax
A.shape, x.shape, A @ x
```

```{.python .input #linear-algebra-matrix-vector-products}
%%tab tensorflow
A.shape, x.shape, tf.linalg.matvec(A, x).numpy()
```

按列来看，$\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j (\mathbf{A}\mathbf{e}_j)$是$\mathbf{A}$各列的线性组合（linear combination），其中第$j^\textrm{th}$列$\mathbf{A}\mathbf{e}_j$是第$j^\textrm{th}$个标准基向量（standard basis vector）$\mathbf{e}_j$的像。在$\mathbb{R}^2$中，一个$2 \times 2$矩阵把由$\mathbf{e}_1, \mathbf{e}_2$张成的单位正方形映成由其各列张成的平行四边形（:numref:`fig_la_maps`）。

![$2 \times 2$矩阵把单位正方形（虚线）映成由其列$\mathbf{A}\mathbf{e}_1$和$\mathbf{A}\mathbf{e}_2$张成的平行四边形。从左到右：旋转（rotation）$90^\circ$、沿$\mathbf{e}_1$缩放（scaling）2倍并按$1/2$沿$\mathbf{e}_2$缩放，以及剪切（shear）。](../img/mdl-prelim-linear-maps.svg)
:label:`fig_la_maps`

### 矩阵–矩阵积（Matrix–Matrix Products）

给定$\mathbf{A} \in \mathbb{R}^{m \times k}$和$\mathbf{B} \in \mathbb{R}^{k \times n}$，它们的矩阵乘积$\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$的$(i, j)$元素，等于第$i$行（属于$\mathbf{A}$）与第$j$列（属于$\mathbf{B}$）的点积：

$$c_{ij} = \sum_{l=1}^{k} a_{il}\, b_{lj}.$$
:eqlabel:`eq_matmul`

```{.python .input #linear-algebra-matrix-matrix-multiplication}
%%tab mxnet
B = mnp.ones((3, 4))
A @ B
```

```{.python .input #linear-algebra-matrix-matrix-multiplication}
%%tab pytorch
B = torch.ones(3, 4)
A @ B
```

```{.python .input #linear-algebra-matrix-matrix-multiplication}
%%tab tensorflow
B = tf.ones((3, 4))
A @ B
```

```{.python .input #linear-algebra-matrix-matrix-multiplication}
%%tab jax
B = jnp.ones((3, 4))
A @ B
```

现在可以计算我们这个10类线性分类器$\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$，用的是$256 \times 784$的小批量`X`，并沿轴$1$用`argmax`挑出每张图像得分最高的类别：

```{.python .input #linear-algebra-matrix-matrix-products-1}
%%tab mxnet
W = 0.01 * mnp.random.normal(size=(784, 10))  # Column j: category j
b = mnp.zeros(10)                             # Entry j: category j
O = X @ W + b                                 # Row i: image i
O.shape, O.argmax(axis=1).shape
```

```{.python .input #linear-algebra-matrix-matrix-products-1}
%%tab pytorch
W = 0.01 * torch.randn(784, 10)  # Column j: category j
b = torch.zeros(10)              # Entry j: category j
O = X @ W + b                    # Row i: image i
O.shape, O.argmax(dim=1).shape
```

```{.python .input #linear-algebra-matrix-matrix-products-1}
%%tab tensorflow
W = 0.01 * tf.random.normal((784, 10))  # Column j: category j
b = tf.zeros(10)                        # Entry j: category j
O = X @ W + b                           # Row i: image i
O.shape, tf.argmax(O, axis=1).shape
```

```{.python .input #linear-algebra-matrix-matrix-products-1}
%%tab jax
key, subkey = jax.random.split(key)
W = 0.01 * jax.random.normal(subkey, (784, 10))  # Column j: category j
b = jnp.zeros(10)                             # Entry j: category j
O = X @ W + b                                 # Row i: image i
O.shape, O.argmax(axis=1).shape
```

把一个$m \times k$矩阵乘上一个$k \times n$矩阵，就是计算$mn$个长度为$k$的点积，代价为$\approx 2mkn$次浮点运算（FLOPs）（对`X @ W`而言是$2 \times 256 \times 784 \times 10 \approx 4 \times 10^6$次浮点运算，或者是$2n^3$次浮点运算，相对仅仅$3n^2$个内存元素，这是两个$n \times n$矩阵的情形；见:numref:`chap_performance`）。有两种特殊的方阵在线性代数里反复出现：*单位矩阵*（identity matrix）$\mathbf{I} \in \mathbb{R}^{n \times n}$（主对角线上是$1$，其余是$0$），它不改变任何向量（$\mathbf{I}\mathbf{x} = \mathbf{x}$）；以及*逆*（inverse）$\mathbf{A}^{-1}$，它属于可逆（invertible）矩阵$\mathbf{A}$，由$\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$定义（:numref:`subsec_mdl-inverses`）。

后面的模型会一次乘上一整叠矩阵，小批量里的每个样本各对应一个。`@`运算符不用循环就能完成这件事：对轴数多于二的张量，它沿最后两个轴相乘，并在靠前的那些轴上广播（:numref:`subsec_broadcasting`）。在`@`不适用的地方，`einsum`让我们把:eqref:`eq_matmul`里的求和按指标（index）逐个写出来。字符串`'bil,lj->bij'`为每个因子以及结果的各个轴命名，结果里没有出现的指标（这里是`l`）会被求和。我们把`A`的三个倍数堆叠起来，再让它们全都乘以`B`：

```{.python .input #linear-algebra-matrix-matrix-products-2}
%%tab mxnet
As = mnp.stack([A, 2 * A, 3 * A])  # Three 2 x 3 matrices, shape (3, 2, 3)
C = As @ B                         # B is broadcast across the batch
C.shape, (mnp.einsum('bil,lj->bij', As, B) == C).all()
```

```{.python .input #linear-algebra-matrix-matrix-products-2}
%%tab pytorch
As = torch.stack([A, 2 * A, 3 * A])  # Three 2 x 3 matrices, shape (3, 2, 3)
C = As @ B                           # B is broadcast across the batch
C.shape, (torch.einsum('bil,lj->bij', As, B) == C).all()
```

```{.python .input #linear-algebra-matrix-matrix-products-2}
%%tab tensorflow
As = tf.stack([A, 2 * A, 3 * A])  # Three 2 x 3 matrices, shape (3, 2, 3)
C = As @ B                        # B is broadcast across the batch
C.shape, tf.reduce_all(tf.einsum('bil,lj->bij', As, B) == C)
```

```{.python .input #linear-algebra-matrix-matrix-products-2}
%%tab jax
As = jnp.stack([A, 2 * A, 3 * A])  # Three 2 x 3 matrices, shape (3, 2, 3)
C = As @ B                         # B is broadcast across the batch
C.shape, (jnp.einsum('bil,lj->bij', As, B) == C).all()
```

结果里是三个$2 \times 4$的乘积，叠里的每个矩阵各一个，并且`einsum`与`@`在每一个元素上都一致。

## 范数（Norms）
:label:`subsec_lin-algebra-norms`

*范数*度量向量或矩阵的大小。在机器学习（machine learning）里，它既充当*损失函数*（loss function）（度量预测误差$\hat{\mathbf{y}} - \mathbf{y}$），也充当*正则化惩罚*（regularization penalty）（约束权重的大小）。

### 欧几里得长度与夹角（Euclidean Length and Angle）

*$\ell_2$范数*（或*欧几里得范数*（Euclidean norm））对$\mathbf{x} \in \mathbb{R}^n$而言是

$$\|\mathbf{x}\|_2 = \sqrt{\mathbf{x}^\top \mathbf{x}} = \sqrt{\sum_{i=1}^n x_i^2},$$

常简写为$\|\mathbf{x}\|$。对平面上的两个向量$\mathbf{x}, \mathbf{y}$，若其夹角为$\theta$，把余弦定理（law of cosines）$\|\mathbf{x} - \mathbf{y}\|^2 = \|\mathbf{x}\|^2 + \|\mathbf{y}\|^2 - 2\|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$与双线性展开（bilinear expansion）$(\mathbf{x} - \mathbf{y})^\top(\mathbf{x} - \mathbf{y}) = \|\mathbf{x}\|^2 - 2\mathbf{x}^\top\mathbf{y} + \|\mathbf{y}\|^2$等同起来，就得到（:numref:`fig_la_dot`）

$$\mathbf{x}^\top \mathbf{y} = \|\mathbf{x}\| \|\mathbf{y}\| \cos\theta.$$
:eqlabel:`eq_dot_cos`

在任意维数$d$中，我们把:eqref:`eq_dot_cos`倒过来读，用以定义非零向量之间的*余弦相似度*（cosine similarity）：

$$\cos\theta = \frac{\mathbf{x}^\top \mathbf{y}}{\|\mathbf{x}\| \|\mathbf{y}\|},$$
:eqlabel:`eq_cos_sim`

它只依赖于方向，取值从$+1$（同向）经过$0$（正交（orthogonal））直到$-1$（反向）（:numref:`fig_la_cosine`）。

![点积$\mathbf{x}^\top\mathbf{y} = \|\mathbf{x}\|\|\mathbf{y}\|\cos\theta$等于$\mathbf{x}$的长度乘以带符号长度$\|\mathbf{y}\|\cos\theta$，后者是$\mathbf{y}$在经过$\mathbf{x}$的直线上的投影（projection）。](../img/linear-algebra-dot.svg)
:label:`fig_la_dot`

![夹角为$\theta$的两个单位向量：它们的点积等于$\cos\theta$，从$1$（同向）经过$0$（垂直（perpendicular））直到$-1$（反向）。](../img/mdl-prelim-cosine.svg)
:label:`fig_la_cosine`

*柯西–施瓦茨不等式*（Cauchy–Schwarz inequality）保证$|\mathbf{x}^\top\mathbf{y}| \leq \|\mathbf{x}\|\|\mathbf{y}\|$（因此$\cos\theta \in [-1, 1]$）：对单位向量$\mathbf{u} = \mathbf{x}/\|\mathbf{x}\|$和$\mathbf{v} = \mathbf{y}/\|\mathbf{y}\|$，展开$0 \leq \|\mathbf{u} \mp \mathbf{v}\|^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$即得$|\mathbf{u}^\top\mathbf{v}| \leq 1$。

```{.python .input #linear-algebra-dot-products-3}
%%tab mxnet
def cosine(x, y):
    return mnp.dot(x, y) / (mnp.linalg.norm(x) * mnp.linalg.norm(y))

x, y = mnp.array([1.0, 1, 1, 1]), mnp.array([1.0, 1, 1, -1])
cosine(x, y), cosine(2 * x, y), mnp.arccos(cosine(x, y))
```

```{.python .input #linear-algebra-dot-products-3}
%%tab pytorch
def cosine(x, y):
    return torch.dot(x, y) / (torch.linalg.vector_norm(x) *
                              torch.linalg.vector_norm(y))

x, y = torch.tensor([1.0, 1, 1, 1]), torch.tensor([1.0, 1, 1, -1])
cosine(x, y), cosine(2 * x, y), torch.acos(cosine(x, y))
```

```{.python .input #linear-algebra-dot-products-3}
%%tab tensorflow
def cosine(x, y):
    return tf.tensordot(x, y, axes=1) / (tf.norm(x) * tf.norm(y))

x, y = tf.constant([1.0, 1, 1, 1]), tf.constant([1.0, 1, 1, -1])
cosine(x, y).numpy(), cosine(2 * x, y).numpy(), tf.acos(cosine(x, y)).numpy()
```

```{.python .input #linear-algebra-dot-products-3}
%%tab jax
def cosine(x, y):
    return jnp.dot(x, y) / (jnp.linalg.norm(x) * jnp.linalg.norm(y))

x, y = jnp.array([1.0, 1, 1, 1]), jnp.array([1.0, 1, 1, -1])
cosine(x, y), cosine(2 * x, y), jnp.arccos(cosine(x, y))
```

### $\ell_1$范数、$\ell_p$范数与Frobenius范数（The ℓ₁, ℓₚ, and Frobenius Norms）

*$\ell_1$范数*（或*曼哈顿距离*（Manhattan distance））把各分量的绝对值加起来（:numref:`fig_la_norms`）：

$$\|\mathbf{x}\|_1 = \sum_{i=1}^n |x_i|.$$

![$\ell_2$范数（就$\mathbf{x}$而言）是到达$\mathbf{x}$的直线路径长度；$\ell_1$范数是沿网格行走的路径长度。](../img/linear-algebra-norms.svg)
:label:`fig_la_norms`

```{.python .input #linear-algebra-norms-2}
%%tab mxnet
x = mnp.array([3.0, -4.0])
mnp.linalg.norm(x), mnp.abs(x).sum()
```

```{.python .input #linear-algebra-norms-2}
%%tab pytorch
x = torch.tensor([3.0, -4.0])
torch.linalg.vector_norm(x), torch.abs(x).sum()
```

```{.python .input #linear-algebra-norms-2}
%%tab tensorflow
x = tf.constant([3.0, -4.0])
tf.norm(x).numpy(), tf.reduce_sum(tf.abs(x)).numpy()
```

```{.python .input #linear-algebra-norms-2}
%%tab jax
x = jnp.array([3.0, -4.0])
jnp.linalg.norm(x), jnp.abs(x).sum()
```

因为$\ell_2$会把分量平方，而$\ell_1$不会，所以$\ell_1$损失对很大的离群误差（outlier）更稳健，并且$\ell_1$权重惩罚会把权重驱向精确的零（稀疏性（sparsity））。二者都属于*$\ell_p$范数*这一族，$\|\mathbf{x}\|_p = (\sum_{i=1}^n |x_i|^p)^{1/p}$（$p \geq 1$），并且$\|\mathbf{x}\|_\infty = \max_i |x_i|$，这出现在$p \to \infty$时。任何一个合格的范数都满足：（i）绝对齐次性（absolute homogeneity）$\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$，（ii）三角不等式（triangle inequality）$\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$，（iii）正定性（positive definiteness）（$\|\mathbf{x}\| > 0$，只要$\mathbf{x} \neq \mathbf{0}$）。

对一个$m \times n$矩阵$\mathbf{A}$，*Frobenius范数*（Frobenius norm）计算的是$\ell_2$范数，对象是它的$mn$个元素：

$$\|\mathbf{A}\|_\textrm{F} = \sqrt{\sum_{i=1}^m \sum_{j=1}^n a_{ij}^2}.$$

```{.python .input #linear-algebra-norms-3}
%%tab mxnet
mnp.linalg.norm(mnp.ones((4, 9)))
```

```{.python .input #linear-algebra-norms-3}
%%tab pytorch
torch.linalg.matrix_norm(torch.ones(4, 9))
```

```{.python .input #linear-algebra-norms-3}
%%tab tensorflow
tf.norm(tf.ones((4, 9)))
```

```{.python .input #linear-algebra-norms-3}
%%tab jax
jnp.linalg.norm(jnp.ones((4, 9)))
```

:begin_tab:`pytorch`
PyTorch把`torch.linalg.vector_norm`和`torch.linalg.matrix_norm`分开；后者把一个三维张量当作一批二维矩阵。
:end_tab:

## 特征向量与特征值（Eigenvectors and Eigenvalues）
:label:`subsec_lin-alg-eigenvalues`

一个50层的网络反复用矩阵去乘输入向量$\mathbf{x}$时，会发生什么？非零向量$\mathbf{v} \neq \mathbf{0}$是$\mathbf{A} \in \mathbb{R}^{n \times n}$的一个*特征向量*，标量*特征值*为$\lambda$，如果乘以$\mathbf{A}$只是把$\mathbf{v}$缩放、而不旋转：

$$\mathbf{A}\mathbf{v} = \lambda \mathbf{v} \quad \Longrightarrow \quad \mathbf{A}^k\mathbf{v} = \lambda^k\mathbf{v}.$$

对我们的对称矩阵$\mathbf{S} = \left[\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right]$而言，$(1, 1)$是$\lambda = 3$的特征向量，$(-1, 1)$是$\lambda = 1$的特征向量（:numref:`fig_la_eigen`）。

![左：$\mathbf{S}$把单位圆（虚线）映成一个椭圆，椭圆的轴就是它的特征向量，分别被$\lambda = 3$和$\lambda = 1$拉伸，而$\mathbf{e}_1$被转到$\mathbf{S}\mathbf{e}_1 = (2, 1)$。右：$\mathbf{S}^k\mathbf{e}_1$在$k = 0, \ldots, 4$时的方向趋近最大特征值所对应的特征向量$(1, 1)$。](../img/mdl-prelim-eigen.svg)
:label:`fig_la_eigen`

我们用`linalg.eigh`计算实对称矩阵的特征值与单位特征向量：

```{.python .input #linear-algebra-eigenvalues-1}
%%tab mxnet
S = mnp.array([[2.0, 1.0], [1.0, 2.0]])
eigenvalues, eigenvectors = mnp.linalg.eigh(S)
eigenvalues, eigenvectors
```

```{.python .input #linear-algebra-eigenvalues-1}
%%tab pytorch
S = torch.tensor([[2.0, 1.0], [1.0, 2.0]])
eigenvalues, eigenvectors = torch.linalg.eigh(S)
eigenvalues, eigenvectors
```

```{.python .input #linear-algebra-eigenvalues-1}
%%tab tensorflow
S = tf.constant([[2.0, 1.0], [1.0, 2.0]])
eigenvalues, eigenvectors = tf.linalg.eigh(S)
eigenvalues, eigenvectors
```

```{.python .input #linear-algebra-eigenvalues-1}
%%tab jax
S = jnp.array([[2.0, 1.0], [1.0, 2.0]])
eigenvalues, eigenvectors = jnp.linalg.eigh(S)
eigenvalues, eigenvectors
```

根据*谱定理*（spectral theorem）（:numref:`sec_mdl-eigendecompositions`），每一个实对称的$n \times n$矩阵$\mathbf{A}$都有$n$个实特征值，以及一组完备的特征向量标准正交基（orthonormal basis）$\mathbf{v}_1, \ldots, \mathbf{v}_n$。把任意向量展开为$\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$（其中$c_i = \mathbf{v}_i^\top \mathbf{x}$），就得到

$$\mathbf{A}^k \mathbf{x} = \sum_{i=1}^n c_i \lambda_i^k \mathbf{v}_i.$$
:eqlabel:`eq_matrix_power`

随着$k$增大，$|\lambda_i|$最大的那一项居于主导：$\mathbf{A}^k\mathbf{x}$与主特征向量对齐，并且每一步按$\max_i |\lambda_i|$增长（*幂迭代*（power iteration））。对对称矩阵而言，这个增长率也是该矩阵能把任意向量拉伸的最大倍数，即它的*谱范数*（spectral norm）$\|\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \|\mathbf{A}\mathbf{x}\|/\|\mathbf{x}\|$。

```{.python .input #linear-algebra-eigenvalues-2}
%%tab mxnet
v = mnp.array([1.0, 0.0])
for _ in range(10):
    v_prev, v = v, S @ v
growth = mnp.linalg.norm(v) / mnp.linalg.norm(v_prev)
growth, v / mnp.linalg.norm(v)
```

```{.python .input #linear-algebra-eigenvalues-2}
%%tab pytorch
norm = torch.linalg.vector_norm
v = torch.tensor([1.0, 0.0])
for _ in range(10):
    v_prev, v = v, S @ v
growth = norm(v) / norm(v_prev)
growth, v / norm(v)
```

```{.python .input #linear-algebra-eigenvalues-2}
%%tab tensorflow
v = tf.constant([1.0, 0.0])
for _ in range(10):
    v_prev, v = v, tf.linalg.matvec(S, v)
growth = tf.norm(v) / tf.norm(v_prev)
round(float(growth), 4), (v / tf.norm(v)).numpy().round(4)
```

```{.python .input #linear-algebra-eigenvalues-2}
%%tab jax
v = jnp.array([1.0, 0.0])
for _ in range(10):
    v_prev, v = v, S @ v
growth = jnp.linalg.norm(v) / jnp.linalg.norm(v_prev)
growth, v / jnp.linalg.norm(v)
```

回到前面那个50层的思想实验：对$\mathbf{M} = \left[\begin{smallmatrix} 1 & 0.1 \\ 0.1 & 1 \end{smallmatrix}\right]$，它的特征值$\lambda_1 = 1.1$和$\lambda_2 = 0.9$与$1$仅仅相差$10\%$，把两个单位特征向量各乘以$\mathbf{M}$共$50$次，会把第一个放大$1.1^{50} \approx 117.4$倍，把第二个缩小到$0.9^{50} \approx 0.0052$：

```{.python .input #linear-algebra-powers-of-a-matrix-1}
%%tab mxnet
M = mnp.array([[1.0, 0.1], [0.1, 1.0]])
# The eigenvectors (1, 1) and (-1, 1) of M, as columns of length 1
V = mnp.array([[1.0, -1.0], [1.0, 1.0]]) / 2 ** 0.5
for _ in range(50):  # 50 "layers"
    V = M @ V
mnp.linalg.norm(V, axis=0)
```

```{.python .input #linear-algebra-powers-of-a-matrix-1}
%%tab pytorch
M = torch.tensor([[1.0, 0.1], [0.1, 1.0]])
# The eigenvectors (1, 1) and (-1, 1) of M, as columns of length 1
V = torch.tensor([[1.0, -1.0], [1.0, 1.0]]) / 2 ** 0.5
for _ in range(50):  # 50 "layers"
    V = M @ V
torch.linalg.vector_norm(V, dim=0)
```

```{.python .input #linear-algebra-powers-of-a-matrix-1}
%%tab tensorflow
M = tf.constant([[1.0, 0.1], [0.1, 1.0]])
# The eigenvectors (1, 1) and (-1, 1) of M, as columns of length 1
V = tf.constant([[1.0, -1.0], [1.0, 1.0]]) / 2 ** 0.5
for _ in range(50):  # 50 "layers"
    V = M @ V
tf.norm(V, axis=0).numpy()
```

```{.python .input #linear-algebra-powers-of-a-matrix-1}
%%tab jax
M = jnp.array([[1.0, 0.1], [0.1, 1.0]])
# The eigenvectors (1, 1) and (-1, 1) of M, as columns of length 1
V = jnp.array([[1.0, -1.0], [1.0, 1.0]]) / 2 ** 0.5
for _ in range(50):  # 50 "layers"
    V = M @ V
jnp.linalg.norm(V, axis=0)
```

网络的权重矩阵并不对称，而且大多数甚至不是方阵。特征值是否仍然能告诉我们，这样一个矩阵把向量拉伸了多远？并不能。$\mathbf{A} = \left[\begin{smallmatrix} 0 & 2 \\ 0 & 0 \end{smallmatrix}\right]$的两个特征值都是$0$，而且$\mathbf{A}^2 = \mathbf{0}$，然而$\mathbf{A}$把$\mathbf{e}_2$映到$2\mathbf{e}_1$，从而把它的长度变成两倍。由于$\|\mathbf{A}\mathbf{x}\|_2^2 = \mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$，拉伸是由对称矩阵$\mathbf{A}^\top\mathbf{A}$决定的。它的特征值的平方根$\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$，就是$\mathbf{A}$的*奇异值*（singular value），而且每一个矩阵都有奇异值，无论它是不是方阵。我们对$\mathbf{S}$和$\mathbf{A}$计算这些奇异值：

```{.python .input #linear-algebra-eigenvectors-and-eigenvalues-1}
%%tab mxnet
A = mnp.array([[0.0, 2.0], [0.0, 0.0]])  # Both eigenvalues are 0
# The middle output of svd holds the singular values
(mnp.linalg.svd(S)[1], mnp.linalg.svd(A)[1],
 mnp.sqrt(mnp.linalg.eigvalsh(A.T @ A)), mnp.linalg.matrix_rank(A))
```

```{.python .input #linear-algebra-eigenvectors-and-eigenvalues-1}
%%tab pytorch
A = torch.tensor([[0.0, 2.0], [0.0, 0.0]])  # Both eigenvalues are 0
svdvals = torch.linalg.svdvals
(svdvals(S), svdvals(A), torch.linalg.eigvalsh(A.T @ A).sqrt(),
 torch.linalg.matrix_rank(A))
```

```{.python .input #linear-algebra-eigenvectors-and-eigenvalues-1}
%%tab tensorflow
A = tf.constant([[0.0, 2.0], [0.0, 0.0]])  # Both eigenvalues are 0
svdvals = lambda M: tf.linalg.svd(M, compute_uv=False)
(svdvals(S), svdvals(A), tf.sqrt(tf.linalg.eigvalsh(tf.transpose(A) @ A)),
 tf.linalg.matrix_rank(A))
```

```{.python .input #linear-algebra-eigenvectors-and-eigenvalues-1}
%%tab jax
A = jnp.array([[0.0, 2.0], [0.0, 0.0]])  # Both eigenvalues are 0
(jnp.linalg.svdvals(S), jnp.linalg.svdvals(A),
 jnp.sqrt(jnp.linalg.eigvalsh(A.T @ A)), jnp.linalg.matrix_rank(A))
```

对对称的$\mathbf{S}$，奇异值是$3$和$1$（除去舍入），也就是它特征值的绝对值：对对称矩阵，这两个概念是一致的。对$\mathbf{A}$，它们是$2$和$0$，而$\mathbf{A}^\top\mathbf{A}$的特征值按升序给出同样的两个数。最大的奇异值就是任意矩阵的谱范数。非零奇异值的个数是它的*秩*（rank），也就是乘法之后仍然留下来的独立方向的个数；对$\mathbf{A}$而言，这个个数是一。这两件事都来自奇异值分解（singular value decomposition）（:numref:`sec_mdl-svd-low-rank`）。

除非每一层的权重矩阵都让向量长度在平均意义上接近$1$，否则激活（activation）和梯度（gradient）会随着深度按指数*爆炸*（explode）或*消失*（vanish）（:numref:`sec_numerical_stability`）。

## 小结

线性代数把整个小批量上的模型写得紧凑：把$256$张展平的图像堆成$\mathbf{X} \in \mathbb{R}^{256 \times 784}$，就算出全部$2{,}560$个类别得分，算式是$\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$。归约沿指定的轴聚合（`keepdims=True`把该轴保留为长度$1$，以便广播）。点积$\mathbf{x}^\top\mathbf{y} = \sum_i x_i y_i$构成矩阵–向量积$\mathbf{A}\mathbf{x}$和矩阵–矩阵积$\mathbf{A}\mathbf{B}$（代价为$\approx 2mkn$次浮点运算）。范数（$\ell_2$、$\ell_1$、$\ell_p$、Frobenius范数和谱范数）度量向量与矩阵的大小，归一化之后的点积给出余弦相似度$\cos\theta = \mathbf{x}^\top\mathbf{y}/(\|\mathbf{x}\|\|\mathbf{y}\|)$，特征向量（$\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$）则解释了为什么反复做矩阵乘法会把分量按$\lambda^k$缩放。对不对称的矩阵，奇异值用来度量拉伸，其中最大的那个就是谱范数。

## 练习

1. **转置与矩阵乘积。** 证明下列代数恒等式：
    1. 证明矩阵乘积的转置会颠倒各因子的次序：$(\mathbf{A}\mathbf{B})^\top = \mathbf{B}^\top\mathbf{A}^\top$，只要$\mathbf{A}\mathbf{B}$有定义。（利用:eqref:`eq_matmul`写出两边的$(i, j)$元素。）
    1. 证明对*任意*矩形矩阵（rectangular matrix）$\mathbf{X} \in \mathbb{R}^{m \times n}$，乘积$\mathbf{X}\mathbf{X}^\top$总是方阵并且对称（$\mathbf{X}^\top\mathbf{X}$同样如此）。对我们的$256 \times 784$图像小批量$\mathbf{X}$而言，$\mathbf{X}\mathbf{X}^\top$的形状是什么？它的$(i, j)$元素度量的是什么？

:begin_tab:`mxnet, pytorch, jax`
2. [code] **预测归约与广播的形状。** 不运行任何代码，先预测下面每个表达式对形状为$(256, 1, 28, 28)$的`images`和形状为$(256, 784)$的`X`会得到什么形状（或者什么错误），再在代码里核验你的答案：
    1. `len(images)`返回什么？`images.sum(axis=(2, 3))`在`keepdims=False`和`keepdims=True`下的形状分别是什么？二者之中哪一个可以经由广播直接用来除`images`？`images / images.sum(axis=(2, 3), keepdims=True)`计算的是什么？
    1. 在我们的$256 \times 784$矩阵`X`上计算`X - X.mean(axis=1)`会发生什么？`keepdims=True`如何把它修正过来？
    1. 现在假设你的小批量恰好含有$n = 784$张图像，因此`X`是$784 \times 784$的方阵。证明`X - X.mean(axis=1)`会*不引发任何错误*就执行完毕。写出`X - X.mean(axis=1)`的$(i, j)$元素实际上用`X`的元素计算的是什么，并解释为什么方阵上这种悄无声息的广播错误比一个形状错误危险得多。
   :exlabel:`ex_linear-algebra-shape-prediction`
:end_tab:

:begin_tab:`tensorflow`
2. [code] **预测归约与广播的形状。** 不运行任何代码，先预测下面每个表达式对形状为$(256, 1, 28, 28)$（转换为`float32`）的`images`和形状为$(256, 784)$的`X`会得到什么形状（或者什么错误），再在代码里核验你的答案：
    1. `len(images)`返回什么？`tf.reduce_sum(images, axis=(2, 3))`在`keepdims=False`和`keepdims=True`下的形状分别是什么？二者之中哪一个可以经由广播直接用来除`images`？`images / tf.reduce_sum(images, axis=(2, 3), keepdims=True)`计算的是什么？
    1. 在我们的$256 \times 784$矩阵`X`上计算`X - tf.reduce_mean(X, axis=1)`会发生什么？`keepdims=True`如何把它修正过来？
    1. 现在假设你的小批量恰好含有$n = 784$张图像，因此`X`是$784 \times 784$的方阵。证明`X - tf.reduce_mean(X, axis=1)`会*不引发任何错误*就执行完毕。写出`X - tf.reduce_mean(X, axis=1)`的$(i, j)$元素实际上用`X`的元素计算的是什么，并解释为什么方阵上这种悄无声息的广播错误比一个形状错误危险得多。
   :exlabel:`ex_linear-algebra-shape-prediction`
:end_tab:

3. **一组向量彼此能钝到什么程度？** 下面的问题探讨：$k$个向量的全部两两点积能够同时负到什么程度。
    1. 平面上的三个向量$\mathbf{u}, \mathbf{v}, \mathbf{w} \in \mathbb{R}^2$能否同时满足$\mathbf{u}^\top\mathbf{v} < 0$、$\mathbf{v}^\top\mathbf{w} < 0$和$\mathbf{u}^\top\mathbf{w} < 0$？请给出一个具体的数值例子，或者证明这样的向量不存在。
    1. 设有$k \geq 2$个单位向量$\mathbf{u}_1, \ldots, \mathbf{u}_k \in \mathbb{R}^d$（$d \geq k - 1$），它们对称地排列，使得每一对不同的向量都有完全相同的点积$\mathbf{u}_i^\top\mathbf{u}_j = c$（对所有$i \neq j$）。通过展开$0 \leq \|\mathbf{u}_1 + \cdots + \mathbf{u}_k\|_2^2$，证明$c \geq -\frac{1}{k - 1}$。这个界对一个10类分类器中$10$个单位长度的类别模板的两两余弦相似度意味着什么？此时全部$10$个模板都以相等的夹角彼此分开。

    *改编自MIT 18.06，[习题集1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf)，第1.2节习题28。*

1. [code] **跨多个参数张量的范数。** 本节引入的向量范数例程也可以用到更高阶的张量上。
    1. 对一个形状为$(2, 3, 4)$的三维张量，用默认参数计算向量范数，用文字说明它计算的数学公式是什么，并通过手工把各元素平方、求和再开平方根来确认你的答案。
    1. 一个深度神经网络（deep neural network）把它的可学习参数存放在一列阶数与形状各不相同的权重张量和偏置（bias）张量里。在监控训练（training）或裁剪（clipping）梯度（:numref:`sec_rnn-scratch`）时，我们常常需要全部参数拼接成一个巨大向量之后的那一个全局$\ell_2$范数。把这个全局$\ell_2$范数用各个张量自己的范数表示出来，而不把这些张量展平或拼接，并在形状为$(3, 4)$、$(4,)$和$(2, 3, 5)$的三个张量上用代码验证你的公式。

1. **矩阵乘法的结合性与计算代价。** 尽管矩阵乘法是结合的，也就是说在数学上$(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$，给一串矩阵乘积加括号的顺序仍可能使计算代价相差几个数量级。给定$\mathbf{A} \in \mathbb{R}^{1000 \times 50000}$、$\mathbf{B} \in \mathbb{R}^{50000 \times 20}$和$\mathbf{C} \in \mathbb{R}^{20 \times 10000}$，分别计算$(\mathbf{A}\mathbf{B})\mathbf{C}$和$\mathbf{A}(\mathbf{B}\mathbf{C})$两种顺序下的总浮点运算次数，以及中间乘积矩阵的元素个数。两种求值顺序在算术工作量和中间内存上各相差多少倍？

1. [code] **不用循环的两两欧几里得距离矩阵。** ● 给定两组向量，每组$50$个，都位于$\mathbb{R}^8$中，分别作为$\mathbf{X} \in \mathbb{R}^{50 \times 8}$和$\mathbf{Y} \in \mathbb{R}^{50 \times 8}$的行堆叠起来。我们希望算出$50 \times 50$的平方欧几里得距离矩阵$\mathbf{D}$，其中$D_{ij} = \|\mathbf{x}_i - \mathbf{y}_j\|_2^2$，并且不用Python循环：
    1. 先经由三维广播计算$\mathbf{D}$：把$\mathbf{X}$重塑为$(50, 1, 8)$，把$\mathbf{Y}$重塑为$(1, 50, 8)$，相减、平方，并沿最后一轴求和。再经由二次展开计算$\mathbf{D}$，展开式为$\|\mathbf{x}_i - \mathbf{y}_j\|_2^2 = \|\mathbf{x}_i\|_2^2 + \|\mathbf{y}_j\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$，这只需要行范数的归约、二维广播，以及一次矩阵乘法$\mathbf{X}\mathbf{Y}^\top$。验证两个结果在浮点精度内相符。
    1. 当$\mathbf{X}$和$\mathbf{Y}$各自含有$10{,}000$个位于$\mathbb{R}^{128}$中的向量时，三维广播方法必须分配的中间浮点数，与矩阵乘积方法相比多多少？在大规模情形下应该使用哪一种？
    1. 解释为什么$\|\mathbf{x}_i\|_2^2 + \|\mathbf{y}_j\|_2^2 - 2\mathbf{x}_i^\top\mathbf{y}_j$里的浮点舍入偶尔会产生微小的负数（例如$-10^{-7}$），这发生在$\mathbf{x}_i = \mathbf{y}_j$时，并说明在开平方根之前如何把输出钳制（clamp）为非负。

    *改编自Stanford CS231n，[作业1](https://cs231n.github.io/assignments2026/assignment1/)（$k$近邻距离），以及fast.ai的[Deep Learning from the Foundations](https://github.com/fastai/course-v3/blob/master/files/dl-2019/notes/notes-2-8.md)，第8课。*

1. [code] **幂迭代与收敛速率。** ● 实现归一化的幂迭代，反复更新$\mathbf{v}_{k+1} = \mathbf{A}\mathbf{v}_k / \|\mathbf{A}\mathbf{v}_k\|_2$，起点是一个随机单位向量$\mathbf{v}_0$，作用在下面这个$3 \times 3$对称矩阵上

   $$\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 2 & 0 & 4 \\ 3 & 4 & 5 \end{bmatrix}.$$

    1. 记录首次达到的迭代$k$，此时相邻迭代之间的绝对余弦相似度$|\mathbf{v}_k^\top \mathbf{v}_{k-1}|$超过$0.999$。把你收敛得到的向量$\mathbf{v}_k$与`eigh(A)`返回的主特征向量比较，并解释为什么这两个向量可能整体相差一个符号$\pm 1$。
    1. 在每一步测量$\mathbf{v}_k$与真实主特征向量$\mathbf{u}_{\max}$之间夹角的正弦，$\sin\theta_k = \sqrt{1 - (\mathbf{v}_k^\top \mathbf{u}_{\max})^2}$，并计算逐步收缩比$\sin\theta_{k+1} / \sin\theta_k$。利用:eqref:`eq_matrix_power`，把这个渐近比用$\mathbf{A}$的特征值表示出来，并用它解释为什么幂迭代在如此少的步数内就收敛了。
    1. 现在对移位（shift）之后的矩阵$\mathbf{B} = \mathbf{A} - 9\mathbf{I}$做幂迭代。此时幂迭代收敛到$\mathbf{A}$的哪个特征值和哪个特征向量？相邻迭代$\mathbf{v}_k$与$\mathbf{v}_{k+1}$的符号发生了什么？为什么？

    *改编自MIT 18.06，[习题集1](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/22297c2a6dcf06d82e93ee4af115e91a_MIT18_06S10_pset1_s10_soln.pdf)，第2.1节习题29–30。*

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/30)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/31)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/196)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17968)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §1.3]{.kicker}

线性代数：深度学习（deep learning）的计算引擎<br>**张量与对称 · 沿轴归约 · 投影与矩阵乘积 · 范数 · 谱动力学**
:::
:::

::: {.slide title="为什么线性代数驱动深度学习"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性映射与非线性映射交替：**每一个稠密（dense）层、卷积（convolutional）层和注意力（attention）层，都在**线性变换**（linear transformation）（$\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$）和**非线性激活**之间交替。
- **从单个向量到硬件上的批量（batch）：**把$256$张展平的Fashion-MNIST图像堆进$\mathbf{X} \in \mathbb{R}^{256 \times 784}$，把$10$个类别模板放进$\mathbf{W} \in \mathbb{R}^{784 \times 10}$，就在GPU Tensor Core上把$256$次求值作为**一次矩阵乘积**来运行。
- **可预知的形状与代价：**输出形状$(256, 10)$和工作量（$2 \times 256 \times 784 \times 10 \approx 4.0 \times 10^6\text{ FLOPs}$）在执行之前就已经知道。
:::

::: {.col .fig .big}
@fig:linear-algebra-matmul
:::
:::
:::

::: {.slide title="标量、向量，以及维数与张量的阶"}
[基本构件]{.kicker}

::: {.cols .vc}
::: {.col}
- **标量（$x \in \mathbb{R}$）：**形状为空`()`的$0^\textrm{th}$阶张量（例如损失$\mathcal{L}$，或学习率（learning rate）$\eta$）。
- **向量（$\mathbf{x} \in \mathbb{R}^d$）：**形状为`(d,)`的$1^\textrm{st}$阶张量，在数学上当作列向量$\mathbf{x} = [x_1, \ldots, x_d]^\top$。
- **术语陷阱：**向量的**维数**$d$是它沿轴0的长度（`len(x)`），而张量的**阶（rank）**是它的轴数（`ndim`）。一个$784$维的向量是$1^\textrm{st}$阶张量。

@linear-algebra-scalars
:::

::: {.col}
@linear-algebra-vectors-1

@linear-algebra-vectors-4
:::
:::
:::

::: {.slide title="矩阵、转置与对称"}
[二维表示]{.kicker}

::: {.cols .vc}
::: {.col}
- **设计矩阵（design matrix）（$\mathbf{X} \in \mathbb{R}^{n \times d}$）：**第$i$行存放一个样本，第$j$列存放一个特征。
- **转置（$[\mathbf{A}^\top]_{ij} = a_{ji}$）：**把元素沿主对角线反射，使$(m, n) \to (n, m)$。
- **对称（$\mathbf{S} = \mathbf{S}^\top$）：**协方差（covariance）$\frac{1}{n}\mathbf{X}^\top\mathbf{X}$与海森矩阵（Hessian）$\nabla^2 \mathcal{L}$。

@linear-algebra-matrices-2
:::

::: {.col .fig}
@fig:linear-algebra-transpose
:::
:::
:::

::: {.slide title="高阶张量与逐元素（Hadamard）运算"}
[张量与Hadamard积]{.kicker}

::: {.cols .vc}
::: {.col}
- **高阶张量：**三维的词元（token）序列（sequence）`(B, T, d)`，以及四维图像`(256, 1, 28, 28)`，都经由`reshape(256, -1)`展开成二维矩阵。
- **Hadamard积（$\mathbf{A} \odot \mathbf{B}$，`A * B`）：**把对应元素相乘，$[\mathbf{A} \odot \mathbf{B}]_{ij} = a_{ij} b_{ij}$，用于门控（gating）（LSTM、SwiGLU），与矩阵乘积`A @ B`不同。

@linear-algebra-basic-properties-of-tensor-arithmetic-1
:::

::: {.col .fig}
@fig:linear-algebra-hadamard
:::
:::
:::

::: {.slide title="沿轴归约：折叠维度"}
[归约]{.kicker}

::: {.cols .vc}
::: {.col}
- 归约（`.sum()`、`.mean()`）沿选定的轴聚合元素，并且**把该轴从形状中去掉**：
  - **全部轴（`A.sum()`）：**折叠成`(2, 3) -> ()`，也就是一个标量。
  - **沿行向下（`axis=0`）：**$c_j = \sum_{i=1}^m a_{ij}$留下形状为**`(3,)`**的列合计。
  - **跨列（`axis=1`）：**$r_i = \sum_{j=1}^n a_{ij}$留下形状为**`(2,)`**的行合计。

@linear-algebra-reduction-2
:::

::: {.col .fig .big}
@fig:linear-algebra-reduce-axes
:::
:::
:::

::: {.slide title="非归约求和（keepdims=True）与广播归一化"}
[归约 + 广播]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么`A / A.sum(axis=1)`会失败：**用`(2,)`去除`(2, 3)`时会右对齐成`(2, 3)`对`(1, 2)`，尾部维度$3 \neq 2$发生冲突。
- **`keepdims=True`保留长度1（`(2, 1)`）：**此时`A / sum_A`沿列广播，使每一行的和为$1$（**softmax**、**注意力**）。
- **中心化（centering）$\mathbf{X} \in \mathbb{R}^{256 \times 784}$：**逐像素均值（`axis=0`，`(784,)`）直接广播；逐图像均值（`axis=1`，`(256, 1)`）需要`keepdims=True`（**层归一化**（layer normalization, LayerNorm））。
:::

::: {.col}
@linear-algebra-non-reduction-sum-1

@linear-algebra-non-reduction-sum-2
:::
:::
:::

::: {.slide title="点积：加权和与几何投影"}
[内积]{.kicker}

::: {.cols .vc}
::: {.col}
- 给定$\mathbf{x}, \mathbf{y} \in \mathbb{R}^d$，它们的**点积**（内积）把对应坐标的乘积加起来：
  $$\mathbf{x}^\top \mathbf{y} = \langle \mathbf{x}, \mathbf{y} \rangle = \sum_{i=1}^{d} x_i y_i = \|\mathbf{x}\|_2 \|\mathbf{y}\|_2 \cos\theta$$
- **在深度学习中的作用：**单个神经元（neuron）的预激活（pre-activation）$\mathbf{w}^\top \mathbf{x} + b$是一个带偏移的点积；当$w_i \geq 0$且$\sum_i w_i = 1$时，$\mathbf{w}^\top \mathbf{x}$计算的是一个凸（convex）加权平均。

@linear-algebra-dot-products-1
:::

::: {.col .fig}
@fig:linear-algebra-dot

@linear-algebra-dot-products-2
:::
:::
:::

::: {.slide title="余弦相似度与柯西–施瓦茨不等式"}
[高维中的夹角]{.kicker}

::: {.cols .vc}
::: {.col}
- 除以欧几里得长度，就在任意维数$d$上定义了**余弦相似度**：
  $$\cos\theta = \frac{\mathbf{x}^\top \mathbf{y}}{\|\mathbf{x}\|_2 \|\mathbf{y}\|_2} \in [-1, 1]$$
- **尺度不变性（scale invariance）：**重缩放亮度或嵌入（embedding）的幅度（`2 * x`）不会改变$\cos\theta$，因此它成为词元、图像和检索（retrieval）嵌入的主力相似度得分。
- **柯西–施瓦茨（$|\mathbf{x}^\top\mathbf{y}| \leq \|\mathbf{x}\|_2\|\mathbf{y}\|_2$）：**由$0 \leq \|\mathbf{u} \mp \mathbf{v}\|_2^2 = 2 \mp 2\mathbf{u}^\top\mathbf{v}$直接得到，其中$\mathbf{u}, \mathbf{v}$是单位向量。
:::

::: {.col}
![](../img/mdl-prelim-cosine.svg){.nostretch width=100%}

@linear-algebra-dot-products-3
:::
:::
:::

::: {.slide title="矩阵–向量积：特征空间上的线性映射"}
[矩阵–向量积]{.kicker}

::: {.cols .vc}
::: {.col}
- 矩阵$\mathbf{A} \in \mathbb{R}^{m \times n}$定义了一个线性映射（linear map）$\mathbb{R}^n \to \mathbb{R}^m$，有两种互补的看法：
  1. **按行（$m$个并行的点积）：**$[\mathbf{A}\mathbf{x}]_i = \mathbf{a}_i^\top \mathbf{x}$把输入$\mathbf{x}$投影到$m$个行模板的每一个上，这些模板属于$\mathbf{A}$。
  2. **按列（基的组合）：**$\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j \mathbf{a}_{:,j}$构成$\mathbf{A}$各列的线性组合，权重是$\mathbf{x}$的坐标。

@linear-algebra-matrix-vector-products
:::

::: {.col .fig}
@fig:linear-algebra-matvec
:::
:::
:::

::: {.slide title="几何观点：矩阵如何变换空间"}
[线性几何]{.kicker}

![](../img/mdl-prelim-linear-maps.svg){.nostretch width=95% fig-align="center"}

- 因为$\mathbf{A}\mathbf{e}_j$抽出的是第$j^\textrm{th}$列，这一列属于$\mathbf{A}$，这些列表明标准基向量$\mathbf{e}_1, \mathbf{e}_2$落在何处：
  - **旋转、沿轴重新缩放和剪切**把虚线的单位正方形变形成由$\mathbf{A}\mathbf{e}_1$和$\mathbf{A}\mathbf{e}_2$张成的平行四边形。
  - 在神经网络（neural network）的一层又一层里，每个权重矩阵$\mathbf{W}$都在旋转、拉伸并投影特征空间，使缠结在一起的类别变得线性可分（linearly separable）。
:::

::: {.slide title="矩阵–矩阵乘法：把线性层做成批量"}
[矩阵–矩阵积]{.kicker}

::: {.cols .vc}
::: {.col}
- 对$\mathbf{A} \in \mathbb{R}^{m \times k}$和$\mathbf{B} \in \mathbb{R}^{k \times n}$，$\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times n}$（`A @ B`）计算$mn$个长度为$k$的点积：
  $$c_{ij} = \mathbf{a}_i^\top \mathbf{b}_{:,j} = \sum_{l=1}^{k} a_{il}\, b_{lj}$$
- **形状规则：**$(m, k) \times (k, n) \to (m, n)$，内维度$k$必须相符，并且会被收缩掉。

@linear-algebra-matrix-matrix-multiplication
:::

::: {.col}
- **把10类分类器做成批量（$\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$）：**`(256, 784) @ (784, 10) + (10,) -> (256, 10)`一次性算出全部$2{,}560$个logit；沿轴1做`argmax`，就预测出每张图像的类别：

@linear-algebra-matrix-matrix-products-1
:::
:::
:::

::: {.slide title="矩阵乘的计算复杂度与算术强度"}
[系统与浮点运算]{.kicker}

::: {.cols .vc}
::: {.col}
- **浮点运算次数：**乘以$(m, k) \times (k, n)$要计算$mn$个长度为$k$的点积，代价为**$\approx 2mkn\text{ FLOPs}$**。
- **$O(n^2)$字节对上$O(n^3)$次浮点运算：**逐元素运算（$0.33\text{ FLOP/el}$）和单向量的矩阵–向量乘（$2\text{ FLOP/el}$）会因高带宽显存（high-bandwidth memory, HBM）的带宽而吃不饱。
- **为什么要做批量：**把若干向量收进矩阵$\mathbf{X}\mathbf{W}$，把算术强度（arithmetic intensity）提高到$O(n)$（达到$2{,}730\text{ FLOP/el}$，此时$n=4096$），从而使GPU Tensor Core达到饱和。
:::

::: {.col .fig .big}
@fig:linear-algebra-arithmetic-intensity
:::
:::
:::

::: {.slide title="概念检查：预测归约、广播与矩阵乘的形状"}
[检查你的理解]{.kicker}

给定展平后的小批量`X`，形状为`(256, 784)`，以及按行存放、形状为`(10, 784)`的权重矩阵`W_T`：

1. 为什么`X @ W_T`会失败？哪个表达式能算出形状为`(256, 10)`的logit矩阵？
2. `X.sum(axis=0)`和`X.sum(axis=1, keepdims=True)`的形状是什么？
3. 假设一个小批量恰好含有$n = 784$张图像，因此`X`是方阵`(784, 784)`。如果*不加*`keepdims=True`就去计算`X - X.mean(axis=1)`，会发生什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 内维度$784 \neq 10$不匹配；经由**`X @ W_T.T`**做转置，就对齐成`(256, 784) @ (784, 10) -> (256, 10)`。
2. `X.sum(axis=0)`的形状是**`(784,)`**（逐像素的合计）；`X.sum(axis=1, keepdims=True)`的形状是**`(256, 1)`**（逐图像的合计）。
3. **悄无声息的广播错误：**`X.mean(axis=1)`的形状是`(784,)`，它右对齐到`(1, 784)`，于是*从每张图像的像素$j$中减去图像$j$的均值*，并且不报错。
:::
:::

::: {.slide title="向量范数与矩阵范数：度量大小"}
[范数]{.kicker}

::: {.cols .vc}
::: {.col}
- 每一个范数$\|\cdot\|$都满足$\|\alpha\mathbf{x}\| = |\alpha|\|\mathbf{x}\|$、$\|\mathbf{x} + \mathbf{y}\| \leq \|\mathbf{x}\| + \|\mathbf{y}\|$，并且$\|\mathbf{x}\| > 0$，只要$\mathbf{x} \neq \mathbf{0}$：
  - **欧几里得（$\ell_2$）：**$\|\mathbf{x}\|_2 = \sqrt{\sum_i x_i^2}$（对$(3, -4)$，$\|\mathbf{x}\|_2 = 5$）。
  - **曼哈顿（$\ell_1$）：**$\|\mathbf{x}\|_1 = \sum_i |x_i|$（对$(3, -4)$，$\|\mathbf{x}\|_1 = 7$）。
  - **$\ell_p$与Frobenius：**$\|\mathbf{x}\|_p = (\sum_i |x_i|^p)^{1/p}$，$\|\mathbf{A}\|_\textrm{F} = \sqrt{\sum_{i,j} a_{ij}^2}$。

@linear-algebra-norms-2
:::

::: {.col .fig}
@fig:linear-algebra-norms

@linear-algebra-norms-3
:::
:::
:::

::: {.slide title="范数的选择为何重要：离群点、权重衰减与稀疏性"}
[机器学习中的范数]{.kicker}

::: {.cols .vc}
::: {.col}
- **离群点（$\ell_2^2$对$\ell_1$损失）：**在$\mathbf{r} = (1, -1, 1, -1, 10)$上，单个离群点$10$占据**$96\%$**的$\|\mathbf{r}\|_2^2$（斜率是$2r$），相对地只占**$71\%$**的$\|\mathbf{r}\|_1$（斜率有界，为$\pm 1$）。
- **权重衰减（weight decay）（$\frac{\lambda}{2}\|\mathbf{W}\|_\textrm{F}^2$）：**圆形的$\ell_2$球把权重光滑地收向零。
- **稀疏性（$\lambda\|\mathbf{w}\|_1$）：**$\ell_1$菱形那些尖锐的轴向拐角，把无关的权重驱向**精确的零**。
:::

::: {.col .fig .big}
@fig:linear-algebra-norm-outliers-sparsity
:::
:::
:::

::: {.slide title="特征分解（Eigendecomposition）：不变方向与谱定理"}
[特征分解]{.kicker}

::: {.cols .vc}
::: {.col}
- 非零的$\mathbf{v}$是$\mathbf{A} \in \mathbb{R}^{n \times n}$的**特征向量**，对应的**特征值**为$\lambda$，如果$\mathbf{A}\mathbf{v} = \lambda \mathbf{v} \Longrightarrow \mathbf{A}^k \mathbf{v} = \lambda^k \mathbf{v}$。
- **谱定理：**每一个实对称矩阵$\mathbf{S} = \mathbf{S}^\top$都有$n$个**实特征值**，以及一组**标准正交的特征基**（eigenbasis）（`linalg.eigh`）。

@linear-algebra-eigenvalues-1
:::

::: {.col .fig}
![](../img/mdl-prelim-eigen.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="幂迭代与谱范数"}
[反复的矩阵乘法]{.kicker}

::: {.cols .vc}
::: {.col}
- 把任意输入在标准正交特征基中展开为$\mathbf{x} = \sum_{i=1}^n c_i \mathbf{v}_i$，就可以看出反复乘法如何演化：
  $$\mathbf{A}^k \mathbf{x} = \sum_{i=1}^n c_i \lambda_i^k \mathbf{v}_i$$
- **幂迭代：**随着$k$增大，$|\lambda_i|$最大的那一项居于主导，使$\mathbf{A}^k\mathbf{x}$与主特征向量对齐，并且每一步把它的范数拉伸$\max_i |\lambda_i|$倍。
- 对对称的$\mathbf{A}$而言，$\max_i |\lambda_i|$等于**谱范数**$\|\mathbf{A}\|_2 = \max_{\mathbf{x}\neq\mathbf{0}} \|\mathbf{A}\mathbf{x}\|_2 / \|\mathbf{x}\|_2$（最大的拉伸倍数）。
:::

::: {.col}
@linear-algebra-eigenvalues-2
:::
:::
:::

::: {.slide title="深度网络中的谱动力学：爆炸与消失的信号"}
[为什么初始化与归一化重要]{.kicker}

::: {.cols .vc}
::: {.col}
- 跨过$L = 50$层，即便特征值只偏离$10\%$（$\lambda_1 = 1.1$，$\lambda_2 = 0.9$），也会爆炸到$1.1^{50} \approx \mathbf{117.4\times}$，或消失到$0.9^{50} \approx \mathbf{0.0052\times}$。
- 让每一层的拉伸因子（也就是它的奇异值）保持在$1$附近，这正是采用**Xavier/He初始化**（initialization）、**残差连接**（residual connection）和**层归一化**的原因。

@linear-algebra-powers-of-a-matrix-1
:::

::: {.col .fig}
@fig:linear-algebra-spectral-depth
:::
:::
:::

::: {.slide title="小结：线性代数的运算、形状与作用"}
[要点]{.kicker}

| 运算 | 形式 | 形状规则 | 浮点运算次数 | 深度学习中的作用 |
| :--- | :--- | :--- | :--- | :--- |
| **Hadamard积** | $\mathbf{A} \odot \mathbf{B}$ (`A * B`) | $(m, n) \to (m, n)$ | $mn$ | LSTM、SwiGLU与掩码（mask）中的门控 |
| **沿轴归约** | `sum(axis=1, keepdims=True)` | $(m, n) \to (m, 1)$ | $mn$ | softmax归一化、层归一化 |
| **点积与余弦** | $\mathbf{x}^\top\mathbf{y} = \|\mathbf{x}\|_2\|\mathbf{y}\|_2\cos\theta$ | $(d,), (d,) \to ()$ | $2d$ | 神经元的logit、查询（query）–键（key）相似度 |
| **矩阵–向量** | $\mathbf{A}\mathbf{x}$ (`A @ x`) | $(m, n) \times (n,) \to (m,)$ | $2mn$ | 单样本的线性映射 |
| **矩阵–矩阵** | $\mathbf{C} = \mathbf{X}\mathbf{W}$ (`X @ W`) | $(n, k) \times (k, m) \to (n, m)$ | $2nkm$ | 批量的稠密层与注意力层 |
| **范数（$\ell_2, \ell_1, \textrm{F}$）** | $\|\mathbf{x}\|_2, \|\mathbf{x}\|_1, \|\mathbf{W}\|_\textrm{F}$ | 任意张量 $\to ()$ | $2N$ | 均方误差（mean squared error, MSE）/平均绝对误差（mean absolute error, MAE）损失、权重衰减、裁剪 |
| **特征分解** | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v} \Rightarrow \mathbf{A}^k\mathbf{v} = \lambda^k\mathbf{v}$ | $(n, n) \to (\lambda_i, \mathbf{v}_i)$ | $O(n^3)$ | 爆炸与消失的信号、曲率（curvature） |
:::

