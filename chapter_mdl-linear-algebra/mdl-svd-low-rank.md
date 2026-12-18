# 奇异值分解与低秩近似（Singular Value Decomposition and Low-Rank Approximation）
:label:`sec_mdl-svd-low-rank`

在 :numref:`sec_mdl-eigendecompositions` 中，我们看到特征分解（eigendecomposition）如何用一个方阵（square matrix）只会拉伸的方向来描述它，把矩阵（matrix）的幂变成数的简单幂。然而深度学习中的大多数矩阵并不是这样。一个权重矩阵把一种宽度的输入映到另一种宽度的输出，而一个数据矩阵每个样本一行、每个特征（feature）一列。二者都不会被反复作用到自己的输出上，二者也不必是方的。即使一个矩阵*是*方的，特征值（eigenvalue）仍然可能让我们失望。剪切（shear） $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 是*亏损*（defective）的，只有单独一个特征向量（eigenvector）方向，而平面需要两个，并且在 :numref:`sec_mdl-spectra-in-practice` 中我们遇见一个矩阵，它的六次幂把一个向量（vector）拉伸十倍，尽管它的两个特征值都小于 1。我们需要一种对*每一个*矩阵都存在的分解，直接度量拉伸，并告诉我们要用多少个数才能把一个大矩阵近似得好。

一张具体的照片让最后这个要求容易体会。一张猫的灰度照片，$400\times500$ 个像素，不过是一个有 200,000 个数的矩阵。像任何一个矩阵一样，它可以写成秩一（rank-one）块的和，每一块由单独一列与单独一行的外积形成。值得注意的是，只要二十块选得好的块（18,020 个数，即原始数据的 9%）就把这张照片复现出来，相对误差只有 8%（:numref:`fig_mdl-la-eckart-young`）。哪二十块做到这一点，任何其他的二十块能做得更好吗？同一个问题在深度学习中到处出现：它告诉我们一个大模型的微调适配器需要多少参数（parameter），以及一个数据集里哪些方向真正值得保留。

关键的想法是，不再要求单独一组基（basis）同时服务于输入和输出。如果我们允许输入空间有一组标准正交（orthonormal）基，输出空间有另一组标准正交基，那么*每一个*矩阵都化成一串独立的非负拉伸 $\sigma_1\ge\sigma_2\ge\cdots\ge0$。从这一串里，我们可以读出一个矩阵的秩（rank）、它最好的低秩（low-rank）近似、主成分分析（principal component analysis，PCA）、最小二乘（least squares）解，以及一个线性方程组对测量误差有多敏感。回忆 :numref:`sec_linear-algebra` 介绍了度量一个矩阵大小的两种方式：Frobenius 范数 $\|\mathbf{A}\|_F$（分量平方和的平方根）和谱范数（spectral norm） $\|\mathbf{A}\|_2$（$\mathbf{A}$ 能够把一个单位向量拉伸的最大因子）。在本节中，二者都变成奇异值（singular value） $\sigma_i$ 的简单函数。

两个主要结果锚定后面的内容：任何一个矩阵的奇异值分解（singular value decomposition, SVD）的存在性，以及 Eckart–Young 定理，它保证截断这个分解就给出每一个秩的最佳近似。从那里出发，Moore–Penrose 伪逆（Moore–Penrose pseudoinverse）和条件数（condition number）只需要几行就跟着出来。最后一小节把这些工具接到现代深度学习上，第一遍阅读可以跳过。下面所有的数值实验都使用 NumPy；自始至终，$\mathbf{T}$ 表示剪切矩阵，$\mathbf{A}$ 表示一个一般矩阵，除非另有说明。

```{.python .input #svd-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #svd-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #svd-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #svd-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 奇异值分解（The Singular Value Decomposition）

### 分解及其几何（The Factorization and Its Geometry）
:label:`subsec_mdl-svd-rotate-scale-rotate`

在 :numref:`sec_linear-algebra` 中，我们看到对称（symmetric）矩阵 $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 把单位圆（unit circle）映到一个椭圆（ellipse），它的半轴沿着特征向量 $(1,1)$ 与 $(-1,1)$，半长是 3 和 1。值得注意的是，一个*非对称*的矩阵也把单位圆映到一个椭圆（如果矩阵是奇异矩阵（singular matrix），就把它压扁成一段线段），我们很快会证明这一点。差别在于，落到这个椭圆的轴上的正交（orthogonal）输入方向不再是这些轴本身。取而代之的是两套标准正交标架，一套给输入空间，一套给输出空间，而奇异值分解把两者都命名出来。

**定理（奇异值分解）。** 每一个实的 $m\times n$ 矩阵 $\mathbf{A}$ 都可以写成

$$
\mathbf{A} = \mathbf{U}\,\boldsymbol{\Sigma}\,\mathbf{V}^\top,
$$
:eqlabel:`eq_mdl-svd`

其中 $\mathbf{U}\in\mathbb{R}^{m\times m}$ 与 $\mathbf{V}\in\mathbb{R}^{n\times n}$ 是正交的（$\mathbf{U}^\top\mathbf{U}=\mathbf{I}$，$\mathbf{V}^\top\mathbf{V}=\mathbf{I}$），而 $\boldsymbol{\Sigma}\in\mathbb{R}^{m\times n}$ 除了主对角线上的非负分量 $\sigma_1\ge\sigma_2\ge\cdots\ge\sigma_{\min(m,n)}\ge0$ 之外都是零。$\mathbf{V}$ 的列 $\mathbf{v}_i$ 是*右奇异向量*（right singular vector），$\mathbf{U}$ 的列 $\mathbf{u}_i$ 是*左奇异向量*（left singular vector），对角元 $\sigma_i$ 是*奇异值*。

用几何的话说，*每一个*矩阵，无论形状如何，都不过是一次正交变换，接着一次对角拉伸，再接着第二次正交变换。写下 $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$ 并读出第 $i$ 列，就把这个作用一次一个方向说清楚：

$$
\mathbf{A}\mathbf{v}_i = \sigma_i\,\mathbf{u}_i, \qquad i\le\min(m,n).
$$
:eqlabel:`eq_mdl-svd-action`

每一个输入方向 $\mathbf{v}_i$ 被送到对应的输出方向 $\mathbf{u}_i$，并按 $\sigma_i$ 拉伸；当 $n>m$ 时，多出来的输入方向 $\mathbf{v}_{m+1},\ldots,\mathbf{v}_n$ 被塌缩到零。从右向左读 :eqref:`eq_mdl-svd`，把 $\mathbf{A}$ 作用到一个向量 $\mathbf{x}$ 上分三步展开：

1. $\mathbf{V}^\top$ 旋转输入，使每一个右奇异向量 $\mathbf{v}_i$ 对齐到坐标轴 $\mathbf{e}_i$；
2. $\boldsymbol{\Sigma}$ 把第 $i$ 轴按 $\sigma_i$ 拉伸，并且当 $m\ne n$ 时，或者添上零坐标，或者丢掉多余的坐标，以匹配输出维数；
3. $\mathbf{U}$ 旋转被拉伸的轴，使第 $i$ 轴指向 $\mathbf{u}_i$。

这里「旋转」是正交映射的方便简称，它也可以包含一次反射（reflection）。

:numref:`fig_mdl-la-svd-action` 对剪切 $\mathbf{T}$ 说明这三个阶段。它的奇异值是 $\sigma_1=1.618$ 与 $\sigma_2=0.618$；第一个右奇异向量 $\mathbf{v}_1$ 指向 $x$ 轴上方 $58.3^\circ$，而它的像方向 $\mathbf{u}_1$ 指向 $31.7^\circ$。因为输入标架与输出标架不同，$\mathbf{U}\ne\mathbf{V}$。我们将在 :numref:`subsec_mdl-svd-via-ata` 中导出这些确切的数。

![剪切 $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 作用在单位圆上，从左向右读：$\mathbf{V}^\top$ 旋转 $-58.3^\circ$，$\boldsymbol{\Sigma}$ 沿 $x$ 拉伸 $\varphi=1.618$、沿 $y$ 拉伸 $1/\varphi=0.618$，而 $\mathbf{U}$ 旋转 $31.7^\circ$。输入标架 $\{\mathbf{v}_i\}$ 与输出标架 $\{\mathbf{u}_i\}$ 不同。](../img/mdl-la-svd-action.svg)
:label:`fig_mdl-la-svd-action`

在 $n$ 维中，同样的三个阶段把单位球面变成一个椭球（ellipsoid），它的半轴是向量 $\sigma_i\mathbf{u}_i$。如果只有 $r<n$ 个输入方向有正的奇异值，其余 $n-r$ 个方向就塌缩到零，而像是一个平坦的 $r$ 维椭球，躺在 $\mathbf{u}_1,\ldots,\mathbf{u}_r$ 的张成（span）里。

**紧形式与薄形式。** 设 $r$ 是正奇异值的个数（在 :numref:`subsec_mdl-svd-subspaces` 中我们将验证 $r$ 恰好是 $\mathbf{A}$ 的秩）。$\boldsymbol{\Sigma}$ 在前 $r$ 个之后的每一行和每一列都是零，因此与它们配对的奇异向量对这个乘积毫无贡献。丢掉那些零分量，就得到*紧 SVD*（compact SVD） $\mathbf{A}=\mathbf{U}_r\boldsymbol{\Sigma}_r\mathbf{V}_r^\top$，其中 $\mathbf{U}_r\in\mathbb{R}^{m\times r}$ 与 $\mathbf{V}_r\in\mathbb{R}^{n\times r}$ 持有前 $r$ 个奇异向量，而 $\boldsymbol{\Sigma}_r=\operatorname{diag}(\sigma_1,\ldots,\sigma_r)$。在完整形式与紧形式之间坐着*薄 SVD*（thin SVD），这是数值库在被要求时返回的默认约化形式，它在 $\mathbf{U}$ 与 $\mathbf{V}$ 中保留 $\min(m,n)$ 列，并且当 $r<\min(m,n)$ 时仍然记录任何零奇异值。对一个秩为 2 的 $3\times2$ 矩阵，完整因子的形状是 $3\times3$、$3\times2$ 和 $2\times2$，而薄因子的形状是 $3\times2$、$2\times2$ 和 $2\times2$（这里与紧 SVD 相符，因为这个矩阵有列满秩（full column rank））。只要矩阵不是方的，完整形式与薄形式就不同；只要它是秩亏（rank-deficient）的，薄形式与紧形式就不同。:numref:`fig_mdl-la-svd-forms` 画了一个秩为 3 的 $6\times4$ 矩阵，对它三者都不相同。

![一个秩为 $r$ 的 $m\times n$ 矩阵的 SVD 因子的形状，按 $m=6$、$n=4$、$r=3$ 的比例绘制：(a) 完整，(b) 薄，(c) 紧，以及 (d) $r$ 个秩一项的并矢和。$\boldsymbol{\Sigma}$ 对角线上涂实的方块是正奇异值，虚线方块是一个零奇异值。$\mathbf{U}$ 与 $\mathbf{V}^\top$ 的虚线部分只乘 $\boldsymbol{\Sigma}$ 的零，因此每一种更小的形式都丢掉其中一些而不改变乘积。](../img/mdl-la-svd-forms.svg)
:label:`fig_mdl-la-svd-forms`

**并矢和。** 把紧 SVD 按列乘行展开，就把 $\mathbf{A}$ 表达成秩一矩阵的加权和，常常称为*并矢*（dyad）：

$$
\mathbf{A} = \sum_{i=1}^{r} \sigma_i\,\mathbf{u}_i\mathbf{v}_i^\top.
$$
:eqlabel:`eq_mdl-svd-dyadic`

每一项 $\mathbf{u}_i\mathbf{v}_i^\top$ 是一个输出方向与一个输入方向的外积（outer product），按它的奇异值缩放，而这些项已经从最重排到最轻。对剪切，$\mathbf{T}=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top+\varphi^{-1}\,\mathbf{u}_2\mathbf{v}_2^\top$，把矩阵拆成权重为 $1.618$ 的一块和权重为 $0.618$ 的第二块。只保留最重的几块，就是 :numref:`subsec_mdl-eckart-young` 中低秩近似背后的想法。

### 存在性（Existence）
:label:`subsec_mdl-svd-via-ata`

$\sigma_i$、$\mathbf{v}_i$ 和 $\mathbf{u}_i$ 从哪里来，为什么输出方向会是标准正交的？:numref:`subsec_mdl-spectral-theorem` 的谱定理（spectral theorem）保证每一个对称矩阵都有一组特征向量的标准正交基，特征值是实的。我们可以把它用到 *Gram 矩阵*（Gram matrix） $\mathbf{A}^\top\mathbf{A}$ 上，这是 $\mathbf{A}$ 各列之间的点积（dot product）构成的 $n\times n$ 矩阵。这个矩阵是对称的，并且它是半正定（positive semidefinite）的（:numref:`subsec_mdl-psd`），因为对每一个向量 $\mathbf{x}$ 有 $\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}=\|\mathbf{A}\mathbf{x}\|^2\ge0$。

**:eqref:`eq_mdl-svd` 的证明（存在性）。** 由谱定理，$\mathbf{A}^\top\mathbf{A}$ 有一组特征向量的标准正交基 $\mathbf{v}_1,\ldots,\mathbf{v}_n$，特征值为 $\lambda_1\ge\cdots\ge\lambda_n$。每一个特征值都是非负的，因为 $\lambda_i=\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_i=\|\mathbf{A}\mathbf{v}_i\|^2$。定义

$$
\sigma_i = \sqrt{\lambda_i}, \qquad r = \#\{i : \sigma_i > 0\} .
$$

因此奇异值是 Gram 矩阵的特征值的平方根，而 $r$ 数的是正的那些。对每一个 $i\le r$，令 $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$。关键的检验是，这些被推过去的向量自动是标准正交的，这来自 $\mathbf{v}_j$ 是 $\mathbf{A}^\top\mathbf{A}$ 的特征向量，以及这些 $\mathbf{v}_i$ 是标准正交的：

$$
\mathbf{u}_i^\top\mathbf{u}_j
  = \frac{1}{\sigma_i\sigma_j}\,\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\,\mathbf{v}_j
  = \frac{\lambda_j}{\sigma_i\sigma_j}\,\mathbf{v}_i^\top\mathbf{v}_j
  = \frac{\lambda_j}{\sigma_i\sigma_j}\,\delta_{ij}
  = \delta_{ij} .
$$

因此输入标架的标准正交性直接穿过 $\mathbf{A}^\top\mathbf{A}$ 到达输出标架。接下来我们检验维数。因为 $r$ 个标准正交向量 $\mathbf{u}_1,\ldots,\mathbf{u}_r$ 落在 $\mathbb{R}^m$ 里，我们有 $r\le m$，又因为一共有 $n$ 个特征值，$r\le n$；因此 $r\le\min(m,n)$，并且对每一个 $i>r$ 有 $\lambda_i=0$。把 $\mathbf{u}_1,\ldots,\mathbf{u}_r$ 补成 $\mathbb{R}^m$ 的一组标准正交基 $\mathbf{u}_1,\ldots,\mathbf{u}_m$（例如，对任何一种补全做 Gram–Schmidt 正交化）。对 $r<i\le n$，$\|\mathbf{A}\mathbf{v}_i\|^2=\lambda_i=0$，因此 $\mathbf{A}\mathbf{v}_i=\mathbf{0}$。把 $\mathbf{A}\mathbf{V}$ 与 $\mathbf{U}\boldsymbol{\Sigma}$ 逐列比较，$\mathbf{U}\boldsymbol{\Sigma}$ 的第 $i$ 列在 $i\le\min(m,n)$ 时是 $\sigma_i\mathbf{u}_i$（当 $i>r$ 时它为零），在 $i>m$ 时是 $\mathbf{0}$（那里 $\boldsymbol{\Sigma}$ 没有对角元）。在每一种情形，$\mathbf{A}\mathbf{V}$ 的第 $i$ 列都与 $\mathbf{U}\boldsymbol{\Sigma}$ 的第 $i$ 列相符。因此 $\mathbf{A}\mathbf{V}=\mathbf{U}\boldsymbol{\Sigma}$，从右边乘上 $\mathbf{V}^\top=\mathbf{V}^{-1}$，得到 $\mathbf{A}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$。$\blacksquare$

这个证明也是一个做法：把对称矩阵 $\mathbf{A}^\top\mathbf{A}$ 对角化，取平方根得到奇异值，再把特征向量经 $\mathbf{A}$ 映过去，得到左奇异向量。

让我们手工把剪切走一遍，看见每一步如何起作用。对 $\mathbf{T}=\left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$，Gram 矩阵是 $\mathbf{T}^\top\mathbf{T}=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$。它的迹（trace）是 3，行列式（determinant）是 1，因此它的特征多项式（characteristic polynomial）是 $\lambda^2-3\lambda+1$，给出特征值 $(3\pm\sqrt5)/2$。引进黄金比（golden ratio） $\varphi=(1+\sqrt5)/2$，它满足 $\varphi^2=\varphi+1$，这些特征值就干净地化成 $\varphi^2$ 与 $\varphi^{-2}$。因此奇异值是 $\sigma_1=\varphi\approx1.618$ 与 $\sigma_2=1/\varphi\approx0.618$，而它们的乘积是 $1=|\det\mathbf{T}|$。

现在我们找奇异向量。对第一个右奇异向量 $(x,y)$，$(\mathbf{T}^\top\mathbf{T}-\varphi^2\mathbf{I})(x,y)=\mathbf{0}$ 的第一行读成 $(1-\varphi^2)x+y=0$；利用 $\varphi^2-1=\varphi$，得到 $y=\varphi x$，因此 $\mathbf{v}_1\propto(1,\varphi)$。施加 $\mathbf{T}$，得到 $\mathbf{T}(1,\varphi)=(1+\varphi,\varphi)=\varphi\,(\varphi,1)$，因此 $\mathbf{u}_1\propto(\varphi,1)$。两个向量的长度都是 $\sqrt{1+\varphi^2}=\sqrt{\varphi+2}$，给出 $\mathbf{v}_1\approx(0.526,0.851)$，角度为 $\arctan\varphi=58.3^\circ$，以及 $\mathbf{u}_1\approx(0.851,0.526)$，角度为 $31.7^\circ$。第二对由正交性得出，$\mathbf{v}_2=(-\varphi,1)/\sqrt{\varphi+2}$ 与 $\mathbf{u}_2=(-1,\varphi)/\sqrt{\varphi+2}$，而且确实 $\mathbf{T}\mathbf{v}_2=(1-\varphi,1)/\sqrt{\varphi+2}=\varphi^{-1}\mathbf{u}_2$，因为 $(1-\varphi)\varphi=-1$。$\mathbf{V}$ 与 $\mathbf{U}$ 都是旋转 $\mathbf{R}_\theta=\left(\begin{smallmatrix}\cos\theta&-\sin\theta\\\sin\theta&\cos\theta\end{smallmatrix}\right)$，因此剪切分解为

$$
\mathbf{T} = \begin{bmatrix} 1 & 1\\ 0 & 1\end{bmatrix}
= \mathbf{R}_{31.7^\circ}
  \begin{bmatrix} \varphi & 0\\ 0 & 1/\varphi\end{bmatrix}
  \mathbf{R}_{58.3^\circ}^\top .
$$
:eqlabel:`eq_mdl-shear-svd`

几何上，剪切把平面旋转 $-58.3^\circ$，沿 $x$ 轴拉伸 $1.618$、沿 $y$ 轴拉伸 $0.618$，再只转回 $31.7^\circ$。两个角度加起来是 $90^\circ$，因为 $\mathbf{u}_1$ 不过是把 $\mathbf{v}_1$ 的坐标对换，这反映了对称性 $\mathbf{T}^\top=\mathbf{J}\mathbf{T}\mathbf{J}$，其中交换矩阵 $\mathbf{J}=\left(\begin{smallmatrix}0&1\\1&0\end{smallmatrix}\right)$。

NumPy 的 `np.linalg.svd` 与我们的手工计算一致吗？因为奇异向量只确定到符号（:numref:`subsec_mdl-svd-uniqueness`），下面的单元格把剪切存成 `A`，并首先固定符号，使 $\mathbf{u}_1$ 落在第一象限，且 $\mathbf{U}$ 是一个真正的旋转。

```{.python .input #svd-defective-shear}
A = np.array([[1., 1.], [0., 1.]])
U, s, Vt = np.linalg.svd(A)
if U[0, 0] < 0:                         # joint sign choice: u_1 in the first quadrant
    U[:, 0], Vt[0] = -U[:, 0], -Vt[0]
if np.linalg.det(U) < 0:                # joint sign choice: U a rotation (then so is V)
    U[:, 1], Vt[1] = -U[:, 1], -Vt[1]
phi = (1 + np.sqrt(5)) / 2
print('singular values', s.round(4), '  phi, 1/phi', np.array([phi, 1 / phi]).round(4))
print('U =', U.round(3).tolist(), '  Vt =', Vt.round(3).tolist())
print('angles of u_1, v_1 (degrees):', np.degrees(np.arctan2(U[1, 0], U[0, 0])).round(1),
      np.degrees(np.arctan2(Vt[0, 1], Vt[0, 0])).round(1))
print('A v_1 = sigma_1 u_1:', np.allclose(A @ Vt[0], s[0] * U[:, 0]),
      '  sigma_1 sigma_2 =', s.prod().round(6))
```

它相符：库返回 $\varphi$ 与 $1/\varphi$，以及 :eqref:`eq_mdl-shear-svd` 的两个旋转。

同一个构造对长方矩阵原样适用。考虑行是 $(3,1)$、$(1,3)$ 和 $(0,2)$ 的 $3\times2$ 矩阵。它的 Gram 矩阵是 $\left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$，特征值是 $12\pm\sqrt{40}$。下一个单元格直接执行证明的三步（$\mathbf{A}^\top\mathbf{A}$ 的特征向量、平方根，以及 $\mathbf{u}_i=\mathbf{A}\mathbf{v}_i/\sigma_i$），并把结果与 `np.linalg.svd` 比较。

```{.python .input #svd-verify}
A = np.array([[3., 1.], [1., 3.], [0., 2.]])
lam, V = np.linalg.eigh(A.T @ A)
lam, V = lam[::-1], V[:, ::-1]                     # descending order
sigma = np.sqrt(lam)
U = A @ V / sigma                                   # u_i = A v_i / sigma_i
U_lib, s_lib, Vt_lib = np.linalg.svd(A, full_matrices=False)
print('sigma from eigh:', sigma.round(5), '  from svd:', s_lib.round(5))
print('U orthonormal:', np.allclose(U.T @ U, np.eye(2)), '  same U, V up to sign:',
      np.allclose(abs(U), abs(U_lib)), np.allclose(abs(V), abs(Vt_lib.T)))
print('rebuild error:', np.linalg.norm((U * sigma) @ V.T - A).round(12))
```

两条途径都给出 $\sigma_1=\sqrt{12+\sqrt{40}}\approx4.281$ 与 $\sigma_2=\sqrt{12-\sqrt{40}}\approx2.382$。正如证明所承诺的，被推过去的向量 $\mathbf{u}_i$ 是标准正交的，而 $\mathbf{U}$ 与 $\mathbf{V}$ 都与库的输出相符到符号。

### 唯一性与最大的拉伸（Uniqueness and the Largest Stretch）
:label:`subsec_mdl-svd-uniqueness`

一个矩阵的 SVD 是唯一的吗？奇异*值*总是唯一的，因为它们是 $\mathbf{A}^\top\mathbf{A}$ 的特征值的平方根，而 $\mathbf{A}$ 完全决定了这个矩阵。对照之下，奇异*向量*有三种自由：

* 对一个单重（simple）（不重复）的 $\sigma_i>0$，唯一的选择是一次共同的变号 $(\mathbf{u}_i,\mathbf{v}_i)\to(-\mathbf{u}_i,-\mathbf{v}_i)$。两个向量必须一起变号，因为只翻转一边会违反 $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$。
* 对一个重复的奇异值 $\sigma>0$，指标集为 $\mathcal{I}$，列 $\mathbf{V}_{\mathcal I}$ 可以被任何一个大小相符的正交矩阵 $\mathbf{Q}$ 旋转，变成 $\mathbf{V}_{\mathcal I}\mathbf{Q}$，只要 $\mathbf{U}_{\mathcal I}$ 被*同一个* $\mathbf{Q}$ 旋转，以保持 $\mathbf{U}_{\mathcal I}=\mathbf{A}\mathbf{V}_{\mathcal I}/\sigma$。
* 对 $\sigma=0$，零空间（null space）向量 $\mathbf{v}_{r+1},\ldots,\mathbf{v}_n$ 与左零空间（left null space）向量 $\mathbf{u}_{r+1},\ldots,\mathbf{u}_m$ 可以完全独立地旋转，因为它们不出现在并矢和 :eqref:`eq_mdl-svd-dyadic` 里。

这种自由解释了为什么两个数值库，甚至同一个库在两台不同的机器上，都可能对奇异向量返回相反的符号，以及为什么我们的代码单元格在打印向量之前先固定一个符号约定。

除了分解 $\mathbf{A}$，最大的奇异值有一个直接的几何含义：它是 $\mathbf{A}$ 能够把任何一个单位向量拉伸的最大因子，

$$
\sigma_1 = \max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\| = \|\mathbf{A}\|_2 .
$$
:eqlabel:`eq_mdl-sigma1-variational`

这立刻来自 :numref:`subsec_mdl-rayleigh` 关于 Rayleigh 商（Rayleigh quotient）的命题，它说在单位向量 $\mathbf{x}$ 上，一个对称矩阵 $\mathbf{S}$ 的二次型（quadratic form） $\mathbf{x}^\top\mathbf{S}\mathbf{x}$ 由其最大的特征向量最大化，值等于它的最大特征值。取 $\mathbf{S}=\mathbf{A}^\top\mathbf{A}$，我们看到 $\|\mathbf{A}\mathbf{x}\|^2=\mathbf{x}^\top\mathbf{A}^\top\mathbf{A}\mathbf{x}$ 在 $\mathbf{x}=\mathbf{v}_1$ 处被最大化，值为 $\lambda_1=\sigma_1^2$。因此 $\sigma_1$ 恰好是 :numref:`sec_linear-algebra` 中的谱范数 $\|\mathbf{A}\|_2$：对剪切，没有任何单位向量被拉伸超过 $\varphi=1.618$，而 $\mathbf{v}_1$ 达到这个拉伸。其余的奇异值求解同一个最大化问题，只是把先前的右奇异向量排除在外，这个做法称为*紧缩*（deflation）：$\sigma_k=\max\{\|\mathbf{A}\mathbf{x}\| : \|\mathbf{x}\|=1,\ \mathbf{x}\perp\mathbf{v}_1,\ldots,\mathbf{v}_{k-1}\}$。事实上，练习 :exref:`ex_mdl-svd-low-rank-norms-singular-values`a 把这个逻辑倒过来，只从最大拉伸出发构造整个 SVD，而不援引谱定理。

### 奇异值与特征值（Singular Values and Eigenvalues）
:label:`subsec_mdl-svd-eigenvalues`

奇异值与特征值如何关联？把 :eqref:`eq_mdl-svd` 代入两个 Gram 矩阵，并利用 $\mathbf{U}^\top\mathbf{U}=\mathbf{I}$ 与 $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$，得到

$$
\mathbf{A}^\top\mathbf{A} = \mathbf{V}\,\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\,\mathbf{V}^\top,
\qquad
\mathbf{A}\mathbf{A}^\top = \mathbf{U}\,\boldsymbol{\Sigma}\boldsymbol{\Sigma}^\top\,\mathbf{U}^\top .
$$
:eqlabel:`eq_mdl-svd-gram`

两个表达式都是对称的特征分解：右奇异向量是 $\mathbf{A}^\top\mathbf{A}$ 的特征向量，左奇异向量是 $\mathbf{A}\mathbf{A}^\top$ 的特征向量，而平方 $\sigma_i^2$ 是两个 Gram 矩阵共享的非零特征值。当 $\mathbf{A}$ 是对称半正定的时候，它的 SVD 与特征分解重合，且 $\mathbf{U}=\mathbf{V}$。

然而对任何其他矩阵，这两种分解不同，而一个常见的错误是假定奇异值等于特征值的幅度。考虑本章的贯穿矩阵 $\mathbf{A}=\left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$，它的特征值是 $2\pm i$，模（modulus）都是 $\sqrt5\approx2.236$（:numref:`sec_mdl-eigendecompositions`）。它的 Gram 矩阵 $\mathbf{A}^\top\mathbf{A}=\left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$ 的迹是 15、行列式是 25，给出 $\sigma_{1,2}^2=(15\pm5\sqrt5)/2$，因此 $\sigma_{1,2}=(5\pm\sqrt5)/2\approx3.618,\,1.382$，离 $2.236$ 很远。尽管如此，一条干净的恒等式对每一个方阵把两串数联系起来：

$$
|\det\mathbf{A}| = \prod_i \sigma_i = \prod_i |\lambda_i| .
$$

第一个等式成立，因为正交矩阵的行列式是 $\pm1$，第二个等式成立，因为行列式是全部特征值的乘积。对一个 $2\times2$ 矩阵，若它有一对模同为 $|\lambda|$ 的共轭（conjugate）特征值，这就迫使 $|\lambda|=\sqrt{\sigma_1\sigma_2}$；这里确实 $\sqrt{3.618\cdot1.382}=\sqrt5$。这个恒等式也恢复了 :numref:`sec_mdl-linear-maps` 中行列式的体积解释：旋转保持面积，因此对角拉伸 $\boldsymbol{\Sigma}$ 承担全部的面积变化，而我们的贯穿矩阵把单位正方形映到一个面积为 $3.618\cdot1.382=5$ 的平行四边形。

**在实践中计算 SVD。** 尽管我们的存在性证明从 $\mathbf{A}^\top\mathbf{A}$ 构造 SVD，数值库从不构造那个乘积。构造 $\mathbf{A}^\top\mathbf{A}$ 把条件数平方（:numref:`subsec_mdl-condition-number`），这可以在浮点（floating-point）算术里把小的奇异值抹掉。取而代之的是，库直接对 $\mathbf{A}$ 施加正交变换，把它化成双对角（bidiagonal）形式（Golub–Kahan 双对角化），然后再把那个双对角矩阵对角化 :cite:`Golub.Van-Loan.1996`。

### 四个基本子空间（The Four Fundamental Subspaces）
:label:`subsec_mdl-svd-subspaces`

$\mathbf{A}$ 把哪些输入塌缩到零，又能到达哪些输出？在 :numref:`sec_mdl-linear-maps` 中，我们把这些集合称为零空间和列空间（column space），并把秩定义为线性无关（linearly independent）的列的个数。因为 $\mathbf{U}$ 与 $\mathbf{V}$ 可逆（invertible），乘上它们不改变任何维数，因此 $\operatorname{rank}\mathbf{A}=\operatorname{rank}\boldsymbol{\Sigma}$，这不过是非零对角元的个数：

$$
\operatorname{rank}\mathbf{A} = \#\{i : \sigma_i > 0\} = r .
$$
:eqlabel:`eq_mdl-rank-sigma`

换句话说，秩数的是没有塌缩而幸存下来的方向。配上一个舍入（rounding）容差（tolerance）（见下），数奇异值是确定秩在数值上最可靠的方式。它比高斯消元（Gaussian elimination）更贵，但稳定得多：一个扰动（perturbation） $\mathbf{E}$，例如浮点舍入误差，把任何一个奇异值移动的量都不超过 $\|\mathbf{E}\|_2$（:numref:`subsec_mdl-eckart-young` 中的 Weyl 不等式（Weyl's inequality））。因此大奇异值与微小奇异值之间的一道清楚间隙是可以信任的。

更好的是，在指标 $r$ 处把奇异向量分开，就直接从并矢和 :eqref:`eq_mdl-svd-dyadic` 给出 $\mathbf{A}$ 的全部四个基本子空间（subspace）的显式标准正交基：

* $\mathbf{A}$ 的**列空间**（值域）是 $\operatorname{span}\{\mathbf{u}_1,\ldots,\mathbf{u}_r\}$，因为每一个输出 $\mathbf{A}\mathbf{x}=\sum_{i\le r}\sigma_i(\mathbf{v}_i^\top\mathbf{x})\mathbf{u}_i$ 都是这些向量的线性组合，而每一个都经由 $\mathbf{u}_i=\mathbf{A}(\mathbf{v}_i/\sigma_i)$ 被取到。
* $\mathbf{A}$ 的**零空间**是 $\operatorname{span}\{\mathbf{v}_{r+1},\ldots,\mathbf{v}_n\}$，因为按同一个公式，$\mathbf{A}\mathbf{x}=\mathbf{0}$ 成立当且仅当对每一个 $i\le r$ 有 $\mathbf{v}_i^\top\mathbf{x}=0$（这些 $\mathbf{u}_i$ 无关，而这些 $\sigma_i$ 为正），意思是 $\mathbf{x}$ 与 $\mathbf{v}_1,\ldots,\mathbf{v}_r$ 正交。
* **行空间**（row space）（$\mathbf{A}^\top$ 的列空间）是 $\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_r\}$，而**左零空间**（$\mathbf{A}^\top$ 的零空间）是 $\operatorname{span}\{\mathbf{u}_{r+1},\ldots,\mathbf{u}_m\}$，把同样的两个论证用到 $\mathbf{A}^\top=\mathbf{V}\boldsymbol{\Sigma}^\top\mathbf{U}^\top$ 上，它只是把 $\mathbf{u}_i$ 与 $\mathbf{v}_i$ 的角色对换。

这就给任何一个线性映射一幅非常干净的图。输入空间分成两块正交的部分：$r$ 维的行空间，以及 $(n-r)$ 维的零空间。同样，输出空间分成 $r$ 维的列空间和 $(m-r)$ 维的左零空间。在行空间上，$\mathbf{A}$ 把每一个 $\mathbf{v}_i$ 映到 $\sigma_i\mathbf{u}_i$，这是到列空间上的一个单射（one-to-one）双射（bijection）；零空间里的一切都被送到零。

为了在最简单的非平凡情形里看见这一点，考虑 :numref:`sec_mdl-linear-maps` 中的奇异矩阵 $\mathbf{B}=\left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$。它的 Gram 矩阵 $\left(\begin{smallmatrix}20&10\\10&5\end{smallmatrix}\right)$ 的特征值是 25 和 0，因此 $\sigma_1=5$，$\sigma_2=0$，而 $r=1$。四个子空间是由下列向量张成的直线

$$
\mathbf{v}_1=\tfrac{1}{\sqrt5}(2,1),\quad
\mathbf{v}_2=\tfrac{1}{\sqrt5}(-1,2),\quad
\mathbf{u}_1=\tfrac{1}{\sqrt5}(1,2),\quad
\mathbf{u}_2=\tfrac{1}{\sqrt5}(-2,1),
\qquad
\mathbf{B} = 5\,\mathbf{u}_1\mathbf{v}_1^\top .
$$

这里列空间是沿 $\mathbf{u}_1$ 的直线 $y=2x$，左零空间是沿 $\mathbf{u}_2$ 的垂直直线。在输入平面里，零空间是沿 $(1,-2)$ 的直线，垂直于张成行空间的那一行 $(2,1)$。:numref:`fig_mdl-la-svd-subspaces` 说明一般的几何；正如我们将在 :numref:`subsec_mdl-pseudoinverse` 中看到的，伪逆只是把从行空间到列空间的双射倒着跑。

![四个基本子空间。$\mathbf{A}$ 把行空间 $\operatorname{span}\{\mathbf{v}_1,\dots,\mathbf{v}_r\}$ 经由 $\mathbf{v}_i\mapsto\sigma_i\mathbf{u}_i$ 单射地映到列空间 $\operatorname{span}\{\mathbf{u}_1,\dots,\mathbf{u}_r\}$ 上，并把零空间映到零。伪逆 $\mathbf{A}^{+}$（虚线）把这个映射倒着跑，$\sigma_i\mathbf{u}_i\mapsto\mathbf{v}_i$，并把左零空间送到零。](../img/mdl-la-svd-subspaces.svg)
:label:`fig_mdl-la-svd-subspaces`

**数值秩。** 在浮点算术里，一个数学上秩亏的矩阵不能被指望有字面上为零的奇异值；舍入误差通常留下 $\epsilon_{\text{mach}}\sigma_1$ 这个量级的微小值。因此实践中，秩用一个阈值来判定。NumPy 的 `np.linalg.matrix_rank` 数的是高于 $\sigma_1\max(m,n)\,\epsilon_{\text{mach}}$ 的奇异值，这个容差随最大奇异值和矩阵维数自然地缩放。让我们看看一个秩为 2 的 $4\times4$ 矩阵的「零」奇异值实际上是什么样子。

```{.python .input #svd-numerical-rank}
A = np.random.standard_normal((4, 2)) @ np.random.standard_normal((2, 4))   # rank <= 2
s = np.linalg.svd(A, compute_uv=False)
tol = s[0] * max(A.shape) * np.finfo(float).eps
print('singular values:', np.array2string(s, formatter={'float_kind': '{:.1e}'.format}))
print(f'tolerance {tol:.1e};  exact zeros: {(s == 0).sum()};  '
      f'numerical rank: {np.linalg.matrix_rank(A)}')
```

两个奇异值是一的量级，其余两个是纯粹的舍入噪声：$10^{-15}$ 或更小，远低于容差。舍入偶尔会碰巧让其中一个恰好为零，但很少对两个都如此。因此数精确的零会误报秩，而阈值恢复真正的秩 2。

## 低秩近似（Low-Rank Approximation）

### 最佳低秩近似（Best Low-Rank Approximation）
:label:`subsec_mdl-eckart-young`

现在我们可以回到本节开头的猫的照片：该保留哪二十块秩一的部分？并矢和 :eqref:`eq_mdl-svd-dyadic` 已经把 $\mathbf{A}$ 的各块从最重排到最轻，因此自然的候选是保留前 $k$ 项。这就给出*截断 SVD*（truncated SVD），

$$
\mathbf{A}_k = \sum_{i=1}^{k}\sigma_i\,\mathbf{u}_i\mathbf{v}_i^\top .
$$
:eqlabel:`eq_mdl-truncated-svd`

矩阵 $\mathbf{A}_k$ 的秩至多为 $k$，存储它只需要 $k$ 个奇异值、$k$ 个长度为 $m$ 的列，以及 $k$ 个长度为 $n$ 的列，总共 $k(m+n+1)$ 个数，而不是 $mn$ 个。对我们 $k=20$ 的 $400\times500$ 照片，那就是 200,000 个数里的 18,020 个。立刻出现两个问题：近似误差有多大，以及某个更巧妙的秩为 $k$ 的矩阵能否做得更好？

**矩阵范数即奇异值。** 要度量近似误差，我们需要一个矩阵范数。:numref:`sec_linear-algebra` 中的 Frobenius 范数 $\|\mathbf{A}\|_F^2=\sum_{ij}a_{ij}^2$ 把 $\mathbf{A}$ 各列长度的平方加起来，这些正是 $\mathbf{A}^\top\mathbf{A}$ 的对角元；因此 $\|\mathbf{A}\|_F^2=\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$。代入 SVD，并用迹的循环性质（cyclic property）（:numref:`sec_mdl-linear-maps`）把 $\mathbf{V}$ 挪过去，我们得到

$$
\|\mathbf{A}\|_F^2
  = \operatorname{tr}(\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top)
  = \operatorname{tr}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\,\mathbf{V}^\top\mathbf{V})
  = \sum_i \sigma_i^2 .
$$
:eqlabel:`eq_mdl-frobenius-singular`

因此 Frobenius 范数是奇异值平方和的平方根，这立刻告诉我们，从任一侧乘上一个正交矩阵都不会改变它。对剪切，$1+1+0+1=3=\varphi^2+\varphi^{-2}$。与此同时，谱范数不过是最大的奇异值，$\|\mathbf{A}\|_2=\sigma_1$，由 :eqref:`eq_mdl-sigma1-variational` 得出。

两个范数都用奇异值表达之后，我们可以陈述线性代数的中心近似定理。

**定理（Eckart–Young–Mirsky）。** 令 $i>r$ 时 $\sigma_i=0$。对每一个 $k\ge0$，秩至多为 $k$ 的矩阵所能达到的最小谱范数误差是

$$
\min_{\operatorname{rank}\mathbf{B}\le k}\|\mathbf{A}-\mathbf{B}\|_2 = \sigma_{k+1},
$$
:eqlabel:`eq_mdl-eckart-young`

而最小的平方 Frobenius 误差是 $\min_{\operatorname{rank}\mathbf{B}\le k}\|\mathbf{A}-\mathbf{B}\|_F^2=\sum_{i>k}\sigma_i^2$。两个最小值都在截断 SVD $\mathbf{B}=\mathbf{A}_k$ 处达到。

简言之，没有任何秩为 $k$ 的矩阵能在两种范数的任一种里胜过截断 SVD：最佳的秩为 $k$ 的近似所错过的，在谱范数里是它省略的第一个奇异值，在 Frobenius 范数里是全部被省略的奇异值的能量之和。Eckart 与 Young 证明了 Frobenius 情形 :cite:`Eckart.Young.1936`，Mirsky 后来把它推广到每一种在两侧正交乘法下不变的范数 :cite:`Mirsky.1960`。我们先证明谱范数界；Frobenius 界随后干净地从一件额外的材料得出，即 Weyl 不等式，它直接从同一个论证里掉出来。

在写下一般证明之前，想象 $n=3$ 且 $k=1$。任何一个秩一的矩阵 $\mathbf{B}$ 都把整整一个输入平面塌缩到零，而 $\mathbf{A}$ 的前两个右奇异向量张成（span）另一个平面。在 $\mathbb{R}^3$ 里，两个过原点的平面必须至少交于一条直线。沿这条直线，$\mathbf{B}$ 输出零，而 $\mathbf{A}$ 把每一个向量至少拉伸 $\sigma_2$，因此 $\mathbf{A}-\mathbf{B}$ 必须把某个单位向量至少拉伸 $\sigma_2$（:numref:`fig_mdl-la-svd-dimension-count`）。下面的证明只是把这个维数计数搬进 $n$ 维。

![Eckart–Young 在 $n=3$、$k=1$ 时背后的维数计数：平面 $\ker\mathbf{B}$ 与前两个右奇异向量张成的平面必须交于一条直线。在这条直线上 $\mathbf{B}$ 为零，而 $\mathbf{A}$ 仍然至少拉伸 $\sigma_2$。](../img/mdl-la-svd-dimension-count.svg)
:label:`fig_mdl-la-svd-dimension-count`

**证明（谱范数）。** *首先，截断达到 $\sigma_{k+1}$。* 残差（residual） $\mathbf{A}-\mathbf{A}_k=\sum_{i>k}\sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ 已经是紧 SVD 形式，最大奇异值是 $\sigma_{k+1}$，因此由 :eqref:`eq_mdl-sigma1-variational` 有 $\|\mathbf{A}-\mathbf{A}_k\|_2=\sigma_{k+1}$。同样，:eqref:`eq_mdl-frobenius-singular` 给出 $\|\mathbf{A}-\mathbf{A}_k\|_F^2=\sum_{i>k}\sigma_i^2$。

*其次，没有任何秩至多为 $k$ 的矩阵能做得更好。* 若 $k\ge r$，误差为零，没有什么要证，因此假定 $k<r$，并令 $\operatorname{rank}\mathbf{B}\le k$。由秩–零化度（rank–nullity）（:numref:`sec_mdl-linear-maps`），零空间 $\mathcal{K}=\ker\mathbf{B}$ 的维数至少是 $n-k$。与此同时，前 $k+1$ 个右奇异向量的张成 $\mathcal{V}=\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_{k+1}\}$ 的维数是 $k+1$。因为这两个维数加起来超过 $n$，这两个子空间必须共享一个非零向量：

$$
\dim(\mathcal{K}\cap\mathcal{V})
  = \dim\mathcal{K}+\dim\mathcal{V}-\dim(\mathcal{K}+\mathcal{V})
  \ge (n-k) + (k+1) - n = 1 ,
$$

其中等式是两个子空间的维数公式，不等式用了 $\dim(\mathcal{K}+\mathcal{V})\le n$。（要验证维数公式，把 $\mathcal{K}\cap\mathcal{V}$ 的一组基（basis）分别延拓成 $\mathcal{K}$ 的一组基和 $\mathcal{V}$ 的一组基；合起来的向量线性无关，张成 $\mathcal{K}+\mathcal{V}$，个数是 $\dim\mathcal{K}+\dim\mathcal{V}-\dim(\mathcal{K}\cap\mathcal{V})$。）取一个单位向量 $\mathbf{x}\in\mathcal{K}\cap\mathcal{V}$，把它展开成 $\mathbf{x}=\sum_{i\le k+1}c_i\mathbf{v}_i$，且 $\sum_i c_i^2=1$。于是 $\mathbf{B}\mathbf{x}=\mathbf{0}$，再利用 $\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$ 以及这些 $\mathbf{u}_i$ 的标准正交性，

$$
\|\mathbf{A}\mathbf{x}\|^2 = \Bigl\|\sum_{i\le k+1}c_i\sigma_i\mathbf{u}_i\Bigr\|^2
   = \sum_{i\le k+1} c_i^2\sigma_i^2
   \ge \sigma_{k+1}^2 \sum_{i\le k+1} c_i^2
   = \sigma_{k+1}^2 .
$$

因此 $\|\mathbf{A}-\mathbf{B}\|_2\ge\|(\mathbf{A}-\mathbf{B})\mathbf{x}\|=\|\mathbf{A}\mathbf{x}\|\ge\sigma_{k+1}$。$\blacksquare$

这个几何值得用一句话再说一遍：任何一个秩为 $k$ 的竞争者 $\mathbf{B}$ 都必须把前 $k+1$ 个右奇异向量的张成里的至少一个方向湮灭（annihilate），而 $\mathbf{A}$ 把那个张成里的每一个方向至少拉伸 $\sigma_{k+1}$。对 $k=1$ 的剪切 $\mathbf{T}$，截断 $\mathbf{T}_1=\varphi\,\mathbf{u}_1\mathbf{v}_1^\top=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}\varphi&\varphi^2\\1&\varphi\end{smallmatrix}\right)\approx\left(\begin{smallmatrix}0.724&1.171\\0.447&0.724\end{smallmatrix}\right)$ 在两种范数里都错过 $1/\varphi=0.618$（残差的秩是一，因此它的谱范数与 Frobenius 范数重合），而且没有任何秩一矩阵能靠得更近。

要把定理对 Frobenius 范数补完，我们先从刚刚证明的谱范数界里收取一条一般的扰动不等式。

**引理（奇异值的 Weyl 不等式）。** 对任何两个形状相同的矩阵 $\mathbf{X},\mathbf{Y}$，以及满足 $i+j-1\le\min(m,n)$ 的指标 $i,j\ge1$，

$$
\sigma_{i+j-1}(\mathbf{X}+\mathbf{Y})\le\sigma_i(\mathbf{X})+\sigma_j(\mathbf{Y}) .
$$
:eqlabel:`eq_mdl-weyl-singular`

**证明。** 令 $\mathbf{X}_{i-1}$ 与 $\mathbf{Y}_{j-1}$ 是截断 SVD :eqref:`eq_mdl-truncated-svd`（且 $\mathbf{X}_0=\mathbf{0}$）。它们的和 $\mathbf{X}_{i-1}+\mathbf{Y}_{j-1}$ 的秩至多为 $i+j-2$，因此把谱范数下界用到 $\mathbf{X}+\mathbf{Y}$ 上、取 $k=i+j-2$，得到 $\sigma_{i+j-1}(\mathbf{X}+\mathbf{Y})\le\|\mathbf{X}+\mathbf{Y}-\mathbf{X}_{i-1}-\mathbf{Y}_{j-1}\|_2$。由三角不等式（triangle inequality）以及 Eckart–Young 的可达性那一半，右端至多是 $\|\mathbf{X}-\mathbf{X}_{i-1}\|_2+\|\mathbf{Y}-\mathbf{Y}_{j-1}\|_2=\sigma_i(\mathbf{X})+\sigma_j(\mathbf{Y})$。$\blacksquare$

用话说，把 $\mathbf{Y}$ 加到 $\mathbf{X}$ 上，可以把第 $(i+j-1)$ 个奇异值抬到 $\mathbf{X}$ 的第 $i$ 个奇异值之上，但抬高的量至多是 $\sigma_j(\mathbf{Y})$。令 $j=1$，并把不等式用到两个方向，就表明用 $\mathbf{Y}$ 扰动一个矩阵时，任何一个奇异值的移动都不超过 $\|\mathbf{Y}\|_2$ :cite:`Horn.Johnson.2012`；练习 :exref:`ex_mdl-svd-low-rank-weyl-perturbation` 把细节算出来。

**证明（Frobenius 范数）。** 把 Weyl 引理用到 $\mathbf{X}=\mathbf{A}-\mathbf{B}$、$\mathbf{Y}=\mathbf{B}$ 以及 $j=k+1$。因为 $\operatorname{rank}\mathbf{B}\le k$，我们有 $\sigma_{k+1}(\mathbf{B})=0$，这给出对每一个 $i\ge1$ 有 $\sigma_{k+i}(\mathbf{A})\le\sigma_i(\mathbf{A}-\mathbf{B})$。平方并对 $i$ 求和，再应用 :eqref:`eq_mdl-frobenius-singular`，

$$
\|\mathbf{A}-\mathbf{B}\|_F^2=\sum_{i\ge1}\sigma_i(\mathbf{A}-\mathbf{B})^2
  \ge\sum_{i\ge1}\sigma_{k+i}(\mathbf{A})^2=\sum_{j>k}\sigma_j(\mathbf{A})^2 ,
$$

而截断 $\mathbf{A}_k$ 达到这个界。$\blacksquare$

**极小化者的唯一性。** 一个微妙的差别把两种范数分开。在谱范数里，当 $k\ge1$ 且 $\sigma_{k+1}>0$ 时，最佳的秩为 $k$ 的近似从来不是唯一的：对 $\mathbf{A}=\operatorname{diag}(3,2,1)$ 与 $k=1$，每一个满足 $|t|\le1$ 的矩阵 $\mathbf{B}=\operatorname{diag}(3+t,0,0)$ 都给出 $\|\mathbf{A}-\mathbf{B}\|_2=\max(|t|,2,1)=2=\sigma_2$。对照之下，在 Frobenius 范数里，只要 $\sigma_k>\sigma_{k+1}$，或者 $\sigma_{k+1}=0$（此时 $\mathbf{A}_k=\mathbf{A}$），$\mathbf{A}_k$ 就是*唯一的*极小化者 :cite:`Golub.Van-Loan.1996`。这种唯一性是主成分分析用 Frobenius 范数来表述的原因之一，我们接下来就会遇见它。

现在让我们在 $400\times500$ 的猫的照片上检验这个定理。Eckart–Young 把每一次截断的谱误差固定在 $\sigma_{k+1}$，但它不告诉我们一张真实图像的奇异值衰减有多快，也不告诉我们一个自然的秩为 $k$ 的竞争者差多少。下面的单元格加载 `img/cat1.jpg`，用红、绿、蓝的标准亮度（luminance）权重把它转成灰度（grayscale），并用 `np.einsum` 构造截断（它把输入相乘，并对箭头之后被省略的每一个指标求和；因为 `Vt` 的第 $i$ 行是 $\mathbf{v}_i^\top$，`'i,mi,in->mn'` 计算并矢和）。

```{.python .input #mdl-svd-low-rank-rotate-scale-rotate}
img = d2l.plt.imread('../img/cat1.jpg') @ np.array([0.299, 0.587, 0.114])  # 400 x 500
U, s, Vt = np.linalg.svd(img, full_matrices=False)
m, n = img.shape
fro = np.linalg.norm(img)
energy = np.cumsum(s**2) / (s**2).sum()                        # energy kept at each rank
slope = np.polyfit(np.log(np.arange(1, 101)), np.log(s[:100]), 1)[0]
print(f'{m} x {n} = {m * n} numbers;  slope of log sigma_i on log i: {slope:.2f}')
print(f'energy kept at rank 1: {energy[0]:.3f}, at rank 4: {energy[3]:.3f}')
for k in [1, 5, 20, 50]:
    A_k = np.einsum('i,mi,in->mn', s[:k], U[:, :k], Vt[:k])    # first k dyads
    print(f'k={k:2d}: ||A-A_k||_2={np.linalg.norm(img - A_k, 2):6.0f}  '
          f'sigma_{k + 1}={s[k]:6.0f}  rel. err {np.linalg.norm(img - A_k) / fro:.3f}  '
          f'stores {k * (m + n + 1) / (m * n):.1%}')
cols = np.argsort(-np.linalg.norm(img, axis=0))[:20]           # 20 largest columns
C = img[:, cols]
proj = C @ np.linalg.pinv(C) @ img
print(f'projection onto the 20 largest columns: rel. err {np.linalg.norm(img - proj) / fro:.3f}')
```

谱误差在每一个秩上都与 $\sigma_{k+1}$ 相符，正如所保证的，而秩 20 只存储 9% 的数，相对误差是 8%。在 :numref:`fig_mdl-la-eckart-young` 中，这只猫在秩 1 时是一团明亮的模糊，在秩 5 时是一个能认出四只爪子的剪影，到秩 20 时毫无疑问是一只仰躺的猫。左图揭示为什么这么少的块就够了：在前一百个指标上，奇异值大致按幂律（power law）衰减，$\sigma_i\propto i^{-1.1}$。

![一张 $400\times500$ 照片上的 Eckart–Young。左：奇异值大致按幂律下降（双对数（log–log）轴；阴影带标出秩 20 那一幅里保留的二十个）。右：截断 $\mathbf{A}_k$，连同它们的相对 Frobenius 误差，以及它们所存储的原始数字的比例 $k(m+n+1)/mn$。](../img/mdl-la-eckart-young.svg)
:label:`fig_mdl-la-eckart-young`

**能量比。** Frobenius 误差公式给出一条选择 $k$ 的实用规则。秩为 $k$ 的截断所保留的总平方「能量」 $\sum_i\sigma_i^2$ 的比例是

$$
\frac{\sum_{i\le k}\sigma_i^2}{\sum_{i}\sigma_i^2}
  = 1 - \frac{\|\mathbf{A}-\mathbf{A}_k\|_F^2}{\|\mathbf{A}\|_F^2} ,
$$
:eqlabel:`eq_mdl-energy-ratio`

意思是相对 Frobenius 误差是一减去能量比之后的平方根。因此保留 95% 的能量对应于相对误差 $\sqrt{0.05}\approx22\%$，而保留 99% 把误差降到 10%。然而读这个比必须小心。在这张照片上，单是 $\sigma_1^2$ 就占了能量的 89%，因为一幅常数图像的秩是一（所有行相同），而这张照片的平均亮度很大，因此第一个并矢主要抓住的是那个均值。秩 4 已经保留 95% 的能量（相对误差 21%），而一旦我们减去平均像素值，达到 95% 就需要秩 8 而不是 4（我们在 :numref:`subsec_mdl-spectrum-control` 中验证这一点）。始终检查 $\sigma_1$ 是否被一个非零均值主导，或者先减去均值，正如主成分分析所做的那样。

为了看见 Eckart–Young 比一个朴素的秩 20 方案省下多少，单元格的最后几行选出这张照片范数最大的 20 个实际列，并把每一列投影（projection）到它们的张成上（这是 CUR 分解（CUR decomposition）背后的想法，它用矩阵自己的若干行和列的子集来近似矩阵）。它的相对误差是 0.31，几乎比截断 SVD 的 0.08 差四倍。

**截断即去噪。** 压缩不是截断一个 SVD 的唯一理由；去噪（denoising）是另一个。假设一个被观测的 $m\times n$ 矩阵（$m\le n$）由一个低秩信号加上随机噪声组成，$\mathbf{A}=\mathbf{B}+\mathbf{N}$，其中 $\mathbf{N}$ 的元素独立、均值为零、标准差（standard deviation）为 $\sigma_{\text{noise}}$。由 :numref:`subsec_mdl-sample-covariance-mp` 的 Marchenko–Pastur 定律（Marchenko–Pastur law）应用到 $\mathbf{N}\mathbf{N}^\top/n$，一个大的噪声矩阵的奇异值集中在区间 $[(\sqrt n-\sqrt m)\sigma_{\text{noise}},(\sqrt n+\sqrt m)\sigma_{\text{noise}}]$ 里。奇异值明显升到上沿之上的信号分量干净地从噪声主体里突出来，而更弱的分量消失在其中。对噪声水平已知的方阵，Gavish 与 Donoho 证明渐近最优的硬阈值（hard threshold）是 $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}\approx2.309\sqrt n\,\sigma_{\text{noise}}$，略高于噪声边缘 $2\sqrt n\,\sigma_{\text{noise}}$ :cite:`Gavish.Donoho.2014`。练习 :exref:`ex_mdl-svd-low-rank-optimal-hard-threshold` 导出常数 $4/\sqrt3$。

### 主成分分析（Principal Component Analysis）
:label:`subsec_mdl-pca`

假设给定一个数据集，它的样本是 $\mathbf{X}\in\mathbb{R}^{n\times d}$ 的行，有 $n$ 个数据点和 $d$ 个特征。数据里的大部分变化常常只沿着少数几个方向。两个自然的问题出现了：哪一个单位方向抓住数据最大的方差（variance），以及哪一个 $k$ 维仿射子空间（affine subspace）以最小的平方误差近似这些点？令人惊讶的是，两个问题有完全相同的答案，而它不过是中心化数据的截断 SVD。

**中心化。** 先固定任何一个带正交投影（orthogonal projection）算子 $\mathbf{P}$ 的 $k$ 维子空间，并问哪一个偏移 $\mathbf{c}$ 使总的平方重构误差 $\sum_i\|(\mathbf{I}-\mathbf{P})(\mathbf{x}_i-\mathbf{c})\|^2$ 最小。这个目标是 $\mathbf{c}$ 的一个凸（convex）二次函数，它的梯度 $-2(\mathbf{I}-\mathbf{P})\sum_i(\mathbf{x}_i-\mathbf{c})$ 在样本均值（sample mean） $\mathbf{c}=\bar{\mathbf{x}}$ 处为零，与 $\mathbf{P}$ 无关。因此最佳的仿射子空间总是穿过均值，于是我们从*中心化*（centering）数据开始：$\tilde{\mathbf{X}}=\mathbf{X}-\mathbf{1}\bar{\mathbf{x}}^\top$。它的经验协方差（empirical covariance）是对称半正定矩阵 $\mathbf{C}=\tfrac1n\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}}$。（用无偏（unbiased）因子 $\tfrac1{n-1}$ 把每一个特征值同等缩放，既不改变主方向，也不改变它们所解释的方差比例。）

**命题（经由 Rayleigh 商的 PCA）。** 在所有单位向量 $\mathbf{w}$ 上，投影方差 $\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$ 由 $\mathbf{C}$ 的最大特征向量最大化，它就是 $\tilde{\mathbf{X}}$ 的最大右奇异向量 $\mathbf{v}_1$，最大方差是 $\sigma_1^2/n$。

**证明。** 把一个中心化的点投影到 $\mathbf{w}$ 上，得到标量坐标 $\tilde{\mathbf{x}}^\top\mathbf{w}$，它的经验方差是 $\tfrac1n\sum_i(\tilde{\mathbf{x}}_i^\top\mathbf{w})^2=\tfrac1n\|\tilde{\mathbf{X}}\mathbf{w}\|^2=\mathbf{w}^\top\mathbf{C}\mathbf{w}$。由 :numref:`subsec_mdl-rayleigh` 关于 Rayleigh 商的命题，这个二次型由 $\mathbf{C}$ 的最大特征向量最大化，值为 $\lambda_1(\mathbf{C})$。由 :eqref:`eq_mdl-svd-gram`，$\mathbf{C}=\tfrac1n\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$，因此 $\mathbf{C}$ 的特征向量是 $\tilde{\mathbf{X}}$ 的右奇异向量 $\mathbf{v}_i$，它的特征值是 $\sigma_i^2/n$。$\blacksquare$

在与 $\mathbf{v}_1$ 正交的单位向量之中，方差由 $\mathbf{v}_2$ 最大化，继续归纳就给出前 $k$ 个*主方向*（principal direction） $\mathbf{v}_1,\ldots,\mathbf{v}_k$，第 $i$ 个分量解释方差 $\sigma_i^2/n$。现在检查重构误差。把每一个中心化的点投影到 $\operatorname{span}\{\mathbf{v}_1,\ldots,\mathbf{v}_k\}$ 上，对应于把 $\tilde{\mathbf{X}}$ 右乘 $\mathbf{V}_k\mathbf{V}_k^\top$。因为 $\mathbf{V}^\top\mathbf{V}_k$ 选出单位矩阵（identity）的前 $k$ 列，

$$
\tilde{\mathbf{X}}\mathbf{V}_k\mathbf{V}_k^\top
  = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top\mathbf{V}_k\mathbf{V}_k^\top
  = \mathbf{U}_k\boldsymbol{\Sigma}_k\mathbf{V}_k^\top
  = \tilde{\mathbf{X}}_k .
$$

因此投影到前 $k$ 个主方向上，与取中心化数据的秩为 $k$ 的截断 SVD 完全相同。由 Frobenius 范数下的 Eckart–Young，没有任何其他投影，事实上没有任何其他秩为 $k$ 的矩阵，能以更小的平方误差重构这些中心化的点。被丢掉的方差 $\sum_{i>k}\sigma_i^2/n$ 等于平均平方重构误差，而解释方差比不过是 $\tilde{\mathbf{X}}$ 的能量比 :eqref:`eq_mdl-energy-ratio`。

:numref:`fig_mdl-la-pca` 显示一朵 300 个点的云，沿旋转了 $\pi/5=36^\circ$ 的轴的标准差是 3 和 0.8，连同它的两条主轴。在总体（population）里，第一个方向持有方差的 $9/9.64\approx93.4\%$，并与长轴对齐。下面的单元格检查 300 个点的有限样本把这些值恢复得有多准。

![一朵中心在 $(1,0.6)$ 的 300 个点的云，沿旋转了 $36^\circ$ 的轴的标准差是 3 和 0.8，以及从均值画出的主轴，每一条长两个标准差 $2\sigma_i/\sqrt{n}$。第一条轴指向方差最大的方向。](../img/mdl-la-pca.svg)
:label:`fig_mdl-la-pca`

```{.python .input #svd-pca}
theta = np.pi / 5
rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
X = np.random.standard_normal((300, 2)) * np.array([3.0, 0.8]) @ rot.T   # the cloud
Xc = X - X.mean(0)
U, s, Vt = np.linalg.svd(Xc, full_matrices=False)
X1 = np.outer(U[:, 0] * s[0], Vt[0])                                    # rank-1 reconstruction
print('explained-variance ratio:', (s**2 / (s**2).sum()).round(3), ' (population 0.934, 0.066)')
print('angle of v_1 to the long axis:',
      np.degrees(np.arccos(abs(Vt[0] @ rot[:, 0]))).round(1), 'degrees')
print('mean squared rank-1 error:', (((Xc - X1)**2).sum() / 300).round(4),
      '  sigma_2^2 / n:', (s[1]**2 / 300).round(4))
```

在各次随机抽取上，第一个主方向大约解释方差的 91% 到 95%，并落在真实长轴的几度之内。然而如果我们忘记中心化数据，一旦均值的偏移超过点的散布，第一个奇异向量就摆向这朵云的均值；它随后描述的是这朵云*坐在哪里*，而不是它*如何变化*。练习 :exref:`ex_mdl-svd-low-rank-centering-pca` 把这个效应量化。

## 用 SVD 解线性方程组（Solving Linear Systems with the SVD）

### 伪逆与最小二乘（The Pseudoinverse and Least Squares）
:label:`subsec_mdl-pseudoinverse`

一个方程比未知数多的线性方程组 $\mathbf{A}\mathbf{x}=\mathbf{b}$ 一般没有精确解，而一个方程比未知数少的方程组有无穷多个解。在两种情形里，我们寻找 :numref:`sec_mdl-geometry-linear-algebraic-ops` 中引入的最小二乘解（把目标写成 $\mathbf{b}$ 而不是 $\mathbf{y}$），

$$
\min_{\mathbf{x}} \|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2 ,
$$

而每当多个 $\mathbf{x}$ 达到同一个最小残差，我们就选择范数最小的那一个。

先考虑最简单的欠定（underdetermined）例子：两个未知数的一个方程，$x_1+x_2=2$。它的解构成整条直线，残差在直线上处处为零。我们该挑直线上的哪一个点？这里 $\mathbf{A}=(1\;\;1)$，它有一个非零奇异值 $\sigma_1=\sqrt2$，右奇异向量 $\mathbf{v}_1=(1,1)/\sqrt2$，以及 $u_1=1$。这个方程把 $\mathbf{x}$ 沿 $\mathbf{v}_1$ 的坐标固定为 $\sqrt2$，而沿零空间方向 $\mathbf{v}_2=(1,-1)/\sqrt2$ 的坐标完全不影响残差。把那个自由坐标设为零，得到 $(1,1)$，即从原点到这条直线的垂足，范数是 $\sqrt2$；每一个其他解 $(1+t,1-t)$ 的平方范数都严格更大，是 $2+2t^2$（:numref:`fig_mdl-la-min-norm`）。

![一个方程、两个未知数的最小二乘。直线上的每一个点都解 $x_1+x_2=2$；伪逆返回离原点最近的那一个，即垂足。](../img/mdl-la-min-norm.svg)
:label:`fig_mdl-la-min-norm`

一般的规则只是把每一个非零奇异值取倒数，并把正交因子转置（transpose）。$\mathbf{A}$ 的 *Moore–Penrose 伪逆*是

$$
\mathbf{A}^{+} = \mathbf{V}\boldsymbol{\Sigma}^{+}\mathbf{U}^\top,
\qquad
\boldsymbol{\Sigma}^{+}_{ii} = \begin{cases} 1/\sigma_i & \sigma_i>0,\\ 0 & \sigma_i=0,\end{cases}
$$
:eqlabel:`eq_mdl-pseudoinverse`

其中 $\boldsymbol{\Sigma}^{+}$ 的形状是 $n\times m$，即 $\boldsymbol{\Sigma}$ 的转置形状。几何上，$\mathbf{A}^{+}$ 把每一次能够倒过来的拉伸倒过来，并把左零空间送到零。对剪切，$\mathbf{T}^{+}=\mathbf{T}^{-1}=\left(\begin{smallmatrix}1&-1\\0&1\end{smallmatrix}\right)$；对 $\mathbf{A}=(1\;\;1)$，$\mathbf{A}^{+}=\mathbf{v}_1\sigma_1^{-1}u_1=(\tfrac12,\tfrac12)^\top$，因此 $\mathbf{A}^{+}\cdot2=(1,1)$。

**命题（最小范数最小二乘）。** 在 $\|\mathbf{A}\mathbf{x}-\mathbf{b}\|$ 的全部极小化者中，范数最小的那唯一一个是 $\hat{\mathbf{x}}=\mathbf{A}^{+}\mathbf{b}$。

**证明。** 换到奇异基，令 $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$，$\mathbf{c}=\mathbf{U}^\top\mathbf{b}$。因为 $\mathbf{U}$ 正交，它保持欧几里得范数（Euclidean norm），因此

$$
\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2
   = \|\mathbf{U}^\top(\mathbf{A}\mathbf{x}-\mathbf{b})\|^2
   = \|\boldsymbol{\Sigma}\mathbf{y}-\mathbf{c}\|^2
   = \sum_{i\le r}(\sigma_i y_i - c_i)^2 + \sum_{i> r} c_i^2 .
$$

旋转进奇异基，把方程组解耦成独立的标量方程。第一个和逐项最小化，办法是对 $i\le r$ 令 $y_i=c_i/\sigma_i$。第二个和是一个固定的常数，即 $\mathbf{b}$ 在列空间之外的分量，没有任何 $\mathbf{x}$ 的选择能减小它。与此同时，$i>r$ 的坐标 $y_i$ 根本不进入残差，而因为 $\|\mathbf{x}\|=\|\mathbf{y}\|$，把它们设为零就给出范数最小的唯一极小化者。那个选择是 $\mathbf{y}=\boldsymbol{\Sigma}^{+}\mathbf{c}$，翻译回去就是 $\hat{\mathbf{x}}=\mathbf{V}\boldsymbol{\Sigma}^{+}\mathbf{U}^\top\mathbf{b}=\mathbf{A}^{+}\mathbf{b}$。$\blacksquare$

在奇异基里，最小化残差与最小化范数管辖完全不相交的坐标（$i\le r$ 对 $i>r$），因此两个目标同时达到。当 $\mathbf{A}$ 是方的并且可逆时，每一个 $\sigma_i$ 都为正，而 $\mathbf{A}^{+}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top=\mathbf{A}^{-1}$。然而同一个公式也暴露最小二乘的主要危险：除以一个微小的 $\sigma_i$，就把 $\mathbf{b}$ 沿 $\mathbf{u}_i$ 的任何噪声乘上 $1/\sigma_i$。

两种标准的补救驯服这些不稳定的方向。*岭回归*（ridge regression）对 $\lambda>0$ 最小化 $\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2+\lambda\|\mathbf{x}\|^2$，给出 $\mathbf{x}_\lambda=(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b}$。*截断伪逆*（truncated pseudoinverse） $\mathbf{x}_k$ 则只保留 $\mathbf{A}^{+}\mathbf{b}$ 的前 $k$ 个奇异项。代入 SVD，并注意到 $\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I}=\mathbf{V}(\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}+\lambda\mathbf{I})\mathbf{V}^\top$，两个解都取一种透明的滤波形式：

$$
\mathbf{x}_\lambda = \sum_{i\le r}\frac{\sigma_i^2}{\sigma_i^2+\lambda}\,
   \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\,\mathbf{v}_i,
\qquad
\mathbf{x}_k = \sum_{i\le k}\frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\,\mathbf{v}_i .
$$
:eqlabel:`eq_mdl-ridge-filter`

两者都从未经正则的伪逆项 $\mathbf{u}_i^\top\mathbf{b}/\sigma_i$ 出发。岭回归把第 $i$ 个分量乘上光滑的滤波因子 $\sigma_i^2/(\sigma_i^2+\lambda)$，当 $\sigma_i^2\gg\lambda$ 时它靠近 1，当 $\sigma_i^2\ll\lambda$ 时它缩向 0；截断施加一个取 1 或 0 的尖锐阶跃函数。对 $\lambda=1$，奇异值 $3$、$1$ 和 $0.3$ 得到滤波因子 $0.9$、$0.5$ 和 $0.083$。对一个用平方损失训练的线性模型，权重衰减（:numref:`sec_weight_decay`）恰好是岭回归，而这些滤波因子精确地显示它阻尼哪些方向。

**正规方程。** 通往最小二乘的经典教科书路线求解正规方程（normal equation） $\mathbf{A}^\top\mathbf{A}\mathbf{x}=\mathbf{A}^\top\mathbf{b}$。对任何一个 $\mathbf{A}$，它的解都是最小二乘的极小化者（因为 $\mathbf{A}^\top(\mathbf{A}\mathbf{x}-\mathbf{b})=\mathbf{0}$ 说的是残差与列空间正交），而只要 $\mathbf{A}$ 有列满秩，解就是唯一的。然而在数值上，构造 $\mathbf{A}^\top\mathbf{A}$ 是个坏主意，因为它把条件数平方（:numref:`subsec_mdl-condition-number`）。因此现代的库改为经由 SVD 或 QR 分解（QR decomposition）来解最小二乘问题。

让我们在一个超定（overdetermined）系统和一个欠定系统上检验伪逆。第一个把一条直线 $b\approx x_1+x_2 t$ 拟合到 $t=1,2,3,4$ 处的四个观测 $\mathbf{b}=(6,5,7,10)$；第二个是我们的单个方程 $x_1+x_2=2$。

```{.python .input #svd-least-squares}
A = np.array([[1., 1.], [1., 2.], [1., 3.], [1., 4.]])     # 4 equations, 2 unknowns
b = np.array([6., 5., 7., 10.])
x_pinv = np.linalg.pinv(A) @ b
x_lstsq = np.linalg.lstsq(A, b, rcond=None)[0]
print('overdetermined: pinv', x_pinv.round(4), ' lstsq', x_lstsq.round(4),
      ' residual', np.linalg.norm(A @ x_pinv - b).round(4))
A1 = np.array([[1., 1.]])                                  # 1 equation: x1 + x2 = 2
x1 = np.linalg.pinv(A1) @ np.array([2.])
print('underdetermined: pinv gives', x1.round(4), ' norm', np.linalg.norm(x1).round(4))
```

伪逆与 `np.linalg.lstsq` 在拟合直线 $3.5+1.4t$ 上一致，残差是 $\sqrt{4.2}\approx2.049$，而对那个单个方程，伪逆返回垂足 $(1,1)$。

### 条件数（The Condition Number）
:label:`subsec_mdl-condition-number`

实践中，一个线性方程组的元素来自带噪声的测量或有限精度的舍入。在信任一个算出来的解之前，我们需要知道数据里的一个微小变化能把答案改变多少。一个简单的 $2\times2$ 方程组揭示这种放大可以有多剧烈。考虑 $\mathbf{K}\mathbf{x}=\mathbf{b}$，其中 $\mathbf{K}=\left(\begin{smallmatrix}1&1\\1&1.0001\end{smallmatrix}\right)$，$\mathbf{b}=(2,2.0001)$。它的精确解是 $\mathbf{x}=(1,1)$。现在只把 $b_2$ 挪动 $10^{-4}$，到 $2.0002$：解一下子跳到 $(0,2)$。数据里大约 $10^5$ 分之三的扰动完全改变了答案。$\mathbf{K}$ 的奇异值大约是 $2.00005$ 与 $5\times10^{-5}$，告诉我们为什么。

一个秩为 $r$ 的矩阵 $\mathbf{A}$ 的*条件数*是它最大的非零奇异值与最小的非零奇异值之比，

$$
\kappa(\mathbf{A}) = \frac{\sigma_1}{\sigma_r} .
$$
:eqlabel:`eq_mdl-condition-number`

几何上，$\kappa(\mathbf{A})$ 度量 $\mathbf{A}$ 把不同方向拉伸得有多不均匀：对 $\mathbf{K}$ 它大约是 $4\times10^4$，而对剪切它只有 $\varphi^2\approx2.618$。当 $\mathbf{A}$ 是对称正定（positive definite）时，它的奇异值与特征值重合，因此 $\kappa=\lambda_{\max}/\lambda_{\min}$，恢复 :numref:`subsec_mdl-rayleigh` 中二次碗的条件数。下一个命题表明，$\kappa(\mathbf{A})$ 正是线性求解中相对误差的最坏情形放大因子。

**命题（误差放大）。** 令 $\mathbf{A}$ 是方的并且可逆，$\mathbf{A}\mathbf{x}=\mathbf{b}$ 且 $\mathbf{b}\ne\mathbf{0}$，并令一个扰动 $\delta\mathbf{b}$ 把解移到 $\mathbf{x}+\delta\mathbf{x}$。则

$$
\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|}
   \le \kappa(\mathbf{A})\,\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|},
$$
:eqlabel:`eq_mdl-condition-bound`

而且对每一个 $\mathbf{A}$，都存在达到等号的 $\mathbf{b}$ 与 $\delta\mathbf{b}$。

**证明。** 由 $\mathbf{A}\,\delta\mathbf{x}=\delta\mathbf{b}$，我们有 $\delta\mathbf{x}=\mathbf{A}^{-1}\delta\mathbf{b}$。$\mathbf{A}^{-1}=\mathbf{V}\boldsymbol{\Sigma}^{-1}\mathbf{U}^\top$ 的最大奇异值是 $1/\sigma_n$，因此 :eqref:`eq_mdl-sigma1-variational` 给出 $\|\delta\mathbf{x}\|\le\sigma_n^{-1}\|\delta\mathbf{b}\|$。同样，$\mathbf{b}=\mathbf{A}\mathbf{x}$ 给出 $\|\mathbf{b}\|\le\sigma_1\|\mathbf{x}\|$。把两个不等式合起来，得到

$$
\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|}
   \le \frac{\sigma_1}{\sigma_n}\,\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}
   = \kappa(\mathbf{A})\,\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|} .
$$

当 $\mathbf{b}=\mathbf{u}_1$（使 $\mathbf{x}=\sigma_1^{-1}\mathbf{v}_1$ 对一个单位右端尽可能短）且 $\delta\mathbf{b}=\varepsilon\mathbf{u}_n$（使 $\delta\mathbf{x}=\varepsilon\sigma_n^{-1}\mathbf{v}_n$ 对一个大小为 $\varepsilon$ 的扰动尽可能大）时，两个界同时取等。$\blacksquare$

因此数据里的相对误差至多被放大 $\kappa$ 倍。若 $\kappa=10^4$，$\mathbf{b}$ 里 $10^{-8}$ 的相对误差可以长成 $\mathbf{x}$ 里的 $10^{-4}$，损失四位精度。在我们的 $2\times2$ 例子里，$\mathbf{b}$ 的相对变化是 $10^{-4}/\|\mathbf{b}\|\approx3.5\times10^{-5}$，因此这个界允许 $\mathbf{x}$ 有 $1.41$ 的相对变化，而实现的变化是 $1.0$。扰动 $(0,10^{-4})$ 把它长度的 $1/\sqrt2$ 放在被放大得最厉害的方向 $\mathbf{u}_2\approx(1,-1)/\sqrt2$ 上，而 $\mathbf{b}$ 几乎正对着 $\mathbf{u}_1$。

在理想的极端，一个正交矩阵的全部奇异值都等于 1，因此 $\kappa=1$：旋转和反射从不放大误差。这就是为什么用正交因子 $\mathbf{U}$ 与 $\mathbf{V}$ 来计算在数值上是安全的，以及为什么一个正交初始化的权重矩阵保持每一个输入向量的范数。在相反的极端，构造 Gram 矩阵把条件数平方，

$$
\kappa(\mathbf{A}^\top\mathbf{A})=\kappa(\mathbf{A})^2 ,
$$

因为 :eqref:`eq_mdl-svd-gram` 就是 $\mathbf{A}^\top\mathbf{A}$ 的 SVD，奇异值是 $\sigma_i^2$（对任何秩的任何矩阵 $\mathbf{A}$）。对剪切，$\kappa$ 从 $\varphi^2\approx2.62$ 跳到 $\varphi^4\approx6.85$。下面的单元格验证我们的 $2\times2$ 例子，并对上面的直线拟合矩阵比较 $\kappa(\mathbf{A})$ 与 $\kappa(\mathbf{A}^\top\mathbf{A})$。

```{.python .input #mdl-svd-low-rank-the-condition-number}
K = np.array([[1., 1.], [1., 1.0001]])
b = np.array([2., 2.0001])
x = np.linalg.solve(K, b)
x2 = np.linalg.solve(K, b + np.array([0., 1e-4]))
print('x =', x.round(4), '  after changing b_2 by 1e-4:', x2.round(4) + 0.)
kappa = np.linalg.cond(K)
print(f'kappa(K) = {kappa:.0f};  bound {kappa * 1e-4 / np.linalg.norm(b):.2f};  '
      f'realized {np.linalg.norm(x2 - x) / np.linalg.norm(x):.2f}')
A = np.array([[1., 1.], [1., 2.], [1., 3.], [1., 4.]])
print(f'kappa(A) = {np.linalg.cond(A):.3f};  kappa(A^T A) = {np.linalg.cond(A.T @ A):.2f};  '
      f'kappa(A)^2 = {np.linalg.cond(A)**2:.2f}')
```

输出确认了我们的手工计算：解从 $(1,1)$ 跳到 $(0,2)$，$\kappa(\mathbf{K})\approx40{,}002$。即使对这个并不大的 $4\times2$ 直线拟合矩阵，$\kappa=7.47$，因此构造正规方程已经会把条件数膨胀到 $\kappa^2=55.8$。

**条件与碗的形状。** 大的条件数也直接在优化里表现为拉长的水平集（level set）。对一个列满秩的最小二乘目标 $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$，海森矩阵（Hessian）是 $\mathbf{H}=\mathbf{A}^\top\mathbf{A}$，它的水平集是椭球，沿 $\mathbf{v}_i$ 的半轴正比于 $1/\sigma_i$。因此等高线的轴比是 $\kappa(\mathbf{A})$，而海森矩阵本身的条件数是 $\kappa(\mathbf{A})^2$。在这样一条狭窄的山谷上，梯度下降横着在陡壁之间曲折前进，沿着谷底进展缓慢（:numref:`fig_mdl-la-condition`），收敛速率（convergence rate）由 $\kappa(\mathbf{H})$ 支配，我们在 :numref:`sec_mdl-gradient-based-optimization` 中导出它。

![良态（well-conditioned）二次碗上的梯度下降（$\kappa(\mathbf{H})=1.3$，近乎圆形的等高线，一条几乎笔直的路径）对照病态（ill-conditioned）的一个（$\kappa(\mathbf{H})=18$，一条横穿狭窄山谷的曲折轨迹）。分图标题给出海森矩阵的条件数 $\kappa(\mathbf{H})$；等高线被它的平方根拉长，在第二幅里这个因子大约是 $4.2$。](../img/mdl-la-condition.svg)
:label:`fig_mdl-la-condition`

## 深度学习中的 SVD（The SVD in Deep Learning）
:label:`sec_mdl-svd-modern-dl`

现代大模型训练里三个反复出现的问题，都直接落到一个权重矩阵的奇异值上：微调适配器需要多少参数，如何构造一次对权重空间的每一个方向一视同仁的更新，以及单层能把它的输入拉伸多少。

### 低秩更新（Low-Rank Updates）
:label:`subsec_mdl-low-rank-updates`

在微调期间更新一个大型预训练模型的每一个参数，在内存和计算上都昂贵。LoRA :cite:`Hu.Shen.Wallis.ea.2021` 避开这一点，办法是冻结（freeze）每一个预训练权重矩阵 $\mathbf{W}\in\mathbb{R}^{m\times n}$，只学习一个秩为 $k$ 的修正 $\Delta\mathbf{W}=\mathbf{B}\mathbf{A}$，其中 $\mathbf{B}\in\mathbb{R}^{m\times k}$，$\mathbf{A}\in\mathbb{R}^{k\times n}$（这里 $\mathbf{A}$ 遵循论文对 $k\times n$ 降维投影（down-projection）的记号，不是前面各小节里的一般矩阵）。这个适配器使用 $k(m+n)$ 个可训练参数，而不是 $mn$ 个。对一个 $k=8$ 的 $4096\times4096$ 层，参数个数从 $16{,}777{,}216$ 降到 $8\cdot8192=65{,}536$，即仅仅 0.39%。如 :numref:`fig_mdl-la-lora` 所示，被冻结的权重与低秩旁路（bypass）并行作用在同一个输入上，并把它们的输出相加。

![一层的 LoRA 架构。预训练的 $\mathbf{W}$（对 $m=n=4096$，全部 $mn = 16.8$M 个参数）保持冻结；一条并行旁路先用 $\mathbf{A}$ 把输入压缩到 $k=8$ 维，再用 $\mathbf{B}$ 展开回去，因此只有 $k(m+n) \approx 65.5$K 个参数（大约 $0.39\%$）被训练。两个分支相加：$\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$。训练之后，$\mathbf{B}\mathbf{A}$ 可以合并进 $\mathbf{W}$，因此部署不增加任何额外开销。](../img/mdl-la-lora.svg)
:label:`fig_mdl-la-lora`

Eckart–Young 在这里告诉我们什么，又*不*告诉我们什么？如果完整微调会产生一次奇异值为 $\sigma_1\ge\sigma_2\ge\cdots$ 的更新，那么 Eckart–Young 保证没有任何秩为 $k$ 的适配器能把那一次特定的更新近似得比谱范数里的 $\sigma_{k+1}$、或 Frobenius 范数里的 $(\sum_{i>k}\sigma_i^2)^{1/2}$ 更近。它*不*规定梯度下降实际上学到哪一个适配器。只要*某一个*低秩更新达到低损失，LoRA 就成功——即使它不是完整微调更新的最接近的秩为 $k$ 的近似。对许多下游任务存在这样的低秩解，是 LoRA 背后的经验发现。练习 :exref:`ex_mdl-svd-low-rank-weyl-perturbation` 给出一个秩为 $k$ 的适配器能把 $\mathbf{W}$ 的奇异值扰动多少的界。

### 正交化的更新（Orthogonalized Updates）
:label:`subsec_mdl-orthogonalized-updates`

Muon 优化器 :cite:`Jordan.Jin.Boza.ea.2024` 更新一个权重矩阵时，不是沿着它原始的动量（momentum）矩阵 $\mathbf{M}$，而是沿着 $\mathbf{M}$ 的*极因子*（polar factor），即保留 $\mathbf{M}$ 的奇异向量、同时把每一个非零奇异值设为 1 的那个矩阵。:numref:`sec_muon` 引出并展开完整的优化器；这里我们提供它所依赖的两件线性代数工具：极因子是什么，以及如何只用矩阵乘法来计算它。

**极分解。** 对一个方阵 $\mathbf{A}$，把 $\mathbf{V}^\top\mathbf{V}=\mathbf{I}$ 插入 SVD，就把它拆成一个正交因子乘上一次对称拉伸：

$$
\mathbf{A}
  = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top
  = (\mathbf{U}\mathbf{V}^\top)\,(\mathbf{V}\boldsymbol{\Sigma}\mathbf{V}^\top)
  = \mathbf{Q}\,\mathbf{P}.
$$
:eqlabel:`eq_mdl-polar`

这里 $\mathbf{Q}=\mathbf{U}\mathbf{V}^\top$ 是正交的（作为正交矩阵的乘积），而 $\mathbf{P}=\mathbf{V}\boldsymbol{\Sigma}\mathbf{V}^\top$ 是对称半正定的，特征值是 $\sigma_i$。因此每一个方阵都分解成一次对称拉伸，接着一个正交映射，这是把一个复数写成极形式 $z=e^{i\theta}|z|$ 的矩阵类比。注意 $\mathbf{Q}$ 不必是一个纯旋转：当 $\mathbf{A}$ 可逆时，$\det\mathbf{Q}=\operatorname{sign}\det\mathbf{A}$，因此只要 $\det\mathbf{A}<0$，$\mathbf{Q}$ 就包含一次反射。对剪切 $\mathbf{T}$，:eqref:`eq_mdl-shear-svd` 给出 $\mathbf{Q}=\mathbf{R}_{31.7^\circ}\mathbf{R}_{58.3^\circ}^\top=\mathbf{R}_{-26.6^\circ}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\-1&2\end{smallmatrix}\right)$（因为 $\tan26.6^\circ=\tfrac12$），以及 $\mathbf{P}=\tfrac{1}{\sqrt5}\left(\begin{smallmatrix}2&1\\1&3\end{smallmatrix}\right)$。检验乘积，确认 $\mathbf{Q}\mathbf{P}=\tfrac15\left(\begin{smallmatrix}5&5\\0&5\end{smallmatrix}\right)=\mathbf{T}$，以及 $\mathbf{P}^2=\left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)=\mathbf{T}^\top\mathbf{T}$。

对一个薄 SVD 为 $\mathbf{M}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 的长方矩阵 $\mathbf{M}$，极因子仍然是 $\mathbf{U}\mathbf{V}^\top$：它与 $\mathbf{M}$ 共享奇异向量，并且全部奇异值等于 1，因此它的列（当 $m\ge n$ 时）或它的行（当 $m\le n$ 时）是标准正交的。当 $\mathbf{M}$ 秩亏（$r<\min(m,n)$）时，极因子不唯一，而自然的典范选择是紧 SVD 的 $\mathbf{U}_r\mathbf{V}_r^\top$。练习 :exref:`ex_mdl-svd-low-rank-polar-procrustes` 表明，对一个方阵，$\mathbf{U}\mathbf{V}^\top$ 也是 Frobenius 范数下最接近 $\mathbf{A}$ 的正交矩阵。

**矩阵的奇多项式。** 在每一步训练都对每一个权重矩阵算一次完整的 SVD，会慢得无法承受。幸运的是，我们可以只用矩阵乘法来变换奇异值，而不去碰奇异向量。

**命题（奇多项式作用在奇异值上）。** 令 $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 是一个薄 SVD，并令 $p(\sigma)=\sum_j c_j\sigma^{2j+1}$ 是一个奇多项式（odd polynomial）。则

$$
p(\mathbf{X}) := \sum_j c_j\,\mathbf{X}(\mathbf{X}^\top\mathbf{X})^j
  = \mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top .
$$
:eqlabel:`eq_mdl-odd-polynomial`

**证明。** 因为 $\mathbf{X}^\top\mathbf{X}=\mathbf{V}\boldsymbol{\Sigma}^2\mathbf{V}^\top$，取幂给出 $(\mathbf{X}^\top\mathbf{X})^j=\mathbf{V}\boldsymbol{\Sigma}^{2j}\mathbf{V}^\top$，再左乘 $\mathbf{X}=\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$，得到 $\mathbf{X}(\mathbf{X}^\top\mathbf{X})^j=\mathbf{U}\boldsymbol{\Sigma}^{2j+1}\mathbf{V}^\top$。对 $j$ 求和就完成证明。$\blacksquare$

因此任何一个奇的矩阵多项式都让 $\mathbf{U}$ 与 $\mathbf{V}$ 不动，同时把标量函数 $p$ 独立地作用到每一个奇异值上。要到达极因子 $\mathbf{U}\mathbf{V}^\top$，我们只需要一个奇多项式 $p$，反复应用它把每一个正奇异值驱向 1。

**Newton–Schulz。** 经典的 *Newton–Schulz 迭代*（Newton–Schulz iteration） $\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$ 把三次多项式 $p(\sigma)=\tfrac12(3\sigma-\sigma^3)$ 作用到每一个奇异值上。它的不动点（fixed point）是 $0$ 与 $\pm1$。在 $(0,1]$ 上，$p$ 把每一个值向上推，而从不超过 1，因为 $p(\sigma)-\sigma=\tfrac12\sigma(1-\sigma^2)\ge0$，并且 $p$ 在 $p(1)=1$ 达到最大值。事实上，$p$ 把整个区间 $(0,\sqrt3)$ 映进 $(0,1]$，因此这个 1 的*直接吸引盆*（immediate basin）里的每一个起始值都收敛到 1，而更大的起始值可能表现得很古怪（练习 :exref:`ex_mdl-svd-low-rank-newton-schulz-basin`）。把初始矩阵缩放为 $\mathbf{X}_0=\mathbf{M}/\|\mathbf{M}\|_F$，就保证每一个奇异值都从 $(0,1]$ 内部出发，因为 $\|\mathbf{M}\|_F\ge\sigma_1(\mathbf{M})$。任何一个零奇异值都保持为零（因为 $p(0)=0$），因此一个秩亏的 $\mathbf{M}$ 干净地收敛到 $\mathbf{U}_r\mathbf{V}_r^\top$。

这要多少次迭代？在 0 附近，$p(\sigma)\approx\tfrac32\sigma$，因此一个小的奇异值 $s$ 每一步增长 $3/2$ 倍，需要大约 $\log_{3/2}(1/s)$ 步才能到达一的量级。在 1 附近，展开给出 $p(1-e)=1-\tfrac32e^2+\tfrac12e^3$：误差每一步大致平方，从一的量级缩到 $10^{-6}$ 大约再要四步。把两个阶段接起来，预测大约 $\log_{3/2}(1/s_{\min})+4$ 步，由最小的归一化奇异值 $s_{\min}=\sigma_{\min}(\mathbf{M})/\|\mathbf{M}\|_F$ 支配。让我们在一个代表动量的随机 $6\times4$ 矩阵上检验这个粗略估计。

```{.python .input #mdl-svd-low-rank-the-svd-in-modern-deep-learning-1}
M = np.random.standard_normal((6, 4))                # a stand-in momentum matrix
X = M / np.linalg.norm(M)                            # Frobenius normalization: sigma in (0, 1]
s_min = np.linalg.svd(X, compute_uv=False)[-1]
for k in range(1, 41):
    X = 1.5 * X - 0.5 * X @ X.T @ X                  # p(sigma) = (3 sigma - sigma^3) / 2
    if np.abs(np.linalg.svd(X, compute_uv=False) - 1).max() < 1e-6:
        break
U, s, Vt = np.linalg.svd(M, full_matrices=False)
print(f'smallest scaled sigma {s_min:.3f};  predicted steps '
      f'{np.log(1 / s_min) / np.log(1.5) + 4:.1f}')
print(f'steps until max|sigma_i - 1| < 1e-6: {k};  distance to U V^T: '
      f'{np.linalg.norm(X - U @ Vt):.1e}')
```

实际的步数与预测相符到一次迭代之内，而迭代落在完整 SVD 给出的精确极因子的 $10^{-5}$ 之内。因为 $s_{\min}$ 在各次随机抽取之间变化，步数也变化；一个近乎秩亏的 $\mathbf{M}$ 要更久。实践中，Muon 用一个调过的五次（quintic）多项式替换这个三次式，用向 1 的精确收敛换速度（:numref:`subsec_muon-newton-schulz`）。

### 测量并控制谱（Measuring and Controlling the Spectrum）
:label:`subsec_mdl-spectrum-control`

我们的第三个问题问一个线性层能把它的输入拉伸多少，而最大的奇异值直接回答它。更广地说，完整的奇异谱告诉我们一个矩阵是否真正接近低秩。因此现代的训练做法给奇异值加界、检查它们、并近似它们，而始终不必付出一次完整 SVD 的代价。

**谱归一化（spectral normalization）。** 由 :eqref:`eq_mdl-sigma1-variational`，一个线性层 $\mathbf{x}\mapsto\mathbf{W}\mathbf{x}$ 满足 $\|\mathbf{W}\mathbf{x}-\mathbf{W}\mathbf{x}'\|\le\sigma_1\|\mathbf{x}-\mathbf{x}'\|$，只要 $\mathbf{x}-\mathbf{x}'$ 与 $\mathbf{v}_1$ 对齐就取等。给一个映射能把输入差异放大多少加界的最小常数是它的 *Lipschitz 常数*（Lipschitz constant），因此这里 Lipschitz 常数不过是 $\sigma_1=\|\mathbf{W}\|_2$。把 $\mathbf{W}$ 除以 $\sigma_1$，就把这一层的拉伸封顶在 1，这个技术稳定 GAN 判别器（discriminator）的训练 :cite:`Miyato.Kataoka.Koyama.ea.2018`。与其计算一次完整的 SVD，不如经由 $\mathbf{W}^\top\mathbf{W}$ 上的幂迭代（power iteration）来估计 $\sigma_1$（:numref:`subsec_mdl-power-iteration`）。实践中，交替 $\mathbf{u}\leftarrow\mathbf{W}\mathbf{v}$ 与 $\mathbf{v}\leftarrow\mathbf{W}^\top\mathbf{u}$，并在每一个半步上归一化；合在一起，它们执行一次乘以 $\mathbf{W}^\top\mathbf{W}$，以 $\|\mathbf{W}\mathbf{v}\|$ 作为 $\sigma_1$ 的估计。每一轮把 $\mathbf{v}$ 拉得更靠近 $\mathbf{v}_1$，把误差大约缩小 $(\sigma_2/\sigma_1)^2$。:citet:`Miyato.Kataoka.Koyama.ea.2018` 从经验上发现，若从前一步的向量热启动（warm-start），每一步训练一轮就够了。（对一个卷积层（convolutional layer），把卷积核重排成一个二维矩阵，给出这个卷积的谱范数的一个近似，尽管不是它的精确值。）

**测量谱。** 我们早先 0.39% 的 LoRA 数字假定秩 8 就够。一个矩阵是否真正接近低秩，完全取决于它的奇异值衰减有多快，因此在截断之前应当先测量。下面的单元格比较两个 $400\times500$ 矩阵：一个完全没有结构的随机高斯（Gaussian）矩阵，以及我们减去了平均像素值的猫的照片。

```{.python .input #svd-weight-spectrum}
G = np.random.standard_normal(img.shape)                       # no structure
for name, W in [('Gaussian', G), ('photograph', img - img.mean())]:
    s = np.linalg.svd(W, compute_uv=False)
    r95 = int(np.searchsorted(np.cumsum(s**2) / (s**2).sum(), 0.95)) + 1
    print(f'{name:10s}: sigma from {s[0]:.3g} to {s[-1]:.2g};  95% energy at rank {r95:3d};  '
          f'adapter {r95 * (m + n) / (m * n):.1%} of W')
```

对照很鲜明。高斯矩阵的奇异值铺在 :numref:`subsec_mdl-eckart-young` 的 Marchenko–Pastur 区间 $[\sqrt n-\sqrt m,\sqrt n+\sqrt m]\approx[2.4,42.4]$ 上，没有跌落：抓住它 95% 的能量大约需要 400 里的秩 270，因此一个低秩适配器（low-rank adapter）实际上会用*比*原矩阵*更多*的参数。对照之下，中心化的照片在秩 8 就达到能量的 95%，对应于一个参数不到 4% 的适配器。两个矩阵都不是训练过的神经网络权重，因此这一对只说明两个极端；对 LoRA，要紧的矩阵是任务特定的更新，它的谱必须测量，而不能假定。

**随机 SVD。** 当一个矩阵大到不能直接分解时，*随机 SVD*（randomized SVD） :cite:`Halko.Martinsson.Tropp.2011` 只用少数几次与 $\mathbf{A}$ 的矩阵–向量乘积，就算出一个准确的秩为 $k$ 的近似。它的核心材料是一个*值域寻找器*（range finder）：把 $\mathbf{A}$ 乘上一个列数略多于 $k$ 的随机高斯矩阵 $\boldsymbol{\Omega}$，把 $\mathbf{A}\boldsymbol{\Omega}$ 的列标准正交化成 $\mathbf{Q}$，再计算小得多的矩阵 $\mathbf{Q}^\top\mathbf{A}$ 的 SVD。只要奇异值衰减，最前面的奇异方向就支配 $\mathbf{A}$ 各列的每一次随机线性组合，因此 $\mathbf{Q}$ 以很高的概率抓住它们。练习 :exref:`ex_mdl-svd-low-rank-randomized-range-finder` 实现这个算法，连同针对缓慢衰减的谱的一次幂迭代改进，而 :numref:`sec_mdl-linear-algebra-further-reading` 把它放进随机草图（randomized sketching）的更广背景里。

最后，把 SVD 的三条局限记在心里。第一，一次完整的 SVD 花费 $O(mn\min(m,n))$ 次运算（对单个 $4096\times4096$ 的权重矩阵大约是 $4096^3\approx7\times10^{10}$），这就是为什么 Newton–Schulz 和随机值域寻找器这样的实用算法只依赖矩阵乘积。第二，低秩是数据的性质，从来不是免费的保证，正如刚才的高斯矩阵所表明的。第三，SVD 只抓住*线性*结构：平面上落在一个圆上的点构成一个秩为 2 的数据矩阵，尽管这个圆本质上是一维的。理解弯曲的函数和非线性结构需要导数，这就是我们在下一章转向的地方。

## 小结

每一个实矩阵 $\mathbf{A}$，无论形状如何，都有一组标准正交的输入基 $\{\mathbf{v}_i\}$ 和一组标准正交的输出基 $\{\mathbf{u}_i\}$，在两者之间它的作用不过是一串非负的拉伸，$\mathbf{A}\mathbf{v}_i=\sigma_i\mathbf{u}_i$，且 $\sigma_1\ge\sigma_2\ge\cdots\ge0$。这个分解来自把谱定理用到 Gram 矩阵 $\mathbf{A}^\top\mathbf{A}$ 上，其中 $\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$。

从这一串有序的奇异值，五件核心的量立刻掉出来：秩（正的 $\sigma_i$ 的个数），谱范数与 Frobenius 范数（$\|\mathbf{A}\|_2=\sigma_1$ 与 $\|\mathbf{A}\|_F^2=\sum_i\sigma_i^2$），由截断 SVD $\mathbf{A}_k$ 给出的最优秩为 $k$ 的近似（Eckart–Young，它在中心化数据上变成主成分分析），返回最小范数最小二乘解的 Moore–Penrose 伪逆 $\mathbf{A}^{+}$，以及给相对误差放大加界的条件数 $\kappa=\sigma_1/\sigma_r$。在深度学习里，同一个奇异谱决定低秩微调适配器的规模，定义 Muon 所用的极因子，并给出谱归一化所控制的 Lipschitz 常数。

## 练习

1. **范数与最大拉伸。** 正文从谱定理得到 :eqref:`eq_mdl-sigma1-variational`。最大拉伸也可以自己把 SVD 建起来。
    1. 令 $\sigma_1=\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|$，假定 $\sigma_1>0$，并在不用谱定理的情况下构造一个 SVD。(i) 证明最大值在某个单位向量 $\mathbf{v}_1$ 处达到，并令 $\mathbf{u}_1=\mathbf{A}\mathbf{v}_1/\sigma_1$。(ii) 对一个单位向量 $\mathbf{w}\perp\mathbf{v}_1$，函数 $t\mapsto\|\mathbf{A}(\mathbf{v}_1+t\mathbf{w})\|^2/(1+t^2)$ 在 $t=0$ 处有最大值，因此那里的导数为零。由此推出 $\mathbf{u}_1^\top\mathbf{A}\mathbf{w}=0$：$\mathbf{A}$ 把 $\mathbf{v}_1^\perp$ 映进 $\mathbf{u}_1^\perp$。(iii) 在 $\mathbf{A}$ 到 $\mathbf{v}_1^\perp$ 的限制上递归。单位球面的紧性（compactness）在哪里进入？
    1. 证明 $\|\mathbf{A}\|_2 \le \|\mathbf{A}\|_F \le \sqrt{r}\,\|\mathbf{A}\|_2$，其中 $r = \operatorname{rank}\mathbf{A}$。哪些矩阵在每一侧取等？
    1. 比 $\|\mathbf{A}\|_F^2/\|\mathbf{A}\|_2^2$ 称为 $\mathbf{A}$ 的*稳定秩*（stable rank）；由 (b)，它落在 1 与 $\operatorname{rank}\mathbf{A}$ 之间。对衰减谱 $\sigma_i=e^{-i/12}$，$i=0,\ldots,255$（一个几何级数（geometric series）），把它算成闭式（closed form），并证明要保住这个谱 95% 的能量需要秩 18。然后由 $\|\mathbf{G}\|_F^2\approx mn$ 与 $\sigma_1\approx\sqrt m+\sqrt n$，估计 :numref:`subsec_mdl-spectrum-control` 中那个 $400\times500$ 高斯矩阵的稳定秩，并把它与保住其能量 95% 的大约 270 的秩比较。为什么稳定秩可以远低于秩？
   :exlabel:`ex_mdl-svd-low-rank-norms-singular-values`

1. **Weyl 扰动界。** 一次更新 $\boldsymbol{\Delta}$，例如一个秩为 $k$ 的 LoRA 更新 $\mathbf{B}\mathbf{A}$（论文的字母），改变一个权重矩阵 $\mathbf{W}$ 的奇异值。:numref:`subsec_mdl-eckart-young` 中证明的 Weyl 不等式 :eqref:`eq_mdl-weyl-singular` 限制它们能移动多远。
    1. 在 :eqref:`eq_mdl-weyl-singular` 中令 $j = 1$，并把不等式用到两个方向，对每一个 $i$ 导出 $|\sigma_i(\mathbf{W}+\boldsymbol{\Delta})-\sigma_i(\mathbf{W})|\le\sigma_1(\boldsymbol{\Delta})$。
    1. 取 $\mathbf{W} = \operatorname{diag}(1, 2)$ 与 $\boldsymbol{\Delta} = 0.1\,\mathbf{1}\mathbf{1}^\top$。计算 $\mathbf{W}+\boldsymbol{\Delta}$ 的奇异值，并把每一次变化与 $\sigma_1(\boldsymbol{\Delta})$ 比较。
    1. 现在令 $\operatorname{rank}\boldsymbol{\Delta}\le k$。:numref:`subsec_mdl-eckart-young` 中的 Frobenius 证明把 :eqref:`eq_mdl-weyl-singular` 以 $j = k+1$ 用到一个秩至多为 $k$ 的矩阵上。把同一步用到 $\boldsymbol{\Delta}$ 上，得到交错（interlacing）不等式 $\sigma_{i+k}(\mathbf{W})\le\sigma_i(\mathbf{W}+\boldsymbol{\Delta})$ 与 $\sigma_{i+k}(\mathbf{W}+\boldsymbol{\Delta})\le\sigma_i(\mathbf{W})$。用它们证明 $\mathbf{W}+\boldsymbol{\Delta}$ 与 $\mathbf{W}$ 的秩至多差 $k$，并且 $\mathbf{W}+\boldsymbol{\Delta}$ 至多有 $k$ 个奇异值超过 $\sigma_1(\mathbf{W})$，无论 $\sigma_1(\boldsymbol{\Delta})$ 有多大。为什么 (a) 的界给不出这些结论？
   :exlabel:`ex_mdl-svd-low-rank-weyl-perturbation`

1. [code] **PCA 中的中心化，以及 Fashion-MNIST。** 令 $\mathbf{X}\in\mathbb{R}^{n\times d}$ 的行是数据点，均值行是 $\bar{\mathbf{x}}$，协方差是 $\mathbf{C}$，如 :numref:`subsec_mdl-pca` 的主成分分析。
    1. 证明 $\tfrac1n\mathbf{X}^\top\mathbf{X} = \mathbf{C}+\bar{\mathbf{x}}\bar{\mathbf{x}}^\top$。
    1. 生成一朵像 :numref:`subsec_mdl-pca` 那样的云（300 个点，沿旋转了 $\pi/5$ 的轴的标准差是 3 和 0.8），并对 $c\in\{0, 1, 3, 10, 30\}$ 把每一个点平移 $c\,(1,-1)/\sqrt2$。对每一个 $c$，计算*未中心化*数据的最大右奇异向量、它与主轴 $(\cos\frac\pi5, \sin\frac\pi5)$ 的夹角，以及比 $\sigma_1^2/\sum_i\sigma_i^2$。
    1. 用 (a)，从 $\mathbf{C}$ 的特征值预言最大奇异向量从主轴转向均值的那个偏移。
    1. 再用 (a) 近似大 $c$ 时的比 $\sigma_1^2/\sum_i\sigma_i^2$，并求 $c\to\infty$ 时它的极限。在 $c = 10$ 时，这个比接近中心化的解释方差比。这种相符反映的是数据，还是所选择的偏移？
    1. 通过 `d2l.FashionMNIST` 加载 T 恤（t-shirt）和裤子（trousers）的 Fashion-MNIST 测试图像，如 :numref:`sec_mdl-geometry-linear-algebraic-ops`，把它们展平成长度为 784 的向量，中心化，并计算前两个右奇异向量。在前两个主成分的平面里画出两类。这两个方向持有方差的多大比例？计算 $\mathbf{v}_1$ 与类均值之差 $\bar{\mathbf{x}}_{\text{trouser}}-\bar{\mathbf{x}}_{\text{t-shirt}}$ 之间的夹角，并解释为什么这两个方向接近但不相等。最后，从它的前 5、20 和 50 个分量重构一件 T 恤，并报告每一个的相对误差。
   :exlabel:`ex_mdl-svd-low-rank-centering-pca`

1. [code] **无岭极限与梯度下降。** 一个过参数化（overparameterized）的线性模型的参数比方程多，因此最小二乘有无穷多个极小化者。(a) 对每一种形状和秩都成立；(b) 与 (c) 使用 $m < n$ 的 $\mathbf{A}\in\mathbb{R}^{m\times n}$。
    1. 用滤波形式 :eqref:`eq_mdl-ridge-filter` 证明，对任何形状和秩的矩阵 $\mathbf{A}$，当 $\lambda\to0^{+}$ 时 $(\mathbf{A}^\top\mathbf{A}+\lambda\mathbf{I})^{-1}\mathbf{A}^\top\to\mathbf{A}^{+}$。为什么当 $m<n$ 时 $(\mathbf{A}^\top\mathbf{A})^{-1}\mathbf{A}^\top$ 不存在？
    1. 在 $\tfrac12\|\mathbf{A}\mathbf{x}-\mathbf{b}\|^2$ 上、步长为 $0 < \eta < 2/\sigma_1^2$ 的梯度下降更新 $\mathbf{x}_{t+1} = \mathbf{x}_t-\eta\,\mathbf{A}^\top(\mathbf{A}\mathbf{x}_t-\mathbf{b})$。证明 $\mathbf{x}_t-\mathbf{x}_0$ 留在 $\mathbf{A}$ 的行空间里，并且 $\mathbf{x}_t$ 收敛到 $\mathbf{A}^{+}\mathbf{b}+(\mathbf{I}-\mathbf{A}^{+}\mathbf{A})\mathbf{x}_0$。初始化 $\mathbf{x}_0 = \mathbf{0}$ 选出哪一个解？
    1. 对一个 $20\times50$ 的高斯 $\mathbf{A}$ 和一个高斯 $\mathbf{b}$ 检验 (a) 与 (b)：从 $\mathbf{x}_0 = \mathbf{0}$ 和从一个随机的 $\mathbf{x}_0$ 运行梯度下降，并把两个极限及其范数与 $\mathbf{A}^{+}\mathbf{b}$ 比较。
   :exlabel:`ex_mdl-svd-low-rank-ridgeless-gradient-descent`

1. [code] **Newton–Schulz 吸引盆。** :numref:`subsec_mdl-orthogonalized-updates` 的 Newton–Schulz 迭代 $\mathbf{X}\leftarrow\tfrac12(3\mathbf{X}-\mathbf{X}\mathbf{X}^\top\mathbf{X})$ 从 $\mathbf{X} = \mathbf{M}/\|\mathbf{M}\|_F$ 出发。
    1. 令 $\mathbf{X} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$ 是一个薄 SVD。直接证明，不用 :eqref:`eq_mdl-odd-polynomial`，一步产生 $\mathbf{U}\,p(\boldsymbol{\Sigma})\,\mathbf{V}^\top$，其中 $p(\sigma) = \tfrac12(3\sigma-\sigma^3)$ 作用到每一个对角元上。
    1. 证明 $(0,\sqrt3)$ 是 1 的直接吸引盆：$p$ 把它映进 $(0, 1]$，并且对每一个 $\sigma_0\in(0,\sqrt3)$，迭代 $p(p(\cdots p(\sigma_0)))$ 收敛到 1。证明某些超出 $\sqrt3$ 的起始值也到达 1（试 $2.15$），另一些不到达（试 2）。把 $p(1-e)$ 按 $e$ 的幂展开。一旦到 1 的距离变小，它以多快的速度缩小？
    1. 对一个 $6\times4$ 的高斯 $\mathbf{M}$，当迭代从 $\mathbf{M}/c$ 出发、分别取 $c = \|\mathbf{M}\|_F$ 与 $c = \sigma_1(\mathbf{M})$ 时，数到 $\|\mathbf{X}-\mathbf{U}\mathbf{V}^\top\|_F < 10^{-6}$ 的步数。把两个计数与 $\log_{3/2}(1/s_{\min})+4$ 比较，其中 $s_{\min}$ 是缩放之后最小的奇异值。为什么 Muon 除以 $\|\mathbf{M}\|_F$，尽管 $\sigma_1(\mathbf{M})$ 省下一步？
    1. 从 $\mathbf{M}/c$ 启动迭代，分别取 $c = \sigma_1(\mathbf{M})/2$ 与 $c = \sigma_1(\mathbf{M})/2.5$。每一种情形它收敛到什么？用 (b) 的多项式 $p$ 解释两个结果。
   :exlabel:`ex_mdl-svd-low-rank-newton-schulz-basin`

1. [code] **极因子与 Procrustes。** ● 极分解 :eqref:`eq_mdl-polar` 把一个方阵写成 $\mathbf{A} = \mathbf{Q}\mathbf{P}$，其中 $\mathbf{Q}$ 正交，$\mathbf{P}$ 对称半正定。
    1. 证明 $\mathbf{P} = (\mathbf{A}^\top\mathbf{A})^{1/2}$ 由 $\mathbf{A}$ 决定，并且当 $\mathbf{A}$ 可逆时 $\mathbf{Q}$ 由 $\mathbf{A}$ 决定。给出 $\operatorname{diag}(1, 0)$ 的两个不同的极分解。
    1. 证明 $\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$ 是 Frobenius 范数下最接近 $\mathbf{A}$ 的正交矩阵。把问题化成在正交的 $\mathbf{R}$ 上最大化 $\operatorname{tr}(\mathbf{R}^\top\mathbf{A})$。
    1. 两个只差一个旋转的嵌入空间，可以从成对的点 $\mathbf{X},\mathbf{Y}\in\mathbb{R}^{d\times N}$ 对齐，办法是在正交的 $\mathbf{R}$ 上最小化 $\|\mathbf{R}\mathbf{X}-\mathbf{Y}\|_F$。用 (b) 证明极小化者是 $\mathbf{Y}\mathbf{X}^\top$ 的极因子。用 $d = 50$、$N = 1000$、一个随机正交的 $\mathbf{R}$（一个高斯矩阵的 QR 分解的 $\mathbf{Q}$ 因子）、高斯的 $\mathbf{X}$，以及 $\mathbf{Y} = \mathbf{R}\mathbf{X}+\mathbf{E}$ 来检验，其中 $\mathbf{E}$ 的元素是独立同分布（i.i.d.）的 $\mathcal{N}(0, s^2)$，$s\in\{0, 0.1, 1, 3\}$。比较这个估计与无约束最小二乘估计 $\mathbf{Y}\mathbf{X}^{+}$ 的 $\|\hat{\mathbf{R}}-\mathbf{R}\|_F/\sqrt d$。
   :exlabel:`ex_mdl-svd-low-rank-polar-procrustes`

1. [code] **随机值域寻找器。** ● :numref:`subsec_mdl-spectrum-control` 的随机 SVD 把 $\mathbf{A}$ 乘上一个高斯 $\boldsymbol\Omega\in\mathbb{R}^{n\times(k+p)}$，把 $\mathbf{Y} = \mathbf{A}\boldsymbol\Omega$ 标准正交化成 $\mathbf{Q}$，并把 $\mathbf{Q}^\top\mathbf{A}$ 的 SVD 截断到秩 $k$。
    1. 实现它。把 $\mathbf{A}\in\mathbb{R}^{1000\times500}$ 构造成 $\mathbf{U}\operatorname{diag}(\sigma_1,\ldots,\sigma_{500})\mathbf{V}^\top$，其中 $\mathbf{U}$ 与 $\mathbf{V}$ 是随机标准正交的，一次用快速衰减 $\sigma_i = e^{-i/5}$，一次用缓慢衰减 $\sigma_i = 1/i$。对 $k = 20$ 与 $p\in\{0, 5, 10\}$，把秩为 $k$ 的结果的谱范数误差除以 :eqref:`eq_mdl-eckart-young` 的最小值 $\sigma_{k+1}$，并对 $\boldsymbol\Omega$ 的 10 次抽取取平均。为什么单靠过采样对一种谱就够，对另一种却不够？
    1. 把 $\mathbf{Y}$ 换成 $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}\boldsymbol\Omega$，$q\in\{1, 2\}$。每一种谱的比值如何变化？用 $(\mathbf{A}\mathbf{A}^\top)^q\mathbf{A}$ 的奇异值解释 $q$ 的效应。每一种变体花费多少次与 $\mathbf{A}$ 或 $\mathbf{A}^\top$ 的乘积？
   :exlabel:`ex_mdl-svd-low-rank-randomized-range-finder`

1. [code] **最优硬阈值。** ●● :citet:`Gavish.Donoho.2014` 的阈值 $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$ 来自单个信号分量的行为。令 $\mathbf{A} = \theta\,\mathbf{u}\mathbf{v}^\top+\mathbf{N}$ 是 $n\times n$ 的，其中 $\mathbf{u},\mathbf{v}$ 是单位向量，$\theta > 0$，而 $\mathbf{N}$ 的元素是独立同分布的高斯 $\mathcal{N}(0, \sigma_{\text{noise}}^2)$。记 $x = \theta/(\sqrt n\,\sigma_{\text{noise}})$，并令 $(\sigma_1, \hat{\mathbf{u}}, \hat{\mathbf{v}})$ 是 $\mathbf{A}$ 的最大奇异三元组，这对的符号选得使 $\mathbf{u}^\top\hat{\mathbf{u}}\ge0$。当 $n\to\infty$ 时，:citet:`Benaych-Georges.Nadakuditi.2012` 表明，当 $x\le1$ 时 $\sigma_1$ 趋于主体边缘（bulk edge） $2\sqrt n\,\sigma_{\text{noise}}$，而奇异向量变得与 $\mathbf{u}$ 和 $\mathbf{v}$ 正交，并且当 $x > 1$ 时

   $$\frac{\sigma_1}{\sqrt n\,\sigma_{\text{noise}}}\to x+\frac1x,\qquad
   (\mathbf{u}^\top\hat{\mathbf{u}})^2\to1-\frac1{x^2},\qquad
   (\mathbf{v}^\top\hat{\mathbf{v}})^2\to1-\frac1{x^2}.$$

   在 $x = 1$ 处的转变，是 :numref:`sec_mdl-eigendecompositions` 的练习 :exref:`ex_mdl-eigendecomposition-spiked-covariance` 中 $\beta = \sqrt c$ 处特征值转变的奇异值对应物。
    1. 信号 $\theta\,\mathbf{u}\mathbf{v}^\top$ 的两个估计是秩一截断 $\sigma_1\hat{\mathbf{u}}\hat{\mathbf{v}}^\top$ 和零矩阵。把每一个的平方 Frobenius 误差用 $\theta$、$\sigma_1$、$\mathbf{u}^\top\hat{\mathbf{u}}$ 和 $\mathbf{v}^\top\hat{\mathbf{v}}$ 表达出来。
    1. 用这些极限证明，截断有更小的渐近误差，恰好当 $x > \sqrt3$，并且 $x = \sqrt3$ 处的奇异值是 $\tfrac{4}{\sqrt3}\sqrt n\,\sigma_{\text{noise}}$。哪些信号强度产生一个高于噪声边缘、却仍然应当丢掉的奇异值？
    1. 对 $n = 500$ 与 $\sigma_{\text{noise}} = 1/\sqrt n$ 检验 (a) 与 (b)，$x\in\{0.5, 1.2, 1.5, \sqrt3, 2, 3\}$，各 10 次抽取：把 $\sigma_1$、平方余弦和两种误差与它们的极限比较。
   :exlabel:`ex_mdl-svd-low-rank-optimal-hard-threshold`

[讨论](https://d2l.discourse.group/t/36826)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §33.5]{.kicker}

奇异值分解与低秩近似（Singular Value Decomposition and Low-Rank Approximation）<br>**两套标准正交基 · 四个子空间 · Eckart–Young 与 PCA · 伪逆与条件 · LoRA 与 Muon**
:::
:::

::: {.slide title="为什么一套基对深度学习不够（Why One Basis Is Not Enough for Deep Learning）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **长方形的层与数据表：** 权重矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 与数据表 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 不是方的，因此特征值不存在。
- **两套标准正交基（$\mathbf{V}$ 与 $\mathbf{U}$）：** 把一套输入基 $\mathbf{V}$ 与一套输出基 $\mathbf{U}$ 配对，就把*每一个*矩阵变成非负的拉伸 $\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$。
- **低秩压缩：** 保留一张 $400 \times 500$ 的猫的照片的 $k = 20$ 块秩 1 的部分，用 $9\%$ 的存储，相对误差是 $8\%$。
:::

::: {.col .fig .big}
@fig:ch33-la-svd-two-bases
:::
:::
:::

::: {.slide title="SVD：旋转、沿轴拉伸、再旋转（The SVD: Rotate, Stretch Along Axes, Rotate）"}
[分解]{.kicker}

![](../img/mdl-la-svd-action.svg){.nostretch width=92%}

- **定理（$\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top$）：** 每一个实的 $m \times n$ 矩阵分解成正交的 $\mathbf{U} \in \mathbb{R}^{m \times m}$（左奇异向量 $\mathbf{u}_i$）、对角的 $\boldsymbol{\Sigma} \in \mathbb{R}^{m \times n}$，其中 $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$，以及正交的 $\mathbf{V} \in \mathbb{R}^{n \times n}$（右奇异向量 $\mathbf{v}_i$）。
- **方向上的作用（$\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$）：** 从右向左读 $\mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top\mathbf{x}$，把输入标架 $\{\mathbf{v}_i\}$ 旋转到坐标轴上（$\mathbf{V}^\top$），把第 $i$ 轴按 $\sigma_i$ 拉伸（$\boldsymbol{\Sigma}$），再旋转到输出标架 $\{\mathbf{u}_i\}$ 上（$\mathbf{U}$）。
:::

::: {.slide title="SVD 的完整、薄、紧与并矢形式（Full, Thin, Compact, and Dyadic Forms of the SVD）"}
[SVD 的表示]{.kicker}

::: {.cols .vc}
::: {.col}
- **完整 SVD 与薄 SVD：** 完整 SVD 保留方的正交 $\mathbf{U}_{m\times m}, \mathbf{V}_{n\times n}$；薄 SVD 保留 $p = \min(m, n)$ 列（`full_matrices=False`）。
- **紧 SVD（$r = \operatorname{rank}\mathbf{A}$）：** 只保留正的拉伸 $\sigma_1 \ge \cdots \ge \sigma_r > 0$。
- **并矢和：** $\mathbf{A} = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ 把秩 1 的外积从最重排到最轻。
:::

::: {.col .fig .big}
@fig:ch33-la-svd-four-forms
:::
:::
:::

::: {.slide title="存在性证明：AᵀA 上的谱定理（Existence Proof: Spectral Theorem on AᵀA）"}
[为什么 SVD 总存在]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 把半正定 Gram 矩阵 $\mathbf{A}^\top\mathbf{A}$ 对角化：** 标准正交特征向量 $\mathbf{v}_1, \ldots, \mathbf{v}_n$ 的特征值是 $\lambda_1 \ge \cdots \ge \lambda_n \ge 0$。
- **2. 推过去（$\sigma_i = \sqrt{\lambda_i}$）：** 对 $i \le r$，令 $\mathbf{u}_i = \mathbf{A}\mathbf{v}_i/\sigma_i$；对 $i > r$，$\|\mathbf{A}\mathbf{v}_i\|^2 = 0 \implies \mathbf{A}\mathbf{v}_i = \mathbf{0}$。
- **3. 自动的标准正交性：** $\mathbf{u}_i^\top\mathbf{u}_j = \frac{\mathbf{v}_i^\top\mathbf{A}^\top\mathbf{A}\mathbf{v}_j}{\sigma_i\sigma_j} = \delta_{ij}$。
:::

::: {.col .fig .big}
@fig:ch33-la-svd-existence-proof
:::
:::
:::

::: {.slide title="算例：亏损剪切 T 的 SVD（Worked Example: SVD of the Defective Shear T）"}
[手工与数值 SVD]{.kicker}

- **黄金比拉伸：** 对 $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$，$\mathbf{T}^\top\mathbf{T} = \left(\begin{smallmatrix}1&1\\1&2\end{smallmatrix}\right)$ 有 $\operatorname{tr} = 3, \det = 1$，特征值 $\lambda = (3 \pm \sqrt{5})/2 = \varphi^2, \varphi^{-2}$，其中 $\varphi = (1+\sqrt{5})/2 \approx 1.618$，给出 $\sigma_1 = \varphi \approx 1.618$ 与 $\sigma_2 = 1/\varphi \approx 0.618$。
- **输入角与输出角：** 解 $(\mathbf{T}^\top\mathbf{T} - \varphi^2\mathbf{I})\mathbf{v}_1 = \mathbf{0}$，得到 $58.3^\circ$ 处的 $\mathbf{v}_1 \propto (1, \varphi)$，以及 $31.7^\circ$ 处的 $\mathbf{u}_1 = \mathbf{T}\mathbf{v}_1/\varphi \propto (\varphi, 1)$，因此 $\mathbf{T} = \mathbf{R}_{31.7^\circ}\operatorname{diag}(\varphi, 1/\varphi)\mathbf{R}_{58.3^\circ}^\top$：
:::

::: {.slide title="算例：亏损剪切 T 的 SVD（续）（Worked Example: SVD of the Defective Shear T (cont.)）"}
[手工与数值 SVD]{.kicker}

@svd-defective-shear
:::

::: {.slide title="在代码里从 AᵀA 构造长方 SVD（Constructing a Rectangular SVD From AᵀA in Code）"}
[手工与数值 SVD]{.kicker}

在一个 $3 \times 2$ 矩阵上执行证明的做法（$\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}10&6\\6&14\end{smallmatrix}\right)$，$\lambda = 12 \pm \sqrt{40}$），复现 `np.linalg.svd`，直到共同的变号 $(\mathbf{u}_i, \mathbf{v}_i) \mapsto (-\mathbf{u}_i, -\mathbf{v}_i)$：

@svd-verify

::: {.d2l-note .warn}
**为什么库使用 Golub–Kahan 双对角化：** 尽管 $\mathbf{A}^\top\mathbf{A}$ 证明了存在性，在浮点里构造 $\mathbf{A}^\top\mathbf{A}$ 把条件数平方成 $\kappa(\mathbf{A})^2$，并抹掉小的奇异值。生产用的 SVD 求解器直接对 $\mathbf{A}$ 施加正交变换。
:::
:::

::: {.slide title="最大拉伸、范数，以及与特征值的联系（Maximum Stretch, Norms, and Eigenvalue Links）"}
[奇异值与特征值]{.kicker}

::: {.cols .vc}
::: {.col}
- **由奇异值得到的范数：** $\|\mathbf{A}\|_2 = \max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\| = \sigma_1$（在 $\mathbf{v}_1$ 处达到）以及 $\|\mathbf{A}\|_F^2 = \sum_{i=1}^r \sigma_i^2$。
- **奇异值 $\neq$ 特征值的模：** 贯穿矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 有 $|\lambda_{1,2}| = \sqrt{5} \approx 2.236$，而 $\sigma_1 \approx 3.618, \sigma_2 \approx 1.382$。
- **体积恒等式：** $|\det\mathbf{A}| = \prod_i \sigma_i = \prod_i |\lambda_i| = 5$。
:::

::: {.col .fig .big}
@fig:ch33-la-svd-vs-eigen
:::
:::
:::

::: {.slide title="从 SVD 得到的四个基本子空间（The Four Fundamental Subspaces From the SVD）"}
[子空间几何]{.kicker}

::: {.cols .vc}
::: {.col}
- **精确的秩（$r = \#\{\sigma_i > 0\}$）：** 正交矩阵保持维数，因此 $\operatorname{rank}\mathbf{A} = \operatorname{rank}\boldsymbol{\Sigma} = r$。
- **全部四个子空间的标准正交基：**
  - *行空间* $\operatorname{col}(\mathbf{A}^\top) = \operatorname{span}\{\mathbf{v}_1, \ldots, \mathbf{v}_r\} \subseteq \mathbb{R}^n$
  - *零空间* $\ker(\mathbf{A}) = \operatorname{span}\{\mathbf{v}_{r+1}, \ldots, \mathbf{v}_n\} \subseteq \mathbb{R}^n$
  - *列空间* $\operatorname{col}(\mathbf{A}) = \operatorname{span}\{\mathbf{u}_1, \ldots, \mathbf{u}_r\} \subseteq \mathbb{R}^m$
  - *左零空间* $\ker(\mathbf{A}^\top) = \operatorname{span}\{\mathbf{u}_{r+1}, \ldots, \mathbf{u}_m\} \subseteq \mathbb{R}^m$
- **行空间上的双射：** $\mathbf{A}$ 把 $\mathbf{v}_i \mapsto \sigma_i\mathbf{u}_i$（$i \le r$）单射地映过去，并把 $\ker\mathbf{A}$ 压到零。
:::

::: {.col .fig}
![](../img/mdl-la-svd-subspaces.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="数值秩与浮点阈值（Numerical Rank and Floating-Point Thresholding）"}
[实践中的子空间几何]{.kicker}

- **精确的零不可靠：** 舍入误差把奇异值扰动最多 $\|\mathbf{E}\|_2 \sim \epsilon_{\text{mach}}\sigma_1$（Weyl 不等式），因此一个数学上的零通常出来是 $10^{-15}\sigma_1$ 附近的一个微小的数，只是有时才是精确的 $0$。
- **标准的秩容差：** `np.linalg.matrix_rank` 数超过 $\text{tol} = \sigma_1 \max(m, n)\,\epsilon_{\text{mach}}$ 的奇异值：

@svd-numerical-rank
:::

::: {.slide title="截断 SVD 与 Eckart–Young 定理（Truncated SVD and the Eckart–Young Theorem）"}
[最佳低秩近似]{.kicker}

::: {.cols .vc}
::: {.col}
- **秩为 $k$ 的截断 SVD：** $\mathbf{A}_k = \sum_{i=1}^k \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ 存储 $k(m + n + 1)$ 个数，而不是 $mn$ 个。
- **Eckart–Young–Mirsky 定理：** $\mathbf{A}_k$ 在所有 $\operatorname{rank}\mathbf{B} \le k$ 上最小化 $\|\mathbf{A} - \mathbf{B}\|$，在谱范数（$\sigma_{k+1}$）和 Frobenius 范数（$\sqrt{\sum_{i>k}\sigma_i^2}$）里都是。
- **唯一性：** 只要 $\sigma_k > \sigma_{k+1}$，在 Frobenius 范数里就是唯一的。
:::

::: {.col .fig .big}
@fig:ch33-la-eckart-young-bounds
:::
:::
:::

::: {.slide title="用子空间相交证明 Eckart–Young（Proving Eckart–Young by Subspace Intersection）"}
[Eckart–Young 的证明]{.kicker}

::: {.cols .vc}
::: {.col}
- **维数计数（$\dim\mathcal{K} + \dim\mathcal{V} > n$）：** 任何一个满足 $\operatorname{rank}\mathbf{B} \le k$ 的竞争者 $\mathbf{B}$，其零空间 $\mathcal{K} = \ker\mathbf{B}$ 的维数至少是 $n - k$，而 $\mathcal{V} = \operatorname{span}\{\mathbf{v}_1, \ldots, \mathbf{v}_{k+1}\}$ 的维数是 $k + 1$。
- **非平凡的相交：** 因为 $(n - k) + (k + 1) = n + 1 > n$，$\mathcal{K} \cap \mathcal{V}$ 含有一个单位向量 $\mathbf{x} = \sum_{i=1}^{k+1} c_i\mathbf{v}_i$（$\sum c_i^2 = 1$），其中 $\mathbf{B}\mathbf{x} = \mathbf{0}$。
- **下界：** 在这个 $\mathbf{x}$ 上，$\mathbf{A}$ 仍然至少拉伸 $\sigma_{k+1}$：
  $$\|\mathbf{A} - \mathbf{B}\|_2^2 \ge \|\mathbf{A}\mathbf{x}\|^2 = \sum_{i=1}^{k+1} c_i^2\sigma_i^2 \ge \sigma_{k+1}^2$$
:::

::: {.col .fig}
![](../img/mdl-la-svd-dimension-count.svg){.nostretch width=92%}
:::
:::
:::

::: {.slide title="Weyl 不等式与 Frobenius 范数的证明（Weyl's Inequality and the Frobenius Norm Proof）"}
[扰动与 Frobenius 界]{.kicker}

::: {.cols .vc}
::: {.col}
- **Weyl 引理：** $\sigma_{i+j-1}(\mathbf{X} + \mathbf{Y}) \le \sigma_i(\mathbf{X}) + \sigma_j(\mathbf{Y})$，办法是把 $\mathbf{X} + \mathbf{Y}$ 与秩为 $(i+j-2)$ 的截断 $\mathbf{X}_{i-1} + \mathbf{Y}_{j-1}$ 比较。
- **1-Lipschitz 稳定性（$j = 1$）：** $|\sigma_i(\mathbf{A} + \mathbf{E}) - \sigma_i(\mathbf{A})| \le \|\mathbf{E}\|_2$。
- **Frobenius 证明（$j = k + 1$）：** $\sigma_i(\mathbf{A} - \mathbf{B}) \ge \sigma_{k+i}(\mathbf{A}) \implies \|\mathbf{A} - \mathbf{B}\|_F^2 \ge \sum_{i>k}\sigma_i^2$。
:::

::: {.col .fig .big}
@fig:ch33-la-weyl-frobenius
:::
:::
:::

::: {.slide title="一张 400×500 照片上的 Eckart–Young（Eckart–Young on a 400×500 Photograph）"}
[低秩压缩]{.kicker}

![](../img/mdl-la-eckart-young.svg){.nostretch width=95%}

- **幂律衰减（$\sigma_i \propto i^{-1.1}$）：** 因为自然图像的奇异值迅速衰减，$k = 20$ 个并矢抓住 Frobenius 能量的 $99.4\%$（相对误差 $8\%$），只用参数的 $9\%$，比投影到 20 个最大的图像列上（误差 $31\%$）好将近 $4\times$。
:::

::: {.slide title="能量比、中心化与 SVD 去噪（Energy Ratio, Centering, and SVD Denoising）"}
[选择秩 k]{.kicker}

- **Frobenius 能量比：** 秩 $k$ 处保留的总平方能量的比例直接决定相对 Frobenius 误差：
  $$\text{Energy}(k) = \frac{\sum_{i \le k} \sigma_i^2}{\sum_{i=1}^r \sigma_i^2} = 1 - \frac{\|\mathbf{A} - \mathbf{A}_k\|_F^2}{\|\mathbf{A}\|_F^2}$$

- **均值主导与 Gavish–Donoho 去噪：** 在未中心化的照片上，$\sigma_1^2$ 仅仅因为平均亮度就持有能量的 $89\%$；在加性噪声 $\mathbf{A} = \mathbf{B} + \mathbf{N}$（$\sigma_{\text{noise}}$）下，最优硬阈值丢掉低于 $\tfrac{4}{\sqrt{3}}\sqrt{n}\,\sigma_{\text{noise}} \approx 2.309\sqrt{n}\,\sigma_{\text{noise}}$ 的奇异值。

@!mdl-svd-low-rank-rotate-scale-rotate
:::

::: {.slide title="能量比、中心化与 SVD 去噪（续）（Energy Ratio, Centering, and SVD Denoising (cont.)）"}
[选择秩 k]{.kicker}

@-mdl-svd-low-rank-rotate-scale-rotate
:::

::: {.slide title="经由中心化 SVD 的主成分分析（Principal Component Analysis via Centered SVD）"}
[降维]{.kicker}

::: {.cols .vc}
::: {.col}
- **先中心化（$\tilde{\mathbf{X}} = \mathbf{X} - \mathbf{1}\bar{\mathbf{x}}^\top$）：** 最优的 $k$ 维仿射平面总是穿过样本均值 $\bar{\mathbf{x}}$，协方差是 $\mathbf{C} = \tfrac{1}{n}\tilde{\mathbf{X}}^\top\tilde{\mathbf{X}} = \tfrac{1}{n}\mathbf{V}\boldsymbol{\Sigma}^\top\boldsymbol{\Sigma}\mathbf{V}^\top$。
- **最大方差 = 最小误差：** 由 Rayleigh 商与 Eckart–Young，$\tilde{\mathbf{X}}$ 的前几个右奇异向量 $\mathbf{v}_1, \ldots, \mathbf{v}_k$ 同时最大化投影方差（$\sigma_i^2/n$）并最小化重构误差：
  $$\tilde{\mathbf{X}}\mathbf{V}_k\mathbf{V}_k^\top = \mathbf{U}_k\boldsymbol{\Sigma}_k\mathbf{V}_k^\top = \tilde{\mathbf{X}}_k$$
:::

::: {.col .fig}
![](../img/mdl-la-pca.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="代码里的 PCA 方差与重构误差（PCA Variance and Reconstruction Error in Code）"}
[实践中的 PCA]{.kicker}

在一朵旋转了 $36^\circ$、总体标准差为 $3.0$ 与 $0.8$ 的 300 个点的云上，中心化数据的 SVD 恢复主轴，并把平均平方的秩 1 误差配上 $\sigma_2^2/n$：

@svd-pca

::: {.d2l-note .warn}
**如果忘记中心化会怎样？** 不减去 `X.mean(0)`，$\mathbf{v}_1$ 从原点指向这朵云的质心 $\bar{\mathbf{x}}$，而不是沿着它散布最大的轴。
:::
:::

::: {.slide title="Moore–Penrose 伪逆 A⁺（The Moore–Penrose Pseudoinverse A⁺）"}
[解线性方程组]{.kicker}

::: {.cols .vc}
::: {.col}
- **把非零拉伸取倒数：** 对任何一个 $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top \in \mathbb{R}^{m \times n}$，*Moore–Penrose 伪逆* $\mathbf{A}^+ \in \mathbb{R}^{n \times m}$ 是：
  $$\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$$
  其中当 $\sigma_i > 0$ 时 $\boldsymbol{\Sigma}^+_{ii} = 1/\sigma_i$，否则为 $0$。
- **最小范数最小二乘（$\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$）：** 在奇异坐标 $\mathbf{y} = \mathbf{V}^\top\mathbf{x}$ 与 $\mathbf{c} = \mathbf{U}^\top\mathbf{b}$ 里，$\|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 = \sum_{i \le r}(\sigma_i y_i - c_i)^2 + \sum_{i > r} c_i^2$。
- **不相交的角色：** 令 $y_i = c_i/\sigma_i$（$i \le r$）最小化残差，而令零空间坐标 $y_i = 0$（$i > r$）最小化 $\|\mathbf{x}\| = \|\mathbf{y}\|$。
:::

::: {.col .fig}
![](../img/mdl-la-min-norm.svg){.nostretch width=90%}
:::
:::
:::

::: {.slide title="作为谱滤波器的岭回归（Ridge Regression as a Spectral Filter）"}
[正则最小二乘]{.kicker}

- **为什么小的奇异值危险：** 在 $\mathbf{A}^+\mathbf{b} = \sum_{i \le r} \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\mathbf{v}_i$ 里，除以一个微小的 $\sigma_i$ 就把沿 $\mathbf{u}_i$ 的测量噪声放大 $1/\sigma_i$。
- **岭回归与截断 SVD 的滤波因子：** 岭回归 $\min_{\mathbf{x}} \|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2 + \lambda\|\mathbf{x}\|^2$（权重衰减）光滑地阻尼 $\sigma_i^2 \ll \lambda$ 的方向，而不是把它们尖锐地切掉：
  $$\mathbf{x}_\lambda = (\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})^{-1}\mathbf{A}^\top\mathbf{b} = \sum_{i=1}^r \underbrace{\frac{\sigma_i^2}{\sigma_i^2 + \lambda}}_{\text{ridge filter}} \frac{\mathbf{u}_i^\top\mathbf{b}}{\sigma_i}\,\mathbf{v}_i$$
:::

::: {.slide title="作为谱滤波器的岭回归（续）（Ridge Regression as a Spectral Filter (cont.)）"}
[正则最小二乘]{.kicker}

@svd-least-squares
:::

::: {.slide title="条件数 κ(A) = σ₁ / σᵣ（The Condition Number κ(A) = σ₁ / σᵣ）"}
[敏感性与条件]{.kicker}

::: {.cols .vc}
::: {.col}
- **极端拉伸之比：** $\kappa(\mathbf{A}) = \sigma_1/\sigma_r \ge 1$（对正交的 $\mathbf{Q}$ 有 $\kappa = 1$；对奇异矩阵有 $\kappa = \infty$）。
- **相对误差的放大：** 用 $\delta\mathbf{b}$ 扰动 $\mathbf{A}\mathbf{x} = \mathbf{b}$，把解的相对误差至多放大 $\kappa(\mathbf{A})$：$\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa(\mathbf{A})\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$。
- **Gram 矩阵的平方：** $\kappa(\mathbf{A}^\top\mathbf{A}) = (\sigma_1/\sigma_r)^2 = \kappa(\mathbf{A})^2$。
:::

::: {.col .fig .big}
@fig:ch33-la-cond-error-bound
:::
:::
:::

::: {.slide title="条件数的放大与狭窄的山谷（Condition Number Amplification & Narrow Valleys）"}
[代码与优化中的条件]{.kicker}

::: {.cols .vc}
::: {.col}
@mdl-svd-low-rank-the-condition-number
:::

::: {.col .fig}
![](../img/mdl-la-condition.svg){.nostretch width=100%}

- **梯度下降里的曲折：** 在 $\tfrac{1}{2}\|\mathbf{A}\mathbf{x} - \mathbf{b}\|^2$ 上，水平集的轴比是 $\kappa(\mathbf{A})$，而海森矩阵 $\mathbf{H} = \mathbf{A}^\top\mathbf{A}$ 的条件数是 $\kappa(\mathbf{A})^2$，使梯度下降在陡峭的谷壁之间来回弹。
:::
:::
:::

::: {.slide title="LoRA：预训练权重的低秩适配（LoRA: Low-Rank Adaptation of Pretrained Weights）"}
[现代深度学习中的 SVD]{.kicker}

::: {.cols .vc}
::: {.col}
- **并行的秩为 $k$ 的旁路：** LoRA 冻结一个预训练权重 $\mathbf{W} \in \mathbb{R}^{m \times n}$，并学习一个秩为 $k$ 的更新 $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$（$\mathbf{B} \in \mathbb{R}^{m \times k}$，$\mathbf{A} \in \mathbb{R}^{k \times n}$）：
  $$\mathbf{h} = \mathbf{W}\mathbf{x} + \mathbf{B}\mathbf{A}\mathbf{x}$$
- **$256\times$ 的参数压缩：** 对一个 $4096 \times 4096$ 的 Transformer 层（$16.8\text{M}$ 个权重），秩 $k = 8$ 只训练 $k(m+n) = 65{,}536$ 个参数（$0.39\%$），并合并进 $\mathbf{W}$，推理开销为零。
- **Eckart–Young 说什么：** 任何一个完整更新 $\Delta\mathbf{W}_{\text{full}}$ 都可以被一个秩为 $k$ 的适配器在 $\sigma_{k+1}(\Delta\mathbf{W}_{\text{full}})$ 之内配上；当*某一个*低秩更新达到低损失时 LoRA 就奏效，这是一个经验发现，而不是 Eckart–Young 的推论。
:::

::: {.col .fig}
![](../img/mdl-la-lora.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="极分解与 Muon 的 Newton–Schulz 循环（Polar Decomposition and Muon's Newton–Schulz Loop）"}
[正交化的矩阵更新]{.kicker}

::: {.cols .vc}
::: {.col}
- **极因子（$\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$）：** 最接近的正交矩阵（$\sigma_i \to 1$），Muon 用它以单位尺度更新所有活跃的方向。
- **矩阵乘法的 Newton–Schulz 循环：** 从 $\mathbf{M}/\|\mathbf{M}\|_F$ 出发迭代 $\mathbf{X}_{t+1} = \tfrac{1}{2}(3\mathbf{X}_t - \mathbf{X}_t\mathbf{X}_t^\top\mathbf{X}_t)$，把 $p(\sigma) = \tfrac{1}{2}(3\sigma - \sigma^3) \to 1$ 作用上去。
:::

::: {.col .fig}
@fig:ch33-la-muon-newton-schulz
:::
:::
:::

::: {.slide title="极分解与 Muon 的 Newton–Schulz 循环（续）（Polar Decomposition and Muon's Newton–Schulz Loop (cont.)）"}
[正交化的矩阵更新]{.kicker}

@mdl-svd-low-rank-the-svd-in-modern-deep-learning-1
:::

::: {.slide title="谱归一化与测量衰减（Spectral Normalization & Measuring Decay）"}
[控制并审计谱]{.kicker}

- **经由 $\sigma_1 = \|\mathbf{W}\|_2$ 的 Lipschitz 控制：** 因为 $\|\mathbf{W}\mathbf{x} - \mathbf{W}\mathbf{x}'\| \le \sigma_1\|\mathbf{x} - \mathbf{x}'\|$，谱归一化把 $\mathbf{W}$ 除以 $\sigma_1$ 的一个估计，这个估计由每次更新里交替幂迭代的 1 步（$\mathbf{u} \leftarrow \mathbf{W}\mathbf{v}$，$\mathbf{v} \leftarrow \mathbf{W}^\top\mathbf{u}$）来跟踪。
- **低秩必须测量，不能假定：** 把一个 $400 \times 500$ 的高斯噪声矩阵与我们中心化的猫的照片比较，说明为什么低秩压缩需要谱的衰减：

@svd-weight-spectrum
:::

::: {.slide title="概念检查：SVD、Eckart–Young 与条件（Concept Check: SVD, Eckart–Young & Conditioning）"}
[概念检查]{.kicker}

1. **奇异值与特征值：** 对特征值是 $2 \pm i$（$|\lambda| = \sqrt{5}$）的 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$，它的奇异值等于 $\sqrt{5}$ 吗？$\sigma_1, \sigma_2$ 与 $\det\mathbf{A} = 5$ 如何关联？
2. **剪切的条件数：** 剪切 $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 的奇异值是 $\sigma_1 = \varphi$ 与 $\sigma_2 = 1/\varphi$（$\varphi \approx 1.618$）。$\kappa(\mathbf{T})$ 与 $\kappa(\mathbf{T}^\top\mathbf{T})$ 是什么？
3. **欠定的伪逆：** 对单个方程 $x_1 + x_2 = 2$，伪逆返回什么解 $\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$，为什么？

::: {.d2l-note .fragment .fade-up}
**答案：**
**1.** 否：$\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}2&-1\\-1&13\end{smallmatrix}\right)$ 的特征值是 $\sigma_{1,2}^2 = (15 \pm 5\sqrt{5})/2$，给出 $\sigma_1 \approx 3.618$ 与 $\sigma_2 \approx 1.382$；它们的乘积是 $\sigma_1\sigma_2 = 5 = |\det\mathbf{A}| = |\lambda_1\lambda_2|$。
**2.** $\kappa(\mathbf{T}) = \sigma_1/\sigma_2 = \varphi / (1/\varphi) = \varphi^2 \approx 2.618$，而构造 Gram 矩阵把它平方成 $\kappa(\mathbf{T}^\top\mathbf{T}) = \varphi^4 \approx 6.854$。
**3.** $\hat{\mathbf{x}} = (1, 1)$，即直线 $x_1 + x_2 = 2$ 上离原点最近的唯一点（沿零空间向量 $(1, -1)$ 的分量为零）。
:::
:::

::: {.slide title="小结：奇异值分解（Summary: Singular Value Decomposition）"}
[要点]{.kicker}

| 概念 / 工具 | 数学表达式 | 核心性质与在深度学习中的角色 |
| :--- | :--- | :--- |
| **SVD 与并矢和** | $\mathbf{A} = \mathbf{U}\boldsymbol{\Sigma}\mathbf{V}^\top = \sum_{i=1}^r \sigma_i\mathbf{u}_i\mathbf{v}_i^\top$ | 对任何 $m \times n$ 矩阵都存在；$\mathbf{A}\mathbf{v}_i = \sigma_i\mathbf{u}_i$，且 $\sigma_i = \sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$ |
| **四个子空间与范数** | $r = \#\{\sigma_i > 0\}$，$\|\mathbf{A}\|_2 = \sigma_1$，$\|\mathbf{A}\|_F^2 = \sum \sigma_i^2$ | $\mathbf{v}_{1..r}$ 张成行空间，$\mathbf{v}_{r+1..n}$ 张成零空间，$\mathbf{u}_{1..r}$ 张成列空间，$\mathbf{u}_{r+1..m}$ 张成左零空间 |
| **Eckart–Young 与 PCA** | $\|\mathbf{A} - \mathbf{A}_k\|_2 = \sigma_{k+1}$，$\|\mathbf{A} - \mathbf{A}_k\|_F^2 = \sum_{i>k} \sigma_i^2$ | 截断 SVD $\mathbf{A}_k$ 是最优的秩为 $k$ 的近似；在中心化数据上 $\tilde{\mathbf{X}}_k$ 给出 PCA |
| **伪逆与岭回归** | $\mathbf{A}^+ = \mathbf{V}\boldsymbol{\Sigma}^+\mathbf{U}^\top$，滤波因子 $\frac{\sigma_i^2}{\sigma_i^2 + \lambda}$ | $\hat{\mathbf{x}} = \mathbf{A}^+\mathbf{b}$ 是最小范数最小二乘拟合；岭回归阻尼小 $\sigma_i$ 的噪声 |
| **条件数 $\kappa(\mathbf{A})$** | $\kappa(\mathbf{A}) = \sigma_1/\sigma_r$，$\frac{\|\delta\mathbf{x}\|}{\|\mathbf{x}\|} \le \kappa\frac{\|\delta\mathbf{b}\|}{\|\mathbf{b}\|}$ | 给误差放大和山谷的拉长加界；$\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2$ |
| **LoRA、Muon 与 Lipschitz** | $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$，$\mathbf{Q} = \mathbf{U}\mathbf{V}^\top$，$\mathbf{W}/\sigma_1$ | LoRA 压缩适配器；Newton–Schulz 为 Muon 计算 $\mathbf{U}\mathbf{V}^\top$；$\sigma_1$ 给层的拉伸加界 |
:::
