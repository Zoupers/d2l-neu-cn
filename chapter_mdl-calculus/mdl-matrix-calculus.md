# 矩阵微积分（Matrix Calculus）
:label:`sec_mdl-matrix-calculus`

前两节我们把损失（loss）当作标量（scalar）变量的函数。在 :numref:`sec_mdl-multivariable_calculus` 里，我们把它的梯度（gradient）组装成一列偏导数（partial derivative），在 :numref:`sec_mdl-chain-rule-graphs` 里，我们用一次反向传播（backward pass）穿过每个节点只有一个数的图，算出那一列。然而神经网络并不是用标量写出来的：每一层把向量（vector）映到向量，它的权重（weight）构成一个矩阵（matrix）。损失关于一个向量或一个矩阵的导数（derivative）是什么，我们又如何对整个一层一次算出它？

一个小到可以用手做的网络，说明需要什么。考虑一个有两个输入、两个 ReLU 隐藏单元和一个输出的网络，

$$
g(\mathbf x)=\mathbf w_2^\top\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b),\qquad
\mathbf W_1=\begin{pmatrix}1&2\\3&-1\end{pmatrix},\quad
\mathbf b=\begin{pmatrix}0\\-4\end{pmatrix},\quad
\mathbf w_2=\begin{pmatrix}2\\-1\end{pmatrix},
$$

其中 $\boldsymbol\varphi$ 对每个元素施加 $\max(0,\cdot)$。在 $\mathbf x=(1,1)$ 处，预激活（pre-activation）是 $\mathbf W_1\mathbf x+\mathbf b=(3,-2)$，因此第二个隐藏单元关闭，隐藏向量是 $(3,0)$，输出是 $g=6$。一次训练步对这个输出提出三个问题。第一，若输入移动一个小的 $\boldsymbol\delta$，输出改变 $2\delta_1+4\delta_2$，这是一行两个数，也就是列梯度的转置（transpose）。第二，若权重矩阵移动 $\Delta\mathbf W_1$，输出改变 $2\,\Delta W_{11}+2\,\Delta W_{12}$，并且完全不经过第二行，因此关于一个矩阵的导数本身是一个矩阵，$\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$。第三，隐藏层 $\mathbf x\mapsto\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$ 把向量映到向量。标量斜率（slope）和梯度向量都描述不了它的导数，然而输出对 $\mathbf W_1$ 的依赖只经过这一层。

这样的导数用手算时容易出人意料地出错。若你在一个方的权重矩阵上丢掉一次转置，维数仍然相符，不会报错，训练却干脆走偏。矩阵导数的参考表长达几百条，然而查公式几乎挡不住这种疏忽。

本节用一个对象和一条原则回答全部三个问题。向量值映射的导数是一个矩阵，即*雅可比矩阵*（Jacobian），定义为该映射最好的线性近似（linear approximation）。映射的复合把它们的雅可比矩阵相乘，因此网络的导数变成矩阵的乘积，每一层一个。一层所需要的每一个梯度（线性和二次型、最小二乘（least squares）、矩阵乘积，以及 softmax）都来自一个方法：写下函数的一阶改变，再把梯度读成它的系数。同一个方法产生 :numref:`sec_backprop` 里每一层所用的反向传播，以及 $\mathbf p-\mathbf y$，即 :numref:`subsec_softmax_and_derivatives` 的分类器梯度。

有三个结果值得记住：雅可比矩阵的乘积 :eqref:`eq_mdl-jacobian-product`，梯度始终与它的变量同形这条规则，以及矩阵乘积的反向法则 :eqref:`eq_mdl-matmul-vjp`。第一次阅读可以跳过链式法则（chain rule）的证明，但不能跳过微分法（:numref:`subsec_mdl-differential-method`），因为后面的一切都依赖它。

本节自始至终使用下面的导入。
```{.python .input #mdl-matrix-calculus-matrix-calculus}
#@tab mxnet
from mxnet import autograd, npx
from mxnet import np as mnp
import numpy as np
npx.set_np()
```

```{.python .input #mdl-matrix-calculus-matrix-calculus}
#@tab pytorch
import numpy as np
import torch
```

```{.python .input #mdl-matrix-calculus-matrix-calculus}
#@tab tensorflow
import numpy as np
import tensorflow as tf
```

```{.python .input #mdl-matrix-calculus-matrix-calculus}
#@tab jax
import numpy as np
import jax
from jax import numpy as jnp
```

## 雅可比矩阵（The Jacobian）
:label:`subsec_mdl-jacobian`

### 最好的线性近似（The Best Linear Approximation）

在 $\mathbf x=(1,1)$ 附近，我们网络的隐藏层是仿射的，因此那里的线性近似是精确的，没有误差可供研究。所以让我们从一张弯曲的映射开始，这里和下一节都把它当作贯穿例子，等定义到位后再回到网络：

$$
\mathbf f(x,y)=\begin{pmatrix}x+\sin y\\ y+x^2/2\end{pmatrix},\qquad
\mathbf x_0=(0.5,\ 0.5).
$$

在 $\mathbf x_0$ 处，映射取值为 $\mathbf f(\mathbf x_0)=(0.9794,\ 0.6250)$。两个输出各有两个偏导数：$\partial f_1/\partial x=1$，$\partial f_1/\partial y=\cos y=0.8776$，$\partial f_2/\partial x=x=0.5$，以及 $\partial f_2/\partial y=1$。我们把这四个数排成一个矩阵，每个输出一行，每个输入一列，

$$
\mathbf J(\mathbf x_0)=\begin{pmatrix}1&\cos 0.5\\0.5&1\end{pmatrix}
=\begin{pmatrix}1&0.8776\\0.5&1\end{pmatrix}.
$$

第 $j$ 列记录当输入 $j$ 移动时两个输出如何响应。这个矩阵就是 $\mathbf f$ 在 $\mathbf x_0$ 处的导数，意思是对小的 $\boldsymbol\delta$ 有 $\mathbf f(\mathbf x_0+\boldsymbol\delta)\approx\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$，而且没有任何别的矩阵把 $\mathbf f$ 逼近得这么紧。

在一个变量里，导数是最好的直线拟合的斜率，$f(x+\delta)\approx f(x)+f'(x)\,\delta$。向量值的推广建立在同一个局部近似上。我们说 $\mathbf f:\mathbb R^n\to\mathbb R^m$ 在 $\mathbf x$ 处*可微*（differentiable），如果存在矩阵 $\mathbf J\in\mathbb R^{m\times n}$，使得

$$
\mathbf f(\mathbf x+\boldsymbol\delta)
   = \mathbf f(\mathbf x) + \mathbf J\,\boldsymbol\delta + o(\|\boldsymbol\delta\|),
$$
:eqlabel:`eq_mdl-jacobian-linearization`

也就是说，线性模型 $\mathbf f(\mathbf x)+\mathbf J\boldsymbol\delta$ 的误差除以 $\|\boldsymbol\delta\|$，当 $\boldsymbol\delta\to\mathbf 0$ 时趋于零。只要这样的矩阵存在，它就是唯一的。我们称它为*雅可比矩阵* $\mathbf J_{\mathbf f}(\mathbf x)$，它的元素不过是偏导数：

$$
[\mathbf J_{\mathbf f}]_{ij} = \frac{\partial f_i}{\partial x_j}.
$$
:eqlabel:`eq_mdl-jacobian-entries`

要看出为什么，把扰动 $\boldsymbol\delta=t\,\mathbf e_j$（沿坐标轴 $j$ 的一小步）代入 :eqref:`eq_mdl-jacobian-linearization`，再看第 $i$ 个分量。除以 $t$ 并令 $t\to0$，无论我们从哪个矩阵 $\mathbf J$ 出发，$(i,j)$ 位置留下的都是 $\partial f_i/\partial x_j$。因此偏导数提供 $\mathbf J$ 的元素，而定义它的是线性近似。

仅有偏导数的存在并不能保证可微性。考虑 :numref:`subsec_mdl-gradient` 里的函数 $f(x,y)=2xy/(x^2+y^2)$，$f(0,0)=0$：两个偏导数在原点都是 $0$，然而沿对角线 $x=y$，$f$ 处处等于 $1$。唯一的候选雅可比矩阵是零行向量，它沿对角线的近似误差无论 $\boldsymbol\delta$ 多小都保持为 $1$，因此 $f$ 在原点没有雅可比矩阵。偏导数的连续性足以排除这种行为：若每一个偏导数 $\partial f_i/\partial x_j$ 在 $\mathbf x$ 的一个邻域（neighborhood）内存在，并且在 $\mathbf x$ 处连续，则 $\mathbf f$ 在 $\mathbf x$ 处可微 :cite:`Rudin.1976`。

:numref:`fig_mdl-cal-jacobian-ellipse` 从几何上说明这个定义：在 $\mathbf x_0$ 附近，映射的作用就像它的雅可比矩阵。围绕 $\mathbf x_0$ 的半径为 $r$ 的圆，几乎映到椭圆 $\mathbf f(\mathbf x_0)+\mathbf J\boldsymbol\delta$（$\|\boldsymbol\delta\|=r$）上，其半轴是 $r$ 乘以 $\mathbf J$ 的奇异值（singular value）（如 :numref:`sec_mdl-svd-low-rank` 所示，任何矩阵都把单位圆映到具有这些半轴的椭圆上）。这里奇异值是 $1.706$ 与 $0.329$，因此半径 $0.35$ 的圆变成半轴为 $0.60$ 与 $0.12$ 的椭圆。真像与椭圆之间的最大缺口在 $r=0.35$ 处是 $0.061$，在 $r=0.175$ 处是 $0.015$：把半径减半，缺口就缩小四倍。

![可微映射在局部就是它的雅可比矩阵。围绕 $\mathbf x_0=(0.5,0.5)$ 的两个半径为 $0.35$ 与 $0.175$ 的圆（左），以及它们在 $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ 下的像（右，蓝色），对照椭圆 $\mathbf f(\mathbf x_0)+\mathbf J(\mathbf x_0)\boldsymbol\delta$（橙色，虚线）。每个椭圆的半轴是半径乘以 $\mathbf J$ 的奇异值 $1.71$ 与 $0.33$。把半径减半，像与椭圆之间的最大缺口从 $0.061$ 降到 $0.015$，这就是 $o(\|\boldsymbol\delta\|)$ 余项。](../img/mdl-cal-jacobian-ellipse.svg)
:label:`fig_mdl-cal-jacobian-ellipse`

定义保证线性模型的误差除以 $\|\boldsymbol\delta\|$ 趋于零，但没有说有多快。让我们一次把扰动缩小十倍，并检查这个比值。
```{.python .input #matrix-calculus-autodiff-jacobian-finite-diff}
def f(v):                                   # the running map, R^2 -> R^2
    x, y = v
    return np.array([x + np.sin(y), y + x**2 / 2])

def J(v):                                   # its Jacobian, entry by entry
    x, y = v
    return np.array([[1.0, np.cos(y)], [x, 1.0]])

x0 = np.array([0.5, 0.5])
for s in [1, 0.1, 0.01, 0.001]:
    delta = s * np.array([0.2, 0.1])
    err = np.linalg.norm(f(x0 + delta) - f(x0) - J(x0) @ delta)
    print(f'|delta| = {np.linalg.norm(delta):.1e}   '
          f'error / |delta| = {err / np.linalg.norm(delta):.1e}')
```

比值从 $0.09$ 降到 $0.009$、$0.0009$ 与 $0.00009$。它趋于零，确认了定义里的 $o(\|\boldsymbol\delta\|)$ 余项（remainder）。还要注意，每当 $\|\boldsymbol\delta\|$ 缩小十倍，它也下降十倍，这意味着误差本身下降一百倍，并且是 $O(\|\boldsymbol\delta\|^2)$。定义只保证第一条性质；更快的二次衰减成立，是因为 $\mathbf f$ 有连续的二阶导数。

### 梯度、海森矩阵，以及导数的形状（Gradients, Hessians, and the Shape of a Derivative）

:numref:`sec_mdl-multivariable_calculus` 里的梯度与海森矩阵（Hessian）都是雅可比矩阵的特例。这样看，就解决了每一次手算推导都会遇到的形状问题：一个导数是行还是列，以及关于一个矩阵的导数应当如何排列。

对标量值函数 $f:\mathbb R^n\to\mathbb R$（$m=1$），雅可比矩阵是单独一行，$\partial f/\partial\mathbf x=[\partial f/\partial x_1,\ldots,\partial f/\partial x_n]$，而 :eqref:`eq_mdl-jacobian-linearization` 变成一阶展开 $f(\mathbf x+\boldsymbol\delta)\approx f(\mathbf x)+(\partial f/\partial\mathbf x)\,\boldsymbol\delta$。在 :numref:`sec_mdl-multivariable_calculus` 里我们把梯度写成列向量。两者不过互为转置，

$$
\nabla_{\mathbf x} f = \Bigl(\frac{\partial f}{\partial\mathbf x}\Bigr)^{\!\top},
$$
:eqlabel:`eq_mdl-grad-is-jacobian-transpose`

本书两种都用，各有各的用途。向量值映射的雅可比矩阵是 $m\times n$，每个输出一行，因此下面的链式法则复合时不需要转置。标量的梯度是列向量 $\nabla_{\mathbf x}f$，与 $\mathbf x$ 同形，这样优化器（optimizer）就可以直接减去它们。对我们开篇的网络，$\partial g/\partial\mathbf x=(2,\ 4)$ 是一个 $1\times2$ 的雅可比矩阵，而 $\nabla_{\mathbf x}g=(2,4)^\top$ 是列梯度。

矩阵 $\mathbf W\in\mathbb R^{p\times q}$ 的标量函数还需要一条约定。我们把它的梯度 $\nabla_{\mathbf W}f$ 定义为元素为 $\partial f/\partial W_{ij}$ 的 $p\times q$ 矩阵，与 $\mathbf W$ 同形。一阶展开于是写成

$$
f(\mathbf W+\mathbf E)=f(\mathbf W)+\langle\nabla_{\mathbf W}f,\ \mathbf E\rangle+o(\|\mathbf E\|),
\qquad
\langle\mathbf A,\mathbf B\rangle=\operatorname{tr}(\mathbf A^\top\mathbf B)=\sum_{ij}A_{ij}B_{ij},
$$
:eqlabel:`eq_mdl-matrix-gradient`

其中内积（inner product） $\langle\cdot,\cdot\rangle$ 把两个同形矩阵逐元素相乘再把乘积相加，正如把矩阵拉平成向量后的普通点积。用话说，$f$ 的一阶改变是所有元素上“敏感度乘以拨动”的和。在开篇例子里，$\nabla_{\mathbf W_1}g$ 是 $2\times2$ 矩阵 $\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$，而 $\langle\nabla_{\mathbf W_1}g,\Delta\mathbf W_1\rangle=2\,\Delta W_{11}+2\,\Delta W_{12}$ 恢复了我们早先找到的改变。这给本节的每一个公式一条单独的健全性检查：梯度始终与它的变量同形。若推导出的梯度不是这样，就是缺了一次转置。

再微一次分就带出海森矩阵。梯度场 $\nabla f:\mathbb R^n\to\mathbb R^n$ 本身是一个向量值映射，它的雅可比矩阵是二阶偏导数的矩阵，即海森矩阵 $\mathbf H_f$，其元素为 $[\mathbf H_f]_{ij}=\partial^2 f/\partial x_i\partial x_j$。严格地说，$[\mathbf J_{\nabla f}]_{ij}=\partial^2 f/\partial x_j\partial x_i$ 以相反的次序取两个导数，但只要混合偏导数连续，两者就一致，并且 $\mathbf H_f$ 对称（:numref:`sec_mdl-multivariable_calculus` 的 Clairaut–Schwarz 定理）。

## 雅可比矩阵的链式法则（The Chain Rule for Jacobians）

神经网络是层的复合。在标量的图上，链式法则把从输入到输出的每一条路径上的导数之积求和（:numref:`subsec_mdl-chain-rule-paths`）。当层是向量值映射时，路径上的和变成矩阵乘积。

### 复合作为矩阵乘积（Composition as a Matrix Product）

**命题（链式法则）。** *若 $\mathbf f:\mathbb R^n\to\mathbb R^p$ 在 $\mathbf x$ 处可微，并且 $\mathbf g:\mathbb R^p\to\mathbb R^m$ 在 $\mathbf f(\mathbf x)$ 处可微，则 $\mathbf g\circ\mathbf f$ 在 $\mathbf x$ 处可微，并且*

$$
\mathbf J_{\mathbf g\circ\mathbf f}(\mathbf x)
   = \mathbf J_{\mathbf g}\!\bigl(\mathbf f(\mathbf x)\bigr)\,\mathbf J_{\mathbf f}(\mathbf x).
$$
:eqlabel:`eq_mdl-jacobian-chain`

**证明。** 记 $\mathbf y=\mathbf f(\mathbf x)$，$\mathbf A=\mathbf
J_{\mathbf f}(\mathbf x)$，$\mathbf B=\mathbf J_{\mathbf g}(\mathbf y)$。想法不过是把 $\mathbf f$ 的线性模型代入 $\mathbf g$ 的线性模型。由 :eqref:`eq_mdl-jacobian-linearization`，$\mathbf f(\mathbf x+\boldsymbol\delta)=\mathbf y+\mathbf A\boldsymbol\delta
+o(\|\boldsymbol\delta\|)$。把这个位移称为 $\boldsymbol\eta=\mathbf A\boldsymbol\delta+o(\|\boldsymbol\delta\|)$，再把它传给 $\mathbf g$，得到

$$
\mathbf g\bigl(\mathbf f(\mathbf x+\boldsymbol\delta)\bigr)
   = \mathbf g(\mathbf y) + \mathbf B\,\boldsymbol\eta + o(\|\boldsymbol\eta\|)
   = \mathbf g(\mathbf y) + \mathbf B\mathbf A\,\boldsymbol\delta + o(\|\boldsymbol\delta\|).
$$

第二个等号依赖两条事实。第一，把 $o(\|\boldsymbol\delta\|)$ 余项乘以固定矩阵 $\mathbf B$，它仍然是 $o(\|\boldsymbol\delta\|)$。第二，因为 $\|\boldsymbol\eta\|\le\|\mathbf A\|\,\|\boldsymbol\delta\|+o(\|\boldsymbol\delta\|)$ 被 $\|\boldsymbol\delta\|$ 的一个常数倍所界，来自 $\mathbf g$ 的余项 $o(\|\boldsymbol\eta\|)$ 也是 $o(\|\boldsymbol\delta\|)$；这是并非纯代数的那一步。因此 $\boldsymbol\delta$ 的系数是一个满足 :eqref:`eq_mdl-jacobian-linearization` 的矩阵，由唯一性，它就是复合的雅可比矩阵：$\mathbf J_{\mathbf g\circ\mathbf f}=\mathbf B\mathbf A$。$\blacksquare$

看乘积的单个元素，就恢复标量的路径求和：$[\mathbf B\mathbf A]_{ik}=\sum_j (\partial g_i/\partial y_j)(\partial f_j/\partial x_k)$ 对所有中间变量 $y_j$ 求和，也就是沿从 $x_k$ 到 $g_i$ 的每条路径的导数之积。

### 网络的雅可比矩阵（The Jacobian of a Network）

回到开篇的网络，我们可以把它看成三个映射的复合：仿射变换 $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$，ReLU 激活 $\mathbf h=\boldsymbol\varphi(\mathbf a)$，以及线性输出 $g=\mathbf w_2^\top\mathbf h$。第一个映射已经是仿射的，因此它的雅可比矩阵是 $\mathbf W_1$；偏置（bias）平移取值，而不改变斜率。ReLU 独立地作用在每个元素上，在 $a_i>0$ 处斜率为 $1$，在 $a_i<0$ 处为 $0$，因此它的雅可比矩阵是由这些斜率的*掩码*（mask） $\mathbf m$ 形成的对角矩阵 $\operatorname{diag}(\mathbf m)$。最后，输出映射的雅可比矩阵是 $\mathbf w_2^\top$。在 $\mathbf x=(1,1)$ 处，$\mathbf a=(3,-2)$，$\mathbf m=(1,0)$，链式法则把三个因子相乘：

$$
\mathbf J_g(\mathbf x)=\mathbf w_2^\top\operatorname{diag}(\mathbf m)\,\mathbf W_1
=\begin{pmatrix}2&-1\end{pmatrix}\begin{pmatrix}1&0\\0&0\end{pmatrix}\begin{pmatrix}1&2\\3&-1\end{pmatrix}
=\begin{pmatrix}2&0\end{pmatrix}\begin{pmatrix}1&2\\3&-1\end{pmatrix}
=\begin{pmatrix}2&4\end{pmatrix}.
$$

掩码把 $\mathbf w_2^\top$ 的第二个元素清零，因此 $\mathbf W_1$ 的第二行永远到不了输出：一个不活跃单元的权重对导数毫无贡献（:numref:`fig_mdl-cal-relu-net-jacobian`）。所得的行 $(2,4)$ 与开篇的改变 $2\delta_1+4\delta_2$ 相符。在另一个输入处，掩码改变，雅可比矩阵也随之改变。例如在 $\mathbf x=(2,-3)$ 处，预激活是 $(-4,5)$，掩码翻成 $(0,1)$，而 $\mathbf J_g=(0,\ -1)\,\mathbf W_1=(-3,\ 1)$。因为 ReLU 是分段线性的，沿每个轴的有限差分，对任何小到足以保持掩码不动的步长，都精确地再现这些元素（练习 :exref:`ex_mdl-matrix-calculus-relu-jacobian`）。

![2-2-1 ReLU 网络在 $\mathbf x=(1,1)$ 处的雅可比矩阵是三个矩阵的乘积。第二个单元的预激活是 $-2$，因此它的掩码元素是 $0$，$\mathbf W_1$ 的第二行到不了输出：$\mathbf J_g=\mathbf w_2^\top\operatorname{diag}(1,0)\,\mathbf W_1=(2,\ 4)$。](../img/mdl-cal-relu-net-jacobian.svg)
:label:`fig_mdl-cal-relu-net-jacobian`

每一个多层感知机（multilayer perceptron）都由同样的两类因子建成。全连接层（dense layer） $\mathbf x\mapsto\mathbf W\mathbf x$ 的雅可比矩阵是 $\mathbf W$。逐元（elementwise）激活 $\boldsymbol\varphi(\mathbf x)=(\varphi(x_1),\ldots,\varphi(x_n))$ 不耦合不同的坐标，因此它的雅可比矩阵是对角的：$\mathbf J_{\boldsymbol\varphi}(\mathbf x)=\operatorname{diag}\bigl(\varphi'(x_1),\ldots,\varphi'(x_n)\bigr)$。这假设 $\varphi$ 在每一个 $x_i$ 处可微；ReLU 在 $0$ 处没有导数，框架在那里按约定提供一个固定值（:numref:`sec_mdl-tangent-fails`）。深度为 $K$ 的网络是复合 $\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1$，反复使用 :eqref:`eq_mdl-jacobian-chain`，把它的导数变成单独一个乘积，

$$
\mathbf J = \mathbf J_K\,\mathbf J_{K-1}\cdots\mathbf J_1,
$$
:eqlabel:`eq_mdl-jacobian-product`

每个因子在它自己那一层的输入处取值。对交替的全连接层与激活，这变成 $\mathbf J=\operatorname{diag}(\boldsymbol\varphi_K')\,\mathbf W_K\cdots
\operatorname{diag}(\boldsymbol\varphi_1')\,\mathbf W_1$：权重矩阵与对角矩阵交错。因为用对角矩阵乘一个向量不过是缩放每个元素，每个激活因子花费 $O(n)$ 次运算，而不是 $O(n^2)$。

现在让我们在代码里定义这个 2-2-1 网络，本节后面还会复用它，并把乘积 $\mathbf w_2^\top\operatorname{diag}(\mathbf m)\mathbf W_1$ 与自动微分（automatic differentiation）返回的梯度比较。
```{.python .input #mdl-matrix-calculus-the-jacobian-of-a-network}
#@tab mxnet
W1, b = mnp.array([[1.0, 2.0], [3.0, -1.0]]), mnp.array([0.0, -4.0])
w2, x = mnp.array([2.0, -1.0]), mnp.array([1.0, 1.0])

def g(x, W1, b, w2):                         # the 2-2-1 ReLU network
    return mnp.dot(w2, npx.relu(mnp.dot(W1, x) + b))

m = (mnp.dot(W1, x) + b > 0).astype('float32')   # the ReLU mask
x.attach_grad()
with autograd.record():
    out = g(x, W1, b, w2)
out.backward()
print('by hand    :', mnp.dot(mnp.dot(w2, mnp.diag(m)), W1).asnumpy())
print('by autograd:', x.grad.asnumpy())
```

```{.python .input #mdl-matrix-calculus-the-jacobian-of-a-network}
#@tab pytorch
W1, b = torch.tensor([[1.0, 2.0], [3.0, -1.0]]), torch.tensor([0.0, -4.0])
w2, x = torch.tensor([2.0, -1.0]), torch.tensor([1.0, 1.0])

def g(x, W1, b, w2):                         # the 2-2-1 ReLU network
    return w2 @ torch.relu(W1 @ x + b)

m = (W1 @ x + b > 0).float()                 # the ReLU mask
print('by hand    :', (w2 @ torch.diag(m) @ W1).numpy())
print('by autograd:', torch.func.grad(g)(x, W1, b, w2).numpy())
```

```{.python .input #mdl-matrix-calculus-the-jacobian-of-a-network}
#@tab tensorflow
W1, b = tf.constant([[1.0, 2.0], [3.0, -1.0]]), tf.constant([0.0, -4.0])
w2, x = tf.constant([2.0, -1.0]), tf.constant([1.0, 1.0])

def g(x, W1, b, w2):                         # the 2-2-1 ReLU network
    return tf.tensordot(w2, tf.nn.relu(tf.linalg.matvec(W1, x) + b), 1)

m = tf.cast(tf.linalg.matvec(W1, x) + b > 0, tf.float32)   # the ReLU mask
with tf.GradientTape() as tape:
    tape.watch(x)
    out = g(x, W1, b, w2)
print('by hand    :', (w2[None, :] @ tf.linalg.diag(m) @ W1)[0].numpy())
print('by autograd:', tape.gradient(out, x).numpy())
```

```{.python .input #mdl-matrix-calculus-the-jacobian-of-a-network}
#@tab jax
W1, b = jnp.array([[1.0, 2.0], [3.0, -1.0]]), jnp.array([0.0, -4.0])
w2, x = jnp.array([2.0, -1.0]), jnp.array([1.0, 1.0])

def g(x, W1, b, w2):                         # the 2-2-1 ReLU network
    return w2 @ jax.nn.relu(W1 @ x + b)

m = (W1 @ x + b > 0).astype(jnp.float32)     # the ReLU mask
print('by hand    :', np.asarray(w2 @ jnp.diag(m) @ W1))
print('by autograd:', np.asarray(jax.grad(g)(x, W1, b, w2)))
```

两行都印出 $(2,4)$，正如所料。

乘积 :eqref:`eq_mdl-jacobian-product` 也告诉我们，导数穿过深层网络时可以长到多大、缩到多小。当每一个因子都是同一个矩阵 $\mathbf W$（就像循环网络（recurrent network）在每一步施加同一个权重矩阵，先不管激活）时，乘积简化为 $\mathbf W^K$。对可对角化的矩阵 $\mathbf W=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$，我们有 $\mathbf W^K=\mathbf V\boldsymbol\Lambda^K\mathbf V^{-1}$，因此对大的 $K$，它的范数（norm）像 $|\lambda_{\max}|^K$ 那样增长或收缩，其中 $\lambda_{\max}$ 是模最大的特征值（eigenvalue）：$0.9^{50}\approx0.005$，而 $1.1^{50}\approx117$。这种指数缩放就是深层网络与循环网络的梯度消失（vanishing gradient）与梯度爆炸（exploding gradient）问题（:numref:`sec_numerical_stability`，:numref:`sec_bptt`）。要记住，$|\lambda_{\max}|^K$ 只描述长期速率。当 $\mathbf V$ 里的特征向量远离正交（orthogonal）时，乘积可以先增长许多步，最终才衰减（:numref:`subsec_mdl-transient-growth`），而不同因子的乘积由奇异值而不是特征值支配（:numref:`subsec_mdl-jacobian-products`）。

然而要注意 :eqref:`eq_mdl-jacobian-product` 对训练的一个重要限制：它给出的是关于*输入*的导数。权重矩阵 $\mathbf W_k$ 在其中作为固定因子出现，而不是作为变量，因此它还没有告诉我们当一个权重改变时输出如何变化。计算权重梯度还需要每一层多一条法则，:numref:`subsec_mdl-layer-vjp` 推导它，并把它用到同一个网络上。

### 乘法的次序（The Order of Multiplication）

因为矩阵乘法可结合，我们可以按任何次序给乘积 :eqref:`eq_mdl-jacobian-product` 加括号，并得到完全相同的矩阵。然而不同的加括号方式在代价上差别极大，相差的因子随网络的宽度增长。训练时我们要的是标量损失 $\ell$ 的梯度，因此链从左边以一个行向量开始：损失关于最后一层输出 $\mathbf h_K$ 的 $1\times h$ 雅可比矩阵 $\mathbf u^\top=\partial\ell/\partial\mathbf h_K$。从左边乘，每一个中间结果都保持为行向量，因此每一步都是矩阵–向量积。改为从右边乘，则会一路形成昂贵的矩阵–矩阵积，直到行向量终于到达末端。便宜的次序是让每一步都保持为矩阵–向量积的那一种。

一次快速的运算计数把差距说具体。考虑 $\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$，形状为 $1\times h$、$h\times h$、$h\times h$ 与 $h\times n$，取 $h=n=1000$，并回忆 $p\times q$ 矩阵乘 $q\times r$ 矩阵花费 $pqr$ 次乘法。从左边，我们做三次矩阵–向量积，一共 $h^2+h^2+hn=3\times10^6$ 次乘法。从右边，先形成 $\mathbf J_2\mathbf J_1$，再形成 $\mathbf J_3(\mathbf J_2\mathbf J_1)$，各花费 $h^2n=10^9$ 次乘法，最后与 $\mathbf u^\top$ 的乘积再加 $hn=10^6$，合计 $2.001\times10^9$。三百万对二十亿，因子大约是 $670$，即 $2h/3$（:numref:`fig_mdl-cal-jacobian-chain-order`）。

![$\mathbf u^\top\mathbf J_3\mathbf J_2\mathbf J_1$ 的两种次序，$h=n=1000$。从左边，每一个中间结果都是 $1\times h$ 的行，每一步都是矩阵–向量积：$3\times10^6$ 次乘法。从右边，前两步是各 $10^9$ 次乘法的矩阵–矩阵积。决定代价的是形状，而不是深度。](../img/mdl-cal-jacobian-chain-order.svg)
:label:`fig_mdl-cal-jacobian-chain-order`

这两种次序对应穿过网络的两个方向。从左边乘，把输出的敏感度向后穿过各层传播，每一层花费一次矩阵–向量积。从右边乘，是当一个列向量 $\mathbf v$ 站在链的右端时的便宜次序：它把单独一个输入方向向前传播，并给出 $\mathbf J\mathbf v$。把这两种次序自动化的算法，称为反向模式（reverse mode）与前向模式（forward mode）的自动微分（:numref:`sec_mdl-matrix-calculus-autodiff`）。

上面的计数假设各层等宽。当因子的形状不同时，从一端到另一端的次序都不一定最优。对一条链，最便宜的加括号可以用动态规划找到（练习 :exref:`ex_mdl-matrix-calculus-chain-order`）；对一般的计算图（computation graph），这个问题是 NP 完全的 :cite:`Naumann.2008`。

## 关于向量与矩阵的导数（Derivatives with Respect to Vectors and Matrices）
:label:`subsec_mdl-matrix-identities`

训练一层，需要标量损失关于向量和矩阵的梯度：它的输入、它的权重，以及它的偏置。本节我们用一个方法推导所需要的每一个梯度，这个方法自动把每个结果返回成它的变量的形状。

### 微分法（The Differential Method）
:label:`subsec_mdl-differential-method`

把 $d\mathbf x$ 写成变量的小扰动，把 $df$ 写成 $f$ 的所得改变中关于 $d\mathbf x$ 为线性的那一部分，也就是 :eqref:`eq_mdl-jacobian-linearization` 里把 $\boldsymbol\delta$ 改名为 $d\mathbf x$ 的项 $\mathbf J\boldsymbol\delta$。由 :eqref:`eq_mdl-jacobian-linearization` 与 :eqref:`eq_mdl-matrix-gradient`，这个线性部分是与梯度的内积，

$$
df=\langle\nabla f,\ d\mathbf x\rangle,
$$
:eqlabel:`eq_mdl-differential-rule`

对向量变量（$\langle\mathbf a,\mathbf b\rangle=\mathbf a^\top\mathbf b$）和矩阵变量都成立。我们可以从两个方向读 :eqref:`eq_mdl-differential-rule`。给定梯度，它告诉我们 $f$ 如何响应一次拨动。给定 $f$，它给出梯度的直接配方：用通常的微分法则计算 $df$，把它整理成 $\langle\mathbf M,\,d\mathbf x\rangle$ 的形式，再读出 $\nabla f=\mathbf M$。这种读法没有歧义，因为 $d\mathbf x$ 的线性函数只能对唯一的一个 $\mathbf M$ 写成 $\langle\mathbf M,d\mathbf x\rangle$：把 $d\mathbf x$ 取成在位置 $(i,j)$ 为 $1$、其余为零的矩阵，就分离出 $M_{ij}$。

四条熟悉的法则就足以计算 $df$。第一，微分是线性的。第二，它服从乘积法则 $d(\mathbf A\mathbf B)=d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$，因为展开 $(\mathbf A+d\mathbf A)(\mathbf B+d\mathbf B)$ 与 $\mathbf A\mathbf B+d\mathbf A\,\mathbf B+\mathbf A\,d\mathbf B$ 只相差二阶项 $d\mathbf A\,d\mathbf B$。第三，它与转置交换，$d(\mathbf A^\top)=(d\mathbf A)^\top$。第四，逐元素施加的标量函数在每个元素上服从标量链式法则，$d\varphi(\mathbf X)=\varphi'(\mathbf X)\odot d\mathbf X$，其中 $\odot$ 表示逐元乘法。

要把 $df$ 整理成 $\langle\mathbf M,d\mathbf x\rangle$ 的形式，我们还需要一个工具。*搬移法则*（move rule）把站在 $d\mathbf x$ 旁边的因子搬到内积的另一侧：

$$
\langle\mathbf A,\ \mathbf B\mathbf C\rangle
=\langle\mathbf B^\top\mathbf A,\ \mathbf C\rangle
=\langle\mathbf A\mathbf C^\top,\ \mathbf B\rangle,
$$

它直接来自迹（trace）的循环性质，$\operatorname{tr}(\mathbf X\mathbf Y)=\operatorname{tr}(\mathbf Y\mathbf X)$：$\operatorname{tr}(\mathbf A^\top\mathbf B\mathbf C)=\operatorname{tr}\bigl((\mathbf B^\top\mathbf A)^\top\mathbf C\bigr)
=\operatorname{tr}(\mathbf C\mathbf A^\top\mathbf B)=\operatorname{tr}\bigl((\mathbf A\mathbf C^\top)^\top\mathbf B\bigr)$。用话说，变量左边的因子搬过去时，作为它的转置出现在左边，而右边的因子搬过去时，作为它的转置出现在右边。逐元因子搬过去时不变，$\langle\mathbf A,\mathbf B\odot\mathbf C\rangle=\langle\mathbf A\odot\mathbf B,\mathbf C\rangle$，因为两边都等于 $\sum_{ij}A_{ij}B_{ij}C_{ij}$。

两个最简单的情形各只占一行。对线性型，$d(\mathbf a^\top\mathbf x)=\mathbf a^\top d\mathbf x=\langle\mathbf a,d\mathbf x\rangle$，因此 $\nabla_{\mathbf x}\,\mathbf a^\top\mathbf x=\mathbf a$。对二次型，乘积法则打中 $\mathbf x$ 的两份副本：

$$
\begin{aligned}
d(\mathbf x^\top\mathbf A\mathbf x)
&=d\mathbf x^\top\mathbf A\mathbf x+\mathbf x^\top\mathbf A\,d\mathbf x
=\mathbf x^\top\mathbf A^\top d\mathbf x+\mathbf x^\top\mathbf A\,d\mathbf x \\
&=\bigl\langle(\mathbf A+\mathbf A^\top)\mathbf x,\ d\mathbf x\bigr\rangle.
\end{aligned}
$$

在第二个等号里，我们转置了一个 $1\times1$ 矩阵：$d\mathbf x^\top\mathbf A\mathbf x$ 是标量，因此它等于它自己的转置 $\mathbf x^\top\mathbf A^\top d\mathbf x$。读出系数，得到 $\nabla_{\mathbf x}\,\mathbf x^\top\mathbf A\mathbf x=(\mathbf A+\mathbf A^\top)\mathbf x$，只要 $\mathbf A$ 对称，它就简化为 $2\mathbf A\mathbf x$。

把指标写出来是第二条路线。逐元素地，同一个导数是 $\partial\bigl(\sum_{ij}x_iA_{ij}x_j\bigr)/\partial x_k=\sum_jA_{kj}x_j+\sum_ix_iA_{ik}$，恢复 $(\mathbf A+\mathbf A^\top)\mathbf x$ 的第 $k$ 个元素。指标推导更长，但它们对转置没有疑问；:numref:`sec_backprop` 用它们推导矩阵乘积法则。

对任何矩阵恒等式的一次快速健全性检查，是把每个矩阵都设成 $1\times1$，此时公式必须化成熟悉的标量法则。我们的二次型梯度通过了，因为 $\frac{d}{dx}(ax^2)=2ax=(a+a)x$。这个 *$1\times1$ 检查*可靠地抓住错误的系数或缺失的项，但对转置和因子次序是瞎的，因为 $1\times1$ 矩阵可交换，并且等于它们自己的转置。形状规则抓住大多数转置错误，不幸的是当因子是方阵时抓不住，而这正是本节开头警告的那个陷阱。对方的因子，只有数值检查能抓住错误。取 $\mathbf A=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ 与 $\mathbf x=(1,2)$。则 $\mathbf x^\top\mathbf A\mathbf x=x_1x_2$，其真梯度 $(x_2,x_1)=(2,1)$ 等于 $(\mathbf A+\mathbf A^\top)\mathbf x$。由标量法则 $2ax$ 提示的朴素猜测 $2\mathbf A\mathbf x=(4,0)$，通过了 $1\times1$ 检查，形状也对，却仍然是错的。

微分法处理矩阵变量不需要额外的力气。对最小二乘损失 $\ell=\|\mathbf W\mathbf x-\mathbf y\|^2$，残差（residual） $\mathbf r=\mathbf W\mathbf x-\mathbf y$，变动 $\mathbf W$ 给出 $d\mathbf r=d\mathbf W\,\mathbf x$，搬移法则把 $\mathbf x$ 移到另一侧：$d\ell=2\mathbf r^\top d\mathbf r=\langle 2\mathbf r,\ d\mathbf W\,\mathbf x\rangle
=\langle2\mathbf r\mathbf x^\top,\ d\mathbf W\rangle$。因此，

$$
\nabla_{\mathbf W}\|\mathbf W\mathbf x-\mathbf y\|^2 = 2\,(\mathbf W\mathbf x-\mathbf y)\,\mathbf x^\top,
$$
:eqlabel:`eq_mdl-lstsq-grad`

这是残差与输入的一个秩一外积（outer product），自动具有 $\mathbf W$ 的形状。当改为变动 $\mathbf x$ 时，$d\mathbf r=\mathbf W\,d\mathbf x$，并且 $\nabla_{\mathbf x}\ell=2\mathbf W^\top\mathbf r$。两种情形里，梯度都是残差的两倍，乘以那个乘在变量上的因子的转置。

### 一层的反向法则（Backward Rules of a Layer）
:label:`subsec_mdl-layer-vjp`

在网络内部，一层 $\mathbf Y=\mathbf F(\mathbf X)$ 是以标量损失 $\ell$ 结束的长计算中的一步。形成它的完整雅可比矩阵根本谈不上：一个 $1000\times1000$ 的权重矩阵作用在 $1000$ 个例子的小批量（minibatch）上，从 $10^6$ 个权重产生 $10^6$ 个输出，因此输出关于权重的雅可比矩阵会有 $10^{12}$ 个元素。幸运的是，反向传播需要的少得多。一层必须做的全部事情，是把损失关于它的输出的梯度，变成关于它的输入和权重的梯度。沿用 :numref:`subsec_mdl-backpropagation`，我们把 $\bar{\mathbf Y}=\nabla_{\mathbf Y}\ell$ 写成 $\mathbf Y$ 的伴随（adjoint），现在它是一个与 $\mathbf Y$ 同形的矩阵，保存损失关于 $\mathbf Y$ 每个元素的全导数。

**命题（一层的反向法则）。** *设 $\mathbf Y=\mathbf F(\mathbf X)$ 在 $\mathbf X$ 处可微，并且 $\ell$ 是 $\mathbf Y$ 的可微标量函数。则复合 $\ell(\mathbf F(\mathbf X))$ 的伴随 $\bar{\mathbf X}$ 是满足下式的唯一矩阵*

$$
\langle\bar{\mathbf X},\ d\mathbf X\rangle=\langle\bar{\mathbf Y},\ d\mathbf Y\rangle
\quad\textit{for every } d\mathbf X,
$$

*其中 $d\mathbf Y$ 是 $d\mathbf X$ 引起的 $\mathbf F$ 的一阶改变。*

**证明。** 由链式法则 :eqref:`eq_mdl-jacobian-chain`（把矩阵看成拉平的向量），复合的线性部分是把 $\ell$ 的线性部分作用到 $\mathbf F$ 的线性部分上：$d\ell=\langle\bar{\mathbf Y},d\mathbf Y\rangle$。因为 $d\mathbf Y$ 关于 $d\mathbf X$ 是线性的，$d\ell$ 也是，这意味着它可以写成 $\langle\mathbf M,d\mathbf X\rangle$，其中矩阵 $\mathbf M$ 唯一。由 :eqref:`eq_mdl-differential-rule`，$\mathbf M=\bar{\mathbf X}$。$\blacksquare$

实践中，应用这个命题就归结为应用搬移法则。对 $d\mathbf y=\mathbf J\,d\mathbf x$ 的向量层，它给出 $\langle\bar{\mathbf y},\mathbf J\,d\mathbf x\rangle=\langle\mathbf J^\top\bar{\mathbf y},d\mathbf x\rangle$，因此 $\bar{\mathbf x}=\mathbf J^\top\bar{\mathbf y}$：一层的反向法则不过是它的线性化的转置。线性映射的转置也称为它的伴随，这个名字就是从这里来的。写成 $\bar{\mathbf x}^\top=\bar{\mathbf y}^\top\mathbf J$，这正是 :eqref:`eq_mdl-jacobian-product` 里从左到右次序的一步。行向量乘雅可比矩阵称为*向量–雅可比积*（vector–Jacobian product）。这个命题让我们在从不形成雅可比矩阵的情况下，对矩阵变量计算它。

深度学习里最频繁的导数是矩阵乘积的导数。取决于我们处理的是小批量还是单个向量，权重站在数据的右边或左边，因此让我们把两种布局一起推导。小批量 $\mathbf X\in\mathbb R^{n\times d}$，每行一个例子（正文自始至终的约定），乘以权重矩阵 $\mathbf W\in\mathbb R^{d\times q}$，产生 $\mathbf Y=\mathbf X\mathbf W$。乘积法则给出 $d\mathbf Y=d\mathbf X\,\mathbf W+\mathbf X\,d\mathbf W$，搬移法则把内积按变量拆开：$\langle\bar{\mathbf Y},d\mathbf X\,\mathbf W\rangle+\langle\bar{\mathbf Y},\mathbf X\,d\mathbf W\rangle
=\langle\bar{\mathbf Y}\mathbf W^\top,d\mathbf X\rangle+\langle\mathbf X^\top\bar{\mathbf Y},d\mathbf W\rangle$。读出两个系数，得到

$$
\bar{\mathbf X}=\bar{\mathbf Y}\,\mathbf W^\top,\qquad
\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}.
$$
:eqlabel:`eq_mdl-matmul-vjp`

对写成列向量的单个例子 $\mathbf y=\mathbf W\mathbf x$，完全相同的计算给出

$$
\bar{\mathbf W}=\bar{\mathbf y}\,\mathbf x^\top,\qquad
\bar{\mathbf x}=\mathbf W^\top\bar{\mathbf y},
$$

与 :eqref:`eq_mdl-lstsq-grad` 的模式相符：权重梯度是输出伴随与输入的外积。两种布局不过互为转置。若 $\mathbf x_i^\top$ 与 $\bar{\mathbf y}_i^\top$ 是 $\mathbf X$ 与 $\bar{\mathbf Y}$ 的行，小批量公式 $\mathbf X^\top\bar{\mathbf Y}=\sum_i\mathbf x_i\bar{\mathbf y}_i^\top$ 对每个例子把这样一个外积加起来。

因此线性层的反向传播由两个矩阵乘积组成，每一个都与前向乘积同样大小：前向传播花费 $ndq$ 次乘法，反向传播花费 $2ndq$。检查形状确认两次转置：$\bar{\mathbf Y}\mathbf W^\top$ 像 $\mathbf X$ 一样是 $n\times d$，而 $\mathbf X^\top\bar{\mathbf Y}$ 像 $\mathbf W$ 一样是 $d\times q$。更精细的矩阵运算（逆、行列式（determinant）与分解）的反向法则，来自完全相同的方法 :cite:`Giles.2008b`。

再有两层，就凑成一个多层感知机。逐元激活 $\mathbf Y=\boldsymbol\varphi(\mathbf X)$ 有 $d\mathbf Y=\varphi'(\mathbf X)\odot d\mathbf X$，因此把 $\varphi'(\mathbf X)$ 搬过内积，给出 $\bar{\mathbf X}=\varphi'(\mathbf X)\odot\bar{\mathbf Y}$，也就是早先那个对角雅可比矩阵，直接当作掩码来用。一次偏置加法 $\mathbf y=\mathbf z+\mathbf b$ 有 $d\mathbf y=d\mathbf b$，因此 $\bar{\mathbf b}=\bar{\mathbf y}$。对小批量，偏置经由 $\mathbf Z=\mathbf X\mathbf W+\mathbf 1\mathbf b^\top$ 跨行广播（broadcast），这不过是另一个矩阵乘积，并给出 $\bar{\mathbf b}=\bar{\mathbf Z}^\top\mathbf 1$，把伴随对所有例子求和。这三条局部法则是 :numref:`sec_backprop` 用来组装多层感知机完整反向传播的构件。

它们也让我们从开篇推导出权重梯度矩阵。从 $\bar g=1$ 出发，在 $\mathbf x=(1,1)$ 处，把 :numref:`fig_mdl-cal-relu-net-jacobian` 的网络一层一层向后跑：

1. 输出 $g=\mathbf w_2^\top\mathbf h$ 给出 $\bar{\mathbf h}=\mathbf w_2=(2,-1)$，以及 $\bar{\mathbf w}_2=\mathbf h=(3,0)$。
2. ReLU 给出 $\bar{\mathbf a}=\mathbf m\odot\bar{\mathbf h}=(2,0)$，偏置给出 $\bar{\mathbf b}=\bar{\mathbf a}=(2,0)$。
3. 仿射映射 $\mathbf a=\mathbf W_1\mathbf x+\mathbf b$ 给出 $\bar{\mathbf W}_1=\bar{\mathbf a}\,\mathbf x^\top=\left(\begin{smallmatrix}2&2\\0&0\end{smallmatrix}\right)$，以及 $\bar{\mathbf x}=\mathbf W_1^\top\bar{\mathbf a}=(2,4)$。

注意 $\bar{\mathbf x}$ 是我们早先找到的雅可比行 $(2,4)$ 的转置，而 $\bar{\mathbf W}_1$ 是开篇里拨动权重所得到的那个矩阵。在代码里把 `g` 对 $\mathbf W_1$、$\mathbf b$ 与 $\mathbf w_2$ 求导，确认全部三个数组。
```{.python .input #mdl-matrix-calculus-backward-rules-of-a-layer-1}
#@tab mxnet
for p in (W1, b, w2):
    p.attach_grad()
with autograd.record():
    out = g(x, W1, b, w2)
out.backward()
h = npx.relu(mnp.dot(W1, x) + b)
show = lambda t: (t.asnumpy() + 0.0).tolist()   # + 0.0 turns -0.0 into 0.0
print('dg/dW1 = (w2*m) x^T:', show(mnp.outer(w2 * m, x)),
      '  autograd:', show(W1.grad))
print('dg/db  = w2*m      :', show(w2 * m), '  autograd:', show(b.grad))
print('dg/dw2 = h         :', show(h), '  autograd:', show(w2.grad))
```

```{.python .input #mdl-matrix-calculus-backward-rules-of-a-layer-1}
#@tab pytorch
gW1, gb, gw2 = torch.func.grad(g, argnums=(1, 2, 3))(x, W1, b, w2)
h = torch.relu(W1 @ x + b)
show = lambda t: (t.numpy() + 0.0).tolist()     # + 0.0 turns -0.0 into 0.0
print('dg/dW1 = (w2*m) x^T:', show(torch.outer(w2 * m, x)),
      '  autograd:', show(gW1))
print('dg/db  = w2*m      :', show(w2 * m), '  autograd:', show(gb))
print('dg/dw2 = h         :', show(h), '  autograd:', show(gw2))
```

```{.python .input #mdl-matrix-calculus-backward-rules-of-a-layer-1}
#@tab tensorflow
W1, b, w2 = tf.Variable(W1), tf.Variable(b), tf.Variable(w2)
with tf.GradientTape() as tape:
    out = g(x, W1, b, w2)
gW1, gb, gw2 = tape.gradient(out, [W1, b, w2])
h = tf.nn.relu(tf.linalg.matvec(W1, x) + b)
show = lambda t: (np.asarray(t) + 0.0).tolist()  # + 0.0 turns -0.0 into 0.0
print('dg/dW1 = (w2*m) x^T:', show(tf.tensordot(w2 * m, x, axes=0)),
      '  autograd:', show(gW1))
print('dg/db  = w2*m      :', show(w2 * m), '  autograd:', show(gb))
print('dg/dw2 = h         :', show(h), '  autograd:', show(gw2))
```

```{.python .input #mdl-matrix-calculus-backward-rules-of-a-layer-1}
#@tab jax
gW1, gb, gw2 = jax.grad(g, argnums=(1, 2, 3))(x, W1, b, w2)
h = jax.nn.relu(W1 @ x + b)
show = lambda t: (np.asarray(t) + 0.0).tolist()  # + 0.0 turns -0.0 into 0.0
print('dg/dW1 = (w2*m) x^T:', show(jnp.outer(w2 * m, x)),
      '  autograd:', show(gW1))
print('dg/db  = w2*m      :', show(w2 * m), '  autograd:', show(gb))
print('dg/dw2 = h         :', show(h), '  autograd:', show(gw2))
```

值得注意零落在哪里。不活跃的隐藏单元留下三个零：$\bar{\mathbf W}_1$ 里的一行零，$\bar{\mathbf b}$ 里的一个零，以及 $\bar{\mathbf w}_2$ 里的一个零（因为 $w_{2,2}$ 所乘的正是它的输出 $h_2=0$）。在这个输入上的一次训练步，让该单元的全部四个参数都原封不动。

我们还欠那个抓住方因子上放错位置的转置的数值检验。一个不可能失败的检验什么也证明不了，因此我们把这个检验设计成暴露错误：下面的每一个因子都是随机的方阵（因而非对称），并且我们把每条正确法则印在一个同形的、貌似有理的错误猜测旁边。我们同时检验二次型和矩阵乘积。对乘积，我们对随机的 $\bar{\mathbf Y}$ 把标量 $\langle\bar{\mathbf Y},\mathbf X\mathbf W\rangle$ 求导；由反向法则命题，它关于 $\mathbf X$ 与 $\mathbf W$ 的梯度恰好是 $\bar{\mathbf X}$ 与 $\bar{\mathbf W}$。
```{.python .input #mdl-matrix-calculus-autodiff-a-few-key-identities-derived-not-tabulated-1}
#@tab mxnet
A, x = mnp.array(np.random.randn(3, 3)), mnp.array(np.random.randn(3))
X, W, Ybar = (mnp.array(np.random.randn(3, 3)) for _ in range(3))  # square
ok = lambda u, v: np.allclose(u.asnumpy(), v.asnumpy(), atol=1e-5)
x.attach_grad()
with autograd.record():
    quad = mnp.dot(x, mnp.dot(A, x))
quad.backward()
X.attach_grad(); W.attach_grad()
with autograd.record():
    s = (Ybar * mnp.dot(X, W)).sum()
s.backward()
gx, gX, gW = x.grad, X.grad, W.grad
print('grad x^T A x: (A + A^T) x', ok(gx, mnp.dot(A + A.T, x)),
      '| wrong guess 2 A x       ', ok(gx, 2 * mnp.dot(A, x)))
print('Xbar        : Ybar W^T   ', ok(gX, mnp.dot(Ybar, W.T)),
      '| wrong guess Ybar W      ', ok(gX, mnp.dot(Ybar, W)))
print('Wbar        : X^T Ybar   ', ok(gW, mnp.dot(X.T, Ybar)),
      '| wrong guess (X^T Ybar)^T', ok(gW, mnp.dot(X.T, Ybar).T))
```

```{.python .input #mdl-matrix-calculus-autodiff-a-few-key-identities-derived-not-tabulated-1}
#@tab pytorch
A, x = torch.tensor(np.random.randn(3, 3)), torch.tensor(np.random.randn(3))
X, W, Ybar = (torch.tensor(np.random.randn(3, 3)) for _ in range(3))  # square
ok = lambda u, v: torch.allclose(u, v, atol=1e-5)
grad = torch.func.grad
gx = grad(lambda x: x @ A @ x)(x)
gX, gW = grad(lambda X, W: (Ybar * (X @ W)).sum(), argnums=(0, 1))(X, W)
print('grad x^T A x: (A + A^T) x', ok(gx, (A + A.T) @ x),
      '| wrong guess 2 A x       ', ok(gx, 2 * A @ x))
print('Xbar        : Ybar W^T   ', ok(gX, Ybar @ W.T),
      '| wrong guess Ybar W      ', ok(gX, Ybar @ W))
print('Wbar        : X^T Ybar   ', ok(gW, X.T @ Ybar),
      '| wrong guess (X^T Ybar)^T', ok(gW, (X.T @ Ybar).T))
```

```{.python .input #mdl-matrix-calculus-autodiff-a-few-key-identities-derived-not-tabulated-1}
#@tab tensorflow
A, x = tf.constant(np.random.randn(3, 3)), tf.constant(np.random.randn(3))
X, W, Ybar = (tf.constant(np.random.randn(3, 3)) for _ in range(3))  # square
ok = lambda u, v: np.allclose(u, v, atol=1e-5)
T = tf.transpose
with tf.GradientTape(persistent=True) as tape:
    tape.watch([x, X, W])
    quad = tf.tensordot(x, tf.linalg.matvec(A, x), 1)
    s = tf.reduce_sum(Ybar * (X @ W))
gx, (gX, gW) = tape.gradient(quad, x), tape.gradient(s, [X, W])
print('grad x^T A x: (A + A^T) x', ok(gx, tf.linalg.matvec(A + T(A), x)),
      '| wrong guess 2 A x       ', ok(gx, 2 * tf.linalg.matvec(A, x)))
print('Xbar        : Ybar W^T   ', ok(gX, Ybar @ T(W)),
      '| wrong guess Ybar W      ', ok(gX, Ybar @ W))
print('Wbar        : X^T Ybar   ', ok(gW, T(X) @ Ybar),
      '| wrong guess (X^T Ybar)^T', ok(gW, T(T(X) @ Ybar)))
```

```{.python .input #mdl-matrix-calculus-autodiff-a-few-key-identities-derived-not-tabulated-1}
#@tab jax
A, x = jnp.array(np.random.randn(3, 3)), jnp.array(np.random.randn(3))
X, W, Ybar = (jnp.array(np.random.randn(3, 3)) for _ in range(3))  # square
ok = lambda u, v: bool(jnp.allclose(u, v, atol=1e-5))
gx = jax.grad(lambda x: x @ A @ x)(x)
gX, gW = jax.grad(lambda X, W: (Ybar * (X @ W)).sum(), argnums=(0, 1))(X, W)
print('grad x^T A x: (A + A^T) x', ok(gx, (A + A.T) @ x),
      '| wrong guess 2 A x       ', ok(gx, 2 * A @ x))
print('Xbar        : Ybar W^T   ', ok(gX, Ybar @ W.T),
      '| wrong guess Ybar W      ', ok(gX, Ybar @ W))
print('Wbar        : X^T Ybar   ', ok(gW, X.T @ Ybar),
      '| wrong guess (X^T Ybar)^T', ok(gW, (X.T @ Ybar).T))
```

推导出的法则印出 `True`，错误的猜测印出 `False`。这里检验的设计比它的结果更要紧。对矩形因子，比如说形状为 $3\times4$ 的 $\mathbf X$ 与形状为 $4\times2$ 的 $\mathbf W$，乘积的两个错误猜测甚至不会执行：放错位置的转置会在任何数被比较之前触发形状错误，这正是形状规则在起作用。同样，对对称的 $\mathbf A$，错误猜测 $2\mathbf A\mathbf x$ 会与真梯度相符，并溜过检验。阴险的情形是方的、非对称的因子，因此数值检查必须抽的就是它。

矩阵乘积法则处理两个因子都未知的损失同样容易，例如练习 :exref:`ex_mdl-matrix-calculus-matmul-rules` 里的矩阵分解（matrix factorization）损失 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$。每一种情形里，反向法则都把进来的伴随乘以前向传播中乘在变量上的那些东西的转置。还要注意每条法则需要哪些前向值：矩阵乘积需要 $\mathbf X$ 与 $\mathbf W$，激活需要 $\varphi'(\mathbf X)$，偏置则什么也不需要。反向传播必须从前向传播保留这些中间值，:numref:`sec_mdl-matrix-calculus-autodiff` 直接度量这份内存代价。

### softmax 与交叉熵（Softmax and Cross-Entropy）

分类器最常计算的导数，是 softmax 与交叉熵（cross-entropy）损失复合的导数。softmax 把得分向量 $\mathbf z$，即 *logit*，变成概率向量：令 $S=\sum_k e^{z_k}$，我们有 $p_i=e^{z_i}/S$。在 :numref:`sec_mdl-multivariable_calculus` 里对两个 logit 给出对数和指数的海森矩阵的同一条商法则，对任意多个类别给出 softmax 的雅可比矩阵。记当 $i=j$ 时 $\delta_{ij}=1$，否则为 $0$，

$$
\frac{\partial p_i}{\partial z_j}
=\frac{\delta_{ij}e^{z_i}S-e^{z_i}e^{z_j}}{S^2}
=p_i(\delta_{ij}-p_j),
\qquad
\mathbf J_{\operatorname{softmax}} = \operatorname{diag}(\mathbf p) - \mathbf p\mathbf p^\top.
$$
:eqlabel:`eq_mdl-softmax-jacobian`

用话说，增大 logit $i$，以速率 $p_i(1-p_i)$ 抬高 $p_i$，并以速率 $p_ip_j$ 压低每一个其他概率 $p_j$。作为一次快速检查，$\mathbf J\mathbf 1=\mathbf p-\mathbf p(\mathbf p^\top\mathbf 1)=\mathbf 0$，因为概率和为一。这必须成立，因为给每一个 logit 加上同一个常数并不改变 $\mathbf p$；因此 softmax 的雅可比矩阵总是奇异的。

注意 $\mathbf J_{\operatorname{softmax}}$ 还是对称的，任意的雅可比矩阵不必有这条性质。原因是它实际上是一个海森矩阵：softmax 是对数和指数函数 $\operatorname{LSE}(\mathbf z)=\log\sum_k e^{z_k}$ 的梯度，而对数和指数是本章的贯穿例子，因为 $\partial\operatorname{LSE}/\partial z_i=e^{z_i}/S=p_i$，而梯度的雅可比矩阵就是它的海森矩阵。:eqref:`eq_mdl-softmax-jacobian` 在那个两 logit 公式之外加上的，是这个矩阵的一种干净的统计读法。它是按概率 $\mathbf p$ 抽取的独热（one-hot）向量的协方差（covariance）矩阵，因此对每一个 $\mathbf z$ 和每一个向量 $\mathbf v$，二次型 $\mathbf v^\top\mathbf J\mathbf v=\sum_ip_iv_i^2-\bigl(\sum_ip_iv_i\bigr)^2$ 是 $\mathbf v$ 的元素在分布 $\mathbf p$ 下的方差（variance）。因为方差从不为负，这个海森矩阵处处半正定（positive semidefinite），从而证明对数和指数是凸的。常向量 $\mathbf v$ 的方差为零，再次恢复零空间向量 $\mathbf 1$。

现在把 softmax 与针对目标分布 $\mathbf y$ 的交叉熵损失 $\ell=-\sum_i y_i\log p_i$ 复合。链式法则把行 $\partial\ell/\partial\mathbf p=(-y_i/p_i)_i$ 乘以 :eqref:`eq_mdl-softmax-jacobian`，代数急剧坍缩：

$$
\frac{\partial\ell}{\partial z_j}
   = -\sum_i \frac{y_i}{p_i}\,p_i(\delta_{ij}-p_j)
   = -y_j + p_j\sum_i y_i
   = p_j - y_j,
\qquad\text{that is,}\qquad
\nabla_{\mathbf z}\ell=\mathbf p-\mathbf y.
$$
:eqlabel:`eq_mdl-softmax-ce-grad`

关于 logit 的梯度不过是预测概率减去目标，也就是 :numref:`subsec_softmax_and_derivatives` 里写成 $\hat{\mathbf y}-\mathbf y$ 的公式。因为最后一步只用了 $\sum_iy_i=1$，结果对任何概率向量 $\mathbf y$ 都成立，而不只是独热标签，因此标签平滑（label smoothing）与蒸馏（distillation）目标服从完全相同的公式。对和不为一的目标，梯度改为 $(\sum_iy_i)\,\mathbf p-\mathbf y$。例如在 $\mathbf z=(1,-0.5,2)$ 处，我们有 $\mathbf p=(0.254,\ 0.057,\ 0.690)$；以第二类为目标，梯度是 $(0.254,\ -0.943,\ 0.690)$。

实践中，库把 softmax 与交叉熵融合成单个原语，以保证数值稳定（:numref:`subsec_softmax-implementation-revisited`，:numref:`subsec_mdl-stable-softmax`）。下面我们用自动微分在 $\mathbf z$ 处计算 softmax 的雅可比矩阵，并印出它的特征值；我们的方差论证预测它们必须非负，并且有一个零。然后我们对上面的独热目标，以及元素和不为 1 的双热目标 $\mathbf y=(1,1,0)$，对融合损失求导。
```{.python .input #matrix-calculus-autodiff-softmax-jacobian}
#@tab mxnet
z = mnp.array([1.0, -0.5, 2.0])
z.attach_grad()
rows = []
for i in range(3):          # head gradient e_i: z.grad = J^T e_i = row i of J
    with autograd.record():
        p = npx.softmax(z)
    p.backward(mnp.eye(3)[i])
    rows.append(z.grad.asnumpy().copy())
J, p = np.stack(rows), p.asnumpy()               # the Jacobian, by autograd
print('eigenvalues of J:', np.linalg.eigvalsh(J).round(3) + 0.0)
for y in [mnp.array([0.0, 1.0, 0.0]), mnp.array([1.0, 1.0, 0.0])]:
    with autograd.record():
        loss = -(y * npx.log_softmax(z)).sum()
    loss.backward()
    print(f'y = {y.asnumpy()}: d loss / d z = {z.grad.asnumpy().round(4)}, '
          f'p - y = {(p - y.asnumpy()).round(4)}')
```

```{.python .input #matrix-calculus-autodiff-softmax-jacobian}
#@tab pytorch
z = torch.tensor([1.0, -0.5, 2.0])
p = torch.softmax(z, 0)
J = torch.func.jacrev(lambda z: torch.softmax(z, 0))(z)   # the Jacobian, by autograd
print('eigenvalues of J:', torch.linalg.eigvalsh(J).numpy().round(3) + 0.0)
loss = lambda z, y: -(y * torch.log_softmax(z, 0)).sum()
for y in [torch.tensor([0.0, 1.0, 0.0]), torch.tensor([1.0, 1.0, 0.0])]:
    print(f'y = {y.numpy()}: d loss / d z = {torch.func.grad(loss)(z, y).numpy().round(4)}, '
          f'p - y = {(p - y).numpy().round(4)}')
```

```{.python .input #matrix-calculus-autodiff-softmax-jacobian}
#@tab tensorflow
z = tf.constant([1.0, -0.5, 2.0])
with tf.GradientTape() as tape:
    tape.watch(z)
    p = tf.nn.softmax(z)
J = tape.jacobian(p, z)                           # the Jacobian, by autograd
print('eigenvalues of J:', np.linalg.eigvalsh(J.numpy()).round(3) + 0.0)
for y in [tf.constant([0.0, 1.0, 0.0]), tf.constant([1.0, 1.0, 0.0])]:
    with tf.GradientTape() as tape:
        tape.watch(z)
        loss = -tf.reduce_sum(y * tf.nn.log_softmax(z))
    print(f'y = {y.numpy()}: d loss / d z = {tape.gradient(loss, z).numpy().round(4)}, '
          f'p - y = {(p - y).numpy().round(4)}')
```

```{.python .input #matrix-calculus-autodiff-softmax-jacobian}
#@tab jax
z = jnp.array([1.0, -0.5, 2.0])
p = jax.nn.softmax(z)
J = jax.jacobian(jax.nn.softmax)(z)               # the Jacobian, by autograd
print('eigenvalues of J:', np.linalg.eigvalsh(np.asarray(J)).round(3) + 0.0)
loss = lambda z, y: -(y * jax.nn.log_softmax(z)).sum()
for y in [jnp.array([0.0, 1.0, 0.0]), jnp.array([1.0, 1.0, 0.0])]:
    print(f'y = {np.asarray(y)}: d loss / d z = {np.asarray(jax.grad(loss)(z, y)).round(4)}, '
          f'p - y = {np.asarray(p - y).round(4)}')
```

特征值是 $0$、$0.079$ 与 $0.378$：一个零，对应方向 $\mathbf 1$，以及两个正值。对独热目标，融合损失的梯度是 $\mathbf p-\mathbf y=(0.2537,-0.9434,0.6897)$，与我们的手算相符。然而对双热目标，它返回 $(-0.4926,-0.8868,1.3793)$，这是 $2\mathbf p-\mathbf y$，而不是印在旁边的 $\mathbf p-\mathbf y$。“预测减去目标”是和为 1 的目标的性质，不是损失单独的性质。

这里我们对手算了一个简单三层链的 $\mathbf J_K\cdots\mathbf J_1$。实践中，一个程序必须处理任意的、会分支又会合的计算图，保留每条反向法则所需要的前向值，并以保持为评估网络的一个小的常数倍的代价计算全部梯度，无论它有多少参数。那个程序就是自动微分，是 :numref:`sec_mdl-matrix-calculus-autodiff` 的主题。

## 小结

映射 $\mathbf f:\mathbb R^n\to\mathbb R^m$ 的雅可比矩阵是它最好的线性近似的 $m\times n$ 矩阵，元素为 $[\mathbf J_{\mathbf f}]_{ij}=\partial f_i/\partial x_j$；梯度（单独一行，写成一列）与海森矩阵（梯度的雅可比矩阵）都是它的特例。网络关于其输入的导数是各层雅可比矩阵的乘积 $\mathbf J_K\cdots\mathbf J_1$，而乘法的次序支配代价：宽度 $1000$ 的三层，是三百万次对二十亿次乘法。微分法则 $df=\langle\nabla f,d\mathbf x\rangle$ 自动地、以变量的形状推导出一层所需要的每一个梯度，包括矩阵乘积的反向法则 $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ 与 $\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$，以及 softmax 与交叉熵坍缩为 $\mathbf p-\mathbf y$。形状规则与 $1\times1$ 检查抓住手算推导里的大多数疏忽，但方因子上放错位置的转置两者都逃过，需要在非对称矩阵上做数值检验。

## 练习

1. **ReLU 网络的雅可比矩阵。** 设 $\mathbf g(\mathbf x)=\mathbf W_2\,\boldsymbol\varphi(\mathbf W_1\mathbf x+\mathbf b)$，其中 $\mathbf W_1\in\mathbb R^{h\times n}$，$\mathbf b\in\mathbb R^h$，$\mathbf W_2\in\mathbb R^{m\times h}$，并且 $\boldsymbol\varphi$ 是逐元 ReLU。假设预激活 $\mathbf W_1\mathbf x+\mathbf b$ 没有一个元素为零。由 :eqref:`eq_mdl-jacobian-chain`，$\mathbf J_{\mathbf g}(\mathbf x)=\mathbf W_2\mathbf M(\mathbf x)\mathbf W_1$，其中对角矩阵 $\mathbf M(\mathbf x)$ 对每个活跃隐藏单元的元素为 $1$，对每个不活跃的为 $0$。
    1. 证明对每一个足够小的 $\boldsymbol\delta$，$\mathbf g(\mathbf x+\boldsymbol\delta)=\mathbf g(\mathbf x)+\mathbf J_{\mathbf g}(\mathbf x)\,\boldsymbol\delta$ 精确成立，因此 :eqref:`eq_mdl-jacobian-linearization` 里的余项恒为零。对本节的 2-2-1 网络在 $\mathbf x=(1,1)$ 处，找出最大的 $r$，使得这对一切 $\|\boldsymbol\delta\|_\infty<r$ 的 $\boldsymbol\delta$ 成立。对 $n=m=2$，$\mathbf g$ 下小圆的像与 :numref:`fig_mdl-cal-jacobian-ellipse` 里的有何不同？
    1. 设在 $\mathbf x$ 处有 $k$ 个隐藏单元活跃。证明 $\operatorname{rank}\mathbf J_{\mathbf g}(\mathbf x)\le k$。对 $n=m=2$ 与 $k=1$，围绕 $\mathbf x$ 的小圆的像是什么？
    1. 描述某些预激活为零的输入的集合。当 $\mathbf x$ 穿过这个集合时，$\mathbf J_{\mathbf g}$ 发生什么？
   :exlabel:`ex_mdl-matrix-calculus-relu-jacobian`

1. [code] **最便宜的链次序。** ● 由 :eqref:`eq_mdl-jacobian-product`，$K$ 个映射的链的雅可比矩阵是 $\mathbf J_K\cdots\mathbf J_1$，其中 $\mathbf J_k\in\mathbb R^{d_k\times d_{k-1}}$。$p\times q$ 矩阵乘 $q\times r$ 矩阵花费 $pqr$ 次乘法。
    1. 给出前向次序（从右边乘）与反向次序（从左边乘）的代价，作为 $d_0,\ldots,d_K$ 的函数。对 $(d_0,\ldots,d_4)=(1000,10,1000,10,1000)$ 两者都计算，这是一个层在宽与窄之间交替的映射，并与本节对 $(1\times h)(h\times h)(h\times h)(h\times n)$ 的计数比较。
    1. 写一个在子链 $\mathbf J_j\cdots\mathbf J_i$ 上的动态规划，找出最便宜的加括号，并在 (a) 的维数上运行它。它选择哪种次序，比 (a) 的两种次序里较好的那一种便宜多少？
    1. 对标量输出 $d_K=1$，在几千个随机维数向量上把最优与反向次序比较，$K$ 在 $2$ 与 $6$ 之间，$d_0,\ldots,d_{K-1}$ 中每一个从 $\{1,\ldots,10\}$ 均匀抽取。刻画哪些向量上另有更便宜的次序。
   :exlabel:`ex_mdl-matrix-calculus-chain-order`

:begin_tab:`mxnet`
3. [code] **矩阵乘积的反向法则。**
    1. 对 $\mathbf Y=\mathbf X\mathbf W$，用微分法推导 :eqref:`eq_mdl-matmul-vjp`，再用指标推导一次，以确认转置。
    1. 在 $\mathbf X\in\mathbb R^{3\times4}$、$\mathbf W\in\mathbb R^{4\times2}$ 以及随机伴随 $\bar{\mathbf Y}$ 上，用向量–雅可比积 `backward(head_grad)` 验证两条法则。数前向乘积与两个反向乘积的乘法次数。
    1. 对分解损失 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$，$\mathbf R=\mathbf X-\mathbf U\mathbf V$，数值检查 $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ 与 $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$。然后写出交替最小二乘步，在另一个因子固定时把一个梯度设为零，并证明每一步是一次线性求解。
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`
:end_tab:

:begin_tab:`pytorch`
3. [code] **矩阵乘积的反向法则。**
    1. 对 $\mathbf Y=\mathbf X\mathbf W$，用微分法推导 :eqref:`eq_mdl-matmul-vjp`，再用指标推导一次，以确认转置。
    1. 在 $\mathbf X\in\mathbb R^{3\times4}$、$\mathbf W\in\mathbb R^{4\times2}$ 以及随机伴随 $\bar{\mathbf Y}$ 上，用向量–雅可比积 `torch.func.vjp` 验证两条法则。数前向乘积与两个反向乘积的乘法次数。
    1. 对分解损失 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$，$\mathbf R=\mathbf X-\mathbf U\mathbf V$，数值检查 $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ 与 $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$。然后写出交替最小二乘步，在另一个因子固定时把一个梯度设为零，并证明每一步是一次线性求解。
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`
:end_tab:

:begin_tab:`tensorflow`
3. [code] **矩阵乘积的反向法则。**
    1. 对 $\mathbf Y=\mathbf X\mathbf W$，用微分法推导 :eqref:`eq_mdl-matmul-vjp`，再用指标推导一次，以确认转置。
    1. 在 $\mathbf X\in\mathbb R^{3\times4}$、$\mathbf W\in\mathbb R^{4\times2}$ 以及随机伴随 $\bar{\mathbf Y}$ 上，用向量–雅可比积 `tape.gradient(..., output_gradients=...)` 验证两条法则。数前向乘积与两个反向乘积的乘法次数。
    1. 对分解损失 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$，$\mathbf R=\mathbf X-\mathbf U\mathbf V$，数值检查 $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ 与 $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$。然后写出交替最小二乘步，在另一个因子固定时把一个梯度设为零，并证明每一步是一次线性求解。
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`
:end_tab:

:begin_tab:`jax`
3. [code] **矩阵乘积的反向法则。**
    1. 对 $\mathbf Y=\mathbf X\mathbf W$，用微分法推导 :eqref:`eq_mdl-matmul-vjp`，再用指标推导一次，以确认转置。
    1. 在 $\mathbf X\in\mathbb R^{3\times4}$、$\mathbf W\in\mathbb R^{4\times2}$ 以及随机伴随 $\bar{\mathbf Y}$ 上，用向量–雅可比积 `jax.vjp` 验证两条法则。数前向乘积与两个反向乘积的乘法次数。
    1. 对分解损失 $\|\mathbf X-\mathbf U\mathbf V\|_F^2$，$\mathbf R=\mathbf X-\mathbf U\mathbf V$，数值检查 $\nabla_{\mathbf U}=-2\mathbf R\mathbf V^\top$ 与 $\nabla_{\mathbf V}=-2\mathbf U^\top\mathbf R$。然后写出交替最小二乘步，在另一个因子固定时把一个梯度设为零，并证明每一步是一次线性求解。
   :exlabel:`ex_mdl-matrix-calculus-matmul-rules`
:end_tab:

4. **softmax 的向量–雅可比积。** 反向传播从不形成 softmax 雅可比矩阵 :eqref:`eq_mdl-softmax-jacobian`。它把概率的伴随 $\mathbf u=\bar{\mathbf p}$ 映到 logit 的伴随 $\bar{\mathbf z}=\mathbf J_{\operatorname{softmax}}^\top\mathbf u$。
    1. 证明 $\mathbf J_{\operatorname{softmax}}^\top\mathbf u=\mathbf p\odot\bigl(\mathbf u-(\mathbf p^\top\mathbf u)\,\mathbf 1\bigr)$，其中 $\odot$ 是逐元积。对 $n$ 个类别，数这个公式的运算次数，以及形成 $\mathbf J_{\operatorname{softmax}}$ 再乘以 $\mathbf u$ 的运算次数。
    1. 自注意力（self-attention）对 $n\times n$ 得分矩阵 $\mathbf S$ 的每一行施加 softmax，并产生权重 $\mathbf P$。$\mathbf P$ 关于 $\mathbf S$ 的雅可比矩阵有多少个元素，其中多少个可以非零？对 float32 下 $n=4096$ 个词元，比较完整雅可比矩阵的内存、它的非零元素的内存，以及 (a) 的公式逐行应用所返回的 $\mathbf S$ 的伴随的内存。

1. [code] **层归一化的雅可比矩阵。** 层归一化（layer normalization, LayerNorm） :cite:`Ba.Kiros.Hinton.2016` 把 $\mathbf x\in\mathbb R^n$ 映到 $\hat{\mathbf x}=(\mathbf x-\mu\mathbf 1)/\sigma$，其中 $\mu=\frac1n\sum_ix_i$，$\sigma^2=\frac1n\sum_i(x_i-\mu)^2>0$（没有学习到的尺度，也没有 $\epsilon$）。
    1. 用微分法证明 $\mathbf J=\frac1\sigma\bigl(\mathbf I-\frac1n\mathbf 1\mathbf 1^\top-\frac1n\hat{\mathbf x}\hat{\mathbf x}^\top\bigr)$。*提示：* $d\mu=\frac1n\mathbf 1^\top d\mathbf x$，并且 $d\sigma=\frac1n\hat{\mathbf x}^\top d\mathbf x$。
    1. 证明 $\mathbf 1$ 与 $\hat{\mathbf x}$ 正交，并且 $\|\hat{\mathbf x}\|^2=n$。由此得出 $\sigma\mathbf J$ 是到 $\operatorname{span}\{\mathbf 1,\hat{\mathbf x}\}$ 的补空间上的正交投影（orthogonal projection），并且对 $n\ge2$ 有 $\operatorname{rank}\mathbf J=n-2$。输入的哪两种改变是层归一化看不见的，为什么？
    1. 对随机的 $\mathbf x\in\mathbb R^5$，用自动微分算出的雅可比矩阵核对 (a) 与两个零向量，并印出 $\mathbf J$ 的特征值。

1. **对数行列式的梯度。** ● 归一化流（normalizing flow） :cite:`rezende2015variational` 把随机向量 $\mathbf X$ 穿过可逆层。对一层 $\mathbf Y=\mathbf g(\mathbf X)$，$\mathbf Y$ 在 $\mathbf g(\mathbf x)$ 处的对数密度是 $\log p_{\mathbf X}(\mathbf x)-\log|\det\mathbf J_{\mathbf g}(\mathbf x)|$，这由密度的换元（change of variables）公式得到。对线性层 $\mathbf x\mapsto\mathbf A\mathbf x$，修正是 $-\log|\det\mathbf A|$，因此最大似然训练把 $\log|\det\mathbf A|$ 对 $\mathbf A$ 求导。
    1. 把 $\det(\mathbf I+t\mathbf M)$ 展开到 $t$ 的一阶，并用 $\det(\mathbf A+d\mathbf A)=\det\mathbf A\,\det(\mathbf I+\mathbf A^{-1}d\mathbf A)$ 推导雅可比公式（Jacobi's formula） $d\det\mathbf A=\det\mathbf A\,\operatorname{tr}(\mathbf A^{-1}d\mathbf A)$，对可逆的 $\mathbf A$。再由 :eqref:`eq_mdl-differential-rule` 得出 $\nabla_{\mathbf A}\log|\det\mathbf A|=\mathbf A^{-\top}$。为什么 $\det\mathbf A$ 的符号无关紧要？
    1. 在一个随机可逆的 $3\times3$ 矩阵上，用 `np.linalg.slogdet` 的中心差分（central difference）检查这个恒等式。
    1. 当 $\mathbf A$ 接近奇异矩阵时，梯度的范数如何表现？这对权重矩阵近乎奇异的流层意味着什么？

1. **谱范数的梯度。** ● 谱归一化（spectral normalization） :cite:`Miyato.Kataoka.Koyama.ea.2018` 把网络的每个权重矩阵 $\mathbf W$ 除以它最大的奇异值 $\sigma_1(\mathbf W)$，因此训练对 $\sigma_1$ 求导。
    1. 设 $\mathbf S$ 是实对称矩阵，有一个单重特征值 $\lambda$ 与单位特征向量 $\mathbf q$，并把它扰动到 $\mathbf S+t\mathbf E$，$\mathbf E$ 对称。已知由 $(\mathbf S+t\mathbf E)\mathbf q=\lambda\mathbf q$ 与 $\mathbf q^\top\mathbf q=1$ 定义的 $\lambda(t)$ 与 $\mathbf q(t)$ 在 $t=0$ 附近可微（隐函数定理（implicit function theorem）给出这一点，因为 $\lambda$ 是单重的）。在 $t=0$ 处把两个方程都求导，以证明 Hellmann–Feynman 定理 $\lambda'(0)=\mathbf q^\top\mathbf E\,\mathbf q$，并对内积 $\operatorname{tr}(\mathbf A^\top\mathbf B)$ 给出 $\nabla_{\mathbf S}\lambda$。
    1. 把 (a) 用到 $\sigma_1(\mathbf W)^2=\lambda_{\max}(\mathbf W^\top\mathbf W)$ 上，证明当 $\sigma_1>0$ 为单重时 $\nabla_{\mathbf W}\sigma_1=\mathbf u_1\mathbf v_1^\top$，其中 $\mathbf u_1$ 与 $\mathbf v_1$ 是最大的左、右奇异向量。为什么需要 $\sigma_1>0$？考虑 $\mathbf W=\mathbf w\in\mathbb R^{n\times1}$ 在 $\mathbf w=\mathbf 0$ 附近。在 NumPy 里对一个随机的 $5\times3$ 矩阵用中心差分检查这个公式。
    1. 对两种符号的小 $t$，计算 $\sigma_1(\mathbf I+t\operatorname{diag}(1,-1))$。$\sigma_1$ 在 $2\times2$ 单位矩阵处可微吗，(a) 的哪一条假设在那里失效？

    *改编自 Alan Edelman 与 Steven G. Johnson，[Matrix Calculus for Machine Learning and Beyond, problem set 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf)，MIT 18.S096，IAP 2023，问题 3。*

:begin_tab:`mxnet`
:end_tab:

:begin_tab:`pytorch`
:end_tab:

:begin_tab:`tensorflow`
:end_tab:

:begin_tab:`jax`
:end_tab:

[讨论](https://d2l.discourse.group/t/36857)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §34.4]{.kicker}

矩阵微积分<br>**雅可比矩阵 · 链式法则与乘法次序 · 微分法 · 层的反向法则（VJP） · softmax 与交叉熵**
:::
:::

::: {.slide title="从标量节点到向量层与矩阵层（From Scalar Nodes to Vector and Matrix Layers）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **在 $\mathbf{x} = (1, 1)^\top$ 的 2-2-1 ReLU 网络：** $g(\mathbf{x}) = \mathbf{w}_2^\top\boldsymbol{\varphi}(\mathbf{W}_1\mathbf{x} + \mathbf{b})$ 给出 $\mathbf{a} = (3, -2)^\top$，$\mathbf{h} = (3, 0)^\top$，以及 $g = 6$。
- **三种不同的导数形状：** 输入雅可比矩阵 $\partial g/\partial\mathbf{x} \in \mathbb{R}^{1 \times 2}$，权重梯度 $\nabla_{\mathbf{W}_1}g \in \mathbb{R}^{2 \times 2}$，以及隐藏层雅可比矩阵 $\partial\mathbf{h}/\partial\mathbf{x} \in \mathbb{R}^{2 \times 2}$。
- **转置错误的隐患：** 方的权重矩阵上缺一次转置不会引发形状错误；微分法防止它。
:::

::: {.col .fig .big}
@fig:ch34-calc-three-deriv-shapes
:::
:::
:::

::: {.slide title="雅可比矩阵：向量函数最好的线性映射（The Jacobian: Best Linear Map for Vector Functions）"}
[定义与元素]{.kicker}

::: {.cols .vc}
::: {.col}
- **一阶向量线性化：** $\mathbf{f}(\mathbf{x} + \boldsymbol{\delta}) = \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}(\mathbf{x})\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$，其中 $[\mathbf{J}_{\mathbf{f}}(\mathbf{x})]_{ij} = \frac{\partial f_i}{\partial x_j}(\mathbf{x}) \in \mathbb{R}^{m \times n}$。
- **行与列的看法：** 第 $i$ 行是 $\nabla f_i(\mathbf{x})^\top$；第 $j$ 列是 $\partial\mathbf{f}/\partial x_j$。
- **弯曲映射 $(x+\sin y, y+x^2/2)^\top$ 在 $(0.5, 0.5)^\top$：** $\mathbf{J}_{\mathbf{f}} = \left(\begin{smallmatrix}1 & \cos 0.5 \\ 0.5 & 1\end{smallmatrix}\right)$。
:::

::: {.col .fig .big}
@fig:ch34-calc-jacobian-grid
:::
:::
:::

::: {.slide title="雅可比矩阵的几何：圆映成椭圆（Geometry of the Jacobian: Circles Map to Ellipses）"}
[奇异值的扭曲]{.kicker}

::: {.cols .vc}
::: {.col}
- **局部仿射扭曲：** 在 $\mathbf{x}_0 = (0.5, 0.5)^\top$ 附近，$\mathbf{f}(\mathbf{x}_0 + \boldsymbol{\delta})$ 的作用像线性变换 $\mathbf{f}(\mathbf{x}_0) + \mathbf{J}(\mathbf{x}_0)\boldsymbol{\delta}$。
- **奇异值支配半轴：** 任何矩阵把半径为 $r$ 的圆映成椭圆，其半轴为 $r\sigma_1$ 与 $r\sigma_2$，其中 $\sigma_1 \approx 1.706$ 与 $\sigma_2 \approx 0.329$ 是 $\mathbf{J}(\mathbf{x}_0)$ 的奇异值。
- **缺口的二次收敛：** 在半径 $r = 0.35$ 处，真像（蓝色）偏离雅可比椭圆（橙色虚线）至多 $0.061$；把半径减半到 $r = 0.175$，缺口缩小四倍，到 $0.015$。
:::

::: {.col .fig}
![](../img/mdl-cal-jacobian-ellipse.svg){width=100%}
:::
:::
:::

::: {.slide title="验证雅可比矩阵的二次余项衰减（Verifying Quadratic Remainder Decay of the Jacobian）"}
[经验核对]{.kicker}

一次把步 $\boldsymbol{\delta}$ 缩小十倍，确认相对线性近似误差 $\|\mathbf{f}(\mathbf{x}_0 + \boldsymbol{\delta}) - \mathbf{f}(\mathbf{x}_0) - \mathbf{J}(\mathbf{x}_0)\boldsymbol{\delta}\| / \|\boldsymbol{\delta}\|$ 随 $\|\boldsymbol{\delta}\|$ 线性消失：

@!matrix-calculus-autodiff-jacobian-finite-diff

::: {.d2l-note .rule}
**雅可比矩阵的充分条件：** 正如 §{sec_mdl-multivariable_calculus} 里那样，仅有偏导数的存在并不够（$2xy/(x^2+y^2)$ 在 $\mathbf{0}$ 处就没有）；若全部偏导数 $\partial f_i / \partial x_j$ 在 $\mathbf{x}$ 附近**连续**，则 $\mathbf{f}$ 在 $\mathbf{x}$ 处可微，并且光滑（$C^2$）映射有 $O(\|\boldsymbol{\delta}\|^2)$ 的误差。
:::
:::

::: {.slide title="分子布局与分母布局，以及形状规则（Numerator vs. Denominator Layout and Shape Rules）"}
[形状约定]{.kicker}

::: {.cols .vc}
::: {.col}
- **雅可比矩阵 $\mathbf{J}_{\mathbf{f}} \in \mathbb{R}^{m \times n}$（分子布局）：** 经由 $\mathbf{J}_{\mathbf{g}}\mathbf{J}_{\mathbf{f}}$ 直接复合，不需要转置。
- **梯度 $\nabla_{\mathbf{X}} f$（黄金形状不变量）：** 经由 $df = \langle \nabla_{\mathbf{X}} f, d\mathbf{X}\rangle$，始终与 $\mathbf{X}$ 的精确形状相符（列 $\mathbb{R}^{n \times 1}$ 或矩阵 $\mathbb{R}^{p \times q}$）。
- **海森矩阵 $\mathbf{H}_f = \mathbf{J}_{\nabla f} \in \mathbb{R}^{n \times n}$：** 梯度映射的雅可比矩阵。
:::

::: {.col .fig .big}
@fig:ch34-calc-shape-conventions
:::
:::
:::

::: {.slide title="雅可比矩阵的链式法则：矩阵乘法（The Chain Rule for Jacobians: Matrix Multiplication）"}
[映射的复合]{.kicker}

::: {.cols .vc}
::: {.col}
- **矩阵链式法则：** 若 $\mathbf{f} : \mathbb{R}^n \to \mathbb{R}^p$ 与 $\mathbf{g} : \mathbb{R}^p \to \mathbb{R}^m$ 可微，则 $\mathbf{J}_{\mathbf{g} \circ \mathbf{f}}(\mathbf{x}) = \mathbf{J}_{\mathbf{g}}(\mathbf{f}(\mathbf{x}))\,\mathbf{J}_{\mathbf{f}}(\mathbf{x})$。
- **三行证明：** $\boldsymbol{\eta} = \mathbf{A}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|) \implies \mathbf{g}(\mathbf{y}+\boldsymbol{\eta}) = \mathbf{g}(\mathbf{y}) + \mathbf{B}\mathbf{A}\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$。
- **与路径求和的联系：** $[\mathbf{B}\mathbf{A}]_{ik} = \sum_{j=1}^p \frac{\partial g_i}{\partial y_j}\frac{\partial f_j}{\partial x_k}$。
:::

::: {.col .fig .big}
@fig:ch34-calc-jacobian-chain-proof
:::
:::
:::

::: {.slide title="多层感知机的雅可比矩阵（Jacobian of a Multilayer Perceptron）"}
[层的因子]{.kicker}

::: {.cols .vc}
::: {.col}
- **我们的 2-2-1 $\mathrm{ReLU}$ 网络里复合的三层：**
  1. 仿射层 $\mathbf{a} = \mathbf{W}_1\mathbf{x} + \mathbf{b}$ 的雅可比矩阵是 $\mathbf{J}_1 = \mathbf{W}_1$。
  2. 逐元 $\mathrm{ReLU}$ $\mathbf{h} = \boldsymbol{\varphi}(\mathbf{a})$ 把坐标解耦，因此它的雅可比矩阵是对角的：$\mathbf{J}_2 = \operatorname{diag}(\mathbf{m})$，指示掩码 $m_i = \mathbf{1}(a_i > 0)$。
  3. 输出层 $g = \mathbf{w}_2^\top \mathbf{h}$ 有 $1 \times 2$ 的行雅可比矩阵 $\mathbf{J}_3 = \mathbf{w}_2^\top$。
- **在 $\mathbf{x} = (1, 1)^\top$（$\mathbf{a} = (3, -2)^\top$，$\mathbf{m} = (1, 0)^\top$）：** 乘积给出 $(2, 4)$：
  $$\mathbf{J}_g(\mathbf{x}) = \mathbf{w}_2^\top \operatorname{diag}(\mathbf{m})\,\mathbf{W}_1$$
:::

::: {.col .fig}
![](../img/mdl-cal-relu-net-jacobian.svg){width=100%}
:::
:::
:::

::: {.slide title="在代码里核对 2-2-1 网络的雅可比矩阵（Checking the 2-2-1 Network Jacobian in Code）"}
[自动微分验证]{.kicker}

对 $K$ 层网络 $\mathbf{f} = \mathbf{f}_K \circ \cdots \circ \mathbf{f}_1$，反复使用链式法则给出 $\mathbf{J} = \mathbf{J}_K \mathbf{J}_{K-1} \cdots \mathbf{J}_1$，把权重矩阵 $\mathbf{W}_k$ 与 $O(n)$ 的对角激活掩码 $\operatorname{diag}(\boldsymbol{\varphi}_k')$ 交错：

@mdl-matrix-calculus-the-jacobian-of-a-network
:::

::: {.slide title="深层雅可比乘积：消失与爆炸的范数（Deep Jacobian Products: Vanishing & Exploding Norms）"}
[谱缩放]{.kicker}

::: {.cols .vc}
::: {.col}
- **指数的深度缩放（$\mathbf{J} = \mathbf{J}_K \cdots \mathbf{J}_1$）：** 对重复的 $\mathbf{W} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$，$\mathbf{W}^K = \mathbf{V}\boldsymbol{\Lambda}^K\mathbf{V}^{-1}$ 按 $|\lambda_{\max}|^K$ 缩放。
- **在深度 $K = 50$：** $|\lambda_{\max}| = 0.9 \implies 0.9^{50} \approx 0.005$（消失）；$|\lambda_{\max}| = 1.1 \implies 1.1^{50} \approx 117$（爆炸）。
- **输入梯度与权重梯度：** $\mathbf{J}_K \cdots \mathbf{J}_1$ 给出 $\partial g/\partial\mathbf{x}$；训练需要 $\nabla_{\mathbf{W}_k}\ell$。
:::

::: {.col .fig .big}
@fig:ch34-calc-deep-jacobian-norms
:::
:::
:::

::: {.slide title="结合律与 670 倍的代价差距（Associativity and the 670× Cost Gap）"}
[乘法次序]{.kicker}

::: {.cols .vc}
::: {.col}
- **同一个乘积，不同的加括号：** 要对标量损失 $\ell$ 求导，我们把 $1 \times h$ 的行向量 $\mathbf{u}^\top = \partial\ell/\partial\mathbf{h}_3$ 乘进 $\mathbf{J}_3\mathbf{J}_2\mathbf{J}_1$（$h = n = 1000$）。
- **从左到右（反向模式 / VJP）：** $(((\mathbf{u}^\top \mathbf{J}_3)\mathbf{J}_2)\mathbf{J}_1)$ 让每一个中间结果都保持为 $1 \times h$ 的行向量：三次矩阵–向量积，花费 $h^2 + h^2 + hn = 3 \times 10^6$ 次乘法。
- **从右到左（矩阵–矩阵的陷阱）：** 先形成 $\mathbf{J}_2\mathbf{J}_1$ 与 $\mathbf{J}_3(\mathbf{J}_2\mathbf{J}_1)$，花费 $2h^2n + hn = 2.001 \times 10^9$ 次乘法，**慢 $667\times$（$2h/3$）**。
:::

::: {.col .fig}
![](../img/mdl-cal-jacobian-chain-order.svg){width=100%}
:::
:::
:::

::: {.slide title="微分法：一条法则取代表格（The Differential Method: One Rule Replaces Tables）"}
[一阶微分]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 1 步：展开 $df$：** 用线性、矩阵乘积法则 $d(\mathbf{A}\mathbf{B}) = (d\mathbf{A})\mathbf{B} + \mathbf{A}(d\mathbf{B})$、转置 $d(\mathbf{A}^\top) = (d\mathbf{A})^\top$，以及逐元 $d\varphi(\mathbf{X}) = \varphi'(\mathbf{X})\odot d\mathbf{X}$。
- **第 2 步：配上典范内积：** 整理成 $df = \langle \mathbf{M}, d\mathbf{X}\rangle = \operatorname{tr}(\mathbf{M}^\top d\mathbf{X})$，再读出 $\nabla_{\mathbf{X}} f = \mathbf{M}$。
:::

::: {.col .fig .big}
@fig:ch34-calc-differential-recipe
:::
:::
:::

::: {.slide title="分离 dX 的迹搬移法则（The Trace Move Rule for Isolating dX）"}
[伴随代数]{.kicker}

::: {.cols .vc}
::: {.col}
- **迹的循环恒等式（$\operatorname{tr}(\mathbf{U}\mathbf{V}) = \operatorname{tr}(\mathbf{V}\mathbf{U})$）：**
  - 左乘因子：$\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{B}^\top\mathbf{A}, \mathbf{C}\rangle$。
  - 右乘因子：$\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{A}\mathbf{C}^\top, \mathbf{B}\rangle$。
  - Hadamard 掩码：$\langle \mathbf{A}, \mathbf{B} \odot \mathbf{C}\rangle = \langle \mathbf{A} \odot \mathbf{B}, \mathbf{C}\rangle$。
:::

::: {.col .fig .big}
@fig:ch34-calc-trace-move-rule
:::
:::
:::

::: {.slide title="推导线性、二次与最小二乘梯度（Deriving Linear, Quadratic, and Least-Squares Gradients）"}
[推导实例]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 线性型 $\mathbf{a}^\top\mathbf{x}$：** $df = \langle \mathbf{a}, d\mathbf{x}\rangle \implies \nabla_{\mathbf{x}}(\mathbf{a}^\top\mathbf{x}) = \mathbf{a}$。
- **2. 二次型 $\mathbf{x}^\top\mathbf{A}\mathbf{x}$：** $df = \langle (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}, d\mathbf{x}\rangle \implies \nabla_{\mathbf{x}}(\mathbf{x}^\top\mathbf{A}\mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$（仅当 $\mathbf{A} = \mathbf{A}^\top$ 时等于 $= 2\mathbf{A}\mathbf{x}$）。
- **3. 最小二乘 $\|\mathbf{W}\mathbf{x} - \mathbf{y}\|_2^2$：** $d\ell = \langle 2\mathbf{r}\mathbf{x}^\top, d\mathbf{W}\rangle \implies \nabla_{\mathbf{W}}\ell = 2(\mathbf{W}\mathbf{x} - \mathbf{y})\mathbf{x}^\top$。
:::

::: {.col .fig .big}
@fig:ch34-calc-worked-matrix-grads
:::
:::
:::

::: {.slide title="健全性检查：形状、1×1 标量，以及非对称检验（Sanity Checks: Shape, 1×1 Scalar, and Nonsymmetric Test）"}
[调试矩阵梯度]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 形状检查：** 抓住矩形矩阵（$p \neq q$）上缺失的转置，但漏掉方阵（$p = q$）。
- **2. $1 \times 1$ 标量检查：** 抓住缺失的因子 $2$ 与符号，但漏掉所有转置。
- **3. 非对称数值检验：** 在随机非对称方阵上对照自动微分，抓住*每一个*错误。
:::

::: {.col .fig .big}
@fig:ch34-calc-three-sanity-checks
:::
:::
:::

::: {.slide title="一层的一般反向法则（VJP）（The General Backward Rule (VJP) of a Layer）"}
[层的伴随]{.kicker}

::: {.cols .vc}
::: {.col}
- **不要 $10^{12}$ 个元素的张量雅可比矩阵：** 一层 $\mathbf{Y} = \mathbf{F}(\mathbf{X})$ 把上游伴随 $\bar{\mathbf{Y}} = \nabla_{\mathbf{Y}}\ell$ 直接映到 $\bar{\mathbf{X}} = \nabla_{\mathbf{X}}\ell$。
- **伴随对偶恒等式：** $\bar{\mathbf{X}}$ 是满足对一切 $d\mathbf{X}$ 有 $\langle \bar{\mathbf{X}}, d\mathbf{X}\rangle = \langle \bar{\mathbf{Y}}, d\mathbf{Y}\rangle$ 的唯一矩阵。
- **向量 VJP：** 当 $d\mathbf{y} = \mathbf{J}\,d\mathbf{x}$ 时，$\bar{\mathbf{x}} = \mathbf{J}^\top\bar{\mathbf{y}}$。
:::

::: {.col .fig .big}
@fig:ch34-calc-layer-vjp-duality
:::
:::
:::

::: {.slide title="批量矩阵乘法的反向法则（Backward Rules for Batched Matrix Multiplication）"}
[多层感知机的核心原语]{.kicker}

::: {.cols .vc}
::: {.col}
- **批量矩阵乘（$\mathbf{Y} = \mathbf{X}\mathbf{W}$）：** $\langle \bar{\mathbf{Y}}, (d\mathbf{X})\mathbf{W} + \mathbf{X}(d\mathbf{W})\rangle$ 立刻给出 $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$ 与 $\bar{\mathbf{W}} = \mathbf{X}^\top\bar{\mathbf{Y}}$。
- **逐元与偏置法则：** $\mathbf{Y} = \boldsymbol{\varphi}(\mathbf{X}) \implies \bar{\mathbf{X}} = \varphi'(\mathbf{X}) \odot \bar{\mathbf{Y}}$；$\mathbf{Z} = \mathbf{Y} + \mathbf{1}\mathbf{b}^\top \implies \bar{\mathbf{b}} = \bar{\mathbf{Z}}^\top\mathbf{1}$。
:::

::: {.col .fig .big}
@fig:ch34-calc-batched-matmul-vjp
:::
:::
:::

::: {.slide title="在代码里抓住方阵的转置错误（Catching Square-Matrix Transpose Bugs in Code）"}
[数值验证]{.kicker}

我们可以直接检验矩阵乘积的反向法则：在随机的**方的非对称** $3 \times 3$ 矩阵上，对标量探针 $s = \langle \bar{\mathbf{Y}}, \mathbf{X}\mathbf{W}\rangle$ 求导，并放上同形的、貌似有理的转置错误：

@!mdl-matrix-calculus-autodiff-a-few-key-identities-derived-not-tabulated-1

::: {.d2l-note}
每一条推导出的法则都印出 `True`，而每一个貌似有理的错误猜测（`2 A x`、`Ybar W` 与 `(X^T Ybar)^T`）都印出 `False`。自定义的反向法则永远要在非对称矩阵上检验。
:::
:::

::: {.slide title="手算追踪 2-2-1 网络的全部权重梯度（Hand-Tracing All Weight Gradients of the 2-2-1 Network）"}
[完整的层扫描]{.kicker}

在 $\mathbf{x} = (1, 1)^\top$（其中 $\mathbf{a} = (3, -2)^\top$，掩码 $\mathbf{m} = (1, 0)^\top$，$\mathbf{h} = (3, 0)^\top$）处，从 $\bar{g} = 1$ 向后应用我们的三条局部 VJP 法则，得到 2-2-1 网络的每一个参数梯度：

1. **输出层 $g = \mathbf{w}_2^\top\mathbf{h}$：** $\bar{\mathbf{h}} = \bar{g}\mathbf{w}_2 = (2, -1)^\top$，并且 $\bar{\mathbf{w}}_2 = \bar{g}\mathbf{h} = (3, 0)^\top$。
2. **$\mathrm{ReLU}$ 与偏置 $\mathbf{h} = \boldsymbol{\varphi}(\mathbf{a})$，$\mathbf{a} = \mathbf{W}_1\mathbf{x} + \mathbf{b}$：** $\bar{\mathbf{a}} = \mathbf{m} \odot \bar{\mathbf{h}} = (2, 0)^\top$，并且 $\bar{\mathbf{b}} = \bar{\mathbf{a}} = (2, 0)^\top$。
3. **第一线性层：** $\bar{\mathbf{W}}_1 = \bar{\mathbf{a}}\mathbf{x}^\top$ $= \begin{pmatrix} 2 & 2 \\ 0 & 0 \end{pmatrix}$，并且 $\bar{\mathbf{x}} = \mathbf{W}_1^\top\bar{\mathbf{a}} = (2, 4)^\top$。

@!mdl-matrix-calculus-backward-rules-of-a-layer-1
:::

::: {.slide title="softmax 雅可比矩阵与对数和指数的凸性（The Softmax Jacobian and Log-Sum-Exp Convexity）"}
[分类器的导数]{.kicker}

::: {.cols .vc}
::: {.col}
- **softmax 雅可比矩阵：** 对 $p_i = e^{z_i}/\sum_k e^{z_k}$ 求导，给出 $\mathbf{J}_{\operatorname{softmax}}(\mathbf{z}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$，零向量 $\mathbf{1}$ 来自平移不变性。
- **对数和指数凸性的统计证明：** 因为 $\mathbf{p} = \nabla\operatorname{LSE}(\mathbf{z})$，处处有 $\mathbf{v}^\top\mathbf{H}_{\operatorname{LSE}}\mathbf{v} = \operatorname{Var}_{I \sim \mathbf{p}}(v_I) \ge 0$。
:::

::: {.col .fig .big}
@fig:ch34-calc-softmax-jacobian-var
:::
:::
:::

::: {.slide title="softmax 加交叉熵坍缩为 p − y（Softmax + Cross-Entropy Collapses to p − y）"}
[logit 梯度]{.kicker}

::: {.cols .vc}
::: {.col}
- **$1/p_i$ 的干净相消：** 把 $\frac{\partial\ell}{\partial p_i} = -\frac{y_i}{p_i}$ 乘进 $\mathbf{J}_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$，分母里的 $p_i$ 相消。
- **logit 梯度公式：** $\nabla_{\mathbf{z}}\ell = \bigl(\sum_{i=1}^C y_i\bigr)\mathbf{p} - \mathbf{y}$，只要 $\sum_{i=1}^C y_i = 1$，它就坍缩为 $\mathbf{p} - \mathbf{y}$。
:::

::: {.col .fig .big}
@fig:ch34-calc-softmax-ce-cancel
:::
:::
:::

::: {.slide title="验证 softmax 的谱与双热目标的陷阱（Verifying Softmax Spectrum and Two-Hot Target Pitfall）"}
[代码验证]{.kicker}

在 logit $\mathbf{z} = (1, -0.5, 2)^\top$ 处，softmax 雅可比矩阵有一个零特征值（沿 $\mathbf{1}$）和两个正特征值，而未归一化的双热目标 $\mathbf{y} = (1, 1, 0)^\top$（$\sum_i y_i = 2$）的梯度是 $2\mathbf{p} - \mathbf{y}$，而不是 $\mathbf{p} - \mathbf{y}$：

@!matrix-calculus-autodiff-softmax-jacobian
:::

::: {.slide title="概念检查：矩阵微积分（Concept Check: Matrix Calculus）"}
[复习与练习]{.kicker}

用微分法、迹搬移法则与雅可比链式法则回答这三个问题：

1. **矩阵分解的梯度：** 对损失 $\ell(\mathbf{U}, \mathbf{V}) = \tfrac{1}{2}\|\mathbf{U}\mathbf{V} - \mathbf{X}\|_F^2$，残差 $\mathbf{R} = \mathbf{U}\mathbf{V} - \mathbf{X} \in \mathbb{R}^{m \times n}$，$\mathbf{U} \in \mathbb{R}^{m \times r}$，$\mathbf{V} \in \mathbb{R}^{r \times n}$，用 $d\ell = \langle \mathbf{R}, (d\mathbf{U})\mathbf{V} + \mathbf{U}(d\mathbf{V})\rangle$ 求 $\nabla_{\mathbf{U}}\ell$ 与 $\nabla_{\mathbf{V}}\ell$。
2. **softmax VJP 的复杂度：** 在 $C$ 个类别/词元上的自注意力里，形成 $\mathbf{J}_{\operatorname{softmax}} \in \mathbb{R}^{C \times C}$ 再乘以 $\mathbf{u}$ 花费 $O(C^2)$ 次运算。不形成 $\mathbf{J}$，$\mathbf{J}_{\operatorname{softmax}}^\top\mathbf{u} = (\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)\mathbf{u}$ 能多快求值？
3. **死亡的 ReLU 参数：** 在我们的 2-2-1 $\mathrm{ReLU}$ 网络于 $\mathbf{x} = (1, 1)^\top$ 处，隐藏单元 2 的预激活 $a_2 = -2 < 0$。单元 2 的哪些参数在这个例子上收到了非零梯度？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 应用迹搬移法则给出 $d\ell = \langle \mathbf{R}\mathbf{V}^\top, d\mathbf{U}\rangle + \langle \mathbf{U}^\top\mathbf{R}, d\mathbf{V}\rangle$，因此 $\nabla_{\mathbf{U}}\ell = \mathbf{R}\mathbf{V}^\top \in \mathbb{R}^{m \times r}$，并且 $\nabla_{\mathbf{V}}\ell = \mathbf{U}^\top\mathbf{R} \in \mathbb{R}^{r \times n}$（两者都与它们的变量形状相符）。
2. 把 $(\operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top)\mathbf{u}$ 改写成 $= \mathbf{p} \odot \bigl(\mathbf{u} - (\mathbf{p}^\top\mathbf{u})\mathbf{1}\bigr)$，只需要一次点积 $\mathbf{p}^\top\mathbf{u}$、一次广播减法，以及一次逐元乘法：**时间与内存都是 $O(C)$**，而不是 $O(C^2)$。
3. **一个都没有：** $\bar{\mathbf{W}}_1$ 的第 2 行是 $(0, 0)$，$\bar{b}_2 = 0$（因为 $m_2 = 0$），并且 $\bar{w}_{2,2} = h_2 = 0$。若一个 $\mathrm{ReLU}$ 单元在整个训练集上都为负，梯度下降永远不更新它的权重（“死亡 $\mathrm{ReLU}$”）。
:::
:::

::: {.slide title="小结：矩阵微积分与层的反向法则（Summary: Matrix Calculus & Layer Backward Rules）"}
[要点]{.kicker}

| 运算 / 概念 | 前向公式 | 雅可比矩阵 / 反向 VJP 法则 |
| :--- | :--- | :--- |
| **向量映射的线性化** | $\mathbf{y} = \mathbf{f}(\mathbf{x}) : \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{f}(\mathbf{x}+\boldsymbol{\delta}) \approx \mathbf{f}(\mathbf{x}) + \mathbf{J}_{\mathbf{f}}\boldsymbol{\delta}$，$[\mathbf{J}_{\mathbf{f}}]_{ij} = \frac{\partial f_i}{\partial x_j}$ |
| **链式法则与 VJP 次序** | $\mathbf{f} = \mathbf{f}_K \circ \cdots \circ \mathbf{f}_1$ | $\mathbf{u}^\top\mathbf{J} = ((\mathbf{u}^\top\mathbf{J}_K)\cdots)\mathbf{J}_1$（$O(Kh^2)$ 对从右到左的 $O(Kh^3)$） |
| **微分与搬移法则** | $df = \langle \nabla_{\mathbf{X}}f, d\mathbf{X}\rangle = \operatorname{tr}((\nabla_{\mathbf{X}}f)^\top d\mathbf{X})$ | $\langle \mathbf{A}, \mathbf{B}\mathbf{C}\rangle = \langle \mathbf{B}^\top\mathbf{A}, \mathbf{C}\rangle$ $= \langle \mathbf{A}\mathbf{C}^\top, \mathbf{B}\rangle$ |
| **二次型** | $f(\mathbf{x}) = \mathbf{x}^\top\mathbf{A}\mathbf{x}$ | $\nabla_{\mathbf{x}} f = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$（当且仅当 $\mathbf{A} = \mathbf{A}^\top$ 时等于 $= 2\mathbf{A}\mathbf{x}$） |
| **批量线性层** | $\mathbf{Y} = \mathbf{X}\mathbf{W} + \mathbf{1}\mathbf{b}^\top$ | $\bar{\mathbf{X}} = \bar{\mathbf{Y}}\mathbf{W}^\top$，$\bar{\mathbf{W}} = \mathbf{X}^\top\bar{\mathbf{Y}}$，$\bar{\mathbf{b}} = \bar{\mathbf{Y}}^\top\mathbf{1}$ |
| **逐元激活** | $\mathbf{Y} = \boldsymbol{\varphi}(\mathbf{X})$ | $\bar{\mathbf{X}} = \varphi'(\mathbf{X}) \odot \bar{\mathbf{Y}}$（$O(n)$ 次运算里的对角掩码） |
| **softmax 与交叉熵** | $\mathbf{p} = \operatorname{softmax}(\mathbf{z})$，$\ell = -\mathbf{y}^\top\log\mathbf{p}$ | $\mathbf{J}_{\operatorname{softmax}} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$；$\nabla_{\mathbf{z}}\ell = \mathbf{p} - \mathbf{y}$（当 $\sum_i y_i = 1$） |
:::
