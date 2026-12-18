# 特征分解（Eigendecompositions）
:label:`sec_mdl-eigendecompositions`

在 :numref:`sec_mdl-linear-maps` 中，我们问一个矩阵（matrix）作用一次时对空间做了什么。然而机器学习中的许多计算会把同一个矩阵一遍又一遍地用上去。一个各层相同的深层线性网络，在 50 层之后计算的是 $\mathbf A^{50}\mathbf x$，而在一个二次（quadratic）目标上的梯度下降（gradient descent）在每一步都把误差乘上同一个固定的矩阵。在每一种情形里，我们都想知道信号是在增长、在消亡，还是在稳定下来，以及这件事发生得有多快。把矩阵的幂乘开给了我们数字，却并不解释这些数字。

两个网页之间的一次随机游走（random walk）是这个问题最小的版本。假设页面 1 上的一个冲浪者留在页面 1，或者以各 $1/2$ 的概率（probability）点击到页面 2；从页面 2，她以 $3/4$ 的概率留下，以 $1/4$ 的概率回到页面 1。设向量（vector） $\mathbf p_k$ 存放点击 $k$ 次之后位于每一个页面的概率。每一次点击都把这个向量乘上一个固定的矩阵，

$$
\mathbf p_{k+1}=\mathbf P\mathbf p_k,
\qquad
\mathbf P=\begin{pmatrix}1/2&1/4\\1/2&3/4\end{pmatrix},
$$

它的列记录从每一个页面出发的点击概率，因此加起来是一。从页面 1 出发，$\mathbf p_0=(1,0)$，前几个分布是 $(0.5,0.5)$、$(0.375,0.625)$、$(0.344,0.656)$ 和 $(0.336,0.664)$。变化随着每一次点击缩小，仿佛这次游走正在安定到一个固定的分布上。冲浪者在 50 次点击之后在哪里，分布收敛得有多快？PageRank 对整个万维网问的正是同一个问题。

关键是把起始向量改写到少数几个特殊方向的坐标里，这些方向就是特征向量（eigenvector），矩阵沿着它们的作用不过是乘上一个数。在那些坐标里，每一个分量都独自按标量幂 $\lambda^k$ 演化。

在 :numref:`sec_linear-algebra` 中，我们已经把特征向量作为矩阵只会拉伸的方向遇见过：对称（symmetric）矩阵 $\mathbf S=\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 把 $(1,1)$ 拉伸 3 倍，把 $(1,-1)$ 拉伸 1 倍，并且对任何一个对称矩阵，我们有 $\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$。这里我们丢掉对称性的要求。我们学习如何找出一个任意方阵（square matrix）的特征值（eigenvalue），看一组完整的特征向量何时存在、当它不存在时用什么来代替，然后证明为什么对称性保证的要多得多。

三件结果分量最重：$\mathbf A^k\mathbf x$ 的特征向量展开 :eqref:`eq_mdl-eig-power-expansion`，谱定理（spectral theorem），以及写成平方的加权和的二次型（quadratic form） :eqref:`eq_mdl-quadform`。赶时间的读者可以从 :numref:`subsec_mdl-diagonalization` 直接跳到 :numref:`subsec_mdl-spectral-theorem`。我们把两个实践问题留给 :numref:`sec_mdl-spectra-in-practice`：当矩阵很大时如何定位并计算特征值，以及特征值会误导我们的那些情形。本节自始至终我们用 NumPy 计算，只要一个实矩阵有复数（complex）特征值，它的 `eig` 函数就把它们返回出来。
```{.python .input #eigendecomposition-imports}
#@tab mxnet
import numpy as np
```

```{.python .input #eigendecomposition-imports}
#@tab pytorch
import numpy as np
```

```{.python .input #eigendecomposition-imports}
#@tab tensorflow
import numpy as np
```

```{.python .input #eigendecomposition-imports}
#@tab jax
import numpy as np
```
## 特征值与对角化（Eigenvalues and Diagonalization）

### 特征向量与特征值（Eigenvectors and Eigenvalues）
:label:`subsec_mdl-eigen-definition`

某些输入向量只被 $\mathbf P$ 重新缩放，仿佛这个矩阵是单独一个数。把 $\mathbf P$ 作用到 $(1,2)$ 上，得到 $\mathbf P(1,2)=(\tfrac12+\tfrac12,\ \tfrac12+\tfrac32)=(1,2)$，把它完全保持不变，而把 $\mathbf P$ 作用到 $(1,-1)$ 上，得到 $(\tfrac12-\tfrac14,\ \tfrac12-\tfrac34)=\tfrac14(1,-1)$。沿着第一个方向，$\mathbf P$ 乘以 $1$；沿着第二个方向，它乘以 $1/4$。

一般地，一个非零向量 $\mathbf v$ 称为方阵 $\mathbf A$ 的一个*特征向量*，对应的*特征值*为 $\lambda$，如果

$$
\mathbf{A}\mathbf{v} = \lambda \mathbf{v}.
$$
:eqlabel:`eq_mdl-eigpair`

用几何的话说，$\mathbf A$ 只把一个特征向量拉伸因子 $\lambda$，当 $\lambda<0$ 时把它的方向反过来。对冲浪者的矩阵 $\mathbf P$，特征对 $(\lambda,\mathbf v)$ 是 $(1,(1,2))$ 与 $(\tfrac14,(1,-1))$。我们把零向量排除在特征向量之外，因为它对每一个 $\lambda$ 都平凡地满足 :eqref:`eq_mdl-eigpair`。然而，对一个固定的 $\lambda$，$\mathbf A\mathbf v=\lambda\mathbf v$ 的全部解连同 $\mathbf 0$，构成一个称为 $\lambda$ 的*特征空间*（eigenspace）的线性子空间（subspace）。

另一方面，特征值 $\lambda=0$ 是完全正当的。它意味着对某个非零的 $\mathbf v$ 有 $\mathbf A\mathbf v=\mathbf 0$，因此一个方阵是奇异矩阵（singular matrix），当且仅当 $0$ 是它的特征值之一。还要注意，一个实矩阵不必有任何实特征向量：旋转 $90^\circ$ 会转动平面上每一个非零方向。它的特征值结果是复数的，这个情形我们在 :numref:`subsec_mdl-complex-rotation` 中处理。

人们很容易把特征向量和椭圆（ellipse）的轴搞混，那个椭圆是一个可逆（invertible）的 $2\times2$ 矩阵作用到单位圆（unit circle）上产生的。:numref:`fig_mdl-la-eig-ellipse` 说明为什么这两个概念不同。对对称矩阵 $\mathbf S$，特征向量确实落在椭圆的轴上。然而对上三角（upper triangular）矩阵 $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$，它们并不如此：它的特征向量是 $\lambda=1$ 的 $(1,0)$ 和 $\lambda=2$ 的 $(1,1)$，而椭圆的轴指向 $58^\circ$ 和 $-32^\circ$（:numref:`sec_mdl-svd-low-rank` 说明如何计算它们）。椭圆的轴标出拉伸最大和最小的方向，而特征向量标出完全不被旋转的方向。对对称矩阵，这两组方向总是重合，正如 :numref:`subsec_mdl-spectral-theorem` 的谱定理所证明的；对一般矩阵，它们不必重合。

![单位圆（虚线）和它的像（蓝色）。左：对对称矩阵 $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$，单位特征向量（绿色）落在椭圆的轴上，它们的像（红色）被缩放 3 倍和 1 倍（对 $\lambda=1$，两个箭头重合）。右：对上三角矩阵 $\left(\begin{smallmatrix}1&1\\0&2\end{smallmatrix}\right)$，特征向量 $(1,0)$ 与 $(1,1)$ 并不与椭圆的轴（灰色）对齐。](../img/mdl-la-eig-ellipse.svg)
:label:`fig_mdl-la-eig-ellipse`

### 特征多项式（The Characteristic Polynomial）
:label:`subsec_mdl-finding-eigenvalues`

我们靠观察发现了 $\mathbf P$ 的特征向量，这在更大的矩阵上走不远。要系统地找出任何一个方阵的特征值，把 $\lambda\mathbf v$ 移到 :eqref:`eq_mdl-eigpair` 的左边，并把 $\mathbf v$ 提出来：

$$
(\mathbf{A} - \lambda \mathbf{I})\mathbf{v} = \mathbf 0.
$$
:eqlabel:`eq_mdl-eigvalue_der`

一个非零解 $\mathbf v$ 存在，当且仅当 $\mathbf A-\lambda\mathbf I$ 有一个非平凡的零空间（null space）——也就是说，当且仅当它是奇异的，从而 $\det(\mathbf A-\lambda\mathbf I)=0$。把这个行列式（determinant）展开，得到 $\lambda$ 的一个 $n$ 次多项式，称为*特征多项式*（characteristic polynomial） $p(\lambda)=\det(\mathbf A-\lambda\mathbf I)$。它的根恰好是 $\mathbf A$ 的特征值。一旦知道一个根 $\lambda$，求解齐次线性方程组 :eqref:`eq_mdl-eigvalue_der` 就给出它的特征空间。

让我们在冲浪者的矩阵上跑一遍这个做法：

$$
\det(\mathbf P-\lambda\mathbf I)
=\Bigl(\tfrac12-\lambda\Bigr)\Bigl(\tfrac34-\lambda\Bigr)-\tfrac14\cdot\tfrac12
=\lambda^2-\tfrac54\lambda+\tfrac14
=(\lambda-1)\Bigl(\lambda-\tfrac14\Bigr).
$$

根是 $1$ 和 $1/4$，与我们早先注意到的两个缩放因子相符。因为 $\mathbf P-\lambda\mathbf I$ 在每一个根处都是奇异的，单独一行就足以找出特征向量。对 $\lambda=1$，$\mathbf P-\mathbf I$ 的第一行给出 $-\tfrac12v_1+\tfrac14v_2=0$，因此 $v_2=2v_1$，我们可以选取 $\mathbf v=(1,2)$。对 $\lambda=\tfrac14$，$\mathbf P-\tfrac14\mathbf I$ 的第一行给出 $\tfrac14v_1+\tfrac14v_2=0$，得到 $\mathbf v=(1,-1)$。要记住，每一个特征向量只确定到一个非零标量因子：如果 $\mathbf v$ 是一个特征向量，那么对任何 $c\neq0$，$c\mathbf v$ 也是，因为 :eqref:`eq_mdl-eigpair` 的两边都乘上了 $c$。

实践中我们把这套代数留给数值库。NumPy 的 `eig` 返回特征值，以及一个以对应特征向量为列的矩阵；下面最后一行一次检验全部特征对的 :eqref:`eq_mdl-eigpair`。
```{.python .input #eigendecomposition-an-example}
P = np.array([[0.5, 0.25], [0.5, 0.75]])
lam, V = np.linalg.eig(P)
print('eigenvalues:', lam)
print('eigenvectors (columns):\n', V)
print('max |P V - V diag(lam)|:', np.abs(P @ V - V * lam).max())
```
顺序、尺度和符号都由库自行决定：这里 `eig` 把特征值返回为 $1/4$ 和 $1$，而各列是平行于 $(1,-1)$ 和 $(1,2)$ 的单位长度向量。

数值库实际上并不构造并求解特征多项式。对 $n\ge5$，多项式的根没有用根式表示的一般闭式公式，而且即使对中等的 $n$，根对多项式系数里微小的舍入误差也出了名地敏感。取而代之的是，`eig` 施加一串正交（orthogonal）的换基（change of basis），逐步把矩阵驱赶到三角形式，而不改变它的特征值。一个三角矩阵把它的特征值直接显示在对角线上：减去 $\lambda\mathbf I$ 仍保持它是三角的，而一个三角矩阵的行列式就是它的对角元的乘积（:numref:`subsec_mdl-determinant-general`）。对大到根本无法分解的矩阵，幂迭代（power iteration）（:numref:`subsec_mdl-power-iteration`）只用矩阵–向量乘积来提取占优的特征值。

### 对角化（Diagonalization）
:label:`subsec_mdl-diagonalization`

我们现在可以回答关于 $\mathbf P^{50}\mathbf p_0$ 的那个开场问题。把 $\mathbf P$ 的两个特征向量收集为矩阵 $\mathbf V$ 的列，并把它们的特征值放在 $\boldsymbol\Lambda$ 的对角线上：

$$
\mathbf V=\begin{pmatrix}1&1\\2&-1\end{pmatrix},
\qquad
\boldsymbol\Lambda=\begin{pmatrix}1&0\\0&1/4\end{pmatrix}.
$$

并排写成列，两个特征向量方程 $\mathbf P\mathbf v_i=\lambda_i\mathbf v_i$ 紧凑地读成 $\mathbf P\mathbf V=\mathbf V\boldsymbol\Lambda$。因为 $\det\mathbf V=-1-2=-3\neq0$，矩阵 $\mathbf V$ 可逆，且 $\mathbf V^{-1}=\tfrac13\left(\begin{smallmatrix}1&1\\2&-1\end{smallmatrix}\right)$。从右边乘上 $\mathbf V^{-1}$，得到

$$
\mathbf{P} = \mathbf{V} \boldsymbol{\Lambda} \mathbf{V}^{-1}.
$$
:eqlabel:`eq_mdl-eig_decomp`

从右向左把这个分解读成三步：换到特征向量坐标（$\mathbf V^{-1}$），把每一个坐标按它的特征值独立地缩放（$\boldsymbol\Lambda$），再换回原来的坐标（$\mathbf V$）。一个可以写成 $\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$ 的方阵 $\mathbf A$，其中 $\mathbf V$ 可逆而 $\boldsymbol\Lambda$ 是对角的，称为*可对角化*（diagonalizable）的，而这个分解本身就是它的*特征分解*（eigendecomposition）。这样一个分解存在，当且仅当 $\mathbf A$ 有 $n$ 个线性无关（linearly independent）的特征向量来填满 $\mathbf V$ 的列。

对一个可对角化矩阵取幂，现在变得毫不费力。在 $\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$ 的 $k$ 个副本的乘积里，每一对相邻的 $\mathbf V^{-1}\mathbf V$ 都消掉：

$$
\mathbf{A}^k = \overbrace{(\mathbf{V}\boldsymbol{\Lambda} \mathbf{V}^{-1})\cdots(\mathbf{V}\boldsymbol{\Lambda} \mathbf{V}^{-1})}^{\textrm{$k$ times}} =  \mathbf{V}\overbrace{\boldsymbol{\Lambda}\cdots\boldsymbol{\Lambda}}^{\textrm{$k$ times}}\mathbf{V}^{-1} = \mathbf{V}\boldsymbol{\Lambda}^k \mathbf{V}^{-1}.
$$

因此一个可对角化矩阵的幂化成标量的幂。把 $\mathbf A^k$ 作用到一个向量 $\mathbf x$ 上，并写 $\mathbf c=\mathbf V^{-1}\mathbf x$ 为 $\mathbf x$ 在特征基（eigenbasis）中的坐标（从而 $\mathbf x=\sum_i c_i\mathbf v_i$），我们得到

$$
\mathbf A^k\mathbf x=\mathbf V\boldsymbol\Lambda^k\mathbf c
=\sum_{i=1}^n c_i\lambda_i^k\mathbf v_i .
$$
:eqlabel:`eq_mdl-eig-power-expansion`

每一个特征坐标都作为几何序列 $c_i\lambda_i^k$ 独立地演化。对从页面 1 出发的冲浪者，$\mathbf c=\mathbf V^{-1}\mathbf p_0=\tfrac13(1,2)=(\tfrac13,\tfrac23)$，这给出任意点击次数 $k$ 之后的闭式分布：

$$
\mathbf p_k=\mathbf P^k\mathbf p_0
=\frac13\begin{pmatrix}1\\2\end{pmatrix}
+\frac23\Bigl(\frac14\Bigr)^k\begin{pmatrix}1\\-1\end{pmatrix}.
$$
:eqlabel:`eq_mdl-markov-closed-form`

这就完全解决了开场的问题。随着 $k$ 增长，第二项消失，分布趋近 $\boldsymbol\pi=(1/3,2/3)$：从长远看，冲浪者在页面 2 上花费的时间是页面 1 的两倍。剩余的误差在每一个分量上是 $\tfrac23\,4^{-k}$，并且总是指向特征向量 $(1,-1)$。每一次点击都把那个误差除以 $4$，因此 10 次点击之后它降到 $6\times10^{-7}$，50 次点击之后它低于 $10^{-30}$。作为一次健全性检验，令 $k=3$ 得到 $(\tfrac13+\tfrac1{96},\ \tfrac23-\tfrac1{96})=(0.34375,0.65625)$，与我们在开头算出的第三次迭代相符。:numref:`fig_mdl-la-markov-iterates` 说明了这个几何：因为每一个 $\mathbf p_k$ 的分量加起来是一，这些迭代沿着直线 $x+y=1$ 滑向 $\lambda=1$ 的特征向量与这条直线的交点。

![冲浪者的分布 $\mathbf p_k$ 沿着 $x+y=1$ 滑向 $\boldsymbol\pi=(1/3,2/3)$，也就是 $\lambda=1$ 的特征向量 $(1,2)$ 与这条直线相遇的地方。误差指向 $\lambda=1/4$ 的特征向量 $(1,-1)$，并且每一次点击缩小到 $1/4$。](../img/mdl-la-markov-iterates.svg)
:label:`fig_mdl-la-markov-iterates`

让我们验证五十次矩阵乘法与这个两项的特征展开给出同一个 $\mathbf p_{50}$，并检验相继误差的比值。
```{.python .input #mdl-eigendecomposition-diagonalization}
p0 = np.array([1.0, 0.0])
c = np.linalg.solve(V, p0)              # coordinates of p0 in the eigenbasis
print('P^50 p0             :', np.linalg.matrix_power(P, 50) @ p0)
print('sum c_i lam_i^50 v_i:', V @ (c * lam ** 50))
pi = np.array([1 / 3, 2 / 3])
errs = np.array([np.abs(np.linalg.matrix_power(P, k) @ p0 - pi).max()
                 for k in range(8)])
print('error ratios:', np.round(errs[1:] / errs[:-1], 4))
```
两次计算一致，而每一个相继的误差比值都是 $0.25$。特征值 $1$ 掌管 $\mathbf p_0$ 中幸存的那一部分，而特征值 $1/4$ 掌管消亡的那一部分。

同一个做法适用于一个可对角化矩阵的其他函数。当没有特征值为零时，$\mathbf A^{-1}=\mathbf V\boldsymbol\Lambda^{-1}\mathbf V^{-1}$：只需把对角线上的每一个特征值求逆。类似地，矩阵指数（matrix exponential） $e^{\mathbf A t}=\mathbf V e^{\boldsymbol\Lambda t}\mathbf V^{-1}$ 解线性微分方程（differential equation） $\dot{\mathbf x}=\mathbf A\mathbf x$，它是把每一个特征值取指数构造出来的；:numref:`sec_mdl-odes-solvers` 详细展开它。

**相似（similar）。** 特征分解告诉我们，$\mathbf P$ 与 $\boldsymbol\Lambda$ 表示的是写在两个不同的基（basis）里的完全同一个线性映射。一般地，由某个可逆的 $\mathbf B$ 经 $\mathbf A'=\mathbf B\mathbf A\mathbf B^{-1}$ 联系起来的两个矩阵称为*相似*的。下一条命题确认，换基不能改变一个矩阵的特征值。它依赖 :numref:`sec_mdl-linear-maps` 中行列式的可乘性，

$$
\det(\mathbf X\mathbf Y)=\det\mathbf X\,\det\mathbf Y,
$$

这特别地从 $\mathbf B\mathbf B^{-1}=\mathbf I$ 给出 $\det(\mathbf B^{-1})=1/\det\mathbf B$。

**命题（相似矩阵共享特征多项式）。** 对每一个方阵 $\mathbf A$ 和每一个可逆的 $\mathbf B$，

$$
\det(\mathbf B\mathbf A\mathbf B^{-1}-\lambda\mathbf I)=\det(\mathbf A-\lambda\mathbf I).
$$
:eqlabel:`eq_mdl-similar-charpoly`

**证明。** 把 $\lambda\mathbf I=\mathbf B(\lambda\mathbf I)\mathbf B^{-1}$ 改写，并把 $\mathbf B$ 与 $\mathbf B^{-1}$ 提出来：$\det(\mathbf B\mathbf A\mathbf B^{-1}-\lambda\mathbf I)=\det\bigl(\mathbf B(\mathbf A-\lambda\mathbf I)\mathbf B^{-1}\bigr)=\det\mathbf B\,\det(\mathbf A-\lambda\mathbf I)\,\det\mathbf B^{-1}=\det(\mathbf A-\lambda\mathbf I)$。$\blacksquare$

因此相似矩阵有相同的特征值，作为根也有相同的重数（multiplicity），而任何由特征多项式决定的量都是一个*相似不变量*（similarity invariant）。两个最有用的不变量是行列式和迹（trace）。对任何一个可对角化矩阵，

$$
\det(\mathbf{A}) = \det(\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1})
  = \det(\mathbf{V})\det(\boldsymbol{\Lambda})\det(\mathbf{V}^{-1})
  = \det(\boldsymbol{\Lambda})
  = \lambda_1 \lambda_2 \cdots \lambda_n .
$$
:eqlabel:`eq_mdl-det-eig`

因此行列式是特征值的乘积：无论 $\mathbf V$ 引入怎样的体积畸变，$\mathbf V^{-1}$ 都把它撤销，只留下 $\boldsymbol\Lambda$ 沿轴的缩放。对迹，我们用它的循环性质（:numref:`subsec_mdl-einsum`），

$$
\operatorname{tr}(\mathbf X\mathbf Y)=\operatorname{tr}(\mathbf Y\mathbf X),
$$

它对任何乘积为方阵的 $\mathbf X$ 与 $\mathbf Y$ 都成立。令 $\mathbf X=\mathbf V$、$\mathbf Y=\boldsymbol\Lambda\mathbf V^{-1}$，得到

$$
\operatorname{tr}(\mathbf{A})
  = \operatorname{tr}(\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1})
  = \operatorname{tr}(\boldsymbol{\Lambda}\mathbf{V}^{-1}\mathbf{V})
  = \operatorname{tr}(\boldsymbol{\Lambda})
  = \lambda_1+\cdots+\lambda_n .
$$
:eqlabel:`eq_mdl-tr-eig`

因此迹是特征值之和。在冲浪者的矩阵上，我们可以一眼检验这两个恒等式：$\operatorname{tr}\mathbf P=\tfrac12+\tfrac34=\tfrac54=1+\tfrac14$，以及 $\det\mathbf P=\tfrac38-\tfrac18=\tfrac14=1\cdot\tfrac14$。对任何一个 $2\times2$ 矩阵，这两个数直接把两个特征值确定为 $\lambda^2-(\operatorname{tr})\lambda+\det$ 的根。

事实上，这两个恒等式对*每一个*方阵都成立，无论是否可对角化，只要我们在 $\mathbb C$ 上按根的重数来计算特征值。由*代数基本定理*（fundamental theorem of algebra）（我们把它当作已知），每一个 $n$ 次多项式都在 $\mathbb C$ 上完全分解：

$$
\det(\mathbf A-\lambda\mathbf I)=\prod_{i=1}^n(\lambda_i-\lambda).
$$

令 $\lambda=0$，立刻得到 $\det\mathbf A=\prod_i\lambda_i$。对迹，比较两边 $\lambda^{n-1}$ 的系数。右边的系数是 $(-1)^{n-1}\sum_i\lambda_i$。左边，只有 $\mathbf A-\lambda\mathbf I$ 的对角元的乘积达到次数 $n-1$，给出 $(-1)^{n-1}\sum_i a_{ii}$。因此 $\operatorname{tr}\mathbf A=\sum_i\lambda_i$。因为一个实矩阵的任何非实特征值都成复共轭（conjugate）对出现，这个和与这个积都保持为实数。

最后，一个可对角化矩阵的秩（rank）等于它的非零特征值的个数，按重数计算：乘上可逆矩阵 $\mathbf V$ 与 $\mathbf V^{-1}$ 保持维数，因此 $\operatorname{rank}\mathbf A=\operatorname{rank}\boldsymbol\Lambda$。练习 :exref:`ex_mdl-eigendecomposition-rank-zero-eigenvalues` 考察一个矩阵不可对角化时会发生什么。

### 代数重数与几何重数（Algebraic and Geometric Multiplicity）
:label:`subsec_mdl-multiplicity`

冲浪者的矩阵有两个不同的特征值，并给出两个线性无关的特征向量。这不是巧合：不同的特征值总是产生线性无关的特征向量。

**命题（不同的特征值给出线性无关的特征向量）。** 属于不同特征值的特征向量是线性无关的。特别地，任何一个有 $n$ 个不同特征值的 $n\times n$ 矩阵都是可对角化的。

**证明。** 为了导出矛盾，假设某些特征向量 $\mathbf{v}_1,\ldots,\mathbf{v}_m$ 带有不同的特征值 $\lambda_1,\ldots,\lambda_m$，并且线性相关。在所有非平凡的相关关系中，选取非零系数最少的一个，$\sum_{i=1}^{m} c_i\mathbf{v}_i = \mathbf 0$，必要时重新编号使 $c_m\neq0$。这样一个关系必须至少有两个非零系数，因为单独 $c_m\mathbf{v}_m=\mathbf 0$ 会迫使 $\mathbf{v}_m=\mathbf 0$。现在把 $\mathbf{A}$ 作用到这个关系上，再减去原来关系的 $\lambda_m$ 倍：

$$
\mathbf 0 = \mathbf{A}\!\sum_i c_i\mathbf{v}_i - \lambda_m\!\sum_i c_i\mathbf{v}_i
   = \sum_{i=1}^{m-1} c_i(\lambda_i-\lambda_m)\,\mathbf{v}_i .
$$

$\mathbf{v}_m$ 那一项掉出去，留下一个更短的关系。然而它仍然是非平凡的：任何一个其他的非零系数 $c_i$（$i<m$）都作为 $c_i(\lambda_i-\lambda_m)\neq0$ 幸存，因为这些特征值互不相同。这与我们所选关系的最小性矛盾。当 $\mathbf A$ 有 $n$ 个不同的特征值时，它的 $n$ 个线性无关的特征向量构成 $\mathbb C^n$ 的一组基（当所有特征值都是实数时，构成 $\mathbb R^n$ 的一组基），因此 $\mathbf{V}$ 可逆。$\blacksquare$

当特征值重复时，我们必须同时追踪两个不同的计数。$\lambda$ 作为特征多项式的根出现的次数，是它的*代数重数*（algebraic multiplicity） $a(\lambda)$。它的特征空间的维数——它贡献的线性无关特征向量的个数——是它的*几何重数*（geometric multiplicity） $g(\lambda)$。

**命题。** 对一个方阵的每一个特征值 $\lambda$，有 $1\le g(\lambda)\le a(\lambda)$。

**证明。** 因为 $\mathbf A-\lambda\mathbf I$ 是奇异的，它的零空间是非平凡的，这就给出 $g\ge1$。为了上界，取特征空间的一组基 $\mathbf v_1,\ldots,\mathbf v_g$，把它扩充成 $\mathbb C^n$ 的一组基，并把这些基向量放成 $\mathbf B$ 的列。$\mathbf A\mathbf B$ 的前 $g$ 列就是 $\lambda\mathbf v_1,\ldots,\lambda\mathbf v_g$，因此在这组新基里，这个矩阵取块上三角（block upper triangular）的形式：

$$
\mathbf B^{-1}\mathbf A\mathbf B=\begin{pmatrix}\lambda\mathbf I_g&\mathbf X\\\mathbf 0&\mathbf Y\end{pmatrix}.
$$

由 :eqref:`eq_mdl-similar-charpoly`，这个矩阵与 $\mathbf A$ 有相同的特征多项式 $p$。让我们把多项式的变量写成 $t$，因为 $\lambda$ 现在代表我们固定的那个特征值。减去 $t\mathbf I$ 保持块上三角结构，对角块是 $(\lambda-t)\mathbf I_g$ 与 $\mathbf Y-t\mathbf I$。因为一个块上三角矩阵的行列式是它的对角块的行列式的乘积（:numref:`subsec_mdl-determinant-general`），我们得到 $p(t)=(\lambda-t)^g\det(\mathbf Y-t\mathbf I)$。因此 $(\lambda-t)^g$ 整除特征多项式，这意味着 $a\ge g$。$\blacksquare$

一个特征值永远不能提供比它作为根的重数更多的无关特征向量，尽管它可以提供得更少。现在为每一个特征空间选取一组基，并把所有选中的向量汇集到一起。它们合在一起是线性无关的：如果它们的一个线性组合等于零，就按特征值把各项分组；每一组要么是零，要么是一个特征向量，而关于不同特征值的那条命题迫使每一组都为零。因此一个矩阵至多拥有 $\sum_\lambda g(\lambda)$ 个线性无关的特征向量。在 $\mathbb C$ 上，代数重数之和为 $n$，并且对每一个 $\lambda$ 有 $g(\lambda)\le a(\lambda)$，这就给出一条干脆的判据：*$\mathbf A$ 的特征向量张成（span） $\mathbb C^n$，当且仅当对每一个复特征值 $\lambda$ 都有 $g(\lambda)=a(\lambda)$*。

一个实矩阵要有一组*实*特征向量的基，它的所有特征值也必须是实数。$90^\circ$ 旋转 $\mathbf R_{90}=\left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ 说明为什么这个额外的要求是必不可少的：它的特征值 $\pm i$ 各自满足 $g=a=1$，因此它有一组完整的复特征基，却根本没有实特征向量。

当特征值重复时，可对角化性可能彻底失败。最简单的反例是 :numref:`subsec_mdl-composition` 中的*剪切*（shear）：

$$
\mathbf{T} = \begin{pmatrix}
1 & 1 \\
0 & 1
\end{pmatrix}.
$$
:eqlabel:`eq_mdl-defective-shear`

它的特征多项式是 $(1-\lambda)^2$，因此 $\lambda=1$ 的代数重数是 $2$。然而 $(\mathbf{T}-\mathbf{I})\mathbf{v}=\mathbf 0$ 变成 $\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf v=\mathbf 0$，这迫使 $v_2=0$。特征空间只是由 $(1,0)$ 张成的那条直线，因此几何重数是 $1$。不存在特征基，而这个剪切不可对角化。任何一个对某个特征值有 $g(\lambda)<a(\lambda)$ 的矩阵称为*亏损*（defective）的。:numref:`fig_mdl-la-defective-shear` 把这个短缺变得可见：剪切让每一条水平直线按与其高度成比例的量向旁边滑动，只留下水平轴作为过原点、保持自身方向的唯一一条直线。（对照之下，一个特征值重复的可对角化 $2\times2$ 矩阵必须是 $\lambda\mathbf I$，它保持每一个方向。）

![亏损的剪切作用在平面上。每一条水平直线都按与其高度成比例的量向右滑动，把网格倾斜，而 $x$ 轴（绿色）映到自身：$\mathbf{T}\mathbf{e}_1=\mathbf{e}_1$ 是唯一的特征方向，$\lambda=1$。另一个基向量拾起一个水平分量，$\mathbf{T}\mathbf{e}_2=(1,1)$，因此没有第二个方向被保持：几何重数 1，对照代数重数 2。](../img/mdl-la-defective-shear.svg)
:label:`fig_mdl-la-defective-shear`

把剪切迭代下去，就看出亏损如何改变矩阵幂的行为：$\mathbf T^k=\left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$，因此 $\mathbf T^k\mathbf e_2=(k,1)$ 无界地增长，尽管唯一的特征值是 $1$。没有任何纯粹的特征展开能产生那个线性因子 $k$。下一小节解释它从哪里来。

### 若当形（The Jordan Normal Form）
:label:`subsec_mdl-jordan`

当几何重数不足时，不存在特征基。什么结构来代替它？对本书后面的内容，一个推论最要紧：一个亏损的特征值把 $\lambda^k$ 乘上 $k$ 的一个多项式。在复数上，每一个方阵都相似于一个由*若当块*（Jordan block）搭成的块对角（block diagonal）矩阵

$$
\mathbf{J}_m(\lambda) =
\begin{pmatrix}
\lambda & 1      &        &        \\
        & \lambda& \ddots &        \\
        &        & \ddots & 1      \\
        &        &        & \lambda
\end{pmatrix},
$$

这些是 $m\times m$ 的块，对角线上带着单独一个特征值 $\lambda$，紧挨在它上方的超对角线（superdiagonal）上是 $1$。这个分解就是*若当形*（Jordan form） :cite:`Horn.Johnson.2012`，我们使用它而不加证明。由 :eqref:`eq_mdl-similar-charpoly`，它与原来的矩阵有相同的特征值。

每一个若当块恰好提供一个特征向量，也就是它的第一个基向量。因此 $\lambda$ 的几何重数是带着 $\lambda$ 的块的个数，而它的代数重数是这些块的大小之和。特别地，一个矩阵可对角化，当且仅当每一个若当块的大小都是 $1\times1$。:eqref:`eq_mdl-defective-shear` 的剪切 $\mathbf T$ 就是单独一个块 $\mathbf{J}_2(1)$。

在反复作用之下，一个若当块所做的不只是简单地缩放。写 $\mathbf{J}_m(\lambda)=\lambda\mathbf{I}+\mathbf{N}$，其中 $\mathbf{N}$ 在对角线正上方有 $1$，其余地方是零。几何上，$\mathbf N$ 的作用是一次移位，把每一个基向量送到前一个，因此 $\mathbf N^m=\mathbf 0$（任何一个某次幂为零的矩阵称为*幂零*（nilpotent）的）。因为 $\mathbf{I}$ 与 $\mathbf{N}$ 交换（commute），我们可以用二项式定理（binomial theorem）展开幂。对 $m=2$，前两项之后的每一项都含有 $\mathbf{N}^2=\mathbf 0$，留下

$$
\mathbf{J}_2(\lambda)^k = (\lambda\mathbf{I}+\mathbf{N})^k
  = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}.
$$

从长远看，特征值仍然决定增长还是衰减，但现在它被乘上 $k$ 的一个多项式（对一个 $m\times m$ 的块，次数是 $m-1$）。当 $|\lambda|=1$ 时，如剪切那样，迭代线性地漂移。当 $|\lambda|$ 略小于 $1$ 时，发生一件更令人惊讶的事：右上分量 $k\lambda^{k-1}$ 起初增长，在 $k\approx-1/\log|\lambda|$ 附近达到峰值，然后才向零衰减。对 $\lambda=0.99$，这把峰值放在 $k\approx100$ 附近，那里这个分量达到 $100\cdot0.99^{99}\approx37$。让我们在数值上检验这个预言。
```{.python .input #mdl-eigendecomposition-jordan-power}
J = np.array([[0.99, 1.], [0., 0.99]])   # the Jordan block J_2(0.99)
for k in [1, 50, 100, 200, 800]:
    Jk = np.linalg.matrix_power(J, k)
    pred = k * 0.99 ** (k - 1)   # predicted corner entry, k * lambda^(k-1)
    print(f'k = {k:3d}   ||J^k|| = {np.linalg.norm(Jk, 2):8.3f}   '
          f'k * 0.99^(k-1) = {pred:8.3f}')
```
$\mathbf{J}$ 的每一个特征值都是 $0.99$，然而它的幂的范数（norm）在 $k=100$ 时爬到大约 $37$，在 $k=200$ 时仍是 $27$，然后指数因子 $0.99^k$ 才终于接管。单凭特征值并不能警告我们这种暂态增长（transient growth），这个现象我们在 :numref:`subsec_mdl-transient-growth` 中再回来看。

若当块代表一个实矩阵可以缺少一组实特征基的一种方式：它的特征向量就是太少。第二种方式在性质上很不一样。一个实矩阵可以在一个平面里没有任何实特征向量，因为它*旋转*那个平面。

### 复特征值（Complex Eigenvalues）
:label:`subsec_mdl-complex-rotation`

考虑转角为 $\theta$ 的平面旋转（:numref:`subsec_mdl-orthogonal-matrices`），

$$
\mathbf{R}_\theta = \begin{pmatrix}\cos\theta & -\sin\theta\\
                            \sin\theta & \phantom{-}\cos\theta\end{pmatrix}.
$$

只要 $\theta$ 不是 $\pi$ 的倍数，$\mathbf{R}_\theta$ 就转动每一个非零的实向量，不留下任何实特征向量。它的特征多项式 $\lambda^2-2\cos\theta\,\lambda+1$ 有复共轭根 $\lambda=\cos\theta\pm i\sin\theta=e^{\pm i\theta}$。这里模（modulus） $|\lambda|=1$ 反映 $\mathbf{R}_\theta$ 保持长度，而辐角（argument） $\pm\theta$ 记录旋转角。

现在看本章贯穿使用的 $2\times2$ 矩阵，它的分量里看不出明显的旋转：

$$
\mathbf A=\begin{pmatrix}1&2\\-1&3\end{pmatrix},
\qquad \operatorname{tr}\mathbf A=4,\quad \det\mathbf A=5 .
$$

它的特征多项式是 $\lambda^2-4\lambda+5$，根是 $\lambda=2\pm i=\sqrt5\,e^{\pm i\theta}$，其中 $\theta=\arctan\tfrac12\approx26.6^\circ$。为了找出 $2+i$ 的一个特征向量，读出 $\mathbf A-(2+i)\mathbf I$ 的第二行，它给出 $-w_1+(1-i)w_2=0$。令 $w_2=1$，得到

$$
\mathbf w=\begin{pmatrix}1-i\\1\end{pmatrix}
=\underbrace{\begin{pmatrix}1\\1\end{pmatrix}}_{\mathbf u}
+i\underbrace{\begin{pmatrix}-1\\0\end{pmatrix}}_{\mathbf v}.
$$

旋转藏在哪里？取任何一个实矩阵 $\mathbf{A}$，它有一个复特征对 $\mathbf{A}\mathbf{w}=\lambda\mathbf{w}$，其中 $\lambda=a+ib$ 且 $b\neq0$，并把特征向量分成实部与虚部（real and imaginary parts），$\mathbf{w}=\mathbf{u}+i\mathbf{v}$。展开 $\mathbf{A}(\mathbf{u}+i\mathbf{v})=(a+ib)(\mathbf{u}+i\mathbf{v})$，并令实部与虚部相等，得到

$$
\mathbf{A}\mathbf{u} = a\mathbf{u} - b\mathbf{v},
\qquad
\mathbf{A}\mathbf{v} = b\mathbf{u} + a\mathbf{v}.
$$

两个像都留在 $\operatorname{span}\{\mathbf{u},\mathbf{v}\}$ 里，因此这个子空间在 $\mathbf{A}$ 下是不变（invariant）的。而且，它是一个真正的二维平面。如果 $\mathbf u$ 与 $\mathbf v$ 线性相关（linearly dependent），它们的张成会是单独一条直线（不是零，因为 $\mathbf w\neq\mathbf 0$），被映到自身，而 $\mathbf A$ 在其上的作用是乘上某个实标量 $\mu$。那会迫使 $\mathbf A\mathbf w=\mu\mathbf w$，使 $\lambda=\mu$ 为实数，与 $b\neq0$ 矛盾。把 $\mathbf{v}$ 与 $\mathbf{u}$ 放成 $\mathbf{B}=[\mathbf{v}\;\;\mathbf{u}]$ 的列，就把这两个恒等式变成 $\mathbf{A}\mathbf{B}=\mathbf{B}\left(\begin{smallmatrix}a & -b\\ b & \phantom{-}a\end{smallmatrix}\right)$，或者等价地，

$$
\mathbf{B}^{-1}\mathbf{A}\mathbf{B}
= \begin{pmatrix} a & -b\\ b & \phantom{-}a \end{pmatrix}
= \underbrace{\sqrt{a^2+b^2}}_{r}\,
  \begin{pmatrix} \cos\theta & -\sin\theta\\ \sin\theta & \phantom{-}\cos\theta \end{pmatrix},
\qquad \theta=\arg(a+ib).
$$
:eqlabel:`eq_mdl-rotation-scaling-block`

在它的不变平面的基 $(\mathbf v,\mathbf u)$ 里，$\mathbf{A}$ 的作用是一个旋转–缩放（rotation–scaling）块 $r\mathbf R_\theta$：它按模 $r$ 缩放，并按辐角 $\theta$ 旋转。因为推导只用了 $\mathbf A\mathbf w=\lambda\mathbf w$，这个块与 $\mathbf w$ 如何被缩放或在相位（phase）上被旋转无关。这个联系反过来也成立：如果我们把 $(x,y)\in\mathbb{R}^2$ 等同于复数 $x+iy$，那么这个块把 $(x,y)$ 映到 $(ax-by,\,bx+ay)$，这不过是乘上复数 $a+ib$。

对我们的贯穿矩阵 $\mathbf A$，我们有 $\mathbf B=\left(\begin{smallmatrix}-1&1\\0&1\end{smallmatrix}\right)$ 以及 $\mathbf B^{-1}\mathbf A\mathbf B=\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$，它按 $\sqrt5$ 缩放并旋转 $26.6^\circ$。人们也许期望每一步都把一个向量拉长因子 $\sqrt5\approx2.24$。让我们从 `eig` 返回的特征向量算出这个块，并追踪迭代 $\mathbf A^k(1,0)$ 的实际长度。
```{.python .input #mdl-eigendecomposition-complex-eigenvalues-are-rotations-1}
A = np.array([[1., 2.], [-1., 3.]])
lam, V = np.linalg.eig(A)
j = np.argmax(lam.imag)                  # the eigenvalue a + ib with b > 0
r, theta = np.abs(lam[j]), np.angle(lam[j])
u, v = V[:, j].real, V[:, j].imag
B = np.column_stack([v, u])              # basis (v, u) of the invariant plane
print(f'lambda = {lam[j]:.4f}   r = {r:.4f}   theta = {theta:.4f}')
print('B^-1 A B =\n', np.round(np.linalg.inv(B) @ A @ B, 4))
xs = [np.array([1., 0.])]
for _ in range(8):
    xs.append(A @ xs[-1])
norms = np.linalg.norm(xs, axis=1)
print('norm ratios:', np.round(norms[1:] / norms[:-1], 2))
x20 = np.linalg.matrix_power(A, 20) @ np.array([1., 0.])
print(f'average rate ||A^20 x||^(1/20) = {np.linalg.norm(x20) ** (1 / 20):.3f}')
```
无论 `eig` 选取哪一个特征向量，得到的块都是 $\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$。然而向量的长度并*不*在每一步按稳定的因子 $2.24$ 增长。沿着轨迹 $(1,0)\to(1,-1)\to(-1,-4)\to(-9,-11)\to(-31,-24)$，逐步的范数比值在大约 $1.4$ 与 $3.5$ 之间摆动。原因是，缩放只在坐标 $(\mathbf v,\mathbf u)$ 里是均匀的，而这组坐标并不是标准正交（orthonormal）的。回到标准坐标，迭代沿着被拉长的椭圆向外盘旋，大约每 $2\pi/\theta\approx13.6$ 步转完一整圈。只有长期的几何平均 $\|\mathbf A^k\mathbf x\|^{1/k}$ 安定在 $\sqrt5$（到 $k=20$ 时达到 $2.25$）。只有当矩阵是*正规矩阵*（normal matrix）时，这个运动在标准坐标里才是刚体旋转加均匀缩放，这个性质我们在 :numref:`subsec_mdl-normal-matrices` 中定义。

直到一个实的换基，每一个实方阵都由我们现在已经揭示的三种基本行为构成，单独出现或组合出现：沿一条直线拉伸，在一个若当块内剪切，以及在一个平面里带缩放地旋转。这个分解称为*实若当形*（real Jordan form） :cite:`Horn.Johnson.2012`。

## 对称矩阵与二次型（Symmetric Matrices and Quadratic Forms）

### 谱定理（The Spectral Theorem）
:label:`subsec_mdl-spectral-theorem`

哪些矩阵保证一组实的、标准正交的特征基？对称性把我们刚刚遇到的两个障碍都排除了：它既排除复特征值，也排除特征向量的短缺。:numref:`sec_linear-algebra` 中的对称矩阵 $\mathbf S$ 展示了会发生什么。它的单位特征向量 $(1,1)/\sqrt2$ 与 $(1,-1)/\sqrt2$ 互相垂直，给出

$$
\mathbf S=\begin{pmatrix}2&1\\1&2\end{pmatrix}
=\underbrace{\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}}_{\mathbf V}
\begin{pmatrix}3&0\\0&1\end{pmatrix}
\underbrace{\frac1{\sqrt2}\begin{pmatrix}1&1\\1&-1\end{pmatrix}}_{\mathbf V^\top}.
$$

因为特征向量矩阵 $\mathbf V$ 是正交的（$\mathbf V^\top\mathbf V=\mathbf I$），它的逆就是它的转置（transpose）。谱定理保证这一点对*每一个*实对称矩阵都成立。它是本章的中心定理：正定（positive definite）性、Rayleigh 商（Rayleigh quotient），以及整个 :numref:`sec_mdl-svd-low-rank`，都依赖它。

**定理（谱定理）。** 每一个实对称矩阵 $\mathbf{A}$ 都有实特征值，以及一组由实特征向量构成的标准正交基。等价地，

$$
\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top ,
$$
:eqlabel:`eq_mdl-spectral`

其中 $\boldsymbol{\Lambda}=\operatorname{diag}(\lambda_1,\ldots,\lambda_n)$ 是实的，而 $\mathbf{V}$ 是正交的。

我们分三步证明这一点：第一，每一个特征值都是实的；第二，不同特征值的特征向量是正交的；第三，一组完整的标准正交特征基总是存在。对复向量，我们使用内积（inner product）的埃尔米特（Hermitian）形式 $\langle\mathbf x,\mathbf y\rangle=\mathbf x^*\mathbf y$，其中 $\mathbf x^*$ 是共轭转置（conjugate transpose）（它在实向量上化为普通的点积（dot product））。我们借用的唯一外部事实是，特征多项式至少有一个复根（代数基本定理），从而保证在 $\mathbb{C}$ 上至少存在一个特征对。第 (i) 与第 (ii) 部分各只需两行；真正的工作在第 (iii) 部分。

**证明，第 (i) 部分：特征值是实的。** 设 $\mathbf{A}\mathbf{v}=\lambda\mathbf{v}$ 且 $\mathbf{v}\neq\mathbf 0$，暂时允许复分量。因为 $\mathbf{A}$ 是实对称的，$\mathbf A^*=\mathbf A^\top=\mathbf A$，因此

$$
\lambda\,\mathbf{v}^*\mathbf{v}
   = \mathbf{v}^*\mathbf{A}\mathbf{v}
   = (\mathbf{A}\mathbf{v})^*\mathbf{v}
   = \bar\lambda\,\mathbf{v}^*\mathbf{v}.
$$

由于 $\mathbf{v}^*\mathbf{v}=\|\mathbf v\|^2>0$，我们可以用它去除两边，得到 $\lambda=\bar\lambda$：这个特征值必须是实的。它的特征向量于是也可以选成实的，因为它求解实的齐次方程组 $(\mathbf A-\lambda\mathbf I)\mathbf v=\mathbf 0$。$\blacksquare$

**证明，第 (ii) 部分：不同特征值的特征向量是正交的。** 设 $\mathbf{A}\mathbf{u}=\lambda\mathbf{u}$、$\mathbf{A}\mathbf{v}=\mu\mathbf{v}$ 且 $\lambda\neq\mu$，其中两个特征值和两个特征向量由第 (i) 部分都是实的。利用 $\mathbf{A}=\mathbf{A}^\top$ 把 $\mathbf{A}$ 移过内积，

$$
\lambda\langle\mathbf{u},\mathbf{v}\rangle
  = \langle\mathbf{A}\mathbf{u},\mathbf{v}\rangle
  = \langle\mathbf{u},\mathbf{A}\mathbf{v}\rangle
  = \mu\langle\mathbf{u},\mathbf{v}\rangle.
$$

因此 $(\lambda-\mu)\langle\mathbf{u},\mathbf{v}\rangle=0$。因为 $\lambda\neq\mu$，我们必须有 $\langle\mathbf{u},\mathbf{v}\rangle=0$。$\blacksquare$

**证明，第 (iii) 部分：一组标准正交特征基。** 我们对 $n$ 作归纳（induction）；对 $n=1$，结论是直接的。对 $n>1$，第 (i) 部分提供一个实特征对 $(\lambda_1,\mathbf{v}_1)$，且 $\|\mathbf{v}_1\|=1$。考虑 $(n-1)$ 维的正交补（orthogonal complement） $U=\mathbf{v}_1^{\perp}$。对称性保证 $\mathbf{A}$ 把 $U$ 映回自身：对任何 $\mathbf{x}\in U$，

$$
\langle\mathbf{A}\mathbf{x},\mathbf{v}_1\rangle
  = \langle\mathbf{x},\mathbf{A}\mathbf{v}_1\rangle
  = \lambda_1\langle\mathbf{x},\mathbf{v}_1\rangle = 0 .
$$

选取 $U$ 的一组标准正交基，并把这些向量组装成 $\mathbf Q\in\mathbb R^{n\times(n-1)}$ 的列。因为 $\mathbf A\mathbf Q$ 的每一列都落在 $U$ 里，我们可以写 $\mathbf A\mathbf Q=\mathbf Q\mathbf C$，其中 $\mathbf C=\mathbf Q^\top\mathbf A\mathbf Q$ 表示 $\mathbf A$ 限制在 $U$ 上。注意 $\mathbf C$ 是对称的，$\mathbf C^\top=\mathbf Q^\top\mathbf A^\top\mathbf Q=\mathbf C$，大小是 $(n-1)\times(n-1)$。由归纳假设，$\mathbf C=\mathbf V'\boldsymbol\Lambda'\mathbf V'^\top$，其中 $\mathbf V'$ 是正交矩阵。现在看 $\mathbf Q\mathbf V'$ 的列：它们是标准正交的，因为 $(\mathbf Q\mathbf V')^\top\mathbf Q\mathbf V'=\mathbf V'^\top\mathbf V'=\mathbf I$；它们落在 $U$ 里，因此与 $\mathbf v_1$ 正交；而且它们是 $\mathbf A$ 的特征向量，因为 $\mathbf A\mathbf Q\mathbf V'=\mathbf Q\mathbf C\mathbf V'=\mathbf Q\mathbf V'\boldsymbol\Lambda'$。把它们接到 $\mathbf v_1$ 上，就得到正交矩阵 $\mathbf V=[\mathbf v_1\;\mathbf Q\mathbf V']$，满足 $\mathbf A\mathbf V=\mathbf V\boldsymbol\Lambda$。$\blacksquare$

几何上，:eqref:`eq_mdl-spectral` 把任何一个对称线性映射拆成三个干净的作用。首先，$\mathbf V^\top$ 把标准正交的特征向量对齐到坐标轴上——一次纯粹的旋转，也许再结合一次反射（reflection）（对上面的 $\mathbf S$，$\det\mathbf V=-1$）。其次，$\boldsymbol\Lambda$ 把每一条坐标轴按它的特征值拉伸。最后，$\mathbf V$ 把轴转回去。这就证明了 :numref:`fig_mdl-la-eig-ellipse` 的左幅对 $\mathbf S$ 所说明的事情，现在对每一个对称矩阵都成立。

每一个矩阵 $\mathbf A$，无论是长方形还是方的，都产生一个对称矩阵 $\mathbf A^\top\mathbf A$。它的二次型 $\mathbf x^\top\mathbf A^\top\mathbf A\mathbf x=\|\mathbf A\mathbf x\|^2$ 永远不可能为负——这个性质我们接下来命名、检验并加以利用。

### 正定性（Positive Definiteness）
:label:`subsec_mdl-psd`

二次型 $\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 有可能变成负的吗？这单独一个问题决定损失（loss）曲面的一个临界点（critical point）是不是极小值，一个矩阵是不是合法的协方差（covariance），以及一个最小二乘（least squares）问题有没有唯一解。一个对称矩阵 $\mathbf{A}$ 是*半正定*（positive semidefinite，PSD）的，写成 $\mathbf{A}\succeq0$，如果

$$
\mathbf{x}^\top\mathbf{A}\mathbf{x} \ge 0 \quad\textrm{for all } \mathbf{x},
$$

并且是*正定*（PD）的，写成 $\mathbf{A}\succ0$，如果对每一个非零的 $\mathbf{x}$ 不等式都是严格的。例如，$\mathbf x^\top\mathbf S\mathbf x=2x_1^2+2x_1x_2+2x_2^2=x_1^2+x_2^2+(x_1+x_2)^2$ 只要 $\mathbf x\neq\mathbf 0$ 就是严格正的，因此 $\mathbf S\succ0$，而 $\left(\begin{smallmatrix}1&0\\0&-1\end{smallmatrix}\right)$ 既不是 PD 也不是 PSD，因为 $\mathbf e_2$ 给出 $-1$。手工配方在更高的维度里很快变得不切实际，但特征值对任何一个对称矩阵都干净地解决这个问题。

**命题（由特征值判定定性）。** 对对称的 $\mathbf{A}$，

$$
\mathbf{A}\succeq0 \iff \lambda_i\ge0\ \textrm{for all } i,
\qquad
\mathbf{A}\succ0 \iff \lambda_i>0\ \textrm{for all } i .
$$

**证明。** 应用谱定理，写 $\mathbf{A}=\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$，并换到特征向量坐标 $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$——这是一次保持长度的正交换基。于是

$$
\mathbf{x}^\top\mathbf{A}\mathbf{x}
  = \mathbf{x}^\top\mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top\mathbf{x}
  = \mathbf{y}^\top\boldsymbol{\Lambda}\mathbf{y}
  = \sum_{i=1}^{n}\lambda_i\,y_i^2
  = \sum_{i=1}^{n}\lambda_i\,(\mathbf{v}_i^\top\mathbf{x})^2 .
$$
:eqlabel:`eq_mdl-quadform`

在特征向量坐标里，二次型不过是一个加权的平方和，权重就是特征值。如果每一个 $\lambda_i\ge0$，这个和显然是非负的。反过来，代入 $\mathbf{x}=\mathbf{v}_j$，得到 $\mathbf y=\mathbf e_j$ 以及 $\mathbf{v}_j^\top\mathbf{A}\mathbf{v}_j=\lambda_j$，迫使 $\lambda_j\ge0$。正定的情形用严格不等式按同一个论证得出，因为只要 $\mathbf x\neq\mathbf 0$ 就有 $\mathbf y\neq\mathbf 0$。$\blacksquare$

让我们在 $\mathbf S$ 上用 $\mathbf x=\mathbf e_1$ 检验 :eqref:`eq_mdl-quadform`：特征坐标是 $\mathbf y=\mathbf V^\top\mathbf e_1=(1/\sqrt2,1/\sqrt2)$，加权和给出 $3\cdot\tfrac12+1\cdot\tfrac12=2$，与 $\mathbf e_1^\top\mathbf S\mathbf e_1=s_{11}$ 相符。三个推论说明了正定性在深度学习中的大部分出现：

* **PD 蕴含可逆。** 若 $\mathbf{A}\succ0$ 且 $\mathbf{A}\mathbf{x}=\mathbf 0$，则 $\mathbf{x}^\top\mathbf{A}\mathbf{x}=0$，这迫使 $\mathbf{x}=\mathbf 0$。
* **Gram 矩阵（Gram matrix）与协方差矩阵是 PSD。** 对任何一个矩阵 $\mathbf{X}$，$\mathbf{x}^\top\mathbf{X}^\top\mathbf{X}\mathbf{x}=\|\mathbf{X}\mathbf{x}\|^2\ge0$，因此 $\mathbf X^\top\mathbf X\succeq0$。它是严格 PD 的，当且仅当 $\mathbf{X}$ 有列满秩（full column rank）（从而 $\mathbf{X}\mathbf{x}=\mathbf 0$ 蕴含 $\mathbf{x}=\mathbf 0$）。因为中心化（centered）数据的样本协方差是一个 Gram 矩阵除以样本个数，它总是 PSD。
* **一个 PD 的海森矩阵保证严格的局部极小值。** 设 $f$ 二阶连续可微（twice continuously differentiable），且 $\nabla f(\mathbf x^*)=\mathbf 0$，而它的海森矩阵（Hessian） $\nabla^2 f(\mathbf x^*)$（二阶偏导数（partial derivative）构成的对称矩阵）是 PD 的。对任何一个小步 $\boldsymbol\delta$，二阶泰勒展开（Taylor expansion）（:numref:`subsec_mdl-second-order-taylor`）写成 $f(\mathbf x^*+\boldsymbol\delta)=f(\mathbf x^*)+\tfrac12\boldsymbol\delta^\top\nabla^2 f(\mathbf x^*)\boldsymbol\delta+o(\|\boldsymbol\delta\|^2)$。由 :eqref:`eq_mdl-quadform`，二次项至少是 $\tfrac12\lambda_{\min}\|\boldsymbol\delta\|^2>0$，因此 $\mathbf x^*$ 是一个严格局部极小值（strict local minimum）。注意这个条件是充分的而不是必要的：$f(x)=x^4$ 在 $0$ 处有一个严格极小值，尽管那里的二阶导数是 $0$。

正定性还允许一个快速的算法检验，即 *Cholesky 分解*（Cholesky factorization）：$\mathbf{A}\succ0$ 当且仅当 $\mathbf{A}=\mathbf{L}\mathbf{L}^\top$，其中 $\mathbf{L}$ 是对角元为正的下三角（lower triangular）矩阵。一个方向是直接的：这样一个 $\mathbf{L}$ 是可逆的，因此对每一个非零的 $\mathbf{x}$ 有 $\mathbf{x}^\top\mathbf{A}\mathbf{x}=\|\mathbf{L}^\top\mathbf{x}\|^2>0$。尝试一次 Cholesky 分解，是检验正定性的标准数值方法，而且它比计算全部特征值便宜得多。作为额外的收获，同一个因子 $\mathbf{L}$ 把独立的标准高斯（Gaussian）样本 $\mathbf z$ 变成协方差为 $\mathbf L\mathbf L^\top=\mathbf A$ 的样本 $\mathbf L\mathbf z$。

几何上，特征值的符号支配曲面 $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 的形状（:numref:`fig_mdl-la-psd`）：当所有特征值为正时是一只碗，沿任何一个零特征值方向平坦时是一道槽，符号混合时是一个鞍（不定（indefinite））。

![三个对角矩阵的二次型曲面 $z=\mathbf{x}^\top\mathbf{A}\mathbf{x}$，形状来自特征值的符号：所有 $\lambda_i>0$ 时是一只碗（正定），某个 $\lambda_i=0$ 时是一道槽（半正定），符号混合时是一个鞍（不定）。](../img/mdl-la-psd.svg)
:label:`fig_mdl-la-psd`

我们可以直接在特征值里看见 Gram 矩阵的秩条件。下面我们比较一个列线性无关的瘦高矩阵 $\mathbf{X}$，它的 $\mathbf X^\top\mathbf X$ 应当是 PD 的，与一个第二列是第一列两倍的矩阵，后者应当给出一个带有零特征值的 PSD 矩阵。
```{.python .input #eigendecomposition-psd-gram}
X_full = np.array([[1., 0.], [1., 1.], [0., 1.], [2., 1.]])  # rank 2
X_dep = np.array([[1., 2.], [1., 2.], [0., 0.], [2., 4.]])   # col 2 = 2*col 1
for X, name in [(X_full, 'full column rank'), (X_dep, 'dependent columns')]:
    eigvals = np.linalg.eigvalsh(X.T @ X).round(4)
    eigvals[np.abs(eigvals) < 1e-9] = 0.0  # clean up tiny round-off / -0.0
    print(f'{name}: eigenvalues of X^T X = {eigvals}')
```
在满秩（full rank）的情形里，两个特征值都是严格正的。在相关的情形里，其中一个降到零：二次型沿着 $(2,-1)$ 变为零，而这正是 $\mathbf X$ 映到零的那个方向。

### Rayleigh 商（The Rayleigh Quotient）
:label:`subsec_mdl-rayleigh`

恒等式 :eqref:`eq_mdl-quadform` 所做的不只是检验符号：它把最大和最小的特征值变成优化（optimization）问题的解。对一个对称矩阵 $\mathbf{A}$，定义 *Rayleigh 商*

$$
R(\mathbf{x}) = \frac{\mathbf{x}^\top\mathbf{A}\mathbf{x}}{\mathbf{x}^\top\mathbf{x}},
\qquad \mathbf{x}\neq\mathbf 0 .
$$

它度量单位平方长度上的二次型，并且只要 $\mathbf{x}$ 是一个特征向量，$R(\mathbf{x})$ 就等于它的特征值。本小节自始至终我们按带符号的值给特征值排序，$\lambda_1\ge\cdots\ge\lambda_n$，而不是按幅度。

**命题（Rayleigh）。** 对特征值为 $\lambda_1\ge\cdots\ge\lambda_n$ 的对称矩阵 $\mathbf{A}$，

$$
\lambda_1 = \max_{\mathbf{x}\neq\mathbf 0} R(\mathbf{x}),
\qquad
\lambda_n = \min_{\mathbf{x}\neq\mathbf 0} R(\mathbf{x}),
$$

最大值和最小值在对应的特征向量处取到。

**证明。** 重新缩放 $\mathbf{x}$ 不改变 $R(\mathbf{x})$，因此我们可以把注意力限制在单位向量上。令 $\mathbf{y}=\mathbf{V}^\top\mathbf{x}$ 保持范数（$\|\mathbf y\|=\|\mathbf x\|=1$），并把 :eqref:`eq_mdl-quadform` 变成 $R(\mathbf x)=\sum_i\lambda_i y_i^2$。这是特征值的一个加权平均，非负权重 $y_i^2$ 加起来是 $1$。每一个平均值都落在它的最小值与最大值之间，因此 $\lambda_n\le R(\mathbf x)\le\lambda_1$。把全部权重放到单独一个坐标上，在 $\mathbf x=\mathbf v_1$ 或 $\mathbf x=\mathbf v_n$ 处，就取到这两个界。$\blacksquare$

对我们贯穿使用的对称矩阵 $\mathbf S$，这告诉我们 $R(\mathbf x)$ 的范围是 $[1,3]$，沿着 $45^\circ$ 的特征向量达到峰值，沿着 $135^\circ$ 的特征向量达到最小值。每一个中间方向都按它的特征坐标的平方，把特征值 $1$ 和 $3$ 混合起来。

在子空间上取最大，也把所有中间的特征值恢复出来：*Courant–Fischer 定理*（Courant–Fischer theorem）说 $\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$，也就是在所有 $j$ 维子空间 $U$ 上所能保证的最高 Rayleigh 商（练习 :exref:`ex_mdl-eigendecomposition-computed-eigenvalue-accuracy`d 带你走完这个证明）。

极端特征值的两个应用在本书中反复出现。第一，对任何一个矩阵 $\mathbf A$，$\mathbf A^\top\mathbf A$ 的最大 Rayleigh 商是 $\max_{\mathbf x\neq\mathbf 0}\|\mathbf A\mathbf x\|^2/\|\mathbf x\|^2$，也就是 $\mathbf A$ 能够把一个向量拉伸的最大因子的平方。第二，考虑在一个凸（convex）二次函数 $f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf A\mathbf x$ 上的梯度下降，其中 $\mathbf A\succ0$，更新是 $\mathbf x\leftarrow(\mathbf I-\eta\mathbf A)\mathbf x$。由 :eqref:`eq_mdl-eig-power-expansion`，每一个特征坐标在每一步都被乘上 $1-\eta\lambda_i$，因此这次迭代从每一个起点都收敛，当且仅当对所有 $i$ 有 $|1-\eta\lambda_i|<1$——也就是 $0<\eta<2/\lambda_{\max}$。因此最大特征值给步长封顶（它就是 :numref:`sec_mdl-gradient-based-optimization` 的光滑常数（smoothness constant） $L$），而对步长 $\eta\le1/\lambda_{\max}$，最小特征值决定最慢的收缩率 $1-\eta\lambda_{\min}$。它们的比值 $\lambda_{\max}/\lambda_{\min}$ 是 $\mathbf A$ 的条件数（condition number），:numref:`subsec_mdl-condition-number` 把它推广到任意矩阵。

### 样本协方差与 Marchenko–Pastur 定律（Sample Covariance and the Marchenko--Pastur Law）
:label:`subsec_mdl-sample-covariance-mp`

当我们在高维数据里寻找结构时，我们检视样本协方差矩阵的最大特征值。然而要判断哪些特征值真正大，我们首先需要一条基线：当数据里根本没有任何结构时，特征值看起来是什么样？假设我们在 $d$ 维中抽取 $n$ 个纯噪声样本，坐标独立、均值为 $0$、方差（variance）为 $1$（因此真实协方差是 $\mathbf I$），并把它们按行叠成 $\mathbf X\in\mathbb R^{n\times d}$。样本协方差 $\mathbf C=\tfrac1n\mathbf X^\top\mathbf X$ 的特征值聚集在 $1$ 附近吗？对任何一个单位向量 $\mathbf w$，Rayleigh 商 $\mathbf w^\top\mathbf C\mathbf w$ 是数据投影（projection）到 $\mathbf w$ 上的样本方差。因此 $\mathbf C$ 的极端特征值就是沿着变化最大和最小的方向的样本方差——正是主成分分析（principal component analysis，PCA）解释为结构的那些量（:numref:`subsec_mdl-pca`）。

出人意料的是，它们并*不*聚集在 $1$ 附近。让 $d,n\to\infty$，同时把*纵横比*（aspect ratio） $c=d/n\le1$ 保持固定。那么 $\mathbf C$ 的特征值的直方图（histogram）收敛到一个确定性的密度，支撑在区间

$$
\bigl[(1-\sqrt c)^2,\ (1+\sqrt c)^2\bigr],
$$

上，这个区间称为 *Marchenko–Pastur 主体*（Marchenko–Pastur bulk） :cite:`Marchenko.Pastur.1967`，并且只要噪声有有限的四阶矩（fourth moment），极端特征值就正好收敛到它的边缘。当 $c>1$ 时，矩阵 $\mathbf C$ 的秩至多是 $n<d$，因此除了这个主体之外，至少有 $d-n$ 个特征值恒等于零。即使每一维有四个样本（$c=1/4$），纯噪声的特征值也一路铺开在 $[0.25,2.25]$ 上：沿着最响的随机方向，样本方差是真实方差的两倍多，而沿着最安静的方向只有四分之一。在 $n=4000$、$d=1000$ 时，这个渐近极限已经惊人地准确。让我们检验它。
```{.python .input #mdl-eigendecomposition-sample-covariance-and-the-marchenko-pastur-law}
n, d = 4000, 1000                       # aspect ratio c = d / n = 1/4
X = np.random.randn(n, d)               # pure noise: true covariance I
ev = np.linalg.eigvalsh(X.T @ X / n)
c = d / n
print(f'eigenvalues of C: min {ev.min():.3f}, max {ev.max():.3f}')
print(f'Marchenko-Pastur edges: {(1 - c ** 0.5) ** 2:.3f}, '
      f'{(1 + c ** 0.5) ** 2:.3f}')
```
每一次运行，最小和最大的特征值都落在所预言的边缘 $0.25$ 与 $2.25$ 的几个百分之一以内。落在这个主体内部的任何一个特征值都与纯噪声无法区分；只有明显高出上边缘的特征值，才提供真正结构的证据。练习 :exref:`ex_mdl-eigendecomposition-spiked-covariance` 探讨一个信号必须有多强，它的特征值才会逃出这个主体。

本节中我们把两件事当作已知：我们确实能算出一个矩阵的特征值，而且这些特征值在少数几步之后对它的幂的说明，和许多步之后一样好。对大矩阵，以及对远离对称的矩阵，这两个假设都不安全。:numref:`sec_mdl-spectra-in-practice` 把两件事都接过来。

## 小结

在特征向量坐标里，一个可对角化矩阵的作用是一串标量，$\mathbf A^k\mathbf x=\sum_i c_i\lambda_i^k\mathbf v_i$，这解释了马尔可夫链（Markov chain）、深层线性网络，以及二次目标上的梯度下降中的反复作用。一组完整的特征基在 $\mathbb C$ 上存在，当且仅当每一个特征值的几何重数等于它的代数重数；否则若当块引入 $k$ 的多项式因子，可能造成暂态增长，而复共轭对对应于一个不变平面里的旋转与缩放。实对称矩阵避开这两个陷阱：它们总是有实特征值，以及一组标准正交的特征基。它们的二次型变成加权的平方和，因此特征值的符号决定正定性，而极端特征值就是 Rayleigh 商的极端值。最后，纯噪声样本协方差的特征值铺开在 Marchenko–Pastur 区间上，这意味着只有高出主体上边缘的特征值才标志真正的结构。

## 练习

1. **迹、行列式与定性。** 恒等式 :eqref:`eq_mdl-det-eig` 与 :eqref:`eq_mdl-tr-eig` 通过和与积确定一个 $2\times2$ 矩阵的两个特征值。
    1. 只由迹和行列式找出 $\left(\begin{smallmatrix}4&1\\1&4\end{smallmatrix}\right)$ 的特征值，不必构造特征多项式。然后找出它的特征向量。对冲浪者的矩阵 $\mathbf P$ 做同样的事，它的迹是 $5/4$，行列式是 $1/4$。
    1. 证明一个对称的 $2\times2$ 矩阵是正定的，当且仅当它的迹和行列式都为正。迹和行列式上的哪些符号条件刻画半正定？
    1. 矩阵 $\left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$、$\left(\begin{smallmatrix}1&2\\2&1\end{smallmatrix}\right)$ 和 $\left(\begin{smallmatrix}1&1\\1&1\end{smallmatrix}\right)$ 每一个都是二次函数 $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 在其临界点 $\mathbf{0}$ 处的海森矩阵。用 (b) 对每一个 $f$ 判定原点是严格极小值、不是严格的极小值，还是鞍点。对鞍点，给出一个 $f$ 沿之下下降的方向。
    1. 证明 $\left(\begin{smallmatrix}a&b\\b&c\end{smallmatrix}\right)$ 的 Cholesky 因子 $\mathbf{L}$ 的对角元是 $\sqrt a$ 与 $\sqrt{(ac-b^2)/a}$。为什么一个对角元为正的因子存在的条件，与 (b) 的检验重合？
   :exlabel:`ex_mdl-eigendecomposition-trace-determinant`

1. **秩与零特征值。** 本节表明，一个可对角化矩阵的秩等于它的非零特征值的个数，按重数计算。
    1. 找出 $\mathbf{N}=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ 的秩和特征值。对可对角化矩阵的那个论证，哪一步对 $\mathbf{N}$ 失败？
    1. 设 $g_0$ 是一个 $n\times n$ 矩阵 $\mathbf{A}$ 的特征值 $0$ 的几何重数，当 $0$ 不是特征值时 $g_0=0$。证明对每一个方阵有 $\operatorname{rank}\mathbf{A}=n-g_0$。推出秩至少是按代数重数计算的非零特征值的个数，并且等号成立当且仅当特征值 $0$ 不是亏损的。
    1. 一个矩阵的*奇异值*（singular value）是 $\sigma_i=\sqrt{\lambda_i(\mathbf{A}^\top\mathbf{A})}$，也就是 PSD 矩阵 $\mathbf A^\top\mathbf A$ 的特征值的平方根。找出 $\mathbf{N}$ 以及 :numref:`subsec_mdl-jordan` 中若当块 $\mathbf{J}_m(0)$ 的奇异值。把非零奇异值的个数与秩、以及与非零特征值的个数比较。
   :exlabel:`ex_mdl-eigendecomposition-rank-zero-eigenvalues`

1. **中心化矩阵（centering matrix）。** 设 $\mathbf{1}\in\mathbb{R}^n$ 是全 $1$ 向量，$\mathbf{H}=\mathbf{I}-\tfrac1n\mathbf{1}\mathbf{1}^\top$。
    1. 把 $\mathbf{x}^\top(n\mathbf{I}-\mathbf{1}\mathbf{1}^\top)\mathbf{x}$ 写成差 $x_i-x_j$ 的平方和，由此证明 $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ 是半正定的。然后找出 $n\mathbf{I}-\mathbf{1}\mathbf{1}^\top$ 的全部特征值和它们的特征向量。
    1. 证明 $\mathbf{H}$ 是对称的，且 $\mathbf{H}^2=\mathbf{H}$，并由 (a) 推出它的特征值和秩。
    1. 设 $\mathbf{X}\in\mathbb{R}^{n\times d}$ 的行是 $n$ 个样本。从每一行减去样本均值，得到 $\mathbf{H}\mathbf{X}$，因此样本协方差是 $\mathbf{C}=\tfrac1n\mathbf{X}^\top\mathbf{H}\mathbf{X}$。证明 $\mathbf{C}\succeq0$ 且 $\operatorname{rank}\mathbf{C}\le n-1$。由一个 $256$ 个样本的小批量（minibatch）算出的 $512$ 维嵌入（embedding）的样本协方差，至少有多少个零特征值？这是 :numref:`subsec_mdl-sample-covariance-mp` 中 $c=d/n>1$ 的情形。它排除了在 $\mathbf{C}$ 上的哪些运算？

   *改编自 Gilbert Strang 的 [MIT 18.065 习题集](https://ocw.mit.edu/courses/18-065-matrix-methods-in-data-analysis-signal-processing-and-machine-learning-spring-2018/cd4c57b7e61b8ca9fdd3511a30aca052_MIT18_065S18PSets.pdf)，第 13 讲的习题，习题 4。*
   :exlabel:`ex_mdl-eigendecomposition-centering-matrix`

1. [code] **算出的特征值的准确率。** ● `np.linalg.eigvals` 背后的算法是向后稳定（backward stable）的：它返回 $\mathbf{A}+\mathbf{E}$ 的精确特征值，其中 $\|\mathbf{E}\|_2$ 是 $\epsilon_{\textrm{mach}}\|\mathbf{A}\|_2$ 这个量级，$\epsilon_{\textrm{mach}}\approx2.2\times10^{-16}$ 是双精度（double precision）下的值 :cite:`Golub.Van-Loan.1996`。一个小的扰动（perturbation）可以把一个亏损特征值移动 $\varepsilon$ 的一个分数次幂。
    1. 设 $\mathbf{e}_1,\ldots,\mathbf{e}_m$ 是标准基（standard basis）向量。证明 $\mathbf{J}_m(\lambda)+\varepsilon\,\mathbf{e}_m\mathbf{e}_1^\top$ 把 $\varepsilon$ 放在若当块的左下角，它的特征值是 $\lambda+\varepsilon^{1/m}\omega$，其中 $\omega$ 取遍 $m$ 次单位根（roots of unity）。
    1. 对 $m=1,\ldots,4$，用一个高斯矩阵的 QR 分解（QR decomposition）取出的正交 $\mathbf{Q}$ 构造 $\mathbf{Q}\mathbf{J}_m(2)\mathbf{Q}^\top$，并对 $20$ 次抽取记录算出的特征值 $\hat\lambda_i$ 的 $\max_i|\hat\lambda_i-2|$ 的中位数（median）。与 $\epsilon_{\textrm{mach}}^{1/m}$ 比较。对对称矩阵 $\mathbf{Q}(2\mathbf{I})\mathbf{Q}^\top$ 重复。
    1. 设 $\mathbf{A}$ 与 $\mathbf{E}$ 对称。用 :numref:`subsec_mdl-rayleigh` 的 Rayleigh 命题证明 $\lambda_{\max}(\mathbf{A}+\mathbf{E})\le\lambda_{\max}(\mathbf{A})+\|\mathbf{E}\|_2$ 以及 $\lambda_{\min}(\mathbf{A}+\mathbf{E})\ge\lambda_{\min}(\mathbf{A})-\|\mathbf{E}\|_2$。这如何解释 (b) 的对称结果？
    1. 对满足 $\lambda_1\ge\cdots\ge\lambda_n$ 的对称 $\mathbf A$，证明 Courant–Fischer 定理 $\lambda_j=\max_{\dim U=j}\ \min_{\mathbf 0\neq\mathbf x\in U}R(\mathbf x)$。为了上界，把 $U$ 与 $\operatorname{span}(\mathbf v_j,\ldots,\mathbf v_n)$ 相交，后者的维数是 $n-j+1$，因此交集至少是一条直线；为了下界，取 $U=\operatorname{span}(\mathbf v_1,\ldots,\mathbf v_j)$。推出 Weyl 不等式（Weyl's inequality） $|\lambda_j(\mathbf A+\mathbf E)-\lambda_j(\mathbf A)|\le\|\mathbf E\|_2$ 对每一个 $j$ 成立，它把 (c) 推广到全部特征值。
   :exlabel:`ex_mdl-eigendecomposition-computed-eigenvalue-accuracy`

1. [code] **主体之上的尖峰。** ● :numref:`subsec_mdl-sample-covariance-mp` 把 Marchenko–Pastur 主体当作纯噪声特征值的范围。假设数据含有一个真实的方向：这 $n$ 个样本有方差为 $1$ 的独立高斯坐标，除了第一个坐标，它的方差是 $1+\beta$。对 $n\to\infty$ 且 $c=d/n$ 固定，:citet:`Baik.Silverstein.2006` 证明 $\mathbf{C}=\tfrac1n\mathbf{X}^\top\mathbf{X}$ 的最大特征值收敛到

   $$
   \lambda_{\max}\to\begin{cases}(1+\sqrt c)^2, & \beta\le\sqrt c,\\
   (1+\beta)\left(1+c/\beta\right), & \beta>\sqrt c.\end{cases}
   $$

    1. 对 $n=2000$ 与 $d=500$，对 $\beta\in\{0,0.3,0.5,0.7,1,2\}$ 计算 $\mathbf{C}$ 的最大特征值，在五次抽取上取平均，并与预言比较。
    1. 固定 $d=500$ 与 $\beta=0.4$。用这个公式找出最大特征值离开主体的那个样本量 $n$。然后让样本个数经过 $n\in\{500,1000,2000,4000,8000\}$，并把最大特征值与主体边缘、与预言、以及与同样 $n$ 下 $\beta=0$ 的最大特征值比较。为什么在 $n=4000$ 时这个分离很难看见？
    1. 一位实践者保留特征值超出主体边缘的那些主成分。在 $c=1/4$ 时，一个方向的方差必须多大才会被保留？要检测一个方差比其余方向高出 $10\%$ 的方向，每一维需要多少个样本？
   :exlabel:`ex_mdl-eigendecomposition-spiked-covariance`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/411)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1086)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1087)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1087)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §33.3]{.kicker}

特征分解（Eigendecompositions）<br>**特征向量 · 对角化与矩阵的幂 · 亏损谱与复谱 · 谱定理 · 二次型**
:::
:::

::: {.slide title="反复作用矩阵：P⁵⁰ 落到哪里（Repeated Matrix Application: Where Does P⁵⁰ Land?）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **机器学习中被迭代的线性映射：** 深层线性网络作用 $\mathbf{W}^{50}\mathbf{x}$，二次目标上的梯度下降用 $(\mathbf{I} - \eta\mathbf{H})^k$ 更新误差，马尔可夫链迭代转移矩阵（transition matrix） $\mathbf{p}_{k+1} = \mathbf{P}\mathbf{p}_k$。
- **一个两页的随机冲浪者：** 从页面 1，以各 $1/2$ 的概率点击到页面 1 或 2；从页面 2，以 $1/4$ 的概率回到 1，或以 $3/4$ 留下：
  $$\mathbf{P} = \begin{bmatrix}1/2 & 1/4 \\ 1/2 & 3/4\end{bmatrix}$$
- **迅速安定：** 从 $\mathbf{p}_0 = (1, 0)$ 出发，迭代走过 $(0.5, 0.5)$ $\to$ $(0.375, 0.625)$ $\to$ $(0.344, 0.656)$。特征向量既解释极限，也解释确切的收敛速率。
:::

::: {.col .fig}
![](../img/mdl-la-markov-iterates.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="特征向量：矩阵只会拉伸的方向（Eigenvectors: Directions a Matrix Only Stretches）"}
[核心定义]{.kicker}

::: {.cols .vc}
::: {.col}
- **特征对方程（$\mathbf{v} \neq \mathbf{0}$）：** 一个非零向量 $\mathbf{v}$ 是 $\mathbf{A}$ 的一个*特征向量*，特征值为 $\lambda$，如果 $\mathbf{A}$ 在 $\mathbf{v}$ 上的作用是纯粹的标量乘法：
  $$\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$$
- **冲浪者矩阵的特征对：** $\mathbf{P}(1, 2) = 1\cdot(1, 2)$（平稳方向，$\lambda_1 = 1$）以及 $\mathbf{P}(1, -1) = \tfrac{1}{4}(1, -1)$（衰减的误差方向，$\lambda_2 = 1/4$）。
- **不被旋转的轴与拉伸最大的轴：** 特征向量标出*不被旋转*的方向；对对称矩阵，它们与变换后的单位圆的椭圆轴对齐，对一般矩阵则不然。
:::

::: {.col .fig}
![](../img/mdl-la-eig-ellipse.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="经由 det(A − λI) = 0 找特征值（Finding Eigenvalues via det(A − λI) = 0）"}
[特征多项式]{.kicker}

- **奇异性条件：** 把 $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$ 改写成 $(\mathbf{A} - \lambda\mathbf{I})\mathbf{v} = \mathbf{0}$，就看出一个非零特征向量 $\mathbf{v}$ 存在，当且仅当 $\mathbf{A} - \lambda\mathbf{I}$ 是奇异的：
  $$p(\lambda) = \det(\mathbf{A} - \lambda\mathbf{I}) = 0$$
- **算过的 $2 \times 2$ 冲浪者矩阵：** $\det(\mathbf{P} - \lambda\mathbf{I}) = (\tfrac{1}{2}-\lambda)(\tfrac{3}{4}-\lambda) - \tfrac{1}{8} = \lambda^2 - \tfrac{5}{4}\lambda + \tfrac{1}{4} = (\lambda - 1)(\lambda - \tfrac{1}{4})$，给出根 $\lambda_1 = 1$ 与 $\lambda_2 = 1/4$。
- **求解特征空间：** 把 $\lambda_1 = 1$ 代入 $(\mathbf{P} - \mathbf{I})\mathbf{v} = \mathbf{0}$，得到 $-\tfrac{1}{2}v_1 + \tfrac{1}{4}v_2 = 0 \implies \mathbf{v}_1 = (1, 2)$；代入 $\lambda_2 = 1/4$，得到 $\tfrac{1}{4}v_1 + \tfrac{1}{4}v_2 = 0 \implies \mathbf{v}_2 = (1, -1)$。

::: {.cols .vc}
::: {.col}
@-eigendecomposition-an-example
:::

::: {.col}
@!eigendecomposition-an-example
:::
:::
:::

::: {.slide title="库在实践中如何计算特征值（How Libraries Compute Eigenvalues in Practice）"}
[数值特征求解器]{.kicker}

::: {.cols .vc}
::: {.col}
- **永远不要直接解 $p(\lambda) = 0$：** 对 $n \ge 5$，不存在闭式的根式公式，而且多项式的根对系数的舍入灾难性地敏感。
- **迭代的正交相似（QR / Schur）：** 求解器施加 $\mathbf{A}_{k+1} = \mathbf{Q}_k^\top\mathbf{A}_k\mathbf{Q}_k$，把非对角分量驱向零，同时保持特征值。
- **三角读出：** 一旦成为上三角，$\det(\mathbf{U} - \lambda\mathbf{I}) = \prod_i (u_{ii} - \lambda)$ 就把全部特征值显示在对角线上。
:::

::: {.col .fig .big}
@fig:ch33-la-schur-qr-loop
:::
:::
:::

::: {.slide title="对角化把矩阵的幂变成标量（Diagonalization Turns Matrix Powers Into Scalars）"}
[对角化]{.kicker}

::: {.cols .vc}
::: {.col}
- **特征基分解（$\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$）：** 把 $n$ 个线性无关的特征向量叠成 $\mathbf{V}$，得到 $\mathbf{A}\mathbf{V} = \mathbf{V}\boldsymbol{\Lambda}$。
- **套叠的幂：** 内部的 $\mathbf{V}^{-1}\mathbf{V} = \mathbf{I}$ 在 $\mathbf{A}^k = \mathbf{V}\boldsymbol{\Lambda}^k\mathbf{V}^{-1}$ 中消掉，因此 $\mathbf{A}^k\mathbf{x} = \sum_{i=1}^n c_i\lambda_i^k\mathbf{v}_i$（$\mathbf{c} = \mathbf{V}^{-1}\mathbf{x}$）。
- **冲浪者的闭式：** $\mathbf{p}_k = \tfrac{1}{3}(1, 2) + \tfrac{2}{3}(\tfrac{1}{4})^k(1, -1) \to (1/3, 2/3)$，误差每一次点击除以 $4$。
:::

::: {.col .fig .big}
@fig:ch33-la-diag-powers
:::
:::
:::

::: {.slide title="验证闭式的特征展开（Verifying the Closed-Form Eigen-Expansion）"}
[代码中的对角化]{.kicker}

五十次矩阵乘法 $\mathbf{P}^{50}\mathbf{p}_0$ 与标量幂公式 $\sum_i c_i \lambda_i^{50}\mathbf{v}_i$ 在机器精度（machine precision）下相符，相继的误差在每一步都除以 $4$：

@mdl-eigendecomposition-diagonalization

::: {.d2l-note}
**一般的矩阵函数：** 完全同一个特征基做法定义矩阵的逆 $\mathbf{A}^{-1} = \mathbf{V}\boldsymbol{\Lambda}^{-1}\mathbf{V}^{-1}$（当所有 $\lambda_i \neq 0$）以及矩阵指数 $e^{\mathbf{A}t} = \mathbf{V}e^{\boldsymbol{\Lambda}t}\mathbf{V}^{-1}$，用于连续时间的微分方程 $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$。
:::
:::

::: {.slide title="相似不变量：迹与行列式（Similarity Invariants: Trace and Determinant）"}
[相似与不变量]{.kicker}

::: {.cols .vc}
::: {.col}
- **与基无关：** 相似矩阵 $\mathbf{A}' = \mathbf{B}\mathbf{A}\mathbf{B}^{-1}$ 共享完全同一个特征多项式 $\det(\mathbf{A} - \lambda\mathbf{I}) = \prod_{i=1}^n (\lambda_i - \lambda)$。
- **迹与行列式的恒等式：** $\operatorname{tr}\mathbf{A} = \sum_{i=1}^n \lambda_i$ 与 $\det\mathbf{A} = \prod_{i=1}^n \lambda_i$ 对每一个方阵都成立。
- **$2 \times 2$ 的捷径：** $p(\lambda) = \lambda^2 - (\operatorname{tr}\mathbf{A})\lambda + \det\mathbf{A} = 0$。
:::

::: {.col .fig .big}
@fig:ch33-la-similarity-invariants
:::
:::
:::

::: {.slide title="不同的特征值保证线性无关（Distinct Eigenvalues Guarantee Independence）"}
[重数与可对角化性]{.kicker}

::: {.cols .vc}
::: {.col}
- **不同的特征值 $\implies$ 线性无关的特征向量：** 用 $\mathbf{A} - \lambda_m\mathbf{I}$ 做的最小相关证明表明，$n$ 个不同的特征值总是把 $\mathbf{A}$ 对角化。
- **重数的界（$1 \le g(\lambda) \le a(\lambda)$）：** 几何重数 $g(\lambda) = \dim\ker(\mathbf{A} - \lambda\mathbf{I})$ 从不超过根的重数 $a(\lambda)$。
- **可对角化判据：** $\mathbf{A}$ 在 $\mathbb{C}$ 上可对角化，当且仅当对每一个特征值 $\lambda$ 有 $g(\lambda) = a(\lambda)$。
:::

::: {.col .fig .big}
@fig:ch33-la-multiplicity-gap
:::
:::
:::

::: {.slide title="亏损矩阵：剪切没有特征基（Defective Matrices: The Shear Lacks an Eigenbasis）"}
[对角化何时失败]{.kicker}

::: {.cols .vc}
::: {.col}
- **重根（$\lambda = 1$ 两次）：** 对水平剪切 $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$，$\det(\mathbf{T} - \lambda\mathbf{I}) = (1 - \lambda)^2 = 0$，因此代数重数是 $a(1) = 2$。
- **单独一个特征方向（$g(1) = 1$）：** 求解 $(\mathbf{T} - \mathbf{I})\mathbf{v} = \left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)\mathbf{v} = \mathbf{0}$ 迫使 $v_2 = 0$，只留下水平轴 $\operatorname{span}\{(1, 0)\}$。
- **幂之下的线性漂移：** 因为 $g(1) < a(1)$，$\mathbf{T}$ 是*亏损*的；它的幂 $\mathbf{T}^k = \left(\begin{smallmatrix}1&k\\0&1\end{smallmatrix}\right)$ 即使 $\lambda = 1$ 也按 $k$ 线性增长。
:::

::: {.col .fig}
![](../img/mdl-la-defective-shear.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="若当块把 λᵏ 乘上 k 的一个多项式（Jordan Blocks Multiply λᵏ by a Polynomial in k）"}
[若当形]{.kicker}

::: {.cols .vc}
::: {.col}
- **若当块（$\mathbf{J}_m(\lambda) = \lambda\mathbf{I} + \mathbf{N}$）：** 幂零移位 $\mathbf{N}^m = \mathbf{0}$ 给出 $\mathbf{J}_2(\lambda)^k = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}$。
- **暂态放大：** 在 $\lambda = 0.99$ 处，$k(0.99)^{k-1}$ 在 $k = 100$ 时爬到 $37.0$，然后衰减。
:::

::: {.col .fig}
@fig:ch33-la-jordan-transient
:::
:::
:::

::: {.slide title="若当块把 λᵏ 乘上 k 的一个多项式（续）（Jordan Blocks Multiply λᵏ by a Polynomial in k (cont.)）"}
[若当形]{.kicker}

@mdl-eigendecomposition-jordan-power
:::

::: {.slide title="复特征值编码旋转加缩放（Complex Eigenvalues Encode Rotation Plus Scaling）"}
[实矩阵中的复谱]{.kicker}

::: {.cols .vc}
::: {.col}
- **实的不变平面：** 把 $\mathbf{A}(\mathbf{u} + i\mathbf{v}) = (a + ib)(\mathbf{u} + i\mathbf{v})$ 分成实部与虚部，在基 $\mathbf{B} = [\mathbf{v}\;\;\mathbf{u}]$ 里给出 $\mathbf{B}^{-1}\mathbf{A}\mathbf{B} = r\mathbf{R}_\theta$。
- **模与角度：** 按 $r = \sqrt{a^2 + b^2}$ 缩放，并按 $\theta = \arg(a + ib)$ 旋转。
- **贯穿矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$：** $\lambda = 2 \pm i = \sqrt{5}\,e^{\pm i\,26.6^\circ}$。
:::

::: {.col .fig .big}
@fig:ch33-la-complex-rotation-block
:::
:::
:::

::: {.slide title="贯穿矩阵 A 的椭圆螺线（Elliptical Spirals of the Running Matrix A）"}
[代码中的复谱]{.kicker}

取出复特征向量的实部与虚部，把 $\mathbf{A}$ 变成确切的块 $\left(\begin{smallmatrix}2&-1\\1&2\end{smallmatrix}\right)$，而标准坐标显示出不均匀的逐步范数比值：

@-mdl-eigendecomposition-complex-eigenvalues-are-rotations-1
:::

::: {.slide title="贯穿矩阵 A 的椭圆螺线（续）（Elliptical Spirals of the Running Matrix A (cont.)）"}
[代码中的复谱]{.kicker}

@!mdl-eigendecomposition-complex-eigenvalues-are-rotations-1

::: {.d2l-note}
**为什么逐步比值在 $1.4$ 与 $3.5$ 之间摆动：** 旋转–缩放只在非正交的基 $(\mathbf{v}, \mathbf{u})$ 里是均匀的；在标准坐标里，迭代沿着倾斜的椭圆盘旋，其几何平均增长率安定到 $\sqrt{5} \approx 2.236$。
:::
:::

::: {.slide title="实方阵的三种基本行为（Three Elementary Behaviors of Real Square Matrices）"}
[实若当形的综合]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 不同的实特征值：** 沿实轴的纯粹指数缩放 $\lambda_i^k$（冲浪者 $\mathbf{P}$，对称的 $\mathbf{S}$）。
- **2. 亏损的若当块：** 多项式乘指数的 $k\lambda^{k-1}$ 漂移或暂态增长（剪切 $\mathbf{T}$，$\mathbf{J}_2(0.99)$）。
- **3. 复共轭对：** 在一个不变的二维平面里的旋转–缩放 $r^k\mathbf{R}_{k\theta}$（贯穿矩阵 $\mathbf{A}$）。
:::

::: {.col .fig .big}
@fig:ch33-la-real-jordan-cases
:::
:::
:::

::: {.slide title="实对称矩阵的谱定理（The Spectral Theorem for Real Symmetric Matrices）"}
[对称矩阵]{.kicker}

::: {.cols .vc}
::: {.col}
- **谱定理（$\mathbf{A} = \mathbf{A}^\top \implies \mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$）：** 实特征值 $\boldsymbol{\Lambda}$，以及标准正交的特征向量 $\mathbf{V}^\top\mathbf{V} = \mathbf{I}$。
- **第 (i) 部分，实的 $\lambda$：** $\lambda\|\mathbf{v}\|^2 = \mathbf{v}^*\mathbf{A}\mathbf{v} = \bar{\lambda}\|\mathbf{v}\|^2 \implies \lambda \in \mathbb{R}$。
- **第 (ii) 部分，正交的 $\mathbf{v}_i$：** $(\lambda - \mu)\mathbf{u}^\top\mathbf{v} = 0 \implies$ 当 $\lambda \neq \mu$ 时 $\mathbf{u} \perp \mathbf{v}$。
:::

::: {.col .fig .big}
@fig:ch33-la-spectral-theorem-proof
:::
:::
:::

::: {.slide title="谱定理的归纳证明与几何（Inductive Proof & Geometry of the Spectral Theorem）"}
[对称矩阵]{.kicker}

- **证明第 (iii) 部分——在正交补上归纳：** 给定 $\mathbf{A}$ 的一个单位特征向量 $\mathbf{v}_1$，对称性保持 $(n-1)$ 维子空间 $U = \mathbf{v}_1^\perp$ 不变，因为 $\mathbf{x} \perp \mathbf{v}_1 \implies (\mathbf{A}\mathbf{x})^\top\mathbf{v}_1 = \mathbf{x}^\top(\mathbf{A}\mathbf{v}_1) = \lambda_1(\mathbf{x}^\top\mathbf{v}_1) = 0$。
- **限制到 $U$：** 选取 $U$ 的一组标准正交基 $\mathbf{Q} \in \mathbb{R}^{n \times (n-1)}$，产生一个更小的 $(n-1) \times (n-1)$ 对称矩阵 $\mathbf{C} = \mathbf{Q}^\top\mathbf{A}\mathbf{Q}$，它的标准正交特征基补全 $\mathbf{V} = [\mathbf{v}_1\;\;\mathbf{Q}\mathbf{V}']$。
- **旋转–缩放–旋转的几何：** 因为 $\mathbf{V}^{-1} = \mathbf{V}^\top$，施加一个对称矩阵 $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$，不过是把标准正交的特征轴旋转到标准轴上（$\mathbf{V}^\top$），把每一条轴按 $\lambda_i$ 拉伸（$\boldsymbol{\Lambda}$），再转回去（$\mathbf{V}$）。
- **算过的对称矩阵 $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$：** 单位特征向量 $(1, 1)/\sqrt{2}$（$\lambda_1 = 3$）与 $(1, -1)/\sqrt{2}$（$\lambda_2 = 1$）互相正交，直接与输出椭圆的半轴对齐。
:::

::: {.slide title="二次型与正定性（Quadratic Forms and Positive Definiteness）"}
[二次型]{.kicker}

::: {.cols .vc}
::: {.col}
- **特征坐标里的平方和：** 代入 $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ 与 $\mathbf{y} = \mathbf{V}^\top\mathbf{x}$，就把任何一个对称二次型拆开：
  $$\mathbf{x}^\top\mathbf{A}\mathbf{x} = \mathbf{y}^\top\boldsymbol{\Lambda}\mathbf{y} = \sum_{i=1}^n \lambda_i\,y_i^2 = \sum_{i=1}^n \lambda_i (\mathbf{v}_i^\top\mathbf{x})^2$$
- **由特征值的符号判定定性：**
  - *正定*（$\mathbf{A} \succ 0$，碗）：对所有 $\mathbf{x} \neq \mathbf{0}$ 有 $\mathbf{x}^\top\mathbf{A}\mathbf{x} > 0 \iff$ 所有 $\lambda_i > 0$。
  - *半正定*（$\mathbf{A} \succeq 0$，槽）：对所有 $\mathbf{x}$ 有 $\mathbf{x}^\top\mathbf{A}\mathbf{x} \ge 0 \iff$ 所有 $\lambda_i \ge 0$。
  - *不定*（鞍）：符号混合的特征值 $\lambda_i$。
:::

::: {.col .fig}
![](../img/mdl-la-psd.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Gram 矩阵、海森矩阵与 Cholesky 检验（Gram Matrices, Hessians, and Cholesky Testing）"}
[机器学习中的正定性]{.kicker}

- **PD 与 PSD 矩阵在深度学习中出现在哪里：**
  - *Gram 与协方差矩阵：* 对任何一个 $\mathbf{X}$，$\mathbf{x}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{x} = \|\mathbf{X}\mathbf{x}\|^2 \ge 0$，因此 $\mathbf{X}^\top\mathbf{X} \succeq 0$，并且 $\mathbf{X}^\top\mathbf{X} \succ 0 \iff \mathbf{X}$ 有列满秩。
  - *严格局部极小值：* 在临界点 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ 处，一个 PD 的海森矩阵 $\nabla^2 f(\mathbf{x}^\star) \succ 0$ 把二阶泰勒项从下方界为 $\tfrac{1}{2}\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$。
  - *Cholesky 分解（$\mathbf{A} = \mathbf{L}\mathbf{L}^\top$）：* 检验是否存在对角元为正的下三角 Cholesky 因子 $\mathbf{L}$，是对 $\mathbf{A} \succ 0$ 最快的数值检查，并生成相关的高斯 $\mathbf{L}\mathbf{z} \sim \mathcal{N}(\mathbf{0}, \mathbf{A})$。

@eigendecomposition-psd-gram
:::

::: {.slide title="Rayleigh 商给出二次拉伸的界（The Rayleigh Quotient Bounds Quadratic Stretch）"}
[变分刻画]{.kicker}

::: {.cols .vc}
::: {.col}
- **特征值的凸平均：** 对单位 $\mathbf{x}$（$\mathbf{y} = \mathbf{V}^\top\mathbf{x}$），$R(\mathbf{x}) = \frac{\mathbf{x}^\top\mathbf{A}\mathbf{x}}{\mathbf{x}^\top\mathbf{x}} = \sum_{i=1}^n \lambda_i y_i^2 \in [\lambda_{\min}, \lambda_{\max}]$。
- **最大拉伸：** 在 $\mathbf{A}^\top\mathbf{A}$ 上，$\max_{\|\mathbf{x}\|=1}\|\mathbf{A}\mathbf{x}\|^2 = \lambda_{\max}(\mathbf{A}^\top\mathbf{A}) = \|\mathbf{A}\|_2^2$。
- **梯度下降的限制：** 在 $\tfrac{1}{2}\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 上，$|1 - \eta\lambda_i| < 1$ 要求 $0 < \eta < 2/\lambda_{\max}$。
:::

::: {.col .fig .big}
@fig:ch33-la-rayleigh-quotient
:::
:::
:::

::: {.slide title="样本协方差的噪声：Marchenko–Pastur 定律（Sample Covariance Noise: Marchenko–Pastur Law）"}
[高维统计]{.kicker}

::: {.cols .vc}
::: {.col}
- **Marchenko–Pastur 主体：** 对 $\mathbb{R}^d$ 中的 $n$ 个纯噪声样本（$c = d/n$），$\mathbf{C} = \tfrac{1}{n}\mathbf{X}^\top\mathbf{X}$ 的特征值铺开在 $[(1 - \sqrt{c})^2, (1 + \sqrt{c})^2]$ 上（$c = 1/4$ 时为 $[0.25, 2.25]$）。
- **信号检测：** 只有逃到 $(1 + \sqrt{c})^2$ 之上的特征值才反映真正的数据结构。

@mdl-eigendecomposition-sample-covariance-and-the-marchenko-pastur-law
:::

::: {.col .fig}
@fig:ch33-la-marchenko-pastur
:::
:::
:::

::: {.slide title="概念检查：特征值、幂与定性（Concept Check: Eigenvalues, Powers & Definiteness）"}
[概念检查]{.kicker}

1. **由迹与行列式求特征值：** 一个 $2 \times 2$ 矩阵有 $\operatorname{tr}\mathbf{A} = 8$ 与 $\det\mathbf{A} = 15$。它的特征值是什么？
2. **检验正定性的两种方法：** 不计算 $p(\lambda)$ 的根，给出两个独立的证明，说明 $\mathbf{S} = \left(\begin{smallmatrix}2&1\\1&2\end{smallmatrix}\right)$ 是严格正定的。
3. **当 $d > n$ 时的秩亏：** 如果你由一个 $n = 256$ 的中心化嵌入小批量计算一个 $512 \times 512$ 的样本协方差矩阵 $\mathbf{C}$，$\mathbf{C}$ 至少必须有多少个零特征值？

::: {.d2l-note .fragment .fade-up}
**答案：**
**1.** $\lambda^2 - 8\lambda + 15 = (\lambda - 3)(\lambda - 5) = 0$ 的根，因此 $\lambda_1 = 5$，$\lambda_2 = 3$。
**2.** (i) $\operatorname{tr}\mathbf{S} = 4 > 0$ 且 $\det\mathbf{S} = 3 > 0$，因此两个实特征值都为正；(ii) 配方给出，对所有 $\mathbf{x} \neq \mathbf{0}$ 有 $\mathbf{x}^\top\mathbf{S}\mathbf{x} = x_1^2 + x_2^2 + (x_1 + x_2)^2 > 0$。
**3.** 把 $256$ 行中心化之后，秩至多是 $n - 1 = 255$，因此 $\mathbf{C}$ 至少有 $512 - 255 = 257$ 个零特征值，并且没有正则化（regularization）就不能求逆。
:::
:::

::: {.slide title="小结：特征分解（Summary: Eigendecompositions）"}
[要点]{.kicker}

| 概念 | 数学形式 | 关键性质 / 深度学习中的角色 |
| :--- | :--- | :--- |
| **特征对与多项式** | $\mathbf{A}\mathbf{v} = \lambda\mathbf{v}$， $\det(\mathbf{A} - \lambda\mathbf{I}) = 0$ | 被 $\lambda$ 缩放的不变方向；$\operatorname{tr}\mathbf{A} = \sum_i \lambda_i$ 且 $\det\mathbf{A} = \prod_i \lambda_i$ |
| **对角化与幂** | $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$， $\mathbf{A}^k\mathbf{x} = \sum_i c_i \lambda_i^k \mathbf{v}_i$ | 存在当且仅当对所有 $\lambda$ 有 $g(\lambda) = a(\lambda)$；把 $k$ 步动力学拆成标量的幂 |
| **亏损与复的情形** | $\mathbf{J}_2(\lambda)^k = \lambda^k\mathbf{I} + k\lambda^{k-1}\mathbf{N}$， $\lambda = r e^{\pm i\theta}$ | 缺失的特征向量造成 $k\lambda^{k-1}$ 的暂态增长；复共轭对旋转并缩放一个二维平面 |
| **谱定理** | $\mathbf{A} = \mathbf{A}^\top \implies \mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^\top$ | 每一个实对称矩阵都有实特征值，以及一组标准正交特征基（$\mathbf{V}^{-1} = \mathbf{V}^\top$） |
| **二次型与 Rayleigh** | $\mathbf{x}^\top\mathbf{A}\mathbf{x} = \sum_i \lambda_i y_i^2$， $R(\mathbf{x}) \in [\lambda_{\min}, \lambda_{\max}]$ | $\mathbf{A} \succ 0 \iff$ 所有 $\lambda_i > 0$；把梯度下降的步长封顶在 $\eta < 2/\lambda_{\max}$ |
| **Marchenko–Pastur 主体** | $\lambda(\tfrac{1}{n}\mathbf{X}^\top\mathbf{X}) \in [(1-\sqrt{c})^2, (1+\sqrt{c})^2]$ | 纯噪声的样本特征值随 $c = d/n$ 铺开；只有高出 $(1+\sqrt{c})^2$ 的尖峰才是信号 |
:::
