# 矩阵作为线性映射（Matrices as Linear Maps）
:label:`sec_mdl-linear-maps`

在 :numref:`sec_mdl-geometry-linear-algebraic-ops` 中，我们一行一行地阅读矩阵–向量积 $\mathbf{A}\mathbf{x}$：第 $i$ 个分量（entry）是第 $i$ 行与 $\mathbf{x}$ 的点积（dot product），也就是一次超平面（hyperplane）检验。这种行的看法告诉我们，一个矩阵（matrix）对一个输入向量（vector）算出什么，却掩盖了这个矩阵一下子对整个输入空间做了什么。特别是，它并不告诉我们这个映射是保留信息还是把它丢掉，以及它的效果究竟能否被撤销。

这个问题一出现，就是因为神经网络（neural network）的一层（layer）比它的输入更窄。一个全连接层（fully connected layer）把 Fashion-MNIST 图像的 $784$ 个像素映射到 $256$ 个隐藏特征（feature），它是一个 $256 \times 784$ 矩阵。因为它的输出所含的数比输入少，它必须塌缩空间：按我们片刻后要精确做出的计数，至少有 $784 - 256 = 528$ 个线性无关（linearly independent）的输入方向被送到零，因此不同的图像可以产生相同的特征，哪怕任何非线性（nonlinearity）还没看见它们。

即便一个方阵（square matrix）也会丢失信息。考虑本章的贯穿矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\ -1 & 3\end{smallmatrix}\right)$。它把 $(2, -1)$ 送到 $(0, -5)$，而且存在另一个矩阵把 $(0, -5)$ 正好送回 $(2, -1)$。事实上，第二个矩阵在每一个输入上都撤销 $\mathbf{A}$，因此 $\mathbf{A}$ 什么也不丢失。与此对照，$\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\ 4 & 2\end{smallmatrix}\right)$ 把 $(1, 1)$ 和 $(0, 3)$ 都送到 $(3, 6)$。只给定输出 $(3, 6)$，我们无法分辨是哪个输入产生了它，因此没有任何矩阵能够把 $\mathbf{B}$ 反过来。

一个线性映射（linear map）能否被撤销，决定了一层是否丢掉信息，一个线性方程组（linear system）是否有唯一解，以及一个概率密度（probability density）在变量替换（change of variables）下如何重缩放（:numref:`subsec_mdl-change-of-variables`）。为了干净地回答这个问题，我们从行转到列。一个矩阵的第 $j$ 列，就是它把第 $j$ 条坐标轴送到的地方，而仅仅这些像就确定了整个映射。数一数有多少列线性无关，就告诉我们有多少输入维数（dimension）在这个映射下幸存；而度量变换后的单位立方体的带符号体积（signed volume），则给出单独一个数，用来检测是否有任何一维丢失了。我们先在二维中发展这两个想法，那里每一条陈述都是一幅图，然后再把它们推广到 $n$ 维。

有三个结果组织着本节：幸存的维与塌缩的维之间的平衡，一个方阵拥有逆（inverse）的精确条件，以及两个映射复合（composition）时体积缩放如何表现的规则。行列式（determinant）的一般 $n$ 维构造（:numref:`subsec_mdl-determinant-general`）是技术性最强的部分，初读时可以略过。

```{.python .input #mdl-linear-maps-matrices-as-linear-maps}
#@tab mxnet
import numpy as np
```

```{.python .input #mdl-linear-maps-matrices-as-linear-maps}
#@tab pytorch
import numpy as np
```

```{.python .input #mdl-linear-maps-matrices-as-linear-maps}
#@tab tensorflow
import numpy as np
```

```{.python .input #mdl-linear-maps-matrices-as-linear-maps}
#@tab jax
import numpy as np
```

## 线性映射（Linear Maps）

### 列作为坐标轴的像（Columns as Images of the Axes）
:label:`subsec_mdl-column-view`

一个矩阵作用在无穷多个输入向量上，它却被存成一张有限的数表。仅仅四个数，如何能确定平面上每一个向量的输出？取一个分量为 $p, q, r, s$ 的 $2 \times 2$ 矩阵 $\mathbf{A}$，把它作用到 $\mathbf{x} = (x, y)$ 上。把乘 $x$ 的项和乘 $y$ 的项分别收集起来，得到

$$
\mathbf{A}\mathbf{x} = \begin{bmatrix}p & q \\ r & s\end{bmatrix}\begin{bmatrix}x \\ y\end{bmatrix}
 = \begin{bmatrix}px+qy\\ rx+sy\end{bmatrix}
 = x\begin{bmatrix}p \\ r\end{bmatrix} + y\begin{bmatrix}q \\s\end{bmatrix}
 = x\,\mathbf{A}\mathbf{e}_1 + y\,\mathbf{A}\mathbf{e}_2.
$$

因此 $\mathbf{A}\mathbf{x}$ 不过是 $\mathbf{A}$ 的两列的一个加权和（weighted sum），权重就是 $\mathbf{x}$ 的坐标。因为 $\mathbf{A}\mathbf{e}_1 = (p, r)$ 且 $\mathbf{A}\mathbf{e}_2 = (q, s)$，这两列就是标准基（standard basis）向量 $\mathbf{e}_1 = (1, 0)$ 与 $\mathbf{e}_2 = (0, 1)$ 的像。一旦我们知道这两条轴落到哪里，平面上每一个其他向量的像就完全确定了。

对我们的贯穿矩阵（$p = 1$，$q = 2$，$r = -1$，$s = 3$），两条轴去到 $\mathbf{A}\mathbf{e}_1 = (1, -1)$ 与 $\mathbf{A}\mathbf{e}_2 = (2, 3)$。因为输入 $\mathbf{v} = (2, -1)$ 是 $2\mathbf{e}_1 - \mathbf{e}_2$，它的像就是这两列的同一个组合：

$$
\mathbf{A}\mathbf{v} = 2\,(1, -1) - (2, 3) = (0, -5).
$$

按行检验确认了这个结果：$(1, 2)\cdot(2, -1) = 0$，$(-1, 3)\cdot(2, -1) = -5$。两种看法算出同一个乘积，但列的看法让我们一下子看见 $\mathbf{A}$ 对整个平面做了什么。:numref:`fig_mdl-la-linear-map` 画出了这个几何：由 $\mathbf{e}_1$ 与 $\mathbf{e}_2$ 张成（span）的单位正方形被带到由两列张成的平行四边形上，网格点 $\mathbf{v}$ 落到变换后网格上对应的点 $\mathbf{A}\mathbf{v}$。

![贯穿矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1 & 2\\ -1 & 3\end{smallmatrix}\right)$ 作用在平面上。(a) 输入网格、涂了阴影的单位正方形、基向量，以及输入 $\mathbf{v} = (2, -1)$。(b) 它的像：$\mathbf{e}_1$ 去到 $(1, -1)$，$\mathbf{e}_2$ 去到 $(2, 3)$，$\mathbf{v}$ 去到 $(0, -5)$。直线仍是直线，原点（origin）保持不动，等间距的点仍等间距。涂了阴影的正方形映成涂了阴影的平行四边形，其面积通向行列式。幅 (b) 按 (a) 的三分之一比例绘制。](../img/mdl-la-linear-map.svg)
:label:`fig_mdl-la-linear-map`

同一幅列的图景在任意维度中都成立。一个 $m \times n$ 矩阵把 $\mathbb{R}^n$ 中的向量映到 $\mathbb{R}^m$ 中的向量，并且它是*线性*的：

$$
\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\,\mathbf{A}\mathbf{x} + \beta\,\mathbf{A}\mathbf{y}
\quad \textrm{for all } \mathbf{x}, \mathbf{y} \in \mathbb{R}^n \textrm{ and } \alpha, \beta \in \mathbb{R}.
$$

用话说，一个加权和的像，就是这些像的同一个加权和。把任意输入写成 $\mathbf{x} = \sum_j x_j \mathbf{e}_j$，就得到 $\mathbf{A}\mathbf{x} = \sum_j x_j\,\mathbf{A}\mathbf{e}_j$，其中乘上 $\mathbf{e}_j$ 就挑出第 $j$ 列。反过来，每一个满足这条线性规则的映射 $f : \mathbb{R}^n \to \mathbb{R}^m$，都可以写成一个矩阵，它的第 $j$ 列是 $f(\mathbf{e}_j)$，因为 $f(\mathbf{x}) = f(\sum_j x_j\mathbf{e}_j) = \sum_j x_j f(\mathbf{e}_j)$。因此，从 $\mathbb{R}^n$ 到 $\mathbb{R}^m$ 的线性映射，与 $m \times n$ 矩阵，是描述同一个对象的两种方式。

线性也是 :numref:`fig_mdl-la-linear-map` 中的网格看起来仍像网格的原因。每一条直线 $\mathbf{p} + t\mathbf{u}$ 都映到 $\mathbf{A}\mathbf{p} + t\,\mathbf{A}\mathbf{u}$，这仍是一条直线（如果 $\mathbf{A}\mathbf{u} = \mathbf{0}$，就缩成单独一个点），而原点从不移动：$\mathbf{A}\mathbf{0} = \mathbf{0}$。

这里没有任何东西要求矩阵是方的。一个 $2 \times 3$ 矩阵把 $\mathbb{R}^3$ 映进它的三列在 $\mathbb{R}^2$ 中的张成，只要至少有两列线性无关，就填满整个输出平面。反过来，一个 $3 \times 2$ 矩阵把平面映进 $\mathbb{R}^3$，它的输出构成一张过原点的平面、一条直线，或单独一个原点，取决于它的两列。神经网络中的每一个全连接层都是这种矩形映射，后面跟着一次偏置（bias）平移（translation）和一次非线性。

为了建立视觉直觉，:numref:`fig_mdl-la-map-gallery` 通过六个 $2 \times 2$ 矩阵对单位正方形的作用来展示它们。一次 $90^\circ$ 的逆时针旋转把 $\mathbf{e}_1$ 送到 $\mathbf{e}_2$，把 $\mathbf{e}_2$ 送到 $-\mathbf{e}_1$，因此它的列是 $(0, 1)$ 与 $(-1, 0)$。一次水平剪切（shear）让 $\mathbf{e}_1$ 不动，并把 $\mathbf{e}_2$ 倾斜到 $(1, 1)$，使每一条水平线按其高度成比例地向侧面滑动。最后两幅在性质上不同：它们丢掉一维，把整个正方形，连同整个平面，压平到单独一条直线上。

![一个 $2 \times 2$ 矩阵变换单位正方形（虚线）的六种方式。每一幅中，箭头表示列，它们是 $\mathbf{e}_1$（蓝色）与 $\mathbf{e}_2$（橙色）的像，涂了阴影的区域是正方形的像。幅 (e) 与 (f) 把平面塌缩到一条直线上；在 (f) 中两列都是 $(1, 1)$。](../img/mdl-la-map-gallery.svg)
:label:`fig_mdl-la-map-gallery`

有一种熟悉的运算在这组图里明显缺席：平移 $\mathbf{x} \mapsto \mathbf{x} + \mathbf{c}$，其中 $\mathbf{c} \neq \mathbf{0}$。因为它移动原点，所以它不是线性的。因此神经网络中的仿射层（affine layer） $\mathbf{W}\mathbf{x} + \mathbf{b}$ 是一个线性映射再跟着一次平移。

### 复合（Composition）
:label:`subsec_mdl-composition`

两个线性层前后相接，中间没有非线性，就会塌缩成单独一个线性映射。哪一个矩阵表示这个合并后的映射？让我们在 :numref:`fig_mdl-la-map-gallery` 的两个具体映射上检验这一点：$90^\circ$ 旋转 $\mathbf{R}_{90}$，以及剪切 $\mathbf{T}$（这个名字来自它如何倾斜竖直轴），

$$
\mathbf{R}_{90} = \begin{bmatrix}0 & -1\\ 1 & 0\end{bmatrix},
\qquad
\mathbf{T} = \begin{bmatrix}1 & 1\\ 0 & 1\end{bmatrix}.
$$

这两个矩阵会在全章反复出现。让我们追踪标准基向量在每种顺序下去到哪里。如果先剪切，$\mathbf{e}_1$ 留在 $(1, 0)$，旋转把它送到 $(0, 1)$；与此同时 $\mathbf{e}_2$ 剪切到 $(1, 1)$，再旋转到 $(-1, 1)$。因此「先剪切，再旋转」的列是 $(0, 1)$ 与 $(-1, 1)$。在相反的顺序下，旋转把 $\mathbf{e}_1$ 送到 $(0, 1)$，剪切再把它移到 $(1, 1)$，并把 $\mathbf{e}_2$ 送到 $(-1, 0)$，剪切让它保持不变。因此两个复合是

$$
\textrm{shear, then rotate: }\begin{bmatrix}0 & -1\\ 1 & 1\end{bmatrix},
\qquad
\textrm{rotate, then shear: }\begin{bmatrix}1 & -1\\ 1 & 0\end{bmatrix}.
$$

它们不是同一个映射，:numref:`fig_mdl-la-composition` 把这一点说清楚了。

![复合的顺序有关系。(a) 先施加剪切 $\mathbf{T}$（虚线轮廓），再施加旋转 $\mathbf{R}_{90}$，得到 $\mathbf{R}_{90}\mathbf{T}$。(b) 先施加旋转（虚线轮廓），再施加剪切，得到 $\mathbf{T}\mathbf{R}_{90}$。标签标出 $\mathbf{e}_1$（蓝色）与 $\mathbf{e}_2$（橙色）的最终的像。矩阵乘积始终从右向左读。](../img/mdl-la-composition.svg)
:label:`fig_mdl-la-composition`

矩阵乘法（matrix multiplication）就是计算这种复合的代数规则。对任意两个维度相配的矩阵 $\mathbf{A}$ 与 $\mathbf{B}$，先把 $\mathbf{B}$ 作用到 $\mathbf{v}$ 上，再把 $\mathbf{A}$ 作用到结果上，并查看第 $i$ 个分量：

$$
\bigl(\mathbf{A}(\mathbf{B}\mathbf{v})\bigr)_i
 = \sum_j a_{ij} (\mathbf{B}\mathbf{v})_j
 = \sum_j \sum_k a_{ij} b_{jk} v_k
 = \sum_k \Bigl(\sum_j a_{ij} b_{jk}\Bigr) v_k
 = \bigl((\mathbf{A}\mathbf{B})\mathbf{v}\bigr)_i.
$$
:eqlabel:`eq_mdl-composition`

按顺序施加这两个映射，与施加单独一个矩阵 $\mathbf{A}\mathbf{B}$ 完全相同，后者的第 $(i, k)$ 个分量是 $\mathbf{A}$ 的第 $i$ 行与 $\mathbf{B}$ 的第 $k$ 列的点积。注意这个顺序：乘积 $\mathbf{A}\mathbf{B}$ 的意思是「先施加 $\mathbf{B}$，再施加 $\mathbf{A}$」，从右向左读，正如函数复合 $f(g(x))$。在 :eqref:`eq_mdl-composition` 中令 $\mathbf{v} = \mathbf{e}_j$，还给出一条有用的列规则：$\mathbf{A}\mathbf{B}$ 的第 $j$ 列是 $\mathbf{A}\mathbf{b}_j$，也就是 $\mathbf{B}$ 的第 $j$ 列在 $\mathbf{A}$ 下的像。我们研究行列式时会依靠这个事实。

把乘法看成复合，就解释了它那看似古怪的定义。行乘列的公式不是一条任意的约定；它不过是复合两个线性映射所产生的东西。这也使代数性质变得直接。矩阵乘法是结合（associative）的，$(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$，因为函数复合是结合的：两边都是先施加 $\mathbf{C}$，再施加 $\mathbf{B}$，再施加 $\mathbf{A}$。而它一般不可交换（commutative），因为把两个几何运算按相反的顺序执行，通常得到不同的结果。在 NumPy 中，矩阵乘法使用 `@` 算符。让我们检验它复现了旋转与剪切的两个复合（下面存为 `R90` 与 `S`）。

```{.python .input #mdl-linear-maps-composition}
R90 = np.array([[0.0, -1.0], [1.0, 0.0]])  # rotation by 90 degrees
S = np.array([[1.0, 1.0], [0.0, 1.0]])     # shear
print(R90 @ S)
print(S @ R90)
```

当然，有些矩阵对确实交换（commute）。平面上的两个旋转彼此交换，因为先转 $\phi$ 再转 $\psi$，无论哪种顺序，都得到转角 $\phi + \psi$ 的旋转。两个对角矩阵（diagonal matrix）也彼此交换，因为每一个都独立地缩放各条坐标轴。练习 :exref:`ex_mdl-linear-maps-commute-rotation` 刻画了每一个与 $\mathbf{R}_{90}$ 交换的 $2 \times 2$ 矩阵。

### 正交矩阵（Orthogonal Matrices）
:label:`subsec_mdl-orthogonal-matrices`

有些线性映射刚性地移动空间，让每一个长度和每一个角度都不受触动。哪些矩阵具有这个性质？考虑平面上转角为 $\phi$ 的一次逆时针旋转。它把 $\mathbf{e}_1$ 送到 $(\cos\phi, \sin\phi)$，把 $\mathbf{e}_2$ 送到 $(-\sin\phi, \cos\phi)$，因此它的矩阵是

$$
\mathbf{R}_\phi = \begin{bmatrix}\cos\phi & -\sin\phi\\ \sin\phi & \cos\phi\end{bmatrix}.
$$

它的列具有单位长度，$\sqrt{\cos^2\phi + \sin^2\phi} = 1$，并且点积为零，$-\cos\phi\sin\phi + \sin\phi\cos\phi = 0$。它们是标准正交（orthonormal）的，这个条件我们在 :numref:`sec_mdl-geometry-linear-algebraic-ops` 中写成 $\mathbf{R}_\phi^\top\mathbf{R}_\phi = \mathbf{I}$。令 $\phi = 90^\circ$ 就恢复 $\mathbf{R}_{90}$，它把 $(3, 2)$ 送到 $(-2, 3)$；两个向量的长度都是 $\sqrt{13}$。跨 $x$ 轴的反射（reflection） $\operatorname{diag}(1, -1)$ 的列同样标准正交。

在任意维度中，一个方阵 $\mathbf{Q}$ 在其列标准正交时称为*正交*（orthogonal），也就是

$$
\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}.
$$

这个定义里有两处微妙之处值得标明。第一，仅仅互相垂直的列是不够的：$\operatorname{diag}(1, 10)$ 的列互相垂直，长度分别为 $1$ 和 $10$，但它把 $(1, 1)$ 与 $(1, -1)$ 之间的 $90^\circ$ 角弯成 $\arccos(-99/101) \approx 169^\circ$（:exref:`ex_mdl-geometry-linear-algebraic-ops-angle-preserving`）。第二，「正交」这个名字是留给方阵的。一个瘦高的 $n \times k$ 矩阵，$k < n$，列标准正交，仍然保持长度，但它把 $\mathbb{R}^k$ 嵌入（embed）到更大的空间 $\mathbb{R}^n$ 中，因此没有双侧逆（:numref:`subsec_mdl-inverses`）。

一个正交映射保持每一个点积：

$$
(\mathbf{Q}\mathbf{x})\cdot(\mathbf{Q}\mathbf{y})
 = (\mathbf{Q}\mathbf{x})^\top(\mathbf{Q}\mathbf{y})
 = \mathbf{x}^\top\mathbf{Q}^\top\mathbf{Q}\,\mathbf{y}
 = \mathbf{x}^\top\mathbf{y}
 = \mathbf{x}\cdot\mathbf{y}.
$$

令 $\mathbf{y} = \mathbf{x}$，得到 $\|\mathbf{Q}\mathbf{x}\| = \|\mathbf{x}\|$，因此长度不变；又因为角度只依赖于点积和长度，角度也不变。如果你用同一个正交矩阵旋转一整组嵌入向量，每一对的余弦相似度（cosine similarity）都保持不变。

定义方程 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ 说的是，在 $\mathbf{Q}$ *之后*施加 $\mathbf{Q}^\top$ 就把它撤销。对一个方阵 $\mathbf{Q}$，结果是 $\mathbf{Q}^\top$ 在*之前*施加也同样撤销 $\mathbf{Q}$，即 $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$，这意味着 $\mathbf{Q}$ 的行同样标准正交，并且 $\mathbf{Q}^{-1} = \mathbf{Q}^\top$。这从定义本身看不出来；它来自一条关于方阵的一般定理，我们在 :numref:`subsec_mdl-inverses` 中证明它。

在二维中，旋转和反射是仅有的正交矩阵。第一列必须是一个单位向量 $(\cos\phi, \sin\phi)$，这就只给第二列留下两个与它垂直的单位向量：$\pm(-\sin\phi, \cos\phi)$。正号给出旋转 $\mathbf{R}_\phi$。负号给出 $\mathbf{R}_\phi\operatorname{diag}(1, -1)$，也就是先跨 $x$ 轴反射、再旋转，而这本身是跨一条过原点的直线的反射。稍后，行列式的符号会一眼把旋转和反射分开（:numref:`subsec_mdl-multiplicativity`）。

### 张量与 Einstein 求和（Tensors and Einstein Summation）
:label:`subsec_mdl-einsum`

在一个 Transformer 里，自注意力（self-attention）把每一个查询（query）与每一个键（key）比较，横跨每一个注意力头（attention head）和批量（batch）中的每一个序列（sequence）。用 $b$ 标记批量，用 $h$ 标记头，用 $i$ 标记查询位置，用 $t$ 标记键位置，用 $j$ 标记一个头内部的特征维，注意力得分（score）是

$$
s_{bhit} = \sum_j q_{bhij}\, k_{bhtj},
$$

其中 $q_{bhij}$ 与 $k_{bhtj}$ 是四轴查询张量（tensor）与键张量的分量（:numref:`sec_ndarray`）。每一个得分都是沿特征轴 $j$ 的一个点积，对另外四个指标的每一种组合都计算一次。标准的矩阵记号没有干净的办法写出这个四指标收缩（contraction）；把它叫做「在最后两轴上带一次转置（transpose）的批量矩阵乘法（batch matrix multiplication）」会掩盖真正被求和的是哪一条轴。

退后一步，会注意到我们到目前为止遇到的每一个乘积都遵循完全相同的模式。点积、矩阵–向量积、矩阵乘积，以及*迹*（trace） $\operatorname{tr}(\mathbf{A})$（一个方阵对角元之和），都读作

$$
\mathbf{v} \cdot \mathbf{w} = \sum_i v_i w_i,
\qquad
(\mathbf{A}\mathbf{v})_i = \sum_j a_{ij} v_j,
\qquad
(\mathbf{A}\mathbf{B})_{ik} = \sum_j a_{ij} b_{jk},
\qquad
\operatorname{tr}(\mathbf{A}) = \sum_i a_{ii}.
$$

迹在这里是新的，它会在 :numref:`sec_mdl-eigendecompositions` 中作为矩阵特征值（eigenvalue）之和再次出现。这四个公式中的每一个都把分量乘在一起，并对一个出现两次的指标求和。*Einstein 记号*（Einstein notation）把这个模式变成一条约定：丢掉求和号，自动对每一个重复的指标求和。在这条规则下，$\mathbf{v}\cdot\mathbf{w} = v_i w_i$，并且 $(\mathbf{A}\mathbf{B})_{ik} = a_{ij}b_{jk}$。

注意力得分揭示了经典约定在哪里不够用：批量指标与头指标 $b$ 和 $h$ 在两个因子里都出现，但我们想保留它们，而不是把它们求和消掉。数值库在 `einsum` 里解决这一点，办法是让你显式地命名要保留的指标。你传入一个字符串，列出输入指标、一个箭头 `->`，以及输出指标；右边省掉的任何指标都被求和。让我们用这种方式写出四个基本乘积，并在贯穿矩阵上检验它们。

```{.python .input #geometry-linear-algebraic-ops-expressing-in-code-2}
A = np.array([[1.0, 2.0], [-1.0, 3.0]])    # the running matrix
v = np.array([2.0, -1.0])
(np.einsum('i,i->', v, v),        # dot product: v.v
 np.einsum('ij,j->i', A, v),      # matrix-vector product: Av
 np.einsum('ij,jk->ik', R90, S),  # matrix product: R90 S
 np.einsum('ii->', A))            # trace: tr(A)
```

每一个输出都与我们早先的手工计算相符，包括 $\operatorname{tr}\mathbf{A} = 1 + 3 = 4$。注意力得分用同一种记号只占一行。下面我们用 `einsum` 计算它们，验证它们与对转置后的键所做的批量矩阵乘积一致，并数一数乘加（multiply-add）的总次数。

```{.python .input #mdl-linear-maps-tensors-and-einstein-summation-1}
rng = np.random.default_rng()
queries = rng.standard_normal((2, 3, 4, 8))   # (batch, heads, queries, width)
keys = rng.standard_normal((2, 3, 5, 8))      # (batch, heads, keys, width)
scores = np.einsum('bhij,bhtj->bhit', queries, keys)
(scores.shape, np.allclose(scores, queries @ keys.swapaxes(-1, -2)),
 scores.size * queries.shape[-1])             # multiply-adds
```

输出的形状（shape）是 $(2, 3, 4, 5)$，每个序列、每个头一张 $4 \times 5$ 的得分表。两个表达式一致，而这次收缩用了 $2 \cdot 3 \cdot 4 \cdot 5 \cdot 8 = 960$ 次乘加，也就是全部五个指标的大小之积。

在代码之外，指标记号给出不费力的一行证明。对任何 $\mathbf{A} \in \mathbb{R}^{m \times n}$ 与 $\mathbf{B} \in \mathbb{R}^{n \times m}$，$\mathbf{A}\mathbf{B}$ 与 $\mathbf{B}\mathbf{A}$ 都是方阵，而且它们的迹满足

$$
\operatorname{tr}(\mathbf{A}\mathbf{B}) = a_{ij} b_{ji} = b_{ji} a_{ij}
 = \operatorname{tr}(\mathbf{B}\mathbf{A}).
$$
:eqlabel:`eq_mdl-trace-cyclic`

中间这一步不过是交换两个标量（scalar），而指标保持不动。出人意料的是，一个乘积的迹并不依赖于两个因子的顺序，即便 $\mathbf{A}\mathbf{B} \neq \mathbf{B}\mathbf{A}$，甚至即便两个乘积的维度并不相同。一个直接的结论在我们研究特征值时会有用：若 $\mathbf{V}$ 有逆 $\mathbf{V}^{-1}$（:numref:`subsec_mdl-inverses`），则 $\operatorname{tr}(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \operatorname{tr}(\mathbf{A}\mathbf{V}^{-1}\mathbf{V}) = \operatorname{tr}(\mathbf{A})$。因为 $\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$ 表示的是同一个线性映射 $\mathbf{A}$，只是写在另一个坐标系里，所以迹是这个映射的内在性质，而不是我们所选坐标的人为产物。行列式结果也会享有这个不变性（:numref:`subsec_mdl-multiplicativity`）。

一条实用的警告：当一个 `einsum` 表达式组合三个或更多张量时，那个字符串规定的是数学结果，而不是成对收缩的执行顺序，而这个顺序可以在速度上造成巨大差别。对 $n \times n$ 矩阵，计算 $(\mathbf{A}\mathbf{B})\mathbf{v}$ 大约需要 $n^3$ 次乘加，而计算 $\mathbf{A}(\mathbf{B}\mathbf{v})$ 只需要 $2n^2$ 次。

## 秩与可逆性（Rank and Invertibility）

### 列空间与零空间（Column Space and Null Space）
:label:`subsec_mdl-column-null-space`

一个矩阵实际上能产生哪些输出，又把哪些输入抹掉？为了同时看到两者，查看我们的奇异矩阵（singular matrix）例子

$$
\mathbf{B} = \begin{bmatrix} 2 & 1 \\ 4 & 2 \end{bmatrix}.
$$

它的列是 $\mathbf{b}_1 = (2, 4)$ 与 $\mathbf{b}_2 = (1, 2)$，因此一列不过是另一列的两倍：$\mathbf{b}_1 = 2\mathbf{b}_2$。因为 $\mathbf{B}$ 的每一个输出都是它的列的加权和，每一个输出都塌缩成 $\mathbf{b}_2$ 的一个标量倍数：

$$
a_1\mathbf{b}_1 + a_2\mathbf{b}_2 = (2a_1 + a_2)\,\mathbf{b}_2.
$$

因此 $\mathbf{B}$ 把整个二维平面送到过 $(1, 2)$ 的那条直线 $y = 2x$ 上。不可避免地，不同的输入在这条直线上相撞：$(1, 1)$ 与 $(0, 3)$ 都落到 $(3, 6)$。由线性，它们的差 $(1, -2)$ 必须映到它们输出之差，$\mathbf{B}(1, -2) = \mathbf{0}$。行的看法给出第二种看出原因的方式：$\mathbf{B}$ 的两行 $(2, 1)$ 与 $(4, 2)$ 都垂直于 $(1, -2)$，因此两次超平面检验都返回零。:numref:`fig_mdl-la-null-collapse` 把两条直线并排画出。

![矩阵 $\mathbf{B} = \left(\begin{smallmatrix}2 & 1\\ 4 & 2\end{smallmatrix}\right)$ 把平面塌缩。(a) 在输入平面上，过 $(1, -2)$ 的虚线零空间（null space）直线垂直于行方向 $(2, 1)$；标出了三个输入：$\mathbf{x}_1 = (1, 1)$，$\mathbf{x}_2 = (0, 3)$，以及零空间直线上的 $\mathbf{x}_3 = (1, -2)$。(b) 在输出平面上（同一比例），每一个输出都落到列空间（column space）上，也就是由 $\mathbf{b}_1$ 与 $\mathbf{b}_2$ 张成的直线 $y = 2x$；$\mathbf{x}_1$ 与 $\mathbf{x}_2$ 都映到 $(3, 6)$，而 $\mathbf{x}_3$ 塌缩到原点。因为不同的输入共享同一个像，逆不可能存在。](../img/mdl-la-null-collapse.svg)
:label:`fig_mdl-la-null-collapse`

这个例子说明，每一个 $m \times n$ 矩阵 $\mathbf{A}$ 都附带着两个基本的子空间（subspace）。*列空间*，写作 $\operatorname{col}\mathbf{A}$，是 $\mathbf{A}$ 各列的张成。因为 $\mathbf{A}\mathbf{x}$ 是各列以权重 $x_1, \ldots, x_n$ 做的加权组合，列空间恰恰是全部可达输出的集合。*零空间*，也称为*核*（kernel），写作 $\ker\mathbf{A}$，是 $\mathbf{A}$ 送到零的全部输入的集合：

$$
\ker\mathbf{A} = \{\mathbf{x} \in \mathbb{R}^n : \mathbf{A}\mathbf{x} = \mathbf{0}\}.
$$

它是 $\mathbb{R}^n$ 的一个子空间：若 $\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y} = \mathbf{0}$，则 $\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\mathbf{A}\mathbf{x} + \beta\mathbf{A}\mathbf{y} = \mathbf{0}$。对 $\mathbf{B}$，列空间是输出平面中的直线 $y = 2x$，零空间是输入平面中过 $(1, -2)$ 的直线。（两者都生活在 $\mathbb{R}^2$ 中，只是 $\mathbf{B}$ 为方阵的一个偶然；一般地，$\ker\mathbf{A} \subseteq \mathbb{R}^n$，而 $\operatorname{col}\mathbf{A} \subseteq \mathbb{R}^m$。）

有三条一般事实直接从这个例子带过来：

1. *零空间由垂直于每一行的全部输入组成。* 在行的看法里，$(\mathbf{A}\mathbf{x})_i$ 是第 $i$ 行与 $\mathbf{x}$ 的点积，因此 $\mathbf{A}\mathbf{x}$ 的全部分量为零，当且仅当 $\mathbf{x}$ 与每一行正交。
2. *各列线性相关（linearly dependent），当且仅当零空间含有一个非零向量。* 各列 $\mathbf{a}_j$ 之间一个非平凡的相关 $\sum_j x_j\mathbf{a}_j = \mathbf{0}$，不过是说对某个非零向量 $\mathbf{x}$ 有 $\mathbf{A}\mathbf{x} = \mathbf{0}$，把这个方程倒过来读就得到反过来的方向。对 $\mathbf{B}$，关系 $\mathbf{b}_1 - 2\mathbf{b}_2 = \mathbf{0}$ 给出零空间向量 $(1, -2)$。
3. *两个输入产生同一个输出，当且仅当它们相差一个零空间向量。* 事实上，$\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{y}$ 等价于 $\mathbf{A}(\mathbf{x} - \mathbf{y}) = \mathbf{0}$。$\mathbf{B}$ 映到 $(3, 6)$ 的全部输入构成平移后的直线 $(1, 1) + t(1, -2)$，它在 $t = -1$ 处经过 $(0, 3)$。只要 $\ker\mathbf{A}$ 含有一个非零向量，不同的输入就会相撞，逆就不可能存在。

### 秩（Rank）
:label:`subsec_mdl-rank`

一个线性映射让多少输入维数幸存下来？一个矩阵的*秩*（rank）是它的列空间的维数，或者等价地，是线性无关的列的最大个数：

$$
\operatorname{rank}\mathbf{A} = \dim\operatorname{col}\mathbf{A}.
$$

我们的矩阵 $\mathbf{B}$ 的秩是 $1$：它的两列相关，而且都不是零。作为一个更丰富的例子，考虑这个 $4 \times 5$ 矩阵

$$
\mathbf{C} = \begin{bmatrix}
1& 3 & 0 & -1 & 0 \\
-1 & 0 & 1 & 1 & -1 \\
0 & 3 & 1 & 0 & -1 \\
2 & 3 & -1 & -2 & 1
\end{bmatrix},
$$

它的秩是 $2$：前两列线性无关，然而 $\binom{5}{3} = 10$ 个三列组中的每一个都线性相关。

值得注意的是，在映射下幸存的维数，与被压到零的维数，加起来总是等于输入空间的维数。

**命题（秩–零化度）。** 对一个 $m \times n$ 矩阵 $\mathbf{A}$，

$$
\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n.
$$
:eqlabel:`eq_mdl-rank-nullity`

**证明。** 取 $\ker\mathbf{A}$ 的一组基 $\mathbf{w}_1, \ldots, \mathbf{w}_k$，并把它扩张成 $\mathbb{R}^n$ 的一组基 $\mathbf{w}_1, \ldots, \mathbf{w}_k, \mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$。（任何一组线性无关的列表都可以扩张成一组基，并且一个子空间的所有基大小相同，这是我们不加证明地使用的标准事实。）像 $\mathbf{A}\mathbf{u}_1, \ldots, \mathbf{A}\mathbf{u}_{n-k}$ 张成 $\operatorname{col}\mathbf{A}$，因为任何输入 $\mathbf{x} \in \mathbb{R}^n$ 都是整组基的一个组合，而各个 $\mathbf{w}_j$ 在 $\mathbf{A}$ 下变为零。它们也线性无关：若 $\sum_i c_i \mathbf{A}\mathbf{u}_i = \mathbf{0}$，则 $\sum_i c_i \mathbf{u}_i$ 落在 $\ker\mathbf{A}$ 中，因此可以写成 $\mathbf{w}_1, \ldots, \mathbf{w}_k$ 的一个组合。在一组基之内，除非每一个 $c_i = 0$，否则这是不可能的。因此 $\operatorname{col}\mathbf{A}$ 的维数是 $n - k$。$\blacksquare$

:numref:`fig_mdl-la-rank-nullity` 画出证明所构造的那组基。它的 $n$ 个向量中，每一个要么在 $\mathbf{A}$ 下变为零，要么为列空间贡献一维，而且没有一个向量两件事都做。

![秩–零化度证明中的那组基。$k$ 个向量 $\mathbf{w}_1, \ldots, \mathbf{w}_k$ 张成 $\ker\mathbf{A}$，并被送到 $\mathbf{0}$。$n-k$ 个向量 $\mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ 把它们补成 $\mathbb{R}^n$ 的一组基，而它们的像构成 $\operatorname{col}\mathbf{A}$ 的一组基。](../img/mdl-la-rank-nullity.svg)
:label:`fig_mdl-la-rank-nullity`

让我们在例子上检验这种维数守恒。对 $\mathbf{B}$，我们得到 $1 + 1 = 2$。对开头那个 $256 \times 784$ 的 Fashion-MNIST 层，秩不能超过 $256$ 个输出坐标，因此零空间的维数至少是 $784 - 256 = 528$。对 $\mathbf{C}$，零空间的维数必须是 $5 - 2 = 3$，也就是说任意三个线性无关的零空间向量都构成 $\ker\mathbf{C}$ 的一组基。下面我们验证 $(3, -1, 3, 0, 0)$、$(1, 0, 0, 1, 0)$ 与 $(0, 0, 1, 0, 1)$ 在 $\mathbf{C}$ 下都映到零，并检查以它们为列的矩阵 `Z` 的秩。

```{.python .input #mdl-linear-maps-rank}
B = np.array([[2.0, 1.0], [4.0, 2.0]])
C = np.array([[1, 3, 0, -1, 0], [-1, 0, 1, 1, -1],
              [0, 3, 1, 0, -1], [2, 3, -1, -2, 1]], dtype=float)
Z = np.array([[3, -1, 3, 0, 0], [1, 0, 0, 1, 0],
              [0, 0, 1, 0, 1]], dtype=float).T   # candidate null vectors
rank_C, rank_Z = np.linalg.matrix_rank(C), np.linalg.matrix_rank(Z)
np.linalg.matrix_rank(B), rank_C, np.abs(C @ Z).max(), rank_Z, rank_C + rank_Z
```

$\mathbf{B}$ 与 $\mathbf{C}$ 的秩算出来是 $1$ 和 $2$，$|\mathbf{C}\mathbf{Z}|$ 的最大分量是零，而 `Z` 的三列的秩是 $3$，从而确认 $2 + 3 = 5$。

如果我们按行而不是按列来读一个矩阵呢？它的*行秩*（row rank），也就是线性无关的行的最大个数，数的是这个矩阵做了多少次独立的超平面检验。在 $\mathbf{C}$ 中，第 3 行是第 1 行加第 2 行，第 4 行是第 1 行减第 2 行，因此行秩是 $2$，与列秩相符。这种一致是普遍的。

**命题（行秩等于列秩）。** 对每一个矩阵 $\mathbf{A}$，线性无关的行的最大个数等于线性无关的列的最大个数。

**证明。** 设 $r = \operatorname{rank}\mathbf{A}$，并把 $\operatorname{col}\mathbf{A}$ 的一组基放进一个 $m \times r$ 矩阵 $\mathbf{G}$ 的各列。因为 $\mathbf{A}$ 的每一列都是 $\mathbf{G}$ 各列的线性组合，把 $\mathbf{A}$ 第 $j$ 列的系数存在一个 $r \times n$ 矩阵 $\mathbf{H}$ 的第 $j$ 列，就得到分解

$$
\mathbf{A} = \mathbf{G}\mathbf{H}.
$$
:eqlabel:`eq_mdl-row-rank`

现在按行读同一个乘积。$\mathbf{A}$ 的第 $i$ 行是 $\sum_k g_{ik}\,(\textrm{row } k \textrm{ of } \mathbf{H})$，因此 $\mathbf{A}$ 的每一行都落在 $\mathbf{H}$ 的 $r$ 行的张成里。于是 $\mathbf{A}$ 的行秩至多是 $r$。对 $\mathbf{A}^\top$ 重复这个论证，它的列就是 $\mathbf{A}$ 的行，表明列秩至多是行秩，因此两者必须相等。$\blacksquare$

分解 $\mathbf{A} = \mathbf{G}\mathbf{H}$ 不只是证明的工具。它揭示任何一个秩为 $r$ 的矩阵都让输入穿过一个宽度为 $r$ 的瓶颈（bottleneck）：$\mathbf{H}$ 把 $\mathbf{x} \in \mathbb{R}^n$ 压缩成 $r$ 个数，$\mathbf{G}$ 再把这 $r$ 个数展开回 $\mathbb{R}^m$。当 $r$ 远小于 $m$ 和 $n$ 时，存储 $\mathbf{G}$ 与 $\mathbf{H}$ 只需要 $r(m + n)$ 个参数（parameter），而不是 $mn$ 个，这正是 :numref:`subsec_mdl-low-rank-updates` 中低秩（low-rank）更新背后的核心想法。

在实践中，靠检验列的子集来求秩会花费指数长的时间。手工计算使用高斯消元（Gaussian elimination）（本章不讲它）。像 `np.linalg.matrix_rank` 这样的数值库，改为去数有多少*奇异值*（singular value）（:numref:`sec_mdl-svd-low-rank`）超过一个小的容差（tolerance）。容差不可避免，因为秩不是矩阵分量的连续函数：一个微小的扰动（perturbation）就能把秩从亏秩（rank-deficient）跳到满秩（full rank）（:numref:`subsec_mdl-det-limits`）。

### 逆（Inverses）
:label:`subsec_mdl-inverses`

给定一个输出 $\mathbf{A}\mathbf{x}$，我们何时能可靠地恢复输入 $\mathbf{x}$？一个方阵 $\mathbf{A}$ 的*逆*，是一个从两侧都撤销 $\mathbf{A}$ 的矩阵 $\mathbf{A}^{-1}$：

$$
\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I},
$$

从而对每一个输入 $\mathbf{x}$ 都有 $\mathbf{x} = \mathbf{A}^{-1}(\mathbf{A}\mathbf{x})$。对一个分量为 $p, q, r, s$ 且满足 $ps - qr \neq 0$ 的 $2 \times 2$ 矩阵，有一个显式公式：

$$
\mathbf{A}^{-1} = \frac{1}{ps - qr}\begin{bmatrix} s & -q \\ -r & p \end{bmatrix}.
$$
:eqlabel:`eq_mdl-inverse-2x2`

一次快速的乘法确认了它：把 $\left(\begin{smallmatrix}s & -q\\ -r & p\end{smallmatrix}\right)$ 以任一顺序乘上 $\mathbf{A}$，都得到 $(ps - qr)\,\mathbf{I}$，再除以 $ps - qr$ 就留下单位矩阵（identity） $\mathbf{I}$。条件 $ps - qr \neq 0$ 不能丢掉。如果 $ps - qr = 0$，那个乘积就是零矩阵；两边再乘上一个假设中的逆 $\mathbf{A}^{-1}$，就会迫使 $\left(\begin{smallmatrix}s & -q\\ -r & p\end{smallmatrix}\right) = \mathbf{0}$，从而 $\mathbf{A} = \mathbf{0}$，而它显然没有逆。我们会在 :numref:`subsec_mdl-parallelogram-area` 中再次遇到量 $ps - qr$，把它当作一块带符号的面积。对我们的贯穿矩阵，$ps - qr = 3 + 2 = 5$，因此

$$
\mathbf{A}^{-1} = \frac{1}{5}\begin{bmatrix} 3 & -2 \\ 1 & 1 \end{bmatrix},
\qquad
\mathbf{A}^{-1}(0, -5) = \tfrac15\,(10, -5) = (2, -1).
$$

果然，$\mathbf{A}^{-1}$ 把 :numref:`subsec_mdl-column-view` 中算过的例子反过来了。

只要逆存在，它就是唯一的。更好的是，同一个矩阵的任何一个左逆和任何一个右逆都必须重合：若 $\mathbf{L}\mathbf{A} = \mathbf{I}$ 且 $\mathbf{A}\mathbf{X} = \mathbf{I}$，则由结合性，

$$
\mathbf{L} = \mathbf{L}(\mathbf{A}\mathbf{X}) = (\mathbf{L}\mathbf{A})\mathbf{X} = \mathbf{X}.
$$

一般地，逆何时存在？对方阵，答案只需要零空间和秩–零化度，而本章其余部分对它的依赖，超过对本节任何其他结果的依赖。

**命题（可逆矩阵）。** 对一个 $n \times n$ 矩阵 $\mathbf{A}$，下列陈述等价：(i) $\mathbf{A}$ 可逆（invertible）；(ii) $\mathbf{A}$ 的列线性无关；(iii) $\ker\mathbf{A} = \{\mathbf{0}\}$；(iv) $\operatorname{rank}\mathbf{A} = n$。

**证明。** 陈述 (ii) 与 (iii) 由 :numref:`subsec_mdl-column-null-space` 的事实 2 等价，(iii) 与 (iv) 由秩–零化度等价。若 $\mathbf{A}$ 可逆并且 $\mathbf{A}\mathbf{x} = \mathbf{0}$，从左边乘以 $\mathbf{A}^{-1}$ 就得到 $\mathbf{x} = \mathbf{A}^{-1}\mathbf{A}\mathbf{x} = \mathbf{0}$，因此 (i) 蕴含 (iii)。

反过来需要更多的工作，因为我们必须实际构造出这个逆。由 (iv)，列空间是 $\mathbb{R}^n$ 的一个 $n$ 维子空间，它必须就是整个 $\mathbb{R}^n$：把任何一个落在它外面的向量追加到 $\operatorname{col}\mathbf{A}$ 的一组基上，会在 $\mathbb{R}^n$ 中产生 $n + 1$ 个线性无关的向量，这是不可能的。因此 $\mathbb{R}^n$ 中的每一个目标向量都被达到。由 (iii) 与事实 3，没有两个输入映到同一个输出。因此我们可以把一个矩阵 $\mathbf{X}$ 的第 $j$ 列定义为 $\mathbf{A}\mathbf{x} = \mathbf{e}_j$ 的那个唯一解。按构造，$\mathbf{A}\mathbf{X} = \mathbf{I}$。为了看出 $\mathbf{X}$ 在左边也同样成立，任取 $\mathbf{x} \in \mathbb{R}^n$：因为 $\mathbf{A}(\mathbf{X}\mathbf{A}\mathbf{x}) = (\mathbf{A}\mathbf{X})\mathbf{A}\mathbf{x} = \mathbf{A}\mathbf{x}$，而且没有两个输入相撞，我们必须有 $\mathbf{X}\mathbf{A}\mathbf{x} = \mathbf{x}$。因此同样 $\mathbf{X}\mathbf{A} = \mathbf{I}$，并且 $\mathbf{X} = \mathbf{A}^{-1}$。$\blacksquare$

这立刻解决了 :numref:`subsec_mdl-orthogonal-matrices` 中留着的那个断言。对一个方的正交矩阵 $\mathbf{Q}$（满足 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$），若 $\mathbf{Q}\mathbf{c} = \mathbf{0}$，则 $\mathbf{c} = \mathbf{Q}^\top\mathbf{Q}\mathbf{c} = \mathbf{0}$，因此 $\ker\mathbf{Q} = \{\mathbf{0}\}$。由这条命题，$\mathbf{Q}$ 可逆，它的左逆 $\mathbf{Q}^\top$ 必须等于 $\mathbf{Q}^{-1}$，从而 $\mathbf{Q}\mathbf{Q}^\top = \mathbf{I}$。

一个没有逆的方阵称为*奇异*的；$\mathbf{B}$ 是我们的标准例子。矩形矩阵根本从来没有双侧逆。一个 $m \times n$ 矩阵的秩至多是 $\min(m, n)$。当 $m > n$ 时，列空间的维数至多是 $n < m$，因此这个映射不是*满射*（onto）：$\mathbb{R}^m$ 中的某些目标永远打不中。当 $n > m$ 时，秩–零化度迫使零空间的维数至少是 $n - m > 0$，因此这个映射不是*单射*（one-to-one）：不同的输入相撞。把一个映射倒着跑，需要这两个性质同时具备，而上面这条命题的妙处在于：对方阵，其中任何一个都保证另一个。

### 实践中求解线性方程组（Solving Linear Systems in Practice）
:label:`subsec_mdl-numerical-issues`

矩阵的逆是代数和证明中不可缺少的工具，然而在数值计算中我们几乎从不显式地构造它。当你需要求解 $\mathbf{A}\mathbf{x} = \mathbf{b}$ 时，用 `np.linalg.solve(A, b)`，而不是 `np.linalg.inv(A) @ b`。

主要有两个原因：速度和准确率（accuracy）。第一，`solve` 把 $\mathbf{A}$ 一次分解成三角矩阵（一次 *LU 分解*（LU factorization），大约花费 $n^3/3$ 次乘加），再求解两个快速的三角方程组。显式构造 $\mathbf{A}^{-1}$ 大约花费 $n^3$ 次乘加，是三倍的工作量，这还没算上乘以 $\mathbf{b}$。第二，`solve` 是*向后稳定*（backward stable）的：它算出的解，是一个略受扰动的方程组的精确解，该方程组的分量与 $\mathbf{A}$ 和 $\mathbf{b}$ 的差别只在浮点（floating-point）舍入（rounding）的量级上。因此，它的残差（residual） $\|\mathbf{A}\mathbf{x} - \mathbf{b}\|$ 保持在机器精度（machine precision）乘以 $\|\mathbf{A}\|\,\|\mathbf{x}\|$ 的量级（这里用的是 :numref:`subsec_lin-algebra-norms` 中的谱范数（spectral norm））。计算 `inv(A) @ b` 没有这样的保证；它的残差可以大出一个因子，直到*条件数*（condition number） $\kappa(\mathbf{A})$，后者度量 $\mathbf{A}$ 离成为奇异有多近（:numref:`subsec_mdl-condition-number`）。

一个矩阵离奇异有多近，是问题本身的性质，而不是算法的性质。在双精度（double precision）（大约十六位十进制数字）下，两种方法在解 $\mathbf{x}$ 中都可能失去大约 $\log_{10}\kappa(\mathbf{A})$ 位的准确率。这是一个最坏情形的界，而不是对任何一个单独右端的精确预言，因此让我们看看一个声名在外的例子离它有多近。*Hilbert 矩阵*（Hilbert matrix）的分量是 $h_{ij} = 1/(i + j - 1)$，它是近乎奇异的矩阵的一个经典测试。我们取 $\mathbf{x}_{\textrm{true}} = \mathbf{1}$，对 $10 \times 10$ 的 Hilbert 矩阵 $\mathbf{H}$ 构造 $\mathbf{b} = \mathbf{H}\mathbf{1}$，并尝试用两种方式恢复 $\mathbf{x}$。

```{.python .input #mdl-linear-maps-solving-linear-systems-in-practice}
H = 1 / (np.arange(10)[:, None] + np.arange(10) + 1)   # Hilbert matrix
x_true = np.ones(10)
b = H @ x_true
for x in (np.linalg.solve(H, b), np.linalg.inv(H) @ b):
    print(f'residual {np.linalg.norm(H @ x - b):.1e}, '
          f'error {np.linalg.norm(x - x_true):.1e}')
np.linalg.cond(H)
```

条件数是 $\kappa(\mathbf{H}) \approx 1.6 \cdot 10^{13}$，警告我们最多可以有十三位数字消失。正如所承诺的，`solve` 把它的残差保持在机器精度附近，而 `inv` 的残差大约大了十一个数量级，正好与因子 $\kappa$ 相符。然而要注意，一个微小的残差并不保证解是准确的。两条途径都失去了十六位中的十二位或更多，接近最坏情形的界，而 `inv` 仍然再差一个数量级以上。

稀疏（sparse）矩阵再加上第三条、决定性的理由，让人永远不要去求逆。一个百万乘百万、只有五百万个非零分量的矩阵，可以舒服地放进内存，而它的逆通常是完全稠密（dense）的，大约需要 $10^{12}$ 个分量。

## 行列式（The Determinant）

### 平行四边形的面积（Area of a Parallelogram）
:label:`subsec_mdl-parallelogram-area`

一个矩阵把面积缩放多少倍？回头看 :numref:`fig_mdl-la-linear-map`：我们的贯穿矩阵 $\mathbf{A}$ 把单位正方形（边为 $\mathbf{e}_1$ 与 $\mathbf{e}_2$，面积为 $1$）送到以 $\mathbf{a}_1 = (1, -1)$ 与 $\mathbf{a}_2 = (2, 3)$ 为边、角点为 $(0, 0)$、$(1, -1)$、$(3, 2)$ 和 $(2, 3)$ 的平行四边形。这个平行四边形刚好坐在包围盒 $[0, 3] \times [-1, 3]$ 里，盒子的面积是 $12$。盒子里没用到的部分由四个直角三角形组成，直角边分别是 $1$ 与 $1$、$2$ 与 $3$、$1$ 与 $1$、$2$ 与 $3$，面积之和为 $\tfrac12 + 3 + \tfrac12 + 3 = 7$。相减之后留下面积 $12 - 7 = 5$（:numref:`fig_mdl-la-parallelogram-area`，幅 (a)）。矩阵 $\mathbf{A}$ 把单位正方形的面积乘以 $5$。

![单位正方形在 $\mathbf{A}$ 下的像面积为 $5$。(a) 包围盒方法：面积为 $12$ 的盒子 $[0, 3] \times [-1, 3]$ 减去总面积为 $7$ 的四个直角三角形。(b) 底乘高：底 $\mathbf{a}_1 = (1, -1)$ 的长度是 $\sqrt{2}$，单位法向量（unit normal） $\mathbf{n} = (1, 1)/\sqrt{2}$ 与它垂直，$\mathbf{a}_2 = (2, 3)$ 在底边直线上方的高是 $\mathbf{a}_2\cdot\mathbf{n} = 5/\sqrt{2}$。](../img/mdl-la-parallelogram-area.svg)
:label:`fig_mdl-la-parallelogram-area`

挖掉三角形对一幅图管用，但角点的每一种新排列都需要一幅新图。底乘高用一笔处理每一种情形。设平行四边形的边是 $\mathbf{u} = (p, r)$ 与 $\mathbf{w} = (q, s)$，也就是一个一般 $2 \times 2$ 矩阵的两列。它的底长为 $\|\mathbf{u}\|$。把 $\mathbf{u}$ 逆时针旋转 $90^\circ$，得到 $\mathbf{R}_{90}\mathbf{u} = (-r, p)$，因此

$$
\mathbf{n} = \frac{(-r, p)}{\|\mathbf{u}\|}
$$

是一个垂直于底的单位向量。由 :numref:`sec_mdl-geometry-linear-algebraic-ops`，$\mathbf{w}$ 沿单位向量 $\mathbf{n}$ 的带符号分量就是点积 $\mathbf{w}\cdot\mathbf{n}$。几何上，这是平行四边形在其底上方的高，并带一个符号：当 $\mathbf{w}$ 落在 $\mathbf{u}$ 的逆时针一侧时为正，落在顺时针一侧时为负。底乘带符号的高，得到

$$
\|\mathbf{u}\|\,(\mathbf{w}\cdot\mathbf{n})
 = \|\mathbf{u}\|\,\frac{-qr + ps}{\|\mathbf{u}\|}
 = ps - qr.
$$

方便的是，长度 $\|\mathbf{u}\|$ 消掉了，留下四个矩阵分量的一个干净多项式，不必按符号分情形。对我们的贯穿矩阵，$\|\mathbf{u}\| = \sqrt{2}$，$\mathbf{n} = (1, 1)/\sqrt{2}$，而 $\mathbf{w}\cdot\mathbf{n} = 5/\sqrt{2}$，给出带符号面积 $5$（幅 (b)），为正是因为 $\mathbf{a}_2$ 位于 $\mathbf{a}_1$ 的逆时针一侧。

我们把一个 $2 \times 2$ 矩阵的*行列式*定义成单位正方形的像的这块带符号面积：

$$
\det\begin{bmatrix} p & q \\ r & s \end{bmatrix} = ps - qr.
$$
:eqlabel:`eq_mdl-det-2x2`

它的幅度 $|\det\mathbf{A}|$ 是这个映射缩放面积的因子，它的符号记录 $\mathbf{e}_1$ 与 $\mathbf{e}_2$ 的像是否保持逆时针的定向（orientation）。对 $\mathbf{A}$，我们得到 $1 \cdot 3 - 2 \cdot (-1) = 5$。交换 $\mathbf{A}$ 的两列，得到 $\left(\begin{smallmatrix}2 & 1\\ 3 & -1\end{smallmatrix}\right)$，它张成完全同一个平行四边形，只是边的列举顺序相反，而它的行列式变号成为 $-2 - 3 = -5$。对奇异矩阵 $\mathbf{B}$，我们得到 $2 \cdot 2 - 1 \cdot 4 = 0$：单位正方形被压平到从 $\mathbf{0}$ 到 $(3, 6)$ 的线段上，面积为零。

:numref:`fig_mdl-la-determinant` 对照了全部三种情形：正的行列式保持定向，负的行列式把它反过来，零行列式把正方形塌缩掉。

![对我们的三个 $2 \times 2$ 例子，行列式作为带符号面积。单位正方形（虚线）映到由各列张成的区域。(a) $\mathbf{A}$，行列式为 $5$：两列保持逆时针顺序（弯箭头）。(b) 交换了列的 $\mathbf{A}$，行列式为 $-5$：同一个平行四边形，定向反过来。(c) $\mathbf{B}$，行列式为 $0$：正方形塌缩到直线 $y = 2x$ 的一段上。幅 (c) 按 (a) 与 (b) 的一半比例绘制。](../img/mdl-la-determinant.svg)
:label:`fig_mdl-la-determinant`

底乘高给了我们平面。要走到 $n$ 维，我们需要一个 $n$ 维盒子的带符号体积。

### 一般的行列式（The Determinant in General）
:label:`subsec_mdl-determinant-general`

我们如何定义由 $n$ 列在 $\mathbb{R}^n$ 中张成的盒子的带符号体积？与其试图把形状切碎来计算高维体积，我们走一条更干净的路：写下任何带符号体积都必须满足的三条几何性质，并让这些性质唯一地确定公式。看作一个 $n \times n$ 矩阵的列 $\mathbf{a}_1, \ldots, \mathbf{a}_n$ 的函数，行列式是：

1. **多重线性（multilinear）**：在其余列保持固定时，对每一列分别是线性的。（把盒子的一条边缩放，体积就按同一个因子缩放；把一条边写成一个和，体积就相应地拆开。）
2. **交替（alternating）**：只要有两列相同，就等于零。（当两条边重合时，盒子塌缩成一块更低维的、体积为零的薄片。）
3. **归一（normalized）**：$\det \mathbf{I} = 1$。（单位立方体的体积是 $1$。）

检验我们的 $2 \times 2$ 公式 $ps - qr$ 满足这三条：它对 $(p, r)$ 和对 $(q, s)$ 都是线性的，只要 $(p, r) = (q, s)$ 它就为零，并且在 $\mathbf{I}$ 上等于 $1$。仅仅从这三条公理，立刻得到两个有力的推论：一条交换列的规则，以及一个显式公式，证明至多只有一个函数能同时满足这三条。

首先，**交换任意两列，就把行列式变号**。为了看出原因，把 $\mathbf{u} + \mathbf{w}$ 放进两个列的位置，并用多重线性展开：

$$
\begin{aligned}
0 &= \det(\ldots, \mathbf{u}+\mathbf{w}, \ldots, \mathbf{u}+\mathbf{w}, \ldots) \\
  &= \det(\ldots, \mathbf{u}, \ldots, \mathbf{u}, \ldots)
   + \det(\ldots, \mathbf{u}, \ldots, \mathbf{w}, \ldots) \\
  &\quad + \det(\ldots, \mathbf{w}, \ldots, \mathbf{u}, \ldots)
   + \det(\ldots, \mathbf{w}, \ldots, \mathbf{w}, \ldots).
\end{aligned}
$$

左边、第一项和最后一项都有两列相同，因此由交替性质它们为零。剩下的是

$$
\det(\ldots, \mathbf{u}, \ldots, \mathbf{w}, \ldots)
 = -\det(\ldots, \mathbf{w}, \ldots, \mathbf{u}, \ldots).
$$

交换盒子的两条边就把它的定向反过来，正如我们在 :numref:`fig_mdl-la-determinant` 的幅 (b) 中看到的。

其次，这三条性质完全确定一个公式。把每一列按标准基展开为 $\mathbf{a}_j = \sum_i a_{ij}\,\mathbf{e}_i$，并逐列应用多重线性。这就把 $\det\mathbf{A}$ 变成一大堆项 $a_{i_1 1} a_{i_2 2} \cdots a_{i_n n}\, \det(\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n})$ 的和，每一列 $j$ 中行指标 $i_j$ 的每一种选择都有一项。只要有两个被选中的行指标相等，这一项就由交替性质变为零。当全部 $n$ 个行指标互不相同时，列表 $\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n}$ 不过是 $\mathbf{I}$ 各列的一个重新排序，因此反复交换列就把 $\det(\mathbf{e}_{i_1}, \ldots, \mathbf{e}_{i_n})$ 化成 $\pm 1$。

在 $2 \times 2$ 的情形，列是 $\mathbf{a}_1 = p\,\mathbf{e}_1 + r\,\mathbf{e}_2$ 与 $\mathbf{a}_2 = q\,\mathbf{e}_1 + s\,\mathbf{e}_2$，展开有四项。带有重复基向量的两项掉出去，留下

$$
\det(\mathbf{a}_1, \mathbf{a}_2)
 = ps\,\det(\mathbf{e}_1, \mathbf{e}_2)
 + rq\,\det(\mathbf{e}_2, \mathbf{e}_1)
 = ps - qr,
$$

恢复了我们手工导出的带符号面积。一般地，$\det\mathbf{A}$ 是对从每一行、每一列各取一个分量的所有方式所做的一个带符号的和。用 $\sigma(j)$ 表示在第 $j$ 列中所选的行，我们就得到*置换公式*（permutation formula）：

$$
\det\mathbf{A} = \sum_{\sigma} \operatorname{sgn}(\sigma)\, a_{\sigma(1)1}\, a_{\sigma(2)2} \cdots a_{\sigma(n)n},
$$
:eqlabel:`eq_mdl-det-permutation`

其中 $\sigma$ 取遍 $\{1, \ldots, n\}$ 的全部 $n!$ 个置换，而 $\operatorname{sgn}(\sigma) = \det(\mathbf{e}_{\sigma(1)}, \ldots, \mathbf{e}_{\sigma(n)})$ 在 $\sigma$ 需要偶数次交换时为 $+1$，需要奇数次交换时为 $-1$。因为任何满足这三条公理的函数都必须等于这个公式，行列式至多只能有一个。

我们在这里不完整地证明存在性。微妙之处在于 $\operatorname{sgn}(\sigma)$ 是良好定义的（没有任何置换既能由偶数次交换构成，又能由奇数次交换构成），这是我们从 :cite:`Horn.Johnson.2012` 取来的一条标准事实。一旦有了这条奇偶性（parity）事实，这个公式就满足全部三条公理：每一项从每一列含有一个分量（给出多重线性），对 $\mathbf{I}$ 只有恒等置换（identity permutation）幸存（给出归一），而交替性质来自同一个奇偶性论证（我们省略它）。

注意，归一只在推导的最末尾才进入。这个观察给了我们一件更锐利的工具，下一小节会用到：如果 $f$ 是列的*任意*一个多重线性且交替的函数，同样的交换规则和展开都适用，把每一个因子 $f(\mathbf{e}_{\sigma(1)}, \ldots, \mathbf{e}_{\sigma(n)})$ 变成 $\operatorname{sgn}(\sigma)\,f(\mathbf{I})$。因此，

$$
f(\mathbf{A}) = f(\mathbf{I})\,\det\mathbf{A}.
$$

简言之，列的每一个多重线性交替函数，都不过是行列式的一个标量倍数。

对于小型的手工计算，把 :eqref:`eq_mdl-det-permutation` 的项按第 $1$ 列所选的行分组，就产生*余子式展开*（cofactor expansion）：每一个分量 $a_{i1}$ 乘上删去第 $i$ 行和第 $1$ 列后形成的 $(n-1) \times (n-1)$ 子矩阵（submatrix）的行列式，并乘上交替的符号 $(-1)^{i+1}$。对这个 $3 \times 3$ 矩阵

$$
\mathbf{M} = \begin{bmatrix}
2 & 1 & 0 \\
1 & 3 & 1 \\
0 & 1 & 2
\end{bmatrix},
$$

沿第一列展开，得到

$$
\begin{aligned}
\det \mathbf{M}
 &= 2 \det \begin{bmatrix} 3 & 1 \\ 1 & 2 \end{bmatrix}
  - 1 \det \begin{bmatrix} 1 & 0 \\ 1 & 2 \end{bmatrix}
  + 0 \det \begin{bmatrix} 1 & 0 \\ 3 & 1 \end{bmatrix} \\
 &= 2 \cdot 5 - 1 \cdot 2 + 0 = 8.
\end{aligned}
$$
:eqlabel:`eq_mdl-det-3x3`

因此 $\mathbf{M}$ 把 $\mathbb{R}^3$ 中的单位立方体映到一个体积为 $8$ 的盒子。

对三角矩阵，行列式戏剧性地简化：它就是对角元的乘积。在计算行列式的所有规则里，这一条是要记住的。设 $\mathbf{U}$ 是上三角（upper triangular）的，因此只要 $i > j$ 就有 $u_{ij} = 0$。在置换公式中，一个非零项必须从每一列取一个分量，并且落在互不相同的行里。从第 $1$ 列，唯一的非零分量坐在第 $1$ 行。从第 $2$ 列，第 $1$ 行已经被占用，而第 $3, \ldots, n$ 行为零，迫使我们取第 $2$ 行。继续走过各列，只有对角置换幸存，而且它需要零次交换，因此

$$
\det \mathbf{U} = u_{11} u_{22} \cdots u_{nn}.
$$

从第 $n$ 列把同一个论证倒着跑，就覆盖下三角（lower triangular）矩阵。更好的是，它推广到块。考虑一个*块上三角*（block upper triangular）矩阵 $\left(\begin{smallmatrix}\mathbf{D}_1 & *\\ \mathbf{0} & \mathbf{D}_2\end{smallmatrix}\right)$，它的方形对角块 $\mathbf{D}_1$ 与 $\mathbf{D}_2$ 本身不必是三角的。任何一个非零的置换项，都必须从 $\mathbf{D}_1$ 的行里为 $\mathbf{D}_1$ 的列选取分量，因为下面的一切都是零。这就用掉了 $\mathbf{D}_1$ 的全部行，迫使其余的列从 $\mathbf{D}_2$ 的行里选取；非对角块 $*$ 根本从不贡献。每一个幸存的置换都拆成两个块上的一对独立置换，它们的符号相乘，而这个和干净地分解：

$$
\det\begin{bmatrix}\mathbf{D}_1 & *\\ \mathbf{0} & \mathbf{D}_2\end{bmatrix}
 = \det\mathbf{D}_1\,\det\mathbf{D}_2 .
$$

:numref:`fig_mdl-la-triangular-det` 标出了每种情形下幸存的分量。

![进入行列式的分量。(a) 在一个上三角矩阵中，对角线下方的零排除了除对角置换之外的每一个置换，因此行列式是对角元的乘积。(b) 在一个块上三角矩阵中，零块把每一个幸存的置换限制在对角块 $\mathbf{D}_1$ 与 $\mathbf{D}_2$ 里。标成 $*$ 的分量从不进入。](../img/mdl-la-triangular-det.svg)
:label:`fig_mdl-la-triangular-det`

这两条规则在现代机器学习中是必不可少的，不只是在手工计算里。一个归一化流（normalizing flow）把一个简单的随机变量经由一个可逆的神经网络做变换，并且必须在每一步计算这个网络的雅可比矩阵（Jacobian）的对数行列式（log-determinant），因为变量替换要把概率密度除以局部的体积缩放因子（:numref:`subsec_mdl-change-of-variables`）。因此流被设计成每一层都有三角或块三角的雅可比矩阵：对数行列式于是化成 $n$ 个标量对数（logarithm）之和，避开一般矩阵所需的大约 $n^3/3$ 次乘加。

另一个有用的对称是，转置不改变行列式：$\det\mathbf{A}^\top = \det\mathbf{A}$。在 $\mathbf{A}^\top$ 的置换公式里，每一项是 $\operatorname{sgn}(\sigma)\prod_j a_{j\sigma(j)}$。令 $j = \sigma^{-1}(i)$，就把这个乘积改写成 $\prod_i a_{\sigma^{-1}(i)\, i}$，这是 $\mathbf{A}$ 对应于逆置换 $\sigma^{-1}$ 的那一项。因为撤销一串交换需要完全相同次数的交换，$\operatorname{sgn}(\sigma^{-1}) = \operatorname{sgn}(\sigma)$。因此两个和含有完全相同的项，这意味着关于行列式的列的每一条陈述，对行也同样成立。

带有 $n!$ 项，置换公式严格地是一件理论工具，除了极小的矩阵之外从不在数值上使用。库通过把矩阵分解成三角因子（如同 `solve`）并乘上它们的对角元来计算行列式，对任何行交换调整符号，代价大约是 $n^3/3$ 次乘加。


### 可乘性（Multiplicativity）
:label:`subsec_mdl-multiplicativity`

如果 $\mathbf{B}$ 把面积缩放 $\det\mathbf{B}$ 倍，而 $\mathbf{A}$ 把它们缩放 $\det\mathbf{A}$ 倍，那么先施加 $\mathbf{B}$ 再施加 $\mathbf{A}$，应当把面积缩放成这两个因子的乘积。让我们检验两个例子。对我们的贯穿矩阵，$\mathbf{A}^2 = \left(\begin{smallmatrix}-1 & 8\\ -4 & 7\end{smallmatrix}\right)$，它有 $\det\mathbf{A}^2 = -7 + 32 = 25 = 5^2$。对 :numref:`subsec_mdl-composition` 的那个复合，$\det(\mathbf{R}_{90}\mathbf{T}) = 0 \cdot 1 - (-1) \cdot 1 = 1$，与 $\det\mathbf{R}_{90} \cdot \det\mathbf{T} = 1 \cdot 1$ 相符。

一幅简单的铺砖图解释了为什么这一点一般应当成立。用细密的小正方形网格覆盖任意一个平面区域。因为线性映射在整个空间上作用均匀，它把每一个正方形带到一个平行四边形，其面积是原来正方形的 $|\det\mathbf{A}|$ 倍。因此，一个线性映射把*每一个*形状的面积都缩放 $|\det\mathbf{A}|$ 倍。把 $\mathbf{B}$ 作用到面积为 $V$ 的区域上，产生面积 $|\det\mathbf{B}|\,V$，再施加 $\mathbf{A}$ 就把它缩放到 $|\det\mathbf{A}|\,|\det\mathbf{B}|\,V$。因为复合 $\mathbf{A}\mathbf{B}$ 本身是单独一个线性映射，它的缩放因子必须是这个乘积。利用 :numref:`subsec_mdl-determinant-general` 中的刻画，我们可以把这个直觉变成一个三行的证明，把符号也一并处理。

**命题（行列式的可乘性）。** 对同样大小的方阵 $\mathbf{A}$ 与 $\mathbf{B}$，

$$
\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{A})\,\det(\mathbf{B}).
$$
:eqlabel:`eq_mdl-det-multiplicative`

**证明。** 固定 $\mathbf{A}$，并把 $D(\mathbf{B}) = \det(\mathbf{A}\mathbf{B})$ 看作 $\mathbf{B}$ 的列的函数。由 :numref:`subsec_mdl-composition`，$\mathbf{A}\mathbf{B}$ 的第 $j$ 列是 $\mathbf{A}\mathbf{b}_j$。因为 $\mathbf{A}$ 是线性的，而 $\det$ 是多重线性的，$D$ 对 $\mathbf{B}$ 的列是多重线性的。如果 $\mathbf{B}$ 有两列重合，$\mathbf{A}\mathbf{B}$ 的对应列也重合，因此 $D(\mathbf{B}) = 0$，而 $D$ 是交替的。列的每一个多重线性交替函数都是行列式的一个标量倍数（:numref:`subsec_mdl-determinant-general`），这就给出

$$
\det(\mathbf{A}\mathbf{B}) = D(\mathbf{B}) = D(\mathbf{I})\,\det(\mathbf{B})
 = \det(\mathbf{A})\,\det(\mathbf{B}). \qquad \blacksquare
$$

:eqref:`eq_mdl-det-multiplicative` 的四个推论在本章其余部分反复出现：

1. *行列式即使在矩阵不交换时也交换。* 因为行列式是普通的标量，$\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\,\det\mathbf{B} = \det\mathbf{B}\,\det\mathbf{A} = \det(\mathbf{B}\mathbf{A})$。对我们的旋转和剪切，$\mathbf{R}_{90}\mathbf{T} \neq \mathbf{T}\mathbf{R}_{90}$，然而两个乘积的行列式都是 $1$。
2. *相似不变性（similarity invariance）。* 对任何一个可逆矩阵 $\mathbf{V}$，把推论 1 用到因子 $\mathbf{V}\mathbf{A}$ 与 $\mathbf{V}^{-1}$ 上，得到 $\det(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \det(\mathbf{V}^{-1}\mathbf{V}\mathbf{A}) = \det\mathbf{A}$。矩阵 $\mathbf{V}\mathbf{A}\mathbf{V}^{-1}$ 不过是映射 $\mathbf{A}$ 写在以 $\mathbf{V}^{-1}$ 的列为轴的坐标系里，而更换坐标不能改变体积缩放因子。
3. *逆。* 若 $\mathbf{A}$ 可逆，令 $\mathbf{B} = \mathbf{A}^{-1}$，得到 $\det\mathbf{A}\,\det\mathbf{A}^{-1} = \det\mathbf{I} = 1$。因此每一个可逆矩阵都满足 $\det\mathbf{A} \neq 0$，并且 $\det\mathbf{A}^{-1} = 1/\det\mathbf{A}$（对我们的贯穿矩阵，$1/5 = 0.2$）。
4. *正交矩阵。* 把可乘性与 $\det\mathbf{Q}^\top = \det\mathbf{Q}$ 用到 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ 上，得到

   $$
   \det(\mathbf{Q})^2 = \det(\mathbf{Q}^\top)\det(\mathbf{Q})
    = \det(\mathbf{Q}^\top\mathbf{Q}) = \det(\mathbf{I}) = 1,
   $$

   因此 $\det\mathbf{Q} = \pm 1$。刚体运动从不改变体积，而这个符号在平面上把保持定向的旋转（$\det = +1$）与反转定向的反射（$\det = -1$）区分开（:numref:`subsec_mdl-orthogonal-matrices`）。

### 可逆性与行列式（Invertibility and the Determinant）
:label:`subsec_mdl-invertibility-determinant`

行列式给 :numref:`subsec_mdl-inverses` 的可逆性定理加上第五个等价条件，而且它是唯一一个表达成单独一个数的条件。在二维中，这个等价是直接的：带符号面积 $ps - qr$ 为零，当且仅当两列落在同一条过原点的直线上（或者其中一列是 $\mathbf{0}$），也就是说，当且仅当这两列线性相关。在每一个维度中都是如此。

**命题（可逆性与行列式）。** 一个 $n \times n$ 矩阵 $\mathbf{A}$ 可逆，当且仅当 $\det\mathbf{A} \neq 0$。等价地，$\det\mathbf{A} = 0$ 当且仅当 $\mathbf{A}$ 的列线性相关。

**证明。** 若 $\mathbf{A}$ 可逆，则由可乘性的推论 3 有 $\det\mathbf{A}\,\det\mathbf{A}^{-1} = 1$，因此 $\det\mathbf{A} \neq 0$。反过来，假设 $\mathbf{A}$ 不可逆。由 :numref:`subsec_mdl-inverses` 中的命题，它的列线性相关，因此某一列是其余列的一个组合：$\mathbf{a}_j = \sum_{i \neq j} c_i\mathbf{a}_i$。用多重线性把第 $j$ 列展开，得到 $\det\mathbf{A} = \sum_{i \neq j} c_i\det(\ldots, \mathbf{a}_i, \ldots)$，其中 $\mathbf{a}_i$ 现在既出现在位置 $i$，又出现在位置 $j$。每一项都有两列相同，因此由交替性质变为零。$\blacksquare$

对我们的贯穿矩阵，$\det\mathbf{A} = 5 \neq 0$ 证明了可逆性；对 $\mathbf{B}$，$\det\mathbf{B} = 0$ 确认了奇异性。然而要记住这条定理*不*承诺什么：一个非零的行列式保证 $\mathbf{A}^{-1}$ 在数学上存在，而不是保证它在数值上可以安全地计算（:numref:`subsec_mdl-det-limits`）。

### 分块矩阵与低秩更新（Block Matrices and Low-Rank Updates）
:label:`subsec_mdl-block-matrices`

我们常常已经知道一个矩阵的某一部分的逆：某一块的逆，或者这个矩阵在一次小改动之前的逆。我们能把它重新用上吗？答案来自消元的单独一步，只是作用在块上而不是数上。把一个方阵 $\mathbf{M}$ 分成四块 $\mathbf{M}_{11}$、$\mathbf{M}_{12}$、$\mathbf{M}_{21}$ 和 $\mathbf{M}_{22}$，其中 $\mathbf{M}_{11}$ 是方的并且可逆。从第二块行减去第一块行的 $\mathbf{M}_{21}\mathbf{M}_{11}^{-1}$ 倍，就清掉左下块，而在列上做同一步就清掉右上块。写成一个乘积，这就是

$$
\begin{bmatrix}\mathbf{M}_{11} & \mathbf{M}_{12}\\ \mathbf{M}_{21} & \mathbf{M}_{22}\end{bmatrix}
 = \begin{bmatrix}\mathbf{I} & \mathbf{0}\\ \mathbf{M}_{21}\mathbf{M}_{11}^{-1} & \mathbf{I}\end{bmatrix}
   \begin{bmatrix}\mathbf{M}_{11} & \mathbf{0}\\ \mathbf{0} & \mathbf{S}\end{bmatrix}
   \begin{bmatrix}\mathbf{I} & \mathbf{M}_{11}^{-1}\mathbf{M}_{12}\\ \mathbf{0} & \mathbf{I}\end{bmatrix},
 \qquad \mathbf{S} = \mathbf{M}_{22} - \mathbf{M}_{21}\mathbf{M}_{11}^{-1}\mathbf{M}_{12},
$$
:eqlabel:`eq_mdl-block-ldu`

把三个因子乘开就确认了这一点。矩阵 $\mathbf{S}$ 是 $\mathbf{M}_{11}$ 的 *Schur 补*（Schur complement）：一旦第一块被消掉，它就是 $\mathbf{M}_{22}$ 所剩下的。对我们的贯穿矩阵，块是 $1 \times 1$ 的，$\mathbf{S} = 3 - (-1) \cdot 1^{-1} \cdot 2 = 5$。

两个外侧因子都是对角线上为 $1$ 的三角矩阵，因此每一个的行列式都是 $1$。可乘性与分块规则于是给出 $\det\mathbf{M} = \det\mathbf{M}_{11}\,\det\mathbf{S}$（在这个例子里是 $1 \cdot 5$），并且 $\mathbf{M}$ 可逆当且仅当 $\mathbf{S}$ 可逆。一个外侧因子的逆，是把它的非对角块变号。因此按相反的顺序把三个因子求逆，得到

$$
\mathbf{M}^{-1}
 = \begin{bmatrix}\mathbf{I} & -\mathbf{M}_{11}^{-1}\mathbf{M}_{12}\\ \mathbf{0} & \mathbf{I}\end{bmatrix}
   \begin{bmatrix}\mathbf{M}_{11}^{-1} & \mathbf{0}\\ \mathbf{0} & \mathbf{S}^{-1}\end{bmatrix}
   \begin{bmatrix}\mathbf{I} & \mathbf{0}\\ -\mathbf{M}_{21}\mathbf{M}_{11}^{-1} & \mathbf{I}\end{bmatrix}.
$$
:eqlabel:`eq_mdl-block-inverse`

$\mathbf{M}^{-1}$ 的右下块就是 $\mathbf{S}^{-1}$，左上块是 $\mathbf{M}_{11}^{-1} + \mathbf{M}_{11}^{-1}\mathbf{M}_{12}\mathbf{S}^{-1}\mathbf{M}_{21}\mathbf{M}_{11}^{-1}$。然而没有任何东西迫使我们从左上角开始。先消掉 $\mathbf{M}_{22}$，就把各块的角色对换，而 $\mathbf{M}^{-1}$ 的左上块于是表现为另一个 Schur 补的逆，即 $\mathbf{M}_{11} - \mathbf{M}_{12}\mathbf{M}_{22}^{-1}\mathbf{M}_{21}$。那个矩阵会作为高斯的条件协方差（conditional covariance）在 :numref:`subsec_mdl-mvn-conditioning` 中回来。

左上块的两个表达式必须一致，而这出人意料地有用。假设我们对一个 $n \times n$ 矩阵 $\mathbf{A}$ 已经知道 $\mathbf{A}^{-1}$，然后 $\mathbf{A}$ 改变了一个秩为 $k$ 的矩阵，我们把它写成 $\mathbf{U}\mathbf{W}^\top$，其中 $\mathbf{U}, \mathbf{W} \in \mathbb{R}^{n \times k}$。选取各块 $\mathbf{M}_{11} = \mathbf{A}$，$\mathbf{M}_{12} = -\mathbf{U}$，$\mathbf{M}_{21} = \mathbf{W}^\top$，以及 $\mathbf{M}_{22} = \mathbf{I}_k$。一个 Schur 补于是是 $\mathbf{A} + \mathbf{U}\mathbf{W}^\top$，另一个是 $k \times k$ 矩阵 $\mathbf{I}_k + \mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U}$。令两个左上块相等，就得到 *Woodbury 恒等式*（Woodbury identity）

$$
(\mathbf{A} + \mathbf{U}\mathbf{W}^\top)^{-1}
 = \mathbf{A}^{-1} - \mathbf{A}^{-1}\mathbf{U}\,
   (\mathbf{I}_k + \mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U})^{-1}\,
   \mathbf{W}^\top\mathbf{A}^{-1}.
$$
:eqlabel:`eq_mdl-woodbury`

矩阵中一个秩为 $k$ 的改变，把它的逆改变一个秩至多为 $k$ 的矩阵，而找出这个改变只需要一个 $k \times k$ 的逆。手里有了 $\mathbf{A}^{-1}$，这次更新的代价是 $n^2k$ 这个量级的乘加，而不是重新求逆的 $n^3$。当 $\mathbf{A}$ 是对角的时候，用 $\mathbf{A} + \mathbf{U}\mathbf{W}^\top$ 求解一个方程组的代价只是 $nk^2$ 这个量级。两次消元还给出 $\det\mathbf{M}$ 的两个表达式，从而 $\det(\mathbf{A} + \mathbf{U}\mathbf{W}^\top) = \det\mathbf{A}\,\det(\mathbf{I}_k + \mathbf{W}^\top\mathbf{A}^{-1}\mathbf{U})$。对 $k = 1$，里面的那个逆是一次除法，而这个恒等式称为 *Sherman–Morrison 公式*（Sherman–Morrison formula）：

$$
(\mathbf{A} + \mathbf{u}\mathbf{w}^\top)^{-1}
 = \mathbf{A}^{-1} - \frac{\mathbf{A}^{-1}\mathbf{u}\,\mathbf{w}^\top\mathbf{A}^{-1}}
   {1 + \mathbf{w}^\top\mathbf{A}^{-1}\mathbf{u}}.
$$
:eqlabel:`eq_mdl-sherman-morrison`

这个公式就是一次最小二乘拟合能够一次吸收或丢掉一个样本的原因：每一个样本都把 $\mathbf{X}^\top\mathbf{X}$ 改变一个秩一的项。练习 :exref:`ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update` 把行列式和逆都用到一个归一化流上。

### 行列式的限度（Limits of the Determinant）
:label:`subsec_mdl-det-limits`

知道 $\det\mathbf{A} \neq 0$，告诉我们一个矩阵可以被求逆，但它对这个矩阵离塌缩空间有多*近*、或者沿着哪些方向，什么也没说。两个鲜明的例子从相反的极端说明这一点。第一，缩放后的单位矩阵 $0.1\,\mathbf{I}_{400}$ 是一个矩阵所能有的最规矩的样子，逆是 $10\,\mathbf{I}_{400}$，然而它的行列式 $10^{-400}$ 小到在最小的正双精度浮点数之下发生下溢（underflow）。第二，极端的剪切 $\left(\begin{smallmatrix}1 & 10^8\\ 0 & 1\end{smallmatrix}\right)$ 的行列式是 $1$，然而把它的左下分量只改 $10^{-8}$ 就使它成为奇异（:exref:`ex_mdl-geometry-linear-algebraic-ops-det-near-singular`）。

下面我们计算这两个行列式（对第一个使用 `slogdet`，以便安全地得到它的符号和对数幅度），以及这个剪切的奇异值。在运行这个单元格之前，猜一猜 NumPy 会给*未改动*的剪切报告怎样的秩。

```{.python .input #mdl-linear-maps-limits-of-the-determinant}
sign, logdet = np.linalg.slogdet(0.1 * np.eye(400))
print(np.linalg.det(0.1 * np.eye(400)), sign, logdet)
shear = np.array([[1.0, 1e8], [0.0, 1.0]])
print(np.linalg.det(shear), np.linalg.matrix_rank(shear),
      np.linalg.svd(shear, compute_uv=False))
shear[1, 0] = 1e-8
print(np.linalg.det(shear), np.linalg.matrix_rank(shear))
```

正如预期，对 $0.1\,\mathbf{I}_{400}$ 做 `det` 会下溢成 `0.0`，而 `slogdet` 毫不费力地算出 $400 \ln 0.1 \approx -921.03$。未改动的剪切的行列式是 $1$，扰动后的剪切的行列式在舍入意义下是 $0$，然而 `matrix_rank` 对*两者*都报告秩 $1$。在精确算术中，未改动的剪切的秩是 $2$，但它的两个奇异值大约是 $10^8$ 和 $10^{-8}$。一旦一个奇异值落到最大奇异值乘以矩阵大小再乘以机器精度之下，NumPy 就把它当成零，这里是 $10^8 \cdot 2 \cdot 2.2 \cdot 10^{-16} \approx 4 \cdot 10^{-8}$。即使这个剪切的分量被精确地存储，大小为 $10^8$ 的数上的浮点算术也会引入大约 $10^{-8}$ 的舍入误差，因此在数值上这个剪切与一个奇异矩阵无法区分。

单独一个数根本无法刻画一个矩阵如何沿着不同方向拉伸和压缩空间。要看见那些方向，我们需要特征值和奇异值。对我们的贯穿矩阵 $\mathbf{A}$，特征值是 $2 \pm i$，它们的乘积是 $5 = \det\mathbf{A}$（:numref:`sec_mdl-eigendecompositions`），而奇异值大约是 $3.618$ 和 $1.382$，它们的乘积是 $5 = |\det\mathbf{A}|$（:numref:`sec_mdl-svd-low-rank`）。事实上，对每一个方阵，行列式都是它的特征值的乘积（按重数（multiplicity）计算，包括复共轭对），而 $|\det\mathbf{A}|$ 是它的奇异值的乘积。度量一个矩阵离塌缩空间有多近的，是最大奇异值与最小奇异值的*比值*，而不是行列式，找出那些方向性的因子是我们的下一件事。

## 小结

一个矩阵是一个由它的列完全确定的线性映射，这些列记录标准坐标轴落到哪里，而矩阵乘法不过是从右向左读的线性映射的复合。Einstein 记号和 `einsum` 用单独一条指标规则，把点积、矩阵乘积、迹，以及 Transformer 注意力这类多轴张量缩并统一起来。

每一个 $m \times n$ 矩阵都定义一个可达输出的列空间，以及一个被送到零的输入的零空间，二者由秩–零化度定理 $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$ 联系起来：一个 $256 \times 784$ 的层必然抹掉至少 $528$ 个输入维。对一个方阵，列线性无关、零空间平凡、满秩、行列式非零、以及存在逆，全都等价。行列式度量一个映射缩放体积的带符号因子；它在复合下相乘，并且对任何一个三角矩阵等于对角元的乘积。分块消元的一步产生 Schur 补，它给出分块矩阵的行列式和逆，并经由 Woodbury 恒等式给出一个矩阵在低秩改变之后的逆。尽管如此，一个非零的行列式虽然保证逆存在，却不能告诉我们一个矩阵离奇异有多近，这个问题直接通向特征值和奇异值。

## 练习

1. **保持角度的映射。** 把每一个嵌入向量用同一个正交矩阵旋转，所有余弦相似度都不变。本题找出具有这个性质的每一个线性映射。
    1. 找出方阵 $\mathbf{A}$ 的列上的条件，使得 $\mathbf{A}\mathbf{e}_1$ 与 $\mathbf{A}\mathbf{e}_2$ 正交。证明 $\mathbf{A} = \operatorname{diag}(1, 10)$ 满足它，但改变了 $(1, 1)$ 与 $(1, -1)$ 之间的角度。
    1. 假设一个可逆的 $\mathbf{A}$ 保持每一对非零向量之间的角度。把这一点用到 $\mathbf{e}_i, \mathbf{e}_j$ 以及 $\mathbf{e}_i + \mathbf{e}_j, \mathbf{e}_i - \mathbf{e}_j$（$i \neq j$）上，证明对某个 $c > 0$ 有 $\mathbf{A}^\top\mathbf{A} = c^2\mathbf{I}$，从而 $\mathbf{A} = c\mathbf{Q}$，其中 $\mathbf{Q}$ 正交。反过来，证明每一个这样的矩阵都保持全部余弦相似度。
    1. 反过来假设对每一个 $\mathbf{x}$ 有 $\|\mathbf{A}\mathbf{x}\| = \|\mathbf{x}\|$。展开 $\|\mathbf{x} + \mathbf{y}\|^2$ 与 $\|\mathbf{x} - \mathbf{y}\|^2$，证明 $\mathbf{A}$ 保持每一个点积，并推出 $\mathbf{A}$ 是正交的。
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-angle-preserving`

1. **乘积的秩。** 一个线性自编码器（autoencoder）把一个 $d$ 维输入送过一个宽度为 $k < d$ 的隐藏层，$\mathbf{x} \mapsto \mathbf{W}_2\mathbf{W}_1\mathbf{x}$，其中 $\mathbf{W}_1 \in \mathbb{R}^{k \times d}$，$\mathbf{W}_2 \in \mathbb{R}^{d \times k}$。
    1. 设 $\mathbf{A}$ 是一个 $m \times n$ 矩阵，$\mathbf{B}$ 是一个 $n \times p$ 矩阵。证明 $\mathbf{A}\mathbf{B}$ 的列空间含于 $\mathbf{A}$ 的列空间，并且 $\mathbf{B}$ 的零空间含于 $\mathbf{A}\mathbf{B}$ 的零空间。用第一条事实，以及秩–零化度与第二条事实，证明 $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le \min(\operatorname{rank}\mathbf{A}, \operatorname{rank}\mathbf{B})$。
    1. 推出 $\mathbf{W}_2\mathbf{W}_1$ 的秩至多为 $k$。它的零空间可能的最小维数是多少？在怎样一个最大维数的子空间上，这个自编码器把每一个输入都精确地重建出来？
    1. 构造一个 $2 \times 3$ 矩阵和一个 $3 \times 2$ 矩阵，二者的秩都是二，而它们的 $2 \times 2$ 乘积的秩是一。
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-rank-of-product`

1. **与一个旋转交换的矩阵。** 矩阵乘积一般不交换。本题找出对 $\mathbf{R}_{90}$ 的例外。
    1. 找出所有满足 $\mathbf{X}\mathbf{R}_{90} = \mathbf{R}_{90}\mathbf{X}$ 的 $2 \times 2$ 矩阵 $\mathbf{X}$，并证明它们是 $\left(\begin{smallmatrix}p & -q\\ q & p\end{smallmatrix}\right) = p\mathbf{I} + q\mathbf{R}_{90}$。
    1. 利用 $\mathbf{R}_{90}^2 = -\mathbf{I}$，证明 $(p\mathbf{I} + q\mathbf{R}_{90})(r\mathbf{I} + s\mathbf{R}_{90}) = (pr - qs)\,\mathbf{I} + (ps + qr)\,\mathbf{R}_{90}$，因此这些矩阵像复数 $p + qi$ 那样相乘。
    1. 对 $(p, q) \neq (0, 0)$，证明 $p\mathbf{I} + q\mathbf{R}_{90} = \sqrt{p^2 + q^2}\,\mathbf{R}_\phi$，其中角度 $\phi$ 满足 $(\cos\phi, \sin\phi) = (p, q)/\sqrt{p^2 + q^2}$，这是一个缩放后的旋转。计算它的行列式，并推出除非 $p = q = 0$，它都是可逆的。
    1. 贯穿矩阵 $\mathbf{A}$ 与 $\mathbf{R}_{90}$ 交换吗？把两个乘积都算出来。
   :exlabel:`ex_mdl-linear-maps-commute-rotation`

1. **Householder 反射。** 设 $\mathbf{u}$ 是 $\mathbb{R}^n$ 中的一个单位向量，$\mathbf{H} = \mathbf{I} - 2\mathbf{u}\mathbf{u}^\top$。
    1. 证明 $\mathbf{H}$ 是对称且正交的，$\mathbf{H}\mathbf{u} = -\mathbf{u}$，并且对每一个垂直于 $\mathbf{u}$ 的 $\mathbf{x}$ 有 $\mathbf{H}\mathbf{x} = \mathbf{x}$，因此 $\mathbf{H}$ 是关于以 $\mathbf{u}$ 为法向量的超平面的反射。
    1. 把 $\mathbf{H} = \mathbf{I} - 2\mathbf{P}$ 写成 $\mathbf{P} = \mathbf{u}\mathbf{u}^\top$，并用 :numref:`sec_mdl-geometry-linear-algebraic-ops` 中到 $\mathbf{u}$ 上的投影（projection）解释这个公式：$\mathbf{x} - 2\mathbf{P}\mathbf{x}$ 对 $\mathbf{x}$ 沿 $\mathbf{u}$ 的分量做了什么？
    1. 证明 $\det\mathbf{H} = -1$。把 $\mathbf{u}$ 扩充成一组标准正交基，即一个正交矩阵 $\mathbf{Q} = [\mathbf{u}\ \mathbf{q}_2 \cdots \mathbf{q}_n]$ 的列，计算 $\mathbf{Q}^\top\mathbf{H}\mathbf{Q}$，并用可乘性。
    1. 找出把 $(3, 4)$ 送到 $(5, 0)$ 的那个反射的单位向量 $\mathbf{u}$（提示：$\mathbf{u}$ 平行于 $(3, 4) - (5, 0)$），写下 $\mathbf{H}$，并检验 $\det\mathbf{H} = -1$。这种反射逐列施加，就是库把一个矩阵分解成一个正交因子和一个三角因子的方式。
   :exlabel:`ex_mdl-linear-maps-householder`

1. [code] **行列式与近奇异。** 一个方阵可逆，当且仅当它的行列式非零。行列式的大小在多大程度上度量一个矩阵离奇异有多近？
    1. 用多重线性证明，对一个 $n \times n$ 矩阵 $\mathbf{A}$ 和一个标量 $c$ 有 $\det(c\mathbf{A}) = c^n\det\mathbf{A}$，并对 :eqref:`eq_mdl-det-3x3` 的矩阵 $\mathbf{M}$ 在 $c = 2$ 时用代码检验这个恒等式。
    1. 对 $n = 20$、$100$ 和 $1000$，抽取一个 $n \times n$ 的下三角矩阵，在对角线上和对角线下方放独立的标准高斯分量。把 `np.linalg.slogdet` 返回的对数，与对角元绝对值的对数之和比较，三角规则使后者在舍入意义下是精确的。从哪个 $n$ 起二者开始不一致，在 $n = 1000$ 时差多少？对 $n = 20$ 和 $n = 100$ 计算 `np.linalg.cond`，并解释这个失败。（这个例程并不知道矩阵是三角的。它像对任何其他矩阵一样，用带行交换的分解来处理它。）
    1. 正文说，把剪切 $\left(\begin{smallmatrix}1 & 10^8\\ 0 & 1\end{smallmatrix}\right)$ 的左下分量改变 $10^{-8}$ 就使它奇异。验证这一点，并证明对单独一个分量的任何更小的改变都做不到。
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-det-near-singular`

1. **秩一更新的行列式。** ● 一个*平面流*（planar flow） :cite:`rezende2015variational` 把 $\mathbf{z} \in \mathbb{R}^d$ 变换为 $f(\mathbf{z}) = \mathbf{z} + \mathbf{u}\,h(\mathbf{w}\cdot\mathbf{z} + b)$，其中 $\mathbf{u}, \mathbf{w}$ 是向量，$b$ 是标量，$h$ 是一个标量非线性。计算 $f(\mathbf{z})$ 的密度需要雅可比矩阵 $\mathbf{I} + h'(\mathbf{w}\cdot\mathbf{z} + b)\,\mathbf{u}\mathbf{w}^\top$ 的行列式。
    1. 用多重线性和交替性质证明，对 $n \ge 2$ 的 $n \times n$ 矩阵有 $\det(\mathbf{u}\mathbf{w}^\top) = 0$。
    1. 验证这两个分解
       $$\begin{aligned}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{w}^\top & 1\end{bmatrix} &= \begin{bmatrix}\mathbf{I} & \mathbf{0}\\ \mathbf{w}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{0}^\top & 1 + \mathbf{w}\cdot\mathbf{u}\end{bmatrix} \\ &= \begin{bmatrix}\mathbf{I} & -\mathbf{u}\\ \mathbf{0}^\top & 1\end{bmatrix}\begin{bmatrix}\mathbf{I} + \mathbf{u}\mathbf{w}^\top & \mathbf{0}\\ \mathbf{w}^\top & 1\end{bmatrix}.\end{aligned}$$
       用置换公式 :eqref:`eq_mdl-det-permutation` 证明，最后一列是 $\mathbf{e}_{n+1}$ 的矩阵，其行列式等于它的左上 $n \times n$ 块的行列式。由 :eqref:`eq_mdl-det-multiplicative` 和三角规则推出 $\det(\mathbf{I} + \mathbf{u}\mathbf{w}^\top) = 1 + \mathbf{w}\cdot\mathbf{u}$。
    1. 写出一个平面流的雅可比行列式的绝对值的对数，并把计算它的代价与一个一般 $d \times d$ 行列式的代价比较。对 $h = \tanh$，哪些 $\mathbf{u}\cdot\mathbf{w}$ 的值使雅可比矩阵在每一个 $\mathbf{z}$ 处都可逆？
    1. 用 Sherman–Morrison 公式 :eqref:`eq_mdl-sherman-morrison` 写出雅可比矩阵 $\mathbf{I} + c\,\mathbf{u}\mathbf{w}^\top$ 的逆，其中 $c = h'(\mathbf{w}\cdot\mathbf{z} + b)$。检验这个公式在行列式为零的那些 $c$ 值上同样失效，并数一数把这个逆作用到一个向量上需要多少次乘加。这个逆雅可比并不把 $f$ 本身求逆：证明从 $f(\mathbf{z})$ 恢复 $\mathbf{z}$ 归结为对 $\mathbf{w}\cdot\mathbf{z}$ 解一个标量方程。
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-det-rank-one-update`

1. [code] **注意力的 Einstein 求和。** 设查询、键和值（value）张量的形状分别是 $(n_b, n_h, n_q, d_h)$、$(n_b, n_h, n_k, d_h)$ 和 $(n_b, n_h, n_k, d_h)$。
    1. 为得分 $s_{bhit} = \sum_j q_{bhij}k_{bhtj}$ 以及值的加权和 $o_{bhij} = \sum_t p_{bhit}\,v_{bhtj}$ 写下 `einsum` 字符串，其中 $p_{bhit}$ 是注意力权重，并用带 `swapaxes` 的 `@` 检验二者。
    1. 把每一次缩并的乘加数写成各维大小的乘积。把它们与把一个 $d_h \times d_h$ 线性映射作用到每一个查询上的乘加数比较，并找出得分的代价开始更大的那个键的个数 $n_k$。
    1. 对一个随机的 $3 \times 5$ 矩阵，把 $\operatorname{tr}(\mathbf{A}^\top\mathbf{A})$、$\operatorname{tr}(\mathbf{A}\mathbf{A}^\top)$ 和 $\sum_{ij} a_{ij}^2$ 各写成一个 `einsum`，并检验它们一致。两个等式中哪一个是 :eqref:`eq_mdl-trace-cyclic` 的一个实例，另一个为什么成立？
   :exlabel:`ex_mdl-linear-maps-einsum-attention`

:begin_tab:`mxnet`
:end_tab:

:begin_tab:`pytorch`
:end_tab:

:begin_tab:`tensorflow`
:end_tab:

:begin_tab:`jax`
:end_tab:

[讨论](https://d2l.discourse.group/t/36855)


<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §33.2]{.kicker}

矩阵作为线性映射（Matrices as Linear Maps）<br>**列的几何 · 复合与 einsum · 秩–零化度 · 可逆性 · 行列式与体积缩放**
:::
:::

::: {.slide title="线性层何时毁掉信息（When Does a Linear Layer Destroy Information?）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **从行到列：** 按行读 $\mathbf{A}\mathbf{x}$ 看到的是 $m$ 次超平面检验，按列读看到的是输入坐标轴落到哪里。
- **维数瓶颈：** 一个 $256 \times 784$ 的 Fashion-MNIST 层输出的数比它接收的少，至少把 $784 - 256 = 528$ 个方向塌缩到零。
- **可逆与奇异：** 贯穿矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 是可逆的，而 $\mathbf{B} = \left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$ 把 $(1, 1)$ 和 $(0, 3)$ 合并到 $(3, 6)$ 上。
:::

::: {.col .fig .big}
@fig:ch33-la-row-vs-col-view
:::
:::
:::

::: {.slide title="列是坐标轴的像（Columns Are the Images of the Coordinate Axes）"}
[列的几何]{.kicker}

::: {.cols .vc}
::: {.col}
- **在基向量上的作用：** 写下 $\mathbf{x} = x\mathbf{e}_1 + y\mathbf{e}_2$，就看出 $\mathbf{A}\mathbf{x}$ 是 $\mathbf{A}$ 各列的一个加权组合：
  $$\mathbf{A}\mathbf{x} = x\,\mathbf{A}\mathbf{e}_1 + y\,\mathbf{A}\mathbf{e}_2$$
- **贯穿矩阵 $\mathbf{A}$：** 第 1 列是 $\mathbf{A}\mathbf{e}_1 = (1, -1)$，第 2 列是 $\mathbf{A}\mathbf{e}_2 = (2, 3)$，因此 $\mathbf{v} = (2, -1)$ 映到 $2(1, -1) - (2, 3) = (0, -5)$。
- **网格得以保持：** 因为 $\mathbf{A}(\alpha\mathbf{x} + \beta\mathbf{y}) = \alpha\mathbf{A}\mathbf{x} + \beta\mathbf{A}\mathbf{y}$，直线仍是直线，原点保持不动（$\mathbf{A}\mathbf{0} = \mathbf{0}$），单位正方形映到一个平行四边形。
:::

::: {.col .fig}
![](../img/mdl-la-linear-map.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="单位正方形上的六种几何作用（Six Geometric Actions on the Unit Square）"}
[线性映射一览]{.kicker}

::: {.cols .vc}
::: {.col}
- **满秩与秩亏的映射：** 缩放、旋转 $\mathbf{R}_{90} = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$、剪切 $\mathbf{T} = \left(\begin{smallmatrix}1&1\\0&1\end{smallmatrix}\right)$ 和反射把单位正方形映到一个二维平行四边形，而投影 (e) 和相关的列 (f) 把整个平面压到一条一维直线上。
- **仿射层（$\mathbf{W}\mathbf{x} + \mathbf{b}$）：** 一个非零的偏置平移移动原点（$\mathbf{0} \mapsto \mathbf{b}$），使仿射层成为先做线性映射、再做一次平移。
:::

::: {.col .fig}
![](../img/mdl-la-map-gallery.svg){width=100%}
:::
:::
:::

::: {.slide title="矩阵乘法就是映射的复合（Matrix Multiplication Is Map Composition）"}
[复合]{.kicker}

::: {.cols .vc}
::: {.col}
- **从右到左的复合：** 对 $\mathbf{v}$ 先施加 $\mathbf{B}$、再施加 $\mathbf{A}$，等于施加乘积 $\mathbf{A}\mathbf{B}$，它的第 $j$ 列是 $\mathbf{A}\mathbf{b}_j$：
  $$\bigl(\mathbf{A}(\mathbf{B}\mathbf{v})\bigr)_i = \sum_k \Bigl(\sum_j a_{ij} b_{jk}\Bigr) v_k = \bigl((\mathbf{A}\mathbf{B})\mathbf{v}\bigr)_i$$
- **顺序有关系（$\mathbf{R}_{90}\mathbf{T} \neq \mathbf{T}\mathbf{R}_{90}$）：** 先剪切再旋转把 $\mathbf{e}_1 \mapsto (0, 1)$，而先旋转再剪切把 $\mathbf{e}_1 \mapsto (1, 1)$。
- **结合性：** $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$ 自动成立，因为函数复合是结合的。
:::

::: {.col .fig}
![](../img/mdl-la-composition.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="正交矩阵保持长度和角度（Orthogonal Matrices Preserve Lengths and Angles）"}
[刚体运动]{.kicker}

::: {.cols .vc}
::: {.col}
- **标准正交的列（$\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$）：** 方阵 $\mathbf{Q}$ 保持点积 $(\mathbf{Q}\mathbf{x})\cdot(\mathbf{Q}\mathbf{y}) = \mathbf{x}^\top\mathbf{Q}^\top\mathbf{Q}\mathbf{y} = \mathbf{x}\cdot\mathbf{y}$、长度和角度。
- **双侧逆（$\mathbf{Q}^{-1} = \mathbf{Q}^\top$）：** 在 $\mathbb{R}^2$ 中，只有旋转 $\mathbf{R}_\phi$ 和反射是正交的。
- **等长是必不可少的：** $\operatorname{diag}(1, 10)$ 的列互相垂直，却把 $90^\circ$ 弯成 $169^\circ$。
:::

::: {.col .fig .big}
@fig:ch33-la-orthogonal-isometry
:::
:::
:::

::: {.slide title="Einstein 求和统一张量缩并（Einstein Summation Unifies Tensor Contractions）"}
[指标记号]{.kicker}

::: {.cols .vc}
::: {.col}
- **每一种乘积的同一条规则：** 把分量相乘，并对 `->` 之后省掉的指标求和。
- **迹的循环不变性：** $\operatorname{tr}(\mathbf{A}\mathbf{B}) = \sum_{i,j} a_{ij}b_{ji} = \operatorname{tr}(\mathbf{B}\mathbf{A})$，因此 $\operatorname{tr}(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \operatorname{tr}(\mathbf{A})$。

@geometry-linear-algebraic-ops-expressing-in-code-2
:::

::: {.col .fig}
@fig:ch33-la-einsum-unification
:::
:::
:::

::: {.slide title="用 einsum 做多头注意力的缩并（Multi-Head Attention Contractions With einsum）"}
[指标记号的实践]{.kicker}

::: {.cols .vc}
::: {.col}
- **点名保留的轴与求和的轴：** `'bhij,bhtj->bhit'` 保留批量 $b$、头 $h$、查询 $i$、键 $t$，并对特征宽度 $j$ 求和。
- **缩并顺序的陷阱：** 计算 $\mathbf{A}(\mathbf{B}\mathbf{v})$ 需要 $2n^2$ 次运算，而 $(\mathbf{A}\mathbf{B})\mathbf{v}$ 需要 $n^3$ 次。

@mdl-linear-maps-tensors-and-einstein-summation-1
:::

::: {.col .fig}
@fig:ch33-la-einsum-attention
:::
:::
:::

::: {.slide title="矩阵的列空间与零空间（Column Space and Null Space of a Matrix）"}
[基本子空间]{.kicker}

::: {.cols .vc}
::: {.col}
- **列空间（$\operatorname{col}\mathbf{A} \subseteq \mathbb{R}^m$）：** $\mathbf{A}$ 各列的张成，也就是可达输出的精确集合 $\{\mathbf{A}\mathbf{x} : \mathbf{x} \in \mathbb{R}^n\}$。
- **零空间 / 核（$\ker\mathbf{A} \subseteq \mathbb{R}^n$）：** 被压到零的输入所成的子空间，$\{\mathbf{x} \in \mathbb{R}^n : \mathbf{A}\mathbf{x} = \mathbf{0}\}$，由所有与 $\mathbf{A}$ 的每一行都正交的向量组成。
- **奇异矩阵的例子 $\mathbf{B} = \left(\begin{smallmatrix}2&1\\4&2\end{smallmatrix}\right)$：** 因为 $\mathbf{b}_1 = 2\mathbf{b}_2$，$\operatorname{col}\mathbf{B}$ 是直线 $y = 2x$，而 $\ker\mathbf{B}$ 是过 $(1, -2)$ 的直线：输入 $(1, 1)$ 与 $(0, 3)$ 相差 $(1, -2)$，并在 $(3, 6)$ 处相撞。
:::

::: {.col .fig}
![](../img/mdl-la-null-collapse.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="秩–零化度定理：维数守恒（The Rank–Nullity Theorem: Dimension Conservation）"}
[秩与维数]{.kicker}

::: {.cols .vc}
::: {.col}
- **维数守恒：** 对每一个 $\mathbf{A} \in \mathbb{R}^{m \times n}$，$\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$。
- **用基的扩充来证明：** 把 $\ker\mathbf{A}$ 的一组基 $\mathbf{w}_1, \ldots, \mathbf{w}_k$ 用 $\mathbf{u}_1, \ldots, \mathbf{u}_{n-k}$ 扩充，就得到张成 $\operatorname{col}\mathbf{A}$ 的线性无关的像 $\mathbf{A}\mathbf{u}_i$。
- **瓶颈层：** 一个 $256 \times 784$ 的层有 $\operatorname{rank}\mathbf{A} \le 256$，迫使 $\dim\ker\mathbf{A} \ge 528$。
:::

::: {.col .fig .big}
@fig:ch33-la-rank-nullity-split
:::
:::
:::

::: {.slide title="行秩等于列秩，以及瓶颈因子（Row Rank Equals Column Rank & Bottleneck Factors）"}
[秩与瓶颈]{.kicker}

::: {.cols .vc}
::: {.col}
- **秩 $r$ 的分解（$\mathbf{A} = \mathbf{G}\mathbf{H}$）：** $\mathbf{G} \in \mathbb{R}^{m \times r}$ 持有一组列空间的基，$\mathbf{H} \in \mathbb{R}^{r \times n}$ 持有行空间（row space）基的系数，证明行秩等于列秩。
- **低秩存储：** $\mathbf{G}\mathbf{H}$ 存储 $r(m+n)$ 个数，而不是 $mn$ 个。

@mdl-linear-maps-rank
:::

::: {.col .fig}
@fig:ch33-la-bottleneck-gh
:::
:::
:::

::: {.slide title="矩阵的逆与 2×2 的显式公式（Matrix Inverses and the 2×2 Explicit Formula）"}
[可逆性]{.kicker}

::: {.cols .vc}
::: {.col}
- **双侧逆（$\mathbf{A}^{-1}\mathbf{A} = \mathbf{A}\mathbf{A}^{-1} = \mathbf{I}$）：** 经由 $\mathbf{x} = \mathbf{A}^{-1}(\mathbf{A}\mathbf{x})$ 唯一地恢复输入。
- **显式的 $2 \times 2$ 规则：** 当 $ps - qr \neq 0$ 时，$\mathbf{A}^{-1} = \frac{1}{ps - qr}\left(\begin{smallmatrix}s & -q \\ -r & p\end{smallmatrix}\right)$。
- **贯穿矩阵 $\mathbf{A}$：** $ps - qr = 5$ 给出 $\mathbf{A}^{-1} = \frac{1}{5}\left(\begin{smallmatrix}3&-2\\1&1\end{smallmatrix}\right)$，把 $(0, -5) \mapsto (2, -1)$。
:::

::: {.col .fig .big}
@fig:ch33-la-inverse-2x2-wheel
:::
:::
:::

::: {.slide title="对方阵映射的可逆矩阵定理（The Invertible Matrix Theorem for Square Maps）"}
[可逆性]{.kicker}

对一个 $n \times n$ 的方阵 $\mathbf{A}$，单射与成为到 $\mathbb{R}^n$ 的满射是等价的，把我们的子空间条件系在一起：

::: {.d2l-note .rule}
**命题（可逆矩阵）。** 对一个 $n \times n$ 矩阵 $\mathbf{A}$，下列各项等价：(i) $\mathbf{A}$ 可逆；(ii) $\mathbf{A}$ 的列线性无关；(iii) $\ker\mathbf{A} = \{\mathbf{0}\}$；(iv) $\operatorname{rank}\mathbf{A} = n$。
:::

- **逐列构造 $\mathbf{A}^{-1}$：** 当 $\operatorname{rank}\mathbf{A} = n$ 时，$\operatorname{col}\mathbf{A} = \mathbb{R}^n$ 且 $\ker\mathbf{A} = \{\mathbf{0}\}$，因此对每一条轴，$\mathbf{A}\mathbf{x} = \mathbf{e}_j$ 都有唯一解 $\mathbf{x}_j$；把 $\mathbf{X} = [\mathbf{x}_1 \cdots \mathbf{x}_n]$ 组装起来，就得到 $\mathbf{A}\mathbf{X} = \mathbf{I}$ 与 $\mathbf{X}\mathbf{A} = \mathbf{I}$。
- **为什么长方矩阵没有双侧逆：** 若 $m > n$（瘦高），则 $\operatorname{rank}\mathbf{A} \le n < m$，因此这个映射永远不是满射；若 $n > m$（扁宽），则 $\dim\ker\mathbf{A} \ge n - m > 0$，因此不同的输入总会相撞。
:::

::: {.slide title="数值规则：解线性方程组，不要求逆（Numerical Rule: Solve Linear Systems, Do Not Invert）"}
[数值线性代数]{.kicker}

- **速度与向后稳定性：** `np.linalg.solve(A, b)` 经由 LU 在大约 $n^3/3$ 次运算中分解 $\mathbf{A}$，并保证一个机器精度的残差 $\|\mathbf{A}\hat{\mathbf{x}} - \mathbf{b}\|$，而 `np.linalg.inv(A) @ b` 花费大约 $n^3$ 次运算，并把残差放大最多 $\kappa(\mathbf{A})$ 倍：

@mdl-linear-maps-solving-linear-systems-in-practice

::: {.d2l-note .warn}
**条件与稳定性：** 在病态（ill-conditioned）的 $10 \times 10$ Hilbert 矩阵（$\kappa \approx 1.6 \times 10^{13}$）上，`solve` 达到 $10^{-16}$ 的残差，而 `inv` 留下 $10^{-5}$ 的残差——并且对稀疏矩阵，`inv` 用稠密分量填满内存，毁掉稀疏性。
:::
:::

::: {.slide title="2×2 行列式作为平行四边形的带符号面积（The 2×2 Determinant as Signed Parallelogram Area）"}
[行列式]{.kicker}

::: {.cols .vc}
::: {.col}
- **底乘带符号的高：** 对列 $\mathbf{u} = (p, r)$ 与 $\mathbf{w} = (q, s)$，把 $\mathbf{u}$ 旋转 $+90^\circ$ 得到单位法向量 $\mathbf{n} = (-r, p)/\|\mathbf{u}\|$。
- **长度干净地消去：** 把 $\mathbf{w}$ 投影到 $\mathbf{n}$ 上得到带符号的高，因此面积是：
  $$\det\begin{bmatrix}p & q \\ r & s\end{bmatrix} = \|\mathbf{u}\|(\mathbf{w}\cdot\mathbf{n}) = ps - qr$$
- **贯穿矩阵（$\det\mathbf{A} = 5$）：** 包围盒 $12$ 减去外侧的直角三角形 $7$ 等于 $5$，与 $1(3) - 2(-1) = 5$ 相符。
:::

::: {.col .fig}
![](../img/mdl-la-parallelogram-area.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="定向的符号与体积塌缩（Orientation Sign and Volume Collapse）"}
[几何情形]{.kicker}

![](../img/mdl-la-determinant.svg){.nostretch width=82%}

- **三种几何情形：** $|\det\mathbf{A}|$ 是面积缩放因子：$\det > 0$ 保持逆时针定向 (a)，列交换时 $\det < 0$ 反转定向 (b)，而 $\det = 0$ 把正方形塌缩到一段面积为零的线段上 (c)。
:::

::: {.slide title="三条公理定义 n 维行列式（Three Axioms Define the n-Dimensional Determinant）"}
[一般行列式]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 对每一列多重线性：** 在第 $j$ 列里缩放或相加，就缩放或相加带符号体积。
- **2. 交替（列相等时 $\det = 0$）：** 重合的列把盒子压扁；交换任意两列就把符号反过来。
- **3. 归一（$\det\mathbf{I} = 1$）：** 唯一地迫使那个 $n!$ 项的置换和 $\det\mathbf{A} = \sum_\sigma \operatorname{sgn}(\sigma)\prod_j a_{\sigma(j)j}$。
:::

::: {.col .fig .big}
@fig:ch33-la-det-axioms
:::
:::
:::

::: {.slide title="三角矩阵、分块规则与余子式（Triangular Matrices, Block Rules, and Cofactors）"}
[计算行列式]{.kicker}

::: {.cols .vc}
::: {.col}
- **三角捷径：** 只有 $\sigma(j) = j$ 能避开零，因此 $\det\mathbf{U} = \prod_i u_{ii}$，并且 $\det\left(\begin{smallmatrix}\mathbf{D}_1 & * \\ \mathbf{0} & \mathbf{D}_2\end{smallmatrix}\right) = \det\mathbf{D}_1\det\mathbf{D}_2$。
- **转置对称：** $\det\mathbf{A}^\top = \det\mathbf{A}$。
- **归一化流：** 三角的雅可比矩阵把 $\log|\det\mathbf{J}| = \sum_i \log|J_{ii}|$ 变成一个 $O(d)$ 的和，而不是 $O(d^3)$。
:::

::: {.col .fig .big}
@fig:ch33-la-triangular-flow-det
:::
:::
:::

::: {.slide title="可乘性：复合下的体积缩放（Multiplicativity: Volume Scaling Under Composition）"}
[可乘性]{.kicker}

::: {.cols .vc}
::: {.col}
- **可乘性（$\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\det\mathbf{B}$）：** $D(\mathbf{B}) = \det(\mathbf{A}\mathbf{B})$ 对 $\mathbf{B}$ 的列是多重线性且交替的，因此 $D(\mathbf{B}) = D(\mathbf{I})\det\mathbf{B}$。
- **关键推论：** 标量的交换性 $\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{B}\mathbf{A})$，相似不变性 $\det(\mathbf{V}\mathbf{A}\mathbf{V}^{-1}) = \det\mathbf{A}$，$\det(\mathbf{A}^{-1}) = 1/\det\mathbf{A}$，以及 $\det\mathbf{Q} = \pm 1$。
:::

::: {.col .fig .big}
@fig:ch33-la-det-multiplicativity
:::
:::
:::

::: {.slide title="可逆性判据：det A ≠ 0（Invertibility Criterion: det A ≠ 0）"}
[可逆性与体积]{.kicker}

::: {.d2l-note .rule}
**命题（经由行列式的可逆性）。** 一个 $n \times n$ 矩阵 $\mathbf{A}$ 可逆，当且仅当 $\det\mathbf{A} \neq 0$。等价地，$\det\mathbf{A} = 0$ 当且仅当 $\mathbf{A}$ 的列线性相关。
:::

- **证明（两个方向）：**
  - 若 $\mathbf{A}$ 可逆，则 $\det(\mathbf{A})\det(\mathbf{A}^{-1}) = \det\mathbf{I} = 1$，这使得 $\det\mathbf{A} = 0$ 不可能。
  - 若 $\mathbf{A}$ 不可逆，则某一列是其余列的线性组合，$\mathbf{a}_j = \sum_{i \neq j} c_i \mathbf{a}_i$；用多重线性展开第 $j$ 列，产生一串行列式，每一个都有两列相同的 $\mathbf{a}_i$，因此为零。
- **$n \times n$ 矩阵的五个统一等价：** 可逆 $\iff$ 列线性无关 $\iff$ $\ker\mathbf{A} = \{\mathbf{0}\}$ $\iff$ $\operatorname{rank}\mathbf{A} = n$ $\iff$ $\det\mathbf{A} \neq 0$。
:::

::: {.slide title="为什么行列式的大小不能度量条件（Why Determinant Size Does Not Measure Conditioning）"}
[数值陷阱]{.kicker}

- **两种相反的失败模式：** 一个微小的行列式不必意味着一个近乎奇异的矩阵，而 $\det = 1$ 也不必意味着一个条件良好的矩阵：

@mdl-linear-maps-limits-of-the-determinant

- **下溢与病态：** $0.1\,\mathbf{I}_{400}$ 的条件完美（$\kappa = 1$，逆为 $10\,\mathbf{I}_{400}$），然而 `det` 下溢到 `0.0`（$10^{-400}$，需要 `slogdet`），而极端的剪切 $\left(\begin{smallmatrix}1&10^8\\0&1\end{smallmatrix}\right)$ 有 $\det = 1$，奇异值却是 $10^8$ 和 $10^{-8}$，离奇异只有 $10^{-8}$。
:::

::: {.slide title="预告：特征值与奇异值（Preview: Eigenvalues vs. Singular Values）"}
[向前看]{.kicker}

- **为什么一个标量不够：** 行列式把全部 $n$ 个维度上的方向性拉伸乘成单独一个乘积，掩盖了一个矩阵是均匀地拉伸每一条轴，还是压扁一条轴的同时把另一条轴吹大。
- **贯穿矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$：**
  - 它的特征值是 $\lambda_{1,2} = 2 \pm i$，乘积是 $(2+i)(2-i) = 5 = \det\mathbf{A}$（§{sec_mdl-eigendecompositions}）。
  - 它的奇异值是 $\sigma_1 \approx 3.618$ 与 $\sigma_2 \approx 1.382$，乘积是 $3.618 \times 1.382 = 5 = |\det\mathbf{A}|$（§{sec_mdl-svd-low-rank}）。
- **离奇异的真正接近程度：** 比值 $\kappa(\mathbf{A}) = \sigma_1/\sigma_n$ 度量一个矩阵离塌缩空间有多近，而不是 $\det\mathbf{A}$。
:::

::: {.slide title="概念检查：线性映射、秩与行列式（Concept Check: Linear Maps, Rank & Determinants）"}
[概念检查]{.kicker}

1. **交换性检查：** $\mathbf{D} = \operatorname{diag}(2, 1)$ 与 $90^\circ$ 旋转 $\mathbf{R}_{90} = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$ 交换吗？在 $\mathbf{e}_1 = (1, 0)$ 上检验两个乘积。
2. **秩–零化度的实例：** 对 $\mathbf{M} = \left(\begin{smallmatrix}1&1\\2&2\end{smallmatrix}\right)$，它的列空间、零空间的一个基向量、它的秩和它的行列式各是什么？
3. **自编码器瓶颈：** 一个线性自编码器 $\mathbf{W}_2\mathbf{W}_1$ 把 $\mathbb{R}^{100} \to \mathbb{R}^{16} \to \mathbb{R}^{100}$。$\ker(\mathbf{W}_2\mathbf{W}_1)$ 可能的最小维数是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**
**1.** 否：$\mathbf{R}_{90}\mathbf{D}\mathbf{e}_1 = \mathbf{R}_{90}(2, 0) = (0, 2)$，而 $\mathbf{D}\mathbf{R}_{90}\mathbf{e}_1 = \mathbf{D}(0, 1) = (0, 1)$。
**2.** 两列都是 $(1, 2)$，因此 $\operatorname{col}\mathbf{M}$ 是直线 $y = 2x$，$\ker\mathbf{M} = \operatorname{span}\{(1, -1)\}$，$\operatorname{rank}\mathbf{M} = 1$，并且 $\det\mathbf{M} = 2 - 2 = 0$。
**3.** 中间空间的维数是 $16$，因此 $\operatorname{rank}(\mathbf{W}_2\mathbf{W}_1) \le 16$，而 $\dim\ker(\mathbf{W}_2\mathbf{W}_1) \ge 100 - 16 = 84$。
:::
:::

::: {.slide title="小结：矩阵作为线性映射（Summary: Matrices as Linear Maps）"}
[要点]{.kicker}

| 概念 | 数学规则 | 几何含义与深度学习中的角色 |
| :--- | :--- | :--- |
| **列的观点** | $\mathbf{A}\mathbf{x} = \sum_{j=1}^n x_j \mathbf{a}_j$， $\mathbf{a}_j = \mathbf{A}\mathbf{e}_j$ | 列是坐标轴的像；由此确定在整个输入网格上的作用 |
| **复合与 `einsum`** | $(\mathbf{A}\mathbf{B})_{ik} = \sum_j a_{ij}b_{jk}$ | 先施加 $\mathbf{B}$ 再施加 $\mathbf{A}$；`einsum` 把缩并推广到四维的注意力张量 |
| **正交矩阵** | $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I} \iff \mathbf{Q}^{-1} = \mathbf{Q}^\top$ | 保持点积、欧氏范数（Euclidean norm）和角度的刚体旋转或反射 |
| **秩–零化度定理** | $\operatorname{rank}\mathbf{A} + \dim\ker\mathbf{A} = n$ | 幸存的维数（$\operatorname{col}\mathbf{A}$）加上被抹掉的维数（$\ker\mathbf{A}$）等于输入宽度 $n$ |
| **可逆性与 `solve`** | $\ker\mathbf{A} = \{\mathbf{0}\} \iff \operatorname{rank}\mathbf{A} = n \iff \det\mathbf{A} \neq 0$ | 方阵映射既是单射又是满射；始终用 `solve(A, b)`（$n^3/3$），从不用 `inv(A)` |
| **行列式体积** | $\det(\mathbf{A}\mathbf{B}) = \det\mathbf{A}\det\mathbf{B}$， $\det\mathbf{U} = \prod_i u_{ii}$ | 带符号的体积缩放因子；三角的雅可比矩阵在流中给出 $O(n)$ 的 `slogdet` |
:::
