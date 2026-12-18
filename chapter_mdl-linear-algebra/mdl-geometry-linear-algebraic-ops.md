# 向量、角度与投影（Vectors, Angles, and Projections）
:label:`sec_mdl-geometry-linear-algebraic-ops`

在整个基础（Basics）各章中，我们把每一个输入都表示为一个向量（vector）：一张图像变成一列像素值，一个词变成一个嵌入（embedding）。本质上，机器学习（machine learning）模型（model）在这些向量上做三种几何运算。它们*比较*向量，例如度量两个嵌入是否相似；它们*拟合*向量，例如寻找最能匹配一组目标（target）的特征（feature）组合；它们*分开*向量，例如一个分类器（classifier）决定输入落在边界的哪一侧。在二维平面上，这些运算都是关于长度、角度和阴影（shadow）的熟悉图景。然而真实的输入生活在数百维乃至数千维的空间里，谁也画不出来。那些几何图景在那里还意味着什么吗？

把 T 恤（t-shirt）和裤子（trousers）区分开来，提供了一个具体的检验。每一张 $28 \times 28$ 的 Fashion-MNIST 图像（:numref:`sec_fashion_mnist`）是一列 $784$ 个像素强度，因此它是 $\mathbb{R}^{784}$ 中的一个点。考虑能想到的最简单规则：算出平均 T 恤和平均裤子，把每一张新图像分给离它更近的那个平均。在平面上，「更近」可以靠眼睛核对；在 $\mathbb{R}^{784}$ 中，它变成对每张图像只需要一次点积（dot product）的计算。在这两个类别（class）的 $2{,}000$ 张测试图像上，这条规则大约有 $92\%$ 的时候是对的。如此简单的规则竟然如此有效，这说明两团点彼此分得很开，也说明距离这样的几何概念即使在我们看不见的地方仍然有意义。

把平面的几何带进任意维度的，是点积。长度是点积的平方根，一个向量在另一个向量上的阴影是点积之比，两个向量之间的角度则直接由它们定义。我们分三个阶段发展这套几何。首先，我们研究一对向量：到一条直线上的投影（projection）、它们之间的角度，以及 Cauchy–Schwarz 不等式（Cauchy–Schwarz inequality）；:numref:`sec_linear-algebra` 曾用代数证明它，这里我们从一个直角三角形再证一次。其次，我们引入本章其余部分所依赖的子空间（subspace）语言（张成（span）、无关（independence）、基（basis）和维数（dimension）），并把最小二乘（least squares）作为投影来求解，以 QR 分解（QR factorization）作为计算工具。第三，我们把这些想法带到高维图像上，追问 $\mathbb{R}^d$ 中彼此无关的向量有多相似，并把一个线性分类器（linear classifier）读成一张超平面（hyperplane）。

有三个结果尤为突出：投影的残差（residual）与我们所投影上去的直线或子空间正交（orthogonal），这正是投影成为最近点的原因；Cauchy–Schwarz 不等式，它保证角度在任意维度中仍然有良好定义；以及 $\mathbb{R}^d$ 中随机方向（direction）之间的余弦的典型尺度 $1/\sqrt{d}$。除了加载数据集（dataset）之外，本节的全部代码都是普通的 NumPy，并且在各个框架（framework）上以同样的方式运行。

```{.python .input #geometry-linear-algebraic-ops-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #geometry-linear-algebraic-ops-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #geometry-linear-algebraic-ops-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #geometry-linear-algebraic-ops-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 向量及其几何（Vectors and Their Geometry）

### 点与方向（Points and Directions）

我们可以用两种互补的方式想象一个向量。看作一个*点*，$\mathbf{v} = (3, 2)$ 标出*原点*（origin）右侧 $3$ 个单位、上方 $2$ 个单位的位置。这个观点把整个数据集变成一团点，把区分 T 恤与裤子这样的分类（classification）任务变成分开两团点的几何问题。看作一个*方向*（或位移（displacement）），同一个向量指示我们向右走 $3$ 步、向上走 $2$ 步。因为位移可以从任何地方开始，:numref:`fig_mdl-la-vectors` 中所有平行的箭头都表示同一个向量。

![读一个向量的两种方式：作为带坐标 $(x, y)$ 的*点*（左），或作为*方向*，一支可以从任何地方出发的箭头，因此图中每一支箭头都表示同一个向量 $(3, 2)$（右）。](../img/mdl-la-vectors.svg)
:label:`fig_mdl-la-vectors`

方向这一观点使向量加法变得直接：先沿第一支箭头走，再从它的尖端沿第二支走，如 :numref:`fig_mdl-la-vector-add` 所示。

![向量加法按尖端接尾端来看：先沿第一支箭头走，再从第一支结束的地方沿第二支走。](../img/mdl-la-vector-add.svg)
:label:`fig_mdl-la-vector-add`

减法也是如此。因为 $\mathbf{u} = \mathbf{v} + (\mathbf{u}-\mathbf{v})$，差 $\mathbf{u}-\mathbf{v}$ 就是把我们从点 $\mathbf{v}$ 带到点 $\mathbf{u}$ 的那支位移箭头。

本节的其余一切都从单独一个运算长出来，也就是 :numref:`sec_linear-algebra` 引入的*点积*。给定两个向量 $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$，它把对应的分量（entry）相乘，再把结果加起来：

$$\mathbf{u}^\top\mathbf{v} = \sum_{i=1}^d u_i v_i.$$
:eqlabel:`eq_mdl-dot_def`

因为点积是对称（symmetric）的，$\mathbf{u}^\top\mathbf{v} = \mathbf{v}^\top\mathbf{u}$，我们常常把它写成 $\mathbf{u}\cdot\mathbf{v}$：想象两支箭头时用这个点，乘积出现在矩阵（matrix）表达式里时用转置（transpose）。对 $\mathbf{u} = (1, 3)$ 和 $\mathbf{v} = (2, 1)$，有 $\mathbf{u}\cdot\mathbf{v} = 2 + 3 = 5$，而 $\mathbf{u}$ 的长度平方是 $\mathbf{u}\cdot\mathbf{u} = 1 + 9 = 10$。

### 到一条直线上的投影（Projection onto a Line）

向量 $\mathbf{v}$ 有多少指向另一个向量 $\mathbf{w}$？等价地，哪一个标量（scalar）倍数 $t\mathbf{w}$ 最接近 $\mathbf{v}$？这是线性代数（linear algebra）里最简单的拟合问题：我们用单独一个方向去逼近（approximate） $\mathbf{v}$，并寻找最好的系数（coefficient） $t$。

让我们在 $\mathbf{v} = (1, 3)$ 与 $\mathbf{w} = (2, 1)$ 这对向量上试几个 $t$ 的值。当 $t = 1$ 时，误差（error） $\mathbf{v} - t\mathbf{w} = (-1, 2)$ 的长度平方为 $5$。当 $t = 0.5$ 时，误差是 $(0, 2.5)$，长度平方为 $6.25$；当 $t = 1.5$ 时，误差是 $(-2, 1.5)$，长度平方同样是 $6.25$。最小值出现在 $t = 1$，给出最近点 $(2, 1)$。我们把剩下的误差称为*残差*。这里残差是 $\mathbf{r} = (-1, 2)$，注意它与 $\mathbf{w}$ 的点积：$\mathbf{r}\cdot\mathbf{w} = -2 + 2 = 0$。最短的误差与这条直线成直角。更好的是，长度的平方满足直角三角形关系：$\|\mathbf{v}\|^2 = 10$，最近点的长度平方是 $5$，残差的长度平方是 $5$，而且 $10 = 5 + 5$。

这个模式在每一个维度都成立。

**命题（正交投影）。** 设 $\mathbf{w} \neq \mathbf{0}$。最接近 $\mathbf{v}$ 的 $\mathbf{w}$ 的倍数是

$$
\operatorname{proj}_{\mathbf{w}}\mathbf{v}
 = \frac{\mathbf{v}\cdot\mathbf{w}}{\mathbf{w}\cdot\mathbf{w}}\,\mathbf{w},
$$
:eqlabel:`eq_mdl-projection`

并且残差 $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v}$ 满足 $\mathbf{r}\cdot\mathbf{w} = 0$。

**证明。** 我们把平方误差作为 $t$ 的函数来最小化。把 $\mathbf{v} - t\mathbf{w}$ 与自身的点积展开，得到关于 $t$ 的一个二次（quadratic）式，

$$
q(t) = \|\mathbf{v} - t\mathbf{w}\|^2
 = \|\mathbf{w}\|^2\, t^2 - 2\,(\mathbf{v}\cdot\mathbf{w})\, t + \|\mathbf{v}\|^2.
$$

因为它的首项系数 $\|\mathbf{w}\|^2$ 为正，$q(t)$ 在它的导数（derivative） $q'(t) = 2\|\mathbf{w}\|^2 t - 2\,\mathbf{v}\cdot\mathbf{w}$ 为零处有唯一的最小值，也就是在 $t^\star = (\mathbf{v}\cdot\mathbf{w}) / (\mathbf{w}\cdot\mathbf{w})$。代入 $t^\star$ 即得 :eqref:`eq_mdl-projection`。检验残差，我们发现 $\mathbf{r}\cdot\mathbf{w} = \mathbf{v}\cdot\mathbf{w} - t^\star\,\mathbf{w}\cdot\mathbf{w} = 0$。$\blacksquare$

对我们的例子，$q(t) = 5t^2 - 10t + 10$，它在 $t^\star = 5/5 = 1$ 处达到最小值 $5$，与我们试算的值相符。我们把 $\operatorname{proj}_{\mathbf{w}}\mathbf{v}$ 称为 $\mathbf{v}$ 在 $\mathbf{w}$ 上的*投影*，或*阴影*。投影抓住 $\mathbf{v}$ 中与 $\mathbf{w}$ 对齐的那一部分，残差则抓住与它成直角的那一部分。注意我们为什么要求 $\mathbf{w} \neq \mathbf{0}$：零向量（zero vector）不定义任何方向，而令 $\mathbf{w} = \mathbf{0}$ 会除以零。

那个直角正是长度平方能够干净相加的原因。两个向量 $\mathbf{a}$ 与 $\mathbf{b}$ 在 $\mathbf{a}\cdot\mathbf{b} = 0$ 时*正交*。把它们之和的长度平方展开，就得到 *Pythagoras 定理*（Pythagoras' theorem），

$$
\|\mathbf{a} + \mathbf{b}\|^2
 = \|\mathbf{a}\|^2 + 2\,\mathbf{a}\cdot\mathbf{b} + \|\mathbf{b}\|^2
 = \|\mathbf{a}\|^2 + \|\mathbf{b}\|^2 .
$$
:eqlabel:`eq_mdl-pythagoras`

在任意维度中，正交的分量按长度平方相加，没有交叉项（cross term）。把这一点用于分解（decomposition） $\mathbf{v} = \operatorname{proj}_{\mathbf{w}}\mathbf{v} + \mathbf{r}$，就得到 $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$，在我们的例子里就是 $10 = 5 + 5$。

我们还需要阴影的长度，外加一个符号，表明它与 $\mathbf{w}$ 同向还是反向。把系数 $t^\star$ 乘以 $\|\mathbf{w}\|$，就得到这个*带符号长度*（signed length）：

$$
\frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{w}\|}.
$$
:eqlabel:`eq_mdl-signed-length`

在我们的例子里它等于 $5/\sqrt{5} = \sqrt{5}$，也就是 $(2, 1)$ 的长度。这个带符号长度会在本节末尾再次出现，作为一点到一张超平面的带符号距离（signed distance）。:numref:`fig_mdl-la-projection` 画出了这整个几何。

![(a) $\mathbf{v}=(1, 3)$ 在 $\mathbf{w}=(2, 1)$ 上的投影（阴影）是 $(2, 1)$；残差 $(-1, 2)$ 与 $\mathbf{w}$ 成直角，因此 $\|\mathbf{v}\|^2 = 10 = 5 + 5$。(b) Cauchy–Schwarz 的等号情形：$\mathbf{v}$ 与 $\mathbf{w}$ 共线（collinear），残差消失。](../img/mdl-la-projection.svg)
:label:`fig_mdl-la-projection`

### Cauchy–Schwarz 不等式与角度（Cauchy–Schwarz and the Angle）

在 $784$ 维里没有量角器。「两幅图像之间的角度」还能有意义吗？出人意料的是，答案来自一个简单得多的问题：一个向量的阴影有没有可能比向量本身更长？:numref:`fig_mdl-la-projection` 的 (a) 幅说不能，因为阴影是直角三角形的一条直角边，而斜边是 $\mathbf{v}$。Pythagoras 定理把这幅图变成一个在每一个维度都成立的证明。

**命题（Cauchy–Schwarz）。** 对一切向量 $\mathbf{v}, \mathbf{w}$，

$$
|\mathbf{v}\cdot\mathbf{w}| \le \|\mathbf{v}\|\,\|\mathbf{w}\|,
$$
:eqlabel:`eq_mdl-cauchy-schwarz`

等号成立当且仅当 $\mathbf{v}$ 与 $\mathbf{w}$ 共线（其中一个是另一个的标量倍数）。

**证明。** 若 $\mathbf{w} = \mathbf{0}$，两边都为零，并且这两个向量共线。否则，把 $\mathbf{v}$ 分成它在 $\mathbf{w}$ 上的投影，以及它的正交残差 $\mathbf{r}$。由 Pythagoras 定理 :eqref:`eq_mdl-pythagoras`，

$$
\|\mathbf{v}\|^2
 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2
 \ge \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2
 = \frac{(\mathbf{v}\cdot\mathbf{w})^2}{\|\mathbf{w}\|^2}.
$$

两边乘以 $\|\mathbf{w}\|^2$ 再取平方根，就得到这个不等式。等号恰好在 $\mathbf{r} = \mathbf{0}$ 时成立，也就是 $\mathbf{v} = t^\star\mathbf{w}$。反过来，若 $\mathbf{v} = t\mathbf{w}$，则 $|\mathbf{v}\cdot\mathbf{w}| = |t|\,\|\mathbf{w}\|^2 = \|\mathbf{v}\|\,\|\mathbf{w}\|$。$\blacksquare$

说得明白些：一个向量的阴影永远不会比向量本身更长，只有当残差里什么也不剩时，才与它的长度相符。:numref:`sec_linear-algebra` 用代数证明了 Cauchy–Schwarz 不等式，这里它直接从 :numref:`fig_mdl-la-projection` 的 (a) 幅得出，(b) 幅则展示等号情形。

现在我们可以在任意维度中定义角度。在平面上，余弦定理（law of cosines）给出 $\mathbf{v}\cdot\mathbf{w} = \|\mathbf{v}\|\|\mathbf{w}\|\cos\theta$（:numref:`sec_linear-algebra`）。在 $\mathbb{R}^d$ 中我们没有可以测量的物理三角形，于是把这个恒等式（identity）变成一个定义。对非零向量 $\mathbf{v}, \mathbf{w} \in \mathbb{R}^d$，它们之间的*角度*是

$$\theta = \arccos\left(\frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\|\mathbf{w}\|}\right) \in [0, \pi].$$
:eqlabel:`eq_mdl-angle_formula`

因为 $\arccos$ 只在 $[-1, 1]$ 上有定义，这个公式只有在该比值落在这个区间内时才有意义，而 Cauchy–Schwarz 不等式保证它永远如此。因此角度在每一个维度中都有良好定义，而平面上的点积公式现在作为直接的结论在处处成立：

$$
\mathbf{v}\cdot\mathbf{w} = \|\mathbf{v}\|\|\mathbf{w}\|\cos\theta.
$$
:eqlabel:`eq_mdl-dot_geom`

Cauchy–Schwarz 不等式的两种等号情形，分别对应 $\theta = 0$（向量指向同一方向）和 $\theta = \pi$（向量指向相反方向）。

一个自然的异议会出现：这个代数定义，和一只量角器实际量出的角度一致吗？一致。任意两个向量都落在同一张平面里（如果它们共线，就落在同一条直线上），而在那张平面里，普通的几何适用。投影为那张平面给出直角坐标（rectangular coordinate）：令 $\mathbf{q}_1 = \mathbf{w}/\|\mathbf{w}\|$，并且在 $\mathbf{r} \neq \mathbf{0}$ 时令 $\mathbf{q}_2 = \mathbf{r}/\|\mathbf{r}\|$。这两个向量具有单位长度（unit length）并且正交，因此它们的组合的点积，表现得正如 $\mathbb{R}^2$ 中的点积。在这个坐标系里，$\mathbf{w} = (\|\mathbf{w}\|, 0)$，$\mathbf{v} = (\mathbf{v}\cdot\mathbf{w}/\|\mathbf{w}\|,\ \|\mathbf{r}\|)$。量角器在这两支平面箭头之间量出的角度，其余弦为 $(\mathbf{v}\cdot\mathbf{w}/\|\mathbf{w}\|)/\|\mathbf{v}\|$，与 :eqref:`eq_mdl-angle_formula` 相符。对我们算过的这对 $\mathbf{v} = (1, 3)$ 与 $\mathbf{w} = (2, 1)$，得到 $\cos\theta = 5/(\sqrt{10}\sqrt{5}) = 1/\sqrt{2}$，因此 $\theta = 45^\circ$。

对非零向量，正交意味着 $\theta = \pi/2$。用 $\mathbf{v}\cdot\mathbf{w} = 0$ 来定义正交，还有一个小小的方便之处：零向量也被包括进来。它与每一个向量都正交，尽管对它并没有定义角度。

把 :eqref:`eq_mdl-angle_formula` 写成代码只需要两行，其中有一处值得注意的实用防护。让我们在算过的那对向量上检验它，也在一对故意设得棘手的共线向量上检验：$\mathbf{v} = (10^8 + 1, 3, 7)$ 与 $3\mathbf{v}$，其真实余弦为 $1$，真实角度为 $0$。对这对共线向量，我们还打印原始余弦减去 $1$，以及未裁剪的 `arccos`。

```{.python .input #geometry-linear-algebraic-ops-dot-products-and-angles}
def angle(v, w):
    cos = v @ w / (np.linalg.norm(v) * np.linalg.norm(w))
    return np.arccos(np.clip(cos, -1, 1))  # roundoff can push |cos| past 1

v = np.array([1e8 + 1, 3, 7])
cos = v @ (3 * v) / (np.linalg.norm(v) * np.linalg.norm(3 * v))
with np.errstate(invalid='ignore'):        # silence the warning for nan
    print(angle(np.array([1., 3]), np.array([2., 1])), cos - 1,
          np.arccos(cos), angle(v, 3 * v))
```

第一个数是 $0.785 = \pi/4$，与我们算过的那对向量的 $45^\circ$ 角相符。其余三个值说明为什么 `np.clip` 必不可少。在精确算术中，Cauchy–Schwarz 不等式把这个比值保持在 $[-1, 1]$ 之内。在浮点（floating-point）算术中，舍入（rounding）可以把它推出边界一个末位单位（unit in the last place）：这里这对共线向量给出 $1 + 2.2 \times 10^{-16}$，使 `np.arccos` 返回 `nan`。裁剪到 $[-1, 1]$ 就恢复正确的答案 $0$。

Cauchy–Schwarz 不等式还表明，和的长度永远不超过长度之和。展开 $\|\mathbf{v} + \mathbf{w}\|^2$，并经由 :eqref:`eq_mdl-cauchy-schwarz` 把交叉项 $2\,\mathbf{v}\cdot\mathbf{w}$ 界为 $2\,\|\mathbf{v}\|\|\mathbf{w}\|$，就得到*三角不等式*（triangle inequality） $\|\mathbf{v} + \mathbf{w}\| \le \|\mathbf{v}\| + \|\mathbf{w}\|$，正如 :numref:`sec_linear-algebra` 中那样。

## 子空间与最小二乘（Subspaces and Least Squares）

### 张成、基与子空间（Span, Bases, and Subspaces）

假设我们把一个量测量三次，时刻为 $t = 0, 1, 2$，并想用一条最好的直线 $C + Dt$ 去拟合我们的数据。把测量堆成一个向量 $\mathbf{y} \in \mathbb{R}^3$，把时刻收进 $\mathbf{t} = (0, 1, 2)$，并令 $\mathbf{1} = (1, 1, 1)$。在三个时刻上计算这条直线，得到向量 $C\mathbf{1} + D\mathbf{t}$。因此，寻找最好的直线，就是寻找形如 $C\mathbf{1} + D\mathbf{t}$、并且最接近 $\mathbf{y}$ 的那个向量。当 $C$ 与 $D$ 取遍全体实数时，这些候选向量在 $\mathbb{R}^3$ 中扫出一张过原点的平面。到一条直线上的投影处理的是单独一个方向；要处理平面以及它们的高维对应物，我们需要一小套标准术语。已经熟悉张成、基和子空间的读者，可以直接跳到下一小节，我们在那里把这条直线拟合做完。

加权和（weighted sum） $a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ 称为 $\mathbf{v}_1, \ldots, \mathbf{v}_k$ 的一个*线性组合*（linear combination）。所有这种组合构成的集合就是它们的*张成*，

$$
\operatorname{span}(\mathbf{v}_1, \ldots, \mathbf{v}_k)
 = \bigl\{ a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k
   : a_1, \ldots, a_k \in \mathbb{R} \bigr\}.
$$

在 $\mathbb{R}^2$ 中（:numref:`fig_mdl-la-span`），单个非零向量的张成是沿其方向、过原点的那条直线，而两个不落在同一条过原点的直线上的向量，其张成是整个平面。在我们的直线拟合问题里，全部候选拟合构成的集合是 $\operatorname{span}(\mathbf{1}, \mathbf{t})$。

![左：单个非零向量 $\mathbf{v}$ 的张成是它的全部标量倍数，形成一条过原点的直线，因而是一个一维子空间。右：不在同一条过原点的直线上的两个向量张成整个平面；虚线平行四边形把 $\mathbf{x}$ 分解为 $2\mathbf{u} + \mathbf{w}$，坐标唯一，因为 $\mathbf{u}$ 与 $\mathbf{w}$ 线性无关（linearly independent）。](../img/mdl-la-span.svg)
:label:`fig_mdl-la-span`

注意，张成总是对加法与数乘（scalar multiplication）封闭：把两个线性组合相加，或把一个线性组合乘上一个实数，得到的仍是一个线性组合。任何一个具有这两种封闭性质的非空向量集合，称为一个*子空间*。每一个子空间都必须包含零向量 $\mathbf{0}$（把任意元素乘以 $0$ 即可），这意味着不经过原点的直线或平面不是子空间。在 $\mathbb{R}^2$ 中，仅有的子空间是单独一个原点、过原点的直线，以及 $\mathbb{R}^2$ 本身；在 $\mathbb{R}^3$ 中，过原点的平面也加入这份清单。

一组张成某个子空间的向量可以含有冗余。只要其中一个向量已经落在其余向量的张成里，我们就可以丢掉它，而不会缩小这个张成。一组向量*线性无关*，是指不存在这种冗余，也就是说，等于 $\mathbf{0}$ 的线性组合 $a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$ 只有每一个 $a_i = 0$ 的那组平凡组合。我们的向量 $\mathbf{1}$ 与 $\mathbf{t}$ 线性无关：$a_1\mathbf{1} + a_2\mathbf{t} = (a_1,\, a_1 + a_2,\, a_1 + 2a_2)$ 仅当 $a_1 = a_2 = 0$ 时才为零。

一个子空间的一组*基*，是张成它的一组线性无关的向量。熟悉的向量 $\mathbf{e}_1 = (1, 0)$ 与 $\mathbf{e}_2 = (0, 1)$ 构成 $\mathbb{R}^2$ 的*标准基*（standard basis），不过 :numref:`fig_mdl-la-span` 里那对斜向量同样是一组好基。线性代数有一条基本定理（我们不加证明地使用它）：一个给定子空间的每一组基都含有相同数目的向量；这个共同的数目就是该子空间的*维数*。这给「$d$ 维空间」里的 $d$ 一个清晰的含义：$\mathbb{R}^d$ 的维数是 $d$，因为 $\mathbf{e}_1, \ldots, \mathbf{e}_d$ 是一组基。同样，我们的候选直线拟合构成 $\mathbb{R}^3$ 的一个二维子空间。

线性无关使子空间中的每一个点都有唯一的坐标。若 $\mathbf{v}_1, \ldots, \mathbf{v}_k$ 是子空间 $S$ 的一组基，则每一个 $\mathbf{x} \in S$ 都可以写成 $\mathbf{x} = a_1\mathbf{v}_1 + \cdots + a_k\mathbf{v}_k$，而且只有一种写法。至少存在一种表示，因为这组基张成 $S$。如果存在系数分别为 $a_i$ 与 $b_i$ 的两种表示，把它们相减就得到 $\sum_i (a_i - b_i)\,\mathbf{v}_i = \mathbf{0}$，而线性无关迫使每一个 $i$ 都有 $a_i = b_i$。

一旦固定一组基，$k$ 维子空间的表现就正如 $\mathbb{R}^k$：每个点都由它的系数元组 $(a_1, \ldots, a_k)$ 唯一地命名。对我们的直线拟合，这些坐标就是截距（intercept） $C$ 和斜率（slope） $D$。

### 到一个子空间上的投影（Projection onto a Subspace）

让我们带着具体测量 $\mathbf{y} = (6, 0, 0)$ 回到直线拟合。我们想要平面 $\operatorname{span}(\mathbf{1}, \mathbf{t})$ 中最接近 $\mathbf{y}$ 的点 $C\mathbf{1} + D\mathbf{t}$。当我们投影到单条直线上时，最近点留下一个与该直线正交的残差。投影到一张平面上，应当留下一个与整张平面正交的残差，因此与 $\mathbf{1}$ 和 $\mathbf{t}$ 都正交（这个事实我们片刻后证明）。把两个点积都设为零，就得到两个未知量的两个线性方程（linear equation）：

$$
\begin{aligned}
\mathbf{1}\cdot(\mathbf{y} - C\mathbf{1} - D\mathbf{t}) &= 6 - 3C - 3D = 0,\\
\mathbf{t}\cdot(\mathbf{y} - C\mathbf{1} - D\mathbf{t}) &= 0 - 3C - 5D = 0.
\end{aligned}
$$

用第二个方程减去第一个，得到 $2D = -6$，因此 $D = -3$，$C = 5$。拟合得最好的直线是 $5 - 3t$。它在 $t = 0, 1, 2$ 处的预测值是 $(5, 2, -1)$，留下残差 $\mathbf{r} = \mathbf{y} - (5, 2, -1) = (1, -2, 1)$。两次正交性检验都成立：$\mathbf{r}\cdot\mathbf{1} = 1 - 2 + 1 = 0$，以及 $\mathbf{r}\cdot\mathbf{t} = 0 - 2 + 2 = 0$。Pythagoras 定理再次把 $\mathbf{y}$ 的长度平方干净地分开：$36 = 30 + 6$。作为比较，把 $\mathbf{y}$ 单独投影到 $\mathbf{1}$ 上，得到常数拟合 $\mathbf{y}\cdot\mathbf{1}/\mathbf{1}\cdot\mathbf{1} = 2$（样本均值（sample mean）），其残差 $(4, -2, -2)$ 的长度平方为 $24$。允许沿 $\mathbf{t}$ 有一个斜率，把平方误差从 $24$ 降到 $6$。:numref:`fig_mdl-la-least-squares` 在 $\mathbb{R}^3$ 中展示了这个投影。

![最小二乘作为投影：测量 $\mathbf{y}=(6, 0, 0)$ 落在候选直线 $C\mathbf{1}+D\mathbf{t}$ 所在的平面之外；平面中的最近点是 $(5, 2, -1)$（直线 $5-3t$），残差 $(1, -2, 1)$ 同时垂直于 $\mathbf{1}$ 和 $\mathbf{t}$。](../img/mdl-la-least-squares.svg)
:label:`fig_mdl-la-least-squares`

要把一般结果陈述并证明清楚，最好选择一组两两正交、并且具有单位长度的基。子空间 $S \subseteq \mathbb{R}^n$ 的一组基 $\mathbf{q}_1, \ldots, \mathbf{q}_k$ 称为*标准正交*（orthonormal），是指每个向量满足 $\|\mathbf{q}_i\| = 1$，并且不同的向量满足 $\mathbf{q}_i\cdot\mathbf{q}_j = 0$。每一个有限的张成列表都拥有这样一组基：:numref:`subsec_mdl-gram-schmidt` 只用到一条直线上的投影，就构造出一组。如果我们把这些基向量放成一个 $n \times k$ 矩阵 $\mathbf{Q}$ 的各列，标准正交就取紧凑的形式 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$，因为 $\mathbf{Q}^\top\mathbf{Q}$ 的第 $(i, j)$ 个分量是 $\mathbf{q}_i\cdot\mathbf{q}_j$。本章自始至终，我们把字母 $\mathbf{Q}$ 留给列标准正交的矩阵。下面这条命题是本章其余部分用得最多的结果。

**命题（到一个子空间上的投影）。** 设 $\mathbf{Q}$ 具有张成 $S$ 的标准正交列，并令 $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$。则对每一个 $\mathbf{x} \in \mathbb{R}^n$：(i) $\mathbf{P}\mathbf{x} \in S$，并且残差 $\mathbf{x} - \mathbf{P}\mathbf{x}$ 与 $S$ 的每一个向量正交；(ii) $\mathbf{P}\mathbf{x}$ 是 $S$ 中唯一最接近 $\mathbf{x}$ 的点；(iii) $\mathbf{P}^2 = \mathbf{P}$ 且 $\mathbf{P}^\top = \mathbf{P}$。

**证明。** 关于 (i)，$\mathbf{P}\mathbf{x} = \mathbf{Q}(\mathbf{Q}^\top\mathbf{x})$ 是 $\mathbf{Q}$ 各列的线性组合，因此它落在 $S$ 中。用 $\mathbf{Q}^\top$ 从左边乘残差，得到

$$
\mathbf{Q}^\top(\mathbf{x} - \mathbf{P}\mathbf{x})
 = \mathbf{Q}^\top\mathbf{x} - (\mathbf{Q}^\top\mathbf{Q})\,\mathbf{Q}^\top\mathbf{x}
 = \mathbf{0},
$$

因此残差与每一列 $\mathbf{q}_i$ 正交，从而与它们的每一个线性组合正交。关于 (ii)，任取 $\mathbf{s} \in S$，并写成 $\mathbf{x} - \mathbf{s} = (\mathbf{x} - \mathbf{P}\mathbf{x}) + (\mathbf{P}\mathbf{x} - \mathbf{s})$。因为 $\mathbf{P}\mathbf{x} - \mathbf{s}$ 落在 $S$ 中，而 $\mathbf{x} - \mathbf{P}\mathbf{x}$ 与 $S$ 正交，Pythagoras 定理 :eqref:`eq_mdl-pythagoras` 给出

$$
\|\mathbf{x} - \mathbf{s}\|^2
 = \|\mathbf{x} - \mathbf{P}\mathbf{x}\|^2 + \|\mathbf{P}\mathbf{x} - \mathbf{s}\|^2
 \ge \|\mathbf{x} - \mathbf{P}\mathbf{x}\|^2,
$$

等号仅当 $\mathbf{s} = \mathbf{P}\mathbf{x}$ 时成立。关于 (iii)，$\mathbf{P}^2 = \mathbf{Q}(\mathbf{Q}^\top\mathbf{Q})\mathbf{Q}^\top = \mathbf{Q}\mathbf{Q}^\top = \mathbf{P}$，并且 $\mathbf{P}^\top = (\mathbf{Q}^\top)^\top\mathbf{Q}^\top = \mathbf{P}$。$\blacksquare$

反过来，(i) 中的正交条件唯一地确定了最近点。如果某个 $\mathbf{s} \in S$ 留下的残差 $\mathbf{x} - \mathbf{s}$ 与 $S$ 正交，那么差 $\mathbf{P}\mathbf{x} - \mathbf{s} = (\mathbf{x} - \mathbf{s}) - (\mathbf{x} - \mathbf{P}\mathbf{x})$ 既落在 $S$ 中又与 $S$ 正交，因此与它自己正交，这就迫使 $\mathbf{s} = \mathbf{P}\mathbf{x}$。这就是为什么在我们的直线拟合中，求解那两个正交方程，保证能给出最近点。

性质 (iii) 的每一半都有清楚的几何含义。恒等式 $\mathbf{P}^2 = \mathbf{P}$ 说的是，再投影一次什么也不会改变，因为第一次投影已经落在 $S$ 中。对称性 $\mathbf{P}^\top = \mathbf{P}$，正是使这个投影成为*正交*投影的原因。一个满足 $\mathbf{P}^2 = \mathbf{P}$ 却并不对称的矩阵，是一个*斜*投影（oblique projector）：它沿着一个倾斜的方向把向量映进自己的列空间（column space），并且一般会错过最近点（:exref:`ex_mdl-geometry-linear-algebraic-ops-projectors`）。在一维情形 $k = 1$ 中，取单独一列单位向量 $\mathbf{q} = \mathbf{w}/\|\mathbf{w}\|$，就把 $\mathbf{P} = \mathbf{q}\mathbf{q}^\top$ 直接化为我们早先的直线投影 :eqref:`eq_mdl-projection`。

我们的直线拟合是*最小二乘*的一个例子，而最小二乘是线性回归（linear regression）核心处的优化问题。设 $\mathbf{A}$ 是一个数据矩阵，它的行是样本（example），它的列是特征，并设 $\mathbf{y}$ 是目标组成的向量。最小二乘寻找使平方误差最小的系数向量 $\mathbf{x}$：

$$
\min_{\mathbf{x}} \|\mathbf{A}\mathbf{x} - \mathbf{y}\|^2 .
$$
:eqlabel:`eq_mdl-least-squares`

当 $\mathbf{x}$ 取遍所有系数向量时，$\mathbf{A}\mathbf{x}$ 描出 $\mathbf{A}$ 各列的张成，称为它的*列空间* $\operatorname{col}(\mathbf{A})$。因此最小二乘要的是 $\operatorname{col}(\mathbf{A})$ 中最接近 $\mathbf{y}$ 的点。由我们的投影命题，这个点就是其残差 $\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}$ 与 $\mathbf{A}$ 的每一列都正交的那个点。把这个正交条件写成 $\mathbf{A}^\top(\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}) = \mathbf{0}$，就得到*正规方程*（normal equation），

$$
\mathbf{A}^\top\mathbf{A}\,\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{y}.
$$
:eqlabel:`eq_mdl-normal-equations`

这就是我们手工解过的那个 $2 \times 2$ 方程组的矩阵形式：对直线拟合，$\mathbf{A} = [\mathbf{1}\ \mathbf{t}]$ 给出 $\mathbf{A}^\top\mathbf{A} = \left(\begin{smallmatrix}3&3\\3&5\end{smallmatrix}\right)$，以及 $\mathbf{A}^\top\mathbf{y} = (6, 0)$。只要 $\mathbf{A}$ 的列线性无关，$\mathbf{A}^\top\mathbf{A}$ 就可逆（invertible），最优系数 $\hat{\mathbf{x}}$ 就唯一。即使各列线性相关（linearly dependent），拟合向量 $\mathbf{A}\hat{\mathbf{x}}$ 仍然唯一，因为它仍是 $\operatorname{col}(\mathbf{A})$ 中的最近点，尽管不止一个系数向量 $\hat{\mathbf{x}}$ 能够产生它。

因此在代码里，我们有两种办法计算拟合 $5 - 3t$：直接求解正规方程，或者用 $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ 做投影。为了得到 $\mathbf{Q}$，我们调用 `np.linalg.qr`，它为列线性无关的矩阵的列空间建立一组标准正交基（下一小节我们将手工构造一组）。

```{.python .input #mdl-geometry-linear-algebraic-ops-projection-onto-a-subspace}
A = np.array([[1., 0], [1, 1], [1, 2]])     # columns 1 and t
y = np.array([6., 0, 0])
x_hat = np.linalg.solve(A.T @ A, A.T @ y)   # normal equations
Q, R = np.linalg.qr(A)                      # orthonormal basis of col(A)
P = Q @ Q.T
r = y - P @ y
print(x_hat.round(6), (P @ y).round(6), r.round(6))
print(np.linalg.norm(P @ P - P), np.linalg.norm(Q.T @ r))
```

两条途径都恢复了我们的手工计算：系数 $C = 5$ 与 $D = -3$，投影值 $(5, 2, -1)$，以及残差 $(1, -2, 1)$。第二行上的两个检验范数（norm）直到浮点舍入都为零，从而确认 $\mathbf{P}^2 = \mathbf{P}$ 以及 $\mathbf{Q}^\top\mathbf{r} = \mathbf{0}$。

在这样一个微小、性态良好的问题上，两种方法完全一致。然而当 $\mathbf{A}$ 的列近乎相关时，构造 $\mathbf{A}^\top\mathbf{A}$ 会把问题的条件数（condition number）平方，也就是把对舍入误差的敏感性（sensitivity）平方（我们将在 :numref:`subsec_mdl-condition-number` 中说明）。因此，生产中的最小二乘求解器避开正规方程，改为使用列空间的一组标准正交基。

### Gram–Schmidt 正交化与 QR（Gram–Schmidt and QR）
:label:`subsec_mdl-gram-schmidt`

我们实际上如何建立一组标准正交基？靠反复投影。给定两个线性无关的向量，保留第一个的方向，并从第二个中减去它沿第一个的阴影。由我们的投影命题，剩下的部分与第一个向量正交。

让我们在 $\mathbf{a}_1 = (3, 4)$ 与 $\mathbf{a}_2 = (1, 0)$ 上做一遍。把 $\mathbf{a}_1$ 归一化（normalize），得到 $\mathbf{q}_1 = \mathbf{a}_1/5 = (0.6, 0.8)$。$\mathbf{a}_2$ 在 $\mathbf{q}_1$ 上的阴影是 $(\mathbf{q}_1\cdot\mathbf{a}_2)\,\mathbf{q}_1 = 0.6\,(0.6, 0.8) = (0.36, 0.48)$。把它减掉，留下 $(1, 0) - (0.36, 0.48) = (0.64, -0.48)$，这是一个长度为 $0.8$、并且确实与 $\mathbf{q}_1$ 正交的向量（$0.384 - 0.384 = 0$）。把这个剩余归一化，得到 $\mathbf{q}_2 = (0.8, -0.6)$。把这些步骤倒过来读，就把每个原来的向量用新的标准正交基写出来：

$$
\mathbf{a}_1 = 5\,\mathbf{q}_1,
\qquad
\mathbf{a}_2 = 0.6\,\mathbf{q}_1 + 0.8\,\mathbf{q}_2 .
$$

用矩阵记号，这就是 $\mathbf{A} = \mathbf{Q}\mathbf{R}$，其中 $\mathbf{A} = [\mathbf{a}_1\ \mathbf{a}_2]$，$\mathbf{Q} = [\mathbf{q}_1\ \mathbf{q}_2]$，而 $\mathbf{R} = \left(\begin{smallmatrix}5&0.6\\0&0.8\end{smallmatrix}\right)$ 收集点积 $\mathbf{q}_i\cdot\mathbf{a}_j$。注意 $\mathbf{R}$ 为什么是上三角（upper triangular）的：按构造，每个 $\mathbf{a}_j$ 只依赖于 $\mathbf{q}_1, \ldots, \mathbf{q}_j$。

把这个想法推广到任意一组线性无关的向量 $\mathbf{a}_1, \ldots, \mathbf{a}_k$，就得到 *Gram–Schmidt 正交化*（Gram–Schmidt process）。我们按顺序处理这些向量：对每个 $\mathbf{a}_j$，减去它在已经构造好的单位向量 $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ 上的投影 :eqref:`eq_mdl-projection`，再把剩余归一化，得到 $\mathbf{q}_j$。结果既是 $\operatorname{span}(\mathbf{a}_1, \ldots, \mathbf{a}_k)$ 的一组标准正交基，也是 *QR 分解* $\mathbf{A} = \mathbf{Q}\mathbf{R}$，其中 $\mathbf{Q}$ 的列标准正交，$\mathbf{R}$ 是上三角矩阵，对角元（diagonal entry）为正。线性无关对这个分解至关重要，因为一个已经落在它前面那些向量的张成里的向量，会留下无法归一化的零剩余。如果我们只想要这个张成的一组标准正交基，可以简单地跳过任何剩余为零的向量，然后继续。因此每一个有限的张成列表都给出一组标准正交基，这就说明了我们先前依赖的那条存在性断言。

数值库用另一种基于反射（reflection）的算法计算 QR 分解，它在浮点算术中的表现好得多。它的输出与 Gram–Schmidt 正交化只在符号上一致：把 $\mathbf{Q}$ 的一列变号，同时把 $\mathbf{R}$ 的对应行变号，乘积 $\mathbf{Q}\mathbf{R}$ 不变。当 $\mathbf{A}$ 的列线性无关时，这些符号翻转是唯一的歧义（ambiguity）。让我们把这两步 Gram–Schmidt 计算与 `np.linalg.qr` 比较，并验证它们给出的列直到符号都相同。

```{.python .input #mdl-geometry-linear-algebraic-ops-gram-schmidt-and-qr}
a1, a2 = np.array([3., 4]), np.array([1., 0])
q1 = a1 / np.linalg.norm(a1)
v = a2 - (q1 @ a2) * q1                     # remove the shadow on q1
q2 = v / np.linalg.norm(v)
Q_qr, R_qr = np.linalg.qr(np.stack([a1, a2], axis=1))
print(np.stack([q1, q2], axis=1).round(6))
print(Q_qr.round(6))
print(R_qr.round(6))
```

Gram–Schmidt 正交化给出 $(0.6, 0.8)$ 与 $(0.8, -0.6)$，而 `np.linalg.qr` 返回这两列的相反数，同时 $\mathbf{R}$ 的对角元为 $-5$ 与 $-0.8$：同一组基，并且直到符号，也是我们手工得到的点积 $5$、$0.6$ 和 $0.8$。在浮点中，做减法的顺序也有关系。在近乎相关的列上，上面这种表述，也就是*经典* Gram–Schmidt 正交化（classical Gram–Schmidt），会逐渐失去正交性（:exref:`ex_mdl-geometry-linear-algebraic-ops-gram-schmidt`）。

## 高维中的相似性（Similarity in High Dimensions）

到目前为止，每一个结果都配有 $\mathbb{R}^2$ 或 $\mathbb{R}^3$ 中的一幅图。现在我们转到无法作图的空间，追问两张真实图像有多相似，以及纯粹出于偶然，彼此无关的向量之间应当期望怎样的相似性。我们通过 `d2l.FashionMNIST` 把 Fashion-MNIST 数据集（:numref:`sec_fashion_mnist`）加载为 NumPy 数组，把每张图像展平（flatten）成缩放到 $[0, 1]$ 的一行 $784$ 个像素。

```{.python .input #geometry-linear-algebraic-ops-hyperplanes-1}
#@tab mxnet
data = d2l.FashionMNIST()
X_train, y_train = (a.asnumpy() for a in data.read(train=True))
X_test, y_test = (a.asnumpy() for a in data.read(train=False))
X_train = X_train.reshape(-1, 784) / 255
X_test = X_test.reshape(-1, 784) / 255
X_train.shape, X_test.shape
```

```{.python .input #geometry-linear-algebraic-ops-hyperplanes-1}
#@tab pytorch
data = d2l.FashionMNIST()
X_train = data.train.data.numpy().reshape(-1, 784) / 255
y_train = data.train.targets.numpy()
X_test = data.val.data.numpy().reshape(-1, 784) / 255
y_test = data.val.targets.numpy()
X_train.shape, X_test.shape
```

```{.python .input #geometry-linear-algebraic-ops-hyperplanes-1}
#@tab tensorflow, jax
data = d2l.FashionMNIST()
(X_train, y_train), (X_test, y_test) = data.train, data.val
X_train = X_train.reshape(-1, 784) / 255
X_test = X_test.reshape(-1, 784) / 255
X_train.shape, X_test.shape
```

这 $70{,}000$ 张图像中的每一张，现在都是 $\mathbb{R}^{784}$ 中的一个点。

### 余弦相似度（Cosine Similarity）

:eqref:`eq_mdl-angle_formula` 里的那个比值，就是*余弦相似度*（cosine similarity）（:numref:`sec_linear-algebra`），

$$
\cos\theta = \frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\,\|\mathbf{w}\|}
 \;\in\; [-1, 1].
$$
:eqlabel:`eq_mdl-cosine-sim`

余弦相似度比较方向，而忽略长度：一张图像，和把它的亮度调暗到 $10\%$ 的副本，在欧氏距离（Euclidean distance）上相距很远，它们的余弦相似度却仍然是 $1$。

这种尺度不变性（scale invariance）使余弦相似度成为嵌入上最近邻（nearest neighbor）检索（retrieval）的标准度量，也是对比学习（contrastive learning）目标的标准度量，例如 SimCLR :cite:`Chen.Kornblith.Norouzi.ea.2020`，它把同一张图像的两个视图所产生的嵌入的方向对齐。最初那个 Transformer 的注意力层（attention layer）做了不同的选择：它使用按 $1/\sqrt{d}$ 缩放的*未归一化*（unnormalized）点积（原因我们很快就推导），因此向量长度在那里仍然带有信息。许多后来的模型先把查询（query）和键（key）归一化（:numref:`subsec_qk-norm`），这就把得分（score）变回一个经过缩放的余弦。

### 随机方向的近正交性（Near-Orthogonality of Random Directions）

假设我们取两张彼此无关的图像，或两个彼此无关的嵌入。纯粹出于偶然，它们之间应当期望怎样的余弦相似度？没有一条基线（baseline），我们就无法判断一个观察到的余弦是否大得有意义。最干净的基线，是在单位球面（unit sphere）上均匀随机选取的一个方向，对空间的任何区域都没有偏好。

**命题（近正交性）。** 固定一个单位向量 $\mathbf{u} \in \mathbb{R}^d$，并设 $\mathbf{v}$ 从 $\mathbb{R}^d$ 的单位球面上均匀抽取。则 $\cos\theta = \mathbf{u}\cdot\mathbf{v}$ 满足

$$
\mathbb{E}[\cos\theta] = 0,
\qquad
\textrm{Var}(\cos\theta) = \frac{1}{d},
\qquad
\Pr\bigl(|\cos\theta| \ge \varepsilon\bigr) \le \frac{1}{d\,\varepsilon^2}
\quad \textrm{for every } \varepsilon > 0.
$$

**证明。** 因为球面上的均匀分布（uniform distribution）在旋转（rotation）下不变，我们可以旋转坐标，使得 $\mathbf{u} = \mathbf{e}_1$；于是 $\cos\theta = v_1$。这个分布在变号 $\mathbf{v} \mapsto -\mathbf{v}$ 之下也不变，因此 $\mathbb{E}[v_1] = 0$。由对称性，每个坐标都有相同的二阶矩（second moment） $\mathbb{E}[v_i^2]$。因为 $\sum_{i=1}^d v_i^2 = \|\mathbf{v}\|^2 = 1$，取期望（expectation）得到 $d\,\mathbb{E}[v_1^2] = \mathbb{E}\bigl[\sum_{i=1}^d v_i^2\bigr] = 1$，因此方差（variance） $\textrm{Var}(\cos\theta) = \mathbb{E}[v_1^2] = 1/d$。这个尾界（tail bound）立刻由 Chebyshev 不等式（Chebyshev's inequality）得出，$\Pr(|X - \mathbb{E}[X]| \ge \varepsilon) \le \textrm{Var}(X)/\varepsilon^2$（:numref:`sec_prob`）。$\blacksquare$

因此，两个随机方向之间的典型余弦是 $1/\sqrt{d}$ 这个量级。在 $d = 784$ 时，标准差（standard deviation）为 $1/28 \approx 0.036$，这意味着图像空间中的两个随机方向几乎总是离正交只有几度。Chebyshev 不等式把看到 $|\cos\theta| \ge 0.1$ 的概率（probability）界为 $1/(784 \cdot 0.01) \approx 0.13$，而真实概率不到 $0.01$。Chebyshev 不等式偏松，因为它只用到方差；更锐利的指数界（exponential bound）出现在 :numref:`sec_mdl-concentration-generalization`。

低维看起来完全不同（:numref:`fig_mdl-la-cosine-highd`）。在平面上（$d = 2$），一个固定方向与一个随机方向之间的角度在 $[0, \pi]$ 上均匀分布，因此落在离正交 $0.1$ 弧度之内，与落在离共线 $0.1$ 弧度之内一样可能（各约 $6\%$）。然而*余弦*堆积在 $\pm 1$ 附近，因为 $\cos\theta$ 在 $\theta = 0$ 与 $\theta = \pi$ 附近变平：$|\cos\theta| > 0.9$ 的概率约为 $0.29$，而 $|\cos\theta| < 0.1$ 只有 $0.06$。在 $d = 3$ 时，余弦在 $[-1, 1]$ 上均匀分布，这是 Archimedes 就已经知道的一个经典结果。从 $d = 4$ 起，密度（density）在 $0$ 处达到峰值；到 $d = 10$，它形成一个宽度为 $1/\sqrt{10} \approx 0.32$ 的钟形；到 $d = 1000$，它收窄成宽度大约 $0.03$ 的尖峰。

![维度 $d = 2$、$10$ 与 $1000$ 中，独立（independent）随机单位向量之间余弦的直方图（histogram）。在 $d = 2$ 时，尽管角度是均匀的，余弦仍堆积在 $\pm 1$ 附近。到 $d = 10$，它在 $0$ 周围形成一个钟形；到 $d = 1000$，它集中成宽度 $\approx 1/\sqrt{d}$ 的窄尖峰，与这条命题相符。](../img/mdl-la-cosine-highd.svg)
:label:`fig_mdl-la-cosine-highd`

让我们用模拟，在 $d = 784$ 中检验这条各向同性（isotropic）的基线。因为一个标准高斯（standard Gaussian）向量的分布是旋转不变的，把它归一化就产生一个均匀随机的单位向量。在同一个单元格里，我们还估计一个片刻后注意力要用到的方差：在 $64$ 维中，独立的标准正态（standard normal）向量 $\mathbf{q}$ 与 $\mathbf{k}$ 的 $\mathbf{q}\cdot\mathbf{k}$ 的方差。

```{.python .input #mdl-geometry-linear-algebraic-ops-near-orthogonality-of-random-directions-1}
rng = np.random.default_rng()
d = 784
U = rng.standard_normal((10000, d))
U /= np.linalg.norm(U, axis=1, keepdims=True)
V = rng.standard_normal((10000, d))
V /= np.linalg.norm(V, axis=1, keepdims=True)
q, k = rng.standard_normal((10000, 64)), rng.standard_normal((10000, 64))
np.std((U * V).sum(axis=1)), 1 / np.sqrt(d), np.var((q * k).sum(axis=1))
```

经验标准差与 $1/\sqrt{784} \approx 0.036$ 相符，而未归一化点积的方差接近 $64$，也就是这个维数。

然而真实数据很少看起来各向同性。两张彼此无关的 Fashion-MNIST 图像，表现得像近乎正交的向量吗？让我们抽取 $5{,}000$ 对随机的测试图像，测量它们的余弦：先在原始像素上，再在减去平均训练（training）图像之后。

```{.python .input #mdl-geometry-linear-algebraic-ops-near-orthogonality-of-random-directions-2}
def cosines(A, B):
    """Cosine similarity between corresponding rows of A and B."""
    return (A * B).sum(axis=1) / (np.linalg.norm(A, axis=1)
                                  * np.linalg.norm(B, axis=1))

i, j = rng.integers(0, len(X_test), (2, 5000))
mean_image = X_train.mean(axis=0)
raw = cosines(X_test[i], X_test[j])
centered = cosines(X_test[i] - mean_image, X_test[j] - mean_image)
raw.mean(), raw.std(), centered.mean(), centered.std()
```

差得远。原始图像的平均余弦大约是 $0.6$，标准差大约是 $0.18$，远不是 $0 \pm 0.036$。原因很简单：像素强度是非负的，因此每张图像都生活在 $\mathbb{R}^{784}$ 的同一个正卦限（positive orthant）里，负的点积不可能出现。减去均值图像把余弦的中心移到 $0$，但它们的标准差大约是 $0.34$，仍然几乎是各向同性值的十倍。由我们的命题，$0.34$ 的散布所对应的，只是八维或九维中的随机方向（$1/0.34^2$ 落在 $8$ 与 $9$ 之间）。从余弦来判断，中心化之后的图像表现得像一团生活在不到十维、而不是 $784$ 维中的点，这是我们将在 :numref:`sec_mdl-svd-low-rank` 中研究的低秩（low-rank）结构的早先一瞥。实用上，这意味着一个余弦只有在它突出于*同一个*数据集里彼此无关的那些对的散布之上时才算大；训练一个嵌入模型，所做的正是把相关的那些对推到这个背景之上。

### 注意力得分的尺度（The Scale of Attention Scores）

点积注意力（dot-product attention）（:numref:`sec_attention-scoring-functions`）用 $\mathbf{q}\cdot\mathbf{k}_j/\sqrt{d}$ 给查询 $\mathbf{q} \in \mathbb{R}^d$ 相对键 $\mathbf{k}_1, \mathbf{k}_2, \ldots$ 打分，再把这些得分送进 softmax :cite:`Vaswani.Shazeer.Parmar.ea.2017`。一段简短的方差计算解释 $\sqrt{d}$ 从何而来。假设 $\mathbf{q}$ 与 $\mathbf{k}$ 的全部 $2d$ 个分量相互独立，均值为 $0$、方差为 $1$。那么每个乘积 $q_i k_i$ 的均值为 $0$、方差为 $\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = 1$，并且不同的项不相关（uncorrelated），因为当 $i \neq j$ 时 $\mathbb{E}[(q_i k_i)(q_j k_j)] = \mathbb{E}[q_i]\,\mathbb{E}[k_i]\,\mathbb{E}[q_j]\,\mathbb{E}[k_j] = 0$。因此这 $d$ 项的方差相加：

$$
\textrm{Var}(\mathbf{q}\cdot\mathbf{k})
 = \sum_{i=1}^d \textrm{Var}(q_i k_i) = d.
$$

于是原始点积的标准差为 $\sqrt{d}$，它随头维度（head dimension）增长；除以 $\sqrt{d}$ 就恢复单位方差。没有这个缩放，softmax 会饱和成近乎独热（one-hot）的权重。对 $d = 64$，原始得分的标准差为 $8$，相差 $8$ 的两个得分得到的 softmax 权重是 $0.9997$ 与 $0.0003$；除以 $\sqrt{d} = 8$，权重回到健康的 $0.73$ 与 $0.27$。几何给出完全相同的缩放：每个向量的长度大约是 $\sqrt{d}$，而彼此无关的方向之间的余弦大约是 $1/\sqrt{d}$，因此它们的点积的典型大小是 $\sqrt{d}\cdot\sqrt{d}\cdot (1/\sqrt{d}) = \sqrt{d}$。

然而，近正交性并不会使彼此无关的键在数量很多时变得无害。尽管任何一个单独的无关余弦的尺度是 $1/\sqrt{d}$，$n$ 个独立的键之中*最大*的那个余弦按首阶像 $\sqrt{2\ln n / d}$ 那样增长。在一个大型检索索引里，这个最坏情形的背景匹配比 $1/\sqrt{d}$ 大好几倍，因此一个相关的键必须越过高得多的门槛，而这正是训练所安排的（:exref:`ex_mdl-geometry-linear-algebraic-ops-random-cosines` 给这个效应放上具体的数）。

## 超平面与决策边界（Hyperplanes and Decision Boundaries）

一个线性分类器对输入 $\mathbf{x}$ 问两个几何问题：它落在决策边界（decision boundary）的哪一侧，以及它离这条边界有多远？在本节中，我们把边界写成 $\mathbf{w}\cdot\mathbf{x} + b = 0$。

### 超平面与带符号距离（Hyperplanes and Signed Distance）

在平面上，这个方程定义一条直线，一个简短的例子说明 $\mathbf{w}$ 与 $b$ 各自的角色。取 $\mathbf{w} = (2, 1)$，$b = -1$。满足 $2x + y - 1 = 0$ 的点构成直线 $y = 1 - 2x$。这条直线上的每一个点 $\mathbf{x}$ 都满足 $\mathbf{w}\cdot\mathbf{x} = -b$，因此它在 $\mathbf{w}$ 上的阴影具有相同的带符号长度 :eqref:`eq_mdl-signed-length`：

$$
\frac{\mathbf{w}\cdot\mathbf{x}}{\|\mathbf{w}\|} = \frac{-b}{\|\mathbf{w}\|} = \frac{1}{\sqrt{5}}.
$$

几何上，这条直线垂直于 $\mathbf{w}$，并在带符号位置 $-b/\|\mathbf{w}\|$ 处穿过它，离原点的距离为 $|b|/\|\mathbf{w}\| = 1/\sqrt{5} \approx 0.45$。

到了更高的维度，什么也没有改变。$\mathbb{R}^d$ 中的一张*超平面*，是集合 $\{\mathbf{x} : \mathbf{w}\cdot\mathbf{x} + b = 0\}$，其中 $\mathbf{w} \neq \mathbf{0}$；我们称 $\mathbf{w}$ 为它的*法向量*（normal vector），称 $b$ 为它的*偏移*（offset）。它不过是子空间 $\mathbf{w}\cdot\mathbf{x} = 0$ 平移之后的一个副本，该子空间的维数是 $d - 1$（:numref:`subsec_mdl-rank`）：在 $\mathbb{R}^2$ 中是一条直线，在 $\mathbb{R}^3$ 中是一张平面，在图像空间里则是一张 $783$ 维的平坦薄片。超平面把 $\mathbb{R}^d$ 分成两个*半空间*（half-space），$\mathbf{w}\cdot\mathbf{x} + b > 0$ 与 $\mathbf{w}\cdot\mathbf{x} + b < 0$。调整 $b$，使超平面沿 $\mathbf{w}$ 平行于自身平移，而不会把它倾斜。

一个任意的点 $\mathbf{x}$ 离这张超平面有多远？在超平面上任取一点 $\mathbf{x}_0$，于是 $\mathbf{w}\cdot\mathbf{x}_0 = -b$。从 $\mathbf{x}$ 到超平面的距离，是位移 $\mathbf{x} - \mathbf{x}_0$ 在法向量 $\mathbf{w}$ 上的阴影的带符号长度，这就给出*带符号距离*

$$
\frac{\mathbf{w}\cdot(\mathbf{x} - \mathbf{x}_0)}{\|\mathbf{w}\|}
 = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}.
$$
:eqlabel:`eq_mdl-signed-distance`

注意 $\mathbf{x}_0$ 完全消失了：带符号距离只依赖于 $\mathbf{x}$、$\mathbf{w}$ 和 $b$。在 $\mathbf{w}$ 所指向的那一侧它为正，在相反的一侧为负，在超平面本身上为零。在我们的平面例子里，原点的带符号距离是 $-1/\sqrt{5}$，而点 $(1, 1)$ 的得分是 $\mathbf{w}\cdot\mathbf{x} + b = 2$，使它位于正侧，带符号距离为 $+2/\sqrt{5} \approx 0.89$；它在直线上的最近点是 $(1, 1) - (2/5)(2, 1) = (0.2, 0.6)$。点 $(0, 1)$ 的得分是 $0$，直接落在直线上（:numref:`fig_mdl-la-hyperplane`）。

![超平面 $\mathbf{w}\cdot\mathbf{x}+b=0$，法向量为 $\mathbf{w}$。左：对 $\mathbf{w}=(2, 1)$ 与 $b=-1$，超平面是直线 $2x+y=1$，离原点的距离为 $1/\sqrt{5}$；点 $(1, 1)$ 位于 $\mathbf{w}$ 所指向的那一侧，带符号距离为 $2/\sqrt{5}$，涂了阴影的半平面是 $\mathbf{w}\cdot\mathbf{x}+b>0$。右：在三维中，同一个方程定义一张平面。](../img/mdl-la-hyperplane.svg)
:label:`fig_mdl-la-hyperplane`

对一个带标签（label）的样本 $(\mathbf{x}, y)$，$y \in \{-1, +1\}$，我们还想知道它是否落在*正确*的一侧。把带符号距离乘以标签，就定义了*间隔*（margin） $y\,(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$：分类正确时它为正，而点在自己的半空间里陷得越深，它就越大。对任意 $c > 0$，重缩放 $(\mathbf{w}, b) \to (c\mathbf{w}, cb)$ 既不改变超平面，也不改变间隔，却把原始得分 $\mathbf{w}\cdot\mathbf{x} + b$ 乘上 $c$。因此，任何最大化原始得分的学习目标，都必须约束 $\mathbf{w}$ 的尺度。

### 最近均值分类器（The Nearest-Mean Classifier）
:label:`subsec_mdl-nearest-mean`

应当挑选哪一张超平面来分开两个类别？最简单的规则完全不需要迭代训练：把 $\mathbf{x}$ 分给均值离它更近的那个类别。值得注意的是，这条规则本身就是单独一张超平面。设 $\bar{\mathbf{x}}_0$ 与 $\bar{\mathbf{x}}_1$ 表示两个类别均值。把两个平方距离都展开，$\|\mathbf{x}\|^2$ 这一二次项在两边抵消：

$$
\begin{aligned}
\|\mathbf{x} - \bar{\mathbf{x}}_1\|^2 < \|\mathbf{x} - \bar{\mathbf{x}}_0\|^2
&\iff -2\,\mathbf{x}\cdot\bar{\mathbf{x}}_1 + \|\bar{\mathbf{x}}_1\|^2
      < -2\,\mathbf{x}\cdot\bar{\mathbf{x}}_0 + \|\bar{\mathbf{x}}_0\|^2 \\
&\iff (\bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0)\cdot\mathbf{x}
      - \tfrac12\bigl(\|\bar{\mathbf{x}}_1\|^2 - \|\bar{\mathbf{x}}_0\|^2\bigr) > 0.
\end{aligned}
$$

利用恒等式 $\|\mathbf{a}\|^2 - \|\mathbf{c}\|^2 = (\mathbf{a} - \mathbf{c})\cdot(\mathbf{a} + \mathbf{c})$，最后那个不等式变成 $\mathbf{w}\cdot\mathbf{x} + b > 0$，其中

$$
\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0,
\qquad
b = -\mathbf{w}\cdot\tfrac12\left(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1\right).
$$

因此「最近均值」就是那张垂直平分超平面（perpendicular bisector）：它的法向量从一个均值指向另一个，并且正好切过它们的中点。没有需要手工调节的阈值（threshold），而且这条规则对像素的均匀重缩放不变：把每个像素乘以 $c > 0$，就使 $\mathbf{w} \to c\mathbf{w}$、$b \to c^2 b$，从而把每个得分乘上 $c^2$，却不改变任何一个预测（prediction）（:exref:`ex_mdl-geometry-linear-algebraic-ops-nearest-centroid` 把这个不变性推广到旋转与平移（translation），并构造一种逐像素的重缩放，它*确实*会改变预测）。

在把这个分类器拿到 T 恤和裤子上检验之前，让我们先看两个类别均值，并计算它们之间的角度。

```{.python .input #geometry-linear-algebraic-ops-hyperplanes-2}
X0, X1 = X_train[y_train == 0], X_train[y_train == 1]    # t-shirts, trousers
mean_0, mean_1 = X0.mean(axis=0), X1.mean(axis=0)
d2l.show_images([mean_0.reshape(28, 28), mean_1.reshape(28, 28)], 1, 2,
                titles=['mean t-shirt', 'mean trousers'], cmap='Greys')
np.degrees(angle(mean_0, mean_1))
```

两张均值图像都很模糊，却一眼就能认出。它们只相距大约 $33^\circ$（余弦为 $0.84$），离正交很远，因为两件服装都占据画面明亮的中心。看见两个均值在角度上如此接近，可能会让我们悲观，但最近均值分类器并不要求这些均值正交；它只依赖它们的*差*。让我们在全部 $2{,}000$ 张 T 恤与裤子的测试图像上评估它。

```{.python .input #geometry-linear-algebraic-ops-hyperplanes-4}
w = mean_1 - mean_0
b = -w @ (mean_0 + mean_1) / 2
mask = (y_test == 0) | (y_test == 1)
X2, y2 = X_test[mask], y_test[mask]
predictions = X2 @ w + b > 0                              # True: trousers
np.mean(predictions == (y2 == 1))
```

这条规则把大约 $92\%$ 的测试图像分对，$2{,}000$ 张里只有 $169$ 张落在错误的一侧。我们所做的，只是对每个类别取平均，再查看每张测试图像落在一张超平面的哪一侧。

为了弄清剩下的错误从何而来，我们把每张测试图像压缩成单独一个数，也就是它到边界的带符号距离 :eqref:`eq_mdl-signed-distance`，并按类别画出直方图。

```{.python .input #geometry-linear-algebraic-ops-projection-histogram}
dist = (X2 @ w + b) / np.linalg.norm(w)         # signed distance to boundary
bins = np.linspace(dist.min(), dist.max(), 51)
counts = [np.histogram(dist[y2 == c], bins)[0] for c in (0, 1)]
top = max(counts[0].max(), counts[1].max())
d2l.plot([bins[:-1]] * 2 + [[0, 0]], counts + [[0, top]], 'signed distance',
         'number of images', fmts=('-', 'm--', 'k:'),
         legend=['t-shirts', 'trousers', 'boundary'], figsize=(5, 3))
```

两个类别形成分明的众数（mode），它们的尾部越过边界。T 恤形成一个以大约 $-4$ 为中心的宽隆起，而裤子在 $+4$ 附近形成一个更尖的峰，并拖着一条朝零延伸的长尾。平均而言，每个类别都坐落在自己的训练均值所对应的带符号距离附近，即 $\mp\|\mathbf{w}\|/2 \approx \mp 3.2$。让我们算出每个类别沿 $\mathbf{w}$ 的标准差，并数一数有多少样本落在错误的一侧，从而把这幅图量化。

```{.python .input #mdl-geometry-linear-algebraic-ops-the-nearest-mean-classifier-1}
(dist[y2 == 0].std(), dist[y2 == 1].std(),
 int((dist[y2 == 0] > 0).sum()), int((dist[y2 == 1] < 0).sum()))
```

沿 $\mathbf{w}$，T 恤的标准差约为 $2.4$，裤子约为 $1.7$，有 $101$ 张 T 恤和 $68$ 条裤子被分错。因为每个类别中心离边界都不到两个标准差，百分之几的错误率（error rate）完全在意料之中。注意中点规则的固有限制：它只看两个类别均值，无从计入任何一团点的大小或形状。把它用到看起来相像得多的、更难的成对类别上，例如 T 恤对衬衫（shirt），或者套衫（pullover）对外套（coat），会发生什么？

```{.python .input #mdl-geometry-linear-algebraic-ops-the-nearest-mean-classifier-2}
# t-shirt/trouser, t-shirt/shirt, pullover/coat
for a, c in [(0, 1), (0, 6), (2, 4)]:
    m_a = X_train[y_train == a].mean(axis=0)
    m_c = X_train[y_train == c].mean(axis=0)
    w_ac, b_ac = m_c - m_a, -(m_c - m_a) @ (m_a + m_c) / 2
    pair = (y_test == a) | (y_test == c)
    acc = np.mean((X_test[pair] @ w_ac + b_ac > 0) == (y_test[pair] == c))
    dist_ac = (X_test[pair] @ w_ac + b_ac) / np.linalg.norm(w_ac)
    sd_a, sd_c = (dist_ac[y_test[pair] == k].std() for k in (a, c))
    names = data.text_labels([a, c])
    print(f'{names[0]:>8} vs {names[1]:<9}accuracy {acc:.3f}   '
          f'||w||/2 {np.linalg.norm(w_ac) / 2:.2f}   '
          f'std along w {sd_a:.2f}, {sd_c:.2f}')
```

准确率（accuracy）急剧下降：T 恤对衬衫降到大约 $79\%$，套衫对外套降到大约 $72\%$。其余各列解释了原因。每个训练均值离边界的距离是 $\|\mathbf{w}\|/2$，而支配重叠的，是用每个类别沿 $\mathbf{w}$ 的标准差做单位来度量的这个距离。对 T 恤和裤子，这个间隙是 $1.4$ 到 $1.9$ 个标准差。对那两对更难的类别，它缩到只有 $0.6$ 到 $1.0$ 个标准差，因此放在中点的边界直接切过两个类别的主体。补救的办法，是把 $\mathbf{w}$ 从类别变化很大的那些方向上倾开，这正是 Fisher 线性判别（Fisher's linear discriminant）背后的想法（:exref:`ex_mdl-geometry-linear-algebraic-ops-fisher-direction`）。softmax 回归（softmax regression）更进一步，直接从数据里同时学习这个倾斜和这个偏移，而一个深度网络（deep network）则把输入本身变换到一种表征（representation）里，使这些类别近乎能被单独一张超平面分开（separable）。

### 层作为叠放的超平面（Layers as Stacked Hyperplanes）

神经网络的一个线性层并行地做许多次超平面检验。矩阵–向量积 $\mathbf{A}\mathbf{x}$ 的第 $i$ 个分量，是 $\mathbf{A}$ 的第 $i$ 行与 $\mathbf{x}$ 的点积，也就是相对法向量 $\mathbf{a}_i$ 的一个得分 $\mathbf{a}_i\cdot\mathbf{x}$；再加上一个偏置（bias）向量，就把每个分量变成一个超平面得分。例如，:numref:`sec_softmax` 中 Fashion-MNIST 上那个十类 softmax 层存着十个法向量 $\mathbf{w}_1, \ldots, \mathbf{w}_{10}$ 和十个偏移。因为它预测得分最高的类别，分开类别 $i$ 与 $j$ 的决策边界，就是它们两个得分相等处的超平面 $(\mathbf{w}_i - \mathbf{w}_j)\cdot\mathbf{x} + (b_i - b_j) = 0$。

为了具体看到这一点，取本章贯穿始终的矩阵 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 以及输入 $\mathbf{x} = (2, -1)$。第一行给出 $1\cdot 2 + 2\cdot(-1) = 0$，意味着 $\mathbf{x}$ 正好落在过原点、法向量为 $(1, 2)$ 的超平面上。第二行给出 $-2 - 3 = -5$，把 $\mathbf{x}$ 放在法向量为 $(-1, 3)$ 的超平面的负侧，带符号距离为 $-5/\sqrt{10} \approx -1.58$。把两个结果叠起来，得到 $\mathbf{A}\mathbf{x} = (0, -5)$。

逐行看 $\mathbf{A}\mathbf{x}$，线性层就呈现为一叠超平面检验，却留下两个根本问题没有回答：这个变换把哪些输入塌缩为零，以及它的作用何时可以反过来？逐列去读完全同一个乘积，就在 :numref:`sec_mdl-linear-maps` 中回答这两个问题。

## 小结

点积用完全相同的公式，把长度、角度和投影从平面推广到任意维度。投影到一条直线或一个子空间上，产生唯一的最近点，其特征是残差与目标空间正交；从这个单独的几何事实，推出 Cauchy–Schwarz 不等式（它使高维中的角度有良好定义）以及最小二乘的正规方程。Gram–Schmidt 正交化把任何一张张成列表变成一组标准正交基，从而给出 QR 分解中的 $\mathbf{Q}$ 因子。$\mathbb{R}^d$ 中的随机方向近乎正交，典型余弦是 $1/\sqrt{d}$ 这个量级，而真实的图像数据集远非各向同性，因此一个观察到的余弦，只有相对于同一分布（distribution）中彼此无关的那些对，才有意义。最后，最近均值分类器定义单独一张把两个类别均值平分的超平面：它在 T 恤对裤子上达到大约 $92\%$ 的准确率，但在视觉上相似的成对类别上降到 $72\%$–$79\%$，那里类别沿边界法向量的散布起了作用。

## 练习

1. [code] **随机向量之间的余弦。**
    1. 在 $d = 10{,}000$ 维中，把标准高斯向量归一化，抽取 $1{,}000$ 对独立的随机单位向量，并计算每一对的余弦。把经验标准差与近正交性命题所预言的 $1/\sqrt{d} = 0.01$ 比较，并报告观察到的最大 $|\cos\theta|$。
    1. 一个检索系统把一个查询与 $n$ 个键比较，返回余弦最大的那个键。把查询和键建模为 $d = 256$ 维中的独立随机单位向量。对 $n = 10$、$10^3$ 和 $10^5$，计算这 $n$ 个余弦的最大值，并与 $\sqrt{2\ln n / d}$ 比较，后者是 $n$ 个方差为 $1/d$ 的独立高斯抽取的最大值的首阶估计。在 $10^5$ 个键里作为最佳匹配出现时，一个无关的键能达到多大的余弦？用来宣布两个嵌入相关的阈值，应当如何随 $n$ 和 $d$ 缩放？
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-random-cosines`

1. **最近均值与不变性。** 最近均值规则在 $\mathbf{w}\cdot\mathbf{x} + b > 0$ 时把 $\mathbf{x}$ 分到类别 $1$，其中 $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$，$b = -\mathbf{w}\cdot\tfrac12(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1)$。
    1. 假设每一张训练图像和测试图像都经历同一个变换 $\mathbf{x} \mapsto c\mathbf{Q}\mathbf{x} + \mathbf{z}$，其中 $c > 0$，$\mathbf{Q}$ 是满足 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}$ 的方阵（square matrix），$\mathbf{z}$ 是一个固定向量，并且我们重新计算类别均值和 $b$。证明没有任何一个预测改变，并把这一点与正文中讨论的重缩放 $\mathbf{w} \to c\mathbf{w}$、$b \to c^2 b$ 联系起来。
    1. 把每个像素标准化（standardize）到单位方差，就是用一个正的对角矩阵 $\mathbf{D}$ 把 $\mathbf{x}$ 换成 $\mathbf{D}\mathbf{x}$。在 $\mathbb{R}^2$ 中构造两个类别均值和一个测试点，使这样一个 $\mathbf{D}$ 翻转所预测的类别。
    1. 在最近均值规则下有 $q$ 个类别时，证明分给类别 $i$ 的区域是 $q - 1$ 个半空间 $(\bar{\mathbf{x}}_i - \bar{\mathbf{x}}_j)\cdot\mathbf{x} + b_{ij} > 0$（$j \neq i$）的交集，并求出 $b_{ij}$。把它与 softmax 层的成对边界 $(\mathbf{w}_i - \mathbf{w}_j)\cdot\mathbf{x} + (b_i - b_j) = 0$ 比较：怎样选择权重和偏置，能使一个 softmax 层复现最近均值分类器？
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-nearest-centroid`

1. **正交投影与斜投影。**
    1. 设 $\mathbf{P}$ 满足 $\mathbf{P}^2 = \mathbf{P}$ 且 $\mathbf{P}^\top = \mathbf{P}$。证明对每一个 $\mathbf{x}$，$\mathbf{P}\mathbf{x}$ 落在 $\mathbf{P}$ 的列空间中，并且 $\mathbf{x} - \mathbf{P}\mathbf{x}$ 与该列空间正交。借助 Pythagoras 定理推出：$\mathbf{P}\mathbf{x}$ 是列空间中的最近点，而不必援引一组标准正交基。
    1. 矩阵 $\mathbf{P}_{\mathrm{o}} = \left(\begin{smallmatrix}1&1\\0&0\end{smallmatrix}\right)$ 满足 $\mathbf{P}_{\mathrm{o}}^2 = \mathbf{P}_{\mathrm{o}}$，但并不对称。对 $\mathbf{x} = (1, 1)$，计算 $\mathbf{P}_{\mathrm{o}}\mathbf{x}$，以及 $\mathbf{x}$ 到同一个列空间（第一条坐标轴）上的正交投影，并给出二者各自到 $\mathbf{x}$ 的距离。$\mathbf{P}_{\mathrm{o}}$ 沿着什么方向投影这些点？
    1. 证明任何一个满足 $\mathbf{P}^2 = \mathbf{P}$ 的矩阵，都把每一个 $\mathbf{x}$ 分解为 $\mathbf{P}\mathbf{x} + (\mathbf{x} - \mathbf{P}\mathbf{x})$，第一项在 $\mathbf{P}$ 的列空间中，第二项在它的零空间（null space） $\{\mathbf{z} : \mathbf{P}\mathbf{z} = \mathbf{0}\}$ 中。证明这两个子空间正交，当且仅当 $\mathbf{P}^\top = \mathbf{P}$。
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-projectors`

1. [code] **把边界倾斜。** ● 均值之差给出的法向量 $\boldsymbol{\Delta} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ 忽略了每个类别中的图像如何在均值周围散布。设 $\mathbf{C}$ 是训练集上两个类内协方差（covariance）矩阵的平均。Fisher 线性判别 :cite:`Fisher.1936` 选取使下式最大的法向量 $\mathbf{w}$

   $$
   J(\mathbf{w}) = \frac{(\mathbf{w}\cdot\boldsymbol{\Delta})^2}{\mathbf{w}^\top\mathbf{C}\mathbf{w}},
   $$

   也就是投影后的类别均值之间的平方分离，除以这些投影的类内方差。当 $\mathbf{C}$ 正定（positive definite）（对所有 $\mathbf{v} \neq \mathbf{0}$ 有 $\mathbf{v}^\top\mathbf{C}\mathbf{v} > 0$）时，它的逆（inverse） $\mathbf{C}^{-1}$ 存在，而最大值点为 $\mathbf{w} \propto \mathbf{C}^{-1}\boldsymbol{\Delta}$。（本题用到 :numref:`subsec_mdl-inverses` 中的矩阵逆、:numref:`subsec_mdl-psd` 中的正定性，以及 :numref:`subsec_mdl-condition-number` 中的条件数。）
    1. 证明对每一个 $c \neq 0$ 都有 $J(c\mathbf{w}) = J(\mathbf{w})$。当 $\mathbf{C} = s^2\mathbf{I}$ 时，用 Cauchy–Schwarz 不等式证明 $\boldsymbol{\Delta}$ 使 $J$ 最大。
    1. 用正文中 T 恤与裤子的数组 `X0` 和 `X1`，计算 $\mathbf{C}$，并令 $\bar s^2 = \operatorname{tr}(\mathbf{C})/784$ 为平均像素方差。对这些图像，$\mathbf{C}$ 的条件数大约是 $10^9$，因为有些边缘像素近乎常数。对 $\gamma \in \{10^{-4}, 10^{-2}, 1, 10^{2}, 10^{4}\}$，构造正则化（regularized）的法向量 $\mathbf{w}_\gamma = (\mathbf{C} + \gamma\bar s^2\mathbf{I})^{-1}\boldsymbol{\Delta}$，把边界放在两个均值的中点，并评估训练准确率与测试准确率。接下来，每个类别留出（hold out） $1{,}000$ 张训练图像，在其余图像上重新计算 $\mathbf{C}$ 和类别均值，用留出集上的验证（validation）准确率选择 $\gamma$，并用这个 $\mathbf{w}_\gamma$ 重新画出带符号距离的直方图。
    1. 为什么当 $\gamma \to \infty$ 时，$\mathbf{w}_\gamma$ 与 $\boldsymbol{\Delta}$ 对齐？为什么用 $\bar s^2$ 去缩放这个正则项，而不是加上 $\mathbf{I}$ 的一个固定倍数？
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-fisher-direction`

1. [code] **浮点中的 Gram–Schmidt 正交化。** ● Gram–Schmidt 正交化可以按两种代数上等价的顺序执行。经典 Gram–Schmidt（CGS）把 $\mathbf{a}_j - \sum_{i<j}(\mathbf{q}_i\cdot\mathbf{a}_j)\,\mathbf{q}_i$ 归一化来计算 $\mathbf{q}_j$，正如我们的两向量例子。修正的 Gram–Schmidt（modified Gram–Schmidt, MGS）先令 $\mathbf{v} = \mathbf{a}_j$，再对 $i = 1, \ldots, j-1$ 依次更新 $\mathbf{v} \leftarrow \mathbf{v} - (\mathbf{q}_i\cdot\mathbf{v})\,\mathbf{q}_i$，然后把 $\mathbf{v}$ 归一化。
    1. 证明在精确算术中，CGS 与 MGS 产生相同的向量。
    1. 实现这两种算法，并在 Hilbert 矩阵（Hilbert matrix） $\mathbf{H}_n$ 上运行，其分量为 $1/(i + j - 1)$，$n = 4, 6, 8, 10, 12$，这些矩阵的列近乎线性相关。对 CGS、MGS 和 `np.linalg.qr`，把 Frobenius 范数（Frobenius norm） $\|\mathbf{Q}^\top\mathbf{Q} - \mathbf{I}\|_F$ 对 $n$ 作图。对每种方法，$\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ 从哪个 $n$ 起不再充当投影，以 $\|\mathbf{P}^2 - \mathbf{P}\|_F$ 来衡量？
    1. 对每一列把 CGS 的减法步做两遍，第二遍作用在第一遍留下的向量上。所得的列离标准正交有多近，与 CGS 的单遍以及与 MGS 相比如何？比较进入第一遍与进入第二遍时沿 $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ 的分量的大小，从而解释这一改进。
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-gram-schmidt`

1. [extended] **装填近乎正交的方向。** ●● 尽管 $\mathbb{R}^d$ 至多容纳 $d$ 个两两正交的方向，它却可以装填多得多的方向，使两两之间的余弦保持很小。:citet:`Elhage.Hume.Olsson.ea.2022` 用这个几何来解释：宽度为 $d$ 的一层如何能以*叠加*（superposition）把多于 $d$ 个特征表示为近乎正交的方向。他们的特征是*稀疏*（sparse）的：每个特征只在一小部分输入上激活，因此一次只需要读出少数几个。设 $\mathbf{u}_1, \ldots, \mathbf{u}_n$ 是 $\mathbb{R}^d$ 中的单位向量，按行堆成 $\mathbf{U} \in \mathbb{R}^{n \times d}$，并令 $\mu = \max_{i \neq j}|\mathbf{u}_i\cdot\mathbf{u}_j|$ 表示它们最坏的成对干扰（interference）。
    1. 在坐标中展开 $\sum_{i,j}(\mathbf{u}_i\cdot\mathbf{u}_j)^2$，并证明它等于 $\sum_{k,l}\bigl(\sum_i u_{ik}u_{il}\bigr)^2$，也就是 $d \times d$ 矩阵 $\mathbf{U}^\top\mathbf{U}$ 的全部分量的平方和。用它的 $d$ 个对角项，连同形式为 $\sum_{k=1}^d a_k^2 \ge \bigl(\sum_k a_k\bigr)^2/d$ 的 Cauchy–Schwarz 不等式，为这个和给出下界，并注意到 $\sum_k (\mathbf{U}^\top\mathbf{U})_{kk} = n$。再用 $n + n(n-1)\mu^2$ 为原来的和给出上界，从而导出 *Welch 界*（Welch bound） :cite:`Welch.1974`：

       $$
       \mu^2 \ge \frac{n - d}{d\,(n - 1)}.
       $$

       对 $d = 32$、$n = 64$ 与 $n = 512$ 计算这个界。
    1. 对所有对做并界（union bound），表明独立的随机方向能使 $\mu \le \varepsilon$ 对数量级为 $e^{d\varepsilon^2/4}$ 的 $n$ 成立（:numref:`sec_mdl-concentration-generalization`）。对 $d = 32$ 以及 $n \in \{64, 128, 256, 512\}$，计算随机单位向量的 $\mu$，并与 Welch 界比较。
    1. 直接用优化来减小 $\mu$：对一个偶数幂，例如 $p = 10$，经由 $\mathbf{U}$ 上的梯度（gradient）步最小化 $\sum_{i \neq j}(\mathbf{u}_i\cdot\mathbf{u}_j)^{p}$，每一步之后把每一行重新归一化。对 $d \in \{16, 32, 48, 64\}$ 以及 $n \in \{d, 2d, 4d, 8d, 16d\}$，把随机向量、优化后的向量和 Welch 界的 $\mu$ 对 $n$ 作图。
    1. 用这些曲线，对每个 $d$ 估计使优化后的方向保持 $\mu \le 0.2$ 的最大 $n$。这个容量（capacity）如何随 $d$ 增长，与随机方向的速率 $e^{d\varepsilon^2/4}$ 相比如何？如果有些特征比另一些更重要，或者许多特征同时激活，你的结论会如何改变？
   :exlabel:`ex_mdl-geometry-linear-algebraic-ops-packing-directions`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/410)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1084)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1085)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1085)
:end_tab:


<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §33.1]{.kicker}

向量、角度与投影（Vectors, Angles, and Projections）<br>**点积 · 正交阴影 · Cauchy–Schwarz · 子空间与 QR · 高维余弦 · 超平面**
:::
:::

::: {.slide title="一次点积就把 92% 的测试图像分开（One Dot Product Classifies 92% of Test Images）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **机器学习中的三种几何运算：** 模型*比较*表征（相似性），*拟合*目标（最小二乘投影），并*分开*类别（超平面边界）。
- **$\mathbb{R}^{784}$ 中的一个具体检验：** 每一张 $28 \times 28$ 的 Fashion-MNIST 图像都是 $784$ 维空间中的一个点，那里无法作图。
- **最简单的分类器：** 把所有训练 T 恤和所有训练裤子取平均，再把每张测试图像分给类别均值更近的那一类——这条规则归结为一次点积，并达到 **$92\%$ 的测试准确率**。
:::

::: {.col .fig}
@!geometry-linear-algebraic-ops-hyperplanes-2
:::
:::
:::

::: {.slide title="作为点与作为位移的向量（Vectors as Points and as Displacements）"}
[向量几何]{.kicker}

::: {.cols .vc}
::: {.col}
- **点的观点：** 向量 $\mathbf{v} = (3, 2)$ 标出相对于原点 $\mathbf{0}$ 的一个固定坐标位置，把一个含 $n$ 个样本的数据集变成 $\mathbb{R}^d$ 中的一团 $n$ 个点。
- **方向的观点：** 同一个向量表示一个可以从任何地方出发的位移（向右 $3$ 步，向上 $2$ 步）；所有等长的平行箭头都表示同一个向量。
- **点积这台引擎：** $\mathbb{R}^d$ 中的每一个几何量都从同一个对称运算长出来（$|\mathbf{u}| = \sqrt{\mathbf{u}\cdot\mathbf{u}}$）：
  $$\mathbf{u}^\top\mathbf{v} = \mathbf{u}\cdot\mathbf{v} = \sum_{i=1}^d u_i v_i$$
:::

::: {.col .fig}
![](../img/mdl-la-vectors.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="尖端接尾端的加法与相对位移（Tip-to-Tail Addition and Relative Displacement）"}
[向量几何]{.kicker}

::: {.cols .vc}
::: {.col}
- **向量加法（$\mathbf{u} + \mathbf{v}$）：** 在位移的观点下，把两个向量相加，就是先沿箭头 $\mathbf{u}$ 走，再从它的尖端沿箭头 $\mathbf{v}$ 走。
- **向量减法（$\mathbf{u} - \mathbf{v}$）：** 因为 $\mathbf{u} = \mathbf{v} + (\mathbf{u} - \mathbf{v})$，差 $\mathbf{u} - \mathbf{v}$ 就是把点 $\mathbf{v}$ 带到点 $\mathbf{u}$ 的那支精确的位移箭头。
- **欧氏距离：** 两个数据点 $\mathbf{u}, \mathbf{v} \in \mathbb{R}^d$ 之间的距离，就是它们的差箭头的长度，$\|\mathbf{u} - \mathbf{v}\| = \sqrt{(\mathbf{u} - \mathbf{v})\cdot(\mathbf{u} - \mathbf{v})}$。
:::

::: {.col .fig}
![](../img/mdl-la-vector-add.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="到一条直线上的投影：最近的倍数（Projection onto a Line: Closest Multiple）"}
[正交投影]{.kicker}

::: {.cols .vc}
::: {.col}
- **一维拟合问题：** 给定 $\mathbf{v} = (1, 3)$ 和一个方向 $\mathbf{w} = (2, 1)$，哪一个标量倍数 $t\mathbf{w}$ 最接近 $\mathbf{v}$？
- **二次误差曲线：** 把平方误差展开，得到 $t$ 的一条凸抛物线：
  $$q(t) = \|\mathbf{v} - t\mathbf{w}\|^2 = \|\mathbf{w}\|^2 t^2 - 2(\mathbf{v}\cdot\mathbf{w})t + \|\mathbf{v}\|^2$$
- **唯一的最小值（$q'(t^\star) = 0$）：** 令 $2\|\mathbf{w}\|^2 t - 2(\mathbf{v}\cdot\mathbf{w}) = 0$，得到 $t^\star = (\mathbf{v}\cdot\mathbf{w})/(\mathbf{w}\cdot\mathbf{w})$。对我们的这对向量，$t^\star = 5/5 = 1$，给出阴影 $(2, 1)$ 和残差 $\mathbf{r} = (-1, 2)$。
:::

::: {.col .fig}
![](../img/mdl-la-projection.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="任意维度中的正交性与 Pythagoras 定理（Orthogonality and Pythagoras in Any Dimension）"}
[正交投影]{.kicker}

::: {.cols .vc}
::: {.col}
- **正交投影公式：** 最接近 $\mathbf{v}$ 的 $\mathbf{w} \neq \mathbf{0}$ 的倍数是 $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = \frac{\mathbf{v}\cdot\mathbf{w}}{\mathbf{w}\cdot\mathbf{w}}\mathbf{w}$，留下残差 $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v} \perp \mathbf{w}$。
- **Pythagoras 定理（$\mathbf{a}\cdot\mathbf{b} = 0$）：** 交叉项消失，因此 $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$（$10 = 5 + 5$）。
- **带符号的阴影长度：** 把 $t^\star$ 乘以 $\|\mathbf{w}\|$，得到 $(\mathbf{v}\cdot\mathbf{w})/\|\mathbf{w}\|$。
:::

::: {.col .fig .big}
@fig:ch33-la-pythagoras-split
:::
:::
:::

::: {.slide title="从直角三角形得到 Cauchy–Schwarz 不等式（Cauchy–Schwarz From a Right Triangle）"}
[高维中的角度]{.kicker}

::: {.cols .vc}
::: {.col}
- **Cauchy–Schwarz 不等式：** 对一切 $\mathbf{v}, \mathbf{w} \in \mathbb{R}^d$，有 $|\mathbf{v}\cdot\mathbf{w}| \le \|\mathbf{v}\|\,\|\mathbf{w}\|$，等号成立当且仅当 $\mathbf{v}$ 与 $\mathbf{w}$ 共线。
- **一行证明：** 从 Pythagoras 定理中丢掉 $\|\mathbf{r}\|^2 \ge 0$，得到 $\|\mathbf{v}\|^2 \ge \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 = (\mathbf{v}\cdot\mathbf{w})^2/\|\mathbf{w}\|^2$。
- **三角不等式：** 把 $2\mathbf{v}\cdot\mathbf{w}$ 界为 $2\|\mathbf{v}\|\|\mathbf{w}\|$，就证明 $\|\mathbf{v} + \mathbf{w}\| \le \|\mathbf{v}\| + \|\mathbf{w}\|$。
:::

::: {.col .fig .big}
@fig:ch33-la-cauchy-schwarz
:::
:::
:::

::: {.slide title="定义角度，并防备舍入（Defining Angles and Guarding Against Roundoff）"}
[高维中的角度]{.kicker}

::: {.cols .vc}
::: {.col}
- **高维角度：** Cauchy–Schwarz 不等式把余弦比值保持在 $[-1, 1]$ 内，从而定义 $\theta = \arccos\!\left(\frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\|\mathbf{w}\|}\right) \in [0, \pi]$。
- **浮点防护：** 共线向量可能舍入到 $1 + 2.2\times 10^{-16}$；始终把比值包进 `np.clip(cos, -1, 1)`。

@geometry-linear-algebraic-ops-dot-products-and-angles
:::

::: {.col .narrow}
@fig:ch33-la-angle-clip
:::
:::
:::

::: {.slide title="张成、线性无关、基与维数（Span, Linear Independence, Basis, and Dimension）"}
[子空间]{.kicker}

::: {.cols .vc}
::: {.col}
- **张成与子空间：** 全部线性组合构成的集合 $\operatorname{span}(\mathbf{v}_1, \ldots, \mathbf{v}_k) = \{\sum_{i=1}^k a_i \mathbf{v}_i\}$ 对加法与缩放封闭，形成一个过原点 $\mathbf{0}$ 的*子空间*。
- **线性无关：** 向量 $\mathbf{v}_1, \ldots, \mathbf{v}_k$ 线性无关，是指没有一个向量是冗余的——给出 $\sum_i a_i \mathbf{v}_i = \mathbf{0}$ 的唯一组合是 $a_1 = \cdots = a_k = 0$。
- **基与唯一坐标：** 子空间 $S$ 的一组基是一个无关的张成集；它的向量个数就是*维数* $\dim S$，而且每一个 $\mathbf{x} \in S$ 都有唯一的坐标 $(a_1, \ldots, a_k)$。
:::

::: {.col .fig}
![](../img/mdl-la-span.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="拟合一条直线就是投影到一张平面上（Fitting a Line Is Projecting onto a Plane）"}
[最小二乘]{.kicker}

::: {.cols .vc}
::: {.col}
- **$\mathbb{R}^3$ 中的候选子空间：** 在时刻 $\mathbf{t} = (0, 1, 2)$ 用 $C + Dt$ 去拟合 $\mathbf{y} = (6, 0, 0)$，就是在二维平面 $S = \operatorname{span}(\mathbf{1}, \mathbf{t})$ 中寻找最近的向量 $C\mathbf{1} + D\mathbf{t}$。
- **正交方程：** 残差 $\mathbf{r} = \mathbf{y} - C\mathbf{1} - D\mathbf{t}$ 必须垂直于整张平面 $S$，因此垂直于两个基向量（$\mathbf{1}\cdot\mathbf{r} = 6 - 3C - 3D = 0$ 以及 $\mathbf{t}\cdot\mathbf{r} = -3C - 5D = 0$）：
  $$3C + 3D = 6 \implies C = 5, \; D = -3$$
- **解与误差的拆分：** 最好的直线 $5 - 3t$ 给出预测向量 $(5, 2, -1)$ 和残差 $\mathbf{r} = (1, -2, 1)$，且 $\|\mathbf{y}\|^2 = 36 = 30 + 6$。
:::

::: {.col .fig}
![](../img/mdl-la-least-squares.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="子空间投影矩阵 P = QQᵀ（Subspace Projection Matrix P = QQᵀ）"}
[最小二乘]{.kicker}

::: {.cols .vc}
::: {.col}
- **标准正交基矩阵 $\mathbf{Q} \in \mathbb{R}^{n \times k}$：** 列 $\mathbf{q}_1, \ldots, \mathbf{q}_k$ 张成 $S$，且 $\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$。
- **唯一的最近点：** $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$ 投影到 $S$ 上，且 $\mathbf{x} - \mathbf{P}\mathbf{x} \perp S$，从而使 $\|\mathbf{x} - \mathbf{s}\|^2 = \|\mathbf{x} - \mathbf{P}\mathbf{x}\|^2 + \|\mathbf{P}\mathbf{x} - \mathbf{s}\|^2$ 最小。
- **投影的代数：** 幂等（idempotent）（$\mathbf{P}^2 = \mathbf{P}$），并且对称（$\mathbf{P}^\top = \mathbf{P}$）。
:::

::: {.col .fig .big}
@fig:ch33-la-projector-qqt
:::
:::
:::

::: {.slide title="正规方程与标准正交投影（Normal Equations vs. Orthonormal Projection）"}
[最小二乘]{.kicker}

::: {.cols .vc}
::: {.col}
- **正规方程：** $\mathbf{A}^\top(\mathbf{y} - \mathbf{A}\hat{\mathbf{x}}) = \mathbf{0} \implies \mathbf{A}^\top\mathbf{A}\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{y}$。
- **求解器为什么偏好 QR：** 构造 $\mathbf{A}^\top\mathbf{A}$ 会把 $\kappa(\mathbf{A})$ 平方，而 $\mathbf{A} = \mathbf{Q}\mathbf{R}$ 保持条件（conditioning）。

@mdl-geometry-linear-algebraic-ops-projection-onto-a-subspace
:::

::: {.col .fig}
@fig:ch33-la-normal-vs-qr
:::
:::
:::

::: {.slide title="Gram–Schmidt 正交化与 QR 分解（Gram–Schmidt and the QR Factorization）"}
[标准正交化]{.kicker}

::: {.cols .vc}
::: {.col}
- **依次投影：** 减去在 $\mathbf{q}_1, \ldots, \mathbf{q}_{j-1}$ 上的投影再归一化：$\mathbf{v}_j = \mathbf{a}_j - \sum_{i<j}(\mathbf{q}_i\cdot\mathbf{a}_j)\mathbf{q}_i$，$\mathbf{q}_j = \mathbf{v}_j/\|\mathbf{v}_j\|$。
- **算过的 $2 \times 2$ 一对：** $\mathbf{a}_1 = (3, 4) \implies \mathbf{q}_1 = (0.6, 0.8)$；$\mathbf{a}_2 = (1, 0) \implies \mathbf{v}_2 = (0.64, -0.48) \implies \mathbf{q}_2 = (0.8, -0.6)$。
- **上三角的 $\mathbf{A} = \mathbf{Q}\mathbf{R}$：** 把步骤倒过来，得到 $r_{ij} = \mathbf{q}_i\cdot\mathbf{a}_j$（$i \le j$）。
:::

::: {.col .fig .big}
@fig:ch33-la-gram-schmidt-qr
:::
:::
:::

::: {.slide title="手工 Gram–Schmidt 与 Householder QR（Gram–Schmidt by Hand vs. Householder QR）"}
[标准正交化]{.kicker}

把我们的两步 Gram–Schmidt 正交化与 `np.linalg.qr` 比较，可以确认二者构造出同一组标准正交基，直到列的符号翻转：

@mdl-geometry-linear-algebraic-ops-gram-schmidt-and-qr

::: {.d2l-note}
**浮点中的反射：** 数值库用 Householder 反射而不是经典 Gram–Schmidt 的减法来计算 $\mathbf{A} = \mathbf{Q}\mathbf{R}$，即使各列近乎共线，也能保持机器精度（machine precision）下的正交性。
:::
:::

::: {.slide title="高维空间中的余弦相似度（Cosine Similarity in High-Dimensional Space）"}
[高维几何]{.kicker}

::: {.cols .vc}
::: {.col}
- **尺度不变的方向度量：** 余弦相似度 $\cos\theta = (\mathbf{v}\cdot\mathbf{w})/(\|\mathbf{v}\|\|\mathbf{w}\|) \in [-1, 1]$ 度量纯粹的方向对齐。
- **亮度不变性：** 把一幅图像调暗到 $10\%$ 会改变欧氏距离，但 $\cos\theta = 1$ 不变。
- **检索与注意力：** 对比学习（SimCLR、CLIP）把向量归一化，而注意力使用 $\mathbf{q}\cdot\mathbf{k}/\sqrt{d}$。
:::

::: {.col .fig .big}
@fig:ch33-la-cosine-scale-invariance
:::
:::
:::

::: {.slide title="ℝᵈ 中的随机方向近乎正交（Random Directions in ℝᵈ Are Nearly Orthogonal）"}
[测度集中]{.kicker}

::: {.cols .vc}
::: {.col}
- **各向同性基线：** 固定一个单位向量 $\mathbf{u} \in \mathbb{R}^d$，并从单位球面上均匀抽取 $\mathbf{v}$。由旋转不变性，取 $\mathbf{u} = \mathbf{e}_1$，于是 $\cos\theta = v_1$。
- **均值与方差：** 符号对称给出 $\mathbb{E}[\cos\theta] = \mathbb{E}[v_1] = 0$，而 $\sum_{i=1}^d v_i^2 = 1$ 上的坐标对称迫使 $d\,\mathbb{E}[v_1^2] = 1$：
  $$\operatorname{Var}(\cos\theta) = \mathbb{E}[v_1^2] = \frac{1}{d}$$
- **集中成尖峰：** 典型的随机余弦按 $1/\sqrt{d}$ 缩放（在 $\mathbb{R}^{784}$ 中 $\approx 0.036$），并在 $0$（$90^\circ$）周围塌缩成一个窄尖峰。
:::

::: {.col .fig}
![](../img/mdl-la-cosine-highd.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="模拟随机余弦与真实图像余弦（Simulating Random vs. Real Image Cosines）"}
[测度集中]{.kicker}

把标准高斯向量归一化，证实了 $1/\sqrt{784} \approx 0.036$ 的散布，而真实的 Fashion-MNIST 测试图像表现得很不一样：

@mdl-geometry-linear-algebraic-ops-near-orthogonality-of-random-directions-1
:::

::: {.slide title="模拟随机余弦与真实图像余弦（续）（Simulating Random vs. Real Image Cosines (cont.)）"}
[测度集中]{.kicker}

@mdl-geometry-linear-algebraic-ops-near-orthogonality-of-random-directions-2
:::

::: {.slide title="真实数据为什么偏离各向同性基线（Why Real Data Depart From the Isotropic Baseline）"}
[数据几何]{.kicker}

::: {.cols .vc}
::: {.col}
- **正卦限平移（$\approx 0.60 \pm 0.18$）：** $[0, 1]^{784}$ 中的原始像素落在非负卦限里，那里的点积从不为负。
- **中心化之后的低有效维数（$\approx 0.00 \pm 0.34$）：** 减去均值图像把余弦的中心移到 $0$，但 $0.34$ 的散布对应 $d_{\text{eff}} = 1/0.34^2 \approx 8.6$ 维。
- **检索的基准规则：** 始终把余弦与来自*同一个*数据分布的随机对相比较。
:::

::: {.col .fig .big}
@fig:ch33-la-isotropic-vs-data
:::
:::
:::

::: {.slide title="点积注意力为什么要除以 √d（Why Dot-Product Attention Divides by √d）"}
[Transformer 几何]{.kicker}

::: {.cols .vc}
::: {.col}
- **方差的增长（$\operatorname{Var}(\mathbf{q}\cdot\mathbf{k}) = d$）：** 对独立的、单位方差的分量，$d$ 个不相关的乘积 $q_i k_i$ 加起来，标准差为 $\sqrt{d}$。
- **防止 softmax 饱和：** 在 $d = 64$ 时，原始得分有 $\sigma = 8$，使 $1\sigma$ 的差距变成 $(0.9997, 0.0003)$；除以 $\sqrt{d} = 8$ 恢复 $(0.73, 0.27)$。
- **跨 $n$ 个键的检索阈值：** $n$ 个随机键之中最大的背景余弦按 $\sqrt{2\ln n / d}$ 缩放。
:::

::: {.col .fig .big}
@fig:ch33-la-attention-sqrt-d
:::
:::
:::

::: {.slide title="超平面与到边界的带符号距离（Hyperplanes and Signed Distance to the Boundary）"}
[线性决策边界]{.kicker}

::: {.cols .vc}
::: {.col}
- **超平面方程：** 在 $\mathbb{R}^d$ 中，$\{\mathbf{x} : \mathbf{w}\cdot\mathbf{x} + b = 0\}$，法向量 $\mathbf{w} \neq \mathbf{0}$、偏移为 $b$，是一张 $(d-1)$ 维的平坦薄片，把空间分成两个半空间（$\gtrless 0$）。
- **带符号距离公式：** 在超平面上任取 $\mathbf{x}_0$（$\mathbf{w}\cdot\mathbf{x}_0 = -b$），并把 $\mathbf{x} - \mathbf{x}_0$ 投影到 $\mathbf{w}$ 上，得到：
  $$\text{dist}(\mathbf{x}) = \frac{\mathbf{w}\cdot(\mathbf{x} - \mathbf{x}_0)}{\|\mathbf{w}\|} = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}$$
- **几何间隔：** 对标签 $y \in \{-1, +1\}$，间隔 $y(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$ 在分类正确时为正，并且在 $(\mathbf{w}, b) \mapsto (c\mathbf{w}, cb)$ 下尺度不变。
:::

::: {.col .fig}
![](../img/mdl-la-hyperplane.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="最近均值分类就是一张超平面（Nearest-Mean Classification Is One Hyperplane）"}
[线性分类器]{.kicker}

::: {.cols .vc}
::: {.col}
- **二次项抵消：** 在 $\|\mathbf{x} - \bar{\mathbf{x}}_1\|^2 < \|\mathbf{x} - \bar{\mathbf{x}}_0\|^2$ 中，$\|\mathbf{x}\|^2$ 在两边抵消。
- **垂直平分：** 法向量 $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ 与中点偏移 $b = -\mathbf{w}\cdot\tfrac{1}{2}(\bar{\mathbf{x}}_0 + \bar{\mathbf{x}}_1)$ 在 T 恤对裤子上达到 $92\%$ 的准确率。

@geometry-linear-algebraic-ops-hyperplanes-4
:::

::: {.col .fig}
@fig:ch33-la-nearest-mean-bisector
:::
:::
:::

::: {.slide title="带符号距离的直方图与类别重叠（Signed-Distance Histogram and Class Overlap）"}
[误差分析]{.kicker}

::: {.cols .vc}
::: {.col}
- **沿 $\mathbf{w}$ 的一维投影：** 把全部 $2{,}000$ 张测试图像投影到法向量 $\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ 上，就把每张 $784$ 像素的图像压缩成它到边界的带符号距离 $(\mathbf{w}\cdot\mathbf{x} + b)/\|\mathbf{w}\|$。
- **类别均值在 $\mp\|\mathbf{w}\|/2 \approx \mp 3.2$（峰靠近 $\mp 4$）：** T 恤在负侧形成一个宽隆起（$\sigma \approx 2.4$），裤子在正侧形成一个更尖的峰（$\sigma \approx 1.7$）。
- **尾部重叠（$169$ 个错误）：** 因为边界离每个类别中心有 $1.4\sigma$ 到 $1.9\sigma$，尾部越过零（$101$ 张 T 恤和 $68$ 条裤子被分错）。
:::

::: {.col .fig}
@!geometry-linear-algebraic-ops-projection-histogram
:::
:::
:::

::: {.slide title="最近均值为什么在高方差的成对类别上失败（Why Nearest Mean Fails on High-Variance Pairs）"}
[分类器的局限]{.kicker}

- **信号与散布之比：** 中点规则只看类别质心（centroid） $\bar{\mathbf{x}}_0, \bar{\mathbf{x}}_1$，而忽略每团点沿 $\mathbf{w}$ 散布得多宽：

@!mdl-geometry-linear-algebraic-ops-the-nearest-mean-classifier-2

- **从 $92\%$ 降到 $72\%$：** 在视觉上相似的服装上（T 恤对衬衫，套衫对外套），半距离 $\|\mathbf{w}\|/2$ 缩到 $0.6\sigma$–$1.0\sigma$，切过两团点。
- **层作为叠放的超平面：** 线性层 $\mathbf{A}\mathbf{x} + \mathbf{b}$ 并行地计算 $m$ 个超平面得分（每行一个），而经由 Fisher 判别、softmax 回归或深度表征来学习，会把法向量从高方差方向上倾开。
:::

::: {.slide title="概念检查：投影、余弦与超平面（Concept Check: Projections, Cosines & Hyperplanes）"}
[概念检查]{.kicker}

1. **投影与 Pythagoras 定理：** 把 $\mathbf{v} = (3, 2)$ 投影到 $\mathbf{w} = (2, 1)$ 上，求出残差 $\mathbf{r}$，并验证 $\|\mathbf{v}\|^2 = \|\operatorname{proj}_{\mathbf{w}}\mathbf{v}\|^2 + \|\mathbf{r}\|^2$。
2. **注意力缩放：** 在一个维度 $d = 100$、查询与键的分量具有单位方差的 Transformer 头中，缩放之前原始点积 $\mathbf{q}\cdot\mathbf{k}$ 的标准差是多少？
3. **超平面的行观点：** 对 $\mathbf{A} = \left(\begin{smallmatrix}1&2\\-1&3\end{smallmatrix}\right)$ 与 $\mathbf{x} = (2, -1)$，$\mathbf{x}$ 到由 $\mathbf{A}$ 的两行定义的两张过原点超平面的带符号距离是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**
**1.** $t^\star = \frac{8}{5} = 1.6$，因此 $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = (3.2, 1.6)$，$\mathbf{r} = (-0.2, 0.4)$，且 $\mathbf{r}\cdot\mathbf{w} = 0$，$13 = 12.8 + 0.2$。
**2.** $\operatorname{Std}(\mathbf{q}\cdot\mathbf{k}) = \sqrt{d} = 10$，这就是注意力把得分除以 $\sqrt{100} = 10$ 的原因。
**3.** 第一行给出 $\mathbf{a}_1\cdot\mathbf{x} = 0$（正好落在超平面 1 上）；第二行给出 $\mathbf{a}_2\cdot\mathbf{x} = -5$，因此带符号距离为 $-5/\sqrt{10} \approx -1.58$。
:::
:::

::: {.slide title="小结：向量、角度与投影（Summary: Vectors, Angles, and Projections）"}
[要点]{.kicker}

| 概念 | 数学公式 | 关键性质 / 在深度学习中的角色 |
| :--- | :--- | :--- |
| **直线投影** | $\operatorname{proj}_{\mathbf{w}}\mathbf{v} = \frac{\mathbf{v}\cdot\mathbf{w}}{\mathbf{w}\cdot\mathbf{w}}\mathbf{w}$ | 残差 $\mathbf{r} = \mathbf{v} - \operatorname{proj}_{\mathbf{w}}\mathbf{v} \perp \mathbf{w}$；Pythagoras $\|\mathbf{v}\|^2 = \|\operatorname{proj}\|^2 + \|\mathbf{r}\|^2$ |
| **Cauchy–Schwarz 与角度** | $|\mathbf{v}\cdot\mathbf{w}| \le \|\mathbf{v}\|\|\mathbf{w}\|$, $\cos\theta = \frac{\mathbf{v}\cdot\mathbf{w}}{\|\mathbf{v}\|\|\mathbf{w}\|}$ | 在任意维度中把余弦保持在 $[-1, 1]$ 内；浮点算术中裁剪到 $[-1, 1]$ |
| **子空间投影** | $\mathbf{P} = \mathbf{Q}\mathbf{Q}^\top$（$\mathbf{Q}^\top\mathbf{Q} = \mathbf{I}_k$） | $S$ 中的唯一最近点；幂等（$\mathbf{P}^2 = \mathbf{P}$）且对称（$\mathbf{P}^\top = \mathbf{P}$） |
| **最小二乘与 QR** | $\mathbf{A}^\top\mathbf{A}\hat{\mathbf{x}} = \mathbf{A}^\top\mathbf{y}$，$\mathbf{A} = \mathbf{Q}\mathbf{R}$ | Gram–Schmidt / Householder QR 避免在正规方程里把 $\kappa(\mathbf{A})$ 平方 |
| **$\mathbb{R}^d$ 中的随机余弦** | $\mathbb{E}[\cos\theta] = 0$，$\operatorname{Var}(\cos\theta) = 1/d$ | 随机方向落在正交的 $\pm 1/\sqrt{d}$ 之内；注意力按 $1/\sqrt{d}$ 缩放 |
| **超平面与最近均值** | $\text{dist}(\mathbf{x}) = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}$，$\mathbf{w} = \bar{\mathbf{x}}_1 - \bar{\mathbf{x}}_0$ | 中点平分在 T 恤对裤子上达到 $92\%$；线性层叠放 $m$ 张超平面 |
:::
