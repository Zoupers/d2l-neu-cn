# 约束优化（Constrained Optimization）
:label:`sec_mdl-constrained-optimization-duality`

到目前为止，我们优化的每一个参数都可以取任何实数值，因此寻找最小值就是寻找梯度消失的点。深度学习里许多量没有这份自由。注意力权重必须非负并且和为一，梯度裁剪（gradient clipping）把一次更新的范数封顶在一个阈值，范数预算限制权重向量的大小，而支持向量机（support vector machine）要求每一个训练间隔至少为一。当变量必须留在可行集（feasible set）内部时，梯度在最优点很少消失，前面各节的零梯度检验也就垮掉。我们如何在约束下认出一个最优点，又如何把它算出来？

梯度裁剪给出最简单的具体例子。假定我们要把向量 $\mathbf{y} = (3, 4)$ 裁剪到范数至多为 $1$。把它重新缩放到单位长度返回 $(0.6, 0.8)$，这是单位圆盘上离 $\mathbf{y}$ 最近的点。换句话说，$(0.6, 0.8)$ 在圆盘 $\|\mathbf{x}\| \le 1$ 上极小化平方距离 $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，达到最优值 $f = 8$。然而那里的梯度是 $(-2.4, -3.2)$，远非零。使 $(0.6, 0.8)$ 最优的，是没有任何*允许*的方向降低 $f$：保持 $\|\mathbf{x}\| \le 1$ 的每一次移动，要么增大 $f$，要么在一阶上保持它不变。要处理这类问题，我们既需要零梯度条件的替代，也需要普通梯度下降的替代，后者单独使用会直接迈出可行集。

“梯度为零”的替代给每一个约束引入一个标量，称为它的*乘子*（multiplier），它度量最优解压向该约束有多用力。在 $(0.6, 0.8)$，边界沿外法向以强度 $4$ 推回，使得 $(-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$。乘子给我们一阶最优性条件：等式约束的拉格朗日条件（Lagrange condition），以及不等式的 Karush–Kuhn–Tucker（KKT）条件。与此同时，把 $(3, 4)$ 映到 $(0.6, 0.8)$ 的投影（projection）暗示一个直接算法：走一个普通梯度步，再投影回最近的可行点。而当硬边界被换成带折点的惩罚时，例如 lasso 加在每一个权重上的绝对值惩罚，投影推广为*近端步*（proximal step），它把小权重驱到精确的零。贯穿本节，凸性（convexity）（:numref:`sec_mdl-convexity`）是把这些条件变成全局最优保证、并确保我们的算法收敛的东西。

三个想法承载本节：KKT 条件及其对凸问题的充分性、刻画投影的钝角不等式，以及软阈值（soft-thresholding）。

```{.python .input #constrained-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #constrained-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #constrained-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #constrained-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 等式约束与拉格朗日乘子（Equality Constraints and Lagrange Multipliers）
:label:`subsec_mdl-lagrange-multipliers`

### 相切与拉格朗日条件（Tangency and the Lagrange Condition）

等式约束比不等式简单，因此让我们先把裁剪例子的实心圆盘换成它的边界：在单位圆上极小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，其中 $\mathbf{y} = (3, 4)$，单位圆写成 $h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$。更一般地，我们要在单独一条等式约束下极小化可微目标 $f : \mathbb{R}^n \to \mathbb{R}$，

$$
\min_{\mathbf{x}}\; f(\mathbf{x}) \quad \textrm{subject to} \quad h(\mathbf{x}) = 0.
$$

因为可行集是一张曲面（二维里是一条曲线）而不是满维区域，每一次可行移动都必须留在那张曲面上。

:numref:`fig_mdl-opt-lagrange-tangency` 说明最优的几何签名。假定我们站在一个可行点，那里 $f$ 的一张水平集（level set）*穿过*圆。则 $\nabla f$ 沿圆有一个非零分量，因此沿圆逆着那个分量滑动会降低 $f$ 而不离开可行集。这样的点不可能最优。最优只能出现在水平集与圆*相切*之处，使得沿圆的每一次移动在一阶上保持 $f$ 不变。因为相切曲线共享平行的法向量，在最优点 $\nabla f$ 必须是 $\nabla h$ 的标量倍数。

![在单位圆 $h(\mathbf{x})=0$ 上极小化 $f=\tfrac12\|\mathbf{x}-\mathbf{y}\|^2$，其中 $\mathbf{y}=(3,4)$。水平集穿过圆之处，$\nabla f$ 沿约束有分量，给出一个可行下降方向。在 $\mathbf{x}^\star=(0.6,0.8)$，水平集与圆相切，并且 $\nabla f=-4\,\nabla h$。对径点 $(-0.6,-0.8)$ 也满足相切条件，乘子 $\nu=-6$，并且是最大值。](../img/mdl-opt-lagrange-tangency.svg)
:label:`fig_mdl-opt-lagrange-tangency`

**命题（拉格朗日条件）。** *设 $\mathbf{x}^\star$ 是 $f$ 在 $\{\mathbf{x} : h(\mathbf{x}) = 0\}$ 上的一个局部极小值。假设 $f$ 在 $\mathbf{x}^\star$ 处可微，$h$ 在 $\mathbf{x}^\star$ 附近连续可微，并且 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$。则存在唯一的标量 $\nu^\star$，称为**拉格朗日乘子**（Lagrange multiplier），使得*

$$
\nabla f(\mathbf{x}^\star) + \nu^\star\,\nabla h(\mathbf{x}^\star) = \mathbf{0}.
$$
:eqlabel:`eq_mdl-opt-lagrange-condition`

用文字说，目标的梯度被约束法向量的一个倍数所平衡。这就是 :numref:`subsec_mdl-lagrange` 里证明的同一条拉格朗日条件，那里约束写成 $g(\mathbf{x}) = c$，条件写成 $\nabla f = \mu\,\nabla g$。令 $h = g - c$ 与 $\nu = -\mu$ 就调和两种形式；这里我们用加号，因为它匹配接下来引入的拉格朗日函数（Lagrangian）的符号。

检查 :numref:`fig_mdl-opt-lagrange-tangency` 里的切点 $(0.6, 0.8)$，我们有 $\nabla f = \mathbf{x} - \mathbf{y} = (-2.4, -3.2)$ 与 $\nabla h = \mathbf{x} = (0.6, 0.8)$。两个向量确实平行，$\nabla f = -4\,\nabla h$，给出 $\nu^\star = 4$。

假设 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ 是我们遇到的第一个**约束规范**（constraint qualification），并且它是本质的，而不是技术细节。考虑在 $h(\mathbf{x}) = x_1^2 + x_2^2 = 0$ 的约束下极小化 $f(\mathbf{x}) = x_1$。可行集只由单独一点 $\mathbf{0}$ 组成，它自动是最小值。然而 $\nabla f(\mathbf{0}) = (1, 0)$ 而 $\nabla h(\mathbf{0}) = \mathbf{0}$，因此没有任何乘子 $\nu^\star$ 能满足 :eqref:`eq_mdl-opt-lagrange-condition`。因为可行集塌缩成没有切方向的单独一点，相切论证无从下手。

### 拉格朗日函数（The Lagrangian）

注意我们有两个未知量 $\mathbf{x}$ 与 $\nu$，以及两条要求：梯度平行与可行性。两条要求都可以打包进 $(\mathbf{x}, \nu)$ 的单独一个函数的驻点性，这个函数称为**拉格朗日函数**，它把由乘子加权的约束加到目标上：

$$
\mathcal{L}(\mathbf{x}, \nu) = f(\mathbf{x}) + \nu\, h(\mathbf{x}).
$$
:eqlabel:`eq_mdl-opt-lagrangian-eq`

令 $\mathcal{L}$ 的全部偏导数为零，得到

$$
\nabla_{\mathbf{x}} \mathcal{L} = \nabla f + \nu\, \nabla h = \mathbf{0}
\qquad\textrm{and}\qquad
\frac{\partial \mathcal{L}}{\partial \nu} = h(\mathbf{x}) = 0,
$$

同时恢复 :eqref:`eq_mdl-opt-lagrange-condition` 与等式约束。这样，$\mathbf{x}$ 上的一个约束优化问题变成 $(\mathbf{x}, \nu)$ 上的一个无约束驻点问题。

让我们用拉格朗日函数求解单位圆问题。关于 $\mathbf{x}$ 的驻点性给出 $\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$，因此 $\mathbf{x} = \mathbf{y}/(1 + \nu)$ 必须落在过原点与 $\mathbf{y}$ 的直线上。再强制可行性 $\|\mathbf{x}\| = 1$，就要求 $|1 + \nu| = \|\mathbf{y}\| = 5$，产生两个解：

* $\nu = 4$：$\mathbf{x} = (0.6, 0.8)$，离 $\mathbf{y}$ 距离 $4$，$f = 8$；
* $\nu = -6$：$\mathbf{x} = (-0.6, -0.8)$，离 $\mathbf{y}$ 距离 $6$，$f = 18$。

第二个解是圆上离 $\mathbf{y}$ *最远*的点。这突出一条重要告诫：拉格朗日条件是必要的，不是充分的，因为它在 $f$ 沿曲面的每一个驻点都成立，包括极大值与鞍点。这里乘子的符号区分极小值与极大值。当我们在下一节转向不等式约束时，KKT 条件会把那个符号变成一条一般法则。

当有多条等式约束 $h_j(\mathbf{x}) = 0$（$j = 1, \ldots, p$）时，每一条约束得到自己的乘子，拉格朗日函数变成 $\mathcal{L} = f + \sum_j \nu_j h_j$。只要约束梯度 $\nabla h_j(\mathbf{x}^\star)$ 线性无关，同样的推理表明 $\nabla f(\mathbf{x}^\star)$ 落在约束法向的*张成*（span）里——也就是说，目标梯度被约束梯度的一个线性组合所平衡。

### 超平面上的最近点（The Closest Point on a Hyperplane）
:label:`subsec_mdl-closest-point`

带线性约束的最简单约束问题，是求超平面上离原点最近的点：在 $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$ 的约束下极小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|^2$。令 $\mathcal{L} = \tfrac12\|\mathbf{x}\|^2 + \nu(\mathbf{a}^\top\mathbf{x} - b)$ 的梯度为零，得到 $\mathbf{x} + \nu\mathbf{a} = \mathbf{0}$，因此最近点必须沿法向量 $\mathbf{a}$。把 $\mathbf{x} = -\nu\mathbf{a}$ 代入约束得到 $-\nu\|\mathbf{a}\|^2 = b$，从而固定 $\nu^\star = -b/\|\mathbf{a}\|^2$。因此解与最优值是

$$
\mathbf{x}^\star = \frac{b}{\|\mathbf{a}\|^2}\,\mathbf{a},
\qquad
p^\star = \frac{b^2}{2\,\|\mathbf{a}\|^2}.
$$

几何上，最近点坐在沿单位法向 $\mathbf{a}/\|\mathbf{a}\|$ 距离 $b/\|\mathbf{a}\|$ 处，匹配 :numref:`sec_mdl-geometry-linear-algebraic-ops` 的投影公式。

对 $\mathbf{a} = (3, 4)$ 与 $b = 5$，我们再次落到 $(0.6, 0.8)$，这次 $\nu^\star = -0.2$ 且 $p^\star = \tfrac12$：直线 $3x_1 + 4x_2 = 5$ 在 $(0.6, 0.8)$ 与单位圆相切。注意乘子不只是一个代数帮手。若我们把 $b$ 从 $5$ 拨到 $5.1$，把直线稍稍推离原点，最优值大约上升 $0.02 = -\nu^\star \cdot 0.1$。如 :numref:`subsec_mdl-shadow-prices` 将以完全的一般性表明的，这就是乘子始终度量的东西：最优值对移动其约束的敏感性。

## 不等式约束与 KKT 条件（Inequality Constraints and the KKT Conditions）
:label:`subsec_mdl-kkt-conditions`

### 起作用与不起作用的约束（Active and Inactive Constraints）

机器学习里大多数约束是单侧的：范数必须至多为 $r$，概率至少为 $0$，或资源预算不被超过。我们把不等式约束写成标准形式

$$
\min_{\mathbf{x}}\; f(\mathbf{x}) \quad \textrm{subject to} \quad g_i(\mathbf{x}) \le 0,\; i = 1, \ldots, m,
$$

使得每一个 $g_i$ 在其区域内部严格为负，沿边界为零。在解 $\mathbf{x}^\star$ 处，每一条不等式落入两种体制之一。若 $g_i(\mathbf{x}^\star) < 0$，约束是**不起作用的**（inactive）：解严格落在区域内部，因此局部上约束没有效果。若 $g_i(\mathbf{x}^\star) = 0$，约束是**起作用的**（active）：解正好坐在边界上，那里不等式表现得像等式。

梯度裁剪干净地说明两种体制。假定我们通过在 $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - r^2) \le 0$ 的约束下极小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，把向量 $\mathbf{y}$ 投影到半径为 $r$ 的欧氏球上。引入乘子 $\lambda$，$f + \lambda g$ 的驻点性给出 $(\mathbf{x} - \mathbf{y}) + \lambda\mathbf{x} = \mathbf{0}$，因此 $\mathbf{x} = \mathbf{y}/(1 + \lambda)$ 总是 $\mathbf{y}$ 的径向缩放。适用哪一种体制取决于 $\|\mathbf{y}\|$：

* 若 $\|\mathbf{y}\| \le r$，则 $\mathbf{y}$ 已经可行，并且直接极小化 $f$。约束不起作用，$\lambda^\star = 0$，并且 $\mathbf{x}^\star = \mathbf{y}$；例如 $\mathbf{y} = (0.3, 0.4)$ 与 $r = 1$ 保持不动。
* 若 $\|\mathbf{y}\| > r$，没有任何内点可以最优，因为任何内部极小值都必须是 $f$ 的无约束极小值，而唯一的无约束极小值是不可行点 $\mathbf{y}$。因此约束必须起作用，并且 $\|\mathbf{x}^\star\| = r$ 迫使 $\lambda^\star = \|\mathbf{y}\|/r - 1 > 0$。对 $\mathbf{y} = (3, 4)$ 与 $r = 1$，我们得到 $\lambda^\star = 4$、$\mathbf{x}^\star = (0.6, 0.8)$ 与 $p^\star = \tfrac12 \cdot 4^2 = 8$。

两种情形塌缩成单独一条公式

$$
\mathbf{x}^\star = \frac{\mathbf{y}}{\max\left(1,\; \|\mathbf{y}\|/r\right)},
$$

它放过短向量，并把长向量重新缩放到范数 $r$。应用到梯度向量上，这就是*梯度裁剪* :cite:`Pascanu.Mikolov.Bengio.2013`。在代码里，情形分裂变成单独一个 `max`，并且我们可以直接检查：在裁剪点，$f$ 的梯度被 $\lambda^\star$ 乘以约束梯度 $\nabla g(\mathbf{x}) = \mathbf{x}$ 所抵消。

```{.python .input #mdl-constrained-optimization-duality-active-and-inactive-constraints}
y, r = np.array([3.0, 4.0]), 1.0
lam = max(np.linalg.norm(y) / r - 1, 0.0)    # multiplier: 0 if y is inside the ball
x = y / (1 + lam)                            # x* = y / max(1, |y|/r)
print('x* =', x, ' lambda* =', lam, ' f(x*) =', 0.5 * ((x - y)**2).sum())
print('grad f(x*) =', x - y, ' lambda* grad g(x*) =', lam * x,
      ' sum =', (x - y) + lam * x)
```

尽管 $\nabla f$ 远非零，驻点性仍然成立：目标梯度 $(-2.4, -3.2)$ 与边界的推力 $(2.4, 3.2)$ 之和为零，乘子 $\lambda^\star = 4$ 给出它们长度之比。

注意乘子符号的几何含义。因为离开球时 $g(\mathbf{x})$ 增大，它的梯度 $\nabla g = \mathbf{x}$ 指向外侧。驻点性写成 $-\nabla f = \lambda\nabla g$ 且 $\lambda > 0$，说的是下坡方向 $-\nabla f$ 向外拉，而边界墙推回来。若 $-\nabla f$ 改为指向内侧，我们就可以迈进球的内部以降低 $f$，因此该点不可能最优。负乘子因此被排除：$\lambda = -6$ 会选出圆上的远点 $(-0.6, -0.8)$，它是圆盘上的极大值而不是极小值。与等式约束不同，不等式墙只朝一个方向推。

### Karush–Kuhn–Tucker 条件（The Karush–Kuhn–Tucker Conditions）

把不等式约束与等式约束合在一起，得到一般优化问题

$$
\min_{\mathbf{x}}\; f(\mathbf{x}) \quad \textrm{subject to} \quad
g_i(\mathbf{x}) \le 0,\; i = 1, \ldots, m, \qquad h_j(\mathbf{x}) = 0,\; j = 1, \ldots, p.
$$
:eqlabel:`eq_mdl-opt-standard-problem`

它的**拉格朗日函数**给每一条约束分配一个乘子，并且不等式乘子必须非负：

$$
\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})
= f(\mathbf{x}) + \sum_{i=1}^m \lambda_i\, g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j\, h_j(\mathbf{x}),
\qquad \lambda_i \ge 0.
$$
:eqlabel:`eq_mdl-opt-lagrangian`

在任何满足约束规范的局部极小值 $\mathbf{x}^\star$ 处（我们在下一小节说明是哪些），存在满足四条 **Karush–Kuhn–Tucker（KKT）条件**的乘子 :cite:`Karush.1939,Kuhn.Tucker.1951`：

$$
\begin{aligned}
&\textrm{stationarity:}
&& \nabla f(\mathbf{x}^\star) + \textstyle\sum_i \lambda_i^\star \nabla g_i(\mathbf{x}^\star) + \sum_j \nu_j^\star \nabla h_j(\mathbf{x}^\star) = \mathbf{0}, \\
&\textrm{primal feasibility:}
&& g_i(\mathbf{x}^\star) \le 0, \qquad h_j(\mathbf{x}^\star) = 0, \\
&\textrm{dual feasibility:}
&& \lambda_i^\star \ge 0, \\
&\textrm{complementary slackness:}
&& \lambda_i^\star\, g_i(\mathbf{x}^\star) = 0 \quad \textrm{for every } i.
\end{aligned}
$$
:eqlabel:`eq_mdl-opt-kkt`

前三条条件我们已经在例子里见过：梯度的平衡、约束本身的满足，以及不等式乘子的单向符号限制。第四条，**互补松弛**（complementary slackness），陈述对每一个 $i$，$\lambda_i^\star$ 与 $g_i(\mathbf{x}^\star)$ 至少有一个必须消失。因此，每一条不起作用的约束（$g_i(\mathbf{x}^\star) < 0$）自动得到 $\lambda_i^\star = 0$，并从驻点方程里掉出去。记住一种微妙的不对称：正乘子保证约束起作用，但起作用的约束仍可以有 $\lambda_i^\star = 0$，如果它碰巧碰到 $\mathbf{x}^\star$ 却不施加任何力。在球投影例子里，互补松弛编码了我们用手做的精确情形分裂，并且在 $(0.6, 0.8)$ 我们有 $\lambda^\star g(\mathbf{x}^\star) = 4 \cdot 0 = 0$。

:numref:`fig_mdl-opt-kkt-active-set` 同时展示驻点性与对偶可行性的几何。在最优点，下降方向 $-\nabla f$ 必须是起作用约束外法向的非负线性组合。等价地，$-\nabla f$ 落在那些外法向所张成的锥（*法锥*，normal cone）之内，而不起作用的约束什么也不贡献。

![由两条不等式约束定义的可行域上 KKT 条件的几何。在 (a) 中，一条约束在 $\mathbf{x}^\star$ 起作用，另一条不起作用：$-\nabla f$ 与起作用的外法向对齐，$\lambda_1 > 0$，而 $\lambda_2 = 0$。在 (b) 中，两条约束在一个角上起作用，因此 $-\nabla f$ 必须落在由两条外法向张成的阴影法锥里。橙色弧显示 $f$ 在其无约束极小化点（+）周围的水平集。](../img/mdl-opt-kkt-active-set.svg)
:label:`fig_mdl-opt-kkt-active-set`

像拉格朗日条件一样，KKT 条件是一阶条件，单独并不充分。考虑在 $[-1, 1]$ 上极小化 $f(x) = -x^2$，写成 $x - 1 \le 0$ 与 $-1 - x \le 0$。在 $x = 0$，梯度消失，两条约束都不起作用，把两个乘子都设为零满足全部四条 KKT 条件——然而 $x = 0$ 是*极大值*。真正的极小值 $x = \pm 1$ 也是 KKT 点，每一个在其起作用的边界约束上有乘子 $2$。

### 约束规范与充分性（Constraint Qualifications and Sufficiency）
:label:`subsec_mdl-constraint-qualifications`

这留下两个互补的问题。第一，局部极小值何时*保证*满足 KKT 条件？第二，KKT 点何时*保证*是极小值？

对第一个问题，答案与等式情形平行：只要约束规范成立，极小值就必须满足 KKT 条件。最常见的一般条件是*线性无关约束规范*（linear independence constraint qualification, LICQ）。假定 $\mathbf{x}^\star$ 是 :eqref:`eq_mdl-opt-standard-problem` 的一个局部极小值，且 $f$、$g_i$ 与 $h_j$ 连续可微。若全部起作用不等式约束的梯度连同全部等式约束的梯度，$\{\nabla g_i(\mathbf{x}^\star) : g_i(\mathbf{x}^\star) = 0\} \cup \{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\}$，线性无关，则保证存在满足 :eqref:`eq_mdl-opt-kkt` 的乘子（:citet:`Nocedal.Wright.2006`，第 12 章）。LICQ 直接推广 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$，练习 :exref:`ex_mdl-constrained-degenerate-constraints` 说明它失败时可能出什么错。

对凸问题，有一条简单得多的检查，只需要找出单独一个可行点，而不必在未知解处检查梯度。当 $f$ 与每一个 $g_i$ 都凸、并且每一个 $h_j$ 都仿射时，称问题 :eqref:`eq_mdl-opt-standard-problem` 为*凸*的。一个凸问题满足 **Slater 条件**（Slater's condition） :cite:`Slater.1950`，如果存在一点 $\bar{\mathbf{x}}$ 使得

$$
\begin{aligned}
g_i(\bar{\mathbf{x}}) &< 0 \quad\textrm{for every } g_i \textrm{ that is not affine}, \\
g_i(\bar{\mathbf{x}}) &\le 0 \quad\textrm{for every affine } g_i, \\
h_j(\bar{\mathbf{x}}) &= 0 \quad\textrm{for every } j.
\end{aligned}
$$
:eqlabel:`eq_mdl-opt-slater`

用白话说，$\bar{\mathbf{x}}$ 必须可行，并且严格落在每一条弯曲不等式约束的内部；若全部约束都是仿射的，则仅仅可行性就已经满足 Slater 条件。（当 $f$ 或某个 $g_i$ 只在 $\mathbb{R}^n$ 的一个子集上有定义时——这里不会发生——$\bar{\mathbf{x}}$ 还必须落在该定义域的相对内部。）对欧氏球，$\bar{\mathbf{x}} = \mathbf{0}$ 立刻可行，因为 $g(\mathbf{0}) = -r^2/2 < 0$。只要 Slater 条件对一个带可微 $f$ 与 $g_i$ 的凸问题成立，每一个极小值都是 KKT 点 :cite:`Boyd.Vandenberghe.2004`。更深的理由是强对偶（strong duality），:numref:`subsec_mdl-strong-duality` 从同一条条件导出它。

凸性也解决第二个问题，给出本节最有用的单独一条结果。

**命题（凸性下的 KKT 充分性）。** *在问题 :eqref:`eq_mdl-opt-standard-problem` 中，设 $f$ 与每一个 $g_i$ 凸且可微，每一个 $h_j$ 仿射。若 $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 满足 KKT 条件 :eqref:`eq_mdl-opt-kkt`，则 $\mathbf{x}^\star$ 是全局极小值。*

**证明。** 定义 $\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$。因为 $\lambda_i^\star \ge 0$，$\varphi$ 是凸函数的非负组合加上仿射项，因此 $\varphi$ 是凸的。驻点性说 $\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$，这意味着 $\mathbf{x}^\star$ 是 $\varphi$ 在整个 $\mathbb{R}^n$ 上的*全局*极小化点。现在任取一个可行的 $\mathbf{x}$。因为 $\lambda_i^\star \ge 0$、$g_i(\mathbf{x}) \le 0$ 且 $h_j(\mathbf{x}) = 0$，我们有

$$
f(\mathbf{x}) \;\ge\; f(\mathbf{x}) + \sum_i \lambda_i^\star g_i(\mathbf{x}) + \sum_j \nu_j^\star h_j(\mathbf{x})
= \varphi(\mathbf{x}) \;\ge\; \varphi(\mathbf{x}^\star)
= f(\mathbf{x}^\star),
$$

其中最后的等式来自互补松弛（$\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$）与原可行性（$h_j(\mathbf{x}^\star) = 0$）。$\blacksquare$

注意藏在这条短证明里的一条更宽的原则。对*任何*固定的、满足 $\boldsymbol{\lambda} \ge 0$ 的乘子，第一条不等式对每一个可行的 $\mathbf{x}$ 成立，因此在 $\mathbf{x}$ 上极小化拉格朗日函数总给出约束最优的一个下界；在 KKT 乘子处，那个下界是精确的。:numref:`sec_mdl-lagrangian-duality` 从这一观察建造整套对偶理论。因此对凸问题，KKT 条件总是充分的——并且在 Slater 条件下它们也是必要的，完全刻画全局极小值。

## 投影与投影梯度下降（Projections and Projected Gradient Descent）
:label:`subsec_mdl-projected-gd`

KKT 条件告诉我们如何*认出*一个最优，并且对简单约束它们让我们用手解出一个。要更一般地*计算*解，我们把梯度下降与最近可行点运算配对：走一个标准梯度步，每当它离开可行集，就把它投影回去。

### 到凸集上的投影（Projection onto a Convex Set）

对非空闭凸集 $C \subseteq \mathbb{R}^n$，点 $\mathbf{y}$ 到 $C$ 上的**投影**是 $C$ 中离 $\mathbf{y}$ 最近的唯一点，

$$
\Pi_C(\mathbf{y}) = \mathop{\mathrm{argmin}}_{\mathbf{x} \in C}\; \tfrac12 \|\mathbf{x} - \mathbf{y}\|^2.
$$

为什么总存在唯一的极小化点？因为我们可以把 $C$ 与以 $\mathbf{y}$ 为心的一个大闭球相交而不排除最优；那个交是闭且有界的（因此紧），所以连续目标在那里达到最小值。平方距离的严格凸性随后排除并列，使 $\Pi_C$ 成为一个良定义的映射。

我们已经闭式算出两个投影：到超平面上（最近点问题）以及到球上（裁剪公式）。到半空间 $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \ge b\}$ 上的投影立刻从超平面公式得出。若 $\mathbf{y}$ 已经满足不等式，我们放过它；若它违反，我们沿 $\mathbf{a}$ 直走到边界超平面上：

$$
\Pi(\mathbf{y}) = \mathbf{y} + \frac{\max(0,\; b - \mathbf{a}^\top\mathbf{y})}{\|\mathbf{a}\|^2}\,\mathbf{a}.
$$

到闭凸集上的投影服从一条出奇干净的几何刻画。设 $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$ 是 $C$ 上 $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ 的极小化点。对任何其他点 $\mathbf{x} \in C$，凸性保证从 $\hat{\mathbf{x}}$ 到 $\mathbf{x}$ 的整条线段留在 $C$ 内部。因此从 $\hat{\mathbf{x}}$ 朝 $\mathbf{x}$ 移动不能在一阶上减小目标，所以它的方向导数非负：$(\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$。翻转符号得到**钝角不等式**（obtuse-angle inequality）（或变分不等式）：

$$
\left(\mathbf{y} - \Pi_C(\mathbf{y})\right)^\top \left(\mathbf{x} - \Pi_C(\mathbf{y})\right) \;\le\; 0
\qquad \textrm{for all } \mathbf{x} \in C.
$$
:eqlabel:`eq_mdl-opt-proj-variational`

几何上，*残差*向量 $\mathbf{y} - \Pi_C(\mathbf{y})$ 与从 $\Pi_C(\mathbf{y})$ 到每一个点 $\mathbf{x} \in C$ 的向量成至少 $90^\circ$ 的角（:numref:`fig_mdl-opt-projection-inequality`，图 (a)）。换一种说法，过 $\Pi_C(\mathbf{y})$、以 $\mathbf{y} - \Pi_C(\mathbf{y})$ 为法向的超平面是 $C$ 的一张*支撑超平面*，把整个集合 $C$ 留在它的远侧。

![(a) 残差 $\mathbf{y}-\Pi_C(\mathbf{y})$ 与进入 $C$ 的每一个方向成至少 $90^\circ$ 的角，因此 $C$ 完全落在过 $\Pi_C(\mathbf{y})$ 的支撑线的远侧。(b) 到闭凸集上的投影从不增大距离：$\|\mathbf{u}-\mathbf{v}\|\le\|\mathbf{x}-\mathbf{x}'\|$。](../img/mdl-opt-projection-inequality.svg)
:label:`fig_mdl-opt-projection-inequality`

让我们在贯穿例子上检查这条不等式。对投影到单位圆盘上的 $\mathbf{y} = (3, 4)$，残差是 $(2.4, 3.2) = 4\,(0.6, 0.8)$——再次是乘子乘以外法向。对任何满足 $\|\mathbf{x}\| \le 1$ 的 $\mathbf{x}$，

$$
(2.4, 3.2)^\top\bigl(\mathbf{x} - (0.6, 0.8)\bigr) = 4\,(0.6x_1 + 0.8x_2) - 4 \;\le\; 4\,\|\mathbf{x}\| - 4 \;\le\; 0,
$$

其中第一条不等式用了 Cauchy–Schwarz，$\mathbf{u}^\top\mathbf{v} \le \|\mathbf{u}\|\,\|\mathbf{v}\|$。这里的支撑线是 $3x_1 + 4x_2 = 5$，正是最近点例子里的那张超平面。

同样重要的是，钝角不等式也是*充分的*。假定某一点 $\hat{\mathbf{x}} \in C$ 满足 :eqref:`eq_mdl-opt-proj-variational`，并记 $\varphi(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，它在 $\hat{\mathbf{x}}$ 处的梯度是 $\hat{\mathbf{x}} - \mathbf{y}$。因为凸可微函数总落在它的切平面之上（:numref:`sec_mdl-convexity`），我们有 $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}})$。由假设，最后一项对每一个 $\mathbf{x} \in C$ 非负，因此 $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}})$ 在整个 $C$ 上成立，证明 $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$。因此 :eqref:`eq_mdl-opt-proj-variational` *完全刻画*投影。投影算法所需的每一条性质都直接从它流出，首先是投影从不拉伸距离。

**命题（投影是非扩张的）。** *对非空闭凸集 $C$ 以及一切 $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$，*

$$
\|\Pi_C(\mathbf{x}) - \Pi_C(\mathbf{y})\| \;\le\; \|\mathbf{x} - \mathbf{y}\|.
$$

**证明。** 令 $\mathbf{u} = \Pi_C(\mathbf{x})$ 与 $\mathbf{v} = \Pi_C(\mathbf{y})$。把 :eqref:`eq_mdl-opt-proj-variational` 用两次——先在 $\mathbf{x}$ 处取 $\mathbf{v} \in C$，再在 $\mathbf{y}$ 处取 $\mathbf{u} \in C$——得到

$$
(\mathbf{x} - \mathbf{u})^\top(\mathbf{v} - \mathbf{u}) \le 0,
\qquad
(\mathbf{y} - \mathbf{v})^\top(\mathbf{u} - \mathbf{v}) \le 0.
$$

把这两条不等式相加得到 $(\mathbf{x} - \mathbf{y} - (\mathbf{u} - \mathbf{v}))^\top(\mathbf{v} - \mathbf{u}) \le 0$，重排为

$$
\|\mathbf{u} - \mathbf{v}\|^2 \;\le\; (\mathbf{x} - \mathbf{y})^\top (\mathbf{u} - \mathbf{v})
\;\le\; \|\mathbf{x} - \mathbf{y}\|\, \|\mathbf{u} - \mathbf{v}\|
$$

由 Cauchy–Schwarz。除以 $\|\mathbf{u} - \mathbf{v}\|$ 完成证明（而当 $\|\mathbf{u} - \mathbf{v}\| = 0$ 时断言是平凡的）。$\blacksquare$

:numref:`fig_mdl-opt-projection-inequality` 的图 (b) 直观地描绘这一点：圆盘外的两点总是至少与它们的投影一样远。这里 $C$ 的凸性是本质的。取非凸的两点集 $C = \{-1, 1\}$：则 $y = 0.01$ 投影到 $1$，而 $y = -0.01$ 投影到 $-1$，把输入间隙 $0.02$ 变成输出间隙 $2$——并且在 $y = 0$ 投影甚至不唯一。投影到非凸集上可以既不连续又多值。

### 投影梯度下降（Projected Gradient Descent）

**投影梯度下降**（projected gradient descent, PGD）通过在每一步梯度之后投影，把投影变成一个迭代求解器：

$$
\mathbf{x}_{k+1} = \Pi_C\left(\mathbf{x}_k - \eta\, \nabla f(\mathbf{x}_k)\right).
$$
:eqlabel:`eq_mdl-opt-pgd`

每一个迭代点按构造保持可行。更好的是，PGD 的不动点恰好是约束驻点。对任何可微的 $f$、闭凸的 $C$ 以及步长 $\eta > 0$，不动点方程 $\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta \nabla f(\mathbf{x}^\star))$ 成立，当且仅当 $\mathbf{x}^\star \in C$ 对 $\mathbf{y} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$ 满足钝角不等式 :eqref:`eq_mdl-opt-proj-variational`。消去 $\mathbf{x}^\star$ 并除以 $\eta > 0$，把那条不等式变成

$$
\nabla f(\mathbf{x}^\star)^\top (\mathbf{x} - \mathbf{x}^\star) \;\ge\; 0
\qquad \textrm{for all } \mathbf{x} \in C.
$$

用白话说，没有任何可行方向是下降方向。这是一般的约束一阶条件，当 $C = \mathbb{R}^n$ 时归结为 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$。当 $f$ 凸时，切平面不等式立刻使这条条件对全局极小值充分；当 $f$ 非凸时，它认证驻点性。而当 $C = \{\mathbf{x} : g_i(\mathbf{x}) \le 0\}$、对满足 Slater 条件的可微凸 $g_i$ 时，它等价于 KKT 条件。

额外的投影步会拖慢梯度下降吗？值得注意的是，不会——并且非扩张性给出一条三行证明。

**命题（PGD 至少与 GD 一样快地收缩）。** *设 $C$ 非空、闭且凸，设 $f$ 二次连续可微，对某个 $0 < \mu \le L$ 有 $\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$，设 $\mathbf{x}^\star$ 是 $f$ 在 $C$ 上的极小化点，并设 $\eta > 0$。则 :eqref:`eq_mdl-opt-pgd` 的迭代点满足*

$$
\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \;\le\; \rho\, \|\mathbf{x}_k - \mathbf{x}^\star\|,
\qquad \rho = \max\left(|1 - \eta\mu|,\; |1 - \eta L|\right).
$$
:eqlabel:`eq_mdl-opt-pgd-contraction`

**证明。** (i) 因为 $\mathbf{x}^\star$ 是 PGD 的不动点，我们可以写 $\mathbf{x}^\star = \Pi_C(\mathbf{b})$，其中 $\mathbf{b} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$。(ii) 对 $\mathbf{b}$ 的这一选择是关键一步：对 $\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)$ 与 $\mathbf{b}$ 应用非扩张性，把投影完全剥掉，

$$
\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \;\le\; \left\|(\mathbf{x}_k - \mathbf{x}^\star) - \eta\left(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\right)\right\|.
$$

(iii) 由沿连接 $\mathbf{x}^\star$ 与 $\mathbf{x}_k$ 的线段的微积分基本定理，我们有 $\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \bar{\mathbf{H}}(\mathbf{x}_k - \mathbf{x}^\star)$，其中 $\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$。这个平均海森矩阵对称，全部特征值落在 $[\mu, L]$，因此 $\mathbf{I} - \eta\bar{\mathbf{H}}$ 的每一个特征值形如 $1 - \eta h$，其中 $h \in [\mu, L]$，模至多为 $\rho$。因此右端至多为 $\rho\,\|\mathbf{x}_k - \mathbf{x}^\star\|$。$\blacksquare$

一旦第 (ii) 步去掉投影，剩下的就是无约束梯度下降的收缩。对二次函数 $f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$，我们有 $\bar{\mathbf{H}} = \mathbf{A}$，并且第 (iii) 步恢复 :numref:`sec_mdl-gradient-based-optimization` 的精确逐模态因子 $|1 - \eta\lambda_i(\mathbf{A})|$，只要 $0 < \eta < 2/L$ 它就严格小于 $1$。对凸且 $L$-光滑但不是强凸的 $f$，以 $\eta = 1/L$ 的 PGD 同样保持梯度下降的 $O(1/k)$ 目标值速率 :cite:`Nesterov.2018`。

让我们检验收缩因子 $\rho$ 在实践中有多紧。考虑病态二次函数 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$，条件数 $\kappa = 10^3$，在半空间 $x_1 + x_2 \ge 1$（写成 $g(\mathbf{x}) = 1 - x_1 - x_2 \le 0$）上极小化。我们可以用手求解 KKT 条件：无约束极小化点 $\mathbf{0}$ 不可行，因此约束必须起作用。驻点性 $(x_1, 1000\,x_2) - \lambda(1, 1) = \mathbf{0}$ 给出 $x_1 = \lambda$ 与 $x_2 = \lambda/1000$，把它们代入 $x_1 + x_2 = 1$ 得到 $\lambda^\star = 1000/1001 \approx 0.999$、$\mathbf{x}^\star = (1000/1001,\; 1/1001) \approx (0.999, 0.001)$ 与 $p^\star = 500/1001 \approx 0.4995$。

现在以步长 $\eta = 0.0015$ 运行 PGD，安全地低于稳定性极限 $2/L = 0.002$。命题保证每步因子 $\rho = \max(1 - \eta,\ |1 - 1000\,\eta|) = 0.9985$。从离 $\mathbf{x}^\star$ 距离 $4.47$ 的 $(3, 4)$ 出发，那个界预言最多 $\log(4.47 \times 10^6)/\log(1/\rho) \approx 10{,}200$ 步达到距离 $10^{-6}$。下面的代码运行 PGD，并检查最坏的单步比值、实际步数、每一步开始碰到边界的时刻、沿边界的收缩比，以及最终梯度。

```{.python .input #mdl-constrained-optimization-duality-projected-gradient-descent}
A = np.diag([1.0, 1000.0])                         # f(x) = 1/2 x^T A x, kappa = 1000
x_star = np.array([1000 / 1001, 1 / 1001])         # KKT point of x1 + x2 >= 1
project = lambda y: y + max(0.0, 1 - y.sum()) / 2  # onto the half-space x1 + x2 >= 1
eta = 1.5e-3
rho = max(abs(1 - eta), abs(1 - 1000 * eta))       # the GD contraction factor
x, dist, projected = np.array([3.0, 4.0]), [], []
for k in range(1000):
    y = x - eta * A @ x
    projected.append(y.sum() < 1)                  # did the step leave C?
    x = project(y)
    dist.append(np.linalg.norm(x - x_star))
dist, projected = np.array(dist), np.array(projected)
ratios = dist[1:] / dist[:-1]
steps = np.argmax(dist < 1e-6) + 1
on_line = np.flatnonzero(~projected).max() + 2     # every step from here on is projected
print(f'bound rho = {rho:.4f}   largest ratio in a step = '
      f'{ratios[dist[:-1] > 1e-12].max():.4f}')
print(f'steps to |x - x*| < 1e-6: {steps}   every step projected from step {on_line} on')
print(f'ratio per step on the line: {np.median(ratios[on_line:steps - 1]):.4f}'
      f'   1 - 500.5 eta = {1 - 500.5 * eta:.4f}')
print(f'grad f at the end = {A @ x}')
```

最大的单步比值 $0.9977$ 接近 $\rho = 0.9985$，因此最坏情形每步界几乎是紧的。然而总步数是一个令人愉快的意外：$738$ 步而不是 $10{,}200$。印出的诊断揭示原因——轨迹展开成两个截然不同的阶段。在第一阶段，初始步之后约束不起作用：硬坐标 $x_2$ 在几十次迭代内塌缩，而平坦坐标 $x_1$ 每步以因子 $1 - \eta$ 向内爬，正如无约束梯度下降。从 $x_1 = 3$ 到达边界线大约需要 $\log 3 / \eta \approx 730$ 步。从第 $733$ 步起，每一次更新都碰到边界并被投影到直线 $x_1 + x_2 = 1$ 上。沿那条直线，二次函数的曲率是 $(1 + 1000)/2 = 500.5$，因此到 $\mathbf{x}^\star$ 的距离每步收缩 $1 - 500.5\,\eta = 0.249$——沿直线的一维梯度下降的精确速率——再加一小把步就结束运行。虽然 $\rho$ 必须防备平面上任何地方的最坏曲率，一旦约束起作用，只有*沿边界*的曲率才要紧。最后，注意终止时的梯度：$(0.999, 0.999) = \lambda^\star(1, 1) = -\lambda^\star\nabla g$。它远非消失，而是把我们用手导出的乘子 $\lambda^\star = 1000/1001$ 交还给我们。

只要 $\Pi_C$ 计算便宜，PGD 就是主力。非负约束通过把负元素置零，简单地投影到非负正交锥上；权重矩阵各行上的最大范数约束在每一次更新后把每一行重新缩放到一个球上。也许最著名的深度学习应用，是通过对输入扰动 $\boldsymbol{\delta}$（$\|\boldsymbol{\delta}\|_\infty \le \epsilon$）做投影梯度上升来生成对抗样本，那里投影只是把每一个元素裁剪到 $[-\epsilon, \epsilon]$ :cite:`Madry.Makelov.Schmidt.ea.2018`。记住梯度裁剪也使用球投影，但它投影的是*梯度向量*而不是参数，因此它不是任何权重约束的 PGD（练习 :exref:`ex_mdl-constrained-projected-fixed-points` 突出这一差别）。裁剪做到的，是在曲率随梯度增长之处保持安全的一步（:numref:`subsec_mdl-relaxed-smoothness`）。

### 到单纯形上的投影（Projection onto the Simplex）

注意力权重与类别概率住在**概率单纯形**（probability simplex） $\Delta = \{\mathbf{x} : \mathbf{x} \ge 0,\; \sum_i x_i = 1\}$ 上。给定一个实得分向量 $\mathbf{y}$，我们如何找出 $\Delta$ 上最近的点？问题

$$
\min_{\mathbf{x}}\; \tfrac12\|\mathbf{x} - \mathbf{y}\|^2
\quad \textrm{subject to} \quad \textstyle\sum_i x_i = 1, \;\; -x_i \le 0,
$$

是一个小型**二次规划**（quadratic program, QP）——带仿射约束的凸二次目标——而 KKT 条件把它塌缩成求单独一个标量。为和约束引入乘子 $\tau$，为非负约束 $-x_i \le 0$ 引入乘子 $\lambda_i \ge 0$。驻点性给出 $x_i - y_i + \tau - \lambda_i = 0$，互补松弛把坐标分成两组。凡是 $x_i > 0$ 之处，必须有 $\lambda_i = 0$，从而 $x_i = y_i - \tau$。凡是 $x_i = 0$ 之处，驻点性给出 $\lambda_i = \tau - y_i$，而对偶可行性 $\lambda_i \ge 0$ 迫使 $y_i \le \tau$。把两种情形成立在一起得到

$$
x_i^\star = \max(y_i - \tau,\, 0),
\qquad \textrm{with } \tau \textrm{ set by } \sum_i \max(y_i - \tau,\, 0) = 1.
$$
:eqlabel:`eq_mdl-opt-simplex`

换句话说，投影到单纯形上只是把每一个得分下移同一个阈值 $\tau$，并把负结果裁剪到零。值得注意的是，这条阈值公式对*任何* $\tau$ 都自动满足驻点性、互补松弛、对偶可行性与非负性；单独单位和预算 $\sum_i x_i = 1$ 就钉住 $\tau$。因为左端 $\varphi(\tau) = \sum_i \max(y_i - \tau, 0)$ 连续、分段线性，并且在它为正之处严格递减，存在唯一的 $\tau$ 求解 $\varphi(\tau) = 1$。

一次快速手算表明如何找出 $\tau$。取已经排好序的向量 $\mathbf{y} = (0.9, 0.5, -0.2)$，并猜测 $k$ 个最大得分在零之上幸存。则预算 $\sum_{j \le k}(y_j - \tau) = 1$ 预言候选阈值 $\tau_k = (\sum_{j \le k} y_j - 1)/k$，它自洽仅当第 $k$ 个得分严格高于 $\tau_k$：

* $k = 1$：$\tau_1 = -0.1$，并且 $y_1 = 0.9 > \tau_1$；
* $k = 2$：$\tau_2 = 0.2$，并且 $y_2 = 0.5 > \tau_2$；
* $k = 3$：$\tau_3 \approx 0.067$，但 $y_3 = -0.2 < \tau_3$。

最大的有效选择是 $k = 2$，给出 $\tau = 0.2$ 与 $\mathbf{x}^\star = (0.7, 0.3, 0)$（:numref:`fig_mdl-opt-simplex-threshold`）。作为比较，对同样得分应用 softmax 得到 $(0.50, 0.33, 0.17)$，保持每一个元素严格为正。

![在 (a) 中把 $\mathbf{y}=(0.9,0.5,-0.2)$ 投影到概率单纯形上：每一个得分下移阈值 $\tau=0.2$ 并在零处裁剪，$\tau$ 由 $\sum_i x_i=1$ 唯一固定。在 (b) 中对同样得分的 softmax 保持每一个坐标严格为正。](../img/mdl-opt-simplex-threshold.svg)
:label:`fig_mdl-opt-simplex-threshold`

两条简单观察把这次手检变成一般算法。第一，*支撑* $\{i : x_i^\star > 0\}$ 总由最大的得分组成：若 $y_i > y_j$ 且 $x_j^\star > 0$，则 $x_i^\star \ge y_i - \tau > y_j - \tau = x_j^\star > 0$。（*起作用的*符号约束是其余的零坐标。）第二，一旦得分排成 $u_1 \ge \cdots \ge u_n$，检验 $u_k > \tau_k$ 对直到真正支撑大小的每一个 $k$ 成立，此后失败。确实，重排 $u_k > \tau_k$ 给出 $\sum_{j < k}(u_j - u_k) < 1$，这就是 $\varphi(u_k) < 1 = \varphi(\tau)$；因为 $\varphi$ 严格递减，这等价于 $u_k > \tau$。因此我们给 $\mathbf{y}$ 排序，挑出满足 $u_k > \tau_k$ 的最大 $k$，并令 $\tau = \tau_k$，耗时 $O(n \log n)$ :cite:`Held.Wolfe.Crowder.1974,Duchi.Shalev-Shwartz.Singer.ea.2008`。

当应用到注意力得分时，这种单纯形投影称为 *sparsemax* :cite:`Martins.Astudillo.2016`，因为它给低得分位置分配精确的零权重。Softmax 与 sparsemax 只差一个正则化项：展开平方距离表明 sparsemax 在 $\Delta$ 上极大化 $\mathbf{y}^\top\mathbf{x} - \tfrac12\|\mathbf{x}\|^2$，而 softmax 极大化 $\mathbf{y}^\top\mathbf{x} + H(\mathbf{x})$，用香农熵（Shannon entropy）取代二次惩罚（:numref:`sec_mdl-lagrangian-duality`）。

每当我们实现一个投影，核验它的输出是好做法。KKT 残差是自然的第一项检验，尽管我们必须小心哪些真正有区分力。下面的单元格在算出的 $\tau$ 与扰动值 $\tau + 0.3$ 处检验六个随机得分，然后检查来自钝角不等式 :eqref:`eq_mdl-opt-proj-variational` 的最优性证书。因为 :eqref:`eq_mdl-opt-proj-variational` 的左端对 $\mathbf{x}$ 是仿射的，它在 $\Delta$ 上的最大值出现在一个顶点，因此检验 $n$ 个标准基向量 $\mathbf{e}_i$ 就足以认证整个单纯形。

```{.python .input #constrained-simplex-projection}
def project_simplex(y):
    """Sort-and-threshold projection onto {x >= 0, sum x = 1}; returns x* and tau."""
    u = np.sort(y)[::-1]
    tau_k = (np.cumsum(u) - 1) / np.arange(1, len(y) + 1)   # tau_k for k = 1..n
    k = np.nonzero(u > tau_k)[0][-1]                          # largest k with u_k > tau_k
    return np.maximum(y - tau_k[k], 0.0), tau_k[k]

y = np.random.default_rng().normal(size=6)
x, tau = project_simplex(y)
print('x* =', x.round(3), ' zeros:', int((x == 0).sum()), ' tau =', round(tau, 3))
for t in (tau, tau + 0.3):                     # three conditions hold for every tau ...
    xt, lam = np.maximum(y - t, 0), np.maximum(0, t - y)
    print(f'tau = {t:6.3f}: stationarity {abs(xt - y + t - lam).max():.0e}, '
          f'comp. slack {abs(lam * xt).max():.0e}, dual feas. {lam.min() >= 0}, '
          f'sum x = {xt.sum():.3f}')            # ... only the budget differs
cert = ((y - x) @ (np.eye(6) - x).T).max()     # max_i (y - x*)^T (e_i - x*)
print(f'certificate max_i (y - x*)^T(e_i - x*) = {cert:.0e}  '
      f'(<= 0 up to rounding: {cert <= 1e-12})')
```

通常六个坐标中有三到五个被设成精确零；这些是起作用的非负约束，每一个带着正乘子 $\tau - y_i$。注意诊断陷阱：驻点性、互补松弛与对偶可行性对*正确的* $\tau$ 与错误的 $\tau$ 都在舍入误差内通过。只有和约束抓住错误，因此只检查那三个残差不能确认解。顶点证书可以：看到 $\max_i (\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$ 直到舍入误差，证明单纯形上没有任何点离 $\mathbf{y}$ 更近。

## 近端算子与坐标下降（Proximal Operators and Coordinate Descent）

### 软阈值与近端算子（Soft-Thresholding and the Proximal Operator）
:label:`subsec_mdl-proximal-operators`

硬边界不是把权重控制住的唯一办法。**lasso** :cite:`Tibshirani.1996` 用一个带折点的 $\ell_1$ 惩罚取代硬墙，加到最小二乘损失上，

$$
F(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2 + \lambda\|\mathbf{w}\|_1,
\qquad \mathbf{A} \in \mathbb{R}^{n \times d},
$$

其极小化点通常把许多坐标设成精确零。我们故意把惩罚权重写成 $\lambda$，因为它表现得像范数约束 $\|\mathbf{w}\|_1 \le c$ 的拉格朗日乘子：$F$ 的每一个极小化点也在它所使用的 $\ell_1$ 预算 $c$ 下极小化最小二乘损失，反过来每一个预算 $c > 0$ 对应某个惩罚 $\lambda$。:numref:`subsec_mdl-weight-decay-duality` 对 lasso 与 $\ell_2$ 权重衰减都证明两个方向。

要看数值上发生什么，让我们在 $\mathbb{R}^8$ 里植入一个带五个零坐标的稀疏向量 $\mathbf{w}$，生成 $n = 100$ 个带噪声的线性观测，并令 $\lambda = 3$。我们选择步长 $\eta = 1/L$，其中 $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A})$ 是 $\mathbf{A}^\top\mathbf{A}$ 的最大特征值，也是最小二乘项的光滑常数。

```{.python .input #mdl-constrained-optimization-duality-soft-thresholding-and-the-proximal-operator-1}
rng = np.random.default_rng()
w_planted = np.array([2.0, 0, 0, -1.5, 0, 0, 0, 1.0])
A = rng.normal(size=(100, 8))
b = A @ w_planted + 0.05 * rng.normal(size=100)
lam = 3.0
L = np.linalg.eigvalsh(A.T @ A).max()
eta = 1 / L
F = lambda w: 0.5 * ((A @ w - b)**2).sum() + lam * np.abs(w).sum()
soft = lambda z, t: np.sign(z) * np.maximum(np.abs(z) - t, 0.0)  # derived below
print(f'L = lambda_max(A^T A) = {L:.1f};  |a_j|^2 range from '
      f'{(A**2).sum(0).min():.0f} to {(A**2).sum(0).max():.0f}')
```

这里 $L$ 通常落在 $130$ 与 $190$ 之间，而 $\mathbf{A}$ 的列范数平方 $\|\mathbf{a}_j\|^2$ 坐在 $100$ 附近。

最朴素的可试算法是次梯度下降。回忆 :numref:`sec_mdl-convexity`：$|w|$ 的次梯度对 $w \neq 0$ 是 $\mathrm{sign}(w)$，在折点 $w = 0$ 是整个区间 $[-1, 1]$。每一步挑 $\mathrm{sign}(\mathbf{w})$ 给出更新 $\mathbf{w} \leftarrow \mathbf{w} - \eta\left(\mathbf{A}^\top(\mathbf{A}\mathbf{w} - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w})\right)$。它能恢复那五个零吗？

```{.python .input #mdl-constrained-optimization-duality-soft-thresholding-and-the-proximal-operator-2}
w_sub, signs = np.zeros(8), []
for k in range(50):                                # subgradient descent, step 1/L
    w_sub = w_sub - eta * (A.T @ (A @ w_sub - b) + lam * np.sign(w_sub))
    signs.append(np.sign(w_sub))
null = w_planted == 0
S = np.array(signs)[-20:, null]
print(f'exact zeros: {int((w_sub == 0).sum())} of 8;  sign flips of the null '
      f'coordinates, last 20 steps: {(S[1:] != S[:-1]).sum()} of 95')
print(f'largest null coordinate: {np.abs(w_sub[null]).max():.3f};  '
      f'eta * lam = {eta * lam:.3f}')
```

它完全不能产生精确零。没有任何坐标落到零上，并且五个*空*坐标（那些植入为零的）几乎每一次迭代都翻转符号，以大约 $\eta\lambda$ 的振幅来回弹跳。罪魁是零处的折点。在真正的 lasso 解处，空坐标上的光滑梯度幅度严格小于 $\lambda$。在零附近，惩罚项 $-\eta\lambda\,\mathrm{sign}(w_j)$ 因此支配这一步，每一次把坐标踢过零大约 $\eta\lambda$。因为次梯度下降每一步从区间 $[-\lambda, \lambda]$ 里承诺单独一个斜率，固定步长永远不能安定在恰好抵消光滑梯度的那个斜率上。

疗法很简单：不要线性化带折点的惩罚，而是*精确*处理它。先在一维上，对 $x \in \mathbb{R}$ 极小化 $\lambda|x| + \tfrac12(x - z)^2$。因为目标是凸的，$x$ 最优当且仅当 $0$ 属于它的次梯度集合：

* 若 $x \neq 0$，目标在 $x$ 处可微，因此 $\lambda\,\mathrm{sign}(x) + x - z = 0$。当 $x > 0$ 时这给出 $x = z - \lambda$，这要求 $z > \lambda$；当 $x < 0$ 时它给出 $x = z + \lambda$，这要求 $z < -\lambda$。
* 若 $x = 0$，次梯度形成区间 $[-\lambda, \lambda] - z$，它包含 $0$ 当且仅当 $|z| \le \lambda$。

这两种情形划分实直线，并合成**软阈值**，

$$
\mathrm{prox}_{\lambda|\cdot|}(z) \;=\; \mathrm{sign}(z)\, \max\left(|z| - \lambda,\, 0\right).
$$
:eqlabel:`eq_mdl-opt-soft-threshold`

幅度至多为 $\lambda$ 的任何输入被弹到精确零，而更大的输入朝零收缩 $\lambda$。例如，取 $\lambda = 0.7$，$z = 0.5$ 映到 $0$，$z = 2$ 映到 $1.3$，而 $z = -2$ 映到 $-1.3$（:numref:`fig_mdl-opt-soft-threshold`）。那个死区 $[-\lambda, \lambda]$ 正是 $\ell_1$ 正则化如何造出精确稀疏，而 $\ell_2$ 正则化只把权重朝零收缩，从不把它们置零。

![$\lambda = 0.7$ 的软阈值 $\mathrm{prox}_{\lambda|\cdot|}(z)$（实线）。死区 $[-\lambda, \lambda]$ 里的输入映到 $0$，如 $z = 0.5$ 那样，而每一个其他输入朝 $0$ 移动 $\lambda$，如 $z = 2$ 那样。虚线是恒等。点线是平方惩罚 $\tfrac12 x^2$ 对应的映射，它把每一个输入减半，并且除 $z = 0$ 外不把任何输入送到零。](../img/mdl-opt-soft-threshold.svg)
:label:`fig_mdl-opt-soft-threshold`

软阈值是一个远更一般运算的一个实例。函数 $\psi$ 的**近端算子**（proximal operator）在降低 $\psi(\mathbf{x})$ 与靠近参考点 $\mathbf{z}$ 之间取舍：

$$
\mathrm{prox}_{\psi}(\mathbf{z}) \;=\; \mathop{\mathrm{argmin}}_{\mathbf{x}}\; \left( \psi(\mathbf{x}) + \tfrac12\, \|\mathbf{x} - \mathbf{z}\|^2 \right).
$$
:eqlabel:`eq_mdl-opt-prox`

这个映射对每一个*正常闭凸*函数 $\psi$ 都良定义——也就是凸、取值于 $\mathbb{R} \cup \{+\infty\}$、至少在某处有限，并且有闭上图。在那些条件下，:eqref:`eq_mdl-opt-prox` 里的目标是 $1$-强凸的，因此有唯一的极小化点 :cite:`Parikh.Boyd.2014`。

三个特殊情形揭示近端算子如何统一我们已经知道的想法：

* 当 $\psi = 0$ 时，近端算子就是恒等映射。
* 当 $\psi$ 是闭凸集 $C$ 的*指示函数*（在 $C$ 上等于 $0$，在外面等于 $+\infty$）时，任何极小化点必须落在 $C$ 里，因此近端算子归结为欧氏投影 $\mathrm{prox}_\psi = \Pi_C$。近端算子是从集合推广到函数的投影。
* 当 $\psi = \lambda\|\cdot\|_1$ 时，目标在坐标上完全分离，因此近端算子逐坐标应用软阈值 :eqref:`eq_mdl-opt-soft-threshold`。

练习 :exref:`ex_mdl-constrained-group-lasso-prox` 算出欧氏范数的近端算子，它一次把一整块权重置零；练习 :exref:`ex_mdl-convexity-moreau-decomposition` 表明范数的近端算子与到其对偶球上的投影之和是恒等。

### 近端梯度下降（Proximal Gradient Descent）

lasso 目标具有复合形式 $F = s + \psi$，把光滑损失 $s$ 与近端算子便宜可求的非光滑惩罚 $\psi$ 合在一起。假定 $s$ 凸且梯度 $L$-Lipschitz，$\psi$ 正常闭凸，并且 $0 < \eta \le 1/L$。由下降引理（:numref:`sec_mdl-gradient-based-optimization`，取 $1/\eta \ge L$），$s$ 被二次模型 $s(\mathbf{x}_k) + \nabla s(\mathbf{x}_k)^\top(\mathbf{x} - \mathbf{x}_k) + \tfrac{1}{2\eta}\|\mathbf{x} - \mathbf{x}_k\|^2$ 从上界住。我们并不也线性化 $\psi$，而是把 $s$ 的这个二次上界与*精确的* $\psi$ 一起极小化。配方表明极小化点是

$$
\mathop{\mathrm{argmin}}_{\mathbf{x}}\; \psi(\mathbf{x}) + \frac{1}{2\eta}\left\|\mathbf{x} - \left(\mathbf{x}_k - \eta\nabla s(\mathbf{x}_k)\right)\right\|^2
\;=\; \mathrm{prox}_{\eta\psi}\left(\mathbf{x}_k - \eta\, \nabla s(\mathbf{x}_k)\right),
$$

这是光滑部分上的普通梯度步，随后是带折点部分上的近端步。迭代这个更新，

$$
\mathbf{x}_{k+1} = \mathrm{prox}_{\eta\psi}\left(\mathbf{x}_k - \eta\, \nabla s(\mathbf{x}_k)\right),
$$
:eqlabel:`eq_mdl-opt-ista`

得到**近端梯度下降**（proximal gradient descent），当 $\psi = \lambda\|\cdot\|_1$ 时称为 **ISTA**（迭代收缩阈值算法，iterative shrinkage-thresholding algorithm）。它同时包含投影梯度下降（取 $\psi$ 为 $C$ 的指示函数）与普通梯度下降（取 $\psi = 0$）。

即便 $F$ 不可微，以 $\eta = 1/L$ 的近端梯度下降也达到与光滑梯度下降相同的 $O(1/k)$ 速率：$F(\mathbf{x}_k) - F^\star \le L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$（:citet:`Beck.Teboulle.2009`，定理 3.1）。而且，若 $s$ 二次连续可微并且 $\mu$-强凸（$\mu\mathbf{I} \preceq \nabla^2 s$），我们的 PGD 收缩证明可以逐字搬过来，因为它只需要 $\mathbf{x}^\star$ 是不动点，以及 $\mathrm{prox}_{\eta\psi}$ 像 $\Pi_C$ 一样非扩张（练习 :exref:`ex_mdl-convexity-accelerated-proximal-gradient` 证明这一点）。

对 lasso，近端步是阈值为 $\eta\lambda$ 的软阈值，它把离零在 $\eta\lambda$ 之内的每一个坐标直接弹到零。那个阈值匹配次梯度下降颤振的精确振幅，因此 ISTA 应当把空坐标干净地保持在零。让我们检查。

```{.python .input #convexity-prox-ista}
w = np.zeros(8)
for k in range(50):                                # ISTA: gradient step, then prox
    w = soft(w - eta * A.T @ (A @ w - b), eta * lam)
print(f'exact zeros: {int((w == 0).sum())} of 8;  support recovered: '
      f'{np.array_equal(w != 0, w_planted != 0)};  '
      f'max deviation on the support: {np.abs(w - w_planted)[~null].max():.3f}')
```

在同样的五十次迭代之后——每步代价与次梯度下降相同——ISTA 恢复精确支撑，把全部五个空坐标设为零，并留下三个起作用坐标非零。那三个元素落在植入值的大约 $0.05$ 之内；它们不能再近多少，因为 $\ell_1$ 惩罚即便把真正的 lasso 解也朝零收缩大约 $\lambda/\|\mathbf{a}_j\|^2 \approx 0.03$。

### 坐标下降（Coordinate Descent）
:label:`subsec_mdl-coordinate-descent`

第一次阅读时你可以跳过本小节：坐标下降是 lasso 的标准求解器，尽管神经网络并不是这样训练的。

在 lasso 上，固定所有其他坐标、沿单独一个坐标 $w_j$ 极小化，归结为我们刚求解的精确一维问题。设 $\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$ 是不算坐标 $j$ 的残差。第 $j$ 个子问题 $\tfrac12\|\mathbf{a}_j w_j - \mathbf{r}_{-j}\|^2 + \lambda|w_j|$，在相差一个加性常数的意义下等于 $\|\mathbf{a}_j\|^2\left(\tfrac12(w_j - c_j/\|\mathbf{a}_j\|^2)^2 + (\lambda/\|\mathbf{a}_j\|^2)|w_j|\right)$，其中 $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$。阈值为 $\lambda/\|\mathbf{a}_j\|^2$ 的软阈值闭式求解它：

$$
w_j \leftarrow \frac{\mathrm{sign}(c_j)\,\max(|c_j| - \lambda,\, 0)}{\|\mathbf{a}_j\|^2},
\qquad c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}.
$$
:eqlabel:`eq_mdl-opt-lasso-coordinate`

每当一个特征与当前残差的相关 $c_j$ 幅度至多为 $\lambda$，它的权重立刻被设为零。用这个更新循环走过坐标，就是广泛使用的 `glmnet` 软件包背后的算法 :cite:`Friedman.Hastie.Tibshirani.2010`。通过在每一次坐标改变后增量更新残差，对全部 $d$ 个坐标的一次完整扫过，代价与单独一次梯度求值相同。

同一原则适用于任何带逐坐标光滑常数 $L_j$ 的可微目标 $f$，

$$
f(\mathbf x+t\mathbf e_j)
\le f(\mathbf x)+t\,\partial_jf(\mathbf x)+\tfrac12L_jt^2,
$$
:eqlabel:`eq_mdl-coordinate-smoothness`

其中对 $t$ 极小化二次上界产生**坐标下降**更新

$$
x_j\leftarrow x_j-\frac{1}{L_j}\partial_jf(\mathbf x).
$$
:eqlabel:`eq_mdl-coordinate-step`

因为 $L_j$ 度量沿单独一条轴的曲率，它可以比全局光滑常数 $L$ 小得多，从而允许更大的步：在我们的 lasso 问题里，$L_j = \|\mathbf{a}_j\|^2 \approx 100$，相比之下 $L \in [130, 190]$。对正定二次函数 $f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf{A}\mathbf x-\mathbf b^\top\mathbf x$，上界以 $L_j = A_{jj}$ 精确，并且更新

$$
x_j\leftarrow x_j-\frac{(\mathbf{A}\mathbf x-\mathbf b)_j}{A_{jj}}
$$
:eqlabel:`eq_mdl-quadratic-coordinate`

沿坐标 $j$ 精确极小化 $f$。循环扫过全部坐标，恢复 $\mathbf{A}\mathbf x = \mathbf b$ 的经典 Gauss–Seidel 迭代。

一次坐标扫过比同样代价的一步 ISTA 快多少？让我们统计每一种方法要把目标间隙 $F(\mathbf{w}) - F^\star$ 压到 $10^{-8}$ 以下，在我们的 lasso 问题上需要对数据扫过多少遍。

```{.python .input #mdl-convexity-coordinate-descent}
w_ref = np.zeros(8)
for k in range(5000):                              # reference optimum by ISTA
    w_ref = soft(w_ref - eta * A.T @ (A @ w_ref - b), eta * lam)
F_star, col2 = F(w_ref), (A**2).sum(0)             # col2[j] = |a_j|^2
w_i, w_c, r = np.zeros(8), np.zeros(8), b.copy()   # r = b - A w_c, kept up to date
gap_i, gap_c = [], []
for sweep in range(30):
    w_i = soft(w_i - eta * A.T @ (A @ w_i - b), eta * lam)   # one ISTA step
    for j in range(8):                                       # one coordinate sweep
        c_j = A[:, j] @ r + col2[j] * w_c[j]                 # a_j^T r_{-j}
        w_new = soft(c_j, lam) / col2[j]
        r -= A[:, j] * (w_new - w_c[j])
        w_c[j] = w_new
    gap_i.append(F(w_i) - F_star); gap_c.append(F(w_c) - F_star)
passes = lambda gap: next((k + 1 for k, g in enumerate(gap) if g < 1e-8),
                          '> 30')                  # not reached in 30 passes
print(f'passes to gap < 1e-8: ISTA {passes(gap_i)}, coordinate descent {passes(gap_c)}')
d2l.plot(np.arange(1, 31), [np.maximum(gap_i, 1e-16), np.maximum(gap_c, 1e-16)],
         'passes over the data', 'F - F*', legend=['ISTA', 'coordinate descent'],
         yscale='log')                             # gaps floored at rounding level
```

在对数图上，两种方法都描出直线——线性收敛——但坐标下降下降得陡得多，通常在四到六次扫过达到间隙 $10^{-8}$，相比之下 ISTA 需要十几到二十五步。本节我们证明的任何东西都不预言那个精确加速。坐标下降最锐的速率是对随机选取的坐标证明的 :cite:`Nesterov.2012`；像我们这样的循环扫过也以有保证的速率收敛，但常数更弱 :cite:`Beck.Tetruashvili.2013`。

坐标下降确实有一条重要限度。若非光滑折点不在坐标上分离，坐标下降可能停在远离最优之处：对 $f(x, y) = \max(|x|, |y|)$ 在 $(1, 1)$，单独沿 $x$ 或单独沿 $y$ 移动都不能减小 $f$，即便全局最小值 $0$ 坐在原点。坐标下降在 lasso 上成功，恰恰因为它的非光滑惩罚 $\lambda\sum_j |w_j|$ 在坐标上可分 :cite:`Tseng.2001`。对稀疏线性模型与分块交替极小化，它仍然是首选方法。然而对训练稠密神经网络，它不起作用，因为现代加速器是为并行矩阵乘法而不是顺序标量更新而工程化的。

注意贯穿本节我们所做一切的一个模式：每一次我们想要一个乘子，我们先求解 $\mathbf{x}$。在 :numref:`sec_mdl-lagrangian-duality`，我们把问题翻过来，问如何*直接*求解乘子——以及乘子的任何选择如何提供一份证书，证明没有任何可行点能胜过给定的下界。我们的裁剪例子，带 $\lambda^\star = 4$ 与 $p^\star = 8$，将是它的开篇情形。

## 小结

在约束最优处，梯度不必消失；相反，没有任何可行方向能减小目标。对带 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ 的单独一条等式约束，这意味着 $\nabla f + \nu\nabla h = \mathbf{0}$，其中拉格朗日乘子 $\nu$ 度量解压向约束有多用力。加上不等式约束引出四条 KKT 条件，其中对偶可行性（$\lambda_i \ge 0$）强制单向墙，互补松弛（$\lambda_i g_i = 0$）把每一条不起作用约束的乘子置零。对凸问题，每一个 KKT 点都是全局极小值，并且在约束规范下（例如 LICQ 或 Slater 条件）每一个极小值都是 KKT 点。

要迭代计算约束解，投影梯度下降在每一步梯度之后接上欧氏投影 $\Pi_C$。因为到闭凸集上的投影唯一、由钝角不等式刻画、并且非扩张，投影梯度下降保持无约束梯度下降的收敛速率。到球、半空间与概率单纯形上的投影，各自归结为求解单独一个标量乘子。最后，近端算子把投影从集合推广到非光滑函数：软阈值是 $\lambda|\cdot|$ 的近端算子，ISTA 与坐标下降都用它求解 lasso，得到次梯度下降达不到的精确零。

## 练习

1. **退化约束。** 拉格朗日条件 :eqref:`eq_mdl-opt-lagrange-condition` 与 KKT 条件 :eqref:`eq_mdl-opt-kkt` 只在约束规范下于极小值处成立。下列每一个问题都违反其中一条。
    1. 在 $\mathbb{R}^3$ 上、约束 $h_1(\mathbf{x}) = x_3 = 0$ 与 $h_2(\mathbf{x}) = x_3 - x_1^2 = 0$ 下极小化 $f(\mathbf{x}) = x_1 + x_2^2$。证明可行集是一条直线，找出极小化点，并证明两条约束梯度处处非零。证明没有任何乘子 $\nu_1, \nu_2$ 在极小化点满足 $\nabla f + \nu_1 \nabla h_1 + \nu_2 \nabla h_2 = \mathbf{0}$。用另外两条存在乘子的等式约束描述同一条直线。约束规范是可行集的性质，还是描述它的函数的性质？
    1. 在 $\mathbb{R}$ 上、约束 $x^2 \le 0$ 下极小化 $f(x) = x$。找出 $p^\star$，并证明没有任何 $\lambda \ge 0$ 在极小化点满足 KKT 驻点条件。LICQ 与 Slater 条件中哪一条失败？分别解释为什么。
    1. 在 $\mathbb{R}$ 上、把约束 $-x \le 0$ 写两次（$g_1(x) = g_2(x) = -x$）下极小化 $f(x) = x$。证明 LICQ 失败而 Slater 条件成立。找出在极小化点满足 KKT 条件的全部对 $(\lambda_1^\star, \lambda_2^\star)$。在松弛约束 $-x \le u_1$ 与 $-x \le u_2$ 下，计算最优值 $p^\star(u_1, u_2)$，并验证每一个 KKT 对对一切 $\mathbf{u}$ 满足 $p^\star(\mathbf{u}) \ge p^\star(\mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u}$。$p^\star$ 在 $\mathbf{0}$ 处可微吗，什么取代关系 $\boldsymbol{\lambda}^\star = -\nabla p^\star(\mathbf{0})$？
   :exlabel:`ex_mdl-constrained-degenerate-constraints`

1. **投影不动点。** 对闭凸集 $C$，投影梯度下降 :eqref:`eq_mdl-opt-pgd` 的不动点是约束驻点，无论步长 $\eta > 0$ 如何。
    1. 设 $C = \{\mathbf{x} : \mathbf{x} \ge 0\}$。证明 $\mathbf{x}^\star$ 是不动点当且仅当对每一个坐标 $i$，要么 $\partial f / \partial x_i (\mathbf{x}^\star) = 0$ 且 $x_i^\star \ge 0$，要么 $\partial f / \partial x_i (\mathbf{x}^\star) > 0$ 且 $x_i^\star = 0$。证明这些条件是约束 $-x_i \le 0$ 的 KKT 条件，并通过 $\nabla f(\mathbf{x}^\star)$ 表出乘子。
    1. 梯度裁剪更新 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\Pi_{B_c}(\nabla f(\mathbf{x}_k))$，其中 $B_c = \{\mathbf{z} : \|\mathbf{z}\| \le c\}$。找出这个更新的不动点，并把它们与投影梯度下降到参数球 $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ 上的不动点比较。两种更新中哪一种求解一个约束问题？
    1. 二值权重把参数限制到非凸集 $C = \{-1, 1\}$，投影到 $C$ 上舍入到较近的元素（并列时到 $1$）。设 $f(x) = \tfrac12 (x - a)^2$，其中 $0 < a < 1$。对哪些步长 $x = 1$ 是 :eqref:`eq_mdl-opt-pgd` 的不动点，对哪些 $x = -1$ 是？当 $\eta$ 超过两个范围时迭代点做什么？哪一点在 $C$ 上极小化 $f$？两点中有哪一点对一切 $x \in C$ 满足 $f'(x^\star)(x - x^\star) \ge 0$？对这个集合，不动点论证的哪一步失败？
    1. 在半空间上以 $\eta = 2.2/1000$ 而不是 $0.0015$ 运行 PGD 单元格。投影是非扩张的；为什么运行仍然发散？收缩命题的哪一个因子超过 $1$？
   :exlabel:`ex_mdl-constrained-projected-fixed-points`

1. [code] **Sparsemax 与 $\ell_1$ 球。** 函数 `project_simplex` 计算单纯形投影 :eqref:`eq_mdl-opt-simplex`，也就是 sparsemax；它的第一个输出是投影后的向量。
    1. 证明给每一个得分加上同一个常数不改变投影。把得分除以温度 $T > 0$，并设 $u_1 > u_2$ 是 $\mathbf{y}$ 的两个最大元素。证明 $\mathbf{y} / T$ 的投影恰好在 $T \le u_1 - u_2$ 时是独热的，并找出 $T \to \infty$ 时它的极限。对十个标准正态得分，把 $\mathbf{y} / T$ 的投影的非零元素个数对 $T$ 作图。
    1. 设 $S$ 是 $\mathbf{x}^\star$ 的支撑，并假定没有任何 $y_i$ 等于阈值 $\tau$。从 :eqref:`eq_mdl-opt-simplex` 导出雅可比矩阵 $\partial \mathbf{x}^\star / \partial \mathbf{y}$ :cite:`Martins.Astudillo.2016`，并对照中心有限差分检查它。对长度为 $n$ 的输入，穿过 sparsemax 的反向传播需要多少次算术运算？
    1. 证明到 $\ell_1$ 球 $\{\mathbf{x} : \|\mathbf{x}\|_1 \le z\}$ 上的投影保持 $\mathbf{y}$ 的符号，并且当 $\|\mathbf{y}\|_1 > z$ 时等于 $\mathrm{sign}(\mathbf{y}) \odot z\,\Pi_\Delta(|\mathbf{y}| / z)$ :cite:`Duchi.Shalev-Shwartz.Singer.ea.2008`。用 `project_simplex` 实现它。用变分不等式 $(\mathbf{y} - \hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) \le 0$ 认证结果，在 $2n$ 个点 $\pm z\,\mathbf{e}_i$ 处检查。为什么这些点就够了？

1. **球面上的二阶条件。** ● 拉格朗日条件是一阶条件，不能区分极小值与鞍点。二阶检验必须计入约束的曲率。
    1. 设 $f$ 与 $h$ 二次连续可微，并设 $\mathbf{x}^\star$ 以乘子 $\nu^\star$ 满足 :eqref:`eq_mdl-opt-lagrange-condition`。对 $\{h = 0\}$ 上每一条满足 $\mathbf{x}(0) = \mathbf{x}^\star$ 与 $\dot{\mathbf{x}}(0) = \mathbf{v}$ 的曲线 $\mathbf{x}(t)$，证明

       $$\left.\frac{d^2}{dt^2} f(\mathbf{x}(t))\right|_{t=0} = \mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}(\mathbf{x}^\star, \nu^\star)\, \mathbf{v},$$

       其中拉格朗日函数是 :eqref:`eq_mdl-opt-lagrangian-eq`。得出在局部极小值处，对每一个切方向 $\mathbf{v}$ 有 $\mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}\, \mathbf{v} \ge 0$。为什么单独 $f$ 的海森矩阵对这项检验是错误的矩阵？反过来，切空间上的正定性蕴涵严格局部极小值（:citet:`Nocedal.Wright.2006`，第 12 章）。
    1. 设 $\mathbf{A}$ 对称，有互异特征值 $a_1 < a_2 < \cdots < a_n$ 与单位特征向量 $\mathbf{q}_1, \ldots, \mathbf{q}_n$，并在 $\mathbf{x}^\top \mathbf{x} = 1$ 的约束下极小化 $f(\mathbf{x}) = \mathbf{x}^\top \mathbf{A} \mathbf{x}$。证明拉格朗日点是 $\pm \mathbf{q}_i$，乘子 $\nu^\star = -a_i$，并找出 $\nabla^2_{\mathbf{x}} \mathcal{L}$ 在 $\mathbf{q}_i$ 处切空间上的特征值。哪些拉格朗日点是局部极小值，哪些是局部极大值，哪些是鞍点？$\mathbf{q}_i$ 有多少个独立下降方向？
    1. 到球面上的投影梯度下降，$\mathbf{x} \leftarrow (\mathbf{x} - \eta \nabla f(\mathbf{x})) / \|\mathbf{x} - \eta \nabla f(\mathbf{x})\|$，投影到一个非凸集上。证明对这个 $f$，它是 $\mathbf{I} - 2\eta \mathbf{A}$ 的幂迭代。假定 $a_1 + a_n > 0$。从随机起点出发，迭代点 $\mathbf{x}_k$ 与值 $f(\mathbf{x}_k)$ 做什么？答案如何依赖于 $\eta > 0$？

1. **分块软阈值（组 lasso）。** 整个向量上的惩罚 $\lambda\|\mathbf{w}\|_2$ 只在 $\mathbf{w} = \mathbf{0}$ 处有折点。它的次梯度对 $\mathbf{w} \neq \mathbf{0}$ 是 $\mathbf{w}/\|\mathbf{w}\|$，在 $\mathbf{0}$ 处是单位球的每一个向量（乘以 $\lambda$）。
    1. 证明 $\mathrm{prox}_{\lambda\|\cdot\|_2}(\mathbf{z}) = \max\left(0,\; 1 - \lambda/\|\mathbf{z}\|\right)\mathbf{z}$。
    1. 把零模式与逐坐标软阈值 :eqref:`eq_mdl-opt-soft-threshold` 比较。分块近端何时返回精确的 $\mathbf{0}$，它能把一块里的单独一个坐标置零吗？
    1. 惩罚 $\lambda\sum_u\|\mathbf{w}_u\|_2$（对网络隐藏单元 $u$ 的出权重向量 $\mathbf{w}_u$ 求和）对网络做什么？
    1. [code] 对 $\mathbf{z} = (0.3, 0.4)$ 与 $\mathbf{z} = (3, 4)$、取 $\lambda = 1$，在二维网格上对照蛮力极小化核验 (a)。答案是 $\mathbf{0}$ 与 $(2.4, 3.2)$；$(2.4, 3.2)$ 在本节何处出现过？
   :exlabel:`ex_mdl-constrained-group-lasso-prox`

1. **Moreau 分解。** ● $\psi$ 的*凸共轭*是 $\psi^*(\mathbf{y}) = \sup_{\mathbf{x}}\left(\mathbf{y}^\top\mathbf{x} - \psi(\mathbf{x})\right)$。对正常闭凸的 $\psi$，两条事实把它与近端算子 :eqref:`eq_mdl-opt-prox` 联系起来：$\mathbf{x} = \mathrm{prox}_\psi(\mathbf{z})$ 恰好当 $\mathbf{z} - \mathbf{x} \in \partial \psi(\mathbf{x})$（次梯度集合），并且 $\mathbf{y} \in \partial \psi(\mathbf{x})$ 恰好当 $\mathbf{x} \in \partial \psi^*(\mathbf{y})$ :cite:`Parikh.Boyd.2014`。
    1. 导出 Moreau 分解 $\mathbf{z} = \mathrm{prox}_\psi(\mathbf{z}) + \mathrm{prox}_{\psi^*}(\mathbf{z})$。
    1. $\psi = \lambda\|\cdot\|_1$ 的共轭是盒子 $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$ 的指示函数。证明分解把软阈值 :eqref:`eq_mdl-opt-soft-threshold` 写成 $\mathbf{z}$ 减去 $\mathbf{z}$ 的一份裁剪副本。
    1. $\psi = \lambda\|\cdot\|_2$ 的共轭是半径为 $\lambda$ 的 $\ell_2$ 球的指示函数，其近端是到球上的投影，也就是梯度裁剪的按范数裁剪映射。用分解从裁剪公式恢复组 lasso 练习的分块软阈值公式。对 $\mathbf{z} = (3, 4)$ 与 $\lambda = 1$，本节哪两个向量加起来等于 $\mathbf{z}$？
   :exlabel:`ex_mdl-convexity-moreau-decomposition`

1. [code] **加速近端梯度。** ● FISTA :cite:`Beck.Teboulle.2009` 给 $F = s + \psi$ 的 ISTA 更新 :eqref:`eq_mdl-opt-ista` 加上动量。取 $\mathbf{v}_1 = \mathbf{x}_0$ 与 $t_1 = 1$，它对 $k \ge 1$ 迭代

   $$\begin{aligned}\mathbf{x}_k &= \mathrm{prox}_{\eta \psi}\bigl(\mathbf{v}_k - \eta \nabla s(\mathbf{v}_k)\bigr), \\ t_{k+1} &= \tfrac12\Bigl(1 + \sqrt{1 + 4t_k^2}\Bigr), \\ \mathbf{v}_{k+1} &= \mathbf{x}_k + \frac{t_k - 1}{t_{k+1}}\,(\mathbf{x}_k - \mathbf{x}_{k-1}).\end{aligned}$$

   取 $\eta = 1/L$，它的目标间隙满足 $F(\mathbf{x}_k) - F^\star \le 2L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(k+1)^2$，相比之下 ISTA 是 $O(1/k)$。
    1. 通过把刻画 $\mathrm{prox}_{\eta\psi}(\mathbf{u})$ 与 $\mathrm{prox}_{\eta\psi}(\mathbf{v})$ 的两条次梯度不等式相加，像投影证明那样，证明近端是非扩张的，$\|\mathrm{prox}_{\eta\psi}(\mathbf{u}) - \mathrm{prox}_{\eta\psi}(\mathbf{v})\| \le \|\mathbf{u} - \mathbf{v}\|$。
    1. 在同一 lasso 上把 FISTA 加到 ISTA 单元格，并在对数轴上画出两种方法 $100$ 步的 $F(\mathbf{x}_k) - F^\star$，其中 $F^\star$ 取自 $10^4$ 步 ISTA。$10$ 步之后哪一种方法领先，$30$ 步之后呢？用 PGD 收缩命题与 (a) 解释 ISTA 的直线。
    1. $F(\mathbf{x}_k)$ 沿 FISTA 迭代点单调吗？
    1. 把 $\mathbf{A}$ 换成一个 $30 \times 100$ 的高斯矩阵，植入同样三个非零系数，并让两种方法运行 $1000$ 步。现在 FISTA 在 $k$ 的哪个范围领先？尽管 $\mathbf{A}^\top\mathbf{A}$ 奇异，为什么 ISTA 仍然以快速线性阶段结束？
   :exlabel:`ex_mdl-convexity-accelerated-proximal-gradient`

[讨论](https://d2l.discourse.group/t/36831)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35.6]{.kicker}

约束优化（Constrained Optimization）<br>**拉格朗日乘子 · KKT 条件 · 欧氏与单纯形投影 · 近端算子与 ISTA · 坐标下降**
:::
:::

::: {.slide title="当最优处梯度非零时（When the Optimum Has a Nonzero Gradient）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
把 $\mathbf{y} = (3, 4)$ 投影到单位圆盘 $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - 1) \le 0$ 上，极小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$：

$$\nabla f(\mathbf{x}^\star) + 4\,\nabla g(\mathbf{x}^\star) = (-2.4, -3.2) + 4(0.6, 0.8) = \mathbf{0}$$

- **$\mathbf{x}^\star = (0.6, 0.8)$ 处梯度非零：** $\nabla f(\mathbf{x}^\star) = (-2.4, -3.2) \neq \mathbf{0}$。
- **力平衡：** 没有任何可行移动降低 $f$，因为向外的边界法向 $\nabla g(\mathbf{x}^\star)$ 以乘子 $\lambda^\star = 4$ 推回。
:::

::: {.col .fig}
@fig:ch35-opt-boundary-force-balance
:::
:::
:::

::: {.slide title="等式约束与水平集的相切（Equality Constraints and Tangency of Level Sets）"}
[拉格朗日乘子]{.kicker}

::: {.cols .vc}
::: {.col}
考虑在等式曲面 $h(\mathbf{x}) = 0$ 上极小化可微目标 $f(\mathbf{x})$（例如单位圆 $h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$）：

- **穿过的水平集不可能最优：** 若 $f$ 的一张水平集穿过 $\{h = 0\}$，则 $\nabla f$ 有一个与曲面相切的非零分量，提供一个可行下降方向。
- **相切条件：** 在任何满足 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ 的局部极值 $\mathbf{x}^\star$ 处，$f$ 的水平集与 $\{h = 0\}$ 相切，因此它们的法向量平行：
  $$\nabla f(\mathbf{x}^\star) + \nu^\star\,\nabla h(\mathbf{x}^\star) = \mathbf{0}$$
:::

::: {.col .fig}
@fig:mdl-opt-lagrange-tangency
:::
:::
:::

::: {.slide title="拉格朗日函数与圆上的驻点性（The Lagrangian and Stationarity on the Circle）"}
[拉格朗日乘子]{.kicker}

我们把两条要求——法向平行与可行性 $h(\mathbf{x}) = 0$——打包进 $(\mathbf{x}, \nu)$ 的单独一个函数，即**拉格朗日函数**：

$$\mathcal{L}(\mathbf{x}, \nu) = f(\mathbf{x}) + \nu\,h(\mathbf{x}) \implies \nabla_{\mathbf{x}}\mathcal{L} = \nabla f(\mathbf{x}) + \nu\,\nabla h(\mathbf{x}) = \mathbf{0}, \qquad \frac{\partial\mathcal{L}}{\partial\nu} = h(\mathbf{x}) = 0$$

- **求解单位圆问题（$\mathbf{y} = (3, 4)$）：**
  1. 驻点性 $\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$ 把 $\mathbf{x} = \frac{\mathbf{y}}{1 + \nu}$ 放在过 $\mathbf{y}$ 的射线上。
  2. 可行性 $\|\mathbf{x}\|_2 = 1$ 要求 $|1 + \nu| = \|\mathbf{y}\|_2 = 5$，产生两个解：
     - **$\nu^\star = +4$：** $\mathbf{x}^\star = (0.6, 0.8)$，离 $\mathbf{y}$ 距离 $4$（$f = 8$，**全局极小值**）。
     - **$\nu = -6$：** $\mathbf{x} = (-0.6, -0.8)$，离 $\mathbf{y}$ 距离 $6$（$f = 18$，**全局极大值**）。
- **为什么 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ 要紧：** 在约束 $h(x_1, x_2) = x_1^2 + x_2^2 = 0$ 下 $\min x_1$，唯一可行点 $\mathbf{0}$ 有 $\nabla f(\mathbf{0}) = (1, 0)$ 但 $\nabla h(\mathbf{0}) = \mathbf{0}$，因此不存在乘子 $\nu$。
:::

::: {.slide title="超平面上的最近点与影子价格（Closest Point on a Hyperplane and Shadow Prices）"}
[拉格朗日乘子]{.kicker}

::: {.cols .vc}
::: {.col}
在超平面 $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$ 上极小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|_2^2$ 给出 $\mathbf{x} = -\nu\mathbf{a}$ 以及：

$$\nu^\star = -\frac{b}{\|\mathbf{a}\|^2}, \qquad \mathbf{x}^\star = \frac{b}{\|\mathbf{a}\|^2}\,\mathbf{a}, \qquad p^\star(b) = \frac{b^2}{2\|\mathbf{a}\|^2}$$

- **影子价格（shadow price）：** 对阈值 $b$ 求 $p^\star(b)$ 的导数揭示 $\frac{\partial p^\star(b)}{\partial b} = -\nu^\star$。
:::

::: {.col .fig}
@fig:ch35-opt-hyperplane-shadow-price
:::
:::
:::

::: {.slide title="不等式约束：起作用对不起作用的墙（Inequality Constraints: Active vs. Inactive Walls）"}
[不等式约束]{.kicker}

::: {.cols .vc}
::: {.col}
在实心球 $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - r^2) \le 0$ 上极小化 $\tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$，分裂成两种体制：

$$\mathbf{x}^\star = \frac{\mathbf{y}}{\max\big(1,\, \|\mathbf{y}\|/r\big)}, \qquad \lambda^\star = \max\!\left(0,\, \frac{\|\mathbf{y}\|}{r} - 1\right)$$

- **不起作用（$g(\mathbf{x}^\star) < 0$，$\|\mathbf{y}\| < r$）：** $\mathbf{x}^\star = \mathbf{y}$ 落在球内，并且 $\lambda^\star = 0$。
- **起作用（$g(\mathbf{x}^\star) = 0$，$\|\mathbf{y}\| \ge r$）：** $\mathbf{x}^\star = r\mathbf{y}/\|\mathbf{y}\|$ 坐在边界球面上，并且 $\lambda^\star \ge 0$。
:::

::: {.col .fig}
@fig:ch35-opt-active-vs-inactive-ball
:::
:::
:::

::: {.slide title="核验梯度裁剪中的力平衡（Verifying Force Balance in Gradient Clipping）"}
[不等式约束]{.kicker}

对 $\mathbf{y} = (3, 4)$ 与半径 $r = 1$，起作用约束公式给出 $\lambda^\star = 5/1 - 1 = 4$ 与 $\mathbf{x}^\star = (0.6, 0.8)$：

@!mdl-constrained-optimization-duality-active-and-inactive-constraints

::: {.d2l-note .rule}
**为什么不等式乘子必须非负（$\lambda^\star \ge 0$）：** 因为 $\nabla g(\mathbf{x}^\star)$ 从可行集 $\{g \le 0\}$ *向外*指，驻点性 $-\nabla f(\mathbf{x}^\star) = \lambda^\star \nabla g(\mathbf{x}^\star)$ 且 $\lambda^\star \ge 0$ 确保下坡方向 $-\nabla f$ 向外拉进墙里。若 $\lambda^\star < 0$，$-\nabla f$ 会指向*内侧*，因此迈进内部会降低 $f$。
:::
:::

::: {.slide title="四条 Karush–Kuhn–Tucker（KKT）条件（The Four Karush–Kuhn–Tucker (KKT) Conditions）"}
[KKT 条件]{.kicker}

::: {.cols .vc}
::: {.col}
对 $\min_{\mathbf{x}} f(\mathbf{x})$，约束 $g_i(\mathbf{x}) \le 0$ 与 $h_j(\mathbf{x}) = 0$，形成 $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})$：

$$\nabla f(\mathbf{x}^\star) + \sum_{i=1}^m \lambda_i^\star\nabla g_i(\mathbf{x}^\star) + \sum_{j=1}^p \nu_j^\star\nabla h_j(\mathbf{x}^\star) = \mathbf{0}$$

- **可行性：** 原（$g_i(\mathbf{x}^\star) \le 0, h_j(\mathbf{x}^\star) = 0$）与对偶（$\lambda_i^\star \ge 0$）。
- **互补松弛：** 对每一个 $i$ 有 $\lambda_i^\star g_i(\mathbf{x}^\star) = 0$（不起作用的墙施加零力）。
:::

::: {.col .fig}
@fig:ch35-opt-kkt-four-conditions
:::
:::
:::

::: {.slide title="起作用约束的法锥几何（Normal Cone Geometry of Active Constraints）"}
[KKT 条件]{.kicker}

::: {.cols .vc}
::: {.col}
由互补松弛，不起作用的约束（$g_i(\mathbf{x}^\star) < 0$）有 $\lambda_i^\star = 0$，并从驻点和里掉出去。设 $\mathcal{A}(\mathbf{x}^\star) = \{i : g_i(\mathbf{x}^\star) = 0\}$ 表示起作用集，且 $\lambda_i^\star \ge 0$：

$$-\nabla f(\mathbf{x}^\star) = \sum_{i \in \mathcal{A}(\mathbf{x}^\star)} \lambda_i^\star\,\nabla g_i(\mathbf{x}^\star)$$

- **法锥：** 在最优点，最速下降方向 $-\nabla f(\mathbf{x}^\star)$ 必须落在起作用墙的外法向 $\nabla g_i(\mathbf{x}^\star)$ 所张成的凸锥之内。
- **非凸告诫：** 在 $\min_{x \in [-1, 1]} -x^2$ 上，内点 $x = 0$ 以 $\lambda_1 = \lambda_2 = 0$ 满足全部四条 KKT 条件，然而 $x = 0$ 是全局*极大值*。
:::

::: {.col .fig}
@fig:mdl-opt-kkt-active-set
:::
:::
:::

::: {.slide title="约束规范：LICQ 与 Slater 法则（Constraint Qualifications: LICQ and Slater's Rule）"}
[KKT 必要性与充分性]{.kicker}

两条正则性条件保证每一个局部极小值都是 KKT 点（防止约束梯度塌缩的退化边界尖点）：

- **1. 线性无关约束规范（LICQ——一般光滑问题）：**
  $\mathbf{x}^\star$ 处全部起作用不等式与全部等式的梯度
  $$\big\{\nabla g_i(\mathbf{x}^\star) : i \in \mathcal{A}(\mathbf{x}^\star)\big\} \cup \big\{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\big\},$$
  线性无关。
- **2. Slater 条件（凸问题——$f, g_i$ 凸，$h_j$ 仿射）：**
  存在单独一个严格可行点 $\bar{\mathbf{x}}$ 满足：
  $$g_i(\bar{\mathbf{x}}) < 0 \;\text{ (for all non-affine } g_i\text{)}, \qquad g_i(\bar{\mathbf{x}}) \le 0 \;\text{ (for affine } g_i\text{)}, \qquad h_j(\bar{\mathbf{x}}) = 0 \;\forall\,j$$
  检查 Slater 条件只需要找出一个内点（例如对任何半径 $r > 0$ 的范数球取 $\bar{\mathbf{x}} = \mathbf{0}$），无需事先知道 $\mathbf{x}^\star$。
:::

::: {.slide title="证明凸性下的 KKT 充分性（Proving KKT Sufficiency Under Convexity）"}
[KKT 必要性与充分性]{.kicker}

对凸问题（$f$ 与 $g_i$ 凸且可微，$h_j$ 仿射），KKT 条件对全局最优**总是充分的**——完全不需要约束规范：

- **命题：** 若 $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 在凸问题上满足 KKT 条件，则对每一个可行的 $\mathbf{x}$ 有 $f(\mathbf{x}^\star) \le f(\mathbf{x})$。
- **三行证明：**
  1. 固定 KKT 乘子并考虑 $\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) = f(\mathbf{x}) + \sum_i \lambda_i^\star g_i(\mathbf{x}) + \sum_j \nu_j^\star h_j(\mathbf{x})$。因为 $\lambda_i^\star \ge 0$，$\varphi(\mathbf{x})$ 是凸函数的非负加权和加上仿射函数，因此 $\varphi$ 在 $\mathbb{R}^n$ 上凸。
  2. 由 KKT 驻点性，$\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$，因此 $\mathbf{x}^\star$ 是 $\varphi$ 的无约束全局极小化点：对一切 $\mathbf{x} \in \mathbb{R}^n$ 有 $\varphi(\mathbf{x}) \ge \varphi(\mathbf{x}^\star)$。
  3. 对任何可行的 $\mathbf{x}$（$g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$），互补松弛（$\lambda_i^\star g_i(\mathbf{x}^\star) = 0$）给出：
     $$f(\mathbf{x}) \ge f(\mathbf{x}) + \sum_{i=1}^m \lambda_i^\star g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j^\star h_j(\mathbf{x}) = \varphi(\mathbf{x}) \ge \varphi(\mathbf{x}^\star) = f(\mathbf{x}^\star)$$
:::

::: {.slide title="到闭凸集上的欧氏投影（Euclidean Projection onto a Closed Convex Set）"}
[投影]{.kicker}

对任何非空闭凸集 $C \subseteq \mathbb{R}^n$，**欧氏投影** $\Pi_C(\mathbf{y})$ 把 $\mathbf{y} \in \mathbb{R}^n$ 映到 $C$ 中唯一的最近点：

$$\Pi_C(\mathbf{y}) = \mathop{\mathrm{argmin}}_{\mathbf{x} \in C}\;\tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$$

- **存在与唯一：** 把 $C$ 与 $\mathbf{y}$ 周围的闭球相交产生一个紧集（由连续性保证存在），并且 $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ 的 $1$-强凸性保证唯一。
- **初等投影的闭式词典：**
  - *欧氏球 $\{ \|\mathbf{x}\|_2 \le r \}$：* $\Pi_C(\mathbf{y}) = \frac{\mathbf{y}}{\max(1,\, \|\mathbf{y}\|_2 / r)}$。
  - *轴对齐盒子 $[a_i, b_i]$：* $\Pi_C(\mathbf{y})_i = \min\big(b_i, \max(a_i, y_i)\big)$（逐坐标裁剪）。
  - *半空间 $\{ \mathbf{a}^\top\mathbf{x} \ge b \}$：* $\Pi_C(\mathbf{y}) = \mathbf{y} + \frac{\max(0,\, b - \mathbf{a}^\top\mathbf{y})}{\|\mathbf{a}\|_2^2}\,\mathbf{a}$。
:::

::: {.slide title="钝角变分不等式（The Obtuse-Angle Variational Inequality）"}
[投影]{.kicker}

::: {.cols .vc}
::: {.col}
点 $\hat{\mathbf{x}} \in C$ 是投影 $\Pi_C(\mathbf{y})$，当且仅当残差向量 $\mathbf{y} - \hat{\mathbf{x}}$ 与进入 $C$ 的每一条可行弦 $\mathbf{x} - \hat{\mathbf{x}}$（$\forall\,\mathbf{x} \in C$）成钝角（或直角）$\ge 90^\circ$：

$$\big(\mathbf{y} - \Pi_C(\mathbf{y})\big)^\top\big(\mathbf{x} - \Pi_C(\mathbf{y})\big) \le 0$$

- **必要性：** 沿 $(1-\theta)\hat{\mathbf{x}} + \theta\mathbf{x} \in C$ 移动不能降低 $\varphi(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，因此 $\nabla\varphi(\hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) = (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$。
- **充分性：** 由凸 $\varphi$ 的切线界，$\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge \varphi(\hat{\mathbf{x}})$。
:::

::: {.col .fig}
@fig:mdl-opt-projection-inequality
:::
:::
:::

::: {.slide title="证明投影是非扩张的（Proving Projections Are Nonexpansive）"}
[投影]{.kicker}

::: {.cols .vc}
::: {.col}
把两点投影到闭凸集 $C$ 上从不增大它们之间的欧氏距离：

$$\|\Pi_C(\mathbf{x}) - \Pi_C(\mathbf{y})\|_2 \le \|\mathbf{x} - \mathbf{y}\|_2$$

- **三行证明：** 把钝角不等式 $(\mathbf{x} - \mathbf{u})^\top(\mathbf{v} - \mathbf{u}) \le 0$ 与 $(\mathbf{y} - \mathbf{v})^\top(\mathbf{u} - \mathbf{v}) \le 0$（其中 $\mathbf{u} = \Pi_C(\mathbf{x}), \mathbf{v} = \Pi_C(\mathbf{y})$）相加，得到 $\|\mathbf{u} - \mathbf{v}\|_2^2 \le (\mathbf{x} - \mathbf{y})^\top(\mathbf{u} - \mathbf{v})$，再应用 Cauchy–Schwarz。
:::

::: {.col .fig}
@fig:ch35-opt-projection-nonexpansive
:::
:::
:::

::: {.slide title="投影梯度下降与不动点（Projected Gradient Descent and Fixed Points）"}
[投影梯度下降]{.kicker}

::: {.cols .vc}
::: {.col}
**投影梯度下降（PGD）**交替进行梯度步与到 $C$ 上的欧氏投影：

$$\mathbf{x}_{k+1} = \Pi_C\big(\mathbf{x}_k - \eta\,\nabla f(\mathbf{x}_k)\big)$$

- **不动点证书：** $\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star))$ 当且仅当对一切 $\mathbf{x} \in C$ 有 $\nabla f(\mathbf{x}^\star)^\top(\mathbf{x} - \mathbf{x}^\star) \ge 0$（没有可行下降方向；当 $f$ 凸时是全局最优）。
:::

::: {.col .fig}
@fig:ch35-opt-pgd-step-cycle
:::
:::
:::

::: {.slide title="为什么 PGD 与无约束 GD 一样快地收缩（Why PGD Contracts as Fast as Unconstrained GD）"}
[投影梯度下降]{.kicker}

在每一次梯度更新之后加上投影步会拖慢收敛吗？在 $\mu$-强凸、$L$-光滑的函数上（$\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$），非扩张性保证与无约束梯度下降*完全相同*的最坏情形收缩因子 $\rho = \max(|1 - \eta\mu|, |1 - \eta L|)$：

- **第 1 步：把 $\mathbf{x}^\star$ 写成不动点：** $\mathbf{x}^\star = \Pi_C\big(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)\big)$。
- **第 2 步：经由非扩张性剥掉 $\Pi_C$：**
  $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| = \big\|\Pi_C(\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)) - \Pi_C(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star))\big\| \le \big\|(\mathbf{x}_k - \mathbf{x}^\star) - \eta\big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\big)\big\|$$
- **第 3 步：应用微积分基本定理：** 取 $\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$（$\mu\mathbf{I} \preceq \bar{\mathbf{H}} \preceq L\mathbf{I}$），
  $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \big\|(\mathbf{I} - \eta\bar{\mathbf{H}})(\mathbf{x}_k - \mathbf{x}^\star)\big\| \le \max\big(|1 - \eta\mu|,\, |1 - \eta L|\big)\,\|\mathbf{x}_k - \mathbf{x}^\star\|$$
:::

::: {.slide title="$\kappa = 1000$ 山谷上的两阶段 PGD 动态（Two-Phase PGD Dynamics on the κ = 1000 Valley）"}
[投影梯度下降]{.kicker}

在半空间 $x_1 + x_2 \ge 1$ 上极小化 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$（$\mathbf{x}^\star = (\frac{1000}{1001}, \frac{1}{1001})$，$\lambda^\star = \frac{1000}{1001}$），用 PGD、$\eta = 1.5 \times 10^{-3}$，从 $(3, 4)$ 出发：

@!mdl-constrained-optimization-duality-projected-gradient-descent

- **为什么是 $738$ 步而不是 $10{,}200$？** 投影的第一步之后，迭代点以慢速率 $1 - \eta = 0.9985$ 穿过内部直到第 $732$ 步。一旦它在第 $733$ 步碰到边界线 $x_1 + x_2 = 1$，沿直线的受限二次函数曲率为 $500.5$，每步以 $1 - 500.5\eta = 0.249$ 收缩。
:::

::: {.slide title="投影到概率单纯形上（Sparsemax）（Projecting onto the Probability Simplex (Sparsemax)）"}
[单纯形投影]{.kicker}

::: {.cols .vc}
::: {.col}
要把得分向量 $\mathbf{y} \in \mathbb{R}^n$ 投影到概率单纯形 $\Delta = \{\mathbf{x} \succeq \mathbf{0} : \mathbf{1}^\top\mathbf{x} = 1\}$ 上，求解 $\min_{\mathbf{x} \in \Delta}\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$：

- **KKT 驻点性与松弛：** 对 $\sum_i x_i = 1$ 取乘子 $\tau$，对 $-x_i \le 0$ 取 $\lambda_i \ge 0$，驻点性 $x_i - y_i + \tau - \lambda_i = 0$ 与 $\lambda_i x_i = 0$ 塌缩成 $x_i^\star = \max(y_i - \tau,\, 0)$，其中 $\tau$ 由单位和预算唯一确定：
  $$\sum_{i=1}^n \max(y_i - \tau,\, 0) = 1$$
- **精确的 $O(n\log n)$ 排序与阈值：** 排序 $u_1 \ge \cdots \ge u_n$，形成 $\tau_k = \frac{1}{k}\big(\sum_{j=1}^k u_j - 1\big)$，并挑出满足 $u_k > \tau_k$ 的最大 $k$。
:::

::: {.col .fig}
@fig:mdl-opt-simplex-threshold
:::
:::
:::

::: {.slide title="经由顶点检验认证单纯形投影（Certifying Simplex Projections via Vertex Tests）"}
[单纯形投影]{.kicker}

因为 $x_i(\tau) = \max(y_i - \tau, 0)$ 与 $\lambda_i(\tau) = \max(0, \tau - y_i)$ 对*每一个*标量 $\tau$ 都满足驻点性、对偶可行性与互补松弛，只检查那三个 KKT 残差可能被错误的 $\tau$ 骗过：

@!constrained-simplex-projection

- 只有单位和预算 $\sum_i x_i = 1$，以及在 $n$ 个单纯形顶点 $\mathbf{e}_i$ 处检验的钝角证书 $\max_{1 \le i \le n}(\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$，认证 $\mathbf{x}^\star = \Pi_\Delta(\mathbf{y})$。
:::

::: {.slide title="为什么次梯度下降不能产生稀疏（Why Subgradient Descent Fails to Produce Sparsity）"}
[近端算子]{.kicker}

**lasso** 极小化 $F(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2 + \lambda\|\mathbf{w}\|_1$（$\mathbf{A} \in \mathbb{R}^{100 \times 8}$，$5$ 个植入的零权重，$\lambda = 3$）。若我们以 $\eta = 1/L$ 运行次梯度下降 $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\big(\mathbf{A}^\top(\mathbf{A}\mathbf{w}_k - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w}_k)\big)$，会发生什么？

@!mdl-constrained-optimization-duality-soft-thresholding-and-the-proximal-operator-2

::: {.d2l-note .warn}
**为什么次梯度步在零两侧颤振：** 在植入的零坐标处，光滑梯度幅度 $< \lambda$，因此次梯度踢 $\pm\eta\lambda$ 压过它，几乎每一步都翻转该坐标的符号，留下 $0$ 个精确零。
:::
:::

::: {.slide title="软阈值与近端算子（Soft-Thresholding and the Proximal Operator）"}
[近端算子]{.kicker}

::: {.cols .vc}
::: {.col}
**近端算子**在非光滑凸惩罚 $\psi(\mathbf{x})$ 与到 $\mathbf{z}$ 的二次系绳之间极小化：

$$\mathrm{prox}_\psi(\mathbf{z}) = \mathop{\mathrm{argmin}}_{\mathbf{x} \in \mathbb{R}^d}\left(\psi(\mathbf{x}) + \tfrac12\|\mathbf{x} - \mathbf{z}\|_2^2\right)$$

- **一维软阈值（$\psi(x) = \lambda|x|$）：** 由 Fermat 法则 $0 \in \lambda\partial|x| + (x - z)$，$\mathrm{prox}_{\lambda|\cdot|}(z) = \mathrm{sign}(z)\max(|z| - \lambda, 0)$，对 $|z| \le \lambda$ 有精确零的**死区**。
:::

::: {.col .fig}
@fig:ch35-opt-soft-thresholding-prox
:::
:::
:::

::: {.slide title="近端梯度下降（ISTA）恢复精确零（Proximal Gradient Descent (ISTA) Recovers Exact Zeros）"}
[近端算子]{.kicker}

对复合目标 $F(\mathbf{w}) = s(\mathbf{w}) + \psi(\mathbf{w})$，其中 $s$ 凸且 $L$-光滑、$\psi$ 正常闭凸，**近端梯度下降**极小化 $s$ 的 $L$-光滑二次上界加上*精确的*惩罚 $\psi$：

$$\mathbf{w}_{k+1} = \mathrm{prox}_{\eta\psi}\big(\mathbf{w}_k - \eta\,\nabla s(\mathbf{w}_k)\big)$$

@!convexity-prox-ista

- 当 $\psi(\mathbf{w}) = \lambda\|\mathbf{w}\|_1$ 时，这个更新是 **ISTA**（迭代收缩阈值算法）：它的死区 $[-\eta\lambda, \eta\lambda]$ 吸收次梯度下降颤振的精确振幅，干净地恢复全部 $5$ 个植入零。
:::

::: {.slide title="lasso 上的循环坐标下降（Cyclic Coordinate Descent on the Lasso）"}
[坐标下降]{.kicker}

::: {.cols .vc}
::: {.col}
因为 $\|\mathbf{w}\|_1 = \sum_{j=1}^d |w_j|$ 在坐标上分离，沿单独一个权重 $w_j$ 极小化 lasso（偏残差 $\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$，相关 $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$）有精确闭式：

$$w_j \leftarrow \frac{\mathrm{sign}(c_j)\,\max(|c_j| - \lambda,\, 0)}{\|\mathbf{a}_j\|_2^2}$$

- **为什么坐标扫过胜过 ISTA：** 每一步坐标使用它自己的单列曲率 $L_j = \|\mathbf{a}_j\|_2^2 \approx 100$，而不是全局特征值上限 $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A}) \approx 160$，在 $4$–$6$ 遍达到 $10^{-8}$，相比之下 ISTA 需要 $12$–$25$。
:::

::: {.col .fig}
@!mdl-convexity-coordinate-descent
:::
:::
:::

::: {.slide title="概念检查：KKT、单纯形投影与近端（Concept Check: KKT, Simplex Projection, and Prox）"}
[概念检查]{.kicker}

用 KKT 与近端法则算出这三项计算：

1. 我们把 $\mathbf{y}_1 = (1.5, 2.0)$ 与 $\mathbf{y}_2 = (0.3, 0.4)$ 投影到单位圆盘 $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - 1) \le 0$ 上。每一个的最优点 $\mathbf{x}^\star$ 与 KKT 乘子 $\lambda^\star$ 是什么？
2. 把得分向量 $\mathbf{y} = (0.9, 0.5, -0.2)$ 投影到概率单纯形 $\Delta$ 上：哪些坐标幸存（$k$），阈值 $\tau$ 是什么，$\Pi_\Delta(\mathbf{y})$ 是什么？
3. 对 $\lambda = 0.7$，在 $z = 0.5$ 与 $z = -2.0$ 处求软阈值算子 $\mathrm{prox}_{\lambda|\cdot|}(z)$。

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** $\|\mathbf{y}_1\|_2 = 2.5 > 1$（起作用）：$\lambda^\star = 2.5 - 1 = \mathbf{1.5}$ 且 $\mathbf{x}^\star = \mathbf{y}_1 / 2.5 = \mathbf{(0.6, 0.8)}$。$\|\mathbf{y}_2\|_2 = 0.5 < 1$（不起作用）：$\lambda^\star = \mathbf{0}$ 且 $\mathbf{x}^\star = \mathbf{(0.3, 0.4)}$。**(2)** 候选阈值 $\tau_k = (\sum_{j \le k} y_j - 1)/k$：$\tau_1 = -0.1 < 0.9$（有效），$\tau_2 = (1.4 - 1)/2 = 0.2 < 0.5$（有效），$\tau_3 = 0.2/3 \approx 0.067 \not< -0.2$（无效）。因此 $k = 2$，$\tau = \mathbf{0.2}$，并且 $\Pi_\Delta(\mathbf{y}) = \mathbf{(0.7, 0.3, 0.0)}$。**(3)** 在 $z = 0.5$，$|0.5| \le 0.7$ 落在死区里，因此 $\mathrm{prox}_{0.7|\cdot|}(0.5) = \mathbf{0}$。在 $z = -2.0$，$\mathrm{prox}_{0.7|\cdot|}(-2.0) = -(2.0 - 0.7) = \mathbf{-1.3}$。
:::
:::

::: {.slide title="小结：约束优化与算子（Summary: Constrained Optimization and Operators）"}
[要点]{.kicker}

| 问题 / 方法 | 数学条件 / 更新 | 最优性 / 速率保证 | 深度学习与机器学习角色 |
| :--- | :--- | :--- | :--- |
| **等式拉格朗日** | $\nabla f(\mathbf{x}^\star) + \sum_j \nu_j^\star \nabla h_j(\mathbf{x}^\star) = \mathbf{0}$，$h_j = 0$ | 在 LICQ 下必要；$\nu_j^\star = -\partial p^\star/\partial b_j$ | 超平面投影、归一化约束 |
| **不等式 KKT** | 驻点性、原/对偶可行性（$\lambda_i^\star \ge 0$）、$\lambda_i^\star g_i(\mathbf{x}^\star) = 0$ | 对凸问题充分；在 Slater 下必要 | 梯度裁剪、SVM、范数预算正则化 |
| **欧氏投影 $\Pi_C$** | $(\mathbf{y} - \Pi_C(\mathbf{y}))^\top(\mathbf{x} - \Pi_C(\mathbf{y})) \le 0\;\forall\mathbf{x}\in C$ | 唯一且非扩张（$\|\Pi_C(\mathbf{x}) - \Pi_C(\mathbf{y})\| \le \|\mathbf{x}-\mathbf{y}\|$） | PGD $\mathbf{x}_{k+1} = \Pi_C(\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k))$ 至少与 GD 一样快地收缩（同一 $\rho$） |
| **单纯形投影** | $x_i^\star = \max(y_i - \tau, 0)$ 且 $\sum_i x_i^\star = 1$ | 精确的 $O(n\log n)$ 排序与阈值 | 带精确零元素的 `sparsemax` 注意力权重 |
| **近端梯度（ISTA）** | $\mathbf{w}_{k+1} = \mathrm{prox}_{\eta\psi}(\mathbf{w}_k - \eta\nabla s(\mathbf{w}_k))$ | 凸时 $O(1/k)$，强凸时线性 $(1-\mu/L)^k$ | 软阈值 $\mathrm{prox}_{\lambda\|\cdot\|_1}$ 造出精确权重稀疏 |
:::
