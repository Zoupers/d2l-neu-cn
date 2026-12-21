# 约束优化（Constrained Optimization）
:label:`sec_mdl-constrained-optimization-duality`

到目前为止，我们优化的每一个参数（parameter）都可以取任意实数值，因此寻找极小值（minimum）就意味着去找梯度（gradient）为零的点。深度学习（deep learning）里的许多量并没有这份自由。注意力权重（attention weight）必须非负并且和为一，梯度裁剪（gradient clipping）把一次更新（update）的范数（norm）限制在某个阈值（threshold）之内，范数预算（norm budget）限制权重向量（weight vector）的大小，而支持向量机（support vector machine）则要求每一个训练间隔（training margin）至少为一。当变量必须留在可行集（feasible set）之内时，梯度在最优处很少为零，前面各节所用的零梯度检验也就失效。我们如何在约束下认出最优的点，又如何把它算出来？

梯度裁剪给出最简单的具体例子。假设我们要把向量 $\mathbf{y} = (3, 4)$ 裁剪到范数至多为 $1$。把它缩放到单位长度得到 $(0.6, 0.8)$，这正是单位圆盘（unit disk）上离 $\mathbf{y}$ 最近的点。换句话说，$(0.6, 0.8)$ 在圆盘 $\|\mathbf{x}\| \le 1$ 上极小化平方距离 $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，达到最优值 $f = 8$。然而那里的梯度是 $(-2.4, -3.2)$，远非零。使 $(0.6, 0.8)$ 成为最优的，是没有任何*容许*方向能降低 $f$：每一个保持 $\|\mathbf{x}\| \le 1$ 的移动，要么增大 $f$，要么在一阶上使它不变。要处理这类问题，我们既需要替换零梯度条件，也需要替换普通的梯度下降（gradient descent），因为后者自己会一步跨出可行集。

替换“梯度为零”的办法，是给每一个约束引入一个标量（scalar），称为它的*乘子*（multiplier），它度量最优解把该约束压得有多紧。在 $(0.6, 0.8)$ 处，边界沿外法向以强度 $4$ 往回推，从而 $(-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$。乘子给出一阶最优性条件（first-order optimality condition）：等式约束（equality constraint）上的拉格朗日条件（Lagrange condition），以及不等式上的 Karush–Kuhn–Tucker（KKT）条件（KKT conditions）。与此同时，把 $(3, 4)$ 映到 $(0.6, 0.8)$ 的投影（projection）提示了一种直接算法：先走一步普通的梯度步，再投影回最近的可行点。而当硬边界被换成带折点（kink）的惩罚时，例如套索（lasso）加在每一个权重上的绝对值惩罚，投影就推广为*近端步*（proximal step），它把小权重推到精确的零。贯穿本节，凸性（convexity）（:numref:`sec_mdl-convexity`）把这些条件变成全局最优性（global optimality）的保证，并确保我们的算法收敛。

三个想法支撑本节：KKT 条件及其对凸问题的充分性、刻画投影的钝角不等式（obtuse-angle inequality），以及软阈值（soft-thresholding）。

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

等式约束比不等式简单，因此让我们先把裁剪例子里的实心圆盘换成它的边界：在单位圆上极小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，其中 $\mathbf{y} = (3, 4)$，单位圆写成 $h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$。更一般地，我们要在单个等式约束下极小化一个可微的目标 $f : \mathbb{R}^n \to \mathbb{R}$，

$$
\min_{\mathbf{x}}\; f(\mathbf{x}) \quad \textrm{subject to} \quad h(\mathbf{x}) = 0.
$$

因为可行集是一张曲面（二维时是一条曲线），而不是一个满维区域，每一次可行移动都必须留在该曲面上。

:numref:`fig_mdl-opt-lagrange-tangency` 画出最优的几何特征。假设我们站在一个可行点上，那里 $f$ 的水平集（level set）*穿过*圆周。那么 $\nabla f$ 沿圆周有一个非零分量，因此沿圆周朝该分量的反方向滑动，就能在不离开可行集的情况下降低 $f$。这样的点不可能是最优的。最优只能出现在水平集与圆周*相切*的地方，使得沿圆周的每一次移动都在一阶上使 $f$ 不变。由于相切的曲线共享平行的法向量，$\nabla f$ 在最优处必须是 $\nabla h$ 的标量倍数。

![在单位圆 $h(\mathbf{x})=0$ 上极小化 $f=\tfrac12\|\mathbf{x}-\mathbf{y}\|^2$，其中 $\mathbf{y}=(3,4)$。当水平集穿过圆周时，$\nabla f$ 沿约束有一个分量，给出一个可行的下降方向。在 $\mathbf{x}^\star=(0.6,0.8)$ 处，水平集与圆周相切，并且 $\nabla f=-4\,\nabla h$。对径点 $(-0.6,-0.8)$ 也满足相切条件，此时 $\nu=-6$，它是极大值。](../img/mdl-opt-lagrange-tangency.svg)
:label:`fig_mdl-opt-lagrange-tangency`

**命题（拉格朗日条件）。** *设 $\mathbf{x}^\star$ 是 $f$ 在 $\{\mathbf{x} : h(\mathbf{x}) = 0\}$ 上的局部极小值点。假设 $f$ 在 $\mathbf{x}^\star$ 处可微，$h$ 在 $\mathbf{x}^\star$ 附近连续可微，并且 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$。则存在唯一的标量 $\nu^\star$，称为**拉格朗日乘子**（Lagrange multiplier），使得*

$$
\nabla f(\mathbf{x}^\star) + \nu^\star\,\nabla h(\mathbf{x}^\star) = \mathbf{0}.
$$
:eqlabel:`eq_mdl-opt-lagrange-condition`

用文字说，目标的梯度被约束法向量的一个倍数所平衡。这与 :numref:`subsec_mdl-lagrange` 里证明的拉格朗日条件相同，那里约束写成 $g(\mathbf{x}) = c$，条件写成 $\nabla f = \mu\,\nabla g$。令 $h = g - c$ 与 $\nu = -\mu$，两种写法就一致了；这里我们用加号，因为它与接下来引入的拉格朗日函数（Lagrangian）的符号一致。

核对 :numref:`fig_mdl-opt-lagrange-tangency` 里的切点 $(0.6, 0.8)$，我们有 $\nabla f = \mathbf{x} - \mathbf{y} = (-2.4, -3.2)$ 与 $\nabla h = \mathbf{x} = (0.6, 0.8)$。两个向量确实平行，并且 $\nabla f = -4\,\nabla h$，从而给出 $\nu^\star = 4$。

假设 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ 是我们遇到的第一个**约束规范**（constraint qualification），它是本质的，而不是技术细节。考虑在 $h(\mathbf{x}) = x_1^2 + x_2^2 = 0$ 的约束下极小化 $f(\mathbf{x}) = x_1$。可行集只含单独一点 $\mathbf{0}$，它自动就是极小值点。然而 $\nabla f(\mathbf{0}) = (1, 0)$，而 $\nabla h(\mathbf{0}) = \mathbf{0}$，因此没有任何乘子 $\nu^\star$ 能满足 :eqref:`eq_mdl-opt-lagrange-condition`。因为可行集已经坍缩成没有切方向的单独一点，相切论证无从下手。

### 拉格朗日函数（The Lagrangian）

注意我们有两个未知量，$\mathbf{x}$ 与 $\nu$，以及两项要求：梯度平行与可行性。这两项要求都可以打包进 $(\mathbf{x}, \nu)$ 的单个函数的驻点条件里，这个函数称为**拉格朗日函数**，它把由乘子加权的约束加到目标上：

$$
\mathcal{L}(\mathbf{x}, \nu) = f(\mathbf{x}) + \nu\, h(\mathbf{x}).
$$
:eqlabel:`eq_mdl-opt-lagrangian-eq`

把 $\mathcal{L}$ 的全部偏导数（partial derivative）设为零，得到

$$
\nabla_{\mathbf{x}} \mathcal{L} = \nabla f + \nu\, \nabla h = \mathbf{0}
\qquad\textrm{and}\qquad
\frac{\partial \mathcal{L}}{\partial \nu} = h(\mathbf{x}) = 0,
$$

同时恢复 :eqref:`eq_mdl-opt-lagrange-condition` 与等式约束。这样一来，$\mathbf{x}$ 上的约束优化问题变成 $(\mathbf{x}, \nu)$ 上的无约束驻点问题。

让我们用拉格朗日函数求解单位圆问题。对 $\mathbf{x}$ 的驻点条件给出 $\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$，因此 $\mathbf{x} = \mathbf{y}/(1 + \nu)$ 必须落在过原点与 $\mathbf{y}$ 的直线上。再施加可行性 $\|\mathbf{x}\| = 1$，就要求 $|1 + \nu| = \|\mathbf{y}\| = 5$，从而产生两个解：

* $\nu = 4$：$\mathbf{x} = (0.6, 0.8)$，到 $\mathbf{y}$ 的距离为 $4$，此时 $f = 8$；
* $\nu = -6$：$\mathbf{x} = (-0.6, -0.8)$，到 $\mathbf{y}$ 的距离为 $6$，此时 $f = 18$。

第二个解是圆周上离 $\mathbf{y}$ *最远*的点。这突出一条重要的告诫：拉格朗日条件是必要的，而不是充分的，因为它在 $f$ 沿曲面的每一个驻点（stationary point）处都成立，包括极大值与鞍点（saddle point）。这里乘子的符号把极小值与极大值区分开。当我们在下一节转向不等式约束时，KKT 条件会把这个符号变成一条一般规则。

当有多个等式约束 $h_j(\mathbf{x}) = 0$（$j = 1, \ldots, p$）时，每一个约束得到自己的乘子，拉格朗日函数变成 $\mathcal{L} = f + \sum_j \nu_j h_j$。只要约束梯度 $\nabla h_j(\mathbf{x}^\star)$ 线性无关（linearly independent），同样的推理表明 $\nabla f(\mathbf{x}^\star)$ 落在约束法向量的*张成*（span）里——也就是说，目标梯度被约束梯度的一个线性组合所平衡。

### 超平面上最近的点（The Closest Point on a Hyperplane）
:label:`subsec_mdl-closest-point`

带线性约束的最简单约束问题，是求超平面（hyperplane）上离原点最近的点：在 $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$ 的约束下极小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|^2$。把 $\mathcal{L} = \tfrac12\|\mathbf{x}\|^2 + \nu(\mathbf{a}^\top\mathbf{x} - b)$ 的梯度设为零，得到 $\mathbf{x} + \nu\mathbf{a} = \mathbf{0}$，因此最近点必须落在法向量 $\mathbf{a}$ 上。把 $\mathbf{x} = -\nu\mathbf{a}$ 代入约束，得到 $-\nu\|\mathbf{a}\|^2 = b$，从而确定 $\nu^\star = -b/\|\mathbf{a}\|^2$。因此解与最优值是

$$
\mathbf{x}^\star = \frac{b}{\|\mathbf{a}\|^2}\,\mathbf{a},
\qquad
p^\star = \frac{b^2}{2\,\|\mathbf{a}\|^2}.
$$

几何上，最近点沿单位法向 $\mathbf{a}/\|\mathbf{a}\|$ 坐落在距离 $b/\|\mathbf{a}\|$ 处，与 :numref:`sec_mdl-geometry-linear-algebraic-ops` 的投影公式一致。

对 $\mathbf{a} = (3, 4)$ 与 $b = 5$，我们再次落到 $(0.6, 0.8)$，这次 $\nu^\star = -0.2$，$p^\star = \tfrac12$：直线 $3x_1 + 4x_2 = 5$ 在 $(0.6, 0.8)$ 处与单位圆相切。注意乘子不只是一个代数助手。若我们把 $b$ 从 $5$ 轻轻推到 $5.1$，使直线稍微远离原点，最优值大约上升 $0.02 = -\nu^\star \cdot 0.1$。正如 :numref:`subsec_mdl-shadow-prices` 将在一般情形下表明的，这正是乘子始终度量的东西：最优值对移动其约束的敏感度。

## 不等式约束与 KKT 条件（Inequality Constraints and the KKT Conditions）
:label:`subsec_mdl-kkt-conditions`

### 起作用约束与不起作用约束（Active and Inactive Constraints）

机器学习（machine learning）里的大多数约束是单侧的：范数必须至多为 $r$，概率至少为 $0$，或者资源预算不被超出。我们把不等式约束写成标准形式

$$
\min_{\mathbf{x}}\; f(\mathbf{x}) \quad \textrm{subject to} \quad g_i(\mathbf{x}) \le 0,\; i = 1, \ldots, m,
$$

使得每一个 $g_i$ 在其区域内部严格为负，在边界上为零。在解 $\mathbf{x}^\star$ 处，每一个不等式落入两种情形之一。若 $g_i(\mathbf{x}^\star) < 0$，该约束**不起作用**（inactive）：解严格落在区域内部，因此局部上该约束没有影响。若 $g_i(\mathbf{x}^\star) = 0$，该约束**起作用**（active）：解正好坐在边界上，那里不等式表现得像等式。

梯度裁剪干净地说明了这两种情形。假设我们通过在 $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - r^2) \le 0$ 的约束下极小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，把向量 $\mathbf{y}$ 投影到半径为 $r$ 的欧氏球（Euclidean ball）上。引入乘子 $\lambda$，$f + \lambda g$ 的驻点条件给出 $(\mathbf{x} - \mathbf{y}) + \lambda\mathbf{x} = \mathbf{0}$，因此 $\mathbf{x} = \mathbf{y}/(1 + \lambda)$ 始终是 $\mathbf{y}$ 的径向缩放。哪一种情形成立，取决于 $\|\mathbf{y}\|$：

* 若 $\|\mathbf{y}\| \le r$，则 $\mathbf{y}$ 已经可行，并且直接极小化 $f$。约束不起作用，$\lambda^\star = 0$，并且 $\mathbf{x}^\star = \mathbf{y}$；例如 $\mathbf{y} = (0.3, 0.4)$ 与 $r = 1$ 保持不动。
* 若 $\|\mathbf{y}\| > r$，没有任何内点可以是最优的，因为任何内部极小值都必须是 $f$ 的无约束极小值，而唯一的无约束极小值是不可行的点 $\mathbf{y}$。因此约束必须起作用，并且 $\|\mathbf{x}^\star\| = r$ 迫使 $\lambda^\star = \|\mathbf{y}\|/r - 1 > 0$。对 $\mathbf{y} = (3, 4)$ 与 $r = 1$，我们得到 $\lambda^\star = 4$，$\mathbf{x}^\star = (0.6, 0.8)$，以及 $p^\star = \tfrac12 \cdot 4^2 = 8$。

两种情形坍缩成一个公式，

$$
\mathbf{x}^\star = \frac{\mathbf{y}}{\max\left(1,\; \|\mathbf{y}\|/r\right)},
$$

它放过短向量，并把长向量缩放到范数 $r$。把它用到梯度向量上，这就是*梯度裁剪* :cite:`Pascanu.Mikolov.Bengio.2013`。在代码里，分情形变成单独一个 `max`，并且我们可以直接核对：在裁剪后的点上，$f$ 的梯度被 $\lambda^\star$ 乘以约束梯度 $\nabla g(\mathbf{x}) = \mathbf{x}$ 所抵消。

```{.python .input #mdl-constrained-optimization-duality-active-and-inactive-constraints}
y, r = np.array([3.0, 4.0]), 1.0
lam = max(np.linalg.norm(y) / r - 1, 0.0)    # multiplier: 0 if y is inside the ball
x = y / (1 + lam)                            # x* = y / max(1, |y|/r)
print('x* =', x, ' lambda* =', lam, ' f(x*) =', 0.5 * ((x - y)**2).sum())
print('grad f(x*) =', x - y, ' lambda* grad g(x*) =', lam * x,
      ' sum =', (x - y) + lam * x)
```

即使 $\nabla f$ 远非零，驻点条件仍然成立：目标梯度 $(-2.4, -3.2)$ 与边界的推力 $(2.4, 3.2)$ 之和为零，乘子 $\lambda^\star = 4$ 给出它们长度之比。

注意乘子符号的几何含义。因为离开球体时 $g(\mathbf{x})$ 增大，它的梯度 $\nabla g = \mathbf{x}$ 指向外侧。把驻点条件写成 $-\nabla f = \lambda\nabla g$ 且 $\lambda > 0$，意思是下坡方向 $-\nabla f$ 向外拉，而边界墙往回推。若 $-\nabla f$ 反而指向内侧，我们就可以走进球的内部来降低 $f$，因此该点不可能是最优的。于是负乘子被排除：$\lambda = -6$ 会选出圆周上的远点 $(-0.6, -0.8)$，它是圆盘上的极大值而不是极小值。与等式约束不同，不等式墙只朝一个方向推。

### Karush–Kuhn–Tucker 条件（The Karush--Kuhn--Tucker Conditions）

把不等式约束与等式约束合在一起，得到一般的优化问题

$$
\min_{\mathbf{x}}\; f(\mathbf{x}) \quad \textrm{subject to} \quad
g_i(\mathbf{x}) \le 0,\; i = 1, \ldots, m, \qquad h_j(\mathbf{x}) = 0,\; j = 1, \ldots, p.
$$
:eqlabel:`eq_mdl-opt-standard-problem`

它的**拉格朗日函数**给每一个约束分配一个乘子，并且不等式乘子必须非负：

$$
\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})
= f(\mathbf{x}) + \sum_{i=1}^m \lambda_i\, g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j\, h_j(\mathbf{x}),
\qquad \lambda_i \ge 0.
$$
:eqlabel:`eq_mdl-opt-lagrangian`

在任何满足某个约束规范的局部极小值点 $\mathbf{x}^\star$ 处（我们在下一小节说明是哪些），存在乘子满足四条 **Karush–Kuhn–Tucker（KKT）条件** :cite:`Karush.1939,Kuhn.Tucker.1951`：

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

前三条条件我们已经在例子里见过：梯度的平衡、约束本身的满足，以及对不等式乘子的单向符号限制。第四条，**互补松弛**（complementary slackness），说对每一个 $i$，$\lambda_i^\star$ 与 $g_i(\mathbf{x}^\star)$ 至少有一个必须为零。因此，每一个不起作用的约束（$g_i(\mathbf{x}^\star) < 0$）自动得到 $\lambda_i^\star = 0$，并从驻点方程里掉出去。记住一条微妙的不对称：正乘子保证约束起作用，但起作用的约束仍可能有 $\lambda_i^\star = 0$，如果它恰好碰到 $\mathbf{x}^\star$ 却不施加任何力。在球投影的例子里，互补松弛编码了我们手算过的那个精确分情形，并且在 $(0.6, 0.8)$ 处有 $\lambda^\star g(\mathbf{x}^\star) = 4 \cdot 0 = 0$。

:numref:`fig_mdl-opt-kkt-active-set` 同时画出驻点条件与对偶可行性（dual feasibility）的几何。在最优处，下降方向 $-\nabla f$ 必须是起作用约束外法向的非负线性组合。等价地，$-\nabla f$ 落在这些外法向所张成的锥（*法锥*（normal cone））之内，而不起作用的约束什么也不贡献。

![由两个不等式约束定义的可行区域上，KKT 条件的几何。在 (a) 中，一个约束在 $\mathbf{x}^\star$ 处起作用，另一个不起作用：$-\nabla f$ 与起作用的外法向对齐，且 $\lambda_1 > 0$，而 $\lambda_2 = 0$。在 (b) 中，两个约束在一个角点处都起作用，因此 $-\nabla f$ 必须落在由两个外法向张成的阴影法锥里。橙色弧线表示 $f$ 在其无约束极小值点（+）周围的水平集。](../img/mdl-opt-kkt-active-set.svg)
:label:`fig_mdl-opt-kkt-active-set`

与拉格朗日条件一样，KKT 条件是一阶条件，单靠它们并不充分。考虑在 $[-1, 1]$ 上极小化 $f(x) = -x^2$，写成 $x - 1 \le 0$ 与 $-1 - x \le 0$。在 $x = 0$ 处，梯度为零，两个约束都不起作用，把两个乘子都设为零就满足全部四条 KKT 条件——然而 $x = 0$ 是*极大值*。真正的极小值 $x = \pm 1$ 也是 KKT 点，各自在其起作用的边界约束上带有乘子 $2$。

### 约束规范与充分性（Constraint Qualifications and Sufficiency）
:label:`subsec_mdl-constraint-qualifications`

这留下两个互补的问题。第一，局部极小值何时*保证*满足 KKT 条件？第二，KKT 点何时*保证*是极小值？

对第一个问题，答案与等式情形平行：只要某个约束规范成立，极小值就必须满足 KKT 条件。最常见的一般条件是*线性无关约束规范*（linear independence constraint qualification, LICQ）。假设 $\mathbf{x}^\star$ 是 :eqref:`eq_mdl-opt-standard-problem` 的局部极小值点，并且 $f$、$g_i$ 与 $h_j$ 连续可微。若全部起作用的不等式约束的梯度，连同全部等式约束的梯度，

$\{\nabla g_i(\mathbf{x}^\star) : g_i(\mathbf{x}^\star) = 0\} \cup \{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\}$，

线性无关，则保证存在满足 :eqref:`eq_mdl-opt-kkt` 的乘子（:citet:`Nocedal.Wright.2006`，第 12 章）。LICQ 直接推广 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$，练习 :exref:`ex_mdl-constrained-degenerate-constraints` 说明它失效时会出什么问题。

对凸问题，有一个简单得多的检验，它只需要找到单独一个可行点，而不必去检查未知解处的梯度。当 $f$ 与每一个 $g_i$ 都是凸的（convex），并且每一个 $h_j$ 都是仿射的（affine）时，称问题 :eqref:`eq_mdl-opt-standard-problem` 为*凸*问题。若存在一点 $\bar{\mathbf{x}}$ 使得

$$
\begin{aligned}
g_i(\bar{\mathbf{x}}) &< 0 \quad\textrm{for every } g_i \textrm{ that is not affine}, \\
g_i(\bar{\mathbf{x}}) &\le 0 \quad\textrm{for every affine } g_i, \\
h_j(\bar{\mathbf{x}}) &= 0 \quad\textrm{for every } j.
\end{aligned}
$$
:eqlabel:`eq_mdl-opt-slater`

则凸问题满足 **Slater 条件**（Slater's condition） :cite:`Slater.1950`。用平常的话说，$\bar{\mathbf{x}}$ 必须可行，并且严格落在每一个弯曲的不等式约束内部；若全部约束都是仿射的，则仅仅可行性就已经满足 Slater 条件。（当 $f$ 或某个 $g_i$ 只定义在 $\mathbb{R}^n$ 的一个子集上时——这里不会出现这种情形——$\bar{\mathbf{x}}$ 还必须落在该定义域的相对内部。）对欧氏球，$\bar{\mathbf{x}} = \mathbf{0}$ 立刻可用，因为 $g(\mathbf{0}) = -r^2/2 < 0$。只要 Slater 条件对一个带可微 $f$ 与 $g_i$ 的凸问题成立，每一个极小值都是 KKT 点 :cite:`Boyd.Vandenberghe.2004`。更深的原因是强对偶（strong duality），:numref:`subsec_mdl-strong-duality` 从同一个条件把它推导出来。

凸性也解决第二个问题，给出本节最有用的一条结果。

**命题（凸性下 KKT 的充分性）。** *在问题 :eqref:`eq_mdl-opt-standard-problem` 中，设 $f$ 与每一个 $g_i$ 凸且可微，每一个 $h_j$ 仿射。若 $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 满足 KKT 条件 :eqref:`eq_mdl-opt-kkt`，则 $\mathbf{x}^\star$ 是全局极小值点（global minimum）。*

**证明。** 定义 $\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$。因为 $\lambda_i^\star \ge 0$，$\varphi$ 是凸函数的非负组合再加上仿射项，所以 $\varphi$ 是凸的。驻点条件说 $\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$，这意味着 $\mathbf{x}^\star$ 是 $\varphi$ 在整个 $\mathbb{R}^n$ 上的*全局*极小化点。现在任取一个可行的 $\mathbf{x}$。由于 $\lambda_i^\star \ge 0$、$g_i(\mathbf{x}) \le 0$ 以及 $h_j(\mathbf{x}) = 0$，我们有

$$
f(\mathbf{x}) \;\ge\; f(\mathbf{x}) + \sum_i \lambda_i^\star g_i(\mathbf{x}) + \sum_j \nu_j^\star h_j(\mathbf{x})
= \varphi(\mathbf{x}) \;\ge\; \varphi(\mathbf{x}^\star)
= f(\mathbf{x}^\star),
$$

其中最后一个等式来自互补松弛（$\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$）与原可行性（primal feasibility）（$h_j(\mathbf{x}^\star) = 0$）。$\blacksquare$

注意这条短证明里藏着一条更广的原则。对*任何*固定的、满足 $\boldsymbol{\lambda} \ge 0$ 的乘子，第一个不等式对每一个可行的 $\mathbf{x}$ 都成立，因此在 $\mathbf{x}$ 上极小化拉格朗日函数，始终给出约束最优值的一个下界；在 KKT 乘子处，这个下界是精确的。:numref:`sec_mdl-lagrangian-duality` 从这一观察出发，建立起整套对偶（duality）理论。于是，对凸问题，KKT 条件始终充分——并且在 Slater 条件下它们也必要，从而完全刻画全局极小值。

## 投影与投影梯度下降（Projections and Projected Gradient Descent）
:label:`subsec_mdl-projected-gd`

KKT 条件告诉我们如何*认出*一个最优解，并且对简单约束，它们让我们用手把它解出来。要更一般地*计算*解，我们把梯度下降与最近可行点运算配对：走一步标准的梯度步，一旦它离开可行集，就把它投影回去。

### 到凸集上的投影（Projection onto a Convex Set）

对一个非空闭凸集 $C \subseteq \mathbb{R}^n$，点 $\mathbf{y}$ 到 $C$ 上的**投影**是 $C$ 中离 $\mathbf{y}$ 最近的唯一点，

$$
\Pi_C(\mathbf{y}) = \mathop{\mathrm{argmin}}_{\mathbf{x} \in C}\; \tfrac12 \|\mathbf{x} - \mathbf{y}\|^2.
$$

为什么唯一的极小化点总是存在？因为我们可以把 $C$ 与一个以 $\mathbf{y}$ 为心的大闭球相交，而不排除最优解；该交集闭且有界（因而紧（compact）），所以连续目标在那里取得极小值。平方距离的严格凸性随后排除平局，使 $\Pi_C$ 成为一个良定义的映射。

我们已经用闭式（closed form）算出过两个投影：到超平面上（最近点问题）以及到球上（裁剪公式）。到半空间（half-space） $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \ge b\}$ 上的投影，立刻从超平面公式得到。若 $\mathbf{y}$ 已经满足不等式，我们就放过它；若它违反不等式，我们就沿 $\mathbf{a}$ 一直走到边界超平面上：

$$
\Pi(\mathbf{y}) = \mathbf{y} + \frac{\max(0,\; b - \mathbf{a}^\top\mathbf{y})}{\|\mathbf{a}\|^2}\,\mathbf{a}.
$$

到闭凸集上的投影服从一条异常干净的几何刻画。设 $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$ 是 $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ 在 $C$ 上的极小化点。对任何其他点 $\mathbf{x} \in C$，凸性保证从 $\hat{\mathbf{x}}$ 到 $\mathbf{x}$ 的整条线段都留在 $C$ 内。因此从 $\hat{\mathbf{x}}$ 朝 $\mathbf{x}$ 移动，不能在一阶上降低目标，所以它的方向导数（directional derivative）非负：$(\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}}) \ge 0$。把符号反过来，得到**钝角不等式**（或变分不等式（variational inequality））：

$$
\left(\mathbf{y} - \Pi_C(\mathbf{y})\right)^\top \left(\mathbf{x} - \Pi_C(\mathbf{y})\right) \;\le\; 0
\qquad \textrm{for all } \mathbf{x} \in C.
$$
:eqlabel:`eq_mdl-opt-proj-variational`

几何上，*残差*（residual）向量 $\mathbf{y} - \Pi_C(\mathbf{y})$ 与从 $\Pi_C(\mathbf{y})$ 指向每一个点 $\mathbf{x} \in C$ 的向量，夹角至少为 $90^\circ$（:numref:`fig_mdl-opt-projection-inequality`，图 (a)）。换一种说法，过 $\Pi_C(\mathbf{y})$、以 $\mathbf{y} - \Pi_C(\mathbf{y})$ 为法向的超平面，是 $C$ 的一张*支撑超平面*（supporting hyperplane），把整个集合 $C$ 留在它的远侧。

![(a) 残差 $\mathbf{y}-\Pi_C(\mathbf{y})$ 与进入 $C$ 的每一个方向夹角至少为 $90^\circ$，因此 $C$ 完全落在过 $\Pi_C(\mathbf{y})$ 的支撑线（supporting line）的远侧。(b) 到闭凸集上的投影从不增大距离：$\|\mathbf{u}-\mathbf{v}\|\le\|\mathbf{x}-\mathbf{x}'\|$。](../img/mdl-opt-projection-inequality.svg)
:label:`fig_mdl-opt-projection-inequality`

让我们在贯穿例子上核对这条不等式。对投影到单位圆盘上的 $\mathbf{y} = (3, 4)$，残差是 $(2.4, 3.2) = 4\,(0.6, 0.8)$——再次是乘子乘以外法向。对任何满足 $\|\mathbf{x}\| \le 1$ 的 $\mathbf{x}$，

$$
(2.4, 3.2)^\top\bigl(\mathbf{x} - (0.6, 0.8)\bigr) = 4\,(0.6x_1 + 0.8x_2) - 4 \;\le\; 4\,\|\mathbf{x}\| - 4 \;\le\; 0,
$$

其中第一个不等式用到 Cauchy–Schwarz，$\mathbf{u}^\top\mathbf{v} \le \|\mathbf{u}\|\,\|\mathbf{v}\|$。这里的支撑线是 $3x_1 + 4x_2 = 5$，正是最近点例子里的那张超平面。

同样重要的是，钝角不等式也是*充分*的。假设某个点 $\hat{\mathbf{x}} \in C$ 满足 :eqref:`eq_mdl-opt-proj-variational`，并记 $\varphi(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|^2$，它在 $\hat{\mathbf{x}}$ 处的梯度是 $\hat{\mathbf{x}} - \mathbf{y}$。因为凸的可微函数始终位于其切平面（tangent plane）之上（:numref:`sec_mdl-convexity`），我们有 $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}}) + (\hat{\mathbf{x}} - \mathbf{y})^\top(\mathbf{x} - \hat{\mathbf{x}})$。由假设，最后一项对每一个 $\mathbf{x} \in C$ 非负，因此在整个 $C$ 上 $\varphi(\mathbf{x}) \ge \varphi(\hat{\mathbf{x}})$，这就证明 $\hat{\mathbf{x}} = \Pi_C(\mathbf{y})$。于是 :eqref:`eq_mdl-opt-proj-variational` *完全刻画*投影。投影算法所需的每一条性质都直接从它流出，首先是投影从不拉长距离这一事实。

**命题（投影是非扩张的）。** *对非空闭凸集 $C$ 以及一切 $\mathbf{x}, \mathbf{y} \in \mathbb{R}^n$，*

$$
\|\Pi_C(\mathbf{x}) - \Pi_C(\mathbf{y})\| \;\le\; \|\mathbf{x} - \mathbf{y}\|.
$$

**证明。** 令 $\mathbf{u} = \Pi_C(\mathbf{x})$ 与 $\mathbf{v} = \Pi_C(\mathbf{y})$。把 :eqref:`eq_mdl-opt-proj-variational` 用两次——先在 $\mathbf{x}$ 处以 $\mathbf{v} \in C$，再在 $\mathbf{y}$ 处以 $\mathbf{u} \in C$——得到

$$
(\mathbf{x} - \mathbf{u})^\top(\mathbf{v} - \mathbf{u}) \le 0,
\qquad
(\mathbf{y} - \mathbf{v})^\top(\mathbf{u} - \mathbf{v}) \le 0.
$$

把这两个不等式相加，得到 $(\mathbf{x} - \mathbf{y} - (\mathbf{u} - \mathbf{v}))^\top(\mathbf{v} - \mathbf{u}) \le 0$，整理后成为

$$
\|\mathbf{u} - \mathbf{v}\|^2 \;\le\; (\mathbf{x} - \mathbf{y})^\top (\mathbf{u} - \mathbf{v})
\;\le\; \|\mathbf{x} - \mathbf{y}\|\, \|\mathbf{u} - \mathbf{v}\|
$$

由 Cauchy–Schwarz。除以 $\|\mathbf{u} - \mathbf{v}\|$ 就完成证明（而当 $\|\mathbf{u} - \mathbf{v}\| = 0$ 时断言是平凡的）。$\blacksquare$

:numref:`fig_mdl-opt-projection-inequality` 的图 (b) 直观地画出这一点：圆盘外的两点，始终至少和它们的投影一样远。这里 $C$ 的凸性是本质的。取非凸的两点集 $C = \{-1, 1\}$：则 $y = 0.01$ 投影到 $1$，而 $y = -0.01$ 投影到 $-1$，把输入间隔 $0.02$ 变成输出间隔 $2$——并且在 $y = 0$ 处投影甚至不唯一。投影到非凸集上，既可以不连续，也可以是多值的。

### 投影梯度下降（Projected Gradient Descent）

**投影梯度下降**（projected gradient descent, PGD）通过在每一步梯度之后做投影，把投影变成迭代求解器：

$$
\mathbf{x}_{k+1} = \Pi_C\left(\mathbf{x}_k - \eta\, \nabla f(\mathbf{x}_k)\right).
$$
:eqlabel:`eq_mdl-opt-pgd`

每一个迭代点（iterate）按构造保持可行。更好的是，PGD 的不动点恰好就是约束驻点。对任何可微的 $f$、闭凸的 $C$ 以及步长（step size） $\eta > 0$，不动点方程 $\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta \nabla f(\mathbf{x}^\star))$ 成立，当且仅当 $\mathbf{x}^\star \in C$ 以 $\mathbf{y} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$ 满足钝角不等式 :eqref:`eq_mdl-opt-proj-variational`。消去 $\mathbf{x}^\star$ 并除以 $\eta > 0$，把该不等式变成

$$
\nabla f(\mathbf{x}^\star)^\top (\mathbf{x} - \mathbf{x}^\star) \;\ge\; 0
\qquad \textrm{for all } \mathbf{x} \in C.
$$

用平常的话说，没有任何可行方向是下降方向。这就是一般的约束一阶条件，当 $C = \mathbb{R}^n$ 时它退化为 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$。当 $f$ 凸时，切平面不等式立刻使该条件对全局极小值充分；当 $f$ 非凸时，它认证驻点性。而当 $C = \{\mathbf{x} : g_i(\mathbf{x}) \le 0\}$，其中可微凸的 $g_i$ 满足 Slater 条件时，它等价于 KKT 条件。

额外的投影步会不会拖慢梯度下降？出人意料的是，不会——并且非扩张性（nonexpansiveness）给出一个三行证明。

**命题（PGD 至少与梯度下降收缩得一样快）。** *设 $C$ 非空、闭且凸，设 $f$ 二次连续可微，并且对某个 $0 < \mu \le L$ 有 $\mu\mathbf{I} \preceq \nabla^2 f \preceq L\mathbf{I}$，设 $\mathbf{x}^\star$ 是 $f$ 在 $C$ 上的极小化点，并设 $\eta > 0$。则 :eqref:`eq_mdl-opt-pgd` 的迭代点满足*

$$
\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \;\le\; \rho\, \|\mathbf{x}_k - \mathbf{x}^\star\|,
\qquad \rho = \max\left(|1 - \eta\mu|,\; |1 - \eta L|\right).
$$
:eqlabel:`eq_mdl-opt-pgd-contraction`

**证明。** (i) 因为 $\mathbf{x}^\star$ 是 PGD 的不动点，我们可以写成 $\mathbf{x}^\star = \Pi_C(\mathbf{b})$，其中 $\mathbf{b} = \mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)$。(ii) 对 $\mathbf{b}$ 的这一选取是关键一步：把非扩张性用到 $\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)$ 与 $\mathbf{b}$ 上，就把投影整个剥掉，

$$
\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \;\le\; \left\|(\mathbf{x}_k - \mathbf{x}^\star) - \eta\left(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\right)\right\|.
$$

(iii) 沿连接 $\mathbf{x}^\star$ 与 $\mathbf{x}_k$ 的线段应用微积分基本定理（fundamental theorem of calculus），我们有 $\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \bar{\mathbf{H}}(\mathbf{x}_k - \mathbf{x}^\star)$，其中 $\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$。这个平均海森矩阵（Hessian）对称，并且全部特征值（eigenvalue）落在 $[\mu, L]$ 里，因此 $\mathbf{I} - \eta\bar{\mathbf{H}}$ 的每一个特征值都形如 $1 - \eta h$，其中 $h \in [\mu, L]$，并且模至多为 $\rho$。于是右端至多为 $\rho\,\|\mathbf{x}_k - \mathbf{x}^\star\|$。$\blacksquare$

一旦第 (ii) 步去掉投影，剩下的只是无约束梯度下降的收缩。对二次型 $f = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$，我们有 $\bar{\mathbf{H}} = \mathbf{A}$，并且第 (iii) 步恢复 :numref:`sec_mdl-gradient-based-optimization` 里精确的逐模态因子 $|1 - \eta\lambda_i(\mathbf{A})|$，只要 $0 < \eta < 2/L$，它就严格小于 $1$。对一个凸的 $L$-光滑（$L$-smooth）但非强凸的 $f$，取 $\eta = 1/L$ 的 PGD 同样保持梯度下降的 $O(1/k)$ 目标值速率 :cite:`Nesterov.2018`。

让我们检验收缩因子 $\rho$ 在实践中有多紧。考虑病态（ill-conditioned）二次型 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$，条件数（condition number） $\kappa = 10^3$，在半空间 $x_1 + x_2 \ge 1$（写成 $g(\mathbf{x}) = 1 - x_1 - x_2 \le 0$）上极小化。我们可以用手解 KKT 条件：无约束极小化点 $\mathbf{0}$ 不可行，因此约束必须起作用。驻点条件 $(x_1, 1000\,x_2) - \lambda(1, 1) = \mathbf{0}$ 给出 $x_1 = \lambda$ 与 $x_2 = \lambda/1000$，把它们代入 $x_1 + x_2 = 1$，得到 $\lambda^\star = 1000/1001 \approx 0.999$，$\mathbf{x}^\star = (1000/1001,\; 1/1001) \approx (0.999, 0.001)$，以及 $p^\star = 500/1001 \approx 0.4995$。

现在以步长 $\eta = 0.0015$ 运行 PGD，安全地低于稳定性上限 $2/L = 0.002$。命题保证每步因子 $\rho = \max(1 - \eta,\ |1 - 1000\,\eta|) = 0.9985$。从距离 $\mathbf{x}^\star$ 为 $4.47$ 的 $(3, 4)$ 出发，该界预测最多需要 $\log(4.47 \times 10^6)/\log(1/\rho) \approx 10{,}200$ 步才能达到距离 $10^{-6}$。下面的代码运行 PGD，并检查最坏的单步比、实际步数、每一步开始碰到边界的时刻、沿边界的收缩比，以及最终的梯度。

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

最大的单步比 $0.9977$ 接近 $\rho = 0.9985$，因此最坏情形的每步界几乎是紧的。然而总步数是一个令人愉快的意外：$738$ 步，而不是 $10{,}200$。打印出的诊断揭示了原因——轨迹展开成两个截然不同的阶段。在第一阶段，初始步之后约束不起作用：刚性坐标 $x_2$ 在几十次迭代内坍缩，而平坦坐标 $x_1$ 以每步因子 $1 - \eta$ 向内爬，正如无约束梯度下降。从 $x_1 = 3$ 到达边界直线大约需要 $\log 3 / \eta \approx 730$ 步。从第 $733$ 步起，每一次更新都碰到边界，并被投影到直线 $x_1 + x_2 = 1$ 上。沿该直线，二次型的曲率（curvature）是 $(1 + 1000)/2 = 500.5$，因此到 $\mathbf{x}^\star$ 的距离每步缩小 $1 - 500.5\,\eta = 0.249$——这正是沿该直线的一维梯度下降的精确速率——再只需很少几步就结束这次运行。虽然 $\rho$ 必须防备平面上任何地方的最坏曲率，一旦约束起作用，只有*沿边界*的曲率才要紧。最后，注意终止时的梯度：$(0.999, 0.999) = \lambda^\star(1, 1) = -\lambda^\star\nabla g$。它远未消失，而是把我们手算得到的乘子 $\lambda^\star = 1000/1001$ 交还回来。

只要 $\Pi_C$ 计算便宜，PGD 就是主力。非负约束只需把负分量置零，就投影到非负正交锥上；权重矩阵各行上的最大范数约束，则在每次更新后把每一行缩放到球上。或许最著名的深度学习应用，是通过对输入扰动 $\boldsymbol{\delta}$ 做投影梯度上升来生成对抗样本（adversarial example），其中 $\|\boldsymbol{\delta}\|_\infty \le \epsilon$，投影只是把每一个分量裁剪到 $[-\epsilon, \epsilon]$ :cite:`Madry.Makelov.Schmidt.ea.2018`。记住，梯度裁剪也使用球投影，但它投影的是*梯度向量*而不是参数，因此它不是任何权重约束上的 PGD（练习 :exref:`ex_mdl-constrained-projected-fixed-points` 突出这一差别）。裁剪所做到的，是在曲率随梯度增大的地方保持一步安全（:numref:`subsec_mdl-relaxed-smoothness`）。

### 到单纯形上的投影（Projection onto the Simplex）

注意力权重与类别概率生活在**概率单纯形**（probability simplex） $\Delta = \{\mathbf{x} : \mathbf{x} \ge 0,\; \sum_i x_i = 1\}$ 上。给定一个实数得分向量 $\mathbf{y}$，我们如何找到 $\Delta$ 上最近的点？问题

$$
\min_{\mathbf{x}}\; \tfrac12\|\mathbf{x} - \mathbf{y}\|^2
\quad \textrm{subject to} \quad \textstyle\sum_i x_i = 1, \;\; -x_i \le 0,
$$

是一个小型**二次规划**（quadratic program, QP）——带仿射约束的凸二次目标——而 KKT 条件把它坍缩成求解单独一个标量。为和约束引入乘子 $\tau$，为非负约束 $-x_i \le 0$ 引入乘子 $\lambda_i \ge 0$。驻点条件给出 $x_i - y_i + \tau - \lambda_i = 0$，互补松弛把坐标分成两组。凡是 $x_i > 0$ 的地方，必须有 $\lambda_i = 0$，从而 $x_i = y_i - \tau$。凡是 $x_i = 0$ 的地方，驻点条件给出 $\lambda_i = \tau - y_i$，而对偶可行性 $\lambda_i \ge 0$ 迫使 $y_i \le \tau$。把两种情形合在一起，得到

$$
x_i^\star = \max(y_i - \tau,\, 0),
\qquad \textrm{with } \tau \textrm{ set by } \sum_i \max(y_i - \tau,\, 0) = 1.
$$
:eqlabel:`eq_mdl-opt-simplex`

换句话说，投影到单纯形上，只是把每一个得分下移同一个阈值 $\tau$，并把负的结果裁剪到零。出人意料的是，这个阈值公式对*任何* $\tau$ 都自动满足驻点条件、互补松弛、对偶可行性与非负性；单独由单位和预算 $\sum_i x_i = 1$ 钉住 $\tau$。因为左端 $\varphi(\tau) = \sum_i \max(y_i - \tau, 0)$ 连续、分段线性，并且在它为正的地方严格递减，所以存在唯一的 $\tau$ 求解 $\varphi(\tau) = 1$。

一次快速的手算表明如何找到 $\tau$。取已经排好序的向量 $\mathbf{y} = (0.9, 0.5, -0.2)$，并猜测 $k$ 个最大的得分在零以上存活。那么预算 $\sum_{j \le k}(y_j - \tau) = 1$ 预测候选阈值 $\tau_k = (\sum_{j \le k} y_j - 1)/k$，它自洽仅当第 $k$ 个得分严格高于 $\tau_k$：

* $k = 1$：$\tau_1 = -0.1$，并且 $y_1 = 0.9 > \tau_1$；
* $k = 2$：$\tau_2 = 0.2$，并且 $y_2 = 0.5 > \tau_2$；
* $k = 3$：$\tau_3 \approx 0.067$，但 $y_3 = -0.2 < \tau_3$。

最大的有效选择是 $k = 2$，给出 $\tau = 0.2$ 与 $\mathbf{x}^\star = (0.7, 0.3, 0)$（:numref:`fig_mdl-opt-simplex-threshold`）。作为对照，把 softmax 用到同一组得分上得到 $(0.50, 0.33, 0.17)$，每一个分量都保持严格为正。

![在 (a) 中把 $\mathbf{y}=(0.9,0.5,-0.2)$ 投影到概率单纯形上：每一个得分被阈值 $\tau=0.2$ 下移并在零处裁剪，$\tau$ 由 $\sum_i x_i=1$ 唯一确定。(b) 中对同一组得分做 softmax，每一个坐标都保持严格为正。](../img/mdl-opt-simplex-threshold.svg)
:label:`fig_mdl-opt-simplex-threshold`

两条简单的观察把这次手算变成一般算法。第一，*支撑*（support） $\{i : x_i^\star > 0\}$ 始终由最大的那些得分组成：若 $y_i > y_j$ 且 $x_j^\star > 0$，则 $x_i^\star \ge y_i - \tau > y_j - \tau = x_j^\star > 0$。（*起作用*的符号约束是剩下的那些零坐标。）第二，一旦得分被排成 $u_1 \ge \cdots \ge u_n$，检验 $u_k > \tau_k$ 对直到真正支撑大小的每一个 $k$ 都成立，并在其后失败。确实，整理 $u_k > \tau_k$ 得到 $\sum_{j < k}(u_j - u_k) < 1$，这正是 $\varphi(u_k) < 1 = \varphi(\tau)$；因为 $\varphi$ 严格递减，这等价于 $u_k > \tau$。因此我们给 $\mathbf{y}$ 排序，选取满足 $u_k > \tau_k$ 的最大 $k$，并令 $\tau = \tau_k$，花费 $O(n \log n)$ 时间 :cite:`Held.Wolfe.Crowder.1974,Duchi.Shalev-Shwartz.Singer.ea.2008`。

当用到注意力得分上时，这种单纯形投影称为 *sparsemax* :cite:`Martins.Astudillo.2016`，因为它给低得分位置分配精确的零权重。softmax 与 sparsemax 只差一个正则化（regularization）项：展开平方距离表明，sparsemax 在 $\Delta$ 上极大化 $\mathbf{y}^\top\mathbf{x} - \tfrac12\|\mathbf{x}\|^2$，而 softmax 极大化 $\mathbf{y}^\top\mathbf{x} + H(\mathbf{x})$，用 Shannon 熵（Shannon entropy）替换二次惩罚（:numref:`sec_mdl-lagrangian-duality`）。

每当我们实现一个投影，核对它的输出是好习惯。KKT 残差是自然的第一道检验，不过我们必须小心哪些残差真正有区分力。下面的单元在算出的 $\tau$ 以及扰动值 $\tau + 0.3$ 上检验六个随机得分，然后用钝角不等式 :eqref:`eq_mdl-opt-proj-variational` 的最优性证书做核对。因为 :eqref:`eq_mdl-opt-proj-variational` 的左端对 $\mathbf{x}$ 是仿射的，它在 $\Delta$ 上的最大值出现在某个顶点，因此检验 $n$ 个标准基向量 $\mathbf{e}_i$ 就足以认证整个单纯形。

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

通常六个坐标里有三到五个被设成精确的零；这些是起作用的非负约束，各自带着正乘子 $\tau - y_i$。注意诊断上的陷阱：驻点条件、互补松弛与对偶可行性，对*正确*的 $\tau$ 和错误的 $\tau$，都在舍入误差之内通过。只有和约束抓住错误，因此只检查那三个残差并不能确认解。顶点证书则可以：看到 $\max_i (\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$ 在舍入误差之内成立，就证明单纯形上没有任何点离 $\mathbf{y}$ 更近。

## 近端算子与坐标下降（Proximal Operators and Coordinate Descent）

### 软阈值与近端算子（Soft-Thresholding and the Proximal Operator）
:label:`subsec_mdl-proximal-operators`

硬边界并不是把权重控制住的唯一办法。**套索** :cite:`Tibshirani.1996` 用一个带折点的 $\ell_1$ 惩罚替换硬墙，把它加到最小二乘（least squares）损失（loss）上，

$$
F(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2 + \lambda\|\mathbf{w}\|_1,
\qquad \mathbf{A} \in \mathbb{R}^{n \times d},
$$

它的极小化点通常把许多坐标设成精确的零。我们有意把惩罚权重写成 $\lambda$，因为它表现得像范数约束 $\|\mathbf{w}\|_1 \le c$ 的拉格朗日乘子：$F$ 的每一个极小化点，也在它所使用的 $\ell_1$ 预算 $c$ 下极小化最小二乘损失；反过来，每一个预算 $c > 0$ 对应某个惩罚 $\lambda$。:numref:`subsec_mdl-weight-decay-duality` 对套索与 $\ell_2$ 权重衰减（weight decay）都证明了这两个方向。

为了看数值上发生什么，让我们在 $\mathbb{R}^8$ 里植入一个稀疏向量 $\mathbf{w}$，带五个零坐标，生成 $n = 100$ 个带噪声的线性观测，并设 $\lambda = 3$。我们选取步长 $\eta = 1/L$，其中 $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A})$ 是 $\mathbf{A}^\top\mathbf{A}$ 的最大特征值，也是最小二乘项的光滑性常数。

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

这里 $L$ 通常落在 $130$ 与 $190$ 之间，而 $\mathbf{A}$ 的列平方范数 $\|\mathbf{a}_j\|^2$ 大约在 $100$。

最朴素的算法是次梯度下降（subgradient descent）。回想 :numref:`sec_mdl-convexity`：$|w|$ 的次梯度（subgradient）在 $w \neq 0$ 时是 $\mathrm{sign}(w)$，在折点 $w = 0$ 处是整个区间 $[-1, 1]$。每一步选取 $\mathrm{sign}(\mathbf{w})$，得到更新 $\mathbf{w} \leftarrow \mathbf{w} - \eta\left(\mathbf{A}^\top(\mathbf{A}\mathbf{w} - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w})\right)$。它能否恢复那五个零？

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

它完全没能产生精确的零。没有任何坐标落到零上，并且五个*零*坐标（那些被植入为零的坐标）几乎每一次迭代都变号，以大约 $\eta\lambda$ 的振幅来回弹跳。罪魁是零处的折点。在真正的套索解处，零坐标上的光滑梯度的幅度严格小于 $\lambda$。在零附近，惩罚项 $-\eta\lambda\,\mathrm{sign}(w_j)$ 因此主导这一步，每一次都把该坐标踢过零大约 $\eta\lambda$。因为次梯度下降每一步都从区间 $[-\lambda, \lambda]$ 里选定单独一个斜率（slope），固定步长永远无法安定在恰好抵消光滑梯度的那个斜率上。

疗法很简单：不要把带折点的惩罚线性化，而是*精确*地处理它。先在一维上，在 $x \in \mathbb{R}$ 上极小化 $\lambda|x| + \tfrac12(x - z)^2$。因为目标是凸的，$x$ 最优当且仅当 $0$ 属于它的次梯度集合：

* 若 $x \neq 0$，目标在 $x$ 处可微，因此 $\lambda\,\mathrm{sign}(x) + x - z = 0$。当 $x > 0$ 时这给出 $x = z - \lambda$，它要求 $z > \lambda$；当 $x < 0$ 时这给出 $x = z + \lambda$，它要求 $z < -\lambda$。
* 若 $x = 0$，次梯度构成区间 $[-\lambda, \lambda] - z$，它包含 $0$ 当且仅当 $|z| \le \lambda$。

这两种情形分割实直线，并合成**软阈值**，

$$
\mathrm{prox}_{\lambda|\cdot|}(z) \;=\; \mathrm{sign}(z)\, \max\left(|z| - \lambda,\, 0\right).
$$
:eqlabel:`eq_mdl-opt-soft-threshold`

任何幅度至多为 $\lambda$ 的输入都被吸到精确的零，而更大的输入则朝零收缩 $\lambda$。例如，取 $\lambda = 0.7$，$z = 0.5$ 映到 $0$，$z = 2$ 映到 $1.3$，而 $z = -2$ 映到 $-1.3$（:numref:`fig_mdl-opt-soft-threshold`）。那个死区（dead zone） $[-\lambda, \lambda]$ 正是 $\ell_1$ 正则化如何造出精确稀疏性（sparsity）的原因，而 $\ell_2$ 正则化只把权重朝零收缩，从不把它们置零。

![$\lambda = 0.7$ 时的软阈值 $\mathrm{prox}_{\lambda|\cdot|}(z)$（实线）。死区 $[-\lambda, \lambda]$ 里的输入映到 $0$，正如 $z = 0.5$ 那样；每一个其他输入朝 $0$ 移动 $\lambda$，正如 $z = 2$ 那样。虚线是恒等映射。点线是平方惩罚 $\tfrac12 x^2$ 对应的映射，它把每一个输入减半，并且除 $z = 0$ 外不把任何输入送到零。](../img/mdl-opt-soft-threshold.svg)
:label:`fig_mdl-opt-soft-threshold`

软阈值是一个远更一般的运算的一个实例。函数 $\psi$ 的**近端算子**（proximal operator）在降低 $\psi(\mathbf{x})$ 与靠近参考点 $\mathbf{z}$ 之间取舍：

$$
\mathrm{prox}_{\psi}(\mathbf{z}) \;=\; \mathop{\mathrm{argmin}}_{\mathbf{x}}\; \left( \psi(\mathbf{x}) + \tfrac12\, \|\mathbf{x} - \mathbf{z}\|^2 \right).
$$
:eqlabel:`eq_mdl-opt-prox`

对每一个*真闭凸*（proper closed convex）函数 $\psi$——也就是凸、取值于 $\mathbb{R} \cup \{+\infty\}$、至少在某处有限、并且上图（epigraph）闭——这个映射都是良定义的。在这些条件下，:eqref:`eq_mdl-opt-prox` 里的目标是 $1$-强凸的，因此有唯一的极小化点 :cite:`Parikh.Boyd.2014`。

三个特例揭示近端算子如何统一我们已经知道的想法：

* 当 $\psi = 0$ 时，近端算子就是恒等映射。
* 当 $\psi$ 是闭凸集 $C$ 的*示性函数*（indicator）（在 $C$ 上等于 $0$，在外面等于 $+\infty$）时，任何极小化点都必须落在 $C$ 里，因此近端算子退化为欧氏投影 $\mathrm{prox}_\psi = \Pi_C$。近端算子是从集合推广到函数的投影。
* 当 $\psi = \lambda\|\cdot\|_1$ 时，目标在坐标之间完全分离，因此近端算子逐坐标应用软阈值 :eqref:`eq_mdl-opt-soft-threshold`。

练习 :exref:`ex_mdl-constrained-group-lasso-prox` 算出欧氏范数的近端算子，它一次把一整块权重置零；练习 :exref:`ex_mdl-convexity-moreau-decomposition` 表明，一个范数的近端算子与到其对偶球上的投影之和是恒等映射。

### 近端梯度下降（Proximal Gradient Descent）

套索目标具有复合形式 $F = s + \psi$，把光滑损失 $s$ 与一个非光滑惩罚 $\psi$ 合在一起，后者的近端算子计算便宜。假设 $s$ 凸且梯度 $L$-Lipschitz，$\psi$ 真闭凸，并且 $0 < \eta \le 1/L$。由下降引理（descent lemma）（:numref:`sec_mdl-gradient-based-optimization`，取 $1/\eta \ge L$），$s$ 被二次模型 $s(\mathbf{x}_k) + \nabla s(\mathbf{x}_k)^\top(\mathbf{x} - \mathbf{x}_k) + \tfrac{1}{2\eta}\|\mathbf{x} - \mathbf{x}_k\|^2$ 从上界住。我们不再把 $\psi$ 也线性化，而是把 $s$ 的这个二次上界与*精确*的 $\psi$ 一起极小化。配方表明极小化点是

$$
\mathop{\mathrm{argmin}}_{\mathbf{x}}\; \psi(\mathbf{x}) + \frac{1}{2\eta}\left\|\mathbf{x} - \left(\mathbf{x}_k - \eta\nabla s(\mathbf{x}_k)\right)\right\|^2
\;=\; \mathrm{prox}_{\eta\psi}\left(\mathbf{x}_k - \eta\, \nabla s(\mathbf{x}_k)\right),
$$

这是光滑部分上的一步普通梯度步，随后是折点部分上的一步近端步。迭代这一更新，

$$
\mathbf{x}_{k+1} = \mathrm{prox}_{\eta\psi}\left(\mathbf{x}_k - \eta\, \nabla s(\mathbf{x}_k)\right),
$$
:eqlabel:`eq_mdl-opt-ista`

给出**近端梯度下降**（proximal gradient descent），当 $\psi = \lambda\|\cdot\|_1$ 时称为 **ISTA**（迭代收缩阈值算法（iterative shrinkage-thresholding algorithm, ISTA））。它同时包含投影梯度下降（取 $\psi$ 为 $C$ 的示性函数）与普通梯度下降（取 $\psi = 0$）。

即使 $F$ 不可微，取 $\eta = 1/L$ 的近端梯度下降也达到与光滑梯度下降相同的 $O(1/k)$ 速率：$F(\mathbf{x}_k) - F^\star \le L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$（:citet:`Beck.Teboulle.2009`，定理 3.1）。此外，若 $s$ 二次连续可微并且 $\mu$-强凸（$\mu\mathbf{I} \preceq \nabla^2 s$），我们的 PGD 收缩证明可以逐字搬过来，因为它只需要 $\mathbf{x}^\star$ 是不动点，并且 $\mathrm{prox}_{\eta\psi}$ 像 $\Pi_C$ 一样非扩张（练习 :exref:`ex_mdl-convexity-accelerated-proximal-gradient` 证明这一点）。

对套索，近端步是阈值为 $\eta\lambda$ 的软阈值，它把每一个离零不超过 $\eta\lambda$ 的坐标直接吸到零。该阈值恰好匹配次梯度下降当时在颤动的幅度，因此 ISTA 应当把零坐标干净地按在零上。让我们核对。

```{.python .input #convexity-prox-ista}
w = np.zeros(8)
for k in range(50):                                # ISTA: gradient step, then prox
    w = soft(w - eta * A.T @ (A @ w - b), eta * lam)
print(f'exact zeros: {int((w == 0).sum())} of 8;  support recovered: '
      f'{np.array_equal(w != 0, w_planted != 0)};  '
      f'max deviation on the support: {np.abs(w - w_planted)[~null].max():.3f}')
```

在同样的五十次迭代之后——每步代价与次梯度下降相同——ISTA 恢复精确的支撑，把全部五个零坐标设为零，并让三个起作用的坐标保持非零。那三个分量落在植入值大约 $0.05$ 之内；它们不能再近多少，因为 $\ell_1$ 惩罚即使对真正的套索解也朝零收缩大约 $\lambda/\|\mathbf{a}_j\|^2 \approx 0.03$。

### 坐标下降（Coordinate Descent）
:label:`subsec_mdl-coordinate-descent`

第一次阅读时可以跳过这一小节：坐标下降（coordinate descent）是套索的标准求解器，尽管神经网络并不是这样训练的。

在套索上，固定其余全部坐标、沿单独一个坐标 $w_j$ 极小化，就化为我们刚刚解过的精确一维问题。设 $\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$ 是不算坐标 $j$ 而算出的残差。第 $j$ 个子问题 $\tfrac12\|\mathbf{a}_j w_j - \mathbf{r}_{-j}\|^2 + \lambda|w_j|$，在相差一个加性常数的意义下等于 $\|\mathbf{a}_j\|^2\left(\tfrac12(w_j - c_j/\|\mathbf{a}_j\|^2)^2 + (\lambda/\|\mathbf{a}_j\|^2)|w_j|\right)$，其中 $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$。阈值为 $\lambda/\|\mathbf{a}_j\|^2$ 的软阈值以闭式求解它：

$$
w_j \leftarrow \frac{\mathrm{sign}(c_j)\,\max(|c_j| - \lambda,\, 0)}{\|\mathbf{a}_j\|^2},
\qquad c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}.
$$
:eqlabel:`eq_mdl-opt-lasso-coordinate`

每当一个特征（feature）与当前残差的相关 $c_j$ 的幅度至多为 $\lambda$，它的权重立刻被设为零。用这一更新循环走过各个坐标，就是广泛使用的 `glmnet` 软件包背后的算法 :cite:`Friedman.Hastie.Tibshirani.2010`。在每一次坐标改变之后增量地更新残差，对全部 $d$ 个坐标的一次完整扫过，代价与一次梯度求值相同。

同一原则适用于任何带逐坐标光滑性常数 $L_j$ 的可微目标 $f$，

$$
f(\mathbf x+t\mathbf e_j)
\le f(\mathbf x)+t\,\partial_jf(\mathbf x)+\tfrac12L_jt^2,
$$
:eqlabel:`eq_mdl-coordinate-smoothness`

其中在 $t$ 上极小化二次上界，产生**坐标下降**更新

$$
x_j\leftarrow x_j-\frac{1}{L_j}\partial_jf(\mathbf x).
$$
:eqlabel:`eq_mdl-coordinate-step`

因为 $L_j$ 度量沿单独一根轴的曲率，它可以比全局光滑性常数 $L$ 小得多，从而允许更大的步：在我们的套索问题里，$L_j = \|\mathbf{a}_j\|^2 \approx 100$，相比之下 $L \in [130, 190]$。对正定（positive definite）二次型 $f(\mathbf x)=\tfrac12\mathbf x^\top\mathbf{A}\mathbf x-\mathbf b^\top\mathbf x$，上界以 $L_j = A_{jj}$ 精确成立，并且更新

$$
x_j\leftarrow x_j-\frac{(\mathbf{A}\mathbf x-\mathbf b)_j}{A_{jj}}
$$
:eqlabel:`eq_mdl-quadratic-coordinate`

沿坐标 $j$ 精确极小化 $f$。循环扫过全部坐标，就恢复求解 $\mathbf{A}\mathbf x = \mathbf b$ 的经典 Gauss–Seidel 迭代。

一次坐标扫过，比代价相同的一步 ISTA 快多少？让我们数一数，在我们的套索问题上，每一种方法要把目标间隙 $F(\mathbf{w}) - F^\star$ 压到 $10^{-8}$ 以下，各需多少次对数据的扫过。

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

在对数图上，两种方法都画出直线——线性收敛（linear convergence）——但坐标下降下降得陡得多，通常在四到六次扫过内达到间隙 $10^{-8}$，而 ISTA 需要十二到二十五步。本节我们证明过的任何东西，都不预言这一精确的加速。坐标下降最锐的速率是对随机选取的坐标证明的 :cite:`Nesterov.2012`；像我们这样的循环扫过也以有保证的速率收敛，但常数更弱 :cite:`Beck.Tetruashvili.2013`。

坐标下降确实有一条重要限制。若非光滑折点不能在坐标之间分离，坐标下降可能卡在远离最优的地方：对 $f(x, y) = \max(|x|, |y|)$ 在 $(1, 1)$ 处，单独沿 $x$ 或单独沿 $y$ 移动都不能降低 $f$，尽管全局极小值 $0$ 坐在原点。坐标下降在套索上成功，正是因为它的非光滑惩罚 $\lambda\sum_j |w_j|$ 在坐标之间可分离 :cite:`Tseng.2001`。对稀疏线性模型与分块交替极小化，它仍然是首选方法。然而对训练稠密（dense）神经网络，它不起作用，因为现代加速器是为并行矩阵乘法而工程化的，而不是为顺序的标量更新。

注意贯穿本节我们所做的一切的一个模式：每一次我们想要一个乘子，都先求解 $\mathbf{x}$。在 :numref:`sec_mdl-lagrangian-duality` 里，我们把问题反过来，问如何*直接*求解乘子——以及乘子的任何选取如何提供一份证书，证明没有任何可行点能胜过某个给定的下界。我们的裁剪例子，带 $\lambda^\star = 4$ 与 $p^\star = 8$，将是它的开篇情形。

## 小结

在约束最优处，梯度不必为零；取而代之的是，没有任何可行方向能降低目标。对满足 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ 的单个等式约束，这意味着 $\nabla f + \nu\nabla h = \mathbf{0}$，其中拉格朗日乘子 $\nu$ 度量解把约束压得有多紧。加入不等式约束，就得到四条 KKT 条件，其中对偶可行性（$\lambda_i \ge 0$）强制单向的墙，互补松弛（$\lambda_i g_i = 0$）把每一个不起作用约束的乘子置零。对凸问题，每一个 KKT 点都是全局极小值，并且在某个约束规范（例如 LICQ 或 Slater 条件）下，每一个极小值都是 KKT 点。

要迭代地计算约束解，投影梯度下降在每一步梯度之后接一次欧氏投影 $\Pi_C$。因为到闭凸集上的投影唯一、由钝角不等式刻画、并且非扩张，投影梯度下降保持无约束梯度下降的收敛速率。到球、半空间与概率单纯形上的投影，各自化为求解单独一个标量乘子。最后，近端算子把投影从集合推广到非光滑函数：软阈值是 $\lambda|\cdot|$ 的近端算子，ISTA 与坐标下降都用它来求解套索，得到次梯度下降达不到的精确零。

## 练习

1. **退化约束。** 拉格朗日条件 :eqref:`eq_mdl-opt-lagrange-condition` 与 KKT 条件 :eqref:`eq_mdl-opt-kkt` 只在某个约束规范下才在极小值处成立。下列每一个问题都违反其中一条。
    1. 在 $\mathbb{R}^3$ 上、约束 $h_1(\mathbf{x}) = x_3 = 0$ 与 $h_2(\mathbf{x}) = x_3 - x_1^2 = 0$ 下，极小化 $f(\mathbf{x}) = x_1 + x_2^2$。证明可行集是一条直线，找出极小化点，并证明两个约束梯度处处非零。证明没有任何乘子 $\nu_1, \nu_2$ 在极小化点处满足 $\nabla f + \nu_1 \nabla h_1 + \nu_2 \nabla h_2 = \mathbf{0}$。用另外两个使乘子存在的等式约束描述同一条直线。约束规范是可行集的性质，还是描述它的那些函数的性质？
    1. 在 $\mathbb{R}$ 上、约束 $x^2 \le 0$ 下，极小化 $f(x) = x$。找出 $p^\star$，并证明没有任何 $\lambda \ge 0$ 在极小化点处满足 KKT 驻点条件。LICQ 与 Slater 条件中哪一条失效？分别解释原因。
    1. 在 $\mathbb{R}$ 上、把约束 $-x \le 0$ 写两次，即 $g_1(x) = g_2(x) = -x$，极小化 $f(x) = x$。证明 LICQ 失效而 Slater 条件成立。找出在极小化点处满足 KKT 条件的全部数对 $(\lambda_1^\star, \lambda_2^\star)$。在放松约束 $-x \le u_1$ 与 $-x \le u_2$ 下，计算最优值 $p^\star(u_1, u_2)$，并验证每一个 KKT 数对对一切 $\mathbf{u}$ 满足 $p^\star(\mathbf{u}) \ge p^\star(\mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u}$。$p^\star$ 在 $\mathbf{0}$ 处可微吗？什么取代了关系 $\boldsymbol{\lambda}^\star = -\nabla p^\star(\mathbf{0})$？
   :exlabel:`ex_mdl-constrained-degenerate-constraints`

1. **投影不动点。** 对闭凸集 $C$，投影梯度下降 :eqref:`eq_mdl-opt-pgd` 的不动点就是约束驻点，无论步长 $\eta > 0$ 取何值。
    1. 设 $C = \{\mathbf{x} : \mathbf{x} \ge 0\}$。证明 $\mathbf{x}^\star$ 是不动点，当且仅当对每一个坐标 $i$，要么 $\partial f / \partial x_i (\mathbf{x}^\star) = 0$ 且 $x_i^\star \ge 0$，要么 $\partial f / \partial x_i (\mathbf{x}^\star) > 0$ 且 $x_i^\star = 0$。证明这些条件就是约束 $-x_i \le 0$ 的 KKT 条件，并用 $\nabla f(\mathbf{x}^\star)$ 表示乘子。
    1. 梯度裁剪更新 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\Pi_{B_c}(\nabla f(\mathbf{x}_k))$，其中 $B_c = \{\mathbf{z} : \|\mathbf{z}\| \le c\}$。找出这一更新的不动点，并把它们与投影梯度下降到参数球 $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ 上的不动点作比较。两种更新中哪一种求解一个约束问题？
    1. 二元权重把一个参数限制在非凸集 $C = \{-1, 1\}$ 上，投影到 $C$ 上就是舍入到较近的元素（平局时取 $1$）。设 $f(x) = \tfrac12 (x - a)^2$，其中 $0 < a < 1$。对哪些步长，$x = 1$ 是 :eqref:`eq_mdl-opt-pgd` 的不动点？对哪些步长，$x = -1$ 是？当 $\eta$ 超过这两个范围时，迭代点做什么？哪一点在 $C$ 上极小化 $f$？两点中是否有一点对一切 $x \in C$ 满足 $f'(x^\star)(x - x^\star) \ge 0$？对这个集合，不动点论证的哪一步失效？
    1. 在半空间上运行 PGD 单元，把 $\eta = 0.0015$ 换成 $\eta = 2.2/1000$。投影是非扩张的；为什么这次运行仍然发散？收缩命题里哪一个因子超过 $1$？
   :exlabel:`ex_mdl-constrained-projected-fixed-points`

1. [code] **Sparsemax 与 $\ell_1$ 球。** 函数 `project_simplex` 计算单纯形投影 :eqref:`eq_mdl-opt-simplex`，也就是 sparsemax；它的第一个输出是投影后的向量。
    1. 证明给每一个得分加上同一个常数，投影不变。把得分除以温度 $T > 0$，并设 $u_1 > u_2$ 是 $\mathbf{y}$ 的两个最大分量。证明 $\mathbf{y} / T$ 的投影恰好是独热（one-hot），当且仅当 $T \le u_1 - u_2$，并求出 $T \to \infty$ 时的极限。对十个标准正态得分，把 $\mathbf{y} / T$ 的投影的非零分量个数对 $T$ 作图。
    1. 设 $S$ 是 $\mathbf{x}^\star$ 的支撑，并假设没有任何 $y_i$ 等于阈值 $\tau$。从 :eqref:`eq_mdl-opt-simplex` 导出雅可比矩阵（Jacobian） $\partial \mathbf{x}^\star / \partial \mathbf{y}$ :cite:`Martins.Astudillo.2016`，并用中心有限差分核对它。对长度为 $n$ 的输入，穿过 sparsemax 的反向传播（backward pass）需要多少次算术运算？
    1. 证明到 $\ell_1$ 球 $\{\mathbf{x} : \|\mathbf{x}\|_1 \le z\}$ 上的投影保持 $\mathbf{y}$ 的符号，并且当 $\|\mathbf{y}\|_1 > z$ 时等于 $\mathrm{sign}(\mathbf{y}) \odot z\,\Pi_\Delta(|\mathbf{y}| / z)$ :cite:`Duchi.Shalev-Shwartz.Singer.ea.2008`。用 `project_simplex` 实现它。用变分不等式 $(\mathbf{y} - \hat{\mathbf{x}})^\top(\mathbf{x} - \hat{\mathbf{x}}) \le 0$ 认证结果，在 $2n$ 个点 $\pm z\,\mathbf{e}_i$ 处检查。为什么这些点就够了？

1. **球面上的二阶条件。** ● 拉格朗日条件是一阶条件，不能把极小值与鞍点区分开。二阶检验必须计入约束的曲率。
    1. 设 $f$ 与 $h$ 二次连续可微，并设 $\mathbf{x}^\star$ 以乘子 $\nu^\star$ 满足 :eqref:`eq_mdl-opt-lagrange-condition`。对 $\{h = 0\}$ 上每一条满足 $\mathbf{x}(0) = \mathbf{x}^\star$ 与 $\dot{\mathbf{x}}(0) = \mathbf{v}$ 的曲线 $\mathbf{x}(t)$，证明

       $$\left.\frac{d^2}{dt^2} f(\mathbf{x}(t))\right|_{t=0} = \mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}(\mathbf{x}^\star, \nu^\star)\, \mathbf{v},$$

       其中拉格朗日函数是 :eqref:`eq_mdl-opt-lagrangian-eq`。由此得出，在局部极小值处，对每一个切方向 $\mathbf{v}$ 有 $\mathbf{v}^\top \nabla^2_{\mathbf{x}} \mathcal{L}\, \mathbf{v} \ge 0$。为什么单用 $f$ 的海森矩阵做这一检验是错的矩阵？反过来，切空间上的正定性（positive definiteness）蕴含严格局部极小值（:citet:`Nocedal.Wright.2006`，第 12 章）。
    1. 设 $\mathbf{A}$ 对称，具有互异特征值 $a_1 < a_2 < \cdots < a_n$ 与单位特征向量（eigenvector） $\mathbf{q}_1, \ldots, \mathbf{q}_n$，并在 $\mathbf{x}^\top \mathbf{x} = 1$ 的约束下极小化 $f(\mathbf{x}) = \mathbf{x}^\top \mathbf{A} \mathbf{x}$。证明拉格朗日点是 $\pm \mathbf{q}_i$，且 $\nu^\star = -a_i$，并求出 $\nabla^2_{\mathbf{x}} \mathcal{L}$ 在 $\mathbf{q}_i$ 处切空间上的特征值。哪些拉格朗日点是局部极小值，哪些是局部极大值，哪些是鞍点？$\mathbf{q}_i$ 有多少个独立的下降方向？
    1. 到球面上的投影梯度下降，$\mathbf{x} \leftarrow (\mathbf{x} - \eta \nabla f(\mathbf{x})) / \|\mathbf{x} - \eta \nabla f(\mathbf{x})\|$，投影到一个非凸集上。证明对这个 $f$，它就是 $\mathbf{I} - 2\eta \mathbf{A}$ 的幂迭代（power iteration）。假设 $a_1 + a_n > 0$。从随机起点出发，迭代点 $\mathbf{x}_k$ 与值 $f(\mathbf{x}_k)$ 做什么？答案如何依赖于 $\eta > 0$？

1. **分块软阈值（组套索）。** 整个向量上的惩罚 $\lambda\|\mathbf{w}\|_2$ 只在 $\mathbf{w} = \mathbf{0}$ 处有折点。它的次梯度在 $\mathbf{w} \neq \mathbf{0}$ 时是 $\mathbf{w}/\|\mathbf{w}\|$，在 $\mathbf{0}$ 处是单位球里的每一个向量（再乘以 $\lambda$）。
    1. 证明 $\mathrm{prox}_{\lambda\|\cdot\|_2}(\mathbf{z}) = \max\left(0,\; 1 - \lambda/\|\mathbf{z}\|\right)\mathbf{z}$。
    1. 把零模式与逐坐标软阈值 :eqref:`eq_mdl-opt-soft-threshold` 的零模式作比较。分块近端何时返回精确的 $\mathbf{0}$，它能否把一块里的单独一个坐标置零？
    1. 惩罚 $\lambda\sum_u\|\mathbf{w}_u\|_2$，对网络隐藏单元（hidden unit） $u$ 的出边权重向量 $\mathbf{w}_u$ 求和，会对网络做什么？
    1. [code] 对 $\mathbf{z} = (0.3, 0.4)$ 与 $\mathbf{z} = (3, 4)$、$\lambda = 1$，在二维网格上用穷举极小化核对 (a)。答案是 $\mathbf{0}$ 与 $(2.4, 3.2)$；$(2.4, 3.2)$ 在本节何处出现过？
   :exlabel:`ex_mdl-constrained-group-lasso-prox`

1. **Moreau 分解。** ● $\psi$ 的*凸共轭*（convex conjugate）是 $\psi^*(\mathbf{y}) = \sup_{\mathbf{x}}\left(\mathbf{y}^\top\mathbf{x} - \psi(\mathbf{x})\right)$。对真闭凸的 $\psi$，两条事实把它与近端算子 :eqref:`eq_mdl-opt-prox` 连起来：$\mathbf{x} = \mathrm{prox}_\psi(\mathbf{z})$ 恰好当 $\mathbf{z} - \mathbf{x} \in \partial \psi(\mathbf{x})$（次梯度的集合），并且 $\mathbf{y} \in \partial \psi(\mathbf{x})$ 恰好当 $\mathbf{x} \in \partial \psi^*(\mathbf{y})$ :cite:`Parikh.Boyd.2014`。
    1. 导出 Moreau 分解 $\mathbf{z} = \mathrm{prox}_\psi(\mathbf{z}) + \mathrm{prox}_{\psi^*}(\mathbf{z})$。
    1. $\psi = \lambda\|\cdot\|_1$ 的共轭是盒子 $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$ 的示性函数。证明该分解把软阈值 :eqref:`eq_mdl-opt-soft-threshold` 写成 $\mathbf{z}$ 减去 $\mathbf{z}$ 的一份裁剪副本。
    1. $\psi = \lambda\|\cdot\|_2$ 的共轭是半径为 $\lambda$ 的 $\ell_2$ 球的示性函数，它的近端是到该球上的投影，也就是梯度裁剪的按范数裁剪映射。用该分解，从裁剪公式恢复组套索练习里的分块软阈值公式。对 $\mathbf{z} = (3, 4)$ 与 $\lambda = 1$，本节哪两个向量加起来等于 $\mathbf{z}$？
   :exlabel:`ex_mdl-convexity-moreau-decomposition`

1. [code] **加速近端梯度。** ● 快速迭代收缩阈值算法（fast iterative shrinkage-thresholding algorithm, FISTA） :cite:`Beck.Teboulle.2009` 给 $F = s + \psi$ 的 ISTA 更新 :eqref:`eq_mdl-opt-ista` 加上动量（momentum）。取 $\mathbf{v}_1 = \mathbf{x}_0$ 与 $t_1 = 1$，它对 $k \ge 1$ 迭代

   $$\begin{aligned}\mathbf{x}_k &= \mathrm{prox}_{\eta \psi}\bigl(\mathbf{v}_k - \eta \nabla s(\mathbf{v}_k)\bigr), \\ t_{k+1} &= \tfrac12\Bigl(1 + \sqrt{1 + 4t_k^2}\Bigr), \\ \mathbf{v}_{k+1} &= \mathbf{x}_k + \frac{t_k - 1}{t_{k+1}}\,(\mathbf{x}_k - \mathbf{x}_{k-1}).\end{aligned}$$

   取 $\eta = 1/L$，它的目标间隙满足 $F(\mathbf{x}_k) - F^\star \le 2L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(k+1)^2$，而 ISTA 是 $O(1/k)$。
    1. 通过把刻画 $\mathrm{prox}_{\eta\psi}(\mathbf{u})$ 与 $\mathrm{prox}_{\eta\psi}(\mathbf{v})$ 的两个次梯度不等式相加，像投影的证明那样，证明近端是非扩张的，$\|\mathrm{prox}_{\eta\psi}(\mathbf{u}) - \mathrm{prox}_{\eta\psi}(\mathbf{v})\| \le \|\mathbf{u} - \mathbf{v}\|$。
    1. 在同一个套索上，把 FISTA 加到 ISTA 单元里，并在对数轴上画出两种方法在 100 步里的 $F(\mathbf{x}_k) - F^\star$，其中 $F^\star$ 取自 $10^4$ 步 ISTA。10 步之后哪一种方法领先，30 步之后呢？用 PGD 收缩命题与 (a) 解释 ISTA 的直线。
    1. $F(\mathbf{x}_k)$ 沿 FISTA 迭代点是否单调？
    1. 把 $\mathbf{A}$ 换成 $30 \times 100$ 的高斯矩阵，植入同样三个非零系数，并把两种方法都运行 1000 步。现在 FISTA 在 $k$ 的哪一段范围领先？尽管 $\mathbf{A}^\top\mathbf{A}$ 奇异（singular），为什么 ISTA 仍然以快速的线性阶段结束？
   :exlabel:`ex_mdl-convexity-accelerated-proximal-gradient`

[讨论](https://d2l.discourse.group/t/36831)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35.6]{.kicker}

约束优化（Constrained Optimization）<br>**拉格朗日乘子 · KKT 条件 · 欧氏与单纯形投影 · 近端算子与 ISTA · 坐标下降**
:::
:::

::: {.slide title="当最优处梯度不为零（When the Optimum Has a Nonzero Gradient）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
把 $\mathbf{y} = (3, 4)$ 投影到单位圆盘 $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - 1) \le 0$ 上，就是极小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$：

$$\nabla f(\mathbf{x}^\star) + 4\,\nabla g(\mathbf{x}^\star) = (-2.4, -3.2) + 4(0.6, 0.8) = \mathbf{0}$$

- **在 $\mathbf{x}^\star = (0.6, 0.8)$ 处梯度不为零：** $\nabla f(\mathbf{x}^\star) = (-2.4, -3.2) \neq \mathbf{0}$。
- **力的平衡：** 没有任何可行移动能降低 $f$，因为向外的边界法向 $\nabla g(\mathbf{x}^\star)$ 以乘子 $\lambda^\star = 4$ 往回推。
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
考虑在等式曲面 $h(\mathbf{x}) = 0$（例如单位圆 $h(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) = 0$）上极小化可微目标 $f(\mathbf{x})$：

- **穿过的水平集不可能最优：** 若 $f$ 的水平集穿过 $\{h = 0\}$，则 $\nabla f$ 有一个切于曲面的非零分量，给出一个可行的下降方向。
- **相切条件：** 在任何满足 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ 的局部极值点 $\mathbf{x}^\star$ 处，$f$ 的水平集与 $\{h = 0\}$ 相切，因此它们的法向量平行：
  $$\nabla f(\mathbf{x}^\star) + \nu^\star\,\nabla h(\mathbf{x}^\star) = \mathbf{0}$$
:::

::: {.col .fig}
@fig:mdl-opt-lagrange-tangency
:::
:::
:::

::: {.slide title="圆周上的拉格朗日函数与驻点条件（The Lagrangian and Stationarity on the Circle）"}
[拉格朗日乘子]{.kicker}

我们把两项要求——法向平行与可行性 $h(\mathbf{x}) = 0$——打包进 $(\mathbf{x}, \nu)$ 的单个函数，即**拉格朗日函数**：

$$\mathcal{L}(\mathbf{x}, \nu) = f(\mathbf{x}) + \nu\,h(\mathbf{x}) \implies \nabla_{\mathbf{x}}\mathcal{L} = \nabla f(\mathbf{x}) + \nu\,\nabla h(\mathbf{x}) = \mathbf{0}, \qquad \frac{\partial\mathcal{L}}{\partial\nu} = h(\mathbf{x}) = 0$$

- **求解单位圆问题（$\mathbf{y} = (3, 4)$）：**
  1. 驻点条件 $\nabla_{\mathbf{x}}\mathcal{L} = (\mathbf{x} - \mathbf{y}) + \nu\mathbf{x} = \mathbf{0}$ 把 $\mathbf{x} = \frac{\mathbf{y}}{1 + \nu}$ 放在过 $\mathbf{y}$ 的射线上。
  2. 可行性 $\|\mathbf{x}\|_2 = 1$ 要求 $|1 + \nu| = \|\mathbf{y}\|_2 = 5$，得到两个解：
     - **$\nu^\star = +4$：** $\mathbf{x}^\star = (0.6, 0.8)$，到 $\mathbf{y}$ 的距离为 $4$（$f = 8$，**全局极小值**）。
     - **$\nu = -6$：** $\mathbf{x} = (-0.6, -0.8)$，到 $\mathbf{y}$ 的距离为 $6$（$f = 18$，**全局极大值**）。
- **为什么 $\nabla h(\mathbf{x}^\star) \neq \mathbf{0}$ 要紧：** 在约束 $h(x_1, x_2) = x_1^2 + x_2^2 = 0$ 下 $\min x_1$，唯一的可行点 $\mathbf{0}$ 有 $\nabla f(\mathbf{0}) = (1, 0)$，但 $\nabla h(\mathbf{0}) = \mathbf{0}$，因此不存在乘子 $\nu$。
:::

::: {.slide title="超平面上最近的点与影子价格（Closest Point on a Hyperplane and Shadow Prices）"}
[拉格朗日乘子]{.kicker}

::: {.cols .vc}
::: {.col}
在超平面 $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = 0$ 上极小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|_2^2$，给出 $\mathbf{x} = -\nu\mathbf{a}$ 以及：

$$\nu^\star = -\frac{b}{\|\mathbf{a}\|^2}, \qquad \mathbf{x}^\star = \frac{b}{\|\mathbf{a}\|^2}\,\mathbf{a}, \qquad p^\star(b) = \frac{b^2}{2\|\mathbf{a}\|^2}$$

- **影子价格（shadow price）：** 对阈值 $b$ 求 $p^\star(b)$ 的导数，揭示 $\frac{\partial p^\star(b)}{\partial b} = -\nu^\star$。
:::

::: {.col .fig}
@fig:ch35-opt-hyperplane-shadow-price
:::
:::
:::

::: {.slide title="不等式约束：起作用的墙与不起作用的墙（Inequality Constraints: Active vs. Inactive Walls）"}
[不等式约束]{.kicker}

::: {.cols .vc}
::: {.col}
在实心球 $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - r^2) \le 0$ 上极小化 $\tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$，分成两种情形：

$$\mathbf{x}^\star = \frac{\mathbf{y}}{\max\big(1,\, \|\mathbf{y}\|/r\big)}, \qquad \lambda^\star = \max\!\left(0,\, \frac{\|\mathbf{y}\|}{r} - 1\right)$$

- **不起作用（$g(\mathbf{x}^\star) < 0$，$\|\mathbf{y}\| < r$）：** $\mathbf{x}^\star = \mathbf{y}$ 落在球内，并且 $\lambda^\star = 0$。
- **起作用（$g(\mathbf{x}^\star) = 0$，$\|\mathbf{y}\| \ge r$）：** $\mathbf{x}^\star = r\mathbf{y}/\|\mathbf{y}\|$ 坐在边界球面上，并且 $\lambda^\star \ge 0$。
:::

::: {.col .fig}
@fig:ch35-opt-active-vs-inactive-ball
:::
:::
:::

::: {.slide title="核对梯度裁剪中的力平衡（Verifying Force Balance in Gradient Clipping）"}
[不等式约束]{.kicker}

对 $\mathbf{y} = (3, 4)$ 与半径 $r = 1$，起作用约束公式给出 $\lambda^\star = 5/1 - 1 = 4$ 与 $\mathbf{x}^\star = (0.6, 0.8)$：

@!mdl-constrained-optimization-duality-active-and-inactive-constraints

::: {.d2l-note .rule}
**为什么不等式乘子必须非负（$\lambda^\star \ge 0$）：** 因为 $\nabla g(\mathbf{x}^\star)$ 从可行集 $\{g \le 0\}$ *向外*指，驻点条件 $-\nabla f(\mathbf{x}^\star) = \lambda^\star \nabla g(\mathbf{x}^\star)$ 且 $\lambda^\star \ge 0$ 保证下坡方向 $-\nabla f$ 向外拉进墙里。若 $\lambda^\star < 0$，$-\nabla f$ 会*向内*指，因此走进内部会降低 $f$。
:::
:::

::: {.slide title="四条 Karush–Kuhn–Tucker（KKT）条件（The Four Karush–Kuhn–Tucker (KKT) Conditions）"}
[KKT 条件]{.kicker}

::: {.cols .vc}
::: {.col}
对在 $g_i(\mathbf{x}) \le 0$ 与 $h_j(\mathbf{x}) = 0$ 约束下的 $\min_{\mathbf{x}} f(\mathbf{x})$，构造 $\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})$：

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
由互补松弛，不起作用的约束（$g_i(\mathbf{x}^\star) < 0$）有 $\lambda_i^\star = 0$，并从驻点和里掉出去。设 $\mathcal{A}(\mathbf{x}^\star) = \{i : g_i(\mathbf{x}^\star) = 0\}$ 表示起作用集（active set），且 $\lambda_i^\star \ge 0$：

$$-\nabla f(\mathbf{x}^\star) = \sum_{i \in \mathcal{A}(\mathbf{x}^\star)} \lambda_i^\star\,\nabla g_i(\mathbf{x}^\star)$$

- **法锥：** 在最优处，最速下降（steepest descent）方向 $-\nabla f(\mathbf{x}^\star)$ 必须落在起作用墙的外法向 $\nabla g_i(\mathbf{x}^\star)$ 所张成的凸锥之内。
- **非凸告诫：** 在 $\min_{x \in [-1, 1]} -x^2$ 上，内点 $x = 0$ 以 $\lambda_1 = \lambda_2 = 0$ 满足全部四条 KKT 条件，然而 $x = 0$ 是全局*极大值*。
:::

::: {.col .fig}
@fig:mdl-opt-kkt-active-set
:::
:::
:::

::: {.slide title="约束规范：LICQ 与 Slater 规则（Constraint Qualifications: LICQ and Slater's Rule）"}
[KKT 的必要性与充分性]{.kicker}

两条正则性条件保证每一个局部极小值都是 KKT 点（防止约束梯度坍缩的退化边界尖点）：

- **1. 线性无关约束规范（LICQ——一般光滑问题）：**
  在 $\mathbf{x}^\star$ 处全部起作用不等式与全部等式的梯度，
  $$\big\{\nabla g_i(\mathbf{x}^\star) : i \in \mathcal{A}(\mathbf{x}^\star)\big\} \cup \big\{\nabla h_j(\mathbf{x}^\star) : j = 1, \ldots, p\big\},$$
  线性无关。
- **2. Slater 条件（凸问题——$f, g_i$ 凸，$h_j$ 仿射）：**
  存在单独一个严格可行点 $\bar{\mathbf{x}}$ 满足：
  $$g_i(\bar{\mathbf{x}}) < 0 \;\text{ (for all non-affine } g_i\text{)}, \qquad g_i(\bar{\mathbf{x}}) \le 0 \;\text{ (for affine } g_i\text{)}, \qquad h_j(\bar{\mathbf{x}}) = 0 \;\forall\,j$$
  检验 Slater 条件只需要找到一个内点（例如对任何半径 $r > 0$ 的范数球，$\bar{\mathbf{x}} = \mathbf{0}$），而不必事先知道 $\mathbf{x}^\star$。
:::

::: {.slide title="证明凸性下 KKT 的充分性（Proving KKT Sufficiency Under Convexity）"}
[KKT 的必要性与充分性]{.kicker}

对凸问题（$f$ 与 $g_i$ 凸且可微，$h_j$ 仿射），KKT 条件对全局最优性**始终充分**——完全不需要约束规范：

- **命题：** 若 $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 在凸问题上满足 KKT 条件，则对每一个可行的 $\mathbf{x}$ 有 $f(\mathbf{x}^\star) \le f(\mathbf{x})$。
- **三行证明：**
  1. 固定 KKT 乘子，考虑 $\varphi(\mathbf{x}) = \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) = f(\mathbf{x}) + \sum_i \lambda_i^\star g_i(\mathbf{x}) + \sum_j \nu_j^\star h_j(\mathbf{x})$。因为 $\lambda_i^\star \ge 0$，$\varphi(\mathbf{x})$ 是凸函数的非负加权和再加上仿射函数，所以 $\varphi$ 在 $\mathbb{R}^n$ 上凸。
  2. 由 KKT 驻点条件，$\nabla\varphi(\mathbf{x}^\star) = \mathbf{0}$，因此 $\mathbf{x}^\star$ 是 $\varphi$ 的无约束全局极小化点：对一切 $\mathbf{x} \in \mathbb{R}^n$ 有 $\varphi(\mathbf{x}) \ge \varphi(\mathbf{x}^\star)$。
  3. 对任何可行的 $\mathbf{x}$（$g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$），互补松弛（$\lambda_i^\star g_i(\mathbf{x}^\star) = 0$）给出：
     $$f(\mathbf{x}) \ge f(\mathbf{x}) + \sum_{i=1}^m \lambda_i^\star g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j^\star h_j(\mathbf{x}) = \varphi(\mathbf{x}) \ge \varphi(\mathbf{x}^\star) = f(\mathbf{x}^\star)$$
:::

::: {.slide title="到闭凸集上的欧氏投影（Euclidean Projection onto a Closed Convex Set）"}
[投影]{.kicker}

对任何非空闭凸集 $C \subseteq \mathbb{R}^n$，**欧氏投影** $\Pi_C(\mathbf{y})$ 把 $\mathbf{y} \in \mathbb{R}^n$ 映到 $C$ 中唯一的最近点：

$$\Pi_C(\mathbf{y}) = \mathop{\mathrm{argmin}}_{\mathbf{x} \in C}\;\tfrac12\|\mathbf{x} - \mathbf{y}\|_2^2$$

- **存在性与唯一性：** 把 $C$ 与 $\mathbf{y}$ 周围的一个闭球相交，得到一个紧集（由连续性保证存在性），而 $\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$ 的 $1$-强凸性保证唯一性。
- **初等投影的闭式词典：**
  - *欧氏球 $\{ \|\mathbf{x}\|_2 \le r \}$：* $\Pi_C(\mathbf{y}) = \frac{\mathbf{y}}{\max(1,\, \|\mathbf{y}\|_2 / r)}$。
  - *轴对齐盒子 $[a_i, b_i]$：* $\Pi_C(\mathbf{y})_i = \min\big(b_i, \max(a_i, y_i)\big)$（逐坐标裁剪）。
  - *半空间 $\{ \mathbf{a}^\top\mathbf{x} \ge b \}$：* $\Pi_C(\mathbf{y}) = \mathbf{y} + \frac{\max(0,\, b - \mathbf{a}^\top\mathbf{y})}{\|\mathbf{a}\|_2^2}\,\mathbf{a}$。
:::

::: {.slide title="钝角变分不等式（The Obtuse-Angle Variational Inequality）"}
[投影]{.kicker}

::: {.cols .vc}
::: {.col}
点 $\hat{\mathbf{x}} \in C$ 是投影 $\Pi_C(\mathbf{y})$，当且仅当残差向量 $\mathbf{y} - \hat{\mathbf{x}}$ 与进入 $C$ 的每一条可行弦 $\mathbf{x} - \hat{\mathbf{x}}$（$\forall\,\mathbf{x} \in C$）夹成钝角（或直角） $\ge 90^\circ$：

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
把两点投影到闭凸集 $C$ 上，从不增大它们之间的欧氏距离：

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
**投影梯度下降（PGD）** 把一步梯度步与到 $C$ 上的欧氏投影交替进行：

$$\mathbf{x}_{k+1} = \Pi_C\big(\mathbf{x}_k - \eta\,\nabla f(\mathbf{x}_k)\big)$$

- **不动点证书：** $\mathbf{x}^\star = \Pi_C(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star))$ 当且仅当对一切 $\mathbf{x} \in C$ 有 $\nabla f(\mathbf{x}^\star)^\top(\mathbf{x} - \mathbf{x}^\star) \ge 0$（没有可行下降方向；当 $f$ 凸时为全局最优）。
:::

::: {.col .fig}
@fig:ch35-opt-pgd-step-cycle
:::
:::
:::

::: {.slide title="为什么 PGD 与无约束梯度下降收缩得一样快（Why PGD Contracts as Fast as Unconstrained GD）"}
[投影梯度下降]{.kicker}

在每一步梯度更新之后加上投影步，会不会拖慢收敛？在 $\mu$-强凸、$L$-光滑的函数上（$\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$），非扩张性保证与无约束梯度下降*完全相同*的最坏情形收缩因子 $\rho = \max(|1 - \eta\mu|, |1 - \eta L|)$：

- **第 1 步：把 $\mathbf{x}^\star$ 写成不动点：** $\mathbf{x}^\star = \Pi_C\big(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star)\big)$。
- **第 2 步：用非扩张性剥掉 $\Pi_C$：**
  $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| = \big\|\Pi_C(\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k)) - \Pi_C(\mathbf{x}^\star - \eta\nabla f(\mathbf{x}^\star))\big\| \le \big\|(\mathbf{x}_k - \mathbf{x}^\star) - \eta\big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\big)\big\|$$
- **第 3 步：应用微积分基本定理：** 取 $\bar{\mathbf{H}} = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t(\mathbf{x}_k - \mathbf{x}^\star))\,dt$（$\mu\mathbf{I} \preceq \bar{\mathbf{H}} \preceq L\mathbf{I}$），
  $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \big\|(\mathbf{I} - \eta\bar{\mathbf{H}})(\mathbf{x}_k - \mathbf{x}^\star)\big\| \le \max\big(|1 - \eta\mu|,\, |1 - \eta L|\big)\,\|\mathbf{x}_k - \mathbf{x}^\star\|$$
:::

::: {.slide title="κ = 1000 山谷上的两阶段 PGD 动力学（Two-Phase PGD Dynamics on the κ = 1000 Valley）"}
[投影梯度下降]{.kicker}

用 PGD、步长 $\eta = 1.5 \times 10^{-3}$、从 $(3, 4)$ 出发，在半空间 $x_1 + x_2 \ge 1$ 上极小化 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$（$\mathbf{x}^\star = (\frac{1000}{1001}, \frac{1}{1001})$，$\lambda^\star = \frac{1000}{1001}$）：

@!mdl-constrained-optimization-duality-projected-gradient-descent

- **为什么是 $738$ 步而不是 $10{,}200$？** 在一次投影后的第一步之后，迭代点以慢速率 $1 - \eta = 0.9985$ 漂过内部，直到第 $732$ 步。一旦它在第 $733$ 步碰到边界直线 $x_1 + x_2 = 1$，沿该直线的受限二次型曲率为 $500.5$，每步以 $1 - 500.5\eta = 0.249$ 收缩。
:::

::: {.slide title="投影到概率单纯形上（Sparsemax）（Projecting onto the Probability Simplex (Sparsemax)）"}
[单纯形投影]{.kicker}

::: {.cols .vc}
::: {.col}
要把得分向量 $\mathbf{y} \in \mathbb{R}^n$ 投影到概率单纯形 $\Delta = \{\mathbf{x} \succeq \mathbf{0} : \mathbf{1}^\top\mathbf{x} = 1\}$ 上，求解 $\min_{\mathbf{x} \in \Delta}\tfrac12\|\mathbf{x} - \mathbf{y}\|^2$：

- **KKT 驻点条件与松弛：** 在 $\sum_i x_i = 1$ 上取乘子 $\tau$，在 $-x_i \le 0$ 上取 $\lambda_i \ge 0$，驻点条件 $x_i - y_i + \tau - \lambda_i = 0$ 与 $\lambda_i x_i = 0$ 坍缩成 $x_i^\star = \max(y_i - \tau,\, 0)$，其中 $\tau$ 由单位和预算唯一确定：
  $$\sum_{i=1}^n \max(y_i - \tau,\, 0) = 1$$
- **精确的 $O(n\log n)$ 排序与阈值：** 排序 $u_1 \ge \cdots \ge u_n$，构造 $\tau_k = \frac{1}{k}\big(\sum_{j=1}^k u_j - 1\big)$，并选取满足 $u_k > \tau_k$ 的最大 $k$。
:::

::: {.col .fig}
@fig:mdl-opt-simplex-threshold
:::
:::
:::

::: {.slide title="用顶点检验认证单纯形投影（Certifying Simplex Projections via Vertex Tests）"}
[单纯形投影]{.kicker}

因为 $x_i(\tau) = \max(y_i - \tau, 0)$ 与 $\lambda_i(\tau) = \max(0, \tau - y_i)$ 对*每一个*标量 $\tau$ 都满足驻点条件、对偶可行性与互补松弛，只检查这三个 KKT 残差可能被错误的 $\tau$ 骗过：

@!constrained-simplex-projection

- 只有单位和预算 $\sum_i x_i = 1$，以及在 $n$ 个单纯形顶点 $\mathbf{e}_i$ 上检验的钝角证书 $\max_{1 \le i \le n}(\mathbf{y} - \mathbf{x}^\star)^\top(\mathbf{e}_i - \mathbf{x}^\star) \le 0$，才能认证 $\mathbf{x}^\star = \Pi_\Delta(\mathbf{y})$。
:::

::: {.slide title="为什么次梯度下降产生不了稀疏性（Why Subgradient Descent Fails to Produce Sparsity）"}
[近端算子]{.kicker}

**套索**极小化 $F(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2 + \lambda\|\mathbf{w}\|_1$（$\mathbf{A} \in \mathbb{R}^{100 \times 8}$，$5$ 个植入的零权重，$\lambda = 3$）。若我们在 $\eta = 1/L$ 下运行次梯度下降 $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\big(\mathbf{A}^\top(\mathbf{A}\mathbf{w}_k - \mathbf{b}) + \lambda\,\mathrm{sign}(\mathbf{w}_k)\big)$，会发生什么？

@!mdl-constrained-optimization-duality-soft-thresholding-and-the-proximal-operator-2

::: {.d2l-note .warn}
**为什么次梯度步会跨零颤动：** 在植入的零坐标上，光滑梯度的幅度 $< \lambda$，因此次梯度踢 $\pm\eta\lambda$ 压过它，几乎每一步都翻转该坐标的符号，留下 $0$ 个精确的零。
:::
:::

::: {.slide title="软阈值与近端算子（Soft-Thresholding and the Proximal Operator）"}
[近端算子]{.kicker}

::: {.cols .vc}
::: {.col}
**近端算子**在非光滑凸惩罚 $\psi(\mathbf{x})$ 与拴到 $\mathbf{z}$ 的二次项之间极小化：

$$\mathrm{prox}_\psi(\mathbf{z}) = \mathop{\mathrm{argmin}}_{\mathbf{x} \in \mathbb{R}^d}\left(\psi(\mathbf{x}) + \tfrac12\|\mathbf{x} - \mathbf{z}\|_2^2\right)$$

- **一维软阈值（$\psi(x) = \lambda|x|$）：** 由 Fermat 法则 $0 \in \lambda\partial|x| + (x - z)$，$\mathrm{prox}_{\lambda|\cdot|}(z) = \mathrm{sign}(z)\max(|z| - \lambda, 0)$，对 $|z| \le \lambda$ 有精确的零**死区**。
:::

::: {.col .fig}
@fig:ch35-opt-soft-thresholding-prox
:::
:::
:::

::: {.slide title="近端梯度下降（ISTA）恢复精确的零（Proximal Gradient Descent (ISTA) Recovers Exact Zeros）"}
[近端算子]{.kicker}

对复合目标 $F(\mathbf{w}) = s(\mathbf{w}) + \psi(\mathbf{w})$，其中 $s$ 凸且 $L$-光滑、$\psi$ 真闭凸，**近端梯度下降**极小化 $s$ 的 $L$-光滑二次上界加上*精确*的惩罚 $\psi$：

$$\mathbf{w}_{k+1} = \mathrm{prox}_{\eta\psi}\big(\mathbf{w}_k - \eta\,\nabla s(\mathbf{w}_k)\big)$$

@!convexity-prox-ista

- 当 $\psi(\mathbf{w}) = \lambda\|\mathbf{w}\|_1$ 时，这一更新就是 **ISTA**（迭代收缩阈值算法）：它的死区 $[-\eta\lambda, \eta\lambda]$ 吸收次梯度下降精确的颤动幅度，干净地恢复全部 $5$ 个植入的零。
:::

::: {.slide title="套索上的循环坐标下降（Cyclic Coordinate Descent on the Lasso）"}
[坐标下降]{.kicker}

::: {.cols .vc}
::: {.col}
因为 $\|\mathbf{w}\|_1 = \sum_{j=1}^d |w_j|$ 在坐标之间分离，沿单独一个权重 $w_j$ 极小化套索（带部分残差 $\mathbf{r}_{-j} = \mathbf{b} - \sum_{i \neq j}\mathbf{a}_i w_i$ 与相关 $c_j = \mathbf{a}_j^\top\mathbf{r}_{-j}$）有精确的闭式：

$$w_j \leftarrow \frac{\mathrm{sign}(c_j)\,\max(|c_j| - \lambda,\, 0)}{\|\mathbf{a}_j\|_2^2}$$

- **为什么坐标扫过胜过 ISTA：** 每一步坐标步使用它自己的单列曲率 $L_j = \|\mathbf{a}_j\|_2^2 \approx 100$，而不是全局特征值上限 $L = \lambda_{\max}(\mathbf{A}^\top\mathbf{A}) \approx 160$，在 $4$–$6$ 次扫过内达到 $10^{-8}$，而 ISTA 需要 $12$–$25$ 次。
:::

::: {.col .fig}
@!mdl-convexity-coordinate-descent
:::
:::
:::

::: {.slide title="概念检查：KKT、单纯形投影与近端（Concept Check: KKT, Simplex Projection, and Prox）"}
[概念检查]{.kicker}

用 KKT 与近端规则算出这三项计算：

1. 我们把 $\mathbf{y}_1 = (1.5, 2.0)$ 与 $\mathbf{y}_2 = (0.3, 0.4)$ 投影到单位圆盘 $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|_2^2 - 1) \le 0$ 上。每一个的最优点 $\mathbf{x}^\star$ 与 KKT 乘子 $\lambda^\star$ 是什么？
2. 把得分向量 $\mathbf{y} = (0.9, 0.5, -0.2)$ 投影到概率单纯形 $\Delta$ 上：哪些坐标存活（$k$），阈值 $\tau$ 是什么，$\Pi_\Delta(\mathbf{y})$ 是什么？
3. 取 $\lambda = 0.7$，在 $z = 0.5$ 与 $z = -2.0$ 处求软阈值算子 $\mathrm{prox}_{\lambda|\cdot|}(z)$。

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** $\|\mathbf{y}_1\|_2 = 2.5 > 1$（起作用）：$\lambda^\star = 2.5 - 1 = \mathbf{1.5}$ 且 $\mathbf{x}^\star = \mathbf{y}_1 / 2.5 = \mathbf{(0.6, 0.8)}$。$\|\mathbf{y}_2\|_2 = 0.5 < 1$（不起作用）：$\lambda^\star = \mathbf{0}$ 且 $\mathbf{x}^\star = \mathbf{(0.3, 0.4)}$。**(2)** 候选阈值 $\tau_k = (\sum_{j \le k} y_j - 1)/k$：$\tau_1 = -0.1 < 0.9$（有效），$\tau_2 = (1.4 - 1)/2 = 0.2 < 0.5$（有效），$\tau_3 = 0.2/3 \approx 0.067 \not< -0.2$（无效）。于是 $k = 2$，$\tau = \mathbf{0.2}$，并且 $\Pi_\Delta(\mathbf{y}) = \mathbf{(0.7, 0.3, 0.0)}$。**(3)** 在 $z = 0.5$ 处，$|0.5| \le 0.7$ 落在死区之内，因此 $\mathrm{prox}_{0.7|\cdot|}(0.5) = \mathbf{0}$。在 $z = -2.0$ 处，$\mathrm{prox}_{0.7|\cdot|}(-2.0) = -(2.0 - 0.7) = \mathbf{-1.3}$。
:::
:::

::: {.slide title="小结：约束优化与算子（Summary: Constrained Optimization and Operators）"}
[要点]{.kicker}

| 问题 / 方法 | 数学条件 / 更新 | 最优性 / 速率保证 | 深度学习与机器学习中的角色 |
| :--- | :--- | :--- | :--- |
| **等式拉格朗日** | $\nabla f(\mathbf{x}^\star) + \sum_j \nu_j^\star \nabla h_j(\mathbf{x}^\star) = \mathbf{0}$，$h_j = 0$ | 在 LICQ 下必要；$\nu_j^\star = -\partial p^\star/\partial b_j$ | 超平面投影、归一化约束 |
| **不等式 KKT** | 驻点条件、原/对偶可行性（$\lambda_i^\star \ge 0$）、$\lambda_i^\star g_i(\mathbf{x}^\star) = 0$ | 对凸问题充分；在 Slater 下必要 | 梯度裁剪、支持向量机、范数预算正则化 |
| **欧氏投影 $\Pi_C$** | $(\mathbf{y} - \Pi_C(\mathbf{y}))^\top(\mathbf{x} - \Pi_C(\mathbf{y})) \le 0\;\forall\mathbf{x}\in C$ | 唯一且非扩张（$\|\Pi_C(\mathbf{x}) - \Pi_C(\mathbf{y})\| \le \|\mathbf{x}-\mathbf{y}\|$） | PGD $\mathbf{x}_{k+1} = \Pi_C(\mathbf{x}_k - \eta\nabla f(\mathbf{x}_k))$ 至少与梯度下降收缩得一样快（相同的 $\rho$） |
| **单纯形投影** | $x_i^\star = \max(y_i - \tau, 0)$ 且 $\sum_i x_i^\star = 1$ | 精确的 $O(n\log n)$ 排序与阈值 | 带精确零分量的 `sparsemax` 注意力权重 |
| **近端梯度（ISTA）** | $\mathbf{w}_{k+1} = \mathrm{prox}_{\eta\psi}(\mathbf{w}_k - \eta\nabla s(\mathbf{w}_k))$ | 凸时 $O(1/k)$，强凸时线性 $(1-\mu/L)^k$ | 软阈值 $\mathrm{prox}_{\lambda\|\cdot\|_1}$ 造出精确的权重稀疏性 |
:::
