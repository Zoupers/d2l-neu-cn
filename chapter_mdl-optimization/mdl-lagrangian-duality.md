# 对偶（Duality）
:label:`sec_mdl-lagrangian-duality`

当一个迭代求解器（iterative solver）停止取得进展并报告收敛（convergence）时，仍留下一个自然的问题：它返回的点真的是最优的吗？对一个无约束（unconstrained）的凸（convex）函数，零梯度（gradient）立刻了结这个问题（:numref:`sec_mdl-convexity`）。然而有了约束（constraint），最优解通常坐落在边界（boundary）上，并且梯度非零（:numref:`sec_mdl-constrained-optimization-duality`），于是那个简单的检验消失了。因此，数值求解器（numerical solver）与数学证明（proof）都需要另一件工具：最优值（optimal value）的一个可靠下界（lower bound）。本节我们发展一种系统地构造这类界的方法，并揭示 KKT 条件（KKT conditions）的拉格朗日乘子（Lagrange multiplier）实际度量的是什么。

为了具体看到这一困难，回到 :numref:`subsec_mdl-kkt-conditions` 的裁剪问题（clipping problem）。那里我们在单位圆盘（unit disk） $\|\mathbf{x}\| \le 1$ 上极小化到目标 $\mathbf{x}_0 = (3, 4)$ 的平方距离（squared distance） $\tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$，找到最优解 $\mathbf{x}^\star = (0.6, 0.8)$，最优值为 $8$。（我们在这里写 $\mathbf{x}_0$ 而不写 $\mathbf{y}$，把 $\mathbf{y}$ 留给标签（label）以及稍后凸共轭的自变量。）现在设想一个迭代求解器停在 $\mathbf{x} = (0.55, 0.835)$。这一点是可行（feasible）的，因为 $\|\mathbf{x}\|^2 = 0.9997 \le 1$，并且达到目标值（objective value） $8.01$。我们怎样才能判断 $8.01$ 已经接近最优，还是圆盘里另有一点达到 $7$？真正最优处的梯度是 $(-2.4, -3.2)$，远非零，而圆盘里有无穷多个点，逐个检查它们是不可能的。

关键想法是把约束折进目标（objective）。把约束函数（constraint function） $\tfrac12(\|\mathbf{x}\|^2 - 1)$ 的一个非负（nonnegative）倍数 $\lambda \ge 0$ 加到目标上。在每一个可行点，这个附加项都是非正的，因此在*整个* $\mathbb{R}^2$ 上极小化修改后的目标，必定得到一个不大于约束最优值的值。于是每一个 $\lambda \ge 0$ 的选择都通过一次无约束极小化（unconstrained minimization）产生一个下界，而 $\lambda = 4$ 给出界 $8$——立刻证明求解器的 $8.01$ 与最优相差不到 $0.01$。寻找最紧的这样一个界，定义了一个伴随的优化问题，即*对偶问题*（dual problem）。值得注意的是，即使原问题（primal problem）不是凸的，对偶问题也总是凸的。对一个带有严格可行（strictly feasible）点的凸问题，它的最优值与约束最优值相符，而它的最优乘子告诉我们：当每一条约束被放松时，最优值改善得有多快。

接下来，我们首先用这一下界想法证明裁剪问题的最优性，并陈述*弱对偶*（weak duality），这是一个对每一个优化问题都成立的两行论证。然后我们为凸问题建立*强对偶*（strong duality），其证明包含本节唯一微妙的几何步骤，并把最优乘子解释为*影子价格*（shadow price），把权重衰减（weight decay）直接连到范数（norm）约束。在引入*凸共轭*（convex conjugate）作为计算线性约束问题对偶的方便工具之后（第一次阅读时尽可略读），我们走过三个有启发的例子：支持向量机（support vector machine, SVM）、注水（water-filling）功率分配，以及一个最佳对偶界严格低于其最优值的非凸问题。所有计算都小到可以用 NumPy 完成，作图由 `d2l` 处理。

```{.python .input #mdl-lagrangian-duality-duality}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-lagrangian-duality-duality}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-lagrangian-duality-duality}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-lagrangian-duality-duality}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 对偶问题（The Dual Problem）
:label:`subsec_mdl-dual-problem`

我们的第一个目标是证明裁剪问题没有任何可行点达到低于 $8$ 的值，而不必逐个检查可行点。本节的每一个下界都建立在一条初等观察上：在任何一个可行点，每一个不等式约束函数都是非正的。

### 来自一个乘子的下界（A Lower Bound from One Multiplier）

回想裁剪问题：在约束 $g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$ 下极小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$，其中 $\mathbf{x}_0 = (3, 4)$。在 $g$ 里包含因子 $\tfrac12$，只是为了让它的梯度等于 $\mathbf{x}$。由 KKT 条件我们已经知道解：$\mathbf{x}^\star = \mathbf{x}_0 / \|\mathbf{x}_0\| = (0.6, 0.8)$，最优值 $p^\star = \tfrac12(5 - 1)^2 = 8$，以及最优乘子 $\lambda^\star = 4$，它由驻点条件（stationarity condition） $\nabla f(\mathbf{x}^\star) + \lambda^\star \mathbf{x}^\star = (-2.4, -3.2) + 4\,(0.6, 0.8) = \mathbf{0}$ 确定。

现在任取一个乘子 $\lambda \ge 0$ 和任何一个可行点 $\mathbf{x}$。因为 $g(\mathbf{x}) \le 0$ 且 $\lambda \ge 0$，它们的乘积 $\lambda g(\mathbf{x})$ 是非正的，这意味着 $f(\mathbf{x}) + \lambda g(\mathbf{x}) \le f(\mathbf{x})$。在整个 $\mathbb{R}^2$ 上极小化左边只会让它更小，因此那个无约束极小值至多是 $f(\mathbf{x})$。因为这对每一个可行的 $\mathbf{x}$ 都成立，它对最好的可行 $\mathbf{x}$ 也成立：

$$
\min_{\mathbf{x} \in \mathbb{R}^2} \bigl[ f(\mathbf{x}) + \lambda g(\mathbf{x}) \bigr]
\;\le\; \min_{\|\mathbf{x}\| \le 1} f(\mathbf{x}) \;=\; p^\star
\qquad \textrm{for every } \lambda \ge 0 .
$$

让我们显式地计算左边。被极小化的函数是拉格朗日函数（Lagrangian）
$\mathcal{L}(\mathbf{x}, \lambda) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2 + \tfrac\lambda2(\|\mathbf{x}\|^2 - 1)$。
对任何 $\lambda \ge 0$，这是 $\mathbf{x}$ 的一个凸二次函数，海森矩阵（Hessian）为 $(1 + \lambda)\mathbf{I}$，因此它唯一的极小值点出现在梯度 $(\mathbf{x} - \mathbf{x}_0) + \lambda \mathbf{x}$ 消失处：$\mathbf{x}(\lambda) = \mathbf{x}_0 / (1 + \lambda)$。增大 $\lambda$ 会更强地把 $\mathbf{x}_0$ 朝原点收缩。把 $\mathbf{x}(\lambda)$ 代回拉格朗日函数——利用 $\mathbf{x}(\lambda) - \mathbf{x}_0 = -\lambda\mathbf{x}_0 / (1 + \lambda)$ 与 $\|\mathbf{x}_0\|^2 = 25$——得到 $\tfrac12\|\mathbf{x}(\lambda) - \mathbf{x}_0\|^2 = \tfrac{25}{2}\lambda^2/(1+\lambda)^2$ 以及 $\tfrac\lambda2\|\mathbf{x}(\lambda)\|^2 = \tfrac{25}{2}\lambda/(1+\lambda)^2$。把这两个分数合在一起会消去一个因子 $(1 + \lambda)$，留下作为 $\lambda$ 的简单函数的最小值：

$$
q(\lambda) \;=\; \frac{25}{2}\,\frac{\lambda}{1 + \lambda} \;-\; \frac{\lambda}{2}.
$$
:eqlabel:`eq_mdl-opt-ball-dual`

这两项朝相反方向拉。随着 $\lambda$ 增大，第一项升向 $12.5$，而第二项——来自 $g$ 里的常数 $-\tfrac12$——则线性地无界下降。最紧的下界坐落在这两种效应平衡之处。

代入几个数字使这一平衡变得具体：$q(0) = 0$、$q(1) = 5.75$、$q(2) = 7.33$、$q(3) = 7.875$、$q(4) = 8$、$q(5) = 7.92$，以及 $q(8) = 7.11$。这些值中的每一个都是 $p^\star$ 的有效下界。求导给出 $q'(\lambda) = \tfrac{25}{2(1 + \lambda)^2} - \tfrac12$，它在 $(1 + \lambda)^2 = 25$ 即 $\lambda = 4$ 时消失。因为 $q''(\lambda) = -25/(1 + \lambda)^3 < 0$，$\lambda = 4$ 是唯一的极大值点，达到 $q(4) = 10 - 2 = 8 = p^\star$。最佳下界等于真正的最优值，而达到它的乘子就是 KKT 乘子。这认证求解器的值 $8.01$ 与最优相差不到 $0.01$；即使像 $\lambda = 3$ 这样一个未经优化的猜测，也已经认证它相差不到 $0.135$。

为什么 $\lambda = 4$ 击中最优？看拉格朗日函数极小值点处的约束值：$g(\mathbf{x}(\lambda)) = \tfrac12\bigl(25/(1 + \lambda)^2 - 1\bigr)$。当 $\lambda < 4$ 时，乘子太弱，拉不进极小值点进入单位圆盘（例如，$\mathbf{x}(1) = (1.5, 2)$ 的范数是 $2.5$），因此 $g(\mathbf{x}(\lambda)) > 0$，而下界反映的是一个不可行点。当 $\lambda > 4$ 时，乘子把极小值点拉得太靠里（例如，$\mathbf{x}(8)$ 的范数是 $\tfrac59$），因此 $\lambda g(\mathbf{x}(\lambda)) < 0$ 把下界又拖了回去。恰好在 $\lambda = 4$ 处，极小值点 $\mathbf{x}(4) = (0.6, 0.8)$ 落在边界圆上，惩罚项（penalty term） $\lambda g(\mathbf{x}(\lambda))$ 消失，而下界与一个可行点的目标重合。

让我们在一张 $\lambda$ 值的网格上把 $q(\lambda)$ 与 $p^\star$ 一起画出来，看看这些下界如何表现。

```{.python .input #mdl-lagrangian-duality-a-lower-bound-from-one-multiplier}
x0 = np.array([3.0, 4.0])                             # the point to clip
f = lambda x: 0.5 * np.sum((x - x0) ** 2)             # objective
g = lambda x: 0.5 * (np.sum(x ** 2) - 1.0)            # constraint g(x) <= 0
x_of = lambda lam: x0 / (1 + lam)                     # minimizer of L(., lam)
q = lambda lam: f(x_of(lam)) + lam * g(x_of(lam))     # dual function
p_star = f(x0 / np.linalg.norm(x0))                   # value at the clipped point
lams = np.linspace(0.0, 12.0, 1201)
qs = np.array([q(l) for l in lams])
d2l.plot(lams, [qs, np.full_like(lams, p_star)], 'lambda', 'value',
         legend=['dual function q(lambda)', 'p* = 8'])
```

所得曲线是凹（concave）的，并且处处停留在水平线 $p^\star = 8$ 之下，只在 $\lambda = 4$ 处与它相触一次。令人惊讶的是，这里的凹性与圆盘的几何毫无关系：正如我们现在所表明的，对偶函数（dual function）对*每一个*优化问题都是凹的。

### 拉格朗日对偶函数（The Lagrange Dual Function）

上面的下界论证没有任何地方依赖裁剪问题。让我们把同一构造应用到 :numref:`subsec_mdl-kkt-conditions` 的一般约束问题，

$$
\min_{\mathbf{x} \in \mathcal{D}}\; f(\mathbf{x}) \quad \textrm{subject to} \quad
g_i(\mathbf{x}) \le 0,\; i = 1, \ldots, m, \qquad h_j(\mathbf{x}) = 0,\; j = 1, \ldots, p,
$$

最优值为 $p^\star$，定义为 $f$ 在所有可行点上的下确界（infimum）（若不存在可行点，则 $p^\star = +\infty$）。这里 $\mathcal{D}$ 是 $f$ 与所有约束函数有定义的定义域（domain）；除非我们把一个集合当作硬约束保留下来——正如本节末尾对偶间隙（duality gap）例子里对 $[0, 1]$ 所做的那样——它就是 $\mathbb{R}^n$。拉格朗日函数为每一条约束引入一个乘子，

$$
\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})
= f(\mathbf{x}) + \sum_{i=1}^m \lambda_i\, g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j\, h_j(\mathbf{x}),
$$

其中对不等式有 $\lambda_i \ge 0$，而对等式 $\nu_j \in \mathbb{R}$ 的符号不受约束。我们写 $\boldsymbol{\lambda} \succeq 0$ 表示每一个坐标 $i$ 都有 $\lambda_i \ge 0$。

对固定的乘子，在 $\mathbf{x}$ 上极小化拉格朗日函数，把我们的下界构造变成 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 的一个函数。**拉格朗日对偶函数**（Lagrange dual function）是

$$
q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}}\; \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}).
$$
:eqlabel:`eq_mdl-opt-dual-function`

用文字来说，$q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 问的是：一旦我们丢掉硬约束，并用由 $\boldsymbol{\lambda}$ 与 $\boldsymbol{\nu}$ 加权的线性惩罚取代它们，$f$ 能降到多低。对裁剪问题，这给出了 :eqref:`eq_mdl-opt-ball-dual`。一般而言，下确界不必被达到，它甚至可以是 $-\infty$。例如，假设我们在 $-x \le 0$ 的约束下极小化 $x$：拉格朗日函数 $(1 - \lambda)x$ 除非 $\lambda = 1$ 否则下方无界，因此 $q(1) = 0$，而对所有其他 $\lambda$ 有 $q(\lambda) = -\infty$。$-\infty$ 的界平凡地有效，却毫无用处。使 $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) > -\infty$ 的乘子集合称为 $q$ 的*有效定义域*（effective domain）；当我们在下面导出支持向量机对偶时，这一隐含的定义域限制会作为一条显式的等式约束浮现出来。

$q$ 的两条基本性质在对 $f$、$g_i$ 或 $h_j$ 不作任何假设时就成立——甚至不需要凸性（convexity）或可微性（differentiability）。

**命题（对偶函数是凹的）。** *对任何原问题，:eqref:`eq_mdl-opt-dual-function` 中的 $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 是凹的。*

**证明。** 固定任意 $\mathbf{x} \in \mathcal{D}$。因为乘子线性地进入 $\mathcal{L}$，映射 $(\boldsymbol{\lambda}, \boldsymbol{\nu}) \mapsto \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ 是仿射（affine）的。对偶函数 $q$ 是这一族仿射函数的逐点下确界。因此它的**下方图**（hypograph）——位于其图像上或下方的点的集合——是这些仿射函数下方半空间（half-space）的交。因为凸集的任何交都是凸的，$q$ 是凹的。$\blacksquare$

:numref:`fig_mdl-opt-dual-envelope` 为裁剪问题画出这一构造。每一条虚线是一个固定 $\mathbf{x}$ 的拉格朗日函数作为 $\lambda$ 的函数，而 $q$ 是停留在它们全体之下的曲线。裁剪问题的目标碰巧是凸的，但论证从未用到这一点：无论 $f$ 与 $g$ 有什么形状，直线的下包络（lower envelope）都是凹的。

![作为下包络的裁剪问题对偶函数。每一个固定的 $\mathbf{x}$ 贡献一条直线 $\lambda \mapsto \mathcal{L}(\mathbf{x}, \lambda)$（虚线），而 $q(\lambda)$ 是这些直线中任何一条在 $\lambda$ 处所取的最低值。所画的直线属于若干 $\lambda$ 值下的极小值点 $\mathbf{x}(\lambda) = \mathbf{x}_0/(1+\lambda)$，并且每一条在它自己的 $\lambda$ 处与 $q$ 相触（圆点）。$\mathbf{x}^\star = \mathbf{x}(4)$ 的直线是平坦的，因为 $g(\mathbf{x}^\star) = 0$；它在极大值 $d^\star = q(4) = p^\star = 8$ 处与 $q$ 相触。](../img/mdl-opt-dual-envelope.svg)
:label:`fig_mdl-opt-dual-envelope`

**命题（弱对偶）。** *若 $\mathbf{x}$ 可行且 $\boldsymbol{\lambda} \succeq 0$，则 $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le f(\mathbf{x})$。因此，*

$$
d^\star \;=\; \sup_{\boldsymbol{\lambda} \succeq 0,\, \boldsymbol{\nu}} q(\boldsymbol{\lambda}, \boldsymbol{\nu})
\;\le\; \inf_{\mathbf{x}\ \textrm{feasible}} f(\mathbf{x}) \;=\; p^\star.
$$
:eqlabel:`eq_mdl-opt-weak-duality`

**证明。** 对任何可行的 $\mathbf{x}$ 与任何 $\boldsymbol{\lambda} \succeq 0$，我们有 $\lambda_i g_i(\mathbf{x}) \le 0$（因为 $\lambda_i \ge 0$ 且 $g_i(\mathbf{x}) \le 0$）以及 $\nu_j h_j(\mathbf{x}) = 0$。因此，

$$
q(\boldsymbol{\lambda}, \boldsymbol{\nu})
\;\le\; \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})
\;=\; f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})
\;\le\; f(\mathbf{x}).
$$

在左边对满足 $\boldsymbol{\lambda} \succeq 0$ 的 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 取上确界（supremum），在右边对可行的 $\mathbf{x}$ 取下确界，就得到 :eqref:`eq_mdl-opt-weak-duality`。$\blacksquare$

弱对偶就是那条两行不等式，它把裁剪问题里每一个 $q(\lambda)$ 都变成一个经过认证的下界。它也是 :numref:`subsec_mdl-kkt-conditions` 中 KKT 充分性背后的确切引擎：在那里，把同一条链在 KKT 乘子处求值，经由互补松弛（complementary slackness）使两个不等式都取等。

在 $\boldsymbol{\lambda} \succeq 0$ 与 $\boldsymbol{\nu}$ 上极大化 $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$，称为**对偶问题**。因为它在一个凸集上极大化一个凹函数，即使原问题严重非凸，对偶问题也*总是*一个凸优化问题。它的最优值 $d^\star$ 是这一构造所能提供的最紧下界，而每一个对偶可行（dual-feasible）的 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 都给出一个有效下界。非负差 $p^\star - d^\star \ge 0$ 是**对偶间隙**。对裁剪问题，间隙为零，而我们最后一个工作例子将展示一个严格间隙。下一个自然的问题是：我们何时能事先保证间隙消失。

## 强对偶（Strong Duality）
:label:`subsec_mdl-strong-duality`

在裁剪问题里，最佳对偶界恰好与原最优值相符。然而对一个非凸问题，对偶界可以严格落后，只认证答案的一部分。幸运的是，两个温和的成分——凸性与单独一个严格可行点——就足以闭合间隙。对可达的约束值与目标值的一个简单几何看法，说明为什么二者都需要。

### Slater 条件（Slater's Condition）

**命题（Slater 条件蕴含强对偶）。** *假设问题是凸的（$f$ 与每一个 $g_i$ 凸，每一个 $h_j$ 仿射）并且满足 Slater 条件（Slater's condition）（:numref:`subsec_mdl-constraint-qualifications`）：存在 $\mathcal{D}$ 的相对内部（relative interior）中的一个可行点 $\bar{\mathbf{x}}$，使得对每一个并非仿射的不等式约束 $g_i$ 有 $g_i(\bar{\mathbf{x}}) < 0$。则 $d^\star = p^\star$，并且每当 $p^\star$ 有限时，对偶最优被达到。*

这就是在 :numref:`subsec_mdl-kkt-conditions` 中为凸问题引入的同一约束规范（constraint qualification）：至少有一个点必须严格位于所有弯曲的不等式约束之内。（多维情形的完整证明见 :citet:`Boyd.Vandenberghe.2004` 第 5.3.2 节。）裁剪问题毫不费力地满足 Slater 条件：$f$ 与 $g$ 都是凸的，并且原点 $\mathbf{0}$ 满足 $g(\mathbf{0}) = -\tfrac12 < 0$。因此，在我们计算任何导数之前，$q(4) = p^\star$ 就已经得到保证。

要理解*为什么*凸性与严格可行性闭合间隙，考虑一个带有单独一条不等式约束 $g(\mathbf{x}) \le 0$ 的问题。把每一个点 $\mathbf{x} \in \mathcal{D}$ 映到它的约束值与目标值这一对 $(g(\mathbf{x}), f(\mathbf{x}))$，并收集位于这些对上方与右方的所有点：

$$
\mathcal{A} = \bigl\{ (u, t) : u \ge g(\mathbf{x}),\ t \ge f(\mathbf{x})
\ \textrm{for some } \mathbf{x} \in \mathcal{D} \bigr\}.
$$

在这一 $(u, t)$ 平面里，可行点对应于 $u \le 0$，因此原最优值 $p^\star$ 就是 $\mathcal{A}$ 在竖直轴 $u = 0$ 上所达到的最低高度 $t$。现在固定 $\lambda \ge 0$。在由给定 $\mathbf{x}$ 贡献的所有 $(u, t)$ 上，线性函数 $t + \lambda u$ 在 $(g(\mathbf{x}), f(\mathbf{x}))$ 处被极小化，因此 $q(\lambda) = \inf_{(u, t) \in \mathcal{A}} (t + \lambda u)$。几何上，我们取一条斜率为 $-\lambda$ 的直线 $t + \lambda u = c$，并从下方把它向上推，直到它刚好支撑 $\mathcal{A}$；它在竖直轴 $u = 0$ 上的截距就是 $q(\lambda)$。因为整个集合 $\mathcal{A}$ 位于这条支撑线（supporting line）上或上方，截距 $q(\lambda)$ 永远不能超过 $p^\star$。这就是被看见的弱对偶（:numref:`fig_mdl-opt-primal-dual-gap`）。

![对偶的支撑线几何。每一个 $\mathbf{x}$ 映到 $(g(\mathbf{x}),f(\mathbf{x}))$；阴影集合 $\mathcal{A}$ 包含这些对以及位于它们上方与右方的所有点。在 $\lambda$ 处求对偶的值，把一条斜率为 $-\lambda$ 的直线从下方向上推，直到它支撑 $\mathcal{A}$，它在 $u=0$ 处的截距就是 $q(\lambda)$。(a) 裁剪问题：$\mathcal{A}$ 是凸的且 $\mathbf{0}$ 严格可行，因此最优支撑线以斜率 $-4$ 在 $(0,p^\star)$ 处相触，给出 $d^\star=p^\star=8$。(b) 在 $[0,1]$ 上、约束 $x\le\tfrac12$ 下极小化 $-x^2$：$\mathcal{A}$ 是非凸的，因此最高的支撑线严格从 $(0,p^\star)$ 下方穿过，留下 $d^\star=-\tfrac12<-\tfrac14=p^\star$。](../img/mdl-opt-primal-dual-gap.svg)
:label:`fig_mdl-opt-primal-dual-gap`

有了这一几何，对单独一条不等式约束的强对偶证明就变得透明。

**证明（带 $g(\bar{\mathbf{x}}) < 0$、$p^\star$ 有限的一条不等式约束）。**
首先，$\mathcal{A}$ 是凸的。任取 $\mathcal{A}$ 中由 $\mathbf{x}_1$ 与 $\mathbf{x}_2$ 贡献的两点 $(u_1, t_1)$ 与 $(u_2, t_2)$，以及任意 $\theta \in [0, 1]$。由 $g$ 的凸性，中点 $\mathbf{x}_\theta = \theta\mathbf{x}_1 + (1 - \theta)\mathbf{x}_2$ 满足 $g(\mathbf{x}_\theta) \le \theta g(\mathbf{x}_1) + (1 - \theta) g(\mathbf{x}_2) \le \theta u_1 + (1 - \theta) u_2$，并且同样的不等式对 $f$ 成立。因此 $(u_1, t_1)$ 与 $(u_2, t_2)$ 的凸组合（convex combination）属于 $\mathcal{A}$。

其次，$(0, p^\star)$ 位于 $\mathcal{A}$ 的边界上：它是 $\mathcal{A}$ 中点的极限，而对每一个 $\varepsilon > 0$ 有 $(0, p^\star - \varepsilon) \notin \mathcal{A}$。凸集的每一个边界点都容许一条支撑线：存在一个非零向量 $(\lambda, \gamma) \neq (0, 0)$，使得对所有 $(u, t) \in \mathcal{A}$ 有 $\gamma t + \lambda u \ge \gamma p^\star$（:citet:`Boyd.Vandenberghe.2004` 第 2.5.2 节；这就是在 :numref:`sec_mdl-convexity` 中产生次梯度（subgradient）的同一几何事实）。因为 $\mathcal{A}$ 向上方与右方无限延伸，我们必须有 $\gamma \ge 0$ 且 $\lambda \ge 0$。

$\gamma = 0$ 可能吗？若如此，支撑线是竖直的且 $\lambda > 0$，迫使在整个 $\mathcal{A}$ 上 $\lambda u \ge 0$（从而 $u \ge 0$）。这与严格可行点 $\bar{\mathbf{x}}$ 矛盾，它贡献 $u = g(\bar{\mathbf{x}}) < 0$。因此 $\gamma > 0$。除以 $\gamma$ 得到对所有 $(u, t) \in \mathcal{A}$ 有 $t + (\lambda/\gamma)\,u \ge p^\star$，这意味着 $q(\lambda/\gamma) \ge p^\star$。与弱对偶合在一起，$q(\lambda/\gamma) = p^\star$：对偶最优被达到并且等于 $p^\star$。$\blacksquare$

注意两条假设在证明里分离得多么干净。凸性只用了一次，用来使 $\mathcal{A}$ 凸，从而在 $(0, p^\star)$ 处存在一条支撑线。Slater 条件只用了一次，用来防止那条支撑线竖直，那将对应于一个无穷大的乘子。在 :numref:`fig_mdl-opt-primal-dual-gap` 的图 (a) 里，对裁剪问题，范数为 $\|\mathbf{x}\| = r$ 的点有最小目标 $\tfrac12(5 - r)^2$ 与约束值 $u = \tfrac12(r^2 - 1)$，因此 $\mathcal{A}$ 的下边界是曲线 $t = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$。它在 $u = 0$ 处的斜率是 $-4$，与斜率为 $-\lambda^\star = -4$ 的最优支撑线相符。图 (b) 预告本节末尾的非凸例子：那里 $\mathcal{A}$ 朝错误的方向弯曲，因此 $\mathcal{A}$ 下方的每一条直线都严格从 $(0, p^\star)$ 下方穿过。

### 鞍点（Saddle Points）

强对偶也可以纯粹用拉格朗日函数来重述，甚至不必提到对偶函数。注意我们可以把原问题改写成一个极小–极大（min–max）问题：对任何 $\mathbf{x} \in \mathcal{D}$，

$$
\sup_{\boldsymbol{\lambda} \succeq 0,\, \boldsymbol{\nu}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})
= \begin{cases} f(\mathbf{x}) & \textrm{if } \mathbf{x} \textrm{ is feasible}, \\ +\infty & \textrm{otherwise}. \end{cases}
$$

若 $\mathbf{x}$ 违反任何约束，我们可以缩放相应的乘子，把 $\mathcal{L}$ 驱动到 $+\infty$；若 $\mathbf{x}$ 可行，乘子所能做到的最好就是在每一条松弛约束（slack constraint）上置 $\lambda_i = 0$，留下 $f(\mathbf{x})$。因此，$p^\star = \inf_{\mathbf{x}} \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \mathcal{L}$，而按定义 $d^\star = \sup_{\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu}} \inf_{\mathbf{x}} \mathcal{L}$。弱对偶就是普遍不等式 $\sup \inf \le \inf \sup$，它对任何二元函数都成立。强对偶说的是，我们可以交换极小化与极大化的次序而不改变值。当两个最优都被达到时，这种可交换性等价于拉格朗日函数存在一个鞍点（saddle point）。

**命题（强对偶就是一个鞍点）。** *假设强对偶成立，并且两个最优都被达到，分别在原最优 $\mathbf{x}^\star$ 与对偶最优 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$。则 $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 是拉格朗日函数的一个* **鞍点**：*对所有 $\mathbf{x} \in \mathcal{D}$、所有 $\boldsymbol{\lambda} \succeq 0$ 以及所有 $\boldsymbol{\nu}$，*

$$
\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu})
\;\le\; \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
\;\le\; \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star).
$$
:eqlabel:`eq_mdl-opt-saddle-point`

*反过来，$\mathcal{L}$ 在 $\mathbf{x} \in \mathcal{D}$ 与 $(\boldsymbol{\lambda} \succeq 0, \boldsymbol{\nu})$ 上的任何鞍点都闭合对偶间隙，鞍点值为 $p^\star = d^\star$。*

**证明。** 由 $q$ 的定义与弱对偶，

$$
d^\star
= q(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
= \inf_{\mathbf{x}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
\;\le\; \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
\;\le\; f(\mathbf{x}^\star)
= p^\star,
$$

其中最后一个不等式成立，是因为 $\lambda_i^\star \ge 0$ 与 $g_i(\mathbf{x}^\star) \le 0$ 使每一个惩罚项都非正。强对偶（$d^\star = p^\star$）迫使这条链里的每一个不等式都成为等式。左边的等式意味着 $\mathbf{x}^\star$ 极小化 $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$，给出 :eqref:`eq_mdl-opt-saddle-point` 的右边不等式。右边的等式迫使 $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$，这就是互补松弛。因此，对任何 $\boldsymbol{\lambda} \succeq 0$ 与 $\boldsymbol{\nu}$，$\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}^\star) + \sum_i \lambda_i g_i(\mathbf{x}^\star) \le f(\mathbf{x}^\star) = \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$，给出 :eqref:`eq_mdl-opt-saddle-point` 的左边不等式。

反过来，若 $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 是一个鞍点，则

$$
\begin{aligned}
\inf_{\mathbf{x}} \sup_{\boldsymbol{\lambda} \succeq 0,\, \boldsymbol{\nu}} \mathcal{L}
&\le \sup_{\boldsymbol{\lambda} \succeq 0,\, \boldsymbol{\nu}} \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu})
= \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \\
&= \inf_{\mathbf{x}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
\le \sup_{\boldsymbol{\lambda} \succeq 0,\, \boldsymbol{\nu}} \inf_{\mathbf{x}} \mathcal{L},
\end{aligned}
$$

这表明 $p^\star \le d^\star$。弱对偶提供反向不等式，因此 $p^\star = d^\star$。$\blacksquare$

在我们的裁剪例子里，鞍点是 $(\mathbf{x}^\star, \lambda^\star) = ((0.6, 0.8), 4)$：把 $\mathbf{x}$ 从 $\mathbf{x}^\star$ 扰动开去会增大 $\mathcal{L}(\cdot, 4)$，而变动 $\lambda$ 使 $\mathcal{L}(\mathbf{x}^\star, \lambda) = 8$ 保持平坦，因为 $g(\mathbf{x}^\star) = 0$。

强对偶带来三项实际好处：

- *对偶可以比原问题更简单或更小。* 支持向量机对偶对每个数据点有一个变量，带有简单的符号约束以及至多一条等式；练习 :exref:`ex_mdl-lagrangian-duality-ridge-dual` 里的岭回归（ridge regression）对偶，化成一个大小等于样本数、而不是特征维数的线性方程组。
- *每一个对偶点都给出一个停止准则。* 对任何原可行的 $\mathbf{x}$ 与任何对偶可行的 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$，间隙 $f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 给出 $f(\mathbf{x})$ 可以离 $p^\star$ 多远的上界。
- *对偶解帮助恢复原解。* 由 :eqref:`eq_mdl-opt-saddle-point`，$\mathbf{x}^\star$ *属于* $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 的极小值点之列。当那个极小值点唯一时（例如当 $f$ 严格凸时），它立刻给出 $\mathbf{x}^\star$，正如裁剪问题里 $\mathbf{x}(4) = \mathbf{x}_0 / 5 = \mathbf{x}^\star$。当极小值点不唯一时，可行性与互补松弛从极小值点集合里挑出 $\mathbf{x}^\star$。在一个线性规划（linear program）里，$\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star)$ 在 $\mathbf{x}$ 上是平坦的；在下面带有未加惩罚偏移的支持向量机里，极小化拉格朗日函数使偏移不确定，而互补松弛把它钉住。

鞍点命题也解决了 KKT 条件的必要性，:numref:`subsec_mdl-kkt-conditions` 已经确立它们对凸问题是充分的。假设一个在 $\mathcal{D} = \mathbb{R}^n$ 上 $f$、$g_i$ 与 $h_j$ 可微的凸问题满足 Slater 条件，并在 $\mathbf{x}^\star$ 处达到其最优。则强对偶成立，并且对偶最优 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 被达到。因为 $\mathbf{x}^\star$ 在整个 $\mathbb{R}^n$ 上极小化 $\mathcal{L}(\cdot, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$，它的梯度 $\nabla_{\mathbf{x}} \mathcal{L}$ 在那里消失，并且正如我们刚才看到的，互补松弛也成立。与原可行性及对偶可行性合在一起，这些恰好是四条 KKT 条件：在 Slater 条件下，它们既必要又充分。

最后，极小–极大结构甚至出现在没有显式约束的深度学习问题里。生成对抗网络（generative adversarial network, GAN）（:numref:`sec_basic_gan`）与对抗训练（adversarial training）被直接表述为 $\min_{\boldsymbol{\theta}} \max_{\boldsymbol{\phi}}$ 博弈 :cite:`Goodfellow.Pouget-Abadie.Mirza.ea.2014,Madry.Makelov.Schmidt.ea.2018`。没有鞍点时，它们的 $\min\max$ 值与 $\max\min$ 值之间可以隔着一个间隙。即使鞍点确实存在，在极小化变量上同时做梯度下降步、在极大化变量上做上升步，也可能不收敛：对简单的双线性目标 $xy$，其鞍点是原点，对每一个正步长，同时的下降–上升都向外盘旋（练习 :exref:`ex_mdl-lagrangian-duality-descent-ascent`）。

## 作为价格的乘子（Multipliers as Prices）
:label:`subsec_mdl-shadow-prices`

一条约束值多少？在裁剪问题里，如果我们稍微扩大单位圆盘，我们能离 $\mathbf{x}_0$ 近多少？最优拉格朗日乘子直接回答这个问题。更好的是，同一灵敏度论证揭示：对一个凸损失，权重衰减与权重上的范数约束描出完全相同的一族解。

### 影子价格（Shadow Prices）

要度量每一条约束的价值，扰动它的右边，并跟踪最优目标如何变化。对扰动向量 $\mathbf{u} \in \mathbb{R}^m$ 与 $\mathbf{v} \in \mathbb{R}^p$，定义扰动最优值

$$
p^\star(\mathbf{u}, \mathbf{v}) = \inf\,\{ f(\mathbf{x}) : g_i(\mathbf{x}) \le u_i,\; h_j(\mathbf{x}) = v_j \}.
$$

在 $(\mathbf{0}, \mathbf{0})$ 处我们恢复原来的最优值 $p^\star(\mathbf{0}, \mathbf{0})$，而取 $u_i > 0$ 则放松第 $i$ 条不等式约束。我们已经在几何上见过这个函数：对单独一条不等式约束，$p^\star(u)$ 是 :numref:`fig_mdl-opt-primal-dual-gap` 中集合 $\mathcal{A}$ 在水平坐标 $u$ 处所达到的最低高度 $t$。$\mathcal{A}$ 的下边界是 $p^\star(u)$ 的图像，而斜率为 $-\lambda^\star$ 的支撑线处处位于它之下。下一命题把那条几何不等式推广到任意多条约束。

**命题（乘子就是影子价格）。** *假设强对偶成立，对偶最优为 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$。则对所有 $\mathbf{u}$ 与 $\mathbf{v}$，*

$$
p^\star(\mathbf{u}, \mathbf{v}) \;\ge\; p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top} \mathbf{u} - \boldsymbol{\nu}^{\star\top} \mathbf{v},
$$
:eqlabel:`eq_mdl-opt-shadow-price`

*并且若 $p^\star$ 在 $(\mathbf{0}, \mathbf{0})$ 处可微，则那里 $\nabla_{\mathbf{u}} p^\star = -\boldsymbol{\lambda}^\star$ 且 $\nabla_{\mathbf{v}} p^\star = -\boldsymbol{\nu}^\star$。*

**证明。** 设 $\mathbf{x}$ 是扰动问题的任何一个可行点，因此 $g_i(\mathbf{x}) \le u_i$ 且 $h_j(\mathbf{x}) = v_j$。利用强对偶、$q$ 作为下确界的定义、$\lambda_i^\star \ge 0$，以及扰动后的约束，我们得到

$$
\begin{aligned}
p^\star(\mathbf{0}, \mathbf{0}) &= q(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)
\le f(\mathbf{x}) + \sum_i \lambda_i^\star g_i(\mathbf{x}) + \sum_j \nu_j^\star h_j(\mathbf{x}) \\
&\le f(\mathbf{x}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}.
\end{aligned}
$$

对所有扰动可行的 $\mathbf{x}$ 取下确界，就得到 :eqref:`eq_mdl-opt-shadow-price`。若 $p^\star$ 在原点可微，非负函数 $p^\star(\mathbf{u}, \mathbf{v}) - p^\star(\mathbf{0}, \mathbf{0}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$ 在 $(\mathbf{0}, \mathbf{0})$ 处达到其全局极小值 $0$，因此它的梯度必须在那里消失。$\blacksquare$

最优乘子 $\lambda_i^\star$ 称为约束 $i$ 的**影子价格**：它度量当约束被放松时最优值改善的速率。注意 :eqref:`eq_mdl-opt-shadow-price` 是全局的，对*任何*大小的扰动都成立。把约束 $i$ 放松 $u_i > 0$，最多只能把最优值降低 $\lambda_i^\star u_i$，而把它收紧同样的量，至少把最优值升高 $\lambda_i^\star u_i$；在一阶上，当 $p^\star$ 可微时，改变量是 $-\lambda_i^\star u_i$。一条松弛约束由互补松弛有 $\lambda_i^\star = 0$，这与直觉相符：放松一条并不起作用的约束不能改善最优值。

让我们在裁剪问题上检验这一点。把 $g(\mathbf{x}) \le 0$ 放松到 $g(\mathbf{x}) \le u$，把圆盘扩大到半径 $r = \sqrt{1 + 2u}$，给出 $p^\star(u) = \tfrac12\bigl(5 - \sqrt{1 + 2u}\bigr)^2$——就是我们早先算出的 $\mathcal{A}$ 的下边界——它在 $u = 0$ 处的导数确实是 $-4 = -\lambda^\star$。如果我们把约束放松 $u = \tfrac12$（半径为 $\sqrt2$ 的圆盘），新的最优值是 $p^\star(\tfrac12) = \tfrac12(5 - \sqrt2)^2 \approx 6.43$，安全地位于 :eqref:`eq_mdl-opt-shadow-price` 所保证的全局下界 $8 - 4 \cdot \tfrac12 = 6$ 之上。

有一处微妙值得记住：乘子依赖于约束如何被缩放。这里 $\lambda^\star = 4$ 给 $u$ 定价，而 $u$ 是半径平方的*一半*，而不是半径 $r$ 本身。按单位半径，链式法则（chain rule）给出 $\mathrm{d}p^\star / \mathrm{d}r = -(5 - r)$，它等于对 $u$ 的导数乘以 $r$，并且只因为 $r = 1$ 才与 $-\lambda^\star$ 相符。重新缩放一条约束会相应地重新缩放它的乘子：把 $\|\mathbf{x}\|^2 - 1 \le 0$ 写成不带因子 $\tfrac12$，会把乘子减半到 $2$。

:numref:`subsec_mdl-closest-point` 的最近点问题说明等式情形。那里，在超平面（hyperplane） $\mathbf{a}^\top\mathbf{x} = b$ 上 $\tfrac12\|\mathbf{x}\|^2$ 的最小值是 $p^\star(b) = b^2 / (2\|\mathbf{a}\|^2)$，而 $\partial p^\star / \partial b = -\nu^\star$ 就是把 :eqref:`eq_mdl-opt-shadow-price` 应用到扰动 $h(\mathbf{x}) = \mathbf{a}^\top\mathbf{x} - b = v$，它把超平面移到 $b + v$。这就解释了我们在那一节数值上观察到的增加 $0.02 = 0.2 \cdot 0.1$。

### 权重衰减与范数约束（Weight Decay and Norm Constraints）
:label:`subsec_mdl-weight-decay-duality`

在深度学习里，我们经常要么通过给训练损失 $\ell(\mathbf{w})$ 加上权重衰减（:numref:`sec_weight_decay`），要么通过对权重施加硬范数约束，来控制模型复杂度。沿用本书的约定，这两个问题是

$$
\min_{\mathbf{w}}\; \ell(\mathbf{w}) + \frac{\lambda}{2} \|\mathbf{w}\|^2
\qquad \textrm{and} \qquad
\min_{\mathbf{w}}\; \ell(\mathbf{w}) \quad \textrm{subject to} \quad \tfrac12\|\mathbf{w}\|^2 \le \tfrac12 r^2 .
$$

在惩罚问题的一个驻点（stationary point）处，$\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$。对约束问题，为 $g(\mathbf{w}) = \tfrac12\|\mathbf{w}\|^2 - \tfrac12 r^2$ 引入一个乘子 $\lambda \ge 0$，产生 KKT 驻点条件 $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$：完全相同的方程，权重衰减系数扮演拉格朗日乘子的角色。

当损失 $\ell$ 是*凸*的时，这一等价在两个方向上都成立。从惩罚走到约束，设 $\mathbf{w}_\lambda$ 极小化惩罚目标，并选取范数预算 $r = \|\mathbf{w}_\lambda\|$。则 $\mathbf{w}_\lambda$ 可行，约束是起作用的（满足互补松弛），并且 KKT 驻点条件自动成立。因为 KKT 条件对凸问题是充分的（:numref:`subsec_mdl-kkt-conditions`），$\mathbf{w}_\lambda$ 解出约束问题。

从约束走到惩罚，取任何预算 $r > 0$。原点 $\mathbf{w} = \mathbf{0}$ 是严格可行的，因此 Slater 条件成立。若约束极小值在 $\mathbf{w}^\star$ 处被达到，KKT 必要性给出一个乘子 $\lambda^\star(r) \ge 0$，并且 $\mathbf{w}^\star$ 极小化凸的惩罚目标 $\ell(\mathbf{w}) + \tfrac{\lambda^\star}{2}\|\mathbf{w}\|^2$。每当 $\lambda^\star > 0$ 时，二次项使这一目标严格凸，因此 $\mathbf{w}^\star$ 是它唯一的极小值点；当预算松弛时，$\lambda^\star = 0$，惩罚问题退化为无正则化的极小化。由影子价格命题，$\lambda^\star(r) = -\partial p^\star / \partial(\tfrac12 r^2)$：权重衰减系数是每单位半平方范数所带来的训练损失边际减少。

事实上，两个方向都不特别依赖 $\ell_2$ 范数。把 $\tfrac12\|\mathbf{w}\|^2$ 换成任何凸惩罚 $\Omega(\mathbf{w})$，例如套索（lasso）里所用的 $\ell_1$ 范数 $\|\mathbf{w}\|_1$（:numref:`subsec_mdl-proximal-operators`）。$\ell + \lambda\Omega$ 的任何极小值点 $\mathbf{w}_\lambda$ 都解出预算为 $\Omega(\mathbf{w}) \le \Omega(\mathbf{w}_\lambda)$ 的约束问题，因为该预算之内的每一个 $\mathbf{w}$ 都满足 $\ell(\mathbf{w}) \ge \ell(\mathbf{w}_\lambda) + \lambda\,(\Omega(\mathbf{w}_\lambda) - \Omega(\mathbf{w})) \ge \ell(\mathbf{w}_\lambda)$。反过来，对凸的 $\ell$ 以及任何严格高于 $\inf \Omega$ 的预算，Slater 条件成立，并且鞍点命题保证任何约束极小值点也极小化 $\ell + \lambda^\star\Omega$。

然而，$\ell$ 的凸性对完全等价是必不可少的。对一个非凸损失，一个惩罚驻点仍然是匹配约束问题的一个 KKT 点，但全局解集可以不同，并且某些范数预算可能无法被*任何*惩罚权重 $\lambda$ 达到（练习 :exref:`ex_mdl-lagrangian-duality-penalty-nonconvex`）。

值得注意同一二次项的第三种解释。对带有噪声方差 $\sigma^2$ 的平方损失，以及权重上的各向同性高斯先验 $\mathcal{N}(\mathbf{0}, \tau^2\mathbf{I})$，带 $\lambda = \sigma^2/\tau^2$ 的惩罚 $\tfrac\lambda2\|\mathbf{w}\|^2$ 是负对数先验，相差一个常数与一个整体尺度（:numref:`sec_mdl-maximum_likelihood`）。因此单独一个数 $\lambda$ 可以按三种方式来读：作为权重衰减系数，作为范数预算的拉格朗日乘子，以及作为噪声方差与先验方差之比。

让我们数值上验证这一等价。对随机数据上的凸最小二乘（least squares）损失 $\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2$，我们经由 $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ 以闭式（closed form）解出惩罚问题，置 $r = \|\mathbf{w}_\lambda\|$，然后用步长 $1/\lambda_{\max}(\mathbf{A}^\top\mathbf{A})$ 的投影梯度下降（projected gradient descent, PGD）解约束问题，通过裁剪投影到 $r$ 球上。约束求解器是否恢复相同的权重，并且由驻点条件算出的乘子——把 $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$ 与 $\mathbf{w}$ 作内积（inner product）得到 $\lambda = -\mathbf{w}^\top\nabla\ell(\mathbf{w}) / r^2$——是否与 $\lambda$ 相符？

```{.python .input #constrained-weight-decay}
rng = np.random.default_rng()
A, b = rng.normal(size=(30, 5)), rng.normal(size=30)
grad = lambda w: A.T @ (A @ w - b)                    # gradient of 1/2 |Aw - b|^2
step = 1.0 / np.linalg.eigvalsh(A.T @ A).max()        # 1 / lambda_max(A^T A)
print(' lambda   r = |w_pen|   |w_con - w_pen|   recovered multiplier')
for lam in [0.1, 1.0, 10.0]:
    w_pen = np.linalg.solve(A.T @ A + lam * np.eye(5), A.T @ b)  # penalty form
    r = np.linalg.norm(w_pen)                         # its norm becomes the budget
    w = np.zeros(5)                                   # constraint form: PGD
    for _ in range(5000):
        w -= step * grad(w)
        w *= min(1.0, r / np.linalg.norm(w))          # project onto the r-ball
    lam_rec = -(w @ grad(w)) / r ** 2                 # KKT: grad l + lam w = 0
    print(f'{lam:7.2f}  {r:10.4f}  {np.linalg.norm(w - w_pen):15.2e}  {lam_rec:20.6f}')
```

在每一行，约束解与惩罚解相符到机器精度（machine precision），并且由驻点条件恢复的乘子与 $\lambda$ 相符到全部六位打印小数（精确的预算 $r$ 随随机抽取而变）。惩罚与约束只是同一条解路径的两种参数化，拉格朗日乘子在它们之间翻译。

## 凸共轭（The Convex Conjugate）
:label:`subsec_mdl-convex-conjugate`

求对偶函数 $q$ 的值，通常需要对乘子的每一个选择求解一次新的无约束极小化。然而当约束是线性的时，我们可以把共享的工作提出来，一劳永逸地做那次极小化。对约束 $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$，拉格朗日函数是 $f(\mathbf{x}) + \boldsymbol{\lambda}^\top(\mathbf{A}\mathbf{x} - \mathbf{b})$，因此

$$
q(\boldsymbol{\lambda}) = \inf_{\mathbf{x}} \bigl[ f(\mathbf{x}) + (\mathbf{A}^\top\boldsymbol{\lambda})^\top \mathbf{x} \bigr] - \mathbf{b}^\top \boldsymbol{\lambda}.
$$

注意下确界依赖于 $f$ 以及单独一个向量 $\mathbf{A}^\top\boldsymbol{\lambda}$，而不分别依赖于 $\mathbf{A}$ 或 $\mathbf{b}$。如果我们为每一个常见目标 $f$ 计算一次 $\inf_{\mathbf{x}} [f(\mathbf{x}) - \mathbf{y}^\top\mathbf{x}]$ 作为 $\mathbf{y}$ 的函数，那么带目标 $f$ 的*任何*线性约束问题的对偶，都可以直接从一张查找表读出。那张查找表就是凸共轭。

### 支撑线（Supporting Lines）

从一维开始，取 $f(x) = \tfrac12 x^2$ 并选取斜率 $y = 2$。哪些斜率为 $2$ 的直线 $t = 2x + c$ 处处停留在抛物线上或下方？我们需要对所有 $x$ 有 $2x + c \le \tfrac12 x^2$，这意味着 $c \le \min_x (\tfrac12 x^2 - 2x) = -2$，在 $x = 2$ 处达到。最高的这样一条直线 $t = 2x - 2$，在 $(2, 2)$ 处与抛物线相切，那里 $f'(2) = 2$。把一条斜率为 $2$ 的直线降低直到它触及图像，使它的竖直截距落在 $-2$，而数 $\max_x (2x - \tfrac12 x^2) = 2$ 是那个截距的相反数，如 :numref:`fig_mdl-opt-conjugate-intercept`(a) 所示。

![作为支撑线的凸共轭。(a) 对 $f(x)=\tfrac12x^2$ 与斜率 $2$，把斜率为 $2$ 的虚线降低直到它触及图像，落在 $x=2$、截距 $-2$，给出 $f^*(2)=2$。(b) 对 $f(x)=|x|$，斜率为 $\tfrac12$ 的直线在原点以截距 $0$ 支撑图像，而斜率为 $2$ 的直线对每一个截距都比 $|x|$ 爬升得更快，给出 $f^*(\tfrac12)=0$ 与 $f^*(2)=+\infty$。因此，共轭恰好对那些容许图像下方一条支撑线的斜率是有限的。](../img/mdl-opt-conjugate-intercept.svg)
:label:`fig_mdl-opt-conjugate-intercept`

函数 $f : \mathbb{R}^n \to \mathbb{R} \cup \{+\infty\}$ 的**凸共轭**（也称为 Fenchel–Legendre 变换（Fenchel–Legendre transform））记录每一个斜率向量 $\mathbf{y}$ 的这一负截距（我们对共轭用星号 $*$，对最优用星号 $\star$）：

$$
f^*(\mathbf{y}) \;=\; \sup_{\mathbf{x}} \;\left( \mathbf{y}^\top \mathbf{x} - f(\mathbf{x}) \right).
$$
:eqlabel:`eq_mdl-opt-conjugate`

用几何语言来说，$f^*(\mathbf{y})$ 是斜率为 $\mathbf{y}$、处处位于 $f$ 图像下方的最高仿射函数的竖直截距的相反数。共轭并不用 $f$ 的点值来描述 $f$，而是用它的一族支撑线来描述 $f$。对 $f(x) = \tfrac12 x^2$ 与任何斜率 $y$，上确界在 $x = y$ 处达到，给出 $f^*(y) = \tfrac12 y^2$：二次函数是它自己的共轭。

允许 $f$ 取值 $+\infty$，是编码受限定义域的一种方便方式：$f(\mathbf{x}) = +\infty$ 的点从不对上确界有贡献，而这样一个扩展值函数的凸性，就意味着它的上方图（epigraph）的凸性。

上确界本身也可以是 $+\infty$。取 $f(x) = |x|$ 与斜率 $y = 2$。对 $x > 0$，$2x - |x| = x$ 无界增长：无论截距多低，斜率为 $2$ 的直线都不能停留在 V 形图像之下。另一方面，每当 $|y| \le 1$ 时，$yx - |x| \le 0$，在 $x = 0$ 处取等，因此过原点、斜率为 $y$ 的直线支撑图像。因此对 $|y| \le 1$ 有 $f^*(y) = 0$，否则 $f^*(y) = +\infty$（:numref:`fig_mdl-opt-conjugate-intercept`(b)）。换句话说，绝对值的共轭是区间 $[-1, 1]$ 的*指示函数*（indicator function）——在集合内部等于 $0$、在外部等于 $+\infty$ 的函数。

两条直接性质立刻从 :eqref:`eq_mdl-opt-conjugate` 得出。第一，$f^*$ *总是*凸的，无论 $f$ 是否凸。对每一个固定的 $\mathbf{x}$，表达式 $\mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ 在 $\mathbf{y}$ 上是仿射的，而仿射函数的逐点上确界是凸的，因为它的上方图是它们上方半空间的交（这恰好是使 $q$ 凹的那个论证的镜像）。

第二，因为 $f^*(\mathbf{y})$ 是对所有 $\mathbf{x}$ 的上确界，对每一个 $\mathbf{x}$ 与 $\mathbf{y}$ 我们有 $f^*(\mathbf{y}) \ge \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$。重新整理得到 **Fenchel–Young 不等式**（Fenchel–Young inequality），

$$
\mathbf{y}^\top \mathbf{x} \;\le\; f(\mathbf{x}) + f^*(\mathbf{y})
\qquad \textrm{for all } \mathbf{x}, \mathbf{y}.
$$
:eqlabel:`eq_mdl-opt-fenchel-young`

等号成立当且仅当 $\mathbf{x}$ 达到 :eqref:`eq_mdl-opt-conjugate` 中的上确界。当 $f$ 凸且可微时，这恰好发生在 $\mathbf{y} = \nabla f(\mathbf{x})$ 时，因为此时 $\mathbf{x} \mapsto \mathbf{y}^\top\mathbf{x} - f(\mathbf{x})$ 是凹的，并在其梯度消失处被极大化。凸性在这里要紧：非凸双阱（double well） $\phi_0(x) = (x^2 - 1)^2$ 有 $\phi_0'(0) = 0$，然而 $\phi_0^*(0) = -\min \phi_0 = 0$ 且 $\phi_0(0) + \phi_0^*(0) = 1 > 0$，因为 $x = 0$ 是一个局部极大值，而不是一条水平线从下方支撑图像的点。对自共轭对 $\tfrac12\|\mathbf{x}\|^2$，Fenchel–Young 退化为熟悉的不等式 $\mathbf{y}^\top\mathbf{x} \le \tfrac12\|\mathbf{x}\|^2 + \tfrac12\|\mathbf{y}\|^2$。

转到共轭会丢失任何信息吗？对任何*正常*（proper）（从不取 $-\infty$ 且不恒等于 $+\infty$）并且*闭*（closed）（其上方图是闭集）的凸函数 $f$，它的支撑线完全决定图像，再取一次共轭就恢复 $f$：$f^{**} = f$ :cite:`Rockafellar.1970`。当 $f$ 非凸（并且至少被一条仿射函数从下方界住）时，$f^{**}$ 是位于 $f$ 下方的最紧闭凸函数——它的凸包络（convex envelope）（练习 :exref:`ex_mdl-convexity-conjugate-pairs`d）。

下面是本节及其练习所用的四对共轭：

- $\tfrac12\|\mathbf{x}\|^2$ 与 $\tfrac12\|\mathbf{y}\|^2$，自共轭对；
- 对 $\mathbf{A} \succ 0$，$\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 与 $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$（在 $\mathbf{x} = \mathbf{A}^{-1}\mathbf{y}$ 处达到）；
- 对 $y > 0$，$e^x$ 与 $y \log y - y$，在 $y = 0$ 处取值 $0$，对 $y < 0$ 取值 $+\infty$（在 $x = \log y$ 处达到，因此例如 $f^*(1) = -1$ 且 $f^*(e) = 0$）；
- $\lambda\|\mathbf{x}\|_1$ 与盒子 $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le \lambda\}$ 的指示函数，即上面绝对值的向量版本。

### 线性约束问题的对偶（Duals of Linearly Constrained Problems）

现在回到当初引出共轭的线性约束问题：在 $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$ 的约束下极小化 $f(\mathbf{x})$。从下确界里提出一个负号，直接把它变成定义 $f^*$ 的上确界：

$$
\begin{aligned}
q(\boldsymbol{\lambda})
&= \inf_{\mathbf{x}} \left[ f(\mathbf{x}) + (\mathbf{A}^\top\boldsymbol{\lambda})^\top\mathbf{x} \right] - \mathbf{b}^\top\boldsymbol{\lambda} \\
&= -\sup_{\mathbf{x}} \left[ (-\mathbf{A}^\top\boldsymbol{\lambda})^\top\mathbf{x} - f(\mathbf{x}) \right] - \mathbf{b}^\top\boldsymbol{\lambda} \\
&= -f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}.
\end{aligned}
$$
:eqlabel:`eq_mdl-opt-dual-conjugate`

对等式约束 $\mathbf{A}\mathbf{x} = \mathbf{b}$，完全相同的三行给出 $q(\boldsymbol{\nu}) = -f^*(-\mathbf{A}^\top\boldsymbol{\nu}) - \mathbf{b}^\top\boldsymbol{\nu}$，其中 $\boldsymbol{\nu}$ 的符号不受约束。注意这给出了 $q$ 为何是凹的第二种解释：$f^*$ 是凸的，它的自变量在 $\boldsymbol{\lambda}$ 上是线性的，而负号把凸性翻成凹性。

让我们在尽可能小的例子上试用 :eqref:`eq_mdl-opt-dual-conjugate`：在一个半平面里找离原点最近的点，$\min_{\mathbf{x}} \tfrac12\|\mathbf{x}\|^2$，约束为 $\mathbf{a}^\top\mathbf{x} \le b$，其中 $\mathbf{a} = (1, 2)$ 且 $b = -1$。因为原点违反约束（$\mathbf{a}^\top\mathbf{0} = 0 > -1$），约束必须在最优处起作用。把 $f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|^2$ 与 $\|\mathbf{a}\|^2 = 5$ 代入 :eqref:`eq_mdl-opt-dual-conjugate`，一步得到对偶函数：

$$
q(\lambda) = -\tfrac12 \lambda^2 \|\mathbf{a}\|^2 - b\lambda = \lambda - \tfrac52 \lambda^2 .
$$

置 $q'(\lambda) = 1 - 5\lambda = 0$ 得到 $\lambda^\star = \tfrac15$ 与 $d^\star = \tfrac15 - \tfrac1{10} = \tfrac1{10}$。在 $\lambda^\star$ 处拉格朗日函数的极小值点，是达到共轭上确界的点，$\mathbf{x} = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$。直接检验，$\mathbf{a}^\top\mathbf{x} = -1 = b$ 且 $f(\mathbf{x}) = \tfrac12(0.04 + 0.16) = \tfrac1{10} = d^\star$，因此弱对偶认证 $\mathbf{x}$ 是最优的。这与 :numref:`subsec_mdl-closest-point` 的投影（projection）公式 $(b / \|\mathbf{a}\|^2)\,\mathbf{a}$ 相符，这里是对另一个超平面得到的——并且原问题有两个变量，对偶只有一个，一行就落下。

### 对数和指数与熵（Log-Sum-Exp and Entropy）

贯穿深度学习，softmax 通过取指数并归一化，把原始得分转换成概率。为什么是指数，而不是某个别的正函数？对数和指数（log-sum-exp）函数 $\mathrm{lse}(\mathbf{x}) = \log \sum_i e^{x_i}$ 的共轭给出一个干净的答案。令 $\Delta = \{\mathbf{p} : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$ 表示概率单纯形（probability simplex），并令 $H(\mathbf{p}) = -\sum_i p_i \log p_i$ 为 Shannon 熵（entropy）。

要计算 $\mathrm{lse}^*(\mathbf{p}) = \sup_{\mathbf{x}} \bigl(\mathbf{p}^\top\mathbf{x} - \mathrm{lse}(\mathbf{x})\bigr)$，先检查上确界何时可以有限。若任何坐标 $p_i$ 为负，把 $x_i \to -\infty$ 会把 $\mathbf{p}^\top\mathbf{x}$ 驱动到 $+\infty$，而 $\mathrm{lse}(\mathbf{x})$ 保持有界，因此上确界是 $+\infty$。若 $\mathbf{1}^\top\mathbf{p} \neq 1$，把所有坐标平移一个常数 $\mathbf{x} = c\mathbf{1}$ 给出 $c(\mathbf{1}^\top\mathbf{p} - 1) - \log n$（因为 $\mathrm{lse}(c\mathbf{1}) = c + \log n$），当 $c \to \pm\infty$ 时它再次爆炸。因此 $\mathrm{lse}^*(\mathbf{p})$ 只在概率单纯形 $\Delta$ 上有限。

对 $\Delta$ 内部的 $\mathbf{p}$（所有 $p_i > 0$），把关于 $\mathbf{x}$ 的梯度置为零给出 $\mathrm{softmax}(\mathbf{x}) = \mathbf{p}$，它由 $\mathbf{x} = \log\mathbf{p}$（相差一个可加常数）解出，得到值 $\sum_i p_i \log p_i$。若 $\mathbf{p}$ 位于 $\Delta$ 的边界上、某些 $p_i = 0$，则不存在有限的极大值点，因为 softmax 的输出总是严格为正；尽管如此，把那些坐标 $x_i \to -\infty$ 会逼近同一值，因此在标准约定 $0 \log 0 = 0$ 下，公式连续地延拓到整个 $\Delta$。因为 $\mathrm{lse}$ 凸且处处有限，$\mathrm{lse}^{**} = \mathrm{lse}$，给出共轭对

$$
\begin{aligned}
\mathrm{lse}^*(\mathbf{p}) &=
\begin{cases}
\sum_i p_i \log p_i = -H(\mathbf{p}), & \mathbf{p} \in \Delta, \\
+\infty, & \textrm{otherwise,}
\end{cases} \\
\mathrm{lse}(\mathbf{x}) &= \max_{\mathbf{p} \in \Delta} \left( \mathbf{p}^\top \mathbf{x} + H(\mathbf{p}) \right) \quad \textrm{(dually)}.
\end{aligned}
$$
:eqlabel:`eq_mdl-opt-lse-entropy`

用文字读 :eqref:`eq_mdl-opt-lse-entropy` 的第二行：对数和指数是在 $n$ 个结果上的所有分布中，期望得分 $\mathbf{p}^\top\mathbf{x}$ 加上熵奖励 $H(\mathbf{p})$ 的最大值。哪个分布达到这一最大值？由 Fenchel–Young 的等号条件，它是 $\mathbf{p} = \nabla\mathrm{lse}(\mathbf{x})$，其第 $i$ 个分量是 $\partial\,\mathrm{lse}/\partial x_i = e^{x_i} / \sum_j e^{x_j}$——恰好是 softmax（其海森矩阵我们在 :numref:`sec_mdl-convexity` 中算过）。换一种说法，在达到同一期望得分 $\mathbf{p}^\top\mathbf{x}$ 的所有分布中，softmax 是熵最大的那个，这与 :numref:`subsec_mdl-max-entropy-derivation` 的最大熵推导相符（并且练习 :exref:`ex_mdl-lagrangian-duality-max-entropy` 从那条约束一侧导出 softmax）。没有熵项时，在 $\Delta$ 上极大化 $\mathbf{p}^\top\mathbf{x}$ 把全部质量放在 $\arg\max_i x_i$ 上；加上熵把那种硬选择软化成一个光滑的概率分布。完全相同的共轭构造，应用到一个 $f$-散度（$f$-divergence）的凸生成元上，产生用来训练 $f$-GAN 的变分界（:numref:`sec_mdl-f-gan-dual`）。

## 工作例子（Worked Examples）
:label:`subsec_mdl-worked-duals`

我们现在走过三个例子，突出对偶在实践中揭示了什么。在支持向量机里，互补松弛把解集中在少数几个数据点上，而对偶只通过内积暴露数据。在注水里，拉格朗日乘子带着可触摸的工程单位——每单位功率的通信速率。最后，一个一维非凸问题展示凸性所防止的严格对偶间隙。

### 支持向量机对偶（The Support Vector Machine Dual）
:label:`subsec_mdl-svm-dual`

给定线性可分（linearly separable）的训练数据 $(\mathbf{x}_i, y_i)$，标签 $y_i \in \{\pm 1\}$，支持向量机 :cite:`Boser.Guyon.Vapnik.1992` 寻求间隔（margin）尽可能宽的分离超平面 $\mathbf{w}^\top\mathbf{x} + b = 0$。它的原问题是

$$
\min_{\mathbf{w}, b}\; \tfrac12 \|\mathbf{w}\|^2
\quad \textrm{subject to} \quad y_i\,(\mathbf{w}^\top \mathbf{x}_i + b) \ge 1, \;\; i = 1, \ldots, n.
$$
:eqlabel:`eq_mdl-opt-svm-primal`

因为从点 $\mathbf{x}$ 到超平面的距离是 $|\mathbf{w}^\top\mathbf{x} + b| / \|\mathbf{w}\|$（:numref:`sec_mdl-geometry-linear-algebraic-ops`），两条间隔超平面 $\mathbf{w}^\top\mathbf{x} + b = \pm 1$ 位于决策边界（decision boundary）两侧距离 $1/\|\mathbf{w}\|$ 处，或者说相距 $2/\|\mathbf{w}\|$。因此极小化 $\tfrac12\|\mathbf{w}\|^2$ 就极大化间隔。这是一个凸二次规划（quadratic program），每个训练点一条仿射不等式。因为约束是仿射的，Slater 条件只需要一个可行点——我们通过把任何分离的 $(\mathbf{w}, b)$ 重新缩放，直到每一个点的间隔至少为 $1$，来得到它。因此强对偶得到保证。

为每一条约束引入一个非负乘子 $\alpha_i \ge 0$，并形成拉格朗日函数，

$$
\mathcal{L}(\mathbf{w}, b, \boldsymbol{\alpha})
= \tfrac12\|\mathbf{w}\|^2 + \sum_i \alpha_i \left(1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)\right).
$$

要计算对偶函数 $q(\boldsymbol{\alpha}) = \inf_{\mathbf{w}, b} \mathcal{L}$，首先注意 $\mathcal{L}$ 在未加惩罚的偏移 $b$ 上是仿射的，系数为 $-\sum_i \alpha_i y_i$。除非那个系数消失，把 $b \to \pm\infty$ 会把 $\mathcal{L}$ 驱动到 $-\infty$，因此每当 $\sum_i \alpha_i y_i \neq 0$ 时 $q(\boldsymbol{\alpha}) = -\infty$。这里我们看到 :eqref:`eq_mdl-opt-dual-function` 的有效定义域在起作用：有限性条件 $\sum_i \alpha_i y_i = 0$ 成为对偶里的一条显式等式约束。在这一定义域上，$b$ 项消失，留下一个在 $\mathbf{w}$ 上严格凸的二次函数，其唯一最小值出现在 $\nabla_{\mathbf{w}} \mathcal{L} = \mathbf{0}$ 处：

$$
\mathbf{w} = \sum_i \alpha_i y_i\, \mathbf{x}_i,
\qquad\textrm{on the domain}\qquad
\sum_i \alpha_i y_i = 0.
$$

因此最优权重向量是训练输入的线性组合，由它们的乘子加权。把这一表达式代回 $\mathcal{L}$，得到 **SVM 对偶**：

$$
\max_{\boldsymbol{\alpha} \succeq 0,\ \sum_i \alpha_i y_i = 0}\;\;
\sum_i \alpha_i \;-\; \tfrac12 \sum_{i,j} \alpha_i \alpha_j\, y_i y_j\, \mathbf{x}_i^\top \mathbf{x}_j.
$$
:eqlabel:`eq_mdl-opt-svm-dual`

在我们甚至选定求解器之前，就有两个引人注目的后果。第一，互补松弛 $\alpha_i (1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)) = 0$ 告诉我们，任何 $\alpha_i > 0$ 的点必须满足 $y_i(\mathbf{w}^\top\mathbf{x}_i + b) = 1$，恰好落在其中一条间隔超平面上。这些点是**支持向量**（support vector）。在 :numref:`fig_mdl-opt-svm-margin` 里，它们只能在四个被圈出的点之中。它们的约束是起作用的，并且它们的法向平衡 $\nabla f$，正如 :numref:`fig_mdl-opt-kkt-active-set` 那样，而每一个 $\alpha_i = 0$ 的点则完全从 $\mathbf{w}$ 里掉出去。第二，训练输入进入 :eqref:`eq_mdl-opt-svm-dual` 只通过内积 $\mathbf{x}_i^\top\mathbf{x}_j$。把那些内积换成核（kernel）函数 $k(\mathbf{x}_i, \mathbf{x}_j)$，立刻得到一个非线性分类器——这是原问题表述所隐藏的结构。

![下面代码单元所用八个点的最大间隔分离。实线是决策边界 $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = 0$，其中 $\mathbf{w}^\star = (\tfrac47, \tfrac47)$ 且 $b^\star = -\tfrac37$。虚线是间隔超平面 $\mathbf{w}^{\star\top}\mathbf{x} + b^\star = \pm 1$，相距 $2/\|\mathbf{w}^\star\|$。只有四个被圈出的点——它们位于一条间隔超平面上——才能携带 $\alpha_i > 0$。](../img/mdl-opt-svm-margin.svg)
:label:`fig_mdl-opt-svm-margin`

注意等式约束 $\sum_i \alpha_i y_i = 0$ 之所以出现，仅仅因为未加惩罚的偏移 $b$ 使拉格朗日函数在一个方向上保持仿射。为了使对偶可行集像非负卦限（nonnegative orthant）那样简单（那里投影只是把负分量裁到零），我们在代码里求解一个密切相关的变体，把偏移折进权重：给每一个输入附加一个常数特征 $\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$，置 $\tilde{\mathbf{w}} = (\mathbf{w}, b)$，并在 $y_i \tilde{\mathbf{w}}^\top \tilde{\mathbf{x}}_i \ge 1$ 的约束下极小化 $\tfrac12\|\tilde{\mathbf{w}}\|^2$。因为这一变体也惩罚 $b$，它的决策边界可以与 :eqref:`eq_mdl-opt-svm-primal` 略有不同；作为回报，它的拉格朗日函数在每一个原变量上都严格凸，消去了等式约束。定义 $\mathbf{Q}_{ij} = y_i y_j \tilde{\mathbf{x}}_i^\top \tilde{\mathbf{x}}_j$，对偶变成

$$
\max_{\boldsymbol{\alpha} \succeq 0}\;\; \mathbf{1}^\top \boldsymbol{\alpha} - \tfrac12 \boldsymbol{\alpha}^\top \mathbf{Q}\, \boldsymbol{\alpha},
$$
:eqlabel:`eq_mdl-opt-svm-dual-folded`

非负卦限上的一个凹二次函数。应用投影梯度上升（projected gradient ascent）——把 :numref:`subsec_mdl-projected-gd` 的更新翻转步的符号——用安全步长 $\eta = 1/\lambda_{\max}(\mathbf{Q})$ 迭代 $\boldsymbol{\alpha} \leftarrow \max(\mathbf{0},\, \boldsymbol{\alpha} + \eta\,(\mathbf{1} - \mathbf{Q}\boldsymbol{\alpha}))$。让我们在平面上的八个点上运行这一上升，并检验三项预测：恢复的超平面是否分离数据，所有正乘子是否坐落在间隔为 $1$ 的点上，以及对偶值是否与原值相符？

```{.python .input #constrained-svm-dual}
X = np.array([[1.0, 1.5], [2.0, 0.5], [2.5, 2.0], [1.5, 3.0],
              [-1.0, -0.5], [-2.0, 1.0], [-1.5, -2.0], [0.5, -1.5]])
y = np.array([1.0, 1.0, 1.0, 1.0, -1.0, -1.0, -1.0, -1.0])
Xa = np.hstack([X, np.ones((len(X), 1))])     # fold the offset b into w
G = y[:, None] * Xa                           # rows y_i x~_i
Q = G @ G.T                                   # Q_ij = y_i y_j x~_i^T x~_j
alpha = np.zeros(len(X))
eta = 1.0 / np.linalg.eigvalsh(Q).max()       # 1 / lambda_max(Q)
for _ in range(5000):                         # projected gradient ascent
    alpha = np.maximum(0.0, alpha + eta * (1.0 - Q @ alpha))
w = G.T @ alpha                               # w~* = sum_i alpha_i y_i x~_i
margins = y * (Xa @ w)
dual, primal = alpha.sum() - 0.5 * alpha @ Q @ alpha, 0.5 * w @ w
print('alpha* =', alpha.round(4))
print('rank of Q =', np.linalg.matrix_rank(Q), '  multipliers > 0:', int((alpha > 1e-8).sum()))
print('w* =', w[:2].round(4), ' b* =', w[2].round(4),
      ' separates data:', bool((np.sign(Xa @ w) == y).all()))
print('margins y_i (w^T x_i + b) =', margins.round(4))
print(f'primal = {primal:.6f}, dual = {dual:.6f}, gap = {abs(primal - dual):.1e}, '
      f'comp. slack = {np.abs(alpha * (margins - 1.0)).max():.1e}')
```

三项预测全部成立。四个乘子为正，并且恰好那四个点坐落在间隔 $1$ 处；另外四个的间隔介于 $1.29$ 与 $2.43$ 之间，且 $\alpha_i = 0$。打印出的数字与精确解 $\tilde{\mathbf{w}}^\star = (\tfrac47, \tfrac47, -\tfrac37)$ 相符——也就是 $\mathbf{w}^\star = (\tfrac47, \tfrac47)$ 与 $b^\star = -\tfrac37$——并且 $p^\star = d^\star = \tfrac{41}{98} \approx 0.418367$，对偶间隙接近 $10^{-16}$。（原值与对偶值相等也直接由最优处的恒等式 $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$ 得出；见练习 :exref:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`a。）

打印结果也突出了关于解释对偶解的一处微妙。因为原目标 $\tfrac12\|\tilde{\mathbf{w}}\|^2$ 严格凸，原最优 $\tilde{\mathbf{w}}^\star$ 是唯一的。对偶最优 $\boldsymbol{\alpha}^\star$ *并不*唯一。这里 $\mathbf{Q} = \mathbf{G}\mathbf{G}^\top$，其中 $\mathbf{G}$ 是以 $y_i\tilde{\mathbf{x}}_i^\top$ 为行的 $8 \times 3$ 矩阵，因此 $\mathbf{Q}$ 的秩至多为 $3$。因为四个支持向量对应于 $\mathbb{R}^3$ 中的四个向量，它们线性相关：存在一个支撑在那四个指标上的非零向量 $\mathbf{d}$，使得 $\mathbf{G}^\top\mathbf{d} = \mathbf{0}$。沿 $\mathbf{d}$ 移动 $\boldsymbol{\alpha}^\star$ 使二次项不变（因为 $\mathbf{Q}\mathbf{d} = \mathbf{0}$），并且也使线性项不变，因为每一个支持向量的间隔都是 $1$：$\mathbf{1}^\top\mathbf{d} = \sum_i d_i\, y_i\tilde{\mathbf{w}}^{\star\top}\tilde{\mathbf{x}}_i = \tilde{\mathbf{w}}^{\star\top}\mathbf{G}^\top\mathbf{d} = 0$。因此一整条乘子向量的线段都是最优的，它们全都给出相同的 $\tilde{\mathbf{w}}^\star$ 与相同的对偶值；从 $\mathbf{0}$ 出发的投影上升只是返回那条线段上的一个点。在线段的每一个端点，四个间隔为 $1$ 的点中有一个实际上有 $\alpha_i = 0$（练习 :exref:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`c）。记住互补松弛只朝一个方向走：$\alpha_i > 0$ 保证间隔为 $1$，但间隔为 $1$ 并不迫使 $\alpha_i > 0$。

### 注水（Water-Filling）

我们的第二个工作例子既有闭式解，又有一幅难忘的物理图像。假设一台发射机必须把总功率预算 $P$ 分配到 $n$ 条独立的通信信道上。信道 $i$ 有背景噪声功率 $N_i > 0$，给它分配功率 $P_i \ge 0$ 产生传输速率 $\log(1 + P_i / N_i)$ 奈特（nat）每次使用 :cite:`Cover.Thomas.1999`。（Cover 与 Thomas 对实高斯信道包含一个因子 $\tfrac12$，它重新缩放下面的拉格朗日乘子，而不改变最优分配。）为了极大化总速率，我们求解

$$
\max_{\mathbf{P}}\; U(\mathbf{P}) = \sum_{i=1}^n \log\left(1 + \frac{P_i}{N_i}\right)
\quad \textrm{subject to} \quad P_i \ge 0, \;\; \sum_i P_i = P.
$$
:eqlabel:`eq_mdl-opt-waterfilling`

极大化凹函数 $U$ 等价于在仿射约束下极小化凸函数 $-U$。因为存在一个严格为正的可行分配，Slater 条件成立，并且 KKT 条件既必要又充分。为预算等式 $\sum_i P_i - P = 0$ 引入一个乘子 $\nu$，并为非负约束 $-P_i \le 0$ 引入乘子 $\lambda_i \ge 0$，$-U$ 的拉格朗日函数的驻点条件读作

$$
\frac{1}{N_i + P_i} = \nu - \lambda_i .
$$

现在读出两种情形。每当信道 $i$ 收到正功率（$P_i > 0$）时，互补松弛迫使 $\lambda_i = 0$，因此 $N_i + P_i = 1/\nu$：每一条活跃信道最终都处在完全相同的总水平 $1/\nu$。每当信道 $i$ 收不到功率（$P_i = 0$）时，对偶可行性 $\lambda_i = \nu - 1/N_i \ge 0$ 要求 $N_i \ge 1/\nu$。把这一公共阈值写成 $\theta = 1/\nu$，最优分配取紧凑形式

$$
P_i^\star = \max(\theta - N_i,\, 0),
\qquad \textrm{with } \theta \textrm{ set by } \sum_i \max(\theta - N_i,\, 0) = P.
$$

这就是经典的**注水**规则。把每一条信道想象成一个盆，其底部位于高度 $N_i$，并把体积 $P$ 的水倒进这些盆的集合。如 :numref:`fig_mdl-opt-water-filling` 所示，水安定到一个均匀的水面高度 $\theta$，把最多的功率倒进最安静的信道，并使任何底部超过 $\theta$ 的盆完全干燥。因为 $\sum_i \max(\theta - N_i, 0)$ 连续、分段线性、对 $\theta \le \min_i N_i$ 为零，并且对 $\theta > \min_i N_i$ 严格递增，任何预算 $P > 0$ 都决定一个唯一的水位 $\theta$，二分法（bisection）毫不费力地找到它。（:numref:`subsec_mdl-projected-gd` 中的单纯形投影有同样的阈值结构，只是反过来：从每一个坐标减去一个公共水平，并在零处裁剪。）

![下面代码单元中噪声底与预算的注水：把 $P=3$ 单位功率倒进底部在 $N_i$ 的盆里，把三条最安静的信道填到公共水平 $\theta=1/\nu^\star\approx1.43$，给每一条分配 $P_i^\star=\theta-N_i$，而底部高于 $\theta$ 的两个盆什么也得不到，正如互补松弛所要求的。](../img/mdl-opt-water-filling.svg)
:label:`fig_mdl-opt-water-filling`

影子价格命题立刻给 $\nu^\star$ 一个工程含义。因为极大化 $U$ 就是极小化 $-U$，把预算从 $P$ 放松到 $P + v$ 以速率 $-\nu^\star$ 改变 $-U^\star$，因此 $\mathrm{d}U^\star / \mathrm{d}P = \nu^\star = 1/\theta$：最优乘子是每单位额外功率所获得的额外通信速率。让我们计算五条信道的注水分配，并在 $P \pm 10^{-4}$ 处用有限差分对照这一影子价格预测。

```{.python .input #constrained-water-filling}
N = np.array([0.1, 0.4, 0.8, 1.6, 2.5])       # channel noise levels
P = 3.0                                       # total power budget

def water_fill(P, N, steps=60):
    lo, hi = N.min(), N.min() + P             # bracket for the water level
    for _ in range(steps):                    # bisection on the level theta
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if np.maximum(0, mid - N).sum() < P else (lo, mid)
    theta = 0.5 * (lo + hi)
    return theta, np.maximum(0.0, theta - N)

theta, power = water_fill(P, N)
print('water level theta =', f'{theta:.6f}', ' P* =', power.round(4),
      ' total =', f'{power.sum():.6f}')
print('wet channels at the common level:', (N + power)[power > 0].round(6))
print('dry channels above the level:    ', bool((N[power == 0] >= theta).all()))
rate = lambda power: np.log(1.0 + power / N).sum()
dP = 1e-4                                     # shadow price, two ways
nu = 1.0 / theta
sens = (rate(water_fill(P + dP, N)[1]) - rate(water_fill(P - dP, N)[1])) / (2 * dP)
print(f'nu = 1/theta = {nu:.6f} vs finite-difference dU*/dP = {sens:.6f}')
```

功率预算被满足到机器精度，三条活跃信道全都坐落在公共水平 $\theta = (3 + 0.1 + 0.4 + 0.8)/3 \approx 1.4333$，而位于 $1.6$ 与 $2.5$ 的噪声信道保持干燥，正如对偶可行性所要求的。此外，乘子 $\nu^\star = 1/\theta = 0.697674$ 与有限差分灵敏度 $\mathrm{d}U^\star / \mathrm{d}P$ 相符到全部六位打印数字。

### 一个显式的对偶间隙（An Explicit Duality Gap）
:label:`subsec_mdl-explicit-duality-gap`

弱对偶对每一个问题都成立，但强对偶并不如此。一个一维非凸例子使间隙变得具体。在定义域 $\mathcal{D} = [0, 1]$ 上，考虑

$$
\min_{x \in [0, 1]}\; f(x) = -x^2
\quad \textrm{subject to} \quad g(x) = x - \tfrac12 \le 0 .
$$

因为 $f(x) = -x^2$ 是凹的而不是凸的，问题是非凸的。可行集是 $[0, \tfrac12]$，最小值坐落在右端点，$p^\star = f(\tfrac12) = -\tfrac14$。我们只对约束 $g(x) \le 0$ 作对偶，把 $\mathcal{D} = [0, 1]$ 当作硬定义域约束保留下来，使得 :eqref:`eq_mdl-opt-dual-function` 中的下确界在 $[0, 1]$ 上跑（弱对偶原样适用）。对任何 $\lambda \ge 0$，拉格朗日函数 $\mathcal{L}(x, \lambda) = -x^2 + \lambda(x - \tfrac12)$ 在 $x$ 上是凹的，因此它在 $[0, 1]$ 上的最小值必须出现在两个端点之一：$\mathcal{L}(0, \lambda) = -\lambda/2$ 或 $\mathcal{L}(1, \lambda) = \lambda/2 - 1$。因此，

$$
q(\lambda) = \min\!\left(-\frac{\lambda}{2},\; \frac{\lambda}{2} - 1\right),
$$

它是分段线性且凹的，正如所保证的那样。两条直线在 $\lambda^\star = 1$ 处相交，那里 $d^\star = -\tfrac12 < -\tfrac14 = p^\star$：一个大小为 $\tfrac14$ 的严格对偶间隙。让我们把 $q(\lambda)$ 与 $p^\star$ 一起画出来，把这条非凸对偶曲线与本节开头的裁剪图作比较。

```{.python .input #constrained-duality-gap}
xs = np.linspace(0.0, 1.0, 4001)              # the domain D = [0, 1]
fx, gx = -xs**2, xs - 0.5                     # objective and constraint on D
p_star = fx[gx <= 0.0].min()                  # primal optimum: -1/4
lams = np.linspace(0.0, 3.0, 601)
q = np.array([(fx + lam * gx).min() for lam in lams])  # dual function on D
d_star, lam_star = q.max(), lams[q.argmax()]
print(f'p* = {p_star:.4f},  d* = {d_star:.4f} at lambda = {lam_star:.2f},'
      f'  gap = {p_star - d_star:.4f}')
d2l.plot(lams, [q, np.full_like(lams, p_star)], 'lambda', 'value',
         legend=['dual function q(lambda)', 'primal optimum p*'])
```

与裁剪曲线不同——它光滑地上升到触及 $p^\star$——这座帐篷在 $-\tfrac12$ 处达到峰值，整整比原最优低四分之一。注意一个严格可行点确实存在——$x = \tfrac14$ 位于 $\mathcal{D}$ 的内部，且 $g(\tfrac14) = -\tfrac14 < 0$——因此间隙完全由缺乏凸性引起，而不是由 Slater 条件的失败引起。回到 :numref:`fig_mdl-opt-primal-dual-gap` 的图 (b)，像曲线 $\{(u, -(u + \tfrac12)^2) : u \in [-\tfrac12, \tfrac12]\}$ 向下弯曲，因此 $\mathcal{A}$ 下方没有任何支撑线能到达 $(0, p^\star)$；最高的那条，斜率为 $-1$，只认证 $-\tfrac12$。

仍有两个开放的挑战。第一，对一个非凸问题，对偶可以给最优值定界，但不必达到它。第二，即使鞍点存在，同时更新 $\mathbf{x}$ 与 $\boldsymbol{\lambda}$ 也可能不收敛，这是极小极大训练中的一个核心困难。虽然训练整个深度网络是非凸的，它的许多构件（投影、裁剪更新、最后一层拟合，以及凸的信赖域子问题）是凸的，本节的一切都直接适用于它们。然而到目前为止，本章的每一处推导都假定了精确的实数算术；下一节我们转向当有限的浮点精度、而不是优化算法本身决定答案时会发生什么。

## 小结

对任何约束优化问题，拉格朗日对偶函数 $q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}} \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ 是凹的并且满足弱对偶，$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$，因此 $\boldsymbol{\lambda} \succeq 0$ 的每一个选择都认证原最优值的一个下界。当原问题是凸的并且满足 Slater 条件（对所有非仿射不等式有一个严格可行点）时，强对偶闭合间隙（$d^\star = p^\star$），并且被达到的原–对偶最优构成拉格朗日函数的一个鞍点。对线性约束，对偶化为凸共轭，$q(\boldsymbol{\lambda}) = -f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$，这把诸如对数和指数与负熵这样的共轭对直接变成对偶表述。在强对偶下，最优乘子充当影子价格（在 $p^\star$ 可微之处 $\lambda_i^\star = -\partial p^\star / \partial u_i$ 且 $\nu_j^\star = -\partial p^\star / \partial v_j$），解释了为什么对凸损失权重衰减与范数约束相符、为什么 SVM 乘子在支持向量之外消失，以及为什么注水乘子 $1/\theta$ 度量每单位功率的通信速率。没有凸性时，严格对偶间隙可以留下，正如在 $[0, 1]$ 上、约束 $x \le \tfrac12$ 下极小化 $-x^2$ 所示。

## 练习

1. **共轭对。** 由 :eqref:`eq_mdl-opt-conjugate` 计算每一个共轭。
    1. $f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$，其中 $\lambda > 0$。
    1. $f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$，其中 $\mathbf{A} \succ 0$。Fenchel–Young 不等式 :eqref:`eq_mdl-opt-fenchel-young` 对这一对陈述了什么？
    1. $\mathbb{R}$ 上的软加函数（softplus） $f(t) = \log(1 + e^t)$。logit $t$ 对软标签 $p \in [0, 1]$ 的二元交叉熵（binary cross-entropy）是 $\log(1 + e^t) - pt$。用 Fenchel–Young 证明它至少是二元熵（binary entropy） $H(p) = -p\log p - (1-p)\log(1-p)$，等号恰好当 $p = 1/(1 + e^{-t})$，即 $t$ 的 sigmoid。把差写成一个 KL 散度（KL divergence）。
    1. :numref:`subsec_mdl-recognizing-convexity` 的双阱 $\phi_0(x) = (x^2 - 1)^2$（那里的函数 $\phi$ 去掉其倾斜 $x/2$）不是凸的。找出它的凸包络 $\phi_0^{**}$ 以及使 $\phi_0^{**} < \phi_0$ 的集合。

   *改编自 Boyd 与 Vandenberghe 的
   [Convex Optimization](https://web.stanford.edu/~boyd/cvxbook/)，
   例 3.22 与 3.26。*
   :exlabel:`ex_mdl-convexity-conjugate-pairs`

1. **最大熵与温度。** 概率向量 $\mathbf{p} \in \mathbb{R}^n$ 的熵是 $H(\mathbf{p}) = -\sum_i p_i \log p_i$。本题从约束一侧导出 softmax。
    1. 在 $\sum_i p_i = 1$ 的约束下用一个拉格朗日乘子极大化 $H$，忽略符号约束 $p_i \ge 0$。证明唯一的驻点是均匀分布（uniform distribution）。为什么忽略符号约束不改变答案？
    1. 固定得分 $s_1, \ldots, s_n$，不全相等，以及一个严格介于 $\min_i s_i$ 与 $\max_i s_i$ 之间的目标 $\bar s$，并加上约束 $\sum_i p_i s_i = \bar s$。证明极大值点是 $\mathbf{p} = \mathrm{softmax}(\beta\mathbf{s})$，其中标量 $\beta$ 由得分约束的乘子确定。证明 $\mathrm{softmax}(\beta\mathbf{s})$ 下的平均得分随 $\beta$ 严格递增，因此恰好有一个 $\beta$ 满足目标。
    1. 令 $H^\star(\bar s)$ 为最大熵。证明 $\mathrm{d}H^\star / \mathrm{d}\bar s = -\beta$，因此该乘子给得分约束定价，正如 :numref:`subsec_mdl-closest-point` 的乘子给偏移 $b$ 定价。对哪些目标 $\bar s$，$\beta$ 为负？当 $\bar s$ 接近 $\max_i s_i$ 时，softmax 温度 $1/\beta$ 会发生什么？
   :exlabel:`ex_mdl-lagrangian-duality-max-entropy`

1. **$\ell_1$ 极小化的一个对偶证书。** 基追踪（basis pursuit），

   $$\min_{\mathbf{x}}\; \|\mathbf{x}\|_1 \quad \textrm{subject to} \quad \mathbf{A}\mathbf{x} = \mathbf{b},$$

   其中 $\mathbf{A} \in \mathbb{R}^{m \times n}$ 且 $m < n$，为一个欠定线性方程组选取一个稀疏解。它的约束是仿射的，因此 Slater 条件只需要一个可行点，并且每当方程组有解时给出 $d^\star = p^\star$。$\|\cdot\|_1$ 的共轭是盒子 $\{\mathbf{y} : \|\mathbf{y}\|_\infty \le 1\}$ 的指示函数。
    1. 用 :eqref:`eq_mdl-opt-dual-conjugate` 的等式形式证明，在把 $\boldsymbol{\nu}$ 换成 $-\boldsymbol{\nu}$ 之后，对偶问题是在 $\|\mathbf{A}^\top \boldsymbol{\nu}\|_\infty \le 1$ 的约束下 $\max_{\boldsymbol{\nu}} \mathbf{b}^\top \boldsymbol{\nu}$。
    1. 对 $\mathbf{A} = (1\;\; 2)$ 与 $b = 2$ 手算求解两个问题，并检验 $d^\star = p^\star$。
    1. 设 $\mathbf{x}^\star$ 与 $\boldsymbol{\nu}^\star$ 最优。证明在 $|(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i| < 1$ 之处 $x_i^\star = 0$，并且在 $x_i^\star \neq 0$ 之处 $(\mathbf{A}^\top \boldsymbol{\nu}^\star)_i = \mathrm{sign}(x_i^\star)$。给定一个满足 $\mathbf{A}\mathbf{x} = \mathbf{b}$ 的候选 $\mathbf{x}$。一个向量 $\boldsymbol{\nu}$ 必须满足哪些条件，才能在不解问题的情况下认证 $\mathbf{x}$ 是最优的？

1. **支持向量与对偶值。** 对折进偏移的 SVM 对偶 :eqref:`eq_mdl-opt-svm-dual-folded`，设 $\boldsymbol{\alpha}^\star$ 最优，并且 $\tilde{\mathbf{w}}^\star = \sum_i \alpha_i^\star y_i \tilde{\mathbf{x}}_i$。
    1. 通过写出对偶在卦限上的 KKT 条件，证明 $\sum_i \alpha_i^\star = \|\tilde{\mathbf{w}}^\star\|^2$。由此得出对偶最优值等于原值 $\tfrac12 \|\tilde{\mathbf{w}}^\star\|^2$。
    1. 证明删去一个 $\alpha_j^\star = 0$ 的训练点，使剩余乘子对更小的问题仍然最优，并且使 $\tilde{\mathbf{w}}^\star$ 不变。在留一验证（leave-one-out validation）里，$n$ 个点中的每一个都由在另外 $n - 1$ 个点上训练的 SVM 来分类。由此得出，对每一个最优的 $\boldsymbol{\alpha}^\star$，留一错误率至多是 $\alpha_i^\star > 0$ 的点所占的比例。哪一个最优的 $\boldsymbol{\alpha}^\star$ 给出最好的界？
    1. [code] SVM 单元的矩阵 $\mathbf{Q}$ 的秩为 $3$。令 $S$ 为 $\alpha_i^\star > 0$ 的四个指标，并令 $\mathbf{G}_S$ 为 `G` 的相应行。找出一个非零的 $\mathbf{d} \in \mathbb{R}^4$，使得 $\mathbf{G}_S^\top\mathbf{d} = \mathbf{0}$（用 $\mathbf{G}_S^\top$ 的 `np.linalg.svd`），并沿每个方向移动 $\boldsymbol{\alpha}^\star_S + t\mathbf{d}$，直到一个坐标到达零。验证两个端点都是对偶可行的，对偶值为 $\tfrac{41}{98}$，并且给出相同的 $\tilde{\mathbf{w}}^\star$。在每一个端点，哪一个间隔为 $1$ 的点有 $\alpha_i = 0$？这对从乘子读出“支持向量”说明了什么？（你应当找到端点 $(0, 0.204, 0, 0, 0, 0.192, 0, 0.441)$ 与 $(0.204, 0, 0, 0, 0, 0.273, 0, 0.359)$。）
   :exlabel:`ex_mdl-constrained-optimization-duality-offset-folded-svm-dual`

1. [code] **梯度下降–上升。** ● 原–对偶方法与 GAN 训练同时用梯度下降更新极小化变量、用梯度上升更新极大化变量。
    1. 对双线性博弈 $\min_x \max_y\, xy$，其鞍点是原点，把同时的下降–上升 $x \leftarrow x - \eta y$ 与 $y \leftarrow y + \eta x$ 写成一个线性映射。证明对每一个 $\eta > 0$，每一个非零起点都从鞍点向外盘旋。证明交替版本——其中 $y$ 的更新使用新的 $x$——是一个行列式为 $1$ 的线性映射。对 $\eta < 2$，它的迭代做什么？
    1. 在 :numref:`subsec_mdl-closest-point` 的最近点问题的拉格朗日函数 $\mathcal{L}(\mathbf{x}, \nu) = \tfrac12\mathbf{x}^\top \mathbf{x} + \nu(\mathbf{a}^\top \mathbf{x} - b)$ 上运行同时的下降–上升，这里 $\mathbf{a} = (1, 2)$、$b = 1$，起点为 $\mathbf{x} = \mathbf{0}$、$\nu = 0$。找出使迭代收敛到 $(\mathbf{x}^\star, \nu^\star)$ 的步长。从作用在对 $(\mathbf{a}^\top \mathbf{x} / \|\mathbf{a}\|, \nu)$ 以及 $\mathbf{x}$ 正交于 $\mathbf{a}$ 的分量上的更新的特征值导出它们。
    1. 给双线性博弈的目标加上 $\tfrac{\epsilon}{2} x^2$，其中 $0 < \epsilon \le 2$。现在对哪些步长，同时的下降–上升收敛？前一部分拉格朗日函数的哪一项扮演 $\epsilon$ 的角色？
   :exlabel:`ex_mdl-lagrangian-duality-descent-ascent`

1. [code] **没有凸性时的惩罚对约束。** ● 对一个凸损失，:numref:`subsec_mdl-weight-decay-duality` 表明权重衰减与范数约束描出相同的解。改为取非凸的一维损失 $\ell(w) = (w - 1)^2 (w - 3)^2 - w$，其局部极小值位于 $w = 1.16$ 与 $w = 3.11$ 附近。
    1. 在 $w$ 的一张细网格上，对对数网格上的 $\lambda$ 计算惩罚极小值点 $w_\lambda = \mathrm{argmin}_w\, \ell(w) + \tfrac\lambda2 w^2$，并对 $r \in [0, 3.2]$ 计算约束最优值 $p^\star(r) = \min \{\ell(w) : w^2 \le r^2\}$。把点 $(w_\lambda^2, \ell(w_\lambda))$ 画在曲线 $(r^2, p^\star(r))$ 之上。哪些预算 $r$ 从来不是某个惩罚极小值点的范数 $|w_\lambda|$？
    1. 证明 $w_\lambda$ 极小化 $\ell(w) + \tfrac\lambda2 w^2$，当且仅当过 $(w_\lambda^2, \ell(w_\lambda))$、斜率为 $-\tfrac\lambda2$ 的直线位于集合 $\{(w^2, \ell(w)) : w \in \mathbb{R}\}$ 的每一点之下。用这一点以及 :numref:`fig_mdl-opt-primal-dual-gap` 的支撑线图像来解释缺失的预算。
    1. 在缺失范围内选取一个约束起作用的预算 $r$。计算约束解的 KKT 乘子 $\lambda$，约束写成 $\tfrac12 w^2 \le \tfrac12 r^2$，如正文那样，并找出一个点，使带有这个 $\lambda$ 的惩罚目标更低。计算约束问题的对偶间隙 $p^\star(r) - d^\star(r)$。
   :exlabel:`ex_mdl-lagrangian-duality-penalty-nonconvex`

1. [extended] **熵正则最优传输。** ●● 给定概率向量 $\mathbf{p} \in \mathbb{R}^n$ 与 $\mathbf{r} \in \mathbb{R}^m$ 以及代价矩阵 $\mathbf{C} \in \mathbb{R}^{n \times m}$，最优传输（optimal transport, OT）找出把质量 $\mathbf{p}$ 移到质量 $\mathbf{r}$ 的最便宜计划 $\boldsymbol{\Gamma}$，

   $$\mathrm{OT} = \min_{\boldsymbol{\Gamma} \ge 0}\; \sum_{i,j} C_{ij} \Gamma_{ij} \quad \textrm{subject to} \quad \boldsymbol{\Gamma} \mathbf{1} = \mathbf{p}, \;\; \boldsymbol{\Gamma}^\top \mathbf{1} = \mathbf{r},$$

   这是一个有 $nm$ 个变量的线性规划。熵正则化（entropic regularization） :cite:`Cuturi.2013` 给目标加上 $\varepsilon \sum_{i,j} \Gamma_{ij} (\log \Gamma_{ij} - 1)$，其中 $\varepsilon > 0$；令 $\boldsymbol{\Gamma}_\varepsilon$ 为正则化最优。它由 Sinkhorn 迭代求解，用来比较分布 :cite:`Peyre.Cuturi.2019`。
    1. 用边缘约束的项 $\boldsymbol{\phi}^\top (\mathbf{p} - \boldsymbol{\Gamma} \mathbf{1}) + \boldsymbol{\psi}^\top (\mathbf{r} - \boldsymbol{\Gamma}^\top \mathbf{1})$ 形成拉格朗日函数。证明 $\boldsymbol{\Gamma}_\varepsilon = \mathrm{diag}(\mathbf{u})\, \mathbf{K}\, \mathrm{diag}(\mathbf{v})$，其中 $K_{ij} = e^{-C_{ij} / \varepsilon}$、$u_i = e^{\phi_i / \varepsilon}$，以及 $v_j = e^{\psi_j / \varepsilon}$。为什么符号约束 $\Gamma_{ij} \ge 0$ 可以留在拉格朗日函数之外？
    1. 证明对偶函数是

       $$q(\boldsymbol{\phi}, \boldsymbol{\psi}) = \mathbf{p}^\top \boldsymbol{\phi} + \mathbf{r}^\top \boldsymbol{\psi} - \varepsilon \sum_{i,j} e^{(\phi_i + \psi_j - C_{ij}) / \varepsilon},$$

       并且在 $\boldsymbol{\psi}$ 固定时对 $\boldsymbol{\phi}$ 精确极大化它，给出 Sinkhorn 更新 $\mathbf{u} = \mathbf{p} / (\mathbf{K} \mathbf{v})$，逐元素。由此得出 Sinkhorn 算法是在一个凹函数上的分块坐标上升（block-coordinate ascent），并且它的对偶值从不下降。为什么每一个对偶值都是 $\mathrm{OT}$ 的一个下界？
    1. 令 $H(\boldsymbol{\Gamma}) = -\sum_{i,j} \Gamma_{ij} \log \Gamma_{ij}$，并承认每一个可行计划满足 $\max(H(\mathbf{p}), H(\mathbf{r})) \le H(\boldsymbol{\Gamma}) \le H(\mathbf{p}) + H(\mathbf{r})$。证明 $0 \le \sum_{i,j} C_{ij} (\boldsymbol{\Gamma}_\varepsilon)_{ij} - \mathrm{OT} \le \varepsilon \min(H(\mathbf{p}), H(\mathbf{r}))$。
    1. 令代价位于 $[0, 1]$。在 float64 里，对大约高于 $745$ 的 $x$，$e^{-x}$ 舍入到零。对哪些 $\varepsilon$，$\mathbf{K}$ 的元素可以消失，那时乘法更新 $\mathbf{u} = \mathbf{p} / (\mathbf{K}\mathbf{v})$ 会发生什么？解释为什么直接更新 $\boldsymbol{\phi}$ 与 $\boldsymbol{\psi}$，用对数和指数取代与 $\mathbf{K}$ 的乘积，可以避开这个问题。
   :exlabel:`ex_mdl-lagrangian-duality-entropic-ot`

1. [code] **岭回归的对偶。** 把 $\min_{\mathbf{w}}\tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$，其中 $\mathbf{A} \in \mathbb{R}^{n \times d}$，写成在 $\mathbf{A}\mathbf{w} - \mathbf{b} - \mathbf{z} = \mathbf{0}$ 的约束下 $\min_{\mathbf{w}, \mathbf{z}}\tfrac12\|\mathbf{z}\|^2 + \tfrac\lambda2\|\mathbf{w}\|^2$，乘子为 $\boldsymbol{\alpha} \in \mathbb{R}^n$。
    1. 在 $\mathbf{z}$ 与 $\mathbf{w}$ 上极小化拉格朗日函数，得到 $\mathbf{z} = \boldsymbol{\alpha}$、$\mathbf{w} = -\mathbf{A}^\top\boldsymbol{\alpha}/\lambda$，以及对偶函数 $q(\boldsymbol{\alpha}) = -\tfrac12\|\boldsymbol{\alpha}\|^2 - \tfrac1{2\lambda}\boldsymbol{\alpha}^\top\mathbf{A}\mathbf{A}^\top\boldsymbol{\alpha} - \mathbf{b}^\top\boldsymbol{\alpha}$。为什么强对偶成立？
    1. 极大化 $q$ 得到 $\boldsymbol{\alpha}^\star = -\lambda(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$ 与 $\mathbf{w}^\star = \mathbf{A}^\top(\mathbf{A}\mathbf{A}^\top + \lambda\mathbf{I})^{-1}\mathbf{b}$。解释为什么解是 $\mathbf{A}$ 的行的组合，正如 SVM 权重向量是数据点的组合，以及为什么数据只通过 $\mathbf{A}\mathbf{A}^\top$ 进入。
    1. 对 $n = 20$ 个样本与 $d = 50$ 个特征，数值上验证原求解 $(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ 与对偶公式相符到大约 $10^{-14}$，并且原值与对偶值重合。当 $n \ll d$ 时哪一种求解更便宜？把 $\mathbf{A}\mathbf{A}^\top$ 换成一个核矩阵给出什么？
   :exlabel:`ex_mdl-lagrangian-duality-ridge-dual`

[讨论](https://d2l.discourse.group/t/36860)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35.7]{.kicker}

对偶<br>**拉格朗日对偶函数 · 弱对偶与强对偶 · Slater 条件 · 影子价格 · Fenchel 共轭 · 支持向量机与注水**
:::
:::

::: {.slide title="当梯度非零时认证最优性（Certifying Optimality When the Gradient Is Nonzero）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
假设 $\min_{\|\mathbf{x}\|_2 \le 1}\tfrac12\|\mathbf{x} - \mathbf{x}_0\|_2^2$（$\mathbf{x}_0 = (3, 4)$）的一个迭代求解器停在可行点 $\mathbf{x} = (0.55, 0.835)$，且 $f(\mathbf{x}) = 8.01 \ge p^\star$：

- **为什么无约束检验失效：** 在约束最优 $\mathbf{x}^\star = (0.6, 0.8)$ 处，$\nabla f(\mathbf{x}^\star) = (-2.4, -3.2) \neq \mathbf{0}$。
- **对偶下界证书：** 对任何 $\lambda \ge 0$，在圆盘上 $\lambda g(\mathbf{x}) \le 0$，因此在整个 $\mathbb{R}^2$ 上极小化 $f(\mathbf{x}) + \lambda g(\mathbf{x})$ 认证一个铁定的下界 $q(\lambda) \le p^\star$。
:::

::: {.col .fig .big}
@fig:ch35-opt-dual-lower-bound-cert
:::
:::
:::

::: {.slide title="把约束折进无约束下界（Folding Constraints into Unconstrained Lower Bounds）"}
[对偶问题]{.kicker}

对裁剪问题（$f(\mathbf{x}) = \tfrac12\|\mathbf{x} - \mathbf{x}_0\|^2$，$g(\mathbf{x}) = \tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$，$\|\mathbf{x}_0\|^2 = 25$），固定任何 $\lambda \ge 0$：

$$\min_{\mathbf{x} \in \mathbb{R}^2} \big[f(\mathbf{x}) + \lambda\,g(\mathbf{x})\big] \le \min_{\|\mathbf{x}\| \le 1} \big[f(\mathbf{x}) + \underbrace{\lambda\,g(\mathbf{x})}_{\le 0}\big] \le \min_{\|\mathbf{x}\| \le 1} f(\mathbf{x}) = p^\star$$

- **闭式无约束极小化：** 置 $\nabla_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \lambda) = (\mathbf{x} - \mathbf{x}_0) + \lambda\mathbf{x} = \mathbf{0}$ 得到唯一极小值点 $\mathbf{x}(\lambda) = \frac{\mathbf{x}_0}{1 + \lambda}$。
- **计算下界 $q(\lambda) = \mathcal{L}(\mathbf{x}(\lambda), \lambda)$：**
  $$q(\lambda) = \frac{25}{2}\frac{\lambda^2}{(1+\lambda)^2} + \frac{\lambda}{2}\left(\frac{25}{(1+\lambda)^2} - 1\right) = \frac{25}{2}\frac{\lambda}{1 + \lambda} - \frac{\lambda}{2}$$
- **最紧下界：** 置 $q'(\lambda) = \frac{25}{2(1+\lambda)^2} - \frac12 = 0$ 选出 $\lambda^\star = 4$，那里 $q(4) = 10 - 2 = \mathbf{8 = p^\star}$，立刻证明 $8.01$ 与最优相差不到 $0.01$。
:::

::: {.slide title="在单位圆盘上可视化对偶函数（Visualizing the Dual Function on the Unit Disk）"}
[对偶问题]{.kicker}

::: {.cols .vc}
::: {.col}
每一个 $\lambda \ge 0$ 都提供一个有效下界 $q(\lambda) \le p^\star = 8$：

| $\lambda$ | $0$ | $1$ | $2$ | $3$ | **$4$** | $5$ | $8$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| $q(\lambda)$ | $0.00$ | $5.75$ | $7.33$ | $7.88$ | **$8.00$** | $7.92$ | $7.11$ |

- 对 $\lambda < 4$，$\mathbf{x}(\lambda)$ 位于圆盘之外（$g > 0$）。
- 对 $\lambda > 4$，$\mathbf{x}(\lambda)$ 被严格拉进内部（$g < 0$）。
- 在 $\lambda^\star = 4$ 处，$\mathbf{x}(4) = (0.6, 0.8)$ 落在边界圆上（$g = 0$）。
:::

::: {.col .fig}
@!mdl-lagrangian-duality-a-lower-bound-from-one-multiplier
:::
:::
:::

::: {.slide title="拉格朗日对偶函数总是凹的（The Lagrange Dual Function Is Always Concave）"}
[对偶问题]{.kicker}

::: {.cols .vc}
::: {.col}
**拉格朗日对偶函数**是 $\mathcal{L}$ 在 $\mathbf{x} \in \mathcal{D}$ 上的无约束下确界：

$$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{x} \in \mathcal{D}}\left[f(\mathbf{x}) + \sum_{i=1}^m \lambda_i\,g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j\,h_j(\mathbf{x})\right]$$

- **普遍凹性：** 对每一个固定的 $\mathbf{x}$，$\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu})$ 在 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 上是仿射的。因为仿射直线的逐点下确界总是凹的，**即使原问题非凸，$q$ 也是凹的**。
:::

::: {.col .fig}
@fig:ch35-opt-concave-infimum-envelope
:::
:::
:::

::: {.slide title="弱对偶与对偶间隙（Weak Duality and the Duality Gap）"}
[对偶问题]{.kicker}

在对偶可行乘子（$\boldsymbol{\lambda} \succeq \mathbf{0}$）上极大化凹的对偶函数，定义凸的**对偶问题**：

$$d^\star = \sup_{\boldsymbol{\lambda} \succeq \mathbf{0},\, \boldsymbol{\nu}} q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le \inf_{\mathbf{x}\text{ feasible}} f(\mathbf{x}) = p^\star$$

- **弱对偶（$d^\star \le p^\star$）的两行证明：** 对任何原可行的 $\mathbf{x}$（$g_i(\mathbf{x}) \le 0, h_j(\mathbf{x}) = 0$）与任何对偶可行的 $(\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu})$，每一个惩罚项满足 $\lambda_i g_i(\mathbf{x}) \le 0$ 与 $\nu_j h_j(\mathbf{x}) = 0$：
  $$q(\boldsymbol{\lambda}, \boldsymbol{\nu}) = \inf_{\mathbf{z} \in \mathcal{D}}\mathcal{L}(\mathbf{z}, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}, \boldsymbol{\nu}) = f(\mathbf{x}) + \sum_{i=1}^m \lambda_i g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j h_j(\mathbf{x}) \le f(\mathbf{x})$$
- **对偶间隙与停止证书：** 非负差 $p^\star - d^\star \ge 0$ 是**对偶间隙**。任何对偶可行对 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 立刻通过 $f(\mathbf{x}) - p^\star \le f(\mathbf{x}) - q(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 给任何原可行候选 $\mathbf{x}$ 的次优性定界。
:::

::: {.slide title="Slater 条件与强对偶（Slater's Condition and Strong Duality）"}
[强对偶]{.kicker}

::: {.cols .vc}
::: {.col}
- **Slater 条件（$\Rightarrow d^\star = p^\star$）：** 若原问题是凸的（$f, g_i$ 凸，$h_j$ 仿射），并且存在一点 $\bar{\mathbf{x}} \in \mathrm{relint}(\mathcal{D})$，满足 $g_i(\bar{\mathbf{x}}) < 0$（对非仿射的 $g_i$）、$g_i(\bar{\mathbf{x}}) \le 0$（对仿射的 $g_i$）以及 $h_j(\bar{\mathbf{x}}) = 0$，则**强对偶成立（$d^\star = p^\star$）**，并且对偶最优乘子 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 存在。
- **仿射捷径：** 当所有不等式都是线性/仿射的（线性规划、支持向量机）时，仅仅可行性就够了。
:::

::: {.col .fig .big}
@fig:ch35-opt-slater-interior-point
:::
:::
:::

::: {.slide title="强对偶的支撑线几何（Supporting-Line Geometry of Strong Duality）"}
[强对偶]{.kicker}

::: {.cols .vc}
::: {.col}
对单独一条不等式 $g(\mathbf{x}) \le 0$，形成可达约束值与目标值的上方图集合：

$$\mathcal{A} = \big\{(u, t) : u \ge g(\mathbf{x}),\; t \ge f(\mathbf{x})\text{ for some }\mathbf{x} \in \mathcal{D}\big\}$$

- **可视化 $p^\star$ 与 $q(\lambda)$：** $p^\star$ 是 $\mathcal{A}$ 在竖直轴 $u = 0$ 上的最低高度 $t$。求 $q(\lambda) = \inf_{(u,t)\in\mathcal{A}}(t + \lambda u)$ 的值，把一条斜率为 $-\lambda$ 的直线从下方向上推，直到它支撑 $\mathcal{A}$；它在 $u = 0$ 处的截距就是 $q(\lambda)$。
- **为什么凸性 + Slater 起作用：** 凸性使 $\mathcal{A}$ 凸，从而在 $(0, p^\star)$ 处存在一条支撑线；Slater 点 $u = g(\bar{\mathbf{x}}) < 0$ 防止那条直线竖直。
:::

::: {.col .fig}
@fig:mdl-opt-primal-dual-gap
:::
:::
:::

::: {.slide title="鞍点与极小–极大可交换性（Saddle Points and Min–Max Swapability）"}
[强对偶]{.kicker}

::: {.cols .vc}
::: {.col}
原最优与对偶最优是 $\mathcal{L}$ 上一个极小–极大博弈的两种次序：

$$d^\star = \sup_{\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu}}\inf_{\mathbf{x} \in \mathcal{D}}\mathcal{L} \;\le\; \inf_{\mathbf{x} \in \mathcal{D}}\sup_{\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu}}\mathcal{L} = p^\star$$

- **鞍点等价：** $d^\star = p^\star$ 且最优被达到，当且仅当 $(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 是一个鞍点（$\mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}, \boldsymbol{\nu}) \le \mathcal{L}(\mathbf{x}^\star, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \le \mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$）。
- **KKT 必要性：** 在 $\mathbf{x}$ 上极小化给出 $\nabla_{\mathbf{x}}\mathcal{L} = \mathbf{0}$，并且 $d^\star = p^\star$ 迫使 $\sum_i \lambda_i^\star g_i(\mathbf{x}^\star) = 0$。
:::

::: {.col .fig}
@fig:ch35-opt-saddle-minmax-game
:::
:::
:::

::: {.slide title="深度学习中的极小–极大博弈：GAN 与稳健性（Min–Max Games in Deep Learning: GANs and Robustness）"}
[强对偶]{.kicker}

::: {.cols .vc}
::: {.col}
- **原解恢复与维数缩减：** 当 $f$ 严格凸时，$\mathbf{x}^\star = \mathrm{argmin}_{\mathbf{x}}\mathcal{L}(\mathbf{x}, \boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 从 $n$ 变量对偶恢复原解（例如，当 $n \ll d$ 时的核支持向量机）。
- **GAN 与对抗的旋转不稳定性：** 在双线性博弈 $\min_x\max_y xy$ 上，同时的梯度下降–上升每一步把半径乘以 $\sqrt{1 + \eta^2} > 1$，向外盘旋，除非用外梯度或阻尼来稳定。
:::

::: {.col .fig .big}
@fig:ch35-opt-bilinear-gda-spiral
:::
:::
:::

::: {.slide title="作为影子价格的拉格朗日乘子（Lagrange Multipliers as Shadow Prices）"}
[灵敏度与价格]{.kicker}

如果我们把约束放松到 $g_i(\mathbf{x}) \le u_i$ 与 $h_j(\mathbf{x}) = v_j$，最优值改善多少？令 $p^\star(\mathbf{u}, \mathbf{v})$ 表示扰动最优值：

- **全局灵敏度下界：** 在强对偶且对偶最优为 $(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star)$ 下，任何对 $(\mathbf{u}, \mathbf{v})$ 可行的 $\mathbf{x}$ 满足：
  $$p^\star(\mathbf{0}, \mathbf{0}) = q(\boldsymbol{\lambda}^\star, \boldsymbol{\nu}^\star) \le f(\mathbf{x}) + \sum_{i=1}^m \lambda_i^\star g_i(\mathbf{x}) + \sum_{j=1}^p \nu_j^\star h_j(\mathbf{x}) \le f(\mathbf{x}) + \boldsymbol{\lambda}^{\star\top}\mathbf{u} + \boldsymbol{\nu}^{\star\top}\mathbf{v}$$
  对扰动可行的 $\mathbf{x}$ 取下确界得到：
  $$p^\star(\mathbf{u}, \mathbf{v}) \ge p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u} - \boldsymbol{\nu}^{\star\top}\mathbf{v}$$
- **微分影子价格：** 在 $p^\star(\mathbf{u}, \mathbf{v})$ 于 $(\mathbf{0}, \mathbf{0})$ 处可微之处，
  $$\lambda_i^\star = -\frac{\partial p^\star}{\partial u_i}(\mathbf{0}, \mathbf{0}), \qquad \nu_j^\star = -\frac{\partial p^\star}{\partial v_j}(\mathbf{0}, \mathbf{0})$$
:::

::: {.slide title="权重衰减与范数预算的等价（Equivalence of Weight Decay and Norm Budgets）"}
[灵敏度与价格]{.kicker}

::: {.cols .vc}
::: {.col}
对凸的 $\ell(\mathbf{w})$，加上一个 $\ell_2$ 惩罚，在路径上等价于把权重约束到一个范数球：

$$\min_{\mathbf{w}}\;\ell(\mathbf{w}) + \frac{\lambda}{2}\|\mathbf{w}\|_2^2 \;\Longleftrightarrow\; \min_{\tfrac12\|\mathbf{w}\|_2^2 \le \tfrac12 r^2}\;\ell(\mathbf{w})$$

- **相同的 KKT 驻点条件：** 二者共享 $\nabla\ell(\mathbf{w}) + \lambda\mathbf{w} = \mathbf{0}$。
- **双射对应：** 惩罚极小值点 $\mathbf{w}_\lambda$ 解出半径 $r = \|\mathbf{w}_\lambda\|_2$ 的球问题，并且球乘子满足 $\lambda^\star = -\partial p^\star/\partial(\tfrac12 r^2)$。
:::

::: {.col .fig}
@fig:ch35-opt-weight-decay-norm-ball
:::
:::
:::

::: {.slide title="数值验证：惩罚对球投影（Numerical Verification: Penalty vs. Ball Projection）"}
[灵敏度与价格]{.kicker}

在一个凸最小二乘损失 $\ell(\mathbf{w}) = \tfrac12\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2$（$30 \times 5$）上，我们对 $\lambda \in \{0.1, 1.0, 10.0\}$ 以闭式求解惩罚岭问题，置 $r = \|\mathbf{w}_\lambda\|_2$，并在 $r$ 球上运行 PGD：

@!constrained-weight-decay

- $r$ 球上的 PGD 把惩罚解 $\mathbf{w}_\lambda$ 恢复到机器精度（$10^{-16}$），并且由 $-\mathbf{w}^\top\nabla\ell(\mathbf{w})/r^2$ 恢复的乘子与 $\lambda$ 相符到全部六位小数。
:::

::: {.slide title="Fenchel 凸共轭：支撑线（The Fenchel Convex Conjugate: Supporting Lines）"}
[凸共轭]{.kicker}

::: {.cols .vc}
::: {.col}
**凸共轭**（或 Fenchel 共轭） $f^*(\mathbf{y})$ 用斜率为 $\mathbf{y}$ 的支撑超平面的截距来编码函数 $f(\mathbf{x})$：

$$f^*(\mathbf{y}) = \sup_{\mathbf{x} \in \mathcal{D}}\big(\mathbf{y}^\top\mathbf{x} - f(\mathbf{x})\big)$$

- **总是凸的，以及双共轭：** $f^*$ 是 $\mathbf{y}$ 的仿射函数的逐点上确界，因此总是凸的。若 $f$ 正常、闭且凸，则 $f^{**} = f$。
- **Fenchel–Young 不等式（$\forall\,\mathbf{x}, \mathbf{y}$）：**
  $$\mathbf{y}^\top\mathbf{x} \le f(\mathbf{x}) + f^*(\mathbf{y})$$
  对凸且可微的 $f$，等号成立当且仅当 $\mathbf{y} = \nabla f(\mathbf{x})$。
:::

::: {.col .fig}
@fig:mdl-opt-conjugate-intercept
:::
:::
:::

::: {.slide title="四对必不可少的 Fenchel 共轭（Four Essential Fenchel Conjugate Pairs）"}
[凸共轭]{.kicker}

::: {.cols .vc}
::: {.col}
- **二次函数：** $\tfrac12\|\mathbf{x}\|_2^2$ 是自共轭的（$\tfrac12\|\mathbf{y}\|_2^2$），并且 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$（$\mathbf{A} \succ \mathbf{0}$）的共轭是 $\tfrac12\mathbf{y}^\top\mathbf{A}^{-1}\mathbf{y}$。
- **指数 $\leftrightarrow$ 熵：** $f(x) = e^x$ 对 $y > 0$ 的共轭是 $f^*(y) = y\log y - y$（在 $x^\star = \log y$ 处达到）。
- **$\ell_1$ 惩罚 $\leftrightarrow$ $\ell_\infty$ 盒子：** $f(\mathbf{x}) = \lambda\|\mathbf{x}\|_1$ 的共轭是 $I_{\{\|\mathbf{y}\|_\infty \le \lambda\}}(\mathbf{y})$。
:::

::: {.col .fig .big}
@fig:ch35-opt-fenchel-conjugate-pairs
:::
:::
:::

::: {.slide title="线性约束问题的一行对偶（One-Line Duals of Linearly Constrained Problems）"}
[凸共轭]{.kicker}

对任何线性约束问题 $\min_{\mathbf{x}} f(\mathbf{x})$，约束为 $\mathbf{A}\mathbf{x} \preceq \mathbf{b}$（或 $\mathbf{A}\mathbf{x} = \mathbf{b}$），对偶函数 $q(\boldsymbol{\lambda})$ 直接化为 Fenchel 共轭 $f^*$：

$$q(\boldsymbol{\lambda}) = \inf_{\mathbf{x}}\big[f(\mathbf{x}) + (\mathbf{A}^\top\boldsymbol{\lambda})^\top\mathbf{x}\big] - \mathbf{b}^\top\boldsymbol{\lambda} = -\sup_{\mathbf{x}}\big[(-\mathbf{A}^\top\boldsymbol{\lambda})^\top\mathbf{x} - f(\mathbf{x})\big] - \mathbf{b}^\top\boldsymbol{\lambda} = -f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$$

- **工作例子（半平面里的最近点）：** 在 $\mathbf{a}^\top\mathbf{x} \le b$ 的约束下极小化 $f(\mathbf{x}) = \tfrac12\|\mathbf{x}\|_2^2$，其中 $\mathbf{a} = (1, 2)$（$\|\mathbf{a}\|^2 = 5$）且 $b = -1$。
- **经由 $f^*(\mathbf{y}) = \tfrac12\|\mathbf{y}\|_2^2$ 的一行对偶：**
  $$q(\lambda) = -f^*(-\lambda\mathbf{a}) - b\lambda = -\tfrac12\lambda^2\|\mathbf{a}\|_2^2 - b\lambda = \lambda - \tfrac52\lambda^2 \quad (\lambda \ge 0)$$
- 置 $q'(\lambda) = 1 - 5\lambda = 0$ 给出 $\lambda^\star = \tfrac15$、$d^\star = p^\star = \tfrac{1}{10}$，以及原最优 $\mathbf{x}^\star = -\lambda^\star\mathbf{a} = (-0.2, -0.4)$。
:::

::: {.slide title="对数和指数与负 Shannon 熵（Log-Sum-Exp and Negative Shannon Entropy）"}
[凸共轭]{.kicker}

::: {.cols .vc}
::: {.col}
$\mathrm{lse}(\mathbf{x}) = \log\sum_{i=1}^n e^{x_i}$ 的 Fenchel 共轭是概率单纯形 $\Delta$ 上的负 Shannon 熵：

$$\mathrm{lse}^*(\mathbf{p}) = \sum_{i=1}^n p_i\log p_i = -H(\mathbf{p}) \quad (\mathbf{p} \in \Delta)$$

- **双共轭变分律（$\mathrm{lse}^{**} = \mathrm{lse}$）：** $\mathrm{lse}(\mathbf{x}) = \max_{\mathbf{p} \in \Delta}(\mathbf{p}^\top\mathbf{x} + H(\mathbf{p}))$，唯一地在 $\mathbf{p}^\star = \mathrm{softmax}(\mathbf{x})$ 处达到。
:::

::: {.col .fig}
@fig:ch35-opt-lse-entropy-duality
:::
:::
:::

::: {.slide title="导出支持向量机（SVM）对偶（Deriving the Support Vector Machine (SVM) Dual）"}
[工作对偶：支持向量机]{.kicker}

对线性可分数据 $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$，其中 $y_i \in \{\pm 1\}$，硬间隔支持向量机通过求解凸二次规划来极大化几何间隔 $2/\|\mathbf{w}\|_2$：

$$\min_{\mathbf{w}, b}\;\tfrac12\|\mathbf{w}\|_2^2 \quad \text{subject to} \quad g_i(\mathbf{w}, b) = 1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b) \le 0, \quad i = 1, \ldots, n$$

- **形成并极小化拉格朗日函数（$\alpha_i \ge 0$）：**
  $$\mathcal{L}(\mathbf{w}, b, \boldsymbol{\alpha}) = \tfrac12\|\mathbf{w}\|_2^2 + \sum_{i=1}^n \alpha_i\big(1 - y_i(\mathbf{w}^\top\mathbf{x}_i + b)\big)$$
  1. **在 $b$ 上极小化：** $\partial_b\mathcal{L} = -\sum_{i=1}^n \alpha_i y_i = 0$（否则 $\inf_b \mathcal{L} = -\infty$）。
  2. **在 $\mathbf{w}$ 上极小化：** $\nabla_{\mathbf{w}}\mathcal{L} = \mathbf{w} - \sum_{i=1}^n \alpha_i y_i \mathbf{x}_i = \mathbf{0} \implies \mathbf{w}^\star = \sum_{i=1}^n \alpha_i^\star y_i \mathbf{x}_i$。
:::

::: {.slide title="支持向量与核技巧（Support Vectors and the Kernel Trick）"}
[工作对偶：支持向量机]{.kicker}

::: {.cols .vc}
::: {.col}
把 $\mathbf{w}^\star = \sum_i \alpha_i^\star y_i \mathbf{x}_i$ 与 $\sum_i \alpha_i y_i = 0$ 代入 $\mathcal{L}$，得到 **SVM 对偶**：

$$\max_{\boldsymbol{\alpha} \succeq \mathbf{0},\, \sum \alpha_i y_i = 0}\;\sum_{i=1}^n \alpha_i - \frac12\sum_{i,j=1}^n \alpha_i \alpha_j\,y_i y_j\,(\mathbf{x}_i^\top\mathbf{x}_j)$$

- **支持向量稀疏性：** 由互补松弛，$\alpha_i^\star > 0$ 只对间隔 $y_i(\mathbf{w}^{\star\top}\mathbf{x}_i + b^\star) = 1$ 上的起作用点成立。
- **核技巧：** 训练与预测只经由内积 $\mathbf{x}_i^\top\mathbf{x}_j \mapsto k(\mathbf{x}_i, \mathbf{x}_j)$ 依赖于 $\mathbf{x}_i$。
:::

::: {.col .fig}
@fig:ch35-opt-svm-margin-support
:::
:::
:::

::: {.slide title="经由投影梯度上升求解 SVM 对偶（Solving the SVM Dual via Projected Gradient Ascent）"}
[工作对偶：支持向量机]{.kicker}

把偏移 $b$ 折进 $\tilde{\mathbf{w}} = (\mathbf{w}, b)$，其中 $\tilde{\mathbf{x}}_i = (\mathbf{x}_i, 1)$，把对偶变成非负卦限上的 $\max_{\boldsymbol{\alpha} \succeq \mathbf{0}}\big(\mathbf{1}^\top\boldsymbol{\alpha} - \tfrac12\boldsymbol{\alpha}^\top\mathbf{Q}\boldsymbol{\alpha}\big)$，经由投影梯度上升求解：

@!constrained-svm-dual

- 全部 $4$ 个正乘子坐落在间隔 $1.0000$ 处，并且 $p^\star = d^\star = 41/98 \approx 0.418367$，间隙为 $10^{-16}$。
:::

::: {.slide title="跨信道的注水功率分配（Water-Filling Power Allocation Across Channels）"}
[工作对偶：注水]{.kicker}

::: {.cols .vc}
::: {.col}
把总功率 $P > 0$ 分配到 $n$ 条噪声底为 $N_i > 0$ 的信道上，以极大化总 Shannon 容量：

$$\max_{\mathbf{P} \succeq \mathbf{0},\; \sum_{i=1}^n P_i = P}\;\; U(\mathbf{P}) = \sum_{i=1}^n \log\!\left(1 + \frac{P_i}{N_i}\right)$$

- **KKT 驻点条件：** 在 $\sum_i P_i = P$ 上有乘子 $\nu$，在 $-P_i \le 0$ 上有 $\lambda_i \ge 0$（$\lambda_i P_i = 0$），驻点条件要求 $\frac{1}{N_i + P_i} = \nu - \lambda_i$。
- **均匀水位 $\theta = 1/\nu^\star$：** 活跃信道填到 $\theta$（$P_i^\star = \max(\theta - N_i,\, 0)$），其中 $\theta$ 求解：
  $$\sum_{i=1}^n \max(\theta - N_i,\, 0) = P$$
:::

::: {.col .fig}
@fig:mdl-opt-water-filling
:::
:::
:::

::: {.slide title="验证注水及其影子价格（Verifying Water-Filling and Its Shadow Price）"}
[工作对偶：注水]{.kicker}

噪声底为 $\mathbf{N} = (0.1, 0.4, 0.8, 1.6, 2.5)$、总预算 $P = 3.0$ 时，二分法找到水位 $\theta$，并验证拉格朗日乘子 $\nu^\star = 1/\theta$ 等于边际容量 $\mathrm{d}U^\star / \mathrm{d}P$：

@!constrained-water-filling

- 三条最安静的信道填到 $N_i + P_i^\star = \theta = 1.433333$，两条噪声信道（$N_i > \theta$）保持干燥（$P_4^\star = P_5^\star = 0$），并且 $\nu^\star = 1/\theta = 0.697674$ 与 $\mathrm{d}U^\star/\mathrm{d}P$ 相符到六位数字。
:::

::: {.slide title="当强对偶失败时：一个显式的对偶间隙（When Strong Duality Fails: An Explicit Duality Gap）"}
[非凸对偶]{.kicker}

要看到为什么强对偶需要凸性，在 $\mathcal{D} = [0, 1]$ 上、约束 $g(x) = x - \tfrac12 \le 0$ 下极小化*凹*目标 $f(x) = -x^2$（$p^\star = f(\tfrac12) = -\tfrac14$）：

$$q(\lambda) = \min_{x \in [0, 1]}\big(-x^2 + \lambda(x - \tfrac12)\big) = \min\!\left(-\frac{\lambda}{2},\; \frac{\lambda}{2} - 1\right) \implies d^\star = q(1) = -\frac12 < -\frac14 = p^\star$$

@!constrained-duality-gap

- 即使 $x = 1/4$ 严格可行（$g(1/4) = -1/4 < 0$），非凸性仍留下严格对偶间隙 $p^\star - d^\star = 1/4$。
:::

::: {.slide title="概念检查：对偶界、价格与水位（Concept Check: Dual Bounds, Prices, and Water Levels）"}
[概念检查]{.kicker}

检验你对对偶证书、影子价格与注水的理解：

1. 在圆盘裁剪问题（$p^\star = 8$）里，一个求解器停在一个可行点，且 $f(\mathbf{x}) = 8.01$。在不找出 $\lambda^\star = 4$ 的情况下，未经优化的乘子 $\lambda = 3$（$q(3) = 7.875$）认证怎样的次优性界？
2. 把 $(3, 4)$ 裁剪到单位圆盘（$\tfrac12(\|\mathbf{x}\|^2 - 1) \le 0$）有 $p^\star(0) = 8$ 与最优乘子 $\lambda^\star = 4$。如果我们把约束放松 $u = \tfrac12$（把圆盘扩大到半径 $r = \sqrt{2}$），影子价格保证 $p^\star(\tfrac12)$ 的怎样一个下界，它与真正的 $p^\star(\tfrac12)$ 相比如何？
3. 在噪声底为 $(0.1, 0.4, 0.8, 1.6, 2.5)$ 的注水里，对 $P = 3$，我们怎样手算出精确水位 $\theta = 1.433333$？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** 弱对偶保证 $p^\star \ge q(3) = 7.875$，立刻认证 $f(\mathbf{x}) - p^\star \le 8.01 - 7.875 = \mathbf{0.135}$。**(2)** 全局灵敏度界保证 $p^\star(\tfrac12) \ge p^\star(0) - \lambda^\star u = 8 - 4(\tfrac12) = \mathbf{6.00}$。精确的新最优值是 $\tfrac12(5 - \sqrt{2})^2 \approx \mathbf{6.43} > 6.00$。**(3)** 猜测 $3$ 条最安静的信道是活跃的，$\sum_{i=1}^3(\theta - N_i) = 3\theta - (0.1 + 0.4 + 0.8) = 3 \implies 3\theta = 4.3 \implies \theta = \mathbf{4.3/3 \approx 1.4333}$，这是相容的，因为 $0.8 < 1.4333 < 1.6$。
:::
:::

::: {.slide title="小结：拉格朗日对偶与共轭（Summary: Lagrangian Duality and Conjugates）"}
[要点]{.kicker}

| 概念 / 定理 | 数学陈述 | 所需假设 | 实际意义 |
| :--- | :--- | :--- | :--- |
| **拉格朗日对偶 $q(\boldsymbol{\lambda}, \boldsymbol{\nu})$** | $\inf_{\mathbf{x} \in \mathcal{D}}\big(f(\mathbf{x}) + \sum_i \lambda_i g_i(\mathbf{x}) + \sum_j \nu_j h_j(\mathbf{x})\big)$ | 无 | 即使对非凸原问题，在 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 上也总是凹的 |
| **弱对偶** | $d^\star = \sup_{\boldsymbol{\lambda} \succeq \mathbf{0}, \boldsymbol{\nu}} q(\boldsymbol{\lambda}, \boldsymbol{\nu}) \le p^\star$ | 无 | 任何对偶可行的 $(\boldsymbol{\lambda}, \boldsymbol{\nu})$ 认证 $p^\star$ 的一个下界 |
| **强对偶（Slater）** | $d^\star = p^\star$ 以及 $\mathcal{L}$ 的鞍点 | 凸原问题 + 严格内部点 $\bar{\mathbf{x}}$ | 对偶间隙为零；KKT 条件既必要又充分 |
| **影子价格** | $p^\star(\mathbf{u}, \mathbf{v}) \ge p^\star(\mathbf{0}, \mathbf{0}) - \boldsymbol{\lambda}^{\star\top}\mathbf{u} - \boldsymbol{\nu}^{\star\top}\mathbf{v}$ | 强对偶（$d^\star = p^\star$） | $\lambda_i^\star = -\partial p^\star/\partial u_i$；把权重衰减等同于范数预算 |
| **Fenchel 共轭 $f^*(\mathbf{y})$** | $\sup_{\mathbf{x}}(\mathbf{y}^\top\mathbf{x} - f(\mathbf{x}))$；$\mathbf{y}^\top\mathbf{x} \le f(\mathbf{x}) + f^*(\mathbf{y})$ | 若正常、闭且凸则 $f^{**} = f$ | 线性约束对偶是 $-f^*(-\mathbf{A}^\top\boldsymbol{\lambda}) - \mathbf{b}^\top\boldsymbol{\lambda}$；$\mathrm{lse}^* = -H$ |
:::
