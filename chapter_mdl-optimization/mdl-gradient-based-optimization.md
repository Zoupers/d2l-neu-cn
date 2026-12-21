# 梯度下降与曲率（Gradient Descent and Curvature）
:label:`sec_mdl-gradient-based-optimization`

实践中，学习率（learning rate）通常靠试错来选：我们挑一个值，盯着损失（loss），训练一旦炸掉就把它调低。因为每一步都朝着损失梯度（gradient）的相反方向走，梯度固定方向，学习率只决定距离。然而距离选得不好，训练要么慢得令人痛苦，要么不稳定。沿梯度的一步可以信任到多远，这个限度又会迫使我们走多少次迭代？

仅仅两个变量的函数就已经把困难暴露出来。考虑椭圆碗 $f(x, y) = \tfrac12(x^2 + 10\,y^2)$，它沿 $y$ 比沿 $x$ 弯曲得陡十倍，并从 $(2, 1)$ 出发，那里 $f = 7$ 且 $\nabla f = (2, 10)$。逆着梯度迈出大小为 $\eta$ 的一步，落在 $(2 - 2\eta,\, 1 - 10\eta)$。取 $\eta = 0.01$，损失几乎不动，只降到 $6.01$。取 $\eta = 0.1$，它陡降到 $1.62$。取 $\eta = 0.25$，它反而*上升*到 $12.4$。这些步每一步都指向下坡；改变的只有步长（step length）。

罪魁是曲率（curvature）。短到能沿陡峭的 $y$ 轴保持安全的一步，沿平坦的 $x$ 轴只能爬行。即便最好的固定学习率，也需要 $69$ 次迭代才能把误差缩小 $10^6$ 倍（六位精度）。把曲率比拉到 $1000$——本章的贯穿例子 $\tfrac12(x_1^2 + 1000\,x_2^2)$——梯度下降（gradient descent）需要 $6{,}908$ 步。加上动量（momentum）把这个计数降到 $315$。我们将在更缓的碗上手算，它的海森矩阵（Hessian） $\mathrm{diag}(1, 10)$ 让每一个数都容易核对，并引用更硬的贯穿例子上对应的计数。

我们分三个阶段建立分析。首先，我们把光滑性（smoothness）形式化，把 :numref:`sec_mdl-multivariable_calculus` 的局部线性近似变成对有限步的保证，得到下降引理（descent lemma） :eqref:`eq_mdl-opt-descent-lemma`。接着，我们在二次函数上精确求解梯度下降，那里曲率之比显现为条件数（condition number），并固定最优步 :eqref:`eq_mdl-opt-optimal-step`。最后，我们引入动量，并导出它的 $\sqrt\kappa$ 收敛定律 :eqref:`eq_mdl-opt-hb-rate`。贯穿本节，我们的方法只尊重曲率而不建模它；直接建模曲率的方法，例如牛顿法（Newton's method），出现在 :numref:`sec_mdl-curvature-methods`。这里我们也假定梯度精确，把小批量（minibatch）训练的带噪声梯度留给 :numref:`sec_mdl-stochastic-gradient-methods`。下面的代码全是普通 NumPy，因此每一次更新都可以直接对照它的方程来读。

```{.python .input #gradient-based-optimization-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #gradient-based-optimization-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #gradient-based-optimization-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #gradient-based-optimization-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 下降方向与光滑性（Descent Directions and Smoothness）
:label:`subsec_mdl-gd-smoothness`

每一步梯度都要回答两个问题：朝哪边走，以及走多远。第一个由一阶泰勒展开（first-order Taylor expansion）立刻给出答案。第二个需要知道梯度本身能变多快——这条假设把局部线性近似变成对有限长度步的保证。

### 最速方向（The Steepest Direction）
:label:`subsec_mdl-descent-directions`

在开篇例子里，我们沿 $-\nabla f$ 迈步，却没有问另一个方向会不会更好。要看出为什么负梯度是自然的选择，把 $f : \mathbb{R}^d \to \mathbb{R}$ 展开到一阶。沿方向 $\mathbf{d}$ 迈出大小为 $\eta > 0$ 的一小步，函数值改变

$$
f(\mathbf{x} + \eta\,\mathbf{d}) = f(\mathbf{x}) + \eta\, \nabla f(\mathbf{x})^\top \mathbf{d} + o(\eta).
$$

在一阶上，改变就是 $\eta$ 乘以方向导数（directional derivative） $\nabla f(\mathbf{x})^\top \mathbf{d}$。只要 $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$，我们就称 $\mathbf{d}$ 是 $\mathbf{x}$ 处的一个**下降方向**（descent direction）。

**命题（下降方向，以及最速的那一个）。** *设 $f$ 在 $\mathbf{x}$ 处可微，且 $\nabla f(\mathbf{x}) \neq \mathbf{0}$。*

1. *若 $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$，则对每一个足够小的 $\eta > 0$，都有 $f(\mathbf{x} + \eta\,\mathbf{d}) < f(\mathbf{x})$。*
2. *在一切单位向量中，方向导数由归一化的负梯度唯一地达到最小：*

$$
\begin{aligned}
\min_{\|\mathbf{d}\| = 1} \nabla f(\mathbf{x})^\top \mathbf{d} &= -\|\nabla f(\mathbf{x})\|, \\
\textrm{attained only at }\mathbf{d} &= -\frac{\nabla f(\mathbf{x})}{\|\nabla f(\mathbf{x})\|}.
\end{aligned}
$$
:eqlabel:`eq_mdl-opt-steepest`

**证明。** 对第一条断言，定义 $\varphi(\eta) = f(\mathbf{x} + \eta\,\mathbf{d})$。由链式法则（chain rule），$\varphi'(0) = \nabla f(\mathbf{x})^\top \mathbf{d} < 0$，因此差商（difference quotient） $(\varphi(\eta) - \varphi(0))/\eta$ 对一切足够小的 $\eta > 0$ 严格为负；于是 $\varphi(\eta) < \varphi(0)$。对第二条断言，Cauchy–Schwarz 不等式给出 $\nabla f(\mathbf{x})^\top \mathbf{d} \ge -\|\nabla f(\mathbf{x})\|\,\|\mathbf{d}\| = -\|\nabla f(\mathbf{x})\|$，对每一个单位向量 $\mathbf{d}$ 成立，等号成立当且仅当 $\mathbf{d}$ 是 $\nabla f(\mathbf{x})$ 的负标量倍数。唯一这样的单位向量是 $-\nabla f(\mathbf{x})/\|\nabla f(\mathbf{x})\|$，并且它达到这个界。$\blacksquare$

在开篇的碗上，$(2, 1)$ 处最速的单位方向是 $-(2, 10)/\sqrt{104} = (-0.196, -0.981)$，斜率为 $-\|\nabla f\| = -10.198$。坐标方向 $(-1, 0)$ 也指向下坡，但斜率温和得多，是 $-2$。事实上，下降方向填满与 $-\nabla f$ 成锐角的向量所构成的整个开半空间；负梯度只是挑出其中最陡的那一个。因为这个结果支配的是斜率（无穷短步的极限），接下来我们检查这些斜率在一小段有限步 $\eta = 0.01$ 上，对四个单位方向预测实际下降有多忠实。

```{.python .input #gradient-based-optimization-steepest-direction}
def f(v):
    return 0.5 * (v[0]**2 + 10 * v[1]**2)

def grad(v):
    return np.array([v[0], 10 * v[1]])

x = np.array([2.0, 1.0])
g = grad(x)
steepest = -g / np.linalg.norm(g)
candidates = [('steepest -grad/|grad|', steepest),
              ('diagonal -(1,1)/sqrt(2)', -np.ones(2) / np.sqrt(2)),
              ('axis     (-1,0)', np.array([-1.0, 0.0])),
              ('uphill   +(1,1)/sqrt(2)', np.ones(2) / np.sqrt(2))]
eta = 0.01
for name, d in candidates:
    print(f'{name}:  slope = {g @ d:+8.4f},  '
          f'f(x + eta d) - f(x) = {f(x + eta * d) - f(x):+.6f}')
```

在 $\eta = 0.01$ 处，每一个实际改变都与 $\eta$ 乘以方向斜率相符到百分之一以内，因此一阶模型对短步是可靠的向导。可微性许诺的不过如此：对足够小的步有下降。“足够小”到底多小，是我们接下来转向的问题。

### 光滑性与下降引理（Smoothness and the Descent Lemma）

**梯度下降**以固定的**步长**（step size）（或学习率） $\eta > 0$ 重复最速下降（steepest descent）步：

$$
\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \nabla f(\mathbf{x}_k).
$$
:eqlabel:`eq_mdl-opt-gd-step`

贯穿本节，$k$ 给迭代编号，我们把 $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$ 简写。一阶泰勒展开为方向 $-\mathbf{g}_k$ 提供了理由，却没有说明可以信任它走多远：一旦迭代点（iterate）走得足够远、梯度显著改变，$\mathbf{g}_k$ 就不再描述 $f$。要认证一个有限步长，我们需要对梯度能变多快有一个界。

**定义（$L$-光滑性）。** 一个可微函数 $f$ 是 **$L$-光滑**（$L$-smooth）的，如果它的梯度每单位距离至多改变 $L$：

$$
\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \;\le\; L\, \|\mathbf{x} - \mathbf{y}\|
\qquad \textrm{for all } \mathbf{x}, \mathbf{y}.
$$
:eqlabel:`eq_mdl-opt-smoothness`

当 $f$ 二次连续可微时，$L$-光滑等价于要求它的海森矩阵的每一个特征值（eigenvalue）都落在 $[-L, L]$ 里。有界特征值通过对从 $\mathbf{y}$ 到 $\mathbf{x}$ 的线段积分海森矩阵，推出 :eqref:`eq_mdl-opt-smoothness`，而逆命题由取差商极限得到（练习 :exref:`ex_mdl-gradient-based-optimization-smoothness-constants`a）。简言之，$L$ 给每一个方向上的曲率设上限。开篇的碗有常值海森矩阵 $\mathrm{diag}(1, 10)$，因此 $L = 10$。相比之下，曲率无界增长的函数没有全局光滑常数：$\tfrac14 x^4$ 有 $f''(x) = 3x^2$，因此不存在有限的全局 $L$。我们稍后会用回溯线搜索（backtracking line search）处理这种情形。

光滑性把局部切平面升级成一个全局上界——一个二次天花板：

$$
f(\mathbf{y}) \;\le\; f(\mathbf{x}) + \nabla f(\mathbf{x})^\top (\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\, \|\mathbf{y} - \mathbf{x}\|^2.
$$
:eqlabel:`eq_mdl-opt-quadratic-ceiling`

几何上，$f$ 的图像在 $\mathbf{x}$ 处绝不会高出它的切平面超过 $\tfrac{L}{2}$ 乘以距离的平方。在证明这条不等式之前，代入一个梯度步 $\mathbf{y} = \mathbf{x} - \eta\,\mathbf{g}$，看两项如何竞争。线性的一阶下降 $\eta\,\|\mathbf{g}\|^2$ 随 $\eta$ 成比例增长，而二次的曲率惩罚 $\tfrac{L}{2}\eta^2\|\mathbf{g}\|^2$ 按 $\eta^2$ 增长。对小的 $\eta$，线性下降获胜；在 $\eta = 2/L$，两项恰好相消。

**命题（下降引理）。** *若 $f$ 是 $L$-光滑的，则梯度步 :eqref:`eq_mdl-opt-gd-step` 满足*

$$
f(\mathbf{x}_{k+1}) \;\le\; f(\mathbf{x}_k) - \eta \left(1 - \tfrac{L\eta}{2}\right) \|\mathbf{g}_k\|^2.
$$
:eqlabel:`eq_mdl-opt-descent-lemma`

*特别地，只要 $0 < \eta < 2/L$ 且 $\mathbf{g}_k \neq \mathbf{0}$，$f$ 就严格下降。保证的下降在 $\eta = 1/L$ 处达到最大，那里 $f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \tfrac{1}{2L}\|\mathbf{g}_k\|^2$。*

**证明。** 我们先建立二次天花板 :eqref:`eq_mdl-opt-quadratic-ceiling`。通过 $\psi(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$（$t \in [0, 1]$）把 $f$ 限制到 $\mathbf{x}$ 与 $\mathbf{y}$ 之间的线段上，于是 $\psi'(t) = \nabla f(\mathbf{x} + t(\mathbf{y}-\mathbf{x}))^\top (\mathbf{y} - \mathbf{x})$。应用微积分基本定理（fundamental theorem of calculus）、Cauchy–Schwarz 以及 Lipschitz 条件 :eqref:`eq_mdl-opt-smoothness`，得到

$$
\begin{aligned}
f(\mathbf{y}) - f(\mathbf{x}) &- \nabla f(\mathbf{x})^\top (\mathbf{y}-\mathbf{x}) \\
&= \int_0^1 \big(\nabla f(\mathbf{x} + t(\mathbf{y}-\mathbf{x})) - \nabla f(\mathbf{x})\big)^\top (\mathbf{y}-\mathbf{x})\, dt \\
&\le \int_0^1 L\,t\, \|\mathbf{y}-\mathbf{x}\|^2\, dt = \tfrac{L}{2}\|\mathbf{y}-\mathbf{x}\|^2.
\end{aligned}
$$

代入梯度步 $\mathbf{y} = \mathbf{x}_k - \eta\,\mathbf{g}_k$ 给出

$$
f(\mathbf{x}_{k+1}) \;\le\; f(\mathbf{x}_k) - \eta\,\|\mathbf{g}_k\|^2 + \tfrac{L}{2}\,\eta^2\, \|\mathbf{g}_k\|^2.
$$

因子 $\eta(1 - L\eta/2)$ 严格为正当且仅当 $0 < \eta < 2/L$，并且它在 $\eta = 1/L$ 处达到最大值。$\blacksquare$

注意证明只比较 $\mathbf{x}_k$ 与通向 $\mathbf{x}_{k+1}$ 的线段上各点之间的梯度，因此只要 $\nabla f$ 在该线段上是 $L$-Lipschitz 就够了。让我们在开篇的碗上检验这条引理，那里 $\|\mathbf{g}\|^2 = 104$ 且 $L = 10$。在 $\eta = 1/L = 0.1$，界保证 $f \le 7 - 104/20 = 1.8$。在 $\eta = 0.01$，它保证 $f \le 7 - 104 \cdot 0.01 \cdot 0.95 = 6.012$。在 $\eta = 0.25 > 2/L$，因子 $1 - L\eta/2$ 变成负的，界升到起始值之上，完全不提供保证。这些界与三步实际达到的值相比有多紧？

```{.python .input #mdl-gradient-based-optimization-smoothness-and-the-descent-lemma}
x, L = np.array([2.0, 1.0]), 10.0
g = grad(x)
for eta in (0.01, 0.1, 0.25):
    bound = f(x) - eta * (1 - L * eta / 2) * (g @ g)
    print(f'eta = {eta:4.2f}:  bound {bound:7.4f},  actual {f(x - eta * g):7.4f}')
```

对两个稳定步，界出奇地紧：$6.0102$ 刚好低于 $6.012$，而 $1.62$ 干净地坐在 $1.8$ 之下。在 $\eta = 0.25$，界 $13.5$ 远高于起始值 $f = 7$，而这一步确实越过到 $12.375$。:numref:`fig_mdl-opt-descent-lemma-slice` 把两条曲线都画成 $\eta$ 的函数。沿搜索方向，$\mathbf{g}^\top\mathrm{diag}(1, 10)\,\mathbf{g} = 1004$，因此真正的目标是抛物线 $7 - 104\,\eta + 502\,\eta^2$，而二次天花板是 $7 - 104\,\eta + 520\,\eta^2$。两条抛物线贴得如此之近，是因为这个梯度几乎指向硬轴，那里的方向曲率接近 $L$。

![开篇例子上的下降引理。从 $(2,1)$ 沿 $-\mathbf{g}$，真正的目标是下面那条抛物线，二次天花板 $f-\eta\|\mathbf{g}\|^2+\tfrac{L}{2}\eta^2\|\mathbf{g}\|^2$ 是上面那条，二者在 $\eta=0$ 处相切。在 $\eta=1/L=0.1$ 处极小化天花板保证 $f\le 1.8$，而这一步达到 $1.62$。越过 $2/L=0.2$ 之后天花板升到起始值之上，什么也不许诺；在 $\eta=0.25$，目标爬到 $12.4$。](../img/mdl-opt-descent-lemma-slice.svg)
:label:`fig_mdl-opt-descent-lemma-slice`

简言之，步 $\eta = 1/L$ 极小化二次天花板，而 $f$ 保证落在那个天花板之下。:numref:`sec_mdl-single_variable_calculus` 在一个变量上展开同样的几何论证。

### 没有凸性的驻点（Stationary Points Without Convexity）

出人意料的是，仅凭下降引理、不要任何凸性（convexity）假设，就已经给一次长运行加上定量限度：梯度不可能永远保持很大。

**命题（梯度下降找到近似驻点）。** *设 $f$ 是 $L$-光滑的，并且以 $f_{\mathrm{low}}$ 为下界，以 $\eta = 1/L$ 运行 :eqref:`eq_mdl-opt-gd-step`。则对每一个 $K \ge 1$，*

$$
\min_{0 \le k < K} \|\nabla f(\mathbf{x}_k)\|^2 \;\le\; \frac{2L\,\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)}{K}.
$$
:eqlabel:`eq_mdl-opt-stationarity-rate`

**证明。** 在 $\eta = 1/L$，下降引理重排为 $\|\mathbf{g}_k\|^2 \le 2L\,(f(\mathbf{x}_k) - f(\mathbf{x}_{k+1}))$。对 $k = 0, \ldots, K-1$ 求和，右端望远镜式地缩成 $2L\,(f(\mathbf{x}_0) - f(\mathbf{x}_K)) \le 2L\,(f(\mathbf{x}_0) - f_{\mathrm{low}})$。因为 $K$ 个数的最小值至多是它们的平均，除以 $K$ 就得到这个界。$\blacksquare$

因此，在前 $K$ 个迭代点里，至少有一个的梯度范数平方是 $O(1/K)$，所用的不过是 $f$ 的一个下界和一个光滑常数。记住这个结果假定全局的 $L$；ReLU 网络并不光滑，因此对它们而言这个界充当理想化模型，而不是形式保证。

然而梯度小并不能保证是极小值。考虑 $f(x, y) = \tfrac12 x^2 + \cos y$，它以 $-1$ 为下界并且是 $1$-光滑的（它的海森矩阵 $\mathrm{diag}(1, -\cos y)$ 的特征值落在 $[-1, 1]$）。从 $(1, 0)$ 以 $\eta = 1$ 开始梯度下降，一步就把 $x$ 推到 $0$，并且从不改变 $y$，因为 $\partial f/\partial y = -\sin y$ 在 $y = 0$ 处消失。算法停在 $(0, 0)$，那里 $f = 1$——一个鞍点（saddle point），$f$ 沿 $x$ 向上弯、沿 $y$ 向下弯，远离 $(0, \pi)$ 处真正的最小值 $-1$。定理仍然成立，因为梯度在鞍点处消失，但它无法告诉我们到达的是哪一种驻点（stationary point）。停滞本身是起点的一次偶然。改为从 $(1, y_0)$ 出发，取任何小的 $y_0 \neq 0$，则每一步 $y \leftarrow y + \eta \sin y$ 都把 $y$ 推得离 $0$ 更远，直到运行安定在一个极小值。一般说来，梯度下降收敛到带负曲率方向的鞍点的那些起点，构成一个测度为零的集合（:numref:`subsec_opt-intro-saddles`），因此随机初始化会避开它，尽管迭代点可能在附近逗留很久。对凸目标，这个问题不会出现：每一个驻点自动是全局极小值（:numref:`sec_mdl-convexity`）。

### 回溯线搜索（Backtracking Line Search）

使用 $\eta = 1/L$ 预先假定我们知道 $L$。实践中我们很少知道，即便存在全局的 $L$，局部曲率也在损失地形上变化，使单独一个全局常数过于保守。**线搜索**（line search）在运行时自适应步长。给定一个候选步 $\eta$，它只在实际下降至少达到一阶模型所预测下降的一个固定比例 $c \in (0, 1)$ 时才接受这一步——即 **Armijo 条件**（Armijo condition）（或充分下降条件） :cite:`Armijo.1966`：

$$
f\big(\mathbf{x} - \eta\, \nabla f(\mathbf{x})\big) \;\le\; f(\mathbf{x}) - c\,\eta\, \|\nabla f(\mathbf{x})\|^2.
$$
:eqlabel:`eq_mdl-opt-armijo`

右端就是线性泰勒预测，只是把它的斜率按 $c$ 缩小。**回溯**（backtracking）从一个乐观的试探步 $\eta_0$ 开始，反复把 $\eta$ 减半，直到 :eqref:`eq_mdl-opt-armijo` 成立。由下降引理，一旦 $1 - L\eta/2 \ge c$，或者说等价地 $\eta \le 2(1-c)/L$，检验就保证通过。因此循环总在有限次减半后终止，并返回一个步 $\eta \ge \min\big(\eta_0,\, (1-c)/L\big)$——落在理论阈值的两倍因子之内——而从不需要事先知道 $L$。

更好的是，这个保证只要求迭代点实际访问的区域上的 $L$。取四次函数 $f(x) = \tfrac14 x^4$，它没有全局的 $L$，从 $x_0 = 3$ 出发，取 $c = \tfrac12$。因为回溯从不增大 $f$，每一个迭代点都留在 $[-3, 3]$ 里，那里 $f''(x) = 3x^2 \le 27$。一个 $\eta \le 1/27$ 的试探步把 $x$ 送到 $x(1 - \eta x^2)$，它落在 $\tfrac23 x$ 与 $x$ 之间，使整条线段都留在 $[-3, 3]$ 里，因此局部上 $L = 27$ 就够了。因为四次函数的曲率在远离原点处很陡、在零附近消失，没有任何单独一个固定步长适合整条轨迹。让我们从 $x_0 = 3$ 比较两种策略：固定步 $\eta = 0.3$（它在原点附近会完全安全）以及从 $\eta_0 = 1$ 开始的回溯。

```{.python .input #gradient-based-optimization-backtracking}
quartic = lambda v: 0.25 * (v ** 4).sum()
quartic_grad = lambda v: v ** 3

x = np.array([3.0])
for _ in range(6):                            # fixed step, too large at x0
    x = x - 0.3 * quartic_grad(x)
print(f'fixed eta = 0.3 from x0 = 3:  |x_6| = {abs(x[0]):.2e}  (diverged)')

x, etas = np.array([3.0]), []
for _ in range(25):                           # backtracking line search
    g = quartic_grad(x)
    eta = 1.0
    while quartic(x - eta * g) > quartic(x) - 0.5 * eta * (g * g).sum():
        eta *= 0.5                            # Armijo fails: halve the step
    x = x - eta * g
    etas.append(eta)
print('accepted steps:', np.array(etas[:8]), '...')
print(f'backtracking from x0 = 3:  f(x_25) = {quartic(x):.2e}  (monotone descent)')
```

固定步立刻爆炸：仅仅六次迭代之后，$|x_6| \approx 6.5 \times 10^{103}$。因为更新 $x \mapsto x(1 - \eta x^2)$ 收缩 $|x|$ 当且仅当 $\eta x^2 < 2$，从 $x_0 = 3$ 出发的固定步在 $\eta < 2/9 \approx 0.22$ 时收敛，高于它则发散。注意这个稳定性阈值是 $2/9$，而不是 $2/f''(x_0) = 2/27$；$2/f''(x_0)$ 法则属于二次函数。朝原点走的一步经历的是 $0$ 与 $x$ 之间 $f''$ 的平均（也就是 $x^2$），而不是它的峰值 $3x^2$。下降引理必须防备线段上最坏情形的曲率，因此只认证真正安全范围的三分之一。

相比之下，回溯在第一步接受 $0.031$。它上一次试探 $0.0625$ 没有通过 Armijo 检验，在这个四次函数上该检验成立当且仅当 $\eta x^2 \le 0.456$（在 $x_0 = 3$ 处大约 $\eta \le 0.05$）。随着迭代点移向原点、曲率变平，被接受的步自动增大（$0.0625, 0.125, 0.25, 0.5, 1.0$，每一个都接近 $0.3/x^2$），因为线搜索当场探测局部曲率。深度学习训练很少使用回溯，因为小批量损失太嘈杂，无法可靠地比较两个候选步，并且每一次试探都要额外一次前向传播（forward pass）。训练通常改为通过调度（schedule）事先指定步长（:numref:`sec_scheduler`）。

### 松弛光滑性与梯度裁剪（Relaxed Smoothness and Gradient Clipping）
:label:`subsec_mdl-relaxed-smoothness`

当迭代点进入高曲率区域时，调度无法作出反应。训练为此使用的防护是梯度裁剪（gradient clipping），而四次函数说明它为什么有效。曲率 $f''(x) = 3x^2$ 无界，但它只在梯度 $f'(x) = x^3$ 也很大的地方才大：$3x^2 \le 4 + |x|^3$ 对每一个 $x$ 成立。一个二次可微函数是 **$(L_0, L_1)$-光滑**的，如果它的曲率以这种方式被它的梯度所界 :cite:`Zhang.He.Sra.ea.2020`：

$$
\|\nabla^2 f(\mathbf{x})\| \;\le\; L_0 + L_1\, \|\nabla f(\mathbf{x})\|
\qquad \textrm{for all } \mathbf{x},
$$
:eqlabel:`eq_mdl-opt-relaxed-smoothness`

其中左端的范数是海森矩阵最大的绝对特征值。令 $L_1 = 0$ 就回到 $L$-光滑，而四次函数以 $L_0 = 4$ 与 $L_1 = 1$ 合格。在这条条件下，下降引理能够认证的步不再是常数 $1/L$。它是 $1/(L_0 + L_1\|\mathbf{g}\|)$ 阶的：梯度小时是固定步，梯度大时是 $1/L_1$ 阶的固定*距离* $\eta\,\|\mathbf{g}\|$。梯度裁剪把 $\mathbf{g}$ 换成 $\min(1, c/\|\mathbf{g}\|)\,\mathbf{g}$（阈值 $c$），以零额外代价走出这种形式的步。在 $c = 1$ 的四次函数上，上面发散的步 $\eta = 0.3$ 现在每次迭代把 $x$ 移动 $0.3$，直到 $|x| \le 1$，并从那里收敛（练习 :exref:`ex_mdl-gradient-based-optimization-relaxed-smoothness`）。

## 二次模型与条件数（The Quadratic Model and the Condition Number）
:label:`subsec_mdl-quadratic-model`

开篇我们许诺解释为什么一只碗要 $69$ 步、另一只要 $6{,}908$ 步。两个目标都是二次函数，而在二次函数上我们可以闭式求解梯度下降。值得注意的是，迭代次数归结为一个单独的量：最大曲率与最小曲率之比。

### 病态山谷（Ill-Conditioned Valleys）

在写任何代数之前，先看 :numref:`fig_mdl-opt-gd-bowl-vs-valley`，它对照两个二次函数上的梯度下降。在圆碗上，迭代点几乎笔直走向最小值。在拉长的山谷里，壁很陡而谷底很平：靠近壁所施加的稳定性上限的任何一步，都会越过山谷并从一壁弹到另一壁，同时沿谷底几乎寸步难进。结果就是经典的之字形轨迹。（所示山谷使用 $\mathrm{diag}(1, 20)$ 与 $\eta = 0.097$，刚好低于它的稳定性上限 $0.1$，产生图注里记下的收缩因子。）

![两个二次函数 $f(\mathbf{x})=\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 上的梯度下降。左：在条件良好的碗上，迭代点几乎笔直走向最小值。右：在病态山谷里，靠近稳定性上限的一步使陡模态越过并交替（因子 $-0.94$），而慢轴每步只收缩 $0.90$。](../img/mdl-opt-gd-bowl-vs-valley.svg)
:label:`fig_mdl-opt-gd-bowl-vs-valley`

二次函数值得完整分析，因为每一个光滑函数在严格极小值附近都看起来像一个二次函数。在带正定海森矩阵 $\mathbf{A}$ 的极小化点 $\mathbf{x}^\star$ 周围，二阶泰勒展开用 $f(\mathbf{x}^\star) + \tfrac12 (\mathbf{x}-\mathbf{x}^\star)^\top \mathbf{A}\, (\mathbf{x}-\mathbf{x}^\star)$ 近似 $f$。把极小化点移到原点并丢掉加性常数，留下我们的模型问题：

$$
\begin{aligned}
f(\mathbf{x}) &= \tfrac12\, \mathbf{x}^\top \mathbf{A}\, \mathbf{x}, \\
&\quad \mathbf{A} \textrm{ symmetric positive definite, with eigenvalues }
0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max}.
\end{aligned}
$$

它的梯度是 $\mathbf{A}\mathbf{x}$，海森矩阵是 $\mathbf{A}$，因此它的光滑常数就是 $L = \lambda_{\max}$。最大曲率与最小曲率之比

$$
\kappa = \frac{\lambda_{\max}}{\lambda_{\min}},
$$

是问题的**条件数**。对我们开篇的碗 $\mathrm{diag}(1, 10)$ 它等于 $10$，对本章的贯穿例子等于 $10^3$。因为 $\mathbf{A}$ 对称正定，$\kappa$ 与 :numref:`subsec_mdl-condition-number` 引入的奇异值比 $\kappa(\mathbf{A})$ 重合。

### 逐模态收缩与稳定性上限（Per-Mode Contraction and the Stability Ceiling）

:numref:`fig_mdl-opt-gd-bowl-vs-valley` 里的之字形直接来自最陡方向所强制的步长上限。要钉住那个上限，并看出它把平坦方向拖慢到何种程度，让我们在二次函数上精确求解梯度下降——一如既往，从一个变量开始。

取 $f(u) = \tfrac{\lambda}{2} u^2$，$\lambda > 0$。一步梯度把 $u_k$ 送到 $u_{k+1} = u_k - \eta\lambda u_k$，因此

$$
u_{k+1} = (1 - \eta\lambda)\, u_k, \qquad u_k = (1 - \eta\lambda)^k\, u_0 .
$$

每一次迭代只是把误差乘以同一个标量因子 $1 - \eta\lambda$。收敛当且仅当 $|1 - \eta\lambda| < 1$，也就是 $0 < \eta < 2/\lambda$。在甜点 $\eta = 1/\lambda$，迭代点一步落到 $0$。对 $1/\lambda < \eta < 2/\lambda$，因子为负，因此 $u_k$ 每一步翻转符号，同时向零收缩。例如对 $\lambda = 10$，$\eta = 0.1$ 给出因子 $0$，$\eta = 0.19$ 给出 $-0.9$，而 $\eta = 0.21$ 给出 $-1.1$，于是发散。

$d$ 维二次函数保持完全相同的结构。因为 $\nabla f(\mathbf{x}) = \mathbf{A}\mathbf{x}$，更新 :eqref:`eq_mdl-opt-gd-step` 变成

$$
\mathbf{x}_{k+1} = (\mathbf{I} - \eta \mathbf{A})\, \mathbf{x}_k .
$$

每一步施加同一个线性算子，因此 $k$ 步之后 $\mathbf{x}_k = (\mathbf{I} - \eta\mathbf{A})^k\mathbf{x}_0$。因为 $\mathbf{A}$ 对称，它承认一组标准正交的特征向量基（:numref:`sec_mdl-eigendecompositions`）。在这组特征基里用坐标 $u_i^{(k)}$ 表示 $\mathbf{x}_k$。矩阵 $\mathbf{I} - \eta\mathbf{A}$ 共享同一组特征向量，特征值为 $1 - \eta\lambda_i$，因此坐标完全解耦并独立演化：

$$
u_i^{(k+1)} = (1 - \eta \lambda_i)\, u_i^{(k)},
\qquad \textrm{hence} \qquad
u_i^{(k)} = (1 - \eta \lambda_i)^k\, u_i^{(0)}.
$$
:eqlabel:`eq_mdl-opt-per-mode`

因此，$d$ 维二次函数上的梯度下降不过是单变量递推的 $d$ 份独立副本——每个特征值一份，或称一个**模态**（mode）。从因子 $1 - \eta\lambda_i$ 立刻得到两条推论：

* **收敛**要求每一个模态都有 $|1 - \eta \lambda_i| < 1$，这归结为 $0 < \eta < 2/\lambda_{\max} = 2/L$。这个阈值就是**稳定性上限**（stability ceiling）。在二次函数上，下降引理保证为充分的界 $2/L$ 也严格必要。把 $\eta$ 推过它，最硬模态的因子就降到 $-1$ 以下：那个坐标以增长的振幅振荡，即便所有其他模态都干净地衰减。
* **速度**由最慢的模态支配。误差范数按 $\rho(\eta)^k$ 衰减，其中 $\rho(\eta) = \max_i |1 - \eta\lambda_i|$ 是 $\mathbf{I} - \eta\mathbf{A}$ 的**谱半径**（spectral radius）——最大的特征值模。

在 $\mathbf{A} = \mathrm{diag}(1, 10)$ 上，稳定性上限是 $\eta = 0.2$。在运行下面的扫描之前，预测从 $(1, 1)$ 出发 $60$ 步之后哪个步长留下最小误差：谨慎的 $0.02$、下降引理偏爱的 $0.1 = 1/L$，还是更靠近上限的某个值？

```{.python .input #gradient-based-optimization-eta-sweep}
A = np.diag([1.0, 10.0])                      # eigenvalues 1 and 10, so L = 10
x0 = np.array([1.0, 1.0])

def run_gd(A, x0, eta, steps):
    xs = [x0]
    for _ in range(steps):
        xs.append(xs[-1] - eta * (A @ xs[-1]))
    return np.array(xs)

print(' eta    |1-eta*1|  |1-eta*10|  spectral radius   |x_60|')
for eta in [0.02, 0.10, 2 / 11, 0.19, 0.20, 0.21]:
    f1, f10 = abs(1 - eta * 1.0), abs(1 - eta * 10.0)
    print(f'{eta:5.3f}    {f1:6.3f}     {f10:6.3f}        {max(f1, f10):6.3f}     '
          f'{np.linalg.norm(run_gd(A, x0, eta, 60)[-1]):9.1e}')
```

谨慎的 $\eta = 0.02$ 安全但迟缓（$\rho = 0.98$， $60$ 步之后留下误差 $0.3$）。在 $\eta = 0.1$，硬模态一步消失，然而慢模态仍把总速率限制在 $\rho = 0.9$。有趣的是，$\eta = 0.19$ 共享完全相同的速率 $\rho = 0.9$，原因相反：现在硬模态以因子 $-0.9$ 振荡。介于二者之间，$\eta = 2/11 \approx 0.182$ 平衡两个极端，并以两个数量级胜过其他每一个选择（$\rho = 0.818$，误差 $8.3 \times 10^{-6}$）。刚好在上限 $\eta = 0.2$，硬模态的因子是 $-1$，永远在 $\pm 1$ 之间翻转，因此 $\|\mathbf{x}_{60}\| = 1.0$。刚迈过它到 $\eta = 0.21$，六十次迭代就把误差放大到 $3 \times 10^{2}$。

### 最优步（The Optimal Step）

在稳定范围内，哪个固定步长 $\eta$ 收敛最快？扫描直接指向答案：平衡两个极端模态。对任何固定的 $\eta$，映射 $\lambda \mapsto |1 - \eta\lambda|$ 描出一条 V 形，顶点在 $\lambda = 1/\eta$。在区间 $[\lambda_{\min}, \lambda_{\max}]$ 上，V 形函数在某一个端点达到最大值，因此 $\rho(\eta) = \max\big(|1 - \eta\lambda_{\min}|,\, |1 - \eta\lambda_{\max}|\big)$。一旦 $\eta$ 越过 $1/\lambda_{\max}$，再增大它会帮助 $\lambda_{\min}$ 处的慢模态，同时伤害 $\lambda_{\max}$ 处的硬模态。

**命题（二次函数上的最优固定步）。** *对 $f(\mathbf{x}) = \tfrac12 \mathbf{x}^\top \mathbf{A} \mathbf{x}$，收敛因子 $\rho(\eta) = \max_i |1 - \eta\lambda_i|$ 由下式极小化*

$$
\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}},
\qquad
\rho(\eta^\star) = \frac{\kappa - 1}{\kappa + 1},
\qquad \kappa = \frac{\lambda_{\max}}{\lambda_{\min}}.
$$
:eqlabel:`eq_mdl-opt-optimal-step`

**证明。** 对每一个 $\eta$，我们有 $\rho(\eta) \ge \max(1 - \eta\lambda_{\min},\, \eta\lambda_{\max} - 1)$，而两个数的最大值至少是它们的任何凸组合。选取权重 $\lambda_{\max}/(\lambda_{\min}+\lambda_{\max})$ 与 $\lambda_{\min}/(\lambda_{\min}+\lambda_{\max})$，使 $\eta$ 项干净地相消：

$$
\rho(\eta) \;\ge\; \frac{\lambda_{\max}(1 - \eta\lambda_{\min}) + \lambda_{\min}(\eta\lambda_{\max} - 1)}{\lambda_{\min} + \lambda_{\max}}
= \frac{\lambda_{\max} - \lambda_{\min}}{\lambda_{\max} + \lambda_{\min}} = \frac{\kappa - 1}{\kappa + 1}.
$$

等号仅当两项一致时成立，$1 - \eta\lambda_{\min} = \eta\lambda_{\max} - 1$，解得 $\eta = \eta^\star$。在 $\eta^\star$，两个端点都等于 $(\kappa - 1)/(\kappa + 1)$，而 V 形使每一个内部特征值都低于那个高度，因此界被达到。$\blacksquare$

:numref:`fig_mdl-opt-eta-tent` 在 $\mathrm{diag}(1, 10)$ 上说明这个证明：最优的 V 是两个端点坐在同一高度的那一个。这里 $\eta^\star = 2/11$ 且 $\rho = 9/11 = 0.818$，因此获得六位数字需要 $\log 10^6/\log(11/9) \approx 69$ 步。在本章的贯穿例子上（$\kappa = 1000$），$\rho = 999/1001$，同样的六位数字需要 $6{,}908$ 步。

![逐模态收缩因子 $|1-\eta\lambda|$ 形成一条 V，顶点在 $\lambda = 1/\eta$，收敛因子 $\rho(\eta)$ 是它在极端特征值 $\lambda_{\min} = 1$ 与 $\lambda_{\max} = 10$ 处取值的较大者。选取 $\eta = 0.1$ 立刻消去硬模态，却让慢模态以 $0.9$ 收缩；最优步 $\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$ 把两个端点都均衡在 $(\kappa-1)/(\kappa+1) = 9/11$。降低任何一个端点都会抬高另一个。](../img/mdl-opt-eta-tent.svg)
:label:`fig_mdl-opt-eta-tent`

当 $\kappa = 1$（一只完全圆的碗）时，$\rho = 0$，一步就落到最小值。对大的 $\kappa$，$(\kappa-1)/(\kappa+1) \approx 1 - 2/\kappa$，因此 $\log(1/\rho) \approx 2/\kappa$，把误差缩小 $\epsilon$ 倍大约需要 $\tfrac{\kappa}{2}\log\tfrac1\epsilon$ 次迭代：**梯度下降的迭代次数随条件数线性增长**。瓶颈用一句话就容易看清：稳定性迫使步服从最硬的模态，$\eta \lesssim 2/\lambda_{\max}$，留下最平的模态每次迭代只前进 $\eta\,\lambda_{\min} \approx 2/\kappa$。

在 $\eta^\star$，因子 $\rho$ 甚至比渐近速率更强。在 $\mathrm{diag}(1, 10)$ 上，两个逐模态因子是 $+9/11$ 与 $-9/11$（扫描里 $\eta = 2/11$ 那一行）：慢模态单调收缩，而硬模态符号交替。因为两个坐标按同一幅度收缩，$\|\mathbf{x}_k\|$ 在每一步都按 $(\kappa-1)/(\kappa+1)$ 收缩，而不只是平均如此。

### 稳定性边界（The Edge of Stability）
:label:`subsec_mdl-edge-of-stability`

稳定性上限暗示神经网络的一条简单配方：计算**锐度**（sharpness），即最大的海森矩阵特征值 $\lambda_{\max}(\nabla^2 f)$，并令 $\eta < 2/\lambda_{\max}$。实践中，训练神经网络并不配合，因为海森矩阵沿轨迹演化。在全批量梯度下降下，锐度通常爬升直到大约碰到 $2/\eta$，然后就在那个阈值附近徘徊；与此同时，尽管损失在许多单个步上向上跳，长期来看它仍在下降 :cite:`Cohen.Kaur.Li.ea.2021`。:numref:`subsec_gd-edge-of-stability` 在一个小的 $\tanh$ 网络上运行这个实验并详细考察它。这里我们问一个更窄的问题：我们的二次模型能解释这一行为的多少？

大约一半。在海森矩阵的特征基里，最高模态的乘子是 $1 - \eta\lambda_{\max}$，它恰好在 $\lambda_{\max} > 2/\eta$ 时降到 $-1$ 以下。那个坐标随后以增长的振幅交替符号，解释了总体上向下的损失为何能在单个步上尖峰。然而在固定的二次函数上，那种增长会跑到无穷。把锐度拉回来的东西位于二次近似之外：二次模型忽略的三阶泰勒项，把振荡变成朝更平、锐度更低区域的逐渐漂移 :cite:`Damian.Nichani.Lee.2023`。练习 :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum` 表明，加上动量会把这个稳定性阈值移到 $(2 + 2\beta)/\eta$。

### 从二次函数到凸函数（From Quadratics to Convex Functions）

超出二次函数仍然留下来的，是对 $\kappa$ 的线性依赖。一个可微函数是凸的，如果它落在它的每一张切平面之上或之上方；它是 $\mu$-强凸（$\mu$-strongly convex）的，如果它以二次余量高出它们，$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y} - \mathbf{x}\|^2$ 对一切 $\mathbf{x}, \mathbf{y}$ 成立；:numref:`sec_mdl-convexity` 展开这两个概念。若 $f$ 是 $L$-光滑且 $\mu$-强凸的，则在每一点它都被夹在曲率为 $\mu$ 与 $L$ 的两个二次函数之间。比值 $\kappa = L/\mu$ 取代 $\lambda_{\max}/\lambda_{\min}$，并且以 $\eta = 1/L$ 的梯度下降满足

$$
f(\mathbf{x}_k)-f^\star \le \Big(1-\frac{1}{\kappa}\Big)^k\big(f(\mathbf{x}_0)-f^\star\big),
$$
:eqlabel:`eq_mdl-opt-gd-rate-strongly-convex`

这再次需要 $O(\kappa\log\tfrac1\epsilon)$ 次迭代。若 $f$ 光滑且凸但不是强凸的，梯度下降仍然收敛到全局最优，尽管速率更慢，是次线性的 $O(1/k)$；把凸性完全丢掉，就只剩下驻点界 :eqref:`eq_mdl-opt-stationarity-rate`。证明依赖凸性，并在 :numref:`subsec_mdl-convergence-rates` 中展开，那里也把这些一般界与二次函数上达到的更锐速率作比较。

## 动量与加速（Momentum and Acceleration）
:label:`subsec_mdl-momentum-acceleration`

梯度下降需要 $O(\kappa)$ 次迭代，因为单独一个步长必须同时迁就最硬与最平的模态。动量每步仍只求一次梯度，却改变更新法则，使两个模态能以同一速率收缩。

### 重球动量（Heavy-Ball Momentum）

山谷的几何立刻暗示该改什么。沿陡壁，相继的梯度指向相反方向（:numref:`fig_mdl-opt-gd-bowl-vs-valley` 里的之字形），因此平均近期梯度会抵消振荡。沿平坦谷底，相继的梯度很小但始终对齐，因此把它们累加起来会积蓄速度。一个简单机制同时做到这两件事：给迭代点一个带记忆的速度。**重球动量**（heavy-ball momentum） :cite:`Polyak.1964` 用下式取代普通梯度步

$$
\mathbf{v}_{k+1} = \beta\, \mathbf{v}_k - \eta\, \nabla f(\mathbf{x}_k),
\qquad
\mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{v}_{k+1},
$$
:eqlabel:`eq_mdl-opt-heavy-ball`

其中 $\beta \in [0, 1)$ 是动量参数。速度 $\mathbf{v}_k$ 是过去梯度的指数衰减和。因为 $\mathbf{v}_k = \mathbf{x}_k - \mathbf{x}_{k-1}$，消去 $\mathbf{v}$ 得到等价的两步形式

$$
\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \nabla f(\mathbf{x}_k) + \beta\,(\mathbf{x}_k - \mathbf{x}_{k-1}).
$$

每一次更新走一个梯度步，并加上 $\beta$ 倍的上一次位移；令 $\beta = 0$ 就回到普通梯度下降。

在二次函数上，模态再次解耦。在梯度为 $\lambda u_k$ 的单个模态里，两步更新写成 $u_{k+1} = (1 + \beta - \eta\lambda)\, u_k - \beta\, u_{k-1}$，因此每一个迭代点依赖它的两个前驱。这种形式的二阶递推是阻尼谐振子的离散对应——一只在碗里滚动、摩擦为 $1 - \beta$ 的重球——其中 $\beta$ 控制阻尼。

:numref:`fig_mdl-opt-momentum-damping` 在 $\mathrm{diag}(1, 10)$ 上展示由此得到的三种体制，全部使用梯度下降的最优步 $\eta = 2/11$。动量太小时，路径像普通梯度下降那样之字形。动量刚好时，它在一次越过之后平滑地安定下来。动量太大时，球带着过多惯性，绕着最小值螺旋。接下来，我们给三种体制都附上精确收敛速率——并发现达到可能最快的速率还要求更大的步长。

![$\kappa=10$ 山谷 $\tfrac12(x^2+10y^2)$ 上的重球，三次运行都使用梯度下降的步 $\eta=2/11$。动量太小会像梯度下降那样之字形（硬模态的系数 $1+\beta-\eta\lambda_{\max}$ 为负，给出负实根）；这个步的临界阻尼 $\beta$ 最快；动量太大会绕最小值螺旋。达到最优 $\sqrt\kappa$ 速率 $0.52$ 需要 :eqref:`eq_mdl-opt-hb-tuning` 的更大步 $\eta_{\mathrm{HB}}$，在那个步上 $\beta=0.05$ 会发散。](../img/mdl-opt-momentum-damping.svg)
:label:`fig_mdl-opt-momentum-damping`

### $\sqrt{\kappa}$ 定律（The $\sqrt{\kappa}$ Law）

我们现在证明，配上正确的一对 $(\eta, \beta)$，每一个模态都以相同速率 $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ 收缩。对 $\kappa = 10$，这一对最优值是 $\beta^\star \approx 0.27$ 与 $\eta_{\mathrm{HB}} \approx 0.23$，把收缩因子从梯度下降的 $0.82$ 降到 $0.52$——用 $27$ 步而不是 $69$ 步达到六位数字。值得注意的是，整个结果来自关于一个模态的单独一条代数事实。

**命题（重球以 $\sqrt\beta$ 收缩每一个模态）。** *设 $0 < \beta < 1$。在 $f(u) = \tfrac{\lambda}{2}u^2$ 上，重球迭代点服从 $u_{k+1} = (1 + \beta - \eta\lambda)u_k - \beta u_{k-1}$。只要 $(1 - \sqrt\beta)^2 \le \eta\lambda \le (1 + \sqrt\beta)^2$，特征多项式的两个根的模都是 $\sqrt\beta$，并且对 $k \ge 1$ 有 $|u_k| \le C\,k\,\beta^{k/2}$，其中常数 $C$ 依赖于 $u_0$、$u_1$ 与 $\eta\lambda$。线性因子 $k$ 只在两个端点需要，那里根是重根。*

**证明。** 把试探解 $u_k = z^k$ 代入递推并除以 $z^{k-1}$，得到特征方程

$$
z^2 - (1 + \beta - \eta\lambda)\, z + \beta = 0.
$$
:eqlabel:`eq_mdl-opt-hb-char-poly`

两个根的乘积是 $\beta$。每当判别式 $(1 + \beta - \eta\lambda)^2 - 4\beta$ 为负，它们就构成一对复共轭，也就是当 $|1 + \beta - \eta\lambda| < 2\sqrt\beta$，重排为 $(1 - \sqrt\beta)^2 < \eta\lambda < (1 + \sqrt\beta)^2$。因为复共轭 $z, \bar z$ 满足 $|z|^2 = z\bar z = \beta$，两个根的模都是 $\sqrt\beta$，与 $\lambda$ 无关，而通解 $u_k = a z^k + b \bar z^k$ 满足 $|u_k| \le (|a| + |b|)\beta^{k/2}$。在两个端点，判别式消失，我们得到二重实根 $(1 + \beta - \eta\lambda)/2 = \pm\sqrt\beta$。重根 $z$ 给出通解 $u_k = (a + bk)z^k$，这就解释了额外的因子 $k$。$\blacksquare$

**推论（调参）。** 把两个极端模态刚好放在复根区间的端点：$\eta\lambda_{\min} = (1 - \sqrt\beta)^2$ 与 $\eta\lambda_{\max} = (1 + \sqrt\beta)^2$。每一个中间特征值于是落在区间之内，因此每一个模态的根的模都是 $\sqrt\beta$。取平方根给出 $\sqrt{\eta\lambda_{\max}} - \sqrt{\eta\lambda_{\min}} = 2\sqrt\beta$ 与 $\sqrt{\eta\lambda_{\max}} + \sqrt{\eta\lambda_{\min}} = 2$。从第二个方程解出 $\eta$，并用第一个除以第二个，得到 $\sqrt\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$。配上调参

$$
\eta_{\mathrm{HB}} = \left(\frac{2}{\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}}}\right)^{\!2},
\qquad
\beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^{\!2},
$$
:eqlabel:`eq_mdl-opt-hb-tuning`

重球以速率

$$
\rho_{\mathrm{HB}} = \sqrt{\beta^\star} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}
\;\approx\; 1 - \frac{2}{\sqrt{\kappa}}.
$$
:eqlabel:`eq_mdl-opt-hb-rate`

收缩每一个模态。

把这与 :eqref:`eq_mdl-opt-optimal-step` 比较：动量用 $\sqrt\kappa$ 取代 $\kappa$，把迭代复杂度从 $O(\kappa \log \tfrac1\epsilon)$ 砍到 $O(\sqrt{\kappa} \log \tfrac1\epsilon)$ :cite:`Polyak.1964`。在有限的 $k$，两个极端模态处的重根加上一份适度的对数开销：误差按 $k\rho^k$ 缩放，因此由 $\log(1/\rho) \approx 2/\sqrt\kappa$，达到精度 $\epsilon$ 求解 $k \approx \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)$——渐近定律加上 $\sqrt\kappa\log\kappa$ 阶的校正。

:numref:`fig_mdl-opt-hb-eigenvalues` 对 $\kappa = 10$ 把这个证明画出来。左边，主导根的模在整个复根区间上平坦地停在 $\sqrt\beta$。右边，在复平面里，每一个模态的根对都端正地落在半径 $\sqrt{\beta^\star} = 0.52$ 的圆上，而梯度下降的实乘子伸到 $\pm 0.82$。通过允许根离开实轴，动量让硬模态与平模态共享单独一个小的模，而不迫使平模态以 $1 - 2/\kappa$ 爬行。

命题也解释了 :numref:`fig_mdl-opt-momentum-damping` 里三条轨迹的精确速率，那里 $\eta = 2/11$ 把两个模态放在 $\eta\lambda = 0.18$ 与 $1.82$。在 $\beta = 0.85$，两个模态都严格落在区间之内：收缩速率是 $\sqrt{0.85} = 0.92$，复根产生螺旋式越过。区间仍能捕获慢模态的最小 $\beta$，$\beta = (1 - \sqrt{2/11})^2 \approx 0.33$，是这个步长的最快选择，达到速率 $0.57$。在 $\beta = 0.05$，区间 $[0.60, 1.50]$ 两个模态都错过：慢模态得到实根 $0.81$，而硬模态得到负实根，每一步翻转符号——这种交替是连续时间物理振子永远产生不了的。

![在 :eqref:`eq_mdl-opt-hb-tuning` 的调参下、$\kappa=10$ 例子上的重球。(a) 对固定的 $\beta$，较大根的模在根为复数的地方平坦地停在 $\sqrt\beta$；最优调参把两个极端模态放在那个区间的两端。(b) 在复平面里，每一个模态的根对（以其特征值 $\lambda$ 标记）落在半径 $\sqrt{\beta^\star}=0.52$ 的圆上，而梯度下降的因子在实轴上铺满 $[-0.82,0.82]$。极端模态是重根，产生误差里的因子 $k$。](../img/mdl-opt-hb-eigenvalues.svg)
:label:`fig_mdl-opt-hb-eigenvalues`

要注意这条 $\sqrt\kappa$ 定理严格只对二次函数成立。:citet:`Lessard.Recht.Packard.2016` 构造了一个一维、光滑、强凸的函数，在其上按 :eqref:`eq_mdl-opt-hb-tuning` 调参的重球从某些初始化出发不能收敛，把迭代点困在一个稳定的极限环里（练习 :exref:`ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle`）。因此，深度学习里重球动量的广泛使用 :cite:`Sutskever.Martens.Dahl.ea.2013` 依赖局部二次图像与经验成功，而不是一条全局收敛定理。

### Nesterov 的前瞻（Nesterov's Look-Ahead）

一个小改动就能恢复全局保证：不在当前位置 $\mathbf{x}_k$ 求梯度，而在动量即将把我们带到的前瞻点 $\mathbf{x}_k + \beta\,\mathbf{v}_k$ 求梯度。**Nesterov 加速梯度**（Nesterov's accelerated gradient） :cite:`Nesterov.1983` 按

$$
\mathbf{v}_{k+1} = \beta\, \mathbf{v}_k - \eta\, \nabla f(\mathbf{x}_k + \beta\, \mathbf{v}_k),
\qquad
\mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{v}_{k+1}.
$$
:eqlabel:`eq_mdl-opt-nesterov`

更新。求值点的这次平移是与重球的唯一差别。直观上，如果动量即将把迭代点带过最小值，前瞻点处的梯度已经指回上坡，并在越过发生之前刹车。

**命题（二次函数上的 Nesterov）。** *设 $\kappa = L/\mu$。取 $\eta = 1/L$ 与 $\beta = (\sqrt\kappa - 1)/(\sqrt\kappa + 1)$，特征值落在 $[\mu, L]$ 的二次函数的每一个模态，其特征根的模至多为 $1 - 1/\sqrt\kappa$，并且在慢模态 $\lambda = \mu$ 处有重根。因此误差被 $C\,k\,(1 - 1/\sqrt\kappa)^k$ 所界。*

**证明。** 在特征值为 $\lambda$ 的单个模态里，记 $a = 1 - \eta\lambda \in [0, 1 - 1/\kappa]$。速度更新变成 $v_{k+1} = a\beta v_k - \eta\lambda u_k$，给出 $u_{k+1} = a u_k + a\beta v_k$。代入 $v_k = u_k - u_{k-1}$ 得到递推 $u_{k+1} = (1 + \beta)a\,u_k - \beta a\,u_{k-1}$，其特征多项式 $z^2 - (1 + \beta)a\,z + \beta a$ 的判别式是 $a\,[(1 + \beta)^2 a - 4\beta]$。对我们选取的 $\beta$，$(1 + \beta)^2 = 4\kappa/(\sqrt\kappa + 1)^2$。在慢模态 $a = (\kappa - 1)/\kappa$，方括号算出 $4(\kappa - 1)/(\sqrt\kappa + 1)^2 - 4\beta = 4\beta - 4\beta = 0$，给出重根 $(1 + \beta)a/2 = (\sqrt\kappa - 1)/\sqrt\kappa = 1 - 1/\sqrt\kappa$。每一个更硬的模态有更小的 $a$，使方括号严格为负，产生复根（或当 $a = 0$ 时根为 $0$），模为 $\sqrt{\beta a} < \sqrt{\beta(1 - 1/\kappa)} = 1 - 1/\sqrt\kappa$。$\blacksquare$

在二次函数上，Nesterov 的收缩因子对 $\kappa = 10$ 是 $0.684$，对 $\kappa = 100$ 是 $0.900$，对 $\kappa = 1000$ 是 $0.968$——略慢于重球的 $0.519$、$0.818$ 与 $0.939$，却保持同样的 $\sqrt\kappa$ 缩放。关键是，与重球不同，Nesterov 方法把保证保持到二次函数之外，我们在此不加证明地陈述 :cite:`Nesterov.2018`。在每一个 $\mu$-强凸、$L$-光滑的函数上，带同一常数 $\beta$ 的 Nesterov 更新满足 $f(\mathbf{x}_k) - f^\star \le C\,(1 - 1/\sqrt\kappa)^k$。（注意单位：这界的是函数间隙 $f - f^\star$，它按距离的平方缩放，因此它的指数是二次命题里指数的一半。）在没有强凸性的光滑凸函数上，调度 $\beta_k \to 1$ 达到 $f(\mathbf{x}_k) - f^\star = O(1/k^2)$，改进梯度下降的 $O(1/k)$。而且这种速度一般不能被击败：任何只从过去梯度建造迭代点的方法，都不能在最坏情形下超过 $O(1/k^2)$ 或 $\sqrt\kappa$ 依赖，只要维数相对迭代次数很大 :cite:`Nemirovski.Yudin.1983`。练习 :exref:`ex_mdl-gradient-based-optimization-first-order-lower-bound` 构造证明这个极限的最坏情形函数。

现在让我们核对本节开头引用的迭代次数。在 $\mathrm{diag}(1, \kappa)$ 上从 $(1, 1)$ 出发，获得六位数字应当让梯度下降大约花费 $\tfrac{\kappa}{2}\log 10^6 \approx 6.9\,\kappa$ 步，而重球略多于 $6.9\sqrt\kappa$。

```{.python .input #gradient-based-optimization-momentum}
def iterations(lam, eta, beta=0.0, lookahead=False, tol=1e-6):
    """Steps until |x_k| <= tol |x_0| on f(x) = sum_i lam_i x_i^2 / 2."""
    x, v = np.array([1.0, 1.0]), np.zeros(2)
    n0 = np.linalg.norm(x)
    for k in range(1, 10**6):
        g = lam * (x + beta * v) if lookahead else lam * x
        v = beta * v - eta * g
        x = x + v
        if np.linalg.norm(x) <= tol * n0:
            return k

print('kappa      GD   heavy ball   Nesterov     GD/kappa   HB/sqrt(kappa)')
for kappa in [10.0, 100.0, 1000.0]:
    lam, sk = np.array([1.0, kappa]), np.sqrt(kappa)
    gd = iterations(lam, 2 / (1 + kappa))
    hb = iterations(lam, (2 / (1 + sk))**2, ((sk - 1) / (sk + 1))**2)
    na = iterations(lam, 1 / kappa, (sk - 1) / (sk + 1), lookahead=True)
    print(f'{kappa:5.0f} {gd:7d} {hb:9d} {na:10d}      '
          f'{gd / kappa:7.1f}     {hb / sk:7.1f}')
```

表格确认每一条预言。梯度下降的步数除以 $\kappa$ 钉在 $6.9$，在 $\kappa = 1000$ 达到 $6{,}908$ 次迭代，而重球只用 $315$ 步完成。注意重球的比值 $k/\sqrt\kappa$ 轻轻向上漂移（$8.5$、$9.3$、$10.0$），因为每一个极端模态都有重根：它的 $2\times 2$ 迭代矩阵形成一个若当块（Jordan block），一个只有单独一个特征向量的重特征值（:numref:`subsec_mdl-jordan`），它的 $k$ 次幂带进因子 $k$。精炼预言 $k \approx \tfrac{\sqrt\kappa}{2}(\log 10^6 + \log k)$ 匹配得很近（$8.6$、$9.2$、$9.8$），并且在 $\kappa = 10^4$，重球走 $1{,}056$ 步，比值为 $10.6$（练习 :exref:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`）。Nesterov 在 $\kappa = 1000$ 的 $508$ 次迭代干净地坐在二者之间，正如它的收缩因子 $0.968$ 对重球的 $0.939$ 所预言。因为三种方法每步都只求一次梯度，动量的加速不花额外的梯度工作。然而 $\sqrt\kappa$ 也是单靠梯度所能达到的极限：由一阶下界，任何只从过去梯度建造的方法都不能在高维里胜过它。要彻底去掉对 $\kappa$ 的依赖，需要一步真正建模曲率（:numref:`sec_mdl-curvature-methods`）。

## 小结

光滑性给梯度步可以信任多远设上限：在 $L$-光滑目标上，下降保证到 $\eta = 2/L$。在二次函数上，最好的固定步每次迭代把误差收缩 $(\kappa - 1)/(\kappa + 1)$，迫使步数随条件数 $\kappa$ 线性增长，因为稳定性由最硬的模态支配，而进展由最平的模态支配。动量把每一个模态均衡在共享收缩速率 $\sqrt\beta$，它调好的因子 $(\sqrt\kappa - 1)/(\sqrt\kappa + 1)$ 在不花额外梯度代价的情况下把迭代次数从 $O(\kappa)$ 砍到 $O(\sqrt\kappa)$。在神经网络上，锐度上升到所选步长的稳定性上限 $2/\eta$，二次模型只部分解释这一现象。三个问题仍然开放：当优化器直接建模曲率时能达到什么（:numref:`sec_mdl-curvature-methods`），驻点何时保证是全局极小值（:numref:`sec_mdl-convexity`），以及梯度带噪声时有什么改变（:numref:`sec_mdl-stochastic-gradient-methods`）。

## 练习

1. **预条件下降方向。** :numref:`subsec_mdl-descent-directions` 的命题用欧氏范数度量方向的长度。选择不同的范数会得到不同的最速下降方向。
    1. 证明对每一个正定矩阵 $\mathbf{P}$，$\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ 是下降方向。
    1. 用 $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\, \mathbf{d}}$ 度量长度。证明在 $\|\mathbf{d}\|_{\mathbf{P}} = 1$ 上 $\nabla f(\mathbf{x})^\top \mathbf{d}$ 的极小化点与 $-\mathbf{P}^{-1}\nabla f(\mathbf{x})$ 成比例，并指出恢复牛顿方向 $-\big(\nabla^2 f(\mathbf{x})\big)^{-1}\nabla f(\mathbf{x})$ 的那个 $\mathbf{P}$，后者是 :numref:`sec_mdl-curvature-methods` 的主题。换元 $\mathbf{u} = \mathbf{P}^{1/2}\mathbf{d}$ 把问题化到欧氏情形。
   :exlabel:`ex_mdl-gradient-based-optimization-show-that-is-de`

1. [code] **光滑常数。** :eqref:`eq_mdl-opt-smoothness` 的光滑常数 $L$ 给 $f$ 的曲率定界，而对逻辑损失它可以直接从数据算出。
    1. 设 $f$ 二次连续可微并且 $L$-光滑。证明对一切 $\mathbf{x}$ 与 $\mathbf{v}$ 有 $\|\nabla^2 f(\mathbf{x})\,\mathbf{v}\| \le L\,\|\mathbf{v}\|$，并得出每一个海森矩阵特征值都落在 $[-L, L]$。这建立了 :eqref:`eq_mdl-opt-smoothness` 之后所述等价的逆方向。
    1. 考虑

       $$
       f(\mathbf{w}) = \frac1n \sum_{i=1}^n \log\big(1 + \exp(-y_i\, \mathbf{x}_i^\top \mathbf{w})\big) + \frac{\nu}{2}\|\mathbf{w}\|^2
       $$

       标签 $y_i = \pm 1$ 且 $\nu = 0.1$——我们将在 :numref:`subsec_mdl-why-not-newton` 的数据单元格里使用的 `loss` 函数，其中 $\mathbf{x}_i^\top$ 是 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 的第 $i$ 行（$n = 200$，$d = 5$，元素为独立标准高斯）。证明 $L = \lambda_{\max}(\mathbf{X}^\top \mathbf{X})/(4n) + \nu$ 是有效的光滑常数，并且海森矩阵在 $\mathbf{w} = \mathbf{0}$ 处达到这个界。
    1. 对一个 $200 \times 5$ 的标准高斯矩阵 $\mathbf{X}$ 以及按 $P(y_i = 1) = 1/(1 + \exp(-\mathbf{x}_i^\top \mathbf{w}_{\mathrm{true}}))$ 抽取的标签 $y_i \in \{\pm 1\}$（$\mathbf{w}_{\mathrm{true}} = (1, -2, 1.5, 0, 2)$）计算这个 $L$。每一次抽取它都落在 $0.4$ 附近；用标准高斯元素的 $\lambda_{\max}(\mathbf{X}^\top\mathbf{X})/n \approx (1 + \sqrt{d/n})^2$ 解释为什么。统计 $\eta = 0.5$（参考步）与 $\eta = 1/L$ 各自从 $\mathbf{w} = \mathbf{0}$ 出发达到 $\|\nabla f(\mathbf{w})\| \le 10^{-10}$ 需要多少步。哪一个更快，$\eta = 0.5$ 是否保持在 $2/L$ 之下？
   :exlabel:`ex_mdl-gradient-based-optimization-smoothness-constants`

1. [code] **四次函数上的裁剪。** 取 $f(x) = \tfrac14 x^4$ 以及裁剪更新 $x \leftarrow x - \eta \min(1, c/|g|)\, g$，其中 $g = x^3$。
    1. 证明对一切 $x$ 有 $3x^2 \le 4 + |x|^3$，等号在 $|x| = 2$ 处成立，因此 $f$ 以 $L_0 = 4$ 与 $L_1 = 1$ 满足 :eqref:`eq_mdl-opt-relaxed-smoothness`。也证明没有任何 $L_0$ 能与 $L_1 = 0$ 一起工作。
    1. 从 $x_0 = 3$ 以 $\eta = 0.3$ 与 $c = 1$ 运行裁剪更新，也就是未裁剪迭代在六步内达到 $6.5 \times 10^{103}$ 的那个步。有多少步被裁剪，它们每一步把 $x$ 移动多远？
    1. 证明只要 $\eta\, c^{2/3} < 2$，裁剪更新从每一个起点 $x_0 \neq 0$ 出发，在每一步都减小 $|x|$。分别处理裁剪情形 $|x| > c^{1/3}$ 与未裁剪情形。为什么没有裁剪的固定步不可能有这条性质？
   :exlabel:`ex_mdl-gradient-based-optimization-relaxed-smoothness`

1. **其他范数里的最速下降。** ● 问题 :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b 用由内积诱导的范数 $\|\cdot\|_{\mathbf{P}}$ 度量长度。不来自内积的范数产生形式很不相同的最速方向。
    1. 找出在 $\|\mathbf{d}\|_\infty = 1$ 上以及在 $\|\mathbf{d}\|_1 = 1$ 上 $\nabla f(\mathbf{x})^\top \mathbf{d}$ 的极小化点，连同它们的最小斜率，并说明每一个极小化点何时唯一。
    1. 设参数是一个矩阵，其梯度 $\mathbf{G}$ 有约化 SVD $\mathbf{G} = \mathbf{U}\, \mathrm{diag}(\sigma_i)\, \mathbf{V}^\top$，设 $\mathbf{D}$ 的方向斜率是 $\operatorname{tr}(\mathbf{G}^\top \mathbf{D})$，并用谱范数 $\|\mathbf{D}\|_2$ 度量长度。证明在 $\|\mathbf{D}\|_2 \le 1$ 上的最小斜率是 $-\sum_i \sigma_i$，在 $\mathbf{D} = -\mathbf{U} \mathbf{V}^\top$ 处达到——这就是 Muon 施加到它的动量矩阵上的极因子（:numref:`sec_muon`）。把 $\operatorname{tr}(\mathbf{G}^\top \mathbf{D}) = \sum_i \sigma_i\, \mathbf{u}_i^\top \mathbf{D}\, \mathbf{v}_i$ 写出来是有帮助的第一步。这是 :citet:`Bernstein.Newhouse.2024` 的最速下降视角。
   :exlabel:`ex_mdl-gradient-based-optimization-steepest-other-norms`

1. [code] **重球：重根与因子 $k$。** ● 把重球 :eqref:`eq_mdl-opt-heavy-ball` 应用到 $f(u) = \tfrac{\lambda}{2} u^2$。
    1. 把一次迭代写成状态 $(u_k, u_{k-1})$ 上的线性映射，并证明它的 $2 \times 2$ 矩阵的特征多项式是 :eqref:`eq_mdl-opt-hb-char-poly`。
    1. 在调参 :eqref:`eq_mdl-opt-hb-tuning` 下，两个极端模态有重特征值 $\sqrt{\beta^\star}$ 与 $-\sqrt{\beta^\star}$。证明此时矩阵只有单独一个特征向量，并且若当块 $\left(\begin{smallmatrix}\rho&1\\0&\rho\end{smallmatrix}\right)$ 的 $k$ 次幂在对角线上方有元素 $k\rho^{k-1}$。
    1. 由 $\|\mathbf{e}_k\| \approx k\rho^k$ 与 $\log(1/\rho) \approx 2/\sqrt\kappa$，对 $\epsilon = 10^{-6}$ 与 $\kappa \in \{10, 100, 1000\}$ 数值求解 $k = \tfrac{\sqrt\kappa}{2}\big(\log\tfrac1\epsilon + \log k\big)$，并把 $k/\sqrt\kappa$ 与动量单元格的列 $8.5$、$9.3$、$10.0$ 比较。
    1. 在 $\kappa = 10^4$ 运行动量单元格的重球，把它的步数与你的预言比较。解释为什么当 $\kappa$ 增长时比值 $k/\sqrt\kappa$ 从不安定到一个常数。
   :exlabel:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`

1. [code] **超出二次函数的重球。** ● :citet:`Lessard.Recht.Packard.2016` 通过梯度定义一个一维函数：

   $$
   \nabla f(x) = \begin{cases} 25x, & x < 1, \\ x + 24, & 1 \le x < 2, \\ 25x - 24, & x \ge 2. \end{cases}
   $$

    1. 证明 $f$ 是 $\mu$-强凸的，$\mu = 1$，并且是 $L$-光滑的，$L = 25$。
    1. 从 $x_0 = 3.3$、初始速度为零，按调参 :eqref:`eq_mdl-opt-hb-tuning` 运行重球 $300$ 步，并从同一起点运行 Nesterov 方法 :eqref:`eq_mdl-opt-nesterov`，取 $\eta = 1/L$ 与 $\beta = (\sqrt{\kappa} - 1)/(\sqrt{\kappa} + 1)$，其中 $\kappa = L/\mu$。对两种方法把 $x_k$ 对 $k$ 作图。
    1. 重球迭代点趋近一个周期为三的循环，它两次访问片段 $x < 1$、一次访问片段 $x \ge 2$。把跨越这些片段的重球更新表示成三个循环点的线性系统，求解它，并把你的解与模拟比较。
    1. 从 $[-6, 6]$ 上的一组起点网格重复重球运行，并报告落到循环上的比例。$f$ 的每一个片段都是曲率落在 $[\mu, L]$ 的二次函数；为什么 :eqref:`eq_mdl-opt-hb-rate` 背后的逐模态分析不能应用到 $f$？
   :exlabel:`ex_mdl-gradient-based-optimization-heavy-ball-limit-cycle`

1. [code] **一阶方法的一个下界。** ● 本题导出 :numref:`subsec_mdl-momentum-acceleration` 所引用的 :citet:`Nemirovski.Yudin.1983` 界的 $O(1/k^2)$ 部分（光滑凸情形），沿用 :citet:`Nesterov.2018` 的构造。这里，一阶方法是任何其迭代点满足 $\mathbf{x}_k \in \mathbf{x}_0 + \mathrm{span}\{\nabla f(\mathbf{x}_0), \ldots, \nabla f(\mathbf{x}_{k-1})\}$ 的算法；取 $\mathbf{x}_0 = \mathbf{0}$。对 $p \le d$，设 $\mathbf{A}_p \in \mathbb{R}^{d \times d}$ 除了它的前导 $p \times p$ 块之外为零，该块是三对角的，对角线上为 $2$、两条次对角线上为 $-1$，并定义

   $$
   f_p(\mathbf{x}) = \frac{L}{4} \left( \tfrac12\, \mathbf{x}^\top \mathbf{A}_p\, \mathbf{x} - x_1 \right).
   $$

    1. 证明 $f_p$ 是凸的并且 $L$-光滑。
    1. 证明若 $\mathbf{x}$ 支撑在前 $j$ 个坐标上，则 $\nabla f_p(\mathbf{x})$ 支撑在前 $j + 1$ 个坐标上。得出每一种一阶方法的第 $k$ 个迭代点都支撑在前 $k$ 个坐标上。
    1. 证明 $f_p$ 的极小化点对 $i \le p$ 有元素 $x_i^\star = 1 - i/(p+1)$，此后为零，最小值是 $-\frac{L}{8}\big(1 - \frac{1}{p+1}\big)$，并且 $\|\mathbf{x}^\star\|^2 \le (p+1)/3$。
    1. 设 $2k + 1 \le d$。函数 $f_{2k+1}$ 与 $f_k$ 在支撑于前 $k$ 个坐标的一切向量上一致。用这一事实证明，应用到 $f_{2k+1}$ 的每一种一阶方法都满足（$\mathbf{x}^\star$ 是 $f_{2k+1}$ 的极小化点）

       $$
       f_{2k+1}(\mathbf{x}_k) - \min f_{2k+1} \;\ge\; \frac{3L\, \|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{32\,(k+1)^2}.
       $$

       因为构造要求 $d \ge 2k + 1$，这个界大约支配前 $d/2$ 次迭代。在固定维数里，长运行最终可以在渐近上做得更好，但对 $d$ 以百万计的神经网络，这条限制从不咬人。
    1. 对 $k \in \{5, 10, 25, 50, 100, 200, 400\}$，在 $f_{2k+1}$（$d = 2k + 1$）上运行 $k$ 步 $\eta = 1/L$ 的梯度下降，以及 $k$ 步 Nesterov 更新 :eqref:`eq_mdl-opt-nesterov`（$\eta = 1/L$，第 $j = 1, 2, \ldots$ 步取 $\beta_j = (j-1)/(j+2)$），并把每一个次优间隙除以下界。哪个比值在 $k$ 增长时保持有界？
   :exlabel:`ex_mdl-gradient-based-optimization-first-order-lower-bound`

1. [code] **带动量的稳定性边界。** ●● :citet:`Cohen.Kaur.Li.ea.2021` 报告，加上动量时，锐度安定在与 $2/\eta$ 不同的阈值。
    1. 用问题 :exref:`ex_mdl-gradient-based-optimization-write-heavy-ball-eqref`a 的迭代矩阵，证明在 $f(x) = \tfrac{\lambda}{2} x^2$ 上、取 $0 \le \beta < 1$ 的重球 :eqref:`eq_mdl-opt-heavy-ball` 收敛当且仅当 $0 < \eta\lambda < 2 + 2\beta$。导出 Nesterov 更新 :eqref:`eq_mdl-opt-nesterov` 对应的稳定性区间。
    1. 修改 :numref:`subsec_gd-edge-of-stability` 的稳定性边界实验，用重球与 Nesterov 更新训练，取 $\beta \in \{0.25, 0.5\}$，并为每一次运行选择一个预测阈值落在 $5$ 与 $12$ 之间的步长。对照 $2/\eta$ 与你在 (a) 里的阈值跟踪锐度。
    1. 锐度安定在哪个阈值？这对用动量训练时、从初始化处测得的锐度来选择 $\eta$ 意味着什么？
   :exlabel:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`

[讨论](https://d2l.discourse.group/t/36828)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35.1]{.kicker}

梯度下降与曲率（Gradient Descent and Curvature）<br>**最速下降 · $L$-光滑 · 下降引理 · 条件数 · 重球与 Nesterov 动量**
:::
:::

::: {.slide title="一个下坡方向，三种步长（One Downhill Direction, Three Step Lengths）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
在 $f(x, y) = \tfrac12(x^2 + 10y^2)$ 上从 $\mathbf{x}_0 = (2, 1)$ 出发（$f = 7, \nabla f = (2, 10)$），$-\nabla f$ 固定方向，而 $\eta$ 设定步长：

- **太胆小（$\eta = 0.01$）：** 移到 $(1.98, 0.90)$，$f = 6.01$——安全但慢得令人痛苦。
- **刚好（$\eta = 0.10 = 1/L$）：** 一步消去陡峭的 $y$ 模态（$f = 1.62$），而平坦的 $x$ 模态每步以 $0.9\times$ 爬行。
- **太激进（$\eta = 0.25 > 2/L$）：** 越过陡壁到 $(1.50, -1.50)$（$f = 12.38$）并发散。
:::

::: {.col .fig .big}
@fig:ch35-opt-three-step-regimes
:::
:::
:::

::: {.slide title="一阶泰勒模型与下降方向（First-Order Taylor Model and Descent Directions）"}
[最速下降]{.kicker}

::: {.cols .vc}
::: {.col}
对小的 $\eta > 0$，把 $f$ 在 $\mathbf{x}$ 附近沿单位向量 $\|\mathbf{d}\| = 1$ 展开：

$$f(\mathbf{x} + \eta\,\mathbf{d}) = f(\mathbf{x}) + \eta\,\nabla f(\mathbf{x})^\top \mathbf{d} + o(\eta)$$

- **下降半空间：** 任何满足 $\nabla f(\mathbf{x})^\top \mathbf{d} < 0$ 的方向，对足够小的 $\eta > 0$ 都降低 $f$。
- **Cauchy–Schwarz 最优性：** $\nabla f(\mathbf{x})^\top \mathbf{d} \ge -\|\nabla f(\mathbf{x})\|$，由 $\mathbf{d}^\star = -\nabla f(\mathbf{x}) / \|\nabla f(\mathbf{x})\|$ 唯一达到。
:::

::: {.col .fig}
@fig:ch35-opt-steepest-descent-cone
:::
:::
:::

::: {.slide title="比较有限步上的方向斜率（Comparing Directional Slopes Over Finite Steps）"}
[最速下降]{.kicker}

在 $f(x, y) = \tfrac12(x^2 + 10y^2)$ 的 $(2, 1)$ 处，归一化负梯度是 $(-0.196, -0.981)$，方向斜率 $-\|\nabla f\| = -10.198$。在短步 $\eta = 0.01$ 上，实际损失改变跟踪 $\eta \nabla f^\top \mathbf{d}$ 到 $1\%$ 以内：

@!gradient-based-optimization-steepest-direction

::: {.d2l-note}
仅凭可微性只保证*无穷小*步的下降。要认证有限步长 $\eta > 0$，我们必须给梯度本身沿这一步能变多快定界。
:::
:::

::: {.slide title="$L$-光滑与全局二次天花板（L-Smoothness and the Global Quadratic Ceiling）"}
[光滑性]{.kicker}

::: {.cols .vc}
::: {.col}
一个可微函数 $f$ 是 **$L$-光滑**的，如果它的梯度是 $L$-Lipschitz 的（$\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x} - \mathbf{y}\|$）：

$$f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$$

- **海森检验：** 对 $C^2$ 函数，$L$-光滑成立当且仅当 $\nabla^2 f(\mathbf{x})$ 的全部特征值落在 $[-L, L]$。
- **几何保证：** $f$ 的图像绝不会高出它的切平面超过各向同性抛物线 $\tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$。
:::

::: {.col .fig}
@fig:ch35-opt-lipschitz-quadratic-ceiling
:::
:::
:::

::: {.slide title="下降引理与 $2/L$ 步长上限（The Descent Lemma and the 2/L Step Ceiling）"}
[光滑性]{.kicker}

把梯度下降更新 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\,\mathbf{g}_k$（其中 $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$）代入二次天花板，得到**下降引理**：

$$f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \eta\,\|\mathbf{g}_k\|^2 + \tfrac{L}{2}\eta^2\|\mathbf{g}_k\|^2 = f(\mathbf{x}_k) - \eta\left(1 - \tfrac{L\eta}{2}\right)\|\mathbf{g}_k\|^2$$

- **线性增益对曲率惩罚：** 一阶下降 $-\eta\|\mathbf{g}_k\|^2$ 对小的 $\eta$ 占优，而最坏情形曲率惩罚 $+\tfrac{L}{2}\eta^2\|\mathbf{g}_k\|^2$ 按 $\eta$ 二次增长。
- **严格下降窗口：** 因子 $\eta(1 - L\eta/2)$ 严格为正当且仅当 $0 < \eta < 2/L$。在 $\eta = 2/L$，线性增益与曲率惩罚完全相消。
- **最优最坏情形步：** 极小化二次天花板选出 $\eta = 1/L$，认证每步至少下降 $f(\mathbf{x}_{k+1}) \le f(\mathbf{x}_k) - \tfrac{1}{2L}\|\mathbf{g}_k\|^2$。
:::

::: {.slide title="沿一步可视化二次天花板（Visualizing the Quadratic Ceiling Along a Step）"}
[光滑性]{.kicker}

::: {.cols .vc}
::: {.col}
在 $f(x,y) = \tfrac12(x^2 + 10y^2)$ 上从 $(2, 1)$ 出发，我们有 $L = 10$ 与 $\|\mathbf{g}_0\|^2 = 104$：

@!mdl-gradient-based-optimization-smoothness-and-the-descent-lemma

- 在 $\eta = 1/L = 0.1$，天花板保证 $f \le 1.8$，而这一步达到 $1.62$。
- 越过 $2/L = 0.2$，天花板超过 $f(\mathbf{x}_0) = 7$，并且在 $\eta = 0.25$ 实际损失爬到 $12.375$。
:::

::: {.col .fig}
@fig:mdl-opt-descent-lemma-slice
:::
:::
:::

::: {.slide title="没有凸性时寻找驻点（Finding Stationary Points Without Convexity）"}
[非凸保证]{.kicker}

即便在非凸地形上，当 $f$ 以 $f_{\mathrm{low}}$ 为下界时，仅凭下降引理就阻止梯度范数无限期保持很大：

- **把每步下降望远镜求和：** 在 $\eta = 1/L$，把下降引理重排为 $\|\mathbf{g}_k\|^2 \le 2L\big(f(\mathbf{x}_k) - f(\mathbf{x}_{k+1})\big)$，并对 $k = 0, \ldots, K-1$ 求和：
  $$\sum_{k=0}^{K-1} \|\nabla f(\mathbf{x}_k)\|^2 \le 2L\big(f(\mathbf{x}_0) - f(\mathbf{x}_K)\big) \le 2L\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)$$
- **次线性驻点速率：** 因为 $K$ 步上的最小值至多是平均，
  $$\min_{0 \le k < K} \|\nabla f(\mathbf{x}_k)\|^2 \le \frac{2L\big(f(\mathbf{x}_0) - f_{\mathrm{low}}\big)}{K}$$

::: {.d2l-note}
在前 $K$ 个迭代点里，至少有一个的梯度范数 $\|\nabla f(\mathbf{x}_k)\| = O(1/\sqrt{K})$，只需要 $L$-光滑以及目标的一个下界。
:::
:::

::: {.slide title="为什么驻点不能保证是极小值（Why Stationarity Does Not Guarantee a Minimum）"}
[非凸陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
没有凸性，$\nabla f(\mathbf{x}) = \mathbf{0}$ 无法区分极小值与鞍点：

- **鞍点陷阱：** $f(x, y) = \tfrac12 x^2 + \cos y$ 以 $-1$ 为下界，并且全局 $1$-光滑（$\nabla^2 f = \mathrm{diag}(1, -\cos y)$）。
- **一步停住：** 从 $(1, 0)$ 以 $\eta = 1/L = 1$ 出发，梯度下降直接走到 $(0, 0)$，那里 $\nabla f(0, 0) = \mathbf{0}$。
- **次优平台：** GD 永久冻结在鞍点 $f(0, 0) = +1$，高出全局最小值 $f(0, \pi) = -1$ 两个单位。
- **一次测度为零的偶然：** 只有直线 $y = 0$ 上的起点会停在这里；从任何小的 $y_0 \neq 0$ 出发，GD 逃到一个极小值。
:::

::: {.col .fig .big}
@fig:ch35-opt-saddle-halt
:::
:::
:::

::: {.slide title="回溯线搜索与 Armijo 法则（Backtracking Line Search and the Armijo Rule）"}
[自适应步长]{.kicker}

::: {.cols .vc}
::: {.col}
当 $L$ 未知或局部变化时（例如 $f(x) = \tfrac14 x^4$），**回溯线搜索**把试探步减半 $\eta \leftarrow \eta/2$，直到 Armijo 条件成立（$c \in (0, 1)$）：

$$f\big(\mathbf{x}_k - \eta\,\nabla f(\mathbf{x}_k)\big) \le f(\mathbf{x}_k) - c\,\eta\,\|\nabla f(\mathbf{x}_k)\|^2$$

- **充分下降：** 一旦实际损失减少达到线性泰勒下降的比例 $c$，就接受 $\eta$。
- **自动终止：** 一旦 $\eta \le 2(1-c)/L_{\mathrm{loc}}$ 就保证通过，返回 $\eta \ge \min(\eta_0, (1-c)/L_{\mathrm{loc}})$，无需知道 $L_{\mathrm{loc}}$。
:::

::: {.col .fig}
@fig:ch35-opt-armijo-backtracking
:::
:::
:::

::: {.slide title="四次碗上回溯对固定步（Backtracking vs. Fixed Step on a Quartic Bowl）"}
[自适应步长]{.kicker}

在 $f(x) = \tfrac14 x^4$ 上从 $x_0 = 3$ 出发、取 $c = \tfrac12$，更新 $x \mapsto x(1 - \eta x^2)$ 收缩 $|x|$ 当且仅当 $\eta x_0^2 < 2$（$\eta < 2/9 \approx 0.22$），而 $x_0 = 3$ 处的局部曲率是 $f''(3) = 27$：

@!gradient-based-optimization-backtracking

::: {.d2l-note .warn}
固定步 $\eta = 0.3$（在原点附近安全）从 $x_0 = 3$ 出发 $6$ 步爆炸到 $6.5 \times 10^{103}$。回溯从 $\eta = 0.031 < 1/27$ 开始，并在迭代点进入零附近更平的区域时自动把 $\eta$ 加倍。
:::
:::

::: {.slide title="二次模型与条件数（The Quadratic Model and the Condition Number）"}
[二次几何]{.kicker}

::: {.cols .vc}
::: {.col}
在任何带正定海森矩阵 $\mathbf{A} = \nabla^2 f(\mathbf{x}^\star) \succ \mathbf{0}$ 的严格局部极小化点 $\mathbf{x}^\star$ 附近，把 $\mathbf{x}^\star$ 移到原点得到典范二次模型：

$$f(\mathbf{x}) = \tfrac12\,\mathbf{x}^\top \mathbf{A}\,\mathbf{x}$$

- **谱：** $0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max} = L$。
- **条件数：** $\kappa = \lambda_{\max} / \lambda_{\min} \ge 1$ 度量最陡曲率与最平曲率之比（我们较缓的碗上 $\kappa = 10$，本章基准上 $\kappa = 1000$）。
:::

::: {.col .fig}
@fig:mdl-opt-gd-bowl-vs-valley
:::
:::
:::

::: {.slide title="谱解耦成标量递推（Spectral Decoupling into Scalar Recursions）"}
[二次几何]{.kicker}

因为 $\nabla f(\mathbf{x}) = \mathbf{A}\mathbf{x}$，梯度下降施加线性算子 $\mathbf{x}_{k+1} = (\mathbf{I} - \eta\mathbf{A})\mathbf{x}_k$。在 $\mathbf{A}$ 的标准正交特征基里用坐标 $u_i^{(k)}$ 展开 $\mathbf{x}_k$，把 $d$ 个变量完全解耦：

$$u_i^{(k+1)} = (1 - \eta\lambda_i)\,u_i^{(k)} \implies u_i^{(k)} = (1 - \eta\lambda_i)^k\,u_i^{(0)}$$

- **精确稳定性上限：** 每一个模态收缩当且仅当对一切 $i$ 有 $|1 - \eta\lambda_i| < 1$，这要求 $0 < \eta < 2/\lambda_{\max} = 2/L$。因此下降引理的充分阈值 $2/L$ 在二次函数上也*严格必要*。
- **谱半径支配速度：** 最坏情形误差范数按 $\rho(\eta)^k$ 衰减，其中 $\rho(\eta) = \max_i |1 - \eta\lambda_i| = \max\big(|1 - \eta\lambda_{\min}|,\, |1 - \eta\lambda_{\max}|\big)$ 由两个极端特征值决定。
:::

::: {.slide title="跨越稳定性极限扫描步长（Sweeping Step Sizes Across the Stability Limit）"}
[二次几何]{.kicker}

在 $\mathbf{A} = \mathrm{diag}(1, 10)$ 上从 $\mathbf{x}_0 = (1, 1)$ 出发，稳定性上限是 $2/\lambda_{\max} = 0.20$：

@!gradient-based-optimization-eta-sweep

- 在 $\eta = 0.10 = 1/L$，硬模态 $1$ 步消失（$1 - 10\eta = 0$），但慢模态以 $1 - \eta = 0.90$ 爬行。
- 在 $\eta = 2/11 \approx 0.182$，两个模态都以 $9/11 \approx 0.818$ 收缩（$+9/11$ 与 $-9/11$），把 $60$ 步误差砍掉两个数量级。
:::

::: {.slide title="最优固定步平衡极端模态（The Optimal Fixed Step Balances Extreme Modes）"}
[二次几何]{.kicker}

::: {.cols .vc}
::: {.col}
因为 $\lambda \mapsto |1 - \eta\lambda|$ 在 $[\lambda_{\min}, \lambda_{\max}]$ 上是 V 形的，$\rho(\eta)$ 通过均衡两个端点的收缩幅度来极小化：

$$1 - \eta^\star\lambda_{\min} = \eta^\star\lambda_{\max} - 1 \implies \eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}}$$

- **最优收缩速率：**
  $$\rho(\eta^\star) = \frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$$
- **线性迭代复杂度：** 达到 $\|\mathbf{x}_k\| \le \epsilon\|\mathbf{x}_0\|$ 需要 $k \approx \frac{\kappa}{2}\log\frac{1}{\epsilon}$ 步（$\kappa=10$ 时 $69$，$\kappa=1000$ 时 $6{,}908$）。
:::

::: {.col .fig}
@fig:mdl-opt-eta-tent
:::
:::
:::

::: {.slide title="稳定性边界上的神经网络训练（Neural Network Training at the Edge of Stability）"}
[深度学习动态]{.kicker}

::: {.cols .vc}
::: {.col}
- **渐进锐化：** 在深度网络的全批量 GD 期间，最高海森锐度 $\lambda_{\max}(\nabla^2 f(\mathbf{x}_k))$ 上升直到碰到稳定性极限 $2/\eta$，并在那里徘徊。
- **为什么会出现损失尖峰：** 一旦 $\lambda_{\max} > 2/\eta$，最高模态乘子 $1 - \eta\lambda_{\max} < -1$ 以增长的振幅振荡。
- **超出二次函数的自稳定：** 三阶泰勒项把振荡与变化的曲率耦合起来，把迭代点引向 $\lambda_{\max} \approx 2/\eta$ 的更平区域。
:::

::: {.col .fig .big}
@fig:ch35-opt-edge-of-stability
:::
:::
:::

::: {.slide title="凸性如何升级收敛保证（How Convexity Upgrades Convergence Guarantees）"}
[速率层级]{.kicker}

给 $f$ 加上结构假设，把梯度下降（$\eta = 1/L$）从局部驻点升级到全局最优与几何收敛：

| 目标类别 | 数学假设 | $\eta = 1/L$ 下的保证速率 | 达到精度 $\epsilon$ 的步数 |
| :--- | :--- | :--- | :--- |
| **光滑非凸** | $\nabla f$ 是 $L$-Lipschitz，$f \ge f_{\mathrm{low}}$ | $\min_{k < K}\|\nabla f(\mathbf{x}_k)\|^2 \le \frac{2L(f_0 - f_{\mathrm{low}})}{K}$ | 对 $\|\nabla f\| \le \epsilon$ 为 $O(1/\epsilon^2)$ |
| **光滑凸** | $L$-光滑且 $\nabla^2 f(\mathbf{x}) \succeq \mathbf{0}$ | $f(\mathbf{x}_k) - f^\star \le \frac{L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}$ | 对 $f - f^\star \le \epsilon$ 为 $O(1/\epsilon)$ |
| **强凸** | $\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$（$\kappa = L/\mu$） | $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f_0 - f^\star)$ | $O(\kappa \log(1/\epsilon))$ |
| **$\eta^\star$ 处的二次函数** | $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$，$\eta^\star = \frac{2}{\mu + L}$ | $f(\mathbf{x}_k) - f^\star \le \bigl(\frac{\kappa - 1}{\kappa + 1}\bigr)^{2k}(f_0 - f^\star)$ | 对 $f - f^\star$ 约为 $\frac{\kappa}{4}\log(1/\epsilon)$ |
:::

::: {.slide title="重球动量：带记忆的速度（Heavy-Ball Momentum: Velocity with Memory）"}
[动量]{.kicker}

::: {.cols .vc}
::: {.col}
梯度下降走 $O(\kappa)$ 步，因为没有记忆的步无法在不饿死平坦方向的情况下阻尼陡峭振荡。Polyak 的**重球动量**维持一个指数加权速度 $\mathbf{v}_k$，并更新 $\mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{v}_{k+1}$：

$$\mathbf{v}_{k+1} = \beta\,\mathbf{v}_k - \eta\,\nabla f(\mathbf{x}_k)$$

- **两步递推：** 消去 $\mathbf{v}_k = \mathbf{x}_k - \mathbf{x}_{k-1}$ 得到 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\nabla f(\mathbf{x}_k) + \beta(\mathbf{x}_k - \mathbf{x}_{k-1})$。
- **双重作用：** 沿陡壁相反的梯度相消；沿平坦谷底对齐的梯度积蓄速度。
:::

::: {.col .fig}
@fig:mdl-opt-momentum-damping
:::
:::
:::

::: {.slide title="动量模态的特征多项式（Characteristic Polynomial of a Momentum Mode）"}
[动量分析]{.kicker}

在二次函数 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 的特征基里，特征值为 $\lambda$ 的每一个模态 $u_k$ 服从二阶线性递推 $u_{k+1} = (1 + \beta - \eta\lambda)u_k - \beta u_{k-1}$。代入 $u_k = z^k$ 得到特征方程：

$$z^2 - (1 + \beta - \eta\lambda)\,z + \beta = 0$$

- **复共轭根体制：** 判别式 $(1 + \beta - \eta\lambda)^2 - 4\beta$ 非正，每当：
  $$(1 - \sqrt{\beta})^2 \le \eta\lambda \le (1 + \sqrt{\beta})^2$$
- **均衡的根的模：** 当根 $z, \bar{z}$ 是复共轭时，它们的乘积是常数项 $z\bar{z} = |z|^2 = \beta$，因此**两个根的模都是 $|z| = \sqrt{\beta}$，与 $\lambda$ 无关**。
- **端点重根：** 在两个边界 $\eta\lambda = (1 \pm \sqrt{\beta})^2$，重复实根 $z = \pm\sqrt{\beta}$ 引入线性前因子 $|u_k| \le C\,k\,\beta^{k/2}$。
:::

::: {.slide title="最优重球调参与 √κ 定律（Optimal Heavy-Ball Tuning and the √κ Law）"}
[动量分析]{.kicker}

::: {.cols .vc}
::: {.col}
把极端特征值 $\lambda_{\min}$ 与 $\lambda_{\max}$ 刚好放在复根区间的端点，$\eta\lambda_{\min} = (1 - \sqrt{\beta})^2$ 与 $\eta\lambda_{\max} = (1 + \sqrt{\beta})^2$，迫使每一个模态落到半径 $\sqrt{\beta^\star}$ 的圆上，步长 $\eta_{\mathrm{HB}} = 4 / (\sqrt{\lambda_{\max}} + \sqrt{\lambda_{\min}})^2$：

$$\beta^\star = \left(\frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1}\right)^{\!2}$$

- **加速收缩速率：** 每一个模态以速率
  $$\rho_{\mathrm{HB}} = \sqrt{\beta^\star} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}}$$
  收缩。
- **加速：** 迭代复杂度从 $O(\kappa\log\tfrac{1}{\epsilon})$ 降到 $O(\sqrt{\kappa}\log\tfrac{1}{\epsilon})$。
:::

::: {.col .fig}
@fig:mdl-opt-hb-eigenvalues
:::
:::
:::

::: {.slide title="Nesterov 加速与全局保证（Nesterov Acceleration and Global Guarantees）"}
[加速方法]{.kicker}

::: {.cols .vc}
::: {.col}
**Nesterov 加速梯度**在前瞻点 $\tilde{\mathbf{x}}_k = \mathbf{x}_k + \beta\mathbf{v}_k$ 求 $\nabla f$：

$$\mathbf{v}_{k+1} = \beta\,\mathbf{v}_k - \eta\,\nabla f(\mathbf{x}_k + \beta\,\mathbf{v}_k)$$

- **前瞻刹车：** 如果动量把迭代点带上坡，$\nabla f(\tilde{\mathbf{x}}_k)$ 指向后方，并在越过*之前*刹车。
- **极小极大最优速率：** 在全部 $L$-光滑、$\mu$-强凸目标上全局达到 $O(\sqrt{\kappa}\log(1/\epsilon))$，在光滑凸目标上达到 $O(1/k^2)$（匹配 Nemirovski–Yudin 下界）。
:::

::: {.col .fig}
@fig:ch35-opt-nesterov-lookahead
:::
:::
:::

::: {.slide title="跨 $\kappa$ 给迭代缩放做基准（Benchmarking Iteration Scaling Across κ）"}
[经验核验]{.kicker}

在 $\mathrm{diag}(1, \kappa)$ 上从 $(1, 1)$ 出发，测量达到 $\|\mathbf{x}_k\| \le 10^{-6}\|\mathbf{x}_0\|$ 所需的精确迭代次数，确认线性 $\kappa$ 对 $\sqrt{\kappa}$ 的缩放定律：

@!gradient-based-optimization-momentum

- **梯度下降**钉在 $k/\kappa \approx 6.9$（$\kappa = 1000$ 时 $6{,}908$ 步）。
- **重球**在 $\kappa = 1000$ 用 $315$ 步完成；它的比值 $k/\sqrt{\kappa}$ 轻轻漂移（$8.5$ $\to$ $10.0$），因为若当块重根前因子 $k\rho_{\mathrm{HB}}^k$，匹配 $k \approx \frac{\sqrt{\kappa}}{2}(\log 10^6 + \log k)$。
:::

::: {.slide title="概念检查：步长与动量速率（Concept Check: Step Sizes and Momentum Rates）"}
[概念检查]{.kicker}

考虑二次目标 $f(x_1, x_2) = \tfrac12(x_1^2 + 100\,x_2^2)$，特征值 $\lambda_{\min} = 1$，$\lambda_{\max} = 100$（$\kappa = 100$）：

1. 梯度下降的最大稳定学习率、最优固定步 $\eta^\star$，以及每步收缩因子 $\rho(\eta^\star)$ 是什么？
2. 把 $\|\mathbf{x}_k\|$ 缩小 $10^{-6}$ 大约需要多少步梯度下降？
3. 调好的重球动量达到什么收缩因子 $\rho_{\mathrm{HB}}$，大约需要多少步（包括重根对数项）？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** 稳定性上限：$2/L = 0.02$。最优步：$\eta^\star = 2/(1 + 100) = 2/101 \approx 0.0198$。收缩因子：$\rho(\eta^\star) = 99/101 \approx 0.9802$。**(2)** $\log(10^6)/\log(101/99) \approx \frac{100}{2}\ln(10^6) \approx 691$ 步。**(3)** 由 $\sqrt{\kappa} = 10$，$\rho_{\mathrm{HB}} = (10 - 1)/(10 + 1) = 9/11 \approx 0.818$。纯几何衰减预言 $69$ 步，重根因子 $k\rho_{\mathrm{HB}}^k$ 加上 $\frac{\sqrt{\kappa}}{2}\ln k \approx 24$ 步，匹配测得的 $93$ 步。
:::
:::

::: {.slide title="小结：一阶方法与曲率（Summary: First-Order Methods and Curvature）"}
[要点]{.kicker}

| 方法 / 概念 | 步法则 / 公式 | 收缩 / 保证 | 核心要点 |
| :--- | :--- | :--- | :--- |
| **下降引理** | $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\mathbf{g}_k$，$0 < \eta < 2/L$ | $\Delta f \le -\eta(1 - L\eta/2)\|\mathbf{g}_k\|^2$ | 最陡曲率 $L$ 把安全步上限设在 $2/L$ |
| **回溯（Armijo）** | 把 $\eta$ 减半直到 $f(\mathbf{x} - \eta\mathbf{g}) \le f(\mathbf{x}) - c\eta\|\mathbf{g}\|^2$ | 找到 $\eta \ge \min(\eta_0, (1-c)/L_{\mathrm{loc}})$ | 无需知道 $L$ 就能适应局部曲率 |
| **最优固定步 GD** | $\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}}$ | $\rho_{\mathrm{GD}} = \frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$ | 迭代次数随 $\kappa = L/\mu$ 线性缩放 |
| **重球动量** | $\mathbf{v}_{k+1} = \beta^\star\mathbf{v}_k - \eta_{\mathrm{HB}}\mathbf{g}_k$ | $\rho_{\mathrm{HB}} = \frac{\sqrt{\kappa} - 1}{\sqrt{\kappa} + 1} \approx 1 - \frac{2}{\sqrt{\kappa}}$ | 复根把全部模态均衡在模 $\sqrt{\beta^\star}$ |
| **Nesterov 前瞻** | $\mathbf{v}_{k+1} = \beta\mathbf{v}_k - \frac{1}{L}\nabla f(\mathbf{x}_k + \beta\mathbf{v}_k)$ | $\rho_{\mathrm{NAG}} = 1 - \frac{1}{\sqrt{\kappa}}$（若 $\mu=0$ 则为 $O(1/k^2)$） | 在二次函数之外全局达到最优 $O(\sqrt{\kappa})$ |
:::
