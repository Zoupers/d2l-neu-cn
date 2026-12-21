# 凸性（Convexity）
:label:`sec_mdl-convexity`

一次训练（training）结束时，关于它停下的那个点，我们通常只知道一件事：损失（loss）在那里不再下降。带有安全步长（step size）的梯度下降（gradient descent）会可靠地到达这样一个点，那里的梯度（gradient）几乎为零（:numref:`sec_mdl-gradient-based-optimization`），而牛顿法（Newton's method）到达得更快，即便那个驻点（stationary point）原来是一个鞍点（saddle point）（:numref:`sec_mdl-curvature-methods`）。这两条保证都不告诉我们，别处是否还藏着一个好得多的点。本节我们问：一个驻点何时确实是可得到的最好的点，以及梯度下降收敛到它有多快。

一个简单的一维实验表明，这并不是一个多余的问题。假定我们从 $500$ 个随机起点出发，跑完全相同的梯度下降循环，先在碗 $f(x) = (x - \tfrac12)^2$ 上，再在倾斜的双井（double well） $\phi(x) = (x^2 - 1)^2 + x/2$ 上。在碗上，每一次运行都落到同一个极小化点（minimizer）。在双井上，将近一半的运行被困在一个较浅的山谷里，那里的损失几乎比全局极小值（global minimum）高出整整一个单位。那些滞留的运行仍然有零梯度——而这正是驻点保证所许诺的全部——单看梯度，也得不到附近还存在更深山谷的任何暗示。

两个函数之间的差别，归结为单独一条几何性质。碗上任意两点之间画出的每一条弦（chord）都落在它的图像（graph）之上，而双井却有切到曲线下方的弦。弦始终落在图像上或图像之上的函数称为*凸*（convex），对它们，我们开头的问题有最干净的答案：每一个局部极小值（local minimum）都是全局极小值。证明只需三行（:numref:`subsec_mdl-local-global`）。它底下还有一条更有用的事实：凸函数（convex function）在任何一点的切线（tangent line），在整个定义域（domain）上都停留在图像下方，因此单点处的局部信息约束着函数的每一处。把这条切线下界（tangent lower bound）沿梯度下降的迭代点（iterate）加起来，就得到从任何起点都成立的收敛速率。把它对一个随机变量（random variable）取平均，就得到 Jensen 不等式（Jensen's inequality），它是概率（probability）章与信息论（information theory）章里的一件主力工具。

这里我们覆盖相当宽的地面，也并非每一则结果都同样重要。有三条想法值得随时放在手边：切线下界，局部极小值即全局极小值这一事实，以及梯度下降的线性收敛速率（linear convergence rate）——它的证明依赖单独一条不等式，即便凸性失效，这条不等式仍然成立。我们从凸集（convex set）以及凸函数的三项等价检验开始，导出它们的主要推论，并组装一套简短的运算法则，用来认出凸损失。因为深度网络（deep network）的损失并不是凸的，我们收尾时问：理论的哪些部分可以带到它们身上。若你赶时间，可以读 :numref:`subsec_mdl-three-lenses` 里的弦条件与切线条件，然后直接跳到 :numref:`subsec_mdl-why-convexity-matters`。两个例子会贯穿始终：本章用来度量收敛速率的贯穿二次函数（quadratic） $\tfrac12(x_1^2 + 1000\,x_2^2)$，以及双井 $\phi$，我们抛给它的每一项凸性检验它都失败。

```{.python .input #convexity-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #convexity-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #convexity-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #convexity-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 凸集（Convex Sets）
:label:`subsec_mdl-convex-sets`

因为凸函数是沿其定义域中两点之间的线段来定义的，我们从这些点所在的集合开始。损失的定义域、约束问题的可行域（feasible region），以及全部极小化点所成的集合，都是集合。幸好，我们只需要一套很短的工具：一个定义、三族标准例子，以及一条从旧凸集造出新凸集的法则。

### 定义与例子（Definition and Examples）

几何上，一个集合是凸的，如果连接它任意两点的直线段完全停留在集合内部。形式上，由 $d$ 维点组成的集合 $C \subseteq \mathbb{R}^d$ 是**凸**的，如果

$$
\theta \mathbf{x} + (1 - \theta)\, \mathbf{y} \in C
\qquad \textrm{for all } \mathbf{x}, \mathbf{y} \in C \textrm{ and all } \theta \in [0, 1].
$$
:eqlabel:`eq_mdl-opt-convex-set`

当 $\theta$ 从 $1$ 移到 $0$ 时，组合 $\theta\mathbf{x} + (1-\theta)\mathbf{y}$ 扫过从 $\mathbf{x}$ 到 $\mathbf{y}$ 的线段。:numref:`fig_mdl-opt-convex-vs-nonconvex-set` 把一个凸集与一个非凸（nonconvex）的月牙形对照，并画出深度学习（deep learning）里最常出现的两个凸集：概率单纯形（probability simplex）与一个半空间（half-space）。

![凸集与非凸集。左：一个凸集，任意两点之间的线段都停留在内部。中：一个非凸的月牙形，它的两点之间有一条弦穿出集合。右：概率单纯形 $\{\mathbf{p}\succeq0,\ \mathbf{1}^\top\mathbf{p}=1\}$ 与一个半空间 $\{\mathbf{x}:\mathbf{a}^\top\mathbf{x}\leq b\}$，两者都是凸的。](../img/mdl-opt-convex-vs-nonconvex-set.svg)
:label:`fig_mdl-opt-convex-vs-nonconvex-set`

要看出这个定义排除了什么，考虑圆环（annulus） $\{\mathbf{x} : 1 \le \|\mathbf{x}\| \le 2\}$。它同时包含 $(\tfrac32, 0)$ 与 $(-\tfrac32, 0)$，然而它们的中点是原点，落在空洞里。缺掉单独一个中点，就足以违反 :eqref:`eq_mdl-opt-convex-set`。

三族凸集几乎覆盖本章遇到的一切。第一，任何超平面（hyperplane） $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} = b\}$ 与任何半空间 $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \le b\}$ 都是凸的，因为 $\mathbf{a}^\top\mathbf{x}$ 是线性的：两个都等于 $b$（或至多为 $b$）的数的加权平均，仍然等于 $b$（或至多为 $b$）。第二，任何范数球（norm ball） $\{\mathbf{x} : \|\mathbf{x}\| \le r\}$ 由三角不等式（triangle inequality）与齐次性（homogeneity）而是凸的，
$\|\theta\mathbf{x} + (1-\theta)\mathbf{y}\| \le \theta\|\mathbf{x}\| + (1-\theta)\|\mathbf{y}\| \le r$。
这一条核对同时覆盖权重衰减（weight decay）与梯度裁剪（gradient clipping）的 $\ell_2$ 球，以及诱导稀疏的正则化（sparsity-inducing regularization）的 $\ell_1$ 球。第三是概率单纯形
$\Delta = \{\mathbf{p} \in \mathbb{R}^d : \mathbf{p} \succeq 0,\ \mathbf{1}^\top\mathbf{p} = 1\}$，
其中 $\mathbf{p} \succeq 0$ 表示每一个分量都非负。注意力权重（attention weight）、类别概率（class probability）与混合权重（mixture weight）都住在 $\Delta$ 上，而它的凸性立刻从我们下一条法则得出。

### 由旧凸集构造新凸集（New Convex Sets from Old）

任意一族凸集的交，无论有限还是无限，始终是凸的。若两点落在交里，它们就落在这一族的每一个集合里，因此它们之间的线段停留在每一个集合内部，从而也停留在交的内部。直观上，凸集没有凹痕，用另一个没有凹痕的集合去雕刻一个没有凹痕的集合，造不出凹痕。相比之下，并没有这样的保证：$[0,1] \cup [2,3]$ 是两个凸区间的并，然而从 $1$ 到 $2$ 的线段离开了集合。

这一条交法则一次认证两个核心集合。概率单纯形是一个超平面（$\mathbf{1}^\top\mathbf{p} = 1$）与 $d$ 个半空间（$-p_i \le 0$）的交，因此它是凸的。同样，对称半正定（positive semidefinite, PSD）矩阵所成的集合是凸的，因为它是无穷多个半空间的交：对每一个固定向量 $\mathbf{z}$，约束 $\mathbf{z}^\top \mathbf{A} \mathbf{z} \ge 0$ 是 $\mathbf{A}$ 的分量上的单独一条线性不等式。

我们也可以从里向外造出一个凸集。集合 $S$ 的**凸包**（convex hull）是 $S$ 中点 $\mathbf{x}_i \in S$ 的全部加权平均 $\sum_i \theta_i \mathbf{x}_i$ 所成的集合，其中 $\theta_i \ge 0$ 且 $\sum_i \theta_i = 1$。它是凸的，而且事实上它是包含 $S$ 的最小凸集（练习 :exref:`ex_mdl-convexity-prove-jensen-s-finite`）。这样看来，概率单纯形不过是标准基向量 $\mathbf{e}_1, \ldots, \mathbf{e}_d$ 的凸包：每一个概率分布都是确定性的加权平均。

## 凸函数（Convex Functions）
:label:`subsec_mdl-three-lenses`

正如凸集没有凹痕，凸函数是其图像向上弯曲、从不跌进第二个山谷的函数。我们现在展开凸性的三项等价检验——分别需要零阶、一阶与二阶导数——随后是两项细化：强凸性（strong convexity），它支配梯度下降收敛有多快；以及次梯度（subgradient），它处理带拐角的损失。若你只记住三项检验中的一项，就记住第二项：切线下界是本节几乎每一则证明背后的引擎。

### 弦条件（The Chord Condition）

第一项检验完全不需要导数，这意味着它对绝对值与合页损失（hinge loss），和对光滑（smooth）目标一样容易适用。凸定义域 $C$ 上的函数 $f : C \to \mathbb{R}$ 是**凸**的，如果它的图像落在连接它任意两点的每一条弦上或弦下：

$$
f\left(\theta \mathbf{x} + (1 - \theta)\, \mathbf{y}\right)
\;\le\; \theta f(\mathbf{x}) + (1 - \theta) f(\mathbf{y})
\qquad \textrm{for all } \mathbf{x}, \mathbf{y} \in C,\ \theta \in [0, 1].
$$
:eqlabel:`eq_mdl-opt-chord`

这里左端在 $\mathbf{x}$ 与 $\mathbf{y}$ 之间线段上的一点求 $f$ 的值，而右端给出连接 $(\mathbf{x}, f(\mathbf{x}))$ 与 $(\mathbf{y}, f(\mathbf{y}))$ 的直线弦在该点正上方的高度。让我们核对一个具体情形：对 $f(x) = x^2$，取 $x = 0$、$y = 2$ 与 $\theta = \tfrac12$，图像坐在 $f(1) = 1$，而弦坐在 $\tfrac12 \cdot 0 + \tfrac12 \cdot 4 = 2$，确实 $1 \le 2$。对任意的 $x$、$y$ 与 $\theta$，展开平方表明弦与图像之间的高度缺口是

$$
\theta x^2 + (1-\theta) y^2 - \left(\theta x + (1-\theta) y\right)^2 = \theta(1-\theta)(x-y)^2 \;\ge\; 0.
$$

因此 $x^2$ 是凸的，缺口随两点之间的间距二次增长。我们很快会在 Jensen 不等式里再次遇到这个精确表达式，作为方差（variance）。

有两个邻近的概念值得立刻命名。若不等式 :eqref:`eq_mdl-opt-chord` 在 $\mathbf{x} \neq \mathbf{y}$ 且 $\theta \in (0, 1)$ 时是严格的，我们称 $f$ 为**严格凸**（strictly convex）；若 $-f$ 是凸的，我们称 $f$ 为**凹**（concave）。注意线性函数 $f(x) = x$ 是凸的（也是凹的），但不是严格凸的，因为每一条弦都直接落在它的图像上。也请注意定义域 $C$ 为什么必须是凸的：没有这项要求，中间点 $\theta\mathbf{x} + (1-\theta)\mathbf{y}$ 甚至可能不属于 $f$ 有定义的定义域。

凸函数与凸集是同一枚几何硬币的两面。$f$ 的**上境图**（epigraph）是图像上及其上方的区域 $\{(\mathbf{x}, t) : t \ge f(\mathbf{x})\}$。函数 $f$ 是凸的，当且仅当它的上境图是一个凸集，因为上境图两点之间的弦停留在图像上方，恰好当 :eqref:`eq_mdl-opt-chord` 成立。凸性也经由**下水平集**（sublevel set） $\{\mathbf{x} \in C : f(\mathbf{x}) \le c\}$ 从函数传到集合：若 $f(\mathbf{x}) \le c$ 且 $f(\mathbf{y}) \le c$，弦不等式立刻给出 $f(\theta\mathbf{x} + (1-\theta)\mathbf{y}) \le \theta c + (1-\theta) c = c$。这就是为什么任何带凸 $g$ 的不等式约束 $g(\mathbf{x}) \le 0$ 都自动雕刻出一个凸的可行域。:numref:`fig_mdl-opt-epigraph-sublevel`(a) 对一条抛物线画出这两个集合。

![上境图与下水平集。(a) 凸函数 $f(x) = \tfrac12 x^2 + \tfrac14$ 的上境图（阴影，向上无界延伸）是一个凸集，因此它任意两点之间的弦停留在内部。在高度 $c$ 处切开上境图并投影到 $x$ 轴上，得到下水平集 $\{f \le c\}$。(b) $f(x) = \sqrt{|x|}$ 的每一个下水平集都是一个区间，然而上境图不是凸的：弦的中点落在图像下方。](../img/mdl-opt-epigraph-sublevel.svg)
:label:`fig_mdl-opt-epigraph-sublevel`

不过要小心：逆命题并不成立。$f(x) = \sqrt{|x|}$ 的每一个下水平集都是一个凸区间 $\{|x| \le c^2\}$，然而 $f$ 本身并不是凸的。在 $x = 0$、$y = 1$ 与 $\theta = \tfrac12$ 处，图像坐在 $\sqrt{1/2} \approx 0.71$，而弦坐在它下方的 $0.5$（:numref:`fig_mdl-opt-epigraph-sublevel`(b)）。

### 局部极小值是全局的（Local Minima Are Global）
:label:`subsec_mdl-local-global`

值得注意的是，单凭弦条件已经足以回答我们开头提出的问题。:numref:`fig_mdl-opt-local-equals-global` 对照两种地形：凸目标上的单独一个吸引盆（basin），与双井上两个相互竞争的吸引盆。

![(a) 在凸目标上，带小固定步长的梯度下降从任一起点都到达全局极小化点。(b) 在双井上，同一更新从不同起点到达不同的极小值；两个吸引盆在局部极大值处相遇。](../img/mdl-opt-local-equals-global.svg)
:label:`fig_mdl-opt-local-equals-global`

**命题（局部极小值是全局的）。** *若 $f$ 在凸集 $C$ 上是凸的，则 $f$ 在 $C$ 上的每一个局部极小化点都是全局极小化点。*

**证明。** 设 $\mathbf{x}^\star$ 是一个局部极小化点，并设 $\mathbf{y} \in C$ 是任何其他点。对足够小的 $\theta > 0$，沿指向 $\mathbf{y}$ 的线段上的点 $\mathbf{z}_\theta = (1-\theta)\mathbf{x}^\star + \theta\mathbf{y}$ 落在 $\mathbf{x}^\star$ 为极小的那个邻域（neighborhood）内部。把局部极小性与弦不等式合在一起，得到

$$
f(\mathbf{x}^\star) \;\le\; f(\mathbf{z}_\theta)
\;\le\; (1-\theta)f(\mathbf{x}^\star) + \theta f(\mathbf{y}).
$$

从两端减去 $(1-\theta)f(\mathbf{x}^\star)$ 并除以 $\theta > 0$，得到 $f(\mathbf{x}^\star) \le f(\mathbf{y})$。$\blacksquare$

几何图像同样干脆：若 $C$ 里任何地方存在严格更好的点 $\mathbf{y}$，从 $\mathbf{x}^\star$ 指向 $\mathbf{y}$ 的弦会立刻向下倾斜，迫使图像在离 $\mathbf{x}^\star$ 任意近处落到 $f(\mathbf{x}^\star)$ 之下，与局部极小性矛盾。

现在让我们跑开头的实验，看看这条命题在数值上如何展开。我们对碗 $(x - \tfrac12)^2$ 与双井 $\phi$ 施加同一个梯度下降循环（步长 $0.05$，$600$ 步），从 $[-1.5, 1.5]$ 上均匀抽出的同样 $500$ 个点出发。因为步长很小，每一个迭代点都沿下坡滚动，不会跳过中央的隆起，因此 $\phi$ 上的一次运行应当落在局部极大值它自己那一侧的井里。我们把那个局部极大值算作 $\phi'(x) = 4x^3 - 4x + \tfrac12$ 的一个根，并检查落到它右侧的起点比例，是否与结束在较浅的右井里的运行比例相符。

```{.python .input #convexity-basins}
def gd(grad_fn, x, eta=0.05, steps=600):
    for _ in range(steps):
        x = x - eta * grad_fn(x)
    return x

phi = lambda x: (x**2 - 1)**2 + 0.5 * x        # tilted double well
dphi = lambda x: 4 * x * (x**2 - 1) + 0.5      # its derivative
rng = np.random.default_rng()
inits = rng.uniform(-1.5, 1.5, size=500)       # 500 random starting points
bowl = gd(lambda x: 2 * (x - 0.5), inits)      # convex: (x - 1/2)^2
well = gd(dphi, inits)
left, right = well[well < 0], well[well > 0]
print(f'bowl: all {bowl.size} runs end at x = {bowl.mean():.6f}'
      f' (spread {np.ptp(bowl):.0e})')
for name, w in (('left ', left), ('right', right)):
    print(f'well, {name}: {w.size} runs, x = {w.mean():.4f}, phi = {phi(w.mean()):.4f}')
x_max = np.sort(np.roots([4, 0, -4, 0.5]).real)[1]   # local max of phi
print(f'local max at {x_max:.4f}: predicted share right {(1.5 - x_max) / 3:.3f},'
      f' observed {right.size / inits.size:.3f}')
```

在碗上，全部 $500$ 次运行都收敛到 $x = 0.5$，误差在数值舍入之内。在双井上，运行干净地分成两营：一营在 $x \approx -1.0575$，那里 $\phi \approx -0.515$；另一营在 $x \approx 0.9304$，那里 $\phi \approx 0.483$——几乎差了整整一个单位。分开两个吸引盆的局部极大值坐在 $x \approx 0.127$，因此均匀起点中有比例 $(1.5 - 0.127)/3 \approx 0.458$ 落到它右侧。跨随机抽取，观察到的比例在 $46\%$ 附近几个百分点内徘徊，与预测相符，误差来自 $500$ 个起点的抽样噪声（sampling noise）。

两次实验跑的是完全相同的优化器（optimizer）；只有目标变了。凸性消除了第二个吸引盆，但它本身并不保证梯度下降会到达极小化点——那仍然需要光滑性（smoothness）与安全步长，如 :numref:`subsec_mdl-gd-smoothness`。

### 一阶条件（The First-Order Condition）

弦条件的优点是不需要导数，但优化证明是由梯度搭起来的。当 $f$ 可微时，凸性取一种等价的一阶形式：任何一点处的切超平面（tangent hyperplane）是函数的一个*全局下估计*（global under-estimator），

$$
f(\mathbf{y}) \;\ge\; f(\mathbf{x}) + \nabla f(\mathbf{x})^\top (\mathbf{y} - \mathbf{x})
\qquad \textrm{for all } \mathbf{x}, \mathbf{y} \in C.
$$
:eqlabel:`eq_mdl-opt-first-order`

在 $f(x) = x^2$ 于 $x = 1$ 处核对这一点：切线是 $1 + 2(y - 1) = 2y - 1$，图像与切线之间的竖直缺口是 $y^2 - (2y - 1) = (y - 1)^2 \ge 0$，对每一个 $y$ 都成立。停下来体会 :eqref:`eq_mdl-opt-first-order` 是多么强的一条陈述：在单独一点 $\mathbf{x}$ 处算出的单独一个梯度，从下方界定了定义域里每一个其他点处的 $f$。本节余下部分几乎每一则证明都建立在这一条不等式上。:numref:`fig_mdl-opt-chord-above-graph` 把前两项检验并排放在一起：弦落在图像上方，而切线落在图像下方。

![两项等价条件。(a) 连接图像上两点的弦落在图像上方：$f(\theta\mathbf{x}+(1-\theta)\mathbf{y})\le\theta f(\mathbf{x})+(1-\theta)f(\mathbf{y})$。(b) 任何一点处的切线落在图像下方：$f(\mathbf{y})\ge f(\mathbf{x})+\nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$。](../img/mdl-opt-chord-above-graph.svg)
:label:`fig_mdl-opt-chord-above-graph`

### 二阶条件（The Second-Order Condition）

对光滑目标，核对凸性最快的办法通常是一项矩阵检验。当 $f$ 在一个**开**凸定义域 $C$ 上二次可微时，$f$ 是凸的，当且仅当它的海森矩阵（Hessian）处处半正定：

$$
\nabla^2 f(\mathbf{x}) \succeq 0 \qquad \textrm{for all } \mathbf{x} \in C.
$$

在一维，这归结为熟悉的微积分法则 $f''(x) \ge 0$：曲线向上弯曲。在 $d$ 维，它说穿过 $\mathbf{x}$ 的每一条一维切片都向上弯曲，因为 $\mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v}$ 是 $f$ 沿方向 $\mathbf{v}$ 的直线上的二阶导数（:numref:`sec_mdl-multivariable_calculus`）。

这项矩阵检验立刻了结三个主力例子。第一，带对称 $\mathbf{A}$ 的二次函数 $\tfrac12\mathbf{x}^\top \mathbf{A} \mathbf{x} + \mathbf{b}^\top\mathbf{x}$ 有常数海森矩阵 $\mathbf{A}$，因此它是凸的，当且仅当 $\mathbf{A} \succeq 0$。第二，设计矩阵（design matrix） $\mathbf{X} \in \mathbb{R}^{n \times d}$（$n$ 个样本，$d$ 个权重）的最小二乘（least squares）损失 $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 有海森矩阵 $\mathbf{X}^\top \mathbf{X}$；因为对每一个 $\mathbf{v}$ 都有 $\mathbf{v}^\top \mathbf{X}^\top\mathbf{X} \mathbf{v} = \|\mathbf{X}\mathbf{v}\|^2 \ge 0$，最小二乘始终是凸的（:numref:`subsec_mdl-psd`）。第三，标量函数 $e^x$、$-\log x$ 与 $x \log x$ 在各自的定义域上都是凸的，因为它们的二阶导数 $e^x$、$1/x^2$ 与 $1/x$ 处处为正。

我们为什么坚持定义域 $C$ 是开的？在一个更低维的定义域上，只有停留在 $C$ 内部的方向才要紧：例如，$x^2 - y^2$ 限制在直线 $y = 0$ 上是凸的，即便它完整的二维海森矩阵是不定的（indefinite）。

现在我们验证三项检验挑出的恰好是同一类函数。证明有四个短部分，值得记住的是第二部分：在一条弦的*中间*点处应用切线下界，使梯度项相消——证明 Jensen 不等式时我们会用同一招。

**命题（三项刻画一致）。** *设 $f$ 在开凸定义域 $C$ 上可微。则弦条件 :eqref:`eq_mdl-opt-chord` 与一阶条件 :eqref:`eq_mdl-opt-first-order` 等价。若 $f$ 二次可微，两者都等价于 $C$ 上 $\nabla^2 f(\mathbf{x}) \succeq 0$。*

**证明。** *（弦 $\Rightarrow$ 一阶。）* 固定 $\mathbf{x}, \mathbf{y} \in C$ 与 $\theta \in (0, 1]$。在中间点 $\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})$ 处应用弦不等式，从两端减去 $f(\mathbf{x})$，并除以 $\theta$：

$$
\frac{f(\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})) - f(\mathbf{x})}{\theta}
\;\le\; f(\mathbf{y}) - f(\mathbf{x}).
$$

令 $\theta \downarrow 0$，左端趋近方向导数（directional derivative） $\nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})$，得到 :eqref:`eq_mdl-opt-first-order`。

*（一阶 $\Rightarrow$ 弦。）* 令 $\mathbf{z} = \theta\mathbf{x} + (1-\theta)\mathbf{y}$，并在 $\mathbf{z}$ 处把切线下界用两次，一次朝向每一个端点：

$$
f(\mathbf{x}) \ge f(\mathbf{z}) + \nabla f(\mathbf{z})^\top(\mathbf{x} - \mathbf{z}),
\qquad
f(\mathbf{y}) \ge f(\mathbf{z}) + \nabla f(\mathbf{z})^\top(\mathbf{y} - \mathbf{z}).
$$

把第一条不等式乘以 $\theta$，第二条乘以 $1 - \theta$，再相加。线性项合成 $\nabla f(\mathbf{z})^\top(\theta\mathbf{x} + (1-\theta)\mathbf{y} - \mathbf{z}) = 0$，留下 :eqref:`eq_mdl-opt-chord`。

*（二阶 $\Rightarrow$ 一阶。）* 通过定义 $g(t) = f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))$，把 $f$ 限制到 $\mathbf{x}$ 与 $\mathbf{y}$ 之间的线段上。它的二阶导数是 $g''(t) = (\mathbf{y} - \mathbf{x})^\top \nabla^2 f(\mathbf{x} + t(\mathbf{y} - \mathbf{x}))\,(\mathbf{y} - \mathbf{x}) \ge 0$。由带拉格朗日余项（Lagrange remainder）的泰勒定理（:numref:`sec_mdl-single_variable_calculus`），对某个 $\tau \in (0, 1)$ 有 $g(1) = g(0) + g'(0) + \tfrac12 g''(\tau)$。丢掉非负的余项，得到 :eqref:`eq_mdl-opt-first-order`。

*（一阶 $\Rightarrow$ 二阶。）* 反设对某个 $\mathbf{x} \in C$ 与方向 $\mathbf{v}$ 有 $\mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v} < 0$。沿 $\mathbf{v}$ 展开 $f$，得到

$$
f(\mathbf{x} + t\mathbf{v}) = f(\mathbf{x}) + t\, \nabla f(\mathbf{x})^\top\mathbf{v}
+ \frac{t^2}{2}\, \mathbf{v}^\top \nabla^2 f(\mathbf{x})\, \mathbf{v} + o(t^2).
$$

对足够小的 $t > 0$，负的二次项压过 $o(t^2)$ 余项，因此 $f(\mathbf{x} + t\mathbf{v})$ 严格落到切线值 $f(\mathbf{x}) + t \nabla f(\mathbf{x})^\top\mathbf{v}$ 之下，与 :eqref:`eq_mdl-opt-first-order` 矛盾。$\blacksquare$

### 三项检验的数值核对（A Numerical Check of the Three Tests）

让我们在两个损失上把三项检验都用数值跑一遍：带 $n = 20$ 个随机样本与 $d = 2$ 个权重的最小二乘目标 $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$，以及开头实验里的双井 $\phi$。对最小二乘，我们已经知道违反量的精确公式：像对 $x^2$ 那样展开平方，给出弦缺口（图像减弦）为 $-\tfrac12\theta(1-\theta)\|\mathbf{X}(\mathbf{u} - \mathbf{v})\|^2$，切线缺口（切线减图像）为 $-\tfrac12\|\mathbf{X}(\mathbf{v} - \mathbf{u})\|^2$，两者都非正。对每一个损失，下面的代码在 $[-1.5, 1.5]^d$ 里抽取 $1{,}000$ 条随机弦与切线，报告每一种的最大违反，并检查抽样点上最小的海森特征值（eigenvalue）。

```{.python .input #convexity-three-lenses}
X, y = rng.normal(size=(20, 2)), rng.normal(size=20)  # least squares, d = 2
losses = {'least squares': (2, lambda w: 0.5 * ((X @ w - y) ** 2).sum(),
                            lambda w: X.T @ (X @ w - y), lambda w: X.T @ X),
          'double well': (1, lambda w: phi(w[0]), dphi,  # phi'' = 12 x^2 - 4
                          lambda w: np.diag(12 * w**2 - 4))}
print('               worst chord gap  worst tangent gap  smallest Hessian eig')
for name, (d, f, grad, hess) in losses.items():
    U, V = rng.uniform(-1.5, 1.5, size=(2, 1000, d))  # 1000 random pairs
    T = rng.uniform(size=1000)
    chord = [f(t * u + (1 - t) * v) - (t * f(u) + (1 - t) * f(v))
             for u, v, t in zip(U, V, T)]             # graph minus chord
    tangent = [f(u) + grad(u) @ (v - u) - f(v)        # tangent minus graph
               for u, v in zip(U, V)]
    eig = min(np.linalg.eigvalsh(hess(u))[0] for u in U)
    print(f'{name:15s}{max(chord):15.3f}{max(tangent):19.3f}{eig:22.3f}')
i = int(np.argmax(chord))                             # the double well's worst
print(f'worst chord of the double well: from {U[i, 0]:.2f} to {V[i, 0]:.2f}')
```

对最小二乘，没有一条抽样弦跌到图像下方，没有一条切线升到图像上方，海森特征值保持为正，正如代数所预言。双井三项核对全部失败：它最坏的弦在两个山谷里的点之间切到图像下方将近一个单位，它的切线切开曲线，而它的二阶导数在中央隆起处落到 $-4$ 附近，那里 $\phi''(0) = -4$。不过请注意检验之间的一种不对称。随机抽样可以*反驳*凸性——单独一条坏弦就是 $\phi$ 的一个完整反例——但它永远不能*证明*凸性；对最小二乘，它只是没有找到违反。证明最小二乘凸性的是海森检验，因为 $\mathbf{X}^\top \mathbf{X}$ 在每一个 $\mathbf{w}$ 处都是同一个半正定矩阵。

### 严格凸性与强凸性（Strict and Strong Convexity）

普通凸性仍然允许任意平坦的段落，而在平坦段落上，梯度下降可以爬得任意慢。要保证快速收敛，我们需要处处与零保持距离的曲率（curvature）。三个简单函数说明这一层级，画在 :numref:`fig_mdl-opt-convexity-hierarchy`(a) 里。直线 $f(x) = x$ 是凸的但不是严格凸的，因为它的弦正好坐在图像上。四次函数 $x^4$ 是严格凸的——它的二阶导数 $12x^2$ 只在 $0$ 处消失，因此它的斜率处处严格增加——然而 $f''(0) = 0$ 使它在极小化点处完全平坦。相比之下，二次函数 $x^2$ 在每一点都有常数曲率 $f''(x) = 2$。

强凸性把这一观察变成一条定量的界。对 $\mu > 0$，函数 $f$ 是 **$\mu$-强凸**的，如果减去一条曲率为 $\mu$ 的二次函数后留下一个凸函数——也就是说，如果 $h(\mathbf{x}) = f(\mathbf{x}) - \tfrac{\mu}{2}\|\mathbf{x}\|^2$ 是凸的。当 $f$ 可微时，把一阶条件用到 $h$ 上（它的梯度是 $\nabla f(\mathbf{x}) - \mu\mathbf{x}$），并用恒等式 $\|\mathbf{y}\|^2 - \|\mathbf{x}\|^2 - 2\mathbf{x}^\top(\mathbf{y} - \mathbf{x}) = \|\mathbf{y} - \mathbf{x}\|^2$，得到等价的不等式

$$
f(\mathbf{y}) \;\ge\; f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})
+ \frac{\mu}{2}\, \|\mathbf{y} - \mathbf{x}\|^2
\qquad \textrm{for all } \mathbf{x}, \mathbf{y}.
$$
:eqlabel:`eq_mdl-opt-strong-convexity`

几何上，$f$ 的图像不仅必须坐在 $\mathbf{x}$ 处切线的上方，还必须坐在一条在那里与它相切、曲率为 $\mu$ 的抛物线上方。把二阶条件用到 $h$ 上，得到矩阵检验：二次可微的 $f$ 是 $\mu$-强凸的，当且仅当处处 $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$，其中 $\mathbf{I}$ 是单位矩阵（identity matrix）。因此 $x^2$ 是 $2$-强凸的，而 $x^4$ 在 $0$ 的任何邻域上都未能强凸，因为对每一个 $\mu > 0$ 都有 $f''(0) = 0 < \mu$。也请注意一项实际的额外好处：把岭惩罚（ridge penalty） $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 加到任何凸损失上，立刻使和成为 $\lambda$-强凸的，因为减去 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 就恢复原来的凸损失。权重衰减不只是缩小参数；它保证强凸性。

![(a) 凸、严格凸、强凸：$x$ 的弦落在图像上，$x^4$ 在原点处平坦，$x^2$ 处处弯曲。(b) 一个 $\mu$-强凸、$L$-光滑的函数，这里是 $f(x)=\tfrac12x^2+3\log\cosh x$，夹在两条于 $x_0=1$ 处相切的抛物线之间，曲率分别为 $\mu=1$ 与 $L=4$；它们的比是 $\kappa$。](../img/mdl-opt-convexity-hierarchy.svg)
:label:`fig_mdl-opt-convexity-hierarchy`

强凸性是光滑性的自然对应。回忆 :numref:`subsec_mdl-gd-smoothness`：$f$ 是 **$L$-光滑**（$L$-smooth）的，当它的梯度是 $L$-Lipschitz 的，$\|\nabla f(\mathbf{x}) - \nabla f(\mathbf{y})\| \le L\|\mathbf{x} - \mathbf{y}\|$；对一个凸的二次可微函数，这意味着 $\nabla^2 f \preceq L\mathbf{I}$。光滑性在图像上方放一条二次上界（quadratic ceiling），$f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$，而强凸性在它下方放一条二次下界（quadratic floor） :eqref:`eq_mdl-opt-strong-convexity`。合在一起，它们把 $f$ 夹在两条曲率分别为 $\mu$ 与 $L$ 的相切抛物线之间，如 :numref:`fig_mdl-opt-convexity-hierarchy`(b) 对 $f(x) = \tfrac12 x^2 + 3\log\cosh x$ 所示，它的二阶导数 $f''(x) = 1 + 3/\cosh^2 x$ 落在 $\mu = 1$ 与 $L = 4$ 之间。

比值 $\kappa = L/\mu$ 是**条件数**（condition number），推广了我们在 :numref:`subsec_mdl-quadratic-model` 里对二次函数遇到的特征值比。在我们的贯穿二次函数 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上，极端曲率是 $\mu = 1$ 与 $L = 1000$，给出 $\kappa = 10^3$。

### 次梯度（Subgradients）

像 $\ell_1$ 范数 $\|\mathbf{x}\|_1$ 与合页损失 $\max(0, 1 - z)$ 这样的重要损失有尖锐的拐角，那里不存在梯度，:eqref:`eq_mdl-opt-first-order` 也无法按原样写出。与其放弃切线下界，我们保留梯度原先在做的*工作*——产生一个全局线性下估计——并把那份工作变成一个定义。向量 $\mathbf{g}$ 是 $f$ 在 $\mathbf{x}$ 处的一个**次梯度**，如果

$$
f(\mathbf{y}) \;\ge\; f(\mathbf{x}) + \mathbf{g}^\top (\mathbf{y} - \mathbf{x})
\qquad \textrm{for all } \mathbf{y}.
$$
:eqlabel:`eq_mdl-opt-subgradient`

$\mathbf{x}$ 处全部次梯度所成的集合称为**次微分**（subdifferential），记作 $\partial f(\mathbf{x})$。凡是凸函数 $f$ 可微的地方，次微分收缩成单独一个向量 $\{\nabla f(\mathbf{x})\}$。然而在拐角处，它扇开成一整族支撑斜率（:numref:`fig_mdl-opt-subgradient-fan`）。对 $f(x) = |x|$ 在 $x = 0$ 处，每一个斜率 $g \in [-1, 1]$ 都对一切 $y$ 满足 $|y| \ge g y$，因此 $\partial f(0) = [-1, 1]$；类似地，对合页损失 $\max(0, 1 - z)$ 在折点（kink） $z = 1$ 处，我们得到 $\partial f(1) = [-1, 0]$。

![在 $f(x) = |x|$ 的折点处梯度不存在，但次微分是一个集合：每一个斜率 $g \in \left(-1, 1\right)$ 都定义一条落在 V 下方的支撑线（supporting line），而两个极端斜率 $\pm 1$ 沿分支本身，因此 $\partial f(0)$ 是从 $-1$ 到 $1$ 的整个区间。零斜率成员（橙色）是最优性证书 $0 \in \partial f(0)$：这个拐角是一个无需可微性即可认证的极小值。](../img/mdl-opt-subgradient-fan.svg)
:label:`fig_mdl-opt-subgradient-fan`

这立刻给出一项无需导数的最优性检验：$\mathbf{x}^\star$ 极小化 $f$，当且仅当 $\mathbf{0} \in \partial f(\mathbf{x}^\star)$。证明是一行同义反复：在 :eqref:`eq_mdl-opt-subgradient` 里令 $\mathbf{g} = \mathbf{0}$，读作对一切 $\mathbf{y}$ 有 $f(\mathbf{y}) \ge f(\mathbf{x}^\star)$，而这字面上就是全局极小化点的定义。

凸函数是否始终拥有一个次梯度？在它定义域的每一个内点（interior point）处，是的——证明 Jensen 不等式时我们会依赖这一事实。在一维，理由是初等的。对开区间里 $f$ 为凸的任意三点 $a < b < c$，在 $b$ 处整理弦不等式，得到

$$
\frac{f(b) - f(a)}{b - a} \;\le\; \frac{f(c) - f(a)}{c - a} \;\le\; \frac{f(c) - f(b)}{c - b},
$$

这意味着弦的斜率从左到右非减。因此，任何内点 $x_0$ 处的差商（difference quotient） $q(x) = (f(x) - f(x_0))/(x - x_0)$ 关于 $x$ 非减，所以它的单侧极限——左导数与右导数 $f'_-(x_0) \le f'_+(x_0)$——都存在并且有限。每一个斜率 $g \in [f'_-(x_0), f'_+(x_0)]$ 都是一个次梯度：对 $y > x_0$ 我们有 $q(y) \ge f'_+(x_0) \ge g$，整理成 $f(y) \ge f(x_0) + g(y - x_0)$，而 $y < x_0$ 的情形是对称的。

同一保证延伸到 $d$ 维：在它定义域的每一个内点处，凸函数至少有一个次梯度，因此始终有一张支撑超平面（supporting hyperplane）贴在它的图像下方（:citet:`Rockafellar.1970`；:citet:`Boyd.Vandenberghe.2004`，第 2.5 节）。我们将不加证明地使用这一结果。不过请记住，作为搜索方向，次梯度比真正的梯度弱得多：沿 $-\mathbf{g}$ 迈步根本不必降低 $f$（在 $|x|$ 的极小值 $x = 0$ 处，合法的次梯度 $g = \tfrac12$ 迈到 $-\eta/2$，抬高了损失）。因此，次梯度法（subgradient method）需要递减的步长，并且收敛缓慢，误差只按 $1/\sqrt{k}$ 下降。

## 凸性的推论（Consequences of Convexity）
:label:`subsec_mdl-why-convexity-matters`

本书其余部分依赖凸性的三条主要推论，而这三条都从同一个几何源头涌出：一条支撑线或支撑超平面，处处从下方界定函数。对一个随机变量取平均，这条界给出 Jensen 不等式。在一个驻点处求值，它认证全局最优性——把 :numref:`subsec_mdl-local-global` 单从弦条件推出的结论磨得更锋利。沿梯度下降的各步加起来，它把局部进展变成全局收敛速率。Jensen 不等式自成一体，因此若你纯粹为优化而读，可以直接跳到下一小节。

### Jensen 不等式（Jensen's Inequality）
:label:`subsec_mdl-jensen`

期望损失、平均对数似然（log-likelihood）与 KL 散度（KL divergence）都面对同一个基本问题：一个平均的函数，与函数的平均相比如何？最简单的两点例子表明不等式指向哪一边。设 $Z$ 以各 $\tfrac12$ 的概率取值 $0$ 与 $2$，并设 $f(x) = x^2$。在均值处求 $f$ 的值给出 $f(\mathbb{E}[Z]) = f(1) = 1$，而对结果取 $f$ 的平均给出 $\mathbb{E}[f(Z)] = \tfrac12 \cdot 0 + \tfrac12 \cdot 4 = 2$。缺口 $1$ 不过是 $Z$ 的方差；事实上，对 $f(x) = x^2$，差 $\mathbb{E}[Z^2] - (\mathbb{E}[Z])^2$ 始终是方差。回头看 :numref:`fig_mdl-opt-chord-above-graph`(a)：弦不等式正在对一个权重为 $\theta$ 与 $1 - \theta$ 的两点分布做这精确的比较，而我们早先对 $x^2$ 算出的缺口 $\theta(1-\theta)(x - y)^2$ 就是那个分布的方差。

这一论证没有任何地方限于两点。归纳地应用 :eqref:`eq_mdl-opt-chord`（练习 :exref:`ex_mdl-convexity-prove-jensen-s-finite`）给出有限形式

$$
f\left(\sum_i \theta_i \mathbf{x}_i\right) \;\le\; \sum_i \theta_i\, f(\mathbf{x}_i),
\qquad \theta_i \ge 0,\ \sum_i \theta_i = 1.
$$
:eqlabel:`eq_mdl-opt-jensen-finite`

因为和为一的非负权重在点 $\mathbf{x}_i$ 上定义一个离散概率分布，自然的推广把有限平均换成任意期望（expectation）。

**命题（Jensen 不等式）。** *设 $f$ 在凸集 $C \subseteq \mathbb{R}^d$ 上是凸的，并设 $\mathbf{Z}$ 是取值于 $C$ 的随机向量，满足 $\mathbb{E}\|\mathbf{Z}\| < \infty$，且均值 $\mathbf{m} = \mathbb{E}[\mathbf{Z}]$ 落在 $C$ 的内部。则*

$$
f\left(\mathbf{m}\right) \;\le\; \mathbb{E}\left[f(\mathbf{Z})\right].
$$
:eqlabel:`eq_mdl-opt-jensen`

*若 $f$ 是严格凸的，等号成立当且仅当 $\mathbf{Z} = \mathbf{m}$ 以概率一成立。*

**证明。** 因为 $\mathbf{m}$ 落在 $C$ 的内部，$f$ 至少有一个次梯度 $\mathbf{g} \in \partial f(\mathbf{m})$。$\mathbf{m}$ 处的支撑超平面一次对每一个结果界定 $f$：由 :eqref:`eq_mdl-opt-subgradient`，

$$
f(\mathbf{Z}) \;\ge\; f(\mathbf{m}) + \mathbf{g}^\top (\mathbf{Z} - \mathbf{m}).
$$

现在对两端取期望。因为 $\mathbb{E}[\mathbf{Z} - \mathbf{m}] = \mathbf{0}$，线性项消失，留下 $\mathbb{E}[f(\mathbf{Z})] \ge f(\mathbf{m})$。当 $f$ 是严格凸的时，这张支撑超平面*只*在 $\mathbf{m}$ 处接触图像：若它也在某个 $\mathbf{x} \neq \mathbf{m}$ 处接触，严格凸性会迫使 $f\bigl(\tfrac{\mathbf{x} + \mathbf{m}}{2}\bigr) < \tfrac12 f(\mathbf{x}) + \tfrac12 f(\mathbf{m})$，使图像在中点处严格落到支撑超平面下方，矛盾。因此，凡是 $\mathbf{Z} \neq \mathbf{m}$，逐点不等式都是严格的，所以期望中的等号迫使 $\mathbf{Z} = \mathbf{m}$ 以概率一成立。$\blacksquare$

作为额外好处，同一条逐点界表明 $f(\mathbf{Z})$ 被一个可积随机变量从下方界定，因此 $\mathbb{E}[f(\mathbf{Z})]$ 始终有定义（可能是 $+\infty$，此时不等式平凡成立）。用平常的话说，在保持均值固定的同时把一个随机变量摊开，只能增加一个凸函数的期望值。对一个凹函数 $f$，不等式反过来：$\mathbb{E}[f(\mathbf{Z})] \le f(\mathbb{E}[\mathbf{Z}])$。

在机器学习（machine learning）里，Jensen 不等式最常见的应用是证明 KL 散度永不取负；:numref:`sec_mdl-information_theory` 把同一结果作为 Gibbs 不等式（Gibbs' inequality）再次遇到。

**推论（KL 散度的非负性）。** *对共同有限字母表上的概率分布 $p$ 与 $q$，并且凡是 $p(x) > 0$ 处都有 $q(x) > 0$，*

$$
D_{\textrm{KL}}(p \,\|\, q) \;=\; \sum_x p(x) \log \frac{p(x)}{q(x)} \;\ge\; 0,
$$

*等号成立当且仅当 $p = q$。*

**证明。** 抽取 $Z \sim p$，并对严格凸函数 $-\log$ 与正随机变量 $R = q(Z)/p(Z)$ 应用 Jensen 不等式：

$$
D_{\textrm{KL}}(p \,\|\, q)
= \mathbb{E}_p\left[-\log R\right]
\;\ge\; -\log \mathbb{E}_p[R]
= -\log \sum_{x : p(x) > 0} p(x)\, \frac{q(x)}{p(x)}
\;\ge\; -\log 1 = 0,
$$

其中最后一步用了 $\sum_{x : p(x) > 0} q(x) \le 1$。由 Jensen 不等式的等号条件，等号成立当且仅当 $R$ 以概率一为常数，并且 $q$ 在 $p$ 的支撑集（support）之外不放置质量——也就是说，$q = c\,p$ 且 $c = 1$。$\blacksquare$

把同一想法用到凹函数 $\log$ 上，得到经典的**算术–几何平均不等式**（arithmetic–geometric mean inequality）：对任何正数 $x_1, \ldots, x_N$，凹性给出 $\log\bigl(\tfrac1N \sum_i x_i\bigr) \ge \tfrac1N \sum_i \log x_i$，对两端取指数产生

$$
\frac{1}{N} \sum_{i=1}^N x_i \;\ge\; \left(\prod_{i=1}^N x_i\right)^{1/N},
$$

等号成立当且仅当全部 $x_i$ 相等，因为 $\log$ 是严格凹的。同样，:numref:`sec_mdl-latent-em-elbo` 的证据下界（evidence lower bound, ELBO）从下方界定一个期望的对数，是把 Jensen 不等式直接用到 $\log$ 上的又一次应用。

让我们从数值上检验 Jensen 间隙与 KL 的等号情形。第一，对 $Z \sim \mathcal{N}(0, 1)$ 与 $f(x) = e^x$，两端都可以用闭式（closed form）算出——$\mathbb{E}[e^Z] = \sqrt{e} \approx 1.649$ 对 $e^{\mathbb{E}[Z]} = 1$——并看蒙特卡洛（Monte Carlo）与它们相符到多近。第二，当我们经由 $(1 - \varepsilon)p + \varepsilon q$ 把 $q$ 混入 $p$ 时，KL 散度消失有多快：关于 $\varepsilon$ 线性，还是更快？

```{.python .input #convexity-jensen-mc}
rng = np.random.default_rng()
z = rng.normal(size=1_000_000)                 # Z ~ N(0, 1)
print(f'E[exp(Z)] = {np.exp(z).mean():.2f} vs exp(E[Z]) = {np.exp(z.mean()):.2f}'
      f'  (population: {np.exp(0.5):.4f} vs 1)')
kl = lambda p, q: (p * np.log(p / q)).sum(axis=1)
p = rng.dirichlet(np.ones(10), size=1000)      # 1000 random pairs, 10 symbols
q = rng.dirichlet(np.ones(10), size=1000)
print('median KL(p || (1-eps) p + eps q), eps = 1e-2, 1e-3, 1e-4:',
      *[f'{np.median(kl(p, (1 - e) * p + e * q)):.1e}' for e in (1e-2, 1e-3, 1e-4)])
```

蒙特卡洛平均落在 $1.65$ 对 $1.00$ 附近；抽取更多样本会缩小估计噪声，但结构性的 Jensen 间隙保持固定。在 KL 实验里，散度消失得比 $\varepsilon$ 快得多：$\varepsilon$ 每缩小十倍，中位散度大约缩小一百倍。展开对数解释了原因：一旦对每一个 $x$ 都有 $\varepsilon\,q(x)/p(x)$ 很小，$D_{\textrm{KL}}(p \,\|\, (1-\varepsilon)p + \varepsilon q) \approx \tfrac{\varepsilon^2}{2}\sum_x (q(x) - p(x))^2/p(x)$。（$p$ 对某个符号赋予极小概率的那些对，最晚进入这一二次体制，这就是为什么我们报告中位数而不是最大值。）等号以二次方式被逼近，并且只在极限 $q \to p$ 处达到。

### 局部极小值与全局极小值（Local and Global Minima）

我们已经证明凸函数的每一个局部极小值都是全局的（:numref:`subsec_mdl-local-global`）。三条同伴事实同样毫不费力地得出，每一条只需一行。第一，全部全局极小化点所成的集合是凸的：若 $\mathbf{x}$ 与 $\mathbf{y}$ 都达到极小值 $f^\star$，弦不等式迫使它们之间的每一点都落在 $f^\star$ 上或之下。第二，对开集上可微的凸 $f$，$\nabla f(\mathbf{x}) = \mathbf{0}$ 立刻蕴含 $f(\mathbf{x}) = f^\star$，因为带零梯度的一阶条件读作对一切 $\mathbf{y}$ 有 $f(\mathbf{y}) \ge f(\mathbf{x})$。第三，小梯度保证小的次优性间隙（suboptimality gap）：把一阶条件指向一个极小化点 $\mathbf{x}^\star$，给出 $f(\mathbf{x}) - f^\star \le \nabla f(\mathbf{x})^\top(\mathbf{x} - \mathbf{x}^\star) \le \|\nabla f(\mathbf{x})\|\,\|\mathbf{x} - \mathbf{x}^\star\|$。因此 :numref:`subsec_mdl-gd-smoothness` 的驻点结果——带 $\eta = 1/L$ 的梯度下降把最小梯度范数（norm）驱向零——对凸目标升级成关于*损失值*本身的一条保证，只要迭代点停留在离 $\mathbf{x}^\star$ 有界的距离之内。在 :numref:`subsec_mdl-convergence-rates` 里我们将证明它们确实如此，并钉死精确的速率。

请留意普通凸性*并不*保证的两件事：极小化点不必唯一（凸函数可以沿整条线段平坦），它甚至不必存在（$e^x$ 当 $x \to -\infty$ 时趋近 $0$，却从不达到它）。严格凸性排除多个极小化点，而强凸性同时保证存在性与唯一性。

**命题（唯一性）。** *严格凸的 $f$ 至多有一个极小化点。在非空闭凸集 $C$ 上连续的 $\mu$-强凸 $f$，若 $C$ 有非空内部，则恰好有一个。*

**证明。** 假定 $\mathbf{x} \neq \mathbf{y}$ 都是值为 $f^\star$ 的全局极小化点。由 $\theta = \tfrac12$ 处的严格弦不等式，它们的中点会满足 $f\bigl(\tfrac{\mathbf{x} + \mathbf{y}}{2}\bigr) < f^\star$，矛盾。因为强凸性蕴含严格凸性，剩下只需证明存在性。我们对 $C = \mathbb{R}^d$ 上可微的 $f$ 证明它，这覆盖本书里的无约束损失；一般情形沿同样步骤，在 $C$ 的一个内点处使用 $f - \tfrac{\mu}{2}\|\cdot\|^2$ 的一个次梯度。固定任何起点 $\mathbf{x}_0$。在 :eqref:`eq_mdl-opt-strong-convexity` 里，线性项至少是 $-\|\nabla f(\mathbf{x}_0)\|\,\|\mathbf{y} - \mathbf{x}_0\|$，因此每当 $\|\mathbf{y} - \mathbf{x}_0\| > 2\|\nabla f(\mathbf{x}_0)\|/\mu$ 时就有 $f(\mathbf{y}) > f(\mathbf{x}_0)$。于是下水平集 $\{\mathbf{y} : f(\mathbf{y}) \le f(\mathbf{x}_0)\}$ 有界，而 $f$ 的连续性保证它是闭的。非空闭有界集上的每一个连续函数都取得它的极小值，而这个下水平集上的极小值自动就是 $\mathbb{R}^d$ 上的全局极小值。$\blacksquare$

关于 $C$ 与连续性的技术假设，只是排除那些在定义域边界处向上跳跃的病态函数，本书的损失从不出现这种情形。相比之下，$e^x$ 缺失的极小化点出现在真实的机器学习里：练习 :exref:`ex_mdl-convexity-minimizer-existence` 把它直接追溯到线性可分（linearly separable）数据上的逻辑回归（logistic regression）。

### 收敛速率（Convergence Rates）
:label:`subsec_mdl-convergence-rates`

凸性告诉我们梯度下降*在哪里*停下，却不告诉我们它*有多快*到达那里——而在速度上，普通凸性许诺得少得出奇。比较 $f(x) = x^2$ 与 $f(x) = x^4$：两者都是严格凸的，唯一极小化点是 $0$，然而只有 $x^2$ 是强凸的。让我们对两个函数跑完全相同的梯度下降循环（$\eta = \tfrac18$，从 $x_0 = 1$ 出发） $10^4$ 步，看它们的行为有多么不同。

```{.python .input #mdl-convexity-strict-and-strong-convexity}
eta, steps = 1 / 8, 10_000
x2, x4 = np.ones(steps + 1), np.ones(steps + 1)  # iterates from x_0 = 1
for j in range(steps):                         # same start, same step
    x2[j + 1] = x2[j] - eta * 2 * x2[j]        # f(x) = x^2
    x4[j + 1] = x4[j] - eta * 4 * x4[j]**3     # f(x) = x^4
k = np.arange(1, steps + 1)
print('x^2: first k with x_k < 1e-6:', k[x2[1:] < 1e-6][0])
print('x^4: x_k * sqrt(k) at k = 1e2, 1e3, 1e4:',
      (x4[1:] * np.sqrt(k))[[99, 999, 9999]].round(3))
d2l.plot(k, [x4[1:]**4, x2[1:]**2], 'k', 'f(x_k)', xscale='log',
         yscale='log', ylim=(1e-12, 1), legend=['x^4', 'x^2'])
```

对照是戏剧性的。在 $x^2$ 上，每一步把迭代点乘以常数因子 $1 - 2\eta = 0.75$，只需 $49$ 步就把它驱到 $10^{-6}$ 以下；损失几乎立刻跌出图的底部。相比之下，在 $x^4$ 上，每一步把 $x_k$ 乘以 $1 - 4\eta x_k^2$，这个收缩因子随着迭代点接近 $0$ 处的平坦山谷而越来越靠近 $1$。印出的乘积 $x_k\sqrt{k}$ 安定在 $1$ 附近，表明 $x_k$ 只按 $1/\sqrt{k}$ 衰减，并且在 $10{,}000$ 步之后仍坐在 $0.01$。因此在双对数图上，损失间隙 $x_k^4$ 描出一条斜率为 $-2$ 的直线。严格凸性排除多个极小化点，但它不能保证快速收敛；几何速率需要 $\mu > 0$。

接下来的两条命题把这一对照完全一般化：每一个光滑强凸函数都像 $x^2$ 那样几何收敛，而没有 $\mu > 0$ 时，我们只能保证 $O(1/k)$ 的衰减。两则证明都从 :numref:`subsec_mdl-gd-smoothness` 的**下降引理**（descent lemma）开始：对一个 $L$-光滑函数 $f$ 以及梯度步 $\mathbf{x}_{k+1} = \mathbf{x}_k - \tfrac1L\nabla f(\mathbf{x}_k)$，

$$
f(\mathbf{x}_{k+1}) \;\le\; f(\mathbf{x}_k) - \frac{1}{2L}\, \|\nabla f(\mathbf{x}_k)\|^2.
$$

每一步至少把目标降低 $\|\nabla f(\mathbf{x}_k)\|^2/(2L)$。在一般的非凸函数上，这只证明梯度缩小到零。凸性补上梯度与次优性间隙之间缺失的一环：每当 $f(\mathbf{x}_k) - f^\star$ 仍然很大时，梯度必须大到足以继续取得进展，因此迭代点不能在远离最优处停滞。

**命题（光滑凸函数上的梯度下降）。** *设 $f$ 是凸的且 $L$-光滑，并有极小化点 $\mathbf{x}^\star$。带 $\eta = 1/L$ 的梯度下降对每一个 $k \ge 1$ 满足*

$$
f(\mathbf{x}_k) - f(\mathbf{x}^\star) \;\le\; \frac{L\, \|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}.
$$
:eqlabel:`eq_mdl-opt-rate-convex`

因此损失间隙至少按 $1/k$ 衰减，并由光滑性常数以及到极小化点的初始距离的平方来缩放。给它配上数字：若 $L = 1$ 且 $\|\mathbf{x}_0 - \mathbf{x}^\star\| = 10$，这条界是 $50/k$，保证在 $5{,}000$ 步之内间隙低于 $10^{-2}$。

**证明。** 把下降引理与在 $\mathbf{x}_k$ 处朝向最优求值的一阶条件 :eqref:`eq_mdl-opt-first-order` 合在一起，$f(\mathbf{x}_k) - f(\mathbf{x}^\star) \le \nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{x}^\star)$：

$$
f(\mathbf{x}_{k+1}) - f(\mathbf{x}^\star)
\;\le\; \nabla f(\mathbf{x}_k)^\top (\mathbf{x}_k - \mathbf{x}^\star) - \frac{1}{2L} \|\nabla f(\mathbf{x}_k)\|^2.
$$

现在来到巧妙的一步：配方，使右端变成到 $\mathbf{x}^\star$ 的两个平方距离之差，

$$
\begin{aligned}
\nabla f(\mathbf{x}_k)^\top (\mathbf{x}_k - \mathbf{x}^\star) &- \frac{1}{2L} \|\nabla f(\mathbf{x}_k)\|^2 \\
&= \frac{L}{2} \left( \|\mathbf{x}_k - \mathbf{x}^\star\|^2
- \left\|\mathbf{x}_k - \mathbf{x}^\star - \tfrac{1}{L}\nabla f(\mathbf{x}_k)\right\|^2 \right).
\end{aligned}
$$

注意第二个范数不过是 $\|\mathbf{x}_{k+1} - \mathbf{x}^\star\|^2$。对 $j = 0, \ldots, k - 1$ 求和，右端干净地望远镜式相消：

$$
\begin{aligned}
\sum_{j=0}^{k-1} \left( f(\mathbf{x}_{j+1}) - f(\mathbf{x}^\star) \right)
&\le \frac{L}{2} \left( \|\mathbf{x}_0 - \mathbf{x}^\star\|^2 - \|\mathbf{x}_k - \mathbf{x}^\star\|^2 \right) \\
&\le \frac{L}{2}\, \|\mathbf{x}_0 - \mathbf{x}^\star\|^2.
\end{aligned}
$$

因为下降引理保证 $f(\mathbf{x}_j)$ 从不增加，最后一项 $f(\mathbf{x}_k) - f(\mathbf{x}^\star)$ 是和里最小的一项，因此 $k\left(f(\mathbf{x}_k) - f(\mathbf{x}^\star)\right)$ 被总和界定。除以 $k$ 得到 :eqref:`eq_mdl-opt-rate-convex`。$\blacksquare$

这则证明有两个特征值得注意。第一，维数 $d$ 从不出现：一个有十亿个权重、同样的 $L$ 与初始距离的模型，享有完全相同的最坏情形保证。第二，在求和之前，每步不等式有非负的左端 $f(\mathbf{x}_{k+1}) - f^\star \ge 0$，这迫使 $\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \|\mathbf{x}_k - \mathbf{x}^\star\|$：每一步都单调地更靠近每一个极小化点。

加上强凸性，把这一 $1/k$ 衰减变成几何速率。

**命题（强凸性下的线性速率）。** *设 $f$ 是 $\mu$-强凸且 $L$-光滑的，并有极小化点 $\mathbf{x}^\star$。带 $\eta = 1/L$ 的梯度下降满足*

$$
f(\mathbf{x}_k) - f(\mathbf{x}^\star)
\;\le\; \left(1 - \frac{\mu}{L}\right)^{k} \left( f(\mathbf{x}_0) - f(\mathbf{x}^\star) \right).
$$
:eqlabel:`eq_mdl-opt-rate-strong`

用话说，每一次迭代至少削掉剩余损失间隙的比例 $\mu/L = 1/\kappa$。

**证明。** 证明分成两个短步骤。第一，强凸性用次优性间隙从下方界定平方梯度范数。对 :eqref:`eq_mdl-opt-strong-convexity` 两端关于 $\mathbf{y}$ 取极小：左端达到它的极小值 $f(\mathbf{x}^\star)$，而右端是 $\mathbf{y}$ 的一个简单二次函数，在 $\mathbf{y} = \mathbf{x} - \tfrac{1}{\mu}\nabla f(\mathbf{x})$ 处取极小，那里它的值是 $f(\mathbf{x}) - \tfrac{1}{2\mu}\|\nabla f(\mathbf{x})\|^2$。整理得到

$$
\frac12\, \|\nabla f(\mathbf{x})\|^2 \;\ge\; \mu \left( f(\mathbf{x}) - f(\mathbf{x}^\star) \right)
\qquad \textrm{for all } \mathbf{x}.
$$
:eqlabel:`eq_mdl-opt-pl`

第二，把 :eqref:`eq_mdl-opt-pl` 直接代入下降引理：

$$
\begin{aligned}
f(\mathbf{x}_{k+1}) - f(\mathbf{x}^\star)
&\le f(\mathbf{x}_k) - f(\mathbf{x}^\star) - \frac{1}{2L} \|\nabla f(\mathbf{x}_k)\|^2 \\
&\le \left(1 - \frac{\mu}{L}\right) \left( f(\mathbf{x}_k) - f(\mathbf{x}^\star) \right).
\end{aligned}
$$

把这一收缩应用 $k$ 次，完成证明。$\blacksquare$

仔细看那则证明的后半：它根本没有援引凸性，只用了不等式 :eqref:`eq_mdl-opt-pl`。我们将在 :numref:`subsec_mdl-beyond-convexity` 回到这一出人意料的事实。也请注意相对非强凸情形的巨大加速：达到相对精度 $\epsilon$ 现在大约需要 $\kappa \log(1/\epsilon)$ 步，而不是 $O(1/\epsilon)$。在我们 $\kappa = 10^3$ 的贯穿二次函数上，按这条界，获得六位精度、$(1 - 10^{-3})^k \le 10^{-6}$，大约需要 $13{,}800$ 步。

:eqref:`eq_mdl-opt-rate-strong` 在实践中有多紧？让我们在一个最小二乘问题上度量它，其海森矩阵 $\mathbf{X}^\top\mathbf{X}$ 按构造有特征值 $1$ 与 $10$（$\mu = 1$，$L = 10$，$\kappa = 10$）。我们用 $\eta = 1/L$ 跑梯度下降，并跟踪相继损失间隙的实际每步比 $(f(\mathbf{w}_{k+1}) - f^\star)/(f(\mathbf{w}_k) - f^\star)$。

```{.python .input #convexity-rate-check}
rng = np.random.default_rng()
Q, _ = np.linalg.qr(rng.normal(size=(20, 2)))  # orthonormal columns
R, _ = np.linalg.qr(rng.normal(size=(2, 2)))   # random rotation
X = Q @ np.diag([1.0, np.sqrt(10.0)]) @ R      # X^T X has eigenvalues 1, 10
y = rng.normal(size=20)
f = lambda w: 0.5 * ((X @ w - y) ** 2).sum()
mu, L = np.linalg.eigvalsh(X.T @ X)[[0, -1]]
w_star = np.linalg.lstsq(X, y, rcond=None)[0]
w, gaps = np.zeros(2), [f(np.zeros(2)) - f(w_star)]
for _ in range(60):                            # gradient descent, eta = 1/L
    w = w - X.T @ (X @ w - y) / L
    gaps.append(f(w) - f(w_star))
r = np.array(gaps[1:]) / np.array(gaps[:-1])   # per-step contraction of f - f*
print(f'mu = {mu:.4f}, L = {L:.4f}: bound 1 - mu/L = {1 - mu / L:.4f},'
      f' its square {(1 - mu / L)**2:.4f}')
print('first three ratios:', r[:3].round(4), ' largest ratio:', r.max().round(4))
```

我们的界许诺每步收缩因子 $0.9$，然而从第二步起，测得的比是 $0.81$——也就是 $(1 - \mu/L)^2$。（第一个比依赖于随机起始方向，并且因运行而异。）在 $\mathbf{X}^\top\mathbf{X}$ 的特征向量（eigenvector）坐标里看这次更新，解释了发生了什么。取 $\eta = 1/L$，第一步把 $\mathbf{w} - \mathbf{w}^\star$ 的刚性特征分量乘以 $1 - L/L = 0$，把它完全抹掉。在二维里，只剩下慢分量；它到 $\mathbf{w}^\star$ 的距离每步缩小 $1 - \mu/L$，因此损失间隙——它关于那个距离是二次的——缩小 $(1 - \mu/L)^2$。在更高维，随着更快的特征分量衰减，这个比爬向 $(1 - \mu/L)^2$。

我们的短证明在收缩因子里让掉了一个平方。更锐的分析表明，带 $\eta = 1/L$ 的梯度下降事实上在*每一个* $L$-光滑、$\mu$-强凸函数上，每步把 $f - f^\star$ 收缩 $(1 - \mu/L)^2$ :cite:`Taylor.Hendrickx.Glineur.2018`，二次函数达到等号；练习 :exref:`ex_mdl-convexity-distance-contraction` 证明密切相关的界 $\kappa(1 - \mu/L)^{2k}$。回到我们 $\kappa = 10^3$ 的贯穿二次函数，损失间隙里的六位精度（到极小化点的距离里的三位）按我们的简单界大约要 $13{,}800$ 步，按真正的 $(1 - \mu/L)^2$ 速率大约 $6{,}900$ 步，而在最优固定步长 $\eta = 2/(\mu + L)$ 处只要一半，$3{,}454$ 步。这是 :numref:`sec_mdl-gradient-based-optimization` 在同一步长下为距离里的六位所计的 $6{,}908$ 步的一半。一个因子二来自我们证明的松弛，第二个来自把步长加倍。

## 识别凸性（Recognizing Convexity）
:label:`subsec_mdl-recognizing-convexity`

全局最优性与干净的收敛速率，只有在我们能判断一个给定损失函数是否凸时才有用。用手算海森矩阵很快变得繁琐（并且在折点处完全失败），因此实践中我们很少从零核对凸性。相反，我们通过把凸目标从简单的凸积木组装起来来认出它们。

### 凸函数的运算法则（A Calculus of Convex Functions）

四条初等运算保持凸性，机器学习里几乎每一个凸损失，都只用这四条法则从基本的凸原子搭起来。

1. **非负加权和。** 若 $f_1, \ldots, f_m$ 是凸的且 $w_i \ge 0$，则 $\sum_i w_i f_i$ 是凸的：只需把每一个 $f_i$ 的弦不等式乘以 $w_i$ 再相加。特别地，把一个凸的逐样本损失在训练集（training set）上取平均，始终得到一个凸目标。
2. **仿射预复合（affine pre-composition）。** 若 $f$ 是凸的，则 $\mathbf{x} \mapsto f(\mathbf{A}\mathbf{x} + \mathbf{b})$ 也是：一个仿射（affine）映射把 $\mathbf{x}$ 与 $\mathbf{y}$ 之间的线段送到它们的像之间的线段上，权重 $\theta$ 完全相同，因此弦不等式直接转移过来。结果是，任何关于模型*预测*为凸的损失，关于产生那些预测的*线性模型的权重*自动是凸的。
3. **逐点最大值与上确界。** 若每一个 $f_i$ 都是凸的，则 $\max_i f_i$ 也是。最快的证明用上境图：逐点最大值的上境图是各个上境图的交，而凸集的交是凸的。因此，任何一族仿射函数的上包络（upper envelope）都是凸的，无论这一族有多大。
4. **单调复合（monotone composition）。** 若 $g$ 是凸的，且 $h$ 既凸*又非减*，则复合 $h \circ g$ 是凸的。两行就证明它：

   $$
   h\bigl(g(\theta\mathbf{x} + (1-\theta)\mathbf{y})\bigr)
   \;\le\; h\bigl(\theta g(\mathbf{x}) + (1-\theta) g(\mathbf{y})\bigr)
   \;\le\; \theta\, h(g(\mathbf{x})) + (1-\theta)\, h(g(\mathbf{y})),
   $$

   其中第一条不等式用了 $g$ 的凸性连同 $h$ 的单调性，第二条用了 $h$ 的凸性。不要忘记对 $h$ 的单调性要求：$h(t) = t^2$ 是凸的但不是非减的，把它与凸函数 $g(x) = x^2 - 1$ 复合，产生非凸的双井 $(x^2 - 1)^2$（加上 $x/2$ 之后变成 $\phi$）。

这四条法则一次认证几乎全部标准凸损失。合页损失 $\max(0, 1 - y\,\mathbf{w}^\top\mathbf{x})$ 是 $\mathbf{w}$ 的两个仿射函数的最大值（法则 3 与 2）。$\ell_1$ 范数 $\|\mathbf{w}\|_1 = \sum_i \max(w_i, -w_i)$ 是仿射函数最大值之和（法则 1、3 与 2）。逻辑损失（logistic loss） $\log(1 + e^{-y\,\mathbf{w}^\top\mathbf{x}})$ 从标量函数 $t \mapsto \log(1 + e^t)$ 出发——它是凸的，因为其二阶导数 $e^t/(1 + e^t)^2$ 严格为正——再与一个仿射映射预复合（法则 2），并对训练样本求和（法则 1）。把岭惩罚 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 加到其中任何一个上，产生一个强凸目标。不过请注意，凸性在法则 3 下并不自动升级成强凸性：$\max(x^2, 1 - x)$ 是凸的，然而它在 $x^2 = 1 - x$ 的两个根之间的整个区间 $(-1.618, 0.618)$ 上等于平坦的仿射直线 $1 - x$，因此它不是强凸的。

请注意我们清单里明显缺席的东西：与一个既非仿射也非凸的内映射复合。两层神经网络（neural network） $\mathbf{W}_2\,\mathrm{relu}(\mathbf{W}_1\mathbf{x})$ 关于它的权重恰好是这样一种复合，而这正是凸性崩溃的地方（:numref:`subsec_mdl-beyond-convexity`）。

### 对数和指数与 Softmax 协方差（Log-Sum-Exp and the Softmax Covariance）

有一个基本损失恰好落在上面四条法则之外：每一个 softmax 交叉熵（cross-entropy）损失核心处的对数和指数（log-sum-exp）函数 $\mathrm{lse}(\mathbf{x}) = \log \sum_{i=1}^d e^{x_i}$。几何上，$\mathrm{lse}(\mathbf{x})$ 是 $\max_i x_i$ 的一个光滑上近似，超出它从不超过 $\log d$。与其把它硬塞进复合法则，我们可以经由它的海森矩阵直接认证它的凸性——而这个海森矩阵原来有一个异常干净的概率解释。

**命题（对数和指数是凸的）。** *$\mathrm{lse}$ 在 $\mathbf{x}$ 处的海森矩阵是*

$$
\nabla^2 \mathrm{lse}(\mathbf{x}) = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top,
\qquad \mathbf{s} = \mathrm{softmax}(\mathbf{x}),
$$
:eqlabel:`eq_mdl-opt-lse-hessian`

*它是从 $\mathbf{s}$ 抽出的一个类别的独热编码（one-hot encoding）的协方差矩阵（covariance matrix）。因为每一个协方差矩阵都是半正定的，$\mathrm{lse}$ 是凸的。*

**证明。** 求导一次给出 $\partial\, \mathrm{lse} / \partial x_i = e^{x_i} / \sum_k e^{x_k} = s_i$，因此 $\mathrm{lse}$ 的梯度不过是 softmax 向量 $\mathbf{s}$。用商法则（quotient rule）对 $s_i = e^{x_i}/\sum_k e^{x_k}$ 再求导一次，得到

$$
\frac{\partial s_i}{\partial x_j}
= \frac{\delta_{ij}\, e^{x_i}}{\sum_k e^{x_k}} - \frac{e^{x_i}\, e^{x_j}}{\left(\sum_k e^{x_k}\right)^2}
= s_i\,(\delta_{ij} - s_j),
$$

这是 $\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ 的 $(i, j)$ 元（与 :numref:`sec_mdl-matrix-calculus` 里导出的同一个 softmax 雅可比矩阵（Jacobian））。现在设 $Y$ 是以概率 $P(Y = i) = s_i$ 抽出的随机类别指标，并设 $\mathbf{e}_Y$ 是它的独热向量。则 $\mathbb{E}[\mathbf{e}_Y] = \mathbf{s}$ 且 $\mathbb{E}[\mathbf{e}_Y \mathbf{e}_Y^\top] = \mathrm{diag}(\mathbf{s})$，因此海森矩阵字面上就是 $\textrm{Cov}(\mathbf{e}_Y) = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$。每一个协方差矩阵都是半正定的；明确地，对任何方向 $\mathbf{v}$，

$$
\mathbf{v}^\top \nabla^2 \mathrm{lse}(\mathbf{x})\, \mathbf{v}
= \sum_i s_i v_i^2 - \left(\sum_i s_i v_i\right)^2
= \mathbb{E}\left[v_Y^2\right] - \left(\mathbb{E}[v_Y]\right)^2
= \textrm{Var}(v_Y) \;\ge\; 0. \;\blacksquare
$$

换句话说，对数和指数沿方向 $\mathbf{v}$ 的曲率，不过是坐标 $v_Y$ 在 softmax 分布下的方差。

这一公式立刻给出三条实际推论。第一，作为 logit 的函数的交叉熵损失 $\ell(\mathbf{z}) = \mathrm{lse}(\mathbf{z}) - z_y$（真实类别为 $y$），是对数和指数减去一个线性项，因此是凸的。第二，softmax 回归（softmax regression）（:numref:`sec_softmax`）把仿射 logit $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ 送进 $\ell(\mathbf{z})$，因此由法则 2，损失关于权重是凸的：在固定特征上训练一个线性分类器（linear classifier）始终是一个凸问题。第三，方差公式立刻预言沿全一向量 $\mathbf{1}$ 有一个*零*特征值，因为每当全部分量 $v_i$ 相等时 $\textrm{Var}(v_Y) = 0$。那个平坦方向反映了使数值稳定的 softmax 成为可能的移位不变性（shift invariance） $\mathrm{lse}(\mathbf{x} + c\mathbf{1}) = \mathrm{lse}(\mathbf{x}) + c$。同一个雅可比矩阵 $\mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top$ 也支配每一个注意力头（attention head）的反向传播（backward pass），其注意力权重是查询（query）–键（key）得分的 softmax（:numref:`sec_attention-scoring-functions`）。

对数和指数的曲率能有多大？如练习 :exref:`ex_mdl-convexity-smoothing-maximum` 所证明，无论 logit 如何，它的海森矩阵没有任何特征值超过 $\tfrac12$，因此 $\tfrac12$ 是一个全局光滑性常数。那个上限在哪里被逼近，而在典型 logit 处损失有多弯？下面，我们抽取 $10{,}000$ 个随机的六类 logit 向量，用温度（temperature）乘数 $c$ 缩放它们，并报告全部抽取中最大的海森特征值以及中位数。

```{.python .input #convexity-lse-hessian}
z = rng.normal(size=(10_000, 6))               # 10,000 draws of six logits
print('  c   largest eigenvalue   median')
for c in (0.1, 1.0, 3.0, 10.0, 30.0):
    s = np.exp(c * z - (c * z).max(axis=1, keepdims=True))
    s /= s.sum(axis=1, keepdims=True)          # softmax of each row
    hess = s[:, :, None] * np.eye(6) - s[:, :, None] * s[:, None, :]
    top = np.linalg.eigvalsh(hess)[:, -1]      # largest eigenvalue per draw
    print(f'{c:5.1f}  {top.max():14.4f}  {np.median(top):12.4f}')
```

如所预言，最大特征值从不超过 $\tfrac12$，确认 softmax 交叉熵在每一个温度下关于 logit 都是 $\tfrac12$-光滑的。当 logit 很小（$c = 0.1$）时，softmax 在六个类别上几乎均匀，曲率徘徊在刚过 $\tfrac16$ 处。在中等尺度，典型曲率达到峰值，中位数接近 $0.3$。然而把 $c$ 推得更大，就会出现分裂：一次典型抽取变得尖锐自信（几乎独热），因此它的中位曲率塌向零——损失在一个自信预测周围几乎完全平坦。与此同时，$10{,}000$ 次抽取上的*最大值*爬向 $\tfrac12$，来自那些罕见抽取：前两个 logit 几乎打平，softmax 把概率在两个类别之间均匀分开。

## 超越凸性（Beyond Convexity）
:label:`subsec_mdl-beyond-convexity`

深度神经网络没有凸的损失地形。在这最后一小节里，我们只用两个标量权重说明原因，识别出在没有凸性时仍保持梯度下降线性收敛速率的较弱条件，并问当存在无穷多个全局极小化点时，优化器如何选出单独一个解。

### 非凸网络（Nonconvex Networks）

考虑 $f(a, b) = (ab - 1)^2$：一个带两个标量权重、在平方损失下依次堆叠的线性模型——可能的最简单“深度”网络。如 :numref:`fig_mdl-opt-factored-model` 所示，它的全局极小化点形成双曲线 $\{ab = 1\}$。我们在 :numref:`subsec_mdl-why-convexity-matters` 里证明过，任何凸函数的极小化点集必须是凸的，然而双曲线显然不是凸的：两个极小化点 $(1, 1)$ 与 $(-1, -1)$ 的中点是原点 $(0, 0)$，那里 $f(0, 0) = 1$ 远高于最小值 $0$。原点是一个驻点，不是极小值——它的海森矩阵 $\nabla^2 f(0, 0)$ 有特征值 $\pm 2$，使它成为一个鞍点。

![两权重模型 $(ab-1)^2$。它的极小化点形成双曲线 $ab=1$，它不是凸的：$(1,1)$ 与 $(-1,-1)$ 的中点是原点，那里 $f=1$，海森矩阵有特征值 $\pm2$。](../img/mdl-opt-factored-model.svg)
:label:`fig_mdl-opt-factored-model`

真实神经网络失去凸性，出于一个密切相关的结构原因。置换任何一层的隐藏单元（hidden unit）——连同它们的传入与传出权重——使网络的输入–输出函数保持不变，因此每一个极小化点都自动带着大量对称副本，散布在参数空间里。一般说来这些副本是不同的，把其中两个平均会改变函数并抬高损失，正如把 $(1, 1)$ 与 $(-1, -1)$ 平均落到了原点处的鞍点。一个包含不同点却不包含它们中点的极小化点集，不可能属于一个凸目标。

即便一个只有两个 ReLU 单元的小网络，也已经展示这种失败。$v_1\,\mathrm{relu}(w_1 x) + v_2\,\mathrm{relu}(w_2 x)$ 里的参数向量 $(w_1, v_1, w_2, v_2) = (1, 1, -1, 1)$ 计算 $|x|$，交换两个单元同样计算 $|x|$。然而把两个参数向量平均，把输入权重抵消为零，并把网络塌成零函数。

### Polyak–Łojasiewicz 条件（The Polyak–Łojasiewicz Condition）
:label:`subsec_mdl-pl-condition`

还记得我们关于强凸性下线性收敛速率的证明是怎样工作的吗？它*只*在第一步用了凸性，用来导出 :eqref:`eq_mdl-opt-pl`；第二步根本没有碰凸性。那条中间不等式有它自己的名字。下确界（infimum）为 $f^\star$ 的函数 $f$ 满足带常数 $\mu > 0$ 的 **Polyak–Łojasiewicz（PL）不等式**，如果对一切 $\mathbf{x}$ 有 $\tfrac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\,(f(\mathbf{x}) - f^\star)$，这一条件由 Polyak 与 Łojasiewicz 在 1963 年独立引入 :cite:`Polyak.1963,Lojasiewicz.1963`。直观上，它说梯度只允许在损失已经接近最优的地方很小。

**命题（PL 下的线性速率）。** *设 $f$ 是 $L$-光滑的、有下界且 $f^\star = \inf f$，并满足带常数 $\mu$ 的 PL 不等式。则带 $\eta = 1/L$ 的梯度下降满足 $f(\mathbf{x}_k) - f^\star \le (1 - \mu/L)^k\,(f(\mathbf{x}_0) - f^\star)$。*

**证明。** 把强凸性证明的后半逐字重复：把下降引理与 PL 不等式合在一起，得到 $f(\mathbf{x}_{k+1}) - f^\star \le (1 - \mu/L)(f(\mathbf{x}_k) - f^\star)$ :cite:`Karimi.Nutini.Schmidt.2016`，迭代 $k$ 次完成证明。$\blacksquare$

使 PL 条件如此吸引人的，是它能容忍多少非凸性。一个 PL 函数可以有多个极小化点、极小化点的平坦流形（manifold），以及负曲率区域。然而有两件事不可商量：每一个驻点都必须是全局极小化点（因为 $\nabla f(\mathbf{x}) = \mathbf{0}$ 迫使 $f(\mathbf{x}) = f^\star$），*并且* $f - f^\star$ 离开极小化点集时必须至少二次增长。四次函数 $x^4$ 表明第二条要求为什么要紧：它只有一个驻点，即它的全局极小值，然而它不满足 PL，因为对任何 $\mu > 0$，$\tfrac12 f'(x)^2 = 8x^6$ 在 $x \to 0$ 时都不能保持在 $\mu x^4$ 之上。那次失败正是梯度下降在 :numref:`subsec_mdl-convergence-rates` 里于 $x^4$ 上爬行的原因。简言之，强凸性蕴含 PL（如我们早先所证明），但逆命题不成立。

非凸 PL 函数的经典例子是 $f(x) = x^2 + 3\sin^2 x$，它的二阶导数 $2 + 6\cos 2x$ 一直跌到 $-4$，并在 $L = 8$ 处达到峰值。让我们在 $[-5, 5]$ 上从数值上估计它的 PL 常数，并从 $x_0 = 4.5$ 出发、用步长 $\eta = \tfrac1{16} = 1/(2L)$ 跑梯度下降。（我们选 $1/(2L)$ 而不是 $1/L$，因为在 $\eta = 1/L$ 时，原点处的局部收缩因子 $1 - f''(0)\,\eta$ 消失，把渐近速率藏起来。）在 $\eta = 1/(2L)$ 时，二次上界保证每步下降 $\tfrac{3}{8L} f'(x_k)^2$，PL 不等式把它变成收缩因子 $1 - \tfrac{3\mu}{4L}$。

```{.python .input #convexity-pl-rate}
f_pl = lambda x: x**2 + 3 * np.sin(x)**2       # nonconvex; f* = 0 at x = 0
df_pl = lambda x: 2 * x + 3 * np.sin(2 * x)
xs = np.linspace(-5, 5, 100001)
xs = xs[np.abs(xs) > 1e-3]                     # avoid 0/0 at the minimizer
mu = (0.5 * df_pl(xs)**2 / f_pl(xs)).min()
print(f'PL constant on [-5, 5]: mu = {mu:.4f}')
print(f"min f'' = {(2 + 6 * np.cos(2 * xs)).min():.2f}  (f is not convex)")
path = [4.5]
for _ in range(80):                            # gradient descent, eta = 1/16
    path.append(path[-1] - df_pl(path[-1]) / 16.0)
path = np.array(path)
ratios = f_pl(path[1:]) / f_pl(path[:-1])      # per-step contraction of f - f*
j = ratios.argmax()
print(f'guaranteed {1 - 3 * mu / 32:.4f}; largest ratio {ratios[j]:.4f}'
      f' from x = {path[j]:.2f}; last ratio {ratios[-1]:.4f}')
```

$[-5, 5]$ 上的 PL 常数是 $\mu \approx 0.1755$，而 $f''$ 的最小值是 $-4$：函数非凸却满足 PL。这个窗口已经足够，因为在它之外，比值 $\tfrac12 f'(x)^2 / f(x)$ 保持远高于这个值，并且当 $|x| \to \infty$ 时趋于 $2$；练习 :exref:`ex_mdl-convexity-show-that-polyak-ojasiewicz` 证明这条界。

有了这个 $\mu$，保证因子大约是每步 $0.98$。测得的最大比大约 $0.978$，来自 $x \approx 2.2$，那里 $\tfrac12 f'(x)^2/f(x)$ 达到它的最小值 $\mu$，因此那里保证几乎是紧的。靠近极小化点时，这个比安定在 $0.25$。那个极限来自局部二次：在 $0$ 附近，$f \approx \tfrac12 f''(0)\,x^2$ 且 $f''(0) = 8$，每一步把 $x$ 乘以 $1 - 8/16 = \tfrac12$，并把关于 $x$ 为二次的间隙乘以 $\tfrac14$。

PL 也可以在空间的一部分上成立。对 $(ab - 1)^2$，梯度满足 $\tfrac12\|\nabla f\|^2 = 2(a^2 + b^2) f$，因此 PL 在区域 $\{a^2 + b^2 \ge r^2\}$ 上以常数 $2r^2$ 成立，而在原点处的鞍点附近没有任何常数。对宽网络的分析在插值解附近建立这样的局部 PL 不等式 :cite:`Liu.Zhu.Belkin.2022`，这给出训练损失的一个速率，而对泛化（generalization）什么也没说。

### 隐式偏置（Implicit Bias）

当一个损失有许多全局极小化点时，无论凸与否，优化器决定它到达哪一个：它有一个**隐式偏置**（implicit bias）。对深度学习来说，这不是一件奇事。权重多于训练样本的网络可以用许多方式拟合它的数据，全部有相同的训练损失，而在别处有不同的预测，因此在它们之中的选择决定模型如何泛化。最简单的情形是欠定最小二乘（underdetermined least squares），样本少于权重，并且 $\mathbf{X}$ 满行秩（full row rank）。每一个梯度 $\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ 都落在 $\mathbf{X}$ 的行空间（row space）里，因此从 $\mathbf{w}_0 = \mathbf{0}$ 出发的迭代点从不离开它。于是极限是行空间里的那个插值，也就是伪逆（pseudoinverse）所计算的*最小范数*插值（练习 :exref:`ex_mdl-svd-low-rank-ridgeless-gradient-descent`，见 :numref:`sec_mdl-svd-low-rank`）。对可分数据上的逻辑回归，损失根本没有极小化点，然而迭代点的方向收敛到最大间隔分离器（maximum-margin separator），也就是硬间隔支持向量机（hard-margin support vector machine, SVM）的解 :cite:`Soudry.Hoffer.Nacson.ea.2018`（练习 :exref:`ex_mdl-convexity-max-margin-bias`）。选出哪一个极小化点，取决于模型、损失、起点与更新法则。例如，一个固定的对角预条件子（diagonal preconditioner） $\mathbf{D}$ 导向极小化 $\mathbf{w}^\top\mathbf{D}^{-1}\mathbf{w}$ 而不是 $\|\mathbf{w}\|^2$ 的那个插值（练习 :exref:`ex_mdl-convexity-implicit-bias-verified`），因此 Adam（:numref:`sec_adam`）的逐坐标步不必选出梯度下降所选的解。

本节的每一个结果都假定精确梯度，以及可以在整个 $\mathbb{R}^d$ 上自由变动的权重。训练使用只在平均意义上正确的小批量（minibatch）梯度（:numref:`sec_mdl-stochastic-gradient-methods`），而被限制在一个球、一个单纯形或一个半空间里的权重向量，需要 :numref:`sec_mdl-constrained-optimization-duality` 的投影（projection）与乘子（multiplier）。

## 小结

凸函数落在它的弦下方。对可微函数，这等价于落在每一条切线上方；对二次可微函数，等价于海森矩阵半正定；在拐角处，次梯度取代梯度。因为单独一个梯度处处界定函数，驻点是全局极小化点，而下降引理变成梯度下降的全局速率：对光滑凸 $f$ 是 $L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2/(2k)$，有强凸性时每步因子 $1 - \mu/L$，因此大约 $\kappa\log(1/\epsilon)$ 步。Jensen 不等式是期望的弦不等式，并给出 $D_{\textrm{KL}} \ge 0$。四条闭包法则认证合页、$\ell_1$ 与逻辑损失；对数和指数，以及随之而来的 softmax 交叉熵，是凸的，因为它的海森矩阵是一个协方差。网络损失一般是非凸的。在 PL 不等式成立的地方，线性速率在没有凸性时仍然存活，而在许多极小化点之中，优化器的动力学挑出一个。

## 练习

1. **范数与最大值的次微分。** 由定义 :eqref:`eq_mdl-opt-subgradient` 计算每一个次微分。
    1. 对每一个 $\mathbf{x} \in \mathbb{R}^d$ 计算 $\partial \|\mathbf{x}\|_2$，包括 $\mathbf{x} = \mathbf{0}$。
    1. 设 $f(\mathbf{x}) = \max_i x_i$，并设 $\mathcal{A}(\mathbf{x}) = \{i : x_i = f(\mathbf{x})\}$ 是它的活跃坐标集。证明 $\partial f(\mathbf{x})$ 是 $\{\mathbf{e}_i : i \in \mathcal{A}(\mathbf{x})\}$ 的凸包。穿过最大池化（max pooling）的反向传播把传入梯度传给单独一个最大输入，因此它使用这个凸包的一个顶点 $\mathbf{e}_i$。假定两个或更多输入打平。证明沿 $-\mathbf{e}_i$ 的一小步并不降低 $f$。对哪些 $\mathbf{g} \in \partial f(\mathbf{x})$，$-\mathbf{g}$ 是一个下降方向，其中哪一个使 $f$ 沿 $-\mathbf{g}/\|\mathbf{g}\|$ 的方向导数最负？
    1. 用 (a) 与最优性准则 $\mathbf{0} \in \partial(\cdot)$，在 $\mathbf{w} \in \mathbb{R}^d$ 上极小化 $\lambda\|\mathbf{w}\|_2 + \tfrac12\|\mathbf{w} - \mathbf{z}\|^2$，这给出 $\lambda\|\cdot\|_2$ 的近端算子（proximal operator）。把解的零模式与逐坐标软阈值（soft-thresholding） $w_i = \mathrm{sign}(z_i)\max(|z_i| - \lambda, 0)$ 的零模式比较。当 $\mathbf{w}$ 收集一个隐藏单元的传出权重时，这个惩罚做什么？
   :exlabel:`ex_mdl-convexity-compute-full-subdifferential-f`

1. **凸组合与 Jensen 不等式。** 用 $\sum_{i=1}^N \theta_i \mathbf{x}_i$ 且 $\theta_i \ge 0$、$\sum_i \theta_i = 1$ 表示 $N$ 个点的一个凸组合（convex combination）。
    1. 对 $N$ 归纳证明：凸集 $C$ 包含 $C$ 中点的每一个凸组合。这就是补全 :numref:`subsec_mdl-convex-sets` 里凸包描述的那条包含。
    1. 把 (a) 用到凸函数 $f$ 的上境图上，导出 Jensen 不等式的有限形式 :eqref:`eq_mdl-opt-jensen-finite`。
    1. 设 $f$ 二次可微，并且在一个包含随机变量 $Z$ 取值的区间上 $\alpha \le f'' \le \beta$，$Z$ 的均值为 $m$、方差为 $s^2$。证明 Jensen 间隙 $\mathbb{E}[f(Z)] - f(m)$ 落在 $\alpha s^2/2$ 与 $\beta s^2/2$ 之间。在正文的两点例子 $Z \in \{0, 2\}$、$f(x) = x^2$ 上核对这两条界，那里 $\alpha = \beta = 2$。然后把结果用到 $f = -\log$，对取值于 $[a, b] \subset (0, \infty)$ 的 $Z$ 界定 $\log \mathbb{E}[Z] - \mathbb{E}[\log Z]$。
   :exlabel:`ex_mdl-convexity-prove-jensen-s-finite`

1. **极小化点的存在性。** 设 $\ell(\mathbf{w}) = \sum_i \log\bigl(1 + e^{-y_i \mathbf{w}^\top \mathbf{x}_i}\bigr)$ 是标签 $y_i \in \{\pm 1\}$ 的逻辑损失，并设 $\mathbf{X}$ 是以 $\mathbf{x}_i^\top$ 为行的矩阵。:numref:`subsec_mdl-why-convexity-matters` 的唯一性命题说：严格凸函数至多有一个极小化点，而在有非空内部的非空闭凸集上连续且强凸的函数恰好有一个。
    1. 假定某个 $\mathbf{w}$ 对每一个 $i$ 都满足 $y_i \mathbf{w}^\top \mathbf{x}_i > 0$，也就是说，数据被一张过原点的超平面线性可分。证明 $\inf_{\mathbf{w}} \ell(\mathbf{w}) = 0$，并且 $\ell$ 没有极小化点。
    1. 证明每当 $\mathbf{X}$ 满列秩（full column rank）时，$\ell$ 是严格凸的。为什么这并不与 (a) 矛盾？
    1. 证明对每一个 $\lambda > 0$ 与每一个数据集（dataset），$\ell(\mathbf{w}) + \tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 恰好有一个极小化点。惩罚提供了唯一性命题的哪一条假设？
   :exlabel:`ex_mdl-convexity-minimizer-existence`

1. **超越凸性的 PL 条件。** 研究 $f(x) = x^2 + 3\sin^2 x$ 的那个单元，在窗口 $[-5, 5]$ 上度量它的 PL 常数 $\mu \approx 0.1755$。
    1. 对 $|x| \ge 5$，从下方界定 $|f'(x)|$，从上方界定 $f(x)$。得出 PL 不等式 :eqref:`eq_mdl-opt-pl` 在整个 $\mathbb{R}$ 上以窗口上测得的常数成立。
    1. 设 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 且 $n < d$，并满行秩，并设 $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$。证明 $f$ 不是强凸的，并且有无穷多个极小化点，但满足带 $\mu = \lambda_{\min}(\mathbf{X}\mathbf{X}^\top)$ 的 PL 不等式，即 $\mathbf{X}\mathbf{X}^\top$ 的最小特征值。带 $\eta = 1/L$ 的梯度下降于是达到哪一条线性速率，$L$ 与 $\mathbf{X}\mathbf{X}^\top$ 如何相关？
   :exlabel:`ex_mdl-convexity-show-that-polyak-ojasiewicz`

1. [code] **距离的收缩。** ● 速率 :eqref:`eq_mdl-opt-rate-strong` 保证 $f - f^\star$ 的每步因子 $1 - \mu/L$，但速率核对单元测得 $(1 - \mu/L)^2$。设 $f$ 二次连续可微，满足 $\mu \mathbf{I} \preceq \nabla^2 f \preceq L \mathbf{I}$，并设 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$。用到 :numref:`sec_mdl-gradient-based-optimization` 的两条事实：二次上界 $f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \tfrac{L}{2}\|\mathbf{y} - \mathbf{x}\|^2$，以及步长 $\eta^\star = 2/(\mu + L)$，即二次函数上最好的固定步长。
    1. 写出 $\nabla f(\mathbf{x}_k) = \bar{\mathbf{H}}_k (\mathbf{x}_k - \mathbf{x}^\star)$，其中 $\bar{\mathbf{H}}_k = \int_0^1 \nabla^2 f\bigl(\mathbf{x}^\star + s(\mathbf{x}_k - \mathbf{x}^\star)\bigr)\,ds$。证明

       $$\|\mathbf{x}_{k+1} - \mathbf{x}^\star\| \le \max\bigl(|1 - \eta\mu|,\, |1 - \eta L|\bigr)\, \|\mathbf{x}_k - \mathbf{x}^\star\|.$$

    1. 令 $\eta = 1/L$ 与 $\kappa = L/\mu$。把 (a) 与下界 :eqref:`eq_mdl-opt-strong-convexity` 以及二次上界合在一起，两者都在 $\mathbf{x}^\star$ 处取，证明 $f(\mathbf{x}_k) - f^\star \le \kappa\,(1 - \mu/L)^{2k}\,(f(\mathbf{x}_0) - f^\star)$。从哪个 $k$ 起，这条界比 :eqref:`eq_mdl-opt-rate-strong` 更强？
    1. 在速率核对单元的 $\kappa = 10$ 设计上，于 $\eta^\star = 2/11$ 处预测 $f - f^\star$ 的每步收缩。（提示：两个特征分量都被乘以绝对值 $9/11$ 的数。）通过改那个单元里的步长来核验预测，并解释为什么与 $\eta = 1/L$ 时不同，第一个比不再特殊。
   :exlabel:`ex_mdl-convexity-distance-contraction`

1. **磨平最大值。** ● 仿射函数的最大值，也就是合页型与最坏情形目标的形状，在它的两块打平的地方有一个折点。对温度 $\tau > 0$，令 $\mathrm{lse}_\tau(\mathbf{z}) = \tau\, \mathrm{lse}(\mathbf{z}/\tau)$，其中 $\mathbf{z} \in \mathbb{R}^m$。这一磨平技术归功于 :citet:`Nesterov.2005`。
    1. 证明 $\max_j z_j \le \mathrm{lse}(\mathbf{z}) \le \max_j z_j + \log m$，并得出 $\max_j z_j \le \mathrm{lse}_\tau(\mathbf{z}) \le \max_j z_j + \tau\log m$。
    1. 用 :eqref:`eq_mdl-opt-lse-hessian` 证明 $\nabla^2 \mathrm{lse}_\tau(\mathbf{z})$ 的最大特征值至多为 $1/(2\tau)$，办法是对一个选得好的常数 $c$，用 $\mathbb{E}[(v_Y - c)^2]$ 界定 $\textrm{Var}(v_Y)$。这条界是否达到？
    1. 设 $F(\mathbf{w}) = \max_j (\mathbf{A}\mathbf{w} + \mathbf{r})_j$ 与 $F_\tau(\mathbf{w}) = \mathrm{lse}_\tau(\mathbf{A}\mathbf{w} + \mathbf{r})$，并假定 $F_\tau$ 有一个离 $\mathbf{w}_0$ 距离在 $R$ 以内的极小化点。用 (b) 证明 $F_\tau$ 对 $L = \|\mathbf{A}\|_2^2/(2\tau)$ 是 $L$-光滑的，并且在 $F_\tau$ 上带 $\eta = 1/L$ 的 $k$ 步梯度下降给出

       $$F(\mathbf{w}_k) - \min F \le \tau \log m + \frac{\|\mathbf{A}\|_2^2 R^2}{4\tau k}.$$

       选取 $\tau$ 使这条界最小，并给出保证精度 $\epsilon$ 的步数。当一个误差为 $O(LR^2/k^2)$ 的加速方法（accelerated method）取代梯度下降时，这个计数如何改变？
   :exlabel:`ex_mdl-convexity-smoothing-maximum`

1. [code] **隐式偏置与优化器。** ● :numref:`sec_mdl-svd-low-rank` 的练习 :exref:`ex_mdl-svd-low-rank-ridgeless-gradient-descent` 在纸上表明：对 $\mathbf{X} \in \mathbb{R}^{n \times d}$ 且 $n < d$、满行秩，在 $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 上从 $\mathbf{w}_0 = \mathbf{0}$ 出发的梯度下降停留在 $\mathbf{X}$ 的行空间里，并收敛到最小范数插值 $\mathbf{X}^+\mathbf{y}$。这里起点仍停在 $\mathbf{w}_0 = \mathbf{0}$，而算法改变。取一个随机的 $4 \times 10$ 系统，并把每一种方法的极限及其范数与 `np.linalg.pinv(X) @ y` 比较。
    1. 用 $\eta = 1/\lambda_{\max}(\mathbf{X}^\top \mathbf{X})$ 跑梯度下降，并跟踪 $\mathbf{w}_k$ 正交于行空间的分量的范数，用投影子 $\mathbf{I} - \mathbf{X}^+\mathbf{X}$ 计算。
    1. 重球动量（heavy-ball momentum）更新 $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\nabla f(\mathbf{w}_k) + \beta(\mathbf{w}_k - \mathbf{w}_{k-1})$。证明它的迭代点停留在行空间里，并预测它们的极限。用 (a) 的步长与 $\beta = 0.9$ 核验预测。
    1. 把更新换成对角预条件步 $\mathbf{w}_{k+1} = \mathbf{w}_k - \eta\, \mathbf{D} \mathbf{X}^\top (\mathbf{X}\mathbf{w}_k - \mathbf{y})$，其中 $\mathbf{D}$ 是一个固定的对角矩阵，分量从 $[0.1, 10]$ 均匀抽出，并且 $\eta = 1/\lambda_{\max}(\mathbf{D}^{1/2} \mathbf{X}^\top \mathbf{X} \mathbf{D}^{1/2})$。用代换 $\mathbf{u} = \mathbf{D}^{-1/2}\mathbf{w}$ 找出闭式极限，并从数值上核验它。极限是否仍是最小范数插值？这对 Adam（:numref:`sec_adam`）这类自适应方法的隐式偏置暗示什么，它们的逐坐标步长表现得像 $\mathbf{D}$？
    1. 跑精确的循环坐标下降（cyclic coordinate descent） $1000$ 遍，其中 $\mathbf{A} = \mathbf{X}^\top \mathbf{X}$、$\mathbf{b} = \mathbf{X}^\top \mathbf{y}$，更新为对 $j = 1, \ldots, d$ 依次 $w_j \leftarrow (b_j - \sum_{i \ne j} A_{ji} w_i)/A_{jj}$。检查极限插值数据。它是否是最小范数插值，行空间论证的哪一步失败了？用均匀随机抽出的坐标把运行重复三次。极限是否依赖于抽取？
   :exlabel:`ex_mdl-convexity-implicit-bias-verified`

1. [extended] **梯度下降的最大间隔偏置。** ●● 在一张过原点的超平面能够分开的数据上，逻辑损失没有极小化点（练习 :exref:`ex_mdl-convexity-minimizer-existence` 的 (a) 部分）。:citet:`Soudry.Hoffer.Nacson.ea.2018` 证明，其上的梯度下降仍然沿一个确定的方向发散：迭代点满足 $\mathbf{w}_k = \hat{\mathbf{w}} \log k + \boldsymbol{\rho}_k$，其中对几乎每一个数据集 $\boldsymbol{\rho}_k$ 有界，而

   $$\hat{\mathbf{w}} = \mathop{\mathrm{argmin}}_{\mathbf{w}} \|\mathbf{w}\| \quad \textrm{subject to} \quad y_i \mathbf{w}^\top \mathbf{x}_i \ge 1 \textrm{ for all } i$$

   是硬间隔 SVM 解，间隔为 $\gamma = 1/\|\hat{\mathbf{w}}\|$。向量 $\hat{\mathbf{w}}$ 由 $\hat{\mathbf{w}} = \sum_i \alpha_i y_i \mathbf{x}_i$ 且 $\alpha_i \ge 0$ 刻画，其中除非 $y_i \hat{\mathbf{w}}^\top \mathbf{x}_i = 1$，否则 $\alpha_i = 0$；取等号的那些点是支持向量（support vector）。
    1. 启发式地导出方向。把逻辑损失换成它在间隔 $q = y_i \mathbf{w}^\top \mathbf{x}_i$ 上的尾 $e^{-q}$，并假定 $\mathbf{w}_k = g(k)\,\mathbf{u} + O(1)$，其中 $\|\mathbf{u}\| = 1$ 且 $g(k) \to \infty$。证明负梯度渐近地是间隔 $y_i \mathbf{u}^\top \mathbf{x}_i$ 最小的那些点 $y_i\mathbf{x}_i$ 的一个非负组合。得出 $\mathbf{u}$ 与 $\hat{\mathbf{w}}$ 成比例。
    1. 导出增长速率。在梯度流（gradient flow） $\dot{\mathbf{w}} = -\nabla \ell(\mathbf{w})$ 里只保留支持向量，证明对某个常数 $c > 0$ 有 $\dot g \approx c\, e^{-\gamma g}$，并得出 $\|\mathbf{w}(t)\| \approx \|\hat{\mathbf{w}}\| \log t$。
    1. 取支持向量 $\mathbf{x}_1 = (0.5, 1.5)$ 与 $\mathbf{x}_2 = (1.5, 0.5)$，标签为 $+1$，它们的负向量标签为 $-1$，以及 $12$ 个随机点，每类 $6$ 个，满足对 $\hat{\mathbf{w}} = (\tfrac12, \tfrac12)$ 有 $y_i \hat{\mathbf{w}}^\top \mathbf{x}_i > 1$。设 $\mathbf{X}$ 是以 $\mathbf{x}_i^\top$ 为行的 $16 \times 2$ 矩阵。从 $\mathbf{w}_0 = \mathbf{0}$ 出发，在求和的逻辑损失上用 $\eta = 1/\|\mathbf{X}\|_2^2$ 跑梯度下降 $10^6$ 步，这在向量化的 NumPy 里只需几秒。在对数轴上对 $k$ 画出范数 $\|\mathbf{w}_k\|$、训练损失、$\mathbf{w}_k$ 与 $\hat{\mathbf{w}}$ 之间的夹角，以及间隔间隙 $\gamma - \min_i y_i \mathbf{w}_k^\top \mathbf{x}_i / \|\mathbf{w}_k\|$。把 $\|\mathbf{w}_k\|$ 对 $\log k$ 的斜率与 (b) 比较。
    1. 训练误差在最初几步之内就达到零。在 $k = 10^3$ 与 $k = 10^6$ 之间，间隔间隙与训练损失各改变了多少倍？这一比较对一旦训练误差达到零就停止训练意味着什么？
   :exlabel:`ex_mdl-convexity-max-margin-bias`

1. **对数配分函数的凸性。** 这一练习把对数和指数命题推广到 :numref:`sec_mdl-exponential-family` 所建立的对数配分函数（log-partition function）。对有限集 $\mathcal{X}$、权重 $h(x) > 0$、统计量 $\mathbf{T}(x) \in \mathbb{R}^p$，以及自然参数（natural parameter） $\boldsymbol{\eta} \in \mathbb{R}^p$（这里不是步长），令 $A(\boldsymbol{\eta}) = \log\sum_{x \in \mathcal{X}} h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x))$ 与 $p_{\boldsymbol{\eta}}(x) = h(x)\exp(\boldsymbol{\eta}^\top\mathbf{T}(x) - A(\boldsymbol{\eta}))$。
    1. 证明 $\nabla A(\boldsymbol{\eta}) = \mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}]$ 与 $\nabla^2 A(\boldsymbol{\eta}) = \textrm{Cov}_{\boldsymbol{\eta}}[\mathbf{T}]$，期望与协方差取在 $p_{\boldsymbol{\eta}}$ 下。
    1. 得出 $A$ 是凸的，并且它是严格凸的，当且仅当没有任何非零 $\mathbf{v}$ 使 $\mathbf{v}^\top\mathbf{T}(x)$ 在 $\mathcal{X}$ 上为常数。
    1. 用 $\mathcal{X} = \{1, \ldots, d\}$、$\mathbf{T}(x) = \mathbf{e}_x$ 与 $h \equiv 1$ 恢复 :eqref:`eq_mdl-opt-lse-hessian`，并指出 $A$ 平坦的那个方向。
    1. 对观测 $x_1, \ldots, x_n$ 及其平均统计量 $\bar{\mathbf{T}} = \tfrac1n\sum_i \mathbf{T}(x_i)$，证明平均负对数似然（negative log-likelihood） $A(\boldsymbol{\eta}) - \boldsymbol{\eta}^\top\bar{\mathbf{T}} - \tfrac1n\sum_i \log h(x_i)$ 关于 $\boldsymbol{\eta}$ 是凸的，并且一个极小化点满足 $\mathbb{E}_{\boldsymbol{\eta}}[\mathbf{T}] = \bar{\mathbf{T}}$（矩匹配（moment matching））。对 (c) 的 softmax 情形，当某一类从未被观测到时，为什么不存在极小化点？
   :exlabel:`ex_mdl-convexity-log-partition`

[讨论](https://d2l.discourse.group/t/36830)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35.3]{.kicker}

凸性（Convexity）<br>**凸集 · 弦、切线与海森矩阵 · 次梯度 · Jensen 不等式 · 收敛速率 · PL 条件**
:::
:::

::: {.slide title="驻点何时是全局最优的？（When Is a Stationary Point Globally Optimal?）"}
[动机]{.kicker}

带 $\eta = 1/L$ 的梯度下降可靠地到达 $\nabla f(\mathbf{x}) \approx \mathbf{0}$ 的点，而牛顿法到达得更快。然而单凭局部驻定性，无法告诉我们别处是否存在一个深得多的山谷：

::: {.cols}
::: {.col}
- **实验（$[-1.5, 1.5]$ 上 $500$ 个随机起点）：** 在两个一维函数上跑完全相同的梯度下降（$600$ 步，$\eta = 0.05$）：
  - **二次碗** $f(x) = (x - \tfrac12)^2$：每一次运行都收敛到唯一的全局极小值 $x^\star = 0.5$。
  - **倾斜双井** $\phi(x) = (x^2 - 1)^2 + \tfrac12 x$：大约 $46\%$ 的运行被困在 $x \approx 0.93$（$\phi \approx 0.48$），几乎比 $x \approx -1.06$（$\phi \approx -0.52$）处的全局极小值差整整一个单位。
:::

::: {.col}
- **几何上的分水岭：** 碗上任意两点之间画出的每一条弦都落在它的图像之上，而跨过双井中央隆起的弦切到曲线下方。
- **凸性买到什么：** 在凸函数上，每一张切超平面都全局地从下方估计目标——把 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$ 变成全局最优性的一条铁证。
:::
:::
:::

::: {.slide title="凸集：线段停留在集合内部（Convex Sets: Segments Stay Inside the Set）"}
[凸集]{.kicker}

::: {.cols .vc}
::: {.col}
集合 $C \subseteq \mathbb{R}^d$ 是**凸**的，如果连接任意两点 $\mathbf{x}, \mathbf{y} \in C$ 的线段对一切 $\theta \in [0, 1]$ 都完全停留在 $C$ 内部：

$$\theta\mathbf{x} + (1 - \theta)\mathbf{y} \in C$$

- **非凸反例：** 圆环 $\{1 \le \|\mathbf{x}\|_2 \le 2\}$ 包含 $(\pm\tfrac32, 0)$，但它们的中点 $\mathbf{0}$ 落在中央空洞里。
- **三族核心集合：**
  1. **超平面与半空间：** $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} = b\}$ 与 $\{\mathbf{x} : \mathbf{a}^\top\mathbf{x} \le b\}$（由线性）。
  2. **范数球：** 对任何范数，$\{\mathbf{x} : \|\mathbf{x}\| \le r\}$（由三角不等式与齐次性）。
  3. **概率单纯形：** $\Delta = \{\mathbf{p} \succeq \mathbf{0} : \mathbf{1}^\top\mathbf{p} = 1\}$。
:::

::: {.col .fig}
@fig:mdl-opt-convex-vs-nonconvex-set
:::
:::
:::

::: {.slide title="交与凸包造出新集合（Intersections and Convex Hulls Build New Sets）"}
[凸集]{.kicker}

::: {.cols .vc}
::: {.col}
- **任意交保持凸性：** 若每一个 $C_i$ 都是凸的，则 $\bigcap_{i \in \mathcal{I}} C_i$ 是凸的（例如单纯形 $\Delta$ 与半正定锥 $\mathbb{S}_+^d$）。
- **凸包（从里向外）：** 包含 $S$ 的最小凸集是全部凸组合所成的集合：
  $$\mathrm{conv}(S) = \left\{\sum_{i=1}^m \theta_i \mathbf{x}_i : \mathbf{x}_i \in S,\; \theta_i \ge 0,\; \sum_{i=1}^m \theta_i = 1\right\}$$
:::

::: {.col .fig}
@fig:ch35-opt-intersection-hull
:::
:::
:::

::: {.slide title="零阶检验：弦落在图像上方（The Zero-Order Test: Chords Lie Above the Graph）"}
[凸函数]{.kicker}

::: {.cols .vc}
::: {.col}
凸集 $C$ 上的函数 $f : C \to \mathbb{R}$ 是**凸**的，如果每一条弦都落在它的图像上或图像之上（$\theta \in [0, 1]$）：

$$f\big(\theta\mathbf{x} + (1 - \theta)\mathbf{y}\big) \le \theta\,f(\mathbf{x}) + (1 - \theta)\,f(\mathbf{y})$$

- **上境图：** $f$ 是凸的，当且仅当 $\mathrm{epi}(f) = \{(\mathbf{x}, t) : t \ge f(\mathbf{x})\}$ 是一个凸集。
- **下水平集：** 凸函数的每一个下水平集 $\{\mathbf{x} : f(\mathbf{x}) \le c\}$ 都是凸的（尽管对 $\sqrt{|x|}$ 逆命题失败）。
:::

::: {.col .fig}
@fig:ch35-opt-epigraph-sublevel
:::
:::
:::

::: {.slide title="凸函数的每一个局部极小值都是全局的（Every Local Minimum of a Convex Function Is Global）"}
[全局最优性]{.kicker}

::: {.cols .vc}
::: {.col}
零阶弦不等式立刻排除虚假的局部极小值：

- **定理：** 若 $f$ 在凸集 $C$ 上是凸的，则 $f$ 在 $C$ 上的每一个局部极小化点 $\mathbf{x}^\star$ 都是全局极小化点。
- **三行证明：** 对任何 $\mathbf{y} \in C$ 与小的 $\theta > 0$，点 $\mathbf{z}_\theta = (1 - \theta)\mathbf{x}^\star + \theta\mathbf{y}$ 落在 $\mathbf{x}^\star$ 为极小的局部邻域内部：
  $$f(\mathbf{x}^\star) \le f(\mathbf{z}_\theta) \le (1 - \theta)f(\mathbf{x}^\star) + \theta f(\mathbf{y})$$
- 减去 $(1-\theta)f(\mathbf{x}^\star)$ 并除以 $\theta > 0$，对一切 $\mathbf{y} \in C$ 给出 $f(\mathbf{x}^\star) \le f(\mathbf{y})$。
:::

::: {.col .fig}
@fig:mdl-opt-local-equals-global
:::
:::
:::

::: {.slide title="倾斜双井上相互竞争的吸引盆（Competing Basins on the Tilted Double Well）"}
[全局最优性]{.kicker}

从 $[-1.5, 1.5]$ 上 $500$ 个均匀随机初始化出发，跑 $600$ 步梯度下降（$\eta = 0.05$），对照 $(x - \tfrac12)^2$ 的单独一个吸引盆与 $\phi(x) = (x^2 - 1)^2 + \tfrac12 x$ 的两个吸引盆：

@!convexity-basins

- 分开 $\phi$ 两个吸引盆的局部极大值，是 $\phi'(x) = 4x^3 - 4x + \tfrac12 = 0$ 的中间根，在 $x_{\max} \approx 0.127$，因此起点中有比例 $(1.5 - 0.127)/3 \approx 45.8\%$ 落在次优的右井里。
:::

::: {.slide title="一阶检验：切线从下方估计 f（The First-Order Test: Tangents Under-Estimate f）"}
[凸函数]{.kicker}

::: {.cols .vc}
::: {.col}
当 $f$ 在凸集 $C$ 上可微时，凸性等价于要求任何一点 $\mathbf{x} \in C$ 处的切超平面，对一切 $\mathbf{y} \in C$ 都是 $f$ 的一个**全局下估计**：

$$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x})$$

- **为什么这驱动优化证明：** 在 $\mathbf{x}$ 处求值的*单独一个*梯度，在整个定义域上从下方界定 $f(\mathbf{y})$。
- **立刻得到的最优性证书：** 若 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$，则对每一个 $\mathbf{y} \in C$ 有 $f(\mathbf{y}) \ge f(\mathbf{x}^\star) + \mathbf{0}^\top(\mathbf{y} - \mathbf{x}^\star) = f(\mathbf{x}^\star)$。
:::

::: {.col .fig}
@fig:mdl-opt-chord-above-graph
:::
:::
:::

::: {.slide title="二阶检验：半正定海森矩阵（The Second-Order Test: Positive Semidefinite Hessian）"}
[凸函数]{.kicker}

当 $f$ 在一个*开*凸集 $C$ 上二次可微时，$f$ 是凸的，当且仅当它的海森矩阵处处半正定：

$$\nabla^2 f(\mathbf{x}) \succeq \mathbf{0} \iff \mathbf{v}^\top \nabla^2 f(\mathbf{x})\,\mathbf{v} \ge 0 \qquad \forall\,\mathbf{x} \in C,\; \mathbf{v} \in \mathbb{R}^d$$

- **几何解释：** 每一条一维切片 $g(t) = f(\mathbf{x} + t\mathbf{v})$ 都有非负的二阶导数 $g''(0) = \mathbf{v}^\top \nabla^2 f(\mathbf{x})\mathbf{v} \ge 0$，因此曲面沿每一个方向都向上弯曲。
- **一行认证的主力例子：**
  - *二次函数：* $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x} + \mathbf{b}^\top\mathbf{x}$ 有 $\nabla^2 f(\mathbf{x}) = \mathbf{A}$，因此它是凸的 $\iff \mathbf{A} \succeq \mathbf{0}$。
  - *线性最小二乘：* $f(\mathbf{w}) = \tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 有 $\nabla^2 f(\mathbf{w}) = \mathbf{X}^\top\mathbf{X}$，并且对一切 $\mathbf{v}$ 有 $\mathbf{v}^\top\mathbf{X}^\top\mathbf{X}\mathbf{v} = \|\mathbf{X}\mathbf{v}\|^2 \ge 0$。
  - *标量原子：* $e^x$（$f'' = e^x > 0$）、$x > 0$ 上的 $-\log x$（$f'' = 1/x^2 > 0$），以及 $x > 0$ 上的 $x\log x$（$f'' = 1/x > 0$）。
:::

::: {.slide title="三项刻画如何互相证明（How the Three Characterizations Prove Each Other）"}
[等价性证明]{.kicker}

::: {.cols .vc}
::: {.col}
三项检验定义完全相同的一类光滑函数：

- **零阶 $\Rightarrow$ 一阶：** 把 $\mathbf{x} + \theta(\mathbf{y} - \mathbf{x})$ 处的弦不等式除以 $\theta$，并令 $\theta \downarrow 0$。
- **一阶 $\Rightarrow$ 零阶：** 在 $\mathbf{z} = \theta\mathbf{x} + (1-\theta)\mathbf{y}$ 处把切线下界朝向 $\mathbf{x}$ 与 $\mathbf{y}$ 各用一次，再取它们的加权和。
- **一阶 $\iff$ 二阶：** 由沿 $\mathbf{x} + t(\mathbf{y}-\mathbf{x})$ 的一维泰勒展开，切线上方的缺口是 $\tfrac12(\mathbf{y}-\mathbf{x})^\top\nabla^2 f(\mathbf{z}_\tau)(\mathbf{y}-\mathbf{x}) \ge 0$。
:::

::: {.col .fig .big}
@fig:ch35-opt-three-tests-triangle
:::
:::
:::

::: {.slide title="在代码里检验弦、切线与海森矩阵（Testing Chords, Tangents, and Hessians in Code）"}
[经验核验]{.kicker}

在 $[-1.5, 1.5]^d$ 上抽取 $1{,}000$ 对随机点，对最小二乘 $\tfrac12\|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 与双井 $\phi(x)$ 检验全部三项条件：

@!convexity-three-lenses

::: {.d2l-note}
**数值检验的不对称：** 单独一个正的弦缺口或切线缺口，就是反驳双井凸性的完整反例（$\phi''(0) = -4 < 0$），而证明最小二乘的凸性需要解析证明 $\mathbf{X}^\top\mathbf{X} \succeq \mathbf{0}$。
:::
:::

::: {.slide title="严格凸性对强凸性与二次下界（Strict vs. Strong Convexity and the Quadratic Floor）"}
[强凸性]{.kicker}

普通凸性乃至严格凸性都允许任意平坦的区域，梯度下降在那里爬行（例如 $f(x) = x^4$ 在 $x = 0$ 附近，那里 $f''(0) = 0$）。**$\mu$-强凸性**（$\mu > 0$）要求 $f(\mathbf{x}) - \tfrac{\mu}{2}\|\mathbf{x}\|^2$ 是凸的：

$$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y} - \mathbf{x}) + \frac{\mu}{2}\|\mathbf{y} - \mathbf{x}\|^2 \qquad \forall\,\mathbf{x}, \mathbf{y}$$

- **矩阵刻画：** 对二次可微的 $f$，$\mu$-强凸性成立，当且仅当处处 $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$（每一个海森特征值至少为 $\mu$）。
- **存在性与唯一性：** 闭凸集上每一个连续的 $\mu$-强凸函数都有有界的下水平集，因此拥有一个*唯一*的全局极小化点 $\mathbf{x}^\star$。
- **为什么权重衰减帮助优化：** 把 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ 加到任何凸损失上，立刻使目标成为 $\lambda$-强凸的。
:::

::: {.slide title="曲率夹层与条件数（The Curvature Sandwich and Condition Number）"}
[强凸性]{.kicker}

::: {.cols .vc}
::: {.col}
把 $\mu$-强凸性与 $L$-光滑性（$\mu\mathbf{I} \preceq \nabla^2 f(\mathbf{x}) \preceq L\mathbf{I}$）合在一起，在每一点 $\mathbf{x}$ 处把 $f(\mathbf{y})$ 夹在两条相切抛物线之间：

- **二次下界（$\mu$）：**
  $$f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|^2$$
- **二次上界（$L$）：**
  $$f(\mathbf{y}) \le f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{L}{2}\|\mathbf{y}-\mathbf{x}\|^2$$
- **一般条件数：** $\kappa = L/\mu \ge 1$（对右侧的 $\tfrac12 x^2 + 3\log\cosh x$，$\mu = 1, L = 4 \implies \kappa = 4$）。
:::

::: {.col .fig}
![](../img/mdl-opt-convexity-hierarchy.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="次梯度：拐角处的支撑超平面（Subgradients: Supporting Hyperplanes at Corners）"}
[非光滑凸性]{.kicker}

::: {.cols .vc}
::: {.col}
像 $\|\mathbf{x}\|_1$ 与合页损失 $\max(0, 1 - z)$ 这样的非光滑凸损失有折点，那里不存在梯度。向量 $\mathbf{g} \in \mathbb{R}^d$ 是 $f$ 在 $\mathbf{x}$ 处的一个**次梯度**，如果它对一切 $\mathbf{y}$ 定义一张全局支撑超平面：

$$f(\mathbf{y}) \ge f(\mathbf{x}) + \mathbf{g}^\top(\mathbf{y} - \mathbf{x})$$

- **次微分 $\partial f(\mathbf{x})$：** $\mathbf{x}$ 处全部次梯度所成的集合（例如 $\partial|x|(0) = [-1, 1]$）。
- **普遍最优性法则：** $\mathbf{x}^\star$ 是 $f$ 的全局极小化点，当且仅当 $\mathbf{0} \in \partial f(\mathbf{x}^\star)$。
:::

::: {.col .fig}
@fig:mdl-opt-subgradient-fan
:::
:::
:::

::: {.slide title="Jensen 不等式：凸函数的期望（Jensen's Inequality: Expectations of Convex Functions）"}
[凸性的推论]{.kicker}

::: {.cols .vc}
::: {.col}
对任何凸的 $f : C \to \mathbb{R}$ 以及均值 $\mathbf{m} = \mathbb{E}[\mathbf{Z}]$ 的随机向量 $\mathbf{Z} \in C$：

$$f\big(\mathbb{E}[\mathbf{Z}]\big) \le \mathbb{E}\big[f(\mathbf{Z})\big]$$

- **三行证明：** 挑一个次梯度 $\mathbf{g} \in \partial f(\mathbf{m})$，使 $f(\mathbf{Z}) \ge f(\mathbf{m}) + \mathbf{g}^\top(\mathbf{Z} - \mathbf{m})$；取期望杀掉线性项 $\mathbf{g}^\top\mathbb{E}[\mathbf{Z} - \mathbf{m}] = 0$。
- **严格等号证书：** 对严格凸的 $f$，等号成立当且仅当 $\mathbf{Z} = \mathbf{m}$ 几乎必然成立。
:::

::: {.col .fig}
@fig:ch35-opt-jensen-gap-variance
:::
:::
:::

::: {.slide title="Jensen 不等式证明 KL 散度 ≥ 0（Jensen's Inequality Proves KL Divergence ≥ 0）"}
[信息论]{.kicker}

Jensen 不等式是概率、统计学与变分推断里基本不等式背后的主力：

- **KL 散度的非负性（Gibbs 不等式）：** 对分布 $p, q$，其中 $R = q(Z)/p(Z)$ 且 $Z \sim p$，对严格凸函数 $-\log$ 应用 Jensen 不等式：
  $$D_{\mathrm{KL}}(p \,\|\, q) = \mathbb{E}_p\big[-\log R\big] \ge -\log\big(\mathbb{E}_p[R]\big) = -\log\sum_x p(x)\frac{q(x)}{p(x)} = -\log 1 = 0$$
  $-\log$ 的严格凸性保证 $D_{\mathrm{KL}}(p \,\|\, q) = 0 \iff R = 1$ 几乎必然 $\iff p = q$。
- **算术–几何平均不等式：** 对凹的 $\log$ 应用 Jensen，对 $x_i > 0$ 给出 $\frac{1}{N}\sum_{i=1}^N x_i \ge \big(\prod_{i=1}^N x_i\big)^{1/N}$。
- **证据下界（ELBO）：** 界定 $\log \mathbb{E}_{q(z)}[p(x, z)/q(z)] \ge \mathbb{E}_{q(z)}[\log(p(x, z)/q(z))]$，驱动变分自编码器与 EM。
:::

::: {.slide title="Jensen 与 KL 缩放的蒙特卡洛核验（Monte Carlo Verification of Jensen and KL Scaling）"}
[信息论]{.kicker}

抽取 $10^6$ 个标准正态样本 $Z \sim \mathcal{N}(0, 1)$，确认 $f(x) = e^x$ 的固定结构性 Jensen 间隙，而把 $q$ 混入 $p$ 则显示 KL 散度的二次 $O(\varepsilon^2)$ 收敛：

@!convexity-jensen-mc

- 对 $Z \sim \mathcal{N}(0, 1)$，$\mathbb{E}[e^Z] = e^{1/2} \approx 1.6487 > 1 = e^{\mathbb{E}[Z]}$。
- $\varepsilon$ 每缩小 $10\times$，就把 $D_{\mathrm{KL}}(p \,\|\, (1-\varepsilon)p + \varepsilon q) \approx \frac{\varepsilon^2}{2}\sum_x \frac{(q(x)-p(x))^2}{p(x)}$ 缩小 $100\times$。
:::

::: {.slide title="普通凸性为何仍会爬行：x² 对 x⁴（Why Plain Convexity Can Still Crawl: x² vs. x⁴）"}
[收敛速率]{.kicker}

$f(x) = x^2$ 与 $f(x) = x^4$ 都是光滑且严格凸的，唯一全局极小化点是 $x^\star = 0$，然而只有 $x^2$ 是强凸的。跑梯度下降（$\eta = 1/8$，$x_0 = 1$）揭示巨大的速度缺口：

@!mdl-convexity-strict-and-strong-convexity

- 在 $x^2$ 上（$\mu = 2$），$x_k = (0.75)^k$ 在 $49$ 步内落到 $10^{-6}$ 以下；在 $x^4$ 上（$f''(0) = 0$），收缩因子 $1 - 4\eta x_k^2 \to 1$，并且 $x_k \sim 1/\sqrt{k}$（$f(x_k) \sim 1/k^2$）。
:::

::: {.slide title="证明光滑凸下降的 O(1/k) 速率（Proving the O(1/k) Rate for Smooth Convex Descent）"}
[收敛证明]{.kicker}

对任何有极小化点 $\mathbf{x}^\star$ 的凸、$L$-光滑函数 $f$，带 $\eta = 1/L$ 的梯度下降满足：

$$f(\mathbf{x}_k) - f(\mathbf{x}^\star) \le \frac{L\,\|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}$$

- **第 1 步：把下降引理与切线下界合在一起：** 因为 $f(\mathbf{x}_k) - f^\star \le \nabla f(\mathbf{x}_k)^\top(\mathbf{x}_k - \mathbf{x}^\star)$，
  $$f(\mathbf{x}_{j+1}) - f^\star \le \nabla f(\mathbf{x}_j)^\top(\mathbf{x}_j - \mathbf{x}^\star) - \frac{1}{2L}\|\nabla f(\mathbf{x}_j)\|^2$$
- **第 2 步：配方成距离下降：**
  $$f(\mathbf{x}_{j+1}) - f^\star \le \frac{L}{2}\Big(\|\mathbf{x}_j - \mathbf{x}^\star\|^2 - \big\|\mathbf{x}_j - \tfrac{1}{L}\nabla f(\mathbf{x}_j) - \mathbf{x}^\star\big\|^2\Big) = \frac{L}{2}\Big(\|\mathbf{x}_j - \mathbf{x}^\star\|^2 - \|\mathbf{x}_{j+1} - \mathbf{x}^\star\|^2\Big)$$
- **第 3 步：对 $j = 0, \ldots, k-1$ 望远镜求和：** 因为 $f(\mathbf{x}_j)$ 非增，$k(f(\mathbf{x}_k) - f^\star) \le \sum_{j=0}^{k-1}(f(\mathbf{x}_{j+1}) - f^\star) \le \frac{L}{2}\|\mathbf{x}_0 - \mathbf{x}^\star\|^2$，与维数 $d$ 无关。
:::

::: {.slide title="证明强凸性下的线性速率（Proving the Linear Rate Under Strong Convexity）"}
[收敛证明]{.kicker}

加上 $\mu$-强凸性，把次线性的 $O(1/k)$ 速率升级成几何（线性）收敛：

- **第 1 步：用次优性间隙从下方界定梯度范数：** 对二次下界 $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x}) + \tfrac{\mu}{2}\|\mathbf{y}-\mathbf{x}\|^2$ 两端关于 $\mathbf{y}$ 取极小（右端在 $\mathbf{y} = \mathbf{x} - \tfrac{1}{\mu}\nabla f(\mathbf{x})$ 处取极小）：
  $$f^\star \ge f(\mathbf{x}) - \frac{1}{2\mu}\|\nabla f(\mathbf{x})\|^2 \implies \frac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\big(f(\mathbf{x}) - f^\star\big)$$
- **第 2 步：在 $\eta = 1/L$ 处代入下降引理：**
  $$f(\mathbf{x}_{k+1}) - f^\star \le \big(f(\mathbf{x}_k) - f^\star\big) - \frac{1}{2L}\|\nabla f(\mathbf{x}_k)\|^2 \le \left(1 - \frac{\mu}{L}\right)\big(f(\mathbf{x}_k) - f^\star\big)$$
- **几何收缩：** 展开 $k$ 步得到 $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f(\mathbf{x}_0) - f^\star)$，在 $O(\kappa \log(1/\epsilon))$ 次迭代内达到相对精度 $\epsilon$。
:::

::: {.slide title="在二次函数上度量真正的收缩因子（Measuring the True Contraction Factor on Quadratics）"}
[经验核验]{.kicker}

在特征值 $\mu = 1$ 与 $L = 10$（$\kappa = 10$）的最小二乘问题上，用 $\eta = 1/L$ 检验梯度下降，表明实际损失间隙按 $(1 - \mu/L)^2 = 0.81$ 收缩，而不是 $1 - \mu/L = 0.90$：

@!convexity-rate-check

- **为什么因子被平方：** 在 $\eta = 1/L$ 时，第一步把刚性特征向量误差乘以 $1 - L/L = 0$；剩下的慢距离每步缩小 $1 - \mu/L = 0.9$，因此二次损失间隙缩小 $(1 - \mu/L)^2 = 0.81$。
:::

::: {.slide title="识别凸损失的四条闭包法则（Four Closure Rules for Recognizing Convex Losses）"}
[凸运算法则]{.kicker}

::: {.cols .vc}
::: {.col}
- **非负和与仿射输入：** $\sum_{i=1}^m w_i f_i(\mathbf{x})$（$w_i \ge 0$）与 $\mathbf{w} \mapsto f(\mathbf{X}\mathbf{w} + \mathbf{b})$ 保持凸性。
- **逐点最大值：** $\max_i f_i(\mathbf{x})$ 是凸的，因为 $\mathrm{epi}(\max_i f_i) = \bigcap_i \mathrm{epi}(f_i)$（认证合页损失与 $\|\mathbf{w}\|_1$）。
- **单调复合：** 当 $g$ 是凸的且 $h$ 既凸*又非减*时，$h(g(\mathbf{x}))$ 是凸的（丢掉单调性给出非凸双井 $(x^2 - 1)^2$）。
:::

::: {.col .fig .big}
@fig:ch35-opt-closure-rules
:::
:::
:::

::: {.slide title="对数和指数与 Softmax 协方差海森矩阵（Log-Sum-Exp and the Softmax Covariance Hessian）"}
[凸运算法则]{.kicker}

对多类交叉熵，$\mathrm{lse}(\mathbf{x}) = \log\sum_{i=1}^d e^{x_i}$ 有梯度 $\nabla\mathrm{lse}(\mathbf{x}) = \mathbf{s} = \mathrm{softmax}(\mathbf{x})$，海森矩阵等于从 $Y \sim \mathbf{s}$ 抽出的独热类别向量 $\mathbf{e}_Y$ 的协方差：

$$\nabla^2\mathrm{lse}(\mathbf{x}) = \mathrm{diag}(\mathbf{s}) - \mathbf{s}\mathbf{s}^\top = \mathrm{Cov}(\mathbf{e}_Y) \implies \mathbf{v}^\top\nabla^2\mathrm{lse}(\mathbf{x})\,\mathbf{v} = \mathrm{Var}(v_Y) \ge 0$$

@!convexity-lse-hessian

- 因为 $v_Y$ 有界，处处 $\lambda_{\max}(\nabla^2\mathrm{lse}(\mathbf{x})) \le \tfrac12$（$\tfrac12$-光滑），沿 $\mathbf{1}$ 曲率为零（移位不变性），并且在预测自信时曲率接近零。
:::

::: {.slide title="深度神经网络为何是非凸的（Why Deep Neural Networks Are Nonconvex）"}
[超越凸性]{.kicker}

::: {.cols .vc}
::: {.col}
即便一个两权重标量网络 $f(a, b) = (ab - 1)^2$ 也打破凸性，因为与非仿射内层复合违反我们的闭包法则：

- **非凸的极小化点集：** 全局极小化点形成双曲线 $\{ab = 1\}$。$(1, 1)$ 与 $(-1, -1)$ 的中点是原点 $(0, 0)$，它是一个鞍点，$f(0, 0) = 1$，海森特征值 $\pm 2$。
- **深度网络里的置换对称：** 置换一层的 $m$ 个隐藏单元，产生 $m!$ 个损失相同的不同参数向量，它们的中点塌掉隐藏特征并抬高损失。
:::

::: {.col .fig}
![](../img/mdl-opt-factored-model.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="Polyak–Łojasiewicz 条件与隐式偏置（The Polyak–Łojasiewicz Condition and Implicit Bias）"}
[超越凸性]{.kicker}

回头看我们的强凸性证明：它*只*用凸性来建立 **Polyak–Łojasiewicz（PL）不等式**：

$$\frac12\|\nabla f(\mathbf{x})\|^2 \ge \mu\big(f(\mathbf{x}) - f^\star\big) \implies f(\mathbf{x}_k) - f^\star \le \left(1 - \frac{\mu}{L}\right)^{\!k}\big(f(\mathbf{x}_0) - f^\star\big)$$

@!convexity-pl-rate

- **非凸 PL 地形：** $f(x) = x^2 + 3\sin^2 x$ 有 $f''(x) \in [-4, 8]$（非凸），却以 $\mu \approx 0.1755$ 满足 PL，并且线性收敛。宽的过参数化（overparameterized）网络在插值极小化点的流形附近满足局部 PL 条件，那里优化器的**隐式偏置**选出一个特定解（例如最小 $\ell_2$ 范数或最大间隔）。
:::

::: {.slide title="概念检查：凸性、速率与次梯度（Concept Check: Convexity, Rates, and Subgradients）"}
[概念检查]{.kicker}

检验你对凸性检验、次梯度与收敛速率的掌握：

1. 考虑 $x > 0$ 上的 $f(x) = x\log x$。$f$ 在 $(0, \infty)$ 上是凸的吗？它在 $(0, 1]$ 上是 $\mu$-强凸的吗？它在 $(0, \infty)$ 上是 $\mu$-强凸的吗？
2. 合页损失 $f(z) = \max(0, 1 - z)$ 在折点 $z = 1$ 处的次微分 $\partial f(z)$ 是什么？
3. 在 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ 上，取 $\eta = 1/L = 10^{-3}$，按一般的 $(1 - \mu/L)^k$ 界与精确的二次 $(1 - \mu/L)^{2k}$ 速率，要把 $f(\mathbf{x}_k) - f^\star$ 缩小 $10^{-6}$，各需要多少步？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** 因为 $f''(x) = 1/x > 0$，$f$ 在 $(0, \infty)$ 上是严格凸的。在 $(0, 1]$ 上，$f''(x) \ge 1$，因此它是 $1$-强凸的。在 $(0, \infty)$ 上，当 $x \to \infty$ 时 $f''(x) = 1/x \to 0$，因此没有任何正的 $\mu > 0$ 能全局地从下方界定 $f''(x)$。**(2)** 左导数是 $f'_-(1) = -1$，右导数是 $f'_+(1) = 0$，因此 $\partial f(1) = [-1, 0]$。**(3)** 一般类的界 $(1 - 10^{-3})^k \le 10^{-6}$ 给出 $k \approx 13{,}815$ 步；精确的二次收缩 $(1 - 10^{-3})^{2k}$ 把它减半到 $\approx 6{,}908$ 步（而最优 $\eta^\star = 2/(\mu+L)$ 再减半到 $3{,}454$）。
:::
:::

::: {.slide title="小结：凸性与优化保证（Summary: Convexity and Optimization Guarantees）"}
[要点]{.kicker}

| 函数类 | 定义性数学条件 | 极小化点性质 | 梯度下降速率（$\eta = 1/L$） | 典范例子 |
| :--- | :--- | :--- | :--- | :--- |
| **凸（$L$-光滑）** | $f(\mathbf{y}) \ge f(\mathbf{x}) + \nabla f(\mathbf{x})^\top(\mathbf{y}-\mathbf{x})$（$\nabla^2 f \succeq \mathbf{0}$） | 局部 = 全局；极小化点集是凸的 | $f(\mathbf{x}_k) - f^\star \le \frac{L\|\mathbf{x}_0 - \mathbf{x}^\star\|^2}{2k}$ | 最小二乘、逻辑与 softmax 交叉熵 |
| **严格凸** | 对 $\mathbf{x} \neq \mathbf{y}$ 的严格弦/切线不等式 | 至多一个全局极小化点 | 若 $f''(\mathbf{x}^\star) = 0$ 则为次线性（例如 $x^4 \sim 1/k^2$） | $x^4$、$e^x$、KL 散度 $D_{\mathrm{KL}}(p \,\|\, q)$ |
| **$\mu$-强凸** | $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I} \succ \mathbf{0}$（$\kappa = L/\mu$） | 唯一全局极小化点 $\mathbf{x}^\star$ 始终存在 | $f(\mathbf{x}_k) - f^\star \le (1 - 1/\kappa)^k(f_0 - f^\star)$ | 任何凸损失 + 岭权重衰减 $\tfrac{\lambda}{2}\|\mathbf{w}\|^2$ |
| **非光滑凸** | $\mathbf{g} \in \partial f(\mathbf{x})$ 支撑超平面 | $\mathbf{x}^\star$ 最优 $\iff \mathbf{0} \in \partial f(\mathbf{x}^\star)$ | 递减次梯度步下的 $O(1/\sqrt{k})$ | $\ell_1$ 惩罚 $\|\mathbf{w}\|_1$、SVM 合页损失 |
| **非凸 PL** | $\tfrac12\|\nabla f(\mathbf{x})\|^2 \ge \mu(f(\mathbf{x}) - f^\star)$ | 每一个驻点都是全局极小值 | $f(\mathbf{x}_k) - f^\star \le (1 - \mu/L)^k(f_0 - f^\star)$ | $x^2 + 3\sin^2 x$；宽插值网络局部成立 |
:::
