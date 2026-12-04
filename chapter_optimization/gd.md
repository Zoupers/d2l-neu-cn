# 地形与梯度下降（Landscapes and Gradient Descent）
:label:`sec_gd`

在动量（momentum）、自适应预条件（adaptive preconditioning）或学习率调度（learning-rate schedule）这些差别之下，所有标准的深度学习（deep learning）优化器（optimizer）迭代的都是同一种基本运算：计算损失（loss）的梯度（gradient），再朝相反方向迈一步。为什么这一步在某些目标函数（objective function）上进展很快，在另一些上却爬得很慢，而把学习率（learning rate）提高到某个阈值之上，又为什么会突然发散（diverge）？

拥有 $d$ 个参数（parameter）的网络，在 $d$ 维参数向量（vector） $\mathbf{x}$ 上定义经验风险（empirical risk） $f: \mathbb{R}^d \to \mathbb{R}$。泛化（generalization）最终取决于未见数据上的期望风险（expected risk）（:numref:`subsec_empirical-risk-and-risk`），而优化算法（optimization algorithm）的首要任务，是尽可能快、尽可能可靠地降低经验目标 $f(\mathbf{x})$。非凸优化（non-convex optimization）的传统叙述常常强调陷入较差局部极小值（local minimum）的危险。然而在高维神经网络（neural network）中，主导训练动态（training dynamics）的是另外两个几何特征：**病态性**（ill-conditioning）（不同方向上的曲率（curvature）相差悬殊）和**鞍点**（saddle point）。

本节先在一条病态的二维二次山谷上分析梯度下降（gradient descent），以确立曲率、最大稳定学习率与迭代次数之间的精确关系。随后考察高维损失地形（loss landscape）中的临界点（critical point）、鞍点与平台（plateau），证明光滑函数的一般下降保证，说明学习率如何按其锐度（sharpness）在局部极小值之中做选择（由此引出神经网络训练中的*稳定性边界*（edge of stability）），并把*预条件*作为病态性的补救引进来。

```{.python .input #gd-one-dimensional-gradient-descent-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #gd-one-dimensional-gradient-descent-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #gd-one-dimensional-gradient-descent-5}
%%tab jax
import functools
```

## 优化地形与条件数（Optimization Landscapes and the Condition Number）
:label:`sec_optimization-intro`

为了单独看出曲率不均的影响，考虑二维二次目标

$$f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2,$$
:eqlabel:`eq_opt-intro-valley`

它唯一的极小值在原点。沿平坦轴 $x_1$，二阶导数（second derivative），也就是曲率，为 $\lambda_1 = 0.2$；沿陡峭轴 $x_2$ 为 $\lambda_2 = 4$。由此得到拉长的椭圆水平集（level set），形成一条窄山谷。

学习率 $\eta > 0$ 的梯度下降按 $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$ 更新迭代点（iterate）。因为 $\nabla f(\mathbf{x}) = (0.2 x_1, 4 x_2)$，两个坐标解耦（decouple），并且每一步都按乘法演化：

$$
\begin{aligned}
x_1 &\leftarrow (1 - 0.2\eta)\, x_1, \\
x_2 &\leftarrow (1 - 4\eta)\, x_2.
\end{aligned}
$$

每个坐标都对 $\eta$ 加上一条互相竞争的约束：

* **稳定性上界（stability ceiling）（陡峭方向）：** 陡峭坐标 $x_2$ 收缩，当且仅当 $|1 - 4\eta| < 1$，这就施加了硬性的稳定性上界 $\eta < 0.5$。
* **收敛速度（平坦方向）：** 对任何稳定的步长 $\eta < 0.5$，平坦方向的收缩因子（contraction factor）满足 $1 - 0.2\eta > 0.9$，也就是每一步沿 $x_1$ 消掉的剩余误差不到 $10\%$。

我们把山谷目标 `f_valley`、它的梯度 `valley_grad`、从 $(-5, -2)$ 出发的二维轨迹运行函数 `train_2d`，以及普通的梯度下降步 `gd_2d` 存进 `d2l`，以便后面各节在完全同一张曲面上给每个优化器做基准比较（benchmark）。

```{.python .input #gd-multivariate-gradient-descent-4}
%%tab pytorch, jax
VALLEY_CURVATURES = (0.2, 4.0)  #@save
h1, h2 = VALLEY_CURVATURES  # Curvatures of the valley along x1 and x2

def f_valley(x1, x2):  #@save
    """The ill-conditioned quadratic valley h1/2 x1^2 + h2/2 x2^2, with
    (h1, h2) = VALLEY_CURVATURES."""
    h1, h2 = VALLEY_CURVATURES
    return h1 / 2 * x1 ** 2 + h2 / 2 * x2 ** 2

def valley_grad(x1, x2):  #@save
    """Gradient of f_valley."""
    h1, h2 = VALLEY_CURVATURES
    return h1 * x1, h2 * x2

def train_2d(trainer, f_grad, steps=20, **hparams):  #@save
    """Run a 2D update rule from (-5, -2) and return the iterates."""
    x1, x2, s1, s2 = -5, -2, 0, 0  # s1, s2: state of stateful optimizers
    results = [(x1, x2)]
    for _ in range(steps):
        x1, x2, s1, s2 = trainer(x1, x2, s1, s2, f_grad, **hparams)
        results.append((x1, x2))
    print(f'step {steps}, x1: {float(x1):f}, x2: {float(x2):f}')
    return results

def gd_2d(x1, x2, s1, s2, f_grad, eta):  #@save
    """One step of gradient descent in 2D; the state stays zero."""
    g1, g2 = f_grad(x1, x2)
    return x1 - eta * g1, x2 - eta * g2, 0, 0
```

在 $\eta = 0.45$、刚好低于稳定性上界时，陡峭方向的乘数是 $1 - 4(0.45) = -0.8$，因此 $x_2$ 每一步都越过谷底并改变符号，同时幅度缩小 $20\%$。与此同时，平坦方向的乘数是 $1 - 0.2(0.45) = 0.91$，所以从 $(-5, -2)$ 出发经过 $30$ 步之后，平坦坐标仍然留在 $-5 \times 0.91^{30} \approx -0.3$ 附近。

```{.python .input #optimization-intro-an-ill-conditioned-valley}
%%tab pytorch, jax
h = np.array([0.2, 4.0])  # Curvatures h1, h2 along x1 and x2

def gd_valley(eta, steps, x0=(-5.0, -2.0)):
    """Gradient descent on the valley; returns all iterates."""
    xs = [np.array(x0)]
    for _ in range(steps):
        xs.append(xs[-1] - eta * h * xs[-1])  # The gradient is h * x
    return np.stack(xs)

xs = gd_valley(0.45, steps=30)
d2l.plot(np.arange(31), [xs[:, 0], xs[:, 1]], 'step', 'coordinate',
         legend=['$x_1$', '$x_2$'])
```

在 $(0, 0.5]$ 上扫描 $\eta$，可以看出总收敛时间（以把两个坐标都带到距原点的初始距离的 $1\%$ 以内所需的步数来衡量）如何取决于这两个因素的平衡：

```{.python .input #optimization-intro-an-ill-conditioned-valley-1}
%%tab pytorch, jax
print('  eta   factor x1   factor x2   steps to 1%')
for eta in [0.1, 0.2, 0.3, 0.4, 0.45, 2 / 4.2, 0.49, 0.5]:
    xs = gd_valley(eta, steps=1000)
    done = np.all(np.abs(xs) <= 0.01 * np.abs(xs[0]), axis=1)
    steps = int(np.argmax(done)) if done.any() else 'never'
    print(f'{eta:5.3f}   {1 - 0.2 * eta:9.3f}   {1 - 4 * eta:9.3f}   '
          f'{steps:>11}')
```

最优步长让平坦乘数与陡峭乘数的绝对值相等，$1 - 0.2\eta = -(1 - 4\eta)$，得到 $\eta^\star = 2 / 4.2 \approx 0.476$。此时两个因子的绝对值都是 $0.905$，收敛到 $1\%$ 需要 $47$ 步。注意稳定性阈值附近尖锐的不对称：从 $\eta^\star$ 略降到 $\eta = 0.45$ 只多花两步（$49$），而略升到 $\eta = 0.49$ 则使步数不止翻倍（$113$）。

这一分析立刻推广到任意 $d$ 维正定（positive definite）二次函数 $f(\mathbf{x}) = \frac{1}{2} \mathbf{x}^\top \mathbf{H} \mathbf{x}$，其中对称海森矩阵（Hessian） $\mathbf{H} \succ \mathbf{0}$。把 $\mathbf{x} = \sum_{i=1}^d c_i \mathbf{v}_i$ 在 $\mathbf{H}$ 的标准正交特征基（orthonormal eigenbasis）中展开（其中 $\mathbf{H}\mathbf{v}_i = \lambda_i \mathbf{v}_i$，且 $0 < \lambda_{\min} = \lambda_1 \le \cdots \le \lambda_d = \lambda_{\max}$），梯度下降的一步就沿每个特征向量（eigenvector）解耦：

$$(\mathbf{I} - \eta\mathbf{H}) \sum_{i=1}^d c_i \mathbf{v}_i = \sum_{i=1}^d (1 - \eta\lambda_i)\, c_i \mathbf{v}_i.$$

稳定性要求对所有 $i$ 都有 $|1 - \eta\lambda_i| < 1$，这由最大的特征值（eigenvalue）决定：

$$\eta < \frac{2}{\lambda_{\max}}.$$

在这一上界之下，沿最平坦特征向量 $\mathbf{v}_1$ 的进展只取决于**条件数**（condition number）

$$\kappa = \frac{\lambda_{\max}}{\lambda_{\min}}.$$

把目标 $f$ 乘以常数 $c > 0$，会把全部特征值乘以 $c$，并把稳定学习率除以 $c$，轨迹保持不变；这个无量纲（dimensionless）比值 $\kappa$ 刻画的是曲面内在的几何难度。令两端的收缩因子平衡，$1 - \eta\lambda_{\min} = -(1 - \eta\lambda_{\max})$，得到最优常数学习率 $\eta^\star = 2 / (\lambda_{\min} + \lambda_{\max})$，以及最坏情形下的每步收缩因子 $(\kappa - 1)/(\kappa + 1) \approx 1 - 2/\kappa$（:numref:`subsec_mdl-quadratic-model`）。因此，把误差缩小为原来的 $\epsilon$ 倍需要

$$t \approx \frac{\kappa}{2} \log \frac{1}{\epsilon}$$

步。在我们的山谷上（$\kappa = 4 / 0.2 = 20$，$\epsilon = 0.01$），这个公式预测 $10 \log 100 \approx 46$ 步，与上面观察到的 $47$ 步相符。因为 $t$ 随 $\kappa$ 线性增长，没有任何标量（scalar）学习率能够克服病态性；要加速收敛，就必须改变更新方向本身。

## 临界点、鞍点与平台（Critical Points, Saddle Points, and Plateaus）
:label:`subsec_opt-intro-saddles`

与凸（convex）的二次碗不同，神经网络的损失曲面是非凸的，既有许多使 $\nabla f(\mathbf{x}) = \mathbf{0}$ 的**临界点**，也有使 $\|\nabla f(\mathbf{x})\|$ 小到几乎为零的**平台**。在二阶可微（twice differentiable）函数 $f: \mathbb{R}^d \to \mathbb{R}$ 的任一临界点处，海森矩阵 $\mathbf{H} = \nabla^2 f(\mathbf{x})$ 的特征值把局部几何分成下面几类：

* **局部极小值：** 全部 $d$ 个特征值严格为正（$\mathbf{H} \succ \mathbf{0}$）。
* **局部极大值（local maximum）：** 全部 $d$ 个特征值严格为负（$\mathbf{H} \prec \mathbf{0}$）。
* **鞍点：** $\mathbf{H}$ 既有正特征值也有负特征值，沿某些特征向量向上弯、沿另一些向下弯，原点处的 $f(x, y) = x^2 - y^2$ 即是一例（:numref:`fig_mdl-opt-saddle`）。
* **退化临界点（degenerate critical point）：** $\mathbf{H}$ 有零特征值，且没有符号相反的特征值，因此要由更高阶的导数来判定该点是极值（extremum）（如 $x^4$）还是拐点（inflection point）（如 $x^3$）。

![鞍面 $z=x^2-y^2$ 沿 $x$ 为极小、沿 $y$ 为极大（左），穿过原点的两条截面如右所示。](../img/mdl-opt-saddle.svg)
:label:`fig_mdl-opt-saddle`

在高维中，鞍点的数量远超过局部极小值。一个临界点要成为局部极小值，$d$ 个海森特征值必须每一个都为正；在一个简单的随机符号启发式（random-sign heuristic）下，全部 $d$ 个特征值同时为正的概率是 $2^{-d}$（随机矩阵理论（random matrix theory）也证实，在基线（baseline）损失很低之前，对称随机矩阵的特征值围绕零两侧均分；见练习 :exref:`ex_optimization-intro-eigenvalues-symmetric-random-matrices`）。对神经网络所做的经验海森测量证实，高损失处的临界点压倒性地是带有许多负特征值的鞍点，而负特征值所占的比例只有在损失很低时才降向零 :cite:`Dauphin.Pascanu.Gulcehre.ea.2014`。

关键的是，**严格鞍点**（strict saddle point）（至少有一个负特征值 $\lambda < 0$ 的临界点）并不会困住梯度下降。沿曲率为 $-\mu < 0$ 的向下弯曲的特征向量，每一步梯度下降都把位移放大为原来的 $(1 + \eta\mu) > 1$ 倍。收敛进严格鞍点的那些初始化（initialization）所成的稳定流形（stable manifold）测度为零（measure zero），因此从随机初始化出发的梯度下降以概率一逃出 :cite:`Lee.Simchowitz.Jordan.ea.2016`。从距山脊（ridge） $\delta$ 处出发，沿不稳定方向到达距离 $1$ 需要 $\log(1/\delta)/\log(1 + \eta\mu) \approx \log(1/\delta)/(\eta\mu)$ 步——对 $\delta$ 是对数的，不过与负曲率 $\mu$ 成反比。此外，即便 $\delta = 0$，小批量（minibatch）梯度噪声也会主动把迭代点踢下山脊（练习 :exref:`ex_optimization-intro-saddle-escape-time`）。

![从 $x=4$ 出发最小化 $f(x)=\tanh x$，会停滞在一个激活函数（activation function）的平台上，那里 $f'(4) \approx 0.0013$，尽管并不存在任何临界点。](../img/mdl-opt-tanh-flat.svg)
:label:`fig_mdl-opt-tanh-flat`

与此相对，当激活的导数饱和（saturate）时，即使没有任何临界点也会出现**平台**，例如 $x = 4$ 处的 $f(x) = \tanh(x)$（:numref:`fig_mdl-opt-tanh-flat`）：$f'(4) = 1 - \tanh^2(4) \approx 0.0013$，使得 $\eta = 1$ 的梯度下降要花 $370$ 步，才从 $x = 4$ 缓缓挪到 $x = 2$。在深层网络中，这种梯度消失（vanishing gradient）（:numref:`sec_numerical_stability`）主要靠结构设计来消除：非饱和激活（:numref:`subsec_activation-functions`）、归一化层（normalization layer）（:numref:`sec_batch_norm`）和残差连接（residual connection）（:numref:`sec_resnet`），于是病态性成为优化器要面对的核心困难。

尽管神经网络的损失在全局上是非凸的（例如，置换（permutation）一层的 $d$ 个隐藏单元（hidden unit）会得到 $d!$ 个损失相同的不同参数向量，而它们的平均会塌成一个损失更高的单单元网络；练习 :exref:`ex_optimization-intro-permutation-symmetric-minima`），任一迭代点附近的局部几何仍由其海森谱（Hessian spectrum）支配。深度网络的经验谱呈现出一大团靠近零的特征值主体（bulk），旁边是少数很大的正离群特征值（outlier eigenvalue） :cite:`Ghorbani.Krishnan.Xiao.2019`。最大的特征值称为**锐度** $\lambda_{\max}$，它限制了稳定学习率，而平坦的主体以速率 $\eta\lambda_i \ll 1$ 前进，于是在高维中再现了窄山谷这一瓶颈。

## 下降保证与极小值的稳定性（The Descent Guarantee and Stability of Minima）
:label:`subsec_gd-local-minima`

在非二次的目标上，曲率随点而变。为什么 $2/\lambda_{\max}$ 这条规则仍然支配着步长的稳定性？

按一阶泰勒展开（Taylor expansion） $f(\mathbf{x} + \boldsymbol{\epsilon}) \approx f(\mathbf{x}) + \boldsymbol{\epsilon}^\top \nabla f(\mathbf{x})$，再配合柯西–施瓦茨不等式（Cauchy–Schwarz inequality），负梯度 $-\nabla f(\mathbf{x})$ 就是局部最速下降（steepest descent）的方向。为了保证有限步 $\mathbf{x} - \eta \nabla f(\mathbf{x})$ 确实使 $f$ 下降，设 $f$ 是 **$L$-光滑**（$L$-smooth）的，也就是它的梯度是 $L$-Lipschitz 连续（Lipschitz continuous）的（一维情形下 $|f'(y) - f'(x)| \le L|y - x|$，或 $|f''(x)| \le L$）。沿一步 $\epsilon$ 对斜率之差积分，得到 $f$ 的一个上界，也就是一条曲率为 $L$、与之相切的抛物线：

$$
\begin{aligned}
f(x + \epsilon) - f(x) - \epsilon f'(x) &= \int_0^\epsilon \big(f'(x + s) - f'(x)\big)\, ds \\
&\leq \int_0^\epsilon L s \, ds = \frac{L}{2} \epsilon^2.
\end{aligned}
$$

把梯度步 $\epsilon = -\eta f'(x)$ 代入（$d$ 维情形为 $\boldsymbol{\epsilon} = -\eta \nabla f(\mathbf{x})$，其中 $\|\nabla^2 f(\mathbf{x})\|_2 \le L$；:numref:`subsec_mdl-gd-smoothness`），便得到**下降引理**（descent lemma）：

$$f(\mathbf{x} - \eta \nabla f(\mathbf{x})) \leq f(\mathbf{x}) - \eta \Big(1 - \frac{\eta L}{2}\Big) \|\nabla f(\mathbf{x})\|^2.$$
:eqlabel:`gd-guarantee`

只要 $0 < \eta < 2/L$，在任何非临界点，每一步梯度下降都使 $f$ 严格下降，而单步下降的最大保证值 $\|\nabla f(\mathbf{x})\|^2 / (2L)$ 出现在 $\eta = 1/L$。

现在把视角倒过来：在一张有着多个不同曲率局部极小值的损失曲面上，把学习率 $\eta$ 固定下来。在曲率 $\lambda = f''(x^\star) > 0$ 的任一局部极小值 $x^\star$ 附近，一步梯度下降把小位移 $x - x^\star$ 乘以 $1 - \eta\lambda$。于是：

* 若 $\lambda < 2/\eta$，则 $|1 - \eta\lambda| < 1$，该极小值是**线性稳定**（linearly stable）的（吸引附近的迭代点）。
* 若 $\lambda > 2/\eta$，则 $1 - \eta\lambda < -1$，该极小值是**不稳定**（unstable）的（排斥任何没有恰好落在 $x^\star$ 上的迭代点）。

因此，学习率 $\eta$ 按**锐度**而不是按深度来筛选局部极小值：梯度下降只能收敛到锐度满足 $\lambda_{\max} \le 2/\eta$ 的极小值。我们可以在 $f(x) = x\cos(0.15\pi x)$ 上直接看到这种筛选。它在 $x = 7.27$ 附近有一个更深、更锐的极小值（$f'' \approx 1.81$），在 $x = -1.83$ 附近有一个更浅、更平的极小值（$f'' \approx 0.98$），:numref:`tab_gd-minima-factors` 作了汇总。

:$f(x) = x \cos(0.15\pi x)$ 的两个极小值处，局部曲率 $f''$ 与每步位移乘数 $1 - \eta f''$。
:label:`tab_gd-minima-factors`

| 极小值 | 曲率 $f''$ | $\eta = 0.5$ 时的乘数 | $\eta = 2$ 时的乘数 |
|:--|--:|--:|--:|
| 深（$x = 7.27$） | $1.81$ | $0.09$（稳定） | $-2.62$（不稳定） |
| 浅（$x = -1.83$） | $0.98$ | $0.51$（稳定） | $-0.96$（稳定） |

我们先定义一维梯度下降运行函数 `gd` 和轨迹绘图函数 `show_trace`：

```{.python .input #gd-one-dimensional-gradient-descent-3}
%%tab pytorch, jax
def gd(eta, f_grad, x=10.0, steps=10):
    """Gradient descent from x; returns all iterates."""
    xs = [x]
    for _ in range(steps):
        x = x - eta * f_grad(x)
        xs.append(float(x))
    return xs

def show_trace(f, *runs, legend=None):
    """Draw the iterates of one or more runs on the graph of f."""
    n = max(abs(x) for xs in runs for x in xs)
    grid = d2l.arange(-n, n, 0.01)
    d2l.plot([grid, *runs], [f(grid), *[[f(x) for x in xs] for xs in runs]],
             '$x$', '$f(x)$', legend=legend, fmts=['-', '-o', '-s'])
```

接下来定义 $f(x) = x\cos(0.15\pi x)$，以及它的一阶导数 `f_cos_grad` 和二阶导数 `f_cos_hess`：

```{.python .input #gd-local-minima-1}
%%tab pytorch, jax
c = d2l.tensor(0.15 * np.pi)

def f_cos(x):  # Objective function
    return x * d2l.cos(c * x)

def f_cos_grad(x):  # Its derivative
    return d2l.cos(c * x) - c * x * d2l.sin(c * x)

def f_cos_hess(x):  # Its second derivative
    return -2 * c * d2l.sin(c * x) - c**2 * x * d2l.cos(c * x)
```

在两个局部极小值处计算 `f_cos_hess`，并从 $x = 10$ 出发在 $\eta \in \{0.5, 2\}$ 上运行 `gd`，可以看出稳定性上界 $2/\eta$ 如何在深而锐的极小值与浅而平的极小值之间做选择：

```{.python .input #gd-local-minima}
%%tab pytorch, jax
minima = [gd(0.5, f_cos_grad, x=x, steps=50)[-1] for x in (10.0, 0.0)]
print(', '.join(f"f''({x:.2f}) = {float(f_cos_hess(x)):.2f}" for x in minima))
runs = {eta: gd(eta, f_cos_grad, steps=100) for eta in (0.5, 2)}
for eta, xs in runs.items():
    print(f'eta {eta}, 2/eta = {2/eta:.0f}: x = {xs[10]:.3f} after 10 steps, '
          f'{xs[100]:.3f} after 100')
show_trace(f_cos, *[xs[:11] for xs in runs.values()],
           legend=['$f$', r'$\eta = 0.5$', r'$\eta = 2$'])
```

从 $x = 10$ 出发，$\eta = 0.5$（$2/\eta = 4 > 1.81$）的运行迅速收敛到 $x = 7.269$ 处的深极小值。在 $\eta = 2$（$2/\eta = 1 < 1.81$）时，深极小值是不稳定的（$1 - \eta f'' = -2.62$），迭代点转而落进 $x = -1.83$ 附近更平坦的极小值，那里 $f'' = 0.98 < 2/\eta$。

## 稳定性边界（The Edge of Stability）
:label:`subsec_gd-edge-of-stability`

在神经网络训练中，锐度 $\lambda_{\max}$ 与稳定性极限 $2/\eta$ 之间的关系变成了动态的。:citet:`Cohen.Kaur.Li.ea.2021` 表明，在全批量（full-batch）梯度下降下，海森锐度 $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ 随着损失下降而稳步上升（**渐进锐化**（progressive sharpening）），直到抵达稳定性阈值 $2/\eta$。锐度并不发散，而是在此后的训练中徘徊在 $2/\eta$ 附近，同时损失继续非单调地（non-monotonically）下降。这一工作区间（operating regime）称为**稳定性边界**。

我们可以在一个有 $25$ 个参数的单隐藏层 $\tanh$ 网络上直接测量这一现象，它拟合 $[-2, 2]$ 上 $y = \sin(3x)$ 的 $16$ 个点。因为 $d = 25$，我们可以对 $\eta = 0.4$（$2/\eta = 5$）和 $\eta = 0.25$（$2/\eta = 8$）的 $10$ 次随机初始化，每 $500$ 步计算精确的 $25 \times 25$ 海森矩阵及其最大特征值 $\lambda_{\max}$。

```{.python .input #optimization-intro-the-edge-of-stability-1}
%%tab pytorch
X = torch.linspace(-2, 2, 16)
Y = torch.sin(3 * X)

def mlp_loss(p):  # 8 hidden units: weights, biases, output weights, bias
    W1, b1, W2, b2 = p[:8], p[8:16], p[16:24], p[24]
    return 0.5 * ((torch.tanh(X[:, None] * W1 + b1) @ W2 + b2 - Y) ** 2).mean()

def sharpness(P):  # Largest eigenvalue of the Hessian, for each row of P
    H = torch.func.vmap(torch.func.hessian(mlp_loss))(P)
    return torch.linalg.eigvalsh(H)[:, -1]

def gd_sharpness(eta, P, steps=20000, every=500, last=1000):
    """Full-batch gradient descent from each row of P. Returns the sharpness
    every `every` steps, the final loss, and the fraction of the last `last`
    steps on which the loss rose."""
    grad_and_loss = torch.func.vmap(torch.func.grad_and_value(mlp_loss))
    sharp, losses = [], []
    for k in range(steps + 1):
        if k % every == 0:
            sharp.append(sharpness(P))
        g, loss = grad_and_loss(P)
        losses.append(loss)
        if k < steps:  # The last pass only measures
            P = P - eta * g
    losses = torch.stack(losses[-last - 1:])  # (last + 1, starts)
    return (torch.stack(sharp, 1), losses[-1],
            (losses[1:] > losses[:-1]).float().mean(0))

P0 = 0.5 * torch.randn(10, 25)  # Ten random starts, shared by both runs
```

```{.python .input #optimization-intro-the-edge-of-stability-1}
%%tab jax
X = jnp.linspace(-2, 2, 16)
Y = jnp.sin(3 * X)

def mlp_loss(p):  # 8 hidden units: weights, biases, output weights, bias
    W1, b1, W2, b2 = p[:8], p[8:16], p[16:24], p[24]
    return 0.5 * ((jnp.tanh(X[:, None] * W1 + b1) @ W2 + b2 - Y) ** 2).mean()

def sharpness(P):  # Largest eigenvalue of the Hessian, for each row of P
    return jnp.linalg.eigvalsh(jax.vmap(jax.hessian(mlp_loss))(P))[:, -1]

@functools.partial(jax.jit, static_argnames=('steps', 'every', 'last'))
def gd_sharpness(eta, P, steps=20000, every=500, last=1000):
    """Full-batch gradient descent from each row of P. Returns the sharpness
    every `every` steps, the final loss, and the fraction of the last `last`
    steps on which the loss rose."""
    grad_and_loss = jax.vmap(jax.value_and_grad(mlp_loss))
    def step(P, _):
        loss, g = grad_and_loss(P)
        return P - eta * g, loss
    def block(P, _):  # Measure the sharpness, then take `every` steps
        P_next, losses = jax.lax.scan(step, P, length=every)
        return P_next, (sharpness(P), losses)
    P, (sharp, losses) = jax.lax.scan(block, P, length=steps // every)
    losses = jnp.vstack([losses.reshape(steps, -1), jax.vmap(mlp_loss)(P)])
    losses = losses[-last - 1:]  # (last + 1, starts)
    return (jnp.vstack([sharp, sharpness(P)]).T, losses[-1],
            jnp.mean(losses[1:] > losses[:-1], axis=0))

P0 = 0.5 * jax.random.normal(d2l.get_key(), (10, 25))  # Ten random starts
```

从十个共享的初始化 `P0` 出发，在 $\eta = 0.4$（$2/\eta = 5$）和 $\eta = 0.25$（$2/\eta = 8$）上运行 `gd_sharpness`，表中列出初始锐度与最终锐度、最终损失，以及后期步中损失上升所占的比例：

```{.python .input #optimization-intro-the-edge-of-stability-2}
%%tab pytorch, jax
runs = {eta: gd_sharpness(eta, P0) for eta in (0.4, 0.25)}
print('      start      |' + '|'.join(
    f'    eta {eta}, 2/eta = {2 / eta:.0f}     ' for eta in runs))
print('sharpness   loss |' + '|'.join([' sharpness    loss  rising '] * 2))
for i in range(len(P0)):
    print(f'{float(runs[0.4][0][i, 0]):9.2f} {float(mlp_loss(P0[i])):6.3f} |'
          + '|'.join(f' {float(s[i, -1]):9.2f} {float(l[i]):7.1e} '
                     f'{float(r[i]):6.0%} ' for s, l, r in runs.values()))
```

把按稳定性阈值归一化的锐度 $\lambda_{\max} / (2/\eta)$ 对全部 $20{,}000$ 步作图，可以看到两种学习率下，锐度都朝着位于 $1$ 的稳定性边界上升：

```{.python .input #gd-the-edge-of-stability-1}
%%tab pytorch, jax
curves = {rf'$\eta = {eta}$': eta / 2 * s for eta, (s, _, _) in runs.items()}
d2l.plot_curves(curves, 'step', r'sharpness$\,/\,(2/\eta)$',
                x=np.arange(0, 20001, 500), reference=1)
```

从完全相同的初始化出发，归一化锐度 $\lambda_{\max} / (2/\eta)$ 爬升到 $1$ 并在那里形成平台：$\eta = 0.4$ 的运行停在锐度 $\lambda_{\max} \approx 5.0$，而 $\eta = 0.25$ 的大多数运行爬到 $\lambda_{\max} \approx 8.0$。并非每一次运行都到得了那里：在 $\eta = 0.25$ 时，少数起点在锐度到达 $8$ 之前就已经拟合了数据，停在阈值的紧下方，并且下降时几乎没有损失上升的步。对于处在阈值 $2/\eta$ 上的运行，损失通常在大约 $50\%$ 的步上上升，因为迭代点沿最尖锐的特征向量振荡（$1 - \eta\lambda_{\max} \approx -1$），同时继续沿其余 $24$ 个更平坦的方向下降。每当 $\lambda_{\max}$ 短暂超过 $2/\eta$，沿最尖锐特征向量不断增大的振荡就会与损失的三阶导数耦合，诱发一个朝向更平坦区域的回复漂移（restoring drift），从而把 $\lambda_{\max}$ 稳定在 $2/\eta$ :cite:`Damian.Nichani.Lee.2023`。这种自稳定（self-stabilization）也解释了为什么在训练开始时把 $\eta$ 逐渐加大（*学习率预热*（learning-rate warmup），:numref:`sec_scheduler`）能把网络带进一个平坦得足以承受峰值学习率的区域 :cite:`Kalra.Barkeshli.2024`。

这个实验用的是全批量梯度下降，而本章其余部分用动量、Adam 和小批量来训练。稳定性边界在这三者下都仍然存在，只是阈值各不相同。系数为 $\beta$ 的重球动量（heavy-ball momentum）（:numref:`sec_momentum`）把稳定性极限从 $\eta\lambda_{\max} < 2$ 提高到 $\eta\lambda_{\max} < 2(1 + \beta)$，锐度也相应地停在 $2(1 + \beta)/\eta$ :cite:`Cohen.Kaur.Li.ea.2021`。Adam（:numref:`sec_adam`）把步长的每个坐标都除以它自己的梯度尺度，因此停下来的那个量，是经过同样重缩放之后的海森矩阵的锐度，即*预条件锐度*（preconditioned sharpness）。在 Adam 常用的动量系数 $\beta_1 = 0.9$ 下，它的阈值大约是 $38/\eta$ :cite:`Cohen.Ghorbani.Krishnan.ea.2022`。用小批量梯度时，锐度会在低于 $2/\eta$ 的地方停止上升，而且批量（batch）越小，停得越早。无论哪一种情形，更大的学习率都意味着更低的锐度上限，因此预热的论证可以带到我们从这里开始使用的优化器上。

## 牛顿法与预条件（Newton's Method and Preconditioning）
:label:`subsec_gd-preconditioning`

### 二阶步与牛顿法（Second-Order Steps and Newton's Method）
:label:`subsec_gd-newton`

为什么梯度下降在山谷 :eqref:`eq_opt-intro-valley` 上如此吃力？在 $(-5, -2)$ 处，负梯度 $(1, 8)$ 几乎笔直地指向陡壁的对面，而不是指向原点 $(0, 0)$。陡峭坐标 $x_2$ 要在一步内到达谷底，需要 $\eta = 1/4 = 0.25$，而平坦坐标 $x_1$ 需要 $\eta = 1/0.2 = 5$。

**牛顿法**（Newton's method）给每个方向配上它自己局部曲率的倒数，办法是最小化 $\mathbf{x}$ 附近的二阶泰勒近似：

$$f(\mathbf{x} + \boldsymbol{\epsilon}) \approx f(\mathbf{x}) + \boldsymbol{\epsilon}^\top \nabla f(\mathbf{x}) + \frac{1}{2} \boldsymbol{\epsilon}^\top \mathbf{H} \boldsymbol{\epsilon}.$$

把关于 $\boldsymbol{\epsilon}$ 的梯度取为零，就得到牛顿更新：

$$\mathbf{x} \leftarrow \mathbf{x} - \mathbf{H}^{-1} \nabla f(\mathbf{x}).$$

在任意正定二次函数上，二阶展开是精确的，无论条件数 $\kappa$ 是多少，一步牛顿法都能到达极小值。在一般光滑函数的正则局部极小值（regular local minimum）附近，牛顿法达到*二次收敛*（quadratic convergence），每一步把准确数字的位数翻倍（:numref:`sec_mdl-curvature-methods`）。

尽管这种局部收敛很快，精确的牛顿步对深度神经网络并不实用，原因有三：

1. **计算代价：** 即便用海森–向量积（Hessian–vector product）（:numref:`subsec_mdl-hvp`）来避免存储 $d \times d$ 的海森矩阵（$d = 10^9$ 时有 $10^{18}$ 个元素），迭代求解 $\mathbf{H}\boldsymbol{\epsilon} = -\nabla f(\mathbf{x})$ 每次参数更新仍需要几十次反向传播（backpropagation）。
2. **负曲率：** 因为 $\mathbf{H}$ 对所有临界点的作用是对称的，负特征值会把步的方向反过来，把迭代点往上坡赶向鞍点或局部极大值，除非用阻尼（damping）或绝对谱投影（absolute-spectrum projection）加以修改（:numref:`subsec_mdl-why-not-newton`）。
3. **对小批量噪声敏感：** 对接近零的有噪声曲率估计求逆，会灾难性地放大采样噪声（sampling noise）。

### 对角预条件（Diagonal Preconditioning）

与其对完整的海森矩阵求逆，实用的深度学习优化器保留二阶方法中负担得起的核心：用曲率的一份廉价估计，去重缩放每个坐标（或每一层的矩阵）。一般地，任何形如 $\mathbf{x} \leftarrow \mathbf{x} - \eta \mathbf{P}^{-1} \nabla f(\mathbf{x})$ 的更新都称为**预条件梯度下降**（preconditioned gradient descent），其中**预条件子**（preconditioner） $\mathbf{P}$ 降低 $\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}$ 的有效条件数。

最简单的选择是**对角预条件子**（diagonal preconditioner） $\mathbf{P} = \operatorname{diag}(\mathbf{H})$，它把梯度的每个坐标除以该坐标自己的二阶导数：

$$\mathbf{x} \leftarrow \mathbf{x} - \eta \, \textrm{diag}(\mathbf{H})^{-1} \nabla f(\mathbf{x}).$$
:eqlabel:`eq_gd-diag-precond`

在与坐标轴对齐（axis-aligned）的山谷上，$\operatorname{diag}(\mathbf{H}) = (0.2, 4)$，:eqref:`eq_gd-diag-precond` 使两个坐标每一步都按同一个因子 $1 - \eta$ 收缩，把有效条件数从 $\kappa = 20$ 降到 $1$。在 $\eta = 0.5$ 时，两个坐标都在仅仅 $7$ 步内降到各自初始值的 $1\%$ 以下（$0.5^7 \approx 0.0078$），而不是 $47$ 步：

```{.python .input #gd-preconditioning}
%%tab pytorch, jax
def precond_gd_2d(x1, x2, s1, s2, f_grad, eta):
    g1, g2 = f_grad(x1, x2)
    return x1 - eta * g1 / h1, x2 - eta * g2 / h2, 0, 0  # diag(H) = (h1, h2)

def steps_to_1pct(xs):  # First step with both coordinates within 1% of start
    return next(t for t, (x1, x2) in enumerate(xs)
                if abs(x1) <= 0.01 * 5 and abs(x2) <= 0.01 * 2)

plain = train_2d(gd_2d, valley_grad, steps=100, eta=2 / (h1 + h2))
precond = train_2d(precond_gd_2d, valley_grad, steps=10, eta=0.5)
print(f'steps to 1%: plain at its best rate {steps_to_1pct(plain)}, '
      f'preconditioned {steps_to_1pct(precond)}')
d2l.show_trace_2d(f_valley, precond)
```

在深度网络中，我们并不能直接得到 $\operatorname{diag}(\mathbf{H})$，主曲率方向也并不与坐标轴对齐（把山谷旋转 $45^\circ$ 会使 $\mathbf{H}$ 的对角元相等，从而使对角预条件失效；练习 :exref:`ex_gd-diagonal-preconditioning`）。后面几节分别处理这两个局限：Adam（:numref:`sec_adam`）用梯度的平方在线估计每个坐标的尺度，而动量（:numref:`sec_momentum`）与 Muon（:numref:`sec_muon`）则加速那些不与坐标轴对齐的方向上的进展。不过首先，我们要考察精确梯度被有噪声的小批量估计替换之后会发生什么（:numref:`sec_sgd`）。

## 小结

在海森特征值满足 $\lambda_{\min} \le \cdots \le \lambda_{\max}$ 的正定二次函数上，梯度下降稳定，当且仅当 $\eta < 2/\lambda_{\max}$；在最优常数步长 $\eta^\star = 2/(\lambda_{\min} + \lambda_{\max})$ 下达到相对精度 $\epsilon$，需要 $t \approx (\kappa/2)\log(1/\epsilon)$ 步，其中 $\kappa = \lambda_{\max}/\lambda_{\min}$ 是条件数。在高维非凸地形中，损失较高处的临界点主要是严格鞍点，梯度下降会沿负曲率特征向量逃出；激活平台则在很大程度上被现代的激活、归一化层和残差连接所避免。对任意 $L$-光滑目标，下降引理保证只要 $0 < \eta < 2/L$ 就单调下降；反过来，固定的学习率 $\eta$ 会使任何锐度超过 $2/\eta$ 的极小值失稳，而全批量的神经网络训练会逐步变锐，直到 $\lambda_{\max}$ 徘徊在这个*稳定性边界* $2/\eta$ 附近。用曲率预条件子重缩放梯度可以降低有效条件数，对角预条件则以 $O(d)$ 的内存消除与坐标轴对齐的病态性，这正是 :numref:`sec_adam` 中自适应逐坐标方法的动机。

## 练习

1. [code] **鞍点逃逸时间。** 考虑鞍面 $f(x, y) = x^2 - \mu y^2$，其中 $\mu > 0$（向下曲率 $2\mu$），并从 $(1, \delta)$ 出发、以学习率 $\eta$ 做梯度下降。
    1. 证明当 $\eta\mu$ 较小时，直到 $|y| \geq 1$ 的步数大约是 $\log(1/\delta)/(2\eta\mu)$。对 $\mu \in \{1, 0.01\}$，在 $\delta = 10^{-2}$、$\eta = 0.1$ 处数值验证这一估计，并与把曲率为 $2\mu$ 的正曲率坐标按因子 $\delta$ 缩小所需的步数相比较。
    1. 取 $\mu = 1$、$\delta = 0$，在每一次梯度计算上加上均值为零、标准差（standard deviation）为 $\sigma \in \{10^{-3}, 10^{-1}\}$ 的高斯噪声（Gaussian noise），并测量逃逸时间。把你的发现与 :numref:`subsec_opt-intro-saddles` 中测度为零的稳定流形这一结果调和起来。
   :exlabel:`ex_optimization-intro-saddle-escape-time`

1. [code] **学习率与锐度。** 一个两层标量线性网络在输入 $1$ 上预测 $ab$，平方损失（squared loss）为 $\ell(a, b) = \frac{1}{2}(ab - 1)^2$，因此双曲线（hyperbola） $ab = 1$ 上的每一点都是全局极小值（global minimizer）。
    1. 证明在 $ab = 1$ 上的极小值 $(a, b)$ 处，海森矩阵的最大特征值是 $\lambda_{\max} = a^2 + b^2$。哪些极小值最平坦？
    1. 从 $(a, b) = (4, 0.1)$ 出发，在 $\eta \in \{0.05, 0.1, 0.15, 0.2\}$ 上各跑 $200$ 步梯度下降，并把最终锐度 $\lambda_{\max}$ 与稳定性阈值 $2/\eta$ 比较。
   :exlabel:`ex_optimization-intro-learning-rate-sharpness`

1. **置换对称的极小值与非凸性。** ● 设 $\boldsymbol{\theta}^\star$ 是一个单隐藏层多层感知机（multilayer perceptron, MLP）的局部极小值，它有 $d \ge 2$ 个隐藏单元，且任意两个隐藏单元的传入权重（weight）都不相同。
    1. 证明置换这些隐藏单元会得到 $d!$ 个损失相同的不同参数向量，并证明：假如损失是凸的，它们的平均也会是一个全局极小值，并且等价于一个单隐藏单元网络。
    1. 对于 $\tanh$ 激活，指出每个隐藏单元的符号翻转对称（sign-flip symmetry），并写出由此得到的等价极小值个数。
   :exlabel:`ex_optimization-intro-permutation-symmetric-minima`

1. **对称随机矩阵的特征值。** ● 设 $\mathbf{M}$ 是 $k \times k$ 的对称随机矩阵，独立元素 $M_{ij} = M_{ji}$（$i \le j$）抽自对称分布 $p_{ij}(x) = p_{ij}(-x)$ :cite:`Wigner.1958`。
    1. 证明均匀抽取的 $\mathbf{M}$ 的一个特征值 $\lambda$ 满足 $P(\lambda > 0) = P(\lambda < 0)$，并用 $[-2\sigma, 2\sigma]$ 上的 Wigner 半圆律（Wigner's semicircle law），陈述 $\mathbf{M}/\sqrt{k}$ 的一次大型实现中负特征值的极限比例。
    1. 对 $k = 2$，其中 $M_{ii} \sim \mathcal{N}(0, 1)$、$M_{12} \sim \mathcal{N}(0, 1/2)$，计算两个特征值都为正的精确概率，并与相互独立的抛硬币估计 $2^{-2}$ 比较。
   :exlabel:`ex_optimization-intro-eigenvalues-symmetric-random-matrices`

1. **多步上的下降保证。** 设 $f$ 是 $L$-光滑的，并且下有界（bounded below）于 $f^\star$，从 $\mathbf{x}_0$ 出发以 $\eta = 1/L$ 运行梯度下降。
    1. 把 :eqref:`gd-guarantee` 对 $T$ 步求和，证明 $\min_{0 \le t < T} \|\nabla f(\mathbf{x}_t)\|^2 \le 2L\,(f(\mathbf{x}_0) - f^\star)/T$。这个界需要凸性（convexity）吗？
    1. 在从 $(-5, -2)$ 出发、$T = 100$ 的山谷上，把这个上界与迭代点实际达到的梯度范数（norm）平方相比较。
   :exlabel:`ex_gd-guarantee-long-run`

1. [code] **够得着的极小值，以及在稳定性边界之下运行。**
    1. 找出 $f(x) = x\cos(0.15\pi x)$ 在 $(-20, 30)$ 上的四个局部极小值，在每个点计算 $f''$ 和稳定性阈值 $2/f''$，并检验：从每个极小值偏离 $0.01$ 处初始化，分别以其阈值的 $0.9$ 倍和 $1.1$ 倍做梯度下降。
       :exlabel:`ex_gd-minima-within-reach`
    1. 在 :numref:`subsec_gd-edge-of-stability` 的 $25$ 参数网络上，先预测 `gd_sharpness(0.5, P0)` 的最终锐度，再运行它；然后对 $\eta = 0.1$ 测试 $50{,}000$ 步（$2/\eta = 20$），并解释为什么在到达 $2/\eta$ 之前就拟合了数据的那些运行仍然保持单调（`rising = 0%`）。
       :exlabel:`ex_gd-below-the-edge`

1. [code] **旋转之下的对角预条件，以及牛顿法的收敛阶。** ●
    1. 借助 $\mathbf{H}_\theta = \mathbf{R}_\theta \operatorname{diag}(0.2, 4)\mathbf{R}_\theta^\top$ 把山谷旋转角度 $\theta$。把对角预条件之后的海森矩阵 $\mathbf{D}^{-1/2}\mathbf{H}_\theta\mathbf{D}^{-1/2}$（其中 $\mathbf{D} = \operatorname{diag}(\mathbf{H}_\theta)$）的条件数写成 $\theta$ 的函数，并在 $\theta = 45^\circ$ 处数值验证：对角预条件归结为一次标量学习率的改变，且 $\kappa = 20$。
       :exlabel:`ex_gd-diagonal-preconditioning`
    1. 从 $x_0 = 10$ 出发，在 $f(x) = \cosh(0.5x)$ 上运行一维牛顿法 $x_{t+1} = x_t - f'(x_t)/f''(x_t)$，估计 $0$ 附近 $|x_{t+1}| \approx C|x_t|^p$ 中的局部收敛阶（convergence order） $p$，并从 $x - 2\tanh(0.5x)$ 的泰勒展开推出 $p = 3$。
       :exlabel:`ex_gd-newton-order`

[讨论](https://d2l.discourse.group/t/351)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9.1]{.kicker}

地形与梯度下降<br>**病态山谷 · 条件数 κ · 鞍点与平台 · 下降引理 · 稳定性边界 · 预条件**
:::
:::

::: {.slide title="梯度下降为何爬行，或突然发散（Why Gradient Descent Crawls or Suddenly Diverges）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **经验风险最小化（empirical risk minimization）：** 在高维（$d \gg 10^6$）中更新 $\mathbf{x} \leftarrow \mathbf{x} - \eta \nabla f(\mathbf{x})$，起支配作用的不是糟糕的局部极小值，而是三个几何性质：
- **1. 病态性（$\kappa = \lambda_{\max}/\lambda_{\min} \gg 1$）：** 很大的曲率比把稳定步长限制在 $\eta < 2/\lambda_{\max}$，并让平坦方向得不到足够的进展。
- **2. 高维鞍点与渐进锐化：** 高损失处的临界点压倒性地是鞍点，而锐度 $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ 会动态爬升，直到停在 $2/\eta$。
:::

::: {.col .fig .big}
@fig:ch09-opt-gd-obstacles
:::
:::
:::

::: {.slide title="二次山谷：曲率 0.2 与 4.0（The Quadratic Valley: Curvatures 0.2 and 4.0）"}
[二次模型]{.kicker}

::: {.cols .vc}
::: {.col}
考虑与坐标轴对齐的山谷 $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$，梯度为 $\nabla f(\mathbf{x}) = (0.2x_1, 4x_2)$，曲率为 $\lambda_1 = 0.2, \lambda_2 = 4.0$：

- **解耦的乘法更新：**
  $$x_i \leftarrow (1 - \lambda_i \eta)\, x_i$$
- **稳定性上界（$x_2$，$\lambda_2 = 4$）：** 要收缩，$|1 - 4\eta| < 1$ 要求 **$\eta < 0.5$**。
- **收敛速度（$x_1$，$\lambda_1 = 0.2$）：** 对任何稳定的 $\eta < 0.5$，平坦乘数满足 $1 - 0.2\eta > 0.9$，每一步消掉的 $x_1$ 误差不到 $10\%$。
:::

::: {.col .fig}
@-gd-multivariate-gradient-descent-4
:::
:::
:::

::: {.slide title="η = 0.45 时的动态：陡峭振荡与平坦爬行（Dynamics at η = 0.45: Steep Oscillation vs. Flat Creep）"}
[山谷轨迹]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $\eta = 0.45$（刚好低于稳定性上界 $2/\lambda_2 = 0.5$）时，两个坐标从 $(-5, -2)$ 出发，以相差极大的速率演化：
  - **陡壁（$x_2$）：** 乘数 $1 - 4(0.45) = -0.80$ 每一步都改变符号，越过谷底，同时每步幅度缩小 $20\%$。
  - **平坦谷底（$x_1$）：** 乘数 $1 - 0.2(0.45) = 0.91$ 单调爬行、不改变符号；$30$ 步之后，$x_1 \approx -5 \times 0.91^{30} \approx -0.30$。
- $(-5, -2)$ 处的负梯度 $(1, 8)$ 几乎笔直地指向陡壁对面，而不是指向原点。
:::

::: {.col .fig}
@!optimization-intro-an-ill-conditioned-valley
:::
:::
:::

::: {.slide title="平衡两条轴：最优步长 η* = 0.476（Balancing Both Axes: Optimal Step Size η* = 0.476）"}
[步长扫描]{.kicker}

::: {.cols .vc}
::: {.col}
- 收敛要求*两个*坐标都缩小到初始距离的 $1\%$ 以下：
  $$1 - \lambda_1 \eta^\star = -(1 - \lambda_2 \eta^\star)$$
- 解得 $\eta^\star = \frac{2}{\lambda_1 + \lambda_2} = \frac{2}{4.2} \approx 0.476$，此时两个乘数的绝对值都是 $0.905$，并在 **$47$ 步**内到达 $1\%$。
- **$\eta^\star$ 上方的陡崖：** 略降到 $\eta = 0.45$ 只多花 $2$ 步（$49$），而略升到 $\eta = 0.49$ 则使步数不止翻倍（$113$ 步）。
:::

::: {.col .fig}
@!optimization-intro-an-ill-conditioned-valley-1
:::
:::
:::

::: {.slide title="一般二次函数与条件数 κ（General Quadratics and the Condition Number κ）"}
[特征基分析]{.kicker}

::: {.cols .vc}
::: {.col}
- **解耦的特征模态（eigenmode）：** 对特征值满足 $0 < \lambda_{\min} \le \cdots \le \lambda_{\max}$ 的 $f(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top \mathbf{H}\mathbf{x}$，每个特征向量 $\mathbf{v}_i$ 独立地按 $(1 - \eta\lambda_i)^t$ 收缩。
- **全局稳定性上界：** 要让每个模态都收缩，需要 $|1 - \eta\lambda_i| < 1$，瓶颈在最尖锐的模态：**$\eta < 2/\lambda_{\max}$**。
- **条件数 $\kappa = \lambda_{\max}/\lambda_{\min}$：** 在 $\eta^\star = \frac{2}{\lambda_{\min} + \lambda_{\max}}$ 处，最坏情形的收缩是 $\frac{\kappa - 1}{\kappa + 1} \approx 1 - \frac{2}{\kappa}$，需要 **$t \approx \frac{\kappa}{2}\ln\frac{1}{\epsilon}$** 步。
:::

::: {.col .fig .big}
@fig:ch09-opt-gd-eigenmodes
:::
:::
:::

::: {.slide title="临界点：为什么高维中鞍点占主导（Critical Points: Why Saddle Points Dominate in High d）"}
[非凸几何]{.kicker}

::: {.cols .vc}
::: {.col}
在任一临界点（$\nabla f(\mathbf{x}) = \mathbf{0}$），海森矩阵 $\mathbf{H} = \nabla^2 f(\mathbf{x})$ 的特征值划分局部几何：

- **局部极小值（$\mathbf{H} \succ \mathbf{0}$）：** 全部 $d$ 个特征值严格为正。
- **局部极大值（$\mathbf{H} \prec \mathbf{0}$）：** 全部 $d$ 个特征值严格为负。
- **鞍点：** 正、负特征值都有（例如 $z = x^2 - y^2$）。
- **高损失极小值的组合稀少：** 若高损失处特征值的符号大致关于零对称，则全部 $d$ 个特征值同时为正的概率是 $\sim 2^{-d}$，因此高损失临界点压倒性地是**鞍点**。
:::

::: {.col .fig}
![](../img/mdl-opt-saddle.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="为什么严格鞍点困不住梯度下降（Why Strict Saddle Points Do Not Trap Gradient Descent）"}
[逃出鞍点]{.kicker}

::: {.cols .vc}
::: {.col}
- **沿不稳定模态的指数排斥：** 在负特征值为 $\lambda = -\mu < 0$ 的严格鞍点处，每一步梯度下降都放大任意位移 $c_t$：
  $$c_{t+1} = (1 + \eta\mu)\, c_t$$
- **零测度的稳定流形：** 随机初始化以概率 $1$ 具有非零的不稳定投影（Lee 等人，2016）。
- **对数逃逸时间：** 从初始偏移 $\delta > 0$ 逃到距离 $1$，只需要 $t \approx \frac{\ln(1/\delta)}{\eta\mu}$ 步——即便 $\delta = 0$，小批量噪声也会把迭代点踢下山脊。
:::

::: {.col .fig}
@fig:ch09-opt-gd-saddle-escape
:::
:::
:::

::: {.slide title="激活平台与离群–主体海森谱（Activation Plateaus vs. Outlier-Bulk Hessian Spectra）"}
[平台与神经谱]{.kicker}

::: {.cols .vc}
::: {.col}
- **激活平台：** 没有任何临界点时，饱和的非线性也会造成大片平坦区域——在 $f(x) = \tanh(x)$ 的 $x = 4$ 处，$f'(4) = 1 - \tanh^2(4) \approx 0.0013$，因此 $\eta = 1$ 的梯度下降仅仅从 $x = 4$ 爬到 $x = 2$ 就要 $370$ 步。
- **架构上的缓解：** 现代网络用修正线性单元（rectified linear unit, ReLU）与 GELU 激活、层归一化（layer normalization, LayerNorm）与批量归一化（batch normalization, BatchNorm），以及残差连接，来消除饱和平台。
- **经验海森谱：** 剩下的是严重的**病态性**：一大团靠近零的特征值主体，旁边是少数很大的正离群值，其最大者（**锐度** $\lambda_{\max}$）把学习率限制在 $\eta < 2/\lambda_{\max}$。
:::

::: {.col .fig}
![](../img/mdl-opt-tanh-flat.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="L-光滑性与下降引理（L-Smoothness and the Descent Lemma）"}
[非二次保证]{.kicker}

::: {.cols .vc}
::: {.col}
- **二次上界（$L$-光滑）：** 若处处 $\|\nabla^2 f(\mathbf{x})\|_2 \le L$，则 $f(\mathbf{x}+\boldsymbol{\epsilon}) \le f(\mathbf{x}) + \boldsymbol{\epsilon}^\top\nabla f(\mathbf{x}) + \frac{L}{2}\|\boldsymbol{\epsilon}\|^2$。
- **下降引理（$\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x})$）：**
  $$f(\mathbf{x} - \eta\nabla f(\mathbf{x})) \le f(\mathbf{x}) - \eta\Big(1 - \frac{\eta L}{2}\Big)\|\nabla f(\mathbf{x})\|^2$$
- **有保证的下降：** 每一个 $0 < \eta < 2/L$ 都使 $f$ 严格下降，单步下降的最大保证值 $\frac{\|\nabla f\|^2}{2L}$ 出现在 $\eta = 1/L$。
:::

::: {.col .fig}
@fig:ch09-opt-gd-descent-lemma
:::
:::
:::

::: {.slide title="学习率如何按锐度选择极小值（How the Learning Rate Selects Minima by Sharpness）"}
[极小值的线性稳定性]{.kicker}

::: {.cols .vc}
::: {.col}
- **曲率筛选：** 在曲率 $\lambda = f''(x^\star) > 0$ 的极小值 $x^\star$ 附近，一步把位移 $x - x^\star$ 乘以 $1 - \eta\lambda$：
  - **稳定（$\lambda < 2/\eta$）：** $|1 - \eta\lambda| < 1$，把迭代点吸进 $x^\star$。
  - **不稳定（$\lambda > 2/\eta$）：** $1 - \eta\lambda < -1$，把迭代点逐出该盆地（basin）。
- **在 $f(x) = x\cos(0.15\pi x)$ 上：** 当 $\eta = 0.5$（$2/\eta = 4$）时，深而锐的极小值（$f'' = 1.81$）和浅而平的极小值（$f'' = 0.98$）都是稳定的；把学习率提高到 $\eta = 2.0$（$2/\eta = 1$）会使深极小值失稳（$-2.62$），并迫使收敛到平坦的那个。
:::

::: {.col .fig .big}
@fig:ch09-opt-gd-sharpness-filter
:::
:::
:::

::: {.slide title="锐度筛选的现场演示：η = 0.5 与 η = 2.0（Sharpness Selection in Action: η = 0.5 vs. η = 2.0）"}
[实验演示]{.kicker}

::: {.cols .vc}
::: {.col}
- 从 $x_0 = 10$ 出发，在 $f(x) = x\cos(0.15\pi x)$ 上：
  - **$\eta = 0.5$（$2/\eta = 4 > 1.81$）：** 迅速收敛到 $x = 7.269$ 处更深、更锐的极小值。
  - **$\eta = 2.0$（$2/\eta = 1 < 1.81$）：** 深极小值是不稳定的（$1 - \eta f'' = -2.62$），于是迭代点被抛出深盆地，落在 $x = -1.83$ 附近更浅、更平的极小值（$f'' = 0.98 < 1$）。
- **要点：** 学习率 $\eta$ 按**曲率（$\lambda_{\max} \le 2/\eta$）**筛选解，而不是按损失的深度。
:::

::: {.col .fig}
@!gd-local-minima[out=2]
:::
:::

@!gd-local-minima[out=1]
:::

::: {.slide title="渐进锐化与稳定性边界（Progressive Sharpening and the Edge of Stability）"}
[神经网络的动态]{.kicker}

::: {.cols .vc}
::: {.col}
- 用全批量梯度下降训练的神经网络里，海森锐度 $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t))$ 并不是静止的——它随着损失下降而**稳步上升**（**渐进锐化**，Cohen 等人，2021）。
- 在一个拟合 $y = \sin(3x)$ 的 $25$ 参数 $\tanh$ 多层感知机上，我们对 $10$ 次随机初始化，每 $500$ 步计算精确的 $25 \times 25$ 海森矩阵：
  - 归一化锐度 $\frac{\lambda_{\max}}{2/\eta}$ 一直爬升，直到碰到 **$1.0$**（$\lambda_{\max} \approx 2/\eta$），并在此后的训练中停在那里形成平台。
:::

::: {.col .fig}
@!gd-the-edge-of-stability-1
:::
:::
:::

::: {.slide title="在稳定性边界上：非单调下降（At the Edge of Stability: Non-Monotonic Descent）" layout="tall-output"}
[在 2/η 处自稳定]{.kicker}

- **全部 $10$ 次随机初始化：** $\eta = 0.4$ 的运行停在锐度 $\lambda_{\max} \approx 5.0 = 2/0.4$；$\eta = 0.25$ 的大多数运行爬得更高，到达 $\lambda_{\max} \approx 8.0 = 2/0.25$（少数先拟合了数据并停在紧下方，上升步的比例为 $\approx 0\%$）。
- **为什么运行并不发散？** 一旦 $\lambda_{\max}$ 短暂超过 $2/\eta$，沿最尖锐特征向量不断增大的振荡（$1 - \eta\lambda_{\max} \approx -1$，使损失在 $\sim 50\%$ 的步上上升）会与损失的三阶导数耦合，把迭代点推向更平坦的区域（Damian 等人，2023）。

@!optimization-intro-the-edge-of-stability-2
:::

::: {.slide title="牛顿法，以及精确海森求逆为何失败（Newton's Method and Why Exact Hessian Inversion Fails）"}
[二阶优化]{.kicker}

::: {.cols .vc}
::: {.col}
- **牛顿步（$\mathbf{x} \leftarrow \mathbf{x} - \mathbf{H}^{-1}\nabla f(\mathbf{x})$）：** 把每个特征方向按 $1/\lambda_i$ 重缩放，使 $\kappa \to 1$，并在 $1$ 步内解出任意正定二次函数。
- **为什么精确牛顿步在深度学习中会失败：**
  1. **$O(d^2)$ 的存储与 $O(d^3)$ 的求逆：** 当 $d = 10^9$ 时，$\mathbf{H}$ 有 $10^{18}$ 个元素。
  2. **吸向鞍点：** 负特征值 $\lambda_i < 0$ 会翻转步的符号，把迭代点*往上坡*赶向鞍点或极大值。
  3. **噪声放大：** 对微小的有噪声曲率估计求逆，会使小批量方差爆炸。
:::

::: {.col .fig .big}
@fig:ch09-opt-gd-newton-hazards
:::
:::
:::

::: {.slide title="对角预条件：逐坐标重缩放（Diagonal Preconditioning: Rescaling Each Coordinate）"}
[负担得起的曲率缩放]{.kicker}

::: {.cols .vc}
::: {.col}
- **预条件梯度下降** $\mathbf{x} \leftarrow \mathbf{x} - \eta\mathbf{P}^{-1}\nabla f(\mathbf{x})$ 用一个廉价的 $O(d)$ 近似 $\mathbf{P}$ 代替 $\mathbf{H}$，以降低 $\mathbf{P}^{-1/2}\mathbf{H}\mathbf{P}^{-1/2}$ 的有效条件数。
- **对角预条件（$\mathbf{P} = \operatorname{diag}(\mathbf{H})$）：**
  $$x_i \leftarrow x_i - \eta\,\frac{\partial_i f(\mathbf{x})}{H_{ii}}$$
- 在我们这条与坐标轴对齐的山谷上（$\operatorname{diag}(\mathbf{H}) = (0.2, 4)$），两个坐标都按 $1 - \eta$ 收缩，使 $\kappa = 20 \to 1$，并在 $\eta = 0.5$ 时于 **$7$ 步**内达到 $1\%$ 误差（$0.5^7 \approx 0.0078$），而不是 $47$。

@!gd-preconditioning[out=1]
:::

::: {.col .fig .narrow}
@!gd-preconditioning[out=2]
:::
:::
:::

::: {.slide title="概念检查：条件、稳定性与锐度（Concept Check: Conditioning, Stability, and Sharpness）"}
[检查你的理解]{.kicker}

请为下面每种情形算出精确的数值答案：

1. **条件数与步数：** 一个二次目标的特征值从 $\lambda_{\min} = 0.05$ 排到 $\lambda_{\max} = 10$。最大稳定学习率 $\eta_{\max}$、条件数 $\kappa$，以及在 $\eta^\star$ 处达到 $\epsilon = e^{-4} \approx 1.8\%$ 误差的近似步数 $t \approx \frac{\kappa}{2}\ln(1/\epsilon)$ 各是多少？
2. **稳定性边界的预测：** 在这个 $25$ 参数的 $\tanh$ 网络上，若以 $\eta = 0.5$ 做全批量梯度下降，渐进锐化会停在哪个海森锐度 $\lambda_{\max}$？
3. **旋转山谷的陷阱：** 若把 $f(\mathbf{x}) = 0.1x_1^2 + 2x_2^2$ 旋转 $45^\circ$，旋转后海森矩阵的对角元 $H_{11}, H_{22}$ 是多少，对角预条件之后的条件数又是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$\eta_{\max} = 2/\lambda_{\max} = 0.2$**；**$\kappa = 10 / 0.05 = 200$**；以及 **$t \approx \frac{200}{2} \times 4 = 400$ 步**。
2. 锐度停在稳定性上界 **$\lambda_{\max} \approx 2/\eta = 2/0.5 = 4.0$**。
3. 在 $45^\circ$ 处，$H_{11} = H_{22} = \frac{0.2 + 4.0}{2} = 2.1$，二者相同。除以 $\operatorname{diag}(\mathbf{H})$ 只是把 $\eta$ 按 $1/2.1$ 重缩放，**$\kappa = 20$ 保持不变**，从而引出动量（§{sec_momentum}）和全矩阵预条件（§{sec_muon}）。
:::
:::

::: {.slide title="小结：地形、条件与梯度下降（Summary: Landscapes, Conditioning, and Gradient Descent）"}
[本节要点]{.kicker}

| 概念 / 现象 | 数学公式 | 缩放与稳定性行为 | 实践含义 |
| :--- | :--- | :--- | :--- |
| **二次稳定性上界** | $\eta < \frac{2}{\lambda_{\max}}$ | 若 $\eta\lambda_{\max} \ge 2$，最陡的特征向量变号并发散 | 最尖锐的海森离群值限制了全局学习率 |
| **条件数 $\kappa$** | $\kappa = \frac{\lambda_{\max}}{\lambda_{\min}} \ge 1$ | 在 $\eta^\star = \frac{2}{\lambda_{\min}+\lambda_{\max}}$ 处，达到精度 $\epsilon$ 的步数按 $t \approx \frac{\kappa}{2}\log\frac{1}{\epsilon}$ 增长 | 没有任何标量 $\eta$ 能加速病态山谷（$\kappa \gg 1$） |
| **严格鞍点的逃逸** | $c_{t+1} = (1 + \eta\mu)c_t$（$\lambda = -\mu < 0$） | 从随机初始化出发，在 $O(\frac{1}{\eta\mu}\log\frac{1}{\delta})$ 步内逃出 | 高维鞍点困不住梯度下降 |
| **$L$-光滑下降引理** | $\Delta f \le -\eta(1 - \frac{\eta L}{2})\|\nabla f\|^2$ | 当 $0 < \eta < 2/L$ 时严格下降；有保证的最优步长为 $\eta = 1/L$ | 在 $\|\nabla^2 f(\mathbf{x})\|_2 \le L$ 时，为单步进展给出上界 |
| **稳定性边界** | $\lambda_{\max}(\nabla^2 f(\mathbf{x}_t)) \to \frac{2}{\eta}$ | 渐进锐化停在 $2/\eta$，且步是非单调的 | 更大的 $\eta$ 选出更平坦的盆地；预热把训练带进平坦区域 |
| **对角预条件** | $\mathbf{x} \leftarrow \mathbf{x} - \eta\,\operatorname{diag}(\mathbf{H})^{-1}\nabla f(\mathbf{x})$ | 以 $O(d)$ 内存把与坐标轴对齐的 $\kappa$ 收到 $1$（$47 \to 7$ 步） | 这是 AdaGrad、RMSProp 与 Adam 中在线逐坐标缩放的由来 |
:::
