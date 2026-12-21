# 曲率方法：牛顿法、拟牛顿法与信赖域（Curvature Methods: Newton, Quasi-Newton, and Trust Regions）
:label:`sec_mdl-curvature-methods`

梯度下降（gradient descent）从不测量它所极小化的函数的曲率（curvature）；它只是承受这份曲率。最陡的方向给步长（step size）设上限，最平的方向随后只能爬行，而迭代次数随条件数（condition number） $\kappa$ 增长，加上动量（momentum）之后则随 $\sqrt\kappa$ 增长（:numref:`subsec_mdl-momentum-acceleration`）。在我们的贯穿例子 $\tfrac12(x_1^2 + 1000\,x_2^2)$ 上，这相当于梯度下降的 $6{,}908$ 步，或带动量的 $315$ 步。然而任何人都能一眼解出这个问题：把梯度（gradient）的每一个坐标除以它的曲率（$1$ 或 $1000$），一步就直接落到极小值上。当优化器（optimizer）把曲率计入，而不只是熬过它时，它能做到什么？

经典的答案是牛顿法（Newton's method），它比梯度下降早一个半世纪。在每一个迭代点（iterate）处，它给目标拟合一个二次近似（quadratic approximation），并直接跳到该二次函数的极小化点（minimizer）。本节考察这一步收敛得有多快、代价是什么、在何处失效，以及当二阶导数（second derivative）不可得时，仅凭梯度还能恢复多少曲率信息。在极小值附近，牛顿法快得惊人；然而对一个神经网络（neural network）来说，形成海森矩阵（Hessian）实在太贵，而在非凸（nonconvex）函数上，该方法被鞍点（saddle point）吸引的程度丝毫不亚于被极小值吸引。随后我们转向两种补救：拟牛顿法（quasi-Newton method），它从相继的梯度差重建曲率；以及信赖域（trust-region）方法，它把每一步限制在二次模型确实与函数相符的邻域（neighborhood）里。

训练深度网络时，这些经典方法远不如一阶优化器（first-order optimizer）常用，值得坦率说明原因。完整的海森矩阵大到无法形成，而小批量（minibatch）噪声会毁掉由梯度差建成的曲率估计。即便如此，底层想法仍在深度学习（deep learning）各处重现：Adam 的逐坐标缩放充当牛顿法逆海森矩阵的一个对角替身（:numref:`sec_mdl-adaptive-stochastic-methods`），而加到曲率矩阵上的阻尼（damping）扮演与信赖域相同的稳定角色。要记住的核心结果是牛顿法的二次收敛（quadratic convergence） :eqref:`eq_mdl-opt-newton-error`；拟牛顿法那一小节第一次阅读时尽可跳过。从 :numref:`sec_mdl-gradient-based-optimization`，我们沿用两样东西：回溯线搜索（backtracking line search）的 Armijo 条件（Armijo condition），以及测试函数 $\tfrac12 x^2 + \cos y$，它的鞍点曾使梯度下降停滞。

```{.python .input #mdl-curvature-methods-curvature-methods-newton-quasi-newton-and-trust-regions}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-curvature-methods-curvature-methods-newton-quasi-newton-and-trust-regions}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-curvature-methods-curvature-methods-newton-quasi-newton-and-trust-regions}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-curvature-methods-curvature-methods-newton-quasi-newton-and-trust-regions}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 牛顿法（Newton's Method）
:label:`subsec_mdl-why-not-newton`

梯度下降在当前点给 $f$ 建立一个线性近似（linear approximation）。因为线性函数没有极小值，算法无法自行选择步长，必须依赖外部的学习率（learning rate）。相比之下，二次近似只要向上弯曲，就有唯一的极小值，从而给出一步，其长度由局部几何自动设定。

### 牛顿步（The Newton Step）

牛顿法让局部曲率同时决定步的方向与长度（:numref:`subsec_gd-newton`）。记 $\mathbf{g}_k = \nabla f(\mathbf{x}_k)$，我们在 $\mathbf{x}_k$ 附近用位移（displacement） $\mathbf{p}$ 上的二阶泰勒展开（Taylor expansion）来近似 $f$：

$$
m_k(\mathbf{p}) = f(\mathbf{x}_k) + \mathbf{g}_k^\top \mathbf{p} + \tfrac12\, \mathbf{p}^\top \nabla^2 f(\mathbf{x}_k)\, \mathbf{p}.
$$
:eqlabel:`eq_mdl-opt-newton-model`

当海森矩阵 $\nabla^2 f(\mathbf{x}_k)$ 正定（positive definite）时，模型 $m_k$ 是一只严格凸（strictly convex）的碗，有唯一的极小化点，令 $\nabla m_k(\mathbf{p}) = \mathbf{g}_k + \nabla^2 f(\mathbf{x}_k)\,\mathbf{p} = \mathbf{0}$ 即可找到。对 $\mathbf{p}$ 求解并移到那里，就得到**牛顿法**：

$$
\mathbf{x}_{k+1} = \mathbf{x}_k - \big(\nabla^2 f(\mathbf{x}_k)\big)^{-1} \nabla f(\mathbf{x}_k).
$$
:eqlabel:`eq_mdl-opt-newton-step`

![在 $f(x) = \tfrac14 x^4 + \tfrac12 x^2$ 上从 $x_k = 1$ 出发的一步牛顿法。模型 $m_k$（虚线）在 $x_k$ 处与 $f$ 共享值、斜率（slope）与曲率，步 $p$ 移到模型的极小化点 $x_{k+1} = \tfrac12$。$f$ 的极小化点是 $x^\star = 0$。](../img/mdl-opt-newton-model.svg)
:label:`fig_mdl-opt-newton-model`

:numref:`fig_mdl-opt-newton-model` 在一维上展示了这样的一步。注意 :eqref:`eq_mdl-opt-newton-step` 里并不出现步长：逆海森矩阵按每个方向的曲率重新缩放它。更一般地，牛顿方向属于预条件（preconditioned）步 $\mathbf{d} = -\mathbf{P}^{-1}\nabla f$ 这一族，其中 $\mathbf{P}$ 是正定矩阵（这里 $\mathbf{P} = \nabla^2 f$）。每一个这样的方向都是下降方向（descent direction），因为 $\nabla f^\top \mathbf{d} = -\nabla f^\top \mathbf{P}^{-1}\nabla f < 0$。事实上，当步长按海森矩阵诱导的范数（norm）而不是欧氏范数（Euclidean norm）来度量时，牛顿方向不过就是最速下降（steepest descent）的方向（练习 :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`）。

在正定二次函数 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 上，泰勒模型是精确的，因此单独一步牛顿法立刻落到极小化点：$\mathbf{x}_1 = \mathbf{x}_0 - \mathbf{A}^{-1}\mathbf{A}\mathbf{x}_0 = \mathbf{0}$，无论条件数 $\kappa$ 是多少。原因比矩阵相消更深。牛顿法是**仿射不变**（affine-invariant）的，意思是它的轨迹不依赖于坐标的选取。在任何可逆线性换元 $\mathbf{x} = \mathbf{T}\mathbf{y}$ 之下，对 $f(\mathbf{T}\mathbf{y})$ 运行牛顿法，产生的恰好是 $f$ 的牛顿迭代点的像。相比之下，梯度下降在每一个非正交的 $\mathbf{T}$ 之下都会改变路径，而正交矩阵（orthogonal matrix）的标量倍数只是重新缩放有效步长（练习 :exref:`ex_mdl-gradient-based-optimization-newton-show-that-any`）。因为某个线性变换能把任何正定二次函数变成一只完美的球，条件数无法影响牛顿法。对牛顿法来说，一条长山谷不过是画在拉伸纸上的一只圆碗。

### 二次收敛（Quadratic Convergence）

对一般的非二次目标，泰勒模型只是局部近似，因此一步不再够用。留下来的是惊人的速度。一旦迭代点进入极小化点的一个邻域，牛顿法的收敛就比几何收敛（geometric convergence）快得多，而证明几乎只需要微积分基本定理（fundamental theorem of calculus）。令 $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$ 表示第 $k$ 次迭代的误差。

**命题（二次收敛）。** *设 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$，并设在 $\mathbf{x}^\star$ 周围的一个球上，海森矩阵满足 $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ 以及 $\|\nabla^2 f(\mathbf{x}) - \nabla^2 f(\mathbf{y})\| \le L_2\|\mathbf{x} - \mathbf{y}\|$。若 $\mathbf{x}_k$ 落在该球内，则*

$$
\|\mathbf{e}_{k+1}\| \;\le\; \frac{L_2}{2\mu}\, \|\mathbf{e}_k\|^2.
$$
:eqlabel:`eq_mdl-opt-newton-error`

**证明。** 简记 $\nabla^2 f_k = \nabla^2 f(\mathbf{x}_k)$。因为 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$，从牛顿更新中减去 $\mathbf{x}^\star$ 得到 $\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\big[\nabla^2 f_k\,\mathbf{e}_k - (\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star))\big]$。沿从 $\mathbf{x}^\star$ 到 $\mathbf{x}_k$ 的线段应用微积分基本定理，把梯度差表成 $\int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$，于是括号里的项变成 $\int_0^1 \big[\nabla^2 f_k - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$。由于 $\mathbf{x}_k$ 与 $\mathbf{x}^\star + t\mathbf{e}_k$ 相隔 $(1 - t)\mathbf{e}_k$，海森矩阵上的 Lipschitz 界给出这个积分的范数至多为 $\int_0^1 L_2(1 - t)\|\mathbf{e}_k\|^2\,dt = \tfrac{L_2}{2}\|\mathbf{e}_k\|^2$。再结合 $\|(\nabla^2 f_k)^{-1}\| \le 1/\mu$，证明完成。$\blacksquare$

要读出 :eqref:`eq_mdl-opt-newton-error` 意味着什么，把两边都乘以 $L_2/(2\mu)$：$\tfrac{L_2}{2\mu}\|\mathbf{e}_{k+1}\| \le \big(\tfrac{L_2}{2\mu}\|\mathbf{e}_k\|\big)^2$。缩放后的误差在每一步都被平方。若它从小于 $1$ 开始，就会单调缩小，并且此后每一个迭代点都留在球内。一旦它降到 $0.1$ 以下，就会跌到 $10^{-2}$、$10^{-4}$、$10^{-8}$，大约每迭代一次就把准确数字的位数翻倍。与此对照，我们贯穿例子上的梯度下降要大约 $1{,}150$ 步才多得一位数字。陷阱直接写在假设里：这个二次速率严格是局部的，在迭代点已经靠近 $\mathbf{x}^\star$ 之前，它什么也不保证。

远离 $\mathbf{x}^\star$ 时，即便海森矩阵正定，纯牛顿步也可能越过目标。标准的防护是**阻尼**：沿牛顿方向 $\mathbf{p}_k = -(\nabla^2 f(\mathbf{x}_k))^{-1}\mathbf{g}_k$ 按 $\mathbf{x}_k + \alpha_k\mathbf{p}_k$ 更新，并用回溯选取 $\alpha_k \le 1$，直到 Armijo 条件 $f(\mathbf{x}_k + \alpha\mathbf{p}_k) \le f(\mathbf{x}_k) + c\,\alpha\,\mathbf{g}_k^\top\mathbf{p}_k$ 成立（这是 :numref:`sec_mdl-gradient-based-optimization` 里 Armijo 法则的一般方向形式）。在海森矩阵正定的极小化点附近，只要 $c < \tfrac12$，全步 $\alpha = 1$ 就自动通过这项检验，因此二次收敛一旦启动，阻尼并不增加额外开销。

为了在代码里检验这些预测，我们使用 $d = 5$ 维、$n = 200$ 个合成样本（synthetic example）上的 $\ell_2$ 正则化（regularization）逻辑回归（logistic regression），

$$
f(\mathbf{w}) = \frac1n \sum_{i=1}^n \log\big(1 + \exp(-y_i\,\mathbf{x}_i^\top \mathbf{w})\big) + \frac{\nu}{2}\|\mathbf{w}\|^2,
\qquad \nu = 0.1,
$$

二值标签（binary label） $y_i = \pm 1$ 从一个逻辑模型（logistic model）抽样（我们用 $\nu$ 表示权重衰减（weight decay）系数，把 $\lambda$ 留给特征值（eigenvalue））。下面的设置单元还用 $4{,}000$ 步大小为 $\eta = 0.5$ 的梯度步算出一个参考最优（reference optimum） $\mathbf{w}^\star$，它安全地低于 $2/L$，因为这里 $L = \lambda_{\max}(\mathbf{X}^\top\mathbf{X})/(4n) + \nu$ 大约是 $0.4$（练习 :exref:`ex_mdl-gradient-based-optimization-smoothness-constants`）。

```{.python .input #mdl-gradient-based-optimization-newton-s-method-and-its-computational-cost-1}
rng = np.random.default_rng()
n, d, nu = 200, 5, 0.1
w_true = np.array([1.0, -2.0, 1.5, 0.0, 2.0])
X = rng.normal(size=(n, d))
y = np.where(rng.random(n) < 1 / (1 + np.exp(-X @ w_true)), 1.0, -1.0)

def loss(w, X, y, nu):
    return np.logaddexp(0, -y * (X @ w)).mean() + nu / 2 * (w @ w)

def grad_rows(w, X, y, nu):                   # row i: gradient of example i
    s = 1 / (1 + np.exp(y * (X @ w)))         # sigmoid(-y_i x_i^T w)
    return -(y * s)[:, None] * X + nu * w

w_star = np.zeros(d)
for _ in range(4000):                         # full-batch reference optimum
    w_star = w_star - 0.5 * grad_rows(w_star, X, y, nu).mean(axis=0)
```

我们现在可以直接检验两项预测。在我们的贯穿二次函数 $\mathrm{diag}(1, 1000)$ 上，单独一步牛顿法应当取代梯度下降在其最优固定步长下所需的 $\log 10^6/\log(1001/999) \approx 6{,}908$ 步（:numref:`subsec_mdl-momentum-acceleration`）。在非二次的逻辑损失（logistic loss）上，一旦局部阶段开始，梯度范数的指数应当大约每迭代一次就翻倍。

```{.python .input #gradient-based-optimization-newton}
A2 = np.diag([1.0, 1000.0])                   # the running example, kappa = 1000
x = np.array([1.0, 1.0])
x_new = x - np.linalg.solve(A2, A2 @ x)       # one Newton step
rate = (1000 - 1) / (1000 + 1)
print(f'Newton on the quadratic: |x_1| = {np.linalg.norm(x_new):.1e} after one step')
print(f'GD at the optimal step contracts by {rate:.4f}; it needs '
      f'{int(np.ceil(np.log(1e-6) / np.log(rate)))} steps for |x_k| <= 1e-6 |x_0|')
w = np.zeros(d)                               # Newton on the logistic loss
for it in range(6):
    s = 1 / (1 + np.exp(y * (X @ w)))
    g = grad_rows(w, X, y, nu).mean(axis=0)
    hess = (X * (s * (1 - s))[:, None]).T @ X / n + nu * np.eye(d)
    w = w - np.linalg.solve(hess, g)
    print(f'Newton iteration {it + 1}:  |grad| = {np.linalg.norm(g):.1e}')
print(f'max |w - w_star| = {np.abs(w - w_star).max():.1e}')
```

两项预测都成立。在二次函数上，单独一步牛顿法把误差驱到零，而最优固定步长的梯度下降每步只收缩 $0.998$，需要 $6{,}908$ 次迭代。在逻辑损失上，梯度范数从十分之几开始，到第五次迭代降到 $10^{-8}$ 以下，一旦变小，它的指数大约翻倍。仅仅六次迭代之后，牛顿迭代点与参考最优相符到大约 $10^{-15}$，与参考本身的精度相匹配。六次线性求解完成了 $4{,}000$ 步梯度步所做的事。

### 一步的代价（The Cost of a Step）

不幸的是，只比较迭代次数会美化牛顿法。海森矩阵含有 $d^2$ 个元素，求解 :eqref:`eq_mdl-opt-newton-step` 里的线性系统一般每步需要 $O(d^3)$ 次运算。对 $d = 5$ 这项代价可以忽略，但对一个即便只有 $10^8$ 个参数（parameter）的神经网络，海森矩阵有 $10^{16}$ 个元素，在第一步迈出之前就排除了精确的牛顿法（:numref:`subsec_gd-newton`）。实用的替代要么像下面的拟牛顿法那样从梯度近似海森矩阵，要么使用廉价的对角与结构化预条件子（preconditioner）（:numref:`sec_mdl-adaptive-stochastic-methods`）。

### 鞍点（Saddle Points）

计算代价并不是牛顿法唯一的缺点，也不是最有教益的那个。因为牛顿步求解 $\nabla m_k = \mathbf{0}$，它跳到二次模型的驻点（stationary point），无论该点是极小值、极大值还是鞍点。回到 :numref:`sec_mdl-gradient-based-optimization` 里的函数 $f(x, y) = \tfrac12 x^2 + \cos y$，它在原点有一个鞍点，在 $(0, \pi)$ 有极小值 $-1$，并从 $(0.5, 0.3)$ 出发。这里梯度是 $(0.5, -\sin 0.3) = (0.5, -0.296)$，而海森矩阵 $\mathrm{diag}(1, -\cos 0.3) = \mathrm{diag}(1, -0.955)$ 是不定（indefinite）的：曲面沿 $x$ 向上弯、沿 $y$ 向下弯。与大小为 $\eta = 1$ 的普通梯度步相比，牛顿步会把 $y$ 从这一点移向哪一边？

```{.python .input #mdl-gradient-based-optimization-newton-s-method-1}
def f_s(v):
    return 0.5 * v[0]**2 + np.cos(v[1])

def grad_s(v):
    return np.array([v[0], -np.sin(v[1])])

def hess_s(v):
    return np.diag([1.0, -np.cos(v[1])])

x_n = x_g = np.array([0.5, 0.3])
ys_n, ys_g = [], []
for _ in range(6):
    x_n = x_n - np.linalg.solve(hess_s(x_n), grad_s(x_n))    # Newton
    x_g = x_g - 1.0 * grad_s(x_g)                            # GD, eta = 1
    ys_n.append(x_n[1])
    ys_g.append(x_g[1])
print('Newton y:', np.array(ys_n[:3]), f'  f = {f_s(x_n):.4f}')
print('GD     y:', np.array(ys_g).round(4), f'  f = {f_s(x_g):.4f}')
```

牛顿法的第一步把 $x$ 送到 $0$，把 $y$ 送到 $0.3 - \tan 0.3 = -0.0093$；第二步把 $y$ 送到 $2.7 \times 10^{-7}$。我们看到的是牛顿法快速的局部收敛（这里甚至是三次的，因为 $y - \tan y \approx -y^3/3$），把迭代点径直驱进鞍点 $(0, 0)$，那里 $f = 1$。梯度下降把 $y$ 移向相反方向，经过 $0.60$、$1.16$、$2.07$、$2.95$、$3.140$ 和 $3.1416$，到达极小值 $(0, \pi)$，那里 $f = -1$。更丰富的模型却通向了更差的点。因为沿 $y$ 的曲率为负，二次模型的驻点是鞍点，而牛顿法看不见鞍点与极小值之间的差别。信赖域（:numref:`subsec_mdl-trust-region`）修补了这个缺陷。

## 拟牛顿法（Quasi-Newton Methods）

牛顿法需要显式的二阶导数。我们能否改从已经在计算的梯度里推断曲率？当梯度沿一步变化很快时，目标在该方向上必定有很大的曲率。记录这些变化的优化器，可以逐步拼出一份海森矩阵模型，而从不求值二阶导数。

### 割线法（The Secant Method）

在一维上这个想法是直接的：连接最后两个梯度的弦的斜率估计 $f''$，

$$
h_k = \frac{f'(x_k) - f'(x_{k-1})}{x_k - x_{k-1}},
\qquad
x_{k+1} = x_k - \frac{f'(x_k)}{h_k}.
$$

这就是**割线法**（secant method），不过是把 $f''(x_k)$ 换成梯度的有限差分（finite difference）的牛顿步。考虑 $f(x) = e^x - 2x$，其极小化点是 $\log 2 \approx 0.6931$，从 $x_0 = 0$ 与 $x_1 = 1$ 出发。第一个割线斜率是 $h_1 = (e - 2) - (1 - 2) = e - 1 \approx 1.718$，给出 $x_2 = 1 - (e - 2)/1.718 \approx 0.582$。从那里起，误差按 $1.1 \times 10^{-1}$、$1.6 \times 10^{-2}$、$9.3 \times 10^{-4}$、$7.7 \times 10^{-6}$ 和 $3.6 \times 10^{-9}$ 缩小。每一个误差大约是前两个误差乘积的一半（这一半的因子来自极小化点处的 $f'''/(2f'')$），因此正确数字的位数每步以趋近 $1.6$ 的因子增长。这比牛顿法的因子 $2$ 略慢，然而每一次迭代只需要一次梯度求值，并且不需要二阶导数。在一维二次函数 $\tfrac{\lambda}{2}x^2$ 上，割线斜率恰好等于 $\lambda$，从 $x_1$ 出发的一步直接落到极小化点。

在 $d$ 维中，类似的割线条件是单独一个向量方程，远不足以钉住一块 $d \times d$ 矩阵：一步只揭示沿一个方向的曲率。我们需要一条有原则的规则，来填补其余方向。

### BFGS 方法（BFGS）
:label:`subsec_mdl-quasi-newton`

一种**拟牛顿**方法维持对逆海森矩阵的一份近似 $\mathbf{M}_k$，并在每一步之后用观测到的梯度变化来更新它。从 $\mathbf{x}_k$ 移到 $\mathbf{x}_{k+1}$ 之后，我们记录割线对（secant pair）

$$
\mathbf s_k=\mathbf x_{k+1}-\mathbf x_k,
\qquad
\mathbf y_k=\nabla f(\mathbf x_{k+1})-\nabla f(\mathbf x_k).
$$

在二次函数 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 上，梯度差满足 $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$，因此真正的逆海森矩阵把 $\mathbf{y}_k$ 映回 $\mathbf{s}_k$。我们要求更新后的近似 $\mathbf{M}_{k+1}$ 服从同一条**割线方程**（secant equation）：

$$
\mathbf{M}_{k+1}\,\mathbf{y}_k = \mathbf{s}_k .
$$
:eqlabel:`eq_mdl-opt-secant`

在满足 :eqref:`eq_mdl-opt-secant` 的全部对称矩阵之中，**BFGS**（以 Broyden、Fletcher、Goldfarb 与 Shanno 命名）选取在一种适当加权的 Frobenius 范数（Frobenius norm）下最接近先前估计 $\mathbf{M}_k$ 的那一块：

$$
\mathbf{M}_{k+1}
=(\mathbf{I}-\gamma_k\mathbf s_k\mathbf y_k^\top)\,\mathbf{M}_k\,
 (\mathbf{I}-\gamma_k\mathbf y_k\mathbf s_k^\top)
 +\gamma_k\mathbf s_k\mathbf s_k^\top,
\qquad
\gamma_k=\frac{1}{\mathbf y_k^\top\mathbf s_k}.
$$
:eqlabel:`eq_mdl-opt-bfgs`

即便不推导 :eqref:`eq_mdl-opt-bfgs`，我们也能读出它如何工作（为清晰起见，去掉这一对上的指标 $k$）。右因子 $\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top$ 把 $\mathbf{y}$ 送到零，因为 $\gamma\,\mathbf{s}^\top\mathbf{y} = 1$，同时让每一个与 $\mathbf{s}$ 正交（orthogonal）的向量保持不动。因此第一项抹去 $\mathbf{M}_k$ 先前沿 $\mathbf{y}$ 的预测，第二项写入新的观测：$\mathbf{M}_{k+1}\mathbf{y} = \gamma\,\mathbf{s}\,(\mathbf{s}^\top\mathbf{y}) = \mathbf{s}$，满足割线方程。

同样重要的是，该更新保持正定性，从而保证下一个搜索方向 $-\mathbf{M}_{k+1}\nabla f(\mathbf{x}_{k+1})$ 仍是下降方向。对任何非零向量 $\mathbf{z}$，令 $\mathbf{w} = (\mathbf{I} - \gamma\mathbf{y}\mathbf{s}^\top)\mathbf{z}$，于是 $\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + \gamma(\mathbf{s}^\top\mathbf{z})^2$。当 $\mathbf{M}_k \succ 0$ 且 $\gamma > 0$ 时，两项都非负，并且不能同时消失：$\mathbf{w} = \mathbf{0}$ 迫使 $\mathbf{z} = \gamma(\mathbf{s}^\top\mathbf{z})\,\mathbf{y}$，而这要求 $\mathbf{s}^\top\mathbf{z} \neq 0$。要求 $\gamma > 0$ 就是**曲率条件**（curvature condition） $\mathbf{y}_k^\top\mathbf{s}_k > 0$，意思是方向斜率沿这一步增大了。它在任何严格凸目标上自动成立；在一般目标上，线搜索（line search）通过称为 Wolfe 条件（Wolfe condition）的第二项检验来强制它 :cite:`Nocedal.Wright.2006`。

割线对重建真正的曲率有多快？让我们在二维二次函数 $\mathrm{diag}(1, 10)$ 上从 $(1, 1)$ 运行 BFGS，以 $\mathbf{M}_0 = \mathbf{I}$ 开始，并使用精确线搜索（exact line search） $\alpha = -\mathbf{g}^\top\mathbf{p}/(\mathbf{p}^\top\mathbf{A}\mathbf{p})$，在每一步之后检查 $\mathbf{x}$ 与 $\mathbf{M}$。

```{.python .input #mdl-gradient-based-optimization-bfgs-1}
def bfgs_update(M, s, y):
    gamma = 1.0 / (y @ s)
    V = np.eye(len(s)) - gamma * np.outer(s, y)
    return V @ M @ V.T + gamma * np.outer(s, s)

A = np.diag([1.0, 10.0])
x, M = np.array([1.0, 1.0]), np.eye(2)
for k in range(2):
    g = A @ x
    p = -M @ g
    alpha = -(g @ p) / (p @ A @ p)            # exact line search
    s = alpha * p
    M = bfgs_update(M, s, A @ s)              # y = A s on a quadratic
    x = x + s
    print(f'step {k + 1}: x = {x.round(4)},  M = {M.round(4).tolist()}')
print(f'A^-1 = {np.linalg.inv(A).tolist()},  '
      f'max |M_2 - A^-1| = {np.abs(M - np.linalg.inv(A)).max():.0e}')
```

单独一步之后，$\mathbf{M}_1 \approx \mathrm{diag}(1.009, 0.100)$ 已经在它刚刚探测过的陡方向上接近 $\mathbf{A}^{-1}$。第二步之后，$\mathbf{M}_2 = \mathbf{A}^{-1}$ 精确到浮点舍入，并且 $\mathbf{x}_2 = \mathbf{0}$。这种二维行为干净地推广：在任何带精确线搜索的 $d$ 维正定二次函数上，每一条割线方程在后续更新之后仍然满足，并且各步彼此 $\mathbf{A}$-共轭（$\mathbf{A}$-conjugate）（对 $i \neq j$ 有 $\mathbf{s}_i^\top\mathbf{A}\mathbf{s}_j = 0$）。$d$ 步之后，$\mathbf{M}_d\mathbf{A} = \mathbf{I}$，BFGS 到达精确的极小化点（练习 :exref:`ex_mdl-gradient-based-optimization-bfgs-quadratic`）。

然而，有限终止（finite termination）专门对带精确线搜索的二次函数成立，不应被当成一般保证。在非二次目标上，线搜索是不精确的，真正的海森矩阵逐步变化，而随机梯度会污染 $\mathbf{y}_k$：两个小批量梯度之差常常由采样噪声（sampling noise）而不是曲率主导。此外，完整的 BFGS 存储一块稠密（dense）的 $d \times d$ 矩阵。**L-BFGS** 通过只保留最近的 $m$ 个割线对，并在 $O(md)$ 的时间与内存里应用所得的逆海森近似（一块缩放的单位矩阵（identity matrix）加上秩（rank）至多为 $2m$ 的校正），避开那项内存代价 :cite:`Liu.Nocedal.1989`。它在确定性（deterministic）的中等规模问题上工作得很好，尽管当新鲜的小批量噪声使梯度差变得不可靠时，它仍然别扭。

## 信赖域（Trust Regions）
:label:`subsec_mdl-trust-region`

牛顿法在 $(0.5, 0.3)$ 处走偏，是因为它在整个空间上都信任它的局部二次模型。那个模型由单独一点处的导数建成，只在附近准确反映 $f$。信赖域方法把这一限度当真：它保留全部曲率信息，包括负曲率方向，而改为把步限制在模型可以信赖的区域里。

### 子问题（The Subproblem）

在 $(0.5, 0.3)$ 处，$\tfrac12 x^2 + \cos y$ 的二次模型沿 $y$ 的曲率是 $-0.955$。因为它向下弯曲且没有下界，去求它的无约束极小值没有意义。**信赖域方法**改为在半径为 $\Delta_k$ 的球内极小化二次模型，该半径表示我们认为近似成立到多远：

$$
\min_{\|\mathbf p\|\le\Delta_k}
 m_k(\mathbf p)
 =f(\mathbf x_k)+\nabla f(\mathbf x_k)^\top\mathbf p
  +\tfrac12\mathbf p^\top \mathbf{B}_k\mathbf p.
$$
:eqlabel:`eq_mdl-opt-trust-region`

这里 $\mathbf{B}_k$ 要么是精确的海森矩阵，要么是对它的对称近似。把 $\mathbf{p}$ 限制在一个闭球（closed ball）上，保证即便 $\mathbf{B}_k$ 有负特征值，极小化点也存在，因为任何连续函数都在紧集（compact set）上取得极小值。更好的是，这个约束问题的精确解有干净的刻画。

**命题（子问题的解）。** *满足 $\|\mathbf{p}\| \le \Delta$ 的步 $\mathbf{p}$ 求解 :eqref:`eq_mdl-opt-trust-region`，当且仅当存在 $\tau \ge 0$ 使得*

$$
(\mathbf{B} + \tau\mathbf{I})\,\mathbf{p} = -\mathbf{g},
\qquad \mathbf{B} + \tau\mathbf{I} \succeq \mathbf{0},
\qquad \tau\,(\Delta - \|\mathbf{p}\|) = 0.
$$

这一结果是 :citet:`Nocedal.Wright.2006` 的定理 4.1；练习 :exref:`ex_mdl-gradient-based-optimization-trust-region-saddle` 证明这些条件的充分性。几何上，信赖域给 $\mathbf{B}$ 的每一个特征值加上一个均匀移位 $\tau$，刚好足以使移位后的二次函数变凸。出现两种情形。当 $\mathbf{B}$ 正定、并且无约束牛顿步已经落在球内时，我们有 $\tau = 0$，直接取牛顿步。否则解落在边界 $\|\mathbf{p}\| = \Delta$ 上，而 $\tau$ 是标量方程 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ 在 $\tau > -\lambda_{\min}(\mathbf{B})$ 上的根，其中左边随 $\tau$ 增大而严格减小。

这条标量方程只有在退化的*困难情形*（hard case）下才没有根：当 $\mathbf{g}$ 与 $\mathbf{B}$ 最小特征值所对应的特征向量（eigenvector）正交时（练习 :exref:`ex_mdl-gradient-based-optimization-trust-region-saddle` 的 d 部分探讨这一点）。正如我们将在 :numref:`sec_mdl-constrained-optimization-duality` 看到的，移位 $\tau$ 不过就是强制约束 $\tfrac12\|\mathbf{p}\|^2 \le \tfrac12\Delta^2$ 的拉格朗日乘子（Lagrange multiplier）。

在迭代之间，半径 $\Delta_k$ 按模型预测 $f$ 实际下降的准确程度来调整。求解 :eqref:`eq_mdl-opt-trust-region` 之后，我们形成实际下降与预测下降之比：

$$
r_k=
\frac{f(\mathbf x_k)-f(\mathbf x_k+\mathbf p_k)}
     {m_k(\mathbf 0)-m_k(\mathbf p_k)}.
$$
:eqlabel:`eq_mdl-opt-trust-ratio`

接近 $1$ 的比值表明二次模型与目标吻合得很好。在下面的实现里，只要 $r_k > 0.1$ 我们就接受这一步。独立地，只要 $r_k < \tfrac14$，我们就把半径缩到 $\Delta \leftarrow \Delta/4$；而当 $r_k > \tfrac34$ 并且这一步碰到边界 $\|\mathbf{p}_k\| = \Delta_k$ 时，我们把它加倍。

### 鞍点处的信赖域步（The Trust-Region Step at a Saddle）

让我们用手在 $(0.5, 0.3)$ 处以 $\Delta = 0.5$ 算出一步信赖域。在这一点 $\mathbf{g} = (0.5, -0.296)$ 且 $\mathbf{B} = \mathrm{diag}(1, -0.955)$。要使 $\mathbf{B} + \tau\mathbf{I}$ 半正定（positive semidefinite），需要 $\tau \ge 0.955$，因此 $\tau = 0$ 不可能，步必须落在球的边界上。最优性系统给出 $(1 + \tau)p_1 = -0.5$ 与 $(\tau - 0.955)p_2 = 0.296$，并受 $p_1^2 + p_2^2 = 0.25$ 约束，其解是 $\tau \approx 1.60$ 与 $\mathbf{p} \approx (-0.19, 0.46)$。移到 $(0.31, 0.76)$ 把 $f$ 从 $1.080$ 降到 $0.771$。因为模型预测下降 $0.316$，而实际下降是 $0.309$，比值是 $r = 0.98$，因此这一步被接受，半径加倍。关键在于，信赖域步沿模型下降的负曲率方向*离开*鞍点，而无约束牛顿步 $(-0.5, -0.31)$ 径直朝它走去。

要看这个子问题的解在若干次迭代上通向何处，我们先实现 `tr_step(g, B, Delta)`：当 $\mathbf{B} \succ \mathbf{0}$ 且 $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$ 时返回无约束牛顿步，否则对 $\tau$ 做二分（bisection），直到 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$：

```{.python .input #mdl-gradient-based-optimization-the-trust-region-step-at-a-saddle-1}
def tr_step(g, B, Delta):
    """Minimize g p + p B p / 2 over |p| <= Delta; return (p, tau)."""
    eig_min = np.linalg.eigvalsh(B).min()
    if eig_min > 0 and np.linalg.norm(np.linalg.solve(B, -g)) <= Delta:
        return np.linalg.solve(B, -g), 0.0     # Newton step fits: tau = 0
    lo = hi = max(0.0, -eig_min)
    hi += 1e3
    for _ in range(100):                       # bisection for |p(tau)| = Delta
        tau = (lo + hi) / 2
        p = np.linalg.solve(B + tau * np.eye(len(g)), -g)
        lo, hi = (tau, hi) if np.linalg.norm(p) > Delta else (lo, tau)
    return p, tau
```

从 $\mathbf{x} = (0.5, 0.3)$、$\Delta = 0.5$ 出发，我们现在在 $f_s$ 上运行六次信赖域迭代，在每一步印出迭代点、目标值、步范数 $\|\mathbf{p}\|$、移位 $\tau$、吻合比（agreement ratio） $r$ 以及半径 $\Delta$：

```{.python .input #mdl-gradient-based-optimization-the-trust-region-step-at-a-saddle-2}
x, Delta = np.array([0.5, 0.3]), 0.5
print(' k        x            f      |p|    tau      r  Delta')
for k in range(6):
    g, B = grad_s(x), hess_s(x)
    p, tau = tr_step(g, B, Delta)
    r = (f_s(x) - f_s(x + p)) / -(g @ p + 0.5 * p @ B @ p)
    print(f'{k:2d} ({x[0]:6.3f},{x[1]:6.3f}) {f_s(x):7.4f} '
          f'{np.linalg.norm(p):6.3f} {tau:6.3f} {r:6.2f} {Delta:5.2f}')
    if r > 0.1:                                # accept the step
        x = x + p
    if r < 0.25:
        Delta /= 4                             # poor prediction: shrink
    elif r > 0.75 and np.linalg.norm(p) > 0.99 * Delta:
        Delta *= 2                             # good, and on the boundary
print(f'final x = ({x[0]:.4f}, {x[1]:.4f}),  f = {f_s(x):.4f}')
```

第一行与我们的手算相符。半径从 $0.5$ 加倍到 $1$，再加倍到 $2$，而第三步（比值为 $0.41$）被接受但不改变半径。到第三个迭代点 $(0.18, 1.75)$，算法已经进入海森矩阵正定的吸引盆（basin）。从下一个迭代点起，无约束牛顿步以 $\tau = 0$ 落在信赖域球内，因此该方法无缝地变成牛顿法，并以二次速率收敛到极小值 $(0, \pi)$，那里 $f = -1$。六次迭代就够了；:numref:`fig_mdl-opt-trust-region-saddle` 对照两条轨迹。

![在 $\tfrac12 x^2 + \cos y$ 上从 $(0.5,0.3)$ 出发的牛顿法与信赖域方法，那里海森矩阵是 $\mathrm{diag}(1,-0.96)$。(a) 局部二次模型形成一张鞍面：牛顿步移到它的驻点，而在半径 $\Delta = 0.5$ 的球上极小化该模型，则沿负曲率方向离开鞍点。(b) 牛顿法以二次速率收敛到鞍点 $(0,0)$，那里 $f = 1$，而信赖域方法（以其初始半径示出）在半径经 $0.5, 1, 2$ 扩张的过程中，六步到达极小值 $(0,\pi)$，那里 $f = -1$。](../img/mdl-opt-trust-region-saddle.svg)
:label:`fig_mdl-opt-trust-region-saddle`

精确求解信赖域子问题，需要对每一个试探的 $\tau$ 值分解 $\mathbf{B}_k + \tau\mathbf{I}$。大规模实现改为用海森–向量积（Hessian-vector product）近似求解它，每一次的代价大约与一次梯度求值相同（:numref:`sec_mdl-matrix-calculus-autodiff`）。即便有这项加速，BFGS 与信赖域方法都不能在大型、带噪声的深度学习目标上取代随机梯度下降（stochastic gradient descent, SGD）。

$\tfrac12 x^2 + \cos y$ 的鞍点现在已经绊倒了两个优化器：梯度下降从直线 $y = 0$ 上的起点在它那里停滞，牛顿法则从一个一般的起点径直跑进它。信赖域能够逃出，但只靠把每一个局部模型对照真正的目标来检查。然而有一大类函数并不需要这些预防：没有鞍点、没有虚假吸引盆、并且每一个驻点都是全局极小值（global minimum）的函数。识别那些函数是 :numref:`sec_mdl-convexity` 的主题。

## 小结

牛顿法在每一个迭代点极小化 $f$ 的一个局部二次模型。它无论条件数如何，都用一步求解任何正定二次函数；在海森矩阵正定且 Lipschitz 连续（Lipschitz-continuous）的极小化点附近，它在每一次迭代把误差平方。这份速度带着两个障碍：每一步需要 $O(d^2)$ 的内存与 $O(d^3)$ 的运算，远超神经网络所能负担；并且无约束步被鞍点吸引的程度丝毫不亚于被极小值吸引。BFGS 通过从过去的步差与梯度差重建逆海森矩阵，避开显式的二阶导数，并在 $d$ 维二次函数上用 $d$ 步把它完全恢复。信赖域方法通过把每一步限制在一个球内、比较 $f$ 的预测下降与实际下降、并据此扩张或收缩该球，使任何二次模型都可以安全使用。

## 练习

1. **重参数化与预条件（Reparametrization and preconditioning）。** 设 $\mathbf{T}$ 是可逆矩阵，且 $h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$，从而 $\mathbf{x} = \mathbf{T}\mathbf{y}$ 是一次坐标变换（change of coordinates）。
    1. 用 $f$ 的导数表出 $\nabla h$ 与 $\nabla^2 h$。证明：对 $h$ 从 $\mathbf{y}_0 = \mathbf{T}^{-1}\mathbf{x}_0$ 出发的牛顿迭代点 :eqref:`eq_mdl-opt-newton-step` 满足 $\mathbf{y}_k = \mathbf{T}^{-1}\mathbf{x}_k$，其中 $\mathbf{x}_k$ 是对 $f$ 的牛顿迭代点。
    1. 对 $h$ 以步长 $\eta$ 运行梯度下降，并用 $\mathbf{x}_k = \mathbf{T}\mathbf{y}_k$ 把每一个迭代点映回去。证明映回后的迭代点遵循 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \mathbf{P}^{-1} \nabla f(\mathbf{x}_k)$，其中 $\mathbf{P}$ 是正定矩阵，并求出 $\mathbf{P}$。由问题 :exref:`ex_mdl-gradient-based-optimization-show-that-is-de`b，这个方向是范数 $\|\cdot\|_{\mathbf{P}}$ 下的最速方向。在坐标 $\mathbf{y}$ 里，$\|\mathbf{x}\|_{\mathbf{P}}$ 是什么？
    1. 对 $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top \mathbf{A}\,\mathbf{x}$，其中 $\mathbf{A} = \mathrm{diag}(1, 1000)$，即牛顿小节里 $\kappa = 1000$ 的二次函数，找出一个对角的 $\mathbf{T}$，使得对 $h$ 以 $\eta = 1$ 做梯度下降一步到达极小化点。对一般的正定 $\mathbf{A}$，构造这样的 $\mathbf{T}$ 需要什么？
   :exlabel:`ex_mdl-gradient-based-optimization-newton-show-that-any`

1. [code] **二次函数上的 BFGS（BFGS on a quadratic）。** ● 设 $f(\mathbf{x}) = \tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x} - \mathbf{b}^\top\mathbf{x}$，其中 $\mathbf{A}$ 正定，并从 $\mathbf{M}_0 = \mathbf{I}$ 出发、以精确线搜索运行 BFGS :eqref:`eq_mdl-opt-bfgs`。
    1. 证明沿 $\mathbf{p}_k$ 的精确线搜索给出 $\nabla f(\mathbf{x}_{k+1})^\top\mathbf{p}_k = 0$，并且 $\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$。
    1. 证明遗传性质（hereditary property）：若对所有 $j < k$ 有 $\mathbf{M}_k\mathbf{y}_j = \mathbf{s}_j$，并且步 $\mathbf{s}_0, \ldots, \mathbf{s}_{k-1}$、$\mathbf{s}_k$ 是 $\mathbf{A}$-共轭的，则对所有 $j \le k$ 有 $\mathbf{M}_{k+1}\mathbf{y}_j = \mathbf{s}_j$。（提示：对 $j < k$ 有 $\mathbf{s}_j^\top\mathbf{y}_k = \mathbf{s}_j^\top\mathbf{A}\mathbf{s}_k = 0$。）由此得出：在 $d$ 个线性无关（linearly independent）的步之后，$\mathbf{M}_d\mathbf{A} = \mathbf{I}$。
    1. 在 $d = 6$ 维上运行正文的 BFGS 循环，对象是一块特征值从 $1$ 到 $1000$ 的随机旋转二次函数。在每一步之后印出 $\max_{j \le k}\|\mathbf{M}_{k+1}\mathbf{y}_j - \mathbf{s}_j\|$，确认它停留在舍入水平，并且 $\mathbf{M}_6 = \mathbf{A}^{-1}$。在同样六次梯度之后，处于其最佳固定步长的梯度下降离极小化点有多远？
    1. 对称秩一更新（symmetric rank-one update） $\mathbf{M}_{k+1} = \mathbf{M}_k + \frac{(\mathbf{s} - \mathbf{M}_k\mathbf{y})(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top}{(\mathbf{s} - \mathbf{M}_k\mathbf{y})^\top\mathbf{y}}$ 也满足割线方程。用一个 $2 \times 2$ 的例子说明，即便 $\mathbf{y}^\top\mathbf{s} > 0$，它也不必保持正定，并说出正文里的两项检验中哪一项对它失败。
   :exlabel:`ex_mdl-gradient-based-optimization-bfgs-quadratic`

1. [code] **鞍点处的信赖域（Trust region at a saddle）。** ● 考虑模型 $m(\mathbf{p}) = \mathbf{g}^\top\mathbf{p} + \tfrac12\mathbf{p}^\top\mathbf{B}\mathbf{p}$，其中 $\mathbf{B} = \mathrm{diag}(1, -1)$ 且 $\mathbf{g} = (\tfrac12, -\tfrac{3}{10})$。
    1. 证明 $m$ 在 $\mathbb{R}^2$ 上下方无界，并且牛顿点 $-\mathbf{B}^{-1}\mathbf{g} = (-\tfrac12, -\tfrac{3}{10})$ 是 $m$ 的鞍点，而不是极小值。
    1. 证明子问题命题的条件是充分的：若 $(\mathbf{B} + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}$，并且 $\tau \ge 0$、$\mathbf{B} + \tau\mathbf{I} \succeq \mathbf{0}$、$\tau(\Delta - \|\mathbf{p}\|) = 0$，则每一个 $\|\mathbf{q}\| \le \Delta$ 都满足 $m(\mathbf{q}) \ge m(\mathbf{p}) + \tfrac{\tau}{2}(\|\mathbf{p}\|^2 - \|\mathbf{q}\|^2) \ge m(\mathbf{p})$。（提示：在 $\mathbf{p}$ 附近展开 $m(\mathbf{q}) - m(\mathbf{p})$，并使用 $\mathbf{g} = -(\mathbf{B} + \tau\mathbf{I})\mathbf{p}$。）
    1. 对 $\Delta = \tfrac12$，通过对 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$ 做二分求出 $\tau \ge 1$（答案是 $\tau \approx 1.65$，$\mathbf{p} \approx (-0.19, 0.46)$），并检查这一步增大带负曲率的坐标，而牛顿步减小它。
    1. 把 $\mathbf{g}$ 换成 $(\tfrac12, 0)$。证明对所有 $\tau > 1$ 有 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \tfrac12/(1 + \tau) \le \tfrac14$，因此边界方程没有满足 $\tau > 1$ 的解。直接求出球上的极小化点（它们有 $\tau = 1$ 与 $p_2 = \pm\sqrt{\Delta^2 - p_1^2}$），并用一句话说明：球对梯度看不见的负曲率方向做了什么。
   :exlabel:`ex_mdl-gradient-based-optimization-trust-region-saddle`

[讨论](https://d2l.discourse.group/t/36879)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35.2]{.kicker}

曲率方法：牛顿法、拟牛顿法与信赖域（Curvature Methods: Newton, Quasi-Newton, and Trust Regions）<br>**牛顿步 · 仿射不变 · 二次收敛 · BFGS · 信赖域子问题**
:::
:::

::: {.slide title="尊重曲率与建模曲率（Respecting Curvature vs. Modeling Curvature）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
在 $f(\mathbf{x}) = \tfrac12(x_1^2 + 1000\,x_2^2)$ 上从 $(1, 1)$ 出发，建模曲率改变了迭代次数：

- **梯度下降（$6{,}908$ 步）：** 使用单独一个标量上限 $L = 1000$，因此陡轴把 $\eta$ 限制在 $\eta < 2/L$，而平轴只能爬行。
- **重球动量（heavy-ball momentum）（$315$ 步）：** 使用 $\mu = 1, L = 1000$，把模态衰减拉齐到 $\sqrt{\kappa}$。
- **牛顿法（$1$ 步）：** 使用完整的海森矩阵 $\nabla^2 f = \mathrm{diag}(1, 1000)$，按每个坐标的精确曲率重新缩放它。
:::

::: {.col .fig .big}
@fig:ch35-opt-curvature-vs-first-order
:::
:::
:::

::: {.slide title="二阶泰勒模型与牛顿步（The Second-Order Taylor Model and Newton Step）"}
[牛顿法]{.kicker}

::: {.cols .vc}
::: {.col}
**牛顿法**在 $\mathbf{x}_k$ 附近极小化局部二次泰勒近似 $m_k(\mathbf{p})$：

$$m_k(\mathbf{p}) = f(\mathbf{x}_k) + \mathbf{g}_k^\top \mathbf{p} + \tfrac12\,\mathbf{p}^\top \nabla^2 f(\mathbf{x}_k)\,\mathbf{p}$$

- **唯一的碗底极小值：** 当 $\nabla^2 f(\mathbf{x}_k) \succ \mathbf{0}$ 时，令 $\nabla m_k(\mathbf{p}) = \mathbf{0}$ 得到 $\mathbf{x}_{k+1} = \mathbf{x}_k - (\nabla^2 f(\mathbf{x}_k))^{-1}\nabla f(\mathbf{x}_k)$。
- **自然的单位步：** 逆海森矩阵自动设定步的方向与物理单位（$\eta = 1$）。
:::

::: {.col .fig}
@fig:ch35-opt-newton-quadratic-model
:::
:::
:::

::: {.slide title="预条件最速下降与几何（Preconditioned Steepest Descent and Geometry）"}
[牛顿法]{.kicker}

::: {.cols .vc}
::: {.col}
对任何对称正定预条件子 $\mathbf{P} \succ \mathbf{0}$，步 $\mathbf{d} = -\mathbf{P}^{-1}\nabla f(\mathbf{x})$ 是 Mahalanobis 范数（Mahalanobis norm） $\|\mathbf{d}\|_{\mathbf{P}} = \sqrt{\mathbf{d}^\top \mathbf{P}\mathbf{d}}$ 下的最速下降：

$$\nabla f(\mathbf{x})^\top \mathbf{d} = -\nabla f(\mathbf{x})^\top \mathbf{P}^{-1}\nabla f(\mathbf{x}) < 0$$

- **统一各优化家族：** $\mathbf{P} = \mathbf{I}$ 恢复梯度下降；对角的 $\mathbf{P}$ 给出 AdaGrad/Adam；$\mathbf{P} = \nabla^2 f(\mathbf{x}_k)$ 给出牛顿法。
:::

::: {.col .fig}
@fig:ch35-opt-mahalanobis-steepest
:::
:::
:::

::: {.slide title="仿射不变消去条件数（Affine Invariance Eliminates the Condition Number）"}
[牛顿法]{.kicker}

::: {.cols .vc}
::: {.col}
在任何可逆坐标变换 $\mathbf{x} = \mathbf{T}\mathbf{y}$ 之下，其中 $h(\mathbf{y}) = f(\mathbf{T}\mathbf{y})$，梯度与海森矩阵按 $\nabla h = \mathbf{T}^\top \nabla f$ 与 $\nabla^2 h = \mathbf{T}^\top \nabla^2 f\,\mathbf{T}$ 变换，因此：

$$\mathbf{T}\mathbf{y}_{k+1} = \mathbf{x}_k - \big(\nabla^2 f(\mathbf{x}_k)\big)^{-1}\nabla f(\mathbf{x}_k) = \mathbf{x}_{k+1}$$

- **完全的 $\kappa$ 不变性：** 因为 $\mathbf{T} = \mathbf{A}^{-1/2}$ 把任何拉长的二次山谷 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 映成各向同性（isotropic）的球（$\kappa = 1$），牛顿轨迹对条件数完全视而不见。
:::

::: {.col .fig}
@fig:ch35-opt-affine-invariance
:::
:::
:::

::: {.slide title="局部二次收敛：误差分解（Local Quadratic Convergence: Error Decomposition）"}
[收敛证明]{.kicker}

在非二次极小化点 $\mathbf{x}^\star$ 附近，那里 $\nabla f(\mathbf{x}^\star) = \mathbf{0}$，误差 $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}^\star$ 缩小得有多快？

- **第 1 步：用 $\mathbf{x}_k$ 处的海森矩阵表出新误差：** 从牛顿更新中减去 $\mathbf{x}^\star$，并提出 $(\nabla^2 f_k)^{-1}$：
  $$\mathbf{e}_{k+1} = \mathbf{e}_k - (\nabla^2 f_k)^{-1}\mathbf{g}_k = (\nabla^2 f_k)^{-1}\Big[\nabla^2 f_k\,\mathbf{e}_k - \big(\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star)\big)\Big]$$
- **第 2 步：应用微积分基本定理：** 把梯度差写成海森矩阵沿线段 $\mathbf{x}^\star + t\mathbf{e}_k$ 的积分：
  $$\nabla f(\mathbf{x}_k) - \nabla f(\mathbf{x}^\star) = \int_0^1 \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\,\mathbf{e}_k\,dt$$
- **第 3 步：在积分内部合并：** 括号里的残差是 $\int_0^1 \big[\nabla^2 f(\mathbf{x}_k) - \nabla^2 f(\mathbf{x}^\star + t\mathbf{e}_k)\big]\mathbf{e}_k\,dt$。
:::

::: {.slide title="局部二次收敛：数字翻倍（Local Quadratic Convergence: Doubling Digits）"}
[收敛证明]{.kicker}

::: {.cols .vc}
::: {.col}
当 $\nabla^2 f(\mathbf{x}) \succeq \mu\mathbf{I}$ 且 $\nabla^2 f$ 在 $\mathbf{x}^\star$ 附近是 $L_2$-Lipschitz 时，积分残差至多为 $\tfrac{L_2}{2}\|\mathbf{e}_k\|^2$：

$$\|\mathbf{e}_{k+1}\| \le \frac{L_2}{2\mu}\,\|\mathbf{e}_k\|^2$$

- **准确数字翻倍：** 一旦缩放误差 $\frac{L_2}{2\mu}\|\mathbf{e}_k\| < 10^{-1}$，每一步牛顿法都把误差平方（$10^{-1} \to 10^{-2} \to 10^{-4} \to 10^{-8} \to 10^{-16}$）。
- **阻尼牛顿法：** 远离 $\mathbf{x}^\star$ 时，沿 $\mathbf{p}_k$ 的 Armijo 回溯保证下降，并在 $\mathbf{x}^\star$ 附近自动接受 $\alpha_k = 1$。
:::

::: {.col .fig}
@fig:ch35-opt-quadratic-doubling-digits
:::
:::
:::

::: {.slide title="山谷与逻辑损失上的牛顿法（Newton's Method on Valleys and Logistic Loss）"}
[实证验证]{.kicker}

我们在 $\kappa = 1000$ 的二次函数 $\mathrm{diag}(1, 1000)$ 上，以及在 $\ell_2$ 正则化逻辑回归（$n = 200$ 个样本，$d = 5$ 个权重，$\nu = 0.1$）上检验牛顿法：

@!gradient-based-optimization-newton

- 在 $\kappa = 1000$ 的山谷上，$1$ 步牛顿法取代 $6{,}908$ 步梯度下降。
- 在非二次的逻辑损失上，$\|\nabla f\|$ 每步被平方（$10^{-1}$ $\to$ $10^{-2}$ $\to$ $10^{-3}$ $\to$ $10^{-6}$ $\to$ $10^{-11}$ $\to$ $10^{-17}$），用 $6$ 次线性求解匹配 $4{,}000$ 步梯度下降。
:::

::: {.slide title="精确牛顿法为何在深度学习规模上失败（Why Exact Newton Fails at Deep Learning Scale）"}
[计算代价]{.kicker}

::: {.cols .vc}
::: {.col}
- **二次内存与三次计算：** 存储 $\nabla^2 f(\mathbf{x}_k)$ 花费 $O(d^2)$ 内存，求解 $(\nabla^2 f_k)\mathbf{p}_k = -\mathbf{g}_k$ 每步花费 $O(d^3)$ 次浮点运算（FLOP）。
- **规模之墙：** 对 $d = 10^4$ 的线性层尚可应付（$400\text{ MB}$），但 $d = 10^8$ 的 ConvNet/ViT 需要 $40\text{ PB}$，$d = 10^{11}$ 的 LLM 需要 $10^{33}\text{ FLOPs}$。
- **补救：** 低内存拟牛顿更新（L-BFGS）以及对角/Kronecker 预条件子。
:::

::: {.col .fig .big}
@fig:ch35-opt-hessian-scale-wall
:::
:::
:::

::: {.slide title="非凸曲面上的鞍点吸引（Saddle-Point Attraction on Nonconvex Surfaces）"}
[非凸陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
因为牛顿法跳到 $\nabla m_k(\mathbf{p}) = \mathbf{0}$，每当 $\nabla^2 f$ 有负特征值时，它就被鞍点与极大值吸引：

$$y_{k+1} = y_k - \frac{-\sin y_k}{-\cos y_k} = y_k - \tan y_k \approx -\frac{y_k^3}{3}$$

- **走错方向的一步：** 在 $f(x,y) = \tfrac12 x^2 + \cos y$ 上的 $(0.5, 0.3)$ 处，把 $-\sin y$ 除以 $f_{yy} = -\cos y < 0$ 会翻转更新的符号，把牛顿法拉上坡、进入鞍点 $(0, 0)$。
:::

::: {.col .fig}
@fig:ch35-opt-saddle-wrong-way
:::
:::
:::

::: {.slide title="鞍点附近的牛顿法与梯度下降（Newton vs. Gradient Descent Near a Saddle）"}
[非凸陷阱]{.kicker}

两种方法都从 $f(x, y) = \tfrac12 x^2 + \cos y$ 上的 $(0.5, 0.3)$ 出发，说明更丰富的局部模型如何收敛到更差的驻点：

@!mdl-gradient-based-optimization-newton-s-method-1

::: {.d2l-note .warn}
牛顿法三步被拉进鞍点 $(0, 0)$，那里 $f = 1$，而梯度下降（$\eta = 1$）沿负梯度下坡，到达全局极小值 $(0, \pi)$，那里 $f = -1$。
:::
:::

::: {.slide title="从梯度推断曲率：割线法则（Inferring Curvature from Gradients: Secant Rule）"}
[拟牛顿法]{.kicker}

::: {.cols .vc}
::: {.col}
在一维上，**割线法**从最后两个梯度估计 $f''(x_k)$：

$$h_k = \frac{f'(x_k) - f'(x_{k-1})}{x_k - x_{k-1}}, \qquad x_{k+1} = x_k - \frac{f'(x_k)}{h_k}$$

- **超线性收敛（superlinear convergence）：** 误差服从 $e_{k+1} \approx C e_k e_{k-1}$，仅用一阶导数，每步把准确数字乘以黄金比（golden ratio） $\approx 1.618$。
:::

::: {.col .fig}
@fig:ch35-opt-secant-chord-slope
:::
:::
:::

::: {.slide title="多元割线方程与 BFGS（The Multivariate Secant Equation and BFGS）"}
[拟牛顿法]{.kicker}

在 $d$ 维中，一种**拟牛顿方法**维持对称正定近似 $\mathbf{M}_k \approx (\nabla^2 f(\mathbf{x}_k))^{-1}$，并从观测到的步与梯度差来更新它：

$$\mathbf{s}_k = \mathbf{x}_{k+1} - \mathbf{x}_k, \qquad \mathbf{y}_k = \nabla f(\mathbf{x}_{k+1}) - \nabla f(\mathbf{x}_k)$$

- **割线方程：** 在二次函数 $\tfrac12\mathbf{x}^\top\mathbf{A}\mathbf{x}$ 上，$\mathbf{y}_k = \mathbf{A}\mathbf{s}_k$，因此我们要求 $\mathbf{M}_{k+1}$ 把 $\mathbf{y}_k$ 映回 $\mathbf{s}_k$：
  $$\mathbf{M}_{k+1}\,\mathbf{y}_k = \mathbf{s}_k$$
- **BFGS 更新：** 因为 $d$ 个方程不能唯一确定一块 $d \times d$ 对称矩阵，**BFGS** 选取满足 $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$、并且（在加权 Frobenius 范数下）最接近 $\mathbf{M}_k$ 的对称矩阵：
  $$\mathbf{M}_{k+1} = \big(\mathbf{I} - \gamma_k\mathbf{s}_k\mathbf{y}_k^\top\big)\,\mathbf{M}_k\,\big(\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top\big) + \gamma_k\mathbf{s}_k\mathbf{s}_k^\top, \qquad \gamma_k = \frac{1}{\mathbf{y}_k^\top \mathbf{s}_k}$$
:::

::: {.slide title="BFGS 如何保持正定性（How BFGS Preserves Positive Definiteness）"}
[拟牛顿法]{.kicker}

::: {.cols .vc}
::: {.col}
取 $\mathbf{w} = (\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top)\mathbf{z}$ 与 $\gamma_k = 1/(\mathbf{y}_k^\top\mathbf{s}_k)$，BFGS 二次型是：

$$\mathbf{z}^\top \mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top \mathbf{M}_k\mathbf{w} + \gamma_k(\mathbf{s}_k^\top\mathbf{z})^2$$

- **先抹后写：** $(\mathbf{I} - \gamma_k\mathbf{y}_k\mathbf{s}_k^\top)$ 把 $\mathbf{y}_k$ 置零，而 $+\gamma_k\mathbf{s}_k\mathbf{s}_k^\top$ 写入 $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$。
- **曲率条件：** 只要 $\mathbf{M}_k \succ \mathbf{0}$ 且 $\mathbf{y}_k^\top\mathbf{s}_k > 0$（由 Wolfe 线搜索强制），就保证 $\mathbf{M}_{k+1} \succ \mathbf{0}$。
:::

::: {.col .fig}
@fig:ch35-opt-bfgs-erase-write
:::
:::
:::

::: {.slide title="BFGS 在 d 步内恢复精确的逆海森矩阵（BFGS Recovers the Exact Inverse Hessian in d Steps）"}
[拟牛顿法]{.kicker}

在 $\mathbf{A} = \mathrm{diag}(1, 10)$ 上从 $(1, 1)$ 出发，以 $\mathbf{M}_0 = \mathbf{I}$ 与精确线搜索，BFGS 在第 1 步探测陡方向，并在第 $d = 2$ 步精确恢复 $\mathbf{A}^{-1} = \mathrm{diag}(1, 0.1)$：

@!mdl-gradient-based-optimization-bfgs-1

- **大 $d$ 时的 L-BFGS：** 存储稠密的 $d \times d$ 矩阵 $\mathbf{M}_k$ 仍花费 $O(d^2)$ 内存。**L-BFGS** 只存储最近的 $m$ 对 $\{(\mathbf{s}_j, \mathbf{y}_j)\}$，在 $O(md)$ 的时间与内存里应用 $\mathbf{M}_k\mathbf{g}_k$——适合确定性问题，尽管对 $\mathbf{y}_k$ 里的小批量噪声脆弱。
:::

::: {.slide title="信赖域方法：给模型半径定界（Trust-Region Methods: Bounding the Model Radius）"}
[信赖域]{.kicker}

牛顿法跑进 $\tfrac12 x^2 + \cos y$ 的鞍点，是因为它在整个 $\mathbb{R}^d$ 上都信任局部泰勒近似。**信赖域方法**保留完整的二次模型，包括负曲率方向，同时把步 $\mathbf{p}$ 限制在半径为 $\Delta_k$ 的球内：

$$\min_{\|\mathbf{p}\| \le \Delta_k} m_k(\mathbf{p}) = f(\mathbf{x}_k) + \mathbf{g}_k^\top\mathbf{p} + \tfrac12\,\mathbf{p}^\top\mathbf{B}_k\mathbf{p}$$

- **始终适定：** 因为闭球 $\{\mathbf{p} : \|\mathbf{p}\| \le \Delta_k\}$ 是紧的，并且 $m_k$ 连续，子问题的全局极小化点始终存在，即便 $\mathbf{B}_k = \nabla^2 f(\mathbf{x}_k)$ 不定或负定（negative definite）。
- **逃出鞍点：** 沿 $\mathbf{B}_k$ 任何带负特征值的特征向量，二次模型向下弯曲，因此在球内极小化 $m_k$ 会自动把 $\mathbf{p}$ 一直推到边界 $\|\mathbf{p}\| = \Delta_k$，离开鞍点。
:::

::: {.slide title="信赖域球的最优性条件（Optimality Conditions for the Trust-Region Ball）"}
[信赖域]{.kicker}

::: {.cols .vc}
::: {.col}
向量 $\|\mathbf{p}\| \le \Delta$ 在球内全局极小化 $m_k(\mathbf{p})$，当且仅当存在 $\tau \ge 0$ 满足：

$$(\mathbf{B} + \tau\mathbf{I})\,\mathbf{p} = -\mathbf{g}, \quad \mathbf{B} + \tau\mathbf{I} \succeq \mathbf{0}, \quad \tau(\Delta - \|\mathbf{p}\|) = 0$$

- **内部（$\tau = 0$）：** 当 $\mathbf{B} \succ \mathbf{0}$ 且 $\|\mathbf{B}^{-1}\mathbf{g}\| \le \Delta$ 时，取纯牛顿步。
- **边界（$\tau > -\lambda_{\min}(\mathbf{B})$）：** 把全部特征值向上移位，直到 $\mathbf{B} + \tau\mathbf{I} \succ \mathbf{0}$ 且 $\|(\mathbf{B} + \tau\mathbf{I})^{-1}\mathbf{g}\| = \Delta$，翻转负曲率方向以逃出鞍点。
:::

::: {.col .fig}
@fig:ch35-opt-trust-region-damping
:::
:::
:::

::: {.slide title="用信赖域步逃出鞍点（Escaping a Saddle with a Trust-Region Step）"}
[信赖域]{.kicker}

让我们在 $f(x,y) = \tfrac12 x^2 + \cos y$ 上、半径 $\Delta = 0.5$ 时，用手求解 $\mathbf{x}_0 = (0.5, 0.3)$ 处的信赖域子问题：

- **局部导数：** $\mathbf{g} = (0.5, -0.296)$ 且 $\mathbf{B} = \mathrm{diag}(1, -0.955)$。
- **正性阈值：** 要求 $\mathbf{B} + \tau\mathbf{I} = \mathrm{diag}(1 + \tau,\, \tau - 0.955) \succeq \mathbf{0}$ 迫使 $\tau \ge 0.955 > 0$，因此步必须落在边界 $\|\mathbf{p}\| = 0.5$ 上。
- **边界系统：** 求解 $(1 + \tau)p_1 = -0.5$ 与 $(\tau - 0.955)p_2 = 0.296$，并受 $p_1^2 + p_2^2 = 0.25$ 约束：
  $$\tau \approx 1.60, \qquad \mathbf{p} \approx (-0.19,\, +0.46), \qquad \mathbf{x}_1 = \mathbf{x}_0 + \mathbf{p} \approx (0.31,\, 0.76)$$
- **与牛顿法对照：** 无约束牛顿法迈到 $(-0.5, -0.31)$，*朝向*鞍点 $(0, 0)$，而移位后的矩阵 $(\mathbf{B} + \tau\mathbf{I}) \succ \mathbf{0}$ 翻转 $p_2$ 的符号，并*离开*鞍点迈步，把 $f$ 从 $1.080$ 降到 $0.771$。
:::

::: {.slide title="经由吻合比的自适应半径控制（Adaptive Radius Control via Agreement Ratio）"}
[信赖域]{.kicker}

算出候选步 $\mathbf{p}_k$ 之后，算法把实际的损失下降与二次模型预测的下降相比较：

$$r_k = \frac{f(\mathbf{x}_k) - f(\mathbf{x}_k + \mathbf{p}_k)}{m_k(\mathbf{0}) - m_k(\mathbf{p}_k)}$$

@!mdl-gradient-based-optimization-the-trust-region-step-at-a-saddle-2

- 当边界上 $r_k > 0.75$ 时，$\Delta_k$ 加倍（$0.5 \to 1 \to 2$）；一旦牛顿步落在球内（$k \ge 3$），$\tau = 0$，方法变成纯牛顿法，并在 $6$ 步到达 $(0, \pi)$。
:::

::: {.slide title="轨迹对照：牛顿法与信赖域（Comparing Trajectories: Newton vs. Trust Region）"}
[信赖域]{.kicker}

::: {.cols .vc}
::: {.col}
- **面板 (a)：局部鞍面：** 在 $(0.5, 0.3)$ 处，二次模型 $m_0(\mathbf{p})$ 是一张双曲鞍面。纯牛顿法跳到它在原点的驻点，而在球 $\|\mathbf{p}\| \le 0.5$ 内极小化 $m_0$，则沿向下弯曲的 $y$ 轴前进。
- **面板 (b)：全局轨迹：** 信赖域两步逃出不定区域，扩张 $\Delta$，从第四步起取纯牛顿步（$\tau = 0$），并以二次速率收敛到全局极小值 $(0, \pi)$。
:::

::: {.col .fig}
@fig:mdl-opt-trust-region-saddle
:::
:::
:::

::: {.slide title="概念检查：曲率、代价与阻尼（Concept Check: Curvature, Cost, and Damping）"}
[概念检查]{.kicker}

检验你对二阶与拟牛顿方法的理解：

1. 设牛顿法已经进入其二次收敛吸引盆，缩放误差为 $\frac{L_2}{2\mu}\|\mathbf{e}_k\| = 10^{-1}$。到达 $10^{-8}$ 需要多少步牛顿法，与 $\kappa = 10^3$ 的梯度下降相比如何？
2. 在信赖域子问题中，若 $\mathbf{B} = \mathrm{diag}(1, 4)$、$\mathbf{g} = (1, 4)$、半径 $\Delta = 2$，最优乘子 $\tau$ 与步 $\mathbf{p}$ 是什么？
3. 为什么 BFGS 需要曲率条件 $\mathbf{y}_k^\top \mathbf{s}_k > 0$？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1) 3 步牛顿法：** 缩放误差每步被平方（$10^{-1}$ $\to$ $10^{-2}$ $\to$ $10^{-4}$ $\to$ $10^{-8}$）。$\kappa = 10^3$ 的梯度下降每位数字需要 $\approx 1{,}150$ 步，七位数字大约 **$8{,}050$ 步**。**(2) $\tau = 0$ 与 $\mathbf{p} = (-1, -1)$：** 这里 $\mathbf{B} \succ \mathbf{0}$，并且无约束牛顿步 $-\mathbf{B}^{-1}\mathbf{g} = (-1, -1)$ 的范数是 $\sqrt{2} \approx 1.414 < \Delta = 2$，因此它严格落在球内。**(3) 为了保持 $\mathbf{M}_{k+1} \succ \mathbf{0}$：** 在二次型 $\mathbf{z}^\top\mathbf{M}_{k+1}\mathbf{z} = \mathbf{w}^\top\mathbf{M}_k\mathbf{w} + (\mathbf{s}_k^\top\mathbf{z})^2 / (\mathbf{y}_k^\top\mathbf{s}_k)$ 里，正定性得以保持，当且仅当 $\mathbf{y}_k^\top\mathbf{s}_k > 0$。
:::
:::

::: {.slide title="小结：二阶与曲率方法（Summary: Second-Order and Curvature Methods）"}
[要点]{.kicker}

| 方法 | 步 / 子问题 | 收敛速率 | 每步内存与计算 | 深度学习中的角色与限度 |
| :--- | :--- | :--- | :--- | :--- |
| **纯牛顿法** | $\mathbf{p}_k = -(\nabla^2 f_k)^{-1}\mathbf{g}_k$ | 二次（$\|\mathbf{e}_{k+1}\| \le \frac{L_2}{2\mu}\|\mathbf{e}_k\|^2$），仿射不变 | $O(d^2)$ 内存，$O(d^3)$ 求解 | 对大 $d$ 不可承受；被鞍点吸引 |
| **阻尼牛顿法** | 经由 Armijo 线搜索的 $\mathbf{x}_k + \alpha_k \mathbf{p}_k$ | 当 $\nabla^2 f_k \succ \mathbf{0}$ 时全局下降；局部二次（$\alpha_k = 1$） | $O(d^2)$ 内存，$O(d^3)$ 求解 | 防止远离 $\mathbf{x}^\star$ 时越过目标，仍需要 $\nabla^2 f_k \succ \mathbf{0}$ |
| **BFGS / L-BFGS** | 求解 $\mathbf{M}_{k+1}\mathbf{y}_k = \mathbf{s}_k$ 的秩二更新 | 超线性（$d$ 维二次函数上 $d$ 步） | BFGS：$O(d^2)$；L-BFGS：$O(md)$ | 确定性中等规模拟合的标准方法；对小批量噪声敏感 |
| **信赖域** | $\min_{\|\mathbf{p}\| \le \Delta_k} m_k(\mathbf{p})$ $\iff$ $(\mathbf{B}_k + \tau\mathbf{I})\mathbf{p} = -\mathbf{g}_k$ | 逃出负曲率鞍点；局部二次 | 每步求解子问题 | 启发了二阶预条件子里的谱阻尼（spectral damping）（$\mathbf{B} + \tau\mathbf{I}$） |
:::
