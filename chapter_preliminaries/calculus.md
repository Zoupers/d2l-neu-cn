```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 微积分（Calculus）
:label:`sec_calculus`

在古希腊，阿基米德把边数不断增加的正多边形内接于圆来计算圆的面积，边数 $n \to \infty$（:numref:`fig_circle_area`）：三角形越来越细，它们的高趋近于 $r$，各底边之和趋近于周长 $2\pi r$，于是得到面积 $\frac{1}{2} r (2\pi r) = \pi r^2$。在小步长的极限（limit）下，用简单的线性小段去逼近弯曲的量，这正是积分学（integral calculus）与*微分学*（differential calculus）共同的根源。

![内接于圆、边数分别为 4、5、6 和 8 的正多边形。随着边数增加，多边形的面积趋近于圆的面积。](../img/polygon-circle.svg)
:label:`fig_circle_area`

在深度学习（deep learning）中，微分学是*优化*（optimization）的引擎。训练（training）模型（model），就是调整它的参数（parameter），使一个标量（scalar）损失函数（loss function）最小；这个函数度量模型对训练样本拟合得有多差。参数若有数百万乃至数十亿个，靠试错逐个探测，每次更新就要数百万次前向传播（forward pass）。取而代之，*导数*（derivative）给出损失相对于每一个参数的瞬时变化率；把全部偏导数（partial derivative）收进*梯度*（gradient）向量（vector），就指出最速上升（steepest ascent）的方向，而*链式法则*（chain rule）则在一次反向传播（backward pass）里，把嵌套各层（layer）上的梯度装配起来。

本节在一个贯穿全节的线性回归（linear regression）例子上建立导数、梯度与链式法则，这个例子小到每一个数都可以用手算核对。在 :numref:`sec_autograd` 中，我们将看到深度学习框架（framework）如何对任意程序自动完成这些计算。

```{.python .input #calculus}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #calculus}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #calculus}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #calculus}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 导数（Derivatives）

### 作为极限的导数（The Derivative as a Limit）

设一个单参数模型对每一个样本都预测常数值 $w$，我们在三个标签（label）为 $1$、$1$ 和 $0$ 的训练样本上评估它。把平方误差（squared error）加起来，得到

$$L(w) = (w-1)^2 + (w-1)^2 + (w-0)^2 = 3w^2 - 4w + 2.$$

在 $w = 1$ 处，损失为 $L(1) = 1$：

```{.python .input #calculus-derivatives-and-differentiation-1}
def loss(w):
    return 3 * w ** 2 - 4 * w + 2
```

为了看出 $L(w)$ 如何响应一个小扰动（perturbation） $h \neq 0$，我们计算差商（difference quotient） $\frac{L(1+h) - L(1)}{h}$，让 $h$ 从 $10^{-1}$ 缩小到 $10^{-5}$：

```{.python .input #calculus-derivatives-and-differentiation-2}
for h in 10.0 ** -np.arange(1, 6):
    print(f'h = {h:.0e}   ratio = {(loss(1 + h) - loss(1)) / h:.5f}')
```

把 $L(1+h) = 1 + 2h + 3h^2$ 展开，可见当 $h \to 0$ 时，$\frac{L(1+h) - L(1)}{h} = 2 + 3h \to 2$。形式地说，对于 $f: \mathbb{R} \rightarrow \mathbb{R}$，$f$ 在 $x$ 处的*导数*就是极限

$$f'(x) = \lim_{h \rightarrow 0} \frac{f(x+h) - f(x)}{h}.$$
:eqlabel:`eq_derivative`

从几何上看，差商是经过 $P = (x, f(x))$ 与 $Q = (x+h, f(x+h))$ 的*割线*（secant line）的斜率（slope）；当 $h \to 0$ 时，割线旋转成 $P$ 处的*切线*（tangent line），斜率为 $f'(x)$（:numref:`fig_calc_secant_tangent`）。

![差商 $(f(x+h)-f(x))/h$ 是经过 $P$ 与 $Q$ 的割线的斜率。当 $h \to 0$ 时，$Q$ 滑向 $P$，割线变成 $P$ 处的切线，其斜率为 $f'(x)$。](../img/calculus-secant-tangent.svg)
:label:`fig_calc_secant_tangent`

并非每个函数都处处可微（differentiable）：$|x|$ 在 $x = 0$ 处有一个尖角（左侧斜率为 $-1$，右侧为 $+1$）。更糟的是，离散的分类（classification）准确率（accuracy）几乎处处平坦（$f'(x) = 0$），只在预测（prediction）发生翻转处不连续地跳跃，因此给不出梯度信号。所以，训练分类器（classifier）时，要去最小化光滑的替代损失（surrogate loss），例如交叉熵（cross-entropy）（:numref:`fig_calc_surrogate`）。

![0–1 误差（预测错误记为 $1$，预测正确记为 $0$）以及一条光滑的替代损失，它们相对于得分（score） $z$ 作图，分类器判断正确时这个得分为正。0–1 误差在跳跃的两侧都是平的，所以它的斜率什么也说明不了。替代损失则处处向下倾斜，告诉参数该往哪个方向移动。](../img/calculus-surrogate-loss.svg)
:label:`fig_calc_surrogate`

### 求导法则（Rules of Differentiation）

给定 $y = f(x)$，我们写下 $f'(x) = y' = \frac{dy}{dx} = \frac{df}{dx} = \frac{d}{dx} f(x) = Df(x)$。常见的初等导数有

$$
\frac{d}{dx} C = 0, \quad \frac{d}{dx} x^n = n x^{n-1}, \quad
\frac{d}{dx} e^x = e^x, \quad \frac{d}{dx} \log x = \frac{1}{x} \quad (x > 0),
$$

而可微函数 $f, g$ 的组合满足

$$
\begin{aligned}
\frac{d}{dx} [C f(x)] & = C f'(x), &
\frac{d}{dx} [f(x) + g(x)] & = f'(x) + g'(x), \\
\frac{d}{dx} [f(x) g(x)] & = f'(x) g(x) + f(x) g'(x), &
\frac{d}{dx} \frac{f(x)}{g(x)} & = \frac{f'(x) g(x) - f(x) g'(x)}{g(x)^2}.
\end{aligned}
$$

:numref:`fig_calc_product_rule` 用一个 $f(x) \times g(x)$ 矩形的面积，从几何上说明乘积法则（product rule）（完整证明见 :numref:`sec_mdl-single_variable_calculus`）。把这些法则用于 $L(w) = 3w^2 - 4w + 2$，立刻得到 $L'(w) = 6w - 4$，因此 $L'(1) = 2$。

![乘积法则表现为矩形的面积。当 $x$ 增加 $h$ 时，边 $f(x)$ 与 $g(x)$ 大约分别增加 $f'(x) h$ 与 $g'(x) h$，面积则增加两条细长的条带，再加上一块面积为 $f'(x) g'(x) h^2$ 的角；这个角在 $h$ 很小时可以忽略。](../img/calculus-product-rule.svg)
:label:`fig_calc_product_rule`

### 一阶线性近似与极小值（First-Order Linear Approximation and Minima）

把 $\frac{f(x+h) - f(x)}{h} \approx f'(x)$ 乘以 $h$，就得到*一阶线性近似*（first-order linear approximation）

$$f(x + h) \approx f(x) + f'(x)\, h.$$
:eqlabel:`eq_calculus-linear-1d`

由于 $L'(1) = 2 > 0$，减小 $w$ 就会降低损失。取步长（step size） $\eta = 0.1$，沿导数的反方向按 $w \leftarrow w - \eta L'(w)$ 更新，会把 $w$ 从 $1$ 移到 $1 - 0.1(2) = 0.8$，并把 $L$ 从 $1$ 降到 $L(0.8) = 0.72$，接近切线给出的预测 $1 + 2(-0.2) = 0.60$（相差的 $0.12$ 是被略去的二次曲率（curvature） $3h^2$）。在任何一个光滑的局部极小值（local minimum）处，切线都必须是水平的（$f'(x) = 0$）；令 $L'(w) = 6w - 4 = 0$，便得到唯一的全局极小点（global minimizer） $w^* = 2/3$，也就是三个标签 $1, 1, 0$ 的样本均值（sample mean）。

```{.python .input #calculus-visualization-utilities-5}
w = np.linspace(0, 2, 101)
d2l.plot(w, [loss(w), 2 * w - 1], 'w', 'L(w)',
         legend=['L(w)', 'tangent at w = 1'])
```

## 偏导数与梯度（Partial Derivatives and Gradients）
:label:`subsec_calculus-grad`

### 偏导数（Partial Derivatives）

现在给这个三样本问题配上标量输入 $0$、$1$ 和 $2$，分别与标签 $1$、$1$ 和 $0$ 配对，并拟合一条仿射（affine）直线 $w_1 + w_2 \cdot \textrm{input}$：

$$L(w_1, w_2) = (w_1 - 1)^2 + (w_1 + w_2 - 1)^2 + (w_1 + 2 w_2 - 0)^2.$$

对于多元（multivariate）函数 $y = f(x_1, \ldots, x_n)$，关于 $x_i$ 的*偏导数*只扰动第 $i$ 个坐标，同时把其余变量全部固定：

$$\frac{\partial f}{\partial x_i} = \lim_{h \rightarrow 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(x_1, \ldots, x_i, \ldots, x_n)}{h}.$$

在 $(w_1, w_2) = (1, 0)$ 处，固定 $w_2 = 0$，得到 $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$，因此 $\frac{\partial L}{\partial w_1}(1, 0) = 2$；固定 $w_1 = 1$，得到 $L(1, w_2) = 5w_2^2 + 4w_2 + 1$，其导数为 $10w_2 + 4$，因此 $\frac{\partial L}{\partial w_2}(1, 0) = 4$（:numref:`fig_calc_partial_slices`）。

![直线模型在 $\mathbf{w} = (1, 0)$（黑点）附近的损失 $L(w_1, w_2)$。固定 $w_2 = 0$ 截出橙色曲线，也就是常值模型的损失；固定 $w_1 = 1$ 截出绿色曲线。它们在该点处的切线（虚线）斜率分别为 $\partial L / \partial w_1 = 2$ 与 $\partial L / \partial w_2 = 4$。](../img/calculus-partial-slices.svg)
:label:`fig_calc_partial_slices`

在矩阵（matrix）–向量形式下（:numref:`sec_linear-algebra`），把每个样本写成 $\mathbf{X}$ 的一行 $(1, \textrm{input}_i)$，得到

$$\mathbf{X} = \begin{bmatrix} 1 & 0 \\ 1 & 1 \\ 1 & 2 \end{bmatrix}, \quad \mathbf{y} = \begin{bmatrix} 1 \\ 1 \\ 0 \end{bmatrix}, \quad L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2.$$

可以用数值方法检验这些偏导数：定义 `line_loss(w)`，以及一个有限差分（finite difference）辅助函数 `numerical_gradient(f, w, h=1e-6)`，它在 `float64` 中每次把 `w` 的一个坐标扰动 $h = 10^{-6}$：

```{.python .input #calculus-partial-derivatives-1}
X = np.array([[1.0, 0.0], [1.0, 1.0], [1.0, 2.0]])  # rows [1, input]
y = np.array([1.0, 1.0, 0.0])

def line_loss(w):
    return np.sum((X @ w - y) ** 2)

def numerical_gradient(f, w, h=1e-6):
    """Finite differences of f at w, moving one coordinate at a time."""
    grad = np.zeros_like(w)
    for i in range(len(w)):
        step = np.zeros_like(w)
        step[i] = h
        grad[i] = (f(w + step) - f(w)) / h
    return grad
```

在 $\mathbf{w} = (1, 0)$ 处计算 `numerical_gradient(line_loss, w)`，会在 $O(h) \approx 10^{-6}$ 的截断误差（truncation error）之内，复现我们的解析偏导数 $(2, 4)$：

```{.python .input #calculus-partial-derivatives-2}
w = np.array([1.0, 0.0])
numerical_gradient(line_loss, w)
```

请注意，对于 $n$ 个参数，`numerical_gradient` 需要对 $f$ 额外求值 $n$ 次；当 $n = 10^8$ 时，这个代价就无法承受。

### 有限差分的数值精度极限（Numerical Precision Limits of Finite Differences）

$h$ 太小时，有限差分还会受到浮点（floating-point）相消的影响。在有限精度中（`float64` 的机器精度（machine epsilon）为 $\epsilon \approx 2.2 \times 10^{-16}$，`float32` 的为 $\epsilon \approx 1.2 \times 10^{-7}$），把几乎相等的数 $f(x+h) - f(x)$ 相减会抵消前导数字，这就是*灾难性抵消*（catastrophic cancellation），再把 $\sim \epsilon$ 的舍入剩余除以 $h$。于是*截断误差*（$\propto h$）与*舍入误差*（rounding error）（$\propto \epsilon / h$）相互竞争：

```{.python .input #calculus-derivatives-and-differentiation-3}
def quotient_error(f, x, df, h):
    """Error of (f(x + h) - f(x)) / h as an estimate of f'(x) = df."""
    return abs((f(x + h) - f(x)) / h - df)

h = np.logspace(-1, -16, 61)  # 61 values of h, evenly spaced on a log scale
```

为了把 64 位 NumPy 运算与深度学习默认使用的 32 位浮点格式相比较，我们把步长网格 `h` 转换成一个 `float32` 框架张量（tensor） `h32`：

```{.python .input #calculus-finite-differences-1}
%%tab mxnet
h32 = mnp.array(h, dtype='float32')
```

```{.python .input #calculus-finite-differences-1}
%%tab pytorch
h32 = torch.tensor(h, dtype=torch.float32)
```

```{.python .input #calculus-finite-differences-1}
%%tab tensorflow
h32 = tf.constant(h, dtype=tf.float32)
```

```{.python .input #calculus-finite-differences-1}
%%tab jax
h32 = jnp.asarray(h, dtype=jnp.float32)
```

现在，在 $w = 1$ 处（此处精确导数为 $L'(1) = 2$）对全部 $61$ 个步长计算 `quotient_error(loss, 1, 2, ...)`，`float64`（`h`）与 `float32`（`h32`）都算，并叠上截断误差直线 $3h$ 以及 `float32` 的舍入渐近线 $\epsilon / h$：

```{.python .input #calculus-finite-differences-2}
eps32 = np.finfo(np.float32).eps
d2l.plot(h, [quotient_error(loss, 1, 2, h), quotient_error(loss, 1, 2, h32),
             3 * h, eps32 / h], 'h', 'error', xscale='log', yscale='log',
         ylim=(1e-10, 1e1), legend=['float64', 'float32', '3h', 'ε/h'],
         figsize=(5, 3.5))
```

令 $3h \approx \epsilon / h$ 平衡，最优步长落在 $h^* \approx \sqrt{\epsilon / 3}$，会丢掉该格式一半的有效数字（`float64` 中最佳误差在 $h \approx 10^{-8}$ 处为 $\sim 10^{-8}$，`float32` 中在 $h \approx 10^{-4}$ 处为 $\sim 10^{-4}$）。借助链式法则做解析求导（analytical differentiation），既能避开 $O(n)$ 的代价，也能避开 $\sqrt{\epsilon}$ 的精度损失，于是 `float64` 有限差分就留给单元测试（unit test）中的梯度检验（gradient checking）。

### 梯度与最速下降（The Gradient and Steepest Descent）

把 $f: \mathbb{R}^n \to \mathbb{R}$ 的全部 $n$ 个偏导数拼接起来，构成*梯度*向量 $\nabla_{\mathbf{x}} f(\mathbf{x}) = (\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n})^\top$（与 $\mathbf{x}$ 的形状一致），从而把 :eqref:`eq_calculus-linear-1d` 推广到同时进行的扰动 $\mathbf{h} \in \mathbb{R}^n$：

$$f(\mathbf{x} + \mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h}.$$
:eqlabel:`eq_calculus-linear`

对于长度 $t > 0$、沿单位向量 $\mathbf{d}$（$\|\mathbf{d}\|_2 = 1$）的一步 $\mathbf{h} = t\mathbf{d}$，:eqref:`eq_dot_cos` 给出 $f(\mathbf{x} + t\mathbf{d}) - f(\mathbf{x}) \approx t\,\|\nabla f(\mathbf{x})\|\cos\theta$。因此 $\nabla f(\mathbf{x})$ 指向*最速上升*的方向（$\theta = 0^\circ$），$-\nabla f(\mathbf{x})$ 指向*最速下降*（steepest descent）的方向（$\theta = 180^\circ$），而 $\nabla f(\mathbf{x})$ 垂直于经过 $\mathbf{x}$ 的水平集（level set）（$\theta = 90^\circ$）（:numref:`fig_calc_gradient_field`）。

![直线模型损失 $L(w_1, w_2)$ 的水平集。梯度（红色）垂直于经过其起点的水平集，并指向上坡。从 $\mathbf{w} = (1, 0)$（黑点）出发，$\eta = 0.1$ 的梯度下降（gradient descent）（橙色）沿 $-\nabla L$ 起步，这个方向并不指向最小值，而是曲折地走向它。](../img/calculus-gradient-field.svg)
:label:`fig_calc_gradient_field`

由此引出*梯度下降* $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$：从 $\mathbf{w} = (1, 0)$ 出发，学习率（learning rate）取 $\eta = 0.1$，一步便到达 $(1, 0) - 0.1(2, 4) = (0.8, -0.4)$，损失从 $1.0$ 降到 $0.4$。为什么最速下降在 :numref:`fig_calc_gradient_field` 里要横穿山谷、曲折前进，而不是直指全局最小点 $\mathbf{w}^* = (7/6, -1/2)$？因为“最速”是按欧几里得（Euclidean）步长 $\|\mathbf{h}\|_2$ 的每一单位长度来度量的，而这依赖于每个坐标的单位：把某一条特征（feature）轴拉长，会压扁它的等高线，并让 $-\nabla L$ 偏离最小值。这也是为什么在实践中，标准化（standardize）特征（:numref:`sec_pandas`）以及对曲率做预条件（preconditioning）（:numref:`chap_optimization`）如此重要。

### 矩阵微积分恒等式（Matrix Calculus Identities）

矩阵微积分（matrix calculus）中的三条向量梯度恒等式（:numref:`sec_mdl-matrix-calculus`）让我们不必写出坐标，就能对向量表达式求导：

$$
\begin{aligned}
\nabla_{\mathbf{x}}\, (\mathbf{a}^\top \mathbf{x}) &= \mathbf{a}, \qquad
\nabla_{\mathbf{x}}\, (\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}, \\
\nabla_{\mathbf{x}} \|\mathbf{x}\|^2 &= 2\mathbf{x}.
\end{aligned}
$$

把 $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2 = \mathbf{w}^\top(\mathbf{X}^\top\mathbf{X})\mathbf{w} - 2(\mathbf{X}^\top\mathbf{y})^\top\mathbf{w} + \mathbf{y}^\top\mathbf{y}$ 展开，再应用这些法则，得到

$$\nabla L(\mathbf{w}) = 2\mathbf{X}^\top \mathbf{X} \mathbf{w} - 2\mathbf{X}^\top \mathbf{y} = 2\mathbf{X}^\top (\mathbf{X}\mathbf{w} - \mathbf{y}).$$
:eqlabel:`eq_calculus-line-grad`

换句话说，梯度的每一个分量，都是 $\mathbf{X}$ 中对应特征列与残差（residual）向量 $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ 的点积（dot-product）的两倍；在最优点（optimum） $\nabla L(\mathbf{w}^*) = \mathbf{0}$ 处，预测误差与每一个特征正交（orthogonal）。

## 链式法则（The Chain Rule）
:label:`subsec_calculus-chain-rule`

深度网络把许多层嵌套复合起来，$y = f_L(f_{L-1}(\cdots f_1(\mathbf{x})\cdots))$；不对这种复合展开就能求导，靠的就是*链式法则*。

对于标量函数 $z = f(u)$ 与 $u = g(x)$，变化率相乘：$\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$。更一般地，若 $z = f(u_1, \ldots, u_m)$，其中每个 $u_j = g_j(x_1, \ldots, x_n)$，则变化率沿每条路径 $x_i \to u_j \to z$ 相乘，再对所有并行路径求和：

$$\frac{\partial z}{\partial x_i} = \sum_{j=1}^m \frac{\partial z}{\partial u_j} \frac{\partial u_j}{\partial x_i} \quad \Longrightarrow \quad \nabla_{\mathbf{x}} z = \mathbf{J}^\top \nabla_{\mathbf{u}} z,$$

其中 $\mathbf{J} \in \mathbb{R}^{m \times n}$ 是 $\mathbf{u}$ 关于 $\mathbf{x}$ 的*雅可比矩阵*（Jacobian matrix），元素为 $J_{ji} = \frac{\partial u_j}{\partial x_i}$。对于仿射映射 $\mathbf{u} = \mathbf{A}\mathbf{x} - \mathbf{y}$，雅可比矩阵就是 $\mathbf{J} = \mathbf{A}$。

有一个小例子值得手算。设 $z = u^2 + v$，其中 $u = x_1 x_2$、$v = x_2^2$，在 $(x_1, x_2) = (1, 2)$ 处取值。输入 $x_2$ 沿两条路径到达 $z$，一条经过 $u$，一条经过 $v$（:numref:`fig_calc_chain_paths`）。每条路径贡献其局部导数的乘积，两份贡献相加：$\partial z / \partial x_2 = 4 \cdot 1 + 1 \cdot 4 = 8$。

![对 $z = u^2 + v$ 使用链式法则，其中 $u = x_1 x_2$、$v = x_2^2$，取点 $(x_1, x_2) = (1, 2)$。每个方框给出变量的值（黑色）以及 $z$ 对该变量的导数（红色），每条红色箭头携带一个局部导数。导数沿一条路径相乘，并在两条路径相遇处相加，$x_2$ 处正是如此。](../img/calculus-parallel-dag.svg)
:label:`fig_calc_chain_paths`

把直线损失 $L(\mathbf{w}) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 拆成两个阶段，即（1）内层残差 $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$，其雅可比矩阵为 $\mathbf{J} = \mathbf{X}$；（2）外层平方范数（norm） $L = \|\mathbf{r}\|^2$，其梯度为 $\nabla_{\mathbf{r}} L = 2\mathbf{r}$。多元链式法则分两趟恢复出 $\nabla_{\mathbf{w}} L = \mathbf{X}^\top(2\mathbf{r})$：

```{.python .input #calculus-functions-of-many-variables}
r = X @ w - y    # forward: errors, from which the loss is r @ r
grad_r = 2 * r   # backward: gradient of the loss with respect to r
X.T @ grad_r     # backward: gradient with respect to w
```

*前向传播*算出 $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ 与 $L = \mathbf{r}^\top\mathbf{r}$；*反向传播*（backpropagation）把 $2\mathbf{r}$ 乘以 $\mathbf{X}^\top$，以大约一次前向求值的代价，算出关于全部参数的精确梯度。在 :numref:`sec_autograd` 中，我们把这一套机械的反向传播交给框架的自动微分（automatic differentiation）引擎。

## 小结

导数 $f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$ 给出切线的斜率，以及局部线性近似 $f(x+h) \approx f(x) + f'(x)h$。对于 $f: \mathbb{R}^n \to \mathbb{R}$，梯度 $\nabla_{\mathbf{x}} f(\mathbf{x})$ 收集全部偏导数，满足 $f(\mathbf{x}+\mathbf{h}) \approx f(\mathbf{x}) + \nabla f(\mathbf{x})^\top \mathbf{h}$，并指向最速上升的方向（垂直于水平集），由此引出梯度下降 $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla L(\mathbf{w})$。有限差分要付出 $O(n)$ 次求值的代价，并且会因灾难性抵消而损失精度（$\sim \sqrt{\epsilon}$）；多元链式法则 $\nabla_{\mathbf{x}} z = \mathbf{J}^\top \nabla_{\mathbf{u}} z$ 则在一次反向传播中，把精确梯度从损失回传到全部参数。

## 练习

1. **当底数（base）与指数（exponent）同时变化时，对 $x^x$ 求导。**对于 $x > 0$，考虑函数 $f(x) = x^x$，其中 $x$ 既出现在底数里，也出现在指数里。
    1. 解释为什么只使用幂法则（power rule）（把指数当作常数，得到 $x \cdot x^{x-1} = x^x$）是错的，只使用指数法则（exponential rule）（把底数当作常数，得到 $x^x \log x$）也同样是错的。
    1. 把 $x^x = e^{x \log x}$ 改写，再用链式法则与乘积法则求出 $f'(x)$。注意，真正的导数是第 1 小问那两个朴素答案的*和*；把二元链式法则用于 $g(u, v) = u^v$，沿 $u = x, v = x$ 来看，解释为什么会这样。

1. **为什么平方误差给出均值，而绝对误差（absolute error）给出中位数（median）。**设一个单参数模型对 $n$ 个带有标量标签 $y_1, \ldots, y_n$ 的训练样本预测常数值 $w \in \mathbb{R}$。
    1. 把平方误差之和 $L_2(w) = \sum_{i=1}^n (w - y_i)^2$ 对 $w$ 求导，令导数为零，并证明唯一的极小点是样本*均值* $w^* = \frac{1}{n}\sum_{i=1}^n y_i$。
    1. 现在考虑绝对误差之和 $L_1(w) = \sum_{i=1}^n |w - y_i|$。证明：在任何一个不等于某个标签 $y_i$ 的点 $w$ 处，导数 $L_1'(w)$ 等于严格小于 $w$ 的标签个数减去严格大于 $w$ 的标签个数。$L_1'(w)$ 在 $w$ 的哪些取值处不存在？由此得出，$L_1(w)$ 在 $\{y_1, \ldots, y_n\}$ 的任意一个样本*中位数*处取得最小。
    1. 对于四个标签 $\{1, 1, 0, 10\}$，计算 $L_2$ 的极小点（均值）与 $L_1$ 的极小点（中位数）。如果把离群（outlier）标签 $10$ 污染成 $100$，两个极小点分别会怎样？

1. **欧几里得范数的梯度。**对任意非零向量 $\mathbf{x} \neq \mathbf{0}$，计算未取平方的欧几里得范数 $f(\mathbf{x}) = \|\mathbf{x}\|_2 = \sqrt{\sum_{i=1}^n x_i^2}$ 的梯度 $\nabla_{\mathbf{x}} f(\mathbf{x})$，并验证在它存在的任何地方都有 $\|\nabla_{\mathbf{x}} f(\mathbf{x})\|_2 = 1$。梯度在原点 $\mathbf{x} = \mathbf{0}$ 处会怎样，为什么？

1. **梯度下降的步长稳定性。**考虑用梯度下降更新 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta \nabla f(\mathbf{x}_k)$、学习率 $\eta > 0$，来最小化各向同性（isotropic）的二次碗 $f(\mathbf{x}) = \|\mathbf{x}\|_2^2$。
    1. 从 $\mathbf{x}_0 = (1, 1)^\top$ 出发，对三种学习率 $\eta = 0.1$、$\eta = 1.0$ 与 $\eta = 2.0$，计算一步之后的 $\mathbf{x}_1$ 以及新的目标函数值 $f(\mathbf{x}_1)$。
    1. 用 $\mathbf{x}_k$ 与 $\eta$ 把 $\mathbf{x}_{k+1}$ 写成闭式（closed form）。学习率 $\eta > 0$ 处在什么范围时，梯度下降的一步会从任意非零起点 $\mathbf{x}_k \neq \mathbf{0}$ 严格减小 $f(\mathbf{x})$？$\eta$ 的哪个特殊值能一步直接跳到全局最小点 $\mathbf{x}^* = \mathbf{0}$，而当 $\eta > 1$ 时又会发生什么？
    1. 刻画那些使梯度下降一步不改变参数向量（$\mathbf{x}_{k+1} = \mathbf{x}_k$）的驻点（stationary point） $\mathbf{x}$，分别针对 $f(\mathbf{x}) = \|\mathbf{x}\|_2^2$ 以及一般的可微目标函数 $f$。

1. [code] **中心差分（central difference）与前向差分（forward difference）。** ● 本节分析的单侧*前向差分* $\frac{f(x+h) - f(x)}{h}$ 的截断误差为 $O(h)$。对称的*中心差分*

   $$\frac{f(x+h) - f(x-h)}{2h}$$

   在 $x+h$ 与 $x-h$ 处计算 $f$，使 $O(h)$ 的二次项相互抵消。请写出 `quotient_error` 的中心差分版本，并在 `float64` 中对我们那组按对数取的 $h$ 求值：
    1. 对于 $w = 1$ 处的二次损失 $L(w) = 3w^2 - 4w + 2$，在同一张对数–对数坐标上画出前向差分与中心差分的误差曲线。为什么在二次函数上，即便 $h = 10^{-1}$ 这么大，中心差分的误差也会直接降到机器精度（$\sim 10^{-16}$）？
    1. 现在在一个非二次函数上重复这一比较：取 $f(x) = e^x$，在 $x = 0$ 处（此处 $f'(0) = 1$）。把中心差分曲线在大 $h$ 处截断分支的斜率，与斜率为 $1$ 的前向差分分支相比较，指出每种方法的最优步长 $h^*$ 以及能够达到的最小误差，并用泰勒展开（Taylor expansion） $e^{\pm h} = 1 \pm h + \frac{h^2}{2} \pm \frac{h^3}{6} + \cdots$ 解释这两者。

1. [code] **在 `float64` 与 `float32` 中做梯度检验。** ● 尽管有限差分用来训练慢得根本不现实，中心有限差分仍是单元测试里检验手推梯度或自定义计算核（kernel）梯度的金标准。
    1. 编写函数 `central_gradient(f, x, h=1e-5)`，用中心差分估计 $f: \mathbb{R}^n \to \mathbb{R}$ 的 $\nabla f(\mathbf{x})$。在 `float64` 中用它检验二次型（quadratic form）的梯度恒等式 $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$，其中 $\mathbf{A}$ 是随机的*非对称* $5 \times 5$ 矩阵，$\mathbf{x} \in \mathbb{R}^5$ 是随机向量，并报告五个坐标上的最大相对误差（relative error）。
    1. 现在用同一个检验去对照*有错误的*公式 $2\mathbf{A}\mathbf{x}$（忘记 $\mathbf{A}$ 并不对称时的常见错误）。这时的相对误差有多大？
    1. 最后，在 32 位 `float32` 中用框架张量，对 $h \in \{10^{-1}, 10^{-2}, \ldots, 10^{-6}\}$ 重复检验正确公式 $(\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$。哪个 $h$ 在 `float32` 中达到最小的相对误差，它为什么不同于前向差分的最优步长 $h^* \approx 10^{-4}$，以及什么样的相对误差阈值能在 `float32` 中把正确的梯度实现与有错误的实现干净地分开？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/32)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/33)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/197)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17969)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §1.4]{.kicker}

微分学：导数、梯度、雅可比矩阵与链式法则<br>**局部线性近似 · 切线斜率 · 最速下降 · 计算有向无环图（directed acyclic graph, DAG） · 有限差分的极限**
:::
:::

::: {.slide title="为什么微积分驱动学习：优化的罗盘"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **用光滑替代损失取代平坦的 0–1 准确率：**阶跃函数误差几乎处处斜率为零；光滑损失（交叉熵、均方误差（mean squared error, MSE））给出一条局部切线 $f(x+h) \approx f(x) + f'(x)h$。
- **一次梯度，对照 $d+1$ 次盲目探测：**把 $d = 10^9$ 个权重（weight）逐个扰动，需要 $10^9$ 次前向传播，而 $\nabla_{\mathbf{w}}\mathcal{L}$ 在一次反向传播中就指出全部 $d$ 个坐标上的上坡方向。
:::

::: {.col .fig .big}
@fig:calculus-surrogate-vs-step
:::
:::
:::

::: {.slide title="从割线斜率到导数"}
[一元微积分]{.kicker}

::: {.cols .vc}
::: {.col}
- **导数** $f'(x)$ 是瞬时变化率，也就是 $(x, f(x))$ 与 $(x+h, f(x+h))$ 之间的**割线斜率**在 $h \to 0$ 时的极限：
  $$f'(x) = \lim_{h \to 0} \frac{f(x+h) - f(x)}{h}$$
- 对于 $w = 1$ 处的 $L(w) = 3w^2 - 4w + 2$，展开 $L(1+h) = 1 + 2h + 3h^2$，得到 $\frac{L(1+h)-L(1)}{h} = 2 + 3h \to 2$：

@calculus-derivatives-and-differentiation-2
:::

::: {.col .fig}
@fig:calculus-secant-tangent
:::
:::
:::

::: {.slide title="把切线看成局部线性近似"}
[局部线性]{.kicker}

::: {.cols .vc}
::: {.col}
- **围绕 $a$ 的一阶泰勒展开：**
  $$f(x) \approx f(a) + f'(a)(x - a)$$
  在 $w = 1$ 处（$L(1) = 1$，$L'(1) = 2$），切线为 $T(w) = 1 + 2(w - 1) = 2w - 1$。
- **为什么局部线性为梯度下降提供依据：**对于学习率 $\eta > 0$ 的一小步 $\Delta w = -\eta L'(w)$：
  $$L\big(w - \eta L'(w)\big) \approx L(w) - \eta \big[L'(w)\big]^2 < L(w)$$
- 从 $w = 1$ 以 $\eta = 0.1$ 迈出一步，得到 $w = 1 - 0.1(2) = 0.8$，把 $L$ 从 $1.0$ 降到 $0.72$（切线预测为 $0.60$）。令 $L'(w^*) = 6w^* - 4 = 0$，便定出全局最小点 $w^* = 2/3$。
:::

::: {.col .fig .big}
@!calculus-visualization-utilities-5
:::
:::
:::

::: {.slide title="初等求导法则与乘积法则"}
[解析求导]{.kicker}

::: {.cols .vc}
::: {.col}
| 函数 | 导数 $\frac{d}{dx}$ | 法则 | 公式 |
| :--- | :--- | :--- | :--- |
| 常数 $C$ | $0$ | **线性法则**（linearity） | $(\alpha u + \beta v)' = \alpha u' + \beta v'$ |
| 幂 $x^n$ | $n x^{n-1}$ | **乘积** | $(u\,v)' = u'v + u\,v'$ |
| 指数 $e^x$ | $e^x$ | **商法则**（quotient rule） | $(u/v)' = (u'v - u\,v')/v^2$ |
| 对数 $\ln x$ | $1/x$ | **$3w^2 - 4w + 2$** | $3(2w) - 4(1) = 6w - 4$ |

- **乘积法则的几何：**把矩形 $f(x)g(x)$ 沿 $h$ 展开，会增加两条条带 $g(x)f'(x)h + f(x)g'(x)h$，再加上一个随 $h \to 0$ 而消失的 $O(h^2)$ 角。
:::

::: {.col .fig}
@fig:calculus-product-rule
:::
:::
:::

::: {.slide title="偏导数：切开一张多元曲面"}
[多元微积分]{.kicker}

::: {.cols .vc}
::: {.col}
- 对于 $f: \mathbb{R}^n \to \mathbb{R}$，**偏导数** $\frac{\partial f}{\partial x_i}$ 固定除 $x_i$ 以外的全部坐标，度量一条一维切片的斜率：
  $$\frac{\partial f}{\partial x_i} = \lim_{h \to 0} \frac{f(x_1, \ldots, x_i + h, \ldots, x_n) - f(x_1, \ldots, x_n)}{h}$$
- 在 $\mathbf{w} = (1, 0)$ 处，对我们的直线损失 $L(w_1, w_2) = \|\mathbf{X}\mathbf{w} - \mathbf{y}\|^2$ 做切片，得到 $L(w_1, 0) = 3w_1^2 - 4w_1 + 2$ 与 $L(1, w_2) = 5w_2^2 + 4w_2 + 1$，因此 $\frac{\partial L}{\partial w_1} = 2$ 且 $\frac{\partial L}{\partial w_2} = 4$：

@calculus-partial-derivatives-2
:::

::: {.col .fig}
@fig:calculus-partial-slices
:::
:::
:::

::: {.slide title="梯度向量：最速上升、最速下降与水平曲线"}
[梯度的几何]{.kicker}

::: {.cols .vc}
::: {.col}
- 把全部 $n$ 个偏导数叠起来，构成**梯度** $\nabla_{\mathbf{x}} f(\mathbf{x}) = \big[\frac{\partial f}{\partial x_1}, \ldots, \frac{\partial f}{\partial x_n}\big]^\top \in \mathbb{R}^n$。
- 由柯西–施瓦茨不等式（Cauchy–Schwarz），沿与 $\nabla f(\mathbf{x})$ 夹角为 $\theta$ 的单位向量 $\mathbf{u}$，方向变化率（directional rate of change）为 $D_{\mathbf{u}} f(\mathbf{x}) = \nabla f(\mathbf{x})^\top \mathbf{u} = \|\nabla f(\mathbf{x})\|_2 \cos\theta$：
  - **最速上升（$\theta = 0^\circ$）：**$\nabla f(\mathbf{x})$ 直指上坡。
  - **最速下降（$\theta = 180^\circ$）：**$-\nabla f(\mathbf{x})$ 直指下坡。
  - **与水平曲线（level curve）正交（$\theta = 90^\circ$）：**沿等值线 $f(\mathbf{x}) = c$，有 $D_{\mathbf{u}} f = 0$。
:::

::: {.col .fig}
@fig:calculus-gradient-field
:::
:::
:::

::: {.slide title="多元线性近似与梯度下降的一步"}
[一阶优化]{.kicker}

把全部 $n$ 个坐标同时扰动 $\boldsymbol{\epsilon} \in \mathbb{R}^n$，就是把每条轴上的线性变化加总：

$$f(\mathbf{x} + \boldsymbol{\epsilon}) \approx f(\mathbf{x}) + \nabla_{\mathbf{x}} f(\mathbf{x})^\top \boldsymbol{\epsilon}$$

::: {.cols}
::: {.col}
- **保证局部下降：**取梯度下降步 $\boldsymbol{\epsilon} = -\eta \nabla_{\mathbf{x}} f(\mathbf{x})$，学习率 $\eta > 0$ 较小，则有：
  $$f\big(\mathbf{x} - \eta \nabla_{\mathbf{x}} f(\mathbf{x})\big) \approx f(\mathbf{x}) - \eta \big\|\nabla_{\mathbf{x}} f(\mathbf{x})\big\|_2^2 \le f(\mathbf{x})$$
- 只要 $\nabla_{\mathbf{x}} f(\mathbf{x}) \neq \mathbf{0}$，并且 $\eta$ 小到线性近似仍然成立，每一步都严格减小 $f$。
:::

::: {.col}
- **梯度下降为什么会曲折：**在我们的直线模型上，$\mathbf{w}_0 = [1, 0]^\top$，$\nabla L(\mathbf{w}_0) = [2, 4]^\top$。取 $\eta = 0.1$ 走一步，更新为：
  $$\mathbf{w}_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix} - 0.1 \begin{bmatrix} 2 \\ 4 \end{bmatrix} = \begin{bmatrix} 0.8 \\ -0.4 \end{bmatrix}, \quad L(\mathbf{w}_1) = 0.40 < 1.0$$
- 因为 $-\nabla L$ 垂直于*椭圆*（ellipse）等值线，而不是指向中心 $\mathbf{w}^* = [7/6, -1/2]^\top$，轨迹便沿着山谷曲折下行。
:::
:::
:::

::: {.slide title="多元链式法则与计算有向无环图"}
[复合与有向无环图]{.kicker}

::: {.cols .vc}
::: {.col}
- **单路径链式法则：**当 $z = f(u)$ 且 $u = g(x)$ 时，局部灵敏度沿边的序列 $x \to u \to z$ 相乘：
  $$\frac{dz}{dx} = \frac{dz}{du}\frac{du}{dx}$$
- **有向无环图上的多元链式法则：**当 $y = f(\mathbf{u})$ 依赖于中间节点 $u_1, \ldots, u_m$，且每个 $u_i = g_i(\mathbf{x})$ 依赖于输入 $x_1, \ldots, x_n$ 时：
  $$\frac{\partial y}{\partial x_j} = \sum_{i=1}^m \frac{\partial y}{\partial u_i} \frac{\partial u_i}{\partial x_j} \quad \Longleftrightarrow \quad \nabla_{\mathbf{x}} y = \mathbf{J}^\top \nabla_{\mathbf{u}} y$$
- **图上的规则：**沿从 $x_j$ 到 $y$ 的每条有向路径，把边权（局部导数）相乘，再**对所有并行路径求和**。
:::

::: {.col .fig .big}
@fig:calculus-chain-graph
:::
:::
:::

::: {.slide title="演算示例：在计算有向无环图上把并行路径相加"}
[多元链式法则实例]{.kicker}

::: {.cols .vc}
::: {.col}
对于 $z = u^2 + v$，其中 $u = x_1 x_2$、$v = x_2^2$，取值于 $(x_1, x_2) = (1, 2)$：

- **前向（蓝色）：**$u = 2,\; v = 4 \implies z = 2^2 + 4 = 8$。
- **反向（红色）：**上游伴随（adjoint）为 $\frac{\partial z}{\partial u} = 2u = 4$ 与 $\frac{\partial z}{\partial v} = 1$：
  $$\frac{\partial z}{\partial x_1} = 4 \cdot 2 = 8, \quad \frac{\partial z}{\partial x_2} = 4(1) + 1(4) = 8$$
- 复用 $\frac{\partial z}{\partial u} = 4$，就不必把 $z(x_1, x_2)$ 做符号展开。
:::

::: {.col .fig}
@fig:calculus-parallel-dag
:::
:::
:::

::: {.slide title="矩阵微积分恒等式与向量值雅可比矩阵"}
[向量与矩阵微积分]{.kicker}

| 表达式 | 函数 $f(\mathbf{x})$ | 梯度 / 雅可比矩阵 | 深度学习中的应用 |
| :--- | :--- | :--- | :--- |
| **线性形式** | $\mathbf{a}^\top \mathbf{x}$ | $\nabla_{\mathbf{x}}(\mathbf{a}^\top \mathbf{x}) = \mathbf{a}$ | 线性神经元（neuron） $\mathbf{w}^\top \mathbf{x} + b$ |
| **二次型** | $\mathbf{x}^\top \mathbf{A} \mathbf{x}$ | $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x}$ | 黑塞矩阵（Hessian）项（若 $\mathbf{A} = \mathbf{A}^\top$，则为 $2\mathbf{A}\mathbf{x}$） |
| **平方 $L_2$ 范数** | $\|\mathbf{x}\|_2^2 = \mathbf{x}^\top \mathbf{x}$ | $\nabla_{\mathbf{x}}\|\mathbf{x}\|_2^2 = 2\mathbf{x}$ | 权重衰减（weight decay）与均方误差残差 |
| **最小二乘（least squares）** | $\|\mathbf{X}\mathbf{w} - \mathbf{y}\|_2^2$ | $\nabla_{\mathbf{w}} L = 2\mathbf{X}^\top(\mathbf{X}\mathbf{w} - \mathbf{y})$ | 线性回归的批量（batch）梯度 |
| **向量映射** | $\mathbf{f}: \mathbb{R}^n \to \mathbb{R}^m$ | $\mathbf{J}_{\mathbf{f}}(\mathbf{x}) \in \mathbb{R}^{m \times n},\; (\mathbf{J}_{\mathbf{f}})_{ij} = \frac{\partial f_i}{\partial x_j}$ | 层与层串联：$\mathbf{J}_{\mathbf{f} \circ \mathbf{g}} = \mathbf{J}_{\mathbf{f}}\mathbf{J}_{\mathbf{g}}$ |

::: {.d2l-note}
对任意仿射映射 $\mathbf{u} = \mathbf{A}\mathbf{x} + \mathbf{b}$，有 $\mathbf{J}_{\mathbf{u}}(\mathbf{x}) = \mathbf{A}$，因此把 $\nabla_{\mathbf{u}} y$ 反向传回去时要乘以 $\mathbf{A}^\top$：$\nabla_{\mathbf{x}} y = \mathbf{A}^\top \nabla_{\mathbf{u}} y$。
:::
:::

::: {.slide title="从链式法则到反向传播：向量–雅可比积"}
[前向传播与反向传播]{.kicker}

::: {.cols .vc}
::: {.col}
- **两阶段的图（$\mathbf{w} \to \mathbf{r} \to L$）：**前向传播计算 $\mathbf{r} = \mathbf{X}\mathbf{w} - \mathbf{y}$ 与 $L = \|\mathbf{r}\|_2^2$。
- **反向的向量–雅可比积（vector–Jacobian product, VJP）：**把 $\nabla_{\mathbf{r}} L = 2\mathbf{r}$ 传成 $\nabla_{\mathbf{w}} L = \mathbf{X}^\top (2\mathbf{r})$，代价是 $O(mn)$ 浮点运算次数（FLOPs）：

@calculus-functions-of-many-variables
:::

::: {.col .fig}
@fig:calculus-vjp-pipeline
:::
:::
:::

::: {.slide title="为什么不直接用数值有限差分？"}
[数值求导与解析求导]{.kicker}

::: {.cols .vc}
::: {.col}
在深度学习里，用 $f'(x) \approx \frac{f(x+h) - f(x)}{h}$ 做近似有**两个致命缺陷**：

1. **数值上的 V 形曲线：**
   - **$h$ 太大：**泰勒截断误差按 $O(h)$ 增长（中心差分则为 $O(h^2)$）。
   - **$h$ 太小：**把几乎相等的浮点数 $f(x+h) - f(x)$ 相减，会抹掉尾数（mantissa）的比特（**灾难性抵消**，误差 $\sim \epsilon / h$，使 `float32` 最多只有 $\sim 4$ 位有效数字）。
2. **计算量按 $O(d)$ 爆炸：**扰动 $d = 10^9$ 个权重，每一步需要 **$10^9 + 1$ 次前向传播**，而反向模式（reverse-mode）自动微分（§{sec_autograd}）只需要**一次反向传播**。
:::

::: {.col .fig .big}
@!calculus-finite-differences-2
:::
:::
:::

::: {.slide title="概念检查：梯度、水平曲线与链式法则"}
[检查你的理解]{.kicker}

1. **梯度的几何：**在 $\mathbf{x} = (1, 2)$ 处，$\nabla f(\mathbf{x}) = [3, -4]^\top$。**最速下降**方向上的单位向量 $\mathbf{u}^*$ 是什么，变化率 $D_{\mathbf{u}^*} f(\mathbf{x})$ 是什么，与水平曲线相切的一个向量又是什么？
2. **矩阵微积分的陷阱：**对于非对称的 $\mathbf{A} = [[1, 2], [0, 1]]$ 与 $\mathbf{x} = [1, 1]^\top$，$\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x})$ 是什么？为什么 $2\mathbf{A}\mathbf{x}$ 是错的？
3. **扩展到深度网络：**对于 $d = 10^8$ 个参数，中心差分每一步需要多少次前向传播，反向传播又需要多少次？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $\|\nabla f\|_2 = 5 \implies \mathbf{u}^* = \mathbf{[-3/5,\, 4/5]^\top}$，变化率为 $-\|\nabla f\|_2 = \mathbf{-5}$。切向量：$\mathbf{[4, 3]^\top}$（$3(4) - 4(3) = 0$）。
2. $\nabla_{\mathbf{x}}(\mathbf{x}^\top \mathbf{A} \mathbf{x}) = (\mathbf{A} + \mathbf{A}^\top)\mathbf{x} = \mathbf{[4, 4]^\top}$（因为 $\mathbf{A} \neq \mathbf{A}^\top$，$2\mathbf{A}\mathbf{x} = [6, 2]^\top$ 漏掉了转置之后的乘积法则项）。
3. 中心差分需要 **$2d = 2 \times 10^8$ 次前向传播**；反向传播需要 **1 次前向传播 + 1 次反向传播**（$\approx 2\text{--}3\times$ 一次前向传播）。
:::
:::

::: {.slide title="小结：微积分对象、形状、几何以及在优化中的角色"}
[要点]{.kicker}

| 微积分对象 | 公式 | 形状 | 几何含义 | 在深度学习中的角色 |
| :--- | :--- | :--- | :--- | :--- |
| **导数** $f'(x)$ | $\lim_{h \to 0} \frac{f(x+h)-f(x)}{h}$ | `()` | $x$ 处的切线斜率 | 一维线性近似 $f(x+h) \approx f(x) + f'(x)h$ |
| **偏导数** $\frac{\partial f}{\partial x_i}$ | 把 $x_{j \neq i}$ 固定后的导数 | `()` | 第 $i$ 轴切片的斜率 | 损失对单个权重 $w_i$ 的灵敏度 |
| **梯度** $\nabla_{\mathbf{x}} f(\mathbf{x})$ | $[\partial f/\partial x_1, \ldots, \partial f/\partial x_n]^\top$ | **`(n,)`** | 指向上坡，且 $\perp$ 等值线 | 下降步 $\mathbf{w} \leftarrow \mathbf{w} - \eta \nabla_{\mathbf{w}}\mathcal{L}$ |
| **雅可比矩阵** $\mathbf{J}_{\mathbf{f}}(\mathbf{x})$ | $(\mathbf{J}_{\mathbf{f}})_{ij} = \partial f_i / \partial x_j$ | **`(m, n)`** | 局部线性映射 $\mathbf{J}\mathbf{h}$ | 层与层之间的灵敏度矩阵 |
| **链式法则（向量–雅可比积）** | $\nabla_{\mathbf{x}} y = \mathbf{J}_{\mathbf{u}}(\mathbf{x})^\top \nabla_{\mathbf{u}} y$ | `(n,)` | 对全部有向无环图路径求和 | 反向模式的反向传播（§{sec_autograd}） |
| **有限差分** | $\frac{f(x+h)-f(x-h)}{2h}$ | $2d$ 次求值 | $[x-h, x+h]$ 上的割线斜率 | 在 `float64` 中做单元测试的梯度检验 |
:::
