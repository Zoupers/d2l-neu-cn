# 多元微积分（Multivariable Calculus）
:label:`sec_mdl-multivariable_calculus`

上一节里，我们把损失（loss）当作单独一个权重（weight）的函数来研究，同时把其余每一个权重都固定住。真正的训练（training）从来不是这样。梯度下降（gradient descent）的每一步都同时推动全部权重，因此我们需要知道损失对一次联合移动如何响应，以及哪一次联合移动把它降得最快。拥有一百万个彼此分开的斜率（slope），每个权重一个，本身回答不了这两个问题中的任何一个。

然而在一条并不苛刻的假设下，这些斜率把两个问题都回答了。当损失可微（differentiable）时，由这些斜率组成的向量（vector），称为*梯度*（gradient），在一阶上同时预测每一次小的联合移动的效果，并指向上升最陡的方向。要再进一步，把局部极小值（local minimum）与鞍点（saddle point）区分开，我们需要一张对称的二阶导数（second derivative）表，也就是*海森矩阵*（Hessian），它度量曲面如何弯曲。本节展开这两个对象对一个多元函数说出了什么。程序如何为大型网络实际算出梯度，是另一个问题，:numref:`sec_mdl-chain-rule-graphs` 接下来处理它。

:numref:`sec_calculus` 已经陈述了微分（differentiation）法则，并让梯度派上了用场。这里我们补上基础，很像 :numref:`sec_mdl-single_variable_calculus` 对一个变量所做的那样：我们证明线性近似（linear approximation）何时成立，以及二阶导数如何给临界点（critical point）分类。两则结果承担整个这一节：多元线性模型（model），以及二阶导数检验。关于切平面（tangent plane）的短小节，以及收尾的拉格朗日乘子（Lagrange multiplier）材料，第一次阅读时尽可跳过。全程我们都在一个贯穿的例子上检验每个想法：二元对数和指数（log-sum-exp）函数 $f(x, y) = \log(e^x + e^y)$，取值在 $(0, \log 2)$。它的梯度结果就是熟悉的 softmax。

## 偏导数与梯度（Partial Derivatives and the Gradient）

### 偏导数（Partial Derivatives）

若把除 $w_1$ 以外的每一个权重都冻结，损失就变成单变量的函数。它的普通导数（derivative）就是 :numref:`sec_calculus` 里的*偏导数* $\partial\ell/\partial w_1$：几何上，它是只变动 $w_1$ 所得到的 $\ell$ 的图像的那条一维切片（slice）的斜率。正如一元微积分，这个斜率预测单独在 $w_1$ 上做一个小改变 $\epsilon_1$ 的效果，

$$\ell(w_1+\epsilon_1, w_2, \ldots, w_N) \approx \ell(w_1, w_2, \ldots, w_N) + \epsilon_1 \frac{\partial \ell}{\partial w_1}(w_1, w_2, \ldots, w_N).$$
:eqlabel:`eq_mdl-part_der`

让我们计算贯穿例子 $f(x, y) = \log(e^x + e^y)$ 的偏导数。固定 $y$ 并对 $x$ 求导，得到 $\partial f/\partial x = e^x/(e^x+e^y)$，由对称性（symmetry） $\partial f/\partial y = e^y/(e^x+e^y)$。在点 $(0, \log 2)$ 处，有 $e^x = 1$ 与 $e^y = 2$，因此 $f(0, \log 2) = \log 3 \approx 1.0986$，$\partial f/\partial x = \tfrac13$，$\partial f/\partial y = \tfrac23$。换句话说，单独推动 $y$ 使 $f$ 上升的速度，是单独推动 $x$ 的两倍。

### 可微性与梯度（Differentiability and the Gradient）
:label:`subsec_mdl-gradient`

偏导数告诉我们沿每一条坐标轴的斜率，一次一条。它们并不自动告诉我们所有坐标一起移动时发生什么，例如从 $(0, \log 2)$ 迈出 $\boldsymbol{\epsilon} = (0.01, -0.03)$。很容易猜这两个逐坐标的改变直接相加，给出 $\tfrac13 \cdot 0.01 + \tfrac23 \cdot (-0.03)$。这个猜测实际上是关于 $f$ 在该点附近如何表现的一个很强的断言，它需要一条假设。

这条假设是：在 $\mathbf{w}$ 附近，函数 $\ell$ 看起来是线性的，误差比步长（step size）消失得更快。形式上，若存在一个线性映射（linear map） $\Lambda$，使得

$$
\ell(\mathbf{w} + \boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \Lambda(\boldsymbol{\epsilon}) + o(\|\boldsymbol{\epsilon}\|),
$$
:eqlabel:`eq_mdl-differentiable`

其中 $o(\|\boldsymbol{\epsilon}\|)$ 表示任何一个余项（remainder），它除以 $\|\boldsymbol{\epsilon}\|$ 之后，当 $\boldsymbol{\epsilon} \to \mathbf{0}$ 时趋于零，我们就说 $\ell$ 在 $\mathbf{w}$ 处*可微*。

只要这样的线性映射 $\Lambda$ 存在，偏导数就完全决定了它。在 :eqref:`eq_mdl-differentiable` 里令 $\boldsymbol{\epsilon} = h\mathbf{e}_i$，两边除以 $h$，并令 $h \to 0$，就迫使 $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$。因为 $\Lambda$ 是线性的，它在任何联合步 $\boldsymbol{\epsilon}$ 上的作用便被固定：

$$
\Lambda(\boldsymbol{\epsilon}) = \Lambda\Bigl(\sum_{i=1}^N \epsilon_i \mathbf{e}_i\Bigr) = \sum_{i=1}^N \epsilon_i \frac{\partial \ell}{\partial w_i} = \boldsymbol{\epsilon} \cdot \nabla_{\mathbf{w}} \ell,
\qquad
\nabla_{\mathbf{w}} \ell = \left[\frac{\partial \ell}{\partial w_1}, \ldots, \frac{\partial \ell}{\partial w_N}\right]^\top.
$$

我们把这个由偏导数组成的列向量（column vector） $\nabla_{\mathbf{w}}\ell$ 称为 $\ell$ 的*梯度*。把它代回 :eqref:`eq_mdl-differentiable`，就得到多元线性近似

$$\ell(\mathbf{w} + \boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot \nabla_{\mathbf{w}} \ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|).$$
:eqlabel:`eq_mdl-nabla_use`

把它与一元近似 $f(x+\epsilon) \approx f(x) + \epsilon f'(x)$ 比较：形状完全一样，只是标量（scalar）斜率换成了向量，普通乘法换成了点积（dot product）。梯度是唯一一个向量，它与一步的点积给出 $\ell$ 的一阶改变。在思考梯度的所有方式里，这一条是要记住的。全书中，我们把梯度当作列向量。

回到 $(0, \log 2)$ 处的贯穿例子，有 $\nabla f = [\tfrac13, \tfrac23]^\top$。把 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 代入 :eqref:`eq_mdl-nabla_use`，预测 $f(0.01, \log 2 - 0.03) \approx \log 3 + \tfrac13 \cdot 0.01 - \tfrac23 \cdot 0.03 \approx 1.081946$。注意在*每一个*点 $(x, y)$，$\nabla f$ 的两个分量都为正并且和为一：对数和指数的梯度就是 softmax $\mathbf{p} = \operatorname{softmax}(x, y)$，分量为 $e^x/(e^x+e^y)$ 与 $e^y/(e^x+e^y)$。

值得停下来看一看，为什么可微性所要求的，多于偏导数仅仅存在。考虑 $f(x, y) = 2xy/(x^2+y^2)$，并令 $f(0, 0) = 0$。沿两条坐标轴 $f$ 都恒为零，因此原点处的两个偏导数都是 $0$，留下常数函数 $0$ 作为唯一可能的线性模型。然而沿对角线 $x = y \neq 0$，无论我们离原点多近，都有 $f(x, x) = 1$，因此那里不可能有线性近似成立。这里 $f$ 在原点甚至不连续（continuous），而练习 :exref:`ex_mdl-multivariable-calculus-no-gradient` 表明，即便一个连续函数也可以拥有全部偏导数，却仍然不可微。

幸好，我们很少需要直接检验 :eqref:`eq_mdl-differentiable`。一个方便的充分条件是：所有偏导数在 $\mathbf{w}$ 的一个邻域（neighborhood）里存在，并且在 $\mathbf{w}$ 处连续 :cite:`Rudin.1976`。因为对数和指数的偏导数处处连续，它就处处可微。

可微性的定义只许诺近似误差是 $o(\|\boldsymbol{\epsilon}\|)$，意思是它比 $\|\boldsymbol{\epsilon}\|$ 缩得更快。实践中它快多少？在运行下一个单元格之前，猜一猜：把步 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 缩小十倍时，线性模型的误差按什么因子缩小。下面的实验用普通的 NumPy 来核对。

```{.python .input #multivariable-calculus-imports}
#@tab mxnet
from mxnet import autograd, np as mnp, npx
import numpy as np
npx.set_np()
```

```{.python .input #multivariable-calculus-imports}
#@tab pytorch
import numpy as np
import torch
```

```{.python .input #multivariable-calculus-imports}
#@tab tensorflow
import numpy as np
import tensorflow as tf
```

```{.python .input #multivariable-calculus-imports}
#@tab jax
import numpy as np
import jax
from jax import numpy as jnp
```

```{.python .input #multivariable-calculus-higher-dimensional-differentiation}
def lse(xy):  # f(x, y) = log(e^x + e^y), computed stably
    return np.logaddexp(xy[0], xy[1])

def grad_lse(xy):  # its gradient, the softmax of (x, y)
    return np.exp(xy - lse(xy))

xy0 = np.array([0.0, np.log(2)])
print('gradient:', grad_lse(xy0))
for scale in [1, 0.1, 0.01]:
    eps = scale * np.array([0.01, -0.03])
    linear = lse(xy0) + eps @ grad_lse(xy0)
    true = lse(xy0 + eps)
    print(f'|eps| {np.linalg.norm(eps):.1e}: linear {linear:.8f}, '
          f'true {true:.8f}, gap {true - linear:.3e}')
```

在 $\|\boldsymbol{\epsilon}\| \approx 0.03$ 处，线性模型偏离真值 $1.79 \times 10^{-4}$（只在第四位小数上），而步长每缩小十倍，缺口就缩小一百倍。这意味着误差关于步长是二阶的，比可微性单独所保证的要紧得多。很快，海森矩阵将让我们准确地预测这个缺口（:numref:`subsec_mdl-second-order-taylor`）。

### 方向导数（Directional Derivatives）

到目前为止，我们用梯度来预测小步。它也给出沿任何方向的精确瞬时斜率，而不只是沿坐标轴。取任意单位向量（unit vector） $\mathbf{u}$，把 $\boldsymbol{\epsilon} = h\mathbf{u}$ 代入 :eqref:`eq_mdl-nabla_use`，除以 $h$，再令 $h \to 0$。余项 $o(\|h\mathbf{u}\|)$ 消失，留下

$$
\lim_{h \to 0} \frac{\ell(\mathbf{w} + h\mathbf{u}) - \ell(\mathbf{w})}{h} = \mathbf{u} \cdot \nabla_{\mathbf{w}} \ell(\mathbf{w}).
$$
:eqlabel:`eq_mdl-directional-derivative`

左端的极限是 $\ell$ 沿 $\mathbf{u}$ 的*方向导数*（directional derivative）；右端说，它不过是梯度在 $\mathbf{u}$ 上的投影（projection）。因此单独一个向量就同时编码了每一个可能方向上的斜率。

三个方向说明了我们的贯穿例子在 $(0, \log 2)$ 处的全部表现。沿对角线 $\mathbf{u} = (1, 1)/\sqrt{2}$，斜率是 $(\tfrac13 + \tfrac23)/\sqrt{2} = 1/\sqrt{2} \approx 0.707$。事实上，这个斜率在*每一个*点都相同，因为 $f(x+t, y+t) = \log\bigl(e^t(e^x+e^y)\bigr) = f(x, y) + t$：沿对角线移动距离 $\sqrt{2}\,t$，总是把 $f$ 抬高 $t$。直接逆着梯度，沿 $\mathbf{u} = -(1, 2)/\sqrt{5}$，斜率是 $-(\tfrac13 + \tfrac43)/\sqrt{5} = -\sqrt{5}/3 \approx -0.745$。最后，沿 $\mathbf{u} = (2, -1)/\sqrt{5}$，斜率是 $(\tfrac23 - \tfrac23)/\sqrt{5} = 0$，因此在一阶上，$f$ 沿这个方向完全不变。

## 梯度的几何（The Geometry of Gradients）

### 最速下降（Steepest Descent）
:label:`subsec_mdl-steepest-descent`

梯度下降（:numref:`sec_linear_regression`）把参数（parameter）沿损失下降最快的方向推动一小段距离。由 :eqref:`eq_mdl-directional-derivative`，我们要找的是单位向量 $\mathbf{v}$，使投影 $\mathbf{v}\cdot\nabla\ell$ 尽可能地负。:numref:`sec_calculus` 从 $\mathbf{v}$ 与梯度之间夹角的余弦认出了这个方向；Cauchy–Schwarz 不等式（Cauchy–Schwarz inequality）给出一个更干净的证明，并确认这个方向是唯一的。

**命题（最速上升与最速下降）。** *在任何 $\nabla \ell \neq \mathbf{0}$ 的点，在一切单位向量 $\mathbf{v}$ 中，方向导数 $\mathbf{v}\cdot\nabla \ell$ 由 $\mathbf{v} = \nabla\ell/\|\nabla\ell\|$ 达到最大，由 $\mathbf{v} = -\nabla\ell/\|\nabla\ell\|$ 达到最小。因此 $+\nabla \ell$ 是最速上升（steepest ascent）的方向，$-\nabla \ell$ 是最速下降（steepest descent）的方向。*

**证明。** Cauchy–Schwarz 不等式（:numref:`sec_mdl-geometry-linear-algebraic-ops`）说 $|\mathbf{v}\cdot\mathbf{g}| \le \|\mathbf{v}\|\|\mathbf{g}\|$，等号成立当且仅当 $\mathbf{v}$ 与 $\mathbf{g}$ 共线（collinear）。对单位向量 $\mathbf{v}$ 与 $\mathbf{g} = \nabla \ell$，这就是

$$
-\|\nabla \ell\| \;\le\; \mathbf{v}\cdot\nabla \ell \;\le\; \|\nabla \ell\|.
$$

每一个界都由一个与 $\nabla \ell$ 共线的单位向量唯一地达到：上界由 $\mathbf{v} = \nabla \ell/\|\nabla \ell\|$，下界由 $\mathbf{v} = -\nabla \ell/\|\nabla \ell\|$。$\blacksquare$

在 $(0, \log 2)$ 处的贯穿例子里，最速下降方向是 $-(1, 2)/\sqrt{5}$，斜率 $-\|\nabla f\| = -\sqrt{5}/3 \approx -0.745$，是我们刚才算出的三个斜率里最负的那个。沿 $-\nabla_{\mathbf{w}} \ell$ 迈一步，就得到熟悉的梯度下降更新

$$
\mathbf{w} \leftarrow \mathbf{w} - \eta\,\nabla_{\mathbf{w}} \ell(\mathbf{w}).
$$

注意这个更新并不把梯度归一化。它的步长是 $\eta\|\nabla\ell\|$，靠近极小值时梯度变小，步长也就自然缩短。

很容易忽略：命题里的“单位”指的是*欧氏*（Euclidean）长度为单位，而这是一个建模选择，并不是自然定律。若我们改为把步的每一个坐标的大小约束在至多一，最速下降步就变成逐坐标施加的 $-\operatorname{sign}(\nabla \ell)$。在 $(0, \log 2)$ 处，这一步是 $(-1, -1)$，斜率 $-(\tfrac13 + \tfrac23) = -1$。像 Adam 这样的自适应优化器（optimizer），把更新的每一个坐标除以它尺度的一个滚动估计（:numref:`chap_optimization`），其行为更接近这个符号步，而不是欧氏最速下降。练习 :exref:`ex_mdl-gradient-based-optimization-steepest-other-norms` 探讨其他范数（norm）下的最速下降。

### 梯度与水平集（Gradients and Level Sets）

我们也可以直接从一张等高线图上读出梯度，完全不谈步。$\ell$ 的一个*水平集*（level set）是 $\ell$ 取固定值 $c$ 的全部点的集合。因为沿水平集移动保持 $\ell$ 不变，沿任何切方向的方向导数都应当消失。

**命题（梯度正交于水平集）。** *设 $\ell$ 在 $\mathbf{x}$ 处可微。则 $\nabla \ell(\mathbf{x})$ 正交（orthogonal）于水平集 $\{\mathbf{x}' : \ell(\mathbf{x}') = c\}$ 在 $\mathbf{x}$ 处的每一个切方向，该水平集经过 $\mathbf{x}$。*

**证明。** 向量 $\mathbf{v}$ 在 $\mathbf{x}$ 处*切于*水平集，如果 $\mathbf{v} = \boldsymbol{\gamma}'(0)$，其中 $\boldsymbol{\gamma}(t)$ 是某条落在水平集内的可微曲线，且 $\boldsymbol{\gamma}(0) = \mathbf{x}$。沿这样一条曲线，对一切 $t$ 有 $\ell(\boldsymbol{\gamma}(t)) = c$，因此 $t \mapsto \ell(\boldsymbol{\gamma}(t))$ 在 $t = 0$ 处的导数必须为零。在一阶上，$\boldsymbol{\gamma}(t) = \mathbf{x} + t\mathbf{v} + o(t)$，因此 :eqref:`eq_mdl-nabla_use` 告诉我们这个导数等于 $\mathbf{v}\cdot\nabla \ell(\mathbf{x})$。于是 $\mathbf{v}\cdot\nabla \ell(\mathbf{x}) = 0$。$\blacksquare$

让我们在贯穿例子上核对。过 $(0, \log 2)$ 的 $f$ 的水平集是曲线 $e^x + e^y = 3$。沿它求导给出 $e^x\,dx + e^y\,dy = 0$，因此 $(0, \log 2)$ 处的切方向是 $(e^y, -e^x) = (2, -1)$。与梯度做点积，确认 $(2, -1)\cdot(\tfrac13, \tfrac23) = 0$，也就是我们早先找到的那个斜率为零的方向。

因此在等高线图上，梯度以直角穿过每一条等高线（contour），并指向更大的值。此外，若相邻等高线相差 $\Delta c$、相距 $d$，跨过它们的斜率大约是 $\Delta c/d$，所以等高线挤得最紧的地方，梯度最长（:numref:`fig_mdl-cal-gradient-field`）。

![损失 $\ell$ 的等高线（灰色），以及若干点处的 $\nabla \ell$。每一个梯度都垂直于它的等高线，指向更大的值，并在等高线挤得最紧的地方最长。](../img/mdl-cal-gradient-field.svg)
:label:`fig_mdl-cal-gradient-field`

### 切平面（Tangent Planes）

若从线性近似 :eqref:`eq_mdl-nabla_use` 里丢掉误差项，并把预测的高度写成 $z$，我们就得到 $f$ 的图像在 $\mathbf{x}_0$ 处的*切平面*，

$$
z = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)\cdot(\mathbf{x}-\mathbf{x}_0).
$$
:eqlabel:`eq_mdl-tangent_plane`

对我们的贯穿例子，在 $(0, \log 2)$ 处，这个平面是 $z = \log 3 + \tfrac13 x + \tfrac23 (y - \log 2)$。把 :eqref:`eq_mdl-tangent_plane` 改写成 $\nabla f(\mathbf{x}_0)\cdot(\mathbf{x}-\mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$，立刻看出向量 $[\nabla f(\mathbf{x}_0), -1]^\top$ 是切平面在 $(\mathbf{x}, z)$ 空间里的法向量（normal vector）。丢掉它的高度坐标，留下 $\nabla f(\mathbf{x}_0)$，这就是底平面里水平曲线的法向（:numref:`fig_mdl-tangent-plane`）。

![曲面 $z = f(\mathbf{x})$（蓝色）以及它在一点处的切平面（橙色）。向量 $[-\nabla f, 1]$，也就是 $[\nabla f, -1]$ 的负，垂直于该平面（黑色箭头）。丢掉高度坐标，留下 $\nabla f$ 的一个倍数，它在底平面上（橙色箭头）垂直于过该点的水平曲线（黑色）。](../img/mdl-cal-tangent-plane.svg)
:label:`fig_mdl-tangent-plane`

### 临界点（Critical Points）

深度学习（deep learning）的损失远远复杂到无法用闭式（closed form）极小化，然而线性模型仍然给出每一个极小值都必须服从的必要条件，而梯度下降恰恰停在这个条件成立的地方。在下面的讨论中，假设 $f$ 定义在整个 $\mathbb{R}^n$ 上，并且在 $\mathbf{x}_0$ 处可微。

若 $\nabla f(\mathbf{x}_0) \neq \mathbf{0}$，我们可以逆着它迈步，令 $\boldsymbol{\epsilon} = -\eta\nabla f(\mathbf{x}_0)$，$\eta > 0$。由 :eqref:`eq_mdl-nabla_use`，所得的 $f$ 的改变是 $-\eta\|\nabla f(\mathbf{x}_0)\|^2 + o(\eta)$，对每一个足够小的 $\eta$ 都严格为负。因此 $\mathbf{x}_0$ 不可能是局部极小值；把论证里的符号换成 $+\eta$，就看出它也不可能是局部极大值（local maximum）。因此，**在任何局部极小值或极大值处，$\nabla f(\mathbf{x}_0) = \mathbf{0}$。** 梯度消失的点称为*临界点*。这个一阶条件是必要的，不是充分的，下一个例子说明，要确信我们找到了全局极值，还需要别的东西。

考虑 $\psi(x, y) = x e^{-x^2-y^2}$，这张曲面在 $x > 0$ 处有一座正的山，在 $x < 0$ 处有一个配对的负的坑。它的偏导数是

$$
\frac{\partial \psi}{\partial x} = (1 - 2x^2)\,e^{-x^2-y^2}, \qquad
\frac{\partial \psi}{\partial y} = -2xy\,e^{-x^2-y^2}.
$$

把第二个偏导数设为零，迫使或者 $x = 0$，或者 $y = 0$。因为 $x = 0$ 使第一个偏导数等于 $e^{-y^2} \neq 0$，我们必须有 $y = 0$，然后 $1 - 2x^2 = 0$ 给出 $x = \pm 1/\sqrt{2}$。两个临界点的值是 $\psi(\mp 1/\sqrt{2}, 0) = \mp e^{-1/2}/\sqrt{2} \approx \mp 0.4289$。

然而，要断定 $(-1/\sqrt{2}, 0)$ 是*全局*极小值（global minimum），我们还需要知道全局极小值确实存在。在半径 $R = 2$ 的圆盘之外，指数衰减迫使 $|\psi| \le R e^{-R^2} < 0.04$，而圆盘之内 $\psi(-1/\sqrt{2}, 0) \approx -0.43$。因为 $\psi$ 连续，它在闭圆盘上取得极小值；既然这个极小值低于 $-0.04$，它就不可能落在边界上，而必须是 $\psi$ 在整个 $\mathbb{R}^2$ 上的全局极小值，因此是一个临界点。比较我们的两个候选，就认出 $(-1/\sqrt{2}, 0)$ 是全局极小值，而同一论证认出 $(+1/\sqrt{2}, 0)$ 是全局极大值（global maximum）。跳过存在性的检查，逻辑就垮了：$x^3$ 有单独一个临界点，却在任何地方都没有极小值。

还要注意一阶信息做不到的事：极小值与极大值的梯度都是零，因此单靠梯度无法把它们区分开。为此，我们转向二阶导数（:numref:`subsec_mdl-second-derivative-test`）。

## 海森矩阵（The Hessian）

### 海森矩阵的对称性（Symmetry of the Hessian）
:label:`subsec_mdl-hessian-symmetry`

线性模型只抓住一阶行为。一个临界点是极小值、极大值，还是两者都不是，取决于曲面如何弯离它的切平面，而曲率（curvature）由二阶导数来度量。$n$ 个变量的函数有 $n^2$ 个二阶偏导数，

$$
\frac{\partial^2 f}{\partial x_i \partial x_j} = \frac{\partial}{\partial x_i}\left(\frac{\partial f}{\partial x_j}\right),
$$

我们把它们收进*海森*矩阵

$$\mathbf{H}_f(\mathbf{x}) = \begin{bmatrix} \frac{\partial^2 f}{\partial x_1 \partial x_1} & \cdots & \frac{\partial^2 f}{\partial x_1 \partial x_n} \\ \vdots & \ddots & \vdots \\ \frac{\partial^2 f}{\partial x_n \partial x_1} & \cdots & \frac{\partial^2 f}{\partial x_n \partial x_n} \\ \end{bmatrix}.$$
:eqlabel:`eq_mdl-hess_def`

元素 $(i, j)$ 度量当我们沿坐标 $x_i$ 移动时，第 $j$ 个斜率变化得有多快。海森矩阵也写成 $\nabla^2 f$，当函数和点从上下文已经清楚时，我们就简单地写 $\mathbf{H}$。

对对数和指数，令 $(x_1, x_2) = (x, y)$，再把 softmax 的分量 $p_i = e^{x_i}/(e^{x_1}+e^{x_2})$ 求导一次。应用商法则（quotient rule），得到 $\partial p_i/\partial x_j = p_i\delta_{ij} - p_ip_j$，其中 $\delta_{ij}$ 在 $i = j$ 时为 $1$，否则为 $0$。写成矩阵，

$$
\begin{aligned}
\mathbf{H}_f &= \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top, \\
\mathbf{H}_f(0, \log 2) &= \begin{bmatrix} \tfrac13 - \tfrac19 & -\tfrac29 \\ -\tfrac29 & \tfrac23 - \tfrac49 \end{bmatrix} = \frac{2}{9}\begin{bmatrix} 1 & -1 \\ -1 & 1 \end{bmatrix}.
\end{aligned}
$$
:eqlabel:`eq_mdl-lse-hessian`

这个 $2 \times 2$ 矩阵沿 $(1, 1)$ 的特征值（eigenvalue）为 $0$，沿 $(1, -1)$ 的特征值为 $\tfrac49$。零特征值与我们已经看到的相符：沿对角线 $(1, 1)$，$f(x+t, y+t) = f(x, y) + t$ 完全是线性的，根本没有曲率。这个半正定（positive semidefinite）、奇异（singular）的海森矩阵，我们在二阶导数检验里还会再遇到。

海森矩阵的 $n^2$ 个元素并不是独立的。只要 $f$ 二阶连续可微，求导的次序就无关紧要，海森矩阵是对称的，这是一条称为 Clairaut–Schwarz 定理的经典结果 :cite:`Rudin.1976`。这个对称性至关重要：它经由谱定理（spectral theorem）（:numref:`sec_mdl-eigendecompositions`）保证实特征值与正交的特征向量（eigenvector），从而使二阶导数检验成为可能。

**命题（海森矩阵的对称性；Clairaut–Schwarz）。** *假设 $f$ 的一阶偏导数以及混合偏导数（mixed partial） $\frac{\partial^2 f}{\partial x_i \partial x_j}$ 与 $\frac{\partial^2 f}{\partial x_j \partial x_i}$ 在 $\mathbf{x}$ 附近存在，并假设混合偏导数在 $\mathbf{x}$ 处连续。则*

$$
\frac{\partial^2 f}{\partial x_i \partial x_j}(\mathbf{x}) = \frac{\partial^2 f}{\partial x_j \partial x_i}(\mathbf{x}).
$$

*当这对一切 $i, j$ 成立时，海森矩阵是对称的：$\mathbf{H}_f = \mathbf{H}_f^\top$。*

**证明。** 想法是把两个混合偏导数都实现为*同一个*量的极限，也就是对称的二阶差分

$$
\Delta_h = \frac{f(\mathbf{x}+h\mathbf{e}_i+h\mathbf{e}_j) - f(\mathbf{x}+h\mathbf{e}_i) - f(\mathbf{x}+h\mathbf{e}_j) + f(\mathbf{x})}{h^2},
$$
:eqlabel:`eq_mdl-second-difference`

交换 $i$ 与 $j$，它显然不变。我们的任务是把 $\Delta_h$ 表成在邻近一点取值的混合偏导数。定义单变量函数 $\varphi(t) = f(\mathbf{x}+t\mathbf{e}_i+h\mathbf{e}_j) - f(\mathbf{x}+t\mathbf{e}_i)$，使 $h^2\Delta_h = \varphi(h)-\varphi(0)$。把中值定理（mean value theorem）（:numref:`sec_mdl-mvt`）用两次，先用在 $\varphi$ 上，再沿 $x_j$ 用在 $\varphi'$ 内部的一阶偏导数之差上，就得到介于 $0$ 与 $h$ 之间的数 $\tau$ 与 $\sigma$，使得

$$
\begin{aligned}
\varphi(h)-\varphi(0) &= h\,\varphi'(\tau)
= h\Bigl[\frac{\partial f}{\partial x_i}(\mathbf{x}+\tau\mathbf{e}_i+h\mathbf{e}_j) - \frac{\partial f}{\partial x_i}(\mathbf{x}+\tau\mathbf{e}_i)\Bigr] \\
&= h^2\,\frac{\partial^2 f}{\partial x_j \partial x_i}(\mathbf{x}+\tau\mathbf{e}_i+\sigma\mathbf{e}_j).
\end{aligned}
$$

因此在一个点 $\boldsymbol{\xi}_h$ 处有 $\Delta_h = \frac{\partial^2 f}{\partial x_j \partial x_i}(\boldsymbol{\xi}_h)$，该点位于以 $\mathbf{x}$ 与 $\mathbf{x} + h\mathbf{e}_i + h\mathbf{e}_j$ 为对角的正方形之内，离 $\mathbf{x}$ 的距离至多 $\sqrt{2}\,|h|$。交换 $i$ 与 $j$ 的角色，$\Delta_h$ 不变，并在同一个正方形的另一点给出 $\Delta_h = \frac{\partial^2 f}{\partial x_i \partial x_j}(\boldsymbol{\xi}'_h)$。令 $h \to 0$，混合偏导数在 $\mathbf{x}$ 处的连续性把两个表达式送到 $\mathbf{x}$ 处的两个混合偏导数。因为它们对每一个 $h$ 都相等，它们的极限也必须相等。$\blacksquare$

连续性假设是严格需要的：存在这样的函数，其混合偏导数处处存在，却在原点不连续，并且在那里彼此不一致。

### 二阶泰勒近似（The Second-Order Taylor Approximation）
:label:`subsec_mdl-second-order-taylor`

正如梯度提供 $f$ 最好的线性近似，海森矩阵提供最好的*二次*近似（quadratic approximation）。要看出系数从何而来，先从一条精确的二次式上把它们读出来，会有帮助。取 $f(x_1, x_2) = a + b_1x_1 + b_2x_2 + c_{11}x_1^{2} + c_{12}x_1x_2 + c_{22}x_2^{2}$。在原点计算它的值、梯度与海森矩阵 :eqref:`eq_mdl-hess_def`，得到

$$
f(0,0) = a, \qquad
\nabla f (0,0) = \begin{bmatrix}b_1 \\ b_2\end{bmatrix}, \qquad
\mathbf{H}_f (0,0) = \begin{bmatrix}2 c_{11} & c_{12} \\ c_{12} & 2c_{22}\end{bmatrix},
$$

把这些片段组装起来，就精确地恢复这个多项式：$f(\mathbf{x}) = f(\mathbf{0}) + \nabla f(\mathbf{0}) \cdot \mathbf{x} + \tfrac12\mathbf{x}^\top \mathbf{H}_f(\mathbf{0})\, \mathbf{x}$。因子 $\tfrac12$ 不过是抵消我们对一个平方求导时所产生的因子 $2$。

对一般的函数 $f$，这条二次式不再精确，但把 $f$ 限制到一条线段上，就能看出它有多准。假设 $f$ 在连接 $\mathbf{x}_0$ 与 $\mathbf{x}$ 的线段附近二阶连续可微。把位移写成 $\boldsymbol{\delta} = \mathbf{x} - \mathbf{x}_0$，并考虑单变量切片 $\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$。由线性模型 :eqref:`eq_mdl-nabla_use`，它的一阶导数是 $\varphi'(t) = \sum_i \frac{\partial f}{\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i$。因为这个和里的每一个偏导数本身都可微，再施加同一步，就得到二阶导数：$\varphi''(t) = \sum_{i,j} \delta_j\frac{\partial^2 f}{\partial x_j\partial x_i}(\mathbf{x}_0 + t\boldsymbol{\delta})\,\delta_i = \boldsymbol{\delta}^\top \mathbf{H}_f(\mathbf{x}_0 + t\boldsymbol{\delta})\,\boldsymbol{\delta}$。

现在把带拉格朗日余项（Lagrange remainder）的一元泰勒定理（:numref:`subsec_mdl-taylor-series`）以一次用到 $\varphi$ 上，介于 $0$ 与 $1$ 之间：存在某个 $\tau \in (0, 1)$，使 $\varphi(1) = \varphi(0) + \varphi'(0) + \tfrac12\varphi''(\tau)$。翻译回 $f$，得到

$$
f(\mathbf{x}) = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top \mathbf{H}_f(\boldsymbol{\xi})\,\boldsymbol{\delta}, \qquad \boldsymbol{\xi} = \mathbf{x}_0 + \tau\boldsymbol{\delta}.
$$

这个恒等式是精确的，代价是海森矩阵取在线段上一个未知的中间点 $\boldsymbol{\xi}$，而不是取在 $\mathbf{x}_0$。因为二阶偏导数连续，把 $\mathbf{H}_f(\boldsymbol{\xi})$ 换成 $\mathbf{H}_f(\mathbf{x}_0)$，二次项的改变至多是 $\tfrac12\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}_f(\mathbf{x}_0)\|\,\|\boldsymbol{\delta}\|^2 = o(\|\boldsymbol{\delta}\|^2)$。这就得到*二阶泰勒近似*（second-order Taylor approximation）：

$$
\begin{aligned}
f(\mathbf{x}) &= f(\mathbf{x}_0) + \nabla f (\mathbf{x}_0) \cdot (\mathbf{x}-\mathbf{x}_0) \\
&\quad + \frac{1}{2}(\mathbf{x}-\mathbf{x}_0)^\top \mathbf{H}_f (\mathbf{x}_0) (\mathbf{x}-\mathbf{x}_0) + o(\|\mathbf{x}-\mathbf{x}_0\|^2).
\end{aligned}
$$
:eqlabel:`eq_mdl-second_taylor`

这个二次模型偏离 $f$ 的误差，比步长的平方消失得更快，而且它是具有这个性质的唯一二次式。只要 $f$ 有三阶连续导数，误差关于步长就是三阶的。

沿任何一个方向 $\mathbf{v}$，一步 $t\mathbf{v}$ 产生二次项 $\tfrac{t^2}{2}\mathbf{v}^\top\mathbf{H}\mathbf{v}$。数 $\mathbf{v}^\top\mathbf{H}\mathbf{v} = \tfrac{d^2}{dt^2}f(\mathbf{x}_0 + t\mathbf{v})\big|_{t=0}$ 是*二阶方向导数*（second directional derivative）：它度量 $f$ 沿 $\mathbf{v}$ 的切片的曲率。

现在可以解释第一个代码单元格里线性模型留下的缺口。对从 $(0, \log 2)$ 出发的步 $\boldsymbol{\epsilon} = (0.01, -0.03)$，海森矩阵 :eqref:`eq_mdl-lse-hessian` 预测二阶修正为 $\tfrac12\boldsymbol{\epsilon}^\top\mathbf{H}\boldsymbol{\epsilon} = \tfrac19(\epsilon_1 - \epsilon_2)^2 = \tfrac19 (0.04)^2 \approx 1.78 \times 10^{-4}$，与测得的缺口 $1.786 \times 10^{-4}$ 密切相符。让我们在代码里同时验证 $\mathbf{H}$ 的特征值与所预测的缺口。

```{.python .input #mdl-multivariable-calculus-the-second-order-taylor-approximation-1}
p = grad_lse(xy0)                # the softmax at (0, log 2)
H = np.diag(p) - np.outer(p, p)  # Hessian of log-sum-exp
print('9 H =', (9 * H).round(6).tolist())
print('eigenvalues:', np.linalg.eigvalsh(H).round(6) + 0.0)  # no '-0.'
for scale in [1, 0.1]:
    eps = scale * np.array([0.01, -0.03])
    print(f'|eps| {np.linalg.norm(eps):.1e}: '
          f'predicted gap {0.5 * eps @ H @ eps:.4e}')
```

矩阵和它的特征值 $0$ 与 $\tfrac49$ 都与 :eqref:`eq_mdl-lse-hessian` 相符。预测的缺口 $1.7778 \times 10^{-4}$ 与 $1.7778 \times 10^{-6}$，和测得的 $1.786 \times 10^{-4}$ 与 $1.779 \times 10^{-6}$ 在两到三位有效数字上一致。第一个缺口里大约 $10^{-6}$ 的微小剩余来自三阶项，而当步长缩小十倍时，这个剩余大约下降一千倍，消失到印出来的位数之下。

在对数和指数的例子里，有一个方向完全是平的。让我们看一个两个方向都弯曲的函数：基点 $\mathbf{x}_0 = (-1, 0)$ 处的 $\psi(x, y) = xe^{-x^2-y^2}$。由我们早先算出的偏导数，$\psi(-1, 0) = -e^{-1}$，$\nabla \psi(-1, 0) = (-e^{-1}, 0)$，再求导一次得到 $\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$。把这些代入 :eqref:`eq_mdl-second_taylor`，得到二次模型 $q(x, y) = e^{-1}\bigl(-1 - (x+1) + (x+1)^2 + y^2\bigr)$。如 :numref:`fig_mdl-taylor-quadratic` 所示，曲面与它的二次近似在 $(-1, 0)$ 附近几乎无从分辨，到了更远处才拉开。

![曲面 $z = xe^{-x^2-y^2}$（蓝色）以及它在基点 $(-1, 0)$ 处的二阶泰勒二次式（橙色）。两者在那里的值、斜率与曲率都一致，因此在基点附近几乎无从分辨，到了更远处才分开。](../img/mdl-cal-taylor-quadratic.svg)
:label:`fig_mdl-taylor-quadratic`

若这个二次模型的误差确实是三阶的，把步长加倍应当把缺口大约乘以八。下一个单元格在从 $(-1, 0)$ 出发、每个坐标步长为 $d$ 的点上计算 $\psi$ 与 $q$，以核对这一点。

```{.python .input #multivariable-calculus-hessians}
def psi(x, y):
    return x * np.exp(-x**2 - y**2)

def quad(x, y):  # second-order Taylor model of psi at (-1, 0)
    return np.exp(-1) * (-1 - (x + 1) + (x + 1)**2 + y**2)

for d in [0.0, 0.05, 0.1, 0.3]:  # step d in each coordinate from (-1, 0)
    x, y = -1 + d, d
    print(f'step {d:.2f}: psi = {psi(x, y):.6f}, quadratic = {quad(x, y):.6f}, '
          f'gap = {abs(psi(x, y) - quad(x, y)):.6f}')
```

正如所料，缺口在基点处消失，而把步长从 $0.05$ 加倍到 $0.1$，把它乘以略小于八（从 $0.000119$ 到 $0.000921$），与三阶余项相符。在每一步拟合这条局部二次式，并直接跳到*它*的极小点，就是牛顿法（Newton's method）。:numref:`subsec_mdl-newton` 在一个变量上引入了它，:numref:`subsec_gd-newton` 把它发展成一个多元优化器。

### 二阶导数检验（The Second-Derivative Test）
:label:`subsec_mdl-second-derivative-test`

在临界点 $\mathbf{x}_0$ 处，:eqref:`eq_mdl-second_taylor` 里的线性项消失。因此在 $\mathbf{x}_0$ 附近，函数的行为就像它的二次项，误差为 $o(\|\mathbf{x} - \mathbf{x}_0\|^2)$，所以当我们沿方向 $\mathbf{v}$ 离开时，$f$ 是上升还是下降，由 $\mathbf{v}^\top\mathbf{H}\mathbf{v}$ 的符号支配，只要那份曲率非零。

$\mathbf{H}$ 的特征值把这些符号组织得很干净。因为 $\mathbf{H}$ 对称，谱定理（:numref:`sec_mdl-eigendecompositions`）保证一组特征向量 $\mathbf{q}_i$ 的标准正交基底（orthonormal basis），特征值 $\lambda_i$ 为实数。在这组基底上展开，二次型变成平方的一个简单加权和：

$$
\mathbf{v}^\top \mathbf{H}\mathbf{v} = \sum_{i=1}^n \lambda_i \,(\mathbf{q}_i^\top \mathbf{v})^2.
$$
:eqlabel:`eq_mdl-quadform-eig`

从这个公式，局部几何一眼就能读出。若每一个 $\lambda_i > 0$，曲率在每一个方向上都严格为正，并且至少是 $\lambda_{\min}\|\mathbf{v}\|^2$。若特征值符号混杂，曲面就沿某些特征向量向上弯，沿另一些向下弯。

**命题（二阶条件）。** *设 $f$ 在临界点 $\mathbf{x}_0$ 附近二阶连续可微，并记 $\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$。*

1. *若 $\mathbf{x}_0$ 是局部极小值，则 $\mathbf{H} \succeq 0$（所有特征值都 $\ge 0$）。*
2. *若 $\mathbf{H} \succ 0$（所有特征值都 $> 0$），则 $\mathbf{x}_0$ 是严格局部极小值。*
3. *若 $\mathbf{H}$ 的特征值两种符号都有，则 $\mathbf{x}_0$ 既不是局部极小值也不是局部极大值，无论是否还有零特征值：它是一个鞍点。*

*关于极大值的相应陈述，把命题用到 $-f$ 上即得。当 $\mathbf{H}$ 奇异并且半定（semidefinite）时，情形 2 与情形 3 都不适用，二阶导数检验没有结论。*

**证明。** (1) 反设对某个方向 $\mathbf{v}$ 有 $\mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$。单变量切片 $\varphi(t) = f(\mathbf{x}_0 + t\mathbf{v})$ 有 $\varphi'(0) = \nabla f(\mathbf{x}_0)\cdot\mathbf{v} = 0$ 与 $\varphi''(0) = \mathbf{v}^\top\mathbf{H}\mathbf{v} < 0$。由一元的二阶导数检验，$\varphi$ 在 $t = 0$ 处有严格局部极大值，因此 $f$ 在离 $\mathbf{x}_0$ 任意近处取到严格低于 $f(\mathbf{x}_0)$ 的值，与 $\mathbf{x}_0$ 是局部极小值的假设矛盾。

(2) 这一步需要小心，因为我们必须在所有方向上同时控制余项。利用精确的泰勒恒等式，并令 $\nabla f(\mathbf{x}_0) = \mathbf{0}$，有 $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) = \tfrac12 \boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$，其中 $\boldsymbol{\xi}$ 在从 $\mathbf{x}_0$ 到 $\mathbf{x}_0 + \boldsymbol{\delta}$ 的线段上。把海森矩阵拆成 $\mathbf{H}_f(\boldsymbol{\xi}) = \mathbf{H} + \bigl(\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\bigr)$。由 :eqref:`eq_mdl-quadform-eig`，首项满足 $\boldsymbol{\delta}^\top\mathbf{H}\boldsymbol{\delta} \ge \lambda_{\min}\|\boldsymbol{\delta}\|^2$。由二阶偏导数的连续性，对一切足够小的 $\boldsymbol{\delta}$ 有 $\|\mathbf{H}_f(\boldsymbol{\xi}) - \mathbf{H}\| \le \tfrac12\lambda_{\min}$。把两个界合起来，得到 $f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac12\bigl(\lambda_{\min} - \tfrac12\lambda_{\min}\bigr)\|\boldsymbol{\delta}\|^2 = \tfrac14\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$，对每一个足够小的 $\boldsymbol{\delta} \neq \mathbf{0}$ 成立。

(3) 沿 $\lambda > 0$ 的特征向量，切片 $\varphi$ 满足 $\varphi'(0) = 0$ 与 $\varphi''(0) = \lambda > 0$，因此 $f$ 在离 $\mathbf{x}_0$ 任意近处取到严格大于 $f(\mathbf{x}_0)$ 的值。沿 $\lambda < 0$ 的特征向量，它取到严格更小的值。$\blacksquare$

三条陈述里，第二条是要记住的，也是唯一一条证明真正费事的。还要注意，没有结论的情形并不只是理论上的脚注：沿零特征向量，二次模型完全是平的，更高阶的项做主。例如，$x^2 + y^4$ 与 $x^2 - y^4$ 在原点有同一个海森矩阵 $\operatorname{diag}(2, 0)$，然而前者在那里有严格极小值，后者有一个鞍点（练习 :exref:`ex_mdl-multivariable-calculus-flat` 把这个现象推得更远）。:numref:`fig_mdl-cal-second-derivative-test` 在我们贯穿例子的二次模型上画出全部四种情形。

![二次模型 $\tfrac12\mathbf{v}^\top\mathbf{H}\mathbf{v}$ 的等高线（灰色），其特征向量方向及特征值（虚线），以及下降箭头 $-\mathbf{H}\mathbf{v}$（红色）。(a) $\mathbf{H}\succ 0$：一个极小值，每一支下降箭头都指向内部。(b) $\mathbf{H}\prec 0$：一个极大值。(c) 不定：一个鞍点；下降流沿一个特征向量流入，沿另一个流出。(d) 奇异并且半定：二次模型沿零特征向量是平的，二阶没有结论。](../img/mdl-cal-second-derivative-test.svg)
:label:`fig_mdl-cal-second-derivative-test`

在 :numref:`fig_mdl-cal-second-derivative-test` 里，图 (a) 是 $\psi$ 在 $(-1/\sqrt{2}, 0)$ 处的海森矩阵，等于 $e^{-1/2}\operatorname{diag}(2\sqrt{2}, \sqrt{2})$，而图 (b) 是它在 $(+1/\sqrt{2}, 0)$ 处的负。图 (c) 是 $x^4 + y^4 - 4xy$ 的原点，其海森矩阵为 $\left(\begin{smallmatrix} 0 & -4 \\ -4 & 0 \end{smallmatrix}\right)$。图 (d) 把对数和指数的海森矩阵 :eqref:`eq_mdl-lse-hessian` 纯粹当作一个例子矩阵来复用：对数和指数本身没有临界点，因为它的梯度，也就是 softmax，从不为零。

当我们用数值实现二阶导数检验，并在一个平坦方向上运行它时，会发生什么？由有限差分搭起来的海森矩阵几乎从不产生精确的零特征值，因此我们必须选择一个容差（tolerance），低于它的特征值就当作零。在下一个单元格里，中心混合差分 `fxy` 就是二阶差分 :eqref:`eq_mdl-second-difference`，步长为 $2h$，锚在 $(x-h, y-h)$。

```{.python .input #mdl-multivariable-calculus-the-second-derivative-test}
def hessian(f, x, y, h=1e-4):  # 2x2 Hessian from second differences
    fxx = (f(x + h, y) - 2 * f(x, y) + f(x - h, y)) / h**2
    fyy = (f(x, y + h) - 2 * f(x, y) + f(x, y - h)) / h**2
    fxy = (f(x + h, y + h) - f(x + h, y - h)
           - f(x - h, y + h) + f(x - h, y - h)) / (4 * h**2)
    return np.array([[fxx, fxy], [fxy, fyy]])

def classify(lo, hi, tol=1e-6):  # from the smallest, largest eigenvalue
    if lo > tol:
        return 'minimum'
    if hi < -tol:
        return 'maximum'
    if lo < -tol < tol < hi:
        return 'saddle'
    return 'inconclusive'

quartic = lambda x, y: x**4 + y**4 - 4 * x * y
trough = lambda x, y: x**2 + y**4
for fn, x0 in [(psi, -1 / np.sqrt(2)), (psi, 1 / np.sqrt(2)),
               (quartic, 0.0), (trough, 0.0)]:
    lo, hi = np.linalg.eigvalsh(hessian(fn, x0, 0.0))
    print(f'({x0:+.4f}, 0): eigenvalues {lo:+.3f}, {hi:+.3f} '
          f'-> {classify(lo, hi)}')
```

在 $(-1/\sqrt{2}, 0)$ 处，特征值算出来是 $0.858$ 与 $1.716$（与 $\sqrt{2}e^{-1/2}$ 和 $2\sqrt{2}e^{-1/2}$ 相符），确认了我们早先找到的全局极小值。在 $(+1/\sqrt{2}, 0)$ 处，两者都变号，确认了一个极大值。在 $x^4 + y^4 - 4xy$ 的原点，特征值是 $\pm 4$，给出一个鞍点，其上升与下降的方向 $(1, -1)$ 与 $(1, 1)$ 相对坐标轴是转开的。第四个点才是有教益的。在 $x^2 + y^4$ 的原点，有限差分沿平坦方向返回 $2h^2 = 2 \times 10^{-8}$；因为它低于我们的容差，程序正确地报告“没有结论”，尽管原点是一个严格极小值。二阶信息根本看不见四次的上升，只有容差才阻止数值检验作出相反的断言。

### 高维中的鞍点（Saddles in High Dimension）

在 $n$ 维中，局部极小值要求海森矩阵的全部 $n$ 个特征值都非负，非退化的极小值则要求全部 $n$ 个都严格为正。若一个随机临界点处特征值的符号表现得像独立的抛硬币，全部 $n$ 个都落在正侧的概率是 $2^{-n}$，当 $n$ 很大时已经小得可以忽略。

令人惊讶的是，这个抛硬币启发式其实*高估*了找到极小值的机会。考虑来自高斯正交系综（Gaussian orthogonal ensemble）的随机对称矩阵，其对角元的方差是非对角元的两倍。即使在 $n = 2$，两个特征值都为正的精确概率是 $(1 - 1/\sqrt{2})/2 \approx 0.146$，而不是 $0.25$（练习 :exref:`ex_mdl-multivariable-calculus-random-hessians`）。对大的 $n$，这个概率衰减得远快于指数，像 $\exp\bigl(-\tfrac{\ln 3}{4}n^2\bigr)$ :cite:`Dean.Majumdar.2006`，因为随机对称矩阵的特征值彼此排斥，几乎从不会挤到零的同一侧。

因此在随机的高维景观里，处于典型（高）函数值的临界点压倒性地是鞍点。只有在低函数值处，海森矩阵才向正特征值偏移，使极小值开始占主导 :cite:`Bray.Dean.2007`。神经网络表现出同样的行为：当牛顿法在小型网络的损失曲面上定位临界点时，高损失的临界点是鞍点 :cite:`Dauphin.Pascanu.Gulcehre.ea.2014`。实践中，当优化器在高损失处停滞，一个糟糕的局部极小值是最不可能的解释。优化器可能徘徊在鞍点附近，或者更常见的是，正在穿过一个条件很差的区域，那里的梯度一点也不小。

## 约束优化与拉格朗日乘子（Constrained Optimization and Lagrange Multipliers）
:label:`subsec_mdl-lagrange`

到目前为止，我们的变量可以沿任何方向移动。许多机器学习问题则把参数限制在一张曲面上：归一化到单位长度的权重、约束为和等于一的概率，或者一条曲线上离原点最近的点。在所有这些情形里，我们要在约束 $g(\mathbf{x}) = c$ 下极小化 $f(\mathbf{x})$。无约束条件 $\nabla f = \mathbf{0}$ 不再成立，因为在最好的可行点上，$\nabla f$ 不必消失；它只须对保持在约束曲面上的移动不产生一阶下降。值得注意的是，取代 $\nabla f = \mathbf{0}$ 的东西直接来自水平集的几何，完全不需要任何二阶导数。

设 $f$ 与 $g$ 可微。在一个可行点，容许的无穷小移动是切于约束曲面 $\{g = c\}$ 的方向 $\mathbf{v}$。在约束局部极小值点 $\mathbf{x}^\star$ 处，没有任何容许移动能在一阶上降低 $f$，因此对每一个切方向 $\mathbf{v}$ 有 $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star) \ge 0$。因为 $-\mathbf{v}$ 同样是切方向，我们必须有等号：$\nabla f(\mathbf{x}^\star)$ 正交于每一个切方向。由水平集命题，$\nabla g(\mathbf{x}^\star)$ 也正交于每一个切方向，这就迫使两个梯度共线。

**命题（拉格朗日条件）。** *设 $\mathbf{x}^\star$ 是 $f$ 在 $\{\mathbf{x} : g(\mathbf{x}) = c\}$ 上的局部极小值点。假设 $f$ 在 $\mathbf{x}^\star$ 处可微，$g$ 在 $\mathbf{x}^\star$ 附近连续可微，并且 $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$。则存在一个标量 $\mu$，称为拉格朗日乘子，使得*

$$
\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star).
$$
:eqlabel:`eq_mdl-lagrange-condition`

**证明。** 证明依赖关于约束集的一条几何事实。在最后两个假设下，$\{g = c\}$ 在 $\mathbf{x}^\star$ 附近是一张光滑曲面，并且每一个满足 $\nabla g(\mathbf{x}^\star)\cdot\mathbf{v} = 0$ 的向量 $\mathbf{v}$，都是某条落在 $\{g = c\}$ 内、且 $\boldsymbol{\gamma}(0) = \mathbf{x}^\star$ 的可微曲线 $\boldsymbol{\gamma}$ 的速度 $\boldsymbol{\gamma}'(0)$ :cite:`Rudin.1976`。沿这样一条曲线，单变量函数 $t \mapsto f(\boldsymbol{\gamma}(t))$ 在 $t = 0$ 处有局部极小值，因此它在那里的导数必须为零。正如水平集的证明里那样，这个导数等于 $\mathbf{v}\cdot\nabla f(\mathbf{x}^\star)$。因此 $\nabla f(\mathbf{x}^\star)$ 正交于整个超平面（hyperplane），即正交于 $\nabla g(\mathbf{x}^\star)$ 的那些向量 $\mathbf{v}$ 所张成的超平面。正交于该超平面的向量只能是 $\nabla g(\mathbf{x}^\star)$ 的标量倍数，所以 $\nabla f(\mathbf{x}^\star) = \mu\nabla g(\mathbf{x}^\star)$。$\blacksquare$

几何上，在约束最优处，$f$ 与 $g$ 的梯度平行，这意味着过 $\mathbf{x}^\star$ 的 $f$ 的水平集与约束曲面相切。代数上，把 :eqref:`eq_mdl-lagrange-condition` 的 $n$ 个方程与约束 $g(\mathbf{x}) = c$ 配在一起，就在 $n + 1$ 个未知量 $\mathbf{x}$ 与 $\mu$ 上给出 $n + 1$ 个方程。

作为一个具体例子，让我们找双曲线 $xy = 1$ 上离原点最近的点：我们要在 $g(x, y) = xy = 1$ 的约束下极小化 $f(x, y) = x^2 + y^2$。梯度是 $\nabla f = (2x, 2y)$ 与 $\nabla g = (y, x)$，并且在双曲线上处处 $\nabla g \neq \mathbf{0}$。拉格朗日条件给出 $2x = \mu y$ 与 $2y = \mu x$。把第二个方程代入第一个，得到 $4x = \mu^2 x$，即 $x(4 - \mu^2) = 0$。因为在 $xy = 1$ 上 $x = 0$ 不可能，我们必须有 $\mu = \pm 2$。选取 $\mu = -2$ 迫使 $y = -x$，从而 $xy = -x^2 = 1$，没有实数解。于是只剩下 $\mu = 2$ 与 $x = y$，给出两个候选 $(1, 1)$ 与 $(-1, -1)$，两者都有 $f = 2$。因为在每一支上，当 $x \to 0$ 或 $|x| \to \infty$ 时 $f = x^2 + 1/x^2$ 无界增长，全局极小值必定存在，所以这两个点确实是最近的点。在 $(1, 1)$ 处，圆 $x^2 + y^2 = 2$ 与双曲线相切地吻接，并且 $\nabla f = (2, 2) = 2\,\nabla g$（:numref:`fig_mdl-lagrange-tangency`）。

![$xy = 1$ 上离原点最近的点。在 $(1, 1)$ 处，圆 $x^2+y^2=2$ 与双曲线相切，并且 $\nabla f = (2,2) = 2\nabla g$，因此 $\mu = 2$；镜像解 $(-1,-1)$ 在画面之外。在一个并非最优的可行点，两个梯度指向不同方向，$\nabla f$ 沿约束仍留有一个分量。](../img/mdl-cal-lagrange-tangency.svg)
:label:`fig_mdl-lagrange-tangency`

双曲线让几何容易画出来，但同一个工具把我们直接带回贯穿例子。考虑在概率向量 $\mathbf{p}$ 上、约束 $\sum_i p_i = 1$ 下，极大化 $\mathbf{z}\cdot\mathbf{p} - \sum_i p_i\log p_i$。写出拉格朗日条件，对每一个坐标 $i$ 给出 $z_i - \log p_i - 1 = \mu$，这意味着 $p_i \propto e^{z_i}$。因此最优分布是 softmax，所达到的最大值是对数和指数（:numref:`sec_mdl-lagrangian-duality`）。

正则性（regularity）假设 $\nabla g(\mathbf{x}^\star) \neq \mathbf{0}$ 不能丢掉：没有它，拉格朗日乘子根本不必存在（练习 :exref:`ex_mdl-multivariable-calculus-rayleigh` 给出一个干净的反例）。稍后，:numref:`sec_mdl-constrained-optimization-duality` 经由 KKT 条件（KKT conditions）把这个条件推广到不等式约束，:numref:`sec_mdl-lagrangian-duality` 则发展对偶问题（dual problem）。

本节的每一个结果都把梯度当作已经知道。对黑板上的一个两变量公式，手算它毫不费力。对一个有一百万个权重的神经网络，高效地得到梯度才是困难的部分。

## 小结

一个可微函数在一阶上的改变，是步与它的梯度的点积；仅仅有偏导数并不能保证这一点。几何上，负梯度指向最速下降的方向，梯度则垂直于每一个水平集。再高一阶，对称的海森矩阵定义局部二次近似：在临界点，它的特征值的符号区分极小值、极大值与鞍点，而一个奇异的半定海森矩阵则使检验没有结论。当变量被限制在约束曲面 $g(\mathbf{x}) = c$ 上时，水平集的几何用拉格朗日条件 $\nabla f = \mu\nabla g$ 取代 $\nabla f = \mathbf{0}$。

## 练习

1. **没有梯度的方向导数。** 设当 $(x, y) \neq (0, 0)$ 时 $f(x, y) = x^2 y / (x^2 + y^2)$，并且 $f(0, 0) = 0$。
    1. 证明 $f$ 在原点连续。
    1. 计算 $f$ 在原点的两个偏导数，以及沿每一个单位向量 $\mathbf{u} = [\cos\theta, \sin\theta]^\top$ 在那里的方向导数。
    1. 证明没有任何向量 $\mathbf{g}$ 能把这些方向导数表成 $\mathbf{u}\cdot\mathbf{g}$，因此 $f$ 在原点不可微。:numref:`subsec_mdl-gradient` 中可微性充分条件的哪一条假设失效了？这个函数展示了那里的反例 $2xy/(x^2+y^2)$ 所没有展示的什么？
   :exlabel:`ex_mdl-multivariable-calculus-no-gradient`

1. **细长碗的梯度。** 设 $f(x, y) = x^2 + \kappa y^2$，$\kappa \ge 1$。它的极小值点是原点，$\kappa$ 度量 $f$ 沿 $y$ 比沿 $x$ 弯曲得强多少。
    1. 找一个切于过 $(1, 1)$ 的 $f$ 的水平曲线的方向，验证它正交于 $\nabla f(1, 1)$，并计算 $-\nabla f(1, 1)$ 与从 $(1, 1)$ 指向极小值点的方向 $-[1, 1]^\top$ 之间的夹角。在哪些点 $(x, y) \neq (0, 0)$，负梯度指向极小值点？
    1. 求这个夹角的余弦在一切点 $(x, y) \neq (0, 0)$ 上的最小值，以及取到它的点。（提示：令 $\rho = y/x$，并对 $\rho$ 极小化。）对 $\kappa = 10$ 计算它。当 $\kappa$ 增大时，这个结果对这样一份损失上的梯度下降步意味着什么？

1. **平坦方向。**
    1. 给出 $(x, y)$ 的三个函数，它们在原点有临界点，并且那里的海森矩阵为 $\operatorname{diag}(2, 0)$：一个有严格局部极小值，一个有并非严格的局部极小值，一个没有局部极小值。
    1. 函数 $f(x, y) = (x - y^2)(x - 2y^2)$ 在原点的海森矩阵也是 $\operatorname{diag}(2, 0)$。证明它限制到每一条过原点的直线上，在那里都有严格局部极小值。画出平面上 $f < 0$ 的区域，并证明原点仍然不是 $f$ 的局部极小值。这对通过沿几个方向探测损失来检验临界点意味着什么？
    1. *猴鞍*（monkey saddle） $f(x, y) = x^3 - 3xy^2$ 在原点有一个临界点。计算它在那里的海森矩阵，把 $f$ 写成极坐标，并找出 $f$ 沿哪些方向下降。$\|\nabla f\|$ 随到原点的距离如何缩放，与鞍点 $x^2 - y^2$ 相比如何？这对从两个鞍点各自附近出发的梯度下降意味着什么？
   :exlabel:`ex_mdl-multivariable-calculus-flat`

1. [code] **随机海森矩阵。** ● 局部极小值要求海森矩阵的全部 $n$ 个特征值非负，非退化的则要求它们全部为正；本节的抛硬币启发式把后者放在 $2^{-n}$。在随机对称矩阵 $\mathbf{A} = (\mathbf{G} + \mathbf{G}^\top)/\sqrt{2}$ 上检验这个启发式，其中 $n \times n$ 矩阵 $\mathbf{G}$ 的元素是独立的标准正态变量。
    1. 对 $n = 2$，证明 $s = (a_{11} + a_{22})/2$、$d = (a_{11} - a_{22})/2$ 与 $a_{12}$ 是独立的标准正态变量，并且 $\mathbf{A} \succ 0$ 恰好当 $s > \sqrt{d^2 + a_{12}^2}$。利用三维标准正态分布的旋转对称性精确计算 $P(\mathbf{A} \succ 0)$，并与 $2^{-2}$ 比较。
    1. 用蒙特卡洛（Monte Carlo）对 $n = 1, \ldots, 6$ 估计 $P(\mathbf{A} \succ 0)$：$n \le 5$ 时抽取 $10^6$ 次，$n = 6$ 时分批生成 $10^7$ 次。把 $\log P$ 对 $n$ 作图，并与 $\log 2^{-n}$ 一起画出，再对你的估计拟合一个关于 $n$ 的二次式。:citet:`Dean.Majumdar.2006` 证明对大的 $n$ 有 $\log P \approx -\tfrac{\ln 3}{4} n^2$。把这个系数与你拟合的二次系数比较。启发式是高估还是低估了极小值的概率，它忽略了特征值的哪条性质？
    1. 对大的 $n$，$\mathbf{A}$ 的最小特征值靠近 $-2\sqrt{n}$。对 $n = 5, 10, 20$，找出移位 $\beta$，使得矩阵 $\mathbf{A} + \beta\mathbf{I}$ 中有一半是正定（positive definite）的，并与 $2\sqrt{n}$ 比较。在 :citet:`Bray.Dean.2007` 的随机景观里，临界点处的海森矩阵表现得像这样一个移位矩阵，移位随随机函数在该临界点的值下降而增大。你的结果对低损失的临界点暗示什么？
   :exlabel:`ex_mdl-multivariable-calculus-random-hessians`

1. [extended] **线性网络的鞍点。** ●● 设 $\mathbf{A}$ 是对称的 $n \times n$ 矩阵，特征值 $\lambda_1 > \lambda_2 > \cdots > \lambda_n > 0$，标准正交特征向量 $\mathbf{q}_1, \ldots, \mathbf{q}_n$。一个隐藏单元的线性网络，输入权重 $\mathbf{v}$、输出权重 $\mathbf{u}$，把 $\mathbf{x}$ 映到 $\mathbf{u}\mathbf{v}^\top\mathbf{x}$。在白化输入（whitened inputs）（$\mathbb{E}[\mathbf{x}\mathbf{x}^\top] = \mathbf{I}$）上、以 $\mathbf{A}\mathbf{x}$ 为目标训练时，它的期望平方误差的一半是

   $$\ell(\mathbf{u}, \mathbf{v}) = \tfrac12 \|\mathbf{A} - \mathbf{u}\mathbf{v}^\top\|_F^2.$$

   :citet:`Baldi.Hornik.1989` 证明这种线性网络的局部极小值是全局的。本题导出全部临界点，并把它与 :citet:`Dauphin.Pascanu.Gulcehre.ea.2014` 在非线性网络上测得的损失与指标之间的关系作比较；临界点的*指标*（index）是其海森矩阵负特征值所占的比例。
    1. 计算 $\nabla_{\mathbf{u}} \ell$ 与 $\nabla_{\mathbf{v}} \ell$。证明临界点是原点，以及 $\mathbf{u} = \alpha\mathbf{q}_i$、$\mathbf{v} = (\lambda_i / \alpha)\mathbf{q}_i$（$\alpha \neq 0$）这些点，并计算 $\ell$ 在每一个点处的值。
    1. 计算 $2n \times 2n$ 海森矩阵在平衡点 $\mathbf{u} = \mathbf{v} = \sqrt{\lambda_i}\,\mathbf{q}_i$ 以及在原点处的特征值。（在特征向量基底上，海森矩阵分裂成 $2 \times 2$ 的块，每一块对应沿 $\mathbf{q}_j$ 的、分别在 $\mathbf{u}$ 与 $\mathbf{v}$ 中的一对坐标。）每一个临界点处有多少个特征值为负？用 $\ell$ 的一条对称性解释零特征值，并得出每一个局部极小值都是全局的。
    1. 取 $n = 4$，$(\lambda_1, \ldots, \lambda_4) = (4, 3, 2, 1)$，以及一组随机的标准正交特征向量基底。从许多不同尺度的随机起点运行牛顿法，记录它所到达的每一个临界点的损失与指标。除原点外，每一个临界点处的海森矩阵都是奇异的，因此用最小二乘（least squares）计算每一个牛顿步。像 :citet:`Dauphin.Pascanu.Gulcehre.ea.2014` 的图 1 那样，把损失对指标作图。牛顿法以怎样的频率停在每一种临界点，从小的随机初始化出发的梯度下降又停在哪里？
    1. 用两个隐藏单元，把 $\mathbf{u}\mathbf{v}^\top$ 换成 $\mathbf{U}\mathbf{V}^\top$，使 $\mathbf{U}$ 与 $\mathbf{V}$ 为 $4 \times 2$ 矩阵。由秩一分析预测临界点的损失值，并用牛顿法确认。海森矩阵在这些临界点有多少个零特征值，哪条对称性解释它们？指标是损失的单调函数吗？

1. **拉格朗日乘子与 Rayleigh 商（Rayleigh quotient）。** 设 $\mathbf{A}$ 是对称的 $n \times n$ 矩阵。在 $g(\mathbf{x}) =
   \|\mathbf{x}\|^2 = 1$ 的约束下极大化 $f(\mathbf{x}) =
   \mathbf{x}^\top\mathbf{A}\mathbf{x}$。
    1. 写出拉格朗日条件，并证明它写成 $\mathbf{A}\mathbf{x} = \mu\mathbf{x}$：每一个约束临界点都是单位特征向量，它的乘子就是特征值。
    1. 证明在每一个约束临界点有 $f(\mathbf{x}) = \mu$。为什么约束极大值存在？由此得出极大值是 $\lambda_{\max}(\mathbf{A})$，极小值是 $\lambda_{\min}(\mathbf{A})$。
    1. 对 $\mathbf{A} = \left(\begin{smallmatrix} 2 & 1 \\ 1 & 2 \end{smallmatrix}\right)$，找出极大值点与极小值点及其值，并在一个极大值点验证过它的 $f$ 的水平集与单位圆相切。
    1. $g(\mathbf{x}) = \|\mathbf{x}\|^2$ 在单位球的每一点满足拉格朗日命题的哪一条假设？现在在 $\|\mathbf{x}\|^2 = 0$ 的约束下极小化线性函数 $\mathbf{c}^\top\mathbf{x}$，$\mathbf{c} \neq \mathbf{0}$。极小值点是什么，为什么那里没有任何乘子 $\mu$ 满足 $\nabla f = \mu\nabla g$？
   :exlabel:`ex_mdl-multivariable-calculus-rayleigh`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/413)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1090)
:end_tab:


:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1091)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1091)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §34.2]{.kicker}

多元微积分<br>**偏导数 · 梯度 · 方向导数 · 水平集 · 海森矩阵 · 临界点 · 拉格朗日乘子**
:::
:::

::: {.slide title="跨越百万权重的联合参数移动（Joint Parameter Moves Across Millions of Weights）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **从切片到联合步：** 梯度下降把全部 $N = 10^6$ 个权重同时更新 $\boldsymbol{\epsilon} \in \mathbb{R}^N$。
- **一个向量装下一阶斜率：** 列向量**梯度** $\nabla_{\mathbf{w}}\ell$ 经由 $\boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell$ 预测任何小的联合移动，并指向最速上升。
- **一个矩阵装下曲面曲率：** 对称的**海森矩阵** $\mathbf{H}_\ell$ 抓住沿方向的弯曲，并区分极小值与鞍点。
:::

::: {.col .fig .big}
@fig:ch34-calc-joint-perturbation
:::
:::
:::

::: {.slide title="偏导数与对数和指数基准（Partial Derivatives and the Log-Sum-Exp Benchmark）"}
[坐标切片]{.kicker}

::: {.cols .vc}
::: {.col}
- **坐标切片导数：** 冻结除 $w_i$ 以外的全部坐标，就定义偏导数 $\partial\ell/\partial w_i$。
- **对数和指数 $f(x, y) = \log(e^x + e^y)$：** $\frac{\partial f}{\partial x} = \frac{e^x}{e^x+e^y}$ 与 $\frac{\partial f}{\partial y} = \frac{e^y}{e^x+e^y}$ 构成概率向量 $\mathbf{p} = \operatorname{softmax}(x, y)$。
- **在 $(0, \log 2)$：** $f = \log 3$，并且 $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$。
:::

::: {.col .fig .big}
@fig:ch34-calc-lse-partials
:::
:::
:::

::: {.slide title="多元可微性与梯度（Multivariable Differentiability and the Gradient）"}
[一阶线性模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **多元可微性：** $\ell(\mathbf{w} + \boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|)$。
- **为什么偏导数确定线性映射：** 沿 $\boldsymbol{\epsilon} = h\mathbf{e}_i$ 探测，迫使 $\Lambda(\mathbf{e}_i) = \partial\ell/\partial w_i$，因此 $\Lambda(\boldsymbol{\epsilon}) = \sum_i \epsilon_i \frac{\partial\ell}{\partial w_i}$。
- **在 $(0, \log 2)$ 的联合预测：** 步 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 预测 $\Delta f \approx \tfrac{1}{3}(0.01) + \tfrac{2}{3}(-0.03) = -0.01667$。
:::

::: {.col .fig .big}
@fig:ch34-calc-multivar-gradient
:::
:::
:::

::: {.slide title="为什么只有偏导数并不够（Why Partial Derivatives Alone Do Not Suffice）"}
[可微性的陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **病态脊 $f(x, y) = \frac{2xy}{x^2+y^2}$（$f(0,0)=0$）：** 沿两条坐标轴恒为零（$\partial_x f(0,0) = \partial_y f(0,0) = 0$），却沿对角线 $y = x \neq 0$ 等于 $1$。
- **$C^1$ 充分条件：** 若全部偏导数在 $\mathbf{w}$ 的一个邻域内存在，并且在 $\mathbf{w}$ 处**连续**，则保证 $\ell$ 在 $\mathbf{w}$ 处可微。
:::

::: {.col .fig .big}
@fig:ch34-calc-ridge-counterexample
:::
:::
:::

::: {.slide title="经验核对：线性误差按 O(‖ε‖²) 缩小（Empirical Check: Linear Error Shrinks as O(‖ε‖²)）"}
[数值验证]{.kicker}

可微性只保证线性近似的误差是 $o(\|\boldsymbol{\epsilon}\|)$，但对对数和指数这样的光滑函数，把步 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 截短十倍，缺口就缩小一百倍：

@!multivariable-calculus-higher-dimensional-differentiation

::: {.d2l-note}
在 $\|\boldsymbol{\epsilon}\| = 3.2 \times 10^{-2}$ 处，线性模型偏离 $1.786 \times 10^{-4}$；把 $\|\boldsymbol{\epsilon}\|$ 缩小 $10\times$ 与 $100\times$，缺口降到 $1.779 \times 10^{-6}$ 与 $1.778 \times 10^{-8}$，展示二次的 $O(\|\boldsymbol{\epsilon}\|^2)$ 误差衰减。
:::
:::

::: {.slide title="方向导数：沿任意射线的斜率（Directional Derivatives: Slopes Along Any Ray）"}
[梯度的投影]{.kicker}

::: {.cols .vc}
::: {.col}
- **方向导数公式：** 对任何单位向量 $\mathbf{u}$（$\|\mathbf{u}\|_2 = 1$），$D_{\mathbf{u}}\ell(\mathbf{w}) = \lim_{h \to 0}\frac{\ell(\mathbf{w}+h\mathbf{u})-\ell(\mathbf{w})}{h} = \mathbf{u}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w})$。
- **在 $(0, \log 2)$、$\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$ 的三条射线：**
  - 平移射线 $(1, 1)/\sqrt{2}$ 给出 $+1/\sqrt{2} \approx +0.707$。
  - 最速下降 $-(1, 2)/\sqrt{5}$ 给出 $-\sqrt{5}/3 \approx -0.745$。
  - 等高线切向 $(2, -1)/\sqrt{5}$ 给出 $0$。
:::

::: {.col .fig .big}
@fig:ch34-calc-directional-rays
:::
:::
:::

::: {.slide title="经由 Cauchy–Schwarz 的最速下降（Steepest Descent via Cauchy-Schwarz）"}
[一阶优化]{.kicker}

::: {.cols .vc}
::: {.col}
- **方向斜率上的 Cauchy–Schwarz 界：** 对任何单位向量 $\mathbf{v}$（$\|\mathbf{v}\|_2 = 1$），
  $$-\|\nabla \ell\|_2 \le \mathbf{v} \cdot \nabla \ell \le \|\nabla \ell\|_2$$
- **唯一的最速方向：** 上界由 $\mathbf{v} = +\nabla \ell / \|\nabla \ell\|_2$ 唯一达到（最速上升），下界由 $\mathbf{v} = -\nabla \ell / \|\nabla \ell\|_2$ 唯一达到（最速下降）。
- **对范数的依赖（SGD 与 Adam）：** “最速”取决于约束步长的范数：在 $\ell_\infty$ 盒子约束 $\|\mathbf{v}\|_\infty \le 1$ 下，最速下降步是逐坐标的 $-\operatorname{sign}(\nabla \ell)$，与 Adam 的归一化更新很接近。
:::

::: {.col .fig}
![](../img/mdl-cal-gradient-field.svg){width=100%}
:::
:::
:::

::: {.slide title="梯度正交于水平集（Gradients Stand Orthogonal to Level Sets）"}
[等高线几何]{.kicker}

::: {.cols .vc}
::: {.col}
- **经由水平集曲线的证明：** 对 $\{\ell(\mathbf{x}) = c\}$ 内任何曲线 $\boldsymbol{\gamma}(t)$，若 $\boldsymbol{\gamma}(0) = \mathbf{x}$、速度 $\mathbf{v} = \boldsymbol{\gamma}'(0)$，对 $\ell(\boldsymbol{\gamma}(t)) = c$ 求导给出 $0 = \mathbf{v}\cdot\nabla\ell(\mathbf{x})$。
- **在 $(0, \log 2)$ 的对数和指数核对：** 水平曲线 $e^x + e^y = 3$ 的切向是 $\mathbf{v} = (e^y, -e^x) = (2, -1)$，正交于 $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$。
:::

::: {.col .fig .big}
@fig:ch34-calc-level-set-orthogonality
:::
:::
:::

::: {.slide title="损失曲面的切平面（Tangent Planes to Loss Surfaces）"}
[曲面的线性化]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性近似的图像：** 从一阶展开中丢掉 $o(\|\mathbf{x} - \mathbf{x}_0\|)$ 余项，就定义曲面 $z = f(\mathbf{x})$ 在 $\mathbf{x}_0$ 处的**切平面**：
  $$z = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0) \cdot (\mathbf{x} - \mathbf{x}_0)$$
- **三维曲面法向与二维等高线法向：** 把平面改写成 $\nabla f(\mathbf{x}_0) \cdot (\mathbf{x} - \mathbf{x}_0) - (z - f(\mathbf{x}_0)) = 0$，表明 $[\nabla f(\mathbf{x}_0), -1]^\top$（或 $[-\nabla f(\mathbf{x}_0), 1]^\top$）是 $(\mathbf{x}, z)$ 空间里切平面的法向。
- **水平切片：** 把这个三维法向投影到底平面，丢掉 $z$ 分量，留下垂直于水平曲线的 $\nabla f(\mathbf{x}_0)$。
:::

::: {.col .fig}
![](../img/mdl-cal-tangent-plane.svg){width=100%}
:::
:::
:::

::: {.slide title="临界点与全局存在性检查（Critical Points and Global Existence Checks）"}
[一阶最优性]{.kicker}

::: {.cols .vc}
::: {.col}
- **临界点（$\nabla f(\mathbf{x}_0) = \mathbf{0}$）：** 对 $\psi(x, y) = x e^{-x^2 - y^2}$，令 $\nabla\psi = \mathbf{0}$ 迫使 $y = 0$ 且 $x = \pm 1/\sqrt{2}$（$\psi \approx \mp 0.4289$）。
- **为什么全局检查是必须的：** 单靠 $\nabla f = \mathbf{0}$ 并不能证明极小值存在（$x^3$ 在 $0$ 处）。
- **紧圆盘界：** 在 $R = 2$ 之外，$|\psi| \le 2e^{-4} < 0.04$，因此极值定理（extreme value theorem）保证 $(-1/\sqrt{2}, 0)$ 是全局极小值。
:::

::: {.col .fig .big}
@fig:ch34-calc-critical-disc-bound
:::
:::
:::

::: {.slide title="海森矩阵与对数和指数的曲率（The Hessian Matrix and Log-Sum-Exp Curvature）"}
[二阶偏导数]{.kicker}

::: {.cols .vc}
::: {.col}
- **海森矩阵的元素：** $[\mathbf{H}_f(\mathbf{x})]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j}(\mathbf{x})$ 度量当我们沿轴 $i$ 移动时，斜率 $j$ 变化得有多快。
- **对数和指数的海森矩阵：** 对 $p_i = e^{x_i}/\sum_k e^{x_k}$ 求导，给出 $\mathbf{H}_f(\mathbf{x}) = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$。
- **在 $(0, \log 2)$ 的谱：** 沿 $(1, 1)^\top$ 的特征值为 $0$（平坦的平移射线），沿 $(1, -1)^\top$ 为 $\tfrac{4}{9}$。
:::

::: {.col .fig .big}
@fig:ch34-calc-hessian-lse
:::
:::
:::

::: {.slide title="海森矩阵的对称性：Clairaut–Schwarz 定理（Symmetry of the Hessian: Clairaut-Schwarz Theorem）"}
[混合偏导数]{.kicker}

::: {.cols .vc}
::: {.col}
- **Clairaut–Schwarz 定理：** 当混合偏导数 $\partial^2_{ij}f$ 与 $\partial^2_{ji}f$ 在 $\mathbf{x}$ 处连续时，它们相等，因此 $\mathbf{H}_f(\mathbf{x}) = \mathbf{H}_f(\mathbf{x})^\top$。
- **对称二阶差分的证明：** 两种次序都是同一个 $i \leftrightarrow j$ 对称的四角比 $\Delta_h$ 的极限。
- **谱定理的回报：** 每一个 $C^2$ 海森矩阵都有实特征值与一组标准正交的特征基底。
:::

::: {.col .fig .big}
@fig:ch34-calc-clairaut-schwarz
:::
:::
:::

::: {.slide title="多元二阶泰勒展开（The Multivariable Second-Order Taylor Expansion）"}
[二次近似]{.kicker}

::: {.cols .vc}
::: {.col}
- **化到一元切片（$\varphi(t) = f(\mathbf{x}_0 + t\boldsymbol{\delta})$）：** $\varphi'(t) = \nabla f\cdot\boldsymbol{\delta}$，并且 $\varphi''(t) = \boldsymbol{\delta}^\top\mathbf{H}_f\boldsymbol{\delta}$。
- **精确的拉格朗日形式：** 对线段上的某个 $\boldsymbol{\xi}$，$f(\mathbf{x}_0 + \boldsymbol{\delta}) = f(\mathbf{x}_0) + \nabla f(\mathbf{x}_0)\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}_f(\boldsymbol{\xi})\boldsymbol{\delta}$。
- **局部二次碗：** 把 $\mathbf{H}_f(\boldsymbol{\xi})$ 换成 $\mathbf{H}_f(\mathbf{x}_0)$，留下 $o(\|\boldsymbol{\delta}\|^2)$ 余项（对 $C^3$ 则为 $O(\|\boldsymbol{\delta}\|^3)$）。
:::

::: {.col .fig .big}
@fig:ch34-calc-second-order-taylor
:::
:::
:::

::: {.slide title="用海森矩阵预测线性模型的缺口（Predicting the Linear Model Gap with the Hessian）"}
[二阶精度]{.kicker}

对 $(0, \log 2)$ 处、步为 $\boldsymbol{\epsilon} = (0.01, -0.03)$ 的对数和指数，二次项 $\tfrac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H}_f \boldsymbol{\epsilon} = \tfrac{1}{9}(\epsilon_1 - \epsilon_2)^2$ $= \tfrac{1}{9}(0.04)^2$ $\approx 1.7778 \times 10^{-4}$ 把测得的缺口 $1.786 \times 10^{-4}$ 预测到两位数字（相差在 0.5% 以内）：

@!mdl-multivariable-calculus-the-second-order-taylor-approximation-1

::: {.d2l-note}
真缺口与 $\tfrac{1}{2}\boldsymbol{\epsilon}^\top \mathbf{H}_f \boldsymbol{\epsilon}$ 之间微小的剩余差（$\approx 8 \times 10^{-7}$）是三阶的 $O(\|\boldsymbol{\epsilon}\|^3)$ 泰勒项，当 $\|\boldsymbol{\epsilon}\|$ 缩小十倍时，它下降一千倍。
:::
:::

::: {.slide title="看一张弯曲曲面和它的泰勒碗（Visualizing a Curved Surface and Its Taylor Bowl）"}
[三维二次拟合]{.kicker}

::: {.cols .vc}
::: {.col}
- **$\psi(x, y) = x e^{-x^2 - y^2}$ 在 $(-1, 0)$ 的二次模型：** 由 $\psi(-1, 0) = -e^{-1}$、$\nabla \psi(-1, 0) = (-e^{-1}, 0)^\top$ 与 $\mathbf{H}_\psi(-1, 0) = 2e^{-1}\mathbf{I}$，二阶泰勒二次式是：
  $$q(x, y) = e^{-1}\bigl(-1 - (x + 1) + (x + 1)^2 + y^2\bigr)$$
- **几何上的一致：** 在 $(-1, 0)$ 附近，曲面 $z = \psi(x, y)$（蓝色）与它的泰勒抛物面 $z = q(x, y)$（橙色）在值、梯度与曲率上一致。
:::

::: {.col .fig}
![](../img/mdl-cal-taylor-quadratic.svg){width=100%}
:::
:::
:::

::: {.slide title="验证泰勒碗的三次余项缩放（Verifying Cubic Remainder Scaling of the Taylor Bowl）"}
[三阶余项]{.kicker}

在离开 $(-1, 0)$ 的步 $(-1 + d, d)$ 上计算 $\psi(x, y)$ 与它的二阶二次近似 $q(x, y)$，确认余项按 $O(d^3)$ 缩放：

@!multivariable-calculus-hessians

::: {.d2l-note}
把坐标步长 $d$ 从 $0.05$ 加倍到 $0.10$，把缺口 $|\psi - q|$ 乘以接近 $8 = 2^3$（$0.000119 \to 0.000921$）。在每一步直接跳到这个局部二次模型的极小点，就是多元牛顿法。
:::
:::

::: {.slide title="经由特征值的二阶导数检验（The Second-Derivative Test via Eigenvalues）"}
[临界点的分类]{.kicker}

在临界点 $\nabla f(\mathbf{x}_0) = \mathbf{0}$，把 $\mathbf{v}$ 在对称海森矩阵 $\mathbf{H} = \mathbf{H}_f(\mathbf{x}_0)$ 的标准正交特征基底 $\{(\lambda_i, \mathbf{q}_i)\}$ 上展开，就把二次型对角化：

$$\mathbf{v}^\top \mathbf{H} \mathbf{v} = \sum_{i=1}^n \lambda_i (\mathbf{q}_i^\top \mathbf{v})^2$$

::: {.d2l-note .rule}
**命题（在 $\nabla f(\mathbf{x}_0) = \mathbf{0}$ 处的二阶最优性条件）：**

1. **局部极小值的必要条件：** 若 $\mathbf{x}_0$ 是局部极小值，则 $\mathbf{H} \succeq 0$（全部 $\lambda_i \ge 0$）。
2. **严格局部极小值的充分条件：** 若 $\mathbf{H} \succ 0$（全部 $\lambda_i > 0$），则对小的 $\boldsymbol{\delta} \ne \mathbf{0}$，$f(\mathbf{x}_0 + \boldsymbol{\delta}) - f(\mathbf{x}_0) \ge \tfrac{1}{4}\lambda_{\min}\|\boldsymbol{\delta}\|^2 > 0$，因此 $\mathbf{x}_0$ 是严格局部极小值（若 $\mathbf{H} \prec 0$，则为严格局部极大值）。
3. **鞍点：** 若 $\mathbf{H}$ 同时有严格为正与严格为负的特征值，$f$ 沿正特征向量上升、沿负特征向量下降，因此 $\mathbf{x}_0$ 是一个**鞍点**。
:::
:::

::: {.slide title="临界点处的四种曲率情形（Four Curvature Regimes at Critical Points）"}
[几何分类]{.kicker}

![](../img/mdl-cal-second-derivative-test.svg){width=92%}

- **(a) $\mathbf{H} \succ 0$（局部极小值）：** 全部特征值为正（$\psi$ 在 $(-1/\sqrt{2}, 0)$）；等高线是椭圆，$-\mathbf{H}\mathbf{v}$ 指向内部。
- **(b) $\mathbf{H} \prec 0$（局部极大值）：** 全部特征值为负（$\psi$ 在 $(+1/\sqrt{2}, 0)$）；曲面沿所有方向向下弯。
- **(c) 不定的 $\mathbf{H}$（鞍点）：** 符号混杂（在 $\mathbf{0}$ 处的 $x^4 + y^4 - 4xy$ 上 $\lambda = \pm 4$）；双曲等高线沿一条轴流入、沿另一条轴流出。
- **(d) 奇异半定的 $\mathbf{H}$（没有结论）：** 零特征值把控制权留给更高阶的项（$x^2 + y^4$ 是极小值，$x^2 - y^4$ 是鞍点，然而两者都有 $\mathbf{H}(\mathbf{0}) = \operatorname{diag}(2, 0)$）。
:::

::: {.slide title="数值分类与平坦方向的陷阱（Numerical Classification and Flat-Direction Traps）"}
[有限差分海森矩阵]{.kicker}

由中心二阶差分计算一个 $2 \times 2$ 海森矩阵，并按特征值给临界点分类，需要一个正的零容差 `tol`，这样沿平坦四次方向的有限差分截断误差才不会被误认为真正的曲率：

@!mdl-multivariable-calculus-the-second-derivative-test

::: {.d2l-note .warn}
在槽 $x^2 + y^4$ 的 $(0, 0)$ 处，真正的二阶偏导数 $\partial_{yy} f(0, 0)$ 是 $0$，但步长 $h = 10^{-4}$ 的有限差分返回 $2h^2 = 2 \times 10^{-8} > 0$。设置 `tol=1e-6` 正确地把二阶检验标为**没有结论**。
:::
:::

::: {.slide title="为什么鞍点主导高维景观（Why Saddles Dominate High-Dimensional Landscapes）"}
[随机矩阵理论]{.kicker}

::: {.cols .vc}
::: {.col}
- **随机海森矩阵中的特征值排斥：** 在 $n$ 维中，局部极小值要求全部 $n$ 个特征值都为正。对 GOE 随机对称矩阵，$P(\mathbf{H} \succ 0) \sim \exp(-\frac{\ln 3}{4}n^2) \ll 2^{-n}$。
- **损失与指标（Dauphin 等，2014）：** 高损失的临界点压倒性地是鞍点（负 $\lambda_i$ 的比例高），而局部极小值集中在全局最小损失的底部附近。
:::

::: {.col .fig .big}
@fig:ch34-calc-highd-saddles
:::
:::
:::

::: {.slide title="约束优化与拉格朗日乘子（Constrained Optimization and Lagrange Multipliers）"}
[约束曲面]{.kicker}

::: {.cols .vc}
::: {.col}
- **把 $\mathbf{x}$ 限制在 $\{g(\mathbf{x}) = c\}$：** 在约束局部最优 $\mathbf{x}^\star$ 处，任何切于约束曲面的移动 $\mathbf{v}$ 必须使 $f$ 的一阶改变为零，因此 $\mathbf{v} \cdot \nabla f(\mathbf{x}^\star) = 0$。
- **梯度在相切处共线：** 因为 $\nabla g(\mathbf{x}^\star) \ne \mathbf{0}$ 是约束曲面的法向，每一个正交于 $\nabla g(\mathbf{x}^\star)$ 的向量也正交于 $\nabla f(\mathbf{x}^\star)$，这就迫使**拉格朗日条件**：
  $$\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star)$$
- **算例（在 $xy = 1$ 上 $\min x^2 + y^2$）：** $(2x, 2y) = \mu(y, x)$ 配上 $xy = 1$，给出 $\mu = 2$，以及平方距离为 $2$ 的最近点 $\pm(1, 1)$。
:::

::: {.col .fig}
![](../img/mdl-cal-lagrange-tangency.svg){width=100%}
:::
:::
:::

::: {.slide title="概念检查：多元微积分（Concept Check: Multivariable Calculus）"}
[复习与练习]{.kicker}

检验你对方向导数、海森特征值与拉格朗日乘子的理解：

1. **方向导数与水平集：** 在 $(0, \log 2)$，对数和指数有 $\nabla f = (\tfrac{1}{3}, \tfrac{2}{3})^\top$。在一切单位向量 $\mathbf{u}$ 上，方向导数 $D_{\mathbf{u}}f$ 的最大可能值是多少，它沿哪个单位向量 $\mathbf{u}$ 达到？
2. **海森矩阵的分类：** 设 $\nabla f(\mathbf{x}_0) = \mathbf{0}$，并且 $\mathbf{H}_f(\mathbf{x}_0) = \begin{bmatrix} 1 & 3 \\ 3 & 1 \end{bmatrix}$。$\mathbf{x}_0$ 是局部极小值、局部极大值，还是鞍点？
3. **最大熵的拉格朗日乘子：** 在 $g(\mathbf{p}) = \sum_i p_i = 1$ 的约束下极大化 $\mathbf{z} \cdot \mathbf{p} - \sum_i p_i \log p_i$，给出 $z_i - \log p_i - 1 = \mu$。哪个概率分布 $\mathbf{p}^\star$ 解出它？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 由 Cauchy–Schwarz，最大方向导数是 $\|\nabla f\|_2 = \sqrt{(1/3)^2 + (2/3)^2} = \sqrt{5}/3 \approx 0.745$，沿 $\mathbf{u} = \nabla f / \|\nabla f\|_2 = \frac{1}{\sqrt{5}}(1, 2)^\top$ 达到。
2. $\mathbf{H}_f(\mathbf{x}_0)$ 的迹为 $2$，行列式为 $1 - 9 = -8 < 0$（沿 $(1,1)^\top$ 的特征值 $\lambda_1 = 4 > 0$，沿 $(1,-1)^\top$ 的 $\lambda_2 = -2 < 0$）。因为特征值符号相反，$\mathbf{x}_0$ 是一个**鞍点**，尽管对角元为正。
3. 解 $z_i - \log p_i - 1 = \mu$ 给出 $p_i = e^{z_i - 1 - \mu} \propto e^{z_i}$；归一化使 $\sum_i p_i = 1$，得到 **softmax** 分布 $p_i^\star = e^{z_i} / \sum_k e^{z_k}$。
:::
:::

::: {.slide title="小结：多元微积分工具箱（Summary: Multivariable Calculus Toolkit）"}
[要点]{.kicker}

| 数学对象 / 法则 | 公式与条件 | 几何与深度学习中的含义 |
| :--- | :--- | :--- |
| **多元线性模型** | $\ell(\mathbf{w}+\boldsymbol{\epsilon}) = \ell(\mathbf{w}) + \boldsymbol{\epsilon}\cdot\nabla_{\mathbf{w}}\ell(\mathbf{w}) + o(\|\boldsymbol{\epsilon}\|)$ | 当偏导数连续（$C^1$）时成立；预测联合的权重移动 |
| **方向导数** | $D_{\mathbf{u}}\ell(\mathbf{w}) = \mathbf{u} \cdot \nabla_{\mathbf{w}}\ell(\mathbf{w})$（$\|\mathbf{u}\|_2 = 1$） | 沿射线 $\mathbf{u}$ 的瞬时斜率；界在 $[-\|\nabla\ell\|_2, +\|\nabla\ell\|_2]$ 内 |
| **最速下降与等高线** | $\mathbf{u}^\star = -\nabla\ell / \|\nabla\ell\|_2$；$\mathbf{v}_{\text{tangent}} \cdot \nabla\ell = 0$ | $-\nabla\ell$ 垂直于水平集 $\{\ell = c\}$ 指向下山 |
| **对称海森矩阵 $\mathbf{H}_f$** | $[\mathbf{H}_f]_{ij} = \frac{\partial^2 f}{\partial x_i \partial x_j} = \frac{\partial^2 f}{\partial x_j \partial x_i}$ | 抓住曲面曲率；对对数和指数，$\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$ |
| **二阶泰勒模型** | $f(\mathbf{x}_0+\boldsymbol{\delta}) \approx f(\mathbf{x}_0) + \nabla f\cdot\boldsymbol{\delta} + \tfrac{1}{2}\boldsymbol{\delta}^\top\mathbf{H}_f\boldsymbol{\delta}$ | 局部二次碗；解释切平面 $O(\|\boldsymbol{\delta}\|^2)$ 的缺口 |
| **二阶导数检验** | 在 $\nabla f(\mathbf{x}_0)=\mathbf{0}$ 处 $\mathbf{v}^\top\mathbf{H}\mathbf{v} = \sum_i \lambda_i (\mathbf{q}_i^\top\mathbf{v})^2$ | $\lambda_i > 0 \Rightarrow$ 严格极小；$\lambda_i < 0 \Rightarrow$ 严格极大；符号混杂 $\Rightarrow$ 鞍点 |
| **拉格朗日乘子** | 在 $g(\mathbf{x}) = c$ 上 $\nabla f(\mathbf{x}^\star) = \mu\,\nabla g(\mathbf{x}^\star)$ | $f$ 的水平集与约束曲面相切（$\nabla g(\mathbf{x}^\star) \ne \mathbf{0}$） |
:::
