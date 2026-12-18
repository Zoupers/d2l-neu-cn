# 计算图上的链式法则（The Chain Rule on Computational Graphs）
:label:`sec_mdl-chain-rule-graphs`

本书里的每一次训练步，都从一个调用开始，`backward()` 或 `grad`，它返回损失（loss）关于网络中每一个权重（weight）的斜率（slope）。在 :numref:`sec_mdl-multivariable_calculus` 里我们看到了这些斜率的含义：它们合在一起构成梯度（gradient），也就是那个向量，它预测参数（parameter）的任何小的联合移动下损失如何变化。我们还没有解释的是，一个程序如何在大约评估网络几次的时间内，算出这成百万个斜率。朴素的做法是一次拨动一个权重，并对每一次扰动重新跑一遍网络，这需要对每个权重单独走一遍，很快就不可行。

链式法则（chain rule）好得多，而且在写下任何代数之前，原因就很容易看出来。神经网络是简单函数的深层复合，因此关于它许多权重的导数（derivative）几乎共享全部工作：每一个权重的影响都必须穿过后面的层才能到达损失。一个嵌套的公式把这份共享结构藏起来，而*计算图*（computational graph）把它摊开：每个中间值一个节点，每一处直接依赖一条有向边。放到图上看，链式法则变成对路径求和，而利用共享的工作，就等于选择如何把这个和分组。从输出向后把路径分组，就在一次扫描里得到关于每一个输入的导数。这样的分组就是反向传播（backpropagation）。

为了让每一步都具体、并且容易用手验证，我们自始至终在取整数值的标量（scalar）变量的小图上工作。整个展开依赖 :numref:`sec_mdl-multivariable_calculus` 里的一条事实：在函数可微（differentiable）的任何点附近，它的改变由步与它的梯度的点积（dot product）来近似，也就是 :numref:`subsec_mdl-gradient` 的线性模型。把这个想法推广到把向量映到向量的层，并在真实网络上度量它的计算代价，是接下来两节的事。

```{.python .input #mdl-chain-rule-graphs-the-chain-rule-on-computational-graphs}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-chain-rule-graphs-the-chain-rule-on-computational-graphs}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-chain-rule-graphs-the-chain-rule-on-computational-graphs}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-chain-rule-graphs-the-chain-rule-on-computational-graphs}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 链式法则作为路径上的和（The Chain Rule as a Sum over Paths）
:label:`subsec_mdl-chain-rule-paths`

### 一张标量的图（A Graph of Scalars）

让我们从一个小到可以完全用手追踪的具体例子开始。四个标量输入 $w, x, y, z$ 穿过两层中间变量，产生一个标量输出：

$$
\begin{aligned}
f(u, v) & = (u+v)^{2}, \\
u(a, b) & = (a+b)^{2}, \qquad v(a, b) = (a-b)^{2}, \\
a(w, x, y, z) & = (w+x+y+z)^{2}, \qquad b(w, x, y, z) = (w+x-y-z)^2.
\end{aligned}
$$
:eqlabel:`eq_mdl-multi_func_def`

这些方程定义一张有向无环图（directed acyclic graph）（:numref:`fig_mdl-chain-1`），每个节点保存一个中间值，每支箭头表示一处直接的函数依赖。平方运算本身没有什么特别；我们选用它们，只是因为它们让所有中间值和导数都保持为精确的整数。在本节里，$f$ 始终表示所研究的图的标量输出。

![:eqref:`eq_mdl-multi_func_def` 的依赖图：每个节点表示一个变量，每条有向边表示一处直接的函数依赖。](../img/mdl-cal-chain-net1.svg)
:label:`fig_mdl-chain-1`

### 一步里的两条路径（Two Paths through One Step）

在处理整张图之前，先只看它最后的复合步 $f(u(a,b), v(a,b))$，并问当我们把 $a$ 拨动一个小量 $\epsilon$ 时，$f$ 如何响应。两个中间节点都按它们的偏导数（partial derivative）感受到扰动：$u$ 移到 $u + \epsilon\frac{\partial u}{\partial a}$，$v$ 移到 $v + \epsilon\frac{\partial v}{\partial a}$。把这两次移动代入 $f$ 的一阶线性近似（:numref:`subsec_mdl-gradient`），得到

$$
f\!\left(u + \epsilon\tfrac{\partial u}{\partial a},\, v + \epsilon\tfrac{\partial v}{\partial a}\right)
\approx f(u, v) + \epsilon\left[\frac{\partial f}{\partial u}\frac{\partial u}{\partial a} + \frac{\partial f}{\partial v}\frac{\partial v}{\partial a}\right].
$$

读出 $\epsilon$ 的系数，就给出复合函数关于 $a$ 的导数，这就是多元链式法则：

$$
\frac{\mathrm{d} f}{\mathrm{d} a} = \frac{\partial f}{\partial u}\frac{\partial u}{\partial a} + \frac{\partial f}{\partial v}\frac{\partial v}{\partial a}.
$$

注意两种不同的微分符号；从这里起我们把它们严格分开。花体的 $\partial$ 表示单个节点的定义函数关于它的一个直接自变量的导数，其余自变量保持不动。正体的 $\mathrm{d}$ 表示*全*导数（total derivative） $\mathrm{d}f/\mathrm{d}a$，它允许 $a$ 下游的每一个变量都作出响应。（对一个输入节点，全导数与把 $f$ 只看成输入的函数时的普通偏导数重合。）几何上，$a$ 影响 $f$ 有两条有向*路径*，即 $a \to u \to f$ 与 $a \to v \to f$。每条路径贡献沿它各边的导数之积，全导数把这些贡献对所有路径求和。

这个推导与链式法则的一元证明（:numref:`sec_mdl-derivative_table`）是同一件事：我们把内层函数的线性改变送进外层函数的线性模型。然而因为两个变量同时移动，$f$ 必须在 $(u, v)$ 处*可微*，而不只是拥有偏导数。回忆 :numref:`subsec_mdl-gradient` 里的反例 $2xy/(x^2+y^2)$：沿对角线 $x = y = t$，两个偏导数在原点都消失，因此链式法则会预测 $t = 0$ 处的导数为 $0$，然而函数在那里从 $0$ 不连续地跳到 $1$。

### 边导数与全导数（Edge Derivatives and Total Derivatives）

同样的推理用归纳法推广到任何有向无环图。把一个节点关于它的一个父节点的*边导数*（edge derivative）定义为该节点的函数关于该父节点的偏导数，其余父节点保持不动。于是输出 $f$ 关于输入 $x$ 的全导数是

$$
\frac{\mathrm{d} f}{\mathrm{d} x} = \sum_{\text{directed paths } x \to \cdots \to f} \;\; \prod_{\text{edges on the path}} (\text{edge derivative}).
$$
:eqlabel:`eq_mdl-chain-rule-paths`

用话说，从 $x$ 到 $f$ 的每一条有向路径，把沿它各边的局部变化率相乘，全导数再把这些路径乘积加在一起。

一张带跳跃连接的图，让人看清为什么边导数与全导数绝不能混淆。考虑这个五节点系统

$$
\begin{aligned}
p(x, y) & = x + y, \qquad q(x, y) = x - y, \\
r(p) & = p^2, \qquad s(q) = q^2, \\
f(r, p, s) & = r + p + s.
\end{aligned}
$$
:eqlabel:`eq_mdl-multi_func_def_2`

这里 $f$ 依赖于 $r$ 与 $s$，并且还通过一条跳跃边（skip edge）直接依赖于 $p$（:numref:`fig_mdl-chain-2`）。因此输入 $y$ 沿三条不同的路径到达 $f$：$y \to p \to r \to f$、捷径 $y \to p \to f$，以及 $y \to q \to s \to f$。局部边导数是 $\partial f/\partial r = \partial f/\partial p = \partial f/\partial s = 1$，$\partial r/\partial p = 2p$，$\partial s/\partial q = 2q$，$\partial p/\partial y = 1$，以及 $\partial q/\partial y = -1$。把三个路径乘积加起来，得到

$$
\begin{aligned}
\frac{\mathrm{d} f}{\mathrm{d} y} &= \underbrace{1 \cdot 2p \cdot 1}_{y \to p \to r \to f} + \underbrace{1 \cdot 1}_{y \to p \to f} + \underbrace{1 \cdot 2q \cdot (-1)}_{y \to q \to s \to f} \\
&= 2p + 1 - 2q = 1 + 4y.
\end{aligned}
$$

我们可以把一切代入 $f$ 来直接核对：$f = (x+y)^2 + (x+y) + (x-y)^2$，它关于 $y$ 的导数确实是 $1 + 4y$。在 $(x, y) = (1, 2)$ 处，我们有 $p = 3$ 与 $q = -1$，因此三条路径贡献 $6 + 1 + 2 = 9 = 1 + 4 \cdot 2$。注意节点 $p$ 处的鲜明区别：*边*导数 $\partial f/\partial p$ 只是 $1$（保持 $r$ 不动），而*全*导数 $\mathrm{d}f/\mathrm{d}p$ 既计入跳跃边，也计入经过 $r$ 的间接路线，给出 $2p + 1 = 7$。混淆这两个量，是应用多元链式法则时最常见的错误。

![:eqref:`eq_mdl-multi_func_def_2` 的依赖图：输入 $y$ 沿三条路径到达 $f$，即 $y\to p\to r\to f$、跳跃边 $y\to p\to f$，以及 $y\to q\to s\to f$。](../img/mdl-cal-chain-net2.svg)
:label:`fig_mdl-chain-2`

这个路径求和的观点也解释梯度如何穿过深层架构。打开或关闭路径的机制，例如 LSTM 里的门（:numref:`sec_lstm`），或残差网络（residual network）里的跳跃连接（skip connection）（:numref:`sec_resnet`），通过控制哪些路径把梯度信号送回更早的层，直接塑造学习。

## 反向传播（Backpropagation）
:label:`subsec_mdl-backpropagation`

作为数学恒等式，路径上的和 :eqref:`eq_mdl-chain-rule-paths` 是完全一般的：它给出每一张计算图的每一个导数。然而作为照字面执行的算法，它没有希望，因为路径的数目可以随深度指数增长。即使一条简单的、每级有两个并行节点的 $m$ 级链，从起点到终点也已经有 $2^m$ 条路径。幸运的是，这些路径大量重叠，被许多路径共享的任何子乘积只需要计算一次。我们把这些共享子乘积提出来的次序，决定了计算代价。

### 前向模式（Forward Mode）

让我们在点 $(w, x, y, z) = (1, 1, -2, 1)$ 上，比较对我们的四输入函数 :eqref:`eq_mdl-multi_func_def` 做这种求和的两种分解方式。一次*前向传播*（forward pass）按拓扑序（topological order）计算节点：$a = 1^2 = 1$，$b = 3^2 = 9$，$u = 10^2 = 100$，$v = (-8)^2 = 64$，以及 $f = 164^2 = 26896$。从这些节点值，我们读出全部局部边导数：

$$
\begin{aligned}
\frac{\partial f}{\partial u} = \frac{\partial f}{\partial v} &= 2(u+v) = 328, \\
\frac{\partial u}{\partial a} = \frac{\partial u}{\partial b} &= 2(a+b) = 20, \\
\frac{\partial v}{\partial a} = 2(a-b) &= -16, \qquad \frac{\partial v}{\partial b} = -2(a-b) = 16, \\
\frac{\partial a}{\partial w} = \frac{\partial a}{\partial x} = \frac{\partial a}{\partial y} = \frac{\partial a}{\partial z} &= 2(w+x+y+z) = 2, \\
\frac{\partial b}{\partial w} = \frac{\partial b}{\partial x} = 2(w+x-y-z) &= 6, \qquad \frac{\partial b}{\partial y} = \frac{\partial b}{\partial z} = -6.
\end{aligned}
$$

每一条边导数都是只由一个节点和它的直接父节点算出的局部数。

为了求 $\mathrm{d}f/\mathrm{d}w$，注意从 $w$ 到 $f$ 的全部四条路径都先经过 $a$ 或 $b$，再经过 $u$ 或 $v$。从输入 $w$ 向前穿过图来分解这些路径，得到

$$
\begin{aligned}
\frac{\mathrm{d} f}{\mathrm{d} w} &= \frac{\partial f}{\partial u}\Bigl(\frac{\partial u}{\partial a}\frac{\partial a}{\partial w} + \frac{\partial u}{\partial b}\frac{\partial b}{\partial w}\Bigr) + \frac{\partial f}{\partial v}\Bigl(\frac{\partial v}{\partial a}\frac{\partial a}{\partial w} + \frac{\partial v}{\partial b}\frac{\partial b}{\partial w}\Bigr) \\
&= 328\,(20\cdot 2 + 20 \cdot 6) + 328\,(-16 \cdot 2 + 16 \cdot 6) \\
&= 328 \cdot 224 = 73472.
\end{aligned}
$$

两个括号里的和不过是 $\mathrm{d}u/\mathrm{d}w = 160$ 与 $\mathrm{d}v/\mathrm{d}w = 64$，即中间节点关于 $w$ 的全导数。像这样把对一个输入的敏感度向前穿过图传播，称为*前向模式*（forward mode）。我们可以用普通 Python 验证这个计算：

```{.python .input #multivariable-calculus-the-backpropagation-algorithm-1}
w, x, y, z = 1, 1, -2, 1
# Forward pass: node values
a, b = (w + x + y + z)**2, (w + x - y - z)**2
u, v = (a + b)**2, (a - b)**2
f = (u + v)**2
print('a, b, u, v, f =', a, b, u, v, f)

# Edge derivatives
df_du, df_dv = 2*(u + v), 2*(u + v)
du_da, du_db, dv_da, dv_db = 2*(a + b), 2*(a + b), 2*(a - b), -2*(a - b)
da_dw, db_dw = 2*(w + x + y + z), 2*(w + x - y - z)

# Forward mode: push the dependence on w through the graph
du_dw, dv_dw = du_da*da_dw + du_db*db_dw, dv_da*da_dw + dv_db*db_dw
df_dw = df_du*du_dw + df_dv*dv_dw
print('df/dw =', df_dw)
```

前向模式返回 $\mathrm{d}f/\mathrm{d}w = 73472$，但它的中间导数没有一个能复用于 $x$、$y$ 或 $z$：$\mathrm{d}u/\mathrm{d}w$ 与 $\mathrm{d}v/\mathrm{d}w$ 都只绑在 $w$ 上。因为训练神经网络需要一份标量损失关于每一个参数的导数，一次一个输入地计算它们，就把大部分共享结构闲置了。

### 伴随与反向传播（Adjoints and the Backward Pass）

补救是把视角倒过来：固定输出，而不是固定输入。前向模式固定一个输入，问每一个下游节点如何响应它。现在我们固定唯一的输出 $f$，问它如何响应每一个上游节点。把节点 $n$ 的*伴随*（adjoint） $\bar{n}$ 定义为输出关于 $n$ 的全导数 $\mathrm{d}f/\mathrm{d}n$：从 $n$ 到 $f$ 的所有有向路径上边导数乘积之和。每一条这样的路径都必须经过它的某个直接子节点 $c$ 离开 $n$，而从 $c$ 到 $f$ 的其余路径加起来就是 $\bar{c}$。按这条第一条边把路径和 :eqref:`eq_mdl-chain-rule-paths` 分组，它就变成一个简单的递推：

$$
\bar{f} = 1, \qquad
\bar{n} = \sum_{\text{children } c \text{ of } n} \bar{c}\,\frac{\partial c}{\partial n}.
$$
:eqlabel:`eq_mdl-adjoint`

右端只出现局部边导数和下游节点的伴随。从 $\bar f = 1$ 出发，按逆拓扑序访问节点，等到我们需要某个子节点的伴随时，它已经知道了。例如在跳跃边的图 :eqref:`eq_mdl-multi_func_def_2` 上，递推给出 $\bar r = 1$，以及 $\bar p = \bar r \cdot 2p + \bar f \cdot 1 = 7$，与我们早先找到的全导数相符。对四输入的图做同一次扫描，得到：

* $\bar{u} = \bar{v} = 328$；
* $\bar{a} = \bar{u}\cdot 20 + \bar{v}\cdot(-16) = 1312$，并且 $\bar{b} = \bar{u}\cdot 20 + \bar{v}\cdot 16 = 11808$；
* $\bar{w} = \bar{x} = \bar{a}\cdot 2 + \bar{b}\cdot 6 = 73472$，并且 $\bar{y} = \bar{z} = \bar{a}\cdot 2 - \bar{b}\cdot 6 = -68224$。

因此一次*反向传播*（backward pass）同时产生关于全部四个输入的偏导数（:numref:`fig_mdl-cal-backward-sweep`）。让我们用 Python 跑这次反向扫描，复用上一单元格里的边导数。

![(a) 前向传播记录每一个节点值和局部边导数。(b) 反向传播从 $\bar f = 1$ 开始累积伴随，给出 $\bar a = 328\cdot 20 + 328\cdot(-16) = 1312$，以及 $\bar w = 1312\cdot 2 + 11808\cdot 6 = 73472$。](../img/mdl-cal-backward-sweep.svg)
:label:`fig_mdl-cal-backward-sweep`

```{.python .input #multivariable-calculus-the-backpropagation-algorithm-2}
da_dy, db_dy = 2*(w + x + y + z), -2*(w + x - y - z)  # also for x, z
# Backward pass: adjoints from the output toward the inputs
u_bar, v_bar = df_du, df_dv
a_bar = u_bar*du_da + v_bar*dv_da
b_bar = u_bar*du_db + v_bar*dv_db
print(f'adjoints: u {u_bar}, v {v_bar}, a {a_bar}, b {b_bar}')
w_bar = a_bar*da_dw + b_bar*db_dw  # x enters a, b like w
y_bar = a_bar*da_dy + b_bar*db_dy  # z enters a, b like y
print('gradient:', {'w': w_bar, 'x': w_bar, 'y': y_bar, 'z': y_bar})
```

关于 $w$ 与 $x$ 的导数相符，关于 $y$ 与 $z$ 的也相符，因为 $f$ 对输入的依赖只经过组合 $w + x$ 与 $y + z$。

一次快速的运算计数把优势说具体。前向模式对每个输入需要六次乘法（$\mathrm{d}u/\mathrm{d}w$、$\mathrm{d}v/\mathrm{d}w$ 与 $\mathrm{d}f/\mathrm{d}w$ 各两次），四个输入一共 $24$ 次。反向传播计算 $\bar a$ 与 $\bar b$ 需要四次乘法，然后每个输入两次，一共 $12$ 次，因为它只把图的共享上半部分走一遍。在一张玩具图上，因子为二并不大，但差距随输入数目迅速拉开：每多一个输入，前向模式就要把整张图再走一遍，而反向传播只再需要两次乘法。

### 框架里的反向传播（Backpropagation in a Framework）

把伴随从输出传播回输入来计算导数，就是*反向传播* :cite:`Rumelhart.Hinton.Williams.ea.1988`，:numref:`sec_backprop` 把它用到多层感知机（multilayer perceptron）上。每一个现代自动微分（automatic differentiation）引擎都执行同样的两遍：前向传播时记录中间值（或形成边导数所需的运算），然后在反向传播时累积伴随。让我们在同样的四个输入上，用手算结果对照框架的自动微分。

```{.python .input #multivariable-calculus-the-backpropagation-algorithm-3}
#@tab mxnet
wxyz = mnp.array([1., 1., -2., 1.])
wxyz.attach_grad()
with autograd.record():
    w, x, y, z = wxyz[0], wxyz[1], wxyz[2], wxyz[3]
    a, b = (w + x + y + z)**2, (w + x - y - z)**2
    u, v = (a + b)**2, (a - b)**2
    f = (u + v)**2
f.backward()  # one backward pass
print(wxyz.grad)
```

```{.python .input #multivariable-calculus-the-backpropagation-algorithm-3}
#@tab pytorch
wxyz = torch.tensor([1., 1., -2., 1.], requires_grad=True)
w, x, y, z = wxyz
a, b = (w + x + y + z)**2, (w + x - y - z)**2
u, v = (a + b)**2, (a - b)**2
f = (u + v)**2
f.backward()  # one backward pass
print(wxyz.grad)
```

```{.python .input #multivariable-calculus-the-backpropagation-algorithm-3}
#@tab tensorflow
wxyz = tf.Variable([1., 1., -2., 1.])
with tf.GradientTape() as t:
    w, x, y, z = tf.unstack(wxyz)
    a, b = (w + x + y + z)**2, (w + x - y - z)**2
    u, v = (a + b)**2, (a - b)**2
    f = (u + v)**2
print(t.gradient(f, wxyz).numpy())  # one backward pass
```

```{.python .input #multivariable-calculus-the-backpropagation-algorithm-3}
#@tab jax
def f_graph(wxyz):
    w, x, y, z = wxyz
    a, b = (w + x + y + z)**2, (w + x - y - z)**2
    u, v = (a + b)**2, (a - b)**2
    return (u + v)**2

print(jax.grad(f_graph)(jnp.array([1., 1., -2., 1.])))  # one backward pass
```

框架返回 $(73472, 73472, -68224, -68224)$，与我们手算的伴随相符。相符是精确的而不是近似的，因为每一个中间数都是低于 $2^{24}$ 的整数，单精度表示它们时没有舍入误差。

到目前为止，我们图里的每一个节点都是标量，乘法可以在信封背面数清。在真实的神经网络里，每一层把向量映到向量，因此边导数变成矩阵，而这些矩阵相乘的次序，远比标量乘法的次序要紧。我们在 :numref:`sec_mdl-matrix-calculus` 迈出这一步。

## 小结

在一张计算图上，输出关于输入的全导数，等于它们之间所有有向路径上局部边导数之积的和。一个节点的伴随，即输出关于该节点的全导数，收集离开它的每一条路径。按这些路径的第一条出边来分解，就得到一个递推；从输出向后跑它，一次扫描就算完每一个伴随。这种反向累积就是反向传播。改为把一个输入向前传播，只算出该输入的导数，这就是为什么把标量损失对许多参数求导，总是向后做。

## 练习

1. [code] **两个 tanh 单元的反向传播。** 一个网络有一个输入 $x$、两个隐藏单元和一个输出，对目标 $t$ 计算

   $$h_i = \tanh(w_i x + b_i) \quad (i = 1, 2), \qquad f = v_1 h_1 + v_2 h_2, \qquad \ell = \tfrac12 (f - t)^2.$$

    1. 画出 $\ell$ 的依赖图。用普通 Python 写一次前向传播，保存每一个中间值，以及一次反向传播，返回 $\ell$ 关于全部六个参数 $w_1, b_1, w_2, b_2, v_1, v_2$ 的偏导数。在 $x = 1.5$、$t = 0.5$ 以及 $(w_1, b_1, w_2, b_2, v_1, v_2) = (0.5, 0, -1, 0.2, 1, -0.5)$ 处，用自动微分核对它们。六个偏导数每一个都复用了哪个中间导数？
    1. 令 $w_1 = 5$、$x = 2$，其余值保持不变。用普通 Python 的反向传播计算 $\partial \ell / \partial w_1$，并从沿其路径的边导数之积解释它的大小。把它与自动微分在单精度下返回的值比较，并解释差别。这对训练一个预激活（pre-activation）很大的单元意味着什么？
    1. 令 $w_1 = w_2$、$b_1 = b_2$、$v_1 = v_2$。由反向传播证明两个单元收到相同的梯度，因此梯度下降（gradient descent）在每一步都保持它们相同。这对隐藏单元的初始化意味着什么？

1. **穿过残差栈的路径。** ● 在 :numref:`sec_resnet` 的残差网络的一个一维模型里，标量块对 $l = 0, \ldots, m-1$ 与可微函数 $g_l$ 计算 $x_{l+1} = x_l + g_l(x_l)$。
    1. 用链式法则把 $\partial x_m / \partial x_0$ 写成 $m$ 个因子的乘积。
    1. 展开这个乘积，并把每一项对应到依赖图里从 $x_0$ 到 $x_m$ 的一条有向路径。一共有多少条路径，其中恰好经过 $k$ 个函数 $g_l$ 的有多少条？把路径的数目与反向传播为计算 $\partial x_m / \partial x_0$ 所需的乘法次数比较。
    1. 对一个有 $m = 54$ 个残差块（residual block）的已训练网络，:citet:`Veit.Wilber.Belongie.2016` 发现几乎全部梯度都沿着经过 $5$ 到 $17$ 个块的路径流动。这些路径占全部路径的多大比例？现在假设对每一个块有 $g_l'(x_l) = c > 0$。$c$ 取什么值时，经过大约 $11$ 个块的路径对 $\partial x_m / \partial x_0$ 贡献最大，经过 $5$ 到 $17$ 个块的路径那时又携带导数的多大份额？

1. [code] **单精度下的梯度检验。** ● 一次梯度检验（gradient check）把反向传播与中心差分（central difference） $\bigl(f(w + h, x, y, z) - f(w - h, x, y, z)\bigr) / (2h)$ 比较。设 $f$ 是 :eqref:`eq_mdl-multi_func_def` 的函数，它在 $(w, x, y, z) = (1, 1, -2, 1)$ 处的精确偏导数是 $\partial f / \partial w = 73472$。
    1. 用 NumPy 实现 $f$，并在该点对 $h = 10^{-1}, 10^{-2}, \ldots, 10^{-12}$ 计算中心差分，一次用 `float64`，一次用 `float32`。在双对数坐标上把相对误差对 $h$ 作图，两种精度都画，并读出各自最好的 $h$ 与最小相对误差。
    1. 中心差分的误差是 $h^2$ 阶的截断部分，加上 $\varepsilon_{\textrm{mach}} |f| / h$ 阶的舍入部分，其中机器精度（machine epsilon） $\varepsilon_{\textrm{mach}}$ 对 `float64` 约为 $2.2 \times 10^{-16}$，对 `float32` 约为 $1.2 \times 10^{-7}$。从 `float64` 到 `float32`，最好的 $h$ 与最小相对误差应当按哪些因子变化？把预测的因子与图比较。
    1. `float32` 的梯度检验在相对误差上可以用多大的容差，才不至于拒绝一次正确的反向传播？为什么梯度检验要在双精度下跑？
    1. 为什么对最小的那些 $h$，`float32` 的估计恰好变成零？
   :exlabel:`ex_mdl-multivariable-calculus-gradient-check`

[讨论](https://d2l.discourse.group/t/36877)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §34.3]{.kicker}

计算图上的链式法则<br>**依赖有向无环图 · 边导数与全导数 · 路径求和 · 前向模式 · 伴随与反向传播**
:::
:::

::: {.slide title="为什么一次反向传播取代一百万次扰动（Why One Backward Pass Replaces a Million Perturbations）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **扰动的瓶颈：** 把 $N = 10^8$ 个参数一个一个拨动，需要 $10^8$ 次单独的前向传播。
- **共享的下游子路径：** 每一个靠前参数的影响，都穿过完全相同的上层才能到达标量损失 $f$。
- **作为路径分解的反向传播：** 从 $f$ 向后把路径求和的链式法则分组，就把每一个下游导数在全部输入上复用。
:::

::: {.col .fig .big}
@fig:ch34-calc-graph-sharing
:::
:::
:::

::: {.slide title="把函数表示成计算图（Representing a Function as a Computation Graph）"}
[有向无环图]{.kicker}

::: {.cols .vc}
::: {.col}
- **具体的四输入整数基准：** 四个输入 $(w, x, y, z)$ 经过第 1 层节点 $a = (w + x + y + z)^2$ 与 $b = (w + x - y - z)^2$，再经过第 2 层节点 $u = (a + b)^2$ 与 $v = (a - b)^2$，产生标量输出：
  $$f(u, v) = (u + v)^2$$
- **节点与有向边：** 每个节点保存一个中间变量，有向边 $n \to c$ 表示节点 $c$ 的定义公式直接把 $n$ 当作自变量。
- **精确的整数算术：** 平方让所有节点值和导数都是精确整数，因此我们可以验证每一步，而没有浮点舍入。
:::

::: {.col .fig}
![](../img/mdl-cal-chain-net1.svg){width=100%}
:::
:::
:::

::: {.slide title="把扰动穿过并行分支传播（Propagating a Perturbation Across Parallel Branches）"}
[多元链式法则]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 扰动中间的子节点：** 把 $a \mapsto a + \epsilon$ 拨动，$u$ 移动 $\Delta u \approx \epsilon\frac{\partial u}{\partial a}$，$v$ 移动 $\Delta v \approx \epsilon\frac{\partial v}{\partial a}$。
- **2. 代入 $f(u, v)$ 的线性模型：** $\Delta f \approx \frac{\partial f}{\partial u}\Delta u + \frac{\partial f}{\partial v}\Delta v$。
- **3. 把并行分支相加：** $\frac{\mathrm{d}f}{\mathrm{d}a} = \frac{\partial f}{\partial u}\frac{\partial u}{\partial a} + \frac{\partial f}{\partial v}\frac{\partial v}{\partial a}$。
:::

::: {.col .fig .big}
@fig:ch34-calc-parallel-branches
:::
:::
:::

::: {.slide title="边导数（∂）与全导数（d）（Edge Derivatives (∂) vs. Total Derivatives (d)）"}
[记号与含义]{.kicker}

::: {.cols .vc}
::: {.col}
- **边导数 $\frac{\partial c}{\partial n}$：** 子节点 $c$ 的公式关于父节点 $n$ 的局部偏导数，**保持 $c$ 的所有其他直接父节点不动**。
- **全导数（伴随） $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$：** 当节点 $n$ 被拨动、并且**所有下游节点都响应**时，最终输出 $f$ 沿每一条有向路径 $n \to \cdots \to f$ 的总变化率。
:::

::: {.col .fig .big}
@fig:ch34-calc-edge-vs-total
:::
:::
:::

::: {.slide title="一般链式法则作为路径上的和（The General Chain Rule as a Sum Over Paths）"}
[路径求和公式]{.kicker}

::: {.cols .vc}
::: {.col}
- **路径求和的链式法则：** $\frac{\mathrm{d}f}{\mathrm{d}x} = \sum_{\text{paths } x \to \cdots \to f} \prod_{(u \to v)} \frac{\partial v}{\partial u}$（沿每条路径的边相乘，再把并行路径相加）。
- **朴素枚举的指数爆炸：** 每级有 2 个并行节点的 $m$ 级图有 $2^m$ 条路径；动态规划（自动微分）在 $O(|\text{Edges}|)$ 时间内把共享节点分解出来。
:::

::: {.col .fig .big}
@fig:ch34-calc-path-sum-rule
:::
:::
:::

::: {.slide title="跳跃连接与多路径干涉（Skip Connections and Multi-Path Interference）"}
[算例]{.kicker}

::: {.cols .vc}
::: {.col}
- **带一条跳跃边的五节点有向无环图：** 设 $p = x + y$、$q = x - y$、$r = p^2$、$s = q^2$，以及 $f(r, p, s) = r + p + s$。
- **从 $y$ 到 $f$ 的三条路径：** 路径 $y \to p \to r \to f$ 贡献 $1 \cdot 2p \cdot 1 = 2p$，跳跃边 $y \to p \to f$ 贡献 $1 \cdot 1 = 1$，路径 $y \to q \to s \to f$ 贡献 $1 \cdot 2q \cdot (-1) = -2q$：
  $$\frac{\mathrm{d}f}{\mathrm{d}y} = 2p + 1 - 2q = 1 + 4y$$
- **在 $(x, y) = (1, 2)$（$p = 3, q = -1$）：** 三条路径贡献 $6 + 1 + 2 = 9 = 1 + 4(2)$。
- **节点 $p$ 处的边导数与全导数：** 直接的跳跃边有 $\frac{\partial f}{\partial p} = 1$（保持 $r$ 不动），而全导数是 $\frac{\mathrm{d}f}{\mathrm{d}p} = 2p + 1 = 7$。
:::

::: {.col .fig}
![](../img/mdl-cal-chain-net2.svg){width=100%}
:::
:::
:::

::: {.slide title="架构上的教训：ResNet 与门塑造路径（Architectural Lesson: ResNets and Gates Shape Paths）"}
[与深度学习的联系]{.kicker}

::: {.cols .vc}
::: {.col}
- **残差栈（$x_{l+1} = x_l + g_l(x_l)$）：** 每个块分成一条恒等跳跃边（斜率为 $1$）和一条残差分支（斜率为 $g_l'$），得到 $\frac{\mathrm{d}x_m}{\mathrm{d}x_0} = \prod_{l=0}^{m-1}(1 + g_l'(x_l))$。
- **路径集成（$2^m$ 条路径）：** 展开乘积，得到 $\binom{m}{k}$ 条经过 $k$ 个非线性块、并以单位斜率跳过 $m - k$ 个块的路径（Veit 等，2016）。
:::

::: {.col .fig .big}
@fig:ch34-calc-resnet-paths
:::
:::
:::

::: {.slide title="前向传播与局部边导数（Forward Pass and Local Edge Derivatives）"}
[手算追踪：第 1 步]{.kicker}

::: {.cols .vc}
::: {.col}
- **在 $(1, 1, -2, 1)$ 的前向值：** 第 1 层给出 $a = 1^2 = 1$ 与 $b = 3^2 = 9$；第 2 层给出 $u = 10^2 = 100$ 与 $v = (-8)^2 = 64$；输出是 $f = 164^2 = 26{,}896$。
- **全部 14 条边斜率立刻知道：** 局部偏导数（$\partial a/\partial w = 2$、$\partial b/\partial w = 6$、$\partial u/\partial a = 20$、$\partial v/\partial a = -16$、$\partial f/\partial u = 328$）只依赖于每个节点和它的直接父节点。
:::

::: {.col .fig .big}
@fig:ch34-calc-forward-edge-table
:::
:::
:::

::: {.slide title="前向模式：从一个输入向外分解路径（Forward Mode: Factoring Paths from One Input Outward）"}
[前向累积]{.kicker}

::: {.cols .vc}
::: {.col}
- **把一个输入的敏感度向前推：** 固定 $w$，我们计算 $\mathrm{d}a/\mathrm{d}w = 2, \mathrm{d}b/\mathrm{d}w = 6 \implies \mathrm{d}u/\mathrm{d}w = 160, \mathrm{d}v/\mathrm{d}w = 64 \implies \mathrm{d}f/\mathrm{d}w = 328(160 + 64) = 73{,}472$。
- **为什么前向模式随 $N$ 扩展得很差：** 中间切量 $\mathrm{d}u/\mathrm{d}w$ 与 $\mathrm{d}v/\mathrm{d}w$ 是 $w$ 专有的，对 $N$ 个输入需要 $N$ 次单独扫描（$4 \times 6 = 24$ 次乘法）。
:::

::: {.col .fig .big}
@fig:ch34-calc-forward-mode-trace
:::
:::
:::

::: {.slide title="用普通 Python 执行前向模式（Executing Forward Mode in Plain Python）"}
[代码验证]{.kicker}

在 Python 里跑前向传播，并把对 $w$ 的敏感度向前推，确认在该单个输入上以 $6$ 次乘法的代价得到 $\mathrm{d}f/\mathrm{d}w = 73472$：

@-multivariable-calculus-the-backpropagation-algorithm-1
:::

::: {.slide title="用普通 Python 执行前向模式（续）（Executing Forward Mode in Plain Python (cont.)）"}
[代码验证]{.kicker}

@!multivariable-calculus-the-backpropagation-algorithm-1

::: {.d2l-note .warn}
用前向模式对全部 $4$ 个输入计算完整梯度，需要 $4 \times 6 = 24$ 次乘法（对 $N$ 个输入做 $N$ 次单独的前向扫描）。
:::
:::

::: {.slide title="伴随与反向模式的路径分解（Adjoints and Reverse-Mode Path Factoring）"}
[反向累积]{.kicker}

::: {.cols .vc}
::: {.col}
- **把视角倒过来，固定输出 $f$：** 把节点 $n$ 的**伴随** $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$ 定义为最终输出 $f$ 关于 $n$ 的全导数，从 $\bar{f} = 1$ 播种。
- **按第一条出边把路径分组：** 从 $n$ 到 $f$ 的每一条路径都必须先走到 $n$ 的某个直接子节点 $c$，而从 $c$ 到 $f$ 的其余路径加起来就是 $\bar{c}$：
  $$\bar{n} = \sum_{c \in \mathrm{children}(n)} \bar{c}\,\frac{\partial c}{\partial n}$$
- **一次反向扫描覆盖全部输入：** 按逆拓扑序访问节点，保证在计算 $\bar{n}$ 之前每一个子伴随 $\bar{c}$ 都已就绪。
:::

::: {.col .fig}
![](../img/mdl-cal-backward-sweep.svg){width=100%}
:::
:::
:::

::: {.slide title="追踪穿过全部节点的反向扫描（Tracing the Backward Sweep Across All Nodes）"}
[手算追踪：第 2 步]{.kicker}

::: {.cols .vc}
::: {.col}
- **自上而下的伴随递推（$\bar{n} = \sum_c \bar{c}\frac{\partial c}{\partial n}$）：** 播种 $\bar{f} = 1 \implies \bar{u} = \bar{v} = 328 \implies \bar{a} = 1{,}312, \bar{b} = 11{,}808$。
- **12 次乘法得到全部 4 个输入：** $\bar{w} = \bar{x} = 1312(2) + 11808(6) = 73{,}472$，并且 $\bar{y} = \bar{z} = 1312(2) - 11808(6) = -68{,}224$。
:::

::: {.col .fig .big}
@fig:ch34-calc-backward-mode-trace
:::
:::
:::

::: {.slide title="用普通 Python 执行反向扫描（Executing the Backward Sweep in Plain Python）"}
[代码验证]{.kicker}

因为 $\bar{a} = 1312$ 与 $\bar{b} = 11808$ 已经概括了整个上层图，每多一个输入在底层只花费 $2$ 次乘法：

@multivariable-calculus-the-backpropagation-algorithm-2

::: {.d2l-note}
对称性核对：$w$ 与 $x$ 进入 $a$ 与 $b$ 只经过 $w + x$，因此 $\bar{w} = \bar{x} = 73472$；类似地 $y$ 与 $z$ 进入只经过 $y + z$，并在 $b$ 里带一个负号，因此 $\bar{y} = \bar{z} = -68224$。
:::
:::

::: {.slide title="用手算伴随对照框架的自动微分（Verifying Hand Adjoints Against Framework Autograd）"}
[框架执行]{.kicker}

每一个现代自动微分引擎都执行这个精确的两阶段算法：前向传播时记录值，并在 `backward()` 期间累积伴随：

@multivariable-calculus-the-backpropagation-algorithm-3

::: {.d2l-note}
框架返回 `[73472., 73472., -68224., -68224.]`，与我们的手算逐位相符，因为每一个整数中间值都低于 $2^{24} \approx 1.68 \times 10^7$，也就是 IEEE 754 `float32` 的精确整数上限。
:::
:::

::: {.slide title="实践中的陷阱：Float32 下的梯度检验（Practical Pitfall: Gradient Checks in Float32）"}
[数值验证]{.kicker}

::: {.cols .vc}
::: {.col}
- **中心差分里互相竞争的误差：** 截断误差对大的 $h$ 按 $O(h^2)$ 缩放，而相减抵消对小的 $h$ 按 $O(\varepsilon_{\text{mach}}|f|/h)$ 缩放，给出最优的 $h^\star \propto \varepsilon_{\text{mach}}^{1/3}$，以及最小误差 $O(\varepsilon_{\text{mach}}^{2/3})$。
- **为什么 `float64` 是必须的：** `float64` 在 $h^\star \approx 10^{-5}$ 达到 $\sim 10^{-11}$ 的相对误差，而 `float32` 停在 $\sim 10^{-4}$，并且对 $h \le 10^{-8}$ 把 $w + h == w$ 下溢成零。
:::

::: {.col .fig .big}
@fig:ch34-calc-grad-check-precision
:::
:::
:::

::: {.slide title="概念检查：计算图上的链式法则（Concept Check: Chain Rule on Computation Graphs）"}
[复习与练习]{.kicker}

在计算图与伴随上做出这三个问题：

1. **边导数与全导数：** 在图 $p = x + y$、$r = p^2$、$f = r + 3p$ 里，$p = 4$ 处的边导数 $\frac{\partial f}{\partial p}$ 与全导数（伴随） $\bar{p} = \frac{\mathrm{d}f}{\mathrm{d}p}$ 各是多少？
2. **共享的中间伴随：** 在一个有两个隐藏单元 $h_1, h_2$、预测 $f = v_1 h_1 + v_2 h_2$、损失 $\ell = \tfrac{1}{2}(f - t)^2$ 的网络里，哪个伴随被计算一次，并被网络里的每一个权重复用？
3. **对称性的陷阱（权重初始化）：** 若两个隐藏单元 $h_1 = \tanh(w_1 x + b_1)$ 与 $h_2 = \tanh(w_2 x + b_2)$ 被初始化成相同（$w_1 = w_2$、$b_1 = b_2$、$v_1 = v_2$），反向传播期间它们的伴随 $\bar{w}_1, \bar{w}_2$ 会怎样？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 保持 $r$ 不动的直接边导数是 $\frac{\partial f}{\partial p} = 3$。全导数把离开 $p$ 的两条路径相加：$\bar{p} = \frac{\partial f}{\partial r}\frac{\partial r}{\partial p} + \frac{\partial f}{\partial p} = 1(2p) + 3 = 2(4) + 3 = 11$。
2. 到 $\ell$ 的每一条参数路径都经过 $f$，因此预测伴随 $\bar{f} = \frac{\mathrm{d}\ell}{\mathrm{d}f} = f - t$ 被计算一次，并由全部参数共享。
3. 因为两条路径对称，$\bar{h}_1 = \bar{h}_2$、$\bar{w}_1 = \bar{w}_2$、$\bar{b}_1 = \bar{b}_2$ 在每一步都成立，因此梯度下降永远把两个单元更新成一样。隐藏单元必须用随机的不对称性来初始化。
:::
:::

::: {.slide title="小结：计算图与反向传播（Summary: Computation Graphs & Backpropagation）"}
[要点]{.kicker}

| 概念 / 方法 | 数学公式 | 计算与架构上的角色 |
| :--- | :--- | :--- |
| **边导数（$\partial$）** | $\frac{\partial c}{\partial n}$（$c$ 的其他直接父节点不动） | 单个初等运算的局部敏感度 |
| **全导数（$\mathrm{d}$ / $\bar{n}$）** | $\bar{n} = \frac{\mathrm{d}f}{\mathrm{d}n}$（所有下游节点都响应） | 最终输出 $f$ 对中间节点 $n$ 的真正敏感度 |
| **路径求和的链式法则** | $\frac{\mathrm{d}f}{\mathrm{d}x} = \sum_{\text{paths } x \to f} \prod_{(u \to v)} \frac{\partial v}{\partial u}$ | 解释跳跃连接的梯度高速公路（ResNet 里的 $2^m$ 条路径） |
| **前向模式扫描** | $\dot{n} = \frac{\mathrm{d}n}{\mathrm{d}x_j} = \sum_{p \in \mathrm{parents}(n)} \frac{\partial n}{\partial p}\dot{p}$ | 把一个输入的种子向前推；对 $N$ 个参数需要 $N$ 次扫描 |
| **反向模式（反向传播）** | $\bar{f} = 1$，$\bar{n} = \sum_{c \in \mathrm{children}(n)} \bar{c}\frac{\partial c}{\partial n}$ | 把一个输出的种子向后拉；在 $1$ 次扫描里算出全部 $N$ 个梯度 |
| **中心差分检验** | $\frac{f(w+h)-f(w-h)}{2h} = f'(w) + O(h^2) + O(\frac{\varepsilon_{\text{mach}}}{h})$ | 必须在 `float64` 下跑（$h \approx 10^{-5}$），以避免 `float32` 的舍入地板 |
:::

