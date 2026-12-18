# 自动微分（Automatic Differentiation）
:label:`sec_mdl-matrix-calculus-autodiff`

在本书基础部分里，每一个梯度（gradient）都来自对框架自动微分（automatic differentiation）引擎的一次调用。上一节表明这次调用在数学上计算的是什么：网络的导数（derivative）是雅可比矩阵（Jacobian）的乘积，每一层一个，而我们把这些矩阵相乘的次序决定代价。然而一个真实的程序并不是一列整齐的矩阵；它是一串加法、乘法与函数调用。框架如何从普通代码里抽出这些因子，又如何按便宜的次序把它们相乘？

便宜的次序省下多少，在现代网络上看起来毫不含糊。考虑一个有 $10^8$ 个参数（parameter）的模型，它输出一份标量（scalar）损失（loss） $\ell$。每一次训练步都需要 $\ell$ 关于全部 $10^8$ 个参数的导数。直接的有限差分做法一次拨动一个参数，重新跑网络，再把 $\ell$ 的改变除以拨动量。每一步需要 $10^8$ 次运行。按每次运行 10 ms，计算单独一个梯度要 $10^6$ 秒，将近十二天，而且步长的选择仍然会引入截断（truncation）与舍入误差。反向传播（backpropagation）返回全部 $10^8$ 个导数，精确到浮点舍入，代价大约是三次前向运行，约 30 ms。本节解释那个 $10^8$ 的因子去了哪里。

核心想法出人意料地简单：雅可比矩阵的乘积可以从任意一端求值。从输入端开始，每一次扫描把一个输入方向向前传播，因此 $10^8$ 个输入需要 $10^8$ 次扫描。从损失端开始，每一次扫描把一个输出方向向后传播，而一份标量损失只有单独一个输出。

在 :numref:`sec_autograd` 里，我们看到如何在深度学习框架里调用两种模式。这里我们打开机盖。我们将用几十行 Python 从零搭建前向模式（forward mode）与反向模式（reverse mode），证明它们返回真正的导数，用手追踪一次反向传播，并度量每种模式的代价。然后我们把两种模式复合起来，沿一个方向计算二阶曲率（curvature），并在不穿过求解器本身求导的情况下，对一个方程的解求导。有两点高于其余：在*对偶数*（dual number）上评估一个程序就自动得到导数（本节唯一的命题），并且每一次扫描的代价只是一次程序求值的一个小倍数，前向模式对每个输入方向需要一次扫描，反向模式对每个输出方向需要一次。第一次阅读的读者可以把 :numref:`subsec_mdl-composing-products` 留到第二遍。

三个小的贯穿例子将锚定讨论：本章的对数和指数 $\ell(\mathbf x)=\log\sum_j e^{x_j}$，它的梯度是 softmax；上一节的平面映射 $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$；以及多项式表达式 $y=(uv+u)^2$，它小到可以完全用手追踪。

本节自始至终使用下面的导入。
```{.python .input #matrix-calculus-autodiff-imports}
#@tab mxnet
from mxnet import autograd, npx
from mxnet import np as mnp
import numpy as np
npx.set_np()
```

```{.python .input #matrix-calculus-autodiff-imports}
#@tab pytorch
import numpy as np
import torch
```

```{.python .input #matrix-calculus-autodiff-imports}
#@tab tensorflow
import numpy as np
import tensorflow as tf
```

```{.python .input #matrix-calculus-autodiff-imports}
#@tab jax
import numpy as np
import jax
from jax import numpy as jnp
```

## 前向模式与对偶数（Forward Mode and Dual Numbers）
:label:`subsec_mdl-forward-mode`

### 对偶数（Dual Numbers）

我们想从单独一次运行里同时得到程序的值与它的导数，没有步长要调，也没有事先写下的 $f'$ 的符号公式。诀窍是实数的一个小得惊人的扩张。我们添上一个新符号 $\varepsilon$，它非零，然而它的平方消失：

$$
\varepsilon^2 = 0, \qquad \varepsilon\neq0.
$$
:eqlabel:`eq_mdl-dual-rule`

有了这一条规则，我们就用通常的代数法则来计算形如 $a+b\varepsilon$ 的表达式，称为*对偶数*。:numref:`sec_mdl-single_variable_calculus` 里的每一条微分法则，都靠丢掉二阶项来工作，而令 $\varepsilon^2=0$ 把这种丢弃直接建进算术里。

让我们看看把这条规则用到 $3+\varepsilon$ 上会发生什么。把它平方和立方，得到

$$
(3+\varepsilon)^2=9+6\varepsilon+\varepsilon^2=9+6\varepsilon,
\qquad
(3+\varepsilon)^3=(9+6\varepsilon)(3+\varepsilon)=27+27\varepsilon .
$$

看 $\varepsilon$ 的系数：$6$ 与 $27$ 是 $x^2$ 与 $x^3$ 在 $x=3$ 处的导数。我们没有调用任何微分法则；导数直接从乘法里掉出来。对任何乘积都一样。把两个对偶数相乘并丢掉 $\varepsilon^2$ 项，给出

$$
(a+b\varepsilon)(c+d\varepsilon) = ac + (ad+bc)\,\varepsilon.
$$
:eqlabel:`eq_mdl-dual-mul`

若 $b$ 与 $d$ 是两个量的导数，而这两个量的值是 $a$ 与 $c$，则 $ad+bc$ 是它们乘积的导数。对偶数的乘法就是乘积法则。

持怀疑的读者可能会反对：没有一个数既能非零、平方又为零。当然没有实数能这样，但矩阵很容易。取 $\varepsilon=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$。则 $\varepsilon^2=\mathbf 0$，对偶数 $a+b\varepsilon$ 变成 $2\times2$ 矩阵 $\left(\begin{smallmatrix}a&b\\0&a\end{smallmatrix}\right)$，而通常的矩阵乘法 $\left(\begin{smallmatrix}a&b\\0&a\end{smallmatrix}\right)\left(\begin{smallmatrix}c&d\\0&c\end{smallmatrix}\right)=\left(\begin{smallmatrix}ac&ad+bc\\0&ac\end{smallmatrix}\right)$ 再现 :eqref:`eq_mdl-dual-mul`。对偶数和 $2\times2$ 矩阵一样具体，正如复数和平面的旋转与缩放一样具体。

真实的程序还会调用 $\sin$、$\exp$ 与 $\log$ 这样的初等函数。对由它在 $a$ 附近的泰勒级数（Taylor series）给出的函数 $\varphi$，把 $a+b\varepsilon$ 代入级数，从 $(b\varepsilon)^2$ 起的每一项都被杀掉，只留下线性近似（linear approximation）：

$$
\varphi(a+b\varepsilon)=\varphi(a)+\varphi'(a)\,b\,\varepsilon .
$$

因此 $e^{a+b\varepsilon}=e^a+e^a b\,\varepsilon$ 与 $\sin(a+b\varepsilon)=\sin a+(\cos a)\,b\,\varepsilon$ 是代数本身强迫出来的。对一个在 $a$ 处仅仅可微（differentiable）、而不是解析的原语，我们把上面的公式采纳为它在对偶数上的作用的定义。无论哪种情形，$\varepsilon$ 部分都服从链式法则（chain rule）：自变量进来的导数 $b$ 被局部导数 $\varphi'(a)$ 相乘。

**命题（对偶数计算导数）。** *设 $f$ 是由常数、恒等、和、积，以及原语 $\varphi$（例如 $\sin$、$\exp$、$\log$）建成的表达式。假设每一个原语在 $f$ 于 $x$ 处求值时所收到的自变量处可微（对 $\log$，自变量为正）。则在对偶数 $x+\varepsilon$ 上求同一个表达式，给出*

$$
f(x + \varepsilon) = f(x) + f'(x)\,\varepsilon.
$$
:eqlabel:`eq_mdl-dual-eval`

**证明。** 我们按表达式做结构归纳。常数 $c$ 表示为 $c+0\varepsilon$，恒等表示为 $x+1\varepsilon$，因此它们的 $\varepsilon$ 部分就是它们的导数，$0$ 与 $1$。现在假设两个子表达式满足 $g(x+\varepsilon)=g(x)+g'(x)\varepsilon$ 与 $h(x+\varepsilon)=h(x)+h'(x)\varepsilon$。它们的和的 $\varepsilon$ 部分是 $g'+h'=(g+h)'$。由 :eqref:`eq_mdl-dual-mul`，它们的积的 $\varepsilon$ 部分是 $g'h+gh'=(gh)'$。最后，把原语 $\varphi$ 作用到 $g$ 上，由上面的规则取 $a=g(x)$、$b=g'(x)$，产生 $\varepsilon$ 部分 $\varphi'(g(x))\,g'(x)=(\varphi\circ g)'(x)$。每一种组合子表达式的方式都保持这条性质，因此整个表达式满足 :eqref:`eq_mdl-dual-eval`。$\blacksquare$

因此，要对一个程序求导，我们在 $x+\varepsilon$ 上跑它，再读出输出的 $\varepsilon$ 部分。带循环和分支的程序也同样自动处理：对任何固定输入，程序执行一串具体的初等运算，而这正是这种形式的表达式，对偶数的那次运行就对这条执行路径求导（:numref:`subsec_autograd_control_flow` 在框架里演示了这一点）。然而要注意，结果是所执行路径的导数，它等于 $f'(x)$ 仅当所有附近的输入走同样的分支。一个在 `x != 0` 时返回 `x`、否则返回 `0.0` 的程序计算的是恒等，然而在 $x=0$ 处它执行常数分支，对偶数的运行报告斜率（slope） $0$。这就是我们在 :numref:`subsec_mdl-nonsmooth-training` 里对 $\mathrm{ReLU}(x)-\mathrm{ReLU}(-x)$ 遇到的失败。输入的 $\varepsilon$ 部分，这里是 $1$，称为*种子*（seed）。从不构造 $f'$ 的符号表达式，也不选择步长；唯一的误差是浮点舍入。

### 一个前向模式引擎（A Forward-Mode Engine）

运算符重载把这套代数直接变成代码。下面的 `Dual` 类把值 $a$ 与它的导数部分 $b$ 存在一起，我们称为*切量*（tangent），并对量 $v$ 写成 $\dot v$。它为 `*` 实现 :eqref:`eq_mdl-dual-mul`，并为 `sin`、`exp` 与 `log` 装备原语规则。类计数器 `ops` 累计执行了多少次原语运算，我们将在 :numref:`subsec_mdl-cost-asymmetry` 里用它来度量代价。
```{.python .input #matrix-calculus-autodiff-dual-numbers}
class Dual:
    """A dual number a + b*eps with eps^2 = 0; b carries the derivative."""
    ops = 0                                         # primitive operations run
    def __init__(self, a, b=0.0):
        self.a, self.b = a, b                       # value, tangent
    def __add__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        Dual.ops += 1
        return Dual(self.a + o.a, self.b + o.b)
    __radd__ = __add__
    def __mul__(self, o):
        o = o if isinstance(o, Dual) else Dual(o)
        Dual.ops += 1
        return Dual(self.a * o.a, self.a * o.b + self.b * o.a)   # product rule
    __rmul__ = __mul__
    def sin(self):
        Dual.ops += 1
        return Dual(np.sin(self.a), np.cos(self.a) * self.b)     # chain rule
    def exp(self):
        Dual.ops += 1
        return Dual(np.exp(self.a), np.exp(self.a) * self.b)
    def log(self):
        Dual.ops += 1
        return Dual(np.log(self.a), self.b / self.a)
    def __repr__(self):
        return f'{np.round(self.a, 6)} + {np.round(self.b, 6)} eps'
```

让我们在 $x=1.3$ 处把 `Dual` 用到 $f(x)=\sin(x^2)+e^x$ 上，传入 $1.3+\varepsilon$，并把它的 $\varepsilon$ 部分与手推的导数 $f'(x)=2x\cos(x^2)+e^x$ 比较：
```{.python .input #matrix-calculus-autodiff-dual-eval}
def f(x):
    return (x * x).sin() + x.exp()                  # sin(x^2) + e^x, in dual algebra

x0 = 1.3
out = f(Dual(x0, 1.0))                              # seed the derivative with 1
exact = 2 * x0 * np.cos(x0**2) + np.exp(x0)         # f'(x) by hand
print('dual result :', out)
print('value f(x)  :', np.sin(x0**2) + np.exp(x0))
print("derivative  : dual %.6f  vs  exact %.6f" % (out.b, exact))
```

单独一次运行同时返回函数值 $4.6622$ 与导数 $3.360101$，与解析公式在每一个印出的数位上相符。

然而一个一元的例子藏起了前向模式的主要限制。考虑三维输入 $\mathbf x=(1,-0.5,2)$ 处的对数和指数，它的梯度是 softmax $\partial\ell/\partial x_j=e^{x_j}/\sum_k e^{x_k}=p_j$。前向模式要得到这个完整梯度需要多少次扫描？把输入 $j$ 的种子设为 $1$、其余输入设为 $0$，在输出的 $\varepsilon$ 部分里得到单独一个偏导数（partial derivative） $\partial\ell/\partial x_j$，此外什么也没有。
```{.python .input #mdl-matrix-calculus-autodiff-a-forward-mode-engine-1}
def lse_dual(xs):                                   # log-sum-exp, in dual algebra
    total = 0.0
    for x in xs:
        total = total + x.exp()
    return total.log()

x_lse = [1.0, -0.5, 2.0]
p = np.exp(x_lse) / np.exp(x_lse).sum()             # softmax, the known gradient
for j in range(3):                                  # one pass per input direction
    out = lse_dual([Dual(x, 1.0 if k == j else 0.0) for k, x in enumerate(x_lse)])
    print(f'seed e{j + 1}: value {out.a:.6f}, partial {out.b:.6f}, '
          f'softmax {p[j]:.6f}')
```

它需要三次扫描。每一次扫描都重新计算同一个值 $2.371539$，并且只恢复 softmax 的一个元素：$0.253716$、$0.056612$ 或 $0.689672$。更一般地，$n$ 个输入上的梯度需要 $n$ 次扫描。对开篇那个 $10^8$ 个参数的网络，这把我们直接送回程序的 $10^8$ 次运行。前向模式消去了有限差分的步长，但没有消去运行的次数。

### 向量切量与雅可比矩阵的列（Vector Tangents and Jacobian Columns）

现在考虑向量值映射 $\mathbf f:\mathbb R^n\to\mathbb R^m$，雅可比矩阵为 $m\times n$ 的 $\mathbf J$。单独一次前向扫描计算什么？假设我们用任意方向 $\mathbf v$ 给输入播种，把输入 $j$ 设为 $x_j+v_j\varepsilon$。把我们的命题用到一维切片 $t\mapsto f_i(\mathbf x+t\mathbf v)$ 上，表明输出 $i$ 以 $f_i(\mathbf x)+(\nabla f_i\cdot\mathbf v)\,\varepsilon$ 的形式出现。因此把全部 $m$ 个输出的 $\varepsilon$ 部分收集起来，就产生向量 $\mathbf J\mathbf v$，称为*雅可比–向量积*（Jacobian–vector product, JVP）。当 $\mathbf v$ 是第 $j$ 个标准基向量 $\mathbf e_j$ 时，JVP 挑出 $\mathbf J$ 的第 $j$ 列。一次前向扫描把一个输入方向带过整个映射。

让我们在 $(0.5,0.5)$ 处的平面映射 $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$ 上验证这一点。它的雅可比矩阵，第 $i$ 行保存输出 $i$ 的偏导数，是

$$
\mathbf J=\begin{pmatrix}1&\cos y\\ x&1\end{pmatrix}
=\begin{pmatrix}1&0.877583\\0.5&1\end{pmatrix}.
$$

两次前向扫描，先用 $\mathbf e_1$ 播种，再用 $\mathbf e_2$，恢复它的两列。
```{.python .input #matrix-calculus-autodiff-forward-jvp}
def plane_dual(x, y):
    return [x + y.sin(), y + 0.5 * (x * x)]         # (x + sin y, y + x^2/2)

z0 = (0.5, 0.5)
cols = []
for seed in ((1.0, 0.0), (0.0, 1.0)):               # e1, then e2
    out = plane_dual(Dual(z0[0], seed[0]), Dual(z0[1], seed[1]))
    cols.append([out[0].b, out[1].b])               # tangent = J @ seed, a column
J_fwd = np.array(cols).T                            # columns side by side
J_exact = np.array([[1.0, np.cos(0.5)], [0.5, 1.0]])
print('forward-mode J:\n', J_fwd.round(6))
print('matches the analytic Jacobian:', np.allclose(J_fwd, J_exact))
```

注意 `Dual` 里没有任何东西强迫切量是标量。若我们给 $x$ 向量切量 $(1,0)$、给 $y$ 向量切量 $(0,1)$，每一次运算同时传播两个输入方向，输出 $i$ 的切量就变成 $\mathbf J$ 的第 $i$ 行。单独一次扫描能恢复整个矩阵吗？
```{.python .input #mdl-matrix-calculus-autodiff-vector-tangents-and-jacobian-columns-1}
out = plane_dual(Dual(z0[0], np.array([1.0, 0.0])),     # identity seed:
                 Dual(z0[1], np.array([0.0, 1.0])))     # both directions at once
J_one = np.array([out[0].b, out[1].b])                  # row i = tangent of f_i
print('one-pass J:\n', J_one.round(6))
print('matches the analytic Jacobian:', np.allclose(J_one, J_exact))
```

能，不过节省是虚幻的。现在每一次切量运算都作用在长度为 $n$ 的数组上，因此那一次扫描所做的算术大约是标量扫描的 $n$ 倍。数扫描次数和数算术不是一回事，我们将在 :numref:`subsec_mdl-cost-asymmetry` 里直接度量算术。对有 $10^8$ 个输入的标量损失，前向模式要么要求 $10^8$ 次标量扫描，要么要求一次携带长度为 $10^8$ 的切量的扫描。无论哪种，它的总工作都按程序的 $n$ 次运行来缩放。

## 反向模式与带（Reverse Mode and the Tape）
:label:`subsec_mdl-reverse-mode`

### 一个乘积的两种次序（Two Orders of One Product）

要消去因子 $n$，我们必须按相反的次序乘导数链。在 :numref:`sec_mdl-matrix-calculus` 里我们看到，$K$ 步程序 $\mathbf f=\mathbf f_K\circ\cdots\circ\mathbf f_1$ 的雅可比矩阵是各步雅可比矩阵的乘积，

$$
\mathbf J = \mathbf J_K\,\mathbf J_{K-1}\cdots\mathbf J_1,
$$
:eqlabel:`eq_mdl-ad-jacobian-product`

而这个乘积的加括号支配它的代价：宽度 $1000$ 的三层，左边乘一个行向量，从左边结合花费 $3\times10^6$ 次乘法，从右边结合花费 $2\times10^9$ 次（:numref:`fig_mdl-cal-jacobian-chain-order`）。自动微分引擎从不显式物化这些雅可比矩阵。它改为把一个种子向量一步一步传过去。前向模式从右边乘进一个列方向 $\mathbf v$；反向模式从左边乘进一个行向量 $\mathbf u^\top$：

$$
\mathbf J\mathbf v=\mathbf J_K\Bigl(\cdots\bigl(\mathbf J_2(\mathbf J_1\mathbf v)\bigr)\Bigr),
\qquad
\mathbf u^\top\mathbf J=\Bigl(\bigl((\mathbf u^\top\mathbf J_K)\mathbf J_{K-1}\bigr)\cdots\Bigr)\mathbf J_1.
$$
:eqlabel:`eq_mdl-ad-two-orders`

因为种子向量从一开始就在，每一步都是矩阵–向量积，而从不是矩阵–矩阵积。左边，一个输入方向向前走，产生 JVP $\mathbf J\mathbf v$。右边，一个输出方向向后走，产生*向量–雅可比积*（vector–Jacobian product, VJP） $\mathbf u^\top\mathbf J$，即 $\mathbf J$ 的各行以 $\mathbf u$ 为权的线性组合。令 $\mathbf u=\mathbf e_i$ 就抽出 $\mathbf J$ 的第 $i$ 行。

从这个对称性得出自动微分的基本代价规则。前向模式对每个输入方向需要一次扫描，反向模式对每个输出方向需要一次扫描，而每一次扫描的代价只是把程序求值一次的一个小的常数倍。对由 $+,-,\times,\div$ 建成的程序，Baur 与 Strassen 证明，把全部偏导数一起算出来，至多花费程序自身运算次数的一个固定倍数，在三到五之间，取决于数哪些运算 :cite:`Baur.Strassen.1983`。标量损失有一个 $1\times n$ 的雅可比矩阵，单独一行，因此用 $1$ 播种的一次反向扫描立刻返回整个梯度。:numref:`fig_mdl-cal-jacobian-shapes` 用矩阵形状说明这条规则。

![雅可比矩阵的形状决定更便宜的模式。标量损失有一个 $1\times n$ 的雅可比矩阵：一行，一次 VJP，一次反向传播。只有一个输入的映射有一个 $m\times 1$ 的雅可比矩阵：一列，一次 JVP，一次前向传播。完整的 $m\times n$ 雅可比矩阵，用更便宜的模式花费 $\min(m,n)$ 次扫描。](../img/mdl-cal-jacobian-shapes.svg)
:label:`fig_mdl-cal-jacobian-shapes`

两种模式从相反的两端求值完全相同的矩阵乘积。哪一端胜出，只取决于 $\mathbf J$ 的形状：更便宜的模式是种子数目与较短的那一边相符的那一种。神经网络的损失，一个标量输出、成百万或成十亿个参数，有可以想象的最一边倒的雅可比矩阵。

### 带（The Tape）

前向模式与反向模式传播的量根本不同。在一个把输入 $x$ 送到输出 $y$ 的程序里，中间变量 $v$ 的切量 $\dot v$ 度量当输入沿方向 $\dot x$ 移动时 $v$ 变化得有多快。相比之下，:numref:`sec_mdl-chain-rule-graphs` 引入的*伴随*（adjoint） $\bar v$ 是最终输出 $y$ 关于 $v$ 的全导数，对从 $v$ 到 $y$ 的所有路径求和。切量只依赖于 $v$ *之前*的步，而伴随依赖于 $v$ *之后*的步。例如在 $y=v^2$、$v=3x$ 里，我们有来自下方的 $\dot v=3\dot x$，以及来自上方的 $\bar v=2v$。

这种不对称规定了每种模式如何执行（:numref:`fig_mdl-cal-fwd-vs-rev`）。因为切量与值沿同一方向移动，前向模式在程序本身旁边一次扫描就完成；`Dual` 从不需要记住过去的中间值。然而伴随逆着执行流走：计算一个节点的伴随，需要每一个消耗它的节点的伴随，而那些伴随只有在程序到达输出之后才存在。因此反向模式分两个阶段跑。首先它向前执行程序，同时记录每一次初等运算；然后它把那份记录倒着重放。这份记录称为 *Wengert 带*（Wengert tape），也称 Wengert 表（Wengert list），得名于 :citet:`Wengert.1964` 为前向模式引入的初等运算表；把这张表倒过来就得到反向模式，由 :citet:`Linnainmaa.1970` 引入。

![链 $x\to a\to b\to\ell$ 上的前向模式与反向模式。两者都从左到右求值这条链（灰色）。前向模式（上）把切量 $\dot v$ 与值一起携带，每次扫描一个输入方向。反向模式（下）先跑这条链，再把伴随 $\bar v$，即 $\ell$ 关于 $v$ 的全导数，从种子 $\bar\ell=1$ 向后带，每次扫描一个输出方向，对标量损失这就是整个梯度。](../img/mdl-cal-fwd-vs-rev.svg)
:label:`fig_mdl-cal-fwd-vs-rev`

我们可以用大约四十行 Python 搭一个能工作的反向模式引擎。带上的每个节点保存它的前向值、它的父节点，以及一个小的反向闭包。给定节点自己的伴随 $g$，这个闭包把节点的贡献加到每个父节点的伴随上：对 $c=a+b$，它把 $g$ 加到两个父节点上，而对 $c=ab$，它把 $b\,g$ 加到 $\bar a$ 上、把 $a\,g$ 加到 $\bar b$ 上。函数 `backprop` 对图做拓扑排序，使每个节点出现在它的父节点之后，用 $1$ 给输出伴随播种，并按相反次序调用闭包。和 `Dual` 一样，这个类在前向与反向两步上都维护一个 `ops` 计数器。
```{.python .input #matrix-calculus-autodiff-tape}
class Var:
    """A scalar node on the autodiff tape; .grad accumulates the adjoint."""
    ops = 0                                         # recorded ops + backward steps
    def __init__(self, value, parents=(), backward=lambda g: None):
        self.value = value
        self.grad = 0.0
        self._parents = parents                     # nodes this one depends on
        self._backward = backward                   # pushes adjoint to parents
    def __add__(self, o):
        o = o if isinstance(o, Var) else Var(o)
        Var.ops += 1
        out = Var(self.value + o.value, (self, o))
        def back(g):                                # d(a+b) = 1*g to each parent
            Var.ops += 1
            self.grad += g; o.grad += g
        out._backward = back
        return out
    __radd__ = __add__
    def __mul__(self, o):
        o = o if isinstance(o, Var) else Var(o)
        Var.ops += 1
        out = Var(self.value * o.value, (self, o))
        def back(g):                                # product rule, reversed
            Var.ops += 1
            self.grad += o.value * g; o.grad += self.value * g
        out._backward = back
        return out
    __rmul__ = __mul__

def backprop(node):
    """Topologically sort the tape and replay it backward from `node`."""
    order, seen = [], set()
    def visit(v):
        if v not in seen:
            seen.add(v)
            for p in v._parents:
                visit(p)
            order.append(v)
    visit(node)
    node.grad = 1.0                                 # seed the output adjoint
    for v in reversed(order):
        v._backward(v.grad)
```

虽然 `Var` 只实现了 `+` 与 `*`，对我们的第三个贯穿例子 $y=(uv+u)^2$ 这就够了。在跑代码之前，让我们在 $u=2$、$v=-3$ 处用手追踪整个反向扫描。前向传播记录三次初等运算：$t=uv=-6$，然后 $r=t+u=-4$，最后 $y=r\cdot r=16$。反向扫描按一种逆拓扑序访问节点，例如 $y,r,t,u,v$，保证每个节点只在所有依赖它的节点之后才被处理（`backprop` 恰好在 $u$ 之前访问 $v$，这同样有效）。每个伴随是沿它的出边到达的贡献之和，而每一份贡献把消耗者的伴随乘以局部导数：

| 节点 | 出边及其贡献 | 伴随 |
|----|----|----|
| $y$ | 无：种子 | $\bar y=1$ |
| $r$ | $y=r\cdot r$ 的两个自变量：$\bar y\,r+\bar y\,r$ | $\bar r=-8$ |
| $t$ | $r=t+u$：$\bar r\cdot1$ | $\bar t=-8$ |
| $u$ | $r=t+u$ 与 $t=uv$：$\bar r\cdot1+\bar t\cdot v$ | $\bar u=-8+24=16$ |
| $v$ | $t=uv$：$\bar t\cdot u$ | $\bar v=-16$ |

直接对 $y=(uv+u)^2$ 求导确认两个答案：$\partial y/\partial u=2(uv+u)(v+1)=2(-4)(-2)=16$，以及 $\partial y/\partial v=2(uv+u)\,u=2(-4)(2)=-16$。注意累积在图的两处有多关键：$r$ 同时喂给最终乘积的两个自变量，而 $u$ 同时喂给 $t$ 与 $r$（:numref:`fig_mdl-cal-tape-dag`）。覆盖而不是相加，会留下 $\bar r=-4$，即使 $\bar r$ 已经固定，也会把 $\bar u$ 留成 $-8$ 或 $24$，取决于哪个闭包碰巧最后跑。因为伴随对所有出边求和（链式法则的路径求和），每一个反向闭包都必须用 `+=` 来累积。

![$y=(uv+u)^2$ 在 $u=2$、$v=-3$ 处的带。每个框显示其节点的前向值；橙色标签显示它的伴随，即 $y$ 关于该节点的导数。这张图是菱形，不是链：$u$ 同时喂给 $t=uv$ 与 $r=t+u$，而 $r$ 同时喂给 $y=r\cdot r$ 的两个自变量，因此 $r$ 与 $u$ 的伴随是两份贡献之和。](../img/mdl-cal-tape-dag.svg)
:label:`fig_mdl-cal-tape-dag`

用 `Var` 记录同一个表达式并跑一次反向扫描，得到：
```{.python .input #mdl-matrix-calculus-autodiff-the-tape-1}
u, v = Var(2.0), Var(-3.0)
r = u * v + u                                       # t = uv, then r = t + u
y = r * r                                           # r feeds both arguments
backprop(y)
print('our tape  : dy/du = %.4f  dy/dv = %.4f' % (u.grad, v.grad))
```

这些与我们手算追踪里的 $\bar u$ 和 $\bar v$ 相符。生产级的深度学习框架在张量尺度上跑完全相同的算法，并产生同样的两个导数：
```{.python .input #matrix-calculus-autodiff-tape-check}
#@tab pytorch
ut = torch.tensor(2.0, requires_grad=True)
vt = torch.tensor(-3.0, requires_grad=True)
rt = ut * vt + ut
(rt * rt).backward()                                # framework autograd
print('torch     : dy/du = %.4f  dy/dv = %.4f' % (ut.grad, vt.grad))
```

```{.python .input #matrix-calculus-autodiff-tape-check}
#@tab mxnet
um, vm = mnp.array(2.0), mnp.array(-3.0)
um.attach_grad(); vm.attach_grad()
with autograd.record():                             # framework autograd
    rm = um * vm + um
    ym = rm * rm
ym.backward()
print('mxnet     : dy/du = %.4f  dy/dv = %.4f' % (float(um.grad), float(vm.grad)))
```

```{.python .input #matrix-calculus-autodiff-tape-check}
#@tab tensorflow
ut, vt = tf.Variable(2.0), tf.Variable(-3.0)
with tf.GradientTape() as tape:                     # framework autograd
    rt = ut * vt + ut
    yt = rt * rt
du, dv = tape.gradient(yt, [ut, vt])
print('tensorflow: dy/du = %.4f  dy/dv = %.4f' % (float(du), float(dv)))
```

```{.python .input #matrix-calculus-autodiff-tape-check}
#@tab jax
def g(u, v):
    r = u * v + u
    return r * r
du, dv = jax.grad(g, argnums=(0, 1))(2.0, -3.0)     # framework autograd
print('jax       : dy/du = %.4f  dy/dv = %.4f' % (float(du), float(dv)))
```

生产级框架与我们的玩具 `Var` 引擎在三个实践方面不同，没有一个改变底层算法。第一，它的节点保存整个张量而不是标量，因此每个反向闭包实现整个张量运算的 VJP，例如矩阵乘法的 $\bar{\mathbf X}=\bar{\mathbf Y}\mathbf W^\top$ 与 $\bar{\mathbf W}=\mathbf X^\top\bar{\mathbf Y}$（:numref:`subsec_mdl-layer-vjp`）。第二，它的原语库大得多，每一个都配有一条手工调好的 VJP 法则。第三，框架用两种方式之一构造计算图（computation graph）。*即时带*（eager tape）在程序执行时动态记录运算，正如 `Var` 所做的。*追踪器*（tracer）则相反，在抽象的占位输入上把程序跑一次，以捕获它的运算序列，为每一步建立线性化的前向模式法则，然后把序列转置并倒过来。两条路线产生完全相同的反向扫描。用到神经网络上，这种反向模式扫描就是深度学习所称的*反向传播* :cite:`Rumelhart.Hinton.Williams.ea.1988`。

:begin_tab:`pytorch`
PyTorch 即时记录：对 `requires_grad=True` 的张量的每一次运算都往图上追加一个节点，`backward()` 把这些节点倒着重放。
:end_tab:

:begin_tab:`mxnet`
MXNet 在 `autograd.record()` 内部即时记录，`backward()` 把所记录的图倒着重放。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 在 `GradientTape` 上下文内部即时记录，`tape.gradient` 把带倒着重放。
:end_tab:

:begin_tab:`jax`
JAX 是追踪器：`jax.grad` 追踪函数，并返回一个新的 Python 函数，执行转置后的反向扫描。
:end_tab:

框架也继承对偶数命题的假设：每一个原语必须在它所收到的自变量处可微。掩码（mask）是这条假设在实践中最常失败的地方。假设我们对一个填充向量的实数元素求和 $\log x_i$，并且一个 `where` 把填充元素设为零。`where` 在两个都已经算出来的值之间选择，因此 $\log$ 仍然在填充上运行，这里 $x_2=0$。前向传播不受损：$-\infty$ 被丢掉，损失是 $\log 2\approx0.6931$。然而在反向扫描上，`where` 把伴随 $0$ 送进被丢掉的分支，$\log$ 的 VJP 把它乘以局部导数 $1/0=\infty$。在浮点算术里 $0\cdot\infty$ 不是 $0$，而是 NaN。
```{.python .input #mdl-matrix-calculus-autodiff-the-tape-2}
#@tab pytorch
x = torch.tensor([2.0, 0.0], requires_grad=True)    # x[1] is padding
mask = torch.tensor([True, False])
loss = torch.where(mask, torch.log(x), 0.0).sum()   # sum of log x, real entries
loss.backward()
print('one where   : loss = %.4f, grad =' % loss.item(), x.grad.numpy())
x.grad = None
safe = torch.where(mask, x, 1.0)                    # padding never reaches log
loss = torch.where(mask, torch.log(safe), 0.0).sum()
loss.backward()
print('double where: loss = %.4f, grad =' % loss.item(), x.grad.numpy())
```

```{.python .input #mdl-matrix-calculus-autodiff-the-tape-2}
#@tab mxnet
x = mnp.array([2.0, 0.0])                           # x[1] is padding
mask = mnp.array([True, False])
x.attach_grad()
with autograd.record():
    loss = mnp.where(mask, mnp.log(x), 0.0).sum()   # sum of log x, real entries
loss.backward()
print('one where   : loss = %.4f, grad =' % float(loss), x.grad)
with autograd.record():
    safe = mnp.where(mask, x, 1.0)                  # padding never reaches log
    loss = mnp.where(mask, mnp.log(safe), 0.0).sum()
loss.backward()
print('double where: loss = %.4f, grad =' % float(loss), x.grad)
```

```{.python .input #mdl-matrix-calculus-autodiff-the-tape-2}
#@tab tensorflow
x = tf.Variable([2.0, 0.0])                         # x[1] is padding
mask = tf.constant([True, False])
with tf.GradientTape(persistent=True) as tape:
    one = tf.reduce_sum(tf.where(mask, tf.math.log(x), 0.0))
    safe = tf.where(mask, x, 1.0)                   # padding never reaches log
    two = tf.reduce_sum(tf.where(mask, tf.math.log(safe), 0.0))
g1, g2 = tape.gradient(one, x), tape.gradient(two, x)
print('one where   : loss = %.4f, grad =' % float(one), g1.numpy())
print('double where: loss = %.4f, grad =' % float(two), g2.numpy())
```

```{.python .input #mdl-matrix-calculus-autodiff-the-tape-2}
#@tab jax
x = jnp.array([2.0, 0.0])                           # x[1] is padding
mask = jnp.array([True, False])
def one(x):                                         # sum of log x, real entries
    return jnp.where(mask, jnp.log(x), 0.0).sum()
def two(x):
    safe = jnp.where(mask, x, 1.0)                  # padding never reaches log
    return jnp.where(mask, jnp.log(safe), 0.0).sum()
print('one where   : loss = %.4f, grad =' % one(x), jax.grad(one)(x))
print('double where: loss = %.4f, grad =' % two(x), jax.grad(two)(x))
```

第一行报告梯度 $(0.5, \textrm{NaN})$，尽管损失根本不依赖于填充元素，那里的真导数是 $0$。单独一个 NaN 不是局部的瑕疵：每一个在 $x_2$ 上游的参数都收到它。第二行显示标准的补救，*双重 where*（double where）。内层 `where` 在原语看到被掩掉的元素之前，把它们换成一个无害的值，这里是 $1$，这样就不会形成无穷的局部导数，梯度是 $(0.5, 0)$。把自变量钳制到离开定义域的边缘，起同样的作用。同样的陷阱在 $0$ 处等着 $\sqrt{x}$，随之而来的是在 $\mathbf x=\mathbf 0$ 处按 $\sqrt{\sum_i x_i^2}$ 计算的范数（norm）。

### 参数梯度（Parameter Gradients）
:label:`subsec_mdl-param-gradients`

到目前为止，雅可比乘积 :eqref:`eq_mdl-ad-jacobian-product` 追踪的是关于网络输入的导数，而训练需要的是关于权重（weight）的导数。幸运的是，权重梯度从同一次反向扫描里、经由层的 VJP 法则掉出来（:numref:`subsec_mdl-layer-vjp`）。对线性层 $\mathbf h_k=\mathbf W_k\mathbf h_{k-1}$，权重矩阵 $\mathbf W_k$ 的形状为 $d_k\times d_{k-1}$，这条法则写成

$$
\nabla_{\mathbf W_k}\ell=\bar{\mathbf h}_k\,\mathbf h_{k-1}^\top,
$$
:eqlabel:`eq_mdl-ad-param-grad`

这是从上方到达的伴随与从下方存储的激活的外积（outer product）。直观上，一个权重的重要性，正比于它的输出影响损失的强度，也正比于它的输入激活有多大。对我们的代价分析要紧的是，这条法则花费多少算术。

形成外积 $\bar{\mathbf h}_k\,\mathbf h_{k-1}^\top$ 花费 $d_kd_{k-1}$ 次乘法，与前向矩阵–向量积 $\mathbf W_k\mathbf h_{k-1}$ 同样多。把伴随传到上一层，$\bar{\mathbf h}_{k-1}^\top=\bar{\mathbf h}_k^\top\mathbf W_k$，再花费 $d_kd_{k-1}$ 次乘法。以乘法来度量，反向扫描因此大约花费两次前向传播，所以一次前向传播加上一次反向扫描大约花费三次前向传播，与开篇的 30 ms 相符。相比之下，前向模式必须把每一个单独的权重当作它自己的输入方向，单独一层就需要 $d_kd_{k-1}$ 次扫描。这就是为什么没有框架用前向模式训练神经网络。

### 两种模式的代价（Cost of the Two Modes）
:label:`subsec_mdl-cost-asymmetry`

因为两个引擎都是我们自己搭的，我们可以直接度量它们的运算次数，而不依赖渐近论证。取 $f(\mathbf x)=(\sum_j x_j^2)^2$，在 $n=200$ 个输入 $x_j=0.01\,j$ 上，$j=1,\ldots,200$。我们选择一个只由 $+$ 与 $\times$ 建成的多项式，这样 `Var` 可以记录它，而不必添加 `exp` 与 `log` 的闭包（那些会照搬 `Dual` 的方法）。它的梯度是 $\nabla f=4\bigl(\sum_jx_j^2\bigr)\mathbf x$，一次普通求值跑 $2n+1=401$ 次原语运算：$n$ 次平方、$n$ 次加法，以及最后一次平方。前向模式显然需要 $200$ 次、每次 $401$ 次运算的扫描。在读下面的输出之前，停一下，猜猜反向模式会花费多少次运算。
```{.python .input #mdl-matrix-calculus-autodiff-the-cost-asymmetry-measured}
n = 200
def f(xs):                       # f: R^n -> R, from + and * alone
    total = 0.0
    for x in xs:
        total = total + x * x
    return total * total         # (sum of squares)^2

xs0 = [0.01 * (j + 1) for j in range(n)]
Dual.ops = 0
grad_fwd = [f([Dual(x, 1.0 if k == j else 0.0) for k, x in enumerate(xs0)]).b
            for j in range(n)]   # forward mode: one pass per input direction
Var.ops = 0
xs = [Var(x) for x in xs0]       # reverse mode: one recorded pass...
backprop(f(xs))                  # ...and one backward sweep for all n partials
grad_rev = [x.grad for x in xs]

gap = max(abs(a - b) for a, b in zip(grad_fwd, grad_rev))
print(f'forward mode: {Dual.ops:,} operations ({n} passes of {2 * n + 1})')
print(f'reverse mode: {Var.ops:,} operations (one recorded pass, one sweep)')
print(f'ratio {Dual.ops / Var.ops:.1f}, largest gradient difference {gap:.1e}')
```

前向模式执行了 $80{,}200=n(2n+1)$ 次运算，而反向模式只执行了 $802=2(2n+1)$ 次：前向传播期间记录 $401$ 次，扫描期间 $401$ 个反向闭包。比值是 $100=n/2$，两个梯度在每一个印出的数位上相符。对这些引擎，扫描次数相差因子 $n$，运算次数相差 $n/2$；在 $n=10^8$ 处，这在同一个小常数之内恢复开篇的因子。

乍看，测得的因子二似乎与我们早先引用的因子三相矛盾。并不：`Var.ops` 把每个反向闭包算成一次运算，尽管乘法的闭包自己做两次乘法。直接数标量乘法，反向扫描上是 $402$ 次，前向传播上是 $201$ 次，因此把值与梯度一起算，花费单独算值的三倍，正如线性层那样。把累积伴随的加法也算进去，反向扫描到 $1204$ 次运算，总因子到四，仍然远在 Baur–Strassen 界之内。

反向模式用内存换这份速度。带必须保留全部 $401$ 个记录下来的中间值，直到反向扫描消耗它们，而前向模式像原来的程序一样，只保存当前值以及它们的切量。

### 梯度检查点（Gradient Checkpointing）
:label:`subsec_mdl-checkpointing`

一次有 $T$ 个被记录步的计算，把 $T$ 个中间值留在内存里，直到反向扫描到达它们。在深层神经网络里，这些值是批次里每一个例子、每一层的激活，而常常是激活内存、而不是算术，限制了批量大小（batch size）或深度。

最简单的补救是把带分成每段 $s$ 步。前向传播期间，我们只保存每第 $s$ 个值，即 $T/s$ 个*检查点*（checkpoint），并把其间的一切丢掉。当反向扫描到达一段时，它从保存的检查点把该段的 $s$ 步重算到一条临时带上，把这条短带向后扫描，并立刻释放它。任何时刻，内存只保存 $T/s$ 个检查点加上一段长度为 $s$ 的活跃段。选择 $s$ 来平衡这两项，就极小化峰值内存：

$$
M(s)=\frac{T}{s}+s,
\qquad
\min_s M(s)=M(\sqrt T)=2\sqrt T.
$$
:eqlabel:`eq_mdl-ad-checkpoint-memory`

这个最小值或者来自令 $M'(s)=1-T/s^2=0$，或者直接来自 AM–GM 不等式 $T/s+s\ge2\sqrt T$。峰值内存现在只按计算长度的平方根增长，而不是线性增长。因为每一步被重算一次，额外的计算只是再一次前向传播。对 $T=400$，段长 $s=1,5,10,20,100,400$ 给出峰值内存 $M=401,85,50,40,104,401$，最小值在 $s=20=\sqrt{400}$。在 $T=10^4$ 处，长度为 $s=100$ 的段只存储 $200$ 个值，而不是 $10{,}000$ :cite:`Chen.Xu.Zhang.ea.2016`。:numref:`fig_mdl-cal-checkpointing` 说明这个日程。

![$T$ 步的带上的梯度检查点。普通反向模式（上）保留全部 $T$ 个值，直到反向扫描使用它们。检查点（下）保留每第 $s$ 个值；当反向扫描到达一段时，该段从它的检查点重算，然后被扫描。内存是 $T/s+s$，在 $s=\sqrt T$ 处为 $2\sqrt T$，代价是再一次前向传播。](../img/mdl-cal-checkpointing.svg)
:label:`fig_mdl-cal-checkpointing`

重要的是，检查点改变时间和内存，却完全不改变梯度，只要重算是确定性的：重算的中间值于是相同，所得的导数与普通反向模式逐位相符。深度学习框架在网络块的层次上暴露这个折中，只存储一个做了检查点的块的输入，并在反向传播期间重跑该块。那里的附加条件需要小心。重跑的块会抽一个新的暂退法（dropout）掩码，除非随机数生成器的状态被恢复；批量归一化（batch normalization）会第二次更新它的运行统计量；非确定性的 GPU 核不必再现第一次运行的比特。把同一个想法在每一段内部递归地用，把内存一路压到 $O(\log T)$，代价是 $O(T\log T)$ 的重算。

## 复合雅可比乘积（Composing Jacobian Products）
:label:`subsec_mdl-composing-products`

自动微分提供我们的玩具引擎刚刚搭好的两个线性算子：前向模式的 JVP $\mathbf J\mathbf v$，以及反向模式的 VJP $\mathbf u^\top\mathbf J$。一旦两者都可以作为可复合的原语使用，我们就能计算方向曲率、穿过数值求解器求导，或在需要时组装完整的雅可比矩阵。

:begin_tab:`mxnet`
MXNet 的 autograd 只提供反向模式的 VJP，因此下面的 MXNet 代码绕开缺失的 JVP。
:end_tab:

### 雅可比–向量积与向量–雅可比积（Jacobian–Vector and Vector–Jacobian Products）
:label:`subsec_mdl-jvp-vjp`

在 :numref:`subsec_autograd_fwd_rev` 里，我们遇到了两种乘积的框架 API。让我们在 $(0.5,0.5)$ 处、$\mathbf v=\mathbf u=(1,2)$ 的平面映射上求它们的值。用我们早先用 `Dual` 算出的雅可比矩阵，我们期望 $\mathbf J\mathbf v=(1+2\cdot0.8776,\ 0.5+2)=(2.7552,\ 2.5)$ 以及 $\mathbf u^\top\mathbf J=(1+2\cdot0.5,\ 0.8776+2)=(2,\ 2.8776)$，框架调用直接与这些值相符。
```{.python .input #mdl-matrix-calculus-autodiff-jacobian-vector-and-vector-jacobian-products}
#@tab pytorch
def plane(z):                                       # (x + sin y, y + x^2/2)
    return torch.stack([z[0] + torch.sin(z[1]), z[1] + 0.5 * z[0]**2])

z0 = torch.tensor([0.5, 0.5])
v, u = torch.tensor([1.0, 2.0]), torch.tensor([1.0, 2.0])
_, Jv = torch.func.jvp(plane, (z0,), (v,))          # forward mode: J v
_, vjp_fn = torch.func.vjp(plane, z0)               # reverse mode: records once,
uJ, = vjp_fn(u)                                     # then u^T J per seed
J = torch.func.jacrev(plane)(z0)                    # one VJP per row
print('J v   =', Jv.numpy().round(4))
print('u^T J =', uJ.numpy().round(4))
print('J     =', J.numpy().astype(float).round(4).tolist())
```

```{.python .input #mdl-matrix-calculus-autodiff-jacobian-vector-and-vector-jacobian-products}
#@tab mxnet
def plane(z):                                       # (x + sin y, y + x^2/2)
    return mnp.stack([z[0] + mnp.sin(z[1]), z[1] + 0.5 * z[0]**2])

def vjp(u):                                         # one reverse sweep seeded with u
    z = mnp.array([0.5, 0.5])
    z.attach_grad()
    with autograd.record():
        y = plane(z)
    y.backward(u)
    return z.grad

v, u = mnp.array([1.0, 2.0]), mnp.array([1.0, 2.0])
uJ = vjp(u)                                         # reverse mode: u^T J
J = mnp.stack([vjp(mnp.array([1.0, 0.0])),          # one VJP per row
               vjp(mnp.array([0.0, 1.0]))])
Jv = mnp.dot(J, v)                                  # no forward mode: J v from J
print('J v   =', Jv.asnumpy().round(4))
print('u^T J =', uJ.asnumpy().round(4))
print('J     =', J.asnumpy().astype(float).round(4).tolist())
```

```{.python .input #mdl-matrix-calculus-autodiff-jacobian-vector-and-vector-jacobian-products}
#@tab tensorflow
def plane(z):                                       # (x + sin y, y + x^2/2)
    return tf.stack([z[0] + tf.sin(z[1]), z[1] + 0.5 * z[0]**2])

z0 = tf.constant([0.5, 0.5])
v, u = tf.constant([1.0, 2.0]), tf.constant([1.0, 2.0])
with tf.autodiff.ForwardAccumulator(z0, v) as acc:  # forward mode: J v
    y = plane(z0)
Jv = acc.jvp(y)
with tf.GradientTape(persistent=True) as tape:      # reverse mode: one tape
    tape.watch(z0)
    y = plane(z0)
uJ = tape.gradient(y, z0, output_gradients=u)       # u^T J
J = tape.jacobian(y, z0)                            # one VJP per row
print('J v   =', Jv.numpy().round(4))
print('u^T J =', uJ.numpy().round(4))
print('J     =', J.numpy().astype(float).round(4).tolist())
```

```{.python .input #mdl-matrix-calculus-autodiff-jacobian-vector-and-vector-jacobian-products}
#@tab jax
def plane(z):                                       # (x + sin y, y + x^2/2)
    return jnp.stack([z[0] + jnp.sin(z[1]), z[1] + 0.5 * z[0]**2])

z0 = jnp.array([0.5, 0.5])
v, u = jnp.array([1.0, 2.0]), jnp.array([1.0, 2.0])
_, Jv = jax.jvp(plane, (z0,), (v,))                 # forward mode: J v
_, vjp_fn = jax.vjp(plane, z0)                      # reverse mode: records once,
uJ, = vjp_fn(u)                                     # then u^T J per seed
J = jax.jacfwd(plane)(z0)                           # one JVP per column
print('J v   =', np.asarray(Jv).round(4))
print('u^T J =', np.asarray(uJ).round(4))
print('J     =', np.asarray(J, dtype=float).round(4).tolist())
```

:begin_tab:`mxnet`
MXNet 的 autograd 只支持反向模式。这一栏由两次 VJP 搭出 $\mathbf J$，每个一行，再把它乘以 $\mathbf v$；在一个 $2\times2$ 的映射上，这并不比两次 JVP 更贵。
:end_tab:

JVP 与 VJP 都花费一次扫描，并且只传播一个导数信息的向量，不过 VJP 还必须在它的带上保存前向中间值。组装一个稠密的 $m\times n$ 雅可比矩阵，在更便宜的模式下花费 $\min(m,n)$ 次扫描，外加 $mn$ 个数的存储。当 $n$ 很小，如这个 $2\times2$ 的例子，或者当算法需要它的行列式（determinant），如用 $|\det\mathbf J|$ 变换概率密度的归一化流（normalizing flow），物化完整矩阵才是正确的选择。

### 海森–向量积（Hessian–Vector Products）
:label:`subsec_mdl-hvp`

对一个有 $n=10^6$ 个参数的模型，海森矩阵（Hessian）有 $10^{12}$ 个元素，在 float32 下要占 4 TB。然而二阶优化方法很少需要矩阵本身。牛顿法只用海森矩阵来解 $\mathbf H\mathbf d=-\nabla\ell$，以求更新步 $\mathbf d$，而 Newton–CG（或截断牛顿）用共轭梯度解这个线性系统，这是一个迭代求解器，它只通过矩阵–向量积 $\mathbf H\mathbf v$ 访问 $\mathbf H$ :cite:`Nocedal.Wright.2006,Martens.2010`。我们能在从不形成 $\mathbf H$ 的情况下计算 $\mathbf H\mathbf v$ 吗？

能，办法是把反向模式与前向模式复合。因为海森矩阵是梯度映射 $\nabla\ell$ 的雅可比矩阵，乘积 $\mathbf H\mathbf v$ 不过是梯度的一个 JVP，度量梯度沿 $\mathbf v$ 变化得有多快：

$$
\mathbf H\mathbf v
   = \mathbf J_{\nabla \ell}\,\mathbf v
   = \left.\frac{d}{dt}\right|_{t=0}\nabla \ell(\mathbf x + t\mathbf v).
$$
:eqlabel:`eq_mdl-hvp`

一次反向扫描求值 $\nabla\ell$，再把一次前向模式穿过这次梯度计算，用切量 $\mathbf v$ 播种，就沿 $\mathbf v$ 对它求导。这种复合称为*前向套反向*（forward-over-reverse） :cite:`Pearlmutter.1994`。无论维数 $n$ 多大，它的代价只是计算单独一个梯度的一个小的常数倍。

对数和指数给我们一个有闭式（closed form）答案的干净检验。它的梯度是 softmax $\mathbf p$，因此它的海森矩阵是 softmax 的雅可比矩阵（:numref:`sec_mdl-matrix-calculus`，等价地，是独热（one-hot）向量 $\mathbf e_J$ 的协方差矩阵，其中 $J$ 从 $\mathbf p$ 抽取）。因此，

$$
\mathbf H=\operatorname{diag}(\mathbf p)-\mathbf p\mathbf p^\top,
\qquad
\mathbf H\mathbf v=\mathbf p\odot\mathbf v-\mathbf p\,(\mathbf p^\top\mathbf v),
$$
:eqlabel:`eq_mdl-ad-lse-hessian`

其中 $\odot$ 表示逐元乘法。求值右端只需要 $3n$ 次乘法，从不建立一个 $n\times n$ 矩阵。在 $\mathbf x=(1,-0.5,2)$ 与 $\mathbf v=(1,0.5,-1)$ 处，我们有 $\mathbf p=(0.2537,0.0566,0.6897)$ 与 $\mathbf p^\top\mathbf v=-0.4077$，这给出

$$
\mathbf H\mathbf v=(0.3571,\ 0.0514,\ -0.4085).
$$

注意这是一次真正的检查，不同于在二次式 $\tfrac12\mathbf x^\top\mathbf A\mathbf x$ 上测试。对二次式，$\mathbf v$ 处的梯度碰巧等于 $\mathbf H\mathbf v$，因此一个有错的实现仍然可能通过；对对数和指数，$\mathbf H$ 随 $\mathbf x$ 变化，而 $\mathbf v$ 处的梯度 $\operatorname{softmax}(\mathbf v)=(0.574,0.348,0.078)$ 与 $\mathbf H\mathbf v$ 毫不接近。

两种模式都可用时，前向套反向只占一行代码。
```{.python .input #mdl-matrix-calculus-autodiff-hessian-vector-products-one-order-up}
#@tab pytorch
x = torch.tensor([1.0, -0.5, 2.0])
v = torch.tensor([1.0, 0.5, -1.0])
lse = lambda x: torch.logsumexp(x, 0)
_, Hv = torch.func.jvp(torch.func.grad(lse), (x,), (v,))  # forward over reverse
p = torch.softmax(x, 0)
print('forward over reverse :', Hv.numpy().round(4))
print('p*v - p (p.v)        :', (p * v - p * (p @ v)).numpy().round(4))
```

```{.python .input #mdl-matrix-calculus-autodiff-hessian-vector-products-one-order-up}
#@tab mxnet
def grad_lse(x):                                    # reverse-mode gradient of lse
    x = x.copy()
    x.attach_grad()
    with autograd.record():
        ell = mnp.log(mnp.exp(x).sum())
    ell.backward()
    return x.grad

x = mnp.array([1.0, -0.5, 2.0], dtype=np.float64)
v = mnp.array([1.0, 0.5, -1.0], dtype=np.float64)
h = 1e-4                                            # directional derivative of
Hv = (grad_lse(x + h * v) - grad_lse(x - h * v)) / (2 * h)   # the gradient
p = mnp.exp(x) / mnp.exp(x).sum()
print('derivative of gradient:', Hv.asnumpy().round(4))
print('p*v - p (p.v)         :', (p * v - p * mnp.dot(p, v)).asnumpy().round(4))
```

```{.python .input #mdl-matrix-calculus-autodiff-hessian-vector-products-one-order-up}
#@tab tensorflow
x = tf.Variable([1.0, -0.5, 2.0])
v = tf.constant([1.0, 0.5, -1.0])
with tf.autodiff.ForwardAccumulator(x, v) as acc:   # forward over ...
    with tf.GradientTape() as tape:                 # ... reverse
        ell = tf.reduce_logsumexp(x)
    g = tape.gradient(ell, x)
Hv = acc.jvp(g)
p = tf.nn.softmax(x)
print('forward over reverse :', Hv.numpy().round(4))
print('p*v - p (p.v)        :', (p * v - p * tf.tensordot(p, v, 1)).numpy().round(4))
```

```{.python .input #mdl-matrix-calculus-autodiff-hessian-vector-products-one-order-up}
#@tab jax
x = jnp.array([1.0, -0.5, 2.0])
v = jnp.array([1.0, 0.5, -1.0])
_, Hv = jax.jvp(jax.grad(jax.nn.logsumexp), (x,), (v,))  # forward over reverse
p = jax.nn.softmax(x)
print('forward over reverse :', np.asarray(Hv).round(4))
print('p*v - p (p.v)        :', np.asarray(p * v - p * (p @ v)).round(4))
```

:begin_tab:`mxnet`
MXNet 没有前向模式，它的二阶 autograd 也不覆盖 `exp`。因此这一栏把 :eqref:`eq_mdl-hvp` 直接求值为反向模式梯度的中心差分（central difference），步长 $h=10^{-4}$，用 float64，与解析公式大约相符到八位。
:end_tab:

算出的乘积与 :eqref:`eq_mdl-ad-lse-hessian` 在全部印出的精度上相符，而从不形成 $3\times3$ 的海森矩阵。在练习 :exref:`ex_mdl-matrix-calculus-autodiff-hessian-vector-product` 里，你将直接用我们的 `Dual` 与 `Var` 类搭建同一个乘积，并把前向套反向与反向套反向比较。

### 隐式微分（Implicit Differentiation）
:label:`subsec_mdl-implicit-diff`

并非每一个感兴趣的量都来自显式公式。许多是作为方程的解隐式定义的，并由迭代求解器计算：递推的不动点、物理系统的平衡，或内层优化问题的极小值点。把二十次牛顿迭代记到带上、再穿过它们全部做反向传播，确实能工作，但它存储每一个中间迭代，并对求解器碰巧走过的那条特定轨迹求导。我们能只从定义方程得到导数吗？

从最简单的情形开始：一个未知量的单个方程 $g(x,\theta)=x^2-\theta=0$，它的解是 $x^\star=\sqrt\theta$。与其对闭式求导，不如直接把恒等式 $x^\star(\theta)^2-\theta\equiv0$ 对 $\theta$ 求导。这给出 $2x^\star\,dx^\star/d\theta-1=0$，对导数求解得到

$$
\frac{dx^\star}{d\theta}=\frac{1}{2x^\star}=\frac{1}{2\sqrt\theta},
$$

这确实是 $\sqrt\theta$ 的导数（在 $\theta=4$ 处等于 $0.25$）。关键是，我们从没用过 $x^\star$ 的显式公式，只用了方程 $g(x,\theta)=0$ 以及解本身的值。

一般结果是*隐函数定理*（implicit function theorem） :cite:`Rudin.1976`，我们不加证明地陈述它。设 $\mathbf g(\mathbf x,\boldsymbol\theta)$ 把 $\mathbb R^d\times\mathbb R^p$ 映到 $\mathbb R^d$，假设 $\mathbf g$ 在 $\mathbf g=\mathbf 0$ 的一个解 $(\mathbf x^\star,\boldsymbol\theta)$ 附近连续可微，并假设雅可比矩阵 $\partial\mathbf g/\partial\mathbf x$ 在那里可逆。则在 $\boldsymbol\theta$ 的一个邻域（neighborhood）内，解是一个可微函数 $\mathbf x^\star(\boldsymbol\theta)$。把链式法则用到恒等式 $\mathbf g(\mathbf x^\star(\boldsymbol\theta),\boldsymbol\theta)\equiv\mathbf 0$ 上，给出 $\frac{\partial\mathbf g}{\partial\mathbf x}\frac{\partial\mathbf x^\star}{\partial\boldsymbol\theta}
+\frac{\partial\mathbf g}{\partial\boldsymbol\theta}=\mathbf 0$，因此

$$
\frac{\partial\mathbf x^\star}{\partial\boldsymbol\theta}
   = -\Bigl(\frac{\partial\mathbf g}{\partial\mathbf x}\Bigr)^{\!-1}
     \frac{\partial\mathbf g}{\partial\boldsymbol\theta}.
$$
:eqlabel:`eq_mdl-implicit-grad`

右端的两个雅可比矩阵都只在解 $(\mathbf x^\star,\boldsymbol\theta)$ 处求值。计算完整的导数矩阵，对每个参数花费一次以 $\partial\mathbf g/\partial\mathbf x$ 为系数的线性求解，与求解器走了多少次迭代无关。更好的是，写成 VJP，对全部参数合在一起只需要一次线性求解：$\mathbf u^\top\partial\mathbf x^\star/\partial\boldsymbol\theta
=-\mathbf a^\top\partial\mathbf g/\partial\boldsymbol\theta$，其中伴随向量 $\mathbf a$ 解 $(\partial\mathbf g/\partial\mathbf x)^\top\mathbf a=\mathbf u$。

同一条原则支撑机器学习里的几项主要技术：穿过 ODE 求解器求导的伴随方法（:numref:`sec_mdl-adjoint-method`），把整个一层定义为不动点 $\mathbf z^\star=\mathbf f(\mathbf z^\star,\boldsymbol\theta)$ 并经由 :eqref:`eq_mdl-implicit-grad` 训练它的深度平衡模型 :cite:`Bai.Kolter.Koltun.2019`，以及穿过内层极小化的基于梯度的超参数调节。

让我们在一个非线性的 $2\times2$ 系统上检验 :eqref:`eq_mdl-implicit-grad`，$g_1=x_1^2+\theta x_2-2=0$ 与 $g_2=x_1x_2+\theta-1=0$，用二十步牛顿法求解，并把隐式梯度与求解器输出的中心差分核对。
```{.python .input #mdl-matrix-calculus-autodiff-differentiating-through-equations}
# Implicit gradient dx*/dtheta = -(dg/dx)^{-1} dg/dtheta on a 2x2 system,
# checked against a finite difference of the solver output
def g(x, th):                        # g(x, theta) = 0 defines x*(theta)
    return np.array([x[0]**2 + th * x[1] - 2, x[0] * x[1] + th - 1])

def dg_dx(x, th):                    # Jacobian in x, evaluated at (x, th)
    return np.array([[2 * x[0], th], [x[1], x[0]]])

def solve(th):                       # Newton iteration, from a fixed start
    x = np.array([1.0, 1.0])
    for _ in range(20):
        x = x - np.linalg.solve(dg_dx(x, th), g(x, th))
    return x

th, h = 0.3, 1e-6
xs = solve(th)
dg_dth = np.array([xs[1], 1.0])      # dg/dtheta at the solution
implicit = -np.linalg.solve(dg_dx(xs, th), dg_dth)
fd = (solve(th + h) - solve(th - h)) / (2 * h)
print('implicit-function gradient:', implicit.round(8))
print('finite-difference check   :', fd.round(8))
```

两个向量在有限差分的全部精度上相符，而二十次牛顿迭代没有一次出现在隐式公式里。因为导数只依赖于 $\mathbf g$ 与解 $\mathbf x^\star$，任何收敛到同一个根的求解器都产生同一个梯度。

像任何定理一样，隐函数定理有两条清楚的边界，两者在实践中都容易观察到。第一，$\partial\mathbf g/\partial\mathbf x$ 在解处必须可逆。在我们的标量例子 $x^2=\theta$ 里，在 $\theta=0$ 处我们有 $\partial g/\partial x=2x^\star=0$，因此公式除以零，这反映 $\sqrt\theta$ 在原点的竖直切线。第二，公式假设求解器确实已经收敛。要看出它没有收敛时出什么错，让我们从 $x=1$ 出发对 $x^2=4$ 跑牛顿法，并在 $k=1,2,3$ 步后提前停止，把在未收敛迭代 $\tilde x_k$ 处求值的隐式公式 $1/(2\tilde x_k)$，与 $k$ 步展开的求解器本身的导数（用关于 $\theta$ 的中心差分估计）比较。
```{.python .input #mdl-matrix-calculus-autodiff-implicit-differentiation-1}
def newton(theta, k, x=1.0):                        # k Newton steps on x^2 = theta
    for _ in range(k):
        x = x - (x * x - theta) / (2 * x)
    return x

theta, h = 4.0, 1e-6
for k in (1, 2, 3):
    x_k = newton(theta, k)
    unrolled = (newton(theta + h, k) - newton(theta - h, k)) / (2 * h)
    print(f'k={k}: x = {x_k:.5f}, formula {1 / (2 * x_k):.4f}, '
          f'unrolled {unrolled:.4f}, exact 0.25')
```

一步、两步、三步之后，牛顿法到达 $2.5$、$2.05$ 与 $2.00061$。对照真导数 $0.25$，隐式公式返回 $0.2000$、$0.2439$ 与 $0.2499$，而展开的导数给出 $0.5000$、$0.2900$ 与 $0.2509$。两者在收敛之前都不准确：隐式公式继承求解器的残差误差，而展开的导数对截断的迭代路径求导，在这里偏得更远。补救很直接：先让求解器收敛。

还有一个根本问题仍未解决。自动微分把乘积 $\mathbf J_K\cdots\mathbf J_1$ 算到浮点舍入的精度，但它不能改变这个乘积的值。穿过许多层，一长串雅可比矩阵的乘积仍然可以几何地收缩或爆炸（:numref:`sec_mdl-matrix-calculus`），而一个精确的 $10^{-20}$ 的梯度对训练并不比零更有用。控制梯度消失（vanishing gradient）与梯度爆炸（exploding gradient），需要仔细的初始化与架构选择，我们从 :numref:`sec_numerical_stability` 起讨论它们。

## 小结

程序的导数是它的初等步的雅可比矩阵的乘积，自动微分把这个乘积对一个种子向量求值，使每一步都是矩阵–向量积，而不是矩阵–矩阵积。前向模式在对偶数上跑程序，每次扫描计算一个雅可比–向量积（一个输入方向）；反向模式在前向传播期间记录一条带，再把它向后重放，每次扫描计算一个向量–雅可比积（一个输出方向）。雅可比矩阵的形状决定哪种模式更便宜。因为标量损失只有一个输出，一次反向扫描以大约三倍于求值损失的代价给出全部参数梯度。在 $n=200$ 个输入的 $(\sum_j x_j^2)^2$ 上，反向模式用了 $802$ 次运算，前向模式用了 $80{,}200$ 次。带的内存随计算长度 $T$ 线性增长，梯度检查点把峰值内存降到 $2\sqrt T$，代价是再一次前向传播。最后，把前向模式套在反向模式上，以一次梯度求值的一个小的常数倍计算海森–向量积（Hessian-vector product, HVP），而隐函数定理用收敛解处的一次线性求解，对求解器的输出求导。

## 练习

1. [code] **对偶步与复步。** 取 $\mathbf f(x,y)=(x+\sin y,\ y+x^2/2)$，在 $\mathbf x_0=(0.5,0.5)$ 处，以及它的雅可比矩阵的第二列 $\mathbf J\mathbf e_2=(\cos0.5,\ 1)$。中心差分 $(\mathbf f(\mathbf x_0+t\mathbf e_2)-\mathbf f(\mathbf x_0-t\mathbf e_2))/(2t)$ 有 $t^2$ 阶的截断误差，加上 $u/t$ 阶的舍入误差，其中 $u\approx10^{-16}$ 是 float64 的单位舍入。
    1. 预测最好的步长与最小误差，然后对 $t=10^{-1},10^{-2},\ldots,10^{-12}$ 检查预测（你应当在 $t=10^{-5}$ 附近找到大约 $2\times10^{-11}$）。与用 $\mathbf e_2$ 播种的一次 `Dual` 扫描比较。为什么对偶计算里不进入任何步长？
    1. 对第一列 $\mathbf J\mathbf e_1$ 重复 (a)，并解释为什么中心差分在那里对每一个 $t$ 都精确，直到舍入。（提示：$\mathbf f$ 关于 $x$ 是二次多项式。）
    1. 把 $\varepsilon$ 换成虚数单位 $i$，得到复步估计 $\operatorname{Im}\mathbf f(\mathbf x_0+it\mathbf e_2)/t$ :cite:`Squire.Trapp.1998`，对能解析延拓到复自变量的 $\mathbf f$ 有效，这个例子就是这样。把 $\mathbf f(\mathbf x_0+it\mathbf e_2)$ 展开到 $t$ 的三阶，并证明估计的误差是 $O(t^2)$。为什么这个估计不去减两个几乎相等的数？
    1. 用 NumPy 的复数算术对 $t=10^{-1},10^{-2},\ldots,10^{-20}$ 求值复步估计，并把它的误差与 (a) 的比较。$\varepsilon^2=0$ 与 $i^2=-1$ 之间的哪一点差别造成复步的 $O(t^2)$ 误差？

1. [code] **超参数梯度。** 每个特征一个惩罚 $\lambda_j>0$ 的岭回归（ridge regression）在训练数据 $(\mathbf X,\mathbf y)$ 上拟合

   $$\mathbf w^\star(\boldsymbol\lambda)=\operatorname*{argmin}_{\mathbf w}\ \|\mathbf X\mathbf w-\mathbf y\|^2+\sum_{j=1}^d\lambda_jw_j^2$$

   它在数据 $(\mathbf X_{\text{v}},\mathbf y_{\text{v}})$ 上的验证损失是 $V(\boldsymbol\lambda)=\|\mathbf X_{\text{v}}\mathbf w^\star(\boldsymbol\lambda)-\mathbf y_{\text{v}}\|^2$。
    1. 证明 $\mathbf w^\star$ 解 $\mathbf g(\mathbf w,\boldsymbol\lambda)=(\mathbf X^\top\mathbf X+\operatorname{diag}(\boldsymbol\lambda))\,\mathbf w-\mathbf X^\top\mathbf y=\mathbf 0$，并用 :eqref:`eq_mdl-implicit-grad` 推导 $\partial\mathbf w^\star/\partial\boldsymbol\lambda$。
    1. 证明 $\nabla_{\boldsymbol\lambda}V=-\mathbf a\odot\mathbf w^\star$，其中 $\mathbf a$ 解一个以矩阵 $\mathbf X^\top\mathbf X+\operatorname{diag}(\boldsymbol\lambda)$ 为系数的线性系统，并给出它的右端。对 $d$ 个惩罚，穿过 $\partial\mathbf w^\star/\partial\boldsymbol\lambda$ 的前向路线需要多少次线性求解，这条伴随路线需要多少次？
    1. 在 NumPy 里对随机数据实现 $V$ 与伴随梯度，$50$ 个训练例子、$50$ 个验证例子、$d=10$ 个特征。用 $V$ 的中心差分核对梯度。

    *改编自 Alan Edelman 与 Steven G. Johnson，[Matrix Calculus for Machine Learning and Beyond, problem set 2](https://ocw.mit.edu/courses/18-s096-matrix-calculus-for-machine-learning-and-beyond-january-iap-2023/mit18_s096iap23_pset2.pdf)，MIT 18.S096，IAP 2023，问题 1。*

1. [code] **海森–向量积。** ● :numref:`subsec_mdl-cost-asymmetry` 的函数 $f(\mathbf x)=\bigl(\sum_j x_j^2\bigr)^2$，在输入 `xs0`、$n=200$ 处求值，只由加法与乘法建成，因此 `Dual` 与 `Var` 都能求它的值。
    1. 推导 $\nabla f$ 与 $f$ 的海森矩阵 $\mathbf H$，并把 $\mathbf H\mathbf v$ 写成从不建立 $\mathbf H$ 的形式。
    1. 抽一个随机方向 $\mathbf v$，把每个输入 $x_j$ 包成 `Var(Dual(x_j, v_j))`，并跑 `backprop`。证明所得伴随的值部分构成 $\nabla f$，它们的 $\varepsilon$ 部分构成 $\mathbf H\mathbf v$，并与 (a) 以及把 :numref:`subsec_mdl-hvp` 的海森–向量积用到同一个 $f$ 上的结果比较。反向闭包的哪些运算在对偶算术里跑，为什么这使计算在 :eqref:`eq_mdl-hvp` 的意义上是前向套反向？
    1. 改为把带套进它自己。把每个输入包成 `Var(Var(x_j))` 并跑 `backprop`；伴随现在是 `Var` 对象。由它们形成 $\sum_j(\nabla f)_jv_j$，再对它跑 `backprop`，用反向套反向得到 $\mathbf H\mathbf v$。数每种方法创建的 `Var` 对象，例如在 `Var.__init__` 里放一个计数器，并把两个计数与一次普通梯度的计数比较。哪种方法记录反向传播，那在内存上花费什么？
   :exlabel:`ex_mdl-matrix-calculus-autodiff-hessian-vector-product`

1. [code] **带上的检查点。** ● 设 $x_k=x_{k-1}-0.01\,x_{k-1}^2$，$k=1,\ldots,T$，$T=400$，$x_0=1$，并把 $x_T$ 对 $x_0$ 求导。`Var` 没有减法，因此把每一步记成 `x + (-0.01) * x * x`。
    1. 用普通 `backprop` 把链记到带上，并数反向扫描开始时带所持有的节点。
    1. `backprop` 用 $1$ 给输出伴随播种。把它推广成接受任何种子。证明：从一个给 $x_i$ 的新叶子记录一段 $x_i\mapsto x_j$，并用种子 $\partial x_T/\partial x_j$ 从 $x_j$ 跑推广后的 `backprop`，在叶子的伴随里返回 $\partial x_T/\partial x_i$。
    1. 用每段 $s$ 步实现 :numref:`fig_mdl-cal-checkpointing` 的日程：一次用普通浮点数的前向传播，存储 $x_0,x_s,x_{2s},\ldots$，然后一次反向传播，从最后一段到第一段，一次重记一段，并应用 (b)。检查结果等于 (a) 的梯度。
    1. 对 $s\in\{1,5,10,20,100,400\}$，报告所存储的检查点数目、最大的带的步数，以及步 $x\mapsto x-0.01x^2$ 的求值次数，包括第一次前向传播。确认 :eqref:`eq_mdl-ad-checkpoint-memory` 的内存 $T/s+s$，即 $401,85,50,40,104,401$，以及它的极小值点 $s=\sqrt T=20$。对 $T=100$ 与 $T=1600$，在 $T$ 的因子 $s\le800$ 上重复这次扫描（一段 $1600$ 步超过 `backprop` 里 Python 的默认递归限制）。极小化的 $s$ 如何随 $T$ 缩放，最好的日程需要多少次步的求值？

1. [extended] **平衡层。** ●● 深度平衡层 :cite:`Bai.Kolter.Koltun.2019` 输出不动点

   $$\mathbf z^\star=\tanh(\mathbf W\mathbf z^\star+\mathbf c),$$

   其中 $\mathbf c$ 依赖于该层的输入。设损失为 $\ell=\tfrac12\|\mathbf z^\star-\mathbf y\|^2$，并把 $\mathbf D=\operatorname{diag}\bigl(1-(z^\star_1)^2,\ldots,1-(z^\star_d)^2\bigr)$ 写成 $\tanh$ 在不动点处的导数。
    1. 证明当 $\|\mathbf W\|_2<1$ 时，映射 $\mathbf z\mapsto\tanh(\mathbf W\mathbf z+\mathbf c)$ 是压缩映射（contraction），因此不动点存在且唯一，并且 $\mathbf I-\mathbf D\mathbf W$ 于是可逆。用 :eqref:`eq_mdl-implicit-grad` 推导 $\nabla_{\mathbf W}\ell$，并证明它等于 $(\mathbf D\mathbf a)(\mathbf z^\star)^\top$，其中伴随 $\mathbf a$ 解 $(\mathbf I-\mathbf D\mathbf W)^\top\mathbf a=\mathbf z^\star-\mathbf y$。
    1. 取 $d=20$，标准正态的 $\mathbf G\in\mathbb R^{d\times d}$，$\mathbf S=\mathbf G+\mathbf G^\top$，以及对 $\rho\in\{0.5,0.9,0.99\}$ 的 $\mathbf W=\rho\,\mathbf S/\|\mathbf S\|_2$，并独立地从 $\mathcal N(0,0.1^2)$ 抽取 $\mathbf c$ 与 $\mathbf y$ 的元素。在 NumPy 里用不动点迭代计算 $\mathbf z^\star$，并用一次线性求解计算 (a) 的梯度。用 $\ell$ 的中心差分核对其若干元素。
    1. 展开的微分从 $\mathbf z_0=\mathbf 0$ 跑 $K$ 次迭代，并穿过它们全部做反向传播。用手实现这次反向扫描，每次迭代一个 VJP。对 $K$ 作图：展开梯度相对于 (b) 的梯度的误差，以及前向误差 $\|\mathbf z_K-\mathbf z^\star\|$。把两种误差的衰减速率与 $\mathbf D\mathbf W$ 的谱半径（spectral radius）比较。两种误差的比值随 $K$ 增长如何表现，为什么？每种梯度的内存如何随 $K$ 缩放？
    1. 把线性求解换成从 $\mathbf a=\mathbf 0$ 出发的 $m$ 步迭代 $\mathbf a\leftarrow(\mathbf z^\star-\mathbf y)+(\mathbf D\mathbf W)^\top\mathbf a$，这是 :citet:`Geng.Zhang.Bai.ea.2021` 用作*幻影梯度*（phantom gradient）的截断 Neumann 级数。证明这个截断伴随给出的梯度，与从 $\mathbf z^\star$ 出发穿过 $m$ 次迭代的反向传播相同。对每个 $\rho$，把截断梯度与精确梯度之间的余弦对 $m$ 作图。$m=1$ 的梯度不需要线性求解，就是 :citet:`Fung.Heaton.Li.ea.2022` 的无雅可比反向传播。它仍然是 $\ell$ 的下降方向吗？

1. [code] **一次前向扫描里的二阶导数。** 添上 $\varepsilon$，使 $\varepsilon^3=0$（但 $\varepsilon^2\neq0$），并把 $a+b\varepsilon+c\varepsilon^2$ 写成三元组 $(a,b,c)$。
    1. 推导乘积 $(a,b,c)(a',b',c')=(aa',\ ab'+ba',\ ac'+bb'+ca')$，并证明对解析的 $\varphi$，$\varphi(a+b\varepsilon+c\varepsilon^2)=\varphi(a)+\varphi'(a)\,b\,\varepsilon+\bigl(\varphi'(a)\,c+\tfrac12\varphi''(a)\,b^2\bigr)\varepsilon^2$。
    1. 用 `__add__`、`__mul__`、`sin` 与 `exp` 实现 `Dual2`，并在 $(1.3,1,0)$ 上求值 $f(x)=\sin(x^2)+e^x$。证明结果是 $(f(1.3),\ f'(1.3),\ \tfrac12f''(1.3))$，并用手推公式 $f''(x)=2\cos x^2-4x^2\sin x^2+e^x$ 核对 $f''(1.3)\approx-3.2806$。
    1. 对 $\ell:\mathbb R^n\to\mathbb R$，输入用方向 $\mathbf v$ 播种，$\varepsilon^2$ 部分返回什么？（答案：$\tfrac12\mathbf v^\top\mathbf H\mathbf v$，一个数。）用极化（polarization），多少次这样的扫描给出向量 $\mathbf H\mathbf v$，对照一次前向套反向的扫描？
    1. 把 $\varepsilon$ 写成满足 $\varepsilon^3=\mathbf 0$ 的 $3\times3$ 矩阵，并用矩阵乘法验证 (a) 的乘积。

[讨论](https://d2l.discourse.group/t/36827)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §34.5]{.kicker}

自动微分<br>**对偶数与前向模式 · 反向模式与带 · 参数梯度 · 检查点 · 海森–向量积 · 隐式微分**
:::
:::

::: {.slide title="十二天对 30 毫秒：10⁸ 个参数的差距（12 Days vs. 30 Milliseconds: The 10⁸-Parameter Gap）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **有限差分（$10^8$ 次扫描）：** 按每次 10 ms 把 $10^8$ 个参数一个一个拨动，每一步大约 11.6 天。
- **反向模式自动微分（1 次扫描）：** 在大约 3 次前向传播的时间（约 30 ms）里返回全部 $10^8$ 个精确偏导数。
- **$\mathbf{J} = \mathbf{J}_K \cdots \mathbf{J}_1$ 的列与行：** 前向模式每次扫描传播 1 个输入列；反向模式传播 1 个输出行。
:::

::: {.col .fig .big}
@fig:ch34-calc-perturbation-vs-ad
:::
:::
:::

::: {.slide title="对偶数：用代数截断泰勒级数（Dual Numbers: Truncating Taylor Series Algebraically）"}
[前向模式的代数]{.kicker}

::: {.cols .vc}
::: {.col}
- **对偶算术（$a + b\varepsilon$，$\varepsilon^2 = 0$）：** $(a + b\varepsilon)(c + d\varepsilon) = ac + (ad + bc)\varepsilon$ 自动编码乘积法则。
- **在 $x = 3$ 处的精确幂：** $(3 + \varepsilon)^2 = 9 + 6\varepsilon$，$(3 + \varepsilon)^3 = 27 + 27\varepsilon$，步长误差为零。
- **$2 \times 2$ 矩阵同构：** $a + b\varepsilon \leftrightarrow \left(\begin{smallmatrix}a & b \\ 0 & a\end{smallmatrix}\right)$。
:::

::: {.col .fig .big}
@fig:ch34-calc-dual-number-algebra
:::
:::
:::

::: {.slide title="证明对偶求值返回精确导数（Proving Dual Evaluation Returns Exact Derivatives）"}
[结构归纳]{.kicker}

::: {.cols .vc}
::: {.col}
- **重载的原语：** 定义 $\varphi(a + b\varepsilon) = \varphi(a) + \varphi'(a)b\varepsilon$，保证对任何复合程序有 $f(x + 1\varepsilon) = f(x) + f'(x)\varepsilon$。
- **结构归纳的证明：** 基例（$c + 0\varepsilon$、$x + 1\varepsilon$）与归纳步（$+$、$\times$、$\varphi \circ g$）保持所执行路径的精确导数，穿过循环与分支。
:::

::: {.col .fig .big}
@fig:ch34-calc-dual-induction
:::
:::
:::

::: {.slide title="用运算符重载实现对偶数（Implementing Dual Numbers via Operator Overloading）"}
[前向模式引擎]{.kicker}

在 Python 里，一个短的 `Dual(a, b)` 类重载 `+`、`*`、`sin`、`exp` 与 `log`，把值 `a` 与切量 `b`（$\dot{v}$）并排传播。在 `Dual(1.3, 1.0)` 上求值 $f(x) = \sin(x^2) + e^x$，一次调用返回 $f(1.3)$ 与 $f'(1.3) = 2x\cos(x^2) + e^x$：

@!matrix-calculus-autodiff-dual-eval

::: {.d2l-note}
函数值 $4.6622$ 与导数 $3.360101$ 都与解析公式在每一个印出的数位上相符，没有步长要调。
:::
:::

::: {.slide title="对数和指数上的前向模式：每个输入一次扫描（Forward Mode on Log-Sum-Exp: One Pass per Input）"}
[O(n) 瓶颈]{.kicker}

::: {.cols .vc}
::: {.col}
- **每次运行一个偏导数：** 用 `Dual(x_j, 1.0)` 给输入 $j$ 播种，只抽出 $\partial\ell/\partial x_j = p_j$，对 $n$ 个输入需要 $n$ 次扫描。

@!mdl-matrix-calculus-autodiff-a-forward-mode-engine-1
:::

::: {.col .fig}
@fig:ch34-calc-fwd-lse-passes
:::
:::
:::

::: {.slide title="雅可比–向量积（JVP）与向量切量（Jacobian-Vector Products (JVPs) and Vector Tangents）"}
[列与算术]{.kicker}

::: {.cols .vc}
::: {.col}
- **方向 JVP：** 用 $\mathbf{x} + \mathbf{v}\varepsilon$ 给输入播种，一次扫描求值 $\mathbf{f}(\mathbf{x}) + (\mathbf{J}\mathbf{v})\varepsilon$。
- **向量切量的幻觉：** 传入长度为 $n$ 的数组切量 $\mathbf{I}_n$，在一次 Python 调用里跑完，但在每一个原语运算上做同样的 $O(n)$ 向量算术。

@!mdl-matrix-calculus-autodiff-vector-tangents-and-jacobian-columns-1
:::

::: {.col .fig}
@fig:ch34-calc-jvp-vector-tangent
:::
:::
:::

::: {.slide title="两种结合次序：JVP（右）对 VJP（左）（Two Association Orders: JVP (Right) vs. VJP (Left)）"}
[复杂度规则]{.kicker}

::: {.cols .vc}
::: {.col}
- **从不物化中间雅可比矩阵：** 自动微分引擎把种子向量一步一步乘过 $\mathbf{J} = \mathbf{J}_K \mathbf{J}_{K-1} \cdots \mathbf{J}_1$，或者向前（$\mathbf{J}\mathbf{v} = \mathbf{J}_K(\cdots(\mathbf{J}_1\mathbf{v}))$），或者向后：
  $$\mathbf{u}^\top\mathbf{J} = \bigl((\mathbf{u}^\top\mathbf{J}_K)\mathbf{J}_{K-1}\cdots\bigr)\mathbf{J}_1$$
- **去配 $\mathbf{J} \in \mathbb{R}^{m \times n}$ 较短的那一维：**
  - **前向模式：** 每个输入方向 $1$ 次扫描（完整 $\mathbf{J}$ 要 $n$ 次；当 $n \ll m$ 时理想）。
  - **反向模式：** 每个输出方向 $1$ 次扫描（完整 $\mathbf{J}$ 要 $m$ 次；对标量损失 $m = 1$，**一次扫描**给出整个梯度）。
:::

::: {.col .fig}
![](../img/mdl-cal-jacobian-shapes.svg){width=100%}
:::
:::
:::

::: {.slide title="为什么反向模式需要一条带（Wengert 表）（Why Reverse Mode Needs a Tape (Wengert List)）"}
[执行的不对称]{.kicker}

::: {.cols .vc}
::: {.col}
- **切量（$\dot{v}$）与伴随（$\bar{v}$）：**
  - 切量 $\dot{v} = \frac{\mathrm{d}v}{\mathrm{d}x}$ 只依赖于 $v$ **之前**的运算，与值一起向前流，不存储历史。
  - 伴随 $\bar{v} = \frac{\mathrm{d}\ell}{\mathrm{d}v}$ 依赖于 $v$ **之后**的每一个消耗者（$\bar{v} = \sum_c \bar{c}\frac{\partial c}{\partial v}$），逆着执行向后流。
- **两阶段执行（Wengert，1964；Linnainmaa，1970）：** 反向模式必须先向前跑程序，把每一次运算和中间值记到一条**带**上，然后从 $\bar{\ell} = 1$ 按逆拓扑序重放这条带。
:::

::: {.col .fig}
![](../img/mdl-cal-fwd-vs-rev.svg){width=100%}
:::
:::
:::

::: {.slide title="一个 40 行反向模式带引擎的解剖（Anatomy of a 40-Line Reverse-Mode Tape Engine）"}
[反向模式引擎]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 有向无环图节点（`Var`）：** 保存 `.value`、`.grad`（初始化为 `0.0`）、`._parents` 与 `._backward(g)`。
- **2. 局部 VJP 闭包：** 加法把 `g` 加到两个父节点上；乘法把 `g` 乘以*另一个*父节点的前向 `.value`。
- **3. 后序拓扑排序：** 从 `node.grad = 1.0` 重放 `reversed(order)`，保证在 `v._backward(v.grad)` 运行之前，每一个子伴随都已累积。
:::

::: {.col .fig .big}
@fig:ch34-calc-var-tape-anatomy
:::
:::
:::

::: {.slide title="手算追踪一条菱形带：为什么 += 是必须的（Hand-Tracing a Diamond Tape: Why += Is Mandatory）"}
[多消耗者节点]{.kicker}

::: {.cols .vc}
::: {.col}
- **$y = (uv + u)^2$ 在 $(2, -3)$ 处的前向带：** 记录 $t = uv = -6$、$r = t + u = -4$，以及 $y = r \cdot r = 16$。
- **从 $\bar{y} = 1$ 的反向扫描：**
  - 节点 $r$ 喂给 $y = r \cdot r$ 的**两个**因子，因此 $\bar{r} = \bar{y}r + \bar{y}r = -4 + (-4) = -8$，并且 $\bar{t} = \bar{r}(1) = -8$。
  - 输入 $u$ 同时喂给 $r = t+u$ 与 $t = uv$，因此 $\bar{u} = \bar{r}(1) + \bar{t}(v) = -8 + (-8)(-3) = 16$，而 $\bar{v} = \bar{t}(u) = -16$。
- **为什么 `+=` 必不可少：** 在扇出节点 $r$ 与 $u$ 上用 `=` 覆盖，会丢掉并行路径。
:::

::: {.col .fig}
![](../img/mdl-cal-tape-dag.svg){width=100%}
:::
:::
:::

::: {.slide title="玩具带对照生产框架的自动微分（Toy Tape vs. Production Framework Autograd）"}
[代码验证]{.kicker}

我们的 40 行 `Var` 带，以及把 `Var` 扩展到张量 VJP 的生产框架自动微分，都返回 $\partial y/\partial u = 16$ 与 $\partial y/\partial v = -16$：

@!mdl-matrix-calculus-autodiff-the-tape-1

@!matrix-calculus-autodiff-tape-check
:::

::: {.slide title="为什么参数梯度大约花费 3 次前向传播（Why Parameter Gradients Cost ~3 Forward Passes）"}
[算术预算]{.kicker}

::: {.cols .vc}
::: {.col}
- **每一层三次矩阵乘积（$\mathbf{h}_k = \mathbf{W}_k\mathbf{h}_{k-1}$）：**
  1. 前向传播：$\mathbf{h}_k = \mathbf{W}_k\mathbf{h}_{k-1}$（$d_k d_{k-1}$ 次乘法，保存 $\mathbf{h}_{k-1}$）。
  2. 权重梯度：$\nabla_{\mathbf{W}_k}\ell = \bar{\mathbf{h}}_k\mathbf{h}_{k-1}^\top$（$d_k d_{k-1}$ 次乘法）。
  3. 伴随下推：$\bar{\mathbf{h}}_{k-1} = \mathbf{W}_k^\top\bar{\mathbf{h}}_k$（$d_k d_{k-1}$ 次乘法）。
- **总代价：** 一次前向传播的 $3\times$（在 Baur–Strassen 的 $3\text{--}5\times$ 界之内）。
:::

::: {.col .fig .big}
@fig:ch34-calc-three-forward-budget
:::
:::
:::

::: {.slide title="度量运算次数的差距：80200 对 802（Measuring the Operation Count Gap: 80,200 vs. 802）"}
[经验基准]{.kicker}

::: {.cols .vc}
::: {.col}
- **基准 $f(\mathbf{x}) = (\sum_{j=1}^{200} x_j^2)^2$（$2n+1 = 401$ 次运算）：** 前向模式花费 $200 \times 401 = 80{,}200$ 次运算；反向模式花费 $2 \times 401 = 802$ 次运算（$100\times$ 加速）。

@!mdl-matrix-calculus-autodiff-the-cost-asymmetry-measured
:::

::: {.col .fig}
@fig:ch34-calc-ops-count-gap
:::
:::
:::

::: {.slide title="内存瓶颈与激活检查点（The Memory Bottleneck and Activation Checkpointing）"}
[内存与计算的折中]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么反向模式受内存约束：** 一次 $T$ 步的计算把全部 $T$ 个中间激活存在带上，直到反向扫描消耗它们。
- **每第 $s$ 步做检查点（Chen 等，2016）：** 前向传播期间只保存 $T/s$ 个检查点；反向扫描期间，从它的检查点把每一段长度为 $s$ 的段重算到一条大小为 $s$ 的局部带上。
- **最优段长 $s^\star = \sqrt{T}$：** 峰值内存是
  $$M(s) = \frac{T}{s} + s \ge 2\sqrt{T}$$
  在 $T = 400$（$s^\star = 20$）处，峰值内存下降 $10\times$（$401 \to 40$），只要**再一次前向传播**。
:::

::: {.col .fig}
![](../img/mdl-cal-checkpointing.svg){width=100%}
:::
:::
:::

::: {.slide title="可复合的原语：框架里的 JVP 与 VJP（Composable Primitives: JVP and VJP in Frameworks）" only="pytorch,tensorflow,jax"}
[框架 API]{.kicker}

现代框架把两个线性算子，前向模式的 `jvp`（$\mathbf{J}\mathbf{v}$）与反向模式的 `vjp`（$\mathbf{u}^\top\mathbf{J}$），暴露为可复合的高阶变换。在 $(0.5, 0.5)^\top$ 处、$\mathbf{v} = \mathbf{u} = (1, 2)^\top$ 的 $\mathbf{f}(x, y) = (x + \sin y,\ y + x^2/2)^\top$ 上：

@!mdl-matrix-calculus-autodiff-jacobian-vector-and-vector-jacobian-products

::: {.d2l-note}
$\mathbf{J}\mathbf{v} = (2.7552, 2.5)^\top$ 与 $\mathbf{u}^\top\mathbf{J} = (2.0, 2.8776)$ 都只需要一次扫描，从不分配一个 $m \times n$ 矩阵。只在 $\min(m, n)$ 很小，或需要 $\det \mathbf{J}$ 时（例如归一化流），才物化稠密雅可比矩阵 $\mathbf{J}$。
:::
:::

::: {.slide title="可复合的原语：框架里的 JVP 与 VJP（Composable Primitives: JVP and VJP in Frameworks）" only="mxnet"}
[框架 API]{.kicker}

前向模式给出 $\mathbf{J}\mathbf{v}$，反向模式给出 $\mathbf{u}^\top\mathbf{J}$。在 $(0.5, 0.5)^\top$ 处、$\mathbf{v} = \mathbf{u} = (1, 2)^\top$ 的 $\mathbf{f}(x, y) = (x + \sin y,\ y + x^2/2)^\top$ 上：

@!mdl-matrix-calculus-autodiff-jacobian-vector-and-vector-jacobian-products

::: {.d2l-note}
MXNet 的 autograd 只支持反向模式。这一栏由两次 VJP 搭出 $\mathbf{J}$，每个一行，再把它乘以 $\mathbf{v}$；在一个 $2\times2$ 的映射上，这并不比两次 JVP 更贵。只在 $\min(m, n)$ 很小，或需要 $\det \mathbf{J}$ 时（例如归一化流），才物化稠密雅可比矩阵 $\mathbf{J}$。
:::
:::

::: {.slide title="不形成 H 的海森–向量积（Hessian-Vector Products (HVPs) Without Forming H）"}
[二阶自动微分]{.kicker}

::: {.cols .vc}
::: {.col}
- **避开 4 TB 的海森矩阵（$n = 10^6$）：** 二阶方法只需要 $\mathbf{H}\mathbf{v} = \mathbf{J}_{\nabla\ell}(\mathbf{x})\mathbf{v} = \left.\frac{d}{dt}\nabla\ell(\mathbf{x} + t\mathbf{v})\right|_{t=0}$。
- **Pearlmutter 的前向套反向技巧：** 把一次前向模式 JVP（用切量 $\mathbf{v}$ 播种）穿过反向模式的梯度，在 $O(n)$ 的时间与内存里计算 $\mathbf{H}\mathbf{v}$，而不记录第二条带。
:::

::: {.col .fig .big}
@fig:ch34-calc-pearlmutter-hvp
:::
:::
:::

::: {.slide title="在对数和指数上验证前向套反向的海森–向量积（Verifying Forward-Over-Reverse HVP on Log-Sum-Exp）" only="pytorch,tensorflow,jax"}
[闭式核对]{.kicker}

对对数和指数 $\ell(\mathbf{x}) = \log\sum_j e^{x_j}$，梯度是 $\mathbf{p} = \operatorname{softmax}(\mathbf{x})$，海森矩阵是 $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$，因此 $\mathbf{H}\mathbf{v} = \mathbf{p} \odot \mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$，用 $3n$ 次标量乘法：

@!mdl-matrix-calculus-autodiff-hessian-vector-products-one-order-up

::: {.d2l-note}
在 $\mathbf{x} = (1, -0.5, 2)^\top$ 与 $\mathbf{v} = (1, 0.5, -1)^\top$ 处，前向套反向返回 $(0.3571, 0.0514, -0.4085)^\top$，与 $\mathbf{p}\odot\mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ 在每一个数位上相符，而不建立 $3 \times 3$ 矩阵。
:::
:::

::: {.slide title="在对数和指数上验证海森–向量积（Verifying the HVP on Log-Sum-Exp）" only="mxnet"}
[闭式核对]{.kicker}

对对数和指数 $\ell(\mathbf{x}) = \log\sum_j e^{x_j}$，梯度是 $\mathbf{p} = \operatorname{softmax}(\mathbf{x})$，海森矩阵是 $\mathbf{H} = \operatorname{diag}(\mathbf{p}) - \mathbf{p}\mathbf{p}^\top$，因此 $\mathbf{H}\mathbf{v} = \mathbf{p} \odot \mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$，用 $3n$ 次标量乘法：

@!mdl-matrix-calculus-autodiff-hessian-vector-products-one-order-up

::: {.d2l-note}
MXNet 没有前向模式，它的二阶 autograd 也不覆盖 `exp`。因此这一栏把 $\mathbf{H}\mathbf{v}$ 求值为反向模式梯度的中心差分，步长 $h=10^{-4}$，用 float64：在 $\mathbf{x} = (1, -0.5, 2)^\top$ 与 $\mathbf{v} = (1, 0.5, -1)^\top$ 处它返回 $(0.3571, 0.0514, -0.4085)^\top$，与 $\mathbf{p}\odot\mathbf{v} - \mathbf{p}(\mathbf{p}^\top\mathbf{v})$ 相符，而不建立 $3 \times 3$ 矩阵。
:::
:::

::: {.slide title="穿过迭代求解器的隐式微分（Implicit Differentiation Through Iterative Solvers）"}
[隐函数定理]{.kicker}

::: {.cols .vc}
::: {.col}
- **平衡层（$\mathbf{g}(\mathbf{x}^\star, \boldsymbol{\theta}) = \mathbf{0}$）：** 在根处求导给出 $\frac{\partial\mathbf{x}^\star}{\partial\boldsymbol{\theta}} = -\bigl(\frac{\partial\mathbf{g}}{\partial\mathbf{x}}\bigr)^{-1}\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$，内存 $O(1)$（没有展开的求解器带）。
- **一次伴随线性求解：** 对 $\mathbf{a} \in \mathbb{R}^d$ 解一次 $\bigl(\frac{\partial\mathbf{g}}{\partial\mathbf{x}}\bigr)^\top\mathbf{a} = \mathbf{u}$，然后形成 $\mathbf{u}^\top\frac{\partial\mathbf{x}^\star}{\partial\boldsymbol{\theta}} = -\mathbf{a}^\top\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$。
:::

::: {.col .fig .big}
@fig:ch34-calc-implicit-diff-solve
:::
:::
:::

::: {.slide title="隐式梯度对照展开 20 步牛顿法（Implicit Gradient vs. Unrolling 20 Newton Steps）"}
[与求解器无关的梯度]{.kicker}

在非线性 $2 \times 2$ 系统 $g_1(x, \theta) = x_1^2 + \theta x_2 - 2 = 0$、$g_2(x, \theta) = x_1 x_2 + \theta - 1 = 0$ 上，于 $\theta = 0.3$，在收敛的根 $\mathbf{x}^\star$ 处一次求解 $-\bigl(\frac{\partial \mathbf{g}}{\partial \mathbf{x}}\bigr)^{-1}\frac{\partial \mathbf{g}}{\partial \theta}$，与 20 步牛顿求解器的中心差分相符到 8 位：

@!mdl-matrix-calculus-autodiff-differentiating-through-equations

::: {.d2l-note}
内存代价关于求解器步数 $K$ 是 $O(1)$，任何到达 $\mathbf{x}^\star$ 的求解器（牛顿法、Anderson 加速、不动点迭代）都给出完全相同的隐式梯度。
:::
:::

::: {.slide title="隐式微分的两种失败模式（Two Failure Modes of Implicit Differentiation）"}
[边界条件]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 奇异的雅可比矩阵（$\partial g/\partial x = 0$）：** 在 $x^2 - \theta = 0$ 的 $\theta = 0$ 处，$1/(2x^\star)$ 除以零。
- **2. 未收敛的求解器（$\tilde{x}_k \not\to x^\star$）：** 在 $\theta = 4$ 的 $k = 1$ 处，隐式（$0.20$）与展开（$0.50$）都错过 $0.25$，直到 $k \ge 3$。

@!mdl-matrix-calculus-autodiff-implicit-differentiation-1
:::

::: {.col .fig}
@fig:ch34-calc-implicit-failures
:::
:::
:::

::: {.slide title="自动微分修不好的事：病态的乘积（What Autodiff Cannot Fix: Ill-Conditioned Products）"}
[架构上的展望]{.kicker}

::: {.cols .vc}
::: {.col}
- **对一个正在消失的数的精确求值：** 若 50 层各自把激活缩小 $0.5\times$，反向模式自动微分迅速而准确地算出 $0.5^{50} \approx 8.9 \times 10^{-16}$，训练却停滞。
- **架构上的补救：** 把 $\mathbf{J}_K \cdots \mathbf{J}_1$ 的奇异值保持在 $1$ 附近，需要 Xavier/He 初始化、层归一化/批量归一化，以及残差跳跃连接。
:::

::: {.col .fig .big}
@fig:ch34-calc-autodiff-vs-conditioning
:::
:::
:::

::: {.slide title="概念检查：自动微分（Concept Check: Automatic Differentiation）"}
[复习与练习]{.kicker}

检验你对前向与反向模式、检查点以及隐式微分的掌握：

1. **选择更便宜的模式：** 设编码器 $\mathbf{f} : \mathbb{R}^{3} \to \mathbb{R}^{1000}$ 把 3 个相机位姿参数映到一列 1000 个像素的渲染，我们需要它完整的 $1000 \times 3$ 雅可比矩阵 $\mathbf{J}$。前向模式需要多少次扫描，反向模式需要多少次？
2. **激活检查点（activation checkpointing）的预算：** 一个深层循环网络展开 $T = 10{,}000$ 个时间步。普通反向模式必须存储多少个中间状态，最优的单层检查点所达到的最小峰值内存 $2\sqrt{T}$ 是多少？
3. **伴随隐式求解：** 在有 $d = 5000$ 个正则化惩罚 $\lambda_j$ 的岭回归 $\mathbf{w}^\star(\boldsymbol{\lambda})$ 里，直接计算 $\partial\mathbf{w}^\star/\partial\boldsymbol{\lambda}$ 需要 $5000$ 次线性求解。VJP 伴随路线要计算标量验证损失 $V(\mathbf{w}^\star(\boldsymbol{\lambda}))$ 关于全部 $5000$ 个惩罚的梯度，需要多少次线性求解？
:::

::: {.slide title="概念检查：自动微分（续）（Concept Check: Automatic Differentiation (cont.)）"}
[复习与练习]{.kicker}

::: {.d2l-note}
**答案：**

1. 这里 $n = 3 \ll m = 1000$：**前向模式只需要 $3$ 次 JVP 扫描**（每个输入列 $\mathbf{e}_1, \mathbf{e}_2, \mathbf{e}_3$ 一次，带的内存为零），而反向模式需要 $1000$ 次 VJP 扫描。
2. 普通反向模式存储全部 $10{,}000$ 个状态；每 $s^\star = \sqrt{10{,}000} = 100$ 步做一次检查点，内存里至多保存 $T/s + s = 100 + 100 = 200$ 个状态（再一次前向传播换来 **$50\times$ 的内存削减**）。
3. **只要 $1$ 次线性求解：** 对伴随向量 $\mathbf{a} \in \mathbb{R}^{5000}$ 解一次 $(\partial\mathbf{g}/\partial\mathbf{w})^\top \mathbf{a} = \nabla_{\mathbf{w}} V$，就经由 $-\mathbf{a}^\top(\partial\mathbf{g}/\partial\boldsymbol{\lambda})$ 给出全部 $5000$ 个超参数导数。
:::
:::

::: {.slide title="小结：自动微分的模式与代价（Summary: Automatic Differentiation Modes & Costs）"}
[要点]{.kicker}

| 方法 / 技术 | 数学机制 | 复杂度与内存画像 |
| :--- | :--- | :--- |
| **前向模式（JVP）** | 对偶数 $f(\mathbf{x}+\mathbf{v}\varepsilon) = f(\mathbf{x}) + (\mathbf{J}\mathbf{v})\varepsilon$（$\varepsilon^2=0$） | 每个输入种子 $1$ 次扫描（$\mathbb{R}^n \to \mathbb{R}^m$ 要 $n$ 次）；额外内存 $O(1)$ |
| **反向模式（VJP）** | 前向带加反向扫描 $\bar{n} = \sum_c \bar{c}\frac{\partial c}{\partial n}$ | 每个输出种子 $1$ 次扫描（标量损失 $1$ 次，约 $\sim 3\times$ 前向 FLOP）；带内存 $O(T)$ |
| **层的权重梯度** | $\nabla_{\mathbf{W}_k}\ell = \bar{\mathbf{h}}_k \mathbf{h}_{k-1}^\top$，$\bar{\mathbf{h}}_{k-1} = \mathbf{W}_k^\top \bar{\mathbf{h}}_k$ | $2 d_k d_{k-1}$ 次反向乘法，对 $1 d_k d_{k-1}$ 次前向乘法 |
| **梯度检查点** | 保存每第 $s$ 步；重算长度为 $s$ 的段 | 把带内存从 $T$ 降到 $T/s + s = 2\sqrt{T}$（在 $s = \sqrt{T}$），再加 1 次前向传播 |
| **前向套反向的海森–向量积** | $\mathbf{H}\mathbf{v} = \mathbf{J}_{\nabla\ell}\mathbf{v} = \frac{d}{dt}\nabla\ell(\mathbf{x}+t\mathbf{v})\big|_{t=0}$ | 精确的海森–向量积，用 $O(1)$ 次扫描，没有 $O(n^2)$ 的海森存储 |
| **隐式微分** | $\mathbf{g}(\mathbf{x}^\star, \boldsymbol{\theta})=\mathbf{0}$ $\Rightarrow$ $(\frac{\partial\mathbf{g}}{\partial\mathbf{x}})^\top\mathbf{a} = \mathbf{u}$，$\nabla_{\boldsymbol{\theta}}\ell = -\mathbf{a}^\top\frac{\partial\mathbf{g}}{\partial\boldsymbol{\theta}}$ | 用 $1$ 次线性求解与 $O(1)$ 内存对收敛的根求导 |
:::
