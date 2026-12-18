# 一元微积分（Single Variable Calculus）
:label:`sec_mdl-single_variable_calculus`

基础（Basics）部分里的每一个模型（model），都是用梯度下降（gradient descent）训练出来的。每一步，优化器（optimizer）都在当前权重（weight）处计算损失（loss）及其斜率（slope），把权重往下坡轻轻推一点，再重复。因为它从不查看别处的损失，每一步都依赖一个局部的预测：假定当前这一点的斜率，描述的是稍远一点处的损失。这个预测有多准，它又能安全地支撑多大的一步？

单独一个权重，已经能看出答案长什么样。考虑一个训练样本（training example）、一个标量（scalar）权重 $w$，以及逻辑损失（logistic loss） $\ell(w)=\log(1+e^{-w})$。在 $w=0$ 处，损失是 $0.693147$，斜率是 $-\tfrac12$。若把权重移到 $w=0.1$，过 $w=0$、斜率为此值的直线所预测的损失是 $0.693147-0.05=0.643147$。实际损失是 $0.644397$，因此线性预测只偏了 $0.00125$。值得注意的是，这个小缺口结构很简单：就所显示的这些位数而言，它等于 $\tfrac12\cdot\tfrac14\cdot0.1^2$，其中因子 $\tfrac14$ 度量 $\ell$ 的图像在 $w=0$ 处弯得有多急。斜率做出预测，弯曲则告诉我们，步子一大，这个预测偏离开去有多快。等微分（differentiation）的法则在手，我们很快就会把这两个常数都推导出来。

本节从一阶导数（derivative）建立局部的直线模型，再用二阶导数（second derivative）把它扩展成一条同样抓住这份弯曲的抛物线（parabola）。三则结果锚定这一展开：中值定理（mean value theorem）把点上的斜率与区间上的变化联系起来；拉格朗日余项（Lagrange remainder）给直线和抛物线两者的误差定界；下降引理（descent lemma）把曲率（curvature）上的一个界，变成梯度下降有保证的安全步长（step size）。我们还会遇到牛顿法（Newton's method），以及 $\mathrm{ReLU}$ 的拐角（corner）：那里不存在切线（tangent），反向传播（backpropagation）却仍必须返回一个数。这里我们在一个变量（variable）上研究所有这些想法；它们的多元（multivariable）优化理论属于 :numref:`chap_mdl-optimization`。

此前，:numref:`sec_calculus` 引入了导数，列出了微分法则，并把自动微分（automatic differentiation）用作实用工具。这里我们简要复习这些法则，并把重点放在证明、几何直观和误差界（error bound）上。若你已经熟悉这些微分法则，可以直接跳到 :numref:`sec_mdl-mvt`。一个变量是自然的起点，因为每一个多元损失都包含着它：把 $\ell(w_1,\ldots,w_n)$ 除 $w_i$ 以外的全部权重固定，就得到一条一维切片（slice），而一元微积分研究的正是这样的切片。

贯穿本节的例子是*软加函数*（softplus） $s(x)=\log(1+e^{x})$。它是本章各处使用的对数和指数（log-sum-exp）函数的一元切片 $\log(e^0+e^x)$，而上面的逻辑损失不过是 $\ell(w)=s(-w)$。

```{.python .input #single-variable-calculus-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #single-variable-calculus-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #single-variable-calculus-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #single-variable-calculus-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 导数（The Derivative）

### 差商（The Difference Quotient）

把光滑（smooth）函数 $f$ 在一点 $x$ 附近的图像充分放大，曲线就与一条直线无从分辨（:numref:`fig_mdl-zoom-sequence`）。这条直线的斜率，就是导数。

![曲线 $\sin(x^x)$ 在 $x_0=2$ 附近，依次画在半宽（half-width）为 $0.6$、$0.06$ 和 $0.006$ 的窗口里。窗口缩小时，曲线（实线）与它的切线（虚线）变得无从分辨。](../img/mdl-cal-zoom-sequence.svg)
:label:`fig_mdl-zoom-sequence`

为了从代数上抓住这个斜率，我们跟随 :numref:`sec_calculus`，从过 $(x, f(x))$ 与 $(x+\epsilon, f(x+\epsilon))$ 的*割线*（secant）出发。它的斜率是*差商*（difference quotient） $\bigl(f(x+\epsilon)-f(x)\bigr)/\epsilon$。当 $\epsilon$ 向零收缩时，割线转向切线（:numref:`fig_mdl-secant-to-tangent`）。

![差商是过 $(x, f(x))$ 与 $(x+\epsilon, f(x+\epsilon))$ 的割线的斜率。当 $\epsilon \to 0$ 时，这个斜率趋于切线斜率 $f'(x)$。](../img/mdl-cal-secant-to-tangent.svg)
:label:`fig_mdl-secant-to-tangent`

$\epsilon$ 必须小到什么程度，割线斜率才是切线斜率可靠的替身？不幸的是，并没有一个普适的阈值：它完全取决于函数。考虑多项式（polynomial） $f(x) = x^2 + 1701(x-4)^3$，它在 $x=4$ 处的真实斜率是 $8$，并观察割线斜率随着 $\epsilon$ 缩小而安顿下来有多么缓慢。

```{.python .input #single-variable-calculus-differential-calculus-4}
def f(x):
    return x**2 + 1701*(x-4)**3

# Slope of the secant through x=4, for shrinking epsilon
for epsilon in [0.1, 0.001, 0.0001, 0.00001]:
    print(f'epsilon = {epsilon:.5f} -> {(f(4+epsilon) - f(4)) / epsilon:.5f}')
```

在 $\epsilon=0.1$ 处，割线斜率是 $25.11$，是真实极限（limit）的三倍还多；印出来的数值要到 $\epsilon$ 达到 $0.001$ 才在 $8$ 附近安顿下来。把 $f(4+\epsilon)-f(4)=8\epsilon+\epsilon^2+1701\epsilon^3$ 展开，原因就清楚了：差商等于 $8+\epsilon+1701\epsilon^2$，因此三次项在 $\epsilon=0.1$ 时加上 $17$，在 $\epsilon=10^{-5}$ 时却只加上 $1.7\times10^{-7}$。很大的系数推迟了趋近极限的过程，却并不改变极限本身。自动微分把这个问题整个绕开：它从不挑选一个 $\epsilon$，而是直接应用微分法则（:numref:`sec_mdl-matrix-calculus-autodiff`）。

### 导数与线性近似（The Derivative and the Linear Approximation）

$f$ 在 $x$ 处的**导数**，是割线斜率的极限，

$$
f'(x) = \frac{df}{dx}(x) = \lim_{\epsilon \rightarrow 0}\frac{f(x+\epsilon) - f(x)}{\epsilon},
$$
:eqlabel:`eq_mdl-der_def`

只要这个极限存在；此时我们说 $f$ 在 $x$ 处*可微*（differentiable）。对上面的三次多项式，$f'(4)=8$。我们把导数写成 $f'$ 或 $\frac{df}{dx}$，对一个笨重的表达式求导时则写成 $\frac{d}{dx}[\ldots]$。这个极限也可能不存在，例如 $|x|$ 在 $0$ 处；这类拐角我们在 :numref:`sec_mdl-tangent-fails` 再回来讨论。

把这个定义改写一下，很有启发。令 $r(\epsilon)=f(x+\epsilon)-f(x)-\epsilon f'(x)$ 表示直线预测的误差；极限 :eqref:`eq_mdl-der_def` 是说 $r(\epsilon)/\epsilon\to0$。把任何一个在 $\epsilon\to0$ 时满足 $r(\epsilon)/\epsilon\to0$ 的量 $r(\epsilon)$ 写成 $o(\epsilon)$，我们就得到**线性近似**（linear approximation）

$$
f(x+\epsilon) = f(x) + \epsilon f'(x) + o(\epsilon).
$$
:eqlabel:`eq_mdl-small_change`

换句话说，一小步 $\epsilon$ 使输出改变 $\epsilon f'(x)$，误差则比 $\epsilon$ 消失得更快。逆命题也成立：若对某个常数 $a$ 有 $f(x+\epsilon)=f(x)+a\epsilon+o(\epsilon)$，则除以 $\epsilon$ 并令 $\epsilon\to0$，即可证明 $f$ 在 $x$ 处可微，且 $f'(x)=a$。因此展开式 :eqref:`eq_mdl-small_change` 与极限 :eqref:`eq_mdl-der_def` 携带同一份信息，而我们对和法则（sum rule）与链式法则（chain rule）的证明将倚靠这个等价。

把直线 $f(x)+\epsilon f'(x)$ 画成 $x+\epsilon$ 的函数，它就是图像在 $x$ 处的*切线*，也就是那些转动着的割线的极限。正是这条直线预测了 $w=0.1$ 处的逻辑损失，而 $0.00125$ 的缺口就是它的 $o(\epsilon)$ 余项（remainder）。单凭 $o(\epsilon)$，承诺的东西很少：一个 $o(\epsilon)$ 阶的误差，可能只比 $\epsilon$ 稍快一点地缩小。然而在这里，缺口是按 $\epsilon^2$ 缩小的；正如我们将在 :numref:`subsec_mdl-taylor-series` 看到的，对每一个二阶可微（twice differentiable）的函数，二次的误差衰减都是通例。

## 计算导数（Computing Derivatives）
:label:`sec_mdl-derivative_table`

实践中，没有人用取极限来计算导数。相反，如同 :numref:`sec_calculus`，我们把一张很短的初等导数表，与和、积、复合的法则合在一起用。这里我们从线性近似直接证明每一条法则。表中的条目里，我们推导指数（exponential）、对数（logarithm）和幂法则（power rule）；正弦（sine）与余弦（cosine）这两条，以及存在一个底（base）、其指数函数在 $0$ 处斜率为 $1$，我们都当作初等微积分课程里已知的事实。

### 常用导数表（A Table of Common Derivatives）

下列公式在右端有定义处成立：幂法则对一切实数 $n$ 在 $x>0$ 时成立，对整数 $n$ 则在 $x^n$ 有定义处成立；对数在 $x>0$ 时成立。

* **常数的导数。** $\frac{d}{dx}c = 0$.
* **线性函数的导数。** $\frac{d}{dx}(ax) = a$.
* **幂法则。** $\frac{d}{dx}x^n = nx^{n-1}$.
* **指数函数的导数。** $\frac{d}{dx}e^x = e^x$.
* **对数的导数。** $\frac{d}{dx}\log(x) = \frac{1}{x}$.
* **正弦的导数。** $\frac{d}{dx}\sin(x) = \cos(x)$.
* **余弦的导数。** $\frac{d}{dx}\cos(x) = -\sin(x)$.

指数那一条靠一个一行就能写完的观察，而这个观察也揭示了底 $e$ 为何与众不同。对任意 $a>0$，$a^x$ 的差商干净地分解为

$$
\frac{a^{x+\epsilon}-a^x}{\epsilon} = a^x\,\frac{a^\epsilon-1}{\epsilon},
$$

其中第二个因子不过是 $0$ 处的差商。因此，若 $a^x$ 在 $0$ 处可微且斜率为 $c_a$，则对每一个 $x$ 都有 $\frac{d}{dx}a^x=c_a\,a^x$：指数函数的斜率总是与它的高度成正比，每个底对应单独一个比例常数。数值上，在 $\epsilon=10^{-6}$ 处，底 $2$ 给出 $(2^\epsilon-1)/\epsilon=0.69315$，底 $10$ 给出 $(10^\epsilon-1)/\epsilon=2.30259$。数 $e$ 定义为那个常数等于 $1$ 的唯一的底，这立刻给出 $\frac{d}{dx}e^x=e^x$。一旦有了对数的导数，链式法则就会对每一个别的底认出 $c_a$。

### 导数的组合法则（Rules for Combining Derivatives）

损失函数（loss function）在上表之上，用和、积、商与复合搭建起来。设 $g$ 与 $h$ 在 $x$ 处可微（对链式法则，假设 $h$ 在 $x$ 处可微，且 $g$ 在 $h(x)$ 处可微）。则：

* **和法则。** $\frac{d}{dx}\bigl(g(x) + h(x)\bigr) = g'(x) + h'(x)$.
* **乘积法则（product rule）。** $\frac{d}{dx}\bigl(g(x)\, h(x)\bigr) = g(x)h'(x) + g'(x)h(x)$.
* **商法则（quotient rule）。** $\frac{d}{dx}\frac{g(x)}{h(x)} = \frac{g'(x)h(x) - g(x)h'(x)}{h(x)^2}$，其中 $h(x)\neq 0$。
* **链式法则。** $\frac{d}{dx}g(h(x)) = g'(h(x))\, h'(x)$.

和法则与乘积法则是常规的；只有链式法则需要真正小心，因为那个朴素的论证要除以 $h(x+\epsilon)-h(x)$，而即使 $\epsilon\neq 0$，这个差也可以为零。这些证明都依赖一个基本事实：**在 $x$ 处可微的函数在 $x$ 处连续（continuous）**，因为 $g(x+\epsilon)-g(x)=\epsilon\cdot\frac{g(x+\epsilon)-g(x)}{\epsilon}$ 当 $\epsilon\to 0$ 时趋于 $0\cdot g'(x)=0$。

**和法则。** 把 $g$ 与 $h$ 的线性近似相加，得到

$$
g(x+\epsilon) + h(x+\epsilon) = g(x) + h(x) + \epsilon\bigl(g'(x) + h'(x)\bigr) + o(\epsilon),
$$

因为两个比 $\epsilon$ 更快消失的量之和，也比 $\epsilon$ 更快消失。由线性近似的逆命题，$\epsilon$ 的系数就是导数：一阶变化直接相加。$\blacksquare$

**乘积法则。** 在分子里加上再减去 $g(x+\epsilon)h(x)$，把乘积的差商拆成两个我们已经认识的商：

$$
\frac{g(x+\epsilon)h(x+\epsilon)-g(x)h(x)}{\epsilon}
= g(x+\epsilon)\,\frac{h(x+\epsilon)-h(x)}{\epsilon} + h(x)\,\frac{g(x+\epsilon)-g(x)}{\epsilon}.
$$

当 $\epsilon\to0$ 时，连续性给出 $g(x+\epsilon)\to g(x)$，因此右端收敛到 $g(x)h'(x)+h(x)g'(x)$。$\blacksquare$

**链式法则。** 我们并不去除以 $h(x+\epsilon)-h(x)$，而是把内函数（inner function）的改变直接送进外函数（outer function）的线性近似。因为 $g$ 在 $h(x)$ 处可微，误差比 $\rho(t)=\frac{g(h(x)+t)-g(h(x))}{t}-g'(h(x))$（$t\neq0$），并用 $\rho(0)=0$ 延拓之后，当 $t\to0$ 时趋于 $0$。于是对每一个 $t$，包括 $t=0$，都可以写成

$$
g(h(x)+t) = g(h(x)) + \bigl(g'(h(x)) + \rho(t)\bigr)\,t.
$$

现在令 $t=h(x+\epsilon)-h(x)=\epsilon h'(x)+o(\epsilon)$。由 $h$ 的连续性，当 $\epsilon\to0$ 时 $t\to0$，因此 $\rho(t)\to0$。把这个 $t$ 代进去，得到

$$
\begin{aligned}
g(h(x+\epsilon)) - g(h(x))
&= \bigl(g'(h(x)) + \rho(t)\bigr)\bigl(\epsilon h'(x) + o(\epsilon)\bigr) \\
&= \epsilon\, g'(h(x))\, h'(x) + o(\epsilon),
\end{aligned}
$$

因为除了 $g'(h(x))\,\epsilon h'(x)$ 以外的每一项，都含有一个比 $\epsilon$ 更快消失的因子。再用线性近似的逆命题，证明即告完成。$\blacksquare$

变化率沿复合相乘。把链式法则逐层用到神经网络（neural network）上，就得到局部斜率的一个乘积，而高效地计算这个乘积，正是反向传播所做的事。把乘积法则与链式法则用到 $g\cdot h^{-1}$ 上，商法则立刻得出。

### 反函数（Inverse Functions）

链式法则也能对一个把另一个函数还原回去的函数求导。若函数 $g$ 对某点附近的一切 $x$ 满足 $g(f(x))=x$，则 $g$ 是 $f$ 在该处的一个*反函数*（inverse）。设这样的 $g$ 存在，并且在 $f(x)$ 处可微；按照反函数定理（inverse function theorem） :cite:`Rudin.1976`——我们不加证明地使用它——只要 $f'$ 在 $x$ 附近连续且非零，这两件事都成立。用链式法则对 $g(f(x))=x$ 的两边求导，得到

$$
g'(f(x))\,f'(x) = 1, \qquad\text{so}\qquad g'(y) = \frac{1}{f'(g(y))} \quad\text{at } y = f(x).
$$

换句话说，反函数的斜率是 $f$ 的斜率的倒数，取在对应的点上。几何上，$g$ 的图像是 $f$ 的图像关于对角线的反射，而把一条直线关于对角线反射，会把纵增量与横增量颠倒过来。

因为对数还原 $e^x$，这条法则给出 $\log'(y)=1/e^{\log y}=1/y$，也就是表中的第五条。注意，条件 $f'(x)\neq0$ 是严格必要的。对 $f(x)=x^3$，有 $f'(0)=0$，因此公式在 $y=0$ 处失效；事实上，它的反函数 $x^{1/3}$ 在 $0$ 处不可微，因为差商 $\epsilon^{1/3}/\epsilon=\epsilon^{-2/3}$ 无界地增长，图像在那里有一条竖直切线（vertical tangent）。

有了对数，链式法则就解决表中剩下的两条。把 $a^x=e^{x\log a}$ 写出来，得到 $\frac{d}{dx}a^x=(\log a)\,a^x$，从而认出常数 $c_a=\log a$；的确，$\log 2=0.69315$ 与 $\log 10=2.30259$ 就是上面用数值测到的那些常数。类似地，对 $x>0$ 把 $x^n=e^{n\log x}$ 写出来，就对每一个实数 $n$ 得到 $\frac{d}{dx}x^n=e^{n\log x}\cdot\frac{n}{x}=nx^{n-1}$。

### 软加函数、sigmoid 与 logit（The Softplus, the Sigmoid, and the Logit）

现在可以把这些法则用到贯穿本节的函数 $s(x)=\log(1+e^x)$ 上。以外函数 $\log$、内函数 $1+e^x$ 使用链式法则，得到

$$
s'(x) = \frac{e^x}{1+e^x} = \frac{1}{1+e^{-x}} = \sigma(x),
$$

因此软加函数的导数就是 *sigmoid* $\sigma$。再对 $\sigma(x)=(1+e^{-x})^{-1}$ 用一次链式法则，外函数为 $u^{-1}$，内函数为斜率是 $-e^{-x}$ 的 $1+e^{-x}$，得到

$$
\sigma'(x) = \frac{e^{-x}}{(1+e^{-x})^2} = \sigma(x)\bigl(1-\sigma(x)\bigr),
$$

这是因为 $1-\sigma(x)=e^{-x}/(1+e^{-x})$。因为乘积 $p(1-p)$ 在 $p=\tfrac12$ 处取最大，sigmoid 在原点最陡，那里 $\sigma(0)=\tfrac12$ 且 $\sigma'(0)=\tfrac14$。$\sigma$ 的反函数是 *logit* 函数 $\mathrm{logit}(p)=\log\frac{p}{1-p}$，而反函数法则立刻给出 $\mathrm{logit}'(p)=1/\sigma'(\mathrm{logit}\,p)=\frac{1}{p(1-p)}$。在 $p=\tfrac12$ 处，它等于 $4=1/\tfrac14$，与 sigmoid 斜率的倒数相符。

现在可以核对本节开头那个逻辑损失例子里的两个常数。因为 $\ell(w)=s(-w)$，链式法则给出 $\ell'(w)=-\sigma(-w)$，因此 $\ell'(0)=-\tfrac12$。再求导一次，得到 $\ell''(w)=\sigma(-w)\bigl(1-\sigma(-w)\bigr)$，从而 $\ell''(0)=\tfrac14$，也就是原点处的曲率。让我们从数值上检查，$\ell(\epsilon)$ 与它的线性近似 $\ell(0)-\tfrac12\epsilon$ 之间的缺口，是否确实像 $\epsilon^2$ 那样缩小，并且前导常数（leading constant）为 $\tfrac12\ell''(0)=\tfrac18$。

```{.python .input #mdl-single-variable-calculus-the-softplus-the-sigmoid-and-the-logit-1}
# The logistic loss l(w) = log(1 + e^{-w}) near w = 0, where l'(0) = -1/2
def ell(w):
    return np.log(1 + np.exp(-w))

for eps in [0.1, 0.01, 0.001]:
    line = ell(0) - 0.5 * eps          # the linear approximation
    gap = ell(eps) - line
    print(f'eps = {eps:<5}: l = {ell(eps):.6f}, line = {line:.6f}, '
          f'gap = {gap:.2e}, gap / eps^2 = {gap / eps**2:.4f}')
```

果然，每把 $\epsilon$ 缩小十倍，缺口就下降一百倍，而 $\text{gap}/\epsilon^2$ 安顿在 $0.125=\tfrac12\ell''(0)$。线性近似的误差确实是二阶的，前导常数由曲率支配。还要注意，第一行印出的是 $0.1249$ 而不是 $0.1250$：缺口并不恰好是 $\epsilon^2/8$，:numref:`subsec_mdl-taylor-series` 将认出造成这个小差别的高阶项。

到目前为止，每一次计算都落在单一点的无穷小邻域（neighborhood）里。问斜率在整个区间上对一个函数说出了什么，是另一类问题。

## 中值定理（The Mean Value Theorem）
:label:`sec_mdl-mvt`

在优化（optimization）里，我们照例依靠两条直观：斜率为正意味着函数在爬升，斜率为零的点是极小值的候选。梯度下降两者都依赖。然而每一条都是从个别点上的导数，推断 $f$ 在一个区间上的行为，而这两条都没有写进导数的定义。我们先证明第二条，因为它更简单。

**引理（Fermat）。** *若 $f$ 在区间的一个内点（interior point） $\xi$ 处取得局部极大值（local maximum）或局部极小值（local minimum），并且在 $\xi$ 处可微，则 $f'(\xi)=0$。*

**证明。** 在局部极大值处，对一切足够小、符号不限的 $\epsilon$，都有 $f(\xi + \epsilon) - f(\xi) \le 0$。因此差商在 $\epsilon > 0$ 时 $\le 0$，在 $\epsilon < 0$ 时 $\ge 0$。因为 $f$ 在 $\xi$ 处可微，两个单侧极限（one-sided limit）都必须等于 $f'(\xi)$，而同时 $\le 0$ 又 $\ge 0$ 的数只有零。局部极小值把不等号反过来，用同一论证即得。$\blacksquare$

第一条直观需要更深的工具：中值定理。本节余下部分的每一个误差界，都是把这个定理用到一个精心挑选的辅助函数上得到的。几何上（:numref:`fig_mdl-mvt`），它说的是：图像在 $[a,b]$ 上连接端点的弦（chord），平行于某个内点处的切线。

![在从 $a$ 到 $b$ 的区间上，过端点的割线弦的斜率等于平均变化率（average rate of change）；中值定理保证某个内点 $\xi$ 有一条同斜率的切线，与这条弦平行。](../img/mdl-cal-mvt.svg)
:label:`fig_mdl-mvt`

在 $f(x)=x^2$ 于 $[0,2]$ 上这样的简单例子里，弦的斜率是 $(4-0)/2=2$，切线斜率 $f'(\xi)=2\xi$ 在中点 $\xi=1$ 与它相符。然而请注意，这条定理确实要求每一个内点处都可微。绝对值 $|x|$ 在 $[-1,1]$ 上满足 $f(-1)=f(1)$，因此它的弦是水平的，却没有任何内点的斜率为 $0$：左边斜率是 $-1$，右边是 $+1$，$0$ 处则没有定义。

**命题（中值定理）。** *若 $f$ 在 $[a,b]$ 上连续，在 $(a,b)$ 上可微，则存在一点 $\xi \in (a,b)$，使得*

$$
f'(\xi) = \frac{f(b) - f(a)}{b - a}.
$$
:eqlabel:`eq_mdl-mvt`

**证明。** 先考虑平坦的情形 $f(a) = f(b)$，它称为 Rolle 定理（Rolle's theorem）。我们援引实分析里的一条基础结果，**极值定理（extreme value theorem）**：闭区间上的连续函数既取得最大值，也取得最小值 :cite:`Rudin.1976`。若两个极值都出现在端点，则 $f$ 是常数，内部处处 $f' \equiv 0$。否则，至少一个极值出现在内点 $\xi$，由 Fermat 引理有 $f'(\xi)=0$。

对一般情形，我们减去那条弦，把端点拉平。定义倾斜的函数 $\tilde f(x) = f(x) - \frac{f(b)-f(a)}{b-a}(x - a)$。因为 $\tilde f(a) = \tilde f(b) = f(a)$，Rolle 定理给出一个内点 $\xi$，使 $\tilde f'(\xi) = 0$，这直接整理成 :eqref:`eq_mdl-mvt`。$\blacksquare$

用话说，区间上的平均变化率，总是作为其中某一点的瞬时变化率（instantaneous rate of change）实现出来。两个推论将在全章反复出现：

1. *若在一个区间上 $f'>0$，则 $f$ 在那里严格递增（strictly increasing）。* 对区间里任意 $x_1<x_2$，:eqref:`eq_mdl-mvt` 给出 $f(x_2)-f(x_1)=f'(\xi)(x_2-x_1)>0$，其中 $\xi$ 在两者之间。同理，$f'<0$ 意味着 $f$ 严格递减，$f'=0$ 意味着 $f$ 是常数。
2. *若对某个 $\delta>0$，在 $(x_0-\delta,x_0)$ 上 $f'<0$，在 $(x_0,x_0+\delta)$ 上 $f'>0$，并且 $f$ 在 $x_0$ 处连续，则 $x_0$ 是严格局部极小值。* 把第一条推论用在两侧，就看出 $f$ 从左边降进 $x_0$，再从它向右边升起。

回到贯穿本节的函数，$s'=\sigma>0$ 处处成立，因此软加函数在整个 $\mathbb R$ 上严格递增。

## 一元中的梯度下降（Gradient Descent in One Variable）

### 梯度下降步（The Gradient-Descent Step）

线性近似预测 $f$ 对任何一小步 $\epsilon$ 如何响应：$f(x+\epsilon)\approx f(x)+\epsilon f'(x)$。要减小 $f$，应当选择与斜率符号相反的 $\epsilon$。对正的*步长* $\eta>0$ 令 $\epsilon=-\eta f'(x)$，线性模型预测的改变是

$$
f\bigl(x-\eta f'(x)\bigr) - f(x) \approx -\eta\, f'(x)^2,
$$

只要 $f'(x)\neq0$，它就是严格负的。不论斜率是正是负，朝它的反方向迈步，都会使线性模型下降一段与斜率平方成正比的量（:numref:`fig_mdl-gd-step`）。

![一维碗上的一步梯度下降。在 $x$ 处切线斜率为 $f'(x)$；步 $-\eta f'(x)$ 朝斜率的反方向移动，落在曲线上更低的 $x - \eta f'(x)$，下降量在一阶上等于 $\eta f'(x)^2$。](../img/mdl-cal-gd-step.svg)
:label:`fig_mdl-gd-step`

反复做这个更新，就得到一维的**梯度下降**：

$$
x_{t+1} = x_t - \eta\, f'(x_t).
$$
:eqlabel:`eq_mdl-gd-loop`

每一步都逆着局部斜率移动，迭代在一个*驻点*（stationary point）停下来，那里 $f'(x_t)=0$。在神经网络里，权重更新 $w_i\leftarrow w_i-\eta\,\partial\ell/\partial w_i$ 的每一个坐标都取这个形式，所有坐标同时更新。对我们的逻辑损失，从 $w=0$ 出发，斜率是 $\ell'(0)=-\tfrac12$，因此大小为 $\eta$ 的一步把权重移动 $\epsilon=\eta/2$，并预测损失下降 $\eta/4$。

请注意线性模型一个显眼的局限：它预测的改变 $-\eta f'(x)^2$ 对每一个 $\eta > 0$ 都是负的，不管 $\eta$ 有多大。实际上，过大的一步会越过（overshoot）极小值，落在比出发处更高的地方。切线无法警告我们这个危险，因为它对曲线如何弯曲一无所知。最简单的碗 $f(x)=x^2$，已经揭示线性预测在哪里失效。

### 二次情形（The Quadratic Case）

对 $f(x)=x^2$，斜率是 $f'(x)=2x$，因此梯度下降更新简化为

$$
x_{t+1} = x_t - \eta\,(2x_t) = (1 - 2\eta)\, x_t.
$$

每一步都把当前迭代点（iterate）乘上同一个因子 $1-2\eta$，给出闭式（closed form） $x_t=(1-2\eta)^t x_0$。因此迭代点收敛（converge）到极小值 $x = 0$，当且仅当 $|1 - 2\eta| < 1$，也就是 $0 < \eta < 1$。在这个收敛范围里，小的 $\eta$ 单调地朝 $0$ 爬行，$\eta = \tfrac12$ 一步就落在极小值上，而 $\tfrac12 < \eta < 1$ 会越过并朝内振荡。恰好在边界 $\eta = 1$，迭代点永远在 $+x_0$ 与 $-x_0$ 之间弹跳；$\eta > 1$ 时它们发散（diverge）。

让我们从 $x_0=1$ 出发，跨五种步长各跑十步，每个区间取一个，把这些轨迹并排看一看。

```{.python .input #single-variable-calculus-gradient-descent}
# Gradient descent on f(x) = x^2 from x0 = 1, for several step sizes
def gd(eta, steps=10, x0=1.0):
    xs = [x0]
    for _ in range(steps):
        xs.append(xs[-1] - eta * (2 * xs[-1]))  # x <- x - eta * f'(x)
    return xs

etas = [0.05, 0.5, 0.9, 1.0, 1.1]
trajectories = [gd(eta) for eta in etas]
for eta, xs in zip(etas, trajectories):
    print(f'eta = {eta:.2f} -> x_10 = {xs[-1]:+.5f}')
d2l.plot(list(range(11)), trajectories, 'step t', 'x_t', ylim=[-2.5, 2.5],
         legend=[f'eta = {eta}' for eta in etas],
         fmts=('-', 'm--', 'g-.', 'r:', 'c-'))
```

印出来的数值与闭式的幂 $(1-2\eta)^{10}$ 相符：谨慎的步长 $\eta=0.05$ 只爬到了 $0.349$，$\eta=0.9$ 之字形地降到了 $0.107$，$\eta=1$ 正好回到 $1$，而 $\eta=1.1$ 已经发散到 $6.19$。注意，稳定性阈值（stability threshold） $\eta=1$ 等于 $2/f''$，因为对 $x^2$ 有 $f''\equiv2$。正如我们将在 :numref:`subsec_mdl-descent-lemma` 看到的，这并非巧合：曲率上的任何一个界 $L$，都对每一个光滑函数给出安全步长的阈值 $2/L$。

## 曲率与泰勒级数（Curvature and Taylor Series）

线性近似可以信任到多远，多大的步长才安全？这两个问题都取决于斜率本身变化得有多快。

### 二阶导数（The Second Derivative）

因为 $f'$ 本身是 $x$ 的函数，我们可以再对它求导。结果就是*二阶导数* $f''=\frac{d^2f}{dx^2}=\frac{d}{dx}\bigl(\frac{df}{dx}\bigr)$，它度量斜率的变化率。把这个过程重复 $n$ 次，得到 $n$ 阶导数，

$$
f^{(n)}(x) = \frac{d^{n}f}{dx^{n}} = \left(\frac{d}{dx}\right)^{n} f.
$$

几何上，$f''>0$ 意味着斜率在增加，因此图像像一只碗那样向上弯；$f''<0$ 意味着斜率在减小，因此图像像一个圆顶那样向下弯。在驻点处，这个符号把局部极小值与局部极大值区分开。

**命题（二阶导数检验）。** *设 $f'(x_0)=0$，并假设 $f''(x_0)$ 存在。若 $f''(x_0)>0$，则 $x_0$ 是严格局部极小值；若 $f''(x_0)<0$，则它是严格局部极大值。*

**证明。** 因为 $f'(x_0)=0$，$f''(x_0)$ 的定义简化为 $f''(x_0)=\lim_{\epsilon\to0}f'(x_0+\epsilon)/\epsilon$。若这个极限为正，则对一切足够小的 $\epsilon\neq0$，商 $f'(x_0+\epsilon)/\epsilon$ 必须为正。因此 $f'(x_0+\epsilon)$ 与 $\epsilon$ 同号：在 $x_0$ 左侧紧邻处为负，右侧紧邻处为正。由中值定理的第二条推论，$x_0$ 是严格局部极小值。$f''(x_0)<0$ 的情形把所有符号反过来，完全一样。$\blacksquare$

请注意这个证明里真正起作用的地方：要把 $f'$ 的一个局部符号模式变成区间上的极小值，需要中值定理。还要注意，这个检验只认证 $x_0$ 的一个邻域，而不是整个定义域。当我们转到多个变量时，二阶导数矩阵的特征值（eigenvalue）的符号将扮演同一个角色。

![二阶导数检验。行：$f''(0)>0$（一只碗，极小值），$f''(0)<0$（一个圆顶，极大值），以及 $f''(0)=0$，此时 $x^3$、$x^4$ 与 $-x^4$ 都满足 $f'(0)=f''(0)=0$，但在 $0$ 处分别是拐点（inflection point）、极小值与极大值。列：$f''$、$f'$、$f$。](../img/mdl-cal-second-derivative-1d.svg)
:label:`fig_mdl-second-derivative-test`

当驻点处 $f''(x_0)=0$ 时，这个检验沉默不语（:numref:`fig_mdl-second-derivative-test`，底行）：$x^3$、$x^4$ 与 $-x^4$ 都满足 $f'(0)=f''(0)=0$，然而 $0$ 对第一个是拐点，对第二个是极小值，对第三个是极大值；更高阶的导数决定这样平坦的驻点。

### 泰勒多项式（The Taylor Polynomial）
:label:`subsec_mdl-taylor-series`

切线在基点（base point） $x_0$ 处匹配 $f$ 的值与斜率。要同时抓住弯曲，可以拟合一条抛物线。一般的二次式 $q(x)=ax^2+bx+c$ 的导数是

$$
q'(x) = 2ax + b, \qquad q''(x) = 2a,
$$

因此它的曲率是常数 $2a$。令它在 $x_0$ 处匹配 $f$ 的曲率，就定下 $a=f''(x_0)/2$；匹配值与斜率，就定下 $b$ 与 $c$。对 $f(x) = \sin(x)$，其中 $\sin'=\cos$、$\sin''=-\sin$，在 $x_0$ 处拟合得最好的抛物线是

$$
q(x) = \sin(x_0) + \cos(x_0)\,(x - x_0) - \tfrac{1}{2}\sin(x_0)\,(x-x_0)^2.
$$

因为这条抛物线跟着正弦曲线的弯曲走，它在一个明显更宽的区间上保持准确，比切线宽得多（:numref:`fig_mdl-best-parabola`，画在 $\sin x_0\neq0$ 的基点上，因此抛物线的曲率非零）。

![正弦曲线以及它在 $x_0$ 处的两个局部模型：切线匹配值与斜率，而最好的抛物线还匹配曲率，并在更宽的区间上保持准确。](../img/mdl-cal-best-parabola.svg)
:label:`fig_mdl-best-parabola`

对我们贯穿本节的函数，在 $x_0=0$ 处，值 $s(0)=\log2$、$s'(0)=\tfrac12$、$s''(0)=\tfrac14$ 给出最好的抛物线 $\log2+\tfrac{x}{2}+\tfrac{x^2}{8}$。它的二次系数 $\tfrac18$，正是逻辑损失 $\ell(w)=s(-w)$ 的 $\text{gap}/\epsilon^2$ 所收敛到的那个常数。

同一想法可以推广到任意次数 $n$。$f$ 在 $x_0$ 处的 $n$ 次**泰勒多项式**（Taylor polynomial）是

$$
P_n(x) = \sum_{i = 0}^{n} \frac{f^{(i)}(x_0)}{i!}(x-x_0)^{i},
$$

它是次数至多为 $n$、并且在 $x_0$ 处的值与前 $n$ 阶导数都与 $f$ 一致的唯一多项式。阶乘出现，是因为把 $(x-x_0)^i$ 在 $x_0$ 处恰好求导 $i$ 次得到 $i!$，而其余每一项都消失。按这个记号，$P_1$ 是切线，$P_2$ 是最好的抛物线。对 $x_0=0$ 处的 $e^x$，每一阶导数都等于 $1$，我们得到 $P_n(x)=\sum_{i=0}^n x^i/i!$，而每多一项，多项式就让指数曲线在离原点稍远一点的地方仍然贴合。要知道我们可以把 $P_n$ 信任到多远，以及超出那个范围之后误差增长有多快，需要余项的一个显式公式。

### 拉格朗日余项（The Lagrange Remainder）

中值定理给出 $P_n$ 的误差的一个精确公式，用单独一个未知的内点表出。这是本节的核心：下降引理和牛顿法的二次收敛（quadratic convergence）速率，都从它的 $n=1$ 情形落出来。

**命题（拉格朗日余项）。** *若 $f$ 在一个包含 $x_0$ 与 $x$ 的开区间上 $(n+1)$ 次可微，且 $x\neq x_0$，则*

$$
f(x) = P_n(x) + R_n(x), \qquad R_n(x) = \frac{f^{(n+1)}(\xi)}{(n+1)!}\,(x - x_0)^{n+1},
$$
:eqlabel:`eq_mdl-lagrange`

*对某个严格介于 $x_0$ 与 $x$ 之间的 $\xi$ 成立。注意 $n = 0$ 的情形恢复中值定理，$f(x) = f(x_0) + f'(\xi)(x - x_0)$。*

**证明。** 巧妙的一步只有挑选正确的辅助函数；此后全是直截了当的求导。固定 $x$，把基点 $t$ 当作变量：对介于 $x_0$ 与 $x$ 之间的 $t$，定义

$$
G(t) = f(x) - \sum_{k=0}^{n} \frac{f^{(k)}(t)}{k!}\,(x-t)^k - M\,\frac{(x-t)^{n+1}}{(n+1)!},
$$

它是以 $t$ 为中心的泰勒多项式在 $x$ 处的误差，再减去一项我们预期该误差所取的形式。选择常数 $M$ 使 $G(x_0)=0$。证明现在分三步完成。

第一步，$G$ 在两个端点都为零。我们对 $M$ 的选择保证 $G(x_0)=0$，而 $G(x)=0$ 是因为 $(x-t)$ 的每一个正幂次在 $t=x$ 处消失，$k=0$ 的项则留下 $f(x)-f(x)=0$。因此 Rolle 定理保证有一点 $\xi$ 严格介于 $x_0$ 与 $x$ 之间，使 $G'(\xi)=0$。

第二步，把 $G(t)$ 对 $t$ 求导。由乘积法则，每一个 $k\geq1$ 的和式项对 $G'(t)$ 贡献

$$
-\frac{f^{(k+1)}(t)}{k!}(x-t)^k + \frac{f^{(k)}(t)}{(k-1)!}(x-t)^{k-1}
$$

而 $k=0$ 的项贡献 $-f'(t)$。相邻项成对抵消（和式裂项相消），只留下最高阶导数以及 $M$ 项的导数：

$$
G'(t) = -\frac{f^{(n+1)}(t)}{n!}\,(x-t)^n + M\,\frac{(x-t)^n}{n!}.
$$

第三步，在 $t=\xi$ 处取值。因为 $\xi$ 严格介于 $x_0$ 与 $x$ 之间，有 $(x-\xi)^n\neq0$，因此 $G'(\xi)=0$ 迫使 $M=f^{(n+1)}(\xi)$。把它代回 $G(x_0)=0$，就得到 :eqref:`eq_mdl-lagrange`。$\blacksquare$

余项看起来正像泰勒多项式的下一项，只是第 $(n+1)$ 阶导数取在一个未知的内点 $\xi$，而不是取在 $x_0$。因此，只要 $f^{(n+1)}$ 在 $x_0$ 附近保持有界，误差就按 $|x-x_0|^{n+1}$ 缩放：每多匹配一阶导数，准确度的阶就提高一。

让我们在贯穿本节的函数上检验这一点。对软加函数，$s'''=\sigma(1-\sigma)(1-2\sigma)$ 在 $0$ 处为零，且 $s''''(0)=-\tfrac18$，给出四次多项式

$$
P_4(x) = \log 2 + \frac{x}{2} + \frac{x^2}{8} - \frac{x^4}{192}.
$$

在 $x=0.5$ 处，它的值是 $0.974072$，而真值 $s(0.5)=0.974077$，误差只有 $5\times10^{-6}$。事实上，误差比一个 $x^5$ 的估计所提示的还要小，因为 $s(x)-\tfrac{x}{2}=\log\bigl(2\cosh\tfrac{x}{2}\bigr)$ 是偶函数（even function），因此所有更高的奇次项都消失，下一个非零项是六阶。那个四次项也解释了为什么早先的脚本在 $\epsilon=0.1$ 处印出 $0.1249$ 而不是 $0.1250$：我们看到的是 $\tfrac18-\tfrac{\epsilon^2}{192}=0.12495$。

我们可以在代码里直接检查 $h^{n+1}$ 的缩放。若 $P_n$ 在窗口 $|x|\le h$ 上的最坏误差表现得像 $h^{n+1}$，则把 $h$ 减半应当把最大误差除以 $2^{n+1}$：切线除以 $4$，抛物线除以 $8$，三次式除以 $16$。让我们在 $x_0=0$ 处的 $e^x$ 上验证这个预测。

```{.python .input #single-variable-calculus-taylor-error-rate}
# Max error of P_n for e^x on |x| <= h. Lagrange predicts error ~ h^(n+1),
# so halving h should divide it by 2^(n+1)
def taylor_error(n, h, m=1000):
    x = h * np.arange(-m, m + 1) / m
    P = sum(x**k / math.factorial(k) for k in range(n + 1))
    return np.max(np.abs(np.exp(x) - P))

hs = [0.4, 0.2, 0.1, 0.05]
errs = [[taylor_error(n, h) for h in hs] for n in (1, 2, 3)]
for n, e in zip((1, 2, 3), errs):
    ratios = ' '.join(f'{a / b:.1f}' for a, b in zip(e, e[1:]))
    print(f'n = {n}: ratios between successive windows {ratios}, '
          f'predicted {2**(n + 1)}')
d2l.plot(hs, errs, 'window h', 'max error', xscale='log', yscale='log',
         legend=['n = 1', 'n = 2', 'n = 3'])
```

测得的比值确实落在 $4$、$8$ 和 $16$ 附近，而在双对数图上，三条误差曲线表现为斜率 $2$、$3$ 和 $4$ 的直线，与 $n+1$ 相符。在较宽的窗口上，比值略微超过理论值，因为余项里的因子 $e^{\xi}$ 在那里更大。

拉格朗日余项也回答了无穷泰勒级数（Taylor series）何时把函数本身再现出来。对 $e^x$，每一阶导数都等于 $e^x$，因此围绕 $x_0=0$ 的 :eqref:`eq_mdl-lagrange` 给出

$$
\bigl|e^x - P_n(x)\bigr| = \frac{e^{\xi}\,|x|^{n+1}}{(n+1)!} \le \frac{e^{|x|}\,|x|^{n+1}}{(n+1)!}.
$$

对任何一个固定的 $x$，右端当 $n\to\infty$ 时消失，因为阶乘最终会超过幂。因此

$$
e^{x} = \sum_{n = 0}^\infty \frac{x^{n}}{n!} = 1 + x + \frac{x^2}{2} + \frac{x^3}{6} + \cdots
$$

在整个 $\mathbb R$ 上成立。不过要小心：拥有无穷多阶导数，并不保证函数等于它的泰勒级数。对 $f(x) = e^{-1/x^2}$（用 $f(0) = 0$ 延拓），每一阶导数在 $0$ 处都为零，因此它在原点的泰勒级数恒等于零，只在 $x=0$ 处与 $f$ 一致（:numref:`fig_mdl-smooth-not-analytic`）。幸好，我们后面所做的事情都不依赖无穷级数：我们只用有限的泰勒多项式 $P_n$，其误差由 :eqref:`eq_mdl-lagrange` 直接定界。

![光滑函数 $f(x) = e^{-1/x^2}$ 在原点的每一阶导数都等于零，因此它在那里的泰勒级数恒等于零。这个级数处处收敛，却只在 $x = 0$ 处与 $f$ 一致：光滑并不蕴含解析（analytic）。](../img/mdl-cal-smooth-not-analytic.svg)
:label:`fig_mdl-smooth-not-analytic`

### 下降引理（The Descent Lemma）
:label:`subsec_mdl-descent-lemma`

曲率上的一个界，是否保证梯度下降降低任何一个光滑函数，就像它对 $x^2$ 所做的那样？$n=1$ 的拉格朗日余项回答：是的。本节所有结果里，优化理论用得最多的就是这一则。

**命题（下降引理）。** *设 $f$ 在一个包含 $x$ 与 $x-\eta f'(x)$ 的开区间 $I$ 上二阶可微，并且在 $I$ 上 $|f''|\le L$。则*

$$
f\bigl(x - \eta\, f'(x)\bigr) \;\le\; f(x) - \eta\Bigl(1 - \frac{L\eta}{2}\Bigr)f'(x)^2.
$$
:eqlabel:`eq_mdl-descent`

*特别地，只要 $0 < \eta < 2/L$ 且 $f'(x) \neq 0$，$f$ 就严格下降，而有保证的下降在 $\eta = 1/L$ 处达到最大，等于 $f'(x)^2/(2L)$。*

**证明。** 对任何一步 $u$，$n=1$ 的拉格朗日余项给出 $f(x+u)=f(x)+f'(x)u+\tfrac12f''(\xi)u^2\le f(x)+f'(x)u+\tfrac L2u^2$。令 $u=-\eta f'(x)$，右端就变成 $f(x)-\eta(1-L\eta/2)f'(x)^2$。因子 $1-L\eta/2$ 只要 $\eta<2/L$ 就为正，而二次式 $\eta(1-L\eta/2)$ 在 $\eta=1/L$ 处取得最大值。$\blacksquare$

几何上，这条引理用最坏情形的界 $L$ 替换未知的局部曲率 $f''(\xi)$。所得的二次式 $f(x)+f'(x)u+\tfrac L2u^2$ 充当一条上界抛物线，它在 $x$ 处与 $f$ 相切，并在整个 $I$ 上位于 $f$ 的上方。步长 $\eta=1/L$ 不过是跳到这条天花板抛物线的精确极小点（:numref:`fig_mdl-descent-lemma`）。这个界是光滑优化的主力工具 :cite:`Nesterov.2018`。事实上，它甚至不需要二阶导数：只要 $f'$ 是 *$L$-Lipschitz* 的，它就成立，意思是任意两点处的斜率之差至多是它们距离的 $L$ 倍，$|f'(u)-f'(v)|\le L|u-v|$。这正是多元优化所用的形式（:numref:`sec_mdl-gradient-based-optimization`），而练习 :exref:`ex_mdl-single-variable-calculus-logistic-smoothness` 在一个变量上证明它。

![当 $|f''|\le L$ 时，$f(x) + f'(x)u + \frac{L}{2}u^2$ 是步 $u$ 上的一条二次上界，并在基点处等于 $f$。$\eta = 1/L$ 的梯度步极小化这条上界，并保证至少下降 $\frac{1}{2L}f'(x)^2$。这里 $f(x) = \sin(2x)$，$L = 4$，实际下降超过了最坏情形的保证。](../img/mdl-cal-descent-lemma.svg)
:label:`fig_mdl-descent-lemma`

让我们在两个熟悉的函数上核对这条引理。对 $x^2$，有 $L=2$，因此 $2/L=1$ 恢复了我们从闭式得到的那个精确的稳定性阈值。对逻辑损失，$\ell''(w)=\sigma(-w)\bigl(1-\sigma(-w)\bigr)\le\tfrac14$，等号在 $w=0$ 处取得，因此 $L=\tfrac14$，而每一个步长 $\eta<8$ 都保证从任何一个起始权重降低 $\ell$。从 $w=0$ 出发、取 $\eta=1$，移到 $w_1=0.5$：这条界保证损失至多为 $0.693147-(1-\tfrac18)\cdot\tfrac14=0.4744$，实际值是 $\ell(0.5)=0.4741$。这里界几乎是紧的，因为曲率在那短短一步上一直靠近它的最大值 $L$。用更大的步长 $\eta=4=1/L$，界许诺 $0.1931$，而实际损失一直降到 $\ell(2)=0.1269$：离开原点之后曲率变平，因此曲线比最坏情形的天花板所预测的降得更远。

### 牛顿法（Newton's Method）
:label:`subsec_mdl-newton`

下降引理用全局最坏情形的曲率 $L$ 来建立它的二次模型。若改用当前迭代点处的实际局部曲率 $f''(x_t)$，就得到一步之内极小化任何二次函数的一步。$x_t$ 处的局部模型是二阶泰勒多项式 $P_2$，

$$
q(x) = f(x_t) + f'(x_t)\,(x - x_t) + \tfrac{1}{2}f''(x_t)\,(x - x_t)^2.
$$

只要 $f''(x_t)>0$，这条抛物线开口向上，并有唯一的极小点。令 $q'(x) = f'(x_t) + f''(x_t)(x - x_t) = 0$ 并对 $x$ 求解，就得到**牛顿法**的更新：

$$
x_{t+1} = x_t - \frac{f'(x_t)}{f''(x_t)}.
$$
:eqlabel:`eq_mdl-newton`

这是一步梯度步，自适应的局部步长为 $1/f''(x_t)$，而在任何开口向上的抛物线上，它一步就落在精确的极小点。:numref:`fig_mdl-newton-step` 画出了在 $f(x)=x^4/4-x$ 上的一步，其极小点是 $x^\star=1$。在 $x_t=2$ 处，有 $f(2)=2$、$f'(2)=7$、$f''(2)=12$，因此抛物线的极小点位于 $x_{t+1}=2-7/12=1.4167$。

![在 $f(x)=x^4/4-x$ 上从 $x_t=2$ 出发的一步牛顿法。抛物线 $q$ 在 $x_t$ 处匹配 $f$ 的值、斜率与曲率；它的极小点就是下一个迭代点 $x_{t+1}=x_t-f'(x_t)/f''(x_t)=2-7/12$，更靠近极小点 $x^\star=1$。](../img/mdl-cal-newton-step.svg)
:label:`fig_mdl-newton-step`

让我们看看牛顿法在 $x^4/4-x$ 上从 $x_0=2$ 出发收敛得有多快，并在第二个函数 $x\arctan x-\tfrac12\log(1+x^2)$ 上，从 $x_0=1.4$ 和 $x_0=1.3$ 出发，检验会发生什么。看完这些数字，我们立刻分析第二个例子。

```{.python .input #mdl-single-variable-calculus-newton-s-method}
# Newton on f(x) = x^4/4 - x: solve f'(x) = x^3 - 1 = 0, root x* = 1
x = 2.0
for t in range(6):
    print(f't = {t}: x = {x:.12f}, error = {abs(x - 1):.1e}')
    x = x - (x**3 - 1) / (3 * x**2)  # x - f'(x) / f''(x)

# Newton on the convex f(x) = x arctan(x) - log(1 + x^2)/2,
# with f' = arctan(x) and f'' = 1/(1 + x^2)
for x0 in [1.4, 1.3]:
    x, xs = x0, []
    for t in range(6):
        x = x - math.atan(x) * (1 + x**2)
        xs.append(x)
    print(f'from x0 = {x0}:', ', '.join(f'{v:.2f}' for v in xs))
```

在 $x^4/4-x$ 上，误差急坠，依次穿过 $1.0$、$0.42$、$0.11$、$1.1\times10^{-2}$、$1.1\times10^{-4}$ 和 $1.2\times10^{-8}$：一旦靠近极小值，每一步都把前一步的误差平方，并把正确数字的位数大约加倍。对照之下，梯度下降在 $x^2$ 上每一步把误差乘上一个常数因子 $|1-2\eta|$，每次迭代只获得固定位数的数字。

拉格朗日余项解释了误差为何被平方。设 $x^\star$ 是一个驻点，并令 $e_t=x_t-x^\star$ 表示第 $t$ 步的误差。把 :eqref:`eq_mdl-lagrange` 以 $n=1$ 用到 $f'$ 上，基点取 $x_t$，并在 $x^\star$ 处取值，得到 $0=f'(x_t)-f''(x_t)\,e_t+\tfrac12f'''(\xi_t)\,e_t^2$。通除以 $f''(x_t)\neq0$，再代入牛顿更新 :eqref:`eq_mdl-newton`，就留下

$$
e_{t+1} = \frac{f'''(\xi_t)}{2f''(x_t)}\,e_t^2
$$
:eqlabel:`eq_mdl-newton-error`

对某个介于 $x_t$ 与 $x^\star$ 之间的 $\xi_t$ 成立，只要 $f$ 三次可微。对 $x^4/4-x$，前因子收敛到 $f'''(1)/(2f''(1))=6/(2\cdot3)=1$，而印出来的误差确实给出 $e_{t+1}/e_t^2\approx0.42$、$0.64$、$0.87$ 和 $0.99$。一般的多元定理——从任何一个足够靠近、且曲率为正的极小点出发，都有二次收敛——出现在 :numref:`sec_mdl-curvature-methods`。

“足够近”这个限定是本质的，哪怕对一个严格凸（strictly convex）的函数也是如此。考虑 $f(x)=x\arctan x-\tfrac12\log(1+x^2)$，它有 $f'(x)=\arctan x$ 与 $f''(x)=1/(1+x^2)>0$，因此它严格凸，并在 $0$ 处有唯一的全局极小值（global minimum）。从 $x_0=1.4$ 出发，上面的第二个循环印出 $-1.41, 1.45, -1.55, 1.85, -2.89, 8.71$：牛顿法剧烈地发散。从稍近一点的 $x_0=1.3$ 出发，它平滑地收敛（$-1.16$、$0.86$、$-0.37$、$0.03$、…），收敛与发散之间的阈值落在 $x_0\approx1.39$ 附近。

局部抛物线解释了哪里出了错。远离原点时，曲率 $1/(1+x^2)$ 变得很小，因此近似抛物线 $q$ 几乎是平的，并把极小点放在远远越过 $x^\star$ 的地方。标准的补救是把步长按一个因子缩回去，这个因子选得保证 $f$ 确实下降，这种技术称为*阻尼*（damping）。阻尼牛顿步，以及在高维里计算它们的代价，我们在 :numref:`subsec_mdl-why-not-newton` 里展开。

## 不可微的点（Nondifferentiable Points）
:label:`sec_mdl-tangent-fails`

每一个 $\mathrm{ReLU}$ 网络都布满拐角：$\mathrm{ReLU}(x)=\max(0,x)$ 在 $0$ 处没有导数。然而反向传播仍然在那里返回一个数。它挑选哪一个数，而这个数在什么意义上是一个合法的斜率？

### 单侧导数（One-Sided Derivatives）

差商 :eqref:`eq_mdl-der_def` 立刻把问题暴露出来。对 $x = 0$ 处的 $f(x) = |x|$，

$$
\frac{|0+\epsilon| - |0|}{\epsilon} = \frac{|\epsilon|}{\epsilon} =
\begin{cases} +1 & \epsilon > 0, \\ -1 & \epsilon < 0. \end{cases}
$$

这个商在 $0$ 的每一侧都是常数，但两个常数并不一致。从右边趋近，图像以斜率 $+1$ 上升；从左边趋近，它以斜率 $-1$ 下降。这些极限就是**单侧导数**，$f'_+(0) = +1$ 与 $f'_-(0) = -1$，而普通的导数只在两者相符时才存在。对 $0$ 处的 $\mathrm{ReLU}$ 做同样的计算，平坦的左侧给出 $f'_-(0) = 0$，右侧给出 $f'_+(0) = 1$。这些拐角处不存在切线斜率，然而自动微分引擎仍必须返回一个数。让我们看看自动微分实际上返回什么。

```{.python .input #single-variable-calculus-one-sided}
#@tab mxnet
# What autograd returns at the corner, where no derivative exists
for name, fn in [('d|x|/dx', mnp.abs), ("ReLU'", npx.relu)]:
    x = mnp.array(0.0)
    x.attach_grad()
    with autograd.record():
        y = fn(x)
    y.backward()
    print(f"{name} at 0: autograd returns {float(x.grad):.1f}")
```

```{.python .input #single-variable-calculus-one-sided}
#@tab pytorch
# What autograd returns at the corner, where no derivative exists
for name, fn in [('d|x|/dx', torch.abs), ("ReLU'", torch.relu)]:
    x = torch.tensor(0.0, requires_grad=True)
    fn(x).backward()
    print(f"{name} at 0: autograd returns {x.grad.item():.1f}")
```

```{.python .input #single-variable-calculus-one-sided}
#@tab tensorflow
# What autograd returns at the corner, where no derivative exists
for name, fn in [('d|x|/dx', tf.abs), ("ReLU'", tf.nn.relu)]:
    x = tf.Variable(0.0)
    with tf.GradientTape() as t:
        y = fn(x)
    print(f"{name} at 0: autograd returns {t.gradient(y, x).numpy():.1f}")
```

```{.python .input #single-variable-calculus-one-sided}
#@tab jax
# What autograd returns at the corner, where no derivative exists
for name, fn in [('d|x|/dx', jnp.abs), ("ReLU'", jax.nn.relu)]:
    print(f"{name} at 0: autograd returns {jax.grad(fn)(0.0):.1f}")
```

对 $\mathrm{ReLU}'(0)$，自动微分返回 $0$，也就是左侧斜率。对 $0$ 处的 $\frac{d}{dx}|x|$，它返回一个按约定选定的固定值。

:begin_tab:`mxnet, pytorch, tensorflow`
这里它返回 $0$，遵循约定 $\operatorname{sign}(0)=0$。
:end_tab:

:begin_tab:`jax`
JAX 返回 $1$，也就是右侧斜率。
:end_tab:

### 次梯度与最优性（Subgradients and Optimality）

虽然一个拐角没有单独一条切线，它却有整整一族直线，在拐角处接触图像，并且从不升到图像之上。对一个*凸*（convex）函数——它的弦全都落在图像上或图像之上（:numref:`sec_mdl-convexity`）——这些支撑线（supporting line）就接过切线的角色。一个数 $g$ 称为凸函数 $f$ 在 $x$ 处的**次梯度**（subgradient），如果

$$
f(y) \ge f(x) + g\,(y - x) \quad \textrm{for all } y,
$$
:eqlabel:`eq_mdl-subgrad`

意思是过 $(x, f(x))$、斜率为 $g$ 的直线，处处落在 $f$ 的图像上或图像之下。$x$ 处全部次梯度的集合是**次微分**（subdifferential） $\partial f(x)$ :cite:`Rockafellar.1970`。在 $f$ 可微的任何一点，$\partial f(x)$ 只含单独一个数 $f'(x)$。在拐角处，它扩展成两侧导数之间的闭区间，对应于 :numref:`fig_mdl-relu-corner` 里那一扇支撑线：

$$
\partial |x|(0) = [-1, 1], \qquad \partial\, \mathrm{ReLU}(0) = [0, 1].
$$

上面自动微分返回的每一个值，都落在对应的区间之内。

![两个拐角与它们的次微分：过 $|x|$ 的原点（左）和过 $\mathrm{ReLU}$（右）的那一扇支撑线，斜率分别跑遍 $\partial|x|(0)$ 与 $\partial\,\mathrm{ReLU}(0)$。离开每个拐角，就只有一条切线，次微分坍缩成普通的导数。](../img/mdl-cal-relu-corner.svg)
:label:`fig_mdl-relu-corner`

贯穿本节的函数直观地说明这个区间从何而来。锐化的软加函数 $\mathrm{softplus}_\beta(x)=\tfrac1\beta s(\beta x)$ 当 $\beta\to\infty$ 时收敛到 $\mathrm{ReLU}(x)$，而它的导数是 $\sigma(\beta x)$（:numref:`fig_mdl-softplus-relu`）。在 $x=\pm0.1$ 处，当 $\beta=4$ 时斜率是 $0.40$ 与 $0.60$，当 $\beta=16$ 时锐化成 $0.17$ 与 $0.83$。次微分 $[0,1]$ 恰好是这些光滑近似在 $\beta\to\infty$ 与 $x\to0$ 同时发生时所趋近的斜率集合。

![把拐角磨平。左：$\mathrm{softplus}_\beta(x)=\frac1\beta\log(1+e^{\beta x})$ 随着 $\beta$ 增大而趋近 $\mathrm{ReLU}$。右：它的斜率 $\sigma(\beta x)$ 变陡，成为从 $0$ 到 $1$ 的阶跃；在 $x=0$ 附近，这些光滑近邻的斜率填满区间 $[0,1]$，也就是 $\mathrm{ReLU}$ 在拐角处的次微分。](../img/mdl-cal-softplus-relu.svg)
:label:`fig_mdl-softplus-relu`

次梯度还给出一个干净的最优性检验。在 :eqref:`eq_mdl-subgrad` 里令 $g=0$，得到对一切 $y$ 有 $f(y)\ge f(x)$，因此点 $x$ 是凸函数 $f$ 的全局极小点，当且仅当

$$
0 \in \partial f(x).
$$
:eqlabel:`eq_mdl-subopt`

等价的两个方向，都从这一行立刻得出。对 $|x|$，隶属关系 $0 \in [-1,1]$ 把原点认证为全局极小值，尽管那里并不存在导数。对照之下，若没有凸性，$f'(x)=0$ 只是必要的（Fermat 引理）：$x^3$ 满足 $f'(0)=0$，却根本没有极小值。

我们在 :numref:`sec_mdl-convexity` 把次梯度推广到多个变量，但有一条警告就该放在这里：与真正的梯度步不同，次梯度步并不保证下降。恰好在 $|x|$ 的极小值处，数 $g = \tfrac12$ 是一个合法的次梯度，然而迈到 $x=-\eta/2$ 实际上增大了 $|x|$。因此次梯度方法靠逐步缩小步长来收敛，而不是靠保证每一步都有进展 :cite:`Nesterov.2018`。

### 网络里的折点（Kinks in a Network）
:label:`subsec_mdl-nonsmooth-training`

神经网络里的每一个折点（kink），都起源于一个简单的凸构件，例如 $|x|$、$\mathrm{ReLU}$ 或合页损失（hinge loss）。在折点处，自动微分从该构件的次微分里挑选一个固定的元素（例如 $\mathrm{ReLU}'(0)=0$），再用链式法则把它穿过周围的复合传播出去。不幸的是，把各块各自合法的次梯度串起来，可能得到一个根本不是复合函数之次梯度的数。最简单的反例，是绕着弯子写出来的恒等函数：

$$
\varphi(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(-x) = x \quad \textrm{for all } x.
$$

因为处处 $\varphi(x)=x$，它在 $0$ 处唯一真正的斜率是 $1$。然而机械地应用链式法则，得到 $\varphi'(x) = \mathrm{ReLU}'(x) + \mathrm{ReLU}'(-x)$，它除了在 $x=0$ 以外处处等于 $1$，而在 $x=0$ 处，约定 $\mathrm{ReLU}'(0)=0$ 给出 $0 + 0 = 0$。让我们验证自动微分确实这样做。

```{.python .input #mdl-single-variable-calculus-why-sgd-shrugs}
#@tab mxnet
# phi(x) = relu(x) - relu(-x) is the identity, so the true slope at 0 is 1
x = mnp.array(0.0)
x.attach_grad()
with autograd.record():
    phi = npx.relu(x) - npx.relu(-x)
phi.backward()
print(f"autograd: phi'(0) = {float(x.grad):.1f}  (true slope: 1.0)")
```

```{.python .input #mdl-single-variable-calculus-why-sgd-shrugs}
#@tab pytorch
# phi(x) = relu(x) - relu(-x) is the identity, so the true slope at 0 is 1
x = torch.tensor(0.0, requires_grad=True)
phi = torch.relu(x) - torch.relu(-x)
phi.backward()
print(f"autograd: phi'(0) = {x.grad.item():.1f}  (true slope: 1.0)")
```

```{.python .input #mdl-single-variable-calculus-why-sgd-shrugs}
#@tab tensorflow
# phi(x) = relu(x) - relu(-x) is the identity, so the true slope at 0 is 1
x = tf.Variable(0.0)
with tf.GradientTape() as t:
    phi = tf.nn.relu(x) - tf.nn.relu(-x)
print(f"autograd: phi'(0) = {t.gradient(phi, x).numpy():.1f}  (true slope: 1.0)")
```

```{.python .input #mdl-single-variable-calculus-why-sgd-shrugs}
#@tab jax
# phi(x) = relu(x) - relu(-x) is the identity, so the true slope at 0 is 1
def phi(x):
    return jax.nn.relu(x) - jax.nn.relu(-x)

print(f"autograd: phi'(0) = {jax.grad(phi)(0.0):.1f}  (true slope: 1.0)")
```

正如所料，自动微分对这个恒等函数报告斜率 $0$。

要触发这样的错误，需要一个预激活（pre-activation）恰好落在 $0$ 上。在精确的实数算术里，当数据和初始权重从连续分布抽出时，这件事在任何一个固定的步上以概率零发生。然而在有限的浮点（floating-point）算术里，精确的零确实出现。:citet:`Bertoin.Bolte.Gerchinovitz.ea.2021` 在一个小型全连接网络（fully connected network）上测量了它有多频繁。我们引用作者 2023 年勘误里的数字（该文 arXiv 版本的修订），它修复了已发表实验中的一个缺陷，并推翻了他们的部分结论。取 $\mathrm{ReLU}'(0)=0$ 与取 $\mathrm{ReLU}'(0)=1$ 的反向传播，在 16 位精度下对每一次初始化（initialization）都至少在一个小批量（minibatch）上给出不同的梯度，在 32 位精度下对略少于一半的初始化如此，在 64 位精度下则一次也没有。

这些差异是否影响训练，是另一个问题，而答案令人放心：实际上几乎完全不影响。在 32 位算术里，一百万个小批量里只有少数几个受到影响，即便在那些小批量上，两个梯度的相对差别也只有大约 $10^{-3}$。在修正后的实验里，$\mathrm{ReLU}'(0)$ 在 $[0,1]$ 里的任何选择都给出实际上相同的训练损失和测试准确率（accuracy）；训练只对 $\mathrm{ReLU}'(0)=10^4$ 这样极端的选择才变差，而批量归一化（batch normalization）和 Adam 甚至把那些也驯服了。因此这个约定确实是各次运行之间微小数值差异的一个真实来源，然而它是无害的。练习 :exref:`ex_mdl-single-variable-calculus-chained-subgradients` 在小尺度上考察这个行为。

本节的一切都只涉及单独一个标量权重。神经网络有成百万个权重一起移动：哪一个联合方向降低损失，曲率在许多维里意味着什么，是 :numref:`sec_mdl-multivariable_calculus` 的主题。

## 小结

导数 $f'(x)$ 是线性近似 $f(x+\epsilon)=f(x)+\epsilon f'(x)+o(\epsilon)$ 的斜率。从这个近似证明出来的和法则、乘积法则与链式法则，让我们能够对由一张很短的初等函数表搭建起来的任何复合求导，例如软加函数的 $s'=\sigma$。要从单点上的斜率走到区间上的保证，我们依靠中值定理以及它的高阶推广拉格朗日余项，后者在 $f^{(n+1)}$ 有界时，把 $n$ 次泰勒多项式的误差界为一个 $|x-x_0|^{n+1}$ 的倍数。

用在 $n=1$ 阶上，拉格朗日余项给出下降引理：若在这一步的区间上 $|f''|\le L$ 且 $f'(x)\neq0$，则每一个满足 $0<\eta<2/L$ 的梯度步都严格降低 $f$。用局部曲率 $f''(x_t)$ 替换全局界 $L$，就得到牛顿步 $-f'/f''$，它在 $f''>0$ 的极小点附近把误差平方，但远离该点时可以发散，哪怕函数严格凸。最后，在凸函数不可微的拐角处，次微分 $\partial f(x)$ 取代导数，而 $0\in\partial f(x)$ 刻画全局极小值；自动微分在每个折点挑选一个元素，虽然把这些选择串起来在浮点里可能产生不出真正的次梯度，对训练的影响却可以忽略。

## 练习

1. **逻辑损失的光滑性。** 下降引理 :eqref:`eq_mdl-descent` 要求曲率上的一个界 $L$。
    1. 用中值定理 :eqref:`eq_mdl-mvt` 证明：若在一个区间上 $|f''| \le L$，则 $f'$ 在那里是 $L$-Lipschitz 的。反过来，由定义 :eqref:`eq_mdl-der_def` 证明：二阶可微且 $f'$ 为 $L$-Lipschitz 的 $f$ 满足 $|f''| \le L$。
    1. 只有一个权重 $w$、输入 $a_i \in \mathbb{R}$、标签 $y_i \in \{-1, 1\}$ 的逻辑回归（logistic regression）最小化

       $$\ell(w) = \frac{1}{n}\sum_{i=1}^{n} \log\bigl(1 + e^{-y_i a_i w}\bigr).$$

       用 $\sigma$ 表出 $\ell''$。找出使 $\ell'$ 在整个 $\mathbb{R}$ 上为 $L$-Lipschitz 的最小 $L$，以及 :eqref:`eq_mdl-descent` 保证从每一个起点都下降的那些步长。
    1. 在 $f$ 仅仅可微、且 $f'$ 在这一步的区间上是 $L$-Lipschitz 的情形下证明下降引理。对 $u=-\eta f'(x)$，令 $\psi(t)=f(x+tu)-f(x)-tf'(x)u-\tfrac L2t^2u^2$。证明 $\psi(0)=0$，且对 $t\in[0,1]$ 有 $\psi'(t)=u\,\bigl(f'(x+tu)-f'(x)\bigr)-Ltu^2\le0$，并由中值定理得出 $\psi(1)\le0$。这是优化对多元函数所用的那条引理的形式。
   :exlabel:`ex_mdl-single-variable-calculus-logistic-smoothness`
1. **熵的极值。** 一枚以概率 $p$ 出现正面的硬币，其二元熵（binary entropy）为

   $$H(p) = -p\log p - (1-p)\log(1-p), \qquad 0 < p < 1.$$

    1. 求 $f(x) = x\log x$ 在 $x \ge 0$ 上的极小值，其中 $f(0) = 0$ 是极限值。为什么极小值不落在边界 $x = 0$？
    1. 证明 $H'(p) = -\log\frac{p}{1-p}$，即 $p$ 的负 logit。找出 $H$ 的驻点，并用二阶导数检验给它分类。
    1. 求 $H'(p)$ 当 $p \to 0$ 时的极限。然后用它的 logit $z$ 给这枚硬币参数化，使 $p = \sigma(z)$，并计算 $\frac{d}{dz}H(\sigma(z))$。在这两种参数化里，哪一种使得 $H$ 的斜率在整个定义域上是 Lipschitz 的，从而 :eqref:`eq_mdl-descent` 为 $-H$ 上的梯度下降、对每一个起点认证一个步长？
1. **退化极小值处的牛顿法。** 对 $p > 1$，函数 $f_p(x) = |x|^p/p$ 是凸的，唯一极小值在 $x = 0$。
    1. 证明 $f_p$ 处处可微，包括在 $0$ 处，且 $f_p'(x) = \operatorname{sign}(x)\,|x|^{p-1}$，并对 $x \neq 0$ 计算 $f_p''(x)$。对哪些 $p$，$f_p''(0)$ 存在，它的值是什么？
    1. 证明牛顿法 :eqref:`eq_mdl-newton` 把每一个 $x_t \neq 0$ 映到 $x_{t+1} = \frac{p-2}{p-1}\,x_t$。对哪些 $p$ 迭代收敛？对 $p = 4$ 它收敛有多快？
    1. :numref:`subsec_mdl-newton` 里局部收敛陈述的哪一条假设对 $p = 4/3$ 失效，哪一条对 $p = 4$ 失效？
    1. 对 $p = 4/3$，阻尼更新 $x_{t+1} = x_t - \alpha f_p'(x_t)/f_p''(x_t)$ 把牛顿步按因子 $\alpha > 0$ 缩短。对哪些 $\alpha$ 它从每一个 $x_0$ 收敛，速率是什么？

    *改编自 MIT 18.01SC 的[第 33 讲习题](https://ocw.mit.edu/courses/18-01sc-single-variable-calculus-fall-2010/resources/mit18_01scf10_ex33prb/)，“$x$ 的立方根”。*
   :exlabel:`ex_mdl-single-variable-calculus-newton-degenerate`
1. [code] **折点处的极小点。** 只有一个权重 $x$、权重衰减（weight decay） $\lambda > 0$、以及单独一个训练样本（其标签乘以输入等于 $1$）的支持向量机（support vector machine）最小化

   $$F(x) = \max(0, 1 - x) + \frac{\lambda}{2}x^2.$$

    1. 由 :eqref:`eq_mdl-subgrad` 计算合页损失 $\max(0, 1-x)$ 在每一个 $x$ 处的次微分。
    1. 把下面这件事当作已知：把一个可微的凸函数 $q$ 加到凸函数 $h$ 上，就是把 $q'$ 加到每一个次梯度上，$\partial(q + h)(x) = q'(x) + \partial h(x)$。用最优性条件 :eqref:`eq_mdl-subopt` 对每一个 $\lambda > 0$ 找出 $F$ 的极小点。对哪些 $\lambda$ 它落在折点上？
    1. 取 $\lambda = 1/2$，从 $x_0 = 0$ 出发把次梯度法 $x_{t+1} = x_t - \eta_t g_t$ 跑 $10^4$ 步，其中当合页写成 $\mathrm{ReLU}(1-x)$ 时，$g_t$ 是自动微分对 $F'(x_t)$ 返回的值。把常数步 $\eta_t = 0.1$ 和 $\eta_t = 0.01$ 与衰减步 $\eta_t = 0.5/\sqrt{t+1}$ 比较。最终到极小点的距离如何依赖于调度（schedule）？
    1. 折点 $\{x = 1\}$ 是单独一个点，从密度（density）抽出的一次抽样以概率零击中它。(b) 与 (c) 对 :numref:`subsec_mdl-nonsmooth-training` 里“训练很少遇到折点”的论证意味着什么？
1. [code] **串起来的次梯度。** 自动微分返回 $\mathrm{ReLU}'(0) = 0$，并把这个值穿过每一个表达式串起来，如 :numref:`subsec_mdl-nonsmooth-training`。
    1. 设 $f_1$ 与 $f_2$ 为凸，$g_1 \in \partial f_1(x)$，$g_2 \in \partial f_2(x)$，且 $c_1, c_2 \ge 0$。由 :eqref:`eq_mdl-subgrad` 证明 $c_1 g_1 + c_2 g_2 \in \partial (c_1 f_1 + c_2 f_2)(x)$。为什么这个论证覆盖不了 $\mathrm{ReLU}(x) - \mathrm{ReLU}(-x)$？
    1. 证明对每一个实数 $c$，

       $$k_c(x) = \mathrm{ReLU}(x) + \mathrm{ReLU}(-x) + c\,\bigl(x - \mathrm{ReLU}(x) + \mathrm{ReLU}(-x)\bigr) = |x|.$$

       预测自动微分对 $k_c'(0)$ 返回的值，并对 $c = 0$、$1$ 和 $5$ 核对这个预测。对哪些 $c$，返回的值是 $|x|$ 在 $0$ 处的次梯度？
    1. 用自动微分给出的导数，在 $\varphi(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(-x)$ 上从 $x_0 = 0.5$ 出发做 $10$ 步梯度下降，一次取 $\eta = 0.125$，一次取 $\eta = 0.1$。每一次运行发生什么？为什么两种步长表现不同？这个差别对 :numref:`subsec_mdl-nonsmooth-training` 里那个概率为零的论证，在浮点算术中意味着什么？
   :exlabel:`ex_mdl-single-variable-calculus-chained-subgradients`
1. **四次下降。** ● $f(x) = x^4/4$ 的极小值是平坦的，因为 $f''(0) = 0$。$f$ 上的梯度下降 :eqref:`eq_mdl-gd-loop` 写成 $x_{t+1} = x_t - \eta x_t^3$。
    1. 利用练习 :exref:`ex_mdl-single-variable-calculus-logistic-smoothness`a，找出使 $f'$ 在 $[-R, R]$ 上为 $L$-Lipschitz 的最小 $L$。对给定的 $\eta$，下降引理 :eqref:`eq_mdl-descent` 覆盖哪些起点 $x_0$？为什么没有任何固定的 $\eta$ 能覆盖全部起点？
    1. 证明：若 $\eta x_0^2 < 2$ 则迭代点收敛到 $0$，若 $\eta x_0^2 > 2$ 则发散。在 $\eta x_0^2 = 2$ 时发生什么？把这个阈值与 (a) 所覆盖的起点比较。
    1. 证明 $1/x_{t+1}^2 = 1/x_t^2 + 2\eta + O(x_t^2)$，并得出 $x_t^2 \approx 1/(x_0^{-2} + 2\eta t)$。对 $\eta = 0.1$、$x_0 = 1$，在 $t = 10$、$100$ 和 $1000$ 处核对这个预测。这个速率与 $x^2$ 上的梯度下降、以及练习 :exref:`ex_mdl-single-variable-calculus-newton-degenerate`b 里 $x^4/4$ 上的牛顿法相比如何？
   :exlabel:`ex_mdl-single-variable-calculus-quartic-descent`
1. [code] **中心差分。** ● 前向差分（forward difference） $D_+f(x)=\frac{f(x+\epsilon)-f(x)}{\epsilon}$ 与中心差分（central difference） $D_0f(x)=\frac{f(x+\epsilon)-f(x-\epsilon)}{2\epsilon}$ 都近似 $f'(x)$。
    1. 用拉格朗日余项 :eqref:`eq_mdl-lagrange` 证明，对某些靠近 $x$ 的 $\xi$、$\xi'$，有 $D_+f(x)-f'(x)=\tfrac12f''(\xi)\,\epsilon$ 与 $D_0f(x)-f'(x)=\tfrac16f'''(\xi')\,\epsilon^2$，其中 $f$ 三次连续可微（$f'''$ 的连续性把两个余项点合成一个）。把 $f(x\pm\epsilon)$ 展开到所需的阶再相减。
    1. 对 $x=4$ 处的 $f(x)=x^2+1701(x-4)^3$，证明两个误差分别是 $\epsilon+1701\epsilon^2$ 与 $1701\epsilon^2$。在 $\epsilon=0.1$ 处它们是 $17.11$ 与 $17.01$，几乎相等。中心差分提高了误差的阶，而这只在 $\epsilon$ 已经很小的时候才有帮助。在哪个 $\epsilon$ 上，中心误差比前向误差小一百倍？

   在浮点里，舍入给 $\epsilon$ 垫了一个下限。:numref:`sec_mdl-chain-rule-graphs` 的梯度检验练习把这个下限与 (a) 的截断误差（truncation error）加以平衡。
   :exlabel:`ex_mdl-single-variable-calculus-central-differences`
1. [code] **越过 $2/L$ 的梯度下降。** ●● 在 $f(x) = x^2$ 上，每一个步长 $\eta > 2/L$ 都发散。在别的函数上，越过这个阈值的梯度下降可以安定成一种振荡，而不是发散 :cite:`Chen.Bruna.2023`，这是稳定性边界（edge of stability）的一维版本 :cite:`Cohen.Kaur.Li.ea.2021`。设 $x^\star$ 是四次连续可微的 $f$ 的一个局部极小点，且 $f''(x^\star) > 0$，并把 :eqref:`eq_mdl-gd-loop` 的一步写成 $T(x) = x - \eta f'(x)$。
    1. 用 :eqref:`eq_mdl-mvt` 证明：若 $\eta < 2/f''(x^\star)$，则从足够靠近 $x^\star$ 出发的迭代点收敛到它。证明：若 $\eta > 2/f''(x^\star)$，则 $x^\star$ 某个邻域里除 $x^\star$ 本身以外的每一个迭代点，下一步都会离 $x^\star$ 更远。
    1. 周期 2 轨道（period-2 orbit）是一对 $a \neq b$，满足 $T(a) = b$ 且 $T(b) = a$。证明对每一条周期 2 轨道，都有一点 $\xi$ 严格介于 $a$ 与 $b$ 之间，使 $f''(\xi) = 2/\eta$。
    1. 令 $\eta = (1 + \delta)\,2/f''(x^\star)$，其中 $\delta > 0$ 很小。把 $T(T(x))$ 在 $x^\star$ 附近展开到三阶，并证明：若

       $$3 f'''(x^\star)^2 - f''(x^\star)\, f''''(x^\star) > 0.$$

       则 $x^\star$ 附近存在一条周期 2 轨道，并且吸引附近的迭代点。导出轨道半宽 $|a - b|/2$ 关于 $\delta$ 的前导阶。
    1. 在双井（double well） $f(x) = \tfrac14 (x^2 - 1)^2$ 上，从 $x_0 = 0.5$ 出发，对每一个步长 $\eta \in [0.9, 1.5]$ 把梯度下降跑 $5000$ 步，并把最后 $100$ 个迭代点对 $\eta$ 作图。把 $\eta = 1$ 附近轨道的半宽与 (c) 比较。把具有稳定周期 2 轨道的 $\eta$ 范围，与 :citet:`Chen.Bruna.2023` 证明几乎每一个 $0 < x_0 < 1$ 都收敛到该轨道的范围 $1 < \eta < \sqrt{4.5} - 1$ 比较。
    1. 由 (c) 预测，取 $\eta = 2.02$ 的梯度下降在 $\log\cosh x$ 上以及在 $x^2/2 + x^4/4$ 上做什么；两者都有 $x^\star = 0$ 与 $f''(x^\star) = 1$。从 $x_0 = 0.01$ 出发把两者都跑 $500$ 步，以确认这些预测。


:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/412)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1088)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1089)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1089)
:end_tab:


<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §34.1]{.kicker}

一元微积分<br>**线性近似 · 微分法则 · 中值定理 · 泰勒余项 · 下降引理 · 牛顿法 · 次梯度**
:::
:::

::: {.slide title="局部斜率的预测与曲率造成的偏离（Local Slope Prediction and Curvature Drift）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **一维逻辑损失基准：** 在 $w = 0$ 处，$\ell(w) = \log(1 + e^{-w}) = s(-w)$ 有 $\ell(0) = \log 2 \approx 0.693147$，斜率 $\ell'(0) = -\tfrac{1}{2}$。
- **一阶预测：** 沿切线迈到 $w = 0.1$，预测 $0.693147 - 0.05 = 0.643147$。
- **二阶曲率缺口：** 真实损失 $\ell(0.1) \approx 0.644397$，相差 $0.001250 = \tfrac{1}{2}\ell''(0)(0.1)^2$（$\ell''(0) = 1/4$）。
:::

::: {.col .fig .big}
@fig:ch34-calc-logistic-curvature-gap
:::
:::
:::

::: {.slide title="放大之后：光滑曲线贴上切线（Zooming In: Smooth Curves Flatten onto Tangents）"}
[几何直观]{.kicker}

::: {.cols .vc}
::: {.col}
- **局部线性：** 把光滑函数 $f(x)$ 在基点 $x_0$ 附近的图像放大，曲线会变平，直到在视觉上与一条直线无从分辨。
- **缩小观察窗口：** 对 $x_0 = 2$ 附近的 $f(x) = \sin(x^x)$，把半宽从 $0.6$ 缩小十倍到 $0.06$，再缩小到 $0.006$，弯曲的图像（实线）就塌到它的切线（虚线）上。
- **优化的核心问题：** 导数是这条极限直线的斜率，而二阶导数度量窗口变宽时曲线弯离它有多快。
:::

::: {.col .fig}
![](../img/mdl-cal-zoom-sequence.svg){width=100%}
:::
:::
:::

::: {.slide title="从割线差商到切线（From Secant Difference Quotients to Tangents）"}
[导数]{.kicker}

::: {.cols .vc}
::: {.col}
- **割线斜率（差商）：** 连接 $(x, f(x))$ 与 $(x+\epsilon, f(x+\epsilon))$ 的直线，斜率为：
  $$\frac{f(x+\epsilon) - f(x)}{\epsilon}$$
- **取极限：** 当 $\epsilon \to 0$ 时，割线转成切线，它的极限斜率定义**导数** $f'(x) = \frac{df}{dx}(x)$。
- **极限存在时：** 我们说 $f$ 在 $x$ 处*可微*；若左右割线极限不一致（如 $x = 0$ 处的 $|x|$），就不存在切线。
:::

::: {.col .fig}
![](../img/mdl-cal-secant-to-tangent.svg){width=100%}
:::
:::
:::

::: {.slide title="为什么有限差分的步长很脆弱（Why Finite-Difference Step Sizes Are Fragile）"}
[数值上的陷阱]{.kicker}

有限差分（finite difference） $(f(x+\epsilon)-f(x))/\epsilon$ 要多小的 $\epsilon$，才能准确地估计 $f'(x)$？并没有普适的阈值，因为高阶项在中等步长上就可以占主导：

::: {.cols .vc}
::: {.col}
- **一个高曲率多项式：** 取 $x = 4$ 处的 $f(x) = x^2 + 1701(x-4)^3$，真实导数是 $f'(4) = 2(4) = 8$。
- **精确的差商：** 展开 $f(4+\epsilon) - f(4) = 8\epsilon + \epsilon^2 + 1701\epsilon^3$，得到割线斜率 $8 + \epsilon + 1701\epsilon^2$。
- **推迟的收敛：** 在 $\epsilon = 0.1$ 处，三次项加上 $17.01$，得到 $25.11$（超过真实斜率的 $3\times$）。自动微分完全避免挑选 $\epsilon$，而是传播精确的导数法则。
:::

::: {.col .fig}
@!single-variable-calculus-differential-calculus-4
:::
:::
:::

::: {.slide title="线性近似与小 o 余项（Linear Approximation and Little-o Remainder）"}
[一阶模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性近似的等价：** $f$ 在 $x$ 处可微且导数为 $f'(x)$，当且仅当 $f(x + \epsilon) = f(x) + \epsilon f'(x) + o(\epsilon)$，其中 $\lim_{\epsilon \to 0} r(\epsilon)/\epsilon = 0$。
- **证明：** 把 $r(\epsilon) = f(x+\epsilon) - f(x) - \epsilon a$ 除以 $\epsilon$，就看出 $r(\epsilon)/\epsilon \to 0 \iff (f(x+\epsilon)-f(x))/\epsilon \to a = f'(x)$。
- **连续性：** $f(x+\epsilon) - f(x) = \epsilon f'(x) + o(\epsilon) \to 0$。
:::

::: {.col .fig .big}
@fig:ch34-calc-little-o-linear
:::
:::
:::

::: {.slide title="初等导数，以及底 e 为何与众不同（Elementary Derivatives and Why Base e Is Special）"}
[微分法则]{.kicker}

::: {.cols .vc}
::: {.col}
- **闭式的基本运算：** 自动微分把每一个损失分解成常数、幂（$nx^{n-1}$）、指数（$e^x$）、对数（$1/x$）以及三角函数。
- **底 $e$ 为何唯一：** 分解 $(a^{x+\epsilon}-a^x)/\epsilon = a^x(a^\epsilon-1)/\epsilon \to (\log a)a^x$，表明 $e$ 是在 $x = 0$ 处具有单位斜率的唯一的底。
:::

::: {.col .fig .big}
@fig:ch34-calc-elementary-rules
:::
:::
:::

::: {.slide title="局部地证明和、积与链式法则（Proving Sum, Product, and Chain Rules Locally）"}
[导数的代数]{.kicker}

::: {.cols .vc}
::: {.col}
- **和法则 $(g+h)' = g' + h'$：** 把线性模型相加，把两个 $o(\epsilon)$ 余项并成 $o(\epsilon)$。
- **乘积法则 $(gh)' = gh' + g'h$：** 把线性模型相乘，角上的项 $\epsilon^2 g'h' = o(\epsilon)$ 消失。
- **链式法则 $(g \circ h)'(x) = g'(h(x))h'(x)$：** 复合把局部斜率相乘：$\Delta g \approx g'(h(x))\Delta h \approx \epsilon g'(h(x))h'(x)$。
:::

::: {.col .fig .big}
@fig:ch34-calc-sum-product-chain
:::
:::
:::

::: {.slide title="反函数、软加函数、sigmoid 与 logit（Inverse Functions, Softplus, Sigmoid, and Logit）"}
[贯穿的例子]{.kicker}

::: {.cols .vc}
::: {.col}
- **软加函数 $\to$ sigmoid：** 对 $s(x) = \log(1 + e^x)$ 求导，得到 $s'(x) = \frac{e^x}{1+e^x} = \frac{1}{1+e^{-x}} = \sigma(x)$。
- **sigmoid 的曲率：** $\sigma'(x) = \sigma(x)(1 - \sigma(x)) \le \tfrac{1}{4}$（在 $x = 0$ 处达到峰值）。
- **logit 反函数（$\sigma^{-1}(p) = \log\frac{p}{1-p}$）：** 由 $g'(y) = 1/f'(g(y))$，得 $\mathrm{logit}'(p) = \frac{1}{p(1-p)}$（在 $p = 1/2$ 处 $= 4$）。
:::

::: {.col .fig .big}
@fig:ch34-calc-softplus-sigmoid-logit
:::
:::
:::

::: {.slide title="二次误差衰减的数值验证（Numerical Verification of Quadratic Error Decay）"}
[实证核对]{.kicker}

对逻辑损失 $\ell(w) = s(-w) = \log(1+e^{-w})$，链式法则给出 $\ell'(0) = -\sigma(0) = -\tfrac{1}{2}$，曲率 $\ell''(0) = \sigma(0)(1-\sigma(0)) = \tfrac{1}{4}$。把 $\epsilon$ 缩小十倍，线性模型的缺口就缩小一百倍：

@!mdl-single-variable-calculus-the-softplus-the-sigmoid-and-the-logit-1

::: {.d2l-note}
比值 $\text{gap}/\epsilon^2$ 收敛到 $\tfrac{1}{2}\ell''(0) = \tfrac{1}{8} = 0.1250$。$\epsilon = 0.1$ 处轻微的不符 $0.1249$，来自四阶泰勒项 $-\epsilon^4/192$。
:::
:::

::: {.slide title="Fermat 引理与中值定理（Fermat's Lemma and the Mean Value Theorem）"}
[从点到区间]{.kicker}

要从逐点的导数推断函数在整个区间 $[a, b]$ 上的行为，微积分依靠 Fermat 引理与中值定理（MVT）：

::: {.cols .vc}
::: {.col}
- **Fermat 引理：** 若 $f$ 在内点 $\xi$ 取得局部极值并且在那里可微，左右差商符号相反，迫使 $f'(\xi) = 0$。
- **中值定理：** 若 $f$ 在 $[a,b]$ 上连续、在 $(a,b)$ 上可微，减去割线弦再应用 Rolle 定理，就得到一个内点 $\xi \in (a,b)$，那里的切线与弦平行：
  $$f'(\xi) = \frac{f(b) - f(a)}{b - a}$$
- **内部处处可微是本质的：** 在 $[-1,1]$ 上，$|x|$ 有一条水平弦（$|-1|=|1|$），却没有任何一点的斜率为 $0$。
:::

::: {.col .fig}
![](../img/mdl-cal-mvt.svg){width=100%}
:::
:::
:::

::: {.slide title="中值定理的推论与一维梯度下降（Consequences of MVT and 1D Gradient Descent）"}
[一阶优化]{.kicker}

::: {.cols .vc}
::: {.col}
- **中值定理给出的区间保证：** 因为 $f(x_2) - f(x_1) = f'(\xi)(x_2 - x_1)$，区间上 $f' > 0$ 意味着 $f$ 严格递增，$f' < 0$ 意味着严格递减，而 $f'$ 的符号跨过 $x_0$ 从 $-$ 变到 $+$，就认证一个严格局部极小值。
- **一维梯度下降更新：** 以学习率 $\eta > 0$ 朝斜率的反方向迈步 $\epsilon = -\eta f'(x_t)$，得到：
  $$x_{t+1} = x_t - \eta\, f'(x_t)$$
- **一阶下降与越过：** 线性模型预测 $f(x - \eta f'(x)) - f(x) \approx -\eta f'(x)^2 < 0$，但直线忽略曲率，过大的 $\eta$ 会越过山谷。
:::

::: {.col .fig}
![](../img/mdl-cal-gd-step.svg){width=100%}
:::
:::
:::

::: {.slide title="二次碗上的五种步长区间（Five Step-Size Regimes on a Quadratic Bowl）"}
[稳定性阈值]{.kicker}

::: {.cols .vc}
::: {.col}
在 $f(x) = x^2$ 上，$f'(x) = 2x$，曲率 $f''(x) \equiv 2$，梯度下降服从精确的递推 $x_{t+1} = (1 - 2\eta)x_t = (1 - 2\eta)^{t+1}x_0$，收敛当且仅当 $|1 - 2\eta| < 1$（$0 < \eta < 1 = 2/f''$）：

- **$0 < \eta < \tfrac{1}{2}$（谨慎的单调）：** 在 $\eta = 0.05$ 处，迭代点沿着碗的一侧爬下（$x_{10} = 0.349$）。
- **$\eta = \tfrac{1}{2} = 1/f''$（精确的一步）：** 立刻落在 $x_1 = 0$。
- **$\tfrac{1}{2} < \eta < 1$（阻尼振荡）：** 在 $\eta = 0.9$ 处，迭代点跳过山谷并衰减（$x_{10} = 0.107$）。
- **$\eta = 1 = 2/f''$ 与 $\eta > 1$：** 在 $\eta = 1$ 处，迭代点永远在 $\pm x_0$ 之间弹跳；在 $\eta = 1.1$ 处，它们爆炸（$x_{10} = +6.19$）。
:::

::: {.col .fig}
@!single-variable-calculus-gradient-descent
:::
:::
:::

::: {.slide title="曲率与二阶导数检验（Curvature and the Second-Derivative Test）"}
[二阶几何]{.kicker}

::: {.cols .vc}
::: {.col}
- **二阶导数 $f'' = \frac{d^2 f}{dx^2}$：** 度量斜率 $f'$ 的变化率。
- **严格局部极小值（$f'(x_0)=0, f''(x_0)>0$）：** 因为 $\lim_{\epsilon \to 0} f'(x_0+\epsilon)/\epsilon > 0$，斜率 $f'$ 在 $x_0$ 左侧紧邻处为负、右侧紧邻处为正；由中值定理，$f$ 降进 $x_0$ 再从它升起（顶行：碗）。
- **严格局部极大值（$f'(x_0)=0, f''(x_0)<0$）：** 斜率 $f'$ 从 $+$ 变到 $-$（中行：圆顶）。
- **没有结论的平坦情形（$f''(x_0)=0$）：** 在 $x_0 = 0$ 处，$x^3$（拐点）、$x^4$（极小值）与 $-x^4$（极大值）都有 $f'(0) = f''(0) = 0$（底行）。
:::

::: {.col .fig}
![](../img/mdl-cal-second-derivative-1d.svg){width=100%}
:::
:::
:::

::: {.slide title="高阶局部模型：泰勒多项式（Higher-Order Local Models: Taylor Polynomials）"}
[泰勒展开]{.kicker}

::: {.cols .vc}
::: {.col}
- **在 $x_0$ 处匹配 $n$ 阶导数：** 值与前 $n$ 阶导数都在 $x_0$ 处与 $f$ 一致的唯一 $n$ 次多项式，就是**泰勒多项式**：
  $$P_n(x) = \sum_{i=0}^{n} \frac{f^{(i)}(x_0)}{i!}(x - x_0)^i$$
- **切线（$P_1$）与最好的抛物线（$P_2$）：** 对 $\sin x$，$P_2(x) = \sin x_0 + \cos x_0(x-x_0) - \tfrac{1}{2}\sin x_0(x-x_0)^2$ 在比 $P_1$ 宽得多的窗口上贴住弯曲。
- **$x_0 = 0$ 处的软加函数：** 因为 $s'''(0) = 0$ 且 $s^{(4)}(0) = -\tfrac{1}{8}$，$P_4(x) = \log 2 + \tfrac{x}{2} + \tfrac{x^2}{8} - \tfrac{x^4}{192}$，与 $s(0.5)$ 相符到 $5 \times 10^{-6}$。
:::

::: {.col .fig}
![](../img/mdl-cal-best-parabola.svg){width=100%}
:::
:::
:::

::: {.slide title="拉格朗日余项：经由 Rolle 定理的精确误差（Lagrange Remainder: Exact Error via Rolle's Theorem）"}
[误差界]{.kicker}

::: {.cols .vc}
::: {.col}
- **精确的拉格朗日余项：** 对 $(n+1)$ 次可微的 $f$，$f(x) = P_n(x) + \frac{f^{(n+1)}(\xi)}{(n+1)!}(x - x_0)^{n+1}$，其中 $\xi$ 严格介于 $x_0$ 与 $x$ 之间。
- **裂项相消的证明：** 让 $G(t)$ 里的基点 $t$ 变动，再应用 Rolle 定理（$G'(\xi) = 0$），乘积法则使相邻项抵消。
- **核心特例：** $n = 0$ 就是中值定理；$n = 1$ 给出 $f(x_0) + f'(x_0)u + \tfrac{1}{2}f''(\xi)u^2$。
:::

::: {.col .fig .big}
@fig:ch34-calc-lagrange-remainder
:::
:::
:::

::: {.slide title="在双对数坐标上验证泰勒余项的缩放（Verifying Taylor Remainder Scaling on Log-Log Axes）"}
[准确度的阶]{.kicker}

当 $|f^{(n+1)}|$ 在 $x_0$ 附近有界时，$P_n$ 在 $|x - x_0| \le h$ 上的最坏误差按 $O(h^{n+1})$ 缩放，因此把窗口 $h$ 减半，误差就除以 $2^{n+1}$（$P_1$ 除以 $4$，$P_2$ 除以 $8$，$P_3$ 除以 $16$）：

::: {.cols .vc}
::: {.col}
- **在 $x_0 = 0$ 附近检验 $e^x$：** 这里 $P_n(x) = \sum_{k=0}^n x^k/k!$，且 $|e^x - P_n(x)| = \frac{e^\xi |x|^{n+1}}{(n+1)!}$。
- **逐次减半的比值：** 在窗口 $h \in \{0.4, 0.2, 0.1, 0.05\}$ 上，相邻误差的比值趋近 $2^{n+1} = 4, 8, 16$。
- **双对数斜率：** 在双对数坐标上，$\log(\text{error}) \approx (n+1)\log h + c$ 画成斜率为 $2$、$3$ 和 $4$ 的直线。

@!single-variable-calculus-taylor-error-rate[out=1]
:::

::: {.col .narrow}
@!single-variable-calculus-taylor-error-rate[out=2]
:::
:::
:::

::: {.slide title="解析函数与光滑函数：级数何时失效（Analytic vs. Smooth Functions: When Series Fail）"}
[解析性的陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **无穷级数何时收敛到 $f$：** 对 $e^x$，$|R_n(x)| \le \frac{e^{|x|}|x|^{n+1}}{(n+1)!}$ $\to$ $0$，当 $n \to \infty$ 时对每一个 $x \in \mathbb{R}$ 都如此，因为阶乘超过幂，这就证明 $e^x = \sum_{n=0}^\infty x^n/n!$。
- **光滑（$C^\infty$）并不蕴含解析：** 平坦山谷函数 $f(x) = e^{-1/x^2}$（$f(0) = 0$）处处无穷次可微，然而对每一个 $n \ge 0$ 都有 $f^{(n)}(0) = 0$。
- **为什么优化使用有限的 $P_n$：** 它在 $0$ 处的泰勒级数恒等于 $0$，只在 $x = 0$ 处与 $f$ 相符。因此一切优化证明都使用有限的 $P_1$ 或 $P_2$，配上精确的拉格朗日余项 $R_n$。
:::

::: {.col .fig}
![](../img/mdl-cal-smooth-not-analytic.svg){width=100%}
:::
:::
:::

::: {.slide title="下降引理与安全步长（The Descent Lemma and Safe Step Sizes）"}
[优化保证]{.kicker}

把 $n = 1$ 的拉格朗日余项用上去，就把曲率上的界 $L$（$|f''| \le L$，或 $L$-Lipschitz 梯度 $|f'(u)-f'(v)| \le L|u-v|$）转化成梯度下降有保证的安全步长：

::: {.cols .vc}
::: {.col}
- **二次上界天花板：** 因为 $f''(\xi) \le L$，任何一步 $u$ 都满足 $f(x+u) \le f(x) + f'(x)u + \tfrac{L}{2}u^2$。
- **代入 $u = -\eta f'(x)$：**
  $$f\bigl(x - \eta f'(x)\bigr) \le f(x) - \eta\Bigl(1 - \frac{L\eta}{2}\Bigr)f'(x)^2$$
- **安全范围与最优步长：** 只要 $0 < \eta < 2/L$ 且 $f'(x) \ne 0$，损失就严格下降。有保证的下降在 $\eta = 1/L$（天花板抛物线的顶点）处达到最大，下降量至少为 $f'(x)^2/(2L)$。
- **逻辑损失的核对：** 因为 $\ell''(w) \le \tfrac{1}{4} = L$，每一个 $\eta < 8$ 都全局安全，而 $\eta = 1/L = 4$ 是最优的。
:::

::: {.col .fig}
![](../img/mdl-cal-descent-lemma.svg){width=100%}
:::
:::
:::

::: {.slide title="牛顿法：跳到抛物线的极小点（Newton's Method: Jumping to the Parabola Minimum）"}
[二阶优化]{.kicker}

::: {.cols .vc}
::: {.col}
- **用局部曲率 $f''(x_t)$ 而不是全局的 $L$：** 拟合局部泰勒抛物线 $q(x) = f(x_t) + f'(x_t)(x-x_t) + \tfrac{1}{2}f''(x_t)(x-x_t)^2$。
- **在 $f''(x_t) > 0$ 时极小化 $q(x)$：** 令 $q'(x) = f'(x_t) + f''(x_t)(x-x_t) = 0$，得到**牛顿更新**：
  $$x_{t+1} = x_t - \frac{f'(x_t)}{f''(x_t)}$$
- **$x^\star$ 附近的二次收敛：** 把 $0 = f'(x^\star)$ 在 $x_t$ 附近展开到一阶并配上拉格朗日余项，得到误差递推 $e_{t+1} = \frac{f'''(\xi_t)}{2f''(x_t)}e_t^2$，每一步把误差平方。
:::

::: {.col .fig}
![](../img/mdl-cal-newton-step.svg){width=100%}
:::
:::
:::

::: {.slide title="牛顿法的二次收敛与远处的发散（Newton's Quadratic Convergence vs. Far-Out Divergence）"}
[吸引盆]{.kicker}

在 $f''(x^\star) > 0$ 的极小点附近，牛顿法每一步把正确数字的位数加倍——但远离 $x^\star$ 时，很小的局部曲率使抛物线几乎变平，并把迭代点甩出吸引盆：

@!mdl-single-variable-calculus-newton-s-method

::: {.d2l-note .warn}
在严格凸函数 $f(x) = x\arctan x - \tfrac{1}{2}\log(1+x^2)$ 上，其中 $f'(x)=\arctan x$、$f''(x)=1/(1+x^2)$，牛顿法从 $x_0 = 1.3$ 收敛，但从 $x_0 = 1.4$（$|x_0| \gtrsim 1.39$）剧烈发散，除非这一步被**阻尼**。
:::
:::

::: {.slide title="不可微的拐角与次微分（Nondifferentiable Corners and Subdifferentials）"}
[非光滑微积分]{.kicker}

::: {.cols .vc}
::: {.col}
- **不一致的单侧斜率：** 在 $x = 0$ 处，$|x|$ 有 $f'_-(0) = -1$ 与 $f'_+(0) = +1$，而 $\mathrm{ReLU}(x) = \max(0, x)$ 有 $f'_-(0) = 0$ 与 $f'_+(0) = +1$。
- **凸次梯度：** 斜率 $g$ 是凸函数 $f$ 在 $x$ 处的**次梯度**，如果它的直线对一切 $y$ 都从下方支撑图像：
  $$f(y) \ge f(x) + g\,(y - x)$$
- **次微分 $\partial f(x)$：** 在拐角处，支撑斜率构成区间 $[f'_-(x), f'_+(x)]$，因此 $\partial |x|(0) = [-1, 1]$，$\partial\,\mathrm{ReLU}(0) = [0, 1]$。
- **凸最优性：** 点 $x^\star$ 是凸函数 $f$ 的全局极小值，当且仅当 $0 \in \partial f(x^\star)$。
:::

::: {.col .fig}
![](../img/mdl-cal-relu-corner.svg){width=100%}
:::
:::
:::

::: {.slide title="磨平 ReLU 解释次微分区间（Smoothing ReLU Explains the Subdifferential Interval）"}
[极限斜率]{.kicker}

::: {.cols .vc}
::: {.col}
- **锐化的软加近似：** 光滑函数 $\mathrm{softplus}_\beta(x) = \frac{1}{\beta}\log(1 + e^{\beta x})$ 当 $\beta \to \infty$ 时一致收敛到 $\mathrm{ReLU}(x)$。
- **斜率在折点附近填满 $[0, 1]$：** 它的导数是 $\sigma(\beta x)$，在原点附近一个宽度为 $O(1/\beta)$ 的窗口上，从 $0$ 平滑地过渡到 $1$。
- **框架在 $x = 0$ 处的约定：** 在精确的拐角 $x = 0$ 处，框架按约定从 $\partial f(0)$ 返回一个固定的值：

@!single-variable-calculus-one-sided
:::

::: {.col .fig}
![](../img/mdl-cal-softplus-relu.svg){width=100%}
:::
:::
:::

::: {.slide title="浮点里串起来的次梯度的古怪之处（Chained Subgradient Quirks in Floating Point）"}
[折点处的自动微分]{.kicker}

把固定的次梯度约定穿过一张复合图串起来，可能得到一个并不是复合函数之合法次梯度的数：

- **用两个折点写出来的恒等函数：** 对 $\varphi(x) = \mathrm{ReLU}(x) - \mathrm{ReLU}(-x) = x$，真正的导数处处是 $1$，然而在 $x = 0$ 处，以 $\mathrm{ReLU}'(0) = 0$ 做机械的串接返回 $0 + 0 = 0$：

@!mdl-single-variable-calculus-why-sgd-shrugs

::: {.d2l-note}
**为什么 SGD 训练不受影响（Bertoin 等人，2021，按其 2023 年勘误修正）：** 要触发这个不符，需要一个预激活恰好落在 $0.0$ 上。在 32 位的 `float32` 算术里，把 $\mathrm{ReLU}'(0)$ 在 $[0, 1]$ 内改变，每一百万个小批量里只改变少数几个上的梯度，幅度 $\sim 10^{-3}$，训练与测试准确率则相同。
:::
:::

::: {.slide title="概念检查：一元微积分（Concept Check: Single-Variable Calculus）"}
[复习与练习]{.kicker}

用泰勒余项、下降引理和次微分的定义，做出下面三个问题：

1. **泰勒误差的缩放：** 对一个四阶导数有界的光滑函数，当把 $h$ 按因子 $3$ 截短时，三次泰勒多项式 $P_3(x)$ 在 $|x - x_0| \le h$ 上的最坏误差按什么因子缩小？
2. **安全学习率：** 假设损失 $\ell(w)$ 处处满足 $|\ell''(w)| \le L = 10$。下降引理保证哪些步长 $\eta$ 降低 $\ell$，哪一个 $\eta$ 使有保证的单步下降最大？
3. **次梯度最优性：** 对 $F(x) = |x| + \frac{1}{2}(x - 1)^2$，用 $\partial F(0) = \partial|x|(0) + (0 - 1)$ 检查 $x = 0$ 是否为全局极小点。

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 由拉格朗日余项，$|R_3(x)| \le \frac{\max|f^{(4)}|}{4!}h^4$，因此把 $h$ 除以 $3$，误差界缩小 $3^4 = 81$ 倍。
2. 每一个步长 $0 < \eta < 2/L = 0.2$ 都保证降低 $\ell$，而 $\eta^\star = 1/L = 0.1$ 使有保证的下降 $\ell'(w)^2 / (2L) = \ell'(w)^2 / 20$ 达到最大。
3. 在 $x = 0$ 处，$\partial F(0) = [-1, 1] - 1 = [-2, 0]$。因为 $0 \in [-2, 0]$，最优性条件 $0 \in \partial F(0)$ 成立，$x = 0$ 是唯一的全局极小点。
:::
:::

::: {.slide title="小结：一元微积分的工具箱（Summary: Single-Variable Calculus Toolkit）"}
[要点]{.kicker}

| 概念 / 定理 | 数学表述 | 在深度学习与优化中的角色 |
| :--- | :--- | :--- |
| **线性近似** | $f(x+\epsilon) = f(x) + \epsilon f'(x) + o(\epsilon)$ | 局部斜率模型；证明和、积与链式法则 |
| **软加函数与 sigmoid** | $s(x)=\log(1+e^x)$，$s'=\sigma$，$s''=\sigma(1-\sigma) \le \tfrac{1}{4}$ | $\mathrm{ReLU}$ 的光滑对应物；二元逻辑损失的曲率 |
| **中值定理** | 对某个 $\xi \in (a,b)$，$f'(\xi) = \frac{f(b)-f(a)}{b-a}$ | 把逐点导数与区间上的单调性联系起来 |
| **泰勒多项式与拉格朗日余项 $R_n$** | $f(x) = \sum_{i=0}^n \frac{f^{(i)}(x_0)}{i!}(x-x_0)^i + \frac{f^{(n+1)}(\xi)}{(n+1)!}(x-x_0)^{n+1}$ | 量化 $n$ 次局部模型的 $O(h^{n+1})$ 截断误差 |
| **下降引理** | $f(x-\eta f'(x)) \le f(x) - \eta(1 - \frac{L\eta}{2})f'(x)^2$ | 认证安全学习率 $0 < \eta < 2/L$ 以及最优的 $\eta = 1/L$ |
| **牛顿法** | $x_{t+1} = x_t - f'(x_t)/f''(x_t)$，$e_{t+1} \approx \frac{f'''(x^\star)}{2f''(x^\star)}e_t^2$ | 极小化局部抛物线 $P_2$；局部二次收敛 |
| **次微分** | $\partial f(x) = \{g : f(y) \ge f(x) + g(y-x)\ \forall y\}$ | 处理 $\mathrm{ReLU}$ 与 $\|x\|$ 的折点；全局极小值当且仅当 $0 \in \partial f(x)$ |
:::

