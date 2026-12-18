# 积分学（Integral Calculus）
:label:`sec_mdl-integral_calculus`

前面的章节使用连续随机变量，却没有问它们的概率是怎么算出来的。我们用密度（density）描述正态分布（:numref:`subsec_normal_distribution_and_squared_loss`），把期望（expectation）损失写成对这份密度的平均，并把两者都当作已知。本节我们问：如何把一个连续铺在一个区间上的量加起来。

标准正态分布，那条熟悉的钟形曲线，说明为什么连续求和需要小心。标准正态随机变量 $Z$ 的密度是 $p(z)=e^{-z^2/2}/\sqrt{2\pi}$。在 $z=0$ 处曲线达到高度 $p(0)\approx 0.40$，然而落在零上的概率是 $P(Z=0)=0$，对每一个其他的单点也一样。另一方面，区间确实携带概率：$P(-1\le Z\le 1)\approx 0.68$。几何上，这个数是 $p$ 在 $-1$ 与 $1$ 之间下方的面积，而 $1/\sqrt{2\pi}$ 是使曲线下方总面积等于 $1$ 的那个常数。$\sqrt{2\pi}$ 从哪里来，我们又如何算出 $0.68$？

这些问题远远超出钟形曲线。连续变量上的每一个概率和每一个期望损失，都是这种面积。通过随机抽样来训练模型，正如变分自编码器与策略梯度方法所做的，也要求把这样一块面积对一个模型参数求导。

我们的策略很简单：把面积切成薄片，把它们的面积加起来，再让薄片缩到零。这个极限就是积分（integral）。微积分基本定理（fundamental theorem of calculus）于是用微分的逆来代替这种无穷加法，大多数积分一行就解决。它解决不了钟形曲线，其归一化常数 $\sqrt{2\pi}$ 需要绕到二维。三个结果锚定本节：微积分基本定理 :eqref:`eq_mdl-ftc`，多元换元（change of variables）公式 :eqref:`eq_mdl-change_var_nd`，以及高斯积分（Gaussian integral） :eqref:`eq_mdl-gaussian-integral`。若你手头已有一年级的微积分，可以略读到 :numref:`subsec_mdl-improper-integrals`。把积分对一个参数求导，建立在所有这些工具上，并在 :numref:`sec_mdl-expectation-gradients` 有它自己的一节。我们略去测度论（measure theory）与勒贝格积分（Lebesgue integral），把有兴趣的读者指向 :numref:`sec_mdl-calculus-further-reading`。
```{.python .input #integral-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #integral-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #integral-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #integral-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 定积分（The Definite Integral）

### 黎曼和（Riemann Sums）

概率密度给出单位长度上的概率，因此在宽度为 $\epsilon$ 的短区间上，概率大约是密度乘以宽度。在更长的区间上，我们把它切成薄片，在每一片上把高度乘以宽度，再把结果加起来。这个想法没有什么是密度专有的：同一套做法对任何函数都有效。

让我们从一个可以用手算完的情形开始。取 $[0,1]$ 上的 $f(x)=x^2$，并把区间分成 $N$ 片等宽 $\epsilon=1/N$ 的薄片。在第 $i$ 片 $[i/N,(i+1)/N]$ 上，我们用一个矩形近似面积，它的高度是 $f$ 在左端点的值 $(i/N)^2$。把全部 $N$ 个矩形加起来，得到

$$
\sum_{i=0}^{N-1}\frac1N\Bigl(\frac iN\Bigr)^2
=\frac{1}{N^3}\sum_{i=0}^{N-1}i^2
=\frac{(N-1)N(2N-1)}{6N^3}
=\frac13-\frac1{2N}+\frac1{6N^2},
$$

其中中间一步用了经典恒等式 $\sum_{i=0}^{N-1}i^2=(N-1)N(2N-1)/6$。随着 $N$ 增长，矩形和收敛到 $\tfrac13$，偏离极限大约 $\tfrac1{2N}$，这是关于片宽 $\epsilon$ 的一阶误差。

辅助函数 `left_sum` 对任何函数 $f$ 实现这条**左端点法则**（left-endpoint rule）：把 $[a,b]$ 分成宽度为 $\epsilon$ 的薄片，并在每一片的左端求值 $f$，如 :numref:`fig_mdl-riemann` 所示。我们将对本节的每一个网格和都用 `left_sum`，从对 $x^2$ 的一次快速检查开始。
```{.python .input #mdl-integral-calculus-riemann-sums-1}
def left_sum(f, a, b, eps):
    """Left-endpoint Riemann sum of f on [a, b] with slices of width eps."""
    x = a + eps * np.arange(round((b - a) / eps))   # left ends of the slices
    return float(np.sum(eps * f(x)))

for N in [10, 100, 1000]:
    print(f'N={N:<5} left sum={left_sum(lambda x: x**2, 0, 1, 1 / N):.6f}  '
          f'formula={1/3 - 1/(2*N) + 1/(6*N**2):.6f}')
```

数值和与闭式公式在每一个印出的数位上相符。

**定义。** 这个构造不要求等宽的薄片，也不要求左端点。更一般地，一个*划分*（partition） $P:a=x_0<x_1<\cdots<x_N=b$ 把 $[a,b]$ 切成子区间，一个*标记*（tag） $\xi_i\in[x_{i-1},x_i]$ 在每一片内部挑一个样本点，而*细度*（mesh） $\|P\|=\max_i(x_i-x_{i-1})$ 度量最宽那一片的宽度。有界函数 $f$ 在 $[a,b]$ 上**黎曼可积**（Riemann integrable），如果存在单独一个数 $I$，使得当细度缩到零时，每一个带标记的和都趋近它，无论标记如何选取：

$$
\int_a^b f(x)\,dx = I = \lim_{\|P\|\to0}\sum_{i=1}^N f(\xi_i)(x_i-x_{i-1}).
$$
:eqlabel:`eq_mdl-riemann`

简言之，定积分是薄片和在薄片变得任意薄时的共同极限。上面的手算确立 $\int_0^1x^2\,dx=\tfrac13$。$[a,b]$ 上的每一个连续函数都是黎曼可积的，每一个只有有限个跳跃不连续点的有界函数也是 :cite:`Rudin.1976`。某些病态的有界函数，例如有理数的指示函数，没有黎曼积分；勒贝格积分（:numref:`sec_mdl-calculus-further-reading`）把积分推广到它们，并在黎曼积分存在时与它一致。

两条初等性质直接从定义得出，并将支撑下面的证明。第一，积分是**单调**的：若在 $[a,b]$ 上处处 $f\le g$，则 $f$ 的每一个带标记的和都不大于 $g$ 的对应和，取极限保持不等式，给出 $\int_a^b f\,dx\le\int_a^b g\,dx$。第二，它在子区间上**可加**：对任何 $a\le b\le c$，有 $\int_a^c f\,dx=\int_a^b f\,dx+\int_b^c f\,dx$，因为任何包含点 $b$ 的划分都干净地分成 $[a,b]$ 的一个划分与 $[b,c]$ 的一个划分。

**贯穿例子。** 在到达高斯积分之前，我们将把一个具体例子带过本节：

$$
\int_0^2\frac{x}{1+x^2}\,dx=\tfrac12\log5\approx 0.80472.
$$

一旦我们建立求值法则 :eqref:`eq_mdl-ftc-eval`，就会看到它的值为什么是 $\tfrac12\log5$。:numref:`fig_mdl-riemann` 在三种片宽下画出这条曲线下方的左端点矩形。

![$f(x)=x/(1+x^2)$ 在 $[0,2]$ 上、片宽 $\epsilon=0.5$、$0.2$ 与 $0.05$ 的左端点矩形。每一片取 $f$ 在其左端点的高度，矩形和在 $\epsilon\to0$ 时趋近面积 $\tfrac12\log 5$。](../img/mdl-cal-riemann.svg)
:label:`fig_mdl-riemann`

左和收敛到 $\tfrac12\log5$ 有多快？对 $[0,1]$ 上的 $x^2$，误差是 $\tfrac1{2N}=\tfrac\epsilon2$。若一阶收敛是典型的，把薄片变薄十倍就应当把误差缩小十倍。让我们把误差与 $0.2\,\epsilon$ 并排印出来检查。
```{.python .input #integral-riemann-converge}
f = lambda x: x / (1 + x**2)
truth = math.log(5) / 2
for eps in [1e-1, 1e-2, 1e-3, 1e-4]:
    s = left_sum(f, 0, 2, eps)
    print(f'eps={eps:.0e}  sum={s:.6f}  truth-sum={truth - s:.2e}  '
          f'0.2*eps={0.2 * eps:.0e}')
print(f'truth = (1/2) log 5 = {truth:.6f}')
```

每当 $\epsilon$ 缩小十倍，误差也缩小十倍，而且每一个和都低于真值。常数 $0.2$ 恰好是 $f(2)-f(0)=0.4$ 的一半。这不是巧合，微积分基本定理一到位，我们就推导它背后的公式。

### 有符号面积（Signed Area）

水平轴下方的矩形有负的高度 $f(\xi_i)<0$，并以负号进入黎曼和。因此积分度量*有符号*面积：$f<0$ 的区域作负贡献，如 $\int_0^1(-1)\,dx=-1$。按约定，从右向左积分也把结果取负，$\int_b^a f\,dx=-\int_a^b f\,dx$。这个约定保证可加性无论 $a$、$b$、$c$ 如何排序都成立。:numref:`fig_mdl-signed-area` 在一条曲线上说明两种约定。

![有符号面积。轴上方的叶计为正，轴下方的叶计为负，因此 $\int_a^b f$ 把阴影区域连同它们的符号加总；反转积分限从右向左走过同一块面积，并把总和取负。](../img/mdl-cal-signed-area.svg)
:label:`fig_mdl-signed-area`

## 微积分基本定理（The Fundamental Theorem）

### 定理（The Theorem）

把薄片加起来对 $x^2$ 给出 $\tfrac13$，只是因为 $\sum i^2$ 碰巧有闭式。对我们的贯穿例子，左和是 $\sum_i\epsilon\cdot i\epsilon/(1+i^2\epsilon^2)$，没有任何代数恒等式能把它坍缩。我们需要一种完全不把薄片加起来就能求积分的办法。

突破来自把上限当作变量。固定一个基点 $a$，并定义**至此的面积函数**

$$
F(x) = \int_a^x f(y)\,dy,
$$
:eqlabel:`eq_mdl-area-fn`

它记录从 $a$ 累积到 $x$ 的有符号面积。这一个函数编码 $f$ 的每一个定积分：由可加性，任何区间 $[x_1,x_2]$ 上的面积不过是两块累积面积之差，

$$
\int_{x_1}^{x_2} f(x)\,dx = F(x_2) - F(x_1),
$$

如 :numref:`fig_mdl-area-subtract` 所示。因此找到 $F$ 就解决了整个问题。

![$f$ 从 $x_1$ 到 $x_2$ 下方的面积，是从基点 $a$（图的左缘）累积的两块面积之差：$\int_{x_1}^{x_2} f\,dx=\int_a^{x_2} f\,dx-\int_a^{x_1} f\,dx$。](../img/mdl-cal-sub-area.svg)
:label:`fig_mdl-area-subtract`

当我们把 $x$ 略向右拨动时，$F$ 如何变化？:numref:`fig_mdl-ftc-sliver` 把累积到 $x$ 的面积，与移到 $x+\epsilon$ 所加上的宽度为 $\epsilon$ 的细条并排画出。那条细条几乎是高度为 $f(x)$ 的矩形，因此 $F(x+\epsilon)-F(x)\approx\epsilon f(x)$。除以 $\epsilon$，提示 $F'(x)=f(x)$。

![$f(y)=y/(1+y^2)$ 下方、从 $a=0$ 到 $x=1.2$ 的至此面积 $F(x)$（浅色），以及移到 $x+\epsilon$ 所加上的细条（深色）。细条接近高度为 $f(x)$ 的虚线矩形，因此 $F(x+\epsilon)-F(x)\approx\epsilon f(x)$。](../img/mdl-cal-ftc-sliver.svg)
:label:`fig_mdl-ftc-sliver`

**定理（微积分基本定理）。** *设 $f$ 在 $[a,b]$ 上黎曼可积，设 $F(x)=\int_a^x f(y)\,dy$，并设 $f$ 在一点 $x\in(a,b)$ 处连续。则 $F$ 在 $x$ 处可微，并且*

$$
\frac{dF}{dx}(x) = f(x).
$$
:eqlabel:`eq_mdl-ftc`

*用话说，面积累积的速率等于曲线当前的高度。*

**证明。** 把 $x$ 拨动 $\epsilon>0$，看所加的面积。由 :eqref:`eq_mdl-area-fn` 与可加性，改变是单独一条细片，

$$
F(x+\epsilon) - F(x) = \int_x^{x+\epsilon} f(y)\,dy .
$$

设 $m_\epsilon = \inf_{[x,x+\epsilon]} f$ 与 $M_\epsilon = \sup_{[x,x+\epsilon]} f$ 是 $f$ 在这条细片上最紧的常数界；两者都有限，因为可积函数有界。由于在整个 $[x,x+\epsilon]$ 上 $m_\epsilon\le f\le M_\epsilon$，积分的单调性把细片的面积夹在两个宽度为 $\epsilon$ 的矩形之间：

$$
\epsilon\, m_\epsilon
\ \le\ F(x+\epsilon) - F(x)\ \le\
\epsilon\, M_\epsilon .
$$

现在通除以 $\epsilon$。因为 $f$ 在 $x$ 处连续，对任何 $\delta>0$，整个区间 $[x,x+\epsilon]$ 最终落在 $|f(y)-f(x)|<\delta$ 的区域之内。因此当 $\epsilon \to 0$ 时，$m_\epsilon$ 与 $M_\epsilon$ 都收敛到 $f(x)$，夹逼迫使 $\lim_{\epsilon\to 0}\frac{F(x+\epsilon)-F(x)}{\epsilon}=f(x)$。当 $\epsilon<0$ 时，细片位于 $x$ 的左侧，同样的界成立，两次变号在差商里相消。那个极限就是 $F'(x)$。$\blacksquare$

注意证明只用了单调性与可加性，也就是我们从定义读出的两条性质。定理把求面积的问题变成求一个**原函数**（antiderivative）的问题，即满足 $G'=f$ 的函数 $G$，我们常常可以直接从 :numref:`sec_mdl-derivative_table` 的导数表上读出来。任何一个原函数都经由**求值法则**给出定积分：*若 $f$ 在 $[a,b]$ 上连续，并且在整个 $[a,b]$ 上 $G'=f$，则*

$$
\int_a^b f(x)\,dx = G(b) - G(a).
$$
:eqlabel:`eq_mdl-ftc-eval`

为什么任何原函数都行，而不只是 $F$？因为 $F$ 与 $G$ 在 $(a,b)$ 上共享同一个导数 $f$，因此它们的差 $G-F$ 的导数为零，由中值定理（mean value theorem）（:numref:`sec_mdl-mvt`）必须是常数。那个可加常数在 $G(b)-G(a)=F(b)-F(a)=\int_a^b f\,dx$ 里相消。

“在整个 $[a,b]$ 上”这个要求是本质的。因为 $(-1/x)'=x^{-2}$，盲目应用法则给出 $\int_{-1}^1x^{-2}\,dx=[-1/x]_{-1}^1=-2$，对一个严格为正的被积函数给出负的答案。法则在这里不适用，因为 $G'=f$ 在 $x=0$ 处垮掉，两个函数在那里都没有定义；事实上这个积分发散（:numref:`subsec_mdl-improper-integrals`）。

倒过来读，每一条导数公式都变成一条积分：$(y^3)'=3y^2$ 给出 $\int_0^1y^2\,dy=\tfrac13$，一片都不用加，而 $(e^t)'=e^t$ 给出 $\int_0^xe^t\,dt=e^x-1$。对我们的贯穿例子，试 $G(x)=\tfrac12\log(1+x^2)$。由链式法则（chain rule），$G'(x)=\tfrac12\cdot\frac{2x}{1+x^2}=\frac{x}{1+x^2}$，因此

$$
\int_0^2\frac{x}{1+x^2}\,dx=G(2)-G(0)=\tfrac12\log5-\tfrac12\log1=\tfrac12\log5,
$$

确认了我们的黎曼和正在趋近的那个极限。

**左法则的误差。** 求值法则也解释左和误差里的常数 $0.2$ 从何而来。在从 $x_i$ 开始的那一片上，一阶展开给出 $f(x)\approx f(x_i)+f'(x_i)(x-x_i)$。在 $[x_i,x_i+\epsilon]$ 上积分，表明这一片的真面积超出它的矩形 $\epsilon f(x_i)$ 大约 $\tfrac{\epsilon^2}2f'(x_i)$。把这些三角形的超出对所有薄片求和，得到 $\tfrac\epsilon2$ 乘以 $f'$ 的一个左和，它近似 $\tfrac\epsilon2\int_a^bf'\,dx=\tfrac\epsilon2(f(b)-f(a))$。关于 $\epsilon$ 的一阶，

$$
\text{left sum}-\int_a^b f(x)\,dx\approx\frac\epsilon2\bigl(f(a)-f(b)\bigr).
$$

对 $[0,1]$ 上的 $x^2$，这给出 $-\tfrac\epsilon2=-\tfrac1{2N}$，与我们用手找到的领头误差项相符。对贯穿例子，$f(0)=0$ 与 $f(2)=0.4$ 给出 $-0.2\,\epsilon$。这个估计是数值分析而不是纯粹的微积分，然而它解释了本节另外三个实验里的剩余误差，并作为 :numref:`subsec_mdl-monte-carlo` 里评判随机抽样的基线。

微积分基本定理实际上告诉我们的比 $\int_0^2f=G(2)-G(0)$ 更多：至此的面积函数 $F(x)$ 在每一个 $x$ 处都必须等于 $G(x)-G(0)$。让我们把 $F$ 算成穿过 $[0,2]$ 的累积左和，并在每一个网格点上与 $G(x)-G(0)$ 比较。两者不会相符到机器精度，因为 $[0,x]$ 上的左和携带偏差 $\tfrac\epsilon2\bigl(f(0)-f(x)\bigr)$。这个偏差在 $f$ 达到峰值处最大，即 $x=1$、$f(1)=\tfrac12$ 处，因此整个区间上的最大偏差应当是 $\tfrac\epsilon4$。
```{.python .input #integral-ftc-check}
G = lambda x: np.log(1 + x**2) / 2             # antiderivative of f
for eps in [1e-2, 1e-3, 1e-4]:
    x = eps * np.arange(round(2 / eps))        # left ends of the slices of [0, 2]
    F = np.cumsum(eps * f(x))                  # F[k]: left sum on [0, x_k + eps]
    gap = np.abs(F - (G(x + eps) - G(0))).max()
    print(f'eps={eps:.0e}  max over x of |F(x) - (G(x) - G(0))| = {gap:.2e}')
```

在每一种片宽下，最大偏差都是 $\tfrac\epsilon4$，正如所预测的。累积和在整个区间上跟踪原函数，而不只是在右端点 $x=2$ 处。

### 反常积分（Improper Integrals）
:label:`subsec_mdl-improper-integrals`

正态、指数以及许多其他概率密度生活在无界区域上，而 :eqref:`eq_mdl-riemann` 只在有限区间 $[a,b]$ 上定义积分。我们用建造它的同一方式推广定义：取极限。$[a,\infty)$ 上的**反常积分**（improper integral）是

$$
\int_a^\infty f(x)\,dx = \lim_{b\to\infty}\int_a^b f(x)\,dx ,
$$
:eqlabel:`eq_mdl-improper`

即在 $b$ 很大的极限下，累积到 $b$ 的面积。若这个极限存在且有限，积分*收敛*；否则它*发散*。要在整条实线上积分，我们在任何一个方便的点把 $\int_{-\infty}^\infty f\,dx$ 分成两个单侧反常积分，并且*两者*都必须独立收敛。对称极限不够：对每一个 $b$ 都有 $\int_{-b}^b x\,dx=0$，然而 $\int_0^\infty x\,dx=\infty$，因此 $\int_{-\infty}^\infty
x\,dx$ 不存在。

幂律 $x^{-s}$（指数 $s>0$）是判断一条尾是否衰减得足够快、从而围出有限面积的标准基准。在 $[1,b]$ 上应用求值法则并取 $b\to\infty$，给出

$$
\begin{aligned}
\int_1^b x^{-s}\,dx &= \frac{b^{1-s}-1}{1-s} \\
&\xrightarrow{\ b\to\infty\ }
\begin{cases} \dfrac{1}{s-1}, & s>1\ \text{(converges)},\\[1ex] \infty, & s\le 1\ \text{(diverges)}.\end{cases}
\end{aligned}
$$

（在 $s=1$ 处这个表达式读作 $0/0$；定积分是 $\log b$，它是该公式在 $s\to 1$ 时的极限，并随 $b\to\infty$ 发散。）因此 $\int_1^\infty x^{-2}\,dx=1$，而 $\int_1^\infty x^{-1}\,dx=\infty$：有限面积与无限面积的分界线恰好在 $s=1$。

幂律是典范的**重尾**（heavy-tailed）分布（:numref:`sec_mdl-random_variables`，那里也考察重尾如何影响平均）。对尾部 $p(x)\propto x^{-s}$ 的密度，归一化常数只在 $s>1$ 时有限，而均值——把同一判据用到 $x\cdot x^{-s}=x^{1-s}$ 上——只在 $s>2$ 时有限。

同一个极限装置处理在端点处炸开的被积函数：$\int_0^1 f\,dx=\lim_{a\to0^+}\int_a^1 f\,dx$。对幂律 $x^{-s}$，条件反过来：

$$
\int_0^1x^{-s}\,dx=\lim_{a\to0^+}\frac{1-a^{1-s}}{1-s}=\frac1{1-s}\quad\text{for } s<1,
$$

而对 $s\ge1$ 积分发散。例如在 $s=\tfrac12$ 处，$x^{-1/2}$ 在 $0$ 处冲向无穷，然而它下方的面积只有 $2$。在无穷远处，幂律必须比 $1/x$ 下降得更快才有有限面积；在零附近，它必须比 $1/x$ 增长得更慢。

当我们数值地近似一个反常积分时，两种不同的误差进入：我们在有限的 $b$ 处截断区域，并且我们把有限宽度 $\epsilon$ 的薄片加起来。对 $\int_0^\infty e^{-x}\,dx = 1$，我们可以把两者分开。下面我们把精确的部分积分 $\int_0^b e^{-x}\,dx = 1-e^{-b}$（来自原函数 $-e^{-x}$）与 $\epsilon = 10^{-3}$ 的左和并排印出。
```{.python .input #integral-improper}
for b in [1, 2, 5, 10, 20]:
    left = left_sum(lambda x: np.exp(-x), 0, b, 1e-3)
    print(f'b={b:<3}  left sum={left:.6f}  exact 1-e^-b={1 - math.exp(-b):.6f}')
```

精确的部分积分迅速收敛到 $1$：停在 $b$ 处的*截断误差*（truncation error）是 $e^{-b}$，到 $b=20$ 已经低于小数点后第六位。然而左和稳定在 $1.0005$ 附近，而不是 $1$。那个剩余是*离散化误差*（discretization error），即我们的左法则偏差 $\tfrac{\epsilon}{2}\bigl(f(0)-f(b)\bigr)\to\tfrac{\epsilon}{2}=0.0005$。到领头阶，两种误差只是相加：把 $b$ 推得更高去掉截断误差，而缩小 $\epsilon$ 去掉离散化误差。

### 分部积分（Integration by Parts）
:label:`subsec_mdl-integration-by-parts`

每一条微分法则，经由求值法则读出来，都给出一条相配的积分法则。乘积法则变成分部积分。

对 $[a,b]$ 上连续可微的函数 $u$ 与 $v$，

$$
\int_a^b u(x)\,v'(x)\,dx
= \Bigl[\,u(x)\,v(x)\,\Bigr]_a^b - \int_a^b u'(x)\,v(x)\,dx ,
$$
:eqlabel:`eq_mdl-parts`

其中 $[\,h(x)\,]_a^b$ 是 $h(b)-h(a)$ 的简写。证明只有一行：由乘积法则，$uv$ 是 $u'v + uv'$ 的一个原函数，因此 :eqref:`eq_mdl-ftc-eval` 给出 $\int_a^b (u'v + uv')\,dx = [\,u(x)v(x)\,]_a^b$，从两边减去 $\int_a^b u'v\,dx$ 就得到 :eqref:`eq_mdl-parts`。

这条公式所做的，是把一个导数从一个因子挪到另一个因子上，代价是一个边界项。每当新的被积函数 $u'v$ 比 $uv'$ 更简单，它就划算。取 $u(x)=x$ 与 $v'(x)=e^{-x}$（于是 $u'=1$、$v=-e^{-x}$），在 $[0,b]$ 上应用 :eqref:`eq_mdl-parts`，再令 $b\to\infty$，给出

$$
\int_0^\infty x\,e^{-x}\,dx
= \Bigl[\,-x\,e^{-x}\,\Bigr]_0^\infty + \int_0^\infty e^{-x}\,dx
= 0 + 1 = 1 .
$$

边界项消失，因为 $x e^{-x}\to 0$ 在两个端点都成立，留下我们刚刚求过的那个反常积分。这个积分是指数分布的均值（:numref:`sec_mdl-distributions`）。

因为期望是乘积的积分，概率与机器学习里反复出现的一个技巧，是把导数从一个难处理的因子上挪走，挪到一个好处理的因子上。钟形曲线把这项技术展示得最干净。考虑未归一化的钟形权重 $w(z)=e^{-z^2/2}$，它满足 $w'(z)=-z\,w(z)$。设 $g$ 连续可微，并且当 $z\to\pm\infty$ 时 $g(z)w(z)\to0$，再设下面两个积分收敛。在 $[-a,b]$ 上分部积分，然后分别取 $a\to\infty$ 与 $b\to\infty$，得到

$$
\int_{-\infty}^{\infty}g'(z)\,w(z)\,dz
=\Bigl[\,g(z)\,w(z)\,\Bigr]_{-\infty}^{\infty}-\int_{-\infty}^{\infty}g(z)\,w'(z)\,dz
=\int_{-\infty}^{\infty}z\,g(z)\,w(z)\,dz .
$$
:eqlabel:`eq_mdl-stein-1d`

在钟形权重下，乘以 $z$ 与对 $g$ 求导效果相同。对每一个多项式 $g$，两条假设都成立。取 $g(z)=z$ 给出 $\int z^2 w\,dz=\int w\,dz$：在钟形权重下 $z^2$ 的均值是 $1$，无论归一化常数 $\int w\,dz$ 最终是什么（我们将在 :eqref:`eq_mdl-normal-normalizer` 里证明它是 $\sqrt{2\pi}$）。取 $g(z)=z^3$ 给出 $\int z^4 w\,dz=3\int z^2 w\,dz=3\int w\,dz$，因此 $z^4$ 的均值是 $3$。一旦把 $w$ 归一化成标准正态密度 $p=w/\sqrt{2\pi}$，这就变成 $\mathbb{E}[g'(Z)]=\mathbb{E}[Z\,g(Z)]$，称为标准正态的 Stein 恒等式。把导数从一个未知因子挪到一个已知因子上，也是得分匹配（score matching）背后的关键一步（:numref:`sec_mdl-score-matching-diffusion-flow`，:cite:`Hyvarinen.2005`）。在 $\mathbb{R}^d$ 里，对应的法则挪动的是散度（divergence）而不是一维导数；:numref:`sec_mdl-dyn-vector-calculus` 在它们第一次被需要的地方介绍散度、拉普拉斯算子以及那条多元恒等式。

### 换元（Substitution）

把链式法则经由求值法则倒过来读，就得到换元法则。设 $u$ 在 $[a,b]$ 上连续可微，$f$ 在一个包含 $u([a,b])$ 的区间上连续，原函数为 $G$。由链式法则，$(G\circ u)'(x)=f(u(x))\,u'(x)$，因此

$$
\int_a^b f(u(x))\,u'(x)\,dx=\int_a^b (G\circ u)'(x)\,dx=G(u(b))-G(u(a))=\int_{u(a)}^{u(b)}f(y)\,dy .
$$

从右向左读，这就是**换元公式**

$$
\int_{u(a)}^{u(b)} f(y)\,dy = \int_a^b f(u(x))\,\frac{du}{dx}\,dx .
$$
:eqlabel:`eq_mdl-change_var`

用话说，关于 $y$ 的积分可以改写成关于 $x$ 的积分，只要我们把被积函数乘上局部拉伸因子 $du/dx$。注意 $u$ 甚至不必单调。

单独一条薄片就把拉伸因子说清楚。把 $[a,b]$ 划分成宽度为 $\epsilon$ 的薄片。映射 $u$ 把位于 $x$ 的那一片带到位于 $y=u(x)$、宽度大约为 $\epsilon\,u'(x)$ 的一片，那里曲线的高度是 $f(y)=f(u(x))$。因此它的面积是 $f(u(x))\,u'(x)\,\epsilon$，也就是 $x$ 积分所加的那个量（:numref:`fig_mdl-rect-transform`）。

![换元 $y=u(x)$ 下的一条细片。左：$x$ 一侧（公式的右端），位于 $x$、宽度为 $\epsilon$、高度为 $f(u(x))$ 的细片。右：$y$ 一侧，它的像，宽度为 $\epsilon\,u'(x)$、高度相同。要使两块面积相等，需要因子 $du/dx$。](../img/mdl-cal-rect-trans.svg)
:label:`fig_mdl-rect-transform`

实践中，换元靠的是在被积函数里认出模式 $f(u(x))\,u'(x)$。在 $\int_0^1 x\,e^{-x^2}\,dx$ 里，令 $u(x)=x^2$，于是 $u'(x)=2x$：被积函数是 $\tfrac12 e^{-u(x)}u'(x)$，并且

$$
\int_0^1x\,e^{-x^2}\,dx=\frac12\int_0^1e^{-y}\,dy=\frac{1-e^{-1}}2\approx 0.316 .
$$

这里因子 $x$ 提供了换元所需要的 $u'(x)$。去掉那个 $x$，我们剩下 $\int e^{-x^2}\,dx$，它没有初等原函数，正是钟形曲线归一化常数 $1/\sqrt{2\pi}$ 背后的那个积分。要在 :eqref:`eq_mdl-gaussian-integral` 里求它，我们将通过走到二维并改用极坐标来获得那个缺失的因子。

## 多重积分（Multiple Integrals）

从这里起，我们不加证明地引用两条标准定理，都来自 :cite:`Folland.1999`：Fubini 定理，以及多元换元公式。

### 二重积分与 Fubini 定理（Double Integrals and Fubini's Theorem）

因为我们通向 $\int e^{-x^2}\,dx$ 的路线经过二维，我们先把积分从区间推广到平面区域。考虑正方形 $[-2,2]^2$ 上的二维钟形曲面 $f(x,y)=e^{-x^2-y^2}$，它在底平面上方围出一块体积。我们近似这块体积的方式与近似面积一样：用 $\epsilon\times\epsilon$ 的正方形铺满底面，在每个正方形上立起高度为 $f$ 的柱，再把柱的体积加起来（:numref:`fig_mdl-bell-surface`）。对矩形 $R=[a,b]\times[c,d]$ 上的函数 $f$，这些盒子和在 $\epsilon\to0$ 时的极限是**二重积分**（double integral） $\iint_R f(x,y)\,dx\,dy$，即曲面下方的有符号体积。

![正方形 $[-2,2]^2$ 上的钟形曲面 $z=e^{-x^2-y^2}$。用 $\epsilon\times\epsilon$ 的正方形（$\epsilon=0.5$）铺满底面，并在每一个上放一个高度为 $f$ 的盒子，近似曲面下方的体积；固定 $x$ 处高亮的那一列盒子，对应 Fubini 定理里的一个内层和。](../img/mdl-cal-bell-surface.svg)
:label:`fig_mdl-bell-surface`

如何用我们的一维工具计算这样一块体积？任何有限和都可以按我们喜欢的任何顺序加总。把网格正方形按 $i$ 沿 $x$、$j$ 沿 $y$ 编号，我们可以一列一列地把盒子加起来（:numref:`fig_mdl-sum-order`）：

$$
\sum_{i,j}\epsilon^2 f(a+\epsilon i,c+\epsilon j)
=\sum_i \epsilon\Bigl(\sum_j \epsilon\, f(a+\epsilon i,c+\epsilon j)\Bigr).
$$

内层和是对 $\int_c^d f(a+\epsilon i,y)\,dy$ 的左端点近似，即曲面在 $x=a+\epsilon i$ 处的截面面积（:numref:`fig_mdl-bell-surface` 里高亮的那一列），外层和则把那块切片面积对 $x$ 积分。

![把角点为 $(a,c)$、按 $i$ 沿 $x$、$j$ 沿 $y$ 编号的 $\epsilon\times\epsilon$ 格子加总。(1) 在固定的 $i$ 处，对 $j$ 把每一列加起来。(2) 从左到右把列的总和加起来。重排一个有限和不改变任何东西；这个离散事实支撑着累次积分。](../img/mdl-cal-sum-order.svg)
:label:`fig_mdl-sum-order`

重排一个有限网格和是初等的，但要保证等式在极限 $\epsilon\to0$ 下仍然成立，需要一条定理和一个条件。**Fubini 定理**说，若 $f$ 在 $R$ 上**绝对可积**（absolutely integrable），即 $\iint_R|f(x,y)|\,dx\,dy<\infty$，则二重积分等于任何一个累次积分：

$$
\iint_R f(x,y)\,dx\,dy
= \int_c^{d}\!\left(\int_a^{b} f(x,y)\,dx\right)dy
= \int_a^{b}\!\left(\int_c^{d} f(x,y)\,dy\right)dx .
$$
:eqlabel:`eq_mdl-fubini`

用几何的话说，一块体积可以沿任何一个方向一片一片地计算。当 $f\ge0$ 时，同一条等式根本不需要可积性检查，允许三边都等于 $+\infty$（*Tonelli 定理*）。因此概率密度、平方损失以及其他非负被积函数不需要验证；然而对有符号的被积函数，我们必须先检查 $\iint|f|<\infty$。每当我们从一个联合密度里边缘化掉一个变量，或把一个期望与另一个积分交换，Fubini 定理就在起作用。

最常见的特例是乘积被积函数 $f(x,y)=g(x)h(y)$。因为 $g(x)$ 关于 $y$ 是常数，它直接从内层积分里提出来，$\int_c^d g(x)h(y)\,dy=g(x)\int_c^d h(y)\,dy$，留下

$$
\iint_R g(x)\,h(y)\,dx\,dy=\int_a^b g(x)\,dx\int_c^d h(y)\,dy .
$$
:eqlabel:`eq_mdl-fubini-product`

乘积被积函数按因子逐个积分。关键的是，二维钟形恰好这样分解，$e^{-x^2-y^2}=e^{-x^2}e^{-y^2}$，而下面我们对高斯积分的求值就建立在这个观察上。

绝对可积这个假设不是形式。考虑 $[0,1]^2$ 上的 $f(x,y)=(x^2-y^2)/(x^2+y^2)^2$。一次快速的微分表明 $\partial_y\bigl(y/(x^2+y^2)\bigr)=f(x,y)$，因此求值法则给出：对 $x>0$，$\int_0^1 f(x,y)\,dy=\frac1{1+x^2}$，再对 $x$ 积分得到 $\int_0^1\frac{dx}{1+x^2}=\arctan 1=\frac\pi4$。然而 $f(x,y)=-f(y,x)$，因此按相反的顺序积分给出 $-\frac\pi4$。两种顺序不一致，因为 $\iint|f|=\infty$：在原点附近，$|f|$ 像距离平方的倒数那样增长，它的总体积发散。

当区域 $D$ 不是矩形时，$\int_D f(\mathbf x)\,d\mathbf x$ 由*零延拓*定义：在 $D$ 外把 $f$ 设为 $0$，再在任何一个包含 $D$ 的矩形上积分。

### 高维换元（Change of Variables in Many Dimensions）

一维拉伸因子 $du/dx$ 自然地推广到更高维，而线性映射已经显示出它必须采取的形式。线性映射把每一块面积或体积按它的行列式（determinant）的绝对值缩放（:numref:`sec_mdl-linear-maps`），而行列式的符号只跟踪定向。例如，映射 $\boldsymbol\phi(u,v)=(au,bv)$（$a,b>0$）的行列式是 $ab$，并把单位圆盘（面积 $\pi$）拉伸成椭圆 $x^2/a^2+y^2/b^2\le1$，因此它的面积是 $\pi ab$。

局部地，光滑的非线性映射看起来像线性的，它的雅可比矩阵（Jacobian）充当线性近似；体积缩放因子只是逐点变化。设 $\Omega\subseteq\mathbb{R}^n$ 开，并设 $\boldsymbol{\phi}:\Omega\to\mathbb{R}^n$ 是映到其像上的一个 C^1 微分同胚 **$C^1$-diffeomorphism**：$\boldsymbol{\phi}$ 连续可微且单射，并且它的雅可比矩阵 $\mathbf J_{\boldsymbol\phi}$（:numref:`sec_mdl-matrix-calculus` 里偏导数的矩阵）在 $\Omega$ 上处处满足 $\det\mathbf J_{\boldsymbol\phi}(\mathbf{x})\neq 0$。单射防止映射把空间折叠到自身上，非零行列式防止它把一个区域压扁到更低的维数。在这些条件下，对任何绝对可积的 $f$，

$$
\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y}
= \int_{\Omega} f(\boldsymbol{\phi}(\mathbf{x}))\,
  \bigl|\det \mathbf J_{\boldsymbol\phi}(\mathbf{x})\bigr|\,d\mathbf{x}.
$$
:eqlabel:`eq_mdl-change_var_nd`

位于 $\mathbf x$、体积为 $d\mathbf x$ 的无穷小立方体，映到位于 $\mathbf y=\boldsymbol\phi(\mathbf x)$、体积为 $|\det\mathbf J_{\boldsymbol\phi}(\mathbf x)|\,d\mathbf x$ 的无穷小平行六面体，雅可比行列式按这份局部扭曲调整被积函数。:numref:`fig_mdl-cov-jacobian` 把一维与二维的图并排放在一起。

![左：一维换元把长度为 $\epsilon$ 的线段按 $u'(x)$ 缩放。右：在二维，线性映射 $\boldsymbol\phi$ 把单位正方形送到一个平行四边形，其面积是体积因子 $|\det\mathbf J_{\boldsymbol\phi}|$。](../img/mdl-cal-cov-jacobian.svg)
:label:`fig_mdl-cov-jacobian`

为什么 :eqref:`eq_mdl-change_var_nd` 带的是绝对值 $|\det\mathbf J_{\boldsymbol\phi}|$，而不是 $\det\mathbf J_{\boldsymbol\phi}$？因为左端在一个无定向的集合上积分，而不是在有序的端点之间。在一维，积分限的顺序携带符号：若 $u$ 递减，:eqref:`eq_mdl-change_var` 里的积分限反向，同时 $u'<0$，因此两个负号相消，我们可以等价地用 $|u'|$ 在像区间上积分。$\mathbb R^n$ 里的区域没有自然的顺序，因此只有这种不带符号的形式能够推广。

当 $f$ 是概率密度时，:eqref:`eq_mdl-change_var_nd` 告诉我们密度在光滑可逆映射下如何变换，这正是归一化流计算其输出密度的方式（:numref:`sec_mdl-joint-distributions`）。

### 高斯积分（The Gaussian Integral）

钟形曲线的归一化常数 $1/\sqrt{2\pi}$ 来自一维积分 $\int_{-\infty}^\infty e^{-x^2}\,dx$。这里微积分基本定理给不出闭式：原函数当然存在，因为 $e^{-x^2}$ 连续，但它是一个本质上全新的函数，不能用初等函数写出来。令人惊讶的是，整条实线上的积分仍然可以通过绕到二维、以闭式求出来。论证分三步，是本节最漂亮的计算。（归一化之后，原函数是**误差函数**（error function） $\operatorname{erf}(x)=\frac2{\sqrt\pi}\int_0^x
e^{-t^2}\,dt$，由我们即将证明的结果，它在 $x\to\infty$ 时趋于 $1$；标准库以 `math.erf` 提供它。）

**一、平方并分解。** 在正方形 $[-b,b]^2$ 上，乘积法则 :eqref:`eq_mdl-fubini-product` 给出 $\iint_{[-b,b]^2}e^{-x^2-y^2}\,dx\,dy=\bigl(\int_{-b}^b e^{-x^2}\,dx\bigr)^2$。两边令 $b\to\infty$，得到

$$
\left(\int_{-\infty}^{\infty} e^{-x^2}\,dx\right)^{\!2}
= \lim_{b\to\infty}\iint_{[-b,b]^2} e^{-x^2-y^2}\,dx\,dy
= \iint_{\mathbb R^2} e^{-x^2-y^2}\,dx\,dy .
$$
:eqlabel:`eq_mdl-gauss-square`

我们的一维积分的平方，不过是二维钟形下方的体积，而那张曲面关于原点旋转对称。

**二、极坐标。** 旋转对称邀请极坐标 $\boldsymbol{\phi}(r,\theta)=(r\cos\theta, r\sin\theta)$，定义在开集 $\Omega=(0,\infty)\times(0,2\pi)$ 上，那里映射是单射。它的雅可比行列式是

$$
\bigl|\det \mathbf J_{\boldsymbol\phi}\bigr|
= \left|\det\begin{bmatrix}\cos\theta & -r\sin\theta\\ \sin\theta & r\cos\theta\end{bmatrix}\right|
= r(\cos^2\theta + \sin^2\theta) = r .
$$

几何上，径向边为 $dr$、弧长为 $r\,d\theta$ 的极坐标格子，面积大约是 $r\,dr\,d\theta$（:numref:`fig_mdl-polar-cell`），反映离原点更远的格子更宽。关键的是，这个因子 $r$ 补上了我们换元例子 $\int_0^1 x\,e^{-x^2}\,dx$ 里缺失的因子 $x$。

![一张极坐标网格，其中一格涂了阴影：径向边 $dr$ 与弧边 $r\,d\theta$，面积大约是 $r\,dr\,d\theta$。改用极坐标把被积函数乘上 $|\det\mathbf J_{\boldsymbol\phi}|=r$。](../img/mdl-cal-polar-cell.svg)
:label:`fig_mdl-polar-cell`

**三、积分。** 应用 :eqref:`eq_mdl-change_var_nd`，并使用 $r e^{-r^2}$ 的原函数 $-\tfrac12 e^{-r^2}$，我们得到

$$
\iint_{\mathbb{R}^2} e^{-x^2-y^2}\,dx\,dy
= \int_0^{2\pi}\!\!\int_0^\infty r\,e^{-r^2}\,dr\,d\theta
= 2\pi\cdot\frac12 = \pi .
$$

对 :eqref:`eq_mdl-gauss-square` 取正的平方根，给出

$$
\int_{-\infty}^{\infty} e^{-x^2}\,dx = \sqrt{\pi} .
$$
:eqlabel:`eq_mdl-gaussian-integral`

因此 $e^{-x^2}$ 下方的总面积是 $\sqrt\pi\approx 1.7725$。

三个技术要点使这个论证完全严格。第一，因为被积函数非负，扩大的正方形上的积分与扩大的圆盘上的积分收敛到同一个极限：每一个圆盘都装进某个正方形，每一个正方形都装进某个圆盘，因此增长区域的形状无关紧要。第二，极坐标映射略去非负射线 $\theta=0$，它的面积为零，对积分没有贡献。第三，我们在有界矩形 $(0,b)\times(0,2\pi)$ 上应用换元，那里被积函数有界且连续，然后再令 $b\to\infty$。

标准正态的归一化常数现在由一次换元得出。在 :eqref:`eq_mdl-change_var` 里令 $z=\sqrt2\,x$，给出

$$
\int_{-\infty}^{\infty}e^{-z^2/2}\,dz=\sqrt2\int_{-\infty}^{\infty}e^{-x^2}\,dx=\sqrt{2\pi}.
$$
:eqlabel:`eq_mdl-normal-normalizer`

把钟形 $e^{-z^2/2}$ 除以 $\sqrt{2\pi}\approx 2.5066$，把它的总面积缩放到 $1$，这就是标准正态密度里那个常数的来处。

让我们数值地检查第一步：扩大的正方形 $[-b,b]^2$ 真的耗尽平面并收敛到 $\pi$ 吗？下面的代码在 $\epsilon=0.01$ 处计算 $[-b,b]^2$ 上的二维网格和，并与精确的正方形体积 $\bigl(\int_{-b}^b e^{-x^2}\,dx\bigr)^2=\pi\operatorname{erf}(b)^2$ 以及极限值 $\pi$ 并排。
```{.python .input #integral-gaussian}
eps = 0.01
for b in [1, 2, 3, 6]:
    g = -b + eps * np.arange(round(2 * b / eps))    # left ends of the slices
    x, y = np.meshgrid(g, g, indexing='ij')
    grid = np.sum(eps**2 * np.exp(-x**2 - y**2))
    print(f'b={b}  grid sum={grid:.6f}  pi*erf(b)^2={math.pi * math.erf(b)**2:.6f}'
          f'  pi={math.pi:.6f}')
```

网格和紧贴 $\pi\operatorname{erf}(b)^2$ 并爬向 $\pi$；到 $b=3$，正方形外面剩下的体积只有大约 $10^{-4}$。在 $\epsilon=0.01$ 处相符到四位或更多小数，有一个简单的解释：对对称区间上的偶被积函数，左法则的一阶偏差 $\tfrac\epsilon2\bigl(f(-b)-f(b)\bigr)$ 恒等于零。

现在我们也能计算标准正态概率 $P(-1\le Z\le1)\approx0.68$。换元 $z=\sqrt2\,t$ 把 $p(z)=e^{-z^2/2}/\sqrt{2\pi}$ 下方的面积变成一个误差函数：

$$
P(-1\le Z\le1)=\frac{1}{\sqrt{2\pi}}\int_{-1}^1e^{-z^2/2}\,dz
=\frac{1}{\sqrt\pi}\int_{-1/\sqrt2}^{1/\sqrt2}e^{-t^2}\,dt
=\operatorname{erf}\bigl(1/\sqrt2\bigr)\approx 0.683 .
$$

关于钟形曲线的两个问题现在都有了答案，而 $p(0)\approx 0.40$ 同时 $P(Z=0)=0$ 这个表面上的悖论消失了：密度度量的是单位长度上的概率，而单个点是长度为 $0$ 的区间。

开篇的一个问题仍然开放。通过随机抽样训练模型，需要知道当密度的一个参数移动时，这种面积如何变化，为此我们需要对积分求导。

## 小结

定积分是薄片之和的极限，度量曲线下方的有符号面积。微积分基本定理用求原函数代替那个极限：因为至此的面积函数满足 $F'=f$，任何一个原函数 $G$ 都给出 $\int_a^b f\,dx=G(b)-G(a)$。分部积分与换元，是乘积法则与链式法则倒过来读。在多维，Fubini 定理把体积积分化成累次的一维积分，换元的拉伸因子变成 $|\det\mathbf J_{\boldsymbol\phi}|$，即局部的体积扭曲；与极坐标合在一起，这给出 $\int_{-\infty}^\infty e^{-x^2}\,dx=\sqrt\pi$，以及标准正态的归一化常数 $\sqrt{2\pi}$。

## 练习

1. **作为累积面积的激活。** 设 $H$ 是单位阶跃，对 $t>0$ 有 $H(t)=1$，对 $t\le 0$ 有 $H(t)=0$。设 $\phi(t)=e^{-t^2/2}/\sqrt{2\pi}$ 是标准高斯密度，$\Phi(x)=\int_{-\infty}^x \phi(t)\,dt$ 是它的分布函数。
    1. 证明 $\int_{-\infty}^{x} H(t)\,dt=\mathrm{ReLU}(x)$。微积分基本定理 :eqref:`eq_mdl-ftc` 的哪一条假设在 $x=0$ 处失败？那里积分的单侧导数是什么？
    1. 写出 $\Phi(x)=\Phi(0)+\int_0^x \phi(t)\,dt$，从而得出 $\Phi'=\phi$。然后换元 $t=\sqrt2\,s$，证明 $\Phi(x)=\tfrac12\bigl(1+\operatorname{erf}(x/\sqrt2)\bigr)$。
    1. :numref:`sec_mlp` 的 GELU 激活是 $x\Phi(x)$。推导它的导数，找出导数最大与最小的点，并用 `math.erf` 在那里求值。GELU 的斜率落在哪个区间，这个区间与 ReLU 的斜率 $0$ 和 $1$ 相比如何？
   :exlabel:`ex_mdl-integral-calculus-activation-areas`

1. **重尾。** 尾指数 $\alpha>0$ 的*帕累托密度*（Pareto density）是：对 $x\ge 1$，$p(x)=\alpha x^{-\alpha-1}$，否则 $p(x)=0$。*柯西密度*（Cauchy density）是 $\mathbb R$ 上的 $p(x)=\tfrac{1}{\pi(1+x^2)}$。
    1. 证明帕累托密度对每一个 $\alpha>0$ 都已归一化。对哪些 $\alpha$，$\mathbb{E}[X]$ 与 $\mathbb{E}[X^2]$ 有限？在有限处计算 $\mathbb{E}[X]$。
    1. 用 $\tfrac{1}{1+x^2}$ 的原函数 $\arctan x$，证明柯西密度已归一化。
    1. 对柯西密度和每一个 $b>0$，证明 $\int_{-b}^{b} x\,p(x)\,dx=0$。为什么按 :eqref:`eq_mdl-improper` 之后对 $\int_{-\infty}^{\infty}$ 的定义，柯西密度仍然没有均值？$\int_0^b x\,p(x)\,dx$ 随 $b$ 增长有多快？
   :exlabel:`ex_mdl-integral-calculus-heavy-tails`

1. **用分部积分看伽马函数。** *伽马函数*（Gamma function）是 $\Gamma(t)=\int_0^\infty u^{t-1}e^{-u}\,du$。对 $t<1$，被积函数在 $u=0$ 处无界，零附近的积分由极限定义，$\int_0^1=\lim_{a\to 0^+}\int_a^1$，如 :numref:`subsec_mdl-improper-integrals`。
    1. 对哪些 $t$，积分在 $u=0$ 处收敛？把这个条件与 :numref:`subsec_mdl-improper-integrals` 里对 $\int_0^1x^{-s}\,dx$ 的检验比较。
    1. 在一般的 $t>0$ 处用分部积分 :eqref:`eq_mdl-parts`，证明 $\Gamma(t+1)=t\,\Gamma(t)$，并得出对每一个整数 $n\ge 0$ 有 $\Gamma(n+1)=n!$。论证在哪里用了 $t>0$？用这个结果计算指数密度 $e^{-u}$（$u\ge 0$）的方差（variance），它的均值我们在 :numref:`subsec_mdl-integration-by-parts` 里算过。
    1. 换元 $u=x^2$，并用高斯积分 :eqref:`eq_mdl-gaussian-integral` 求 $\Gamma(\tfrac12)$。
    1. 乘积法则 :eqref:`eq_mdl-fubini-product` 用 $d$ 次，给出 $\int_{\mathbb R^d}e^{-\|\mathbf x\|^2}\,d\mathbf x=\pi^{d/2}$。极坐标形式下，同一个积分是 $S_{d-1}\int_0^\infty r^{d-1}e^{-r^2}\,dr$，其中 $S_{d-1}$ 是 $\mathbb R^d$ 中单位球面的表面积。证明径向积分是 $\tfrac12\Gamma(d/2)$，并推出 $S_{d-1}=2\pi^{d/2}/\Gamma(d/2)$。把 $S_{d-1}r^{d-1}$ 在 $r\in[0,1]$ 上积分，证明单位球的体积是 $V_d=\pi^{d/2}/\Gamma(d/2+1)$。对 $d\in\{1,2,3,5,10,20\}$ 求 $V_d$，并解释为什么 $V_d\to0$。立方体 $[-1,1]^{10}$ 上每轴三个点的中点网格有 $3^{10}$ 个点；其中多大比例落在单位球内，这对高维网格说明什么？
   :exlabel:`ex_mdl-integral-calculus-gamma-function`

1. **交换顺序。** Fubini 定理 :eqref:`eq_mdl-fubini` 连同对非矩形区域的零延拓，让我们可以选择积分的顺序。
    1. $\int_0^1\bigl(\int_y^1 e^{-x^2}\,dx\bigr)\,dy$ 的内层积分没有初等原函数。画出积分的三角形区域，反转顺序，并用闭式求这个积分。
    1. 设 $X\ge 0$ 有密度 $p$。在 $\mathbb{E}[X]=\int_0^\infty x\,p(x)\,dx$ 里写出 $x=\int_0^x dt$，并交换两个积分，证明 $\mathbb{E}[X]=\int_0^\infty P(X>t)\,dt$。为什么即使 $\mathbb{E}[X]=\infty$，这个交换仍然成立？在密度 $\lambda e^{-\lambda x}$（$x\ge 0$）上检验这个公式。
   :exlabel:`ex_mdl-integral-calculus-order-of-integration`

1. **高斯归一化常数与矩。** 正文用钟形权重的 Stein 恒等式 :eqref:`eq_mdl-stein-1d` 归一化标准正态并计算它的矩。设 $p(x)=\tfrac{1}{\sqrt{2\pi\sigma^2}}\exp\bigl(-\tfrac{(x-\mu)^2}{2\sigma^2}\bigr)$，$\sigma>0$。
    1. 换元 $x=\mu+\sigma z$，并用 :eqref:`eq_mdl-normal-normalizer` 证明 $p$ 已归一化。密度 $\tfrac{1}{\sqrt\pi}e^{-x^2}$ 对应哪些 $\mu$ 与 $\sigma^2$？
    1. 设 $X$ 有密度 $p$，并设 $g$ 连续可微，且当 $x\to\pm\infty$ 时 $g(x)\,p(x)\to 0$。用 $p'(x)=-\tfrac{x-\mu}{\sigma^2}\,p(x)$ 与分部积分证明

       $$\mathbb{E}\bigl[(X-\mu)\,g(X)\bigr]=\sigma^2\,\mathbb{E}\bigl[g'(X)\bigr].$$

       推出 $\mathbb{E}[(X-\mu)^2]=\sigma^2$ 以及 $\mathbb{E}[(X-\mu)^4]=3\sigma^4$。
    1. 设 $\boldsymbol\Sigma=\mathbf L\mathbf L^\top$ 是 $d\times d$ 的协方差矩阵，且 $\mathbf L$ 可逆。在 :eqref:`eq_mdl-change_var_nd` 里用换元 $\mathbf x=\mathbf L\mathbf z$，并用乘积法则 :eqref:`eq_mdl-fubini-product` 证明

       $$\int_{\mathbb R^d}\exp\bigl(-\tfrac12\mathbf x^\top\boldsymbol\Sigma^{-1}\mathbf x\bigr)\,d\mathbf x=(2\pi)^{d/2}\,(\det\boldsymbol\Sigma)^{1/2}.$$
   :exlabel:`ex_mdl-integral-calculus-gaussian-normalizers`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/414)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1092)
:end_tab:


:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1093)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1093)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §34.6]{.kicker}

积分学<br>**黎曼和 · 微积分基本定理 · 反常积分 · 分部积分与换元 · Fubini 定理 · 雅可比行列式 · 高斯积分**
:::
:::

::: {.slide title="为什么连续概率需要积分（Why Continuous Probabilities Require Integration）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **标准正态的悖论：** 对 $Z \sim \mathcal{N}(0, 1)$，密度高度在 $p(0) \approx 0.40$ 处达到峰值，然而单点概率是 $P(Z = 0) = 0$；只有区间携带正的面积（$P(-1 \le Z \le 1) = \int_{-1}^1 p(z)\,dz \approx 0.683$）。
- **两个基础问题：** 我们如何经由原函数求定积分，以及为什么 $\int_{-\infty}^\infty e^{-z^2/2}\,dz = \sqrt{2\pi}$？
:::

::: {.col .fig .big}
@fig:ch34-calc-density-area-paradox
:::
:::
:::

::: {.slide title="黎曼和：把面积切成薄矩形（Riemann Sums: Slicing Area into Thin Rectangles）"}
[定积分]{.kicker}

::: {.cols .vc}
::: {.col}
- **$f(x) = x^2$ 在 $[0, 1]$ 上的左端点矩形：** 把 $[0, 1]$ 分成 $N$ 片宽度为 $\epsilon = 1/N$ 的薄片，给出精确的闭式和：
  $$\sum_{i=0}^{N-1} \frac{1}{N}\left(\frac{i}{N}\right)^2 = \frac{1}{3} - \frac{1}{2N} + \frac{1}{6N^2}$$
  它以一阶误差 $\approx \tfrac{1}{2N} = \tfrac{\epsilon}{2}$ 收敛到 $\tfrac{1}{3}$。
- **一般的黎曼积分：** 有界函数 $f$ 在 $[a, b]$ 上**黎曼可积**，如果当最大片宽 $\|P\| \to 0$ 时，每一个带标记的划分和 $\sum_{i=1}^N f(\xi_i)(x_i - x_{i-1})$ 都收敛到同一个极限 $\int_a^b f(x)\,dx$。
:::

::: {.col .fig}
![](../img/mdl-cal-riemann.svg){width=100%}
:::
:::
:::

::: {.slide title="左和的一阶离散化误差（First-Order Discretization Error of Left Sums）"}
[收敛速率]{.kicker}

在我们的贯穿积分 $\int_0^2 \frac{x}{1 + x^2}\,dx = \tfrac{1}{2}\log 5 \approx 0.804719$ 上，把片宽 $\epsilon$ 切成十分之一，就把左和误差缩小十倍：

@!integral-riemann-converge

::: {.d2l-note}
**为什么误差等于 $\tfrac{\epsilon}{2}(f(a) - f(b)) = -0.2\epsilon$：** 把每个左矩形上方的三角形超出 $\tfrac{\epsilon^2}{2}f'(x_i)$ 加起来，得到 $\tfrac{\epsilon}{2}\int_a^b f'(x)\,dx = \tfrac{\epsilon}{2}(f(b) - f(a))$。
:::
:::

::: {.slide title="有符号面积与积分的单调性（Signed Area and Monotonicity of the Integral）"}
[积分性质]{.kicker}

::: {.cols .vc}
::: {.col}
- **轴上与轴下的有符号面积：** 水平轴下方的叶（$f(\xi_i) < 0$）以负的高度进入黎曼和，并从总面积里减去。
- **有向的积分限：** 从右向左积分把片宽取负，因此 $\int_b^a f(x)\,dx = -\int_a^b f(x)\,dx$。
- **单调性：** 若在 $[a, b]$ 上处处 $f(x) \le g(x)$，则 $f$ 的每一个带标记的和都被 $g$ 的对应和所界，因此 $\int_a^b f(x)\,dx \le \int_a^b g(x)\,dx$。
:::

::: {.col .fig}
![](../img/mdl-cal-signed-area.svg){width=100%}
:::
:::
:::

::: {.slide title="区间可加性与至此的面积函数（Interval Additivity and the Area-So-Far Function）"}
[累积面积]{.kicker}

::: {.cols .vc}
::: {.col}
- **在子区间上可加：** 任何包含 $b \in [a, c]$ 的划分都分成 $[a, b]$ 与 $[b, c]$ 的划分，给出 $\int_a^c f\,dx = \int_a^b f\,dx + \int_b^c f\,dx$。
- **至此的面积函数 $F(x)$：** 固定基点 $a$，并把上端点 $x$ 当作变量：
  $$F(x) = \int_a^x f(y)\,dy$$
- **每一个积分都是 $F$ 的差：** 由可加性，$[x_1, x_2]$ 上的面积不过是 $\int_{x_1}^{x_2} f(x)\,dx = F(x_2) - F(x_1)$。
:::

::: {.col .fig}
![](../img/mdl-cal-sub-area.svg){width=100%}
:::
:::
:::

::: {.slide title="微积分基本定理（The Fundamental Theorem of Calculus (FTC)）"}
[面积累积的速率]{.kicker}

::: {.cols .vc}
::: {.col}
- **定理（微积分基本定理，第一部分）：** 设 $f$ 在 $[a, b]$ 上黎曼可积，并定义 $F(x) = \int_a^x f(y)\,dy$。在 $f$ 连续的任何一个内点 $x \in (a, b)$ 处，$F$ 可微，并且
  $$\frac{dF}{dx}(x) = f(x)$$
- **经由单调性与可加性的夹逼证明：** 把 $x \mapsto x+\epsilon$（$\epsilon > 0$）加上单独一条细片 $F(x+\epsilon) - F(x) = \int_x^{x+\epsilon} f(y)\,dy$。令 $m_\epsilon = \inf_{[x, x+\epsilon]} f$ 与 $M_\epsilon = \sup_{[x, x+\epsilon]} f$，单调性把细片夹在两个矩形之间：
  $$m_\epsilon \le \frac{F(x+\epsilon) - F(x)}{\epsilon} \le M_\epsilon$$
  由 $f$ 在 $x$ 处的连续性，当 $\epsilon \to 0$ 时 $m_\epsilon, M_\epsilon \to f(x)$。
:::

::: {.col .fig}
![](../img/mdl-cal-ftc-sliver.svg){width=100%}
:::
:::
:::

::: {.slide title="求值法则与原函数的陷阱（The Evaluation Rule and Antiderivative Pitfalls）"}
[计算积分]{.kicker}

::: {.cols .vc}
::: {.col}
- **求值法则（微积分基本定理，第二部分）：** 若 $f$ 在 $[a, b]$ 上连续，并且对**所有** $x \in [a, b]$ 有 $G'(x) = f(x)$，则 $\int_a^b f(x)\,dx = G(b) - G(a)$。
- **贯穿例子：** $\int_0^2 \frac{x}{1+x^2}\,dx = [\tfrac{1}{2}\log(1+x^2)]_0^2 = \tfrac{1}{2}\log 5$。
- **奇异原函数的陷阱：** 写下 $\int_{-1}^1 x^{-2}\,dx = [-1/x]_{-1}^1 = -2$ 是错的，因为 $-1/x$ 在 $x = 0 \in [-1, 1]$ 处炸开。
:::

::: {.col .fig .big}
@fig:ch34-calc-ftc-eval-pitfall
:::
:::
:::

::: {.slide title="在 [0, 2] 上验证至此的面积函数（Verifying the Area-So-Far Function Across [0, 2]）"}
[数值检查]{.kicker}

把累积的左端点和 $F(x) = \int_0^x \frac{y}{1+y^2}\,dy$ 与 $G(x) - G(0) = \tfrac{1}{2}\log(1+x^2)$ 在整个网格 $[0, 2]$ 上比较，确认最大间隙位于 $x = 1$（那里 $f(1) = \tfrac{1}{2}$ 达到峰值），并且等于 $\tfrac{\epsilon}{2}f(1) = \tfrac{\epsilon}{4}$：

@!integral-ftc-check
:::

::: {.slide title="反常积分与重尾幂律（Improper Integrals and Heavy-Tailed Power Laws）"}
[无界区域与炸开]{.kicker}

::: {.cols .vc}
::: {.col}
- **幂律的收敛阈值：**
  - 无界尾 $\int_1^\infty x^{-s}\,dx = \frac{1}{s-1}$ 收敛，当且仅当 $s > 1$。
  - 端点炸开 $\int_0^1 x^{-s}\,dx = \frac{1}{1-s}$ 收敛，当且仅当 $s < 1$。
- **重尾矩的存在性（$p(x) \propto x^{-s}$）：** $s > 1$ 时可归一化，$s > 2$ 时均值有限，$s > 3$ 时方差有限。
:::

::: {.col .fig .big}
@fig:ch34-calc-improper-power-laws
:::
:::
:::

::: {.slide title="截断误差与离散化误差（Truncation Error vs. Discretization Error）"}
[数值求积的陷阱]{.kicker}

在有限网格 $[0, b]$ 上、以片宽 $\epsilon = 10^{-3}$ 近似反常积分 $\int_0^\infty e^{-x}\,dx = 1$，引入两种独立的误差——区域**截断误差** $e^{-b}$ 与薄片**离散化误差** $\tfrac{\epsilon}{2} = 0.0005$：

@!integral-improper

::: {.d2l-note}
把截断 $b$ 从 $1$ 增加到 $20$，把截断误差 $e^{-b}$ 压到 $10^{-8}$ 以下，然而左和停在 $1.000500$：把 $b \to \infty$ 永远减不掉离散化偏差 $\tfrac{\epsilon}{2}(f(0) - 0) = 0.0005$。
:::
:::

::: {.slide title="分部积分与 Stein 恒等式（Integration by Parts and Stein's Identity）"}
[把乘积法则倒过来]{.kicker}

::: {.cols .vc}
::: {.col}
- **分部积分：** $\int_a^b u(x)v'(x)\,dx = [u(x)v(x)]_a^b - \int_a^b u'(x)v(x)\,dx$。
- **对 $w(z) = e^{-z^2/2}$ 的 Stein 恒等式（$w' = -zw$）：** 对 $g'(z)w(z)$ 分部积分，对 $Z \sim \mathcal{N}(0, 1)$ 给出 $\mathbb{E}[Z\,g(Z)] = \mathbb{E}[g'(Z)]$，从而得到 $\mathbb{E}[Z^2] = 1$ 与 $\mathbb{E}[Z^4] = 3$，不用原函数。
:::

::: {.col .fig .big}
@fig:ch34-calc-ibp-stein
:::
:::
:::

::: {.slide title="一维换元（Change of Variables (Substitution) in 1D）"}
[把链式法则倒过来]{.kicker}

::: {.cols .vc}
::: {.col}
- **链式法则倒过来读：** 若 $G' = f$，则 $(G \circ u)'(x) = f(u(x))\,u'(x)$，因此求值法则给出**一维换元公式**：
  $$\int_{u(a)}^{u(b)} f(y)\,dy = \int_a^b f(u(x))\,\frac{du}{dx}\,dx$$
- **几何拉伸因子 $du/dx$：** 位于 $x$、宽度为 $\epsilon$ 的薄片，映到位于 $y = u(x)$、宽度 $\Delta y \approx u'(x)\epsilon$、高度 $f(u(x))$ 的像片。
- **算例：** 在 $\int_0^1 x e^{-x^2}\,dx$ 里，令 $y = u(x) = x^2$（$dy = 2x\,dx$），补上导数因子 $u'(x)$，并给出 $\tfrac{1}{2}\int_0^1 e^{-y}\,dy = \tfrac{1 - e^{-1}}{2} \approx 0.316$。
:::

::: {.col .fig}
![](../img/mdl-cal-rect-trans.svg){width=100%}
:::
:::
:::

::: {.slide title="二重积分与曲面下方的体积（Double Integrals and Volume Under a Surface）"}
[多重积分]{.kicker}

::: {.cols .vc}
::: {.col}
- **从区间到矩形 $R = [a, b] \times [c, d]$：** 用面积为 $\epsilon^2$ 的 $\epsilon \times \epsilon$ 正方形铺满底平面，在每个格子上立起高度为 $f(x_i, y_j)$ 的竖直柱，并取 $\epsilon \to 0$ 的极限：
  $$\iint_R f(x, y)\,dx\,dy = \lim_{\epsilon \to 0} \sum_{i, j} \epsilon^2 f(x_i, y_j)$$
- **有符号体积：** 正如一维，$f(x, y) > 0$ 的区域贡献正体积，$f(x, y) < 0$ 的区域贡献负体积。
- **二维高斯钟形：** 曲面 $z = e^{-x^2 - y^2}$ 在 $[-2, 2]^2$ 上旋转对称，并分解为 $e^{-x^2}e^{-y^2}$。
:::

::: {.col .fig}
![](../img/mdl-cal-bell-surface.svg){width=100%}
:::
:::
:::

::: {.slide title="Fubini 定理与乘积积分的分解（Fubini's Theorem and Factoring Product Integrals）"}
[累次积分]{.kicker}

::: {.cols .vc}
::: {.col}
- **Fubini 定理：** 若 $f$ 在 $R$ 上**绝对可积**（$\iint_R |f| < \infty$），或者处处 $f \ge 0$（**Tonelli 定理**），我们可以按任何一种顺序切片来计算二重积分：
  $$\iint_R f(x,y)\,dx\,dy = \int_a^b\!\left(\int_c^d f(x,y)\,dy\right)dx$$
- **乘积被积函数完全分开：** 当 $f(x, y) = g(x)h(y)$ 时，内层因子提出来，于是 $\iint_R g(x)h(y)\,dx\,dy = \bigl(\int_a^b g\,dx\bigr)\bigl(\int_c^d h\,dy\bigr)$。
- **为什么 $\iint |f| < \infty$ 要紧：** 对 $[0,1]^2$ 上的 $f(x,y) = \frac{x^2-y^2}{(x^2+y^2)^2}$，$\iint |f| = \infty$，两种顺序不一致（$+\frac{\pi}{4}$ 对 $-\frac{\pi}{4}$）。
:::

::: {.col .fig}
![](../img/mdl-cal-sum-order.svg){width=100%}
:::
:::
:::

::: {.slide title="多元换元与雅可比行列式（Multivariable Change of Variables & Jacobian Det）"}
[R^n 中的体积扭曲]{.kicker}

::: {.cols .vc}
::: {.col}
- **从一维拉伸 $|u'(x)|$ 到 $n$ 维体积因子 $|\det \mathbf{J}_{\boldsymbol{\phi}}|$：** 设 $\boldsymbol{\phi} : \Omega \to \mathbb{R}^n$ 是一个 $C^1$ 微分同胚（连续可微、单射，并且在开集 $\Omega$ 上处处 $\det \mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x}) \ne 0$）。
- **换元定理：** 对任何绝对可积的 $f$，
  $$\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y} = \int_{\Omega} f(\boldsymbol{\phi}(\mathbf{x}))\,\bigl|\det \mathbf{J}_{\boldsymbol{\phi}}\bigr|\,d\mathbf{x}$$
- **几何含义：** 局部地，$\boldsymbol{\phi}$ 的作用像它的雅可比矩阵 $\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})$，把体积为 $d\mathbf{x}$ 的无穷小立方体映到体积为 $|\det \mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})|\,d\mathbf{x}$ 的平行六面体。
:::

::: {.col .fig}
![](../img/mdl-cal-cov-jacobian.svg){width=100%}
:::
:::
:::

::: {.slide title="归一化流中的密度变换（Density Transformation in Normalizing Flows）"}
[深度生成模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **概率质量守恒（$\mathbf{Y} = \boldsymbol{\phi}(\mathbf{X})$）：** $P(\mathbf{Y} \in \boldsymbol{\phi}(\Omega)) = P(\mathbf{X} \in \Omega)$ 迫使 $p_{\mathbf{Y}}(\boldsymbol{\phi}(\mathbf{x}))\,|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})| = p_{\mathbf{X}}(\mathbf{x})$。
- **精确的对数似然公式：** $\log p_{\mathbf{Y}}(\boldsymbol{\phi}(\mathbf{x})) = \log p_{\mathbf{X}}(\mathbf{x}) - \log|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})|$。
- **结构上的影响：** 三角或耦合的流层以 $O(n)$ 而不是 $O(n^3)$ 计算 $\log|\det\mathbf{J}_{\boldsymbol{\phi}}|$。
:::

::: {.col .fig .big}
@fig:ch34-calc-flow-density-transform
:::
:::
:::

::: {.slide title="用极坐标求高斯积分（Evaluating the Gaussian Integral via Polar Coords）"}
[√(2π) 归一化常数]{.kicker}

::: {.cols .vc}
::: {.col}
因为 $e^{-x^2}$ 没有初等原函数，我们把 $I = \int_{-\infty}^\infty e^{-x^2}\,dx$ 平方成一个二维积分，并改用极坐标 $\boldsymbol{\phi}(r, \theta) = (r\cos\theta, r\sin\theta)$ 来求它：

- **1. 平方并分解（Fubini）：** $I^2 = \iint_{\mathbb{R}^2} e^{-x^2-y^2}\,dx\,dy$。
- **2. 极坐标雅可比行列式：** 边为 $dr$ 与 $r\,d\theta$ 的极坐标格子，体积因子是 $|\det \mathbf{J}_{\boldsymbol{\phi}}(r, \theta)| = r(\cos^2\theta + \sin^2\theta) = r$。
- **3. 用补上的因子 $r$ 积分：**
  $$I^2 = \int_0^{2\pi}\!\!\int_0^\infty r e^{-r^2}\,dr\,d\theta = 2\pi \cdot \frac{1}{2} = \pi$$
  取平方根给出 $I = \sqrt{\pi} \approx 1.7725$。
:::

::: {.col .fig}
![](../img/mdl-cal-polar-cell.svg){width=100%}
:::
:::
:::

::: {.slide title="耗尽平面与标准正态概率（Exhausting the Plane & Standard Normal Probabilities）"}
[代码验证]{.kicker}

把 $z = \sqrt{2}\,x$（$dz = \sqrt{2}\,dx$）代入 $\int_{-\infty}^\infty e^{-x^2}\,dx = \sqrt{\pi}$，给出标准正态的归一化常数 $\int_{-\infty}^\infty e^{-z^2/2}\,dz = \sqrt{2\pi} \approx 2.5066$，以及 $P(-1 \le Z \le 1) = \operatorname{erf}(1/\sqrt{2}) \approx 0.6827$：

@!integral-gaussian

::: {.d2l-note}
为什么 $[-b, b]^2$ 上、$\epsilon = 0.01$ 的二维网格和能与 $\pi\operatorname{erf}(b)^2$ 相符到 6 位，尽管左法则通常是 $O(\epsilon)$？对对称区间 $[-b, b]$ 上的偶被积函数，一阶偏差 $\tfrac{\epsilon}{2}(f(-b) - f(b))$ 恒等于零地相消。
:::
:::

::: {.slide title="概念检查：积分学（Concept Check: Integral Calculus）"}
[复习与练习]{.kicker}

检验你对微积分基本定理、换元以及高斯矩的理解：

1. **作为积分的 GELU 与 ReLU：** 设 $\phi(t) = \frac{1}{\sqrt{2\pi}}e^{-t^2/2}$ 是标准正态密度，$\Phi(x) = \int_{-\infty}^x \phi(t)\,dt$ 是它的累积分布函数。用微积分基本定理与乘积法则，$\mathrm{GELU}$ 激活 $\mathrm{GELU}(x) = x\Phi(x)$ 的导数是什么？
2. **交换积分顺序（Fubini）：** $\int_0^1 \bigl(\int_y^1 e^{-x^2}\,dx\bigr)\,dy$ 的内层积分没有初等原函数。在三角形 $0 \le y \le x \le 1$ 上反转积分顺序，并用闭式求它。
3. **多元高斯归一化常数：** 对 $d$ 维协方差矩阵 $\boldsymbol{\Sigma} = \mathbf{L}\mathbf{L}^\top$（$\det \mathbf{L} > 0$），用 $\mathbf{x} = \mathbf{L}\mathbf{z}$ 求 $\int_{\mathbb{R}^d} \exp(-\tfrac{1}{2}\mathbf{x}^\top\boldsymbol{\Sigma}^{-1}\mathbf{x})\,d\mathbf{x}$。

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 由微积分基本定理，$\Phi'(x) = \phi(x)$，因此乘积法则给出 $\mathrm{GELU}'(x) = \Phi(x) + x\phi(x)$。
2. 三角形 $0 \le y \le x \le 1$ 竖直地切成 $0 \le x \le 1$ 与 $0 \le y \le x$：$\int_0^1 \bigl(\int_0^x e^{-x^2}\,dy\bigr)\,dx = \int_0^1 x e^{-x^2}\,dx = \tfrac{1}{2}(1 - e^{-1})$，因为内层的 $y$ 积分恰好补上缺失的因子 $x$。
3. 在 $\mathbf{x} = \mathbf{L}\mathbf{z}$ 下，$|\det \mathbf{J}| = |\det \mathbf{L}| = (\det \boldsymbol{\Sigma})^{1/2}$，并且 $\mathbf{x}^\top\boldsymbol{\Sigma}^{-1}\mathbf{x} = \|\mathbf{z}\|_2^2$，因此 Fubini 把积分分解成 $(\det \boldsymbol{\Sigma})^{1/2}\prod_{i=1}^d \int_{-\infty}^\infty e^{-z_i^2/2}\,dz_i = (2\pi)^{d/2}(\det \boldsymbol{\Sigma})^{1/2}$。
:::
:::

::: {.slide title="小结：积分学工具箱（Summary: Integral Calculus Toolkit）"}
[要点]{.kicker}

| 定理 / 技术 | 数学公式 | 在概率与深度学习中的角色 |
| :--- | :--- | :--- |
| **定积分与偏差** | $\int_a^b f(x)\,dx = \lim_{\|P\|\to 0}\sum_i f(\xi_i)\Delta x_i$ | 左和偏差是 $\tfrac{\epsilon}{2}(f(a)-f(b))$；在对称的钟形上消失 |
| **微积分基本定理** | $\frac{d}{dx}\int_a^x f(y)\,dy = f(x)$；$\int_a^b f(x)\,dx = G(b)-G(a)$ | 用求原函数代替薄片求和（在 $[a,b]$ 上 $G'=f$） |
| **反常幂律检验** | $\int_1^\infty x^{-s}dx = \frac{1}{s-1}$（$s>1$）；$\int_0^1 x^{-s}dx = \frac{1}{1-s}$（$s<1$） | 决定重尾分布何时有有限的均值与方差 |
| **分部积分与 Stein** | $\int_a^b u v'\,dx = [uv]_a^b - \int_a^b u'v\,dx$；$\mathbb{E}[g'(Z)] = \mathbb{E}[Z g(Z)]$ | 把导数从未知密度上挪走（得分匹配、矩） |
| **Fubini 定理** | $\iint_R f\,dx\,dy = \int_a^b(\int_c^d f\,dy)dx$（$\iint\|f\|<\infty$ 或 $f\ge 0$） | 边缘化联合密度；分解独立的乘积积分 |
| **$n$ 维换元** | $\int_{\boldsymbol{\phi}(\Omega)} f(\mathbf{y})\,d\mathbf{y} = \int_\Omega f(\boldsymbol{\phi}(\mathbf{x}))\|\det\mathbf{J}_{\boldsymbol{\phi}}(\mathbf{x})\|\,d\mathbf{x}$ | 在归一化流里按 $\log\|\det\mathbf{J}_{\boldsymbol{\phi}}\|$ 调整密度 |
| **高斯积分** | $\int_{-\infty}^\infty e^{-x^2}dx = \sqrt{\pi}$ $\implies$ $\int_{-\infty}^\infty e^{-z^2/2}dz = \sqrt{2\pi}$ | 经由二维极坐标证明（$\|\det\mathbf{J}\| = r$）；归一化 $\mathcal{N}(0,1)$ |
:::
