# 随机变量（Random Variables）
:label:`sec_mdl-random_variables`

在 :numref:`sec_prob` 里，我们靠计数建立了概率（probability）。一枚骰子有六个面，一个标签（label）属于十个类别（class）之一，而一个事件（event）的概率就是它各个结果的概率之和。神经网络（neural network）处理的大多数数字并不是这样。一个像素强度、初始化（initialization）时抽出的一个权重（weight），或扩散模型（diffusion model）加到图像上的高斯（Gaussian）噪声，都可以取一个区间里的任意值，而取值多到无法一一列出。那么，其中单独一个取值的概率是什么？

想象一支飞镖漫不经心地掷向一块圆形靶盘，落在盘上任何地方都同样可能，并假定它停在距中心一半半径处。若问这有多可能，我们会把距离四舍五入（比方说，落到 $0.45$ 与 $0.55$ 个半径之间），这大约十次里发生一次。再多要一位精度，概率就缩小十倍，再多一位又缩小十倍。位数无穷多时，概率是零，然而飞镖显然落在了某处。

出路是不再追问单独一点的概率，而改问概率在它附近累积得有多快。每把区间收窄十倍，它的概率就下降十倍，因此概率与宽度之比保持不变。这个单位长度上的概率就是*密度*（density）。有了它，离散（discrete）概率的每一件工具都可以搬到连续（continuous）变化的量上，只是求和换成积分（integral）。

下面有一部分内容重访 :numref:`sec_prob`，现在推广到连续变量并配上证明：那里我们已经说明了均值（mean）与方差（variance）的动机，因此这里直接进入它们的连续形式与代数。与它们并列，我们引入密度本身、一种从累积分布函数（cumulative distribution function, c.d.f.）抽取样本（sample）的一般方法、马尔可夫（Markov）与切比雪夫（Chebyshev）的尾部界，以及一条钟形密度，它的尾如此之重，以至于两个界都失效。若你从本节只带走两个结果，就带走密度与累积分布函数之间的关系 :eqref:`eq_mdl-cdf_deriv`，以及马尔可夫不等式（Markov's inequality） :eqref:`eq_mdl-markov`；本章其余的尾部界都从它下降而来。我们始终跟随这支飞镖，聚焦于单独一个数——它到中心的距离——而把它的两个坐标以及密度的变换留给 :numref:`sec_mdl-joint-distributions`。

```{.python .input #random-variables-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #random-variables-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #random-variables-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #random-variables-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 密度（Densities）

我们分三步展开密度的想法：先在单独一点，作为越来越窄的分箱（bin）的极限；再在一个区间上，作为曲线下方的面积；最后通过累积这块面积的函数，它也给我们一种抽取随机样本的实用办法。

### 从分箱到密度（From Bins to a Density）

要把“单位长度上的概率”说清楚，我们首先需要飞镖落在给定距离范围内的概率。设 $R$ 是飞镖到半径为 $1$ 的靶盘中心的距离。每当飞镖击中半径为 $r$ 的圆盘，它就落在距中心 $r$ 以内。因为靶盘的每一部分都同样可能，这个概率就是该圆盘在靶盘面积中所占的份额：

$$
P(R\le r)=\frac{\pi r^2}{\pi}=r^2,\qquad 0\le r\le 1.
$$

一半半径只持有四分之一的概率，因为它只持有四分之一的面积。因此，以 $0.5$ 为中心、宽度为 $\epsilon$ 的分箱具有概率 $(0.5+\epsilon/2)^2-(0.5-\epsilon/2)^2=\epsilon$，这就产生了开篇例子里的那些数：

| 分箱 | 宽度 $\epsilon$ | 概率 | 概率 $/\ \epsilon$ |
|:--|--:|--:|--:|
| $[0.45, 0.55]$ | $0.1$ | $0.1$ | $1$ |
| $[0.495, 0.505]$ | $0.01$ | $0.01$ | $1$ |
| $[0.4995, 0.5005]$ | $0.001$ | $0.001$ | $1$ |

每一次收窄十倍，概率就除以十，比值保持不变。那个极限比值正是我们想要命名的量。随机变量 $X$ 在 $x$ 处的*概率密度*（probability density）是 $x$ 附近单位长度上的概率，

$$
p(x)=\lim_{\epsilon\downarrow0}\frac{P(x\le X<x+\epsilon)}{\epsilon},
$$

只要这个极限存在。等价地，对一个短区间，概率大约是它的长度乘以密度，

$$P(x\leq X<x+\epsilon)\approx\epsilon\, p(x),$$
:eqlabel:`eq_mdl-pdf_def`

误差比 $\epsilon$ 收缩得更快。这是一次一点地描述密度，眼下这就够了；下一小节我们用区间给出正式定义。对我们的飞镖，在 $(0,1)$ 里的任何距离 $r$，区间 $[r,r+\epsilon)$ 的概率是 $(r+\epsilon)^2-r^2=2r\epsilon+\epsilon^2$。除以宽度 $\epsilon$ 得到 $2r+\epsilon$，再令 $\epsilon\to 0$ 得到

$$p(r)=2r,\qquad 0\le r\le 1.$$

密度从中心到边缘线性增长，映照着半径 $r$ 处圆周的周长：越往外，靶盘就越多。在 $r=0.5$ 处密度等于 $1$，与上表中的比值相符。

注意密度不是概率。在 $r=0.9$ 处，飞镖的密度是 $1.8$，而一个在 $[0,0.1]$ 上任何地方都同样可能落下的变量，在该区间上的密度是 $10$，因为它把总量为 $1$ 的概率塞进了长度为 $0.1$ 的区间。密度可以取任何非负值，不过它只能在总长度小于 $1/10$ 的集合上超过 $10$，否则该集合的概率就会超过 $1$。把密度想成一种速率，很像速度。汽车的速度告诉你距离累积得有多快，而不是汽车已经走了多远。同样，在 $r=0.9$ 处密度为 $1.8$，告诉你当 $r$ 越过 $0.9$ 继续增大时概率累积得有多快，而不是点 $0.9$ 本身坐着多少概率。

因为单独一点的长度为零，它携带的概率也为零。对每一个 $\epsilon>0$，点 $x$ 都落在 $[x,x+\epsilon)$ 内，因此 $P(X=x)$ 至多大约是 $\epsilon\,p(x)$，而当 $\epsilon$ 缩到零时它消失。于是，对任何具有密度的随机变量，

$$P(X=x)=0\qquad\textrm{for every } x.$$

这就解开了开篇的谜题：飞镖以概率零落在距离 $0.5$ 处，正如它落在每一个其他精确距离处一样，然而它必须落在某处。在连续概率里，概率为零的事件并非不可能。

携带正概率的单独一点称为*原子*（atom）（点质量（point mass））。具有密度的变量没有原子，而像掷骰子这样的离散变量则完全由原子组成。有些变量两者兼有。例如，把标准正态（standard normal）输入喂给一个修正线性单元（rectified linear unit, ReLU），其输出以概率 $\tfrac12$ 等于 $0$（一个原子），并把剩下的一半概率以一份密度铺在 $(0,\infty)$ 上（练习 :exref:`ex_mdl-random-variables-rectified-gaussian` 算出细节）。

上表来自精确的面积公式，但一次模拟完全不需要公式。要把飞镖均匀（uniform）地掷向圆形靶盘，计算机可以先把它们均匀地掷向外围正方形 $[-1,1]^2$，只留下落在圆内的那些，这就使靶盘的每一部分都同样可能。下面，我们计数落进三个分箱各自的飞镖比例，再除以分箱宽度。

```{.python .input #random-variables-density-to-probability}
rng = np.random.default_rng()
xy = rng.uniform(-1, 1, size=(4 * 10**6, 2))           # darts on the square
on_board = (xy**2).sum(axis=1) <= 1                    # keep those on the board
r_dart = np.linalg.norm(xy[on_board], axis=1)          # distances R
for width in [0.1, 0.01, 0.001]:
    prob = np.mean(np.abs(r_dart - 0.5) <= width / 2)  # fraction in the bin
    print(f'width {width:<5}  probability {prob:.5f}  ratio {prob / width:.3f}')
```

如所预期，每一次收窄十倍都把比例缩小十倍，同时把比值保持在 $1=p(0.5)$ 附近。然而精确表格藏起来的，是非常窄的分箱在实践中会变得多么嘈杂。四百万支飞镖里大约有 $3.1$ 百万支落在靶盘上，而其中只有大约 $3{,}000$ 支落入宽度为 $0.001$ 的分箱，因此最后的比值会在各次运行之间波动几个百分点。

### 作为面积的概率（Probability as Area）

到目前为止，我们从微小区间的概率读出密度。现在让我们把方向倒过来：给定一份密度，如何求出一个完整区间的概率？把实线划分成宽度为 $\epsilon$ 的分箱 $[\epsilon i,\epsilon(i+1))$。由 :eqref:`eq_mdl-pdf_def`，每个分箱的概率大约是 $\epsilon\,p(\epsilon i)$，又因为分箱互不相交，它们的概率相加。把宽度乘以高度再求和，形成黎曼和（Riemann sum），而当 $\epsilon$ 缩到零时，它趋近曲线下方的面积，也就是积分（:numref:`sec_mdl-integral_calculus`）。因为 $X$ 必须取某个实数值，全部分箱合在一起的概率是一：

$$
1=P(X\in\mathbb{R})\approx\sum_i \epsilon\, p(\epsilon i)
\;\xrightarrow[\epsilon\to0]{}\; \int_{-\infty}^{\infty} p(x)\,dx .
$$

只把 $a$ 与 $b$ 之间的分箱加起来，提示一个区间的概率就是它上方密度曲线下的面积。严格说来，这个论证是动机而不是证明：大约有 $1/\epsilon$ 个分箱，而它们各自的误差——每一个都比 $\epsilon$ 小——只有在它们沿 $x$ 一致收缩时，才会加成一个可忽略的总量。要把事情放在坚实的基础上，我们把这个面积公式变成正式定义。

**定义。** 随机变量 $X$ *具有密度* $p$，当 $p\ge0$，并且对所有 $a<b$，

$$P(X\in(a, b]) = \int_{a}^{b} p(x)\,dx.$$
:eqlabel:`eq_mdl-pdf_int_int`

令 $a\to-\infty$ 与 $b\to\infty$，确认任何密度下方的总面积是 $1$。事实上，这两条条件——非负性（$p\ge 0$）与总面积为一——就是一个函数要成为合法密度所需的全部。:numref:`fig_mdl-prob-pdf-area` 对一份有两个峰的密度说明这个定义。我们的飞镖也通过了检验：对 $0\le a<b\le 1$，积分 $\int_a^b 2r\,dr=b^2-a^2$ 恢复基于面积的概率 $P(a<R\le b)$，确认 $2r$ 确实是它的密度。特别地，落在半径外半圈的概率是 $\int_{0.5}^1 2r\,dr=1-0.25=0.75$：整整四分之三的靶盘位于距中心超过一半半径处。

![一份概率密度 $p(x)$。曲线下方的总面积是 $1$；$X$ 落在从 $a$ 到 $b$ 的区间里的概率，是它上方阴影条带的面积 $\int_a^b p(x)\,dx$。密度本身不是概率（它可以超过 $1$）；只有它在一个区间上的积分才是。](../img/mdl-prob-pdf-area.svg)
:label:`fig_mdl-prob-pdf-area`

### 累积分布函数（The Cumulative Distribution Function）

常常方便的是使用一个取值就是真正概率的函数，并且它能同样处理离散变量与连续变量。$X$ 的*累积分布函数*给出 $X$ 落在 $x$ 或 $x$ 以下的概率。当 $X$ 具有密度时，这就是 $x$ 左侧密度下方的面积：

$$
F(x) = P(X \le x) = \int_{-\infty}^{x} p(t)\,dt.
$$
:eqlabel:`eq_mdl-cdf_def`

换句话说，$F$ 从左到右扫过实线，一边走一边累积概率。当 $x\to-\infty$ 时它从 $0$ 出发，当 $x\to\infty$ 时升到 $1$。它永远不会下降，因为非负密度 $p$ 只增加面积；并且每当 $X$ 具有密度时，$F$ 连续。对我们的飞镖，我们在一开始就算出了它：$r<0$ 时 $F(r)=0$，$0\le r\le 1$ 时 $F(r)=r^2$，$r>1$ 时 $F(r)=1$。那个函数正是我们出发的地方，而密度 $2r$ 直接从它得来。

与密度不同，累积分布函数对每一个随机变量都有定义。一枚报告 $0$ 或 $1$ 的公平硬币具有

$$
F(x) = \begin{cases}
0 & x < 0, \\
\tfrac12 & 0 \le x < 1, \\
1 & x \ge 1,
\end{cases}
$$

这是一条*阶梯*（staircase），在每个原子处向上跳过该原子的概率。因为 $F(x)=P(X\le x)$ 包含正好坐在 $x$ 处的任何原子，函数在每一次跳跃处取上值。更一般地，每一个累积分布函数都是*右连续*（right-continuous）的，意思是 $\lim_{y\downarrow x}F(y)=F(x)$。混合（mixed）变量把两种行为合在一起：前面提到的 ReLU 输出，其累积分布函数在 $x<0$ 时为 $0$，在 $x=0$ 处跳到 $\tfrac12$，然后平滑地爬向 $1$。因此单独一个函数统一了离散、连续与混合随机变量；:numref:`fig_mdl-prob-cdf-types` 各画出一种。

![三条累积分布函数。(a) 飞镖到中心的距离：$F(r)=r^2$ 从 $0$ 连续升到 $1$。(b) 报告 $0$ 或 $1$ 的公平硬币：一条在每个原子处跳过 $\tfrac12$、并在那里取上值（实心点）的阶梯。(c) 标准高斯的 ReLU：$F$ 在 $x<0$ 时为 $0$，在 $x=0$ 处跳到 $\tfrac12$，并从那里跟随高斯累积分布函数 $\Phi(x)$。](../img/mdl-prob-cdf-types.svg)
:label:`fig_mdl-prob-cdf-types`

当密度存在时，累积分布函数与密度携带同样的信息：对 $p$ 积分产生 $F$，对 $F$ 求导恢复 $p$。这把开篇那个收缩分箱的极限带回来，现在确立为一条定理。

**命题（密度是累积分布函数的导数）。** *若 $X$ 具有在 $x$ 处连续的密度 $p$，则 $F$ 在 $x$ 处可微，并且*

$$
F'(x) = p(x).
$$
:eqlabel:`eq_mdl-cdf_deriv`

*特别地，单位长度上的概率 $P(x\le X<x+\epsilon)/\epsilon$ 在 $\epsilon\downarrow0$ 时趋于 $p(x)$。*

**证明。** 由 :eqref:`eq_mdl-cdf_def`，$F$ 是 $p$ 的至此面积函数。微积分基本定理（fundamental theorem of calculus）说，至此面积函数的导数，在被积函数连续的每一点都等于被积函数（:numref:`sec_mdl-integral_calculus`）。对第二条陈述，单独一点 $x$ 的概率对每一个 $\delta>0$ 至多是 $\int_{x-\delta}^{x}p(t)\,dt$，而这些积分随 $\delta$ 趋于零。因此包含或排除一个端点什么也不改变，于是 $P(x\le X<x+\epsilon)=F(x+\epsilon)-F(x)$，而比值不过是 $F$ 的一个差商（difference quotient）。 $\blacksquare$

对飞镖，在 $(0,1)$ 上 $F'(r)=2r$，恢复我们从分箱找到的密度。:numref:`fig_mdl-prob-pdf-cdf` 把两个函数并排放置：左边的阴影面积 $\int_a^b p$ 等于右边的竖直上升 $F(b)-F(a)$。

![左：一份密度 $p$，从 $a$ 到 $b$ 的区间上方的面积被涂上阴影。右：匹配的累积分布函数 $F(x)=\int_{-\infty}^x p$，一条从 $0$ 升到 $1$ 的递增曲线；上升 $F(b)-F(a)$ 等于左边的阴影面积。密度是累积分布函数的斜率 $\left(F'=p\right)$，而累积分布函数是密度下方累积起来的面积。](../img/mdl-prob-pdf-cdf.svg)
:label:`fig_mdl-prob-pdf-cdf`

### 分位数与逆变换采样（Quantiles and Inverse-Transform Sampling）

计算机让我们现成地拿到在 $0$ 与 $1$ 之间任何地方都同样可能落下的随机数。要模拟飞镖，或任何其他连续分布（distribution），我们需要一种办法，把那些均匀抽取变成来自目标分布的样本。

我们的构件是所有密度里最简单的一份。随机变量 $U$ *在 $[0,1]$ 上均匀*，如果它的密度在 $[0,1]$ 上是 $1$，在别处是 $0$。于是 $[0,1]$ 的每一个子区间的概率都等于它的长度，而累积分布函数就是 $0\le u\le 1$ 时的 $F_U(u)=u$。

累积分布函数把一个值 $x$ 映到一个概率水平 $u$。把这个映射反过来，询问给定比例 $u$ 的概率落在哪个值以下，就得到*分位数函数*（quantile function）。每当 $F$ 在 $0<F<1$ 的区间 $I$ 上连续且严格递增时，它把 $I$ 一一映到 $(0,1)$ 上，而它的逆 $F^{-1}:(0,1)\to I$ 就是分位数函数。它在 $u=0.25, 0.5, 0.75$ 处的值是*四分位数*（quartiles），中间那个四分位数 $F^{-1}(0.5)$ 称为*中位数*（median）。对我们的飞镖，$F(r)=r^2$ 反演成 $F^{-1}(u)=\sqrt{u}$，给出四分位数 $0.5$、$0.707$ 与 $0.866$。注意中位数飞镖落在 $0.707$，远过一半半径，因为四分之三的靶盘位于 $0.5$ 之外。

值得注意的是，分位数函数也是一个通用采样器。

**命题（逆变换采样）。** *设 $F$ 是一个连续的累积分布函数，在 $0<F<1$ 的区间 $I$ 上严格递增，并设 $U$ 在 $[0,1]$ 上均匀。则 $X=F^{-1}(U)$ 具有累积分布函数 $F$。*

**证明。** 以概率一，$U$ 落在 $(0,1)$ 里，因此 $X$ 有定义并落在 $I$ 里。对 $I$ 中的 $x$，事件 $F^{-1}(U)\le x$ 与 $U\le F(x)$ 重合，因为 $F$ 在 $I$ 上递增。由于 $U$ 在 $[0,1]$ 上均匀，第二个事件的概率等于 $[0,F(x)]$ 的长度：

$$
P\bigl(F^{-1}(U)\le x\bigr) = P\bigl(U\le F(x)\bigr) = F(x).
$$

对 $I$ 左侧的 $x$，$F(x)=0$ 且 $X>x$ 总成立；对 $I$ 右侧的 $x$，$F(x)=1$ 且 $X\le x$ 总成立。 $\blacksquare$

注意这条假设允许 $F$ 在一个区间之外平坦，正如飞镖的累积分布函数那样（$r<0$ 时 $F=0$，$r>1$ 时 $F=1$）。用*广义逆*（generalized inverse） $F^{-}(u)=\min\{x:F(x)\ge u\}$ 替换 $F^{-1}$，就把假设整个去掉，并且也能对阶梯状的累积分布函数采样。

对飞镖，逆变换采样给出 $R=\sqrt{U}$。人们很容易走捷径取 $R=U$，而不跑一行代码我们立刻就能看出它为何失败：$R=U$ 把一半飞镖放进 $r<0.5$，而那里只该有四分之一。:numref:`fig_mdl-prob-inverse-transform` 在我们的双峰密度上展示这个构造的几何。凡是密度高的地方，累积分布函数就陡升，因此竖直轴上一组等距的水平，被压缩成水平轴上一簇紧密的样本。

![逆变换采样。竖直轴上的均匀水平 $U$（左）穿过累积分布函数 $F$ 反射下来，落到水平轴上的值 $x=F^{-1}(U)$。在 $F$ 陡峭的地方，也就是密度 $p=F'$ 大的地方，均匀铺开的水平被压缩成一簇密集的样本，因此反射点的直方图（histogram）再现 $p$。](../img/mdl-prob-inverse-transform.svg)
:label:`fig_mdl-prob-inverse-transform`

我们现在有两种完全不同的办法生成飞镖的距离：把飞镖掷向正方形并留下落在靶盘上的那些，或者直接计算 $\sqrt{U}$。下面的单元把两者与朴素捷径 $R=U$ 放在一起比较。

```{.python .input #mdl-random-variables-quantiles-and-inverse-transform-sampling}
u = rng.uniform(size=10**6)
r = np.sqrt(u)                                         # R = F^{-1}(U)
print(f'P(R < 0.5): darts {np.mean(r_dart < 0.5):.3f}, sqrt(U) '
      f'{np.mean(r < 0.5):.3f}, naive U {np.mean(u < 0.5):.3f}')
print(f'mean distance: darts {r_dart.mean():.3f}, sqrt(U) {r.mean():.3f}')
```

两种合法方法一致。两者都把四分之一的距离放在 $0.5$ 以下，并且两者的平均距离都接近 $0.667$，这个数我们将在下一小节推导。朴素捷径 $U$ 把它一半的样本放在 $0.5$ 以下，因为它把距离均匀铺在 $[0,1]$ 上，忽略了靶盘在边缘附近的面积远大于中心附近这一事实。

## 均值与方差（Mean and Variance）

一份密度指定整个分布，然而两个概括数字常常告诉我们所需知道的大部分：分布以何处为中心，以及它铺开得有多宽。:numref:`sec_prob` 对离散变量引入了两者并说明了它们的用途；这里我们把它们推广到密度，并证明我们所依赖的代数法则。

### 均值（The Mean）

均值对 $X$ 的取值求平均，每一个按它的概率加权。对具有密度的变量，像前面那样把实线切成宽度为 $\epsilon$ 的分箱，表明位于 $\epsilon i$ 的分箱贡献它的值 $\epsilon i$ 乘以它的概率，大约是 $\epsilon\,p(\epsilon i)$，而所得的和趋于一个积分。因此 $X$ 的*均值*，或*期望*（expectation），是

$$
\mu_X=\mathbb{E}[X]=\sum_i x_i\,p_i\quad\textrm{(discrete)},\qquad
\mu_X=\mathbb{E}[X]=\int_{-\infty}^{\infty} x\,p(x)\,dx\quad\textrm{(density)}.
$$
:eqlabel:`eq_mdl-exp_def`

正如离散情形，均值充当平衡点：一根沿长度具有质量密度 $p$ 的细杆在 $\mu_X$ 处平衡。要使这个定义有意义，我们要求离散情形 $\sum_i|x_i|\,p_i<\infty$，以及对密度 $\int|x|\,p(x)\,dx<\infty$。当该条件失败时，均值不存在，我们很快就会遇到一份具体密度，那里正是如此。用同样的概率权重，我们可以直接对任何函数 $g(X)$ 求平均，

$$
\mathbb{E}[g(X)]=\sum_i g(x_i)\,p_i,\qquad
\mathbb{E}[g(X)]=\int_{-\infty}^{\infty} g(x)\,p(x)\,dx,
$$

再次要求 $|g|$ 的和或积分有限。注意这有多方便：我们用 $X$ 的概率给 $g$ 的值加权，而不必先求出变换后变量 $g(X)$ 的分布。这条法则著名地称为*无意识统计学家定律*（law of the unconscious statistician），因为它用起来如此自然，以至于人们很容易忘记它是一条定理，而不是 $\mathbb{E}[g(X)]$ 的定义。记住 $\mathbb{E}[g(X)]$ 一般不同于 $g(\mathbb{E}[X])$；当 $g$ 凸时，Jensen 不等式（Jensen's inequality）（:numref:`subsec_mdl-jensen`）告诉我们两者中哪一个更大。

对我们的飞镖，

$$
\mathbb{E}[R]=\int_0^1 r\cdot 2r\,dr=\tfrac23 .
$$

平均距离是 $0.667$，不是 $0.5$，再次因为靶盘在边缘附近的面积大于中心附近。也注意均值略低于中位数 $0.707$：相对少数落在中心附近的飞镖，把平均向下拉的幅度，大于它们移动中间值的幅度。

我们最常用的期望性质是线性。我们在 :numref:`sec_prob` 里依赖过它；这里我们证明它。

**命题（期望的线性）。** *对均值存在的随机变量 $X,Y$ 以及常数 $c,d$，*

$$
\mathbb{E}[cX+d]=c\,\mathbb{E}[X]+d,
\qquad
\mathbb{E}[X+Y]=\mathbb{E}[X]+\mathbb{E}[Y].
$$
:eqlabel:`eq_mdl-exp_linear`

**证明。** 两条恒等式都来自定义均值的和（或积分）的线性。对第一条，
$\mathbb{E}[cX+d]=\sum_i(cx_i+d)p_i = c\sum_i x_i p_i + d\sum_i p_i =
c\,\mathbb{E}[X]+d$，用了 $\sum_i p_i=1$。对第二条，设 $p_{ij}$ 是 $(X,Y)=(x_i,y_j)$ 的概率，即如 :numref:`sec_prob` 中这一对的联合分布（joint distribution）。把和拆开，并认出边缘分布（marginal distribution） $\sum_j p_{ij}=P(X=x_i)$ 与 $\sum_i p_{ij}=P(Y=y_j)$，得到

$$
\mathbb{E}[X+Y]=\sum_{i,j}(x_i+y_j)\,p_{ij}
=\sum_{i,j} x_i\,p_{ij} + \sum_{i,j} y_j\,p_{ij} = \mathbb{E}[X]+\mathbb{E}[Y].
$$

对密度，完全相同的计算在联合密度上用积分进行，联合密度是 $p_{ij}$ 的连续对应物，由 :numref:`sec_mdl-joint-distributions` 定义。 $\blacksquare$

关键在于，第二条恒等式完全不需要独立性（independence）：无论 $X$ 与 $Y$ 彼此依赖得多紧，和的均值都等于均值的和。每当我们把期望损失（loss）取成数据集（dataset）上的平均时，我们都在依赖这一事实。

### 方差与标准差（Variance and Standard Deviation）

均值告诉我们分布坐在何处，却对它在那里聚集得有多紧什么也不说。如 :numref:`sec_prob`，我们用到均值的平均平方距离来度量散布，称为*方差*，

$$\sigma_X^2 = \textrm{Var}(X) = \mathbb{E}\bigl[(X-\mu_X)^2\bigr],$$
:eqlabel:`eq_mdl-var_def`

它在 $\mathbb{E}[X^2]<\infty$ 时有定义。把平方展开并应用线性 :eqref:`eq_mdl-exp_linear`，把 $\mu_X$ 当作常数，得到一种通常容易计算得多的形式：平方的均值减去均值的平方，

$$
\textrm{Var}(X)
 = \mathbb{E}\bigl[X^2 - 2\mu_X X + \mu_X^2\bigr]
 = \mathbb{E}[X^2] - 2\mu_X\,\mathbb{E}[X] + \mu_X^2
 = \mathbb{E}[X^2] - \mu_X^2.
$$
:eqlabel:`eq_mdl-var_comp`

因此，对具有密度的变量，均值与方差由两个积分给出

$$
\mu_X = \int_{-\infty}^\infty x\,p(x)\,dx,
\qquad
\sigma^2_X = \int_{-\infty}^\infty x^2 p(x)\,dx - \mu_X^2 .
$$
:eqlabel:`eq_mdl-cont_mean_var`

对飞镖，$\mathbb{E}[R^2]=\int_0^1 r^2\cdot 2r\,dr=\tfrac12$，因此 $\textrm{Var}(R)=\tfrac12-\tfrac49=\tfrac1{18}\approx 0.056$。对 $[0,1]$ 上的均匀变量 $U$，$\mu_U=\int_0^1 u\,du=\tfrac12$，并且 $\textrm{Var}(U)=\tfrac13-\tfrac14=\tfrac1{12}$。

重新缩放单位或把数据中心化，都是仿射变换（affine transformation）。在仿射映射 $cX+d$ 下，平移 $d$ 从方差里掉出去，而尺度因子 $c$ 以平方出来。确实，线性给出 $\mu_{cX+d}=c\mu_X+d$，因此到均值的偏差是 $(cX+d)-\mu_{cX+d}=c(X-\mu_X)$；平方并取期望得到

$$
\textrm{Var}(cX+d) = c^2\,\textrm{Var}(X).
$$
:eqlabel:`eq_mdl-var_affine`

还有两条性质值得记住。第一，方差永不取负，并且它等于零当且仅当 $X$ 以概率一为常数，因为非负量 $(X-\mu_X)^2$ 的期望只有在该量以概率一为零时才能消失。第二，独立随机变量的方差相加（:numref:`sec_prob`）；我们将在 :numref:`subsec_mdl-covariance` 证明这一点，连同在变量相互作用时替换独立性的协方差（covariance）项。

因为方差把偏差平方，它携带平方单位，例如以美元度量的利润对应美元的平方。取它的平方根恢复原来的单位，并给出*标准差*（standard deviation），

$$
\sigma_X = \sqrt{\textrm{Var}(X)},
$$
:eqlabel:`eq_mdl-std_def`

它在仿射映射下按 $\sigma_{cX+d}=|c|\,\sigma_X$ 线性缩放。对我们的飞镖，$\sigma_R=\sqrt{1/18}\approx 0.236$，以靶盘半径为单位度量。

## 尾部（Tails）

标准差为均值周围的典型涨落设定一个自然尺度。下一个自然问题是：当我们只知道均值，或均值与方差时，能有多少概率坐在尾部很远处。两条经典不等式对每一个分布同时回答这个问题。两个界都相当粗糙，然而令人惊讶的是，在没有额外假设时它们已经是最紧的，一个简单的三点分布将证明这一点。然后我们转向一条既没有均值也没有方差的钟形密度，表明那两条假设一直在保护我们免于什么。

### 马尔可夫不等式与切比雪夫不等式（Markov's and Chebyshev's Inequalities）

第一个界只用均值，并适用于任何非负随机变量。它的证明只占一行，然而本章几乎每一个尾部界，都来自把它应用到变量的一个精心挑选的函数上。

**命题（马尔可夫不等式）。** *若 $X\ge 0$ 具有均值且 $t>0$，则*

$$
P(X \ge t) \le \frac{\mathbb{E}[X]}{t}.
$$
:eqlabel:`eq_mdl-markov`

**证明。** 设 $\mathbf{1}_{X\ge t}$ 是指示变量（indicator），当 $X\ge t$ 时等于 $1$，否则等于 $0$。则对每一个结果都有 $X \ge t\,\mathbf{1}_{X\ge t}$：当 $X\ge t$ 时右边是 $t\le X$，否则是 $0\le X$。对两边取期望并用 $\mathbb{E}[\mathbf{1}_{X\ge t}]=P(X\ge t)$，得到 $\mathbb{E}[X]\ge t\,P(X\ge t)$。 $\blacksquare$

几何上，在 $[0,\infty)$ 上，那个在 $t$ 以下为 $0$、从 $t$ 起为 $t$ 的阶跃函数，始终位于直线 $y=x$ 下方（:numref:`fig_mdl-prob-markov-step`），因此它的平均值 $t\,P(X\ge t)$ 必须始终位于 $X$ 的平均值下方。把 $t$ 设成均值的十倍，立刻给出一条经验法则：任何非负总体至多有十分之一能超过其平均的十倍，无论我们看的是收入、文件大小，还是梯度（gradient）范数（norm）。

![马尔可夫不等式的几何。对 $x\ge0$，阶跃函数 $t\,\mathbf{1}\{x\geq t\}$（橙色）位于直线 $y=x$（蓝色）下方，因此它的平均 $t\,P(X\geq t)$ 不能超过 $\mathbb{E}[X]$。阴影间隙是这个界让出去的部分。](../img/mdl-prob-markov-step.svg)
:label:`fig_mdl-prob-markov-step`

因为马尔可夫不等式只用均值，它必然粗糙。把它应用到平方偏差 $(X-\mu_X)^2$——其均值就是方差——就同时给两条尾定界。这一结果归功于 Bienaymé 与切比雪夫 :cite:`Chebyshev.1867`。

**命题（切比雪夫不等式）。** *对任何具有有限、非零方差的 $X$ 以及任何 $\alpha>0$，*

$$P\bigl(|X - \mu_X| \ge \alpha\sigma_X\bigr) \le \frac{1}{\alpha^2}.$$
:eqlabel:`eq_mdl-chebyshev`

**证明。** 变量 $Z=(X-\mu_X)^2$ 非负，均值为 $\textrm{Var}(X)=\sigma_X^2$，而事件 $|X-\mu_X|\ge\alpha\sigma_X$ 与事件 $Z\ge\alpha^2\sigma_X^2$ 相同。由于 $\sigma_X>0$，阈值 $t=\alpha^2\sigma_X^2$ 为正，因此马尔可夫不等式 :eqref:`eq_mdl-markov` 给出 $P(|X-\mu_X|\ge\alpha\sigma_X) \le \sigma_X^2/(\alpha^2\sigma_X^2) = 1/\alpha^2$。 $\blacksquare$

特别地，任何分布至多有 $1\%$ 能落在距其均值十个或更多标准差处。用绝对阈值 $\epsilon>0$ 代替 $\alpha\sigma_X$ 跑同一证明，得到一种等价形式，它只要求有限方差，并且也覆盖退化情形 $\sigma_X=0$：

$$
P\bigl(|X-\mu_X| \ge \epsilon\bigr) \le \frac{\textrm{Var}(X)}{\epsilon^2}.
$$

对我们的飞镖，$\mu_R=0.667$ 且 $\sigma_R=0.236$。均值以下两个标准差是 $0.195$，而以上两个则完全落在靶盘之外，因此 $P(|R-\mu_R|\ge 2\sigma_R)=P(R\le 0.195)=0.195^2\approx 0.038$，远小于切比雪夫的界 $\tfrac14$。

鉴于 $\tfrac14$ 对飞镖如此松，一个对每一个分布都成立的界还能再收紧吗？没有进一步假设就不能，而一个只支撑在三个点上的分布证明了这一点。设 $X$ 以概率 $q$ 各取一次值 $a-2$ 与 $a+2$，并以剩下的概率 $1-2q$ 取值 $a$，其中 $0<q\le\tfrac12$。我们称这为*三原子例子*（three-atom example）。由对称性它的均值是 $a$，而它的方差是 $\textrm{Var}(X)=\mathbb{E}[(X-a)^2]=4q+4q=8q$，因此 $\sigma_X=2\sqrt{2q}$。取 $\alpha=2$。当 $q$ 收缩时，阈值 $2\sigma_X=4\sqrt{2q}$ 随之收缩，而两个外侧原子固定在距 $a$ 为 $2$ 处。:numref:`fig_mdl-prob-chebyshev` 展示由此产生的三种情形。当 $q>\tfrac18$ 时，阈值超过 $2$，因此两个外侧原子都不落入尾部，概率是 $0$。在 $q=\tfrac18$ 时，阈值正好落在 $2$，给出 $\sigma_X=1$，并把 $a\pm 2$ 放在距均值两个标准差处；两个外侧原子现在都计入，它们的总概率是 $2q=\tfrac14$，切比雪夫的界以等式成立。当 $q<\tfrac18$ 时，两个外侧原子仍位于阈值之外，而它们合起来的质量 $2q$ 落到 $\tfrac14$ 以下。

![三原子例子上的切比雪夫界：质量 $q$、$1-2q$、$q$ 画成位于 $a-2$、$a$、$a+2$ 的竖直条，阈值距离 $\alpha\sigma_X=4\sqrt{2q}$（$\alpha=2$）标成从 $a-\alpha\sigma_X$ 到 $a+\alpha\sigma_X$ 的水平括号。三个面板展示情形 $q>1/8$、$q=1/8$（此时界以等式达到）以及 $q<1/8$。橙色原子位于阈值或阈值之外，并计入事件 $|X-a|\ge\alpha\sigma_X$。](../img/mdl-prob-chebyshev.svg)
:label:`fig_mdl-prob-chebyshev`

同一构造对每一个 $\alpha\ge 1$ 都成立。选取 $q=1/(2\alpha^2)$，它至多是 $\tfrac12$，给出 $\sigma_X=2\sqrt{2q}=2/\alpha$，因此阈值 $\alpha\sigma_X=2$ 正好落在外侧原子上，并且 $P(|X-a|\ge\alpha\sigma_X)=2q=1/\alpha^2$。等式成立，证明没有任何小于 $1/\alpha^2$ 的常数能对所有分布都有效。（对 $\alpha<1$，界超过 $1$，什么也不说。）

因此切比雪夫不等式抓住了在给定方差的所有分布上的最坏情形。对我们通常遇到的分布，它相当松。均值为 $\mu$、标准差为 $\sigma$ 的高斯，即密度为 $e^{-(x-\mu)^2/(2\sigma^2)}/(\sigma\sqrt{2\pi})$ 的钟形曲线，在 :numref:`subsec_mdl-gaussian-clt` 里完整研究，它放到两个和三个标准差之外的概率，远少于切比雪夫所允许的：

| 与均值的距离 | 切比雪夫界 | 高斯 |
|:--|--:|--:|
| $2\sigma$ 或更远 | $25\%$ | $4.6\%$ |
| $3\sigma$ 或更远 | $11\%$ | $0.27\%$ |

最坏情形的分布把它全部的尾部质量集中在单独一个距离上，正如我们的三原子例子。典型分布把它们的尾铺开，并迅速把它们削薄。

### 重尾（Heavy Tails）

切比雪夫不等式要求有限方差，而均值本身要求 $\int|x|\,p(x)\,dx<\infty$。令人惊讶的是，两条条件都可以对一条光滑、看起来无害的钟形曲线失败。*柯西分布*（Cauchy distribution）具有密度

$$
p(x)=\frac{1}{\pi(1+x^2)} .
$$

这是一份合法密度，因为 $\int_{-\infty}^\infty\frac{dx}{1+x^2}=[\arctan
x]_{-\infty}^{\infty}=\pi$。与高斯不同——高斯的尾像 $e^{-x^2/2}$ 那样骤降——柯西的尾只按代数速率衰减，像 $1/(\pi x^2)$。二阶矩（second moment）先失败。在 $[-L,L]$ 上积分给出

$$
\int_{-L}^{L} x^2 p(x)\,dx=\frac{2}{\pi}\bigl(L-\arctan L\bigr),
$$

它在 $L=10$、$100$ 与 $1000$ 处分别等于 $5.43$、$62.7$ 与 $636$，并且无界增长，因为被积函数 $x^2/(\pi(1+x^2))$ 趋近非零常数 $1/\pi$。因此 $\mathbb{E}[X^2]=\infty$，柯西分布没有有限方差。

均值以更微妙的方式失败。因为被积函数 $x\,p(x)$ 是奇函数，人们很容易由对称性宣布均值为 $0$，并且确实对每一个 $L$ 都有 $\int_{-L}^{L}x\,p(x)\,dx=0$。然而，期望的定义要求绝对收敛（absolute convergence），并且

$$
\int_{-L}^{L}|x|\,p(x)\,dx=\frac1\pi\log(1+L^2)
$$

随 $L\to\infty$ 无界增长。因此，柯西均值不存在。没有绝对收敛时，积分的值依赖于极限如何取：例如在偏斜区间 $[-L,2L]$ 上，

$$
\int_{-L}^{2L}x\,p(x)\,dx=\frac{1}{2\pi}\log\frac{1+4L^2}{1+L^2}
\;\xrightarrow[L\to\infty]{}\;\frac{\log 2}{\pi}\approx0.221 .
$$

没有均值可以安定下来，那么当我们平均独立的柯西抽取时会发生什么？人们仍可能希望，平均 $1000$ 次抽取会比单次抽取更接近 $0$，而单次抽取以概率 $P(|X|>1)=1-\tfrac2\pi\arctan 1=\tfrac12$ 落在 $[-1,1]$ 之外。下面的单元画出 $10^5$ 次柯西抽取的运行均值（running mean），并排画出 $10^5$ 次标准高斯抽取的运行均值，然后计数 $1000$ 个单独平均（每个对 $1000$ 次柯西抽取）里仍有多少距 $0$ 远于 $1$。

```{.python .input #random-variables-cauchy-diverges}
n = 10**5
idx = np.unique(np.logspace(0, 5, 500).astype(int)) - 1  # log-spaced n
running_mean = lambda x: (np.cumsum(x) / np.arange(1, n + 1))[idx]
d2l.plot(idx + 1, [running_mean(rng.standard_normal(n)),
                   running_mean(rng.standard_cauchy(n))],
         'n', 'running mean', legend=['Gaussian', 'Cauchy'],
         xscale='log', ylim=[-4, 4], figsize=(5, 3))
averages = rng.standard_cauchy((1000, 1000)).mean(axis=1)
print(f'averages of 1000 Cauchy draws with |average| > 1: '
      f'{np.mean(np.abs(averages) > 1):.2f}')
```

高斯运行均值平滑地安定向 $0$。柯西运行均值从不安定：它以突然的跳跃猛冲，每一次都由单独一次极端抽取触发，而一次量级为一的跳跃可以在任何 $n$ 处袭来。平均完全没有带来改进。$1000$ 次抽取的平均里大约一半仍距 $0$ 远于 $1$，与单次抽取的比例相符。事实上，如我们不加证明地陈述，$n$ 个独立标准柯西变量的平均，与单独一个标准柯西变量具有相同的分布。

一个分布称为*重尾*，当它的尾衰减得比每一个指数 $e^{-\lambda t}$（$\lambda>0$）都慢。幂律（power-law）尾——其中 $P(|X|>t)$ 像 $t^{-\alpha}$ 那样衰减——是典范例子：它们迫使每一个满足 $k\ge\alpha$ 的矩（moment） $\mathbb{E}[|X|^k]$ 为无穷，柯西分布对应 $\alpha=1$。然而重尾并不自动意味着无穷矩；对数正态分布（log-normal distribution），我们在 :numref:`subsec_mdl-change-of-variables` 里推导它，是重尾的，却具有全部有限矩。重尾在深度学习（deep learning）里要紧，因为对它们的样本平均收敛缓慢，或根本不收敛。例如，小批量（minibatch）梯度噪声已被论证为重尾 :cite:`Simsekli.Sagun.Gurbuzbalaban.2019`，练习 :exref:`ex_mdl-random-variables-heavy-tail-averages` 让你检验这一假设。

本节的一切都一次处理一个数，而我们的飞镖落在一个平面上，有两个坐标。这两个坐标原来不相关（uncorrelated）却远非独立，要弄清这一点需要平面上的密度，我们在 :numref:`sec_mdl-joint-distributions` 里着手。

## 小结

连续随机变量给每一个单独取值指定概率零，因此我们通过密度——单位长度上的概率——来描述它的分布。把密度在一个区间上积分给出该区间的概率，累积分布函数从左到右累积这块面积，并且 $F'=p$，而把累积分布函数反过来，就把均匀噪声变成来自该分布的样本。马尔可夫不等式与切比雪夫不等式只用均值或方差，就给任何分布的尾定界；切比雪夫的界在最坏情形下是紧的，对典型分布却是松的。像柯西这样的重尾分布既没有均值也没有方差，平均它们的抽取对缩小散布毫无作用。最重要的是，把马尔可夫不等式带向前：:numref:`sec_mdl-concentration-generalization` 里每一个尾部界都从它下降而来。

## 练习

1. **幂律尾。** 设 $X$ 具有密度：对 $x \ge 1$，$p(x) = 1/x^2$，否则 $p(x) = 0$。
    1. 验证 $p$ 是一份密度，并计算 $P(X > 2)$ 以及每一个实数 $x$ 处的累积分布函数 $F(x)$。
    1. 求出 $u \in (0, 1)$ 上的分位数函数 $F^{-1}(u)$、中位数，以及另外两个四分位数。为这个分布写下 :numref:`fig_mdl-prob-inverse-transform` 的逆变换采样器 $X = F^{-1}(U)$。
    1. 证明 $\mathbb{E}[X] = \infty$。把 $X$ 裁剪到水平 $c > 1$，正如梯度裁剪（gradient clipping）对梯度范数所做的，给出 $\min(X, c)$。计算 $\mathbb{E}[\min(X, c)]$，并描述它如何随 $c$ 增长。
    1. 对柯西密度 $p_C(x) = 1/\bigl(\pi(1+x^2)\bigr)$，推导正文所引用的 $\int_{-L}^{L} x\,p_C(x)\,dx$ 与 $\int_{-L}^{2L} x\,p_C(x)\,dx$ 的值，以及它们在 $L \to \infty$ 时的极限。这两个极限对柯西分布的均值说明什么？为什么对 (a) 中非负变量 $X$ 的均值，不会出现这种歧义？
   :exlabel:`ex_mdl-random-variables-power-law-tail`

1. **修正高斯（Rectified Gaussian）。** 设 $X \sim \mathcal{N}(0, 1)$ 具有标准高斯密度 $p_X(x) = \tfrac{1}{\sqrt{2\pi}}e^{-x^2/2}$ 与累积分布函数 $\Phi(x) = \int_{-\infty}^x p_X(t)\,dt$，并设 $Y = \max(0, X)$。这是带有标准正态预激活（pre-activation）的 ReLU 单元的输出，是初始化时一个单元的常用模型。
    1. 用 $\Phi$ 表达累积分布函数 $F_Y$ 并画出它。$Y$ 在何处有原子，其质量是多少？$Y$ 是离散的，具有密度，还是混合的？
    1. 解释为什么 $Y$ 没有密度。对一个严格单调、连续可微的变换 $Y = g(X)$，:numref:`subsec_mdl-change-of-variables` 的换元（change of variables）法则给出密度 $p_Y(y) = p_X(g^{-1}(y))\,|(g^{-1})'(y)|$。它的哪一条假设对 ReLU 失败？
    1. 对阈值 $c > 0$ 裁剪到 $[-c, c]$，正如 hard-tanh 激活（activation）对 $c = 1$ 所做的，给出 $C = \min(\max(X, -c), c)$。写下 $C$ 的累积分布函数，并找出使 $C$ 的原子合起来持有 $10\%$ 概率的阈值 $c$。该方程没有闭式（closed form）解；使用 $\Phi$ 的表列值，或 `math.erf` 连同 $\Phi(z) = \tfrac12\bigl(1 + \operatorname{erf}(z/\sqrt{2})\bigr)$。
    1. 证明 $\mathbb{E}[Y^2] = \tfrac12$ 以及 $\mathbb{E}[Y] = 1/\sqrt{2\pi}$。提示：写下 $X^2 = Y^2 + \min(0, X)^2$ 并使用 $X$ 的对称性。:numref:`subsec_he_init` 的 He 初始化（He initialization）把权重方差乘以 $2$；这个因子补偿这两个矩中的哪一个？
   :exlabel:`ex_mdl-random-variables-rectified-gaussian`

1. [code] **逻辑斯谛分布（logistic distribution）与校准（calibration）。** 逻辑斯谛分布具有累积分布函数 $F(x) = \operatorname{sigmoid}(x) = 1/(1 + e^{-x})$。
    1. 用 :eqref:`eq_mdl-cdf_deriv` 求出它的密度以及它的分位数函数。它的四分位数是什么？
    1. 设 $X$ 具有连续、严格递增的累积分布函数 $F$。证明 $F(X)$ 在 $[0, 1]$ 上均匀。这是逆变换采样的逆命题。
    1. 一个概率回归模型对每个输入 $i$ 预测目标 $y_i$ 的一份逻辑斯谛分布，中心在正确位置 $\mu_i$，但尺度为 $s$，也就是累积分布函数 $\operatorname{sigmoid}\bigl((y - \mu_i)/s\bigr)$。实际误差 $y_i - \mu_i$ 服从标准逻辑斯谛分布。用 (a) 的分位数函数抽取 $10^4$ 个误差，对 $s \in \{0.5, 1, 2\}$ 计算 $u_i = \operatorname{sigmoid}\bigl((y_i - \mu_i)/s\bigr)$，并画出 $u_i$ 的三张直方图。哪一种形状揭示预测分布过窄，哪一种揭示分布过宽？这类直方图是对概率预测校准的标准检查 :cite:`Gneiting.Balabdaoui.Raftery.2007`。
   :exlabel:`ex_mdl-random-variables-logistic-calibration`

1. **单侧切比雪夫。** ● 切比雪夫不等式 :eqref:`eq_mdl-chebyshev` 同时给两条尾定界。Cantelli 不等式（Cantelli's inequality）给一条尾定界：对具有均值 $\mu$ 与方差 $\sigma^2$ 的 $X$，以及对每一个 $t > 0$，

   $$P(X - \mu \ge t) \le \frac{\sigma^2}{\sigma^2 + t^2}.$$

    1. 对每一个 $u \ge 0$，把马尔可夫不等式 :eqref:`eq_mdl-markov` 应用到 $(X - \mu + u)^2$，证明 $P(X - \mu \ge t) \le (\sigma^2 + u^2)/(t + u)^2$。选取 $u$ 以证明 Cantelli 不等式。
    1. 对 $t = \alpha\sigma$ 写出这个界，并在 $\alpha = 1$ 与 $\alpha = 2$ 处与 :eqref:`eq_mdl-chebyshev` 比较。
    1. 对给定的 $\mu$、$\sigma$ 与 $t$，找出一个两点上的分布，具有均值 $\mu$ 与方差 $\sigma^2$，并且达到这个界。
   :exlabel:`ex_mdl-random-variables-one-sided-chebyshev`

1. [extended] **重尾的平均。** ●● :citet:`Simsekli.Sagun.Gurbuzbalaban.2019` 论证深度网络中随机梯度下降（stochastic gradient descent, SGD）的梯度噪声是重尾的，并且用 $\alpha$-稳定分布（$\alpha$-stable distribution）——对 $\alpha < 2$ 其方差无穷——比用高斯描述得更好。这个项目测量蒙特卡洛（Monte Carlo）平均在该情形下如何表现，然后在一个小模型上检验这一前提。帕累托密度（Pareto density） $p(x) = \alpha x^{-\alpha-1}$（$x \ge 1$，$\alpha > 0$）把问题 :exref:`ex_mdl-random-variables-power-law-tail` 的密度作为 $\alpha = 1$ 的情形包含在内。
    1. 把问题 :exref:`ex_mdl-random-variables-power-law-tail`b 与 c 推广到这个家族：证明 $\mathbb{E}[X^k] < \infty$ 恰好当 $k < \alpha$，对 $\alpha > 1$ 计算均值 $\mu$，并写下逆变换采样器。
    1. 设 $1 < \alpha < 2$，因此均值有限但方差不是。证明当 $n t^{-\alpha}$ 很小时，$n$ 次独立抽取中最大的一次以接近 $n t^{-\alpha}$ 的概率超过 $t$，并找出最大抽取通常达到的尺度 $t_n$。启发式地论证，样本均值的误差 $|\bar X_n - \mu|$ 是 $n^{1/\alpha - 1}$ 阶，而不是 $n^{-1/2}$。Simsekli 等人援引的广义中心极限定理（generalized central limit theorem）使这个论证变得精确。
    1. 对 $\alpha \in \{1.5, 2.5, 3\}$ 与 $n \in \{10, 10^2, \ldots, 10^5\}$，在 $400$ 次重复上估计 $|\bar X_n - \mu|$ 的中位数，并拟合中位数误差的对数对 $\log n$ 的斜率。把 $\alpha = 1.5$ 处的斜率与 (b) 的速率 $n^{1/\alpha - 1}$ 比较。把 $\alpha = 2.5$ 与 $\alpha = 3$ 处的斜率与方差有限时成立的速率 $n^{-1/2}$ 比较。
    1. 在每一次重复里，形成区间 $\bar X_n \pm 1.96\,\hat\sigma_n/\sqrt{n}$，其中 $\hat\sigma_n$ 是样本标准差（sample standard deviation）；对高斯平均，它以大约 $95\%$ 的概率覆盖 $\mu$。记录它覆盖 $\mu$ 的频率。解释在 $\alpha = 1.5$ 与 $n = 10^5$ 处的覆盖，鉴于每一次运行里 $\hat\sigma_n$ 都有限。这对由重尾样本——例如小批量梯度——算出的误差条（error bar）意味着什么？
    1. Hill 估计量（Hill estimator） :cite:`Hill.1975` 从 $m$ 个正抽取 $X_{(1)} \ge X_{(2)} \ge \cdots \ge X_{(m)}$ 中最大的 $k$ 个估计尾指数（tail index），为

       $$\hat\alpha_k = \Bigl(\frac1k \sum_{i=1}^k \log\frac{X_{(i)}}{X_{(k+1)}}\Bigr)^{-1}.$$

       在 $10^5$ 次帕累托抽取上对 $\alpha \in \{1.5, 3\}$ 与 $k \in \{10^2, 10^3, 10^4\}$ 检查它。然后训练 :numref:`sec_softmax_concise` 的 softmax 回归（softmax regression）。在训练好的参数（parameter）处，对批量大小（batch size） $32$ 与 $256$，在 $1000$ 个小批量上收集小批量梯度与全批量（full-batch）梯度之差的坐标。对两种批量大小，画出它们绝对值的 $\hat\alpha_k$ 对 $k$。估计是否低于 $2$？结论对 $k$ 的依赖有多大？
   :exlabel:`ex_mdl-random-variables-heavy-tail-averages`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/415)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1094)
:end_tab:


:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1095)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1095)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §36.1]{.kicker}

随机变量：密度、累积分布、矩与尾部界（Random Variables: Densities, Cumulative Distributions, Moments, and Tail Bounds）<br>**概率密度 $p(x)$ · CDF $F'(x) = p(x)$ · 逆变换采样 · 期望与方差 · 马尔可夫与切比雪夫 · 重尾**
:::
:::

::: {.slide title="飞镖落在距离 0.5：概率是多少？（A Dart Lands at Distance 0.5: What Was the Probability?）"}
[连续悖论]{.kicker}

::: {.cols .vc}
::: {.col}
- **连续结果：** 一支均匀落在单位圆盘上的飞镖，径向距离 $R \in [0, 1]$，圆盘面积份额为 $P(R \le r) = r^2$。
- **围绕 $r = 0.5$ 收缩的分箱：** 当分箱宽度 $\epsilon$ 从 $0.1 \to 0.01 \to 0.001$ 收缩时，概率 $P(R \in \text{bin})$ 同样收缩，而比值 $P/\epsilon = 1$ 保持不变。
- **概率为零 $\ne$ 不可能：** 每一个单独的点都有 $P(R = r) = 0$，因为点的宽度为零，然而概率以有限的局部速率累积。
:::

::: {.col .fig .big}
@fig:ch36-prob-dart-bins
:::
:::
:::

::: {.slide title="概率密度是单位长度上的概率（Probability Density Is Probability per Unit Length）"}
[局部累积速率]{.kicker}

::: {.cols .vc}
::: {.col}
$$p(x) = \lim_{\epsilon \downarrow 0} \frac{P(x \le X < x + \epsilon)}{\epsilon}$$

- **推导飞镖的密度：** 把 $P(r \le R < r+\epsilon) = (r+\epsilon)^2 - r^2 = 2r\epsilon + \epsilon^2$ 除以 $\epsilon$，在 $[0, 1]$ 上得到 $p(r) = 2r$。
- **几何含义：** 密度随 $r$ 线性增长，因为圆环周长 $2\pi r$ 在外缘附近更大。
- **速率，不是概率：** 密度可以超过 $1$（例如 $p(0.9) = 1.8$，或在 $[0, 0.1]$ 上 $p(x) = 10$）。
:::

::: {.col .fig}
@fig:ch36-prob-dart-density
:::
:::
:::

::: {.slide title="作为密度曲线下面积的概率（Probability as Area Under the Density Curve）"}
[正式积分定义]{.kicker}

::: {.cols .vc}
::: {.col}
- 把 $(a, b]$ 划分成宽度为 $\epsilon$ 的分箱，并把它们的概率 $\sum_i \epsilon\,p(\epsilon i)$ 加起来，形成收敛到定积分的黎曼和：
  $$P(X \in (a, b]) = \int_a^b p(x)\,dx$$
- **两条条件定义任何合法密度：**
  1. **非负性：** 对所有 $x \in \mathbb{R}$，$p(x) \ge 0$。
  2. **总面积为一：** $\int_{-\infty}^{\infty} p(x)\,dx = 1$。
- **飞镖外环：** $\int_{0.5}^1 2r\,dr = [r^2]_{0.5}^1 = 0.75$——整整四分之三的靶盘位于一半半径之外。
:::

::: {.col .fig}
@fig:mdl-prob-pdf-area
:::
:::
:::

::: {.slide title="模拟飞镖靶盘：从分箱到比值（Simulating the Dart Board: From Bins to Ratios）"}
[蒙特卡洛验证]{.kicker}

要在不用公式的情况下把飞镖均匀掷向单位圆盘，我们在外围正方形 $[-1, 1]^2$ 上均匀抽样，留下 $x^2 + y^2 \le 1$ 内的点，并把 $r = 0.5$ 处的分箱频率除以宽度 $\epsilon$：

@random-variables-density-to-probability

::: {.d2l-note}
**有限样本的分箱噪声：** 把 $\epsilon$ 收窄十倍，命中计数也缩小十倍（$3.14 \times 10^6$ 支飞镖里只有 $\sim 3{,}100$ 支落入 $\epsilon = 0.001$ 的分箱），使经验比值在 $p(0.5) = 1$ 附近波动几个百分点。
:::
:::

::: {.slide title="深度学习中的原子、密度与混合变量（Atoms, Densities, and Mixed Variables in Deep Learning）"}
[离散、连续与混合]{.kicker}

::: {.cols .vc}
::: {.col}
- **原子与密度：** 满足 $P(X = x) > 0$ 的点 $x$ 是一个**原子**（离散类别标签 $Y \in \{1,\dots,K\}$），而纯连续权重 $W_{ij} \sim \mathcal{N}(0, \sigma^2)$ 没有原子。
- **混合分布（修正高斯 / ReLU）：** 把 $X \sim \mathcal{N}(0, 1)$ 穿过 $Y = \max(0, X)$，把所有负输入坍缩到一个**原子 $P(Y = 0) = 1/2$** 上。
- **正半轴：** 剩下 $50\%$ 的概率以高斯密度 $\frac{1}{\sqrt{2\pi}}e^{-y^2/2}$ 连续铺在 $(0, \infty)$ 上。
:::

::: {.col .fig .big}
@fig:ch36-prob-mixed-relu
:::
:::
:::

::: {.slide title="累积分布函数（CDF）（The Cumulative Distribution Function (CDF)）"}
[统一离散、连续与混合变量]{.kicker}

::: {.cols .vc}
::: {.col}
$$F(x) = P(X \le x) = \int_{-\infty}^x p(t)\,dt$$

- **普遍规则：** 每一个 CDF 都单调不减、右连续（$\lim_{y \downarrow x} F(y) = F(x)$），并从 $F(-\infty) = 0$ 走到 $F(+\infty) = 1$。
- **视觉签名：** 连续密度对应光滑曲线（$F(r) = r^2$），离散原子对应阶梯，混合 ReLU 输出对应跳跃加上平滑攀升。
:::

::: {.col .fig}
@fig:ch36-prob-cdf-types
:::
:::
:::

::: {.slide title="密度是 CDF 的导数（The Density Is the Derivative of the CDF）"}
[微积分基本定理]{.kicker}

::: {.cols .vc}
::: {.col}
- **命题：** 若 $X$ 具有在 $x$ 处连续的密度 $p$，则 $F$ 在 $x$ 处可微，并且
  $$F'(x) = p(x)$$
- **证明思路：** 由于 $F(x) = \int_{-\infty}^x p(t)\,dt$ 是至此面积函数，微积分基本定理给出 $F'(x) = p(x)$。因为单独的点携带零质量，
  $$\frac{P(x \le X < x + \epsilon)}{\epsilon} = \frac{F(x + \epsilon) - F(x)}{\epsilon} \xrightarrow{\epsilon \downarrow 0} F'(x)$$
- **面积–斜率对偶：** 左边的阴影面积 $\int_a^b p(x)\,dx$ 等于右边的竖直上升 $F(b) - F(a)$。
:::

::: {.col .fig}
@fig:mdl-prob-pdf-cdf
:::
:::
:::

::: {.slide title="分位数、四分位数与逆变换采样（Quantiles, Quartiles, and Inverse-Transform Sampling）"}
[把均匀噪声变成目标样本]{.kicker}

::: {.cols .vc}
::: {.col}
- **分位数函数 $F^{-1}(u)$：** $F$ 把一个值 $x$ 映到概率水平 $u \in (0, 1)$，而它的逆 $F^{-1}(u)$ 返回分布中比例 $u$ 落在其下的阈值。
  - 飞镖（$F(r) = r^2 \implies F^{-1}(u) = \sqrt{u}$）：四分位数是 $0.50$、**中位数 $\sqrt{0.5} \approx 0.707$**，以及 $0.866$。
- **命题（逆变换采样）：** 若 $U \sim \mathrm{Unif}(0, 1)$，则 $X = F^{-1}(U)$ 具有 CDF $F$：
  $$P\bigl(F^{-1}(U) \le x\bigr) = P\bigl(U \le F(x)\bigr) = F(x)$$
- 在 $p = F'$ 大的地方，$F$ 陡升，并把均匀的竖直水平压缩成密集的水平样本。
:::

::: {.col .fig}
@fig:mdl-prob-inverse-transform
:::
:::
:::

::: {.slide title="为什么朴素捷径 R = U 在圆盘上失败（Why the Naive Shortcut R = U Fails on the Disk）"}
[采样陷阱与验证]{.kicker}

把 $10^6$ 次逆变换抽取 $R = \sqrt{U}$，与二维拒绝采样（rejection sampling）的飞镖以及朴素捷径 $R = U$ 比较：

@mdl-random-variables-quantiles-and-inverse-transform-sampling

::: {.d2l-note .warn}
**$R = U$ 的几何扭曲：** 令 $R = U$ 把径向距离均匀铺在 $[0, 1]$ 上，把 $50\%$ 的飞镖放进 $r < 0.5$ 而不是 $25\%$，并低估平均半径（$0.500$ 对 $0.667$）。
:::
:::

::: {.slide title="期望：分布的质心（Expectation: The Center of Mass of a Distribution）"}
[一阶矩与无意识统计学家定律]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mu_X = \mathbb{E}[X] = \int_{-\infty}^{\infty} x\,p(x)\,dx, \qquad \mathbb{E}[g(X)] = \int_{-\infty}^{\infty} g(x)\,p(x)\,dx$$

- **飞镖均值与中位数：** $\mathbb{E}[R] = \int_0^1 r(2r)\,dr = \frac{2}{3} \approx 0.667$，略低于中位数 $\sqrt{0.5} \approx 0.707$，因为长的左尾把质心（center of mass）向内拉。
- **无意识统计学家定律（LOTUS）与存在性：** 任何函数 $g(X)$ 都可以直接对 $p(x)$ 求平均，而不必推导 $p_{g(X)}$，只要 $\int |g(x)|\,p(x)\,dx < \infty$。
:::

::: {.col .fig}
@fig:ch36-prob-mean-lotus
:::
:::
:::

::: {.slide title="期望的线性不需要独立性（Linearity of Expectation Needs No Independence）"}
[均值的代数]{.kicker}

**命题（期望的线性）：** 对任何具有有限均值的随机变量 $X, Y$ 以及常数 $c, d \in \mathbb{R}$，

$$\mathbb{E}[cX + d] = c\,\mathbb{E}[X] + d, \qquad \mathbb{E}[X + Y] = \mathbb{E}[X] + \mathbb{E}[Y]$$

::: {.cols}
::: {.col}
- **可加性的证明：** 用联合分布 $p_{ij} = P(X=x_i, Y=y_j)$ 给 $x_i + y_j$ 加权，并分别对每一个和做边缘化（marginalization），得到
  $$\sum_{i,j} (x_i + y_j)p_{ij} = \sum_i x_i \underbrace{\sum_j p_{ij}}_{p_X(x_i)} + \sum_j y_j \underbrace{\sum_i p_{ij}}_{p_Y(y_j)}$$
:::

::: {.col}
- **为什么这在深度学习里要紧：**
  - $\mathbb{E}[X + Y] = \mathbb{E}[X] + \mathbb{E}[Y]$ **即便 $X$ 与 $Y$ 强烈相依也成立**。
  - 在相关的小批量或词元（token）序列上的期望平均损失，始终等于各个期望损失的平均。
:::
:::
:::

::: {.slide title="方差与标准差（Variance and Standard Deviation）"}
[二阶中心矩]{.kicker}

::: {.cols .vc}
::: {.col}
$$\sigma_X^2 = \mathrm{Var}(X) = \mathbb{E}\bigl[(X - \mu_X)^2\bigr] = \mathbb{E}[X^2] - \mu_X^2$$

- **仿射变换法则：** 平移 $d$ 不改变散布，而按 $c$ 缩放会把方差平方（$\mathrm{Var}(cX + d) = c^2\,\mathrm{Var}(X)$ 以及 $\sigma_{cX + d} = |c|\,\sigma_X$）。
- **算例基准：** 飞镖半径 $R$ 有 $\mathbb{E}[R^2] = 1/2 \implies \mathrm{Var}(R) = 1/2 - 4/9 = 1/18$（$\sigma_R \approx 0.236$）；均匀 $U(0, 1)$ 有 $\mathrm{Var}(U) = 1/3 - 1/4 = 1/12$。
:::

::: {.col .fig}
@fig:ch36-prob-var-affine
:::
:::
:::

::: {.slide title="马尔可夫不等式：仅由均值得到的尾部界（Markov's Inequality: Tail Bounds from the Mean Alone）"}
[一切集中界（concentration bound）的祖先]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(X \ge t) \le \frac{\mathbb{E}[X]}{t} \quad \text{for } X \ge 0,\ t > 0$$

- **一行证明：** 由于 $X \ge t\,\mathbf{1}_{X \ge t}$ 对每一个结果 $X \ge 0$ 逐点成立，取期望给出 $\mathbb{E}[X] \ge t\,P(X \ge t)$。
- **经验法则与谱系：** 任何非负总体至多有 $10\%$ 能超过其平均的 $10\times$；把马尔可夫应用到 $(X-\mu)^2$ 得到切比雪夫，应用到 $e^{\lambda X}$ 得到 Chernoff/Hoeffding。
:::

::: {.col .fig}
@fig:ch36-prob-markov-step
:::
:::
:::

::: {.slide title="切比雪夫不等式及其三原子尖锐性（Chebyshev's Inequality and Its Three-Atom Sharpness）"}
[双侧方差界]{.kicker}

::: {.cols .vc}
::: {.col}
- **命题（切比雪夫不等式）：** 对任何具有有限方差 $\sigma_X^2 > 0$ 的 $X$ 以及任何 $\alpha > 0$，
  $$P\bigl(|X - \mu_X| \ge \alpha\sigma_X\bigr) \le \frac{1}{\alpha^2}$$
- **证明：** 把马尔可夫不等式应用到非负变量 $Z = (X - \mu_X)^2$（其均值为 $\sigma_X^2$），阈值取 $t = \alpha^2\sigma_X^2$。
- **为什么 $1/\alpha^2$ 不能再改进：** 位于 $a - 2, a, a + 2$、概率为 $q, 1-2q, q$ 的三原子分布具有 $\sigma_X = 2\sqrt{2q}$。令 $q = \frac{1}{2\alpha^2}$ 把外侧原子正好放在 $\alpha\sigma_X = 2$，达到精确等式 $P(|X - a| \ge \alpha\sigma_X) = 2q = 1/\alpha^2$。
:::

::: {.col .fig}
@fig:mdl-prob-chebyshev
:::
:::
:::

::: {.slide title="最坏情形与典型尾部（Worst-Case vs. Typical Tails）"}
[切比雪夫与光滑分布]{.kicker}

切比雪夫不等式必须覆盖那种把全部尾部质量正好堆在阈值 $\pm \alpha\sigma$ 处的最坏情形分布。光滑分布削薄得快得多：

| 与均值的距离 $|X - \mu|$ | 切比雪夫上界（$1/\alpha^2$） | 飞镖距离 $R$（$p(r)=2r$） | 高斯 $\mathcal{N}(\mu, \sigma^2)$ |
| :--- | ---: | ---: | ---: |
| $\ge 2\sigma$ ($\alpha = 2$) | $25.0\%$ | $3.8\%$ ($R \le 0.195$) | $4.55\%$ |
| $\ge 3\sigma$ ($\alpha = 3$) | $11.1\%$ | $0.0\%$（在 $[0,1]$ 之外） | $0.27\%$ |
| $\ge 5\sigma$ ($\alpha = 5$) | $4.0\%$ | $0.0\%$ | $5.7 \times 10^{-5}\%$ |
| $\ge 10\sigma$ ($\alpha = 10$) | $1.0\%$ | $0.0\%$ | $1.5 \times 10^{-21}\%$ |

::: {.d2l-note}
**无分布界的价值：** 尽管 $1/\alpha^2$ 对单独一个高斯是松的，把它应用到样本平均 $\bar{X}_n$（其方差为 $\sigma^2/n$）就足以对*任何*有限方差分布证明弱大数定律（Weak Law of Large Numbers）。
:::
:::

::: {.slide title="重尾与柯西分布（Heavy Tails and the Cauchy Distribution）"}
[当矩不存在时]{.kicker}

::: {.cols .vc}
::: {.col}
$$p(x) = \frac{1}{\pi(1 + x^2)}, \qquad x \in \mathbb{R}$$

- **无穷二阶矩（$\mathbb{E}[X^2] = \infty$）：** 因为尾按代数速率像 $1/(\pi x^2)$ 那样衰减，$\int_{-L}^L x^2 p(x)\,dx = \frac{2}{\pi}(L - \arctan L) \to \infty$。
- **未定义的均值（$\mathbb{E}[|X|] = \infty$）：** 由于 $\int_{-L}^L |x|\,p(x)\,dx = \frac{1}{\pi}\log(1+L^2) \to \infty$，非对称极限 $[-L, 2L]$ 把 $\int x\,p(x)\,dx$ 移到 $\frac{\log 2}{\pi} \approx 0.221$。
:::

::: {.col .fig}
@fig:ch36-prob-cauchy-tail
:::
:::
:::

::: {.slide title="当平均失败时：高斯与柯西抽取（When Averaging Fails: Gaussian vs. Cauchy Draws）"}
[大数定律（law of large numbers）的崩溃]{.kicker}

::: {.cols .vc}
::: {.col}
- **灾难性跳跃：** 当 $n$ 增长到 $10^5$ 时，高斯运行均值以速率 $1/\sqrt{n}$ 平滑地安定到 $0$，而柯西运行均值每当单独一次极端尾部抽取到来时，就遭受突然的 $O(1)$ 跳跃。
- **柯西平均的尺度不变性：** $n$ 次独立标准柯西抽取的平均，与单独一次柯西抽取具有*完全相同的分布*（$P(|\bar{X}_{1000}| > 1) = 0.50$，与 $P(|X_1| > 1) = 0.50$ 相同）。
- **深度学习影响：** 当小批量 SGD 梯度噪声呈现重的幂律尾（$P(|X| > t) \sim t^{-\alpha}$，其中 $\alpha < 2$）时，朴素平均失败，需要梯度裁剪。
:::

::: {.col .fig}
@!random-variables-cauchy-diverges
:::
:::
:::

::: {.slide title="概念检查：密度、分位数与尾部界（Concept Check: Densities, Quantiles & Tail Bounds）"}
[检查你的理解]{.kicker}

用本节的三个基础计算检验你的直觉：

1. **幂律采样器与裁剪：** 设对 $x \ge 1$ 有 $p(x) = 1/x^2$（否则为 $0$）。它的 CDF $F(x)$、逆变换采样器 $X = F^{-1}(U)$，以及期望值 $\mathbb{E}[X]$ 是什么？
2. **仿射方差与切比雪夫：** 若 $\mathrm{Var}(X) = 2$，$\mathrm{Var}(3X - 7)$ 是什么？对任何满足 $\sigma_X > 0$ 的随机变量，$|X - \mu_X| \ge 4\sigma_X$ 的最大可能概率是什么？
3. **He 初始化与修正高斯：** 对 ReLU 输出 $Y = \max(0, X)$，其中 $X \sim \mathcal{N}(0, 1)$，用对称性（$X^2 = Y^2 + \min(0, X)^2$）求 $\mathbb{E}[Y^2]$。为什么 He 初始化把权重方差乘以 $2$？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 对 $x \ge 1$，$F(x) = \int_1^x t^{-2}\,dt = 1 - 1/x$。解 $1 - 1/x = U$ 给出采样器 **$X = 1/(1 - U)$**（中位数 $= 2$）。它的均值 $\int_1^\infty x(1/x^2)\,dx = [\log x]_1^\infty = \boldsymbol{\infty}$（在 $c$ 处裁剪给出有限均值 $1 + \log c$）。
2. $\mathrm{Var}(3X - 7) = 3^2 \mathrm{Var}(X) = \mathbf{18}$（平移掉出去，尺度平方）。由切比雪夫，$P(|X - \mu_X| \ge 4\sigma_X) \le 1/4^2 = \mathbf{1/16 = 6.25\%}$。
3. 由于 $\mathbb{E}[X^2] = 1$，并且 $Y^2$ 与 $\min(0, X)^2$ 具有相同分布，且 $Y \cdot \min(0, X) = 0$，我们得到 $2\mathbb{E}[Y^2] = 1 \implies \boldsymbol{\mathbb{E}[Y^2] = 1/2}$。He 初始化把权重方差乘以 $2$，以在各层之间恢复单位激活二阶矩。
:::
:::

::: {.slide title="小结：随机变量、矩与尾部（Summary: Random Variables, Moments, and Tails）"}
[要点]{.kicker}

| 概念 | 数学定义 / 法则 | 飞镖基准（单位圆盘上的 $R$） | 深度学习角色 |
| :--- | :--- | :--- | :--- |
| **概率密度 $p(x)$** | $P(a < X \le b) = \int_a^b p(x)\,dx$，$p \ge 0$，$\int p = 1$ | $[0, 1]$ 上 $p(r) = 2r$（$P(R = r) = 0$） | 连续表示（representation）、权重与噪声 |
| **CDF 与导数** | $F(x) = P(X \le x) = \int_{-\infty}^x p(t)\,dt$，$F'(x) = p(x)$ | $F(r) = r^2$，$P(R > 0.5) = 1 - 0.5^2 = 0.75$ | 统一连续、离散与混合（ReLU） |
| **逆变换采样器** | 对 $U \sim \mathrm{Unif}(0, 1)$，$X = F^{-1}(U)$ 具有 CDF $F$ | $R = \sqrt{U}$（中位数 $F^{-1}(0.5) \approx 0.707$） | 对任意一维分布采样与校准 |
| **期望与线性** | $\mathbb{E}[g(X)] = \int g(x)p(x)\,dx$；$\mathbb{E}[X+Y] = \mathbb{E}[X]+\mathbb{E}[Y]$ | $\mathbb{E}[R] = \int_0^1 2r^2\,dr = 2/3 \approx 0.667$ | 无偏（unbiased）经验风险（empirical risk）与 SGD 梯度 |
| **方差与仿射缩放** | $\mathrm{Var}(X) = \mathbb{E}[X^2] - \mu^2$；$\mathrm{Var}(cX+d) = c^2\mathrm{Var}(X)$ | $\mathbb{E}[R^2] = 1/2 \implies \mathrm{Var}(R) = 1/18$ | 激活尺度控制与层归一化（layer normalization） |
| **马尔可夫与切比雪夫界** | $P(X \ge t) \le \mathbb{E}[X]/t$；$P(\|X-\mu\| \ge \alpha\sigma) \le 1/\alpha^2$ | 精确的 $2\sigma$ 尾 $3.8\% \le 25\%$ 界 | 无分布的尾部与收敛保证 |
| **重尾（柯西）** | 代数衰减 $p(x) \sim x^{-(\alpha+1)}$（$\mathbb{E}[\|X\|^k] = \infty, k \ge \alpha$） | 柯西（$\alpha=1$）：无均值/方差，$\bar{X}_n \stackrel{d}{=} X_1$ | 重尾 SGD 噪声下的梯度裁剪 |
:::
