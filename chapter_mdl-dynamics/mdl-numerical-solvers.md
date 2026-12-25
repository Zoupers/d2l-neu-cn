# 数值求解器（Numerical Solvers）
:label:`sec_mdl-euler-runge-kutta`

凡是训练过网络的人，都见过一次运行因为学习率（learning rate）太大而爆炸。人们很容易责怪损失曲面（loss surface），责怪它的陡谷和平原。然而同样的事发生在最简单的损失上。在碗 $\mathcal L(x)=25x^2$ 上的梯度下降（gradient descent）迈出步 $x\leftarrow x-\eta\cdot 50x$，而对每一个高于 $\eta=0.04$ 的学习率，迭代点（iterate）无界增长，尽管这只碗只有一个极小值，也没有任何难处。如果问题不在损失，那在哪里？

答案来自一门更老的学科。梯度下降是微分方程 $\dot x=-50x$ 的逐步求解，该方程说：以与斜率成正比的速度下坡。这就是 :numref:`sec_mdl-odes-solvers` 解过的衰减方程，快五十倍，而它的精确解 $x(t)=e^{-50t}x_0$ 从每一个起点都衰减到零。Euler 在 1768 年提出，沿箭头走短时间 $h$ 再重新读一次来求解这样的方程，而学习率扮演 $h$ 的角色。一步把 $x$ 乘以 $1-50h$。取 $h=0.01$ 时因子是 $0.5$，计算出的解像真解那样衰减。取 $h=0.05$ 时它是 $-1.5$，而精确因子是 $e^{-2.5}=0.08$，计算出的解翻转符号并增长。方程是稳定的；步不是。上一节里，方程的特征值（eigenvalue）给出它的精确运动。这里，同样的特征值决定一步可以有多大，才能跟随那次运动。

深度学习凡是迈步的地方，都会遇见方程与其步之间的这道缝：在梯度下降里（:numref:`sec_gd`），在残差网络（residual network）的层里（:numref:`sec_resnet`），以及在扩散与流匹配（flow matching）模型的采样器（sampler）里（:numref:`sec_diffusion-samplers`）。采样器每一步评估网络一次或两次，因此步数决定一张图像的代价。

三个问题决定逐步求解值多少。它偏离真解多远？同样的工作量下，怎样偏离得更少？以及一步可以有多长，误差才会增长而不是消亡？结果是，一个对象回答全部三个问题：一步把解乘上的那个因子，对碗上的 Euler 来说是 $1-50h$。最后我们回到梯度下降，问更好的求解器会为训练做什么。

```{.python .input #mdl-numerical-solvers-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-numerical-solvers-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-numerical-solvers-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-numerical-solvers-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 前向 Euler（Forward Euler）

一条轨迹（trajectory）是它的起点加上途中累积的速度。在短步上，Euler 的提议是可能的最粗糙的一种：假装速度保持它在起点的值。先看这对一个我们知道答案的方程做了什么。

取从 $x_0=1$ 到 $T=1$ 的 $\dot x=x$，答案是 $e=2.718$。把区间分成 $n$ 个长度为 $h=1/n$ 的步，每一步用起点处的速度移动：$x\leftarrow x+hx=(1+1/n)x$。$n$ 步之后，$x_n=(1+1/n)^n$。这是一美元按年利率 $100\%$、一年复利 $n$ 次：

| $n$ | 1 | 2 | 4 | 8 | 16 | 32 | 365 |
|---|---|---|---|---|---|---|---|
| $(1+1/n)^n$ | 2.000 | 2.250 | 2.441 | 2.566 | 2.638 | 2.677 | 2.7146 |
| 误差 | 0.718 | 0.468 | 0.277 | 0.153 | 0.080 | 0.041 | 0.0037 |

相邻误差之比是 $1.53,1.69,1.82,1.90,1.95$：步数加倍越来越接近把误差减半。即便按日复利，也比 $e$ 美元少了三分之一美分以上。

我们以前遇见过这个缓慢的极限。:numref:`sec_mdl-odes-solvers` 的复利 $(\mathbf I+t\mathbf A/n)^n$，是 Euler 法在有名字之前的样子：沿线性场走 $n$ 个长度为 $t/n$ 的步。那里找到的展开 $(1+\lambda t/n)^n\approx e^{\lambda t}\bigl(1-\tfrac{(\lambda t)^2}{2n}\bigr)$，取 $\lambda t=1$ 就给出这一美元的误差。它大约是 $e/(2n)=1.36\,h$。与 $h$ 成正比的误差，就是我们所说的一阶。

对一般的场 $\mathbf f(\mathbf x,t)$，步长 $h$，网格 $t_n = nh$，其中 $n$ 从这里起计数到目前为止迈出的步数，**前向 Euler**（forward Euler）是

$$
\mathbf{x}_{n+1} = \mathbf{x}_n + h\, \mathbf{f}(\mathbf{x}_n, t_n) .
$$
:eqlabel:`eq_mdl-ode-euler-update`

该方法沿当前点的箭头走时间 $h$，然后重新读场。等价地，它是真解的泰勒展开（Taylor expansion）在线性项之后截断，而一步的误差就是丢掉的第一项。若沿解有 $\|\ddot{\mathbf{x}}(t)\| \le M$，则

$$
\mathbf{x}(t_{n+1}) = \mathbf{x}(t_n) + h\,\mathbf{f}(\mathbf{x}(t_n), t_n) + \mathbf{r}_n,
\qquad
\|\mathbf{r}_n\| \le \tfrac{M h^2}{2}.
$$

余项 $\mathbf r_n$ 是**局部误差**（local error）：一步从真解出发时所损失的。我们想知道的是**全局误差**（global error），即全部步之后到固定时域 $T$ 与真解的距离。$h^2$ 阶的局部误差并不给出 $h^2$ 阶的全局误差。到达 $T$ 需要 $T/h$ 步，它们的局部误差累积，并且每一步都可能放大已经犯下的误差。丢掉了 $h$ 的一次幂。证明很短，而它的结构比它的常数更要紧。

**命题（Euler 以一阶收敛）。** *设 $\mathbf{f}$ 关于 $\mathbf{x}$ 为 $L$-Lipschitz，即对所有 $\mathbf x$、$\mathbf y$ 与 $t$ 有 $\|\mathbf f(\mathbf x,t)-\mathbf f(\mathbf y,t)\|\le L\|\mathbf x-\mathbf y\|$，并设从 $\mathbf x(0)=\mathbf x_0$ 出发的 $\dot{\mathbf x}=\mathbf f(\mathbf x,t)$ 的解在 $[0, T]$ 上满足 $\|\ddot{\mathbf{x}}(t)\| \le M$。则从同一起点出发的 Euler 迭代点 :eqref:`eq_mdl-ode-euler-update` 服从*

$$
\max_{n \le T/h} \|\mathbf{x}_n - \mathbf{x}(t_n)\|
\;\le\; \frac{M h}{2L}\left(e^{LT} - 1\right)
\;=\; O(h).
$$

**证明。** 令 $\varepsilon_n = \|\mathbf{x}_n - \mathbf{x}(t_n)\|$，并从更新 :eqref:`eq_mdl-ode-euler-update` 减去上面的泰勒恒等式：

$$
\begin{aligned}
\varepsilon_{n+1}
&\le \underbrace{\|\mathbf{x}_n - \mathbf{x}(t_n)\| + h\,\|\mathbf{f}(\mathbf{x}_n, t_n) - \mathbf{f}(\mathbf{x}(t_n), t_n)\|}_{\le\, (1 + hL)\, \varepsilon_n \textrm{ by Lipschitz}} \\
&\quad + \underbrace{\|\mathbf{r}_n\|}_{\le\, Mh^2/2} .
\end{aligned}
$$

每一步把已有误差至多乘以 $1 + hL$，并至多加上 $Mh^2/2$。从 $\varepsilon_0 = 0$ 展开递归，得到几何级数之和：

$$
\varepsilon_n \le \frac{Mh^2}{2} \sum_{j=0}^{n-1} (1 + hL)^j
= \frac{Mh^2}{2} \cdot \frac{(1 + hL)^n - 1}{hL}
\le \frac{Mh}{2L}\left(e^{LT} - 1\right),
$$

用到 $(1 + hL)^n \le e^{nhL} \le e^{LT}$。$\blacksquare$

对 $[0,1]$ 上的 $\dot x=x$，有 $M=\max|\ddot x|=e$ 与 $L=1$，因此界是 $\tfrac e2(e-1)h=2.3\,h$，而真实误差是 $1.36\,h$：阶对了，常数偏悲观。这个界的结构对每一种求解器都会重现。每步 $h^{p+1}$ 阶的局部误差，在 $T/h$ 步之后变成 $h^p$ 阶的全局误差，并被因子 $e^{LT}$ 放大，该因子度量动力学把旧错误放大得有多强。全局误差为 $h^p$ 阶的方法有**阶**（order）$p$；Euler 的阶是 $1$。

因子 $e^{LT}$ 是粗糙的部分。常数 $L$ 记录场有多陡，而不记录它朝哪边倾斜，因此这个界分不清把轨迹推开的场与把它们拉拢的场。对 $[0,1]$ 上碗的方程 $\dot x=-50x$，因子是 $e^{50}\approx5\times10^{21}$，对计算机能迈的任何一步都没用，尽管小步很好地跟随衰减。收缩的场需要自己的分析，我们在提高阶之后再来谈它。

## Runge–Kutta 方法（Runge–Kutta Methods）

Euler 认定步起点的斜率，而轨迹从它弯开。Runge–Kutta 方法在步内部的点上测量斜率，并把这些测量组合起来。:numref:`fig_mdl-dyn-solver-geometry` 画出从 $x=1$ 出发、在 $\dot x=x$ 上大小为 $h=1$ 的一步。

![从 $x=1$ 出发、在 $\dot x=x$ 上大小为 $h=1$ 的一步。(a) Euler 跟随起始斜率，落到 $2$。(b) 中点法只为测量那里的斜率 $1.5$ 而走半步，落到 $2.5$。(c) RK4 测量四个斜率 $1$、$1.5$、$1.75$ 与 $2.75$，以权重 $\tfrac16(1,2,2,1)$ 平均它们，落到 $2.708$；精确值是 $e=2.718$。](../img/mdl-dyn-solver-geometry.svg)
:label:`fig_mdl-dyn-solver-geometry`

### 中点法、Heun 法与 RK4（Midpoint, Heun and RK4）

最简单的改进，**中点法**（midpoint method），只为测量那里的斜率而走半步 Euler，然后用那个斜率走真正的一步。对不依赖于时间的场写 $\mathbf f(\mathbf x)$，它是 $\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}\!\left(\mathbf{x}_n + \tfrac{h}{2}\mathbf{f}(\mathbf{x}_n)\right)$。一维里的一行泰勒展开说明它为何有帮助：

$$
x + h f\!\left(x + \tfrac{h}{2} f(x)\right)
= x + h f + \tfrac{h^2}{2} f' f + O(h^3).
$$

真展开是 $x(t+h) = x + h\dot{x} + \tfrac{h^2}{2}\ddot{x} + O(h^3)$，其中 $\ddot{x} = \tfrac{d}{dt} f(x(t)) = f' f$，因此 $h^2$ 项现在是对的，而不再缺失。局部误差是 $O(h^3)$，全局阶是 $2$，代价是每步两次场评估。

中点法把第一次评估花在半步上。**Heun 法**（Heun's method）改为走一整步试探 Euler，并平均步两端的斜率：

$$
\mathbf{x}_{n+1} = \mathbf{x}_n + \tfrac{h}{2}\Bigl[\mathbf{f}(\mathbf{x}_n) + \mathbf{f}\bigl(\mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_n)\bigr)\Bigr] .
$$
:eqlabel:`eq_mdl-ode-heun-update`

若中点法是积分的中点法则，这就是梯形法则（trapezoid rule）。同一行泰勒展开给出同样的阶 $2$，代价同样是两次评估。二者之中应当记住 Heun 法，因为许多扩散采样器用它（:numref:`sec_diffusion-samplers`）。

四次斜率测量给出科学计算的标准通用方法，**经典 Runge–Kutta（RK4）**，可追溯到 1901 年的 Kutta：

$$
\begin{aligned}
\mathbf{k}_1 &= \mathbf{f}(\mathbf{x}_n,\, t_n), \\
\mathbf{k}_2 &= \mathbf{f}(\mathbf{x}_n + \tfrac{h}{2}\mathbf{k}_1,\, t_n + \tfrac{h}{2}), \\
\mathbf{k}_3 &= \mathbf{f}(\mathbf{x}_n + \tfrac{h}{2}\mathbf{k}_2,\, t_n + \tfrac{h}{2}), \\
\mathbf{k}_4 &= \mathbf{f}(\mathbf{x}_n + h\,\mathbf{k}_3,\, t_n + h), \\
\mathbf{x}_{n+1} &= \mathbf{x}_n + \tfrac{h}{6}\left(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4\right).
\end{aligned}
$$
:eqlabel:`eq_mdl-ode-rk4-update`

更新平均四次斜率测量，并把中点的两次加权两倍。这些是 Simpson 法则的权重，$\int_a^b g \approx \tfrac{b-a}{6}\bigl(g(a) + 4g(\tfrac{a+b}{2}) + g(b)\bigr)$，它对三次多项式精确积分，并把中点的份额分给两次测量。

### 稳定性函数（The Stability Function）

为什么是阶 $4$？在线性场上，答案只需一次计算。考虑标量方程 $\dot y=\lambda y$，其中 $\lambda$ 为实或复。它被称为*测试方程*（test equation），并且一次代表每一个线性场：$\dot{\mathbf x}=\mathbf A\mathbf x$ 的每一个模态（mode）都服从它，其中 $\lambda$ 是 $\mathbf A$ 的特征值（:numref:`sec_mdl-odes-solvers`）。它的真解在时间 $h$ 上获得因子 $e^{h\lambda}$。每一种方法每一步把 $y$ 乘以 $z=h\lambda$ 的一个固定函数，我们可以把该函数与 $e^z$ 比较。

**命题（稳定性函数）。** *在测试方程上，取 $z=h\lambda$，每一种方法的一步把 $y$ 乘以它的**稳定性函数**（stability function）$R(z)$：*

$$
\begin{aligned}
R_{\textrm{Euler}}(z) &= 1+z, \qquad
R_{\textrm{mid}}(z) = R_{\textrm{Heun}}(z) = 1+z+\frac{z^2}{2}, \\
R_{\textrm{RK4}}(z) &= 1+z+\frac{z^2}{2}+\frac{z^3}{6}+\frac{z^4}{24}.
\end{aligned}
$$
:eqlabel:`eq_mdl-ode-stability-function`

**证明。** 对 RK4，四次测量是 $k_1=\lambda y$、$k_2=\lambda y(1+\tfrac z2)$、$k_3=\lambda y(1+\tfrac z2+\tfrac{z^2}4)$ 与 $k_4=\lambda y(1+z+\tfrac{z^2}2+\tfrac{z^3}4)$，每一次都由代入前一次得到。更新是 $y+\tfrac z6\left(6+3z+z^2+\tfrac{z^3}4\right)y$，即所述多项式乘以 $y$。对 Euler，是 $y+zy$。对中点法，是 $y+h\lambda(y+\tfrac z2y)$，对 Heun，是 $y+\tfrac z2(y+(1+z)y)$；二者都是 $(1+z+\tfrac{z^2}2)y$。$\blacksquare$

每一个 $R$ 都是精确因子 $e^z$ 的泰勒多项式，在该方法的阶处截断。对 RK4，$e^z-R_{\textrm{RK4}}(z)=z^5/120+O(z^6)$，因此在这个方程上一步误差为 $O(h^5)$，$T/h$ 步误差为 $O(h^4)$。对四次连续可微且关于 $\mathbf x$ 为 Lipschitz 的非线性场，更长的泰勒匹配给出同样的阶：中点法与 Heun 法的阶为 $2$，RK4 的阶为 $4$ :cite:`Hairer.Norsett.Wanner.1993`。我们不证明这一点；四次嵌套评估的展开占满好几页，教得很少。稳定性函数是本节应当留下的对象。它在 $z=0$ 附近跟随 $e^z$ 有多紧，就是方法的精度；它在远离零处变得多大，将决定哪些步是稳定的。

### 同等代价下的阶（Order at Equal Cost）

剩下的是测量阶，并在相同的场评估次数下比较方法。在代码里，这一族的两端各占几行，针对不依赖于时间的场 `f`。

```{.python .input #mdl-numerical-solvers-runge-kutta-methods-2}
def euler(f, x0, T, n):
    """Forward Euler: n steps of size h = T/n."""
    x, h = np.asarray(x0, dtype=float), T / n
    for _ in range(n):
        x = x + h * f(x)
    return x

def rk4(f, x0, T, n):
    """Classical Runge-Kutta: four slope measurements per step."""
    x, h = np.asarray(x0, dtype=float), T / n
    for _ in range(n):
        k1 = f(x)
        k2 = f(x + 0.5 * h * k1)
        k3 = f(x + 0.5 * h * k2)
        k4 = f(x + h * k3)
        x = x + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
    return x
```

在对数–对数轴上，$\textrm{error} \approx C h^p$ 是斜率为 $p$ 的直线，因此测得的斜率应当是 $1$ 与 $4$。我们在 :numref:`fig_mdl-dyn-ode-field` 的螺旋 $\dot{\mathbf x}=\mathbf A\mathbf x$ 上检验这一点，其特征值是 $-0.5\pm\mathrm i$。其上的点以速率 $\tfrac12$ 失去长度，同时以单位速率转动，因此从 $\mathbf x_0=(2,0)$ 出发，在 $T=2$ 的精确状态是 $e^{-1}(2\cos 2,\,2\sin 2)=(-0.306,\,0.669)$，长度为 $0.736$（:numref:`sec_mdl-odes-solvers`）。

```{.python .input #mdl-numerical-solvers-runge-kutta-methods-1}
A = np.array([[-0.5, -1.0], [1.0, -0.5]])      # the spiral, eigenvalues -0.5 +- i
x0, T = np.array([2.0, 0.0]), 2.0
x_true = np.exp(-1) * np.array([2 * np.cos(2), 2 * np.sin(2)])  # e^{AT} x0
```

在线性场上，我们既能预测斜率，也能预测常数。在螺旋上，任一求解器的一步都是旋转与重缩放的复合，正如精确运动那样。因此，若求解器的因子在每个模态上偏了某个分数，它就偏了真终点长度 $0.736$ 的同一分数。对 Euler，这个分数就是复利找到的那个，$|\lambda T|^2/(2n)$。这里 $|\lambda T|^2=5$，因此 Euler 应当错过长度的 $2.5/n$，也就是 $1.84/n$。

对 RK4，分数来自稳定性函数。一步偏了分数 $|z|^5/120$，其中 $|z|=|\lambda T|/n=\sqrt5/n$，而 $n$ 步的误差相加。总和是长度的 $5^{5/2}/(120\,n^4)$，即 $0.343/n^4$。单元格把步长减半六次，从 $8$ 步到 $512$ 步。

```{.python .input #odes-solvers-euler-rk4-order}
f = lambda x: A @ x                            # the spiral field
ns = 2 ** np.arange(3, 10)                     # 8, 16, ..., 512 steps
hs = T / ns
err_eu = np.array([np.linalg.norm(euler(f, x0, T, n) - x_true) for n in ns])
err_rk = np.array([np.linalg.norm(rk4(f, x0, T, n) - x_true) for n in ns])
print('measured slope, Euler:', f'{np.polyfit(np.log(hs), np.log(err_eu), 1)[0]:.3f}')
print('measured slope, RK4  :', f'{np.polyfit(np.log(hs), np.log(err_rk), 1)[0]:.3f}')
print(f'error at 512 steps: Euler {err_eu[-1]:.1e}, RK4 {err_rk[-1]:.1e}')
print('RK4 with 128 steps (the same 512 evaluations):',
      f'{np.linalg.norm(rk4(f, x0, T, 128) - x_true):.1e}')
d2l.plot(hs, [err_eu, err_rk, err_eu[-1] * (hs / hs[-1]),
              err_rk[-1] * (hs / hs[-1]) ** 4],
         'step size h', 'global error at T', xscale='log', yscale='log',
         legend=['Euler', 'RK4', 'slope 1', 'slope 4'])
```

拟合斜率是 $1.04$ 与 $4.02$，略高于 $1$ 与 $4$，因为拟合包含粗到 $h=0.25$ 的步，那里展开的下一项仍然算数。在 $512$ 步时，误差是 $3.6\times10^{-3}$ 与 $5.0\times10^{-12}$，正是 $1.84/n$ 与 $0.343/n^4$ 所预测的。不过斜率藏起了代价。RK4 每一步读场四次，因此公平比较只给它四分之一的步。用同样的 $512$ 次场评估，即 $128$ 步，RK4 达到 $1.3\times10^{-9}$，比 Euler 低六个数量级。要匹配这一点，Euler 的法则 $1.84/n$ 要求超过十亿步。一般地，阶为 $p$ 的方法对误差 $\varepsilon$ 需要与 $\varepsilon^{-1/p}$ 成正比的步数。

实用求解器还会边走边选步长。像 Dormand–Prince 这样的*嵌入对*（embedded pair），从同样的评估算出阶 $4$ 与阶 $5$ 的解，并把它们的差当作局部误差的估计 :cite:`Dormand.Prince.1980`。求解器随后在估计大的地方缩短步长，在估计小的地方加长步长。练习 :exref:`ex_mdl-odes-solvers-adaptive-steps` 建造最简单的这类控制器。

所有这些方法每一步都重新开始，并丢掉前一步已经测过的斜率。*多步*（multistep）方法保留它们。最简单的一种，两步 **Adams–Bashforth 法**，每一步读场一次，并从最近两次读数外推：

$$
\mathbf{x}_{n+1} = \mathbf{x}_n + h\Bigl[\tfrac32\,\mathbf{f}(\mathbf{x}_n) - \tfrac12\,\mathbf{f}(\mathbf{x}_{n-1})\Bigr] .
$$
:eqlabel:`eq_mdl-ode-ab2-update`

括号是 $\mathbf f(\mathbf x_n)+\tfrac12[\mathbf f(\mathbf x_n)-\mathbf f(\mathbf x_{n-1})]$，即穿过两次读数的直线再走半步。它是即将到来的那一步中点处斜率的估计，因此这就是中点法，只是中点斜率取自记忆，而不是第二次评估：阶为 $2$，代价是 Euler 的代价。丢掉了两样东西。第一步没有前驱，必须由单步方法迈出；权重 $\tfrac32$ 与 $-\tfrac12$ 只对等步长成立，步长改变时必须重算。当一次评估是穿过大型网络的一遍时，节省超过这两点，而 :numref:`sec_diffusion-samplers` 的多步采样器就建立在这一步上。

## 刚性与隐式方法（Stiffness and Implicit Methods）
:label:`sec_mdl-stiffness-implicit`

阶度量一步很小时有多准。稳定性问的是另一个问题：许多步的误差是消亡还是复合。对 Euler 与 RK4，答案给步长设了上限，无论我们需要的精度有多低。

显示这个问题的最小系统有两个解耦模态，$\dot{\mathbf x}=\mathrm{diag}(-50,-1)\,\mathbf x$，从 $(1,1)$ 出发，跟随到 $T=1$。到那时快模态已衰减到 $e^{-50}\approx10^{-22}$，慢模态停在 $e^{-1}=0.368$。在 $t\approx0.1$ 之后只剩慢模态，步长 $h=0.1$ 本会很好地跟随它。然而快坐标就是开头的方程 $\dot x=-50x$，而只要我们积分，Euler 每一步都把它乘以 $1-50h$。当某些雅可比矩阵（Jacobian）特征值的负实部，相对于我们关心的解变化的速率很大时，系统是**刚性的**（stiff）：一个早已消失的模态仍在设定步长。

哪些步被允许？稳定性函数回答。在测试方程 $\dot y=\lambda y$ 上——其解衰减当且仅当 $\operatorname{Re}\lambda<0$——一种方法在 $n$ 步之后把 $y_0$ 变成 $R(z)^ny_0$。因此计算出的模态衰减当且仅当 $|R(z)|<1$。对前向 Euler，这读作 $|1+z|<1$，而对实的 $\lambda<0$，它是 $-2<h\lambda<0$，或

$$
h < \frac{2}{|\lambda|} .
$$

对那只碗，$2/|\lambda|=2/50=0.04$ 就是开头迭代点开始增长的学习率。

在极限之下，我们还得到 Euler 法误差界所缺的东西：对收缩场的分析。一步现在把已经犯下的误差乘以 $|1+h\lambda|<1$，而一般证明只能把这个因子界为 $1+hL$。对 $h\le1/|\lambda|$，该证明的几何和保持在 $1/(h|\lambda|)$ 以下，界变成 $Mh/(2|\lambda|)$：旧界去掉了它的指数。对从 $x_0=1$ 出发的碗的方程，那里 $M=2500$，这是 $25\,h$，与真实误差相差不到三倍。

### 后向 Euler（Backward Euler）

更短的步是一条出路。另一条起初看起来奇怪：用步*终点*的斜率走 Euler 步，

$$
\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_{n+1}, t_{n+1}) .
$$

这就是**后向 Euler**（backward Euler）。未知量 $\mathbf x_{n+1}$ 站在两边，这个麻烦我们推迟到看见该方法达到什么之后再处理。

**命题（后向 Euler 在每一步都稳定）。** *在满足 $\operatorname{Re}\lambda<0$ 的测试方程上，后向 Euler 有稳定性函数 $R(z)=1/(1-z)$，并且对每一个步长 $h>0$ 有 $|R(z)|<1$。*

**证明。** 一步是 $y_{n+1}=y_n+h\lambda y_{n+1}$，因此 $y_{n+1}=y_n/(1-z)$，而当 $\operatorname{Re}z<0$ 时 $|1-z|\ge\operatorname{Re}(1-z)=1-\operatorname{Re}z>1$。$\blacksquare$

原因不用代数也能看见。前向 Euler 用它所站之处的斜率外推，而在陡模态上，那个斜率若保持很长一步，会把它带过零很远。后向 Euler 询问那个其自身斜率能把我们带回当前位置的点。几乎已经衰减的点几乎没有斜率，因此没有哪一步长到足以过冲。

现在处理那个麻烦：场在一个尚未知道的点上求值，因此每一步都是一个要求解的方程，场为线性时是线性系统，否则是几次牛顿迭代（Newton iteration）（练习 :exref:`ex_mdl-odes-solvers-stiff-newton`）。这样的方法叫做*隐式的*（implicit）；Euler 与 RK4 用公式计算新状态，叫做*显式的*（explicit）。当稳定性而不是精度会设定显式方法的步长时，隐式步值得它的求解。

现在我们在五个步长上，对双模态系统跑两种方法，后向 Euler 每一步做一次线性求解。读者可以预测第一行：在 $h=0.1$ 时，前向 Euler 把快坐标乘以 $1-5=-4$ 十次。

```{.python .input #odes-solvers-stiffness-sweep}
def backward_euler_linear(A, x0, T, n):
    """Backward Euler on dx/dt = A x: solve (I - h A) x_new = x at each step."""
    x, h = np.asarray(x0, dtype=float), T / n
    for _ in range(n):
        x = np.linalg.solve(np.eye(len(x)) - h * A, x)
    return x

A_stiff = np.diag([-50.0, -1.0])               # one fast mode, one slow mode
x0_stiff = np.array([1.0, 1.0])
T = 1.0
print(f'exact at T = 1: fast {np.exp(-50):.1e}, slow {np.exp(-1):.4f}')
print(f'{"h":>5} {"fwd fast":>10} {"fwd slow":>9} {"bwd fast":>10} {"bwd slow":>9}')
for n in [10, 20, 25, 50, 100]:
    fwd = euler(lambda x: A_stiff @ x, x0_stiff, T, n)
    bwd = backward_euler_linear(A_stiff, x0_stiff, T, n)
    print(f'{T / n:5.2f} {fwd[0]:10.1e} {fwd[1]:9.4f} {bwd[0]:10.1e} {bwd[1]:9.4f}')
```

在 $h=0.1$ 时，两种方法的慢模态都在真值的约 $5\%$ 以内（$0.349$ 与 $0.386$ 对 $0.368$），对许多用途已经够准。前向 Euler 仍然对快分量返回 $4^{10}\approx10^6$，而其真值是 $10^{-22}$。在 $h=0.05$ 时，它的因子是开头的 $-1.5$，施加二十次。在 $h=0.04$ 时因子是 $-1$，快分量每一步翻转符号，永不收缩。（$h=0.02$ 那一行的零是精确的：那里 $1-50h=0$，一步去掉快模态。）前向 Euler 需要 $h<0.04$，在这个步长上它的慢模态已经在约 $2\%$ 以内。我们要的是 $5\%$，稳定性却让我们算出 $2\%$。

后向 Euler 在每一个步长上都稳定。它的慢模态误差是一阶方法的 $O(h)$ 误差，因此稳定性并不带来精度。

### 稳定域（Stability Regions）

前向 Euler 有步长极限，后向 Euler 没有。其他方法站在哪里？$z$ 平面的一幅图一次显示它们全部。一种方法的**稳定域**（stability region）是集合 $\{z:|R(z)|<1\}$，那里它的更新衰减。若其区域包含整个开左半平面 $\operatorname{Re}z<0$，该方法是 **A-稳定的**（A-stable）：它使每一个衰减模态都衰减，无论步长如何 :cite:`Dahlquist.1963`。后向 Euler 是 A-稳定的，因为它的区域是绕 $+1$ 的闭单位圆盘以外的一切。

:numref:`fig_mdl-dyn-stability-regions` 标出这些例子。开头在 $\dot x=-50x$ 上的步 $h=0.05$ 是点 $z=-2.5$，在 Euler 圆盘之外，而 $h=0.01$ 是 $z=-0.5$，在圆盘之内。螺旋，取 $\lambda=-0.5\pm\mathrm i$，给出 $|1+z|^2=(1-h/2)^2+h^2$，它低于 $1$ 当且仅当 $h<0.8$；在 $h=0.8$ 时，它的两个点 $-0.4\pm0.8\,\mathrm i$ 落在圆上。纯旋转把 $z$ 放在虚轴上，而虚轴只在原点触及 Euler 圆盘，因此前向 Euler 在每一个步长上都使无阻尼振荡增长（练习 :exref:`ex_mdl-odes-solvers-rotating-modes` 与 :exref:`ex_mdl-odes-solvers-symplectic-euler`）。:numref:`subsec_mdl-ode-driven-linear` 的精确步 $e^{z}$ 在整个左半平面上模小于一，这正是后向 Euler 模仿、而前向 Euler 并不模仿的行为。

![测试方程 $\dot{y} = \lambda y$ 在 $z = h\lambda$ 复平面上的稳定域；衰减模态坐在左半平面。前向 Euler 只在圆盘 $\lvert 1 + z \rvert < 1$ 内衰减，其实轴切片是 $-2 < h\lambda < 0$；RK4 把它扩大成带瓣区域，在实轴上到达 $\approx -2.79$；后向 Euler 除绕 $+1$ 的圆盘外处处稳定，特别是在整个左半平面上，这就是 A-稳定性。标出的点是开头的 $h=0.05$ 步、它的 $h=0.01$ 步，以及 $h=0.8$ 的螺旋，落在 Euler 圆盘的边缘。](../img/mdl-dyn-stability-regions.svg)
:label:`fig_mdl-dyn-stability-regions`

无论有多少级，没有显式 Runge–Kutta 方法是 A-稳定的。它的 $R$ 是多项式（练习 :exref:`ex_mdl-odes-solvers-rotating-modes`），而非常数的多项式当 $z$ 沿负实轴跑出去时无界增长。因此更高的阶并不治愈刚性。RK4 的区域在实轴上止于 $z=-2.79$，即 $R_{\textrm{RK4}}(z)=1$ 的负根。在碗的方程上，它允许 $h<2.79/50=0.056$，而 Euler 允许 $0.04$，并且它每一步读场四次。这就是为什么隐式方法留给刚性场，而显式方法在别处是默认。本书读者最常遇见的刚性场，是损失的梯度，其曲率（curvature）在某些方向大、在另一些方向小。

## 作为求解器的梯度下降（Gradient Descent as a Solver）
:label:`sec_mdl-gd-as-solver`

开头处理了一个坐标。有多个坐标时，同样的因子对海森矩阵（Hessian）的每一个特征值出现一次。在损失 $\mathcal L$ 上连续下坡、始终沿负梯度，就是**梯度流**（gradient flow）

$$
\dot{\mathbf{x}} = -\nabla \mathcal L(\mathbf{x}),
$$

一个在 $\mathcal L$ 的临界点（critical point）处消失的场，并且沿其轨迹损失只下降：$\tfrac{d}{dt}\mathcal L(\mathbf{x}(t)) = \nabla \mathcal L^\top \dot{\mathbf{x}} = -\|\nabla \mathcal L\|^2 \le 0$。学习率为 $\eta$ 的梯度下降 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\, \nabla \mathcal L(\mathbf{x}_k)$，就是这个流上取 $h = \eta$ 的前向 Euler :eqref:`eq_mdl-ode-euler-update`。

:numref:`sec_mdl-gradient-based-optimization` 在海森矩阵为 $\mathbf H$ 的二次函数上导出学习率上限 $\eta<2/\lambda_{\max}(\mathbf H)$，并研究上限之下的速度。我们不重复速度的研究。上限我们再导出一次，用三支箭头，因为求解器视角增加的正是这条路线。记 $\boldsymbol\delta=\mathbf x-\mathbf x^\star$ 为离开极小值 $\mathbf x^\star$、海森矩阵为 $\mathbf H$ 的位移。在极小值附近流被线性化，并且 $\mathbf H$ 的每一个特征值 $\lambda_i$ 变成速率为 $-\lambda_i$ 的衰减模态，即测试方程的一份拷贝：

$$
\begin{aligned}
\dot{\mathbf{x}} = -\nabla \mathcal L(\mathbf{x})
\;\;&\xrightarrow{\textrm{linearize}}\;\;
\dot{\boldsymbol{\delta}} = -\mathbf H\boldsymbol{\delta} \\
&\xrightarrow{\textrm{Euler}, \, h = \eta}\;\;
\boldsymbol{\delta}_{k+1} = (\mathbf I - \eta \mathbf H)\,\boldsymbol{\delta}_k
\;\;\xrightarrow{\textrm{stability}}\;\;
\eta < \frac{2}{\lambda_{\max}(\mathbf H)} .
\end{aligned}
$$

因此学习率上限是 Euler 稳定圆盘的边界，由最陡模态在 $z=-\eta\lambda_{\max}=-2$ 处到达。第一支箭头把海森矩阵固定，因此上限是关于二次函数的陈述。在网络上，海森矩阵在训练中移动，而上限之上的一次运行常常并不爆炸：它的最大特征值回到 $2/\eta$ 附近，损失在长期仍在下降，尽管不是每一步都下降（:numref:`subsec_mdl-edge-of-stability`）。

若这一读法正确，上限来自 Euler 法，而另一种求解器必须有另一种上限。让我们在 :numref:`sec_mdl-gradient-based-optimization` 扫过学习率的那条谷上检验这一预测，$\mathcal L(\mathbf x)=\tfrac12\mathbf x^\top\mathbf H\mathbf x$，其中 $\mathbf H=\mathrm{diag}(10,1)$（那一节把平坦坐标列在前面）。它的梯度流 $\dot{\mathbf x}=-\mathbf H\mathbf x$ 有速率为 $-10$ 的陡模态和速率为 $-1$ 的平坦模态。从 $(1,1)$ 出发，我们用三种求解器迈 $100$ 个大小为 $\eta$ 的步。前向 Euler 就是梯度下降，上限在 $2/10=0.2$。RK4 每一步读梯度四次，又因为它的区域在实轴上到达 $-2.79$（:numref:`fig_mdl-dyn-stability-regions`），它的上限应当是 $0.279$。后向 Euler，$\mathbf x_{k+1}=(\mathbf I+\eta\mathbf H)^{-1}\mathbf x_k$，应当没有上限。对每一次运行，单元格打印一步把两个模态乘上的因子 $R(-10\eta)$ 与 $R(-\eta)$，以及 $100$ 步之后迭代点的长度。因子是测得的，办法是把一步作用到单位矩阵上。

```{.python .input #mdl-odes-solvers-gradient-descent-is-a-solver}
H = np.diag([10.0, 1.0])                       # Hessian of L(x) = x^T H x / 2
flow = lambda x: -H @ x                        # the gradient flow
solvers = {                                    # n steps of size eta on the flow
    'forward Euler': lambda x0, eta, n: euler(flow, x0, n * eta, n),
    'RK4': lambda x0, eta, n: rk4(flow, x0, n * eta, n),
    'backward Euler': lambda x0, eta, n: backward_euler_linear(-H, x0, n * eta, n)}
print(f'{"solver":<15}{"eta":>6}{"steep factor":>14}{"flat factor":>13}{"||x_100||":>12}')
for name, eta in [('forward Euler', 0.19), ('forward Euler', 0.21), ('RK4', 0.27),
                  ('RK4', 0.29), ('backward Euler', 0.25), ('backward Euler', 25)]:
    steep, flat = np.diag(solvers[name](np.eye(2), eta, 1))  # one step's matrix
    x_100 = solvers[name](np.array([1.0, 1.0]), eta, 100)
    print(f'{name:<15}{eta:6.2f}{steep:14.3f}{flat:13.3f}{np.linalg.norm(x_100):12.1e}')
```

每一种求解器有自己的上限，就在它的稳定域结束之处。前向 Euler 在 $\eta=0.19$ 收敛，陡因子为 $-0.9$，并在 $\eta=0.21$ 发散，因子为 $-1.1$。RK4 在 $\eta=0.27$ 仍收敛，在 $0.29$ 发散。后向 Euler 在 $\eta=0.25$ 收敛，高于梯度下降的上限，并在 $\eta=25$ 收敛，远高于二者，那里它的因子是 $0.004$ 与 $0.038$，一百步之后迭代点什么可测的都没留下。开头问：如果问题不在损失，那在哪里？答案是上限是一个商。损失提供分母 $\lambda_{\max}$，求解器提供分子，对前向 Euler 是 $2$，对 RK4 是 $2.79$。后向 Euler 根本没有上限。

那么我们应当用 RK4 训练吗？不。它的上限高 $1.4$ 倍，而它的一步要四个梯度，因此每个梯度至多把流推进 $0.07$，而梯度下降是 $0.2$。多出来的梯度用来更紧地跟随梯度流的路径，而优化器（optimizer）用不上这条路径。它要的是路径结束的地方。离开路径也不只是误差。到 $\eta$ 的二阶，梯度下降的迭代点跟随一个修改后损失的流，该损失惩罚大梯度，因此 Euler 作为求解器所犯的误差充当正则化子（练习 :exref:`ex_mdl-odes-solvers-implicit-gradient-regularization`）。

两种方法失败的方式也不同。Euler 的陡因子经 $-1$ 离开稳定范围，迭代点跳过谷底，每次落得更高。RK4 的因子在整个实轴上为正，并经 $+1$ 离开：在 $\eta=0.29$ 时它是 $1.187$，迭代点离开极小值而不曾改变符号。之字形也属于 Euler 法。动量（momentum），对它的通常补救，求解的是另一个方程：Polyak 的重球（heavy ball）离散化 $m\ddot{\mathbf x}+c\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$，即有质量与摩擦的球的运动 :cite:`Polyak.1964`（练习 :exref:`ex_mdl-odes-solvers-heavy-ball-ode`）。

后向 Euler 只随步长增大而改进，因为它的因子 $1/(1+\eta\lambda_i)$ 收缩。难点是求解。它的步 $\mathbf x_{k+1}=\mathbf x_k-\eta\nabla\mathcal L(\mathbf x_{k+1})$ 说，$\mathcal L(\mathbf x)+\tfrac1{2\eta}\|\mathbf x-\mathbf x_k\|^2$ 的梯度在 $\mathbf x_{k+1}$ 处消失，对凸损失（convex loss）来说，这使它成为 :numref:`subsec_mdl-proximal-operators` 的近端步（proximal step）$\mathrm{prox}_{\eta\mathcal L}(\mathbf x_k)$，作用在损失本身上。在我们的二次函数上，那是一个线性系统。在网络上，它是每一步自己的优化问题，而对大的 $\eta$，它就是我们出发要解的那个问题。

这条谷是 :numref:`sec_mdl-stiffness-implicit` 的刚性系统的较温和形式，速率 $10$ 与 $1$ 代替 $50$ 与 $1$，$\eta$ 代替 $h$。在任何 $\eta<0.2$ 时，梯度下降的平坦因子 $1-\eta$ 保持在 $0.8$ 以上（表在 $\eta=0.19$ 打印 $0.81$），因此平坦方向每一步失去不到五分之一的长度，无论陡方向做得有多好。一般地，它失去的不到分数 $2\lambda_{\min}/\lambda_{\max}$，对条件数（condition number）$1000$ 来说是五百分之一。稳定性通过 $\lambda_{\max}$ 固定 $\eta$，然后 $\lambda_{\min}$ 设定速度，因此海森矩阵的条件数就是梯度流的刚性。在二次函数上，发散的学习率就是求解器不稳定。

本节每一个场的特征值，我们在迈出第一步之前就知道，因为场是我们自己写下的。作为网络的场没有这样一张清单。:numref:`sec_mdl-neural-odes-cnf` 把学到的场当作模型本身，层充当 Euler 步，并问这样的模型如何训练，以及它对概率密度（probability density）做什么。

## 小结（Summary）

数值求解器用步替换轨迹，有两个性质评判它。它的阶 $p$ 说明误差随步长下降有多快：局部误差 $O(h^{p+1})$ 累积成全局误差 $O(h^p)$，Euler 的 $p=1$，RK4 的 $p=4$。它的稳定域说明哪些步不爆炸：前向 Euler 需要 $|1+h\lambda|<1$，后向 Euler 在整个左半平面上稳定，并且每一步求解一个方程；当一个早已衰减的快模态仍在设定步长时，系统是刚性的。在线性场上，两个性质都从稳定性函数 $R(h\lambda)$ 读出，即一步把一个模态乘上的因子。梯度下降是 $\dot{\mathbf x}=-\nabla\mathcal L$ 上的前向 Euler，因此它的上限 $\eta<2/\lambda_{\max}(\mathbf H)$ 是 Euler 区域的边缘，而病态就是刚性。

## 练习

1. [code] **自适应步长。** ● 嵌入对从两种不同阶的方法估计局部误差。最简单的一对使用 Heun 法的级 $\mathbf{k}_1 = \mathbf{f}(\mathbf{x})$ 与 $\mathbf{k}_2 = \mathbf{f}(\mathbf{x} + h\mathbf{k}_1)$：Euler 值 $\mathbf{x} + h\mathbf{k}_1$ 与 Heun 值 $\mathbf{x} + \tfrac{h}{2}(\mathbf{k}_1 + \mathbf{k}_2)$ 相差 $\Delta = \tfrac{h}{2}\|\mathbf{k}_2 - \mathbf{k}_1\|$。当 $\Delta \le \texttt{tol}$ 时，控制器接受这一步，保留 Heun 值，并且无论是否接受，都以步长

   $$
   h \leftarrow h \min\!\Big(2,\ \max\!\big(0.2,\ 0.9\sqrt{\texttt{tol}/\Delta}\,\big)\Big).
   $$

   继续。
    1. 指数 $1/2$ 假定局部误差是哪一阶？
    1. 实现该控制器，从 $h = 0.1$ 出发，并缩短最后一步使它在 $T$ 结束。对 $\texttt{tol} = 10^{-2}, 10^{-3}, \ldots, 10^{-6}$，把螺旋场 `f` 从 `x0` 积分到 $T = 2$。计数场评估，包括被拒绝的步，并把误差与精确终点 `x_true` 比较。评估次数如何随 $\texttt{tol}$ 缩放？
    1. 用 $\texttt{tol} = 10^{-3}$ 把 `A_stiff` 的场从 $(1, 1)$ 积分到 $T = 10$，并画出被接受的步长对时间。快模态衰减之后，它们安定在哪个值？用 :eqref:`eq_mdl-ode-stability-function` 中 Heun 的稳定性函数 $1 + z + z^2/2$ 解释这个值。
   :exlabel:`ex_mdl-odes-solvers-adaptive-steps`

1. **旋转模态。** ● 刚性例子有实特征值。复特征值 $\lambda$ 通过 $z = h\lambda$ 进入，即 :numref:`fig_mdl-dyn-stability-regions` 的坐标，而它的虚部可以决定一步是否稳定。
    1. 对 :numref:`fig_mdl-dyn-ode-field` 的螺旋场，特征值为 $-0.5 \pm \mathrm i$，正文发现前向 Euler 对 $h < 0.8$ 衰减。从 :eqref:`eq_mdl-ode-stability-function` 的稳定性函数找出 Heun 法的最大这样的步（条件是 $h$ 的三次方程；数值求解），以及对 RK4。Heun 法每一步读场两次，RK4 四次。三种方法中，哪一种在不增长的情况下，每次场评估覆盖最多时间？
    1. 对旋转场 $\dot{\mathbf{x}} = \left(\begin{smallmatrix}0&-b\\b&0\end{smallmatrix}\right)\mathbf{x}$，证明前向 Euler 每一步把 $\|\mathbf{x}\|$ 乘以 $\sqrt{1 + h^2 b^2}$，而后向 Euler 把它除以同一因子。当 $hb = 0.1$ 时，每一种方法在一整圈、即 $2\pi/(hb)$ 步上，把 $\|\mathbf{x}\|$ 改变多少倍？
    1. RK4 的稳定性函数是 :eqref:`eq_mdl-ode-stability-function` 的最后一个公式，它在虚轴上的模平方决定旋转。证明对实的 $y$ 有 $|R(\mathrm iy)|^2 = 1 - y^6/72 + y^8/576$，并找出 RK4 不放大旋转的 $hb$ 范围。
    1. 有 $s$ 级的显式 Runge–Kutta 方法计算 $\mathbf{k}_i = \mathbf{f}\big(\mathbf{x}_n + h\sum_{j<i} a_{ij}\mathbf{k}_j\big)$，对 $i = 1, \ldots, s$，以及 $\mathbf{x}_{n+1} = \mathbf{x}_n + h\sum_{i} b_i\mathbf{k}_i$，正如 RK4 在 :eqref:`eq_mdl-ode-rk4-update` 中所做的。证明它的稳定性函数是 $z$ 的次数至多为 $s$ 的多项式。为什么这排除了显式方法的 A-稳定性？
   :exlabel:`ex_mdl-odes-solvers-rotating-modes`

1. [code] **刚性非线性场上的隐式步。** ● 正文的刚性系统是线性且对角的，因此每一步后向 Euler 是一次线性求解。改为取 :numref:`subsec_mdl-ode-linearization` 的阻尼摆 $\dot\phi=\omega$，$\dot\omega=-\sin\phi-c\,\omega$，重阻尼 $c=50$，从 $(\phi,\omega)=(1,0)$ 到 $T=2$。
    1. 计算它的雅可比矩阵 $\mathbf J(\phi,\omega)=\left(\begin{smallmatrix}0&1\\-\cos\phi&-c\end{smallmatrix}\right)$ 在底部 $(0,0)$ 的特征值，以及它们所蕴含的前向 Euler 与 RK4 的步长极限。
    1. 证明快瞬态之后，运动几乎满足 $\dot\phi=-\sin\phi/c$，并从这一维方程计算 $\phi(2)$。
    1. 一步后向 Euler 对 $\mathbf y=\mathbf x_{n+1}$ 求解 $\mathbf g(\mathbf y)=\mathbf y-\mathbf x_n-h\mathbf f(\mathbf y)=\mathbf 0$。为它写下牛顿迭代 $\mathbf y\leftarrow\mathbf y-(\mathbf I-h\mathbf J(\mathbf y))^{-1}\mathbf g(\mathbf y)$，并实现每一步三次牛顿迭代、从 $\mathbf x_n$ 起步的后向 Euler。
    1. 用 $n=20$、$33$、$36$ 与 $100$ 个等步（$h=0.1$、$0.061$、$0.056$ 与 $0.02$）跑前向 Euler、RK4 与后向 Euler，对照用 `rk4` 与 $2^{16}$ 步算出的参考。哪些运行爆炸，(a) 的极限是否预测它们？然后对每一种方法找出终点误差低于 $10^{-4}$ 的最小 $n$，并计数它所需的场与雅可比矩阵评估。对哪一种方法精度设定 $n$，对哪一种稳定性设定 $n$？
   :exlabel:`ex_mdl-odes-solvers-stiff-newton`

1. [code] **辛 Euler 与分裂。** ● 谐振子 $\dot q=p$，$\dot p=-q$ 守恒 $q^2+p^2$。前向 Euler 从它的圆轨道螺旋出去，后向 Euler 螺旋进来。*辛 Euler*（symplectic Euler）更新用旧的 $p$ 推进 $q$，再用新的 $q$ 推进 $p$：$q_{n+1}=q_n+hp_n$，$p_{n+1}=p_n-hq_{n+1}$。
    1. 把更新写成作用在 $(q,p)$ 上的矩阵 $\mathbf S_h$，并证明对每一个 $h$ 有 $\det\mathbf S_h=1$，因此更新像精确流那样保持面积，而前向 Euler 的矩阵行列式为 $1+h^2$。
    1. 证明 $\mathbf S_h$ 的特征值互异并且落在单位圆上，当且仅当 $0<h<2$。在 $h=2$ 以及 $h>2$ 时发生什么？
    1. 证明 $q^2+p^2+hqp$ 被更新精确守恒。过 $(1,0)$ 的水平集（level set）看起来像什么，计算出的轨道在 $h=0.5$ 与 $h=1$ 时能离原点多远？（提示：二次型的轴长之比为 $\sqrt{(2+h)/(2-h)}$。）
    1. 用前向 Euler、后向 Euler 与辛 Euler，在 $h=0.1$ 与 $h=1$ 时从 $(1,0)$ 积分到 $T=200$，并报告每一次运行沿途最大与最小的 $\|(q,p)\|$。
    1. 该更新是 $\dot q=p$ 在 $p$ 冻结时的精确流，走时间 $h$，随后是 $\dot p=-q$ 在 $q$ 冻结时的精确流。写下两个生成元 $\mathbf P$ 与 $\mathbf Q$，它们的和是振子的矩阵，计算 $e^{h\mathbf P}$、$e^{h\mathbf Q}$ 与 $e^{h(\mathbf P+\mathbf Q)}$，并证明 $e^{h\mathbf Q}e^{h\mathbf P}=\mathbf S_h$ 与 $e^{h(\mathbf P+\mathbf Q)}$ 相差 $h^2$ 阶的项。:numref:`sec_mdl-odes-solvers` 里螺旋的闭式拆开指数而没有任何误差。它用到的哪一条性质在这里失败？对称分裂 $e^{h\mathbf Q/2}e^{h\mathbf P}e^{h\mathbf Q/2}$ 是哈密顿蒙特卡洛（Hamiltonian Monte Carlo）的*蛙跳*（leapfrog）积分器 :cite:`Neal.2011`；它的阶是多少？
   :exlabel:`ex_mdl-odes-solvers-symplectic-euler`

1. [code] **隐式梯度正则化。** ●● 梯度下降是梯度流上的前向 Euler（:numref:`sec_mdl-gd-as-solver`），因此每一步以 $O(\eta^2)$ 离开 $\mathcal L$ 的流。后向误差分析寻找一个修改后的场 $\tilde{\mathbf{f}} = \mathbf{f} + \eta\mathbf{f}_1$，其精确的时间 $\eta$ 流与一步 Euler 直到 $O(\eta^3)$ 一致。:citet:`Barrett.Dherin.2021` 发现，对梯度下降，这个场再次是梯度场，属于修改后的损失

   $$
   \tilde{\mathcal L}(\mathbf{x}) = \mathcal L(\mathbf{x}) + \frac{\eta}{4}\|\nabla \mathcal L(\mathbf{x})\|^2 .
   $$

    1. 把 $\tilde{\mathbf{f}}$ 的精确流在时间 $\eta$ 上展开到二阶，并证明 $\mathbf{f}_1 = -\tfrac12(\partial\mathbf{f}/\partial\mathbf{x})\,\mathbf{f}$。对 $\mathbf{f} = -\nabla \mathcal L$ 导出 $\tilde{\mathcal L}$。加上的项惩罚参数空间的哪些区域？
    1. 对 $\mathcal L(x) = \tfrac{\lambda}{2}x^2$，其中 $0 < \eta\lambda < 1$，证明梯度下降的迭代点精确落在 $\tfrac{\tilde{\lambda}}{2}x^2$ 的梯度流上，其中 $\tilde{\lambda} = -\log(1 - \eta\lambda)/\eta$。把 $\tilde{\lambda}$ 按 $\eta$ 展开，并与 $\tilde{\mathcal L}$ 的曲率比较。
    1. 在这个二次函数上，梯度下降对 $1 < \eta\lambda < 2$ 仍然收敛，迭代点符号交替。带 Lipschitz 常数的标量自治场的轨迹不能相交，因此这样的场的时间 $\eta$ 映射保持次序。得出结论：没有这样的场在时刻 $k\eta$ 取迭代点的值。对 $d$ 维、海森矩阵为 $\mathbf H$ 的二次函数，证明对每一个沿最大特征向量有分量的起点，一旦 $\eta \ge 1/\lambda_{\max}(\mathbf H)$，迭代点就不落在任何梯度场 $-\nabla\big(\tfrac12\mathbf{x}^\top\tilde{\mathbf H}\mathbf{x}\big)$ 的流上。
    1. 对 $\mathcal L(x) = x^4/4 + x^2/2$ 与 $x_0 = 1.5$，用 $\eta = 0.1, 0.05, 0.025, 0.0125$ 把梯度下降跑到 $T = 1$。用 `rk4` 与许多步计算 $\mathcal L$ 与 $\tilde{\mathcal L}$ 的梯度流到 $T = 1$，后者对每个 $\eta$ 分别计算。拟合梯度下降的两个终点误差对 $\eta$ 的斜率。
   :exlabel:`ex_mdl-odes-solvers-implicit-gradient-regularization`

1. **作为离散化常微分方程的重球。** ● 重球动量 $\mathbf{x}_{k+1} = \mathbf{x}_k - \eta\nabla \mathcal L(\mathbf{x}_k) + \beta(\mathbf{x}_k - \mathbf{x}_{k-1})$ 离散化质量为 $m$、摩擦为 $c$ 的球的方程 $m\ddot{\mathbf{x}} + c\dot{\mathbf{x}} = -\nabla \mathcal L(\mathbf{x})$。
    1. 用中心差分（central difference）$(\mathbf{x}_{k+1} - 2\mathbf{x}_k + \mathbf{x}_{k-1})/h^2$ 替换 $\ddot{\mathbf{x}}(t_k)$，用后向差分 $(\mathbf{x}_k - \mathbf{x}_{k-1})/h$ 替换 $\dot{\mathbf{x}}(t_k)$。证明结果是重球更新，并用 $m$、$c$ 与 $h$ 表示 $\eta$ 与 $\beta$。
    1. 对 $\mathcal L(x) = \tfrac{\lambda}{2}x^2$，常微分方程是阻尼振子，在 $c = 2\sqrt{m\lambda}$ 临界阻尼。用 $\eta$、$\beta$ 与 $\lambda$ 表示这一条件。重球循环在其特征多项式 $z^2 - (1 + \beta - \eta\lambda)z + \beta$ 有重根时临界阻尼。找出对应的 $\beta$，并对小的 $\eta\lambda$ 比较两个条件。
    1. 这个二次函数上的重球循环收敛，当且仅当对 $0 \le \beta < 1$ 有 $0 < \eta\lambda < 2(1 + \beta)$（:numref:`sec_mdl-gradient-based-optimization` 的练习 :exref:`ex_mdl-gradient-based-optimization-edge-of-stability-momentum`a 要求证明）。把该条件翻译成关于 $h$、$m$、$c$ 与 $\lambda$ 的条件。常微分方程对每一个 $\lambda > 0$ 都衰减，但它的离散化并不。当 $c \to 0$ 时，最大稳定步长 $h$ 是多少，用振子的角频率 $\sqrt{\lambda/m}$ 表示？病态二次函数的海森矩阵的哪一个特征值设定步长极限？
   :exlabel:`ex_mdl-odes-solvers-heavy-ball-ode`

[Discussions](https://d2l.discourse.group/t/36897)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §38.2]{.kicker}

数值常微分方程求解器：精度、刚性与优化（Numerical ODE Solvers: Accuracy, Stiffness, and Optimization）<br>**Euler 与 Runge–Kutta · 局部误差对全局误差 · 稳定性函数 R(z) · 刚性与 A-稳定性 · 梯度下降**
:::
:::

::: {.slide title="梯度下降为什么在简单碗上爆炸（Why Gradient Descent Blows Up on a Simple Bowl）"}
[动机]{.kicker}

当一次训练在大学习率 $\eta$ 下发散时，人们很容易责怪病态的损失曲面。然而发散发生在最简单的凸抛物线 $\mathcal{L}(x) = 25x^2$ 上：

- **作为 Euler 法的梯度下降：** 更新 $x_{k+1} = x_k - \eta \cdot 50x_k = (1 - 50\eta)x_k$ 是梯度流常微分方程 $\dot{x} = -50x$ 上大小为 $h = \eta$ 的一步前向 Euler。
- **精确流对离散步：** 真正的连续轨迹 $x(t) = e^{-50t}x_0$ 从每一个起点单调衰减到零。
- **步长不稳定：** 在 $h = 0.01$ 时，Euler 乘以 $1 - 50(0.01) = 0.5$ 并收敛；在 $h = 0.05$ 时，精确流收缩 $e^{-2.5} \approx 0.082$，但 Euler 乘以 $1 - 50(0.05) = -1.5$，翻转符号并爆炸。

::: {.d2l-note .warn}
微分方程 $\dot{x} = -50x$ 完全稳定——每当 $h > 2/50 = 0.04$，**数值步**就不稳定。
:::
:::

::: {.slide title="作为向量场上复利的前向 Euler（Forward Euler as Compound Interest on a Vector Field）"}
[一阶求解器]{.kicker}

::: {.cols .vc}
::: {.col}
取步长 $h = T/n$ 与网格时刻 $t_n = nh$，**前向 Euler** 在每一步起点冻结速度箭头：

$$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_n, t_n)$$

- **$\dot{x} = x$ 上的复利（$x_0 = 1, T = 1$）：** $n$ 步算出 $x_n = (1 + 1/n)^n \to e \approx 2.7183$。
- **一阶精度（$p = 1$）：** $n$ 加倍把终点误差 $|x_n - e| \approx \frac{e}{2n} \approx 1.36\,h$ 减半。
:::

::: {.col .fig}
@fig:ch38-dyn-euler-compound-table
:::
:::
:::

::: {.slide title="局部截断误差对全局误差累积（Local Truncation Error vs. Global Error Accumulation）"}
[误差分析 I]{.kicker}

::: {.cols .vc}
::: {.col}
- **局部截断误差（$\|\mathbf{r}_n\| \le \frac12 M h^2$）：** 从真轨迹出发的单步 Euler 误差为 $O(h^2)$。
- **一步误差递归：** 对 $L$-Lipschitz 场，全局误差 $\varepsilon_n = \|\mathbf{x}_n - \mathbf{x}(t_n)\|$ 服从 $\varepsilon_{n+1} \le (1 + hL)\varepsilon_n + \frac12 M h^2$。
- **为何丢掉 $h$ 的一次幂：** 对 $n = T/h$ 步求和会除以 $h$，得到全局阶 $p = 1$：$\varepsilon_n \le \frac{Mh}{2L}(e^{LT} - 1) = O(h)$。
:::

::: {.col .fig .big}
@fig:ch38-dyn-local-to-global-error
:::
:::
:::

::: {.slide title="前向 Euler 一阶全局收敛的证明（Proof of Order-1 Global Convergence for Forward Euler）"}
[误差分析 II]{.kicker}

从 $\varepsilon_0 = 0$ 展开递归 $\varepsilon_{n+1} \le (1 + hL)\varepsilon_n + \frac{1}{2}Mh^2$，在 $n \le T/h$ 步上得到几何级数之和：

$$\varepsilon_n \le \frac{M h^2}{2}\sum_{j=0}^{n-1}(1 + hL)^j = \frac{M h^2}{2}\cdot\frac{(1 + hL)^n - 1}{hL} \le \frac{M h}{2L}\left(e^{LT} - 1\right) = O(h)$$

- **$h$ 的一次幂在何处丢掉：** 累积 $T/h$ 个大小为 $O(h^{p+1})$ 的局部误差会除以 $h$，得到**阶 $p$** 的全局误差（$O(h^p)$）。
- **$e^{LT}$ 何时紧、何时悲观：** 在扩张的 $\dot{x} = x$（$L=1, M=e$）上，界给出 $2.3h$，真实误差 $1.36h$。在收缩的 $\dot{x} = -50x$ 上，$L = 50$ 忽略斜率的符号，并预测 $e^{50} \approx 5 \times 10^{21}$，而稳定步实际上以 $|1 - 50h| < 1$ 收缩旧误差。
:::

::: {.slide title="在步内部探测斜率：Runge–Kutta 几何（Probing Slopes Inside the Step: Runge–Kutta Geometry）"}
[高阶求解器]{.kicker}

前向 Euler 认定初始斜率，而轨迹从它弯开。**Runge–Kutta 方法**在步内部的中间点探测向量场，以消去更高阶的泰勒项：

![](../img/mdl-dyn-solver-geometry.svg)

::: {.d2l-note}
在从 $x_0 = 1$ 出发的 $\dot{x} = x$ 上，用单独一大步 $h = 1$（精确值 $e \approx 2.718$）：Euler 落到 $2.0$，中点法落到 $2.5$，四级 RK4 落到 $2.708$（在 $0.4\%$ 以内）。
:::
:::

::: {.slide title="二阶求解器：中点法与 Heun 法（Second-Order Solvers: Midpoint and Heun's Method）"}
[二阶方法]{.kicker}

每一步评估向量场**两次**，匹配真泰勒展开的 $O(h^2)$ 二阶导数 $\ddot{x} = f'(x)f(x)$，留下 $O(h^3)$ 的局部误差与**阶 $p = 2$** 的全局误差：

::: {.cols}
::: {.col}
- **显式中点法：** 走半长试探 Euler 步，在中点 $t_n + h/2$ 采样斜率：
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}\!\left(\mathbf{x}_n + \frac{h}{2}\mathbf{f}(\mathbf{x}_n)\right)$$
- **泰勒核对（一维）：**
  $$x + h f\!\left(x + \tfrac{h}{2}f\right) = x + hf + \tfrac{h^2}{2}f'f + O(h^3)$$
:::

::: {.col}
- **Heun 法（显式梯形法则）：** 走一整步试探 Euler，并平均起点与终点斜率：
  $$\mathbf{x}_{n+1} = \mathbf{x}_n + \frac{h}{2}\Big[\mathbf{f}(\mathbf{x}_n) + \mathbf{f}\big(\mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n)\big)\Big]$$
- **在扩散模型中的角色：** 现代扩散与流匹配采样器（例如 EDM）用 Heun 法大幅削减步数。
:::
:::
:::

::: {.slide title="经典四阶 Runge–Kutta（RK4）（Classical Fourth-Order Runge–Kutta (RK4)）"}
[主力求解器]{.kicker}

::: {.cols .vc}
::: {.col}
**经典 RK4** 每一步探测四个斜率（起点 $\mathbf{k}_1$、两个中点 $\mathbf{k}_2, \mathbf{k}_3$ 与终点 $\mathbf{k}_4$），并用 Simpson 权重组合：

$$\mathbf{x}_{n+1} = \mathbf{x}_n + \frac{h}{6}\left(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4\right)$$

- **四阶精度（$O(h^4)$）：** $h$ 减半使全局误差缩小 $2^4 = 16\times$（Euler 为 $2\times$，Heun 为 $4\times$），代价是每步 $4$ 次场评估。
:::

::: {.col .fig}
@fig:ch38-dyn-rk4-four-stage-probes
:::
:::
:::

::: {.slide title="测试方程上的稳定性函数 R(z)（The Stability Function R(z) on the Test Equation）"}
[统一多项式]{.kicker}

::: {.cols .vc}
::: {.col}
在标量特征模态 $\dot{y} = \lambda y$（$z = h\lambda$）上，求解器的一步把状态乘以它的**稳定性函数** $y_{n+1} = R(z)y_n$：

- **显式泰勒多项式：** Euler $R(z) = 1 + z$（$p=1$）；中点/Heun $R(z) = 1 + z + \tfrac12 z^2$（$p=2$）；RK4 把 $e^z$ 截断到 $\frac{1}{24}z^4$（$p=4$）。
- **$R(z)$ 的两个角色：** 在 $z = 0$ 附近匹配 $e^z$ 设定**精度的阶** $p$；区域 $\{|R(z)| < 1\}$ 设定**数值稳定性**。
:::

::: {.col .fig .big}
@fig:ch38-dyn-stability-polynomials
:::
:::
:::

::: {.slide title="在代码中实现前向 Euler 与 RK4（Implementing Forward Euler and RK4 in Code）"}
[干净实现]{.kicker}

两种显式求解器都只需要对 $n$ 个大小为 $h = T/n$ 的步循环，并评估向量场 `f(x)`：

@mdl-numerical-solvers-runge-kutta-methods-2
:::

::: {.slide title="同等计算量下的精度阶（Order of Accuracy at Equal Computational Work）"}
[在螺旋上做基准]{.kicker}

::: {.cols .vc}
::: {.col}
在平面螺旋 $\mathbf{A} = -\frac{1}{2}\mathbf{I} + \mathbf{K}$（$\lambda = -0.5 \pm \mathrm{i}$，在 $T = 2$ 时 $|\lambda T|^2 = 5$）上，$R(z)$ 预测 Euler 的全局误差为 $1.84/n$，RK4 为 $0.343/n^4$：

- **测得的对数–对数斜率：** 线性回归确认 Euler 的阶为 $1.04$，RK4 为 $4.02$。
- **同等预算（512 次评估）：** $512$ 步 Euler 给出误差 $3.6 \times 10^{-3}$，而 $128$ 步 RK4（$4 \times 128 = 512$ 次评估）达到 $1.3 \times 10^{-9}$——精确六个数量级。
- **Euler 匹配 RK4 的代价：** 用 Euler 达到 $1.3 \times 10^{-9}$ 需要 $n \approx 1.4 \times 10^9$ 次评估。
:::

::: {.col .fig .narrow}
@!odes-solvers-euler-rk4-order
:::
:::
:::

::: {.slide title="自适应步长与辛积分器（Adaptive Step Sizes and Symplectic Integrators）"}
[专门求解器]{.kicker}

::: {.cols .vc}
::: {.col}
- **自适应步长控制（Dormand–Prince RK45）：** 在相同的级上比较嵌入阶 $p$ 与 $p+1$（$\Delta = \|\hat{\mathbf{x}} - \mathbf{x}\|$），并缩放 $h \leftarrow 0.9\,h(\text{tol}/\Delta)^{1/(p+1)}$。
- **辛 Euler 与蛙跳（HMC）：** 在哈密顿振子上先更新 $q_{n+1} = q_n + h p_n$ 再更新 $p_{n+1} = p_n - h q_{n+1}$，在每一个 $h$ 都精确保持相空间面积（$\det\mathbf{S}_h = 1$），并在 $h < 2$ 时保持轨道有界。
:::

::: {.col .fig .big}
@fig:ch38-dyn-adaptive-and-symplectic
:::
:::
:::

::: {.slide title="刚性：消失的快模态仍给步长设上限（Stiffness: Vanished Fast Modes Still Cap the Step）"}
[刚性瓶颈]{.kicker}

::: {.cols .vc}
::: {.col}
当一个快速衰减的模态在早已消失之后仍强迫显式步很小，系统是**刚性的**：

$$\dot{\mathbf{x}} = \begin{pmatrix}-50 & 0 \\ 0 & -1\end{pmatrix}\mathbf{x} \;\Longrightarrow\; \mathbf{x}(t) = \begin{pmatrix}e^{-50t} \\ e^{-t}\end{pmatrix}$$

- **稳定性陷阱：** 到 $t = 0.1$，$x_1(t) = e^{-50t}$ 已经没了，$h = 0.1$ 把 $e^{-t}$ 跟踪到 $5\%$。然而前向 Euler 每一步把 $x_1$ 乘以 $1 - 50(0.1) = -4$，除非 $h < 2/50 = 0.04$，否则爆炸。
:::

::: {.col .fig}
@fig:ch38-dyn-stiff-two-mode-trap
:::
:::
:::

::: {.slide title="后向 Euler 与无条件 A-稳定性（Backward Euler and Unconditional A-Stability）"}
[隐式求解器]{.kicker}

::: {.cols .vc}
::: {.col}
**后向 Euler** 在步的*终点*评估速度箭头：

$$\mathbf{x}_{n+1} = \mathbf{x}_n + h\,\mathbf{f}(\mathbf{x}_{n+1}, t_{n+1}) \implies R_{\text{bwd}}(z) = \frac{1}{1 - z}$$

- **无条件 A-稳定性：** 在整个左半平面 $\operatorname{Re}z < 0$ 上 $|(1 - z)^{-1}| < 1$（在 $h = 0.1, \lambda = -50$ 时，它每一步阻尼 $1/6$，而不是爆炸）。
- **计算权衡：** 每一步需要一次线性求解或牛顿求解。
:::

::: {.col .fig}
@fig:ch38-dyn-backward-euler-implicit
:::
:::
:::

::: {.slide title="测量刚性：显式步对隐式步（Measuring Stiffness: Explicit vs. Implicit Steps）"}
[数值实验]{.kicker}

在 $T = 1$、步长 $h \in [0.01, 0.10]$ 上，比较 $\dot{\mathbf{x}} = \mathrm{diag}(-50, -1)\mathbf{x}$ 的前向与后向 Euler：

@!odes-solvers-stiffness-sweep

::: {.d2l-note .rule}
在 $h = 0.10$ 时，两种求解器都把慢模态 $e^{-1} \approx 0.3679$ 跟踪到 $5\%$ 以内（$0.3487$ 与 $0.3855$），但前向 Euler 把快模态炸到 $1.0 \times 10^6$，而后向 Euler 把它阻尼到 $1.7 \times 10^{-8}$。
:::
:::

::: {.slide title="复平面 z = hλ 上的稳定域（Stability Regions in the Complex z = hλ Plane）"}
[A-稳定性]{.kicker}

求解器的**稳定域** $\{z \in \mathbb{C} : |R(z)| < 1\}$ 显示哪些步长 $h$ 与特征值 $\lambda$ 的组合会衰减：

::: {.cols .vc}
::: {.col}
- **前向 Euler 圆盘（$|1 + z| < 1$）：** 以 $-1$ 为心的单位圆盘，在实轴上到达 $z = -2$。无阻尼旋转（$z = \mathrm{i}hb$）坐在圆盘之外，并在每一个 $h > 0$ 向外螺旋。
- **RK4 带瓣区域：** 在负实轴上到达 $z \approx -2.79$，并覆盖虚轴的一段。
- **没有显式 RK 方法是 A-稳定的：** 每一个 $s$ 级显式 Runge–Kutta 方法都有次数 $\le s$ 的多项式 $R(z)$，当 $|z| \to \infty$ 时必须发散。只有像后向 Euler 这样的隐式求解器覆盖整个左半平面 $\operatorname{Re}z < 0$（**A-稳定性**）。
:::

::: {.col .narrow}
![](../img/mdl-dyn-stability-regions.svg)
:::
:::
:::

::: {.slide title="梯度下降是梯度流上的前向 Euler（Gradient Descent Is Forward Euler on the Gradient Flow）"}
[作为动力学的优化]{.kicker}

在损失 $\mathcal{L}(\mathbf{x})$ 上的连续最速下降定义**梯度流** $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$，沿它有 $\frac{d}{dt}\mathcal{L}(\mathbf{x}(t)) = -\|\nabla\mathcal{L}\|^2 \le 0$。学习率为 $\eta$ 的梯度下降是取 $h = \eta$ 的前向 Euler：

$$\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x}) \;\xrightarrow{\text{linearize near } \mathbf{x}^\star}\; \dot{\boldsymbol{\delta}} = -\mathbf{H}\boldsymbol{\delta} \;\xrightarrow{\text{Euler, } h = \eta}\; \boldsymbol{\delta}_{k+1} = (\mathbf{I} - \eta\mathbf{H})\boldsymbol{\delta}_k$$

- **学习率上限：** 海森矩阵 $\mathbf{H}$ 的每一个特征值 $\lambda_i > 0$ 以 $z_i = -\eta\lambda_i$ 演化。对所有模态的稳定性 $|1 - \eta\lambda_i| < 1$ 要求：
  $$\eta < \frac{2}{\lambda_{\max}(\mathbf{H})}$$
- **病态就是刚性：** $\eta$ 被最尖锐的曲率 $\lambda_{\max}$ 封顶，最平坦的方向 $\lambda_{\min}$ 每一步至多收缩 $2\lambda_{\min}/\lambda_{\max} = 2/\kappa$。
:::

::: {.slide title="病态二次谷上的三种求解器（Three Solvers on an Ill-Conditioned Quadratic Valley）"}
[数值实验]{.kicker}

在 $\mathcal{L}(\mathbf{x}) = \frac{1}{2}\mathbf{x}^\top\mathrm{diag}(10, 1)\mathbf{x}$ 上，把梯度流 $\dot{\mathbf{x}} = -\mathbf{H}\mathbf{x}$ 积分 $100$ 个大小为 $\eta$ 的步：

@!mdl-odes-solvers-gradient-descent-is-a-solver

::: {.d2l-note .rule}
**上限是一个商：** 损失海森矩阵提供分母 $\lambda_{\max} = 10$，而求解器的实稳定边界提供分子（Euler 为 $2 / 10 = 0.20$，RK4 为 $2.79 / 10 = 0.279$，后向 Euler 为 $\infty$）。
:::
:::

::: {.slide title="深度学习优化器为什么用 Euler（以及动量）（Why Deep Learning Optimizers Use Euler (and Momentum)）"}
[系统权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个梯度的最大流时间：** 在 $\lambda_{\max} = 10$ 上，Euler 每次梯度评估推进 $0.200$ 单位流时间，而四级 RK4 每个梯度只推进 $0.279/4 = 0.070$ 单位。
- **终点对路径：** 优化只关心到达 $\mathbf{x}^\star$，而 Euler 的后向误差隐式正则化 $\mathcal{L}(\mathbf{x}) + \frac{\eta}{4}\|\nabla\mathcal{L}(\mathbf{x})\|^2$。
- **动量改变常微分方程：** 重球动量离散化二阶阻尼振子 $m\ddot{\mathbf{x}} + c\dot{\mathbf{x}} = -\nabla\mathcal{L}$，以每步 $1$ 个梯度达到 $\sqrt{\kappa}$ 缩放。
:::

::: {.col .fig .big}
@fig:ch38-dyn-why-gd-uses-euler
:::
:::
:::

::: {.slide title="概念检查：阶、刚性与稳定域（Concept Check: Order, Stiffness, and Stability Regions）"}
[概念检查]{.kicker}

做完这三个求解器问题：

1. **误差缩放对工作量：** 在光滑常微分方程上把步长减半 $h \to h/2$。对 **Heun 法** 与 **RK4**，全局误差下降多少倍？
2. **螺旋步长上限：** 对特征值为 $\lambda = -0.5 \pm \mathrm{i}$ 的平面螺旋，前向 Euler 有 $|1 + h\lambda|^2 = (1 - 0.5h)^2 + h^2$。使 Euler 迭代点衰减的最大步长 $h$ 是多少？
3. **发散的方式：** 当 $\eta$ 略微超过 $\dot{x} = -10x$ 的稳定上限时，**Euler** 在 $\eta = 0.21$ 的发散，与 **RK4** 在 $\eta = 0.29$ 的发散，在视觉上有何不同？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. Heun（阶 2）下降 $2^2 = 4\times$；RK4（阶 4）下降 $2^4 = 16\times$。
2. $(1 - 0.5h)^2 + h^2 = 1 - h + 1.25h^2 < 1 \iff 1.25h^2 < h \iff h < 0.8$。
3. Euler 的乘子 $R(-2.1) = 1 - 2.1 = -1.1 < -1$ 为负，因此迭代点以增长的振幅**之字形**穿过谷底。RK4 的多项式 $R(-2.9) = +1.187 > 1$ 为正，因此迭代点在一侧**单调上坡行走**，不改变符号。
:::
:::

::: {.slide title="小结：数值求解器与稳定性（Summary: Numerical Solvers and Stability）"}
[要点]{.kicker}

| 求解器 / 概念 | 更新或公式 | 阶 $p$ | 稳定性条件（$z = h\lambda$） | 深度学习中的角色 |
| :--- | :--- | :--- | :--- | :--- |
| **前向 Euler** | $\mathbf{x}_{n+1} = \mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n, t_n)$ | $1$ ($O(h)$) | $\|1 + z\| < 1$ ($h < 2/\|\lambda\|$) | 梯度下降、ResNet 块、DDIM |
| **Heun 法** | $\mathbf{x}_n + \frac{h}{2}[\mathbf{f}(\mathbf{x}_n) + \mathbf{f}(\mathbf{x}_n + h\mathbf{f}(\mathbf{x}_n))]$ | $2$ ($O(h^2)$) | $\|1 + z + \frac{1}{2}z^2\| < 1$ | 两级扩散与流匹配采样器 |
| **经典 RK4** | $\mathbf{x}_n + \frac{h}{6}(\mathbf{k}_1 + 2\mathbf{k}_2 + 2\mathbf{k}_3 + \mathbf{k}_4)$ | $4$ ($O(h^4)$) | $\|1 + z + \frac{z^2}{2} + \frac{z^3}{6} + \frac{z^4}{24}\| < 1$ | 高精度连续正规化流 |
| **后向 Euler** | $\mathbf{x}_{n+1} = \mathbf{x}_n + h\mathbf{f}(\mathbf{x}_{n+1}, t_{n+1})$ | $1$ ($O(h)$) | $\|(1 - z)^{-1}\| < 1$（在 $\operatorname{Re}z < 0$ 上 A-稳定） | 刚性系统与近端优化 |
| **梯度流** | $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$, $\mathbf{J} = -\mathbf{H}$ | — | Euler 下 $\eta < 2/\lambda_{\max}(\mathbf{H})$ | 解释学习率爆炸与条件数 $\kappa$ |
:::
