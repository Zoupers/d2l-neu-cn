# 常微分方程（Ordinary Differential Equations）
:label:`sec_mdl-odes-solvers`

一步梯度、一个残差块（residual block），以及扩散采样器（diffusion sampler）的一步，有共同之处，正如本章引言所说：每一步都是沿着一支箭头的短距离移动，而这支箭头说明状态变化有多快。下一节问这样的步有多好。这一节问它们是*什么*的步。假定每一点都规定了一个速度，就像天气图上的风，再把一只气球放进去。它的路径确定吗？从同一地点放出的两只气球会分开吗？我们能说出气球一小时前在哪里吗？它最终会到哪里？

1687 年的牛顿定律就是这类规则：它们说明物体的状态如何变化，而不说明它将在哪里。这样的规则恰好有一个解，并不是自动成立的。保证这一点的定理，由 Picard 与 Lindelöf 在 19 世纪 90 年代证明，要求速度从一点到下一点不要变得太突然，而我们会遇到一条看起来无害、却通不过这项检验的规则。

模型需要这条定理。当网络提供速度，而模型的输出是运动把输入带到的地方时，唯一性使输出成为输入的函数，而把运动倒着跑就反演这个函数，生成流需要这一点。对线性规则，我们还能做更多：把解写下来。它的矩阵的特征值（eigenvalue）说明运动是衰减、增长还是转动；状态空间模型（state space model）的记忆（:numref:`sec_ssm`）以及一次训练的收敛，都从它们读出。

我们从两个可以手算求解的运动开始，证明这条定理，然后把线性方程完全解出。后面的一切都建立在两个结果上：变化温和的速度规则，过每一点只有一条轨迹（trajectory）；线性规则的特征值的实部，决定它的运动是否衰减。最后两小节，关于先增长再衰减的衰减系统，以及关于摆，第一遍可以跳过。

```{.python .input #odes-solvers-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #odes-solvers-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #odes-solvers-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #odes-solvers-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 向量场与流（Vector Fields and Flows）
:label:`sec_mdl-vector-fields-trajectories`

### 衰减、旋转与螺旋（Decay, Rotation, and the Spiral）

最简单的运动是*衰减*（decay）。规则“以与距离成正比的速度朝零移动”就是方程 $\dot x=-x$，其中点号是对时间的导数（derivative）。从 $x(0)=x_0$ 出发的解是

$$
x(t)=e^{-t}x_0,
$$

求导即可看出：$\dot x=-e^{-t}x_0=-x$。每过一个单位时间，到原点的距离就乘以 $e^{-1}\approx0.37$。

接下来是*旋转*（rotation）。在平面上，令速度为位置转过一个直角，

$$
\dot{\mathbf x}=\mathbf K\mathbf x,
\qquad
\mathbf K=\begin{pmatrix}0&-1\\1&0\end{pmatrix},
$$

也就是 $\dot x_1=-x_2$ 与 $\dot x_2=x_1$。速度垂直于位置，因为 $\mathbf x^\top\mathbf K\mathbf x=-x_1x_2+x_2x_1=0$，所以 $\mathbf x$ 的长度永不改变：

$$
\frac{d}{dt}\|\mathbf x\|^2=2\,\mathbf x^\top\dot{\mathbf x}
=2\,\mathbf x^\top\mathbf K\mathbf x=0 .
$$

一个点在圆上移动，又因为它的速率 $\|\mathbf K\mathbf x\|$ 等于它的半径 $\|\mathbf x\|$，它以每单位时间一弧度转动：转一整圈需要 $2\pi$。

把衰减的一半加到旋转上，就得到本节与随后两节的运行例子所用的方程，

$$
\dot{\mathbf x}=\mathbf A\mathbf x,
\qquad
\mathbf A=-\tfrac12\mathbf I+\mathbf K
=\begin{pmatrix}-0.5&-1\\1&-0.5\end{pmatrix}.
$$

旋转部分不改变长度，衰减部分使它收缩：$\tfrac{d}{dt}\|\mathbf x\|^2=2\mathbf x^\top\mathbf A\mathbf x
=-\|\mathbf x\|^2$。这又是衰减方程，现在针对的是长度的平方，因此 $\|\mathbf x(t)\|^2=e^{-t}\|\mathbf x_0\|^2$，并且 $\|\mathbf x(t)\|=e^{-t/2}\|\mathbf x_0\|$。一个点以速率 $\tfrac12$ 失去长度，同时以单位速率转动：它螺旋进入原点（:numref:`fig_mdl-dyn-ode-field`）。$\mathbf A$ 的特征值是 $-0.5\pm\mathrm i$。它们的实部 $-\tfrac12$ 给出衰减，虚部 $\pm1$ 给出角速度。这并非偶然：:numref:`sec_mdl-linear-odes-stability` 表明，这类线性方程每一个都是衰减、增长与旋转之和，每个特征值一项。

![作为速度场的常微分方程。淡色网格箭头是场 $\mathbf{f}(\mathbf{x})=\mathbf{A}\mathbf{x}$，其中 $\mathbf{A}=\left(\begin{smallmatrix}-0.5&-1\\1&-0.5\end{smallmatrix}\right)$，特征值为 $-0.5\pm\mathrm{i}$。两条彩色曲线是轨迹：每一条在每一时刻都跟随局部箭头，并螺旋进入原点，即场消失的那一点（不动点）。](../img/mdl-dyn-ode-field.svg)
:label:`fig_mdl-dyn-ode-field`

### 初值问题（The Initial-Value Problem）

大多数运动规则不是线性的，因此我们需要一种覆盖它们全部的形式。一般问题给出一条速度规则和一个起点：

$$
\dot{\mathbf{x}}(t) = \mathbf{f}(\mathbf{x}(t), t),
\qquad \mathbf{x}(0) = \mathbf{x}_0 .
$$
:eqlabel:`eq_mdl-ode-ivp`

这里 $\mathbf x(t)\in\mathbb R^d$ 是状态。函数 $\mathbf f:\mathbb R^d\times\mathbb R\to\mathbb R^d$ 是**向量场**（vector field）：它在每一时刻给每一点附上一支箭头。**轨迹**是一条可微路径，它在每一时刻的切量（tangent）就是当前位置处的箭头。

向量 $\mathbf x_0$ 是**初值**（initial value），而 :eqref:`eq_mdl-ode-ivp` 称为**初值问题**（initial-value problem）。当 $\mathbf f$ 不依赖于 $t$ 时，系统是**自治的**（autonomous）：箭头保持固定，只有状态在动。衰减、旋转与螺旋是自治场 $\mathbf f(\mathbf x)=-\mathbf x$、$\mathbf K\mathbf x$ 与 $\mathbf A\mathbf x$。天气图不是自治的，因为气球飞行时风在变。

把两边从 $0$ 积到 $t$（:numref:`sec_mdl-integral_calculus`），得到等价的**积分形式**（integral form）

$$
\mathbf{x}(t) = \mathbf{x}_0 + \int_0^t \mathbf{f}(\mathbf{x}(s), s)\,ds .
$$
:eqlabel:`eq_mdl-ode-integral-form`

解是起点加上累积的速度。未知路径出现在两边，因此这仍是一个方程而不是公式，但下面的存在性证明用的就是它。

### 存在性与唯一性（Existence and Uniqueness）
:label:`sec_mdl-ode-existence-uniqueness`

初值问题有解，并且只有一个吗？并不总是。考虑从 $x_0=0$ 出发的 $\dot x=\sqrt{|x|}$。常值路径 $x\equiv0$ 是解。对每一个等待时间 $c\ge0$，下面这条也是解，

$$
x_c(t) =
\begin{cases}
0, & t \le c, \\
(t - c)^2/4, & t > c,
\end{cases}
$$

因为对 $t>c$ 有 $\dot x_c=(t-c)/2=\sqrt{x_c}$。静止的粒子可以在任何时刻离开。解从轴上扇形散开，每个出发时刻一条（:numref:`fig_mdl-dyn-uniqueness-fan` 的面板 (a)），我们把这幅图叫做*扇*（fan）。由这个场定义的模型，不会给它的输入指定唯一输出。原因是 $\sqrt{|x|}$ 的斜率，它在 $0$ 处无界：很小的位移 $x$ 产生大得多的速度 $\sqrt{|x|}$。

![下面的定理覆盖不到的两个场。(a) 过 $x(0) = 0$ 的 $\dot{x} = \sqrt{|x|}$ 的解：常值解 $x \equiv 0$，以及对每一个出发时刻 $c$ 的抛物线解 $x_c(t) = (t-c)^2/4$。$\sqrt{|x|}$ 的斜率在原点无界，因此没有常数能限制速度在那里变化有多快（定理的 Lipschitz 条件失败），解也不唯一。(b) 从 $x_0 = 2$、$1$ 与 $1/2$（圆点）出发的 $\dot x = x^2$ 的解。这里场的斜率在每一点附近有界，但不能用同一个常数对所有 $x$ 成立，而每个解 $x_0/(1 - x_0 t)$ 只存在到时刻 $t = 1/x_0$（虚线），并在那里到达无穷。](../img/mdl-dyn-uniqueness-fan.svg)
:label:`fig_mdl-dyn-uniqueness-fan`

对行为良好的场，可以通过迭代积分形式 :eqref:`eq_mdl-ode-integral-form` 来构造解：猜一条路径，读出场沿它规定的速度，从起点把它们加起来得到一条新路径，再重复。这就是 **Picard 迭代**（Picard iteration）。对 $x_0=1$ 的 $\dot x=x$，从常值路径 $\varphi_0\equiv1$ 出发，并令 $\varphi_{k+1}(t)=1+\int_0^t\varphi_k(s)\,ds$：

$$
\varphi_1(t) = 1 + t,
\qquad
\varphi_2(t) = 1 + t + \tfrac{t^2}{2},
\qquad
\varphi_3(t) = 1 + t + \tfrac{t^2}{2} + \tfrac{t^3}{6} .
$$

迭代点收敛到解 $e^t$。这里每一次迭代加上 $e^t$ 的一项泰勒项（Taylor term）；对其他场，迭代点看起来不同，但只要场从一点到下一点变化不太突然，它们仍然收敛。定理把“太突然”说精确。

**定理（Picard–Lindelöf）。** *设 $\mathbf{f}(\mathbf{x}, t)$ 关于 $t$ 连续，并且关于 $\mathbf{x}$ 全局 Lipschitz：存在 $L$ 使得*

$$
\|\mathbf{f}(\mathbf{x}, t) - \mathbf{f}(\mathbf{y}, t)\| \le L\,\|\mathbf{x} - \mathbf{y}\|
\qquad \textrm{for all } \mathbf{x}, \mathbf{y}, t.
$$

*则对每一个 $\mathbf{x}_0$ 和每一个 $T>0$，初值问题 :eqref:`eq_mdl-ode-ivp` 在 $[0, T]$ 上恰好有一个解* :cite:`Coddington.Levinson.1955`。

这就是允许用场来定义模型的定理。常数 $L$ 限制箭头从一点到下一点可以变化多快。衰减有 $L=1$，线性场 $\mathbf A\mathbf x$ 有 $L=\|\mathbf A\|$，其中矩阵的范数（norm）在这里以及本节其余部分都是它的谱范数（spectral norm）：矩阵拉伸一个向量的最大因子（:numref:`subsec_mdl-normal-matrices`）。扇就是 $0$ 附近不存在这样的 $L$ 时发生的事。证明表明 Picard 迭代点收敛，并且收敛到唯一的解。

**证明。** $[0,\delta]$ 上的连续路径 $\boldsymbol\varphi$ 是问题的解，当且仅当它是 **Picard 算子**（Picard operator）的不动点（fixed point）

$$
(P\boldsymbol{\varphi})(t) = \mathbf{x}_0 + \int_0^t \mathbf{f}(\boldsymbol{\varphi}(s), s)\,ds .
$$

用文字说，$P$ 就是一轮 Picard 迭代：它读出猜测路径上的速度，并从起点把它们加起来。（解满足积分形式；反过来，连续不动点由微积分基本定理（fundamental theorem of calculus）可微，并且导数正确、起点正确。）

并非例行的那一步，是把 Lipschitz 界拉过积分。对 $[0,\delta]$ 上的两条路径，记 $d(\boldsymbol\varphi,\boldsymbol\psi)=\max_{t\le\delta}\|\boldsymbol\varphi(t)-\boldsymbol\psi(t)\|$。则对 $t\le\delta$，

$$
\|(P\boldsymbol{\varphi})(t) - (P\boldsymbol{\psi})(t)\|
\le \int_0^t L\,\|\boldsymbol{\varphi}(s) - \boldsymbol{\psi}(s)\|\,ds
\le L\,\delta\; d(\boldsymbol\varphi,\boldsymbol\psi) .
$$

取 $\delta=1/(2L)$，每一次应用 $P$ 都把两条候选路径之间的距离减半。

从常值路径 $\boldsymbol\varphi_0\equiv\mathbf x_0$ 出发，并令 $\boldsymbol\varphi_{k+1}=P\boldsymbol\varphi_k$。相邻迭代点至多相差分 $2^{-k}d(\boldsymbol\varphi_1,\boldsymbol\varphi_0)$，这些差像几何级数那样加起来。因此迭代点在距离 $d$ 下收敛，也就是在 $[0,\delta]$ 上一致收敛，到一条路径 $\boldsymbol\varphi$。这里我们信任分析中的一个事实：连续路径的一致极限仍连续。由于 $d(P\boldsymbol\varphi_k,P\boldsymbol\varphi)\le\tfrac12d(\boldsymbol\varphi_k,\boldsymbol\varphi)\to0$，路径 $P\boldsymbol\varphi_k=\boldsymbol\varphi_{k+1}$ 既收敛到 $P\boldsymbol\varphi$，也收敛到 $\boldsymbol\varphi$。因此 $\boldsymbol\varphi=P\boldsymbol\varphi$：极限是一个解。两个解 $\boldsymbol\varphi,\boldsymbol\psi$ 会满足 $d(\boldsymbol\varphi,\boldsymbol\psi)=d(P\boldsymbol\varphi,P\boldsymbol\psi)\le\tfrac12d(\boldsymbol\varphi,\boldsymbol\psi)$，因此它们重合。

最后从 $\boldsymbol\varphi(\delta)$ 在 $t=\delta$ 处重新起步。步长 $1/(2L)$ 不依赖于解在哪里，因为 $L$ 处处相同，因此 $\lceil 2LT\rceil$ 段这样的长度覆盖 $[0,T]$，每一段上有一个解。$\blacksquare$

定理要求 Lipschitz 界，并且要求该界全局成立，每一项要求排除一种不同的失败。扇表明没有 Lipschitz 界时会发生什么。没有全局界时，解可以爆炸。场 $\dot x=x^2$ 是光滑的，并且我们可以求解它。由于 $\tfrac{d}{dt}(-1/x)=\dot x/x^2=1$，量 $-1/x$ 以单位速率增长：$-1/x(t)=t-1/x_0$，因此

$$
x(t) = \frac{x_0}{1 - x_0 t},
$$

它从起点 $x_0>0$ 出发，在有限时刻 $t=1/x_0$ 到达无穷（:numref:`fig_mdl-dyn-uniqueness-fan` 的面板 (b)）。证明的最后一步说明定理为什么覆盖不到它。在区间 $|x|\le\rho$ 上，场是 Lipschitz 的，且 $L=2\rho$，因为 $|x^2-y^2|=|x+y|\,|x-y|$。因此重新起步的长度 $1/(2L)=1/(4\rho)$ 随解增长而收缩，重新起步可以加总成有限时间。只在有界集上 Lipschitz 的场，只保证解存在一段时间。

### 流映射（The Flow Map）
:label:`subsec_mdl-ode-flow-map`

生成模型一次移动一整团起点云，因此我们现在固定场，改变起点。先取简单情形：不随时间变化的场；风会在本小节末尾回来。对自治、全局 Lipschitz 的场，记

$$
\Phi_t(\mathbf x_0)=\mathbf x(t)
$$

为从 $\mathbf x_0$ 出发的那条轨迹在时刻 $t$ 的状态。这个**流映射**（flow map）$\Phi_t:\mathbb R^d\to\mathbb R^d$ 沿箭头把整个空间向前移动时间 $t$。

对衰减，流映射是 $\Phi_t(x)=e^{-t}x$。先流 $s$ 再流 $t$ 给出 $\Phi_t(\Phi_s(x))=e^{-t}e^{-s}x=e^{-(t+s)}x=\Phi_{t+s}(x)$，而 $\Phi_{-t}(x)=e^{t}x$ 撤销 $\Phi_t$。同一条法则对每一个自治场都成立：

$$
\Phi_0 = \mathrm{id},
\qquad
\Phi_{t+s} = \Phi_t \circ \Phi_s .
$$
:eqlabel:`eq_mdl-ode-flow-group`

原因是箭头不随时间改变：路径 $\tau\mapsto\mathbf x(s+\tau)$ 从 $\Phi_s(\mathbf x_0)$ 出发并跟随同样的箭头，因此由唯一性，它就是从那一点出发的轨迹。衰减例子暗示这条法则对负时间也成立。它确实成立，因为把场倒着跑，就是把同一定理用到第二个场上。

**推论（流映射是双射）。** *设 $\mathbf f(\mathbf x)$ 自治且全局 Lipschitz。则对每一个 $t\in\mathbb R$，$\Phi_t$ 存在，并且每一个 $\Phi_t$ 都是 $\mathbb R^d$ 的双射（bijection），逆为 $\Phi_{-t}$。若相反 $\mathbf f(\mathbf x,t)$ 依赖于时间并满足定理的假设，则对每一个 $T>0$，把时刻 $0$ 的状态带到时刻 $T$ 的状态的映射，是 $\mathbb R^d$ 的双射。*

**证明。** 场 $\mathbf g(\mathbf y)=-\mathbf f(\mathbf y)$ 以同一个 $L$ 为 Lipschitz。路径 $\mathbf x(t)$ 在 $[-T,0]$ 上求解 $\dot{\mathbf x}=\mathbf f$，当且仅当 $\mathbf y(s)=\mathbf x(-s)$ 在 $[0,T]$ 上求解 $\dot{\mathbf y}=\mathbf g$，因为 $\dot{\mathbf y}(s)=-\dot{\mathbf x}(-s)=-\mathbf f(\mathbf y(s))$。把定理用到 $\mathbf g$ 上，对每一个起点都给出时间向后的唯一解，因此 $\Phi_t$ 对所有实数 $t$ 有定义。复合法则 :eqref:`eq_mdl-ode-flow-group` 的论证没有用到 $s$ 或 $t$ 的符号，于是给出 $\Phi_{-t}\circ\Phi_t=\Phi_t\circ\Phi_{-t}=\Phi_0=\mathrm{id}$。

反演并不需要箭头静止。对依赖于时间的场，从时刻 $T$ 把影片倒放：路径 $\mathbf x(t)$ 在 $[0,T]$ 上求解 $\dot{\mathbf x}=\mathbf f(\mathbf x,t)$，当且仅当 $\mathbf y(s)=\mathbf x(T-s)$ 求解 $\dot{\mathbf y}=\mathbf g(\mathbf y,s)$，其中 $\mathbf g(\mathbf y,s)=-\mathbf f(\mathbf y,T-s)$。这个 $\mathbf g$ 再次关于时间连续，并以同一个 $L$ 为 Lipschitz，因此由定理，恰好有一条反转路径离开每一点 $\mathbf z$。正向读，它就是在时刻 $T$ 终止于 $\mathbf z$ 的那条轨迹：每一个终点状态恰好来自一个起点。$\blacksquare$

随时间变化的场，只在这种形式上失去法则 :eqref:`eq_mdl-ode-flow-group`。从正午起一小时的风，与从午夜起一小时的风，是不同的映射，因此映射既依赖于起始时刻，也依赖于持续时间。记 $\Phi_{s\to t}(\mathbf x)$ 为时刻 $s$ 位于 $\mathbf x$ 的轨迹在时刻 $t$ 的状态。从 $s$ 走到 $r$、再从 $r$ 走到 $t$，就是从 $s$ 走到 $t$，理由与前面相同的唯一性论证：

$$
\Phi_{s\to s} = \mathrm{id},
\qquad
\Phi_{r\to t}\circ\Phi_{s\to r} = \Phi_{s\to t} .
$$
:eqlabel:`eq_mdl-ode-two-time-flow`

三个时刻可以按任何次序出现，因此 $\Phi_{t\to s}$ 反演 $\Phi_{s\to t}$。对自治场，$\Phi_{s\to t}=\Phi_{t-s}$，而 :eqref:`eq_mdl-ode-two-time-flow` 就是旧法则。对依赖于时间的场，我们仍用符号 $\Phi_t$，作为 $\Phi_{0\to t}$ 的简写。双时间法则并不是形式主义：:numref:`sec_diffusion-few-step` 的少步采样器训练网络去模仿 $\Phi_{s\to t}$ 本身，其中一些把这条法则当作训练信号：网络的两次短跳必须合成它的一次长跳。

一个推论是：两条不同的轨迹永远不会在同一时刻处于同一点：从这样一次相遇倒着跑，定理只允许一条路径。对 Lipschitz 的风，这回答了开头的前三个问题。气球的路径是确定的，一起放出的两只气球保持在一起，而把天气图倒放，就显示出它们一小时前在哪里。

从噪声到数据、并且逆可以计算的可逆映射，正是生成流所需要的，而许多神经网络的场都够格。由线性映射与 Lipschitz 激活函数（activation function）建成的场，例如 $\mathbf f(\mathbf x)=\mathbf W_2\tanh(\mathbf W_1\mathbf x+\mathbf b_1)+\mathbf b_2$，是全局 Lipschitz 的，$L$ 至多是权重范数与激活常数的乘积（这里是 $\|\mathbf W_2\|\,\|\mathbf W_1\|$）。:numref:`sec_mdl-neural-odes-cnf` 的模型，其场也可以依赖于时间，因此是适定的，并且由推论，它从输入到输出的映射是双射。

## 线性常微分方程与稳定性（Linear ODEs and Stability）
:label:`sec_mdl-linear-odes-stability`

开头的最后一个问题——运动最终到哪里——对一族场有完整答案。线性场可以闭式求解，并且它们描述场消失的那一点附近的大多数其他场。

### 矩阵指数（The Matrix Exponential）

标量方程 $\dot x=ax$ 由 $x(t)=e^{at}x_0$ 求解。对线性系统

$$
\dot{\mathbf{x}} = \mathbf A\mathbf{x},
\qquad
\mathbf{x}(0) = \mathbf{x}_0,
\qquad \mathbf A \in \mathbb{R}^{d \times d},
$$

我们寻找同样的形式，只是指数里是矩阵。对任意方阵 $\mathbf C$，用定义 $e^z$ 的幂级数定义**矩阵指数**（matrix exponential）：

$$
e^{\mathbf C} = \sum_{k=0}^{\infty} \frac{\mathbf C^k}{k!}
= \mathbf I + \mathbf C + \frac{\mathbf C^2}{2} + \frac{\mathbf C^3}{6} + \cdots .
$$
:eqlabel:`eq_mdl-ode-matrix-exp-series`

该级数对每一个矩阵都收敛。先被一个矩阵拉伸、再被另一个拉伸，至多被两个因子之积拉伸，$\|\mathbf C\mathbf D\|\le\|\mathbf C\|\,\|\mathbf D\|$，因此 $\|\mathbf C^k\| \le \|\mathbf C\|^k$，并且逐项地，该级数被 $e^{\|\mathbf C\|}$ 的标量级数控制，而后者收敛。

**命题（矩阵指数求解线性常微分方程）。** *$\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ 是 $\dot{\mathbf{x}} = \mathbf A\mathbf{x}$，$\mathbf{x}(0) = \mathbf{x}_0$ 的唯一解。*

**证明。** 对级数 :eqref:`eq_mdl-ode-matrix-exp-series` 取 $\mathbf C = \mathbf At$，逐项求导（合法：在任何有界的 $t$ 区间上，求导后的级数仍一致收敛，理由仍是同样的控制）：

$$
\frac{d}{dt} e^{\mathbf At}
= \sum_{k=1}^{\infty} \frac{\mathbf A^k\, t^{k-1}}{(k-1)!}
= \mathbf A \sum_{j=0}^{\infty} \frac{(\mathbf At)^j}{j!}
= \mathbf A\, e^{\mathbf At}.
$$

因此 $\mathbf{x}(t) = e^{\mathbf At}\mathbf{x}_0$ 满足常微分方程，而在 $t = 0$ 级数塌缩为 $\mathbf I$，因此 $\mathbf{x}(0) = \mathbf{x}_0$。唯一性来自 Picard–Lindelöf：场 $\mathbf{x} \mapsto \mathbf A\mathbf{x}$ 以 $L = \|\mathbf A\|$ 为 Lipschitz。$\blacksquare$

矩阵幂的无穷级数还不是我们能读的公式。特征分解（eigendecomposition）把它变成 $d$ 个标量指数。回顾 :numref:`sec_mdl-eigendecompositions`：若 $\mathbf A$ 有 $d$ 个线性无关的特征向量（eigenvector）$\mathbf v_j$，$\mathbf A\mathbf v_j=\lambda_j\mathbf v_j$，则取 $\mathbf V=(\mathbf v_1,\ldots,\mathbf v_d)$ 与 $\boldsymbol\Lambda=\mathrm{diag}(\lambda_1,\ldots,\lambda_d)$，有 $\mathbf A=\mathbf V\boldsymbol\Lambda\mathbf V^{-1}$。

于是幂次望远镜式消去，$(\mathbf At)^k = \mathbf V (\boldsymbol\Lambda t)^k \mathbf V^{-1}$，因为每一对相邻的 $\mathbf V^{-1} \mathbf V$ 相消，而对级数 :eqref:`eq_mdl-ode-matrix-exp-series` 求和给出

$$
e^{\mathbf At} = \mathbf V e^{\boldsymbol\Lambda t} \mathbf V^{-1},
\qquad
e^{\boldsymbol\Lambda t} = \mathrm{diag}\!\left(e^{\lambda_1 t}, \ldots, e^{\lambda_d t}\right).
$$
:eqlabel:`eq_mdl-ode-matrix-exp-eig`

特征值那一节引用了这个公式，并把展开留给我们。它说系统解耦。把起点在特征基里展开，$\mathbf{x}_0 = \sum_j c_j \mathbf{v}_j$；则

$$
\mathbf{x}(t) = \sum_{j=1}^{d} c_j\, e^{\lambda_j t}\, \mathbf{v}_j .
$$

沿每一个特征方向，系统就是标量方程 $\dot{x} = \lambda_j x$，独立于其他方向演化。每一项 $c_je^{\lambda_jt}\mathbf v_j$ 称为系统的一个**模态**（mode）。

对螺旋，我们可以做得比一般公式更好。它的矩阵是和，$\mathbf A=-\tfrac12\mathbf I+\mathbf K$，而我们希望像数的 $e^{p+q}=e^pe^q$ 那样拆开指数。对矩阵，当 $\mathbf P\mathbf Q=\mathbf Q\mathbf P$ 时，法则 $e^{\mathbf P+\mathbf Q}=e^{\mathbf P}e^{\mathbf Q}$ 成立，因为那时 $(\mathbf P+\mathbf Q)^k$ 像数那样按二项式定理展开。单位矩阵与每一个矩阵交换，因此 $e^{\mathbf At}=e^{-t/2}e^{\mathbf Kt}$。因为 $\mathbf K^2=-\mathbf I$，$\mathbf K$ 的幂在 $\mathbf I,\mathbf K,-\mathbf I,-\mathbf K$ 中循环，而 $e^{\mathbf Kt}$ 的级数拆成偶次项与奇次项，即 $\cos t$ 与 $\sin t$ 的级数：

$$
e^{\mathbf At}
=e^{-t/2}\left(\cos t\,\mathbf I+\sin t\,\mathbf K\right)
=e^{-t/2}\begin{pmatrix}\cos t&-\sin t\\\sin t&\cos t\end{pmatrix}.
$$

流以 $e^{-t/2}$ 收缩并以 $t$ 弧度转动，正如我们从场本身找到的。从 $\mathbf x_0=(2,0)$ 出发，在 $t=2$ 时状态是 $e^{-1}(2\cos2,\,2\sin2)=(-0.306,\,0.669)$，长度为 $2e^{-1}=0.736$。对这个 $\mathbf A$，特征向量与特征值 $-0.5\pm\mathrm i$ 是复的，但乘积 $\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$ 是实的。

一句提醒：当两个矩阵不交换时，拆分失败。对 $\mathbf P=\left(\begin{smallmatrix}0&1\\0&0\end{smallmatrix}\right)$ 与 $\mathbf Q=\mathbf P^\top$，二者平方都为零，$e^{\mathbf P}e^{\mathbf Q}=(\mathbf I+\mathbf P)(\mathbf I+\mathbf Q)
=\left(\begin{smallmatrix}2&1\\1&1\end{smallmatrix}\right)$，而 $e^{\mathbf P+\mathbf Q}$ 的两个对角元都是 $\cosh1\approx1.54$。

还有第三条通向 $e^{\mathbf At}$ 的路，既不需要级数也不需要特征向量：复利极限 $(\mathbf I+t\mathbf A/n)^n$，当 $n\to\infty$。每一个因子把状态沿场移动短时间 $t/n$。极限来得有多快？在特征基里，乘积是 $\mathbf V\,\mathrm{diag}\bigl((1+\lambda_jt/n)^n\bigr)\mathbf V^{-1}$，因此只需问一个特征值。由于 $\log(1+z)=z-z^2/2+\cdots$，

$$
\left(1+\frac{\lambda t}{n}\right)^{n}
=\exp\Bigl(n\log\bigl(1+\tfrac{\lambda t}{n}\bigr)\Bigr)
\approx e^{\lambda t}\left(1-\frac{(\lambda t)^2}{2n}\right),
$$

因此每一个 $(1+\lambda_jt/n)^n$ 趋于 $e^{\lambda_jt}$，并以自身大小的分数 $|\lambda_jt|^2/(2n)$ 错过它。对 $t=2$ 的螺旋，这个分数对两个特征值都是 $2.5/n$，而 $|e^{\lambda t}|=e^{-1}$，这预示误差约为 $0.9/n$。单元格从特征分解计算 $e^{\mathbf At}$，并在三个 $n$ 值上把复利与它比较。

```{.python .input #odes-solvers-matrix-exponential}
A = np.array([[-0.5, -1.0], [1.0, -0.5]])      # spiral: eigenvalues -0.5 +- i
t, x0 = 2.0, np.array([2.0, 0.0])
lam, V = np.linalg.eig(A)                      # A = V diag(lam) V^{-1}
expAt = (V @ np.diag(np.exp(lam * t)) @ np.linalg.inv(V)).real
x = expAt @ x0
print('eigenvalues of A:', lam.round(4))
print('x(2) =', x.round(4), f' length {np.linalg.norm(x):.6f}')
for n in [2 ** 10, 2 ** 16, 2 ** 24]:          # compounding (I + tA/n)^n
    err = np.abs(np.linalg.matrix_power(np.eye(2) + (t / n) * A, n) - expAt).max()
    print(f'n = 2^{int(np.log2(n))}: error {err:.1e}, n * error = {n * err:.2f}')
```

状态 $(-0.3062,\,0.6690)$ 及其长度 $0.735759$ 与手算值一致。复利按预测速率收敛，并且不会更快：它的误差的最大元乘以 $n$，从 $n=2^{10}$ 到 $n=2^{24}$ 都停在 $0.90$。这是带矩阵利率的复利。它很好地定义了指数，却算得很差。经过将近一千七百万个复利周期，误差仍是 $5\times10^{-8}$。

### 由特征值得到的稳定性（Stability from Eigenvalues）

解耦形式让我们一眼看出线性系统是否安定下来。把每个特征值写成 $\lambda_j = a_j + \mathrm i\, b_j$。它的模态有大小 $|e^{\lambda_j t}| = e^{a_j t}$，因为 $e^{\mathrm i b_jt}=\cos b_jt+\mathrm i\sin b_jt$ 的模为 1。实部决定增长或衰减；虚部决定旋转。对可对角化的 $\mathbf A$，这给出下面的分类。

* 若对所有 $j$ 有 $\operatorname{Re}\lambda_j < 0$，则每一个模态都衰减，并且从每一个起点都有 $\mathbf{x}(t) \to \mathbf{0}$：原点是**渐近稳定的**（asymptotically stable）。最慢的模态决定衰减速率 $-\max_j \operatorname{Re}\lambda_j$。
* 若对某个 $j$ 有 $\operatorname{Re}\lambda_j > 0$，则该模态指数增长，并且每一个沿 $\mathbf v_j$ 有分量的起点都会逃走：原点是**不稳定的**（unstable）。
* 介于二者之间，满足 $\operatorname{Re}\lambda_j=0$ 的模态既不增长也不衰减。它静止不动或永远绕圈，正如旋转所做的。

复共轭对 $a\pm\mathrm ib$ 是带一般速率的螺旋：以角速度 $b$ 旋转，并按 $a$ 的符号衰减或增长。要看出这一点，把 $\lambda=a+\mathrm ib$ 的特征向量写成 $\mathbf v=\mathbf p+\mathrm i\mathbf q$，其中 $\mathbf p,\mathbf q$ 为实（线性无关，因为 $b\ne0$）。$\mathbf A\mathbf v=(a+\mathrm ib)\mathbf v$ 的实部与虚部是

$$
\mathbf A\mathbf p=a\mathbf p-b\mathbf q,
\qquad
\mathbf A\mathbf q=b\mathbf p+a\mathbf q .
$$

因此 $\mathbf A$ 把 $\mathbf p$ 与 $\mathbf q$ 的平面映到自身，并且在基 $(\mathbf q,\mathbf p)$ 下它是矩阵 $a\mathbf I+b\mathbf K$。于是对螺旋的计算给出

$$
e^{(a\mathbf I+b\mathbf K)t}=e^{at}\left(\cos bt\,\mathbf I+\sin bt\,\mathbf K\right):
$$

按 $e^{at}$ 缩放，再与角度 $bt$ 的旋转复合。同一块矩阵，在离散时间里迭代而不是流动，出现在 :numref:`subsec_mdl-complex-rotation`。

在二维里，这留下六幅图，而 :numref:`fig_mdl-dyn-phase-portraits` 画出每一种场各一幅。实特征值时，原点是**稳定结点**（stable node）（二者为负）、**不稳定结点**（unstable node）（二者为正）或**鞍点**（saddle）（一正一负）。复共轭对时，它是**稳定螺旋**（stable spiral）、**不稳定螺旋**（unstable spiral），或者当实部为零时是**中心**（center）。（零特征值被排除：它给出一整条静止的点。）稳定螺旋就是我们的运行例子。

![六个平面线性系统。上行，实特征值：稳定结点（二者为负）、不稳定结点（二者为正）与鞍点（符号相反），特征方向为虚线；轨迹沿它们进入或离开。下行，复共轭对 $a\pm\mathrm{i}b$：稳定螺旋（$a<0$）、不稳定螺旋（$a>0$）与中心（$a=0$，闭轨道）。](../img/mdl-dyn-phase-portraits.svg)
:label:`fig_mdl-dyn-phase-portraits`

训练中我们最常遇见上行。在二次损失 $\tfrac12\mathbf x^\top\mathbf H\mathbf x$ 上的连续时间梯度下降（gradient descent）是线性场 $\dot{\mathbf x}=-\mathbf H\mathbf x$，而对称的 $\mathbf H$ 有实特征值，因此这样的损失只产生结点与鞍点。旋转需要一个不是梯度的场，例如最小 GAN 的两名玩家，他们在一个中心里绕着均衡转圈（:numref:`sec_gan_convergence`）。

当 $\mathbf A$ 的特征向量太少而不能对角化时，模态获得多项式因子 $t^ke^{\lambda t}$。它们只对虚轴上的特征值改变判决，而练习 :exref:`ex_mdl-odes-solvers-repeated-eigenvalue` 算出最小的情形。

### 带输入的线性系统（Linear Systems with an Input）
:label:`subsec_mdl-ode-driven-linear`

到目前为止，没有什么从外部推动系统。读取序列的状态空间模型（:numref:`sec_ssm`）的状态服从带输入 $\mathbf u(t)$ 的线性方程，输入通过矩阵 $\mathbf B$ 进入状态：

$$
\dot{\mathbf x}=\mathbf A\mathbf x+\mathbf B\mathbf u(t),
\qquad \mathbf x(0)=\mathbf x_0 .
$$

矩阵指数同样求解这个方程，而一个观察就能找到解。没有输入时，量 $e^{-\mathbf At}\mathbf x(t)$ 停在 $\mathbf x_0$：它是沿自由运动被带回时刻 $0$ 的状态。有输入时，它只能以输入推动它的速度移动。确实，由于 $\tfrac{d}{dt}e^{-\mathbf At}=-e^{-\mathbf At}\mathbf A$，乘积法则（product rule）给出 $\tfrac{d}{dt}\bigl(e^{-\mathbf At}\mathbf x\bigr)
=e^{-\mathbf At}(\dot{\mathbf x}-\mathbf A\mathbf x)
=e^{-\mathbf At}\mathbf B\mathbf u$，
而右边不再含有 $\mathbf x$。从 $0$ 积到 $t$ 并乘以 $e^{\mathbf At}$ 得到

$$
\mathbf x(t)=e^{\mathbf At}\mathbf x_0
+\int_0^t e^{\mathbf A(t-s)}\,\mathbf B\mathbf u(s)\,ds .
$$
:eqlabel:`eq_mdl-ode-variation-of-constants`

这就是**常数变易**（variation of constants）公式，如此称呼是因为自由解 $e^{\mathbf At}\mathbf x_0$ 的常数 $\mathbf x_0$ 被允许随时间变化。状态是衰减后的起点，加上每一个过去的输入，每一个都按它到达以来的时间衰减。

序列模型每一步接收一个输入样本，而不是每一时刻都接收。因此把时间切成长度为 $h$ 的步，网格时刻 $t_n=nh$，网格状态 $\mathbf x_n=\mathbf x(t_n)$，并假定输入在每一步内恒定，$\mathbf u(s)=\mathbf u_n$，对 $s\in[t_n,t_n+h)$。这叫做*零阶保持*（zero-order hold）。把 :eqref:`eq_mdl-ode-variation-of-constants` 用到从时刻 $t_n$ 的 $\mathbf x_n$ 出发的一步。常数 $\mathbf u_n$ 从积分里出来，取 $\tau=t_{n+1}-s$，剩下的是 $\int_0^he^{\mathbf A\tau}d\tau$，对每一步都是同一个矩阵。因此网格状态服从一个线性循环（recurrence），没有任何近似：

$$
\mathbf x_{n+1}=\bar{\mathbf A}\,\mathbf x_n+\bar{\mathbf B}\,\mathbf u_n,
\qquad
\bar{\mathbf A}=e^{\mathbf Ah},
\qquad
\bar{\mathbf B}=\int_0^h e^{\mathbf A\tau}\,d\tau\;\mathbf B
=\mathbf A^{-1}\bigl(e^{\mathbf Ah}-\mathbf I\bigr)\mathbf B ,
$$
:eqlabel:`eq_mdl-ode-zoh`

其中最后一种形式需要 $\mathbf A$ 可逆。在一维里，它们是 $\bar a=e^{h\lambda}$ 与 $\bar b=(e^{h\lambda}-1)\,b/\lambda$，即 :numref:`subsec_zoh` 的状态空间模型所建立其上的系数（那里步长是 $\Delta$，状态是 $h$）。

要记住的一点是：每当 $\operatorname{Re}\lambda<0$，对每一个步长 $h>0$ 都有 $|e^{h\lambda}|=e^{h\operatorname{Re}\lambda}<1$：只要方程稳定，精确循环就稳定。比较一个复利周期的因子 $1+h\lambda$，它沿场走时间 $h$ 而不再看一眼。在 $\dot x=-50x$、$h=0.05$ 上，精确因子是 $e^{-2.5}=0.08$，而 $1+h\lambda=-1.5$ 翻转状态的符号并把它放大。这样沿场迈步就是 Euler 法，而 :numref:`sec_mdl-euler-runge-kutta` 表明因子 $-1.5$ 对一次训练做了什么。

循环只在输入于每一步内恒定时才精确，而序列模型读取的是步与步之间在动的信号样本。那时保持要付出什么代价？单元格在 $\dot x=\lambda x+\sin t$ 上从 $x(0)=1$ 跑到 $T=2$，输入保持在每一步开始时的值，并把结果与闭式解比较。它对慢速率 $\lambda=-1$ 与快速率 $\lambda=-50$ 都这样做，并在精确因子 $e^{h\lambda}$ 旁边打印 $1+h\lambda$。

```{.python .input #mdl-odes-zero-order-hold}
def zoh(lam, h, u, x0=1.0, T=2.0):
    """Exact steps of dx/dt = lam x + u(t), u held at u(t_n) over each step."""
    a, b = np.exp(h * lam), np.expm1(h * lam) / lam
    x = x0
    for n in range(round(T / h)):
        x = a * x + b * u(n * h)
    return x

def exact_sin(lam, T=2.0):
    """Solution of dx/dt = lam x + sin t with x(0) = 1, at time T."""
    c = 1 + lam ** 2
    return np.exp(lam * T) * (1 + 1 / c) - (lam * np.sin(T) + np.cos(T)) / c

print(f'{"lam":>5} {"h":>5} {"e^(h lam)":>10} {"1 + h lam":>10}'
      f' {"error at T":>11}')
for lam in [-1.0, -50.0]:
    for h in [0.5, 0.1, 0.02]:
        err = abs(zoh(lam, h, np.sin) - exact_sin(lam))
        print(f'{lam:5.0f} {h:5.2f} {np.exp(h * lam):10.3g}'
              f' {1 + h * lam:10.2f} {err:11.1e}')
```

循环本身什么都不近似，因此唯一的误差是保持的误差，它假装正弦在每一步内静止。它大约与步长成比例地收缩：对 $\lambda=-1$，在 $h=0.5$、$0.1$ 与 $0.02$ 时分别是 $0.068$、$0.0097$ 与 $0.0018$。应当研究的一行是 $\lambda=-50$、$h=0.5$，这一步比状态遗忘的时间 $1/|\lambda|$ 长二十五倍。那里精确因子是 $1.4\times10^{-11}$，误差是 $0.0016$，而因子 $1+h\lambda=-24$ 本会把状态炸掉。:numref:`subsec_zoh` 的模型建立在这一事实上。只要速率保持为负，训练可能选择的任何步长都不会使循环增长。

### 瞬态增长（Transient Growth）
:label:`subsec_mdl-ode-transient-growth`

对特征值判决还有一条告诫尚未给出。当每一个模态都衰减时，状态趋于零，但它的长度 $\|\mathbf x(t)\|$ 在途中不必下降。一个三角矩阵表明这一点：

$$
\dot{\mathbf x}=\begin{pmatrix}-1&10\\0&-2\end{pmatrix}\mathbf x,
\qquad \mathbf x_0=(0,1),
$$

特征值为 $-1$ 与 $-2$，二者为负。第二行只涉及 $x_2$，因此 $x_2(t)=e^{-2t}$。于是第一行是 $\dot x_1=-x_1+10e^{-2t}$，一个带输入的衰减方程，而 :eqref:`eq_mdl-ode-variation-of-constants` 给出

$$
x_1(t)=10\int_0^te^{-(t-s)}e^{-2s}\,ds=10\left(e^{-t}-e^{-2t}\right).
$$

第一个坐标从 $0$ 出发并上升，直到它的导数 $10(2e^{-2t}-e^{-t})$ 消失，即 $e^{-t}=\tfrac12$。那里，在 $t=\log2\approx0.69$，它等于 $10(\tfrac12-\tfrac14)=2.5$，而 $x_2=\tfrac14$，因此以长度 $1$ 出发的状态现在长度为 $\sqrt{2.5^2+0.25^2}\approx2.51$。从那时起 $x_1$ 衰减，长期像 $10e^{-t}$，即较慢模态的速率（:numref:`fig_mdl-dyn-nonnormal-transient`）。

![三角系统状态的长度 $\|\mathbf x(t)\|$，从 $\mathbf x_0=(0,1)$ 出发，纵轴为对数。它在 $t=\log 2$ 上升到 $2.51$，然后像 $10e^{-t}$ 那样衰减。虚线：对 $\boldsymbol\Lambda=\mathrm{diag}(-1,-2)$ 的 $\|e^{\boldsymbol\Lambda t}\|_2=e^{-t}$，即具有相同特征值的对角矩阵下，单位起点在时刻 $t$ 所能有的最大长度。两条曲线以相同斜率结束，而这就是特征值所能决定的全部。](../img/mdl-dyn-nonnormal-transient.svg)
:label:`fig_mdl-dyn-nonnormal-transient`

原因就是 :numref:`subsec_mdl-transient-growth` 的那一个，那里完整处理了离散时间情形：特征向量 $\mathbf v_1=(1,0)$ 与 $\mathbf v_2=(0.995,\,-0.0995)$ 张成的直线只相隔 $5.7^\circ$，因此短向量 $\mathbf x_0=10.0\,\mathbf v_1-10.05\,\mathbf v_2$ 是两个长向量之差。它们以不同速率衰减，而相消在二者都消亡之前就停止。特征值给出长期的衰减速率，而不是瞬态的大小。面对训练曲线时值得记住这一点：收敛的动量（momentum）运行可以在最初几步增长（练习 :exref:`ex_mdl-odes-solvers-transient-growth`）。

### 不动点处的线性化（Linearization at Fixed Points）
:label:`subsec_mdl-ode-linearization`

很少有非线性场有闭式解，但在场消失的那一点附近，它们表现得像线性场。自治场的**不动点**是满足 $\mathbf f(\mathbf x^\star)=\mathbf 0$ 的状态 $\mathbf x^\star$：放在那里的粒子永不移动。对连续可微的 $\mathbf f$ 与小位移 $\boldsymbol\delta(t)=\mathbf x(t)-\mathbf x^\star$，泰勒定理（Taylor's theorem）（:numref:`sec_mdl-multivariable_calculus`）给出

$$
\dot{\boldsymbol{\delta}}
= \mathbf{f}(\mathbf{x}^\star + \boldsymbol{\delta})
= \mathbf J\,\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|),
\qquad
\mathbf J = \frac{\partial \mathbf{f}}{\partial \mathbf{x}}(\mathbf{x}^\star) .
$$

在不动点附近，场就是它的雅可比矩阵（Jacobian）$\mathbf J$ 的线性场，直到一个比位移消失得更快的余项（remainder）。我们可以忽略这个余项吗？在大多数情形，可以。若 $\mathbf J$ 没有特征值为零实部，则不动点是**双曲的**（hyperbolic）。对双曲不动点，Hartman–Grobman 定理 :cite:`Hartman.1960,Grobman.1959`——我们不加证明地引用——说，在 $\mathbf x^\star$ 附近，非线性场的轨迹就是 $\dot{\boldsymbol\delta}=\mathbf J\boldsymbol\delta$ 的轨迹，直到一个连续的坐标变换。于是雅可比矩阵的特征值按上面的分类决定局部稳定性。

对连续时间梯度下降 $\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$，这是用新词说出的熟悉陈述。不动点是损失的临界点（critical point），雅可比矩阵是 $-\mathbf H$，即海森矩阵（Hessian）的负。因此在每个方向都有正曲率（curvature）的极小值是稳定结点，而损失的鞍点是流的鞍点。

阻尼摆是我们算出的那一个非线性场。在使重力与长度之比 $g/\ell$ 等于一的时间单位里，它从底部算起的角度 $\phi$ 服从 $\ddot\phi=-\sin\phi-c\dot\phi$，阻尼系数 $c\ge0$。取角速度 $\omega=\dot\phi$，它变成一阶系统，这里连同它的雅可比矩阵写出：

$$
\dot\phi=\omega,\qquad \dot\omega=-\sin\phi-c\,\omega,
\qquad
\mathbf J(\phi,\omega)=\begin{pmatrix}0&1\\-\cos\phi&-c\end{pmatrix}.
$$

不动点有 $\omega=0$ 与 $\sin\phi=0$：摆在 $\phi=0$ 处下垂，以及在 $\phi=\pi$ 处直立平衡。

* 在底部，$\mathbf J$ 有特征多项式 $\lambda^2+c\lambda+1$，对 $c<2$ 根为 $\lambda=-c/2\pm\mathrm i\sqrt{1-c^2/4}$。在 $c=0.5$ 时它们是 $-0.25\pm0.97\,\mathrm i$，一个稳定螺旋。这就是放开的摆的衰减振荡：它以大约 $2\pi/0.97$ 的周期摆动，同时振幅像 $e^{-t/4}$ 那样衰减。
* 在顶部，多项式是 $\lambda^2+c\lambda-1$，其根 $(-c\pm\sqrt{c^2+4})/2$ 之积为 $-1$，因此对每一个 $c$ 一个为正、一个为负。在 $c=0.5$ 时它们是 $0.78$ 与 $-1.28$：一个鞍点。只有一条曲线上的起点接近顶部。它们是以刚好合适的速度被甩上去的摆，停下来时像铅笔立在笔尖上那样平衡。

同样的计算——雅可比矩阵及其特征值——给任何光滑场的不动点分类，只有一个例外。当没有特征值有正实部、但有一个落在虚轴上时，线性化并不决定稳定性。场 $\dot x=-x^3$ 与 $\dot x=x^3$ 在原点的雅可比矩阵都是 $0$。第一个是稳定的，且 $x(t)=x_0/\sqrt{1+2x_0^2t}\to0$；第二个在 $t=1/(2x_0^2)$ 逃到无穷。

我们能把二者分开，只因为我们能求解它们。Lyapunov 在 1892 年的想法，在没有解的情况下决定这类情形：找一个运动只能减小的量。不动点 $\mathbf x^\star$ 的 **Lyapunov 函数**（Lyapunov function）是状态的连续可微函数 $V$，满足 $V(\mathbf x^\star)=0$，并且在附近每一个其他点 $V(\mathbf x)>0$，其值沿任何轨迹都不上升：

$$
\frac{d}{dt}V(\mathbf x(t))
=\nabla V(\mathbf x(t))^\top\mathbf f(\mathbf x(t))\le0 .
$$

中间的表达式是链式法则（chain rule），它需要场但不需要轨迹。从 $V$ 很小的地方出发的状态，永远到不了 $V$ 更大的地方，因此它停留在 $\mathbf x^\star$ 附近：不动点是稳定的。若不等式在 $\mathbf x^\star$ 之外是严格的，附近的状态收敛到它。对两个三次场取 $V(x)=x^2$，导数为 $2x\dot x$。在 $\dot x=-x^3$ 下这是 $-2x^4$，原点稳定。在 $\dot x=x^3$ 下这是 $+2x^4$：现在 $x^2$ 沿每一条轨迹增长，原点不稳定。

事实上我们已经用过这个想法。对螺旋，长度平方 $V=\|\mathbf x\|^2$ 服从 $\dot V=-V$。对连续时间梯度下降，从孤立极小值处的值量起的损失，在该极小值附近是 Lyapunov 函数，因为 $\tfrac{d}{dt}\mathcal L=\nabla\mathcal L^\top\dot{\mathbf x}=-\|\nabla\mathcal L\|^2$（练习 :exref:`ex_mdl-odes-solvers-gradient-flow-orbits`）。而摆有它的能量 $E=\tfrac12\omega^2+1-\cos\phi$，动能加势能，它在底部为零，并以速率

$$
\dot E=\omega\,\dot\omega+\sin\phi\,\dot\phi
=\omega(-\sin\phi-c\,\omega)+\omega\sin\phi=-c\,\omega^2\le0 .
$$

变化。阻尼只能带走能量。这对任何大小的摆动都成立，远离底部，那里雅可比矩阵无话可说。不等式不是严格的，因为能量在每一个转折点、$\omega=0$ 处会静止一瞬。阻尼摆仍然会停下来，还需要再一个论证，我们跳过。雅可比矩阵带着配方，Lyapunov 函数则没有。它必须被猜出来，而能量或损失是通常的第一猜。

到目前为止，公式做了全部工作。对由网络给出的场，根本没有公式，计算机只能迈步：读箭头，移动一点，再读一次。这样的步会偏离它们模仿的轨迹多远，它们会在方程并不失败的地方失败吗？

## 小结（Summary）

常微分方程在每一点规定一个速度，而第一个问题是这是否决定一次运动。当场是全局 Lipschitz 时，它确实决定：过每一点有一条轨迹，向前和向后，因此流映射是双射，模型可以由场定义。线性系统由 $e^{\mathbf At}=\mathbf Ve^{\boldsymbol\Lambda t}\mathbf V^{-1}$ 求解：特征值的实部决定衰减，虚部决定旋转。在每一步上保持恒定的输入，把方程变成精确的循环，并且当方程稳定时，在每一个步长上都稳定。特征值给出长期的衰减速率，而不是瞬态的大小，并且在双曲不动点处，它们通过雅可比矩阵给非线性场分类。在雅可比矩阵不能决定、或位移很大的地方，Lyapunov 函数可以：一个诸如能量或损失、任何轨迹都不能增大的量。当没有公式存在时，这些都不能计算轨迹。

## 练习

1. **一个指数，两种失败。** 考虑 $\dot x=|x|^\alpha$，其中 $\alpha>0$。
    1. 对 $0<\alpha<1$，找出满足 $x(0)=0$ 的每一个解，并核对 $\alpha=\tfrac12$ 给出 :numref:`fig_mdl-dyn-uniqueness-fan` 的扇。Picard–Lindelöf 定理的哪一条假设失败，在哪一点？
    1. 对 $\alpha=1$，定理适用。$L$ 是什么，从 $x(0)=0$ 出发的解是什么？
    1. 对 $\alpha>1$ 与 $x_0>0$，像正文求解 $\dot x=x^2$ 那样求解方程（对 $x^{1-\alpha}$ 求导），并找出解到达无穷的时刻。现在哪一条假设失败？证明从 $x(0)=0$ 出发的解仍然唯一。（两个解都在短时间内停留在 $|x|\le1$，那里场以常数 $\alpha$ 为 Lipschitz；在短区间上应用证明的唯一性步骤，然后重新起步。）
    1. 在 $\alpha=\tfrac12$ 的情形反转时间。方程 $\dot x=-\sqrt x$（$x\ge0$）在合适单位下描述通过底部小孔排水的桶里的水位（Torricelli 定律）。证明每一个解都在有限时间内到达 $0$ 并停在那里。空桶并不说出它何时流干：关于流映射的推论的哪一条陈述失败？
   :exlabel:`ex_mdl-odes-solvers-uniqueness-exponent`

1. **轨迹的分离。** 考虑形如 $\mathbf{f}(\mathbf{x}) = \mathbf W_2 \tanh(\mathbf W_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$ 的场，即神经常微分方程（neural ODE）所积分的那种场（:numref:`sec_mdl-neural-odes-cnf`）。
    1. 证明 $\mathbf{f}$ 在谱范数下以常数 $L = \|\mathbf W_2\|\,\|\mathbf W_1\|$ 为 Lipschitz。证明用到 $\tanh$ 的哪一条性质？当 $\tanh$ 换成 ReLU 时，这个界改变吗？
    1. 设 $\mathbf{x}(t)$ 与 $\mathbf{y}(t)$ 是 Lipschitz 常数为 $L$ 的自治场的两条轨迹。对 $\|\mathbf{x}(t) - \mathbf{y}(t)\|^2$ 求导，并证明

       $$
       e^{-Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\|
       \le \|\mathbf{x}(t) - \mathbf{y}(t)\|
       \le e^{Lt}\|\mathbf{x}(0) - \mathbf{y}(0)\| .
       $$

       下界对从不同点出发的两条轨迹意味着什么？两个界对 $\Phi_T$ 及其逆的 Lipschitz 常数意味着什么？
   :exlabel:`ex_mdl-odes-solvers-trajectory-separation`

1. **重特征值。** 矩阵 $\mathbf A=\left(\begin{smallmatrix}\lambda&1\\0&\lambda\end{smallmatrix}\right)$（$\lambda$ 为实）只有一个特征值，并且只有一个特征方向，因此 :eqref:`eq_mdl-ode-matrix-exp-eig` 对它不适用。
    1. 写 $\mathbf A=\lambda\mathbf I+\mathbf N$，并用 $\mathbf N^2=\mathbf 0$ 证明 $e^{\mathbf At}=e^{\lambda t}\left(\begin{smallmatrix}1&t\\0&1\end{smallmatrix}\right)$。这里为什么可以拆开指数？
    1. 从 $\mathbf x_0=(0,1)$ 出发，第一个坐标是 $te^{\lambda t}$。对 $\lambda<0$，找出它的峰值以及出现的时刻。对哪些 $\lambda$，因子 $t$ 会改变单凭 $\lambda$ 的符号给出的判决？
    1. 让 :numref:`subsec_mdl-ode-transient-growth` 的矩阵的两个特征值彼此靠近。对 $\left(\begin{smallmatrix}-1&10\\0&-1-\varepsilon\end{smallmatrix}\right)$ 与 $\mathbf x_0=(0,1)$，计算 $x_1(t)$ 以及它当 $\varepsilon\to0$ 时的极限。在这个极限里，两个特征方向之间的夹角发生什么，这对不能对角化的矩阵说明什么？
   :exlabel:`ex_mdl-odes-solvers-repeated-eigenvalue`

1. [code] **零阶保持。** 考虑标量方程 $\dot x=\lambda x+b\,u(t)$，其中 $\lambda<0$。（:numref:`sec_ssm` 里关于离散化规则的练习，把保持与把这个方程变成循环的另外三种方式比较。）
    1. 把 :eqref:`eq_mdl-ode-zoh` 特化到一维，得到 $\bar a=e^{h\lambda}$ 与 $\bar b=(e^{h\lambda}-1)\,b/\lambda$，并找出 $\bar b$ 当 $\lambda\to0$ 时的极限。证明对恒定输入，循环与方程安定在同一个值。
    1. 在移动输入的样本 $u(t_n)$ 上，循环求解由阶梯驱动的方程。论证阶梯平均而言是延迟 $h/2$ 的输入，并得出结论：到 $h$ 的一阶，时刻 $T$ 的误差大小为 $\tfrac h2\bigl|\int_0^Te^{\lambda(T-s)}\,b\,u'(s)\,ds\bigr|$。对 $\lambda=-1$、$b=1$、$u=\sin$ 与 $T=2$ 求值。它与 :numref:`subsec_mdl-ode-driven-linear` 的单元格对 $\lambda=-1$ 打印的三个误差有多接近？
    1. 改变该小节的单元格，使它在每一步的中点 $u(t_n+h/2)$ 采样输入。现在对 $\lambda=-1$，误差如何随 $h$ 下降，为什么？
   :exlabel:`ex_mdl-odes-solvers-zero-order-hold`

1. [code] **瞬态增长与非正规性。** ● 正文展示了一个有瞬态增长的矩阵。本练习找出增长如何依赖于特征向量之间的夹角，并在动量里再次遇见它。
    1. 对 $\mathbf A_\nu=\left(\begin{smallmatrix}-1&\nu\\0&-2\end{smallmatrix}\right)$ 与 $\mathbf x_0=(0,1)$，证明 $x_1(t)=\nu(e^{-t}-e^{-2t})$，并找出 $x_1$ 的峰值以及出现的时刻。数值找出使 $\|\mathbf x(t)\|$ 曾经超过 $\|\mathbf x_0\|$ 的最小 $\nu$。
    1. 计算 $\mathbf A_\nu$ 的两个特征向量之间的夹角作为 $\nu$ 的函数，在特征基里表示 $\mathbf x_0$，并把增长解释为两个大分量的相消。
    1. 对 $\nu=1,5,10,20$ 数值计算 $\max_t\|e^{\mathbf A_\nu t}\|_2$，并与从 $(0,1)$ 出发的轨迹的峰值比较。为什么前者永远不能小于后者？
    1. 在 $\mathcal L(x)=\tfrac\lambda2x^2$ 上的重球动量（heavy-ball momentum）是循环 $x_{k+1}=(1+\beta-\eta\lambda)x_k-\beta x_{k-1}$，:numref:`sec_mdl-euler-runge-kutta` 的练习 :exref:`ex_mdl-odes-solvers-heavy-ball-ode` 从阻尼振子导出它。它是线性映射 $(x_{k+1},x_k)=\mathbf M(x_k,x_{k-1})$，其中 $\mathbf M=\left(\begin{smallmatrix}1+\beta-\eta\lambda&-\beta\\1&0\end{smallmatrix}\right)$。证明 $\mathbf M$ 不是正规的，即 $\mathbf M\mathbf M^\top\ne\mathbf M^\top\mathbf M$（正规矩阵有正交特征向量，并且没有瞬态增长，:numref:`subsec_mdl-transient-growth`）。对 $\beta=0.9$，在 $\eta\lambda=0.1$ 与 $\eta\lambda=3$ 处计算它的特征值，并核对两种情形下它们的模都是 $\sqrt\beta\approx0.95$。从静止 $x_0=x_{-1}=1$ 跑两次。哪一次运行里 $\|(x_{k+1},x_k)\|$ 在衰减之前增长，增长多少步、峰值多大，损失在第一步发生什么？这对把动量运行的最初几次迭代读成发散说明什么？
   :exlabel:`ex_mdl-odes-solvers-transient-growth`

1. **梯度流不能绕圈。** 设 $\mathcal L$ 二次连续可微且有下界，并考虑梯度流 $\dot{\mathbf x}=-\nabla\mathcal L(\mathbf x)$。
    1. 证明 $\tfrac{d}{dt}\mathcal L(\mathbf x(t))=-\|\nabla\mathcal L(\mathbf x(t))\|^2$。得出结论：没有轨迹会回到它已经离开的点，因此梯度流没有闭轨道，也没有中心。
    1. 把恒等式从 $0$ 积到 $T$，并证明 $\min_{t\le T}\|\nabla\mathcal L(\mathbf x(t))\|^2\le(\mathcal L(\mathbf x_0)-\inf\mathcal L)/T$。这个界没有用到损失的哪些假设？
    1. 博弈 $\min_{x_1}\max_{x_2}x_1x_2$，其中 $x_1$ 下降、$x_2$ 上升值 $x_1x_2$，有场 $\dot x_1=-x_2$，$\dot x_2=x_1$：旋转 $\mathbf K$。证明这个场不是任何函数的负梯度。（比较 $\partial f_1/\partial x_2$ 与 $\partial f_2/\partial x_1$。）于是 (a) 对训练一个损失与训练两名玩家互相对抗之间的差别说明什么？
   :exlabel:`ex_mdl-odes-solvers-gradient-flow-orbits`

1. **线性化的极限。**
    1. 场 $\dot x=x^2$ 在原点的雅可比矩阵为 $0$，像正文的两个三次场一样。它在 :numref:`sec_mdl-ode-existence-uniqueness` 里的解对每一个起点 $x_0$ 都成立。找出状态接近原点的那些起点。原点是稳定、不稳定，还是只从一侧稳定？Hartman–Grobman 定理对这三个场说什么？
    1. 对阻尼摆，找出底部静止点从螺旋变成结点的阻尼 $c$。对 $c=0.5$、$c=2$ 与 $c=4$ 画出底部附近的相图，并描述放开的摆在每一种情形如何运动。
    1. 损失 $\mathcal L(w_1,w_2)=\tfrac12(w_1w_2-1)^2$ 是最小的深层线性网络的损失，两个权重之积拟合目标 $1$。写下它的梯度流 $\dot{\mathbf w}=-\nabla\mathcal L(\mathbf w)$，找出全部不动点，并给原点分类。证明在曲线 $w_1w_2=1$ 的每一点，雅可比矩阵有特征值 $0$ 与 $-(w_1^2+w_2^2)$。为什么不动点曲线上的任何一点都不能是双曲的，而负特征值仍然告诉你什么？
   :exlabel:`ex_mdl-odes-solvers-linearization-limits`

[Discussions](https://d2l.discourse.group/t/36837)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §38.1]{.kicker}

常微分方程、相图与流（Ordinary Differential Equations, Phase Portraits, and Flows）<br>**向量场 · Picard–Lindelöf 唯一性 · 流双射 · 矩阵指数 · 相图**
:::
:::

::: {.slide title="速度场何时决定唯一的运动？（When Does a Velocity Field Determine a Unique Motion?）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **全局 Lipschitz（$\dot{x} = -x, x_0 = 1$）：** 在整个 $[0, T]$ 上有唯一解 $x(t) = e^{-t}$，定义可逆流 $\Phi_t(x_0) = e^{-t}x_0$。
- **非 Lipschitz（$\dot{x} = \sqrt{|x|}, x_0 = 0$）：** 无穷多个解 $x_c(t) = (t-c)^2/4$ 从 $0$ 分叉，破坏唯一性与可逆性。
- **仅局部 Lipschitz（$\dot{x} = x^2, x_0 > 0$）：** 局部唯一，但在有限时刻 $t^\star = 1/x_0$ 爆炸到 $\infty$。
:::

::: {.col .fig .big}
@fig:ch38-dyn-well-posed-triad
:::
:::
:::

::: {.slide title="基本运动：指数衰减与旋转（Elementary Motions: Exponential Decay and Rotation）"}
[积木]{.kicker}

::: {.cols .vc}
::: {.col}
- **径向衰减（$\dot{x} = -x$）：** 速度向内，与距离成正比，使 $|x(t)| = e^{-t}|x_0|$ 收缩。
- **正交旋转（$\dot{\mathbf{x}} = \mathbf{K}\mathbf{x}$，其中 $\mathbf{K} = \left(\begin{smallmatrix}0 & -1 \\ 1 & 0\end{smallmatrix}\right)$）：** 因为 $\mathbf{x}^\top\mathbf{K}\mathbf{x} = 0$，速度垂直于位置，以单位角速度守恒长度 $\frac{d}{dt}\|\mathbf{x}\|^2 = 0$。
- **组合的平面螺旋（$\mathbf{A} = -\tfrac12\mathbf{I} + \mathbf{K}$）：** 特征值 $\lambda = -0.5 \pm \mathrm{i}$ 按 $e^{-t/2}$ 衰减，同时以 $1\text{ rad/s}$ 旋转。
:::

::: {.col .fig .big}
@fig:ch38-dyn-decay-plus-rotation
:::
:::
:::

::: {.slide title="运行例子：衰减加旋转是螺旋（Running Example: Decay Plus Rotation Is a Spiral）"}
[向量场]{.kicker}

把一半衰减速率与单位旋转组合，产生我们的运行平面系统 $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$：

::: {.cols .vc}
::: {.col}
- **系统矩阵：** $\mathbf{A} = -\tfrac{1}{2}\mathbf{I} + \mathbf{K} = \left(\begin{smallmatrix}-0.5 & -1 \\ 1 & -0.5\end{smallmatrix}\right)$。
- **长度演化：** 旋转项 $\mathbf{K}$ 保持长度，而 $-\tfrac{1}{2}\mathbf{I}$ 使它收缩：
  $$\frac{d}{dt}\|\mathbf{x}\|^2 = 2\,\mathbf{x}^\top \mathbf{A}\mathbf{x} = -\|\mathbf{x}\|^2$$
- **螺旋轨迹：** 范数按 $\|\mathbf{x}(t)\| = e^{-t/2}\|\mathbf{x}_0\|$ 衰减，同时以 $1$ rad/s 转入不动点 $\mathbf{x}^\star = \mathbf{0}$。
- **特征值签名：** $\mathbf{A}$ 有复特征值 $\lambda = -0.5 \pm \mathrm{i}$（实部 $=$ 衰减速率 $-\tfrac{1}{2}$，虚部 $=$ 角速度 $\pm 1$）。
:::

::: {.col .fig}
![](../img/mdl-dyn-ode-field.svg)
:::
:::
:::

::: {.slide title="初值问题及其积分形式（The Initial-Value Problem and Its Integral Form）"}
[形式定义]{.kicker}

一般的一阶常微分方程在每一点、每一时刻规定一个速度向量，并配上一个起始状态：

$$\dot{\mathbf{x}}(t) = \mathbf{f}(\mathbf{x}(t), t), \qquad \mathbf{x}(0) = \mathbf{x}_0 \in \mathbb{R}^d$$

- **向量场（$\mathbf{f}: \mathbb{R}^d \times \mathbb{R} \to \mathbb{R}^d$）：** 在时刻 $t$ 给每个位置 $\mathbf{x}$ 指定一支速度箭头 $\mathbf{f}(\mathbf{x}, t)$。当 $\mathbf{f}(\mathbf{x})$ 不依赖于 $t$ 时，系统是**自治的**（箭头静止，粒子在动）。
- **轨迹（$\mathbf{x}(t)$）：** 过 $\mathbf{x}_0$ 的可微曲线，其切量 $\dot{\mathbf{x}}(t)$ 在每一时刻匹配局部箭头 $\mathbf{f}(\mathbf{x}(t), t)$。
- **等价积分形式：** 由微积分基本定理把两边从 $0$ 积到 $t$，把状态表示为初值加上累积速度：
  $$\mathbf{x}(t) = \mathbf{x}_0 + \int_0^t \mathbf{f}(\mathbf{x}(s), s)\,ds$$
:::

::: {.slide title="唯一性何时失败：非 Lipschitz 分叉（When Uniqueness Fails: Non-Lipschitz Branching）"}
[反例]{.kicker}

若速度在一点附近变化太突然，单一初始条件可以生出无穷多条有效轨迹：

::: {.cols .vc}
::: {.col}
- **扇方程：** 考虑从静止出发（$x_0 = 0$）的 $\dot{x} = \sqrt{|x|}$。
- **无穷多个解：** 除 $x(t) \equiv 0$ 外，粒子可以在 $0$ 等到任何出发时刻 $c \ge 0$，然后沿抛物线离开：
  $$x_c(t) = \begin{cases} 0, & t \le c \\ (t - c)^2 / 4, & t > c \end{cases}$$
- **根本原因：** 导数 $\frac{d}{dx}\sqrt{x} = \frac{1}{2\sqrt{x}} \to \infty$，当 $x \to 0^+$。没有任何线性常数 $L$ 能在原点附近限制 $|f(x) - f(0)| \le L|x - 0|$。
:::

::: {.col .fig}
![](../img/mdl-dyn-uniqueness-fan.svg)
:::
:::
:::

::: {.slide title="Picard 迭代：用积分构造解（Picard Iteration: Building Solutions by Integration）"}
[构造性存在]{.kicker}

::: {.cols .vc}
::: {.col}
**Picard 积分算子** $P$ 把任何连续路径 $\boldsymbol{\varphi}$ 映到一条精炼路径：

$$(P\boldsymbol{\varphi})(t) = \mathbf{x}_0 + \int_0^t \mathbf{f}(\boldsymbol{\varphi}(s), s)\,ds$$

- **不动点等价：** $\boldsymbol{\varphi} = P\boldsymbol{\varphi}$ 当且仅当 $\boldsymbol{\varphi}$ 求解常微分方程。
- **Banach 压缩：** 当 $\mathbf{f}$ 全局 $L$-Lipschitz 时，取 $\delta = 1/(2L)$ 使每一步路径距离减半，而 $\lceil 2LT \rceil$ 次一致重新起步覆盖任何时域 $[0, T]$。
:::

::: {.col .fig}
@fig:ch38-dyn-picard-fixed-point
:::
:::
:::

::: {.slide title="Picard–Lindelöf 存在唯一性定理（The Picard–Lindelöf Existence and Uniqueness Theorem）"}
[核心定理]{.kicker}

对向量场从一点到下一点变化多快的全局界，使 Picard 算子 $P$ 成为严格压缩：

::: {.d2l-note .rule}
**定理（Picard–Lindelöf）：** 若 $\mathbf{f}(\mathbf{x}, t)$ 关于 $t$ 连续，并且关于 $\mathbf{x}$ **全局 $L$-Lipschitz**，
$$\|\mathbf{f}(\mathbf{x}, t) - \mathbf{f}(\mathbf{y}, t)\| \le L\,\|\mathbf{x} - \mathbf{y}\| \qquad \text{for all } \mathbf{x}, \mathbf{y} \in \mathbb{R}^d,\; t \in [0, T],$$
则 $\dot{\mathbf{x}} = \mathbf{f}(\mathbf{x}, t)$，$\mathbf{x}(0) = \mathbf{x}_0$ 对每一个 $\mathbf{x}_0$ 和每一个 $T > 0$，在 $[0, T]$ 上有**恰好一个**解。
:::

- **短区间上的压缩：** 用 $d(\boldsymbol{\varphi}, \boldsymbol{\psi}) = \max_{t \le \delta}\|\boldsymbol{\varphi}(t) - \boldsymbol{\psi}(t)\|$ 度量路径距离，把 Lipschitz 常数拉过积分给出：
  $$d(P\boldsymbol{\varphi}, P\boldsymbol{\psi}) \le \int_0^\delta L\,\|\boldsymbol{\varphi}(s) - \boldsymbol{\psi}(s)\|\,ds \le L\delta\,d(\boldsymbol{\varphi}, \boldsymbol{\psi})$$
- **全局延拓：** 取 $\delta = \frac{1}{2L}$ 使每一步 Picard 距离减半，保证在 $[0, \delta]$ 上收敛与唯一。因为 $L$ 是全局的，$\delta$ 不依赖于状态，因此 $\lceil 2LT \rceil$ 次重新起步覆盖整个 $[0, T]$。
:::

::: {.slide title="没有全局界的局部 Lipschitz：爆炸（Local Lipschitz Without Global Bounds: Blow-Up）"}
[定理的极限]{.kicker}

::: {.cols .vc}
::: {.col}
当 $f(x) = x^2$ 只是*局部* Lipschitz（在 $|x| \le \rho$ 上 $L_\rho = 2\rho$）时，解在有限时间内逃到 $+\infty$：

$$\dot{x} = x^2, \quad x(0) = x_0 > 0 \;\Longrightarrow\; x(t) = \frac{x_0}{1 - x_0 t}$$

- **定理为何失效：** 当 $x(t)$ 增长时，安全的 Picard 步 $\delta_\rho = 1/(2L_\rho) = 1/(4\rho)$ 收缩，重新起步可以加总成有限时间。它们只保证解存在一段时间；爆炸时刻 $t^\star = 1/x_0$ 从公式读出。
:::

::: {.col .fig}
@fig:ch38-dyn-finite-time-blowup
:::
:::
:::

::: {.slide title="流映射是空间的光滑双射（The Flow Map Is a Smooth Bijection of Space）"}
[流映射与可逆性]{.kicker}

::: {.cols .vc}
::: {.col}
固定一个全局 Lipschitz 向量场并改变 $\mathbf{x}_0$，定义**流映射** $\Phi_t(\mathbf{x}_0) = \mathbf{x}(t)$：

$$\Phi_0 = \mathrm{id}, \qquad \Phi_{t+s} = \Phi_t \circ \Phi_s, \qquad \Phi_t^{-1} = \Phi_{-t}$$

- **双射与不相交：** 反转时间（$\dot{\mathbf{y}} = -\mathbf{f}(\mathbf{y}, T-s)$）也是全局 $L$-Lipschitz 的，因此不同轨迹永远不能在时空中相交，并且 $\Phi_T : \mathbb{R}^d \to \mathbb{R}^d$ 是光滑双射。
:::

::: {.col .fig}
@fig:ch38-dyn-flow-group-bijection
:::
:::
:::

::: {.slide title="线性系统与矩阵指数级数（Linear Systems and the Matrix Exponential Series）"}
[线性常微分方程]{.kicker}

正如 $\dot{x} = ax$ 由 $x(t) = e^{at}x_0$ 求解，$d$ 维线性系统 $\dot{\mathbf{x}} = \mathbf{A}\mathbf{x}$ 由**矩阵指数**幂级数求解：

$$e^{\mathbf{A}t} = \sum_{k=0}^\infty \frac{(\mathbf{A}t)^k}{k!} = \mathbf{I} + t\mathbf{A} + \frac{t^2}{2}\mathbf{A}^2 + \frac{t^3}{6}\mathbf{A}^3 + \cdots$$

- **普遍收敛：** 谱范数的次可乘性（$\|\mathbf{A}^k\| \le \|\mathbf{A}\|^k$）保证级数逐项被收敛的标量指数 $e^{\|\mathbf{A}\||t|}$ 控制。
- **逐项求导：** 对级数求导表明 $\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0$ 是唯一的 Picard–Lindelöf 解（$L = \|\mathbf{A}\|_2$）：
  $$\frac{d}{dt}e^{\mathbf{A}t} = \sum_{k=1}^\infty \frac{\mathbf{A}^k t^{k-1}}{(k-1)!} = \mathbf{A}\sum_{j=0}^\infty \frac{(\mathbf{A}t)^j}{j!} = \mathbf{A}e^{\mathbf{A}t}$$
:::

::: {.slide title="谱解耦成独立特征模态（Spectral Decoupling into Independent Eigenmodes）"}
[特征分解]{.kicker}

::: {.cols .vc}
::: {.col}
对角化 $\mathbf{A} = \mathbf{V}\boldsymbol{\Lambda}\mathbf{V}^{-1}$ 使 $(\mathbf{A}t)^k = \mathbf{V}(\boldsymbol{\Lambda}t)^k\mathbf{V}^{-1}$ 望远镜式消去，并解耦矩阵指数：

$$e^{\mathbf{A}t} = \mathbf{V}\,\mathrm{diag}\!\left(e^{\lambda_1 t}, \ldots, e^{\lambda_d t}\right)\mathbf{V}^{-1}$$

- **模态叠加：** 展开 $\mathbf{x}_0 = \sum_{j=1}^d c_j\mathbf{v}_j$，把系统解耦成 $d$ 个独立的标量指数 $\mathbf{x}(t) = \sum_{j=1}^d c_j e^{\lambda_j t}\mathbf{v}_j$。
:::

::: {.col .fig}
@fig:ch38-dyn-spectral-decoupling
:::
:::
:::

::: {.slide title="平面螺旋的闭式矩阵指数（Closed-Form Matrix Exponential for the Planar Spiral）"}
[交换矩阵]{.kicker}

::: {.cols .vc}
::: {.col}
因为 $-\tfrac12\mathbf{I}$ 与 $\mathbf{K}$ 交换，$e^{(-\frac12\mathbf{I} + \mathbf{K})t} = e^{-t/2\mathbf{I}}e^{\mathbf{K}t}$：

$$e^{\mathbf{A}t} = e^{-t/2}\begin{pmatrix}\cos t & -\sin t \\ \sin t & \cos t\end{pmatrix}$$

- **$\mathbf{K}$ 的循环幂：** 由于 $\mathbf{K}^2 = -\mathbf{I}$，偶次幂加总为 $\cos t\,\mathbf{I}$，奇次幂加总为 $\sin t\,\mathbf{K}$。
- **不交换警告：** 当 $\mathbf{P}\mathbf{Q} \neq \mathbf{Q}\mathbf{P}$ 时，$e^{\mathbf{P}+\mathbf{Q}} \neq e^{\mathbf{P}}e^{\mathbf{Q}}$。
:::

::: {.col .fig}
@fig:ch38-dyn-spiral-matrix-exp
:::
:::
:::

::: {.slide title="矩阵复利只以 O(1/n) 收敛（Matrix Compound Interest Converges Only at O(1/n)）"}
[数值核对]{.kicker}

沿线性场取 $n$ 个长度为 $t/n$ 的短步，给出复利近似 $(\mathbf{I} + t\mathbf{A}/n)^n \approx e^{\mathbf{A}t}$，它在每个特征值上的误差由 $\log(1 + z) = z - z^2/2 + \cdots$ 支配：

$$\left(1 + \frac{\lambda t}{n}\right)^n \approx e^{\lambda t}\left(1 - \frac{(\lambda t)^2}{2n}\right) \;\Longrightarrow\; \text{error at } t = 2 \text{ is } \frac{|\lambda t|^2}{2n}e^{-1} = \frac{2.5\,e^{-1}}{n} \approx \frac{0.92}{n}$$

@!odes-solvers-matrix-exponential
:::

::: {.slide title="特征值谱与平面相图（Eigenvalue Spectrum and Planar Phase Portraits）"}
[稳定性分类]{.kicker}

把每个特征值写成 $\lambda_j = a_j + \mathrm{i}\,b_j$，模态大小按 $|e^{\lambda_j t}| = e^{a_j t}$ 缩放，同时以角速度 $b_j$ 旋转：

::: {.cols .vc}
::: {.col}
- **渐近稳定（$\max_j a_j < 0$）：** 每一个模态都以最慢特征值 $-\max_j \operatorname{Re}\lambda_j$ 设定的速率衰减到 $\mathbf{0}$。
- **不稳定（$\max_j a_j > 0$）：** 任何沿扩张特征向量 $\mathbf{v}_j$ 有分量的初始状态都指数逃走。
- **梯度流对博弈：** 连续梯度下降 $\dot{\mathbf{x}} = -\mathbf{H}\mathbf{x}$ 有对称海森矩阵 $\mathbf{H}$，特征值纯实（只产生结点与鞍点，上行）；像 GAN 这样的极小极大博弈有复特征值，在中心或螺旋里绕圈（下行）。
:::

::: {.col .fig}
![](../img/mdl-dyn-phase-portraits.svg)
:::
:::
:::

::: {.slide title="受驱动线性系统与常数变易（Driven Linear Systems and Variation of Constants）"}
[状态空间模型]{.kicker}

在连续时间状态空间模型（SSM）里，外部输入序列 $\mathbf{u}(t)$ 通过输入矩阵 $\mathbf{B}$ 驱动隐藏状态：

$$\dot{\mathbf{x}}(t) = \mathbf{A}\mathbf{x}(t) + \mathbf{B}\mathbf{u}(t), \qquad \mathbf{x}(0) = \mathbf{x}_0$$

- **积分因子（$e^{-\mathbf{A}t}$）：** 沿自由运动把状态拉回 $t = 0$，通过乘积法则消去 $\mathbf{A}\mathbf{x}$ 项：
  $$\frac{d}{dt}\left(e^{-\mathbf{A}t}\mathbf{x}(t)\right) = e^{-\mathbf{A}t}\big(\dot{\mathbf{x}}(t) - \mathbf{A}\mathbf{x}(t)\big) = e^{-\mathbf{A}t}\mathbf{B}\mathbf{u}(t)$$
- **常数变易公式：** 从 $0$ 积到 $t$ 并乘以 $e^{\mathbf{A}t}$，把状态表示为衰减后的起点加上对全部过去输入的卷积：
  $$\mathbf{x}(t) = e^{\mathbf{A}t}\mathbf{x}_0 + \int_0^t e^{\mathbf{A}(t-s)}\,\mathbf{B}\mathbf{u}(s)\,ds$$
:::

::: {.slide title="零阶保持：状态空间模型的精确离散化（Zero-Order Hold: Exact Discretization for SSMs）"}
[精确循环]{.kicker}

::: {.cols .vc}
::: {.col}
在每一步上保持输入恒定（在 $[t_n, t_n + h)$ 上 $\mathbf{u}(s) = \mathbf{u}_n$），给出状态空间模型（S4、Mamba）的**精确零阶保持循环**：

$$\mathbf{x}_{n+1} = \bar{\mathbf{A}}\,\mathbf{x}_n + \bar{\mathbf{B}}\,\mathbf{u}_n, \quad \bar{\mathbf{A}} = e^{\mathbf{A}h}, \quad \bar{\mathbf{B}} = \mathbf{A}^{-1}\big(e^{\mathbf{A}h} - \mathbf{I}\big)\mathbf{B}$$

- **无条件稳定：** 每当 $\operatorname{Re}\lambda < 0$，对*每一个*步长 $h > 0$ 都有 $|\bar{a}| = e^{h\operatorname{Re}\lambda} < 1$（在 $\lambda = -50, h = 0.05$ 时，$\bar{a} = e^{-2.5} \approx 0.082$，而 Euler 的 $1 + h\lambda = -1.5$ 爆炸）。
:::

::: {.col .fig}
@fig:ch38-dyn-zoh-exact-ssm
:::
:::
:::

::: {.slide title="在快模态与慢模态上测量零阶保持（Measuring Zero-Order Hold Across Fast and Slow Modes）"}
[数值实验]{.kicker}

把 $\dot{x} = \lambda x + \sin t$ 积分到 $T = 2$，输入在每一步上保持恒定，对移动的正弦波只产生 $O(h)$ 的保持误差，从不产生不稳定——即使在 $h|\lambda| = 25$：

@!mdl-odes-zero-order-hold

::: {.d2l-note}
在 $\lambda = -50$、$h = 0.5$ 时，步长是弛豫时间 $1/|\lambda|$ 的 $25\times$，但零阶保持循环仍然稳如磐石（$e^{h\lambda} = 1.4 \times 10^{-11}$，误差 $1.6 \times 10^{-3}$），而 $1 + h\lambda = -24$ 爆炸。
:::
:::

::: {.slide title="非正规矩阵与衰减前的瞬态增长（Non-Normal Matrices and Transient Growth Before Decay）"}
[瞬态动力学]{.kicker}

::: {.cols .vc}
::: {.col}
当 $\mathbf{A}\mathbf{A}^\top \neq \mathbf{A}^\top\mathbf{A}$ 时，几乎平行的特征向量可以在渐近衰减之前造成可观的瞬态增长：

$$\dot{\mathbf{x}} = \begin{pmatrix}-1 & 10 \\ 0 & -2\end{pmatrix}\mathbf{x}, \quad \mathbf{x}_0 = \begin{pmatrix}0 \\ 1\end{pmatrix} \;\Longrightarrow\; x_1(t) = 10\left(e^{-t} - e^{-2t}\right)$$

- **$2.5\times$ 范数尖峰：** 尽管 $\lambda_1 = -1, \lambda_2 = -2 < 0$，特征向量相隔 $5.7^\circ$，因此 $\|\mathbf{x}(t)\|$ 在 $t = \log 2$ 爬到 $2.51$ 然后衰减（解释早期动量尖峰）。
:::

::: {.col .fig}
@fig:ch38-dyn-nonnormal-transient
:::
:::
:::

::: {.slide title="双曲不动点处的局部线性化（Local Linearization at Hyperbolic Fixed Points）"}
[非线性系统]{.kicker}

::: {.cols .vc}
::: {.col}
在不动点 $\mathbf{f}(\mathbf{x}^\star) = \mathbf{0}$ 附近，光滑非线性常微分方程表现得像它的雅可比线性化 $\dot{\boldsymbol{\delta}} = \mathbf{J}(\mathbf{x}^\star)\boldsymbol{\delta}$：

- **Hartman–Grobman 定理：** 若 $\mathbf{x}^\star$ 是**双曲的**（对所有 $j$ 有 $\operatorname{Re}\lambda_j \neq 0$），则局部非线性流与 $\dot{\boldsymbol{\delta}} = \mathbf{J}\boldsymbol{\delta}$ 拓扑共轭。
- **阻尼摆（$\ddot{\phi} + 0.5\dot{\phi} + \sin\phi = 0$）：** 下垂底部 $(0, 0)$ 有 $\lambda = -0.25 \pm 0.97\mathrm{i}$（稳定螺旋）；直立顶部 $(\pi, 0)$ 有 $\lambda = +0.78, -1.28$（不稳定鞍点）。
:::

::: {.col .fig .big}
@fig:ch38-dyn-hartman-grobman-pendulum
:::
:::
:::

::: {.slide title="概念检查：唯一性、谱与离散化（Concept Check: Uniqueness, Spectra, and Discretization）"}
[概念检查]{.kicker}

检验你对向量场、矩阵指数与局部稳定性的理解：

1. **全局存在与唯一：** 标量场 $\dot{x} = \tanh(x)$、$\dot{x} = x^3$ 与 $\dot{x} = |x|^{1/3}$ 中，哪一个保证从每一个起点 $x_0 \in \mathbb{R}$ 在 $[0, T]$ 上有唯一轨迹？
2. **梯度流相图：** 在二次可微损失 $\mathcal{L}$ 上的连续时间梯度下降 $\dot{\mathbf{x}} = -\nabla\mathcal{L}(\mathbf{x})$，能否绕临界点 $\mathbf{x}^\star$ 螺旋？
3. **状态空间模型步稳定性：** 对以步长 $h = 0.1$ 离散化的 $\dot{x} = -100x + u(t)$，比较精确零阶保持状态乘子 $\bar{a}$ 与朴素线性乘子 $1 + h\lambda$。

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 只有 $\dot{x} = \tanh(x)$（全局 Lipschitz，且 $L = \max \operatorname{sech}^2(x) = 1$）。场 $x^3$ 对 $x_0 \ne 0$ 在有限时间爆炸，而 $|x|^{1/3}$ 在 $x_0 = 0$ 违反 Lipschitz 唯一性。
2. **否：** 在任何临界点，$-\nabla\mathcal{L}$ 的雅可比矩阵是对称海森矩阵的负 $-\mathbf{H}(\mathbf{x}^\star)$，其特征值纯实（$\mathrm{i}b_j = 0$）。梯度流形成结点与鞍点，从不形成螺旋或中心。
3. 精确零阶保持给出 $\bar{a} = e^{-10} \approx 4.5 \times 10^{-5}$（稳定收缩），而 $1 + h\lambda = 1 - 10 = -9$ 每一步放大 $9\times$。
:::
:::

::: {.slide title="小结：常微分方程与流（Summary: Ordinary Differential Equations and Flows）"}
[要点]{.kicker}

| 概念 | 数学形式 | 深度学习与系统中的角色 |
| :--- | :--- | :--- |
| **Picard–Lindelöf 定理** | $\|\mathbf{f}(\mathbf{x},t) - \mathbf{f}(\mathbf{y},t)\| \le L\|\mathbf{x} - \mathbf{y}\|$ | 保证 $[0, T]$ 上唯一、不相交的轨迹 |
| **双射流映射** | $\Phi_T(\mathbf{x}_0) = \mathbf{x}(T)$, $\Phi_T^{-1} = \Phi_{-T}$ | 使神经常微分方程与连续正规化流可逆 |
| **矩阵指数** | $e^{\mathbf{A}t} = \mathbf{V}\mathrm{diag}(e^{\lambda_1 t}, \ldots, e^{\lambda_d t})\mathbf{V}^{-1}$ | 把线性动力学解耦成 $d$ 个独立特征模态 |
| **特征值稳定性** | $\lambda_j = a_j + \mathrm{i}b_j \implies |e^{\lambda_j t}| = e^{a_j t}$ | 实部 $a_j < 0$ 设定衰减速率；虚部 $b_j$ 设定旋转 |
| **零阶保持（ZOH）** | $\mathbf{x}_{n+1} = e^{\mathbf{A}h}\mathbf{x}_n + \mathbf{A}^{-1}(e^{\mathbf{A}h}-\mathbf{I})\mathbf{B}\mathbf{u}_n$ | 状态空间模型的精确、无条件稳定循环 |
| **雅可比线性化** | $\dot{\boldsymbol{\delta}} = \mathbf{J}(\mathbf{x}^\star)\boldsymbol{\delta} + o(\|\boldsymbol{\delta}\|)$ | 给不动点分类（梯度流中的极小值对鞍点） |
:::
