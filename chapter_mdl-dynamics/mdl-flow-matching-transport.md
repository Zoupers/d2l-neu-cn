# 流匹配与最优传输（Flow Matching and Optimal Transport）
:label:`sec_mdl-flow-matching-transport`

上一节的采样器（sampler）每一步调用一次得分（score），逆向链要一千次，确定性跨步只要几十次。它们需要这么多步，因为从噪声到数据的路径是弯的，而求解器只能一小段一小段地跟随弯曲路径。那些路径不是谁设计的。它们随加噪过程而来。我们能不能自己选择从噪声到数据的路径，并选择一条求解器可以走长步的路径？

想象两个数据点位于 $-2$ 与 $+2$，以及一团必须落在它们上面的高斯噪声云。若每一个粒子以恒定速度沿直线朝自己的点运动，长度为 $1$ 的一步 Euler 会把它精确送到那里。但速度场（velocity field）是位置与时间的一个函数。前往不同点的粒子经过同一处，而那里的场只能指向一个方向。

流匹配（flow matching）:cite:`Lipman.Chen.BenHamu.ea.2022` 与整流流（rectified flow）:cite:`Liu.Gong.Liu.2022` 确实做了选择：它们规定路径，只学习沿它移动质量的速度。哪些路径最便宜是一个更老的问题，即*最优传输*（optimal transport）问题。Gaspard Monge 在 1781 年问过怎样把一堆土移进一个坑，而在平方距离下，最便宜的运动原来就是我们刚才希望的那一种：每一个粒子以恒定速度走直线 :cite:`McCann.1997,Benamou.Brenier.2000`。

一次回归训练由简单片段拼成的任何路径的速度，因为那个速度是对粒子的平均，而最小二乘（least squares）学习平均（:numref:`sec_mdl-flow-matching`）。直线片段仍给出弯曲的流。把噪声与数据重新配对把它拉直（:numref:`sec_mdl-rectified-flow`），而最优传输说出重新配对瞄准什么（:numref:`sec_mdl-ot-connection`）。两部分可以等到第二遍阅读：:numref:`sec_mdl-score-velocity-dictionary` 中高斯路径定义之后得分、噪声与速度之间的换算，以及 :numref:`sec_mdl-sampling-learned-dynamics` 的求解器比较。

::: {.callout-important title="一个时钟（One clock）"}
时间像上一节那样走，从 $t = 0$ 的数据到噪声，现在放在 $t = 1$。这对得分与速度同样成立：训练在时间上向前给数据加噪，而每一个采样器从 $t = 1$ 积到 $t = 0$。

本节引用的流匹配论文及其代码把时间反过来走，从 $0$ 的噪声到 $1$ 的数据（:numref:`fig_mdl-dyn-time-conventions`）。要把一个公式与它们的公式比较，把它们的 $t$ 换成 $1 - t$，把它们的噪声 $\mathbf{x}_0$ 读作我们的 $\boldsymbol{\epsilon}$，把它们的数据 $\mathbf{x}_1$ 读作我们的 $\mathbf{x}_0$，并翻转每一个速度的符号。
:::

![一个时钟与论文的时钟。本书（上）把数据放在 $t = 0$、噪声放在 $t = 1$，在时间上向前给数据加噪，并从 $1$ 到 $0$ 积分得分或速度来采样。流匹配论文（下）把噪声放在 $0$、数据放在 $1$，并向前采样。端点密度相同；换元 $t \mapsto 1 - t$ 把一个时钟变成另一个，并翻转每一个速度的符号。](../img/mdl-dyn-time-conventions.svg)
:label:`fig_mdl-dyn-time-conventions`

数据是 $\mathbf{x}_0 \sim p_0$，而 $p_t$ 是从 $p_0$ 到噪声 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 的密度路径。噪声端的一个样本有两个名字：当它是高斯噪声时叫 $\boldsymbol{\epsilon}$，如上一节；在关于配对（pairing）的陈述里叫 $\mathbf{x}_1$，那些陈述对任何两个端点律都成立。

```{.python .input #mdl-flow-matching-transport-flow-matching-and-optimal-transport}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-flow-matching-transport-flow-matching-and-optimal-transport}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-flow-matching-transport-flow-matching-and-optimal-transport}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-flow-matching-transport-flow-matching-and-optimal-transport}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-flow-matching-transport-flow-matching-and-optimal-transport-1}
#@tab mxnet
from mxnet import lr_scheduler
```

## 流匹配（Flow Matching）
:label:`sec_mdl-flow-matching`

### 概率路径与速度场（Probability Paths and Velocity Fields）

扩散从加噪过程得到它的路径，然后必须学习得分才能把那个过程倒着跑。这里路径由我们选择。**概率路径**（probability path）是一族密度 $(p_t)_{t \in [0, 1]}$，其中 $p_0$ 是数据、$p_1$ 是噪声。速度场 $\mathbf{u}_t$ *实现*该路径，若这一对满足 :numref:`sec_mdl-continuity-equation` 的连续性方程（continuity equation），它说被速度场移动的密度按质量的净流入改变，

$$
\partial_t p_t + \nabla \cdot (p_t\, \mathbf{u}_t) = 0 .
$$

于是，对 Lipschitz 场，从 $t = 1$ 处 $p_1$ 的一个样本把 $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x})$ 积到 $t = 0$，在每一时刻给出 $p_t$ 的一个样本，并在 $t = 0$ 给出数据的一个样本。注意方向。场指向加噪所走的方向，从数据朝向噪声，而采样器逆着它走步。若网络 $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ 逼近 $\mathbf{u}_t$，生成就是从噪声出发的一次常微分方程求解。这样一个模型是在时间上倒着跑的连续正规化流（continuous normalizing flow）（:numref:`sec_mdl-continuous-normalizing-flows`）：它从 $t = 1$ 到 $t = 0$ 的流映射（flow map）就是生成器。流匹配训练它，甚至一次也不求解常微分方程。自然的目标是**流匹配损失**（flow-matching loss）

$$
\mathcal{L}_{\mathrm{FM}}(\boldsymbol{\theta})
= \mathbb{E}_{t \sim \mathcal{U}[0,1],\ \mathbf{x} \sim p_t}
\left[\, \left\| \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t) - \mathbf{u}_t(\mathbf{x}) \right\|^2 \right].
$$
:eqlabel:`eq_mdl-fm-loss`

它是网络对照真实速度的均方误差，对时间并对云平均。照它现在的样子没有用，因为它对一个我们不能求值的场回归：$\mathbf{u}_t$ 依赖于整个数据分布。

因此我们用能写下来的片段建造路径。设从律 $q$ 抽出的条件变量 $\mathbf{z}$ 是一个数据点，或一个噪声点与一个数据点的对。对 $\mathbf{z}$ 的每一个值，挑一个小的移动团块 $p_t(\mathbf{x} \mid \mathbf{z})$，它在 $t = 0$ 坐在数据点上，并在 $t = 1$ 结束于噪声：若 $\mathbf{z}$ 是数据点则铺满全部噪声，若 $\mathbf{z}$ 是一对则落在它自己的噪声点上。每一个团块带着一个我们以闭式（closed form）知道的速度 $\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$。路径是团块的混合，$p_t(\mathbf{x}) = \int p_t(\mathbf{x} \mid \mathbf{z})\, q(\mathbf{z})\, d\mathbf{z}$，我们用 $\mathbf{x}_t$ 表示它的一个粒子：从 $q$ 抽取 $\mathbf{z}$，再在时刻 $t$ 抽取它团块的一个点。哪个速度移动混合？本节的一切都靠这个答案。

**命题（边缘速度是后验均值）。** *假定对每一个 $\mathbf{z}$，密度 $p_t(\cdot \mid \mathbf{z})$ 为正，并且在 $(\mathbf{x}, t)$ 上连续可微，它以连续可微的速度满足连续性方程
$\partial_t p_t(\mathbf{x} \mid \mathbf{z}) = -\nabla \cdot \left( p_t(\mathbf{x} \mid \mathbf{z})\, \mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \right)$，并且下面的积分可以在积分号下求导。在 $\{p_t > 0\}$ 上定义*
**边缘速度**（marginal velocity）

$$
\mathbf{u}_t(\mathbf{x})
= \mathbb{E}\left[ \mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x} \right]
= \int \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\,
\frac{p_t(\mathbf{x} \mid \mathbf{z})\, q(\mathbf{z})}{p_t(\mathbf{x})}\, d\mathbf{z}.
$$
:eqlabel:`eq_mdl-marginal-velocity`

*则 $(p_t, \mathbf{u}_t)$ 满足连续性方程。*

云在 $\mathbf{x}$ 处的速度，是可能把一个粒子放到 $\mathbf{x}$ 的那些团块速度的平均，每一个按它这样做的可能性加权。

**证明。** 在积分号下对混合求导，代入条件连续性方程，并把散度拉出积分：

$$
\begin{aligned}
\partial_t p_t(\mathbf{x})
&= \int \partial_t p_t(\mathbf{x} \mid \mathbf{z})\, q(\mathbf{z})\, d\mathbf{z} \\
&= -\nabla \cdot \int p_t(\mathbf{x} \mid \mathbf{z})\, \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\, q(\mathbf{z})\, d\mathbf{z}
= -\nabla \cdot \left( p_t(\mathbf{x})\, \mathbf{u}_t(\mathbf{x}) \right).
\end{aligned}
$$

最后一步乘以并除以 $p_t(\mathbf{x})$，并认出 :eqref:`eq_mdl-marginal-velocity`。$\blacksquare$

只有一个团块经过之处，边缘速度就是那个团块的速度。若干个经过之处，它是它们的平均，而这一平均将使流弯曲。

### 条件流匹配定理（The Conditional Flow Matching Theorem）

:eqref:`eq_mdl-fm-loss` 的目标是一个我们能对每一个样本计算的量的后验均值 :eqref:`eq_mdl-marginal-velocity`。由回归引理（regression lemma）（:numref:`sec_mdl-denoising-score-matching`），对照逐样本目标的最小二乘拟合它的条件均值。因此我们可以对逐样本量回归，而这正是**条件流匹配**（conditional flow matching, CFM）损失所做的：

$$
\mathcal{L}_{\mathrm{CFM}}(\boldsymbol{\theta})
= \mathbb{E}_{t,\ \mathbf{z} \sim q,\ \mathbf{x} \sim p_t(\cdot \mid \mathbf{z})}
\left[\, \left\| \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t) - \mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \right\|^2 \right].
$$
:eqlabel:`eq_mdl-cfm-loss`

它只需要 $(t, \mathbf{z}, \mathbf{x})$ 的一个样本以及闭式条件速度。

**定理（CFM 训练边缘场）。** *设 $\mathbf{u}_t$ 是边缘速度 :eqref:`eq_mdl-marginal-velocity`，并假定
$\mathbb{E}\|\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\|^2 < \infty$。则*

$$
\mathcal{L}_{\mathrm{CFM}}(\boldsymbol{\theta})
= \mathcal{L}_{\mathrm{FM}}(\boldsymbol{\theta}) + C
$$

*其中 $C$ 不依赖于 $\boldsymbol{\theta}$。特别地，两个目标有相同的梯度与相同的极小化点*
:cite:`Lipman.Chen.BenHamu.ea.2022,Tong.Fatras.Malkin.ea.2023`。

**证明。** 把回归引理用于 $X = (\mathbf{x}, t)$，其中
$\mathbf{x} \sim p_t(\cdot \mid \mathbf{z})$，以及
$Y = \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$，由假设它平方可积。$X$ 的律是 $t \sim \mathcal{U}[0,1]$ 且
$\mathbf{x} \sim p_t$，并且给定 $X$ 时 $Y$ 的条件均值是边缘速度，由其定义 :eqref:`eq_mdl-marginal-velocity`。引理把 $\mathcal{L}_{\mathrm{CFM}}$ 拆成
$\mathbb{E}\| \mathbf{u}_{\boldsymbol{\theta}}(X) - \mathbf{u}_t(\mathbf{x}) \|^2 = \mathcal{L}_{\mathrm{FM}}$
以及 $C = \mathbb{E}\| Y - \mathbf{u}_t(\mathbf{x}) \|^2$，后者不含 $\boldsymbol{\theta}$。$\blacksquare$

证明只有一行，因为引理做了工作，并且定理除了平方可积的目标之外，对路径没有假设。它只说回归有正确的极小化点。这一极小化点从 $t = 1$ 积到 $t = 0$ 时把 $p_1$ 带到 $p_0$，是它前面的命题所保证的。常数 $C$ 是目标的条件方差。它测量经过一点的逐样本速度有多不一致，因此完美场的 CFM 损失等于 $C$，而不是零。我们把 $C$ 叫做损失的*地板*（floor）。去噪得分匹配（denoising score matching）有同样的结构，以加噪核的得分为逐样本量、以边缘得分为其后验均值。

这一损失里没有求解器，训练期间也不积分任何轨迹。:numref:`sec_mdl-neural-odes` 那个经过十步 Euler 训练的模型，用十步击中它的目标，积分得更细时却错过它们：它拟合的是一份十步程序。这一回归拟合的是一个场，步数事后才选。

### 得分、噪声与速度（Score, Noise, and Velocity）
:label:`sec_mdl-score-velocity-dictionary`

边缘速度命题要求已知速度的团块，而到目前为止我们一个也没点名。第一族是我们已经拥有的。上一节的高斯路径就是这种概率路径，并且在它们上面速度不是新对象。假定一个网络已经被训练来预测噪声，正如扩散模型那样。我们需要第二次训练才能得到速度吗？不需要。得分、噪声、干净点与速度都是同一个后验均值的仿射函数，并且一个学到了噪声的网络已经学到了另外三个。

以数据点为条件，$\mathbf{z} = \mathbf{x}_0$，并取路径

$$
\mathbf{x}_t = \alpha_t\, \mathbf{x}_0 + \sigma_t\, \boldsymbol{\epsilon},
\qquad \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$
:eqlabel:`eq_mdl-gaussian-path`

带有光滑系数 $(\alpha_t, \sigma_t)$，$(\alpha_0, \sigma_0) = (1, 0)$ 且 $(\alpha_1, \sigma_1) = (0, 1)$。绕 $\alpha_t \mathbf{x}_0$ 的团块宽度为 $\sigma_t$：在 $t = 0$ 它是数据点，在 $t = 1$ 是噪声。这就是上一节的加噪核，噪声端放在 $t = 1$。

让我们从最小的情形开始，一维高斯数据 $x_0 \sim \mathcal{N}(0, s_0^2)$，在余弦路径 $\alpha_t = \cos\frac{\pi t}{2}$、$\sigma_t = \sin\frac{\pi t}{2}$ 上。边缘是 $\mathcal{N}(0, s_t^2)$，其中
$s_t^2 = \alpha_t^2 s_0^2 + \sigma_t^2$，得分是 $-x/s_t^2$，速度是 $u_t(x) = (\dot{s}_t/s_t)\, x$：一团高斯云只拉伸或收缩（练习 :exref:`ex_mdl-flow-matching-transport-kinetic-energy`）。取 $s_0 = 2$，在 $t = \tfrac12$ 我们得到 $s_t^2 = 2.5$，并且位于 $x$ 的粒子速度为 $-0.94\, x$。场指向内部，因为加噪收缩这团云，从 $t = 0$ 的宽度 $2$ 到 $t = 1$ 的宽度 $1$。采样器逆着它跑，并把云重新拉回宽度 $2$。取 $s_0 = 1$，每一个 $p_t$ 都是标准高斯，云从不移动：$u \equiv 0$。

**命题（得分–速度恒等式）。** *对高斯路径
:eqref:`eq_mdl-gaussian-path`，在任何 $\alpha_t, \sigma_t > 0$ 的 $t$ 上，以及在 $\{p_t > 0\}$ 上，边缘速度是边缘得分的仿射函数：*

$$
\mathbf{u}_t(\mathbf{x})
= \frac{\dot{\alpha}_t}{\alpha_t}\, \mathbf{x}
- \left( \sigma_t \dot{\sigma}_t - \sigma_t^2\, \frac{\dot{\alpha}_t}{\alpha_t} \right)
\nabla \log p_t(\mathbf{x}).
$$
:eqlabel:`eq_mdl-score-velocity`

速度是位置的倍数加上得分的倍数，并且调度单独固定这两个倍数。数据只通过得分进入。得分前面的括号等于
$\sigma_t^2\, \frac{d}{dt} \log(\sigma_t/\alpha_t)$，只要噪声对信号之比在增长它就是正的，而我们所用的每一条路径都如此。那时恒等式可以对得分求解，每一个场决定另一个。

**证明。** 我们表明两边都对同一个后验均值 $\hat{\mathbf{x}}_0 = \mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ 是仿射的。对路径求导给出条件速度
$\dot{\mathbf{x}}_t = \dot{\alpha}_t \mathbf{x}_0 + \dot{\sigma}_t \boldsymbol{\epsilon}$，
并且 $\boldsymbol{\epsilon} = (\mathbf{x} - \alpha_t \mathbf{x}_0)/\sigma_t$。
如 :eqref:`eq_mdl-marginal-velocity` 那样取后验均值，

$$
\mathbf{u}_t(\mathbf{x})
= \frac{\dot{\sigma}_t}{\sigma_t}\, \mathbf{x}
+ \left( \dot{\alpha}_t - \alpha_t\, \frac{\dot{\sigma}_t}{\sigma_t} \right) \hat{\mathbf{x}}_0.
$$

边缘得分是核的得分的后验均值，即上一节的 Tweedie 公式（Tweedie's formula）。核
$\mathcal{N}(\alpha_t \mathbf{x}_0, \sigma_t^2 \mathbf{I})$ 的得分是
$(\alpha_t \mathbf{x}_0 - \mathbf{x})/\sigma_t^2$，因此

$$
\begin{aligned}
\nabla \log p_t(\mathbf{x})
&= \mathbb{E}\left[ \frac{\alpha_t \mathbf{x}_0 - \mathbf{x}}{\sigma_t^2} \,\middle|\, \mathbf{x}_t = \mathbf{x} \right]
= \frac{\alpha_t \hat{\mathbf{x}}_0 - \mathbf{x}}{\sigma_t^2}, \\
\hat{\mathbf{x}}_0 &= \frac{\mathbf{x} + \sigma_t^2\, \nabla \log p_t(\mathbf{x})}{\alpha_t}.
\end{aligned}
$$

把这个 $\hat{\mathbf{x}}_0$ 代入速度并收集 $\mathbf{x}$ 与 $\nabla \log p_t$ 项，给出 :eqref:`eq_mdl-score-velocity`。$\blacksquare$

两个特例值得写出。在方差保持（variance-preserving）路径上，
$\alpha_t^2 + \sigma_t^2 = 1$，因此
$\sigma_t \dot{\sigma}_t = -\alpha_t \dot{\alpha}_t$，得分的系数塌成 $\dot{\alpha}_t/\alpha_t$：
$\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\big(\mathbf{x} + \nabla \log p_t(\mathbf{x})\big)$。
对上一节的方差保持随机微分方程，
$\alpha_t = \exp\big(-\tfrac12 \int_0^t \beta(s)\, ds\big)$，因此
$\dot{\alpha}_t/\alpha_t = -\tfrac12 \beta(t)$，速度是
$-\tfrac12 \beta(t) \big(\mathbf{x} + \nabla \log p_t(\mathbf{x})\big)$。
这就是概率流速度
$\mathbf{f} - \tfrac12 g^2 \nabla \log p_t$（:numref:`sec_mdl-continuity-equation`），
其中 $\mathbf{f} = -\tfrac12 \beta\, \mathbf{x}$
且 $g^2 = \beta$。在这条路径上，流匹配速度与概率流常微分方程（probability-flow ODE）是同一时钟上的同一个场。高斯例子的余弦路径也是方差保持的，因此我们可以在它上面核对这一形式：$\nabla \log p_t = -x/s_t^2$ 给出
$\frac{\dot\alpha_t}{\alpha_t}(1 - 1/s_t^2)\, x = \alpha_t \dot{\alpha}_t (s_0^2 - 1)\, x / s_t^2$，
即上面找到的拉伸速率 $\dot{s}_t/s_t$。

在本节其余部分所用的直线路径 $\alpha_t = 1 - t$、$\sigma_t = t$ 上，恒等式读作
$\mathbf{u}_t(\mathbf{x}) = -\big(\mathbf{x} + t\, \nabla \log p_t(\mathbf{x})\big)/(1 - t)$。

同一个后验均值支撑实践中网络被训练的那些目标（:numref:`tab_mdl-score-noise-velocity`）。

:高斯路径上的网络目标。每一行给出网络预测的量、它估计的后验均值，以及它从得分的换算。名称 $\mathbf{v}$-预测来自文献；在余弦路径上，它的目标 $\alpha_t\boldsymbol\epsilon - \sigma_t\mathbf{x}_0$ 是速度目标的 $2/\pi$ 倍。
:label:`tab_mdl-score-noise-velocity`

| 网络预测 | 后验均值 | 从得分 $\mathbf{s} = \nabla \log p_t$ |
| :-- | :-- | :-- |
| 得分 $\mathbf{s}_{\boldsymbol{\theta}}$ | $\nabla \log p_t(\mathbf{x})$ | $\mathbf{s}$ |
| 噪声 $\hat{\boldsymbol{\epsilon}}$ | $\mathbb{E}[\boldsymbol{\epsilon} \mid \mathbf{x}_t = \mathbf{x}]$ | $-\sigma_t\, \mathbf{s}$ |
| 干净点 $\hat{\mathbf{x}}_0$ | $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ | $(\mathbf{x} + \sigma_t^2\, \mathbf{s})/\alpha_t$ |
| 速度 $\mathbf{u}_{\boldsymbol{\theta}}$ | $\mathbb{E}[\dot{\mathbf{x}}_t \mid \mathbf{x}_t = \mathbf{x}]$ | 恒等式 :eqref:`eq_mdl-score-velocity` |
| $\mathbf{v}$-预测 $\hat{\mathbf{v}}$ | $\mathbb{E}[\alpha_t \boldsymbol{\epsilon} - \sigma_t \mathbf{x}_0 \mid \mathbf{x}_t = \mathbf{x}]$ | $-\tfrac{\sigma_t}{\alpha_t}\, \mathbf{x} - \sigma_t\, \tfrac{\alpha_t^2 + \sigma_t^2}{\alpha_t}\, \mathbf{s}$ |

每一行都是同一个后验均值的依赖于 $t$ 的仿射函数，因此在任何一行上训练的网络定义了全部。哪一行最容易学是另一个问题，关于路径两端训练目标的方差（练习 :exref:`ex_mdl-flow-matching-transport-target-conditioning`）。因此噪声预测器（noise predictor）也是速度场：本节的采样器在 :numref:`tab_mdl-score-noise-velocity` 的换算之后适用于它。

### 例子：一维中的两个点（Example: Two Points in One Dimension）
:label:`subsec_mdl-fm-two-point`

在路径之间做选择之前，我们把一个情形做到底。对开篇的两点数据集，到目前为止每一个对象都有闭式，并且闭式显示 :numref:`sec_mdl-rectified-flow` 所修补的失败。数据是 $x_0 = \pm a$，各以概率 $\tfrac12$，其中 $a = 2$：本章运行混合的两个模态，去掉了它们的宽度。噪声是 $\epsilon \sim \mathcal{N}(0, 1)$，独立于 $x_0$ 抽取。我们取 $\alpha_t = 1 - t$ 与 $\sigma_t = t$ 的高斯路径，它用一条以恒定速度走过的直线把每一个数据点连到它的噪声点：$x_t = (1 - t)\, x_0 + t\, \epsilon$，速度 $\dot{x}_t = \epsilon - x_0$。

取数据点作为条件变量，$\mathbf{z} = x_0$。给定 $x_0$，位置 $x_t$ 是 $\mathcal{N}((1 - t)\, x_0, t^2)$，对 $t > 0$ 是正密度，因此边缘速度命题适用。消去
$\epsilon = (x - (1 - t)\, x_0)/t$ 把速度表示成当前位置的函数，$u_t(x \mid x_0) = (x - x_0)/t$。在时间上倒着跑，粒子以恰好在 $t = 0$ 到达的速度朝它的数据点走。

要对这一速度平均，我们需要点 $x$ 处 $x_0$ 的后验。在 $x$ 处 $+a$ 对 $-a$ 的后验优势比是两个高斯密度之比。在指数里，$x^2$ 与 $(1 - t)^2 a^2$ 项相消，只留下交叉项，因此优势比是
$\exp\big(2 (1 - t)\, a x / t^2\big)$，后验均值是
$\mathbb{E}[x_0 \mid x_t = x] = a \tanh\big((1 - t)\, a x / t^2\big)$。边缘速度因此是

$$
u_t(x) = \frac{x - a \tanh\!\big(\frac{(1 - t)\, a x}{t^2}\big)}{t}.
$$
:eqlabel:`eq_mdl-two-point-velocity`

在时间上倒着跑，位于 $x$ 的云朝两个目标的平均走，按从 $x$ 看每一个有多可信加权，并以按时到达的速度。在 $(t, x) = (0.5, 0.5)$ 速度是 $-2.86$；在 $(0.7, -1)$ 是 $0.97$。
可以从 :eqref:`eq_mdl-two-point-velocity` 读出三个性质，并且 :numref:`fig_mdl-dyn-two-point-flow` 画出前两个。

* **在 $t = 1$ 场是 $u_1(x) = x$。** 噪声样本不携带关于它目标的信息，因此后验均值是数据均值 $0$。从 $t = 1$ 到 $t = 0$ 的一步 Euler，$x \mapsto x - u_1(x)$，把*每一个*样本送到 $0$。这对独立配对下的任何数据都成立：
  $\mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \boldsymbol{\epsilon} = \mathbf{x}] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0]$，
  因此精确场的一步落在数据均值上。
* **原点先吸引，然后排斥。** 当 $t$ 下降时，采样器逆着 $u_t$ 运动，因此原点处的正斜率把粒子拉向它，负斜率把它们推开。斜率是
  $\partial_x u_t(0) = \big(1 - (1 - t)\, a^2/t^2\big)/t$：在 $t = 0.9$ 为 $+0.56$，在 $t^* = 2\sqrt{2} - 2 \approx 0.83$（$(1 - t)\, a^2 = t^2$ 的根）为零，在 $t = 0.8$ 为 $-0.31$，在 $t = 0.5$ 为 $-14$。
  $0$ 附近的粒子漂向 $0$，直到 $t$ 降到 $t^*$，并且只在更晚才离开去一个模态，因此流很晚才选择模态。远离原点处 $\tanh$ 饱和，并且 $u_t \approx (x \mp a)/t$，即条件速度本身。
* **地板在噪声附近被收集。** 目标 $\epsilon - x_0$ 的均方是 $a^2 + 1 = 5$。其中
  $C = \mathbb{E}_t \mathbb{E}_x \textrm{Var}(x_0 \mid x_t)/t^2 \approx 2.0$
  是地板，并且
  $\textrm{Var}(x_0 \mid x_t = x) = a^2 \operatorname{sech}^2\big((1 - t)\, a x/t^2\big)$，
  剩下的 $3.0$ 是边缘速度的均方。$C$ 几乎全部来自 $t > 0.5$，那里两个团块重叠，位置不告诉它的粒子要去哪一点。在 $t = 0.4$ 以下它告诉，并且那里只收集地板的约千分之一，尽管条件速度 $(x - x_0)/t$ 无界增长（练习 :exref:`ex_mdl-flow-matching-transport-late-decisions`）。

![位于 $\pm 2$ 的两个数据点与独立配对的标准高斯噪声；采样从 $t=1$ 的噪声（右）跑到 $t=0$ 的数据（左）。(a) 精确边缘流的轨迹，画在两个条件团块的一倍标准差带上：直到 $t$ 降到 $t^*=0.83$，每一条轨迹都朝 $0$ 运动，而那些从 $0$ 附近出发的只在 $t\approx 0.6$ 以下才离开去一个模态。(b) 速度 $u_t(x)$ 在 $t=1$ 是 $x$，它在原点的斜率随 $t$ 下降而变负并变陡，并且远离原点时趋向 $(x\mp 2)/t$。](../img/mdl-dyn-two-point-flow.svg)
:label:`fig_mdl-dyn-two-point-flow`

单元格用有限差分在第二个性质的三个时刻取原点处的斜率。然后它把第一个性质付诸检验，并问更多步会做什么。它用 $1$、$2$、$4$ 与 $8$ 个相等 Euler 步把精确场从 $t = 1$ 积到 $t = 0$，从整个噪声律出发，并打印多少质量落在离一个数据点 $0.1$ 以内，以及终点处 $|x|$ 的均值。噪声律是按高斯密度加权的起点细网格，因此输出里没有任何东西是随机的。

```{.python .input #mdl-flow-matching-transport-example-two-points-in-one-dimension}
a = 2.0                                       # data at -a and +a, noise N(0, 1)
def u_two_point(x, t):                        # closed form of the marginal velocity
    return (x - a * np.tanh((1 - t) * a * x / t**2)) / t

ts = np.array([0.9, 0.8, 0.5])
print('slope at the origin at t = 0.9, 0.8, 0.5:',
      ((u_two_point(1e-6, ts) - u_two_point(-1e-6, ts)) / 2e-6).round(2),
      '   t* =', round(2 * np.sqrt(2) - 2, 4))
x1 = np.linspace(-6, 6, 4001)                 # the noise law N(0, 1), as a weighted grid
w = np.exp(-x1**2 / 2) / np.exp(-x1**2 / 2).sum()
for K in (1, 2, 4, 8):                        # K equal Euler steps from t = 1 to t = 0
    x, ts = x1, np.linspace(1, 0, K + 1)
    for t, t_next in zip(ts[:-1], ts[1:]):
        x = x - (t - t_next) * u_two_point(x, t)
    print(f'{K} Euler step(s): mass within 0.1 of +-a {w @ (abs(abs(x) - a) < 0.1):.3f}, '
          f'mean |x| {w @ abs(x):.2f}')
```

斜率是公式的那些。一步 Euler 之后完全没有质量落在数据点附近，并且 $|x|$ 的均值是 $0$：每一个样本坐在数据均值上。因此开篇的愿望在第一次检验就失败了。每一条条件路径都是直的，然而边缘流是弯的，而我们希望走的那一长步把每一个样本塌到均值上。

更多步很快修补损伤。两步把略多于三分之一的质量带到一个数据点，四步几乎全部只差约百分之一，八步实际上全部。这么少就够，因为任何网格的最后一步落在后验均值 $a \tanh(\cdot)$ 上，只要较早的步已经把粒子移得离原点足够远，它就是 $\pm a$（练习 :exref:`ex_mdl-flow-matching-transport-late-decisions`）。但步正是我们出发要节省的。怎样把噪声与数据配对使得流出来是直的、并且一步就够，是 :numref:`sec_mdl-rectified-flow` 的主题。

## 整流流（Rectified Flow）
:label:`sec_mdl-rectified-flow`

### 直线路径及其交叉（Straight Paths and Their Crossings）

两点例子用了直线条件路径。在 $d$ 维，同一构造把数据样本 $\mathbf{x}_0$ 与独立抽取的噪声样本 $\boldsymbol{\epsilon}$ 配对，并用一条以恒定速度走过的直线把它们连起来：

$$
\mathbf{x}_t = (1 - t)\, \mathbf{x}_0 + t\, \boldsymbol{\epsilon},
\qquad
\mathbf{u}_t(\mathbf{x}_t \mid \mathbf{z}) = \dot{\mathbf{x}}_t = \boldsymbol{\epsilon} - \mathbf{x}_0,
\qquad \mathbf{z} = (\mathbf{x}_0, \boldsymbol{\epsilon}).
$$
:eqlabel:`eq_mdl-rf-path`

条件速度不依赖于 $t$，并且 CFM 损失 :eqref:`eq_mdl-cfm-loss` 变成**整流流**目标 :cite:`Liu.Gong.Liu.2022,Lipman.Chen.BenHamu.ea.2022`

$$
\begin{aligned}
\mathcal{L}_{\mathrm{RF}}(\boldsymbol{\theta})
&= \mathbb{E}_{t,\ \mathbf{x}_0 \sim p_0,\ \boldsymbol{\epsilon} \sim p_1} \\
&\quad \left[\, \left\| \mathbf{u}_{\boldsymbol{\theta}}\big( (1 - t) \mathbf{x}_0 + t \boldsymbol{\epsilon},\ t \big)
- (\boldsymbol{\epsilon} - \mathbf{x}_0) \right\|^2 \right].
\end{aligned}
$$
:eqlabel:`eq_mdl-rf-loss`

训练抽取数据与噪声，在它们之间插值，并对差回归。这就是全部算法。它的名字向前看：*rectified* 意思是被拉直，并且一旦配对被修好，流就变成直的。独立对的流，正如我们刚看见的，不是。

有一个技术点必须了结。用高斯噪声，我们可以只以 $\mathbf{x}_0$ 为条件，如两点例子那样，并且边缘速度命题会适用。以对为条件，是让我们以后能改变配对的东西，但给定对时，沿一条线滑动的点没有密度，因此命题不能按所述适用。它的结论仍然成立，通过对光滑测试函数（test function）$\varphi$ 的期望 $\mathbb{E}\,\varphi(\mathbf{x}_t)$ 应用同一计算（练习 :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`）。

流为什么弯曲？在 $(\mathbf{x}, t)$ 交叉的两段给后验均值 :eqref:`eq_mdl-marginal-velocity` 送去两个不同方向（:numref:`fig_mdl-dyn-fm-paths`）。函数在每一点只有一个值，因此场把它们平均。场对 $\mathbf{x}$ 为 Lipschitz 的常微分方程过每一点恰好有一条轨迹（:numref:`sec_mdl-ode-existence-uniqueness`），因此学到的流的两条轨迹永远不能相遇。线段交叉之处，轨迹改为彼此弯开。

![一维中三对数据–噪声由直线段（虚线）相连，其中两对交叉（×）。线段交叉之处，边缘速度平均它们的方向，因此它的流的轨迹（实线），从 $t = 1$ 的噪声跑到 $t = 0$ 的数据，弯曲并且永不相遇。每一条轨迹结束在与它自己线段不同的数据点上，并且轨迹按它们出发的次序到达。](../img/mdl-dyn-fm-paths.svg)
:label:`fig_mdl-dyn-fm-paths`

目标是一个其轨迹是以恒定速度走过的直线的场。这样一个场沿每一条轨迹是常数，因此任何长度的一步 Euler 都精确。独立配对离这一极限很远。损失被正确的场极小化，并且片段已经直得不能再直，因此剩下唯一能改的是哪个噪声点连到哪个数据点。

### 例子：双月（Example: Two Moons）

两个点有公式，并且公式说一步失败。一个训练好的网络在没有公式的数据上需要多少步？我们取双月（two-moons），平面上两个交错的新月，在它们上面训练一个小网络，并计数。要计数我们需要样本的一个分数，我们用律 $P$ 与 $Q$（有限一阶矩）之间的**平方能量距离**（squared energy distance）:cite:`Szekely.Rizzo.2013`

$$
\mathcal{E}^2(P, Q) = 2\, \mathbb{E}\|X - Y\| - \mathbb{E}\|X - X'\| - \mathbb{E}\|Y - Y'\|,
$$

其中 $X, X' \sim P$ 与 $Y, Y' \sim Q$ 独立。它把 $P$ 的一点与 $Q$ 的一点之间的平均距离，与每一个律内部的平均距离比较。Székely 与 Rizzo 把这一表达式本身叫做能量距离（energy distance）；我们叫它平方的，因为它的平方根才是度量。它是平方 MMD（:numref:`sec_mdl-ipm-mmd`），并且只有当 $P = Q$ 时为零。我们用无偏 U-统计量从两个样本估计它，并且下面引用的每一个分数都是这一平方距离。

单元格建造数据，按坐标标准化（standardized）到零均值与单位方差，一个 $2{,}048$ 个点的留出（held-out）样本，以及一个噪声数组 `z_eval`，后面每一次比较都复用它。然后它对留出样本给两个参照打分：数据的一次新鲜抽取，以及数据均值处的点质量，后者是精确场的一步 Euler 所产生的。

```{.python .input #score-matching-diffusion-flow-two-moons}
def two_moons(n, rng, noise=0.07):
    t = rng.uniform(0.0, np.pi, n)
    m = rng.integers(0, 2, n)                      # which moon
    X = np.stack([np.cos(t) * (1 - 2 * m) + m,
                  np.sin(t) * (1 - 2 * m) + 0.5 * m], axis=1)
    return X + noise * rng.standard_normal((n, 2))

rng = np.random.default_rng()
raw = two_moons(8192, rng)
mu, sd = raw.mean(0), raw.std(0)
moons = (raw - mu) / sd                            # standardized training data
held_out = (two_moons(2048, rng) - mu) / sd
z_eval = rng.standard_normal((2048, 2))            # noise for every comparison

def energy_distance(a, b):                         # squared energy distance, U-statistic
    d = lambda u, v: np.linalg.norm(u[:, None, :] - v[None, :, :], axis=-1)
    n, m = len(a), len(b)
    return (2 * d(a, b).mean() - d(a, a).sum() / (n * (n - 1))
            - d(b, b).sum() / (m * (m - 1)))

print(f'fresh data sample vs held-out: {energy_distance(moons[:2048], held_out):+.4f}')
print(f'point mass at the data mean vs held-out: '
      f'{energy_distance(np.zeros((2048, 2)), held_out):.3f}')
```

同一律的两个样本打分在零的千分之几以内，这是这一样本量下度量的分辨率。点质量打分约 $0.9$。

模型是一个小的 tanh 网络，它取 $(\mathbf{x}, t)$ 并返回一个速度；`field` 对它求值。函数 `train_rf` 取一个对的采样器，使得我们以后能改变配对。它返回网络，连同对最后 $500$ 个批量平均的损失，因为单个批量会散布，并且对两个坐标平均，因此打印值是 $\mathcal{L}_{\mathrm{RF}}/2$。

```{.python .input #score-matching-diffusion-flow-cfm-train}
#@tab mxnet
def make_net():                         # init.Xavier() is Glorot uniform; biases 0
    net = gluon.nn.HybridSequential()
    net.add(gluon.nn.Dense(256, activation='tanh'),
            gluon.nn.Dense(256, activation='tanh'), gluon.nn.Dense(2))
    net.initialize(init.Xavier())
    net.hybridize()
    return net

def field(net, x, t):                   # the time enters centered, as 2t - 1
    return net(mnp.concatenate([x, 2 * t - 1], axis=1))

def train_rf(sample_pairs, steps=10000, batch=2048, tail=500):
    """Regress v(x_t, t) on eps - x0 (papers: -(x1 - x0) at time 1 - t).
    Return the net and the mean tail loss."""
    net = make_net()
    lr = lr_scheduler.CosineScheduler(steps, base_lr=3e-3)   # 3e-3 -> 0
    trainer = gluon.Trainer(net.collect_params(), 'adam',
                            {'learning_rate': 3e-3, 'lr_scheduler': lr})
    tail_sum = 0
    for step in range(steps):
        x0, eps = sample_pairs(batch)              # data, noise
        t = mnp.random.uniform(0, 1, (batch, 1))
        xt = (1 - t) * x0 + t * eps                # a point on each segment
        with autograd.record():
            loss = ((field(net, xt, t) - (eps - x0))**2).mean()
        loss.backward()
        trainer.step(1)
        if step >= steps - tail:
            tail_sum = tail_sum + loss             # stays on the device
    return net, float(tail_sum) / tail
```

```{.python .input #score-matching-diffusion-flow-cfm-train}
#@tab pytorch
def make_net():                         # 3 -> 256 -> 256 -> 2, Glorot weights, zero biases
    net = nn.Sequential(nn.Linear(3, 256), nn.Tanh(), nn.Linear(256, 256), nn.Tanh(),
                        nn.Linear(256, 2))
    for layer in net[::2]:
        nn.init.xavier_uniform_(layer.weight)
        nn.init.zeros_(layer.bias)
    return net

def field(net, x, t):                   # the time enters centered, as 2t - 1
    return net(torch.cat([x, 2 * t - 1], 1))

def train_rf(sample_pairs, steps=10000, batch=2048, tail=500):
    """Regress v(x_t, t) on eps - x0 (papers: -(x1 - x0) at time 1 - t).
    Return the net and the mean tail loss."""
    net = make_net()
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)   # 3e-3 -> 0
    tail_sum = torch.zeros(())
    for step in range(steps):
        x0, eps = sample_pairs(batch)              # data, noise
        t = torch.rand(batch, 1)
        xt = (1 - t) * x0 + t * eps                # a point on each segment
        loss = ((field(net, xt, t) - (eps - x0))**2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        if step >= steps - tail:
            tail_sum += loss.detach()              # stays on the device
    return net, (tail_sum / tail).item()
```

```{.python .input #score-matching-diffusion-flow-cfm-train}
#@tab tensorflow
def make_net():                         # Dense: Glorot-uniform weights, zero biases
    net = tf.keras.Sequential([tf.keras.layers.Dense(256, 'tanh'),
                               tf.keras.layers.Dense(256, 'tanh'),
                               tf.keras.layers.Dense(2)])
    net.build((None, 3))
    return net

def field(net, x, t):                   # the time enters centered, as 2t - 1
    return net(tf.concat([x, 2 * t - 1], 1))

def train_rf(sample_pairs, steps=10000, batch=2048, tail=500):
    """Regress v(x_t, t) on eps - x0 (papers: -(x1 - x0) at time 1 - t).
    Return the net and the mean tail loss."""
    net = make_net()
    lr = tf.keras.optimizers.schedules.CosineDecay(3e-3, steps)   # 3e-3 -> 0
    opt = tf.keras.optimizers.Adam(lr)

    @tf.function
    def train_step():
        x0, eps = sample_pairs(batch)              # data, noise
        t = tf.random.uniform((batch, 1))
        xt = (1 - t) * x0 + t * eps                # a point on each segment
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean((field(net, xt, t) - (eps - x0))**2)
        grads = tape.gradient(loss, net.trainable_variables)
        opt.apply_gradients(zip(grads, net.trainable_variables))
        return loss

    tail_sum = tf.zeros(())
    for step in range(steps):
        loss = train_step()
        if step >= steps - tail:
            tail_sum += loss                       # stays on the device
    return net, float(tail_sum) / tail
```

```{.python .input #score-matching-diffusion-flow-cfm-train}
#@tab jax
def make_params(key, sizes=(3, 256, 256, 2)):  # Glorot-uniform weights, zero biases
    glorot = jax.nn.initializers.glorot_uniform()
    keys = jax.random.split(key, len(sizes) - 1)
    return [(glorot(k, (i, o)), jnp.zeros(o))
            for k, i, o in zip(keys, sizes[:-1], sizes[1:])]

def mlp(params, x):
    for W, b in params[:-1]:
        x = jnp.tanh(x @ W + b)
    W, b = params[-1]
    return x @ W + b

def field(params, x, t):                # the time enters centered, as 2t - 1
    return mlp(params, jnp.concatenate([x, 2 * t - 1], 1))

def train_rf(sample_pairs, steps=10000, batch=2048, tail=500):
    """Regress v(x_t, t) on eps - x0 (papers: -(x1 - x0) at time 1 - t).
    Return the parameters and the mean tail loss; sample_pairs(key, n) draws
    n (data, noise) pairs."""
    opt = optax.adam(optax.cosine_decay_schedule(3e-3, steps))   # 3e-3 -> 0
    def loss_fn(params, key):
        k_pairs, k_t = jax.random.split(key)
        x0, eps = sample_pairs(k_pairs, batch)     # data, noise
        t = jax.random.uniform(k_t, (batch, 1))
        xt = (1 - t) * x0 + t * eps                # a point on each segment
        return ((field(params, xt, t) - (eps - x0))**2).mean()
    def step(carry, key):
        params, state = carry
        loss, grads = jax.value_and_grad(loss_fn)(params, key)
        updates, state = opt.update(grads, state)
        return (optax.apply_updates(params, updates), state), loss
    k_init, k_steps = jax.random.split(jax.random.key(int(rng.integers(2**31))))
    params = make_params(k_init)
    (params, _), losses = jax.lax.scan(step, (params, opt.init(params)),
                                       jax.random.split(k_steps, steps))
    return params, float(losses[-tail:].mean())
```

第一次运行独立配对噪声与数据。由 CFM 定理，它的损失不能到达零，并且它停在哪里测量线段交叉有多少。地板 $C$ 是给定 $\mathbf{x}_t$ 时 $\boldsymbol{\epsilon} - \mathbf{x}_0$ 的条件方差，对 $t$ 平均。我们能在训练之前知道它吗？对有限数据集我们能，不需要任何网络。给定 $\mathbf{x}_t$，$\mathbf{x}_0$ 的后验在每一个训练点 $\mathbf{x}_0'$ 上放一个与
$\exp\big(-\|\mathbf{x}_t - (1 - t)\, \mathbf{x}_0'\|^2 / 2t^2\big)$ 成比例的权重。目标是 $\boldsymbol{\epsilon} - \mathbf{x}_0 = (\mathbf{x}_t - \mathbf{x}_0)/t$，因此它的条件方差是 $\mathbf{x}_0$ 的后验方差除以 $t^2$。函数 `pairing_floor` 对 $(t, \mathbf{x}_0, \boldsymbol{\epsilon})$ 的 $4{,}000$ 次抽取平均这一量并把它减半，因为 `train_rf` 按坐标报告它的损失。

```{.python .input #mdl-flow-matching-transport-example-two-moons-2}
def pairing_floor(data, rng, m=4000, chunk=500):
    """Floor C of independent pairing, per coordinate: E Var(eps - x0 | x_t) / 2."""
    t = rng.uniform(0, 1, (m, 1))
    xt = (1 - t) * data[rng.integers(0, len(data), m)] + t * rng.standard_normal((m, 2))
    var = []
    for i in range(0, m, chunk):              # posterior of x0 over all training points
        ti, xi = t[i:i + chunk], xt[i:i + chunk]
        d2 = ((xi**2).sum(1, keepdims=True) - 2 * (1 - ti) * xi @ data.T
              + (1 - ti)**2 * (data**2).sum(1))           # |x_t - (1 - t) x0'|^2
        logw = -d2 / (2 * ti**2)
        r = np.exp(logw - logw.max(1, keepdims=True))
        r /= r.sum(1, keepdims=True)
        v = r @ (data**2).sum(1) - ((r @ data)**2).sum(1)  # Var(x0 | x_t), summed
        var.append(v / ti[:, 0]**2)           # eps - x0 = (x_t - x0) / t
    return np.concatenate(var).mean() / 2

print(f'floor of the independent pairing, per coordinate: {pairing_floor(moons, rng):.2f}')
```

地板约是每坐标 $1.37$，并且估计从一次抽取到下一次在第二位小数上移动。完美网络会停在那里。我们的有两个各 $256$ 个单元的隐藏层，以及 $10{,}000$ 步、每步 $2{,}048$ 对，用来靠近。

```{.python .input #mdl-flow-matching-transport-example-two-moons-1}
#@tab mxnet
data = mnp.array(moons)
def independent_pairs(n):                       # random data rows, fresh noise
    return data[mnp.random.randint(0, len(data), (n,))], mnp.random.normal(0, 1, (n, 2))

net, plateau = train_rf(independent_pairs)
print(f'CFM loss, mean of the last 500 batches: {plateau:.2f}')
```

```{.python .input #mdl-flow-matching-transport-example-two-moons-1}
#@tab pytorch
data = torch.tensor(moons, dtype=torch.float32)
def independent_pairs(n):                       # random data rows, fresh noise
    return data[torch.randint(0, len(data), (n,))], torch.randn(n, 2)

net, plateau = train_rf(independent_pairs)
print(f'CFM loss, mean of the last 500 batches: {plateau:.2f}')
```

```{.python .input #mdl-flow-matching-transport-example-two-moons-1}
#@tab tensorflow
data = tf.constant(moons, tf.float32)
def independent_pairs(n):                       # random data rows, fresh noise
    return (tf.gather(data, tf.random.uniform((n,), 0, len(moons), tf.int32)),
            tf.random.normal((n, 2)))

net, plateau = train_rf(independent_pairs)
print(f'CFM loss, mean of the last 500 batches: {plateau:.2f}')
```

```{.python .input #mdl-flow-matching-transport-example-two-moons-1}
#@tab jax
data = jnp.asarray(moons, dtype=jnp.float32)
def independent_pairs(key, n):                  # random data rows, fresh noise
    k_rows, k_noise = jax.random.split(key)
    return (data[jax.random.randint(k_rows, (n,), 0, len(data))],
            jax.random.normal(k_noise, (n, 2)))

net, plateau = train_rf(independent_pairs)
print(f'CFM loss, mean of the last 500 batches: {plateau:.2f}')
```

损失停在每坐标约 $1.4$，离地板只有百分之几。因此 $1.4$ 的损失并不意味着拟合差。它几乎全部是交叉线段的不一致，没有网络能去掉。由 CFM 定理，只有超过地板的超额才是场的误差。

不过那百分之几并不像看上去那么小。目标每坐标均方为 $2$，噪声与标准化数据各贡献 $1$，并且其中 $1.37$ 是地板。因此场本身的均方只有约 $0.6$，而它的误差是那一部分的百分之几。我们会在样本里再次遇见这一误差。

采样用 Euler 法把 $\dot{\mathbf{x}} = \mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ 从 $t = 1$ 积到 $0$（:numref:`sec_mdl-euler-runge-kutta`）：$K$ 步，每步长度 $1/K$，每一步在 $t = 1, 1 - 1/K, \ldots, 1/K$ 减去 $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)/K$。函数 `euler_path` 返回整条轨迹，形状为 `(steps + 1, n, 2)`；它的最后一行是样本。

```{.python .input #score-matching-diffusion-flow-cfm-sample}
#@tab mxnet
def euler_path(net, z, steps):
    q = mnp.array(z, dtype='float32')
    path = [q]
    for k in range(steps):                     # t = 1, 1 - 1/steps, ..., 1/steps
        t = mnp.full((len(z), 1), 1 - k / steps)
        q = q - field(net, q, t) / steps
        path.append(q)
    return mnp.stack(path).asnumpy()
```

```{.python .input #score-matching-diffusion-flow-cfm-sample}
#@tab pytorch
@torch.inference_mode()
def euler_path(net, z, steps):
    q = torch.tensor(z, dtype=torch.float32)
    path = [q]
    for k in range(steps):                     # t = 1, 1 - 1/steps, ..., 1/steps
        t = torch.full((len(z), 1), 1 - k / steps)
        q = q - field(net, q, t) / steps
        path.append(q)
    return torch.stack(path).numpy()
```

```{.python .input #score-matching-diffusion-flow-cfm-sample}
#@tab tensorflow
def euler_path(net, z, steps):
    q = tf.constant(z, tf.float32)
    path = [q]
    for k in range(steps):                     # t = 1, 1 - 1/steps, ..., 1/steps
        t = tf.fill((len(z), 1), 1 - k / steps)
        q = q - field(net, q, t) / steps
        path.append(q)
    return tf.stack(path).numpy()
```

```{.python .input #score-matching-diffusion-flow-cfm-sample}
#@tab jax
def euler_path(params, z, steps):
    def step(q, t):
        q = q - field(params, q, jnp.full((len(z), 1), t)) / steps
        return q, q
    q1 = jnp.asarray(z, dtype=jnp.float32)                # noise at t = 1
    _, path = jax.lax.scan(step, q1, 1 - jnp.arange(steps) / steps)
    return np.concatenate([np.asarray(q1)[None], np.asarray(path)])
```

精确场的一步会给出打了 $0.9$ 分的点质量。对训练好的场，单元格用 $K = 1, 2, 4, \ldots, 64$ 步积分噪声数组 `z_eval`，并在对数–对数轴上画出到留出数据的平方能量距离。估计是无偏的，因此在度量的分辨率上它可以变成负的；图把它截在 $10^{-3}$。

```{.python .input #score-matching-diffusion-flow-steps-quality}
steps_list = [1, 2, 4, 8, 16, 32, 64]
eds = [energy_distance(euler_path(net, z_eval, K)[-1], held_out) for K in steps_list]
print('  '.join(f'{K}: {e:.3f}' for K, e in zip(steps_list, eds)))
d2l.plot(steps_list, np.maximum(eds, 1e-3), 'Euler steps',
         'squared energy distance', xscale='log', yscale='log')
```

一步打分 $0.7$ 到 $0.75$，与均值处点质量（$0.9$）同一量级：网络已经不完美地学到精确场在 $t = 1$ 所做的塌缩。两步打分 $0.16$ 到 $0.19$，四步 $0.03$ 到 $0.04$，八步约 $0.01$ 或更少，并且从十六步起分数保持在零的千分之几以内。下降是 Euler 的离散化误差（discretization error）。剩下的是训练好的场的误差，并且它小到度量用 $2{,}048$ 个点所能分辨的程度。更多步有帮助，正如对一个不经求解器拟合的场应当如此；:numref:`sec_mdl-neural-odes` 里经过十步 Euler 训练的场，在步被细化时变差了。

一个分数是一个数，值得看它概括了什么。下一个单元格画出 $1$、$2$、$8$ 与 $32$ 步的样本，旁边是留出数据。

```{.python .input #score-matching-diffusion-flow-cfm-panels}
panels = [(f'{K} Euler step(s)', euler_path(net, z_eval, K)[-1]) for K in (1, 2, 8, 32)]
fig, axes = d2l.plt.subplots(1, 5, figsize=(12, 2.6), sharex=True, sharey=True)
for ax, (title, s) in zip(axes, panels + [('held-out data', held_out)]):
    d2l.plot(s[:, 0], s[:, 1], title, fmts=('.',),
             xlim=(-2.5, 2.5), ylim=(-2.5, 2.5), axes=ax)
```

一步给出均值周围的一团，两步给出一条倾斜的带。八步把云铺成两个新月，许多点仍散落在它们之间。三十二步清掉其中大部分，并画出两个分开的月，像最后一格的数据。不过把它们放在数据旁边，它们略厚，并且间隙里还留着几个点。更多步不去掉它们，因此这些缺陷属于场而不属于求解器：它们就是损失与其地板之间那百分之几看起来的样子。

分数几乎不登记这些缺陷。它比较点之间的平均距离，因此它报告质量在哪里，远早于报告边缘有多锐，并且在度量分辨率上的分数并不认证样本像数据那样锐。更多步确实去掉的是求解器的误差，并且按分数，那要每个样本十六到三十二次网络调用。这是独立配对建进流里的曲率的代价。

### Reflow
:label:`subsec_mdl-reflow`

独立配对是使流弯曲的东西，而训练好的模型提供一个更好的。从新鲜噪声跑它的常微分方程，并把每一个噪声点 $\boldsymbol{\epsilon}$ 与它到达的终点 $\hat{\mathbf{x}}_0(\boldsymbol{\epsilon})$ 配对。一条流的轨迹永不相交，因此这些对比独立对交叉得少得多。在新对上重新训练同一架构叫做 **Reflow** :cite:`Liu.Gong.Liu.2022`。

重新配对有害吗？它可能毁掉端点律，或把比以前更远的点配对。它两样都不做。一个配对把它的点移动多远，由它的*传输代价*（transport cost）$\mathbb{E}\, c(\mathbf{x}_1 - \mathbf{x}_0)$ 测量，即对位移的一个凸函数 $c$ 在对上的均值，例如位移长度的平方。在陈述里大写字母表示随机路径：$\mathbf{X}_t$ 是一对的直线段，$\mathbf{Z}_t$ 是从同一噪声点出发的流的轨迹。

**命题（Reflow 保持边缘并降低传输代价）。** *设数据点与噪声点的对 $(\mathbf{X}_0, \mathbf{X}_1)$ 有有限二阶矩，设 $\mathbf{X}_t = (1 - t) \mathbf{X}_0 + t \mathbf{X}_1$，设 $\mathbf{u}_t$ 是这一直线路径的边缘速度，并且设 $\mathbf{Z}_t$ 从噪声端 $\mathbf{Z}_1 = \mathbf{X}_1$ 在时间上倒着求解 $\dot{\mathbf{Z}}_t = \mathbf{u}_t(\mathbf{Z}_t)$。假定对每一个 $t > 0$，$\mathbf{X}_t$ 有正密度，并且 $\mathbf{u}_t$ 连续可微，且对 $\mathbf{x}$ 以不依赖于 $t$ 的常数为 Lipschitz，使得这一流存在。则
(i) 对每一个 $t$，$\mathbf{Z}_t$ 有 $\mathbf{X}_t$ 的律，特别地 $\mathbf{Z}_0 \sim p_0$；
(ii) 对每一个凸函数 $c$，*

$$
\mathbb{E}\, c(\mathbf{Z}_1 - \mathbf{Z}_0) \;\le\; \mathbb{E}\, c(\mathbf{X}_1 - \mathbf{X}_0).
$$
:eqlabel:`eq_mdl-reflow-cost`

**证明。** (i) $\mathbf{X}_t$ 的律以 $\mathbf{u}_t$ 满足连续性方程，由边缘速度命题，取 $\mathbf{z} = (\mathbf{X}_0, \mathbf{X}_1)$，用覆盖点质量的弱形式（练习 :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`）。$\mathbf{Z}_t$ 的律也满足它，因为 $\mathbf{Z}_t$ 随场 $\mathbf{u}_t$ 运动。二者在 $t = 1$ 都等于 $p_1$，并且具有这样一个场的连续性方程的两个解若在一个时刻一致，则在每一时刻一致。这一唯一性是我们没有完整证明的一步：:numref:`sec_mdl-probability-flow-ode` 对光滑正密度给出了论证，那里沿每一条轨迹两个对数密度都以速率 $-\nabla \cdot \mathbf{u}_t$ 改变，并且我们在这里使用它，而不在弱形式里重做。(ii) 把位移写成时间积分，并两次应用 Jensen 不等式：

$$
\begin{aligned}
\mathbb{E}\, c(\mathbf{Z}_1 - \mathbf{Z}_0)
&= \mathbb{E}\, c\Big(\int_0^1 \mathbf{u}_t(\mathbf{Z}_t)\, dt\Big)
\le \int_0^1 \mathbb{E}\, c\big(\mathbf{u}_t(\mathbf{Z}_t)\big)\, dt \\
&= \int_0^1 \mathbb{E}\, c\big(\mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t]\big)\, dt
\le \mathbb{E}\, c(\mathbf{X}_1 - \mathbf{X}_0).
\end{aligned}
$$

第一个不等式是对时间平均的 Jensen 不等式。等式用 (i) 把 $\mathbf{Z}_t$ 换成 $\mathbf{X}_t$，然后用边缘速度的定义。最后一个不等式是条件 Jensen 不等式。$\blacksquare$

取 $c = \|\cdot\|^2$，最后一步恰好丢掉条件方差，因此代价至少下降旧配对的地板：
$\mathbb{E}\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2 \le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 - C$。
地板 $C$，训练中的麻烦，是一轮 Reflow 保证的节省。没有线段交叉之处，地板为零，重新配对没有可增益的。

假设比我们的例子所允许的更强。对两个点，以及对与高斯噪声独立配对的任何有限训练集，边缘场对每一个 $\delta > 0$ 在 $[\delta, 1]$ 上是 Lipschitz 的，但不到 $t = 0$：两点场在 $t = 0.5$ 的斜率 $-14$ 随 $t \to 0$ 无界增长。那时证明只覆盖流直到时刻 $\delta$：它给出 $t \ge \delta$ 的 (i)，以及形式为
$\mathbb{E}\, c\big((\mathbf{Z}_1 - \mathbf{Z}_\delta)/(1 - \delta)\big) \le \mathbb{E}\, c(\mathbf{X}_1 - \mathbf{X}_0)$
的 (ii)。极限 $\delta \to 0$ 我们不证明，并且在这个意义上后面的例子超出了命题。

对两个点，结论可以直接核对。一维中的流保持次序，因此一轮把每一个噪声点 $\epsilon$ 与 $a \operatorname{sign}(\epsilon)$ 配对（练习 :exref:`ex_mdl-flow-matching-transport-reflow-two-points`）。这一配对代价为 $a^2 - 2a\sqrt{2/\pi} + 1 = 1.81$，对照独立配对的 $a^2 + 1 = 5$，并且它的线段永不相交，因此第二轮有 $C = 0$，并且它的场被一步 Euler 精确积分。

对双月，单元格抽取 $8{,}192$ 个新鲜噪声点，把训练好的模型积分 $32$ 步以得到它们的终点，并用 `train_rf` 在这些固定对上训练一个新网络。

```{.python .input #mdl-score-matching-diffusion-flow-one-reflow-round-measured}
#@tab mxnet
eps_pairs = rng.standard_normal((8192, 2))            # noise endpoints, kept
x0_pairs = euler_path(net, eps_pairs, 32)[-1]         # the model's own endpoints
X0, Eps = mnp.array(x0_pairs), mnp.array(eps_pairs)
def model_pairs(n):                                   # the same pairs, never re-paired
    i = mnp.random.randint(0, len(x0_pairs), (n,))
    return X0[i], Eps[i]

net2, plateau2 = train_rf(model_pairs)
print(f'reflow loss, mean of the last 500 batches: {plateau2:.4f}')
```

```{.python .input #mdl-score-matching-diffusion-flow-one-reflow-round-measured}
#@tab pytorch
eps_pairs = rng.standard_normal((8192, 2))            # noise endpoints, kept
x0_pairs = euler_path(net, eps_pairs, 32)[-1]         # the model's own endpoints
X0, Eps = (torch.tensor(p, dtype=torch.float32) for p in (x0_pairs, eps_pairs))
def model_pairs(n):                                   # the same pairs, never re-paired
    i = torch.randint(0, len(X0), (n,))
    return X0[i], Eps[i]

net2, plateau2 = train_rf(model_pairs)
print(f'reflow loss, mean of the last 500 batches: {plateau2:.4f}')
```

```{.python .input #mdl-score-matching-diffusion-flow-one-reflow-round-measured}
#@tab tensorflow
eps_pairs = rng.standard_normal((8192, 2))            # noise endpoints, kept
x0_pairs = euler_path(net, eps_pairs, 32)[-1]         # the model's own endpoints
X0, Eps = (tf.constant(p, tf.float32) for p in (x0_pairs, eps_pairs))
def model_pairs(n):                                   # the same pairs, never re-paired
    i = tf.random.uniform((n,), 0, len(x0_pairs), tf.int32)
    return tf.gather(X0, i), tf.gather(Eps, i)

net2, plateau2 = train_rf(model_pairs)
print(f'reflow loss, mean of the last 500 batches: {plateau2:.4f}')
```

```{.python .input #mdl-score-matching-diffusion-flow-one-reflow-round-measured}
#@tab jax
eps_pairs = rng.standard_normal((8192, 2))            # noise endpoints, kept
x0_pairs = euler_path(net, eps_pairs, 32)[-1]         # the model's own endpoints
X0, Eps = jnp.asarray(x0_pairs, jnp.float32), jnp.asarray(eps_pairs, jnp.float32)
def model_pairs(key, n):                              # the same pairs, never re-paired
    i = jax.random.randint(key, (n,), 0, len(X0))
    return X0[i], Eps[i]

net2, plateau2 = train_rf(model_pairs)
print(f'reflow loss, mean of the last 500 batches: {plateau2:.4f}')
```

Reflow 损失停在千分之一以下，而第一次损失停在 $1.4$，因此新线段几乎从不交叉。没有交叉的场沿它的轨迹几乎是常数，那时几步 Euler 应当够用。下一个单元格从同一噪声数组，用 $1$、$2$ 与 $32$ 步从两个模型采样。

它还打印旧对与新对的均方长度，即命题所定界的代价。旧对代价为 $4$：噪声与标准化数据在两个坐标的每一个上都有单位方差，并且对独立抽取方差相加。独立配对的地板，对两个坐标求和，是上面打印值的两倍，约 $2.75$。因此对精确边缘流，命题承诺代价至多约 $1.25$ 的新对。

```{.python .input #mdl-flow-matching-transport-reflow-1}
for K in (1, 2, 32):
    e1 = energy_distance(euler_path(net, z_eval, K)[-1], held_out)
    e2 = energy_distance(euler_path(net2, z_eval, K)[-1], held_out)
    print(f'{K:2d} Euler step(s): squared energy distance  original {e1:.3f}'
          f'  reflowed {e2:.3f}')
x0_indep = moons[rng.integers(0, len(moons), len(eps_pairs))]
print(f'mean squared pair length: independent {np.mean(np.sum((eps_pairs - x0_indep)**2, 1)):.2f}'
      f', reflowed {np.mean(np.sum((eps_pairs - x0_pairs)**2, 1)):.2f}')
```

Reflow 后模型的一步 Euler，打分与原来的三十二步相同：至多千分之一或二，即度量的分辨率，而原来的单步打分约 $0.7$。它不可能做得更好。Reflow 后的网络被训练来再现原来的 $32$ 步终点，因此它继承第一个模型的误差，连同它的样本。

对的均方长度从 $4$ 降到约 $0.3$，远低于界所保证的 $1.25$。松弛在证明的第一步：对时间平均的 Jensen 不等式，在第一条流的弯曲轨迹上远非紧的。

直度也可以测量，用每一条 $32$ 步轨迹离连接它两端的弦的平均距离。

```{.python .input #mdl-flow-matching-transport-reflow-2}
def chord_gap(P):                                     # P: (steps + 1, n, 2) trajectory
    chord = P[0] + (P[-1] - P[0]) * np.linspace(0, 1, len(P))[:, None, None]
    return np.linalg.norm(P - chord, axis=-1).mean()

print(f'mean distance from the chord: original {chord_gap(euler_path(net, z_eval, 32)):.3f}'
      f', reflowed {chord_gap(euler_path(net2, z_eval, 32)):.3f}')
```

原来的轨迹离它们的弦游荡约四分之一单位。它们朝均值出发，一步 Euler 把它们留在那里，并且只在更晚才转向月。Reflow 后的轨迹停在离它们的弦半个百分之一以内，约近五十倍，这就是为什么一步就够。Reflow 拉直一条流，但它不使它最优。在多于一维时，一条流可以是直的、无交叉的，却仍把质量移得比它必须的更远。

## 最优传输与直度（Optimal Transport and Straightness）
:label:`sec_mdl-ot-connection`

### 耦合与 Wasserstein 距离（Couplings and the Wasserstein Distance）

Reflow 降低了传输代价。它能降到多低，并且最便宜配对的流是直的吗？我们重述 :numref:`sec_mdl-optimal-transport` 的词汇。$p_0$ 与 $p_1$ 的一个**耦合**（coupling）$\pi$ 是具有这些边缘的对的联合律，一份说明多少质量从每一个源点走到每一个目标点的计划。**2-Wasserstein 距离**（2-Wasserstein distance）是平方距离下最便宜计划的代价，

$$
W_2^2(p_0, p_1) = \min_{\pi \in \Pi(p_0, p_1)}\ \mathbb{E}_{(\mathbf{x}_0, \mathbf{x}_1) \sim \pi}
\left[\, \| \mathbf{x}_1 - \mathbf{x}_0 \|^2 \right],
$$
:eqlabel:`eq_mdl-w2`

其中 $\Pi(p_0, p_1)$ 是耦合的集合。因此 $W_2^2$ 是把一个律变成另一个的最小均方位移。

最便宜的计划看起来怎样？当两个律之一有密度并且二者都有有限二阶矩时，它是唯一的并且不分裂质量：它是从有密度的那个律出发的映射。对我们那个律是噪声 $p_1$，并且从噪声到数据的映射是一个凸函数的梯度，即 *Brenier 映射*（Brenier map）。这是 Brenier 定理 :cite:`Brenier.1991`，我们引用而不证明。数据不需要密度：两个点没有，有限训练集例如我们的 $8{,}192$ 个月也没有。在一条线上定理容易想象。一元凸函数的导数从不下降，因此最优映射保持点的次序。

最小的情形是一维高斯，数据 $\mathcal{N}(m, s^2)$，$s > 0$，噪声 $\mathcal{N}(0, 1)$。排序配对把每一个分位数送到同一分位数，$x_0 = m + s\epsilon$，代价为 $\mathbb{E}(m + s\epsilon - \epsilon)^2 = m^2 + (s - 1)^2$。独立配对代价为 $\mathbb{E}(\epsilon - x_0)^2 = m^2 + 1 + s^2$。在一维，排序配对对每一个凸代价都是最优的：若两对交叉，交换它们的目标不增加代价（:numref:`sec_mdl-test-functions-transport` 的练习 :exref:`ex_mdl-divergences-distances-eqref-eq-mdl-w1`d）。因此

$$
W_2^2\big(\mathcal{N}(0, 1), \mathcal{N}(m, s^2)\big) = m^2 + (s - 1)^2 .
$$
:eqlabel:`eq_mdl-w2-gaussian-1d`

这一距离把移动均值的代价与拉伸宽度的代价分开。在 $\mathcal{N}(0, 4)$ 与 $\mathcal{N}(0, 1)$ 之间它是 $1$，对照独立对的 $5$（:numref:`fig_mdl-dyn-couplings-energy` 的面板 (a) 与 (b)）：独立配对把其代价的五分之四花在把质量移过其他质量。

这解释了 :numref:`fig_mdl-dyn-fm-paths` 的轨迹结束在哪里。在一维，流的轨迹不能交叉，因此流保持次序，并且保持次序的配对就是最优的。因此在一条线上，一轮 Reflow 到达最优传输（练习 :exref:`ex_mdl-flow-matching-transport-reflow-two-points`）。

在二维，没有交叉还不够。把一团标准高斯云绕原点在单位时间内转四分之一圈，场把点 $(\xi_1, \xi_2)$ 赋予速度
$\tfrac{\pi}{2}\, (-\xi_2, \xi_1)$。没有两条轨迹交叉，并且云结束在它出发之处，因此
$W_2^2(p_0, p_1) = 0$。然而每一个粒子都在运动，速度为
$\tfrac{\pi}{2}\|\mathbf{x}\|$。它是一座旋转木马：人人都在走，而人群作为整体哪里也不去（:numref:`fig_mdl-dyn-couplings-energy` 的面板 (c)）。

把弧拉直治不好这一点。把每一个 $\mathbf{x}_0$ 与它的四分之一转 $\mathbf{R}\mathbf{x}_0$ 配对，并用一段把二者连起来。线段 $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}_0$ 永不相交，因为那个矩阵对每一个 $t$ 可逆，并且每一段以恒定速度走过。因此 $C = 0$，Reflow 让配对不变，然而它代价为 $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$，对照 $W_2^2 = 0$。在一条线上，交叉是浪费运动的唯一方式。在平面上，一个配对可以是直的、无交叉的，却仍然是错的。Brenier 定理说出这一个缺什么。最优映射是一个凸函数的梯度，而四分之一转不是任何东西的梯度：梯度的导数是对称矩阵，而 $\mathbf{R}$ 不对称。

![移动高斯的三种方式。(a) $t=0$ 的数据 $\mathcal{N}(0,4)$ 与 $t=1$ 的噪声 $\mathcal{N}(0,1)$ 的独立配对，画了十个等间隔分位数水平（$0.05, 0.15, \ldots, 0.95$）：线段交叉，均方位移是 $5$。(b) 排序配对 $x_0=2\epsilon$ 永不交叉，代价为 $1$，即平方 Wasserstein 距离。(c) 平面上的一团标准高斯云，转了四分之一。旋转的弧（虚线）动能为 $\pi^2/2$。把每一点与它的四分之一转配对的弦（箭头）是直的、永不相交并且代价为 $4$。云结束在它出发之处，因此 $W_2^2=0$：在二维，直的、无交叉的配对不必是最优的。](../img/mdl-dyn-couplings-energy.svg)
:label:`fig_mdl-dyn-couplings-energy`

一个配对只记录每一个粒子结束在哪里。中间的运动应当怎样计费？考虑一个粒子在单位时间内沿某条路径 $\mathbf{x}_t$ 从 $\mathbf{x}_1$ 走到 $\mathbf{x}_0$。由对时间平均的 Jensen 不等式，

$$
\int_0^1 \|\dot{\mathbf{x}}_t\|^2\, dt
\;\ge\; \Big\| \int_0^1 \dot{\mathbf{x}}_t\, dt \Big\|^2
= \|\mathbf{x}_1 - \mathbf{x}_0\|^2,
$$

等号仅当速度为常数。平方速度的积分在以恒定速度走的直线上最小，并且它为每一次绕路与每一次改变步调计费。它对粒子的均值是一条流的**动能**（kinetic energy），
$\int_0^1 \mathbb{E}\|\mathbf{u}_t(\mathbf{x}_t)\|^2\, dt$。旋转木马的动能为 $(\pi/2)^2\, \mathbb{E}\|\mathbf{x}\|^2 = \pi^2/2 \approx 4.9$，
全部浪费。

动能也给具有相同端点的流排序。取数据 $\mathcal{N}(0, 4)$ 与噪声 $\mathcal{N}(0, 1)$ 之间的三条流：排序配对的直线流，独立配对下直线段的边缘流，以及 :numref:`sec_mdl-score-velocity-dictionary` 的余弦路径。哪一条最便宜，并且由直线段拼成的流是否胜过不是这样的一条？三条都有高斯边缘 $\mathcal{N}(0, s_t^2)$，因此它们的速度是 $(\dot{s}_t/s_t)\, x$，动能是 $\int_0^1 \dot{s}_t^2\, dt$（练习 :exref:`ex_mdl-flow-matching-transport-kinetic-energy`）。单元格先通过对样本排序核对两个配对代价，$5$ 与 $1$。

```{.python .input #mdl-flow-matching-transport-couplings-and-the-wasserstein-distance}
n = 200_000
x0, eps = 2 * rng.standard_normal(n), rng.standard_normal(n)
print(f'data N(0,4), noise N(0,1): independent pairing {np.mean((eps - x0)**2):.2f}, '
      f'sorted pairing {np.mean((np.sort(eps) - np.sort(x0))**2):.3f}')

def kinetic_energy(s, t):                    # marginals N(0, s_t^2): u_t(x) = (s'/s) x
    return np.sum(np.diff(s)**2 / np.diff(t))  # the integral of (ds/dt)^2

t = np.linspace(0, 1, 100_001)
for name, s in [('sorted, straight', 2 - t),
                ('independent, straight', np.sqrt(4 * (1 - t)**2 + t**2)),
                ('cosine path', np.sqrt(1 + 3 * np.cos(np.pi * t / 2)**2))]:
    print(f'{name:22s} kinetic energy {kinetic_energy(s, t):.3f}')
```

排序直线流最便宜，并且它的动能是 $W_2^2 = 1$。令人惊讶的是另外两条的次序。独立配对的直线段产生一条代价为 $1.86$ 的边缘流，多于余弦路径的 $1.23$。它的方差 $s_t^2 = 4(1 - t)^2 + t^2$ 先收缩，当 $t$ 从 $1$ 降到 $0.8$，然后增长，因此它的粒子向内运动再向外。错误配对下的直线条件段并不给出直线流。

### Benamou–Brenier 定理（The Benamou–Brenier Theorem）

三条流中最便宜的恰好代价为 $W_2^2$，即最便宜配对的代价。这不是高斯的偶然。两个律之间最便宜的流总是代价为最便宜配对的代价，并且它是把那个配对的每一对沿其线段以恒定速度携带的流。这是本节最深的事实。它把配对端点的静态问题 :eqref:`eq_mdl-w2`，连接到流匹配所训练的对象，即流。

**定理（Benamou–Brenier）。** *设 $p_0$ 与 $p_1$ 有有限二阶矩，并且设它们之一，这里是噪声 $p_1$，有密度。称一对 $(p_t, \mathbf{u}_t)$ 为可容许的，若 $\mathbf{u}_t$ 连续可微，且对 $\mathbf{x}$ 以不依赖于 $t$ 的常数为 Lipschitz，并且这一对以端点 $p_0$ 与 $p_1$ 满足连续性方程。
(i) 每一个可容许对的动能至少为 $W_2^2(p_0, p_1)$。
(ii) 用直线段连接一个最优耦合的对。若这一路径的边缘速度可容许，它的动能是
$W_2^2(p_0, p_1)$，因此，对可容许对取最小，* :cite:`Benamou.Brenier.2000`

$$
W_2^2(p_0, p_1)
= \min_{(p_t, \mathbf{u}_t)}\ \int_0^1 \int \| \mathbf{u}_t(\mathbf{x}) \|^2\, p_t(\mathbf{x})\, d\mathbf{x}\, dt .
$$
:eqlabel:`eq_mdl-benamou-brenier`

(ii) 中的条件被满足，例如当 Brenier 映射是光滑微分同胚，其导数与逆导数有界。没有它等式仍然成立，最小在具有平方可积速度的连续性方程弱解上取。我们不证明这一一般形式，并且我们的例子需要它：两个点的最优场斜率为 $1/t$，并且不可容许。

**证明。** 我们从下方与从上方用 $W_2^2$ 给最小动能定界。步骤 II 是下界 (i)，步骤 III 给出 (ii)。

I. *每一条流定义一个耦合。* 设 $\mathbf{Z}_t$ 从 $\mathbf{Z}_1 \sim p_1$ 在时间上倒着求解
$\dot{\mathbf{Z}}_t = \mathbf{u}_t(\mathbf{Z}_t)$。
由 Reflow 命题中所用的唯一性事实，对每一个 $t$，$\mathbf{Z}_t \sim p_t$，因此 $(\mathbf{Z}_0, \mathbf{Z}_1)$ 是 $p_0$ 与 $p_1$ 的一个耦合。

II. *下界。* 这一耦合的代价至少为 $W_2^2$，并且对时间平均的 Jensen 不等式用动能给它定界：

$$
\begin{aligned}
W_2^2(p_0, p_1)
&\le \mathbb{E} \left\| \mathbf{Z}_1 - \mathbf{Z}_0 \right\|^2
= \mathbb{E} \left\| \int_0^1 \mathbf{u}_t(\mathbf{Z}_t)\, dt \right\|^2 \\
&\le \int_0^1 \mathbb{E} \left\| \mathbf{u}_t(\mathbf{Z}_t) \right\|^2 dt
= \int_0^1\!\! \int \|\mathbf{u}_t\|^2\, p_t\, d\mathbf{x}\, dt .
\end{aligned}
$$

III. *上界。* 取一个最优耦合 $\pi^\star$ 及其直线插值 $\mathbf{X}_t = (1 - t)\mathbf{X}_0 + t\mathbf{X}_1$，边缘速度为
$\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t = \mathbf{x}]$。
由弱形式的边缘速度命题，这一对以正确的端点满足连续性方程，并且由条件 Jensen 不等式，它的动能是

$$
\int_0^1 \mathbb{E}\big\|\mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t]\big\|^2\, dt
\le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 = W_2^2(p_0, p_1).
$$

两个界相遇。$\blacksquare$

定理对模型说了什么？在最优配对上训练整流流，开篇的愿望就被满足：地板为零，精确场沿每一条轨迹是常数，并且长度为 $1$ 的一步 Euler 无误差地积分它。两个性质都是证明中等号成立的情形，我们在 Reflow 命题里遇见过那两个不等式。当最优耦合的流可容许时它达到下界，因此 III 中的不等式对它是等式，并且条件方差为零：最优耦合的线段不交叉。II 中的 Jensen 不等式仅当每一个粒子以恒定速度运动时才紧，因此每一个极小化点沿直线以恒定速度移动它的粒子。逆命题失败，正如四分之一转所示。一条流可以是直的、无交叉的，并且一步精确，却不是最便宜的；它只在其配对也最优时才达到 $W_2^2$（练习 :exref:`ex_mdl-flow-matching-transport-reflow-fixed-points`）。

因此最优耦合是目标，并且实践有两个对它的逼近。Reflow 用模型重新配对。*小批量最优传输*（minibatch optimal-transport）配对 :cite:`Tong.Fatras.Malkin.ea.2023,Pooladian.BenHamu.DomingoEnrich.ea.2023` 不需要训练好的模型：在每一个训练步之前，它按总平方距离最小的指派，重新配对批量的噪声点与数据点。练习 :exref:`ex_mdl-flow-matching-transport-minibatch-ot` 用这一配对训练双月，并测量它对损失平台、一步分数以及对的长度做什么。两种方法都不找到两个律的最优耦合。批量计划依赖于批量。Reflow 停在任何无交叉的配对上，最优与否，正如四分之一转所示，并且它还继承第一个模型的误差。

## 用学到的场采样（Sampling with a Learned Field）
:label:`sec_mdl-sampling-learned-dynamics`

拉直流是节省网络调用的一种方式。另一种是把调用用得更好：更高阶的求解器，或把步放在路径移动之处。这对学到的得分以及对学到的速度都开放，因为 :numref:`sec_mdl-score-based-generative-modeling` 的概率流常微分方程把得分变成速度场，并且在方差保持路径上变成流匹配会学到的那个场。一个样本花费求解器每一阶段一次场求值，问题是怎样使用它们的预算。我们跑一个实验，在一个没有学习误差的场上，使得其中每一个误差都是求解器的。

Heun 法（Heun's method）是二阶的，但每步求值场两次。两次求值值得吗？我们取概率流常微分方程，带有运行混合的*精确*得分，分量在 $\pm 2$、方差 $0.25$，在 $\beta(t)$ 从 $0.1$ 线性升到 $20$ 的方差保持调度下。单元格用 Euler 与 Heun 法把从 $t = 1$ 积到 $t = 0$（:numref:`sec_mdl-euler-runge-kutta`），并把 $8{,}000$ 个起点的终点与 $800$ 步的 Heun 解比较。两种方法得到相同的 $10$ 到 $80$ 次场求值预算（打印表的 NFE 行，表示“函数求值次数”，number of function evaluations），花在两套时间网格上：$t$ 中的等步，以及*平方*网格 $t_k = (1 - k/K)^2$，$k = 0, \ldots, K$，其步朝数据端 $t = 0$ 收缩。Heun 的误差像步的平方那样下降，Euler 的像步那样，因此有足够求值时 Heun 必须赢。十次够吗？

```{.python .input #score-matching-diffusion-flow-euler-vs-heun}
bmin, bmax = 0.1, 20.0
beta_fn = lambda t: bmin + t * (bmax - bmin)            # VP noise schedule
abar_fn = lambda t: np.exp(-(bmin * t + 0.5 * (bmax - bmin) * t**2))
def score_vp(q, t, means=(-2.0, 2.0), var=0.25):        # exact mixture score
    a = abar_fn(t)
    v = a * var + (1 - a)
    w = np.stack([np.exp(-(q - np.sqrt(a) * m)**2 / (2 * v)) for m in means])
    return (w * np.stack([(np.sqrt(a) * m - q) / v
                          for m in means])).sum(0) / w.sum(0)
def pf_ode(q, t):                                       # probability-flow ODE
    return -0.5 * beta_fn(t) * (q + score_vp(q, t))
def solve(q, ts, heun=False):                           # steps along grid ts
    for t1, t2 in zip(ts[:-1], ts[1:]):
        h, d1 = t2 - t1, pf_ode(q, t1)
        q = q + 0.5 * h * (d1 + pf_ode(q + h * d1, t2)) if heun else q + h * d1
    return q
grids = {'uniform': lambda K: np.linspace(1, 0, K + 1),     # equal steps in t
         'squared': lambda K: np.linspace(1, 0, K + 1)**2}  # dense near t = 0
z = rng.standard_normal(8000)
ref = solve(z, grids['uniform'](800), heun=True)        # fine reference
nfes = [10, 20, 40, 80]                                 # Heun: n // 2 steps
errs = {f'{m}, {g}': [np.abs(solve(z, grid(n // k), k == 2) - ref).mean()
                      for n in nfes]
        for g, grid in grids.items() for m, k in (('Euler', 1), ('Heun', 2))}
print(f'{"NFE":16s}' + ''.join(f'{n:8d}' for n in nfes))
for name, e in errs.items():
    print(f'{name:16s}' + ''.join(f'{v:8.4f}' for v in e))
d2l.plot(nfes, list(errs.values()), 'field evaluations', 'mean endpoint error',
         legend=list(errs), xscale='log', yscale='log')
```

在均匀网格上，阶显示在速率里。预算每一次加倍把 Euler 的误差大约除以二，把 Heun 的除以一个从约三增长到四的因子。不过在相等代价下，Heun 在 $10$ 次求值时输（约 $0.08$ 对照 Euler 的 $0.04$），在 $20$ 次时也输（将近 $0.03$ 对照 $0.02$），并且只从 $40$ 起领先。在平方网格上 Heun 在每一个预算都赢，并且在 $10$ 次求值时它的误差约 $0.03$，低于任一网格上的 Euler。Euler 朝相反方向走：平方网格把它的误差加倍还多。在这个场上，在小预算下，网格决定哪个求解器赢。

一阶方法怎样能胜过二阶方法？终点误差是带符号步误差之和，而带符号误差可以相消。下一个单元格测量有多少。它取第 $k$ 个粗步的误差，从精确路径的一点出发，并乘以终点对那个时刻位移的灵敏度，从精确流的一条邻近轨迹读出。乘积 $c_k$ 是该步对终点误差的贡献，到一阶。单元格打印两张表：求和后幸存的份额 $|\sum_k c_k| / \sum_k |c_k|$，以及任何相消之前的总和 $\sum_k |c_k|$，对起点平均。它的最后一行说出每一条路径的长度有多少位于 $t = 1$ 与 $t = 0.5$ 之间。

```{.python .input #mdl-flow-matching-transport-solver-order-at-equal-cost-1}
def exact_path(q, ts):                  # fine Heun path, and the gain dx(0)/dx(t)
    qs = [np.stack([q, q + 1e-6])]      # the path and a close neighbor
    for t1, t2 in zip(ts[:-1], ts[1:]):
        qs.append(solve(qs[-1], [t1, t2], heun=True))
    qs = np.array(qs)
    return qs[:, 0], (qs[-1, 1] - qs[-1, 0]) / (qs[:, 1] - qs[:, 0])

def step_errors(ts, qs, gain, steps, heun):   # c_k, shape (steps, starting points)
    j = np.arange(0, len(ts), (len(ts) - 1) // steps)    # coarse nodes
    return np.array([gain[b] * (solve(qs[a], ts[[a, b]], heun) - qs[b])
                     for a, b in zip(j[:-1], j[1:])])   # step error, carried to 0

paths = {g: exact_path(z, grid(400)) for g, grid in grids.items()}   # 400 fine steps
cs = {f'{m}, {g}': [step_errors(grids[g](400), qs, gain, n // k, k == 2) for n in nfes]
      for g, (qs, gain) in paths.items() for m, k in (('Euler', 1), ('Heun', 2))}
stats = {'surviving share': (lambda c: np.abs(c.sum(0)).mean() / np.abs(c).sum(0).mean(), '.2f'),
         'total of |c_k|': (lambda c: np.abs(c).sum(0).mean(), '.4f')}   # sum_k |c_k|
for title, (stat, fmt) in stats.items():
    print(f'{title:16s}' + ''.join(f'{n:8d}' for n in nfes))
    for name, c in cs.items():
        print(f'{name:16s}' + ''.join(f'{stat(c_n):8{fmt}}' for c_n in c))
d = np.abs(np.diff(paths['uniform'][0], axis=0))    # |fine step| along each path
share = (d[:200].sum(0) / d.sum(0)).mean()           # first 200 steps: t from 1 to 0.5
print(f'share of the path length covered by t = 0.5: {share:.2f}')
```

到 $t = 0.5$，路径已经走过它们长度的不到十分之一，因为在那段时间的大部分里，含噪律接近 $\mathcal{N}(0, 1)$，其得分抵消漂移。$t$ 中的等步把预算的一半用在那十分之一上，这就是尝试拥挤网格的理由。

份额解释 Euler 的领先。在等步上，Euler 的步误差只有约八分之一在终点幸存，每一个预算都如此，对照 Heun 的一半以上。相消之前 Euler 的步误差是较大的那些：它在第二张表中的总和在每一个预算都是 Heun 的两倍以上。若它们有同样大的份额幸存，Euler 会处处输掉。它的领先是相消，这是这个场在这个网格上的性质，而不是方法的性质。平方网格把它拿走：Euler 的步误差约三分之一在那里幸存，Heun 的四分之一到五分之二。

令人惊讶的是，这几乎是平方网格改变的全部。总和几乎不注意网格。对 Heun 在 $10$ 次求值，总和在等步上是 $0.13$，在平方网格上是 $0.125$，并且二者在每一个预算都保持在彼此的百分之几以内。Euler 的总和在平方网格上甚至更小，在 $10$ 次求值约小七分之一，在 $80$ 次约小十分之一，然而它的终点误差加倍还多。因此把步挤在一起只使步误差的总和略小。它改变的是它们有多少相消，对 Heun 有利、对 Euler 不利。平方网格比它看起来更粗糙：它在时刻 $t$ 的步大约是等步的 $2\sqrt{t}$ 倍，在 $t = 1/4$ 以下更短，在以上更长。

图像模型的采样器也把它们的步朝数据挤，并且它们靠测量来调多少 :cite:`Karras.Aittala.Aila.ea.2022`，如 :numref:`sec_diffusion-samplers` 所述。我们的表显示它们为什么必须测量：在一个网格上比较求解器，是关于那个网格的陈述。

两个问题仍未决。没有人知道怎样在高维便宜地找到最优配对；Reflow 与批量重新配对只接近它。并且本章开始时的问题，一个模型能走多少步，对每一个新场仍靠试验回答：步数与它们的放置是调出来的，不是推导出来的。:numref:`chap_diffusion` 对图像接过这两个问题。

## 小结（Summary）

从噪声到数据的路径可以被选择。实现它的速度是逐样本路径速度的后验均值，因此条件流匹配用最小二乘训练它，损失地板 $C$ 测量那些路径有多不一致。本节与上一节的每一个模型都这样训练：它拟合一个以闭式已知的逐样本量的条件均值，并用求解器采样。在高斯路径上，得分、噪声与速度对同一个后验均值是仿射的，因此一个网络可以读作它们中的任何一个。直线条件路径在线段交叉之处给出弯曲的流；Reflow 把噪声与流自己的终点重新配对，不增加传输代价，并且在双月上让一步 Euler 匹配三十二步。代价不能降到平方 Wasserstein 距离以下，即端点之间任何流的最小动能，而直线恒速运动只在最优配对下达到它。一个场需要多少步也取决于它们放在哪里，因为网格决定步误差有多少相消。在运行混合的精确场上，Heun 法在均匀网格上低于约 $40$ 次求值时输给 Euler，并且在朝数据拥挤的网格上每一个预算都赢。

## 练习

1. **随机插值（Stochastic interpolants）。** ● :citet:`Albergo.Boffi.VandenEijnden.2023`
   把本节与上一节的路径写成
   $\mathbf{x}_t = a_t \mathbf{x}_0 + b_t \mathbf{x}_1 + c_t \mathbf{w}$，
   其中 $(\mathbf{x}_0, \mathbf{x}_1)$ 从 $p_0$ 与 $p_1$ 的一个耦合抽出，
   $\mathbf{w} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 独立于二者，并且光滑调度满足 $a_0 = b_1 = 1$ 且
   $a_1 = b_0 = c_0 = c_1 = 0$。对高斯 $p_1$，扩散与整流流路径是单侧情形 $c \equiv 0$；潜在项
   $c_t \mathbf{w}$ 服务于任意 $p_0$ 与 $p_1$ 之间的双侧路径。
    1. 在边缘速度 :eqref:`eq_mdl-marginal-velocity` 中取 $\mathbf{z} = (\mathbf{x}_0, \mathbf{x}_1, \mathbf{w})$。表明它是
       $\mathbb{E}[\dot{a}_t \mathbf{x}_0 + \dot{b}_t \mathbf{x}_1 + \dot{c}_t \mathbf{w} \mid \mathbf{x}_t = \mathbf{x}]$，
       并写出相应的 CFM 损失 :eqref:`eq_mdl-cfm-loss`。
    1. 给出恢复整流流 :eqref:`eq_mdl-rf-path`
       与余弦路径的调度，后者的数据与噪声系数是
       $\cos \tfrac{\pi t}{2}$ 与 $\sin \tfrac{\pi t}{2}$，二者都带独立端点且 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$。
    1. 对 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$、独立端点以及 $c_t > 0$，表明该插值与 $c \equiv 0$ 且用
       $\sqrt{b_t^2 + c_t^2}$ 代替 $b_t$ 的插值有相同的边缘速度。
    1. 对 $c_t > 0$，表明
       $\nabla \log p_t(\mathbf{x}) = -\mathbb{E}[\mathbf{w} \mid \mathbf{x}_t = \mathbf{x}] / c_t$。
       当 $p_1$ 是任意分布而不是高斯时，内部噪声提供什么？
   :exlabel:`ex_mdl-score-matching-diffusion-flow-stochastic-interpolants`

1. **晚决定。** 取数据为 $\pm a$ 的两点例子。
    1. 给点 $+a$ 权重 $w$，给点 $-a$ 权重
       $1 - w$。重复 :eqref:`eq_mdl-two-point-velocity` 的推导，并表明后验均值变成
       $a \tanh\big((1 - t)\, a x/t^2 + \tfrac12 \log\tfrac{w}{1 - w}\big)$。
       从 $t = 1$ 到 $t = 0$ 的一步 Euler 现在落在哪里？
    1. 对相等权重，表明
       $\partial_x u_t(0) = \big(1 - (1 - t)\, a^2/t^2\big)/t$，
       并且当 $t$ 下降时，原点在
       $t^* = \tfrac12\big(\sqrt{a^4 + 4a^2} - a^2\big)$ 从吸引变成排斥，对 $a = 2$ 这是
       $2\sqrt{2} - 2 \approx 0.83$。当 $a \to \infty$ 以及当 $a \to 0$ 时 $t^*$ 怎样表现？解释两个极限。
    1. 表明远离原点处斜率 $\partial_x u_t$ 趋向
       $1/t$，并且从 $t = h$ 降到 $t = 0$ 的一步 Euler，从 $\tanh$ 饱和的任何点恰好落在 $\pm a$。那么流的哪一部分限制固定步求解器，并且在哪些时刻？
    1. 地板是
       $C = \mathbb{E}_t \mathbb{E}_x \textrm{Var}(x_0 \mid x_t)/t^2$，其中
       $\textrm{Var}(x_0 \mid x_t = x) = a^2 \operatorname{sech}^2\big((1 - t)\, a x/t^2\big)$。
       表明 $C \le a^2 + 1$。然后解释为什么 $t = 0$ 附近的时刻对 $C$ 几乎没有贡献，尽管条件速度
       $(x - x_0)/t$ 在那里无界。使用这一事实：$x_t$ 在 $0$ 附近的密度是阶为 $e^{-(1 - t)^2 a^2/2t^2}/t$。
   :exlabel:`ex_mdl-flow-matching-transport-late-decisions`

1. **高斯路径的动能。**
    1. 表明若一维中 $p_t = \mathcal{N}(0, s_t^2)$，速度 $u_t(x) = (\dot{s}_t/s_t)\, x$ 满足连续性方程，并且它的动能是 $\int_0^1 \dot{s}_t^2\, dt$。为什么一团高斯云不需要其他速度？
    1. 对数据 $\mathcal{N}(0, 4)$ 与噪声 $\mathcal{N}(0, 1)$，写出单元格三条流的 $s_t$：排序配对的直线流，独立配对下直线段的边缘流，以及余弦路径。表明前两个动能恰好是 $1$ 与 $5 - \pi$。
    1. 对数据 $\mathcal{N}(0, 1)$ 重复独立配对。表明它的边缘流动能为 $2 - \pi/2 \approx 0.43$，尽管 $W_2^2 = 0$。哪个配对代价为零，并且它的流是什么？
   :exlabel:`ex_mdl-flow-matching-transport-kinetic-energy`

1. [code] **两点上的一轮 Reflow。** 取数据 $\pm a$，噪声
   $\mathcal{N}(0, 1)$，独立配对，以及两点例子的边缘流 :eqref:`eq_mdl-two-point-velocity`。
    1. 用 :numref:`subsec_mdl-flow-order` 的保序命题与对称性，表明从 $t = 1$ 到 $t = 0$ 的流映射是
       $\epsilon \mapsto a \operatorname{sign}(\epsilon)$，因此一轮 Reflow 产生排序配对。
    1. 表明它的代价是 $a^2 - 2a\sqrt{2/\pi} + 1$，对 $a = 2$ 约 $1.81$，对照独立配对的 $a^2 + 1 = 5$，并解释为什么这一代价是 $W_2^2$。
    1. 表明 Reflow 后的线段 $(1 - t)\, a \operatorname{sign}(\epsilon) + t\, \epsilon$
       永不相交，因此第二轮的地板是 $C = 0$，并写出它的场。它的一步 Euler 精确吗？
    1. 用 RK4 从 $t = 1$ 的 $20{,}000$ 次高斯抽取把闭式场积到 $t = 10^{-3}$（场的斜率像 $1/t$ 那样增长，因此停在 $0$ 之前），并核对终点与代价。
    1. 独立配对的地板对 $a = 2$ 是 $C \approx 2.03$。从练习 :exref:`ex_mdl-flow-matching-transport-late-decisions` 第 (d) 部分的公式用求积计算它，并找出其上收集了 $99\%$ 的时刻。核对 Reflow 命题的界
       $\mathbb{E}\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2 \le \mathbb{E}\|\mathbf{X}_1 - \mathbf{X}_0\|^2 - C$。它在这里留下多少松弛？
   :exlabel:`ex_mdl-flow-matching-transport-reflow-two-points`

1. [code] **小批量最优传输配对。** 把
   `independent_pairs` 换成一个采样器，它以 $256$ 个噪声点与 $256$ 个数据点的块抽取批量，并按总平方距离最小的指派重新配对每一块
   （对 $256 \times 256$ 代价矩阵用 `scipy.optimize.linear_sum_assignment`），并用 `train_rf` 训练。
    1. 报告损失平台，$1$、$2$、$8$ 与 $32$ 步的平方能量距离，以及重新配对前后的均方对长度。与独立配对以及与 Reflow 比较。
    1. 表明重新配对后的噪声点仍是一次标准高斯抽取，重新配对后的数据点仍是一次数据抽取，因此边缘场仍把 $p_1$ 带到 $p_0$。
    1. 解释为什么批量配对不是两个分布的最优耦合，以及块大小增长时发生什么。两种重新配对方法中哪一种需要训练好的模型，哪一种继承它的误差？
   :exlabel:`ex_mdl-flow-matching-transport-minibatch-ot`

1. **预测目标的条件性。** 取高斯路径
   :eqref:`eq_mdl-gaussian-path`，一维数据
   $x_0 \sim \mathcal{N}(0, 1)$ 与余弦路径。
    1. 作为 $t$ 的函数，计算 :numref:`tab_mdl-score-noise-velocity` 中抽样训练目标的方差：条件得分 $-\epsilon/\sigma_t$，噪声 $\epsilon$，干净点
       $x_0$，速度 $\dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$，
       以及 $\mathbf{v}$-目标 $\alpha_t \epsilon - \sigma_t x_0$。
       哪些爆炸，并且在路径的哪一端？
    1. 在噪声上训练的网络输出带误差 $\delta$ 的 $\hat{\epsilon}$。表明隐含的干净点
       $(x - \sigma_t \hat{\epsilon})/\alpha_t$ 携带误差
       $\sigma_t \delta/\alpha_t$，并且由带误差 $\delta$ 的干净点预测所隐含的噪声携带 $\alpha_t \delta/\sigma_t$。
       每一个在路径的哪一端被放大？
    1. 表明在余弦路径上速度目标等于 $\pi/2$
       乘以 $\mathbf{v}$-目标，因此 $\mathbf{v}$-预测就是速度预测，
       并且由噪声预测所隐含的速度携带误差
       $\pi\delta/(2\alpha_t)$。哪些参数化使误差在两端都保持有界？
    1. :numref:`tab_mdl-score-noise-velocity` 的换算对任何数据都成立。在混合 $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$
       上、余弦路径、$t = 0.4$ 处数值核对 :eqref:`eq_mdl-score-velocity`。在点 $x$ 的网格上，一次把边缘速度计算为
       $\dot{\alpha}_t x_0 + \dot{\sigma}_t \epsilon$ 的后验均值，按每一个分量的后验概率加权，一次从含噪混合的得分计算。二者应当吻合到舍入误差。当混合权重变成
       $0.8$ 与 $0.2$ 时，计算中哪些数改变，哪些不改变？
   :exlabel:`ex_mdl-flow-matching-transport-target-conditioning`

1. **Reflow 保持边缘并且可能停滞。**
    1. 对直线路径详细证明 Reflow 命题的第 (i) 部分，其条件律是点质量。对有紧支撑的光滑测试函数 $\varphi$，表明
       $\frac{d}{dt}\mathbb{E}\,\varphi(\mathbf{X}_t) = \mathbb{E}\big[\nabla\varphi(\mathbf{X}_t) \cdot \mathbf{u}_t(\mathbf{X}_t)\big]$，
       这是弱形式的连续性方程。塔式性质用在哪里，Lipschitz 假设用在哪里？
    1. 设 $\pi_k$ 是 $k$ 轮之后的配对。表明
       $\mathbb{E}_{\pi_k}\|\mathbf{x}_1 - \mathbf{x}_0\|^2$ 非增
       并且以 $W_2^2$ 为下界，因此收敛。
    1. 表明若一轮什么也不改变，$\pi_{k+1} = \pi_k$，则对 $\pi_k$ 有 $C = 0$。在一维中辨认不动点。
    1. 在二维中把每一个 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$
       与 $\mathbf{R}\mathbf{x}_0$ 配对，其中 $\mathbf{R}$ 是四分之一转旋转。表明线段
       $\big((1 - t)\mathbf{I} + t\mathbf{R}\big)\mathbf{x}_0$ 永不相交
       （矩阵对每一个 $t$ 可逆，因为它的特征值是
       $(1 - t) \pm \mathrm{i}\, t$），因此 $C = 0$ 并且 Reflow 什么也不改变，而代价是
       $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$，对照
       $W_2^2 = 0$。对哪些矩阵 $\mathbf{A}$，线性映射
       $\mathbf{x} \mapsto \mathbf{A}\mathbf{x}$ 是一个凸函数的梯度，从而是
       $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 与其像的最优配对？
   :exlabel:`ex_mdl-flow-matching-transport-reflow-fixed-points`

1. [code] **流匹配模型的随机采样器。** ●
    1. 在直线路径 $\alpha_t = 1 - t$、$\sigma_t = t$ 上，反演
       :eqref:`eq_mdl-score-velocity` 得到
       $\nabla \log p_t(\mathbf{x}) = -\big(\mathbf{x} + (1 - t)\, \mathbf{u}_t(\mathbf{x})\big)/t$。
    1. 表明对每一个 $g \ge 0$，随机微分方程
       $d\mathbf{X} = \big[\mathbf{u}_t(\mathbf{X}) - \tfrac12 g^2 \nabla \log p_t(\mathbf{X})\big] dt + g\, d\bar{\mathbf{W}}$，
       从 $t = 1$ 积到 $t = 0$，带有在时间上倒着跑的布朗运动 $\bar{\mathbf{W}}$，有边缘 $p_t$。换元 $\tau = 1 - t$，写出 $\tau$ 中的 Fokker–Planck 方程，并用 $\nabla \cdot (p \nabla \log p) = \Delta p$。为什么得分项在这里以负号进入？因此训练好的速度场定义一族随机采样器。
    1. 对训练好的双月场用 Euler–Maruyama 实现采样器，取 $g \in \{0, \tfrac12, 1\}$ 与 $K \in \{8, 32, 128\}$
       步。只在 $t = 1, 1 - 1/K, \ldots, 1/K$ 求值得分，因为它在 $t = 0$ 奇异，并报告每一次运行的平方能量距离。对给定质量，哪一个 $g$ 需要最少的步，并且噪声在 $K = 8$ 有帮助吗？
    1. 对 Reflow 后的场重复。从它轨迹的直度解释，为什么没有一步随机样本能匹配它的一步确定性样本。
   :exlabel:`ex_mdl-flow-matching-transport-stochastic-sampler`

[Discussions](https://d2l.discourse.group/t/36869)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §38.7]{.kicker}

流匹配、整流流与最优传输（Flow Matching, Rectified Flows, and Optimal Transport）<br>**概率路径 · 条件流匹配 · 得分–速度词典 · Reflow · Wasserstein 最优传输**
:::
:::

::: {.slide title="扩散采样器为什么需要这么多步？（Why Do Diffusion Samplers Need So Many Steps?）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **弯曲的扩散路径：** 从 OU / VP-SDE 加噪继承的概率流常微分方程轨迹随时间弯曲。在本节的混合上，它们在 $t = 0.5$ 以下走过长度的 $90\%$ 以上，并且求解器需要 20–50 步才能跟随它们。
- **直线恒速理想：** 若粒子沿 $\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\mathbf{x}_1$ 无交叉地走（$\dot{\mathbf{x}}_t = \mathbf{x}_1 - \mathbf{x}_0$），**单独**一步 Euler（$h = 1$）是 $100\%$ 精确的。
- **流匹配范式：** 直接规定 $p_t$，并用最小二乘把 $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ 回归到逐样本速度。
:::

::: {.col .fig .big}
@fig:ch38-dyn-curved-diffusion-vs-straight
:::
:::
:::

::: {.slide title="时间约定：数据在 t = 0，噪声在 t = 1（Time Convention: Data at t = 0 and Noise at t = 1）"}
[统一的章节时钟]{.kicker}

为了在完全相同的立足点上比较基于得分的扩散（§{sec_mdl-score-matching-diffusion-flow}）与流匹配（§{sec_mdl-flow-matching-transport}），本书全程保持**一个时钟**：数据 $\mathbf{x}_0 \sim p_0$ 坐在 $t = 0$，标准高斯噪声 $\mathbf{x}_1 = \boldsymbol{\epsilon} \sim p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 坐在 $t = 1$。

![](../img/mdl-dyn-time-conventions.svg)

- **采样从 $t = 1$ 积到 $t = 0$：** 速度 $\mathbf{u}_t(\mathbf{x})$ 指向前向加噪方向（$t: 0 \to 1$），因此生成 Euler 步减去 $\Delta t\,\mathbf{u}_t(\mathbf{x})$。
- **翻译流匹配论文：** 把噪声放在 $t = 0$、数据放在 $t = 1$ 的文献，通过把 $t \mapsto 1 - t$、交换 $(\mathbf{x}_0, \mathbf{x}_1)$ 并取负速度 $\mathbf{u} \mapsto -\mathbf{u}$ 得到。
:::

::: {.slide title="概率路径与边缘速度场（Probability Paths and the Marginal Velocity Field）"}
[流匹配表述]{.kicker}

速度场 $\mathbf{u}_t: \mathbb{R}^d \to \mathbb{R}^d$ **实现** $p_0$ 与 $p_1$ 之间的概率路径 $(p_t)_{t \in [0, 1]}$，若这一对满足连续性方程 $\partial_t p_t + \nabla \cdot (p_t\,\mathbf{u}_t) = 0$。当 $p_0$ 只通过样本已知时，我们怎样构造 $(p_t, \mathbf{u}_t)$？

- **从条件团块拼出 $p_t$：** 设 $\mathbf{z} \sim q$ 是条件变量（干净数据点 $\mathbf{x}_0$，或耦合对 $(\mathbf{x}_0, \mathbf{x}_1)$），并选择可处理的条件密度 $p_t(\mathbf{x} \mid \mathbf{z})$，带有已知速度 $\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})$，满足 $\partial_t p_t(\mathbf{x} \mid \mathbf{z}) = -\nabla\cdot\big(p_t(\mathbf{x} \mid \mathbf{z})\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\big)$。
- **命题（边缘速度是后验均值）：** 混合 $p_t(\mathbf{x}) = \int p_t(\mathbf{x} \mid \mathbf{z})q(\mathbf{z})\,d\mathbf{z}$ 以**边缘速度**满足连续性方程 $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$：
  $$\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\!\left[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \,\middle|\, \mathbf{x}_t = \mathbf{x}\right] = \int \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\,\frac{p_t(\mathbf{x} \mid \mathbf{z})\,q(\mathbf{z})}{p_t(\mathbf{x})}\,d\mathbf{z}$$
- **一行证明：** 在积分号下求导给出 $\partial_t p_t(\mathbf{x}) = -\nabla\cdot\int p_t(\mathbf{x} \mid \mathbf{z})\mathbf{u}_t(\mathbf{x} \mid \mathbf{z})q(\mathbf{z})\,d\mathbf{z} = -\nabla\cdot\big(p_t(\mathbf{x})\mathbf{u}_t(\mathbf{x})\big)$。
:::

::: {.slide title="条件流匹配（CFM）定理（The Conditional Flow Matching (CFM) Theorem）"}
[无模拟训练]{.kicker}

::: {.cols .vc}
::: {.col}
因为边缘速度是后验均值 $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}]$，回归引理把边缘目标与条件目标等同到一个常数地板 $C$：

$$\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta}) = \mathbb{E}_{t, \mathbf{z}, \mathbf{x}}\!\left[\left\|\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t) - \mathbf{u}_t(\mathbf{x} \mid \mathbf{z})\right\|^2\right] = \mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) + C$$

- **交叉方差地板 $C$：** $C = \mathbb{E}[\operatorname{Var}(\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t)]$ 消失（$C = 0$）当且仅当不同样本路径永不相交。
:::

::: {.col .fig}
@fig:ch38-dyn-cfm-marginal-posterior
:::
:::
:::

::: {.slide title="高斯路径上的得分–速度词典（The Score–Velocity Dictionary on Gaussian Paths）"}
[统一扩散与流匹配]{.kicker}

::: {.cols .vc}
::: {.col}
在任何高斯路径 $\mathbf{x}_t = \alpha_t\mathbf{x}_0 + \sigma_t\boldsymbol{\epsilon}$ 上，得分 $\mathbf{s}$、噪声 $\hat{\boldsymbol{\epsilon}}$、干净点 $\hat{\mathbf{x}}_0$ 与速度 $\mathbf{u}_t$ 是彼此的仿射换算：

$$\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\,\mathbf{x} - \left(\sigma_t\dot{\sigma}_t - \sigma_t^2\,\frac{\dot{\alpha}_t}{\alpha_t}\right)\nabla\log p_t(\mathbf{x})$$

- **一个后验均值：** 学习 $\mathbf{s}_{\boldsymbol{\theta}}$、$\hat{\boldsymbol{\epsilon}} = -\sigma_t\mathbf{s}$、$\hat{\mathbf{x}}_0 = (\mathbf{x} + \sigma_t^2\mathbf{s})/\alpha_t$ 或 $\mathbf{u}_{\boldsymbol{\theta}}$，训练的是同一个底层条件期望。
:::

::: {.col .fig}
@fig:ch38-dyn-score-velocity-dictionary
:::
:::
:::

::: {.slide title="算出的闭式：位于 ±2 的两个数据点（Worked Closed Form: Two Data Points at ±2）"}
[解析流匹配]{.kicker}

取两个数据点 $x_0 \in \{-a, +a\}$（$a = 2$，各概率 $\frac{1}{2}$），沿直线路径 $x_t = (1 - t)x_0 + t\epsilon$（$\dot{x}_t = \epsilon - x_0 = \frac{x_t - x_0}{t}$）与噪声 $\epsilon \sim \mathcal{N}(0, 1)$ **独立**配对：

::: {.cols .vc}
::: {.col}
- **精确边缘速度：** 由贝叶斯法则，$\mathbb{E}[x_0 \mid x_t = x] = a\tanh\!\big(\frac{(1-t)ax}{t^2}\big)$，给出：
  $$u_t(x) = \frac{x - a\tanh\!\big(\frac{(1-t)ax}{t^2}\big)}{t}$$
- **晚模态决定（$t^* = 2\sqrt{2} - 2 \approx 0.83$）：** 原点处的斜率是 $\partial_x u_t(0) = \frac{1}{t}\big(1 - \frac{(1-t)a^2}{t^2}\big)$。从 $t = 1$ 降到 $t^* = 0.83$，$\partial_x u_t(0) > 0$ 把粒子拉*向* $x = 0$；只有在 $t^* = 0.83$ 以下原点才把粒子推向 $\pm 2$。
:::

::: {.col .fig}
![](../img/mdl-dyn-two-point-flow.svg)
:::
:::
:::

::: {.slide title="一步 Euler 为什么把独立对塌到 0（Why One Euler Step Collapses Independent Pairs to 0）"}
[一步塌缩]{.kicker}

在 $t = 1$，一次噪声抽取 $\mathbf{x}_1 = \boldsymbol{\epsilon}$ 不携带关于它独立抽取的数据伙伴 $\mathbf{x}_0$ 的信息，因此 $\mathbb{E}[\mathbf{x}_0 \mid \mathbf{x}_1 = \mathbf{x}] = \mathbb{E}[\mathbf{x}_0]$ 且 $\mathbf{u}_1(\mathbf{x}) = \mathbf{x} - \mathbb{E}[\mathbf{x}_0]$。从 $t = 1$ 到 $t = 0$、长度为 $1$ 的单独一步 Euler 因此把**每一个**样本映射到数据均值 $\mathbf{x} - \mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\mathbf{x}_0] = \mathbf{0}$：

@!mdl-flow-matching-transport-example-two-points-in-one-dimension
:::

::: {.slide title="整流流：交叉的直线段（Rectified Flow: Straight Segments That Cross）"}
[边缘流为什么弯曲]{.kicker}

**整流流**把 $\mathbf{x}_0 \sim p_0$ 与 $\boldsymbol{\epsilon} \sim p_1$ 沿直线恒速段 $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$ 配对，并用最小二乘对照常数差 $\boldsymbol{\epsilon} - \mathbf{x}_0$ 训练 $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}_t, t)$：

$$\mathcal{L}_{\text{RF}}(\boldsymbol{\theta}) = \mathbb{E}_{t,\, \mathbf{x}_0,\, \boldsymbol{\epsilon}}\!\left[\left\|\mathbf{u}_{\boldsymbol{\theta}}\big((1 - t)\mathbf{x}_0 + t\boldsymbol{\epsilon},\; t\big) - (\boldsymbol{\epsilon} - \mathbf{x}_0)\right\|^2\right]$$

::: {.cols .vc}
::: {.col}
- **交叉线段对照无交叉常微分方程流：** 当两条直线段 $(\mathbf{x}_0, \boldsymbol{\epsilon})$ 与 $(\mathbf{x}_0', \boldsymbol{\epsilon}')$ 在 $(\mathbf{x}, t)$ 交叉时，它们要求两个不同速度。
- **平均造成曲率：** 边缘场 $\mathbf{u}_t(\mathbf{x})$ 平均交叉速度。因为 Lipschitz 常微分方程过每一点有唯一轨迹，积分路径不能交叉——它们**彼此弯开**并交换终点。
:::

::: {.col .fig}
![](../img/mdl-dyn-fm-paths.svg)
:::
:::
:::

::: {.slide title="双月基准与平方能量距离（Two-Moons Benchmark and Squared Energy Distance）"}
[评估二维样本质量]{.kicker}

为了在 $\mathbb{R}^2$ 中给流匹配做基准，我们把来自双月分布的 $8{,}192$ 个训练点标准化，并通过**平方能量距离**测量到 $2{,}048$ 个留出点的分布距离：

$$\mathcal{E}^2(P, Q) = 2\,\mathbb{E}\|X - Y\| - \mathbb{E}\|X - X'\| - \mathbb{E}\|Y - Y'\| \ge 0 \qquad (\mathcal{E}^2 = 0 \iff P = Q)$$

@!score-matching-diffusion-flow-two-moons

- **度量校准：** 来自真实数据分布、大小为 $2{,}048$ 的两个独立样本打分在零的千分之几以内，而把所有样本塌到数据均值 $\mathbf{0}$（精确独立场的一步 Euler 所做的）打分 $\approx 0.9$。
:::

::: {.slide title="训练之前预测 CFM 损失地板（Predicting the CFM Loss Floor Before Training）"}
[交叉方差地板]{.kicker}

在训练任何神经网络之前，我们可以通过对 $8{,}192$ 个训练点平均 $\mathbf{x}_0$ 的后验方差，计算每坐标精确不可约 CFM 损失地板 $C = \frac{1}{2}\mathbb{E}_{t, \mathbf{x}_t}\big[\operatorname{Var}(\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \mathbf{x}_t)\big]$：

@!mdl-flow-matching-transport-example-two-moons-2

- **总目标方差的将近 70% 是地板：** 因为独立直线段在两个月与 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ 之间大量交叉，$C \approx 1.37$，在每坐标总目标二阶矩 $2.00$ 中是不可约的交叉不一致。
:::

::: {.slide title="在独立对上训练整流流（Training Rectified Flow on Independent Pairs）"}
[到达交叉平台]{.kicker}

用 Adam 与余弦学习率衰减，在 $10{,}000$ 个各 $2{,}048$ 个独立 $(\mathbf{x}_0, \boldsymbol{\epsilon})$ 对的小批量上，训练一个两隐藏层 `tanh` MLP（每层 256 个单元）：

@!mdl-flow-matching-transport-example-two-moons-1

- **为什么 $1.4$ 的损失是好拟合：** 由 CFM 定理，$\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) + C$。网络的终点损失 $\approx 1.40$ 只比总体地板 $C \approx 1.37$ 高百分之几，意味着每坐标 $\mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) \approx 0.03$。
:::

::: {.slide title="双月上采样质量对照 Euler 步（Sampling Quality vs. Euler Steps on Two Moons）"}
[离散化对照场误差]{.kicker}

在 $2{,}048$ 个噪声点上，跨 $K \in \{1, 2, 4, 8, 16, 32, 64\}$ 个 Euler 步，把训练好的速度场 $\mathbf{u}_{\boldsymbol{\theta}}(\mathbf{x}, t)$ 从 $t = 1$ 向后积到 $t = 0$：

@!score-matching-diffusion-flow-steps-quality

- **一步塌缩（$K = 1$，$\mathcal{E}^2 \approx 0.7$）：** 映照朝数据均值 $\mathbf{0}$ 的理论塌缩。
- **曲率惩罚（$K = 16\text{–}32$，$\mathcal{E}^2 \le 0.01$）：** 跟随独立配对诱导的弯曲轨迹，每个样本需要 16–32 次网络求值。
:::

::: {.slide title="在双月上可视化 1、2、8 与 32 步 Euler（Visualizing 1, 2, 8, and 32 Euler Steps on Two Moons）"}
[求解器误差对照网络误差]{.kicker}

跨步数画出生成的点云，把求解器的离散化误差与网络的逼近误差分开：

@!score-matching-diffusion-flow-cfm-panels

::: {.d2l-note}
把步数从 $K = 1$ 增到 $K = 8$，把均值团展开成两个新月，并且 $K = 32$ 清掉散落在它们之间的大部分点（去掉 Euler 截断误差）。$K = 32$ 时略厚的新月以及留下的几个散点不随更多步消失：它们来自地板 $C$ 之上约 $0.03$ 的超额回归损失。
:::
:::

::: {.slide title="Reflow：用模型重新配对拉直流（Reflow: Straightening Flows by Model Re-Pairing）"}
[整流流重新配对]{.kicker}

::: {.cols .vc}
::: {.col}
**Reflow** 从噪声 $\mathbf{Z}_1 = \mathbf{X}_1 \sim p_1$ 把训练好的常微分方程积到 $t = 0$，得到确定性对 $(\mathbf{Z}_0, \mathbf{Z}_1)$，并在它们的直线弦上重新训练：

$$\mathbb{E}\!\left[\|\mathbf{Z}_1 - \mathbf{Z}_0\|^2\right] \le \mathbb{E}\!\left[\|\mathbf{X}_1 - \mathbf{X}_0\|^2\right] - C$$

- **边缘保持与代价下降：** 对时间以及对后验 $\mathbb{E}[\mathbf{X}_1 - \mathbf{X}_0 \mid \mathbf{X}_t]$ 应用 Jensen 不等式，保证更低的凸传输代价并消除线段交叉（$C \to 0$）。
:::

::: {.col .fig}
@fig:ch38-dyn-reflow-jensen-straightening
:::
:::
:::

::: {.slide title="一轮 Reflow 把损失从 1.4 降到 0.001 以下（One Reflow Round Drops the Loss From 1.4 to Below 0.001）"}
[消除线段交叉]{.kicker}

把第一个网络积分 $32$ 个 Euler 步，生成 $8{,}192$ 个耦合对 $(\hat{\mathbf{x}}_0(\boldsymbol{\epsilon}), \boldsymbol{\epsilon})$，并在这些重新配对的终点上重新训练完全相同的架构：

@!mdl-score-matching-diffusion-flow-one-reflow-round-measured

- **交叉地板消失：** 因为确定性常微分方程流的轨迹永不相交，把 $\boldsymbol{\epsilon}$ 连到 $\hat{\mathbf{x}}_0(\boldsymbol{\epsilon})$ 的直线弦在时空中几乎从不交叉，把训练损失地板从 $1.37$ 塌到 $0.001$ 以下。
:::

::: {.slide title="一轮 Reflow 之后，1 步匹配 32 步（After One Reflow Round, 1 Step Matches 32 Steps）"}
[在双月上测量 Reflow]{.kicker}

跨 $K \in \{1, 2, 32\}$ 个 Euler 步以及对位移代价，比较原来的与 Reflow 后的网络：

@!mdl-flow-matching-transport-reflow-1

- **测试时 32 倍加速：** Reflow 后网络的**单独一步 Euler** 达到与原来模型 $32$ 步相同的平方能量距离（$\le 0.002$，度量的分辨率），同时均方对长度下降约 $13\times$（$\approx 4.0 \to \approx 0.3$，远低于理论界 $4.00 - 2.75 = 1.25$）。
:::

::: {.slide title="用弦偏差测量轨迹直度（Measuring Trajectory Straightness via Chord Deviation）"}
[几何拉直]{.kicker}

$32$ 步常微分方程轨迹离连接它们噪声起点 $\mathbf{Z}_1$ 与生成数据终点 $\mathbf{Z}_0$ 的直线段（弦）游荡多远？

@!mdl-flow-matching-transport-reflow-2

- **轨迹直约 50 倍：** 原来的轨迹先朝原点 $\mathbf{0}$ 向内弯，再转向月（平均弦偏差 $0.25$），而 Reflow 后的轨迹沿几乎直线走（平均弦偏差 $\approx 0.005$）。
:::

::: {.slide title="最优传输、Wasserstein 距离与旋转（Optimal Transport, Wasserstein Distance, & Rotations）"}
[静态对照动态耦合]{.kicker}

**耦合** $\pi \in \Pi(p_0, p_1)$ 是具有边缘 $p_0$ 与 $p_1$ 的联合分布，并且平方 **2-Wasserstein 距离**是所有耦合上的最小均方位移：

$$W_2^2(p_0, p_1) = \min_{\pi \in \Pi(p_0, p_1)} \mathbb{E}_{(\mathbf{x}_0, \mathbf{x}_1) \sim \pi}\!\left[\|\mathbf{x}_1 - \mathbf{x}_0\|^2\right]$$

![](../img/mdl-dyn-couplings-energy.svg)

- **一维单调排序对照二维四分之一转旋转木马：** 在一维，无交叉保序足以最优（对 $m=0, s=2$，$W_2^2(\mathcal{N}(0, 1), \mathcal{N}(m, s^2)) = m^2 + (s - 1)^2 = 1$，对照独立对的 $5$）。
- **为什么在 $\mathbb{R}^d$（$d \ge 2$）无交叉不够：** 把 $\mathbf{x}_0 \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 与它的 $90^\circ$ 旋转 $\mathbf{R}\mathbf{x}_0$ 配对，产生**永不交叉**的直线段 $((1-t)\mathbf{I} + t\mathbf{R})\mathbf{x}_0$（$C = 0$，Reflow 的不动点），然而当 $W_2^2 = 0$ 时代价为 $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4$。由 **Brenier 定理**，最优映射必须是凸函数的梯度 $\nabla\psi$（对称雅可比矩阵），而 $\mathbf{R} \ne \mathbf{R}^\top$ 有旋度。
:::

::: {.slide title="定理：动态最优传输（Benamou–Brenier）（Theorem: Dynamic Optimal Transport (Benamou–Brenier)）"}
[动能下界]{.kicker}

静态 Wasserstein 距离 $W_2^2(p_0, p_1)$ 怎样与流匹配所学的连续速度场 $\mathbf{u}_t(\mathbf{x})$ 相关？

::: {.d2l-note .rule}
**定理（Benamou–Brenier，2000）：** 在所有求解从 $p_0$ 到 $p_1$ 的连续性方程 $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ 的可容许对 $(p_t, \mathbf{u}_t)$ 上，最小**动能**等于 $W_2^2(p_0, p_1)$：
$$W_2^2(p_0, p_1) = \min_{(p_t, \mathbf{u}_t)} \int_0^1 \int_{\mathbb{R}^d} \|\mathbf{u}_t(\mathbf{x})\|^2\,p_t(\mathbf{x})\,d\mathbf{x}\,dt$$
并且由把最优 Brenier 耦合 $\pi^\star$ 的每一对 $(\mathbf{x}_0, \mathbf{x}_1)$ 沿直线以恒定速度移动达到（$C = 0$，一步 Euler 精确）。
:::

@!mdl-flow-matching-transport-couplings-and-the-wasserstein-distance
:::

::: {.slide title="相等预算下求解器阶对照时间网格放置（Solver Order vs. Time-Grid Placement at Equal Budget）"}
[PF-ODE 上的 Euler 对照 Heun]{.kicker}

在 $10$ 到 $80$ 次函数求值（NFE）的紧预算上，从弯曲的概率流常微分方程采样时，二阶 **Heun**（每步 $2$ NFE）总是胜过一阶 **Euler**（每步 $1$ NFE）吗？

::: {.cols .vc}
::: {.col}
@!score-matching-diffusion-flow-euler-vs-heun[out=1]

- **网格敏感性：** 在**均匀网格**上，Euler 在 10 与 20 NFE 胜过 Heun。在朝数据端 $t = 0$ 拥挤的**平方网格** $t_k = (1 - k/K)^2$ 上，Heun 在每一个预算都赢，并把 10-NFE 误差降到约 $0.034$。
:::

::: {.col .fig}
@!score-matching-diffusion-flow-euler-vs-heun[out=2]
:::
:::
:::

::: {.slide title="均匀网格上 Euler 为什么领先：误差相消（Why Euler Leads on Uniform Grids: Error Cancellation）" layout="tall-output"}
[诊断步误差]{.kicker}

把终点误差分解成带到 $t = 0$ 的带符号步贡献 $c_k$，显示网格放置怎样与求解器阶相互作用：

::: {.cols .vc}
::: {.col}
@!mdl-flow-matching-transport-solver-order-at-equal-cost-1
:::

::: {.col}
- **大部分运动来得晚：** 路径在 $t = 0.5$ 以下走过长度的 $>90\%$；在 $t = 1$ 附近律几乎是 $\mathcal{N}(0, 1)$，因此均匀步把 NFE 预算的一半花在 $t = 0.5$ 以上、行程的 $<10\%$ 上。
- **偶然的符号相消：** Euler 的绝对步误差 $\sum_k |c_k|$ 在两个网格上都大约是 Heun 的 $2\times$ 或更多，然而相反符号在均匀网格上相消 $88\%$（幸存份额 $0.12$）。把步挤在 $t = 0$ 附近让 Heun 的 $O(h^2)$ 精度占主导。
:::
:::
:::

::: {.slide title="概念检查：流匹配、Reflow 与传输（Concept Check: Flow Matching, Reflow, and Transport）"}
[概念检查]{.kicker}

检验你对条件流匹配、Reflow 与最优传输的掌握：

1. **独立配对下的一步 Euler：** 对 $\mathbb{R}^d$ 中均值为 $\boldsymbol{\mu} = (3, -1)$ 的数据集，沿 $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$ 与 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 独立配对，用精确边缘速度 $\mathbf{u}_1(\mathbf{x})$ 从 $t = 1$ 到 $t = 0$ 的单独一步 Euler 把每一个噪声点送到哪里？
2. **一维 Reflow 最优性：** 在一维数据 $p_0$ 与高斯噪声 $p_1$ 上，为什么**一轮**精确 Reflow 总是到达精确的 $W_2$-最优传输耦合，损失地板 $C = 0$？
3. **Reflow 的二维不动点：** 给出 $p_0 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 与 $p_1 = \mathcal{N}(\mathbf{0}, \mathbf{I})$ 之间一个二维耦合的例子，其直线段永不相交（$C = 0$，因此 Reflow 不改变它），尽管它的传输代价严格大于 $W_2^2(p_0, p_1) = 0$。
:::

::: {.slide title="概念检查：流匹配、Reflow 与传输（续）（Concept Check: Flow Matching, Reflow, and Transport (cont.)）"}
[概念检查]{.kicker}

::: {.d2l-note}
**答案：**

1. 在 $t = 1$，$\mathbf{u}_1(\mathbf{x}) = \mathbb{E}[\boldsymbol{\epsilon} - \mathbf{x}_0 \mid \boldsymbol{\epsilon} = \mathbf{x}] = \mathbf{x} - \mathbb{E}[\mathbf{x}_0] = \mathbf{x} - \boldsymbol{\mu}$。一步 Euler $\mathbf{x} - 1 \cdot \mathbf{u}_1(\mathbf{x}) = \boldsymbol{\mu} = (3, -1)$ 把每一个点塌到数据均值上。
2. 在一维，Lipschitz 常微分方程的轨迹不能交叉，因此流映射 $\Phi_{1 \to 0}$ 严格递增（单调）。在一维，唯一的单调映射是分位数排序耦合，它是一个凸函数的梯度，并且极小化每一个凸传输代价（$W_2^2$）。
3. $90^\circ$ 旋转配对 $\mathbf{x}_1 = \mathbf{R}\mathbf{x}_0$，其中 $\mathbf{R} = \left(\begin{smallmatrix}0 & -1 \\ 1 & 0\end{smallmatrix}\right)$：矩阵 $(1-t)\mathbf{I} + t\mathbf{R}$ 对所有 $t \in [0, 1]$ 可逆（特征值 $(1-t) \pm \mathrm{i}t \ne 0$），因此线段永不相交（$C = 0$），然而 $\mathbb{E}\|\mathbf{R}\mathbf{x}_0 - \mathbf{x}_0\|^2 = 4 > W_2^2 = 0$。
:::
:::

::: {.slide title="小结：流匹配、Reflow 与最优传输（Summary: Flow Matching, Reflow, and Optimal Transport）"}
[要点]{.kicker}

| 概念 / 定理 | 数学形式 | 生成建模与系统角色 |
| :--- | :--- | :--- |
| **边缘速度** | $\mathbf{u}_t(\mathbf{x}) = \mathbb{E}\big[\mathbf{u}_t(\mathbf{x} \mid \mathbf{z}) \mid \mathbf{x}_t = \mathbf{x}\big]$ | 逐样本速度的后验均值满足 $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$ |
| **CFM 定理** | $\mathcal{L}_{\text{CFM}}(\boldsymbol{\theta}) = \mathcal{L}_{\text{FM}}(\boldsymbol{\theta}) + C$ | 用无模拟最小二乘训练 $\mathbf{u}_{\boldsymbol{\theta}}$；地板 $C$ 测量路径交叉 |
| **得分–速度恒等式** | $\mathbf{u}_t(\mathbf{x}) = \frac{\dot{\alpha}_t}{\alpha_t}\mathbf{x} - (\sigma_t\dot{\sigma}_t - \sigma_t^2\frac{\dot{\alpha}_t}{\alpha_t})\nabla\log p_t$ | 无需重新训练，把任何扩散噪声/得分预测器变成流速度 |
| **整流流与 Reflow** | $\mathbf{x}_t = (1-t)\mathbf{x}_0 + t\boldsymbol{\epsilon}$，重新配对 $(\mathbf{Z}_0, \mathbf{Z}_1)$ | 消除交叉（$C \to 0$），降低代价 $\mathbb{E}\,c(\mathbf{Z}_1 - \mathbf{Z}_0)$，使一步 Euler 生成成为可能 |
| **Benamou–Brenier 定理** | $W_2^2(p_0, p_1) = \min_{(p_t, \mathbf{u}_t)} \int_0^1 \mathbb{E}_{p_t}\|\mathbf{u}_t\|^2\,dt$ | 最小动能等于 $W_2^2$，由直线恒速 Brenier 映射达到 |
:::
