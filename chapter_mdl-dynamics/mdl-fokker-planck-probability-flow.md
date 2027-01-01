# Fokker–Planck 方程与概率流（The Fokker–Planck Equation and Probability Flow）
:label:`sec_mdl-fokker-planck-probability-flow`

上一节模拟了 Ornstein–Uhlenbeck 过程，即随机微分方程（stochastic differential equation, SDE）$dX=-X\,dt+\sqrt2\,dW$，它把粒子拉向原点，同时用噪声踢它。每一次运行都抽出不同的路径，没有一条路径可以预测。然而有东西从一次运行到下一次重复。从 $x=2$ 出发十万个粒子，在时刻 $t=0.5$ 看它们的直方图（histogram）：每一次运行都是同一条钟形曲线，中心靠近 $1.21$，标准差（standard deviation）靠近 $0.80$。路径的随机性被平均掉，云的密度（density）以确定性方式移动。哪一个方程移动它？

Adriaan Fokker 与 Max Planck 为感受稳定力与随机踢的粒子写下那个方程 :cite:`Fokker.1914,Planck.1917`，Andrey Kolmogorov 表明它支配每一个扩散的密度 :cite:`Kolmogorov.1931`。它有两项：漂移（drift）携带密度前进，噪声把它抹平。抹平也可以写成输运（transport），一条把概率从密度高处移向密度低处的流。在密度的层次上看，噪声表现得像确定性速度。

这对生成模型要紧。扩散模型（diffusion model）通过把加噪过程倒着跑来生成数据。没有任何映射把一条含噪路径的终点带回它的起点，因为许多起点导致同一个终点。但我们知道整团云的密度如何改变，并且我们可以建造密度朝另一方向改变的过程。一个是常微分方程（ordinary differential equation, ODE），通过用向外的流替换噪声得到；它的粒子在每一时刻都与随机过程有相同的直方图。另一个再次是随机过程，它把噪声变成数据。在二者中，漂移与噪声的量由我们选择。有一个量不是：对数密度在每一点、每一时刻增加的方向。

我们在 Ornstein–Uhlenbeck 过程以及一个双模态“数据”密度上核对每一步，对后者那个方向有闭式（closed form）。对真实数据它是未知的，这是我们留下未决的问题。若推导淡去，三个显示应当留下：Fokker–Planck 方程（Fokker–Planck equation）:eqref:`eq_mdl-dyn-fokker-planck`，把它的抹平项变成输运的恒等式 :eqref:`eq_mdl-dyn-diffusion-as-transport`，以及逆向过程族 :eqref:`eq_mdl-dyn-reverse-family`。熟悉散度定理（divergence theorem）的读者可以跳过 :numref:`sec_mdl-dyn-vector-calculus`，而末尾的似然（likelihood）公式与偏差计算可以等到第二遍阅读。

```{.python .input #fokker-planck-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #fokker-planck-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #fokker-planck-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #fokker-planck-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 从路径到密度（From Paths to Densities）
:label:`sec_mdl-paths-to-densities`

### 路径与边缘（Paths and Marginals）

本节每一个随机微分方程都是

$$
d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W},
$$

带有漂移 $\mathbf{f} : \mathbb{R}^d \times [0, T] \to \mathbb{R}^d$、标量噪声幅度 $g(t)$、$d$ 维布朗运动（Brownian motion）$\mathbf W$，以及随机起点 $\mathbf{X}_0 \sim p_0$。在短步上，粒子移动 $\mathbf f\,dt$，加上每一个坐标里方差为 $g^2\,dt$ 的独立高斯踢。

布朗运动的一次实现产生一条路径 $\mathbf{X}_t$，每一次运行都不同。本节的对象反而是随机变量 $\mathbf{X}_t$ 的密度 $p_t(\mathbf{x})$，叫做**时间边缘**（time-marginal）。它对两个随机性来源取平均，即 $\mathbf{X}_0$ 的抽取与途中的噪声，而这一平均使它成为确定性的。

我们的运行过程是 :numref:`sec_mdl-ornstein-uhlenbeck` 的 Ornstein–Uhlenbeck（OU）过程，$dX = -\theta X\,dt + g\,dW$。从点 $X_0 = x_0$ 出发，它的边缘是高斯核，我们写成

$$
X_t \sim \mathcal{N}\big(\alpha_t x_0,\; \sigma_t^2\big),
\qquad \alpha_t = e^{-\theta t},\quad
\sigma_t^2 = \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right).
$$
:eqlabel:`eq_mdl-dyn-ou-marginal`

全程取 $\theta = 1$ 与 $g = \sqrt{2}$，因此方差饱和在 $g^2/(2\theta)=1$，平稳（stationary）律是 $\mathcal{N}(0, 1)$。漂移移动云的中心，噪声使它变宽；Fokker–Planck 方程将把这两种作用变成作用在 $p_t$ 上的算子。

### 模拟的边缘（Simulated Marginals）

随机微分方程一节把这样一团云的矩与核比较。这里我们看整个直方图：$100{,}000$ 个粒子从 $x_0 = 2$ 出发，以大小 $\Delta t = 0.002$ 的 Euler–Maruyama 步移动（:numref:`sec_mdl-euler-maruyama`），并在 $t=0.1$、$0.5$ 与 $2$ 把云对照它的精确高斯密度画出。

```{.python .input #fokker-planck-cloud-marginals}
theta, g = 1.0, np.sqrt(2.0)            # OU: dX = -theta X dt + g dW

def ou_mean_var(x0, t, theta=theta, g=g):
    """Mean and variance of X_t started at x0: N(alpha_t x0, sigma_t^2)."""
    alpha = np.exp(-theta * t)
    return alpha * x0, g**2 / (2 * theta) * (1 - alpha**2)

rng = np.random.default_rng()
n, dt, snap_at = 100_000, 0.002, {50: 0.1, 250: 0.5, 1000: 2.0}  # step -> t
x, snaps = np.full(n, 2.0), {}          # every particle starts at x0 = 2
for k in range(1, max(snap_at) + 1):    # Euler--Maruyama
    x += -theta * x * dt + g * np.sqrt(dt) * rng.standard_normal(n)
    if k in snap_at:
        snaps[snap_at[k]] = x.copy()

grid = np.linspace(-3.5, 4.5, 400)
d2l.set_figsize((6, 2.5))
for (t, cloud), c in zip(snaps.items(), ('C0', 'C1', 'C2')):
    m, v = ou_mean_var(2.0, t)
    d2l.plt.hist(cloud, bins=80, density=True, alpha=0.35, color=c)
    d2l.plt.plot(grid, np.exp(-(grid - m)**2 / (2 * v)) / np.sqrt(2 * np.pi * v),
                 color=c, label=f't = {t}')
d2l.plt.xlabel('x'); d2l.plt.ylabel('density'); d2l.plt.legend();
```

在三个时刻的每一个，直方图都落在它的曲线上。由 :eqref:`eq_mdl-dyn-ou-marginal`，曲线的均值是 $2e^{-t}$，标准差是 $\sqrt{1-e^{-2t}}$；它们由公式画出，而不是拟合到云上。在 $t = 2$，均值仍是 $2e^{-2}\approx0.27$，离平稳的 $\mathcal{N}(0, 1)$ 大约四分之一个标准差：忘记一个起点需要时间。这是一次运行，但它所匹配的三条曲线不含随机性。第二次运行会在每一条路径上不同，并匹配同样的曲线。是时候找出移动它们的方程了。

## Fokker–Planck 方程（The Fokker–Planck Equation）
:label:`sec_mdl-fokker-planck`

路径不能对时间求导，但 $\mathbf X_t$ 的光滑函数在所有路径上的平均可以。把关于平均的陈述变成关于密度的陈述，需要把导数从函数移到密度上，而这需要关于 $\mathbb R^d$ 中场的三个事实。

### 散度、拉普拉斯算子与分部积分（Divergence, Laplacian, and Integration by Parts）
:label:`sec_mdl-dyn-vector-calculus`

三者都由 :numref:`sec_mdl-multivariable_calculus` 的梯度建成，并且每一个都有我们会再次需要的物理意义。设 $\mathbf{u} : \mathbb{R}^d \to \mathbb{R}^d$ 是光滑向量场（vector field），我们把它想象成流体的速度，并设 $\psi : \mathbb{R}^d \to \mathbb{R}$ 是光滑标量场。

**散度（divergence）。** 我们想知道单位时间有多少流体离开一个小盒子。$\mathbf u$ 的**散度**是标量场

$$
\nabla \cdot \mathbf{u} = \sum_{i=1}^d \frac{\partial u_i}{\partial x_i}.
$$
:eqlabel:`eq_mdl-dyn-divergence`

它是流体离开 $\mathbf{x}$ 周围无穷小盒子的净速率，除以盒子的体积：在源处为正，在汇处为负。两个平面场显示范围。扩张场 $\mathbf u=(x_1,x_2)$ 有 $\nabla\cdot\mathbf u=1+1=2$，因此面积为 $A$ 的每一个盒子都以速率 $2A$ 失去流体，无论它坐在哪里。旋转 $\mathbf u=(-x_2,x_1)$ 有 $\nabla\cdot\mathbf u=0+0=0$：流体循环，没有盒子得到或失去任何东西。因此零散度并不意味着零场。:numref:`fig_mdl-dyn-divergence-boxes` 在一个盒子上核对两个陈述。

![作为净流出的散度，在边长 $0.5$、中心在 $(0.6,0.4)$ 的盒子上。每一支绿箭头是场在一条边中点的法向分量，流出时画离那条边，流入时画向那条边。(a) 对 $\mathbf u=(x_1,x_2)$，流体从左边与底边进入，从右边与顶边离开；流出超过流入面积的 $2$ 倍。(b) 对旋转 $\mathbf u=(-x_2,x_1)$，右边与底边的流入等于另外两边的流出。](../img/mdl-dyn-divergence-boxes.svg)
:label:`fig_mdl-dyn-divergence-boxes`

把许多小盒子的流出加起来，消去每一个内部面，留下穿过外边界的通量。这就是**散度定理**（divergence theorem）：对有界区域 $\Omega$，外向单位法向 $\mathbf{n}$，

$$
\int_\Omega \nabla \cdot \mathbf{u}\; d\mathbf{x} = \oint_{\partial\Omega} \mathbf{u} \cdot \mathbf{n}\; dS.
$$
:eqlabel:`eq_mdl-dyn-divergence-theorem`

区域内部的总散度等于穿过其边界的净流出。在一维里它是微积分基本定理，$\int_a^b u'(x)\,dx = u(b) - u(a)$。我们不加证明地使用定理；它在任何多元微积分教材里都被证明。

**拉普拉斯算子（Laplacian）。** 我们想要一个度量，说明函数如何与它的周围比较。**拉普拉斯算子**是梯度的散度（在函数前面，$\Delta$ 是这个算子，而不是像 $\Delta t$ 那样的增量），

$$
\Delta \psi = \nabla \cdot (\nabla \psi) = \sum_{i=1}^d \frac{\partial^2 \psi}{\partial x_i^2}.
$$
:eqlabel:`eq_mdl-dyn-laplacian`

它把点上的 $\psi$ 与它在该点周围半径为 $r$ 的小球面上的平均比较：那个平均是 $\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$，练习 :exref:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging` 证明它。在一维，取 $\psi(x)=x^2$，“球面”是点对 $x\pm r$，平均是 $\frac12\big((x-r)^2+(x+r)^2\big)=x^2+r^2$，而 $\frac{r^2}{2}\psi''=r^2$，因此公式没有余项地成立（在 $x=1$、$r=0.3$，平均是 $1.09$）。因此 $\Delta \psi > 0$ 意味着 $\psi$ 位于它的邻域平均之下。零拉普拉斯算子并不意味着常值函数：$\psi=x_1^2-x_2^2$ 有 $\Delta \psi=2-2=0$，并且等于它在每一个圆上的平均。

**分部积分（integration by parts）。** 这是 :numref:`subsec_mdl-integration-by-parts` 一维规则的 $d$ 维形式，并且它是把导数从一个因子移到另一个因子上的工具。若 $\psi$ 与 $\mathbf{u}$ 光滑，并且 $\psi\,\mathbf u$ 在无穷远处衰减得足够快（在本节，因为 $\psi$ 在有界集之外消失，或因为两个因子都有高斯尾），则

$$
\int \psi\, (\nabla \cdot \mathbf{u})\; d\mathbf{x} = -\int \nabla \psi \cdot \mathbf{u}\; d\mathbf{x}.
$$
:eqlabel:`eq_mdl-dyn-integration-by-parts`

导数从 $\mathbf u$ 移到 $\psi$ 上，符号翻转。

**证明。** 乘积法则给出 $\nabla \cdot (\psi \mathbf{u}) = \nabla \psi \cdot \mathbf{u} + \psi\, \nabla \cdot \mathbf{u}$。把两边在半径为 $R$ 的球上积分，并令 $R \to \infty$。由散度定理，左边是 $\psi\mathbf{u}$ 穿过半径为 $R$ 的球面的通量，在衰减假设下它趋于零。$\blacksquare$

应用两次，先取 $\mathbf{u} = \nabla p$，再交换角色，它把整个拉普拉斯算子移过积分号，两个符号相消：$\int \psi\, \Delta p = -\int\nabla \psi\cdot\nabla p = \int p\, \Delta \psi$。

### 从 Itô 公式到偏微分方程（From Itô's Lemma to the PDE）

我们现在导出 $p_t$ 的方程。全程假定 $\mathbf f$ 关于 $\mathbf x$ 连续可微、关于 $t$ 连续，$g$ 连续，$p_t$ 光滑且为正，并且关于 $t$ 的导数可以取到积分号下。

想法是通过平均来看云。若 $\phi$ 是光滑凸起，在一个小盒子上等于 $1$、在稍大的盒子之外等于 $0$，则 $\mathbb{E}[\phi(\mathbf{X}_t)]$ 大致是盒子的概率。知道每一个这样的平均如何随时间改变，就决定密度如何改变。因此取任何光滑**测试函数**（test function）$\phi : \mathbb{R}^d \to \mathbb{R}$，它在有界集之外消失。

Itô 公式（Itô's lemma）（:numref:`sec_mdl-ito-lemma`）是随机微分方程路径的链式法则。对 $d\mathbf X=\mathbf f\,dt+\mathbf G\,d\mathbf W$，它给普通链式法则加上二阶项 $\tfrac12\sum_{ij}(\mathbf G\mathbf G^\top)_{ij}\,\partial_i\partial_j\phi$，因为布朗增量的平方 $(dW)^2$ 大小为 $dt$，而不是可以忽略。取 $\mathbf{G} = g(t)\, \mathbf I$，那一项是 $\tfrac12 g^2$ 乘以 $\phi$ 的拉普拉斯算子：

$$
d\phi(\mathbf{X}_t) = \left(\nabla\phi \cdot \mathbf{f} + \tfrac12 g^2 \Delta\phi\right) dt + g\, \nabla\phi \cdot d\mathbf{W}.
$$

函数改变一个漂移部分——链式法则加上拉普拉斯校正——以及一个噪声部分。现在取期望。$g\nabla\phi$ 的 Itô 积分均值为零，因为每一个布朗增量独立于该增量起点处的被积函数（:numref:`sec_mdl-ito-integral`）。噪声部分掉出去：

$$
\frac{d}{dt}\, \mathbb{E}[\phi(\mathbf{X}_t)] = \mathbb{E}\!\left[\nabla\phi \cdot \mathbf{f} + \tfrac12 g^2 \Delta\phi\right].
$$
:eqlabel:`eq_mdl-dyn-expectation-evolution`

$\phi$ 的平均以 Itô 公式所给速率的平均改变。两边都是对边缘密度的积分。写 $\mathbb{E}[\,\cdot\,] = \int (\cdot)\, p_t(\mathbf{x})\, d\mathbf{x}$，并把 $d/dt$ 移到积分下，

$$
\int \phi\; \partial_t p_t\; d\mathbf{x} = \int (\nabla\phi \cdot \mathbf{f})\, p_t\; d\mathbf{x} + \tfrac12 g^2 \int (\Delta\phi)\, p_t\; d\mathbf{x}.
$$

右边的导数仍作用在 $\phi$ 上；我们用分部积分 :eqref:`eq_mdl-dyn-integration-by-parts` 把它们移到 $p_t$ 上。因为 $\phi$ 在有界集之外消失，没有边界项出现，也不需要 $p_t$ 的衰减。漂移项需要一次移动，取 $\psi=\phi$ 与 $\mathbf u=\mathbf fp_t$；扩散项需要两次，它的符号相消：

$$
\int (\nabla\phi\cdot\mathbf f)\,p_t\,d\mathbf x=-\int\phi\,\nabla\cdot(\mathbf f\,p_t)\,d\mathbf x,
\qquad
\int(\Delta\phi)\,p_t\,d\mathbf x=\int\phi\,\Delta p_t\,d\mathbf x.
$$

代入二者给出对 $\phi$ 的一个积分：

$$
\int \phi\, \Big(\partial_t p_t +\nabla \cdot (\mathbf{f}\, p_t) - \tfrac12 g^2 \Delta p_t\Big)\, d\mathbf{x}=0.
$$

这对每一个测试函数 $\phi$ 成立。括号是连续的，而对每一个凸起积分都为零的连续函数是零（放在它为正处的凸起会给出正积分）。因此括号逐点消失，$p_t$ 求解 **Fokker–Planck 方程**，也叫 *Kolmogorov 前向方程*（Kolmogorov forward equation）：

$$
\partial_t p_t(\mathbf{x}) = -\nabla \cdot \big(\mathbf{f}(\mathbf{x}, t)\, p_t(\mathbf{x})\big) + \tfrac12 g(t)^2\, \Delta p_t(\mathbf{x}).
$$
:eqlabel:`eq_mdl-dyn-fokker-planck`

第一项是漂移的贡献，第二项是噪声的。对矩阵噪声 $\mathbf G\,d\mathbf W$，第二项变成 $\tfrac12\sum_{ij}\partial_i\partial_j(a_{ij}p_t)$，其中 $\mathbf a=\mathbf G\mathbf G^\top$；练习 :exref:`ex_mdl-fokker-planck-probability-flow-state-dependent-noise` 算出改变了什么。:citet:`Risken.1996` 收集了物理学中所用方程的许多变体。

推导只给出一个方向：随机微分方程的边缘求解方程。后来我们需要逆命题：从 $p_0$ 出发的解*就是*边缘，为此方程必须只有一个解。在温和条件下它确实如此，我们所用的每一个漂移都满足：$g>0$，以及关于 $\mathbf x$ 对 $t$ 一致地以某个 Lipschitz 常数（Lipschitz constant）为界的漂移，即关于 $\mathbf x$ 的斜率对所有 $t$ 被一个常数界住。在具有给定初始律的概率密度之中，解于是唯一（:citet:`Bogachev.Krylov.Rockner.ea.2015` 给出精确陈述）。我们不加证明地使用这一唯一性，并在使用处说明。

### 热方程与两项（The Heat Equation and the Two Terms）

关掉漂移。Fokker–Planck 方程于是是**热方程**（heat equation），

$$
\mathbf{f} = \mathbf{0} : \qquad \partial_t p_t = \tfrac12 g^2\, \Delta p_t.
$$
:eqlabel:`eq_mdl-dyn-heat-equation`

密度在它位于邻域平均之下的地方上升。在任何一般陈述之前，我们在一点核对它。取 $g=1$、$d=1$ 与 $p_t=\mathcal N(0,t)$，即从 $0$ 出发的布朗运动的律。取 $p=e^{-x^2/(2t)}/\sqrt{2\pi t}$，直接求导给出 $\partial_tp=p\,\big(\tfrac{x^2}{2t^2}-\tfrac1{2t}\big)$ 与 $\partial_{xx}p=p\,\big(\tfrac{x^2}{t^2}-\tfrac1t\big)$。在 $x=0$、$t=1$：$p=0.399$，$\partial_tp=-0.1995$，以及 $\tfrac12\partial_{xx}p=-0.1995$。峰以拉普拉斯算子所预测的速率下沉。

更一般地，当方差按 $v_t=v_0+g^2t$（对常数 $g$）增长，或当 $g$ 随时间变化时按 $v_t=v_0+\int_0^tg(\tau)^2\,d\tau$ 增长，高斯 $\mathcal N(\mathbf m,v_t\mathbf I)$ 求解热方程。这就是布朗运动的 $\textrm{Var}(W_t)=t$ 律。只有噪声是 :numref:`sec_mdl-why-randomness` 的*方差爆炸*族，扩散模型用增长的 $g(t)$ 使用它。

现在读 :eqref:`eq_mdl-dyn-fokker-planck` 的两项。第一项 $-\nabla \cdot (\mathbf{f} p)$ 是*平流*（advection）：凡是漂移从一个小盒子带出的质量多于带入的，它就去掉密度。第二项 $\tfrac12 g^2 \Delta p$ 是*扩散*（diffusion）：它在密度位于邻域平均之下处升高密度，在位于之上处降低密度。它是 Itô 的 $(dW)^2 = dt$ 校正，在密度的层次上看见。

### OU 方程的高斯解（Gaussian Solutions of the OU Equation）

对 OU 过程我们以闭式知道答案，这使我们能在一整族解上检验方程。在一维取 $f(x) = -\theta x$，:eqref:`eq_mdl-dyn-fokker-planck` 读作

$$
\partial_t p = \theta\, \partial_x (x\, p) + \tfrac12 g^2\, \partial_{xx} p.
$$

偏微分方程（partial differential equation）的未知量是整个函数，很少能用手找到它。这里我们幸运。结果是，对高斯，方程塌缩成两个常微分方程，一个关于均值，一个关于方差。

**命题（OU 方程的高斯解）。** *设 $p(x, t) = \mathcal{N}(x; m(t), v(t))$ 是均值 $m(t)$ 与方差 $v(t) > 0$ 可微的高斯密度。则 $p$ 求解 OU 的 Fokker–Planck 方程，当且仅当*

$$
\dot{m} = -\theta m, \qquad \dot{v} = g^2 - 2\theta v.
$$
:eqlabel:`eq_mdl-dyn-moment-odes`

**证明。** 对高斯，$\partial_x p = -\frac{x - m}{v}\, p$。直接求导把偏微分方程的每一边变成 $p$ 乘以 $(x - m)$ 的二次多项式：

$$
\partial_t p = p \left[\frac{\dot m}{v}(x - m) + \frac{\dot v}{2v^2}\big((x - m)^2 - v\big)\right],
$$

而在漂移项里写 $x = (x - m) + m$，

$$
\theta\, \partial_x(x p) + \tfrac{g^2}{2} \partial_{xx} p = p \left[-\frac{\theta m}{v}(x - m) + \Big(\frac{g^2}{2v^2} - \frac{\theta}{v}\Big)\big((x - m)^2 - v\big)\right].
$$

函数 $1, (x - m), (x - m)^2$ 线性无关，因此两边对所有 $x$ 一致，仅当系数匹配：从线性项得 $\dot{m} = -\theta m$，从二次项得 $\dot{v} = g^2 - 2\theta v$（常数项重复后者）。$\blacksquare$

均值衰减，方差向 $g^2/(2\theta)$ 弛豫。从 $m(0)=m_0$、$v(0)=v_0$ 求解两个常微分方程给出

$$
m(t)=m_0e^{-\theta t},\qquad v(t)=v_0e^{-2\theta t}+\frac{g^2}{2\theta}\big(1-e^{-2\theta t}\big).
$$

对点起点 $v_0=0$，这在每一个 $t>0$ 都是核 :eqref:`eq_mdl-dyn-ou-marginal`，因此 :numref:`sec_mdl-ornstein-uhlenbeck` 的转移密度求解 Fokker–Planck 方程。

不动点 $\dot m = \dot v = 0$ 是 $m = 0$、$v = g^2/(2\theta)$：平稳高斯是偏微分方程的稳态 $\partial_t p = 0$（练习 :exref:`ex_mdl-fokker-planck-probability-flow-stationary-density` 不假定高斯形式而导出它）。令 $\theta = 0$ 恢复热方程的 $\dot v = g^2$。

幸运有原因，也有极限。漂移是线性的，因此高斯保持高斯，它的前两阶矩形成封闭系统。对同一练习的双阱（double-well）漂移 $f(x)=x-x^3$，$\mathbb{E}[X^2]$ 的方程含有 $\mathbb{E}[X^4]$，$\mathbb{E}[X^4]$ 的方程含有 $\mathbb{E}[X^6]$，链条永不闭合。

### 线性与混合（Linearity and Mixtures）

真实数据也不是高斯，因此我们需要一个结构更多、仍能以闭式跟随的密度。在线性漂移下，高斯混合（Gaussian mixture）是这样一个。我们的运行“数据”密度是

$$
p_0=\tfrac12\,\mathcal N(-2,\,0.25)+\tfrac12\,\mathcal N(2,\,0.25),
$$

两个分离良好、标准差为 $0.5$ 的模态。从 $p_0$ 的一次抽取选出一个分量 $\mathcal N(\mu_k,v_k)$，再从它抽出一点。由核 :eqref:`eq_mdl-dyn-ou-marginal`，$X_t$ 是 $\alpha_tX_0$ 加上独立的 $\mathcal N(0,\sigma_t^2)$ 变量。给定分量，它因此是两个独立高斯之和，均值为 $\alpha_t\mu_k$、方差为 $\alpha_t^2v_k+\sigma_t^2$，而对分量取平均给出边缘：演化后分量的混合。取 $\theta=1$、$g=\sqrt2$，它是 $\mathcal N\big(\pm2e^{-t},\,1-0.75\,e^{-2t}\big)$ 的混合，在每一时刻都有闭式。

同一事实可以从 Fokker–Planck 方程读出，它关于 $p$ 线性。解的混合 $w_1p^{(1)}_t+w_2p^{(2)}_t$ 因此是解，并且由 :eqref:`eq_mdl-dyn-fokker-planck` 之后所述的唯一性，它是混合起点的边缘。在 OU 下，每一个高斯分量各自跟随矩常微分方程 :eqref:`eq_mdl-dyn-moment-odes`。

从这里起每一个实验都用这个边缘，因此我们一次定义它，连同它的累积分布函数（cumulative distribution function）与一个采样器（sampler）。参数是显式自变量，因此练习可以改变它们。

```{.python .input #fokker-planck-mixture-setup}
ws, mus, v0s = np.array([0.5, 0.5]), np.array([-2.0, 2.0]), np.array([0.25, 0.25])
erf = np.vectorize(math.erf)            # the error function, on arrays

def mixture_params(t, mus=mus, v0s=v0s, theta=theta, g=g):
    """Means and variances of the OU-evolved components (moment ODEs)."""
    alpha = np.exp(-theta * t)
    return alpha * mus, alpha**2 * v0s + g**2 / (2 * theta) * (1 - alpha**2)

def gauss(x, m, v):
    return np.exp(-(x - m)**2 / (2 * v)) / np.sqrt(2 * np.pi * v)

def p_t(x, t, ws=ws, mus=mus, v0s=v0s):
    """Exact marginal density of the mixture at time t."""
    m, v = mixture_params(t, mus, v0s)
    return sum(w * gauss(x, mk, vk) for w, mk, vk in zip(ws, m, v))

def mixture_cdf(x, t, ws=ws, mus=mus, v0s=v0s):
    m, v = mixture_params(t, mus, v0s)
    return sum(w * 0.5 * (1 + erf((x - mk) / np.sqrt(2 * vk)))
               for w, mk, vk in zip(ws, m, v))

def sample_p0(n, rng, ws=ws, mus=mus, v0s=v0s):
    k = rng.choice(len(ws), size=n, p=ws)   # component of each draw
    return mus[k] + np.sqrt(v0s[k]) * rng.standard_normal(n)
```

闭式写进代码之后，我们可以直接把它放进偏微分方程。两边都在 $t=0.25$、$1$ 与 $3$ 的网格上求值，$\partial_t$ 用时间上的中心差分，$x$ 导数用 `np.gradient`。有限差分即使对精确解也留下残差，因此单元格用两个网格，第二个细一倍：这些二阶模板的截断误差必须下降四倍。

```{.python .input #fokker-planck-ou-residual}
def fp_residual(t, points, eps=1e-5):
    """Largest Fokker--Planck residual on a grid of `points`, and max|dp/dt|."""
    xs = np.linspace(-5.0, 5.0, points)
    dx = xs[1] - xs[0]
    dpdt = (p_t(xs, t + eps) - p_t(xs, t - eps)) / (2 * eps)
    p = p_t(xs, t)
    rhs = (np.gradient(theta * xs * p, dx)                 # -d/dx(f p)
           + 0.5 * g**2 * np.gradient(np.gradient(p, dx), dx))
    res = (dpdt - rhs)[5:-5]            # trim the one-sided edge stencils
    return np.abs(res).max(), np.abs(dpdt).max()

for t in (0.25, 1.0, 3.0):
    (r1, dpdt), (r2, _) = fp_residual(t, 4001), fp_residual(t, 8001)
    print(f't={t}: max|dp/dt| = {dpdt:.1e}; max|residual| at 4001, 8001 points: '
          f'{r1:.1e}, {r2:.1e} (ratio {r1 / r2:.1f})')
```

残差在每一个时刻都比 $\partial_tp$ 低三到五个数量级（在 $t=0.25$ 是 $4\times10^{-6}$ 对照 $0.44$；在 $t=3$ 密度几乎不动，$10^{-6}$ 对照 $3\times10^{-3}$），并且更细的网格在三个时刻都把它除以四。剩下的是截断误差。论证并不需要这一计算；单元格防范后来所有实验所依赖的代码中的失误。

## 得分函数（The Score Function）
:label:`sec_mdl-score-function`

Fokker–Planck 方程的抹平项原来是伪装的输运，而那次输运的速度由一个场建成，即 $\log p_t$ 的梯度。恒等式 $\nabla p=p\,\nabla\log p$ 把它放进拉普拉斯算子（:numref:`sec_mdl-continuity-equation`）。从那里起的每一个构造都需要这个场，因此我们先看它，以混合作为主要例子。

### 定义与几何（Definition and Geometry）

问题是：从点 $\mathbf x$ 出发，哪一个方向最快通向更可能的点。密度 $p_t$ 的**得分**（score）回答它：

$$
\mathbf{s}_t(\mathbf{x}) = \nabla_{\mathbf{x}} \log p_t(\mathbf{x}).
$$
:eqlabel:`eq_mdl-dyn-score-def`

得分是数据空间上的向量场，指向对数密度的上坡。梯度是关于输入 $\mathbf{x}$ 的，而不是模型的参数；:numref:`sec_mdl-fisher-divergence` 引入了这个数据得分，并把它与最大似然的参数得分对照。

$\mathbf s_t$ 的长度是 $\log p_t$ 增加的速率，$\|\nabla p_t\|/p_t$。因此它在密度小但在变的地方大，在尾部以及模态之间的谷里，而不是在密度大的地方。得分在 $p_t$ 的临界点消失：模态、极小值与鞍点，它的导数把它们分开。

先取高斯。对 $p(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, v\mathbf I)$，对数密度是 $-\|\mathbf{x} - \boldsymbol{\mu}\|^2 / (2v) + \textrm{const}$，因此

$$
\nabla \log p(\mathbf{x}) = -\frac{\mathbf{x} - \boldsymbol{\mu}}{v}.
$$
:eqlabel:`eq_mdl-dyn-gaussian-score`

这是 :numref:`sec_mdl-fisher-divergence` 的线性弹簧：它拉向均值，并且对方差更小更硬。取 $\mu=0$、$v=0.25$ 与 $x=1$，它是 $-4$，是单位方差时拉力的四倍。对一般协方差，弹簧是 $-\boldsymbol\Sigma^{-1}(\mathbf{x} - \boldsymbol{\mu})$。:numref:`fig_mdl-dyn-score-field` 显示二维双模态密度的得分场。

![双分量高斯混合的得分 $\mathbf{s}(\mathbf{x})=\nabla\log p(\mathbf{x})$，画在密度等高线上。箭头指向上坡，并在临界点消失；橙点标出两个模态，它们之间的对称点是另一个零，曲率不同。箭头有真实长度 $\|\nabla p\|/p$，在远尾处封顶为 $4$，那里它无界增长；它们在模态与鞍点附近短。](../img/mdl-dyn-score-field.svg)
:label:`fig_mdl-dyn-score-field`

### 高斯混合的得分（The Score of a Gaussian Mixture）

我们的数据密度是混合，因此我们需要它的得分，以一种可以求值并阅读的形式。对 $p(x) = \sum_k w_k\, N_k(x)$，混合权重（mixture weight）$w_k$、分量 $N_k(x)=\mathcal{N}(x; \mu_k, v_k)$，直接对 $\log p$ 求导：

$$
\nabla \log p(x) = \frac{\sum_k w_k \nabla N_k(x)}{\sum_j w_j N_j(x)} = \sum_k r_k(x) \left(-\frac{x - \mu_k}{v_k}\right), \qquad r_k(x) = \frac{w_k N_k(x)}{\sum_j w_j N_j(x)}.
$$
:eqlabel:`eq_mdl-dyn-mixture-score`

混合的得分是分量弹簧的加权平均。权重 $r_k(x)$ 是分量 $k$ 的*责任*（responsibility），即位于 $x$ 的点来自它的后验概率，如 :numref:`sec_mdl-fisher-divergence`。对两个权重相等、均值为 $\pm\mu$、共同方差为 $v_0$ 的分量，责任约化为 $x$ 的逻辑斯谛函数（logistic function），得分有闭式

$$
s_0(x) = \frac{\mu \tanh\!\left(\mu x / v_0\right) - x}{v_0}.
$$
:eqlabel:`eq_mdl-dyn-tanh-score`

在每一个模态附近 $\tanh \to \pm 1$，得分是局部弹簧 $-(x \mp \mu)/v_0$。对运行混合，$\mu=2$ 与 $v_0=0.25$，它是 $s_0(x)=8\tanh(8x)-4x$。在 $x = 0$ 得分消失，第三个临界点，并且它以斜率

$$
s_0'(0)=\frac{\mu^2-v_0}{v_0^2}=60.
$$

从零增长。正斜率意味着 $x=0$ 是密度的极小值，上坡流 $\dot x=s_0(x)$ 的排斥子。混合恰好在 $\mu^2>v_0$ 时有两个模态；对 $\mu^2\le v_0$ 它们合并成一个（练习 :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`）。

在代码里我们用一般公式 :eqref:`eq_mdl-dyn-mixture-score`，对责任用数值稳定的 softmax，因为后来的实验需要每一时刻 $p_t$ 的得分。tanh 形式、零点与斜率 $60$ 用作对实现的核对。

```{.python .input #fokker-planck-mixture-score}
def score_t(x, t, ws=ws, mus=mus, v0s=v0s):
    """Exact score of p_t: responsibility-weighted component springs."""
    m, v = mixture_params(t, mus, v0s)
    logw = np.stack([np.log(w) - 0.5 * np.log(2 * np.pi * vk)
                     - (x - mk)**2 / (2 * vk) for w, mk, vk in zip(ws, m, v)])
    r = np.exp(logw - logw.max(axis=0))
    r /= r.sum(axis=0)                  # responsibilities, a stable softmax
    return sum(rk * -(x - mk) / vk for rk, mk, vk in zip(r, m, v))

gs = np.linspace(-3.5, 3.5, 1400)
mu, v0 = mus[1], v0s[1]
s = score_t(gs, 0.0)
s_tanh = (mu * np.tanh(mu * gs / v0) - gs) / v0
print(f'max|responsibility form - tanh form| = {np.abs(s - s_tanh).max():.1e}')
mid = (gs[:-1] + gs[1:]) / 2
print('score changes sign near', np.round(mid[s[:-1] * s[1:] < 0], 2) + 0.0)
delta = 1e-5                            # centered difference at x = 0
print(f'slope at 0: {(score_t(delta, 0.0) - score_t(-delta, 0.0)) / (2 * delta):.2f}, '
      f'formula (mu^2 - v0) / v0^2 = {(mu**2 - v0) / v0**2:.2f}')
dens = p_t(gs, 0.0)
d2l.plot(gs, [s, dens * np.abs(s).max() / dens.max()], 'x', '',
         legend=['score s(x)', 'density (rescaled)'], figsize=(5.5, 3))
```

核对通过：两个公式吻合到机器精度，零点与斜率在我们算出的地方。图加上的是得分在哪里大：在模态之间的谷里，那里密度几乎为零，但它的对数朝任一模态陡峭爬升，以及在尾部。

## 连续性方程与概率流常微分方程（The Continuity Equation and the Probability-Flow ODE）
:label:`sec_mdl-continuity-equation`

Fokker–Planck 方程描述随机移动的粒子。哪一条定律支配确定性移动的粒子？结果是，一旦噪声被写成速度，两条定律重合。

### 概率守恒（Conservation of Probability）

暂时忘掉噪声。假定每一个粒子跟随速度场（velocity field），$\dot{\mathbf{x}} = \mathbf{u}(\mathbf{x}, t)$。它们的密度 $q_t$ 服从什么偏微分方程？概率既不被创造也不被毁灭，因此固定区域 $\Omega$ 内部的质量只能通过流过它的边界而改变。粒子以密度乘以速度的速率穿过边界的一小块。我们把这一通量密度叫做**概率流密度**（probability current），$\mathbf j=q\,\mathbf u$：在每一点，它给出概率穿过放在那里的曲面、每单位面积的速率。区域的质量平衡是

$$
\frac{d}{dt} \int_\Omega q_t\; d\mathbf{x} = -\oint_{\partial\Omega} \mathbf j \cdot \mathbf{n}\; dS = -\int_\Omega \nabla \cdot (q_t \mathbf{u})\; d\mathbf{x},
$$
:eqlabel:`eq_mdl-dyn-mass-balance`

其中散度定理 :eqref:`eq_mdl-dyn-divergence-theorem` 把边界通量变成体积积分。内部质量以净流出的负值改变。由于 $\Omega$ 任意，被积函数逐点一致，这给出**连续性方程**（continuity equation）：

$$
\partial_t q_t + \nabla \cdot (q_t\, \mathbf{u}) = 0.
$$
:eqlabel:`eq_mdl-dyn-continuity`

一点的密度以流密度在那里发散的速率下降。在一维，平衡读作 $\partial_t \int_a^b q\,dx = j(a) - j(b)$：在 $a$ 流入的减去在 $b$ 流出的。:numref:`fig_mdl-dyn-fokker-planck-flux` 画出它。

![作为通量平衡的连续性方程。这里速度是常数漂移 $f$，密度写作 $p$：密度 $p(x)$（蓝）被 $f$ 携带，给出概率流密度 $j(x)=f\,p(x)$。在凸起右翼从 $a$ 到 $b$ 的窗口上，内部质量（橙）以速率 $j(a)-j(b)$ 增长，即净流入：因为密度在 $a$ 更高，进入 $a$ 的流密度多于离开 $b$ 的。](../img/mdl-dyn-fokker-planck-flux.svg)
:label:`fig_mdl-dyn-fokker-planck-flux`

平衡也说出区域边缘发生什么。在整个 $\mathbb R^d$ 上，我们假定流密度在无穷远处衰减。对 Fokker–Planck 方程，这意味着 $\mathbf fp_t$ 与 $\nabla p_t$ 衰减，高斯尾保证这一点，尽管 OU 漂移线性增长。把 :eqref:`eq_mdl-dyn-continuity` 在 $\mathbb{R}^d$ 上积分于是给出 $\frac{d}{dt}\int q_t = 0$：总概率守恒。在有界区域上，*反射*（reflecting）边界施加 $\mathbf j\cdot\mathbf n=0$，因此那里质量也守恒，而*吸收*（absorbing）边界施加 $q=0$，质量可以离开。

两个小情形在一维显示方程在工作。对平移 $u=c$，方程是 $\partial_tq+c\,\partial_xq=0$，由 $q_t(x)=q_0(x-ct)$ 求解：剖面滑动而不改变形状。对收缩 $u=-x$，每一个粒子按 $x(t)=x(0)e^{-t}$ 移动，云按因子 $e^{-t}$ 收缩，并且由于每一个区间的质量被保持，沿每一条轨迹携带的密度按 $e^{t}$ 上升。

收缩暗示移动粒子所见密度的一般规则。用乘积法则展开散度，

$$
\nabla\cdot(q\,\mathbf u)=\mathbf u\cdot\nabla q+q\,\nabla\cdot\mathbf u,
$$

连续性方程变成 $\partial_tq+\mathbf u\cdot\nabla q=-q\,\nabla\cdot\mathbf u$。左边是 $q$ 沿 $\dot{\mathbf x}=\mathbf u$ 的轨迹 $\mathbf x(t)$ 的变化率，由链式法则。除以 $q$，

$$
\frac{d}{dt}\log q_t(\mathbf{x}(t)) = -\nabla \cdot \mathbf{u}(\mathbf{x}(t), t).
$$
:eqlabel:`eq_mdl-dyn-log-density-rule`

沿轨迹，对数密度以局部扩张的速率下降。对收缩，$\nabla\cdot u=-1$，对数密度以速率 $1$ 上升，如上所算。$\dot{\mathbf x}=\mathbf u$ 的轨迹叫做连续性方程的**特征线**（characteristics）。这条规则就是 :numref:`sec_mdl-continuous-normalizing-flows` 的瞬时换元，那里沿轨迹证明。

### 作为输运的扩散（Diffusion as Transport）

Fokker–Planck 方程 :eqref:`eq_mdl-dyn-fokker-planck` 还不是连续性方程：在输运项 $-\nabla \cdot (\mathbf{f} p)$ 旁边它有一个拉普拉斯算子。链式法则把拉普拉斯算子变成输运项。这是一行计算，并且是本节后果最大的一行。凡是 $p > 0$，

$$
\nabla p = p\, \nabla \log p,
$$
:eqlabel:`eq_mdl-dyn-grad-log`

这是 $\log p$ 的导数倒着写，因此

$$
\tfrac12 g^2\, \Delta p = \tfrac12 g^2\, \nabla \cdot (\nabla p) = \nabla \cdot \big(p \cdot \tfrac12 g^2 \nabla \log p\big).
$$
:eqlabel:`eq_mdl-dyn-diffusion-as-transport`

扩散项是流密度的散度，密度乘以 $+\tfrac12 g^2\nabla\log p$。移到连续性方程的左边，它以负号出现，作为速度 $-\tfrac12 g^2\nabla\log p$。

**命题（Fokker–Planck 是连续性方程）。** *凡是 $p_t > 0$，Fokker–Planck 方程 :eqref:`eq_mdl-dyn-fokker-planck` 等价于*

$$
\partial_t p_t + \nabla \cdot (p_t\, \mathbf{u}_t) = 0, \qquad \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\, \nabla \log p_t(\mathbf{x}).
$$
:eqlabel:`eq_mdl-dyn-pf-velocity`

**证明。** 把 :eqref:`eq_mdl-dyn-diffusion-as-transport` 代入 :eqref:`eq_mdl-dyn-fokker-planck` 并合并两个散度：

$$
\begin{aligned}
\partial_t p
&= -\nabla \cdot (\mathbf{f} p) + \nabla \cdot \big(p \cdot \tfrac12 g^2 \nabla \log p\big) \\
&= -\nabla \cdot \big(p\, [\mathbf{f} - \tfrac12 g^2 \nabla \log p]\big). \qquad \blacksquare
\end{aligned}
$$

在密度的层次上，随机微分方程移动概率，仿佛每一个粒子跟随速度 $\mathbf u_t$：漂移加上沿对数密度梯度向下的推动。相应的流密度是

$$
\mathbf j=\mathbf f\,p_t-\tfrac12g^2\,\nabla p_t=p_t\,\mathbf u_t.
$$
:eqlabel:`eq_mdl-dyn-probability-current`

热方程显示这个速度看起来怎样。在一维取 $\mathbf f=0$ 与 $p_t=\mathcal N(0,v_t)$，其中 $v_t=v_0+g^2t$。得分是 $-x/v_t$，因此

$$
u_t(x)=-\tfrac12g^2\Big(-\frac{x}{v_t}\Big)=\frac{g^2}{2v_t}\,x.
$$

速度指向远离中心，并与到中心的距离成正比，并且随密度变宽而减弱。常微分方程 $\dot x=g^2x/(2v_t)$ 可分离：$\frac{d}{dt}\log x=\frac{g^2}{2v_t}=\frac12\frac{d}{dt}\log v_t$，因此

$$
x(t)=x(0)\sqrt{v_t/v_0}.
$$
:eqlabel:`eq_mdl-dyn-heat-pf-solution`

每一个粒子被同一因子拉伸，而被 $\sqrt{v_t/v_0}$ 拉伸的高斯有方差 $v_t$，这就是布朗运动产生的方差。取 $v_0=g=1$ 与 $t=3$，每一个粒子到中心的距离加倍。从 $x=1$ 出发的布朗粒子则落在 $1$ 加上标准差 $\sqrt3\approx1.73$ 的一次抽取。两个过程在每一时刻都在直方图上一致，但以不同方式移动个别粒子（:numref:`fig_mdl-dyn-diffusion-outward-flow`）。

![从 $p_0=\mathcal N(0,1)$ 出发、作为流求解的热方程 $\partial_tp=\frac12\partial_{xx}p$。(a) $t=0$ 与 $t=3$ 的密度，速度 $u_0(x)=x/2$ 作为轴上的箭头画出：向外并与距离成正比。$x=1$ 处的粒子到 $t=3$ 移到 $x=2$，它所携带的密度减半。(b) 流轨迹 $x(0)\sqrt{1+t}$，光滑且从不相交，对照从 $x=1$ 出发的三条布朗路径及其一倍标准差包络 $1\pm\sqrt t$。](../img/mdl-dyn-diffusion-outward-flow.svg)
:label:`fig_mdl-dyn-diffusion-outward-flow`

这一构造有极限。当 $v_0\to0$，小时刻的速度是 $g^2x/(2g^2t)=x/(2t)$，在 $t\to0$ 时无界。确定性流只能通过在起点爆炸的场把点质量扩散成高斯，因为 Lipschitz 流把一点映到一点。

下一个单元格跑这个例子。从 $\mathcal N(0,1)$ 的一次 $20{,}000$ 点抽取，它形成 $t=3$ 的布朗云（加上独立的 $\mathcal N(0,3)$ 增量），以及通过用 Heun 方法（:numref:`sec_mdl-euler-runge-kutta`）积分 $\dot x=x/(2(1+t))$ 得到的流云。它打印两个标准差，以及流云离起始样本加倍有多远。

```{.python .input #fokker-planck-diffusion-identity}
def heat_velocity(x, t, v0=1.0, g=1.0):  # u_t = -(1/2) g^2 score = g^2 x / (2 v_t)
    return g**2 * x / (2 * (v0 + g**2 * t))

n, T, steps = 20_000, 3.0, 600
dt = T / steps
z = rng.standard_normal(n)              # p_0 = N(0, 1)
x_bm = z + np.sqrt(T) * rng.standard_normal(n)   # Brownian motion to time T
x_ode = z.copy()
for k in range(steps):                  # Heun steps for the probability flow
    k1 = heat_velocity(x_ode, k * dt)
    k2 = heat_velocity(x_ode + dt * k1, (k + 1) * dt)
    x_ode += 0.5 * dt * (k1 + k2)
print(f'std at t={T}: Brownian {x_bm.std():.3f}, flow {x_ode.std():.3f}, '
      f'exact {np.sqrt(1 + T):.3f}')
print(f'max|x_ode - 2 z| = {np.abs(x_ode - 2 * z).max():.1e}')
```

两团云的标准差都是 $2.00$，直到 $0.01$ 阶的采样误差，而流映射（flow map）等于 $x\mapsto2x$，直到低于 $10^{-5}$ 的 Heun 误差。随机踢与确定性拉伸产生了同一个直方图。

### 概率流常微分方程（The Probability-Flow ODE）
:label:`sec_mdl-probability-flow-ode`

热方程是一个例子。上面的命题说同样的构造对我们形式的每一个随机微分方程都有效：跟随速度 $\mathbf u_t$ 给出一个常微分方程，

$$
\frac{d\mathbf{x}}{dt} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \tfrac12 g(t)^2\, \nabla \log p_t(\mathbf{x}),
$$
:eqlabel:`eq_mdl-dyn-pf-ode`

即**概率流常微分方程**（probability-flow ODE）:cite:`song2021score`。下一个命题是生成模型从本节取走的两个结果中的第一个。

**命题（确定性孪生）。** *设 $p_t$ 是 $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$、$\mathbf{X}_0 \sim p_0$ 的边缘密度，假定光滑且为正，因此它求解 Fokker–Planck 方程。假定 $\mathbf u_t$ 关于 $t$ 连续、关于 $\mathbf x$ 连续可微，并且关于 $\mathbf x$ 以不依赖于 $t$ 的常数为 Lipschitz。设 $\mathbf{x}(t)$ 以 $\mathbf{x}(0) \sim p_0$ 求解 :eqref:`eq_mdl-dyn-pf-ode`。则对每一个 $t$ 有 $\mathbf{x}(t) \sim p_t$：常微分方程与随机微分方程共享全部时间边缘。*

**证明。** 由 :numref:`sec_mdl-ode-existence-uniqueness` 的存在与唯一性定理，以不依赖于 $t$ 的常数为 Lipschitz 的场，过每一点恰好有一条轨迹，向前和向后，因此它的时间 $t$ 映射是 $\mathbb R^d$ 的双射。设 $q_t$ 是常微分方程状态的密度。这里没有循环：场 $\mathbf{u}_t$ 由 $p$ 建成，而不是由 $q$，因此它是已知速度，$q_t$ 服从连续性方程 $\partial_t q + \nabla \cdot (q \mathbf{u}_t)=0$。由前一命题，$p_t$ 求解同一方程，并且二者都从 $q_0 = p_0$ 出发。对数密度规则 :eqref:`eq_mdl-dyn-log-density-rule` 的推导只用了这个偏微分方程，因此沿每一条特征线，$\log q_t$ 与 $\log p_t$ 以同一速率 $-\nabla\cdot\mathbf u_t$ 改变，并且它们开始时相等。由于特征线到达每一点，$q_t = p_t$ 处处成立。$\blacksquare$

Lipschitz 假设对 OU 漂移以及对高斯或分量方差（component variance）为正的高斯混合的得分成立，它们的斜率对 $t$ 在 $[0,T]$ 上有界。

边缘一致；路径不一致。随机微分方程路径是锯齿的，并穿过其他路径。常微分方程轨迹是光滑的，并且由唯一性，两条轨迹从不在同一时刻相遇于同一点（:numref:`fig_mdl-dyn-diffusion-outward-flow` 的面板 (b)）。

常微分方程也给出似然。把对数密度规则 :eqref:`eq_mdl-dyn-log-density-rule` 取 $q_t=p_t$，沿从 $0$ 到 $T$ 的轨迹积分，给出

$$
\log p_0(\mathbf{x}(0)) = \log p_T(\mathbf{x}(T)) + \int_0^T \nabla \cdot \mathbf{u}_t(\mathbf{x}(t))\; dt.
$$
:eqlabel:`eq_mdl-dyn-pf-likelihood`

数据点的对数密度，是它在时刻 $T$ 的像的对数密度——几乎是高斯并且容易求值——加上途中累积的扩张。用学到的得分代替精确得分，这在求解器误差以内，是由那个场定义的*模型*的对数密度 :cite:`song2021score`。它是报告扩散模型似然的两个数之一；另一个是变分界（:numref:`sec_diffusion-design-space`）。

### 随机微分方程与常微分方程边缘的比较（SDE and ODE Marginals Compared）

热流是一个高斯的拉伸。在混合上命题有更多要做：密度改变形状，从两个模态到一个，而锯齿过程与光滑过程仍必须在每一时刻与它一致。从 $p_0$ 的一个样本，我们放出两团 $20{,}000$ 个粒子的云：一团用 Euler–Maruyama 步跟随随机微分方程，另一团用 Heun 步与精确得分跟随概率流常微分方程。作为标尺，我们计算每一团云到 $p_t$ 精确累积分布函数的单样本 Kolmogorov–Smirnov 距离，即经验累积分布函数与精确累积分布函数之间的最大间隙。对大小为 $n$ 的精确样本，这一距离只有 $5\%$ 的时间超过 $1.36/\sqrt n$。在看输出之前，猜哪一团云的距离从一个快照到下一个改变更多。

```{.python .input #fokker-planck-pf-ode-overlay}
def pf_velocity(x, t, score=score_t, theta=theta, g=g):
    return -theta * x - 0.5 * g**2 * score(x, t)   # u_t = f - (1/2) g^2 s_t

def ks_exact(sample, t, **mixture):
    """One-sample Kolmogorov--Smirnov distance to the exact p_t."""
    xs_sorted, n = np.sort(sample), len(sample)
    F = mixture_cdf(xs_sorted, t, **mixture)
    return max((np.arange(1, n + 1) / n - F).max(), (F - np.arange(n) / n).max())

n, T, steps = 20_000, 3.0, 600
dt = T / steps
x_sde = sample_p0(n, rng)
x_ode = x_sde.copy()                    # both clouds start from one sample
snaps = {}
for k in range(steps):
    t = k * dt
    x_sde += -theta * x_sde * dt + g * np.sqrt(dt) * rng.standard_normal(n)
    k1 = pf_velocity(x_ode, t)          # Heun steps for the ODE
    k2 = pf_velocity(x_ode + dt * k1, t + dt)
    x_ode += 0.5 * dt * (k1 + k2)
    if k + 1 in (50, 200, 600):         # t = 0.25, 1, 3
        snaps[(k + 1) * dt] = (x_sde.copy(), x_ode.copy())
print(f'95% band for n = {n}: {1.36 / np.sqrt(n):.4f}')
for t, (a, b) in snaps.items():
    print(f't={t:.2f}: KS(SDE) = {ks_exact(a, t):.4f}, KS(ODE) = {ks_exact(b, t):.4f}')
gx = np.linspace(-3.5, 3.5, 400)
d2l.set_figsize((5.5, 3))
d2l.plt.hist(snaps[0.25][0], bins=80, density=True, alpha=0.4, label='SDE')
d2l.plt.hist(snaps[0.25][1], bins=80, density=True, alpha=0.4, label='PF-ODE')
d2l.plt.plot(gx, p_t(gx, 0.25), 'k', label='exact $p_t$, t = 0.25')
d2l.plt.xlabel('x'); d2l.plt.legend(loc='upper center', fontsize=8);
```

在大多数运行里，两团云在三个时刻都留在 $0.0096$ 带内，距离大约在 $0.003$ 与 $0.01$ 之间。刚好高于带的值不是警报：带是 $5\%$ 阈值，精确样本二十次里有一次越过它。在 $t=0.25$，边缘仍是双模态的，两个直方图都再现它的两个模态；到 $t=1$ 它有单个模态（合并时刻是 $0.78$，练习 :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`）。

现在看猜测。常微分方程的距离在三个时刻都相同，直到打印的每一个数字。把 $p_0$ 带到 $p_t$ 的严格递增映射，把样本的经验累积分布函数一并带走，因此常微分方程云保持它起始样本所拥有的距离，只加上求解器误差。随机微分方程云在每一步被噪声重新抽取，它的距离涨落。

## 时间反演（Time Reversal）
:label:`sec_mdl-time-reversal`

前向随机微分方程把数据变成噪声。生成需要把过程倒着播放，从噪声到数据。这听起来不可能：热方程不能从任意最终密度向后求解，因为抹平毁掉没有任何东西能恢复的细节。我们并不向后求解它。前向族 $p_t$ 是给定的，我们只要求一个以相反次序访问它的过程（:numref:`fig_mdl-dyn-forward-reverse`）；它的漂移将含有 $\nabla\log p_t$，后者携带被毁掉的细节。概率流常微分方程是这样一个过程，向后积分。对随机微分方程，答案不那么显然：向后过程再次是扩散，并且它的漂移携带常微分方程得分校正的两倍。

![运行混合 $p_0=\frac12\mathcal N(-2,0.25)+\frac12\mathcal N(2,0.25)$ 在 $\theta=1$、$g=\sqrt2$ 的 OU 下的前向边缘，在每一时刻都精确。本节的逆向过程从右到左跑同样的边缘。$t\approx0.78$ 的平坦顶部是两个模态合并之处。](../img/mdl-dyn-forward-reverse.svg)
:label:`fig_mdl-dyn-forward-reverse`

### 无穷小步上的贝叶斯法则（Bayes' Rule on an Infinitesimal Step）

要反演一个小步，我们用贝叶斯法则询问粒子从哪里来。在短区间 $\tau$ 上，前向步是 Euler–Maruyama 高斯（:numref:`sec_mdl-euler-maruyama`）：

$$
p(\mathbf{x}_{t+\tau} \mid \mathbf{x}_t) \approx \mathcal{N}\big(\mathbf{x}_{t+\tau};\; \mathbf{x}_t + \mathbf{f}(\mathbf{x}_t, t)\,\tau,\; g^2 \tau\, \mathbf I\big).
$$

现在以终点 $\mathbf{x}_{t+\tau} = \mathbf{y}$ 为条件。贝叶斯法则把可能的起点给成被时刻 $t$ 的边缘重新加权的前向核：

$$
p(\mathbf{x}_t = \mathbf{x} \mid \mathbf{x}_{t+\tau} = \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{x})\; p_t(\mathbf{x}).
$$

若一个起点能够到达 $\mathbf y$，并且它一开始就可能，则它是可能的。取对数，并在终点附近展开 $\log p_t(\mathbf{x})$：$\log p_t(\mathbf{x}) \approx \log p_t(\mathbf{y}) + (\mathbf{x} - \mathbf{y}) \cdot \nabla \log p_t(\mathbf{y})$。步 $\mathbf x-\mathbf y$ 大小为 $\sqrt{\tau}$，因此被忽略的二次项是 $\tau$ 阶，只在更高阶改变后验。到同一阶，我们可以在 $\mathbf y$ 而不是 $\mathbf x$ 评估 $\mathbf f$，因为 $\mathbf f(\mathbf x,t)-\mathbf f(\mathbf y,t)$ 大小为 $\sqrt\tau$，并被 $\tau$ 乘。现在，加到高斯指数上的线性项把均值移动方差乘以斜率，并留下方差不动（配方）。指数是 $-\|\mathbf{x} - (\mathbf{y} - \mathbf{f}(\mathbf y,t)\,\tau)\|^2 / (2 g^2 \tau)$，方差是 $g^2\tau$，斜率是 $\nabla \log p_t(\mathbf{y})$：

$$
p(\mathbf{x} \mid \mathbf{y}) \approx \mathcal{N}\big(\mathbf{x};\; \mathbf{y} - [\mathbf{f}(\mathbf{y}, t) - g^2 \nabla \log p_t(\mathbf{y})]\,\tau,\; g^2 \tau\, \mathbf I\big).
$$
:eqlabel:`eq_mdl-dyn-reverse-step`

向后步是方差同为 $g^2\tau$ 的高斯踢，其漂移是前向漂移被完整的 $g^2$ 乘以得分所校正。边缘 $p_t$ 充当先验，把反转步弯向数据密度曾经所在之处。

### 逆向时间随机微分方程（The Reverse-Time SDE）

一步计算是启发式的：它展开到一阶，并从近似核出发。:citet:`Anderson.1982` 证明它对整个过程给出正确答案。我们不加证明地陈述他的定理：扩散 $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ 的时间反演是**逆向时间随机微分方程**（reverse-time SDE）

$$
d\mathbf{X} = \big[\mathbf{f}(\mathbf{X}, t) - g(t)^2\, \nabla_{\mathbf{x}} \log p_t(\mathbf{X})\big]\,dt + g(t)\, d\bar{\mathbf{W}},
$$
:eqlabel:`eq_mdl-dyn-reverse-sde`

从 $t = T$ 积到 $t = 0$。这里 $\bar{\mathbf{W}}$ 是时间向后跑的布朗运动；在模拟里它意味着每一个向后步一次新鲜高斯增量。从 $\mathbf{X}_T \sim p_T$ 出发，过程在每一个中间时刻有边缘 $p_t$，并且在 $t=0$ 它交出数据密度。定理把反转过程作为整体识别；下面我们只证明关于边缘的陈述，这是采样所需要的部分。

读作步，这个显示就是上一小节的计算。从 $t+\tau$ 下到 $t$ 是 $dt=-\tau$ 的一步，因此粒子移动 $-[\mathbf f-g^2\nabla\log p_t]\,\tau$，加上方差 $g^2\tau$ 的踢，而这就是高斯 :eqref:`eq_mdl-dyn-reverse-step`。向前跑的时钟更容易计算。在**倒转时钟**（reversed clock）$\bar t=T-t$ 里，同一过程是漂移为 $-\mathbf f+g^2\,\nabla\log p_t$、噪声为 $g$ 的普通随机微分方程：漂移随时间方向改变符号，噪声不在乎。

最小的情形可以手算核对。取平稳的 OU，对所有 $t$ 有 $p_t=\mathcal N(0,1)$，其中 $\theta=1$、$g=\sqrt2$、得分 $-x$。概率流速度是 $-x-\tfrac12\cdot2\cdot(-x)=0$：常微分方程粒子不动，因此云保持 $\mathcal N(0,1)$。在倒转时钟里，逆向随机微分方程有漂移 $-f+g^2s_t=x-2x=-x$ 与噪声 $\sqrt2$，这是同一个 OU 过程。平稳 OU 是它自己的反演。

若用 $\tfrac12g^2$ 代替 $g^2$，逆向漂移会是 $x-x=0$，云会像布朗运动那样扩散，而不是停在原地。因此逆向随机微分方程需要完整因子 $g^2$，是常微分方程校正的两倍。一族采样器解释这个因子。

**命题（一族，边缘固定）。** *设 $p_t$ 是前向随机微分方程的边缘密度，在确定性孪生命题的假设下，并且 $\mathbf f$ 关于 $\mathbf x$ 为 Lipschitz。对任何 $\lambda \ge 0$，噪声幅度为 $\lambda g$、漂移为*

$$
\mathbf{b}_\lambda = \mathbf{f} - \tfrac{1 + \lambda^2}{2}\, g^2\, \nabla \log p_t
$$
:eqlabel:`eq_mdl-dyn-reverse-family`

*的逆向时间随机微分方程，从 $p_T$ 出发时有边缘 $p_t$。选择 $\lambda = 1$ 是 Anderson 的逆向随机微分方程 :eqref:`eq_mdl-dyn-reverse-sde`；选择 $\lambda = 0$ 是概率流常微分方程 :eqref:`eq_mdl-dyn-pf-ode`。*

采样器注入的噪声越多，它的得分校正越大。

**证明。** 在倒转时钟 $\bar t = T - t$ 里工作，并设 $q_{\bar t} = p_{T-\bar t}$，即倒着播放的密度演化，使得 $\partial_{\bar t} q = -\partial_t p = \nabla \cdot (\mathbf{f} q) - \tfrac12 g^2 \Delta q$，其中 $\mathbf f$ 与 $g$ 在前向时刻 $T-\bar t$ 求值。倒转时钟里的过程 $d\mathbf{Y} = \mathbf{b}'\,d\bar t + \lambda g\, d\mathbf{W}$ 有它自己的 Fokker–Planck 方程 $\partial_{\bar t} q = -\nabla \cdot (q\, \mathbf{b}') + \tfrac{\lambda^2}{2} g^2 \Delta q$。要使二者一致，我们需要

$$
-\nabla \cdot (q\, \mathbf{b}') = \nabla \cdot (\mathbf{f} q) - \tfrac{1 + \lambda^2}{2} g^2 \Delta q = \nabla \cdot \Big(q \Big[\mathbf{f} - \tfrac{1 + \lambda^2}{2} g^2 \nabla \log q\Big]\Big),
$$

其中*两个*拉普拉斯算子都用 :eqref:`eq_mdl-dyn-diffusion-as-transport` 转换成输运形式。方程对 $\mathbf{b}' = -\mathbf{f} + \tfrac{1+\lambda^2}{2} g^2 \nabla \log q$ 成立。倒转时钟里的漂移 $\mathbf b'$ 是前向时间里的漂移 $-\mathbf b'$，这给出 :eqref:`eq_mdl-dyn-reverse-family`。剩下的是从相等的演化方程与相等的起点 $q_0 = p_T$ 过渡到相等的边缘，而这是需要唯一性的一步。对 $\lambda = 0$，它是确定性孪生沿特征线的论证。对 $\lambda > 0$，它是 :eqref:`eq_mdl-dyn-fokker-planck` 之后所述的唯一性，我们没有证明；它适用，因为当 $\mathbf f$ 与 $\mathbf u_t$ 为 Lipschitz 时 $\mathbf b'$ 为 Lipschitz。$\blacksquare$

证明也解释因子二。噪声为 $\lambda g$ 的逆向过程抹平它自己的密度，因此它的漂移必须撤销两次抹平。一个 $\tfrac12 g^2 \nabla \log p_t$ 抵消前向抹平；那是概率流常微分方程的全部校正，它不注入噪声。再一个 $\tfrac{\lambda^2}2 g^2 \nabla \log p_t$ 补偿逆向过程自己噪声的抹平。Anderson 的 $\lambda = 1$ 包含两半。不过边缘并不决定漂移：任何其他具有相同边缘的漂移与 $\mathbf b'$ 相差一个满足 $\nabla\cdot(q\mathbf w)=0$ 的场 $\mathbf w$，练习 :exref:`ex_mdl-fokker-planck-probability-flow-divergence-free` 建造这样的场。

这种自由有什么用？噪声让采样器忘记。状态分布中的误差，来自并不完全是 $p_T$ 的起点或来自更早的一步，被常微分方程一直带到 $t=0$：它的映射是双射，什么也不丢失。随机微分方程的噪声洗掉误差的一部分（练习 :exref:`ex_mdl-fokker-planck-probability-flow-prior-mismatch` 使两个陈述精确）。作为交换，得分项更大，而长的含噪步加上它自己的误差。扩散模型采样器带着这一点选择 $\lambda$（:numref:`sec_diffusion-samplers`）。无论选择如何，采样器需要同一个场 $\nabla\log p_t$，因此得分的一次估计服务于整个族。

:numref:`fig_mdl-dyn-lambda-family` 在运行混合上显示 $\lambda$ 的三个值。确定性路径在 $\bar t\approx2.2$ 附近，即前向时刻 $0.78$ 附近，朝两个模态分开，那里边缘不再是双模态的。

![从 $t=T$ 的同样四个起点出发的逆向时间轨迹，用运行混合的精确得分，漂移 $\mathbf{f} - \tfrac{1+\lambda^2}{2} g^2 \nabla \log p_t$ 与噪声 $\lambda g$。概率流常微分方程（$\lambda = 0$）是确定性的；$\lambda = 0.5$ 与 Anderson 的逆向随机微分方程（$\lambda = 1$）加上噪声与更大的得分校正。$t=0$ 的三个直方图，各 $20{,}000$ 个粒子（右），与数据密度 $p_0$ 一致。](../img/mdl-dyn-lambda-family.svg)
:label:`fig_mdl-dyn-lambda-family`

### 逆向时间采样（Reverse-Time Sampling）

让我们生成数据，用精确得分代替训练好的网络。对这一个实验，我们使数据不对称。模态保持它们的位置与宽度，但五分之四的质量去到左边：$p_0=0.8\,\mathcal N(-2,0.25)+0.2\,\mathcal N(2,0.25)$。从对称噪声出发的采样器于是必须把比例也做对，以及模态，而这是它可能失败的检验。

我们从 $\mathcal{N}(0, 1)$ 抽出 $20{,}000$ 个点，它在 $T = 3$ 代替 $p_T$，并在倒转时钟里用 Euler–Maruyama 步把 Anderson 的逆向随机微分方程积到 $t = 0$。单元格先测量 $p_T$ 离 $\mathcal N(0,1)$ 有多远，然后把样本与数据比较：原点左边的质量、模态的均值与宽度，以及到 $p_0$ 的 KS 距离，旁边是同样大小的精确样本的 KS 距离。

```{.python .input #fokker-planck-reverse-sde}
uneven = dict(ws=np.array([0.8, 0.2]))  # four fifths of the data on the left
pT = p_t(gs, 3.0, **uneven)
print(f'max|p_T - N(0,1)| at T=3: {np.abs(pT - gauss(gs, 0.0, 1.0)).max():.4f} '
      f'(peak {pT.max():.2f})')
x = rng.standard_normal(n)              # N(0, 1) stands in for p_T
for k in range(steps):                  # reversed clock: t_bar = k dt
    t = T - k * dt                      # forward time
    x += (theta * x + g**2 * score_t(x, t, **uneven)) * dt \
         + g * np.sqrt(dt) * rng.standard_normal(n)
left, right = x[x < 0], x[x >= 0]
print(f'mass on the left: {len(left) / n:.3f} (data 0.800)')
print(f'means {left.mean():+.3f}, {right.mean():+.3f} (data -2, +2)')
print(f'widths {left.std():.3f}, {right.std():.3f} (data 0.5)')
x_ref = sample_p0(n, rng, **uneven)     # an exact sample of the same size
print(f'KS to the exact p_0: sampler {ks_exact(x, 0.0, **uneven):.4f}, '
      f'exact sample {ks_exact(x_ref, 0.0, **uneven):.4f}')
d2l.set_figsize((5.5, 3))
d2l.plt.hist(x, bins=80, density=True, alpha=0.4, color='C1',
             label='reverse-SDE samples')
d2l.plt.plot(gs, p_t(gs, 0.0, **uneven), 'k', lw=1, label='data density $p_0$')
d2l.plt.xlabel('x'); d2l.plt.ylabel('density'); d2l.plt.legend();
```

采样器恢复数据。它的模态坐在 $\pm2$ 的约 $0.02$ 以内，它们的宽度接近 $0.5$，并且五分之四的粒子结束在左边，到百分之一以内。这最后一个数是要看的。一半粒子从原点右边出发，采样器里除了得分没有任何东西提到权重。得分把它们保持在哪里？不是在 $t=0$ 附近。那里 :eqref:`eq_mdl-dyn-mixture-score` 中的责任在密度不可忽略处是 $0$ 或 $1$，得分是两个弹簧 $-(x\pm2)/0.25$ 之一，无论权重如何。这就是 :numref:`sec_mdl-fisher-divergence` 发现的、得分对远处模态权重的盲目。也不是在 $t=3$。那里两个分量几乎是同一个高斯，左边那个的责任接近它的权重 $0.8$，无论粒子坐在哪里。但两个弹簧也几乎重合：对分量均值 $\mp m_t$ 与方差 $v_t$，它们相差 $2m_t/v_t$，在 $t=3$ 是 $0.2$，对照 $t=0$ 的 $16$。用权重 $0.8$ 与 $0.2$ 平均两个几乎相等的弹簧，给出向左的小而稳定的推动，并不决定任何粒子的模态。

权重在中间起作用，当模态分开时。两个分量在点 $x^*_t=v_t\ln(0.8/0.2)/(2m_t)$ 同等负责。这一点左边的粒子更可能来自左边分量，并且在逆向过程下它更可能结束在那里。在 $t=3$，分水岭位于 $x^*\approx7$，远在每一个粒子的右边。在 $t=1$ 它已经进来到 $0.85$，因此位于 $x=+0.5$ 的粒子仍更可能结束在左边而不是右边。在 $t=0$ 它坐在 $0.09$，在谷里，而那时谷是空的。在高噪声，权重无处不在并且什么也不决定；在低噪声它们会决定，而没有粒子在那里。

起点并不完全正确，并且几乎无关紧要。在不相等权重下，$p_T$ 并没有完全忘记数据：它的均值是 $-1.2\,e^{-3}\approx-0.06$，第一行显示到 $\mathcal N(0,1)$ 最多 $0.0145$ 的间隙，对照峰值 $0.40$。逆向随机微分方程的噪声洗掉这一失配的大部分：它花费左边模态质量的约 $0.002$，小于打印比例的二项噪声 $0.003$。什么也不忘记的概率流常微分方程会损失若干倍（练习 :exref:`ex_mdl-fokker-planck-probability-flow-prior-mismatch`）。

采样器并不精确，KS 行给出的不超过一点暗示。两个距离都是 $0.0096$ 带的量级。采样器的通常更大，并且大约六次运行里有一次落在带之上，而精确样本二十次运行里有一次如此。这种大小的单次运行不能把这样的采样器与精确采样器分开。除了起点，还有第二个误差来源，离散化（discretization）。Euler–Maruyama 有弱阶（weak order）一（:numref:`sec_mdl-euler-maruyama`），因此它的输出携带与步长成正比的偏差。偏差坐在宽度里，但一次运行不能在那里测量它：从 $M$ 个样本估计的宽度的蒙特卡洛误差是宽度除以 $\sqrt{2M}$，对有 $16{,}000$ 个样本的左边模态约 $0.003$，对有 $4{,}000$ 个的右边模态约 $0.006$。

偏差可以在不采样的情况下分离。对高斯数据 $\mathcal N(2,0.25)$，即单独的右边模态，边缘是高斯 $\mathcal N(m_t,v_t)$，得分 $-(x-m_t)/v_t$，因此每一个逆向步关于 $x$ 仿射，采样器状态的均值 $m$ 与方差 $V$ 跟随精确递归。取 $\kappa_t=\theta-g^2/v_t$ 为逆向漂移的斜率，它读作 $m\leftarrow m+\Delta t\,(\kappa_tm+g^2m_t/v_t)$ 与 $V\leftarrow(1+\kappa_t\Delta t)^2V+g^2\Delta t$。从精确的 $p_T$ 出发，递归除了离散化没有误差。单元格在 $300$ 到 $2{,}400$ 步的均匀网格上评估它，然后以两种方式花费 $1{,}500$ 步：均匀，以及其中 $1{,}000$ 步在 $t\le0.5$ 上。

```{.python .input #mdl-fokker-planck-probability-flow-reverse-time-sampling-1}
def em_reverse_width(ts, mu=2.0, v0=0.25):
    """Exact output width of reverse Euler--Maruyama on data N(mu, v0),
    stepping down the time grid ts = (0, t_1, ..., T) from T to 0."""
    mu, v0 = np.array([mu]), np.array([v0])
    (m,), (V,) = mixture_params(ts[-1], mu, v0)     # start from the exact p_T
    for t, dt in zip(ts[:0:-1], np.diff(ts)[::-1]):
        (mt,), (vt,) = mixture_params(t, mu, v0)
        kappa = theta - g**2 / vt       # slope of the reverse drift in x
        m, V = (m + dt * (kappa * m + g**2 * mt / vt),
                (1 + kappa * dt)**2 * V + g**2 * dt)
    return np.sqrt(V)

grids = {f'{N} uniform steps': np.linspace(0, T, N + 1)
         for N in (300, 600, 1200, 2400, 1500)}
grids['1500 steps, 1000 on t <= 0.5'] = np.concatenate(
    [np.linspace(0, 0.5, 1001), np.linspace(0.5, T, 501)[1:]])
for name, ts in grids.items():
    print(f'{name:>28}: width excess {em_reverse_width(ts) - 0.5:.4f}')
```

在前四个网格上，超过 $0.5$ 的宽度超额是 $0.0096$、$0.0047$、$0.0024$ 与 $0.0012$：步长减半时它减半，正如一阶偏差必须的那样。在 $600$ 步，即采样运行的网格，它是 $0.005$。这大约是打印宽度中可期望的超额，并且是它们蒙特卡洛误差的大小：一次采样运行不能分辨它，递归可以。

最后两行问步应当放在哪里。均匀花费 $1{,}500$ 步去掉 $600$ 步偏差的十分之六。只在 $t\le0.5$ 上把步细化十倍，总共也是 $1{,}500$ 步，去掉几乎十分之九。十倍细化把来自细化部分的偏差除以十，因此从 $0.0047$ 降到 $0.0006$ 说明输出偏差几乎全部来自 $t\le0.5$ 上的步，即逆向运行的最后六分之一。

两件事合在一起。逆向漂移在那里最陡，在 $t=0$ 斜率 $\theta-g^2/v_0=1-8=-7$，对照 $t=T$ 附近的 $-1$，因此每一步错得更多。并且逆向运行早期做出的误差被后来每一步收缩，通过递归的因子 $(1+\kappa_t\Delta t)^2<1$，而最后几步做出的误差原样到达输出。对更窄的数据，斜率 $\theta-g^2/v_0$ 无界增长，步于是遇见 :numref:`sec_mdl-stiffness-implicit` 的稳定性极限；这里我们离它很远。练习 :exref:`ex_mdl-fokker-planck-probability-flow-step-placement` 测量两种效应并寻找最佳放置。

这一切都建立在我们能写下的得分上。数据是双分量混合，剩下的唯一误差是 Euler–Maruyama 的偏差以及 $p_T$ 与 $\mathcal N(0,1)$ 之间的小间隙。真实数据不提供这样的公式，并且从 Fokker–Planck 方程计算 $p_t$ 是不可能的：每轴 $100$ 个格子的网格有 $100^d$ 个未知量，而 $d$ 计数像素。得分必须被学习（:numref:`sec_mdl-score-matching-diffusion-flow`）。对图像我们有 $p_0$ 的样本，别无其他。

## 小结（Summary）

随机微分方程 $d\mathbf X=\mathbf f\,dt+g\,d\mathbf W$ 的密度服从 Fokker–Planck 方程 $\partial_tp=-\nabla\cdot(\mathbf fp)+\tfrac12g^2\Delta p$：漂移输运密度，噪声抹平它。因为 $\nabla p=p\nabla\log p$，抹平本身就是输运，速度为 $-\tfrac12g^2\nabla\log p$，因此同一密度被常微分方程移动，即概率流常微分方程 $\dot{\mathbf x}=\mathbf f-\tfrac12g^2\nabla\log p_t$。这个常微分方程在每一时刻有随机微分方程的边缘、从不相交的光滑轨迹，以及似然。同样的密度可以以相反次序被访问，由噪声为 $\lambda g$、漂移为 $\mathbf f-\tfrac{1+\lambda^2}2g^2\nabla\log p_t$ 的一族过程。得分校正的一半撤销前向抹平，其余补偿采样器自己的噪声，这就是为什么 Anderson 的逆向随机微分方程（$\lambda=1$）携带常微分方程（$\lambda=0$）校正的两倍。我们在给定 Fokker–Planck 方程唯一性的前提下对边缘证明了这一点；Anderson 对整个过程的定理被引用。由精确得分驱动，逆向随机微分方程把对称噪声变成权重为 $0.8$ 与 $0.2$ 的混合，模态与比例都对；比例在中间噪声、模态分开时被决定。在所有这些采样器里，唯一未知的是得分 $\nabla\log p_t$。

## 练习

1. **作为平均的拉普拉斯算子。** 把光滑的 $\psi$ 在以 $\mathbf{x}$ 为中心、半径为 $r$ 的球面上平均，给出 $\psi(\mathbf{x}) + \frac{r^2}{2d}\Delta \psi(\mathbf{x}) + O(r^4)$，如 :numref:`sec_mdl-dyn-vector-calculus` 所述。
    1. 设 $\mathbf{e}$ 在 $\mathbb{R}^d$ 的单位球面上均匀分布。由对称性证明 $\mathbb{E}[e_i] = 0$、$\mathbb{E}[e_i e_j] = \delta_{ij}/d$ 与 $\mathbb{E}[e_i e_j e_k] = 0$。在 $\psi(\mathbf{x} + r\mathbf{e})$ 的泰勒展开里用这些矩证明平均公式。为什么没有 $r^3$ 项出现？
    1. 在一维，球面是点对 $x \pm \delta$。证明热方程 $\partial_t p = D\,\partial_{xx} p$ 的一步前向 Euler（forward Euler），其中 $\partial_{xx} p$ 被中心差分 $(p_{i+1} - 2p_i + p_{i-1})/\delta^2$ 替换，把每一个新的 $p_i$ 设为 $p_{i-1}$、$p_i$ 与 $p_{i+1}$ 的加权组合，其权重加起来为一。找出使三个权重都非负的最大步长 $\Delta t$。为什么迭代于是永远不能创造新的极大值？
   :exlabel:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`

1. **从弱形式得到矩。** 演化律 :eqref:`eq_mdl-dyn-expectation-evolution` 是对在有界集之外消失的测试函数导出的。假定它对多项式 $\phi$ 也成立，本节密度的高斯尾为此提供理由。
    1. 对一维 OU 过程，代入 $\phi(x) = x$ 与 $\phi(x) = x^2$，并导出 $X_t$ 的均值 $m(t)$ 与方差 $v(t)$ 的常微分方程。证明对每一个初始律 $p_0$，无论是否高斯，它们都是矩常微分方程 :eqref:`eq_mdl-dyn-moment-odes`。通过计算双模态混合在时刻 $t$ 的均值与方差，对照 `mixture_params` 核对这一点。
    1. 对 $\mathbb{R}^d$ 中带常数矩阵 $\mathbf A$ 的线性随机微分方程 $d\mathbf{X} = \mathbf A\mathbf{X}\,dt + g\,d\mathbf{W}$，用 $\phi(\mathbf{x}) = x_i$ 与 $\phi(\mathbf{x}) = x_i x_j$ 证明均值与协方差满足 $\dot{\mathbf{m}} = \mathbf A\mathbf{m}$ 与 $\dot{\boldsymbol\Sigma} = \mathbf A\boldsymbol\Sigma + \boldsymbol\Sigma\mathbf A^\top + g^2 \mathbf I$。平稳协方差必须求解哪一个矩阵方程？
   :exlabel:`ex_mdl-fokker-planck-probability-flow-moments-weak-form`

1. **从零流密度得到平稳密度。**
    1. 在 OU 的 Fokker–Planck 方程中令 $\partial_t p = 0$，$0 = \theta\,\partial_x(x p) + \tfrac12 g^2 \partial_{xx} p$。对 $x$ 积分一次，并从无穷远处的衰减论证积分常数——它是概率流密度 :eqref:`eq_mdl-dyn-probability-current` 的负——消失。求解所得一阶常微分方程，并在不假定高斯形式的情况下证明 $p_\infty = \mathcal{N}(0, g^2/(2\theta))$。
    1. 对带常数 $g$ 的一般漂移 $f(x)$ 重复论证，并通过满足 $f = -U'$ 的势 $U$ 表达 $p_\infty$。反过来，给定密度 $p \propto e^{-E(x)}$，找出使 $p$ 平稳的漂移，并通过 $p$ 的得分写出它。
    1. 把结果用到双阱漂移 $f(x) = x - x^3$，取 $g = \sqrt{2}$，并找出 $p_\infty$ 的模态。对不稳定漂移 $f(x) = \theta x$（$\theta > 0$）出了什么问题？
   :exlabel:`ex_mdl-fokker-planck-probability-flow-stationary-density`

1. **模态合并。** 考虑带得分 :eqref:`eq_mdl-dyn-tanh-score` 的对称双分量混合。
    1. 从责任公式 :eqref:`eq_mdl-dyn-mixture-score` 导出 :eqref:`eq_mdl-dyn-tanh-score`。
    1. 证明当 $\mu^2 > v_0$ 时得分有三个零，当 $\mu^2 \le v_0$ 时只有零 $x = 0$。把每一个零分类为密度的局部极大或局部极小。（提示：$0$ 处的斜率是 $(\mu^2-v_0)/v_0^2$。）
    1. 在 OU 过程下混合保持对称，分量均值为 $\pm\mu e^{-\theta t}$，分量方差由 `mixture_params` 计算。对本节参数 $\mu = 2$、$v_0 = 0.25$、$\theta = 1$ 与 $g = \sqrt{2}$，找出 $p_t$ 不再双模态的时刻 $t^*$。
    1. $t^*$ 处的改变对从噪声出发的逆向时间采样器意味着什么？（:citet:`Biroli.Bonnaire.deBortoli.ea.2024` 分析这一对称破缺的高维对应物，并称之为物种形成（speciation）。）
   :exlabel:`ex_mdl-fokker-planck-probability-flow-mode-merging`

1. [code] **状态依赖噪声。** ● 对带矩阵噪声的随机微分方程 $d\mathbf X=\mathbf f\,dt+\mathbf G(\mathbf X,t)\,d\mathbf W$，写 $\mathbf a=\mathbf G\mathbf G^\top$。Itô 校正于是是 $\tfrac12\sum_{ij}a_{ij}\,\partial_i\partial_j\phi$，两次分部积分 $\int p\,a_{ij}\,\partial_i\partial_j\phi=\int\phi\,\partial_i\partial_j(a_{ij}p)$ 给出 $\partial_tp=-\nabla\cdot\mathbf j$，流密度为

   $$
   j_i=f_i\,p-\tfrac12\sum_k\partial_k(a_{ik}\,p)
   $$

   并且除以 $p$，概率流速度为

   $$
   \mathbf u=\mathbf f-\tfrac12\,\mathbf a\,\nabla\log p-\tfrac12\,\nabla\cdot\mathbf a,
   \qquad(\nabla\cdot\mathbf a)_i=\sum_k\partial_ka_{ik}.
   $$

   常数矩阵只在得分项里把 $g^2$ 换成 $\mathbf a$；状态依赖的 $\mathbf a$ 加上最后一项。现在设 $dX = g(X)\,dW$，没有漂移，光滑正的 $g$，在带周期边界的圆 $[0, 1)$ 上。
    1. 把上面的矩阵流密度与一般速度特化到这个随机微分方程。证明平稳密度有常数流密度，周期性迫使常数消失，并找出 $p_\infty$。
    1. 把 :eqref:`eq_mdl-dyn-fokker-planck` 的常数 $g^2$ 换成 $g(x)^2$，给出偏微分方程 $\partial_t p = \tfrac12 g(x)^2\,\partial_{xx} p$。这个偏微分方程预测哪一个平稳密度？
    1. 从均匀分布出发，用 Euler–Maruyama 模拟 $50{,}000$ 个粒子，$g(x) = 1 + \tfrac12 \sin(2\pi x)$，$\Delta t = 10^{-3}$，直到 $t = 2$，位置对 $1$ 取模。把直方图与两个预测比较。粒子在哪里累积，为什么？
   :exlabel:`ex_mdl-fokker-planck-probability-flow-state-dependent-noise`

1. [code] **网格上的 Fokker–Planck。** ● 把 $[-6, 6]$ 分成 $N$ 个宽度 $\delta = 12/N$、中心为 $x_i$ 的格子，并设 $p_i(t)$ 逼近格子 $i$ 中的密度。OU 方程的守恒离散化给每一个内部面 $x_{i+1/2}$ 分配流密度

   $$j_{i+1/2} = f(x_{i+1/2})\,\frac{p_i + p_{i+1}}{2} - \frac{g^2}{2}\,\frac{p_{i+1} - p_i}{\delta},$$

   把穿过两个外面的流密度设为零，并演化 $\dot{p}_i = -(j_{i+1/2} - j_{i-1/2})/\delta$。这是线性系统 $\dot{\mathbf{p}} = \mathbf F\mathbf{p}$。
    1. 证明 $\sum_i p_i\,\delta$ 对每一个 $\mathbf{p}$ 守恒，即散度定理 :eqref:`eq_mdl-dyn-divergence-theorem` 的离散对应物，并说明零外面流密度施加 :numref:`sec_mdl-continuity-equation` 的哪一条边界条件。
    1. 对 $\theta = 1$、$g = \sqrt{2}$ 与 $\delta = 0.05$ 建造 $\mathbf F$。从格子中心上的双模态混合 `p_t(x, 0.0)` 出发，用步长 $\Delta t = 10^{-3}$ 的前向 Euler 与步长 $\Delta t = 10^{-2}$ 的后向 Euler（backward Euler；每步一次 `np.linalg.solve`）积到 $t = 0.5$。把两个结果与 `p_t(x, 0.5)` 比较。
    1. 把前向 Euler 步从 $10^{-3}$ 增大，并找出在跑到 $t = 5$ 时保持稳定的最大步长，长到足以让舍入误差播种的不稳定模态增长。通过 :numref:`sec_mdl-stiffness-implicit` 的界 $\Delta t < 2/\nu$，把这一步与 $\mathbf F$ 的最负特征值 $-\nu$ 联系起来。当 $\delta$ 减半时极限如何改变？把它与练习 :exref:`ex_mdl-fokker-planck-probability-flow-laplacian-averaging`b 的条件比较。
    1. $d$ 维中每轴 $100$ 个格子的网格有 $100^d$ 个未知量。对 $d = 2$ 与 $d = 784$（$28 \times 28$ 图像的像素数）评估这一计数。这对扩散模型如何使用 Fokker–Planck 方程意味着什么？

   *改编自 :citet:`Sarkka.Solin.2019`，练习 5.3。*
   :exlabel:`ex_mdl-fokker-planck-probability-flow-grid`

1. **无散度速度场。** ● 设 $\mathbf R$ 是常数反对称 $d \times d$ 矩阵。
    1. 证明对每一个光滑正密度 $p$ 有 $\nabla \cdot (p\,\mathbf R\nabla \log p) = 0$。得出结论：对每一个 $\beta \in \mathbb{R}$，常微分方程 $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) + \beta \mathbf R \nabla \log p_t(\mathbf{x})$，其中 $\mathbf{u}_t$ 来自 :eqref:`eq_mdl-dyn-pf-velocity`，与概率流常微分方程有相同的边缘。
    1. 取平稳的二维 OU 过程，对所有 $t$ 有 $p_t = \mathcal{N}(\mathbf{0}, \frac{g^2}{2\theta} \mathbf I)$，以及 $\mathbf R = \left(\begin{smallmatrix}0&-1\\1&0\end{smallmatrix}\right)$。证明概率流速度消失，并描述修正常微分方程的轨迹。
    1. 现在把旋转放进随机微分方程本身：$\mathbb{R}^2$ 中的 $d\mathbf{X} = (-\theta \mathbf I + \beta \mathbf R)\mathbf{X}\,dt + g\,d\mathbf{W}$。用练习 :exref:`ex_mdl-fokker-planck-probability-flow-moments-weak-form`b 的协方差方程证明 $\frac{g^2}{2\theta} \mathbf I$ 对每一个 $\beta$ 都是平稳协方差，因此随机微分方程与 (b) 有相同的平稳密度。计算它的平稳流密度，即这个随机微分方程的流密度 :eqref:`eq_mdl-dyn-probability-current`。为什么练习 :exref:`ex_mdl-fokker-planck-probability-flow-stationary-density`a 迫使平稳流密度消失的论证在二维失败？
    1. 假定 $\mathbf{f} = -\nabla U$，因此 $\mathbf{u}_t$ 是梯度场。在所有其连续性方程 :eqref:`eq_mdl-dyn-continuity` 被 $p_t$ 求解的速度场 $\mathbf{w}$ 之中，证明 $\mathbf{u}_t$ 有最小动能 $\mathbb{E}_{p_t}\|\mathbf{w}\|^2$。Benamou–Brenier 表述 :cite:`Benamou.Brenier.2000` 还对路径 $p_t$ 最小化同一能量。
   :exlabel:`ex_mdl-fokker-planck-probability-flow-divergence-free`

1. **精确高斯逆向步。** ● 设 $p_t = \mathcal{N}(m_t, v_t)$ 是高斯 OU 边缘。在步长 $\tau$ 上，精确前向转移是 $X_{t+\tau} \mid X_t = x \sim \mathcal{N}(\alpha_\tau x, \sigma_\tau^2)$，其中 $\alpha_\tau = e^{-\theta\tau}$ 与 $\sigma_\tau^2 = \frac{g^2}{2\theta}(1 - e^{-2\theta\tau})$，由核 :eqref:`eq_mdl-dyn-ou-marginal`。
    1. 用高斯条件化证明

       $$X_t \mid X_{t+\tau} = y \;\sim\; \mathcal{N}\!\left(\frac{\sigma_\tau^2\, m_t + \alpha_\tau v_t\, y}{v_{t+\tau}},\; \frac{\sigma_\tau^2\, v_t}{v_{t+\tau}}\right).$$

       这里 $v_{t+\tau} = \alpha_\tau^2 v_t + \sigma_\tau^2$ 是时刻 $t + \tau$ 的边缘方差。
    1. 把均值与方差展开到 $\tau$ 的一阶，并恢复逆向步 :eqref:`eq_mdl-dyn-reverse-step`，包括得分前面的完整因子 $g^2$。
   :exlabel:`ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step`

1. [code] **放置步。** ● 函数 `em_reverse_width` 对任何时间网格返回逆向 Euler–Maruyama 在数据 $\mathcal N(2, 0.25)$ 上的精确输出宽度。正文比较了两个 $1{,}500$ 步的网格。
    1. 从 $600$ 步的均匀网格出发，只在 $t \le c$ 上把步细化十倍，对 $c \in \{0.1, 0.25, 0.5, 1, 2\}$。记录步数与宽度超额。十倍细化把来自细化部分的偏差除以十。用这一点计算 $600$ 步偏差中来自 $t \le c$ 上的步的份额。$t \le 0.1$ 上多少额外步做正文 $900$ 个额外均匀步的工作？正文点名这些步占主导的两个原因。在均匀网格上测量每一个：对离开 $t \in \{0.1, 0.5, 3\}$ 的单步，计算它从精确 $v_t$ 出发时所犯的 $V$ 中的误差，以及后来的步在 $t = 0$ 之前把这一误差乘上的因子。
    1. 以 $N = 1{,}500$ 步的预算，试网格 $t_i = T\,(i/N)^\rho$，对 $\rho \in \{1, 1.5, 2, 3, 4, 6\}$。哪个 $\rho$ 给出最小超额？为什么大的 $\rho$ 又变差？
    1. 平方网格 $\rho = 2$ 上的偏差是否仍关于 $1/N$ 为一阶？用 $N = 750$、$1{,}500$ 与 $3{,}000$ 核对。网格改变了什么，阶还是常数？
    1. 对更窄的数据 $v_0 = 0.01$ 重复 (b)，那里 $t = 0$ 的逆向漂移斜率是 $1 - 2/0.01 = -199$，并把每一个超额与目标宽度 $0.1$ 比较。最佳 $\rho$ 如何移动？这对某些方向方差小的数据暗示什么？（:numref:`sec_diffusion-samplers` 用噪声水平（noise level）中的幂律网格，把图像采样器的步挤向低噪声。）
   :exlabel:`ex_mdl-fokker-planck-probability-flow-step-placement`

1. [extended] **先验失配，常微分方程对随机微分方程。** ●● 采样器从参考 $q_T = \mathcal{N}(0, 1)$ 出发，而不是精确的 $p_T$。本项目比较逆向随机微分方程与逆向概率流常微分方程如何把那一失配带到 $t = 0$。用 :numref:`sec_mdl-time-reversal` 中逆向采样器的不相等权重 $w=(0.8, 0.2)$，它们使 $p_T$ 对小的 $T$ 明显不同于 $q_T$：把 `**uneven` 传给 `p_t`、`score_t`、`mixture_cdf` 与 `sample_p0`，并把 `score=lambda x, t: score_t(x, t, **uneven)` 传给 `pf_velocity`。
    1. 如正文那样跑 Anderson 的逆向随机微分方程，以及用 Heun 步的逆向时间概率流常微分方程，二者都从 $q_T$ 出发，对 $T \in \{0.25, 0.5, 1, 2, 3\}$，步长 $\Delta t = 0.005$。记录 $x < 0$ 的样本比例，其目标是 $0.8$。$T = 3$ 的随机微分方程是正文的那次运行。
    1. Anderson 定理对整个过程成立：从 $X_T = y$ 出发，逆向随机微分方程产生 $X_0 \sim p(x_0 \mid x_T = y)$。用这一点把随机微分方程的左边模态质量预测为 $p_T$ 的一个责任（:eqref:`eq_mdl-dyn-mixture-score`）对 $y \sim q_T$ 的期望。对常微分方程，用它从 $x_T$ 到 $x_0$ 的映射递增并把 $p_T$ 带到 $p_0$，并从标准正态累积分布函数以及 $p_T$ 与 $p_0$ 的累积分布函数预测左边模态质量。用求积评估两个预测，并与测量比较。
    1. 设 $q_0$ 是采样器输出的律。用 :numref:`sec_mdl-tv-pinsker` 的数据处理不等式证明常微分方程输出满足 $D_{\textrm{KL}}(q_0 \| p_0) = D_{\textrm{KL}}(q_T \| p_T)$，而随机微分方程输出满足 $D_{\textrm{KL}}(q_0 \| p_0) \le D_{\textrm{KL}}(q_T \| p_T)$。
    1. 对每一个 $T$，用求积计算 $D_{\textrm{KL}}(q_T \| p_T)$ 与随机微分方程的 $D_{\textrm{KL}}(q_0 \| p_0)$。后验 $p(x_0 \mid x_T = y)$ 是双分量高斯混合，其分量来自练习 :exref:`ex_mdl-fokker-planck-probability-flow-gaussian-reverse-step`a，因此 $q_0$ 是对 $y$ 的一维积分。在 $T = 1$，随机微分方程把失配缩小多少倍？
    1. 对族 :eqref:`eq_mdl-dyn-reverse-family` 中 $\lambda \in \{0, 0.5, 1, 2\}$ 的采样器，在 $T = 1$ 重复 (a) 的测量。当前向时域 $T$ 必须短时，你会用哪一个采样器？什么限制在固定步长下 $\lambda$ 可以有多大？
   :exlabel:`ex_mdl-fokker-planck-probability-flow-prior-mismatch`

[Discussions](https://d2l.discourse.group/t/36839)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §38.5]{.kicker}

Fokker–Planck 方程、逆向随机微分方程与概率流（The Fokker–Planck Equation, Reverse SDEs, and Probability Flow）<br>**边缘密度偏微分方程 · 得分函数 · 作为输运的扩散 · 概率流常微分方程 · Anderson 时间反演**
:::
:::

::: {.slide title="十万条随机路径画出完全相同的直方图（100,000 Random Paths Draw the Exact Same Histogram）"}
[动机]{.kicker}

在 Ornstein–Uhlenbeck 随机微分方程 $dX = -X\,dt + \sqrt{2}\,dW$ 下，每一条个别粒子路径都不可预测。然而从 $x_0 = 2$ 放出 $100{,}000$ 个粒子，每一次运行都产生完全相同的钟形直方图 $\mathcal{N}(2e^{-t}, 1 - e^{-2t})$：

@!fokker-planck-cloud-marginals

::: {.d2l-note}
**从随机路径到确定性密度：** 哪一个偏微分方程移动随机微分方程云的边缘密度 $p_t(\mathbf{x})$，我们怎样能从噪声到数据把那一密度演化倒着跑？
:::
:::

::: {.slide title="向量微积分：散度、拉普拉斯算子与分部积分（Vector Calculus: Divergence, Laplacian, and Parts）"}
[数学预备]{.kicker}

把粒子平均的 Itô 公式变成 $p_t(\mathbf{x})$ 的偏微分方程，依赖于三个多元算子：

::: {.cols .vc}
::: {.col}
- **散度（$\nabla \cdot \mathbf{u} = \sum_{i=1}^d \partial_i u_i$）：** 每单位体积的净流出（$\nabla\cdot(x_1, x_2) = 2$；纯旋转 $\nabla\cdot(-x_2, x_1) = 0$）。由**散度定理**，$\int_\Omega \nabla\cdot\mathbf{u}\,d\mathbf{x} = \oint_{\partial\Omega} \mathbf{u}\cdot\mathbf{n}\,dS$。
- **拉普拉斯算子（$\Delta \psi = \nabla \cdot \nabla \psi = \sum_{i=1}^d \partial_i^2 \psi$）：** 测量 $\psi(\mathbf{x})$ 位于其局部球面平均之下多少（$\bar{\psi}_r(\mathbf{x}) - \psi(\mathbf{x}) \approx \frac{r^2}{2d}\Delta\psi(\mathbf{x})$）。
- **分部积分：** 对在无穷远处衰减的场，移动 $\nabla\cdot$ 翻转一次符号，而移动 $\Delta$ 翻转两次：
  $$\int \psi\,(\nabla\cdot\mathbf{u})\,d\mathbf{x} = -\int \nabla\psi \cdot \mathbf{u}\,d\mathbf{x}, \quad \int \psi\,\Delta p\,d\mathbf{x} = \int p\,\Delta\psi\,d\mathbf{x}$$
:::

::: {.col .fig}
![](../img/mdl-dyn-divergence-boxes.svg)
:::
:::
:::

::: {.slide title="导出 Fokker–Planck，I：期望凸起演化（Deriving Fokker–Planck, I: Expected Bump Evolution）"}
[弱形式推导]{.kicker}

锯齿的随机微分方程路径 $\mathbf{X}_t$ 没有时间导数，但任何光滑、紧支测试函数（“凸起”）$\phi: \mathbb{R}^d \to \mathbb{R}$ 的期望 $\mathbb{E}[\phi(\mathbf{X}_t)]$ 关于时间可微：

1. **应用多元 Itô 公式：** 沿 $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W}$，$(dW)^2 = dt$ 校正加上 $\frac{1}{2}g(t)^2\Delta\phi$：
   $$d\phi(\mathbf{X}_t) = \left(\nabla\phi(\mathbf{X}_t) \cdot \mathbf{f}(\mathbf{X}_t, t) + \frac{1}{2}g(t)^2\,\Delta\phi(\mathbf{X}_t)\right)dt + g(t)\,\nabla\phi(\mathbf{X}_t) \cdot d\mathbf{W}_t$$
2. **对所有路径取期望：** 因为 Itô 积分均值为零（$\mathbb{E}[\int g\nabla\phi \cdot d\mathbf{W}] = 0$），随机项完全掉出去：
   $$\frac{d}{dt}\mathbb{E}\!\left[\phi(\mathbf{X}_t)\right] = \mathbb{E}\!\left[\nabla\phi(\mathbf{X}_t) \cdot \mathbf{f}(\mathbf{X}_t, t) + \frac{1}{2}g(t)^2\,\Delta\phi(\mathbf{X}_t)\right]$$
:::

::: {.slide title="导出 Fokker–Planck，II：分部积分（Deriving Fokker–Planck, II: Integration by Parts）"}
[密度偏微分方程]{.kicker}

::: {.cols .vc}
::: {.col}
通过分部积分把导数从测试凸起 $\phi(\mathbf{x})$ 移到 $p_t(\mathbf{x})$ 上，得到 **Fokker–Planck 偏微分方程**：

$$\partial_t p_t(\mathbf{x}) = -\nabla \cdot \big(\mathbf{f}(\mathbf{x}, t)\,p_t(\mathbf{x})\big) + \frac{1}{2}g(t)^2\,\Delta p_t(\mathbf{x})$$

- **两个竞争算子：** 一阶**平流** $-\nabla\cdot(\mathbf{f}p_t)$ 沿漂移 $\mathbf{f}$ 输运质量，而二阶**扩散** $\tfrac12 g^2\Delta p_t$ 把峰抹进谷。
:::

::: {.col .fig}
@fig:ch38-dyn-fp-weak-derivation
:::
:::
:::

::: {.slide title="平流对扩散与热方程（Advection vs. Diffusion and the Heat Equation）"}
[物理解释]{.kicker}

$\partial_t p_t = -\nabla\cdot(\mathbf{f}p_t) + \frac{1}{2}g(t)^2\Delta p_t$ 右边的每一个算子以互补方式重塑概率云：

- **平流（$-\nabla\cdot(\mathbf{f}p_t)$）：** 一阶确定性漂移输运。凡是向量场 $\mathbf{f}$ 带进小盒子的概率质量多于带出的，它就增加密度。
- **扩散（$\frac{1}{2}g(t)^2\Delta p_t$）：** 二阶拉普拉斯抹平，即在密度层次上看见的 Itô 的 $(dW)^2 = dt$ 校正。它降低峰（$\Delta p_t < 0$）并填谷（$\Delta p_t > 0$）。
- **热方程（$\mathbf{f} = \mathbf{0}$）：** 关掉漂移留下 $\partial_t p_t = \frac{1}{2}g(t)^2\Delta p_t$。任何各向同性高斯 $\mathcal{N}(\mathbf{m}, v_t\mathbf{I})$ 以线性增长的方差 $v_t = v_0 + \int_0^t g(\tau)^2\,d\tau$ 求解它（在 $x=0, t=1, g=1$，$\partial_t p$ 与 $\frac{1}{2}\partial_{xx}p$ 都等于 $-\frac{1}{2\sqrt{2\pi}} \approx -0.1995$）。
:::

::: {.slide title="Ornstein–Uhlenbeck 的高斯矩常微分方程（Gaussian Moment ODEs for Ornstein–Uhlenbeck）"}
[精确矩闭合]{.kicker}

::: {.cols .vc}
::: {.col}
把高斯拟设 $p(x, t) = \mathcal{N}(x; m(t), v(t))$ 代入一维 OU 的 Fokker–Planck 偏微分方程 $\partial_t p = \theta\partial_x(xp) + \tfrac12 g^2\partial_{xx}p$，把偏微分方程约化为两个标量常微分方程：

$$\dot{m} = -\theta m, \qquad \dot{v} = g^2 - 2\theta v$$

- **平稳平衡（$\dot{m} = \dot{v} = 0$）：** 在 $m_\infty = 0$ 与 $v_\infty = \frac{g^2}{2\theta}$，向内漂移压缩处处抵消向外拉普拉斯扩散。
:::

::: {.col .fig}
@fig:ch38-dyn-ou-moment-odes
:::
:::
:::

::: {.slide title="Fokker–Planck 的线性与混合边缘（Linearity of Fokker–Planck and Mixture Marginals）"}
[双模态基准]{.kicker}

因为 Fokker–Planck 偏微分方程关于 $p_t$ 线性，高斯解的任何凸混合 $p_0(x) = \sum_k w_k \mathcal{N}(x; \mu_k, v_{0,k})$ 通过把矩常微分方程独立地用到每一个分量上而演化：

$$p_0 = \frac{1}{2}\mathcal{N}(-2, 0.25) + \frac{1}{2}\mathcal{N}(2, 0.25) \;\xrightarrow{\text{OU }(\theta=1, g=\sqrt{2})}\; p_t = \frac{1}{2}\mathcal{N}\!\left(-2e^{-t}, 1 - 0.75e^{-2t}\right) + \frac{1}{2}\mathcal{N}\!\left(+2e^{-t}, 1 - 0.75e^{-2t}\right)$$

@!fokker-planck-ou-residual

::: {.d2l-note}
把空间网格从 $4{,}001$ 点加倍到 $8{,}001$ 点，在每一个时刻 $t$ 把中心差分偏微分方程残差除以 $4.0\times$，确认二阶模板收敛到零。
:::
:::

::: {.slide title="得分函数：指向对数密度的上坡（The Score Function: Pointing Uphill on Log-Density）"}
[得分场]{.kicker}

概率密度 $p_t(\mathbf{x})$ 的**得分**是它的对数密度关于状态 $\mathbf{x}$ 的梯度：

$$\mathbf{s}_t(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_t(\mathbf{x}) = \frac{\nabla_{\mathbf{x}} p_t(\mathbf{x})}{p_t(\mathbf{x})}$$

::: {.cols .vc}
::: {.col}
- **高斯得分是线性弹簧：** 对 $p(\mathbf{x}) = \mathcal{N}(\mathbf{x}; \boldsymbol{\mu}, v\mathbf{I})$，
  $$\nabla_{\mathbf{x}}\log p(\mathbf{x}) = -\frac{\mathbf{x} - \boldsymbol{\mu}}{v}$$
  以刚度 $1/v$ 把粒子拉向均值 $\boldsymbol{\mu}$。
- **临界点与尾部：** $\mathbf{s}_t(\mathbf{x}) = \mathbf{0}$ 在 $p_t$ 的模态、局部极小与鞍点，而 $\|\mathbf{s}_t(\mathbf{x})\|$ 在低密度谷与远尾最大，那里 $\log p_t$ 陡峭改变。
:::

::: {.col .narrow}
![](../img/mdl-dyn-score-field.svg)
:::
:::
:::

::: {.slide title="高斯混合的闭式得分（Closed-Form Score of a Gaussian Mixture）"}
[责任加权弹簧]{.kicker}

对混合 $p(x) = \sum_k w_k N_k(x)$，高斯分量 $N_k(x) = \mathcal{N}(x; \mu_k, v_k)$，对 $\log p(x)$ 求导把得分表达为个别分量弹簧的后验加权平均：

$$\nabla\log p(x) = \sum_{k} r_k(x)\left(-\frac{x - \mu_k}{v_k}\right), \qquad r_k(x) = \frac{w_k N_k(x)}{\sum_j w_j N_j(x)} = P(\text{component } k \mid x)$$

- **对称双模态公式（$w_1 = w_2 = \frac{1}{2}$，$\mu_k = \pm\mu$，$v_k = v_0$）：** 责任简化为逻辑斯谛 sigmoid，给出双曲正切得分：
  $$s_0(x) = \frac{\mu\tanh(\mu x / v_0) - x}{v_0} = 8\tanh(8x) - 4x \qquad (\mu = 2, v_0 = 0.25)$$
- **双模态判据：** 原点 $x = 0$ 有斜率 $s_0'(0) = \frac{\mu^2 - v_0}{v_0^2} = 60 > 0$（每当 $\mu^2 > v_0$，分开 $\approx \pm 2$ 处两个模态的密度极小值；当 $\mu_t^2 \le v_t$ 时模态合并成一个）。
:::

::: {.slide title="核对混合得分及其谷几何（Verifying the Mixture Score and Its Valley Geometry）"}
[数值核对]{.kicker}

把一般 softmax 责任得分 `score_t(x, 0)` 与解析 `tanh` 公式比较，确认机器精度一致，并突出中心谷上陡峭的回复力：

@!fokker-planck-mixture-score
:::

::: {.slide title="概率守恒与连续性方程（Conservation of Probability and Continuity Equation）"}
[确定性输运]{.kicker}

当粒子沿常微分方程速度场 $\dot{\mathbf{x}} = \mathbf{u}(\mathbf{x}, t)$ 确定性移动时，概率质量守恒。每单位面积、单位时间穿过曲面的通量是**概率流密度** $\mathbf{j}(\mathbf{x}, t) = q_t(\mathbf{x})\mathbf{u}(\mathbf{x}, t)$：

::: {.cols .vc}
::: {.col}
- **积分质量平衡：** 由散度定理，任何区域 $\Omega$ 内部概率的变化率等于边界净流出的负值：
  $$\frac{d}{dt}\int_\Omega q_t\,d\mathbf{x} = -\oint_{\partial\Omega} \mathbf{j}\cdot\mathbf{n}\,dS = -\int_\Omega \nabla\cdot(q_t\mathbf{u})\,d\mathbf{x}$$
- **连续性方程：** 逐点守恒要求：
  $$\partial_t q_t + \nabla \cdot (q_t\,\mathbf{u}) = 0$$
- **沿特征线的对数密度：** 展开 $\nabla\cdot(q_t\mathbf{u}) = \mathbf{u}\cdot\nabla q_t + q_t\nabla\cdot\mathbf{u}$ 恢复 Liouville 迹法则 $\frac{d}{dt}\log q_t(\mathbf{x}(t)) = -\nabla\cdot\mathbf{u}(\mathbf{x}(t), t)$。
:::

::: {.col .fig}
![](../img/mdl-dyn-fokker-planck-flux.svg)
:::
:::
:::

::: {.slide title="关键恒等式：把扩散改写为输运（The Key Identity: Rewriting Diffusion as Transport）"}
[连接随机微分方程与常微分方程]{.kicker}

::: {.cols .vc}
::: {.col}
用 $\nabla p_t = p_t\nabla\log p_t$ 把二阶拉普拉斯算子 $\tfrac12 g^2\Delta p_t$ 转换成一阶输运散度：

$$\partial_t p_t + \nabla \cdot \big(p_t\,\mathbf{u}_t\big) = 0, \qquad \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2\,\nabla\log p_t(\mathbf{x})$$

- **概率流速度 $\mathbf{u}_t$：** 在边缘密度层次上，随机布朗踢表现得与把概率推向山下的确定性速度 $-\tfrac12 g^2\nabla\log p_t$ 完全相同。
:::

::: {.col .fig}
@fig:ch38-dyn-laplacian-to-score-flow
:::
:::
:::

::: {.slide title="算出的例子：把热方程作为流求解（Worked Example: Solving the Heat Equation as a Flow）"}
[向外概率流]{.kicker}

考虑从 $p_0 = \mathcal{N}(0, v_0)$ 出发的纯布朗运动（$\mathbf{f} = \mathbf{0}, g = 1$），因此 $p_t = \mathcal{N}(0, v_t)$，其中 $v_t = v_0 + t$，得分 $\nabla\log p_t(x) = -x/v_t$：

::: {.cols .vc}
::: {.col}
- **向外流速度：**
  $$u_t(x) = -\frac{1}{2}g^2\nabla\log p_t(x) = \frac{x}{2v_t} = \frac{x}{2(v_0 + t)}$$
- **精确常微分方程轨迹：** 在 $\dot{x} = \frac{x}{2(v_0 + t)}$ 中分离变量，给出光滑、不相交的射线：
  $$x(t) = x(0)\sqrt{\frac{v_0 + t}{v_0}}$$
- **同一直方图，不同路径：** 对 $v_0 = 1$、在 $t = 3$，常微分方程把每一个粒子确定性拉伸 $\sqrt{4} = 2\times$，匹配锯齿布朗路径的 $\mathcal{N}(0, 4)$ 边缘。
:::

::: {.col .fig}
![](../img/mdl-dyn-diffusion-outward-flow.svg)
:::
:::
:::

::: {.slide title="模拟热流：布朗踢对 Heun 常微分方程（Simulating the Heat Flow: Brownian Kicks vs. Heun ODE）"}
[数值核对]{.kicker}

从 $20{,}000$ 次抽取 $z \sim \mathcal{N}(0, 1)$ 出发，加上布朗增量 $\mathcal{N}(0, 3)$，以及用 Heun 方法积分 $\dot{x} = \frac{x}{2(1+t)}$，都在 $T = 3$ 产生 $\mathcal{N}(0, 2^2)$ 云：

@!fokker-planck-diffusion-identity
:::

::: {.slide title="概率流常微分方程：随机微分方程的确定性孪生（The Probability-Flow ODE: Deterministic Twin of an SDE）"}
[概率流常微分方程]{.kicker}

对任何随机微分方程 $d\mathbf{X} = \mathbf{f}(\mathbf{X}, t)\,dt + g(t)\,d\mathbf{W}$，定义速度为 $\mathbf{u}_t$ 的常微分方程，得到一个确定性过程，它在每一瞬间 $t \in [0, T]$ 共享完全相同的边缘密度 $p_t(\mathbf{x})$：

$$\frac{d\mathbf{x}}{dt} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2\,\nabla_{\mathbf{x}}\log p_t(\mathbf{x})$$

- **边缘为什么匹配：** 因为 $\mathbf{u}_t$ 满足 $\partial_t p_t + \nabla\cdot(p_t\mathbf{u}_t) = 0$，常微分方程密度 $q_t$ 与随机微分方程密度 $p_t$ 从 $q_0 = p_0$ 服从完全相同的连续性方程，因此 $\log q_t$ 与 $\log p_t$ 沿每一条特征轨迹以同一速率 $-\nabla\cdot\mathbf{u}_t$ 改变。
- **精确似然评估：** 把 Liouville 迹法则从 $0$ 积到 $T$，把任何基于得分的扩散模型变成连续正规化流（continuous normalizing flow）：
  $$\log p_0(\mathbf{x}(0)) = \log p_T(\mathbf{x}(T)) + \int_0^T \nabla \cdot \mathbf{u}_t(\mathbf{x}(t))\,dt$$
:::

::: {.slide title="在混合上比较随机微分方程与概率流常微分方程边缘（Comparing SDE and PF-ODE Marginals on the Mixture）"}
[双模态演化]{.kicker}

从我们的双模态混合 $p_0 = \frac{1}{2}\mathcal{N}(-2, 0.25) + \frac{1}{2}\mathcal{N}(2, 0.25)$ 演化 $20{,}000$ 个粒子，经 OU 随机微分方程上的 Euler–Maruyama 对概率流常微分方程上的 Heun 方法：

@!fokker-planck-pf-ode-overlay
:::

::: {.slide title="在混合上比较随机微分方程与概率流常微分方程边缘（续）（Comparing SDE and PF-ODE Marginals on the Mixture (cont.)）"}
[双模态演化]{.kicker}

::: {.d2l-note}
为什么 `KS(ODE)` 在每一个 $t$ 都相同？在一维，常微分方程流映射 $\Phi_t$ 严格递增，并把真正的累积分布函数 $F_0$ 映到 $F_t$，因此它输运初始样本的经验分位数，而不加上任何随机重采样噪声。
:::
:::

::: {.slide title="时间反演：倒着访问前向边缘（Time Reversal: Visiting Forward Marginals Backward）"}
[生成反演]{.kicker}

前向随机微分方程把数据 $p_0$ 抹成噪声 $p_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$（在 $t^* \approx 0.78$ 合并两个模态）。我们怎样能从右到左（$t: T \to 0$）跑过程，从噪声生成数据？

![](../img/mdl-dyn-forward-reverse.svg)

- **为什么这里向后热流是可能的：** 从未知剖面反向求解原始热方程 $\partial_t p = \frac{1}{2}g^2\Delta p$ 是不适定的。相反，前向边缘 $p_t$ **已经固定**，它们的得分 $\nabla\log p_t$ 提供撤销抹平的精确上坡回复力。
:::

::: {.slide title="单次向后步上的无穷小贝叶斯法则（Infinitesimal Bayes' Rule on a Single Backward Step）"}
[导出逆向漂移]{.kicker}

::: {.cols .vc}
::: {.col}
由贝叶斯法则，$p(\mathbf{x}_t = \mathbf{x} \mid \mathbf{x}_{t+\tau} = \mathbf{y}) \propto p(\mathbf{y} \mid \mathbf{x})\,p_t(\mathbf{x})$。展开 $\log p_t(\mathbf{x}) \approx \log p_t(\mathbf{y}) + (\mathbf{x} - \mathbf{y})\cdot\nabla\log p_t(\mathbf{y})$ 并在高斯指数中配方，把向后均值移动 $+g^2\tau\nabla\log p_t(\mathbf{y})$，得到 **Anderson 的逆向时间随机微分方程**（$t : T \to 0$）：

$$d\mathbf{X} = \Big[\mathbf{f}(\mathbf{X}, t) - g(t)^2\,\nabla_{\mathbf{x}}\log p_t(\mathbf{X})\Big]\,dt + g(t)\,d\bar{\mathbf{W}}$$
:::

::: {.col .fig}
@fig:ch38-dyn-anderson-bayes-tilt
:::
:::
:::

::: {.slide title="Anderson 的逆向时间随机微分方程与因子二（Anderson's Reverse-Time SDE and the Factor of Two）"}
[逆向时间扩散]{.kicker}

取连续极限 $\tau \to 0$ 给出 **Anderson 的逆向时间随机微分方程**，从 $t = T$ 向后积到 $t = 0$：

$$d\mathbf{X} = \Big[\mathbf{f}(\mathbf{X}, t) - g(t)^2\,\nabla_{\mathbf{x}}\log p_t(\mathbf{X})\Big]\,dt + g(t)\,d\bar{\mathbf{W}}$$

- **前向倒转时钟（$\bar{t} = T - t \in [0, T]$）：** 在 $\bar{t}$ 向前迈步（$d\bar{t} = -dt > 0$）否定确定性漂移，同时保持噪声幅度 $g$：
  $$d\mathbf{Y}_{\bar{t}} = \Big[-\mathbf{f}(\mathbf{Y}_{\bar{t}}, T - \bar{t}) + g(T - \bar{t})^2\,\nabla\log p_{T-\bar{t}}(\mathbf{Y}_{\bar{t}})\Big]\,d\bar{t} + g(T - \bar{t})\,d\mathbf{W}_{\bar{t}}$$
- **平稳 OU 上的健全核对（$p_t \equiv \mathcal{N}(0, 1)$，$f = -x$，$g = \sqrt{2}$，$s_t = -x$）：**
  - **概率流常微分方程：** $u_t(x) = f - \frac{1}{2}g^2 s_t = -x - 1(-x) = 0$（粒子静止）。
  - **$\bar{t}$ 中的逆向随机微分方程：** 漂移是 $-f + g^2 s_t = +x + 2(-x) = -x$，噪声 $\sqrt{2}$（平稳 OU 是它自己的时间反演）。若只用 $\frac{1}{2}g^2$，逆向漂移会是 $0$，云会像纯布朗运动那样爆炸。
:::

::: {.slide title="共享边缘的 λ 族逆向采样器（The λ-Family of Reverse Samplers Sharing Marginals）"}
[统一常微分方程与随机微分方程采样器]{.kicker}

为什么逆向随机微分方程携带概率流常微分方程（$\frac{1}{2}g^2\nabla\log p_t$）得分校正（$g^2\nabla\log p_t$）的**两倍**？二者都属于噪声幅度为 $\lambda g$（$\lambda \ge 0$）的单参数逆向过程族：

::: {.cols .vc}
::: {.col}
- **逆向族漂移（$t: T \to 0$）：**
  $$\mathbf{b}_\lambda(\mathbf{x}, t) = \mathbf{f}(\mathbf{x}, t) - \frac{1 + \lambda^2}{2}g(t)^2\,\nabla\log p_t(\mathbf{x})$$
- **为什么需要两半：** 在倒转时钟 $\bar{t} = T - t$ 里，第一个 $+\frac{1}{2}g^2\nabla\log p_t$ 撤销前向 Fokker–Planck 抹平（$\lambda = 0$，**概率流常微分方程**）。注入逆向噪声 $\lambda g\,d\mathbf{W}_{\bar{t}}$ 加上新的拉普拉斯抹平 $+\frac{\lambda^2}{2}g^2\Delta p_t$，这需要额外的 $+\frac{\lambda^2}{2}g^2\nabla\log p_t$ 上坡拉力来抵消（$\lambda = 1$，**Anderson 的逆向随机微分方程**）。
:::

::: {.col .fig}
![](../img/mdl-dyn-lambda-family.svg)
:::
:::
:::

::: {.slide title="从对称噪声生成不对称模态（Generating Asymmetric Modes From Symmetric Noise）"}
[逆向时间采样]{.kicker}

从 $T = 3$ 的对称先验噪声 $\mathcal{N}(0, 1)$ 出发 $20{,}000$ 个粒子，并在**不对称**混合 $p_0 = 0.8\,\mathcal{N}(-2, 0.25) + 0.2\,\mathcal{N}(2, 0.25)$ 上把 Anderson 的逆向随机微分方程积到 $t = 0$：

@!fokker-planck-reverse-sde
:::

::: {.slide title="从对称噪声生成不对称模态（续）（Generating Asymmetric Modes From Symmetric Noise (cont.)）"}
[逆向时间采样]{.kicker}

- **得分何时分配 $80\%$ / $20\%$ 模态权重？**
  - **不是在 $t = 0$：** 在每一个模态里，$r_k(x) \in \{0, 1\}$，因此 $s_0(x) \approx -(x \pm 2)/0.25$ 对混合权重 $(0.8, 0.2)$ 盲目。
  - **不是在 $t = 3$：** 两个分量在 $\mathcal{N}(0, 1)$ 附近重叠，因此它们的弹簧几乎重合。
  - **在中间噪声（$t \approx 1$）：** 等责任分水岭 $x_t^* = \frac{v_t}{2m_t}\ln\frac{0.8}{0.2}$ 扫过 $+0.85$，当两个峰分开时，把 $x \in (0, 0.85)$ 的粒子导向更重的左边模态。
:::

::: {.slide title="离散化偏差与 t = 0 附近的步放置（Discretization Bias and Step Placement Near t = 0）"}
[求解器步在哪里最要紧]{.kicker}

在单个高斯模态 $\mathcal{N}(2, 0.25)$（$\text{true width} = 0.5$）上跟踪逆向 Euler–Maruyama 的精确方差递归，在没有蒙特卡洛噪声的情况下分离离散化偏差：

@!mdl-fokker-planck-probability-flow-reverse-time-sampling-1

- **$97\%$ 的偏差来自 $t \le 0.5$：** 只在逆向运行的最后六分之一（$t \in [0, 0.5]$）把步细化 $10\times$，把宽度超额从 $0.0047$ 降到 $0.0006$。
- **两个复合原因：** (1) 逆向漂移斜率 $\kappa_t = \theta - g^2/v_t$ 在 $t = 0$ 最陡（$1 - 2/0.25 = -7$ 对照 $t = T$ 附近的 $-1$），以及 (2) 大 $t$ 的早期误差被后来每一步因子 $(1 + \kappa_t\Delta t)^2 < 1$ 收缩，而 $t = 0$ 附近的误差未经衰减到达输出。
:::

::: {.slide title="概念检查：Fokker–Planck、得分与时间反演（Concept Check: Fokker–Planck, Scores, and Time Reversal）"}
[概念检查]{.kicker}

检验你对密度演化与逆向时间过程的理解：

1. **窄高斯的得分：** 对 $p(x) = \mathcal{N}(x; 3, 0.1^2)$，在 $x = 3.2$ 得分 $s(x) = \nabla_x \log p(x)$ 是什么，它指向哪一边？
2. **自定义逆向噪声（$\lambda = \sqrt{3}$）：** 若 $d\mathbf{X} = \mathbf{f}\,dt + g\,d\mathbf{W}$ 的逆向时间采样器注入幅度为 $\sqrt{3}\,g$ 的噪声，它必须用什么漂移 $\mathbf{b}(\mathbf{x}, t)$ 才能保持精确边缘 $p_t$？
3. **$t = T$ 的先验失配：** 为什么 Anderson 的逆向随机微分方程（$\lambda = 1$）从 $T = 3$ 的 $\mathcal{N}(0, 1)$ 恢复 $0.8 / 0.2$ 模态权重，比确定性概率流常微分方程（$\lambda = 0$）更准确？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $s(x) = -\frac{x - 3}{0.01} = -100(x - 3)$，因此 $s(3.2) = -20$，强烈指向左边（回到模态 $\mu = 3$）。
2. 用 $\mathbf{b}_\lambda = \mathbf{f} - \frac{1+\lambda^2}{2}g^2\nabla\log p_t$，取 $\lambda^2 = 3$，给出 $\mathbf{b}_{\sqrt{3}} = \mathbf{f} - 2g^2\nabla\log p_t$。
3. 在有限 $T = 3$，$p_T$ 仍有均值 $-1.2e^{-3} \approx -0.06 \ne 0$。因为概率流常微分方程是确定性双射，它把失配的 $\mathcal{N}(0, 1)$ 起点的精确累积分布函数分位数一直保持到 $t = 0$，而逆向随机微分方程的噪声注入混合并洗掉初始先验失配。
:::
:::

::: {.slide title="小结：Fokker–Planck、概率流与反演（Summary: Fokker–Planck, Probability Flow, and Reversal）"}
[要点]{.kicker}

| 方程 / 对象 | 数学形式 | 生成建模角色 |
| :--- | :--- | :--- |
| **Fokker–Planck 偏微分方程** | $\partial_t p_t = -\nabla\cdot(\mathbf{f}p_t) + \frac{1}{2}g(t)^2\Delta p_t$ | 随机微分方程边缘密度 $p_t(\mathbf{x})$ 的确定性演化 |
| **得分函数** | $\mathbf{s}_t(\mathbf{x}) = \nabla_{\mathbf{x}}\log p_t(\mathbf{x}) = \frac{\nabla p_t(\mathbf{x})}{p_t(\mathbf{x})}$ | 指向对数密度的上坡；反演所需的唯一未知量 |
| **作为输运的扩散** | $\frac{1}{2}g^2\Delta p_t = \nabla\cdot\big(p_t \cdot \frac{1}{2}g^2\nabla\log p_t\big)$ | 把拉普拉斯抹平转换成连续性速度 $-\frac{1}{2}g^2\mathbf{s}_t$ |
| **概率流常微分方程** | $\dot{\mathbf{x}} = \mathbf{u}_t(\mathbf{x}) = \mathbf{f}(\mathbf{x}, t) - \frac{1}{2}g(t)^2\nabla\log p_t(\mathbf{x})$ | 共享全部随机微分方程边缘 $p_t$ 的确定性孪生；给出精确似然 |
| **Anderson 的逆向随机微分方程** | $d\mathbf{X} = \big[\mathbf{f}(\mathbf{X}, t) - g(t)^2\nabla\log p_t(\mathbf{X})\big]\,dt + g(t)\,d\bar{\mathbf{W}}$ | 从噪声 $p_T$ 生成数据 $p_0$；完整 $g^2$ 撤销前向 + 逆向噪声 |
| **$\lambda$ 采样器族** | 漂移 $\mathbf{f} - \frac{1+\lambda^2}{2}g^2\nabla\log p_t$，噪声 $\lambda g$ | 在确定性常微分方程（$\lambda=0$）与逆向随机微分方程（$\lambda=1$）之间插值 |
:::
