# 少步生成（Few-Step Generation）
:label:`sec_diffusion-few-step`

扩散模型（diffusion model）抽一个样本，要一次又一次地调用它的网络。:numref:`sec_diffusion-samplers` 的采样器（sampler）把祖先链（ancestral chain）的上千次调用降到大约五十次，:numref:`sec_diffusion-latent` 的潜在模型（latent model）又让每一次调用更便宜，可五十次仍然是五十次，而生成对抗网络（generative adversarial network, GAN）的生成器（generator）（:numref:`chap_gans`）只需要一次。为什么不迈出单独的一大步？这一步会失败，而且不是因为缺少一个好的网络：即便速度场（velocity field）是精确的，概率流常微分方程（probability-flow ODE）的一步 Euler 也会把每一个起点送到数据的均值（:numref:`sec_diffusion-integration`）。对三个团块的混合（mixture），那个点落在团块之间，那里没有数据。

速度（velocity）告诉采样器往哪边动；一步则需要知道自己会停在哪里。因此我们让网络去学常微分方程的解，而不是它的右端项（right-hand side）：一张映射，把某一时刻的点送到其轨迹（trajectory）在更早时刻所在的位置。:citet:`Song.Dhariwal.Chen.ea.2023` 把训练好的扩散模型，即*教师*（teacher），蒸馏（distillation）进一个新网络，即*学生*（student），从而学会跳到数据的那一跳，并把这个学生叫做*一致性模型*（consistency model）。:citet:`Geng.Deng.Bai.ea.2025` 只从数据学会跨越任意区间的跳跃，并把这个方法叫做*平均流*（MeanFlow）。训练（training）仍然是用一个网络做的回归（regression），而且同一份噪声总给出同一样本，因此可以把学生与它的教师逐张图像比较。:numref:`sec_gan_beyond` 走的是另一条路，对着一个评论家（critic）训练一步生成器；我们在末尾回到那条路线。先看一步与少数几步 Euler 步错在哪里，再为两种方法推导同一个损失，并在一直沿用的例子和 Fashion-MNIST 上训练学生。

```{.python .input #few-step-few-step-generation}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #few-step-few-step-generation}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #few-step-few-step-generation-2}
%%tab pytorch
import copy
```

```{.python .input #few-step-few-step-generation-1}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # tf32 matmuls on tensor cores
```

## 长的 Euler 步（Long Euler Steps）

在精确场上，长的 Euler 步只犯一个错：轨迹在弯曲，它却沿着切线（tangent）走。在 $t = 1$，这个误差大到了极点：从每一个起点出发，速度都指向数据的均值，长度为 1 的一步就落在那里（:numref:`sec_diffusion-integration`）。后面的步从已经开始选定某个模式（mode）的点出发，瞄得更准，但每一步仍然斜切过曲线。

### 精确场上的 Euler 步（Euler Steps on the Exact Field）

:numref:`sec_diffusion-integration` 展示过一步、十步和一百步；两步和四步会留下什么？`mix.velocity` 计算混合的精确场，`d2l.make_pred` 把它变成 `d2l.ode_sample` 所积分的预测器，我们从同样的 20,000 个高斯（Gaussian）起点出发，用 1、2、4 和 10 步跑 Euler 法。两步和四步那两行，是本节的学生必须超过的基线（baseline）。

```{.python .input #few-step-the-average-where-the-data-are-not}
%%tab pytorch
device = d2l.try_gpu()
mix = d2l.GaussianMixture.three_modes(device)
lin = d2l.GaussianPath.linear()
pred_exact = d2l.make_pred(mix.velocity, lin, 'velocity')
torch.manual_seed(0)
z = torch.randn(20_000, 2, device=device)
euler = {n: d2l.ode_sample(pred_exact, z, lin.sigma_bars(n))
         for n in (1, 2, 4, 10)}
for n, x in euler.items():
    s = mix.summary(x)
    print(f'{n:2d} Euler steps: weights {s["weights"]}, '
          f'stray {s["stray"]:.1%}')
d2l.scatter_panels([x[:2000] for x in euler.values()],
                   [f'{n} steps' for n in euler], data=mix.sample(2000),
                   size=2.4);
```

```{.python .input #few-step-the-average-where-the-data-are-not}
%%tab jax
mix = d2l.GaussianMixture.three_modes()
lin = d2l.GaussianPath.linear()
pred_exact = d2l.make_pred(mix.velocity, lin, 'velocity')
z = jax.random.normal(jax.random.key(0), (20_000, 2))
euler = {n: d2l.ode_sample(pred_exact, z, lin.sigma_bars(n))
         for n in (1, 2, 4, 10)}
for n, x in euler.items():
    s = mix.summary(x)
    print(f'{n:2d} Euler steps: weights {s["weights"]}, '
          f'stray {s["stray"]:.1%}')
d2l.scatter_panels([x[:2000] for x in euler.values()],
                   [f'{n} steps' for n in euler],
                   data=mix.sample(jax.random.key(1), 2000), size=2.4);
```

一步把每个样本都放在均值 $(-0.5, -0.7)$ 上，`summary` 把它计为游离（stray），并归到最近的模式，也就是最重的那个：于是权重（weight）是 1/0/0。两步能到达各个模式，但大约四分之一的样本留在模式之间，权重大约是 0.64/0.22/0.14，而不是 0.5/0.3/0.2。第一个半步仍然瞄着均值，而均值离最重的模式最近，于是那个模式的权重就上去了。四步仍留下大约 6.5% 的游离样本，十步大约 2%，而数据本身大约是 1%。场是精确的，多出来的部分就是这一步的误差。

### 回流（Reflow）

轨迹到底为什么会弯？每个训练样本用一条直线段，把一个数据点接到独立抽取的噪声向量上，但不同样本的线段彼此相交。在相交处，场把它们的方向做平均，而轨迹不能相交，于是彼此绕开（:numref:`sec_mdl-rectified-flow`）。曲率（curvature）来自噪声与数据的配对（pairing），而不是来自损失（loss）。

*回流* :cite:`Liu.Gong.Liu.2022` 改变这种配对。它把每个噪声向量，与训练好的模型从该向量走到的样本配成一对，再在这些配对上重新训练网络。每一条新线段都是旧模型某条轨迹的弦（chord）；那些轨迹从不相交，它们的弦也很少相交。:numref:`subsec_mdl-reflow` 证明，在精确场上，回流保持数据分布，并且从不增加传输代价（transport cost）；在双月（two-moons）数据上，回流后的模型一步 Euler，效果与原模型的很多步一样好。

训练出来的场削弱了这个保证。新的配对结束在模型的样本上，而不是数据上，因此回流后的模型继承原模型的误差：在双月上，它复现原模型的样本，缺陷也一并复现（:numref:`subsec_mdl-reflow`）；图像模型也以同样的方式，把样本的每一个缺陷传下去。每一轮还要付出一次训练，而 :citet:`Liu.Gong.Liu.2022` 最好的一步结果，仍然来自对回流后的模型做蒸馏。本节剩下的部分改的是网络输出什么，而不是数据怎样配对。

## 流映射（Flow Maps）

速度模型说的是轨迹指向哪边；流映射说的是它到达哪里。

### 速度的积分（The Integral of the Velocity）

把概率流常微分方程 $d\mathbf{x}_\tau / d\tau =
\mathbf{u}_\tau(\mathbf{x}_\tau)$，从点 $\mathbf{x}$、在时刻 $t$，积回到更早的时刻 $s \leq t$。它到达的那个点就是*流映射* $\Phi_{t \to s}(\mathbf{x})$。若场对 $\mathbf{x}$ 是利普希茨（Lipschitz）的，精确的流映射是一个双射（bijection）（:numref:`sec_mdl-vector-fields-trajectories`），而我们要的采样器就是 $\Phi_{1 \to 0}$。

沿轨迹 $\mathbf{x}_\tau$、穿过 $\mathbf{x}_t$ 积分这条常微分方程，就把流映射写成一个位移（displacement），

$$\Phi_{t \to s}(\mathbf{x}_t) = \mathbf{x}_t - \int_s^t \mathbf{u}_\tau(\mathbf{x}_\tau)\, d\tau = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s, t),$$
:eqlabel:`eq_diffusion-flow-map`

其中 $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ 是两个时刻之间、沿轨迹的*平均速度*（average velocity）。Euler 法用起点处的速度 $\mathbf{u}_t(\mathbf{x}_t)$ 代替它，误差随步长（step size）增长（:numref:`sec_mdl-euler-runge-kutta`）。在长度为零的区间上，两者一致，$\bar{\mathbf{u}}(\mathbf{x}, t, t) =
\mathbf{u}_t(\mathbf{x})$，因此预测 $\bar{\mathbf{u}}$ 的网络就是一个速度模型，只是多一个输入，即结束时刻。

最小的例子说明，平均速度知道而速度不知道的是什么。设数据是一维高斯，均值为 $m$，标准差（standard deviation）为 $\varsigma$。于是 $x_t$ 是高斯，均值为 $(1 - t)\,
m$，标准差为 $k_t = \sqrt{(1 - t)^2 \varsigma^2 + t^2}$。一维里轨迹不能彼此越过，因此这个流保持每个点的分位数（quantile）；对高斯而言，分位数由标准化位置 $(x - (1 - t) m) / k_t$ 固定。因此流映射是仿射（affine）的：

$$\Phi_{t \to s}(x) = (1 - s)\, m + \frac{k_s}{k_t} \big(x - (1 - t)\, m\big).$$

取 $m = 2$、$\varsigma = 0.5$，完整的一跳 $\Phi_{1 \to 0}(x) = 2 +
0.5\, x$ 把标准高斯噪声送到数据 $\mathcal{N}(2, 0.5^2)$，平均速度为 $\bar{u}(x, 0, 1) = 0.5\, x - 2$。起点处的速度是 $u_1(x) = x - 2$，它的 Euler 步对每一个 $x$ 都返回 2。平均速度只去掉一半噪声，因为噪声散布（spread）的一半必须留下来，成为数据的散布。

没有人能告诉网络 $\Phi$ 的值，它怎么学？靠一条只有真正的流映射才满足的恒等式（identity），再化成一个损失。沿一条轨迹移动这两个时刻，每一种方式对应一条恒等式（:numref:`fig_diffusion-flow-map`）。设 $\mathbf{x}_\tau$ 是穿过 $\mathbf{x}$、时刻为 $t$ 的轨迹，且 $s \leq r \leq t$。

*组合*恒等式（compositional identity）说，两次跳跃合成一次，$\Phi_{r \to s}(\Phi_{t \to r}(\mathbf{x})) = \Phi_{t \to s}(\mathbf{x})$。建立在它上面的损失不需要导数，只需要模型在一个中间时刻的值，而它的目标与构成它的那些较短跳跃一样准确。渐进蒸馏（progressive distillation）:cite:`Salimans.Ho.2022` 和捷径模型（shortcut model）:cite:`Frans.Hafner.Levine.ea.2025` 用的就是它。

*Lagrange* 恒等式（Lagrangian identity）固定起点、移动终点。映过去的点于是随着场移动，像一个粒子，$\partial_s \Phi_{t \to s}(\mathbf{x}) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}))$。建立在它上面的损失，需要跳跃落地之处的速度。一个训练样本只在它自己的 $\mathbf{x}_t$ 处给出条件速度（conditional velocity），因此必须由教师提供那里的速度，或者由流映射自己提供（练习 :exref:`ex_few-step-lagrangian`）。

*Euler* 恒等式（Eulerian identity）固定终点，并让起点沿轨迹滑动：同一条轨迹上的每一个点都映到同一个地方，

$$\frac{d}{dt} \Phi_{t \to s}(\mathbf{x}_t) = \partial_t \Phi_{t \to s}(\mathbf{x}_t) + \nabla_{\mathbf{x}} \Phi_{t \to s}(\mathbf{x}_t)\, \mathbf{u}_t(\mathbf{x}_t) = \mathbf{0}.$$
:eqlabel:`eq_diffusion-eulerian`

建立在它上面的损失需要一次雅可比–向量积（Jacobian-vector product, JVP），以及起点处的速度，而训练样本在那里恰好有一个；它的目标只涉及一对时刻，没有中间时刻，也没有步长。

在这个高斯例子里，三条都可以手算核对：比值 $k_s / k_t$ 可以复合；点 $\Phi_{t \to s}(x)$ 随 $s$ 变化时保持它的标准化位置，因此像流上的一个点那样移动；而标准化位置沿一条轨迹是常数。

![流映射。左：一维两个高斯混合的概率流常微分方程轨迹，从 $t = 1$ 的噪声（上）到 $t = 0$ 的数据（下）；从 $(\mathbf{x}_t, t)$ 到 $(\mathbf{x}_s, s)$ 的弦是流映射的一次跳跃。右，在一条轨迹上：经过 $r$ 的两次跳跃合成一次（组合）；起点固定在 $t$、终点在移动（Lagrange）；终点固定在 $s$、起点在移动（Euler）。](../img/mdl-diffusion-flow-map.svg)
:label:`fig_diffusion-flow-map`

再加上 $s = t$ 处的条件——那里映射是恒等映射（identity mapping），它对 $s$ 的斜率就是速度——每一条恒等式都决定了流映射。它们的差别只在于损失必须计算什么。组合最简单；Euler 恒等式是唯一既不需要中间时刻、也不需要跳跃落地处速度的那一条，它需要的是一次雅可比–向量积。一致性模型与 MeanFlow 用的都是 Euler 恒等式；:citet:`Boffi.Albergo.VandenEijnden.2025` 按它们所强制的恒等式，给少步方法归类。

### 一致性模型（Consistency Models）

第一种流映射方法只保留跳到数据的那一跳。*一致性模型* :cite:`Song.Dhariwal.Chen.ea.2023` 是一个网络 $f(\mathbf{x}, t)$，训练它在每一个时刻输出 $\Phi_{t \to 0}(\mathbf{x})$。它的训练条件是：输入沿轨迹移动时，输出不变，$\frac{d}{dt} f(\mathbf{x}_t, t) = \mathbf{0}$，且 $f(\mathbf{x}, 0) = \mathbf{x}$，也就是 Euler 恒等式 :eqref:`eq_diffusion-eulerian` 在 $s = 0$ 处。

在*一致性蒸馏*（consistency distillation）里，Song 等人让教师在网格的相邻时刻之间走一步常微分方程，并要求学生在这两个点上的输出一致。较早那个点上的输出充当目标；它被固定住，并用学生权重的移动平均（moving average）来计算。网格变细时，这个差除以步长，就变成上面那个导数，:citet:`Lu.Song.2025` 直接用它。*一致性训练*（consistency training）不需要教师：它用每个训练样本直线段的速度 $\boldsymbol\epsilon - \mathbf{x}_0$ 代替教师的速度，也就是流匹配（flow matching）的条件速度。

一致性模型求值一次就给出一个样本。第二次不能从 $t = 1$ 跳到 $t = 0.5$，因为模型只知道轨迹在哪里结束。它改为*重新加噪*（re-noising）：用新的噪声把样本移回 $t = 0.5$，$\mathbf{x}_{0.5} = 0.5\, \mathbf{x}_0 + 0.5\,
\boldsymbol\epsilon'$，再一次映到数据，出发点是轨迹弯得更少的地方。两个时刻都有的流映射不需要重新加噪：两次求值就是沿同一条轨迹的两次跳跃，样本仍然只依赖起始噪声。

### 平均速度与 MeanFlow 恒等式（Average Velocity and the MeanFlow Identity）

用平均速度把流映射写出来 :eqref:`eq_diffusion-flow-map`，就把 Euler 恒等式变成一个回归目标。把平均速度乘上它那段区间的长度，就得到速度的积分，再沿轨迹对 $t$ 求导，并把 $s$ 保持固定：

$$\frac{d}{dt} \Big[(t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s, t)\Big] = \frac{d}{dt} \int_s^t \mathbf{u}_\tau(\mathbf{x}_\tau)\, d\tau = \mathbf{u}_t(\mathbf{x}_t).$$

左边用乘积法则（product rule），就得到 :citet:`Geng.Deng.Bai.ea.2025` 的 *MeanFlow 恒等式*，

$$\bar{\mathbf{u}}(\mathbf{x}_t, s, t) = \mathbf{u}_t(\mathbf{x}_t) - (t - s)\, \frac{d}{dt} \bar{\mathbf{u}}(\mathbf{x}_t, s, t).$$
:eqlabel:`eq_diffusion-meanflow`

平均速度等于起点处的速度，再用起点沿轨迹滑动时平均值变化有多快来修正。把 :eqref:`eq_diffusion-flow-map` 代入 :eqref:`eq_diffusion-eulerian`，说明两条恒等式是同一条。全导数（total derivative）是 $\partial_t \bar{\mathbf{u}} + (\nabla_{\mathbf{x}} \bar{\mathbf{u}})\,
\mathbf{u}_t$，也就是网络 $(\mathbf{x}, t)
\mapsto \bar{\mathbf{u}}(\mathbf{x}, s, t)$ 与切向 $(\mathbf{u}_t, 1)$ 的雅可比–向量积；前向模式微分（forward-mode differentiation）把它和输出一起算出来，代价大约是一次反向传播（backward pass）。因此一个训练步比速度模型的一步大约多一次反向传播，有教师时还要加上教师的一次求值。

把网络回归到它的右端项，这条恒等式就变成一个损失；右端由网络自己算出来，并固定住。边际速度（marginal velocity）$\mathbf{u}_t$ 并不在手边，但有两个替代。教师提供估计 $\hat{\mathbf{u}}$，也就是对 $\mathbf{u}_t(\mathbf{x}_t)$ 的估计。没有教师时，就用训练样本的条件速度 $\boldsymbol\epsilon - \mathbf{x}_0$，理由与流匹配之所以成立相同。目标对速度是仿射的，既直接地，也经由雅可比–向量积的切向。对所有可能产生 $\mathbf{x}_t$ 的样本取平均，它因此就是把条件速度换成 $\mathbf{u}_t(\mathbf{x}_t)$ 之后的那个目标，而平方误差（squared error）的极小化子就是这个平均。把我们所用的速度写成 $\mathbf{u}_{\textrm{ref}}$，即*参考速度*（reference velocity），一个训练点上的损失是

$$
\begin{aligned}
\Big\| \bar{\mathbf{u}}_{\boldsymbol\theta}(\mathbf{x}_t, s, t) - \mathrm{sg}\Big[\mathbf{u}_{\textrm{ref}} - (t - s)\, \frac{d}{dt} \bar{\mathbf{u}}_{\boldsymbol\theta}(\mathbf{x}_t, s, t)\Big] \Big\|^2,
\end{aligned}
$$
:eqlabel:`eq_diffusion-flow-map-loss`

其中 $\mathrm{sg}$，即*停止梯度*（stop-gradient），标出求导时当作常数的量。刚才的平均论证需要它：那个论证成立，仅当网络只通过预测进入损失。若对目标也求导，网络就可以靠重塑目标里的雅可比来降低损失，那改变的是目标在样本之间变化多少，而不是去满足这条恒等式（练习 :exref:`ex_few-step-stop-gradient`）。推导的所有步骤里，这一步是重新实现时最容易弄错的，因为有它和没它的代码只差一次停止梯度调用。

:begin_tab:`pytorch`
这个调用是 `.detach()`。
:end_tab:

:begin_tab:`jax`
这个调用是 `jax.lax.stop_gradient`。
:end_tab:

这个损失留下两个选择：$\mathbf{u}_{\textrm{ref}}$ 从哪里来，以及结束时刻 $s$ 是自由的还是固定为零。主要方法落进这四种组合，不过有的用这个损失以外的办法强制恒等式，而且每一种都另有细节，:numref:`sec_diffusion-further-reading` 里有说明。

| 速度 $\mathbf{u}_{\textrm{ref}}$ | 单时间，$s = 0$ | 双时间，$s \leq t$ |
|---|---|---|
| 教师的 $\hat{\mathbf{u}}$ | 一致性蒸馏 | 流映射蒸馏（flow-map distillation） :cite:`Kim.Lai.Liao.ea.2024` |
| 样本的 $\boldsymbol\epsilon - \mathbf{x}_0$ | 一致性训练 | MeanFlow |
:label:`tab_diffusion-flow-map-methods`

在 $s = 0$，:eqref:`eq_diffusion-flow-map` 写成 $f(\mathbf{x}, t) =
\mathbf{x} - t\, \bar{\mathbf{u}}(\mathbf{x}, 0, t)$，因此左上角那一格就是 :citet:`Lu.Song.2025` 的连续时间形式下的一致性蒸馏。`flow_map_error` 在线性路径（linear path）上，为全部四种逐样本实现 :eqref:`eq_diffusion-flow-map-loss`：网络 `u` 计算 $\bar{\mathbf{u}}$，`teacher=None` 选用条件速度，调用者选定时间并取平均。

```{.python .input #few-step-average-velocity-and-the-meanflow-identity}
%%tab pytorch
def flow_map_error(u, teacher, x0, eps, s, t):  #@save
    """Per-example squared error of the average velocity u(x_t, s, t) against
    the stop-gradient target v - (t - s) du/dt; v from teacher, or eps - x0."""
    x_t = d2l.GaussianPath.linear().sample(x0, t, eps)
    if teacher is None:
        v = eps - x0
    else:
        with torch.no_grad():
            v = teacher(x_t, t)
    u_t, du_dt = torch.func.jvp(lambda x, r: u(x, s, r), (x_t, t),
                                (v, torch.ones_like(t)))
    gap = (t - s).reshape(-1, *[1] * (x0.dim() - 1))
    target = (v - gap * du_dt).detach()
    return ((u_t - target) ** 2).flatten(1).sum(1)
```

```{.python .input #few-step-average-velocity-and-the-meanflow-identity}
%%tab jax
def flow_map_error(u, teacher, x0, eps, s, t):  #@save
    """Per-example squared error of the average velocity u(x_t, s, t) against
    the stop-gradient target v - (t - s) du/dt; v from teacher, or eps - x0."""
    x_t = d2l.GaussianPath.linear().sample(x0, t, eps)
    v = (eps - x0 if teacher is None
         else jax.lax.stop_gradient(teacher(x_t, t)))
    u_t, du_dt = jax.jvp(lambda x, r: u(x, s, r), (x_t, t),
                         (v, jnp.ones_like(t)))
    gap = (t - s).reshape(-1, *[1] * (x0.ndim - 1))
    target = jax.lax.stop_gradient(v - gap * du_dt)
    return ((u_t - target) ** 2).reshape(x0.shape[0], -1).sum(1)
```

对 $t$ 的导数要穿过网络的时间特征（time feature），所以流映射用的时间特征比本章其余部分更慢。特征 $\sin(\omega t)$ 的导数是 $\omega \cos(\omega t)$，因此每个特征进入目标时都乘上它的频率（frequency）。其他网络看到的 $t$，频率最高到 64（:numref:`sec_diffusion-denoising`）；流映射传入 `time_freqs=slow`，频率从 $10^{-4}$ 到 1，下面的代码把它定义为 `slow`。大的频率给导数放进大的因子（把 $1000\, t$ 嵌进去的代码最多把它乘上一千），这是 :citet:`Lu.Song.2025` 对一致性模型所报告的不稳定的一个来源。

流映射一次跳跃就把 $\mathbf{x}_t$ 送到 $\mathbf{x}_s$，$\mathbf{x}_s = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s,
t)$，因此少步采样器把 $[0, 1]$ 切成等长区间，逐段跳过。

```{.python .input #few-step-average-velocity-and-the-meanflow-identity-1}
%%tab pytorch
@torch.inference_mode()
def flow_map_sample(u, x, steps, t_start=1.0):  #@save
    """Jump from x at t_start (1 is noise) to data at t = 0 in equal steps."""
    ts = torch.linspace(t_start, 0, steps + 1, device=x.device)
    for t, s in zip(ts[:-1], ts[1:]):
        x = x - (t - s) * u(x, s.expand(len(x)), t.expand(len(x)))
    return x
```

```{.python .input #few-step-average-velocity-and-the-meanflow-identity-1}
%%tab jax
def flow_map_sample(u, x, steps, t_start=1.0):  #@save
    """Jump from x at t_start (1 is noise) to data at t = 0 in equal steps."""
    ts = jnp.linspace(t_start, 0, steps + 1)
    def jump(x, ts):
        t, s = ts
        n = x.shape[0]
        return x - (t - s) * u(x, jnp.full(n, s), jnp.full(n, t)), None
    return jax.lax.scan(jump, x, (ts[:-1], ts[1:]))[0]
```

用速度 $\mathbf{u}_t$ 代替 $\bar{\mathbf{u}}$，同一个函数就是 Euler 法，因此一个采样器既服务教师也服务学生。跳跃只走一个方向：本节的每一个损失都抽取 $s \leq t$，因此要像 :numref:`sec_diffusion-samplers` 反演（inversion）常微分方程那样反演一个样本，还得把映射也沿另一个方向训练。

为了下一节末尾的图像实验，学生一开始是教师 U-Net 的一份副本。间隔 $t - s$ 经由它自己的时间嵌入（time embedding）和一个初始化为零的线性映射（linear map）进入，再加到 U-Net 的嵌入（embedding）上，于是一开始 $\bar{\mathbf{u}}(\mathbf{x}, s, t)
= \hat{\mathbf{u}}(\mathbf{x}, t)$，也就是教师的速度。

```{.python .input #few-step-average-velocity-and-the-meanflow-identity-2}
%%tab pytorch
class UNetFlowMap(nn.Module):  #@save
    """u(x, s, t): a velocity U-Net, plus a zero-initialized input for the
    gap t - s. The caller passes a copy of the teacher's U-Net."""
    def __init__(self, unet):
        super().__init__()
        # the teacher is an EMA copy with gradients off; the student trains
        self.unet = unet.requires_grad_(True)
        self.gap = nn.Linear(unet.emb_dim, unet.emb_dim)
        nn.init.zeros_(self.gap.weight), nn.init.zeros_(self.gap.bias)

    def forward(self, x, s, t):
        gap = self.gap(d2l.time_embedding(t - s, self.unet.emb_dim,
                                          self.unet.time_freqs))
        return self.unet(x, t, cond=gap)
```

```{.python .input #few-step-average-velocity-and-the-meanflow-identity-2}
%%tab jax
class UNetFlowMap(nnx.Module):  #@save
    """u(x, s, t): a velocity U-Net, plus a zero-initialized input for the
    gap t - s. The caller passes a copy of the teacher's U-Net."""
    def __init__(self, unet, *, rngs):
        self.unet = unet
        zeros = nnx.initializers.zeros
        self.gap = nnx.Linear(unet.emb_dim, unet.emb_dim, kernel_init=zeros,
                              bias_init=zeros, rngs=rngs)

    def __call__(self, x, s, t):
        gap = self.gap(d2l.time_embedding(t - s, self.unet.emb_dim,
                                          self.unet.time_freqs))
        return self.unet(x, t, cond=gap)
```

## 训练流映射（Training Flow Maps）

### 三模式混合（The Three-Mode Mixture）

这个损失是否有效，参考速度从哪里来是否要紧？这个混合两者都能回答，因为它的精确场告诉我们，一个完美的采样器会印出什么。教师是按 :numref:`sec_diffusion-gaussian-paths` 训练的速度模型：一个 `TimeMLP`，把这个点与 $t$ 的正弦特征送进宽度为 256 的各层，这里训练 20,000 步。

```{.python .input #few-step-on-the-running-example}
%%tab pytorch
torch.manual_seed(1)
_, teacher, _ = d2l.train_regression(
    d2l.TimeMLP(256, 3).to(device), d2l.regression_loss(lin, 'velocity'),
    lambda: mix.sample(512), 20_000, cosine=True)
```

```{.python .input #few-step-on-the-running-example}
%%tab jax
_, teacher, _ = d2l.train_regression(
    d2l.TimeMLP(256, 3, rngs=nnx.Rngs(1)),
    d2l.regression_loss(lin, 'velocity'), lambda k: mix.sample(k, 512),
    20_000, jax.random.key(1), cosine=True)
```

三个学生填上 :numref:`tab_diffusion-flow-map-methods` 的三格。它们都是 `TimeMLP`，看到起点 $t$ 和区间 $t - s$，训练方式与教师相同，每个训练六次（随机种子（seed）2 到 7），以便把方法的性质和单次运行的偶然分开。一致性学生均匀抽取 $t$，把 $s = 0$ 固定下来，并用教师的速度。流映射蒸馏的学生抽取两个均匀的时刻，把较小的当作 $s$，同样用教师的速度；MeanFlow 学生以同样的方式抽取时刻，并且不用教师。第四格，一致性训练，不需要自己单独的学生：它的两个选择，即单时间，以及样本的速度，各自已由另一个学生检验过。

我们该预期什么样的损失？蒸馏出来的学生，其目标是该点与时间的函数，因此损失可以趋近零。MeanFlow 的目标把每个样本自己的速度用了两次，一次作为 $\mathbf{u}_{\textrm{ref}}$，一次作为切向，因此它的损失不能降到该目标在同一点、同一对时刻上、不同样本之间的差异之下。

```{.python .input #few-step-on-the-running-example-1}
%%tab pytorch
class MLPFlowMap(d2l.TimeMLP):
    """u(x, s, t): a TimeMLP on the start t and the interval t - s."""
    def forward(self, x, s, t):
        return super().forward(x, t, t - s)

slow = (1e-4, 1.0)  # time features of a flow map, whose loss has a d/dt

def consistency_loss(u, x0):  # s = 0, the teacher's velocity
    t = torch.rand(len(x0), device=device)
    return d2l.flow_map_error(u, teacher, x0, torch.randn_like(x0),
                              torch.zeros_like(t), t).mean()

def distillation_loss(u, x0):  # s < t, the teacher's velocity
    a, b = torch.rand(2, len(x0), device=device)
    s, t = torch.minimum(a, b), torch.maximum(a, b)
    return d2l.flow_map_error(u, teacher, x0, torch.randn_like(x0), s,
                              t).mean()

def meanflow_loss(u, x0):  # s < t, no teacher
    a, b = torch.rand(2, len(x0), device=device)
    s, t = torch.minimum(a, b), torch.maximum(a, b)
    return d2l.flow_map_error(u, None, x0, torch.randn_like(x0), s, t).mean()

students = {}
for name, loss in (('consistency', consistency_loss),
                   ('distillation', distillation_loss),
                   ('MeanFlow', meanflow_loss)):
    final = []
    for seed in range(2, 8):
        torch.manual_seed(seed)
        _, students[name, seed], losses = d2l.train_regression(
            MLPFlowMap(256, 3, num_times=2, time_freqs=slow).to(device),
            loss, lambda: mix.sample(512), 20_000, cosine=True)
        final.append(float(losses[-1000:].mean()))
    print(f'{name:>12}, seeds 2 to 7: mean loss of the last 1,000 updates '
          f'{min(final):.3f} to {max(final):.3f}')
```

```{.python .input #few-step-on-the-running-example-1}
%%tab jax
class MLPFlowMap(d2l.TimeMLP):
    """u(x, s, t): a TimeMLP on the start t and the interval t - s."""
    def __call__(self, x, s, t):
        return super().__call__(x, t, t - s)

slow = (1e-4, 1.0)  # time features of a flow map, whose loss has a d/dt

def consistency_loss(u, x0, key):  # s = 0, the teacher's velocity
    k1, k2 = jax.random.split(key)
    t = jax.random.uniform(k1, (len(x0),))
    return d2l.flow_map_error(u, teacher, x0, jax.random.normal(k2, x0.shape),
                              jnp.zeros_like(t), t).mean()

def distillation_loss(u, x0, key):  # s < t, the teacher's velocity
    k1, k2 = jax.random.split(key)
    a, b = jax.random.uniform(k1, (2, len(x0)))
    s, t = jnp.minimum(a, b), jnp.maximum(a, b)
    return d2l.flow_map_error(u, teacher, x0, jax.random.normal(k2, x0.shape),
                              s, t).mean()

def meanflow_loss(u, x0, key):  # s < t, no teacher
    k1, k2 = jax.random.split(key)
    a, b = jax.random.uniform(k1, (2, len(x0)))
    s, t = jnp.minimum(a, b), jnp.maximum(a, b)
    return d2l.flow_map_error(u, None, x0, jax.random.normal(k2, x0.shape),
                              s, t).mean()

students = {}
for name, loss in (('consistency', consistency_loss),
                   ('distillation', distillation_loss),
                   ('MeanFlow', meanflow_loss)):
    final = []
    for seed in range(2, 8):
        _, students[name, seed], losses = d2l.train_regression(
            MLPFlowMap(256, 3, num_times=2, time_freqs=slow,
                       rngs=nnx.Rngs(seed)),
            loss, lambda k: mix.sample(k, 512), 20_000, jax.random.key(seed),
            cosine=True)
        final.append(float(losses[-1000:].mean()))
    print(f'{name:>12}, seeds 2 to 7: mean loss of the last 1,000 updates '
          f'{min(final):.3f} to {max(final):.3f}')
```

蒸馏出来的学生收在零附近，双时间学生大约 0.03，一致性学生是 0.06 到 0.08。MeanFlow 六次运行收在 76 到 85，大约是一致性学生损失的一千倍。其中大部分也许是损失底（loss floor），也就是没有任何网络能去掉的、样本之间的不一致；这一格并没有测量这个底，因此这个数说明不了学生。MeanFlow 的运行要看样本，而不是看损失。

现在所有模型都从 Euler 实验的那 20,000 个点出发：教师用五十步 Euler，一致性学生用一次跳跃，或在 $t = 0.5$ 重新加噪后再跳一次，两个双时间学生用一次、两次或四次跳跃。从混合里新抽一次，说明一个完美的采样器会印出什么。表的每一行，对每一次运行给出三个权重里的最大误差：学生按随机种子的顺序有六次，数据和教师各有一次。然后以各次运行上的一个范围，给出游离点，即离每一个模式中心都超过三个标准差的样本，以及散布，即不游离的那些样本到其模式中心的均方距离（:numref:`sec_diffusion-denoising`）。

```{.python .input #few-step-on-the-running-example-2}
%%tab pytorch
def renoised_sample(u, z):
    """Two evaluations of a one-time map: jump, re-noise to t = 0.5, jump."""
    x = d2l.flow_map_sample(u, z, 1)
    half = torch.full((len(z),), 0.5, device=device)
    return d2l.flow_map_sample(u, lin.sample(x, half, torch.randn_like(x)), 1,
                               t_start=0.5)

def span(values, fmt):
    """'lo-hi' over the runs, or the one value if they print alike."""
    lo, hi = format(min(values), fmt), format(max(values), fmt)
    return lo if lo == hi else f'{lo}-{hi}'

def report(name, xs):
    """Each run's largest weight error; the range of strays and spreads."""
    stats, w_true = [mix.summary(x) for x in xs], mix.weights.tolist()
    err = ' '.join(
        f'{max(abs(w - w0) for w, w0 in zip(s["weights"], w_true)):.3f}'
        for s in stats)
    print(f'{name:>24}  {err:35}  {span([s["stray"] for s in stats], ".1%"):9}'
          f'  {span([s["spread"] for s in stats], ".3f")}')

torch.manual_seed(4)
samples = {'data': [mix.sample(len(z))],
           'teacher, 50 steps': [d2l.flow_map_sample(
               lambda x, s, t: teacher(x, t), z, 50)]}
for (name, seed), u in students.items():
    if name == 'consistency':  # a one-time map re-noises for a second step
        new = {'1': d2l.flow_map_sample(u, z, 1),
               '2 re-noised': renoised_sample(u, z)}
    else:
        new = {str(k): d2l.flow_map_sample(u, z, k) for k in (1, 2, 4)}
    for k, x in new.items():
        samples.setdefault(f'{name}, {k}', []).append(x)
print(f'{"":24}  {"largest weight error, each run":35}  {"stray":9}  spread')
for name, xs in samples.items():
    report(name, xs)
names = ['teacher, 50 steps', 'consistency, 1', 'distillation, 1',
         'MeanFlow, 1']
d2l.scatter_panels([samples[k][0][:2000] for k in names], names,
                   data=mix.sample(2000), size=2.4);
```

```{.python .input #few-step-on-the-running-example-2}
%%tab jax
def renoised_sample(u, z, key):
    """Two evaluations of a one-time map: jump, re-noise to t = 0.5, jump."""
    x = d2l.flow_map_sample(u, z, 1)
    half = jnp.full((len(z),), 0.5)
    return d2l.flow_map_sample(u, lin.sample(x, half, jax.random.normal(
        key, x.shape)), 1, t_start=0.5)

def span(values, fmt):
    """'lo-hi' over the runs, or the one value if they print alike."""
    lo, hi = format(min(values), fmt), format(max(values), fmt)
    return lo if lo == hi else f'{lo}-{hi}'

def report(name, xs):
    """Each run's largest weight error; the range of strays and spreads."""
    stats, w_true = [mix.summary(x) for x in xs], mix.weights.tolist()
    err = ' '.join(
        f'{max(abs(w - w0) for w, w0 in zip(s["weights"], w_true)):.3f}'
        for s in stats)
    print(f'{name:>24}  {err:35}  {span([s["stray"] for s in stats], ".1%"):9}'
          f'  {span([s["spread"] for s in stats], ".3f")}')

samples = {'data': [mix.sample(jax.random.key(3), len(z))],
           'teacher, 50 steps': [d2l.flow_map_sample(
               lambda x, s, t: teacher(x, t), z, 50)]}
for (name, seed), u in students.items():
    if name == 'consistency':  # a one-time map re-noises for a second step
        key = jax.random.fold_in(jax.random.key(4), seed)
        new = {'1': d2l.flow_map_sample(u, z, 1),
               '2 re-noised': renoised_sample(u, z, key)}
    else:
        new = {str(k): d2l.flow_map_sample(u, z, k) for k in (1, 2, 4)}
    for k, x in new.items():
        samples.setdefault(f'{name}, {k}', []).append(x)
print(f'{"":24}  {"largest weight error, each run":35}  {"stray":9}  spread')
for name, xs in samples.items():
    report(name, xs)
names = ['teacher, 50 steps', 'consistency, 1', 'distillation, 1',
         'MeanFlow, 1']
d2l.scatter_panels([samples[k][0][:2000] for k in names], names,
                   data=mix.sample(jax.random.key(5), 2000), size=2.4);
```

求值一次之后，每个学生的每一次运行都把样本放在三个模式上，权重与 0.5/0.3/0.2 相差不超过 0.007。新抽的 20,000 个点偏差 0.004 到 0.005，因此一次跳跃把权重定到大约采样噪声的范围内，蒸馏出来的双时间学生在两次和四次跳跃时仍保持这么近。新抽的样本大约有 1% 游离，那是每个高斯超出三个标准差的尾部，五十步的教师大约是 1.5%。两个蒸馏出来的学生在一次求值后大约有 2% 游离，并保持数据的散布，0.45 到 0.46，数据是 0.47。第二次求值把它们的游离降到教师的水平或以下，无论是重新加噪（1.2% 到 1.5%）还是再跳一次（1.0% 到 1.1%）。在这个混合上，重新加噪的代价是这些数字看不见的；第二次跳跃保住的，是每个样本与其噪声的配对。MeanFlow 一次跳跃后大约有 4% 游离，它的图还显示出第二个缺陷：模式太紧，一次跳跃后散布是 0.31 到 0.34，两次和四次后是 0.35 到 0.40。这也是它四次跳跃的游离并不比数据本身更频繁的原因。

这六次运行也说明，单次运行会在哪里误导人。蒸馏出来的学生，在每一次运行的两次和四次跳跃上，权重偏差都不超过 0.006。MeanFlow 则不然：四次跳跃之后，六次里有一到两次偏差收到 0.013 到 0.023，是新抽一次偏差的二到六倍，其余几次仍在 0.010 以内。因此 MeanFlow 在若干次跳跃之后的权重依赖于这一次训练，单次运行说明不了它们；蒸馏出来的学生则不这样。

:begin_tab:`pytorch`
在本页里，漂移（drift）的那一次运行是随机种子 6，即表中第五列：四次跳跃后偏差 0.023。
:end_tab:

:begin_tab:`jax`
在本页里，漂移的运行是随机种子 3 和 6，即表中第二列和第五列：四次跳跃后偏差 0.020 和 0.013。随机种子 3 的那一次，两次跳跃后就已经偏差 0.012。
:end_tab:

这个比较把缺陷定位出来。两个双时间学生共用网络、时刻对和更新，差别只在目标里的速度。它们的散布从不重叠：一次跳跃之后，每一次蒸馏运行都比每一次 MeanFlow 运行高出 0.1 以上，两次和四次之后至少高出 0.06；而同一个学生的六次运行，跨度最多 0.013（蒸馏）和大约 0.04（MeanFlow）。因此在这个实验里，收缩（contraction）来自在样本的速度上训练。有噪声的目标为什么得到一张过紧的映射，而不是一张有噪声的映射，这些运行并没有说明。只学到 :eqref:`eq_diffusion-meanflow` 修正项的一部分的学生，在一定程度上就是一步 Euler，而 Euler 的步幅（stride）正是这样把模式收缩的（:numref:`sec_diffusion-samplers`）；但这是说得通的一种读法，不是一条结论。在这个混合上，有一个教师是值得的：只从数据训练省下了教师那一次运行，却留给学生一个噪声大得多的目标去平均。

### Fashion-MNIST（Fashion-MNIST）

图像上的教师是一个无条件（unconditional）的速度 U-Net，`UNet(ch=64)`，大约 120 万个参数（parameter），用慢速时间特征训练 10,000 次更新（update），因为学生一开始是它的一份副本。`train_regression` 在返回训练好的网络的同时，返回权重的移动平均，取平均后的那个网络就是教师。

```{.python .input #few-step-on-images}
%%tab pytorch
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()

def batch_fn():
    return X[torch.randint(0, len(X), (128,), device=X.device)]

torch.manual_seed(0)
_, teacher, _ = d2l.train_regression(  # the student copies these time features
    d2l.UNet(ch=64, time_freqs=slow).to(X.device),
    d2l.regression_loss(lin, 'velocity'), batch_fn, 10_000)
```

```{.python .input #few-step-on-images}
%%tab jax
X, y, X_test, y_test = d2l.load_fashion_mnist_pm1()

def batch_fn(key):
    return X[jax.random.randint(key, (128,), 0, len(X))]

_, teacher, _ = d2l.train_regression(  # the student copies these time features
    d2l.UNet(ch=64, time_freqs=slow, rngs=nnx.Rngs(0)),
    d2l.regression_loss(lin, 'velocity'), batch_fn, 10_000, jax.random.key(0))
```

我们用 :numref:`sec_diffusion-images` 的 Fréchet 距离（Fréchet distance, FD），对照 1,000 张测试图像，衡量 1,000 个样本：也就是一个 Fashion-MNIST 分类器（classifier）从两组图像抽出的特征上，各自拟合的高斯之间的距离。读它的时候，对照的是两组不相交的、各 1,000 张测试图像的下限（floor）。

```{.python .input #few-step-on-images-1}
%%tab pytorch
cnn = d2l.fashion_feature_cnn(X, y)
features = lambda imgs: d2l.fd_features(cnn, imgs)
f_test = features(X_test[:1000])
floor = d2l.fid_score(features(X_test[1000:2000]), f_test)
print(f'floor, 1,000 real images against 1,000 others: FD {floor:.2f}')
```

```{.python .input #few-step-on-images-1}
%%tab jax
cnn = d2l.fashion_feature_cnn(X, y)
features = lambda imgs: d2l.fd_features(cnn, imgs)
f_test = features(X_test[:1000])
floor = d2l.fid_score(features(X_test[1000:2000]), f_test)
print(f'floor, 1,000 real images against 1,000 others: FD {floor:.2f}')
```

学生是上面定义的 `UNetFlowMap`，建在教师的一份副本上，用教师的速度训练，两个时刻都自由。一半配对有 $s = t$，那里的目标就是教师自己的速度：学生一开始就是教师，这些配对是为了让它在学习跳跃时不忘掉速度。另一半像混合上那样抽取 $s < t$。从训练好的权重出发，学生以 $2 \cdot 10^{-4}$ 的学习率（learning rate）学习，做 5,000 次更新，每次 128 张图像，是教师 10,000 次的一半。我们从同一个教师训练两个学生，随机种子为 2 和 3，看结果里有多少属于这一次运行。

```{.python .input #few-step-on-images-2}
%%tab pytorch
def student_loss(u, x0):
    a, b = torch.rand(2, len(x0), device=x0.device)
    s, t = torch.minimum(a, b), torch.maximum(a, b)
    # half the pairs have s = t: the teacher's velocity as target
    s = torch.where(torch.rand(len(x0), device=x0.device) < 0.5, t, s)
    return d2l.flow_map_error(u, teacher, x0, torch.randn_like(x0), s,
                              t).mean()

image_students = {}
for seed in (2, 3):
    torch.manual_seed(seed)
    _, image_students[seed], _ = d2l.train_regression(
        d2l.UNetFlowMap(copy.deepcopy(teacher)).to(X.device), student_loss,
        batch_fn, 5_000, lr=2e-4, ema_half_life=500,
        compiled=False)  # jvp through GroupNorm won't compile
```

```{.python .input #few-step-on-images-2}
%%tab jax
def student_loss(u, x0, key):
    k1, k2, k3 = jax.random.split(key, 3)
    a, b = jax.random.uniform(k1, (2, len(x0)))
    s, t = jnp.minimum(a, b), jnp.maximum(a, b)
    # half the pairs have s = t: the teacher's velocity as target
    s = jnp.where(jax.random.uniform(k2, (len(x0),)) < 0.5, t, s)
    return d2l.flow_map_error(u, teacher, x0, jax.random.normal(k3, x0.shape),
                              s, t).mean()

image_students = {}
for seed in (2, 3):
    _, image_students[seed], _ = d2l.train_regression(
        d2l.UNetFlowMap(nnx.clone(teacher), rngs=nnx.Rngs(seed)),
        student_loss, batch_fn, 5_000, jax.random.key(seed), lr=2e-4,
        ema_half_life=500)
```

从同样的 1,000 张噪声图像出发，教师走 1 到 50 步 Euler，每个学生跳 1、2 或 4 次，我们把 FD 对网络求值次数作图。教师的单独一步应当落在均值图像上，也就是混合上那种失败的像素版，因此那里的 FD 应当远大于其他所有点。

```{.python .input #few-step-on-images-3}
%%tab pytorch
torch.manual_seed(3)
noise = torch.randn(1000, 1, 28, 28, device=X.device)
velocity = lambda x, s, t: teacher(x, t)
ns_teacher, ns_student = (1, 2, 4, 10, 20, 50), (1, 2, 4)
images = {('teacher', n): d2l.flow_map_sample(velocity, noise, n)
          for n in ns_teacher}
images |= {(f'student {seed}', n): d2l.flow_map_sample(u, noise, n)
           for seed, u in image_students.items() for n in ns_student}
fd = {key: d2l.fid_score(features(x), f_test) for key, x in images.items()}
print('FD at evaluations' + ''.join(f'{n:8d}' for n in ns_teacher))
for name in ['teacher', *(f'student {seed}' for seed in image_students)]:
    print(f'{name:17}' + ''.join(f'{fd[name, n]:8.2f}' for n in ns_teacher
                                 if (name, n) in fd))
d2l.plot([ns_teacher, ns_student, ns_student, [1, 50]],
         [[fd['teacher', n] for n in ns_teacher],
          *[[fd[f'student {seed}', n] for n in ns_student]
            for seed in image_students], [floor, floor]],
         'network evaluations', 'FD', ylim=(0.5, 1e4), xscale='log',
         yscale='log', fmts=('o-', 's-', '^--', 'k:'),
         legend=['teacher, Euler', 'student, seed 2', 'student, seed 3',
                 'floor'], legend_loc='upper right')
```

```{.python .input #few-step-on-images-3}
%%tab jax
noise = jax.random.normal(jax.random.key(3), (1000, 28, 28, 1))
velocity = lambda x, s, t: teacher(x, t)
ns_teacher, ns_student = (1, 2, 4, 10, 20, 50), (1, 2, 4)
images = {('teacher', n): d2l.flow_map_sample(velocity, noise, n)
          for n in ns_teacher}
images |= {(f'student {seed}', n): d2l.flow_map_sample(u, noise, n)
           for seed, u in image_students.items() for n in ns_student}
fd = {key: d2l.fid_score(features(x), f_test) for key, x in images.items()}
print('FD at evaluations' + ''.join(f'{n:8d}' for n in ns_teacher))
for name in ['teacher', *(f'student {seed}' for seed in image_students)]:
    print(f'{name:17}' + ''.join(f'{fd[name, n]:8.2f}' for n in ns_teacher
                                 if (name, n) in fd))
d2l.plot([ns_teacher, ns_student, ns_student, [1, 50]],
         [[fd['teacher', n] for n in ns_teacher],
          *[[fd[f'student {seed}', n] for n in ns_student]
            for seed in image_students], [floor, floor]],
         'network evaluations', 'FD', ylim=(0.5, 1e4), xscale='log',
         yscale='log', fmts=('o-', 's-', '^--', 'k:'),
         legend=['teacher, Euler', 'student, seed 2', 'student, seed 3',
                 'floor'], legend_loc='upper right')
```

教师的 FD，从一步 Euler 的大约 145 到 170、两步的大约 80，降到十步的大约 7、五十步的大约 2.6，而下限大约是 0.8。学生在步数预算（budget）小的时候远远落在这条曲线之下：一次跳跃是 11 到 12，为教师五十步 FD 的四到五倍；两次跳跃将近它的两倍；四次是 1.4 到 1.5 倍，接近教师二十步达到的水平。横着读这张图，学生的两次跳跃落在教师的十步与二十步 Euler 之间，一次跳跃落在它的四步与十步之间。两个学生在每一个预算上的 FD 相差不超过其值的十分之一，因此这些读数对两者都成立。

蒸馏出来的学生至多复现它的教师的常微分方程，因此它的目标是教师精确常微分方程的 FD，五十步 Euler 从上方逼近它，而不是下限。剩下的差距有多少是训练的问题，我们的运行说明不了。每个学生见过 640,000 张图像；已发表的学生在多得多的数据上训练，一步就更接近它们的教师 :cite:`Song.Dhariwal.Chen.ea.2023,Lu.Song.2025`。

下面各行抽自同样的八张噪声图像：教师的五十步 Euler 和两步 Euler，以及随机种子 2 的学生的一次跳跃和两次跳跃。

```{.python .input #few-step-on-images-4}
%%tab pytorch
rows = [('teacher', 50), ('teacher', 2), ('student 2', 1), ('student 2', 2)]
d2l.show_gray(torch.cat([images[r][:8].clamp(-1, 1) for r in rows]), 4, 8);
```

```{.python .input #few-step-on-images-4}
%%tab jax
rows = [('teacher', 50), ('teacher', 2), ('student 2', 1), ('student 2', 2)]
d2l.show_gray(jnp.concatenate([images[r][:8].clip(-1, 1) for r in rows]),
              4, 8);
```

各行逐列对应。教师的两步 Euler 画出的是衣物的灰色平均，也就是混合上那种失败的像素版，有些列里甚至连衣物的种类都不是五十步画出的那一种。学生从同一份噪声出发，只求值一次，几乎每一列都画出教师的那一件衣物。一次跳跃失去的是细节：印花和条纹糊掉，轮廓有的地方变得毛糙，还出现几块污斑。第二次跳跃让大多数列接近教师的五十步。

## 分布匹配（Distribution Matching）

流映射受它所学习的轨迹限制：蒸馏出来的学生受教师的常微分方程限制，只从数据训练的学生则受它把精确场学到什么程度的限制，而在混合上，它在散布上没有达到。

另一条路线训练一步生成器 $g_{\boldsymbol\theta}(\mathbf{z})$，去匹配一个分布，而不是一条轨迹。若用平方误差去拟合教师的样本，这样的生成器画出的是平均：一个无法在一次前向传播（forward pass）里复现教师漫长计算的网络，会把若干噪声向量看成彼此相像，而平方误差奖励的是它们图像的均值（:numref:`sec_gan_beyond`）。那一节也给了两个补救：一个对照真实图像的评论家 :cite:`Sauer.Lorenz.Blattmann.ea.2023`，以及不需要评论家的分布匹配蒸馏（distribution matching distillation）:cite:`Yin.Gharbi.Zhang.ea.2024`。后者给生成器的样本加噪，$\mathbf{x}_t = (1 - t)\,
g_{\boldsymbol\theta}(\mathbf{z}) + t\, \boldsymbol\epsilon$，并降低它们的分布律（law）$q_{\boldsymbol\theta, t}$ 相对含噪数据 $p_t$ 的 Kullback--Leibler 散度（Kullback--Leibler divergence）。它的梯度是

$$
\begin{aligned}
&\nabla_{\boldsymbol\theta} D_{\textrm{KL}}(q_{\boldsymbol\theta, t} \,\|\, p_t) \\
&\qquad = \mathbb{E}\Big[\big(\nabla \log q_{\boldsymbol\theta, t}(\mathbf{x}_t) - \nabla \log p_t(\mathbf{x}_t)\big)^\top \frac{\partial \mathbf{x}_t}{\partial \boldsymbol\theta}\Big].
\end{aligned}
$$
:eqlabel:`eq_diffusion-dmd-gradient`

这个梯度是学生的得分（score）减去教师的得分，因此一步下降把每个含噪样本移向数据的质量多于学生所放质量的地方。教师提供 $\nabla \log p_t$，因为在线性路径上，得分是速度的仿射函数（:numref:`sec_diffusion-gaussian-paths`）；第二个扩散模型在旁边一起训练，用的是学生自己的样本，它提供 $\nabla \log q_{\boldsymbol\theta, t}$（:numref:`fig_diffusion-dmd`）。这样的学生受教师的分布限制，而不是受其轨迹限制；只有损失里含有真实图像时——像对抗蒸馏（adversarial distillation）里那样的评论家，或是加到分布匹配上的评论家 :cite:`Yin.Gharbi.Park.ea.2024`——学生才能超过它的教师（:numref:`sec_gan-further-reading`）。两种变体都不是沿常微分方程的轨迹训练的，因此给定一个噪声向量，生成器的样本不必是教师的那个，经由常微分方程的反演与编辑（editing）也不再适用。

![分布匹配蒸馏。学生一步把噪声 $\mathbf{z}$ 映到一个样本，再把样本加噪到时刻 $t$。冻结的教师提供得分 $\nabla \log p_t$，即含噪数据在 $\mathbf{x}_t$ 处的得分。第二个扩散模型在旁边一起训练，用的是学生的样本（橙色），它提供含噪样本的得分 $\nabla \log q_{\boldsymbol\theta, t}$。两个得分之差，就是传到学生的梯度（红色）。](../img/mdl-diffusion-dmd.svg)
:label:`fig_diffusion-dmd`

选哪一种，要看预算。求值五十次时，一个配上好求解器（solver）的教师不需要第二次训练。当延迟（latency）要紧时，从教师蒸馏出一个双时间流映射：在 Fashion-MNIST 上，它的两次跳跃落在教师的十步与二十步 Euler 之间。没有教师时，MeanFlow 只从数据训练流映射，但在混合上，用我们用过的普通平方误差，它画出的模式太紧；已发表的配方会给损失重新加权（reweight）（练习 :exref:`ex_few-step-stop-gradient`）。分布匹配，无论有没有评论家，也能做到一步，但放弃了从噪声到样本的那张映射，而反演与编辑需要它。

两条路线从同一个对象出发：一条定义了速度或得分的连续路径。当 $\mathbf{x}$ 是一串词元（token）时，两者都不存在，那是 :numref:`sec_diffusion-discrete` 的题目。

## 小结

概率流常微分方程从 $t = 1$ 到 $t = 0$ 的单独一步 Euler，把每一个起点都坍缩到数据均值 $\mathbb{E}[\mathbf{x}_0]$ 上，因为它沿着一条弯曲轨迹的初始切线走。流映射 $\Phi_{t \to s}(\mathbf{x}_t) = \mathbf{x}_t - (t - s)\, \bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ 则经由平均速度 $\bar{\mathbf{u}}$，预测沿常微分方程轨迹积分出来的位移，再对 $t$ 求导，就得到 Euler 恒等式或 MeanFlow 恒等式 $\bar{\mathbf{u}} = \mathbf{u}_t - (t - s)\, \frac{d}{dt}\bar{\mathbf{u}}$；它可以用一次前向模式的雅可比–向量积和一个停止梯度目标来训练。把参考速度 $\mathbf{u}_{\textrm{ref}}$ 的选择（预训练教师的 $\hat{\mathbf{u}}$，或条件速度 $\boldsymbol\epsilon - \mathbf{x}_0$）与时间域（$s = 0$ 或 $s \le t$）配起来，就把一致性蒸馏、一致性训练、流映射蒸馏和 MeanFlow 统一起来。在三模式混合和 Fashion-MNIST 上，从教师做的流映射蒸馏保持模式内的散布，并用学生的 2–4 次跳跃赶上教师的 10–20 步 Euler；而无教师的 MeanFlow 用普通平方误差、在逐样本的有噪声速度上训练，则会把混合的模式收缩。

## 练习

1. **一步与两步 Euler。**
    1. 确定性采样器从纯噪声走到 $t = 0$ 的单独一步，无论哪一条路径，都从每一个起点返回 $\mathbb{E}[\mathbf{x}_0]$（:numref:`sec_diffusion-integration`）。按 $t$ 走的一步 Euler $\mathbf{x} - \mathbf{u}_1(\mathbf{x})$，在余弦路径（cosine path）$\alpha_t = \cos\frac{\pi t}{2}$、$\sigma_t = \sin\frac{\pi t}{2}$ 上，是否同样成立？这一步返回什么？为什么按 $t$ 走的 Euler 步依赖路径，而按 $\bar\sigma$ 走的一步却不依赖？
    1. 设数据是线性路径上、一维里等概率的两个点 $\pm a$。证明 $\mathbb{E}[x_0 \mid x_t = x] = a \tanh\big(a (1 - t) x / t^2\big)$，并且长度为 $\tfrac12$ 的两步 Euler 把起点 $x$ 映到 $a \tanh(a x)$。:numref:`subsec_mdl-fm-two-point` 有这个例子的精确流。
    1. 对 $a = 2$，两步样本里落在某个数据点 $0.1$ 邻域内的占多少？精确的流映射 $\Phi_{1 \to 0}$ 把 $x$ 送到哪里？
   :exlabel:`ex_few-step-one-step-mean`
1. [code] **混合上的回流。** ● 回流 :cite:`Liu.Gong.Liu.2022` 在噪声向量与当前模型从该向量生成的样本所成的配对上，重新训练一个速度模型。
    1. 抽 20,000 个噪声向量，用五十步 Euler 积分本节的教师，再以速度损失和教师的设置，在这些配对上训练一个新的 `TimeMLP`。
    1. 报告新模型在 1、2、4 和 10 步 Euler 时的权重与游离，以及它的五十步轨迹到各自的弦的平均距离，并与教师的同样量并列。
    1. 教师的误差里，回流去掉哪些、继承哪些、又新加哪些？再来一轮，对每一类会怎样？
   :exlabel:`ex_few-step-reflow`
1. **Lagrange 损失。** ● :citet:`Boffi.Albergo.VandenEijnden.2025` 用 Lagrange 恒等式训练流映射。
    1. 把 :eqref:`eq_diffusion-flow-map` 代入 $\partial_s
       \Phi_{t \to s}(\mathbf{x}) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}))$，并推导 $\bar{\mathbf{u}}$ 的一条恒等式，其中要用到跳跃输出处的速度。
    1. 为什么条件速度 $\boldsymbol\epsilon - \mathbf{x}_0$ 不能用在这条恒等式里，因而需要一个速度模型？证明流映射自己的速度 $\bar{\mathbf{u}}(\cdot, s, s)$ 可以充当，于是一个网络训练它自己。
    1. [code] 在混合上训练这样一个学生，并在游离和每步训练代价上与 MeanFlow 学生比较。
   :exlabel:`ex_few-step-lagrangian`
1. [code] **停止梯度与加权（weighting）。** :eqref:`eq_diffusion-flow-map-loss` 的两处细节决定它的极小化子（minimizer）是什么。
    1. 把 `flow_map_error` 抄进一个单元格，去掉目标上的停止梯度。用这个损失在混合上训练 MeanFlow 学生，并报告它一步的权重、游离和散布。把损失在目标也被求导时的梯度写出来，并指出停止梯度去掉的那一项。网络可以改变什么，从而在不满足 :eqref:`eq_diffusion-meanflow` 的情况下降低这个损失？
    1. Song 等人改用学生权重的移动平均来计算目标。用 `d2l.EMA` 实现它，并作比较。
    1. MeanFlow 的 ImageNet 配方 :cite:`Geng.Deng.Bai.ea.2025` 把每个样本的平方误差 $e$ 除以固定住的 $e + c$，$c$ 很小，于是梯度就是 $\log(e + c)$ 的梯度。平方误差的极小化子是目标的条件均值（conditional mean）；加权损失把极小化子放在哪个值附近？没有教师时，混合上一个含噪点处的目标铺在三个模式上：预测一次跳跃样本的模式权重，再用这个权重和 $c = 10^{-3}$ 训练 MeanFlow 学生，并加以核对。
    1. 在一张 $28 \times 28$ 的图像上，$e$ 是 784 个平方误差之和。论证：于是它在同一 $(s, t)$ 上、不同样本之间的变化，远小于二维情形，因此这个权重主要是跨时间的加权。混合上的实验，对图像上的这个配方说明了什么，又没有说明什么？
   :exlabel:`ex_few-step-stop-gradient`
1. [code] **带引导的学生。** ● 无分类器引导（classifier-free guidance），如 :numref:`subsec_diffusion-images-guided` 那样，每一步把网络求值两次。:citet:`Meng.Rombach.Gao.ea.2023` 把引导后的速度蒸馏进一个网络，从而在减少步数之前，先把每一步的代价减半。像本节的图像教师那样，用 `time_freqs=slow` 训练 :numref:`sec_diffusion-images` 的类别条件（class-conditional）U-Net，再把它蒸馏成一个双时间学生，其参考速度 $\mathbf{u}_{\textrm{ref}}$ 是引导速度 $\tilde{\mathbf{u}}$，即对随机标签（label）$c$ 调用 `d2l.cfg(teacher, c, 2.0)`，并把标签作为学生的一个输入。
    1. 比较 FD，以及预测类别与所要求类别的类别一致率（class agreement）：教师用五十步带引导的 Euler，学生用一次、两次和四次跳跃。
    1. 每种情形下，每个样本要多少次网络求值？
    1. Meng 等人还把引导强度（guidance strength）作为学生的一个输入。训练时你会怎样抽取这些强度？这样的学生，比起在 $\gamma = 2$ 处蒸馏出来的学生，多提供了什么？
   :exlabel:`ex_few-step-guided-student`
1. **匹配含噪分布。** ● 分布匹配蒸馏 :cite:`Yin.Gharbi.Zhang.ea.2024` 训练一步生成器 $\mathbf{x} = g_{\boldsymbol\theta}(\mathbf{z})$，沿着梯度 :eqref:`eq_diffusion-dmd-gradient`，其中 $q_{\boldsymbol\theta, t}$ 是含噪样本 $\mathbf{x}_t$ 的分布律。
    1. 推导 :eqref:`eq_diffusion-dmd-gradient`。来自 $q_{\boldsymbol\theta, t}$ 本身对 $\boldsymbol\theta$ 的依赖的那一项，为什么消失？
    1. 在一维里，设生成器是 $m + b z$，$b > 0$，数据是 $\mathcal{N}(\mu, v)$。在线性路径上把 $D_{\textrm{KL}}(q_t \,\|\, p_t)$ 写成闭式（closed form），并证明 $m = \mu$、$b^2 = v$ 是它在每一个 $t < 1$ 处的唯一极小化子。
    1. 设数据是 $\tfrac12 \mathcal{N}(-2, 0.25) + \tfrac12 \mathcal{N}(2, 0.25)$。用求积（quadrature）计算 $D_{\textrm{KL}}(q_t \,\|\, p_t)$，网格取 $(m, b)$，时刻为 $t \in \{0.1, 0.3, 0.5, 0.9\}$，并找出每个 $t$ 的极小化子。为什么最小值靠近 $\log 2$，当 $t$ 很小的时候？把这个结果联系到生成对抗网络里的模式丢弃（mode dropping）（:numref:`subsec_gan_mode_dropping`），以及噪声下模式的合并（练习 :exref:`ex_mdl-fokker-planck-probability-flow-mode-merging`，见 :numref:`sec_mdl-fokker-planck-probability-flow`）。把各层的权重偏向大的 $t$，对一个高斯生成器有什么好处？又有什么是任何加权都给不了它的？
   :exlabel:`ex_few-step-matching-noised`

[讨论](https://d2l.discourse.group/t/36893)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §17.8]{.kicker}

少步生成：流映射、一致性与蒸馏（Few-Step Generation: Flow Maps, Consistency, and Distillation）<br>**弯曲的常微分方程轨迹 · 整流流（rectified flow）与回流 · 流映射与平均速度 · MeanFlow 恒等式 · 一致性模型 · 分布匹配蒸馏（distribution matching distillation, DMD）**
:::
:::

::: {.slide title="为什么标准的扩散模型不能只走一步（Why Can a Standard Diffusion Model Not Take One Step?）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **速度 $\neq$ 位移：** 速度网络 $\mathbf{u}_{\boldsymbol\theta}(\mathbf{x}_t, t)$ 预测瞬时（instantaneous）切线 $d\mathbf{x}_t/dt$，时刻为 $t$，而不是通向 $t = 0$ 的弦。
- **弯曲的轨迹造成切线过冲（overshoot）：** 即便精确场是 $\mathbf{u}_t$，从 $t = 1$ 出发的一步 Euler 沿着 $\mathbf{u}_1(\mathbf{x}_1) = \mathbf{x}_1 - \mathbb{E}[\mathbf{x}_0]$ 走，并把所有样本坍缩到全局均值 $\mathbb{E}[\mathbf{x}_0]$ 上。
- **通向 1–4 步的两条路线：** 经由**回流 / 流映射**把轨迹拉直或沿轨迹积分，或经由**分布匹配蒸馏 / 对抗蒸馏（ADD）**直接匹配密度。
:::

::: {.col .fig .big}
@fig:ch17-diff-tangent-overshoot
:::
:::
:::

::: {.slide title="在精确场上量化少步 Euler 的失败（Quantifying Few-Step Euler Failure on the Exact Field）"}
[二维混合上的 1、2、4 与 10 步 Euler]{.kicker}

用精确的混合速度 `mix.velocity`，从 $20{,}000$ 个高斯起点跑 Euler 法，定下少步生成器必须超过的基线：

::: {.cols .vc}
::: {.col}
- **1 步 Euler：** 把 $100\%$ 的起点都坍缩到模式之间空谷里的 $(-0.5, -0.7)$（`weights` $[1, 0, 0]$，$100\%$ 游离）。
- **2 步 Euler：** 分成三团，但留下 **$\approx 25\%$ 游离**，并把模式权重严重扭成 **$[0.64, 0.22, 0.14]$**（对照 $[0.50, 0.30, 0.20]$），因为第一个半步把所有点拉向 $(-0.5, -0.7)$，那里离模式 1 最近。
- **4 步对 10 步 Euler：** 游离保持为 $\approx 6.5\%$（在 $4$ 步），再降到 $\approx 2\%$（在 $10$ 步），真实数据约为 $\approx 1\%$。
:::

::: {.col .fig}
@!few-step-the-average-where-the-data-are-not
:::
:::
:::

::: {.slide title="整流流与回流：把轨迹拉直（Rectified Flow and Reflow: Straightening Trajectories）"}
[沿常微分方程的弦重新配对噪声与数据]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathcal{L}_{\textrm{Reflow}}(\boldsymbol\theta) = \mathbb{E}_{\mathbf{z}, t}\Big[\big\|\mathbf{u}_{\boldsymbol\theta}\big((1 - t)\hat{\mathbf{x}}_0 + t\mathbf{z},\; t\big) - (\mathbf{z} - \hat{\mathbf{x}}_0)\big\|^2\Big]$$

- **为什么相互独立的弦会让常微分方程变弯：** 独立抽取的线段 $(1-t)\mathbf{x}_0 + t\boldsymbol\epsilon$ 处处相交，迫使不相交的边际常微分方程轨迹绕着交点弯曲。
- **回流（Liu、Gong 与 Liu，2022）：** 把噪声 $\mathbf{z}$ 与教师常微分方程的终点 $\hat{\mathbf{x}}_0 = \Phi_{1 \to 0}(\mathbf{z})$ 配对，得到几乎不相交的弦；不过这需要生成完整的合成数据集，并且继承教师的误差。
:::

::: {.col .fig}
@fig:ch17-diff-reflow-straightening
:::
:::
:::

::: {.slide title="流映射与平均速度场（Flow Maps and the Average Velocity Field）"}
[学习常微分方程的解，而不是它的导数]{.kicker}

我们也可以不靠重新配对数据来拉直轨迹，而是训练一个网络去输出**流映射** $\Phi_{t \to s}(\mathbf{x}_t)$，也就是常微分方程轨迹穿过 $(\mathbf{x}_t, t)$ 之后、在时刻 $s \le t$ 到达的那个精确的点：

::: {.cols .vc}
::: {.col}
$$\Phi_{t \to s}(\mathbf{x}_t) = \mathbf{x}_t - \int_s^t \mathbf{u}_\tau(\mathbf{x}_\tau)\,d\tau = \mathbf{x}_t - (t - s)\,\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$$

- **平均速度 $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$：** 弯曲轨迹在 $[s, t]$ 上按时间平均的速度。
- **零步长处的边界条件（$s \to t$）：** 当 $s \to t$ 时，平均速度退化为瞬时速度：
  $$\bar{\mathbf{u}}(\mathbf{x}_t, t, t) = \mathbf{u}_t(\mathbf{x}_t)$$
- **一步与多步采样：** 单独一次求值 $\mathbf{x}_1 - \bar{\mathbf{u}}(\mathbf{x}_1, 0, 1)$ 就从噪声直接跳到数据。
:::

::: {.col .fig}
![](../img/mdl-diffusion-flow-map.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="算例：一维高斯数据上的精确流映射（Worked Example: Exact Flow Map on 1D Gaussian Data）"}
[为什么平均速度保住散布，而 Euler 步会坍缩]{.kicker}

::: {.cols .vc}
::: {.col}
$$\Phi_{t \to s}(x) = (1 - s)\,m + \frac{k_s}{k_t}\big(x - (1 - t)\,m\big)$$

- **精确保持分位数：** 对 $x_0 \sim \mathcal{N}(2, 0.5^2)$，且 $k_t = \sqrt{0.25(1-t)^2 + t^2}$，一维常微分方程从 $t=1$（$k_1 = 1$）到 $s=0$（$k_0 = 0.5$）保持标准化的 z 分数（z-score）。
- **一步 Euler 跳跃（$u_1(x) = x - 2$）：** 落在 $x - (x - 2) = \mathbf{2}$，把方差坍缩到零。
- **一步流映射跳跃（$\bar{u}(x, 0, 1) = 0.5x - 2$）：** 落在 $x - (0.5x - 2) = \mathbf{2 + 0.5x} \sim \mathcal{N}(2, 0.5^2)$。
:::

::: {.col .fig}
@fig:ch17-diff-1d-flow-map
:::
:::
:::

::: {.slide title="刻画流映射的三条微分恒等式（Three Differential Identities Characterizing Flow Maps）"}
[组合、Lagrange 与 Euler 三种表述]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 组合（半群（semigroup））：** $\Phi_{r \to s}(\Phi_{t \to r}(\mathbf{x}_t)) = \Phi_{t \to s}(\mathbf{x}_t)$，在 $r$ 处做学生的两次前向，不用导数（渐进蒸馏、捷径模型）。
- **2. Lagrange（移动终点 $s$）：** $\partial_s \Phi_{t \to s}(\mathbf{x}_t) = \mathbf{u}_s(\Phi_{t \to s}(\mathbf{x}_t))$，在落点计算速度 $\mathbf{u}_s$，落点是 $\Phi_{t \to s}(\mathbf{x}_t)$。
- **3. Euler（移动起点 $t$）：** $\partial_t \Phi_{t \to s} + (\nabla_{\mathbf{x}}\Phi_{t \to s})\mathbf{u}_t = \mathbf{0}$，在起点计算速度 $\mathbf{u}_t$，起点是 $\mathbf{x}_t$，经由一次前向模式 JVP（一致性模型、MeanFlow）。
:::

::: {.col .fig .big}
@fig:ch17-diff-three-flowmap-ids
:::
:::
:::

::: {.slide title="一致性模型：学会跳到 t = 0（Consistency Models: Learning the Jump to t = 0）"}
[沿轨迹强制不变]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{d}{dt}f_{\boldsymbol\theta}(\mathbf{x}_t, t) = \partial_t f_{\boldsymbol\theta}(\mathbf{x}_t, t) + \big(\nabla_{\mathbf{x}} f_{\boldsymbol\theta}(\mathbf{x}_t, t)\big)\,\mathbf{u}_t(\mathbf{x}_t) = \mathbf{0}$$

- **固定的终点 $s = 0$（Song 等人，2023）：** 沿每一条轨迹强制 $f_{\boldsymbol\theta}(\mathbf{x}_t, t) = \Phi_{t \to 0}(\mathbf{x}_t)$，边界条件为 $f_{\boldsymbol\theta}(\mathbf{x}_0, 0) = \mathbf{x}_0$。
- **为什么多步采样需要随机重新加噪：** 因为 $f_{\boldsymbol\theta}$ 只跳到 $s = 0$，第二步必须把 $\hat{\mathbf{x}}_0$ 重新腐蚀到 $t = 0.5$，用的是新噪声 $\boldsymbol\epsilon'$，从而失去确定性常微分方程的双射。
:::

::: {.col .fig}
@fig:ch17-diff-consistency-renoise
:::
:::
:::

::: {.slide title="推导双时间的 MeanFlow 恒等式（Deriving the Two-Time MeanFlow Identity）"}
[平均速度的精确回归目标]{.kicker}

::: {.cols .vc}
::: {.col}
$$\bar{\mathbf{u}}(\mathbf{x}_t, s, t) = \mathbf{u}_t(\mathbf{x}_t) - (t - s)\,\frac{d}{dt}\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$$

- **乘积法则推导（Geng 等人，2025）：** 把 $(t - s)\,\bar{\mathbf{u}}(\mathbf{x}_t, s, t) = \int_s^t \mathbf{u}_\tau(\mathbf{x}_\tau)\,d\tau$ 对 $t$ 求导，$s$ 保持固定，就得到 $\bar{\mathbf{u}}$ 的一个显式不动点（fixed point）目标。
- **单次前向模式 JVP：** 沿 $d\mathbf{x}_t/dt = \mathbf{u}_t$，全导数 $\frac{d}{dt}\bar{\mathbf{u}} = \partial_t\bar{\mathbf{u}} + (\nabla_{\mathbf{x}}\bar{\mathbf{u}})\mathbf{u}_t$ 就是沿切向 $(\mathbf{u}_t, 1)$ 的一次 JVP。
:::

::: {.col .fig}
@fig:ch17-diff-meanflow-jvp
:::
:::
:::

::: {.slide title="统一的流映射损失与停止梯度规则（The Unified Flow-Map Loss and Stop-Gradient Rule）"}
[一个方程里的四种少步方法]{.kicker}

::: {.cols .vc}
::: {.col}
$$\mathcal{L}_{\textrm{FM}}(\boldsymbol\theta) = \mathbb{E}\!\left[\Big\|\bar{\mathbf{u}}_{\boldsymbol\theta}(\mathbf{x}_t, s, t) - \mathrm{sg}\!\Big[\mathbf{u}_{\textrm{ref}} - (t - s)\,\big(\partial_t\bar{\mathbf{u}}_{\boldsymbol\theta} + (\nabla_{\mathbf{x}}\bar{\mathbf{u}}_{\boldsymbol\theta})\mathbf{u}_{\textrm{ref}}\big)\Big]\Big\|^2\right]$$

- **2×2 的统一：** 在教师的 $\hat{\mathbf{u}}_{\boldsymbol\phi}$ 与条件的 $\boldsymbol\epsilon - \mathbf{x}_0$ 之间选择，并在 $s = 0$ 与 $s \le t$ 之间选择，就得到**一致性蒸馏**、**流映射蒸馏**、**一致性训练**和 **MeanFlow**。
- **必须使用的停止梯度 $\mathrm{sg}[\cdot]$：** 把目标里的 $\boldsymbol\theta$ 冻结，学生就不能靠把 $\nabla_{\mathbf{x}}\bar{\mathbf{u}}_{\boldsymbol\theta}$ 坍缩掉来减小方差。
:::

::: {.col .fig}
@fig:ch17-diff-unified-fm-loss
:::
:::
:::

::: {.slide title="实现流映射误差与慢速时间嵌入（Implementing Flow-Map Error & Slow Time Embeddings）" layout="tight"}
[避免时间特征里的 JVP 不稳定]{.kicker}

在代码里，`flow_map_error` 在一次 `jvp` 调用中同时求出 $\bar{\mathbf{u}}_{\boldsymbol\theta}$ 及其方向导数（directional derivative）$d\bar{\mathbf{u}}_{\boldsymbol\theta}/dt$：

@few-step-average-velocity-and-the-meanflow-identity

:::

::: {.slide title="实现流映射误差与慢速时间嵌入（续）（Implementing Flow-Map Error & Slow Time Embeddings (cont.)）" layout="tight"}
[避免时间特征里的 JVP 不稳定]{.kicker}

- **为什么流映射使用慢速的正弦时间频率（`slow = (1e-4, 1.0)`）：**
  - 把 $\sin(\omega t)$ 对 $t$ 求导，等于把该特征乘上它的角频率（angular frequency）：$\frac{d}{dt}\sin(\omega t) = \omega\cos(\omega t)$。
  - 标准的扩散嵌入用的 $\omega$ 最高到 $64$ 或 $1{,}000$，这会把目标里的 JVP 梯度放大 $64\times$ 到 $1{,}000\times$，并使一致性训练失稳（Lu 与 Song，2025）。限制为 $\omega \le 1.0$，时间导数就保持 $O(1)$。
:::

::: {.slide title="在二维混合上训练三个少步学生（Training Three Few-Step Students on the 2D Mixture）"}
[比较蒸馏与无教师的 MeanFlow]{.kicker}

用一个训练了 20,000 步的教师 `TimeMLP`，我们训练三种学生、各六个随机种子（`seeds 2..7`）：`consistency`（$s = 0$，有教师）、`distillation`（$s \le t$，有教师）和 `MeanFlow`（$s \le t$，无教师）：

@!few-step-on-the-running-example-1

- **为什么蒸馏的损失趋近 $0$，而 MeanFlow 停在 $\approx 80$：**
  - 蒸馏出来的学生回归到教师给出的、$(\mathbf{x}_t, s, t)$ 的一个确定性函数上，达到 $\approx 0.03$–$0.08$。
  - MeanFlow 把逐样本的有噪声条件速度 $\boldsymbol\epsilon - \mathbf{x}_0$ 同时放进 $\mathbf{u}_{\textrm{ref}}$ 和 JVP 切向 $(\mathbf{u}_{\textrm{ref}}, 1)$，造成一个很大的、无法再降的条件方差底（$\approx 76$–$85$）。
:::

::: {.slide title="在二维混合上评测少步学生（Benchmarking Few-Step Students on the 2D Mixture）"}
[六个训练随机种子上的 1、2 与 4 次求值]{.kicker}

我们在 $20{,}000$ 个高斯起点上，对照 50 步的教师 Euler 和真实数据，评估全部 18 个训练好的学生网络：

@!few-step-on-the-running-example-2[out=2]
:::

::: {.slide title="在二维混合上评测少步学生（结果）（Benchmarking Few-Step Students on the 2D Mixture (results)）" layout="tall-output"}
[六个训练随机种子上的 1、2 与 4 次求值]{.kicker}

六个随机种子各自的模式权重误差、模式之间游离样本的比例，以及模式内的散布：

@!few-step-on-the-running-example-2[out=1]
:::

::: {.slide title="分析无教师时的模式收缩缺陷（Analyzing the Teacher-Free Mode-Contraction Defect）"}
[为什么预训练的教师速度值得保留]{.kicker}

把双时间 `distillation` 的六个独立随机种子与无教师的 `MeanFlow` 相比，就分离出把教师的边际速度 $\hat{\mathbf{u}}_t(\mathbf{x}_t)$ 换成 $\boldsymbol\epsilon - \mathbf{x}_0$ 的确切效应：

| 方法与步数预算 | 最大模式权重误差（6 个随机种子） | 游离比例（$>3s$） | 模式内散布 | 要点 |
| :--- | :--- | :--- | :--- |
| **真实混合数据** | $0.005$（采样噪声） | $1.1\%$ | **$0.474$** | *（真实目标）* |
| **教师（50 步 Euler）** | $0.003$ | $1.5\%$ | **$0.46$** | 与数据分布很接近 |
| **一致性（$s=0$），1 次跳跃** | $0.002$–$0.006$ | $1.9\%$–$2.1\%$ | **$0.453$–$0.463$** | 一步的权重与散布准确 |
| **蒸馏（$s \le t$），1 / 2 / 4 次跳跃** | $0.001$–$0.006$（全部随机种子） | $2.0\% \to \mathbf{1.0\%}$ | **$0.45$–$0.47$** | 保持散布与确定性映射 |
| **MeanFlow（无教师），1 / 4 次跳跃** | $\le 0.007 \to$ 最高 $\mathbf{0.02}$ | $\approx 4\% \to \approx 1\%$ | **$0.31$–$0.34 \to 0.35$–$0.39$** | **模式散布约收缩 $\approx 30\%$（1 次跳跃），$15$–$25\%$（4 次跳跃）** |

::: {.d2l-note .warn}
**为什么有噪声的 JVP 切向会收缩散布：** 当 $\boldsymbol\epsilon - \mathbf{x}_0$ 驱动 JVP 切向时，修正项 $(t - s)\,d\bar{\mathbf{u}}/dt$ 里的高方差使学生对曲率修正欠拟合（underfitting），部分地退回成粗糙的 Euler 大步，从而缩小模式的方差。
:::
:::

::: {.slide title="在 Fashion-MNIST 上蒸馏少步 U-Net 学生（Distilling a Few-Step U-Net Student on Fashion-MNIST）" layout="tight"}
[零初始化的间隔条件]{.kicker}

要把我们这个 $1.2\text{M}$ 参数的 Fashion-MNIST 速度 U-Net 蒸馏成双时间流映射 `UNetFlowMap`，就把学生初始化为教师的精确副本，并通过一个**零初始化（zero-initialized）线性层**注入步长间隔 $t - s$：

@few-step-average-velocity-and-the-meanflow-identity-2

:::

::: {.slide title="在 Fashion-MNIST 上蒸馏少步 U-Net 学生（续）（Distilling a Few-Step U-Net Student on Fashion-MNIST (cont.)）" layout="tight"}
[零初始化的间隔条件]{.kicker}

- **以教师的速度热启动（warm start）：** 因为 `self.gap` 初始化为零，$\bar{\mathbf{u}}_{\boldsymbol\theta}(\mathbf{x}_t, s, t) = \hat{\mathbf{u}}_{\textrm{teacher}}(\mathbf{x}_t, t)$ 在第 $0$ 步成立。

- **50% 的对角锚定（diagonal anchor）（$s = t$）：** 每个小批量（minibatch）有一半令 $s = t$（那里的目标就是教师的瞬时速度 $\hat{\mathbf{u}}_{\textrm{teacher}}$），于是学生在学习长跳跃 $s < t$ 的 $5{,}000$ 次更新里，不会忘掉切向场。

:::

::: {.slide title="Fashion-MNIST 上的教师 Euler 步与学生跳跃（Teacher Euler vs. Student Jumps on Fashion-MNIST）" layout="tight"}
[从 1 到 50 次求值的 FD 缩放]{.kicker}

评估教师（$1$ 到 $50$ 步 Euler）和两个蒸馏出来的学生（`seed 2, 3`，$1, 2, 4$ 次跳跃），用的是 $1{,}000$ 张共用的噪声图像，少步上的收益非常大：

::: {.cols .vc}
::: {.col}
- **1 次求值：** 教师的 Euler 步坍缩到灰色的数据集均值上（$\mathrm{FD} \approx 160$），而学生的 1 次跳跃得到 **$\mathrm{FD} \approx 11.5$**（低 $14\times$）。
- **2 次求值：** 教师的 Euler 步得到 $\mathrm{FD} \approx 80$，而学生的 2 次跳跃达到 **$\mathrm{FD} \approx 4.5$ 到 $5$**（优于教师 10 步大约 $7$ 的结果）。
- **4 次求值：** 学生达到 **$\mathrm{FD} \approx 3.7$**，与 20 步教师 Euler（$3.5$ 到 $4$）相当，并处在 50 步教师的 $1.4\times$ 以内（其 FD 为 $2.6$）。
:::

::: {.col}
@!few-step-on-images-3
:::
:::
:::

::: {.slide title="保住轨迹：教师的 Euler 步与学生（Trajectory Preservation: Teacher Euler vs. Student）"}
[比较 50 步教师、2 步教师与学生的 1–2 次跳跃]{.kicker}

`UNetFlowMap` 跟着教师的确定性常微分方程走，因此每一列都从同一份噪声 $\mathbf{z}_i$ 出发，得到**同一件衣物**：

@!few-step-on-images-4

- **第 1 行对第 2 行（教师 50 步对 2 步 Euler）：** 两步 Euler 画出模糊、低对比度的残影，往往无法选定正确的衣物类别。
- **第 3 行对第 4 行（学生 1 次跳跃对 2 次跳跃）：** 即便**一次跳跃**（第 3 行）也在几乎每一列恢复 50 步教师的衣物轮廓与明暗；**两次跳跃**（第 4 行）把边缘和纹理变得接近教师的质量。
:::

::: {.slide title="分布匹配蒸馏与评论家（Distribution Matching Distillation (DMD) and Critics）"}
[匹配边际密度，而不是常微分方程轨迹]{.kicker}

::: {.cols .vc}
::: {.col}
$$\nabla_{\boldsymbol\theta} D_{\textrm{KL}}\big(q_{\boldsymbol\theta, t} \,\|\, p_t\big) = \mathbb{E}_{\mathbf{z}, \boldsymbol\epsilon}\!\left[\big(\underbrace{\nabla \log q_{\boldsymbol\theta, t}(\mathbf{x}_t)}_{\text{online fake score}} - \underbrace{\nabla \log p_t(\mathbf{x}_t)}_{\text{frozen teacher score}}\big)^\top \frac{\partial \mathbf{x}_t}{\partial \boldsymbol\theta}\right]$$

- **分布匹配蒸馏（DMD；Yin 等人，2024）：** 给一步生成的假样本重新加噪，$\mathbf{x}_t = (1-t)g_{\boldsymbol\theta}(\mathbf{z}) + t\boldsymbol\epsilon$，并沿各噪声水平 $t$ 上反向 KL 的得分差做下降。
- **相对流映射的取舍：** 加上一个对照真实图像的对抗评论家（ADD / DMD2），可以在一步内超过教师的 FD，但放弃确定性常微分方程轨迹的双射 $\mathbf{z} \leftrightarrow \mathbf{x}_0$。
:::

::: {.col .fig}
@fig:ch17-diff-dmd-two-scores
:::
:::
:::

::: {.slide title="概念检查：流映射、MeanFlow 与停止梯度（Concept Check: Flow Maps, MeanFlow & Stop-Gradients）"}
[检验你的理解]{.kicker}

检验你对流映射恒等式和少步蒸馏的理解：

1. **在一维高斯上核对 MeanFlow 恒等式：** 对 $x_0 \sim \mathcal{N}(2, 0.5^2)$，在 $s = 0, t = 1$，我们得到 $\bar{u}(x, 0, 1) = 0.5x - 2$，瞬时速度为 $u_1(x) = x - 2$。按 MeanFlow 恒等式 $\bar{u} = u_1 - (1 - 0)\frac{d}{dt}\bar{u}$，全导数 $\frac{d}{dt}\bar{u}(x_t, 0, t)$ 在 $t = 1$ 必须等于什么？
2. **为什么两步的模式权重偏向最重的模式：** 在权重为 $(0.5, 0.3, 0.2)$ 的二维混合上，为什么精确速度场上的 2 步 Euler 把模式 1 的权重定成 $0.64$，而不是 $0.50$？

::: {.d2l-note .fragment .fade-up}
**解答：**

1. 由 MeanFlow 恒等式，$\frac{d}{dt}\bar{u} = u_1(x) - \bar{u}(x, 0, 1) = (x - 2) - (0.5x - 2) = \mathbf{0.5\,x}$。（直接地：沿一条轨迹 $\bar{u}(x_t, 0, t) = (x_t - x_0)/t$，因此 $\frac{d}{dt}\bar{u} = (u_t - \bar{u})/t = 0.5x$，在 $t = 1$。）
2. 在 $t = 1$，第一个半步把每一个点瞄向全局数据均值 $\mathbb{E}[\mathbf{x}_0] = (-0.5, -0.7)$，它在空间上离最重的模式 $(-2.5, -1.5)$ 最近，于是在 $t = 0.5$ 把额外的质量推进模式 1 的吸引域（basin of attraction）。
:::
:::

::: {.slide title="概念检查：流映射、MeanFlow 与停止梯度（续）（Concept Check: Flow Maps, MeanFlow & Stop-Gradients (cont.)）"}
[检验你的理解]{.kicker}

3. **在 2 次网络求值（number of function evaluations, NFE）时保住噪声到图像的配对：** 在一致性模型（$s = 0$）、双时间流映射（$s \le t$）和对抗蒸馏的一步生成器之中，哪一个模型给出的、求值两次的样本，仍然只是初始噪声 $\mathbf{z}$ 的确定性函数？

::: {.d2l-note .fragment .fade-up}
**解答：**

3. **只有双时间流映射（$\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$）：** 它沿同一条常微分方程轨迹复合两次确定性跳跃 $\Phi_{0.5 \to 0}(\Phi_{1 \to 0.5}(\mathbf{z}))$，而一致性模型和一步生成器必须注入新的随机噪声 $\boldsymbol\epsilon'$，时刻是 $t = 0.5$。
:::
:::

::: {.slide title="小结：少步生成的几种范式（Summary: Few-Step Generation Paradigms）"}
[要点]{.kicker}

| 方法 | 网络输出与定义域 | 训练要求 | 多步机制 | 主要长处与限制 |
| :--- | :--- | :--- | :--- | :--- |
| **Euler 常微分方程求解器** | 瞬时的 $\mathbf{u}_t(\mathbf{x}_t)$ | 标准的条件流匹配（conditional flow matching, CFM）回归 | $K$ 步切线 | 坍缩到 $\mathbb{E}[\mathbf{x}_0]$（当 $K = 1$）；需要 $20$–$50$ 次 NFE |
| **回流（整流流）** | 瞬时的 $\mathbf{u}_t(\mathbf{x}_t)$ | 在教师配对 $(\hat{\mathbf{x}}_0, \mathbf{z})$ 上重新训练 | 拉直后的 Euler 步 | 把弦拉直，但继承教师样本的误差 |
| **一致性蒸馏** | 终点 $\Phi_{t \to 0}(\mathbf{x}_t)$（$s = 0$） | 预训练教师 + 1 次 JVP | 在 $t'$ 处随机重新加噪 | 一步跳跃很强；第二步需要新噪声 $\boldsymbol\epsilon'$ |
| **流映射蒸馏** | 平均速度 $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ | 预训练教师 + 1 次 JVP | 确定性跳跃 $t \to r \to s$ | 保持模式散布与噪声到样本的双射（$2$ 次跳跃 $\approx 15$ 步 Euler） |
| **MeanFlow** | 平均速度 $\bar{\mathbf{u}}(\mathbf{x}_t, s, t)$ | 无教师（$\boldsymbol\epsilon - \mathbf{x}_0$）+ 1 次 JVP | 确定性跳跃 $t \to r \to s$ | 不需要教师的那一次训练，但有噪声的切向会收缩散布 |
| **分布匹配蒸馏 / 对抗（ADD）** | 一步生成器 $g_{\boldsymbol\theta}(\mathbf{z})$ | 教师 + 假样本得分 / 评论家 | 若 $>1$ 步则重新加噪 | 一步就能追上或超过教师的 FD；失去常微分方程的可反演性（invertibility） |
:::
