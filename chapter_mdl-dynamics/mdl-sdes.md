# 随机微分方程（Stochastic Differential Equations）
:label:`sec_mdl-sdes`

前几节的每一条轨迹都由起点决定，而流从不忘记它从哪里来：两个起点总是到达两个不同的终点。:numref:`chap_diffusion` 的扩散模型（diffusion model）建立在一个会忘记的过程上。它们的*前向过程*（forward process）一点一点地把新噪声混进状态，直到起点什么也不剩，而生成——把它倒着跑——有一个已知的起点。这样的过程也求解一个微分方程，但不是普通微积分能处理的那种。

让我们从一个小到可以手算的情形开始。取一个数 $x_0 = 2$。每一步保留它的 $99\%$，并加上一个标准差为 $\sqrt{0.02} \approx 0.14$ 的独立高斯抽取：

$$
x_{k+1} = 0.99\, x_k + \sqrt{0.02}\; \xi_k, \qquad \xi_k \sim \mathcal{N}(0, 1).
$$

$400$ 步之后，均值是 $2 \cdot 0.99^{400} \approx 0.036$，方差接近 $1$，那里一步去掉的 $2\%$ 与它加上的 $0.02$ 平衡。任何其他起点都结束在同一处，一个几乎来自 $\mathcal{N}(0, 1)$ 的抽取。循环的一个特征看起来奇怪。若它描述步长 $h = 0.01$ 的连续时间过程，则衰减 $0.99 = 1 - h$ 把 $x$ 改变一个 $h$ 阶的量，但噪声的大小是 $\sqrt{h}$，而不是 $h$。这一选择是被迫的。大小为 $h$ 的噪声会在 $h \to 0$ 时消失，而大小为 $\sqrt{h}$ 的噪声存活下来，并且它的平方是 $h$ 阶，与漂移（drift）同阶。普通微积分丢掉小改变的平方，因此仅这一事实就要求一种新的微积分。

这种噪声的极限是布朗运动（Brownian motion），以植物学家 Robert Brown 命名，他在 1827 年观察到来自花粉粒的粒子在水中抖动。Norbert Wiener 在 1923 年把它做成数学对象，Kiyoshi Itô 在 20 世纪 40 年代 :cite:`Ito.1944` 在一条规则上建立了它的微积分：短布朗增量的平方加起来等于经过的时间，因此链式法则（chain rule）多出一项二阶导数。

我们从掷硬币构造布朗运动，并从那条规则构造微积分。然后求解循环背后的过程，即 :numref:`sec_diffusion-gaussian-paths` 的前向过程。给定起点，它在每一时刻的分布都是高斯，因此扩散模型可以用一次抽取把数据加噪到任何水平。模拟及其误差的测量可以等到第二遍阅读。只有关于平方的规则难以相信，而它的证明只有六行。

```{.python .input #sdes-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #sdes-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #sdes-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #sdes-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 布朗运动（Brownian Motion）

### 作为前向过程的噪声（Noise as a Forward Process）
:label:`sec_mdl-why-randomness`

在建造任何机器之前，让我们核对前向过程必须做什么。从分布为 $p_0 = p_{\textrm{data}}$ 的数据出发，它必须结束于一个已知分布，无论数据看起来怎样，

$$
p_0 = p_{\textrm{data}} \;\longrightarrow\; p_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I}),
$$

使得生成总是知道从哪里开始。没有任何固定的流能同时对两个数据集做到这一点。流是可逆映射 $\Phi$（:numref:`sec_mdl-odes-solvers`），因此若它把两个分布 $p$ 与 $q$ 带到同一个分布，应用 $\Phi^{-1}$ 就会表明 $p = q$。

让我们在两个简单到不能再简单的“数据集”上试三个过程：在 $x_0 = 2$ 与 $x_0 = -2$ 处的点质量。

- **只有漂移**，$\dot{x} = -x$。解 $x(t) = x_0 e^{-t}$ 在 $t = 3$ 把两个起点放到 $\pm 2e^{-3} = \pm 0.0996$。它们接近点 $0$，那不是高斯，并且在每一个有限时刻它们仍是两个不同的点。
- **只有噪声**，$dX = \sqrt{2}\, dW$，意思是 $X_t = x_0 + \sqrt{2}\, W_t$，其中噪声 $W$ 的方差随时间线性增长（下一小节构造它）。$X_t$ 的分布，它的*律*（law），是 $\mathcal{N}(x_0, 2t)$：每一团云把中心保持在 $\pm 2$，而标准差 $\sqrt{2t}$ 无界增长（$t = 3$ 时为 $2.45$）。起点只相对于这一增长的宽度被忘记，并且没有极限律。
- **二者一起**，$dX = -X\,dt + \sqrt{2}\, dW$。从任一起点，$t = 3$ 时的律是 $\mathcal{N}(\pm 0.0996,\, 0.9975)$，正如 :numref:`sec_mdl-ornstein-uhlenbeck` 所证明。两个律彼此几乎不可区分，也几乎与 $\mathcal{N}(0, 1)$ 不可区分。

![从两个起点 $x_0=\pm2$ 出发的一次失败、一个可用过程以及我们所用的那个。只有漂移把每一个起点送到点 $0$。只有噪声把每一个起点保持为一团云的中心，其两倍标准差包络 $x_0\pm2\sqrt{2t}$（虚线）无界增长。二者一起把每一个起点带进同一个极限律 $\mathcal N(0,1)$，画在右侧。绿线是均值。](../img/mdl-dyn-sde-paths.svg)
:label:`fig_mdl-dyn-sde-paths`

:numref:`fig_mdl-dyn-sde-paths` 画出三者。只有第一个彻底失败。第二个可用，并且正在使用。一旦它的方差 $2t$ 远大于数据的方差，起点几乎无关紧要。这类过程叫做*方差爆炸*（variance-exploding），因为没有极限律时它们必须把最终方差做得巨大。第三个是本节的运行例子，开篇的循环模拟它。它的漂移把每一个起点拉向零，而噪声补回漂移去掉的方差，二者在方差 $1$ 处平衡。

一般地，这类前向过程是确定性向量场（vector field）加上一项噪声。对 $\mathbb{R}^d$ 中的数据，我们写

$$
d\mathbf{X} \;=\; \underbrace{\mathbf{f}(\mathbf{X}, t)\,dt}_{\textrm{drift}}
\;+\; \underbrace{g(t)\,d\mathbf{W}}_{\textrm{diffusion}},
$$
:eqlabel:`eq_mdl-sde-template`

它读作：在短时间 $dt$ 上，状态按速度 $\mathbf{f}$ 乘以 $dt$ 移动，并受到一次随机踢，其大小由噪声幅度（noise amplitude）$g$ 设定。漂移引导均值，扩散（diffusion）注入方差。到目前为止，踢 $d\mathbf{W}$ 只是一个符号。我们在一个坐标里给它意义，只在 Itô 微积分的末尾回到 $\mathbb{R}^d$。

### 从随机游走到 Wiener 过程（From Random Walks to the Wiener Process）
:label:`sec_mdl-wiener-process`

我们通过取最简单随机过程的极限，给符号背后放一个对象：由掷硬币驱动的游走。极限解释了循环里的平方根。

固定步长时长 $\Delta t$，让游走者走独立的大小为 $\pm\sqrt{\Delta t}$ 的步，每一个符号由公平硬币选出。$k$ 步之后，在时刻 $t = k\,\Delta t$，位置是 $k$ 个独立、均值为零、各自方差为 $\Delta t$ 的步之和。独立项的方差相加（:numref:`subsec_mdl-covariance`），因此

$$
\mathbb{E}\!\left[W^{(\Delta t)}_t\right] = 0,
\qquad
\textrm{Var}\!\left(W^{(\Delta t)}_t\right) = k\,\Delta t = t,
$$

无论步长多大。例如取 $\Delta t = 0.01$，$100$ 步 $\pm 0.1$ 在时刻 $1$ 给出方差 $100 \cdot 0.01 = 1$。同一时钟上 $\pm 0.01$ 的步会给出方差 $0.01$，而 $\pm 1$ 的步会给出 $100$。一般地，大小为 $c\,\Delta t^{a}$ 的步在时刻 $t$ 给出方差 $c^2\, t\, \Delta t^{2a - 1}$，它对 $a > \tfrac12$ 趋于 $0$，对 $a < \tfrac12$ 趋于 $\infty$。只有平方根在极限里留下有限非零方差，这就是为什么它在下面每一种数值格式的噪声项里回来。

当 $\Delta t \to 0$，时刻 $t$ 之前的步数无界增长，中心极限定理（:numref:`subsec_mdl-gaussian-clt`）使位置成为高斯：许多独立、均值为零、总方差为 $t$ 的项之和近似 $\mathcal{N}(0, t)$。

极限过程叫做**布朗运动**或 **Wiener 过程**（Wiener process） :cite:`Wiener.1923`。它由四条性质定义：

1. $W_0 = 0$；
2. **独立增量**（independent increments）：对 $s < t$，增量 $W_t - W_s$ 独立于直到时刻 $s$ 的整条路径；
3. **高斯增量**（Gaussian increments）：$W_t - W_s \sim \mathcal{N}(0,\, t - s)$；
4. 连续的样本路径。

具有这些性质的过程存在，是 Wiener 定理；重新缩放的游走收敛到它，是 Donsker 定理；二者我们都当作已知。过程永远以标准差 $\sqrt{t}$ 扩散（:numref:`fig_mdl-dyn-brownian-paths`），其增量的形式是

$$
\Delta W \;=\; W_{t + \Delta t} - W_t \;=\; \sqrt{\Delta t}\;\xi,
\qquad \xi \sim \mathcal{N}(0, 1),
$$
:eqlabel:`eq_mdl-sde-increment`

一个标准正态抽取乘以 $\sqrt{\Delta t}$。

![一条 $1000$ 步 $\pm\sqrt{0.001}$ 的掷硬币游走，在网格 $\Delta t=0.1$、$0.01$ 与 $0.001$ 上观看（淡灰：完整路径）。每一种看法本身都是步方差为 $\Delta t$ 的随机游走；细化网格填入细节而不改变大尺度路径。在每一个固定时刻，散布跟随 $\pm\sqrt t$ 与 $\pm2\sqrt t$ 包络。](../img/mdl-dyn-brownian-paths.svg)
:label:`fig_mdl-dyn-brownian-paths`

独立增量也固定了 $W$ 在两个时刻的值如何相关。对 $s \le t$ 写 $W_t = W_s + (W_t - W_s)$。增量独立于 $W_s$ 且均值为零，因此 $\textrm{Cov}(W_s, W_t) = \mathbb{E}[W_s^2] = s = \min(s, t)$：游走把时刻 $s$ 的位置向前携带，并加上与它不相关的噪声。这个公式比它一行的证明所暗示的更有价值。联合高斯的值由它们的均值与协方差决定，因此在任何有限个时刻上取值联合高斯、均值为零、协方差为 $\min(s, t)$、路径连续的过程，就是布朗运动。

同样的增量使路径粗糙。布朗路径连续但处处不可微，这是 Paley、Wiener 与 Zygmund 的定理 :cite:`Paley.Wiener.Zygmund.1933`。增量缩放 :eqref:`eq_mdl-sde-increment` 给出启发式理由：

$$
\left|\frac{\Delta W}{\Delta t}\right|
= \frac{|\xi|}{\sqrt{\Delta t}}
\;\longrightarrow\; \infty
\quad \textrm{in probability as } \Delta t \to 0,
$$

因此差商随步长收缩而无界增长。这不是证明（它排除每一个固定时刻的导数，而“处处”关心所有时刻同时），但它显示了障碍。

把时间按因子 $c$、空间按 $\sqrt{c}$ 重新缩放，仍得到布朗运动（练习 :exref:`ex_mdl-sdes-brownian-scaling-exit-times`），因此放大路径会在每一个尺度上看到同样的粗糙，而可微曲线会展平成它的切线。因此 $dW/dt$ 不存在，$dW$ 必须在积分内部被赋予意义。Itô 微积分提供那个意义。

### 布朗路径的模拟（Simulation of Brownian Paths）

增量形式 :eqref:`eq_mdl-sde-increment` 也是一条模拟配方：取 $\sqrt{\Delta t}\,\xi$ 步的累积和。我们在 $[0, 1]$ 上用 $500$ 步生成 $20{,}000$ 条路径，并向它们提出一个问题。在任何一个时刻 $W_t \sim \mathcal{N}(0, t)$，因此 $95.4\%$ 的路径落在 $\pm 2\sqrt{t}$ 以内，即 :numref:`fig_mdl-dyn-brownian-paths` 的外包络。有多大比例在所有时刻都留在包络以内？在跑单元格之前值得猜一猜。

```{.python .input #sdes-brownian-paths}
rng = np.random.default_rng()
T_bm, n_bm, n_paths = 1.0, 500, 20000
dt_bm = T_bm / n_bm
dW_bm = np.sqrt(dt_bm) * rng.standard_normal((n_paths, n_bm))
W_bm = np.cumsum(dW_bm, axis=1)              # W at t = dt, 2 dt, ..., 1
band = 2 * np.sqrt(dt_bm * np.arange(1, n_bm + 1))  # 2 sqrt(t) on the grid
inside = np.abs(W_bm) < band
print(f'inside +-2 sqrt(t) at t = 1:   {inside[:, -1].mean():.3f}'
      '   (Gaussian: 0.954)')
for stride in (10, 1):                       # same paths, coarse then fine grid
    print(f'inside at all {n_bm // stride} grid times: '
          f'{inside[:, stride - 1::stride].all(axis=1).mean():.3f}')
```

在单个时刻 $t = 1$，比例约为 $95\%$，正如它必须的那样。但只有大约十条路径里的七条在 $50$ 个等距时刻的每一个都在里面，而在全部 $500$ 个时刻只有略多于一半。在每一个时刻都成立的带，对一条路径并不成立：每一次观看都是又一次发现路径在外面的机会。若在每一瞬间观看，没有路径留在里面，因为在 $t = 0$ 附近，布朗路径一次又一次穿过 $\pm 2\sqrt{t}$（迭代对数律，我们不证明）。关于一个时刻的律的陈述，远弱于关于整条路径的陈述，二者作为模拟的弱误差与强误差回来（:numref:`sec_mdl-sde-strong-weak`）。

## Itô 微积分（Itô Calculus）

### 二次变差（Quadratic Variation）
:label:`sec_mdl-quadratic-variation`

普通微积分把泰勒展开停在一阶，因为小改变的平方可以忽略。对布朗运动这一点失败，而本小节的结果说明失败到什么程度。它是本节其余部分所依赖的那一条。

取划分 $0 = t_0 < t_1 < \cdots < t_n = t$，增量 $\Delta t_i = t_{i+1} - t_i$，网格 $h_{\max} = \max_i \Delta t_i$，并沿它把一条路径的增量平方加起来。对满足 $|x'| \le M$ 的可微路径 $x$，中值定理给出 $|\Delta x_i| \le M\, \Delta t_i$，因此

$$
\sum_{i} (\Delta x_i)^2
\;\le\; M^2 \sum_i \Delta t_i^2
\;\le\; M^2\, h_{\max}\, t
\;\longrightarrow\; 0
$$

当网格收缩：光滑增量的平方是 $\Delta t^2$ 阶。布朗增量的平方是 $\Delta t$ 阶，因为 $\mathbb{E}[(\Delta W_i)^2] = \Delta t_i$，并且无论网格多细，这些加起来都是 $t$（:numref:`fig_mdl-dyn-qv-convergence`）。和是随机的，但它的涨落在极限里消失。

**命题（布朗运动的二次变差）。** *当网格 $h_{\max} \to 0$，*

$$
Q_n \;=\; \sum_{i=0}^{n-1} \left(W_{t_{i+1}} - W_{t_i}\right)^2
\;\longrightarrow\; t
\quad \textrm{in mean square:} \quad
\mathbb{E}\!\left[(Q_n - t)^2\right] \to 0.
$$
:eqlabel:`eq_mdl-sde-qv`

**证明。** 每一个增量是 $\mathcal{N}(0, \Delta t_i)$，因此 $\mathbb{E}[(\Delta W_i)^2] = \Delta t_i$，并且对每一个划分 $\mathbb{E}[Q_n] = \sum_i \Delta t_i = t$。对散布，高斯的四阶矩是 $3\,\Delta t_i^2$，因此 $\textrm{Var}\!\left((\Delta W_i)^2\right) = 3\Delta t_i^2 - \Delta t_i^2 = 2\Delta t_i^2$；增量独立，因此它们的方差相加：

$$
\mathbb{E}\!\left[(Q_n - t)^2\right] = \textrm{Var}(Q_n)
= \sum_i 2\,\Delta t_i^2
\;\le\; 2\,h_{\max} \sum_i \Delta t_i = 2\,h_{\max}\, t \;\longrightarrow\; 0,
$$

均方收敛随之而来。$\blacksquare$

这个陈述值得再看一眼：每一个增量都是随机的，而在极限里它们平方之和不是。在 $[0, 1]$ 的 $n$ 个区间的均匀网格上，证明给和以标准差 $\sqrt{2/n}$，对 $n = 16$ 是 $0.35$，对 $n = 2^{18}$ 是 $0.003$。

![沿一条布朗路径、网格为 $n = 16$、$256$ 与 $4096$ 个区间的增量平方的运行和（越暗网格越细）。和接近 $y = t$，而光滑路径 $\sin 2\pi t$（灰）的和像 $2\pi^2/n$ 那样收缩。](../img/mdl-dyn-qv-convergence.svg)
:label:`fig_mdl-dyn-qv-convergence`

命题通常写成 **Itô 乘法表**（Itô multiplication table），即微分乘积的工作规则：

$$
(dW)^2 = dt, \qquad dW\,dt = 0, \qquad (dt)^2 = 0.
$$
:eqlabel:`eq_mdl-sde-ito-table`

第一条规则是 :eqref:`eq_mdl-sde-qv` 的简写，并且它是关于和的陈述。单个增量平方是 $\Delta t\,\xi^2$，它很少接近 $\Delta t$：大约四次里有一次低于 $\Delta t$ 的十分之一，大约六次里有一次高于 $\Delta t$ 的两倍。只有许多步上的和安定下来，正如证明所示。（对掷硬币游走，每一步的平方都等于 $\Delta t$，没有任何东西需要安定。）另外两条规则记录：$dW\,dt$（大小 $\Delta t^{3/2}$）与 $(dt)^2$ 比 $\Delta t$ 消失得更快，在极限里没有贡献。

在细网格上，涨落如此之小，以至于单条路径就显示极限。我们在 $[0, 1]$ 的 $2^{18}$ 个区间上采样一条路径，在更粗的子网格上观看它，并在预测的标准差旁边打印它的平方和。作为比较，我们打印光滑路径 $x(t) = \sin 2\pi t$ 的同一个和，旁边是 $2\pi^2/n$，即网格 $1/n$ 乘以 $\int_0^1 x'(t)^2\,dt = 2\pi^2$。

```{.python .input #sdes-quadratic-variation}
n_fine = 2**18
dW_qv = np.sqrt(1.0 / n_fine) * rng.standard_normal(n_fine)
W_qv = np.concatenate([[0.0], np.cumsum(dW_qv)])
print(f'{"n":>7} {"QV of W":>8} {"sqrt(2/n)":>10} {"QV of sin":>10}'
      f' {"2 pi^2/n":>9}')
for k in range(4, 19, 2):
    n = 2**k
    W_n = W_qv[::n_fine // n]                 # the same path on a coarser grid
    s_n = np.sin(2 * np.pi * np.linspace(0, 1, n + 1))
    print(f'{n:7d} {np.sum(np.diff(W_n)**2):8.4f} {np.sqrt(2 / n):10.4f} '
          f'{np.sum(np.diff(s_n)**2):10.6f} {2 * np.pi**2 / n:9.6f}')
```

布朗列以证明所预测的标准差 $\sqrt{2/n}$ 在 $1$ 附近散布。在 $16$ 个区间上，它通常落在约 $0.5$ 与 $1.6$ 之间，而在 $n = 2^{18}$ 时它在 $1$ 的约 $0.01$ 以内。光滑列在 $n = 16$ 时仍是 $1.22$，但它像 $2\pi^2/n$ 那样收缩，并且从 $n = 256$ 起与该预测吻合到三位数字。

### Itô 积分（The Itô Integral）
:label:`sec_mdl-ito-integral`

粗糙路径迫使我们直接定义对 $dW$ 的积分。我们从最简单的一个开始，$\int_0^t W\,dW$，并发现通常的 Riemann 和定义并不挑出一个答案。

对光滑的积分变量，被积函数在每个区间的左端点、右端点或中点求值的 Riemann 和都收敛到同一个极限。这里它们不收敛。以 $W$ 本身为被积函数，右端点和超过左端点和

$$
\sum_i W_{t_{i+1}}\,\Delta W_i - \sum_i W_{t_i}\,\Delta W_i
= \sum_i \left(W_{t_{i+1}} - W_{t_i}\right)\Delta W_i = \sum_i (\Delta W_i)^2
\;\longrightarrow\; t,
$$

由刚刚证明的命题。“同一个”积分的两种离散化相差一个有限、确定的量。让我们看一条 $1000$ 步的路径。

```{.python .input #sdes-left-right-sums}
n_lr = 1000
dt_lr = 1.0 / n_lr
t_lr = np.linspace(0, 1, n_lr + 1)
dW_lr = np.sqrt(dt_lr) * rng.standard_normal(n_lr)
W_lr = np.concatenate([[0.0], np.cumsum(dW_lr)])
left = np.sum(W_lr[:-1] * dW_lr)              # integrand at the left endpoint
right = np.sum(W_lr[1:] * dW_lr)              # integrand at the right endpoint
print(f'left sum {left:.4f}   right sum {right:.4f}')
print(f'right - left {right - left:.4f}   sum of (dW)^2 {np.sum(dW_lr**2):.4f}')
```

左端和是一个随机数，每次运行都变。右端和在每一个打印数字上都超过它，超过的量是增量平方之和，正如上面的恒等式所说它必须如此。这次运行加上的是间隙的大小。它通常落在 $1$ 的约 $0.1$ 以内（它的标准差是 $\sqrt{2/1000} \approx 0.045$），而更细的网格不会合上它。

两个和都有极限，并且我们可以用已有的东西找到它们。它们的总和是望远镜式的，因为 $\left(W_{t_{i+1}} + W_{t_i}\right)\Delta W_i = W_{t_{i+1}}^2 - W_{t_i}^2$ 在每一个划分上加起来是 $W_t^2$，而它们的差趋于 $t$。因此左端和趋于 $\tfrac12\left(W_t^2 - t\right)$，右端和趋于 $\tfrac12\left(W_t^2 + t\right)$，在均方意义下。普通微积分会回答 $\tfrac12 W_t^2$，它既不是这个极限也不是那个极限，而是它们的平均。我们必须选择一个求值点，而选择改变答案。两个和中的哪一个应当是积分？

Itô 的选择是左端点，使得被积函数从不看见即将到来的增量。公平游戏解释原因。把 $\Delta W_i$ 想成第 $i$ 次公平赌注的结果，把 $H_i$ 想成押在它上面的赌注。赌徒必须从时刻 $t_i$ 已知的东西选择赌注，在赌注结算之前，而总赢利是 $\sum_i H_i\,\Delta W_i$。因为增量 $\Delta W_i$ 独立于时刻 $t_i$ 已知的一切，包括 $H_i$，每一次赌注的期望赢利是 $\mathbb{E}[H_i\,\Delta W_i] = \mathbb{E}[H_i]\,\mathbb{E}[\Delta W_i] = 0$，因此没有任何下注策略有正的期望赢利。能偷看结果的赌注平均会赚钱。右端点和放置这样的赌注，而它的均值确实是 $t$，不是零。

定义把这条规则写下来。若被积函数在每个区间上的值在该区间上的增量被抽出之前就决定，则它是*可料的*（predictable）。**简单可料过程**（simple predictable process）$H$ 在每个区间上为常数，$H_s = H_i$ 对 $s \in (t_i, t_{i+1}]$，其中 $H_i$ 由直到时刻 $t_i$ 的路径决定，并且 $\mathbb{E}[H_i^2] < \infty$。它的 **Itô 积分**（Itô integral）是赢利之和，

$$
\int_0^t H_s \, dW_s
\;=\; \sum_i H_i\left(W_{t_{i+1}}-W_{t_i}\right).
$$
:eqlabel:`eq_mdl-sde-ito-integral`

公平游戏论证表明它均值为零，$\mathbb{E}\!\left[\int_0^t H\,dW\right] = 0$。它的方差也可以计算。

**命题（Itô 等距）。** *对简单可料的 $H$，*

$$
\mathbb{E}\!\left[\left(\int_0^t H_s\,dW_s\right)^{\!2}\,\right]
\;=\; \int_0^t \mathbb{E}\!\left[H_s^2\right] ds.
$$
:eqlabel:`eq_mdl-sde-ito-isometry`

**证明。** 展开 :eqref:`eq_mdl-sde-ito-integral` 中和的平方。需要小心的一步是交叉项。$i < j$ 的交叉项含有因子 $\Delta W_j$，它独立于时刻 $t_j$ 已知的一切，包括乘积 $H_i\,\Delta W_i\,H_j$。因此期望因子分解：$\mathbb{E}\!\left[H_i\,\Delta W_i\, H_j\, \Delta W_j\right] = \mathbb{E}\!\left[H_i\,\Delta W_i\, H_j\right]\mathbb{E}[\Delta W_j] = 0$。对角项以同样方式因子分解成 $\mathbb{E}\!\left[H_i^2\right]\mathbb{E}\!\left[(\Delta W_i)^2\right] = \mathbb{E}\!\left[H_i^2\right]\Delta t_i$。把对角加起来给出 $\sum_i \mathbb{E}[H_i^2]\,\Delta t_i = \int_0^t \mathbb{E}[H_s^2]\,ds$。$\blacksquare$

等距也把定义带到阶梯过程之外，到达诸如 $H = W$ 本身这样的被积函数。它说 $H \mapsto \int H\,dW$ 保持范数 $\|H\|^2 = \int_0^t \mathbb{E}[H_s^2]\,ds$。因此若简单可料过程在这个范数下收敛到 $H$，它们的积分在均方意义下收敛，而极限被取作 $\int_0^t H\,dW$ 的定义。零均值与等距在极限中存活，并对每一个有限范数的可料 $H$ 成立，而这类连续被积函数的左端点和收敛到它的积分。我们不证明这些陈述；见 :citet:`Oksendal.2003`，第 3 章。

我们开始时的积分现在有了值，即它的左端点和的极限：

$$
\int_0^t W_s\,dW_s = \tfrac12\left(W_t^2 - t\right).
$$
:eqlabel:`eq_mdl-sde-wdw`

这是普通微积分的答案减去 $t/2$。$-t/2$ 给它公平游戏必须有的零均值，因为 $\mathbb{E}[W_t^2] = t$。等距也可以在它上面核对。它把噪声积分的方差变成二阶矩的普通积分，这里在 $t = 1$ 时是 $\int_0^1 \mathbb{E}[W_s^2]\,ds = \int_0^1 s\,ds = \tfrac12$，而闭式一致：$W_1^2$ 是标准正态的平方，方差为 $2$，因此 $\textrm{Var}\big(\tfrac12(W_1^2 - 1)\big) = \tfrac14 \cdot 2 = \tfrac12$。

其他求值点定义其他积分。中点选择，或左端和与右端和的平均，定义 *Stratonovich 积分*（Stratonovich integral） :cite:`Stratonovich.1966`。它服从普通链式法则，正如上面的平均 $\tfrac12 W_t^2$ 所暗示，但放弃零均值，因为它的被积函数看见即将到来增量的一半。本书使用 Itô 约定，有两个原因：零均值使期望容易，而最简单的模拟步——在步的起点评估系数——是 Itô 和（练习 :exref:`ex_mdl-sdes-ito-versus-stratonovich`）。

### 漂移、扩散与解（Drift, Diffusion, and Solutions）
:label:`sec_mdl-sde-definition`

有了积分，前向过程模板 :eqref:`eq_mdl-sde-template` 获得意义。**随机微分方程**（stochastic differential equation, SDE）写成

$$
dX = f(X, t)\,dt + g(X, t)\,dW,
$$
:eqlabel:`eq_mdl-sde-general`

而微分形式是积分方程的简写

$$
X_t = X_0 + \int_0^t f(X_s, s)\,ds + \int_0^t g(X_s, s)\,dW_s,
$$

一个普通积分加上一个 Itô 积分。在短步上，系数冻结在它的起点，$\mathbb{E}[dX] = f\,dt$ 且 $\textrm{Var}(dX) = g^2\,dt$。因此**漂移** $f$ 是条件均值速度，而**扩散**系数 $g$ 设定方差被泵入的速率 $g^2$。取 $g \equiv 0$，方程就是 :numref:`sec_mdl-odes-solvers` 的常微分方程（ordinary differential equation, ODE），而取 $f \equiv 0$ 与常数 $g$，它就是 :numref:`fig_mdl-dyn-sde-paths` 的只有噪声的过程 $X_t = X_0 + g\,W_t$。

什么是解？对常微分方程它是一条曲线。这里它对每一条布朗路径是一条曲线。若 $f$ 与 $g$ 关于 $x$ 是 Lipschitz 的，并且至多线性增长，$|f(x, t)| + |g(x, t)| \le C(1 + |x|)$，并且 $X_0$ 独立于 $W$ 且 $\mathbb{E}[X_0^2] < \infty$，则起点与布朗路径唯一决定解路径（:citet:`Oksendal.2003`，定理 5.2.1）。证明是 :numref:`sec_mdl-ode-existence-uniqueness` 的 Picard 迭代的随机版本，用等距代替积分界。因此全部随机性都坐在 $W$ 里。从同一起点用新鲜噪声把方程跑许多次，给出像 :numref:`fig_mdl-dyn-sde-paths` 那样的一团路径，而生成模型关心的是每一时刻这团云的律。

有一个区分在我们模拟时会要紧。若噪声幅度只依赖于时间，$g = g(t)$，如模板 :eqref:`eq_mdl-sde-template` 以及本章每一个扩散模型随机微分方程，包括运行例子，则噪声是**加性的**（additive）。若幅度依赖于状态，$g = g(X, t)$，如波动与其水平成正比的股价，则它是**乘性的**（multiplicative）。差别看起来是装饰性的，但它决定模拟路径跟随真路径有多准确（:numref:`sec_mdl-sde-strong-weak`）。

### Itô 公式（Itô's Lemma）
:label:`sec_mdl-ito-lemma`

要用随机微分方程计算，我们需要链式法则：若 $X$ 求解一个随机微分方程，函数 $\phi(X_t, t)$ 求解什么方程？普通链式法则会给出 $d(W^2) = 2W\,dW$，而我们知道这是错的，因为由 :eqref:`eq_mdl-sde-wdw`，$\int_0^t 2W\,dW = W_t^2 - t$。缺了什么。

游走的一步显示缺失项从哪里来，以及对其他函数它是什么。取 $\phi(x) = x^2$ 以及从 $x$ 出发的一步 $\pm\sqrt{\Delta t}$，每一个符号概率 $\tfrac12$。一步之后 $\phi$ 的平均是

$$
\tfrac12\left[(x + \sqrt{\Delta t})^2 + (x - \sqrt{\Delta t})^2\right]
= x^2 + \Delta t
= \phi(x) + \tfrac12\phi''(x)\,\Delta t ,
$$

因为 $\phi'' = 2$。上升来自步的平方，对掷硬币每一次都是 $\Delta t$，而普通链式法则把它丢掉。

取 $x = 0.7$ 与 $\Delta t = 0.25$，一步落在 $0.2$ 或 $1.2$，那里 $\phi$ 是 $0.04$ 或 $1.44$。平均 $0.74$ 比 $\phi(0.7) = 0.49$ 高出 $0.25 = \Delta t$（:numref:`fig_mdl-dyn-ito-jensen`）。凸函数从对称噪声获益，并且因为布朗增量的平方是 $dt$ 阶，单位时间的获益 $\tfrac12\phi''$ 在极限里不消失。

![作为 Jensen 间隙的 Itô 校正。从 $x$ 出发的一步 $\pm\sqrt{\Delta t}$ 把凸的 $\phi$ 移到一个平均，它比 $\phi(x)$ 高出 $\tfrac12\phi''(x)\,\Delta t$；这里 $\phi=x^2$，$x=0.7$，$\Delta t=0.25$，间隙是 $0.25$。](../img/mdl-dyn-ito-jensen.svg)
:label:`fig_mdl-dyn-ito-jensen`

一般公式来自同样的计算。设 $X$ 求解 $dX = f\,dt + g\,dW$，并设 $\phi(x, t)$ 光滑。$\phi$ 的小改变，因为一阶不再够而展开到二阶，是

$$
d\phi = \phi_t\,dt + \phi_x\,dX + \tfrac12 \phi_{xx}\,(dX)^2 + \cdots.
$$

代入 $dX = f\,dt + g\,dW$，并用表 :eqref:`eq_mdl-sde-ito-table` 乘开 $(dX)^2$：

$$
(dX)^2 = f^2 (dt)^2 + 2 f g\, dt\, dW + g^2 (dW)^2 = g^2\,dt.
$$

漂移项与交叉项消失，噪声项在一阶存活。收集各项给出随机微积分的链式法则。我们所给的是启发式推导，因此我们把结果陈述为定理而不给证明。

**定理（Itô 公式）。** *设 $X$ 在上一小节的条件下求解 $dX = f\,dt + g\,dW$，并设 $\phi \in C^{1,2}$，关于时间一次连续可微、关于状态两次。则 $Y_t = \phi(X_t, t)$ 满足*

$$
d\phi \;=\; \left(\phi_t + f\,\phi_x + \tfrac12 g^2\,\phi_{xx}\right) dt
\;+\; g\,\phi_x \, dW.
$$
:eqlabel:`eq_mdl-sde-ito-lemma`

这是本学科的工作公式：普通链式法则，加上二阶导数的一半乘以方差到达的速率。新项 $\tfrac12 g^2 \phi_{xx}\,dt$ 叫做 **Itô 校正**（Itô correction）。证明必须在均方意义下控制泰勒展开的余项（:citet:`Oksendal.2003`，第 4 章），并且它需要状态的两个导数：引理并不按所述适用于有折点的函数，例如 $\phi(x) = |x|$。

**例 1：$W^2$。** 取 $X = W$（因此 $f = 0$，$g = 1$）与 $\phi(x) = x^2$。引理给出 $d(W^2) = 2W\,dW + dt$，带有普通链式法则丢掉的 $dt$。积分形式是 $W_t^2 = \int_0^t 2W_s\,dW_s + t$，再次是 :eqref:`eq_mdl-sde-wdw`。引理的一行代替了望远镜和。

校正可以在它累积时被观看。在任何网格上，$W_t^2$ 与 $\int_0^t 2W\,dW$ 的左端点和之间的间隙是望远镜式的，$W_t^2 - \sum_{t_i < t} 2W_{t_i}\Delta W_i = \sum_{t_i < t} (\Delta W_i)^2$，因此它是运行二次变差，应当跟随直线 $t$。我们重用左端和与右端和的那条路径。

```{.python .input #sdes-ito-correction}
ito = np.concatenate([[0.0], np.cumsum(2 * W_lr[:-1] * dW_lr)])  # int 2W dW
gap = W_lr**2 - ito
print(f'final gap W_1^2 - int 2W dW = {gap[-1]:.4f}   (Ito correction: t = 1)')
print(f'max |gap_t - t| along the path = {np.abs(gap - t_lr).max():.4f}')
d2l.plot(t_lr, [W_lr**2, ito, ito + t_lr], 't', 'value',
         legend=['$W_t^2$', 'naive $\\int_0^t 2W\\,dW$',
                 '$\\int_0^t 2W\\,dW + t$'], figsize=(5, 3))
```

标为 naive 的曲线是 Itô 积分 $\int_0^t 2W\,dW$，普通链式法则会把它当作 $W_t^2$。它下垂到 $W_t^2$ 之下，加上 $t$ 把它放回上面。沿整条路径，间隙通常保持在 $t$ 的约 $0.1$ 以内，因为由 :eqref:`eq_mdl-sde-qv` 的证明，它在时刻 $t$ 的标准差是 $\sqrt{2t\,\Delta t} \le 0.045$，在这个网格上。在 $t = 1$，间隙就是先前单元格打印的增量平方之和。

**例 2：几何布朗运动。** 随机微分方程 $dX = \mu X\,dt + \nu X\,dW$，其中 $X_0 > 0$，模拟一个以平均速率 $\mu$ 增长、噪声与其大小成正比的量。它是 Samuelson 的股价模型 :cite:`Samuelson.1965`，Black 与 Scholes 的期权定价公式建立在它之上 :cite:`Black.Scholes.1973`。它的噪声是乘性的。把引理用到 $\phi(x) = \log x$，其中 $\phi' = 1/x$，$\phi'' = -1/x^2$，以及 $g^2 = \nu^2 x^2$。对数只对 $x > 0$ 光滑，因此暂时假定 $X$ 保持为正：

$$
d\log X = \left(\mu - \tfrac12\nu^2\right) dt + \nu\, dW,
\qquad\textrm{so}\qquad
X_t = X_0 \exp\!\left(\left(\mu - \tfrac12\nu^2\right) t + \nu W_t\right).
$$
:eqlabel:`eq_mdl-sde-gbm`

我们得到的公式是正的，并且把引理用到它作为 $W_t$ 与 $t$ 的函数上，确认它求解方程，从而去掉假设。$-\tfrac12\nu^2$ 是 $\phi'' < 0$ 时的校正：凹函数从对称噪声受损。因此噪声把典型增长率 $\mu - \tfrac12\nu^2$ 降到平均增长率 $\mu$ 之下，而练习 :exref:`ex_mdl-sdes-geometric-brownian-motion-correction` 表明 $X_t$ 的均值与中位数漂离多远。我们将对照这个精确解测量模拟误差。

在若干维里模式相同，我们把结果当作已知 :cite:`Oksendal.2003`。对 $d\mathbf{X} = \mathbf{f}\,dt + \mathbf{G}\,d\mathbf{W}$，其中 $\mathbf{X} \in \mathbb{R}^d$，矩阵 $\mathbf{G}$，以及坐标为独立标量布朗运动的布朗运动 $\mathbf{W}$，乘法表读作 $dW_i\, dW_j = \delta_{ij}\,dt$，而二次连续可微的 $\phi$ 满足

$$
d\phi(\mathbf{X}) \;=\; \nabla\phi \cdot d\mathbf{X}
\;+\; \tfrac12 \sum_{i,j} \left(\mathbf{G} \mathbf{G}^\top\right)_{ij}
\frac{\partial^2\phi}{\partial x_i\, \partial x_j} \; dt .
$$
:eqlabel:`eq_mdl-ito-multivariate`

校正用噪声的协方差速率 $\mathbf{G}\mathbf{G}^\top$ 加权每一个二阶导数。本章的扩散模型随机微分方程同等对待每一个坐标，$\mathbf{G} = g(t)\,\mathbf{I}$，对它们它约化为 $\tfrac12 g(t)^2 \sum_i \partial^2\phi/\partial x_i^2\; dt$，即 $\phi$ 的拉普拉斯算子（Laplacian）的倍数。下一节需要这种形式的引理。

## Ornstein–Uhlenbeck 过程（The Ornstein–Uhlenbeck Process）
:label:`sec_mdl-ornstein-uhlenbeck`

运行例子现在得到它的名字与它的解。Ornstein–Uhlenbeck（OU）过程 :cite:`Uhlenbeck.Ornstein.1930` 是

$$
dX = -\theta X \, dt + g\,dW, \qquad \theta > 0,
$$
:eqlabel:`eq_mdl-sde-ou`

即 :numref:`sec_mdl-linear-odes-stability` 的衰减常微分方程 $\dot{x} = -\theta x$ 加上幅度恒为 $g$ 的噪声。它的作者为被分子踢、被摩擦减速的粒子的速度写下它。漂移以速率 $\theta$ 把偏离拉回零，而噪声不断产生新的偏离（:numref:`fig_mdl-dyn-ou-mean-reversion`）。开篇的循环就是这个过程，取 $\theta = 1$ 与 $g = \sqrt{2}$，在步长 $h = 0.01$ 的网格上通过在每一步冻结漂移而前进：一步乘以 $1 - \theta h = 0.99$，并加上标准差为 $g\sqrt{h} = \sqrt{0.02}$ 的噪声。

![均值回复。漂移 $-\theta x$（箭头）以速率 $\theta=1$ 把每一条路径拉向 $0$，而幅度 $g=\sqrt2$ 的噪声使它继续运动；从三个起点出发的路径在 $1/\theta$ 的若干倍之内忘记它们，然后在极限律的两倍标准差带 $\pm2\sqrt{g^2/2\theta}=\pm2$ 内涨落（标为平稳）。右：它的密度。](../img/mdl-dyn-ou-mean-reversion.svg)
:label:`fig_mdl-dyn-ou-mean-reversion`

### 转移核（The Transition Kernel）

OU 过程是少数几个在每一时刻律都以闭式已知的随机微分方程之一，这就是扩散模型建立在它之上的原因。给定起点 $X_0 = x_0$ 时 $X_t$ 的律，读作起点的函数，叫做*转移核*（transition kernel）（与卷积的核无关）。对 OU 过程它是高斯。本节全部结果之中，这是本书其余部分用得最多的一个。

**命题（OU 转移核）。** *对 OU 过程 :eqref:`eq_mdl-sde-ou`，*

$$
X_t \mid X_0 = x_0 \;\sim\; \mathcal{N}\!\left(
x_0\, e^{-\theta t},\;
\frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right)
\right).
$$
:eqlabel:`eq_mdl-sde-ou-kernel`

**证明。** 积分因子 $e^{\theta t}$ 在 :numref:`subsec_mdl-ode-driven-linear` 求解了带输入的衰减方程（由常数变易公式），而当输入是噪声时它仍然有效。把 Itô 公式 :eqref:`eq_mdl-sde-ito-lemma` 用到 $\phi(x, t) = e^{\theta t} x$，对它 $\phi_t = \theta e^{\theta t} x$，$\phi_x = e^{\theta t}$，以及 $\phi_{xx} = 0$，因此没有校正：

$$
d\!\left(e^{\theta t} X_t\right)
= \left(\theta e^{\theta t} X_t - \theta e^{\theta t} X_t\right) dt
+ e^{\theta t} g\,dW_t
= g\, e^{\theta t}\,dW_t.
$$

漂移相消，从 $0$ 积到 $t$ 并乘以 $e^{-\theta t}$ 给出

$$
X_t = X_0\, e^{-\theta t} + g \int_0^t e^{-\theta (t - s)}\, dW_s .
$$
:eqlabel:`eq_mdl-sde-ou-solution`

剩下的积分有确定性被积函数，因此它是独立高斯增量的加权和的极限，并且是均值为零的高斯（我们承认高斯的均方极限是高斯）。Itô 等距 :eqref:`eq_mdl-sde-ito-isometry` 给出它的方差：

$$
\textrm{Var}(X_t \mid X_0)
= g^2 \int_0^t e^{-2\theta (t - s)}\, ds
= \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right).
\qquad \blacksquare
$$

解 :eqref:`eq_mdl-sde-ou-solution` 读作逐渐消退的记忆。起点以速率 $\theta$ 衰减，而来自时刻 $s$ 的一次噪声踢以权重 $e^{-\theta(t-s)}$ 存活：近期噪声算数，旧噪声被忘记。在循环里，来自 $k$ 步之前的踢以权重 $0.99^k \approx e^{-0.01k}$ 存活。后面每一节，以及正文的 :numref:`sec_diffusion-gaussian-paths`，用两个系数写核，均值因子与标准差，

$$
\alpha_t = e^{-\theta t}, \qquad
\sigma_t^2 = \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right),
\qquad\textrm{so that}\qquad
X_t \mid X_0 = x_0 \sim \mathcal{N}\!\left(\alpha_t x_0,\, \sigma_t^2\right).
$$
:eqlabel:`eq_mdl-sde-kernel-coefficients`

数据只通过均值 $\alpha_t x_0$ 进入，噪声只通过方差 $\sigma_t^2$ 进入。对从 $x_0 = 2$ 出发的运行例子（$\theta = 1$，$g = \sqrt{2}$，$\sigma_t^2 = 1 - e^{-2t}$），核在 $t = 0.5$ 是 $\mathcal{N}(1.213,\, 0.795^2)$，在 $t = 1$ 是 $\mathcal{N}(0.736,\, 0.930^2)$，在 $t = 4$ 是 $\mathcal{N}(0.037,\, 1.000^2)$。因为核对每一个时刻、每一个起点都是高斯，关于给定起点的含噪状态的一切都以闭式已知，包括它的对数密度的梯度 $-(x-\alpha_t x_0)/\sigma_t^2$。生成将原来依赖于这个梯度。

循环只是过程的离散化（discretization），因此它的云应当紧密跟随核，但不必精确跟随。我们把它作为普通循环跑在 $x_0 = 2$ 的 $10{,}000$ 个副本上，在五个时刻保存云，并在 $2\alpha_t$ 与 $\sigma_t$ 旁边打印它的均值与标准差，连同云落在 $2\alpha_t \pm 2\sigma_t$ 以内的比例。

```{.python .input #sdes-ou-cloud}
theta_ou, g_ou, h_ou = 1.0, np.sqrt(2.0), 0.01
X_ou = np.full(10000, 2.0)                    # 10,000 copies of x_0 = 2
snap_steps = {round(t / h_ou): t for t in (0.5, 1.0, 1.5, 2.0, 4.0)}
X_ou_snap = {}
for k in range(1, 401):
    xi = rng.standard_normal(X_ou.size)
    X_ou = (1 - theta_ou * h_ou) * X_ou + g_ou * np.sqrt(h_ou) * xi
    if k in snap_steps:
        X_ou_snap[snap_steps[k]] = X_ou.copy()
print(f'{"t":>4} {"mean":>6} {"2alpha_t":>8} {"std":>6} {"sigma_t":>7}'
      f' {"inside":>7}')
for t, X in X_ou_snap.items():
    alpha_t = np.exp(-theta_ou * t)
    sigma_t = np.sqrt(g_ou**2 / (2 * theta_ou) * (1 - alpha_t**2))
    inside = np.mean(np.abs(X - 2 * alpha_t) < 2 * sigma_t)
    print(f'{t:4.1f} {X.mean():6.3f} {2 * alpha_t:8.3f} {X.std():6.3f} '
          f'{sigma_t:7.3f} {inside:7.3f}')
```

均值与标准差在两三个标准误差以内与核一致（来自 $10{,}000$ 个样本，均值约 $0.01$，标准差约 $0.007$）。大约 $95\%$ 的云在每一个时刻都落在带内，正如任何高斯那样。开始时是单点 $2$ 的云迅速变宽，然后停止变宽。在这个样本量下，离散化看不见。

### 平稳分布（The Stationary Distribution）

前向过程必须忘记它的起点，而核 :eqref:`eq_mdl-sde-ou-kernel` 表明 OU 过程做到了。当 $t \to \infty$，均值 $x_0 e^{-\theta t}$ 衰减到零，方差接近 $g^2/(2\theta)$，因此

$$
X_t \mid X_0 = x_0 \;\longrightarrow\; \mathcal{N}\!\left(0, \, \frac{g^2}{2\theta}\right)
\quad \textrm{in distribution, for every } x_0 .
$$

这就是 :numref:`sec_mdl-why-randomness` 所要求的终点，对所有数据相同。极限不只是终点。从它出发的过程留在它里面，而具有这一性质的律叫做*平稳的*（stationary）。要看见它，设 $X_0 \sim \mathcal{N}(0, g^2/2\theta)$ 独立于 $W$。由 :eqref:`eq_mdl-sde-ou-solution`，$X_t$ 于是是 $X_0 e^{-\theta t}$ 与方差为 $\sigma_t^2$ 的独立高斯之和，因此是均值为零、方差为

$$
e^{-2\theta t}\,\frac{g^2}{2\theta}
+ \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right)
= \frac{g^2}{2\theta}.
$$

的高斯。起点的衰减去掉的方差，与噪声加上的一样多。忘记要多久？它的时间尺度是 $1/\theta$，即*弛豫时间*（relaxation time），而在它的若干倍之后 $e^{-\theta t}$ 可以忽略。对运行例子 $g^2/2\theta = 1$ 且 $1/\theta = 1$，因此平稳律是 $\mathcal{N}(0, 1)$，并且到 $t = 4$，均值已从 $2$ 落到 $0.037$。

循环有它自己的平稳律，并且略有不同。一步把方差 $v$ 映到 $(1 - \theta h)^2 v + g^2 h$。从 $v = 1$，运行例子的一步给出 $0.9801 + 0.02 = 1.0001$，略大于 $1$，而映射的不动点是

$$
v_\infty = \frac{g^2 h}{1 - (1 - \theta h)^2} = \frac{0.02}{0.0199} = 1.005
\qquad (h = 0.01).
$$

因此循环安定在比精确方差 $1$ 高半个百分点处。$10{,}000$ 个点的云显示不出半个百分点，但铅笔可以。这是离散化误差的第一个迹象，而 :numref:`sec_mdl-sde-strong-weak` 表明它与 $h$ 成正比地收缩。

### 方差保持正规化（The Variance-Preserving Normalization）

平稳方差 $g^2/2\theta$ 是自由参数，扩散模型通过选择

$$
g^2 = 2\theta
\qquad \Longrightarrow \qquad
X_t \mid X_0 = x_0 \;\longrightarrow\; \mathcal{N}(0, 1).
$$

把它固定为 $1$。运行例子做出这一选择。有了它，$\sigma_t^2 = 1 - \alpha_t^2$，因此一个系数描述核。

到目前为止起点是单个数 $x_0$。现在让它是从数据抽出的 $X_0$。在分布上，解 :eqref:`eq_mdl-sde-ou-solution` 于是读作 $X_t = \alpha_t X_0 + \sqrt{1 - \alpha_t^2}\,\epsilon$，其中标准高斯 $\epsilon$ 独立于 $X_0$。这个 $X_t$ 的律，即核在数据上的平均，叫做时刻 $t$ 的*边缘*（marginal）。大多数论文用另一个字母写它。它们跟随 :citet:`ho2020denoising` 的去噪扩散概率模型（denoising diffusion probabilistic model, DDPM），即 :numref:`sec_diffusion-gaussian-paths` 的离散时间扩散模型，它把 $\bar{\alpha}_t$ 写作我们的 $\alpha_t^2 = e^{-2\theta t}$。正文也这样做，我们也这样做：

$$
X_t \;=\; \sqrt{\bar{\alpha}_t}\; X_0 \;+\; \sqrt{1 - \bar{\alpha}_t}\;
\epsilon, \qquad \epsilon \sim \mathcal{N}(0, 1)
\textrm{ independent of } X_0 .
$$
:eqlabel:`eq_mdl-sde-vp-marginal`

边缘是数据与新鲜噪声的加权混合，权重的平方加起来为一。假定数据均值为零、方差为一。对两个独立项取方差给出

$$
\textrm{Var}(X_t)
= \bar{\alpha}_t \textrm{Var}(X_0) + (1 - \bar{\alpha}_t)
= \bar{\alpha}_t + (1 - \bar{\alpha}_t) = 1
\qquad \textrm{for all } t.
$$

这就是**方差保持**（variance-preserving, VP）的意思。对单位方差数据，边缘方差在每一个时刻都等于 $1$，而不只是在极限里。过程把方差从数据移到噪声，仍由数据携带的比例是 $\bar{\alpha}_t$，已经被噪声替换的是 $1 - \bar{\alpha}_t$，而不改变总量。这个名字只对单位方差数据准确。对方差为 $s^2$ 的数据，边缘方差从 $s^2$ 漂到 $1$（练习 :exref:`ex_mdl-sdes-variance-preservation-exactly`），因此数据的尺度要紧。缩放到 $[-1, 1]$ 的图像，如 :numref:`sec_diffusion-denoising`，方差低于一，而潜在扩散（latent diffusion）模型把它们的潜变量重新缩放到大约单位方差 :cite:`Rombach.Blattmann.Lorenz.ea.2022`。

方差被保持；分布的形状没有。取以概率 $\tfrac12$ 各为 $\pm 1$ 的数据，即掷硬币的结果。它们的四阶矩是 $1$，对照标准高斯的 $3$，并且沿过程它按 $\mathbb{E}[X_t^4] = 3 - 2\bar{\alpha}_t^2$ 爬升，对运行例子在 $t = 0.25$ 是 $2.264$，在 $t = 1$ 是 $2.963$（同一练习）。硬币变成钟形曲线，而它的方差从不移动。

扩散模型通常让速率随时间变化。基于得分的扩散的 **VP-SDE** :cite:`song2021score`，

$$
dX = -\tfrac12 \beta(t)\, X \, dt + \sqrt{\beta(t)}\; dW,
$$
:eqlabel:`eq_mdl-sde-vp-sde`

是速率随时间变化的 OU 过程，$\theta(t) = \beta(t)/2$，噪声幅度 $g(t)^2 = \beta(t)$；运行例子是常数调度 $\beta = 2$。它在每一瞬间保持 $g^2 = 2\theta$，因此方差沿整个调度保持在 $1$，并且它的边缘是 :eqref:`eq_mdl-sde-vp-marginal`，其中 $\bar{\alpha}_t = e^{-\int_0^t \beta(s)\,ds}$（练习 :exref:`ex_mdl-sdes-exact-vp-discretization` 证明它的转移是精确高斯）。这就是 :numref:`sec_diffusion-gaussian-paths` 的方差保持路径，扩散模型学会反演的前向过程。

## 模拟（Simulation）

### Euler–Maruyama 格式（The Euler–Maruyama Scheme）
:label:`sec_mdl-euler-maruyama`

大多数随机微分方程没有闭式解，因此我们需要模拟它们。我们的循环已经显示怎么做。要在网格 $t_n = n\,\Delta t$ 上模拟 :eqref:`eq_mdl-sde-general`，我们在每一步冻结系数，正如前向 Euler 对常微分方程所做的那样（:numref:`sec_mdl-euler-runge-kutta`），并加上一次高斯踢，其大小由增量形式 :eqref:`eq_mdl-sde-increment` 规定。**Euler–Maruyama** 更新 :cite:`Maruyama.1955` 是

$$
\hat{X}_{n+1} = \hat{X}_n + f(\hat{X}_n, t_n)\,\Delta t
+ g(\hat{X}_n, t_n)\,\sqrt{\Delta t}\;\xi_n,
\qquad \xi_n \sim \mathcal{N}(0, 1) \textrm{ i.i.d.},
$$
:eqlabel:`eq_mdl-sde-em`

其中 $\hat{X}_n$ 逼近 $X_{t_n}$，并且 $\hat X_0 = X_0$。踢按 $\sqrt{\Delta t}$ 缩放，因为任何其他指数都使噪声在极限里消失或爆炸（:numref:`sec_mdl-wiener-process`），并且取 $g = 0$ 时格式就是前向 Euler。

对 OU 过程，这一步读作

$$
\hat{X}_{n+1} = (1 - \theta\,\Delta t)\,\hat{X}_n + g\sqrt{\Delta t}\;\xi_n
= 0.99\,\hat{X}_n + 0.1414\,\xi_n ,
$$
:eqlabel:`eq_mdl-sde-em-ou`

其中第二种形式是 $\Delta t = h = 0.01$ 时的运行例子，即我们一直在跑的循环。

对这个过程我们本可以做得更好。取 $g^2 = 2\theta$，一个区间上的核 :eqref:`eq_mdl-sde-ou-kernel` 是 $\mathcal{N}(e^{-\theta\Delta t}x, 1 - e^{-2\theta\Delta t})$，而从它采样就是 DDPM 的前向步（:numref:`sec_diffusion-gaussian-paths`），$x_k = \sqrt{1 - \beta_k}\, x_{k-1} + \sqrt{\beta_k}\,\epsilon_k$，其中 $\beta_k = 1 - e^{-2\theta\Delta t}$。因此 DDPM 的步在每一个步长上都精确，而 Euler–Maruyama 是它的一阶逼近。在 $\theta = 1$ 与 $\Delta t = 0.01$，精确步乘以 $e^{-0.01} = 0.99005$，并加上方差为 $\beta_k = 1 - e^{-0.02} = 0.0198$ 的噪声，对照 $0.99$ 与 $0.02$。两个 beta 不应混淆。步的 $\beta_k$ 是一步用噪声替换的方差比例。对 :eqref:`eq_mdl-sde-vp-sde` 的速率 $\beta(t)$，它大约是 $\beta(t)\,\Delta t$，这里是 $0.0198$ 对照 $2 \cdot 0.01$。精确步需要线性方程（练习 :exref:`ex_mdl-sdes-exact-vp-discretization`）。一般漂移没有闭式转移律，而近似格式是我们所有的全部。

下面的辅助函数对一整批路径实现 :eqref:`eq_mdl-sde-em`。它把增量 $\Delta W$ 作为自变量，使得两次模拟可以由同一噪声驱动。我们立刻需要这一点：噪声打开之后，“误差”本身需要定义，并且有两种。

```{.python .input #sdes-euler-maruyama}
def euler_maruyama(f, g, x0, t, dW):
    """Simulate dX = f dt + g dW on the grid t for a batch of paths."""
    X = np.empty((len(x0), len(t)))
    X[:, 0] = x0
    for k in range(len(t) - 1):
        h = t[k + 1] - t[k]
        X[:, k + 1] = (X[:, k] + f(X[:, k], t[k]) * h
                       + g(X[:, k], t[k]) * dW[:, k])
    return X
```

### 强收敛与弱收敛（Strong and Weak Convergence）
:label:`sec_mdl-sde-strong-weak`

模拟路径是随机的，真路径也是。误差的两种定义在它们比较什么上不同：路径或律，即带实验所分开的两类陈述。

设 $N = T/\Delta t$ 是步数，使得 $\hat{X}_N$ 逼近 $X_T$。用同样的布朗增量驱动格式与精确解。**强误差**（strong error）$\mathbb{E}\,|\hat{X}_N - X_T|$ 测量路径跟踪：模拟轨迹是否跟随由那个噪声驱动的真轨迹？**弱误差**（weak error）$|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)|$，对光滑测试函数 $\varphi$，只测量时刻 $T$ 的律是否出来正确。生成模型需要弱精度，因为它只用终点时刻的样本。当路径跨分辨率耦合时，强精度要紧，如多层蒙特卡洛，它在便宜的粗路径上做出估计的大部分，并用少数昂贵的细路径校正它（练习 :exref:`ex_mdl-sdes-multilevel-monte-carlo`）。:numref:`fig_mdl-dyn-strong-weak` 把两种观念并排画出。

![运行例子上从 $X_0=2$、在 $[0,1]$ 上的 Euler–Maruyama 的强收敛对弱收敛。左：一条粗路径（$16$ 步，橙）对照由同样布朗增量驱动的细参考（$4096$ 步，蓝）；下面的条带放大它们在粗网格时刻的间隙，这就是强误差所测量的。右：$20{,}000$ 条路径在两种步长下的终点直方图几乎彼此吻合，也几乎与精确律（黑）吻合，尽管在 $16$ 步时方差大约大 $4\%$。](../img/mdl-dyn-strong-weak.svg)
:label:`fig_mdl-dyn-strong-weak`

若格式的强误差至多是 $C\,\Delta t^{p}$，则它有强阶 $p$，弱阶 $p$ 同样。Euler–Maruyama 的阶是经典的。

**定理（Euler–Maruyama 的阶；陈述而不证明）。** *设 $f$、$g$ 与 $\varphi$ 光滑，并满足 :citet:`Kloeden.Platen.1992` 所精确化的增长条件与 $X_0$ 的矩。*

1. *Euler–Maruyama 有强阶 $\tfrac12$：$\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t^{1/2}$。*
2. *若噪声是加性的，$g = g(t)$，强阶是 $1$：$\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t$。*
3. *弱阶是 $1$，对加性与乘性噪声同样：$|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)| \le C\,\Delta t$。*

单步误差的计数解释指数。它不是证明：它把各步的误差加起来，仿佛每一个都停在它被做出的地方，而证明还必须控制后来的动力学如何把早期误差向前携带。

Euler–Maruyama 在一步上冻结 $g$，但 $g$ 随路径移动。在步内的时刻 $s$，路径大约移动了 $g\,(W_s - W_{t_n})$，因此那里的噪声系数大约是 $g + g\,\partial_x g\,(W_s - W_{t_n})$。格式漏掉的最大项是第二部分对 $dW$ 的积分，对在 $t_n$ 重新开始的布朗运动 $W_s - W_{t_n}$，那就是 :eqref:`eq_mdl-sde-wdw`：

$$
g\,\partial_x g \int_{t_n}^{t_{n+1}} \left(W_s - W_{t_n}\right) dW_s
= \tfrac12\, g\,\partial_x g\left((\Delta W)^2 - \Delta t\right).
$$

Milstein 格式把这一项放回去 :cite:`Milstein.1975`。它的随机因子是一步一步看见的平方规则：$(\Delta W)^2 = \Delta t$ 在和里为真，而在每一步上偏离一个均值为零、大小为 $\Delta t$ 的量。$N = T/\Delta t$ 步贡献这类不相关的项，它们像随机游走那样加到 $\sqrt{N}\,\Delta t = \sqrt{T\,\Delta t}$。那是阶 $\tfrac12$。

对加性噪声，$\partial_x g = 0$ 去掉这一项。下一个被省略的随机项每步大小为 $\Delta t^{3/2}$，加到 $\sqrt{N}\,\Delta t^{3/2} = O(\Delta t)$，确定性余项也是，$N\,\Delta t^2 = O(\Delta t)$，阶是 $1$。对弱误差只有均值要紧。每一个被省略的随机项均值为零，一步的偏差是 $\Delta t^2$ 阶，$N$ 步给出 $O(\Delta t)$，无论噪声如何。

我们在同一噪声上测量两个强阶。几何布朗运动（$\mu = \nu = 1$，$X_0 = 1.5$）与它的精确解 :eqref:`eq_mdl-sde-gbm` 比较，而从 $X_0 = 2$ 出发的运行例子与 $4096$ 步网格上的参考比较，因为它的精确解 :eqref:`eq_mdl-sde-ou-solution` 里的噪声积分本身只能在网格上求值。粗增量是相邻细增量之和，因此每一个分辨率看见同一条布朗路径。

```{.python .input #sdes-em-strong-order}
T, n_ref, n_em = 1.0, 2**12, 2000
mu_g, nu_g = 1.0, 1.0                        # GBM: multiplicative noise
ou_f, ou_g = lambda x, s: -theta_ou * x, lambda x, s: g_ou
gbm_f, gbm_g = lambda x, s: mu_g * x, lambda x, s: nu_g * x
x0_ou, x0_gbm = np.full(n_em, 2.0), np.full(n_em, 1.5)
dW_f = np.sqrt(T / n_ref) * rng.standard_normal((n_em, n_ref))
t_f = np.linspace(0, T, n_ref + 1)
ou_ref = euler_maruyama(ou_f, ou_g, x0_ou, t_f, dW_f)[:, -1]
gbm_exact = 1.5 * np.exp((mu_g - nu_g**2 / 2) * T + nu_g * dW_f.sum(axis=1))
dts, errs_ou, errs_gbm = [], [], []
for n in [2**k for k in range(3, 9)]:        # 8 to 256 steps
    dW = dW_f.reshape(n_em, n, n_ref // n).sum(axis=2)
    t = np.linspace(0, T, n + 1)
    ou = euler_maruyama(ou_f, ou_g, x0_ou, t, dW)[:, -1]
    gbm = euler_maruyama(gbm_f, gbm_g, x0_gbm, t, dW)[:, -1]
    dts.append(T / n)
    errs_ou.append(np.abs(ou - ou_ref).mean())
    errs_gbm.append(np.abs(gbm - gbm_exact).mean())
print('strong-order slopes:  OU (additive) '
      f'{np.polyfit(np.log(dts), np.log(errs_ou), 1)[0]:.2f},'
      '  GBM (multiplicative) '
      f'{np.polyfit(np.log(dts), np.log(errs_gbm), 1)[0]:.2f}')
d2l.plot(dts, [errs_ou, errs_gbm, np.array(dts), 0.5 * np.sqrt(dts)],
         'step size', 'strong error', xscale='log', yscale='log',
         legend=['OU (additive)', 'GBM (multiplicative)',
                 'slope 1', 'slope 1/2'], figsize=(5, 3))
```

测得的斜率对加性噪声的 OU 过程接近 $1$，对乘性噪声的几何布朗运动接近 $\tfrac12$，即定理的两个强阶。两条曲线高度不同，因为过程尺度不同。可以比较的是它们如何下降：步长每减半，OU 误差减半，而几何布朗运动的误差大约除以 $\sqrt{2}$。

对弱阶不需要采样。把 Euler–Maruyama 用到 OU 过程是线性高斯递归：若 $\hat{X}_n$ 是高斯，则 $\hat{X}_{n+1}$ 也是。因此模拟边缘在每一步都是高斯，均值与方差为

$$
m_{n+1} = (1 - \theta\,\Delta t)\,m_n,
\qquad
v_{n+1} = (1 - \theta\,\Delta t)^2\, v_n + g^2\,\Delta t .
$$

均值每步乘以 $1 - \theta\Delta t$，而精确解乘以 $e^{-\theta\Delta t}$（在 $\Delta t = 0.1$ 时 $0.900$ 对照 $0.905$）。方差递归对几何级数求和，$v_n = g^2\Delta t\,(1 - a^{2n})/(1 - a^2)$，其中 $a = 1 - \theta\Delta t$ 且 $v_0 = 0$，其极限是先前找到的不动点 $v_\infty$。从 $X_0 = 2$ 在 $T = 1$ 对六个步数评估这些闭式，给出模拟律的误差，没有采样误差来模糊它们的斜率。

```{.python .input #sdes-em-weak-order}
mean_T, var_T = 2 * np.exp(-1), 1 - np.exp(-2)  # exact OU kernel at T = 1
print(f'{"n":>4} {"EM mean":>8} {"EM var":>7}'
      f'   exact {mean_T:.4f}, {var_T:.4f}')
dts, errs = [], []
for n in [10, 20, 40, 80, 160, 320]:
    h = 1 / n
    a_h = 1 - theta_ou * h                   # one-step mean multiplier
    m = 2 * a_h**n                           # EM mean after n steps
    v = g_ou**2 * h * (1 - a_h**(2 * n)) / (1 - a_h**2)   # geometric series
    print(f'{n:4d} {m:8.4f} {v:7.4f}')
    dts.append(h)
    errs.append([abs(m - mean_T), abs(v - var_T)])
s_m, s_v = np.polyfit(np.log(dts), np.log(np.array(errs)), 1)[0]
print(f'weak-order slopes:  mean {s_m:.2f},  variance {s_v:.2f}')
```

在 $10$ 步，模拟律的均值是 $0.697$、方差是 $0.925$，对照精确的 $0.736$ 与 $0.865$（先前的核 $\mathcal{N}(0.736,\, 0.930^2)$），而在 $320$ 步它有 $0.735$ 与 $0.866$。两个拟合斜率都是 $1.01$：步长减半，模拟律的误差减半，这是弱阶 $1$。

对几何布朗运动的同样计算也给出弱阶 $1$，因此乘性噪声在路径上损失半阶，在律上什么也不损失。看起来更准确的格式甚至可以收敛到错误的方程。Heun 方法——在一步上平均噪声系数——收敛到 Stratonovich 解而不是 Itô 解（练习 :exref:`ex_mdl-sdes-ito-versus-stratonovich`）。

模拟产生前向过程的样本，而核从单个起点给出它的律。生成要求更多。数据不是单个点：含噪数据的边缘 $p_t$ 是核在所有起点上的平均，而对真实数据——我们只通过样本知道它们——它没有闭式。然而把过程倒着跑将需要 $\log p_t$ 的梯度，即我们能为一个起点写下的量，而到目前为止我们甚至没有 $p_t$ 所服从的方程。

## 小结（Summary）

前向过程必须忘记它的起点，这是任何确定性流做不到的，因此它由噪声驱动。在小步极限中存活的噪声大小为 $\sqrt{\Delta t}$，并且它的增量平方加起来等于经过的时间，$(dW)^2 = dt$。因此对 $dW$ 的积分依赖于被积函数在何处求值，而 Itô 的左端点给它零均值与等距 $\mathbb{E}[(\int H\,dW)^2] = \int \mathbb{E}[H^2]\,ds$。出于同样的原因，链式法则获得校正 $\tfrac12 g^2 \phi_{xx}\,dt$。有了这些工具，Ornstein–Uhlenbeck 过程 $dX = -\theta X\,dt + g\,dW$ 被求解：给定它的起点 $x_0$，它在每一时刻都是高斯，均值为 $x_0 e^{-\theta t}$、方差为 $\tfrac{g^2}{2\theta}(1 - e^{-2\theta t})$，并且取 $g^2 = 2\theta$ 时它是扩散模型的方差保持前向过程。没有闭式的方程由 Euler–Maruyama 模拟，即 Euler 步加上一次 $\sqrt{\Delta t}$ 踢，它对加性噪声以阶 $1$、对乘性噪声以阶 $\tfrac12$ 跟随路径，并对二者都以阶 $1$ 再现律。

## 练习

1. **无穷全变差。** 路径 $x$ 沿划分 $0 = t_0 < t_1 < \cdots < t_n = t$ 的全变差是 $V_n = \sum_i |x(t_{i+1}) - x(t_i)|$。路径积分 $\int H\,dx$，定义为和 $\sum_i H(s_i)\,\Delta x_i$ 的极限，其中求值点 $s_i \in [t_i, t_{i+1}]$ 任意，当 $V_n$ 在网格收缩时保持有界，对每一个连续的 $H$ 都存在。
    1. 设 $x = W$，并用 $\Delta t_i = t/n$ 的均匀划分。用 $\xi \sim \mathcal{N}(0, 1)$ 时 $\mathbb{E}|\xi| = \sqrt{2/\pi}$，计算 $\mathbb{E}[V_n]$ 与 $\textrm{Var}(V_n)$，并得出结论：当 $n \to \infty$，$V_n \to \infty$ 依概率。
    1. 设 $x$ 连续，并且对每一个划分 $V_n \le V$。证明当网格收缩时 $\max_i |\Delta x_i| \to 0$，并推出 $\sum_i (\Delta x_i)^2 \le \max_i |\Delta x_i| \cdot V \to 0$：这样的路径二次变差为零。为什么 :eqref:`eq_mdl-sde-qv` 于是给出布朗路径全变差无界的第二个证明？
    1. 设 $x$ 连续且全变差有界。证明左端点和 $\sum_i x(t_i)\,\Delta x_i$ 与右端点和 $\sum_i x(t_{i+1})\,\Delta x_i$ 都收敛到 $\tfrac12\left(x(t)^2 - x(0)^2\right)$。与 :numref:`sec_mdl-ito-integral` 中 $x = W$ 的两个极限比较。你的论证的哪一步对布朗路径失败？
   :exlabel:`ex_mdl-sdes-infinite-total-variation`

1. [code] **布朗缩放与逃逸时间。**
    1. 对 $c > 0$ 设 $\tilde{W}_t = W_{ct}/\sqrt{c}$。核对 :numref:`sec_mdl-wiener-process` 的性质 1–4，并得出结论 $\tilde{W}$ 是布朗运动。这使得 $\pm\sqrt{\Delta t}$ 游走的哪一条性质精确？
    1. 设 $\tau_a$ 是 $|W_t|$ 首次到达水平 $a > 0$ 的时刻。用 (a) 证明 $\tau_a$ 与 $a^2 \tau_1$ 有相同分布，因此 $\mathbb{E}[\tau_a] = a^2\, \mathbb{E}[\tau_1]$。
    1. 承认 $\mathbb{E}[\tau_1] = 1$（它来自 $\mathbb{E}[W_{\tau}^2] = \mathbb{E}[\tau]$，这是 :eqref:`eq_mdl-sde-wdw` 与 Itô 积分直到停时的零均值的推论），用方差 $\Delta t = 10^{-3}$ 的高斯步模拟 $4{,}000$ 条游走，并对 $a = 0.5, 1, 2$ 估计 $\mathbb{E}[\tau_a]$，带蒙特卡洛标准误差。估计往往略高于 $a^2$，对小的 $a$ 最清楚。从离散游走穿过水平的方式解释偏差的符号，并说明它如何随 $a$ 与 $\Delta t$ 缩放。
    1. 正文的实验里，略多于一半的路径在全部 $500$ 个网格时刻都留在 $\pm 2\sqrt{t}$ 以内。用 (a) 证明这一比例只依赖于网格时刻的个数 $n$，而不依赖于区间长度。对 $n = 50$、$500$ 与 $5000$ 测量它。$n$ 每增长十倍，它下降多少倍，这对极限 $n \to \infty$ 说明什么？
   :exlabel:`ex_mdl-sdes-brownian-scaling-exit-times`

1. **几何布朗运动与 $-\nu^2/2$ 校正。** 考虑 $dX = \mu X\,dt + \nu X\,dW$，其中 $X_0 > 0$，以及由 :eqref:`eq_mdl-sde-gbm` 给出的它的解。
    1. 用 $Z \sim \mathcal{N}(0, v)$ 时 $\mathbb{E}\big[e^{\lambda Z}\big] = e^{\lambda^2 v/2}$，证明 $\mathbb{E}[X_t] = X_0 e^{\mu t}$ 与 $\mathbb{E}[X_t^2] = X_0^2 e^{(2\mu + \nu^2) t}$。找出 $X_t$ 的中位数。
    1. 取 $\mu = 0.1$ 与 $\nu = 0.6$。当 $t \to \infty$，均值、中位数与一条典型路径发生什么？这些陈述如何能同时成立？
    1. 对固定的 $\mu > 0$，哪些 $\nu$ 使中位数停止增长？对 (b) 的参数，在用 `euler_maruyama` 以 $\Delta t = 10^{-2}$ 模拟到 $t = 20$ 的 $100$ 条路径上核对条件：有多大比例的路径结束在 $X_0$ 以下，精确解 :eqref:`eq_mdl-sde-gbm` 预测多大比例？

   *改编自 Simo Särkkä 与 Arno Solin，[Applied Stochastic Differential Equations](https://users.aalto.fi/~asolin/sde-book/sde-book.pdf)，练习 4.3。*
   :exlabel:`ex_mdl-sdes-geometric-brownian-motion-correction`

1. [code] **强阶与 Milstein 校正。** 正如 :numref:`sec_mdl-sde-strong-weak` 所解释，Euler–Maruyama 省略 Milstein 项 $\tfrac12 g\,\partial_x g\left((\Delta W)^2 - \Delta t\right)$，并且除非该项消失，它的强阶是 $\tfrac12$。
    1. 由 :eqref:`eq_mdl-sde-gbm`，$Y = \log X$ 满足一个带加性噪声的随机微分方程。用增量 `dW_f` 与强阶实验的步长，把 `euler_maruyama` 用到那个随机微分方程，对终点取指数，并对照 `gbm_exact` 测量强误差。解释结果。
    1. 用 Itô 公式证明，对 $g > 0$ 的 $dX = f(X)\,dt + g(X)\,dW$，变量 $Y = \psi(X)$（其中 $\psi' = 1/g$）有单位加性噪声，并找出它的漂移。
    1. Milstein 格式 :cite:`Milstein.1975` 把那一项加到 Euler–Maruyama 步上，

       $$\hat X_{n+1} = \hat X_n + f\,\Delta t + g\,\Delta W_n + \tfrac12\, g\,\partial_x g\left((\Delta W_n)^2 - \Delta t\right),$$

       其中 $f$、$g$ 与 $\partial_x g$ 在 $(\hat X_n, t_n)$ 求值。对强阶实验的几何布朗运动实现它，并在同样的增量与步长上测量它的强阶斜率。在 $\Delta t = 2^{-8}$，它把强误差缩小多少倍？
   :exlabel:`ex_mdl-sdes-milstein-correction`

1. **精确的方差保持。** 设 $X_t$ 跟随 :eqref:`eq_mdl-sde-vp-marginal`，数据 $X_0$ 均值为零。
    1. 假定单位方差数据，并证明 $\mathbb{E}[X_t^4] = 3 + \bar{\alpha}_t^2\left(\mathbb{E}[X_0^4] - 3\right)$。特化到 Rademacher 数据 $X_0 = \pm 1$，得到正文的预测 $3 - 2\bar{\alpha}_t^2$。
    1. 超额峰度 $\mathbb{E}[X^4]/\textrm{Var}(X)^2 - 3$ 对每一个高斯都是零。对 $X_t$，它以 $t$ 的什么速率衰减？把这一速率与条件均值 $\mathbb{E}[X_t \mid X_0]$ 忘记数据的速率比较。
    1. 改为假定数据方差为 $s^2$。找出 $\textrm{Var}(X_t)$。对 $s = 2$ 与 $\theta = 1$，过程必须跑多久，$\textrm{Var}(X_T)$ 才在参考 $\mathcal{N}(0, 1)$ 的方差的 $1\%$ 以内？
   :exlabel:`ex_mdl-sdes-variance-preservation-exactly`

1. [code] **Itô 对 Stratonovich。** ● $\int_0^t W\,dW$ 的左端点和与右端点和在每一个划分上加起来是 $W_t^2$（:numref:`sec_mdl-ito-integral`），因此它们的平均等于 $\tfrac12 W_t^2$。这类和定义 Stratonovich 积分 :cite:`Stratonovich.1966`，它服从普通链式法则。
    1. 若噪声项被当作第二个斜率处理，:numref:`sec_mdl-euler-runge-kutta` 的 Heun 方法可以搬到随机微分方程。预测子是 Euler–Maruyama 步 $\tilde{X} = \hat X_n + f(\hat X_n)\,\Delta t + g(\hat X_n)\,\Delta W_n$，校正子平均两个系数：

       $$\hat X_{n+1} = \hat X_n + \tfrac12\left[f(\hat X_n) + f(\tilde{X})\right]\Delta t + \tfrac12\left[g(\hat X_n) + g(\tilde{X})\right]\Delta W_n.$$

       对强阶实验的几何布朗运动，在它的增量 `dW_f` 与步长上实现它。把它的终点与精确 Itô 解 :eqref:`eq_mdl-sde-gbm` 以及 $X_0 \exp(\mu T + \nu W_T)$ 比较。格式收敛到二者中的哪一个？
    1. 把校正子的噪声项展开到 $\tilde{X} - \hat X_n$ 的一阶，并用 $(\Delta W_n)^2 \approx \Delta t$ 证明格式表现得像带修正漂移的 Itô 随机微分方程的 Euler–Maruyama。找出那个漂移，并核对它解释 (a) 中的极限。
    1. 为什么两种约定对形如 :eqref:`eq_mdl-sde-template` 的每一个随机微分方程给出相同的解？
   :exlabel:`ex_mdl-sdes-ito-versus-stratonovich`

1. **线性随机微分方程的精确转移。** ● 考虑线性随机微分方程 $dX = -\theta(t) X\,dt + g(t)\,dW$，其中 $\theta$ 与 $g$ 连续，并设 $\Theta(t) = \int_0^t \theta(u)\,du$。
    1. 把 Itô 公式用到 $\phi(x, t) = e^{\Theta(t)} x$，并证明：给定 $X_s$，稍后时刻 $t$ 的状态 $X_t$ 是高斯，均值为 $e^{-(\Theta(t) - \Theta(s))} X_s$，方差为 $\int_s^t e^{-2(\Theta(t) - \Theta(u))}\, g(u)^2\, du$。
    1. 把 (a) 特化到 VP-SDE :eqref:`eq_mdl-sde-vp-sde`，并证明任意长度的转移把单位方差状态映到单位方差状态。反过来，对 (a) 的线性随机微分方程假定每当 $\textrm{Var}(X_0) = 1$ 就有 $\textrm{Var}(X_t) = 1$ 对每一个 $t \ge 0$，并证明在每一个 $t$ 有 $g(t)^2 = 2\,\theta(t)$。
    1. 考虑半线性随机微分方程 $dX = \left(-\theta X + q(X)\right)dt + g\,dW$，其中常数 $\theta, g > 0$，$q$ 光滑。指数 Euler–Maruyama 步在长度为 $\Delta t$ 的一步上把 $q$ 保持在值 $q(\hat X_n)$，并用 (a) 的方法精确求解剩下的线性随机微分方程。写出这一步。证明它与 Euler–Maruyama 步 :eqref:`eq_mdl-sde-em` 在 $\Delta t$ 的一阶上一致，并且当 $q$ 为常数时它是精确的。对 $q \equiv 0$，Euler–Maruyama 只在 $\Delta t < 2/\theta$ 时阻尼均值（:numref:`sec_mdl-stiffness-implicit`）。什么限制指数步的步长？
    1. 精确步在每一个步长上都有零弱误差。VP-SDE 的漂移与扩散的哪一条性质使它们可用？扩散模型的生成采样器（sampler）在时间上向后模拟一个随机微分方程，其漂移是 $-\tfrac12\beta(t)\,x - \beta(t)\,\nabla \log p_t(x)$：VP 漂移加上 $\nabla \log p_t$ 的倍数，即前向边缘的*得分*（score），对非高斯数据它是 $x$ 的非线性函数。为什么它的步不能做成精确的？扩散采样器的指数积分器 :cite:`Zhang.Chen.2023` 把 (c) 的想法用到这个采样器的确定性对应物，一个常微分方程，其漂移有同样的两部分，得分项减半（:numref:`sec_mdl-fokker-planck-probability-flow`）。这样的漂移的哪一部分被这一步精确处理，哪一部分被它逼近？
   :exlabel:`ex_mdl-sdes-exact-vp-discretization`

1. [extended] **多层蒙特卡洛。** ●● 通过对 Euler–Maruyama 路径取平均来估计 $\mathbb{E}[\varphi(X_T)]$ 有两个误差来源，格式的弱偏差与采样噪声。多层蒙特卡洛 :cite:`Giles.2008` 通过跨步长耦合路径来降低代价，这是 :numref:`sec_mdl-sde-strong-weak` 所点名的强精度用途之一。全程，均方强误差 $\mathbb{E}\big[(\hat X_N - X_T)^2\big]^{1/2}$ 与该节的强误差有相同的阶。
    1. 普通蒙特卡洛在 $M$ 条独立路径上平均 $\varphi(\hat X_N)$，代价是 $MT/\Delta t$ 步。假定弱偏差 $c_1\,\Delta t$ 与 $\varphi(\hat X_N)$ 的方差 $v$。证明在 $M$ 与 $\Delta t$ 的最佳选择下，均方误差低于 $\varepsilon^2$ 的代价是 $\varepsilon^{-3}$ 阶的步。
    1. 设 $P_l$ 是步长 $h_l = T\,2^{-l}$ 的 Euler–Maruyama 终点的 $\varphi$，并写 $\mathbb{E}[P_L] = \mathbb{E}[P_0] + \sum_{l=1}^{L}\mathbb{E}[P_l - P_{l-1}]$。每一项由 $M_l$ 个独立对估计，其中粗路径使用相邻细增量对之和，如强阶实验。对 Lipschitz 的 $\varphi$，用均方强误差给 $V_l = \textrm{Var}(P_l - P_{l-1})$ 定界。取 $\varphi(x) = x$，并预测对该实验的 OU 过程与几何布朗运动（用其参数），$V_l$ 如何随 $h_l$ 缩放。用 `euler_maruyama` 对 $l = 1, \ldots, 8$ 测量 $V_l$，并在更细的水平上拟合斜率。
    1. 用拉格朗日乘子（Lagrange multiplier）在 $\sum_l V_l / M_l \le \varepsilon^2 / 2$ 的约束下最小化总代价 $\sum_l M_l / h_l$。选择最细水平 $L$，使偏差保持在 $\varepsilon / \sqrt{2}$ 以下。假定 $V_l \propto h_l^{r}$，证明对 $r = 2$ 代价是 $\varepsilon^{-2}$ 阶，对 $r = 1$ 是 $\varepsilon^{-2} (\log \varepsilon)^2$ 阶。
    1. 对强阶实验的几何布朗运动的 $\mathbb{E}[X_T] = X_0 e^{\mu T}$，用 (c) 的 $M_l$ 与你测得的 $V_l$，实现两种估计器。对 $\varepsilon \in \{0.2, 0.1, 0.05, 0.02\}$，记录每一种估计器所用的总步数，并在几次重复上核对它的误差。画出 $\varepsilon^2$ 乘以代价对 $\varepsilon$。用练习 :exref:`ex_mdl-sdes-milstein-correction`c 的 Milstein 格式代替 Euler–Maruyama 重复。`euler_maruyama` 完整存储每一条路径，因此分批模拟大的 $M_l$。
    1. 对不连续的 $\varphi(x) = \mathbf{1}(x > X_0)$ 重复 (b) 的测量。为什么 $V_l$ 衰减更慢，更慢的衰减对代价做什么？
   :exlabel:`ex_mdl-sdes-multilevel-monte-carlo`

[Discussions](https://d2l.discourse.group/t/36838)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §38.4]{.kicker}

随机微分方程、布朗运动与 Itô 公式（Stochastic Differential Equations, Brownian Motion, and Itô's Lemma）<br>**Wiener 过程 · 二次变差 (dW)² = dt · Itô 积分与等距 · Itô 公式 · Ornstein–Uhlenbeck**
:::
:::

::: {.slide title="把任何起点变成 N(0, 1) 的循环（A Recurrence That Turns Any Start Into N(0, 1)）"}
[动机]{.kicker}

从 $x_0 = 2$ 出发 $10{,}000$ 个副本，并迭代 $x_{k+1} = 0.99\,x_k + \sqrt{0.02}\,\xi_k$，其中 $\xi_k \sim \mathcal{N}(0, 1)$（$h = 0.01$，$t = kh$）。到 $400$ 步，$x_0 = 2$ 的每一丝痕迹都已消失进 $\mathcal{N}(0, 1)$：

@!sdes-ou-cloud

::: {.d2l-note .warn}
**为什么是 $\sqrt{h}$ 而不是 $h$？** 在步长 $h = 0.01$ 上，确定性衰减 $0.99 = 1 - h$ 把 $x$ 改变 $O(h)$，但噪声踢 $\sqrt{2h} = \sqrt{0.02} \approx 0.141$ 大小为 $O(\sqrt{h})$。它的**平方**是 $O(h)$，破坏普通链式法则。
:::
:::

::: {.slide title="确定性流为什么不能忘记起点（Why Deterministic Flows Cannot Forget Their Start）"}
[前向加噪过程]{.kicker}

生成扩散模型需要一个前向过程，把**每一个**数据分布 $p_0 = p_{\text{data}}$ 映到同一个可处理先验 $p_T \approx \mathcal{N}(\mathbf{0}, \mathbf{I})$。没有任何可逆常微分方程流 $\Phi_T$ 能做到这一点（若 $\Phi_T$ 把两个律 $p \ne q$ 映到同一个律，应用 $\Phi_T^{-1}$ 会迫使 $p = q$）：

![](../img/mdl-dyn-sde-paths.svg)

- **只有漂移（$\dot{x} = -x$）：** 把 $x_0 = \pm 2$ 塌缩到点质量 $0$（$t=3$ 时 $\pm 0.0996$），不是高斯。
- **只有噪声（$dX = \sqrt{2}\,dW$）：** 把每一个起点扩散为 $\mathcal{N}(x_0, 2t)$（**方差爆炸**）；一旦 $\sqrt{2t} \gg |x_0|$ 可用，但没有平稳极限。
- **漂移加噪声（$dX = -X\,dt + \sqrt{2}\,dW$）：** 均值衰减与噪声注入在平稳律 $\mathcal{N}(0, 1)$ 处平衡（到 $t = 3$ 为 $\mathcal{N}(\pm 0.0996, 0.9975)$）。
:::

::: {.slide title="从随机游走到 √Δt 缩放律（From Random Walks to the √Δt Scaling Law）"}
[构造布朗运动]{.kicker}

::: {.cols .vc}
::: {.col}
在 $k = t/\Delta t$ 个大小为 $\pm c(\Delta t)^a$ 的独立步上，时刻 $t$ 的总方差按如下缩放：

$$\operatorname{Var}\!\left(W_t^{(\Delta t)}\right) = \frac{t}{\Delta t} \cdot c^2 (\Delta t)^{2a} = c^2 t\,(\Delta t)^{2a - 1}$$

- **唯一临界指数（$a = 1/2$）：** 若 $a > 1/2$，方差在 $\Delta t \to 0$ 时消失；若 $a < 1/2$，它爆炸到 $\infty$。只有 $\pm\sqrt{\Delta t}$ 步在极限 $W_t \sim \mathcal{N}(0, t)$ 中存活。
:::

::: {.col .fig}
@fig:ch38-dyn-sqrt-dt-scaling-window
:::
:::
:::

::: {.slide title="Wiener 过程：公理、协方差与粗糙（The Wiener Process: Axioms, Covariance, and Roughness）"}
[布朗运动]{.kicker}

连续时间极限 $W_t$（**布朗运动**或 **Wiener 过程**）由四条公理刻画：(1) $W_0 = 0$；(2) 对 $s < t$ 的**独立增量** $W_t - W_s$；(3) **高斯增量** $W_t - W_s \sim \mathcal{N}(0, t - s)$；以及 (4) **连续样本路径**。

::: {.cols .vc}
::: {.col}
- **精确增量配方：** 在任何区间 $\Delta t$ 上，
  $$\Delta W = W_{t + \Delta t} - W_t = \sqrt{\Delta t}\,\xi, \quad \xi \sim \mathcal{N}(0, 1)$$
- **两时刻协方差：** 对 $s \le t$，写 $W_t = W_s + (W_t - W_s)$ 给出 $\operatorname{Cov}(W_s, W_t) = \mathbb{E}[W_s^2] = \min(s, t)$。
- **处处不可微路径：** 差商在 $\Delta t \to 0$ 时爆炸：
  $$\left|\frac{\Delta W}{\Delta t}\right| = \frac{|\xi|}{\sqrt{\Delta t}} \;\xrightarrow{\Delta t \to 0}\; \infty$$
:::

::: {.col .fig}
![](../img/mdl-dyn-brownian-paths.svg)
:::
:::
:::

::: {.slide title="逐点边缘对路径包络（Pointwise Marginals vs. Pathwise Envelopes）"}
[模拟布朗路径]{.kicker}

在任何一个固定时刻 $t$，$W_t \sim \mathcal{N}(0, t)$ 以概率 $95.4\%$ 落在 $\pm 2\sqrt{t}$ 的两倍标准差包络以内。$20{,}000$ 条模拟路径有多大比例在 $[0, 1]$ 上*所有*网格时刻都留在 $\pm 2\sqrt{t}$ 以内？

@!sdes-brownian-paths

::: {.d2l-note}
**逐点对路径律：** 每一个额外的检查时刻都给锯齿路径又一次穿过边界的机会（$70\%$ 在 50 个时刻都在里面，$54\%$ 在 500 个时刻，连续时间里 $0\%$，因为布朗路径在 $t = 0$ 附近无限多次穿过 $\pm 2\sqrt{t}$）。
:::
:::

::: {.slide title="布朗运动的二次变差：(dW)² = dt（Quadratic Variation of Brownian Motion: (dW)² = dt）"}
[Itô 微积分的基础]{.kicker}

把 $[0, t]$ 划分为 $0 = t_0 < t_1 < \cdots < t_n = t$，网格 $h_{\max} = \max_i \Delta t_i$。对光滑路径 $|x'(t)| \le M$，增量平方之和消失（$\sum_i (\Delta x_i)^2 \le M^2 h_{\max} t \to 0$）。对布朗运动，随机和收敛到确定性时间 $t$：

::: {.cols .vc}
::: {.col}
- **均值等于经过的时间：** 由于 $\Delta W_i \sim \mathcal{N}(0, \Delta t_i)$，
  $$\mathbb{E}[Q_n] = \sum_{i=0}^{n-1} \mathbb{E}\!\left[(\Delta W_i)^2\right] = \sum_{i=0}^{n-1} \Delta t_i = t$$
- **方差以 $O(h_{\max})$ 消失：** 用 $\mathbb{E}[\xi^4] = 3$，$\operatorname{Var}((\Delta W_i)^2) = 2\Delta t_i^2$，因此由独立性：
  $$\mathbb{E}\!\left[(Q_n - t)^2\right] = \operatorname{Var}(Q_n) = 2\sum_{i=0}^{n-1} \Delta t_i^2 \le 2h_{\max}t \to 0$$
:::

::: {.col .fig}
![](../img/mdl-dyn-qv-convergence.svg)
:::
:::
:::

::: {.slide title="在单条路径上测量二次变差（Measuring Quadratic Variation on a Single Path）"}
[数值核对]{.kicker}

在 $[0, 1]$ 上跨 $n = 16$ 直到 $2^{18}$ 个区间的子网格观看单条布朗实现，确认 $\sum_{i=0}^{n-1} (\Delta W_i)^2 \to 1$，标准差 $\sqrt{2/n}$，而 $\sum (\Delta \sin 2\pi t_i)^2 \approx 2\pi^2 / n \to 0$：

@!sdes-quadratic-variation

::: {.d2l-note .rule}
**Itô 乘法表：** 在随机微分里，布朗增量的平方在一阶存活，而更高次乘积消失：
$$(dW)^2 = dt, \qquad dW\,dt = 0, \qquad (dt)^2 = 0$$
:::
:::

::: {.slide title="Riemann 和为什么在随机积分上不一致（Why Riemann Sums Disagree on Stochastic Integrals）"}
[求值点困境]{.kicker}

对光滑曲线，左端点与右端点 Riemann 和收敛到同一个积分。对 $\int_0^t W_s\,dW_s$，它们的差是二次变差：

$$\sum_{i=0}^{n-1} W_{t_{i+1}}\,\Delta W_i - \sum_{i=0}^{n-1} W_{t_i}\,\Delta W_i = \sum_{i=0}^{n-1} (\Delta W_i)^2 \;\xrightarrow{L^2}\; t$$

@!sdes-left-right-sums

- **两个不同的极限：** 因为左端与右端逼近之和是望远镜式的（$\sum_i (W_{t_{i+1}} + W_{t_i})\Delta W_i = \sum_i (W_{t_{i+1}}^2 - W_{t_i}^2) = W_t^2$），左端点和收敛到 $\frac{1}{2}(W_t^2 - t)$，而右端点和收敛到 $\frac{1}{2}(W_t^2 + t)$。
:::

::: {.slide title="Itô 积分与 Itô 等距（The Itô Integral and the Itô Isometry）"}
[随机积分]{.kicker}

::: {.cols .vc}
::: {.col}
**Itô 积分**在**左端点** $t_i$ 评估 $H_s$，因此 $H_i$ 独立于未来的踢 $\Delta W_i = W_{t_{i+1}} - W_{t_i}$：

$$\mathbb{E}\!\left[\int_0^t H_s\,dW_s\right] = 0, \qquad \mathbb{E}\!\left[\left(\int_0^t H_s\,dW_s\right)^{\!2}\right] = \int_0^t \mathbb{E}\!\left[H_s^2\right]ds$$

- **鞅与 Itô 等距：** 左端点求值保证零均值，并在对和取平方时消去所有 $i < j$ 的交叉项。
:::

::: {.col .fig}
@fig:ch38-dyn-ito-isometry-martingale
:::
:::
:::

::: {.slide title="Itô 随机微分方程：漂移与噪声（Itô Stochastic Differential Equations: Drift & Noise）"}
[随机微分方程的解剖]{.kicker}

**Itô 随机微分方程（SDE）**把确定性速度箭头与随机布朗踢结合起来：

$$dX = f(X, t)\,dt + g(X, t)\,dW \quad \Longleftrightarrow \quad X_t = X_0 + \int_0^t f(X_s, s)\,ds + \int_0^t g(X_s, s)\,dW_s$$

- **漂移 $f(X, t)$：** 短区间上的条件均值速度，$\mathbb{E}[dX \mid X_t] = f(X_t, t)\,dt$。
- **扩散 $g(X, t)$：** 设定局部方差注入速率的噪声幅度，$\operatorname{Var}(dX \mid X_t) = g(X_t, t)^2\,dt$。
- **加性对乘性噪声：**
  - **加性噪声（$g = g(t)$）：** 噪声幅度只依赖于时间（用于所有标准扩散模型）。
  - **乘性噪声（$g = g(X, t)$）：** 噪声幅度随状态缩放（例如几何布朗运动 $g(X) = \nu X$）。
:::

::: {.slide title="普通链式法则为什么失败：Jensen 间隙（Why the Ordinary Chain Rule Fails: Jensen's Gap）"}
[Itô 公式的几何直观]{.kicker}

普通链式法则预测 $d(W_t^2) = 2W_t\,dW_t$，积分得到 $\int_0^t 2W_s\,dW_s = W_t^2 - t$，缺少 $+t$ 项。掷硬币游走的一步显示为什么任何弯曲函数 $\phi(x)$ 都从对称噪声经历确定性漂移：

::: {.cols .vc}
::: {.col}
- **凸曲线上的对称踢：** 从 $x$，一步 $\pm\sqrt{\Delta t}$ 以概率 $\frac{1}{2}$ 各落在 $x + \sqrt{\Delta t}$ 或 $x - \sqrt{\Delta t}$。
- **二阶 Jensen 间隙：** 对 $\phi(x) = x^2$（$\phi''(x) = 2$），一步之后的平均值是：
  $$\frac{1}{2}\left[(x + \sqrt{\Delta t})^2 + (x - \sqrt{\Delta t})^2\right] = x^2 + \Delta t = \phi(x) + \frac{1}{2}\phi''(x)\,\Delta t$$
- **不消失的速率：** 因为 $(\Delta W)^2 \approx \Delta t$，单位时间的曲率获益 $+\frac{1}{2}\phi''(x)$ 在 $\Delta t \to 0$ 极限中存活。
:::

::: {.col .fig}
![](../img/mdl-dyn-ito-jensen.svg)
:::
:::
:::

::: {.slide title="定理：Itô 公式（随机链式法则）（Theorem: Itô's Lemma (The Stochastic Chain Rule)）"}
[核心定理]{.kicker}

::: {.cols .vc}
::: {.col}
把 $\phi(X_t, t)$ 展开到 $dX = f\,dt + g\,dW$ 的二阶，并应用 $(dX)^2 = g^2(dW)^2 = g^2\,dt$，得到 **Itô 公式**：

$$d\phi(X_t, t) = \left(\phi_t + f\,\phi_x + \frac{1}{2}g^2\,\phi_{xx}\right)dt + g\,\phi_x\,dW_t$$

- **多元各向同性形式（$\mathbb{R}^d$）：** $d\phi = (\partial_t\phi + \nabla\phi\cdot\mathbf{f} + \tfrac12 g(t)^2\Delta\phi)\,dt + g(t)\nabla\phi\cdot d\mathbf{W}_t$，其中 $\tfrac12 g^2\Delta\phi$ 是 Itô 曲率校正。
:::

::: {.col .fig}
@fig:ch38-dyn-ito-lemma-expansion
:::
:::
:::

::: {.slide title="观看 Itô 校正沿一条路径累积（Watching the Itô Correction Accumulate Along One Path）"}
[Itô 公式的数值核对]{.kicker}

在 $X_t = W_t$（$f = 0, g = 1$）且 $\phi(x) = x^2$ 上，Itô 公式给出 $d(W_t^2) = 2W_t\,dW_t + dt$，因此 $W_t^2 - \int_0^t 2W_s\,dW_s = t$ 沿每一条个别路径都是确定性的：

::: {.cols .vc}
::: {.col}
@!sdes-ito-correction[out=1]

::: {.d2l-note}
朴素链式法则曲线 $\int_0^t 2W_s\,dW_s$ 比 $W_t^2$ 下垂运行二次变差 $\sum (\Delta W_i)^2 \approx t$；加上 $+t$ 恢复精确的路径一致。
:::
:::

::: {.col .fig}
@!sdes-ito-correction[out=2]
:::
:::
:::

::: {.slide title="算出的应用：几何布朗运动（Worked Application: Geometric Brownian Motion）"}
[乘性噪声与凹漂移移位]{.kicker}

随机微分方程 $dX_t = \mu X_t\,dt + \nu X_t\,dW_t$（$X_0 > 0$）模拟一个正量，其噪声幅度 $g(X) = \nu X$ 与其当前水平成正比（**乘性噪声**）：

- **经 Itô 公式的对数变换：** 把 Itô 公式用到 $\phi(x) = \log x$，它有 $\phi'(x) = \frac{1}{x}$ 与 $\phi''(x) = -\frac{1}{x^2}$：
  $$d\log X_t = \frac{1}{X_t}\,dX_t + \frac{1}{2}\left(-\frac{1}{X_t^2}\right)(\nu^2 X_t^2)\,dt = \left(\mu - \frac{1}{2}\nu^2\right)dt + \nu\,dW_t$$
- **精确闭式解：** 从 $0$ 积到 $t$ 并取指数给出：
  $$X_t = X_0 \exp\!\left(\left(\mu - \frac{1}{2}\nu^2\right)t + \nu W_t\right)$$
- **均值对中位数的分离：** 因为 $\log x$ 严格凹（$\phi'' < 0$），对称噪声把中位数增长率减慢到 $\mu - \frac{1}{2}\nu^2$，尽管期望仍以漂移速率 $\mathbb{E}[X_t] = X_0 e^{\mu t}$ 增长。
:::

::: {.slide title="Ornstein–Uhlenbeck 过程与均值回复（The Ornstein–Uhlenbeck Process and Mean Reversion）"}
[典范扩散过程]{.kicker}

把幅度恒定的布朗噪声 $g\,dW$ 加到线性衰减方程 $\dot{x} = -\theta x$（$\theta > 0$），产生 **Ornstein–Uhlenbeck（OU）过程**：

$$dX_t = -\theta X_t\,dt + g\,dW_t$$

::: {.cols .vc}
::: {.col}
- **经积分因子的精确解：** 把 Itô 公式用到 $\phi(x, t) = e^{\theta t}x$。因为 $\phi$ 关于 $x$ 线性（$\phi_{xx} = 0$），Itô 校正是**零**：
  $$d\!\left(e^{\theta t}X_t\right) = \theta e^{\theta t}X_t\,dt + e^{\theta t}(-\theta X_t\,dt + g\,dW_t) = g\,e^{\theta t}\,dW_t$$
- **消退记忆积分：** 从 $0$ 积到 $t$ 给出：
  $$X_t = X_0\,e^{-\theta t} + g\int_0^t e^{-\theta(t-s)}\,dW_s$$
:::

::: {.col .fig}
![](../img/mdl-dyn-ou-mean-reversion.svg)
:::
:::
:::

::: {.slide title="闭式 OU 高斯核与平稳律（Closed-Form OU Gaussian Kernel and Stationary Law）"}
[转移核]{.kicker}

因为被积函数 $e^{-\theta(t-s)}$ 是确定性的，$\int_0^t e^{-\theta(t-s)}\,dW_s$ 是均值为 $0$ 的高斯随机变量，方差直接由 **Itô 等距**给出：

$$\operatorname{Var}(X_t \mid X_0 = x_0) = g^2 \int_0^t e^{-2\theta(t-s)}\,ds = \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right)$$

::: {.d2l-note .rule}
**命题（OU 转移核）：** 给定 $X_0 = x_0$，任何时刻 $t > 0$ 的状态是精确高斯：
$$X_t \mid X_0 = x_0 \;\sim\; \mathcal{N}\!\left(\alpha_t x_0,\; \sigma_t^2\right), \qquad \alpha_t = e^{-\theta t}, \qquad \sigma_t^2 = \frac{g^2}{2\theta}\left(1 - e^{-2\theta t}\right)$$
:::

- **平稳分布（$t \to \infty$）：** 在弛豫时间 $1/\theta$ 的若干倍之后，均值 $x_0 e^{-\theta t} \to 0$，方差饱和在 $\sigma_\infty^2 = \frac{g^2}{2\theta}$，因此从每一个起始状态 $x_0$，$X_t \to \mathcal{N}\!\left(0, \frac{g^2}{2\theta}\right)$。
:::

::: {.slide title="方差保持正规化与 VP-SDE（Variance-Preserving Normalization and the VP-SDE）"}
[DDPM 的基础]{.kicker}

选择 $g^2 = 2\theta$ 把平稳方差固定为 $\frac{g^2}{2\theta} = 1$，并通过 $\sigma_t^2 = 1 - \alpha_t^2$ 把噪声方差直接绑到信号衰减。写 $\bar{\alpha}_t = \alpha_t^2 = e^{-2\theta t}$（DDPM 记号）：

$$X_t = \sqrt{\bar{\alpha}_t}\,X_0 + \sqrt{1 - \bar{\alpha}_t}\,\epsilon, \qquad \epsilon \sim \mathcal{N}(0, 1) \text{ independent of } X_0$$

- **为什么叫做方差保持（VP）：** 若数据分布 $X_0$ 均值为 $0$、单位方差 $\operatorname{Var}(X_0) = 1$，则在**每一个**时刻 $t \ge 0$：
  $$\operatorname{Var}(X_t) = \bar{\alpha}_t \operatorname{Var}(X_0) + (1 - \bar{\alpha}_t) = \bar{\alpha}_t + 1 - \bar{\alpha}_t = 1$$
- **形状重塑：** 高阶矩仍演化成高斯——对 Rademacher 数据 $X_0 \in \{\pm 1\}$，四阶矩从 $\mathbb{E}[X_0^4] = 1$ 平滑爬升到 $\mathbb{E}[X_t^4] = 3 - 2\bar{\alpha}_t^2 \to 3$。
- **随时间变化的调度（VP-SDE）：** 允许速率 $\beta(t) = 2\theta(t) = g(t)^2$ 随时间增加，给出 $dX = -\frac{1}{2}\beta(t)X\,dt + \sqrt{\beta(t)}\,dW$，其边缘有 $\bar{\alpha}_t = \exp\!\big(-\int_0^t \beta(s)\,ds\big)$。
:::

::: {.slide title="模拟随机微分方程：Euler–Maruyama 对精确转移（Simulating SDEs: Euler–Maruyama vs. Exact Transitions）"}
[数值随机微分方程格式]{.kicker}

::: {.cols .vc}
::: {.col}
**Euler–Maruyama** 在每一步 $\Delta t$ 的起点冻结 $f$ 与 $g$，并注入一次 $\sqrt{\Delta t}$ 高斯踢：

$$\hat{X}_{n+1} = \hat{X}_n + f(\hat{X}_n, t_n)\,\Delta t + g(\hat{X}_n, t_n)\sqrt{\Delta t}\,\xi_n$$

- **精确 OU 对 Euler–Maruyama（$\theta = 1, g = \sqrt{2}, \Delta t = 0.01$）：** 精确 DDPM 步用 $a = e^{-\theta\Delta t}$ 与 $b = 1 - e^{-2\theta\Delta t}$（$v_\infty = 1.000$），而 Euler–Maruyama 的 $1 - \theta\Delta t$ 把 $v_\infty$ 抬到 $1.005$（$+0.5\%$ 偏差）。
:::

::: {.col .fig}
@fig:ch38-dyn-ou-em-vs-exact
:::
:::
:::

::: {.slide title="用共享噪声实现批量 Euler–Maruyama（Implementing Batched Euler–Maruyama With Shared Noise）"}
[干净的随机微分方程模拟器]{.kicker}

把布朗增量 `dW` 作为显式自变量传入，使我们在测量强路径收敛时，能用**完全相同的噪声实现**驱动粗网格与细网格：

@sdes-euler-maruyama

- **Milstein 的高阶校正（$p_{\text{strong}} = 1$）：** 把省略的步内扩散积分 $\frac{1}{2}g(\hat{X}_n)\,\partial_x g(\hat{X}_n)\big((\Delta W_n)^2 - \Delta t\big)$ 加到 Euler–Maruyama 更新上，即使对乘性噪声也恢复强阶 $1$。
:::

::: {.slide title="强路径误差对弱分布误差（Strong Pathwise Error vs. Weak Distributional Error）"}
[两种收敛观念]{.kicker}

因为随机微分方程的解是随机变量，数值精度既可以按模拟路径跟随 $W_t$ 的特定实现有多近来评判，也可以按时刻 $T$ 的直方图匹配真正边缘律有多近来评判：

![](../img/mdl-dyn-strong-weak.svg)

- **强误差（$\mathbb{E}\,|\hat{X}_N - X_T| \le C\,\Delta t^p$）：** 用**完全相同的布朗路径** $W_t$ 耦合粗跑与细跑。多层蒙特卡洛需要它。
- **弱误差（$|\mathbb{E}\,\varphi(\hat{X}_N) - \mathbb{E}\,\varphi(X_T)| \le C\,\Delta t^p$）：** 在独立噪声抽取上比较时刻 $T$ 的期望/直方图。**生成扩散采样器只需要弱收敛。**
:::

::: {.slide title="强阶：加性对乘性噪声（Strong Order: Additive vs. Multiplicative Noise）"}
[路径收敛]{.kicker}

为什么 Euler–Maruyama 在加性噪声的 OU 过程上达到强阶 $p = 1$，而在乘性噪声的几何布朗运动（$g(X) = \nu X$）上降到强阶 $p = 1/2$？

::: {.cols .vc}
::: {.col}
- **被省略的 Milstein 项：** 冻结 $g(X)$ 错过它的步内变化 $g(X_s) - g(X_{t_n}) \approx g\,\partial_x g\,(W_s - W_{t_n})$，它在 $[t_n, t_{n+1}]$ 上的 Itô 积分是：
  $$g\,\partial_x g \int_{t_n}^{t_{n+1}} (W_s - W_{t_n})\,dW_s = \frac{1}{2}g\,\partial_x g\left((\Delta W_n)^2 - \Delta t\right)$$
- **步误差的随机游走：** 每一步省略一个均值为零、大小为 $O(\Delta t)$ 的误差；把 $N = T/\Delta t$ 个独立误差加起来给出 $\sqrt{N}\,\Delta t = O(\Delta t^{1/2})$，除非 $\partial_x g = 0$（加性噪声，那里强阶是 $O(\Delta t)$）。
:::

::: {.col .fig}
@!sdes-em-strong-order
:::
:::
:::

::: {.slide title="经精确矩递归测量弱阶 1（Measuring Weak Order 1 via Exact Moment Recursions）"}
[分布收敛]{.kicker}

因为每一个被省略的随机项**均值为零**，Euler–Maruyama 的一步分布偏差是 $O(\Delta t^2)$，在 $N = T/\Delta t$ 步上累积到**弱阶 $1$**（$O(\Delta t)$），对加性与乘性噪声都如此：

@!sdes-em-weak-order

::: {.d2l-note .warn}
**Itô 对 Stratonovich 陷阱：** 朴素的高阶常微分方程求解器不能直接插入乘性随机微分方程——把 Heun 预测–校正用到 $g(X)$ 上，平均左端点与右端点，收敛到 **Stratonovich** 解 $X_0 e^{\mu T + \nu W_T}$，而不是 Itô 解 $X_0 e^{(\mu - \nu^2/2)T + \nu W_T}$。
:::
:::

::: {.slide title="概念检查：Itô 微积分与 Ornstein–Uhlenbeck（Concept Check: Itô Calculus and Ornstein–Uhlenbeck）"}
[概念检查]{.kicker}

做出这三道随机微积分题：

1. **三次上的 Itô 公式：** 对标准布朗运动 $W_t$，计算随机微分 $d(W_t^3)$，并找出 $\mathbb{E}[W_t^3]$ 与 $\mathbb{E}[W_t^2]$。
2. **平稳方差：** 考虑从 $X_0 = 5$ 出发的 OU 过程 $dX_t = -3X_t\,dt + \sqrt{3}\,dW_t$。当 $t \to \infty$，它的极限分布是什么？
3. **强阶对弱阶：** 若你在乘性噪声随机微分方程上把 Euler–Maruyama 的步长 $\Delta t \to \Delta t / 4$ 变成四分之一，**强误差**缩小多少倍，**弱误差**缩小多少倍？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 取 $\phi(x) = x^3$，$\phi' = 3x^2$ 且 $\phi'' = 6x$，因此 $d(W_t^3) = 3W_t^2\,dW_t + \frac{1}{2}(1)^2(6W_t)\,dt = 3W_t^2\,dW_t + 3W_t\,dt$。由对称性 $\mathbb{E}[W_t^3] = 0$，而 $d(W_t^2) = 2W_t\,dW_t + dt \implies \mathbb{E}[W_t^2] = t$。
2. 取 $\theta = 3$ 与 $g^2 = 3$，平稳分布是 $\mathcal{N}\!\left(0, \frac{g^2}{2\theta}\right) = \mathcal{N}\!\left(0, \frac{1}{2}\right)$。
3. 强误差（阶 $1/2$）缩小 $4^{1/2} = 2\times$；弱误差（阶 $1$）缩小 $4^1 = 4\times$。
:::
:::

::: {.slide title="小结：布朗运动、Itô 微积分与随机微分方程（Summary: Brownian Motion, Itô Calculus, and SDEs）"}
[要点]{.kicker}

| 概念 | 数学公式 | 在扩散与随机建模中的角色 |
| :--- | :--- | :--- |
| **布朗增量** | $\Delta W = W_{t+\Delta t} - W_t = \sqrt{\Delta t}\,\xi$, $\xi \sim \mathcal{N}(0, 1)$ | 具有有限非零方差 $\operatorname{Var}(W_t) = t$ 的唯一缩放 |
| **二次变差** | $\sum_i (\Delta W_i)^2 \to t$ 在 $L^2$ $\iff (dW)^2 = dt$ | 使二阶泰勒项在 $dt$ 阶存活 |
| **Itô 积分与等距** | $\mathbb{E}\!\left[\int_0^t H_s\,dW_s\right] = 0$, $\mathbb{E}\!\left[\left(\int_0^t H_s\,dW_s\right)^2\right] = \int_0^t \mathbb{E}[H_s^2]\,ds$ | 左端点求值保持零均值并计算方差 |
| **Itô 公式** | $d\phi = (\phi_t + f\phi_x + \frac{1}{2}g^2\phi_{xx})\,dt + g\phi_x\,dW$ | 随机链式法则；在 $\mathbb{R}^d$ 中产生拉普拉斯算子 $\frac{1}{2}g^2\Delta\phi$ |
| **OU / VP-SDE 核** | $X_t \mid X_0 \sim \mathcal{N}(\sqrt{\bar{\alpha}_t}X_0, (1-\bar{\alpha}_t)\mathbf{I})$（$g^2 = 2\theta$） | 一次高斯抽取把前向加噪闭式做到 $\mathcal{N}(\mathbf{0}, \mathbf{I})$ |
| **Euler–Maruyama** | $\hat{X}_{n+1} = \hat{X}_n + f\Delta t + g\sqrt{\Delta t}\,\xi_n$ | 强阶 $1$（加性）或 $1/2$（乘性）；弱阶 $1$ |
:::
