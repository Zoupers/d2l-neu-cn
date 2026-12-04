# 学习率调度（Schedules）
:label:`sec_scheduler`

在前面各节里，我们让学习率（learning rate） $\eta$ 在整个训练（training）过程中保持不变——并且两次观察到，固定的步长（step size）为什么并不最优。在小批量（minibatch）随机梯度下降（stochastic gradient descent, SGD）（:numref:`sec_sgd`）下，常数学习率把迭代点（iterate）困在方差（variance）为 $O(\eta\sigma^2 / \lambda)$ 的平稳噪声球（stationary noise ball）里：把 $\eta$ 减半，噪声底（noise floor）也减半，但到达它所需要的瞬态（transient）步数加倍。在 AdamW（:numref:`sec_adam`）和 Muon（:numref:`sec_muon`）这类归一化优化器（normalized optimizer）下，即便梯度（gradient）趋近于零，更新幅度仍然是 $O(\eta)$，迭代点要等到 $\eta$ 降下来，才会在极小值（minimum）处安定下来。

现代训练配方（training recipe）用随步数 $t = 0, \ldots, T-1$ 变化的**学习率调度（learning-rate schedule）** $\eta_t$，来解决这一权衡（trade-off）。几乎每一种当代调度都由两个阶段组成：先从零**预热（warmup）**，爬升到峰值学习率 $\eta_0$，再进入朝向零的**学习率衰减（learning-rate decay）**。本节先在带噪声的二次山谷（noisy quadratic valley）上，用两个量来分析学习率衰减：**累积学习率预算（cumulative learning-rate budget）** $B_T = \sum_{t=0}^{T-1}\eta_t$，以及**终端学习率（terminal learning rate）** $\eta_T$。然后在 `TinyLM` 上比较常数调度、余弦调度（cosine schedule）和预热–平稳–衰减（warmup–stable–decay, WSD），说明线性预热为什么能在很高的峰值学习率下防止早期各步失稳，并展示如何从一段常数速率平台（plateau）上把短的衰减阶段分支（branch）出去，从而在多个训练地平线（training horizon）上得到有竞争力的检查点（checkpoint）。

```{.python .input #lr-scheduler-a-testbed-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #lr-scheduler-a-testbed-1}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #lr-scheduler-schedules-1}
%%tab pytorch
import copy
import random
```

## 带噪声山谷上的学习率衰减（Learning-Rate Decay on the Noisy Valley）
:label:`subsec_scheduler-valley`

考虑二次山谷的一个坐标（coordinate），曲率（curvature） $\lambda > 0$，梯度噪声 $\xi_t$ 为零均值（zero-mean）、方差 $\sigma^2$，步长 $\eta_t$ 随时间变化：

$$x_{t+1} = (1 - \eta_t \lambda)\, x_t - \eta_t\, \xi_t.$$

经过 $t$ 步，确定性的均值按 $\prod_{s < t}(1 - \eta_s\lambda) \approx e^{-\lambda B_t}$ 收缩，其中

$$B_t = \sum_{s=0}^{t-1} \eta_s$$

是**累积学习率预算**（直到第 $t$ 步为止，学习率曲线下方的面积）。只要 $\eta_t$ 在局部松弛窗口（relaxation window） $1/(\eta_t\lambda)$ 上变化得足够慢，方差就跟着瞬时噪声球 $\eta_t\sigma^2 / (2\lambda)$ 走，于是得到均方误差（mean-squared error）分解

$$\mathbb{E}\big[x_t^2\big] \approx e^{-2\lambda B_t}\, x_0^2 + \frac{\eta_t\, \sigma^2}{2\lambda}.$$
:eqlabel:`eq_scheduler-bias-noise`

方程 :eqref:`eq_scheduler-bias-noise` 点明了，任何有限地平线（finite horizon）调度在 $T$ 步上的两项要求：

1. **累积预算 $B_T$ 要足够：** 总预算 $B_T = \sum_{t=0}^{T-1}\eta_t$ 必须大到使初始偏差（bias） $e^{-2\lambda_{\min} B_T} x_0^2$ 沿着最平坦的方向消失。
2. **终端学习率 $\eta_T$ 要小，并且剩余预算仍然够用：** 终端学习率 $\eta_T$ 必须足够慢地朝零衰减，使中间步 $s$ 注入的噪声被剩余预算（remaining budget） $R_s = \sum_{u=s}^{T-1}\eta_u \gtrsim 1/\lambda_{\min}$ 收缩掉。

三种经典的参数化调度族（parametric schedule）是分段常数（阶梯）衰减（piecewise-constant (step) decay）、指数衰减（exponential decay）和多项式衰减（polynomial decay）：

$$
\begin{aligned}
\eta_t &= \eta_i \quad \textrm{for } t_i \leq t < t_{i+1} && \textrm{(piecewise constant)}, \\
\eta_t &= \eta_0\, \gamma^t && \textrm{(exponential)}, \\
\eta_t &= \eta_0\, (1 + t/\tau)^{-\alpha} && \textrm{(polynomial)},
\end{aligned}
$$
:eqlabel:`eq_scheduler-classical`

其中衰减因子（decay factor） $\gamma \in (0, 1)$，时间尺度（timescale） $\tau > 0$，指数 $\alpha > 0$。在山谷 $f(\mathbf{x}) = 0.1 x_1^2 + 2 x_2^2$ 上，用 $T = 3{,}000$ 步模拟 $1{,}000$ 次独立的 SGD，可以看出累积预算 $B_T$ 和终端学习率 $\eta_T$ 如何支配收敛（convergence）——以及为什么过快的指数衰减会把噪声冻住：

```{.python .input #lr-scheduler-four-schedules-on-the-valley}
%%tab pytorch, jax
def sgd_valley(schedule, num_steps=3000, num_runs=1000):
    """Mean squared distance to the minimum of SGD runs on the valley."""
    rng = np.random.default_rng()
    h = np.array(d2l.VALLEY_CURVATURES)  # Curvatures along x1 and x2
    x = np.tile([-5.0, -2.0], (num_runs, 1))
    dist = []
    for t in range(num_steps):
        x = x - schedule(t) * (h * x + rng.normal(size=x.shape))
        dist.append((x ** 2).sum(axis=1).mean())
    return dist

valley_schedules = {
    'constant': lambda t: 0.1,
    'exponential': lambda t: 0.4 * 0.98 ** t,
    'polynomial 1/2': lambda t: 0.4 / (1 + t / 25) ** 0.5,
    'polynomial 1': lambda t: 0.4 / (1 + t / 25)}
dists = {}
for name, schedule in valley_schedules.items():
    dists[name] = sgd_valley(schedule)
    budget = sum(schedule(t) for t in range(3000))
    print(f'{name:15s} budget {budget:6.1f}, final rate {schedule(2999):.2g}, '
          f'mean squared distance {dists[name][-1]:.3f}')
d2l.plot(np.arange(1, 3001), list(dists.values()), 'step',
         'mean squared distance', legend=list(dists), xscale='log',
         yscale='log')
```

常数速率（$\eta = 0.1$）在它的平稳噪声球上走平（$0.25 + 0.016 \approx 0.27$）。$\alpha = 1/2$（$\eta_T \approx 0.036$）和 $\alpha = 1$（$\eta_T \approx 0.0033$）的多项式衰减，分别沿着 :eqref:`eq_scheduler-bias-noise` 降到 $0.09\text{--}0.10$ 和 $0.011\text{--}0.012$。指数衰减（$\gamma = 0.98$）的终端学习率虽是 $10^{-27}$，均方误差却冻在 $0.12\text{--}0.13$：第 $s$ 步之后的剩余预算只有 $R_s \approx \eta_s / (1-\gamma) = 50\eta_s$，一旦 $\eta_s \lesssim 0.1$（$R_s \lambda_1 \lesssim 1$），注入的噪声就再也不会被收缩掉，留下的冻结方差（frozen variance）为 $(1-\gamma)\sigma^2 / (4\lambda_1^2) = 0.125$（练习 :exref:`ex_scheduler-frozen-noise`）。

## 语言模型上的衰减形状（Decay Shapes on a Language Model）
:label:`subsec_scheduler-decay-shapes`

在固定的步数预算 $T$ 上，现代深度学习（deep learning）里占主导的衰减轮廓（decay profile）有两种：

* **余弦衰减（cosine decay）** :cite:`Loshchilov.Hutter.2016`，它从 $t = 0$ 处的峰值速率 $\eta_0$ 沿半余弦（half-cosine）走到 $t = T$ 处的终端学习率 $\eta_T$：
  $$
  \eta_t = \eta_T + \frac{\eta_0 - \eta_T}{2}\left(1 + \cos\frac{\pi t}{T}\right).
  $$
  :eqlabel:`eq_scheduler-cosine`
  当 $\eta_T = 0$ 时，余弦衰减的累积预算为 $B_T = \frac{1}{2}\eta_0 T$（常数速率 $\eta_0$ 的预算的一半）。
* **先平稳再衰减（stable–then–decay）**，也就是晚期线性衰减（late linear decay）。它把峰值速率 $\eta_0$ 一直保持到第 $t_{\text{decay}}$ 步（这里 $0.8\,T = 1{,}600$），再在训练的最后 $20\%$ 上线性衰减到 $0$，从而保留常数速率预算的 $90\%$（$B_T = 0.9\,\eta_0 T$），同时仍然以 $\eta_T = 0$ 结束。

要在 `TinyLM` 上用 AdamW（$\lambda = 0$）比较常数、余弦和先平稳再衰减三种调度（$\eta_0 = 3 \times 10^{-3}, T = 2{,}000$），我们先加载 `WikiText103`，并定义模型（model）构造函数 `tiny_lm(seed)` 和带调度的优化器包装 `adamw(model, schedule)`：

```{.python .input #lr-scheduler-language-model-1}
%%tab pytorch
data = d2l.WikiText103(batch_size=64, num_steps=64)
new_seed = lambda: random.getrandbits(31)

def tiny_lm(seed):
    torch.manual_seed(seed)  # The initialization and the minibatch order
    return d2l.TinyLM(len(data.vocab)).to(d2l.try_gpu())

class Scheduled:
    """An optimizer whose learning rate at step t is schedule(t)."""
    def __init__(self, optimizer, schedule, start=0):
        self.optimizer = optimizer  # Its rate is 1, which LambdaLR multiplies
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            optimizer, schedule, last_epoch=start - 1)

    def step(self):
        self.optimizer.step()
        self.scheduler.step()

    def zero_grad(self):
        self.optimizer.zero_grad()

def adamw(model, schedule):
    """AdamW without weight decay at the learning rate schedule(t)."""
    return Scheduled(torch.optim.AdamW(model.parameters(), lr=1.0,
                                       weight_decay=0), schedule)
```

```{.python .input #lr-scheduler-language-model-1}
%%tab jax
data = d2l.WikiText103(batch_size=64, num_steps=64)
new_seed = d2l.get_seed

def tiny_lm(seed):
    return d2l.TinyLM(len(data.vocab), rngs=nnx.Rngs(seed))

def adamw(model, schedule):
    """AdamW without weight decay at the learning rate schedule(t)."""
    return nnx.Optimizer(model, optax.adamw(schedule, weight_decay=0),
                         wrt=nnx.Param)
```

接下来定义调度函数 `constant`、`cosine` 和 `stable_decay`（它把 $\eta_0$ 保持到 `decay_start=1600`，再线性衰减，到 $T = 2{,}000$ 时为零），以及线性爬升包装 `warmup`：

```{.python .input #lr-scheduler-language-model-2}
%%tab pytorch
def constant(t, eta=3e-3):
    return eta

def cosine(t, eta=3e-3, T=2000):
    return eta * (1 + math.cos(math.pi * t / T)) / 2

def stable_decay(t, eta=3e-3, decay_start=1600, T=2000):
    """eta until decay_start, then a linear decay to zero at step T."""
    return eta * min(1, (T - t) / (T - decay_start))

def warmup(schedule, num_steps):
    """schedule, ramped up linearly over its first num_steps steps."""
    return lambda t: min(1, (t + 1) / num_steps) * schedule(t)
```

```{.python .input #lr-scheduler-language-model-2}
%%tab jax
def constant(t, eta=3e-3):
    return eta

def cosine(t, eta=3e-3, T=2000):
    return eta * (1 + jnp.cos(jnp.pi * t / T)) / 2

def stable_decay(t, eta=3e-3, decay_start=1600, T=2000):
    """eta until decay_start, then a linear decay to zero at step T."""
    return eta * jnp.minimum(1, (T - t) / (T - decay_start))

def warmup(schedule, num_steps):
    """schedule, ramped up linearly over its first num_steps steps."""
    return lambda t: jnp.minimum(1, (t + 1) / num_steps) * schedule(t)
```

现在对三种衰减轮廓各用两个随机种子（seed）训练 `TinyLM`，记录累积预算 $B_T$，以及第 $1{,}500$ 步（晚期衰减开始之前）和第 $2{,}000$ 步的验证损失（validation loss）：

```{.python .input #lr-scheduler-decay-on-a-language-model-1}
%%tab pytorch, jax
schedules = {'constant': constant, 'cosine': cosine,
             'stable, then decay': stable_decay}
val_loss = lambda model: math.log(d2l.lm_perplexity(model,
                                                    data.val_dataloader()))
seeds, curves = [new_seed(), new_seed()], {}
print(f'{"schedule":<20}{"budget":>7}  validation loss at step 1500, 2000')
for name, schedule in schedules.items():
    at_1500, at_2000 = [], []
    for seed in seeds:
        model = tiny_lm(seed)
        optimizer = adamw(model, schedule)
        losses = d2l.train_steps(model, data, optimizer, 1500)
        at_1500.append(val_loss(model))
        losses += d2l.train_steps(model, data, optimizer, 500)
        at_2000.append(val_loss(model))
    curves[name] = d2l.smooth(losses)
    budget = sum(float(schedule(t)) for t in range(2000))
    print(f'{name:<20}{budget:7.2f}  ', ' '.join(f'{v:.3f}' for v in at_1500),
          '  ', ' '.join(f'{v:.3f}' for v in at_2000))
d2l.plot(list(range(25, 2001, 25)), list(curves.values()), 'step',
         'training loss', legend=list(curves), xlim=[500, 2000],
         ylim=[1.45, 1.95])
```

在第 $1{,}500$ 步，余弦衰减领先，因为它的学习率已经降到峰值的 $15\%$，高频振荡（high-frequency oscillation）受到了阻尼（damping）。不过在第 $1{,}600$ 步与第 $2{,}000$ 步之间，当 `stable_decay` 线性地把 $\eta_t \to 0$ 时，它的损失陡降 $\sim 0.10$ 奈特（nats）——比常数调度低 $0.05\text{--}0.06$ 奈特，并比余弦衰减领先 $\sim 0.05$ 奈特；余弦衰减的累积行进预算（travel budget）只有一半（$B_T = 3.0$ 对 $5.4$）。还要注意，在学习率衰减完成之前比较检查点，可能把训练结束时的真实排名颠倒过来 :cite:`Wen.Hall.Ma.ea.2025`。

## 学习率预热（Learning-Rate Warmup）
:label:`subsec_scheduler-warmup`

衰减在训练结束时把迭代点安顿下来，**学习率预热**则稳住开头的那些步：在 $W$ 步（通常是 $T$ 的 $1\%\text{--}5\%$）上，把 $\eta_t$ 从 $0$ 线性爬升到 $\eta_0$。

为什么需要预热？第一，在 Adam（:numref:`sec_adam`）下，第 $1$ 步只凭一个小批量，就把每个坐标移动 $\pm\eta_0$，而动量（momentum）平均 $\mathbf{m}_t$ 和二阶矩（second moment）平均 $\mathbf{v}_t$ 还没有积累起多个批量（batch）上的统计。在 `TinyLM` 上，初始线性权重（weight）矩阵的均方根（root mean square, RMS）为 $\text{RMS}(\mathbf{W}_0) \approx 0.045$。以 $\eta_0 = 0.03$ 冷启动（cold start），第 $1$ 步就会把每个权重改动其初始幅度的 $\sim 67\%$，初始化（initialization）因此被破坏，这次运行停滞在 $2.8$ 奈特附近。第二，如 :numref:`subsec_gd-edge-of-stability` 所示，逐步抬高 $\eta_t$ 会把锐度上限（sharpness ceiling）一点点压低——梯度下降（gradient descent）是 $2/\eta_t$，Adam 的预条件锐度（preconditioned sharpness）大约是 $38/\eta_t$——把网络引进一块平坦区域，使它承受得住峰值学习率 :cite:`Goyal.Dollar.Girshick.ea.2017,Kalra.Barkeshli.2024`。

再加上一段 $20$ 步的线性爬升（`warmup(peak, 20)`，只占这 $2{,}000$ 步运行的 $1\%$），把开头的相对权重变化限制在大约 $10\%$，并在 $\eta_0 = 0.03$ 下把训练救回来，最终验证损失大约降低整整一奈特。为了一步一步量出权重的变化，`linear_weights` 取出 `TinyLM` 中二维的、非嵌入（embedding）权重矩阵：

```{.python .input #lr-scheduler-cold-and-ramped-1}
%%tab pytorch
def linear_weights(model):
    return [p.detach().clone() for name, p in model.named_parameters()
            if p.ndim == 2 and 'emb' not in name]
```

```{.python .input #lr-scheduler-cold-and-ramped-1}
%%tab jax
def linear_weights(model):
    params = nnx.to_flat_state(nnx.state(model, nnx.Param))
    return [p[...] for path, p in params
            if p.ndim == 2 and 'emb' not in str(path)]
```

用 `relative_change` 计算第 $1, 5, 20,$ 步和第 $100$ 步的 $\|\Delta\mathbf{W}\|_{\text{RMS}} / \|\mathbf{W}\|_{\text{RMS}}$，在 $2{,}000$ 步上比较 $\eta_0 = 0.03$ 的冷启动和一段 $20$ 步线性预热：

```{.python .input #lr-scheduler-cold-and-ramped-2}
%%tab pytorch, jax
def relative_change(old, new):
    """RMS change of a list of weight matrices relative to their RMS."""
    return math.sqrt(float(sum(((n - o) ** 2).sum() for o, n in zip(old, new))
                           / sum((o ** 2).sum() for o in old)))

peak = lambda t: constant(t, eta=3e-2)
seed = new_seed()
print('step size / weight size at steps 1, 5, 20, 100; final loss')
for name, schedule in [('cold start', peak),
                       ('20-step ramp', warmup(peak, 20))]:
    model = tiny_lm(seed)
    optimizer = adamw(model, schedule)
    losses, sizes = [], []
    for step in range(1, 101):
        before = linear_weights(model)
        losses += d2l.train_steps(model, data, optimizer, 1)
        if step in (1, 5, 20, 100):
            sizes.append(relative_change(before, linear_weights(model)))
    losses += d2l.train_steps(model, data, optimizer, 1900)
    print(f'{name:<14}', ' '.join(f'{s:.2f}' for s in sizes),
          f'  training {d2l.final_loss(losses):.3f},',
          f'validation {val_loss(model):.3f}')
```

## 预热–平稳–衰减（WSD）与检查点分支（Warmup–Stable–Decay (WSD) and Checkpoint Branching）

余弦衰减 :eqref:`eq_scheduler-cosine` 要求在第 $1$ 步之前就定下总步数地平线 $T$：中间检查点的学习率仍然偏高，要把训练延长到 $T$ 之后，就得重新开始，或者把调度拼接起来。把一段短预热、一段峰值速率保持不变的平台，以及一段短的收尾衰减接在一起，就得到**预热–平稳–衰减**调度 :cite:`Hu.Tu.Han.ea.2024,Hagele.Bakouch.Kosson.ea.2024`。

从几何上看，:citet:`Wen.Li.Wang.ea.2024` 用一幅**河谷（river valley）**地貌来刻画 WSD 的轨迹（trajectory）（:numref:`fig_opt_river_valley`）：在高速率平台期间，迭代点在陡峭的横向（transverse）谷壁之间振荡，同时沿着平坦的纵向（longitudinal）河床快速前进；短的收尾衰减把这些横向振荡阻尼掉（它们的曲率 $\lambda_{\text{steep}}$ 很大，因此剩余预算只要 $R \gtrsim 1/\lambda_{\text{steep}}$ 这样一点就够），并把迭代点直接落到谷底。

![预热–平稳–衰减的河谷几何：恒定的高平台一边向下游快速前进，一边横跨陡峭的横向谷壁来回振荡；一段短的衰减分支则很快落到谷底上安定下来。](../img/mdl-opt-river-valley.svg)
:label:`fig_opt_river_valley`

### 从平台上分支出去（Branching Off the Plateau）
:label:`subsec_scheduler-branching`

因为平台阶段并不依赖于目标地平线 $T$，我们可以维持单独一次连续的平台运行，并从任意检查点**分支**出一段短的线性冷却（cooldown）（$250$ 步）。首先，`branch(model, optimizer, schedule)` 同时克隆模型权重和 AdamW 的矩缓冲区（moment buffer） $(\mathbf{m}_t, \mathbf{v}_t)$，以便在一条冷却 `schedule` 下继续：

```{.python .input #lr-scheduler-branching-1}
%%tab pytorch
def branch(model, optimizer, schedule):
    """Copies of model and optimizer that continue under schedule."""
    model, adam = copy.deepcopy((model, optimizer.optimizer))  # With moments
    return model, Scheduled(adam, schedule, optimizer.scheduler.last_epoch)
```

```{.python .input #lr-scheduler-branching-1}
%%tab jax
def branch(model, optimizer, schedule):
    """Copies of model and optimizer that continue under schedule."""
    model = nnx.clone(model)
    twin = adamw(model, schedule)
    nnx.update(twin, nnx.clone(nnx.state(optimizer)))  # Moments, step count
    return model, twin
```

现在在 `TinyLM` 上跑一段 $2{,}000$ 步的常数速率平台，在第 $500, 1{,}000,$ 和 $1{,}500$ 步分叉出 $250$ 步的线性衰减分支，并把第 $1{,}000 \to 1{,}250$ 步的分支与一次从头规划的、$1{,}250$ 步的专门运行作比较：

```{.python .input #lr-scheduler-branching-2}
%%tab pytorch, jax
seed = new_seed()  # The planned run below starts from the same weights
model = tiny_lm(seed)
optimizer = adamw(model, constant)
plateau, branched = {}, {}
for step in range(250, 2001, 250):
    d2l.train_steps(model, data, optimizer, 250)
    plateau[step] = val_loss(model)
    if step in (500, 1000, 1500):  # A 250-step decay on a copy
        decay = lambda t, s=step: stable_decay(t, decay_start=s, T=s + 250)
        twin, twin_optimizer = branch(model, optimizer, decay)
        d2l.train_steps(twin, data, twin_optimizer, 250)
        branched[step + 250] = val_loss(twin)
planned = tiny_lm(seed)  # Decays from step 1000 to 1250 by design
d2l.train_steps(planned, data, adamw(planned, lambda t: stable_decay(
    t, decay_start=1000, T=1250)), 1250)
print('step  plateau  branch')
for step, v in branched.items():
    print(f'{step:>4} {plateau[step]:8.3f} {v:7.3f}')
planned_loss = val_loss(planned)
print(f'planned run of 1250 steps: {planned_loss:.3f}')
d2l.plot([list(plateau), [1250]] + [[s - 250, s] for s in branched],
         [list(plateau.values()), [planned_loss]] +
         [[plateau[s - 250], v] for s, v in branched.items()],
         'step', 'validation loss', legend=['plateau', 'planned', 'branches'],
         fmts=('-', 'ko', 'r--', 'r--', 'r--'))
```

每一段分支出去的冷却都使验证损失陡降到仍在继续的平台之下（在第 $1{,}250$ 步和第 $1{,}750$ 步处为 $0.05\text{--}0.06$ 奈特），而且第 $1{,}000 \to 1{,}250$ 步的分支与一次从头规划的、$1{,}250$ 步的专门运行相符——于是在总共 $2{,}250$ 步里，而不是 $3{,}750$ 步里，得到横跨三个训练地平线、已经训练完成的模型。

## 小结

学习率调度 $\eta_t$ 由它的**累积学习率预算** $B_T = \sum_{t=0}^{T-1}\eta_t$ 支配，这份预算决定迭代点沿平坦方向能走多远；也由它的**终端学习率** $\eta_T$ 支配。只要剩余预算 $R_s \gtrsim 1/\lambda$ 衰减得足够慢，从而把更早的噪声阻尼掉，终端学习率就决定最终的噪声底。在 `TinyLM` 上，训练结束时把学习率衰减到零，消除了常数速率 AdamW 那种 $O(\eta)$ 的步间抖动（jitter），并把验证损失降低 $0.05\text{--}0.06$ 奈特。最初 $1\%\text{--}5\%$ 步上的**线性预热**，在 $(\mathbf{m}_t, \mathbf{v}_t)$ 稳定之前防止 Adam 走出过大的初始跳跃，并把轨迹领到锐度上限之下。最后，**预热–平稳–衰减**在预热之后保持 $\eta_0$ 不变，只在最后 $10\%\text{--}20\%$ 的步上衰减，大约保留 $90\%$ 的行进预算，并允许从任意中间检查点分叉出短的冷却分支。

## 练习

1. [code] **指数衰减下的冻结噪声。** 在 $\eta_s = \eta_0\gamma^s$、剩余预算 $R_s \approx \eta_s/(1-\gamma)$ 下，对 $\sum_{s} \eta_s^2 \sigma^2 e^{-2\lambda R_s}$ 积分，证明当 $2\lambda\eta_0 \gg 1-\gamma$ 时，沿曲率 $\lambda$ 的渐近（asymptotic）冻结方差为 $(1-\gamma)\sigma^2 / (4\lambda^2)$。用 `sgd_valley` 对 $\gamma \in \{0.98, 0.99, 0.995\}$ 验证这一预测。
   :exlabel:`ex_scheduler-frozen-noise`

1. [code] **分段常数的阶梯衰减。** 用 :eqref:`eq_scheduler-bias-noise` 在 `sgd_valley` 上设计一个 $3{,}000$ 步、$3$ 阶段的分段常数调度，并把它最终的均方距离（mean-squared distance）与 $\alpha = 1$ 的多项式衰减（大约 $0.01$）比较。
   :exlabel:`ex_scheduler-step-decay`

1. [code] **累积预算 $B_T$ 与终端学习率 $\eta_T$ 相同的调度。** ● 在 `sgd_valley` 上（$\eta_0 = 0.4, T = 3{,}000$）比较全地平线线性衰减（full-horizon linear decay） $\eta_t = \eta_0(1 - t/T)$ 与 $\eta_T = 0$ 的余弦衰减 :eqref:`eq_scheduler-cosine`（二者都有 $B_T = \eta_0 T / 2$ 且 $\eta_T = 0$），并通过比较它们在 $t \approx T$ 附近的剩余预算 $R_t$，解释为什么余弦衰减结束时的终端距离更低。
   :exlabel:`ex_scheduler-same-two-numbers`

1. [code] **预热时长与可承受的最高峰值速率。** ● 在 `TinyLM` 上，取 $\eta_0 = 0.03$，让线性预热的长度在 $W \in \{2, 5, 10, 20, 50\}$ 步之间变化，把最短的稳定预热与 Adam 的一阶矩（first moment）窗口 $1/(1-\beta_1) = 10$ 比较，并找出 $20$ 步预热把可训练的最高峰值学习率 $\eta_0$ 提高了多少。
   :exlabel:`ex_scheduler-warmup-length`

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1080)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1081)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9.7]{.kicker}

学习率调度：预热、余弦衰减与 WSD<br>**累积预算 B_T 与终端学习率 η_T · 冻结噪声 · 线性预热 · 余弦衰减 · 预热–平稳–衰减与分支**
:::
:::

::: {.slide title="为什么学习率必须早升晚降（Why the Learning Rate Must Rise Early and Fall Late）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **开头的危险（$t = 1..W$）：** 冷启动的 AdamW 在第 1 步根据单独一个带噪声的小批量，把每个坐标移动 $\pm\eta_0$，此时 $(\mathbf{m}_t, \mathbf{v}_t)$ 尚未填满，也尚未进入平坦盆地（basin）（$\lambda_{\max} \le 2/\eta_0$）。
- **末尾的危险（$t \to T$）：** 常数 $\eta_0$ 把 SGD 困在噪声球 $\frac{\eta\sigma^2}{2\lambda b}$ 里，并迫使 AdamW 与 Muon 继续走出 $O(\eta_0)$ 的步。
- **调度上的补救：** 线性爬升 $0 \to \eta_0$，保持一块高的行进平台 $B_T$，再衰减 $\eta_T \to 0$。
:::

::: {.col .fig .big}
@fig:ch09-opt-sched-early-late
:::
:::
:::

::: {.slide title="调度 η_t 下的偏差–方差分解（Bias–Variance Decomposition Under a Schedule η_t）"}
[带噪声山谷上的分析模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **随时间变化的带噪声二次递推（recursion）：**
  $$\mathbb{E}\big[x_t^2\big] \approx \underbrace{e^{-2\lambda B_t}\,x_0^2}_{\text{Travel term}} + \underbrace{\frac{\eta_t\,\sigma^2}{2\lambda}}_{\text{Noise ball}}, \quad B_t = \sum_{s=0}^{t-1} \eta_s$$
- **累积预算 $B_T = \sum_{t<T} \eta_t$：** 学习率曲线下方的面积以 $e^{-2\lambda B_T}$ 把初始偏差指数地擦掉。
- **终端学习率 $\eta_T$：** 只要 $\eta_t$ 衰减得足够慢（$R_s \gtrsim 1/\lambda_{\min}$），它就设定最终噪声底 $\frac{\eta_T\sigma^2}{2\lambda}$。
:::

::: {.col .fig}
@fig:ch09-opt-sched-budget-vs-floor
:::
:::
:::

::: {.slide title="经典参数化衰减族及其预算（Classical Parametric Decay Families and Their Budgets）"}
[山谷上的四种调度]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $T = 3{,}000$ 步的带噪声山谷上比较四种调度（$\lambda_1 = 0.2, \lambda_2 = 4.0, \sigma^2 = 1$）：
  - **常数（$\eta_t = 0.1$）：** 预算很大（$B = 300$），停在平稳噪声球（$\approx 0.27\text{--}0.29$）。
  - **多项式 $\alpha = 1/2$ 与 $\alpha = 1$：** 预算为 $200.2$ 和 $48.2$；干净地跟着瞬时噪声球降到 $\approx 0.09\text{--}0.10$ 和 $\approx 0.011\text{--}0.012$。
  - **指数（$0.4 \times 0.98^t$）：** 有限预算 $B_\infty = 20$ 擦掉了 $x_0$，却**冻结在方差 $0.125$**，尽管 $\eta_T \approx 10^{-27}$。
:::

::: {.col .fig .big}
@fig:ch09-opt-sched-classical-families
:::
:::
:::

::: {.slide title="1,000 次山谷运行：为什么指数衰减会冻结（1,000 Valley Runs: Why Exponential Decay Freezes）"}
[实证验证]{.kicker}

::: {.cols .vc}
::: {.col}
- 对 $T = 3{,}000$ 步上的 $1{,}000$ 条独立带噪声山谷轨迹取平均：
  - **常数（$\eta = 0.1$）：** 在它的平稳噪声球上走平（$\approx 0.27\text{--}0.29$）。
  - **多项式 $\alpha = 1/2$ 与 $\alpha = 1$：** 干净地跟着瞬时噪声球，分别降到 $0.09\text{--}0.10$ 和 $0.011\text{--}0.012$。
  - **指数（$\gamma = 0.98$）：** 尽管达到 $\eta_T \approx 10^{-27}$，迭代点从第 $250$ 步起**冻结在均方距离 $0.12\text{--}0.13$**。
:::

::: {.col .fig .narrow}
@!lr-scheduler-four-schedules-on-the-valley[out=2]
:::
:::

@!lr-scheduler-four-schedules-on-the-valley[out=1]
:::

::: {.slide title="噪声只能靠尚未到来的预算消掉（R_s）（Noise Is Removed Only by Budget Still to Come (R_s)）"}
[冻结噪声的机制]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 $s$ 步之后的剩余预算（$R_s = \sum_{u > s} \eta_u$）：**
  $$\mathbb{E}\big[x_T^2\big] \approx e^{-2\lambda B_T}x_0^2 + \sigma^2 \sum_{s=0}^{T-1} \eta_s^2\,e^{-2\lambda R_s}$$
- **几何尾部枯竭（geometric tail starvation）：** 在 $\eta_s = \eta_0\gamma^s$ 下，$R_s \approx \frac{\eta_s}{1-\gamma}$。一旦 $\eta_s < \frac{1-\gamma}{2\lambda_1} = 0.05$，就有 $2\lambda_1 R_s < 1$，此后的收缩全部停止。
- **精确的冻结方差：** $\mathbb{E}[x_\infty^2]_{\text{exp}} \approx \frac{(1-\gamma)\sigma^2}{4\lambda^2} = 0.125$。
:::

::: {.col .fig}
@fig:ch09-opt-sched-remaining-budget
:::
:::
:::

::: {.slide title="现代有限地平线调度的形状（Modern Finite-Horizon Schedule Shapes）"}
[常数、余弦与晚期衰减]{.kicker}

::: {.cols .vc}
::: {.col}
在峰值学习率 $\eta_0 = 3 \times 10^{-3}$、固定预算 $T = 2{,}000$ 步上，我们比较三种有限地平线轮廓：

- **1. 常数（$\eta_t = \eta_0$）：** 矩形面积 $B_T = \eta_0 T = 6.0$，终端学习率 $\eta_T = 3 \times 10^{-3}$。
- **2. 余弦衰减（Loshchilov 与 Hutter，2016）：**
  $$\eta_t = \frac{\eta_0}{2}\left(1 + \cos\frac{\pi t}{T}\right)$$
  对称的半波，**预算只有一半**（$B_T = 0.5\,\eta_0 T = 3.0$），且 $\eta_T = 0$。
- **3. 先平稳再衰减（晚期线性衰减）：** 把 $\eta_0$ 保持到 $t_{\text{decay}} = 0.8\,T = 1{,}600$，再线性衰减到 $0$（**$90\%$ 的预算 $B_T = 5.4$**，$\eta_T = 0$）。
:::

::: {.col .fig}
@-lr-scheduler-language-model-2
:::
:::
:::

::: {.slide title="在 TinyLM 上评估衰减形状（Evaluating Decay Shapes on TinyLM）"}
[第 1,500 步与第 2,000 步]{.kicker}

::: {.cols .vc}
::: {.col}
- 用 AdamW（$\lambda = 0$）在两个随机种子上训练 `TinyLM`，并在第 $1{,}500$ 步和第 $2{,}000$ 步评估验证损失：
  - **在第 $1{,}500$ 步（晚期衰减开始之前）：** 余弦衰减领先（$1.58\text{--}1.59$ 对 $1.61$），因为 $\eta_{1500}$ 已经降到 $\eta_0$ 的 $15\%$，阻尼了步噪声。
  - **在第 $2{,}000$ 步（晚期衰减完成之后）：** 在第 $1{,}600$ 步与第 $2{,}000$ 步之间，`stable_decay` 陡降 **$\sim 0.10$ 奈特**，降到 **$1.51$ 奈特**，比常数运行低 $0.05\text{--}0.06$ 奈特，比余弦衰减低 $\sim 0.05$ 奈特。
:::

::: {.col .fig .narrow}
@!lr-scheduler-decay-on-a-language-model-1
:::
:::
:::

::: {.slide title="为什么晚期衰减胜出，而中途比较会误导（Why Late Decay Wins and Mid-Run Comparisons Mislead）"}
[预算与噪声底]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么晚期衰减在计算受限（compute-bound）的运行上胜过余弦：** 在 $80\%$ 的步上保持 $\eta_0$，就保留了**行进预算的 $90\%$**（$B_T = 5.4$，余弦为 $3.0$），同时仍然以 $\eta_T = 0$ 结束（$1.51$ 对 $1.56$ 奈特）。
- **切勿在冷却之前的中途给调度排名：** 在第 $1{,}500$ 步，尚未冷却的平台权重带着 $O(\eta_0)$ 的步间抖动，$400$ 步线性冷却一旦把 $\eta_t \to 0$，这份抖动随即消失（Wen 等人，2025）。
:::

::: {.col .fig .big}
@fig:ch09-opt-sched-late-decay-win
:::
:::
:::

::: {.slide title="为什么很高的峰值速率一冷启动就失败：Adam 的第一步（Why High Peak Rates Fail Cold: Adam's First Step）"}
[学习率预热的机制]{.kicker}

::: {.cols .vc}
::: {.col}
- **未经平均的第 1 步符号跳跃（sign jump）：** 在 $t = 1$ 时，Adam 根据单独一个批量把每个权重移动 $\pm\eta_0$。在 `TinyLM` 上（$\text{RMS}(\mathbf{W}_0) \approx 0.045$），冷启动的 $\eta_0 = 0.03$ 在第 1 步跳了**初始权重大小的 $67\%$**。
- **20 步线性爬升（$\eta_t = \eta_0\min(1, \frac{t+1}{W})$）：** 从 $\eta_0/20 = 0.0015$ 起步（$3.3\%$ 的一步），让 $\mathbf{m}_t, \mathbf{v}_t$ 在 $\tau_1 = 10$ 步上填满，同时把轨迹保持在 $2/\eta_t$ 之下。
:::

::: {.col .fig .big}
@fig:ch09-opt-sched-warmup-mechanics
:::
:::
:::

::: {.slide title="20 步预热在 η₀ = 0.03 下挽救训练（A 20-Step Warmup Rescues Training at η₀ = 0.03）"}
[冷启动与线性爬升]{.kicker}

::: {.cols .vc}
::: {.col}
- 从相同的初始权重出发，在 $\eta_0 = 0.03$ 下比较冷启动与 $20$ 步线性预热（$2{,}000$ 步的 $1\%$）：
  - **冷启动：** 相对权重变化 $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$ 在第 1 步是 **$0.67$（$67\%$）**；网络停滞在 $2.8\text{--}2.9$ 奈特附近。
  - **20 步线性爬升：** 把相对权重变化在第 1 步限制在 **$0.03$**，第 5–20 步 $\le 0.10$，使最终验证损失下降**不止整整一奈特**（$\approx 1.77$ 奈特）。
:::

::: {.col .fig}
@!lr-scheduler-cold-and-ramped-2
:::
:::
:::

::: {.slide title="预热长度与峰值速率的实用规则（Practical Rules for Warmup Length and Peak-Rate Tuning）"}
[配置开头的爬升]{.kicker}

预热把激进的峰值学习率 $\eta_0 = 0.03$ 从冷启动的失败里救出来，但要注意，带预热的 $\eta_0 = 0.03$（$\approx 1.77$ 奈特）结束时仍然高于 $\eta_0 = 0.003$（$1.56$ 奈特）：

| 设计参数 | 工程经验法则 | 定量依据 |
| :--- | :--- | :--- |
| **预热时长 $W$** | **总步数 $T$ 的 $1\%\text{--}5\%$**（并且始终 $W \ge \frac{2}{1-\beta_1} = 20$ 步） | 给 Adam 的一阶矩缓冲 $\mathbf{m}_t$（$\tau_1 = 10$）和早期的二阶矩尺度 $\mathbf{v}_t$ 留出时间，去积累多个批量上的统计 |
| **预热让出的预算** | $\Delta B = \frac{W}{2}\,\eta_0$（**$<0.5\%\text{--}2.5\%$ 的 $B_T$**） | 对 $W = 20, T = 2{,}000, \eta_0 = 0.03$，三角形缺口是 $9.5\eta_0 = 0.285$，而 $B_T = 60$（$0.48\%$） |
| **峰值学习率 $\eta_0$** | 以 $2\text{--}3\times$ 的倍数扫描 $\eta_0$，**并且预热开着** | 预期最优的 $\eta_0^\star$ 落在预热能够稳住的最高速率之下 $3\text{--}10\times$ |
:::

::: {.slide title="余弦衰减与预热–平稳–衰减（WSD）（Cosine Decay vs. Warmup–Stable–Decay (WSD)）"}
[固定地平线与随时停止]{.kicker}

::: {.cols .vc}
::: {.col}
- **余弦衰减要求在第 0 步就定死 $T$：** 花掉峰值行进预算的 $50\%$（$B_T = 0.5\eta_0 T$），而且若不把学习率重新预热，就不能延长。
- **预热–平稳–衰减（WSD，Hu 等人，2024）：**
  - 保持常数平台 $\eta_0$，**与地平线无关（horizon-free）**，行进预算为 $85\text{--}90\%$。
  - 从**任意**平台检查点分叉出一段短的 $10\text{--}20\%$ 冷却分支，从而从一次运行里，在多个词元（token）预算上得到已经训练完成的模型。
:::

::: {.col .fig .big}
@fig:ch09-opt-sched-cosine-vs-wsd
:::
:::
:::

::: {.slide title="预热–平稳–衰减的河谷几何（The River-Valley Geometry of Warmup–Stable–Decay）"}
[地貌解释]{.kicker}

::: {.cols .vc}
::: {.col}
- Wen 等人（2024）用一张**河谷损失曲面（river-valley loss surface）**来解释 WSD 的效率：
  - **高速率平台（$\eta_t = \eta_0$）：** 迭代点在陡峭的横向谷壁（$\lambda_{\text{steep}}$）之间迅速振荡，同时沿着平坦的纵向河床（$\lambda_{\text{flat}} \ll \lambda_{\text{steep}}$）快速向下游前进。
  - **短冷却分支（$\eta_t \to 0$）：** 因为横向振荡处在高曲率方向上（$\lambda_{\text{steep}} \gg 1$），它们只需要很小的剩余预算 $R \gtrsim 1/\lambda_{\text{steep}}$（$T$ 的 $10\text{--}20\%$）就能阻尼掉，并落到谷底。
:::

::: {.col .fig}
![](../img/mdl-opt-river-valley.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现检查点分支：克隆 Adam 的状态（Implementing Checkpoint Branching: Cloning Adam's State）"}
[保留优化器的矩]{.kicker}

在第 $s$ 步从平台检查点分支出一段短冷却时，我们必须克隆**模型参数（parameter）和优化器状态（state）这二者** $(\mathbf{m}_s, \mathbf{v}_s, s)$：

@-lr-scheduler-branching-1

::: {.d2l-note .warn}
**常见的检查点错误：** 用一个全新初始化的 `AdamW`（$\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$）来开始冷却分支，会触发未经平均的第 1 步符号跳跃 $\pm\eta_s$，从而破坏平台上的权重。
:::
:::

::: {.slide title="从一次平台运行得到多个地平线的模型（Multi-Horizon Models from a Single Plateau Run）"}
[随时冷却的验证]{.kicker}

::: {.cols .vc}
::: {.col}
- 我们在 `TinyLM` 上跑单独一次 $2{,}000$ 步的常数速率平台（$\eta_0 = 3 \times 10^{-3}$），并在第 $500, 1{,}000,$ 和 $1{,}500$ 步分支出 $250$ 步的线性冷却：
  - 每一段 $250$ 步的冷却都使验证损失陡降到仍在继续的平台之下（在第 $1{,}250$ 步和第 $1{,}750$ 步为 $0.05\text{--}0.06$ 奈特）。
  - $1{,}000 \to 1{,}250$ 的分支（$1.58\text{--}1.60$ 奈特）与一次从第 0 步规划的、$1{,}250$ 步的专门运行相符，差距在 $<0.01$ 奈特以内，从而在 $2{,}250$ 步而不是 $3{,}750$ 步里得到 $3$ 个已经训练完成的模型。
:::

::: {.col .fig}
@!lr-scheduler-branching-2
:::
:::
:::

::: {.slide title="概念检查：冻结噪声、预热与 WSD 分支（Concept Check: Frozen Noise, Warmup, and WSD Branching）"}
[检查你的理解]{.kicker}

请定量地解答每一道调度设计问题：

1. **指数衰减下的冻结噪声：** 在曲率 $\lambda = 0.2$、噪声方差 $\sigma^2 = 1$ 的一维二次上，指数衰减 $\eta_t = 0.4 \times \gamma^t$、$\gamma = 0.98$ 冻结在方差 $\frac{(1-\gamma)\sigma^2}{4\lambda^2} = 0.125$。如果把衰减放慢到 $\gamma = 0.995$，冻结方差会怎样？
2. **收敛很快的二次上，余弦与晚期衰减：** 在 `TinyLM`（$2{,}000$ 步）上，晚期线性衰减胜过余弦衰减，因为 `TinyLM` 需要那份额外的行进预算（$B_T = 5.4$ 对 $3.0$）。在一条 $20$ 步之内就已经到达噪声球的一维带噪声二次上，哪一种调度结束时更低？
3. **WSD 分支省下的计算：** 你希望在地平线 $T_1 = 1{,}000$、$T_2 = 2{,}000$ 和 $T_3 = 3{,}000$ 步上得到经过评估、已经冷却的检查点，每一段都以 $300$ 步线性冷却结束。三次分开的余弦运行一共需要多少训练步，一次带三个分支的 WSD 平台又需要多少？
:::

::: {.slide title="概念检查：冻结噪声、预热与 WSD 分支（答案）（Concept Check: Frozen Noise, Warmup, and WSD Branching (answers)）"}
[检查你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. 在 $\gamma = 0.995$ 时，$1 - \gamma = 0.005$（比 $0.02$ 小 $4\times$），因此渐近冻结方差**下降 $4\times$，降到 $\frac{0.005}{4 \times 0.04} = 0.03125$**。
2. **余弦衰减。** 一旦初始偏差 $e^{-2\lambda B_t}x_0^2$ 已经消失（$20$ 步之后），要紧的就只剩晚期的噪声阻尼，而余弦衰减在运行将近结束时，有多得多的步处在很小的学习率上。
3. 三次分开的余弦运行花费 $1{,}000 + 2{,}000 + 3{,}000 =$ **$6{,}000$ 步**；一次 WSD 平台走到第 $2{,}700$ 步，再加上第 $700, 1{,}700, 2{,}700$ 步处的三段 $300$ 步冷却分支，花费 $2{,}700 + 3 \times 300 =$ **$3{,}600$ 步（省下 $40\%$ 的计算）**。
:::
:::

::: {.slide title="小结：学习率调度、预热与 WSD（Summary: Learning-Rate Schedules, Warmup, and WSD）"}
[要点]{.kicker}

| 调度概念 | 数学形式 / 不变量（invariant） | 预算与终端行为 | 实用准则 |
| :--- | :--- | :--- | :--- |
| **偏差–噪声分解** | $\mathbb{E}[x_t^2] \approx e^{-2\lambda B_t}x_0^2 + \frac{\eta_t\sigma^2}{2\lambda}$ | 预算 $B_t = \sum_{s<t}\eta_s$ 擦掉起点；$\eta_T$ 设定噪声底 | 既需要大的 $B_T$，也需要慢的衰减（$R_s \gtrsim 1/\lambda$） |
| **指数衰减的危险** | $\eta_t = \eta_0\gamma^t,\quad R_s \approx \frac{\eta_s}{1-\gamma}$ | 一旦 $\eta_s \lesssim \frac{1-\gamma}{2\lambda}$，就把噪声冻结在 $\frac{(1-\gamma)\sigma^2}{4\lambda^2}$ | 避免没有下限、也没有多项式尾部（polynomial tail）的快速几何衰减（geometric decay） |
| **线性预热** | $\eta_t = \eta_0\min\!\left(1, \frac{t+1}{W}\right)$ | 防止 AdamW 下 $67\%$ 的第 1 步权重跳跃 | 在步数的 $W \sim 1\%\text{--}5\%$ 上爬升（始终 $\ge \frac{2}{1-\beta_1} = 20$） |
| **余弦衰减** | $\eta_t = \eta_T + \frac{\eta_0-\eta_T}{2}\left(1 + \cos\frac{\pi t}{T}\right)$ | 预算 $B_T = 0.5\,\eta_0 T$（当 $\eta_T = 0$） | 事先已知 $T$ 的固定地平线运行的标准做法 |
| **预热–平稳–衰减（WSD）** | 常数平台 $\eta_0$，然后线性或余弦冷却 | 预算 $B_T \approx 0.9\,\eta_0 T$；支持随时分支 | 分叉出 $10\text{--}20\%$ 的冷却分支（复制权重以及 $\mathbf{m}, \mathbf{v}$） |
:::
