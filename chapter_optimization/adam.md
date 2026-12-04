# Adam 与 AdamW（Adam and AdamW）
:label:`sec_adam`

在 :numref:`sec_test_models` 里，普通的小批量（minibatch）随机梯度下降（stochastic gradient descent, SGD）要在 `TinyLM` 上把损失（loss）降到大约 $2.1$ 奈特/字节（nats/byte），学习率（learning rate）得用 $\eta = 0.5$。Adam 用 $\eta = 3 \times 10^{-3}$，学习率小了一百多倍，却在同样的 $2{,}000$ 步里达到 $1.59$ 奈特/字节，下文将会测到这个数。为什么一个名义（nominal）学习率小一百倍的优化器（optimizer）训练得更快，又为什么它成了 Transformer 的通用默认？

:numref:`sec_momentum` 里的动量（momentum）沿时间对梯度（gradient）取平均，却仍然对每一个参数（parameter）使用同一个标量（scalar）步长（step size）。然而在深度网络（deep network）里，尤其是在 Transformer 里，梯度幅度（magnitude）在嵌入（embedding）、注意力（attention）投影（projection）、多层感知机（multilayer perceptron, MLP）的各层（layer）以及归一化（normalization）参数之间相差若干个数量级（order of magnitude）。**Adam**（自适应矩估计，*Adaptive Moment Estimation*，:citet:`Kingma.Ba.2014`）把动量与一种逐坐标（per-coordinate）的均方根（root-mean-square, RMS）梯度预条件子（preconditioner）合在一起；这种预条件子经由 **AdaGrad** :cite:`Duchi.Hazan.Singer.2011` 与 **RMSProp** :cite:`Tieleman.Hinton.2012` 发展而来。把每个坐标（coordinate）的更新（update）除以它自己历史上的梯度尺度（scale），学习率 $\eta$ 就成为参数空间（parameter space）里的直接步进长度（step length），而不再是原始梯度上的一个乘数。

同样的逐坐标除法，却会破坏标准的 $\ell_2$ 正则化（$\ell_2$ regularization）：把 $\frac{\lambda}{2}\|\mathbf{x}\|^2$ 加进损失，会按梯度尺度的倒数，重新缩放每个权重（weight）的衰减速率。:citet:`Loshchilov.Hutter.2019` 的办法，是把权重衰减（weight decay）从自适应（adaptive）预条件子里解耦出来，得到解耦权重衰减（decoupled weight decay），也就是 **AdamW**。本节从 AdaGrad 和 RMSProp 追溯到 Adam，在 `TinyLM` 上测量各坐标的梯度尺度，并把 Adam 与带动量的随机梯度下降相比较；推导 AdamW、它的权重衰减时间尺度（timescale）$\tau = 1/(\eta\lambda)$，以及平衡（equilibrium）范数（norm）；并说明哪些参数组（parameter group）必须豁免（exempt）权重衰减。

```{.python .input #adam}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #adam}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #adam-adam-and-adamw-1}
%%tab pytorch
import copy
import random
```

## 逐坐标自适应学习率（Per-Coordinate Adaptive Learning Rates）

### AdaGrad 与 RMSProp（AdaGrad and RMSProp）

在特征（feature）稀疏（sparse）或异质（heterogeneous）的模型（model）里（例如词元（token）嵌入：常见词元每个小批量都会出现，稀有词元只是偶尔出现），单一的全局学习率无法兼顾所有坐标。**AdaGrad** :cite:`Duchi.Hazan.Singer.2011` 逐元素（elementwise）累积平方梯度的运行和（running sum）$\mathbf{s}_t$，并把每个坐标的步按 $\sqrt{\mathbf{s}_t + \epsilon}$ 的倒数来缩放：

$$
\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2,
\qquad
\mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{s}_t + \epsilon}} \odot \mathbf{g}_t,
$$
:eqlabel:`eq_adagrad`

其中 $\mathbf{s}_0 = \mathbf{0}$，$\epsilon > 0$ 用来避免除以零。在与坐标轴对齐的山谷（valley）上，按每个坐标自己的梯度幅度来缩放，会自动抵消各个方向上的曲率（curvature）差异，相当于 :numref:`subsec_gd-preconditioning` 里对角（diagonal）预条件子的一种只用梯度的近似（:numref:`subsec_mdl-per-coordinate`）。

```{.python .input #adam-per-coordinate-learning-rates-1}
%%tab pytorch, jax
def adagrad_2d(x1, x2, s1, s2, f_grad, eta=2.0, eps=1e-6):
    g1, g2 = f_grad(x1, x2)
    s1, s2 = s1 + g1 ** 2, s2 + g2 ** 2
    x1 -= eta / math.sqrt(s1 + eps) * g1
    x2 -= eta / math.sqrt(s2 + eps) * g2
    return x1, x2, s1, s2

d2l.show_trace_2d(d2l.f_valley, d2l.train_2d(adagrad_2d, d2l.valley_grad))
```

因为 $\mathbf{s}_t$ 单调地、并且无界地累积平方梯度，在持续存在的随机梯度下，AdaGrad 的有效步长按 $O(t^{-1/2})$ 衰减，最终会让非凸（non-convex）的深度网络停滞下来。**RMSProp** :cite:`Tieleman.Hinton.2012` 用平方梯度的指数移动平均（exponential moving average, EMA）$\mathbf{v}_t$ 替换这个累积和，窗口（window）大约是 $\sim 1/(1-\beta_2)$ 步：

$$
\mathbf{v}_t = \beta_2\, \mathbf{v}_{t-1} + (1 - \beta_2)\, \mathbf{g}_t^2,
\qquad
\mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{v}_t + \epsilon}} \odot \mathbf{g}_t.
$$
:eqlabel:`eq_rmsprop`

*（注：按照优化里的通行记号，这里的 $\mathbf{v}_t$ 表示二阶矩（second moment）意义上的平方梯度平均，而不是 :numref:`sec_momentum` 里的速度向量（velocity vector）。）* 由于忘掉了久远的梯度，RMSProp 即使从中等的学习率 $\eta = 0.4$ 出发，也能维持一个不会消失的步长：

```{.python .input #adam-rmsprop-forgetting-on-purpose-1}
%%tab pytorch, jax
def rmsprop_2d(x1, x2, v1, v2, f_grad, eta=0.4, beta2=0.9, eps=1e-6):
    g1, g2 = f_grad(x1, x2)
    v1 = beta2 * v1 + (1 - beta2) * g1 ** 2
    v2 = beta2 * v2 + (1 - beta2) * g2 ** 2
    x1 -= eta / math.sqrt(v1 + eps) * g1
    x2 -= eta / math.sqrt(v2 + eps) * g2
    return x1, x2, v1, v2

d2l.show_trace_2d(d2l.f_valley, d2l.train_2d(rmsprop_2d, d2l.valley_grad))
```

注意 :eqref:`eq_rmsprop` 的两个性质：

1. **早期的步会被放大，此时还没有偏差校正（bias correction）：** 因为 $\mathbf{v}_0 = \mathbf{0}$，第一步有 $\mathbf{v}_1 = (1 - \beta_2)\mathbf{g}_1^2$，从而造成过大的初始跳跃，幅度为 $\eta/\sqrt{1-\beta_2}$，在 $\beta_2 = 0.9$ 时约等于 $3.16\,\eta$（在 $\beta_2 = 0.999$ 时为 $31.6\,\eta$）。
2. **归一化后的步进长度：** 只要某个坐标的梯度幅度大致稳定，$\sqrt{v_t} \approx |g_t|$，更新的幅度就约等于 $\eta$，不论 $|g_t|$ 变得多小。因此在极小值（minimum）附近，速率保持不变的自适应方法会在一个 $O(\eta)$ 的邻域（neighborhood）里振荡，直到调度（schedule）把 $\eta$ 衰减下去（:numref:`sec_scheduler`）。

### Adam 与偏差校正（Adam and Bias Correction）

**Adam** :cite:`Kingma.Ba.2014` 把一阶矩（first moment）（也就是动量，$\mathbf{m}_t$）的指数移动平均，与未中心化（uncentered）二阶矩（$\mathbf{v}_t$）的指数移动平均合在一起，并对两个估计量（estimator）都做精确的**偏差校正**。把 $\mathbf{v}_t = (1-\beta_2)\sum_{s=1}^t \beta_2^{t-s}\mathbf{g}_s^2$ 从 $\mathbf{v}_0 = \mathbf{0}$ 展开，权重之和是 $1 - \beta_2^t$，而不是 $1$。分别除以 $1 - \beta_1^t$ 和 $1 - \beta_2^t$，就得到无偏（unbiased）的矩估计量 $\hat{\mathbf{m}}_t$ 和 $\hat{\mathbf{v}}_t$：

$$
\begin{aligned}
\mathbf{m}_t &= \beta_1\, \mathbf{m}_{t-1} + (1 - \beta_1)\, \mathbf{g}_t,
\qquad &
\hat{\mathbf{m}}_t &= \frac{\mathbf{m}_t}{1 - \beta_1^t}, \\
\mathbf{v}_t &= \beta_2\, \mathbf{v}_{t-1} + (1 - \beta_2)\, \mathbf{g}_t^2,
\qquad &
\hat{\mathbf{v}}_t &= \frac{\mathbf{v}_t}{1 - \beta_2^t}.
\end{aligned}
$$
:eqlabel:`eq_adam-moments`

参数更新把偏差校正后的一阶矩除以该坐标的均方根尺度 $\sqrt{\hat{\mathbf{v}}_t}$：

$$
\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\, \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}.
$$
:eqlabel:`eq_adam-update`

标准默认值是 $\beta_1 = 0.9$、$\beta_2 = 0.999$（大语言模型（large language model）训练里则用 $\beta_2 = 0.95$ :cite:`brown2020language`），以及 $\epsilon = 10^{-8}$。在 $t = 1$ 时，$\hat{\mathbf{m}}_1 = \mathbf{g}_1$ 且 $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$，因此初始步恰好是 $-\eta\,\operatorname{sign}(\mathbf{g}_1)$。

更一般地，把目标函数（objective）的任一坐标乘上正常数 $c > 0$ 来重新缩放，会把 $\hat{m}_{t,i}$ 和 $\sqrt{\hat{v}_{t,i}}$ 都乘上 $c$，二者之比在 $\epsilon \to 0$ 时保持不变（invariant）。因此，**在 Adam 下，$\eta$ 指定的是参数空间里逐坐标的直接步进长度**：梯度符号（sign）始终一致的坐标每步大约移动 $\eta$，而由零均值（zero-mean）噪声（noise）主导的坐标每步大约移动 $\eta\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23\,\eta$。

```{.python .input #adam-adam-on-the-valley-1}
%%tab pytorch, jax
def adam_2d(x1, x2, s1, s2, f_grad, eta=0.4, beta1=0.9, beta2=0.999,
            eps=1e-8):
    def update(x, g, state):  # state: (m, v, t), 0 before the first step
        m, v, t = state if state else (0, 0, 0)
        m, v = beta1 * m + (1 - beta1) * g, beta2 * v + (1 - beta2) * g ** 2
        m_hat, v_hat = m / (1 - beta1 ** (t + 1)), v / (1 - beta2 ** (t + 1))
        return x - eta * m_hat / (math.sqrt(v_hat) + eps), (m, v, t + 1)
    g1, g2 = f_grad(x1, x2)
    (x1, s1), (x2, s2) = update(x1, g1, s1), update(x2, g2, s2)
    return x1, x2, s1, s2

path = d2l.train_2d(adam_2d, d2l.valley_grad, steps=200, beta2=0.999)
d2l.show_trace_2d(d2l.f_valley, path)
```

从零实现 Adam，需要为每个参数张量（tensor）维护步计数器 $t$，以及两个缓冲区（buffer）$(\mathbf{m}, \mathbf{v})$：

```{.python .input #adam-adam-both-moments-debiased-1}
%%tab pytorch
class Adam(torch.optim.Optimizer):
    """Adam from scratch: steps scaled by two debiased moving averages."""
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(params, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            (beta1, beta2), lr, eps = group['betas'], group['lr'], group['eps']
            for p in group['params']:
                if p.grad is None:  # A parameter that received no gradient
                    continue
                state = self.state[p]
                if not state:  # First step: t = 0 and m = v = 0
                    state.update(t=0, m=torch.zeros_like(p),
                                 v=torch.zeros_like(p))
                state['t'] += 1
                t, m, v = state['t'], state['m'], state['v']
                m.mul_(beta1).add_(p.grad, alpha=1 - beta1)
                v.mul_(beta2).add_(p.grad ** 2, alpha=1 - beta2)
                m_hat, v_hat = m / (1 - beta1 ** t), v / (1 - beta2 ** t)
                p.sub_(lr * m_hat / (v_hat.sqrt() + eps))
```

```{.python .input #adam-adam-both-moments-debiased-1}
%%tab jax
def scale_by_adam(b1=0.9, b2=0.999, eps=1e-8):
    """Adam's direction m_hat / (sqrt(v_hat) + eps), from scratch."""
    def init(params):
        zeros = jax.tree.map(jnp.zeros_like, params)
        return dict(t=jnp.zeros((), jnp.int32), m=zeros, v=zeros)

    def update(grads, state, params=None):
        t = state['t'] + 1
        m = jax.tree.map(lambda m, g: b1 * m + (1 - b1) * g,
                         state['m'], grads)
        v = jax.tree.map(lambda v, g: b2 * v + (1 - b2) * g ** 2,
                         state['v'], grads)
        def direction(m, v):
            return m / (1 - b1 ** t) / (jnp.sqrt(v / (1 - b2 ** t)) + eps)
        return jax.tree.map(direction, m, v), dict(t=t, m=m, v=v)
    return optax.GradientTransformation(init, update)

def adam(learning_rate):
    return optax.chain(scale_by_adam(), optax.scale(-learning_rate))
```

## 在语言模型上的 Adam（Adam on a Language Model）

### `TinyLM` 上的梯度尺度，以及与随机梯度下降的比较（Gradient Scales and Comparison with SGD on `TinyLM`）
:label:`subsec_adam-where-wins`

为什么逐坐标缩放对 Transformer 如此关键？为了测量 `TinyLM`（:numref:`subsec_tinylm`）各处的梯度尺度，我们先载入 `WikiText103` 数据集（dataset）（$b = 64$，窗口长度 $64$）：

```{.python .input #adam-adam-from-scratch-1}
%%tab pytorch, jax
data = d2l.WikiText103(batch_size=64, num_steps=64)
```

接下来定义 `gradients(model, data)`，在 $10$ 个小批量上计算每个参数张量的均方根梯度；定义 `snapshot(model)`，用来克隆（clone）参数值；并准备一个初始的 `TinyLM` 实例（instance），优化器用 Adam（$\eta = 3 \times 10^{-3}$）：

```{.python .input #adam-gradient-scales-in-a-network-1}
%%tab pytorch
def gradients(model, data, num_batches=10):
    """RMS over num_batches minibatches of each parameter's gradient."""
    device = d2l.try_gpu()
    sq = {name: 0 for name, _ in model.named_parameters()}
    for _, (X, Y) in zip(range(num_batches), data.train_dataloader()):
        model.zero_grad()
        loss = F.cross_entropy(model(X.to(device)).flatten(0, 1),
                               Y.to(device).flatten())
        loss.backward()
        for name, p in model.named_parameters():
            sq[name] += p.grad ** 2 / num_batches
    return {name: v.sqrt() for name, v in sq.items()}

def snapshot(model):
    return {name: p.detach().clone() for name, p in model.named_parameters()}

model = d2l.TinyLM(len(data.vocab)).to(d2l.try_gpu())
optimizer = torch.optim.Adam(model.parameters(), lr=3e-3)
```

```{.python .input #adam-gradient-scales-in-a-network-1}
%%tab jax
def flat(state):  # {'blks.0.qkv.kernel': array, ...}
    return {'.'.join(map(str, path)): v[...]
            for path, v in nnx.to_flat_state(state)}

@nnx.jit
def gradient(model, X, Y):
    loss = lambda model: optax.softmax_cross_entropy_with_integer_labels(
        model(X), Y).mean()
    return nnx.grad(loss)(model)

def gradients(model, data, num_batches=10):
    """RMS over num_batches minibatches of each parameter's gradient."""
    sq = {}
    for _, (X, Y) in zip(range(num_batches), data.train_dataloader()):
        for name, g in flat(gradient(model, jnp.asarray(X),
                                     jnp.asarray(Y))).items():
            sq[name] = sq.get(name, 0) + g ** 2 / num_batches
    return {name: jnp.sqrt(v) for name, v in sq.items()}

def snapshot(model):
    return flat(nnx.state(model, nnx.Param))

model = d2l.TinyLM(len(data.vocab), rngs=nnx.Rngs(d2l.get_seed()))
optimizer = nnx.Optimizer(model, optax.adam(3e-3), wrt=nnx.Param)
```

借助 `rms_by_kind` 把张量分成 $8$ 类功能参数，比较它们在第 $0$ 步和第 $500$ 步的均方根梯度幅度，以及归一化后的 Adam 步进长度 $\|\Delta\mathbf{x}\|_{\text{RMS}} / \eta$：

```{.python .input #adam-gradient-scales-in-a-network-2}
%%tab pytorch, jax
KINDS = ['token_emb', 'pos_emb', 'qkv', 'proj', 'mlp', 'head']

def rms_by_kind(tensors):
    """RMS of the entries of each kind of parameter, from {name: tensor}."""
    sums, counts = {}, {}
    for name, t in tensors.items():
        kind = (('LayerNorm' if 'norm' in name else 'biases')
                if len(t.shape) == 1 else
                next(k for k in KINDS if k in name))
        sums[kind] = sums.get(kind, 0) + float((t ** 2).sum())
        counts[kind] = counts.get(kind, 0) + math.prod(t.shape)
    return {kind: math.sqrt(sums[kind] / counts[kind]) for kind in sums}

grad_init = rms_by_kind(gradients(model, data))
d2l.train_steps(model, data, optimizer, num_steps=500)
grad_500 = rms_by_kind(gradients(model, data))
before = snapshot(model)
d2l.train_steps(model, data, optimizer, num_steps=1)
after = snapshot(model)
step = rms_by_kind({name: (before[name] - after[name]) / 3e-3
                    for name in before})
print(f'{"":<11}{"RMS gradient at step 0":>24}{"at step 500":>13}'
      f'{"Adam step / lr":>16}')
for kind in KINDS + ['LayerNorm', 'biases']:
    print(f'{kind:<11}{grad_init[kind]:>24.1e}{grad_500[kind]:>13.1e}'
          f'{step[kind]:>16.2f}')
ratio = lambda column: max(column.values()) / min(column.values())
print(f'{"max / min":<11}{ratio(grad_init):>24.0f}{ratio(grad_500):>13.0f}'
      f'{ratio(step):>16.1f}')
```

原始梯度的幅度在初始化（initialization）时跨过 **$40\times$ 的范围**（从词元嵌入上的 $\sim 2 \times 10^{-4}$ 到偏置（bias）上的 $\sim 7 \times 10^{-3}$），在第 $500$ 步时跨过 **$15\times$ 的范围**。在随机梯度下降下，单一的标量学习率会让梯度最大的那些组（偏置、层归一化（layer normalization, LayerNorm）、输出头（output head））比嵌入快 $15\text{--}40\times$；在 Adam 下，全部八个参数组的归一化步长落在一条窄的 $2\times$ 带里（$0.1\eta\text{--}0.3\eta$，接近纯噪声比值 $\sqrt{(1-\beta_1)/(1+\beta_1)} \approx 0.23$）。

因为 `TinyLM` 里的梯度尺度大约在 $10^{-4}\text{--}10^{-2}$，而 Adam 的指数移动平均里含有 $(1-\beta_1) = 0.1$，所以 $\eta \sim 3 \times 10^{-3}$ 的 Adam 所产生的参数步，在幅度上与动量 $0.9$、$\eta \sim 0.3$ 的随机梯度下降相当。为了在 $3$ 个共享的随机种子（seed）上比较两种优化器，我们先准备模型与优化器的闭包（closure）`make_lm`、`make_sgd` 和 `make_adam`：

```{.python .input #adam-comparison-on-the-language-model-1}
%%tab pytorch
make_lm = lambda: d2l.TinyLM(len(data.vocab))
make_sgd = lambda model, lr: torch.optim.SGD(model.parameters(), lr,
                                             momentum=0.9)
make_adam = lambda model, lr: torch.optim.Adam(model.parameters(), lr)
seeds = [random.getrandbits(31) for _ in range(3)]
```

```{.python .input #adam-comparison-on-the-language-model-1}
%%tab jax
make_lm = lambda rngs: d2l.TinyLM(len(data.vocab), rngs=rngs)
make_sgd = lambda lr: optax.sgd(lr, momentum=0.9)
make_adam = optax.adam
seeds = [d2l.get_seed() for _ in range(3)]
```

然后，每个随机种子都从相同的初始权重出发，扫描（sweep）带动量的随机梯度下降在 $\eta \in \{0.1, 0.3, 0.5, 1.0\}$ 上的结果，以及 Adam 在 $\eta \in \{3 \times 10^{-4}, 10^{-3}, 3 \times 10^{-3}, 10^{-2}, 3 \times 10^{-2}\}$ 上的结果：

```{.python .input #adam-the-race-on-the-language-model-2}
%%tab pytorch, jax
def sweep(make_optimizer, lrs):
    """Loss curves of one run per learning rate and seed, printing the final
    losses; the runs of one seed start from the same initialization."""
    runs = [d2l.lr_sweep(make_lm, make_optimizer, data, lrs, seed,
                         verbose=False)[0] for seed in seeds]
    for lr in lrs:
        print(f'  lr {lr:<7g}', *(f'{d2l.final_loss(run[lr]):6.3f}'
                                  for run in runs))
    return {lr: [run[lr] for run in runs] for lr in lrs}

print('final loss of three runs, SGD with momentum')
sgd_lm = sweep(make_sgd, [0.1, 0.3, 0.5, 1.0])
print('Adam')
adam_lm = sweep(make_adam, [3e-4, 1e-3, 3e-3, 1e-2, 3e-2])
```

在每个优化器各自最好的学习率（`best_rate`）上做汇总，比较可用的学习率范围（距最优（optimum）在 $0.15$ 奈特以内）、到达 $1.8$ 奈特所需的步数、单步损失的最大尖峰（spike），以及平滑后的损失轨迹（trajectory）：

```{.python .input #adam-the-race-on-the-language-model-3}
%%tab pytorch, jax
def best_rate(curves):
    """The lr with the lowest mean final loss, and each lr's mean."""
    mean = {lr: sum(map(d2l.final_loss, runs)) / len(runs)
            for lr, runs in curves.items()}
    return min(mean, key=mean.get), mean

print(f'{"":6}{"best lr":>8}{"final loss":>17}   {"within 0.15 nats":<18}'
      f'{"steps to 1.8":<16}largest one-step rise')
for name, curves in [('SGD', sgd_lm), ('Adam', adam_lm)]:
    best, mean = best_rate(curves)
    runs = curves[best]
    finals = [d2l.final_loss(run) for run in runs]
    usable = [f'{lr:g}' for lr in curves if mean[lr] <= mean[best] + 0.15]
    steps = ' '.join(str(d2l.steps_to_reach(run, 1.8)) for run in runs)
    rises = ' '.join(f'{max(b - a for a, b in zip(run, run[1:])):.2f}'
                     for run in runs)
    print(f'{name:<6}{best:>8g}{min(finals):>8.3f} to {max(finals):.3f}   '
          f'{" ".join(usable):<18}{steps:<16}{rises}')
best_sgd, best_adam = best_rate(sgd_lm)[0], best_rate(adam_lm)[0]
d2l.plot(list(range(0, 2000, 25)),
         [d2l.smooth(sgd_lm[best_sgd][0]),
          d2l.smooth(adam_lm[best_adam][0])],
         'step', 'training loss',
         legend=[f'SGD + momentum, lr {best_sgd:g}',
                 f'Adam, lr {best_adam:g}'])
```

在 `TinyLM` 上，Adam 到达目标损失 $1.8$ 奈特所用的步数，差不多只有带动量的随机梯度下降的一半（$650\text{--}800$ 对 $1{,}100\text{--}1{,}500$），最终损失也更低，可用学习率窗口有 $10\times$（从 $10^{-3}$ 到 $10^{-2}$），并且即便在 $\eta = 3 \times 10^{-2}$ 时仍然保持有限，因为它归一化后的更新长度以 $\eta$ 为上界。随机梯度下降最好的学习率 $\eta = 0.3$，离发散（divergence）只差网格上的一格：它最坏的单步损失尖峰是 Adam 的数倍，而在 $\eta = 0.5$ 时大多数运行发散到 `inf`。在使用子词（subword）词表（vocabulary）的更大 Transformer 上，由于块一级的海森矩阵（Hessian）异质性 :cite:`Zhang.Chen.Ding.ea.2024`，以及词元频率的重尾（heavy-tailed） :cite:`Kunstner.Chen.Lavington.ea.2023,Kunstner.Yadav.Milligan.ea.2024`，这个差距还会进一步拉大。

:begin_tab:`pytorch`
在这一次运行里，有一次尖峰把随机梯度下降的某个随机种子打退得太远，使它始终达不到 $1.8$。
:end_tab:

### $\epsilon$ 的作用与二阶矩估计的限度（Role of $\epsilon$ and Limits of the Second-Moment Estimate）
:label:`subsec_adam-variance-estimate`

在 :eqref:`eq_adam-update` 里，$\epsilon$ 把逐坐标有效学习率的上限封在 $\eta / \epsilon$；在 $\epsilon \gg \sqrt{\hat{v}_{t,i}}$ 的极限下，Adam 退化为步长 $(1-\beta_1)\eta/\epsilon$ 的、带动量的随机梯度下降。反过来，当 $\beta_2$ 太小时，短记忆的二阶矩估计会把频繁出现的小梯度看得比偶尔出现、方向相反的大梯度更重。:citet:`Reddi.Kale.Kumar.2019` 用这个现象构造了一个合成（synthetic）的周期（periodic）凸（convex）反例（counterexample）（$+4, -1, -1$），$\beta_2$ 较小的 Adam 在上面不能收敛（converge）（:numref:`subsec_mdl-adam-counterexample`；练习 :exref:`ex_adam-two-repairs-variance-estimate`）。实践中，把 $\beta_2$ 保持在 $[0.95, 0.999]$ 就能避免这种病态，而不必使用单调的运行最大值（AMSGrad）。

## 解耦权重衰减（AdamW）（Decoupled Weight Decay (AdamW)）
:label:`sec_adamw`

### 耦合的 $\ell_2$ 正则化与解耦权重衰减（Coupled $\ell_2$ Regularization vs. Decoupled Weight Decay）

在普通的随机梯度下降下（:numref:`sec_weight_decay`），把 $\ell_2$ 惩罚（penalty）$\frac{\lambda}{2}\|\mathbf{x}\|^2$ 加进目标函数，就是在梯度上加上 $\lambda\mathbf{x}_t$。这在数学上等同于每一步之前把权重乘以 $(1 - \eta\lambda)$ 来收缩：

$$
\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,(\mathbf{g}_t + \lambda \mathbf{x}_t)
= (1 - \eta\lambda)\,\mathbf{x}_t - \eta\,\mathbf{g}_t.
$$
:eqlabel:`eq_l2-is-decay`

然而，一旦把带惩罚的梯度 $\mathbf{g}_t + \lambda\mathbf{x}_t$ 送进 Adam，惩罚项就会被该坐标的预条件子 $\sqrt{\hat{v}_{t,i}} + \epsilon$ 除掉：

$$
\underbrace{\frac{\eta\,\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}\; x_{t,i}}_{\textrm{coupled $\ell_2$ penalty in Adam}}
\qquad \textrm{versus} \qquad
\underbrace{\eta\,\lambda\; x_{t,i}\vphantom{\frac{\eta}{\sqrt{\hat{v}_{t,i}}}}}_{\textrm{decoupled weight decay}}.
$$
:eqlabel:`eq_coupled-decay`

在耦合的 $\ell_2$ 正则化下，损失梯度较小的权重，其衰减的剧烈程度最多可以比损失梯度较大的权重高出 $10^3\times$；或者，当 $\lambda|x_{t,i}|$ 压过损失梯度时，Adam 会按惩罚自身的幅度把它归一化，并以每步 $\eta$ 的速度把该权重推向零，直到 $\lambda|x| \sim |g_{\text{loss}}|$。

:citet:`Loshchilov.Hutter.2019` 提出的 **AdamW**，把权重衰减从自适应梯度步里解耦出来：

$$
\mathbf{x}_{t+1} = (1 - \eta\lambda)\,\mathbf{x}_t
- \eta\, \frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon},
$$
:eqlabel:`eq_adamw`

其中 $\hat{\mathbf{m}}_t$ 和 $\hat{\mathbf{v}}_t$ 只由数据损失的梯度 $\mathbf{g}_t$ 算出。

```{.python .input #adamw-adamw-from-scratch-1}
%%tab pytorch
class AdamW(torch.optim.Adam):
    """Adam with decoupled weight decay: shrink the weights, then step."""
    def __init__(self, params, lr=1e-3, weight_decay=0.01):
        super().__init__(params, lr)  # Adam's own weight_decay stays 0
        self.weight_decay = weight_decay

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            for p in group['params']:
                if p.grad is not None:
                    p.mul_(1 - group['lr'] * self.weight_decay)
        super().step()
```

```{.python .input #adamw-adamw-from-scratch-1}
%%tab jax
def adamw(learning_rate, weight_decay):
    return optax.chain(optax.scale_by_adam(),
                       optax.add_decayed_weights(weight_decay),
                       optax.scale(-learning_rate))
```

为了在 `TinyLM` 上比较无衰减、耦合的 `Adam + l2` 以及解耦的 `AdamW`，我们先定义 `matrix_rms`，用来测量二维、且不属于嵌入的权重矩阵的逐条目（entrywise）均方根，再定义 `train_tracked`，每 $250$ 步同时记下逐步损失和矩阵均方根：

```{.python .input #adamw-coupled-and-decoupled-decay-compared-2}
%%tab pytorch
def matrix_rms(model):
    """RMS of the entries of the weight matrices, embeddings excluded."""
    W = torch.cat([p.detach().flatten() for name, p in model.named_parameters()
                   if p.ndim == 2 and 'emb' not in name])
    return float(W.square().mean().sqrt())

def train_tracked(make_optimizer, data, seed, num_steps, every=250):
    """Train TinyLM from seed with make_optimizer(params); return the losses,
    the matrix RMS at the start and every `every` steps, and the model."""
    torch.manual_seed(seed)
    model = d2l.TinyLM(len(data.vocab))
    optimizer = make_optimizer(model.parameters())
    losses, rms = [], [matrix_rms(model)]
    for _ in range(num_steps // every):
        losses += d2l.train_steps(model, data, optimizer, every)
        rms.append(matrix_rms(model))
    return losses, rms, model
```

```{.python .input #adamw-coupled-and-decoupled-decay-compared-2}
%%tab jax
def matrix_rms(model):
    """RMS of the entries of the weight matrices, embeddings excluded."""
    leaves = jax.tree_util.tree_leaves_with_path(nnx.state(model, nnx.Param))
    W = jnp.concatenate([p.ravel() for path, p in leaves
                         if p.ndim == 2 and 'emb' not in str(path)])
    return float(jnp.sqrt((W ** 2).mean()))

def train_tracked(tx, data, seed, num_steps, every=250):
    """Train TinyLM from seed with the optax transformation tx; return the
    losses, the matrix RMS at the start and every `every` steps, the model."""
    model = d2l.TinyLM(len(data.vocab), rngs=nnx.Rngs(seed))
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    losses, rms = [], [matrix_rms(model)]
    for _ in range(num_steps // every):
        losses += d2l.train_steps(model, data, optimizer, every)
        rms.append(matrix_rms(model))
    return losses, rms, model
```

三种配置都从一个共享的随机种子出发，在 $\eta = 3 \times 10^{-3}$、$\lambda = 0.1$ 下各跑 $1{,}000$ 步。耦合的 $\ell_2$ 惩罚与解耦权重衰减之间的差别由此变得非常鲜明：

```{.python .input #adamw-one-number-two-meanings}
%%tab pytorch
seed = random.getrandbits(31)
curves = {}
for name, make_optimizer in [
        ('no decay', lambda params: torch.optim.Adam(params, 3e-3)),
        ('Adam + ℓ2', lambda params: torch.optim.Adam(params, 3e-3,
                                                       weight_decay=0.1)),
        ('AdamW', lambda params: torch.optim.AdamW(params, 3e-3,
                                                    weight_decay=0.1))]:
    curves[name], rms, _ = train_tracked(make_optimizer, data, seed, 1000)
    print(f'{name:<10} final loss {d2l.final_loss(curves[name]):.3f}, RMS of '
          f'the weight matrices {rms[0]:.4f} -> {rms[-1]:.4f}')
d2l.plot(list(range(0, 1000, 25)), [d2l.smooth(c) for c in curves.values()],
         'step', 'training loss', legend=list(curves))
```

```{.python .input #adamw-one-number-two-meanings}
%%tab jax
def coupled(lr, wd):  # The penalty's gradient enters Adam's moments
    return optax.chain(optax.add_decayed_weights(wd), optax.adam(lr))

seed = d2l.get_seed()
curves = {}
for name, tx in [('no decay', optax.adam(3e-3)),
                 ('Adam + ℓ2', coupled(3e-3, 0.1)),
                 ('AdamW', optax.adamw(3e-3, weight_decay=0.1))]:
    curves[name], rms, _ = train_tracked(tx, data, seed, 1000)
    print(f'{name:<10} final loss {d2l.final_loss(curves[name]):.3f}, RMS of '
          f'the weight matrices {rms[0]:.4f} -> {rms[-1]:.4f}')
d2l.plot(list(range(0, 1000, 25)), [d2l.smooth(c) for c in curves.values()],
         'step', 'training loss', legend=list(curves))
```

$\lambda = 0.1$ 的耦合 `Adam + l2` 把隐藏权重矩阵从初始均方根 $0.045$ 塌缩到 $< 0.003$，网络的表示（representation）被毁掉，损失停在一元（unigram）字节频率的熵（entropy）上（$\sim 3.2$ 奈特/字节）。解耦的 `AdamW` 则与未正则化的基线（baseline）一起顺利训练，同时把权重的增长限制住。

### 衰减的时间尺度与平衡范数（The Timescale of Decay and Equilibrium Norm）
:label:`subsec_wd-at-scale`

把 Adam 归一化后的更新方向写成 $\mathbf{u}_t = \hat{\mathbf{m}}_t / (\sqrt{\hat{\mathbf{v}}_t} + \epsilon)$，再把 :eqref:`eq_adamw` 沿 $t$ 步展开，就得到

$$
\mathbf{x}_t = (1 - \eta\lambda)^t\, \mathbf{x}_0
- \eta \sum_{s=0}^{t-1} (1 - \eta\lambda)^{t-1-s}\, \mathbf{u}_s.
$$
:eqlabel:`eq_adamw-unrolled`

因此，AdamW 把参数 $\mathbf{x}_t$ 表示成过去各次更新的指数加权移动平均（exponentially weighted moving average），衰减因子（decay factor）是 $1 - \eta\lambda \approx e^{-\eta\lambda}$，特征**衰减时间尺度**为

$$\tau = \frac{1}{\eta\lambda}$$

步 :cite:`Wang.Aitchison.2025`。在 $\eta = 3 \times 10^{-3}$、$\lambda = 0.1$ 时，衰减时间尺度是 $\tau = 1 / 0.0003 \approx 3{,}333$ 步。在一次 $T$ 步的运行里，权重衰减作用所跨越的时间尺度个数是 $T / \tau = T\eta\lambda$。

当运行长于 $\tau = 1/(\eta\lambda)$ 时，初始权重会衰减掉，每个坐标 $x_{t,i}$ 达到一个随机的**平衡范数**：每步的收缩 $\eta\lambda x_{t,i}$ 与归一化更新 $-\eta n_{t,i}$ 的注入相平衡（其中 $n_{t,i} = g_{t,i}/\sqrt{\hat{v}_{t,i}}$，单位均方 $\sigma^2 \approx 1$）。所用的方差（variance）递推与随机梯度下降的噪声球（noise ball）（:numref:`sec_sgd`）完全相同，只是用 $\lambda_{\text{decay}}$ 替换曲率：

$$
\begin{aligned}
\mathbb{E}\big[x_{t+1}^2\big] &= (1 - \eta\lambda)^2\, \mathbb{E}\big[x_t^2\big] + \eta^2 \sigma^2 \\
\Longrightarrow \quad \mathbb{E}\big[x_\infty^2\big] &\approx \frac{\eta\, \sigma^2}{2\lambda} \approx \frac{\eta}{2\lambda}.
\end{aligned}
$$
:eqlabel:`eq_adamw-equilibrium`

把权重的均方根幅度稳定在 $\text{RMS}(\mathbf{x}_\infty) \propto \sqrt{\eta / (2\lambda)}$，也就把归一化权重矩阵的**相对角更新率**（relative angular update rate）稳定在 $\eta / \text{RMS}(\mathbf{x}_\infty) \propto \sqrt{2\eta\lambda}$（*旋转平衡*（rotational equilibrium），:citet:`Kosson.Messmer.Jaggi.2024`），从而避免未正则化的权重不受控制地按 $\sqrt{t}$ 做随机游走（random walk）式增长；否则在很长的预训练（pretraining）里，有效的角步长会按 $1/\sqrt{t}$ 衰减 :cite:`DAngelo.Andriushchenko.Varre.ea.2024`。扫描 $\eta$ 时，把每步收缩 $s = \eta\lambda$（因而时间尺度 $\tau = 1/s$）固定住，就把学习率的搜索与衰减时间尺度解耦开来 :cite:`Loshchilov.Hutter.2019,Wang.Aitchison.2025,Bergsma.Dey.Gosal.ea.2025b`。

### 免于权重衰减的参数与优化器状态的内存（Parameters Exempt from Weight Decay and Optimizer State Memory）
:label:`subsec_adamw-what-not-to-decay`

标准的 Transformer 配方（recipe）把解耦权重衰减用在权重矩阵上，并豁免偏置和归一化参数。OLMo 2 还额外豁免嵌入表，这里也采用这一选择。于是衰减**只加在二维的内部投影矩阵上**（占 `TinyLM` 的 $90\%$），另外两组参数被豁免（$\lambda = 0$）：

1. **一维偏置，以及 LayerNorm 与均方根归一化（root mean square normalization, RMSNorm）的增益（gain）、偏移（shift）向量：** 归一化的尺度从 $1$ 附近出发，直接控制特征的方差；把它们向零衰减，扭曲的是层的激活（activation），而不是在调节角更新的快慢。
2. **词元嵌入表与位置嵌入（positional embedding）表（OLMo 2 的豁免）：** 词元嵌入的一行，只有在该词元出现在小批量里时才收到梯度，而解耦的衰减却每一步都收缩每一行。稀有词元的表示因此塌缩，下游（downstream）LayerNorm 的梯度被抬高 :cite:`OLMo.2025`。

```{.python .input #adamw-what-not-to-decay-1}
%%tab pytorch
model = d2l.TinyLM(len(data.vocab))
decay = [p for name, p in model.named_parameters()
         if p.ndim == 2 and 'emb' not in name]
no_decay = [p for name, p in model.named_parameters()
            if p.ndim != 2 or 'emb' in name]
optimizer = torch.optim.AdamW([
    {'params': decay, 'weight_decay': 0.1},
    {'params': no_decay, 'weight_decay': 0.0}], lr=3e-3)
n_decay = sum(p.numel() for p in decay)
n = n_decay + sum(p.numel() for p in no_decay)
print(f'decayed: {n_decay} of {n} parameters')
```

```{.python .input #adamw-what-not-to-decay-1}
%%tab jax
model = d2l.TinyLM(len(data.vocab), rngs=nnx.Rngs(0))

def decay_mask(params):  # True for the matrices, False for the rest
    return jax.tree_util.tree_map_with_path(
        lambda path, p: p.ndim == 2 and 'emb' not in str(path), params)

optimizer = nnx.Optimizer(
    model, optax.adamw(3e-3, weight_decay=0.1, mask=decay_mask),
    wrt=nnx.Param)
params = nnx.state(model, nnx.Param)
n_decay = sum(int(p.size) for p, m in zip(
    jax.tree.leaves(params), jax.tree.leaves(decay_mask(params))) if m)
n = sum(int(p.size) for p in jax.tree.leaves(params))
print(f'decayed: {n_decay} of {n} parameters')
```

### 优化器状态内存（Optimizer State Memory）
:label:`subsec_adamw-memory`

最后，为每个参数维护 $(\mathbf{m}_t, \mathbf{v}_t)$ 这两个缓冲区，会使静态的参数内存占用（memory footprint）翻倍。在 32 位浮点（floating point）下（每个标量 $4$ 字节），每个可训练参数需要 **$16$ 字节**的设备内存（device memory）：参数 $\mathbf{x}$ 占 $4$ 字节，梯度 $\mathbf{g}$ 占 $4$ 字节，AdamW 状态 $(\mathbf{m}, \mathbf{v})$ 占 $8$ 字节（:numref:`sec_memory_precision`）。对一个有 $10^9$ 个参数的模型，光是优化器状态，在存下任何激活之前就要占 $8\text{ GB}$。冻结（freeze）参数（把它们留在优化器之外），或者对 $(\mathbf{m}, \mathbf{v})$ 做量化（quantization）或分解（factoring），就能直接去掉或压缩这每参数 $8$ 字节的开销（overhead）。

AdamW 对每个权重条目独立地做归一化，而二维权重矩阵是作用在激活向量上的线性算子（linear operator）。:numref:`sec_muon` 要问的是：把每张二维权重矩阵的更新当作一个整体算子来归一化，而不是逐条目来做，是否还能更好。

## 小结

**AdaGrad** 按累积平方梯度之根的倒数来缩放每个坐标，**RMSProp** 用泄漏（leaky）的指数移动平均 $\mathbf{v}_t$ 替换那个无界的和，**Adam** 再加上一阶矩动量 $\mathbf{m}_t$，以及偏差校正 $1 - \beta_1^t$ 和 $1 - \beta_2^t$。把 $\hat{\mathbf{m}}_t$ 除以 $\sqrt{\hat{\mathbf{v}}_t}$，Adam 就对梯度的对角重新缩放保持不变，使 $\eta$ 成为参数空间里逐坐标的直接步进长度，并把原始梯度相差 $15\text{--}40\times$ 的那些 Transformer 参数组的更新幅度拉平。**AdamW** 把权重衰减 $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\hat{\mathbf{m}}_t/(\sqrt{\hat{\mathbf{v}}_t}+\epsilon)$ 从自适应预条件子里解耦出来，从而得到统一的衰减时间尺度 $\tau = 1/(\eta\lambda)$、与 $\sqrt{\eta/(2\lambda)}$ 成正比的平衡权重均方根，以及与 $\sqrt{2\eta\lambda}$ 成正比的稳定相对角步。标准配方只衰减二维权重矩阵，并豁免一维偏置和归一化参数（按照 OLMo 2，还豁免嵌入表）；在 `float32` 中，$(\mathbf{m}_t, \mathbf{v}_t)$ 占每个可训练参数 $16$ 字节里的 $8$ 字节。

## 练习

1. [code] **坐标旋转与对角尺度不变性（scale invariance）。**
    1. 用 `d2l.f_valley` 上的 `adam_2d` 验证：把目标函数乘上 $c > 0$ 重新缩放时（要求 $c \gg \epsilon$），Adam 保持不变；把 $\lambda_2$ 从 $4$ 改成 $400$ 时，Adam 也保持不变。
    1. 用 $f(\mathbf{x}) = 0.05(x_1 + x_2)^2 + (x_1 - x_2)^2$ 把山谷旋转 $45^\circ$。在未旋转和旋转后的山谷上（以及 $\lambda_2 = 400$ 时），以 $\eta = 0.4$ 把 `adagrad_2d`、`rmsprop_2d` 和 `adam_2d` 各跑 $2{,}000$ 步，并解释：为什么把特征基（eigenbasis）旋离坐标轴，会让对角预条件子重新面临病态条件（ill-conditioning）。
   :exlabel:`ex_adam-rotation`

1. [code] **恒定速率下的极限环（limit cycle）与 AMSGrad。** ●
    1. 证明：若在 $f(x) = \frac{\lambda}{2}x^2$ 上，Adam 的一个一维坐标按 $x_t = (-1)^t a$ 交替，则其振幅（amplitude）为 $a = \frac{1-\beta_1}{1+\beta_1}\frac{\eta}{2}$，与 $\lambda$ 无关。
    1. 在 `f_valley` 上把 `adam_2d` 跑 $20{,}000$ 步，并解释：为什么在 $\hat{v}_t$ 仍记得初始梯度时，迭代（iterate）会靠近原点到 $10^{-40}$ 以内，而一旦 $\hat{v}_t$ 衰减到动量的稳定性阈值以下就被弹出。验证：把 $\hat{v}_t$ 换成 $\max_{s \le t} \hat{v}_s$（AMSGrad），就可以防止这次弹出。
   :exlabel:`ex_adam-constant-rate`

1. [extended] **常见词元、稀有词元，以及分组学习率。**
    1. 按照 :citet:`Kunstner.Yadav.Milligan.ea.2024`，把 `WikiText103` 的 $256$ 个字节值分成常见（$\ge 0.1\%$）词元和稀有（$< 0.1\%$）词元，并在调好的带动量随机梯度下降、Adam，以及带动量的符号下降（sign descent）（$\eta\,\operatorname{sign}(\mathbf{m}_t)$）下，比较每一组的验证损失（validation loss）。
       :exlabel:`ex_adam-frequent-and-rare-tokens`
    1. 在带动量的随机梯度下降下，给 `TinyLM` 的三组参数（嵌入、二维矩阵、一维向量）分别指定学习率，并测量：分组的缩放相对于逐坐标的缩放，能补上随机梯度下降与 Adam 之间差距的多少。
       :exlabel:`ex_adam-per-group-learning-rates`

1. [code] **对抗（adversarial）的周期梯度，以及二阶矩的修补。** 在 $x \in [-1, 1]$ 上、周期为 3 的序列 $f_t(x) = 4x$（$t \equiv 1 \pmod 3$）、其余时刻 $f_t(x) = -x$ :cite:`Reddi.Kale.Kumar.2019` 上，用 $\beta_1 = 0$、$\beta_2 = 1/17$、$\eta_t = 0.5/\sqrt{t}$ 运行 Adam，并与 AMSGrad 和 Yogi :cite:`Zaheer.Reddi.Sachan.ea.2018` 比较。
   :exlabel:`ex_adam-two-repairs-variance-estimate`

1. **AdamW 的两个极限与旋转平衡。**
   :exlabel:`ex_adamw-two-limits`
    1. 对 $x_{t+1} = (1 - \eta\lambda)x_t - \eta n_t$，推导：当 $n_t = -1$ 为常数时的确定性（deterministic）平衡 $|x_\infty| = 1/\lambda$；当 $n_t$ 为独立同分布（independent and identically distributed, i.i.d.）、且 $\mathbb{E}[n_t]=0$、$\mathbb{E}[n_t^2]=1$ 时的零均值噪声平衡 $\mathbb{E}[x_\infty^2] \approx \eta/(2\lambda)$；以及当 $n_t = \bar{n} + \xi_t$ 时的混合平衡 $\mathbb{E}[x_\infty^2] \approx \bar{n}^2/\lambda^2 + \eta/(2\lambda)$。
    1. 在 $\mathbb{R}^{1000}$ 中模拟 $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\mathbf{u}_t$，并令 $\mathbf{u}_t \perp \mathbf{x}_t$ :cite:`Kosson.Messmer.Jaggi.2024`，以验证平衡均方根与 $\sqrt{\eta/(2\lambda)}$ 相符，每步转角与 $\sqrt{2\eta\lambda}$ 相符。

1. [code] **$(\eta, \lambda)$ 的联合搜索，以及参数组的豁免。** ●
    1. 在 `d2l.TimeMachine` 的 $8{,}000$ 个重叠窗口上把 `TinyLM` 训练 $800$ 步，网格取 $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ 以及 $\lambda$，比较用 $\lambda$ 做参数化（parametrization），与用每步收缩 $s = \eta\lambda$ 做参数化。
       :exlabel:`ex_adamw-joint-search`
    1. 在 $\lambda \in \{0.5, 1.0\}$ 时，比较对全部参数做衰减与只对二维权重矩阵做衰减（:numref:`subsec_adamw-what-not-to-decay`）在 `WikiText103` 上的验证困惑度（perplexity），并判断增益大部分来自豁免嵌入，还是来自豁免一维向量。
       :exlabel:`ex_adamw-exemptions`

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1078)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1079)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9.5]{.kicker}

自适应学习率方法：AdaGrad、RMSProp、Adam 与 AdamW<br>**逐坐标均方根缩放 · 偏差校正 · 步进长度不变性 · 解耦权重衰减 · 时间尺度与平衡范数**
:::
:::

::: {.slide title="为什么 Transformer 需要逐坐标学习率（Why Transformers Need Per-Coordinate Learning Rates）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **跨层 $40\times$ 的梯度差距：** 在 Transformer 里，原始梯度的幅度在词元嵌入、注意力投影、多层感知机的层以及 LayerNorm 参数之间相差 $15\text{--}40\times$。任何标量的随机梯度下降步长都会让嵌入得不到足够的更新。
- **自适应的均方根预条件：** 把每个坐标的更新除以它历史上的均方根梯度尺度，就把 $\eta$ 变成**参数空间里逐坐标的直接步进长度**（$\eta^\star \approx 3 \times 10^{-3}$，随机梯度下降则是 $0.5$），并且需要**把权重衰减解耦出来**（AdamW）。
:::

::: {.col .fig .big}
@fig:ch09-opt-adam-layer-scales
:::
:::
:::

::: {.slide title="AdaGrad：累积平方梯度的预条件（AdaGrad: Cumulative Squared-Gradient Preconditioning）"}
[逐坐标缩放]{.kicker}

::: {.cols .vc}
::: {.col}
**AdaGrad**（Duchi 等人，2011）从 $\mathbf{s}_0 = \mathbf{0}$ 出发，逐元素累积平方梯度的运行和 $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2$，并把每个坐标按 $\sqrt{\mathbf{s}_t + \epsilon}$ 的倒数来缩放：

$$\mathbf{x}_{t+1} = \mathbf{x}_t - \frac{\eta}{\sqrt{\mathbf{s}_t + \epsilon}} \odot \mathbf{g}_t$$

- **稀有特征与常见特征：** 更新不频繁的坐标（例如稀有词元嵌入）保持较小的分母 $\sqrt{s_{t,i}}$，一旦该特征出现，就走满一整步。
- **自动的、与轴对齐的预条件：** 因为 $|g_i| = \lambda_i |x_i|$ 与曲率成正比，除以 $\sqrt{s_{t,i}}$ 就抵消了山谷上 $x_1$ 与 $x_2$ 之间 $\kappa = 20$ 的差距。

@!adam-per-coordinate-learning-rates-1[out=1]
:::

::: {.col .fig}
@!adam-per-coordinate-learning-rates-1[out=2]
:::
:::
:::

::: {.slide title="RMSProp：平方梯度的泄漏移动平均（RMSProp: Leaky Moving Averages of Squared Gradients）"}
[忘掉久远的梯度]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么 AdaGrad 会在深度网络上停滞：** 因为 $\mathbf{s}_t = \sum_{s=1}^t \mathbf{g}_s^2$ 单调增长且没有上界（$\mathbf{s}_t \propto t$），AdaGrad 的有效步长按 $O(t^{-1/2})$ 衰减，学习过早停止。
- **RMSProp**（Tieleman 与 Hinton，2012）用记忆窗口为 $\tau_2 = \frac{1}{1-\beta_2}$ 步的指数移动平均替换这个累积和：
  $$\mathbf{v}_t = \beta_2\,\mathbf{v}_{t-1} + (1 - \beta_2)\,\mathbf{g}_t^2$$
- 由于忘掉久远的梯度（$\beta_2 = 0.9 \implies$ 长度为 $10$ 步的窗口），RMSProp 维持一个不会消失的步长，并在 $\eta = 0.4$ 时于山谷上很快收敛。

@!adam-rmsprop-forgetting-on-purpose-1[out=1]
:::

::: {.col .fig}
@!adam-rmsprop-forgetting-on-purpose-1[out=2]
:::
:::
:::

::: {.slide title="不经偏差校正时按均方根归一的两个后果（Two Consequences of Uncorrected RMS Normalization）"}
[早期的跳跃与后期的振荡]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 冷启动（cold start）时步被放大：** 从 $\mathbf{v}_0 = \mathbf{0}$ 出发，第 1 步算出 $\mathbf{v}_1 = (1-\beta_2)\mathbf{g}_1^2$，产生过大的跳跃 $|\Delta x_{1,i}| = \frac{\eta}{\sqrt{1-\beta_2}}$（$\beta_2=0.9$ 时为 $3.16\,\eta$；$\beta_2=0.999$ 时为 **$31.6\,\eta$**）。
- **2. 后期不会消失的步：** 在极小值附近，$|g_t|$ 局部稳定时，$\sqrt{v_t} \approx |g_t|$，更新变成固定长度 $\eta$ 的 $-\eta\,\operatorname{sign}(g_t)$，在 $\pm\eta/2$ 之内来回跳，直到 $\eta_t \to 0$（§{sec_scheduler}）。
:::

::: {.col .fig .big}
@fig:ch09-opt-adam-cold-start-jump
:::
:::
:::

::: {.slide title="Adam：带偏差校正的一阶矩与二阶矩（Adam: First and Second Moments with Bias Correction）"}
[自适应矩估计]{.kicker}

::: {.cols .vc}
::: {.col}
- **两份移动平均（$\mathbf{m}_0 = \mathbf{v}_0 = \mathbf{0}$）：**
  $$\mathbf{m}_t = \beta_1\mathbf{m}_{t-1} + (1-\beta_1)\mathbf{g}_t, \quad \mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$$
- **偏差校正后的更新：**
  $$\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t}, \quad \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t}, \quad \mathbf{x}_{t+1} = \mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$$
- 除以 $1 - \beta^t$，会在每一步 $t \ge 1$ 把几何权重（geometric weight）归一化（默认值：$\beta_1 = 0.9, \beta_2 \in \{0.95, 0.999\}, \epsilon = 10^{-8}$）。
:::

::: {.col .fig}
@fig:ch09-opt-adam-dual-moments
:::
:::
:::

::: {.slide title="尺度不变性：η 是逐坐标的直接步进长度（Scale Invariance: η Is a Direct Coordinate Step Length）"}
[Adam 的几何]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 1 步的精确幅度：** 在 $t = 1$ 时，$\hat{\mathbf{m}}_1 = \mathbf{g}_1$ 且 $\hat{\mathbf{v}}_1 = \mathbf{g}_1^2$，因此当 $\sqrt{\hat{v}_{1,i}} \gg \epsilon$ 时：
  $$\Delta x_{1,i} = -\eta\,\frac{g_{1,i}}{|g_{1,i}|} = -\eta\,\operatorname{sign}(g_{1,i})$$
  每个坐标在第 1 步都移动 **$\pm\eta$**（在山谷上是 $45^\circ$ 的对角线）。
- **对角尺度不变性：** 把损失乘上 $c > 0$，或把坐标 $i$ 按 $c > 0$ 重新缩放，会让 $g_{t,i} \to c\,g_{t,i}$、$\hat{m}_{t,i} \to c\,\hat{m}_{t,i}$、$\sqrt{\hat{v}_{t,i}} \to c\sqrt{\hat{v}_{t,i}}$，$c$ 从比值里消去。
- **步进长度的界：** 持续存在的梯度每步约 $\eta$；零均值噪声每步约 $\eta\sqrt{\frac{1-\beta_1}{1+\beta_1}} \approx 0.23\,\eta$。
:::

::: {.col .fig}
@!adam-adam-on-the-valley-1
:::
:::
:::

::: {.slide title="从零实现 Adam（Implementing Adam from Scratch）"}
[代码实现]{.kicker}

每个可训练的参数张量保存一个步计数器 $t$，以及两个与它形状相同的缓冲区 $(\mathbf{m}, \mathbf{v})$：

@-adam-adam-both-moments-debiased-1
:::

::: {.slide title="40× 的梯度差距，对上 2× 的 Adam 步差距（40× Gradient Disparity vs. 2× Adam Step Disparity）"}
[TinyLM 里的梯度尺度]{.kicker}

- 在 $10$ 个小批量上测量 `TinyLM` 全部 $8$ 类功能参数的均方根梯度幅度，就能看出标量学习率的随机梯度下降为什么吃力：
  - **第 0 步：** 原始梯度的均方根跨过 **$40\times$ 的范围**（从 `token_emb` 上的 $2 \times 10^{-4}$ 到 `biases` 上的 $7 \times 10^{-3}$）。
  - **第 500 步：** 梯度均方根仍然跨过 **$15\times$ 的范围**。
- **Adam 把步长拉平：** 除以 $\sqrt{\hat{\mathbf{v}}_t}$，全部 $8$ 组实际的均方根参数更新 $\|\Delta\mathbf{x}\|_{\text{RMS}}/\eta$ 被压进一条很窄的 **$2\times$ 带（$0.12\text{--}0.28\,\eta$）**。

@!adam-gradient-scales-in-a-network-2
:::

::: {.slide title="学习率扫描：Adam 对上带动量的随机梯度下降（Learning-Rate Sweep: Adam vs. SGD with Momentum）" layout="tall-output"}
[三个随机种子上的网格比较]{.kicker}

- 我们在 $3$ 个随机种子上（`TinyLM`，$2{,}000$ 步）扫描带动量（$\beta = 0.9$）的随机梯度下降，学习率取 $\eta \in \{0.1, 0.3, 0.5, 1.0\}$，并扫描 Adam，学习率取 $\eta \in \{3{\times}10^{-4}, 10^{-3}, 3{\times}10^{-3}, 10^{-2}, 3{\times}10^{-2}\}$：
  - **名义尺度移动了 $100\times$：** 随机梯度下降最好的学习率是 $\eta = 0.3$，Adam 的是 $\eta = 3 \times 10^{-3}$（$\approx 0.1 \times \frac{0.3}{\text{scale}}$）。
  - **学习率偏高时的温和退化：** 随机梯度下降在 $\eta = 0.5$（不到其最优的 $2\times$）时大多发散到 `inf`，而 Adam 即使在 $\eta = 3 \times 10^{-2}$（其最优的 $10\times$）时仍然有限，因为它的步进长度以 $\eta$ 为上界。

@!adam-the-race-on-the-language-model-2
:::

::: {.slide title="Adam 到达目标损失，步数只有随机梯度下降的一半（Adam Reaches Target Loss in Half the Steps of SGD）"}
[速度、范围与稳定性]{.kicker}

::: {.cols .vc}
::: {.col}
- 在每个优化器最好的学习率上比较这 $3$ 次运行，Adam 在 `TinyLM` 上有三项决定性的优势：
  1. **收敛速度：** **$650\text{--}775$ 步**到达 $1.8$ 奈特，带动量的随机梯度下降则要 $1{,}125\text{--}1{,}550+$ 步。
  2. **可用学习率窗口（在 $+0.15$ 奈特以内）：** **$10\times$ 的范围**（$10^{-3}$ 到 $10^{-2}$），随机梯度下降只有网格上的一到两个点（$0.1$--$0.3$）。
  3. **对尖峰的承受：** 在每一次运行里，Adam 最坏的单步损失上升大约停在 $0.2$ 奈特，随机梯度下降则高达 $1\text{--}1.7$ 奈特。
:::

::: {.col .fig}
@!adam-the-race-on-the-language-model-3[out=2]
:::
:::

@!adam-the-race-on-the-language-model-3[out=1]
:::

::: {.slide title="符号下降、ε 的作用，以及过小的 β₂（Sign Descent, Role of ε, and Small-β₂ Pathologies）"}
[机制与边界情形]{.kicker}

::: {.cols .vc}
::: {.col}
- **Adam 作为平滑后的符号下降：** 取 $\beta_1 = \beta_2 = 0, \epsilon = 0$，得到 $\mathbf{x}_{t+1} = \mathbf{x}_t - \eta\,\operatorname{sign}(\mathbf{g}_t)$；再加上动量，就对应 Adam 在 Transformer 上领先随机梯度下降的那一截（Kunstner 等人，2023）。
- **$\epsilon$ 作为最大学习率的封顶：** $\frac{\eta}{\sqrt{\hat{v}_{t,i}} + \epsilon} \le \frac{\eta}{\epsilon}$；当 $\epsilon \gg \sqrt{\hat{v}_{t,i}}$ 时，Adam 退化为学习率 $(1-\beta_1)\eta/\epsilon$ 的、带动量的随机梯度下降。
- **为什么 $\beta_2$ 不能太小（Reddi 等人，2018）：** 记忆很短的 $\beta_2$ 会让稀有的大梯度抬高 $\sqrt{v_t}$，而方向相反的小梯度却走得更远；把 $\beta_2$ 保持在 $[0.95, 0.999]$ 就能避免这一点。
:::

::: {.col .fig .big}
@fig:ch09-opt-adam-sign-and-eps
:::
:::
:::

::: {.slide title="为什么标准的 ℓ₂ 正则化在 Adam 下会失效（Why Standard ℓ₂ Regularization Breaks Under Adam）"}
[耦合衰减与解耦衰减]{.kicker}

::: {.cols .vc}
::: {.col}
- **Adam 内部耦合的 $\ell_2$ 惩罚（$\mathbf{g}_t \leftarrow \mathbf{g}_t + \lambda\mathbf{x}_t$）：** 衰减惩罚要除以每个坐标的预条件子：
  $$\Delta x_{t,i}^{\text{decay}} = -\frac{\eta\,\lambda}{\sqrt{\hat{v}_{t,i}} + \epsilon}\; x_{t,i}$$
- **病态：** 损失梯度小的权重，衰减最多可以比活跃的权重剧烈 $10^3\times$；或者按惩罚自身的幅度把它归一化，以每步 $\eta$ 的速度把 $x_{t,i}$ 塌缩到 $0$。
:::

::: {.col .fig}
@fig:ch09-opt-adam-coupled-vs-decoupled
:::
:::
:::

::: {.slide title="AdamW：把权重衰减从预条件子里解耦（AdamW: Decoupling Weight Decay from the Preconditioner）"}
[Loshchilov 与 Hutter（2019）]{.kicker}

**AdamW** 只根据数据损失的梯度 $\mathbf{g}_t$ 计算 $\hat{\mathbf{m}}_t$ 和 $\hat{\mathbf{v}}_t$，并把统一的乘性收缩 $(1 - \eta\lambda)$ 直接作用在权重上：

$$\mathbf{x}_{t+1} = (1 - \eta\lambda)\,\mathbf{x}_t - \eta\,\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t} + \epsilon}$$

@-adamw-adamw-from-scratch-1
:::

::: {.slide title="耦合的 ℓ₂ 会塌缩权重矩阵；AdamW 则能训练（Coupled ℓ₂ Collapses Weight Matrices; AdamW Trains）"}
[λ = 0.1 时的 1,000 步比较]{.kicker}

::: {.cols .vc}
::: {.col}
- 从相同的初始权重出发（初始矩阵均方根 $= 0.0447$），以 $\eta = 3 \times 10^{-3}$、$\lambda = 0.1$ 把 `TinyLM` 训练 $1{,}000$ 步：
  - **无衰减（$\lambda = 0$）：** 最终损失 **$\approx 1.74$ 奈特**；矩阵均方根增长到 $0.108\text{--}0.110$。
  - **解耦的 `AdamW`（$\lambda = 0.1$）：** 最终损失 **$1.72\text{--}1.74$ 奈特**；矩阵均方根被限制在 $0.097\text{--}0.100$。
  - **耦合的 `Adam + ℓ2`（$\lambda = 0.1$）：** 矩阵均方根塌缩 $16\times$，降到 **$0.0027\text{--}0.0028$**，内部表示被抹掉，于是模型停在 **$3.15\text{--}3.16$ 奈特**（一元字节频率熵为 $3.18$）。
:::

::: {.col .fig}
@!adamw-one-number-two-meanings[out=2]
:::
:::

@!adamw-one-number-two-meanings[out=1]
:::

::: {.slide title="展开 AdamW：衰减时间尺度 τ = 1/(ηλ)（Unrolling AdamW: The Decay Timescale τ = 1/(ηλ)）"}
[权重是更新的指数移动平均]{.kicker}

::: {.cols .vc}
::: {.col}
- **归一化更新 $\mathbf{u}_s = \frac{\hat{\mathbf{m}}_s}{\sqrt{\hat{\mathbf{v}}_s}+\epsilon}$ 展开之后的指数移动平均（Wang 与 Aitchison，2025）：**
  $$\mathbf{x}_t = (1 - \eta\lambda)^t\,\mathbf{x}_0 - \eta\sum_{s=0}^{t-1} (1 - \eta\lambda)^{t-1-s}\,\mathbf{u}_s$$
- **权重衰减的时间尺度：** $\tau = \frac{1}{\eta\lambda}$ 步（$\eta = 3 \times 10^{-3}, \lambda = 0.1$ 时为 $3{,}333$ 步）。
- **超参数（hyperparameter）解耦：** 扫描 $\eta$ 时，把每步收缩 $s = \eta\lambda = 1/\tau$ 保持固定（$\lambda = s/\eta$）。
:::

::: {.col .fig}
@fig:ch09-opt-adam-decay-timescale
:::
:::
:::

::: {.slide title="平衡权重范数与旋转平衡（Equilibrium Weight Norm and Rotational Equilibrium）"}
[稳态下的权重动态]{.kicker}

::: {.cols .vc}
::: {.col}
- **随机的范数平衡（$t \gtrsim 2\tau$）：** 让衰减 $(1-\eta\lambda)x_t$ 与单位均方根的步 $-\eta n_t$ 相平衡，得到：
  $$\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}}$$
- **为什么 $\lambda = 0$ 会拖慢角向的学习：** 没有衰减时，$\text{RMS}(\mathbf{x}_t) \propto \eta\sqrt{t}$ 经由随机游走增长，使尺度不变的 LayerNorm 子层上的相对角步按 $1/\sqrt{t}$ 缩小。
- **旋转平衡（Kosson 等人，2024）：** 在 AdamW 下，$\frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ 在各层之间保持不变。
:::

::: {.col .fig}
@fig:ch09-opt-adam-rotational-eq
:::
:::
:::

::: {.slide title="免于权重衰减的参数与状态内存（Parameters Exempt from Weight Decay and State Memory）"}
[参数组与 16 字节的占用]{.kicker}

::: {.cols .vc}
::: {.col}
- **只衰减二维的内部投影矩阵（占 `TinyLM` 的 $90\%$）：** 第一项豁免是标准做法，第二项沿用 OLMo 2。
  - **豁免一维偏置与 LayerNorm 的尺度和偏移（$\lambda = 0$）：** LayerNorm 的增益把特征方差直接控制在 $1.0$ 附近；衰减它们会扭曲激活。
  - **豁免词元嵌入与位置嵌入（$\lambda = 0$）：** 稀有词元的一行只有被采样到才收到梯度，因此每一步都衰减会让稀有嵌入塌缩，并抬高下游 LayerNorm 的梯度（OLMo 2，2025）。
- **`float32` 下每个参数 $16$ 字节：** 权重（$4\text{ B}$）$+$ 梯度（$4\text{ B}$）$+$ AdamW 状态 $\mathbf{m}, \mathbf{v}$（$8\text{ B}$）$= 16\text{ B}$（$1\text{B}$ 个参数的模型，仅优化器状态就要 $8\text{ GB}$）。
:::

::: {.col .fig}
@-adamw-what-not-to-decay-1
:::
:::
:::

::: {.slide title="概念检查：偏差校正、时间尺度与显存（Concept Check: Bias Correction, Timescales, and VRAM）"}
[检验你的理解]{.kicker}

用三道具体的计算来检验理解：

1. **漏掉偏差校正：** 如果用 $\beta_1 = 0.9, \beta_2 = 0.999, \eta = 10^{-3}$ 运行 Adam，*却不做*偏差校正，第 $t = 1$ 步参数更新的幅度 $|\Delta x_{1,i}|$ 与做了校正的 Adam 相比是多少？
2. **时间尺度与相对步长的不变性：** 一次运行使用 AdamW，$\eta = 3 \times 10^{-3}$、$\lambda = 0.5$。若把学习率减半为 $\eta = 1.5 \times 10^{-3}$，并把权重衰减加倍为 $\lambda = 1.0$，衰减时间尺度 $\tau$、平衡时的权重均方根，以及相对角步 $\eta / \text{RMS}$ 会如何变化？
3. **显存核算：** 用 AdamW 训练一个有 70 亿（$7 \times 10^9$）个参数的 Transformer，主权重（master weight）、梯度以及 $(\mathbf{m}, \mathbf{v})$ 都放在 `float32` 里。这些静态缓冲区在计入激活之前占多少吉字节？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 不做偏差校正时，$|\Delta x_{1,i}| = \eta\frac{1 - \beta_1}{\sqrt{1 - \beta_2}} = \eta\frac{0.1}{\sqrt{0.001}} \approx$ **$3.16\,\eta = 3.16 \times 10^{-3}$**（是做了校正的 Adam 的精确步进长度 $\eta = 10^{-3}$ 的 $3.16\times$）。
2. 因为 $\eta\lambda = 1.5 \times 10^{-3}$ 不变，**时间尺度 $\tau = \frac{1}{\eta\lambda} \approx 667$ 步**和**相对角步 $\sqrt{2\eta\lambda} \approx 0.055$**都**保持不变**，而平衡范数 $\sqrt{\eta/(2\lambda)}$ **减半**（尺度不变的 LayerNorm 子层会忽略这一点）。
3. 按每参数 $16\text{ 字节}$，静态内存是 $7 \times 10^9 \times 16\text{ B} =$ **$112\text{ GB}$**，其中 **$56\text{ GB}$（$50\%$）** 是 AdamW 状态 $(\mathbf{m}, \mathbf{v})$。
:::
:::

::: {.slide title="小结：自适应的逐坐标方法与 AdamW（Summary: Adaptive Coordinate Methods and AdamW）"}
[要点]{.kicker}

| 优化器 / 概念 | 数学上的更新 / 不变量 | 内存与时间尺度 | 在深度学习（deep learning）中的角色 |
| :--- | :--- | :--- | :--- |
| **AdaGrad** | $\mathbf{s}_t = \mathbf{s}_{t-1} + \mathbf{g}_t^2,\; \Delta\mathbf{x}_t = -\frac{\eta}{\sqrt{\mathbf{s}_t+\epsilon}}\odot\mathbf{g}_t$ | $1$ 个缓冲区（每参数 $4\text{ B}$）；步长按 $O(t^{-1/2})$ 衰减 | 稀疏的凸特征；在深层非凸网络上停滞 |
| **RMSProp** | $\mathbf{v}_t = \beta_2\mathbf{v}_{t-1} + (1-\beta_2)\mathbf{g}_t^2$ | $1$ 个缓冲区；尺度窗口 $\tau_2 = \frac{1}{1-\beta_2}$ | 不会消失的自适应步；没有动量，也没有偏差校正 |
| **Adam** | $\hat{\mathbf{m}}_t = \frac{\mathbf{m}_t}{1-\beta_1^t},\; \hat{\mathbf{v}}_t = \frac{\mathbf{v}_t}{1-\beta_2^t},\; \Delta\mathbf{x}_t = -\eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | $2$ 个缓冲区（每参数 $8\text{ B}$）；$\tau_1 = 10, \tau_2 = 1{,}000$ | 对对角重新缩放不变；把相差 $40\times$ 的层间梯度拉平 |
| **AdamW** | $\mathbf{x}_{t+1} = (1 - \eta\lambda)\mathbf{x}_t - \eta\frac{\hat{\mathbf{m}}_t}{\sqrt{\hat{\mathbf{v}}_t}+\epsilon}$ | 衰减时间尺度 $\tau = \frac{1}{\eta\lambda}$ | 绕开 $\sqrt{\hat{v}_t}$ 的缩放；只衰减二维权重矩阵 |
| **平衡范数** | $\text{RMS}(\mathbf{x}_\infty) \approx \sqrt{\frac{\eta}{2\lambda}},\quad \frac{\eta}{\text{RMS}(\mathbf{x}_\infty)} \approx \sqrt{2\eta\lambda}$ | 在 $\sim 2\tau = \frac{2}{\eta\lambda}$ 步之后安定下来 | 避免 $\sqrt{t}$ 的权重增长，以及 $1/\sqrt{t}$ 的有效学习率衰减 |
:::
