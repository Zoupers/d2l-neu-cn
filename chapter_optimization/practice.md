# 实践（Practice）
:label:`sec_practice`

到目前为止，我们这些小实验每次运行只要几秒钟，因此可以扫过学习率（learning rate）的网格，某次更新（update）一旦发散（diverge）就重新跑一次。生产中的训练（training）则是另一回事：单次训练要花上几天或几周，大多数设置必须事先固定；一次没有防护的梯度（gradient）尖峰（spike），就可能毁掉几个小时的进展；最终的检查点（checkpoint），也不能取决于最后一次小批量（minibatch）抽样的运气。

即便在极大的规模上（例如参数（parameter）量达 $540$ 十亿、在 $6{,}144$ 片 TPU 芯片上训练的 PaLM 模型（model），尽管梯度裁剪（gradient clipping）一直开着，仍然出现了大约 $20$ 次突然的损失（loss）尖峰 :cite:`chowdhery2022palm`），可靠的训练仍然靠下面三根操作上的支柱：

1. **针对短暂失稳的防护（guard）：** 全局范数梯度裁剪（:numref:`sec_rnn-scratch`）封住随机梯度下降（stochastic gradient descent, SGD）里异常的步，并保护 AdamW 的二阶矩累加器（second-moment accumulator）$\mathbf{v}_t$，使它不受短暂梯度尖峰的影响，再配上检查点回退（checkpoint-and-rewind）恢复。
2. **迭代平滑（iterate smoothing）：** 为模型权重（weight）维护一份**指数移动平均**（exponential moving average, EMA），消掉噪声球（noise ball）里的高频起伏，而不必把学习率完整地衰减到零。
3. **用短程代理运行（proxy run）做系统校准（calibration）：** 依据设备吞吐（throughput）和 $b_{\text{noise}}$（:numref:`sec_batch_size`）选择批量大小（batch size），采用经过实战检验的优化器（optimizer）默认值，并在执行完整的预热–衰减调度（warmup-and-decay schedule）（:numref:`sec_scheduler`）之前，先在一次短运行（全程的 $10\%$）上校准峰值学习率。

本节逐一考察这三根支柱，并把它们装配成一套完整的端到端（end-to-end）配置，用于一个未经调节的、$3.3$ 百万参数、$4$ 个块（block）的 `TinyLM`。

```{.python .input #practice}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #practice}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #practice-1}
%%tab pytorch
import random
```

## 梯度裁剪与尖峰恢复（Gradient Clipping and Spike Recovery）

正如 :numref:`sec_rnn-scratch` 里为循环网络（recurrent network）所介绍的，全局范数梯度裁剪把全部参数上拼起来的梯度当作单独一个向量 $\mathbf{g}$，一旦它的欧氏范数（Euclidean norm）$\|\mathbf{g}\|_2$ 超过阈值（threshold）$\theta$，就把它重新缩放：

$$
\mathbf{g} \leftarrow \min\left(1,\; \frac{\theta}{\|\mathbf{g}\|_2}\right) \mathbf{g}.
$$
:eqlabel:`eq_practice_clip`

缩放因子 $\theta / \|\mathbf{g}\|_2$ 是全局的，因此裁剪保住了各层（layer）之间的相对方向，同时把送进优化器的梯度的欧氏范数封顶在 $\theta$。

```{.python .input #practice-gradient-clipping-1}
%%tab pytorch
class Clipped:
    """Clip the global gradient norm before every optimizer step."""
    def __init__(self, optimizer, params, max_norm=1.0):
        self.optimizer, self.params = optimizer, list(params)
        self.max_norm, self.norms = max_norm, []

    def step(self):
        self.norms.append(nn.utils.clip_grad_norm_(self.params, self.max_norm))
        self.optimizer.step()

    def zero_grad(self):
        self.optimizer.zero_grad()
```

```{.python .input #practice-gradient-clipping-1}
%%tab jax
def record_norms(num_steps):
    """Pass the gradients through unchanged, storing each step's norm."""
    def init(params):
        return dict(norms=jnp.zeros(num_steps), step=jnp.zeros((), jnp.int32))

    def update(grads, state, params=None):
        norm = optax.global_norm(grads)
        norms = state['norms'].at[state['step']].set(norm)
        return grads, dict(norms=norms, step=state['step'] + 1)

    return optax.GradientTransformation(init, update)

def clipped(tx, num_steps, max_norm=1.0):
    """Clip the global gradient norm before an optimizer's update, recording
    the norm before clipping on each of the first num_steps steps."""
    return optax.chain(record_norms(num_steps),
                       optax.clip_by_global_norm(max_norm), tx)
```

### 作为防护的裁剪与恒定刹车（Clipping as a Guard vs. a Constant Brake）
:label:`subsec_practice-nan`

在 :numref:`sec_adam` 里，`TinyLM` 上动量（momentum）为 $0.9$ 的随机梯度下降，在 $\eta = 1.0$ 时于最初的 $20$ 步之内发散到 `inf`。$\eta = 1.0$ 是对整张损失曲面（loss surface）都过大，还是只在最初的瞬态步上过大——刚刚初始化（initialization）的权重会在那里产生很大的梯度？我们先装入 `WikiText103` 数据流（$b = 64$，窗口（window）长度 $64$）：

```{.python .input #practice-a-nan-averted-1}
%%tab pytorch, jax
data = d2l.WikiText103(batch_size=64, num_steps=64)
```

接下来，`run(seed, lr, max_norm)` 用动量 $0.9$ 的随机梯度下降把 `TinyLM` 训练 $2{,}000$ 步，梯度在阈值 `max_norm` 处裁剪，并同时返回每一步的损失和裁剪前的梯度范数：

```{.python .input #practice-preventing-a-numerical-failure-1}
%%tab pytorch
new_seed = lambda: random.getrandbits(31)

def run(seed, lr, max_norm, num_steps=2000):
    """SGD with momentum 0.9 on TinyLM, clipped at max_norm (math.inf: not
    at all); return the losses and the gradient norms before clipping."""
    torch.manual_seed(seed)  # The initialization and the minibatch order
    model = d2l.TinyLM(len(data.vocab))
    optimizer = Clipped(torch.optim.SGD(model.parameters(), lr, momentum=0.9),
                        model.parameters(), max_norm)
    losses = d2l.train_steps(model, data, optimizer, num_steps)
    return losses, torch.stack(optimizer.norms).cpu().numpy()
```

```{.python .input #practice-preventing-a-numerical-failure-1}
%%tab jax
new_seed = d2l.get_seed

def run(seed, lr, max_norm, num_steps=2000):
    """SGD with momentum 0.9 on TinyLM, clipped at max_norm (math.inf: not
    at all); return the losses and the gradient norms before clipping."""
    model = d2l.TinyLM(len(data.vocab), rngs=nnx.Rngs(seed))
    tx = clipped(optax.sgd(lr, momentum=0.9), num_steps, max_norm)
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    losses = d2l.train_steps(model, data, optimizer, num_steps)
    return losses, np.asarray(optimizer.opt_state[0]['norms'][...])
```

现在我们在两个随机种子（seed）上检验 $(\eta, \theta) \in \{(1.0, \infty), (1.0, 1.0), (0.3, \infty), (3.0, 1.0)\}$，记录有多少步触发了裁剪（$\|\mathbf{g}_t\|_2 > \theta$）、裁剪最后一次触发落在哪一步，以及梯度范数的中位数：

```{.python .input #practice-a-nan-averted-2}
%%tab pytorch, jax
settings = [(1.0, math.inf), (1.0, 1.0), (0.3, math.inf), (3.0, 1.0)]
seeds, runs = [new_seed() for _ in range(2)], {}
print(f'{"lr":>4}{"clip at":>9}{"final loss":>12}{"steps clipped":>15}'
      f'{"last":>6}{"median norm":>13}{"largest / median":>18}')
for seed in seeds:
    for lr, max_norm in settings:
        losses, norms = runs[seed, lr, max_norm] = run(seed, lr, max_norm)
        line = f'{lr:4g}{max_norm:9g}{d2l.final_loss(losses):12.3f}'
        if max_norm < math.inf:
            fired = np.nonzero(norms > max_norm)[0]  # Steps clipping changed
            median = np.median(norms)
            line += (f'{len(fired):15d}{fired.max(initial=0):6d}{median:13.2f}'
                     f'{norms[100:].max() / median:18.1f}')  # After step 100
        print(line)
```

在 $\eta = 1.0$ 时，$\theta = 1.0$ 的裁剪只在最初的几十步触发（全部在第 $50$ 步之前），剩下的 $1{,}950$ 步里再也不触发（那里梯度范数的中位数为 $\sim 0.25$），于是把这次运行从 `inf` 救回到 $\sim 1.61\text{--}1.64$ 奈特（nat）。这里的裁剪充当**防护**：它在 $<2\%$ 的步上介入，防止早期瞬态的爆炸，并对付重尾（heavy-tailed）的梯度噪声 :cite:`Zhang.Karimireddy.Veit.ea.2020`。与此相对，在 $\eta = 3.0$ 时，只要梯度范数保持有限，裁剪就每一步都在触发，而这次运行仍然没能训练起来（损失停在 $100\text{--}200$ 奈特，或者溢成 `inf`）：裁剪一旦作为**刹车（brake）**一直开着，学习率 $\eta$ 根本就太大了 :cite:`Godbole.Dahl.Gilmer.ea.2023`。实践中，把 $\theta$ 放在稳态梯度范数中位数的大约 $3\text{--}5\times$ 之上（通常取 $\theta = 1.0$），并监视裁剪触发的步所占的比例。

### AdamW 下的裁剪与操作上的尖峰恢复（Clipping Under AdamW and Operational Spike Recovery）
:label:`subsec_practice-spikes`

在 AdamW（:numref:`sec_adam`）下，单独一个异常梯度 $g \gg \sqrt{v_{t-1}}$ 所走出的步，本来就有上界 $\eta(1-\beta_1)/\sqrt{1-\beta_2}$（$\beta_2 = 0.999$ 时为 $\approx 3.2\,\eta$，$\beta_2 = 0.95$ 时为 $0.45\,\eta$）。AdamW 下的裁剪要守住的，是二阶矩状态 $\mathbf{v}_t$，而不是再去收紧眼前这一步：一次未裁剪的 $100\times$ 梯度尖峰，会把正常平方梯度的 $(1-\beta_2) \times 10^4$ 倍注入 $v_t$，抬高分母 $\sqrt{\hat{v}_t}$，并让接下来 $\sim 1/(1-\beta_2)$ 步的学习陷入瘫痪（$\beta_2 = 0.999$ 时为 $1{,}000$ 步；$\beta_2 = 0.95$ 时为 $20$ 步）。

尽管已经做了梯度裁剪（还有辅助的 logit 正则项（regularizer），例如 PaLM 的 $z$-损失（$z$-loss）$10^{-4}\log^2(\sum_j e^{o_j})$；练习 :exref:`ex_practice-logit-drift`），突然的损失尖峰仍会出现。标准的操作补救 :cite:`chowdhery2022palm,zhang2022opt` 是：**回退到尖峰之前 $\sim 100$ 步保存的检查点，并跳过触发点周围的 $200\text{--}500$ 个小批量**。为此，要按固定间隔为模型权重、优化器的矩 $(\mathbf{m}_t, \mathbf{v}_t)$、调度器（scheduler）的步计数器，以及数据流的游标（cursor）保存检查点。

## 权重平均（指数移动平均）（Weight Averaging (EMA)）
:label:`subsec_practice-weight-averaging`

在恒定或非零的学习率下，随机迭代一直在最优点附近的噪声球里起伏（:numref:`sec_sgd`）。曲率（curvature）为 $\lambda_{\text{curv}}$ 的一个模态（mode），自相关时间（autocorrelation time）为 $\sim 1/(\eta\lambda_{\text{curv}})$ 步。以衰减系数（decay coefficient）$\alpha \in [0.99, 0.9999]$，为在线参数（live parameter）$\mathbf{x}_t$ 维护指数移动平均 $\bar{\mathbf{x}}_t$ :cite:`Polyak.Juditsky.1992`，

$$
\bar{\mathbf{x}}_t = \alpha\, \bar{\mathbf{x}}_{t-1} + (1 - \alpha)\, \mathbf{x}_t,
$$
:eqlabel:`eq_practice_ema`

也就是在 $1/(1-\alpha)$ 步的拖尾窗口上取平均：评估（evaluation）时抵消噪声球里的起伏，在线的训练轨迹则原样不动。

我们在 `FashionCNN` 上，把恒定学习率（$\eta = 0.3$）的随机梯度下降分成带权重指数移动平均和不带的两种（$\alpha = 0.999$，窗口 $1{,}000$ 步 $\approx 4.2$ 轮（epoch），为避开最初的滞后而在第 $5$ 轮之后才开始），再与历时 $15$ 轮（$3{,}525$ 步）的余弦衰减（cosine decay）比较。先装入 `FashionMNIST`（$b = 256$），并定义验证准确率（validation accuracy）的辅助函数 `test_acc`：

```{.python .input #practice-weight-averaging-1}
%%tab pytorch, jax
fashion = d2l.FashionMNIST(batch_size=256)
num_epochs, num_batches = 15, len(fashion.train_dataloader())
test_acc = lambda model: d2l.evaluate_accuracy(model, fashion.val_dataloader())
```

接下来定义调度辅助函数 `warmup_cosine`，以及权重的指数移动平均：

:begin_tab:`pytorch`
PyTorch 的 `torch.optim.swa_utils.AveragedModel` 负责留住指数移动平均，因此这里只需要定义调度。
:end_tab:

:begin_tab:`jax`
`ema_of_weights` 是一个 optax 变换，把指数移动平均留在优化器状态里；`averaged` 再用这些权重克隆出模型。
:end_tab:

```{.python .input #practice-weight-averaging-4}
%%tab pytorch
def warmup_cosine(peak, warmup, num_steps):
    """A linear warmup to peak over warmup steps, then a cosine to zero."""
    def schedule(t):
        if t < warmup:
            return peak * t / warmup
        return peak * (1 + math.cos(math.pi * (t - warmup)
                                    / (num_steps - warmup))) / 2
    return schedule
```

```{.python .input #practice-weight-averaging-4}
%%tab jax
warmup_cosine = lambda peak, warmup, num_steps: (
    optax.warmup_cosine_decay_schedule(0.0, peak, warmup, num_steps))

def ema_of_weights(alpha=0.999, start=0):
    """Pass the updates through unchanged, keeping an EMA of the updated
    weights that averages from step start on (copies them before)."""
    def init(params):
        return dict(ema=params, step=jnp.zeros((), jnp.int32))

    def update(updates, state, params):
        new = optax.apply_updates(params, updates)
        rate = jnp.where(state['step'] < start, 1.0, 1 - alpha)
        ema = optax.incremental_update(new, state['ema'], rate)
        return updates, dict(ema=ema, step=state['step'] + 1)

    return optax.GradientTransformation(init, update)

def averaged(model, optimizer):
    """A copy of model with the EMA kept by the last transformation."""
    ema = nnx.clone(model)
    nnx.update(ema, optimizer.opt_state[-1]['ema'])
    return ema
```

训练循环 `train_fashion` 在 `schedule(t)` 给定的学习率下，把普通的随机梯度下降跑 `num_epochs=15` 轮；每轮结束时，既记录在线权重的留出测试准确率，也记录它们的指数移动平均（从第 `start=5` 轮开始）：

```{.python .input #practice-averaging-at-a-constant-learning-rate-1}
%%tab pytorch
def train_fashion(seed, schedule, alpha=0.999, start=5):
    """Plain SGD on FashionCNN at the rate schedule(t); the test accuracy
    after every epoch of the weights and of their EMA from epoch start on."""
    torch.manual_seed(seed)  # The initialization and the minibatch order
    model = d2l.FashionCNN().to(d2l.try_gpu())
    optimizer = torch.optim.SGD(model.parameters(), lr=1.0)  # Times schedule
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, schedule)
    optimizer.register_step_post_hook(lambda *_: scheduler.step())
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(alpha))
    live, avg = [], []
    for epoch in range(num_epochs):
        if epoch == start:  # Its first update copies the current weights
            optimizer.register_step_post_hook(
                lambda *_: ema.update_parameters(model))
        d2l.train_steps(model, fashion, optimizer, num_batches)
        live.append(test_acc(model))
        avg.append(test_acc(ema) if epoch >= start else math.nan)
    return live, avg
```

```{.python .input #practice-averaging-at-a-constant-learning-rate-1}
%%tab jax
def train_fashion(seed, schedule, alpha=0.999, start=5):
    """Plain SGD on FashionCNN at the rate schedule(t); the test accuracy
    after every epoch of the weights and of their EMA from epoch start on."""
    model = d2l.FashionCNN(rngs=nnx.Rngs(seed))
    tx = optax.chain(optax.sgd(schedule),
                     ema_of_weights(alpha, start * num_batches))
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    live, avg = [], []
    for epoch in range(num_epochs):
        d2l.train_steps(model, fashion, optimizer, num_batches)
        live.append(test_acc(model))
        avg.append(test_acc(averaged(model, optimizer)) if epoch >= start
                   else math.nan)
    return live, avg
```

我们用两个随机种子运行 `train_fashion`，学习率一种取常数（$\eta = 0.3$），一种取余弦衰减（$\eta: 0.3 \to 0$），并把最后五轮在线准确率的范围与最终的指数移动平均准确率放在一起比较：

```{.python .input #practice-weight-averaging-2}
%%tab pytorch, jax
schedules = {'constant rate': lambda t: 0.3,
             'cosine decay': warmup_cosine(0.3, 0, num_epochs * num_batches)}
cnn_seeds, curves = [new_seed() for _ in range(2)], {}
print(f'{"test accuracy":<15}{"live, last five epochs":>24}{"live, final":>13}'
      f'{"EMA, final":>12}')
for seed in cnn_seeds:
    for name, schedule in schedules.items():
        live, avg = curves[seed, name] = train_fashion(seed, schedule)
        print(f'{name:<15}{min(live[-5:]):15.3f} to {max(live[-5:]):.3f}'
              f'{live[-1]:13.3f}{avg[-1]:12.3f}')
```

把第一个随机种子上、逐轮的测试准确率轨迹画出来，就能看见：恒定学习率下的指数移动平均，如何消掉在线权重在噪声球里的抖动：

```{.python .input #practice-weight-averaging-3}
%%tab pytorch, jax
(live, avg), (decayed, _) = (curves[cnn_seeds[0], name] for name in schedules)
d2l.plot(list(range(1, num_epochs + 1)), [live, avg, decayed], 'epoch',
         'test accuracy', ylim=[0.85, 0.925], figsize=(5, 2.5),
         legend=['constant rate, live weights', 'constant rate, EMA',
                 'cosine decay, live weights'], legend_loc='outside')
```

在恒定学习率下，在线权重的测试准确率在最后五轮里来回抖，带宽有几个百分点；单独某一轮特别差时，还会抖得厉害得多。它们的指数移动平均则沿着这条带的上沿平滑升到大约 $91\%$——与余弦衰减那次运行的最终准确率相当，学习率却从头到尾没有降低。因此，在 WSD 调度的恒定平台（plateau）上，权重的指数移动平均是冷却分支（cooldown branch）的一种廉价近似（:numref:`subsec_scheduler-branching`）：它不另花步数。它并不能完整代替冷却。在语言模型（language model）上，沿着平台做平均，只能收回冷却增益的一部分，而不是全部 :cite:`Hagele.Bakouch.Kosson.ea.2024`。

## 一套端到端配置实例（A Worked End-to-End Configuration）

现在把整章收成一次具体的配置：为一个未经调节的、$4$ 个块、宽度（width）$256$、$4$ 个注意力头（attention head）的 `TinyLM`（$3.3$ 百万个参数）安排 $3{,}000$ 步训练。:numref:`tab_practice_recipes` 汇总四次前沿预训练（pretraining）已经发表的优化器配置，:numref:`tab_practice_symptoms` 则是一张诊断表，把训练日志里的症状对到补救上。

:四次大语言模型预训练已经发表的优化器配置。
:label:`tab_practice_recipes`

| 模型 | 优化器 | $\beta_1, \beta_2$ | 峰值学习率与调度 | 预热 | 裁剪 $\theta$ | 权重衰减（weight decay）$\lambda$ | 批量大小 |
|:--|:--|:--|:--|:--|:--|:--|:--|
| Llama 3 405B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` | AdamW | — | $8{\times}10^{-5}$，余弦衰减至 $8{\times}10^{-7}$ | 8k 步 | — | — | 4M $\to$ 16M 个词元（token） |
| DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` | AdamW | 0.9, 0.95 | $2.2{\times}10^{-4}$，WSD 余弦衰减至 $2.2{\times}10^{-5}$ | 2k 步 | 1.0 | 0.1 | 3,072 $\to$ 15,360 条序列（sequence） |
| OLMo 2 7B :cite:`OLMo.2025` | AdamW | 0.9, 0.95 | $3{\times}10^{-4}$，余弦衰减至 $3{\times}10^{-5}$ | 2k 步 | 1.0 | 0.1（不含嵌入（embedding）） | 1,024 条序列 |
| Kimi K2 :cite:`Kimi.Team.2025` | MuonClip | — | $2{\times}10^{-4}$，WSD 余弦衰减至 $2{\times}10^{-5}$ | 500 步 | — | 0.1 | 67M 个词元 |

:凭日志里的指标诊断优化失败（损失、裁剪前的梯度范数、裁剪所占比例，以及相对步长 $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$）。
:label:`tab_practice_symptoms`

| 日志里的症状 | 诊断 | 主要补救 |
|:--|:--|:--|
| 损失在最初几步发散，梯度范数爆炸（exploding gradient） | 步长超过初始的局部尖锐度（sharpness）$2/L$ | 加上线性预热，或做全局范数裁剪 |
| Adam 下损失停在高位；起初的相对权重更新 $>10\%$ | 冷启动（cold start）的一步破坏了初始化 | 加上线性预热（占总步数的 $1\%\text{--}5\%$） |
| 即便已经有了预热，Adam 下损失仍停在高位 | 峰值学习率 $\eta_0$ 过大 | 把 $\eta_0$ 降低 $2\text{--}3\times$ |
| 整个训练里，裁剪在 $>20\%\text{--}50\%$ 的步上触发 | 裁剪在充当恒定刹车 | 先降低 $\eta_0$，再去调 $\theta$ |
| 损失早早进入平台，步与步之间的方差（variance）很大 | 在当前的 $\eta / b$ 下停在平稳（stationary）噪声球里 | 令 $\eta_t \to 0$，用权重的指数移动平均来评估，或增大 $b$ |
| 损失以恒定斜率平滑下降，一直到最后一步 | 累积行程（cumulative travel）$B_T$ 预算不足 | 提高峰值 $\eta_0$，或增加总步数 $T$ |

照着 :numref:`tab_practice_recipes`，我们这样配置这个 $3.3\text{M}$ 参数的 `TinyLM`：

1. **批量大小：** $b = 256$ 条序列（硬件吞吐在这里饱和，并且与预热之后的梯度噪声尺度（gradient-noise scale）$b_{\text{noise}} \sim 100\text{--}200$ 相当）。
2. **优化器与防护：** AdamW，取 $(\beta_1, \beta_2) = (0.9, 0.95)$；解耦（decoupled）的权重衰减 $\lambda = 0.1$ 只加在二维的隐藏矩阵上（:numref:`subsec_adamw-what-not-to-decay`）；全局范数梯度裁剪取 $\theta = 1.0$；再加一个短窗口的权重指数移动平均（$\alpha = 0.995$）。
3. **峰值学习率的校准：** 在 $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ 上做三次 $300$ 步（全程的 $10\%$）试运行，定出最优的 $\eta_0 = 3 \times 10^{-3}$（被裁剪的步 $<5\%$，说明 $\theta = 1.0$ 只是在充当防护）。
4. **调度：** 先做 $60$ 步线性预热（占 $T = 3{,}000$ 的 $2\%$），再余弦衰减到零。验证损失因此比恒定学习率的基线（baseline）低 $0.05\text{--}0.06$ 奈特（种子之间的散布 $<0.01$ 奈特）。

先定义 `tiny_lm(seed)`，用来做出这个 $4$ 个块、宽度 $256$、$4$ 个注意力头的 `TinyLM`；再定义 `sample_lm(b)`，从训练文本里抽随机窗口，供噪声尺度的估计使用：

```{.python .input #practice-a-worked-configuration-1}
%%tab pytorch
def tiny_lm(seed):
    """A TinyLM of four blocks of width 256 on the GPU."""
    torch.manual_seed(seed)  # The initialization and the minibatch order
    return d2l.TinyLM(len(data.vocab), d_model=256, num_heads=4,
                      num_blks=4).to(d2l.try_gpu())

def sample_lm(b):  # b windows at random offsets in the training text
    starts = torch.randint(len(data.train) - data.num_steps, (b,))
    X, Y = data.windows(data.train, starts.numpy())
    return X.to(d2l.try_gpu()), Y.to(d2l.try_gpu())
```

```{.python .input #practice-a-worked-configuration-1}
%%tab jax
def tiny_lm(seed):
    """A TinyLM of four blocks of width 256."""
    return d2l.TinyLM(len(data.vocab), d_model=256, num_heads=4, num_blks=4,
                      rngs=nnx.Rngs(seed))

rng = np.random.default_rng(d2l.get_seed())

def sample_lm(b):  # b windows at random offsets in the training text, on the GPU
    X, Y = data.windows(data.train,
                        rng.integers(len(data.train) - data.num_steps, size=b))
    return jnp.asarray(X), jnp.asarray(Y)
```

驱动函数 `train(seed, schedule, num_steps)` 配置 AdamW，取 $(\beta_1, \beta_2) = (0.9, 0.95)$，权重衰减 $0.1$ 只加在二维的、非嵌入矩阵上，再用全局范数裁剪（`max_norm=1.0`）和权重的指数移动平均（`alpha=0.995`）把它包起来，并返回损失、在线模型、指数移动平均后的模型，以及裁剪比例：

```{.python .input #practice-a-worked-configuration-3}
%%tab pytorch
def train(seed, schedule, num_steps, max_norm=1.0, alpha=0.995):
    """AdamW with betas (0.9, 0.95) and weight decay 0.1 on the matrices at
    the rate schedule(t), clipped at max_norm, with an EMA of the weights;
    return the losses, the model, the EMA and the fraction of clipped steps."""
    model = tiny_lm(seed)
    matrices = [p for name, p in model.named_parameters()
                if p.ndim == 2 and 'emb' not in name]
    others = [p for name, p in model.named_parameters()
              if p.ndim != 2 or 'emb' in name]
    adamw = torch.optim.AdamW([{'params': matrices, 'weight_decay': 0.1},
                               {'params': others, 'weight_decay': 0.0}],
                              lr=1.0, betas=(0.9, 0.95))  # Times schedule
    scheduler = torch.optim.lr_scheduler.LambdaLR(adamw, schedule)
    ema = torch.optim.swa_utils.AveragedModel(
        model, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(alpha))
    adamw.register_step_post_hook(lambda *_: scheduler.step())
    adamw.register_step_post_hook(lambda *_: ema.update_parameters(model))
    optimizer = Clipped(adamw, model.parameters(), max_norm)
    losses = d2l.train_steps(model, data, optimizer, num_steps)
    clip_rate = (torch.stack(optimizer.norms) > max_norm).float().mean()
    return losses, model, ema, float(clip_rate)
```

```{.python .input #practice-a-worked-configuration-3}
%%tab jax
def decay_mask(params):  # True for the matrices, False for the rest
    return jax.tree_util.tree_map_with_path(
        lambda path, p: p.ndim == 2 and 'emb' not in str(path), params)

def train(seed, schedule, num_steps, max_norm=1.0, alpha=0.995):
    """AdamW with betas (0.9, 0.95) and weight decay 0.1 on the matrices at
    the rate schedule(t), clipped at max_norm, with an EMA of the weights;
    return the losses, the model, the EMA and the fraction of clipped steps."""
    model = tiny_lm(seed)
    adamw = optax.adamw(schedule, b1=0.9, b2=0.95, weight_decay=0.1,
                        mask=decay_mask)
    tx = optax.chain(clipped(adamw, num_steps, max_norm), ema_of_weights(alpha))
    optimizer = nnx.Optimizer(model, tx, wrt=nnx.Param)
    losses = d2l.train_steps(model, data, optimizer, num_steps)
    norms = optimizer.opt_state[0][0]['norms'][...]  # Recorded by clipped
    clip_rate = (norms > max_norm).mean()
    return losses, model, averaged(model, optimizer), float(clip_rate)
```

在 $b = 256$ 时，先测量初始化处的 `d2l.noise_scale`，再在 $\eta \in \{10^{-3}, 3 \times 10^{-3}, 10^{-2}\}$ 上跑三次 $300$ 步（全程的 $10\%$）代理试运行，选出峰值学习率 `peak`，并在这 $300$ 步之后重新估计 `noise_scale`：

```{.python .input #practice-a-worked-configuration-4}
%%tab pytorch, jax
data.batch_size = 256  # Where the throughput levels off
seed, short = new_seed(), {}
print('noise scale at initialization: '
      f'{d2l.noise_scale(tiny_lm(seed), sample_lm, b_small=8, b_big=256):.0f}')
for lr in [1e-3, 3e-3, 1e-2]:
    losses, model, _, clip_rate = train(seed, lambda t: lr, num_steps=300)
    short[lr] = (d2l.final_loss(losses), model)
    print(f'lr {lr:g}: loss {short[lr][0]:.3f} after 300 steps, '
          f'{clip_rate:.0%} of the steps clipped')
peak = min(short, key=lambda lr: short[lr][0])
print(f'peak rate {peak:g}; noise scale after its 300 steps: '
      f'{d2l.noise_scale(short[peak][1], sample_lm, b_small=8, b_big=256):.0f}')
```

最后，在两个随机种子上跑完完整的 $3{,}000$ 步，把配好的调度（`warmup_cosine(peak, 60, 3000)`）及其权重指数移动平均，与学习率恒定为 `peak` 的基线加以比较：

```{.python .input #practice-a-worked-configuration-5}
%%tab pytorch, jax
num_steps = 3000
val_loss = lambda model: math.log(d2l.lm_perplexity(model, data.val_dataloader()))
print(f'{"validation loss":<16}{"configured":>11}{"its EMA":>9}'
      f'{"clipped":>9}{"baseline":>10}{"gap":>7}')
results = []
for seed in [new_seed() for _ in range(2)]:
    _, model, ema, clip_rate = train(
        seed, warmup_cosine(peak, num_steps // 50, num_steps), num_steps)
    _, baseline, _, _ = train(seed, lambda t: peak, num_steps)
    results.append((val_loss(model), val_loss(baseline)))
    print(f'{"seed " + str(len(results)):<16}{results[-1][0]:11.3f}'
          f'{val_loss(ema):9.3f}{clip_rate:9.1%}{results[-1][1]:10.3f}'
          f'{results[-1][1] - results[-1][0]:7.3f}')
(c1, b1), (c2, b2) = results
print(f'spread between the seeds: configured {abs(c1 - c2):.3f}, '
      f'baseline {abs(b1 - b2):.3f}')
```

## 小结

**全局范数梯度裁剪**（$\mathbf{g} \leftarrow \min(1, \theta/\|\mathbf{g}\|_2)\mathbf{g}$）若只在早期或异常步的一小部分（$<5\%$）上触发，便充当**防护**：它防止随机梯度下降在一开始就爆炸，并保护 AdamW 的二阶矩缓冲区（buffer）$\mathbf{v}_t$ 不受梯度尖峰影响。若它持续触发，则说明 $\eta$ 过大，裁剪已经变成**刹车**。模型权重的**指数移动平均**（$\bar{\mathbf{x}}_t = \alpha\bar{\mathbf{x}}_{t-1} + (1-\alpha)\mathbf{x}_t$）抹平平稳噪声球里的起伏，却不改动在线轨迹；在恒定学习率的运行上，它的准确率与一次完整的余弦衰减相当。可靠的大规模训练把批量大小放在硬件吞吐已经饱和、并且靠近 $b_{\text{noise}}$ 的位置，使用 AdamW，取 $(\beta_1, \beta_2) = (0.9, 0.95)$，解耦的权重衰减 $\lambda = 0.1$ 只加在二维权重矩阵上，全局范数裁剪取 $\theta = 1.0$，用短全程校准峰值学习率，先做线性预热，再接余弦衰减或 WSD 冷却。

## 练习

1. [code] **裁剪的两种状态：防护与刹车。** 在 `TinyLM` 上用 `run`，取 $\eta = 1.0$，扫描 $\theta \in \{0.01, 0.1, 0.5, 1.0, 4.0, \infty\}$，记录最终损失和裁剪比例，并把裁剪与改用 $20$ 步或 $100$ 步线性预热（不再裁剪）加以比较。
   :exlabel:`ex_practice-clipping-regimes`

1. **Softmax 的 logit 漂移与 PaLM 的 $z$-损失。** 设输出 logit 为 $\mathbf{o} \in \mathbb{R}^V$，配分函数（partition function）为 $Z = \sum_{j=1}^V e^{o_j}$。证明交叉熵（cross-entropy）梯度的分量和为零（$\mathbf{1}^\top \nabla_{\mathbf{o}}\ell_{\text{CE}} = 0$）；再加上辅助惩罚 $10^{-4}\log^2 Z$ :cite:`chowdhery2022palm`，则会多出恢复梯度（restoring gradient）$2 \times 10^{-4}(\log Z)\,\mathbf{p}$，把 $\log Z$ 拉向 $0$，同时不改变 $\mathbf{p} = \operatorname{softmax}(\mathbf{o})$ 的均匀平移不变性（uniform-shift invariance）。
   :exlabel:`ex_practice-logit-drift`

1. [code] **权重指数移动平均的窗口与起始轮。** 在恒定的 $\eta = 0.3$ 下，对 `train_fashion` 扫描衰减 $\alpha \in \{0.9, 0.99, 0.999, 0.9999\}$ 和起始轮 `start` $\in \{0, 5, 10\}$，把准确率轨迹与按轮计的有效窗口 $1/(1-\alpha)$ 联系起来。
   :exlabel:`ex_practice-averaging-window`

1. [code] **消融这套配置实例。** ● 对 `train` 里那个 $4$ 个块、宽度 $256$ 的 `TinyLM`，用两个随机种子做消融（ablation）：（a）WSD 后期的线性衰减对照余弦衰减；（b）去掉预热，或去掉梯度裁剪；（c）把峰值学习率改到 $10^{-3}$ 或 $10^{-2}$；（d）在 $\alpha \in \{0.995, 0.999\}$ 上，评估恒定学习率基线的权重指数移动平均。
   :exlabel:`ex_practice-worked-configuration`

[讨论](https://d2l.discourse.group/t/36767)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9.10]{.kicker}

实践中的优化诊断与配方<br>**全局范数梯度裁剪 · 防护与刹车 · AdamW 的尖峰恢复 · 权重的指数移动平均 · 端到端配置**
:::
:::

::: {.slide title="生产环境里一次预训练的三根支柱（Three Pillars of a Production Pretraining Run）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 针对短暂失稳的防护：** 全局范数裁剪（$\theta = 1.0$）防止随机梯度下降在早期高曲率处爆炸，并保护 AdamW 的二阶矩 $\mathbf{v}_t$ 不受尖峰影响，同时配上 $\beta_2 = 0.95$ 和检查点回退。
- **2. 迭代平滑（权重的指数移动平均）：** 对在线权重做指数平均，抵消后期噪声球里的抖动，而不必令 $\eta_t \to 0$。
- **3. 短程代理校准：** 在全部步数的 $10\%$（$3{,}000$ 步中的 $300$ 步）上校准峰值 $\eta_0$ 和 $b_{\text{noise}}$，然后再启动完整的运行。
:::

::: {.col .fig .big}
@fig:ch09-opt-prac-three-pillars
:::
:::
:::

::: {.slide title="全局范数梯度裁剪：保住方向的封顶（Global-Norm Gradient Clipping: Direction-Preserving Cap）"}
[裁剪的机制]{.kicker}

::: {.cols .vc}
::: {.col}
全局范数梯度裁剪把全部参数上拼起来的梯度当作单独一个向量 $\mathbf{g} \in \mathbb{R}^d$，一旦它的欧氏范数 $\|\mathbf{g}\|_2$ 超过阈值 $\theta > 0$，就重新缩放：

$$\mathbf{g} \leftarrow \min\!\left(1,\; \frac{\theta}{\|\mathbf{g}\|_2}\right)\mathbf{g}$$

- **保住跨层的相对幅度：** 逐元素裁剪（elementwise clipping）会把每一层的方向扭成符号向量（sign vector）；全局范数裁剪则把每个参数的梯度乘上同一个标量 $\theta / \|\mathbf{g}\|_2 < 1$。
- **封住随机梯度下降的步长：** 在普通的随机梯度下降下，任何一次参数更新的欧氏长度都不会超过 $\eta\theta$。
:::

::: {.col .fig}
@-practice-gradient-clipping-1
:::
:::
:::

::: {.slide title="检验随机梯度下降在 η = 1.0 时发散的两个假设（Testing Two Hypotheses for SGD Divergence at η = 1.0）"}
[防护与刹车的实验]{.kicker}

::: {.cols .vc}
::: {.col}
- 为什么 `TinyLM` 上带动量（$\beta = 0.9$）的随机梯度下降在 $\eta = 0.3$ 时能训练，却在 $\eta = 1.0$ 时于 $20$ 步之内发散？
- **假设 A——最初的短暂尖锐：** $\eta = 1.0$ 只是在开头几步过大；$\theta = 1.0$ 的裁剪在**最初几十步**触发，然后归于沉寂（**防护**）。
- **假设 B——学习率全局过大：** $\eta$ 处处超过 $2/L$；裁剪在**几乎每一步**触发（$>50\text{--}100\%$，**恒定刹车**）。
:::

::: {.col .fig .big}
@fig:ch09-opt-prac-hypotheses
:::
:::
:::

::: {.slide title="裁剪只在 <2% 的步上触发，并救回 η = 1.0（Clipping Fires on <2% of Steps and Rescues η = 1.0）"}
[TinyLM 上的裁剪实测]{.kicker}

- 在两个随机种子上跑 $2{,}000$ 步，设置取 $(\eta, \theta) \in \{(1.0, \infty), (1.0, 1.0), (0.3, \infty), (3.0, 1.0)\}$，在 $\eta = 1.0$ 时证实了**假设 A**：
  - **当 $\eta = 1.0, \theta = \infty$：** 在 $20$ 步之内发散到 `inf`。
  - **当 $\eta = 1.0, \theta = 1.0$（防护）：** 裁剪只在 **$14\text{--}17$ 步（全部在第 $30$ 步之前）**触发，剩下的 $1{,}970$ 步里再也不触发（中位数 $\|\mathbf{g}_t\|_2 \approx 0.25$），并达到 **$1.61\text{--}1.63$ 奈特**（胜过未裁剪的 $\eta = 0.3$）。
  - **当 $\eta = 3.0, \theta = 1.0$（刹车）：** **每一步**都在触发，直到溢出，或停在 $100$ 奈特以上。

@!practice-a-nan-averted-2
:::

::: {.slide title="从训练日志里区分防护与刹车（Distinguishing a Guard from a Brake in Training Logs）"}
[如何设定裁剪阈值 θ]{.kicker}

::: {.cols .vc}
::: {.col}
- **健康的防护（$\eta = 1.0, \theta = 1.0$）：**
  - 在 **$<2\%\text{--}5\%$ 的步**上触发（开头的瞬态，或罕见的尖峰）；稳态中位数 $\|\mathbf{g}_t\|_2 \approx 0.25 \approx \theta/4$。
- **恒定刹车（$\eta = 3.0, \theta = 1.0$）：**
  - 在 **$>50\%\text{--}100\%$ 的步**上触发，把优化器变成步长固定的归一化下降（normalized descent）。
- **工程上的规则：** 裁剪若在 $>20\%\text{--}50\%$ 的步上触发，**先降低学习率 $\eta$**，再去调 $\theta$。
:::

::: {.col .fig .big}
@fig:ch09-opt-prac-guard-vs-brake
:::
:::
:::

::: {.slide title="为什么 AdamW 下的裁剪保护的是二阶矩 v_t（Why Clipping Under AdamW Protects the Second Moment v_t）"}
[AdamW 的尖峰动力学]{.kicker}

::: {.cols .vc}
::: {.col}
- **眼前这一步本来就有界：** 在 AdamW 里，尖峰 $g_t \gg \sqrt{v_{t-1}}$ 同时出现在 $\mathbf{m}_t$ 和 $\sqrt{\mathbf{v}_t}$ 中，于是 $|\Delta x_t| \approx \eta\frac{1-\beta_1}{\sqrt{1-\beta_2}} \le 3.16\eta$。
- **裁剪保护的是分母里的状态 $\mathbf{v}_t$：**
  - 一次未裁剪的 $100\times$ 尖峰把 $(1-\beta_2)10^4$ 注入 $v_t$：在 $\beta_2 = 0.999$ 时，$v_t$ 跃升 $11\times$，随后的有效学习率缩到 $30\%$，并持续 **$2{,}300$ 步**。
  - 在中位数范数的 $\theta = 4\times$ 处裁剪，注入被压到 $2\%$ 以下，而 **$\beta_2 = 0.95$** 把恢复时间缩短 $20\times$（$\sim 120$ 步）。
:::

::: {.col .fig .big}
@fig:ch09-opt-prac-adamw-v-spike
:::
:::
:::

::: {.slide title="操作上的尖峰恢复与 softmax 的 z-损失（Operational Spike Recovery and Softmax z-Loss）"}
[挺过训练中途的失稳]{.kicker}

::: {.cols .vc}
::: {.col}
- **训练中途为什么会冒出尖峰（PaLM，Chowdhery 等人，2022）：** 参数状态正好处于临界，又碰上一个特定的异常数据批量。
- **操作上的恢复流程：**
  1. **回退**到尖峰之前 $\sim 100$ 步的检查点（恢复权重、$\mathbf{m}_t, \mathbf{v}_t$ 和步数 $t$）。
  2. **跳过**尖峰周围的 $200\text{--}500$ 个小批量。
- **Softmax 的 $z$-损失（$10^{-4}\log^2 Z$）：** 经由恢复梯度 $2{\times}10^{-4}(\log Z)\mathbf{p}$ 使 $\log Z \to 0$，而不改变 $\mathbf{p}$。
:::

::: {.col .fig .big}
@fig:ch09-opt-prac-spike-rewind
:::
:::
:::

::: {.slide title="权重平均（指数移动平均）：抹平噪声球（Weight Averaging (EMA): Smoothing the Noise Ball）"}
[Polyak–Ruppert 迭代平均]{.kicker}

::: {.cols .vc}
::: {.col}
- 只要学习率 $\eta$ 不为零，在线权重 $\mathbf{x}_t$ 就只是从平稳噪声球里抽出的一个样本（§{sec_sgd}）。
- 以衰减 $\alpha \in [0.99, 0.9999]$ 为在线参数维护**指数移动平均** $\bar{\mathbf{x}}_t$（Polyak 与 Juditsky，1992）：
  $$\bar{\mathbf{x}}_t = \alpha\,\bar{\mathbf{x}}_{t-1} + (1 - \alpha)\,\mathbf{x}_t$$
  在拖尾窗口 **$\tau_{\text{EMA}} = \frac{1}{1 - \alpha}$ 步**上取平均，而不改变在线的训练轨迹。
- **如何选择 $\alpha$ 和起始步：** $\tau_{\text{EMA}}$ 必须超过噪声球的自相关时间 $\frac{1}{\eta\lambda_{\text{curv}}}$（例如 $\alpha = 0.999 \implies 1{,}000$ 步），而且平均应当在最初的快速下降阶段之后才开始，这样早期的高损失权重才不会把平均拖住。
:::

::: {.col .fig}
@-practice-weight-averaging-4
:::
:::
:::

::: {.slide title="FashionCNN 上恒定学习率的权重指数移动平均与在线权重（Constant-Rate Weight EMA vs. Live Weights on FashionCNN）"}
[去掉一轮与一轮之间的抖动]{.kicker}

::: {.cols .vc}
::: {.col}
- 用普通的随机梯度下降、恒定学习率 $\eta = 0.3$，把 `FashionCNN` 训练 $15$ 轮（每轮 $235$ 步 $= 3{,}525$ 步）：
  - **在线权重（蓝色）：** 在噪声球里弹跳，最后五轮的**测试准确率带宽有好几个百分点**，落在 $\approx 91\%$ 之下，偶尔还会有更深的单轮下跌。
  - **权重的指数移动平均（$\alpha = 0.999$，从第 5 轮开始，橙色）：** 沿着这条带的上沿平滑升到**大约 $91\%$ 的测试准确率**，与完整的余弦衰减轨迹（绿色）相当。
:::

::: {.col .fig}
@!practice-weight-averaging-3
:::
:::
:::

::: {.slide title="权重的指数移动平均不必降低 η 就能追上余弦衰减（Weight EMA Matches Cosine Decay Without Lowering η）"}
[两个随机种子的定量比较]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 `FashionCNN` 上、两个随机种子之间，比较恒定学习率的随机梯度下降（$\eta = 0.3$）与余弦衰减（$\eta: 0.3 \to 0$）：
  - **恒定学习率下：** 指数移动平均把最终测试准确率比嘈杂的在线检查点提高大约 $0.5\text{--}2$ 个百分点，与一次完整余弦衰减的 **$\approx 91\%$** 准确率相当。
  - **余弦衰减到零之后：** 在线权重已经停在噪声球的中心（$\eta_T = 0$），因此在一次完全衰减的运行之上再取指数移动平均，不会再有增益（或者落后零点几个百分点）。
- **何时使用权重的指数移动平均：** 在恒定学习率或 WSD 平台期的训练中，不必等待一条冷却分支，任何一步都能拿到可用的模型（在语言模型上，它收回冷却增益的一部分，而不是全部；Hägele 等人，2024）。
:::

::: {.col .fig}
@!practice-weight-averaging-2
:::
:::
:::

::: {.slide title="已发表的前沿预训练配方：哪些地方一致（Published Frontier Pretraining Recipes: What Agrees）"}
[业界的参考配置]{.kicker}

::: {.cols .vc}
::: {.col}
- **DeepSeek-V3 671B、OLMo 2 7B 和 Kimi K2 1T 在它们发表了数值的地方都一致（Llama 3 405B 没有报告 $\beta$、$\theta$ 或 $\lambda$）：**
  - **矩：** $(\beta_1, \beta_2) = (0.9, 0.95)$，以便尖峰之后尽快恢复。
  - **解耦的权重衰减：** 只在二维矩阵上取 $\lambda = 0.1$（偏置（bias）和一维范数豁免；OLMo 2 还豁免嵌入）。
  - **全局范数裁剪：** $\theta = 1.0$。
  - **调度与批量策略：** $500\text{--}8{,}000$ 步预热，加上余弦或 WSD 冷却，降到 $0.01\text{--}0.1\eta_0$，并配上数百万词元的批量爬升。
:::

::: {.col .fig .big}
@fig:ch09-opt-prac-frontier-recipes
:::
:::
:::

::: {.slide title="诊断手册：从日志里读出失败的特征（Diagnostic Playbook: Reading Failure Signatures in Logs）"}
[从遥测到行动]{.kicker}

::: {.cols .vc}
::: {.col}
- **始终记录 4 条曲线：** 损失、裁剪前的 $\|\mathbf{g}_t\|_2$、裁剪指示（$\|\mathbf{g}_t\|_2 > \theta$），以及相对步长 $\|\Delta\mathbf{W}\|_{\text{RMS}}/\|\mathbf{W}\|_{\text{RMS}}$：
  - **在第 1–20 步爆炸 / 第 1 步的跳跃 $>10\%$：** 加上线性预热（$1\text{--}5\%$）和裁剪（$\theta = 1.0$）。
  - **预热之后仍停在高位，或裁剪 $>20\%$：** 峰值 $\eta_0$ 过高 $\to$ **把 $\eta_0$ 降低 $2\text{--}3\times$**。
  - **带着很大的抖动进入平台：** 令 $\eta_t \to 0$，使用权重的指数移动平均，或增大 $b$。
  - **到第 $T$ 步仍是恒定斜率：** 预算不足的 $B_T \to$ 提高 $\eta_0$ 或延长 $T$。
:::

::: {.col .fig .big}
@fig:ch09-opt-prac-diagnostic-tree
:::
:::
:::

::: {.slide title="案例：配置一个 3.3 百万参数的 TinyLM（Case Study: Configuring a 3.3M-Parameter TinyLM）"}
[把全部 10 节合到一起]{.kicker}

::: {.cols .vc}
::: {.col}
我们为一个新的、$4$ 个块、宽度 $256$、$4$ 个注意力头的 `TinyLM` 配置 $3{,}000$ 步训练（$3.3\text{M}$ 个参数，比我们那个 $2$ 个块的模型大 $7\times$），而不必在一张网格上把完整的 $3{,}000$ 步运行重复多遍：

1. **批量大小（$b = 256$ 条序列）：** 选在 GPU 吞吐饱和、并且与预热之后的 $b_{\text{noise}} \sim 100$ 相当的地方。
2. **优化器与防护：** AdamW，取 $(\beta_1, \beta_2) = (0.9, 0.95)$，解耦的权重衰减 $\lambda = 0.1$ 只加在二维矩阵上，全局范数裁剪 $\theta = 1.0$，以及权重的指数移动平均（$\alpha = 0.995$）。
3. **短程的峰值学习率校准（预算的 $10\%$）：** 在 $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}\}$ 上各扫 $300$ 步。
4. **调度：** $60$ 步线性预热（$2\%$）+ 余弦衰减到零。
:::

::: {.col .fig}
@-practice-a-worked-configuration-3
:::
:::
:::

::: {.slide title="用 300 步的代理运行校准峰值学习率与噪声尺度（300-Step Proxy Calibration of Peak LR and Noise Scale）"}
[全程 10% 的校准]{.kicker}

::: {.cols .vc}
::: {.col}
- 启动 $3{,}000$ 步的运行之前，我们在 $\eta \in \{10^{-3}, 3{\times}10^{-3}, 10^{-2}\}$ 上执行三次 $300$ 步的试运行（一共 $900$ 步，相当于一次完整运行的 $30\%$）：
  - **$\eta = 10^{-3}$：** 偏慢（$\approx 1.88$ 奈特，有 $2\text{--}3\%$ 被裁剪）。
  - **$\eta = 3 \times 10^{-3}$：** **最优（$\approx 1.75$ 奈特，$3\%$ 的步被裁剪，是健康的防护）**。
  - **$\eta = 10^{-2}$：** 停在 $\approx 2.5$ 奈特（$6\%$ 被裁剪）。
- **噪声尺度的核对：** $b_{\text{noise}}$ 从第 0 步的 $\approx 2$ 条序列增长到第 300 步的 $\sim 150$ 条序列，说明 $b = 256$ 坐落在临界批量大小（critical batch size）的拐点附近。
:::

::: {.col .fig}
@!practice-a-worked-configuration-4
:::
:::
:::

::: {.slide title="跨随机种子的完整 3,000 步核验（Full 3,000-Step Verification Across Seeds）"}
[配好的配方对照恒定学习率基线]{.kicker}

::: {.cols .vc}
::: {.col}
- 在校准得到的峰值学习率 $\eta_0 = 3 \times 10^{-3}$ 上，用两个独立的随机种子跑完整的 $3{,}000$ 步预热加余弦调度：
  - **配好的配方：** 达到 **$\approx 1.25$ 的验证奈特**，比恒定学习率基线（$\approx 1.30$）好出 **$0.05\text{--}0.06$ 奈特**（是种子之间 $<0.01$ 奈特散布的好几倍）。
  - **防护的核验：** 裁剪只在 **$0.5\text{--}0.6\%$ 的步**上触发（$3{,}000$ 步中的 $\sim 15\text{--}18$ 步）。
  - **衰减之后的指数移动平均：** 与在线权重的差别在 $0.001$ 奈特以内，因为余弦衰减已经使 $\eta_T \to 0$。
:::

::: {.col .fig}
@!practice-a-worked-configuration-5
:::
:::
:::

::: {.slide title="概念检查：裁剪、尖峰恢复与权重平均（Concept Check: Clipping, Spike Recovery, and Weight EMA）"}
[检验你的理解]{.kicker}

诊断并解决下面每一个实际的训练情形：

1. **诊断一次停住的 AdamW 运行：** 在 $3.3\text{M}$ 参数的 `TinyLM` 上，取 $\eta = 10^{-2}$、裁剪阈值 $\theta = 1.0$，损失停在 $2.5$ 奈特附近，裁剪在 $6\%$ 的步上触发，频率是更小学习率下的两倍。有人提议把裁剪阈值降到 $\theta = 0.2$，把步长缩短。这样能消除这次停住吗？
2. **AdamW 二阶矩的恢复时间：** 假设一次未裁剪的、幅度为正常值 $100\times$ 的梯度尖峰打中 AdamW，并使 $v_t$ 乘上 $1 + (1-\beta_2)10^4$。这份多余的贡献要衰减到 $e^{-3} \approx 5\%$，在 $\beta_2 = 0.999$ 和 $\beta_2 = 0.95$ 下各需要多少步？
3. **权重的指数移动平均何时增益为零？** 在最后那张 $3{,}000$ 步的核验表里，为什么配好的运行的在线权重和它的权重指数移动平均，验证损失会相同到 $0.001$ 奈特以内？
:::

::: {.slide title="概念检查：裁剪、尖峰恢复与权重平均（答案）（Concept Check: Clipping, Spike Recovery, and Weight EMA (answers)）"}
[检验你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. **不能。** AdamW 用 $\sqrt{\hat{\mathbf{v}}_t}$ 去除 $\hat{\mathbf{m}}_t$，因此用更紧的全局裁剪阈值 $\theta = 0.2$ 去缩放 $\mathbf{g}_t$，会同时缩放分子和分母，稳态下每个坐标的步长 $\approx \eta$ 并不改变。必须**降低学习率 $\eta$**（例如降到 $3 \times 10^{-3}$）。
2. 衰减到 $e^{-3}$ 需要 $3\,\tau_2 = \frac{3}{1 - \beta_2}$ 步：**$\beta_2 = 0.999$ 时为 $3{,}000$ 步**，而 **$\beta_2 = 0.95$ 时只有 $60$ 步**（恢复快 $50\times$）。
3. 因为配好的运行以**余弦衰减到 $\eta_T = 0$** 结束，噪声球在最后几步已经缩到零；权重的指数移动平均真正发挥作用，是在评估**未经冷却的恒定学习率检查点，或 WSD 平台期的检查点**的时候。
:::
:::

::: {.slide title="小结：实践中的优化诊断与配方（Summary: Practical Optimization Diagnostics and Recipes）"}
[要点]{.kicker}

| 操作支柱 | 数学规则 / 机制 | 健康的遥测目标 | 在生产中的作用 |
| :--- | :--- | :--- | :--- |
| **全局范数裁剪** | $\mathbf{g} \leftarrow \min\!\left(1, \frac{\theta}{\|\mathbf{g}\|_2}\right)\mathbf{g}$（$\theta = 1.0$） | 在 $<2\%\text{--}5\%$ 的步上触发（防护）；若 $>20\%$，则降低 $\eta$ | 封住早期的随机梯度下降步；保护 AdamW 的 $\mathbf{v}_t$ 不受尖峰影响 |
| **$\beta_2 = 0.95$ 与回退** | $\tau_2 = \frac{1}{1-\beta_2} = 20$ 步（对照 $0.999$ 时的 $1{,}000$ 步） | 出现尖峰时回退 $\sim 100$ 步，并跳过 $200\text{--}500$ 个批量 | 防止单次尖峰让 $\sqrt{\hat{\mathbf{v}}_t}$ 瘫痪 $2{,}300$ 步 |
| **权重平均（指数移动平均）** | $\bar{\mathbf{x}}_t = \alpha\bar{\mathbf{x}}_{t-1} + (1-\alpha)\mathbf{x}_t$（$\alpha \in [0.995, 0.9999]$） | 窗口 $\frac{1}{1-\alpha} > \frac{1}{\eta\lambda_{\text{curv}}}$；在早期下降之后再开始 | 在恒定学习率的轨迹上，准确率与余弦衰减相当 |
| **短程校准** | 在 $10\%$ 的全程上扫描 $\eta_0$（$3{,}000$ 步中的 $300$ 步） | 把 $\eta_0$ 选在失速阈值的 $3\times$ 之下；核对 $b_{\text{noise}}$ | 用单次完整训练 $30\%$ 的步数校准峰值学习率 |
| **现代的默认配方** | AdamW $(0.9, 0.95)$，只在矩阵上 $\lambda = 0.1$，裁剪 $1.0$ | $1\text{--}5\%$ 的线性预热 + 余弦或 WSD 衰减到 $\le 0.1\eta_0$ | 在 Transformer 和现代深度网络上都可以作为可靠的基线 |
:::

