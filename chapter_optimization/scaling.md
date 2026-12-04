# 放大规模（Scaling Up）
:label:`sec_scaling`

神经网络（neural network）在小规模上开发，在大规模上部署。一次数十亿参数（parameter）的预训练（pretraining）运行承担不起对学习率（learning rate）做网格搜索（grid search），实践者于是在同一架构（architecture）族的小型**代理模型（proxy model）**上调节超参数（hyperparameter），再把它们迁移到目标规模。

在深度学习（deep learning）框架（framework）默认使用的**标准参数化（standard parametrization）**（SP）下，层（layer）权重（weight）以方差（variance）$1/\text{fan-in}$ 初始化（initialization），并且所有层共用一个全局学习率 $\eta$，最优学习率*不会随模型宽度（width）迁移*。随着层的宽度 $n$ 增大，单步 Adam 会把隐藏层（hidden layer）的预激活（pre-activation）改变 $O(\eta n)$，因为矩阵向量积 $\Delta\mathbf{W}\,\mathbf{h}$ 中的 $n$ 项与传入的激活（activation）$\mathbf{h}$ 同号对齐。因此，模型变宽时，最优学习率向下漂移。

**极大更新参数化（maximal update parametrization）**（$\mu\text{P}$，:citet:`Yang.Hu.2021,Yang.Hu.Babuschkin.ea.2022`）按每一层扇入（fan-in）与扇出（fan-out）的增长，缩放该层的学习率与输出乘数（output multiplier），从而消除这一漂移，并保证宽度 $n \to \infty$ 时每一个隐藏层经历的特征（feature）更新都是 $\Theta(1)$。本节在多层感知机（multilayer perceptron, MLP）宽度的 $64\times$ 范围（$n = 128$ 到 $8{,}192$）内测量标准参数化下的学习率漂移，推导第一步的缩放规则，实现 $\mu\text{P}$，用单步**坐标检查（coordinate check）** :cite:`Yang.Hu.Babuschkin.ea.2022,Dey.Anthony.Hestness.2024` 加以验证，演示跨宽度的零样本（zero-shot）学习率迁移（learning-rate transfer），再把这些规则推广到 Transformer、谱范数（spectral norm）优化器（optimizer）以及深度。

```{.python .input #scaling-scaling-up}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #scaling-scaling-up}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #scaling-scaling-up-1}
%%tab pytorch, jax
import random
```

## 标准参数化下的学习率与宽度（Learning Rate and Width Under Standard Parametrization）

### 一族宽度与学习率漂移（A Family of Widths and Learning-Rate Drift）
:label:`subsec_scaling-sweep`

考虑 Fashion-MNIST 上一个三隐藏层的修正线性单元（rectified linear unit, ReLU）多层感知机，其隐藏宽度 $n$ 在 $\{128, 512, 2048, 8192\}$ 中取值（参数量从 $1.35 \times 10^5$ 到 $1.41 \times 10^8$）。注意每个权重矩阵如何随 $n$ 缩放：

* **输入层（input layer）（`fc_in`，$784 \to n$）：** 扇入固定（$784$），扇出随 $n$ 增长。
* **隐藏层（`fc_h1`、`fc_h2`，$n \to n$）：** 扇入与扇出都随 $n$ 增长。
* **输出读出（readout）（`fc_out`，$n \to 10$）：** 扇入随 $n$ 增长，扇出固定（$10$）。

在标准参数化（SP）下，每个权重矩阵都从 $\mathcal{N}(0, 1/\text{fan-in})$ 初始化，偏置（bias）初始化为零，所有参数共用一个 Adam 学习率 $\eta$。我们先把 $60{,}000$ 张 Fashion-MNIST 训练（training）图像展平并归一化（normalization），放到加速器上：

```{.python .input #scaling-a-family-of-widths-1}
%%tab pytorch
fashion = d2l.FashionMNIST()
device = d2l.try_gpu()
X = (fashion.train.data.float().reshape(-1, 784) / 255).to(device)
Y = fashion.train.targets.to(device)
```

```{.python .input #scaling-a-family-of-widths-1}
%%tab jax
fashion = d2l.FashionMNIST()
X = jnp.asarray(fashion.train[0], dtype=jnp.float32).reshape(-1, 784) / 255
Y = jnp.asarray(fashion.train[1], dtype=jnp.int32)
```

接下来定义 `MLP(width)`，各层为 $784 \to n \to n \to n \to 10$，以标准差（standard deviation）$\text{fan-in}^{-1/2}$ 初始化，全部参数共用一个 Adam 学习率：

```{.python .input #scaling-a-family-of-widths-2}
%%tab pytorch
class MLP(nn.Module):
    """A three-hidden-layer ReLU network under standard parametrization."""
    def __init__(self, width):
        super().__init__()
        self.fc_in = nn.Linear(784, width)
        self.fc_h1 = nn.Linear(width, width)
        self.fc_h2 = nn.Linear(width, width)
        self.fc_out = nn.Linear(width, 10)
        for lin in (self.fc_in, self.fc_h1, self.fc_h2, self.fc_out):
            nn.init.normal_(lin.weight, std=lin.in_features ** -0.5)
            nn.init.zeros_(lin.bias)

    def features(self, X):
        h = F.relu(self.fc_h1(F.relu(self.fc_in(X))))
        return F.relu(self.fc_h2(h))

    def forward(self, X):
        return self.fc_out(self.features(X))

    def configure_adam(self, lr):
        return torch.optim.Adam(self.parameters(), lr)
```

```{.python .input #scaling-a-family-of-widths-2}
%%tab jax
class MLP(nnx.Module):
    """A three-hidden-layer ReLU network under standard parametrization."""
    def __init__(self, width, *, rngs):
        init = nnx.initializers.variance_scaling(1.0, 'fan_in', 'normal')
        self.fc_in = nnx.Linear(784, width, kernel_init=init, rngs=rngs)
        self.fc_h1 = nnx.Linear(width, width, kernel_init=init, rngs=rngs)
        self.fc_h2 = nnx.Linear(width, width, kernel_init=init, rngs=rngs)
        self.fc_out = nnx.Linear(width, 10, kernel_init=init, rngs=rngs)

    def features(self, X):
        h = nnx.relu(self.fc_h1(nnx.relu(self.fc_in(X))))
        return nnx.relu(self.fc_h2(h))

    def __call__(self, X):
        return self.fc_out(self.features(X))

    def configure_adam(self, lr):
        return nnx.Optimizer(self, optax.adam(lr), wrt=nnx.Param)
```

为测量最优学习率如何随宽度 $n$ 变化，`train_mlp` 用 Adam 把 `arch(width)` 训练 $400$ 步（$b = 512$），并返回最后 $50$ 步的平均损失（loss）（发散的运行截断在 $2.5$）：

```{.python .input #scaling-a-family-of-widths-3}
%%tab pytorch
def train_step(model, optimizer, Xb, Yb):
    loss = F.cross_entropy(model(Xb), Yb)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    return loss.detach()

def train_mlp(arch, width, lr, seed, num_steps=400, batch_size=512):
    torch.manual_seed(seed)
    model = arch(width).to(device)
    optimizer = model.configure_adam(lr)
    idx = torch.as_tensor(np.random.default_rng(seed).integers(
        0, X.shape[0], (num_steps, batch_size)), device=device)
    losses = torch.stack([train_step(model, optimizer, X[i], Y[i])
                          for i in idx])
    v = float(losses[-50:].mean())  # Mean minibatch loss of the last 50 steps
    return min(v, 2.5) if math.isfinite(v) else 2.5
```

```{.python .input #scaling-a-family-of-widths-3}
%%tab jax
@nnx.jit
def train_step(model, optimizer, Xb, Yb):
    def loss_fn(model):
        return optax.softmax_cross_entropy_with_integer_labels(
            model(Xb), Yb).mean()
    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss

def train_mlp(arch, width, lr, seed, num_steps=400, batch_size=512):
    model = arch(width, rngs=nnx.Rngs(seed))
    step = nnx.cached_partial(train_step, model, model.configure_adam(lr))
    idx = jnp.asarray(np.random.default_rng(seed).integers(
        0, X.shape[0], (num_steps, batch_size)))
    losses = jnp.stack([step(X[i], Y[i]) for i in idx])
    v = float(losses[-50:].mean())  # Mean minibatch loss of the last 50 steps
    return min(v, 2.5) if math.isfinite(v) else 2.5
```

辅助函数 `sweep`、`print_optimum` 与 `plot_sweep` 在宽度、学习率和随机种子（seed）的网格上评估 `train_mlp`，拟合最优学习率 $\eta^\star(n)$ 对 $n$ 的对数–对数斜率（log–log slope），并画出按种子平均的损失曲线：

```{.python .input #scaling-learning-rate-sweep-1}
%%tab pytorch, jax
def sweep(arch, widths, lrs, seeds):
    """Score of every width and learning rate, one column per seed."""
    return {w: np.array([[train_mlp(arch, w, lr, s) for s in seeds]
                         for lr in lrs]) for w in widths}

def print_optimum(loss, lrs):
    """Best rate of the seed-averaged loss per width; slope in log-log."""
    widths = list(loss)
    best = [lrs[loss[w].mean(1).argmin()] for w in widths]
    slope = np.polyfit(np.log(widths), np.log(best), 1)[0]
    print('best lr:', '  '.join(f'{lr:.1e}' for lr in best),
          f'   slope {slope:+.2f}')

def plot_sweep(loss, lrs):
    d2l.plot(lrs, [l.mean(1) for l in loss.values()], 'learning rate',
             'training loss', xscale='log', ylim=[0.2, 0.8],
             legend=[f'width {w}' for w in loss])
```

现在对 `MLP` 运行 `sweep`，宽度取 $n \in \{128, 512, 2048, 8192\}$，$10$ 个对数间隔的学习率 $\eta \in \{2^{-14}, \ldots, 2^{-5}\}$，共用两个种子：

```{.python .input #scaling-the-sweep}
%%tab pytorch, jax
widths = [128, 512, 2048, 8192]
lrs = [2.0 ** k for k in range(-14, -4)]
seeds = [random.getrandbits(32) for _ in range(2)]  # Shared by every sweep
sp_loss = sweep(MLP, widths, lrs, seeds)
print_optimum(sp_loss, lrs)
plot_sweep(sp_loss, lrs)
```

在标准参数化下，U 形损失曲线随着宽度增大而稳步左移：最优学习率下降 $16$–$32\times$（从宽度 $128$ 处的 $\sim 3.9 \times 10^{-3}$，到宽度 $8{,}192$ 处的 $\sim 1$–$2 \times 10^{-4}$，对数–对数斜率为 $-0.7$ 到 $-0.8$）。把宽度 $128$ 的最优学习率直接用到宽度 $8{,}192$ 的模型上，会把它推到这条曲线不稳定右支的高处，从而抵消参数量增大 $1{,}000\times$ 所带来的好处。

### 第一步 Adam 上的最优学习率漂移（Optimal Learning Rate Drift on the First Adam Step）

要看出 $\eta^\star$ 为什么必须随宽度 $n$ 下降，考虑一个方形的隐藏权重矩阵 $\mathbf{W} \in \mathbb{R}^{n \times n}$，它把激活向量（vector）$\mathbf{h} \in \mathbb{R}^n$ 映成 $\mathbf{z} = \mathbf{W}\mathbf{h}$。初始化时 $W_{ij} \sim \mathcal{N}(0, 1/n)$ 与 $\mathbf{h}$ 独立，因此每个坐标 $z_i$ 的方差都是 $\Theta(1)$，与 $n$ 无关。

对单个样本（example），反向传播（backpropagation）得到的输出梯度（gradient）为 $\boldsymbol{\delta} = \partial \ell / \partial \mathbf{z}$，权重梯度则是外积（outer product）$\mathbf{G} = \boldsymbol{\delta}\mathbf{h}^\top$。在第 $1$ 步，Adam 经过偏差校正（bias-corrected）的更新是 $\Delta\mathbf{W} = -\eta\,\operatorname{sign}(\mathbf{G}) = -\eta\,\operatorname{sign}(\boldsymbol{\delta})\operatorname{sign}(\mathbf{h})^\top$。在同一个激活向量 $\mathbf{h}$ 上求值，预激活 $z_i$ 由此产生的改变为

$$
\begin{aligned}
(\Delta\mathbf{W}\, \mathbf{h})_i
&= -\eta \sum_{j=1}^{n} \operatorname{sign}(\delta_i h_j)\, h_j
= -\eta\, \operatorname{sign}(\delta_i) \sum_{j=1}^{n} |h_j| \\
&= -\eta\, \operatorname{sign}(\delta_i)\, n\, \overline{|h|},
\end{aligned}
$$
:eqlabel:`eq_scaling_first_step`

其中 $\overline{|h|} = \frac{1}{n}\sum_{j=1}^n |h_j| = \Theta(1)$。因为 $\Delta W_{ij}$ 与 $h_j$ 相关，和式中的全部 $n$ 项同号，于是相干相加（$O(n)$），而不是像随机符号的初始化项那样互相抵消（$O(\sqrt{n})$）。要让特征更新 $(\Delta\mathbf{W}\,\mathbf{h})_i = \Theta(1)$ 不随宽度 $n$ 改变，扇入为 $n$ 的隐藏矩阵，其学习率必须按 **$\eta \propto 1/n$** 缩放（对数–对数斜率为 $-1$；完整多层感知机上 $-0.7$ 到 $-0.8$ 的经验斜率，反映的是 $n \times n$ 隐藏矩阵，与扇入固定的输入层及偏置之间的折中）。

## 极大更新参数化（Maximal Update Parametrization, $\mu\text{P}$）

### $\mu\text{P}$ 的缩放规则（The $\mu\text{P}$ Scaling Rules）

与其把一个全局学习率强加给扇入缩放各不相同的层，**极大更新参数化**（$\mu\text{P}$，:citet:`Yang.Hu.2021,Yang.Hu.Babuschkin.ea.2022`）借助**宽度乘数（width multiplier）** $m = n / n_{\text{base}}$，相对一个参照**基准宽度（base width）** $n_{\text{base}}$ 来缩放每一层（:numref:`tab_mup-rules`）：

1. **输入权重与一维偏置/归一化参数（扇入固定）：** 初始方差 $1/\text{fan-in}$ 与学习率 $\eta$ 保持不变。
2. **隐藏矩阵（扇入与扇出 $\propto n$）：** 初始方差保持 $1/\text{fan-in} = 1/n$，并把 Adam 学习率缩放为 **$\eta / m$**，于是在每一个宽度上都有 $(\eta / m)\,n\,\overline{|h|} = \eta\,n_{\text{base}}\,\overline{|h|} = \Theta(1)$。
3. **输出读出矩阵（扇入 $\propto n$，扇出固定）：** 因为 $\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$ 与 $\mathbf{W}_{\text{out}}\,\Delta\mathbf{h}$ 都把 $n$ 个相关项求和后送入输出 logit，$\mathbf{W}_{\text{out}}$ 的元素量级必须是 $O(1/n)$，而不是 $O(1/\sqrt{n})$。把未缩放权重的初始化方差固定在 $1/n_{\text{base}}$，在前向传播（forward pass）中把输出 logit 乘以 **$1/m$**，并把 Adam 学习率保持为 $\eta$，就能使有效输出权重及其更新都按 $O(1/n)$ 缩放，从而在每一个宽度上产生 $\Theta(1)$ 的 logit 更新。

:Adam 的极大更新参数化（$\mu\text{P}$）规则，相对基准宽度 $n_{\textrm{base}}$，宽度乘数为 $m = n/n_{\textrm{base}}$。
:label:`tab_mup-rules`

| 参数组 | 初始方差 | Adam 学习率 | 前向乘数 |
|:--|:--|:--|:--|
| 输入权重与全部偏置 | $1/\textrm{fan-in}$（偏置为 $0$） | $\eta$ | $1$ |
| 隐藏矩阵（$n \times n$） | $1/\textrm{fan-in} = 1/n$ | $\eta / m$ | $1$ |
| 输出读出（$n \times d_{\text{out}}$） | $1/n_{\textrm{base}}$ | $\eta$ | $1/m$ |

```{.python .input #scaling-the-rules}
%%tab pytorch
class MuMLP(MLP):
    """The same network under muP, relative to a width-8,192 base."""
    def __init__(self, width, base_width=8192):
        super().__init__(width)
        self.m = width / base_width
        # Rule 3: output init variance 1/base_width at every width
        with torch.no_grad():
            self.fc_out.weight.mul_(self.m ** 0.5)

    def forward(self, X):
        # Rule 3: scale the output matrix's logits; the bias is untouched
        return self.fc_out(self.features(X) / self.m)

    def configure_adam(self, lr):
        hidden = [self.fc_h1.weight, self.fc_h2.weight]
        rest = [p for p in self.parameters()
                if not any(p is q for q in hidden)]
        return torch.optim.Adam([
            {'params': rest, 'lr': lr},
            {'params': hidden, 'lr': lr / self.m}])  # Rule 2: hidden LR / m
```

```{.python .input #scaling-the-rules}
%%tab jax
class MuMLP(MLP):
    """The same network under muP, relative to a width-8,192 base."""
    def __init__(self, width, base_width=8192, *, rngs):
        super().__init__(width, rngs=rngs)
        self.m = width / base_width
        # Rule 3: output init variance 1/base_width at every width
        self.fc_out.kernel[...] *= self.m ** 0.5

    def __call__(self, X):
        # Rule 3: scale the output matrix's logits; the bias is untouched
        return self.fc_out(self.features(X) / self.m)

    def configure_adam(self, lr):
        def label(path, _):
            name = jax.tree_util.keystr(path)
            return 'hidden' if 'fc_h' in name and 'kernel' in name else 'rest'
        tx = optax.multi_transform(
            {'hidden': optax.adam(lr / self.m),  # Rule 2: hidden LR / m
             'rest': optax.adam(lr)},
            lambda params: jax.tree_util.tree_map_with_path(label, params))
        return nnx.Optimizer(self, tx, wrt=nnx.Param)
```

*（设定 `base_width=8192`，使 `MuMLP` 在最大宽度 $n = 8{,}192$ 上与 `MLP` 完全相同，因而能与上面的标准参数化扫描直接比较；实际使用时，`base_width` 设为小型代理的宽度，再由 $m > 1$ 放大到目标模型。）*

### 坐标检查与学习率迁移（The Coordinate Check and Learning-Rate Transfer）
:label:`subsec_scaling-coord-check`

要在启动扫描之前验证一套 $\mu\text{P}$ 实现，**坐标检查** :cite:`Yang.Hu.Babuschkin.ea.2022,Dey.Anthony.Hestness.2024` 在宽度 $n \in \{128, 256, \ldots, 8192\}$ 上各走一步 Adam，并通过 `activations` 与 `coord_check` 测量每一层的平均绝对激活 $\overline{|h_\ell|}$：

```{.python .input #scaling-the-coordinate-check-1}
%%tab pytorch
def activations(model, Xb):
    with torch.inference_mode():
        h1 = F.relu(model.fc_in(Xb))
        h2 = F.relu(model.fc_h1(h1))
        h3 = F.relu(model.fc_h2(h2))
        return [float(h.abs().mean()) for h in (h1, h2, h3, model(Xb))]

def coord_check(arch, widths, lr, seed, num_steps=1):
    Xb, Yb = X[:256], Y[:256]
    sizes = []
    for width in widths:
        torch.manual_seed(seed)
        model = arch(width).to(device)
        optimizer = model.configure_adam(lr)
        for _ in range(num_steps):
            train_step(model, optimizer, Xb, Yb)
        sizes.append(activations(model, Xb))
    return list(zip(*sizes))
```

```{.python .input #scaling-the-coordinate-check-1}
%%tab jax
def activations(model, Xb):
    h1 = nnx.relu(model.fc_in(Xb))
    h2 = nnx.relu(model.fc_h1(h1))
    h3 = nnx.relu(model.fc_h2(h2))
    return [float(jnp.abs(h).mean()) for h in (h1, h2, h3, model(Xb))]

def coord_check(arch, widths, lr, seed, num_steps=1):
    Xb, Yb = X[:256], Y[:256]
    sizes = []
    for width in widths:
        model = arch(width, rngs=nnx.Rngs(seed))
        optimizer = model.configure_adam(lr)
        for _ in range(num_steps):
            train_step(model, optimizer, Xb, Yb)
        sizes.append(activations(model, Xb))
    return list(zip(*sizes))
```

在宽度 $128$ 的最优学习率 `lr_128` 下，对标准参数化的 `MLP` 沿七个宽度 $n \in \{128, 256, \ldots, 8192\}$ 运行 `coord_check`，会看到激活随宽度严重暴涨：

```{.python .input #scaling-the-coordinate-check-2}
%%tab pytorch, jax
check_widths = [128 * 2 ** k for k in range(7)]  # 128 to 8,192
lr_128 = lrs[sp_loss[128].mean(1).argmin()]  # SP's best rate at width 128
sp_acts = coord_check(MLP, check_widths, lr_128, seeds[0])
d2l.plot(check_widths, list(sp_acts), 'width', 'mean |activation|',
         xscale='log', yscale='log', ylim=[0.05, 1000],
         legend=['layer 1', 'layer 2', 'layer 3', 'logits'])
```

在基准宽度的学习率 `lr_base` 下，对 `MuMLP` 运行完全相同的单步 `coord_check`，可以确认 $\mu\text{P}$ 让全部三个隐藏层以及输出 logit 都不随宽度变化：

```{.python .input #scaling-the-coordinate-check-3}
%%tab pytorch, jax
lr_base = lrs[sp_loss[8192].mean(1).argmin()]  # Best at the base width
mup_acts = coord_check(MuMLP, check_widths, lr_base, seeds[0])
d2l.plot(check_widths, list(mup_acts), 'width', 'mean |activation|',
         xscale='log', yscale='log', ylim=[0.05, 1000],
         legend=['layer 1', 'layer 2', 'layer 3', 'logits'])
```

在标准参数化（`MLP`）下，层 $2$、层 $3$ 与输出 logit 在最宽处分别趋近 $O(n)$、$O(n^2)$ 与 $O(n^3)$ 的增长（单步之后，logit 从宽度 $128$ 到宽度 $8{,}192$ 大约上升 $1{,}000\times$）。在 $\mu\text{P}$（`MuMLP`）下，每一层的激活尺度与 logit 尺度在全部七个宽度上都保持平坦。

在 $\mu\text{P}$ 下把这一 $400$ 步的学习率扫描再做一遍，可以确认最优学习率在整个 $64\times$ 的宽度范围内对齐：

```{.python .input #scaling-learning-rate-transfer}
%%tab pytorch, jax
mup_loss = sweep(MuMLP, widths[:-1], lrs, seeds)
mup_loss[widths[-1]] = sp_loss[widths[-1]]  # At the base width muP is SP
print_optimum(mup_loss, lrs)
plot_sweep(mup_loss, lrs)
```

最后，在标准参数化与 $\mu\text{P}$ 下分别比较宽度 $8{,}192$ 上达到的训练损失：一种是迁移在窄的宽度 $128$ 代理上调好的学习率，另一种是直接在宽度 $8{,}192$ 上调节：

```{.python .input #scaling-learning-rate-transfer-1}
%%tab pytorch, jax
for name, loss in (('SP', sp_loss), ('muP', mup_loss)):
    mean = {w: l.mean(1) for w, l in loss.items()}
    print(f'{name:3s} best loss per width:',
          '  '.join(f'{m.min():.3f}' for m in mean.values()))
    small, wide = widths[0], widths[-1]
    tuned, own = mean[small].argmin(), mean[wide].argmin()
    for label, i in ((f'the width-{small} lr', tuned), ('its own lr', own)):
        runs = '  '.join(f'{v:.3f}' for v in loss[wide][i])
        print(f'    width {wide} at {label:16s} {mean[wide][i]:.3f}'
              f'  (seeds {runs})')
```

在 $\mu\text{P}$ 下，$\eta^\star(n)$ 的对数–对数斜率从标准参数化下的 $-0.7$ 或更陡，塌缩到接近零（在 $64\times$ 的宽度范围内，最优点至多移动一个网格步）：把宽度 $128$ 上调好的学习率直接迁到宽度 $8{,}192$，次优量为 $\le 0.003$ 奈特（nat）（远低于种子噪声），而标准参数化下的惩罚是 $0.10\text{--}0.15$ 奈特。

## 推广到 Transformer 与谱优化器（Extensions to Transformers and Spectral Optimizers）

### Transformer 的 $\mu\text{P}$ 规则（$\mu\text{P}$ Rules for a Transformer）

把 $\mu\text{P}$ 用于 `TinyLM`（:numref:`subsec_tinylm`）这样的 Transformer 时，模型维度为 $d$，宽度乘数 $m = d / d_{\text{base}}$，分类方式与上面的扇入/扇出完全相同，只是为注意力（attention）logit 多加一条规则（:numref:`tab_mup-transformer`）：训练中学到的查询（query）向量与键（key）向量会对齐，它们在注意力头（attention head）维度 $d_k \propto d$ 上的点积（dot-product）$\mathbf{q}^\top\mathbf{k}$ 按 $O(d_k)$ 增长，因此注意力得分（score）要按 $1/d_k$ 缩放（相对标准的 $1/\sqrt{d_k}$ 缩放，额外多一个 $1/\sqrt{m}$ 的因子 :cite:`Yang.Hu.Babuschkin.ea.2022`）。

:Adam 下 Transformer 的极大更新参数化（$\mu\text{P}$）规则（$m = d/d_{\textrm{base}}$）。
:label:`tab_mup-transformer`

| 组件 | 缩放的原因 | $\mu\text{P}$ 规则 |
|:--|:--|:--|
| 嵌入（embedding）、一维偏置、层归一化（layer normalization, LayerNorm）的缩放与偏移 | 扇入固定（查表或逐元素） | 学习率 $\eta$ |
| 块内矩阵（`qkv`、`proj`、`mlp1`、`mlp2`） | 扇入与扇出都 $\propto d$ | 学习率 $\eta/m$，初始方差 $1/\text{fan-in}$ |
| 输出读出 `head` | 扇入 $\propto d$，词表（vocabulary）大小 $V$ 固定 | 初始方差 $1/d_{\text{base}}$，logit $\times 1/m$，学习率 $\eta$ |
| 注意力的点积得分 | 对齐的 $d_k$ 维向量的内积 | 得分按 $1/d_k$ 缩放（额外因子 $1/\sqrt{m}$） |
| 残差支路（residual branch），当深度 $L$ 也增长时 | $L$ 个支路输出在残差流（residual stream）中相加 | 每条支路乘以 $L_{\text{base}}/L$（:numref:`subsec_scaling-depth`） |

### 谱缩放条件与 Muon（The Spectral Scaling Condition and Muon）

如 :citet:`Yang.Simon.Bernstein.2023` 所表明的，全部 $\mu\text{P}$ 规则都可以统一到同一条算子范数（operator norm）原理之下：对于把 $\|\mathbf{h}\|_2 = \Theta(\sqrt{d_{\text{in}}})$ 的 $\mathbf{h} \in \mathbb{R}^{d_{\text{in}}}$ 映到 $\|\mathbf{z}\|_2 = \Theta(\sqrt{d_{\text{out}}})$ 的 $\mathbf{z} \in \mathbb{R}^{d_{\text{out}}}$ 的一层，要保持逐元素的激活与更新为 $\Theta(1)$，权重矩阵 $\mathbf{W}$ 及其更新 $\Delta\mathbf{W}$ 的谱范数都须为

$$
\|\Delta\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\textrm{out}}}{d_{\textrm{in}}}}\right).
$$
:eqlabel:`eq_spectral_condition`

对于方形的 $n \times n$ 隐藏矩阵，:eqref:`eq_spectral_condition` 要求 $\|\Delta\mathbf{W}\|_2 = \Theta(1)$。在 Adam 下，秩 $1$（rank-$1$）的符号更新有 $\|\Delta\mathbf{W}\|_2 = \Theta(\eta n)$，因此需要 $\eta \propto 1/n$。在 Muon（:numref:`sec_muon`）下，正交化（orthogonalized）更新 $\mathrm{NS}_5(\cdot)$ 按构造具有单位谱范数；若再按 $\sqrt{d_{\text{out}}/d_{\text{in}}}$ 缩放 :cite:`Bernstein.2025`，其学习率就可以直接跨宽度迁移，而不必做 $1/m$ 修正（而 :numref:`sec_muon` 里与 AdamW 匹配的因子 $0.2\sqrt{\max(d_{\text{out}}, d_{\text{in}})}$ 的谱范数为 $\Theta(\eta\sqrt{n})$，因而按 $\eta \propto 1/\sqrt{n}$ 缩放；习题 :exref:`ex_scaling-spectral`）。

### 深度、权重衰减与有限规模（Depth, Weight Decay, and Finite Size）
:label:`subsec_scaling-depth`

到目前为止，我们只改变了宽度。真正的放大还会增加层数，而在 AdamW 下，权重衰减（weight decay）必须跟着对学习率所做的处理走。这两件事各自都需要一条规则。

先看深度。在由 $L$ 个残差块（residual block）组成的网络里，残差流是 $L$ 条支路输出之和。若每条支路都贡献 $\Theta(1)$，这个和就随 $L$ 增长，一步优化器的效果也一样，因为每一个块都在移动输出。补救的形式与 logit 乘数相同：把每条残差支路乘以 $(L_{\text{base}}/L)^{\alpha}$。已经提出了两个指数。$\alpha = 1/2$ 时，支路输出像相互独立的随机项那样相加，而它们在初始化时确实如此 :cite:`Bordelon.Noci.Li.ea.2024,Yang.Yu.Zhu.ea.2024`。$\alpha = 1$ 时，它们像对齐的项那样相加，而一旦训练使它们彼此相关，就会变成这样。给读出层 $1/n$ 而不是 $1/\sqrt{n}$ 的，正是这条论证。:citet:`Dey.Zhang.Noci.ea.2025` 发现，在 Transformer 里只有 $\alpha = 1$ 能在 $L$ 增长时让每一个块都继续学习特征，并且学习率随后可以像跨宽度那样跨深度迁移。

接下来是权重衰减。在 AdamW 下，衰减的时间尺度（timescale）$\tau = 1/(\eta\lambda)$ 决定权重多快趋近其均衡范数（:numref:`sec_adam`）。若一条规则把某一层的学习率除以 $m$ 而让 $\lambda$ 不动，该层的 $\tau$ 就会增大到 $m$ 倍，于是宽模型所受的正则化（regularization）就不同于据以调参的那个小模型。一种自洽的选择是保持 $\tau$ 不变：凡是把 $\eta$ 除以 $m$ 的地方，就把 $\lambda$ 乘以 $m$ :cite:`Wang.Aitchison.2025`。

最后，这些规则都只在无穷规模的极限下才精确。在实际使用的宽度上，最优点仍会略微漂移；在我们自己的扫描里，它移动了一个网格步。因此，迁移来的学习率最好用作目标规模上一次窄扫描的中心，而不是用来代替这次扫描。

## 小结

在标准参数化（SP）下，单步 Adam 会把扇入为 $n$ 的隐藏层的输出改变 $\Theta(\eta n)$，使最优学习率 $\eta^\star(n)$ 在网络变宽时向下漂移。**极大更新参数化（$\mu\text{P}$）**把隐藏矩阵的学习率按 $1/m$ 缩放（其中 $m = n/n_{\text{base}}$），把输出层的初始化方差固定在 $1/n_{\text{base}}$，同时把 logit 按 $1/m$ 缩放，并把 Transformer 的注意力得分按 $1/d_k$ 缩放，从而得到 $\Theta(1)$ 的特征更新，以及跨宽度的零样本学习率迁移。单步**坐标检查**在宽度的等比数列上验证：优化器走一步之后，各层激活的幅度仍然平坦。要把超参数迁移推广到完整的放大，还要随深度把残差支路按 $L_{\text{base}}/L$ 缩放，并在各层学习率变化时保持 AdamW 的衰减时间尺度 $\tau = 1/(\eta\lambda)$ 不变，从而给出一个渐近锚点，目标规模上的窄扫描可以以它为中心。

## 练习

1. [code] **用坐标检查诊断损坏的 $\mu\text{P}$ 规则。** 在 `MuMLP` 里设 `base_width=128`，并在 `lr_128` 下用 `coord_check` 一次测试一个故意引入的错误：(a) 省去 $1/m$ 的 logit 乘数，(b) 省去 $\eta/m$ 的隐藏层学习率缩放，(c) 把隐藏层学习率按 $\eta/m^2$ 缩放。指出哪些错误能被 `coord_check` 立刻抓住，以及为什么把更新缩得过小（$\eta/m^2$）要靠多步的损失扫描才能发现。
   :exlabel:`ex_scaling-breaking-mup`

1. [code] **参照基准宽度的影响。** 用 `base_width=128`，在宽度 $\{128, 512, 2048, 8192\}$ 上重跑 $\mu\text{P}$ 扫描，验证 $\eta^\star(n)$ 的对数–对数斜率仍然接近零，并指出是哪一个常数比值（输入学习率与隐藏学习率之比，还是初始 logit 尺度）造成了宽度 $8{,}192$ 处的损失差别。
   :exlabel:`ex_scaling-base`

1. **跨层与跨优化器的谱范数条件。** ● 利用 :eqref:`eq_spectral_condition`，验证 :numref:`tab_mup-rules` 的 $\mu\text{P}$ 规则在一步秩 $1$ 的 Adam 更新下，使输入层、隐藏层与输出层的更新都具有谱范数 $\Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$，并推导 Muon（:numref:`sec_muon`）作用在 `TinyLM` 的四个块矩阵上时，$\eta$ 所需要的宽度缩放。
   :exlabel:`ex_scaling-spectral`

1. [code] **在 `TinyLM` 上实现 $\mu\text{P}$ 与坐标检查。** ● 把 :numref:`tab_mup-transformer` 应用到 `d2l.TinyLM` 上，`d_model` $\in \{64, 128, 256, 512, 1024\}$（`num_heads=2`，`base_width=64`），并用 $\eta = 3 \times 10^{-3}$ 的单步坐标检查验证：所有子层输出与 logit 的幅度都随宽度保持平坦。
   :exlabel:`ex_scaling-tinylm`

[讨论](https://d2l.discourse.group/t/36766)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9.9]{.kicker}

宽度参数化与 μP 缩放<br>**标准参数化的漂移 · 相干的第一步 Adam · 极大更新参数化（μP） · 坐标检查 · 谱缩放**
:::
:::

::: {.slide title="网络变宽时，为什么代理上的学习率会失效（Why Proxy Learning Rates Fail as Networks Widen）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **标准参数化（SP）的漂移：** 在窄代理上调节 Adam（$n = 128$，$\eta^\star \approx 3.9 \times 10^{-3}$），再迁到宽 $64\times$ 的网络（$n = 8{,}192$），会把参数量整整 $1{,}000\times$ 的增加全部抵消（损失 $\approx 0.34$，重新调过则为 $\approx 0.23$），因为 $\eta^\star$ 向下漂了 $16\times$。
- **极大更新参数化（$\mu\text{P}$，Yang et al., 2022）：** 按 $m = n/n_{\text{base}}$ 缩放各层学习率与读出乘数，使 $\eta^\star$ 能够跨宽度零样本迁移。
:::

::: {.col .fig .big}
@fig:ch09-opt-mup-proxy-transfer
:::
:::
:::

::: {.slide title="扇入与扇出如何随网络宽度增长（Fan-In and Fan-Out Growth Across Network Widths）"}
[层的分类]{.kicker}

::: {.cols .vc}
::: {.col}
在我们这个三隐藏层的 ReLU 多层感知机 $784 \to n \to n \to n \to 10$ 里，$n \in \{128, 512, 2048, 8192\}$，四个线性层分属三种不同的缩放类型：

- **1. 输入层（`fc_in`，$784 \to n$）：** 扇入固定（$784$）；只有扇出随 $n$ 增长。
- **2. 隐藏层（`fc_h1`、`fc_h2`，$n \to n$）：** **扇入与扇出都随 $n$ 增长**。
- **3. 输出读出（`fc_out`，$n \to 10$）：** **扇入随 $n$ 增长**；扇出固定（$10$）。
- **标准参数化（SP）：** 每个权重矩阵都从 $\mathcal{N}(0, 1/\text{fan-in})$ 初始化，偏置为 $0$，所有层共用一个全局 Adam 学习率 $\eta$。
:::

::: {.col .fig}
@-scaling-a-family-of-widths-2
:::
:::
:::

::: {.slide title="标准参数化下，最优学习率向下漂 16–32×（Under SP, Optimal Learning Rate Drifts Downward 16–32×）"}
[测量标准参数化的漂移]{.kicker}

::: {.cols .vc}
::: {.col}
- 对宽度 $n \in \{128, 512, 2048, 8192\}$，在 $10$ 个对数间隔的学习率 $\eta \in \{2^{-14}, \ldots, 2^{-5}\}$ 上扫描 Adam，共 $400$ 步（$b = 512$，$2$ 个种子）：
  - 宽度 $n$ 增大 $64\times$（$128 \to 8{,}192$）时，U 形损失曲线稳步向左移动。
  - 最优学习率下降 **$16\text{--}32\times$**，对数–对数斜率为 **$-0.7$ 到 $-0.8$**。
  - 在宽度 $8{,}192$ 处，宽度 $128$ 的最优点高踞在曲线不稳定的右壁上。
:::

::: {.col .fig}
@!scaling-the-sweep
:::
:::
:::

::: {.slide title="为什么初始化是 Θ(1)，而 Adam 的第 1 步是 Θ(ηn)（Why Initialization Is Θ(1) While Adam Step 1 Is Θ(ηn)）"}
[相干求和与不相干求和]{.kicker}

::: {.cols .vc}
::: {.col}
- **初始化时（不相干的随机符号 $\to \Theta(1)$）：** $W_{ij} \sim \mathcal{N}(0, 1/n)$ 与 $h_j = \Theta(1)$ 独立，因此 $z_i = \sum_{j=1}^n W_{ij}h_j$ 按平方和相加，得到 $\operatorname{Var}(z_i) = \Theta(1)$。
- **一步 Adam 之后（对齐的符号 $\to \Theta(\eta n)$）：** $\Delta\mathbf{W} = -\eta\operatorname{sign}(\boldsymbol{\delta})\operatorname{sign}(\mathbf{h})^\top$ 让每一个符号都与 $\mathbf{h}$ 对齐：
  $$(\Delta\mathbf{W}\,\mathbf{h})_i = -\eta\,\operatorname{sign}(\delta_i)\sum_{j=1}^n |h_j| = -\eta\,\operatorname{sign}(\delta_i)\,n\,\overline{|h|}$$
:::

::: {.col .fig}
@fig:ch09-opt-mup-coherent-sum
:::
:::
:::

::: {.slide title="扇入定律：一步 Adam 使输出移动 Θ(ηn)（The Fan-In Law: One Adam Step Shifts Outputs by Θ(ηn)）"}
[缩放在数量上如何失效]{.kicker}

因为全部 $n$ 项 $|h_j| > 0$ 都以相同的符号相加，单步 Adam 会把一个隐藏单元（hidden unit）的预激活，相对其初始的 $\Theta(1)$ 尺度，改变 $\Theta(\eta n)$：

| 隐藏宽度 $n$ | `fc_h1`、`fc_h2`、`fc_out` 的扇入 | $\eta = 2^{-8} \approx 0.0039$ 时第一步的特征位移 $\eta n$ | 固定 $\eta = 0.0039$ 时的情形 |
| :--- | :---: | :---: | :--- |
| **$n = 128$** | $128$ | $0.50\times$ 激活尺度 | 稳定地细化特征 |
| **$n = 512$** | $512$ | $2.00\times$ 激活尺度 | 偏大的一步 |
| **$n = 2{,}048$** | $2{,}048$ | $8.00\times$ 激活尺度 | 越过初始表示 |
| **$n = 8{,}192$** | $8{,}192$ | **$32.0\times$ 激活尺度** | **灾难性的层暴涨** |

::: {.d2l-note .rule}
**为什么隐藏层学习率必须按 $1/n$ 缩放：** 要让 $(\Delta\mathbf{W}\,\mathbf{h})_i = \Theta(1)$ 在各宽度上保持不变，每个扇入为 $n$ 的隐藏矩阵，其 Adam 学习率都须按 **$\eta_{\text{hidden}} \propto 1/n$** 缩放（对数–对数斜率 $-1$）。
:::
:::

::: {.slide title="Adam 的极大更新参数化（μP）规则（Maximal Update Parametrization (μP) Rules for Adam）"}
[三条逐层规则]{.kicker}

::: {.cols .vc}
::: {.col}
- 相对基准宽度 $n_{\text{base}}$，宽度乘数 $m = n / n_{\text{base}}$，$\mu\text{P}$（Yang et al., 2022）在 $m \to \infty$ 时让每一层的激活与更新都保持 $\Theta(1)$：
  - **1. 输入权重与一维偏置：** 初始方差 $1/\text{fan-in}$，Adam 学习率 $\eta$。
  - **2. 隐藏矩阵（$n \times n$）：** 初始方差 $1/n$，Adam 学习率缩放为 **$\eta / m$**。
  - **3. 输出读出（$n \to d_{\text{out}}$）：** 初始方差 **$1/n_{\text{base}}$**，Adam 学习率 $\eta$，前向乘数 **$1/m$**。
:::

::: {.col .fig .big}
@fig:ch09-opt-mup-three-rules
:::
:::
:::

::: {.slide title="为什么输出层必须按 1/n 做平均，以及基准宽度（Why the Output Layer Must Average (1/n) and Base Width）"}
[输出缩放与参照锚点]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 读出权重的更新 $\frac{1}{m}\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$：** 把 $n$ 个符号对齐的项求和；将 logit 除以 $m = n/n_{\text{base}}$，就能在学习率 $\eta$ 下把 logit 更新保持为 $\Theta(1)$。
- **2. 传入特征的更新 $\frac{1}{m}\mathbf{W}_{\text{out}}\,\Delta\mathbf{h}$：** 对齐的 $\Delta\mathbf{h}$ 把 $n$ 个大小为 $|\frac{1}{m}W_{\text{out},ij}|$ 的项求和；把未缩放的初始方差保持在 $1/n_{\text{base}}$，有效权重就是 $O(1/n)$，于是这个和保持 $\Theta(1)$。
- **基准宽度 $n_{\text{base}}$：** 当 $n = n_{\text{base}}$（$m = 1$）时，$\mu\text{P}$ 与标准参数化完全重合。
:::

::: {.col .fig .big}
@fig:ch09-opt-mup-output-layer
:::
:::
:::

::: {.slide title="用 15 行代码实现 μP（Implementing μP in 15 Lines of Code）"}
[子类化标准参数化]{.kicker}

::: {.cols .vc}
::: {.col}
- 设定 `base_width=8192`（在 $n = 8{,}192$ 时 $m = 1$），使 `MuMLP` 在最宽的网络上与 `MLP` 完全相同，于是两次扫描在 $n = 8{,}192$ 处共用同一个锚点：
  - **规则 3（`__init__`）：** 把 `fc_out` 的权重（按标准差 $1/\sqrt{n}$ 初始化）乘以 $\sqrt{m} = \sqrt{n / n_{\text{base}}}$，方差即变为 $\frac{1}{n} \cdot \frac{n}{n_{\text{base}}} = \frac{1}{n_{\text{base}}}$。
  - **规则 3（`forward`）：** 把送入 `fc_out` 的特征除以 $m$。
  - **规则 2（`configure_adam`）：** 把隐藏矩阵的学习率设为 `lr / self.m`。
:::

::: {.col .fig}
@-scaling-the-rules
:::
:::
:::

::: {.slide title="单步坐标检查：标准参数化按 O(n³) 爆炸（The One-Step Coordinate Check: SP Blows Up as O(n³)）"}
[训练之前先检验缩放]{.kicker}

::: {.cols .vc}
::: {.col}
- **坐标检查**（Yang et al., 2022）在宽度 $n \in \{128, 256, \ldots, 8192\}$ 上，对一个小批量（minibatch）做 **1 步 Adam**，并画出每一层的平均绝对激活 $\overline{|h_\ell|}$。
- **在标准参数化（`MLP`）下：**
  - **层 1（`fc_in`，扇入 $784$）：** 在所有宽度上都平坦（$\Theta(1)$）。
  - **层 2（`fc_h1`，扇入 $n$）：** 随宽度线性增长，为 **$O(n)$**（斜率 $+1$）。
  - **层 3（`fc_h2`）：** 把层 2 输入的暴涨与它自己的 $O(n)$ 更新叠在一起，增长为 **$O(n^2)$**（斜率 $+2$）。
  - **输出 logit（`fc_out`）：** 在整个宽度范围内大约上升 $1{,}000\times$，并在最宽处趋近 **$O(n^3)$**（斜率 $+3$）。
:::

::: {.col .fig}
@!scaling-the-coordinate-check-2
:::
:::
:::

::: {.slide title="μP 下，每一层的坐标检查都是平的（Under μP, Every Layer's Coordinate Check Is Flat）"}
[不随宽度变化的特征更新]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $n \in \{128, 256, \ldots, 8192\}$ 上对 `MuMLP` 做完全相同的 1 步坐标检查，得到 **四条完全平坦的曲线**（每一层、每一个宽度都是 $\Theta(1)$）。
- **要记住的诊断不对称：**
  - 坐标检查里上升的曲线会立刻**坐实** $\mu\text{P}$ 的实现是坏的（例如忘了 $1/m$ 的 logit 缩放，或忘了 $\eta/m$ 的隐藏层学习率）。
  - 平坦的曲线可以排除*爆炸*的更新（$\gg \Theta(1)$），但缩得过小的学习率（例如 $\eta/m^2$）在 1 步之后看起来也是平的，因为权重几乎还没有离开初始化。
:::

::: {.col .fig}
@!scaling-the-coordinate-check-3
:::
:::
:::

::: {.slide title="μP 下跨宽度的零样本学习率迁移（Zero-Shot Learning-Rate Transfer Across Widths Under μP）"}
[64× 宽度范围内对齐的最优点]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $\mu\text{P}$ 下，对 $n \in \{128, 512, 2048, 8192\}$ 再做一遍 $400$ 步的学习率扫描：
  - U 形曲线现在在整个 $64\times$ 宽度范围（135K 到 141M 个参数）上**竖直对齐**。
  - $\eta^\star(n)$ 的对数–对数斜率从标准参数化下的大约 $-0.7$ 塌缩到**接近零**，至多大约 $0.2$（最优点在每个宽度上都停在 $2.4 \times 10^{-4}$，或落在一个网格步之内）。
  - 更宽的网络在完全相同的那个共享学习率上，训练损失严格更低。
:::

::: {.col .fig}
@!scaling-learning-rate-transfer
:::
:::
:::

::: {.slide title="量化迁移的代价：标准参数化与 μP（Quantifying the Transfer Penalty: SP vs. μP）"}
[从代理迁到目标的代价]{.kicker}

- 在宽度 $8{,}192$ 上，若用在小 $1{,}000\times$ 的宽度 $128$ 代理上调好的学习率，而不是在宽度 $8{,}192$ 上重新调节，我们要多付出多少损失？
  - **在标准参数化下：** 多损失 **$0.09\text{--}0.15$ 奈特**（$\approx 0.34$ 对 $\approx 0.23$），并不比窄的宽度 $128$ 代理本身更好。
  - **在 $\mu\text{P}$ 下：** 多损失 **$\le 0.003$ 奈特**（两种做法都是 $\approx 0.23$），与种子噪声完全无法区分。
- 还要注意：在 $\mu\text{P}$ 下，更窄的代理网络会在 $\eta^\star$ 的右侧更早上升（那里的步长 $\eta/m$ 在 $\eta = \sqrt{n}/n_{\text{base}}$ 时达到初始权重的大小 $1/\sqrt{n}$），因此在窄代理上稳定的学习率，在宽目标上也必定稳定。

@!scaling-learning-rate-transfer-1
:::

::: {.slide title="把 μP 推广到 Transformer：1/d_k 的注意力规则（Extending μP to Transformers: The 1/d_k Attention Rule）"}
[Transformer 的参数化]{.kicker}

::: {.cols .vc}
::: {.col}
- **嵌入与一维归一化/偏置（扇入 $= 1$）：** 标准初始化，完整的 AdamW 学习率 $\eta$。
- **内部的二维矩阵（`qkv`、`proj`、`mlp`）：** 初始方差 $1/\text{fan-in}$，AdamW 学习率缩放为 **$\eta / m$**（$m = d/d_{\text{base}}$）。
- **读出 `head`（$d \to V$）：** 初始方差 $1/d_{\text{base}}$，前向 logit **$\times 1/m$**，学习率 $\eta$。
- **注意力得分（在 $d_k \propto d$ 上做 $\mathbf{q}^\top\mathbf{k}$）：** 按 **$1/d_k$** 缩放，而不是 $1/\sqrt{d_k}$，因为对齐的更新 $\Delta\mathbf{q}, \Delta\mathbf{k}$ 把 $d_k$ 个相干乘积求和（$\Theta(d_k)$）。
:::

::: {.col .fig .big}
@fig:ch09-opt-mup-transformer-rules
:::
:::
:::

::: {.slide title="谱条件：||ΔW||₂ = Θ(√(d_out/d_in))（The Spectral Condition: ||ΔW||₂ = Θ(√(d_out/d_in))）"}
[用算子范数统一]{.kicker}

::: {.cols .vc}
::: {.col}
- **普适谱条件（Yang, Simon & Bernstein, 2023）：** 要让激活 $\mathbf{h} \in \mathbb{R}^{d_{\text{in}}}$ 与 $\mathbf{z} = \mathbf{W}\mathbf{h} \in \mathbb{R}^{d_{\text{out}}}$ 的每个元素都保持 $\Theta(1)$，需要：
  $$\|\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\right), \quad \|\Delta\mathbf{W}\|_2 = \Theta\!\left(\sqrt{\frac{d_{\text{out}}}{d_{\text{in}}}}\right)$$
- **Adam 的第 1 步是秩 $1$ 的符号外积：** $\|\Delta\mathbf{W}\|_2 = \eta\|\mathbf{s}\|_2\|\mathbf{t}\|_2 = \Theta(\eta\sqrt{d_{\text{out}}d_{\text{in}}})$，它与 $\Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ 一致，当且仅当 **$\eta \propto 1/d_{\text{in}}$**。
:::

::: {.col .fig}
@fig:ch09-opt-mup-spectral-condition
:::
:::
:::

::: {.slide title="谱优化器的宽度缩放（Muon 与 AdamW）（Width Scaling for Spectral Optimizers (Muon vs. AdamW)）"}
[比较更新的谱范数]{.kicker}

::: {.cols .vc}
::: {.col}
- 对 $n \times n$ 的隐藏矩阵，要求 $\|\Delta\mathbf{W}\|_2 = \Theta(\sqrt{n/n}) = \Theta(1)$，这就决定了 $\eta$ 如何随宽度 $n$ 缩放：
  - **AdamW：** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta n) \implies$ **$\eta \propto 1/n$**（$\eta/m$）。
  - **Muon（$0.2\sqrt{n}\,\mathrm{NS}_5$）：** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta\sqrt{n}) \implies$ **$\eta \propto 1/\sqrt{n}$**（$\eta/\sqrt{m}$）。
  - **按谱缩放的 Muon（$\sqrt{d_{\text{out}}/d_{\text{in}}}\,\mathrm{NS}_5$）：** $\|\Delta\mathbf{W}\|_2 = \Theta(\eta) \implies$ **$\eta = \Theta(1)$**（迁移时没有 $1/m$ 因子）。
:::

::: {.col .fig .big}
@fig:ch09-opt-mup-muon-vs-adam
:::
:::
:::

::: {.slide title="概念检查：相干求和、坐标检查与 μP（Concept Check: Coherent Sums, Coordinate Checks, and μP）"}
[检验你的理解]{.kicker}

用三个具体问题，检验你对宽度参数化的掌握：

1. **在标准参数化下把宽度加倍：** 若在固定的 Adam 学习率 $\eta$ 下把我们这个多层感知机的隐藏宽度 $n$ 加倍，第一步 Adam 会把 (a) 输入矩阵 `fc_in`（$784 \to n$）、(b) 隐藏矩阵 `fc_h1`（$n \to n$）、(c) 读出矩阵 `fc_out`（$n \to 10$）的输出改变到原来的多少倍？
2. **解读一张坏掉的坐标检查：** 你实现 $\mu\text{P}$ 时 $m = n/n_{\text{base}} \ge 1$，记得把隐藏矩阵的学习率设为 $\eta/m$，但忘了把输出 logit 除以 $m$。1 步坐标检查的 4 条曲线会是什么样子？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 第 1 步把一层的输出移动 $\Theta(\eta \cdot \text{fan-in})$：(a) `fc_in` 的扇入固定为 $784$ $\to$ **$1\times$（不变）**；(b) `fc_h1` 与 (c) `fc_out` 的扇入都是 $n$ $\to$ **位移变为原来的 $2\times$**。
2. 层 1、2、3（`h1`、`h2`、`h3`）会**完全平坦（$\Theta(1)$）**，而**输出 logit 曲线会随宽度按 $O(n)$ 线性增长（斜率 $+1$）**，因为 $\Delta\mathbf{W}_{\text{out}}\,\mathbf{h}$ 把 $n$ 个对齐的项求和，却没有 $1/m$ 这个除数。
:::
:::

::: {.slide title="概念检查：隐藏层学习率如何随宽度缩放（Concept Check: Scaling Hidden Learning Rates with Width）"}
[检验你的理解]{.kicker}

3. **把学习率从 $n = 128$ 缩放到 $n = 2{,}048$（$m = 16$）：** 加宽 $16\times$ 时，隐藏矩阵的学习率必须除以多少？分别考虑 (a) 采用 $\mu\text{P}$ 的 Adam，(b) 带 $0.2\sqrt{\max(m,n)}$ 因子的 Muon，(c) 带 $\sqrt{d_{\text{out}}/d_{\text{in}}}$ 因子的 Muon。

::: {.d2l-note .fragment .fade-up}
**答案：**

3. 加宽 $16\times$（$m = 16$）时：(a) Adam 的 $\mu\text{P}$ 要除以 **$m = 16\times$**；(b) 按 AdamW 缩放的 Muon 要除以 **$\sqrt{m} = 4\times$**；(c) 按算子缩放的 Muon 要除以 **$1\times$（不变）**。
:::
:::

::: {.slide title="小结：宽度参数化与 μP 缩放（Summary: Width Parameterization and μP Scaling）"}
[要点]{.kicker}

| 概念 / 规则 | 数学机制 | 相对宽度 $n$ 的缩放行为（$m = n/n_{\text{base}}$） | 工程上的作用 |
| :--- | :--- | :--- | :--- |
| **标准参数化的第一步漂移** | $(\Delta\mathbf{W}\,\mathbf{h})_i = -\eta\operatorname{sign}(\delta_i)\,n\,\overline{|h|}$ | $n$ 个对齐符号的相干求和按 $\Theta(\eta n)$ 增长 | 使 $\eta^\star(n)$ 从 $n=128 \to 8{,}192$ 向下漂 $16\text{--}32\times$ |
| **$\mu\text{P}$ 的隐藏层规则** | 初始方差 $1/n$，Adam 学习率 $\eta / m$ | $(\eta/m)\,n\,\overline{|h|} = \eta\,n_{\text{base}}\,\overline{|h|} = \Theta(1)$ | 抵消内部 $n \times n$ 矩阵上 $O(n)$ 的扇入求和 |
| **$\mu\text{P}$ 的输出层规则** | 初始方差 $1/n_{\text{base}}$，前向 logit $\times 1/m$，学习率 $\eta$ | 有效权重与更新按 $O(1/n)$ 缩放 | 使 $\Delta\mathbf{W}_{\text{out}}\mathbf{h}$ 与 $\mathbf{W}_{\text{out}}\Delta\mathbf{h}$ 都保持 $\Theta(1)$ |
| **1 步坐标检查** | 1 步之后，对 $n \in \{128, \ldots, 8192\}$ 画出 $\overline{|h_\ell|}$ | 标准参数化按 $O(n)$、$O(n^2)$、$O(n^3)$ 爆炸；$\mu\text{P}$ 保持平坦 | 在训练开始前的几秒内抓住漏掉的 $\mu\text{P}$ 乘数 |
| **谱条件** | $\|\Delta\mathbf{W}\|_2 = \Theta(\sqrt{d_{\text{out}}/d_{\text{in}}})$ | 把 Adam（$\eta \propto 1/n$）与 Muon（$\eta \propto 1/\sqrt{n}$ 或 $1$）统一起来 | 使超参数能够从小代理零样本迁移 |
:::

