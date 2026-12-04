# 批量大小（Batch Size）
:label:`sec_batch_size`

实践中，批量大小（batch size）$b$ 常常被选成刚好填满加速器（accelerator）的内存，然后就不再改动。可是一旦把训练扩展到多块 GPU，或者要在墙钟训练时间（wall-clock time）与总计算浮点运算次数（FLOPs）之间取舍，就会面对一个根本问题：若把批量大小 $b$ 加倍（每一步的并行计算也加倍），这次运行达到目标损失（loss）所需的步数，会不会减半？

在 :numref:`sec_sgd` 里我们看到，含 $b$ 个样本（example）的小批量（minibatch）把梯度（gradient）的抽样（sampling）方差（variance）降到 $\operatorname{tr}(\boldsymbol{\Sigma})/b$。由此得到两种截然不同的情形（regime）：

1. **小批量（噪声（noise）主导）情形：** 当抽样噪声大于真实梯度时，把 $b$ 加倍就使噪声方差减半，于是可以用更大的学习率（learning rate），把所需步数 $S(b)$ 减半，同时处理过的样本总数 $E(b) = b\,S(b)$ 保持不变（*完美的线性缩放（linear scaling）*）。
2. **大批量（曲率（curvature）主导）情形：** 一旦 $b$ 大到使小批量梯度紧密逼近真实的全批量（full-batch）梯度，再增大 $b$，对 $S(b)$ 的削减就越来越小，而数据与计算代价 $E(b)$ 则随 $b$ 线性增加。

:citet:`McCandlish.Kaplan.Amodei.ea.2018` 表明，这两种情形之间的转折发生在**临界批量大小（critical batch size）** $b_{\text{crit}}$，而 $b_{\text{crit}}$ 由**梯度噪声尺度（gradient-noise scale）** $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ 所预测。本节为 $b_{\text{noise}}$ 构造一个双批量估计器（two-batch estimator），推导步数与数据的权衡前沿，以及随机梯度下降（stochastic gradient descent, SGD）（$\eta \propto b$）和 Adam（$\eta \propto \sqrt{b}$）的学习率缩放规则，并在 `TinyLM` 与 `FashionCNN` 上检验这两项预测。

```{.python .input #batch-size}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #batch-size}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #batch-size-1}
%%tab pytorch
import random
```

## 梯度噪声尺度（The Gradient-Noise Scale）

### 信号、噪声与双批量估计器（Signal, Noise, and a Two-Batch Estimator）
:label:`subsec_batch-size-estimator`

设 $\nabla f(\mathbf{x})$ 为整个数据集（dataset）上的精确梯度，$\hat{\mathbf{g}}_b$ 为在 $b$ 个独立样本上取平均得到的小批量梯度，单个样本梯度的协方差（covariance）为 $\boldsymbol{\Sigma}$。由于 $\mathbb{E}[\hat{\mathbf{g}}_b] = \nabla f$，且 $\mathbb{E}[\|\hat{\mathbf{g}}_b - \nabla f\|^2] = \operatorname{tr}(\boldsymbol{\Sigma})/b$，小批量梯度的期望（expectation）平方范数（norm）分解为信号（signal）功率 $\|\nabla f\|^2$ 加上噪声功率 $\operatorname{tr}(\boldsymbol{\Sigma})/b$：

$$\mathbb{E}\big[\|\hat{\mathbf{g}}_b\|^2\big] = \|\nabla f\|^2 + \frac{\operatorname{tr} \boldsymbol{\Sigma}}{b}.$$
:eqlabel:`eq_sqnorm-bias`

信号功率与噪声功率相等之处，就是**简单梯度噪声尺度** :cite:`McCandlish.Kaplan.Amodei.ea.2018`：

$$b_{\textrm{noise}} = \frac{\operatorname{tr} \boldsymbol{\Sigma}}{\|\nabla f\|^2}.$$
:eqlabel:`eq_noise-scale`

不必对数据集做完整的一遍遍历，只要在两个批量大小 $b_{\text{s}} < b_{\text{l}}$ 上测量平均平方梯度范数 $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$，再解这个 $2 \times 2$ 线性方程组 :eqref:`eq_sqnorm-bias`，就可以同时估计 $\operatorname{tr}\boldsymbol{\Sigma}$ 与 $\|\nabla f\|^2$：

$$
\operatorname{tr} \boldsymbol{\Sigma} \approx
\frac{N_{b_{\textrm{s}}} - N_{b_{\textrm{l}}}}{1/b_{\textrm{s}} - 1/b_{\textrm{l}}},
\qquad
\|\nabla f\|^2 \approx
\frac{b_{\textrm{l}} N_{b_{\textrm{l}}} - b_{\textrm{s}} N_{b_{\textrm{s}}}}{b_{\textrm{l}} - b_{\textrm{s}}}.
$$

我们先把 WikiText-103 和 Fashion-MNIST 载入加速器，并定义随机小批量采样器 `sample_fashion(b)` 与 `sample_lm(b)`：

```{.python .input #batch-size-a-two-batch-estimator-1}
%%tab pytorch
device = d2l.try_gpu()
data = d2l.WikiText103(batch_size=64, num_steps=64)
fashion = d2l.FashionMNIST(batch_size=256)
X_f = (fashion.train.data.float() / 255).unsqueeze(1).to(device)
y_f = fashion.train.targets.to(device)

def sample_fashion(b):  # b random training images
    i = torch.randint(len(y_f), (b,), device=device)
    return X_f[i], y_f[i]

def sample_lm(b):  # b windows at random offsets in the training text
    starts = torch.randint(len(data.train) - data.num_steps, (b,))
    X, Y = data.windows(data.train, starts.numpy())
    return X.to(device), Y.to(device)
```

```{.python .input #batch-size-a-two-batch-estimator-1}
%%tab jax
data = d2l.WikiText103(batch_size=64, num_steps=64)
fashion = d2l.FashionMNIST(batch_size=256)
X_f = jnp.asarray(fashion.train[0], jnp.float32)[..., None] / 255
y_f = jnp.asarray(fashion.train[1], jnp.int32)
rng = np.random.default_rng(d2l.get_seed())

def sample_fashion(b):  # b random training images
    i = rng.integers(len(y_f), size=b)
    return X_f[i], y_f[i]

def sample_lm(b):  # b windows at random offsets in the training text
    return data.windows(data.train,
                        rng.integers(len(data.train) - data.num_steps, size=b))
```

利用这些采样器，我们把交叉熵（cross-entropy）辅助函数 `ce_loss`、全体参数（parameter）上的平方梯度范数 `grad_sq_norm`，以及双批量估计器 `noise_scale` 保存进 `d2l`：

```{.python .input #batch-size-a-two-batch-estimator-2}
%%tab pytorch
def ce_loss(model, X, Y):  #@save
    """Mean cross-entropy of the logits model(X) for the labels Y."""
    logits = model(X)
    return F.cross_entropy(logits.reshape(-1, logits.shape[-1]),
                           Y.reshape(-1))

def grad_sq_norm(model, X, Y):  #@save
    """Squared norm of the gradient of ce_loss over all parameters."""
    grads = torch.autograd.grad(ce_loss(model, X, Y),
                                list(model.parameters()))
    return sum((g ** 2).sum() for g in grads)

def noise_scale(model, sample, b_small=16, b_big=2048, m=400):  #@save
    """Gradient-noise scale from the mean squared gradient norms of m
    minibatches of size b_small and m // 8 of size b_big from sample(b)."""
    def mean_sq_norm(b, m):  # N_b, averaged over m random minibatches
        return torch.stack([grad_sq_norm(model, *sample(b))
                            for _ in range(m)]).mean()
    n_small, n_big = mean_sq_norm(b_small, m), mean_sq_norm(b_big, m // 8)
    tr_sigma = (n_small - n_big) / (1 / b_small - 1 / b_big)
    sq_norm = (b_big * n_big - b_small * n_small) / (b_big - b_small)
    return (tr_sigma / sq_norm).item()
```

```{.python .input #batch-size-a-two-batch-estimator-2}
%%tab jax
def ce_loss(model, X, Y):  #@save
    """Mean cross-entropy of the logits model(X) for the labels Y."""
    logits = model(X)
    return optax.softmax_cross_entropy_with_integer_labels(
        logits.reshape(-1, logits.shape[-1]), Y.reshape(-1)).mean()

@nnx.jit  #@save
def grad_sq_norm(model, X, Y):
    """Squared norm of the gradient of ce_loss over all parameters."""
    grads = nnx.grad(ce_loss)(model, X, Y)
    return sum((g ** 2).sum() for g in jax.tree.leaves(grads))

def noise_scale(model, sample, b_small=16, b_big=2048, m=400):  #@save
    """Gradient-noise scale from the mean squared gradient norms of m
    minibatches of size b_small and m // 8 of size b_big from sample(b)."""
    def mean_sq_norm(b, m):  # N_b, averaged over m random minibatches
        return jnp.stack([grad_sq_norm(model, *sample(b))
                          for _ in range(m)]).mean()
    n_small, n_big = mean_sq_norm(b_small, m), mean_sq_norm(b_big, m // 8)
    tr_sigma = (n_small - n_big) / (1 / b_small - 1 / b_big)
    sq_norm = (b_big * n_big - b_small * n_small) / (b_big - b_small)
    return float(tr_sigma / sq_norm)
```

现在在 `TinyLM` 上计算 `noise_scale`（$b_{\text{s}} = 8, b_{\text{l}} = 256$），一次在初始化（initialization）时，一次在 Adam 的 $500$ 步之后（$\eta = 3 \times 10^{-3}$）：

```{.python .input #batch-size-a-two-batch-estimator-4}
%%tab pytorch
lm = d2l.TinyLM(len(data.vocab)).to(device)
print(f'noise scale at initialization: '
      f'{noise_scale(lm, sample_lm, b_small=8, b_big=256):.1f}')
optimizer = torch.optim.Adam(lm.parameters(), lr=0.003)
d2l.train_steps(lm, data, optimizer, num_steps=500)
print(f'after 500 steps of Adam: '
      f'{noise_scale(lm, sample_lm, b_small=8, b_big=256):.0f}')
```

```{.python .input #batch-size-a-two-batch-estimator-4}
%%tab jax
lm = d2l.TinyLM(len(data.vocab), rngs=nnx.Rngs(d2l.get_key()))
print(f'noise scale at initialization: '
      f'{noise_scale(lm, sample_lm, b_small=8, b_big=256):.1f}')
optimizer = nnx.Optimizer(lm, optax.adam(0.003), wrt=nnx.Param)
d2l.train_steps(lm, data, optimizer, num_steps=500)
print(f'after 500 steps of Adam: '
      f'{noise_scale(lm, sample_lm, b_small=8, b_big=256):.0f}')
```

图像上的卷积网络（convolutional network），其噪声尺度是否以同样的方式增长？我们在 `FashionCNN` 上重复这一测量，使用默认的 $b_{\text{s}} = 16$ 与 $b_{\text{l}} = 2{,}048$ 张图像，分别在初始化时，以及 Adam 的 $200$ 步之后（$\eta = 0.004$，也就是下面的扫描在 $b = 256$ 时所用的学习率）：

```{.python .input #batch-size-signal-noise-and-a-two-batch-estimator-1}
%%tab pytorch
cnn = d2l.FashionCNN().to(device)
print(f'noise scale at initialization: {noise_scale(cnn, sample_fashion):.0f}')
optimizer = torch.optim.Adam(cnn.parameters(), lr=0.004)
d2l.train_steps(cnn, fashion, optimizer, num_steps=200)
print(f'after 200 steps of Adam: {noise_scale(cnn, sample_fashion):.0f}')
```

```{.python .input #batch-size-signal-noise-and-a-two-batch-estimator-1}
%%tab jax
cnn = d2l.FashionCNN(rngs=nnx.Rngs(d2l.get_key()))
print(f'noise scale at initialization: {noise_scale(cnn, sample_fashion):.0f}')
optimizer = nnx.Optimizer(cnn, optax.adam(0.004), wrt=nnx.Param)
d2l.train_steps(cnn, fashion, optimizer, num_steps=200)
print(f'after 200 steps of Adam: {noise_scale(cnn, sample_fashion):.0f}')
```

在 `TinyLM` 的初始化处，每个窗口（window）都要求同一种粗略的一元语法（unigram）调整，因此信号 $\|\nabla f\|^2$ 很大，$b_{\text{noise}} \approx 2$ 条序列（sequence）。一旦学到了常见的字节统计（到第 $500$ 步），$\|\nabla f\|^2$ 下降，而序列之间的方差 $\operatorname{tr}\boldsymbol{\Sigma}$ 仍然存在，于是 $b_{\text{noise}}$ 增长超过十倍，达到 $\sim 50\text{--}150$ 条序列。

`FashionCNN` 的表现不同。它的十个类别（class）是均衡的，因此未经训练的网络找不到一项所有图像都同意的调整，噪声尺度从第一步起就是大约 $100$ 张图像这个量级。在这 $200$ 步里，估计值的移动不到两倍，方向随具体的一次运行或增或减，并且始终保持在大约 $100$ 张图像的量级。

## 批量大小、步效率与学习率缩放（Batch Size, Step Efficiency, and Learning-Rate Scaling）

### 最优步长与效率前沿（Optimal Step Size and the Efficiency Frontier）

对 $L$-光滑（smooth）下降界 $f(\mathbf{x} - \eta\hat{\mathbf{g}}_b) - f(\mathbf{x}) \le -\eta\nabla f^\top \hat{\mathbf{g}}_b + \frac{L}{2}\eta^2\|\hat{\mathbf{g}}_b\|^2$ 取期望，并代入 :eqref:`eq_sqnorm-bias`，得到

$$
\mathbb{E}\big[f(\mathbf{x} - \eta\, \hat{\mathbf{g}}_b)\big] - f(\mathbf{x})
\leq -\eta\, \|\nabla f\|^2
+ \frac{L}{2}\, \eta^2 \Big(\|\nabla f\|^2 + \frac{\operatorname{tr} \boldsymbol{\Sigma}}{b}\Big).
$$
:eqlabel:`eq_noisy-step`

对 $\eta$ 最小化右端，得到最优步长（step size）$\eta_{\text{opt}}(b)$，以及单步的保证下降量：

$$
\begin{aligned}
\eta_{\textrm{opt}}(b) &= \frac{1}{L} \cdot \frac{1}{1 + b_{\textrm{noise}} / b}, \\
f(\mathbf{x}) - \mathbb{E}\big[f(\mathbf{x} - \eta_{\textrm{opt}}\, \hat{\mathbf{g}}_b)\big]
&\geq \frac{\|\nabla f\|^2}{2L} \cdot \frac{1}{1 + b_{\textrm{noise}} / b}.
\end{aligned}
$$
:eqlabel:`eq_best-step`

*（把标量光滑界 $L\mathbf{I}$ 换成局部海森矩阵（Hessian）$\mathbf{H}$，得到的表达式完全相同，只是噪声尺度换成曲率加权的 $\operatorname{tr}(\mathbf{H}\boldsymbol{\Sigma}) / (\nabla f^\top\mathbf{H}\nabla f)$ :cite:`McCandlish.Kaplan.Amodei.ea.2018`，而 :eqref:`eq_noise-scale` 中的 $b_{\text{noise}}$ 是它的一个免海森代理（Hessian-free proxy）。）*

因为批量大小为 $b$ 的每一步，只完成精确全批量一步进展的 $(1 + b_{\text{noise}}/b)^{-1}$，所以一个需要 $S_{\min}$ 步全批量才能达到的目标损失，要用 $S(b)$ 步，以及总共 $E(b) = b\,S(b)$ 个训练样本：

$$
\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\textrm{noise}}}{b},
\qquad
\frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\textrm{noise}}},
$$
:eqlabel:`eq_steps-examples`

其中 $E_{\min} = b_{\text{noise}} S_{\min}$ 是小批量极限 $b \ll b_{\text{noise}}$ 下达到的最小数据预算。在**临界批量大小** $b_{\text{crit}} = b_{\text{noise}}$ 处，步数与样本数都等于各自理论最小值的两倍（$S = 2S_{\min}, E = 2E_{\min}$），这标出帕累托前沿（Pareto frontier）$((E/E_{\min} - 1)(S/S_{\min} - 1) = 1$) 的拐点。

### 学习率的线性缩放与平方根缩放（Linear vs. Square-Root Learning-Rate Scaling）
:label:`subsec_batch-size-limits`

在噪声主导的情形中，把批量大小从 $b_0$ 增到 $b$（$b_0, b \ll b_{\text{noise}}$）时，学习率 $\eta$ 必须怎样缩放？

* **SGD 与动量（momentum），线性缩放：** 由 :eqref:`eq_best-step`，当 $b \ll b_{\text{noise}}$ 时，$\eta_{\text{opt}}(b) \approx \frac{b}{L b_{\text{noise}}} \propto b$。等价地，在批量大小 $b_0$ 上以步长 $\eta_0$ 走 $k$ 步，与在批量大小 $k b_0$ 上以步长 $k\eta_0$ 走一步相匹配，同时平稳噪声底（noise floor）$\propto \eta / b$ 保持不变 :cite:`Goyal.Dollar.Girshick.ea.2017,Smith.Kindermans.Ying.ea.2018`。
* **Adam 与 AdamW，平方根缩放（square-root scaling）：** 在噪声主导的情形中，某个坐标梯度的均值为 $\bar{g}$、标准差（standard deviation）为 $\sigma / \sqrt{b}$。Adam 按其均方根（root mean square, RMS）尺度 $\sqrt{\hat{v}_t} \approx \sigma / \sqrt{b}$ 把梯度归一化（normalization），得到单步漂移（drift）$-\eta(\sqrt{b}/\sigma)\bar{g}$ 与步噪声 $-\eta z$（$z \sim \mathcal{N}(0, 1)$）。因为分母 $\sigma/\sqrt{b}$ 已经提供了 $\sqrt{b/b_0}$ 这一因子，要把 $k = b/b_0$ 个小步的漂移与累积方差用单独一个大步配齐，就需要把 $\eta$ 按 $\sqrt{b/b_0}$ 缩放 :cite:`Malladi.Lyu.Panigrahi.ea.2022`：

$$
\begin{aligned}
\eta(b) &= \frac{b}{b_0}\, \eta_0 \;\; \textrm{(SGD)}, \\
\eta(b) &= \sqrt{\frac{b}{b_0}}\, \eta_0 \;\; \textrm{(Adam / AdamW)}.
\end{aligned}
$$
:eqlabel:`eq_lr-rules`

一旦 $b$ 超过 $b_{\text{crit}}$，梯度噪声便不再主导分母，最优学习率饱和在确定性的曲率极限，而不再随 $b$ 继续增长 :cite:`Shallue.Lee.Antognini.ea.2019`。

## 经验验证：到达目标的步数与缩放规则（Empirical Verification: Steps to Target and Scaling Rules）
:label:`subsec_batch-size-steps`

为了测量达到一个固定的留出（held-out）损失目标所需的步数 $S(b)$，我们先定义 `eval_loss`，让它在验证（validation）张量（tensor）上按每块 $4{,}096$ 个样本计算 `ce_loss`：

```{.python .input #batch-size-steps-to-a-target}
%%tab pytorch
def eval_loss(model, X, Y, chunk=4096):
    with torch.inference_mode():
        return torch.stack([ce_loss(model, X[i:i + chunk], Y[i:i + chunk])
                            for i in range(0, len(Y), chunk)]).mean().item()
```

```{.python .input #batch-size-steps-to-a-target}
%%tab jax
eval_chunk = nnx.jit(ce_loss)

def eval_loss(model, X, Y, chunk=4096):
    return float(jnp.stack([eval_chunk(model, X[i:i + chunk], Y[i:i + chunk])
                            for i in range(0, len(Y), chunk)]).mean())
```

停止用的封装 `train_to_target` 在 `d2l.train_steps` 内部每隔 `eval_every` 步检查一次 `eval_loss`，并返回达到 `target` 时的步数（若用尽 `max_steps` 则返回 `inf`）：

```{.python .input #batch-size-steps-to-a-target-1}
%%tab pytorch, jax
def train_to_target(model, data, optimizer, X_eval, Y_eval, target,
                    max_steps, eval_every=10):
    """Return the number of steps until the eval loss reaches target."""
    def reached(step):
        return (step % eval_every == 0
                and eval_loss(model, X_eval, Y_eval) <= target)
    steps = len(d2l.train_steps(model, data, optimizer, max_steps,
                                stop=reached))
    return steps if reached(steps) else float('inf')
```

我们先在 `TinyLM` 上运行 `train_to_target`（目标验证损失为 $1.9$ 奈特（nats）/字节），批量取 $b \in \{4, 16, 64, 256\}$ 条序列，共用同一次初始化，并把 Adam 的学习率按 $\eta = 0.003\sqrt{b / 64}$ 缩放：

```{.python .input #batch-size-the-language-model}
%%tab pytorch
starts = np.arange(0, len(data.val) - data.num_steps, data.num_steps)
X_val, Y_val = (t.to(device) for t in data.windows(data.val,
                                                   starts[::8][:2048]))
lm_bs, lm_steps = [4, 16, 64, 256], []
seed = random.getrandbits(32)  # One initialization for all batch sizes
for b in lm_bs:
    torch.manual_seed(seed)
    data.batch_size = b
    model = d2l.TinyLM(len(data.vocab)).to(device)
    optimizer = torch.optim.Adam(model.parameters(),
                                 lr=0.003 * math.sqrt(b / 64))
    lm_steps.append(train_to_target(model, data, optimizer, X_val, Y_val,
                                    target=1.9, max_steps=8000))
    print(f'b={b:4d}  steps={lm_steps[-1]:6.0f}  '
          f'examples={b * lm_steps[-1]:8.0f}')
d2l.plot(lm_bs, [lm_steps, [lm_steps[0] * lm_bs[0] / b for b in lm_bs]],
         'batch size (sequences)', 'steps to loss 1.9', xscale='log',
         yscale='log', legend=['measured', 'perfect scaling'])
```

```{.python .input #batch-size-the-language-model}
%%tab jax
starts = np.arange(0, len(data.val) - data.num_steps, data.num_steps)
X_val, Y_val = data.windows(data.val, starts[::8][:2048])
lm_bs, lm_steps = [4, 16, 64, 256], []
seed = d2l.get_seed()  # One initialization for all batch sizes
for b in lm_bs:
    data.batch_size = b
    model = d2l.TinyLM(len(data.vocab), rngs=nnx.Rngs(seed))
    optimizer = nnx.Optimizer(model,
                              optax.adam(0.003 * math.sqrt(b / 64)),
                              wrt=nnx.Param)
    lm_steps.append(train_to_target(model, data, optimizer, X_val, Y_val,
                                    target=1.9, max_steps=8000))
    print(f'b={b:4d}  steps={lm_steps[-1]:6.0f}  '
          f'examples={b * lm_steps[-1]:8.0f}')
d2l.plot(lm_bs, [lm_steps, [lm_steps[0] * lm_bs[0] / b for b in lm_bs]],
         'batch size (sequences)', 'steps to loss 1.9', xscale='log',
         yscale='log', legend=['measured', 'perfect scaling'])
```

我们在 `FashionCNN` 上重复这一到达目标的扫描（目标损失 $0.35$），批量取 $b \in \{8, 32, 128, 512, 2048\}$ 张图像，学习率按 $\eta = 0.004\sqrt{\min(b, 512)/256}$ 缩放，到 $b = 512$ 为止：

```{.python .input #batch-size-the-cnn}
%%tab pytorch
cnn_bs, cnn_steps = [8, 32, 128, 512, 2048], []
seed = random.getrandbits(32)  # One initialization for all batch sizes
for b in cnn_bs:
    torch.manual_seed(seed)
    fashion_b = d2l.FashionMNIST(batch_size=b)
    model = d2l.FashionCNN().to(device)
    lr = 0.004 * math.sqrt(min(b, 512) / 256)  # Held fixed above 512
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    cnn_steps.append(train_to_target(model, fashion_b, optimizer,
                                     X_f[:8192], y_f[:8192], target=0.35,
                                     max_steps=8000))
    print(f'b={b:4d}  steps={cnn_steps[-1]:6.0f}  '
          f'examples={b * cnn_steps[-1]:8.0f}')
d2l.plot(cnn_bs, [cnn_steps,
                  [cnn_steps[0] * cnn_bs[0] / b for b in cnn_bs]],
         'batch size', 'steps to loss 0.35', xscale='log', yscale='log',
         legend=['measured', 'perfect scaling'])
```

```{.python .input #batch-size-the-cnn}
%%tab jax
cnn_bs, cnn_steps = [8, 32, 128, 512, 2048], []
seed = d2l.get_seed()  # One initialization for all batch sizes
for b in cnn_bs:
    fashion_b = d2l.FashionMNIST(batch_size=b)
    model = d2l.FashionCNN(rngs=nnx.Rngs(seed))
    lr = 0.004 * math.sqrt(min(b, 512) / 256)  # Held fixed above 512
    optimizer = nnx.Optimizer(model, optax.adam(lr), wrt=nnx.Param)
    cnn_steps.append(train_to_target(model, fashion_b, optimizer,
                                     X_f[:8192], y_f[:8192], target=0.35,
                                     max_steps=8000))
    print(f'b={b:4d}  steps={cnn_steps[-1]:6.0f}  '
          f'examples={b * cnn_steps[-1]:8.0f}')
d2l.plot(cnn_bs, [cnn_steps,
                  [cnn_steps[0] * cnn_bs[0] / b for b in cnn_bs]],
         'batch size', 'steps to loss 0.35', xscale='log', yscale='log',
         legend=['measured', 'perfect scaling'])
```

因为 $S(b) = S_{\min}(1 + b_{\text{crit}}/b)$ 关于 $1/b$ 是线性的，`fit_steps` 用加权最小二乘（weighted least squares），为两个模型抽出渐近的步数下限 $S_{\min}$ 与经验临界批量大小 $b_{\text{crit}}$：

```{.python .input #batch-size-the-critical-batch-size-1}
%%tab pytorch, jax
def fit_steps(bs, steps):
    """Fit S(b) = S_min (1 + b_crit / b) by least squares in 1/b."""
    b, S = np.array(bs, dtype=float), np.array(steps, dtype=float)
    ok = np.isfinite(S)  # Leave out runs that never reached the target
    slope, S_min = np.polyfit(1 / b[ok], S[ok], 1, w=1 / S[ok])
    assert S_min > 0, 'step counts never level off: no floor to fit'
    return S_min, slope / S_min

fits = {'TinyLM': fit_steps(lm_bs, lm_steps),
        'FashionCNN': fit_steps(cnn_bs, cnn_steps)}
for name, (S_min, b_crit) in fits.items():
    print(f'{name:10s}  S_min = {S_min:4.0f} steps  b_crit = {b_crit:4.0f}')
```

把每次运行的样本数 $E(b) = b\,S(b)$ 除以 $E_{\min} = b_{\text{crit}} S_{\min}$、把步数除以 $S_{\min}$，就可以把两个模型画到同一条普适帕累托前沿 :eqref:`eq_steps-examples` 上：

```{.python .input #batch-size-the-bill-in-examples}
%%tab pytorch, jax
x = np.logspace(0.005, 1.3, 100)  # E / E_min along the model curve
xs, ys = [x], [1 + 1 / (x - 1)]
for (S_min, b_crit), bs, steps in zip(fits.values(), (lm_bs, cnn_bs),
                                      (lm_steps, cnn_steps)):
    xs.append([b * S / (b_crit * S_min) for b, S in zip(bs, steps)])
    ys.append([S / S_min for S in steps])
d2l.plot(xs, ys, 'examples / minimum', 'steps / minimum', xscale='log',
         yscale='log', fmts=('-', 'o', 's'),
         legend=['model', 'TinyLM', 'FashionCNN'])
```

两种架构都落在普适曲线 $(E/E_{\min} - 1)(S/S_{\min} - 1) = 1$ 附近（靠近 $E = E_{\min}$ 的点位于曲线陡直的壁上，测得步数的一点小误差就会让它大幅上移或下移）。拟合得到的临界批量大小，`TinyLM` 为 $b_{\text{crit}} \sim 100$ 条序列，`FashionCNN` 为 $b_{\text{crit}} \sim 200\text{--}400$ 张图像。对 `TinyLM`，这一拟合与上面测得的 $b_{\text{noise}}$ 双批量估计相符，略低于 $100$ 条序列。对 `FashionCNN`，它是大约 $100$ 张图像这一估计的两到四倍。简单噪声尺度忽略了曲率，因此它给出的是 $b_{\text{crit}}$ 的数量级（order of magnitude），而不是它的数值。

最后，我们在 `FashionCNN` 上、以固定的 $12{,}800$ 张图像（$1/5$ 轮（epoch））为数据预算，直接检验线性（$\eta \propto b$）与平方根（$\eta \propto \sqrt{b}$）这两条学习率缩放规则 :eqref:`eq_lr-rules`。辅助函数 `final_loss_at` 在批量大小 `b` 下把 `d2l.lr_sweep` 运行 `num_examples // b` 步，并返回每次运行在最后四分之一上平均得到的末端损失：

```{.python .input #batch-size-learning-rate-rules-1}
%%tab pytorch
def final_loss_at(make_optimizer, lrs, b, seed, num_examples=12800):
    """Train the CNN once per learning rate; return the final losses."""
    curves, _ = d2l.lr_sweep(d2l.FashionCNN, make_optimizer,
                             d2l.FashionMNIST(batch_size=b), lrs, seed,
                             num_examples // b, verbose=False)
    return [d2l.final_loss(c, k=len(c) // 4) for c in curves.values()]
```

```{.python .input #batch-size-learning-rate-rules-1}
%%tab jax
def final_loss_at(make_tx, lrs, b, seed, num_examples=12800):
    """Train the CNN once per learning rate; return the final losses."""
    init_key, order_key = jax.random.split(jax.random.key(seed))
    data = d2l.DataModule()  # Every run sees the images in one order
    data.train_dataloader = lambda: d2l.ArrayLoader(
        (X_f, y_f), b, shuffle=True, key=order_key)
    curves, _ = d2l.lr_sweep(d2l.FashionCNN, make_tx, data, lrs, init_key,
                             num_examples // b, verbose=False)
    return [d2l.final_loss(c, k=len(c) // 4) for c in curves.values()]
```

在带动量的 SGD 下（$\beta = 0.9$），把批量大小从 $b = 8$ 增加到 $b = 64$（$8\times$），在 `sgd_lrs` 上最优学习率向右移动 $4\text{--}8\times$（在 $b = 64$ 时，末端损失在 $\eta = 0.05$ 与 $0.1$ 之间几乎是平的）：

```{.python .input #batch-size-learning-rate-rules-2}
%%tab pytorch
sgd_lrs = [0.003125, 0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2]
make_sgd = lambda model, lr: torch.optim.SGD(model.parameters(), lr,
                                             momentum=0.9)
seed = random.getrandbits(32)
sgd_small = final_loss_at(make_sgd, sgd_lrs, b=8, seed=seed)
sgd_big = final_loss_at(make_sgd, sgd_lrs, b=64, seed=seed)
for b, loss in ((8, sgd_small), (64, sgd_big)):
    print(f'b={b:2d}: best lr {sgd_lrs[np.nanargmin(loss)]:g}')
d2l.plot(sgd_lrs, [sgd_small, sgd_big], 'learning rate', 'final loss',
         xscale='log', legend=['b=8', 'b=64'])
```

```{.python .input #batch-size-learning-rate-rules-2}
%%tab jax
sgd_lrs = [0.003125, 0.00625, 0.0125, 0.025, 0.05, 0.1, 0.2]
make_sgd = lambda lr: optax.sgd(lr, momentum=0.9)
seed = d2l.get_seed()
sgd_small = final_loss_at(make_sgd, sgd_lrs, b=8, seed=seed)
sgd_big = final_loss_at(make_sgd, sgd_lrs, b=64, seed=seed)
for b, loss in ((8, sgd_small), (64, sgd_big)):
    print(f'b={b:2d}: best lr {sgd_lrs[np.nanargmin(loss)]:g}')
d2l.plot(sgd_lrs, [sgd_small, sgd_big], 'learning rate', 'final loss',
         xscale='log', legend=['b=8', 'b=64'])
```

对照之下，在 Adam 下把批量大小从 $b = 2$ 增加到 $b = 128$（$64\times$），在 `adam_lrs` 上最优学习率只移动 $4\text{--}8\times$（$2\times$ 网格上的 $2$ 到 $3$ 格），与 $\sqrt{64} = 8\times$ 相符，而不是与 $64\times$ 相符：

```{.python .input #batch-size-learning-rate-rules-3}
%%tab pytorch
adam_lrs = [0.0001 * 2 ** k for k in range(13)]  # 0.0001 to 0.4096
make_adam = lambda model, lr: torch.optim.Adam(model.parameters(), lr)
seed = random.getrandbits(32)
adam_small = final_loss_at(make_adam, adam_lrs, b=2, seed=seed)
adam_big = final_loss_at(make_adam, adam_lrs, b=128, seed=seed)
i, j = int(np.nanargmin(adam_small)), int(np.nanargmin(adam_big))
print(f'best lr: {adam_lrs[i]:g} at b=2; {adam_lrs[j]:g} at b=128, '
      f'final loss {adam_big[j]:.3f}')
for rule, k in (('no scaling', 0), ('square root', 3), ('linear', 6)):
    if i + k < len(adam_lrs):
        print(f'{rule:11s}: lr {adam_lrs[i + k]:g} at b=128, '
              f'final loss {adam_big[i + k]:.3f}')
    else:
        print(f'{rule:11s}: lr {adam_lrs[i] * 2 ** k:g}, beyond the grid')
d2l.plot(adam_lrs, [adam_small, adam_big], 'learning rate', 'final loss',
         xscale='log', legend=['b=2', 'b=128'])
```

```{.python .input #batch-size-learning-rate-rules-3}
%%tab jax
adam_lrs = [0.0001 * 2 ** k for k in range(13)]  # 0.0001 to 0.4096
make_adam = optax.adam
seed = d2l.get_seed()
adam_small = final_loss_at(make_adam, adam_lrs, b=2, seed=seed)
adam_big = final_loss_at(make_adam, adam_lrs, b=128, seed=seed)
i, j = int(np.nanargmin(adam_small)), int(np.nanargmin(adam_big))
print(f'best lr: {adam_lrs[i]:g} at b=2; {adam_lrs[j]:g} at b=128, '
      f'final loss {adam_big[j]:.3f}')
for rule, k in (('no scaling', 0), ('square root', 3), ('linear', 6)):
    if i + k < len(adam_lrs):
        print(f'{rule:11s}: lr {adam_lrs[i + k]:g} at b=128, '
              f'final loss {adam_big[i + k]:.3f}')
    else:
        print(f'{rule:11s}: lr {adam_lrs[i] * 2 ** k:g}, beyond the grid')
d2l.plot(adam_lrs, [adam_small, adam_big], 'learning rate', 'final loss',
         xscale='log', legend=['b=2', 'b=128'])
```

### 选择批量大小的实用步骤（Practical Procedure for Selecting Batch Size）

1. **先让硬件算术饱和：** 至少把 $b$ 增大到每一步的执行时间开始随 $b$ 线性增长为止（:numref:`sec_sgd`）。
2. **在预热（warmup）之后估计 $b_{\text{noise}}$：** 在最初的损失下降之后测量 `noise_scale`（例如训练进入几百步时），因为 $b_{\text{noise}}$ 在初始化时可以非常小，并在训练中增长 $1\text{--}2$ 个数量级，`TinyLM` 就是如此（这也是 GPT-3 这类大规模预训练（pretraining）中采用批量大小预热爬升的原因 :cite:`brown2020language`）。
3. **按与 $b_{\text{crit}} \approx b_{\text{noise}}$ 的相对位置来选 $b$：** 当计算或数据是瓶颈时，取 $b \lesssim 0.3\,b_{\text{crit}}$；当并行加速器上的墙钟时间是瓶颈时，取 $b \approx b_{\text{crit}}$（此处 $S = 2S_{\min}$，$E = 2E_{\min}$），并避免 $b \gg b_{\text{crit}}$。
4. **按 :eqref:`eq_lr-rules` 缩放 $\eta$：** 对 SGD 与动量取 $\eta \propto b$，对 AdamW 取 $\eta \propto \sqrt{b}$，一直到 $b_{\text{crit}}$，并配上线性预热（:numref:`subsec_scheduler-warmup`）。

## 小结

**梯度噪声尺度** $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ 标出抽样噪声功率等于信号功率的那个批量大小，并且不必对数据集做完整遍历，就可以由两个批量大小 $b_{\text{s}} < b_{\text{l}}$ 上的平方梯度范数在线估计出来（:eqref:`eq_sqnorm-bias`）。在调好的学习率下，达到目标损失所需的步数 $S(b)$ 与样本数 $E(b) = b\,S(b)$，遵循拐点 $b_{\text{crit}} \approx b_{\text{noise}}$ 附近的双曲权衡 $S(b)/S_{\min} = 1 + b_{\text{crit}}/b$ 与 $E(b)/E_{\min} = 1 + b/b_{\text{crit}}$，从而把数据高效的小批量情形（$b \ll b_{\text{crit}}$）与步数饱和的大批量情形（$b \gg b_{\text{crit}}$）分开。在 $b_{\text{crit}}$ 以下，最优学习率对 SGD 与动量按线性缩放（$\eta \propto b$），对 Adam 与 AdamW 按平方根缩放（$\eta \propto \sqrt{b}$），而一旦 $b$ 越过 $b_{\text{crit}}$ 便转为持平。

## 练习

1. **学习率不变时增大批量大小。** 利用 :eqref:`eq_noisy-step` 与 :eqref:`eq_best-step` 证明：若把 $\eta$ 固定在 $\eta_0 = \eta_{\text{opt}}(b_0)$，同时把批量大小增大到 $b > b_0$，则保证的单步下降量提高到原来的 $2 - (1 + b_{\text{noise}}/b)/(1 + b_{\text{noise}}/b_0) < 2$ 倍，即使 $b \to \infty$ 也从不超过两倍。
   :exlabel:`ex_batch-size-fixed-rate`

1. **时间最优（time-optimal）与计算最优（compute-optimal）的批量大小。** 若批量大小为 $b$ 的一步所用墙钟时间为 $t(b) = t_0(1 + b/b_{\text{sat}})$，利用 :eqref:`eq_steps-examples` 推导使总墙钟时间 $T(b) = t(b)S(b)$ 最小的批量大小 $b^\star$，并计算它的数据开销 $E(b^\star)/E_{\min}$。
   :exlabel:`ex_batch-size-time-optimal-compute-optimal`

1. [code] **训练过程中信号与噪声的演变。** 修改 `noise_scale`，使它分别返回 $\operatorname{tr}\boldsymbol{\Sigma}$、$\|\nabla f\|^2$ 以及二者之比 $b_{\text{noise}}$，在 `TinyLM` 的第 $0, 25, 50, 100, 200, 500, 1000, 2000, 3000$ 步上跟踪这三个量，并验证 $b_{\text{noise}}$ 的 $100\times$ 增长主要由信号 $\|\nabla f\|^2$ 的下降驱动，而不是由 $\operatorname{tr}\boldsymbol{\Sigma}$ 的上升驱动。
   :exlabel:`ex_batch-size-noise-scale-over-training`

1. [code] **越过临界批量大小之后的缩放。** 把 :numref:`subsec_batch-size-steps` 中 `TinyLM` 的到达目标扫描扩展到 $b = 1{,}024$，比较平方根规则 $\eta \propto \sqrt{b}$ 与把 $\eta$ 钳在它于 $b = 256$ 时的取值，并解释为什么在 $b_{\text{crit}}$ 以上继续缩放 $\eta$ 会使收敛变差。
   :exlabel:`ex_batch-size-past-elbow`

[讨论](https://d2l.discourse.group/t/36765)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §9.8]{.kicker}

批量大小、梯度噪声尺度与临界批量大小<br>**信号功率对噪声功率 · 双批量估计器 · 步数对样本的帕累托前沿 · 临界批量大小 · 线性与 √b 的学习率规则**
:::
:::

::: {.slide title="批量大小加倍何时把步数减半？（When Does Doubling the Batch Size Halve the Step Count?）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **小批量（$b: 4 \to 16$，$4\times$）：** 噪声主导；取平均削减抽样方差 $\operatorname{tr}(\boldsymbol{\Sigma})/b$，步数**少 $\approx 3\times$**，数据代价几乎不变（$\approx 1.1\text{--}1.3\times E(4)$）。
- **大批量（$b: 64 \to 256$，$4\times$）：** 曲率主导；小批量梯度已经与 $\nabla f$ 相符，步数**只少 $\approx 2\times$**，数据与浮点运算代价却加倍。
- **拐点（$b_{\text{crit}} \approx b_{\text{noise}}$）：** 由梯度噪声尺度 $b_{\text{noise}} = \operatorname{tr}(\boldsymbol{\Sigma}) / \|\nabla f\|^2$ 支配（McCandlish 等人，2018）。
:::

::: {.col .fig .big}
@fig:ch09-opt-bs-two-regimes
:::
:::
:::

::: {.slide title="信号功率、噪声功率与梯度噪声尺度（Signal Power, Noise Power, and Gradient-Noise Scale）"}
[小批量的信噪比]{.kicker}

::: {.cols .vc}
::: {.col}
- **期望平方范数的分解：**
  $$\mathbb{E}\big[\|\hat{\mathbf{g}}_b\|^2\big] = \underbrace{\|\nabla f\|^2}_{\text{Signal power}} + \underbrace{\frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}}_{\text{Noise power}}$$
- **简单梯度噪声尺度：** 噪声功率等于信号功率时的批量大小：
  $$b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$$
- 当 $b \ll b_{\text{noise}}$ 时，$\hat{\mathbf{g}}_b$ 大部分是抽样噪声；当 $b \gg b_{\text{noise}}$ 时，$\hat{\mathbf{g}}_b \approx \nabla f$。
:::

::: {.col .fig}
@fig:ch09-opt-bs-snr-crossover
:::
:::
:::

::: {.slide title="不必完整遍历的 $b_{\text{noise}}$ 双批量估计器（A Two-Batch Estimator for b_noise Without Full Passes）"}
[噪声尺度的在线估计]{.kicker}

::: {.cols .vc}
::: {.col}
- 直接计算 $\|\nabla f\|^2$ 需要对数据集做完整的一遍遍历。
- 改为在两个批量大小 $b_{\text{s}} < b_{\text{l}}$ 上测量平均平方梯度范数 $N_b = \mathbb{E}[\|\hat{\mathbf{g}}_b\|^2]$，并求解 $2 \times 2$ 线性方程组 $N_b = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$：
  $$\operatorname{tr}\boldsymbol{\Sigma} \approx \frac{N_{b_{\text{s}}} - N_{b_{\text{l}}}}{1/b_{\text{s}} - 1/b_{\text{l}}}$$
- 信号范数于是为 $\|\nabla f\|^2 \approx \frac{b_{\text{l}} N_{b_{\text{l}}} - b_{\text{s}} N_{b_{\text{s}}}}{b_{\text{l}} - b_{\text{s}}}$。例如，若 $N_{16} = 0.50$、$N_{2048} = 0.103$，则 $\operatorname{tr}\boldsymbol{\Sigma} \approx 6.4$，$\|\nabla f\|^2 \approx 0.10$，$b_{\text{noise}} \approx 64$。
:::

::: {.col .fig}
@-batch-size-a-two-batch-estimator-2
:::
:::
:::

::: {.slide title="TinyLM 上 $b_{\text{noise}}$ 如何随训练增长（How b_noise Grows Over Training on TinyLM）"}
[噪声尺度的动态演变]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 Adam 的 $500$ 步之前与之后（$\eta = 3 \times 10^{-3}$），于 `TinyLM` 上测量 `noise_scale`（$b_{\text{s}} = 8, b_{\text{l}} = 256$ 条序列）：
  - **初始化时（第 0 步）：** $b_{\text{noise}} \approx 2$ 条序列。因为每个未经训练的窗口都要求同一种全局的字节频率偏移，相干的信号 $\|\nabla f\|^2$ 非常大。
  - **500 步之后：** $\|\nabla f\|^2$ 下降，而序列之间的分歧 $\operatorname{tr}\boldsymbol{\Sigma}$ 仍然存在，$b_{\text{noise}}$ **增长 $>30\times$，达到 $\sim 50\text{--}150$ 条序列**。
:::

::: {.col .fig}
@!batch-size-a-two-batch-estimator-4
:::
:::
:::

::: {.slide title="噪声下的最优步长与单步进展（Optimal Step Size and Single-Step Progress Under Noise）"}
[带噪声的下降界]{.kicker}

::: {.cols .vc}
::: {.col}
- **带噪声的 $L$-光滑下降界：**
  $$\mathbb{E}[f(\mathbf{x} - \eta\hat{\mathbf{g}}_b)] - f(\mathbf{x}) \le -\eta\|\nabla f\|^2 + \frac{L}{2}\eta^2\|\nabla f\|^2\Big(1 + \frac{b_{\text{noise}}}{b}\Big)$$
- **最优步长与单步下降：**
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)}, \quad \Delta f_{\text{opt}}(b) = \frac{\|\nabla f\|^2}{2L\,(1 + b_{\text{noise}}/b)}$$
- 在 $b = b_{\text{noise}}$ 处，$\eta_{\text{opt}}$ 与 $\Delta f_{\text{opt}}$ 都**恰好等于**它们在全批量（$b \to \infty$）时取值的一半。
:::

::: {.col .fig}
@fig:ch09-opt-bs-noisy-descent
:::
:::
:::

::: {.slide title="步数–数据的帕累托前沿与临界批量大小（The Step–Data Pareto Frontier and Critical Batch Size）"}
[普适的权衡定律]{.kicker}

::: {.cols .vc}
::: {.col}
- **步数 $S(b)$ 与样本数 $E(b) = b\,S(b)$（$E_{\min} = b_{\text{crit}}S_{\min}$）：**
  $$\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}, \qquad \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$$
- **小批量（$b = 0.1\,b_{\text{crit}}$）：** $11\,S_{\min}$ 步，数据只有 $1.10\,E_{\min}$。
- **临界拐点（$b = b_{\text{crit}}$）：** 平衡在 **$2\,S_{\min}$ 步与 $2\,E_{\min}$ 的数据**。
- **过大（$b = 10\,b_{\text{crit}}$）：** 相对 $b_{\text{crit}}$，省下的步数 $<50\%$，数据账单却是 $5.5\times$（$11\,E_{\min}$）。
:::

::: {.col .fig}
@fig:ch09-opt-bs-pareto-regimes
:::
:::
:::

::: {.slide title="为什么 SGD 在 $b_{\text{crit}}$ 以下用线性学习率缩放（$\eta \propto b$）（Why SGD Uses Linear LR Scaling (η ∝ b) Below b_crit）"}
[未归一化优化器的线性缩放规则]{.kicker}

::: {.cols .vc}
::: {.col}
- **小批量极限（$b \ll b_{\text{noise}}$）：**
  $$\eta_{\text{opt}}(b) = \frac{1}{L\,(1 + b_{\text{noise}}/b)} \approx \frac{b}{L\,b_{\text{noise}}} \implies \eta(b) = \frac{b}{b_0}\eta_0$$
- **轨迹与噪声底的等价（Goyal 等人，2017）：** $k = b/b_0$ 个小步取 $(\eta_0, b_0)$，等于一步取 $(k\eta_0, kb_0)$，同时 $\eta/b$（以及额外损失 $\frac{\eta\operatorname{tr}\boldsymbol{\Sigma}}{4b}$）保持不变。
- **越过 $b_{\text{crit}}$ 之后饱和：** 当 $b \gg b_{\text{crit}}$ 时，$\eta_{\text{opt}} \to 1/L$；把线性缩放用到 $b_{\text{crit}}$ 之后，会违反 $\eta < 2/L$。
:::

::: {.col .fig}
@fig:ch09-opt-bs-linear-vs-sqrt
:::
:::
:::

::: {.slide title="为什么 Adam 在 $b_{\text{crit}}$ 以下用平方根缩放（$\eta \propto \sqrt{b}$）（Why Adam Uses Square-Root Scaling (η ∝ √b) Below b_crit）"}
[自适应优化器的平方根缩放规则]{.kicker}

为什么在噪声主导的情形中，**Adam / AdamW** 需要的是**平方根缩放** $\eta(b) = \sqrt{b/b_0}\,\eta_0$，而不是线性缩放（Malladi 等人，2022）？

- 考虑一个坐标，它的小批量梯度有真实均值 $\bar{g}$，抽样噪声为 $z\,\frac{\sigma}{\sqrt{b}}$（$z \sim \mathcal{N}(0, 1)$），且 $\frac{\sigma}{\sqrt{b}} \gg |\bar{g}|$。
- **Adam 的分母已经随 $\sqrt{b}$ 缩放：** 因为 $\sqrt{\hat{v}_t} \approx \sqrt{\bar{g}^2 + \sigma^2/b} \approx \frac{\sigma}{\sqrt{b}}$，除以 $\sqrt{\hat{v}_t}$ 会自动把信号漂移放大 $\sqrt{b}$：
  $$\Delta x_t \approx -\eta\,\frac{\bar{g} + z\,\sigma/\sqrt{b}}{\sigma/\sqrt{b}} = \underbrace{-\eta\,\frac{\sqrt{b}}{\sigma}\,\bar{g}}_{\text{Deterministic drift}} \;-\; \underbrace{\eta\,z}_{\text{Unit-variance step noise}}$$
- **用 $1$ 个大步配上 $k = b/b_0$ 个小步：** 在 $(\eta_0, b_0)$ 上走 $k$ 个小步，累积漂移为 $k \cdot \eta_0\frac{\sqrt{b_0}}{\sigma}\bar{g}$，累积噪声方差为 $k\,\eta_0^2$。批量大小 $b = k b_0$ 上的单独一步，在下面的取值下**同时**配上累积漂移与累积方差：
  $$\eta(b) = \sqrt{k}\,\eta_0 = \sqrt{\frac{b}{b_0}}\;\eta_0$$
:::

::: {.slide title="TinyLM 上到达目标的经验步数缩放（Empirical Step-to-Target Scaling on TinyLM）"}
[语言模型扫描]{.kicker}

::: {.cols .vc}
::: {.col}
- 用 Adam（$\eta = 0.003\sqrt{b/64}$）把 `TinyLM` 训练到留出验证损失 $1.9$ 奈特，批量取 $b \in \{4, 16, 64, 256\}$ 条序列：
  - **$b = 4 \to 16$（$4\times$）：** 步数大约下降 **$3\times$**（$\approx 4{,}000 \to 1{,}200$），紧贴虚线所表示的完美缩放（$S \propto 1/b$）。
  - **$b = 64 \to 256$（$4\times$）：** 步数只大约下降 **$2\times$**（$\approx 430 \to 215$），处理的总序列大约加倍（$\approx 27{,}000 \to 55{,}000$），此时 $b$ 跨过 $b_{\text{crit}} \sim 100$。
:::

::: {.col .fig}
@!batch-size-the-language-model
:::
:::
:::

::: {.slide title="FashionCNN 上到达目标的经验步数缩放（Empirical Step-to-Target Scaling on FashionCNN）"}
[图像分类器扫描]{.kicker}

::: {.cols .vc}
::: {.col}
- 用 Adam 把 `FashionCNN` 训练到损失 $0.35$，批量取 $b \in \{8, 32, 128, 512, 2048\}$ 张图像：
  - **$b = 8 \to 32 \to 128$：** 步数近乎线性地减少（从 $2{,}300\text{--}3{,}000$ 步到大约 $700$，再到大约 $240$），总样本代价缓慢上升（$\sim 19{,}000\text{--}32{,}000$ 张图像）。
  - **$b = 512 \to 2{,}048$（$4\times$）：** 步数只省下大约三分之一（$\approx 120 \to 80$），数据账单却几乎增至三倍，达到 $163{,}840$ 张图像。
:::

::: {.col .fig}
@!batch-size-the-cnn
:::
:::
:::

::: {.slide title="用关于 $1/b$ 的最小二乘拟合 $S_{\min}$ 与 $b_{\text{crit}}$（Fitting S_min and b_crit by Least Squares in 1/b）"}
[抽出临界批量大小]{.kicker}

::: {.cols .vc}
::: {.col}
- 因为 $S(b) = S_{\min}\!\left(1 + \frac{b_{\text{crit}}}{b}\right) = S_{\min} + (S_{\min}b_{\text{crit}})\frac{1}{b}$ 关于 $1/b$ 是线性的，加权线性回归可以直接从步数中抽出两条渐近线：
  - **截距：** 全批量的最小步数下限 $S_{\min}$。
  - **斜率 / 截距：** 经验临界批量大小 $b_{\text{crit}}$。
- 拟合值（`TinyLM` 上 $b_{\text{crit}} \sim 80\text{--}110$ 条序列，`FashionCNN` 上 $b_{\text{crit}} \sim 200\text{--}350$ 张图像）与我们的双批量梯度噪声估计 $b_{\text{noise}}$ 处于同一数量级。
:::

::: {.col .fig}
@!batch-size-the-critical-batch-size-1
:::
:::
:::

::: {.slide title="坍缩到普适的归一化帕累托曲线（Collapse onto the Universal Normalized Pareto Curve）"}
[步数对样本的前沿]{.kicker}

::: {.cols .vc}
::: {.col}
- 从 $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b}$ 与 $\frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$（其中 $E_{\min} = b_{\text{crit}}S_{\min}$）中消去 $b / b_{\text{crit}}$，得到一条与架构无关的双曲线：
  $$\left(\frac{E}{E_{\min}} - 1\right)\left(\frac{S}{S_{\min}} - 1\right) = 1$$
- 用各自拟合的 $(S_{\min}, E_{\min})$ 重缩放 `TinyLM` 与 `FashionCNN`，两个模型都坍缩到这一条曲线上：
  - **左上支（$b \ll b_{\text{crit}}$）：** 数据高效（$E \approx E_{\min}$），串行步数很多。
  - **拐点（$b = b_{\text{crit}}$）：** $(2E_{\min}, 2S_{\min})$。
  - **右下支（$b \gg b_{\text{crit}}$）：** 步数饱和（$S \approx S_{\min}$），数据代价急剧上升。
:::

::: {.col .fig}
@!batch-size-the-bill-in-examples
:::
:::
:::

::: {.slide title="检验 SGD 的线性缩放规则（$\eta \propto b$）（Verifying the Linear Scaling Rule (η ∝ b) for SGD）"}
[FashionCNN 上带动量的 SGD]{.kicker}

::: {.cols .vc}
::: {.col}
- 在固定的数据预算 $E = 12{,}800$ 张图像（$1/5$ 轮）下，我们在 $b = 8$（$1{,}600$ 步）与 $b = 64$（$200$ 步）上，以 $2$ 为间隔的学习率网格扫描带动量的 SGD（$\beta = 0.9$）：
  - 批量大小增加 **$8\times$（$8 \to 64$）**，U 形损失曲线及其最优学习率向右移动 **$4\text{--}8\times$**（$0.0125 \to 0.05\text{--}0.10$）。
  - 转到 $b = 64$ 时，若把 $\eta$ 留在 $0.0125$ 不缩放，这 $200$ 步的运行会严重步长不足。
:::

::: {.col .fig}
@!batch-size-learning-rate-rules-2
:::
:::
:::

::: {.slide title="检验 Adam 的平方根规则（$\eta \propto \sqrt{b}$）（Verifying the Square-Root Rule (η ∝ √b) for Adam）"}
[Adam 在 FashionCNN 上跨过 $64\times$ 的批量增大]{.kicker}

::: {.cols .vc}
::: {.col}
- 在同样的 $12{,}800$ 张图像预算下，我们在 Adam 下把批量大小增加 **$64\times$（$b = 2 \to 128$）**，学习率取 $13$ 个点、以 $2$ 为间隔的网格：
  - **不缩放（$1\times$）：** 在 $b = 128$ 时 $\eta$ 偏小 $4\text{--}8\times$，大约损失 $0.1$ 奈特。
  - **平方根规则（$\sqrt{64} = 8\times = 2^3$，网格上 $+3$ 格）：** 落在经验最优点（$\eta = 0.0064$），或与它相距不超过一格。
  - **线性规则（$64\times = 2^6$，网格上 $+6$ 格）：** 越过最优点，落到不稳定的右壁上：三种里损失最差；在这个学习率、或再高一格时，损失停在 $\log 10 \approx 2.3$，网络什么也没学到。
:::

::: {.col .fig .narrow}
@!batch-size-learning-rate-rules-3
:::
:::
:::

::: {.slide title="动态的批量大小爬升与实用的选择步骤（Dynamic Batch Size Ramps and Practical Selection Recipe）"}
[工程做法]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么训练中要爬升 $b$？** 因为 $b_{\text{noise}}$ 从第 0 步到训练中段可以增长 $10\text{--}100\times$，前沿的运行会动态地把 $b$ 爬升上去（例如 Llama 3：$4\text{M} \to 16\text{M}$ 个词元（token））。
- **四步选择规程：**
  1. 取 $b \ge b_{\text{sat}}$，使 GPU 的张量核心（tensor core）饱和。
  2. 在第 $300\text{--}500$ 步测量预热之后的 $b_{\text{noise}}$。
  3. 受计算约束（compute-bound）时取 $b \lesssim 0.3\,b_{\text{crit}}$，受墙钟时间约束时取 $b \approx b_{\text{crit}}$。
  4. 对 SGD 取 $\eta \propto b$，对 AdamW 取 $\eta \propto \sqrt{b}$，并配上线性预热。
:::

::: {.col .fig .big}
@fig:ch09-opt-bs-ramp-playbook
:::
:::
:::

::: {.slide title="概念检查：双批量估计器与缩放规则（Concept Check: Two-Batch Estimator and Scaling Rules）"}
[检验你的理解]{.kicker}

算出下面每一种批量大小情形的定量预测：

1. **双批量估计器：** 在第 $500$ 步，于 $b_{\text{s}} = 10$ 与 $b_{\text{l}} = 100$ 测得平均平方梯度范数 $N_{10} = 1.0$、$N_{100} = 0.19$。$\operatorname{tr}\boldsymbol{\Sigma}$、$\|\nabla f\|^2$ 与 $b_{\text{noise}}$ 各是多少？
2. **在 $b_{\text{crit}}$ 附近增加 GPU：** `TinyLM` 用 AdamW 在 $b = 64$、$\eta = 3 \times 10^{-3}$ 下训练，且 $b_{\text{crit}} = 100$。若在两块 GPU 上把批量大小加倍到 $b = 128$，平方根规则建议的学习率是多少，步数 $S(b)$ 下降的因子是多少，总数据 $E(b)$ 增加的因子又是多少？
3. **为什么大 $b$ 时预热必不可少：** 若训练中段 $b_{\text{crit}} = 256$，为什么不能在第 $t = 1$ 步、不做预热就使用按 $\sqrt{256/16} = 4\times$ 放大的学习率？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. $\operatorname{tr}\boldsymbol{\Sigma} = \frac{1.0 - 0.19}{1/10 - 1/100} = \frac{0.81}{0.09} =$ **$9.0$**；$\|\nabla f\|^2 = 0.19 - \frac{9.0}{100} =$ **$0.10$**；并且 **$b_{\text{noise}} = \frac{9.0}{0.10} = 90$**。
2. 平方根缩放给出 **$\eta = \sqrt{2} \times 3 \times 10^{-3} \approx 4.24 \times 10^{-3}$**。步数下降 $\frac{1 + 100/64}{1 + 100/128} = \frac{2.5625}{1.78125} \approx$ **$1.44\times$**（在 2 块 GPU 上，墙钟时间变为原来的 $69\%$），处理的总数据上升 $\frac{1 + 128/100}{1 + 64/100} = \frac{2.28}{1.64} \approx$ **$1.39\times$（数据 $+39\%$）**。
3. 在第 $t = 0$ 步，$b_{\text{noise}}(0) \approx 2 \ll 256$，因此 $b = 256$ 一开始深深处于曲率主导的情形（$b \gg b_{\text{noise}}(0)$），放大 $4\times$ 的学习率会超出初始的稳定上限。
:::
:::

::: {.slide title="小结：梯度噪声尺度与临界批量大小（Summary: Gradient-Noise Scale and Critical Batch Size）"}
[要点]{.kicker}

| 量 / 定律 | 数学公式 | 情形 / 缩放行为 | 实践含义 |
| :--- | :--- | :--- | :--- |
| **小批量平方范数** | $\mathbb{E}\|\hat{\mathbf{g}}_b\|^2 = \|\nabla f\|^2 + \frac{\operatorname{tr}\boldsymbol{\Sigma}}{b}$ | 信号功率 $+\; 1/b$ 的噪声功率 | 可由两个批量大小 $b_{\text{s}} < b_{\text{l}}$ 估计 $\operatorname{tr}\boldsymbol{\Sigma}$ 与 $\|\nabla f\|^2$ |
| **梯度噪声尺度** | $b_{\text{noise}} = \frac{\operatorname{tr}\boldsymbol{\Sigma}}{\|\nabla f\|^2}$ | 训练中可随 $\|\nabla f\|^2$ 的下降增长 $10\text{--}100\times$ | $b_{\text{crit}}$ 的免海森预测 |
| **步数–数据帕累托曲线** | $\frac{S(b)}{S_{\min}} = 1 + \frac{b_{\text{crit}}}{b},\; \frac{E(b)}{E_{\min}} = 1 + \frac{b}{b_{\text{crit}}}$ | 普适双曲线 $(E/E_{\min}-1)(S/S_{\min}-1) = 1$ | 在 $b = b_{\text{crit}}$ 处，$S = 2S_{\min}$ 且 $E = 2E_{\min}$；$b_{\text{crit}}$ 以上收益递减 |
| **SGD 的学习率缩放** | $\eta(b) = \frac{b}{b_0}\,\eta_0$（$b \ll b_{\text{crit}}$） | 直到 $b_{\text{crit}}$ 线性增长，然后饱和在 $1/L$ | 在噪声底 $\eta/b$ 不变的条件下，把 $k$ 个小步配成 $1$ 个大步 |
| **AdamW 的学习率缩放** | $\eta(b) = \sqrt{\frac{b}{b_0}}\,\eta_0$（$b \ll b_{\text{crit}}$） | 平方根增长，因为 $\sqrt{\hat{v}_t} \approx \sigma/\sqrt{b}$ 已经提供了 $\sqrt{b}$ | 配上线性预热（或批量大小爬升），以应对很小的初始 $b_{\text{noise}}(0)$ |
:::
