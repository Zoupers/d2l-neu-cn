# 注意力回路（Attention Circuits）
:label:`sec_what-attention-computes`

如 :numref:`sec_queries-keys-values` 所述，注意力（attention）热图是关于某一层（layer）在计算什么的假设，而不是证明。热图显示一个注意力头（attention head）看向何处，这只是它计算的一半；该头实际写入输出的内容，取决于它的值（value）投影与输出投影。一个尖锐地注意到某个词元（token）的注意力头，可能复制该词元的身份，提取单个子空间特征（feature），也可能只贡献一个可忽略的向量。

为了弄清训练（training）得到的注意力头在计算什么，我们采用 :citet:`Elhage.Nanda.Olsson.ea.2021` 的机制性回路表述，对象是纯注意力语言模型（language model）`TinyCharLM`（:numref:`sec_positional-information`）。每个注意力头在*残差流（residual stream）*上分解为两个秩为 $d_h$ 的双线性/线性算子：*QK 回路（QK circuit）*决定注意哪些位置，*OV 回路（OV circuit）*决定被注意的向量如何改变输出 logit。借助这一分解，我们说明为何单层模型能够表达二元组（bigram）与跳跃三元组（skip-trigram）（包括单词元复制），却不能完成上下文（context）模式补全（$[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$），而两层模型可以把*前一词元头（previous-token head）*与*匹配并复制头（match-and-copy head）*复合起来，形成*归纳头（induction head）* :cite:`Olsson.Elhage.Nanda.ea.2022`。最后，我们通过检查权重（weight），并对注意力头做因果消融（ablation），来检验这一回路假设。

```{.python .input #what-attention-computes}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #what-attention-computes}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #what-attention-computes-attention-circuits-1}
%%tab pytorch
import copy
```

## 回路与残差流（Circuits and the Residual Stream）

### QK 回路与 OV 回路（QK and OV Circuits）

在 `TinyCharLM`（:numref:`subsec_tinycharlm`）中，词元嵌入（embedding）$\mathbf{e}_{x_i} \in \mathbb{R}^d$（$d = 128$）经过 $N$ 个残差块（residual block）。每个残差块由 $H = 4$ 个宽度为 $d_h = d/H = 32$ 的因果注意力（causal attention）头组成，没有多层感知机（multilayer perceptron, MLP）、归一化（normalization）或偏置（bias）项，随后是一个权重绑定（weight tying）的反嵌入（unembedding）投影 $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$。

把词元向量写成列向量 $\mathbf{h}_j \in \mathbb{R}^d$，每个注意力头经由 $\mathbf{W}_v \in \mathbb{R}^{d_h \times d}$ 投影 $\mathbf{h}_j$，并形成加权和 $\sum_{j \le i} \alpha_{ij} \mathbf{W}_v \mathbf{h}_j$。把该块的输出矩阵划分成 $H$ 个列切片 $\mathbf{W}_o \in \mathbb{R}^{d \times d_h}$（每个注意力头一个），就把先拼接再投影这一步写成各注意力头彼此独立的贡献之和：

$$
\mathbf{W}_o \sum_{j \leq i} \alpha_{ij}\, \mathbf{W}_v \mathbf{h}_j = \sum_{j \leq i} \alpha_{ij}\, \mathbf{W}_o \mathbf{W}_v\, \mathbf{h}_j.
$$

同样，查询（query）位置 $i$ 与键（key）位置 $j$ 之间、softmax 之前的得分（score）是 $(\mathbf{W}_q \mathbf{h}_i)^\top (\mathbf{W}_k \mathbf{h}_j) / \sqrt{d_h}$，其中 $\mathbf{W}_q, \mathbf{W}_k \in \mathbb{R}^{d_h \times d}$。因此每个注意力头完全由两个秩至多为 $d_h$ 的 $d \times d$ 矩阵所刻画 :cite:`Elhage.Nanda.Olsson.ea.2021`：

$$
s_{ij} = \frac{\mathbf{h}_i^\top \mathbf{W}_{\mathrm{QK}}\, \mathbf{h}_j}{\sqrt{d_h}}, \qquad \mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k, \qquad \mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v.
$$
:eqlabel:`eq_qkov`

* **QK 回路** $\mathbf{W}_{\mathrm{QK}}$（或在旋转位置编码（rotary position embedding, RoPE）下为 $\mathbf{W}_q^\top \mathbf{R}_{j-i} \mathbf{W}_k$，:numref:`subsec_pos-rope`）决定该头*在何处*注意。
* **OV 回路** $\mathbf{W}_{\mathrm{OV}}$ 决定当某个源位置被注意时，该头向目标位置写入*什么*向量。

研究乘积 $\mathbf{W}_{\mathrm{QK}}$ 与 $\mathbf{W}_{\mathrm{OV}}$，而不是各个单独的因子，可以消除规范自由度（gauge freedom）（对任意可逆的 $\mathbf{G} \in \mathbb{R}^{d_h \times d_h}$，$\mathbf{W}_o \mathbf{G}^{-1}$ 与 $\mathbf{G}\mathbf{W}_v$ 给出完全相同的 $\mathbf{W}_{\mathrm{OV}}$），并把秩为 $d_h$ 的子空间瓶颈显式地呈现出来。

### 跨层的残差表示（Residual Representations Across Layers）

令 $\mathbf{h}_i^{(0)} = \mathbf{e}_{x_i}$，块 $\ell \in \{1, \ldots, N\}$ 以加法方式更新位置 $i$ 处的表示：

$$
\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m=1}^{H} \sum_{j \leq i} \alpha_{ij}^{\ell m}\, \mathbf{W}_{\mathrm{OV}}^{\ell m}\, \mathbf{h}_j^{(\ell-1)},
$$
:eqlabel:`eq_stream-update`

而权重绑定的输出头产生 logit $\mathbf{z}_i = \mathbf{E}\, \mathbf{h}_i^{(N)}$。序列（sequence）$\mathbf{h}_i^{(0)}, \ldots, \mathbf{h}_i^{(N)}$ 就是位置 $i$ 处的*残差流*（:numref:`fig_residual-stream`）：一条共享的通信通道（channel），每个注意力头都从中读取，并以加法方式写入。

![残差流。每个位置携带一个向量，从它的嵌入一直通到输出 logit。QK 回路决定注意力权重（attention weight）$\alpha_{3j}$，OV 回路决定每个被注意向量对目标流的贡献。](../img/mdl-attention-residual-stream.svg)
:label:`fig_residual-stream`

### 二元组、跳跃三元组与单层的限度（Bigrams, Skip-Trigrams, and the Limits of One Layer）

按深度展开 :eqref:`eq_stream-update`，就可以看出 $N$ 层注意力能够表达哪些函数：

* **零个块（$N = 0$）：** $\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i}$，只经由对称、半正定的 Gram 矩阵 $\mathbf{E}\mathbf{E}^\top$ 对受约束的词元二元组 logit 建模（练习 :exref:`ex_what-attention-computes-tied-bigrams`）。
* **一个块（$N = 1$）：**

  $$
  \mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i} + \sum_{m=1}^{H} \sum_{j \leq i} \alpha_{ij}^{m}\; \mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^{m}\,\mathbf{e}_{x_j}.
  $$
  :eqlabel:`eq_one-layer-paths`

  每个注意力头项实现一条形如 $x_j \ldots x_i \to x_{\textrm{next}}$ 的*跳跃三元组*规则（例如从 *“in”* 注意到更早的 *“keep”* 并提升 *“mind”*，或者通过提升 $x_j$ 本身来*复制*）。
* **两个块（$N = 2$）与归纳头：** 设上下文中含有 $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$，模型必须通过上下文查找来预测 $[\mathrm{B}]$。单块模型无法靠内容匹配做到这一点：要从位置 $j$ 复制 $[\mathrm{B}]$，注意力头必须注意位置 $j$，但在 :eqref:`eq_one-layer-paths` 中，位置 $j$ 的键只依赖于 $\mathbf{e}_{x_j} = \mathbf{e}_{[\mathrm{B}]}$，对其前驱 $x_{j-1} = [\mathrm{A}]$ 一无所知。

  两个块经由 *K 复合（K-composition）* 解决这一问题（:numref:`fig_induction-circuit`，练习 :exref:`ex_what-attention-computes-paths`）：在块1中，*前一词元头*注意偏移 $-1$，并把 $x_{j-1} = [\mathrm{A}]$ 写入位置 $j$ 的残差流 $\mathbf{h}_j^{(1)}$；在块2中，*归纳头*用查询 $[\mathrm{A}]$ 去匹配 $\mathbf{h}_j^{(1)}$ 里的那个键特征，并用它的 OV 回路把 $x_j = [\mathrm{B}]$ 复制进预测 logit。

![归纳回路跨越两层。在第1层，前一词元头把每个词元的前驱写入它的流，于是 B 所在位置的键可以宣告“跟在 A 之后”。在第2层，归纳头的 QK 回路把当前的 A 与这一宣告相匹配，其 OV 回路把 B 复制进预测。](../img/mdl-attention-induction-circuit.svg)
:label:`fig_induction-circuit`

## 复制与归纳（Copying and Induction）

### 重复序列任务（A Repeated-Sequence Task）

为了检验梯度下降（gradient descent）是否会发现这一两层回路，我们在*重复的随机词元*所构成的合成序列上训练：每条序列从大小为 $64$ 的词表（vocabulary）中均匀抽取长度为 $L \in [L_{\min}, L_{\max}]$ 的随机模式，并把它平铺到长度 $64$。因为每个模式都是新抽取的，第一份副本（$t < L$）不可预测（随机水平下的交叉熵（cross-entropy）为 $\log 64 \approx 4.16$ 奈特（nats））。位置 $t = L$ 处的词元也是如此，模式在这里重新开始：它的上下文里还没有任何重复，模型也不可能知道 $L$。因此我们把目标 $t \le L$ 计作第一份副本。更后面的副本（$t > L$）可以靠上下文查找，从上下文中预测出来。

```{.python .input #what-attention-computes-repetition-as-a-task-1}
%%tab pytorch
def repeated_batch(batch_size, num_steps, vocab, Lmin, Lmax, device=None):
    """Random patterns of length Lmin..Lmax, tiled to num_steps tokens."""
    L = torch.randint(Lmin, Lmax + 1, (batch_size,), device=device)
    s = torch.randint(0, vocab, (batch_size, num_steps), device=device)
    pos = torch.arange(num_steps, device=device)
    return torch.gather(s, 1, pos[None, :] % L[:, None]), L

x, L = repeated_batch(batch_size=2, num_steps=16, vocab=10, Lmin=5, Lmax=8)
print(f'pattern lengths: {L.tolist()}')
print(x)
```

```{.python .input #what-attention-computes-repetition-as-a-task-1}
%%tab jax
def repeated_batch(key, batch_size, num_steps, vocab, Lmin, Lmax):
    """Random patterns of length Lmin..Lmax, tiled to num_steps tokens."""
    key_L, key_s = jax.random.split(key)
    L = jax.random.randint(key_L, (batch_size,), Lmin, Lmax + 1)
    s = jax.random.randint(key_s, (batch_size, num_steps), 0, vocab)
    pos = jnp.arange(num_steps)
    return jnp.take_along_axis(s, pos[None, :] % L[:, None], axis=1), L

x, L = repeated_batch(d2l.get_key(), batch_size=2, num_steps=16,
                      vocab=10, Lmin=5, Lmax=8)
print(f'pattern lengths: {L.tolist()}')
print(x)
```

`eval_copy` 度量第一份副本（$t \le L$）上的交叉熵、更后面副本（$t > L$）上的交叉熵，以及更后面副本上的 top-1 准确率（accuracy）：

```{.python .input #what-attention-computes-repetition-as-a-task-2}
%%tab pytorch
@torch.inference_mode()
def eval_copy(model, x, L):
    """First-copy loss, later-copy loss, and later-copy accuracy."""
    logits, Y = model(x[:, :-1]), x[:, 1:]
    ce = F.cross_entropy(logits.transpose(1, 2), Y, reduction='none')
    later = torch.arange(1, Y.shape[1] + 1, device=Y.device) > L[:, None]
    acc = (logits.argmax(-1) == Y)[later].float().mean()
    return torch.stack((ce[~later].mean(), ce[later].mean(), acc)).tolist()

class RepeatedTokens(d2l.DataModule):
    """An endless stream of fresh repeated-token minibatches."""
    def __init__(self, Lmin, Lmax, batch_size=128, num_steps=64, vocab=64):
        super().__init__()
        self.save_hyperparameters()

    def train_dataloader(self):
        while True:
            x, _ = repeated_batch(self.batch_size, self.num_steps,
                                  self.vocab, self.Lmin, self.Lmax)
            yield x[:, :-1], x[:, 1:]

def train_repeat(model, num_steps, Lmin, Lmax, eval_every=50):
    """Train with Adam; return (first, later) copy losses per round."""
    data, device = RepeatedTokens(Lmin, Lmax), d2l.try_gpu()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    history = []
    for _ in range(num_steps // eval_every):
        d2l.train_steps(model, data, optimizer, eval_every)
        x, L = repeated_batch(256, 64, 64, Lmin, Lmax, device)
        history.append(eval_copy(model, x, L)[:2])
    return history

def drop_step(hist, eval_every=50):
    """First step at which the later-copy loss is below 1 nat, or None."""
    return next((eval_every * (k + 1) for k, (_, rep) in enumerate(hist)
                 if rep < 1), None)
```

```{.python .input #what-attention-computes-repetition-as-a-task-2}
%%tab jax
def eval_copy(model, x, L):
    """First-copy loss, later-copy loss, and later-copy accuracy."""
    logits, Y = model(x[:, :-1]), x[:, 1:]
    ce = optax.softmax_cross_entropy_with_integer_labels(logits, Y)
    later = jnp.arange(1, Y.shape[1] + 1)[None, :] > L[:, None]
    acc = ((logits.argmax(-1) == Y) * later).sum() / later.sum()
    first = (ce * ~later).sum() / (~later).sum()
    rep = (ce * later).sum() / later.sum()
    return [float(v) for v in jax.device_get((first, rep, acc))]

class RepeatedTokens(d2l.DataModule):
    """An endless stream of fresh repeated-token minibatches."""
    def __init__(self, Lmin, Lmax, batch_size=128, num_steps=64, vocab=64):
        super().__init__()
        self.save_hyperparameters()

    def train_dataloader(self):
        while True:
            x, _ = repeated_batch(d2l.get_key(), self.batch_size,
                                  self.num_steps, self.vocab, self.Lmin,
                                  self.Lmax)
            yield x[:, :-1], x[:, 1:]

def train_repeat(model, num_steps, Lmin, Lmax, eval_every=50):
    """Train with Adam; return (first, later) copy losses per round."""
    data = RepeatedTokens(Lmin, Lmax)
    optimizer = nnx.Optimizer(model, optax.adam(1e-3), wrt=nnx.Param)
    history = []
    for _ in range(num_steps // eval_every):
        d2l.train_steps(model, data, optimizer, eval_every)
        x, L = repeated_batch(d2l.get_key(), 256, 64, 64, Lmin, Lmax)
        history.append(eval_copy(model, x, L)[:2])
    return history

def drop_step(hist, eval_every=50):
    """First step at which the later-copy loss is below 1 nat, or None."""
    return next((eval_every * (k + 1) for k, (_, rep) in enumerate(hist)
                 if rep < 1), None)
```

### 固定偏移解（A Fixed-Offset Solution）
:label:`subsec_fixed-offset-shortcut`

在检验可变周期之前，设模式周期固定为 $L = 32$。一个*单块*模型（`num_blks=1, bias=True`）很容易在第二份副本上达到 $100\%$ 的准确率：

```{.python .input #what-attention-computes-the-positional-shortcut-1}
%%tab pytorch
model_shortcut = d2l.TinyCharLM(vocab_size=64, num_blks=1, pos='rope',
                                bias=True)
train_repeat(model_shortcut, 800, Lmin=32, Lmax=32)
first, rep, acc = eval_copy(model_shortcut, *repeated_batch(
    256, 64, 64, 32, 32, d2l.try_gpu()))
print(f'first copy {first:.2f} nats, second copy {rep:.2f} nats, '
      f'second-copy accuracy {acc:.2f}')
```

```{.python .input #what-attention-computes-the-positional-shortcut-1}
%%tab jax
model_shortcut = d2l.TinyCharLM(vocab_size=64, num_blks=1, pos='rope',
                                bias=True, rngs=nnx.Rngs(d2l.get_key()))
train_repeat(model_shortcut, 800, Lmin=32, Lmax=32)
first, rep, acc = eval_copy(model_shortcut, *repeated_batch(
    d2l.get_key(), 256, 64, 64, 32, 32))
print(f'first copy {first:.2f} nats, second copy {rep:.2f} nats, '
      f'second-copy accuracy {acc:.2f}')
```

既然回路分析认为基于内容的归纳需要两层，单层又如何复制后继？当 $L = 32$ 为常数时，位置 $i + 1$ 的目标词元总等于固定偏移 $j = i - 31$ 处的词元。单个带有常数偏置查询与键的旋转位置编码注意力头，可以完全按相对偏移 $-31$ 来注意，而根本不做内容匹配（练习 :exref:`ex_what-attention-computes-shortcut-bias`）。把 `model_shortcut` 放到周期 $L = 24$ 的模式上评估（此时目标位于偏移 $-23$），立刻就暴露出这条捷径（shortcut）：注意力仍锁在偏移 $-31$，准确率崩到随机水平（$1/64 \approx 0.02$）：

```{.python .input #what-attention-computes-the-positional-shortcut-2}
%%tab pytorch
x, L = repeated_batch(256, 64, 64, 24, 24, d2l.try_gpu())
first, rep, acc = eval_copy(model_shortcut, x, L)
with torch.inference_mode():
    m = model_shortcut.attention_weights(x[:, :-1])[0]
print(f'patterns of length 24: second-copy accuracy {acc:.2f}')
for offset in (31, 23):
    mass = m.diagonal(-offset, dim1=2, dim2=3).mean((0, 2))
    print(f'mass at offset {offset}, per head: '
          + ' '.join(f'{v:.2f}' for v in mass.tolist()))
```

```{.python .input #what-attention-computes-the-positional-shortcut-2}
%%tab jax
x, L = repeated_batch(d2l.get_key(), 256, 64, 64, 24, 24)
first, rep, acc = eval_copy(model_shortcut, x, L)
m = model_shortcut.attention_weights(x[:, :-1])[0]
print(f'patterns of length 24: second-copy accuracy {acc:.2f}')
for offset in (31, 23):
    mass = jnp.diagonal(m, -offset, axis1=2, axis2=3).mean((0, 2))
    print(f'mass at offset {offset}, per head: '
          + ' '.join(f'{v:.2f}' for v in mass.tolist()))
```

### 两块归纳回路（A Two-Block Induction Circuit）
:label:`subsec_two-block-induction`

从 $L \in \{16, \ldots, 32\}$ 中均匀抽取模式周期，就消除了任何固定偏移捷径。我们训练三个独立的两块模型与一个单块对照（全部为 `bias=False`），各训练 $5{,}000$ 步：

```{.python .input #what-attention-computes-two-blocks-learn-to-look-things-up-1}
%%tab pytorch
runs = []  # (blocks, model, history): three two-block runs, one control
for num_blks in (2, 2, 2, 1):
    model = d2l.TinyCharLM(vocab_size=64, num_blks=num_blks, pos='rope')
    runs.append((num_blks, model, train_repeat(model, 5000, 16, 32)))
models_two = [model for _, model, _ in runs[:3]]
_, model_two, hist_two = runs[0]   # Run 1: maps and curves shown for it
_, model_one, hist_one = runs[3]
x, L = repeated_batch(256, 64, 64, 16, 32, d2l.try_gpu())
print('blocks  first copy  later copies  accuracy  below 1 nat at step')
for num_blks, model, hist in runs:
    first, rep, acc = eval_copy(model, x, L)
    print(f'{num_blks:6d}{first:12.2f}{rep:14.2f}{acc:10.2f}'
          f'{drop_step(hist) or "never":>21}')
```

```{.python .input #what-attention-computes-two-blocks-learn-to-look-things-up-1}
%%tab jax
runs = []  # (blocks, model, history): three two-block runs, one control
for num_blks in (2, 2, 2, 1):
    model = d2l.TinyCharLM(vocab_size=64, num_blks=num_blks, pos='rope',
                           rngs=nnx.Rngs(d2l.get_key()))
    runs.append((num_blks, model, train_repeat(model, 5000, 16, 32)))
models_two = [model for _, model, _ in runs[:3]]
_, model_two, hist_two = runs[0]   # Run 1: maps and curves shown for it
_, model_one, hist_one = runs[3]
x, L = repeated_batch(d2l.get_key(), 256, 64, 64, 16, 32)
print('blocks  first copy  later copies  accuracy  below 1 nat at step')
for num_blks, model, hist in runs:
    first, rep, acc = eval_copy(model, x, L)
    print(f'{num_blks:6d}{first:12.2f}{rep:14.2f}{acc:10.2f}'
          f'{drop_step(hist) or "never":>21}')
```

三次两块运行在更后面副本上的准确率都超过 $90\%$（损失（loss）大约为 $0.2$--$0.4$ 奈特），而单块模型停滞在 $3$ 奈特以上（$\sim 10\%$ 的准确率，只是在提升上下文中出现过的那些词元所构成的一元组（unigram）集合）。每一次运行里，第一份副本的损失最终都略*高于*随机水平的值 $\log 64$。四个模型都学会了偏爱上下文中已经出现过的词元，而在第一个周期里这份信心放错了地方：当某个词元在那里碰巧重复时，两块模型会预测它更早的后继。此外，训练曲线在最初的平台之后出现一次突然的相变（phase transition）：

```{.python .input #what-attention-computes-two-blocks-learn-to-look-things-up-2}
%%tab pytorch, jax
steps = list(range(50, 5001, 50))
d2l.plot(steps, [[h[1] for h in hist_two], [h[1] for h in hist_one],
                 [h[0] for h in hist_two], [math.log(64)] * len(steps)],
         'step', 'loss (nats)',
         legend=['later copies, 2 blocks', 'later copies, 1 block',
                 'first copy, 2 blocks', 'log 64'], figsize=(5, 3))
```

## 回路的证据（Evidence for the Circuit）

为了核验 `model_two` 是否真的实现了 :numref:`fig_induction-circuit` 中的两步归纳回路，我们检查（1）它的注意力图，（2）它的 OV 复制矩阵（copy matrix），以及（3）注意力头消融。

### 学到的注意力头的注意力模式（Attention Patterns of the Learned Heads）

在周期 $L = 24$ 的测试序列上，我们的回路预测：至少有一个块1的注意力头应当回看一个位置（$j = i - 1$），而一旦 $i \ge 24$，块2的注意力头就应注意归纳目标（induction target）$j = i + 1 - L = i - 23$：

```{.python .input #what-attention-computes-the-heads-caught-in-the-act-1}
%%tab pytorch
x, L = repeated_batch(1, 64, 64, 24, 24, d2l.try_gpu())
with torch.inference_mode():
    maps = torch.stack(model_two.attention_weights(x[:, :-1]))
d2l.show_heatmaps(maps[:, 0], xlabel='key position',
                  ylabel='query position',
                  titles=[f'head {h}' for h in range(4)],
                  figsize=(9, 4.5), cmap='Blues')
```

```{.python .input #what-attention-computes-the-heads-caught-in-the-act-1}
%%tab jax
x, L = repeated_batch(d2l.get_key(), 1, 64, 64, 24, 24)
maps = jnp.stack(model_two.attention_weights(x[:, :-1]))
d2l.show_heatmaps(maps[:, 0], xlabel='key position',
                  ylabel='query position',
                  titles=[f'head {h}' for h in range(4)],
                  figsize=(9, 4.5), cmap='Blues')
```

为了在可变模式长度 $L \in \{16, \ldots, 32\}$ 上、并在全部三次运行中量化这两种角色，`head_scores` 计算每个注意力头在前一个词元（$j = i - 1$）上、以及在归纳目标（$i \ge L$ 时 $j = i + 1 - L$）上的平均注意力权重：

```{.python .input #what-attention-computes-the-heads-caught-in-the-act-2}
%%tab pytorch
@torch.inference_mode()
def head_scores(model, x, L):
    """Mean attention on the previous token and on the induction target:
    shape (blocks, 2, heads)."""
    maps = torch.stack(model.attention_weights(x[:, :-1]))
    i = torch.arange(maps.shape[-1], device=x.device)
    tgt = i + 1 - L[:, None]               # Induction target of query i
    is_tgt = i == tgt[..., None]           # (batch, query, key)
    valid = tgt >= 1                       # Query token occurred before
    prev = maps.diagonal(-1, dim1=3, dim2=4).mean((1, 3))
    ind = (maps * is_tgt[:, None]).sum(-1)  # (blocks, batch, heads, query)
    ind = (ind * valid[:, None]).sum((1, 3)) / valid.sum()
    return torch.stack((prev, ind), 1)

x, L = repeated_batch(256, 64, 64, 16, 32, d2l.try_gpu())
all_scores = [head_scores(model, x, L) for model in models_two]
scores = all_scores[0]  # Run 1, whose maps are shown above
for r, run_scores in enumerate(all_scores):
    for b, rows in enumerate(run_scores.tolist()):
        for name, row in zip(('previous', 'induction'), rows):
            print(f'run {r + 1}, block {b + 1}, {name:<9}: '
                  + ' '.join(f'{v:.2f}' for v in row))
```

```{.python .input #what-attention-computes-the-heads-caught-in-the-act-2}
%%tab jax
def head_scores(model, x, L):
    """Mean attention on the previous token and on the induction target:
    shape (blocks, 2, heads)."""
    maps = jnp.stack(model.attention_weights(x[:, :-1]))
    i = jnp.arange(maps.shape[-1])
    tgt = i + 1 - L[:, None]               # Induction target of query i
    is_tgt = i == tgt[..., None]           # (batch, query, key)
    valid = tgt >= 1                       # Query token occurred before
    prev = jnp.diagonal(maps, -1, axis1=3, axis2=4).mean((1, 3))
    ind = (maps * is_tgt[:, None]).sum(-1)  # (blocks, batch, heads, query)
    ind = (ind * valid[:, None]).sum((1, 3)) / valid.sum()
    return jnp.stack((prev, ind), 1)

x, L = repeated_batch(d2l.get_key(), 256, 64, 64, 16, 32)
all_scores = [head_scores(model, x, L) for model in models_two]
scores = all_scores[0]  # Run 1, whose maps are shown above
for r, run_scores in enumerate(all_scores):
    for b, rows in enumerate(run_scores.tolist()):
        for name, row in zip(('previous', 'induction'), rows):
            print(f'run {r + 1}, block {b + 1}, {name:<9}: '
                  + ' '.join(f'{v:.2f}' for v in row))
```

在每一次运行中，都有一到三个块1的注意力头特化为前一词元头，而块2的注意力头把注意力集中在归纳目标 $j = i + 1 - L$ 上。

### 复制矩阵（The Copy Matrix）

注意位置 $j$ 能够预测 $x_j$，仅当块2的 OV 回路提升词元 $x_j$ 的 logit。令

$$
C_{ab} = \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\, \bar{\mathbf{h}}_a
$$
:eqlabel:`eq_copy-matrix`

表示当一个块上求和得到的 OV 回路读到持有词元 $a$ 的那些位置上的平均残差流向量 $\bar{\mathbf{h}}_a$（或原始嵌入 $\mathbf{e}_a$）时，赋予词元 $b$ 的 logit 提升。一个会复制的 OV 回路，在几乎全部 $64$ 行上都把该行的最大值放在对角线（$b = a$）上（随机情况下则为 $1/64 \approx 0.02$）：

```{.python .input #what-attention-computes-copy-matrix-definitions}
%%tab pytorch
def circuits(model, blk):
    """W_QK and W_OV of every head of block blk, each (heads, D, D)."""
    # nn.Linear stores its weight as (output, input), the orientation of the
    # column-vector equations, so no transpose is needed
    W_qkv = model.blks[blk]['qkv'].weight           # (3D, D): W_q; W_k; W_v
    W_o = model.blks[blk]['proj'].weight            # (D, D): heads in columns
    H, D = model.num_heads, W_o.shape[0]
    W_q, W_k, W_v = W_qkv.reshape(3, H, D // H, D)  # Each (H, d_h, D)
    W_QK = W_q.mT @ W_k
    W_OV = W_o.reshape(D, H, D // H).transpose(0, 1) @ W_v
    return W_QK, W_OV

@torch.inference_mode()
def copy_matrix(model, blk, X=None):
    """C[a, b] = e_b^T W_OV h_a: W_OV summed over the heads of blk, h_a the
    mean stream vector entering blk at the positions of token a in X, or the
    embedding e_a if X is None."""
    E = h = model.token_emb.weight
    if X is not None:
        S = model.stream(X, blk)[0]            # The stream entering blk
        h = torch.zeros_like(E).index_add_(0, X.flatten(), S.flatten(0, 1))
        h = h / torch.bincount(X.flatten(), minlength=len(E))[:, None]
    W_OV = circuits(model, blk)[1].sum(0)
    return h @ W_OV.T @ E.T

def diagonal_share(C):
    """Fraction of the rows of C whose largest entry is on the diagonal."""
    rows = torch.arange(len(C), device=C.device)
    return float((C.argmax(-1) == rows).float().mean())
```

```{.python .input #what-attention-computes-copy-matrix-definitions}
%%tab jax
def circuits(model, blk):
    """W_QK and W_OV of every head of block blk, each (heads, D, D)."""
    # nnx.Linear stores its kernel as (input, output), the transpose of the
    # column-vector equations, so both kernels are transposed first
    W_qkv = model.blks[blk]['qkv'].kernel[...].T    # (3D, D): W_q; W_k; W_v
    W_o = model.blks[blk]['proj'].kernel[...].T     # (D, D): heads in columns
    H, D = model.num_heads, W_o.shape[0]
    W_q, W_k, W_v = W_qkv.reshape(3, H, D // H, D)  # Each (H, d_h, D)
    W_QK = W_q.mT @ W_k
    W_OV = W_o.reshape(D, H, D // H).swapaxes(0, 1) @ W_v
    return W_QK, W_OV

def copy_matrix(model, blk, X=None):
    """C[a, b] = e_b^T W_OV h_a: W_OV summed over the heads of blk, h_a the
    mean stream vector entering blk at the positions of token a in X, or the
    embedding e_a if X is None."""
    E = h = model.token_emb.embedding[...]
    if X is not None:
        S = model.stream(X, blk)[0]            # The stream entering blk
        h = jnp.zeros_like(E).at[X.flatten()].add(S.reshape(-1, E.shape[1]))
        h = h / jnp.bincount(X.flatten(), length=len(E))[:, None]
    W_OV = circuits(model, blk)[1].sum(0)
    return h @ W_OV.T @ E.T

def diagonal_share(C):
    """Fraction of the rows of C whose largest entry is on the diagonal."""
    return float((C.argmax(-1) == jnp.arange(len(C))).mean())
```

在全部三次两块训练运行上（既在块1的平均残差流 $\bar{\mathbf{h}}_a$ 上，也在原始词元嵌入 $\mathbf{e}_a$ 上）以及在单块对照模型上评估 `diagonal_share(copy_matrix(...))`，可以看到 OV 回路形成一张近乎对角的复制矩阵：

```{.python .input #what-attention-computes-the-circuit-is-in-the-weights}
%%tab pytorch
x, L = repeated_batch(256, 64, 64, 16, 32, d2l.try_gpu())
print('rows whose largest entry is the diagonal (chance 1/64)')
print(f'{"":<32}   run 1   run 2   run 3')
for name, X in (('2 blocks, block 2, mean stream', x),
                ('2 blocks, block 2, embeddings', None)):
    shares = [diagonal_share(copy_matrix(m, 1, X)) for m in models_two]
    print(f'{name:<32}' + ''.join(f'{v:8.2f}' for v in shares))
print(f'{"1 block, mean stream":<32}'
      f'{diagonal_share(copy_matrix(model_one, 0, x)):8.2f}')
d2l.show_heatmaps(copy_matrix(model_two, 1, x)[None, None].cpu(),
                  xlabel='logit boosted', ylabel='token attended to',
                  figsize=(3.6, 3.6), cmap='Blues')
```

```{.python .input #what-attention-computes-the-circuit-is-in-the-weights}
%%tab jax
x, L = repeated_batch(d2l.get_key(), 256, 64, 64, 16, 32)
print('rows whose largest entry is the diagonal (chance 1/64)')
print(f'{"":<32}   run 1   run 2   run 3')
for name, X in (('2 blocks, block 2, mean stream', x),
                ('2 blocks, block 2, embeddings', None)):
    shares = [diagonal_share(copy_matrix(m, 1, X)) for m in models_two]
    print(f'{name:<32}' + ''.join(f'{v:8.2f}' for v in shares))
print(f'{"1 block, mean stream":<32}'
      f'{diagonal_share(copy_matrix(model_one, 0, x)):8.2f}')
d2l.show_heatmaps(copy_matrix(model_two, 1, x)[None, None],
                  xlabel='logit boosted', ylabel='token attended to',
                  figsize=(3.6, 3.6), cmap='Blues')
```

请注意两个有启发性的微妙之处：（1）单块对照*同样*学到了一张对角的 OV 复制矩阵，说明没有 QK 上的 K 复合、单靠 OV 复制，并不能检索出上下文中的后继（见练习 :exref:`ex_what-attention-computes-k-composition`）；（2）块2从块1的流 $\bar{\mathbf{h}}_a$ 复制，比仅从原始嵌入 $\mathbf{e}_a$ 复制更可靠，后者的对角占比在不同运行之间相差很大。

### 注意力头消融（Head Ablation）
:label:`subsec_head-ablation`

为了检验因果上的必要性，`ablate` 把一个块中所选注意力头的输出投影切片 $\mathbf{W}_o^m$ 置零。我们比较三种做法：移除块1的前一词元头（得分 $> 0.2$）、移除块1其余的注意力头，以及按从强到弱的顺序累积移除块2的归纳头：

```{.python .input #what-attention-computes-head-ablation-1}
%%tab pytorch
def ablate(model, blk, heads):
    """Copy of model with the given heads of block blk removed."""
    model = copy.deepcopy(model)
    W_o = model.blks[blk]['proj'].weight   # (D, D): heads side by side
    with torch.no_grad():
        W_o.view(W_o.shape[0], model.num_heads, -1)[:, heads] = 0
    return model
```

```{.python .input #what-attention-computes-head-ablation-1}
%%tab jax
def ablate(model, blk, heads):
    """Copy of model with the given heads of block blk removed."""
    model = nnx.clone(model)
    W_o = model.blks[blk]['proj'].kernel   # (D, D): heads stacked in rows
    W = W_o[...].reshape(model.num_heads, -1, W_o.shape[1])
    W_o[...] = W.at[jnp.array(heads, dtype=int)].set(0).reshape(W_o.shape)
    return model
```

在全部三个训练好的两块模型上应用 `ablate`，可以量化：移除块1的前一词元头，与移除块2得分最高的归纳头相比，更后面副本的交叉熵与复制准确率各自下降多少：

```{.python .input #what-attention-computes-head-ablation-2}
%%tab pytorch
x, L = repeated_batch(256, 64, 64, 16, 32, d2l.try_gpu())
H, table = model_two.num_heads, {}  # Variant: (loss, accuracy) per run
for r, (model, s) in enumerate(zip(models_two, all_scores)):
    prev = [h for h in range(H) if s[0, 0, h] > 0.2]  # Previous-token heads
    rest = [h for h in range(H) if h not in prev]
    order = s[1, 1].argsort(descending=True).tolist()  # Strongest first
    print(f'run {r + 1}: block 1 previous-token heads {prev}, others {rest}')
    variants = {'none': model,
                'block 1, previous-token heads': ablate(model, 0, prev),
                'block 1, all other heads': ablate(model, 0, rest)}
    for k in range(1, H + 1):
        variants[f'block 2, top {k} induction'] = ablate(model, 1, order[:k])
    for name, variant in variants.items():
        table.setdefault(name, []).append(eval_copy(variant, x, L)[1:])
table['one-block model'] = [eval_copy(model_one, x, L)[1:]]
print(f'{"heads removed":<31}later-copy loss / accuracy: run 1, 2, 3')
for name, cols in table.items():
    print(f'{name:<31}'
          + ''.join(f'{rep:7.2f} /{acc:5.2f}' for rep, acc in cols))
```

```{.python .input #what-attention-computes-head-ablation-2}
%%tab jax
x, L = repeated_batch(d2l.get_key(), 256, 64, 64, 16, 32)
H, table = model_two.num_heads, {}  # Variant: (loss, accuracy) per run
for r, (model, s) in enumerate(zip(models_two, all_scores)):
    prev = [h for h in range(H) if s[0, 0, h] > 0.2]  # Previous-token heads
    rest = [h for h in range(H) if h not in prev]
    order = jnp.argsort(-s[1, 1]).tolist()  # Strongest first
    print(f'run {r + 1}: block 1 previous-token heads {prev}, others {rest}')
    variants = {'none': model,
                'block 1, previous-token heads': ablate(model, 0, prev),
                'block 1, all other heads': ablate(model, 0, rest)}
    for k in range(1, H + 1):
        variants[f'block 2, top {k} induction'] = ablate(model, 1, order[:k])
    for name, variant in variants.items():
        table.setdefault(name, []).append(eval_copy(variant, x, L)[1:])
table['one-block model'] = [eval_copy(model_one, x, L)[1:]]
print(f'{"heads removed":<31}later-copy loss / accuracy: run 1, 2, 3')
for name, cols in table.items():
    print(f'{name:<31}'
          + ''.join(f'{rep:7.2f} /{acc:5.2f}' for rep, acc in cols))
```

消融块1的前一词元头，会使更后面副本的准确率跌到低于 $0.2$，与单块模型同一水平，从而确认它们是必要的。有趣的是，消融块1的*其他*注意力头同样会破坏检索：因为 `copy_matrix` 依赖的是块1变换之后的流（而且置零消融（zero ablation）会在未经归一化的网络里挪动流的范数；关于均值消融（mean ablation），见练习 :exref:`ex_what-attention-computes-circuit-ablation`），块2也依赖这些头。在块2中，四个注意力头冗余地分担归纳工作，必须消融多个头，准确率才会降到随机水平。

## 上下文学习（In-Context Learning）

### 对未见模式的泛化（Generalization to Unseen Patterns）
:label:`subsec_unseen-patterns`

因为存在 $64^{16} \approx 8 \times 10^{28}$ 种可能的模式，每条测试序列都是新的，并且在训练分布上所有词元对都同样可能。归纳回路凭借上下文窗口中的一次出现，当场把每个词元绑定到它的后继上——这是*上下文学习*的一个最小实例：

```{.python .input #what-attention-computes-completing-patterns-it-has-never-seen}
%%tab pytorch
x, L = repeated_batch(512, 64, 64, 24, 24, d2l.try_gpu())
with torch.inference_mode():
    acc = (model_two(x[:, :-1]).argmax(-1) == x[:, 1:]).float().mean(0)
d2l.plot([torch.arange(1, 64), [24, 24]], [acc.cpu(), [0, 1]],
         'target position', 'accuracy', fmts=('-', 'k:'))
```

```{.python .input #what-attention-computes-completing-patterns-it-has-never-seen}
%%tab jax
x, L = repeated_batch(d2l.get_key(), 512, 64, 64, 24, 24)
acc = (model_two(x[:, :-1]).argmax(-1) == x[:, 1:]).mean(0)
d2l.plot([jnp.arange(1, 64), [24, 24]], [acc, [0, 1]],
         'target position', 'accuracy', fmts=('-', 'k:'))
```

准确率从第一份副本上的 $1/64$（以及重新开始的边界 $t = 24$，此处内容匹配尚未见到重复词元）跳到位置 $25$ 处的大约 $0.8$，并在再往后几个位置超过 $0.9$。

重新开始之后，剩下的误差从何而来？当一个词元在长度为 $L$ 的模式中以不同的后继出现 $K > 1$ 次时，只按当前词元匹配是有歧义的：在 $K$ 次出现中均匀选取，成功概率为 $1/K$。对 $L = 24$ 与 $p = 1/64$，一个词元在模式中发生重复的概率为 $1 - (63/64)^{23} \approx 0.30$，而均匀的单词元匹配所预测的总体准确率为

$$
\mathbb{E}\left[\frac{1}{K}\right] = \frac{1 - (1 - p)^L}{L p} \approx 0.84, \qquad p = \frac{1}{64},
$$

并且仅在重复词元上为 $\approx 0.47$。按 $K = 1$（唯一）与 $K > 1$（重复）拆开测试位置，三次运行在唯一词元上达到 $0.97$ 或更高，在重复词元上大约为 $0.7$--$0.9$，远高于 $0.47$ 这一单词元基线（baseline）。一个我们在此并不检验的合理解释是：模型还会匹配更长的 $n$ 元组（n-gram）上下文，并偏好某些旋转位置编码偏移（练习 :exref:`ex_what-attention-computes-paths`）：

```{.python .input #what-attention-computes-generalization-to-unseen-patterns-1}
%%tab pytorch
period, num_steps = 24, 64
x, _ = repeated_batch(512, num_steps, 64, period, period, d2l.try_gpu())
pattern = x[:, :period]
K = (pattern[:, :, None] == pattern[:, None, :]).sum(-1)  # Count in pattern
K = K[:, torch.arange(period, num_steps - 1) % period]  # Current token
parts = (K == 1, K > 1, K > 0)           # Unique, repeated, all
rows = {'share of targets': [p.float().mean() for p in parts],
        'single-token match': [(1 / K[p]).mean() for p in parts]}
for r, model in enumerate(models_two):
    with torch.inference_mode():
        hit = (model(x[:, :-1]).argmax(-1) == x[:, 1:])[:, period:]
    rows[f'run {r + 1} accuracy'] = [hit[p].float().mean() for p in parts]
print(f'{"current token":<18}   unique repeated      all')
for name, row in rows.items():
    print(f'{name:<18}' + ''.join(f'{v:9.2f}' for v in row))
```

```{.python .input #what-attention-computes-generalization-to-unseen-patterns-1}
%%tab jax
period, num_steps = 24, 64
x, _ = repeated_batch(d2l.get_key(), 512, num_steps, 64, period, period)
pattern = x[:, :period]
K = (pattern[:, :, None] == pattern[:, None, :]).sum(-1)  # Count in pattern
K = K[:, jnp.arange(period, num_steps - 1) % period]  # Current token
parts = (K == 1, K > 1, K > 0)           # Unique, repeated, all
rows = {'share of targets': [p.mean() for p in parts],
        'single-token match': [(1 / K[p]).mean() for p in parts]}
for r, model in enumerate(models_two):
    hit = (model(x[:, :-1]).argmax(-1) == x[:, 1:])[:, period:]
    rows[f'run {r + 1} accuracy'] = [hit[p].mean() for p in parts]
print(f'{"current token":<18}   unique repeated      all')
for name, row in rows.items():
    print(f'{name:<18}' + ''.join(f'{v:9.2f}' for v in row))
```

### 更大模型中的归纳头（Induction Heads in Larger Models）
:label:`subsec_induction-larger-models`

:citet:`Olsson.Elhage.Nanda.ea.2022` 表明，归纳头是在各个规模的语言模型的一次突然相变中形成的，与一般性上下文学习的出现相吻合（练习 :exref:`ex_what-attention-computes-text`）。除了复制与模糊的模式补全，注意力层还可以在回归任务上实现上下文中的梯度（gradient）步（练习 :exref:`ex_what-attention-computes-in-context-regression`，:cite:`Oswald.Niklasson.Randazzo.ea.2023`），不过预训练（pretraining）语言模型是否以这种方式在上下文中学习，仍有争议 :cite:`Shen.Mishra.Khashabi.2024`。

我们的分析所依赖的模型既没有归一化，也没有多层感知机，而真正的 Transformer 块（Transformer block）（:numref:`chap_transformers`）两者都有。每一项改变的都是方法，而不是想法。层归一化（layer normalization, LayerNorm）按流自身的范数重新缩放该流，因此只有把这个尺度固定住，从流到 logit 的映射才是线性的；回路分析把它冻结在观测到的值上，其余仍照先前的方式处理。多层感知机增加了不经过任何注意力模式的路径，而且一个注意力头的输出可能在更后面的头读到它之前就被多层感知机改写。最后，训练好的语言模型中的归纳头做的是模糊匹配：对于仅仅与先前所见词元相似、而非相同的词元，它们也能完成 $[\mathrm{A}^*][\mathrm{B}^*] \ldots [\mathrm{A}] \to [\mathrm{B}]$。

## 作为解释的注意力权重（Attention Weights as Explanations）

我们的考察说明，为何仅凭注意力热图并不足以充当机制性解释：

* **重要的注意力头可以有不起眼的图：** 块1里那些不是前一词元头的头，在热图中看起来毫无作为，然而消融它们却破坏了块2的检索。
* **尖锐的图可以几乎没有作用：** 在预训练语言模型中，闲置的注意力头常常把大部分权重放在第一个词元上（一个*注意力下沉（attention sink）*），其 OV 向量的范数接近于零 :cite:`Xiao.Tian.Chen.ea.2024,Gu.Pang.Du.ea.2025`。

:numref:`tab_induction-evidence` 总结了用来验证归纳回路的证据层级。

:支持归纳头解释的证据，按层级。
:label:`tab_induction-evidence`

| 本节中的检查 | 证据层级 | 得到支持的结论 | 尚存的局限 |
|:--|:--|:--|:--|
| 更后面副本的损失 | 行为 | 两块能解决重复词元任务，一块不能 | 指不出任何组件 |
| 周期改变 | 输入干预 | 固定周期模型用的是位置，而不是内容 | 既改变任务，也改变输入 |
| 注意力头得分 | 激活 | 注意力头按所预测的偏移去注意 | 漏掉了值的变换 |
| 复制矩阵 | 权重与平均激活 | 块2的 OV 回路复制词元 | 在一个并不做检索的模型里也同样存在 |
| 注意力头消融 | 组件干预 | 更后面副本的预测需要块1的全部，而不只是它的前一词元头，并且需要块2的归纳头 | 置零会使流离开其训练分布 |

## 小结

每个注意力头通过两个秩至多为 $d_h$ 的矩阵作用于残差流：**QK 回路** $\mathbf{W}_q^\top \mathbf{W}_k$ 决定它在何处注意，**OV 回路** $\mathbf{W}_o \mathbf{W}_v$ 决定它向目标位置写入什么向量。单层注意力可以表示二元组与跳跃三元组（包括单词元复制），而要完成新颖的上下文模式 $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$，至少需要两层，这样**前一词元头**与做匹配并复制的**归纳头**才能经由残差流复合。在可变周期的重复随机模式上训练时，两块模型经历一次急剧的相变，上下文准确率超过 $90\%$，而固定周期则允许单块模型利用一条脆弱的位置捷径。因此，要确定一个注意力头在实践中究竟计算什么，需要把注意力模式探测、OV 权重检查与因果注意力头消融结合起来。

## 练习

1. **绑定的二元组。** 在零个块时，词元 $a$ 之后词元 $b$ 的 logit 是 $\mathbf{e}_b^\top \mathbf{e}_a$，因此仅凭嵌入的几何就决定了模型偏好哪一个后继。当 $\mathbf{e}_b^\top \mathbf{e}_a$ 是该行最大的 logit 时，称 $b$ 为 $a$ 的*最优后继*，并假设没有并列。
    1. 证明：若所有嵌入的范数都相同，则每个词元的最优后继就是该词元本身。
    1. 去掉范数相等这一假设。证明：词元 $b \neq a$ 能够成为 $a$ 的最优后继，仅当 $\|\mathbf{e}_b\| > \|\mathbf{e}_a\|$，并由此得出，最优后继不能构成 $k \geq 2$ 的环 $a_1 \to a_2 \to \cdots \to a_k \to a_1$。
    1. 设在某语料中，字符 `t` 最频繁的后继是 `h`，`h` 的是 `e`，`e` 的是空格，空格的是 `t`。证明：无论训练多久，没有任何零块模型能把这四个都再现为最优后继。
    1. 在单块模型中，第一个位置上的每个注意力头都只注意该位置。把那里的 logit 写成 $\mathbf{E}\mathbf{M} \mathbf{e}_{x_0}$，其中矩阵 $\mathbf{M}$ 由各 OV 回路构成，并解释为何前面各部分的两条约束都不适用于 $\mathbf{E}\mathbf{M}\mathbf{E}^\top$。
   :exlabel:`ex_what-attention-computes-tied-bigrams`

1. **穿过两个块的路径。** 固定一个模型在 $T$ 个词元的序列上的注意力模式，该模型有 $N$ 个块、每块 $H$ 个注意力头，并把元素为 $\alpha_{ij}^{\ell m}$ 的 $T \times T$ 矩阵记为 $\mathbf{A}^{\ell m}$。
    1. 把 :eqref:`eq_stream-update` 在 $N = 2$ 时的 logit 展开成路径项之和。证明：经过块1的注意力头 $m$ 与块2的注意力头 $m'$ 的那条路径，表现得像单个注意力头，其模式为 $\mathbf{A}^{2m'}\mathbf{A}^{1m}$，OV 回路为 $\mathbf{W}_{\mathrm{OV}}^{2m'}\mathbf{W}_{\mathrm{OV}}^{1m}$，并界定该回路的秩。
    1. 数出 $N$ 个块的路径项数目，并对 `model_two` 求出这个数目。
    1. 在训练好的模型中，块2的模式并不是固定的：它们通过块2的 QK 回路依赖于 $\mathbf{h}^{(1)}$。把 $\mathbf{h}_i^{(1)}$ 与 $\mathbf{h}_j^{(1)}$ 代入 :eqref:`eq_qkov` 的得分，并按查询一侧、键一侧、或两侧是否包含某个块1注意力头的输出，给这些项归类。这些项称为 *Q 复合（Q-composition）* 与 *K 复合*，而第一部分里的那条路径是 *V 复合（V-composition）* :cite:`Elhage.Nanda.Olsson.ea.2021`。:numref:`fig_induction-circuit` 的归纳回路依赖的是哪一类项？
    1. 证明：当块1含有注意偏移 $-1$ 与 $-2$ 的注意力头时，两个块可以在双词元前缀 $(x_{i-1}, x_i)$ 上做匹配，并指出承载匹配每一半的那个复合项的名称。
   :exlabel:`ex_what-attention-computes-paths`

1. [code] **没有偏置的捷径。** :numref:`subsec_fixed-offset-shortcut` 的固定偏移模型带有投影偏置。
    1. 设某个注意力头在旋转之前的查询与键，在每个位置上都是相同的常数向量 $\mathbf{q}$ 与 $\mathbf{k}$。利用 $\mathbf{R}_i^\top \mathbf{R}_j = \mathbf{R}_{j-i}$ 证明得分只依赖于偏移 $j - i$，并解释可以如何选取 $\mathbf{q}$ 与 $\mathbf{k}$，使得得分在偏移 $-31$ 处最大。
    1. 没有偏置时，每个查询和每个键都是流的线性函数。词元嵌入里必须含有什么，注意力头才能产生近乎常数的查询与键？
    1. 以 `bias=False` 把正文中的单块模型训练三次，报告第二份副本的准确率，以及每个注意力头在偏移 31 处的注意力。没有偏置时这条捷径形成得有多稳定，它能否经受周期为 24 的探测？
   :exlabel:`ex_what-attention-computes-shortcut-bias`

1. **不改变任何东西的权重。** 由 :eqref:`eq_stream-update`，查询 $i$ 处某个注意力头的输出是 $\mathbf{W}_{\mathrm{OV}} \sum_j \alpha_{ij}\, \mathbf{h}_j$，而 softmax 使每一个落在未加掩码（mask）的键上的权重 $\alpha_{ij}$ 都为正。:citet:`Jain.Wallace.2019` 发现，在训练好的文本分类器中，相当不同的注意力分布常常不改变预测，并由此得出注意力权重并不能解释预测。
    1. 证明：在 $n$ 个键上、与 $\boldsymbol{\alpha}_i$ 给出相同注意力头输出的那些注意力分布，在 $\boldsymbol{\alpha}_i$ 附近包含一个维数至少为 $n - 1 - d_h$ 的仿射子空间的一部分。对送入 `model_two` 的 63 词元输入的最后一个查询，计算这个界。
    1. 第一部分的替代分布是逐个输入构造的，:citet:`Jain.Wallace.2019` 的那些也是如此。:citet:`Wiegreffe.Pinter.2019` 认为，一个替代方案只有在如下情形才构成对解释的反驳：同一个训练好的模型在每一个输入上都产生这样的替代，同时做出几乎相同的预测。解释为何第一部分的维数计数丝毫不能说明这样的模型是否存在，并描述一个能对 `model_two` 判定这一点的实验。

1. [code] **置零消融与均值消融。** :numref:`subsec_head-ablation` 的消融把注意力头的输出设为零。
    1. 解释为何把某个注意力头在 `proj` 中的那些列置零，恰好移除该头对残差流的贡献。当移除一个块1的注意力头时，哪些注意力模式保持不变，哪些可能改变？
    1. 注意力头的输出在训练中从不为零，因此置零会把流移到模型未曾见过的状态。*均值消融*改为用注意力头 $m$ 的输出 $\mathbf{o}_m$ 在各位置与各序列上的平均 $\bar{\mathbf{o}}_m$ 来替换它。请实现它：构建一个 `bias=True` 的 `TinyCharLM`，把 `model_two` 的权重复制进去并使 `qkv` 偏置为零，把注意力头 $m$ 在 `proj` 中的列置零，并把 `proj` 的偏置设为这些列在置零之前与 $\bar{\mathbf{o}}_m$ 的乘积。重复正文中的消融。移除块1中那些不是前一词元头的注意力头，是否仍然破坏检索，这一答案支持 :numref:`subsec_head-ablation` 的两种解读中的哪一种？
    1. 单独移除块2的第二强归纳头。把两个单头各自引起的更后面副本损失增幅之和，与两个头一起移除时的增幅相比较。这一比较说明这些注意力头如何分担工作？
    1. 均值消融消除了 :numref:`tab_induction-evidence` 中的哪些局限，哪些仍然存在？
   :exlabel:`ex_what-attention-computes-circuit-ablation`

1. [code] **权重中的 K 复合。** ● 归纳头的匹配之所以成立，是因为块2的 QK 回路读到了块1的 OV 回路写进流中的内容。
    1. 对 `model_two` 的块1注意力头 $m$ 与块2注意力头 $m'$ 的每一对，计算这个 $64 \times 64$ 矩阵
       $$\mathbf{E}\, \mathbf{W}_{\mathrm{QK}}^{2m'}\, \mathbf{W}_{\mathrm{OV}}^{1m}\, \mathbf{E}^\top,$$
       其元素 $(a, b)$ 是查询词元 $a$ 对一个前驱为 $b$ 的键的得分。像 :eqref:`eq_copy-matrix` 的复制检验对复制所做的那样，度量最大元素落在对角线上的行所占的比例。
    1. 与同一些块2注意力头的直接路径 $\mathbf{E}\, \mathbf{W}_{\mathrm{QK}}^{2m'}\, \mathbf{E}^\top$ 相比较。哪些注意力头对承载了这一匹配，它们与 `head_scores` 基于注意力的得分是否一致？
    1. 这一计算忽略了旋转位置编码在 QK 回路内部施加的旋转。对某个固定偏移纳入相对旋转 $\mathbf{R}_{j-i}$，并检查在偏移 $-23$ 处这样做是否改变这些配对的排序。
   :exlabel:`ex_what-attention-computes-k-composition`

1. [code] **迈出一步梯度的注意力头。** ● 归纳头靠复制从上下文中学习。模型也可以从上下文里带标签（label）的样本推断出一条规则。设一条序列中放着对 $(\mathbf{x}_i, y_i)$，$i = 1, \ldots, n$，其中 $\mathbf{x}_i \in \mathbb{R}^p$ 为标准正态，$y_i = \mathbf{w}^\top \mathbf{x}_i$，向量 $\mathbf{w}$ 对每条序列重新抽取，其后跟有一个待预测标签的查询 $\mathbf{x}_q$。
    1. 证明：对 $\frac{1}{2}\sum_i (y_i - \mathbf{w}^\top \mathbf{x}_i)^2$ 做一步梯度下降，从 $\mathbf{w} = \mathbf{0}$ 出发、学习率（learning rate）为 $\eta$，所给出的预测是 $\hat{y}_q = \eta \sum_i y_i\, \mathbf{x}_i^\top \mathbf{x}_q$。把它读成没有 softmax 的注意力：什么充当查询、键和值？将它与 :numref:`sec_windowed-linear-attention` 中特征映射为 $\phi(\mathbf{x}) = \mathbf{x}$ 的线性注意力（linear attention）相比较。
    1. 给每个样本以词元 $\mathbf{z}_i = [\mathbf{x}_i; y_i] \in \mathbb{R}^{p+1}$，给查询以词元 $\mathbf{z}_q = [\mathbf{x}_q; 0]$。为一个没有 softmax 的注意力头选取查询、键与值映射，使其在查询词元处的输出为 $\hat{y}_q$。为何查询词元也注意它自身并无影响？实现该头，并对照梯度步加以检验。该头的权重是否依赖于 $\mathbf{w}$？
    1. 取 $\eta = 1/n$，证明这一步给出 $\mathbf{w}_1 = \big(\frac{1}{n}\sum_i \mathbf{x}_i \mathbf{x}_i^\top\big) \mathbf{w}$，并且 $\mathbb{E}\,\|\mathbf{w}_1 - \mathbf{w}\|^2 = \frac{p+1}{n}\|\mathbf{w}\|^2$。提示：对标准正态的 $\mathbf{x}$，$\mathbb{E}[(\mathbf{x}^\top \mathbf{w})^2 \|\mathbf{x}\|^2] = (p+2)\|\mathbf{w}\|^2$。由此得出，$\hat{y}_q$ 的期望平方误差相对于 $y_q$ 的方差是 $(p+1)/n$。
    1. 对 $p = 8$，在 $n = 10$、100 与 1000 处各用 500 条序列度量相对误差，并与预测 $9/n$ 相比较。在 $n = 10$ 时，该头与始终预测为零相比如何？
   :exlabel:`ex_what-attention-computes-in-context-regression`

1. [extended] **文本中的归纳头。** ●● :citet:`Olsson.Elhage.Nanda.ea.2022` 把语言模型中归纳头的形成，与上下文学习的一次突然增益联系起来，该增益度量为损失从上下文靠前的位置到靠后的位置的下降。请在 :numref:`subsec_pos-experiment` 的字节级模型上检验这一点。
    1. 在 :numref:`subsec_pos-experiment` 的 WikiText-103 字节上，以 `pos='rope'` 训练 `d2l.TinyCharLM`，共 30 轮，每轮 `d2l.train_steps` 100 步。每一轮之后记录两个量。第一个是块2某个注意力头在文本词表上、模式长度为 16 到 32 的重复随机序列中的最大归纳目标得分，用 `head_scores` 计算。第二个是上下文增益，即目标位置 0 到 15 的验证损失减去位置 96 到 127 的验证损失。
    1. 把这两个量相对训练步数作图。归纳得分与上下文增益是否在同一段区间内上升？
    1. 训练之后，用 `ablate` 移除归纳得分最高的那些块2注意力头，并再次度量上下文增益与验证损失。这些头承载了多大一部分增益？
    1. 重复随机序列除了重复之外没有任何结构，而文本在不规则的距离上重复单词与短语。如果文本中没有重复的单词，你的哪些结果会改变，为什么？
   :exlabel:`ex_what-attention-computes-text`

[讨论](https://d2l.discourse.group/t/36773)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §10.7]{.kicker}

注意力回路：残差流、QK/OV 分解与归纳头<br>**残差流 · QK 回路与 OV 回路 · 跳跃三元组 · 两层归纳头 · 因果注意力头消融 · 上下文学习**
:::
:::

::: {.slide title="为何仅凭注意力热图无法解释一个注意力头"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **位置捷径可以模仿检索：** 在重复某个随机 32 词元模式的 64 词元序列上训练的单块模型，靠回看 $31$ 个位置，在第二份副本上达到 **$100\%$ 准确率**。
- **在周期 24 上测试揭穿这一假象：** 在 24 词元模式上评估时，它的准确率崩到 **$1.6\%$（随机水平）**，因为它的注意力头仍盲目地盯着偏移 $-31$。
:::

::: {.col .fig .big}
@fig:ch10-attn-circ-shortcut-illusion
:::
:::
:::

::: {.slide title="把多头输出分解为各注意力头之和"}
[注意力头的加法分解]{.kicker}

::: {.cols .vc}
::: {.col}
- 把 $\mathbf{W}_o \in \mathbb{R}^{d \times H d_h}$ 划分成 $H$ 个列切片 $\mathbf{W}_o^m \in \mathbb{R}^{d \times d_h}$，就把多头注意力（multi-head attention）改写成 $H$ 次彼此独立的更新之和：
  $$\sum_{m=1}^H \mathbf{W}_o^m \mathbf{u}_m = \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^m\,\big(\mathbf{W}_o^m \mathbf{W}_v^m\big)\,\mathbf{h}_j$$
- **只有乘积 $\mathbf{W}_o^m \mathbf{W}_v^m$ 起作用：** 值投影 $\mathbf{W}_v^m$ 与输出切片 $\mathbf{W}_o^m$ 仅仅通过它们秩为 $d_h$ 的乘积起作用。
:::

::: {.col .fig}
@fig:ch10-attn-circ-additive-heads
:::
:::
:::

::: {.slide title="每个注意力头是两个秩为 d_h 的矩阵：QK 与 OV"}
[QK 回路与 OV 回路]{.kicker}

::: {.cols .vc}
::: {.col}
- 宽度为 $d_h$ 的每个注意力头，完全由两个秩 $\le d_h$ 的 $d \times d$ 矩阵所确定（Elhage et al., 2021）：
  $$\mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k, \qquad \mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v$$
- **QK 回路（$\mathbf{W}_{\mathrm{QK}}$）：** 决定该头*在何处*注意的双线性形式（$\alpha_{ij}$）。
- **OV 回路（$\mathbf{W}_{\mathrm{OV}}$）：** 决定把*什么*向量 $\mathbf{W}_{\mathrm{OV}}\mathbf{h}_j$ 加到目标 $i$ 的线性算子。
:::

::: {.col .fig}
@fig:ch10-attn-circ-qkov-factorization
:::
:::
:::

::: {.slide title="残差流是一条共享的通信总线"}
[残差流]{.kicker}

::: {.cols .vc}
::: {.col}
- 从词元嵌入 $\mathbf{h}_i^{(0)} = \mathbf{e}_{x_i}$ 出发，每个块 $\ell = 1, \ldots, N$ 把其注意力头的输出直接加进位置 $i$ 处那个持续累加的向量：
  $$\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^{\ell m}\,\mathbf{W}_{\mathrm{OV}}^{\ell m}\,\mathbf{h}_j^{(\ell-1)}$$
- **共享的读写通道：** 每个注意力头经由自己的 QK 回路与 OV 回路读取 $\mathbf{h}^{(\ell-1)}$ 的各个子空间，再把结果加回 $\mathbf{h}^{(\ell)}$，终止于权重绑定的输出 logit $\mathbf{z}_i = \mathbf{E}\,\mathbf{h}_i^{(N)}$。
:::

::: {.col .fig}
![每个注意力头经由其 QK 回路读取更早的残差流，并经由其 OV 回路以加法方式写入。](../img/mdl-attention-residual-stream.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="0 层与 1 层注意力能够表达什么"}
[按深度划分的表达能力]{.kicker}

::: {.cols .vc}
::: {.col}
- 对 $N = 1$ 展开残差流，可以看到 0 层的二元组项与 1 层的跳跃三元组项：
  $$\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i} + \sum_{m=1}^H \sum_{j \le i} \alpha_{ij}^m\,\mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^m\,\mathbf{e}_{x_j}$$
- **零个块（$N = 0$）：** 对称的表 $\mathbf{E}\mathbf{E}^\top$（不能表达非对称的环）。
- **一个块（$N = 1$）：** 跳跃三元组 $x_j \ldots x_i \to x_{\textrm{next}}$，但**不能**完成新颖的 $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}] \to [\mathrm{B}]$，因为 $[\mathrm{B}]$ 的键对其前驱 $[\mathrm{A}]$ 一无所知。
:::

::: {.col .fig}
@fig:ch10-attn-circ-depth-hierarchy
:::
:::
:::

::: {.slide title="两层经由 K 复合成归纳头"}
[两层归纳回路]{.kicker}

::: {.cols .vc}
::: {.col}
- 完成 $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ $\to$ $[\mathrm{B}]$ 需要**两层经由键通路进行复合（K 复合）**：
- **第1层（前一词元头）：** 利用旋转位置编码对偏移的偏好回看 $1$ 步（$j - 1$），并把 $\mathbf{W}_{\mathrm{OV}}^{1}\,\mathbf{e}_{[\mathrm{A}]}$ 写入 $[\mathrm{B}]$ 所在位置 $j$ 的残差流 $\mathbf{h}_j^{(1)}$。
- **第2层（归纳头）：** 它的 QK 回路把当前查询 $\mathbf{e}_{[\mathrm{A}]}$ 与写进 $\mathbf{h}_j^{(1)}$ 的那个键特征相匹配（$\mathbf{e}_{[\mathrm{A}]}^\top \mathbf{W}_{\mathrm{QK}}^{2}\mathbf{W}_{\mathrm{OV}}^{1}\mathbf{e}_{[\mathrm{A}]}$），它的 OV 回路把 $x_j = [\mathrm{B}]$ 复制进输出 logit。
:::

::: {.col .fig}
![两层归纳回路把第1层的前一词元头与第2层的匹配并复制头复合在一起。](../img/mdl-attention-induction-circuit.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="合成基准：重复的随机词元模式"}
[把上下文检索分离出来]{.kicker}

梯度下降找得到这一回路吗？每条序列把长度为 $L \in [L_{\min}, L_{\max}]$ 的随机模式平铺到 $64$ 个词元上：

@-what-attention-computes-repetition-as-a-task-1

- **不可预测的第一份副本（$t \le L$）：** 每个模式都是新抽取的，因此第一个周期停留在随机水平（交叉熵 $\log 64 \approx 4.16\text{ nats}$，准确率 $1/64 \approx 1.6\%$）。$t = L$ 处重新开始的那个词元也是如此：此时还没有任何重复。
- **可预测的更后面副本（$t > L$）：** 模式一旦重复，每个词元都可以靠查找更早的那次出现，从上下文中预测出来。
:::

::: {.slide title="陷阱：固定偏移的位置捷径"}
[固定周期为何会误导]{.kicker}

如果在模式周期*固定*为 $L = 32$ 的序列上训练一个**单块**模型（`num_blks=1, bias=True`），会发生什么？

@!what-attention-computes-the-positional-shortcut-1

@!what-attention-computes-the-positional-shortcut-2

::: {.d2l-note .warn}
**机制性陷阱：** 在 $L = 32$ 上，单块模型借助旋转位置编码下的常数偏置查询与键，纯粹注意固定偏移 $j - i = -31$，从而达到 $1.00$ 的准确率（大约 $0.1\text{ nats}$）。在周期 $L = 24$ 上测试时（目标位于偏移 $-23$），它的注意力头仍把超过 $0.9$ 的质量放在偏移 $-31$，准确率崩到 $0.02$，也就是随机水平。
:::
:::

::: {.slide title="可变周期迫使基于内容的归纳"}
[单块与两块的实验]{.kicker}

在每条序列上从 $L \in \{16, \ldots, 32\}$ 均匀抽取周期，就摧毁了任何固定偏移捷径。我们训练三次两块运行与一个单块对照（`bias=False`），各做 $5{,}000$ 步 Adam：

@!what-attention-computes-two-blocks-learn-to-look-things-up-1

- **两块能够完成检索：** 三个两块种子都在第 $1{,}000$ 步与第 $3{,}000$ 步之间降到 $1\text{ nat}$ 以下，达到大约 $0.2$–$0.4\text{ nats}$，更后面副本的准确率超过 $90\%$。
- **一块则会失败：** 单块对照停滞在 $3.5\text{ nats}$ 以上（大约 $10\%$ 的准确率）——它所能做的只是提升前缀里任何位置出现过的一元组词元集合。
:::

::: {.slide title="归纳头形成过程中的相变"}
[训练动态]{.kicker}

::: {.cols .vc}
::: {.col}
- **损失骤降：** 在远超过一千步的时间里，两块模型停在接近 $4\text{ nats}$ 的平台上，只略低于随机水平；一旦块1的 OV 输出与块2的 QK 回路对齐，更后面副本的损失就骤降超过 $3\text{ nats}$。
- **第一份副本的副作用：** 第一份副本的损失恰好在相变处略微*上升*到 $\log 64 \approx 4.16$ 之上：归纳一旦激活，在第一个周期内部碰巧重复的词元就会让模型去预测它先前的后继。
:::

::: {.col .fig}
@!what-attention-computes-two-blocks-learn-to-look-things-up-2
:::
:::
:::

::: {.slide title="证据层级 1：检查注意力热图"}
[激活模式]{.kicker}

::: {.cols .vc}
::: {.col}
- 在周期 $L = 24$ 的测试序列上评估 `model_two`，两个块呈现出两种截然不同的几何特征：
- **块1（上一行）：** 若干注意力头在 $j = i - 1$ 处形成一条次对角线条纹（**前一词元头**）。
- **块2（下一行）：** 一旦第二份副本在 $i \ge 24$ 处开始，全部四个注意力头都在 $j = i + 1 - L = i - 23$ 处形成一条平行的对角线条纹（**归纳头**）。
:::

::: {.col .fig}
@!what-attention-computes-the-heads-caught-in-the-act-1
:::
:::
:::

::: {.slide title="量化前一词元头与归纳头的得分" layout="tall-output"}
[汇总后的注意力指标]{.kicker}

`head_scores` 在 $256$ 条、$L \in \{16, \ldots, 32\}$ 的序列上，对每个注意力头在前一个词元（$j = i - 1$）上以及在可变归纳目标（$i \ge L$ 时 $j = i + 1 - L$）上的注意力权重取平均：

@!what-attention-computes-the-heads-caught-in-the-act-2

- **清晰的分工：** 在每一次运行中，块1有 $1$–$3$ 个前一词元头（得分大约从 $0.3$ 到 $0.99$），归纳得分至多 $0.02$，而块2的注意力头把至多 $\approx 0.6$ 的质量直接集中在移动目标 $i + 1 - L$ 上（均匀的随机水平约为 $\approx 0.025$）。
:::

::: {.slide title="证据层级 2：读取 OV 复制矩阵"}
[权重空间中的回路分析]{.kicker}

::: {.cols .vc}
::: {.col}
- 注意位置 $j$ 能预测词元 $x_j$，仅当块2的 OV 回路提升 $x_j$ 的 logit：
  $$C_{ab} \stackrel{\textrm{def}}{=} \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\,\bar{\mathbf{h}}_a$$
- **复制的标志：** 若 OV 回路复制的是词元身份，则行 $a$ 的最大元素在 $64$ 个词元的近乎 $100\%$ 上都落在对角线（$b = a$）上（随机初始化时则为 $1/64 \approx 0.02$）。
:::

::: {.col .fig}
@fig:ch10-attn-circ-copy-matrix-probe
:::
:::
:::

::: {.slide title="OV 复制矩阵的结果与两个关键细节" layout="tight"}
[权重检查结果]{.kicker}

::: {.cols .vc}
::: {.col}
- **细节 1（流与嵌入）：** 块2的 OV 矩阵在块1的流 $\bar{\mathbf{h}}_a$ 上几乎完美地复制（对角占比 $0.9$–$1.0$），但在原始嵌入 $\mathbf{e}_a$ 上则没那么可靠（从 $0.3$ 到接近 $1.0$ 都有）——块2也会读取被块1的 OV 回路变换过的特征（**V 复合**）。
- **细节 2（复制 $\neq$ 检索）：** 单块模型*同样*有一张近乎完美的对角 OV 复制矩阵（占比 $\approx 1.00$），但准确率只有 $10\%$，因为它的 QK 回路定位不了目标。

@!what-attention-computes-the-circuit-is-in-the-weights[out=1]
:::

::: {.col .fig .narrow}
@!what-attention-computes-the-circuit-is-in-the-weights[out=2]
:::
:::
:::

::: {.slide title="证据层级 3：因果注意力头消融"}
[组件干预]{.kicker}

注意力图或权重中的相关并不是因果。为检验哪些注意力头在因果上是必要的，`ablate` 把所选注意力头的输出投影切片 $\mathbf{W}_o^m$ 置零：

@what-attention-computes-head-ablation-1

- **精确的加法式移除：** 因为块 $\ell$ 把 $\sum_{m=1}^H \mathbf{W}_o^m \mathbf{u}_m$ 加到残差流上，把 $\mathbf{W}_o^m$ 置零就删去注意力头 $m$ 的贡献，同时让其余注意力头保持原样。
- **实验设计：** 在块1中，我们把移除前一词元头（得分 $> 0.2$）与移除所有*其他*块1注意力头作比较；在块2中，我们按累积方式移除得分最高的 $k \in \{1, 2, 3, 4\}$ 个归纳头。
:::

::: {.slide title="消融结果：必要性、冗余与意外" layout="tall-output"}
[解读干预]{.kicker}

@!what-attention-computes-head-ablation-2

- **1. 块1的前一词元头是必要的：** 移除它们会使准确率从高于 $0.9$ 降到低于 $0.2$。
- **2. 意外——块1那些“毫无作为”的头也是必要的：** 移除它们会使准确率降到 $0.15$ 以下：块2的 OV 复制回路依赖它们对流的变换（置零消融还会把流的范数移出分布）。
- **3. 块2的冗余：** 只移除最强的那一个归纳头，准确率仍留在 $0.7$–$0.9$；块2的全部四个注意力头分担归纳工作，必须一起移除才会降到随机水平。
:::

::: {.slide title="上下文学习：泛化到未见模式"}
[一次出现的模式补全]{.kicker}

::: {.cols .vc}
::: {.col}
- 长度为 $24$ 的模式有 $64^{24} \approx 2.2 \times 10^{43}$ 种可能，模型在训练期间从未见过任何一条测试模式，并且所有词元转移在先验上都同样可能。
- **第一份副本（$t < 24$）：** 准确率停在随机基线 $1/64 \approx 0.016$。
- **第二份副本（$t \ge 25$）：** 立刻跳到大约 $0.8$，并在几个位置之内超过 $0.90$，而这只来自*一次*上下文中的出现。（在恰好重新开始的 $t = 24$ 处，内容匹配还没有见到重复的词元。）
:::

::: {.col .fig}
@!what-attention-computes-completing-patterns-it-has-never-seen
:::
:::
:::

::: {.slide title="拆解剩余误差：重复词元"}
[超越单词元匹配]{.kicker}

重新开始之后，准确率为何会在距 $100\%$ 还差几个百分点的地方进入平台？当一个词元在长度为 $L$ 的模式内部以不同的后继出现 $K > 1$ 次时，只按当前词元匹配是有歧义的：

$$\mathbb{E}\!\left[\frac{1}{K}\right] = \frac{1 - (1 - p)^L}{L p} \approx 0.84 \quad\textrm{overall}\quad (\approx 0.47 \textrm{ on repeated tokens } K > 1), \qquad p = \frac{1}{64},\; L = 24$$

@!what-attention-computes-generalization-to-unseen-patterns-1

::: {.d2l-note}
在唯一的模式词元上（$K = 1$，占位置的 $70\%$），`model_two` 达到 **$0.97$–$1.00$ 准确率**；在重复词元上（$K > 1$，占位置的 $30\%$），它达到大约 **$0.7$–$0.9$**，靠结合多词元前缀上下文与旋转位置编码的距离偏好，超过了 $0.47$ 的均匀单词元匹配。
:::
:::

::: {.slide title="经由线性注意力的上下文梯度下降"}
[复制之外]{.kicker}

::: {.cols .vc}
::: {.col}
- 单个线性注意力头还可以在上下文回归任务 $\mathcal{D} = \{(\mathbf{x}_i, y_i)\}_{i=1}^n$ 上执行**一步梯度下降**（Oswald et al., 2023）：
  $$\mathbf{w}_1 = \eta \sum_{i=1}^n y_i\,\mathbf{x}_i \;\Longrightarrow\; \hat{y}_q = \sum_{i=1}^n (\mathbf{x}_q^\top \mathbf{x}_i)\,(\eta y_i)$$
- 把样本打包成 $\mathbf{z}_i = [\mathbf{x}_i; y_i]$、把查询打包成 $\mathbf{z}_q = [\mathbf{x}_q; 0]$，就可以在一次前向计算中得到 $\hat{y}_q$，而无须更新模型权重。
:::

::: {.col .fig}
@fig:ch10-attn-circ-icl-gd
:::
:::
:::

::: {.slide title="机制性证据的层级"}
[可解释性方法]{.kicker}

我们对归纳头的考察说明，为何要确定一个回路在计算什么，就需要一套多层次的证据层级：

| 诊断探测 | 证据层级 | 它确立了什么 | 它留下的问题 / 局限 |
| :--- | :--- | :--- | :--- |
| **1. 更后面副本的损失** | 行为 | 两块能解决可变周期的重复；一块不能 | 指不出任何内部组件或算法 |
| **2. 周期移动（$32$ $\to$ $24$）** | 输入干预 | 暴露单块模型固定偏移 $-31$ 的捷径 | 在探测的同时改变了输入分布 |
| **3. 注意力头得分** | 激活探测 | 块1注意 $i-1$；块2注意 $i+1-L$ | 显示注意力头*看向何处*，而不是它们的值*传递什么* |
| **4. OV 复制矩阵（$\mathbf{C}$）** | 权重 + 流 | 块2的 OV 回路提升被注意词元的 logit | 在失败的单块对照中同样是对角的（$\approx 1.00$） |
| **5. 置零 / 均值消融** | 因果干预 | 块1的两组以及块2的注意力头在因果上都是必需的 | 置零消融会挪动流的范数（用均值消融来核验） |
:::

::: {.slide title="概念检查：回路、复合与注意力下沉"}
[检查你的理解]{.kicker}

检验你对 QK/OV 回路与机制性干预的理解：

1. **Q 复合、K 复合与 V 复合：** 当块2的注意力头计算得分 $\mathbf{h}_i^{(1)\top}\mathbf{W}_{\mathrm{QK}}^{2}\mathbf{h}_j^{(1)}$ 时，为何归纳回路依赖的是 **K 复合**（$\mathbf{e}_{x_i}^\top \mathbf{W}_{\mathrm{QK}}^{2} \mathbf{W}_{\mathrm{OV}}^{1} \mathbf{e}_{x_{j-1}}$），而不是 Q 复合？
2. **注意力下沉：** 在预训练的大语言模型中，许多注意力头在几乎所有查询上都把 $> 80\%$ 的注意力权重放在最开头的词元（`<bos>`）上。在声称 `<bos>` 携带关键的语义信息之前，你应当测量哪两个量？
3. **零块的二元组环：** 为何一个嵌入与反嵌入 logit 相绑定、从而 $\mathbf{z}_i = \mathbf{E}\,\mathbf{e}_{x_i}$ 的零块模型，永远不能使 `t` $\to$ `h` $\to$ `e` $\to$ `␣` $\to$ `t` 成为每个词元的最优预测后继？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 因为目标位置 $i$ 处的查询就是当前词元 $x_i = [\mathrm{A}]$ 本身（$\mathbf{e}_{x_i}$），而源位置 $j$（$x_j = [\mathrm{B}]$）处的*键*必须包含块1的 OV 输出，该输出编码着它的前驱是 $x_{j-1} = [\mathrm{A}]$。
2. （1）OV 输出向量的范数 $\|\mathbf{W}_{\mathrm{OV}}\mathbf{h}_{\langle\mathrm{bos}\rangle}\|$（对一个吸收未被使用的 softmax 质量的**注意力下沉**而言，该范数接近于零），以及（2）在注意力头消融下损失的变化。
3. 要让 $b \neq a$ 压过 $a$ 的自身 logit $\mathbf{e}_a^\top\mathbf{e}_a$，柯西–施瓦茨（Cauchy–Schwarz）不等式要求 $\|\mathbf{e}_b\| > \|\mathbf{e}_a\|$，而这不可能在一个闭环 $\|\mathbf{e}_{\texttt{t}}\| < \|\mathbf{e}_{\texttt{h}}\| < \|\mathbf{e}_{\texttt{e}}\| < \|\mathbf{e}_{\texttt{␣}}\| < \|\mathbf{e}_{\texttt{t}}\|$ 上成立。
:::
:::

::: {.slide title="小结：注意力回路与归纳头"}
[要点]{.kicker}

| 概念 / 回路 | 数学表达式 | 秩 / 深度要求 | 在序列模型中的机制性作用 |
| :--- | :--- | :---: | :--- |
| **QK 回路** | $\mathbf{W}_{\mathrm{QK}} = \mathbf{W}_q^\top \mathbf{W}_k$（或 $\mathbf{W}_q^\top \mathbf{R}_{j-i}\mathbf{W}_k$） | 秩 $\le d_h$（$d \times d$） | 决定注意力头*在何处*注意（$\alpha_{ij}$） |
| **OV 回路** | $\mathbf{W}_{\mathrm{OV}} = \mathbf{W}_o \mathbf{W}_v$ | 秩 $\le d_h$（$d \times d$） | 决定向目标 $i$ 写入*什么*向量 $\mathbf{W}_{\mathrm{OV}}\mathbf{h}_j$ |
| **残差流** | $\mathbf{h}_i^{(\ell)} = \mathbf{h}_i^{(\ell-1)} + \sum_{m, j \le i} \alpha_{ij}^{\ell m}\mathbf{W}_{\mathrm{OV}}^{\ell m}\mathbf{h}_j^{(\ell-1)}$ | 共享的宽度为 $d$ 的向量总线 | 让更后面的层能够读取并复合更早注意力头的输出 |
| **跳跃三元组** | 由 $\alpha_{ij}^m$ 加权的 $\mathbf{E}\,\mathbf{W}_{\mathrm{OV}}^m\,\mathbf{e}_{x_j}$ | $N = 1$ 层注意力 | 实现 $x_j \ldots x_i \to x_{\textrm{next}}$ 与单词元复制 |
| **归纳回路** | K 复合 $\mathbf{e}_{x_i}^\top \mathbf{W}_{\mathrm{QK}}^{2m'} \mathbf{W}_{\mathrm{OV}}^{1m} \mathbf{e}_{x_{j-1}}$ | **$N \ge 2$ 层注意力** | 完成新颖的上下文模式 $[\mathrm{A}][\mathrm{B}] \ldots [\mathrm{A}]$ $\to$ $[\mathrm{B}]$ |
| **复制矩阵与消融** | $C_{ab} = \mathbf{e}_b^\top \mathbf{W}_{\mathrm{OV}}\bar{\mathbf{h}}_a$；置零/均值 $\mathbf{W}_o^m$ | 权重 + 干预 | 把真正的因果回路与注意力下沉、捷径区分开 |
:::
