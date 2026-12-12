# 内存与精度（Memory and Precision）
:label:`sec_memory_precision`

前面几节问的是一个训练（training）步跑得多快；一步若装不进 GPU 的显存（GPU memory），就根本跑不起来。我们这个 10 亿参数（parameter）的 GPT 用 Adam、在 fp32 下训练，每个参数存四个 fp32 值——权重（weight）、它的梯度（gradient），以及 Adam 的两个矩估计（moment estimate）——还没读入一个词元（token），就已经占掉 24 GiB 的 RTX 4090 上的 $16N \approx 15.1$ GiB。剩下约 9 GiB 必须容纳前向传播（forward pass）为反向传播（backpropagation）保存的*激活（activation）*，每个词元要占数兆字节。于是卡上只放得下两三条长度为 1,024 的序列（sequence），而大语言模型是在五十万到数百万词元的全局批量（global batch）上训练的 :cite:`brown2020language`。

一个训练步的内存，由与 $N$ 成正比的固定参数项，和与词元数 $n$ 成正比的激活项组成。本节对我们的 GPT 把两项都数清楚，用测得的峰值内存（peak memory）核对这个计数，并研究三项作用在激活项或微批量（micro-batch）大小上的技术：*混合精度（mixed precision）*（以 16 位计算）、*激活检查点（activation checkpointing）*（反向传播时重计算激活，而不是存下来），以及*梯度累积（gradient accumulation）*（把一个大的全局批量拆成顺序执行的若干微批量）。这三项都不缩小那 $16N$ 字节的参数状态；把这份状态分到多块 GPU 上，是 :numref:`sec_sharding` 的主题。

```{.python .input #memory-precision-memory-and-precision}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #memory-precision-memory-and-precision}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #memory-precision-memory-and-precision-1}
%%tab jax
import re
```

```{.python .input #memory-precision-memory-and-precision-1}
%%tab pytorch
import os
import re
from torch.utils.checkpoint import checkpoint
# Detach PyTorch's profiler from the GPU when a profile ends; without this,
# every kernel launch after the first profile stays about 30% slower
os.environ['TEARDOWN_CUPTI'] = '1'
```


## 一个训练步的内存（Memory of a Training Step）
:label:`subsec_mp-anatomy`

### 每个参数的内存（Memory per Parameter）

参数内存取决于优化器（optimizer）：普通的 fp32 随机梯度下降（stochastic gradient descent, SGD）存一份权重和一份梯度（每个参数 8 字节），带动量（momentum）的 SGD 再加一份速度（velocity）（12 字节），Adam 则存两份矩估计（**每个参数 16 字节**，:numref:`subsec_memory_during_training`）。混合精度训练把这四份都留在 fp32，并在这一步期间持有一份 16 位权重副本（**每个参数 18 字节**）。

参照模型是 `d2l.GPT`（:numref:`sec_gpt`），宽度 $d = 2048$，16 个头（head），$L = 18$ 个前置归一化（pre-norm）的 SwiGLU 块，词表（vocabulary）$V = 50{,}257$，以及可学习的位置嵌入（positional embedding）。每一块大约有 $12d^2 \approx 50$M 个参数（18 块合计约 0.9B，再加上权重绑定（weight tying）的词元嵌入（embedding）约 0.1B）。在只含形状的 meta 设备（device）上查看模型，可以确认 $N$，而不必分配 4 GB 的权重（:numref:`subsec_count_without_alloc`）：

```{.python .input #memory-precision-memory-per-parameter}
%%tab pytorch
config = dict(vocab_size=50257, num_hiddens=2048, num_heads=16,
              num_blks=18, pos='learned')
with torch.device('meta'):  # Shapes and dtypes only, no data
    model = d2l.GPT(**config)
N = d2l.num_params(model)
print(f'{N / 1e9:.2f} billion parameters, 16N = {16 * N / 2**30:.1f} GiB')
```

```{.python .input #memory-precision-memory-per-parameter}
%%tab jax
config = dict(vocab_size=50257, num_hiddens=2048, num_heads=16,
              num_blks=18, pos='learned')
key = d2l.get_key()
model = nnx.eval_shape(lambda: d2l.GPT(**config, rngs=nnx.Rngs(key)))
N = d2l.num_params(model)
print(f'{N / 1e9:.2f} billion parameters, 16N = {16 * N / 2**30:.1f} GiB')
```


### 每个词元的内存（Memory per Token）

前向传播时，各层（layer）保存反向传播需要的中间激活；反向传播时，这些激活随着参数梯度的产生而逐层释放（:numref:`fig_memory_anatomy`）。因此内存的峰值出现在反向传播开始的时候。

![Adam 下一个训练步的内存，单位是 $4N$ 字节。权重（$4N$）和 Adam 的矩估计（$8N$）在整步中都留着。激活在前向传播中累积，在反向传播中释放，同时梯度（$4N$）出现。内存在反向传播开始时达到峰值。](../img/mdl-perf-memory-anatomy.svg)
:label:`fig_memory_anatomy`

有三条规则决定一个 Transformer 块为反向传播保存什么：

1. 线性层 $\mathbf{y} = \mathbf{W}\mathbf{x}$ 保存它的输入 $\mathbf{x}$（因为 $\nabla_{\mathbf{W}} = (\nabla_{\mathbf{y}})\mathbf{x}^\top$）。
2. 逐元素非线性 $f$ 保存它的输入或输出。
3. 逐元素积 $\mathbf{p} \odot \mathbf{q}$ 把两个因子都保存下来。

按宽度 $d = 2048$ 的单位，逐词元计数：

* **注意力（attention）子层：** 注意力之前的 RMSNorm 保存它的输入（$d$）；QKV 投影保存归一化（normalization）后的输出（$d$）；融合的因果注意力保存 $\mathbf{Q}, \mathbf{K}, \mathbf{V}$（$3d$）和它的输出（$d$，外加每个头、每个词元一个标量对数归一化因子，而不是 $T \times T$ 的分数矩阵）；输出投影保存注意力的输出（若是别名则为 $0$，合并头时若做了拷贝则为 $d$）。合计：$6d\text{--}7d$。
* **SwiGLU 前馈网络（feed-forward network, FFN）子层：** 前馈之前的 RMSNorm 保存它的输入（$d$）；门控投影与上投影共用归一化后的输出（$d$）；$\textrm{SiLU}(\mathbf{g})
  \odot \mathbf{u}$ 与下投影保存门控 $\mathbf{g}$、激活后的门控 $\textrm{SiLU}(\mathbf{g})$、上投影 $\mathbf{u}$，以及它们的积——四个宽度为 $\tfrac{8}{3}d \approx 10.7d$ 的向量。合计：约 $12.7d$。

合计起来，一个融合块每个词元保存 $18.7d\text{--}19.7d \approx \mathbf{20d}$ 个值（$d = 2048$ 的 fp32 下为 **160 KiB**；对照 :citet:`Korthikanti.Casper.Lym.ea.2022` 里无门控 GPT-3 块的 $16d$ 计数）。因为融合注意力在反向传播时于片上重计算它的 $T \times T$ 权重，这个计数里没有任何一项随序列长度 $T$ 增长。最后，交叉熵（cross-entropy）损失（loss）每个词元保存 $V = 50{,}257$ 个 fp32 对数概率（log-probability）（**196 KiB**）——比整整一个 Transformer 块还多。

为了用实验核对这份计数，我们先定义 `saved_bytes`，把 `gpt_loss` 的反向传播所保留的张量（tensor）字节加总：

```{.python .input #memory-precision-memory-per-token-1}
%%tab pytorch
def saved_bytes(f, *args):
    """Bytes of the tensors that autograd keeps for the backward pass of f."""
    storages = {}
    def pack(t):  # Called on every tensor saved for the backward pass
        storages[t.untyped_storage().data_ptr()] = (
            t.untyped_storage().nbytes())
        # A detached alias shares the storage. Returning t itself would form
        # a reference cycle between a saved output and the graph that made
        # it, and the graph, with all its tensors, would never be freed
        return t.detach()
    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        f(*args)
    return sum(storages.values())

def gpt_loss(model, X, bf16=False):
    """Cross-entropy of a GPT's predictions, with the inputs as targets."""
    with torch.autocast(X.device.type, torch.bfloat16, enabled=bf16):
        return F.cross_entropy(model(X).flatten(0, 1), X.flatten())
```

```{.python .input #memory-precision-memory-per-token-1}
%%tab jax
def saved_bytes(f, *args):
    """Bytes of the arrays that the backward pass of f keeps."""
    _, f_vjp = jax.vjp(f, *args)  # The leaves of f_vjp are the saved arrays
    return sum(x.nbytes for x in jax.tree_util.tree_leaves(f_vjp))

def gpt_loss(model, X):
    """Cross-entropy of a GPT's predictions, with the inputs as targets."""
    logits = model(X).astype(jnp.float32)
    return optax.softmax_cross_entropy_with_integer_labels(logits, X).mean()
```


在批量（batch）大小 $b \in \{1, 2\}$ 上，对 1 块和 2 块的 GPT 求 `saved_bytes`，`bytes_per_token` 就把单个 Transformer 块（`block`）每个词元的边际激活内存，从嵌入、输出头和损失（`head`）里分离出来：

```{.python .input #memory-precision-memory-per-token-2}
%%tab pytorch
def bytes_per_token(config, bf16=False, num_steps=1024):
    """Bytes stored per token by one block, and by the rest of a GPT."""
    gpu, per_token = d2l.try_gpu(), []
    for L in (1, 2):  # GPTs with one and with two blocks
        model = d2l.GPT(**{**config, 'num_blks': L}).to(gpu)
        X1, X2 = (torch.randint(0, config['vocab_size'], (b, num_steps),
                                device=gpu) for b in (1, 2))
        per_token.append((saved_bytes(gpt_loss, model, X2, bf16)
                          - saved_bytes(gpt_loss, model, X1, bf16))
                         / num_steps)
    return per_token[1] - per_token[0], 2 * per_token[0] - per_token[1]

block, head = bytes_per_token(config)
print(f'one block: {block / 2**10:.0f} KiB per token '
      f'({block / (4 * config["num_hiddens"]):.1f} fp32 values of width d)')
print(f'embedding, output layer, and loss: {head / 2**10:.0f} KiB per token')
```

```{.python .input #memory-precision-memory-per-token-2}
%%tab jax
def to_bf16(model):  #@save
    """Make the linear layers of `model` compute in bf16; parameters stay
    fp32."""
    for _, layer in nnx.iter_graph(model):
        if isinstance(layer, nnx.Linear):
            layer.dtype = jnp.bfloat16
    return model

def bytes_per_token(config, bf16=False, num_steps=1024):
    """Bytes stored per token by one block, and by the rest of a GPT."""
    per_token = []
    for L in (1, 2):  # GPTs with one and with two blocks
        model = d2l.GPT(**{**config, 'num_blks': L},
                        rngs=nnx.Rngs(d2l.get_key()))
        model = to_bf16(model) if bf16 else model
        # The structure, the weights, and the other state of the model;
        # nnx.merge puts them back together, so the loss is a function of
        # the weights
        graphdef, params, rest = nnx.split(model, nnx.Param, ...)
        loss = lambda params, X: gpt_loss(nnx.merge(graphdef, params, rest), X)
        X1, X2 = (jax.random.randint(d2l.get_key(), (b, num_steps), 0,
                                     config['vocab_size']) for b in (1, 2))
        per_token.append((saved_bytes(loss, params, X2)
                          - saved_bytes(loss, params, X1)) / num_steps)
    return per_token[1] - per_token[0], 2 * per_token[0] - per_token[1]

block, head = bytes_per_token(config)
print(f'one block: {block / 2**10:.0f} KiB per token '
      f'({block / (4 * config["num_hiddens"]):.1f} fp32 values of width d)')
print(f'embedding, output layer, and loss: {head / 2**10:.0f} KiB per token')
```


:begin_tab:`pytorch`
因为 `scaled_dot_product_attention`、RMSNorm 和 SiLU 都作为单个融合计算核（kernel）运行，PyTorch 存下的正好是理论上的最小值：每块 $18.7d$ 个值（149 KiB），嵌入、输出投影和损失共 212 KiB。
:end_tab:

:begin_tab:`jax`
在 XLA 编译之前，`jax.vjp` 每块记录 $29.0d$ 个值（232 KiB），因为 `nnx.RMSNorm` 和 `jax.nn.silu` 写成了复合的逐元素表达式，其中间数组仍留在原始的向量–雅可比积（vector–Jacobian product, VJP）残差里。编译后的程序是否把它们全部留下，要看 XLA 的内存计划，我们下面就来读它。
:end_tab:

### 内存预算（The Memory Budget）

把参数状态（梯度跨微批量保留时为 $16N$ 字节）与每块每个词元 $a$ 字节、以及嵌入、输出头和损失每个词元 $a_\textrm{out}$ 字节合在一起，就得到 $n$ 个词元的步内存预算：

$$
M(n) \approx 16N + n \, (L a + a_\textrm{out}) \;\leq\; M_\textrm{GPU}.
$$
:eqlabel:`eq_mp-budget`

对我们这块 24 GiB 卡上的 18 块 GPT（$16N = 15.1$ GiB，给激活留下 8.9 GiB），原始计数的预言是：

:begin_tab:`pytorch`
$La + a_\textrm{out} \approx 2.8$ MiB/词元（约 3,200 个词元，或 3 条长度为 1,024 的序列）。
:end_tab:

:begin_tab:`jax`
$La + a_\textrm{out} \approx 4.3$ MiB/词元（约 2,100 个词元，或 2 条长度为 1,024 的序列）。
:end_tab:

### 测得的峰值内存（Measured Peak Memory）
:label:`subsec_mp-measuring`

为了看反向传播在已保存的激活之上还临时分配了什么，我们在 GPT 的 2 块版本上，对 1,024 到 8,192 个词元测量权重之上的峰值内存。

```{.python .input #memory-precision-measuring-memory-1}
%%tab pytorch
gpu, V = d2l.try_gpu(), config['vocab_size']
model = d2l.GPT(**{**config, 'num_blks': 2}).to(gpu)
gpt_loss(model, torch.randint(0, V, (1, 1024), device=gpu)).backward()
peaks = {}  # The step above was a warm-up
for n in (1024, 2048, 4096, 8192):  # Tokens per step, in sequences of 1,024
    X = torch.randint(0, V, (n // 1024, 1024), device=gpu)
    model.zero_grad(set_to_none=True)
    peaks[n] = d2l.peak_memory(lambda: gpt_loss(model, X).backward())
    print(f'{n:5d} tokens: peak {peaks[n] / 2**30:.2f} GiB above the weights')
for n in (2048, 4096):  # Growth per token from n to 2n tokens
    slope = (peaks[2 * n] - peaks[n]) / n
    print(f'{n:5d} to {2 * n:5d} tokens: measured {slope / 2**10:.0f} KiB '
          f'per token; counted {(2 * block + head) / 2**10:.0f} KiB')
```

```{.python .input #memory-precision-measuring-memory-3}
%%tab jax
key = d2l.get_key()
model = nnx.eval_shape(
    lambda: d2l.GPT(**{**config, 'num_blks': 2}, rngs=nnx.Rngs(key)))
graphdef, params, rest = nnx.split(model, nnx.Param, ...)
grad_fn = jax.jit(jax.grad(
    lambda params, rest, X: gpt_loss(nnx.merge(graphdef, params, rest), X)))
peaks = {}
for n in (1024, 2048, 4096, 8192):  # Tokens per step, in sequences of 1,024
    X = jax.ShapeDtypeStruct((n // 1024, 1024), jnp.int32)
    plan = grad_fn.lower(params, rest, X).compile().memory_analysis()
    peaks[n] = plan.output_size_in_bytes + plan.temp_size_in_bytes
    print(f'{n:5d} tokens: peak {peaks[n] / 2**30:.2f} GiB above the weights')
for n in (2048, 4096):  # Growth per token from n to 2n tokens
    slope = (peaks[2 * n] - peaks[n]) / n
    print(f'{n:5d} to {2 * n:5d} tokens: planned {slope / 2**10:.0f} KiB '
          f'per token; counted {(2 * block + head) / 2**10:.0f} KiB')
```


规模小时，固定开销（overhead）仍然看得见。一旦它们可以忽略，峰值就与词元数成比例增长，而每个词元的增长量就是拿来和我们的计数比较的那个数。

:begin_tab:`pytorch`
测得的峰值大约每个词元增长 905 KiB，比我们数出的 511 KiB 多 393 KiB。多出来的部分出现在反向传播开始时，此时前向的激活全都还活着：交叉熵的反向传播会物化关于对数概率的梯度，以及关于对数几率（logit）的梯度——每个词元两个 $V = 50{,}257$ 的 fp32 临时量（比已保存张量的计数高出 $8V \approx 393$ KiB/词元）。
:end_tab:

:begin_tab:`jax`
从 4,096 到 8,192 个词元，XLA 计划中的峰值大约每个词元增长 690 KiB，与原始 VJP 计数的 692 KiB 相同。因此编译后的程序每个词元需要的内存和 `jax.vjp` 所记录的一样多，损失处没有测得出的超出，这份计数就可以当作预算。
:end_tab:

:begin_tab:`pytorch`
我们可以用 PyTorch 的分配器（allocator）历史 API，把 4,096 个词元上一个 Adam 步的全部分配时间线画出来：
:end_tab:

```{.python .input #memory-precision-measured-peak-memory-1}
%%tab pytorch
X = torch.randint(0, V, (4, 1024), device=gpu)
opt = torch.optim.Adam(model.parameters())
gpt_loss(model, X).backward()  # A first step creates the moment estimates
opt.step()
opt.zero_grad(set_to_none=True)

# _snapshot, _record_memory_history and the keys of their records are a
# private API of PyTorch 2.11 and may change between versions
events = lambda: torch.cuda.memory._snapshot()['device_traces'][0]
start = torch.cuda.memory_allocated()
torch.cuda.memory._record_memory_history()  # Record from here on
loss = gpt_loss(model, X)
forward_end = len(events())
loss.backward()
backward_end = len(events())
opt.step()
opt.zero_grad(set_to_none=True)
trace = events()
torch.cuda.memory._record_memory_history(enabled=None)
```


:begin_tab:`pytorch`
把 `trace` 上带符号的字节变化（`alloc` 减去 `free_completed`）累加起来，再按 `forward_end` 和 `backward_end` 切开，就画出这一步三个阶段的存活内存轨迹（trace）：
:end_tab:

```{.python .input #memory-precision-measuring-memory-2}
%%tab pytorch
sign = {'alloc': 1, 'free_completed': -1}  # Other actions change nothing
sizes = torch.tensor([sign.get(e['action'], 0) * e['size'] for e in trace])
series = ((start + sizes.cumsum(0)) / 2**30).tolist()
bounds = [0, forward_end, backward_end, len(trace)]
phases = list(zip(bounds[:-1], bounds[1:]))
d2l.plot([list(range(a, b)) for a, b in phases],
         [series[a:b] for a, b in phases], 'allocation event',
         'allocated (GiB)', legend=['forward', 'backward', 'optimizer step'])
```


:begin_tab:`pytorch`
轨迹从 $12N$ 开始（权重和两份 Adam 矩），前向传播中跨块线性爬升，在对数几率和反向传播开始处冲高，然后随着激活被释放、梯度被分配而逐级下降。
:end_tab:

## 混合精度（Mixed Precision）
:label:`subsec_mp-mixed`

混合精度训练（:numref:`sec_numerics`）把主权重（master weight）、梯度、优化器的矩、归一化、残差流（residual stream）和损失留在 fp32，而矩阵乘法与中间激活则用 16 位浮点来跑（bf16 与 fp32 共用 8 位指数范围，不需要损失缩放（loss scaling）；或者用带损失缩放的 fp16，:numref:`subsec_loss_scaling`）。

因为一个块的两处归一化所读的残差流输入留在 fp32（4 字节），而每块约 $20d$ 个保存值里其余 18 个降到 bf16（2 字节），一块保存的激活大约缩到其 fp32 大小的 $(2 \cdot 4 + 18 \cdot 2) / (20 \cdot 4) = 0.55$：

```{.python .input #memory-precision-mixed-precision-1}
%%tab pytorch
block16, head16 = bytes_per_token(config, bf16=True)
print(f'one block: {block16 / 2**10:.0f} KiB per token in bf16, '
      f'{block16 / block:.2f} of fp32')
print(f'embedding, output layer, and loss: {head16 / 2**10:.0f} KiB per token')
```

```{.python .input #memory-precision-mixed-precision-1}
%%tab jax
block16, head16 = bytes_per_token(config, bf16=True)
print(f'one block: {block16 / 2**10:.0f} KiB per token in bf16, '
      f'{block16 / block:.2f} of fp32')
print(f'embedding, output layer, and loss: {head16 / 2**10:.0f} KiB per token')
```


一块降到其 fp32 激活字节的 $0.58\text{--}0.60$。然而，这一步期间持有权重的 bf16 副本，把固定的参数内存从 $16N = 15.1$ GiB 提高到 $18N = 17.0$ GiB，给激活只留下 7.0 GiB。激活上省下的和多出来的权重副本大体抵消，24 GiB 卡上的最大词元容量只扩大 15–27%。

bf16 混合精度的主要好处是速度而不是容量：在 RTX 4090 上，bf16 张量核心（tensor core）跑在 165 TFLOP/s，是 tf32 和 fp32 的 82.6 TFLOP/s 的两倍。为了把张量核心的效果（tf32 相对标量 fp32）和 16 位操作数的效果（bf16 相对 tf32）分开，我们给一个计算受限（compute-bound）的三层多层感知机做基准：宽度 8,192，批量 2,048 个样本（每步 $1.1 \times 10^{12}$ 次浮点运算（floating-point operation, FLOP）：82.6 TFLOP/s 下屋顶线（roofline）下限 13.3 ms，165 TFLOP/s 下 6.7 ms，外加带宽受限（bandwidth-bound）的 SGD 更新约 1.3 ms）。

```{.python .input #memory-precision-mixed-precision-2}
%%tab pytorch
sizes = [(64 * 64, 8192), (8192, 8192), (8192, 10)]  # (inputs, outputs)
mlp = nn.Sequential(nn.Linear(*sizes[0], bias=False), nn.ReLU(),
                    nn.Linear(*sizes[1], bias=False), nn.ReLU(),
                    nn.Linear(*sizes[2], bias=False)).to(gpu)
for layer in mlp[::2]:  # Weights drawn from N(0, 0.02^2)
    nn.init.normal_(layer.weight, std=0.02)
X_mlp = torch.randn(2048, 64 * 64, device=gpu)
y_mlp = torch.randint(0, 10, (2048,), device=gpu)
opt = torch.optim.SGD(mlp.parameters(), lr=0.01)

def step(bf16):
    with torch.autocast(X_mlp.device.type, torch.bfloat16, enabled=bf16):
        l = F.cross_entropy(mlp(X_mlp), y_mlp)
    l.backward()
    opt.step()
    opt.zero_grad(set_to_none=True)
```

```{.python .input #memory-precision-mixed-precision-2}
%%tab jax
def net_fn(params, X, dtype):
    h = X.astype(dtype)
    for W in params[:-1]:
        h = jax.nn.relu(h @ W.astype(dtype))
    return h @ params[-1].astype(dtype)

sizes = [(64 * 64, 8192), (8192, 8192), (8192, 10)]  # (inputs, outputs)
mlp_params = [jax.random.normal(k, s) * 0.02
              for k, s in zip(jax.random.split(d2l.get_key(), 3), sizes)]
X_mlp = jax.random.normal(d2l.get_key(), (2048, 64 * 64))
y_mlp = jax.random.randint(d2l.get_key(), (2048,), 0, 10)

def loss_fn(params, X, y, dtype):
    logits = net_fn(params, X, dtype).astype(jnp.float32)
    return optax.softmax_cross_entropy_with_integer_labels(logits, y).mean()

def sgd_step(params, X, y, dtype):
    grads = jax.grad(loss_fn)(params, X, y, dtype)
    return [p - 0.01 * g for p, g in zip(params, grads)]

step = jax.jit(sgd_step, static_argnums=3)
args = mlp_params, X_mlp, y_mlp
```


接下来我们精确计数这个多层感知机前向与反向矩阵乘积的乘加运算（`macs`）和总浮点运算（`flops`），并定义 `report`，按毫秒和 TFLOP/s 给每种精度格式做基准：

```{.python .input #memory-precision-mixed-precision-3}
%%tab pytorch, jax
# Two FLOPs per multiply-add, in the forward pass, the weight gradients, and
# the input gradients of every layer but the first
macs = sum(i * o for i, o in sizes)  # Per example and pass
flops = 2 * len(X_mlp) * (3 * macs - sizes[0][0] * sizes[0][1])
print(f'{flops:.2e} FLOPs per step')

def report(desc, f):
    """Print the time per call of f and the arithmetic rate it achieves."""
    t = d2l.Benchmark(f).time
    print(f'{desc}: {1000 * t:5.2f} ms, {flops / t / 1e12:3.0f} TFLOP/s')
```


现在我们对严格的标量 `'fp32'`、张量核心的 `'tf32'` 和混合精度的 `'bf16'` 运行 `report`：

```{.python .input #memory-precision-mixed-precision}
%%tab pytorch
torch.set_float32_matmul_precision('highest')  # True fp32
report('fp32', lambda: step(False))
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32
report('tf32', lambda: step(False))
report('bf16', lambda: step(True))
```

```{.python .input #memory-precision-mixed-precision}
%%tab jax
with jax.default_matmul_precision('highest'):  # True fp32
    report('fp32', lambda: step(*args, jnp.float32))
report('tf32', lambda: step(*args, jnp.float32))
report('bf16', lambda: step(*args, jnp.bfloat16))
```


标量单元上真正的 fp32 达到其 82.6 TFLOP/s 峰值的约 60%，因为每一次乘加和每一次地址计算都在争指令发射槽；张量核心上的 tf32 达到同一峰值的约 90%，在不改变所存类型的情况下把步时间砍掉三分之一。从 tf32 换到 bf16，这一步再加速 $1.5\text{--}1.75\times$（接近 $6.7 + 1.3 = 8.0$ ms 的下限再加更新，因为 fp32 的 SGD 更新和权重类型转换并不会缩小）。

## 激活检查点（Activation Checkpointing）
:label:`subsec_mp-checkpointing`

要想成倍增加一张卡上放得下的词元数，一步必须少存激活。*激活检查点*（:numref:`subsec_activation_checkpointing`，:cite:`Chen.Xu.Zhang.ea.2016`）在前向传播中只保存每个 Transformer 块的输入（$d$ 个 fp32 值，即每个词元 $4d$ 字节），反向传播时再一次一块地重计算该块内部的激活。这是用多一次前向传播（大约多 33% 的计算，或者说每个词元 $8N$ 次浮点运算而不是 $6N$）来换取：把 $L$ 块上每个词元的峰值内存从 $L a + a_\textrm{out} + \Delta$ 降到至多

$$
L \cdot 4d + a + a_\textrm{out} + \Delta,
$$

其中 $a$ 是当前正在重计算的那一块，$\Delta$ 是测得峰值超出计数的部分（:numref:`subsec_mp-measuring`）。

```{.python .input #memory-precision-activation-checkpointing-1}
%%tab pytorch, jax
M_gpu, d, L = 24 * 2**30, config['num_hiddens'], config['num_blks']
slope = (peaks[8192] - peaks[4096]) / 4096  # Growth per token, measured
excess = slope - (2 * block + head)  # Measured peak above the count
budgets = {  # Configuration: (fixed bytes, bytes per token at the peak)
    'fp32, count': (16 * N, L * block + head),
    'fp32, measured': (16 * N, L * block + head + excess),
    'bf16, measured': (18 * N, L * block16 + head16 + excess),
    'fp32, checkpointing': (16 * N, L * 4 * d + block + head + excess),
    'bf16, checkpointing': (18 * N, L * 4 * d + block16 + head16 + excess)}
for name, (fixed, per_token) in budgets.items():  # M(n) <= M_gpu
    print(f'{name:19s}: {per_token / 2**20:.2f} MiB per token, room for '
          f'{(M_gpu - fixed) / per_token:6,.0f} tokens')
```


在按块做检查点时，18 块合在一起每个词元只存 $18 \times 8 = 144$ KiB（比单独的输出层和损失还少），词元预算提高到三倍以上（到 10,000–15,000 个词元）。注意，在检查点之下，bf16 实际放下的词元*比 fp32 还少*：bf16 权重副本多出来的 $2N$ 字节，再加上（在 PyTorch 里）更大的 bf16 输出层和损失，超过了那一块被重计算的激活所能省下的。到这一步，输出对数几率和交叉熵损失主导了每个词元的内存；把输出投影和损失按词元分块（chunk）、放进它自己的检查点里计算，只需多花 $2dV / (6N) \approx 3\%$ 的浮点运算就能去掉这个瓶颈（练习 :exref:`ex_mp-chunked-loss`）。

我们在一个 4 块的栈上、用两条 1,024 词元的序列来测量按块检查点（四个块输入加上最终输出，应当每个词元存 $5 \times 4d = 40$ KiB）：

```{.python .input #memory-precision-activation-checkpointing}
%%tab pytorch
blocks = d2l.GPT(**{**config, 'num_blks': 4}).to(gpu).blks
def stack(H, remat):
    for blk in blocks:
        H = checkpoint(blk, H, use_reentrant=False) if remat else blk(H)
    return H.square().mean()

d = config['num_hiddens']
H1, H2 = (torch.randn(b, 1024, d, device=gpu, requires_grad=True)
          for b in (1, 2))
for remat in (False, True):
    stored = (saved_bytes(stack, H2, remat)
              - saved_bytes(stack, H1, remat)) / 1024
    stack(H2, remat).backward()  # Warm-up; allocates the gradients
    peak = d2l.peak_memory(lambda: stack(H2, remat).backward())
    t = d2l.Benchmark(lambda: stack(H2, remat).backward()).time
    print(f'checkpointing={remat!s:5}: stores {stored / 2**10:4.0f} KiB per '
          f'token, peak {peak / 2**30:.2f} GiB, {1000 * t:.0f} ms per step')
```

```{.python .input #memory-precision-activation-checkpointing}
%%tab jax
blocks = [nnx.split(blk, nnx.Param, ...) for blk in d2l.GPT(
    **{**config, 'num_blks': 4}, rngs=nnx.Rngs(d2l.get_key())).blks]
blk_params = [p for _, p, _ in blocks]
def stack(params, H, remat):
    def block(graphdef, p, rest, H):  # A block as a function of its weights
        return nnx.merge(graphdef, p, rest)(H)
    if remat:
        # On a CPU, XLA's default scheduler runs the recomputations early,
        # so that they coexist and the saving vanishes; setting XLA_FLAGS to
        # --xla_cpu_enable_concurrency_optimized_scheduler=false before JAX
        # starts restores it there
        block = jax.checkpoint(block, static_argnums=0)
    for (graphdef, _, rest), p in zip(blocks, params):
        H = block(graphdef, p, rest, H)
    return (H ** 2).mean()

d = config['num_hiddens']
H1, H2 = (jax.random.normal(d2l.get_key(), (b, 1024, d)) for b in (1, 2))
for remat in (False, True):
    f = lambda params, H: stack(params, H, remat)
    stored = (saved_bytes(f, blk_params, H2)
              - saved_bytes(f, blk_params, H1)) / 1024
    stack_grad = jax.jit(jax.grad(f))
    peak = d2l.peak_memory(stack_grad, blk_params, H2)
    t = d2l.Benchmark(lambda: stack_grad(blk_params, H2)).time
    print(f'checkpointing={remat!s:5}: stores {stored / 2**10:4.0f} KiB per '
          f'token, peak {peak / 2**30:.2f} GiB, {1000 * t:.0f} ms per step')
```


检查点把保存的张量减到预言的正好 40 KiB/词元，大幅削减峰值激活内存，并把步时间拉长约 25%（落在多一次前向传播的 33% 界限之内）。与其重计算一整块，*选择性重计算（selective recomputation）* :cite:`Korthikanti.Casper.Lym.ea.2022` 保存昂贵的矩阵乘法输出，只重计算便宜的逐元素激活，例如 SwiGLU 的门控积（练习 :exref:`ex_mp-selective`）。

## 梯度累积（Gradient Accumulation）
:label:`subsec_mp-accumulation`

要在不多存激活的前提下，达到数十万词元的全局批量 $B_\textrm{global} = m \, B_\textrm{micro}$，*梯度累积*把全局批量拆成 $m$ 个顺序的微批量，累加它们的梯度（把每个微批量的平均损失除以 $m$），并在最后只跑一次优化器。

梯度累积做的算术和一个大的单批量相同，但第一个之后的每个微批量都要读入正在累加的梯度累加器和新的梯度，再写下它们的和（$12N$ 字节的访存量（memory traffic）），而微批量本身做 $6Nn$ 次浮点运算，作用在 $n$ 个词元上。相对峰值计算时间，这份累加器访存的代价是

$$
\frac{12N / \beta}{6Nn / P} = \frac{2 I^*}{n},
$$

其中 $I^* = P/\beta$ 是脊点（ridge point）（:numref:`sec_perf_model`）。对 tf32（$I^* = 82$）和 $n = 1{,}024$ 个词元的微批量，这笔开销在 $m - 1$ 个正在累加的微批量里每一个上都约为 16%；到 $n = 4{,}096$ 个词元时，它降到 4%。

我们在 2 块的 GPT 上、对 4,096 个词元，核对数等价以及内存与时间的开销：作为 1 个批量，对比 $m = 4$ 个各 1,024 词元的微批量：

```{.python .input #memory-precision-accumulated-step}
%%tab pytorch
X = torch.randint(0, V, (4, 1024), device=gpu)  # 4,096 tokens per step

def accumulate(model, X, m):
    """Gradient of the loss on X in .grad, accumulated over m micro-batches."""
    model.zero_grad(set_to_none=True)
    for Xb in X.chunk(m):
        (gpt_loss(model, Xb) / m).backward()  # / m: the loss averages

accumulate(model, X, 1)
full = [p.grad.clone() for p in model.parameters()]  # One-batch gradient
for m in (1, 4):
    model.zero_grad(set_to_none=True)
    peak = d2l.peak_memory(accumulate, model, X, m)
    assert max((p.grad - g).norm() / g.norm()
               for p, g in zip(model.parameters(), full)) < 1e-2
    f = lambda: accumulate(model, X, m)
    times = 1000 * np.array([d2l.Benchmark(f).time for _ in range(5)])  # ms
    kernels = d2l.kernel_times(f)        # Device ms per step, per kernel
    busy = sum(kernels.values())
    products = sum(ms for name, ms in kernels.items()
                   if re.search(d2l.PRODUCT_KERNELS, name, re.I))
    print(f'{m} x {4096 // m:4d} tokens: peak {peak / 2**30:.2f} GiB above '
          f'the weights, {np.median(times):.0f} ms per step '
          f'({times.min():.0f} to {times.max():.0f}), device busy '
          f'{busy:.0f} ms\n{"":16s}matrix products {products:.0f} ms, '
          f'other kernels {busy - products:.0f} ms')
```

```{.python .input #memory-precision-accumulated-step}
%%tab jax
model = d2l.GPT(**{**config, 'num_blks': 2}, rngs=nnx.Rngs(d2l.get_key()))
graphdef, params, rest = nnx.split(model, nnx.Param, ...)
X = jax.random.randint(d2l.get_key(), (4, 1024), 0, config['vocab_size'])

def accumulate(params, rest, X, m):
    """Gradient of the loss on X, accumulated over m micro-batches."""
    loss = lambda params, Xb: gpt_loss(nnx.merge(graphdef, params, rest), Xb)
    def add(g, Xb):  # One micro-batch; / m because the loss averages
        g_b = jax.grad(loss)(params, Xb)
        return jax.tree.map(lambda a, b: a + b / m, g, g_b), None
    zeros = jax.tree.map(jnp.zeros_like, params)
    return jax.lax.scan(add, zeros, X.reshape(m, -1, X.shape[-1]))[0]

accumulate = jax.jit(accumulate, static_argnums=3)
full = accumulate(params, rest, X, 1)  # One-batch gradient
for m in (1, 4):
    plan = accumulate.lower(params, rest, X, m).compile().memory_analysis()
    peak = plan.output_size_in_bytes + plan.temp_size_in_bytes
    assert max(jax.tree.leaves(jax.tree.map(
        lambda a, b: jnp.linalg.norm(a - b) / jnp.linalg.norm(b),
        accumulate(params, rest, X, m), full))) < 1e-2
    f = lambda: accumulate(params, rest, X, m)
    times = 1000 * np.array([d2l.Benchmark(f).time for _ in range(5)])  # ms
    kernels = d2l.kernel_times(f)        # Device ms per step, per kernel
    busy = sum(kernels.values())
    products = sum(ms for name, ms in kernels.items()
                   if re.search(d2l.PRODUCT_KERNELS, name, re.I))
    print(f'{m} x {4096 // m:4d} tokens: peak {peak / 2**30:.2f} GiB above '
          f'the weights, {np.median(times):.0f} ms per step '
          f'({times.min():.0f} to {times.max():.0f}), device busy '
          f'{busy:.0f} ms\n{"":16s}matrix products {products:.0f} ms, '
          f'other kernels {busy - products:.0f} ms')
```

权重之上的峰值内存大约降到一半（因为那 $4N = 0.77$ GiB 的持久梯度在各微批量之间一直占着，而激活内存降到四分之一），步时间则因为累加器的加法、以及较小微批量上张量核心效率略低，而增加 10–20%。因此最优的微批量永远是内存里放得下的最大的那一个。

## 如何选择内存技术（Choosing a Memory Technique）
:label:`subsec_mp-ladder`

:numref:`tab_mp-techniques` 按各自所针对的症状，汇总这些内存技术。

:按症状列出的内存技术，以及它们对 :eqref:`eq_mp-budget` 的作用和代价。
:label:`tab_mp-techniques`

| 症状 | 技术 | 对内存的作用 | 代价 |
|---|---|---|---|
| 矩阵乘积主导步时间 | bf16 混合精度 | 激活 $\times 0.6$，权重副本使固定状态 $+2N$ | 8 位尾数（significand）舍入（fp16 还需要损失缩放） |
| 一个有用的微批量放不下 | 激活检查点 | 每块保存的激活从每个词元 $a$ 字节降到 $4d$ 字节 | 多一次前向传播（时间大约多 25–33%） |
| 输出层和损失占主导 | 分块的交叉熵损失 | 一次只为一个词元分块保留 $a_\textrm{out}$ 和 $\Delta$ | 输出投影多过一遍（约 3% 的浮点运算） |
| 全局批量超过微批量的容量 | 梯度累积 | 没有；全局批量增长到 $m$ 倍 | 累加器访存 $2I^*/n$；每个微批量反复读取权重 |
| 单是 $16N$ 的参数状态就填满了卡 | 对权重、梯度和优化器状态做分片（sharding）（:numref:`sec_sharding`） | 每一块 GPU 上 $16N/k$，共 $k$ 块 | GPU 之间的集合通信（collective） |

对我们这个放在单张 RTX 4090 上的 10 亿参数 GPT，bf16 混合精度在不做检查点时放得下两条或三条 1,024 词元的序列，再累积 256 个微批量，就达到 524,288 词元的全局批量。然而按每个词元 $6N$ 次浮点运算，一个全局步需要 $3.2 \times 10^{15}$ 次浮点运算——一张卡上每步至少 19 s，10 万步（520 亿词元）则要三周多。单块 GPU 放得下一个 GPT 的一步，但要把这次运行做完，需要多块 GPU（:numref:`sec_multi_gpu`）。

## 小结

训练步的内存分成固定的参数项（fp32 Adam 为 $16N$ 字节，带 bf16 权重副本时为 $18N$）和每个词元的激活项。按三条求导规则（线性层保留输入，逐元素函数保留输入或输出，乘积保留两个因子），一个融合的 SwiGLU Transformer 块每个词元存大约 $20d$ 个值，交叉熵损失存 $V$ 个对数概率；峰值可以因为损失处的反向临时量而超出这份计数，所以我们要测量它。混合精度在张量核心上加速矩阵乘积，同时让总的内存容量几乎不变；激活检查点只存块的输入（每个词元 $4d$ 字节），代价是大约多 25% 的时间；梯度累积用放得下的微批量拼出大的全局批量，并加上一份 $2I^*/n$ 的累加器访存比例。

## 练习

1. **峰值落在哪里。** :numref:`fig_memory_anatomy` 把一个训练步的峰值放在反向传播开始处。考虑一叠 $n$ 个相同的层，每一层的参数占 $w$ 字节，它的前向传播存 $a$ 字节激活。假定反向传播开始时还没有梯度，并且每一层的反向传播释放它的 $a$ 字节激活、分配 $w$ 字节的参数梯度。
    1. 写出反向传播已经处理了 $j$ 层、一共 $n$ 层之后，激活和梯度所持有的字节数。证明当 $a > w$ 时峰值在反向传播开始处，当 $a < w$ 时峰值在它结束处。
    1. 我们这个 GPT 的一块持有约 $12d^2$ 个参数，每个词元存约 $20d$ 个 fp32 值。每步的词元数超过多少时，峰值落在反向传播开始处？
    1. 在 $m$ 个微批量上做梯度累积时，第一个微批量的梯度在后面的微批量运行期间一直占着。求累积之下的峰值，以及使累积把峰值降到单次全批量步之下的那些 $m$。
   :exlabel:`ex_mp-peak`

:begin_tab:`pytorch`
2. [code] **优化器步的内存。** 用三种 `torch.optim.Adam` 配置来构建 :numref:`subsec_mp-measuring` 的两块 GPT：`foreach=False`、默认值，以及 `fused=True`。
    1. 每种优化器跑两步。在第二步上，以梯度大小 $4N$ 为单位，测量 `opt.step()` 期间分配的峰值额外字节。
    1. 从每种实现如何更新参数张量（一次一个张量、成批的多张量逐元素运算，或单个融合计算核）来解释这三次测量。优化器步什么时候会决定一个训练步的总峰值？
:end_tab:

:begin_tab:`jax`
2. [code] **优化器步的内存。** 把 :numref:`subsec_mp-measuring` 里编译好的梯度，用 `optax.adam` 扩展成一次完整的 Adam 更新。
    1. 为 512 个词元编译这一步，并以 $4N$ 为单位，报告 `memory_analysis()` 的 `argument_size_in_bytes`、`output_size_in_bytes` 和 `temp_size_in_bytes`。
    1. 用覆盖参数和优化器状态的 `donate_argnums` 重新编译，报告 `alias_size_in_bytes`，并解释缓冲区捐赠（buffer donation）如何改变峰值内存。
:end_tab:

3. **累积之下的裁剪。** 把梯度裁剪（gradient clipping）到范数 $\tau$，就是把 $\mathbf{g}$ 换成 $\mathbf{g} \min(1, \tau / \|\mathbf{g}\|)$。设 $\mathbf{g}_1, \ldots, \mathbf{g}_m$ 是按 $1/m$ 缩放的微批量梯度，使它们的和 $\mathbf{g}$ 成为全局批量的梯度。
    1. 若循环在把每个 $\mathbf{g}_i$ 加进累加器之前先裁剪它，累加梯度所能达到的最大范数是多少，按微批量裁剪又在什么时候与全局裁剪一致？
    1. 在因子为 $S$ 的 fp16 损失缩放下，最后一个微批量之后累加器里持有的是 $S \mathbf{g}$。循环必须以什么顺序做除以 $S$ 的反缩放、裁剪和更新？若 $S$ 在微批量之间改变，会出什么错？

:begin_tab:`pytorch`
4. [code] **fp16 梯度窗口。** ● fp16 的 5 位指数使它的正规数从 $2^{-14}$ 到 65,504，次正规数（subnormal）向下直到 $2^{-24}$。损失缩放 :cite:`Micikevicius.Narang.Alben.ea.2018` 在 `backward()` 之前把损失乘以 $S$，之后再把梯度除以 $S$。用 :numref:`subsec_mp-mixed` 里的 `mlp`、`X_mlp` 和 `y_mlp`，并以真正的 fp32 梯度为参照：
    1. 对所有非零参照梯度元素画 $\log_2 |g|$ 的直方图（histogram），并找出那些缩放因子 $S$，使 99.9% 的缩放后元素 $Sg$ 落在 fp16 的正规范围内。
    1. 对 $S = 2^0, 2^2, \ldots, 2^{24}$，在 `torch.autocast('cuda', dtype=torch.float16)` 下计算梯度，除以 $S$ 反缩放，并画出相对误差（relative error） $\|\hat{\mathbf{g}} - \mathbf{g}\| / \|\mathbf{g}\|$。再用 `torch.bfloat16` 重复。在 $S$ 的哪一段窗口里 fp16 比 bf16 更准确，为什么？
    1. 若批量从 2,048 增长到 32,768，$S$ 的有效窗口如何移动？
:end_tab:

:begin_tab:`jax`
4. [code] **fp16 梯度窗口。** ● fp16 的 5 位指数使它的正规数从 $2^{-14}$ 到 65,504，次正规数向下直到 $2^{-24}$。损失缩放 :cite:`Micikevicius.Narang.Alben.ea.2018` 在求导之前把损失乘以 $S$，之后再把梯度除以 $S$。用 :numref:`subsec_mp-mixed` 里的 `mlp_params`、`X_mlp`、`y_mlp` 和 `loss_fn`，并以真正的 fp32 梯度为参照：
    1. 对所有非零参照梯度元素画 $\log_2 |g|$ 的直方图，并找出那些缩放因子 $S$，使 99.9% 的缩放后元素 $Sg$ 落在 fp16 的正规范围内。
    1. 对 $S = 2^0, 2^2, \ldots, 2^{24}$，用 `jnp.float16` 计算梯度，除以 $S$ 反缩放，并画出相对误差 $\|\hat{\mathbf{g}} - \mathbf{g}\| / \|\mathbf{g}\|$。再用 `jnp.bfloat16` 重复。在 $S$ 的哪一段窗口里 fp16 比 bf16 更准确，为什么？
    1. 若批量从 2,048 增长到 32,768，$S$ 的有效窗口如何移动？
:end_tab:

:begin_tab:`pytorch`
5. [code] **选择性重计算。** ● 按块检查点只存每一块的输入。把 `torch.utils.checkpoint.create_selective_checkpoint_contexts` 经由 `checkpoint` 的 `context_fn` 参数传进去，会缓存所选运算的输出（例如 `torch.ops.aten.mm.default`），并重计算其余的。
    1. 对我们这个 GPT 的一块，在三种策略下列出保存的张量和被重计算的矩阵乘积：完整的按块检查点、缓存每一次 `mm` 的输出，以及缓存除前馈门控和上投影之外的全部 `mm` 输出。
    1. 在 :numref:`subsec_mp-checkpointing` 的 4 块栈上实现后两种策略，并比较每个词元保存的字节、峰值内存和步时间。
   :exlabel:`ex_mp-selective`
:end_tab:

:begin_tab:`jax`
5. [code] **选择性重计算。** ● `jax.checkpoint` 接受一个 `policy` 参数，例如 `jax.checkpoint_policies.dots_with_no_batch_dims_saveable`，它保存权重矩阵乘法的输出，并重计算逐元素运算。
    1. 对我们这个 GPT 的一块，在不做检查点、默认的 `jax.checkpoint`，以及 `dots_with_no_batch_dims_saveable` 下，列出保存的残差和被重计算的矩阵乘积，并用 `jax.ad_checkpoint.print_saved_residuals` 核对。
    1. 把这个策略加进 :numref:`subsec_mp-checkpointing` 的 4 块基准，并比较每个词元保存的字节、计划中的峰值内存和步时间。
   :exlabel:`ex_mp-selective`
:end_tab:

6. [extended] **把损失分成块。** ●● 在按块检查点之下，我们这个 GPT 的输出层和交叉熵损失每个词元存的内存比全部 18 块加起来还多，因为损失会物化每个词元 $V = 50{,}257$ 个对数概率及其梯度。
    1. 把输出投影和交叉熵损失写成按大小 $n_c = 1024$ 的块处理词元，每一块包进一个检查点，使对数几率和对数概率一次只为一块而存在。核对损失和梯度与不分块的版本一致。
    1. 预言我们这个 18 块 GPT 在 24 GiB 卡上、带按块检查点和分块损失时的最大微批量，并在 2 块 GPT 上测量每个词元的内存斜率和步时间。
   :exlabel:`ex_mp-chunked-loss`

[讨论](https://d2l.discourse.group/t/36790)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §13.4]{.kicker}

内存层次、精度与检查点（Memory Hierarchy, Precision, and Checkpointing）<br>**参数与激活预算 · 混合精度（`bf16`/`tf32`） · 激活检查点 · 梯度累积**
:::
:::

::: {.slide title="10 亿参数的 GPT 在任何数据之前就占满 24 GiB 中的 15（A 1B-Parameter GPT Fills 15 of 24 GiB Before Any Data）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **固定的参数状态（$16N = 15.1\text{ GiB}$）：** 在一个 18 块、10 亿参数的 GPT 上，`fp32` 权重（$4N$）、梯度（$4N$）和 Adam 的矩（$8N$）只留下 $8.9\text{ GiB}$，是在一张 $24\text{ GiB}$ 的 RTX 4090 上。
- **每个词元的激活（$\sim 3\text{--}4\text{ MiB/tok}$）：** 保留 18 块的前向激活，每个微批量只放得下 **2–3 条序列**，每条 $1{,}024$ 个词元。
- **补上批量的缺口：** 要达到 $0.5\text{M+}$ 词元的全局批量，需要混合精度、激活检查点和梯度累积。
:::

::: {.col .fig .big}
@fig:ch13-perf-24gib-squeeze
:::
:::
:::

::: {.slide title="固定的训练状态：Adam 中每个参数 16 字节（Fixed Training State: 16 Bytes per Parameter in Adam）"}
[参数内存]{.kicker}

模型参数、梯度和优化器状态所占的内存只取决于参数个数 $N$、优化器的选择和精度——从不取决于批量大小：

| 优化器与精度配置 | 每个参数所存的数组 | 字节 / 参数 | 10.1 亿参数 GPT 的状态 |
| :--- | :--- | :---: | :---: |
| **普通 SGD（`float32`）** | 权重（$4\text{ B}$）+ 梯度（$4\text{ B}$） | $8\text{ B}$ | $7.5\text{ GiB}$ |
| **SGD + 动量（`float32`）** | 权重 + 梯度 + 速度（$4\text{ B}$） | $12\text{ B}$ | $11.3\text{ GiB}$ |
| **Adam / AdamW（`float32`）** | 权重 + 梯度 + 一阶与二阶矩（$8\text{ B}$） | **$16\text{ B}$** | **$15.1\text{ GiB}$** |
| **Adam，混合精度（`bf16`）** | 四份都在 `fp32`（$16\text{ B}$）+ `bf16` 权重副本（$2\text{ B}$） | **$18\text{ B}$** | **$17.0\text{ GiB}$** |

@!memory-precision-memory-per-parameter
:::

::: {.slide title="激活的生命周期：峰值在反向传播开始时（Activation Lifecycle: Peak at Backward Pass Start）"}
[激活内存]{.kicker}

![](../img/mdl-perf-memory-anatomy.svg){width=76%}

- **前向累积，反向释放：** 每一个前向层都藏下它的反向向量–雅可比积所需要的激活；反向传播时，每一层在物化参数梯度的同时消耗并释放它保存的激活。
- **内存的峰值在哪里：** 已分配的总内存在**从前向损失过渡到反向传播开始**的那一刻达到最大。
:::

::: {.slide title="三条求导规则决定保存哪些激活（Three Differentiation Rules Govern Saved Activations）"}
[反向传播的存储]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性层（$\mathbf{Y} = \mathbf{X}\mathbf{W}$）：** 必须保存输入 $\mathbf{X}$，因为权重梯度 $\nabla_{\mathbf{W}}\mathcal{L} = \mathbf{X}^\top(\nabla_{\mathbf{Y}}\mathcal{L})$ 要乘以 $\mathbf{X}$。
- **逐元素非线性（$\mathbf{y} = f(\mathbf{x})$）：** 保存 $\mathbf{x}$（或 $\mathbf{y}$），以便求导数 $f'(\mathbf{x})$。
- **哈达马积（Hadamard product）（$\mathbf{z} = \mathbf{p} \odot \mathbf{q}$）：** **两个**都要保存，$\mathbf{p}$ 和 $\mathbf{q}$，所以单是 SwiGLU 就存四个隐藏向量（每个词元 $\approx 10.7d$ 个值）。
:::

::: {.col .fig .big}
@fig:ch13-perf-vjp-save-rules
:::
:::
:::

::: {.slide title="清点一个 Transformer 块：每个词元约 20d 个值（Tallying a Transformer Block: ~20d Values per Token）"}
[逐词元计数]{.kicker}

::: {.cols .vc}
::: {.col}
- **归一化与注意力（$8d\text{--}9d$）：** 两个 RMSNorm 加上残差输入保存 $4d$，而融合的 FlashAttention 保存 $\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{O}$（$4d\text{--}5d$，避开 $T \times T$）。
- **SwiGLU 前馈网络（$\approx 10.7d$）：** 保存门控 $\mathbf{g}$、$\textrm{SiLU}(\mathbf{g})$、上投影 $\mathbf{u}$ 以及它们的积，宽度为 $\frac{8}{3}d$，使每一块达到 **$a \approx 18.7d\text{--}20d$**（`fp32` 下 $149\text{--}160\text{ KiB/tok}$）。
- **输出头（$a_{\textrm{out}} + \Delta$）：** 最终的归一化、$V$ 个 `fp32` 对数概率（$212\text{ KiB/tok}$），再加上测得峰值高出这份计数的超出量 $\Delta$。
:::

::: {.col .fig .big}
@fig:ch13-perf-block-activation-tally
:::
:::
:::

::: {.slide title="核对保存的字节：每个融合块 18.7d（Verifying Saved Bytes: 18.7d per Fused Block）" only="pytorch"}
[自动微分存储钩子]{.kicker}

挂上 `torch.autograd.graph.saved_tensors_hooks`，再取 1 条与 2 条序列之差、以及 1 块与 2 块之差，我们就分离出一块（$a$）和输出头（$a_{\textrm{out}}$）每个词元所保存的确切字节：

@!memory-precision-memory-per-token-2

- **与理论精确相符：** 因为 PyTorch 把 `scaled_dot_product_attention`、`RMSNorm` 和 `F.silu` 作为单个融合计算核来跑，每一块存下的就是理论上的最小值 **$18.7d = 149\text{ KiB/token}$**。
:::

::: {.slide title="核对保存的字节：未融合的残差与 XLA（Verifying Saved Bytes: Unfused Residuals vs. XLA）" only="jax"}
[VJP 残差计数]{.kicker}

查看 XLA 编译之前 `jax.vjp` 返回的原始 VJP 残差，再在 1 条与 2 条序列、1 块与 2 块之间相减，就量出未编译的残差足迹：

@!memory-precision-memory-per-token-2

- **为什么原始的 `jax.vjp` 记录 $29.0d$（$232\text{ KiB/token}$）：** 因为 `nnx.RMSNorm` 和 `jax.nn.silu` 在 Python 里写成复合的逐元素表达式，它们的内部中间量会出现在未编译的 VJP 树里（XLA 随后在 `jax.jit` 期间把其中许多融合并重计算）。
:::

::: {.slide title="24 GiB GPU 上的步内存预算（The Step Memory Budget on a 24 GiB GPU）"}
[内存预算]{.kicker}

把固定的参数状态（梯度跨微批量保留时为 $16N$ 字节）与 $L$ 块、每块每个词元 $a$ 字节，以及输出头每个词元 $a_{\textrm{out}}$ 字节合在一起，就得到 $n$ 个词元的总内存预算：

$$M(n) \;\approx\; 16N \;+\; n\,(L a + a_{\textrm{out}}) \;\le\; M_{\textrm{GPU}}$$

- **固定的参数下限（$N = 1.01 \times 10^9$）：** $16N = 15.1\text{ GiB}$，只给激活和反向临时量留下 $M_{\textrm{GPU}} - 16N = \mathbf{8.9\text{ GiB}}$，是在一张 $24\text{ GiB}$ 的 RTX 4090 上。
- **微批量的最大词元数（$L = 18$ 块）：** 在 $La + a_{\textrm{out}} \approx 2.8\text{--}4.3\text{ MiB/token}$ 时，单个微批量最多放得下 **$2{,}000\text{--}3{,}200$ 个词元**（2 或 3 条长度为 $1{,}024$ 的序列）。
- **深度加倍到 36 块（$N = 1.92\text{B}$）：** 固定项 $16N = 28.6\text{ GiB} > 24\text{ GiB}$——不把 $16N$ 这份状态分片到多块 GPU 上，连一个词元都放不下（§{sec_sharding}）。
:::

::: {.slide title="测得的峰值内存：交叉熵多出来的 8V（Measured Peak Memory: The 8V Cross-Entropy Excess）" only="pytorch"}
[峰值内存与计数]{.kicker}

在 2 块 GPT 上、对 $1{,}024$ 到 $8{,}192$ 个词元测量实际峰值内存（`torch.cuda.max_memory_allocated`），会看到比已保存激活的计数高出 $\Delta \approx 393\text{ KiB/token}$：

@!memory-precision-measuring-memory-1

- **多出来的 $393\text{ KiB/token}$ 从哪来：** 就在 `backward()` 一开始，前向激活和已保存的 $V$ 个对数概率都还活着，交叉熵的反向传播物化两个宽度为 $V = 50{,}257$ 的 `float32` 梯度张量（对数概率和对数几率各一份：$2 \times 4V = 8V \approx 393\text{ KiB/token}$）。
:::

::: {.slide title="经由 XLA memory_analysis() 的计划峰值内存（Planned Peak Memory via XLA memory_analysis()）" only="jax"}
[峰值内存与计数]{.kicker}

在 JAX 里，XLA 事先规划静态的缓冲区分配；对 `ShapeDtypeStruct` 占位符（placeholder）查询 `compile().memory_analysis()`，可以在不分配任何一个 GPU 张量的情况下预言峰值内存：

@!memory-precision-measuring-memory-3

- **计划与计数相符：** 从 $4{,}096$ 到 $8{,}192$ 个词元，计划中的峰值大约每个词元增长 $690\text{ KiB/token}$，与原始 VJP 计数的 $692\text{ KiB}$ 相同（$2 \times 29d$ 再加上输出头），因此 $\Delta \approx 0$，这份计数就可以当作预算。
:::

::: {.slide title="前向、反向与更新步上的分配时间线（Allocation Timeline Across Forward, Backward, and Step）" only="pytorch"}
[分配器轨迹]{.kicker}

把 $4{,}096$ 个词元上一个 Adam 步里每一次 CUDA 缓存分配器事件都记下来，就看见激活和梯度的锯齿形生命周期：

@!memory-precision-measuring-memory-2

- **三个分明的阶段：** 内存从 $12N$ 开始（权重 + 两份 Adam 矩），**前向传播**中跨块呈阶梯爬升，在对数几率和最初的**反向**损失梯度处冲高，随着激活被释放而逐级下降，并在**优化器步**期间短暂分配临时量。
:::

::: {.slide title="混合精度：fp32 主状态，bf16 计算（Mixed Precision: Master fp32 State with bf16 Compute）"}
[混合精度]{.kicker}

::: {.cols .vc}
::: {.col}
- **`bfloat16` 中的线性与注意力矩阵乘（$2\text{ B}$）：** 把张量核心的吞吐加倍到 $165\text{ TFLOP/s}$，并把每块的激活存储削减 $\sim 40\%$。
- **`float32` 中的主状态与归约（$4\text{ B}$）：** 防止微小的更新（$\eta g \sim 10^{-5}w$）被舍入成零，并保住 RMSNorm、残差和交叉熵的准确率（accuracy）。
- **不需要损失缩放：** `bfloat16` 与 `float32` 共用 8 位指数（范围 $\sim 10^{\pm 38}$）。
:::

::: {.col .fig .big}
@fig:ch13-perf-mixed-precision-flow
:::
:::
:::

::: {.slide title="bf16 把块激活削减 40%，但多出 2N 的状态（bf16 Cuts Block Activations by 40% but Adds 2N State）"}
[精度与容量]{.kicker}

在 `bfloat16` 混合精度下，每块的两个残差流输入留在 `float32`（$4\text{ B}$），而另外 $18$ 个（在 $\sim 20d$ 个保存向量之中）降到 `bfloat16`（$2\text{ B}$），预言块激活大小为 `float32` 的 $(2 \cdot 4 + 18 \cdot 2) / (20 \cdot 4) = 0.55$：

@!memory-precision-mixed-precision-1

- **为什么总的词元容量几乎不增长（$\sim 15\text{--}27\%$）：** 这一步期间缓存 `bfloat16` 权重副本，把固定的参数内存从 $16N = 15.1\text{ GiB}$ 提高到 $18N = 17.0\text{ GiB}$（激活的余量从 $8.9 \to 7.0\text{ GiB}$ 缩小），而很大的 `float32` 损失对数概率（$a_{\textrm{out}}$）并不缩小。
:::

::: {.slide title="张量核心的加速：标量 fp32、tf32 与 bf16（Tensor Core Speedup: Scalar fp32 vs. tf32 vs. bf16）"}
[精度与吞吐]{.kicker}

混合精度首先是一种**速度**上的优化。给一个计算受限的 3 层、宽度 8192 的多层感知机的一步 SGD 做基准（每步 $1.1 \times 10^{12}\text{ FLOPs/step}$；计算下限为 $13.3\text{ ms}$，处于 $82.6\text{ TFLOP/s}$，以及 $6.7\text{ ms}$，处于 $165.2\text{ TFLOP/s}$，外加 `fp32` 的 SGD 更新 $1.3\text{ ms}$），就把张量核心的执行和 16 位操作数分开：

@!memory-precision-mixed-precision

- **标量 `fp32` $\to$ 张量核心 `tf32`（$\sim 1.5\times$）：** 理论天花板同为 $82.6\text{ TFLOP/s}$，存储同为 32 位，但张量核心的分块指令达到 $\sim 90\%$ 的利用率，对照标量 ALU 上的 $\sim 60\%$。
- **张量核心 `tf32` $\to$ `bf16`（$1.5\text{--}1.75\times$）：** 矩阵乘时间减半到 $\sim 6.7\text{ ms}$，而带宽受限的 `fp32` SGD 更新（$1.3\text{ ms}$）和权重类型转换保持不变。
:::

::: {.slide title="激活检查点：O(L) 个输入，一块存活（Activation Checkpointing: O(L) Inputs, One Block Live）"}
[激活检查点]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{Peak/tok} \;=\; L \cdot 4d \;+\; a \;+\; a_{\textrm{out}} \;+\; \Delta$$

- **前向传播：** 在 $L = 18$ 个块边界的每一处只存 `fp32` 输入（$18 \times 8\text{ KiB} = \mathbf{144\text{ KiB/tok}}$，从 $2.7\text{ MiB/tok}$ 降下来）。
- **反向传播：** 在对第 $\ell$ 块做反向传播之前，先重跑第 $\ell$ 块的前向传播，一次只让**一块**的内部激活（$a$）活着，额外的浮点运算 $\le 33\%$。
:::

::: {.col .fig}
@fig:ch13-perf-activation-checkpointing
:::
:::
:::

::: {.slide title="精度与检查点下的词元容量（Token Capacity Across Precision and Checkpointing）"}
[容量比较]{.kicker}

对我们这个 18 块、10 亿参数的 GPT 求 $M(n) \le 24\text{ GiB}$，可以看出检查点如何改变激活容量：

@!memory-precision-activation-checkpointing-1

- **微批量大出 $3\times$ 以上：** 按块检查点把容量从 $\sim 2{,}800$ 个词元扩大到 **$\sim 10{,}000\text{--}15{,}000$ 个词元**。
- **出人意料的相互作用：** 在完整的按块检查点之下，`bf16` 放下的词元*比 `fp32` 还少*，因为它多出来的 $2N = 1.9\text{ GiB}$ 的 `bf16` 权重副本（以及在 PyTorch 里更大的输出层和损失）超过了那一块被重计算的块所能省下的。
:::

::: {.slide title="测量检查点：每个词元 40 KiB，时间 +25%（Measuring Checkpointing: 40 KiB/Token and +25% Time）"}
[检查点基准]{.kicker}

在一个 4 块的栈上（`float32` 中 $d = 2048$），检查点只存 $4$ 个块输入加上最终输出（$5 \times 4d = 40\text{ KiB/token}$）：

@!memory-precision-activation-checkpointing

- **存储精确，开销有限：** 保存的字节降到预言的正好 $40\text{ KiB/token}$，峰值内存大幅下降，步时间只增加 **$\sim 25\%$**（低于 $33\%$ 的浮点运算界限，因为融合的反向计算核吸收了逐元素的重计算）。
:::

::: {.slide title="选择性重计算与分块的交叉熵损失（Selective Recomputation and Chunked Cross-Entropy Loss）"}
[有针对性的重计算]{.kicker}

一旦按块检查点把全部 18 块降到 $144\text{ KiB/token}$，两项细化就对准剩下的瓶颈：

- **选择性重计算（Korthikanti et al., 2022）：** 矩阵乘法占去一块的大部分浮点运算，而逐元素运算（SwiGLU 的 $\sim 5d$ 个已激活门控与积，或未融合的 $T \times T$ 注意力分数）占去它大部分的激活字节。缓存 `mm` 的输出、只重计算便宜的逐元素运算，能省下可观的内存，额外的浮点运算几乎为零。
- **分块的输出投影与交叉熵损失：** 因为输出对数几率和损失（$a_{\textrm{out}} + \Delta \approx 605\text{ KiB/token}$）现在每个词元用的内存是**全部 18 个已做检查点的块加起来的 $4\times$**，在一个检查点里按 $1{,}024$ 个词元的块来求输出投影和交叉熵，就能去掉那个 $V$ 宽的尖峰，只需多花 $2dV / (6N) \approx 3\%$ 的浮点运算。
:::

::: {.slide title="梯度累积与 2I*/n 的访存开销（Gradient Accumulation and the 2I*/n Traffic Overhead）"}
[梯度累积]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{t_{\textrm{accumulator traffic}}}{t_{\textrm{micro-batch compute}}} \;=\; \frac{12N / \beta}{6Nn / P} \;=\; \frac{2 I^*}{n}$$

- **达到大的全局批量（$B_{\textrm{global}} = m\,B_{\textrm{micro}}$）：** 在对 Adam 做一次更新之前，把 $\frac{1}{m}\nabla\mathcal{L}_i$ 在 $m$ 个顺序微批量上加起来，每个微批量有 $n$ 个词元。
- **$2I^*/n$ 这笔访存税：** 每个微批量读入旧梯度（$4N$）、新梯度（$4N$），并写下它们的和（$4N$）；始终使用不必额外做检查点就能放下的最大微批量 $n$。
:::

::: {.col .fig}
@fig:ch13-perf-grad-accumulation
:::
:::
:::

::: {.slide title="测量累积：峰值减半，梯度精确（Measuring Accumulation: Halved Peak, Exact Gradients）"}
[累积基准]{.kicker}

把我们这个 2 块 GPT 上的 $4{,}096$ 个词元拆成 $m = 4$ 个各 $1{,}024$ 词元的微批量，复现出精确的全批量梯度，同时把激活内存砍到四分之一：

@!memory-precision-accumulated-step

- **峰值内存与步时间：** 权重之上的峰值内存大约降到一半（降到 $4N = 0.77\text{ GiB}$ 的持久梯度缓冲区，加上 $1{,}024$ 个词元的激活），步时间增加 $\sim 10\text{--}18\%$，正如 $2I^*/n$ 所预言。
:::

::: {.slide title="概念检查：内存预算、重计算与累积（Concept Check: Memory Budgets, Remat, and Accumulation）"}
[检查你的理解]{.kicker}

把本节的内存公式和计时公式用到我们这个 18 块、10 亿参数 GPT 的两个设计问题上（$d = 2048$，`bf16` 的脊点 $I^* = 164\text{ FLOP/byte}$）：

1. 设我们想达到 $524{,}288$ 个词元的全局批量，在一张 $24\text{ GiB}$ 的 RTX 4090 上、用 `bfloat16`。**2 条序列**的微批量（$n = 2{,}048$ 个词元，$m = 256$）*不必*做检查点就放得下，而 **4 条序列**（$n = 4{,}096$ 个词元，$m = 128$）需要按块检查点（重计算开销 $\sim 25\%$）。哪一种配方把这个全局步做完得更快？
2. 在每个词元 $6N\text{ FLOPs/token}$、$165\text{ TFLOP/s}$ 的峰值下，一张 RTX 4090 上一个 $524{,}288$ 词元的全局步，最短的计算时间是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **不做检查点的 2 条序列（$m = 256$）更快：** 它的累加器开销是 $\frac{2 I^*}{n} = \frac{2 \times 164}{2048} \approx \mathbf{16\%}$，而带检查点的 4 条序列要付 $8\%$ 的累加器开销再加 $\sim 25\%$ 的重计算（总开销 $\approx \mathbf{33\%}$）。只要一个足够大的微批量已经放得下，就不要打开检查点。
2. **$6 \times (1.01 \times 10^9) \times 524{,}288 \approx 3.18 \times 10^{15}\text{ FLOPs/step}$**，至少要 **$\ge 19.2\text{ s/step}$**，处于 $100\%$ 峰值（加上累积为 $\sim 22\text{ s}$），$100{,}000$ 步则要 25 天以上。一块 GPU 放得下这一步，但要把这次运行做完，需要多块 GPU。
:::
:::

::: {.slide title="小结：内存的拆分与优化技术（Summary: Memory Breakdown and Optimization Techniques）"}
[要点]{.kicker}

| 技术 / 组成部分 | 对步内存 $M(n)$ 的作用 | 时间 / 计算代价 | 何时使用 |
| :--- | :--- | :--- | :--- |
| **固定的 Adam 状态** | $16N\text{ B}$（`fp32`），$18N\text{ B}$（`bf16`） | 每步固定 | 基线：参数 + 梯度 + 2 个矩缓冲区 |
| **块激活（$a$）** | 每个词元 $\approx 20d$ 个值（$160\text{ KiB}$ 的 `fp32`） | 基线的前向/反向 | 线性输入（$4d$）+ 注意力（$4d$）+ SwiGLU（$11d$） |
| **`bf16` 混合精度** | 块激活 $\times 0.6$，状态 $+2N$ | **快 $1.5\text{--}1.75\times$** | 在张量核心 GPU 上始终打开（不需要损失缩放） |
| **块检查点** | 块的存储 $La \to L \cdot 4d + a$ | 步时间 $+25\text{--}33\%$ | 当有用的微批量 $n$ 放不进 $M_{\textrm{GPU}}$ |
| **分块交叉熵** | 去掉 $V$ 宽的 $a_{\textrm{out}} + 8V$ 峰值 | 浮点运算 $+3\%$（$2dV$） | 当词表 $V$ 主导已做检查点的内存 |
| **梯度累积** | 跑 $B_{\textrm{global}} = m \, B_{\textrm{micro}}$，所用内存是 $M(B_{\textrm{micro}})$ | 累加器访存 $+\frac{2I^*}{n}$ | 在有限的 GPU 上达到大的全局批量 |
:::
