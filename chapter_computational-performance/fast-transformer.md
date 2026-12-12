# 案例：优化一个 Transformer（Case Study: Optimizing a Transformer）
:label:`sec_fast_transformer`

本章每一节都单独拎出训练一步变慢的一个原因，以及去掉它的那一处改动：主机派发开销（host dispatch overhead）、小计算核（kernel）带来的访存量（memory traffic）、过宽的数制（number format），以及单 GPU 的边界。真正的一步训练会同时吃到好几项，去掉一项就把瓶颈（bottleneck）推到其余几项上。这里我们像实践者那样只取一个模型，问它的训练步能快多少——以及这些改动应当按什么顺序施加。

模型是 :numref:`sec_gpt` 里的 GPT，宽度加倍到 512（1,900 万参数）。在 64 个 128 字节的窗口上训练一步（$8{,}192$ 个词元（token）），大约做 $6 \times 1.9 \times 10^{7} \times 8{,}192 \approx 9 \times 10^{11}$ 次浮点运算（FLOP）：前向传播（forward pass）里每个参数、每个词元两次，反向传播（backward pass）里四次。在一块 RTX 4090 上（bf16 下 $165\text{ TFLOP/s}$），这些算术用不了 $6\text{ ms}$。普通的 fp32、带 AdamW 的一步大约要 $25\text{ ms}$。仅数制就解释了大约 $6\text{ ms}$，出在那 $19\text{ ms}$ 的差距里（tf32 张量核心（tensor core）以 bf16 一半的速率运行，需要 $11\text{ ms}$）；剩下的大约 $13\text{ ms}$，是张量核心跑在峰值以下或闲着的时间。

我们沿用 :numref:`sec_perf_model` 的方法：计数、预测、测量，再解释差值。每次改动之前，上一步的性能分析（profile）给这次改动能拿到的收益封顶；改完再比较。每一次改动都叠在前面那些之上累积测量。本节最后核对最快的那一步仍然能把模型训练起来，并给它剩下的时间记账。

```{.python .input #fast-transformer-setup}
%%tab jax
# Let XLA overlap collectives with computation. JAX reads XLA_FLAGS once,
# when it starts, so this cell runs before the imports. Our outputs come
# from a run with three more settings in the environment, which you set
# before starting: --xla_gpu_enable_triton_gemm=false in XLA_FLAGS, so that
# XLA calls cuBLAS for the matrix products (the Triton kernels it would
# generate run the products of the large minibatches more slowly on the
# RTX 4090); NCCL_LOCAL_REGISTER=0, since NCCL's buffer registration fails
# on GPUs without peer-to-peer access and would print a warning at every
# collective; and XLA_PYTHON_CLIENT_ALLOCATOR=vmm, which maps each array
# into one contiguous range: the fp32 step of the training check needs
# about 13 GiB in one piece after many other arrays have come and gone.
import os
os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') +
                           ' --xla_gpu_enable_latency_hiding_scheduler=true')
```

```{.python .input #fast-transformer-case-study-making-a-transformer-fast}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #fast-transformer-case-study-making-a-transformer-fast}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #fast-transformer-case-study-optimizing-a-transformer-1}
%%tab jax
import re
from jax.sharding import NamedSharding, PartitionSpec as P
```

```{.python .input #fast-transformer-case-study-optimizing-a-transformer-1}
%%tab pytorch
import os
import re
from torch.utils.checkpoint import checkpoint
```

```{.python .input #fast-transformer-case-study-optimizing-a-transformer-2}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # fp32 products on tf32 cores
# Detach PyTorch's profiler from the GPU when a profile ends; without this,
# every kernel launch after the first profile stays about 30% slower
os.environ['TEARDOWN_CUPTI'] = '1'
```

## 实验设置（Experimental Setup）
:label:`subsec_ft-subject`

本节里的每一次改动都用同一种测量来评判，因此模型、数据和吞吐量（throughput）基准（benchmark）从头到尾保持不变。

### 模型与数据（Model and Data）

我们训练 `d2l.GPT`（:numref:`sec_gpt`）：六个预归一化（pre-norm）块，每块八个注意力头，旋转位置嵌入（rotary position embedding），RMSNorm，SwiGLU，以及与输出层绑在一起的输入嵌入。数据是 WikiText-103 的 128 字节窗口，在 256 字节的词表上按随机偏移抽取（`d2l.WikiText103`，:numref:`sec_test_models`）。

我们把宽度从 256 加倍到 512，使矩阵乘舒适地落在计算受限（compute-bound）区间（:numref:`sec_perf_model`）。把一个 $n \times d$ 的激活矩阵乘上一个 $d \times d'$ 的权重矩阵，做 $2ndd'$ 次浮点运算，并搬动 $b(nd + dd' + nd')$ 字节（每个元素 $b$ 字节）。对 $n = 8{,}192$ 个词元、宽度 $d = 512$，块内投影在 tf32 下达到 $125\text{--}185\text{ FLOP/byte}$（$b = 4$），在 bf16 下达到 $250\text{--}370\text{ FLOP/byte}$（$b = 2$），远高于 RTX 4090 的脊点（ridge point）（tf32 为 $82\text{ FLOP/byte}$，bf16 为 $164\text{ FLOP/byte}$）。因此更快的数制会直接缩短这些乘积。宽度 256 时它们跨在脊点两侧（练习 :exref:`ex_ft-width`）。

270 MB 的训练语料作为一块平坦的字节数组放得进 GPU 显存。下一个单元把它放到 GPU 上，定义 `windows`，以便在设备上直接抽取小批量（minibatch）、不经主机传输，并建起模型。

```{.python .input #fast-transformer-the-subject-1}
%%tab pytorch
device = d2l.try_gpu()
data = d2l.WikiText103(batch_size=64, num_steps=128)
corpus = torch.tensor(data.train, device=device)  # One byte per token

def windows(corpus, batch_size, num_steps=128):  #@save
    """Endless minibatches of windows at random offsets, each position with
    the next byte as its target."""
    offsets = torch.arange(num_steps + 1, device=corpus.device)
    while True:
        starts = torch.randint(len(corpus) - num_steps, (batch_size, 1),
                               device=corpus.device)
        W = corpus[starts + offsets].long()
        yield W[:, :-1], W[:, 1:]

model = d2l.GPT(len(data.vocab), num_hiddens=512).to(device)
num_params = d2l.num_params(model)
print(f'{num_params / 1e6:.1f}M parameters, '
      f'{len(corpus) / 1e6:.0f}M training bytes on the GPU')
```

```{.python .input #fast-transformer-the-subject-1}
%%tab jax
data = d2l.WikiText103(batch_size=64, num_steps=128)
corpus = jnp.asarray(data.train)  # One byte per token

def windows(corpus, batch_size, num_steps=128, *, sharding=None):  #@save
    """Endless minibatches of windows at random offsets, each position with
    the next byte as its target; `sharding` spreads them over devices."""
    offsets = jnp.arange(num_steps + 1)
    while True:
        starts = jax.random.randint(d2l.get_key(), (batch_size, 1), 0,
                                    len(corpus) - num_steps)
        if sharding is not None:
            starts = jax.device_put(starts, sharding)
        W = corpus[starts + offsets].astype(jnp.int32)
        yield W[:, :-1], W[:, 1:]

model = d2l.GPT(len(data.vocab), num_hiddens=512,
                rngs=nnx.Rngs(d2l.get_key()))
num_params = d2l.num_params(model)
print(f'{num_params / 1e6:.1f}M parameters, '
      f'{len(corpus) / 1e6:.0f}M training bytes on the GPU')
```

按每参数 16 字节（权重、梯度，以及 Adam 的两个矩），1,900 万参数的训练状态只占 $0.3\text{ GiB}$，既不需要梯度累积（gradient accumulation），也不需要分片（sharding）（:numref:`sec_memory_precision`，:numref:`sec_sharding`）。把语料留在 GPU 上，也把训练步与输入流水线隔开（:numref:`sec_hardware`）。

### 吞吐量的测量（Throughput Measurement）

我们以每秒词元数测量端到端（end-to-end）的训练吞吐量，计入小批量抽样、前向传播与反向传播，以及优化器（optimizer）更新：

| 设置 | 取值 |
|:--|:--|
| 硬件 | 4 块 RTX 4090 中的 1 块（数据并行时用 2 块和 4 块） |
| 模型 | `d2l.GPT`：6 个块，宽度 512，8 个头，字节词表，上下文 128 |
| 数据 | 每一步在 GPU 上抽取的 WikiText-103 随机 128 字节窗口 |
| 优化器 | AdamW（$\text{lr} = 10^{-3}$，权重衰减（weight decay）$0.01$） |
| 精度 | fp32，矩阵乘用 tf32，直到引入 bf16 |
| 计时 | `d2l.Benchmark`：20 步预热，然后在设备同步之间取 3 个窗口、每窗 50 步 |
| 结果 | 3 个窗口上词元/秒的中位数、相对上一个保留配置的比值，以及窗口的相对散布 |

`tokens_per_second` 经 `d2l.Benchmark`（:numref:`sec_perf_model`）施加这些规则。`record` 存下每一项结果，并打印它相对上一个保留配置的加速比（speedup），以及三个测量窗口上的相对散布（$\text{range} / \text{median}$）。以 `kept=False` 传入的配置作为分支存放，其后的配置不在它们之上继续搭建。

```{.python .input #fast-transformer-the-subject-2}
%%tab pytorch, jax
def tokens_per_second(step, batches, warmup=20, repeats=50, num_windows=3):
    """Median training throughput of `step` on minibatches drawn from
    `batches`, over `num_windows` timed windows of `repeats` steps each, and
    the spread of the windows (largest minus smallest) relative to it."""
    X, _ = next(batches)
    speeds = [math.prod(X.shape) / d2l.Benchmark(
                  lambda: step(*next(batches)), warmup if i == 0 else 0,
                  repeats).time for i in range(num_windows)]
    return np.median(speeds), np.ptp(speeds) / np.median(speeds)

results, branches = {}, {}
def record(name, measured, kept=True):
    """Store a measured throughput and print it with its ratio to the last
    kept configuration and the spread of its windows; a configuration that
    is not kept is stored in `branches`."""
    speed, spread = measured
    previous = list(results.values())[-1] if results else speed
    (results if kept else branches)[name] = speed
    print(f'{name}: {speed:,.0f} tokens/s ({speed / previous:.2f}x), '
          f'windows within {spread:.1%}')
```

主机工作量可观的步对后台的主机活动敏感，窗口散布比编译过的或捕获成图的步更宽。因为逐日的主机负载比单次运行里连续窗口的起伏更大，我们把加速比读到一位小数，并且只在性能分析预测得到时，才相信几个百分点的小收益。

## 单块 GPU（A Single GPU）
:label:`subsec_ft-rungs`

我们先在单块 GPU 上优化训练步，一次改一处，从 :numref:`sec_gpt` 的基线实现出发。

### 基线（Baseline）
:label:`subsec_ft-baseline`

基线是 :numref:`sec_gpt` 里标准的、带 AdamW 的训练步：前向传播、交叉熵（cross-entropy）损失、反向传播，以及参数更新。

:begin_tab:`pytorch`
这一步即时（eager）运行：Python 和自动微分（autograd）把每一次前向与反向运算都作为单独的计算核启动（kernel launch）派发出去，而 AdamW（`fused=True`）用少数几个融合的计算核更新全部参数和矩。`make_step` 把训练步包起来；它的 `forward` 和 `bf16` 参数供后面各小节里的改动使用。
:end_tab:

:begin_tab:`jax`
`train_step` 用 `nnx.jit` 编译，做法与 `d2l.train_steps`（:numref:`sec_test_models`）相同。它以模型和优化器为参数，并从 fp32 的对数几率（logit）计算交叉熵损失。
:end_tab:

```{.python .input #fast-transformer-rung-0-baseline-profiled}
%%tab pytorch
def make_step(model, forward=None, bf16=False, warmup=0):  #@save
    """An AdamW training step of `model` on a minibatch (X, Y); `forward`
    replaces the model's forward pass, `bf16` turns on autocast, and a
    `warmup` > 0 raises the learning rate linearly to 1e-3 over as many
    steps."""
    forward = model if forward is None else forward
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3,
                                  weight_decay=0.01, fused=True)
    if warmup:
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lambda i: min(1, (i + 1) / warmup))
    def step(X, Y):
        with torch.autocast('cuda', torch.bfloat16, enabled=bf16):
            loss = F.cross_entropy(forward(X).flatten(0, 1), Y.flatten())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        if warmup:
            schedule.step()
        return loss
    return step

step = make_step(model)
record('baseline', tokens_per_second(step, windows(corpus, 64)))
```

```{.python .input #fast-transformer-rung-0-baseline-profiled}
%%tab jax
def train_step(model, optimizer, X, Y):
    """Loss, gradients, and AdamW update for one minibatch."""
    def loss_fn(model):
        logits = model(X).astype(jnp.float32)
        return optax.softmax_cross_entropy_with_integer_labels(
            logits, Y).mean()
    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss

adamw = optax.adamw(1e-3, weight_decay=0.01)
optimizer = nnx.Optimizer(model, adamw, wrt=nnx.Param)
jit_step = nnx.jit(train_step)
step = lambda X, Y: jit_step(model, optimizer, X, Y)
record('baseline', tokens_per_second(step, windows(corpus, 64)))
```

正如预期，基线的窗口散布大约是后来那些配置的十倍，因为每一步都有主机工作。要看这一步把时间花在哪里，`profile` 用 `d2l.kernel_times` 记录五步，用 `d2l.show_profile`（:numref:`subsec_perf-profiler`）显示拆分（设备计算核的总时间对墙钟（wall-clock）步时间、矩阵乘所占的份额，含融合的注意力计算核，以及最耗时的计算核），并把这份性能分析存下来，供最后的记账使用。

```{.python .input #fast-transformer-the-baseline-2}
%%tab pytorch, jax
profiles = {}
def profile(step, batches):
    """Kernel profile of `step`, the configuration recorded last, on
    minibatches drawn from `batches`: printed against the throughput that
    `record` measured, and stored in `profiles` under the same name."""
    name, speed = list(results.items())[-1]
    X, _ = next(batches)
    kernels = d2l.kernel_times(lambda: step(*next(batches)), steps=5)
    d2l.show_profile(kernels, 1e3 * math.prod(X.shape) / speed, rows=4)
    profiles[name] = kernels

profile(step, windows(corpus, 64))
```

设备几乎在整步里都在跑计算核，矩阵乘约占三分之二的时间。因为主机大体跟得上，这一步的瓶颈是设备上的工作。

:begin_tab:`pytorch`
矩阵乘之外剩下的三分之一，碎在许多短计算核上（SwiGLU、旋转嵌入、残差相加，以及 RMSNorm），每一个都读写设备显存，因而受内存带宽（memory bandwidth）限制（:numref:`subsec_comp-fusion`）。
:end_tab:

:begin_tab:`jax`
因为 `nnx.jit` 编译了整个一步，XLA 已经把逐元素（elementwise）运算融合进周围的计算核。矩阵乘之外那三分之一的设备时间花在这些融合的计算核上，它们仍然受自己搬动的字节数限制。
:end_tab:

### 主机开销与小计算核（Host Overhead and Small Kernels）

两种补救都对准矩阵乘之外的时间，而性能分析给每一种能拿到的收益封顶。这个上界是*阿姆达尔定律*（Amdahl's law）:cite:`Amdahl.1967`：若一项改动把一步里占 $f$ 的那一部分加速 $s$ 倍，整步的加速是 $1/(1 - f + f/s)$，并且不超过 $1/(1 - f)$，无论 $s$ 多大。用到这两种补救上：

1. *减少主机开销*对准设备等待主机的那些空闲间隙（:numref:`sec_perf_model`）；它的加速比被这一步的空闲比例封顶。
2. *计算核融合*（kernel fusion）把一串带宽受限（bandwidth-bound）的逐元素计算核合并起来，使中间数组留在片上；它的加速比被非矩阵乘的设备时间封顶。

:begin_tab:`pytorch`
我们的基线处于第二种情形：GPU 在这一步里只空闲几个百分点，而非矩阵乘的计算核用掉 $8.8\text{ ms}$，出在 $24.5\text{ ms}$ 的设备时间里。即便编译去掉了全部非矩阵乘计算核和空闲间隙，这一步也只会缩到矩阵乘的 $15.6\text{ ms}$——最多 $1.6\times$ 的加速。`torch.compile`（:numref:`sec_compilation`）把前向传播和反向传播里的逐元素运算融合起来，同时留下矩阵乘和融合的优化器更新不动。传入 `mode='reduce-overhead'` 和 `dynamic=False` 还会捕获形状固定的 CUDA 图（CUDA graph）（:numref:`subsec_comp-overhead`），现在就去掉那几个百分点的主机空闲，并防止后面设备执行变短时主机派发变成瓶颈。我们先验证编译后的模型与即时执行的对数几率相符。
:end_tab:

:begin_tab:`jax`
我们的这一步已经被 XLA 融合，GPU 只在这一步的 2% 里等待，因此现在减少主机工作最多只能拿到 2%。我们还是把它去掉，因为它是每步固定的代价，一旦后面的优化缩短了设备执行，它就会露出来。每一次调用，`nnx.jit` 都要遍历 Python 的模型和优化器对象，以取出并更新它们的数组。下面我们在一个空函数上给这种遍历开销做基准：用普通的 `nnx.jit`、`nnx.jit(..., graph=False)`（树模式），以及 `nnx.jit_partial(..., graph=False)`（它把模型和优化器状态绑定一次，于是每步只传入小批量）。
:end_tab:

```{.python .input #fast-transformer-rungs-each-one-measured-1}
%%tab pytorch
compiled = torch.compile(model, dynamic=False, mode='reduce-overhead')
X, _ = next(windows(corpus, 64))
high = model(X)
error = ((compiled(X) - high).norm() / high.norm()).item()
print(f'relative difference of the compiled logits: {error:.1e}')
assert error < 1e-4
step = make_step(model, compiled)
record('+ compile', tokens_per_second(step, windows(corpus, 64)))
```

```{.python .input #fast-transformer-rungs-each-one-measured-1}
%%tab jax
print(f'{len(jax.tree.leaves(nnx.state((model, optimizer))))} arrays in '
      'the model and the optimizer')
noop = lambda model, optimizer: None
walk, tree = nnx.jit(noop), nnx.jit(noop, graph=False)
bound = nnx.jit_partial(noop, model, optimizer, graph=False)
for name, call in (('nnx.jit', lambda: walk(model, optimizer)),
                   ('nnx.jit, graph=False', lambda: tree(model, optimizer)),
                   ('nnx.jit_partial', bound)):
    seconds = d2l.Benchmark(call, repeats=100).time
    print(f'{name}: {1e3 * seconds:.2f} ms per call that does nothing')
```

:begin_tab:`pytorch`
编译后的对数几率相符到四位有效数字（微小的差别来自融合计算核内部重排过的 fp32 舍入，又被 tf32 矩阵乘放大）。吞吐量上升超过 10%，稳稳落在 $1.6\times$ 的上界之内。
:end_tab:

:begin_tab:`jax`
经 `nnx.jit` 的一次空调用要花将近 $9\text{ ms}$ 的主机时间，超过这一步设备时间的三分之一。这份代价只有在主机一直领先于设备时才被藏住；改成树遍历就去掉了其中的大部分，再用 `nnx.jit_partial` 绑定则几乎去掉其余全部。接下来我们验证 `nnx.jit_partial` 产生的损失和权重更新与 `nnx.jit` 完全相同。
:end_tab:

```{.python .input #fast-transformer-host-overhead-1}
%%tab jax
twin = nnx.clone((model, optimizer))  # Equal states for the check
step = nnx.jit_partial(train_step, model, optimizer, graph=False)
X, Y = next(windows(corpus, 64))
loss, twin_loss = step(X, Y), jit_step(*twin, X, Y)
gaps = jax.tree.map(lambda a, b: jnp.abs(a - b).max(),
                    nnx.state(model, nnx.Param), nnx.state(twin[0], nnx.Param))
gap = max(float(g) for g in jax.tree.leaves(gaps))
print(f'losses {loss:.4f} and {twin_loss:.4f}, largest difference of the '
      f'updated weights {gap:.1e}')
assert gap < 1e-6
record('+ jit_partial', tokens_per_second(step, windows(corpus, 64)))
```

:begin_tab:`jax`
更新后的权重完全一致，吞吐量上升约 1%，落在 2% 的上界和基线的噪声散布之内。
:end_tab:

第二份性能分析显示这一步变成了什么样：

```{.python .input #fast-transformer-rungs-each-one-measured-5}
%%tab pytorch, jax
profile(step, windows(corpus, 64))
```

设备在几乎整步里仍然忙碌，矩阵乘现在占设备时间的大约三分之二或更多。

:begin_tab:`pytorch`
每步的设备时间从 $24.5\text{ ms}$ 降到 $22.3\text{ ms}$，计算核之间的间隙消失了：Inductor 的融合削掉 $2.2\text{ ms}$（非矩阵乘时间的四分之一），而 CUDA 图的重放合上了大约 $1\text{ ms}$ 的主机启动间隙。
:end_tab:

:begin_tab:`jax`
设备计算核的时间没有变化，因为 `nnx.jit_partial` 只减少了主机一侧的派发开销。
:end_tab:

### 降低精度（Reduced Precision）
:label:`subsec_ft-precision`

GPU 已经忙碌，矩阵乘又占着设备时间的大头，下一步就是加快矩阵乘。从 tf32 换到 bf16，把 RTX 4090 张量核心的峰值吞吐量加倍到 $165\text{ TFLOP/s}$，并把 bf16 激活的显存占用减半（:numref:`sec_memory_precision`）。若矩阵乘占这一步的 $f \in [2/3, 0.7]$，并且只有它们的速度加倍，这一步就缩到原来时间的 $1 - f/2$——加速大约 $1.5\times$（若非矩阵乘的计算核也只搬一半的字节，则升向 $2\times$）。

我们采用 :numref:`subsec_mp-mixed` 的混合精度（mixed precision）做法：矩阵乘（含注意力）和中间的逐元素运算跑在 bf16，而主权重（master weight）、梯度、Adam 的矩、归一化、损失和残差流（residual stream）保持 fp32（残差流保持 fp32，是为了避免小的块更新在 bf16 的 8 位尾数（significand）里被舍入掉）。因为 bf16 的指数范围与 fp32 相同，不需要损失缩放（loss scaling）。计时之前，我们验证 bf16 的前向传播与 fp32 对数几率的相符程度落在 bf16 精度以内（约 1%）。

:begin_tab:`pytorch`
`torch.autocast` 按运算施加混合精度（:numref:`sec_numerics`），把矩阵乘和注意力的输入转换成 bf16，同时把嵌入、归一化、残差流和损失的 softmax 留在 fp32。
:end_tab:

:begin_tab:`jax`
`d2l.to_bf16`（:numref:`subsec_mp-mixed`）在线性层上设置 `dtype=jnp.bfloat16`，而 `param_dtype` 以及其余所有层（嵌入、归一化，以及绑在一起的输出投影）保持 fp32。
:end_tab:

```{.python .input #fast-transformer-rungs-each-one-measured-2}
%%tab pytorch
X, _ = next(windows(corpus, 64))
with torch.autocast('cuda', torch.bfloat16):
    low = compiled(X).float()
high = compiled(X)
error = ((low - high).norm() / high.norm()).item()
print(f'relative difference of the bf16 logits: {error:.1e}')
assert error < 0.01
step = make_step(model, compiled, bf16=True)
record('+ bf16', tokens_per_second(step, windows(corpus, 64)))
```

```{.python .input #fast-transformer-rungs-each-one-measured-2}
%%tab jax
xla16 = d2l.GPT(len(data.vocab), num_hiddens=512,
                rngs=nnx.Rngs(d2l.get_key()))
nnx.update(xla16, nnx.state(model, nnx.Param))  # The same weights
d2l.to_bf16(xla16)
X, _ = next(windows(corpus, 64))
high = model(X)
error = float(jnp.linalg.norm(xla16(X) - high) / jnp.linalg.norm(high))
print(f'relative difference of the bf16 logits: {error:.1e}')
assert error < 0.01
step = nnx.jit_partial(train_step, xla16,
                       nnx.Optimizer(xla16, adamw, wrt=nnx.Param), graph=False)
record('+ bf16', tokens_per_second(step, windows(corpus, 64)))
```

bf16 的对数几率与 fp32 相符到 1% 以内。

:begin_tab:`pytorch`
吞吐量上升约 $1.75\times$——超过只把 71% 的矩阵乘份额减半所预测的 $1.55\times$，因为 bf16 的通用矩阵乘（general matrix multiply, GEMM）利用率高于 tf32，而且中间的融合计算核搬动的是 2 字节的 bf16 激活，而不是 4 字节的浮点数。注意 `F.scaled_dot_product_attention` 从基线起就已经在用融合的 FlashAttention 计算核。
:end_tab:

:begin_tab:`jax`
吞吐量上升 $1.45\times$，刚好低于只把 65% 的矩阵乘份额减半所预测的 $1.48\times$，说明非矩阵乘的计算核没有变快。一个原因是注意力：默认情况下，`jax.nn.dot_product_attention` 用的是 XLA 的实现，它会在设备显存里物化完整的注意力矩阵（:numref:`sec_attention-at-scale`）。既然激活已经是 16 位精度，我们可以换成 cuDNN 的融合 FlashAttention 计算核（`implementation='cudnn'`），它把注意力分数留在片上。
:end_tab:

```{.python .input #fast-transformer-rungs-each-one-measured-9}
%%tab jax
class FusedGPT(d2l.GPT):
    """d2l.GPT with cuDNN's fused attention."""
    class CausalAttention(d2l.GPT.CausalAttention):
        @staticmethod
        def attend(q, k, v):  # cuDNN takes 16-bit inputs only
            return jax.nn.dot_product_attention(q, k, v, is_causal=True,
                                                implementation='cudnn')
```

:begin_tab:`jax`
我们实例化 `model16`，它来自 `FusedGPT`，用的是转换成 bf16 的同一组参数，验证它的对数几率仍与 fp32 参照 `high` 相符到 1% 以内，并对训练步做基准：
:end_tab:

```{.python .input #fast-transformer-fused-attention}
%%tab jax
model16 = FusedGPT(len(data.vocab), num_hiddens=512,
                   rngs=nnx.Rngs(d2l.get_key()))
nnx.update(model16, nnx.state(model, nnx.Param))  # The same weights
d2l.to_bf16(model16)
error = float(jnp.linalg.norm(model16(X) - high) / jnp.linalg.norm(high))
print(f'relative difference of the bf16 logits: {error:.1e}')
assert error < 0.01
step = nnx.jit_partial(train_step, model16,
                       nnx.Optimizer(model16, adamw, wrt=nnx.Param),
                       graph=False)
record('+ fused attention', tokens_per_second(step, windows(corpus, 64)))
```

:begin_tab:`jax`
换成 cuDNN 的融合注意力后，吞吐量再提高三分之一，同时保持 1% 的对数几率相符，使 bf16 加融合注意力合在一起的加速比接近 $2\times$。
:end_tab:

### 更大的小批量（Larger Minibatches）

增大小批量，把每步固定的代价分摊到更多词元上。因为设备在整步里已经忙碌，只有随参数个数而不是随词元个数缩放的那部分设备工作才能被分摊：

- AdamW 读入权重、梯度和两个矩，并写出权重和两个矩（fp32 下 $28\text{ bytes/param}$）。
- 混合精度在前向传播里把 fp32 主权重转换成 bf16，在反向传播里把 bf16 的权重梯度转换回 fp32（$12\text{ bytes/param}$）。

合在一起，它们搬动 $40\text{ bytes/param}$，即 $0.76\text{ GB/step}$。在 $1.0\text{ TB/s}$ 的内存带宽下，这份固定工作大约要 $0.75\text{ ms}$——大约是 $1/16$，相对于批量大小为 64 时那一步 $12\text{--}13\text{ ms}$ 的 bf16 步。把小批量从 64 个窗口增大 $8\times$ 到 512 个窗口（$65{,}536$ 个词元），分摊掉这份固定代价的 $7/8$，预测吞吐量大约提高 5%。

即便单 GPU 上这点收益不大，也值得做，因为只有当每块 GPU 的步时间远长于梯度全归约（allreduce）时，数据并行（data parallelism）才缩得好（:numref:`subsec_ft-dp`）。不过要记住，批量大小一旦超过临界批量大小（critical batch size），更大的批量会降低样本效率（sample efficiency）（:numref:`sec_batch_size`，练习 :exref:`ex_ft-target`）。因为激活显存随批量大小线性增长，我们还记录权重和优化器状态之外的峰值显存（:numref:`subsec_mp-measuring`）。

```{.python .input #fast-transformer-rungs-each-one-measured-3}
%%tab pytorch
torch.cuda.reset_peak_memory_stats()
start = torch.cuda.memory_allocated()
record('+ batch 512', tokens_per_second(step, windows(corpus, 512)))
memory = (torch.cuda.max_memory_allocated() - start) / 2**30
print(f'memory beyond weights and optimizer state: {memory:.1f} GiB')
```

```{.python .input #fast-transformer-rungs-each-one-measured-3}
%%tab jax
batches = windows(corpus, 512)
plan = step.lower(*next(batches)).compile().memory_analysis()
record('+ batch 512', tokens_per_second(step, batches))
memory = plan.temp_size_in_bytes / 2**30
print(f'memory beyond weights and optimizer state: {memory:.1f} GiB')
```

在批量大小 512 时，激活显存大约用掉这块 GPU $24\text{ GiB}$ 的三分之一，吞吐量提高几个百分点（练习 :exref:`ex_ft-fixed` 把每步固定的代价和每词元的代价在各个批量大小上分开）。第三份性能分析给出批量大小 512 时的拆分：

```{.python .input #fast-transformer-larger-minibatches-1}
%%tab pytorch, jax
profile(step, windows(corpus, 512))
```

设备在整步里都忙碌：矩阵乘（含融合的注意力）刚好不到 60% 的时间，而 RMSNorm、SwiGLU、旋转嵌入以及 fp32/bf16 转换这些融合的、带宽受限的计算核占掉其余时间。

### 激活检查点（Activation Checkpointing）

激活检查点（activation checkpointing）（:numref:`subsec_mp-checkpointing`）靠只在前向传播里保存每个块的输入、在反向传播里重算它的内部激活来省显存。因为批量大小 512 只用了 GPU 显存的三分之一，这里并不需要检查点，它只会把这一步拖慢。我们可以用两种办法预测这个变慢：

1. *按浮点运算次数*：重算前向传播，把每词元、每块的算术从 $6$ 提高到 $8\text{ FLOPs/param}$，预测保留无检查点吞吐量的 $6/8 = 0.75$。
2. *按给前向传播计时*：下面我们给批量大小 512 上一次独立的前向传播 $t_{\text{fwd}}$ 计时，并计算 $1 / (1 + t_{\text{fwd}} / t_{\text{step}})$。

```{.python .input #fast-transformer-activation-checkpointing-1}
%%tab pytorch
X512, _ = next(windows(corpus, 512))  # One minibatch of the last step
with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
    t_forward = d2l.Benchmark(lambda: compiled(X512)).time
```

```{.python .input #fast-transformer-activation-checkpointing-1}
%%tab jax
X512, _ = next(windows(corpus, 512))  # One minibatch of the last step
forward = nnx.jit_partial(lambda model, X: model(X), model16, graph=False)
t_forward = d2l.Benchmark(lambda: forward(X512)).time
```

把 `t_forward` 与批量大小 512 时整步的时长 `t_step` 比较，就预测出每个块的前向传播都被重复一次时，吞吐量还留下的那一份 `1 / (1 + t_forward / t_step)`：

```{.python .input #fast-transformer-activation-checkpointing-2}
%%tab pytorch, jax
t_step = 512 * 128 / results['+ batch 512']  # Seconds per step
print(f'forward pass {1e3 * t_forward:.1f} ms of a {1e3 * t_step:.1f} ms '
      f'step: repeating it keeps at least {1 / (1 + t_forward / t_step):.2f} '
      f'of the throughput')
```

两种估计一致：前向传播大约占这一步的三分之一，因此重复它应当至少留下四分之三的吞吐量（还要略多一点，因为嵌入和输出投影没有做检查点）。现在我们把每个块包进 `Checkpointed`，验证对数几率相等，并同时测量吞吐量（`kept=False`）和激活显存。

:begin_tab:`pytorch`
`Checkpointed` 调用 `torch.utils.checkpoint.checkpoint`。
:end_tab:

:begin_tab:`jax`
`Checkpointed` 调用 `nnx.remat`。
:end_tab:

```{.python .input #fast-transformer-rungs-each-one-measured-4}
%%tab pytorch
class Checkpointed(nn.Module):
    """A module that keeps only its input for the backward pass."""
    def __init__(self, module):
        super().__init__()
        self.module = module

    def forward(self, X, **kwargs):
        return checkpoint(self.module, X, use_reentrant=False, **kwargs)

remat = d2l.GPT(len(data.vocab), num_hiddens=512).to(device)
remat.load_state_dict(model.state_dict())
remat.blks = nn.ModuleList(Checkpointed(blk) for blk in remat.blks)
assert torch.allclose(remat(X), model(X), atol=1e-6)
step = make_step(remat, torch.compile(remat, dynamic=False,
                                      mode='reduce-overhead'), bf16=True)
with torch.no_grad(), torch.autocast('cuda', torch.bfloat16):
    forward = d2l.kernel_times(lambda: compiled(X512), steps=5)  # Alone
torch.cuda.reset_peak_memory_stats()
start = torch.cuda.memory_allocated()
batches = windows(corpus, 512)
record('+ checkpointing', tokens_per_second(step, batches), kept=False)
memory = (torch.cuda.max_memory_allocated() - start) / 2**30
print(f'memory beyond weights and optimizer state: {memory:.1f} GiB')

def split(kernels):
    """Device ms per step of the matrix products and of all other kernels."""
    products = sum(ms for name, ms in kernels.items()
                   if re.search(d2l.PRODUCT_KERNELS, name, re.I))
    return np.array([products, sum(kernels.values()) - products])

alone = split(forward)
added = (split(d2l.kernel_times(lambda: step(*next(batches)), steps=5))
         - split(profiles['+ batch 512']))
print(f'forward pass alone:  products {alone[0]:4.1f} ms, other kernels '
      f'{alone[1]:4.1f} ms\nadded to the step:   products {added[0]:4.1f} ms, '
      f'other kernels {added[1]:4.1f} ms')
```

```{.python .input #fast-transformer-rungs-each-one-measured-4}
%%tab jax
class Checkpointed(nnx.Module):
    """A module that keeps only its input for the backward pass."""
    def __init__(self, module):
        self.module = module

    def __call__(self, X, **kwargs):
        return nnx.remat(lambda module, X, kwargs: module(X, **kwargs))(
            self.module, X, kwargs)

remat = FusedGPT(len(data.vocab), num_hiddens=512,
                 rngs=nnx.Rngs(d2l.get_key()))
nnx.update(remat, nnx.state(model16, nnx.Param))
remat.blks = nnx.List(Checkpointed(blk) for blk in remat.blks)
d2l.to_bf16(remat)
assert jnp.allclose(remat(X), model16(X), atol=1e-6)
optimizer = nnx.Optimizer(remat, adamw, wrt=nnx.Param)
step = nnx.jit_partial(train_step, remat, optimizer, graph=False)
batches = windows(corpus, 512)
plan = step.lower(*next(batches)).compile().memory_analysis()
record('+ checkpointing', tokens_per_second(step, batches), kept=False)
memory = plan.temp_size_in_bytes / 2**30
print(f'memory beyond weights and optimizer state: {memory:.1f} GiB')
```

检查点把激活显存大约砍掉三分之二，同时留下的吞吐量比独立前向传播的计时所预测的更多。

:begin_tab:`pytorch`
吞吐量降到 $0.85\times$（高于 $0.77\times$ 的下界）。正如计算核的拆分所显示的，重算块内的矩阵乘多出 $14\text{ ms}$（接近全部前向乘积的 $17\text{ ms}$，含输出投影），而重算非矩阵乘的计算核只多出 $3\text{ ms}$，而不是 $13\text{ ms}$：Inductor 把重算的逐元素运算直接融合进消费它们的反向计算核，使它们的重算在访存量上几乎免费。
:end_tab:

:begin_tab:`jax`
吞吐量降到 $0.79\times$（高于 $0.76\times$ 的下界），因为 XLA 同样把重算的逐元素工作融合进反向传播（练习 :exref:`ex_ft-remat`）。
:end_tab:

当模型或批量大小否则就会超出设备显存时，检查点是必需的；但这里显存充裕，所以后面的配置里我们不用它。

## 数据并行（Data Parallelism）
:label:`subsec_ft-dp`

我们最快的单 GPU 步让这台机器四块 RTX 4090 里的三块闲着。在跑到多块 GPU 上之前，我们用 :numref:`subsec_mg-accounting` 的代价模型预测数据并行的加速比。

### 预测的加速比（Predicted Speedup）

在数据并行里（:numref:`sec_multi_gpu`），$k$ 块 GPU 中的每一块持有模型的一份副本，在自己的小批量上计算梯度，并用一次大小为 $S$ 字节、分成 $c$ 个桶（bucket）的全归约把梯度加总：

$$
t_{\textrm{compute}}(B/k) + c\,\alpha +
\frac{2(k-1)}{k}\,S\,\beta_{\textrm{link}}.
$$

在我们这台没有对等访问（peer-to-peer）的 PCIe 机器上，GPU 传输经主机内存中转，总线带宽（bus bandwidth）大约 $2.4\text{ GB/s}$（:numref:`sec_multi_gpu_concise`），即 $\beta_{\textrm{link}} \approx 0.42\text{ ns/byte}$。在弱缩放（weak scaling）下（每块 GPU 的批量大小固定），每桶的延迟 $c\,\alpha$ 不到一毫秒，相对几十毫秒的步时间可以忽略，于是不重叠时的步时间简化为：

$$t_{\textrm{step}}(k) \approx t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k),$$
:eqlabel:`eq_ft-dp`

吞吐量的乘数是 $k\, t_{\textrm{step}}(1) / (t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k))$。加上第二块 GPU，只有当 $t_{\textrm{allreduce}}(2) < t_{\textrm{step}}(1)$ 时吞吐量才会增加。

对我们这个 1,900 万参数的 GPT，fp32 梯度占 $S = 76\text{ MB}$，于是两块 GPU 上 $t_{\textrm{allreduce}}(2) \approx S\beta_{\textrm{link}} \approx 31\text{ ms}$，四块 GPU 上 $t_{\textrm{allreduce}}(4) \approx 1.5\,S\beta_{\textrm{link}} \approx 47\text{ ms}$：

- *每块 GPU 批量 64 的编译后 fp32*（$t_{\textrm{step}}(1) \approx 22\text{ ms}$）：全归约比这一步本身还长。方程 :eqref:`eq_ft-dp` 预测 2 块 GPU 上会*变慢*（$\sim 0.85\times$），4 块 GPU 上只有 $\sim 1.3\times$。
- *每块 GPU 批量 512 的编译后 bf16*（$t_{\textrm{step}}(1) \approx 90\text{--}100\text{ ms}$）：这一步比全归约长得多，预测 2 块 GPU 上 $\sim 1.5\times$，4 块 GPU 上 $2.6\text{--}2.7\times$。

因为框架把梯度全归约的桶与反向传播重叠（:numref:`fig_ddp_overlap`），:eqref:`eq_ft-dp` 通常是加速比的一个下界，高出它的那一截量出有多少通信藏在了反向计算后面。它不是保证：NCCL 的拷贝计算核与反向传播争夺同一块 GPU（:numref:`subsec_mgp-scaling`），而这种争用（contention）可以把那一截吃掉。

### 测得的加速比（Measured Speedup）

`data_parallel(k, bf16, batch_size)` 在 $k$ 块 GPU 上测量训练吞吐量，并在同样的 GPU 上测量一个 $76\text{ MB}$ 梯度缓冲区的独立全归约时间。

:begin_tab:`pytorch`
`DistributedDataParallel` 经 `d2l.torchrun`（:numref:`sec_multi_gpu_concise`）做到每块 GPU 一个进程，把装进桶的全归约与反向传播重叠。它编译时不用 CUDA 图（设备执行已经长到足以藏住主机派发），并在同样的条件下给 $k = 1$ 做基准。
:end_tab:

:begin_tab:`jax`
JAX 从单一进程驱动全部 $k$ 块 GPU（:numref:`sec_multi_gpu_concise`），把模型、优化器和语料复制到一张 `Auto` 网格上，同时把每个 $k \times \text{batch\_size}$ 的小批量沿 `'data'` 分片。XLA 自动插入梯度全归约，并经由第一个单元里打开的延迟隐藏调度器，把它与反向传播重叠。
:end_tab:

```{.python .input #fast-transformer-rungs-each-one-measured-7}
%%tab pytorch
DDP_GPT = r'''
import json, sys, torch
from torch.nn.parallel import DistributedDataParallel as DDP
from d2l import torch as d2l

rank, k, device = d2l.init_distributed()
bf16, batch_size = sys.argv[1] == 'bf16', int(sys.argv[2])
torch.set_float32_matmul_precision('high')
torch._inductor.config.compile_threads = 1  # k processes compile at once
data = d2l.WikiText103(batch_size, 128)
corpus = torch.tensor(data.train, device=device)
model = DDP(d2l.GPT(len(data.vocab), num_hiddens=512).to(device))
step = d2l.make_step(model, torch.compile(model, dynamic=False), bf16)
batches = d2l.windows(corpus, batch_size)
seconds = d2l.Benchmark(lambda: step(*next(batches)), 20, 50).time
grads = torch.zeros(d2l.num_params(model), device=device)
allreduce = d2l.Benchmark(lambda: torch.distributed.all_reduce(grads),
                          repeats=10).time
if rank == 0:
    print(json.dumps({'speed': k * batch_size * 128 / seconds,
                      'allreduce': allreduce}))
torch.distributed.destroy_process_group()
'''

# The CUDA graphs of the compiled steps above hold memory on GPU 0, which
# the process of rank 0 needs: reset the compiler and return the memory
torch.compiler.reset()
torch.cuda.empty_cache()

def data_parallel(k, bf16, batch_size):
    """Tokens per second on k GPUs, and seconds per allreduce of all
    gradients."""
    r = d2l.torchrun(DDP_GPT, k, 'bf16' if bf16 else 'fp32', batch_size)[0]
    return r['speed'], r['allreduce']
```

```{.python .input #fast-transformer-rungs-each-one-measured-7}
%%tab jax
def data_parallel(k, bf16, batch_size):
    """Tokens per second on k GPUs, and seconds per allreduce of all
    gradients."""
    mesh = jax.make_mesh((k,), ('data',), devices=jax.devices()[:k],
                         # Auto: the compiler places intermediate results
                         axis_types=(jax.sharding.AxisType.Auto,))
    copy, split = NamedSharding(mesh, P()), NamedSharding(mesh, P('data'))
    net = (FusedGPT if bf16 else d2l.GPT)(len(data.vocab), num_hiddens=512,
                                          rngs=nnx.Rngs(d2l.get_key()))
    net = d2l.to_bf16(net) if bf16 else net
    optimizer = nnx.Optimizer(net, adamw, wrt=nnx.Param)
    nnx.update((net, optimizer),
               jax.device_put(nnx.state((net, optimizer)), copy))
    step = nnx.jit_partial(train_step, net, optimizer, graph=False)
    batches = windows(jax.device_put(corpus, copy), k * batch_size,
                      sharding=split)
    speed, _ = tokens_per_second(step, batches)
    grads = jnp.zeros((k, num_params), device=split)  # All gradients per GPU
    psum = jax.jit(jax.shard_map(lambda g: jax.lax.psum(g, 'data'),
                                 mesh=mesh, in_specs=P('data'),
                                 out_specs=P('data')))
    return speed, d2l.Benchmark(lambda: psum(grads), repeats=10).time
```

现在我们跑 `data_parallel`，既对短的 fp32 步（`batch_size=64`），也对长的 bf16 步（`batch_size=512`），跨 $k \in \{1, 2, 4\}$ 块 GPU，把不重叠的预测 :eqref:`eq_ft-dp` 与测得的加速比比较：

```{.python .input #fast-transformer-rungs-each-one-measured-8}
%%tab pytorch, jax
for bf16, batch_size in ((False, 64), (True, 512)):
    tokens = batch_size * 128  # Per GPU and step
    one, _ = data_parallel(1, bf16, batch_size)
    print(f'{"bf16" if bf16 else "fp32"}, batch {batch_size} per GPU: '
          f'{one:,.0f} tokens/s on one GPU')
    for k in (2, 4):
        if k <= d2l.num_gpus():
            speed, allreduce = data_parallel(k, bf16, batch_size)
            predicted = k * tokens / (tokens / one + allreduce)
            print(f'  {k} GPUs: allreduce {1e3 * allreduce:3.0f} ms, '
                  f'speedup predicted {predicted / one:.2f}x, '
                  f'measured {speed / one:.2f}x')
```

独立的全归约在 2 块 GPU 上要 $31\text{ ms}$，在 4 块 GPU 上要 $48\text{ ms}$，与我们的链路速率估计相差不到一毫秒。两个符号相反的预测都成立：批量 64 时，2 块 GPU 比 1 块 GPU 更慢，4 块 GPU 的收益不到 $1.5\times$；bf16、批量 512 时，4 块 GPU 达到大约 $3\times$ 的单 GPU 吞吐量（本节任何单项改动里最大的加速），通信重叠把测得的加速比推到了不重叠下界 :eqref:`eq_ft-dp` 之上。（在一台每个方向 $900\text{ GB/s}$ 的 NVLink 机器上，一次 $76\text{ MB}$ 的全归约只要零点几毫秒，即便在批量 64 时也接近线性缩放。）

## 结果（Results）
:label:`subsec_ft-waterfall`

现在我们把全部单 GPU 优化并排放在一起，验证最后一步仍然能把模型正常训练起来，并给它剩下的时间记账。

### 累积比较（Cumulative Comparison）

下面的表按顺序列出单 GPU 的配置。每一个 `step` 比值都相对它上面那一行测量，`total` 是相对基线的累积加速比，检查点作为一条未保留的分支出现在横线下面。`TFLOP/s` 按每个参数、每个词元 $6\text{ FLOPs}$ 把吞吐量换算成算术速率，`MFU` 再除以 RTX 4090 的 bf16 峰值 $165.2\text{ TFLOP/s}$（*模型浮点运算利用率*，model FLOPs utilization，:citet:`chowdhery2022palm`；练习 :exref:`ex_ft-mfu` 把注意力分数的浮点运算也加进去）。

```{.python .input #fast-transformer-the-waterfall}
%%tab pytorch, jax
flops = 6 * num_params  # Per token, without the attention scores
peak = {'tf32': 82.6e12, 'bf16': 165.2e12}  # FLOP/s of the RTX 4090
print(f'{"configuration":18}{"tokens/s":>10}{"step":>7}{"total":>7}'
      f'{"TFLOP/s":>9}{"MFU":>6}')
first = previous = next(iter(results.values()))
for name, speed in results.items():
    print(f'{name:18}{speed:10,.0f}{speed / previous:6.2f}x'
          f'{speed / first:6.2f}x{speed * flops / 1e12:9.1f}'
          f'{speed * flops / peak["bf16"]:6.0%}')
    previous = speed
print('-' * 57)
for name, speed in branches.items():  # Measured on top of the last row
    print(f'{name:18}{speed:10,.0f}{speed / previous:6.2f}x{"":7}'
          f'{speed * flops / 1e12:9.1f}{speed * flops / peak["bf16"]:6.0%}'
          '  (not kept)')
```

累积起来，单 GPU 的优化把训练吞吐量加倍，达到 RTX 4090 的 bf16 峰值的大约 50%。收益几乎全部来自加快矩阵乘（bf16）和减少它们周围的访存量（计算核融合），而去掉主机开销和增大小批量各自只贡献几个百分点，正如性能分析所预测的。

注意每一个加速比都取决于它在这个序列里的位置（练习 :exref:`ex_ft-order`），也取决于硬件的平衡：在更快的 GPU 上（或者模型更小时），设备执行更短，去掉主机派发就重要得多。

### 训练核对（Training Check）

如果一项优化悄悄弄坏了训练，更高的吞吐量就毫无用处。我们用两个初始化完全相同的模型来验证正确性（一个用基线步，一个用最终的、编译后的 bf16 步），在同样的 200 个、各含 512 个窗口的小批量上训练（$\sim 13\text{M}$ 个词元），并用 50 步线性的学习率（learning rate）预热，以免 AdamW 的损失在后期尖峰（:numref:`sec_gpt`）。我们检查两个模型在最后 20 步的平均损失上，以及在验证（validation）损失上（`d2l.lm_perplexity`，:numref:`sec_test_models`），都相符到 $0.15\text{ nats/byte}$ 以内，并且都胜过 :numref:`sec_gpt` 里 $2.45\text{ nats/byte}$ 的二元语法（bigram）基线。

```{.python .input #fast-transformer-the-waterfall-1}
%%tab pytorch
learner = d2l.GPT(len(data.vocab), num_hiddens=512).to(device)
reference = d2l.GPT(len(data.vocab), num_hiddens=512).to(device)
reference.load_state_dict(learner.state_dict())  # One initialization
steps = {'baseline': make_step(reference, warmup=50),
         'final': make_step(learner, torch.compile(
             learner, dynamic=False, mode='reduce-overhead'), bf16=True,
             warmup=50)}
batches = windows(corpus, 512)
minibatches = [next(batches) for _ in range(200)]  # The same for both
losses = {name: torch.stack([step(X, Y).detach()
                             for X, Y in minibatches]).tolist()
          for name, step in steps.items()}
validation = {name: math.log(d2l.lm_perplexity(net, data.val_dataloader()))
              for name, net in (('baseline', reference), ('final', learner))}
```

```{.python .input #fast-transformer-the-waterfall-1}
%%tab jax
learner = d2l.to_bf16(FusedGPT(len(data.vocab), num_hiddens=512,
                               rngs=nnx.Rngs(d2l.get_key())))
reference = d2l.GPT(len(data.vocab), num_hiddens=512,
                    rngs=nnx.Rngs(d2l.get_key()))
nnx.update(reference, nnx.state(learner, nnx.Param))  # One initialization
# The learning rate rises linearly to 1e-3 over the first 50 steps
warm = optax.adamw(optax.linear_schedule(1e-3 / 50, 1e-3, 49),
                   weight_decay=0.01)
reference_optimizer = nnx.Optimizer(reference, warm, wrt=nnx.Param)
steps = {'baseline': lambda X, Y: jit_step(reference, reference_optimizer,
                                           X, Y),
         'final': nnx.jit_partial(train_step, learner, nnx.Optimizer(
             learner, warm, wrt=nnx.Param), graph=False)}
batches = windows(corpus, 512)
minibatches = [next(batches) for _ in range(200)]  # The same for both
losses = {name: jnp.stack([step(X, Y) for X, Y in minibatches]).tolist()
          for name, step in steps.items()}
validation = {name: math.log(d2l.lm_perplexity(net, data.val_dataloader()))
              for name, net in (('baseline', reference), ('final', learner))}
```

现在我们比较第 1、50、100 和 200 步的训练损失轨迹，以及最后 20 步的均值（`late`）和验证对数困惑度（log-perplexity）（`validation`），并断言两次运行都胜过 $2.45\text{ nats/byte}$ 的二元语法阈值，且相符到 $0.15\text{ nats/byte}$ 以内：

```{.python .input #fast-transformer-training-check}
%%tab pytorch, jax
checkpoints = (1, 50, 100, 200)
late = {name: np.mean(curve[-20:]) for name, curve in losses.items()}
print(f'{"loss at step":14}' + ''.join(f'{i:>7}' for i in checkpoints)
      + f'{"mean of last 20":>17}{"validation":>12}')
for name, curve in losses.items():
    print(f'{name:14}' + ''.join(f'{curve[i - 1]:7.2f}' for i in checkpoints)
          + f'{late[name]:17.2f}{validation[name]:12.2f}')
    assert validation[name] < 2.45  # Better than the bigram model
for values in (late, validation):  # The final step trains like the baseline
    assert abs(values['baseline'] - values['final']) < 0.15
```

两条曲线都从 $\log 256 \approx 5.55$ 出发，在全部 200 步上紧贴着彼此，并达到几乎相同的、远低于二元语法阈值的验证损失。不过要注意，批量大小 512 的 200 步（$13\text{M}$ 个词元）结束时的损失，高于 :numref:`sec_gpt` 里批量大小 64、余弦衰减（cosine decay）的 1,000 步（$8\text{M}$ 个词元）：原始的词元吞吐量并不等于到达目标损失的时间（练习 :exref:`ex_ft-target`）。

### 最后一步的账目（Account of the Final Step）
:label:`subsec_ft-account`

最后，`account` 把基线和最终的性能分析归一化成每 $8{,}192$ 个词元的毫秒数，把总的墙钟时间与理想的峰值算术时间、实际的矩阵乘计算核时间，以及非矩阵乘的计算核时间相比较。

```{.python .input #fast-transformer-account}
%%tab pytorch, jax
def account(kernels, tokens, speed):
    """Milliseconds per 8,192 tokens of a step of `tokens` tokens that runs
    at `speed` tokens/s: the step, its matrix products, and all its other
    kernels."""
    per_step = 8192 / tokens  # Steps per 8,192 tokens
    products = per_step * sum(  # Kernel names as in d2l.show_profile
        ms for name, ms in kernels.items()
        if re.search(d2l.PRODUCT_KERNELS, name, re.I))
    other = per_step * sum(kernels.values()) - products
    return 1e3 * 8192 / speed, products, other

print(f'{"ms per 8,192 tokens":24}{"step":>6}{"at peak":>9}'
      f'{"products":>10}{"other":>7}')
for name, tokens, fmt in (('baseline', 64 * 128, 'tf32'),
                          ('+ batch 512', 512 * 128, 'bf16')):
    wall, products, other = account(profiles[name], tokens, results[name])
    arithmetic = 1e3 * 8192 * flops / peak[fmt]  # At the peak of the format
    print(f'{name + " (" + fmt + ")":24}{wall:6.1f}{arithmetic:9.1f}'
          f'{products:10.1f}{other:7.1f}')
```

每 $8{,}192$ 个词元，最后一步大约把 $7\text{ ms}$ 花在矩阵乘上（跑在 $5.7\text{ ms}$ 这一 bf16 理想值的 80% 以上），并把 $5\text{ ms}$ 花在它们之间那些带宽受限的计算核上——这是典型的屋顶线（roofline）拆分：缩并（contraction）做了 99% 以上的浮点运算，却只花大约 60% 的时间 :cite:`Ivanov.Dryden.Ben-Nun.ea.2021`。因为单独更快的算术（例如 fp8）和单独去掉非矩阵乘的访存量，都不能把一步从 $7\text{ ms}$ 对 $5\text{ ms}$ 的拆分减半，再要一个 $2\times$ 的加速就得两者一起上。

## 小结

一份计算核的性能分析给训练步的瓶颈分类，并在施加之前就给每一种候选优化的收益封顶：减少主机派发最多省下设备的空闲时间，计算核融合最多省下非矩阵乘的设备时间，而把张量核心的精度吞吐量加倍，给出介于 $1/(1 - f/2)$ 和 $2$ 之间的加速，此时矩阵乘占这一步的 $f$。因为去掉一个瓶颈会改变这一步里其余部分的份额，优化必须核对数值上的等价，并累积地测量。在单块 RTX 4090 上，我们这个 1,900 万参数的 GPT 步把速度加倍，达到 45–50% 的 MFU，几乎完全由 bf16 矩阵乘和计算核融合推动，留下的最后一步大约按 60/40 拆成接近峰值的矩阵缩并和带宽受限的计算核。最后，数据并行的代价模型 $t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k)$ 同时预测了短的 fp32 步在两块 GPU 上的变慢（$22\text{ ms}$ 的一步对一次 $31\text{ ms}$ 的 PCIe 全归约），以及批量 512 的 bf16 步在四块 GPU 上大约 $3\times$ 的加速（$90\text{--}100\text{ ms}$ 的一步对一次 $48\text{ ms}$ 的全归约）。

## 练习

1. [code] **模型浮点运算利用率。** :numref:`subsec_ft-subject` 的 GPT 有 $L = 6$ 个宽度 $d = 512$、上下文长度 $T = 128$ 的块。在 SwiGLU 的舍入之内，每个块的矩阵乘里有 $12d^2$ 个权重，训练大约每个权重、每个词元花费 $6\text{ FLOPs}$。
    1. 注意力分数的乘积 $\mathbf{Q}\mathbf{K}^\top$ 和值的聚合是没有权重的矩阵乘。数一数它们每个词元、每个块的训练浮点运算（反向传播按前向传播的两倍计，并计入被掩掉的项）。证明它们与权重浮点运算之比是 $T/(6d)$，并对 $T = 128$ 和 $T = 1{,}024$ 算出这个比。
    1. 把注意力的浮点运算算进去，重算累积表里的 `TFLOP/s` 和 `MFU` 两列，以及每种配置相对其原生数制峰值的比例（bf16 下 $165\text{ TFLOP/s}$，tf32 下 $83\text{ TFLOP/s}$）。
    1. 在 :numref:`subsec_ft-rungs` 里举出两种配置或计算核，其理论上的模型浮点运算与硬件实际执行的浮点运算不同，并指出每一个差值的方向。
   :exlabel:`ex_ft-mfu`

1. [code] **一步的固定代价。** 把批量大小为 $B$ 个窗口时的 bf16 步时间建模为 $t(B) = a + bB$，其中每步固定代价是 $a$，每个窗口的代价是 $b$。
    1. 在 $B = 32, 64, 128, 256, 512$ 处测量步时间，用最小二乘拟合 $a$ 和 $b$，并报告 $B = 64$ 这一步里由 $a$ 所占的比例。
    1. 正文把 AdamW 更新和 fp32/bf16 的权重转换估计为 $\sim 0.75\text{ ms/step}$。这解释了 $a$ 的多大比例？指出其他与 $B$ 无关的工作，并对照 $B = 32$ 处的一份性能分析来检查。
    1. 用你的线性拟合预测 $B = 1{,}024$ 和 $B = 2{,}048$ 处的吞吐量，检查它们是否放得进 $24\text{ GiB}$ 的 GPU 显存，并测量放得进的那些。
   :exlabel:`ex_ft-fixed`

1. [code] **重算的代价。** :numref:`subsec_ft-rungs` 里的激活检查点，同时胜过了按浮点运算次数的估计和按独立前向传播计时的估计。
    1. 用 `d2l.kernel_times` 对独立的前向传播和做了检查点的一步做性能分析。把检查点多出来的计算核与独立前向的计算核配对：哪些原样重新出现，哪些被融合进反向计算核？
    1. 只给六个块的前向传播计时（不含嵌入和输出层），并重算吞吐量的下界。
    1. 只对每隔一个块做检查点：在跑之前根据你的测量预测吞吐量和显存，然后测量并比较。
   :exlabel:`ex_ft-remat`

1. [code] **因果性检验（causality gate）。** 假定一个有缺陷的注意力计算核悄悄忽略了因果掩码（causal mask）。
    1. 解释为什么若基线和学习者都用了这个有缺陷的计算核，:numref:`subsec_ft-waterfall` 里的训练损失、验证窗口损失，以及 $2.45\text{ nats/byte}$ 的二元语法阈值，都会没能标出这个缺陷。
    1. 写一个测试：扰动一个小批量里每条序列的最后一个输入词元，并验证更早所有位置上的对数几率在数值容差内保持不变。在 `learner` 上跑它，也在一份去掉因果掩码的注意力拷贝上跑它。

1. **吞吐量对到达目标的时间。** :numref:`sec_batch_size` 的模型估计，以批量大小 $b$ 训练，需要 $E(b) = E_{\min}(1 + b / b_{\textrm{noise}})$ 个训练样本才能到达目标损失，其中 $b_{\textrm{noise}}$ 是梯度噪声尺度（gradient noise scale）。
    1. 设 $\rho > 1$ 是批量 512 相对批量 64 的吞吐量之比。证明批量 512 以更少的墙钟时间到达目标损失，当且仅当
       $$b_{\textrm{noise}} > \frac{512 - 64\rho}{\rho - 1},$$
       并对 $\rho = 1.2$、$\rho = 1.7$，以及 :numref:`subsec_ft-waterfall` 里测得的 $\rho$ 算出这个阈值。
    1. 把 :numref:`subsec_ft-rungs` 里的每一项改动、弱缩放的数据并行，以及换用 Muon（:numref:`sec_muon`），按它改变的是 $E(b)$、词元吞吐量，还是两者都改变来分类。
   :exlabel:`ex_ft-target`

1. [code] **宽度 256。** 在 `num_hiddens=256` 时，`d2l.GPT` 与 :numref:`sec_gpt` 里训练的那个架构相符。
    1. 对 $8{,}192 \times 256$ 乘以 $256 \times 256$ 的输出投影 $\mathbf{W}_o$，计算 4 字节 tf32 和 2 字节 bf16 下的算术强度（arithmetic intensity），把两者放到 RTX 4090 的屋顶线上（:numref:`fig_roofline`），并预测这个乘积的 bf16 加速比。
    1. 跑 :numref:`subsec_ft-rungs` 的基线和前两项优化，设置是 `num_hiddens=256`，用 `profile` 和 `account` 做性能分析，并把测得的矩阵乘加速比与你的屋顶线预测比较。
   :exlabel:`ex_ft-width`

1. [code] **改动的顺序。** 累积表里的每一个加速比都取决于它之前施加了哪些优化。
    1. 用基线的性能分析以及 :numref:`subsec_ft-precision` 里的上界，预测把 bf16 直接施加到未编译的基线上的加速比。
    1. 测量这个加速比，并与你的预测以及累积表里的 `+ bf16` 一行比较。然后在 bf16 之上再施加编译（表的第二行），并用计算核的性能分析解释这两个比值如何移动。
   :exlabel:`ex_ft-order`

[讨论](https://d2l.discourse.group/t/36793)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §13.8]{.kicker}

一步一步把 Transformer 变快的案例（Case Study: Making a Transformer Fast Step by Step）<br>**由性能分析指导的阿姆达尔上界 · 融合与 CUDA 图 · bf16 与 FlashAttention · 批量大小 · 多 GPU 缩放 · MFU**
:::
:::

::: {.slide title="一步 GPT 的算术只要 6 ms，实际却要 25 ms（A GPT Step Needs 6 ms of Math but Takes 25 ms）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **硬件的速度上限（$5.7\text{ ms}$）：** 我们这个 6 个块、宽度 512 的 GPT（$N = 19\text{M}$，$n = 8{,}192$ 个词元）一步做 $6Nn \approx 0.93\text{ TFLOP}$，只需要 $5.7\text{ ms}$，速率是 $165.2\text{ TFLOP/s}$（`bf16`）。
- **测得的 `fp32` 基线（$\sim 25\text{ ms}$）：** 比 `bf16` 的计算下限慢 $> 4\times$（MFU $\sim 23\%$）。
- **拆开 $19\text{ ms}$ 的差距：** 大约 $6\text{ ms}$ 来自 `tf32` 与 `bf16` 的张量核心速率；剩下的 $\sim 13\text{ ms}$ 来自未融合的、带宽受限的计算核和派发间隙。
:::

::: {.col .fig .big}
@fig:ch13-perf-gpt-gap-overview
:::
:::
:::

::: {.slide title="选择宽度 512：把矩阵乘放到 I* 之上（Choosing Model Width 512: Placing Matmuls Above I*）"}
[屋顶线上的位置]{.kicker}

::: {.cols .vc}
::: {.col}
$$I \;=\; \frac{2 n d d'}{b\,(n d + d d' + n d')}$$

- **越过脊点：** 在 $d = 512$、$n = 8{,}192$ 个词元时，块内投影在 `tf32` 下达到 $I = 125\text{--}185\text{ FLOP/B}$（$> I^* = 82$），在 `bf16` 下达到 $250\text{--}370\text{ FLOP/B}$（$> I^* = 164$）。
- **为什么宽度 512 要紧：** 因为每一个 GEMM 都稳稳坐在计算的屋顶上，把张量核心的 $P$ 从 `tf32` 加倍到 `bf16`，就直接把 GEMM 的时间砍半。
:::

::: {.col .fig}
@fig:ch13-perf-width512-roofline
:::
:::
:::

::: {.slide title="端到端的实验设置与计时协议（End-to-End Experimental Setup and Timing Protocol）"}
[基准的纪律]{.kicker}

为了让每一项优化都在同等条件下被评判，我们的基准在所有级别上固定模型、数据流水线和计时协议：

- **没有主机传输的噪声：** 全部 $270\text{ MB}$ 的 WikiText-103 字节语料放在 GPU 的 DRAM 里；每一步在设备上直接抽取随机的 $128$ 字节窗口。
- **紧凑的参数状态：** 在 $16\text{ B/param}$ 下，$19\text{M}$ 参数的 AdamW 状态只占 $0.3\text{ GiB}$，既不需要梯度累积，也不需要 FSDP 分片。
- **同步的多窗口测量（`tokens_per_second`）：** 跑 $20$ 步预热，再在设备屏障之间取 $3$ 个计时窗口、每窗 $50$ 步，报告中位的 $\text{tokens/s}$、增量加速比，以及窗口散布（$\textrm{range}/\textrm{median}$）。
- **计时之前的正确性门：** 每一级都先断言数值相符（对数几率或权重更新上的 `allclose`），然后才进入基准。
:::

::: {.slide title="用上一份性能分析给下一次加速封顶（Using the Previous Profile to Bound the Next Speedup）"}
[预测的方法]{.kicker}

::: {.cols .vc}
::: {.col}
- **主机派发与融合的上界：** 去掉空闲的启动间隙，加速比被 $t_{\textrm{step}}/t_{\textrm{busy}}$ 封顶；融合非矩阵乘的计算核（$t_{\textrm{other}}$），加速比被 $t_{\textrm{step}}/t_{\textrm{products}}$ 封顶。
- **精度（`tf32` $\to$ `bf16`）：** 当 GEMM 占这一步的份额 $f$ 时，把 GEMM 的速率加倍给出 $\ge \frac{1}{1 - f/2}$（激活的访存量也减半时，最高到 $2.0\times$）。
- **批量大小与重算：** 把 $B \to 8B$ 增大，只能分摊固定的 $40\text{ B/param}$ 工作（$\le 1.05\times$），而重算要付出 $+2N\text{ FLOPs/tok}$（$\ge 0.75\times$）。
:::

::: {.col .fig .big}
@fig:ch13-perf-amdahl-bounds
:::
:::
:::

::: {.slide title="第 0 级（基线）：对即时执行的 fp32 步做性能分析（Rung 0 (Baseline): Profiling the Eager fp32 Step）" only="pytorch"}
[基线的性能分析]{.kicker}

对即时执行的 `float32` 基线（`tf32` 矩阵乘、融合的 AdamW）在批量大小 $64$（每步 $8{,}192$ 个词元）做性能分析，弄清这 $\sim 25\text{ ms}$ 花在哪里：

@!fast-transformer-the-baseline-2

- **诊断：** GPU 将近 $100\%$ 忙碌，出在 $25\text{ ms}$ 这一步里（不是开销受限），矩阵乘占 $\sim 64\%$（$15.6\text{ ms}$），短的、带宽受限的逐元素和归一化计算核占剩下的 $\sim 36\%$（$8.8\text{ ms}$）。
- **编译的阿姆达尔上界：** 即便融合和 CUDA 图去掉了*全部*非矩阵乘计算核和启动间隙，这一步最多也只能从 $25\text{ ms} \to 15.6\text{ ms}$ 缩起（**加速 $\le 1.6\times$**）。
:::

::: {.slide title="第 0 级（基线）：对编译后的 fp32 步做性能分析（Rung 0 (Baseline): Profiling the Jitted fp32 Step）" only="jax"}
[基线的性能分析]{.kicker}

在 JAX 里，我们的基线 `train_step` 已经用 `nnx.jit` 编译，因此 XLA 已经融合了逐元素的链：

@!fast-transformer-the-baseline-2

- **诊断：** GPU 有 $98\%$ 忙碌，出在 $\sim 24\text{ ms}$ 这一步里，矩阵乘占 $\sim 65\%$，XLA 的融合计算核（加上未融合的 XLA 注意力）占 $\sim 35\%$。
- **去掉主机开销的阿姆达尔上界：** 因为设备现在只在这一步的 $2\%$ 里等待主机，减少 Python 的派发工作在这一级上最多只能拿到 **$2\%$**，不过去掉它，可以防止后面各级在设备时间缩短之后被主机派发卡住。
:::

::: {.slide title="第 1 级：Inductor 融合与 CUDA 图重放（Rung 1: Inductor Fusion and CUDA Graph Replay）" only="pytorch"}
[编译器与重放]{.kicker}

我们用 `torch.compile(model, dynamic=False, mode='reduce-overhead')` 编译模型，把 Inductor 的算子融合和形状固定的 CUDA 图重放合在一起：

```{.python #fast-transformer-exercises}
compiled = torch.compile(model, dynamic=False, mode='reduce-overhead')
high = model(X)
error = ((compiled(X) - high).norm() / high.norm()).item()
assert error < 1e-4      # verify numerical equivalence before timing
step = make_step(model, compiled)
```

@!fast-transformer-rungs-each-one-measured-1

- **结果（加速 $1.16\times$）：** 对数几率相符到 $1.5 \times 10^{-5}$；融合从非矩阵乘的计算核上削掉 $2.2\text{ ms}$（$24.5 \to 22.3\text{ ms}$），CUDA 图合上 $\sim 1\text{ ms}$ 的计算核间启动间隙。
:::

::: {.slide title="第 1 级：用 jit_partial 去掉 PyTree 遍历（Rung 1: Eliminating PyTree Traversal with jit_partial）" only="jax"}
[去掉主机派发]{.kicker}

给一次经 `nnx.jit` 的空调用计时可以发现，遍历 Python 的 `nnx.Module` 和 `nnx.Optimizer` 引用图，每步要将近 **$9\text{ ms}$ 的 CPU 时间**——它被藏住，只是因为 GPU 的这一步要 $24\text{ ms}$：

@!fast-transformer-rungs-each-one-measured-1

- **`nnx.jit_partial(..., graph=False)`：** 在树模式下把模型和优化器状态绑定一次，于是每步只传入小批量 `(X, Y)`，把主机派发从 $\sim 9\text{ ms}$ 降到 $0.23\text{ ms}$（现在拿到 $\sim 1\%$ 的吞吐量，并给后面所有级别去掉 $9\text{ ms}$ 的主机下限）。
:::

::: {.slide title="第 1 级之后的性能分析：矩阵乘占三分之二（Profile After Rung 1: Matrix Products Take Two-Thirds）"}
[第二份性能分析]{.kicker}

对第 1 级之后的这一步做性能分析，GPU 在这一步的 $99\text{--}100\%$ 里忙碌，矩阵乘用掉设备时间的 $f \approx 65\text{--}71\%$：

@!fast-transformer-rungs-each-one-measured-5

- **预测第 2 级（`bfloat16` 混合精度）：** 把张量核心的 GEMM 从 `tf32`（$82.6\text{ TFLOP/s}$）换到 `bfloat16`（$165.2\text{ TFLOP/s}$），矩阵乘的时间减半。
- **理论上界：** 若*只有*矩阵乘（$f \approx 0.68$）速度加倍，加速比是 $\frac{1}{1 - f/2} \approx \mathbf{1.52\times}$；若非矩阵乘的计算核也因搬动 2 字节激活而把访存量减半，加速比趋近 **$2.0\times$**。
:::

::: {.slide title="第 2 级：混合精度 bf16 把这一步加快 1.75×（Rung 2: Mixed-Precision bf16 Speeds Up the Step 1.75×）" only="pytorch"}
[降低精度]{.kicker}

打开 `torch.autocast('cuda', torch.bfloat16)`，让线性层和融合的 FlashAttention（`F.scaled_dot_product_attention`）跑在 `bfloat16`，同时把主权重、归一化、残差流和损失留在 `float32`：

@!fast-transformer-rungs-each-one-measured-2

- **为什么 $1.74\times$ 干净地落在 $[1.55\times, 2.0\times]$ 之内：** 对数几率相符到 $0.2\%$ 以内（$< 1\%$ 这道门）。加速比超过只计矩阵乘的 $1.55\times$，因为 `bfloat16` 的 GEMM 比 `tf32` 有更高的张量核心效率，而且中间的融合计算核搬动 2 字节的 `bfloat16` 张量，而不是 4 字节的 `float32` 张量。
:::

::: {.slide title="为什么 bf16 超过了只计矩阵乘的阿姆达尔上界（Why bf16 Beat the Matmul-Only Amdahl Bound）" only="pytorch"}
[精度与带宽]{.kicker}

拆开这份来自 `torch.autocast('cuda', torch.bfloat16)` 的 $1.75\times$ 加速，可以看出降低精度如何同时加快屋顶线的两个区间：

- **计算受限的计算核（GEMM 与 FlashAttention）：** 张量核心的峰值吞吐量从 $82.6 \to 165.2\text{ TFLOP/s}$ 加倍，更小的 16 位操作数还减轻寄存器堆的压力和共享内存的体冲突。
- **带宽受限的计算核（SwiGLU、旋转嵌入、视图）：** 把激活元素从 $4\text{ B} \to 2\text{ B}$ 减半，使线性投影之间每一个中间张量的 DRAM 读写流量减半。
- **留在 `float32` 的部分（因而到不了完整的 $2.0\times$）：** 主权重、梯度、AdamW 的矩（$28\text{ B/param}$）、RMSNorm 的归约、残差流的相加，以及交叉熵的对数概率，为了数值稳定都保持 32 位。
:::

::: {.slide title="第 2a 级：混合精度 bf16 把矩阵乘加快 1.45×（Rung 2a: Mixed-Precision bf16 Speeds Up Matmuls 1.45×）" only="jax"}
[降低精度]{.kicker}

施加 `d2l.to_bf16`，在所有线性投影上设置 `dtype=jnp.bfloat16`，同时把主参数、归一化、嵌入和残差流留在 `float32`：

@!fast-transformer-rungs-each-one-measured-2

- **为什么单凭 `bf16` 就给出 $1.45\times$（与只计矩阵乘的上界 $1.48\times$ 相符）：** 默认的 `jax.nn.dot_product_attention` 用的是 XLA 实现，它在 DRAM 里物化完整的 $T \times T$ 注意力矩阵。
:::

::: {.slide title="第 2b 级：cuDNN 融合的 FlashAttention 再加快 1.35×（Rung 2b: cuDNN Fused FlashAttention Adds Another 1.35×）" only="jax"}
[片上注意力]{.kicker}

既然 Q、K、V 已经是 16 位的 `bfloat16`，我们可以把 `jax.nn.dot_product_attention` 换成 cuDNN 的融合 FlashAttention 计算核（`implementation='cudnn'`），它在片上 SRAM 里分块做注意力，而不把 $T \times T$ 的分数矩阵写入 DRAM：

@!fast-transformer-fused-attention

- **`bf16` 加 FlashAttention 合在一起的收益（$\approx 1.96\times$）：** 去掉片外的注意力矩阵流量，把这一步再加快 **$1.35\times$**，使精度加注意力的累积加速比接近 $2\times$。
:::

::: {.slide title="第 3 级：把小批量增大到 512 个窗口（Rung 3: Growing the Minibatch to 512 Windows）"}
[分摊固定工作]{.kicker}

因为 GPU 已经 $100\%$ 忙碌，把批量增大 $8\times$，从 $64 \to 512$ 个窗口（每步 $65{,}536$ 个词元）起，只能分摊随参数个数 $N = 19\text{M}$ 而不是随词元个数 $n$ 缩放的那部分设备工作：

- **每步固定的访存量（$40\text{ B/param} = 0.76\text{ GB}$）：** 融合的 AdamW 读写 $28\text{ B/param}$（`fp32` 的权重、梯度和两个矩），并在 `fp32` 与 `bf16` 之间转换权重和梯度（$12\text{ B/param}$），耗时 $\sim 0.75\text{ ms}$，带宽是 $1\text{ TB/s}$（$\sim 6\%$，相对于一步 $12.5\text{ ms}$）。
- **预测（收益 $\le 5\%$）：** 分摊 $7/8$，对象是 $0.75\text{ ms}$，预测几个百分点的吞吐量收益，同时把这一步拉长到 $\sim 95\text{ ms}$，使多 GPU 的全归约能够缩放。

@!fast-transformer-rungs-each-one-measured-3
:::

::: {.slide title="批量 512 时的性能分析：60% 矩阵乘，40% 访存量（Profile at Batch 512: 60% Matmuls, 40% Memory Traffic）"}
[第三份性能分析]{.kicker}

在批量大小 $512$ 时，激活显存用掉 $\sim 8\text{ GiB}$（这块 $24\text{ GiB}$ 的 GPU 还空着三分之二），性能分析给出这一步最终的单 GPU 平衡：

@!fast-transformer-larger-minibatches-1

- **时间花在哪里：** GPU 有 $100\%$ 忙碌，出在 $\sim 91\text{--}100\text{ ms}$ 这一步里；矩阵乘和融合的注意力占这一步的 **$\sim 57\text{--}60\%$**，而融合的、带宽受限的计算核（RMSNorm、SwiGLU、RoPE，以及 `fp32`/`bf16` 转换）占剩下的 **$\sim 40\%$**。
:::

::: {.slide title="分支试验：预测激活检查点的代价（Branch Test: Predicting Activation Checkpointing Cost）"}
[检查点的预测]{.kicker}

尽管批量大小 $512$ 轻松放得进 $24\text{ GiB}$，若打开按块的激活检查点（`kept=False` 分支）会怎样？我们可以用两种办法给留下的吞吐量封顶：

1. **按浮点运算次数：** 在反向传播期间重算每个块的前向传播，把块的算术从 $6N \to 8N\text{ FLOPs/token}$ 提高，预测吞吐量为 $6/8 = \mathbf{0.75\times}$。
2. **按独立的前向传播时间（$t_{\textrm{fwd}}$）：** 只给前向传播计时，预测吞吐量为 $\frac{1}{1 + t_{\textrm{fwd}} / t_{\textrm{step}}} \approx \mathbf{0.76\text{--}0.77\times}$。

@!fast-transformer-activation-checkpointing-2
:::

::: {.slide title="测量检查点：融合的重算好过下界（Measuring Checkpointing: Fused Remat Beats the Floor）"}
[测得的检查点]{.kicker}

把全部 6 个 Transformer 块包进 `Checkpointed`，把激活显存砍掉三分之二（$7\text{--}9\text{ GiB} \to 2.6\text{--}3.2\text{ GiB}$），同时留下吞吐量的 **$0.79\text{--}0.85\times$**——同时好过 $0.75\times$ 的浮点运算下界和 $0.77\times$ 的前向计时下界：

@!fast-transformer-rungs-each-one-measured-4

- **为什么重算比一次独立的前向传播更便宜：** 块内的矩阵乘必须完整重做（$+14\text{ ms}$），但编译器把重算的逐元素计算核（SwiGLU、RoPE、归一化）直接融合进消费它们的反向计算核，省下它们独立时 DRAM 流量 $13\text{ ms}$ 的大部分。
:::

::: {.slide title="累积的单 GPU 瀑布：约 2× 加速，45–50% 的 MFU（Cumulative Single-GPU Waterfall: ~2× Speedup, 45–50% MFU）"}
[单 GPU 的结果]{.kicker}

把全部单 GPU 级别并排放在一起，把词元吞吐量换算成达到的 `TFLOP/s`（$6N\text{ FLOPs/token}$）和**模型浮点运算利用率**（$\textrm{MFU} = \textrm{achieved FLOP/s} / 165.2\text{ TFLOP/s}$）：

@!fast-transformer-the-waterfall

- **要点：** 累积的单 GPU 优化**把吞吐量加倍（$\sim 2.0\text{--}2.1\times$）**，在 RTX 4090 上达到 **$\sim 45\text{--}50\%$ 的 MFU**——压倒性地由 `bfloat16` 张量核心以及算子和注意力的融合推动。
:::

::: {.slide title="用步时间和链路时间预测多 GPU 缩放（Predicting Multi-GPU Scaling From Step and Link Times）"}
[数据并行的代价模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{Speedup}(k) \;\gtrsim\; \frac{k\, t_{\textrm{step}}(1)}{t_{\textrm{step}}(1) + t_{\textrm{allreduce}}(k)}$$

- **固定的 $76\text{ MB}$ 全归约代价：** 在经主机中转的 PCIe 上（$\beta_{\textrm{link}} \approx 0.42\text{ ns/B}$），同步 $19\text{M}$ 份 `fp32` 梯度要 $31\text{ ms}$（$k=2$）和 $47\text{ ms}$（$k=4$）。
- **两个相反的预测：** 在批量 $64$（$t_{\textrm{step}}(1) \approx 22\text{ ms} < 31\text{ ms}$）时，$k=2$ **变慢**（$\sim 0.85\times$）；在批量 $512$（$t_{\textrm{step}}(1) \approx 95\text{ ms}$）时，$k=4$ 达到 **$\approx 2.6\text{--}2.7\times$**。
:::

::: {.col .fig}
@fig:ch13-perf-multigpu-batch-crossover
:::
:::
:::

::: {.slide title="测得的缩放：批量 64 变慢，批量 512 达到 3×（Measured Scaling: Batch 64 Loses, Batch 512 Hits 3×）"}
[测得的多 GPU]{.kicker}

在 $k = 1, 2, 4$ 块 GPU 上跑生产环境的数据并行，检验这两个符号相反的预测：

@!fast-transformer-rungs-each-one-measured-8

::: {.d2l-note .rule}
**两个预测都成立：** 独立的 $76\text{ MB}$ 全归约测得 $31\text{ ms}$（$k=2$）和 $48\text{ ms}$（$k=4$）。在批量 $64$ 时，加上第二块 GPU 会拖慢训练（$\sim 0.85\text{--}0.95\times$）；在批量 $512$、`bfloat16` 下，$4$ 块 GPU 达到 **$\sim 2.9\text{--}3.2\times$ 的单 GPU 吞吐量**（$\sim 1.9\text{--}2.3\text{M tokens/s}$，即**我们单 GPU 基线的 $6\text{--}7\times$**），反向传播的桶重叠提供了高出不重叠下界的那一截。
:::
:::

::: {.slide title="端到端的训练门：与基线的收敛相符（End-to-End Training Gate: Matching Baseline Convergence）"}
[数值核对]{.kicker}

快 $2\times$ 的单 GPU 步，只有在它学到与 `float32` 基线相同的表示时才算数。我们训练两个初始化相同的模型（一个用 `baseline`，一个用 `final`，做的是 `+ batch 512`，在 `bf16` 里），用的是完全相同的 $200$ 个小批量、每个 $512$ 个窗口（$\sim 13\text{M}$ 个词元，带 50 步线性的学习率预热）：

@!fast-transformer-training-check

- **通过了这道门：** 两条曲线都从 $\ln 256 \approx 5.55$ 出发，相差不超过 $0.05\text{ nats/byte}$，贯穿全部 $200$ 步，并达到相同的验证损失（$1.5\text{--}1.6$，远低于 $2.45$ 的二元语法阈值）。
:::

::: {.slide title="吞吐量对到达目标损失的时间（Throughput vs. Time-to-Target-Loss）"}
[优化上的提醒]{.kicker}

::: {.cols .vc}
::: {.col}
- **临界批量大小（$b_{\textrm{noise}}$）：** 以批量大小 $b$ 训练，需要 $E(b) = E_{\min}(1 + b/b_{\textrm{noise}})$ 个词元才能到达目标验证损失。
- **过了 $b_{\textrm{noise}}$ 之后收益递减：** 当 $b \gg b_{\textrm{noise}}$ 时，更干净的梯度估计使每一步的参数进展与更小的批量几乎相同，却需要更多的总词元。
- **系统上的规则：** 不改变批量的加速（`compile`、`bf16`、FlashAttention、强缩放的数据并行）总会缩短到达损失的时间；增大批量的改动只有在 $b \lesssim b_{\textrm{noise}}$ 时才有帮助。
:::

::: {.col .fig .big}
@fig:ch13-perf-critical-batch-noise
:::
:::
:::

::: {.slide title="最后一步的毫秒账（Millisecond Accounting of the Final Step）"}
[最后的记账]{.kicker}

把我们的计算核性能分析归一化成每 $8{,}192$ 个词元的毫秒数，就把基线和最终这两步的每一毫秒，都对着理想的张量核心峰值时间（`bf16` 下 $5.7\text{ ms}$，`tf32` 下 $11.3\text{ ms}$）对上了账：

@!fast-transformer-account

- **为什么最后一步跑在 $\sim 45\text{--}50\%$ 的 MFU（$11.4\text{--}12.5\text{ ms}$，对理想的 $5.7\text{ ms}$）：**
  - **矩阵乘（$\sim 7\text{ ms}$）：** 跑在 **$> 80\%$，相对于 $5.7\text{ ms}$ 这一硬件峰值**，同时做了全部算术的 $> 99\%$。
  - **带宽受限的计算核（$\sim 5\text{ ms}$）：** 归一化、SwiGLU、RoPE、类型转换和 AdamW 只做了浮点运算的 $< 1\%$，却占了**这一步时间的 $\sim 40\%$**，在 DRAM 里搬字节。
:::

::: {.slide title="概念检查：阿姆达尔上界、缩放与下一步（Concept Check: Amdahl Bounds, Scaling, and Next Steps）"}
[自测]{.kicker}

用最后的毫秒账（矩阵乘里接近 `bf16` 峰值的 $7\text{ ms}$ + 带宽受限的非矩阵乘计算核 $5\text{ ms}$ $= 12\text{ ms}$，每 $8{,}192$ 个词元）来回答三问：

1. 假定我们把矩阵乘从 `bfloat16`（$165\text{ TFLOP/s}$）换到 `fp8`（$330\text{ TFLOP/s}$），把矩阵乘时间从 $7\text{ ms} \to 3.5\text{ ms}$ 减半，而非矩阵乘计算核的 $5\text{ ms}$ 保持不变。这一步的加速比是多少？
2. 反过来，假定手写的巨型计算核融合掉全部 $5\text{ ms}$ 的非矩阵乘访存量，而 `bfloat16` 的矩阵乘停在 $7\text{ ms}$。这一步的加速比是多少？
3. 再取得一个 **$2\times$ 的单 GPU 加速**（$12\text{ ms} \to 6\text{ ms}$）需要什么？

::: {.d2l-note .fragment .fade-up}
**解答：**

1. **只有 `fp8` 的矩阵乘：** 步时间从 $12\text{ ms} \to 3.5 + 5.0 = 8.5\text{ ms}$ 下降，加速 **$12 / 8.5 \approx 1.41\times$**（远低于 $2\times$）。
2. **只去掉全部非矩阵乘计算核：** 步时间从 $12\text{ ms} \to 7.0\text{ ms}$ 下降，加速 **$12 / 7.0 \approx 1.71\times$**（同样低于 $2\times$）。
3. **两者必须同时：** 因为 $12\text{ ms}$ 的这一步拆成 $58\%$ 的计算受限（$7\text{ ms}$）和 $42\%$ 的带宽受限（$5\text{ ms}$），把它减半到 $6\text{ ms}$，需要**既有**更快的 `fp8` 矩阵乘（$7 \to 3.5\text{ ms}$），**又有**更窄或经过融合的激活访存量（$5 \to 2.5\text{ ms}$）。
:::
:::

::: {.slide title="小结：一步一步优化 Transformer（Summary: Step-by-Step Transformer Optimization）" only="pytorch"}
[要点]{.kicker}

| 优化级别 | 对准的瓶颈 | 阿姆达尔预测 | 测得的收益 | 累积加速比 / MFU |
| :--- | :--- | :---: | :---: | :---: |
| **0. 基线（`fp32`/`tf32`）** | 参照（$26\text{ ms}$ / $8192$ 个词元） | — | $1.00\times$ | $1.00\times$（MFU $\sim 22\%$） |
| **1. `torch.compile`** | 非矩阵乘的流量与主机派发 | $\le 1.6\times$ | $1.16\times$ | $1.16\times$（MFU $\sim 25\%$） |
| **2. `bf16`（FlashAttention 已经打开）** | 张量核心的 GEMM | $1.5\text{--}2.0\times$ | $1.74\times$ | $\approx 2.0\times$（MFU $\sim 44\%$） |
| **3. 批量 $64 \to 512$** | 每步固定的 $40\text{ B/param}$ 工作（$0.75\text{ ms}$） | $\approx 1.05\times$ | $1.02\times$ | **$\approx 2.1\times$（MFU $\sim 45\%$）** |
| **分支：检查点** | 激活显存（$8.6 \to 3.2\text{ GiB}$） | $\ge 0.77\times$ | $0.85\times$ | 省显存（未保留） |
| **4. 4 块 GPU 的数据并行** | 单 GPU 的天花板（全归约 $48\text{ ms}$） | $\approx 2.7\times$（批量 512） | 相对 1 块 GPU **$\approx 2.9\times$** | 相对单 GPU 基线 **$\approx 6\times$** |
:::

::: {.slide title="小结：一步一步优化 Transformer（Summary: Step-by-Step Transformer Optimization）" only="jax"}
[要点]{.kicker}

| 优化级别 | 对准的瓶颈 | 阿姆达尔预测 | 测得的收益 | 累积加速比 / MFU |
| :--- | :--- | :---: | :---: | :---: |
| **0. 基线（`fp32`/`tf32`）** | 参照（$24\text{ ms}$ / $8192$ 个词元） | — | $1.00\times$ | $1.00\times$（MFU $\sim 23\%$） |
| **1. `jit_partial`** | 主机派发 | $1.02\times$ | $1.01\times$ | $1.01\times$（MFU $\sim 24\%$） |
| **2. `bf16` + 融合的注意力** | 张量核心的 GEMM 与 $T \times T$ 的注意力 | $1.5\text{--}2.0\times$ | $1.45\times$，然后 $1.35\times$ | $\approx 2.0\times$（MFU $\sim 47\%$） |
| **3. 批量 $64 \to 512$** | 每步固定的 $40\text{ B/param}$ 工作（$0.75\text{ ms}$） | $\approx 1.05\times$ | $1.06\times$ | **$\approx 2.1\times$（MFU $\sim 50\%$）** |
| **分支：检查点** | 激活显存（$7.4 \to 2.6\text{ GiB}$） | $\ge 0.76\times$ | $0.79\times$ | 省显存（未保留） |
| **4. 4 块 GPU 的数据并行** | 单 GPU 的天花板（全归约 $48\text{ ms}$） | $\approx 2.6\times$（批量 512） | 相对 1 块 GPU **$\approx 3.2\times$** | 相对单 GPU 基线 **$\approx 7\times$** |
:::
