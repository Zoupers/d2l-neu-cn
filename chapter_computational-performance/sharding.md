# 切分训练状态（Sharding the Training State）
:label:`sec_sharding`

在 :numref:`sec_memory_precision` 里我们看到，用 Adam 以 fp32 训练时，每个参数（parameter）存 16 字节——权重（weight）、它的梯度（gradient），以及 Adam 的两份矩估计（moment estimate），各占 4 字节。对我们这个 18 个块（block）、10 亿参数的 GPT 来说，这份固定的状态在读入任何一个词元（token）之前，就占满了 24 GiB 卡上的 15.1 GiB，而数据并行（data parallelism）（:numref:`sec_multi_gpu`，:numref:`sec_multi_gpu_concise`）又把这 16 字节复制到每一块 GPU 上。若把 GPT 的深度加倍到 36 个块（19.2 亿参数，28.6 GiB 的状态），四块 24 GiB 的 GPU 上的数据并行，并不比一块 GPU 更能训练它。

$k$ 块 GPU 能否训练一个任何单卡都放不下的模型？可以，因为一块 GPU 只在计算某个块的前向传播（forward pass）或反向传播（backward pass）时才需要该块的全部权重，而它从来都不需要完整的梯度或完整的优化器（optimizer）状态。因此 $k$ 块 GPU 中的每一块都可以只存权重、梯度和优化器矩的 $1/k$，在该块运行之前临时收集它的权重，并在梯度一产生就对它做归约散射（reduce-scatter）。

```{.python .input #sharding-setup}
%%tab jax
# XLA reads its flags once, when JAX starts, so this cell runs before the
# imports. The latency-hiding scheduler orders the step with its memory in
# view; without it, the sharded step needs more memory than JAX may
# allocate by default (see the note on stage 2). On GPUs without
# peer-to-peer access, such as ours, set NCCL_LOCAL_REGISTER=0 in the
# environment before starting: NCCL's buffer registration fails there and
# prints a warning at every collective.
import os
os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') +
                           ' --xla_gpu_enable_latency_hiding_scheduler=true')
```

```{.python .input #sharding-sharding-the-training-state}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #sharding-sharding-the-training-state}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #sharding-sharding-the-training-state-1}
%%tab pytorch
import json
```

```{.python .input #sharding-sharding-the-training-state-1}
%%tab jax
import collections
import re
from jax.sharding import NamedSharding, PartitionSpec as P
```

我们先在一台只保留形状的 meta 设备（device）上验证：36 个块的 GPT，其 $16N$ 字节的训练状态超过了单块 RTX 4090 的 24 GiB 容量：

```{.python .input #sharding-sharding-the-training-state-2}
%%tab pytorch
config = dict(vocab_size=50257, num_hiddens=2048, num_heads=16,
              num_blks=36, pos='learned')
k = 2                       # GPUs, from the all-gather below on
with torch.device('meta'):  # Shapes and dtypes only, no data
    N = d2l.num_params(d2l.GPT(**config))
print(f'{N / 1e9:.2f} billion parameters, 16N = {16 * N / 2**30:.1f} GiB')
if d2l.num_gpus():
    total = torch.cuda.mem_get_info()[1]
    print(f'one GPU holds {total / 2**30:.1f} GiB')
```

```{.python .input #sharding-sharding-the-training-state-2}
%%tab jax
config = dict(vocab_size=50257, num_hiddens=2048, num_heads=16,
              num_blks=36, pos='learned')
k = 2                       # GPUs, from the all-gather below on
key = d2l.get_key()
N = d2l.num_params(nnx.eval_shape(lambda: d2l.GPT(**config,
                                                  rngs=nnx.Rngs(key))))
print(f'{N / 1e9:.2f} billion parameters, 16N = {16 * N / 2**30:.1f} GiB')
if jax.default_backend() == 'gpu':
    limit = jax.devices()[0].memory_stats()['bytes_limit']
    print(f'JAX may allocate {limit / 2**30:.1f} GiB of one GPU')
```

## 划分优化器状态、梯度与权重（Partitioning the Optimizer State, Gradients, and Weights）
:label:`subsec_mgp-fsdp`

在标准的数据并行里，全部 $k$ 块 GPU 持有 Adam 矩估计的相同副本，并做相同的优化器更新。*ZeRO*（零冗余优化器，Zero Redundancy Optimizer）这一族 :cite:`Rajbhandari.Rasley.Ruwase.ea.2020` 用三个逐级累加的阶段消除这份冗余（:numref:`tab_mgp-zero`）：

* **ZeRO 第 1 阶段**只划分优化器状态：每块 GPU 持有 $1/k$ 参数的 Adam 两个矩（$8 + 8/k$ 字节/参数）。各 GPU 不再做一次全归约（allreduce）（$=\text{reduce-scatter} + \text{all-gather}$，:numref:`subsec_mg-ring`），而是对梯度做归约散射，使每块 GPU 收到它那份 $1/k$ 分片上求和后的梯度，更新它自己的参数，再把更新后的权重全收集（all-gather）回来——搬动的字节与数据并行完全相同。
* **ZeRO 第 2 阶段**把梯度也划分开（$4 + 12/k$ 字节/参数）：反向传播期间，每个梯度桶一装满就立刻做归约散射，不属于自己的 $1 - 1/k$ 梯度分片随即释放，相对数据并行仍然不增加任何字节。
* **ZeRO 第 3 阶段**，即*完全分片的数据并行*（Fully Sharded Data Parallelism, FSDP）:cite:`Zhao.Gu.Varma.ea.2023`，把权重也分片（$16/k$ 字节/参数）。一个块在前向或反向传播中运行之前，一次全收集拼出它的全部权重；该块一结束，不属于自己的权重分片就释放，该块的梯度则做归约散射（:numref:`fig_fsdp_lifecycle`）。

:反向传播结束时每块 GPU 持有的训练状态；Adam 为 fp32，共 $k$ 块 GPU；36 个块、19.2 亿参数的 GPT 取 $k = 2$。
:label:`tab_mgp-zero`

| 每块 GPU 持有 | 权重 | 梯度 | Adam 状态 | 每参数字节数 | GPT，$k = 2$ |
|---|---|---|---|---|---|
| 数据并行 | 全部 | 全部 | 全部 | 16 | 28.6 GiB |
| ZeRO 第 1 阶段 | 全部 | 全部 | $1/k$ | $8 + 8/k$ | 21.4 GiB |
| ZeRO 第 2 阶段 | 全部 | $1/k$ | $1/k$ | $4 + 12/k$ | 17.9 GiB |
| ZeRO 第 3 阶段（FSDP） | $1/k$ | $1/k$ | $1/k$ | $16/k$ | 14.3 GiB |

![FSDP 下，一块 GPU 上某个块的权重的一生。两次使用之间，这个块是分片的，每块 GPU 持有它的 $1/k$；其余的块始终保持分片。一次全收集为前向传播拼出整个块，用完即释放。第二次全收集为反向传播再拼一次，用完再次释放，一次归约散射则让每块 GPU 留下它那一份梯度。](../img/mdl-perf-fsdp-lifecycle.svg)
:label:`fig_fsdp_lifecycle`

因为 FSDP 每步对 $S = 4N$ 字节做两次全收集（前向与反向）和一次归约散射——三次集合通信（collective）阶段，而一次环全归约（ring allreduce）只有两次——它搬动的通信量是数据并行的 **$1.5\times$**。:numref:`tab_collectives` 汇总了并行训练里用到的四种主要集合通信，:numref:`fig_collectives` 画出每一种在两块 GPU 之间搬动什么。

![四种集合通信在两块 GPU 之间的数据移动，前后对照。GPU 0 起步时持有块 $a_0, a_1$，GPU 1 持有 $b_0, b_1$；对全收集而言，GPU $g$ 起步时只有它自己的分片，即块 $g$。原始的块为蓝色，和为绿色。](../img/mdl-perf-collectives.svg)
:label:`fig_collectives`

:数据并行与分片训练背后的集合通信。
:label:`tab_collectives`

| 集合通信 | 每块 GPU 最终得到什么 | 出现在哪里 |
|---|---|---|
| 全归约 | 完整的和 | 数据并行中的梯度 |
| 归约散射 | 和的一份 $1/k$ 分片 | ZeRO 与 FSDP 中的梯度 |
| 全收集 | 每一个分片，拼接起来 | ZeRO 与 FSDP 中的权重 |
| 全交换（all-to-all） | 来自每块 GPU 的各不相同的一段 | 专家混合（mixture of experts）中的词元路由（token routing）（:numref:`sec_moe`） |

## 显存与通信（Memory and Communication）

我们来预测 36 个块的 GPT 在 FSDP 下、$k = 2$ 块 GPU 上的峰值显存和步时间：每块 GPU 两条长度为 1,024 个词元的序列，并按块做激活检查点（activation checkpointing）（:numref:`subsec_mp-checkpointing`）。

* **显存：** 分片后的训练状态是每块 GPU $16N/2 = 14.3$ GiB。检查点保存的激活大约每词元 1 MiB（2,048 个词元约 2 GiB），再加上当前收集着的一两个块（每个约 0.2 GB），峰值显存最多约 **17 GiB**/GPU——舒适地低于 24 GiB。
* **通信：** 三个集合通信阶段里，每一个都让每块 GPU 发送 $(k-1)S/k$ 字节，于是总的通信时间为

  $$
  t_\textrm{comm} = \frac{3(k-1)}{k}\,S\,\beta_\textrm{link}.
  $$
  :eqlabel:`eq_fsdp_comm`

  注意 FSDP 的关键缩放性质：**再增加 GPU，会把每块 GPU 的状态显存除以 $k$，但每块 GPU 每步发送的字节从 $1.5S$（在 $k = 2$ 时）增长到 $3S$（在很大的 $k$ 时）**。只有每块 GPU 处理更多词元，或者换用更快的互连，才能降低通信在一步里所占的份额。

我们先测量 $\beta_\textrm{link}$，对象是 $k = 2$ 块 GPU 上一次 256 MiB 的全收集：

```{.python .input #sharding-memory-and-communication-1}
%%tab pytorch
GATHER = r'''
import json, torch
import torch.distributed as dist
from d2l import torch as d2l

_, k, device = d2l.init_distributed()
x = torch.zeros(2**26 // k, device=device)  # This GPU's part
y = torch.empty(2**26, device=device)       # 256 MiB, gathered
t = d2l.Benchmark(lambda: dist.all_gather_into_tensor(y, x), repeats=10).time
print(json.dumps({'beta_link': t / ((k - 1) / k * y.nbytes)}))  # Per byte sent
dist.destroy_process_group()
'''
assert d2l.num_gpus() >= k, 'The cells from here on need two GPUs'
beta_link = max(r['beta_link'] for r in d2l.torchrun(GATHER, k))
print(f'bus bandwidth = {1e-9 / beta_link:.1f} GB/s in an all-gather on {k} '
      f'GPUs (beta_link = {1e9 * beta_link:.2f} ns/byte)')
```

```{.python .input #sharding-memory-and-communication-1}
%%tab jax
assert jax.device_count() >= k, 'The cells from here on need two GPUs'
mesh = jax.make_mesh((k,), ('data',), devices=jax.devices()[:k],
                     axis_types=(jax.sharding.AxisType.Auto,))
x = jnp.zeros(2**26, device=NamedSharding(mesh, P('data')))  # 256 MiB
# Asking for the result on every GPU makes the compiler gather the parts
gather = jax.jit(lambda x: x, out_shardings=NamedSharding(mesh, P()))
t = d2l.Benchmark(lambda: gather(x), repeats=10).time
beta_link = t / ((k - 1) / k * x.nbytes)  # Seconds per byte sent per GPU
del x                       # Frees its memory before the training step
print(f'bus bandwidth = {1e-9 / beta_link:.1f} GB/s in an all-gather on {k} '
      f'GPUs (beta_link = {1e9 * beta_link:.2f} ns/byte)')
```

用测得的 $\beta_\textrm{link}$ 以及 RTX 4090 的 82.6 TFLOP/s tf32 峰值（`peak_flops`），可以算出纸面上的预测：每块 GPU 的状态显存（$16N/k$）、通信时间（$3(k-1)S\beta_\textrm{link}/k$），以及带检查点的计算时间（$8NbT/P$）：

```{.python .input #sharding-memory-and-communication-2}
%%tab pytorch, jax
b, T = 2, 1024        # Sequences of T tokens per GPU and step
S = 4 * N             # Bytes of the fp32 weights, and of the gradients
peak_flops = 82.6e12  # tf32 FLOP/s of the RTX 4090
print(f'state per GPU, 16N/k: {16 * N / k / 2**30:.1f} GiB')
print(f'communication, 3(k-1)S beta_link/k: '
      f'{3 * (k - 1) / k * S * beta_link:.1f} s per step')
print(f'arithmetic at the peak, 8N bT/P: '
      f'{8 * N * b * T / peak_flops:.2f} s per step')
```

在经由主机内存（host memory）、总线带宽（bus bandwidth）约 2.2 GB/s 的链路上，每步搬动 $1.5S = 11.5$ GB 大约要 5 s，而 2,048 个词元的算术只花约 0.4 s。因为 0.4 s 的计算藏不住 5 s 的通信，这一步应当大约是 5 s。

## 在两块 GPU 上做分片训练（Sharded Training on Two GPUs）

现在我们在两块 GPU 上跑这个分片后的、36 个块的 GPT 的一步，构造模型时让任何一块 GPU 都不会一次物化全部 28.6 GiB 的状态。

:begin_tab:`pytorch`
在 PyTorch 里，我们在 `'meta'` 设备上构造模型，用 `fully_shard`（来自 `torch.distributed.fsdp`）包住每一个做了检查点的块以及顶层模型，再经 `model.to_empty(device=device)` 只物化这一秩的分片，并就地初始化它们。
:end_tab:

```{.python .input #sharding-memory-and-communication-3}
%%tab pytorch
TRAIN_FSDP = r'''
import json, sys, torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F
from torch.distributed.fsdp import fully_shard
from torch.utils.checkpoint import checkpoint
from d2l import torch as d2l

class Checkpointed(nn.Module):
    """A block whose activations the backward pass recomputes."""
    def __init__(self, blk):
        super().__init__()
        self.blk = blk

    def forward(self, X, **kwargs):
        return checkpoint(self.blk, X, use_reentrant=False, **kwargs)

config, b, T = json.loads(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3])
_, k, device = d2l.init_distributed()
torch.set_float32_matmul_precision('high')  # fp32 products on tf32 cores
torch.manual_seed(0)        # The same seed in every process
with torch.device('meta'):  # Shapes only: no GPU holds the whole model
    model = d2l.GPT(**config)
model.blks = nn.ModuleList(Checkpointed(blk) for blk in model.blks)
for blk in model.blks:      # Each block is gathered and released on its own
    fully_shard(blk)
fully_shard(model)          # The rest: the embeddings and the final norm
model.to_empty(device=device)  # This GPU's shards, not yet initialized
with torch.no_grad():       # Initialize the shards as d2l.GPT does
    for m in model.modules():
        if isinstance(m, nn.RMSNorm):
            m.reset_parameters()
    for emb in (model.token_emb, model.pos_emb):
        nn.init.normal_(emb.weight, std=0.02)
    model.init_weights()
opt = torch.optim.Adam(model.parameters(), lr=1e-4, fused=True)
# The same tokens on every GPU: they only set the shapes of the step
X = torch.randint(0, config['vocab_size'], (b, T), device=device)

def step():
    loss = F.cross_entropy(model(X).flatten(0, 1), X.flatten())
    loss.backward()
    opt.step()
    opt.zero_grad()

step()                      # Warm-up; creates Adam's moment estimates
times = [d2l.Benchmark(step, warmup=0, repeats=1).time for _ in range(3)]
kernels = d2l.kernel_times(step, steps=1)
comm = sum(ms for name, ms in kernels.items() if 'nccl' in name.lower())
print(json.dumps({'peak': torch.cuda.max_memory_allocated(), 'times': times,
                  'comm': comm / 1e3}))
dist.destroy_process_group()
'''
```

:begin_tab:`pytorch`
现在启动 `TRAIN_FSDP`，用 `d2l.torchrun` 跑在 $k$ 个进程上，并从秩 0 收集峰值已分配显存（`peak_bytes`）、步时长（`times`）和 NCCL 通信时间（`comm`）：
:end_tab:

```{.python .input #sharding-memory-and-communication-4}
%%tab pytorch
ranks = d2l.torchrun(TRAIN_FSDP, k, json.dumps(config), b, T)
peak_bytes = max(r['peak'] for r in ranks)
times, comm = ranks[0]['times'], ranks[0]['comm']  # GPU 0
```

:begin_tab:`jax`
在 JAX 里，`fsdp_sharding` 沿每个参数张量第一条能被 $k$ 整除的轴把它分片（`P('data')`），`create` 施加这条分片约束，于是每块 GPU 只初始化 `model` 和 `opt` 中属于自己的分片：
:end_tab:

```{.python .input #sharding-memory-and-communication-5}
%%tab jax
def fsdp_sharding(x):
    """Split the first axis of x whose length k divides across the GPUs;
    replicate x if there is none."""
    for i, n in enumerate(x.shape):
        if n % k == 0:
            return NamedSharding(mesh, P(*[None] * i, 'data'))
    return NamedSharding(mesh, P())

@nnx.jit
def create(key):
    # The key is an argument: XLA would fold a constant key into the program,
    # together with every weight drawn from it, as large constants
    model = d2l.GPT(**config, rngs=nnx.Rngs(key))
    opt = nnx.Optimizer(model, optax.adam(1e-4), wrt=nnx.Param)
    state = nnx.state((model, opt))
    nnx.update((model, opt), jax.lax.with_sharding_constraint(
        state, jax.tree.map(fsdp_sharding, state)))
    return model, opt

model, opt = create(d2l.get_key())  # Each GPU computes only its shards
```

:begin_tab:`jax`
接下来，我们用 `nnx.remat` 把每个块包起来以做激活检查点，并在 `loss_fn` 里把每个块的激活输出约束为保持按批量分片（`data`），使 XLA 自动发出 FSDP 的全收集和归约散射，再把 `model` 和 `opt` 在 `train_step` 里捐献出去，让更新后的状态就地覆盖旧的分片：
:end_tab:

```{.python .input #sharding-memory-and-communication-6}
%%tab jax
data = NamedSharding(mesh, P('data'))     # Split along the batch
block = nnx.remat(lambda blk, H: blk(H))  # Recomputed in the backward pass

def loss_fn(model, X):
    H = model.token_emb(X) + model.pos_emb(jnp.arange(X.shape[1]))
    for blk in model.blks:  # Every block's output stays split by batch
        H = jax.lax.with_sharding_constraint(block(blk, H), data)
    logits = model.token_emb.attend(model.norm(H))
    return optax.softmax_cross_entropy_with_integer_labels(logits, X).mean()

# Donated, the old weights and moment estimates make room for the new ones
@nnx.jit(donate_argnums=(0, 1))
def train_step(model, opt, X):
    loss, grads = nnx.value_and_grad(loss_fn)(model, X)
    opt.update(model, grads)
    return loss
```

:begin_tab:`jax`
在跑这一步之前，我们编译 `train_step`，用的是按批量分片的词元批量 `X`（形状为 $(kb, T)$），并查询 `compiled.memory_analysis()`，以检查捐献状态和临时缓冲区在每块 GPU 上的占用：
:end_tab:

```{.python .input #sharding-memory-and-communication-7}
%%tab jax
X = jax.device_put(jax.random.randint(d2l.get_key(), (k * b, T), 0,
                                      config['vocab_size']), data)
compiled = train_step.lower(model, opt, X).compile()
mem = compiled.memory_analysis()  # Bytes per GPU
print(f'per GPU: weights and moments '
      f'{mem.argument_size_in_bytes / 2**30:.1f} GiB (donated: '
      f'{mem.alias_size_in_bytes / 2**30:.1f} GiB), temporaries '
      f'{mem.temp_size_in_bytes / 2**30:.1f} GiB')
```

:begin_tab:`jax`
为了验证 XLA 发出了预期的 FSDP 集合通信，`collective_megabytes` 解析编译后的 HLO 文本，并按每块 GPU 汇总每种集合通信的结果字节数：
:end_tab:

```{.python .input #sharding-memory-and-communication-8}
%%tab jax
def collective_megabytes(compiled):
    """Megabytes of the results of each kind of collective in a compiled
    program, on one GPU."""
    sizes = collections.Counter()
    for line in compiled.as_text().splitlines():
        # A synchronous collective, or the -done half of an asynchronous
        # pair, whose result type lists only the arrays that it returns
        op = re.search(r' = (.*?) (all-gather|reduce-scatter|all-reduce|'
                       r'all-to-all|collective-permute)(-done)?\(', line)
        for bits, dims in re.findall(r'[a-z]+(\d+)\[([\d,]*)\]',
                                     op[1] if op else ''):
            n = math.prod(int(d) for d in dims.split(',') if d)
            sizes[op[2]] += int(bits) // 8 * n / 1e6
    return dict(sizes)
```

:begin_tab:`jax`
清点 `compiled` 里的集合通信可以确认，`all-gather`（每步两次）和 `reduce-scatter`（每步一次）搬动的字节体积与预测相符：
:end_tab:

```{.python .input #sharding-memory-and-communication-9}
%%tab jax
for kind, mb in sorted(collective_megabytes(compiled).items(),
                       key=lambda kv: -kv[1]):
    print(f'{kind}: {mb / 1e3:.2f} GB')
```

:begin_tab:`jax`
现在我们预热 `train_step`，对三次重复计时，并对这一步做性能分析，记录 NCCL 通信时间（`comm`）和设备峰值显存（`peak_bytes`）：
:end_tab:

```{.python .input #sharding-memory-and-communication-10}
%%tab jax
train_step(model, opt, X).block_until_ready()  # Warm-up, finished
times = [d2l.Benchmark(lambda: train_step(model, opt, X), warmup=0,
                       repeats=1).time for _ in range(3)]
kernels = d2l.kernel_times(lambda: train_step(model, opt, X), steps=1)
comm = sum(ms for name, ms in kernels.items() if 'nccl' in name.lower()) / 1e3
peak_bytes = jax.devices()[0].memory_stats()['peak_bytes_in_use']
```

最后，我们报告测得的每块 GPU 峰值显存、步时长的中位数，以及 GPU 0 花在 NCCL 通信计算核上的时间：

```{.python .input #sharding-memory-and-communication-11}
%%tab pytorch, jax
print(f'per GPU: peak memory {peak_bytes / 2**30:.1f} GiB; '
      f'{np.median(times):.2f} s per step ({min(times):.2f} to '
      f'{max(times):.2f})\nof each step, GPU 0 spends {comm:.2f} s in '
      f'communication kernels')
```

两块 GPU 都以每卡约 16 GiB 的峰值持有这个 36 个块的模型（低于我们 17 GiB 的上界），每步约 5.5 s，GPU 0 把这一步的 90% 以上花在 NCCL 通信计算核上——落在我们 5 s 纸面预测的六分之一以内。在 NVLink 5 上（每个方向 900 GB/s），同样 11.5 GB 的集合通信只花约 13 ms，不到 0.4 s 计算时间的三十分之一。

这个对照也说明*何时*该分片：若一份训练状态连同一个合理的微批量（micro-batch）放得进单块 GPU（例如我们那个 18 个块的 GPT），用数据并行加梯度累积（gradient accumulation）（每个全局步只通信一次）会比在 PCIe 上用 FSDP 快得多，因为后者在每一个微批量上都要把权重重新收集两次。

## 小结

数据并行在每块 GPU 上复制全部 $16N$ 字节的 fp32 Adam 状态。ZeRO 把这份状态划分到 $k$ 块 GPU 上：第 1 阶段分片优化器的矩（$8 + 8/k$ 字节/参数），第 2 阶段再把梯度分片（$4 + 12/k$ 字节/参数），两者每步搬动的字节都与一次环全归约完全相同，为 $2(k-1)S/k$。第 3 阶段（FSDP）把权重也分片（$16/k$ 字节/参数），为前向传播和反向传播收集每个块的权重，并以数据并行通信量的 $1.5\times$ 对梯度做归约散射（每块 GPU $3(k-1)S/k$ 字节）。分片使两块 24 GiB 的 GPU 能够训练一个 36 个块的 GPT，而它那 28.6 GiB 的状态在任何一块卡上都放不下。

## 练习

1. **分片的代价。** ● 以 $S = 4N$ 为单位，数一数每块 GPU、每一步的通信；它是一整份 fp32 权重或梯度的字节数。
    1. ZeRO 第 3 阶段的一种变体，把每个收集到的块从它的前向传播一直留在显存里，直到它的反向传播结束。这省掉了哪一种集合通信，又放弃了 :numref:`tab_mgp-zero` 里的多少显存节省？
    1. 混合精度（mixed precision）的 FSDP 以 bf16 全收集权重、以 bf16 归约散射梯度，同时每块 GPU 的主权重（master weight）和 Adam 分片仍保持 fp32。把它每步传输的字节与 fp32 的数据并行比较，并把它的每参数显存与 :numref:`tab_mgp-zero` 的最后一行比较。
    1. 对 $k = 2$ 块 GPU 上的 36 个块 GPT，在测得的 $\beta_\textrm{link}$ 下，一步需要每块 GPU 多少个词元，才能让带检查点的计算（83 TFLOP/s 下每词元 $8N$ 次浮点运算）与通信时间 :eqref:`eq_fsdp_comm` 持平？这些激活放得进这张卡吗？为什么当 FSDP 在每个微批量上都重新收集权重时，梯度累积帮不上忙？

:begin_tab:`pytorch`
2. [extended] **分片的优化器状态。** ● 手工实现 ZeRO 第 1 阶段 :cite:`Rajbhandari.Rasley.Ruwase.ea.2020`，从 `TRAIN_DDP`（:numref:`sec_multi_gpu_concise`）和 `torch.optim.Adam` 出发。
    1. 把参数张量划分到各秩，使每个秩大约拥有 $1/k$ 的参数，并且只在它拥有的张量上跑 Adam，再用 `dist.broadcast` 从拥有者广播每个更新后的张量。验证若干步之后参数与完整的 DDP Adam 相符，并与 `torch.distributed.optim.ZeroRedundancyOptimizer` 比较。
    1. 在 $k = 2$ 与 $k = 4$ 下，测量分片与不分片时的已分配显存和峰值显存，并把 DDP 全归约加上拥有者广播所发送的总字节，与第 1 阶段的归约散射加全收集比较。

3. [code] **张量并行对数据并行。** ● 考虑 MLP 块 $\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}_1)\mathbf{W}_2$，其中 $\mathbf{X} \in \mathbb{R}^{n \times d}$，$\mathbf{W}_1 \in \mathbb{R}^{d \times 4d}$，$\mathbf{W}_2 \in \mathbb{R}^{4d \times d}$，跨 $k$ 台设备。张量并行（tensor parallelism）（:numref:`fig_splitting`，:cite:`shoeybi2019megatron`）把 $\mathbf{W}_1$ 按列切开、把 $\mathbf{W}_2$ 按行切开。
    1. 证明每台设备都能在不通信的情况下算出一份部分的 $n \times d$ 输出，并且把 $k$ 份部分输出加起来就得到 $\mathbf{Y}$。前向传播需要哪一种集合通信，反向传播为了 $\nabla_{\mathbf{X}}$ 又需要哪一种？
    1. 比较张量并行与数据并行下每台设备、每一步发送的值，并求出词元数 $n$ 的下界：低于它时张量并行发送的数据更少。为什么张量并行仍然被限制在节点内很快的 NVLink 域里？
    1. 用 `parallelize_module` 配上 `ColwiseParallel()` 和 `RowwiseParallel()`，放在一维的 `DeviceMesh` 上，并用 `CommDebugMode` 数一数前向与反向的集合通信。
   :exlabel:`ex_mgp-tensor`
:end_tab:

:begin_tab:`jax`
2. [extended] **分片的优化器状态。** ● 用声明的方式实现 ZeRO 第 1 阶段 :cite:`Rajbhandari.Rasley.Ruwase.ea.2020`，从 `train_step`（:numref:`sec_multi_gpu_concise`）和 `optax.adam` 出发。模型参数保持复制（`P()`），放置 `nnx.state(opt)` 的叶子时用 `fsdp_sharding`。
    1. 保证参数在 `train_step` 结束时仍然复制，如有需要经 `jax.sharding.reshard`，并验证多步的参数更新与复制的 Adam 相符。
    1. 用 `collective_megabytes` 检查编译后的这一步，并在 $k = 2$ 与 $k = 4$ 下把它的集合通信以及存活/峰值显存与 :numref:`tab_mgp-zero` 比较。

3. [code] **张量并行对数据并行。** ● 考虑 MLP 块 $\mathbf{Y} = \phi(\mathbf{X}\mathbf{W}_1)\mathbf{W}_2$，其中 $\mathbf{X} \in \mathbb{R}^{n \times d}$，$\mathbf{W}_1 \in \mathbb{R}^{d \times 4d}$，$\mathbf{W}_2 \in \mathbb{R}^{4d \times d}$，跨 $k$ 台设备。张量并行（:numref:`fig_splitting`，:cite:`shoeybi2019megatron`）把 $\mathbf{W}_1$ 按列切开（`P(None, 'data')`）、把 $\mathbf{W}_2$ 按行切开（`P('data', None)`）。
    1. 证明每台设备都能在不通信的情况下算出一份部分的 $n \times d$ 输出，并且把 $k$ 份部分输出加起来就得到 $\mathbf{Y}$。前向传播需要哪一种集合通信，反向传播为了 $\nabla_{\mathbf{X}}$ 又需要哪一种？
    1. 比较张量并行与数据并行下每台设备、每一步发送的值，并求出词元数 $n$ 的下界：低于它时张量并行发送的数据更少。为什么张量并行仍然被限制在节点内很快的 NVLink 域里？
    1. 用 `P(None, 'data')` 放置 $\mathbf{W}_1$，用 `P('data', None)` 放置 $\mathbf{W}_2$，把 $\mathbf{X}$ 复制到一张 `Auto` 网格上，对前向传播和反向传播做 jit，并检查发出的集合通信。
   :exlabel:`ex_mgp-tensor`
:end_tab:

4. **预取下一个块。** 在 FSDP 下的前向传播里，设 $g$ 为一个块的全收集时间，$c$ 为它的计算时间。没有重叠时，$L$ 个块耗时 $L(g + c)$；预取会发出块 $l + 1$ 的全收集，与此同时块 $l$ 在计算。
    1. 证明预取把前向传播的时间降到 $g + (L-1)\max(g, c) + c$，并解释为什么没有任何调度能好过 $L\max(g, c)$。
    1. 算出 $g$ 和 $c$：对象是 36 个块的 GPT 里的一个块（$50$ M 个参数，每块 GPU 2,048 个词元，83 TFLOP/s），链路是我们的 PCIe 对 NVLink 5（900 GB/s），并说明预取在每一种互连上省下多少。

[讨论](https://d2l.discourse.group/t/36886)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §13.7]{.kicker}

ZeRO 与完全分片的数据并行（FSDP）（ZeRO and Fully Sharded Data Parallelism (FSDP)）<br>**16N 的状态瓶颈 · ZeRO 第 1–3 阶段 · 全收集与归约散射 · FSDP 的生命周期 · 通信对显存**
:::
:::

::: {.slide title="何时仅 16N 的参数状态就超过 GPU 显存（When the 16N Parameter State Alone Exceeds GPU Memory）"}
[动机]{.kicker}

把我们 10 亿参数的 GPT 从 $18$ 个块加倍到 $36$ 个块（宽度 $d = 2048$），得到一个 $1.92\text{B}$ 参数的模型，它的 `float32` Adam 状态（$16N$ 字节）不再放得进一块 $24\text{ GiB}$ 的 RTX 4090：

@!sharding-sharding-the-training-state-2

- **为什么数据并行帮不上忙：** 标准的 DDP 在每块 GPU 上复制全部 $16\text{ B/param}$（$28.6\text{ GiB}$），于是四块 $24\text{ GiB}$ 的卡在处理任何一个词元之前就耗尽显存，和一块卡一样。
:::

::: {.slide title="为什么把状态复制到 k 块 GPU 上是冗余的（Why Replicating State Across k GPUs Is Redundant）"}
[核心观察]{.kicker}

::: {.cols .vc}
::: {.col}
- **权重（$\mathbf{W}_\ell$，$4\text{ B/param}$）：** 只在块 $\ell$ 执行它的前向传播或反向传播时才需要。
- **梯度（$\nabla\mathbf{W}_\ell$，$4\text{ B/param}$）：** 只从块 $\ell$ 的反向传播起、直到优化器那一步才需要。
- **Adam 的矩（$\mathbf{m}, \mathbf{v}$，$8\text{ B/param}$）：** **只在这一步末尾的逐元素 Adam 更新里**被碰到——$k$ 块 GPU 中的每一块只需拥有并更新参数的 $1/k$。
:::

::: {.col .fig .big}
@fig:ch13-perf-state-lifetime
:::
:::
:::

::: {.slide title="ZeRO 的三个阶段：每块 GPU 的显存对阶段（The Three ZeRO Stages: Memory per GPU vs. Stage）"}
[ZeRO 的分类]{.kicker}

::: {.cols .vc}
::: {.col}
- **ZeRO-1（$8 + 8/k\text{ B/param}$）：** 把 Adam 的矩 $\mathbf{m}, \mathbf{v}$ 分到 $k$ 块 GPU 上（$21.4\text{ GiB}$，在 $k=2$ 时，针对我们这个 $1.92\text{B}$ 的 GPT）。
- **ZeRO-2（$4 + 12/k\text{ B/param}$）：** 把矩和梯度一起分片（$17.9\text{ GiB}$，在 $k=2$ 时），通信量与 DDP 相同，为 $2\,\frac{k-1}{k}S$。
- **ZeRO-3 / FSDP（$16/k\text{ B/param}$）：** 把权重、梯度和矩都分片（$14.3\text{ GiB}$，在 $k=2$ 时，留下 $\sim 10\text{ GiB}$ 给激活）。
:::

::: {.col .fig .big}
@fig:ch13-perf-zero-stages
:::
:::
:::

::: {.slide title="分片训练背后的集合通信原语（Collective Primitives Behind Sharded Training）"}
[集合通信]{.kicker}

::: {.cols .vc}
::: {.col}
- **环全归约 = 归约散射 + 全收集：** 把一次 $\frac{2(k-1)}{k}S$ 的求和拆成两次半程集合通信，每一次 $\frac{k-1}{k}S$ 字节。
- **归约散射（$\text{Full } S \to \text{Summed } S/k$）：** 跨 GPU 把梯度加总，并把分片 $j$ 交给拥有它的 GPU $j$。
- **全收集（$\text{Shard } S/k \to \text{Full } S$）：** 恰好在某一层之前，或在一次分片的优化器更新之后，在各 GPU 上重建全部权重。
:::

::: {.col .fig .big}
@fig:ch13-perf-four-collectives
:::
:::
:::

::: {.slide title="ZeRO 第 1 阶段：分片优化器的矩，通信不额外增加（ZeRO Stage 1: Sharding Optimizer Moments at Free Comm）"}
[ZeRO 第 1 阶段]{.kicker}

::: {.cols .vc}
::: {.col}
- **把 Adam 插进全归约的两半之间：**（1）对梯度做归约散射（$\frac{k-1}{k}S$），（2）更新拥有的 $1/k$ 权重，所用的是拥有的 $1/k$ Adam 矩，（3）全收集更新后的权重（$\frac{k-1}{k}S$）。
- **不增加任何通信字节：** 每块 GPU 的总流量是 $\frac{2(k-1)}{k}S$，与标准 DDP 相同，同时把 Adam 状态的显存削减 $k\times$。
:::

::: {.col .fig .big}
@fig:ch13-perf-zero1-pipeline
:::
:::
:::

::: {.slide title="ZeRO 第 2 阶段：把梯度的归约散射流式做完（ZeRO Stage 2: Streaming Reduce-Scatter of Gradients）"}
[ZeRO 第 2 阶段]{.kicker}

为什么要把全部 $4N$ 字节的梯度留到反向传播结束，如果每块 GPU 只更新参数的 $1/k$？**ZeRO 第 2 阶段**把梯度的释放融合进反向传播：

- **在 `backward()` 期间装桶的归约散射：** 反向传播一对某个块或某个桶算完梯度，各 GPU 就立刻对该桶发起一次**归约散射**。
- **立刻释放不属于自己的分片：** 每块 GPU 只保留它拥有的、求和后的 $1/k$ 梯度切片，并在下一个反向块运行之前立刻释放其余的 $(k-1)/k$ 梯度切片。
- **通信量与 DDP 相同：** 跨整个反向传播以及步后的权重全收集，每块 GPU 仍然一共发送 $\frac{2(k-1)}{k}S$ 字节，同时从不一上来就物化完整的 $4N$ 梯度张量。
:::

::: {.slide title="ZeRO 第 3 阶段（FSDP）：按块收集权重再释放（ZeRO Stage 3 (FSDP): Block Weight Gather and Release）"}
[完全分片的数据并行]{.kicker}

![](../img/mdl-perf-fsdp-lifecycle.svg){width=72%}

- **把权重分片（总状态 $16N/k$）：** 两次使用之间，每块 GPU 只存每个块权重的 $1/k$。
- **每个块的生命周期：** 在**前向传播**里、块 $\ell$ 运行之前，一次**全收集**在临时缓冲区里拼出它的全部权重，块 $\ell$ 一结束就释放。在**反向传播**里，第二次**全收集**重新拼出块 $\ell$ 的权重，接着对块 $\ell$ 的梯度做**归约散射**，并立刻释放权重。
:::

::: {.slide title="FSDP 的通信代价：数据并行体积的 1.5 倍（FSDP Communication Cost: 1.5× Data-Parallel Volume）"}
[通信模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$t_{\textrm{comm (FSDP)}} \;=\; \frac{3(k-1)}{k}\,S\,\beta_{\textrm{link}}$$

- **$1.5\times$ 的 DDP 流量：** 因为 FSDP 在前向传播之后释放收集到的权重，它在反向传播里多付一次全收集（$3$ 个集合通信阶段，对 $2$ 个）。
- **$k$ 增长时的缩放律：** 增加 GPU 会把稳态显存除下去（$16N/k \downarrow$），而每块 GPU 的通信从 $1.5\,S$（$k=2$）增长到 $3S$（$k \to \infty$）。
:::

::: {.col .fig}
@fig:ch13-perf-fsdp-comm-scaling
:::
:::
:::

::: {.slide title="在两块 RTX 4090 上测量全收集带宽（Measuring All-Gather Bandwidth on Two RTX 4090s）"}
[链路标定]{.kicker}

在 $k = 2$ 块 GPU 上跑我们这个 36 个块的 GPT 之前，我们标定 $\beta_{\textrm{link}}$，对象是两块 RTX 4090 上一次 $256\text{ MiB}$ 的全收集：

@!sharding-memory-and-communication-1

- **经主机中转的链路速率前后一致：** 每块 GPU 发送 $(k-1)/k = 1/2$，占这份 $256\text{ MiB}$ 的输出（$128\text{ MiB}$），总线带宽为 $\sim 2.2\text{--}2.3\text{ GB/s}$（$\beta_{\textrm{link}} \approx 0.43\text{--}0.45\text{ ns/B}$），与 §{sec_multi_gpu_concise} 里裸全归约的链路速率相符。
:::

::: {.slide title="预测 19 亿参数 GPT 的显存、通信与计算（Predicting Memory, Comm, and Compute for the 1.9B GPT）"}
[步的预测]{.kicker}

现在我们预测一步 FSDP 的峰值显存、通信时间和计算时间：我们这个 36 个块、$1.92\text{B}$ 参数的 GPT（$S = 4N = 7.7\text{ GB}$），在 $k = 2$ 块 GPU 上，每块 GPU $b = 2$ 条长度为 $T = 1{,}024$ 个词元的序列，并按块做激活检查点：

@!sharding-memory-and-communication-2

- **显存预测（$\le 17\text{ GiB} < 24\text{ GiB}$）：** 分片状态 $16N/2 = 14.3\text{ GiB}$ + 检查点保存的激活（$\sim 1\text{ MiB/token} \times 2{,}048 \approx 2\text{ GiB}$）+ 1–2 个正活着的已收集块（$\sim 0.4\text{ GiB}$）$\approx 16.7\text{ GiB}$。
- **时间预测（通信 $\sim 5\text{ s}$ 对计算 $0.4\text{ s}$）：** 在 $k = 2$ 时，每块 GPU 发送 $1.5\,S = 11.5\text{ GB}$，走的是 $2.2\text{ GB/s}$ 的 PCIe 链路（$\sim 5.0\text{ s}$），盖过了 $0.4\text{ s}$ 的 `tf32` 算术（带检查点时每词元 $8N$ 次浮点运算）。
:::

::: {.slide title="PyTorch 里的 meta 设备初始化与 fully_shard（Meta-Device Initialization and fully_shard in PyTorch）" only="pytorch"}
[PyTorch 中的 FSDP]{.kicker}

为了避免在启动时于任何一块 GPU 上分配全部 $28.6\text{ GiB}$ 的状态，我们在零显存的 `'meta'` 设备上构造模型，用 `fully_shard` 把每个块分片，再经 `to_empty` 只物化本地分片：

```{.python #sharding-exercises-1}
with torch.device('meta'):      # zero-memory shape/dtype construction
    model = d2l.GPT(**config)
for blk in model.blks:          # unit of all-gather & release: 1 Transformer block
    fully_shard(blk)
fully_shard(model)              # shard remaining embeddings and final RMSNorm
model.to_empty(device=device)   # allocate only this rank's 1/k parameter shards
...                             # initialize local shards in-place
opt = torch.optim.Adam(model.parameters(), lr=1e-4, fused=True)
```

- **为什么 `fully_shard` 要逐个包住每个块：** 在块的边界上包，保证一次只全收集一个 $50\text{M}$ 参数的块（$\sim 200\text{ MB}$），而不是整个 $1.92\text{B}$ 参数的模型。
:::

::: {.slide title="避免多进程 FSDP 启动时主机内存耗尽（Avoiding Host OOM During Multi-Process FSDP Startup）" only="pytorch"}
[初始化的纪律]{.kicker}

当 `torchrun` 在一台主机上拉起 $k$ 个工作进程时，朴素的模型初始化会在 FSDP 甚至还没开始之前，就让主机内存或 GPU 显存崩溃：

- **陷阱 1——在 GPU 上物化，时机是 `fully_shard` 之前：** 调用 `d2l.GPT(**config).to(device)`，并且是在 `fully_shard` 之前，会在卡上分配 $4N = 7.7\text{ GB}$；对更大的模型（$7\text{B+}$），这会立刻触发 CUDA 的显存不足。
- **陷阱 2——主机内存里的 $k$ 份拷贝：** 若全部 $k = 8$ 个进程同时在 CPU 内存里构造并初始化一个 $30\text{ GB}$ 的模型，它们会吃掉 $8 \times 30 = 240\text{ GB}$ 的主机内存。
- **生产环境的做法：** 在 `torch.device('meta')` 上构造 $\to$ 按块施加 `fully_shard` $\to$ 用 `model.to_empty(device=device)` 分配本地 $1/k$ 的 GPU 存储 $\to$ 直接把检查点初始化或流入分片后的 `DTensor`。
:::

::: {.slide title="JAX 里声明式的参数与激活分片（Declarative Parameter and Activation Sharding in JAX）" only="jax"}
[JAX 中的 FSDP]{.kicker}

在 JAX 里，FSDP 不需要手写任何全收集或归约散射的代码：我们沿每个参数张量第一条能被 $k$ 整除的轴把它分片（`fsdp_sharding`），并把每个块的激活输出约束为保持按批量分片（`P('data')`）：

::: {.cols .vc}
::: {.col}
```{.python #sharding-exercises-2}
def fsdp_sharding(x):  # shard first axis divisible by k
    for i, n in enumerate(x.shape):
        if n % k == 0:
            return NamedSharding(
                mesh, P(*[None] * i, 'data'))
    return NamedSharding(mesh, P())
```

- 因为块的权重沿 `'data'` 分片，块的激活*也*沿 `'data'` 分片，XLA 会在矩阵乘之前自动发出该块权重的全收集，并在反向传播里对其权重梯度做归约散射。
:::

::: {.col .fig}
@!sharding-memory-and-communication-9

- **流量分毫不差：** 在 HLO 的结果大小里（发送字节数的 $2 \times$，在 $k=2$ 时），全收集产生 $2S \approx 15.0\text{ GB}$（发送 $S = 7.5\text{ GB}$），归约散射产生 $S/2 \approx 3.8\text{ GB}$（发送 $3.8\text{ GB}$），合计 $11.3\text{ GB} \approx 1.5\,S$。
:::
:::
:::

::: {.slide title="检查 XLA 计划的每块 GPU 显存与捐献（Inspecting XLA's Planned Per-GPU Memory and Donation）" only="jax"}
[编译器的显存计划]{.kicker}

在跑任何一步之前查询 `compiled.memory_analysis()`，可以确认 XLA 的静态显存计划舒适地放进每块 GPU $24\text{ GiB}$ 以内：

@!sharding-memory-and-communication-7

- **缓冲区捐献（`donate_argnums=(0, 1)`）：** 把旧的分片权重和 Adam 矩缓冲区（$10.7\text{ GiB} = 12N/2$）标成可以就地复用，以容纳更新后的状态；没有缓冲区捐献时，优化器更新期间同时持有新旧两份状态需要 $2 \times 10.7 = 21.4\text{ GiB}$，并会触发显存不足。
:::

::: {.slide title="测得的 FSDP 步：峰值 16 GiB，90% 是通信（Measured FSDP Step: 16 GiB Peak, 90% Communication）"}
[实验核对]{.kicker}

跑我们这个 36 个块、$1.92\text{B}$ 参数 GPT 的一步，用的是两块 $24\text{ GiB}$ 的 RTX 4090，同时确认了显存和计时这两项预测：

@!sharding-memory-and-communication-11

- **显存放得下：** 每块 GPU 的峰值是 **$\sim 16\text{ GiB}$**（低于我们 $17\text{ GiB}$ 的上界），训练的是一个状态为 $28.6\text{ GiB}$ 的模型，任何一块卡都单独放不下。
- **在 PCIe 上通信占主导：** 每步 **$\sim 5.5\text{ s}$**，GPU 0 把这一步的 **$90\%$ 以上（$\sim 5.0\text{ s}$）花在 NCCL 通信计算核里**，算术只占 $\sim 0.4\text{ s}$。
:::

::: {.slide title="经主机中转的 PCIe 上的 FSDP 对 NVLink 5 互连（FSDP Over Host-Staged PCIe vs. NVLink 5 Fabrics）"}
[对互连的敏感]{.kicker}

::: {.cols .vc}
::: {.col}
- **经主机中转的 PCIe 4.0（$\sim 2.2\text{ GB/s}$）：** 搬动 $1.5\,S = 11.5\text{ GB}$ 要 $\sim 5.0\text{ s}$，而计算是 $0.40\text{ s}$，于是这一步深陷链路受限（计算份额 $\sim 7\%$）。
- **NVLink 4/5（$450\text{--}900\text{ GB/s}$）：** 同样的 $11.5\text{ GB}$ 在 $13\text{--}26\text{ ms}$ 内做完，低于那些 GPU 上整步的计算时间（在 B200/H100 的 `bf16` 峰值下为 $14\text{--}32\text{ ms}$）。
- **块的预取：** 把块 $\ell+1$ 的全收集与块 $\ell$ 的计算重叠，当 $g \le c$ 时，通信被完全藏住。
:::

::: {.col .fig .big}
@fig:ch13-perf-fsdp-prefetch
:::
:::
:::

::: {.slide title="何时分片，何时用梯度累积来复制（When to Shard vs. Replicate with Gradient Accumulation）"}
[决策指南]{.kicker}

::: {.cols .vc}
::: {.col}
- **当 $16N$ 放得下时（例如 10 亿参数的 GPT 放在 $24\text{ GiB}$ 上）：** 用 **DDP + 梯度累积**——全部 $m$ 个微批量做完之后，GPU **每个全局步只通信一次**。
- **为什么 FSDP 在累积的步上、在 PCIe 上吃亏：** FSDP 在每个块之后释放权重，迫使它在**每一个微批量上都把全部权重重新收集两次**（多出 $2m\times$ 的 PCIe 流量）。
- **升级的阶梯：** DDP $\to$ ZeRO-1/2 $\to$ 只有在显存要求迫使时才用 ZeRO-3（FSDP）。
:::

::: {.col .fig .big}
@fig:ch13-perf-ddp-vs-fsdp-decision
:::
:::
:::

::: {.slide title="概念检查：ZeRO 的显存、FSDP 的流量与链路（Concept Check: ZeRO Memory, FSDP Traffic, and Links）"}
[自测]{.kicker}

算出三种分片情形（$S = 4N$：一整份 `float32` 权重或梯度拷贝的字节数）：

1. $N = 4 \times 10^9$ 个参数（$16N = 64\text{ GB}$ 的 `float32` Adam 状态），在 $k = 4$ 块 GPU 上：反向传播之后，在 **DDP**、**ZeRO-1**、**ZeRO-2** 和 **ZeRO-3（FSDP）** 下，每块 GPU 持有多少 GB 的状态？
2. 混合精度的 FSDP 保留它的 `float32` 分片，但以 `bfloat16`（$2\text{ B}$）全收集权重、归约散射梯度。与 `float32` 的 DDP 相比，它每步、每块 GPU 传输多少字节？
3. 把 FSDP 从 $k = 2$ 块 GPU 扩到 $k = 64$ 块 GPU 时，每块 GPU 的状态显存按什么倍数变化，每步、每块 GPU 的通信量又按什么倍数变化？

::: {.d2l-note .fragment .fade-up}
**解答：**

1. **DDP（$16N$）：** $\mathbf{64\text{ GB}}$；**ZeRO-1（$(8 + 8/k)N = 10N$）：** $\mathbf{40\text{ GB}}$；**ZeRO-2（$(4 + 12/k)N = 7N$）：** $\mathbf{28\text{ GB}}$；**ZeRO-3 / FSDP（$16N/k = 4N$）：** 每块 GPU $\mathbf{16\text{ GB}}$。
2. **比 `float32` 的 DDP 流量更少：** 把集合通信的数据类型减半为 `bfloat16`，会把 $S_{\textrm{comm}}$ 从 $4N \to 2N = S/2$ 减半，于是 3 个 FSDP 阶段搬动 $\frac{3(k-1)}{k} \frac{S}{2} = \mathbf{1.5\,\frac{k-1}{k}S}$ 字节（少 $25\%$ 的字节，相对 `float32` DDP 的 $\frac{2(k-1)}{k}S$）。
3. **显存下降 $32\times$**（$16N/2 \to 16N/64$），而**每块 GPU 的通信增长近 $2\times$**（从 $3(1/2)S = 1.5\,S$ 在 $k=2$ 时，到 $3(63/64)S \approx 2.95\,S$ 在 $k=64$ 时）。
:::
:::

::: {.slide title="小结：ZeRO 第 1–3 阶段与 FSDP 的权衡（Summary: ZeRO Stages 1–3 and FSDP Trade-Offs）"}
[要点]{.kicker}

| 策略 | 在 $k$ 块 GPU 上分片的内容 | 每参数显存（`fp32` Adam） | 每步的集合通信 | 每块 GPU 发送的字节（$S = 4N$） |
| :--- | :--- | :---: | :--- | :---: |
| **标准 DDP** | 只有小批量 | $16\text{ B}$ | 1 次全归约 | $\frac{2(k-1)}{k}S < 2S$ |
| **ZeRO 第 1 阶段** | 优化器的矩（$\mathbf{m}, \mathbf{v}$） | $8 + \frac{8}{k}\text{ B}$ | 1 次归约散射 + 1 次全收集 | $\frac{2(k-1)}{k}S < 2S$ |
| **ZeRO 第 2 阶段** | 矩 + 梯度（$\nabla \mathbf{W}$） | $4 + \frac{12}{k}\text{ B}$ | 装桶的归约散射 + 1 次全收集 | $\frac{2(k-1)}{k}S < 2S$ |
| **ZeRO 第 3 阶段（FSDP）** | 矩 + 梯度 + 权重（$\mathbf{W}$） | **$\frac{16}{k}\text{ B}$** | 2 次全收集 + 1 次归约散射 | **$\frac{3(k-1)}{k}S < 3S$** |
| **`bf16` 通信的 FSDP** | 全部状态（主分片为 `fp32`） | $\frac{16}{k}\text{ B}$（外加正活着的块） | 2 次 `bf16` 全收集 + 1 次 `bf16` 归约散射 | $\frac{1.5(k-1)}{k}S < 1.5S$ |
