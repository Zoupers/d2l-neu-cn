# 从原理出发的多 GPU（Multi-GPU from First Principles）
:label:`sec_multi_gpu`

到目前为止，每一次训练都只用一块 GPU，尽管我们的构建工作站上有四块。用满全部 $k$ 块 GPU 的最简单办法是数据并行（data parallelism）：给每块 GPU 一份完整的模型（model）副本（replica），以及每个小批量（minibatch）的 $1/k$，用一次全归约（allreduce）把由此得到的梯度（gradient）跨 GPU 加总，再在每张卡上施加同一个参数（parameter）更新。

在我们的工作站上，GPU 之间的通信经 PCIe 4.0 走，并经由主机内存（host DRAM）中转（:numref:`subsec_hw-interconnects`），每条链路（link）的标称上限是 32 GB/s——大约比一块卡 1 TB/s 的板载显存慢 $30\times$。第二块 GPU 能缩短一步（step），仅当它接手的计算比它额外带来的梯度交换以及主机派发开销（host dispatch overhead）更长。本节我们手工搭起数据并行，推导集合通信（collective communication）库所用的环全归约（ring allreduce）算法，并构造一个代价模型（cost model），用分别测得的常数预测多 GPU 的步时间。我们在 Fashion-MNIST 上的 LeNet 上检验这个模型：它的步极短，把固定的主机开销和通信开销暴露得很清楚。

```{.python .input #multiple-gpus-multi-gpu-from-first-principles}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #multiple-gpus-multi-gpu-from-first-principles}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #multiple-gpus-multi-gpu-from-first-principles-1}
%%tab pytorch
import os
import time
# Detach PyTorch's profiler from the GPU when a profile ends; without this,
# every kernel launch after the first profile stays about 30% slower
os.environ['TEARDOWN_CUPTI'] = '1'
```

```{.python .input #multiple-gpus-multi-gpu-from-first-principles-1}
%%tab jax
import time
from functools import partial
from jax.flatten_util import ravel_pytree
from jax.sharding import NamedSharding, PartitionSpec as P
```

:begin_tab:`pytorch`
在 PyTorch 中，我们还打开 tf32 矩阵乘法，并对 cuDNN 卷积（convolution）做自动调优（autotuning），使形状固定的计算核（kernel）跑在稳态速度上：
:end_tab:

```{.python .input #multiple-gpus-multi-gpu-from-first-principles-2}
%%tab pytorch
torch.set_float32_matmul_precision('high')
torch.backends.cudnn.benchmark = True  # Time convolution algorithms per shape
```

## 三种切分方式（Three Ways to Split）
:label:`subsec_mg-splitting`

模型及其小批量可以用三种基本方式划分到各设备（device）上（:numref:`fig_splitting`）：

* **数据并行**在每台设备上复制模型，把小批量分到各设备，每步把梯度加总一次。凡是放得进单块 GPU 的模型都可以这样做，不过每台设备仍持有全部 $16N$ 字节的 fp32 Adam 训练状态（training state）（:numref:`sec_memory_precision`）。
* **流水线并行（pipeline parallelism）**把层（layer）的堆叠分到各设备，在阶段（stage）边界把激活（activation）向前传、把梯度向后传（练习 :exref:`ex_mg-pipeline`）。
* **张量并行（tensor parallelism）**把各个权重（weight）矩阵分到各设备（如同 2012 年把 AlexNet 分到两块 3 GB 的 GPU 上 :cite:`Krizhevsky.Sutskever.Hinton.2012`），每层通信若干次（:numref:`sec_sharding` 中的练习 :exref:`ex_mgp-tensor`）。

![把模型切到两台设备上的三种方式，每台设备的格子用各自的颜色：复制模型并切分批量（batch）（数据并行）；切分层的堆叠（流水线并行）；切分每一层的宽度（张量并行）。](../img/mdl-perf-splitting.svg)
:label:`fig_splitting`

## 手工实现的数据并行（Data Parallelism by Hand）
:label:`subsec_mg-byhand`

$k$ 台设备上的一步数据并行有四个阶段（:numref:`fig_data_parallel`）：把小批量切成 $k$ 个等大的分片（shard）；在每台设备上计算该分片的梯度；用一次全归约把 $k$ 份梯度加总，使每台设备都持有这个和；再在每台设备上施加同一个参数更新。因为所有副本从相同的参数出发，并施加相同的更新，它们保持同步，而无需再拷贝权重。

![两块 GPU 上的一步数据并行。切分小批量，在每个副本上运行相同的前向传播（forward pass）和反向传播（backward pass），用一次全归约把梯度加总，再在各处施加同一个更新。](../img/mdl-perf-data-parallel.svg)
:label:`fig_data_parallel`

### 模型与数据（The Model and the Data）

我们把 LeNet（:numref:`sec_lenet`，使用修正线性单元（rectified linear unit, ReLU）激活与 He 初始化（He initialization））写成显式参数张量（tensor）列表的函数，使每一次跨设备拷贝都看得见。它的 61,706 个 fp32 参数占 247 KB，60,000 张 Fashion-MNIST 训练图像占 188 MB——小到足以在每块 GPU 上留一份数据集（dataset）拷贝，于是主机的数据加载不会进入我们的计时。

```{.python .input #multiple-gpus-data-parallelism-by-hand-1}
%%tab pytorch
def new_params():
    """LeNet's parameters on the CPU: He-initialized weights, zero biases."""
    params = []
    for shape in [(6, 1, 5, 5), (16, 6, 5, 5), (120, 400), (84, 120),
                  (10, 84)]:
        fan_in = math.prod(shape[1:])
        params += [torch.randn(shape) * math.sqrt(2 / fan_in),
                   torch.zeros(shape[0])]
    return params

def lenet(params, X):
    W1, b1, W2, b2, W3, b3, W4, b4, W5, b5 = params
    H = F.avg_pool2d(F.relu(F.conv2d(X, W1, b1, padding=2)), 2)
    H = F.avg_pool2d(F.relu(F.conv2d(H, W2, b2)), 2).flatten(1)
    H = F.relu(F.linear(H, W3, b3))
    H = F.relu(F.linear(H, W4, b4))
    return F.linear(H, W5, b5)

def to_device(split, device):
    """A whole Fashion-MNIST split on `device`: images in [0, 1], labels."""
    return split.data.to(device).unsqueeze(1) / 255, split.targets.to(device)
```

```{.python .input #multiple-gpus-data-parallelism-by-hand-1}
%%tab jax
def new_params(key):
    """LeNet's parameters: He-initialized weights, zero biases."""
    shapes = [(5, 5, 1, 6), (5, 5, 6, 16), (400, 120), (120, 84), (84, 10)]
    params = []
    for key, shape in zip(jax.random.split(key, len(shapes)), shapes):
        fan_in = math.prod(shape[:-1])
        params += [jax.random.normal(key, shape) * math.sqrt(2 / fan_in),
                   jnp.zeros(shape[-1])]
    return params

def lenet(params, X):
    W1, b1, W2, b2, W3, b3, W4, b4, W5, b5 = params
    conv = lambda X, W, padding: jax.lax.conv_general_dilated(
        X, W, (1, 1), padding, dimension_numbers=('NHWC', 'HWIO', 'NHWC'))
    pool = lambda X: nnx.avg_pool(X, (2, 2), strides=(2, 2))
    H = pool(jax.nn.relu(conv(X, W1, ((2, 2), (2, 2))) + b1))
    H = pool(jax.nn.relu(conv(H, W2, 'VALID') + b2)).reshape(X.shape[0], -1)
    H = jax.nn.relu(H @ W3 + b3)
    H = jax.nn.relu(H @ W4 + b4)
    return H @ W5 + b5

def to_device(split, sharding):
    """A whole Fashion-MNIST split placed by `sharding`: images in [0, 1],
    labels."""
    X, y = split
    return jax.device_put((X[..., None] / np.float32(255),
                           y.astype(np.int32)), sharding)
```

我们先确认至少有两块 GPU，把 Fashion-MNIST 的训练划分复制到两台设备上（`train_data`），并为下面的全部实验抽取一份共用的参数初始化（initialization）`base`：

```{.python .input #multiple-gpus-the-model-and-the-data-1}
%%tab pytorch
assert d2l.num_gpus() >= 2, 'This section needs two GPUs'
data = d2l.FashionMNIST()
devices = [d2l.try_gpu(i) for i in range(2)]
train_data = [to_device(data.train, d) for d in devices]  # A copy each
test_data = to_device(data.val, devices[0])
base = new_params()          # One initialization for every run below
print(f'{sum(p.numel() for p in base)} parameters in {len(base)} tensors; '
      f'images {tuple(train_data[0][0].shape)} on each of 2 devices')
```

```{.python .input #multiple-gpus-the-model-and-the-data-1}
%%tab jax
assert jax.device_count() >= 2, 'This section needs two GPUs'
data = d2l.FashionMNIST()
meshes = [jax.make_mesh((k,), ('data',), devices=jax.devices()[:k])
          for k in (1, 2)]
train_data = [to_device(data.train, NamedSharding(mesh, P()))
              for mesh in meshes]  # A copy on every device of each mesh
test_data = (data.val[0][..., None] / np.float32(255),
             data.val[1].astype(np.int32))
base = new_params(d2l.get_key())  # One initialization for every run
print(f'{sum(p.size for p in base)} parameters in {len(base)} tensors; '
      f'images {train_data[1][0].shape} on each of 2 devices')
```

:begin_tab:`jax`
在 JAX 中，多设备数组经由 `NamedSharding` 与 `PartitionSpec` 放到一个具名的设备网格（mesh）上（`P('data')` 沿 `'data'` 网格轴分片最前面的轴；`P()` 则在每台设备上复制整个数组）。
:end_tab:

### 广播与全归约（Broadcast and Allreduce）

广播（broadcast）把初始参数向每台设备复制一次；全归约把每台设备上的一个张量加总，并把总和留在每台设备上。

:begin_tab:`pytorch`
我们写一个简单的星型全归约（star allreduce）：设备 0 收集并加总全部张量，再把这个和拷回去。
:end_tab:

:begin_tab:`jax`
我们使用 `jax.shard_map` 与 `jax.lax.psum`（它委托给 NCCL）。
:end_tab:

```{.python .input #multiple-gpus-data-parallelism-by-hand-2}
%%tab pytorch
def broadcast(params, device):
    """A copy of every tensor in `params` on `device`, ready for autograd."""
    return [p.to(device, copy=True).requires_grad_() for p in params]

def allreduce(data):
    """Sum the tensors in `data`, one per device, onto every device."""
    for i in range(1, len(data)):    # Star: collect and add on device 0 ...
        data[0] += data[i].to(data[0].device)
    for i in range(1, len(data)):    # ... then copy the sum back
        data[i].copy_(data[0])
```

```{.python .input #multiple-gpus-data-parallelism-by-hand-2}
%%tab jax
def broadcast(params, mesh):
    """A copy of every array in `params` on every device of `mesh`."""
    return jax.device_put(params, NamedSharding(mesh, P()))

@partial(jax.jit, static_argnames='mesh')
def allreduce(x, mesh):
    """Sum the rows of `x` (row j on device j); every device gets the sum."""
    return jax.shard_map(lambda x_j: jax.lax.psum(x_j, 'data'), mesh=mesh,
                         in_specs=P('data'), out_specs=P('data'))(x)
```

可以这样测试 `allreduce`：把 `[1.0, 1.0]` 放在设备 0 上、把 `[2.0, 2.0]` 放在设备 1 上，并检查两台设备收到的都是逐元素（elementwise）的和 `[3.0, 3.0]`：

```{.python .input #multiple-gpus-data-parallelism-by-hand-3}
%%tab pytorch
x = [torch.full((1, 2), i + 1.0, device=d) for i, d in enumerate(devices)]
print('before:', [x_j.tolist() for x_j in x])
allreduce(x)
print('after: ', [x_j.tolist() for x_j in x])
```

```{.python .input #multiple-gpus-data-parallelism-by-hand-3}
%%tab jax
x = jax.device_put(jnp.array([[1.0, 1.0], [2.0, 2.0]]),
                   NamedSharding(meshes[1], P('data')))
print('before:', x.tolist())
print('after: ', allreduce(x, meshes[1]).tolist())
```

### 数据并行的一步（The Data-Parallel Step）

在 $k$ 个等大的分片上，$k$ 份按分片平均的损失（loss）梯度再取平均，就等于整个小批量的梯度（练习 :exref:`ex_mg-normalization`）。因为每一次全归约调用都有与消息大小无关的固定延迟（latency），我们把 LeNet 的 10 个梯度张量拼成一个扁平向量，每步只做一次全归约。传入 `communicate=False` 会跳过全归约，以便给纯设备计算计时。

```{.python .input #multiple-gpus-data-parallelism-by-hand-4}
%%tab pytorch
def shard_grads(params, data, idx):
    """Gradient of the mean loss on each device's share of the minibatch
    `idx` (example indices), as one flat vector per device."""
    grads = []
    for ps, (X, y), i in zip(params, data, idx.chunk(len(params))):
        i = i.to(X.device, non_blocking=True)  # Don't wait for the device
        F.cross_entropy(lenet(ps, X[i]), y[i]).backward()
        grads.append(torch.cat([p.grad.flatten() for p in ps]))
        for p in ps:
            p.grad = None              # The next backward starts from zero
    return grads

def train_step(params, data, idx, lr, communicate=True):
    """One data-parallel SGD step on the minibatch `idx`; without
    communication, every device steps on its own shard's gradient."""
    grads = shard_grads(params, data, idx)
    if communicate:
        allreduce(grads)               # One message per device and step
    with torch.no_grad():
        for ps, g in zip(params, grads):
            for p, g_p in zip(ps, g.split([p.numel() for p in ps])):
                p -= lr / len(params) * g_p.view_as(p)  # Mean of k grads
```

```{.python .input #multiple-gpus-data-parallelism-by-hand-4}
%%tab jax
def shard_grad(params, X, y, i):
    """Inside shard_map: the gradient of the mean loss on this device's
    share `i` of the minibatch, as one flat vector."""
    def loss(p):
        return optax.softmax_cross_entropy_with_integer_labels(
            lenet(p, X[i]), y[i]).mean()
    own = jax.lax.pcast(params, 'data', to='varying')  # This device's copy
    return ravel_pytree(jax.grad(loss)(own))[0]

@partial(jax.jit, static_argnames=('mesh', 'communicate'))
def train_step(params, data, idx, lr, mesh, communicate=True):
    """One data-parallel SGD step on the minibatch `idx`; without
    communication, every device steps on its own shard's gradient."""
    unravel = ravel_pytree(params)[1]
    def step(params, X, y, i):
        g = shard_grad(params, X, y, i)
        if communicate:
            g = jax.lax.psum(g, 'data')              # Allreduce
        k = jax.lax.axis_size('data')
        return jax.tree.map(lambda p, g_p: p - lr / k * g_p, params,
                            unravel(g))
    out = P() if communicate else P('data')  # Copies differ without the sum
    return jax.shard_map(step, mesh=mesh, in_specs=(P(), P(), P(), P('data')),
                         out_specs=out)(params, *data, idx)
```

### 单步核对（A One-Step Check）

在计时之前，我们先验证：两块 GPU 上的一步数据并行，与单块 GPU 在同样 256 个样本（example）上的一步，产生相同的参数更新（使用严格的 fp32 算术，以免 tf32 下卷积算法的差异掩盖忘了除以 $k$ 这类错误）。

```{.python .input #multiple-gpus-data-parallelism-by-hand-7}
%%tab pytorch
idx = torch.randperm(len(data.train))[:256]
updates = []
torch.set_float32_matmul_precision('highest')  # True fp32 in matmuls ...
with torch.backends.cudnn.flags(enabled=True, allow_tf32=False):  # ... convs
    for k in (1, 2):
        params = [broadcast(base, d) for d in devices[:k]]
        train_step(params, train_data[:k], idx, lr=0.2)
        updates.append([p.detach().cpu() - b
                        for p, b in zip(params[0], base)])
torch.set_float32_matmul_precision('high')
largest = max(u.abs().max() for u in updates[0])
diff = max((u1 - u2).abs().max() for u1, u2 in zip(*updates))
print(f'largest update {largest:.1e}, largest difference {diff:.1e}')
```

```{.python .input #multiple-gpus-data-parallelism-by-hand-7}
%%tab jax
idx = np.random.default_rng().permutation(len(data.train[1]))[:256]
updates = []
with jax.default_matmul_precision('highest'):  # True fp32
    for mesh, data_k in zip(meshes, train_data):
        i = jax.device_put(idx, NamedSharding(mesh, P('data')))
        params = train_step(broadcast(base, mesh), data_k, i, 0.2, mesh)
        updates.append([np.asarray(p) - np.asarray(b)
                        for p, b in zip(params, base)])
largest = max(np.abs(u).max() for u in updates[0])
diff = max(np.abs(u1 - u2).max() for u1, u2 in zip(*updates))
print(f'largest update {largest:.1e}, largest difference {diff:.1e}')
```

单 GPU 与双 GPU 的更新一致到 fp32 的舍入误差（rounding error）（约 $10^{-7}$）。

## 环全归约（Ring Allreduce）
:label:`subsec_mg-ring`

星型全归约把全部流量都经过设备 0，迫使这个枢纽（hub）对大小为 $S$ 的梯度发送并接收 $(k-1)S$ 字节。每增加一台设备，枢纽的负载就增长，而其余每台设备在每个方向上只处理 $S$ 字节（:numref:`fig_star_vs_ring`，左）。

![$k = 4$ 时星型全归约与环全归约的流量。星型的枢纽发送并接收 $(k-1)S$ 字节；环上每台设备发送并接收 $2(k-1)S/k$ 字节，对任意 $k$ 都小于 $2S$。](../img/mdl-perf-star-vs-ring.svg)
:label:`fig_star_vs_ring`

环全归约 :cite:`Patarasuk.Yuan.2009,Sergeev.Del-Balso.2018` 去掉了枢纽。它把 $k$ 台设备排成一个逻辑环，把流量均匀分给它们：把每台设备上 $S$ 字节的梯度切成 $k$ 个 $S/k$ 字节的块（chunk），并运行两个各含 $k - 1$ 步的阶段（:numref:`fig_ring_allreduce`）：

1. **归约散射（reduce-scatter）：** 在 $k - 1$ 步的每一步，每台设备向后继发送一块，并把从前驱收到的块加进自己的本地副本。$k - 1$ 步之后，每台设备持有某一个互不相同的块的完整和。
2. **全收集（all-gather）：** 再经 $k - 1$ 步，完成的块沿环传递，直到每台设备持有全部 $k$ 个已求和的块。

每个阶段每台设备发送 $(k-1)S/k$ 字节，总计为

$$
\frac{2(k-1)}{k}\, S \quad\textrm{bytes per device.}
$$
:eqlabel:`eq_ring_traffic`

每台设备的流量在 $k = 2$ 时为 $S$，并且无论有多少设备加入环，都严格小于 $2S$。此外，这两个阶段可以各自单独使用：分片训练（:numref:`sec_sharding`）用归约散射划分求和后的梯度，用全收集拼起分片的权重。

![四块 GPU 上逐步计算的环全归约。归约散射让每台设备沿环累积一块；全收集再分发已经完成的块。每个格子记下一块持有四份贡献中的几份，因此持有 4 的块是完整的。带框的格子是该 GPU 在这一步收到的块，最后一栏的环标明哪块 GPU 发给哪块。](../img/mdl-perf-ring-allreduce.svg)
:label:`fig_ring_allreduce`

我们用 NumPy 实现这个两阶段的环，同时记录每台设备上累积的块，以及每台设备发送的总字节数 `sent`：

```{.python .input #multiple-gpus-ring-allreduce-1}
%%tab pytorch, jax
def ring_allreduce(xs):
    """Ring allreduce of the vectors xs, one per device; returns every
    device's result and the bytes that each device sent."""
    k = len(xs)
    chunks = [np.array_split(x.copy(), k) for x in xs]  # chunks[j][c]
    sent = 0
    for s in range(k - 1):  # Reduce-scatter: add the received chunk
        msgs = [chunks[j][(j - s) % k].copy() for j in range(k)]
        for j, msg in enumerate(msgs):
            chunks[(j + 1) % k][(j - s) % k] += msg
        sent += msgs[0].nbytes
    for s in range(k - 1):  # All-gather: replace by the received chunk
        msgs = [chunks[j][(j + 1 - s) % k].copy() for j in range(k)]
        for j, msg in enumerate(msgs):
            chunks[(j + 1) % k][(j + 1 - s) % k] = msg
        sent += msgs[0].nbytes
    return [np.concatenate(c) for c in chunks], sent
```

在 $k \in \{2, 4, 8, 16\}$ 台设备上，用随机的、各含 1,024 个 float 的向量测试 `ring_allreduce`，可以确认每台设备都收到精确的和，同时发送 $2(k-1)S/k$ 字节：

```{.python .input #multiple-gpus-ring-allreduce-2}
%%tab pytorch, jax
rng = np.random.default_rng()
for k in (2, 4, 8, 16):
    xs = [rng.standard_normal(1024, dtype=np.float32) for _ in range(k)]
    results, sent = ring_allreduce(xs)
    correct = all(np.allclose(r, sum(xs), atol=1e-5) for r in results)
    print(f'k = {k:2d}: every device holds the sum: {correct}; '
          f'sent per device: {sent / xs[0].nbytes:.2f} S')
```

虽然每台设备的字节数以 $2S$ 为上界，环却要执行 $2(k-1)$ 次顺序的跳（hop），每一跳都支付启动延迟。消息小而 GPU 多时，集合通信库会改用深度为 $\log_2 k$ 的树算法（练习 :exref:`ex_mg-latency`）。

## 通信代价与缩放（Communication Cost and Scaling）
:label:`subsec_mg-accounting`

### 一步的代价模型（A Cost Model for One Step）

按延迟–带宽模型（latency–bandwidth model） :cite:`Hockney.1994,Thakur.Rabenseifner.Gropp.2005`，每一次全归约调用支付固定的启动延迟 $\alpha$，再加上每台设备每发送一字节的时间 $\beta_{\textrm{link}}$（全归约总线带宽（bus bandwidth）的倒数）。若不做重叠（overlap），全局批量（global batch）为 $B$、有 $c$ 次全归约调用时，$k$ 台设备上的一步耗时

$$
t_{\textrm{step}}(k) \approx t_{\textrm{compute}}(B/k) + c\,\alpha +
\frac{2(k-1)}{k}\,S\,\beta_{\textrm{link}},
$$
:eqlabel:`eq_dp_cost`

其中 $k = 1$ 时 $c = 0$。第二台设备能缩短这一步，仅当 $t_{\textrm{compute}}(B) - t_{\textrm{compute}}(B/2) > c\alpha + S\,\beta_{\textrm{link}}$。

### 全归约的延迟与带宽（Latency and Bandwidth of the Allreduce）

我们用一次 1 个 float 的全归约测量 $\alpha$，用两块 GPU 上一次 $2^{26}$ 个 float（268 MB）的全归约测量 $\beta_{\textrm{link}}$：

```{.python .input #multiple-gpus-the-accounting}
%%tab pytorch
def allreduce_time(n, devices, calls):
    """Seconds per allreduce of n floats per device."""
    x = [torch.zeros(n, device=d) for d in devices]
    return d2l.Benchmark(lambda: allreduce(x), warmup=10 * calls,
                         repeats=3 * calls, devices=devices).time

alpha = allreduce_time(1, devices, calls=100)  # Our star: two copies in turn
n = 2**26                                # 64M floats ...
S = 4 * n                                # ... 268 MB (256 MiB) per device
beta_link = (allreduce_time(n, devices, calls=3) - alpha) / S  # s per byte
print(f'alpha = {1e6 * alpha:.0f} us, beta_link = {1e9 * beta_link:.2f} '
      f'ns/byte (bus bandwidth {1e-9 / beta_link:.1f} GB/s)')
```

```{.python .input #multiple-gpus-the-accounting}
%%tab jax
def allreduce_time(n, mesh, calls):
    """Seconds per allreduce of n floats per device."""
    x = jnp.zeros((mesh.size, n), device=NamedSharding(mesh, P('data')))
    return d2l.Benchmark(lambda: allreduce(x, mesh), repeats=calls).time

def program_time(m, mesh, calls=300):
    """Seconds per call of one compiled program that makes m allreduces of
    one float, each on the result of the one before."""
    def chain(x):
        for _ in range(m):               # Each allreduce waits for the last
            x = jax.lax.pmean(x, 'data')
        return x
    f = jax.jit(jax.shard_map(chain, mesh=mesh, in_specs=P('data'),
                              out_specs=P('data')))
    x = jnp.zeros((mesh.size, 1), device=NamedSharding(mesh, P('data')))
    return d2l.Benchmark(lambda: f(x), warmup=10, repeats=calls).time

# The training step's psum runs inside a program that is dispatched anyway,
# so alpha is what each further allreduce adds to one program
alpha = (program_time(10, meshes[1]) - program_time(1, meshes[1])) / 9
n = 2**26                                # 64M floats ...
S = 4 * n                                # ... 268 MB (256 MiB) per device
# Both calls dispatch a program of their own; their difference is the bytes
beta_link = (allreduce_time(n, meshes[1], calls=3)
             - allreduce_time(1, meshes[1], calls=100)) / S  # s per byte
print(f'alpha = {1e6 * alpha:.0f} us, beta_link = {1e9 * beta_link:.2f} '
      f'ns/byte (bus bandwidth {1e-9 / beta_link:.1f} GB/s)')
```

为检验 :eqref:`eq_dp_cost` 能否预测梯度融合（gradient fusion）的收益，我们把 LeNet 的 10 个梯度张量（合计 $S = 247$ KB）分别做全归约（$c = 10$），与拼成一个扁平向量后做一次（$c = 1$）相比较，二者应相差 $9\alpha$：

```{.python .input #multiple-gpus-latency-and-bandwidth-of-the-allreduce-1}
%%tab pytorch
grads = [[torch.zeros_like(p, device=d) for p in base] for d in devices]
flat = [torch.cat([g.flatten() for g in G]) for G in grads]
def separately():
    for g in zip(*grads):              # One allreduce per tensor
        allreduce(list(g))
n_bytes, c = flat[0].nbytes, len(base)
for name, f, calls in (('separately', separately, c),
                       ('at once', lambda: allreduce(flat), 1)):
    t = d2l.Benchmark(f, warmup=1000, repeats=300, devices=devices).time
    print(f'{name:10s}: {1e6 * t:4.0f} us measured, '
          f'{1e6 * (calls * alpha + n_bytes * beta_link):4.0f} us predicted')
```

```{.python .input #multiple-gpus-latency-and-bandwidth-of-the-allreduce-1}
%%tab jax
mesh = meshes[1]
sizes = [p.size for p in base]
flat = jnp.zeros((mesh.size, sum(sizes)), device=NamedSharding(mesh, P('data')))
n_bytes, c = flat.nbytes // mesh.size, len(base)  # Bytes per device

def separately(g):
    """One psum per gradient tensor, each after the one before; without the
    barrier, XLA would merge the ten into one allreduce."""
    out = []
    for g_i in jnp.split(g, np.cumsum(sizes)[:-1], axis=1):
        if out:
            g_i, _ = jax.lax.optimization_barrier((g_i, out[-1]))
        out.append(jax.lax.psum(g_i, 'data'))
    return jnp.concatenate(out, axis=1)

t = {}
for name, f in (('separately', separately),
                ('at once', lambda g: jax.lax.psum(g, 'data'))):
    f = jax.jit(jax.shard_map(f, mesh=mesh, in_specs=P('data'),
                              out_specs=P('data')))
    t[name] = d2l.Benchmark(lambda: f(flat), warmup=10, repeats=300).time
    print(f'{name:10s}: {1e6 * t[name]:4.0f} us measured')
# Both programs are dispatched once and move the same bytes
print(f'difference: {1e6 * (t["separately"] - t["at once"]):4.0f} us '
      f'measured, {1e6 * (c - 1) * alpha:4.0f} us predicted by {c - 1} alpha')
```

对 247 KB 的梯度而言，九份额外的消息封装（envelope）（$9\alpha$）比里面的全部字节更贵——这就是生产环境中的数据并行库在通信前把小梯度装进大桶（bucket）的原因（:numref:`sec_multi_gpu_concise`）。

### 一块与两块 GPU 上的 LeNet（LeNet on One and Two GPUs）

在两块 GPU 上跑 LeNet 之前，先对它在一块 GPU 上、256 个样本的小批量里的本地工作做性能分析（profile）：

```{.python .input #multiple-gpus-lenet-on-one-and-two-gpus-2}
%%tab pytorch
params = [broadcast(base, devices[0])]
step = lambda: train_step(params, train_data[:1], idx, 0.2, communicate=False)
t = d2l.Benchmark(step, warmup=500, repeats=150, devices=devices[:1]).time
d2l.show_profile(d2l.kernel_times(step, steps=100), 1e3 * t, rows=4)
```

```{.python .input #multiple-gpus-lenet-on-one-and-two-gpus-2}
%%tab jax
mesh, params = meshes[0], broadcast(base, meshes[0])
i = jax.device_put(idx, NamedSharding(mesh, P('data')))
step = lambda: train_step(params, train_data[0], i, 0.2, mesh,
                          communicate=False)
t = d2l.Benchmark(step, repeats=500).time
d2l.show_profile(d2l.kernel_times(step, steps=100), 1e3 * t, rows=4)
```

这一步的大部分时间里 GPU 是空闲的：批量大小（batch size）为 256 的 LeNet 是开销受限（overhead-bound）的，因此它的步时间等于主机派发时间 $h_{\textrm{step}}$。于是在一块 GPU 上把批量从 256 减半到 128，步时间几乎不变，而用一条主机线程驱动两块 GPU，大约要 $2 h_{\textrm{step}}$（:numref:`fig_one_launcher`）：

```{.python .input #multiple-gpus-lenet-on-one-and-two-gpus-1}
%%tab pytorch
params, t_local = [broadcast(base, d) for d in devices], {}
for k, b in ((1, 256), (1, 128), (2, 128)):
    t_local[k, b] = d2l.Benchmark(
        lambda: train_step(params[:k], train_data[:k], idx[:k * b], 0.2,
                           communicate=False),
        warmup=500, repeats=150, devices=devices[:k]).time
    print(f'{k} GPU(s), {b} examples each: {1e3 * t_local[k, b]:.2f} ms')
```

```{.python .input #multiple-gpus-lenet-on-one-and-two-gpus-1}
%%tab jax
t_local = {}
for k, b in ((1, 256), (1, 128), (2, 128)):
    mesh, data_k = meshes[k - 1], train_data[k - 1]
    params = broadcast(base, mesh)
    i = jax.device_put(idx[:k * b], NamedSharding(mesh, P('data')))
    t_local[k, b] = d2l.Benchmark(lambda: train_step(
        params, data_k, i, 0.2, mesh, communicate=False), repeats=500).time
    print(f'{k} GPU(s), {b} examples each: {1e3 * t_local[k, b]:.2f} ms')
```

把单主机派发的下限 $k\,h_{\textrm{step}}$ 与设备计算时间 $t_{\textrm{dev}}(B/k)$ 一并计入，就把 :eqref:`eq_dp_cost` 改进为

$$
t_{\textrm{step}}(k) \approx \max\bigl(k\,h_{\textrm{step}},\;
t_{\textrm{dev}}(B/k)\bigr) + c\,\alpha +
\frac{2(k-1)}{k}\,S\,\beta_{\textrm{link}}.
$$
:eqlabel:`eq_dp_one-launcher`

![两块 GPU 上受主机限制（host-bound）的一步，画成一台主机先下发 GPU 0 的工作、再下发 GPU 1 的工作。每块 GPU 在主机服务另一块时闲着，因此计算核很短的一步大约占用 $2h_{\textrm{step}}$ 的主机时间，再加上这次交换。](../img/mdl-perf-one-launcher.svg)
:label:`fig_one_launcher`

为了端到端（end-to-end）地检验两个预测，我们写一个训练循环 `train`：`orders` 里每一份预先生成的样本置换（permutation）跑一轮（epoch），并返回平均步时间（不含第一轮）和验证（validation）准确率（accuracy）：

```{.python .input #multiple-gpus-data-parallelism-by-hand-5}
%%tab pytorch
def train(params, train_data, test_data, orders, batch_size=256, lr=0.2):
    """Data-parallel SGD on the devices that hold `params` and `train_data`,
    one epoch per example order; returns seconds per step, test accuracy."""
    devices = [X.device for X, _ in train_data]
    times = []
    for order in orders:
        t0 = time.perf_counter()
        for idx in order.split(batch_size):
            train_step(params, train_data, idx, lr)
        for d in devices:  # Wait until every device has finished
            torch.cuda.synchronize(d)
        times.append((time.perf_counter() - t0)
                     / math.ceil(len(order) / batch_size))
    X, y = test_data
    with torch.no_grad():
        acc = (lenet(params[0], X).argmax(1) == y).float().mean().item()
    return sum(times[1:]) / (len(times) - 1), acc
```

```{.python .input #multiple-gpus-data-parallelism-by-hand-5}
%%tab jax
def train(params, train_data, test_data, mesh, orders, batch_size=256,
          lr=0.2):
    """Data-parallel SGD on the devices of `mesh`, one epoch per example
    order; returns seconds per step, test accuracy."""
    times = []
    for order in orders:
        starts = range(0, len(order), batch_size)
        batches = jax.device_put(  # The epoch's minibatches, in one call
            [order[s:s + batch_size] for s in starts],
            NamedSharding(mesh, P('data')))
        t0 = time.perf_counter()
        for idx in batches:
            params = train_step(params, train_data, idx, lr, mesh)
        jax.block_until_ready(params)
        times.append((time.perf_counter() - t0) / len(batches))
    X, y = test_data
    acc = float((jax.jit(lenet)(params, X).argmax(1) == y).mean())
    return sum(times[1:]) / (len(times) - 1), acc
```

现在我们在 $k \in \{1, 2\}$ 块 GPU 上、以全局批量大小 256 把 `train` 跑五轮，并把测得的双 GPU 步时间 `t_step[2]` 与朴素预测 :eqref:`eq_dp_cost` 以及单启动器（launcher）模型 :eqref:`eq_dp_one-launcher` 相比较：

```{.python .input #multiple-gpus-data-parallelism-by-hand-6}
%%tab pytorch
orders, t_step = [torch.randperm(len(data.train)) for _ in range(5)], {}
for k in (1, 2):
    params = [broadcast(base, d) for d in devices[:k]]
    t_step[k], acc = train(params, train_data[:k], test_data, orders)
    print(f'{k} GPU(s): {1e3 * t_step[k]:.2f} ms per step, '
          f'test accuracy {acc:.2f}')
exchange = alpha + n_bytes * beta_link    # One allreduce of the gradient
print(f'2 GPUs predicted: {1e3 * (t_local[1, 128] + exchange):.2f} ms per '
      f'step by eq_dp_cost, {1e3 * (2 * t_step[1] + exchange):.2f} ms with '
      f'one launcher')
```

```{.python .input #multiple-gpus-data-parallelism-by-hand-6}
%%tab jax
rng = np.random.default_rng()
orders, t_step = [rng.permutation(len(data.train[1])) for _ in range(5)], {}
for k, mesh, data_k in zip((1, 2), meshes, train_data):
    t_step[k], acc = train(broadcast(base, mesh), data_k, test_data, mesh,
                           orders)
    print(f'{k} GPU(s): {1e3 * t_step[k]:.2f} ms per step, '
          f'test accuracy {acc:.2f}')
exchange = alpha + n_bytes * beta_link    # One allreduce of the gradient
print(f'2 GPUs predicted: {1e3 * (t_local[1, 128] + exchange):.2f} ms per '
      f'step by eq_dp_cost, {1e3 * (2 * t_step[1] + exchange):.2f} ms with '
      f'one launcher')
```

两次运行达到相同的测试准确率，而且 :eqref:`eq_dp_one-launcher` 准确地预测了双 GPU 的变慢：在批量 256 下，LeNet 的梯度交换极小（约 0.1 ms），瓶颈（bottleneck）是用一个主机启动器去喂两块 GPU。

### 强缩放、弱缩放与更大的小批量（Strong and Weak Scaling, and Larger Minibatches）

多 GPU 基准（benchmark）遵循两种惯例之一：强缩放（strong scaling）在 $k$ 增长时保持全局批量 $B$ 不变（目的是把同一步做得更快），弱缩放（weak scaling）则保持每块 GPU 的批量 $b$ 不变，于是全局批量按 $kb$ 增长（目的是在样本/秒的吞吐量（throughput）上达到 $k\times$，不过更大的全局批量会改变优化动态，:numref:`sec_batch_size`）。强缩放属于 Amdahl 定律（Amdahl's law） :cite:`Amdahl.1967` 的情形：这一步中不能并行的部分，在这里是主机启动器和梯度交换，限制了加速比（speedup），无论再加多少 GPU。弱缩放属于 Gustafson 定律（Gustafson's law） :cite:`Gustafson.1988` 的情形：当工作量随处理器数目增长时，串行部分相对变小，吞吐量可以继续增长。

按 :eqref:`eq_dp_one-launcher`，第二块 GPU 能提高弱缩放的吞吐量（$2\,t(1)/t(2) > 1$），当

$$
\max\bigl(2h_{\textrm{step}},\; t_{\textrm{dev}}(b)\bigr) + \alpha +
S\,\beta_{\textrm{link}} \;<\;
2\max\bigl(h_{\textrm{step}},\; t_{\textrm{dev}}(b)\bigr).
$$

当 $t_{\textrm{dev}}(b) \le h_{\textrm{step}}$ 时，第二块 GPU 永远没有帮助；一旦 $t_{\textrm{dev}}(b)$ 超过 $2h_{\textrm{step}}$ 和交换时间，加速比就趋近 2。我们在每块 GPU $b \in \{256, 4096, 32768\}$ 个样本上检验这一点：

```{.python .input #multiple-gpus-larger-minibatches}
%%tab pytorch
for b in (256, 4096, 32768):                # Examples per GPU
    batch = torch.randint(len(data.train), (2 * b,))  # With replacement
    steps = [lambda k=k: train_step(params[:k], train_data[:k],
                                    batch[:k * b], 0.2) for k in (1, 2)]
    times = [[], []]                        # Three timed windows per k,
    for w in range(3):                      # taken in turn for k = 1 and 2
        for k in (1, 2):
            params = [broadcast(base, d) for d in devices]  # Equal replicas
            times[k - 1].append(d2l.Benchmark(
                steps[k - 1], warmup=10 if w == 0 else 0,
                repeats=max(20, 2**18 // b), devices=devices[:k]).time)
    t = np.median(times, axis=1)
    t_dev = sum(d2l.kernel_times(steps[0]).values()) / 1e3
    if b == 256:              # The host sets this step's time (profile above)
        h_step = t[0]
    predicted = 2 * t[0] / (max(2 * h_step, t_dev) + exchange)
    speedups = 2 * np.array(times[0]) / np.array(times[1])
    print(f'b = {b:5d}: 1 GPU {1e3 * t[0]:6.2f} ms (device busy '
          f'{1e3 * t_dev:5.2f} ms), 2 GPUs {1e3 * t[1]:6.2f} ms\n'
          f'           speedup {predicted:.2f} predicted, '
          f'{2 * t[0] / t[1]:.2f} measured '
          f'(windows {speedups.min():.2f} to {speedups.max():.2f})')
```

```{.python .input #multiple-gpus-larger-minibatches}
%%tab jax
rng = np.random.default_rng()
for b in (256, 4096, 32768):                # Examples per GPU
    batch = rng.integers(len(data.train[1]), size=2 * b)  # With replacement
    steps = []
    for k, mesh, data_k in zip((1, 2), meshes, train_data):
        params = broadcast(base, mesh)
        i = jax.device_put(batch[:k * b], NamedSharding(mesh, P('data')))
        steps.append(partial(train_step, params, data_k, i, 0.2, mesh))
    times = [[], []]                        # Three timed windows per k,
    for w in range(3):                      # taken in turn for k = 1 and 2
        for j, step in enumerate(steps):
            times[j].append(d2l.Benchmark(
                step, warmup=10 if w == 0 else 0,
                repeats=max(20, 2**18 // b)).time)
    t = np.median(times, axis=1)
    t_dev = sum(d2l.kernel_times(steps[0]).values()) / 1e3
    if b == 256:              # The host sets this step's time (profile above)
        h_step = t[0]
    predicted = 2 * t[0] / (max(2 * h_step, t_dev) + exchange)
    speedups = 2 * np.array(times[0]) / np.array(times[1])
    print(f'b = {b:5d}: 1 GPU {1e3 * t[0]:6.2f} ms (device busy '
          f'{1e3 * t_dev:5.2f} ms), 2 GPUs {1e3 * t[1]:6.2f} ms\n'
          f'           speedup {predicted:.2f} predicted, '
          f'{2 * t[0] / t[1]:.2f} measured '
          f'(windows {speedups.min():.2f} to {speedups.max():.2f})')
```

$b = 256$ 时第二块 GPU 没有加速；$b = 32{,}768$ 时设备上的工作远超过 $2h_{\textrm{step}}$ 和 247 KB 的梯度交换，吞吐量几乎如预测那样翻倍。

## 小结

数据并行在 $k$ 台设备上复制模型，每台设备在小批量的 $1/k$ 上计算梯度，并在更新前用一次全归约把梯度加总。环全归约把这个和分解为一次归约散射接一次全收集，经 $2(k-1)$ 跳，每台设备发送 $2(k-1)S/k < 2S$ 字节。我们的步代价模型 :eqref:`eq_dp_one-launcher` 把设备计算时间、单主机派发开销 $k\,h_{\textrm{step}}$、每次调用的延迟 $c\alpha$，以及带宽代价 $2(k-1)S\beta_{\textrm{link}}/k$ 合在一起，说明了为什么把小的梯度张量拼起来能省下 $9\alpha$，以及为什么只有当每块 GPU 上的设备计算同时超过主机派发和通信时，第二块 GPU 才会加快训练。

## 练习

1. **数据并行与流水线并行。** 考虑一叠 $L$ 个无偏置（bias）、宽度为 $d$ 的 fp32 线性层，在两块 GPU 上以批量大小 $B$ 训练。数据并行对全部权重梯度做全归约；两阶段的流水线并行（:numref:`fig_splitting`）在每块 GPU 上放置 $L/2$ 层，并跨切口向前发送 $B \times d$ 的激活、向后发送梯度。
    1. 计算每种方案每步传输的字节数，在 $L = 32, d = 4096, B = 256$ 下求值，并找出 $(B, L, d)$ 上使数据并行搬得更少字节的条件。
    1. 当批量被切成 $m$ 个流水线微批量（micro-batch） :cite:`Huang.Cheng.Bapna.ea.2019` 时，推导两阶段流水线中每块 GPU 的气泡（bubble）（空闲）比例，并在 $m = 1$ 与 $m = 8$ 下求值。
   :exlabel:`ex_mg-pipeline`

2. **梯度归一化。** 比较一个有 $B$ 个样本的批量分成 $k$ 个分片时的两套数据并行梯度方案：方案 A 在每台设备上把逐样本损失求和，跨设备把梯度求和，再除以 $B$；方案 B 在每台设备上对逐样本损失取平均，再对 $k$ 台设备的梯度取平均。
    1. 证明当每个分片都持有 $B/k$ 个样本时，两者都给出精确的全批量平均梯度。
    1. 对一个按词元（token）平均损失的语言模型（language model），设两个分片分别持有 3,000 与 1,000 个词元。求方案 B 赋给每个分片中一个词元的相对权重，并修改方案 B，使它对不相等的词元数也精确。
   :exlabel:`ex_mg-normalization`

3. **强缩放加速比。** 把分片计算时间建模为 $t_{\textrm{compute}}(s) = t_0 + s\,t_1$，并忽略 $\alpha$，于是按 :eqref:`eq_dp_cost`，在固定的全局批量 $B$ 下：
   $$t_{\textrm{step}}(k) = t_0 + \frac{B\,t_1}{k} + \frac{2(k-1)}{k}\,S\,\beta_{\textrm{link}}.$$
    1. 证明强缩放加速比 $R(k) = t_{\textrm{step}}(1) /
       t_{\textrm{step}}(k) > 1$ 对某一个 $k > 1$ 成立，当且仅当它对所有 $k > 1$ 成立，并求 $\lim_{k \to \infty} R(k)$。
    1. 对 $N = 11.2$M 个 fp32 参数，$t_0 = 2$ ms，$t_1 = 0.2$ ms/样本，$B = 256$，在总线带宽 20 GB/s 与 5 GB/s 下计算 $R(2)$、$R(4)$ 与 $\lim_{k \to \infty} R(k)$，并求任何加速所需的最小总线带宽。
    1. 当梯度以 bf16 通信（$S$ 减半）时，在 5 GB/s 下重算 $R(4)$ 与 $\lim_{k \to \infty} R(k)$。

:begin_tab:`pytorch`
4. [code] **手工实现环全归约。** ●
    1. 对各持有 $S$ 字节的 $k$ 台设备，比较星型与环全归约所搬动的总字节数，以及最忙的那台设备发送与接收的字节数。预测当全部 $k$ 条双向链路并发工作时，与当所有传输顺序共享一条总线时，二者时间之比。
    1. 用 `chunk` 与显式的 `.to()` 拷贝在 PyTorch 中实现 `ring_allreduce(data)`，对 $k \in \{2, 3, 4\}$ 对照 `allreduce` 验证，并在每台设备 64M 个 float、$k = 2$ 与 $k = 4$ 上对两者做基准测试。
:end_tab:

:begin_tab:`jax`
4. [code] **手工实现环全归约。** ●
    1. 对各持有 $S$ 字节的 $k$ 台设备，比较星型与环全归约所搬动的总字节数，以及最忙的那台设备发送与接收的字节数。预测当全部 $k$ 条双向链路并发工作时，与当所有传输顺序共享一条总线时，二者时间之比。
    1. 在 `jax.shard_map` 内部用 `jax.lax.ppermute` 与 `jax.lax.axis_index` 实现 `ring_allreduce`，对 $k \in \{2, 4\}$ 对照 `jax.lax.psum` 验证，并在每台设备 64M 个 float 上做基准测试。
:end_tab:

5. **全归约中的延迟。** ● 若 $n$ 字节的一跳耗时 $\alpha_{\textrm{hop}} + n\,\beta_{\textrm{link}}$，则 $2(k-1)$ 步的环全归约耗时
   $$t_{\textrm{ring}} = 2(k-1)\left(\alpha_{\textrm{hop}} + \frac{S}{k}\,\beta_{\textrm{link}}\right),$$
   而二叉树全归约（以 $S$ 字节为一步，向上求和、向下广播，共 $2\log_2 k$ 步）耗时
   $$t_{\textrm{tree}} = 2\log_2 k \left(\alpha_{\textrm{hop}} + S\,\beta_{\textrm{link}}\right).$$
    1. 比较两种算法的延迟项与带宽项如何随 $k$ 缩放。对 $k = 8$、$\alpha_{\textrm{hop}} = 10$ µs、总线带宽 20 GB/s，求树更快时的交叉消息大小 $S$（低于该值则树更快）。
    1. 在 $k = 2$ 时，用 $\alpha$ 与 $\beta_{\textrm{link}}$ 表示半性能消息大小 $S_{1/2}$（固定延迟等于传输时间之处），用 :numref:`subsec_mg-accounting` 中的测量求值，并与 :numref:`sec_multi_gpu_concise` 的梯度桶大小比较。
   :exlabel:`ex_mg-latency`

[讨论](https://d2l.discourse.group/t/36791)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §13.5]{.kicker}

从零开始的分布式集合通信与数据并行（Distributed Collectives and Data Parallelism from Scratch）<br>**并行分类 · 广播与全归约 · 环全归约 · 步代价模型 · 强缩放与弱缩放**
:::
:::

::: {.slide title="第二块 GPU 何时真正缩短一步（When Does a Second GPU Actually Shorten a Step?）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **计算上的收益：** 把 $B$ 个样本的小批量分到 $k$ 块 GPU 上，每块 GPU 的本地前向与反向工作减为 $B/k$ 个样本。
- **通信与启动的代价：** 全部 $k$ 块 GPU 必须经 PCIe 把各自 $S$ 字节的梯度加总（$\le 32\text{ GB/s}$，而卡上 DRAM 是 $1\text{ TB/s}$），单线程的主机循环还要支付 $k \cdot h_{\textrm{step}}$。
- **盈亏平衡：** 第二块 GPU 加快一步，当且仅当省下的计算时间超过 GPU 之间的传输加上多出来的派发开销。
:::

::: {.col .fig .big}
@fig:ch13-perf-second-gpu-tradeoff
:::
:::
:::

::: {.slide title="把训练划分到设备上的三种方式（Three Ways to Partition Training Across Devices）"}
[并行分类]{.kicker}

![](../img/mdl-perf-splitting.svg){width=88%}

- **数据并行（DP）：** 在每块 GPU 上复制整个模型（`fp32` Adam 为 $16N$ 字节），沿批量轴把小批量分片，每步用一次**全归约**交换梯度。
- **流水线并行与张量并行（PP / TP）：** 当模型大到一块卡放不下时，把模型的深度（层的阶段）或宽度（单个权重矩阵）分到各 GPU 上，在层的边界传递激活。
:::

::: {.slide title="一步数据并行训练的解剖（Anatomy of a Data-Parallel Training Step）"}
[数据并行]{.kicker}

![](../img/mdl-perf-data-parallel.svg){width=58%}

- **每步四个阶段：**（1）把 $B$ 个样本的小批量切成 $k$ 个互不相交的、各含 $B/k$ 个样本的分片；（2）在每块 GPU 上独立运行前向与反向传播；（3）用一次**全归约**把 $k$ 份本地梯度加总；（4）在每块 GPU 上施加同一个优化器（optimizer）步。
- **锁步的权重不变量：** 因为所有副本都从同一次广播得到的参数出发，并施加相同的梯度更新，它们的权重从此保持一致，无需再次广播。
:::

::: {.slide title="广播与全归约原语（Broadcast and Allreduce Primitives）"}
[集合通信原语]{.kicker}

数据并行依赖跨 $k$ 台设备的两种集合通信操作：

- **`broadcast(params, devices)`：** 训练开始时，把初始模型参数从设备 $0$ 向全部 $k$ 台设备复制一次。
- **`allreduce(grads)`：** 把每台设备 $j \in \{0, \ldots, k-1\}$ 上的一个张量 $x_j$ 加总，并把完整的和 $\sum_{j=0}^{k-1} x_j$ 留在**每一台**设备上。

@!multiple-gpus-data-parallelism-by-hand-3
:::

::: {.slide title="k 个等大分片上的精确梯度平均（Exact Gradient Averaging Across k Equal Shards）"}
[数学不变量]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{1}{k} \sum_{j=1}^{k} \mathbf{g}_j \;=\; \nabla_{\boldsymbol{\theta}} \left(\frac{1}{B} \sum_{i \in \mathcal{B}} \ell_i(\boldsymbol{\theta})\right)$$

- **必须除以 $k$：** 每台设备在 $B/k$ 个样本上计算本地的平均损失梯度 $\mathbf{g}_j$，而 `allreduce` 计算的是它们的**和**，除以 $k$ 才恢复精确的全局梯度。
- **漏掉就是无声的错误：** 忘掉 $1/k$，会把学习率（learning rate）悄悄乘上 $k$（$k\eta$），收敛（convergence）变差，却不会崩溃。
:::

::: {.col .fig}
@fig:ch13-perf-shard-grad-averaging
:::
:::
:::

::: {.slide title="单步梯度核对：1 块 GPU 对 2 块 GPU（The One-Step Gradient Check: 1 GPU vs. 2 GPUs）"}
[验证规范]{.kicker}

在给任何多 GPU 循环计时之前，我们从完全相同的初始权重出发，在 $B = 256$ 张 Fashion-MNIST 图像上各跑一步随机梯度下降（stochastic gradient descent, SGD）：一次在 $1$ 块 GPU 上，一次在 $2$ 块 GPU 上（严格的 `float32`，没有 `tf32` 舍入）：

@!multiple-gpus-data-parallelism-by-hand-7

::: {.d2l-note .rule}
单 GPU 与双 GPU 的参数更新一致到 `float32` 浮点舍入（$\sim 10^{-7}$，而更新幅度 $\sim 10^{-2}$），说明我们的分片切分、对损失的缩放、全归约以及 $1/k$ 的除法都是精确的。
:::
:::

::: {.slide title="为什么星型全归约卡在枢纽设备上（Why Star Allreduce Bottlenecks at the Hub Device）"}
[星型与环型拓扑]{.kicker}

::: {.cols .vc}
::: {.col}
- **星型全归约（枢纽上 $O(kS)$）：** 设备 $0$ 收集 $(k-1)$ 个大小为 $S$ 的梯度张量，把它们加总，再把 $(k-1)$ 份拷贝散射回去（$S=4\text{ GB}$、$k=4$ 时发送/接收 $12\text{ GB}$）。
- **环全归约（每块 GPU 上 $< 2S$）：** 全部 $k$ 块 GPU 在 $2(k-1)$ 步里让 $S/k$ 的块沿逻辑环传递，每块发送 $\frac{2(k-1)}{k}S$ 字节（$k=4$ 时为 $6\text{ GB}$）。
- **带宽最优：** 即使 $k \to \infty$，每块 GPU 上的环流量仍以 $2S$ 为上界。
:::

::: {.col .fig .big}
@fig:ch13-perf-star-vs-ring
:::
:::
:::

::: {.slide title="环全归约：先归约散射，再全收集（Ring Allreduce: Reduce-Scatter Followed by All-Gather）"}
[环全归约]{.kicker}

![](../img/mdl-perf-ring-allreduce.svg){width=86%}

- **两个阶段，各 $k - 1$ 步，块的大小为 $S/k$：**
  1. **归约散射（$k-1$ 跳）：** 每块 GPU 向环上的邻居发送一个 $S/k$ 的块，并把进来的块加进本地缓冲区（buffer）；$k-1$ 跳之后，每块 GPU 持有**某一个互不相同的 $1/k$ 分片的完整和**。
  2. **全收集（$k-1$ 跳）：** 完成的 $S/k$ 分片沿环传递、不再相加，直到每块 GPU 持有全部 $k$ 个已求和的分片。
:::

::: {.slide title="核对环流量（< 2S）与顺序跳数（Verifying Ring Traffic (< 2S) and Sequential Hop Count）"}
[环模拟]{.kicker}

$2(k-1)$ 步环中的每一步都让每块 GPU 发送一个 $S/k$ 字节的块，因此每块 GPU 发送的总字节数是 $\frac{2(k-1)}{k} S < 2S$：

@!multiple-gpus-ring-allreduce-2

- **带宽与延迟的权衡（trade-off）：** 对大张量，环全归约是带宽最优的（$k$ 增长时 $S$ 不依赖于 $k$），但要执行 $2(k-1)$ 次顺序的跳（每一跳支付启动延迟 $\alpha_{\textrm{hop}}$）。消息小而 GPU 多时，NCCL 改用 $2\log_2 k$ 跳的树。
:::

::: {.slide title="并行一步的延迟–带宽代价模型（The Latency-Bandwidth Cost Model for a Parallel Step）"}
[步代价模型]{.kicker}

按 Hockney 的延迟–带宽模型，每一次全归约调用支付固定的启动延迟 $\alpha$，再加上每台设备每发送一字节的传输时间 $\beta_{\textrm{link}}$（全归约总线带宽的倒数）：

$$t_{\textrm{step}}(k) \;\approx\; t_{\textrm{compute}}(B/k) \;+\; c\,\alpha \;+\; \frac{2(k-1)}{k}\,S\,\beta_{\textrm{link}}$$

- **$t_{\textrm{compute}}(B/k)$：** 在 $B/k$ 个样本的分片上，本地前向、反向与优化器的时间。
- **$c\,\alpha$：** 每步 $c$ 次分开的全归约调用的固定启动开销（$k = 1$ 时 $c = 0$）。
- **$\frac{2(k-1)}{k} S \beta_{\textrm{link}}$：** 每块 GPU 上共计 $S$ 字节梯度的字节传输时间。
- **何时 $k = 2$ 胜过 $k = 1$：** 第二块 GPU 缩短这一步，仅当 $t_{\textrm{compute}}(B) - t_{\textrm{compute}}(B/2) > c\alpha + S\beta_{\textrm{link}}$。
:::

::: {.slide title="测量集合通信延迟 α 与带宽 β_link（Measuring Collective Latency α and Bandwidth β_link）"}
[链路标定]{.kicker}

我们用一次 1 个 float（$4\text{ B}$）的全归约标定 $\alpha$，用跨两块 RTX 4090 的一次 $2^{26}$ 个 float（$268\text{ MB}$）的全归约标定 $\beta_{\textrm{link}}$：

@!multiple-gpus-the-accounting

- **为什么总线带宽远低于 $32\text{ GB/s}$：** 消费级 RTX 4090 没有 NVLink，也没有 PCIe 对等访问（peer-to-peer），GPU 之间的每一个字节都要经 PCIe 进入主机内存，再经 PCIe 出去，到达目标 GPU。
:::

::: {.slide title="为什么小的梯度张量必须拼起来（Why Small Gradient Tensors Must Be Concatenated）"}
[封装与字节]{.kicker}

LeNet 有 $10$ 个参数张量（5 个权重、5 个偏置），共 $61{,}706$ 个 `float32` 参数（$S = 247\text{ KB}$）。逐个做全归约（$c = 10$）与拼成一个扁平向量后做一次（$c = 1$），搬动的都是这同样的 $247\text{ KB}$：

@!multiple-gpus-latency-and-bandwidth-of-the-allreduce-1

::: {.d2l-note .rule}
**代价在封装上（$9\alpha$）：** 对 $247\text{ KB}$ 的梯度，$S\beta_{\textrm{link}} \lesssim 100\,\mu\text{s}$，因此多启动 $9$ 次全归约，花在启动延迟上的时间比传完全部梯度字节还多。通信之前，总是把小梯度融合或装进桶里。
:::
:::

::: {.slide title="分析 LeNet：开销受限的单 GPU 一步（Profiling LeNet: An Overhead-Bound Single-GPU Step）"}
[本地步分析]{.kicker}

在全局批量大小 $B = 256$ 下给两块 GPU 上的 LeNet 计时之前，我们先在一块 GPU 上分析它的本地计算（`communicate=False`）：

@!multiple-gpus-lenet-on-one-and-two-gpus-2

- **主机派发占主导：** 这一步里 GPU 忙的时间只占一小部分；$B = 256$ 的 LeNet 是**开销受限**的，因此它的单 GPU 步时间由主机启动时间 $h_{\textrm{step}}$ 决定，而不是由 GPU 算术决定。
:::

::: {.slide title="单启动器瓶颈：主机工作翻倍（The Single-Launcher Bottleneck: Host Work Doubles）"}
[主机派发上限]{.kicker}

::: {.cols .vc}
::: {.col .fig}
![](../img/mdl-perf-one-launcher.svg){width=100%}
:::

::: {.col}
- **把开销受限的批量减半省不下时间：** 在 $1$ 块 GPU 上，$b = 128$ 与 $b = 256$ 几乎都是同一个时间 $h_{\textrm{step}}$。
- **一条主机线程驱动 $k$ 块 GPU：** 当单个 Python 循环先向 GPU 0 派发计算核、再向 GPU 1 派发时，主机启动时间按 $k \cdot h_{\textrm{step}}$ 增长。

@!multiple-gpus-lenet-on-one-and-two-gpus-1
:::
:::
:::

::: {.slide title="预测并测量双 GPU 上 LeNet 的变慢（Predicting and Measuring the Two-GPU LeNet Slowdown）"}
[减速的核算]{.kicker}

用 $\max(k\,h_{\textrm{step}},\, t_{\textrm{dev}}(B/k))$ 替换 $t_{\textrm{compute}}(B/k)$，就把单线程主机派发和设备执行都算进去了：

$$t_{\textrm{step}}(k) \;\approx\; \max\!\bigl(k\,h_{\textrm{step}},\; t_{\textrm{dev}}(B/k)\bigr) \;+\; c\,\alpha \;+\; \frac{2(k-1)}{k}\,S\,\beta_{\textrm{link}}$$

@!multiple-gpus-data-parallelism-by-hand-6

::: {.d2l-note .warn}
在全局批量 $B = 256$ 下，两块 GPU 比一块 GPU **慢将近 $2\times$**——不是因为 $247\text{ KB}$ 的梯度交换（$\sim 0.1\text{ ms}$），而是因为单个主机启动器要花 $2h_{\textrm{step}}$ 才能把工作下发到两张卡上。
:::
:::

::: {.slide title="强缩放与弱缩放的惯例（Strong Scaling vs. Weak Scaling Conventions）"}
[缩放规律]{.kicker}

::: {.cols .vc}
::: {.col}
- **强缩放（固定全局批量 $B$，$b = B/k$）：** 保持梯度统计量精确，目标是把单步墙钟时间（wall time）缩短 $k\times$，但随着 $k$ 增长，每块 GPU 的计算相对通信会缩小。
- **弱缩放（固定每块 GPU 的批量 $b$，$B = kb$）：** 保持每块 GPU 的计算不变，以得到 $k\times$ 的吞吐量（$\text{examples/s}$），并受临界批量大小（critical batch size）$b_{\textrm{noise}}$ 约束。
:::

::: {.col .fig .big}
@fig:ch13-perf-strong-vs-weak-scaling
:::
:::
:::

::: {.slide title="用更大的小批量跨过缩放门槛（Crossing the Scaling Threshold with Larger Minibatches）"}
[摊销开销]{.kicker}

把每块 GPU 的批量大小 $b$ 从 $256 \to 4{,}096 \to 32{,}768$ 增大，会把设备执行时间 $t_{\textrm{dev}}(b)$ 推过 $2h_{\textrm{step}}$ 和梯度交换 $\alpha + S\beta_{\textrm{link}}$：

@!multiple-gpus-larger-minibatches

- **三个不同的区间：** $b = 256$ 时 $t_{\textrm{dev}} \ll h_{\textrm{step}}$（没有收益）；$b = 4{,}096$ 时 $t_{\textrm{dev}}$ 开始超过 $h_{\textrm{step}}$；$b = 32{,}768$ 时设备计算同时压过主机派发和 $247\text{ KB}$ 的全归约，在两块 GPU 上得到 **$\sim 2\times$（$1.97\text{--}1.98\times$）的弱缩放加速比**。
:::

::: {.slide title="概念核对：全归约流量与多 GPU 加速比（Concept Check: Allreduce Traffic and Multi-GPU Speedup）"}
[自测]{.kicker}

用我们的多 GPU 代价模型回答两个具体的缩放问题：

1. 一个 10 亿参数的 GPT（$N = 10^9$，`float32` 梯度 $S = 4\text{ GB}$）在 $k = 8$ 块 GPU 上训练。最忙的那块 GPU 在**星型全归约**与**环全归约**中每步各发送多少字节？
2. 设这个 10 亿参数 GPT 的一步在全局上处理 $32{,}768$ 个词元（$6N\text{ FLOPs/token}$），每块 GPU 在 `bfloat16` 下达到 $35\text{ TFLOP/s}$。若不重叠通信，$k = 2$ 块 GPU 相对 $1$ 块 GPU 的强缩放加速比是多少？GPU 之间的总线带宽为（a）$10\text{ GB/s}$ 与（b）$2.5\text{ GB/s}$。

::: {.d2l-note .fragment .fade-up}
**解答：**

1. **星型枢纽发送 $(k-1)S = 7 \times 4 = \mathbf{28\text{ GB}}$**（并接收 $28\text{ GB}$）。**环上每块 GPU 发送 $\frac{2(k-1)}{k}S = \frac{14}{8} \times 4 = \mathbf{7\text{ GB}}$**（峰值的每设备流量少 $4\times$，并且严格 $< 2S = 8\text{ GB}$）。
2. **1 块 GPU 的计算时间：** $\frac{6 \times 10^9 \times 32{,}768}{3.5 \times 10^{13}} \approx \mathbf{5.6\text{ s}}$。**2 块 GPU 的计算时间：** $2.8\text{ s}$，再加上 $S\beta_{\textrm{link}}$（$k=2$ 时发送 $\frac{2(1)}{2}S = 4\text{ GB}$）：
   - **（a）$10\text{ GB/s}$：** $t_{\textrm{comm}} = 0.4\text{ s} \implies t_{\textrm{step}}(2) = 3.2\text{ s} \implies \textrm{Speedup} = 5.6 / 3.2 = \mathbf{1.75\times}$。
   - **（b）$2.5\text{ GB/s}$：** $t_{\textrm{comm}} = 1.6\text{ s} \implies t_{\textrm{step}}(2) = 4.4\text{ s} \implies \textrm{Speedup} = 5.6 / 4.4 = \mathbf{1.27\times}$。
:::
:::

::: {.slide title="小结：集合通信、环全归约与代价模型（Summary: Collectives, Ring Allreduce, and Cost Models）"}
[要点]{.kicker}

| 概念 / 机制 | 数学形式 / 规则 | 数值 / 行为 | 在多 GPU 训练中的作用 |
| :--- | :--- | :--- | :--- |
| **数据并行** | $\mathbf{g} = \frac{1}{k}\sum_{j=1}^k \mathbf{g}_j$ | 在 $k$ 块 GPU 上复制 $16N$ 的状态 | 把批量 $B$ 切成 $k$ 个 $B/k$ 的分片；每步把梯度加总一次 |
| **单步核对** | $\|\Delta \boldsymbol{\theta}_{k=2} - \Delta \boldsymbol{\theta}_{k=1}\|_\infty$ | 真正的 `fp32` 下 $\le 10^{-7}$ | 抓住漏掉的 $1/k$ 除法或分片切分错误 |
| **环全归约** | 归约散射 + 全收集 | 每块 GPU $\frac{2(k-1)}{k}S < 2S$ 字节 | 以 $2(k-1)$ 跳把流量均匀分到 $k$ 块 GPU |
| **步代价模型** | $\max(kh_{\textrm{step}}, t_{\textrm{dev}}) + c\alpha + \frac{2(k-1)}{k}S\beta_{\textrm{link}}$ | $\beta_{\textrm{link}} = 1 / \textrm{bus BW}$ | 预测增加 GPU 何时加快、何时拖慢一步 |
| **梯度融合** | 把 $c$ 个张量 $\to 1$ 个缓冲区 | 省下 $(c - 1)\alpha$ 的延迟 | 消除小梯度逐张量的启动开销 |
| **强缩放与弱缩放** | 固定 $B$ 与固定 $b = B/k$ | 加速比 $t(1)/t(k)$ 与 $k t(1)/t(k)$ | 区分更快的单步与更高的总吞吐量 |
:::
