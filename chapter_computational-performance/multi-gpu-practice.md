# 实践中的数据并行（Data Parallelism in Practice）
:label:`sec_multi_gpu_concise`

在 :numref:`sec_multi_gpu` 里，我们手写的数据并行循环在两块 GPU 上把 LeNet 拖慢了，原因有两个：一条 Python 线程按顺序向两块 GPU 派发计算核（kernel），以及全归约（allreduce）一直等到整个反向传播（backward pass）结束，尽管最后几层的梯度（gradient）早就齐了。

生产环境里的数据并行工具同时去掉这两个瓶颈（bottleneck）：它们或者让每块 GPU 跑一个主机进程（host process），或者把一份分片（shard）后的程序编译到全部 GPU 上；并且把梯度分组装进桶（bucket），每个桶在反向传播期间一装满就开始全归约。为了检验梯度交换有多少能藏到反向计算后面，我们从 LeNet 换到 $64 \times 64$ Fashion-MNIST 图像上的 ResNet-18（每张图像 2.2G 次乘加，其 45 MB 梯度的每字节约 300 次训练浮点运算（FLOP），256 张图像的一步能让一块 RTX 4090 忙大约 100 ms）。我们用一次单步核对检验并行的一步算了什么，并在一块、两块和四块 GPU 上对照代价模型（cost model）测量弱缩放（weak scaling）与强缩放（strong scaling）。

```{.python .input #multi-gpu-practice-setup}
%%tab jax
# JAX and NCCL read these settings once, when they start, so this cell runs
# before the imports. XLA overlaps a collective with computation only when
# its latency-hiding scheduler is on. The 'vmm' allocator reserves nothing
# up front and maps each array into one contiguous range, where JAX's
# default allocator reserves most of every GPU at start-up and carves every
# array out of that block: one step below needs about 10 GB in one piece
# after many smaller arrays have come and gone, and a later cell starts a
# second JAX process on the same GPUs.
# On GPUs without peer-to-peer access, such as ours, set
# NCCL_LOCAL_REGISTER=0 in the environment before starting: NCCL's buffer
# registration fails there and prints a warning at every collective.
import os
os.environ.setdefault('XLA_PYTHON_CLIENT_ALLOCATOR', 'vmm')
os.environ['XLA_FLAGS'] = (os.environ.get('XLA_FLAGS', '') +
                           ' --xla_gpu_enable_latency_hiding_scheduler=true')
```

```{.python .input #multi-gpu-practice-multi-gpu-in-practice}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #multi-gpu-practice-multi-gpu-in-practice}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #multi-gpu-practice-multi-gpu-in-practice-1}
%%tab jax
import json
import re
import subprocess
import sys
from jax.sharding import NamedSharding, PartitionSpec as P
```

```{.python .input #multi-gpu-practice-multi-gpu-in-practice-1}
%%tab pytorch
import json
import os
import random
import sys
```

## 生产环境中的数据并行（Production Data Parallelism）
:label:`subsec_mgp-production`

### 执行模型（The Execution Model）

每个现代框架都用两种单程序多数据（single program, multiple data, SPMD）设计之一来驱动 $k$ 块 GPU：

1. **多进程（$k$ 份副本 + 集合通信库）：** 启动器（launcher）拉起 $k$ 个彼此独立的 Python 进程——每块 GPU 一个，各有自己的秩（rank），取自 $\{0, \ldots, k-1\}$，也各有自己的 CPU 线程——经 NCCL 同步梯度。每个进程里可以跑任意 Python 代码。
2. **编译器切分的单一程序：** 用户写下单设备的一步，并在设备网格（mesh）上标注其输入如何分片；编译器（compiler）切分计算，并自动插入、调度集合通信（collective） :cite:`Xu.Lee.Chen.ea.2021`。

:begin_tab:`pytorch`
PyTorch 用的是多进程设计：`torchrun` 启动 $k$ 个进程，`DistributedDataParallel`（分布式数据并行，DDP）包住模型（model）。笔记本是单个进程，因此辅助函数 `torchrun` 把一份自包含的脚本写到临时文件，运行 `torchrun --standalone --nproc-per-node=k`，再解析每个秩的 JSON 输出。
:end_tab:

:begin_tab:`jax`
JAX 用的是编译器切分的设计：`nnx.jit` 编译单设备的训练步，把复制的参数（parameter）（`P()`）和沿批量分片的输入（`P('data')`）放在一起，就会让 Shardy/GSPMD 划分器自动插入梯度全归约。
:end_tab:

```{.python .input #multi-gpu-practice-one-program-per-gpu}
%%tab pytorch
#@save
import glob
import subprocess
import tempfile

def torchrun(script, nproc, *args, env=None):  #@save
    """Run Python source in nproc processes; return their JSON lines."""
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, 'script.py')
        with open(path, 'w') as f:
            f.write(script)
        launcher = os.path.join(os.path.dirname(sys.executable), 'torchrun')
        # Each process prints to a file of its own (--redirects 1), so that
        # the lines of different processes cannot interleave
        run = subprocess.run(
            [launcher, '--standalone', f'--nproc-per-node={nproc}',
             '--log-dir', tmp, '--redirects', '1', path, *map(str, args)],
            capture_output=True, text=True, env={**os.environ, **(env or {})})
        if run.returncode != 0:
            raise RuntimeError(run.stderr[-3000:])
        logs = sorted(glob.glob(f'{tmp}/*/attempt_0/*/stdout.log'),
                      key=lambda log: int(log.split(os.sep)[-2]))  # By rank
        return [json.loads(line) for log in logs for line in open(log)
                if line.startswith('{')]

def init_distributed():  #@save
    """Join the process group of torchrun; return the rank, the number of
    processes, and the GPU of this process."""
    device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
    torch.cuda.set_device(device)
    torch.distributed.init_process_group('nccl', device_id=device)
    return (torch.distributed.get_rank(), torch.distributed.get_world_size(),
            device)
```

### 把通信与反向传播重叠（Overlapping Communication with the Backward Pass）

生产框架按层（layer）的相反顺序（也就是反向传播产生梯度的顺序）把梯度打成几十兆字节的桶，并在一个桶的最后一个梯度就绪时立刻启动该桶的异步（asynchronous）全归约 :cite:`Li.Zhao.Varma.ea.2020`（:numref:`fig_ddp_overlap`）。

![上：全归约等待整个反向传播。下：梯度被分组装进桶，反向传播一产生某个桶，该桶的全归约就开始。只有最后一个桶在反向传播结束后才跑；更早的桶只有在全归约于反向传播仍在进行时做完，才会被藏起来。](../img/mdl-perf-ddp-overlap.svg)
:label:`fig_ddp_overlap`

桶的大小在每次调用的延迟（latency）$\alpha$ 与重叠之间权衡（trade-off）：极小的桶会多次支付 $\alpha$，而单独一个巨大的桶要等反向传播结束才能开始。在理想的桶模型下——假定 GPU 之间的链路快到能在下一个桶装满之前做完每个桶，并且通信不会拖慢同时进行的反向计算核——除最后一个桶之外，其余桶都藏在反向传播后面。

:begin_tab:`pytorch`
DDP 在 1 MiB 处关闭第一个桶，其后的桶在 25 MiB 处关闭（`bucket_cap_mb`）。对 ResNet-18 的 45 MB 梯度，DDP 形成三个桶，大约 9、26 和 9 MB（最后那个 9 MB 的桶装着靠前的层，它们最后才被算出）。
:end_tab:

:begin_tab:`jax`
XLA 把梯度全归约合并到 30 MiB 的阈值（`--xla_gpu_all_reduce_combine_threshold_bytes`），把 ResNet-18 的 45 MB 梯度打成两对异步的 `all-reduce-start` / `all-reduce-done`，与反向计算并发调度。
:end_tab:

### 训练步（The Training Step）

我们定义 :numref:`sec_resnet` 里用于小图像的 ResNet-18（加了 `#@save`，供 :numref:`chap_cv` 使用），并清点它的梯度字节数 $S$（fp32 下为 45 MB）：

```{.python .input #multi-gpu-practice-ddp-really-run-1}
%%tab pytorch
def resnet18(num_classes, in_channels=1):  #@save
    """ResNet-18 for small images: a 3x3 stem without max-pooling, He
    initialization."""
    def stage(num_channels, first=False):
        return [d2l.Residual(num_channels, use_1x1conv=not first,
                             strides=1 if first else 2),
                d2l.Residual(num_channels)]
    net = nn.Sequential(
        # No stem bias: the batch normalization after the conv removes it
        nn.Conv2d(in_channels, 64, kernel_size=3, padding=1, bias=False),
        nn.BatchNorm2d(64), nn.ReLU(),
        *stage(64, first=True), *stage(128), *stage(256), *stage(512),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(512, num_classes))
    with torch.no_grad():  # Create the lazy parameters of the blocks
        net.eval()(torch.zeros(1, in_channels, 32, 32))
    for m in net.modules():  # He initialization, zero biases
        if isinstance(m, (nn.Conv2d, nn.Linear)):
            nn.init.kaiming_normal_(m.weight, nonlinearity='relu')
            if m.bias is not None:
                nn.init.zeros_(m.bias)
    return net.train()
```

```{.python .input #multi-gpu-practice-ddp-really-run-1}
%%tab jax
def resnet18(num_classes, in_channels=1, *, rngs):  #@save
    """ResNet-18 for small images: a 3x3 stem without max-pooling, He
    initialization."""
    he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
    def stage(num_channels, in_channels, first=False):
        return [d2l.Residual(num_channels, use_1x1conv=not first,
                             strides=1 if first else 2,
                             in_channels=in_channels, rngs=rngs),
                d2l.Residual(num_channels, in_channels=num_channels,
                             rngs=rngs)]
    return nnx.Sequential(
        # No stem bias: the batch normalization after the conv removes it.
        # Running averages decay 0.9, two-pass variance
        nnx.Conv(in_channels, 64, (3, 3), padding='same', use_bias=False,
                 kernel_init=he, rngs=rngs),
        nnx.BatchNorm(64, momentum=0.9, use_fast_variance=False, rngs=rngs),
        nnx.relu,
        *stage(64, 64, first=True), *stage(128, 64), *stage(256, 128),
        *stage(512, 256),
        lambda X: X.mean(axis=(1, 2)),  # Global average pooling
        nnx.Linear(512, num_classes, kernel_init=he, rngs=rngs))
```

接下来载入 Fashion-MNIST，并计算 ResNet-18 的参数个数 `num_params` 与 fp32 梯度体积 `S`：

:begin_tab:`pytorch`
我们还算出 DDP 在启动全归约之前所装的、逆序的 1 MiB 与 25 MiB 梯度桶 `buckets`。
:end_tab:

```{.python .input #multi-gpu-practice-the-training-step-1}
%%tab pytorch
d2l.FashionMNIST()                   # Download once, before any process runs
net = resnet18(10)
num_params = d2l.num_params(net)
S = 4 * num_params                   # Gradient bytes in fp32
# DDP's buckets: the gradients in the order in which the backward pass
# produces them, the reverse of the parameters', the first bucket closed
# at 1 MiB and every later one at 25 MiB
buckets, size = [], 0
for p in reversed(list(net.parameters())):
    size += 4 * p.numel()
    if size >= (25 if buckets else 1) * 2**20:
        buckets, size = buckets + [size], 0
buckets += [size] if size else []
last_bucket = buckets[-1]            # Bytes of the bucket sent last
print(f'{num_params / 1e6:.1f}M parameters, S = {S / 1e6:.0f} MB in buckets '
      f'of {", ".join(f"{b / 1e6:.1f}" for b in buckets)} MB')
```

```{.python .input #multi-gpu-practice-the-training-step-1}
%%tab jax
data = d2l.FashionMNIST()
X_train = jax.image.resize(data.train[0][..., None] / np.float32(255),
                           (len(data.train[0]), 64, 64, 1), 'bilinear')
y_train = jnp.asarray(data.train[1], jnp.int32)
num_params = d2l.num_params(resnet18(10, rngs=nnx.Rngs(d2l.get_key())))
S = 4 * num_params                   # Gradient bytes in fp32
print(f'{num_params / 1e6:.1f}M parameters, S = {S / 1e6:.0f} MB')
```

现在我们定义在 $64 \times 64$ Fashion-MNIST 图像上的数据并行训练步：

:begin_tab:`pytorch`
`TRAIN_DDP` 把 `resnet18` 包进 `DDP`，并跨进程给 `train_step` 计时（可选 `model.no_sync()`，也可做计算核的性能分析（profile））。
:end_tab:

:begin_tab:`jax`
`setup` 把模型和数据集（dataset）复制到 `'data'` 网格上，`train_step` 则在分片后的小批量（minibatch）下标 `idx` 上跑一步经过 jit 的随机梯度下降（stochastic gradient descent, SGD）更新。
:end_tab:

```{.python .input #multi-gpu-practice-ddp-really-run-2}
%%tab pytorch
TRAIN_DDP = r'''
import contextlib, json, sys, torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from d2l import torch as d2l

rank, k, device = d2l.init_distributed()
torch.backends.cudnn.benchmark = True  # Tune convolutions for fixed shapes
# b examples per GPU and step; sync=0 skips the gradient allreduce, and
# profile=1 also reports the device time per step of NCCL and other kernels
b, num_steps, seed, sync, profile = map(int, sys.argv[1:])
torch.manual_seed(seed)                # The same permutations everywhere

data = d2l.FashionMNIST().train        # A copy on every GPU, at 64 x 64
X = F.interpolate(data.data.to(device)[:, None] / 255, 64, mode='bilinear')
y = data.targets.to(device)
model = DDP(d2l.resnet18(10).to(device), device_ids=[device])
opt = torch.optim.SGD(model.parameters(), lr=0.1)

def minibatches():
    """This process's b examples of every global minibatch of k * b."""
    while True:
        perm = torch.randperm(len(y), device=device)
        for s in range(len(y) // (k * b)):
            yield perm[(s * k + rank) * b:][:b]

def train_step(i):
    opt.zero_grad(set_to_none=True)
    # Under no_sync, which must enclose the forward pass as well, each GPU
    # keeps its own gradient
    with model.no_sync() if not sync else contextlib.nullcontext():
        F.cross_entropy(model(X[i]), y[i]).backward()
    opt.step()

batches = minibatches()
t = d2l.Benchmark(lambda: train_step(next(batches)), warmup=10,
                  repeats=num_steps).time
result = {'rank': rank, 'step_time': t}
if profile:
    kernels = d2l.kernel_times(lambda: train_step(next(batches)))
    result['comm'] = sum(ms for name, ms in kernels.items() if 'nccl' in name)
    result['compute'] = sum(kernels.values()) - result['comm']
print(json.dumps(result))
dist.destroy_process_group()
'''
```

```{.python .input #multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-1}
%%tab jax
def setup(k, key):
    """ResNet-18 with SGD and the training set, replicated on k GPUs."""
    mesh = jax.make_mesh((k,), ('data',), devices=jax.devices()[:k],
                         axis_types=(jax.sharding.AxisType.Auto,))
    replicated = NamedSharding(mesh, P())
    model = resnet18(10, rngs=nnx.Rngs(key))
    opt = nnx.Optimizer(model, optax.sgd(0.1), wrt=nnx.Param)
    for m in (model, opt):
        nnx.update(m, jax.device_put(nnx.state(m), replicated))
    return mesh, model, opt, jax.device_put((X_train, y_train), replicated)

def minibatches(mesh, batch_size):
    """Indices of random minibatches, split across the GPUs of the mesh."""
    rng, n = np.random.default_rng(), len(y_train)
    while True:
        perm = rng.permutation(n)
        for i in range(0, n - batch_size + 1, batch_size):
            yield jax.device_put(perm[i:i + batch_size],
                                 NamedSharding(mesh, P('data')))

@nnx.jit
def train_step(model, opt, X, y, idx):
    """One SGD step on the examples idx, written for a single device."""
    def loss_fn(model):
        return optax.softmax_cross_entropy_with_integer_labels(
            model(X[idx]), y[idx]).mean()
    loss, grads = nnx.value_and_grad(loss_fn)(model)
    opt.update(model, grads)
    return loss
```

### 单步核对（A One-Step Check）

与 LeNet 不同，ResNet-18 含有批量归一化（batch normalization）（:numref:`sec_batch_norm`），它用小批量的均值（mean）和方差（variance）归一化每个通道（channel）。当 256 个样本的小批量被分到两块 GPU 上时，每块 GPU 是用自己那 128 个样本的分片统计量（statistics）来归一化（相当于在一块 GPU 上对两个各 128 个样本的微批量（micro-batch）做梯度累积（gradient accumulation）），还是各 GPU 跨卡同步全局 256 个样本的统计量？让我们把双 GPU 的更新拿去和两种单 GPU 参照比较。

```{.python .input #multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-5}
%%tab pytorch
CHECK_DDP = r'''
import copy, json, sys, torch
import torch.distributed as dist
from torch.nn import functional as F
from torch.nn.parallel import DistributedDataParallel as DDP
from d2l import torch as d2l

rank, k, device = d2l.init_distributed()
torch.backends.cudnn.allow_tf32 = False  # Full fp32 convolutions
torch.manual_seed(int(sys.argv[1]))      # The same model and data everywhere
X = torch.rand(256, 1, 64, 64, device=device)
y = torch.randint(0, 10, (256,), device=device)
model = d2l.resnet18(10).to(device)
ref = copy.deepcopy(model)               # An unwrapped copy for one GPU

def update(net, shards):
    """Parameter change of one SGD step on the mean loss over the shards."""
    before = [p.detach().clone() for p in net.parameters()]
    for X_j, y_j in shards:
        (F.cross_entropy(net(X_j), y_j) / len(shards)).backward()
    with torch.no_grad():
        for p, b in zip(net.parameters(), before):
            p -= 0.1 * p.grad
    return [p.detach() - b for p, b in zip(net.parameters(), before)]

ddp = update(DDP(model, device_ids=[device]),
             [(X.chunk(k)[rank], y.chunk(k)[rank])])
if rank == 0:
    gap = lambda u: max((a - b).abs().max().item() for a, b in zip(ddp, u))
    halves = update(copy.deepcopy(ref), list(zip(X.chunk(k), y.chunk(k))))
    print(json.dumps({'largest': max(u.abs().max().item() for u in ddp),
                      'full': gap(update(ref, [(X, y)])),
                      'halves': gap(halves)}))
dist.destroy_process_group()
'''
if d2l.num_gpus() >= 2:
    r = d2l.torchrun(CHECK_DDP, 2, random.getrandbits(32))[0]
    print(f"largest update {r['largest']:.1e}\n"
          f"largest difference from one GPU on all 256: {r['full']:.1e}\n"
          f"largest difference from one GPU on two accumulated halves: "
          f"{r['halves']:.1e}")
```

```{.python .input #multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-5}
%%tab jax
key = d2l.get_key()                   # One initialization for every step
idx = np.random.default_rng().permutation(len(y_train))[:256]

def update(k, idx):
    """Parameter change of one step on k GPUs on the examples idx."""
    mesh, model, opt, (X, y) = setup(k, key)
    before = jax.tree.map(np.asarray, nnx.state(model, nnx.Param))
    train_step(model, opt, X, y,
               jax.device_put(idx, NamedSharding(mesh, P('data'))))
    return jax.tree.leaves(jax.tree.map(lambda p, b: np.asarray(p) - b,
                                        nnx.state(model, nnx.Param), before))

with jax.default_matmul_precision('highest'):  # Full fp32 convolutions
    two = update(min(2, jax.device_count()), idx)
    full = update(1, idx)
    # For SGD, the mean of the steps on the two halves is the step on
    # their accumulated gradients
    halves = [(a + b) / 2 for a, b in zip(*(update(1, half)
                                            for half in np.split(idx, 2)))]
gap = lambda u: max(np.abs(a - b).max() for a, b in zip(two, u))
print(f'largest update {max(np.abs(u).max() for u in two):.1e}\n'
      f'largest difference from one GPU on all 256: {gap(full):.1e}\n'
      f'largest difference from one GPU on two accumulated halves: '
      f'{gap(halves):.1e}')
```

:begin_tab:`pytorch`
默认情况下，PyTorch 的 DDP 用每个分片自己的统计量归一化该 GPU 的分片——与两段累积起来的半批量相符到约 $10^{-7}$，而与全批量统计量相差几个百分点（换成 `nn.SyncBatchNorm` 会同步全局统计量，代价是额外的集合通信；练习 :exref:`ex_mgp-syncbn`）。
:end_tab:

:begin_tab:`jax`
因为批量轴沿 `'data'` 网格轴分片，且处于 `Auto` 模式，XLA 的划分器在整个小批量上全局计算批量归一化的均值和方差——与单 GPU 上 256 个样本的一步相符，并在两个大的梯度缓冲区（buffer）旁边，为逐通道的批量归一化统计量插入若干小的全归约：
:end_tab:

```{.python .input #multi-gpu-practice-a-one-step-check-1}
%%tab jax
def allreduce_megabytes(compiled):  #@save
    """Megabytes of fp32 results of each allreduce in a compiled program,
    in the order in which the program runs them."""
    sizes = []
    for line in compiled.as_text().splitlines():
        # A synchronous all-reduce, or the -done half of an asynchronous
        # pair, whose result type lists the summed arrays only
        if re.search(r' all-reduce(-done)?\(', line):
            result = line.split(' = ')[1].split(' all-reduce')[0]
            sizes.append(sum(4 * math.prod(map(int, dims.split(',')))
                             for dims in re.findall(r'f32\[([\d,]+)\]',
                                                    result)) / 1e6)
    return sizes
```

:begin_tab:`jax`
在多 GPU 网格上编译 `train_step` 并套用 `allreduce_megabytes`，会看到两次大的梯度全归约（`big`，最后那个缓冲区记为 `last_bucket`），旁边是逐通道批量归一化的小全归约：
:end_tab:

```{.python .input #multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-3}
%%tab jax
mesh, model, opt, (X, y) = setup(jax.device_count(), d2l.get_key())
idx = next(minibatches(mesh, 256 * mesh.size))
compiled = train_step.lower(model, opt, X, y, idx).compile()
sizes = allreduce_megabytes(compiled)  # One entry per allreduce
big = [m for m in sizes if m > 1]      # Gradient buffers, above 1 MB
last_bucket = 1e6 * big[-1]            # Bytes of the buffer sent last
print(f'{len(sizes)} allreduces: {len(big)} of '
      f'{" and ".join(f"{m:.1f}" for m in big)} MB, the other '
      f'{len(sizes) - len(big)} of {sum(sizes) - sum(big):.2f} MB together')
```

## 四块 GPU 上的缩放（Scaling on Four GPUs）
:label:`subsec_mgp-scaling`

现在我们在 $k \in \{1, 2, 4\}$ 块 GPU 上测量弱缩放（每块 GPU 256 个样本）和强缩放（全局 512 个样本）。

```{.python .input #multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-4}
%%tab pytorch
def step_time(k, b, num_steps=50):
    """Seconds per DDP step on k GPUs with b examples per GPU."""
    ranks = d2l.torchrun(TRAIN_DDP, k, b, num_steps, random.getrandbits(32),
                         1, 0)          # Allreduce the gradients, no profile
    return max(r['step_time'] for r in ranks)
```

```{.python .input #multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-4}
%%tab jax
def stepper(k, b):
    """One data-parallel step on k GPUs with b examples per GPU, as a
    function without arguments."""
    mesh, model, opt, (X, y) = setup(k, d2l.get_key())
    batches = minibatches(mesh, k * b)
    return lambda: train_step(model, opt, X, y, next(batches))

def step_time(k, b, num_steps=50):
    """Seconds per data-parallel step on k GPUs with b examples per GPU."""
    return d2l.Benchmark(stepper(k, b), warmup=10, repeats=num_steps).time
```

我们先在一次裸的、经由 NCCL 的 256 MB 全归约上测量 $\beta_\textrm{link}$，并比较弱缩放下暴露（exposed）通信时间 $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ 的两个预测：

1. **不重叠：** 大小为 $S = 45$ MB 的整次环全归约（ring allreduce）都暴露在外（$\frac{2(k-1)}{k} S \beta_\textrm{link}$）。
2. **桶完全重叠：** 反向传播结束后，只有最后的桶或缓冲区（$last\_bucket$）暴露在外。

```{.python .input #multi-gpu-practice-communication-predicted-and-measured-1}
%%tab pytorch
ALLREDUCE = r'''
import json, torch
import torch.distributed as dist
from d2l import torch as d2l

_, _, device = d2l.init_distributed()
x = torch.zeros(2**26, device=device)   # 64M floats: 256 MB
t = d2l.Benchmark(lambda: dist.all_reduce(x), repeats=10).time
print(json.dumps({'beta_link': t / x.nbytes}))  # Each GPU sends S at k = 2
dist.destroy_process_group()
'''
def allreduce_beta(env=None):
    """beta_link of a bare 256 MB allreduce on two GPUs: the seconds
    per byte that each GPU sends."""
    return max(r['beta_link'] for r in d2l.torchrun(ALLREDUCE, 2, env=env))
```

```{.python .input #multi-gpu-practice-communication-predicted-and-measured-1}
%%tab jax
ALLREDUCE = r'''
import json, jax
from jax import numpy as jnp
from jax.sharding import NamedSharding, PartitionSpec as P
from d2l import jax as d2l

mesh = jax.make_mesh((2,), ('data',), devices=jax.devices()[:2])
x = jnp.zeros((2, 2**26), device=NamedSharding(mesh, P('data')))  # 256 MB
psum = jax.jit(jax.shard_map(lambda x: jax.lax.psum(x, 'data'), mesh=mesh,
                             in_specs=P('data'), out_specs=P('data')))
t = d2l.Benchmark(lambda: psum(x), repeats=10).time
print(json.dumps({'beta_link': t / (x.nbytes / mesh.size)}))  # S per GPU
'''
def allreduce_beta(env=None):
    """beta_link of a bare 256 MB allreduce on two GPUs: the seconds
    per byte that each GPU sends."""
    run = subprocess.run([sys.executable, '-c', ALLREDUCE], check=True,
                         capture_output=True, text=True,
                         env={**os.environ, **(env or {})})
    return json.loads(run.stdout.splitlines()[-1])['beta_link']
```

调用 `allreduce_beta()` 得到测得的链路代价 `beta_link`，由此计算 `exposed[k]`，对象是 $k \in \{2, 4\}$ 块 GPU，模型分别是不重叠（$2(k-1)S\beta_\textrm{link}/k$）与完全重叠（`last_bucket`）：

```{.python .input #multi-gpu-practice-ddp-really-run-5}
%%tab pytorch, jax
if d2l.num_gpus() >= 2:
    beta_link = allreduce_beta()
    print(f'bus bandwidth = {1e-9 / beta_link:.2f} GB/s '
          f'(beta_link = {1e9 * beta_link:.2f} ns/byte)')
    exposed = {}                   # Predicted exposed seconds per step
    for k in (2, 4):
        ring = 2 * (k - 1) / k     # Bytes that each GPU sends, per byte of S
        exposed[k] = (ring * S * beta_link, ring * last_bucket * beta_link)
        print(f'k={k}: exposed {1e3 * exposed[k][0]:.0f} ms without overlap '
              f'({ring:.1f} S beta_link), {1e3 * exposed[k][1]:.0f} ms with '
              f'full overlap (last bucket)')
```

现在我们在 $k \in \{1, 2, 4\}$ 块 GPU 上、以每块 GPU 256 个样本（`step_time(k, 256)`）测量弱缩放，并把测得的吞吐量（throughput）、缩放效率（efficiency），以及暴露的开销 `weak[k] - weak[1]`，与两个预测相比较：

```{.python .input #multi-gpu-practice-ddp-really-run-3}
%%tab pytorch, jax
ks = [k for k in (1, 2, 4) if k <= d2l.num_gpus()]
weak = {k: step_time(k, 256) for k in ks}
for k in ks:
    print(f'{k} GPU(s): {k * 256 / weak[k]:5.0f} examples/s, speedup '
          f'{k * weak[1] / weak[k]:.2f}, efficiency {weak[1] / weak[k]:.0%}')
    if k > 1:  # Predicted: the one-GPU step plus the exposed communication
        none, full = (weak[1] / (weak[1] + e) for e in exposed[k])
        print(f'{"":10s}predicted {none:.0%} without overlap, {full:.0%} '
              f'with full overlap; exposed {1e3 * (weak[k] - weak[1]):.0f} ms')
```

总线带宽（bus bandwidth）约 2.4 GB/s 时，45 MB 的不重叠全归约在两块 GPU 上约 18 ms，在四块上约 28 ms。在我们的弱缩放测量里，四块 GPU 的吞吐量是一块 GPU 的 $3.1\text{--}3.3\times$（缩放效率 77–83%）——与不重叠的预测相当接近，并且远达不到桶完全重叠的预测。

在强缩放下（全局批量固定为 512 个样本，因此 $k$ 块 GPU 中的每一块处理 $512/k$ 个样本，而通信量保持不变），效率在 $k = 4$ 时进一步下降：

```{.python .input #multi-gpu-practice-ddp-really-run-4}
%%tab pytorch, jax
strong = {k: step_time(k, 512 // k) for k in ks}
for k in ks:
    print(f'{k} GPU(s), {512 // k} examples each: speedup '
          f'{strong[1] / strong[k]:.2f}, efficiency '
          f'{strong[1] / strong[k] / k:.0%}')
d2l.plot(ks, [ks, [k * weak[1] / weak[k] for k in ks],
              [strong[1] / strong[k] for k in ks]], 'GPUs', 'speedup',
         legend=['linear', 'weak (256 per GPU)', 'strong (512 in all)'],
         fmts=('k:', '-o', '--s'))
```

### 桶模型的假设（Assumptions of the Bucket Model）

为什么重叠藏住的通信这么少？桶模型假定：（1）每个桶的全归约在反向传播期间启动；（2）NCCL 跑在它裸基准（benchmark）的速率上；（3）反向计算核在 NCCL 同时运行时不会变慢。在三种配置下对 GPU 0 做性能分析——1 块 GPU、2 块 GPU 且不通信、2 块 GPU 且通信——可以检验这三条假定：

```{.python .input #multi-gpu-practice-predicted-and-measured-communication-2}
%%tab pytorch
def profile_step(k, b, communicate=True):
    """Seconds per DDP step on k GPUs with b examples per GPU, and device
    milliseconds per step on GPU 0 of computation and of NCCL's kernels;
    without communication, every GPU steps on its own shard's gradient."""
    ranks = d2l.torchrun(TRAIN_DDP, k, b, 50, random.getrandbits(32),
                         int(communicate), 1)
    return (max(r['step_time'] for r in ranks), ranks[0]['compute'],
            ranks[0]['comm'])
```

```{.python .input #multi-gpu-practice-predicted-and-measured-communication-2}
%%tab jax
def local_stepper(k, b):
    """The step of `stepper` without communication: inside shard_map every
    GPU sees only its shard, normalizes it with the shard's own batch
    statistics, and steps on its own shard's gradient."""
    mesh, model, opt, (X, y) = setup(k, d2l.get_key())
    batches = minibatches(mesh, k * b)
    graphdef, state = nnx.split((model, opt))
    def local(state, X, y, idx):
        model, opt = nnx.merge(graphdef, state)
        train_step(model, opt, X, y, idx)
        return nnx.state((model, opt))
    # With check_vma=False autodiff adds no sum over the GPUs, and the
    # copies, which then drift apart, are returned as if they were equal
    local = jax.jit(jax.shard_map(local, mesh=mesh, check_vma=False,
                                  in_specs=(P(), P(), P(), P('data')),
                                  out_specs=P()))
    def step():
        nonlocal state
        state = local(state, X, y, next(batches))
        return state
    return step

def profile_step(k, b, communicate=True):
    """Seconds per step on k GPUs with b examples per GPU, and device
    milliseconds per step on GPU 0 of computation and of NCCL's kernels:
    the two gradient allreduces and the small allreduces of the batch
    normalization statistics."""
    step = stepper(k, b) if communicate else local_stepper(k, b)
    t = d2l.Benchmark(step, warmup=10, repeats=50).time
    kernels = d2l.kernel_times(step)
    comm = sum(ms for name, ms in kernels.items() if 'nccl' in name.lower())
    return t, sum(kernels.values()) - comm, comm
```

在每块 GPU $b = 256$ 个样本上跑 `profile_step`，跨三种配置——一块 GPU、两块 GPU 且不同步梯度、两块 GPU 且做全归约——把墙钟（wall-clock）步时间拆成设备计算与 NCCL 计算核的时间：

```{.python .input #multi-gpu-practice-predicted-and-measured-communication-1}
%%tab pytorch, jax
if d2l.num_gpus() >= 2:
    for k, communicate in ((1, True), (2, False), (2, True)):
        t, compute, comm = profile_step(k, 256, communicate)
        name = f'{k} GPU' + ('s' if k > 1 else '') + (
            '' if communicate else ' without communication')
        print(f'{name + ":":30s}{1e3 * t:6.1f} ms per step; GPU 0 computes '
              f'{compute:6.1f} ms, communicates {comm:5.1f} ms')
```

两块 GPU 在不通信时与一块 GPU 速度完全相同，NCCL 的计算核跑 20–22 ms（与 18 ms 的裸基准相符）。失败的是第三条假定：**当 NCCL 与反向传播同时运行时，计算核本身变慢 8–13 ms**。在没有对等访问（peer-to-peer）的 GPU 上，NCCL 用自己的 GPU 流式多处理器（streaming multiprocessor, SM）计算核，经主机内存拷贝数据；这些计算核占用了反向传播本来要用的流式多处理器和内存带宽。

一个未写入文档的 NCCL 标志（`NCCL_SHM_USE_CUDA_MEMCPY=1`，存在于 NCCL 2.28–2.30）可以在裸的微基准（microbenchmark）里，把那些主机内存拷贝卸载到 GPU 的 DMA 复制引擎（copy engine）上：

:begin_tab:`pytorch`
同一个标志在全归约与反向计算重叠时会使 DDP 死锁。
:end_tab:

```{.python .input #multi-gpu-practice-ddp-really-run-6}
%%tab pytorch, jax
if d2l.num_gpus() >= 2:
    # An undocumented parameter of NCCL's transport through host memory. It
    # exists in NCCL 2.28.9 (bundled with PyTorch 2.11) and 2.30.4 (with
    # jaxlib 0.12); the library of NCCL 2.31.2 no longer contains it
    beta_ce = allreduce_beta({'NCCL_SHM_USE_CUDA_MEMCPY': '1'})
    print(f'bus bandwidth {1e-9 / beta_link:.2f} GB/s by default, '
          f'{1e-9 / beta_ce:.2f} GB/s with the copy engines '
          f'({beta_link / beta_ce:.1f}x)')
```

在由 NVLink 连接的数据中心 GPU 上（每个方向 450–900 GB/s，:numref:`subsec_hw-interconnects`），ResNet-18 的 45 MB 全归约远不到一毫秒，并达到接近线性的缩放。即便缩放理想，数据并行仍然在每张卡上复制全部 $16N$ 字节的参数与优化器（optimizer）状态；:numref:`sec_sharding` 把这份状态划分到各 GPU 上。

## 小结

生产环境中的数据并行驱动 $k$ 块 GPU，或者经由经 NCCL 同步的 $k$ 个独立进程，或者经由编译器切分的单一程序，把梯度装进 25–30 MiB 的桶，以便全归约与反向传播重叠。对照单 GPU 参照的单步核对会揭示，批量归一化用的是分片统计量，还是经由额外集合通信得到的全局统计量。在我们的四块 RTX 4090 上（经主机内存通信，总线带宽 2.4 GB/s），弱缩放下四块 GPU 给出一块 GPU 吞吐量的 $3.1\text{--}3.3\times$，而计算核分析表明，经主机中转的 NCCL 计算核所造成的 SM 争用（contention），把通信与反向计算重叠所省下的时间又收回了大部分。

## 练习

:begin_tab:`pytorch`
1. [code] **切分数据。** 在 `TRAIN_DDP` 里，秩 $r$ 取起始于 $(sk + r)b$ 的那一段，这一段来自第 $s$ 步的一份共享随机置换（permutation）。
    1. 从这个偏移里去掉 `rank`，使每个进程取同样的 $b$ 个样本。预测 $k = 2$ 时的 `step_time` 以及平均后的梯度会怎样，并在每个秩上打印小批量的校验和来验证。
    1. 恢复这个偏移，但给每个秩不同的随机种子（seed）。小批量切分的哪一条性质丢了？
    1. 提出一条轻量的运行时断言，能在第一步抓住各秩上完全相同的数据分片。
:end_tab:

:begin_tab:`jax`
1. [code] **切分数据。** 在 `minibatches` 里，下标用 `P('data')` 放置。
    1. 改用 `P()` 放置，使每块 GPU 收到全部下标。预测编译后的 `train_step` 含有哪些集合通信，以及 `step_time(2, 256)` 与 `step_time(1, 256)` 相比如何，然后两者都检查。
    1. 恢复 `P('data')`，并在 `train_step` 里把 `X[idx]` 约束为 `NamedSharding(mesh, P(None, 'data'))`，从而把图像高度分到各 GPU。对一次 $3 \times 3$ 卷积（convolution），相邻 GPU 必须交换哪些边界值，编译后的 HLO 里出现的是哪种集合通信？
:end_tab:

2. **弱缩放外推。** 设 $k$ 块 GPU 上的一步等于单 GPU 时间 $t_1$，再加上与环流量 $2(k-1)S/k$ 成比例的暴露通信。
    1. 用单独一个常数表示弱缩放效率 $E(k) = t_1 / t_{\textrm{step}}(k)$，在测得的 $E(2)$ 上标定它，并把它对 $E(4)$ 的预测与 :numref:`subsec_mgp-scaling` 中的测量值比较。
    1. 若在每块 GPU 上对 256 个样本的 $a$ 个微批量做梯度累积（只在最后一个微批量上通信），求最小的 $a$，使 $E(4)$ 达到 95%，并说明全局批量大小（global batch size）如何变化。

:begin_tab:`pytorch`
3. [code] **桶的大小。** ● 这样建模桶的重叠（:numref:`fig_ddp_overlap`）：假定时长为 $t_b$ 的反向传播释放 $n$ 个相等的桶，释放时刻为 $i\,t_b/n$（$i = 1, \ldots, n$），每个桶的全归约按顺序耗时 $\alpha + \tau/n$，其中 $\tau = S\,\beta_\textrm{link}$。
    1. 证明反向传播结束后暴露的通信是
       $$t_{\textrm{exposed}}(n) = \max\Bigl(\alpha + \frac{\tau}{n},\;
       n\alpha + \tau - \frac{n-1}{n}\,t_b\Bigr),$$
       并求最优的 $n$，分别在 $\tau < t_b$ 与 $\tau > t_b$ 时。
    1. 把 `bucket_cap_mb` 从 1 MB 扫到 100 MB（在 `DDP` 里，$k = 2$），并把测得的暴露通信与该模型比较。
   :exlabel:`ex_mgp-buckets`

4. [code] **同步的批量归一化。** ● :numref:`subsec_mgp-production` 的单步核对表明，DDP 默认用本地统计量归一化每个分片。
    1. 转换 `model`，它在 `CHECK_DDP` 里，用 `nn.SyncBatchNorm.convert_sync_batchnorm`，并且要在包进 `DDP` 之前，然后重做这次核对。它现在与哪一种单 GPU 参照相符？
    1. 数一数 `SyncBatchNorm` 每步多出来的集合通信，测量 $k = 2$ 与 $k = 4$ 时的 `step_time`，并解释为什么它们的时间超过字节体积乘以 $\beta_\textrm{link}$。
   :exlabel:`ex_mgp-syncbn`
:end_tab:

:begin_tab:`jax`
3. [code] **桶的大小。** ● 这样建模桶的重叠（:numref:`fig_ddp_overlap`）：假定时长为 $t_b$ 的反向传播释放 $n$ 个相等的桶，释放时刻为 $i\,t_b/n$（$i = 1, \ldots, n$），每个桶的全归约按顺序耗时 $\alpha + \tau/n$，其中 $\tau = S\,\beta_\textrm{link}$。
    1. 证明反向传播结束后暴露的通信是
       $$t_{\textrm{exposed}}(n) = \max\Bigl(\alpha + \frac{\tau}{n},\;
       n\alpha + \tau - \frac{n-1}{n}\,t_b\Bigr),$$
       并求最优的 $n$，分别在 $\tau < t_b$ 与 $\tau > t_b$ 时。
    1. 在新的进程里把 `--xla_gpu_all_reduce_combine_threshold_bytes` 从 1 MB 扫到 100 MB，数一数由此得到的梯度全归约，并把测得的暴露通信与该模型比较。
   :exlabel:`ex_mgp-buckets`

4. [code] **批量归一化的统计量。** ● 在 `nnx.jit` 下、带 `Auto` 网格轴时，批量归一化跨全部 GPU 计算全局统计量。
    1. 解释 `allreduce_megabytes(compiled)` 中的 74 次小全归约：它们对应 `BatchNorm` 层在 `resnet18` 里的数目，以及前向传播（forward pass）和反向传播。
    1. 在编译前调用 `model.eval()`，使 `BatchNorm` 使用滑动平均而不是批量统计量，验证那些小全归约消失，并测量它们在 $k = 1, 2, 4$ 时花掉多少步时间。
   :exlabel:`ex_mgp-syncbn`
:end_tab:

[讨论](https://d2l.discourse.group/t/36792)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §13.6]{.kicker}

实践中的分布式数据并行（DDP）：装桶与重叠（Distributed Data Parallel (DDP) in Practice: Bucketing and Overlap）<br>**多进程与编译器的单程序多数据 · 梯度装桶 · 反向重叠 · 批量归一化的语义 · 缩放与 SM 争用**
:::
:::

::: {.slide title="从玩具 LeNet 到计算密集的 ResNet-18（From Toy LeNet to Compute-Heavy ResNet-18）" only="pytorch"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么 LeNet 在 §{sec_multi_gpu} 停住了：** 一条 Python 线程按顺序向两块 GPU 派发（$k \cdot h_{\textrm{step}}$），而且全归约一直等到 `backward()` 结束。
- **生产环境 DDP 的补救：** 每块 GPU **拉起 1 个进程**（`torchrun`），在 `backward()` *期间*启动装进桶的全归约。
- **ResNet-18 基准（$64 \times 64$，$b=256$）：** 让每块 RTX 4090 每步忙上 $\sim 100\text{ ms/step}$，参数共 $11.2\text{M}$ 个（$S = 45\text{ MB}$），从而把真正的通信重叠暴露出来。
:::

::: {.col .fig .big}
@fig:ch13-perf-lenet-vs-resnet18
:::
:::
:::

::: {.slide title="从玩具 LeNet 到计算密集的 ResNet-18（From Toy LeNet to Compute-Heavy ResNet-18）" only="jax"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么 LeNet 在 §{sec_multi_gpu} 停住了：** 一条 Python 线程按顺序向两块 GPU 派发（$k \cdot h_{\textrm{step}}$），而且全归约一直等到 `backward()` 结束。
- **编译得到的数据并行补救：** 编译出 **1 个多 GPU 程序**（`jax.jit`），由 XLA 插入的全归约在反向传播*期间*运行。
- **ResNet-18 基准（$64 \times 64$，$b=256$）：** 让每块 RTX 4090 每步忙上 $\sim 100\text{ ms/step}$，参数共 $11.2\text{M}$ 个（$S = 45\text{ MB}$），从而把真正的通信重叠暴露出来。
:::

::: {.col .fig .big}
@fig:ch13-perf-lenet-vs-resnet18
:::
:::
:::

::: {.slide title="多进程 SPMD：每块 GPU 一个 Python 进程（Multi-Process SPMD: One Python Process per GPU）" only="pytorch"}
[执行模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **多进程 SPMD（`torchrun` + `DDP`）：** 拉起 $k$ 个独立的 Python 进程（每块 GPU 一个）；自动微分（autograd）钩子（hook）在 `backward()` 期间发起异步的 NCCL 桶全归约。
:::

::: {.col .fig .big}
@fig:ch13-perf-spmd-models@pytorch
:::
:::
:::

::: {.slide title="编译器切分的 SPMD：k 块 GPU 共用一个程序（Compiler-Partitioned SPMD: One Program for k GPUs）" only="jax"}
[执行模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **编译器切分的 SPMD（`jax.jit` + `Mesh`）：** 一个进程跟踪带 `NamedSharding` 标注的单设备函数；XLA（GSPMD/Shardy）在 HLO 里插入并重叠 NCCL 集合通信。
:::

::: {.col .fig .big}
@fig:ch13-perf-spmd-models@jax
:::
:::
:::

::: {.slide title="生产环境的 DDP 如何修好手写的循环（How Production DDP Fixes the Hand-Written Loop）" only="pytorch"}
[PyTorch 的 DDP]{.kicker}

::: {.cols .vc}
::: {.col}
- **并行的主机派发（$1 \cdot h_{\textrm{step}}$）：** $k$ 个 `torchrun` 秩各自并发驱动自己的 GPU，去掉单线程的 $k \cdot h_{\textrm{step}}$ 瓶颈。
- **环或树的 NCCL 集合通信：** 替换枢纽成为瓶颈的 $O(kS)$ 星型收集与散射，改用带宽最优的 $\frac{2(k-1)}{k}S$ NCCL 集合通信。
- **流水化的反向钩子：** 在更早的层仍在反向传播时，对 $25\text{ MiB}$ 的逆序桶发起异步全归约。
:::

::: {.col .fig .big}
@fig:ch13-perf-torchrun-ddp
:::
:::
:::

::: {.slide title="编译器切分如何自动完成数据并行（How Compiler Partitioning Automates Data Parallelism）" only="jax"}
[JAX 的分片 JIT]{.kicker}

::: {.cols .vc}
::: {.col}
- **单设备的用户代码：** 你写一个普通的 `train_step(model, opt, X, y, idx)`，不用手写 `shard_map`、`ravel_pytree` 或 `lax.psum`。
- **自动合成集合通信：** 把权重标成复制（`P()`）、把批量下标标成分片（`P('data')`），就告诉 XLA 自动插入梯度全归约。
- **30 MiB 的异步合并：** XLA 把全归约合并到最多 $30\text{ MiB}$，并在 `all-reduce-start` 与 `all-reduce-done` 之间调度反向计算。
:::

::: {.col .fig .big}
@fig:ch13-perf-jax-mesh-sharding
:::
:::
:::

::: {.slide title="用 torchrun 与 DDP 做到每块 GPU 一个进程（One Process per GPU with torchrun and DDP）" only="pytorch"}
[多进程工作流]{.kicker}

`torchrun --standalone --nproc-per-node=k` 拉起 $k$ 个进程；每个进程经 `LOCAL_RANK` 绑定到分给它的 GPU，并把模型包进 `DDP`：

```{.python #multi-gpu-practice-exercises-1}
rank, k, device = d2l.init_distributed()   # join the NCCL process group
model = d2l.resnet18(10).to(device)
model = DDP(model, device_ids=[device])    # broadcasts weights from rank 0
for s in range(len(y) // (k * b)):         # rank r takes slice (s*k + r)*b
    i = perm[(s * k + rank) * b:][:b]      # disjoint shard of global batch k*b
    F.cross_entropy(model(X[i]), y[i]).backward()  # hooks launch bucket allreduces
    opt.step(); opt.zero_grad(set_to_none=True)
```

::: {.d2l-note .rule}
DDP 在构造时从秩 $0$ 广播初始参数和缓冲区，并在每个参数上注册自动微分钩子，以便在 `backward()` 期间发起装进桶的 NCCL 全归约。
:::
:::

::: {.slide title="用 NamedSharding 做声明式的网格放置（Declarative Mesh Placement with NamedSharding）" only="jax"}
[网格分片工作流]{.kicker}

在 JAX 里，我们把 `train_step` 写成仿佛只有一块 GPU，把模型复制（`P()`），再把小批量下标（`P('data')`）分到一张 `Auto` 网格上：

```{.python #multi-gpu-practice-exercises-2}
replicated = NamedSharding(mesh, P())      # parameters & dataset: replicated
split = NamedSharding(mesh, P('data'))     # minibatch indices: sharded across GPUs

@nnx.jit
def train_step(model, opt, X, y, idx):     # written for a single logical device
    def loss_fn(model):
        return optax.softmax_cross_entropy_with_integer_labels(
            model(X[idx]), y[idx]).mean()
    loss, grads = nnx.value_and_grad(loss_fn)(model)
    opt.update(model, grads)               # XLA inserts gradient allreduces
```

::: {.d2l-note .rule}
因为 `model` 是复制的（`P()`），而 `idx` 是分片的（`P('data')`），对 `'data'` 上的平均损失求导，就自动需要一次跨 `'data'` 的全归约，才能让更新后的参数保持复制。
:::
:::

::: {.slide title="把装进桶的全归约与反向传播重叠（Overlapping Bucketed Allreduces with Backpropagation）"}
[通信重叠]{.kicker}

![](../img/mdl-perf-ddp-overlap.svg){width=84%}

- **逆序产生梯度：** 反向传播从最后的输出层算回最前的输入层。
- **把通信与计算流水化：** 按参数的相反顺序把梯度打成 $25\text{--}30\text{ MiB}$ 的**桶**，让每个桶的全归约在单独的通信流上跑，而更早的层仍在反向传播。
:::

::: {.slide title="桶大小的权衡与理想桶模型（The Bucket Size Trade-Off and the Ideal Bucket Model）"}
[桶模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$t_{\textrm{exposed (ideal)}} \;=\; \frac{2(k-1)}{k}\, S_{\textrm{last\_bucket}}\, \beta_{\textrm{link}}$$

- **极小的桶（$c \gg 1$）对 1 个巨大的桶（$c = 1$）：** 极小的桶把延迟 $c\alpha$ 支付几十次；一个巨大的桶要等整个反向传播结束。
- **25–30 MiB 的甜点：** 在理想重叠下（链路快、没有 SM 争用），除最后的桶 $S_{\textrm{last}}$ 之外，每个桶都藏在反向传播后面。
:::

::: {.col .fig}
@fig:ch13-perf-bucket-tradeoff
:::
:::
:::

::: {.slide title="PyTorch DDP 中的逆序装桶（1 与 25 MiB）（Reverse-Order Bucketing in PyTorch DDP (1 & 25 MiB)）" only="pytorch"}
[DDP 的桶]{.kicker}

PyTorch 的 DDP 在 $1\text{ MiB}$ 处关闭第一个桶（于是通信几乎立刻开始），其后的桶在 `bucket_cap_mb = 25` 处关闭（$25\text{ MiB} = 26.2\text{ MB}$）：

- **ResNet-18 的桶布局（合计 $S = 44.7\text{ MB}$）：** 沿 `reversed(list(net.parameters()))` 走，形成三个桶，为 **$9.5\text{ MB}$、$26.5\text{ MB}$ 和 $8.7\text{ MB}$**（单独一个 $9.4\text{ MB}$ 的后期 `Conv2d` 权重张量自己就超过了第一个上限 $1\text{ MiB}$）。
- **理想重叠的预测：** 若前两个桶（$9.5$ 与 $26.5\text{ MB}$）在反向传播后面做完，就只剩下最后的桶 **$S_{\textrm{last}} = 8.7\text{ MB}$**（装着最早的层，它们最后才被算出）暴露在外，把暴露的通信砍到 **$5\times$**。
:::

::: {.slide title="XLA 中的异步全归约合并（30 MiB）（Asynchronous Allreduce Combining in XLA (30 MiB)）" only="jax"}
[XLA 的集合通信合并]{.kicker}

在 JAX 里，XLA 的 `all-reduce-combiner` 遍把梯度全归约合并到 $30\text{ MiB}$ 的阈值（`--xla_gpu_all_reduce_combine_threshold_bytes`）：

- **ResNet-18 的缓冲区布局（合计 $S = 44.7\text{ MB}$）：** XLA 把参数梯度打成两对异步的 `all-reduce-start` / `all-reduce-done`，大小为 **$25.8\text{ MB}$** 和 **$18.9\text{ MB}$**，并在 `start` 与 `done` 之间调度反向卷积。
- **理想重叠的预测：** 若第一个 $25.8\text{ MB}$ 的缓冲区在更早的层反向传播时做完，反向计算结束后就只剩下最后的缓冲区 **$S_{\textrm{last}} = 18.9\text{ MB}$** 暴露在外。
:::

::: {.slide title="单步核对：PyTorch DDP 中按分片的批量归一化（One-Step Check: Per-Shard BatchNorm in PyTorch DDP）" only="pytorch"}
[批量归一化的语义]{.kicker}

与 LeNet 不同，ResNet-18 含有 `BatchNorm2d` 层。把一次 2 块 GPU 的 DDP 步（$256$ 张图像）同（a）一块 GPU 上的全部 $256$ 张图像，以及（b）一块 GPU 累加两个 $128$ 张图像的半批相比较，就能看出 `BatchNorm2d` 算的是什么：

@!multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-5

- **默认使用各分片自己的统计量：** PyTorch 的 DDP 用**它自己的局部均值和方差**归一化每块 GPU 上 $128$ 张图像的分片，与两个累加半批相符到 $10^{-7}$，而与全局 256 张图像的批量归一化相差更新量的 $\sim 6\%$。
:::

::: {.slide title="单步核对：JAX 的 Auto 网格下的全局批量归一化（One-Step Check: Global BatchNorm Under JAX Auto Mesh）" only="jax"}
[批量归一化的语义]{.kicker}

把一次 2 块 GPU 的 `nnx.jit` 步（$256$ 张图像）同（a）一块 GPU 上的全部 $256$ 张图像，以及（b）一块 GPU 累加两个 $128$ 张图像的半批相比较，就能看出批量归一化用的是哪一种统计量：

@!multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-5

- **`Auto` 分片下的全局批量统计量：** 因为批量那一维沿 `'data'` 分片（`AxisType.Auto` 模式），XLA 把批量归一化的均值与方差归约划分到**全部 GPU**上，与单 GPU、256 张图像的更新吻合得很紧（$\sim 10^{-5}$，而对照两个独立半批则是 $1.7 \times 10^{-2}$）。
:::

::: {.slide title="局部批量归一化与 SyncBatchNorm 的权衡（Local BatchNorm vs. SyncBatchNorm Trade-Offs）" only="pytorch"}
[同步统计量]{.kicker}

按分片的批量归一化何时要紧，同步它又要付出什么？

- **局部批量归一化何时合适：** 当每块 GPU 的分片大小 $b = B/k$ 很大（$b \ge 32\text{--}64$ 张图像/GPU）时，按分片的均值和方差是低方差的估计，并且避免了前向传播中的任何通信屏障。
- **何时需要 `nn.SyncBatchNorm`：** 在目标检测（object detection）或分割（segmentation）里，每块 GPU 的批量很小（$b = 1\text{--}4$ 张高分辨率图像/GPU），局部统计量噪声太大；`nn.SyncBatchNorm.convert_sync_batchnorm(model)` 在前向传播和反向传播期间，于**每一个批量归一化层**插入一次全归约（多出几十个受延迟限制的 $\alpha$ 同步点）。
:::

::: {.slide title="检查编译后 HLO 里发出的集合通信（Inspecting Emitted Collectives in the Compiled HLO）" only="jax"}
[编译器的集合通信]{.kicker}

解析编译后的 HLO 文本（`compiled.as_text()`），并用 `allreduce_megabytes`，可以同时确认那两个合并后的梯度缓冲区，以及全局的批量归一化归约：

@!multi-gpu-practice-jax-annotate-the-layout-the-compiler-writes-the-collectives-3

- **两个大缓冲区加 74 次小调用：** 两次大全归约（$25.8\text{ MB}$ 与 $18.9\text{ MB}$）携带 $44.7\text{ MB}$ 的参数梯度；$74$ 次小全归约（合计 $0.10\text{ MB}$）在前向传播和反向传播中，同步全部 20 个批量归一化层的逐通道均值、方差和激活梯度。
:::

::: {.slide title="分布式训练中无声的数据分片错误（Silent Data-Sharding Bugs in Distributed Training）"}
[实践中的陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **错误 1（各秩上相同的分片）：** 在切片偏移里漏掉 `rank`（或用 `P()` 给下标分片）会让全部 $k$ 块 GPU 在完全相同的 $b$ 个样本上计算，浪费 $k-1$ 块 GPU。
- **错误 2（各秩未设种子的洗牌）：** 各自独立的随机置换是*有放回*地跨秩抽样，而不是把一轮划分开。
- **第一步的防御：** 断言各秩的小批量校验和不同，同时共享这一轮的种子。
:::

::: {.col .fig .big}
@fig:ch13-perf-data-shard-bugs
:::
:::
:::

::: {.slide title="给暴露的通信划界：不重叠对装桶（Bounding Exposed Communication: No Overlap vs. Bucket）"}
[纸面预测]{.kicker}

我们先测量 $\beta_{\textrm{link}}$，用一次裸的 $256\text{ MB}$ NCCL 全归约（总线带宽 $\sim 2.4\text{ GB/s}$，即 $\beta_{\textrm{link}} \approx 0.42\text{ ns/B}$），再算出弱缩放下暴露通信 $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$ 的两条理论上界：

@!multi-gpu-practice-ddp-really-run-5

- **两条清楚的预测：** 没有重叠时，暴露的通信应当是 **$\sim 18\text{ ms}$**（$k=2$）和 **$\sim 28\text{ ms}$**（$k=4$）；在理想的桶重叠下，只有最后的桶或缓冲区暴露在外（**$4\text{--}8\text{ ms}$** 在 $k=2$，**$5\text{--}12\text{ ms}$** 在 $k=4$）。
:::

::: {.slide title="四块 GPU 上的弱缩放：3.1–3.3× 的吞吐量（Weak Scaling on Four GPUs: 3.1–3.3× Throughput）"}
[测得的弱缩放]{.kicker}

把每块 GPU 的批量固定在 $b = 256$ 张图像/GPU，在 $k \in \{1, 2, 4\}$ 块 GPU 上测量弱缩放的吞吐量，以及暴露的通信 $t_{\textrm{step}}(k) - t_{\textrm{step}}(1)$：

@!multi-gpu-practice-ddp-really-run-3

::: {.d2l-note .warn}
四块 GPU 达到**一块 GPU 吞吐量的 $3.1\text{--}3.3\times$**（缩放效率 $77\text{--}83\%$），测得的暴露通信 **$\sim 18\text{ ms}$**（$k=2$）和 **$\sim 28\text{ ms}$**（$k=4$）符合不重叠的公式，而不是理想的桶模型。
:::
:::

::: {.slide title="四块 GPU 上的强缩放：计算所占的份额在缩小（Strong Scaling on Four GPUs: Shrinking Compute Share）"}
[测得的强缩放]{.kicker}

强缩放把全局批量固定为 $B = 512$（每块 GPU $b = 512/k$），$k \in \{1, 2, 4\}$：

@!multi-gpu-practice-ddp-really-run-4

- **为什么强缩放在 $k = 4$ 时掉得更快：** 在 $k = 4$ 时，每块 GPU 只处理 $128$ 张图像（相对 $b = 256$，局部反向计算时间减半），而 $45\text{ MB}$ 梯度全归约的体积 $\frac{2(k-1)}{k}S = 1.5\,S$ 仍是满的。
:::

::: {.slide title="为什么重叠藏住的这么少？对 GPU 0 做性能分析（Why Did Overlap Hide So Little? Profiling GPU 0）"}
[检验桶的假定]{.kicker}

要弄清为什么暴露的通信符合不重叠的公式，尽管桶是在 `backward()` 期间启动的，我们对 GPU 0 做三次运行的性能分析：（1）1 块 GPU，（2）2 块 GPU 且不通信（`no_sync` / `shard_map`），（3）2 块 GPU 且完整通信：

@!multi-gpu-practice-predicted-and-measured-communication-1

::: {.d2l-note .rule}
**桶模型的第三条假定失败了：** NCCL 的通信计算核在时间上与反向传播重叠，但它们抢走 GPU 资源，使反向计算核变慢 **$8\text{--}13\text{ ms}$**，把重叠省下的大部分时间又收回了。
:::
:::

::: {.slide title="经主机中转的 NCCL 拷贝计算核造成的 SM 争用（SM Contention From Host-Staged NCCL Copy Kernels）" only="pytorch"}
[传输瓶颈]{.kicker}

为什么在我们的工作站上，跑一次 NCCL 全归约会拖慢同时进行的卷积计算核？

- **没有对等访问（P2P）时 NCCL 如何搬数据：** 因为我们的消费级 RTX 4090 没有 NVLink，也没有 PCIe 对等访问，NCCL 用**专用的 GPU SM 计算核**把每一块经共享的主机内存（`SHM`）中转，这些计算核经 PCIe 读写，并在 SM 上把各块加起来。
- **资源争用：** 那些 NCCL 的 SM 计算核与反向的卷积和通用矩阵乘（general matrix multiply, GEMM）计算核直接争夺**流式多处理器**和 **DRAM 内存带宽**。

@!multi-gpu-practice-ddp-really-run-6

::: {.d2l-note .warn}
把经主机中转的拷贝卸载到 DMA 复制引擎（`NCCL_SHM_USE_CUDA_MEMCPY=1`）可以把裸全归约的带宽提高 $4\text{--}5\times$，但在与反向计算重叠时会使 PyTorch 的 DDP 死锁；传输标志永远要在真正的训练循环上验证。
:::
:::

::: {.slide title="经主机中转的 NCCL 拷贝计算核造成的 SM 争用（SM Contention From Host-Staged NCCL Copy Kernels）" only="jax"}
[传输瓶颈]{.kicker}

为什么在我们的工作站上，跑一次 NCCL 全归约会拖慢同时进行的卷积计算核？

- **没有对等访问（P2P）时 NCCL 如何搬数据：** 因为我们的消费级 RTX 4090 没有 NVLink，也没有 PCIe 对等访问，NCCL 用**专用的 GPU SM 计算核**把每一块经共享的主机内存（`SHM`）中转，这些计算核经 PCIe 读写，并在 SM 上把各块加起来。
- **资源争用：** 那些 NCCL 的 SM 计算核与反向的卷积和 GEMM 计算核直接争夺**流式多处理器**和 **DRAM 内存带宽**。

@!multi-gpu-practice-ddp-really-run-6

::: {.d2l-note .warn}
把经主机中转的拷贝卸载到 DMA 复制引擎（`NCCL_SHM_USE_CUDA_MEMCPY=1`）可以把裸全归约的带宽提高 $4\text{--}5\times$，而一次裸的微基准对重叠着的训练循环什么也说明不了；传输标志永远要在真正的训练循环上验证。
:::
:::

::: {.slide title="PCIe 主机中转对 NVLink 互连（PCIe Host Staging vs. NVLink Fabrics）"}
[互连的影响]{.kicker}

::: {.cols .vc}
::: {.col}
- **经主机内存的消费级 PCIe 4.0（总线 $\sim 2.4\text{ GB/s}$）：** 一次 $45\text{ MB}$ 的全归约在 $k=4$ 时耗时 $\sim 28\text{ ms}$，并与计算核争夺 SM，弱缩放效率为 $77\text{--}83\%$（$3.1\text{--}3.3\times$）。
- **数据中心的 NVLink 4/5（$450\text{--}900\text{ GB/s}$）：** 同样一次 $45\text{ MB}$ 的全归约经专用的互连引擎在 $< 0.2\text{ ms}$ 内做完，缩放效率达到 $>99\%$（$\approx 4.0\times$）。
- **下一道墙：** 即便在 NVLink 上，DDP 仍在每块 GPU 上复制全部 $16N$ 字节的状态（§{sec_sharding}）。
:::

::: {.col .fig .big}
@fig:ch13-perf-pcie-vs-nvlink-ddp
:::
:::
:::

::: {.slide title="概念检查：装桶、批量归一化与缩放（Concept Check: Bucketing, BatchNorm, and Scaling）" only="pytorch"}
[自测]{.kicker}

用三道诊断题检验你对生产环境中数据并行的掌握：

1. DDP 按什么参数顺序把梯度打进桶，为什么按前向的层顺序（$1, 2, \ldots, L$）装桶会让通信重叠失效？
2. 在我们的四块 RTX 4090 上，$b = 256$ 张图像/GPU 的弱缩放给出效率 $E(4) = t_1 / t_{\textrm{step}}(4) \approx 80\%$（计算 $t_1 \approx 100\text{ ms}$ + 暴露的全归约 $28\text{ ms}$）。若在跑全归约之前，对 $a = 5$ 个微批量、每块 GPU $256$ 张图像做梯度累积（前 $4$ 个微批量上用 `model.no_sync()`），弱缩放效率 $E(4)$ 变成多少？
3. 在含 `BatchNorm` 的网络上做单步核对，比较 2 块 GPU 的训练与 1 块 GPU 的训练时，默认的 `DDP` 与哪一种单 GPU 参照相符？

::: {.d2l-note .fragment .fade-up}
**解答：**

1. **逆序的参数顺序（$L, L-1, \ldots, 1$）：** 因为 `backward()` 从层 $L$ 往回产生梯度，直到层 $1$。装着层 $1$ 的正序桶要到 `backward()` 的最末尾才能启动。
2. **$\mathbf{E(4) \approx 95\%}$：** 局部计算增长 $5\times$，达到 $5 \times 100 = 500\text{ ms}$，而那一次全归约仍是 $28\text{ ms}$，于是 $E(4) = \frac{500}{500 + 28} \approx 94.7\%$（代价是全局批量增大 $5\times$，为 $B = 5 \times 4 \times 256 = 5{,}120$）。
3. **`DDP`** 默认使用按分片的统计量（与**1 块 GPU 累加两个 $B/2$ 半批**相符）。
:::
:::

::: {.slide title="概念检查：装桶、批量归一化与缩放（Concept Check: Bucketing, BatchNorm, and Scaling）" only="jax"}
[自测]{.kicker}

用三道诊断题检验你对生产环境中数据并行的掌握：

1. 梯度应当按什么参数顺序打进桶，为什么按前向的层顺序（$1, 2, \ldots, L$）装桶会让通信重叠失效？
2. 在我们的四块 RTX 4090 上，$b = 256$ 张图像/GPU 的弱缩放给出效率 $E(4) = t_1 / t_{\textrm{step}}(4) \approx 80\%$（计算 $t_1 \approx 100\text{ ms}$ + 暴露的全归约 $28\text{ ms}$）。若在跑全归约之前，对 $a = 5$ 个微批量、每块 GPU $256$ 张图像做梯度累积，弱缩放效率 $E(4)$ 变成多少？
3. 在含 `BatchNorm` 的网络上做单步核对，比较 2 块 GPU 的训练与 1 块 GPU 的训练时，`Auto` 分片与哪一种单 GPU 参照相符？

::: {.d2l-note .fragment .fade-up}
**解答：**

1. **逆序的参数顺序（$L, L-1, \ldots, 1$）：** 因为 `backward()` 从层 $L$ 往回产生梯度，直到层 $1$。装着层 $1$ 的正序桶要到 `backward()` 的最末尾才能启动。
2. **$\mathbf{E(4) \approx 95\%}$：** 局部计算增长 $5\times$，达到 $5 \times 100 = 500\text{ ms}$，而那一次全归约仍是 $28\text{ ms}$，于是 $E(4) = \frac{500}{500 + 28} \approx 94.7\%$（代价是全局批量增大 $5\times$，为 $B = 5 \times 4 \times 256 = 5{,}120$）。
3. **`Auto` 分片**会为批量归一化的统计量插入跨 GPU 的归约（与**1 块 GPU 跑在完整批量 $B$ 上**相符）。
:::
:::

::: {.slide title="小结：生产环境中的数据并行与重叠（Summary: Production Data Parallelism and Overlap）" only="pytorch"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **SPMD 执行：** `torchrun` + `DDP`（$k$ 个进程）去掉单线程的 $k \cdot h_{\textrm{step}}$ 瓶颈。
- **逆序装桶：** 把梯度打进 $25\text{--}30\text{ MiB}$ 的逆序桶，使 NCCL 全归约与反向传播流水化。
- **核对与争用：** 始终做一次单步核对（抓住批量归一化与分片的错误），并在经主机中转的 PCIe 链路上分析 SM 争用。
:::

::: {.col .fig .big}
@fig:ch13-perf-ddp-summary@pytorch
:::
:::
:::

::: {.slide title="小结：生产环境中的数据并行与重叠（Summary: Production Data Parallelism and Overlap）" only="jax"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **SPMD 执行：** `jax.jit` + `NamedSharding`（1 个编译好的程序）去掉单线程的 $k \cdot h_{\textrm{step}}$ 瓶颈。
- **逆序装桶：** 把梯度打进 $25\text{--}30\text{ MiB}$ 的逆序桶，使 NCCL 全归约与反向传播流水化。
- **核对与争用：** 始终做一次单步核对（抓住批量归一化与分片的错误），并在经主机中转的 PCIe 链路上分析 SM 争用。
:::

::: {.col .fig .big}
@fig:ch13-perf-ddp-summary@jax
:::
:::
:::
