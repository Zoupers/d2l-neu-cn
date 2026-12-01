```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 图形处理器、设备与内存（GPUs, Devices, and Memory）
:label:`sec_use_gpu`

从 :numref:`sec_oo-design` 起，我们的 `Trainer` 就接受参数 `num_gpus`，然后礼貌地把它搁在一边。对前面各章那些很小的模型（model）来说，这几乎无所谓，因为在 CPU 上训练（training）几秒就结束。可是一旦模型变大，设备（device）放置就决定了是几秒还是几小时：一块现代的桌面图形处理器（graphics processing unit, GPU）把两个 $4096 \times 4096$ 的矩阵相乘用不了 2 毫秒，而 CPU 需要十分之一秒或更久（我们在 :numref:`subsec_async_dispatch` 里做基准测试（benchmark））。这份原始速度带着一条严格的硬件约束：图形处理器有自己专用的内存（memory）（桌面卡上比如说 24 GB），它要运算的每一个张量（tensor）都必须住在那里。

目标模型到底放不放得下？贯穿本章的 80 亿参数（parameter）模型，bf16 的权重（weight）需要 16 GB，做推理（inference）时轻松放下。可是用 Adam 在 fp32 里训练它，在存下哪怕一份激活（activation）之前，就需要 128 GB 的静态状态（:numref:`sec_parameters`），远远超过任何一块 24 GB 或 80 GB 的卡。一个模型能不能放进某台设备，以及图形处理器是在忙着计算、还是停下来等数据，都取决于每个张量住在哪里、占多少字节。

本节回答三个核心问题：张量和模型如何放到 CPU 与图形处理器上，又如何在二者之间复制；图形处理器的异步（asynchronous）执行如何工作（以及如何准确地给图形处理器的计算核（kernel）做基准测试）；训练期间究竟是什么填满了图形处理器的内存，包括*激活检查点*（activation checkpointing）如何用额外的计算换来大幅的内存节省。然后我们把这一切接进本书其余部分所用的、感知设备的 `Trainer`。:numref:`sec_parameters` 与 :numref:`sec_numerics` 算的是每个参数、每个数占多少字节，这里我们把这些字节放到真实硬件上（多图形处理器的训练留到 :numref:`chap_performance`）。每一个代码单元在没有图形处理器时都会优雅地退回 CPU，因此即使计时需要图形处理器，正确性仍然可以确认。

```{.python .input #gpus-devices-memory-setup}
%%tab tensorflow
# Silence TensorFlow's C++ info and warning messages. TensorFlow reads this
# variable when it is first imported, so this cell runs before the imports.
import os
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
```

```{.python .input #gpus-devices-memory-gpus-devices-and-memory}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #gpus-devices-memory-gpus-devices-and-memory}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #gpus-devices-memory-gpus-devices-and-memory}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #gpus-devices-memory-gpus-devices-and-memory}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #gpus-devices-memory-gpus-devices-and-memory-1}
%%tab mxnet, tensorflow, jax
import time
```

```{.python .input #gpus-devices-memory-gpus-devices-and-memory-1}
%%tab pytorch
import time
from torch.utils.checkpoint import checkpoint
```

```{.python .input #gpus-devices-memory-gpus-devices-and-memory-2}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # allow tf32 in fp32 matmuls
```

## 设备与放置（Devices and Placement）

### 设备对象（Device Objects）

每一个张量都住在一台特定的*设备*上：要么是配有主机内存（host memory）的 CPU，要么是配有板载内存的某一块图形处理器。在终端里运行 `nvidia-smi`，会列出机器上每一块 NVIDIA 图形处理器、它的总内存和已占用内存，以及正在运行的进程。各框架给设备起的名字略有不同，但四个框架都遵守同一条原则：一个运算在单台设备上执行，因此它的全部操作数都必须住在那台设备上。

:begin_tab:`mxnet`
`npx.cpu()` 与 `npx.gpu(i)` 表示 CPU 和第 $i$ 块图形处理器（MXNet 2.0 之前叫做 `ctx`）。
:end_tab:

:begin_tab:`pytorch`
`torch.device('cpu')` 与 `torch.device(f'cuda:{i}')` 表示 CPU 和第 $i$ 块图形处理器。
:end_tab:

:begin_tab:`tensorflow`
`tf.device('/CPU:0')` 与 `tf.device(f'/GPU:{i}')` 创建设备放置的作用域（scope）。
:end_tab:

:begin_tab:`jax`
`jax.devices('cpu')[0]` 与 `jax.devices('gpu')[i]` 返回硬件设备的句柄。
:end_tab:
我们把设备查找包进三个小助手，本书其余部分会导入它们：一个给 CPU，一个给第 $i$ 块图形处理器，一个用来数有多少块图形处理器可用。

```{.python .input #gpus-devices-memory-devices-1}
%%tab mxnet
def cpu():  #@save
    """Get the CPU device."""
    return npx.cpu()

def gpu(i=0):  #@save
    """Get a GPU device."""
    return npx.gpu(i)

def num_gpus():  #@save
    """Get the number of available GPUs."""
    return npx.num_gpus()
```

```{.python .input #gpus-devices-memory-devices-1}
%%tab pytorch
def cpu():  #@save
    """Get the CPU device."""
    return torch.device('cpu')

def gpu(i=0):  #@save
    """Get a GPU device."""
    return torch.device(f'cuda:{i}')

def num_gpus():  #@save
    """Get the number of available GPUs."""
    return torch.cuda.device_count()
```

```{.python .input #gpus-devices-memory-devices-1}
%%tab tensorflow
def cpu():  #@save
    """Get the CPU device."""
    return tf.device('/CPU:0')

def gpu(i=0):  #@save
    """Get a GPU device."""
    return tf.device(f'/GPU:{i}')

def num_gpus():  #@save
    """Get the number of available GPUs."""
    return len(tf.config.experimental.list_physical_devices('GPU'))
```

```{.python .input #gpus-devices-memory-devices-1}
%%tab jax
def cpu():  #@save
    """Get the CPU device."""
    return jax.devices('cpu')[0]

def gpu(i=0):  #@save
    """Get a GPU device."""
    return jax.devices('gpu')[i]

def num_gpus():  #@save
    """Get the number of available GPUs."""
    try:
        return jax.device_count('gpu')
    except:
        return 0  # No GPU backend found
```

:begin_tab:`mxnet, pytorch`
构建设备对象永远成功；硬件在不在，要等到把张量放到它上面时才检查。
:end_tab:

:begin_tab:`tensorflow`
默认情况下，TensorFlow 使用*软放置*（soft placement）：如果请求的图形处理器作用域不存在，就悄悄退回 CPU。
:end_tab:

:begin_tab:`jax`
`jax.devices('gpu')` 会立刻查询活着的硬件，没有图形处理器时就抛出错误。
:end_tab:
在 `num_gpus` 之上，我们定义两个回退助手：有图形处理器就选它，否则退回 CPU，这样同一份笔记本（notebook）代码在便携电脑和图形处理器服务器上都能不改一字地运行。

```{.python .input #gpus-devices-memory-devices-3}
def try_gpu(i=0):  #@save
    """Return gpu(i) if exists, otherwise return cpu()."""
    if num_gpus() >= i + 1:
        return gpu(i)
    return cpu()

def try_all_gpus():  #@save
    """Return all available GPUs, or [cpu(),] if no GPU exists."""
    devices = [gpu(i) for i in range(num_gpus())]
    return devices if devices else [cpu()]

try_gpu(), try_gpu(10), try_all_gpus()
```

其他加速器，例如 Apple 芯片上的图形处理器（`mps`）和 Google 的 TPU，使用它们自己的设备标识，不过下面的放置原则对它们同样适用。本书专注于 CPU 和 CUDA 图形处理器。

### 设备上的数组（Arrays on Devices）

每个张量都通过属性 `device` 暴露自己的位置：

:begin_tab:`mxnet`
除非传入 `device=`，MXNet 张量默认在 CPU 上。
:end_tab:

:begin_tab:`pytorch`
除非传入 `device=`，PyTorch 张量默认在 CPU 上。
:end_tab:

:begin_tab:`tensorflow`
有图形处理器时，TensorFlow 张量默认在第一块上（也可以用 `with tf.device(...):` 显式放置）。
:end_tab:

:begin_tab:`jax`
有图形处理器时，JAX 数组默认在第一块上（也可以用 `jax.device_put` 显式放置）。
:end_tab:

直接在目标设备上分配，可以省掉一次从 CPU 到图形处理器的额外复制。下面我们把 `X` 放在第一块图形处理器上，把 `Y` 放在第二块上（不足两块时退回 CPU），并试着把它们相加：

```{.python .input #gpus-devices-memory-copying-between-devices-4}
%%tab mxnet
X = mnp.ones((2, 3), device=try_gpu())
Y = mnp.random.uniform(size=(2, 3), device=try_gpu(1))
try:
    print(X + Y)
except Exception as e:
    print(str(e).splitlines()[0])
```

```{.python .input #gpus-devices-memory-copying-between-devices-4}
%%tab pytorch
X = torch.ones(2, 3, device=try_gpu())
Y = torch.rand(2, 3, device=try_gpu(1))
try:
    print(X + Y)
except RuntimeError as e:
    print(str(e).split(', but')[0])
```

```{.python .input #gpus-devices-memory-copying-between-devices-4}
%%tab tensorflow
with try_gpu():
    X = tf.ones((2, 3))
with try_gpu(1):
    Y = tf.random.uniform((2, 3))
print((X + Y).device)
```

```{.python .input #gpus-devices-memory-copying-between-devices-4}
%%tab jax
X = jax.device_put(jnp.ones((2, 3)), try_gpu())
Y = jax.device_put(jax.random.uniform(d2l.get_key(), (2, 3)), try_gpu(1))
try:
    print(X + Y)
except ValueError as e:
    print(str(e).split('. ')[0])  # The first sentence names the problem
```

:begin_tab:`mxnet, pytorch, jax`
把位于不同设备上的张量相加会立刻报错，从而防止无意中的跨设备传输。
:end_tab:

:begin_tab:`tensorflow`
在显式的设备作用域之外，TensorFlow 会把不匹配的操作数悄悄复制到默认设备上（除非启用了 `tf.config.experimental.set_device_policy('explicit')`）。
:end_tab:
### 在设备之间复制（Copying Between Devices）

把张量在设备之间搬动，比在它们上面计算慢得多（:numref:`subsec_async_dispatch` 测量了这个差距），因此悄悄复制不匹配的操作数，会把严重的性能缺陷藏起来。我们改为把 `X` 显式复制到 `Y` 所在的设备上（:numref:`fig_copyto`），然后再相加。

![X 住在图形处理器 0 上，Y 住在图形处理器 1 上。X 在图形处理器 1 上的副本 Z（虚线）让 Y + Z 完全在图形处理器 1 上运行。](../img/bg-copyto.svg)
:label:`fig_copyto`

```{.python .input #gpus-devices-memory-copying-between-devices-1}
%%tab mxnet
Z = X.copyto(try_gpu(1))
(Y + Z).device
```

```{.python .input #gpus-devices-memory-copying-between-devices-1}
%%tab pytorch
Z = X.to(try_gpu(1))
(Y + Z).device
```

```{.python .input #gpus-devices-memory-copying-between-devices-1}
%%tab tensorflow
with try_gpu(1):
    Z = tf.identity(X)  # The explicit copy: tf.identity in the target's scope
    print((Y + Z).device)  # The scope, not the operands, decides the device
```

```{.python .input #gpus-devices-memory-copying-between-devices-1}
%%tab jax
Z = jax.device_put(X, try_gpu(1))
(Y + Z).device
```

现在求和能够运行，并且和两个操作数一起落在第二块图形处理器上。实践规则很简单：在计算的边界上把数据传输一次（把张量移到它已经占用的设备上，本质上是空操作），并让内层循环里的每一个运算都留在那一台设备上。

:begin_tab:`mxnet`
做这种移动的方法是 `to_device`，张量已经在那里时它返回数组本身；`copyto` 则总会复制。
:end_tab:

### 设备上的模型（Models on a Device）

因为前向传播（forward pass）把输入和模型参数合在一起，整个模型必须和它的小批量（minibatch）住在同一台设备上。多亏 :numref:`sec_model_construction` 里的模块（module）树，每个框架都能用一次调用搬动或初始化全部参数。

```{.python .input #gpus-devices-memory-models-on-a-device-1}
%%tab mxnet
net = nn.Sequential()
net.add(nn.Dense(1, in_units=3))
net.initialize(device=try_gpu())
net(X)
```

```{.python .input #gpus-devices-memory-models-on-a-device-1}
%%tab pytorch
net = nn.Sequential(nn.Linear(3, 1))
net = net.to(device=try_gpu())
net(X)
```

```{.python .input #gpus-devices-memory-models-on-a-device-1}
%%tab tensorflow
net = tf.keras.Sequential([tf.keras.layers.Dense(1)])
with try_gpu():
    Y_hat = net(X)  # The first call creates the variables inside the scope
Y_hat
```

```{.python .input #gpus-devices-memory-models-on-a-device-1}
%%tab jax
net = nnx.Sequential(nnx.Linear(3, 1, rngs=nnx.Rngs(d2l.get_key())))
nnx.update(net, jax.device_put(nnx.state(net), try_gpu()))
net(X)
```

输入和参数放在同一台设备上之后，前向传播就在那里运行，返回的输出也在那台设备上。

记住两条放置规则：在构造优化器（optimizer）*之前*就把模型移到或初始化到目标设备上（这样优化器的矩（moment）会分配在同一台设备上），并且在 `forward` 内部新建的任何张量都分配在 `X.device` 上，而不是默认落到 CPU。

## 异步执行（Asynchronous Execution）

### 执行队列（The Execution Queue）
:label:`subsec_async_dispatch`

图形处理器并不是在 Python 调用运算时同步地执行它。Python 把每一次计算核的启动放进该设备的命令队列（command queue），然后立刻返回，让 CPU 去准备后面的工作，同时图形处理器按顺序啃自己的队列。这种流水线（pipeline）藏起了 Python 的开销，但计时上有一个关键的陷阱：测量一个 Python 循环花了多久，量到的是*入队*，不是*执行*。下面我们把 32 个 $4096 \times 4096$ 矩阵的乘积入队，并看两次墙上时钟（wall clock）：一次就在 Python 把它们全部排进队列之后，另一次要等设备把它们算完。

```{.python .input #gpus-devices-memory-don-t-break-the-pipeline-1}
%%tab mxnet
A = mnp.random.normal(size=(4096, 4096), device=try_gpu())
mnp.dot(A, A)
npx.waitall()  # Warm up and wait
t = time.perf_counter()
for _ in range(32):
    B = mnp.dot(A, A)
print(f'time to queue 32 matrix products: {time.perf_counter() - t:.4f} sec')
npx.waitall()
print(f'time until they all finished:     {time.perf_counter() - t:.4f} sec')
```

```{.python .input #gpus-devices-memory-don-t-break-the-pipeline-1}
%%tab pytorch
if torch.cuda.is_available():
    A = torch.randn(4096, 4096, device=gpu())
    A @ A
    torch.cuda.synchronize()  # Warm up and wait
    t = time.perf_counter()
    for _ in range(32):
        B = A @ A
    print(f'time to queue 32 matrix products: {time.perf_counter() - t:.4f} sec')
    torch.cuda.synchronize()
    print(f'time until they all finished:     {time.perf_counter() - t:.4f} sec')
else:
    print('No CUDA device: operations on the CPU run synchronously.')
```

```{.python .input #gpus-devices-memory-don-t-break-the-pipeline-1}
%%tab tensorflow
if num_gpus() > 0:
    with gpu():
        A = tf.random.normal((4096, 4096))
        A @ A
    tf.test.experimental.sync_devices()  # Warm up and wait
    t = time.perf_counter()
    with gpu():
        for _ in range(32):
            B = A @ A
    print(f'time to queue 32 matrix products: {time.perf_counter() - t:.4f} sec')
    tf.test.experimental.sync_devices()
    print(f'time until they all finished:     {time.perf_counter() - t:.4f} sec')
else:
    print('No GPU: eager operations on the CPU run synchronously.')
```

```{.python .input #gpus-devices-memory-don-t-break-the-pipeline-1}
%%tab jax
A = jax.random.normal(d2l.get_key(), (4096, 4096))
(A @ A).block_until_ready()  # Warm up and wait
t = time.perf_counter()
for _ in range(32):
    B = A @ A
print(f'time to queue 32 matrix products: {time.perf_counter() - t:.4f} sec')
B.block_until_ready()  # The device runs the products in order
print(f'time until they all finished:     {time.perf_counter() - t:.4f} sec')
```

:begin_tab:`mxnet`
MXNet 在 CPU 和图形处理器上都异步分派；`npx.waitall()` 会阻塞到计算完成。
:end_tab:

:begin_tab:`jax`
JAX 在 CPU 和图形处理器上都异步分派；`B.block_until_ready()` 会阻塞到计算完成。
:end_tab:

:begin_tab:`pytorch`
图形处理器的计算核异步运行，而 CPU 运算同步运行；`torch.cuda.synchronize()` 等待所有已入队的图形处理器工作结束。
:end_tab:

:begin_tab:`tensorflow`
图形处理器的计算核异步运行，而 CPU 运算同步运行；`tf.test.experimental.sync_devices()` 等待所有已入队的图形处理器工作结束。
:end_tab:
Python 把全部 32 次矩阵乘法入队，所用时间只是真正计算时间的一个很小的分数。CPU 究竟什么时候才会阻塞并等待？只有当 Python 需要一个具体的值回到主机（host）上的时候：打印一个张量、把标量转成 Python 浮点数、转成 NumPy，或者在 `if` 语句里对张量做分支。每一个这样的*同步点*（synchronization point）都会让 Python 停住，直到图形处理器把队列排空到那个值为止，而在 Python 赶上来之前，图形处理器处于空闲（:numref:`fig_bg_async_queue`）。每个小批量之后都把损失（loss）记成一个 Python 数，就会在每一步插入一个同步气泡，所以我们的 `Trainer` 把损失留在设备上、放进 `d2l.Averager`，每个轮（epoch）只把它们转成 Python 浮点数一次（:numref:`sec_oo-design`）。

![Python 把运算 op1 到 op4 排进队列，然后继续往下走，同时图形处理器按顺序运行它们。把损失读成一个 Python 数就是一个同步点：CPU 阻塞到图形处理器排空队列为止；然后 Python 恢复，图形处理器则空闲着，直到收到更多工作。](../img/bg-async-queue.svg)
:label:`fig_bg_async_queue`

异步分派还给可信的图形处理器基准规定了四条规则：（1）先跑热身（warm-up）调用，以排除一次性的分配、库的初始化，以及即时编译（just-in-time compilation, JIT）；（2）在计时器启动*之前*立刻同步设备，在停止*之前*也立刻同步；（3）对多次重复取平均；（4）用 `time.perf_counter` 来得到亚毫秒的分辨率。（上面那个演示单元做了热身和同步，但报告的是 32 个乘积的总和；下面的 `Benchmark` 助手把这四条规则自动化，供本节和后面的章节使用。）

```{.python .input #gpus-devices-memory-the-execution-queue-1}
%%tab mxnet
class Benchmark:  #@save
    """Time a callable: warmup, then device-synchronized average seconds."""
    def __init__(self, f, warmup=3, repeats=10, desc='time'):
        self.desc = desc
        for _ in range(warmup):
            f()
        npx.waitall()
        t0 = time.perf_counter()
        for _ in range(repeats):
            f()
        npx.waitall()
        self.time = (time.perf_counter() - t0) / repeats

    def __repr__(self):
        return f'{self.desc}: {1000 * self.time:.2f} ms/call'
```

```{.python .input #gpus-devices-memory-the-execution-queue-1}
%%tab pytorch
class Benchmark:  #@save
    """Time a callable: warmup, then device-synchronized average seconds.
    `devices` lists the GPUs to wait for, by default the current one."""
    def __init__(self, f, warmup=3, repeats=10, desc='time', devices=None):
        def wait():  # CUDA runs asynchronously; the CPU does not
            if torch.cuda.is_available():
                for device in devices or [None]:
                    torch.cuda.synchronize(device)
        self.desc = desc
        for _ in range(warmup):
            f()
        wait()
        t0 = time.perf_counter()
        for _ in range(repeats):
            f()
        wait()
        self.time = (time.perf_counter() - t0) / repeats

    def __repr__(self):
        return f'{self.desc}: {1000 * self.time:.2f} ms/call'
```

```{.python .input #gpus-devices-memory-the-execution-queue-1}
%%tab tensorflow
class Benchmark:  #@save
    """Time a callable: warmup, then device-synchronized average seconds."""
    def __init__(self, f, warmup=3, repeats=10, desc='time'):
        self.desc = desc
        for _ in range(warmup):
            f()
        tf.test.experimental.sync_devices()
        t0 = time.perf_counter()
        for _ in range(repeats):
            f()
        tf.test.experimental.sync_devices()
        self.time = (time.perf_counter() - t0) / repeats

    def __repr__(self):
        return f'{self.desc}: {1000 * self.time:.2f} ms/call'
```

```{.python .input #gpus-devices-memory-the-execution-queue-1}
%%tab jax
class Benchmark:  #@save
    """Time a callable: warmup, then device-synchronized average seconds."""
    def __init__(self, f, warmup=3, repeats=10, desc='time'):
        self.desc, out = desc, None
        for _ in range(warmup):
            out = f()
        jax.block_until_ready(out)
        t0 = time.perf_counter()
        for _ in range(repeats):
            out = f()
        jax.block_until_ready(out)
        self.time = (time.perf_counter() - t0) / repeats

    def __repr__(self):
        return f'{self.desc}: {1000 * self.time:.2f} ms/call'
```

:begin_tab:`jax`
JAX 等待的是特定的数组，而不是整台设备，因此被计时的函数必须返回它算出的东西，`Benchmark` 则等待最后一次调用返回的那个值。
:end_tab:

我们立刻用 `Benchmark` 去检验前面的两个说法：在大型矩阵乘法上，图形处理器比 CPU 快多少；以及相对于计算，从主机到设备的传输有多贵。下面我们计时一次 $4096 \times 4096$ 的乘积，分别在 CPU（fp32）上、在图形处理器的 tf32（:numref:`sec_numerics`）和 16 位精度（precision）上，并同时计时把单个 $4096 \times 4096$ 矩阵从 CPU 内存复制到图形处理器。

```{.python .input #gpus-devices-memory-the-execution-queue-2}
%%tab mxnet
if num_gpus() > 0:
    A_cpu = A.copyto(cpu())  # The same matrix in main memory
    A16 = A.astype('float16')  # MXNet's matrix product rejects bf16
    print(Benchmark(lambda: mnp.dot(A_cpu, A_cpu), warmup=1, repeats=3,
                    desc='product on the CPU, fp32'))
    print(Benchmark(lambda: mnp.dot(A, A), desc='product on the GPU, tf32'))
    print(Benchmark(lambda: mnp.dot(A16, A16),
                    desc='product on the GPU, fp16'))
    print(Benchmark(lambda: A_cpu.copyto(gpu()),
                    desc='copy from CPU to the GPU'))
else:
    print('No GPU: there is nothing to compare the CPU with.')
```

```{.python .input #gpus-devices-memory-the-execution-queue-2}
%%tab pytorch
if torch.cuda.is_available():
    A_cpu = A.cpu()  # The same matrix in main memory
    A16 = A.bfloat16()
    print(Benchmark(lambda: A_cpu @ A_cpu, warmup=1, repeats=3,
                    desc='product on the CPU, fp32'))
    print(Benchmark(lambda: A @ A, desc='product on the GPU, tf32'))
    print(Benchmark(lambda: A16 @ A16, desc='product on the GPU, bf16'))
    print(Benchmark(lambda: A_cpu.to(gpu()),
                    desc='copy from CPU to the GPU'))
else:
    print('No CUDA device: there is nothing to compare the CPU with.')
```

```{.python .input #gpus-devices-memory-the-execution-queue-2}
%%tab tensorflow
if num_gpus() > 0:
    with cpu():
        A_cpu = tf.identity(A)  # The same matrix in main memory
    A16 = tf.cast(A, tf.bfloat16)
    def cpu_product():
        with cpu():
            return A_cpu @ A_cpu
    @tf.function  # Eager mode would reuse a cached copy of A_cpu on the GPU
    def copy_to_gpu():
        with gpu():
            return tf.identity(A_cpu)
    print(Benchmark(cpu_product, warmup=1, repeats=3,
                    desc='product on the CPU, fp32'))
    print(Benchmark(lambda: A @ A, desc='product on the GPU, tf32'))
    print(Benchmark(lambda: A16 @ A16, desc='product on the GPU, bf16'))
    print(Benchmark(copy_to_gpu, desc='copy from CPU to the GPU'))
else:
    print('No GPU: there is nothing to compare the CPU with.')
```

```{.python .input #gpus-devices-memory-the-execution-queue-2}
%%tab jax
if num_gpus() > 0:
    A_cpu = jax.device_put(A, cpu())  # The same matrix in main memory
    A16 = A.astype(jnp.bfloat16)
    print(Benchmark(lambda: A_cpu @ A_cpu, warmup=1, repeats=3,
                    desc='product on the CPU, fp32'))
    print(Benchmark(lambda: A @ A, desc='product on the GPU, tf32'))
    print(Benchmark(lambda: A16 @ A16, desc='product on the GPU, bf16'))
    # Wait for each copy, so that the copies are timed one at a time
    print(Benchmark(lambda: jax.device_put(A_cpu, gpu()).block_until_ready(),
                    desc='copy from CPU to the GPU'))
else:
    print('No GPU: there is nothing to compare the CPU with.')
```

:begin_tab:`mxnet`
MXNet 默认用 tf32 做 fp32 矩阵乘积。它的矩阵乘积不接受 bf16，因此这里的 16 位乘积是 fp16，它在同样的张量核心（Tensor Core）上以同样的速率运行。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 默认用 tf32 做 fp32 矩阵乘积。
:end_tab:

:begin_tab:`jax`
JAX 默认的矩阵乘积精度在这块图形处理器上选择 tf32。
:end_tab:

在一块现代图形处理器上，$4096 \times 4096$ 的乘积在 2 毫秒以内完成，而 CPU 大约需要 100 毫秒到 2 秒（随 CPU 核数不同，大约是 $100\times$ 到 $1000\times$ 的加速）。降到 16 位精度，图形处理器的时间再大约砍半，这就是 :numref:`sec_numerics` 所许诺的张量核心加速。

请特别看最后一行：仅仅把矩阵从 CPU 内存*复制*到图形处理器，就要比它到达之后做一次乘法长三到六倍，尽管乘法对每个被复制的元素执行 4096 次乘加。标准的主机复制先把数据经过*锁页*（pinned，即页锁定（page-locked））的主机内存暂存，这样图形处理器的直接内存访问（direct memory access, DMA）引擎才能直接把它拉过来；预先锁页可以消掉那一次额外复制，并让传输与计算重叠（:numref:`sec_hardware`）。

## 图形处理器内存（GPU Memory）

### 内存的三种视图（Three Views of Memory）

若问一段训练脚本用了多少图形处理器内存，你可能得到三个不同的数，取决于你查询的是这一叠里的哪一级。直接向 CUDA 驱动申请内存很慢，因此框架运行一个内部的*缓存分配器*（caching allocator）：它从驱动那里一次拿走大块，再切给张量，并且把释放掉的块留着复用，而不是立刻归还。这就形成三种嵌套的内存视图（:numref:`fig_bg_allocator`）：当前被活张量占用的字节，框架分配器预订的更大的池，以及 CUDA 驱动分配给该进程的总内存（也就是 `nvidia-smi` 显示的那个数）。

![三种内存视图是嵌套的：驱动分配给进程的部分，也就是 nvidia-smi 所报告的，里面装着分配器预订的块，而这些块里面装着活着的数组。](../img/bg-allocator.svg)
:label:`fig_bg_allocator`

:begin_tab:`mxnet`
`npx.gpu_memory_info(0)` 在 `gpu().empty_cache()` 之后，向 CUDA 驱动查询整台设备的空闲字节与总字节。
:end_tab:

:begin_tab:`pytorch`
`torch.cuda.memory_allocated()` 报告活张量的字节，`torch.cuda.memory_reserved()` 报告缓存分配器的池。
:end_tab:

:begin_tab:`tensorflow`
`tf.config.experimental.get_memory_info('GPU:0')` 报告 TensorFlow 图形处理器分配器内部的 `'current'` 与 `'peak'` 活字节。
:end_tab:

:begin_tab:`jax`
`gpu().memory_stats()` 报告 JAX 预先分配的图形处理器池内部的 `'bytes_in_use'` 与 `'peak_bytes_in_use'`。
:end_tab:
我们分配一个 1 GiB 的 float32 张量，并立刻删掉它，来看这些计数器如何反应：

```{.python .input #gpus-devices-memory-gpu-memory}
%%tab mxnet
if num_gpus() > 0:
    gpu().empty_cache()
    npx.waitall()
    free_start, _ = npx.gpu_memory_info(0)
    def report(tag):
        npx.waitall()
        free, _ = npx.gpu_memory_info(0)
        print(f'{tag}: {(free_start - free) / 2**20:7.1f} MiB more used')
    big = mnp.zeros((256, 1024, 1024), device=gpu())  # 1 GiB of float32
    report('after creating big')
    del big
    report('after deleting it ')
    gpu().empty_cache()
    report('after empty_cache ')
else:
    print('No GPU: gpu_memory_info() queries the CUDA driver.')
```

```{.python .input #gpus-devices-memory-gpu-memory}
%%tab pytorch
if torch.cuda.is_available():
    def report(tag):
        print(f'{tag}: {torch.cuda.memory_allocated() / 2**20:7.1f} MiB '
              f'allocated, {torch.cuda.memory_reserved() / 2**20:7.1f} MiB '
              'reserved')
    big = torch.zeros(256, 1024, 1024, device=gpu())  # 1 GiB of float32
    report('after creating big')
    del big
    report('after deleting it ')
else:
    print('No CUDA device: both counters read 0 on the CPU.')
```

```{.python .input #gpus-devices-memory-gpu-memory}
%%tab tensorflow
if num_gpus() > 0:
    def report(tag):
        info = tf.config.experimental.get_memory_info('GPU:0')
        print(f'{tag}: {info["current"] / 2**20:7.1f} MiB in use, '
              f'{info["peak"] / 2**20:7.1f} MiB peak')
    with gpu():
        big = tf.zeros((256, 1024, 1024))  # 1 GiB of float32
    report('after creating big')
    del big
    report('after deleting it ')
else:
    print('No GPU: get_memory_info() tracks only GPU and TPU allocators.')
```

```{.python .input #gpus-devices-memory-gpu-memory}
%%tab jax
if num_gpus() > 0:
    def report(tag):
        s = gpu().memory_stats()
        print(f'{tag}: {s["bytes_in_use"] / 2**20:7.1f} MiB in use, '
              f'{s["peak_bytes_in_use"] / 2**20:7.1f} MiB peak')
    big = jnp.zeros((256, 1024, 1024))  # 1 GiB of float32
    big.block_until_ready()
    report('after creating big')
    del big
    report('after deleting it ')
else:
    print('No GPU: memory_stats() returns None on the CPU backend.')
```

:begin_tab:`mxnet`
MXNet 只报告驱动一级的用量，`empty_cache()` 把那一块还回去之后，这个数就会下降。
:end_tab:

删掉 `big` 会释放 1 GiB 的活张量，可是框架的缓存分配器把这释放掉的 1 GiB 留在自己预订的池里，因此 `nvidia-smi` 纹丝不动。（绝不要在训练循环内部强迫把这些块还给 CUDA 驱动，因为那会让每一步都加上缓慢的驱动分配。）最外层的驱动视图设定了硬性的内存不足上限，因为驱动不可能发出比卡上物理内存更多的内存。要诊断内存在我们的代码里*去了哪里*，我们查看活字节计数器，尤其是一次调用期间达到的*峰值*内存，它决定这一步是成功，还是以内存不足（out-of-memory, OOM）崩溃。

:begin_tab:`pytorch`
`torch.cuda.reset_peak_memory_stats()` 与 `torch.cuda.max_memory_allocated()` 测量任意一次调用精确的峰值活内存增量：
:end_tab:

:begin_tab:`jax`
因为 XLA 为编译后的函数静态地规划内存，`compiled.memory_analysis().temp_size_in_bytes` 报告的是输入和输出之外所需的临时工作区与激活字节：
:end_tab:

:begin_tab:`mxnet`
MXNet 的 C++ 缓存分配器不向 Python 暴露活张量或峰值字节的计数器；请用 `nvidia-smi` 或框架一级的分析器来查看设备内存。
:end_tab:
```{.python .input #gpus-devices-memory-three-views-of-memory-1}
%%tab pytorch
def peak_memory(f, *args):  #@save
    """Extra peak GPU memory allocated by f(*args), in bytes."""
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    base = torch.cuda.memory_allocated()
    f(*args)
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated() - base
```

```{.python .input #gpus-devices-memory-three-views-of-memory-1}
%%tab jax
def peak_memory(f, *args):  #@save
    """Temporary memory that XLA reserves to run jax.jit(f) on args, in
    bytes."""
    compiled = jax.jit(f).lower(*args).compile()
    return compiled.memory_analysis().temp_size_in_bytes
```

### 训练期间的内存（Memory During Training）
:label:`subsec_memory_during_training`

在 :numref:`sec_parameters` 里，我们确立了 fp32 Adam 训练的静态内存下限：$N$ 个参数占 $16N$ 字节（$4N$ 的权重、$4N$ 的梯度（gradient），以及 $8N$ 的 Adam 矩）。在真正的一个训练步里，还有第四项加入它们：*激活*。反向传播（backpropagation）必须把前向传播的中间输出留到反向这一趟来用为止，而且与静态的 $16N$ 不同，激活内存随小批量大小和层（layer）宽线性增长。我们可以在测量之前就算出来：考虑一个三隐藏层（hidden layer）的多层感知机（multilayer perceptron, MLP），宽度 4096，输入是 1024 维（$N \approx 3.8 \times 10^7$ 个参数，因此 $4N \approx 144$ MiB），小批量为 4096。三个隐藏层的输出各自是 $4096 \times 4096$ 的 fp32 张量，每个 64 MiB（一共 192 MiB），已经比权重本身还大出三分之一。

:begin_tab:`mxnet`
因为 MXNet 不在 Python 里暴露按步计的活字节分配器计数器，本小节没有 MXNet 代码；下面这个 $16N$ 再加激活的分析预算照旧适用。
:end_tab:

```{.python .input #gpus-devices-memory-what-fills-memory-during-training}
%%tab pytorch
if torch.cuda.is_available():
    start = torch.cuda.memory_allocated()
    def allocated():  # Memory in use beyond that at the start of the cell
        return f'{(torch.cuda.memory_allocated() - start) / 2**20:7.1f} MiB'
    net = nn.Sequential(nn.Linear(1024, 4096), nn.ReLU(),
                        nn.Linear(4096, 4096), nn.ReLU(),
                        nn.Linear(4096, 4096), nn.ReLU(),
                        nn.Linear(4096, 10)).to(gpu())
    optimizer = torch.optim.Adam(net.parameters())
    X = torch.randn(4096, 1024, device=gpu())
    y = torch.randint(0, 10, (4096,), device=gpu())
    print('weights           ', allocated())
    loss = F.cross_entropy(net(X), y)
    print('+ activations     ', allocated())
    loss.backward()
    print('+ gradients       ', allocated())
    optimizer.step()
    print('+ optimizer state ', allocated())
else:
    print('No CUDA device: run this cell on a GPU to see the four readings.')
```

```{.python .input #gpus-devices-memory-what-fills-memory-during-training}
%%tab tensorflow
if num_gpus() > 0:
    start = tf.config.experimental.get_memory_info('GPU:0')['current']
    def in_use():  # Memory in use beyond that at the start of the cell
        info = tf.config.experimental.get_memory_info('GPU:0')
        return f'{(info["current"] - start) / 2**20:7.1f} MiB'
    with gpu():
        net = tf.keras.Sequential(
            [tf.keras.layers.Dense(4096, activation='relu'),
             tf.keras.layers.Dense(4096, activation='relu'),
             tf.keras.layers.Dense(4096, activation='relu'),
             tf.keras.layers.Dense(10)])
        X = tf.random.normal((4096, 1024))
        y = tf.random.uniform((4096,), 0, 10, dtype=tf.int32)
        net(X)  # The first call creates the variables
    optimizer = tf.keras.optimizers.Adam()
    loss_fn = tf.keras.losses.SparseCategoricalCrossentropy(from_logits=True)
    print('weights           ', in_use())
    with tf.GradientTape() as tape:
        loss = loss_fn(y, net(X, training=True))
    print('+ activations     ', in_use())
    grads = tape.gradient(loss, net.trainable_variables)
    print('+ gradients       ', in_use())
    optimizer.apply_gradients(zip(grads, net.trainable_variables))
    print('+ optimizer state ', in_use())
else:
    print('No GPU: run this cell on a GPU to see the four readings.')
```

```{.python .input #gpus-devices-memory-what-fills-memory-during-training}
%%tab jax
if num_gpus() > 0:
    start = gpu().memory_stats()['bytes_in_use']
    def in_use():  # Memory in use beyond that at the start of the cell
        s = gpu().memory_stats()
        return f'{(s["bytes_in_use"] - start) / 2**20:7.1f} MiB'
    rngs = nnx.Rngs(d2l.get_key())
    net = nnx.Sequential(nnx.Linear(1024, 4096, rngs=rngs), nnx.relu,
                         nnx.Linear(4096, 4096, rngs=rngs), nnx.relu,
                         nnx.Linear(4096, 4096, rngs=rngs), nnx.relu,
                         nnx.Linear(4096, 10, rngs=rngs))
    key1, key2 = jax.random.split(d2l.get_key())
    X = jax.random.normal(key1, (4096, 1024))
    y = jax.random.randint(key2, (4096,), 0, 10)
    def loss(model):
        logits = model(X)
        return optax.softmax_cross_entropy_with_integer_labels(
            logits, y).mean()
    jax.block_until_ready(nnx.state(net))
    print('weights                ', in_use())
    grads = jax.block_until_ready(nnx.grad(loss)(net))
    print('+ gradients            ', in_use())
    optimizer = nnx.Optimizer(net, optax.adam(1e-3), wrt=nnx.Param)
    jax.block_until_ready(optimizer.opt_state)
    print('+ optimizer state      ', in_use())
    graphdef, params = nnx.split(net)
    grad_fn = jax.grad(lambda params: loss(nnx.merge(graphdef, params)))
    planned = peak_memory(grad_fn, params)
    print(f'activations (planned)  {planned / 2**20:7.1f} MiB')
else:
    print('No GPU: run this cell on a GPU to see the terms arrive.')
```

读数描出了一个训练步的确切生命周期：权重（$4N$ 字节）加上输入先待在内存里；前向传播再加上存下来的激活（约 192 MiB，超过了权重）；反向这一趟消耗并释放那些激活，同时把梯度（$4N$）物质化出来；第一次优化器步进则分配 Adam 的两个矩（$8N$）。:numref:`fig_bg_step-memory` 画出这四个阶段，没有计入 16 MiB 的输入批量（batch）。从第二步起，内存在每一步内部上升又下降：前向传播把激活堆在权重和 Adam 的矩之上，反向这一趟再用梯度替换它们。峰值至多是静态的 $16N$ 再加上激活。如果循环在下一次前向传播之前释放了旧的梯度，峰值会更低，最多低 $4N$。
把小批量缩小，是激活把内存顶破时最快的杠杆，因为它削减激活占用，又不改架构。相反，如果内存*从一步到下一步*稳步爬升，就要找把旧计算图（computational graph）留活着的泄漏，典型的罪魁是把原始的损失张量追加进一个 Python 列表，却没有先断开它。

:begin_tab:`pytorch`
`optimizer.zero_grad()` 默认会释放梯度（`set_to_none=True`），因此在前向传播之前调用它的循环，在激活被存着的时候持有的是 $12N$ 字节，而不是 $16N$。
:end_tab:

![第一个训练步每个阶段之后正在使用的内存，针对宽度 4096、小批量 4096 的多层感知机。输入批量不计入。前向传播把三份存下来的激活加到权重（$4N$）上。反向这一趟释放激活，并留下梯度（$4N$）。优化器步进加上 Adam 的两个矩（$8N$）。](../img/bg-step-memory.svg)
:label:`fig_bg_step-memory`

### 激活检查点（Activation Checkpointing）
:label:`subsec_activation_checkpointing`

激活内存还有第二根、架构上的杠杆。标准的反向传播把每一层的中间输出存下来，只是为了在反向扫过时读一次。*激活检查点*（也称*梯度检查点*（gradient checkpointing）或*重物化*（rematerialization），:cite:`Chen.Xu.Zhang.ea.2016`）在前向传播期间丢掉大部分中间激活，只保留所选各段（segment）边界上的输入，并在反向这一趟里当场重算每一段内部的激活。（尽管用了同一个词，这种在内存里的技术与 :numref:`sec_read_write` 的磁盘检查点（checkpoint）无关。）

把 $K$ 个均匀的层分成每段 $s$ 层，就只存放 $K/s$ 个段边界，再加上活动段内部 $s$ 个活激活（大约是 $K/s + s$ 个张量，而不是 $K$ 个）。取 $s = \sqrt{K}$，峰值激活内存就从 $O(K)$ 降到 $O(\sqrt{K})$。代价是反向传播期间每一段多一次前向传播（:numref:`fig_bg_activation_checkpoint`）。线性层的反向这一趟计算两个矩阵乘积（输入梯度和权重梯度），前向传播只计算一个，因此多一次前向传播，会把一步的总计算从大约 3 个前向传播当量增加到 4：大约 33% 的粗上界，具体取决于硬件和层的搭配。

![（a）标准反向传播存放每一层的激活。（b）检查点只存放各段的输入（涂实），并在反向这一趟里重算每一段内部的激活（空心）。$K$ 层分成每段 $\sqrt{K}$ 层时，存下的激活从 $O(K)$ 降到 $O(\sqrt{K})$，代价是多一次前向传播。](../img/bg-activation-checkpoint.svg)
:label:`fig_bg_activation_checkpoint`

激活检查点在一叠相同块的深处最出彩，例如我们的残差（residual）多层感知机（:numref:`sec_model_construction`）和现代的 Transformer。下面我们定义 `ResidualBlock`，权重取 $\mathcal{N}(0, 0.01^2)$，偏置（bias）为零，并配上一个 `run_stack` 助手，把块分成段，可选地做检查点。

```{.python .input #gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-1}
%%tab pytorch
class ResidualBlock(nn.Module):
    def __init__(self, num_hiddens):
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(num_hiddens, num_hiddens), nn.ReLU(),
            nn.Linear(num_hiddens, num_hiddens))
        for layer in self.body[0], self.body[2]:
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)

    def forward(self, X):
        return X + self.body(X)

def run_stack(blocks, X, use_checkpoint=False, segment_size=4):
    for start in range(0, len(blocks), segment_size):
        stop = min(start + segment_size, len(blocks))
        # Bind this segment's range now: the backward pass calls segment
        # again after the loop has moved on
        def segment(X, start=start, stop=stop):
            for i in range(start, stop):
                X = blocks[i](X)
            return X
        X = checkpoint(segment, X, use_reentrant=False) \
            if use_checkpoint else segment(X)
    return X
```

```{.python .input #gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-1}
%%tab tensorflow
class ResidualBlock(tf.keras.layers.Layer):
    def __init__(self, num_hiddens, **kwargs):
        super().__init__(**kwargs)
        normal = tf.keras.initializers.RandomNormal  # One instance per layer
        self.body = tf.keras.Sequential([
            tf.keras.layers.Dense(num_hiddens, activation='relu',
                                  kernel_initializer=normal(stddev=0.01)),
            tf.keras.layers.Dense(num_hiddens,
                                  kernel_initializer=normal(stddev=0.01))])

    def call(self, X):
        return X + self.body(X)

def run_stack(blocks, X, use_checkpoint=False, segment_size=4):
    for start in range(0, len(blocks), segment_size):
        # Bind this segment's blocks now: the backward pass calls segment
        # again after the loop has moved on
        def segment(X, segment_blocks=blocks[start:start + segment_size]):
            for blk in segment_blocks:
                X = blk(X)
            return X
        f = tf.recompute_grad(segment) if use_checkpoint else segment
        X = f(X)
    return X
```

```{.python .input #gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-1}
%%tab jax
class ResidualBlock(nnx.Module):
    def __init__(self, num_hiddens, *, rngs):
        normal = nnx.initializers.normal(0.01)
        self.body = nnx.Sequential(
            nnx.Linear(num_hiddens, num_hiddens, kernel_init=normal,
                       rngs=rngs), nnx.relu,
            nnx.Linear(num_hiddens, num_hiddens, kernel_init=normal,
                       rngs=rngs))

    def __call__(self, X):
        return X + self.body(X)

def run_stack(graphdef, states, X, use_checkpoint=False, segment_size=4):
    def segment(segment_states, X):
        for state in segment_states:
            X = nnx.merge(graphdef, state)(X)
        return X
    f = jax.checkpoint(segment) if use_checkpoint else segment
    for start in range(0, len(states), segment_size):
        X = f(states[start:start + segment_size], X)
    return X
```

:begin_tab:`mxnet`
MXNet 在 Python 里没有按段做检查点的 API（对混合图只有一个进程级的标志 `MXNET_BACKWARD_DO_MIRROR=1`），因此本小节没有 MXNet 代码。
:end_tab:

:begin_tab:`pytorch`
`torch.utils.checkpoint.checkpoint(segment, X, use_reentrant=False)` 丢掉 `segment` 内部的中间激活，保存并恢复随机数生成器的状态（使暂退法（dropout）保持一致），并在 `backward()` 期间重新运行 `segment`。
:end_tab:

:begin_tab:`tensorflow`
`tf.recompute_grad(segment)` 包住 `segment`，使 `GradientTape` 只保留它的段边界输入，并在反向扫过时重算内部激活。
:end_tab:

:begin_tab:`jax`
`jax.checkpoint`（或 `jax.remat`）变换一个纯函数（经由 `nnx.split` 得到），使 `jax.grad` 只保存段边界的输入，并在反向传播期间把内部激活重物化。
:end_tab:
先做一次健全性检查（sanity check）：重算激活绝不能改变数学。我们在一个分成两段、做了检查点的八块栈上验证，全部梯度都与标准反向传播一致。

```{.python .input #gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-2}
%%tab pytorch
blocks = nn.Sequential(*[ResidualBlock(64) for _ in range(8)])
X = torch.randn(32, 64)

def stack_grads(use_checkpoint):
    blocks.zero_grad(set_to_none=True)
    run_stack(blocks, X, use_checkpoint).sum().backward()
    return [p.grad.clone() for p in blocks.parameters()]

for g, g_ckpt in zip(stack_grads(False), stack_grads(True)):
    assert torch.allclose(g, g_ckpt)
print('checkpointed gradients match the ordinary ones')
```

```{.python .input #gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-2}
%%tab tensorflow
blocks = [ResidualBlock(64) for _ in range(8)]
X = tf.random.normal((32, 64))

def stack_grads(use_checkpoint):
    with tf.GradientTape() as tape:
        loss = tf.reduce_sum(run_stack(blocks, X, use_checkpoint))
    params = [v for blk in blocks for v in blk.trainable_variables]
    return tape.gradient(loss, params)

for g, g_ckpt in zip(stack_grads(False), stack_grads(True)):
    assert np.allclose(g, g_ckpt)
print('checkpointed gradients match the ordinary ones')
```

```{.python .input #gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-2}
%%tab jax
X = jax.random.normal(d2l.get_key(), (32, 64))
blocks = [ResidualBlock(64, rngs=nnx.Rngs(d2l.get_key())) for _ in range(8)]
split_blocks = [nnx.split(block) for block in blocks]
graphdef = split_blocks[0][0]
states = [state for _, state in split_blocks]

def stack_grads(use_checkpoint):
    loss = lambda states: run_stack(graphdef, states, X,
                                    use_checkpoint).sum()
    return jax.tree_util.tree_leaves(jax.grad(loss)(states))

for g, g_ckpt in zip(stack_grads(False), stack_grads(True)):
    assert jnp.allclose(g, g_ckpt)
print('checkpointed gradients match the ordinary ones')
```

这个正确性检查在任何地方都能跑；要测量内存与计算的交换，我们转到一块图形处理器上，用更深的 16 块栈（宽度 1024，批量大小 8192），分成四块一段，并通过 `Benchmark` 同时报告*步内存*（参数和输入之外的峰值内存）和墙上时钟时间。

```{.python .input #gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-3}
%%tab pytorch
if torch.cuda.is_available():
    blocks = nn.Sequential(*[ResidualBlock(1024) for _ in range(16)]).to(gpu())
    X = torch.randn(8192, 1024, device=gpu())
    def step(use_checkpoint):
        blocks.zero_grad(set_to_none=True)
        run_stack(blocks, X, use_checkpoint).sum().backward()
    for use_checkpoint in (False, True):
        timing = Benchmark(lambda: step(use_checkpoint))
        blocks.zero_grad(set_to_none=True)  # Gradients count as step memory
        peak = peak_memory(step, use_checkpoint)
        print(f'checkpointing={use_checkpoint!s:5}  step memory '
              f'{peak / 2**20:5.0f} MiB, {timing.time * 1e3:5.1f} ms per step')
else:
    print('No CUDA device: the peak-memory comparison needs a GPU.')
```

```{.python .input #gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-3}
%%tab tensorflow
if num_gpus() > 0:
    with gpu():
        blocks = [ResidualBlock(1024) for _ in range(16)]
        X = tf.random.normal((8192, 1024))
        run_stack(blocks, X)  # Create the variables
    params = [v for blk in blocks for v in blk.trainable_variables]
    @tf.function  # One graph for each value of use_checkpoint
    def step(use_checkpoint):
        with tf.GradientTape() as tape:
            loss = tf.reduce_sum(run_stack(blocks, X, use_checkpoint))
        return tape.gradient(loss, params)
    for use_checkpoint in (False, True):
        step(use_checkpoint)  # Trace and warm up
        tf.test.experimental.sync_devices()
        start = tf.config.experimental.get_memory_info('GPU:0')['current']
        tf.config.experimental.reset_memory_stats('GPU:0')
        timing = Benchmark(lambda: step(use_checkpoint), warmup=0)
        peak = tf.config.experimental.get_memory_info('GPU:0')['peak'] - start
        print(f'checkpointing={use_checkpoint!s:5}  step memory '
              f'{peak / 2**20:5.0f} MiB, {timing.time * 1e3:5.1f} ms per step')
else:
    print('No GPU: the peak-memory comparison needs a GPU.')
```

```{.python .input #gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-3}
%%tab jax
if num_gpus() > 0:
    X = jax.random.normal(d2l.get_key(), (8192, 1024))
    blocks = [ResidualBlock(1024, rngs=nnx.Rngs(d2l.get_key()))
              for _ in range(16)]
    split_blocks = [nnx.split(block) for block in blocks]
    graphdef = split_blocks[0][0]
    states = [state for _, state in split_blocks]
    for use_checkpoint in (False, True):
        step = jax.jit(jax.grad(lambda states: run_stack(
            graphdef, states, X, use_checkpoint).sum()))
        plan = step.lower(states).compile().memory_analysis()
        timing = Benchmark(lambda: step(states))
        peak = plan.temp_size_in_bytes + plan.output_size_in_bytes
        print(f'checkpointing={use_checkpoint!s:5}  step memory '
              f'{peak / 2**20:5.0f} MiB, {timing.time * 1e3:5.1f} ms per step')
else:
    print('No GPU: the peak-memory comparison needs a GPU.')
```

:begin_tab:`tensorflow`
和我们计时的所有 TensorFlow 代码一样，这一步用 `tf.function` 编译。
:end_tab:

:begin_tab:`jax`
步内存是编译后的这一步计划在其输入之外使用的内存：临时数组，主要是激活，再加上它的输出，也就是梯度。`peak_bytes_in_use` 并不合适，因为 JAX 不能把它复位，而前面的单元已经把它抬高了。
:end_tab:

不做检查点时，反向这一趟同时持有全部 16 块的激活；分成四块一段，就只保留四个段边界再加上一个活动段，把步内存从大约 1.1 GiB 降到 0.4–0.5 GiB，计算时间大约多出四分之一（落在我们粗估的 33% 上界之内）。这笔划算的交换，使激活检查点成为训练大型 Transformer 和深层视觉模型时的标准做法。

## 感知设备的训练器（Device-Aware Trainer）
:label:`subsec_device_aware_trainer`

现在我们终于可以把 `num_gpus` 接进 `d2l.Trainer`。把这些规则付诸实践只要两步：训练开始之前把模型参数放到目标设备上，并在每一步开始时把每个小批量移到那台设备上。

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-1}
%%tab mxnet
@d2l.add_to_class(d2l.Trainer)  #@save
def __init__(self, max_epochs, num_gpus=0, gradient_clip_val=0):
    self.save_hyperparameters()
    self.gpus = [d2l.gpu(i) for i in range(min(num_gpus, d2l.num_gpus()))]
    self.board = d2l.ProgressBoard(xlabel='epoch', ylabel='loss')

@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_batch(self, batch):
    # Move to the CPU too: a DataLoader with worker processes delivers its
    # minibatches in shared memory, cpu_shared(0), and a hybridized model
    # refuses inputs that are not on the device of its parameters, cpu(0)
    device = self.gpus[0] if self.gpus else d2l.cpu()
    return [a.to_device(device) for a in batch]

@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_model(self, model):
    self.model = model
    if self.gpus:
        # Works even while the parameters still wait for their shapes
        model.reset_device(self.gpus[0])
```

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-1}
%%tab pytorch
@d2l.add_to_class(d2l.Trainer)  #@save
def __init__(self, max_epochs, num_gpus=0, gradient_clip_val=0):
    self.save_hyperparameters()
    self.gpus = [d2l.gpu(i) for i in range(min(num_gpus, d2l.num_gpus()))]
    self.board = d2l.ProgressBoard(xlabel='epoch', ylabel='loss')

@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_batch(self, batch):
    if self.gpus:
        batch = [d2l.to(a, self.gpus[0]) for a in batch]
    return batch

@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_model(self, model):
    self.model = model
    if self.gpus:
        model.to(self.gpus[0])
        # Pick convolution algorithms by timing, unless determinism is wanted
        torch.backends.cudnn.benchmark = not (
            torch.are_deterministic_algorithms_enabled()
            or torch.backends.cudnn.deterministic)
    # Lazy parameters get their shapes from a dry pass on the device, then
    # the model's weight_init, if it has one, before the optimizer exists
    if any(isinstance(p, nn.parameter.UninitializedParameter)
           for p in model.parameters()):
        loader = (self.train_dataloader if self.train_dataloader is not None
                  else self.val_dataloader)  # `evaluate` has no training data
        batch = self.prepare_batch(next(iter(loader)))
        model.apply_init(batch[:-1], getattr(model, 'weight_init', None))
```

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-1}
%%tab tensorflow
@d2l.add_to_class(d2l.Trainer)  #@save
def __init__(self, max_epochs, num_gpus=0, gradient_clip_val=0):
    self.save_hyperparameters()
    self.gpus = [d2l.gpu(i) for i in range(min(num_gpus, d2l.num_gpus()))]
    self.board = d2l.ProgressBoard(xlabel='epoch', ylabel='loss')

@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_batch(self, batch):
    if self.gpus:
        # tf.data.Dataset emits batches on CPU. Re-wrap them inside the
        # GPU device context so subsequent ops keep their inputs on-device
        # rather than incurring an implicit copy each step.
        with self.gpus[0]:
            batch = [tf.identity(a) for a in batch]
    return batch
```

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-1}
%%tab jax
@d2l.add_to_class(d2l.Trainer)  #@save
def __init__(self, max_epochs, num_gpus=0, gradient_clip_val=0):
    self.save_hyperparameters()
    self.gpus = [d2l.gpu(i) for i in range(min(num_gpus, d2l.num_gpus()))]
    self.board = d2l.ProgressBoard(xlabel='epoch', ylabel='loss')

@d2l.add_to_class(d2l.Trainer)  #@save
def prepare_batch(self, batch):
    if self.gpus:
        batch = [d2l.to(a, self.gpus[0]) for a in batch]
    return batch
```

用 `min(num_gpus, d2l.num_gpus())` 把 `num_gpus` 当成上界而不是硬性要求：在只有 CPU 的机器上，`self.gpus` 为空，训练就无缝地在 CPU 上运行，这正是本书其余部分每一次 `Trainer(num_gpus=1)` 调用背后的回退。

图形处理器训练一个小模型，实际上能快多少？我们那个 $4096 \times 4096$ 的矩阵乘积大约加速了 $100\times$ 或更多，可是一个端到端（end-to-end）的训练循环还包括数据加载、Python 分派，以及更小的层。下面我们测量一个 Fashion-MNIST 分类器（classifier），它由两个宽度 256 的残差块搭成（:numref:`subsec_activation_checkpointing`），权重取 $\mathcal{N}(0, 0.01^2)$，偏置为零。

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-3}
%%tab mxnet
class ResidualBlock(nn.Block):
    def __init__(self, num_hiddens):
        super().__init__()
        self.body = nn.Sequential()
        self.body.add(nn.Dense(num_hiddens, activation='relu',
                               in_units=num_hiddens),
                      nn.Dense(num_hiddens, in_units=num_hiddens))

    def forward(self, X):
        return X + self.body(X)

class ResMLPClassifier(d2l.Classifier):
    def __init__(self, num_hiddens=256, num_blocks=2, lr=0.1):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential()
        self.net.add(nn.Dense(num_hiddens, activation='relu', in_units=784),
                     *[ResidualBlock(num_hiddens) for _ in range(num_blocks)],
                     nn.Dense(10, in_units=num_hiddens))
        self.net.initialize(init.Normal(sigma=0.01))
```

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-2}
%%tab pytorch
class ResMLPClassifier(d2l.Classifier):
    def __init__(self, num_hiddens=256, num_blocks=2, lr=0.1):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(
            nn.Flatten(), nn.Linear(784, num_hiddens), nn.ReLU(),
            *[ResidualBlock(num_hiddens) for _ in range(num_blocks)],
            nn.Linear(num_hiddens, 10))
        for layer in self.net[1], self.net[-1]:  # The blocks set their own
            nn.init.normal_(layer.weight, std=0.01)
            nn.init.zeros_(layer.bias)
```

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-2}
%%tab tensorflow
class ResMLPClassifier(d2l.Classifier):
    def __init__(self, num_hiddens=256, num_blocks=2, lr=0.1):
        super().__init__()
        self.save_hyperparameters()
        normal = tf.keras.initializers.RandomNormal  # One instance per layer
        self.net = tf.keras.Sequential([
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(num_hiddens, activation='relu',
                                  kernel_initializer=normal(stddev=0.01)),
            *[ResidualBlock(num_hiddens) for _ in range(num_blocks)],
            tf.keras.layers.Dense(10, kernel_initializer=normal(stddev=0.01))])
```

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-2}
%%tab jax
class ResMLPClassifier(d2l.Classifier):
    def __init__(self, num_hiddens=256, num_blocks=2, lr=0.1, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        normal = nnx.initializers.normal(0.01)
        self.net = nnx.Sequential(
            lambda x: x.reshape((x.shape[0], -1)),
            nnx.Linear(784, num_hiddens, kernel_init=normal, rngs=rngs),
            nnx.relu,
            *[ResidualBlock(num_hiddens, rngs=rngs) for _ in range(num_blocks)],
            nnx.Linear(num_hiddens, 10, kernel_init=normal, rngs=rngs))
```

:begin_tab:`mxnet`
因为上面没有 MXNet 的检查点代码，这个单元定义 :numref:`sec_model_construction` 里残差块的 Gluon 版本；模型的 `initialize` 把它的全部权重从 $\mathcal{N}(0, 0.01^2)$ 里抽取。
:end_tab:

我们比较 Fashion-MNIST 上热身之后的一轮，`num_gpus=0` 对照 `num_gpus=1`：

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-4}
%%tab mxnet, pytorch
data = d2l.FashionMNIST(batch_size=256)

def epoch_time(num_gpus):
    model = ResMLPClassifier()
    trainer = d2l.Trainer(max_epochs=1, num_gpus=num_gpus)
    trainer.board.display = False
    trainer.fit(model, data)  # The first epoch warms up
    return Benchmark(trainer.fit_epoch, warmup=0, repeats=1).time

for gpus in (0, 1):
    print(f'num_gpus={gpus}: {epoch_time(num_gpus=gpus):.1f} sec per epoch')
```

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-4}
%%tab tensorflow
data = d2l.FashionMNIST(batch_size=256)

def epoch_time(num_gpus):
    model = ResMLPClassifier()
    trainer = d2l.Trainer(max_epochs=1, num_gpus=num_gpus)
    trainer.board.display = False
    # TensorFlow runs operations on a GPU whenever there is one, and
    # num_gpus=0 only keeps the minibatches where they are: the CPU scope
    # keeps the whole run on the CPU
    with try_gpu() if num_gpus else cpu():
        trainer.fit(model, data)  # The first epoch warms up and compiles
        return Benchmark(trainer.fit_epoch, warmup=0, repeats=1).time

for gpus in (0, 1):
    print(f'num_gpus={gpus}: {epoch_time(num_gpus=gpus):.1f} sec per epoch')
```

```{.python .input #gpus-devices-memory-the-trainer-now-with-devices-4}
%%tab jax
data = d2l.FashionMNIST(batch_size=256)

def epoch_time(num_gpus):
    # JAX creates the parameters, and runs on the minibatches, on the default
    # device, the GPU whenever there is one: num_gpus=0 alone would not move
    # the run to the CPU, so we set the default device
    with jax.default_device(try_gpu() if num_gpus else cpu()):
        model = ResMLPClassifier()
        trainer = d2l.Trainer(max_epochs=1, num_gpus=num_gpus)
        trainer.board.display = False
        trainer.fit(model, data)  # The first epoch warms up and compiles
        return Benchmark(trainer.fit_epoch, warmup=0, repeats=1).time

for gpus in (0, 1):
    print(f'num_gpus={gpus}: {epoch_time(num_gpus=gpus):.1f} sec per epoch')
```

这份加速是一次有用的现实核对：在这个很小的 Fashion-MNIST 网络上，图形处理器的一轮最多比 CPU 快几倍，远远够不到 $4096 \times 4096$ 矩阵乘法上的 $100\times$。这里最大的矩阵只有 $784 \times 256$，图形处理器严重吃不饱，而数据加载和计算核启动的开销主导了时钟。一旦大型卷积（convolution）、注意力头（attention head）和宽线性层主导工作负载，图形处理器才真正划算，而那从下一章就开始了。

从内存来看，这个小型 SGD 模型放得很宽松，还剩以吉字节计的空余。可是回到我们的 80 亿参数模型：缩小批量、打开激活检查点，能驯服激活内存，但 fp32 权重、梯度和 Adam 矩那 128 GB 的静态下限纹丝不动，而且要记住，`Trainer` 没法在撞上内存不足之前提前警告你。信封背面的内存预算仍然必不可少，而要越过单台设备的内存，我们就来到 :numref:`chap_performance` 里的多图形处理器并行。

## 小结

每一个张量和模型参数都住在一台特定的设备上，每一个运算都要求它的操作数在同一台设备上。因为主机与设备之间的传输远慢于图形处理器的计算，所以事先把模型放好一次，在步的边界上传输批量，并让内层循环留在设备上。图形处理器从一条命令队列里异步执行，这意味着 Python 只在同步点停住（例如把标量转成 Python 浮点数，或做 NumPy 转换），而可靠的基准测试需要热身、显式同步，以及重复试验。训练内存由静态的模型与优化器状态，加上随批量变化的激活组成；激活检查点把激活内存从 $O(K)$ 降到 $O(\sqrt{K})$，代价大约是多一次前向传播。最后，我们这个感知设备的 `Trainer` 自动完成单块图形处理器的放置，并在没有图形处理器时干净地退回 CPU。

## 练习

1. [code] **峰值内存。** 取一个四层的多层感知机，宽度依次为 1024、4096、4096、4096，输出为 10，用 Adam 训练，如 :numref:`subsec_memory_during_training`。用那一小节的账，预测批量大小为 64、256 和 1024 时，一个训练步的峰值内存，计入权重、梯度、优化器状态，以及反向这一趟留着的激活。然后在图形处理器上测量峰值。预测在哪里失效，它漏掉了什么？

2. **检查点的算术。** 在纸上排出 :numref:`fig_bg_activation_checkpoint` 的日程，针对一叠十六个宽度 1024、批量大小 8192 的 `ResidualBlock`。
    1. 说出一个块内部、反向这一趟必须留着的那些数组，并数出它们的元素个数。
    1. 计算反向这一趟峰值处持有的激活内存：不做检查点，以及段长为一个、两个、四个、八个块。说明每种日程重复多少前向计算。
    1. 这里你会选哪种段长，它与 :numref:`subsec_activation_checkpointing` 里大约 $\sqrt{K}$ 层为一段的规则是什么关系？

3. [code] **异步分派。** ● 两部分都使用 :numref:`subsec_async_dispatch` 的计时规则。
    1. 对从 256 到 8192 的 $n$，计时一个 $n \times n$ 矩阵从 CPU 到图形处理器再回来的往返，并计时设备上的一次 $n \times n$ 矩阵乘积。找出两者时间相等的那个 $n$；如果在这个范围内它们不相交，就从每种时间如何随 $n$ 增长来外推。用你的图形处理器公布的主机到设备带宽（bandwidth）和矩阵乘积吞吐来预测这个交叉点，并解释预测与测量之间的任何差距。
    1. 如果你有两块图形处理器，先在一块上计时 1000 次两个 $4096 \times 4096$ 矩阵的乘积，再从同一个循环里向两块各发出 500 次。测量扩展情况，说明异步分派如何让 Python 向两台设备发出工作，并指出偏离线性扩展的来源。用 `num_gpus() >= 2` 把实验保护起来。

4. [code] **同步点。** ● 考虑 :numref:`subsec_device_aware_trainer` 里 `ResMLPClassifier` 在图形处理器上的那次训练。
    1. 列出一个训练步里的每一个同步点，阅读 `Trainer.fit_epoch`、`Trainer.prepare_batch` 和 `Averager`，以及模型代码。把每一个分成正确循环所不可避免的，或可以避免的插桩产物，并为每一项分类给出理由。
    1. 假设循环在每一步之后把损失读进一个 Python 浮点数。根据你的清单，预测这次读出会使默认的 `ResMLPClassifier` 以及 `ResMLPClassifier(num_hiddens=2048, num_blocks=8)` 慢多少。然后对每个模型各计时一轮，有读出和没有读出，并解释这四次计时。

    *改编自 PyTorch 文档
    [CUDA 语义](https://docs.pytorch.org/docs/stable/notes/cuda.html)。*


[讨论](https://d2l.discourse.group/t/36758)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §5.7]{.kicker}

图形处理器、设备与内存预算<br>**设备放置 · PCIe 复制瓶颈 · 异步命令队列 · 三种内存视图 · $O(\sqrt{K})$ 激活检查点**
:::
:::

::: {.slide title="为何设备放置和内存预算决定规模（Why Device Placement and Memory Budgets Govern Scale）"}
[硬件吞吐对照高带宽显存容量]{.kicker}

::: {.cols .vc}
::: {.col}
- **专用的板载内存（高带宽显存（high-bandwidth memory, HBM））：** 一个 80 亿参数的模型做 `bf16` 推理时放得进一块 `24 GB` 的图形处理器（权重 `16 GB`），可是 `fp32` 的 Adam 训练在存下哪怕一份激活之前就需要 `128 GB` 的静态状态。
- **同驻要求：** 跨设备的 PCIe 传输比矩阵乘法慢 $3\text{--}6\times$；所有输入、权重和缓冲（buffer）都必须住在同一台设备上。
- **异步命令队列：** Python 把图形处理器计算核入队后立刻返回；每一步把标量读回主机都会让流水线停住。
:::

::: {.col .fig .big}
@fig:ch05-bg-gpu-three-constraints
:::
:::
:::

::: {.slide title="查询硬件设备，并优雅地退回 CPU（Querying Hardware Devices with Graceful CPU Fallback）"}
[设备抽象]{.kicker}

每个张量都住在一台特定的设备上（`cpu()`、`gpu(i)`）。我们的助手 `try_gpu(i)` 在可用时选择第 `i` 块图形处理器，否则干净地退回 CPU，于是笔记本在任何地方都不用修改就能跑：

@gpus-devices-memory-devices-3
:::

::: {.slide title="运算拒绝设备不匹配的操作数（Operations Reject Operands on Mismatched Devices）" except="tensorflow"}
[不要悄悄地跨设备复制]{.kicker}

::: {.cols .vc}
::: {.col}
- 把 `X` 放在图形处理器 0 上、把 `Y` 放在图形处理器 1（或 CPU）上，再求 `X + Y`，会立刻抛出运行时错误，这样隐式的 PCIe 复制永远不会让训练循环停住：

@gpus-devices-memory-copying-between-devices-4
:::

::: {.col .fig}
@fig:ch05-bg-device-mismatch-guard
:::
:::
:::

::: {.slide title="TensorFlow 中的设备作用域与隐式复制（Device Scopes and Implicit Copies in TensorFlow）" only="tensorflow"}
[TensorFlow 中的设备策略]{.kicker}

::: {.cols .vc}
::: {.col}
- 启用 `set_device_policy('explicit')` 会拒绝不匹配的操作数，这样隐式的 PCIe 传输永远不会拖慢内层循环：

@gpus-devices-memory-copying-between-devices-4
:::

::: {.col .fig}
@fig:ch05-bg-device-mismatch-guard
:::
:::
:::

::: {.slide title="显式的设备传输：只在边界上复制一次（Explicit Device Transfers: Copy Once at the Boundary）"}
[在设备之间移动张量]{.kicker}

要把来自不同设备的张量合起来，就把 `X` 显式复制到 `Y` 所在的设备上：

::: {.cols .vc}
::: {.col}
@gpus-devices-memory-copying-between-devices-1

- **传输的纪律：** 在循环的边界上移动一次数据，并让内层循环的每一个运算都留在单台设备上。
:::

::: {.col .fig}
![](../img/bg-copyto.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="把整棵模型树放到目标设备上（Placing an Entire Model Tree on a Target Device）"}
[让参数与输入同驻]{.kicker}

::: {.cols .vc}
::: {.col}
- 在构造优化器*之前*就把模型移到或初始化到目标图形处理器上（这样 Adam 的矩分配在图形处理器上），并在 `forward` 内部把新张量分配在 `X.device` 上：

@gpus-devices-memory-models-on-a-device-1
:::

::: {.col .fig}
@fig:ch05-bg-model-optimizer-placement
:::
:::
:::

::: {.slide title="图形处理器的异步执行：命令队列（Asynchronous GPU Execution: The Command Queue）"}
[Python 如何驱动图形处理器]{.kicker}

Python 并不等待 `B = A @ A`：它把一次计算核启动推进图形处理器的**执行队列**，然后继续往下走：

@gpus-devices-memory-don-t-break-the-pipeline-1

- **入队对照计算：** 把 32 个 $4096 \times 4096$ 矩阵的乘积入队，在 CPU 上只要几毫秒，而图形处理器排空队列要几十毫秒。
:::

::: {.slide title="同步点让 CPU 与图形处理器的流水线停住（Synchronization Points Stall the CPU–GPU Pipeline）"}
[别打断流水线]{.kicker}

![](../img/bg-async-queue.svg){.nostretch width=82%}

- **什么会触发同步停顿：** 调用 `loss.item()`、`float(loss)`、`print(tensor)`、`.numpy()`，或者对张量的值做分支（`if loss < best:`），都会迫使 CPU 阻塞到图形处理器做完所有已入队的工作，于是图形处理器空闲着等 Python 赶上来。
- **系统上的好做法：** 把逐步损失累加在设备上的张量里，只在一轮结束时转成 Python 浮点数。
:::

::: {.slide title="准确为图形处理器做基准的四条规则（Four Rules for Accurate GPU Benchmarking）"}
[为异步计算核计时]{.kicker}

::: {.cols .vc}
::: {.col}
- **热身加两次同步：** 先跑热身迭代，在启动 `perf_counter()` 之前同步，在停表之前再同步。
:::

::: {.col .fig}
@fig:ch05-bg-benchmark-four-rules
:::
:::
:::

::: {.slide title="一个遵守这些规则的基准助手（A Benchmark Helper That Follows the Rules）"}
[为异步计算核计时]{.kicker}

@-gpus-devices-memory-the-execution-queue-1
:::

::: {.slide title="4096×4096 的矩阵乘法对照 PCIe 上的主机到设备复制（4096×4096 Matmul vs. PCIe Host-to-Device Copy）"}
[计算吞吐对照内存带宽]{.kicker}

给 CPU 上的 $4096 \times 4096$ 矩阵乘法（`fp32`）、图形处理器上的乘法（`tf32` 与 16 位），以及一次 CPU 到图形处理器的复制计时，就会露出深度学习的根本硬件瓶颈：

@!gpus-devices-memory-the-execution-queue-2

- **计算在图形处理器上快 $100\text{--}1000\times$：** 张量核心在 `2 ms` 以内做完 $4096^3 \approx 6.9 \times 10^{10}$ 次乘加（16 位精度再把这个时间砍半）。
- **PCIe 复制比矩阵乘法长 $3\text{--}6\times$：** 经 PCIe 复制 $4096^2 \times 4\text{ B} = 64\text{ MiB}$，比在图形处理器上对每个元素做 $4096$ 次乘加还要久。
:::

::: {.slide title="图形处理器内存的三种嵌套视图（Three Nested Views of GPU Memory）"}
[活张量、缓存分配器与 CUDA 驱动]{.kicker}

问一个进程用了多少图形处理器内存，会得到三个不同的答案，取决于你查询的是内存层次的哪一级：

::: {.cols .vc}
::: {.col}
@!gpus-devices-memory-gpu-memory

- **为何 `del big` 之后 `nvidia-smi` 不变：** 框架使用**缓存分配器**，把释放掉的图形处理器块留在预订池里以便立即复用，而不去做缓慢的 CUDA 驱动调用。
:::

::: {.col .fig}
![](../img/bg-allocator.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="拆开一个训练步里的内存（Dissecting Memory Across One Training Step）" except="mxnet"}
[权重、激活、梯度与优化器的矩]{.kicker}

追踪一个三隐藏层多层感知机（$1024 \to 4096 \to 4096 \to 4096 \to 10$，权重 $4N \approx 144\text{ MiB}$，批量大小 $B = 4096$）在一个训练步里的活图形处理器内存，就能看出这四份内存如何到达：

@!gpus-devices-memory-what-fills-memory-during-training

- **激活超过权重（$+192\text{ MiB}$）：** 三个 $4096 \times 4096$ 的隐藏输出（$3 \times 64\text{ MiB} = 192\text{ MiB}$）在 `forward` 期间待在内存里，并在 `backward` 期间被释放，同时梯度（$+144\text{ MiB}$）和 Adam 的矩（$+288\text{ MiB}$）物质化出来。
:::

::: {.slide title="拆开一个训练步里的内存（Dissecting Memory Across One Training Step）" only="mxnet"}
[权重、激活、梯度与优化器的矩]{.kicker}

::: {.cols .vc}
::: {.col}
- **静态的参数状态（$16N \approx 576\text{ MiB}$）：** 权重（$4N = 144\text{ MiB}$）、梯度（$4N = 144\text{ MiB}$）和 Adam 的矩（$8N = 288\text{ MiB}$）。
- **动态的前向激活（$\approx 192\text{ MiB}$）：** 三个 $4096 \times 4096$ 的 `fp32` 隐藏输出（$3 \times 64\text{ MiB}$），在前向与反向交接处达到峰值。
:::

::: {.col .fig .big}
@fig:ch05-bg-step-memory-timeline
:::
:::
:::

::: {.slide title="80 亿参数的模型放得进 24 GB 或 80 GB 的图形处理器吗（Will the 8B Model Fit on a 24 GB or 80 GB GPU?）"}
[静态预算对照动态预算]{.kicker}

::: {.cols .vc}
::: {.col}
- **推理（`bf16` 的 `16 GB` 对照 `fp32` 的 `32 GB`）：** `bf16` 放得进单块 `24 GB` 图形处理器，还剩 `8 GB` 给键值缓存（key–value cache, KV cache）和激活。
- **训练（只微调头的 `38.3 GB` 对照完整 `fp32` Adam 的 `128 GB`）：** 只微调（fine-tuning）头放得进一块 `80 GB` 图形处理器；完整的 `fp32` Adam 需要 $\ge 2$ 块图形处理器。
- **激活导致的内存不足（$O(K \cdot B \cdot T \cdot d)$）：** 先把微批量（micro-batch）大小 $B$ 减半，再打开**激活检查点**。
:::

::: {.col .fig .big}
@fig:ch05-bg-8b-gpu-fit-matrix
:::
:::
:::

::: {.slide title="激活检查点：多一次传播，换 O(√K) 的内存（Activation Checkpointing: O(√K) Memory for 1 Extra Pass）"}
[用计算换激活内存]{.kicker}

**激活检查点**（Chen 等人，2016）只存放段的边界，并在 `backward` 期间重算其余部分：

![](../img/bg-activation-checkpoint.svg){.nostretch width=55%}

- **峰值激活 $O(K) \to O(\sqrt{K})$：** 把 $K$ 层分成大小为 $s$ 的段，持有 $K/s$ 个边界张量，再加上 $s$ 个活着的内部张量（一共 $K/s + s$ 个，在 $s = \sqrt{K}$ 时最小，为 $2\sqrt{K}$ 个张量）。
- **计算开销有上界：** 重算每一段会多一次前向传播（一步的时间大约多 $20\text{--}30\%$）。
:::

::: {.slide title="按段实现激活检查点（Implementing Per-Segment Activation Checkpointing）" except="mxnet"}
[给一叠残差块做检查点]{.kicker}

::: {.cols .vc}
::: {.col}
@-gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-1
:::

::: {.col .narrow}
- 把 `ResidualBlock` 模块分成 `segment_size = 4` 的段，再用框架的检查点包装器包住每一段，就能在 $O(\sqrt{K})$ 内存里得到精确的梯度。
:::
:::
:::

::: {.slide title="做了检查点的梯度与普通反向传播一致（Checkpointed Gradients Match Ordinary Backpropagation）" except="mxnet"}
[给一叠残差块做检查点]{.kicker}

::: {.cols .vc}
::: {.col}
- 重算激活绝不能改变数学：在分成两段的八块栈上，每一个梯度都与标准反向传播一致：

@gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-2
:::

::: {.col .fig}
@fig:ch05-bg-sqrt-k-segments
:::
:::
:::

::: {.slide title="测得：步内存少一半以上，时间大约多四分之一（Measured: >50% Less Step Memory for ~25% More Time）" except="mxnet"}
[图形处理器上的 16 个残差块]{.kicker}

在 16 块的残差栈上（$d = 1024$，批量大小 $B = 8192$，四块一段），激活检查点把步的峰值内存从 $\sim 1.1\text{ GiB}$ 降到 $\sim 0.45\text{--}0.5\text{ GiB}$：

@!gpus-devices-memory-trading-compute-for-memory-activation-checkpointing-3
:::

::: {.slide title="没有按段 API 时如何控制激活内存（Controlling Activation Memory Without Per-Segment APIs）" only="mxnet"}
[控制激活占用]{.kicker}

::: {.cols .vc}
::: {.col}
- **批量大小的线性缩放（累积梯度）：** 把物理小批量大小 $B$ 减半，激活内存就减半，而在 2 个半批量上累积，有效的一步保持不变。
- **解析的 $\sqrt{K}$ 检查点规则：** 把 $K = 16$ 个块分成 $s = \sqrt{16} = 4$ 块一段，存下的激活从 $16$ 个张量降到 $16/4 + 4 = 8$ 个。
:::

::: {.col .fig .big}
@fig:ch05-bg-sqrt-k-segments
:::
:::
:::

::: {.slide title="把自动的设备放置接进 d2l.Trainer（Wiring Automatic Device Placement Into d2l.Trainer）"}
[感知设备的训练器]{.kicker}

::: {.cols .vc}
::: {.col}
@-gpus-devices-memory-the-trainer-now-with-devices-1
:::

::: {.col .narrow}
- `d2l.Trainer` 在 `prepare_model` 里把模型移到 `self.gpus[0]`，并在 `prepare_batch` 里移动每个小批量；没有图形处理器时退回 CPU。
:::
:::
:::

::: {.slide title="为感知设备的训练器在 CPU 和图形处理器上计时（Timing the Device-Aware Trainer on CPU and GPU）"}
[感知设备的训练器]{.kicker}

@!gpus-devices-memory-the-trainer-now-with-devices-4

- **为何小模型只看到有限的图形处理器加速：** 在宽度 256 的 Fashion-MNIST 多层感知机上，矩阵最大只有 $784 \times 256$，于是数据加载和 Python 启动计算核的延迟占了主导；一旦宽层、卷积和注意力主导计算，图形处理器才给出 $100\times$ 的加速。
:::

::: {.slide title="概念检查：异步队列与激活内存（Concept Check: Asynchronous Queues & Activation Memory）"}
[概念检查]{.kicker}

用下面三种情形检验你对系统的直觉：

1. 一个训练循环在图形处理器上的每个小批量步都执行 `if loss < best_loss: best_loss = loss`。为什么单独这一句 `if` 会伤害图形处理器的利用率，你应当如何改写它？
2. 一个深层 Transformer 叠了 $K = 36$ 个相同的块。在反向这一趟的峰值处，不做检查点（$s = 36$）、每块都做检查点（$s = 1$），以及最优段长 $s = \sqrt{36} = 6$ 时，各持有多少个块输入的激活张量？
3. 当你删掉一个 `2 GiB` 的图形处理器张量时，框架的已分配内存计数器下降 `2 GiB`，但 `nvidia-smi` 毫无变化。为什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **对一个 Python 布尔值求值（`loss < best_loss`）会迫使每一步都做一次 CPU 与图形处理器的同步**，从而排空命令队列。改法：在设备上做 `best_loss = minimum(best_loss, loss)`，每一轮只读回一次。
2. **峰值处存下的块激活（$K/s + s$）：** 不做检查点时持有 $36$ 个；$s = 1$ 时持有 $36/1 + 1 = 37$ 个；最优的 $s = 6$ 只持有 $36/6 + 6 = 12$ 个（减少为 $3\times$）。
3. **缓存分配器把释放掉的块留在预订池里**，供以后的张量使用，而不把它们还给 CUDA 驱动（`nvidia-smi`）。
:::
:::

::: {.slide title="小结：图形处理器、设备与内存预算（Summary: GPUs, Devices, and Memory Budgets）"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **同驻与异步队列：** 在构造优化器之前把模型移到图形处理器上，每个批量只在边界上传输一次，并避免每一步的主机同步停顿。
- **基准测试与内存视图：** 图形处理器计时的前后都要热身并同步；把活着的已分配字节、缓存分配器的池，以及 `nvidia-smi` 区分开。
- **激活检查点：** 按 $s = \sqrt{K}$ 把 $K$ 层分段，激活内存从 $O(K)$ 降到 $O(\sqrt{K})$，计算大约多 $\sim 25\text{--}33\%$。
:::

::: {.col .fig .big}
@fig:ch05-bg-gpu-summary
:::
:::
:::
