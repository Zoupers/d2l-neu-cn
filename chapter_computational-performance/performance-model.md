# 性能模型（The Performance Model）
:label:`sec_perf_model`

到目前为止我们训练过的每一个网络，大部分运算都花在矩阵乘（matrix product）上，而且我们一直默认图形处理器（graphics processing unit, GPU）是在接近峰值速率的地方计算它们。这个假定常常是错的。在跑本书笔记本（notebook）的 RTX 4090 上，两个 $8192 \times 8192$ 矩阵的 bf16 乘积，离 165 TFLOP/s 的硬件峰值只差几个百分点；而一个 $256 \times 256$ 的乘积还到不了峰值的百分之二——同一种运算、同一块芯片，计时也做对了。一个训练（training）步是一长串运算，其中有些很小。当它们大多数只跑到峰值的一小部分时，更快的 GPU 或第二张卡改变不了多少，因为时间花在等待上，而不是花在计算上。

GPU 上的每一次运算都受三种资源之一的限制：运算单元、给它们供数的内存带宽（memory bandwidth），或者从 Python 发出这次运算的固定主机（host）代价。两个在纸面上就能数清的量——这次运算做了多少浮点运算（floating-point operation, FLOP），以及它搬动了多少字节——在前两者之间做判断。再加上一个测得的常数，即发出一次调用的主机时间 $h$，第三项也能预言。本章从头到尾的方法，就是数浮点运算次数（FLOPs）和字节，预言时间，测出来，再解释差别。

```{.python .input #performance-model-the-performance-model}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #performance-model-the-performance-model}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #performance-model-the-performance-model-1}
%%tab pytorch
import os
import re
import time
# Detach PyTorch's profiler from the GPU when a profile ends; without this,
# every kernel launch after the first profile stays about 30% slower
os.environ['TEARDOWN_CUPTI'] = '1'
```

```{.python .input #performance-model-the-performance-model-1}
%%tab jax
import collections
import re
import time
```

:begin_tab:`pytorch`
在 PyTorch 里，我们还把 float32 矩阵乘的精度设成 `'high'`，使 fp32 矩阵乘走 tf32 张量核心（tensor core）：
:end_tab:

:begin_tab:`jax`
JAX 在 NVIDIA GPU 上默认就已经让 fp32 矩阵乘走 tf32 张量核心（tensor core）。
:end_tab:

```{.python .input #performance-model-the-performance-model-2}
%%tab pytorch
# Run fp32 matrix products on the tf32 tensor cores (PyTorch's default is
# full fp32). The bf16 products below are unaffected.
torch.set_float32_matmul_precision('high')
```

## 算术强度与屋顶线（Arithmetic Intensity and the Roofline）
:label:`subsec_perf-counting`

在给任何东西计时之前，我们可以从一次运算的形状预言是哪一种资源在限制它。:numref:`subsec_kv-cache-prefill-decode` 里我们短暂用过这个想法，用来解释为什么预填充（prefill）处理词元（token）比自回归（autoregressive）解码（decoding）快得多；这里把它完整展开。

### 计数浮点运算与字节（Counting FLOPs and Bytes）

每一次张量（tensor）运算都向 GPU 提出两样要求：它做算术，按浮点运算次数来计（一次加法或一次乘法各算一次），并且在 GPU 的主存和它的片上处理器之间搬字节。

GPU 给每一项单独一份预算。RTX 4090 的主存至多送出 $\beta = 1.008 \times 10^{12}$ 字节/秒（约 1 TB/s）。它的峰值运算速率 $P$ 取决于数制和运算单元：张量核心上的 bf16 矩阵乘达到 $P = 165 \times 10^{12}$ FLOP/s，而 tf32 矩阵乘和标准的 fp32 运算，在额定 2.52 GHz 加速时钟（boost clock）下，速率是它的一半（82.6 TFLOP/s）。额定时钟是一个名义值：一张卡会随温度和功耗，快上或慢上几个百分点。因此，测得速率落在 $P$ 两侧大约 5% 以内，我们都当作已经顶到屋顶。

哪一份预算先用完，取决于它们的比，即*算术强度*（arithmetic intensity）

$$
I \;=\; \frac{\textrm{FLOPs performed}}{\textrm{bytes moved}}.
$$

考虑矩阵乘 $\mathbf{X}\mathbf{W}$，其中 $\mathbf{X} \in \mathbb{R}^{B \times D}$，$\mathbf{W} \in \mathbb{R}^{D \times F}$，也就是作用在一批 $B$ 行上的线性层（linear layer）。它做 $2BDF$ 次浮点运算（内积每一项一次乘、一次加），最好的情形是把 $\mathbf{X}$ 和 $\mathbf{W}$ 各读一次、把输出写一次（$BD + DF + BF$ 个数）。每个数占 $b$ 个字节时，它的强度是

$$
\begin{aligned}
\frac{2BDF}{b\,(BD + DF + BF)}
&\;=\; \frac{2}{b}\left(\frac{1}{F} + \frac{1}{B} + \frac{1}{D}\right)^{-1} \\
&\;\approx\; \frac{2B}{b} \quad \textrm{for } B \ll D, F.
\end{aligned}
$$
:eqlabel:`eq_matmul_intensity`

中间那个式子表明，$(B, D, F)$ 里最小的一个支配着强度。当批量大小（batch size）$B$ 远小于这一层的维度时，强度随 $B$ 线性增长，因为从内存取出的每一个权重（weight）都被全部 $B$ 行复用。

对一个宽度 $D = F = 2048$、用 bf16（$b = 2$）的 10 亿参数 GPT，8 条长度为 1,024 个词元的训练小批量（minibatch）有 $B = 8192$ 行，由 :eqref:`eq_matmul_intensity` 得 $I \approx 910$ FLOP/字节（受宽度 $D$ 限制）。单条序列的自回归生成期间，$B = 1$，$I \approx 1$ FLOP/字节。同一层在训练和解码之间，强度相差将近三个数量级。底端是逐元素（elementwise）运算，例如 $y_i = x_i + 1$，每搬动 $2b$ 个字节做 1 次浮点运算（bf16 下 $I = 0.25$ FLOP/字节），与张量有多大无关。

### 屋顶线模型（The Roofline Model）

*屋顶线模型*（roofline model） :cite:`Williams.Waterman.Patterson.2009` 把强度变成吞吐（throughput）的上界：运算跑得不会快过计算屋顶 $P$，也快不过内存按速率 $I\beta$ 供数：

$$
\textrm{performance} \;\leq\; \min(P,\; I \beta).
$$
:eqlabel:`eq_roofline`

在双对数坐标上，这条界是一条倾斜的带宽直线，在*脊点*（ridge point）$I^* = P/\beta$ 处接上平坦的计算屋顶（:numref:`fig_roofline`）。低于 $I^*$ 时，运算是*带宽受限*（bandwidth-bound）的：内存喂不饱运算单元，于是对已经在片上的数据再做运算是免费的。高于 $I^*$ 时，它是*计算受限*（compute-bound）的：运算单元已经饱和，少搬一些字节并不会让它变快。本章里 $\beta$ 一律指主存带宽，也就是动态随机存取内存（dynamic random-access memory, DRAM）的带宽；小到能驻留在 72 MB 片上二级缓存（L2 cache）里的操作数，可以超出这道屋顶。

![RTX 4090 的屋顶线。可达吞吐取二者中较小的一个：计算屋顶 $P$，以及算术强度乘以内存带宽 $\beta$。这些点标出正文中的例子：bf16 下的 $x + 1$、作用在一个词元上的宽度为 2048 的线性层，以及作用在 8,192 个词元的小批量上的同一层。脊点在大约 164 FLOP/字节附近。](../img/mdl-perf-roofline.svg)
:label:`fig_roofline`

### 脊点（The Ridge Point）

对 RTX 4090 上的 bf16 张量核心乘积，脊点是 $I^* = 165.2 / 1.008 \approx 164$ FLOP/字节；对 tf32 乘积（$P = 82.6$ TFLOP/s），则是 $I^* \approx 82$ FLOP/字节。现代数据中心 GPU 的脊点还要更高（大约 280–300 FLOP/字节），因为张量核心的 FLOP/s 增长得比高带宽显存（high-bandwidth memory, HBM）带宽更快。只有大的矩阵乘过得了这些门槛；逐元素运算、归一化（normalization），以及单词元解码，都远远落在脊点之下。

对正方形的 bf16 矩阵乘（$B = D = F = n$），$I = n / 3$，因此屋顶线预言每一个 $n \gtrsim 500$ 的乘积都是计算受限的。要检验这个预言，就得把 GPU 的时间量准。

## 给 GPU 代码计时（Timing GPU Code）
:label:`subsec_perf-measuring`

因为 GPU 的派发（dispatch）是异步（asynchronous）的（:numref:`subsec_async_dispatch`），Python 把计算核（kernel）放进队列就立刻往下走。不同步就在一次计算核调用前后读墙钟（wall clock），量到的是 Python 把工作入队花了多久，而不是 GPU 执行它花了多久。准确的计时要先让设备（device）热身（warm up），在开表和停表之前同步，再对许多次重复取平均，`d2l.Benchmark` 就是这样做的。

### 同步点（Synchronization Points）

Python 只有在向设备索取一个驻留在上面的值时，才会被 GPU 堵住：把张量转成 Python 标量（scalar）或 NumPy 数组、打印它、拿它做分支（`if loss < 0.1:`），或者跑一次输出形状依赖于张量取值的运算（例如布尔掩码（mask）`x[x > 0]`）。

若主机发出一步要花时间 $h$，GPU 执行它要花 $t_\textrm{dev}$，那么不同步的循环把主机派发和设备执行重叠（overlap）起来，而每一步都读一个标量则会把二者串行化，并加上一次设备到主机的往返延迟 $\sigma$：

$$
t_\textrm{once} \;\approx\; \max(h,\, t_\textrm{dev}),
\qquad
t_\textrm{every} \;\lesssim\; h + t_\textrm{dev} + \sigma.
$$

我们比较两个 1,000 步的循环，各自把一个 $1024 \times 1024$ 的矩阵自乘，并在 GPU 上把这个和累加上去：一个每一步都把累计值转成 Python 的 `float`，另一个只在末尾读一次。

```{.python .input #performance-model-measuring-without-lying-2}
%%tab pytorch
x = torch.ones(1024, 1024, device=d2l.try_gpu())
s = torch.zeros((), device=x.device)
s += (x @ x).sum()
float(s)                          # Warm up: load the kernels

torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(1000):
    s += (x @ x).sum()
    total = float(s)              # Reads the value: a barrier every step
read_every = time.perf_counter() - t0

torch.cuda.synchronize()
t0 = time.perf_counter()
for _ in range(1000):
    s += (x @ x).sum()            # Stays on the device: no barrier
total = float(s)                  # One read at the end
read_once = time.perf_counter() - t0
print(f'read every step: {read_every:.3f} s   read once: {read_once:.3f} s')
```

```{.python .input #performance-model-measuring-without-lying-2}
%%tab jax
x = jnp.ones((1024, 1024))
step = jax.jit(lambda s, x: s + (x @ x).sum())
s = step(jnp.zeros(()), x)
float(s)                          # Warm up: compile the step

t0 = time.perf_counter()
for _ in range(1000):
    s = step(s, x)
    total = float(s)              # Reads the value: a barrier every step
read_every = time.perf_counter() - t0

t0 = time.perf_counter()
for _ in range(1000):
    s = step(s, x)                # Stays on the device: no barrier
total = float(s)                  # One read at the end
read_once = time.perf_counter() - t0
print(f'read every step: {read_every:.3f} s   read once: {read_once:.3f} s')
```

:begin_tab:`pytorch`
没有逐步读取时，每一步的三次调用要花大约 40 µs 的主机派发时间（长于大约 26 µs 的 tf32 设备工作），于是 GPU 落在主机后面。每一步都读 `float(s)`，迫使主机和设备轮流来，把循环放慢大约 $1.6\times$。
:end_tab:

:begin_tab:`jax`
没有逐步读取时，每一次经过 jit 的调用要花大约 0.1 ms 的主机派发时间。每一步都读 `float(s)`，会在每一次迭代上加上设备到主机的往返 $\sigma$，使循环慢上三倍不止。
:end_tab:

因此训练循环应当把指标累加在设备上，只在记日志的间隔才读出来。

### 一个基准辅助函数（A Benchmark Helper）

此后我们用 `d2l.Benchmark` 给运算计时：它先跑热身调用，把编译（compilation）和计算核加载的开销吸收掉，再在两道设备屏障（barrier）之间给 `repeats` 次调用计时。作为第一项核对，一次 $4096 \times 4096$ 的 bf16 乘积强度 $I \approx 1365$ FLOP/字节，远高于脊点，因此屋顶线预言 $2 \cdot 4096^3 / P \approx 0.83$ ms。

```{.python .input #performance-model-measuring-without-lying-4}
%%tab pytorch
a = torch.randn(4096, 4096, device=d2l.try_gpu(), dtype=torch.bfloat16)
d2l.Benchmark(lambda: torch.mm(a, a), desc='4096 x 4096 product')
```

```{.python .input #performance-model-measuring-without-lying-4}
%%tab jax
matmul = jax.jit(jnp.dot)
a = jax.random.normal(d2l.get_key(), (4096, 4096), dtype=jnp.bfloat16)
d2l.Benchmark(lambda: matmul(a, a), desc='4096 x 4096 product')
```

测得的时间离 0.83 ms 的预言大约在 10% 以内。

## 三种情形（Three Regimes）
:label:`subsec_perf-regimes`

一个 GPU 程序的墙钟时间分成计算受限的计算核、带宽受限的计算核，以及设备等候主机的那些空闲间隙 :cite:`He.2022`。三个实验把每种情形（regime）隔离开。

### 带宽屋顶与计算屋顶（The Bandwidth Roof and the Compute Roof）
:label:`subsec_perf-roofline-test`

首先，我们把一个有 $B$ 行的激活（activation）矩阵，乘上一个 $d \times d$ 的 bf16 权重矩阵，$d = 16{,}384$（512 MiB）。由 :eqref:`eq_matmul_intensity`，它的强度大约是 $B$，在 $B = 164$ 附近越过脊点。脊点之下，每一次调用都必须把 512 MiB 的权重流过去（按 1.008 TB/s 大约 0.53 ms），与 $B$ 无关；脊点之上，$2Bd^2$ 次浮点运算决定时间，并随 $B$ 线性增长（$B = 256$ 时 0.83 ms，$B = 1024$ 时 3.32 ms）。

```{.python .input #hardware-batched-decoding}
%%tab pytorch
peak_tflops = 165.2    # RTX 4090: dense bf16 on the tensor cores
bandwidth_tbs = 1.008  # RTX 4090: GDDR6X memory
print(f'{torch.cuda.get_device_name()}: ridge point '
      f'{peak_tflops / bandwidth_tbs:.0f} FLOP/byte')
d, b = 16384, 2  # Width and bytes per bf16 number
W = torch.randn(d, d, dtype=torch.bfloat16, device=d2l.try_gpu())  # 0.54 GB
for B in (1, 4, 16, 64, 128, 256, 1024):
    X = torch.randn(B, d, dtype=torch.bfloat16, device=W.device)
    t = d2l.Benchmark(lambda: X @ W).time
    flops, nbytes = 2 * B * d * d, b * (B * d + d * d + B * d)
    t_mem, t_comp = nbytes / bandwidth_tbs / 1e12, flops / peak_tflops / 1e12
    roof = 'memory' if t_mem > t_comp else 'compute'
    print(f'B = {B:4d}: bound {1e3 * max(t_mem, t_comp):4.2f} ms ({roof:7s}), '
          f'measured {1e3 * t:4.2f} ms, {flops / t / 1e12:5.1f} TFLOP/s')
```

```{.python .input #hardware-batched-decoding}
%%tab jax
peak_tflops = 165.2    # RTX 4090: dense bf16 on the tensor cores
bandwidth_tbs = 1.008  # RTX 4090: GDDR6X memory
print(f'{jax.devices()[0].device_kind}: ridge point '
      f'{peak_tflops / bandwidth_tbs:.0f} FLOP/byte')
d, b = 16384, 2  # Width and bytes per bf16 number
W = jax.random.normal(d2l.get_key(), (d, d), dtype=jnp.bfloat16)  # 0.54 GB
for B in (1, 4, 16, 64, 128, 256, 1024):
    X = jax.random.normal(d2l.get_key(), (B, d), dtype=jnp.bfloat16)
    t = d2l.Benchmark(lambda: matmul(X, W)).time
    flops, nbytes = 2 * B * d * d, b * (B * d + d * d + B * d)
    t_mem, t_comp = nbytes / bandwidth_tbs / 1e12, flops / peak_tflops / 1e12
    roof = 'memory' if t_mem > t_comp else 'compute'
    print(f'B = {B:4d}: bound {1e3 * max(t_mem, t_comp):4.2f} ms ({roof:7s}), '
          f'measured {1e3 * t:4.2f} ms, {flops / t / 1e12:5.1f} TFLOP/s')
```

同一份权重矩阵两边的屋顶都够得到：从 $B = 1$ 到 $B = 128$，尽管运算多了 $128\times$，时间仍平在 0.6 ms 附近；从 $B = 256$ 起，它靠近计算屋顶，随 $B$ 线性增长。一次同时服务 1,024 个词元，运算量是服务一个词元的 $1{,}024\times$，时间却不到 $6\times$。

### 逐元素运算（Elementwise Operations）

接下来我们远远留在脊点之下，并改变一个 $8192 \times 8192$ 的 fp32 张量（256 MiB）上每个元素的运算：加法、乘法、正弦和 sigmoid。每一次都读 256 MiB、写 256 MiB（合计 512 MiB，按 1.008 TB/s 是 0.53 ms）。

```{.python .input #performance-model-three-regimes-1}
%%tab pytorch
x = torch.randn(8192, 8192, device=d2l.try_gpu())  # 256 MiB in fp32
for desc, f in [('add', lambda x: x + 1), ('mul', lambda x: x * 1.5),
                ('sin', torch.sin), ('sigmoid', torch.sigmoid)]:
    print(d2l.Benchmark(lambda: f(x), desc=desc))
```

```{.python .input #performance-model-three-regimes-1}
%%tab jax
x = jax.random.normal(d2l.get_key(), (8192, 8192))  # 256 MiB in fp32
for desc, f in [('add', lambda x: x + 1), ('mul', lambda x: x * 1.5),
                ('sin', jnp.sin), ('sigmoid', jax.nn.sigmoid)]:
    f = jax.jit(f)
    print(d2l.Benchmark(lambda: f(x), desc=desc))
```

四者都大约 0.6 ms，有效内存带宽大约 0.9 TB/s：因为时间由访存量（memory traffic）决定，超越函数的运算（`sin`、`sigmoid`）并不比 `x + 1` 更花时间。

在即时执行（eager execution）里，把逐元素运算串起来会把这份访存量叠加上去。下面 GELU 的 tanh 近似（`gelu_ish`）串了 8 个逐元素运算。六个一元运算各自读、写一个张量（12 个张量），两个二元运算（`x + 0.04 * x**3`，以及最后乘上 `0.5 * x`）各自读两个张量、写一个（6 个张量），总共搬动 18 个 256 MiB 的张量，是单次加法字节数的 $9\times$。

```{.python .input #performance-model-three-regimes-2}
%%tab pytorch
def gelu_ish(x):  #@save
    """The tanh approximation of GELU with rounded constants: a chain of
    eight elementwise operations."""
    return 0.5 * x * (1 + torch.tanh(0.8 * (x + 0.04 * x**3)))

print(d2l.Benchmark(lambda: x + 1, desc='1 op'))
print(d2l.Benchmark(lambda: gelu_ish(x), desc='chain'))  # Eager: 8 kernels
```

```{.python .input #performance-model-three-regimes-2}
%%tab jax
def gelu_ish(x):  #@save
    """The tanh approximation of GELU with rounded constants: a chain of
    eight elementwise operations."""
    return 0.5 * x * (1 + jnp.tanh(0.8 * (x + 0.04 * x**3)))

print(d2l.Benchmark(lambda: x + 1, desc='1 op'))
print(d2l.Benchmark(lambda: gelu_ish(x), desc='chain'))  # No jit: 8 kernels
```

正如所料，没有融合的这条链要花 `x + 1` 的 $8\times$ 到 $9\times$ 那么久。*计算核融合*（kernel fusion）（:numref:`sec_compilation`）把这条链并成一个计算核，`x` 只读一次，输出只写一次。

### 各种尺寸上的矩阵乘（Matrix Products across Sizes）
:label:`subsec_perf-sweep`

正方形的 bf16 乘积，是不是 $I = n / 3$ 一在 $n = 500$ 附近越过 164，就到达计算屋顶？让我们把 $n$ 从 256 扫到 8,192。

```{.python .input #performance-model-the-sweep-mapping-our-gpu}
%%tab pytorch
sizes = [256, 512, 1024, 2048, 4096, 8192]
times = []
for n in sizes:
    a = torch.randn(n, n, device=d2l.try_gpu(), dtype=torch.bfloat16)
    times.append(d2l.Benchmark(lambda: torch.mm(a, a), repeats=100).time)
```

```{.python .input #performance-model-the-sweep-mapping-our-gpu}
%%tab jax
sizes = [256, 512, 1024, 2048, 4096, 8192]
times = []
for n in sizes:
    a = jax.random.normal(d2l.get_key(), (n, n), dtype=jnp.bfloat16)
    times.append(d2l.Benchmark(lambda: matmul(a, a), repeats=100).time)
```

我们把达到的 TFLOP/s 对算术强度 $n / 3$ 作图，并画上屋顶线界 :eqref:`eq_roofline`。

```{.python .input #performance-model-matrix-products-across-sizes-1}
%%tab pytorch, jax
measured = [2 * n**3 / t / 1e12 for n, t in zip(sizes, times)]
intensity = [n / 3 for n in sizes]  # FLOP/byte of a square bf16 product
ridge = peak_tflops / bandwidth_tbs
roof_x = [intensity[0], ridge, intensity[-1]]
roof_y = [min(peak_tflops, bandwidth_tbs * i) for i in roof_x]
d2l.plot([roof_x, intensity], [roof_y, measured],
         'arithmetic intensity (FLOP/byte)', 'TFLOP/s',
         legend=['roofline bound', 'measured'],
         xscale='log', yscale='log', fmts=('-', 'o'))
```

把每个矩阵尺寸 `n` 的每次调用延迟 `t`（单位微秒）和吞吐 `tf` 精确印出来，小 $n$ 处那段平坦的时间下限就显出来了：

```{.python .input #performance-model-matrix-products-across-sizes-2}
%%tab pytorch, jax
for n, t, tf in zip(sizes, times, measured):
    print(f'n = {n:4d}: {1e6 * t:7.1f} us per call, {tf:5.1f} TFLOP/s')
```

在 $n = 4096$ 和 $8192$，乘积跑在 165 TFLOP/s 的屋顶上，差距就在时钟上下浮动的那 5% 以内。可是在小尺寸上，这些点远远落在屋顶线之下，并且以双对数斜率 3 往上爬——这是每次调用时间恒定、而工作量按 $n^3$ 缩放的特征。从 $n = 256$ 到 $1024$，工作量增长 $64\times$，每次调用的时间却变了不到 $2\times$。

为了看出这段恒定时间是花在主机上还是设备上，我们把一个 $256 \times 256$ 的乘积和同形状的 `x + 1` 放在一起计时，并用性能分析器（profiler）的辅助函数 `d2l.kernel_times`（我们在下面的 :numref:`subsec_perf-profiler` 里构造它）测量 GPU 自身每次调用有多忙。

```{.python .input #performance-model-matrix-products-across-sizes-3}
%%tab pytorch
a = torch.randn(256, 256, device=d2l.try_gpu(), dtype=torch.bfloat16)
for desc, f in [('256 x 256 product', lambda: torch.mm(a, a)),
                ('x + 1 on 256 x 256', lambda: a + 1)]:
    wall = d2l.Benchmark(f, repeats=100).time
    busy = sum(d2l.kernel_times(f, steps=100).values()) / 1e3  # Seconds
    print(f'{desc:18s}: {1e6 * wall:5.1f} us per call, '
          f'device busy {1e6 * busy:4.1f} us')
```

```{.python .input #performance-model-matrix-products-across-sizes-3}
%%tab jax
add_one = jax.jit(lambda x: x + 1)
a = jax.random.normal(d2l.get_key(), (256, 256), dtype=jnp.bfloat16)
for desc, f in [('256 x 256 product', lambda: matmul(a, a)),
                ('x + 1 on 256 x 256', lambda: add_one(a))]:
    wall = d2l.Benchmark(f, repeats=100).time
    busy = sum(d2l.kernel_times(f, steps=100).values()) / 1e3  # Seconds
    print(f'{desc:18s}: {1e6 * wall:5.1f} us per call, '
          f'device busy {1e6 * busy:4.1f} us')
```

两种情形里，GPU 都只忙几微秒；其余是主机派发时间 $h$（Python、框架（framework）和驱动）。对一次 $256 \times 256$ 的矩阵乘，这次运算最贵的部分是那一行向它要结果的 Python。调用若背靠背地排进队列，主机和设备就重叠，每次调用花 $\max(h, 2n^3/P)$。$n$ 小的时候，设备在主机发出下一次调用之前就做完了，程序落进*开销受限*（overhead-bound）的情形。计算超过派发的那个拐点（knee）位于 $n \approx (hP/2)^{1/3}$。

:begin_tab:`pytorch`
$h \approx 13$ µs 时，拐点在 $n = 1{,}000$ 附近。
:end_tab:

:begin_tab:`jax`
单次运算的派发要 $h \approx 50\text{--}100$ µs（一个经过 jit 的整个训练步只付一次），因此拐点在 $n = 1{,}600\text{--}2{,}000$ 附近。
:end_tab:

把这三道下限合在一起，就得到单次被派发的运算的基本时间界：

$$
t \;\gtrsim\; \max\left(h,\; \frac{\textrm{FLOPs}}{P},\;
\frac{\textrm{bytes}}{\beta}\right).
$$
:eqlabel:`eq_perf-time`

$h = 10$ µs 时，任何浮点运算次数少于 $hP \approx 1.6 \times 10^9$、搬动字节少于 $h\beta \approx 10$ MB 的运算，花掉的就是它那一次启动（launch）本身的时间。而且拐点 $n \approx (hP/2)^{1/3}$ 随 $P$ 增长：更快的 GPU 需要更大的运算，才不至于落到开销受限。

### 诊断与改法（Diagnosis and Fixes）

在完整的一步训练里，三种情形混在一起，占主导的那一份就给这一步的情形命名（:numref:`fig_regimes`）。:numref:`tab_perf_regimes` 汇总了每种情形的症状和标准改法。

![三种情形的示意。一步的时间是花在计算受限的计算核、带宽受限的计算核，还是设备等候主机的空闲间隙，决定了该用哪一种改法；每一根柱子标出一种典型的改法。](../img/mdl-perf-regimes.svg)
:label:`fig_regimes`

:三种情形的症状与标准改法。
:label:`tab_perf_regimes`

| 情形 | 症状 | 标准改法 |
|---|---|---|
| 计算受限 | 设备忙碌；强度在脊点之上；时间随浮点运算次数增长 | 更少的运算；张量核心更快的数制；更多的设备 |
| 带宽受限 | 设备忙碌；强度在脊点之下；时间随搬动的字节增长 | 更大的批量，从而提高乘积的强度；更窄的数制；融合；用重计算（recomputation）代替存储；在片上复用数据的算法 |
| 开销受限 | 计算核之间设备空闲；每次调用的时间与尺寸无关 | 更大的批量，从而每个样例的调用更少；把整个程序捕获下来，不经过 Python 重放 |

## 剖析一个训练步（Profiling a Training Step）
:label:`subsec_perf-profiler`

*性能分析器*记下每一个 GPU 计算核的时长，于是我们可以把设备忙碌的时间与墙钟时间比较，并按计算核的类型拆开设备时间。剖析之前，让我们预言一个多层感知机（multilayer perceptron, MLP）（$4096 \to 4096 \to 4096 \to 10$）在 1,024 个样例的小批量上、用 fp32、矩阵乘走 tf32（$P = 82.6$ TFLOP/s）做一步随机梯度下降（stochastic gradient descent, SGD）要多久。

### 预言这一步（Predicting the Step）

两个 $4096 \times 4096$ 的层，每一个前向（forward）乘积做 $2 \cdot 1024 \cdot 4096^2 \approx 3.44 \times 10^{10}$ 次浮点运算。一个训练步要跑五个这样的乘积（两个前向、两个权重梯度，以及第二个隐藏层（hidden layer）的一个输入梯度）。在 $I \approx 340$ FLOP/字节（高于 tf32 的脊点 82）时，每个乘积花 $3.44 \times 10^{10} / (82.6 \times 10^{12}) \approx 0.42$ ms。SGD 更新读入 $33.6$M 个 fp32 权重中的每一个及其梯度，并写下新的权重（$12 \times 33.6 \times 10^6 \approx 0.40$ GB），按 1 TB/s 大约 0.40 ms。略去很小的最后一层和修正线性单元（rectified linear unit, ReLU），这一步应当花

$$
5 \times 0.42 \textrm{ ms} + 0.40 \textrm{ ms} \;\approx\; 2.5 \textrm{ ms}.
$$

```{.python .input #performance-model-profiling-a-training-step-1}
%%tab pytorch
net = nn.Sequential(nn.Linear(4096, 4096), nn.ReLU(),
                    nn.Linear(4096, 4096), nn.ReLU(),
                    nn.Linear(4096, 10)).to(d2l.try_gpu())
X = torch.randn(1024, 4096, device=d2l.try_gpu())
opt = torch.optim.SGD(net.parameters(), lr=0.01)

def step():
    opt.zero_grad()
    net(X).mean().backward()
    opt.step()

wall = d2l.Benchmark(step).time
```

```{.python .input #performance-model-profiling-a-training-step-1}
%%tab jax
def mlp(params, X):
    for W, b in params[:-1]:
        X = jax.nn.relu(X @ W + b)
    W, b = params[-1]
    return X @ W + b

@jax.jit
def step(params, X):
    grads = jax.grad(lambda p: mlp(p, X).mean())(params)
    return jax.tree.map(lambda p, g: p - 0.01 * g, params, grads)

widths = [4096, 4096, 4096, 10]
params = [(jax.random.normal(d2l.get_key(), (m, n)) / m**0.5, jnp.zeros(n))
          for m, n in zip(widths[:-1], widths[1:])]
X = jax.random.normal(d2l.get_key(), (1024, 4096))
wall = d2l.Benchmark(lambda: step(params, X)).time
```

`kernel_times` 在框架的性能分析器下把函数跑 `steps` 次，并对每一个启动了的计算核，返回每次调用的平均设备毫秒数。

```{.python .input #performance-model-the-profiler}
%%tab pytorch
def kernel_times(f, steps=10):  #@save
    """Device milliseconds per call of f, for every kernel that f runs."""
    with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CUDA],
            acc_events=True) as prof:
        for _ in range(steps):
            f()
        torch.cuda.synchronize()
    return {e.key: e.device_time_total / 1e3 / steps
            for e in prof.key_averages()
            if e.device_type == torch.autograd.DeviceType.CUDA}
```

```{.python .input #performance-model-the-profiler}
%%tab jax
#@save
import glob
import tempfile

def kernel_times(f, steps=10):  #@save
    """Device milliseconds per call of f, for every kernel that f runs."""
    kernels = collections.Counter()
    with tempfile.TemporaryDirectory() as trace_dir:  # Removed afterwards
        with jax.profiler.trace(trace_dir):
            for _ in range(steps):
                out = f()
            jax.block_until_ready(out)
        xspace = glob.glob(f'{trace_dir}/**/*.xplane.pb', recursive=True)[0]
        gpu = jax.profiler.ProfileData.from_file(
            xspace).find_plane_with_name('/device:GPU:0')
        for line in gpu.lines:
            if line.name.startswith('Stream'):  # One line per CUDA stream
                for e in line.events:
                    kernels[e.name] += e.duration_ns / 1e6 / steps
    return kernels
```

框架的性能分析器也可以导出一条时间线轨迹，在
<https://ui.perfetto.dev> 查看。

:begin_tab:`pytorch`
`prof.export_chrome_trace` 写出 `kernel_times` 里那次剖析的轨迹。
:end_tab:

:begin_tab:`jax`
`jax.profiler.trace` 把轨迹写进它的轨迹目录。
:end_tab:

### 读剖析结果（Reading the Profile）

`show_profile` 把设备忙碌时间与一步的墙钟时间比较，算出花在矩阵乘计算核上的份额，并列出最花时间的那些计算核。

```{.python .input #performance-model-reading-the-profile-1}
%%tab pytorch, jax
PRODUCT_KERNELS = 'gemm|xmma|cutlass|matmul|sdpa'  #@save
# Kernel names that mark a matrix product: cuBLAS and CUTLASS kernels (gemm,
# xmma, cutlass, which also names PyTorch's fused attention), XLA's fused
# products (gemm_fusion_dot), and matmul or sdpa kernels

def show_profile(kernels, step_ms, rows=6):  #@save
    """Busy device time against the wall-clock time step_ms of a step, the
    share of the matrix products, and the kernels with the most time."""
    busy = sum(kernels.values())
    products = sum(ms for name, ms in kernels.items()
                   if re.search(PRODUCT_KERNELS, name, re.I))
    print(f'wall clock {step_ms:.2f} ms per step, device busy {busy:.2f} ms '
          f'({busy / step_ms:.0%}), matrix products {products / busy:.0%}')
    for name, ms in sorted(kernels.items(), key=lambda kv: -kv[1])[:rows]:
        name = re.sub(r'^void |\(anonymous namespace\)::|\w+::|\(.*', '', name)
        print(f'{ms:6.2f} ms {ms / busy:4.0%}  {name[:52]}')
```

现在把 `show_profile` 用到这个三层 MLP 步的计算核计时（`kernel_times(step)`）上，并把设备忙碌时间与测得的墙钟时长 `1000 * wall` 比较：

```{.python .input #performance-model-profiling-a-training-step-2}
%%tab pytorch
show_profile(kernel_times(step), 1000 * wall)
```

```{.python .input #performance-model-profiling-a-training-step-2}
%%tab jax
show_profile(kernel_times(lambda: step(params, X)), 1000 * wall)
```

测得的一步离预言的 2.5 ms 大约在 10% 以内，GPU 几乎在整个一步里都忙着。矩阵乘（*gemm* 计算核）占了设备时间的四分之三以上。

:begin_tab:`pytorch`
三行 `gemm` 把五个大矩阵乘合在一起，`multi_tensor_apply_kernel` 则是预言里 0.4 ms 的那次成批 SGD 更新。

注意，没有融合的优化器（optimizer）更新花的时间是固定的，与批量大小无关：批量大小为 128 时，五个乘积各自缩到大约 0.07 ms（它们变成带宽受限），于是 0.4 ms 的更新比五个乘积加起来还大。
:end_tab:

:begin_tab:`jax`
XLA 把 SGD 更新直接融进权重梯度的乘积（`gemm_fusion_dot`），在写下更新后的权重之前先减去缩放后的梯度，于是梯度不再单独往返内存一趟。
:end_tab:

## 小结

一次 GPU 运算的界是 $t \gtrsim \max(h,\, \textrm{FLOPs}/P,\, \textrm{bytes}/\beta)$，其中 $h$ 是主机派发开销，$P$ 是峰值运算吞吐，$\beta$ 是内存带宽。算术强度 $I = \textrm{FLOPs}/\textrm{bytes}$ 比较后两项：低于脊点 $I^* = P/\beta$（RTX 4090 上 bf16 大约 164 FLOP/字节），运算是带宽受限的；高于脊点，则是计算受限的。对线性层，强度随批量大小缩放，从单词元解码时的大约 1 FLOP/字节，到训练时的数百 FLOP/字节。准确的基准测试要求在循环之外做设备同步，并先跑热身（`d2l.Benchmark`），而 `d2l.kernel_times` 和 `d2l.show_profile` 则逐个计算核去核对纸面预言。

## 练习

1. **最小的那一维。** :eqref:`eq_matmul_intensity` 里乘积 $\mathbf{X}\mathbf{W}$ 的强度，在用上 $B \ll D, F$ 这个近似之前的精确表达式，对一切形状都成立。令 $m = \min(B, D, F)$。
    1. 证明强度落在 $2m/(3b)$ 与 $2m/b$ 之间。由此得出：在 bf16 下，脊点为 164 FLOP/字节的 GPU 上，屋顶线模型里任何一个有维度低于 164 的矩阵乘都是带宽受限的。
    1. 把这个界用到三个 bf16 乘积上：:numref:`subsec_perf-profiler` 里那个 MLP 的最后一层（批量 4,096 上的 $4096 \to 10$）；一个注意力头（attention head）的注意力（attention）得分 $\mathbf{Q}\mathbf{K}^\top$，其中 $\mathbf{Q}, \mathbf{K} \in \mathbb{R}^{T \times 64}$；以及一批 128 张 $32 \times 32$ 像素的图像上、从 64 个通道（channel）到 64 个通道的一乘一卷积（1×1 convolution）（:numref:`subsec_1x1`）。每一个要达到脊点，哪些维度必须变大？
    1. 多头注意力（multi-head attention）层用一个成批的计算核算出它全部头的得分。把头做成批量，会不会改变得分的强度？

2. [code] **批量大小与脊点。** 考虑 bf16 下的乘积 $\mathbf{X}\mathbf{W}$，$\mathbf{X} \in \mathbb{R}^{B \times 8192}$，$\mathbf{W} \in \mathbb{R}^{8192 \times 8192}$。
    1. 用 :eqref:`eq_matmul_intensity` 里的精确表达式，求出这个乘积达到你这块 GPU 的脊点时的批量大小，并把它和小 $B$ 的近似比较。
    1. 由 :eqref:`eq_perf-time` 预言 $B = 1$ 和 $B = 64$ 条并发解码序列时这个乘积的时间，用 `d2l.Benchmark` 把两者都测出来，并确定到多大的批量为止，多服务一些序列几乎不增加每一步的时间。

:begin_tab:`pytorch`
3. [code] **隐藏的屏障。** 下面每一行在训练循环的每一步跑一次，其中 `x` 和 `g` 是 GPU 张量，`c` 是一个 Python 浮点数：`x[x > 0].sum()`、`print(x.shape)`、`x.argmax()`、`if g.norm() > c: g *= c / g.norm()`，以及 `x * torch.tensor(0.5, device=x.device)`。
    1. 判断哪些行会让主机等待设备，并逐一说明理由。
    1. 改写每一行会同步的代码，使它算出同一个结果，却没有主机屏障。
    1. 用 `torch.cuda.set_sync_debug_mode('warn')` 核对你的答案。
:end_tab:

:begin_tab:`jax`
3. [code] **隐藏的屏障。** 下面每一行在训练循环的每一步跑一次，其中 `x` 和 `g` 是 GPU 数组，`c` 是一个 Python 浮点数：`x[x > 0].sum()`、`print(x.shape)`、`jnp.argmax(x)`、`if jnp.linalg.norm(g) > c: g = g * c / jnp.linalg.norm(g)`，以及 `x * jnp.asarray(0.5)`。
    1. 判断哪些行会让主机等待设备，并逐一说明理由。
    1. 改写每一行会同步的代码，使它算出同一个结果，却没有主机屏障。
    1. 在 `with jax.transfer_guard_device_to_host('disallow'):` 里面核对你的答案。
:end_tab:

4. **从计时做诊断。** 设 `d2l.Benchmark` 报告 RTX 4090 上四次 bf16 运算每次调用的时间如下（$P = 165$ TFLOP/s，$\beta = 1.008$ TB/s）：运算 A 把两个 $8192 \times 8192$ 矩阵相乘，用了 7.4 ms；运算 B 对一个 $8192 \times 8192$ 矩阵做按行的 softmax，用了 0.30 ms（每个元素大约 5 次浮点运算，一次读、一次写）；运算 C 把两个 $256 \times 256$ 矩阵相乘，用了 10 µs；运算 D 把两个 $1536 \times 1536$ 矩阵相乘，用了 0.10 ms。
    1. 对每一次运算，计算它的算术强度，以及它达到的 $P$ 和 $\beta$ 各占多少比例。按强度相对脊点的位置，以及它靠近的那道屋顶，给每一次运算分类。两种分类在哪里不一致？
    1. 对哪一道屋顶都不算靠近的运算，区分主机派发延迟 $h$，和线程块（thread block）瓦片（tile）不足以占满全部流式多处理器（streaming multiprocessor）这两种情形，并说明性能分析器的时间线对每一种会显示什么。

5. [code] **派发的流水线模型。** ● 用三段时长刻画一次 GPU 调用：主机入队时间 $h$、设备执行时间 $t_\textrm{dev}$，以及最后一道屏障的延迟 $\sigma$。
    1. 证明背靠背入队的 $R$ 次调用、后面再跟一道屏障，花的时间是 $R \max(h, t_\textrm{dev}) + \min(h, t_\textrm{dev}) + \sigma$。当 $t_\textrm{dev} < h$ 时，`d2l.Benchmark` 报告的是什么？
    1. 对 :numref:`subsec_perf-measuring` 里的循环，用 $h$、$t_\textrm{dev}$ 和 $\sigma$ 导出逐步读取的循环时间与只读一次的循环时间之比。
    1. 对矩阵边长 $256, 512, 1024, 2048, 4096$ 把两个循环都跑一遍，估计 $h$、$\sigma$ 和 $t_\textrm{dev}$，并确定每一步的设备时间高过多少之后，每一步读一个标量所增加的代价就不到 10%。

6. [code] **瓦片与波次。** ● 一块 GPU 由 $n_\textrm{SM}$ 个流式多处理器组成（RTX 4090 上 $n_\textrm{SM} = 128$）。设一个矩阵乘计算核把 $n \times n$ 的输出划分成 $128 \times 128$ 的瓦片，每个流式多处理器一次算一块瓦片，速率是 $P / n_\textrm{SM}$，瓦片以至多 $n_\textrm{SM}$ 为一波（wave）来跑。
    1. 导出这个模型所允许的峰值吞吐比例，把它写成 $n$ 和 $n_\textrm{SM}$ 的函数，并与你在 :numref:`subsec_perf-sweep` 里的扫描测量比较。
    1. 预言并测量 $n = 2048, 2176, 2304, 2432, 2560$（连续的 128 的倍数）时占峰值的比例，并解释测量在哪里偏离这个简单的波次模型。
    1. 描述一个计算核把 $n = 512$ 的乘积拆成更多工作项、从而使全部流式多处理器都参加的两种办法，并说明每一种添上的开销。

[讨论](https://d2l.discourse.group/t/36787)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §13.1]{.kicker}

屋顶线模型：计算、带宽与开销三种情形（The Roofline Model: Compute, Bandwidth, and Overhead Regimes）<br>**算术强度 · 屋顶线下界 · 脊点 · 异步计时 · 计算核剖析**
:::
:::

::: {.slide title="矩阵乘为什么会跑在峰值的 2% 或 100%（Why Do Matrix Products Run at 2% or 100% of Peak?）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **大的正方形乘积（$8192 \times 8192$）：** 维持在 RTX 4090 的 $165.2\text{ TFLOP/s}$ `bfloat16` 峰值的将近 $100\%$。
- **小的正方形乘积（$256 \times 256$）：** 还不到峰值的 $2\%$——同一种基本运算，利用率低了 $50\times$ 以上。
- **为何要紧：** 更快的 GPU 或第二张卡只有在我们知道是**运算（$P$）**、**内存带宽（$\beta$）**还是**主机派发（$h$）**拖住这一步时才有用。
:::

::: {.col .fig .big}
@fig:ch13-perf-matmul-utilization
:::
:::
:::

::: {.slide title="计数浮点运算、字节与算术强度（Counting FLOPs, Bytes, and Arithmetic Intensity）"}
[算术强度]{.kicker}

::: {.cols .vc}
::: {.col}
$$I \;=\; \frac{\textrm{FLOPs performed}}{\textrm{bytes moved (DRAM $\leftrightarrow$ on-chip)}}$$

- **硬件上的差距：** 从 DRAM 搬动 $1\text{ B}$ 要花 $1/\beta \approx 1\text{ ps}$，而张量核心在那一皮秒里能做 $P/\beta \approx 164\text{ FLOPs}$。
- **逐元素基准（$y_i = x_i + 1$）：** 每个元素做 $1\text{ FLOP}$，`bf16` 下读 $2\text{ B}$、写 $2\text{ B}$，于是无论尺寸多大，$I = 0.25\text{ FLOP/B}$。
:::

::: {.col .fig}
@fig:ch13-perf-arithmetic-intensity
:::
:::
:::

::: {.slide title="线性层矩阵乘的算术强度（Arithmetic Intensity of a Linear Layer Matmul）"}
[矩阵乘]{.kicker}

::: {.cols .vc}
::: {.col}
$$I \;=\; \frac{2}{b}\left(\frac{1}{F} + \frac{1}{B} + \frac{1}{D}\right)^{-1} \;\approx\; \frac{2B}{b}$$

- **最小的那一维说了算：** 批量词元数 $B$、输入宽度 $D$、输出宽度 $F$ 里哪一个最小，就卡住数据复用。
- **权重在批量上的复用：** 当 $B \ll D, F$ 时，取出 $\mathbf{W}$（$bDF$ 字节）主导 DRAM 的访存量，每一个权重都被全部 $B$ 行复用。
:::

::: {.col .fig}
@fig:ch13-perf-linear-reuse
:::
:::
:::

::: {.slide title="GPT 的一层，强度相差 1,000 倍（One GPT Layer Spans a Factor of 1,000 in Intensity）"}
[训练与解码]{.kicker}

::: {.cols .vc}
::: {.col}
- **单词元解码（$B = 1$）：** 为了只用一次，把 $8.4\text{ MB}$ 的权重流过去（$I \approx 1.0\text{ FLOP/B}$，深深地带宽受限）。
- **成批解码（$B = 64$）：** 权重在 $64$ 条流上复用（$I \approx 60\text{ FLOP/B}$），步时间不变，吞吐提高约 $60\times$。
- **训练（$B = 8{,}192$）：** 层宽 $D = 2048$ 变成最小的那一维（$I \approx 910 \gg I^* = 164$），张量核心饱和。
:::

::: {.col .fig .big}
@fig:ch13-perf-gpt-intensity-ladder
:::
:::
:::

::: {.slide title="屋顶线下界与脊点（The Roofline Bound and the Ridge Point）"}
[屋顶线模型]{.kicker}

::: {.cols .vc}
::: {.col}
- 算术强度为 $I$ 的运算，跑得不会快过内存送出操作数的速度（$I\beta$），也快不过运算单元做算术的速度（$P$）：
  $$\textrm{Throughput} \;\leq\; \min(P,\; I \beta)$$
- **脊点之下（$I < I^*$）：** 计算核是**带宽受限**的；运算单元在等 DRAM，因此把额外的算术融到已经装进寄存器的数据上，几乎是免费的。
- **脊点之上（$I > I^*$）：** 计算核是**计算受限**的；运算单元已经饱和，只有更快的数制或更少的浮点运算才有用。
:::

::: {.col .fig}
![](../img/mdl-perf-roofline.svg){width=100%}
:::
:::
:::

::: {.slide title="RTX 4090 上的脊点：bf16 下 164 FLOP/字节（Ridge Point on the RTX 4090: 164 FLOP/Byte in bf16）"}
[硬件门槛]{.kicker}

**脊点** $I^* = P/\beta$ 是达到峰值运算吞吐所需要的最低算术强度：

$$I^*_{\textrm{bf16}} \;=\; \frac{165.2\textrm{ TFLOP/s}}{1.008\textrm{ TB/s}} \;\approx\; 164\textrm{ FLOP/byte}, \qquad I^*_{\textrm{tf32}} \;=\; \frac{82.6\textrm{ TFLOP/s}}{1.008\textrm{ TB/s}} \;\approx\; 82\textrm{ FLOP/byte}$$

- **数据中心加速器的脊点还要更高：** 在 H100 上（$P = 989\text{ TFLOP/s}$，$\beta = 3.35\text{ TB/s}$），$I^* \approx 295\text{ FLOP/byte}$，因为张量核心的 FLOP/s 比高带宽显存带宽涨得更快。
- **正方形矩阵乘（`bf16` 下 $B = D = F = n$）：** 由于 $I = \frac{2n^3}{2(3n^2)} = \frac{n}{3}$，屋顶线模型预言，正方形乘积一旦 $n \gtrsim 3 I^* \approx 500$ 就变成计算受限。
- **缓存上的保留：** 这里的 $\beta$ 是片外 DRAM 带宽；小到能留在 $72\text{ MB}$ 片上二级缓存里的操作数，可以超出 DRAM 的带宽屋顶。
:::

::: {.slide title="异步派发与 GPU 计时的陷阱（Asynchronous Dispatch and the GPU Timing Trap）"}
[准确的基准测试]{.kicker}

![](../img/mdl-perf-async-timeline.svg){width=80%}

- **异步执行：** Python 把计算核的描述符放进 GPU 驱动的队列，就立刻走到下一条 Python 语句，GPU 在后面干活。
- **朴素的计时器为何会说谎：** 在一次没有同步的计算核调用前后开关 `time.perf_counter()`，量到的只是 CPU 的入队时间 $h$（约 $10\,\mu\text{s}$），不是 GPU 的执行时间 $t_{\textrm{dev}}$。
:::

::: {.slide title="隐藏的主机–设备屏障把执行串行化（Hidden Host-Device Barriers Serialize Execution）"}
[同步隐患]{.kicker}

当 Python 向 GPU 索取一个驻留在上面的张量值时，主机会堵住，直到队列里的计算核全部做完，并加上一次设备到主机的传输延迟 $\sigma$，主机与设备的重叠也就没了：

$$t_{\textrm{once}} \;\approx\; \max(h,\, t_{\textrm{dev}}), \qquad t_{\textrm{every}} \;\lesssim\; h + t_{\textrm{dev}} + \sigma$$

@!performance-model-measuring-without-lying-2

::: {.d2l-note .warn}
**训练循环里的隐藏屏障：** `float(loss)`、`loss.item()`、`print(x)`、主机上的分支 `if loss < 0.1:`，以及依赖于数据的形状（`x[x > 0]`）。指标一律累加在 GPU 上，只在记日志的间隔同步。
:::
:::

::: {.slide title="用热身和屏障把基准测对（Benchmarking Properly with Warm-Up and Barriers）"}
[基准测试的规矩]{.kicker}

::: {.cols .vc}
::: {.col}
- `d2l.Benchmark` 先跑**热身迭代**，把 JIT 编译、cuBLAS 句柄的创建和计算核加载吸收掉。
- 然后它在 `repeats` 次调用的开表之前和停表之前，各放一道显式的**设备屏障**。
- **核对（$4096 \times 4096$ 的 `bf16` 矩阵乘）：** 强度 $I = 4096/3 \approx 1365 \gg 164$，因此屋顶线预言 $2 \cdot 4096^3 / P \approx 0.83\text{ ms}$，与测量相差在约 $10\%$ 以内。
:::

::: {.col .fig}

```{.python #performance-model-benchmark-rules}
for _ in range(warmup):       # load kernels, compile
    f()
wait_for_device()
t0 = time.perf_counter()
for _ in range(repeats):
    f()
wait_for_device()
seconds_per_call = (time.perf_counter() - t0) / repeats
```

@!performance-model-measuring-without-lying-4
:::
:::
:::

::: {.slide title="越过脊点：一份矩阵够到两边的屋顶（Crossing the Ridge: One Matrix Reaches Both Roofs）"}
[带宽屋顶与计算屋顶]{.kicker}

把 $B$ 行激活乘上一个 $16384 \times 16384$ 的 `bfloat16` 权重矩阵（$512\text{ MiB}$），强度 $I \approx B$，在 $B = 128$ 与 $B = 256$ 之间越过脊点 $I^* = 164$：

@!hardware-batched-decoding

::: {.d2l-note}
从 $B = 1$ 到 $B = 128$，尽管运算多了 $128\times$，执行时间仍平在 $0.6\text{ ms}$ 附近（按约 $0.9\text{ TB/s}$ 把 $512\text{ MiB}$ 流过去的时间）；过了 $B = 256$，时间沿计算屋顶随 $B$ 线性增长。
:::
:::

::: {.slide title="逐元素计算核跑在带宽屋顶上（Elementwise Kernels Run at the Bandwidth Roof）"}
[带宽受限的情形]{.kicker}

在一个 $8192 \times 8192$ 的 `float32` 矩阵（$256\text{ MiB}$）上，一元运算（`x + 1`、`x * 1.5`、`sin(x)`、`sigmoid(x)`）各自读 $256\text{ MiB}$、写 $256\text{ MiB}$（合计 $512\text{ MiB}$，按 $1.008\text{ TB/s}$ 是 $0.53\text{ ms}$）：

@!performance-model-three-regimes-1

- **带宽屋顶之下，算术是免费的：** 因为 $I \le 1 \ll 82\text{ FLOP/byte}$，超越函数（`sin`、`sigmoid`）和简单的加法花的是同一个约 $0.6\text{ ms}$（约 $0.9\text{ TB/s}$）。
:::

::: {.slide title="即时执行的逐元素链把访存量成倍放大（Eager Elementwise Chains Multiply Memory Traffic）"}
[未融合的链]{.kicker}

在即时执行里，GELU 近似 `gelu_ish` 的 8 个运算各自启动一个计算核，从 DRAM 读入输入，再把输出写回 DRAM：

```{.python #performance-model-gelu-chain}
0.5 * x * (1 + tanh(0.8 * (x + 0.04 * x**3)))   # 6 unary + 2 binary = 8 ops
```

@!performance-model-three-regimes-2

::: {.d2l-note}
六个一元运算搬动 $6 \times 2 = 12$ 个张量，两个二元运算搬动 $2 \times 3 = 6$ 个张量（$18$ 次数组搬运，而 `x + 1` 只有 $2$ 次），于是这条即时执行的链**慢 $8\text{--}9\times$**，直到编译器（compiler）把它融成一个计算核（§{sec_compilation}）。
:::
:::

::: {.slide title="小的矩阵乘远远落在屋顶线之下（Small Matrix Products Fall Far Below the Roofline）"}
[尺寸扫描]{.kicker}

::: {.cols .vc}
::: {.col}
- 把正方形 `bfloat16` 乘积从 $n = 256$ 扫到 $8192$，是在检验计算饱和是不是从纸面上的门槛 $n \approx 500$（$I = n/3 = 164$）就开始。
- 在 $n = 4096$ 和 $8192$，测得的吞吐接近 $165\text{ TFLOP/s}$ 的屋顶。
- 可是 $n$ 小的时候，吞吐远远落在屋顶线之下，并且以**双对数斜率 $3$**往上爬——这是每次调用时间恒定、而浮点运算按 $2n^3$ 缩放的特征。
:::

::: {.col .fig}
@!performance-model-matrix-products-across-sizes-1
:::
:::
:::

::: {.slide title="主机派发延迟主导小运算（Host Dispatch Latency Dominates Small Operations）"}
[开销受限的情形]{.kicker}

把每次调用的墙钟时间（`d2l.Benchmark`）和 GPU 计算核真正的执行时间（`d2l.kernel_times`）放在一个 $256 \times 256$ 的 `bfloat16` 张量上比较，这段恒定时间花在哪里就露出来了：

@!performance-model-matrix-products-across-sizes-3

::: {.d2l-note}
GPU 做完哪一种运算都只要 $1\text{--}4\,\mu\text{s}$；剩下的 $10\text{--}100\,\mu\text{s}$ 是**主机派发延迟 $h$**（Python 解释器、框架的派发器，以及 CUDA 驱动的启动）。对一次 $256 \times 256$ 的乘积，最贵的部分是那一行向它要结果的 Python。
:::
:::

::: {.slide title="三层时间下界与交叉拐点（The Three-Floor Time Bound and Crossover Knee）" only="pytorch"}
[统一的时间模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$t \;\gtrsim\; \max\!\left(h,\; \frac{\textrm{FLOPs}}{P},\; \frac{\textrm{bytes}}{\beta}\right)$$

- **占主导的那一层下限给情形命名：** 开销受限（$h$）、计算受限（$\textrm{FLOPs}/P$），或带宽受限（$\textrm{bytes}/\beta$）。
- **开销拐点（$n^* \approx (hP/2)^{1/3}$）：** 正方形矩阵乘的计算在 $n^* \approx 1{,}000$ 处超过主机启动（每次运算 $h \approx 13\,\mu\text{s}$）。
- **更快的 GPU 需要更宽的矩阵：** 快 $14\times$ 的 GPU 把 $n^*$ 提高 $14^{1/3} \approx 2.4\times$。
:::

::: {.col .fig}
@fig:ch13-perf-overhead-knee@pytorch
:::
:::
:::

::: {.slide title="三层时间下界与交叉拐点（The Three-Floor Time Bound and Crossover Knee）" only="jax"}
[统一的时间模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$t \;\gtrsim\; \max\!\left(h,\; \frac{\textrm{FLOPs}}{P},\; \frac{\textrm{bytes}}{\beta}\right)$$

- **占主导的那一层下限给情形命名：** 开销受限（$h$）、计算受限（$\textrm{FLOPs}/P$），或带宽受限（$\textrm{bytes}/\beta$）。
- **开销拐点（$n^* \approx (hP/2)^{1/3}$）：** 对单次运算的派发，正方形矩阵乘的计算在 $n^* \approx 1{,}800$ 处超过主机启动（$h \approx 70\,\mu\text{s}$）。
- **更快的 GPU 需要更宽的矩阵：** 快 $14\times$ 的 GPU 把 $n^*$ 提高 $14^{1/3} \approx 2.4\times$。
:::

::: {.col .fig}
@fig:ch13-perf-overhead-knee@jax
:::
:::
:::

::: {.slide title="诊断并改掉三种性能情形（Diagnosing and Fixing the Three Performance Regimes）"}
[诊断与改法]{.kicker}

![](../img/mdl-perf-regimes.svg){width=68%}

| 情形 | 性能分析器与计时上的症状 | 标准的系统改法 |
| :--- | :--- | :--- |
| **计算受限** | GPU 忙碌约 $100\%$；$I > I^*$；时间 $\propto \textrm{FLOPs}$ | 更窄的精度（`bf16`/`fp8`）、更少的浮点运算、更多的 GPU |
| **带宽受限** | GPU 忙碌约 $100\%$；$I < I^*$；时间 $\propto \textrm{bytes}$ | 算子融合、更大的批量 $B$、更窄的类型、片上分块 |
| **开销受限** | 计算核之间 GPU 空闲；时间约等于 $h$，与尺寸无关 | 把整步编译掉、CUDA 图重放、更大的批量 |
:::

::: {.slide title="预言并剖析完整的一步 MLP 训练（Predicting and Profiling a Complete MLP Training Step）"}
[一步的账]{.kicker}

考虑一个 3 层 MLP（$4096 \to 4096 \to 4096 \to 10$）在批量 $B = 1024$ 上、用 `float32`、走 `tf32` 张量核心（$P = 82.6\text{ TFLOP/s}$，$I^* = 82\text{ FLOP/byte}$）的一步 SGD：

- **纸面预言（$2.5\text{ ms}$）：** 五个大的 $1024 \times 4096 \times 4096$ 矩阵乘（2 个前向、2 个权重梯度、1 个输入梯度）在 $I \approx 340 > 82$ 时花 $5 \times \frac{2 \cdot 1024 \cdot 4096^2}{82.6 \times 10^{12}} = 5 \times 0.42 = 2.1\text{ ms}$，再加上 SGD 更新里把 $12\text{ B} \times 33.6\text{M} = 0.40\text{ GB}$ 流过去的 $0.40\text{ ms}$。

@!performance-model-profiling-a-training-step-2

::: {.d2l-note}
剖析结果和我们 $2.5\text{ ms}$ 的纸面预言相差在 $10\%$ 以内：GPU 在这一步里将近 $100\%$ 的时间都忙着，`gemm` 计算核占了设备时间的 $75\%$ 以上。
:::
:::

::: {.slide title="概念检查：屋顶线下界与开销拐点（Concept Check: Roofline Bounds and Overhead Knees）"}
[检查你的理解]{.kicker}

在 RTX 4090 上（`bfloat16` 峰值 $P = 165\text{ TFLOP/s}$，带宽 $\beta = 1.0\text{ TB/s}$，脊点 $I^* = 164\text{ FLOP/byte}$，主机启动 $h = 10\,\mu\text{s}$），预言每一次 `bfloat16` 运算被哪一层下限卡住，以及最短时间：

1. 在 $10^8$ 个数上做逐元素加法 `x + 1`（读 $200\text{ MB}$，写 $200\text{ MB}$）。
2. 把一个 $2048 \times 2048$ 的线性层（$8.4\text{ MB}$ 权重）作用到单个词元（$B = 1$）。
3. 把两个 $4096 \times 4096$ 矩阵相乘（$1.37 \times 10^{11}\text{ FLOPs}$，总访存量 $100\text{ MB}$）。

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **带宽受限（$I = 0.25 < 164$）：** 按 $1.0\text{ TB/s}$ 搬动 $4 \times 10^8\text{ B}$ $\to$ **$t \ge 0.40\text{ ms}$**（远大于 $h = 10\,\mu\text{s}$）。
2. **开销受限（$h > \textrm{bytes}/\beta > \textrm{FLOPs}/P$）：** 把 $8.4\text{ MB}$ 流过去要 $8.4\,\mu\text{s}$，计算要 $0.05\,\mu\text{s}$，于是主机派发 $h$ 卡住 $\to$ **$t \ge 10\,\mu\text{s}$**。
3. **计算受限（$I = 1365 > 164$）：** $1.37 \times 10^{11}\text{ FLOPs}$ 按 $165\text{ TFLOP/s}$ $\to$ **$t \ge 0.83\text{ ms}$**（内存那一层下限是 $0.10\text{ ms}$）。
:::
:::

::: {.slide title="小结：屋顶线与三种情形的模型（Summary: The Roofline and Three-Regime Model）"}
[要点]{.kicker}

| 概念 / 量 | 公式 / 定义 | RTX 4090 上的值 | 在深度学习里起的作用 |
| :--- | :--- | :--- | :--- |
| **算术强度（$I$）** | $\textrm{FLOPs} / \textrm{bytes moved}$ | $0.25$（加法）到 $> 10^3$（通用矩阵乘） | 把内存喂不饱的运算和算术饱和的运算分开 |
| **矩阵乘强度（$\mathbf{X}\mathbf{W}$）** | $B \ll D, F$ 时 $\approx 2B/b$ | 约 $1$（$B=1$）到 $910$（$B=8192$） | 解释为什么把线性层做成批量会变快 |
| **屋顶线下界** | $\textrm{Throughput} \le \min(P, I\beta)$ | $P = 165\text{ TF/s}$，$\beta = 1\text{ TB/s}$ | 强度为 $I$ 时可达 FLOP/s 的上界 |
| **脊点（$I^*$）** | $P / \beta$ | $164\text{ FLOP/B}$（`bf16`），$82$（`tf32`） | 让张量核心饱和所需的最低强度 |
| **三层的步时间下界** | $t \gtrsim \max(h, \textrm{FLOPs}/P, \textrm{bytes}/\beta)$ | $h \approx 13\text{--}100\,\mu\text{s}$ | 诊断开销受限、计算受限和带宽受限的运算 |
| **同步规则** | 热身，屏障放在循环之外 | `d2l.Benchmark`、`kernel_times` | 避免主机与设备串行化，也避免只量到入队时间 |
:::
