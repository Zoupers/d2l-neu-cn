# 计算图与编译（Computation Graphs and Compilation）
:label:`sec_compilation`

在 :numref:`sec_perf_model` 里，八道运算的激活链 `gelu_ish` 在同一张量（tensor）上耗时是一次加法的八到九倍：每一次运算都作为单独的 GPU 计算核（kernel）运行，从动态随机存取存储器（DRAM）读入输入，再把输出写回（18 次数组搬运，而不是 2 次）。在小张量上，这条链慢还有第二个原因：每一次运算都从 Python 派发（dispatch），主机（host）启动（launch）每个计算核所花的时间，比 GPU 跑完它还长。

这两项代价都来自*即时执行*（eager execution）：Python 走到哪一步，就立刻跑哪一步运算。在执行之前把整个程序交给编译器（compiler），两件事都能处理：*运算融合*（operation fusion）把逐元素（elementwise）链合并成单个计算核，输入读一次、输出写一次（治好带宽（bandwidth）受限的代价），*计算核重放*（kernel replay）记下一系列计算核启动，再用一次主机调用重放（治好开销受限（overhead-bound）的代价）。一次很大的、计算受限（compute-bound）的矩阵乘积，本身从这两样里都得不到好处，不过把它周围的逐元素运算编译进去仍然划算。

```{.python .input #compilation-compute-graphs-and-compilation}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```


```{.python .input #compilation-compute-graphs-and-compilation}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```


```{.python .input #compilation-compute-graphs-and-compilation-1}
%%tab pytorch
import os
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32
# Detach PyTorch's profiler from the GPU when a profile ends; without this,
# every kernel launch after the first profile stays about 30% slower
os.environ['TEARDOWN_CUPTI'] = '1'
```


## 图捕获（Graph Capture）
:label:`subsec_comp-capture`

### 计算图（Computation Graphs）
:label:`subsec_comp-graph`

神经网络的运算构成一幅有向的*计算图*（computation graph），节点是基本运算，边上传张量（:numref:`fig_compute_graph`）。即时的自动微分（autograd）（:numref:`sec_autograd`）在前向传播（forward pass）期间记下一条反向磁带（backward tape），但这份记录来得太晚，优化不了前向传播本身：磁带出现的时候，每一次运算都已经付过主机派发时间 $h$，并且各自在 GPU 显存里走了一个来回。要优化这段程序，就得做*图捕获*（graph capture）——在运算执行之前拿到计算图。

![两层网络带损失（loss）的计算图。自动微分沿着它反向走；若编译器在前向传播之前就拥有整张图，就可以改写它。](../img/mdl-perf-compute-graph.svg)
:label:`fig_compute_graph`

### 跟踪（Tracing）

现代框架（framework）用*跟踪*（tracing）捕获图：在符号*占位符*（placeholder）上把 Python 函数跑一遍，占位符带着形状（shape）和数据类型（dtype），但没有具体数值（:numref:`fig_compile_pipelines`）。占位符上的每一次张量运算都记成图中的一个节点，而只依赖静态形状或循环上界的普通 Python 控制流，则在跟踪期间展开。编译器随后把捕获到的图降层（lower）成融合的 GPU 计算核，并按匹配的输入形状与数据类型缓存（cache），供以后的调用使用。

![图捕获。第一次调用在占位符上跟踪函数；编译器把记下的图变成计算核，此后形状与数据类型相同的调用直接复用。对张量值的分支无法记录，新的形状或数据类型可能开始一次新的捕获。](../img/mdl-perf-compile-pipelines.svg)
:label:`fig_compile_pipelines`

:begin_tab:`pytorch`
在 PyTorch 里，`torch.compile` 经由 TorchDynamo 拦截 Python 字节码 :cite:`Ansel.Yang.He.ea.2024`，把张量运算跟踪成一张图，用 AOTAutograd 提前捕获反向图，再经由 Inductor 把两者编译成融合的 Triton 与 C++ 计算核。Dynamo 在输入形状和数据类型上挂上*守卫*（guard），守卫通过时，后续调用就直接跳到编译好的计算核。
:end_tab:

:begin_tab:`jax`
在 JAX 里，`jax.jit` 用抽象跟踪对象把函数跟踪成一种带类型的中间表示（intermediate representation，*jaxpr*，可用 `jax.make_jaxpr` 查看） :cite:`Frostig.Johnson.Leary.2018`，再由 XLA 编译器降层成按输入形状与数据类型缓存的融合 GPU 计算核。
:end_tab:

### 值上的分支（Branches on Values）

因为占位符不带数值，跟踪器无法求值依赖于数据的 Python 分支，例如 `if x.sum() > 0:`。一套捕获系统有三种可能的反应：

1. **冻结（freeze）**具体示例输入所走的那条分支——很快，但以后的输入本该走另一条分支时，会静默地错。
2. **拒绝（refuse）**并报错，要求程序员把分支写成图上的基本运算：要么是*选择*（select）（两条分支都求值，再留下一条），要么是*条件算子*（conditional op）。
3. **回退（fall back）**到 Python，办法是插入一次*图中断*（graph break）：在条件处结束第一张图，让 Python 在物化出来的值上求值这条分支，再在第二张编译图里继续。

对静态张量形状的分支（`if x.shape[0] > 4:`）在跟踪时就已经知道，不需要特殊处理。下面看我们的框架如何处理依赖于数据的分支。

```{.python .input #compilation-capture-two-philosophies-1}
%%tab pytorch
def f(x):
    x = x * 2
    if x.sum() > 0:        # Python needs the value of this comparison
        return x + 1
    return x - 1

explanation = torch._dynamo.explain(f)(torch.randn(8, device=d2l.try_gpu()))
print(f'graphs: {explanation.graph_count}, '
      f'breaks: {explanation.graph_break_count}')
for graph in explanation.graphs:
    print(graph.code.strip())
```


```{.python .input #compilation-capture-two-philosophies-1}
%%tab jax
def f(x):
    x = x * 2
    if x.sum() > 0:        # Python needs the value of this comparison
        return x + 1
    return x - 1

try:
    jax.jit(f)(jnp.ones(8))
except jax.errors.TracerBoolConversionError as e:
    print(type(e).__name__)

def f_select(x):  # Both alternatives in the graph; select keeps one
    x = x * 2
    return jax.lax.select(x.sum() > 0, x + 1, x - 1)

print(jax.make_jaxpr(f_select)(jnp.ones(8)))
```


:begin_tab:`pytorch`
默认情况下，`torch.compile` 会插入一次图中断：图 1 计算 `x * 2` 和 `x.sum() > 0`，把控制交还 Python 去求值 `if`，再为选中的分支派发图 2。传入 `fullgraph=True`（或使用 `torch.export`）则改为拒绝图中断，而用 `torch.where(x.sum() > 0, x + 1, x - 1)` 改写分支可以捕获成单张图。更早的 `torch.jit.trace` 会冻结示例输入所走的分支。
:end_tab:

:begin_tab:`jax`
`jax.jit` 以抛出 `TracerBoolConversionError` 来拒绝。把 Python 的 `if` 换成 `jax.lax.select`（或在只应求值一条分支时换成 `jax.lax.cond`），就得到单个 jaxpr。
:end_tab:

### 形状与重新编译（Shapes and Recompilation）

因为编译器把计算核特化（specialize）到张量形状（分块（tile）大小、循环上界、内存布局），输入形状一变——例如一轮（epoch）里偏短的最后一个小批量（minibatch），或可变的序列（sequence）长度——就会触发重新编译（recompilation），除非编译器能推广到符号维度。实践中，我们要么把输入填充（padding）到一小套分桶（bucket）形状，要么把变化的轴标成动态的。

```{.python .input #compilation-capture-two-philosophies-2}
%%tab pytorch
compilations = []
def recording_backend(gm, example_inputs):  # Called once per compilation
    compilations.append(gm)
    return gm.forward                       # Run the captured graph as is

g = torch.compile(lambda x: torch.sin(x) + 1, backend=recording_backend)
for n in (8, 8, 16, 32):
    g(torch.ones(n, device=d2l.try_gpu()))
print(f'compilations: {len(compilations)}')
print(compilations[-1].code.strip())
```


```{.python .input #compilation-capture-two-philosophies-2}
%%tab jax
@jax.jit
def g(x):
    print(f'tracing g for shape {x.shape}')  # Python runs only while tracing
    return jnp.sin(x) + 1

for n in (8, 8, 16, 32):
    g(jnp.ones(n))
```


:begin_tab:`pytorch`
Dynamo 在第一次调用时编译（$n = 8$），第二次调用复用那张图（$n = 8$），见到 $n = 16$ 时用一个符号维度（`SymInt` `s77`）重新编译，此后 $n = 32$ 不再编译。
:end_tab:

:begin_tab:`jax`
`jax.jit` 严格按静态形状特化：Python 的 `print` 在长度 8、16 和 32 的跟踪期间执行（四次调用里跟踪三次），而长度为 8 的第二次调用命中缓存。
:end_tab:

## 运算融合（Operation Fusion）
:label:`subsec_comp-fusion`

### 计算访存量（Counting Memory Traffic）

在即时执行下，`gelu_ish(x)` 跑八个逐元素计算核（六个一元运算，各读一个数组、写一个数组，外加两个二元运算，各读两个数组、写一个数组），搬动 $10 + 8 = 18$ 个大小为 $nb$ 字节的数组。融合后的计算核把 `x` 读一次，七个中间值全部留在寄存器（register）里，输出只写一次（:numref:`fig_fusion`），访存量（memory traffic）降为

$$
\frac{\textrm{bytes moved, eager}}{\textrm{bytes moved, fused}} =
\frac{(10 + 8)\, n b}{(1 + 1)\, n b} = 9.
$$

即便融合后的计算核在 fp32 下每 8 字节也只做约 12 次浮点运算（FLOPs）（$I \approx 1.5 \ll 82$ FLOP/byte），两个版本都是带宽受限的，融合应把 `gelu_ish` 加速大约 $9\times$。

![`gelu_ish` 的访存量。即时执行跑八个计算核，读十个数组、写八个；融合计算核把输入读一次，七个中间结果留在寄存器里，结果只写一次。](../img/mdl-perf-fusion.svg)
:label:`fig_fusion`

```{.python .input #compilation-what-the-compiler-does-fusion}
%%tab pytorch
x = torch.randn(4000, 4000, device=d2l.try_gpu())
compiled = torch.compile(d2l.gelu_ish)
assert torch.allclose(d2l.gelu_ish(x), compiled(x), atol=1e-6)  # Same answer
arrays_moved = {'eager': 18, 'compiled': 2}  # In units of x.nbytes
for desc, fn in (('eager', d2l.gelu_ish), ('compiled', compiled)):
    b = d2l.Benchmark(lambda: fn(x), desc=desc)
    print(f'{b}, {arrays_moved[desc] * x.nbytes / b.time / 1e9:.0f} GB/s')
```


```{.python .input #compilation-what-the-compiler-does-fusion}
%%tab jax
x = jax.random.normal(d2l.get_key(), (4000, 4000))
compiled = jax.jit(d2l.gelu_ish)
assert jnp.allclose(d2l.gelu_ish(x), compiled(x), atol=1e-6)  # Same answer
arrays_moved = {'eager': 18, 'compiled': 2}  # In units of x.nbytes
for desc, fn in (('eager', d2l.gelu_ish), ('compiled', compiled)):
    b = d2l.Benchmark(lambda: fn(x), desc=desc)
    print(f'{b}, {arrays_moved[desc] * x.nbytes / b.time / 1e9:.0f} GB/s')
```


两个版本都以 0.6–0.9 TB/s 的速度流过内存，编译后的版本快 $8\times$ 到 $11\times$——正好落在按字节数预言的 $9\times$ 附近——无非是省掉了 18 次 DRAM 搬运里的 16 次。

激活融合在一个 Transformer 块里有多要紧？在宽度 $d = 2048$、前馈网络（feed-forward network, FFN）隐藏宽度 $4d = 8192$、bf16 的 10 亿参数（parameter）GPT 里，对 $M$ 个词元（token）做未融合的 8 运算激活，要搬动 $18 \cdot 4dM \cdot 2 = 144\,dM$ 字节，而两侧的两次前馈矩阵乘积做 $2 \cdot 2 \cdot M \cdot d \cdot 4d = 16\,d^2M$ 次浮点运算。它们的时间比与词元数 $M$ 无关：

$$
\frac{t_\textrm{activation}}{t_\textrm{products}} =
\frac{144\, dM/\beta}{16\, d^2 M/P} = \frac{9 I^*}{d} \approx 0.72
$$

对 $I^* = 164$ FLOP/byte 与 $d = 2048$，未融合时，激活耗时接近两次矩阵乘积的四分之三；融合之后，不到十分之一。

### 融合模式（Fusion Patterns）

编译器常规地融合两种模式：

* **逐元素链**（激活（activation）、残差（residual）加、暂退法（dropout）掩码、优化器（optimizer）更新），每个线程（thread）在寄存器里计算输出的第 $i$ 个元素。
* **行归约**（softmax、层归一化（layer normalization, LayerNorm）、均方根归一化（root mean square normalization, RMSNorm）），每一行放得进片上静态随机存取存储器（SRAM），于是计算核把这一行读一次，在片上完成归约（reduction）与归一化（normalization），输出只写一次。

编译器并不发明新算法：它们加速不了计算受限的矩阵乘积，也发现不了像 FlashAttention 这样的分块算法（:numref:`sec_attention-at-scale`，:cite:`Dao.Fu.Ermon.ea.2022`）。FlashAttention 用在线 softmax（online softmax）的重缩放，避免把 $T \times T$ 的注意力（attention）矩阵物化出来（手写于 CUDA 或 Triton :cite:`Tillet.Kung.Cox.2019`）。

## 编译一个训练步（Compiling a Training Step）
:label:`subsec_comp-wholestep`

现在来编译一个完整的训练（training）步——前向传播、平方损失、反向传播（backward pass）和随机梯度下降（stochastic gradient descent, SGD）更新——对象是宽度 1,024、用 `gelu_ish` 激活、批量（batch）为 512 个样本的 4 层多层感知机（multilayer perceptron, MLP）。

```{.python .input #compilation-compiling-a-training-step-1}
%%tab pytorch
class MLP(nn.Module):
    """Linear layers with the gelu_ish chain between them."""
    def __init__(self, width=1024, depth=4):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(width, width)
                                    for _ in range(depth))

    def forward(self, X):
        for layer in self.layers[:-1]:
            X = d2l.gelu_ish(layer(X))
        return self.layers[-1](X)

def train_step(net, X, Y, lr=0.1):  # Forward, backward, SGD update
    loss = ((net(X) - Y) ** 2).mean()
    grads = torch.autograd.grad(loss, list(net.parameters()))
    with torch.no_grad():
        for p, g in zip(net.parameters(), grads):
            p -= lr * g
    return loss
```


```{.python .input #compilation-compiling-a-training-step-1}
%%tab jax
def init_mlp(key, width=1024, depth=4):
    """Weights and biases drawn uniformly from +-1/sqrt(width)."""
    bound = 1 / width**0.5
    keys = jax.random.split(key, (depth, 2))
    return [(jax.random.uniform(kW, (width, width), minval=-bound,
                                maxval=bound),
             jax.random.uniform(kb, (width,), minval=-bound, maxval=bound))
            for kW, kb in keys]

def mlp(params, X):  # Linear layers with the gelu_ish chain between them
    for W, b in params[:-1]:
        X = d2l.gelu_ish(X @ W + b)
    W, b = params[-1]
    return X @ W + b

def train_step(params, X, Y, lr=0.1):  # Forward, backward, SGD update
    loss_fn = lambda p: ((mlp(p, X) - Y) ** 2).mean()
    loss, grads = jax.value_and_grad(loss_fn)(params)
    return loss, jax.tree.map(lambda p, g: p - lr * g, params, grads)
```


我们来预言这一步的时间。四次前向乘积和七次反向乘积（第一层不需要输入梯度（gradient））大约做 $11 \times 2
\cdot 512 \cdot 1024^2 \approx 1.2 \times 10^{10}$ 次浮点运算（tf32 下 82.6 TFLOP/s 时为 0.14 ms），而读入并更新 16 MiB 参数大约搬动 96 MiB（1 TB/s 时为 0.10 ms），设备（device）上的实际工作量约为 **0.25 ms**。然而即时执行要发出 100 多次单独的运算，每次 $h \ge 10$ µs（主机启动开销超过 1 ms），于是即时的这一步是开销受限的。

由于编译在第一次调用上花费 $t_\textrm{compile}$，并且每一步节省 $t_\textrm{eager} - t_\textrm{compiled}$，它在

$$
n^* = \frac{t_\textrm{compile}}{t_\textrm{eager} - t_\textrm{compiled}}
$$
:eqlabel:`eq_compile_break_even`

步之后打平。

```{.python .input #compilation-whole-step-compilation-measured}
%%tab pytorch
net = MLP().to(d2l.try_gpu())
X, Y = (torch.randn(512, 1024, device=d2l.try_gpu()) for _ in range(2))
compiled_step = torch.compile(train_step)
t_first = d2l.Benchmark(lambda: compiled_step(net, X, Y),
                        warmup=0, repeats=1).time  # Includes compilation
t_eager = d2l.Benchmark(lambda: train_step(net, X, Y)).time
t_compiled = d2l.Benchmark(lambda: compiled_step(net, X, Y)).time
saved = t_eager - t_compiled  # Per step; a difference of two short times
print(f'first call: {t_first:.1f} s\n'
      f'eager: {1000 * t_eager:.2f} ms, compiled: {1000 * t_compiled:.2f} ms\n'
      'break-even: ' + (f'about {float(f"{t_first / saved:.1g}"):,.0f} steps'
                        if saved > 0 else 'never, compiled is not faster'))
# explain is internal to torch; it clears the compile cache and recompiles
print('graphs:', torch._dynamo.explain(train_step)(net, X, Y).graph_count)
```


```{.python .input #compilation-whole-step-compilation-measured}
%%tab jax
params = init_mlp(d2l.get_key())
X, Y = (jax.random.normal(d2l.get_key(), (512, 1024)) for _ in range(2))
compiled_step = jax.jit(train_step)
t_first = d2l.Benchmark(lambda: compiled_step(params, X, Y),
                        warmup=0, repeats=1).time  # Includes compilation
t_eager = d2l.Benchmark(lambda: train_step(params, X, Y)).time
t_compiled = d2l.Benchmark(lambda: compiled_step(params, X, Y)).time
saved = t_eager - t_compiled  # Per step; a difference of two short times
print(f'first call: {t_first:.1f} s\n'
      f'eager: {1000 * t_eager:.2f} ms, compiled: {1000 * t_compiled:.2f} ms\n'
      'break-even: ' + (f'about {float(f"{t_first / saved:.1g}"):,.0f} steps'
                        if saved > 0 else 'never, compiled is not faster'))
```


:begin_tab:`pytorch`
默认的 `torch.compile` 把这一步加速不到 $2\times$，仍比 0.25 ms 的设备工作量高出 5–10×：`torch.autograd.grad` 在前向/反向传播与参数更新之间造成一次图中断，而且 Inductor 生成的包装仍然从 Python 逐个启动每个计算核。
:end_tab:

:begin_tab:`jax`
`jax.jit` 把前向传播、反向传播和更新编译成一次调用就启动的单个 XLA 程序，运行时间约 0.25 ms——与我们的纸面估计相符，并且比未 jit 的 JAX 快约 $100\times$。
:end_tab:

## 计算核重放（Kernel Replay）
:label:`subsec_comp-overhead`

融合合并不了矩阵乘法；剩下的计算核若很短，每个计算核的主机启动就会主导这一步的时间。考虑一叠 60 个无偏置（bias）、宽度 256、带 $\tanh$ 激活的线性层，批量 64 个样本（每次调用 120 次运算）。每一层只做 $8.4 \times 10^6$ 次浮点运算，搬动 384 KiB（屋顶线（roofline）上不到 0.5 µs，实际设备执行约 4–5 µs，高出硬件计算核启动下限约每个计算核 1–3 µs），而即时执行每次运算都要付 $h$（合计 $120\,h$）。

为了去掉每个计算核的主机派发，NVIDIA GPU 支持 *CUDA 图*（CUDA graph）：运行时把计算核启动的序列和它们固定的缓冲区（buffer）地址记录一次，再用单次主机启动重放整个序列。因为缓冲区地址和形状被烤进了记录，输入在重放前拷进固定缓冲区，输出则在下一次重放时被覆盖。

![一叠短计算核的主机与设备时间线。每个计算核一次启动时，GPU 在每个计算核之前都要等主机，中间闲着。CUDA 图在单次启动之后重放整个序列，于是计算核一个接一个地跑。](../img/mdl-perf-kernel-replay.svg)
:label:`fig_kernel_replay`

:numref:`fig_kernel_replay` 比较了两条时间线。计算核本身在两种情形下耗时相同；重放去掉的是它们之间的空闲时间。

```{.python .input #compilation-the-overhead-regime-capture-and-replay}
%%tab pytorch
deep = nn.Sequential(*[m for _ in range(60)  # 120 operations per call
                       for m in (nn.Linear(256, 256, bias=False), nn.Tanh())])
deep = deep.to(d2l.try_gpu())
x = torch.randn(64, 256, device=d2l.try_gpu())

fused = torch.compile(deep)  # Inductor kernels, launched one at a time
replayed = torch.compile(deep, mode='reduce-overhead')  # As a CUDA graph
with torch.no_grad():  # Inference: every call is a complete step
    fused(x)
    replayed(x)  # Compiles and warms up; the next call records
    times = {}
    for desc, f in (('eager', deep), ('compiled', fused),
                    ('reduce-overhead', replayed)):
        t = times[desc] = d2l.Benchmark(lambda: f(x), repeats=100).time
        print(f'{desc}: {1000 * t:.2f} ms/call, '
              f'{1e6 * t / 120:.1f} µs per operation')
    # The kernels of the compiled stack, against the time of a call
    d2l.show_profile(d2l.kernel_times(lambda: fused(x)),
                     1000 * times['compiled'], rows=3)
```


```{.python .input #compilation-the-overhead-regime-capture-and-replay}
%%tab jax
def init_deep(key, depth=60, width=256):  # 120 operations per call
    return list(jax.random.uniform(key, (depth, width, width),
                                   minval=-width**-0.5, maxval=width**-0.5))

def deep(params, x):
    for W in params:
        x = jnp.tanh(x @ W)
    return x

params = init_deep(d2l.get_key())
x = jax.random.normal(d2l.get_key(), (64, 256))
jitted = jax.jit(deep)
jitted(params, x)  # First call compiles
times = {}
for desc, f in (('eager', deep), ('jit', jitted)):
    t = times[desc] = d2l.Benchmark(lambda: f(params, x), repeats=100).time
    print(f'{desc}: {1000 * t:.2f} ms/call, '
          f'{1e6 * t / 120:.1f} µs per operation')
# The kernels of the jitted stack, against the time of a call
d2l.show_profile(d2l.kernel_times(lambda: jitted(params, x)),
                 1000 * times['jit'], rows=3)
```


:begin_tab:`pytorch`
默认的 `torch.compile`（`fused`）几乎不比即时执行快：因为 Inductor 把矩阵乘积交给 cuBLAS，它没法把 $\tanh$ 融进去，并且仍然从 Python 逐个启动全部计算核（这次调用里 GPU 忙碌的时间只占约 15%）。经由 `mode='reduce-overhead'` 启用 CUDA 图，一次启动就重放整个序列，调用时间大约缩短 $7\times$，落到实际 GPU 执行的约 0.3 ms。

把 `mode='reduce-overhead'` 用到 :numref:`subsec_comp-wholestep` 的多层感知机训练步上，同样把步时间降到一毫秒以下，GPU 在预言的 0.25 ms 里忙碌，其余时间花在 `autograd.grad` 图中断处的 Python 上。
:end_tab:

:begin_tab:`jax`
`jax.jit` 把每个 $\tanh$ 直接融进随后的矩阵乘积，并把编译好的序列作为 XLA 命令缓冲区（command buffer，即 CUDA 图）重放，比即时派发快约 $30\times$，而且在整个约 0.25 ms 的调用里 GPU 几乎一直忙碌。
:end_tab:

```{.python .input #compilation-replaying-the-training-step}
%%tab pytorch
replayed_step = torch.compile(train_step, mode='reduce-overhead')
t = d2l.Benchmark(lambda: replayed_step(net, X, Y)).time
busy = sum(d2l.kernel_times(lambda: replayed_step(net, X, Y)).values())
print(f'training step, reduce-overhead: {1000 * t:.2f} ms/call, '
      f'GPU busy {busy:.2f} ms')
```

## 编译的限度（Limits of Compilation）
:label:`subsec_comp-hurts`

只有当程序跑过 $n^*$ 步以上，并且把不少时间花在带宽受限的链或主机启动开销上时，编译才划算。有三条实践上的注意：

* **张量值上的分支：** 记录一个标量损失、测试 `if loss < 0.1:`，或依赖于数据的索引（`x[x > 0]`），都会迫使图中断或报错。把主机读取留在编译函数之外，图内的分支用 `where` / `select` 或 `cond` 来写。
* **形状在变：** 可变的序列长度，或一轮里偏短的最后一个小批量，会触发反复的重新编译。丢掉或填充最后一个小批量，并把变长序列分桶。
* **调试：** 编译出的计算核不在 Python 里逐行执行。先在即时模式下验证和调试，再编译。

## 小结

即时执行一次跑一个运算，每个计算核付一次主机派发延迟 $h$，每次逐元素运算在 DRAM 里走一个来回。跟踪在执行之前，于符号占位符上捕获计算图；依赖于数据的分支必须改写成选择或条件基本运算，否则就产生图中断；除非维度是符号的，形状变化会触发重新编译。运算融合把逐元素链和片上行归约合并成单个计算核——把 `gelu_ish` 的访存量和运行时间降到九分之一——而 CUDA 图重放则去掉小模型和小批量上每个计算核的主机启动开销。

## 练习

:begin_tab:`pytorch`
1. [code] **依赖于值的分支。** :numref:`subsec_comp-capture` 里的函数 `f` 在它的 `if` 处把图打断。
    1. 用 `fullgraph=True` 编译 `f` 并阅读报错。用 `torch.cond` 改写这条分支，用 `torch._dynamo.explain` 验证它捕获成一张图，并比较 `torch.cond` 与 `torch.where`。
    1. 用 `d2l.Benchmark` 给编译后的原函数和编译后的 `torch.where` 版本计时，输入分别是 8 个元素和 $4000 \times 4000$，并解释两种规模下的差别。
    1. 描述一对分支，使得 `torch.where`（两条分支都求值）比一次图中断更贵。

2. [code] **形状变化。** `torch.compile` 在输入形状上设守卫，守卫失败时重新编译（:numref:`subsec_comp-capture`）。
    1. 用 `recording_backend` 编译 `torch.tanh(x) * 2 + 1`，并对长度为 $8, 16, 32, \ldots, 8192$ 的向量调用它。数一数编译次数，并用 `torch._logging.set_logs(recompiles=True)` 查看原因。
    1. 分别用 `dynamic=False`，以及在第一次调用之前用 `torch._dynamo.mark_dynamic(x, 0)` 再做一遍。每种情形下编译几次，`mark_dynamic` 在什么时候更可取？
:end_tab:

:begin_tab:`jax`
1. [code] **依赖于值的分支。** 跟踪用符号占位符替换参数值（:numref:`subsec_comp-capture`）。
    1. 分别用 `jnp.where` 和 `jax.lax.cond` 改写 `f` 的分支，并用 `jax.make_jaxpr` 查看两个 jaxpr。运行时各自执行哪些运算？
    1. 把 `jax.vmap` 用到 `jax.lax.cond` 版本上，对一批向量映射，并查看它的 jaxpr。条件变成了什么，为什么？
    1. 对一个在 `x.shape[0] > 4` 上分支的函数做 jit，并对长度为 3、5、6 的向量调用它。它为什么能成功，跟踪了几次？

2. [code] **形状变化。** jit 过的函数按参数形状特化（:numref:`subsec_comp-capture`）。
    1. 对一个返回 `jnp.tanh(x).mean()`、并在跟踪期间给一个 Python 计数器加一的函数做 jit。对长度为 100、200、300 的向量各调用三次，并比较第一次调用与命中缓存的调用的时间。
    1. 把每个输入填充到长度 512，并传入掩码（mask）或长度，使单次跟踪能为这三种长度算出精确的未填充均值。
    1. 比较把长度作为被跟踪的数组传入，与用 `static_argnums` 标记它。
:end_tab:

3. [code] **矩阵乘积后面的融合。** ● 编译留下大的矩阵乘积不动，但融合它后面的逐元素链。考虑 GPU 上 $n \times n$ 的 bf16 矩阵 `a` 的 `gelu_ish(a @ a)`，峰值 $P$、带宽 $\beta$、脊点（ridge point）$I^* = P/\beta$。把乘积建成计算受限的（$2n^3/P$ 秒），把这条链建成带宽受限的（即时模式下 $m = 18$ 个数组，每个有 $n^2$ 个元素、每个元素 $b = 2$ 字节，融合后则是 2 个数组）。
    1. 推导编译相对于即时执行的加速上界 $S(n)$，用 $n, m, b, I^*$ 表示，在 RTX 4090（$I^* \approx 164$）上对 $n = 1024, 4096, 16384$ 求值，并找出 $n$，使 $S(n) = 1.1$。
    1. 对 $n = 256, 512, \ldots, 8192$ 测量 `gelu_ish(a @ a)` 的即时时间与编译时间，把测得的加速对 $S(n)$ 作图，并解释它们在哪里分开。

4. **融合一个归约。** ● 对 $R \times d$ 的 fp32 矩阵，数值稳定的逐行 softmax 可以写成五次即时运算：行最大值、减法、指数、行求和、除法。
    1. 数一数五次即时计算核相对于单个融合计算核的 DRAM 读和写（保留与 $Rd$ 成比例的项）；融合计算核把每一行留在 SRAM 里。给出带宽受限下的加速因子。
    1. 当一行超出 SRAM 容量时，求融合计算核的最少遍数：一种在分开的遍里计算最大值与和，另一种是在线的单遍归约，维护 $m_j = \max(m_{j-1}, x_j)$ 与 $s_j = s_{j-1} e^{m_{j-1} - m_j} + e^{x_j - m_j}$。验证 $s_d = \sum_{j=1}^d e^{x_j - m_d}$。

:begin_tab:`pytorch`
5. [code] **编译优化器。** ● 用 `torch.optim.Adam`（`zero_grad`、`backward`、`step`）改写 :numref:`subsec_comp-wholestep` 的这一步。
    1. 用 `torch._dynamo.explain` 检查这一步：它捕获几张图，在哪里中断？
    1. 数一数一次 SGD 更新相对于一次 Adam 更新（:numref:`sec_adam`）至少要读、写多少个参数大小的数组，给两种优化器的即时步和编译步计时，并解释为什么编译更新对其中一种收益更大。
:end_tab:

:begin_tab:`jax`
5. [code] **跟踪期常量。** jit 过的函数的 Python 函数体只在跟踪期间运行（:numref:`subsec_comp-capture`）。
    1. 对一个返回 `x + np.random.randn()` 的函数做 jit，调用两次，查看它的 jaxpr，并解释两个输出。
    1. 设一个 jit 过的暂退函数从一个 Python 全局变量读取 PRNG 密钥。解释全局变量被重新赋值时，各步会发生什么，并改写这个函数，使每次调用都抽取一份新的掩码。
:end_tab:

6. [code] **开销的交叉点。** ● 用 :numref:`subsec_comp-overhead` 的 60 层栈，考察计算核重放从哪里开始不再要紧：
    1. 在宽度 256 上，对深度 $L \in [10, 200]$ 给即时执行和重放执行计时，拟合 $t(L) = c + sL$，并比较斜率。
    1. 由 $\max(\textrm{FLOPs}/P, \textrm{bytes}/\beta) = h$ 预言，一层的矩阵乘积执行时间与启动时间相等时的宽度。然后在深度 60、宽度从 64 到 4,096 测量即时时间与重放时间，并把交叉宽度与你的预言比较。
    1. 用 `d2l.kernel_times` 和 `d2l.show_profile` 剖析即时栈，把它的设备忙碌占比和每次启动的墙钟时间（wall-clock time）与编译后的剖析比较。

[讨论](https://d2l.discourse.group/t/36789)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §13.3]{.kicker}

编译器、算子融合与图捕获（Compilers, Operator Fusion, and Graph Capture）<br>**图捕获与跟踪 · 值分支与动态形状 · 算子融合 · 整步编译 · CUDA 图**
:::
:::

::: {.slide title="八道运算的激活为何搬走了所需字节的 9 倍（Why an Eight-Op Activation Moves 9× the Needed Bytes）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **多余的 DRAM 往返：** 即时模式下，8 运算的 `gelu_ish(x)` 启动 8 个单独的计算核，读 10 个数组、写 8 个数组（$18 \times 61\text{ MiB} = 1.07\text{ GiB}$，而最低是 $122\text{ MiB}$）。
- **每个计算核的主机派发：** 在小张量上，Python 为 8 个计算核中的每一个付出启动延迟 $h$（$10\text{--}100\,\mu\text{s}$）。
- **编译器的办法：** 运算融合把中间结果留在寄存器里（DRAM 访存量少 $9\times$），CUDA 图重放把主机派发收成 1 次调用。
:::

::: {.col .fig .big}
@fig:ch13-perf-eager-penalties
:::
:::
:::

::: {.slide title="即时自动微分与提前的图捕获（Eager Autograd vs. Ahead-of-Time Graph Capture）"}
[计算图]{.kicker}

![](../img/mdl-perf-compute-graph.svg){width=78%}

- **即时自动微分为何来得太晚：** 即时模式在前向传播*期间*动态地建起反向磁带——磁带出现的时候，每一次前向运算都已经付过主机启动延迟 $h$，并把输出冲进了 GPU 的 DRAM。
- **提前的图捕获：** 要把 `add` 融进 `relu`，或安排内存复用，编译器必须在执行计算核*之前*捕获前向与反向计算图。
:::

::: {.slide title="符号跟踪与编译流水线（Symbolic Tracing and Compilation Pipelines）" only="pytorch"}
[跟踪占位符]{.kicker}

![](../img/mdl-perf-compile-pipelines.svg){width=88%}

- **跟踪如何进行：** 第一次调用时，框架用符号**占位符**（跟踪器）执行 Python 函数，占位符带着 `shape` 和 `dtype`，但没有数值，把每一个张量基本运算记进图里，同时展开静态的 Python 循环。
- **降层与缓存（`torch.compile`）：** TorchDynamo 拦截字节码，AOTAutograd 跟踪反向传播，Inductor 发出融合的 Triton/C++ 计算核，并由形状与数据类型检查守卫。
:::

::: {.slide title="符号跟踪与编译流水线（Symbolic Tracing and Compilation Pipelines）" only="jax"}
[跟踪占位符]{.kicker}

![](../img/mdl-perf-compile-pipelines.svg){width=88%}

- **跟踪如何进行：** 第一次调用时，框架用符号**占位符**（跟踪器）执行 Python 函数，占位符带着 `shape` 和 `dtype`，但没有数值，把每一个张量基本运算记进图里，同时展开静态的 Python 循环。
- **降层与缓存（`jax.jit`）：** `jax.jit` 跟踪出带类型的 `jaxpr`，XLA 把它降层成按输入形状与数据类型缓存的融合 GPU 计算核。
:::

::: {.slide title="跟踪器处理依赖于数据的分支的三种办法（Three Ways a Tracer Handles Data-Dependent Branches）" only="pytorch"}
[控制流]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 冻结（`torch.jit.trace`）：** 只记下一条示例输入所走的分支——很快，但新输入走另一条分支时会**静默地错**。
- **2. 拒绝（`fullgraph=True`）：** 在跟踪期报错，并要求在单个融合程序里使用图上的基本运算（`torch.where` 或 `torch.cond`）。
- **3. 回退（`torch.compile` 的默认）：** 插入一次**图中断**，让 GPU 与 Python 同步，以便在启动图 2 之前求值 `if`。
:::

::: {.col .fig .big}
@fig:ch13-perf-branch-strategies@pytorch
:::
:::
:::

::: {.slide title="跟踪器处理依赖于数据的分支的三种办法（Three Ways a Tracer Handles Data-Dependent Branches）" only="jax"}
[控制流]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 冻结：** 只记下一条示例输入所走的分支——很快，但新输入走另一条分支时会**静默地错**。
- **2. 拒绝（`jax.jit`）：** 在跟踪期报错，并要求在单个融合程序里使用图上的基本运算（`jnp.where`/`lax.select` 或 `lax.cond`）。
- **3. 回退：** 插入一次**图中断**，让 GPU 与 Python 同步，以便在启动图 2 之前求值 `if`。
:::

::: {.col .fig .big}
@fig:ch13-perf-branch-strategies@jax
:::
:::
:::

::: {.slide title="torch.compile 里的图中断与 torch.where（Graph Breaks vs. torch.where in torch.compile）" only="pytorch" layout="tall-output"}
[PyTorch 中的值分支]{.kicker}

用 `torch._dynamo.explain` 查看一个带有依赖于数据的 `if x.sum() > 0:` 的函数，可以看出 TorchDynamo 如何在分支处把程序拆开：

@!compilation-capture-two-philosophies-1

- **两张图，一次中断：** 图 1 计算 `x * 2` 和布尔标量 `x.sum() > 0`；Python 堵住设备去读那个布尔值，并派发图 2（`x + 1` 或 `x - 1`）。
- **改写成单张图：** 把 `if` 换成 `torch.where(x.sum() > 0, x + 1, x - 1)`（或 `torch.cond`），就去掉主机同步屏障，并捕获成单张图（`fullgraph=True`）。
:::

::: {.slide title="jax.jit 里的 TracerBoolConversionError 与 lax.select（TracerBoolConversionError vs. lax.select in jax.jit）" only="jax"}
[JAX 中的值分支]{.kicker}

在 JAX 里，若在 `jax.jit` 内部把被跟踪的布尔数组 `x.sum() > 0` 转成 Python 的 `bool`，会立刻抛出 `TracerBoolConversionError`：

@!compilation-capture-two-philosophies-1

- **`jax.lax.select`（或 `jnp.where`）：** 在单个 `jaxpr` 里求值两条轻量的逐元素分支，并在设备上选出输出，而不与主机同步。
- **`jax.lax.cond`：** 当只应执行被选中的那条分支时（例如跳过一次昂贵的计算），编译出一个真正的条件基本运算。
:::

::: {.slide title="Dynamo 里的形状守卫与符号维度（Shape Guards and Symbolic Dimensions in Dynamo）" only="pytorch"}
[动态形状]{.kicker}

因为编译出的计算核把分块大小和循环上界特化到张量形状，输入长度一变就会使守卫失败并重新编译：

@!compilation-capture-two-philosophies-2

- **自动的符号推广：** Dynamo 对 $n = 8$ 编译一次，第二次 $n = 8$ 的调用复用缓存的计算核，见到 $n = 16$ 时用一个符号整数维度（`SymInt` `s77`）重新编译，此后 $n = 32$ 不再编译。
:::

::: {.slide title="jax.jit 里的静态形状特化与缓存（Static Shape Specialization and Caching in jax.jit）" only="jax"}
[静态形状]{.kicker}

`jax.jit` 按每个参数精确的静态 `shape` 和 `dtype` 缓存编译好的 XLA 可执行文件：

@compilation-capture-two-philosophies-2

- **副作用只在跟踪期间发生：** Python 的 `print` 在每种不同长度的第一次调用上执行（$8, 16, 32$），而长度为 $8$ 的第二次调用直接命中编译缓存，不再重跑 Python。
:::

::: {.slide title="不重新编译地处理参差序列（Handling Ragged Sequences Without Recompilation）"}
[分桶与填充]{.kicker}

::: {.cols .vc}
::: {.col}
- **未填充的参差长度（$100, 128, 75$）：** 每一种新的序列长度都会触发数秒的编译停顿，把训练循环打乱。
- **二的幂 / 64 的倍数分桶：** 把长度 $100$ 和 $75$ 用掩码词元填充到桶 $128$，就只编译并缓存** 1 个计算核**。
- **一轮末尾的批量：** 为静态形状编译或重放 CUDA 图时，始终传入 `drop_last=True`（或填充最后一个批量）。
:::

::: {.col .fig .big}
@fig:ch13-perf-shape-bucketing
:::
:::
:::

::: {.slide title="算子融合消除片外 DRAM 往返（Operator Fusion Eliminates Off-Chip DRAM Round Trips）"}
[算子融合]{.kicker}

![](../img/mdl-perf-fusion.svg){width=78%}

- **留在寄存器里的中间结果：** 融合计算核把每个元素 $x_i$ 从 DRAM 装入一次，在片上寄存器里求值 `gelu_ish` 的全部 $8$ 次运算，再把最终结果写入 DRAM 一次：
  $$\textrm{Traffic Reduction} \;=\; \frac{\textrm{bytes moved (eager)}}{\textrm{bytes moved (fused)}} \;=\; \frac{(10\textrm{ reads} + 8\textrm{ writes})\, n b}{(1\textrm{ read} + 1\textrm{ write})\, n b} \;=\; 9\times$$
:::

::: {.slide title="融合后的 gelu_ish 按字节数预言快 9 倍（Fused gelu_ish Runs 9× Faster as Predicted by Bytes）"}
[测量融合]{.kicker}

即便融合之后，`gelu_ish` 在 `float32` 下只做 $\sim 12\text{ FLOPs}$，每 $8\text{ B}$（$I \approx 1.5 \ll 82\text{ FLOP/byte}$），因此即时版本和编译版本都仍然带宽受限：

@!compilation-what-the-compiler-does-fusion

::: {.d2l-note}
始终先核对 `allclose`，因为编译器融合可能重排浮点加法。两个版本都以 $0.6\text{--}0.9\text{ TB/s}$ 流过内存，编译出的计算核**快 $8\text{--}11\times$**，与我们 $9\times$ 的字节数比值相符。
:::
:::

::: {.slide title="激活融合在一个 10 亿参数 GPT 块里的影响（Impact of Activation Fusion Inside a 1B GPT Block）"}
[Transformer 前馈网络融合]{.kicker}

::: {.cols .vc}
::: {.col}
$$\frac{t_{\textrm{act (eager)}}}{t_{\textrm{FFN matmuls}}} \;=\; \frac{9 I^*}{d} \;\approx\; 0.72$$

- **与词元数 $M$ 无关：** 在 $M = 8{,}192$ 个词元上（$d = 2048$，隐藏宽度 $4d = 8192$），两次 `bf16` 前馈通用矩阵乘（GEMM）花费 $\sim 3.3\text{ ms}$，处于 $165\text{ TFLOP/s}$。
- **即时激活与融合激活：** 未融合的 8 运算 `gelu_ish` 搬动 $2.25\text{ GiB}$（$\sim 2.4\text{ ms}$，即 **GEMM 时间的 $72\%$**）；融合把访存量砍掉 $9\times$，落到 $256\text{ MiB}$（$\sim 0.27\text{ ms}$，$< 8\%$ 的 GEMM 时间）。
:::

::: {.col .fig}
@fig:ch13-perf-ffn-fusion-ratio
:::
:::
:::

::: {.slide title="编译器所融合的，与手写分块的计算核算法（What Compilers Fuse vs. Hand-Tiled Kernel Algorithms）"}
[融合的范围]{.kicker}

::: {.cols .vc}
::: {.col}
- **自动融合：** 逐元素链（激活、残差加、AdamW）和留在 SRAM 里的行归约（RMSNorm、行 softmax）收成 1 次读加 1 次写。
- **交给库里的 GEMM：** 稠密矩阵乘积（$\mathbf{X}\mathbf{W}$）已经经由 cuBLAS/CUTLASS 分块跑到 $P$ 附近，可以选择性地融合偏置与激活的尾声（epilogue）。
- **需要定制的分块算法：** 要避免 DRAM 里的 $T \times T$ 注意力矩阵，就得用 FlashAttention 在 K/V 分块上做在线 softmax 重缩放。
:::

::: {.col .fig .big}
@fig:ch13-perf-fusion-scope
:::
:::
:::

::: {.slide title="核算完整的 4 层多层感知机训练步（Accounting for a Complete 4-Layer MLP Training Step）"}
[整步预测]{.kicker}

考虑一个完整的训练步（前向、均方误差（mean squared error, MSE）损失、反向，以及 SGD 更新）：4 层多层感知机，宽度 $1024$，`gelu_ish` 激活，批量 $B = 512$，`float32`（`tf32` 张量核心（tensor core），$P = 82.6\text{ TFLOP/s}$）：

- **计算下限（$0.14\text{ ms}$）：** 四次前向与七次反向矩阵乘（第一层不需要输入梯度）做 $11 \times 2 \cdot 512 \cdot 1024^2 \approx 1.18 \times 10^{10}\text{ FLOPs}$，花 $0.14\text{ ms}$，处于 $82.6\text{ TFLOP/s}$。
- **带宽下限（$0.10\text{ ms}$）：** 流过 $16\text{ MiB}$ 参数和 $2\text{ MiB}$ 激活，共 $\sim 6$ 遍，搬动 $\sim 96\text{ MiB}$，花 $0.10\text{ ms}$，处于 $1\text{ TB/s}$（设备上的总工作量 $\sim \mathbf{0.25\text{ ms}}$）。
- **即时启动下限（$> 1.0\text{ ms}$）：** 即时执行派发 $> 100$ 次小运算，每次 $h \ge 10\,\mu\text{s}$，使即时的这一步**开销受限**，高出 $5\text{--}10\times$。
:::

::: {.slide title="编译训练步：图中断与启动（Compiling the Training Step: Graph Breaks and Launches）" only="pytorch"}
[整步编译]{.kicker}

对我们这个 4 层多层感知机的步使用默认的 `torch.compile(train_step)`，相对即时执行的加速不到 $2\times$，仍慢 $5\text{--}10\times$，对照 $0.25\text{ ms}$ 的设备下限：

@!compilation-whole-step-compilation-measured

- **默认的 `torch.compile` 为何在这里仍然开销受限：** 在 `train_step` 里调用 `torch.autograd.grad` 造成一次图中断（`graphs: 2`），而且 Inductor 的 Python 包装仍然从 CPU 逐个发出每个编译好的计算核。
:::

::: {.slide title="把训练步编译成一个 XLA 程序（Compiling the Training Step into One XLA Program）" only="jax"}
[整步编译]{.kicker}

`jax.jit(train_step)` 把前向传播、`jax.value_and_grad` 和 `jax.tree.map` 的 SGD 更新捕获成一次调用就派发的单个 XLA 可执行文件：

@!compilation-whole-step-compilation-measured

- **与我们 $0.25\text{ ms}$ 的纸面估计相符：** 编译后的这一步在 $\sim 0.25\text{ ms}$ 内跑完——大约比未 jit 的即时 JAX 派发**快 $100\times$**，只需几百步就打平。
:::

::: {.slide title="编译打平的步数 n*（Compilation Break-Even Step Count n*）"}
[摊销编译时间]{.kicker}

因为图捕获、优化和计算核代码生成在第一步上花费一笔事先的墙钟时间 $t_{\textrm{compile}}$，编译要到 $n^*$ 步之后才划算：

$$n^* \;=\; \frac{t_{\textrm{compile}}}{t_{\textrm{eager}} - t_{\textrm{compiled}}}$$

- **算例：** 若编译花费 $t_{\textrm{compile}} = 30\text{ s}$，每步节省 $t_{\textrm{eager}} - t_{\textrm{compiled}} = 10\text{ ms/step}$，则运行在 $n^* = 3{,}000\text{ steps}$ 处打平——比起 $100{,}000$ 步的训练运行微不足道，但对 $200$ 步的快速评估则是净损失。
- **持久的编译缓存：** 编译器可以把编译好的二进制缓存在磁盘上，使后续进程运行的 $t_{\textrm{compile}}$ 从数十秒降到一秒的一个零头。
:::

::: {.slide title="融合不够的时候：薄层的启动开销（When Fusion Is Not Enough: Thin-Layer Launch Overhead）"}
[开销区间]{.kicker}

运算融合合并不了连续的矩阵乘法。考虑一个 60 层的网络，$256 \times 256$ 的线性层加 $\tanh$ 激活，批量 $B = 64$（每次前向调用 $120$ 次运算）：

- **每层的设备工作（$\sim 4\text{--}5\,\mu\text{s}$）：** 每一层做 $2 \cdot 64 \cdot 256^2 = 8.4 \times 10^6\text{ FLOPs}$，搬动 $384\text{ KiB}$（屋顶线上 $< 0.5\,\mu\text{s}$，但每个计算核高出硬件计算核启动下限 $\sim 1\text{--}3\,\mu\text{s}$，每层 $2\text{--}3$ 个计算核）。
- **主机启动代价（$120\,h$）：** 从 Python 逐个启动它的 $120\text{--}180$ 个计算核，主机时间 $\gtrsim 2\text{ ms}$，而 GPU 工作 $\sim 0.3\text{ ms}$，GPU 有 $\sim 85\%$ 的时间闲着。
:::

::: {.slide title="CUDA 图：录一次，一次主机启动就重放（CUDA Graphs: Record Once, Replay in One Host Launch）"}
[计算核重放]{.kicker}

::: {.cols .vc}
::: {.col}
- **捕获阶段：** 在专用流上做一次热身，把每个计算核描述符、网格形状和精确的 GPU 内存指针录进一张静态图。
- **重放阶段（`cudaGraphLaunch`）：** 一次 CPU 调用把整个 60 个以上计算核的图交给 GPU 硬件调度器，去掉每个计算核的 Python/驱动开销 $h$。
- **静态约定：** 形状和缓冲区地址被烤进去——图内不允许动态形状或主机同步屏障（`item()`、`print`）。
:::

::: {.col .fig .big}
@fig:ch13-perf-cuda-graph-replay
:::
:::
:::

::: {.slide title="CUDA 图重放把 60 层栈加速 7 倍（CUDA Graph Replay Speeds Up the 60-Layer Stack 7×）" only="pytorch"}
[测量重放]{.kicker}

在我们的 60 层栈上比较 `eager`、默认的 `torch.compile`（`fused`）和 `torch.compile(..., mode='reduce-overhead')`（`replayed`），就把融合和启动重放分开了：

@!compilation-the-overhead-regime-capture-and-replay

::: {.d2l-note}
默认的 `torch.compile` 只让 GPU 在这次调用的 $\sim 15\%$ 里忙碌，因为 Python 仍然逐个启动每一层的 cuBLAS 和 Triton 计算核；`mode='reduce-overhead'` 一次启动重放全部计算核，把调用时间**缩短 $7\times$**，落到 $\sim 0.3\text{ ms}$ 的设备忙碌时间。
:::
:::

::: {.slide title="XLA 命令缓冲区把 60 层栈加速 30 倍（XLA Command Buffers Speed Up the 60-Layer Stack 30×）" only="jax"}
[测量重放]{.kicker}

在 JAX 里，`jax.jit` 把每个 $\tanh$ 直接融进随后的矩阵乘积计算核，并经由 XLA 命令缓冲区（CUDA 图）重放编译好的序列：

@!compilation-the-overhead-regime-capture-and-replay

::: {.d2l-note}
一次 Python 调用在 $0.25\text{ ms}$ 内派发全部 60 层（每次运算 $\sim 2\,\mu\text{s}$，这次调用里 GPU 有 $95\%$ 的时间忙碌），大约比逐层的即时派发**快 $30\times$**。
:::
:::

::: {.slide title="把多层感知机训练步重放到 1 毫秒以内（Replaying the MLP Training Step Under 1 Millisecond）" only="pytorch"}
[训练步重放]{.kicker}

把 `mode='reduce-overhead'` 用到我们的 4 层多层感知机训练步上，会为前向/反向图和更新图录下 CUDA 图，把步时间降到一毫秒以下：

@!compilation-replaying-the-training-step

- **剩下的差距：** GPU 在我们预言的 $0.25\text{ ms}$ 里忙碌，其余 $\sim 0.5\text{ ms}$ 花在两张重放图之间、`autograd.grad` 图中断处的 Python 上。
:::

::: {.slide title="何时不要编译：实践中的失败模式（When Not to Compile: Practical Failure Modes）"}
[实践中的陷阱]{.kicker}

编译一个模型或训练步之前，先核对四种实践中的失败模式：

- **短运行（$N_{\textrm{steps}} < n^*$）：** 若脚本只跑几十个评估批量，编译时间 $t_{\textrm{compile}}$ 会超过省下的总执行时间。
- **每步形状参差：** 对一个每步增长 $1$ 个词元的序列调用编译函数，会持续重新编译，除非填充进固定的桶。
- **图内的主机读取与日志：** 在编译步内部调用 `print(loss)` 或 `if loss.item() < 0.1:`，会迫使图中断或跟踪报错；把日志留在编译步函数之外。
- **逐行调试：** 融合计算核内部的栈轨迹和断点不会逐行对应到 Python；数值正确性始终先在即时模式下调试。
:::

::: {.slide title="概念检查：融合加速、重放与填充（Concept Check: Fusion Speedups, Replay, and Padding）"}
[检验理解]{.kicker}

用三个编译器设计情景检验你的理解：

1. 对 $R \times d$ 的 `float32` 矩阵，逐行 softmax 在即时模式下跑成 $5$ 个计算核：`m = max(x)`（1 次读），`y = x - m`（1 次读、1 次写），`e = exp(y)`（1 次读、1 次写），`s = sum(e)`（1 次读），`p = e / s`（1 次读、1 次写）。设每一行都放得进片上 SRAM，把 softmax 融成 1 个计算核，访存量的加速是多少？
2. 一步启动 $400$ 个小计算核，每个的主机派发时间是 $h = 8\,\mu\text{s}$，而 GPU 计算核的总执行时间是 $1.5\text{ ms}$。受哪一种情形限制，CUDA 图重放的最大加速是多少？
3. 单步只含一次 $8192 \times 8192$ 的 `bfloat16` 矩阵乘积。编译它能加速多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **加速 $\mathbf{4\times}$：** 5 个即时计算核做 $5\text{ reads} + 3\text{ writes} = 8 Rd$ 次搬运（忽略 $O(R)$ 的行标量）；单个融合的 SRAM 归约做 $1\text{ read} + 1\text{ write} = 2 Rd$ 次搬运（$8/2 = 4\times$）。
2. **开销受限：** 主机派发花费 $400 \times 8\,\mu\text{s} = 3.2\text{ ms} > 1.5\text{ ms}$。CUDA 图重放把主机派发收成一次启动，把步时间从 $3.2\text{ ms} \to 1.5\text{ ms}$ 缩短（**加速 $\approx 2.1\times$**）。
3. **$1.0\times$（没有加速）：** $8192^2$ 的 GEMM 已经在单个 cuBLAS 计算核里、靠近 $165\text{ TFLOP/s}$ 处计算受限；没有逐元素搬运可融合，也没有启动空隙可藏。
:::
:::

::: {.slide title="小结：图捕获、算子融合与重放（Summary: Graph Capture, Operator Fusion, and Replay）" only="pytorch"}
[要点]{.kicker}

| 编译器机制 | 目标情形 | 如何起作用 | 本章的具体基准 |
| :--- | :--- | :--- | :--- |
| **符号跟踪** | 前提 | 在形状/数据类型占位符上把 Python 跑一次（`TorchDynamo`） | 捕获静态循环；值分支需要 `torch.where` 或 `torch.cond` |
| **形状特化** | 前提 | 把分块大小特化到输入形状（`SymInt` 守卫） | 参差序列必须填充或分桶，以免重新编译 |
| **运算融合** | **带宽受限** | 把逐元素链与 SRAM 行归约收成 1 次 DRAM 读加 1 次写 | 8 运算 `gelu_ish` 的搬运从 $18 \to 2$ 个数组（**加速 $9\times$**） |
| **CUDA 图重放** | **开销受限** | 记下计算核启动描述符与指针；一次主机调用全部重放 | 宽度 256 的 60 层栈**加速 $7\times$** |
| **打平步数 $n^*$** | 代价核对 | $n^* = t_{\textrm{compile}} / (t_{\textrm{eager}} - t_{\textrm{compiled}})$ | 把数秒的编译代价摊到 $> 10^3$ 个训练步上 |
:::

::: {.slide title="小结：图捕获、算子融合与重放（Summary: Graph Capture, Operator Fusion, and Replay）" only="jax"}
[要点]{.kicker}

| 编译器机制 | 目标情形 | 如何起作用 | 本章的具体基准 |
| :--- | :--- | :--- | :--- |
| **符号跟踪** | 前提 | 在形状/数据类型占位符上把 Python 跑一次（`jaxpr`） | 捕获静态循环；值分支需要 `lax.select` 或 `lax.cond` |
| **形状特化** | 前提 | 把分块大小特化到输入形状（静态形状缓存） | 参差序列必须填充或分桶，以免重新编译 |
| **运算融合** | **带宽受限** | 把逐元素链与 SRAM 行归约收成 1 次 DRAM 读加 1 次写 | 8 运算 `gelu_ish` 的搬运从 $18 \to 2$ 个数组（**加速 $9\times$**） |
| **CUDA 图重放** | **开销受限** | 记下计算核启动描述符与指针；一次主机调用全部重放 | 宽度 256 的 60 层栈**加速 $30\times$** |
| **打平步数 $n^*$** | 代价核对 | $n^* = t_{\textrm{compile}} / (t_{\textrm{eager}} - t_{\textrm{compiled}})$ | 把数秒的编译代价摊到 $> 10^3$ 个训练步上 |
:::
