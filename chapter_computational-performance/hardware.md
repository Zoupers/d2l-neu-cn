# 硬件（Hardware）
:label:`sec_hardware`

上一节用两个常数刻画一块图形处理器（graphics processing unit, GPU）——它的峰值运算速率 $P$，以及它的内存带宽（memory bandwidth）$\beta$——并说明每字节做 $I$ 次浮点运算（floating-point operation, FLOP）的运算，最快只能跑到 $\min(P, I\beta)$。在 RTX 4090 上，bf16 矩阵乘的 $P = 165$ TFLOP/s，$\beta \approx 1$ TB/s：这张卡从内存读出一个字节的工夫，能做 165 次浮点运算。这两个数从哪里来，搬一个字节为什么比一次浮点运算慢这么多？

考虑用一个 10 亿参数（parameter）的 GPT（:numref:`sec_kv-cache`）一个词元（token）一个词元地生成文本。bf16 下它的权重（weight）占 2 GB，每生成一个词元都要把它们全部读一遍。一个词元的运算（$2 \times 10^9$ 次浮点运算）在张量核心（tensor core）上要 12 µs，而按达到的 0.9 TB/s 去读 2 GB 权重要 2.2 ms。因此单条流至多大约解码（decoding）450 词元/秒，运算单元有 99% 以上的时间是闲着的。

三件物理事实解释了这个差距：数据必须越过芯片之间的边界；片外的导线比片上的晶体管缩放得更慢；搬一个字节比拿它做运算要多耗几个数量级的能量。合在一起，它们说明脊点（ridge point）$P/\beta$ 为什么在几百这个量级，并且一代一代硬件还在升高。我们拿来算的例子，是跑本书笔记本（notebook）的那台工作站（workstation）（四块 RTX 4090，2026 年末）；:citet:`Hennessy.Patterson.2011` 深入讲计算机体系结构，:numref:`sec_hardware_buyers` 讨论怎么选硬件。

```{.python .input #hardware}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #hardware}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 内存层次（The Memory Hierarchy）
:label:`subsec_hw-bytes`

程序碰到的每一个字节，都住在一层层用容量换速度的内存里（:numref:`fig_memory_hierarchy`）。裸片（die）上的寄存器和静态随机存取内存（static random-access memory, SRAM）缓存大约装下 0.1 GB，送出几十 TB/s。GPU 裸片之外的动态随机存取内存（dynamic random-access memory, DRAM）——数据中心卡上的*高带宽显存*（high-bandwidth memory, HBM），消费级卡上则是 GDDR——以 1–8 TB/s 装下几十到几百 GB。主机（host）DRAM 在每个 CPU 插槽上大约 0.5 TB/s，装下几百 GB；NVMe 闪存以大约 14 GB/s 装下若干 TB；网络存储还要更远。

![2026 年末的内存层次。往下每一层装的字节多出几个数量级，每秒送出的字节也少掉几个数量级。](../img/mdl-perf-memory-hierarchy.svg)
:label:`fig_memory_hierarchy`

### 带宽与延迟（Bandwidth and Latency）

:numref:`fig_bandwidth_ladder` 把一次训练（training）作业的数据通路按将近三个数量级排开，从 14 GB/s（NVMe）到 8 TB/s（NVIDIA B200 的高带宽显存）。一条规则解释了每一级：**带宽（bandwidth）等于数据线的根数乘以每根线的比特率**。RTX 4090 用 384 根线、每根 21 Gb/s 去访问它的 GDDR6X 内存（约 1 TB/s），而它的 PCIe 4.0 ×16 插槽每个方向有 16 条通道、每条 16 Gb/s（32 GB/s）——每根线的速度大致相同，线却少了 $24\times$。

距离决定线的根数。高带宽显存的堆叠坐在 GPU 封装里，离裸片只有几毫米，用几千根短线连上；板级走线支撑得了几百根线，插槽或线缆则只有几十条通道。**每离开裸片一步，线的根数就砍掉大约一个数量级，带宽也跟着砍掉。** B200 以 8 TB/s 读高带宽显存，经 NVLink 5 以 0.9 TB/s 到达对等的 GPU（大约 36 条通道，每条 200 Gb/s），经 PCIe 5.0 以 64 GB/s 到达主机。

![一次训练作业所用数据通路的带宽，2026 年末。链路按一个方向计数。我们这台机器的内存链路和主机链路用橙色标出。](../img/mdl-perf-bandwidth-ladder.svg)
:label:`fig_bandwidth_ladder`

带宽管的是稳态的流量；*延迟*（latency）是第一个字节到达要花的时间（:numref:`fig_latency_ladder`，RTX 4090 的微基准来自 :citet:`Luo.Fan.Li.ea.2024`）。从 Python 派发（dispatch）出去的一次即时（eager）运算，要花 10–100 µs 的主机时间（其中硬件的计算核（kernel）启动（launch）是 1–5 µs）。10 µs 里 RTX 4090 能流过 10 MB，所以小运算由派发开销主导，而不是由内存或计算主导。

![对数尺度上的延迟。高亮的那一项，是从 Python 派发出去的一次框架（framework）运算的主机时间，计算核启动是其中的一部分。](../img/mdl-perf-latency-ladder.svg)
:label:`fig_latency_ladder`

延迟和带宽经由*访问模式*（access pattern）彼此作用。DRAM 只有在地址连续时才达得到额定带宽。让我们把一个 1 GiB 的 fp32 向量 `x[idx]` 聚集（gather）一次，`idx` 一次取恒等置换，一次取随机置换。GPU 内存以 32 字节的*扇区*（sector）传送数据，因此每一次随机的 4 字节读取都会把整个 32 字节的扇区取来，而下标向量和输出向量仍然顺序地流过（总共大约多搬 $3\times$ 的字节）。

```{.python .input #hardware-bandwidth-and-latency}
%%tab pytorch
n = 256 * 1024 * 1024
x = torch.randn(n, device=d2l.try_gpu())  # 1 GiB fp32
times = {}
for desc in ('identity', 'random'):
    idx = (torch.arange(n, device=x.device) if desc == 'identity' else
           torch.randperm(n, device=x.device))
    # Bytes per element: the index and the output stream; x is read as
    # 4 bytes in order, or as a whole 32-byte sector at a random address
    nbytes = idx.dtype.itemsize + 4 + (4 if desc == 'identity' else 32)
    times[desc] = d2l.Benchmark(lambda: x[idx]).time
    print(f'{desc:8s}: {1e3 * times[desc]:5.1f} ms, '
          f'{nbytes * n / times[desc] / 1e12:.2f} TB/s at {nbytes} B/element')
    del idx  # Free the 2 GiB index before making the next one
print(f'random / identity: {times["random"] / times["identity"]:.1f}x')
```

```{.python .input #hardware-bandwidth-and-latency}
%%tab jax
n = 256 * 1024 * 1024
x = jax.random.normal(d2l.get_key(), (n,))  # 1 GiB fp32
gather = jax.jit(lambda x, idx: x[idx])
times = {}
for desc in ('identity', 'random'):
    idx = (jnp.arange(n) if desc == 'identity' else
           jax.random.permutation(d2l.get_key(), n))
    # Bytes per element: the index and the output stream; x is read as
    # 4 bytes in order, or as a whole 32-byte sector at a random address
    nbytes = idx.dtype.itemsize + 4 + (4 if desc == 'identity' else 32)
    times[desc] = d2l.Benchmark(lambda: gather(x, idx)).time
    print(f'{desc:8s}: {1e3 * times[desc]:5.1f} ms, '
          f'{nbytes * n / times[desc] / 1e12:.2f} TB/s at {nbytes} B/element')
print(f'random / identity: {times["random"] / times["identity"]:.1f}x')
```

恒等聚集大约以 0.9 TB/s 流过，随机聚集则大约要 37 ms（慢 $8\text{--}11\times$），即便按每次读取都记满一个 32 字节的扇区来算，也只达到峰值带宽的三分之一。在 32 字节的扇区之外，DRAM 从已经打开的、几千字节的*行*（row）里供数；连续地址共用一个打开的行，随机地址则反复付出打开新行的延迟（并且打不中地址转换缓存）。

稠密（dense）的矩阵乘和嵌入（embedding）查找（每个词元读出连续的几千字节的一行）流得很顺。与之相对，细粒度的随机访问（稀疏矩阵、图遍历（graph traversal）、哈希表（hash table））只跑到 $\beta$ 的一个零头。更一般地，把一块连续的 $n$ 字节带上启动延迟 $\alpha$ 传过去，要花 $t(n) = \alpha + n/\beta$，并在 $n_{1/2} = \alpha\beta$ 处达到峰值带宽的一半 :cite:`Hockney.1994`。对一块 NVMe 盘（$\alpha \approx 50\text{--}100$ µs，$\beta = 14$ GB/s），$n_{1/2} \approx 1$ MB，所以盘上的数据集按兆字节规模的分片（shard）来打乱，而不是按单个样例。

## 运算与内存带宽（Compute and Memory Bandwidth）
:label:`subsec_hw-shoreline`

### 面积与周长（Area and Perimeter）

运算单元填满硅裸片的内部（按面积缩放，$O(n^2)$），而输入输出焊盘排在周长上，也就是*岸线*（shoreline）（按边长缩放，$O(n)$，:numref:`fig_shoreline`）。把晶体管做小有同样的效果：特征尺寸（feature size）减半时，逻辑密度变成四倍，而裸片边缘焊球的间距缩小得慢得多。

![运算是面积，输入输出是周长。把裸片的边长加倍，运算变成四倍，留给输入输出的地方只加一倍。](../img/mdl-perf-shoreline.svg)
:label:`fig_shoreline`

架构师用两种办法缓和岸线上的这个瓶颈（bottleneck）：

1. **硅中介层（silicon interposer）上的高带宽显存：** 把 DRAM 裸片竖直堆在 GPU 裸片旁边，用几千根又短又密的中介层导线换掉板上那几百根走线（于是 B200 有 8 TB/s，而一个 CPU 插槽大约只有 0.5 TB/s）。
2. **多裸片封装：** 因为光刻把单块裸片的面积封在*光刻场极限*（reticle limit）（约 $858\,\textrm{mm}^2$）上，B200 这样的旗舰加速器（accelerator）把两块顶到光刻场极限的裸片做进同一个封装，把周长加倍，以便放下八叠高带宽显存。

### 世代趋势（Generational Trends）

从 V100（2017）经 A100、H100 到 B200（2024），在 NVIDIA 的数据中心世代里，稠密的 16 位 FLOP/s 每代大约增长 $2.6\times$，内存带宽大约 $2.0\times$，容量大约 $1.8\times$ :cite:`Gholami.Yao.Kim.ea.2024`。于是脊点从 V100 上的 139 FLOP/字节翻倍，到 H100 上的 295（B200 上是 281）：强度为 200 FLOP/字节的运算，在 V100 上是计算受限（compute-bound）的，在 H100 或 B200 上却是带宽受限（bandwidth-bound）的。

### 每次运算的能量（Energy per Operation）
:label:`subsec_hw-energy`

功耗给带宽加上第二道硬顶。在 45 nm 的 CMOS 工艺里（:numref:`fig_energy_ladder`，:citet:`Horowitz.2014`），一次 fp32 乘法耗 3.7 pJ，一次 8 位整数加法耗 0.03 pJ，而从片外 DRAM 读 64 位要 1.3–2.6 nJ——大约是 **500 次 fp32 乘法**的能量。片上 SRAM 的读取落在两者之间（视距离而定，10–100 pJ）。现代工艺节点把所有这些数都缩小了，层次本身却不变：搬数据比拿数据做运算费的能量多得多。计算核融合（kernel fusion）、更窄的数制，以及激活（activation）重计算（recomputation），省电的理由和它们省时间的理由完全一样。

![45 nm 工艺里每次运算的能量。一次 64 位的 DRAM 读取，大约相当于 500 次 fp32 乘法。](../img/mdl-perf-energy-ladder.svg)
:label:`fig_energy_ladder`

## 图形处理器（The GPU）
:label:`subsec_hw-gpu`

### 流式多处理器（Streaming Multiprocessors）

GPU 把裸片面积献给几千个运算单元，组织成*流式多处理器*（streaming multiprocessor, SM；RTX 4090 上有 128 个）。每个流式多处理器以 32 个为一组、锁步（lockstep）地执行线程，这样的一组叫做*线程束*（warp）。它并不靠巨大的缓存去掩盖 DRAM 的延迟，而是每个周期换一批线程束，好让别的线程束在那些停下来等内存的线程束等待时继续算。

按 Little 定律（Little's law） :cite:`Little.1961`，要让一条带宽 $\beta = 1.0$ TB/s 的内存管道在 250 ns 的延迟上保持充满，任何时刻都得有 $1.0\,\textrm{TB/s} \times 250\,\textrm{ns} \approx 250$ KB 在途（in flight）（每个流式多处理器大约 2 KB，也就是每个流式多处理器 16 个线程束，每个线程都在等一次 4 字节的加载）。暴露出的并行度太少、维持不了 250 KB 在途的计算核，就变成延迟受限（latency-bound），而不再是带宽受限。

### 张量核心与数制（Tensor Cores and Number Formats）

*张量核心*在一条指令里把小块矩阵瓦片（tile）乘起来再累加，把取指令和译码的开销摊到整块瓦片上，很像 TPU 的脉动阵列（systolic array） :cite:`Kung.1988,Jouppi.Young.Patil.ea.2017`。在 H100 上，bf16 张量核心给出 989 TFLOP/s，标量 fp32 是 67 TFLOP/s（$15\times$）；在消费级的 RTX 4090 上，这个比是 $2\times$。

我们可以直接从规格导出 RTX 4090 的峰值吞吐（throughput）：128 个流式多处理器 $\times$ 128 个 fp32 单元 $= 16{,}384$ 个单元，在 2.52 GHz 加速时钟（boost clock）下，每个周期做一次融合乘加（fused multiply-add）（2 次浮点运算）：

$$
P_\textrm{fp32} = 16{,}384 \times 2 \times 2.52 \times 10^{9}\ \textrm{s}^{-1}
\approx 82.6\ \textrm{TFLOP/s}.
$$

它的张量核心跑 tf32 时同样是 82.6 TFLOP/s，bf16（累加用 fp32）是 $2\times = 165.2$ TFLOP/s，fp8 名义上是 $4\times = 330.4$ TFLOP/s。本章测量 tf32 和 bf16 的速率；fp8 的速率是一个名义数字，我们的代码都不会去跑它。

![按比特画出来的浮点格式。fp32、tf32 和 bf16 共用一个 8 位指数（exponent），因此动态范围相同。tf32 是张量核心的一种计算模式，它的值仍以 32 位存储；除此以外，每往下走一档，每个值的字节就减半。](../img/mdl-perf-float-formats.svg)
:label:`fig_float_formats`

如 :numref:`fig_float_formats` 所示，把格式变窄，在屋顶线（roofline）上有两个效果：

1. **宽度减半，搬动的字节就减半**（带宽受限的计算核最快可以快到 $2\times$，权重存储也减半），tf32 除外：它在张量核心里对 19 位的值（10 位尾数（mantissa））做计算，在内存里仍存储 32 位浮点数。
2. **宽度减半，通常把张量核心的计算屋顶 $P$ 加倍。**

8 位及更窄的格式需要显式的缩放因子（scale factor）。fp8 对前向（forward）的激活和权重用 E4M3，对梯度（gradient）用 E5M2，缩放按张量或按块来做 :cite:`Micikevicius.Stosic.Burgess.ea.2022`。到了 4 位（fp4 / E2M1，只编码从 $-6$ 到 $6$ 的 15 个值），按张量的缩放在离群值（outlier）上会失败，于是硬件采用*微缩放*（microscaling）——每 16 个元素（NVFP4）或每 32 个元素（OCP MX）共用一个缩放 :cite:`Rouhani.Zhao.More.ea.2023`。

### 加速器规格（Accelerator Specifications）

:numref:`tab_gpu_specs` 比较两块数据中心 GPU 和两张消费级卡。

:四块部署很广的 GPU。加速时钟下、带 fp32 累加的稠密张量核心吞吐，单位是 TFLOP/s（TF）。两张消费级卡的 fp8 和 fp4 两项是名义值：fp8 是 bf16 速率的两倍，RTX 5090 的 fp4 一项沿用厂商的标题数字，不是测量。链路按一个方向计数。
:label:`tab_gpu_specs`

| | H100 SXM | B200 | RTX 4090（我们的） | RTX 5090 |
|---|---|---|---|---|
| 内存 $C$ | 80 GB HBM3 | 180 GB HBM3e | 24 GB GDDR6X | 32 GB GDDR7 |
| 内存带宽 $\beta$ | 3.35 TB/s | 8 TB/s | 1.0 TB/s | 1.8 TB/s |
| bf16 | 989 TF | 2,250 TF | 165 TF | 210 TF |
| fp8 | 1,979 TF | 4,500 TF | 330 TF | 419 TF |
| fp4 | — | 9,000 TF | — | 1,676 TF |
| 脊点（bf16） | 295 FLOP/B | 281 FLOP/B | 164 FLOP/B | 117 FLOP/B |
| 到其他 GPU 的链路 | NVLink 4，450 GB/s | NVLink 5，900 GB/s | 经主机的 PCIe 4.0 ×16，$\le 32$ GB/s | 经主机的 PCIe 5.0 ×16，$\le 64$ GB/s |
| 功耗 | 700 W | 1,000 W | 450 W | 575 W |

## GPU 之外的数据通路（Data Paths outside the GPU）

### 主机（The Host）
:label:`subsec_hw-cpu`

GPU 在做运算的时候，主机 CPU 仍做三件可能把训练卡住的事：派发计算核（每次调用一次 $h$）、跑数据加载和预处理的流水线（pipeline），以及把主机到设备（device）的传输经 PCIe 暂存起来。

GPU 的直接内存访问（direct memory access, DMA）*复制引擎*（copy engine）只有从页锁定的（*锁页*（pinned））主机内存出发，才能在流式多处理器计算的同时经 PCIe 传数据。从普通的*可分页*（pageable）内存传，必须先由 CPU 复制进一块内部的锁页暂存缓冲区。让我们比较一个 256 MiB 数组的可分页传输速率和锁页传输速率。

```{.python .input #hardware-the-cpu-s-role}
%%tab pytorch
x_pageable = torch.randn(64 * 1024 * 1024)  # 256 MiB on the host
x_pinned = x_pageable.pin_memory()
gpu = d2l.try_gpu()
for desc, src in [('pageable', x_pageable), ('pinned', x_pinned)]:
    t = d2l.Benchmark(lambda: src.to(gpu, non_blocking=True)).time
    print(f'{desc}: {src.nbytes / t / 1e9:.1f} GB/s')
```

```{.python .input #hardware-the-cpu-s-role}
%%tab jax
x_pageable = np.random.default_rng().standard_normal(
    64 * 1024 * 1024, dtype=np.float32)  # 256 MiB on the host
gpu = jax.devices()[0]
on_gpu = jax.sharding.SingleDeviceSharding(gpu, memory_kind='device')
x_pinned = jax.device_put(x_pageable, jax.sharding.SingleDeviceSharding(
    gpu, memory_kind='pinned_host'))
for desc, src in [('pageable', x_pageable), ('pinned', x_pinned)]:
    t = d2l.Benchmark(
        lambda: jax.device_put(src, on_gpu).block_until_ready()).time
    print(f'{desc}: {src.nbytes / t / 1e9:.1f} GB/s')
```

锁页传输达到大约 23 GB/s——大约是 PCIe 4.0 ×16 那 32 GB/s 理论上限的四分之三，并且比 GPU 内存慢 $40\times$——可分页传输还要更慢，因为多了一次主机内存里的复制。放得进 GPU 内存的数据集应当留在设备上；从主机流过来的小批量（minibatch）应当用锁页的主机内存，并与计算重叠（overlap）。

:begin_tab:`pytorch`
`pin_memory=True` 的 `DataLoader` 把它的小批量暂存在锁页内存里。
:end_tab:

:begin_tab:`jax`
以 `'pinned_host'` 这种内存种类放上去的数组，住在锁页内存里。
:end_tab:

### GPU 之间的链路（Links between GPUs）
:label:`subsec_hw-interconnects`

数据中心 GPU 经专用的 NVLink 织物通信（H100 上每个方向 450 GB/s，B200 上 900 GB/s）。消费级的 RTX 4090 既没有 NVLink，也没有 PCIe 的对等（peer-to-peer, P2P）访问：如 :numref:`fig_pcie_topology` 所示，在我们这台四 GPU 的工作站上，GPU 之间的每一个字节都必须沿一条 PCIe 4.0 链路上行，穿过主机 DRAM，再沿另一条下去，于是 GPU 到 GPU 的传输被封在大约 23 GB/s 的锁页复制速率上（比 NVLink 5 慢 $40\times$）。

![我们的机器，按 `nvidia-smi topo` 所报告的那样：四块 RTX 4090 两两一组，挂在两座 PCIe 主机桥后面，既没有对等访问，也没有 NVLink。高亮的路径是每一个字节从一块 GPU 到另一块所走的路线。](../img/mdl-perf-pcie-topology.svg)
:label:`fig_pcie_topology`

对我们这个 10 亿参数的 GPT（$S = 4$ GB 的 fp32 梯度），按 23 GB/s 把梯度搬一次，在我们的工作站上至少要 0.17 s，而经 NVLink 5 不到 5 ms——已经超过按峰值 bf16 吞吐做一个 8,192 个词元的步时、那 0.3 s 计算时间的一半。

## 屋顶线上的工作负载（Workloads on the Roofline）
:label:`subsec_hw-two-workloads`

语言模型的推理（inference）横跨两种情形（regime）（:numref:`subsec_kv-cache-prefill-decode`）。*预填充*（prefill）并行处理一条有 $n$ 个词元的提示（prompt），强度达到 $I \approx n$（高到层的宽度为止），并跑在计算屋顶上。*解码*每一步生成一个词元，读出全部 $2N$ 字节的 bf16 权重，再加上键值缓存（key–value cache, KV cache），强度是 $I \approx 1$ FLOP/字节。

### 单流解码与成批解码（Single-Stream and Batched Decoding）

因为单流解码是带宽受限的，它的词元速率被下式限住：

$$
\textrm{tokens/s} \;\lesssim\;
\frac{\beta}{\textrm{bytes per token}} \;=\;
\frac{\beta}{2N + \textrm{KV bytes}}.
$$
:eqlabel:`eq_hw_decode_bound`

当一个模型（model）的权重填满一张卡的内存容量 $C$ 时，单流解码速率的上限就是*内存扫过时间*（memory sweep time）$C/\beta$ 的倒数：把 GPU 的 DRAM 每一个字节读一遍所需要的时间。:numref:`tab_gpu_specs` 里的四块 GPU，容量和带宽相差 $7\text{--}8\times$，可 $C/\beta$ 都停在 **20 ms** 附近（H100 和 RTX 4090 上是 24 ms，B200 上是 22.5 ms，RTX 5090 上是 18 ms）。因此，任何一个把自己所在的 GPU 填满的稠密模型，无论是在消费级卡上还是在旗舰数据中心 GPU 上，单流解码都大约是 40–55 词元/秒。这个界假定每一个词元都读每一个权重。混合专家（mixture of experts, MoE）模型（:numref:`sec_moe`）只读路由器（router）为一个词元选中的那些专家（expert），所以它解码得比 $C/\beta$ 所暗示的更快。

把 $B$ 条并发序列（sequence）做成一批，就把权重的读取摊到 $B$ 个词元上，把权重的强度提高到 $I \approx B$ FLOP/字节，直到 $B$ 到达脊点（如 :numref:`subsec_perf-roofline-test` 所测），不过每条序列仍然要读它自己的键值缓存（:numref:`subsec_kv-cache-batching`）。

### 经验法则（Rules of Thumb）

:numref:`tab_rules_of_thumb` 汇总了本章其余部分用到的关键硬件常数。

:经验法则：:numref:`tab_gpu_specs` 里那些部署很广的 GPU 上的特征数量级（最新的数据中心部件会超出上端），它们在我们这台机器上的值（四块 RTX 4090，没有对等访问），以及每一项为什么要紧。
:label:`tab_rules_of_thumb`

| 量 | 典型数量级 | 我们的机器 | 为什么要紧 |
|---|---|---|---|
| 每次调用的主机时间，$h$ | 10 µs 到 0.1 ms | 13–100 µs（:numref:`sec_perf_model`） | 小运算维持不住 GPU 忙碌 |
| 峰值 bf16 速率，$P$ | 0.17–2.3 PFLOP/s | 165 TFLOP/s | 大矩阵乘的速度上限 |
| GPU 内存带宽，$\beta$ | 1–8 TB/s | 约 0.9 TB/s（额定 1.0） | 逐元素（elementwise）运算和解码的速度上限 |
| 脊点，$P/\beta$ | 120–300 FLOP/字节 | 164 FLOP/字节 | 低于它，时间由内存带宽决定 |
| 扫过时间，$C/\beta$ | 约 20 ms | 24 ms | 放得下的最大稠密模型，单流解码约 40–55 词元/秒 |
| 主机到设备，锁页 | 32–64 GB/s（PCIe 4/5） | 约 23 GB/s | 把训练数据留在设备上，或放在锁页内存里 |
| GPU 到 GPU | 450–900 GB/s（NVLink） | 经主机 $\le 23$ GB/s（:numref:`sec_multi_gpu`） | 决定每一次梯度交换的时间 |
| 每个参数的字节（Adam） | 16（fp32），18（混合） | 16–18 | 决定多大的模型放得下（:numref:`sec_memory_precision`） |
| 解码时每个词元的字节 | $2N$ + 键值缓存（bf16） | | 词元/秒 $\lesssim \beta / \textrm{bytes per token}$ |

## 小结

带宽是线的根数乘以每根线的速率。因为导线沿裸片的周长出去，而运算单元填满它的面积——也因为片外搬数据比算术多耗几百倍的能量——脊点 $P/\beta$ 落在每字节几百次浮点运算，并且跨着硬件的世代往上升。内存从打开的 DRAM 行里传送 32 字节的扇区，所以细粒度的随机读取只达到 $\beta$ 的一个零头；要把 $\beta$ 喂饱，就得有 $\beta \times \textrm{latency}$ 这么多字节经由线程束留在途中。更窄的数制把访存量（memory traffic）减半，并且通常把 $P$ 加倍。最后，单流解码被 $\beta / (2N + \textrm{KV bytes})$ 限住；因为现代 GPU 上的内存扫过时间 $C/\beta$ 大约是 20 ms，任何一张卡上放得下的最大稠密模型，单流解码大约都是 40–55 词元/秒。

## 练习

1. [code] **延迟与带宽，测出来。** ● 块传输模型 $t(n) = \alpha + n/\beta$，$n_{1/2} = \alpha\beta$（:numref:`subsec_hw-bytes`），描述的是一次同步调用。
    1. 对 :numref:`subsec_perf-regimes` 里的逐元素乘法 `x * 1.5`，取 $\alpha = h$，并从你在 :numref:`sec_perf_model` 里的测量取 $\beta$，预言 $n_{1/2}$。
    1. 对从 1 MB 到 2 GB 的张量尺寸给 `x * 1.5` 计时，在双对数坐标上把达到的带宽对尺寸作图，并把情形的转换与 :numref:`fig_latency_ladder` 以及 :numref:`fig_memory_hierarchy` 里片上二级缓存的容量联系起来。
    1. 把 :numref:`subsec_hw-cpu` 的主机到设备测量，对从 4 KB 到 256 MB 的传输重做一遍，并拟合 $\alpha$ 和渐近带宽。

2. **线与速率。** :numref:`subsec_hw-bytes` 把带宽写成线的根数乘以每根线的速率。
    1. 一条 DDR5-6400 内存条（DIMM）有 64 根数据线，每根 6.4 Gb/s。一叠 HBM3e 有 1,024 根数据线，B200 带八叠。计算一条内存条的带宽、一个 0.5 TB/s 的 CPU 插槽需要多少条内存条，以及 :numref:`tab_gpu_specs` 里 B200 的 8 TB/s 所隐含的每根线的数据速率。CPU 插槽和 B200 之间的差距，是哪一个因素造成的？
    1. B200 的两块裸片各自挨着八叠高带宽显存里的四叠。若每块裸片上的流式多处理器以合计 8 TB/s、同样频繁地读内存的两半，封装内的桥在每个方向上必须承担多大的带宽？

3. **供不上的输入流水线。** 设一次训练作业的 GPU 计算每秒能处理 2 GB 解码后的图像。每个 CPU 工作进程跑两个前后相接的阶段：以 1 GB/s 从 NVMe 读取压缩后的 JPEG（这是压缩后的速率），以及在一个 CPU 核上以 0.3 GB/s 把它们解码（解码后的输出，尺寸膨胀 $8\times$）。训练循环接着在计算之前，以 12 GB/s 把每一个解码后的批量从可分页的主机内存同步地复制到 GPU。
    1. 一个工作进程以什么速率（解码后的字节/秒）交出批量，是哪一个阶段卡住了？
    1. 要喂饱 GPU，需要多少个并行的工作进程？
    1. 同步的可分页复制把每一步拉长了多大的比例？换成 24 GB/s 的异步锁页内存复制，这一点又会怎样改变？

4. **一条链路的脊点。** 脊点 $P/\beta$ 对任何带宽为 $\beta$ 的数据通路都适用：它数的是一个字节穿过这条通路的同时，设备能执行多少次浮点运算。
    1. 计算 bf16 下的 $P/\beta$：RTX 4090 对自己的 DRAM，以及对那条 23 GB/s、经主机中转（host-staged）的 GPU 到 GPU 通路；B200 对自己的高带宽显存，以及对 NVLink 5 的一个方向（900 GB/s）。
    1. 在数据并行（data parallelism）的训练里（:numref:`sec_multi_gpu`），每块 GPU 持有一个有 $N$ 个参数的模型，每一步处理 $T$ 个词元，每个词元大约 $6N$ 次浮点运算，并用一次全归约（allreduce）把 bf16 梯度求和，每块 GPU 大约送出 $4N$ 字节。在没有重叠时，证明通信所花的时间不超过计算，当且仅当 $T$ 超过一个与这条链路的脊点成比例、而与 $N$ 无关的门槛。
    1. 对 NVLink 5、对 23 GB/s 的锁页复制速率，以及对我们工作站上默认的、经主机中转的 NCCL 所达到的 2.4 GB/s（:numref:`sec_multi_gpu_concise`），算出这个词元数的门槛。

5. **受启动限制（launch-bound）的解码。** 在即时执行的单流解码里，CPU 在 GPU 读取这一块的权重时，启动每一个块的每一个计算核。设 $L$ 个宽度为 $d$ 的块，各自持有 $12d^2$ 个 bf16 权重，并且每个词元以每个计算核 $h = 8$ µs 的主机时间启动 $K = 12$ 个计算核。
    1. 证明是主机启动时间还是权重读取时间卡住，与 $L$ 无关，并求出 RTX 4090 上和 B200 上的交叉宽度 $d^*$。
    1. 在 RTX 4090 上对 GPT-2 Small（$d = 768$，$L = 12$）把两个界都算出来。哪一个界卡住了？
    1. $d^*$ 从 RTX 4090 移到 B200，对于在更快的 GPU 上做 CUDA 图的捕获并重放（capture-and-replay）（:numref:`sec_compilation`），意味着什么？

6. [code] **按块打乱的聚集。** ● 重做 :numref:`subsec_hw-bytes` 的聚集基准，但不再置换单个元素，而是对 $k \in \{1, 2, 4, \ldots, 1024\}$ 置换连续 $k$ 个元素组成的块。把达到的带宽对以字节计的块大小作图，并把发生交叉的那个尺寸，与 32 字节的扇区大小以及 DRAM 行的千字节尺度相比较。

7. **延迟隐藏。** ● 把 Little 定律（:numref:`subsec_hw-gpu`）用到隐藏内存延迟上：
    1. 计算要在 250 ns 的延迟上喂饱 B200 那 8 TB/s 的高带宽显存、需要多少字节在途，并与 RTX 4090 的 250 KB 比较。带宽按代大约增长 $2\times$，而 DRAM 延迟几乎不变，这对计算核必须暴露出来的并行度意味着什么？
    1. 在指针追逐（pointer chasing）里，每一次加载的地址都依赖于上一次加载，因此每条链上只有一个请求在途。在一台 DDR5 延迟为 90 ns、缓存行（cache line）为 64 字节的 CPU 上，计算单条链的带宽，以及要喂饱一个 0.5 TB/s 的插槽需要多少条互相独立的链。

[讨论](https://d2l.discourse.group/t/36788)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §13.2]{.kicker}

硬件解剖：CPU、GPU、张量核心与内存层次（Hardware Anatomy: CPUs, GPUs, Tensor Cores, and Memory Hierarchy）<br>**内存层次 · 线数与岸线 · 扇区访问 · 流式多处理器与张量核心 · PCIe 与 NVLink · 解码的扫过时间**
:::
:::

::: {.slide title="一台 165 TFLOP/s 的 GPU 为什么每秒只解码 450 个词元（Why a 165-TFLOP/s GPU Decodes Only 450 Tokens/s）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **运算时间（$12\,\mu\text{s}$）：** 一个 10 亿参数的 GPT 上，每个词元执行 $2N = 2 \times 10^9\text{ FLOPs}$，按 $165\text{ TFLOP/s}$ 要 $12\,\mu\text{s}$。
- **内存传输时间（$2.2\text{ ms}$）：** 按 $0.9\text{ TB/s}$ 把全部 $2\text{ GB}$ 的 `bf16` 权重从 GDDR6X 流过去要 $2.2\text{ ms}$——将近长 **$200\times$**。
- **吞吐上限（约 $450\text{ 词元/秒}$）：** 单流解码让张量核心有 $99\%$ 以上的时间闲着。
:::

::: {.col .fig .big}
@fig:ch13-perf-decode-bottleneck
:::
:::
:::

::: {.slide title="内存层次：用容量换带宽（The Memory Hierarchy: Trading Capacity for Bandwidth）"}
[内存层次]{.kicker}

![](../img/mdl-perf-memory-hierarchy.svg){height=400px}

- **裸片上的寄存器与 SRAM（$L_1$/共享，$L_2$）：** 在离算术逻辑单元（arithmetic logic unit, ALU）几毫米的地方装下约 $0.1\text{ GB}$，送出几十 $\text{TB/s}$。
- **裸片外的 GPU DRAM（GDDR6X / HBM3e）以及更远：** 容量按数量级增长（$24\text{--}180\text{ GB}$ 的 DRAM，到几百 GB 的主机内存，再到以 TB 计的 NVMe），而每跨过一道边界，带宽就按数量级下降。
:::

::: {.slide title="带宽等于线的根数乘以每根线的比特率（Bandwidth Equals Wire Count Times Bit Rate per Wire）"}
[物理带宽]{.kicker}

::: {.cols .vc}
::: {.col .fig}
![](../img/mdl-perf-bandwidth-ladder.svg){height=460px}
:::

::: {.col}
- **导线定律：** $\text{BW} = N_{\text{wires}} \times r_{\text{wire}}$（数据线的根数乘以每根线的比特率）。
- **RTX 4090 的 GDDR6X 对 PCIe 4.0 $\times 16$：** 内存用 $384\text{ 根线} \times 21\text{ Gb/s} \approx 1.0\text{ TB/s}$；PCIe 每个方向用 $16\text{ 条通道} \times 16\text{ Gb/s} = 32\text{ GB/s}$——每根线的速度相近，线却少了 **$24\times$**。
- **距离决定线的根数：** 每离开硅裸片一步（高带宽显存的中介层，到印制板走线，再到 PCIe 插槽或线缆），线的密度和带宽大约砍掉 $10\times$。
:::
:::
:::

::: {.slide title="延迟的阶梯：从寄存器周期到 Python（The Latency Ladder: From Register Cycles to Python）"}
[访问延迟]{.kicker}

::: {.cols .vc}
::: {.col .fig}
![](../img/mdl-perf-latency-ladder.svg){height=450px}
:::

::: {.col}
- **带宽对延迟：** 带宽管稳态的流量；延迟 $\alpha$ 是第一个字节到达之前的等候。
- **片上对片外：** 寄存器和 SRAM 的读取是纳秒级（$10\text{--}30\text{ ns}$）；片外 GPU DRAM 大约 $250\text{ ns}$。
- **Python 派发（$10\text{--}100\,\mu\text{s}$）：** 从 Python 启动一次即时运算，比一次 DRAM 读取长 $40\text{--}400\times$——这段时间够 RTX 4090 流过 $10\text{ MB}$ 的数据。
:::
:::
:::

::: {.slide title="顺序流过，还是随机的 32 字节扇区读取（Sequential Streaming vs. Random 32-Byte Sector Reads）"}
[访问模式]{.kicker}

GPU 的 DRAM 只有在顺序、合并（coalesced）的地址上才达得到额定带宽 $\beta$。下面我们用恒等置换和随机置换，去聚集一个 $1\text{ GiB}$ 的 `float32` 数组 `x[idx]`：

@!hardware-bandwidth-and-latency

::: {.d2l-note .warn}
**随机聚集为什么在速度上丢掉 $8\text{--}10\times$：** 内存事务取的是 **32 字节的扇区**（一次随机的 4 字节读取浪费掉 32 字节里的 28 字节），而且随机地址反复打不中已经打开的、千字节尺度的 **DRAM 行**和地址转换缓存。
:::
:::

::: {.slide title="块传输与半带宽规模 n_1/2（Block Transfers and Half-Bandwidth Size n_1/2）"}
[Hockney 传输模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$t(n) \;=\; \alpha + \frac{n}{\beta}, \qquad \beta_{\textrm{eff}}(n) \;=\; \frac{\beta}{1 + \alpha\beta / n}$$

- **半性能规模（$n_{1/2} = \alpha\beta$）：** 传输时间 $n/\beta$ 等于启动延迟 $\alpha$ 时的载荷大小，此时达到 $\frac{1}{2}\beta$。
- **NVMe 盘上的打乱（$\alpha \approx 70\,\mu\text{s}$，$\beta = 14\text{ GB/s}$）：** $n_{1/2} \approx \mathbf{1\text{ MB}}$；随机的 $4\text{ KB}$ 读取浪费掉盘带宽的 $99\%$ 以上，所以数据集必须按兆字节的分片来存放。
:::

::: {.col .fig}
@fig:ch13-perf-hockney-transfer
:::
:::
:::

::: {.slide title="岸线瓶颈：运算是面积，输入输出是边（The Shoreline Bottleneck: Compute Is Area, I/O Is Edge）"}
[硅片几何]{.kicker}

::: {.cols .vc}
::: {.col .fig}
![](../img/mdl-perf-shoreline.svg){height=420px}
:::

::: {.col}
- **面积对周长的缩放：** 逻辑晶体管填满裸片内部（$O(L^2)$），而片外输入输出焊盘排在裸片周长，也就是*岸线*上（$O(L)$）。
- **硅中介层上的高带宽显存：** 把 DRAM 裸片竖直堆在 GPU 旁边，用几千根微米尺度的中介层导线连上，给 B200 带来 $8\text{ TB/s}$（CPU 的 DDR5 通道大约只有 $0.5\text{ TB/s}$）。
- **多裸片封装：** 把两块顶到光刻场极限的裸片（各约 $858\text{ mm}^2$）接在一起，岸线加倍，才放得下八叠高带宽显存。
:::
:::
:::

::: {.slide title="世代缩放：运算长得比带宽快（Generational Scaling: Compute Outgrows Bandwidth）"}
[硬件趋势]{.kicker}

::: {.cols .vc}
::: {.col}
- **不成比例的缩放（2017–2024）：** 从 V100 到 A100、H100、B200，16 位张量核心的峰值 $P$ 增长了 $18\times$，而高带宽显存带宽 $\beta$ 增长了 $8.9\times$。
- **翻倍的脊点（$I^* = P/\beta$）：** 要让运算饱和，强度门槛从 $139\text{ FLOP/B}$（V100）升到 $281\text{--}295\text{ FLOP/B}$（B200/H100）。
- **对系统的后果：** 强度 $I = 200\text{ FLOP/B}$ 的运算，在 V100 上是计算受限的，在 H100 和 B200 上则是**带宽受限**的。
:::

::: {.col .fig .big}
@fig:ch13-perf-generational-ridge
:::
:::
:::

::: {.slide title="搬字节与做算术的能量代价（The Energy Cost of Moving Bytes vs. Arithmetic）"}
[功耗与能量]{.kicker}

::: {.cols .vc}
::: {.col .fig}
![](../img/mdl-perf-energy-ladder.svg){height=380px}
:::

::: {.col}
- **片外内存主导功耗：** 在 $45\text{ nm}$ 的 CMOS 里（Horowitz，2014），一次 `fp32` 乘法耗 $3.7\text{ pJ}$，而从片外 DRAM 读 $64\text{ 位}$ 要 $1.3\text{--}2.6\text{ nJ}$——大约是 **500 次 `fp32` 乘法**。
- **片上 SRAM 便宜 $20\text{--}100\times$**（$10\text{--}100\text{ pJ}$）。
- **功耗给带宽封顶：** 每一种省下内存访存量的办法（算子融合、更窄的格式、片上分块），省瓦特的物理理由和它省毫秒的理由完全一样。
:::
:::
:::

::: {.slide title="流式多处理器与延迟隐藏（Streaming Multiprocessors and Latency Hiding）"}
[GPU 的执行模型]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{Bytes in flight} \;=\; \beta \times \textrm{latency} \;\approx\; 250\textrm{ KB}$$

- **零开销的线程束切换：** $128$ 个流式多处理器中的每一个，都以 32 个线程为一束的**线程束**执行，每当一束停在一次 $250\text{ ns}$ 的 DRAM 加载上，就在每个周期换到驻留的另一束。
- **Little 定律的占用率（occupancy）下限：** 维持 $1.0\text{ TB/s}$ 需要至少 $250\text{ KB}$ 在途（每个流式多处理器大约 16 个活跃线程束在发出 4 字节的加载）；太小的网格掩盖不了 DRAM 延迟。
:::

::: {.col .fig}
@fig:ch13-perf-sm-latency-hiding
:::
:::
:::

::: {.slide title="从流式多处理器、时钟和张量核心导出峰值 FLOP/s（Deriving Peak FLOP/s from SMs, Clock, and Tensor Cores）"}
[张量核心]{.kicker}

::: {.cols .vc}
::: {.col}
$$P_{\textrm{fp32}} \;=\; 128 \times 128 \times 2 \times 2.52\textrm{ GHz} \;\approx\; 82.6\textrm{ TFLOP/s}$$

- **脉动的瓦片乘法器：** 张量核心把取指令和寄存器访问摊到矩阵瓦片上，一条指令里做完，并用 `fp32` 累加。
- **吞吐随精度缩放：** `tf32` 达到 $82.6\text{ TFLOP/s}$（$1\times$），`bf16`/`fp16` 加倍到 $165.2\text{ TFLOP/s}$（$2\times$），`fp8` 再加倍到 $330.4\text{ TFLOP/s}$（$4\times$）。
:::

::: {.col .fig}
@fig:ch13-perf-tensor-core-math
:::
:::
:::

::: {.slide title="浮点格式：指数范围与精度（Floating-Point Formats: Exponent Range and Precision）"}
[数制]{.kicker}

![](../img/mdl-perf-float-formats.svg){height=320px}

- **为什么训练里 `bfloat16` 取代了 `float16`：** `fp32`、`tf32` 和 `bf16` 都共用一个 **8 位指数**（动态范围约 $10^{\pm 38}$），所以 `bf16` 不需要损失缩放（loss scaling）。
- **屋顶线上的双重好处：** 位宽往下降一档（`tf32` 除外，它在 DRAM 里仍按 32 位的 `fp32` 存储）既把**搬动的内存字节减半**，又把**张量核心的 $P$ 加倍**。8 位以下的格式（`fp8`、`fp4`）需要按张量或按块（16–32 个元素）做微缩放。
:::

::: {.slide title="数据中心 GPU 与消费级 GPU 的规格（Data-Center vs. Consumer GPU Specifications）"}
[加速器比较]{.kicker}

把两块旗舰数据中心 GPU 和两张消费级卡放在一起，就看得出消费级卡在容量、带宽和多 GPU 互连上让出了什么：

| 规格 | H100 SXM | B200 | RTX 4090（我们的） | RTX 5090 |
| :--- | :---: | :---: | :---: | :---: |
| **内存容量（$C$）** | $80\text{ GB HBM3}$ | $180\text{ GB HBM3e}$ | $24\text{ GB GDDR6X}$ | $32\text{ GB GDDR7}$ |
| **内存带宽（$\beta$）** | $3.35\text{ TB/s}$ | $8.0\text{ TB/s}$ | $1.01\text{ TB/s}$ | $1.79\text{ TB/s}$ |
| **`bfloat16` 张量核心（$P$）** | $989\text{ TFLOP/s}$ | $2{,}250\text{ TFLOP/s}$ | $165.2\text{ TFLOP/s}$ | $209.5\text{ TFLOP/s}$ |
| **`fp8` / `fp4` 张量核心** | $1{,}979$ / — | $4{,}500$ / $9{,}000$ | $330.4$ / — | $419$ / $1{,}676$ |
| **脊点（$I^*$，`bf16`）** | $295\text{ FLOP/B}$ | $281\text{ FLOP/B}$ | $164\text{ FLOP/B}$ | $117\text{ FLOP/B}$ |
| **GPU 间链路（单向）** | NVLink 4（$450\text{ GB/s}$） | NVLink 5（$900\text{ GB/s}$） | PCIe 4.0（$\le 32\text{ GB/s}$） | PCIe 5.0（$\le 64\text{ GB/s}$） |
:::

::: {.slide title="主机到设备的传输：可分页内存与锁页内存（Host-to-Device Transfers: Pageable vs. Pinned Memory）"}
[主机数据通路]{.kicker}

GPU 的 DMA 复制引擎要能在流式多处理器执行的同时经 PCIe 把小批量流过去，源缓冲区就必须住在页锁定的（**锁页**）主机内存里：

@!hardware-the-cpu-s-role

- **可分页内存为什么更慢：** 操作系统随时可能把可分页的页换出去，于是驱动必须先在 CPU 上把可分页数组复制进一块私有的锁页暂存缓冲区，DMA 才开始。
- **系统上的规则：** 小数据集留在 GPU 的 DRAM 里；要流式读取的数据集，把主机上的批量分配在锁页内存里（`pin_memory=True` / `'pinned_host'`），并异步复制（`non_blocking=True`）。
:::

::: {.slide title="GPU 之间的链路：NVLink 织物与经主机中转的 PCIe（Inter-GPU Links: NVLink Fabrics vs. Host-Staged PCIe）"}
[多 GPU 拓扑]{.kicker}

::: {.cols .vc}
::: {.col .fig}
![](../img/mdl-perf-pcie-topology.svg){height=390px}
:::

::: {.col}
- **没有 NVLink，也没有 PCIe 对等（P2P）：** 正如 `nvidia-smi topo` 所示，我们这台工作站上 GPU 之间交换的每一个字节，都要沿一条 PCIe 4.0 $\times 16$ 链路上行，穿过主机 DRAM，再沿另一条下去（$\le 23\text{ GB/s}$，比 NVLink 5 的 $900\text{ GB/s}$ 将近慢 **$40\times$**）。
- **对我们这个 10 亿参数的 GPT（$4\text{ GB}$ 的 `fp32` 梯度）：** 一次梯度传输经主机中转的 PCIe 至少要 $0.17\text{ s}$，经 NVLink 5 则不到 $5\text{ ms}$。
:::
:::
:::

::: {.slide title="屋顶线上的语言模型推理：预填充与解码（LLM Inference on the Roofline: Prefill vs. Decode）"}
[工作负载分析]{.kicker}

自回归语言模型的服务，对一个以 `bfloat16` 存储的、$N$ 个参数的模型（$2N$ 字节），分成屋顶线上两种截然不同的情形：

$$\textrm{Prefill ($n$ prompt tokens): } I \approx n \;\textrm{(compute-bound)}, \qquad \textrm{Decode ($1$ token): } I \approx 1 \;\textrm{(bandwidth-bound)}$$

- **单流解码的界：** 因为生成一个词元要读出全部 $2N$ 字节的权重，再加上键值缓存，强度 $I \approx 1 \ll I^*$，词元生成的速度严格由内存带宽 $\beta$ 决定：
  $$\textrm{tokens/s} \;\lesssim\; \frac{\beta}{\textrm{bytes moved per token}} \;=\; \frac{\beta}{2N + \textrm{KV bytes}}$$
- **RTX 4090 上的 10 亿参数 GPT（$\beta \approx 0.9\text{ TB/s}$，$2N = 2\text{ GB}$）：** 上下文短的时候，$\textrm{词元/秒} \lesssim \frac{900\text{ GB/s}}{2\text{ GB}} \approx \mathbf{450\text{ 词元/秒}}$。
:::

::: {.slide title="20 ms 的内存扫过时间与成批解码（The 20 ms Memory Sweep Time and Batched Decoding）"}
[容量与扫过时间]{.kicker}

::: {.cols .vc}
::: {.col}
- **普遍的约 $20\text{ ms}$ 扫过不变量（$C/\beta$）：** 把一整块 GPU 的 DRAM 读一遍，在 RTX 4090、RTX 5090、H100 和 B200 上都要 $18\text{--}24\text{ ms}$。
- **整卡、单流的上限：** 权重把自己所在的卡填满的任何模型，都按 $\beta/C \approx \mathbf{42\text{--}56\text{ 词元/秒}}$ 解码单条序列。
- **成批解码（$B$ 条流）：** 每一次权重读取由 $B$ 个词元分摊（$I \approx B$），总吞吐线性地乘上去，直到 $B \approx I^*$。
:::

::: {.col .fig .big}
@fig:ch13-perf-sweep-time-invariant
:::
:::
:::

::: {.slide title="概念检查：硬件带宽、格式与解码（Concept Check: Hardware Bandwidth, Formats, and Decode）"}
[检查你的理解]{.kicker}

在 RTX 4090 上算出下面这些硬件估计（达到的 $\beta_{\textrm{achieved}} \approx 0.9\text{ TB/s}$，`bf16` 峰值 $P = 165\text{ TFLOP/s}$，`fp8` 峰值 $330\text{ TFLOP/s}$，脊点 $I^* = 164\text{ FLOP/byte}$）：

1. 我们从 `bfloat16` 换成 `fp8`，分别用于 (a) 一个强度 $I = 0.25\text{ FLOP/B}$ 的逐元素计算核，以及 (b) 一个强度 $I = 1{,}000\text{ FLOP/B}$ 的大矩阵乘。各自得到多大的加速，为什么都得不到 $4\times$？
2. 一个 80 亿参数的模型以 `bfloat16` 运行（$16\text{ GB}$ 权重，忽略键值缓存），放在 RTX 4090 上。**1 条流**（$B = 1$）和 **64 条并发流**（$B = 64$）各自的最大词元吞吐是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **(a) 快 $2\times$**（带宽受限：搬动的字节减半）；**(b) 快 $2\times$**（计算受限：张量核心的 $P$ 从 $165$ 加倍到 $330\text{ TFLOP/s}$）。都得不到 $4\times$，因为一次只有一层屋顶在起作用。
2. **1 条流（$B = 1$）：** 按 $0.9\text{ TB/s}$ 把 $16\text{ GB}$ 流过去要 $17.8\text{ ms/步}$ $\to$ **约 $56\text{ 词元/秒}$**。**批量 $B = 64$：** 仍然带宽受限（$I \approx 64 < 164$），所以每一步仍然大约 $17.8\text{ ms}$ $\to$ 总共 **$64 \times 56 \approx 3{,}600\text{ 词元/秒}$**。
:::
:::

::: {.slide title="小结：硬件定律与特征数量级（Summary: Hardware Laws and Characteristic Magnitudes）"}
[要点]{.kicker}

| 硬件原理 / 指标 | 规则 / 公式 | RTX 4090 / 工作站 | 对实际系统的后果 |
| :--- | :--- | :--- | :--- |
| **导线带宽定律** | $\beta = \textrm{wires} \times \textrm{rate/wire}$ | DRAM $1.0\text{ TB/s}$，PCIe $23\text{ GB/s}$ | 每离开裸片一跳，线的根数和带宽大约砍掉 $10\text{--}40\times$ |
| **岸线与能量** | 运算 $\propto L^2$，输入输出 $\propto L$ | $1$ 次 DRAM 读取 $\approx 500$ 次浮点运算 | 脊点（$117\text{--}295\text{ FLOP/B}$）跨着世代升高 |
| **扇区与行访问** | $t(n) = \alpha + n/\beta$，32 字节的扇区 | 随机聚集大约慢 $10\times$ | 把内存读取合并起来；盘上的数据按 $\ge 1\text{ MB}$ 的块来打乱 |
| **Little 定律（流式多处理器）** | 在途 $=\beta \times \textrm{latency}$ | 约 $250\text{ KB}$（$128$ 个流式多处理器） | 计算核必须暴露够多的线程束，才能掩盖 $250\text{ ns}$ 的 DRAM 延迟 |
| **把精度变窄** | 字节 $\div 2$，张量核心的 $P \times 2$ | `tf32` $83\text{ TF/s}$，到 `bf16` $165\text{ TF/s}$ | 带宽受限和计算受限的计算核都会变快 |
| **解码与扫过时间** | 词元/秒 $\lesssim \beta / (2N + \textrm{KV})$ | $C/\beta \approx 24\text{ ms}$（整卡约 $42\text{ 词元/秒}$） | 单流解码受内存限制；做成批量把 $I$ 提高到约 $B$ |
:::
