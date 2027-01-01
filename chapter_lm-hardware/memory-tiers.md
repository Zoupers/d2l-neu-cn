# 内存与存储的层（Memory and Storage Tiers）
:label:`sec_lm_memory_tiers`

本书里我们跑过的每一个模型都住在 GPU 内存里。一次 `.to(device)` 调用把它的权重搬到那里，从那以后，一步碰到的一切都在同一个地方：权重、梯度（gradient）、优化器（optimizer）的状态、激活（activation），以及服务时的键值缓存（key–value cache）。我们从来不必为这种安排辩护，因为一切都装得下。在 :numref:`sec_lm_workload_hardware` 的末尾，它装不下了。Qwen3-8B 的训练状态，一个有 82 亿参数的开放模型，达到本该持有它的那张卡的内存的好几倍。

一台计算机还有别的地方放字节。主机（host）的内存多于它的 GPU，它的驱动器再多好几倍，网络后面则是没有实际极限的存储。这些地方各自比前一个更大、更便宜，也更慢、更远。我们把它们叫做*层*（tier）。直到 20 世纪 60 年代初，程序员还用手在层之间搬数据。随后曼彻斯特的 Atlas 机器开始自己在它的磁芯内存和磁鼓之间倒腾页，并让它的程序相信这一切都是内存。你的笔记本电脑仍然在玩这个把戏。它能行，是因为大多数程序很少碰到它们大多数的字节。

一次训练步不是这样的程序。它读每一个权重，并一步接一步地重写优化器的全部状态，而等待字节的 GPU 什么也不计算。一项工作负载（workload）的哪些字节可以住在低一层而不让 GPU 停顿，哪些不可以？本节的想法是 :numref:`sec_perf_model` 的屋顶线（roofline），再用一次：若字节在路上时 GPU 有足够的算术可做，这个字节就可以住在链路（link）的另一侧。这一次比较会为我们决定三种情形：优化器的状态是否可以住在主机内存里，聊天服务器的权重是否可以，以及等待用户的一段对话可以把缓存停在哪里。第二条更简单的规则会说出数据集的文件应当有多大。

要做这次比较，我们需要每一层的速率和延迟（latency），而规格表（datasheet）只给出上限。因此本节大部分在测量：GPU 与主机内存之间的链路、主机内存本身、驱动器，以及互联网另一侧的对象存储（object store）。然后我们给每一种状态安排位置，并在一次训练运行上检验最有意思的那种安排：住在主机内存里的优化器。

```{.python .input #memory-tiers-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #memory-tiers-extras}
%%tab pytorch
import pandas as pd
```

让我们先给这个问题放上数字。单元格计算 Qwen3-8B 在 :numref:`subsec_lm_hw_cards` 混合精度（mixed precision）配方下的训练状态，每个参数持有 16 字节：bf16 的权重和梯度，以及 fp32 的主权重（master weight）和 AdamW 的两个矩。它把结果放在 GPU 和主机的内存旁边。第一行是对一份配置的算术。另外两行数运行这个单元格的那台机器的卡和内存。对本页印出的输出，那台机器是*这台机器*（the box），本章这样称呼构建本书的那台服务器：四张 RTX 4090 卡插在 PCIe 插槽里（:numref:`fig_pcie_topology`）。

```{.python .input #memory-tiers-opening}
%%tab pytorch
specs = d2l.chip_specs()
chip = specs.loc['RTX 4090']
cfg_8b = d2l.hw_config('Qwen/Qwen3-8B')
train = d2l.TrainStepModel(cfg_8b, chip, recipe='mixed16')
state = train.state['mixed16'] * train.N  # bytes held per parameter x N
n_cards, host = d2l.host_gpu_count(), d2l.host_memory_bytes()
print(f'Qwen3-8B training state, mixed precision: {state / 1e9:.0f} GB')
print(f'GPU memory: {chip.mem_gb:.0f} GB per card, '
      f'{n_cards * chip.mem_gb:.0f} GB on this machine\'s {n_cards} cards')
print(f'host memory: {host / 2**30:.0f} GiB, {host / state:.1f} times the '
      f'state')
```

状态是 131 GB。一张卡持有 24 GB，四张合计 96，因此状态既装不进一张卡，也装不进全部四张。主机内存会把它装下两次。主机内存是不是优化器可以住的地方，取决于它的字节到达 GPU 有多快，要判断这一点，我们必须知道这些层。

随后的测量很多，事先知道其中哪些数字会起作用有帮助。有三个。GPU 与主机内存之间链路的速率排在第一，因为住在卡外的每一个字节都必须越过那条链路。主机内存本身的速率设定 CPU 处理这类字节的步调。驱动器和对象存储的延迟与速率，决定什么可以停在或存在那里。

## 层的阶梯（A Ladder of Tiers）
:label:`subsec_lm_hw_tier_ladder`

:numref:`subsec_hw-bytes` 把一块 GPU 的数据通路排在两条阶梯上，一条给带宽（bandwidth）（:numref:`fig_bandwidth_ladder`），一条给延迟（:numref:`fig_latency_ladder`），并用一条规则解释它们的台阶：每离开芯片一步，线就更少。我们把阶梯当作已知，并加长它们。向下它们继续越过驱动器，到集群共享的文件系统，到对象存储和硬盘。向侧面它们获得两种内存，在其他机器上取代主机内存：NVIDIA Grace 处理器的 LPDDR5X 内存，以及经 CXL 挂上的内存，CXL 是一种在 PCIe 的线上承载访存量（memory traffic）的协议。`tier_table` 为每一层加载一行。每一行都从规格表或出版物转录，表的文件把来源和取回日期记在旁边。

```{.python .input #memory-tiers-tier-table}
%%tab pytorch
tiers = d2l.tier_table()
```

向下读第一列。从数据中心 GPU 的内存到主机内存，从那里到 PCIe 链路，到驱动器，再到硬盘，每一步在带宽上花费 6 到 15 倍。容量列朝另一个方向走：这台机器四张卡里的 96 GB，它的主机内存里的 256 GB，它的驱动器上的 2 TB，以及表里最大文件系统的 44 PB。（开篇单元格为主机内存印出 252，那是操作系统留给程序的。）最后一列把一个字节的成本从 9（最贵）排到 1。它是名次，不是价格。

现在看第二列。延迟增长得比带宽下降快得多。主机内存 90 ns 作答，驱动器 50 µs，超过 500 倍，而它们的带宽相差 50。对象存储在 60 ms 之后作答，即广域网的一次往返，那是主机内存延迟的五十多万倍。一层越低，一次传输里固定代价占得越多，传输也必须越大，带宽列才有意义。等我们测量过这些层，再把这句话变成一条规则。

关于这张表应当说几句。它的行并不描述一台机器：前三行属于一台带八张 A100 卡的服务器，GDDR 内存、主机内存、主机链路和驱动器的行属于这台机器。它的延迟是每一种器件的典型值，不是我们的测量。破折号表示没有厂商给出这个数字。并行文件系统是 3FS，Fire-Flyer 集群的文件系统 :cite:`An.Bi.Chen.ea.2024`，取自随其代码发表的读取基准 :cite:`DeepSeek-AI.2025b`：180 台存储服务器的读取速率，除以大约 500 台从它们读取的机器。共享文件系统就是这样给每一台机器交出多于本地驱动器的。

有三行只为定向。LPDDR5X 那一行是一块带两颗 Grace 处理器的板，CXL 和硬盘的行来自规格。这些器件我们一个也没有，下面的论证也不依赖它们。

### 主机链路（The Host Link）
:label:`subsec_lm_hw_host_link`

对我们最要紧的那一级阶梯，落在 GPU 与主机内存之间。在这台机器上，它是第四代、16 条通道的 PCIe 链路。一条通道每个方向承载每秒 16 吉比特，线上每 130 比特里有 128 比特是数据，于是每个方向 $16 \times 16 \times 128/130 / 8 = 31.5$ GB/s。那是表里的那一行，它是上限。

一次复制得到其中多少，首先取决于主机缓冲区。正如 :numref:`subsec_hw-cpu` 所解释的，GPU 的复制引擎（copy engine）只有在主机内存的页被*锁页*（pinned），也就是被操作系统锁在原地时，才直接读它。从普通的*可分页*（pageable）内存复制要绕路：驱动程序先把字节复制进它自己的一块锁页缓冲区。`hw_h2d_bench` 给这样一种情形计时。它分配一块主机缓冲区，锁页或可分页，以及 GPU 上的一块缓冲区，并在两个 CUDA 事件之间背靠背地跑复制，多到持续几毫秒。锁页复制被排队，调用立刻返回，可分页复制则阻塞它的调用者。方向是 `h2d`，从主机到设备（device），或 `d2h`。

```{.python .input #memory-tiers-h2d-bench}
%%tab pytorch
def hw_h2d_bench(nbytes, pinned=True, direction='h2d', numa=None,  #@save
                 device=None, repeats=10, huge_pages=False):
    """Milliseconds per copy (median and MAD over repeats) and GB/s of
    nbytes between host memory, pinned or pageable, and GPU memory: host to
    device ('h2d') or back ('d2h'). CUDA events bracket enough back-to-back
    copies for a few milliseconds; a pageable copy blocks the host, a
    pinned one is queued. The host buffer lives on NUMA node numa if given,
    in 2 MiB pages if huge_pages."""
    host, gpu = d2l._copy_buffers(nbytes, pinned, numa, device, huge_pages)
    src, dst = (host, gpu) if direction == 'h2d' else (gpu, host)
    copies = d2l._copies_per_timing(nbytes)
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    ms = []
    with torch.cuda.device(gpu.device):
        for _ in range(repeats + 1):  # the first round warms up
            start.record()
            for _ in range(copies):
                dst.copy_(src, non_blocking=pinned)
            stop.record()
            stop.synchronize()
            ms.append(start.elapsed_time(stop) / copies)
    med, mad = d2l._hw_stats(ms[1:])
    return dict(ms=med, mad=mad, gbs=nbytes / med / 1e6)
```

一次复制也有固定代价：一次进入驱动程序的调用、给复制引擎的一条命令、一个标志结束的事件。:numref:`subsec_hw-bytes` 给出了这个模型。$s$ 字节的传输要

$$
t(s) = \alpha + \frac{s}{\beta},
$$

一个延迟 $\alpha$ 加上字节除以带宽 $\beta$。模型对 $\alpha$ 和对 $1/\beta$ 都是线性的，因此最小二乘（least squares）以闭式拟合它。`fit_alpha_beta` 用权重 $1/t^2$ 来做，把平方误差变成相对误差。我们的复制将从 4 KiB 到 1 GiB，它们的时间跨越四个数量级，没有这些权重时，少数最大的复制会独自决定拟合。函数还返回两个参数的协方差。本章每一个拟合延迟和带宽的小节都用这一个函数，:numref:`subsec_lm_hw_calibrate` 已经用过。对主机链路本身，我们向它要的比向驱动器和对象存储要的少。它会给我们延迟 $\alpha$。大复制原来并不落在一条线上，它们的速率最好从图上读。

```{.python .input #memory-tiers-fit-alpha-beta}
%%tab pytorch
def fit_alpha_beta(sizes, times, weights=None):  #@save
    """Fit t = alpha + s / beta to transfer times (seconds) at sizes
    (bytes) by weighted least squares, weights 1 / t^2 by default (each
    point's relative error counts alike). Returns (alpha, beta, cov) with
    alpha in seconds, beta in bytes per second and cov the 2 x 2
    covariance of (alpha, beta)."""
    s = np.asarray(sizes, dtype=float)
    t = np.asarray(times, dtype=float)
    w = 1 / t**2 if weights is None else np.asarray(weights, dtype=float)
    X = np.stack([np.ones_like(s), s], axis=1)  # columns: alpha, 1 / beta
    XtW = X.T * w
    A = np.linalg.inv(XtW @ X)
    alpha, g = A @ (XtW @ t)
    r = t - X @ np.array([alpha, g])
    dof = max(len(t) - 2, 1)
    cov_ag = A * (w @ r**2) / dof
    J = np.array([[1.0, 0.0], [0.0, -1 / g**2]])  # d(alpha, beta)/d(alpha, g)
    return float(alpha), float(1 / g), J @ cov_ag @ J.T
```

现在是扫描：从 4 KiB 到 1 GiB、按二的因子的复制，两个方向，三种主机缓冲区。除锁页和可分页内存外，还有一块由 2 MiB 页组成的锁页缓冲区。普通缓冲区由 4 KiB 的页组成，Linux 可以用大五百分之一的*大页*（huge page）来支撑一块缓冲区。我们为什么试这个，会从结果里看清。图和印出的行展示这台机器上的一次记录运行（recorded run），正如本章各处，第一行是现场核对（live check）：在你的 GPU 上再测几个点。它们显示你的机器离我们的有多远，我们不从中得出别的结论（:numref:`subsec_lm_hw_measure`）。

记录运行里放进了三条预防。测量另一台机器的人会需要其中每一条。

复制必须大。小复制花费它的延迟，对线什么也不告诉我们，因此停在几兆字节的扫描报告过低的速率。`fit_h2d` 从至多 1 MiB 的复制取 $\alpha$，作为 $\beta$ 它报告 256 MiB 及以上复制的中位速率，连同那些复制上的范围。

链路必须醒着。空闲的 PCIe 链路靠退回到第一代的速率来省电，因此扫描在静止时和负载下各读一次链路的状态。

主机缓冲区还必须在内存里静止。这一条让我们意外。CPU 刚刚填过的缓冲区，复制到 GPU 比同一块缓冲区片刻之后更慢：在 16 MiB 时我们测到 18 GB/s 对照 26。核刚刚写过的字节仍在它们的缓存里，大多在每四个核一组所共享的大缓存里，并且在那里被标成已修改。复制引擎的读取必须从这些缓存得到回答，那比从内存回答更久。因此扫描在填过一块缓冲区之后写一个大的暂存数组，把缓冲区推出缓存，它所报告的是静止数据的速率。填一块锁页缓冲区并立刻送出的数据加载器，工作在较慢的那一种情形里。

```{.python .input #memory-tiers-host-link}
%%tab pytorch
h2d = d2l.hw_h2d_sweep(sizes=2**np.arange(12, 31),
                       modes=('pinned', 'pinned-2M', 'pageable'),
                       directions=('h2d', 'd2h'))
links = d2l.fit_h2d(h2d, alpha_below=2**20, plateau_from=2**28)
beta_pinned = links.loc[('pinned', 'h2d'), 'beta']  # bytes/s, the plateau
d2l.plot_h2d(h2d, links, pcie_gen=4, lanes=16)
assert links.loc[('pageable', 'h2d'), 'beta'] < beta_pinned  # staging costs
```

先看曲线的形状。每一条都从接近零开始，并与复制的尺寸成正比地爬升。小复制花费它的固定时间，几乎没有别的，拟合把它定为锁页缓冲区大约 5 µs、可分页缓冲区 9 µs。从大约一兆字节起，锁页曲线是平的，或几乎是平的：蓝色的那些在右端有台阶，我们稍后会讲到。对普通锁页缓冲区，`fit_h2d` 报告从主机到设备 25 GB/s 的平台，最大复制上的范围是 24 到 26。那是线所承载的 79%，也是本节其余部分用来计算的速率。最后一行确认我们测量时链路跑在满速率上。静止时它已经退回到第一代，其通道慢八倍。检查空闲链路的工具，描述的是一台看起来坏了的机器。

缺掉的五分之一在哪里？它是协议，一个短估计可以表明。PCIe 以包搬数据，一个包的有效载荷被限制在两端协商的尺寸，通常是 128 或 256 字节。（没有管理员权限读不到这台机器的设定，因此有效载荷在这里是一个假定。）当 GPU 读主机内存时，数据以包回来，包在有效载荷之外还带 20 字节：12 字节的头，以及 8 字节的成帧、序号和校验和。写入主机内存的包有更长的头，带 24。有 20 字节开销时，256 字节的有效载荷给数据留下线速率的 $256/276 = 93\%$，128 字节的有效载荷留下 86%。

确认和流控包走同样的线。一项为网卡建模并测量 PCIe 的研究，把它们的份额定为链路的 8% 到 10% :cite:`Neugebauer.Antichi.Zazo.ea.2018`。若我们取十分之一，估计允许 256 字节有效载荷时 26 GB/s，128 字节有效载荷时略低于 25。2 MiB 页里的缓冲区两个方向都达到 26 GB/s，线速率的 84%。就一个假定有效载荷的估计所能说的，链路交出它的协议所允许的。缺掉的五分之一从来就不是我们能拿到的。

页的尺寸在人们不会去找的地方要紧。到 32 MiB，4 KiB 页里的普通锁页缓冲区，复制得和大页里的缓冲区一样快。超过那之后，它的速率取决于缓冲区：它坐在 23 到 26 GB/s 之间的若干级之一上，对从设备到主机的最大复制，它落到 20 GB/s，线速率的 65%。一级属于一次分配，而不属于一个尺寸。同一块缓冲区每次都以同样速率复制，同样尺寸的另一块缓冲区可能得到另一级。有 2 MiB 的页时，两个方向在一兆字节以上的每一个尺寸都保持 26 GB/s。

原因是什么？不可能只是页的数目，因为 32 MiB 的复制跨越八千个小页，仍然跑在满速率上。一个说得通的原因，是一次分配的页在物理内存里如何躺着。在这台机器上，设备使用的每一个地址都经过 CPU 的一个翻译单元，IOMMU，翻译的工作很可能取决于那种布局。没有管理员权限我们无法确认，因此它仍是猜想。测到的是：大页里的缓冲区以稳定的速率复制，是我们见过的最高。这些级也是为什么 `fit_h2d` 不把一条线穿过所有点：那样的线会从各级之间穿过，并报告一个不属于其中任何一级的速率。

可分页内存，最后，从主机到设备达到 15 GB/s，线速率的 48%，锁页速率的五分之三，另一个方向更少。那是驱动程序额外复制的代价，复制跑着时还占用一个 CPU 核。单元格里的断言记下这个次序。普通张量上的一次朴素 `.to(device)` 是实心橙色曲线，只用锁页缓冲区的基准，会美化每一个不这样做的程序。我们在 :numref:`subsec_hw-cpu` 计时的那一次复制，对锁页内存读到大约 23 GB/s，来自一块刚刚被写过的缓冲区。

一张卡不是这台机器。服务器用它全部的 GPU 同时训练，若每一张都把状态留在主机内存里，它们全部的链路同时承载流量。四张卡得到一张卡速率的四倍吗？这台机器的处理器，一颗 EPYC 7502，有 128 条 PCIe 通道，够八条这样的链路，因此线是有的。但这四条链路并不结束在四个独立的地方。:numref:`fig_pcie_topology` 显示了两座*主机桥*（host bridge），PCIe 接到 CPU 的那些点，每座后面两张卡，每一个字节都从同一份主机内存出来。下一个单元格报告 256 MiB 的复制：一张卡上、一座桥后面的两张卡上、不同桥后面的两张卡上，以及全部四张上，各自作为合计速率。测量需要这台机器的每一张卡，因此单元格展示记录运行，只重复单张卡。作为交叉核对，它加上 `nvbandwidth`，NVIDIA 的一个工具，不用 PyTorch 就驱动每张卡的复制引擎。

单元格的第二次调用测量主机内存本身，对 2 GiB 的数组做三种运算，远大于 CPU 的缓存：读一个数组的求和、一次复制，以及*三元组*（triad）$a = b + 3c$，它读两个数组并写第三个。这些是 STREAM 的运算，三十年来内存带宽都由这个程序报告 :cite:`McCalpin.1995`。我们的版本把它们当作张量运算来跑，输出把它叫做 torch 基准，因为 STREAM 这个名字属于原来的程序。我们按 STREAM 的方式数字节：对每一种运算，它所读写的数组的字节。

```{.python .input #memory-tiers-four-cards}
%%tab pytorch
agg = d2l.hw_h2d_concurrent('box')
dram = d2l.hw_host_mem_bench(threads=(8, 16, 32))  # read, copy, triad
```

答案是否。四张卡合计收到 71 GB/s，是这个单元格单独给一张卡计时时那 26 GB/s 的四倍的 68%。中间两行说出其余丢在哪里。不同桥后面的两张卡收到 50 GB/s，一张卡两倍的 96%，因此它们几乎察觉不到对方。同一座桥后面的两张卡收到 36 GB/s，69%。损失发生在共享一座桥的卡之间，全部四张卡收到这样一对速率的两倍，到 2% 以内。同一座主机桥后面的卡所共有的某种东西，把它们合计限制在大约 36 GB/s。我们看不进一座桥，因此按它的位置给这个极限起名，正如输出所做的。从卡到主机，合计还要更低：一座桥后面那一对 27 GB/s，全部四张 52。

拖住复制的不是主机内存。对一个数组的求和以 124 GB/s 读它，远多于四张卡抽取的 71。因此这个问题在这台机器上有确定的答案。主机桥在约束，链路和内存都不在。要记住的数字是：同一座桥后面的第二张卡加上 10 GB/s，而不是 26。

`nvbandwidth` 对一张独自的卡报告从主机到设备 25 GB/s、回来 21，与我们扫描的平台 25 和 20 相符。于是 PyTorch 里的基准测量的是硬件，不是它自己。这个单元格的单张卡以 25 GB/s 复制回主机，而扫描找到 20：另一块缓冲区，另一级。普通锁页缓冲区一次复制的速率，至少在这台机器上，好到大约五分之一以内。

最后几行关乎作为自己一层的主机内存。八通道、每秒 3,200 兆次传输的 DDR4 内存，可以承载 $8 \times 25.6 = 204.8$ GB/s。求和达到 124 GB/s，那的 60%。三元组达到 90 GB/s，复制 82，两个数字都漏掉了搬动的字节。

核写入一条缓存线之前，先从内存读这条线，尽管它的每一个字节即将被覆盖。有了这次*写分配*（write-allocate）读取，三元组每个元素搬 16 字节，而 STREAM 数 12，于是是 120 GB/s；复制搬 12，而 STREAM 数 8，又大约是 120。三种运算给出一个答案：这份内存大约搬 120 GB/s，它的通道所能承载的五分之三。原来的 STREAM 程序，在这台机器上编译并运行，相符：它的三元组达到大约 90 GB/s，它的复制——编译器把它变成跳过写分配读取的存储——大约 120。通道速率的五分之二为什么缺掉，我们没有测量。我们还会再遇见三元组的速率。它是 CPU 处理装不进它缓存的数组的步调，跑在 CPU 上的优化器几乎不做别的。

一句实用的话：这样一个基准的线程必须绑到核上，每个核一个线程。交给调度器时，我们的在不同启动上给出两个不同的速率，取决于线程落在哪里。

### 驱动器与对象存储（Drives and Object Stores）
:label:`subsec_lm_hw_storage`

主机内存之下，这些层不再是内存。它们对我们要紧两回，作为缓存可以等待它的对话的地方，以及作为数据集的家。驱动器被要一块，过一会儿作答，它交出什么取决于怎样问它。用来问的工具是 `fio`，存储的惯用基准，三条规则让它的数字有意义。

第一，读取必须绕过*页缓存*（page cache）。Linux 把最近读过的文件内容留在空闲的主机内存里，因此同一文件的第二次读取测量的是内存，不是驱动器。我们全部的读取使用标志 `O_DIRECT`，它绕开缓存，也不需要管理员权限。第二，文件必须在被读之前写过，因为驱动器对从未写过的块的读取，不碰它的闪存单元就作答。第三，一个数字不够。一次读取有一个*块尺寸*（block size），未完成的请求可以是一个，也可以是许多。未完成请求的数目是*队列深度*（queue depth）。

记录扫描读一份 16 GiB 的文件，块从 4 KiB 到 4 MiB，按顺序以及在随机偏移上，一次只有一个未完成请求，一次四个作业各自保持 64 个未完成请求。每一个点是三次运行的中位数。这台机器有两块互相镜像（RAID 1）的 2 TB NVMe 驱动器，一块驱动器的规格表承诺顺序读取 4.12 GB/s。现场核对在其中两个点上读一份 2 GiB 的暂存文件。没有安装 `fio` 或磁盘几乎满时，它被跳过。

```{.python .input #memory-tiers-nvme}
%%tab pytorch
fio = d2l.hw_fio_sweep('box')
```

两条实心曲线，有许多未完成请求，叠在一起：在深度上，对这些驱动器，块是按顺序还是随机读取没有差别。两者都与块尺寸成正比地上升，然后变平。在上升部分，驱动器受它们完成的读取次数限制，对 4 KiB 的块是每秒 333,000 次。在平坦部分，它们受字节限制，7.3 GB/s。两个极限在块尺寸等于带宽除以每秒读取次数的地方相遇，大约 22 KB，虚线标出它。更大的块得到带宽。更小的按它们的尺寸得到其中一份。

虚线曲线是同样的驱动器一次被问一个问题。对小块，它们低一个数量级，即使块是 4 MiB，它们仍低于深度上速率的一半。闪存驱动器并行服务许多请求，一次被问一个问题的驱动器，一次回答一个问题。“NVMe 很快”是关于深度上大读取的一句话。没有那两个条件，它说得很少。

有一个数字是这台机器特有的。它最好的速率 7.3 GB/s，多于一块驱动器按规格表交出的。两块驱动器是镜像，因此两者持有每一个字节，系统从两者读取：`fio` 报告较不忙的那块驱动器服务了 47% 的字节。对照两块驱动器，测得速率是规格表的 88%。镜像把读取加倍，别的什么也不加倍，因为每一次写入都去两块驱动器。

我们能测量的最低一层是对象存储。对象存储应一次 HTTP 请求，交出一份文件，或它字节的一段范围。我们的是本书数据集被下载的那个桶，经公共互联网到达，正如任何读者到达它。探测对一份文件要 64 KiB 到 64 MiB 的范围，一次一个请求，各自在自己的连接上，正如每次重新打开每一个分片（shard）的加载器所做的。然后它同时要八个范围。

```{.python .input #memory-tiers-object-store}
%%tab pytorch
obj = d2l.hw_object_store('box')
```

第一个字节在 81 ms 之后到达，拟合把固定代价 $\alpha$ 定为 97 ms。任何数据能流动之前，必须解析一个名字、打开并加密一条连接、回答一个请求。这些是三次或更多次往返，因此到桶最近服务器的一次往返，短于层表的 60 ms，那是广域路径的典型数字。此后单条流交出 83 MB/s。这些数字属于网络上一条路径的一个小时。同一台机器上的现场核对与记录运行相差百分之几十，十分之一秒和略低于 100 MB/s，是它们所能支持的全部。

八条流合计交出 95 MB/s，几乎不多于一条。那不是人们预期的。从对象存储读取的加载器让许多请求在途，依据是这些流会加起来，而这里它们没有。最简单的说法是：一条流已经填满我们对互联网连接的大部分，给另外七条留下很少。我们没有检验它。并行请求无论如何应当得到的，是等待：一起等待的八个第一字节花费一次延迟，不是八次。

现在我们可以把这台机器放到阶梯上。`tier_measurements` 从上面的结果为每一层收集一个带宽和一个延迟，并加上 :numref:`sec_lm_accelerator_design` 记录运行里 GPU 自己的那些层。`plot_tiers` 把它们画成层表柱上的圆点。它返回规格表说出我们所测那一个量的那些行。

```{.python .input #memory-tiers-tiers-measured}
%%tab pytorch
measured = d2l.tier_measurements(links, agg, dram, fio, obj)
compare = d2l.plot_tiers(tiers, measured)  # datasheet bars, measured dots
d2l.show_table(compare, digits={'datasheet': 1, 'measured': 1,
                                'fraction': 2})
within = compare.fraction >= 0.8  # M8: within 20% of the datasheet
assert within.tolist() == [True, False, False, True]  # GDDR, DRAM, link, NVMe
```

左图是 :numref:`fig_bandwidth_ladder`，加上了更低的台阶，并在上面标出一台机器，从 GPU 的共享内存到对象存储的一条流，跨越五个多数量级。右图对延迟做同样的事，从纳秒到十分之一秒。那里每一个圆点都落在它的柱的右边：柱是一次访问的典型延迟，圆点包括我们提问的方式给它加上的任何东西。没有圆点的柱，是我们并不拥有的器件。四条主机链路合计对照一条上限的四倍来画。

现在把每一个圆点与表里它的规格表相比较。GPU 内存达到 0.94，镜像驱动器达到 0.88。主机链路达到 0.79，主机内存 0.60。单元格里的断言固定这个结果：两层在它们规格表的五分之一以内，两层更远。我们能解释链路的短缺，不能解释内存的。后果就是 :numref:`subsec_lm_hw_measure` 对芯片得出的那一个：规格表带宽是上限，一台机器交出其中的份额必须一层一层地测量。从这里起我们用测得的速率计算。

关于较低各层还有一个问题开着：一次读取必须多大，才能看见带宽？模型用一行回答。$s$ 字节的读取要 $\alpha + s/\beta$，因此它的平均速率是 $s / (\alpha + s/\beta)$，作为 $\beta$ 的份额这是

$$
\eta(s) = \frac{s}{\alpha\beta + s}.
$$
:eqlabel:`eq_lm_hw_shard_eff`

乘积 $\alpha\beta$ 是一个尺寸，即这一层在它自己的延迟期间本可以交出的字节数。那个尺寸的读取得到带宽的一半；它是 :numref:`subsec_hw-bytes` 的 $n_{1/2}$。一半是一个差的目标。解 $\eta(s) = 0.9$ 得到

$$
s_{90} = 9\,\alpha\beta,
$$

因此一次读取必须是半带宽尺寸的九倍，才能得到速率的十分之九。用整数取对象存储。$\alpha = 0.1$ s、$\beta = 80$ MB/s 时，乘积是 8 MB。于是 8 MB 的对象以 40 MB/s 到达，只有 72 MB 及以上的对象以 72 MB/s 或更好到达。`shard_rule` 用三层的拟合值计算 $s_{90}$。对驱动器，它取只有一个未完成请求的单个读取者，即驱动器图里虚线曲线的那个耐心读取者。

```{.python .input #memory-tiers-shard-rule}
%%tab pytorch
rule = d2l.shard_rule(links, fio, obj)
```

主机链路和驱动器要大约一兆字节的读取，对象存储要 73 MB。比较前两行。它们的带宽相差十倍，它们的延迟朝另一个方向相差八倍，乘积几乎相符。对象存储的带宽远最低，却仍要远最大的读取，因为它的延迟几乎是主机链路的两万倍。慢的存储要大文件，因为它远。它的慢，若有影响，只会让它们更小。这就是为什么数据集存在*分片*（shard）里，许多兆字节的文件，各自持有许多例子，以及为什么 :numref:`subsec_lm_tok_reference` 把我们的语料写成词元 id 的大文件，而不是每份文档一个文件。

## 状态的放置（Placement of State）
:label:`subsec_lm_hw_placement`

层就这些。什么必须住在它们上面？一项训练作业和一项服务作业保留少数几种字节，这些字节在这里要紧的两个方面不同：有多少字节，以及 GPU 多久需要它们各自一次。:numref:`tab_lm_hw_placement` 为 Qwen3-8B 列出它们，参数数目 $N$ 是 82 亿。

:一项训练作业和一项服务作业的状态，对 Qwen3-8B（$N$ = 82 亿参数，混合精度）：它的尺寸，以及 GPU 多久需要它的每一个字节一次。
:label:`tab_lm_hw_placement`

| 状态 | 字节 | 对 Qwen3-8B | GPU 需要每一个字节 |
|---|---|---|---|
| 权重，bf16 | $2N$ | 16.4 GB | 每一步至少一次 |
| 梯度，bf16 | $2N$ | 16.4 GB | 每一次训练步之内 |
| 主权重和两个矩，fp32 | $12N$ | 98 GB | 每一次训练步一次 |
| 激活 | 随每步词元增长 | | 两次：前向传播写出，反向传播读一次 |
| 键值缓存 | 上下文每个词元 $k_\textrm{KV}$ | 每个词元 144 KiB | 它那条序列的每一次解码步，序列等待时完全不需要 |
| 数据集，作为词元 id | 每个词元 2 字节 | 每万亿词元 2 TB | 对数据的每一遍一次，按顺序 |
| 检查点 | 至少是 fp32 状态 | 98 GB | 从不：时不时写出，失败之后读取 |

第二列和第三列是开篇的问题：前三行加起来是没有一张卡持有的那 131 GB。最后一列决定对此能做什么。GPU 每隔几毫秒就再次需要的字节，正如解码器为每一个词元需要它全部的权重，将不得不留在它旁边。它每一次训练步需要一次的字节，若一步够长，可以更远。它每小时需要一次的字节，可以在任何地方。激活不合这个次序，因为更长的一步有更多激活，我们会分开处理它们。默认放置忽略所有这些差别，把除数据集和检查点以外的一切放进 GPU 内存。

在服务里，同样的想法给键值缓存带来层。等待用户的一段对话，在下一轮到达之前不需要它的缓存。与此同时，缓存占着一条活动序列本可以使用的 GPU 内存，而容量正是 :numref:`sec_lm_workload_hardware` 里约束解码批量的东西。因此服务系统把等待的缓存向下搬，先到主机内存，再到若干服务器共享的驱动器，并在对话继续时把它们取回 :cite:`Qin.Li.He.ea.2024`。数据集和检查点已经住在驱动器和对象存储里。对检查点，问题是它的写入让训练停顿多久。那是关于本节带宽的问题，:numref:`sec_lm_checkpoints` 会回答它。

“每步一次”和“若一步够长”还不是一条规则。本节下一部分把它们变成一条。

<!-- Figure slot: fig_lm_hw_state_placement: each kind of state of the table (weights, gradients, optimizer state, activations, KV cache, dataset, checkpoints) drawn on the tier where it lives by default and on the lowest tier that the offload condition allows. -->

## 卸载条件（The Offload Condition）
:label:`subsec_lm_hw_offload`

设 GPU 的一步由 $F$ 次浮点运算组成，并假定在这一步期间，$S$ 字节必须越过带宽 $\beta_\textrm{link}$ 的一条链路。它们可以是住在远端、这里需要的状态，也可以是那里需要的结果。GPU 达到 $P_\textrm{eff}$ FLOP/s。若传输在 GPU 计算时进行，这一步取两个时间里较长的那个，并且只要

$$
\frac{F}{P_\textrm{eff}} \;\geq\; \frac{S}{\beta_\textrm{link}},
\qquad\textrm{that is,}\qquad
\frac{F}{S} \;\geq\; R_\textrm{link} = \frac{P_\textrm{eff}}{\beta_\textrm{link}}.
$$
:eqlabel:`eq_lm_hw_offload_overlap`

GPU 就从不因链路而等待。我们把这叫做*卸载条件*（offload condition）。它的右边是 :numref:`sec_perf_model` 的脊点（ridge point），把链路放在芯片内存的位置：一个字节越过链路期间，GPU 能做的浮点运算次数。它的左边是工作负载的一项性质，它对所搬的每一字节所做的浮点运算。当越过的每一字节所做的工作超过链路的脊时，状态可以住在链路另一侧。:numref:`sec_hardware` 的一道练习要过一条链路的脊。这里脊决定了某件事。

对这台机器，脊很快就能算出。在 :numref:`subsec_lm_hw_calibrate` 里，卡最好的 bf16 矩阵乘积以 $P_\textrm{eff} = 172$ TFLOP/s 运行，锁页链路交出 25 GB/s，因此 $R_\textrm{link}$ 大约是每字节 7,000 次浮点运算。对照它自己的内存——我们测到 0.95 TB/s——同一张卡的脊大约是 180（:numref:`sec_lm_workload_hardware` 的 164 来自它的规格表）。主机内存比 GPU 内存远四十倍，在对一次计算要紧的那一种距离意义上。

“只要”这个词藏着三个假定。传输与计算完全重叠，这需要一种从不让 GPU 在字节到期之前等待的实现。链路不承载别的东西。以及坐在远端的一方跟得上。三者里最后一个是会让我们失败的那个。

### 主机内存里的优化器状态（Optimizer State in Host Memory）
:label:`subsec_lm_hw_offload_optimizer`

值得计算的最小情形，也是最有用的那个。把 bf16 权重和梯度留在 GPU 上，把 fp32 主权重和两个矩——每个参数 16 字节里的 12——搬到锁页主机内存，CPU 在那里跑优化器。这是 ZeRO-Offload :cite:`Ren.Rajbhandari.Aminabadi.ea.2021`。每一步梯度向下走，bf16 下 $2N$ 字节。CPU 更新主权重，新权重以 bf16 向上走，又是 $2N$ 字节。PCIe 链路每个方向有自己的线。让我们暂时假定，一个方向忙碌时，另一个方向得到它的满速率。于是每个方向在一步的时间里要搬 $2N$ 字节。覆盖 $T$ 个词元的一步，每个词元大约花费 $6N$ 次浮点运算（:numref:`sec_lm_workload_hardware`），因此 $F = 6NT$。卸载条件读作 $6NT / P_\textrm{eff} \geq 2N / \beta_\textrm{link}$，或

$$
T \;\geq\; T_\textrm{link} = \frac{P_\textrm{eff}}{3\,\beta_\textrm{link}}
= \frac{R_\textrm{link}}{3}.
$$
:eqlabel:`eq_lm_hw_offload_tlink`

参数数目已经掉出去了。大一倍的模型有两倍的字节要搬，也有两倍的每词元工作可以藏住它们。因此这个条件关乎一步的尺寸，而不关乎模型的尺寸：只要每张 GPU 每步处理足够多的词元，卸载的优化器就不花费时间，门槛对十亿参数和一千亿参数相同。本节的结果里，这是要记住的那一个。作为整数情形，在 25 GB/s 链路后面维持 250 TFLOP/s 的 GPU，需要 $250 \cdot 10^{12} / (3 \cdot 25 \cdot 10^{9})$，每步大约 3,300 个词元。一条 4,096 个词元的序列就够了。`offload_breakeven` 是作为函数的这个公式。每个参数、每个方向的字节是一个参数，因为其他数制搬其他数量。

```{.python .input #memory-tiers-offload-breakeven}
%%tab pytorch
def offload_breakeven(p_eff, link_bw, bytes_per_param_per_dir=2):  #@save
    """T_link, the tokens per GPU and step above which the transfers of an
    offloaded optimizer (bytes_per_param_per_dir down and as many up per
    parameter, full duplex) hide behind the step's 6 N T FLOPs:
    6 N T / p_eff >= b N / link_bw, so T >= p_eff b / (6 link_bw)."""
    return p_eff * bytes_per_param_per_dir / (6 * link_bw)
```

必须跟上的只有链路吗？不是，而且它原来甚至不是最慢的。在远端，CPU 每一步必须对 $N$ 个参数跑 AdamW。设 $s_\textrm{adam}$ 是它每个参数所需的时间。若 $6NT / P_\textrm{eff} \geq N s_\textrm{adam}$，它的更新就藏在这一步后面，这给出同一类的第二个门槛，

$$
T \;\geq\; T_\textrm{cpu} = \frac{P_\textrm{eff}\, s_\textrm{adam}}{6},
$$

又没有 $N$。什么设定 $s_\textrm{adam}$？AdamW 的算术对现代处理器几乎不花费什么。花费时间的是访存量。对每一个参数，更新搬三组操作数：

- 它读 bf16 梯度并把它写成 fp32，2 + 4 字节；
- 它读主权重、梯度和两个矩，并写权重和矩，16 + 12 字节；
- 它读新权重并把它写成 bf16，4 + 2 字节。

那是 $q = 40$ 字节的操作数。若它们全部以三元组的 90 GB/s 在核与内存之间走，一个参数要 0.45 ns。三元组的 90 GB/s 是与这个计数相配的速率，因为两者都漏掉写分配读取。

下一个单元格在八个线程上测量 $s_\textrm{adam}$。它为 GPU 所能跑的最快——它最好矩阵乘积的 $P_\textrm{eff}$，`hw_calibrate` 从记录的微基准读它——印出两个门槛。（在输出里，`beta_l` 是我们的 $\beta_\textrm{link}$，`B_triad` 是三元组的速率。）

```{.python .input #memory-tiers-offload-threshold}
%%tab pytorch
calib = d2l.hw_calibrate(log=d2l.hw_box_log('box-microbench'))
P_eff = calib['P_eff_bf16']  # FLOP/s, the GPU's best bf16 product
s_adam = d2l.hw_cpu_adam_bench(threads=8)  # seconds per parameter
q = 2 + 4 + 16 + 12 + 4 + 2  # bytes of operands per parameter
B_triad = dram['triad']  # GB/s, so q / B_triad is in ns
T_link = d2l.offload_breakeven(P_eff, beta_pinned)
T_cpu = P_eff * s_adam / 6
print(f'CPU update: {s_adam * 1e9:.2f} ns per parameter; q / B_triad = '
      f'{q} B / {B_triad:.0f} GB/s = {q / B_triad:.2f} ns')
print(f'at P_eff = {P_eff / 1e12:.0f} TFLOP/s: T_link = P_eff / (3 beta_l) '
      f'= {round(T_link, -2):,.0f} tokens per GPU')
print(f'T_cpu = P_eff s_adam / 6 = {round(T_cpu, -2):,.0f} tokens per GPU: '
      f'the {"CPU" if T_cpu > T_link else "link"} binds')
```

更新每个参数要 0.34 ns。这少于我们计数的 0.45 ns，因此那个计数并不是下限。一部分访存量从不离开缓存：例如一个张量的 fp32 梯度，被写出并立刻再读。计数准到三分之一以内，我们不再向它要更多。

门槛是链路 2,300 个词元、CPU 9,700。推导把全部小心花在上面的那条链路，不是极限。按这些数字，跑 Adam 的处理器比喂它的线慢四倍。更多内存通道会降低这台机器的门槛，更快的链路不会（练习 :exref:`ex_lm_hw_tiers-eight-gpus` 问八张 GPU 共享一台主机时会发生什么）。也注意 $N$ 已经从门槛里掉出去，没有从这一步里掉出去：82 亿参数各 0.34 ns，几乎是 3 s 的更新，因此卸载的 Qwen3-8B 要至少那么长的步。

我们也应当说出卸载对这台机器没有做什么。它去掉每个参数 16 字节里的 12。剩下的四，bf16 的权重和梯度，对 Qwen3-8B 合计 33 GB，这台机器的一张卡有 24。单靠卸载不能把这个模型带到我们的一张卡上，检验这个条件的那次运行用一个更小的。

### 卸载的运行（The Offloaded Run）
:label:`subsec_lm_hw_offload_run`

现在是实验。模型是 Qwen3 风格的 transformer，有 8.2 亿参数：16 层、宽度 2,048、词表 32,768 个词元，输入和输出共用一份嵌入矩阵。它的 bf16 权重和梯度在一张 GPU 上。它的主权重和矩，每个参数 12 字节或大约 10 GB，在锁页主机内存里。$T$ 个词元的一步以 4,096 个词元的微批量、带梯度累积来跑，因此激活的内存不随 $T$ 增长。（低于 4,096 个词元时，一步是一条更短的序列。）

ZeRO-Offload 的一个细节使重叠成为可能，它有代价。若一步等待它自己的更新，最后出现的那些梯度——第一层的那些——将不得不向下走、被处理并回来，下一次前向传播才能开始，GPU 在此期间闲着。*延迟参数更新*（delayed parameter update）去掉这次等待。第 $k$ 步的梯度被送下去并处理时，GPU 已经用它所拥有的权重计算第 $k+1$ 步。第 $k$ 步的更新有整个第 $k+1$ 步可以到达，并在第 $k+2$ 步之前被装上。于是一步所用的权重陈旧一次更新。在我们的运行里，每一个梯度张量在反向传播一完成它时，就在一条旁路流上离开，CPU 上的一个线程在每个张量落地时更新它，新权重在第二条旁路流上回来。

以整步作为窗口，一步的预言时间是三个时间里最大的那个：计算、传输和更新。运行各自测量三者，并在从 1,024 到 131,072 个词元的八个尺寸上测量卸载的一步。比较之前需要一处修正。这个模型不以 $P_\textrm{eff}$ 训练，也没有训练步这样做，因为一步多于一次理想矩阵乘积。因此上一单元格的门槛是这次运行的上界，`plot_offload` 从这次运行自己的时间计算它自己的门槛：计算花费与传输和更新里较慢的那个一样久的那一步尺寸。

```{.python .input #memory-tiers-offload-run}
%%tab pytorch
run = d2l.hw_offload_run('box')
d2l.plot_offload(run)  # predicted from the run's own rate and times
```

这次运行以 88 TFLOP/s 训练，大约是 $P_\textrm{eff}$ 的一半。单是它的传输每步要 0.09 s，它的更新在 GPU 旁边忙碌时要 0.38 s（独自跑时 0.31 s）。CPU 在这里也在约束，这次运行的门槛是计算要 0.38 s 的那一步尺寸，6,700 个词元。

图显示两种情形。到 4,096 个词元，橙色的卸载步无论尺寸如何都花费同样的时间，即 CPU 更新的时间：GPU 已经做完并在等。从 8,192 个词元起，它跟着只计算的一步的蓝线。两者之间的拐角，按测得点拟合，落在 6,600 个词元，对照预言的 6,700。两者相符到十分之一以内，对一个取三个时间里最大者的公式，这已经是可以要求的全部。超过那个尺寸的两倍时，卸载的一步比只计算、完全不跑优化器的一步长 0.02 s，不到那么长一步的 3%。住在比 GPU 自己的内存远四十倍的优化器，一旦步够长，每步花费百分之二秒。

红色曲线是同样的运行，优化器用 32 个线程而不是 8 个，它到处都更慢。最后一行说出原因。在 8,192 个词元时，GPU 自己的工作独自跑要 0.45 s，旁边有八个优化器线程时 0.46 s，旁边有 32 个时却是 0.65 s。内存限制更新，因此额外的线程几乎不加快它，它们还与最要紧的那个线程竞争：启动 GPU 计算核的那个线程。CPU 优化器应当用很少的线程，绑到核上，并给启动线程一个自己的核。

实验的两个极限应当说出来。它测量时间，别的什么也不测。用陈旧一次更新的权重训练达到同样的损失，是 ZeRO-Offload 作者的发现，他们在训练的早期步之后打开延迟，我们没有重复它。

并且我们公式里的链路项太慷慨。它给每个方向平台的 25 GB/s，在那个速率下这个模型的 $2N$ 字节会在不到 0.07 s 越过。两个方向同时发送时，梯度和权重需要 0.09 s。那大约是两个方向合计 36 GB/s，或每边 18。它也是一座主机桥后面两张卡合计收到的速率，这暗示一张卡的两个方向共享一座桥，很像两张卡那样。每边 18 GB/s 和满的 $P_\textrm{eff}$ 时，链路的门槛略多于 3,000 个词元，而不是 2,300。于是线比处理器快三倍，而不是四倍。较慢的 CPU 在这里藏住了差别。在更快的处理器后面，它会显现。

### 权重、活动缓存与激活（Weights, Active Caches and Activations）
:label:`subsec_lm_hw_offload_weights`

同样的条件说出哪些字节必须留下。取解码器的权重。对 $b$ 条序列的批量，一次解码步每条序列大约做 $2N$ 次浮点运算，并读 bf16 权重的全部 $2N$ 字节。若权重住在主机内存里，每一步会为 $2Nb$ 次浮点运算的工作，把 $2N$ 字节拉过链路，也就是每字节 $b$ 次浮点运算。卸载条件于是要求 $b \geq R_\textrm{link}$，在这台机器上大约 7,000 条序列的批量。没有任何交互服务在一张 GPU 上有这样的批量；容量把我们的停在 2,048 个词元的 17 条序列（:numref:`sec_lm_workload_hardware`）。只有在没有人等待词元时，权重才能从主机内存或驱动器流过来。FlexGen :cite:`Sheng.Zheng.Yuan.ea.2023` 为离线作业这样做，ZeRO-Infinity :cite:`Rajbhandari.Ruwase.Rasley.ea.2021` 在同样的记账下把训练状态的卸载扩展到驱动器。活动序列的键值缓存处在权重的位置：一次解码步读它的全部，并对每字节做的算术远远太少（练习 :exref:`ex_lm_hw_tiers-active-kv`）。

激活落在优化器状态和权重之间。一层在前向传播里写出它们，并在同一步的反向传播里读一次，因此留在主机内存里的每一个字节越过链路两次。一块为反向传播每个词元保留大约 $20d$ 个值，其中 $d$ 是模型的宽度（:numref:`subsec_mp-anatomy`），在 bf16 下每个值有两字节。于是一步的字节和浮点运算随它的词元一起增长，没有一步长到能帮忙。决定的是模型：每字节的浮点运算随它的宽度增长。对 Qwen3-8B，它们合计大约 7,000，碰巧是这台机器链路的脊（练习 :exref:`ex_lm_hw_tiers-activations`）。纸面上这个情形太接近，无法判定，而且纸面是慷慨的，因为它给了链路两个方向的满速率。激活可以离开层很宽、链路很快的 GPU。在这台机器上，它们最好留在原地。

### 缓存的前缀（Cached Prefixes）
:label:`subsec_lm_hw_kv_reuse`

不在用的缓存是另一回事。假定 $n$ 个词元的前缀以前算过：每一个请求共享的系统提示、一份长文档、一段对话较早的轮次。它的缓存占 $n\,k_\textrm{KV}$ 字节，对 Qwen3-8B 每个词元 144 KiB。当一个以这个前缀开头的请求到达时，服务器可以从缓存停放的那一层加载它，也可以再跑一遍预填充。

哪一个更快？加载要 $\alpha + n\,k_\textrm{KV} / \beta$，用这一层的延迟和带宽。重算要一次预填充，它的浮点运算 :numref:`subsec_lm_hw_cards` 用两项数过。各层的矩阵贡献 $2 N_\textrm{body}\, n$。这里 $N_\textrm{body}$ 只数各层的参数，Qwen3-8B 的 82 亿里的 69.5 亿，因为嵌入是一次查找，输出头只为最后一个词元跑。注意力加上一项随 $n^2$ 增长、并在交叉长度 $n_\times$——对这个模型大约 47,000 个词元——等于第一项的项。若我们把延迟放在一边，当

$$
\frac{n\,k_\textrm{KV}}{\beta} \;<\;
\frac{2 N_\textrm{body}\, n\,(1 + n / n_\times)}{P_\textrm{eff}}.
$$

时，加载是两者里更快的。长度 $n$ 除了注意力的修正以外都消掉，剩下的是对这一层带宽的一个条件：

$$
\beta \;>\; \frac{k_\textrm{KV}\, P_\textrm{eff}}
{2 N_\textrm{body}\,(1 + n / n_\times)}.
$$
:eqlabel:`eq_lm_hw_kv_breakeven`

到一阶，前缀的长度不要紧：一层快到足以持有缓存，或者不够。对 Qwen3-8B 和这台机器的 $P_\textrm{eff}$，门槛对短前缀是 1.8 GB/s，在 40,960 个词元的完整上下文时落到大约 1 GB/s。它又是卸载条件。一次预填充对它留下的每一字节缓存做 $2 N_\textrm{body} / k_\textrm{KV}$，大约 94,000，次浮点运算，若一层的脊 $P_\textrm{eff} / \beta$ 低于那个数字，它就可以持有缓存。`kv_load_vs_recompute` 计算两个时间，带延迟和带完整的预填充模型，并搜索加载至少一样快的最短前缀。

```{.python .input #memory-tiers-kv-def}
%%tab pytorch
def kv_load_vs_recompute(cfg, n, link_bw, p_eff, chip=None,  #@save
                         alpha=0.0, n_max=None, beta_eff=None):
    """Seconds to load the KV cache of prefixes of n tokens over a link
    (alpha + n k_KV / link_bw) and to recompute them (ServingModel's
    prefill_time at p_eff and the memory rate beta_eff, by default the
    chip's datasheet; chip None: FLOPs alone), and the crossover: the
    shortest prefix up to n_max (the model's context) from which loading
    is at least as fast (inf if none)."""
    chip = d2l._flops_only_chip(p_eff) if chip is None else chip
    m = d2l.ServingModel(cfg, chip, calib=dict(
        P_eff_bf16=p_eff, beta_eff=beta_eff or chip.mem_bw_tbs * 1e12))
    k = m.kv_bytes_per_token()  # bytes of K and V per token, all layers
    n_max = n_max or cfg.max_position_embeddings

    def times(x):
        return alpha + x * k / link_bw, np.array([m.prefill_time(int(v))
                                                  for v in x])
    grid = np.unique(np.geomspace(1, n_max, 400).astype(int))
    load, recompute = times(grid)
    loses = np.flatnonzero(load > recompute)  # the last prefix it loses at
    first = 0 if len(loses) == 0 else loses[-1] + 1
    load_n, recompute_n = times(np.asarray(n))
    return dict(n=np.asarray(n), load_s=load_n, recompute_s=recompute_n,
                k_kv=k, n_max=n_max,
                crossover=grid[first] if first < len(grid) else np.inf)
```

我们把它用到 8,192 个词元的前缀上，它的缓存是 1.2 GB，以及分片表的三层，带着它们拟合的 $\alpha$ 和 $\beta$。

```{.python .input #memory-tiers-kv-recompute}
%%tab pytorch
prefix = 8192  # tokens of a cached prompt
kv = {tier: d2l.kv_load_vs_recompute(cfg_8b, [prefix], r.beta, P_eff, chip,
                                     alpha=r.alpha,
                                     beta_eff=calib['beta_eff'])
      for tier, r in rule.iterrows()}  # fitted alpha, beta; NVMe: one reader
d2l.show_table(pd.DataFrame({
    'load 8K (ms)': [x['load_s'][0] * 1e3 for x in kv.values()],
    'recompute 8K (ms)': [x['recompute_s'][0] * 1e3 for x in kv.values()],
    'load wins from': [d2l.prefix_words(x['crossover'], x['n_max'])
                       for x in kv.values()]}, index=kv))
```

重算前缀大约要 0.8 s。从主机内存加载它的缓存要 49 ms，少十六倍，并且加载对任何长度的前缀都赢，因为即使重算一段短前缀也必须把每一个权重读一次。从驱动器，由只有一个未完成请求的单个读取者来读，加载大约要半秒。它仍在每一个长度上赢，因子 1.6，保持许多未完成请求的读取者会好大约三倍。从对象存储，加载要 15 s，在模型的上下文之内从不赢。三层的带宽，25、2.5 和 0.08 GB/s，分别远在门槛之上、刚好在它之上和远在它之下，正如三种结果所要求的。

因此键值缓存的层是 GPU 内存、主机内存和快的驱动器，按这个次序，到那里它们结束。表漏掉两件事。从驱动器加载的缓存仍必须越过主机链路，许多服务器共享的一层把它的带宽在它们之间划分。两者都移动数字，两者都不改变次序。

## 数据加载（Data Loading）
:label:`subsec_lm_hw_dataloading`

我们还没有问机器学习里关于存储最老的那个问题：驱动器能喂饱 GPU 吗？对图像，答案常常是否，除非小心。对语言模型，一次乘法就裁定它。我们的语料存成每个两字节的词元 id（:numref:`subsec_lm_tok_reference`）。以每秒一百万个词元训练的服务器——对一台机器是慷慨的速率——每秒读两兆字节。单元格测量驱动器对这样一份文件交出什么，用 `O_DIRECT` 读一次，以及 `PackedStream`——:numref:`sec_lm_data_path` 的加载器——在单个核上把它变成批量有多快。

```{.python .input #memory-tiers-data-rate}
%%tab pytorch
shards = d2l.fwedu_shards('100m')
read = d2l.hw_shard_read(shards, tokens=2**26)
tokens_per_s = 1e6  # a node training at a million tokens per second
need = tokens_per_s * shards.dtype.itemsize  # bytes/s of text
print(f'needed at 1M tokens/s: {need / 1e6:.0f} MB/s, '
      f'{round(read["drive_bps"] / need, -2):,.0f}x below the drive')
assert read['drive_bps'] > 1000 * need  # three orders of magnitude
```

驱动器对这份文件的单个读取者交出 2.7 GB/s，加载器的一个核每秒产出五千多万个词元。需求是 2 MB/s，低三个数量级，单元格末尾的断言把它钉在那里。文本预训练从不被存储约束。一万亿词元的语料是 2 TB，这台机器里驱动器的尺寸。

被存储约束的，落在训练循环周围。语料的准备把原始文本读和写许多遍（:numref:`chap_lm_data`）。图像、音频和视频每个例子带来兆字节，而文本每个词元带来字节。并且检查点一次写出全部状态。

对词元流本身，带宽是错的优化对象。另外三件事要紧。分片必须对它们所住的那一层够大，按上面的规则。流里的位置必须是一小块状态，重启的运行可以恢复它，正如 `PackedStream` 的游标。并且打开一个分片应当花费一次延迟，而不是每个例子一次延迟。从对象存储流式读取数据集的库，围绕这份清单来建：固定尺寸的分片、一份索引，以及一个位置，运行可以从一轮中间恢复。

## 数据中心服务器上的同样测量（The Same Measurements on a Data-Center Server）
:label:`subsec_lm_hw_tiers_node`

上面的一切都是在一台带消费级卡、一个 CPU 插槽和两块驱动器的机器上测量的。计划在一台数据中心服务器上做第二次运行：八张 40 GB 的 A100 卡、两个 CPU 插槽、一个共享文件系统，以及 GPUDirect Storage，一条驱动器把字节交进 GPU 内存、不在主机内存停留的路径。那次运行还不存在。单元格已经准备好它的日志，今天它印出一行，说这次运行还没有做成。
<!-- campaign: lm-hw-node-storage-v1 -->
<!-- When the log is registered: its entry `node` holds the per-NUMA host-copy sums, GPUDirect Storage against the bounce buffer, the shared file system and the skips; the cell then also calls `d2l.show_node_storage(log)`, and the predictions below are replaced by its lines. -->

```{.python .input #memory-tiers-node-twin}
%%tab pytorch
node = d2l.tier_table(d2l.hw_campaign_log('node-storage'))
```

下面是日志应当显示的，以及会反驳我们的。

主机链路排在第一。这样一台服务器的每一张 A100，无论是插槽里的卡还是板上的模块，都经同一种链路到达主机，第四代、16 条通道的 PCIe。因此它的锁页复制应当落在 24 到 27 GB/s 之间，我们的测量和包估计的范围。27 到 28 的速率意味着比我们假定的更大的有效载荷，高于 28 的速率是测量误差，低于 20 的速率是空闲链路或放错地方的缓冲区。两张卡坐在一座 PCIe 交换机后面时，我们预期这一对共享一个极限，正如这台机器的那些对。

缓冲区在那台服务器上可以放错地方，以这台机器不知道的一种方式。有两个插槽时，一个插槽内存里的缓冲区被复制到另一个插槽的 GPU，必须越过插槽之间的连接。我们预期这样的复制更慢，说不出慢多少。两个插槽速率相等，意味着那条连接有多余的带宽。

然后是 GPUDirect Storage。一块驱动器交出几 GB/s，主机链路交出 25。有或没有主机内存里的停留，驱动器都应当约束，从单块驱动器，两条路径应当交出大约同样多的每秒字节。直接路径省下的是 CPU 的复制和主机内存里的流量。从单块驱动器，比暂存路径快好几倍的直接路径，会反驳这个推理。有一个陷阱事先已知。若 GPUDirect Storage 的内核模块没有加载，NVIDIA 的基准 `gdsio` 在*兼容模式*（compatibility mode）下跑，它以直接路径的名义经主机内存暂存。日志必须说出跑的是哪一种模式。

最后，共享文件系统。它每个文件的延迟应当落在本地驱动器的几十微秒和对象存储的十分之一秒之间，:eqref:`eq_lm_hw_shard_eff` 于是给出它的分片尺寸。我们预期许多小文件读起来远慢于同样字节放在少数大文件里。若不是这样，关于分片的规则就比我们说的更弱。

向下搬一层的状态，仍是一张 GPU 的状态，承载它的链路结束在一张卡。Qwen3-8B 必须留在 GPU 内存里的那 33 GB，即使优化器离开之后，也装不进这台机器的一张卡。这样的模型必须分到若干 GPU 上。于是每一步字节从一张卡走到另一张，经过正是把我们的复制限制到四张卡、把我们两个方向的流量限制住的那些主机桥。它们如何从一张 GPU 到另一张，以及多快，是 :numref:`sec_lm_server_paths` 的主题。

## 小结

当 GPU 对越过链路的每一字节所做的浮点运算，多于链路的脊 $P_\textrm{eff} / \beta_\textrm{link}$——对这台机器的主机链路大约 7,000——时，状态可以住在更慢、更大的一层上。对主机内存里的优化器，这变成每张 GPU、每步的最少词元数，不依赖于模型的尺寸。在这台机器上，CPU 的 AdamW 那一遍设定那个数字，链路不设定，一次训练运行在预言的步尺寸上从等待走到完全重叠。同样的条件把权重和活动缓存留在 GPU 内存里，并让等待的缓存停在任何交出多于一到二 GB/s 的层上：主机内存或快的驱动器。速率必须测量，因为规格表给出上限：锁页复制得到 PCIe 线速率的五分之四，缺掉的五分之一属于协议。一次读取只有在 $9\alpha\beta$ 字节以上才得到一层带宽的十分之九，这就是为什么数据集保存在大分片里，并且每个词元两字节时，文本预训练从不被存储约束。

## 练习

1. **越过链路的活动缓存。** 假定每一条活动序列的键值缓存住在锁页主机内存里，每一次解码步经主机链路取它。对 $b$ 条序列、上下文 $L$ 个词元的一步，于是搬 $b L k_\textrm{KV}$ 字节。
    1. 一次解码步每条序列大约做 $2 N_\textrm{act}$ 次浮点运算。这里 $N_\textrm{act}$ = 76 亿数 Qwen3-8B 里一个词元被乘上的参数，也就是各层和输出头。证明卸载条件 :eqref:`eq_lm_hw_offload_overlap` 约束上下文 $L$，并且批量消掉。对 $k_\textrm{KV}$ = 144 KiB 和这台机器主机链路的脊，计算这个界限。
    1. 解码受内存带宽约束，不受浮点运算约束：这一步要 $(W + b L k_\textrm{KV}) / \beta_\textrm{eff}$，$W$ = 15.1 GB 权重，$\beta_\textrm{eff}$ = 920 GB/s（:numref:`sec_lm_workload_hardware`）。要求链路在 25 GB/s 时不比这一步更久。证明这约束总缓存 $b L$，并以词元计算这个界限。
    1. 两个界限对服务器可以把哪些缓存留在主机内存里说了什么？
   :exlabel:`ex_lm_hw_tiers-active-kv`

1. **越过链路的激活。** 一个 transformer 块为反向传播每个词元保留大约 $20d$ 个值，其中 $d$ 是模型的宽度。假定它们以 bf16 存储，在前向传播期间送到锁页主机内存，并在反向传播期间再取回。
    1. Qwen3-8B 有 $d$ = 4,096 和 36 层，持有 $N_\textrm{body}$ = 69.5 亿参数。计算每个词元、每一层的激活字节，一次训练步每个词元、每一层的浮点运算，以及一个方向上越过链路的每字节浮点运算。把结果与这台机器主机链路的脊相比较。
    1. 证明每字节的浮点运算既不依赖于一步里的词元数，也不依赖于层数，并且它们与 $d$ 成正比地增长。哪些模型可以经给定链路卸载它们的激活？
    1. 前向传播做一步浮点运算的三分之一，并且必须送出每一个字节。反向传播做三分之二，并且必须取回每一个字节。在这台机器上，每一遍以多大的因子错过这个条件？哪些层的激活在反向传播已经开始之后仍可能在向下的路上，让它们那样要花费什么？
   :exlabel:`ex_lm_hw_tiers-activations`

1. **八张 GPU 与一台主机。** 一台服务器的八张 GPU 把它们的优化器卸载到同一份主机内存，每一张每步处理 $T$ 个词元。
    1. 一张 GPU 状态的更新每步搬 $qN$ 字节的主机内存。证明，对一步取平均，一张 GPU 向主机要每秒 $q P_\textrm{eff} / (6T)$ 字节，无论模型的尺寸。
    1. 取 $q$ = 40 字节、维持 250 TFLOP/s 的 GPU，以及三元组以 90 GB/s 运行的主机内存，与这种数字节方式相配的速率。每张 GPU 每步必须处理多少个词元，八次更新才装得进主机的带宽？与链路的门槛相比较。
    1. 在这台机器上，一座主机桥后面的两张卡合计收到大约 36 GB/s，一张卡的两个方向共享大约同样多。假定一座桥一共通过 36 GB/s，给它的两张卡和两个方向。用这台机器的 $P_\textrm{eff}$，对全部四张卡同时卸载的情形，重新计算 $T_\textrm{link}$。
    1. 有些服务器用大约比 PCIe 快二十倍的链路，把它们的处理器接到 GPU。在这样一台机器上，$T_\textrm{link}$ 和 $T_\textrm{cpu}$ 变成什么，卸载条件背后的三个假定里哪一个在那里决定？
    1. 说出对服务器的两处改动和对优化器的一处改动，会降低第 2 部分的门槛。
   :exlabel:`ex_lm_hw_tiers-eight-gpus`

1. **PCIe 包。** 正文从主机到设备每个包 20 字节开销、回来 24，以及链路的十分之一给确认和流控，估计主机链路的速率。
    1. 对 128、256 和 512 字节的有效载荷，计算这个估计在 31.5 GB/s 链路上每个方向所允许的速率。哪一种有效载荷与我们在大页里两个方向测到的 26 GB/s 最相符？
    1. 两个方向每个包相差四字节。在第 1 部分的有效载荷下，它们的速率应当相差多少？从一块缓冲区到下一块移动五分之一的测量，能显示这样的差别吗，你会用哪些缓冲区去找它？
    1. 在你有管理员权限的机器上，`lspci -vv` 在设备的 `DevCtl` 行里把生效的有效载荷尺寸印成 `MaxPayload`。（`DevCap` 行说出设备可以接受什么。）为你的 GPU 读它，并用你自己的平台重复第 1 部分。
   :exlabel:`ex_lm_hw_tiers-packets`

1. **测过的页缓存。** 把一份 2 GiB 随机字节的文件写到本地驱动器。读它三次并给每次读取计时：两次用 `dd if=FILE of=/dev/null bs=1M`，然后一次加上 `iflag=direct`。
    1. 解释三个速率。其中哪一个是驱动器？在刚刚写过这份文件的机器上，为什么第一次读取也不是一次干净的测量？
    1. 若 `fio` 没有 `O_DIRECT` 就跑，本节的哪些图会显示主机内存而不是驱动器，大约在什么速率？
    1. 页缓存不只是陷阱。在什么条件下，它让训练运行的第二轮快于第一轮，在这台机器上数据集可以有多大才会那样？
   :exlabel:`ex_lm_hw_tiers-page-cache`

1. **队列深度。** 用 `fio`，对一份几 GiB 的文件，以 `O_DIRECT` 在随机偏移上读 4 KiB 的块（`--rw=randread --bs=4k --direct=1`），队列深度 1、8 和 32（`--iodepth`，用异步引擎例如 `io_uring`），各十秒。
    1. 在你跑深度 8 和 32 之前，从深度 1 的结果预言它们的每秒读取次数，假定驱动器并行服务未完成的请求。
    1. 预言在你的驱动器上哪里失败？把这次失败与我们在这台机器上、总深度 256 时找到的每秒 333,000 次读取的极限联系起来。
    1. 加载器从这样一台驱动器上的语料随机抽取几 KB 的文档。你的数字对它应当用多少个读取线程说了什么？
   :exlabel:`ex_lm_hw_tiers-queue-depth`

1. **核对过的分片规则。** 对象存储单元格的表 `obj` 持有每一次范围请求的尺寸和时间，`rule` 持有拟合的 $\alpha$ 和 $\beta$。
    1. 对单条流的每一个尺寸，把测得速率除以拟合的 $\beta$，并把结果与方程 :eqref:`eq_lm_hw_shard_eff` 的 $\eta(s)$ 相比较。模型在哪里最差？
    1. $\alpha$ = 0.1 s、$\beta$ = 80 MB/s 时，16 MiB 的范围得到带宽的哪一份？分片要多大才能到 99%？
    1. 加载器每次请求从本地驱动器读一个 2,048 个词元、4 KB 的训练窗口，正如分片表的耐心读取者。计算 $\eta$ 和它交出的每秒词元。对以每秒一百万个词元训练的服务器，那是问题吗？你的答案对规则何时要紧说了什么？
   :exlabel:`ex_lm_hw_tiers-shard-check`

1. **没有延迟。** 考虑没有延迟参数更新的卸载运行：一步的更新必须在下一步开始之前装上。用这次运行的数字：传输 0.09 s，更新独自 0.31 s，每个词元计算 56 µs。
    1. 若什么也不重叠，一步会取三个时间的和。从哪一步尺寸起，开销会低于 10%？
    1. 一个张量的梯度在反向传播到达它时就存在，因此它向下的行程和它的更新可以在反向传播继续时开始。更新最多能与这一步的哪一部分重叠？无论做什么，哪个张量的更新都暴露在外，为什么在带 6,700 万参数绑定嵌入的模型里那个张量是不幸的？从每个参数 0.34 ns 和链路的速率，估计它暴露的时间。
    1. 把延迟省下的时间，对照它引入的陈旧。对哪些步尺寸，你会不用延迟来训练？
   :exlabel:`ex_lm_hw_tiers-exposed-tail`

1. **两层的缓存存储。** 这个问题是开放的。服务器把等待的键值缓存留在主机内存里，满了就留在本地驱动器上。再次被需要的 $n$ 个词元的缓存，省下重算它的时间减去加载它的时间。
    1. 用 :eqref:`eq_lm_hw_kv_breakeven` 和表里的数字，对每一层表达每次命中和每字节缓存的节省。为什么前缀的长度几乎不要紧，取而代之什么要紧？
    1. 主机内存满了。提出一条规则，从缓存再次被需要的概率和它的尺寸，决定哪些缓存留在那里、哪些搬到驱动器、哪些被丢掉。
    1. 驱动器被 $r$ 台同时读取的服务器共享。第 2 部分的规则怎样变，在哪个 $r$ 上，这台机器的驱动器对 Qwen3-8B 不再值得用？
   :exlabel:`ex_lm_hw_tiers-kv-store`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §22.4]{.kicker}

内存与存储的层<br>**层及其速率 · 主机链路 · 驱动器与对象存储 · 卸载条件 · 缓存的前缀 · 分片**
:::
:::

::: {.slide title="装不进任何一张卡的状态"}
[问题]{.kicker}

以混合精度训练 Qwen3-8B，每个参数持有 16 字节：bf16 权重和梯度，fp32 主权重和两个 AdamW 矩。在*这台机器*上，一台 PCIe 服务器里的四张 RTX 4090 卡：

@!memory-tiers-opening

- 主机内存会把状态装下两次，驱动器和对象存储持有远更多。每一个这样的*层*都更大、更便宜、更慢、更远。
- 哪些字节可以住在低一层而不让 GPU 停顿？

::: {.d2l-note}
想法：若字节在路上时 GPU 有足够的算术可做，这个字节就可以住在链路的另一侧。
:::
:::

::: {.slide title="层的阶梯" layout="tall-output"}
[规格表与出版物]{.kicker}

每一层一行，各自带一个来源和一个日期。成本是从 9（每字节最贵）到 1 的名次。破折号表示没有厂商给出这个数字。

@!memory-tiers-tier-table

::: {.d2l-note}
每向下一步，带宽花费 6 到 15 倍，延迟远更多：主机内存 90 ns，驱动器 50 µs，对象存储 60 ms。
:::
:::

::: {.slide title="主机链路：上限与模型"}
[GPU 与主机内存之间]{.kicker}

- **上限。** 第四代 PCIe：16 条通道、每条 16 Gb/s，每 130 比特里 128 比特是数据，因此每个方向 $16 \times 16 \times \tfrac{128}{130} / 8 = 31.5$ GB/s。
- **锁页或可分页。** 复制引擎只有从锁在原地的页，才直接读主机内存。从可分页内存，驱动程序先复制进它自己的一块锁页缓冲区。
- **固定代价。** $s$ 字节的复制要一个延迟加上字节除以带宽：

$$t(s) = \alpha + \frac{s}{\beta}$$

::: {.d2l-note .rule}
`fit_alpha_beta` 用权重 $1/t^2$ 以最小二乘拟合 $\alpha$ 和 $1/\beta$，因此每一个点的相对误差同等计入，从 4 KiB 到 1 GiB。
:::
:::

::: {.slide title="在 GPU 的时钟上给复制计时"}
[hw_h2d_bench]{.kicker}

复制在两个 CUDA 事件之间背靠背地跑，多到持续几毫秒。锁页复制被排队，可分页复制阻塞它的调用者。

@-memory-tiers-h2d-bench[12-21]

::: {.d2l-note}
第一轮预热。函数返回其余各轮的中位数，以及由此得出的速率。
:::
:::

::: {.slide title="给一层计时之前的四条预防"}
[测量另一台机器需要什么]{.kicker}

| 预防 | 原因 | 否则 |
|---|---|---|
| 大复制 | 小复制花费它的延迟，几乎没有别的 | 停在几 MB 的扫描报告过低的速率 |
| 负载下的链路 | 空闲的 PCIe 链路退回到第一代 | 链路看起来比实际慢八倍 |
| 内存里静止的缓冲区 | 核刚刚写过的字节仍在它们的缓存里，复制引擎必须从那里得到服务 | 对 16 MiB 的缓冲区，18 GB/s 而不是 26 |
| 绑定的 CPU 线程 | 线程落在哪里，决定它们共享哪些缓存和内存路径 | 不同启动上两个不同的速率 |

::: {.d2l-note .warn}
填一块锁页缓冲区并立刻送出的数据加载器，工作在第三行较慢的那一种情形里。
:::
:::

::: {.slide title="锁页复制达到线速率的五分之四"}
[记录扫描，4 KiB 到 1 GiB]{.kicker}

::: {.cols .vc}
::: {.col}
- **锁页，主机到设备：** 25 GB/s（最大复制上 24 到 26），31.5 的 79%。延迟 5 µs。
- **锁页，2 MiB 页：** 一兆字节以上的每一个尺寸，两个方向 26 GB/s。
- **锁页，4 KiB 页，32 MiB 以上：** 23 到 26 GB/s 的级，每次分配一级。设备到主机落到 20。
- **可分页：** 15 GB/s，锁页速率的五分之三，调用者被阻塞。
:::

::: {.col .fig .big}
@!memory-tiers-host-link[out=2]
:::
:::
:::

::: {.slide title="缺掉的五分之一：PCIe 包"}
[一个估计，假定有效载荷尺寸]{.kicker}

GPU 从主机内存读的数据以包到达，有效载荷之外还有 20 字节：12 字节的头，以及 8 字节的成帧和校验和。确认和流控大约拿走链路的十分之一。

| 有效载荷 | 留给数据的份额 | 再减十分之一，对 31.5 GB/s |
|---|---|---|
| 128 字节 | $128/148 = 86\%$ | 24.5 GB/s |
| 256 字节 | $256/276 = 93\%$ | 26 GB/s |
| 测得，2 MiB 页 | 84% | 26 GB/s |
| 测得，4 KiB 页 | 79% | 25 GB/s |

::: {.d2l-note}
链路交出它的协议所允许的。小页的缓冲区在 32 MiB 以上落到它之下，落下的量属于那次分配。对原因的一个猜想：IOMMU 如何映射一次给定的分配。
:::
:::

::: {.slide title="四张卡共享两座主机桥" layout="tall-output"}
[四张卡得到一条链路的四倍吗？]{.kicker}

同时对一张、两张和四张卡的 256 MiB 复制，作为合计速率，以及用 2 GiB 数组上三种运算测量的主机内存。

@!memory-tiers-four-cards

::: {.d2l-note}
否：71 GB/s，一张卡四倍的 68%。一座桥后面的一对得到 36 GB/s，两座桥后面的一对 50。主机内存读 124 GB/s，因此桥在约束，链路和内存都不在。
:::
:::

::: {.slide title="主机内存大约搬 120 GB/s"}
[八通道 DDR4-3200：纸面上 204.8 GB/s]{.kicker}

核写入一条缓存线之前，先从内存读这条线。这次*写分配*读取搬动通常计数漏掉的字节。

| 运算 | 每个元素所数字节 | 所数速率 | 带写分配所搬 |
|---|---|---|---|
| 一个数组的求和 | 4 | 124 GB/s | 124 GB/s |
| 复制 | 8 | 82 GB/s | 大约 120 GB/s（12 字节） |
| 三元组 $a = b + 3c$ | 12 | 90 GB/s | 120 GB/s（16 字节） |

::: {.d2l-note}
三种运算给出一个答案：通道速率的五分之三。这台机器上编译过的 STREAM 运行相符。五分之二为什么缺掉没有测量。
:::
:::

::: {.slide title="驱动器：深度上的大读取很快"}
[带 O_DIRECT 的 fio，两块镜像 NVMe 驱动器]{.kicker}

::: {.cols .vc}
::: {.col .narrow}
- **在深度上**（实线）：小块每秒 333,000 次读取，大块 7.3 GB/s。极限在大约 22 KB 相遇。
- **一次一个请求**（虚线）：小块少一个数量级，即使 4 MiB 也低于一半。
- **镜像：** 两块驱动器都服务读取，两份规格表的 88%。
:::

::: {.col}
@!memory-tiers-nvme[out=2]
:::
:::
:::

::: {.slide title="对象存储：十分之一秒，然后是兆字节"}
[经公共互联网的范围请求]{.kicker}

本书桶里一份文件的 64 KiB 到 64 MiB 范围，一次一个请求，各自在一条新连接上，然后八个范围同时。

@!memory-tiers-object-store

- **延迟**接近 0.1 s：要解析的名字、要打开并加密的连接、要回答的请求。
- **一条流**交出略低于 100 MB/s。数字逐小时移动百分之几十。

::: {.d2l-note .warn}
八条流在这里几乎不胜过一条。一条流大概已经填满我们连接的大部分（未检验）。
:::
:::

::: {.slide title="阶梯上的这台机器"}
[规格表的柱，测得的圆点]{.kicker}

带宽跨越五个多数量级，延迟从纳秒到十分之一秒。没有圆点的柱，是我们并不拥有的器件。

@!memory-tiers-tiers-measured[out=2]
:::

::: {.slide title="规格表与测量"}
[规格表说出被测量的地方]{.kicker}

@!memory-tiers-tiers-measured[out=1]

- GPU 内存和镜像驱动器到达它们规格表的五分之一以内。
- 主机链路达到 0.79：其余是包开销。
- 主机内存达到 0.60，我们说不出为什么。

::: {.d2l-note .rule}
规格表带宽是上限。一台机器交出的份额必须一层一层地测量。
:::
:::

::: {.slide title="分片规则：半带宽尺寸的九倍"}
[一次读取必须多大？]{.kicker}

$s$ 字节的读取要 $\alpha + s/\beta$，并得到带宽的这一份：

$$\eta(s) = \frac{s}{\alpha\beta + s}$$

在 $s = \alpha\beta$ 时一半，只有在 $s_{90} = 9\,\alpha\beta$ 时十分之九。

@!memory-tiers-shard-rule

::: {.d2l-note}
对象存储的带宽最低，却要最大的读取：它的延迟几乎是主机链路的两万倍。慢的存储要大文件，因为它远。
:::
:::

::: {.slide title="状态的种类与 GPU 多久需要它们一次"}
[Qwen3-8B，82 亿参数]{.kicker}

| 状态 | 字节 | GPU 需要每一个字节 |
|---|---|---|
| 权重和梯度，bf16 | $4N$ = 33 GB | 每一步之内 |
| 主权重和矩，fp32 | $12N$ = 98 GB | 每一次训练步一次 |
| 激活 | 随每步词元增长 | 两次：前向写出，反向读一次 |
| 键值缓存 | 每个词元 144 KiB | 每一次解码步，或它的序列等待时完全不需要 |
| 数据集，词元 id | 每个词元 2 字节 | 每一遍一次，按顺序 |
| 检查点 | fp32 状态 | 从不，直到一次失败 |

::: {.d2l-note}
一个字节每单位工作被需要多少次，决定它可以住多远。
:::
:::

::: {.slide title="卸载条件：链路有一个脊"}
[中心推导]{.kicker}

$F$ 次浮点运算的一步，需要 $S$ 字节越过带宽 $\beta_\textrm{link}$ 的一条链路，同时 GPU 达到 $P_\textrm{eff}$。传输重叠时，若

$$\frac{F}{S} \;\geq\; R_\textrm{link} = \frac{P_\textrm{eff}}{\beta_\textrm{link}}$$

GPU 从不等待。

- **左边：** 工作负载对所搬每一字节所做的浮点运算。
- **右边：** 一个字节越过期间 GPU 能做的浮点运算。
- **这台机器：** 172 TFLOP/s 除以 25 GB/s 大约是每字节 7,000 次浮点运算，对照卡自己内存测得的大约 180。

::: {.d2l-note .warn}
假定：完全重叠、不承载别的东西的链路，以及跟得上的远端。
:::
:::

::: {.slide title="主机内存里的优化器"}
[ZeRO-Offload]{.kicker}

权重和梯度以 bf16 留在 GPU 上。主权重和矩，每个参数 16 字节里的 12，搬到锁页主机内存，CPU 跑 AdamW。

- **每步：** $2N$ 字节的梯度向下走，同时 $2N$ 字节的新权重向上来，对 $T$ 个词元做 $F = 6NT$ 次浮点运算。
- **条件：** $6NT / P_\textrm{eff} \geq 2N / \beta_\textrm{link}$，因此

$$T \;\geq\; T_\textrm{link} = \frac{P_\textrm{eff}}{3\,\beta_\textrm{link}}$$

::: {.d2l-note .rule}
$N$ 已经掉出去。这个条件关乎一步的尺寸，对十亿参数和一千亿参数相同。在 250 TFLOP/s 和 25 GB/s 时：大约 3,300 个词元。
:::
:::

::: {.slide title="CPU 在链路之前约束"}
[第二个门槛]{.kicker}

CPU 每个参数需要 $s_\textrm{adam}$ 秒，因此 $T \geq T_\textrm{cpu} = P_\textrm{eff}\, s_\textrm{adam} / 6$。更新每个参数搬 40 字节操作数，在三元组的速率下 0.45 ns。

@!memory-tiers-offload-threshold

::: {.d2l-note}
测得的 0.34 ns 低于计数，因为一部分访存量留在缓存里。按这些数字，跑 Adam 的处理器比喂它的线慢四倍。对 82 亿参数，一次更新要几乎 3 s。
:::
:::

::: {.slide title="延迟参数更新"}
[什么让整步成为一个重叠窗口]{.kicker}

- **没有延迟时**，最后出现的那些梯度将不得不向下走、被处理并回来，下一次前向传播才能开始，GPU 闲着。
- **有它时**，GPU 用它所拥有的权重计算第 $k+1$ 步，同时第 $k$ 步的更新在路上并被计算。它在第 $k+2$ 步之前被装上。
- **代价：** 每一步使用陈旧一次更新的权重。
- **预言的步时间：** 计算、传输和更新的时间里最大的那个。

::: {.d2l-note .warn}
我们的运行只测量时间。陈旧权重达到同样的损失，是 ZeRO-Offload 作者的发现，我们没有重复。
:::
:::

::: {.slide title="在预言的步尺寸上从等待到重叠"}
[8.2 亿参数，优化器在主机内存里]{.kicker}

::: {.cols .vc}
::: {.col}
- 这次运行以 88 TFLOP/s 训练。它的更新要 0.38 s，因此 CPU 在约束。**预言**交叉 6,700 个词元，**测得** 6,600。
- 超过那个尺寸的两倍时，卸载的一步比只计算长 0.02 s。
- **传输**在两个方向都忙碌时要 0.09 s：每边 18 GB/s，不是 25。线比 CPU 快三倍，不是四倍。
- **32 个优化器线程**（红）把 GPU 自己的工作从 0.45 s 拖慢到 0.65 s：它们与启动它的计算核的那个线程竞争。
:::

::: {.col .fig .big}
@!memory-tiers-offload-run[out=2]
:::
:::
:::

::: {.slide title="哪些状态可以越过主机链路"}
[一个条件，五个判决]{.kicker}

| 越过主机链路的状态 | 所搬每字节的浮点运算 | 这台机器上所需 | 判决 |
|---|---|---|---|
| 优化器状态，训练 | $3T$ | $T \geq 2{,}300$ 个词元，测得 3,100（CPU：9,700） | 是，对长步 |
| 激活，宽度 $d$ | 随 $d$ 增长，不随 $T$ | 至少 7,000；Qwen3-8B 达到大约 7,000 | 太接近，无法判定 |
| 解码器的权重，批量 $b$ | $b$ | $b \geq 7{,}000$ 条序列 | 只对离线作业 |
| 活动序列的缓存，上下文 $L$ | 大约 $10^5 / L$ | $L \leq 15$ 个词元 | 否 |
| 数据集的词元 id | 数十亿 | 总是满足 | 任何一层 |

::: {.d2l-note}
即使优化器离开，Qwen3-8B 的权重和梯度也是 33 GB，多于一张 24 GB 的卡。
:::
:::

::: {.slide title="停放的缓存：加载或重算"}
[Qwen3-8B 的 8,192 个词元前缀，1.2 GB 缓存]{.kicker}

加载要 $\alpha + n\,k_\textrm{KV}/\beta$。重算是一次预填充。没有延迟时，当

$$\beta \;>\; \frac{k_\textrm{KV}\, P_\textrm{eff}}{2 N_\textrm{body}\,(1 + n / n_\times)}$$

加载更快，对短前缀是 1.8 GB/s，在完整上下文时大约 1 GB/s。

@!memory-tiers-kv-recompute

::: {.d2l-note}
缓存的层：GPU 内存、主机内存、快的驱动器。到那里它们结束。
:::
:::

::: {.slide title="文本预训练从不被存储约束"}
[数据加载]{.kicker}

以每秒一百万个词元训练的服务器，读每个两字节的词元 id：2 MB/s。

@!memory-tiers-data-rate

- **存储在别处约束：** 语料准备、图像和视频、检查点。
- **对词元流：** 大于它们那一层 $9\alpha\beta$ 的分片、重启可以恢复的游标，以及每个分片一次延迟，而不是每个例子一次。
:::

::: {.slide title="待定：数据中心服务器上的同样测量"}
[待核对的预测]{.kicker}

尚未运行：一台带八张 A100 卡、两个插槽、一个共享文件系统和 GPUDirect Storage 的服务器。本套幻灯片的数字是这台机器的。

| 量 | 预测 | 什么会反驳它 |
|---|---|---|
| 一张 A100 的锁页平台 | 24 到 27 GB/s | 高于 28：测量误差；低于 20：空闲链路或远处的缓冲区 |
| 另一个插槽上的缓冲区 | 更慢，慢多少我们说不出 | 两个插槽速率相等 |
| GPUDirect Storage，一块驱动器 | 大约暂存路径的速率 | 比暂存快好几倍 |
| 共享文件系统 | 每个文件的延迟在驱动器的和对象存储的之间 | 小文件和大小文件一样快 |
:::

::: {.slide title="核对：脊、门槛与分片"}
[核对]{.kicker}

1. 一张 GPU 在 50 GB/s 的链路后面维持 300 TFLOP/s。链路的脊是多少，从每步多少个词元起，卸载的优化器藏在计算后面？
2. 一层在 2 ms 之后作答，然后交出 1 GB/s。哪一次读取得到它带宽的十分之九？
3. 为什么服务批量 16 的解码器，它的权重不能住在主机内存里？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** (1) 每字节 6,000 次浮点运算，$T_\textrm{link}$ 是它的三分之一，2,000 个词元，若 CPU 跟得上。(2) $9\alpha\beta = 18$ MB。(3) 这一步对权重的每一字节做 16 次浮点运算，链路的脊是数千。
:::
:::
:::

::: {.slide title="小结：哪些字节可以住在低一层"}
[要点]{.kicker}

| 问题 | 回答 | 这台机器上的数字 |
|---|---|---|
| 状态何时可以越过链路？ | 所搬每字节的浮点运算高于 $P_\textrm{eff}/\beta_\textrm{link}$ | 每字节 7,000 次浮点运算；GPU 内存大约 180 |
| 主机内存里的优化器？ | 是，在忽略 $N$ 的步尺寸之上 | 链路 2,300 到 3,100 个词元，CPU 9,700 |
| 权重、活动缓存？ | 否：批量 $b$ 时权重每字节 $b$ 次浮点运算 | 需要 7,000 的批量 |
| 等待的缓存？ | 在高于 1 到 2 GB/s 的层上 | 从主机内存 49 ms，重算 0.8 s |
| 主机链路交出什么？ | 线速率的五分之四，锁页 | 25 GB/s；可分页 15；一座桥 36 |
| 分片有多大？ | 大于 $9\alpha\beta$ | 驱动器 1 MB，对象存储 73 MB |
:::
