# 服务器内部的数据通路（Data Paths inside a Server）
:label:`sec_lm_server_paths`

我们在 :numref:`sec_multi_gpu_concise` 用四张 GPU 训练时，卡以大约 2.4 GB/s 交换它们的梯度。同样的卡坐在 PCIe 插槽里，那些线每个方向承载多于 30 GB/s，:numref:`subsec_lm_hw_host_link` 刚刚测到锁页主机内存与一张卡之间的一次复制大约 25 GB/s。一套线给我们三个速率，后两个之间差十倍。我们第一次遇见这个差距时，用两步解释它。我们这台机器的卡不能互相寻址，因此每一个字节都绕道主机内存，两张卡之间的复制于是不能快过到一张卡的复制。剩下的十倍，我们追溯到跑这次交换的库，它用自己的计算核（kernel）沿着那条绕路搬运字节。两句话都是真的。它们建立在一次基准、一对卡、一台机器上，我们会看见连这一对的选择也不是无辜的。

你下一台要用的服务器会以不同方式布线。它可能是一台租来的、带八张数据中心 GPU 的机器，你知道它的小时价格，别的几乎不知道。它的哪些 GPU 能快速交换数据，哪些只能经 CPU？快速有多快？这个差别对你想跑的作业要紧吗？训练作业不是为了复制本身而在两张卡之间复制字节。它跑所有卡同时发送和接收的运算，其中有些比另一些更重地加载一台服务器的布线。

本节的想法是把服务器画成一张图。它的节点是 GPU、交换机、桥和 CPU 插槽。它的边是链路，每一条边有两个数字：一个延迟（latency），任何传输的固定时间，以及一个带宽。手里有了这张图，我们可以问任何两张卡它们的字节走哪条路，以及任何运算把多少字节推过最忙的那条边。我们不必猜这张图。每一台带 NVIDIA GPU 的机器在被请求时都把它印出来，作为一张矩阵。

在 :numref:`sec_lm_memory_tiers` 里，字节离开一张 GPU，去主机内存和存储，越过芯片外的第一条链路。这里它们在一台服务器内部从一张 GPU 走到另一张。服务器之间的网络随后出现在 :numref:`sec_lm_networks`。

```{.python .input #server-paths-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

我们先问的机器是*这台机器*（the box），本章这样称呼构建本书的那台机器：一台 PCIe 服务器里的四张 RTX 4090 卡（:numref:`fig_pcie_topology`）。命令 `nvidia-smi topo -m` 对每一对设备印出一个代码，表示它们之间是什么，`nvidia-smi topo -p2p r` 印出驱动程序是否让一张 GPU 读另一张的内存。`hw_capture` 跑这样一条命令并返回它的文本，因此在你的机器上这个单元格描述你的机器，下面的读数描述我们的。`show_topo` 把两张矩阵并排印出。为了对照，它还为两台我们没有测量的机器各加一行。它们的矩阵是用户贴在公开 GitHub issue 里的，单元格数里面的代码。

```{.python .input #server-paths-topology}
%%tab pytorch
topo = d2l.parse_topo_matrix(d2l.hw_capture('topo'))  # nvidia-smi topo -m
p2p = d2l.parse_topo_matrix(d2l.hw_capture('topo-p2p'))  # topo -p2p r
d2l.show_topo(topo, p2p, samples=('nvswitch-node', 'bridged-workstation'))
```

先读左边的矩阵。`PHB` 把 GPU 0 与 GPU 1、GPU 2 与 GPU 3 连起来：这样一对卡之间的路径经过一座*主机桥*（host bridge），PCIe 设备接到 CPU 的那个点。`NODE` 连接其余每一对，它们的路径经过同一颗 CPU 的两座主机桥。因此四张卡形成两对。右边的矩阵对每一对有同样的项，它不是好消息：`CNS` 代表 “chipset not supported”，这是驱动程序在说这里没有一张卡可以读另一张的内存。矩阵下面的一行说，全部四张卡接到同样的 64 个 CPU 核和一个内存节点。

两台样本机器看起来不同。在第一台里，它八张 GPU 的全部 28 对都带代码 `NV12`：十二条 NVLink，我们的卡没有的那种从 GPU 到 GPU 的直接链路。在第二台里，一台带五张 GPU 的工作站，有两对带那个代码，其余八对只经 PCIe 交换机（`PXB`）或跨两个内存节点（`SYS`）相关。

于是三台机器、五个代码。本节其余部分把代码变成一张图，并给每一条边放上一个速率。它测量我们拥有的那一台机器的边，并数并行训练的运算向一张图要什么。三台机器里有两台有这台机器所缺的链路，今天我们对那些能说的是推导和预测。我们把它标成这样。

## 作为图的服务器（The Server as a Graph）
:label:`subsec_lm_hw_server_graph`

一台服务器装着的不只是 GPU，离开一张 GPU 的字节经过其余的一些。让我们从 GPU 向外列出这些部件。

每一张 GPU 有一条到主机的 PCIe 链路。链路结束在一座主机桥，一棵 PCIe 设备的树在那里生根。一颗 CPU 有若干座主机桥，每一座服务几个插槽：在这台机器上，GPU 0 和 1 挂在一座下面，GPU 2 和 3 挂在另一座下面。插槽与它的主机桥之间可能有一座*PCIe 交换机*（PCIe switch），一块把一条链路扇出成若干条的芯片。八张 GPU 和它们的网卡（NIC）就是这样都在两颗 CPU 上找到位置。

带两个 CPU 插槽的服务器有两片这样的森林，由 CPU 厂商自己在插槽之间的互连连起来。一个插槽的核和接到它们的内存形成一个或多个*NUMA 节点*（NUMA node），即非均匀内存访问：从一个给定的核，另一个节点上的内存比它自己的更远。这台机器有一个插槽，它的矩阵报告了一个节点。

数据中心 GPU 有第二套链路，绕过这一切。*NVLink* 从 GPU 走到 GPU。它有两种形式，对应这样的 GPU 被出售的两种形式。PCIe 卡插进插槽，两张卡可以由一座*NVLink 桥*（NVLink bridge）连起来，跨它们顶边的一个连接器。SXM 模块没有插槽。在训练服务器的八 GPU 底板上，它与另外七个坐在一起，它的 NVLink 穿过板子到*NVSwitch* 芯片，把每一个模块连到每一个其他模块。在第一种形式里，一张 GPU 有一个快的伙伴。在第二种里它有七个。

拓扑矩阵给两台设备之间的路径在这个结构里必须穿过什么起名。:numref:`tab_lm_hw_topo_codes` 按工具自己图例的话，从近到远列出这些代码。关于一个词的警告是应当的。桥这个词在本节做三份工作，三者里只有一个是你可以拿在手里的连接器。主机桥是 CPU 的一部分，NVLink 桥连接两张卡，图例里朴素的 “PCIe 桥” 是一座 PCIe 交换机的端口。

:`nvidia-smi topo -m` 的关系代码：一台服务器两台设备之间的路径穿过什么，从近到远。
:label:`tab_lm_hw_topo_codes`

| 代码 | 两台设备之间的路径穿过 |
|---|---|
| `NV#` | 一组绑定的 # 条 NVLink |
| `PIX` | 至多一座 PCIe 桥 |
| `PXB` | 若干座 PCIe 桥，但没有主机桥 |
| `PHB` | 一座 PCIe 主机桥，通常在 CPU 里 |
| `NODE` | 一个 NUMA 节点两座主机桥之间的互连 |
| `SYS` | 两个 NUMA 节点之间的互连 |

图的一条边需要一个速率。对 PCIe 我们可以计算它。一条链路有至多 16 条*通道*（lane），一条通道是每个方向一对差分线。在 PCIe 第四代，一条通道承载每秒 16 吉比特，线上每 130 比特里 128 比特是数据。因此 16 条通道的链路每个方向搬

$$
16 \times 16\ \textrm{Gb/s} \times \frac{128}{130} \times \frac{1}{8}
= 31.5\ \textrm{GB/s}
$$

每一代把一条通道的速率加倍。对 NVLink 和它的亲属没有什么可算的，因此我们转录厂商的页面，带着 :numref:`subsec_lm_hw_ratios` 所要求的小心：厂商把两个方向加在一起。A100 的 NVLink 的 600 GB/s 是每个方向 300 GB/s，跨十二条链路。同一份规格表为 PCIe 印出的 “64 GB/s” 是两个方向、线的原始速率，$2 \times 16 \times 16 / 8$，在 130 里取 128 的编码之前。一次传输朝一个方向走，看见标题数字的一半。`links_table` 加载有来源的行并计算 PCIe 的行。

```{.python .input #server-paths-links-table}
%%tab pytorch
links = d2l.links_table()
```

要用的是第一列。在单张卡之内，两种链路相差一个数量级：A100 以 31.5 GB/s 到达它的主机，以 300 到达它的 NVLink 伙伴。Gen 6 那一行是线的原始速率，在编码开销之前。NVLink-C2C 是另一种链路。它把一颗 CPU 接到它的 GPU，取代 PCIe，速率是第五代 PCIe 链路的七倍。

最后一行显示为什么连第一列也需要再看一眼。按 AMD 的规格表，MI300X 有七条 Infinity Fabric 链路，每个方向 64 GB/s，一条到它板上另外七块芯片各自。表里的 448 GB/s 是它们的和。一块芯片只有在同时与全部七个伙伴交谈时才达到它，任何一对有 64。在 NVSwitch 后面相反：一张 GPU 可以把它十二条链路全部花在一个伙伴上，与若干个交谈时必须把它们划分。一块芯片各条链路的和是这块芯片的一项性质。一对芯片看见其中多少，是这张图的一项性质。

现在矩阵可以变成一张图。由 `PIX` 或 `PXB` 相关的设备挂在一座共同的 PCIe 交换机下面，由 `PHB` 相关的设备挂在一座共同的主机桥下面，由 `NODE` 相关的设备在一个共同的 NUMA 节点上，而 `SYS` 连接两个 NUMA 节点，它们可以是两个插槽或一个插槽的两部分。标了 `NV12` 的一对由十二条 NVLink 连接。当八张 GPU 的每一对都这样标时，这十二条链路不能属于一对，因为一张 GPU 一共有十二条和七个伙伴：GPU 挂在一座交换机上。`topo_graph` 应用这些规则，并用表里的速率给每一条边加标签，`show_edges` 列出这些边。

```{.python .input #server-paths-graph}
%%tab pytorch
g = d2l.topo_graph(topo, links)
d2l.show_edges(g)
```

四张 GPU、两座主机桥和一颗 CPU：这台机器是一棵小树，:numref:`fig_pcie_topology` 所画的那一棵。它六条边里有两条没有速率。它们落在处理器内部，没有规格表说出一颗 CPU 在它自己的两座主机桥之间搬字节有多快。我们将不得不测量它们。

两台样本机器给出别的图。在八 GPU 服务器里，每一张 GPU 有一条每个方向 300 GB/s 的边到交换机，它的 GPU 的图是一颗星。中心的交换机被建成一对之间的流量不拖慢另一对，这使它成为最容易推理的机器，不是最便宜去建的。工作站有两条那种速率的边，每一对桥接的卡内部一条。它的 GPU 的其余每一对经 PCIe 交换机通信，它的第五张 GPU 坐在远处的 NUMA 节点上，离另外四张 `SYS` 那么远。以四对桥接的八张 PCIe 卡出售的服务器，把同样的想法贯彻到底；工作站是它更小、更不规则的一个实例。

<!-- Figure slot: fig_lm_hw_server_graph: an eight-GPU A100 server drawn
both ways, side by side: SXM modules as a star around NVSwitch, and PCIe
cards in four NVLink-bridged pairs below PCIe switches and two sockets;
edges labeled with the per-direction rates of the links table (drawn from
the datasheets, not from the five-GPU workstation sample). -->

### 对等、复制引擎与 NUMA（Peer-to-Peer, Copy Engines and NUMA）
:label:`subsec_lm_hw_p2p`

图里的一条边是一种可能。字节是否走它，由软件决定，有三个决定要紧。

第一个是*对等访问*（peer-to-peer access）：一张 GPU 直接读或写另一张的内存，跨 PCIe 或 NVLink，字节从不碰主机内存。NVIDIA 给它的名字是 GPUDirect 对等。驱动程序一对一对地授予它，我们开篇单元格的第二张矩阵是它的回答。在这台机器上，每一对的回答都是否。驱动程序于是把从一张卡到另一张的复制*中转*（stage）：源卡经它自己的 PCIe 链路把字节写进主机内存里的一块缓冲区，目标卡经它的链路从那里读它们。这是 :numref:`fig_pcie_topology` 高亮的路径，沿一条链路上行，穿过主机内存，再沿另一条下去。记住这个词。我们在这台机器上测量的每一次传输都是中转的。

同样的许可对网卡也存在。有了 GPUDirect RDMA，即远程直接内存访问，网卡直接读 GPU 内存并把它送到另一台服务器，同样不在主机内存停留。只有当网卡坐在与它的 GPU 同一座 PCIe 交换机下面时，路径才短，矩阵里是 `PIX` 或 `PXB`。八 GPU 样本显示否则会发生什么：它的两张网卡对其中两张 GPU 是 `PXB`，对其余六张是 `SYS`。

第二个决定是进程跑在哪里。在带若干 NUMA 节点的服务器上，一个节点上的进程喂接到另一个节点的 GPU 时，把它的数据中转在错误一侧的内存里，每一个字节越过它们之间的互连。把进程绑到它的 GPU 旁边的核上避开这一点，拓扑矩阵为每一张 GPU 列出那些核。在这台机器上，每一张 GPU 列出那一个节点的全部 64 个核，没有什么可以弄错。

第三个决定是谁搬字节。一张 GPU 有*复制引擎*（copy engine），不占用任何一个流式多处理器（streaming multiprocessor, SM）就跨 PCIe 或 NVLink 传输内存块的小单元，设备之间的一次朴素复制是它们的工作。库也可以用一个计算核搬数据，它在 SM 上的线程在链路一侧加载字节、在另一侧存储它们。NCCL，:numref:`sec_multi_gpu_concise` 每一次全归约（all-reduce）背后的库，就是这样做的，正如我们在那里看见的 :cite:`Hu.Shen.Bonato.ea.2025`：计算核可以在搬动到达的数时把它们加到自己的数上，这正是一次归约所需要的。没有什么保证两种方式一样快。在这台机器上，它们之间的差别将原来是我们测量的最大效应。

无论谁搬字节，一次传输都有一个不依赖于它尺寸的固定代价：一次进入驱动程序的调用、一个要启动的计算核、两台要同步的设备。对一条小消息，固定代价就是全部。因此每条边一个数字不够，我们需要两个。

## 链路测量（Link Measurements）
:label:`subsec_lm_hw_measure_links`

带两个数字的最简单模型是一条直线，我们已经用过它一次。$n$ 字节的传输要

$$
t(n) = \alpha + \frac{n}{\beta},
$$
:eqlabel:`eq_lm_hw_alpha_beta`

一个以秒计的延迟 $\alpha$，加上字节除以以字节每秒计的带宽 $\beta$。:numref:`subsec_lm_hw_host_link` 把这条线拟合到主机链路、一块驱动器和一个对象存储。它是延迟–带宽模型 :cite:`Hockney.1994`，:numref:`subsec_mg-accounting` 把它用到一次全归约。那一节把每字节的时间写成 $\beta_\textrm{link}$，我们的 $\beta$ 是它的倒数。两个参数的乘积是一个尺寸。$n_{1/2} = \alpha\beta$ 字节的消息把一半时间花在固定代价上，并以 $\beta$ 的一半旅行。远小于 $n_{1/2}$ 的消息无论尺寸如何都花费 $\alpha$，只有远更大的消息看见带宽。

线两端的两次测量不用任何拟合就给出它的参数，我们从那些开始，在边本身上，在任何集合通信（collective）运算之前。每一对有序的卡用 `copy_` 从一台设备到另一台复制一块 256 MiB 的缓冲区，那远在任何说得通的 $n_{1/2}$ 之上，给出带宽。对延迟，这一对连续复制 4 字节一百次，我们把时间除以一百。:citet:`Li.Song.Chen.ea.2020` 以这种方式测量了六台服务器上每一类链路，并发现一项作业被给予一台服务器的哪些 GPU 是要紧的。

正如本章各处，单元格展示这台机器上的一次记录运行，并在你的机器上重复几个点作为现场核对（:numref:`subsec_lm_hw_measure`）。热图每一对有序的卡有一格，标着它的速率和它的关系代码。印出的行里有三行属于两次复制同时进行的运行，我们稍后讲到它们。经一条 PCIe 链路的复制不能超过表里的 31.5 GB/s，单元格断言没有一次超过。

```{.python .input #server-paths-gpu-matrix}
%%tab pytorch
mat = d2l.hw_gpu_matrix(nbytes=2**28)
d2l.plot_gpu_matrix(mat)  # GB/s per ordered pair, labelled by relation
host = links.loc['PCIe Gen 4 x16', 'gbs_per_dir']  # one host link, GB/s
assert not mat['peer'].any()  # S1: the driver refuses peer access
assert np.nanmax(mat['gbs']) < host  # every copy crosses two host links
```

对等访问被拒绝，因此这些复制每一次都是中转的。跨两座桥的一对以 22 GB/s 复制，一座桥后面的一对以 19.5。把两者与主机内存和单张卡之间一次锁页复制的 25 GB/s 相比较（:numref:`subsec_lm_hw_host_link`）：两张卡之间的复制以到一张卡的复制速率的 0.8 到 0.9 运行。那比人们可能担心的更好。字节越过两条链路，若一次复制先一路上行再开始下行，只能做到一半速率。因此两段必须在时间上重叠，驱动程序把缓冲区一块一块地传下去。NVIDIA 自己的测试程序，在对等访问关闭时跑，报告同样的 19 到 22 GB/s。

四字节在每一对上要 18 到 19 µs，作为一串没有停顿、前后相接的复制的平均。无论字节去哪里都相同的延迟，是软件的代价，不是距离的代价。$\alpha$ 接近 19 µs、$\beta$ 接近 22 GB/s 时，半带宽尺寸 $\alpha\beta$ 大约是 400 kB：在这条路径上，400 kB 的消息花费 4 字节消息的两倍，不再更多。

现在看哪些对是慢的。矩阵称 GPU 0 和 1 彼此比 GPU 0 和 2 更近，前者之间一座主机桥，后者之间两座。有对等访问时，更近的一对会有更短的路径。有中转时，它有更拥挤的那条。它的复制的两段都经过同一座主机桥，一段上行、一段下行，而跨桥的复制每座桥只用于一段。一座桥后面的一对慢十分之一。在中转的机器上，矩阵里的近并不意味着快。

两次复制同时跑时，它们共享什么？三次运行问这个，每次同时两次 256 MiB 的复制。各自留在自己桥后面的两次复制，合计搬 35 GB/s，19.5 两倍的九成，因此它们几乎不互相打扰。都从第一座桥到第二座的两次复制，合计搬 28 GB/s，不到 22 两倍的三分之二。一张卡送到两个伙伴，一共交出 25 GB/s，几乎不多于它送到一个的 22：两次复制都经这张卡自己的链路离开。

这些数字里的第二个，给规格表留空的那条路径放上一个速率。从一座桥到另一座的中转流量，一个方向大约 28 GB/s。路径的哪一部分设定这个速率，实验没有说：字节经一座桥爬上去，穿过 CPU，再经另一座桥下去，两次复制同样加载全部三个。我们暂时在两条空边上写 28 GB/s，这等于假定一座桥每个方向通过这么多，无论另一个方向在做什么。这个假定会在本节结束之前被检验，它活不下来。

### 这台机器上的集合通信（Collectives on the Box）
:label:`subsec_lm_hw_box_collectives`

对就这些。训练跑*集合通信*，一组里每一张 GPU 同时发送和接收的运算。:numref:`tab_collectives` 列出了要紧的四个：全归约，之后每一张 GPU 持有它们全部所拥有的和；归约散射（reduce-scatter）和全收集（all-gather），它们是它的两半；以及全到全（all-to-all），每一张 GPU 把它数据的不同一片送到每一张其他 GPU。NCCL 实现它们，它的同伴基准 nccl-tests 给它们计时。

基准报告两个速率，我们两个都需要。对每张 GPU $S$ 字节、花费时间 $t$ 的消息，*算法带宽*（algorithm bandwidth）是 $S / t$。即使没有链路变慢，它也随 GPU 增加而下降，因为那时每张 GPU 与其他的交换它消息的更大一部分。*总线带宽*（bus bandwidth）为此做修正。我们在 :numref:`subsec_mg-accounting` 对两张卡用过它，这里是它的因子从哪里来。它把算法带宽乘以每张 GPU 的链路对消息每一字节所承载的字节数。对 $k$ 张 GPU，

$$
\textrm{bus bandwidth} \;=\; \phi\, \frac{S}{t},
\qquad
\phi =
\begin{cases}
2(k-1)/k & \textrm{for an all-reduce,} \\
(k-1)/k & \textrm{for the other three.}
\end{cases}
$$
:eqlabel:`eq_lm_hw_busbw`

第一个因子是 :numref:`subsec_mg-ring` 环形全归约的流量，其中每张 GPU 发送 $2(k-1)S/k$ 字节。在另外三个集合通信里，一张 GPU 发送或接收 $(k-1)S/k$ 字节。这个定义被选成：时间由 GPU 自己的链路设定的集合通信，读起来就是一条链路的速率，对每一种运算和每一个 $k$。记住这个条件。只有当每一条链路承载同样的负载时，总线带宽才是关于链路的一句话。

同样的计数给出集合通信的时间，形式是 :eqref:`eq_lm_hw_alpha_beta`。一次环形全归约要 $2(k-1)$ 步，每一步每张 GPU 把 $S/k$ 字节传给它的邻居。每步延迟 $\alpha$ 时，它要 $2(k-1)\bigl(\alpha + S/(k\beta)\bigr)$：固定代价随步数增长，斜率是 $\phi / \beta$。全收集、归约散射以及经交换机的全到全，要 $k - 1$ 这样的步。二叉树在 $\lceil \log_2 k \rceil$ 层里到达全部 GPU，上行和下行，并在每一跳上发送整条消息：更少的步和更多的字节，适合代价主要是 $\alpha$ 的那么小的消息。在下一个单元格里 `nccl_busbw_factor` 是 $\phi$，`coll_time` 持有三个公式。库对给定消息应当挑其中哪一个，是 :numref:`sec_lm_collectives` 的主题。

```{.python .input #server-paths-busbw-def}
%%tab pytorch
def nccl_busbw_factor(op, k):  #@save
    """Bus bandwidth over algorithm bandwidth (nccl-tests' convention): the
    bytes each GPU's link carries per byte of the message."""
    op = op.replace('_', '')
    if op == 'allreduce':
        return 2 * (k - 1) / k  # reduce-scatter, then all-gather
    if op in ('allgather', 'reducescatter', 'alltoall'):
        return (k - 1) / k
    if op in ('broadcast', 'reduce'):
        return 1.0
    raise ValueError(f'unknown collective {op!r}')

def coll_time(op, S, k, alpha, beta, algo='ring'):  #@save
    """Seconds for a collective of S bytes per GPU on k GPUs, alpha (s)
    per step, beta (bytes/s) per link and direction: a ring (direct for
    all-to-all on a crossbar), or algo='tree' for the binary-tree
    all-reduce (reduce up, broadcast down, the whole message per hop)."""
    op = op.replace('_', '')
    if op not in ('allreduce', 'allgather', 'reducescatter', 'alltoall'):
        raise ValueError(f'coll_time does not model {op!r}')
    if algo == 'tree' and op == 'allreduce':
        return 2 * math.ceil(math.log2(k)) * (alpha + S / beta)
    if algo != 'ring':
        raise ValueError(f'no {algo} {op} in this model')
    steps = 2 * (k - 1) if op == 'allreduce' else k - 1
    return steps * (alpha + S / (k * beta))  # S / k bytes per step
```

我们把消息从 8 字节扫到 256 MiB，三种放置：一座主机桥后面的那一对卡、跨两座桥的一对，以及全部四张卡。每一种放置跑全归约和全到全，四张卡还跑全收集和归约散射。一次运行的最初几次调用包括 NCCL 连接的建立，因此每一个尺寸在被丢掉的预热调用之后计时。NCCL 在被要求记日志时也报告它如何连接这些卡，输出的第一行引述它的回答。图显示 NCCL 默认算法的总线带宽对照消息尺寸，在一次锁页主机复制的速率上有一条虚线。

```{.python .input #server-paths-nccl-sweeps}
%%tab pytorch
nccl = d2l.nccl_sweeps('box')
d2l.plot_nccl(nccl, host_link=d2l.hw_box_log('box-storage'))
```

卡之间的传输是 `SHM`，共享内存：因为对等访问被拒绝，NCCL 让卡在主机内存里的一块缓冲区相遇。图的左边，每一条曲线与消息尺寸成正比地上升，这是每条消息固定时间看起来的样子。右边每一条曲线是平的，在 2 到 4 GB/s。虚线标出主机内存与一张卡之间的一次锁页复制，:numref:`subsec_lm_hw_host_link` 的 25 GB/s，热图的中转复制跑在它之下。在同样的线上、同样的卡之间，一次集合通信搬字节比一次朴素复制慢六到十倍。这又是 :numref:`sec_multi_gpu_concise` 的 2.4 GB/s，现在对每一种放置和运算，图加上了一个数字说不出的：在这台机器上限制 NCCL 的不是线。

在我们问什么在限制之前，让我们给曲线放上数字，每一种集合通信和放置一个 $\alpha$ 和一个 $\beta$。这一次我们对它们每一个有一整次尺寸扫描，我们拟合。工具是 :numref:`subsec_lm_hw_host_link` 的 `fit_alpha_beta`，对 :eqref:`eq_lm_hw_alpha_beta` 的加权最小二乘拟合，时间 $t$ 的点有权重 $1 / t^2$。权重要紧。我们的消息从 8 字节到 256 MiB，它们的时间从微秒到十分之一秒，因此不加权的拟合会照顾少数最大的消息，并对 $\alpha$ 返回噪声。有这些权重时，每一个点的相对误差同等计入（练习 :exref:`ex_lm_hw_paths-fit`）。

两个参数是对一条装着驱动程序、页表、中转缓冲区和缓存的路径的大胆概括。我们应当预期这条线在某处失败，它在这里失败。曲线不是 :eqref:`eq_lm_hw_alpha_beta` 的直线。总线带宽在大约一兆字节的消息处升到峰值，然后落在更低的平台上，因此穿过所有尺寸的一条线会报告大消息达不到的速率。:numref:`subsec_lm_hw_host_link` 的大复制也不落在一条线上，我们在这里做那里做过的：我们分两段拟合。延迟 $\alpha$ 来自对至多 64 KiB 消息的 `fit_alpha_beta`，$\beta$ 是 4 MiB 及以上消息的中位速率，按总线带宽的约定说出，好让它读起来像一条链路的速率。表里的区间是三次独立进程上的 95% 区间。它们说出一次运行重复得有多好，对一条线拟合得有多好什么也不说。

```{.python .input #server-paths-fits}
%%tab pytorch
ab = d2l.fit_collectives(nccl, alpha_below=2**16, plateau_from=2**22)
d2l.show_fits(ab)
pairs = ab.loc[('all_reduce', 2)].beta / 1e9  # GB/s: PHB and NODE pairs
assert ((pairs > 1) & (pairs < 5)).all()  # S2: a few GB/s on either pair
assert ((ab.alpha > 1e-6) & (ab.alpha < 1e-3)).all()  # S5: microseconds
```

依次读各列。延迟是几十微秒，在 13 到 37 µs 之间，与 4 字节复制的 19 µs 同一数量级。每一个都是一整次集合通信的固定代价。上面的公式要每步的延迟，即这个 $\alpha$ 除以环的步数，对全归约是 $2(k-1)$；拟合把它作为 `alpha_step` 带着。半带宽尺寸数消息的字节，因此它们是 $\alpha$ 乘以算法带宽 $\beta / \phi$。它们落在 30 到 110 KiB 之间。几 KB 的消息在这台机器上花费一次集合通信它的延迟，几乎没有别的，在 30 到 110 KiB 时延迟和字节花费同样多。

平台分成两组。跑在四张卡上的一切，以及一座桥后面那一对上的一切，落在 2.2 到 2.4 GB/s 之间。跨桥的一对对全归约达到 3.5 GB/s，对全到全 3.1。矩阵称为更近的那一对又是更慢的那个，现在对全归约差 1.5 倍，两对的区间离得很远。三次实验在次序上相符：上面的中转复制、这些集合通信，以及下一个单元格的运行。一对的流量两个方向都必须共享的一座主机桥，与全部三个相符。

什么把平台压住？在 :numref:`sec_multi_gpu_concise` 我们遇见一个嫌疑和一种盘问它的办法。嫌疑是 NCCL 搬字节的方式：它的计算核用 SM 上的线程经共享缓冲区加载和存储，而朴素复制是复制引擎做的。盘问它的办法是一个没有文档的设定 `NCCL_SHM_USE_CUDA_MEMCPY=1`，它让共享内存传输也使用复制引擎，并且在那里让一次裸全归约快四到五倍。我们在每一种的一对上重复那个实验，消息 256 MiB，因为两对可以告诉我们一对说不出的：它们之间的差距属于 NCCL 还是属于路径。

```{.python .input #server-paths-copy-engine}
%%tab pytorch
ce = d2l.copy_engine_effect(nbytes=2**28)  # one pair per relation class
assert (ce.knob / ce.default > 2).all()  # S3: copy engines, not the link
```

这个设定在两对上都把总线带宽乘以大约五：一座桥后面从 2.4 到 11.5 GB/s，跨桥从 3.7 到 19.8。（表里的 3.5 GB/s 是从 4 MiB 起各尺寸的中位数，平台并不完全平：单在 256 MiB 时这一对读到 3.7。）复制引擎工作时，跨桥的全归约到达朴素复制 22 GB/s 的十分之一以内。这是本节改变一个原因并观察效应的那一次实验，它的结果清楚。默认路径的平台由经共享内存的、SM 驱动的复制设定，PCIe 链路有大部分容量多余。

第二对是本节给这个实验加上的。当 NCCL 的计算核被拿开时，两对之间的差距并不闭合。它加宽到 1.7 倍。因此一座桥后面那一对的慢属于路径，不属于 NCCL。

以推荐这个设定来结束会令人愉快。我们不能。用本书所用的 PyTorch 版本，当一次全归约与反向传播重叠时，它让分布式训练死锁（:numref:`sec_multi_gpu_concise`）。把它当作显示时间去了哪里的仪器，永远不要当作训练作业的设定。表的拟合随记录运行存储，本章后面各节在公式需要这台机器的链路时，用 `d2l.box_alpha_beta` 读它们。

## 对分与全到全（Bisection and the All-to-All）
:label:`subsec_lm_hw_bisection`

到目前为止我们一次加载一对，或让 NCCL 加载全部卡而不问哪条边受苦。一次集合通信同时加载许多边，它的时间由其中最忙的那条设定。那是哪条边，取决于集合通信和图，对一种集合通信——全到全——它非常取决于图。一般的图不好研究。因此让我们从最简单的那张开始，然后用最简单的方式把它弄坏。

最简单的图是一个*交叉开关*（crossbar）：$k$ 张 GPU，各自有一条每个方向速率 $\beta$ 的链路进入一座理想交换机，交换机把任何发送者连到任何接收者，不受其他的干扰。带 NVSwitch 的服务器被建成这样。在每张 GPU $S$ 字节的全到全里，每张 GPU 向 $k-1$ 张其他各自发送 $S/k$ 字节。它的链路向外承载 $(k-1)S/k$ 字节，向内同样多，运算要 $(k-1)S/(k\beta)$。环形全归约在每条链路上搬两倍的字节，要两倍长。两者都有总线带宽 $\beta$，正如定义所打算的。

现在把 GPU 分成两组，各 $k/2$。每一组挂在自己的交换机下面，每一座交换机有一条每个方向速率 $\beta_u$ 的*上行链路*（uplink），到另一组和从另一组来的全部流量都必须经过它。这棵两级树就是这台机器，若我们把它的主机桥读成交换机。它也是 GPU 坐在两座 PCIe 交换机下面的服务器，再上一层，是由网络连接的一对服务器。

每一种集合通信经上行链路送什么？先取环，并让一组的 GPU 在环里是邻居。于是它的 $k$ 条边里只有两条连接两组，每个方向一条，上行链路承载环的一条边所承载的：$2(k-1)S/k$ 字节每个方向，每张 GPU 自己的链路本来就有的负载。只要 $\beta_u \geq \beta$，环就察觉不到树在那里。

全到全是另一回事。一组的 $k/2$ 张 GPU 各自对另一组的 $k/2$ 张 GPU 各自有 $S/k$ 字节，它们全部经一条上行链路离开：

$$
\frac{k}{2} \cdot \frac{k}{2} \cdot \frac{S}{k} \;=\; \frac{kS}{4}
\quad \textrm{bytes per direction.}
$$

上行链路对这些字节至少需要 $kS/(4\beta_u)$。除以交叉开关上的时间得到

$$
\frac{t_\textrm{tree}}{t_\textrm{crossbar}} \;\geq\;
\frac{k^2}{4(k-1)} \cdot \frac{\beta}{\beta_u}.
$$
:eqlabel:`eq_lm_hw_bisection`

对八张 GPU 和与一张 GPU 的链路一样快的上行链路，因子是 $64/28$，大约 2.3。对大的 $k$ 它接近 $k/4$。环下上行链路的负载无论加入多少张 GPU 都低于 $2S$，全到全下它的负载与它们的数目成正比地增长。

这个结果背后的量有一个名字。把网络切成各有同样多 GPU 的两半，用切断最少容量的那种切法。被切断的链路的总速率是*对分带宽*（bisection bandwidth）。交叉开关有 $(k/2)\beta$，因为一半里的每一张 GPU 都可以以它的满速率跨过去发送。我们的树有 $\beta_u$。全到全把每一条消息的一半送过这样的切口，因此对分约束它的时间，而排得好的环无论两半多大，都在两条边上越过切口。在全部集合通信里，环向拓扑要得最少，全到全要得最多。

`tree_link_loads` 把任一种模式经这样一棵树路由，一条流一条流地，并返回每一条链路上它更忙方向的字节。`pattern_time` 把每一条链路的字节除以它的速率并取最大的商，`a2a_busbw_ratio` 把两个这样的时间变成 nccl-tests 会报告的总线带宽之比。选项 `staged` 描述像我们这样的机器，其中即使一组里的两张 GPU 也经主机内存交换字节，在上行链路之上。

```{.python .input #server-paths-tree-loads-def}
%%tab pytorch
def tree_link_loads(k, groups, pattern, S=1.0, staged=False):  #@save
    """Bytes on each link of a two-level tree, its busier direction, when
    k GPUs (groups: the GPUs below each uplink) run pattern on S bytes per
    GPU: 'alltoall' (S / k to every other GPU) or 'allreduce' (a ring in
    the groups' order, 2 (k - 1) / k S over each ring edge). Keys 'GPU i'
    and 'uplink g'. staged: every byte passes through host memory above
    the uplinks, even between two GPUs of one group."""
    group = {i: gi for gi, grp in enumerate(groups) for i in grp}
    assert len(group) == k, 'groups must hold the k GPUs once each'
    if pattern == 'alltoall':
        flows = [(i, j, S / k) for i in group for j in group if i != j]
    elif pattern == 'allreduce':
        ring = [i for grp in groups for i in grp]
        flows = [(i, j, 2 * (k - 1) / k * S)
                 for i, j in zip(ring, ring[1:] + ring[:1])]
    else:
        raise ValueError(f'unknown pattern {pattern!r}')
    load = {}  # (link, direction): bytes
    for i, j, b in flows:
        hops = [(f'GPU {i}', 'up'), (f'GPU {j}', 'down')]
        if staged or group[i] != group[j]:
            hops += [(f'uplink {group[i]}', 'up'),
                     (f'uplink {group[j]}', 'down')]
        for hop in hops:
            load[hop] = load.get(hop, 0) + b
    out = {}
    for (link, _), b in load.items():
        out[link] = max(out.get(link, 0), b)
    return out

def pattern_time(k, groups, p, beta, beta_u, S=1.0, staged=False):  #@save
    """Seconds of pattern p on the two-level tree: the busiest link's
    bytes over that link's rate (bytes/s: beta for a GPU's link, beta_u
    for an uplink)."""
    loads = tree_link_loads(k, groups, p, S, staged)
    return max(b / (beta_u if link.startswith('uplink') else beta)
               for link, b in loads.items())

def a2a_busbw_ratio(k, groups, beta, beta_u, staged=False):  #@save
    """Predicted bus bandwidth of the all-to-all over the ring
    all-reduce's on a two-level tree (busbw = factor x S / time)."""
    busbw = {p: nccl_busbw_factor(p, k)
             / pattern_time(k, groups, p, beta, beta_u, staged=staged)
             for p in ('alltoall', 'allreduce')}
    return busbw['alltoall'] / busbw['allreduce']
```

我们对四张和八张 GPU 核对这个推导，上行链路与一张 GPU 的链路一样快。预期全到全的上行链路负载是 $kS/4$，环的是 $2(k-1)S/k$。

```{.python .input #server-paths-d2}
%%tab pytorch
for k in (4, 8):  # two groups of k / 2, one uplink each
    halves = [tuple(range(k // 2)), tuple(range(k // 2, k))]
    a2a = tree_link_loads(k, halves, 'alltoall')['uplink 0']
    ring = tree_link_loads(k, halves, 'allreduce')['uplink 0']
    print(f'k = {k}: uplink load {a2a:.2f} S (all-to-all), {ring:.2f} S '
          f'(ring); busbw ratio {a2a_busbw_ratio(k, halves, 1, 1):.3f}')
```

在八张 GPU 时，全到全把 $2S$ 放到上行链路上，环 $1.75S$，正如所推。每一行的最后一个数字需要片刻思考。在 $k = 4$ 时，环比全到全更多地加载上行链路，$1.5S$ 对照 $S$，然而总线带宽下降的是全到全，降到环的 0.75。原因是总线带宽把一次集合通信与它自己在一张 GPU 链路上的负载相比较。环把 $1.5S$ 放到那条链路上、$1.5S$ 放到上行链路上，因此上行链路并不比任何其他链路更糟。全到全把 $0.75S$ 放到一张 GPU 的链路上、$S$ 放到上行链路上，后者现在是最忙的链路，多三分之一。在 $k = 8$ 时，上行链路承载一张 GPU 链路负载的 2.3 倍，全到全报告环的总线带宽的 0.44，尽管没有一条链路比交叉开关上更慢。这就是归一化所藏住的。低于链路速率的总线带宽可以意味着一条慢链路，或一条承载多于它那一份的快链路。

这台机器表现得像这棵树吗？它的上行链路是主机桥，我们在上面每个方向写了 28 GB/s，一张 GPU 的链路以 22 GB/s 搬一次中转复制。然而还有第二个候选。每一个字节都经主机内存中转，因此即使一座桥后面的两张 GPU 也经它们上面的桥交谈。于是主机内存是一颗星的枢纽，每一条流经一座桥爬上去、经一座下去。还有第三个。若桥和枢纽都不拖住任何东西，这台机器就是一个交叉开关。那是三张图，我们希望一次测量在它们之间挑选。

NCCL 不能挑选。在 256 MiB 时，它的全到全达到它的全归约总线带宽的 0.94。树预言 0.96，如下一个单元格所印。交叉开关按构造预言 1.00，星也一样，其中环在每一条链路上放全到全两倍的字节，即 $\phi$ 所假定的两倍因子。三者都与测量相符，也就是说测量一个也不检验。NCCL 以这些链路速率的十分之一运行，并在两种模式下同样加载它们。

中转复制确实以链路的速率跑，因此我们让它们代表集合通信。`hw_staged_patterns` 把每一种模式作为正确尺寸的同时复制发出：全到全作为十二条 $S/4$ 字节的流，环作为四条 $1.5S$ 的流。下一个单元格对 $S$ 为 256 MiB，印出树和星所预言的时间旁边测得的时间，然后是 NCCL 的比。

```{.python .input #server-paths-bisection}
%%tab pytorch
groups = mat['groups']  # the GPUs behind each host bridge
k = sum(len(grp) for grp in groups)
beta = np.nanmedian(mat['gbs']) * 1e9  # one staged copy, bytes/s
conc = mat['concurrent'].set_index('pattern').gbs
beta_u = conc['two pairs across the bridges'] * 1e9  # a bridge, one way
S = 2**28  # bytes per GPU
flows = d2l.hw_staged_patterns(S=S)  # each pattern as concurrent copies
for p, name in (('alltoall', 'all-to-all'), ('allreduce', 'ring')):
    tree = pattern_time(k, groups, p, beta, beta_u, S)
    star = pattern_time(k, groups, p, beta, beta_u, S, staged=True)
    print(f'{name:>10}: tree {tree * 1e3:.0f} ms, star {star * 1e3:.0f} '
          f'ms, measured {flows.seconds[p] * 1e3:.0f} ms '
          f'({flows.gbs[p]:.0f} GB/s in all)')
    assert flows.seconds[p] > star  # S4: a shared resource, not a bridge
ratio = (d2l.busbw_at(nccl, 'alltoall', 'all', S)
         / d2l.busbw_at(nccl, 'all_reduce', 'all', S))
print(f'NCCL all-to-all / all-reduce busbw at {S / 2**20:.0f} MiB: '
      f'{ratio:.2f} (tree {a2a_busbw_ratio(k, groups, beta, beta_u):.2f})')
```

两种模式都比任何一张图所允许的更久：全到全 24 ms，树预言 10、星 14；环 39 ms，对照 18 和 29。星是悲观的那张图，这台机器还要更慢。这就是边列表的假定失败的地方。每个方向通过 28 GB/s、无论另一个方向在做什么的桥，解释不了这些时间。

改看最后一列的合计。全到全的十二条流一共搬 33 GB/s，环的四条流 42，更早的同时对各搬 25、28 和 35。无论模式如何，这台机器合计搬每秒几十 GB 的中转复制，这就是全部它们共享的一份预算看起来的样子。

一个观察缩小对那份预算的搜索。每一个中转字节经一座桥爬上去、经一座下去。因此让我们对每一座桥，把两个方向的字节合在一起数。在对称模式里，每一座桥于是通过合计速率：全到全下 33 GB/s，环下 42，各自留在自己桥后面的两对 35。一座桥后面的单次复制以 19.5 GB/s 用它的桥两次，那是 39。送到两个伙伴的那张卡，若它的两次复制均匀共享 25 GB/s，大约以 37 加载它的桥。那是 33 到 42 之间的五种模式。一座对它两个方向合计有 35 到 40 GB/s 一份容量的主机桥，会把全部五个产生到十分之一以内，连同一座桥后面那一对的慢。我们以前见过这份容量。在 :numref:`subsec_lm_hw_host_link` 里，一座桥后面的两张卡从主机内存合计收到 36 GB/s，在 :numref:`subsec_lm_hw_offload_run` 里，一张卡的梯度和权重——朝相反方向走——共享大约同样多。

它产生不了第六个。跨桥的两次复制每座桥只朝一个方向通过，按这个说法它们应当合计达到 35 到 40 GB/s。它们达到 28。因此必须有第二个极限作用在它们上，大约 28 GB/s。它坐在哪里？:numref:`subsec_lm_hw_host_link` 的复制给出一个暗示。一座桥后面的两张卡合计向主机内存送 27 GB/s，不同桥后面的两张卡送 45。那些复制结束在主机内存，从不经第二座桥下去，因此这个极限看起来作用在两张卡经它们共享的桥向上送的东西上，而不是从一座桥到另一座的穿越。对六个数字需要两个极限的说法，不是值得骄傲的。它是我们拥有的最简单的，我们没有对照其他候选——主机内存和驱动程序的中转代码——检验它（练习 :exref:`ex_lm_hw_paths-budget`）。

无论预算原来是什么，一种模式的流表现得仿佛它们全部从它抽取，无论它们从哪里开始和结束。于是一种模式大约花费它的总字节除以一个共享速率，环——一共搬 $6S$，而全到全搬 $3S$——是两者里更慢的。在这台机器上，全到全被一切同时限制，因为没有一个切口是有些流越过、另一些避开的。那样的机器没有可谈的对分，它不能检验 :eqref:`eq_lm_hw_bisection`。方程背后的计数是精确的，正如对四张和八张 GPU 的核对所显示。对它的测量需要慢上行链路下面的快链路，我们在本节末尾来到这样一台机器。

推导也说出哪一种训练需要哪一种机器。数据并行每步跑一次梯度的全归约。环可以服务它，环越过任何切口两次，因此数据并行容忍一棵树、一对桥，甚至一张网卡。在*专家并行*（expert parallelism）下，混合专家的专家住在不同的 GPU 上，每一个词元的激活走到持有它的专家的那张 GPU 再回来：每一个这样的层里两次全到全，一次出去、一次回来（:numref:`tab_collectives`）。它们跨机器中部的流量随 GPU 数目增长，只有带满对分带宽的交换机才以链路的速率承载它。

<!-- Figure slot: fig_lm_hw_bisection: a crossbar next to a two-level tree
of two groups, with the load of the uplink under a ring all-reduce and
under an all-to-all written on it (2(k-1)S/k against kS/4, at k = 8). -->

## 放置与更快的服务器（Placement and Faster Servers）
:label:`subsec_lm_hw_paths_placement`

还剩两件事。我们有一张边上带速率的图，还没有把它用于它被画出来的目的，即决定什么跑在哪里。并且我们还没有遇见带快链路的机器。

### 服务器内部的并行轴（Parallel Axes inside a Server）
:label:`subsec_lm_hw_axes_in_node`

把模型分到 GPU 上的方式是它的*并行轴*（parallel axis），:numref:`chap_lm_parallelism` 展开它们，一台服务器的布线决定它能承载其中哪些。先取要求最高的那一条。在张量并行下，每一张 GPU 持有每一个权重矩阵的一片（:numref:`subsec_lm_hw_sweep_floor`），各片的部分结果必须在每一层被加起来，靠激活的一次全归约。对 Qwen3-8B 的 4,096 个词元，它的隐向量在 bf16 下有 4,096 个各两字节的条目，这是每张 GPU 32 MiB 的消息。下一个单元格从这台机器上每一种放置拟合的 $\alpha$ 和 $\beta$，计算一次这样的全归约的时间。旁边站着单是字节在 NVLink 3 每个方向速率上的时间，一个我们引述、没有测量的规格表值，没有加上延迟。

```{.python .input #server-paths-tp-cost}
%%tab pytorch
cfg_8b = d2l.hw_config('Qwen/Qwen3-8B')
S = 4096 * cfg_8b.hidden_size * 2  # 4,096 tokens of activations in bf16
nv = links.loc['NVLink 3 (A100 SXM)', 'gbs_per_dir'] * 1e9
print(f'one all-reduce of {S / 2**20:.0f} MiB per GPU:')
for (op, k, path), fit in ab.loc[['all_reduce']].iterrows():
    box = coll_time(op, S, k, fit.alpha_step, fit.beta)
    print(f'  g = {k}, {path}: {box * 1e3:.1f} ms on the box, '
          f'{coll_time(op, S, k, 0, nv) * 1e3:.2f} ms at NVLink 3 rates')
```

一次全归约在这台机器较好的一对上要 9.6 ms，在另一对上 14 ms，在四张卡上 21 ms。在 NVLink 的速率上它会要 0.11 到 0.17 ms，大约百分之一。一次全归约不是全部代价。Qwen3-8B 有 36 层，在张量并行的通常方案里，每一层在它的前向传播里跑两次这样的全归约，一次在注意力块之后、一次在 MLP 之后 :cite:`Shoeybi.Patwary.Puri.ea.2019`。因此单次前向传播在这台机器最好的放置上为链路等待大约三分之二秒，在 NVLink 的速率上大约 8 ms。

三分之二秒多吗？把它与同一次传播的算术相比较。一次前向传播每个参数、每个词元大约花费两次浮点运算（:numref:`sec_scaling-laws`），对这个模型的 82 亿参数和 4,096 个词元大约是 65 TFLOP。一张卡在 bf16 下以不超过大约 160 TFLOP/s 相乘（:numref:`sec_lm_accelerator_design`），因此共享这项工作的两张卡各自至少需要 0.2 s。这个计数是粗的，也不必细。这台机器上张量并行的两张卡，等待它们的链路至少会与计算一样久，最多三倍那么久。在 NVLink 的速率上，等待会是计算的几个百分点。

随之而来的规则很短。集合通信最频繁、最大的那条轴，放到最快的链路上。张量并行，每一层两次全归约，属于 NVLink 连接的一组 GPU 内部。专家并行需要的多于快链路，即一座交换机的对分。数据并行每步交换一次梯度，交换可以与反向传播重叠，因此它是从一台服务器送到另一台的那条轴。在这台机器上没有一条轴有快链路。即使数据并行，它们里最能容忍的那个，也在 :numref:`sec_multi_gpu_concise` 里把四张卡吞吐量的大约五分之一丢给了通信。

现在我们可以为从未见过的服务器回答开篇的问题。它的哪些 GPU 快速交换数据？`nvidia-smi topo -m` 用 `NV#` 连接的那些，只要 `nvidia-smi topo -p2p r` 授予对等访问，并且 NCCL 日志里的传输以 `P2P` 开头，而我们的以 `SHM` 开头。在任何基准之前读这三项输出，在带若干 NUMA 节点的服务器上，把每个进程绑到矩阵为它的 GPU 列出的核上。快速有多快？按规格表，NVLink 比同一张卡的 PCIe 链路高一个数量级，在这台机器上 NCCL 的中转路径又比 PCIe 低一个数量级。对作业要紧吗？对张量并行和专家并行，它决定这项作业在那台服务器上究竟值不值得跑。对数据并行，它只决定丢掉多少。

### NVLink 服务器上的同样测量（The Same Measurements on an NVLink Server）
:label:`subsec_lm_hw_paths_node`

本节测过的一切，都是在没有快链路的机器上测量的。推导关乎有快链路的机器，计划了两台：一台带八张 A100 GPU 的服务器，以及由 NVLink 桥连接的一对 A100 PCIe 卡。我们还没有跑过其中任何一台。下面的单元格已经准备好它们的日志，今天它为每一台印出一行状态，用计划运行在我们记录里的名字。
<!-- campaign: lm-hw-node-p2p-v1 -->
<!-- campaign: lm-hw-t2pair-p2p-v1 -->

```{.python .input #server-paths-node-twin}
%%tab pytorch
for log in ('node-p2p', 't2pair-p2p'):
    d2l.show_fits(d2l.fit_collectives(d2l.hw_campaign_log(log)))
```

在日志存在之前，我们写下它们应当显示什么，以及哪一个结果会反驳每一项预期。第一，凡是经 NVLink 的对等访问在用的地方，一次大全归约拟合的 $\beta$ 落在 240 到 300 GB/s 之间，也就是 NVLink 3 每个方向 300 GB/s 的 80% 或更多。这个带没有上半。高于 300 的值会指向测量误差，因为链路承载不了它。接近这台机器 2 到 4 GB/s 的值意味着对等访问是关的，能力矩阵和 NCCL 的传输行会在任何线被怀疑之前显示这一点。第二，若八 GPU 服务器的记录拓扑显示一座 NVSwitch，这台服务器是一个交叉开关，它的全到全的总线带宽接近它的全归约：比接近 1。

第三次运行是有意思的那个，因为我们说不出它会朝哪边走。在那台服务器上设定 `NCCL_P2P_DISABLE=1`，让 NCCL 经主机内存中转，正如它在这台机器上所做的，两种结果都可能。若 GPU 各组之间的路径是瓶颈，并且不快于一张 GPU 的链路，本节的计数适用。对两个插槽、各四张 GPU，:eqref:`eq_lm_hw_bisection` 给全到全全归约总线带宽的 0.44。若记录拓扑显示四个 NUMA 节点、各两张 GPU，正如发表的样本，练习 :exref:`ex_lm_hw_paths-uplinks` 的计数给出 0.58。接近 1 的比意味着它在这台机器上所意味的：NCCL 自己的复制，或全部中转复制共享的一份预算，同样限制两种模式。复制引擎设定把最后这两个分开，因为它把 NCCL 的计算核从路径上拿开。

最后，在桥接的一对上，同样的全归约经桥跑一次，对等访问关闭再跑一次。若那台机器的主机路径像我们的，两次运行相差大约两个数量级，正如张量并行那个单元格所算。在这些运行存在之前，这台机器的任何数字都不能代替 A100 服务器的一个。

无论八 GPU 服务器原来有哪张图，图都结束在钣金处。大模型的训练状态装不进八张卡，于是某种集合通信必须经网卡离开服务器，越过远慢于 NVLink 的链路。哪一种集合通信负担得起那个，以及网卡之外的网络如何建成，是 :numref:`sec_lm_networks` 的主题。

## 小结

服务器是 GPU、交换机、主机桥和 CPU 插槽的一张图，三项输出在任何基准跑之前描述它：`nvidia-smi topo -m` 把图印成关系代码的矩阵，`nvidia-smi topo -p2p r` 说出哪些对可以互相寻址，NCCL 的日志给一次集合通信所用的传输起名。每一条边有每个方向的延迟 $\alpha$ 和带宽 $\beta$；PCIe 速率从通道和编码得出（第四代 16 条通道 31.5 GB/s），而厂商把 NVLink 两个方向加在一起引述，比 PCIe 高一个数量级。在这台机器上，它的驱动程序拒绝对等访问，两张卡之间的复制经主机内存中转，19.5 到 22 GB/s，NCCL 的集合通信落在 2 到 4 GB/s。把 NCCL 的复制交给复制引擎的设定，把一次裸全归约乘以大约五，因此默认路径受它的 SM 驱动复制限制，不受链路限制。在两组 GPU 之间，环形全归约把 $2(k-1)S/k$ 字节放到上行链路上，全到全 $kS/4$，这就是为什么专家并行需要带满对分带宽的交换机、张量并行需要最快的链路、数据并行只需要一棵树。这台机器不能检验这个计数，因为它的中转复制表现得仿佛它们无论模式如何都从一份几十 GB/s 的预算抽取；NVLink 服务器将显示什么，被写成两次运行会裁定的预测。

## 练习

1. **加权拟合。** 我们用最小化 $\sum_i w_i (t_i - \alpha - \gamma n_i)^2$，把 $t = \alpha + \gamma n$、$\gamma = 1/\beta$ 拟合到测得点 $(n_i, t_i)$。
    1. 用 $n$、$t$、$n^2$ 和 $nt$ 的加权均值，以闭式推出 $\alpha$ 和 $\gamma$。
    1. 证明权重 $w_i = 1/t_i^2$ 使目标成为平方相对误差之和。若一次计时的噪声与时间本身成正比，为什么这些是正确的权重？
    1. 用几行 NumPy，对 $n_i = 2^i$ 字节、$i = 3, \ldots, 28$，用 $\alpha = 20$ µs 和 $\beta = 2$ GB/s 生成精确时间，把每一个乘以一个在 1 以内 1% 的随机因子，并用单位权重和 $1/t_i^2$ 拟合。比较 $\alpha$ 两个估计的误差，并从闭式解释差别。
   :exlabel:`ex_lm_hw_paths-fit`

1. **次序错误的环。** 四张 GPU 形成两级树的组 $\{0, 1\}$ 和 $\{2, 3\}$，一次环形全归约按次序 0、2、1、3 访问它们。
    1. 环有多少条边连接两组，上行链路每个方向承载多少字节？与按组次序的环的 $1.5S$ 相比较。
    1. 推广到 $k$ 张 GPU 的环，在两组之间交替。上行链路必须以 $\beta$ 的多少单位，这个环才跑得和排得好的那个一样快？
    1. `tree_link_loads` 从 `groups` 取环的次序。改它使它接受自己的次序，并确认两个结果。库必须对一台机器知道什么，才能自己选择次序？
   :exlabel:`ex_lm_hw_paths-ring-order`

1. **全到全的上行链路。** 设 $k$ 张 GPU 被分成 $g$ 个同样大小的组，各自在一条速率 $\beta_u$ 的上行链路下面，全部上行链路在一座理想交换机里相遇。
    1. 证明每张 GPU $S$ 字节的全到全，把 $(k/g)(1 - 1/g)\,S$ 字节每个方向放到一条上行链路上。对照正文检查 $g = 2$ 和 $g = k$ 的情形。
    1. $\beta_u / \beta$ 必须多大，全到全才跑得像在交叉开关上？对 $k = 8$、$g = 2$ 以及对 $k = 64$、$g = 8$ 计算它。
    1. 设 $\beta_u = \beta$。对 $k = 8$ 和 $g = 4$，全到全报告按组次序的环的总线带宽的哪一份？与两组的 0.44 相比较。
    1. 按组次序的环需要哪一个上行链路速率？这个差别对只为数据并行建成的机器可以在哪里省钱说了什么？
   :exlabel:`ex_lm_hw_paths-uplinks`

1. **用网格代替交换机。** 按 AMD 的规格表，板上八块 MI300X 芯片各自有七条每个方向 64 GB/s 的链路，一条到其他芯片各自。
    1. 计算每块芯片 $S$ 字节的全到全经直接链路的时间，并与给每块芯片一条 448 GB/s 链路的交叉开关相比较。
    1. 环形全归约每块芯片用一条出去的链路。计算它的时间，以及基准会为它报告的总线带宽。
    1. 描述一种两步的全归约，同时使用每块芯片全部七条链路，并计算它的时间和它的总线带宽。两种算法里哪一个报告链路表的 448 GB/s？
   :exlabel:`ex_lm_hw_paths-mesh`

1. [code] **绑定。** 写一个函数，给两张 GPU 之间 256 MiB 的 `dst.copy_(src)` 计时，在每次读时钟之前同步两台设备。
    1. 在带若干 NUMA 节点的机器上，当 `numactl --cpunodebind` 和 `--membind` 把进程绑到离它们最远的节点时，你预期哪些对变慢？在测量之前，从 `nvidia-smi topo -m` 的 CPU Affinity 和 NUMA Affinity 列读出答案。
    1. 在带一个 NUMA 节点的机器上，例如这台机器，同样的绑定应当不改变任何速率。说出为什么，并说出若它仍然变了，那会告诉你什么。
   :exlabel:`ex_lm_hw_paths-pinning`

1. [code] **预算坐在哪里。** 正文为中转复制看起来共享的预算提供三个地方：两个方向共享一份容量的主机桥、主机内存，以及驱动程序的中转代码。
    1. 一座主机桥后面的两张 GPU 同时互相复制，0 到 1 和 1 到 0。用本节的数字，若一座桥对两个方向合计有一份容量，预言合计速率。若两个方向独立、各自至少通过我们从一座桥到另一座测到的 28 GB/s，再预言一次。若你有这样一台没有对等访问的机器，测量。
    1. `hw_staged_patterns` 从一个 Python 进程发出一种模式的全部流，每条流一个线程和一条流。以那种方式给全到全模式计时，再用每个源 GPU 一个进程、一起启动再计时。合计速率变了吗？
    1. 两次实验的每一种结果，对三个候选会告诉你什么？
   :exlabel:`ex_lm_hw_paths-budget`

1. **在责怪线之前。** 一位同事报告，由 NVLink 桥连接的两张数据中心 GPU 之间的一次全归约，以 3 GB/s 的总线带宽运行。
    1. 正文在任何基准之前所读的三项输出看起来都对：矩阵对这一对显示 `NV#`，对等访问被授予，NCCL 的传输以 `P2P` 开头。说出基准本身仍会在健康链路上产生 3 GB/s 的两项性质，并说出你会怎样排除各自。（对 20 µs 的延迟和桥的速率计算 $n_{1/2}$。）
    1. 经 PCIe 的对等访问也可以在 GPU 驱动程序之外被阻止，由 IOMMU 或由 PCIe 交换机的访问控制服务（ACS），它们把两台设备之间的流量向上改道，到 PCIe 树的根。找出你的系统如何报告各自，并解释为什么任何一个都让健康的链路看起来像慢的。
    1. 说出共享或租用主机的两项性质，在任何链路都没有问题时改变这样一次测量。
   :exlabel:`ex_lm_hw_paths-check-first`

1. **桥接对的环。** 一台服务器持有四对里的八张 PCIe 卡。NVLink 桥在一对内部给出每个方向 300 GB/s，其余每一条路径以大约 20 GB/s 运行。
    1. 证明穿过全部八张 GPU 的环至少包含四条慢边，并且它们设定它的时间。环从桥得到什么？
    1. 设计一种三阶段的全归约：对内经桥，每一对的一张 GPU 之间经慢路径，再经桥回来。数它的步和慢路径上的字节，并把两者与单环相比较。
    1. 这一部分是开放的，它需要这样一台服务器。把你的设计与 NCCL 在那里所选择的相比较；它的日志印出它的环的次序和它的树的形状。
   :exlabel:`ex_lm_hw_paths-bridged-ring`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §22.5]{.kicker}

服务器内部的数据通路<br>**拓扑矩阵 · 链路与速率 · 对等与中转 · 延迟与带宽 · 总线带宽 · 对分**
:::
:::

::: {.slide title="一套线，三个速率"}
[问题]{.kicker}

一台 PCIe 服务器里的四张 RTX 4090 卡（*这台机器*），正如本书更早所测：

- **链路，按它的规格：** 第四代 PCIe、16 条通道，每个方向 31.5 GB/s。
- **锁页复制**，主机内存与一张卡之间：大约 25 GB/s。
- **NCCL 的全归约**，卡之间的梯度：大约 2.4 GB/s。
- 后两个之间的十倍去了哪里？下一台服务器布线不同：它的哪些 GPU 交谈得快，哪一种集合通信运算在哪一种布线上受苦？

::: {.d2l-note}
想法：服务器是一张图。每一条边有一个延迟和一个带宽，集合通信与它所加载的最忙的边一样慢。
:::
:::

::: {.slide title="机器描述它自己" layout="tall-output"}
[nvidia-smi topo]{.kicker}

`topo -m` 印出每一对设备之间是什么，`topo -p2p r` 印出一张 GPU 是否可以读另一张的内存。

@!server-paths-topology

::: {.d2l-note}
这台机器：两对卡，每一对都是 `CNS`（“chipset not supported”）。两份样本是用户贴出的，这里没有测量。
:::
:::

::: {.slide title="关系代码，从近到远"}
[读矩阵]{.kicker}

| 代码 | 两台设备之间的路径穿过 | 在图里 |
|---|---|---|
| `NV#` | 一组绑定的 # 条 NVLink | 一条直接边，或若每一对都有它则是一座交换机 |
| `PIX` | 至多一座 PCIe 桥 | 一座 PCIe 交换机下面 |
| `PXB` | 若干座 PCIe 桥，没有主机桥 | 一棵 PCIe 交换机树下面 |
| `PHB` | 一座 PCIe 主机桥 | CPU 的一座主机桥下面 |
| `NODE` | 一个 NUMA 节点的两座主机桥 | 一个 NUMA 节点上 |
| `SYS` | NUMA 节点之间的互连 | 两个 NUMA 节点上：两个插槽，或一个的两部分 |
:::

::: {.slide title="PCIe 速率被算出，NVLink 速率被转录" layout="tall-output"}
[每一条边一个速率]{.kicker}

第四代 PCIe：16 条通道、每条 16 Gb/s，每 130 比特里 128 比特是数据，因此每个方向 $16 \times 16 \times \tfrac{128}{130} / 8 = 31.5$ GB/s。

@!server-paths-links-table

::: {.d2l-note .warn}
厂商把两个方向加在一起。一次传输看见第一列。
:::
:::

::: {.slide title="芯片的链路合计不是一对的速率"}
[读链路表]{.kicker}

一块芯片各条链路的和是这块芯片的一项性质。一对芯片看见什么，是这张图的一项性质。每个方向的速率，从规格表引述，这里没有测量：

| 机器 | 每块芯片的链路 | 单独一对 | 一块芯片到它全部伙伴 |
|---|---|---|---|
| NVSwitch 后面的 A100 SXM | 到交换机的 12 条 NVLink | 300 GB/s | 300 GB/s，在它们之间划分 |
| 带桥的 A100 PCIe | 到一个伙伴的 12 条 NVLink | 300 GB/s | 到伙伴 300 GB/s，到其余的 PCIe |
| MI300X 板 | 7 条链路，每个伙伴一条 | 64 GB/s | 448 GB/s |
:::

::: {.slide title="作为图的这台机器"}
[从代码到边]{.kicker}

`PHB` 把两张卡放到一座主机桥下面，`NODE` 把桥放到一颗 CPU 上，每一条 PCIe 边从表得到它的速率。

@!server-paths-graph

::: {.d2l-note}
两条边没有速率：没有规格表说出一颗 CPU 在它自己的两座主机桥之间搬字节有多快。它们必须被测量。
:::
:::

::: {.slide title="软件所做的三个决定"}
[边只是一种可能]{.kicker}

- **对等访问。** 一张 GPU 直接读另一张的内存。若驱动程序拒绝，复制被*中转*：沿一条 PCIe 链路上行，穿过主机内存里的一块缓冲区，再沿另一条链路下去。
- **进程跑在哪里。** 错误 NUMA 节点上的进程把它的数据中转过节点之间的互连。这台机器有一个节点。
- **谁搬字节。** 复制引擎不用 SM 就搬块。计算核用 SM 线程搬它们，并且可以在搬动时相加，这正是 NCCL 所做的。

::: {.d2l-note .warn}
网卡需要同样的许可（GPUDirect RDMA），并且应当坐在与它的 GPU 同一座 PCIe 交换机下面。在任何计时之前读能力矩阵。
:::
:::

::: {.slide title="每条边两个数字：延迟与带宽"}
[模型]{.kicker}

$n$ 字节的传输要一个固定时间加上字节除以速率：

$$t(n) = \alpha + \frac{n}{\beta}$$

- **半带宽尺寸** $n_{1/2} = \alpha\beta$：一半时间是固定代价。远在它之下，消息花费 $\alpha$，远在它之上 $n/\beta$。
- **拟合** 用权重 $1/t^2$ 的最小二乘，因此每一个点的相对误差在从 8 字节到 256 MiB 的尺寸上同等计入。

::: {.d2l-note .rule}
两个参数概括驱动程序、页表、缓冲区和缓存。预期这条线在某处失败，并去看哪里。
:::
:::

::: {.slide title="每一对卡之间的中转复制"}
[在这台机器上测得]{.kicker}

::: {.cols .vc}
::: {.col}
- 对等访问被拒绝：每一次复制都经主机内存。
- **跨桥：** 22 GB/s。**一座桥后面：** 19.5 GB/s。到一张卡的锁页复制：大约 25。
- **4 字节：** 每一对 18 到 19 µs，因此 $n_{1/2}$ 大约 400 kB。
- 矩阵称为更近的那一对更慢，大概因为它的复制的两段都经过一座主机桥（未检验）。
:::

::: {.col .fig .big}
@!server-paths-gpu-matrix[out=2]
:::
:::
:::

::: {.slide title="同时复制显示对各共享什么"}
[两次复制同时]{.kicker}

- 只共享 CPU 的对各几乎不互相打扰。
- 从一座桥到另一座的两次复制共享大约 28 GB/s：规格表留空的那条路径的一个速率。路径的哪一部分设定它，一座桥还是桥之间的 CPU，这个实验说不出。

| 同时两次复制 | 合计 | 相对两次单独复制 |
|---|---|---|
| 每一对在自己的桥后面（0 到 1，2 到 3） | 35 GB/s | 九成 |
| 都从一座桥到另一座（0 到 2，1 到 3） | 28 GB/s | 不到三分之二 |
| 一张卡到两个伙伴（0 到 1，0 到 2） | 25 GB/s | 几乎不多于一次复制 |
:::

::: {.slide title="总线带宽：被读成一条链路的集合通信"}
[nccl-tests 报告什么]{.kicker}

对 $k$ 张 GPU 上每张 GPU $S$ 字节、时间 $t$：算法带宽 $S/t$，即使没有链路变慢也随 $k$ 下降，以及总线带宽 $\phi\, S/t$，$\phi$ 是每张 GPU 的链路上对消息每一字节的字节。

::: {.d2l-note .rule}
只有当每一条链路承载同样的负载时，总线带宽才等于一条链路的速率。
:::

| 集合通信 | $\phi$ | 环的步 | 每步 $\alpha$ 的时间 |
|---|---|---|---|
| 全归约 | $2(k-1)/k$ | $2(k-1)$ | $2(k-1)(\alpha + S/(k\beta))$ |
| 全收集、归约散射 | $(k-1)/k$ | $k-1$ | $(k-1)(\alpha + S/(k\beta))$ |
| 经交换机的全到全 | $(k-1)/k$ | $k-1$ | $(k-1)(\alpha + S/(k\beta))$ |
:::

::: {.slide title="这台机器上的 NCCL：复制达到 22 的地方 2 到 4 GB/s"}
[集合通信，8 字节到 256 MiB]{.kicker}

::: {.cols .vc}
::: {.col}
- 传输：`SHM`，主机内存里的一块共享缓冲区，因为对等访问被拒绝。
- **左边：** 带宽随尺寸上升，每条消息固定时间。
- **右边：** 每一条曲线在 2 到 4 GB/s 是平的。
- **虚线：** 一次锁页主机复制，大约 25 GB/s。线在这里不限制 NCCL。
:::

::: {.col .fig .big}
@!server-paths-nccl-sweeps[out=2]
:::
:::
:::

::: {.slide title="拟合：每一种集合通信一个延迟和一个速率" layout="tall-output"}
[两种情形]{.kicker}

曲线在大约一兆字节处达到峰值，然后落得更低，因此穿过所有尺寸的一条线高估平台。$\alpha$ 拟合到 64 KiB，$\beta$ 是从 4 MiB 起的中位速率。

@!server-paths-fits

::: {.d2l-note}
延迟对一整次集合通信是几十 µs。在 $n_{1/2}$，30 到 110 KiB 的消息，延迟和字节花费同样多。一座桥后面的那一对又更慢，1.5 倍。
:::
:::

::: {.slide title="复制引擎收回五倍"}
[那一次因果实验]{.kicker}

`NCCL_SHM_USE_CUDA_MEMCPY=1` 让共享内存传输用复制引擎，代替 SM 的加载和存储。一次 256 MiB 的裸全归约：

@!server-paths-copy-engine

::: {.d2l-note .warn}
平台是 SM 驱动的复制，不是链路。两对之间的差距加宽到 1.7 倍，因此它属于路径，不属于 NCCL。这个设定在本书的 PyTorch 版本上让分布式训练死锁：仪器，永远不是训练设定。
:::
:::

::: {.slide title="交叉开关与两级树"}
[哪条边最忙？]{.kicker}

$k$ 张 GPU，链路速率 $\beta$，进入一座理想交换机；然后两组各 $k/2$，各自在一条速率 $\beta_u$ 的上行链路下面。

- **环形全归约：** 一张 GPU 的链路上 $2(k-1)S/k$ 字节。两条环边连接两组，因此上行链路承载同样的 $2(k-1)S/k$。
- **全到全：** 一张 GPU 的链路上 $(k-1)S/k$ 字节，上行链路上 $\tfrac{k}{2} \cdot \tfrac{k}{2} \cdot \tfrac{S}{k} = kS/4$。

$$\frac{t_\textrm{tree}}{t_\textrm{crossbar}} \;\geq\; \frac{k^2}{4(k-1)} \cdot \frac{\beta}{\beta_u}$$

::: {.d2l-note .rule}
环的上行链路负载低于 $2S$。全到全的随 $k$ 增长：它被对分带宽约束。
:::
:::

::: {.slide title="数字里的上行链路负载"}
[核对计数]{.kicker}

两组各 $k/2$ 张 GPU，上行链路与一张 GPU 的链路一样快。

@server-paths-d2

::: {.d2l-note}
在 $k = 8$ 时，全到全报告环的总线带宽的 0.44，尽管没有一条链路更慢：一条承载多于它那一份的快链路。
:::
:::

::: {.slide title="这台机器有一个枢纽，没有对分"}
[树、星还是交叉开关？]{.kicker}

每一种模式作为每张 GPU 256 MiB 的同时中转复制发出，带着经主机内存的树和星所预言的时间：

- **NCCL 的比不能挑选：** 测得 0.94，三张图预言 0.96、1.00 和 1.00。
- **复制比任何一张图所允许的更慢，** 并且无论模式如何合计几十 GB/s，仿佛它们共享一份预算。

@!server-paths-bisection

::: {.d2l-note}
最简单的说法，未检验：一座桥两个方向合计 35 到 40 GB/s，加上经一座桥向上大约 28 GB/s。
:::
:::

::: {.slide title="一条链路对张量并行花费什么"}
[激活的一次全归约]{.kicker}

Qwen3-8B 的 4,096 个词元在 bf16 下是每张 GPU 32 MiB，张量并行在一次前向传播的 36 层各自跑两次这样的全归约。

@!server-paths-tp-cost

::: {.d2l-note}
NVLink 那一列是按引述的规格表速率的带宽项。每次前向传播：这台机器上大约三分之二秒，那个速率上大约 8 ms。两张卡各自在 0.2 s 或更多里计算同一次传播。
:::
:::

::: {.slide title="每一条并行轴去哪里"}
[放置]{.kicker}

集合通信最频繁、最大的那条轴得到最快的链路。在这台机器上没有一条轴有快链路。

| 轴 | 它的集合通信 | 它需要什么 | 它去哪里 |
|---|---|---|---|
| 张量并行 | 每一层两次全归约 | 最快的链路 | NVLink 连接的一组内部 |
| 专家并行 | 每一个专家层两次全到全 | 一座交换机的对分 | NVSwitch 后面 |
| 数据并行 | 每步一次全归约，重叠 | 很少：环越过切口两次 | 跨服务器 |
:::

::: {.slide title="待定：NVLink 服务器上的同样测量"}
[待核对的预测]{.kicker}

尚未运行：一台带八张 A100 的服务器，以及带 NVLink 桥的两张 A100 PCIe 卡。这台机器的任何数字都不能代替它们的。

| 量 | 预测 | 什么会反驳它 |
|---|---|---|
| 经 NVLink 的大全归约的 $\beta$ | 每个方向 240 到 300 GB/s | 几 GB/s：先检查对等访问；高于 300：测量误差 |
| 全到全对照全归约，NVSwitch | 总线带宽比接近 1 | 远低于 1 的比 |
| 对等关闭时的同样测量 | 若各组之间的路径是瓶颈，两组各四为 0.44（四组各二为 0.58） | 接近 1：NCCL 的复制或一份共享预算同样限制两者，正如这台机器 |
| 桥接的一对，桥对照主机路径 | 大约两个数量级，若它的主机路径像这台机器的 | 小的差距 |
:::

::: {.slide title="读一台你没有见过的服务器"}
[在任何基准之前]{.kicker}

| 步骤 | 读 | 否则出什么错 |
|---|---|---|
| 1. 有快链路吗？ | `nvidia-smi topo -m`：这一对之间 `NV#` | 作业放到只由 PCIe 连接的一对上 |
| 2. 这一对可以用它吗？ | `nvidia-smi topo -p2p r` | 每一次复制经主机内存中转 |
| 3. NCCL 用它吗？ | NCCL 日志里的传输：`P2P`，不是 `SHM` | 300 GB/s 链路上几 GB/s 的集合通信 |
| 4. 进程跑在哪里？ | `topo -m` 的 CPU 和 NUMA 列 | 数据中转在远处的 NUMA 节点上 |
| 5. 哪条轴去哪里？ | 图，不是规格表合计 | 跨慢上行链路的全到全 |
:::

::: {.slide title="核对：速率、尺寸与上行链路"}
[核对]{.kicker}

1. 第五代 PCIe ×16 链路每个方向的速率是多少，每条通道 32 Gb/s、同样的编码？
2. 一条路径有 $\alpha = 19$ µs 和 $\beta = 22$ GB/s。低于哪一个消息尺寸，大部分时间是固定代价？
3. 十六张 GPU 形成两组各八，上行链路与它们自己的链路一样快。全到全下和环下，上行链路承载多少字节？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** (1) $16 \times 32 \times \tfrac{128}{130} / 8 = 63$ GB/s。(2) $\alpha\beta$，大约 400 kB。(3) $kS/4 = 4S$ 对照 $2(k-1)S/k = 1.9S$。
:::
:::
:::

::: {.slide title="小结：读与测量一台服务器"}
[要点]{.kicker}

| 问题 | 回答 | 数字 |
|---|---|---|
| 服务器是什么？ | 一张图，由 `nvidia-smi topo -m` 印出 | 代码 `NV#` 到 `SYS` |
| 一条边交出什么？ | 每个方向的延迟和速率 | 第四代 PCIe：31.5 GB/s；NVLink 3：300（引述） |
| 若对等访问被拒绝？ | 复制经主机内存中转 | 19.5 到 22 GB/s；18 到 19 µs |
| 这台机器上什么限制 NCCL？ | 经共享内存的 SM 驱动复制 | 2 到 4 GB/s；有复制引擎时多 5 倍 |
| 哪一种集合通信需要交换机？ | 全到全：上行链路上 $kS/4$ | 环：低于 $2S$ |
| 这台机器能检验这个吗？ | 否：它的中转复制表现得仿佛它们共享一份预算 | 24 和 39 ms 对照预言的 10 到 29 |
:::
