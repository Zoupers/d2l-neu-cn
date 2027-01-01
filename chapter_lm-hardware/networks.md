# 纵向扩展域与横向扩展网络（Scale-Up Domains and Scale-Out Networks）
:label:`sec_lm_networks`

本章到目前为止所做的每一次测量，都在一台机器内部完成：*这台机器*（the box），本章这样称呼构建本书的那台 PCIe 服务器里的四张 RTX 4090 卡（:numref:`fig_pcie_topology`）。上一节把这样一台机器画成一张图，并以一条经验法则结束：交谈最多的那种拆分模型的方式，应当得到最快的链路（link）。然而大模型会超出任何单台服务器，离开服务器的链路与服务器内部的链路不是一类。它们慢多少？每一种拆分模型的方式交谈多少？

让我们看一个模型多快超出一台服务器。取一个有 700 亿参数的稠密模型，只问它的训练状态会住在哪里。混合精度（mixed-precision）训练每个参数持有 16 字节（:numref:`sec_lm_workload_hardware`）：bf16 的权重和梯度（gradient）、fp32 的权重主副本，以及 Adam 在 fp32 下的两个矩。A100 一代常见的训练服务器有八张各 40 GB 的卡。作为集群的一部分，这样一台服务器称为*节点*（node）。下面的单元格数状态所需要的节点，并把一张卡能送到节点内部邻居的东西，与它能送到外面世界的东西相比较。

```{.python .input #networks-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #networks-extras}
%%tab pytorch
import pandas as pd
```

```{.python .input #networks-opening}
%%tab pytorch
systems = d2l.systems_table()
a100 = d2l.chip_specs().loc['A100 SXM 80 GB']  # bf16 312 TFLOP/s, as 40 GB
cfg_70b = d2l.HW_SHAPES['dense-70b']
n_params = d2l.ServingModel(cfg_70b, a100).n_params()[0]
state = d2l.TrainStepModel.state['mixed16'] * n_params  # bytes
node = systems.loc['8 x A100 SXM 40 GB']
node_bytes = node.chips * node.hbm_gb_per_chip * 1e9
print(f'training state of the 70B model: {state / 1e12:.2f} TB')
print(f'8 x A100 40 GB nodes to hold it: {math.ceil(state / node_bytes)} '
      f'({node_bytes / 1e9:.0f} GB each)')
print(f'NVLink / NIC per direction: {node.up_gbs_dir:.0f} / '
      f'{node.scaleout_gbs_per_chip:.0f} GB/s = '
      f'{node.up_gbs_dir / node.scaleout_gbs_per_chip:.0f}x')
```

单是状态就到 1.13 TB。三个节点装不下它，因此这项作业在存下任何一个激活（activation）之前就占用四个。节点内部，卡经 NVLink 每个方向以 300 GB/s 交换数据。离开节点的路是每张 GPU 一张网卡，承载 25 GB/s，是那个的十二分之一。无论我们怎样拆分模型，它的一部分流量都必须离开节点。

于是一个集群有两张网络。一张在一小群芯片之间每秒搬动数百吉字节，另一张在各群之间每秒搬动数十吉字节。本节的想法是：两者之间的边界决定一项训练作业的布局（layout）。每一种把模型分到芯片上的方式（:numref:`subsec_mg-splitting`），对它计算的每一次浮点运算（FLOP）交换可数的字节，那个数字说出拆分可以住在边界的哪一侧。我们用要紧的少数几个数字描述每一张网络，问单台机器能测量其中一张的什么，然后数每一种拆分模型的方式发送什么。

## 纵向扩展域（Scale-Up Domains）
:label:`subsec_lm_hw_scaleup`

一个*纵向扩展域*（scale-up domain）是一组芯片，其中每一块芯片经每秒数百吉字节的专用链路到达每一块其他芯片，不经过网卡（NIC）。这个名字记录这样的系统如何增长：向上，把一台机器做得更大。多年来那台机器就是开篇的节点，一块板上由 NVLink 交换机连起来的八张 GPU（:numref:`subsec_hw-interconnects` 引述了 NVLink 的速率）。近来的系统把域从一块板扩展到一个机架以及更远。

就本节的目的，三个数字描述一个域：它连接多少块芯片，一块芯片每秒能向其他芯片发送多少字节，以及芯片合起来持有多少内存。第一个说出一次拆分的多少块芯片可以坐在快链路上。第二个是下面每一个公式里的链路速率。第三个说出哪些模型装得下而不离开域。厂商页面上的其他一切，暂时都可以忘掉。

第二个数字需要小心。厂商把一条链路的两个方向加在一起（:numref:`sec_lm_server_paths`），仿佛一条路的容量是它北向和南向交通的合计，而向邻居发送梯度的芯片只用一个方向。因此本节所有速率都是每个方向的，凡是来源给出和的地方，我们把它减半。

`systems_table` 加载一张每个系统一行的表，2026 年 11 月从该行点名的厂商页面转录。除最后一行这台机器是测得的以外，每一行都是引述的。前三列是我们的三个数字。第四列，一块芯片的网卡速率，属于下一小节，一个节点或机架的功率属于本章最后一节。

```{.python .input #networks-systems}
%%tab pytorch
d2l.show_table(systems[list(d2l.SYSTEMS_SHORT)], headers=d2l.SYSTEMS_SHORT)
```

读这张表是为了两个趋势，而不是逐行。第一个在八块芯片的节点里。从开篇的 A100 节点到 HGX H100 和 HGX B200，每个方向的速率从 300 到 450 到 900 GB/s，一个域的内存从 0.32 到 0.64 到 1.44 TB，而域停在八块芯片。（一台服务器可以持有八张卡却仍是更小的域：第二行带 PCIe 连接器的 A100 卡由 NVLink 桥成对连接，做成两个的域。）

第二个趋势是机架。两个 NVL72 机架把 72 张 GPU 放在一张 NVLink 交换机织物上，速率等于或高于节点。AMD 的 Helios 用 UALink 连接 72 块加速器，那是这类链路的开放标准，经以太网交换机承载，AWS 的 Trn3 UltraServer 经它自己的交换机连接至多 144 块芯片。域增长了九倍，它的链路没有变慢。需要四个 A100 节点的 1.13 TB 训练状态，会占用一台 GB200 NVL72 的 13.4 TB 的不到十分之一，那项作业没有一个字节必须越过网卡。

空白单元格意味来源没有陈述那个数字，我们没有猜一个。Trn3 UltraServer 的页面没有给出它互连的速率。AMD 为一整台 Helios 机架陈述一个数字，260 TB/s，我们把它除以它的 72 块芯片，并像 NVLink 数字那样减半。UALink 1.0 那一行是规格本身，它允许一个域里 1,024 块加速器，不是一台机器。

TPU pod 建得不同。它的芯片之间没有分组交换机。每一块芯片有六条链路到它在三维环面（torus）里的邻居，环面由 $4 \times 4 \times 4$ 芯片的立方体组装而成。光路交换机连接整根光纤、不路由分组，把立方体连成一个 pod :cite:`Jouppi.Kurian.Li.ea.2023`。表里的那一代到达 9,216 块芯片。环面用短链路做成一个很大的域，但大多数芯片对不是邻居，远处芯片之间的消息穿过中间的芯片。

那么，环面里一块芯片的速率是什么？沿一条轴躺着的一组芯片，经那条轴的两条链路到达它的邻居，这就是表里的 200 GB/s。跨越两条或三条轴的一组同时使用它们的链路。因此表里的数字是一种约定，并且是谨慎的一种。我们会遇见它的后果。

这台机器以大约 2.4 GB/s 结束这张表，那是软件路径的速率，不是线的。它是 NCCL 在全部四张卡上全归约（all-reduce）的总线带宽（bus bandwidth），集合通信（collective）每张卡搬动它的字节的速率，在 :numref:`sec_lm_server_paths` 测得，那里两张卡之间的每一个字节都经主机内存中转。它比表里最慢的 NVLink 低两个数量级，本节末尾的计算器把它当作任何其他行来对待。

## 横向扩展网络（Scale-Out Networks）
:label:`subsec_lm_hw_scaleout`

越过一个域的边缘，系统*向外*增长：更多同类节点，由网卡、线缆和交换机连起来。这就是*横向扩展网络*（scale-out network）。训练节点每张 GPU 带一张网卡。在 A100 节点上，每一张是 200 Gb/s 的端口，表里的 25 GB/s。H100 和 B200 一代把端口加倍到 400 Gb/s，最新的机架每块芯片承载那一倍的若干倍。把表的横向扩展列与纵向扩展列相比较。在陈述两者的每一行里，一块芯片向它的域内发送，比向域外快 6 到 18 倍。

若每一条消息都必须经过操作系统，快端口用处不大。避开这一点的技术是*远程直接内存访问*（remote direct memory access, RDMA），:numref:`subsec_lm_hw_p2p` 把它遇见为网卡读取 GPU 内存的一项许可。发送者的卡把字节直接放进接收进程的内存，两台机器的内核都不处理它们。RDMA 由它去掉的东西来定义，它去掉的东西可以在单台机器上测量，正如我们稍后将看见。

两类网络提供 RDMA。InfiniBand 为超级计算机而建。InfiniBand 链路上的发送者只在接收者宣布有空闲缓冲空间时才发送，因此网络从不因没有地方而丢掉一个分组。InfiniBand 给它的各代字母：HDR 是 A100 节点上 200 Gb/s 的端口，NDR 是 400 Gb/s 的那一个，两个名字都出现在下面的输出里。RoCE，即融合以太网上的 RDMA，在以太网上跑同样的传输，以太网在缓冲区溢出时会丢掉分组，必须被配置成它不这样做。对实践者，差别在那里显现：RoCE 上第一次失败或爬行的带宽（bandwidth）测试，更常常是设置的问题，而不是坏线缆。

两个节点之间的一条消息要花多少？跟随 $S$ 字节从一个节点的 GPU 到另一个节点的 GPU。它们穿过两端的软件和网卡，穿过路径上的每一座交换机，并沿线缆，字节本身需要 $S / \beta$ 才能通过带宽 $\beta$ 的端口。线缆是该忘掉的那一项：光纤里的光每米需要 5 ns，因此三十米线缆花费 150 ns。$S / \beta$ 这一项是大消息该记住的。在 25 GB/s 上，一兆字节（mebibyte）要 42 µs，一份梯度是许多千个兆字节。软件、网卡和交换机加起来是一项固定代价，它决定小消息。这就是 :numref:`sec_lm_server_paths` 拟合到一台服务器链路的那条线 $\alpha + S / \beta$，延迟（latency）$\alpha$ 被拆成它的来源。

### 胖树（Fat Trees）
:label:`subsec_lm_hw_fat_tree`

数千张网卡如何布线？一座交换机有固定数目的端口，它的*基数*（radix），基数 $r$ 的一座交换机连接 $r$ 个端点。要连接更多，我们需要若干座交换机，我们从它们的布置要两样东西：任何两个端点之间的短路径，以及足够多的并行路径，使网络的上部不比下部更窄。让我们建造同时有两者的最小布置。

取两类交换机，全部基数 $r$。*叶*（leaf）交换机持有端点，*脊*（spine）交换机连接叶。一片叶把它的端口分成 $r_\downarrow$ 个朝下到端点，以及 $r_\uparrow$ 个朝上，每一个到一座脊。因此有 $r_\uparrow$ 座脊。每一座脊在每一片叶上花一个端口，因此有 $r$ 片叶和 $r\, r_\downarrow$ 个端点。若一片叶朝上的端口与朝下的一样多，$r_\uparrow = r_\downarrow = r/2$，那么从下面进入它的每一个字节都可以从上面离开，网络用 $r + r/2 = 3r/2$ 座交换机连接 $r^2/2$ 个端点。对 $r = 64$，这是 96 座交换机上的 2,048 个端点。同一片叶上的两个端点相隔一座交换机。不同叶上的两个相隔三座交换机，并有 $r/2$ 条路径可选，每一座脊一条。

这就是*胖树*（fat tree） :cite:`Leiserson.1985`：枝向根变粗的树，正如真树那样，使顶端不是瓶颈。由相同的交换机建成 :cite:`Al-Fares.Loukissas.Vahdat.2008`，它的粗枝来自许多并行的细上行链路（uplink）。第三层交换机重复这一步，用 $5r^2/4$ 座交换机到达 $r^3/4$ 个端点，在基数 64 时是 65,536 和 5,120。

上行链路是昂贵的部分，因为每一条占用一座脊的一个端口和一根长线缆。想要每座交换机更多端点的设计者，给一片叶朝下的端口多于朝上的。比 $o = r_\downarrow / r_\uparrow$ 是叶的*超额订阅*（oversubscription）。节省有一项容易陈述的代价。当一片叶的全部 $r_\downarrow$ 个端点同时向其他叶发送时，它们共享 $r_\uparrow$ 条上行链路，每一个端点得到它端口的 $\beta$ 的 $\beta\, r_\uparrow / r_\downarrow = \beta / o$。同一片叶两个端点之间的流量从不触及上行链路，并保持满速率。因此超额订阅对节点共享一片叶的作业是看不见的，作业跨越两片叶的那一刻它就生效。值得问调度器自己的节点在哪里。

超额订阅是叶之间失去带宽的有设计的方式。还有一种没有设计的，一段话在这里必须对付一个填满会议的题目。训练作业的流量由少数流组成，每一条都很大，并且全部在同一时刻开始，当一步到达它的集合通信时。按哈希把每一条流分到它的一条上行链路的叶，很好地平衡以太网网络为之调过的数千条小流。只有一把大流时，两条可能落在同一条上行链路上，旁边的上行链路闲着。大型训练集群的已发表记述 :cite:`Gangidi.Miao.Zheng.ea.2024,Qian.Xi.Cao.ea.2024,Jiang.Lin.Zhong.ea.2024,Grattafiori.Dubey.Jauhri.ea.2024` 很大一部分是关于这一点：如何把少数大流路由到许多路径上，以及队列仍然堆积时做什么。就我们的目的，它们的题目显现为叶之间的一个 $\beta$，低于端口的速率，并且从一次运行到下一次变化，每当一项作业与它的邻居共享上行链路时。

训练集群给这个构造加上一个想法，它来自节点有八张网卡。八张没有插进同一片叶。节点按*组*布线，组共享一套八片叶，一组里每一个节点的网卡 $i$ 去该组的叶 $i$。同样编号的全部网卡，连同它们的交换机，形成一条*导轨*（rail）。一个节点的 GPU 3 于是经单独一座交换机到达它组里每一个其他节点的 GPU 3，在一组内部配对相同编号 GPU 的集合通信从不触及上行链路。超额订阅和流的碰撞都到不了它。导轨不改变上面的任何计数：端点是网卡，节点数是端点数除以八。

还可以再进一步，把不同导轨之间的连接全部省掉。一个节点的 GPU 3 到另一个节点的 GPU 5 的消息，于是先经 NVLink 移到它自己节点的 GPU 5，再从那里在导轨 5 上旅行。这样一种*仅导轨*（rail-only）网络让纵向扩展域做它的一部分交换，并省下交换机的一大部分 :cite:`Wang.Ghobadi.Shakeri.ea.2023`。这里两张网络被设计成一张。

<!-- Figure slot: fig_lm_hw_two_networks: a rack of scale-up domains whose NICs join, rail by rail, the leaf switches of a leaf-spine network -->

<!-- Figure slot: fig_lm_hw_fat_tree: a two-tier fat tree without and with oversubscription, and a rail-only variant without links between rails -->

`fat_tree` 把这样一张网络建成一张图，端点和交换机作为顶点、线缆作为边，并数它所建成的东西。它的三层分支用在一道练习里。

```{.python .input #networks-fat-tree-def}
%%tab pytorch
def fat_tree(radix, tiers, oversub=1.0, rails=1):  #@save
    """A two-tier (leaf-spine) or three-tier fat tree of radix-port
    switches whose edge switches have `down` endpoint ports and
    up = down / oversub uplinks; rails > 1 wires NIC i of each host to
    rail i's edge switch of its group. Counts and the graph (networkx)."""
    import networkx as nx
    r, G = radix, nx.Graph()
    up = int(r // (1 + oversub))
    down = int(round(oversub * up))
    if tiers == 2:  # every leaf has one link to each spine
        edge = [f'leaf{i}' for i in range(r)]
        G.add_edges_from((l, f'spine{j}') for l in edge for j in range(up))
    else:  # r pods: r/2 edge and `up` aggregation switches, r/2 cores each
        edge = [f'edge{p}.{i}' for p in range(r) for i in range(r // 2)]
        G.add_edges_from((e, f'agg{e[4:].split(".")[0]}.{j}')
                         for e in edge for j in range(up))
        G.add_edges_from((f'agg{p}.{j}', f'core{j}.{c}') for p in range(r)
                         for j in range(up) for c in range(r // 2))
    attach = {}  # endpoint -> its edge switch
    for g in range(len(edge) // rails):
        for h in range(down):
            for nic in range(rails):
                attach[f'host{g}.{h}/{nic}'] = edge[g * rails + nic]
    G.add_edges_from(attach.items())
    return dict(endpoints=len(attach), hosts=len(attach) // rails,
                switches=G.number_of_nodes() - len(attach),
                links=G.number_of_edges(), down=down, up=up, graph=G,
                edge_switches=edge, attach=attach)
```

下一个单元格核对两个计数以及跨叶的带宽。带宽的核对不用公式。`cross_leaf_flow` 在每一根线缆每个方向承载 $\beta$ 时，计算从一片叶的端点到所有其他端点的最大流。我们取 $r = 64$、400 Gb/s 的端口和八条导轨，预期 2,048 个端点各自有满的 $\beta$，以及 $o = 2$ 时 $\beta$ 的一半。

```{.python .input #networks-fat-tree}
%%tab pytorch
r, beta = 64, 400e9 / 8  # switch radix; one 400 Gb/s port, bytes/s per dir
for o in (1.0, 2.0):
    ft = fat_tree(radix=r, tiers=2, oversub=o, rails=8)
    flow = d2l.cross_leaf_flow(ft, beta) / (ft['down'] * beta)
    print(f"o = {o:g}: {ft['endpoints']:,} endpoints on {ft['hosts']} hosts, "
          f"{ft['switches']} switches, {ft['links']:,} links")
    print(f"  cross-leaf max-flow: {flow:.3f} beta per endpoint "
          f"(1 / o = {1 / o:.3f}, u/d = {ft['up']}/{ft['down']})")
    assert math.isclose(flow, ft['up'] / ft['down'])  # N1, exact
    if o == 1:
        assert (ft['endpoints'], ft['switches']) == (r**2 // 2, 3 * r // 2)
```

没有超额订阅时，单元格数出 2,048 个端点，即 256 个各八张网卡的节点，在 96 座交换机上，最大流给每一个端点跨叶它的满 $\beta$。在 $o = 2$，一片叶有 42 个朝下端口和 21 个朝上；输出把 $r_\uparrow / r_\downarrow$ 印成 `u/d`。网络于是用 85 座交换机连接 2,688 个端点，端点多三分之一、交换机少十一座，当它的整片叶向外发送时，每一个端点得到 $\beta$ 的一半。两处一致都是精确的，它们必须如此：单元格核对我们的计数，不是自然。网络的拓扑可以在纸上核实。一条消息的延迟不能。

### 软件下限（The Software Floor）
:label:`subsec_lm_hw_software_floor`

横向扩展链路的测量需要两个节点，这台机器是一个。单台机器能测量的，是一条消息在到达线之前所穿过的软件。这样做值得，有两个理由。那个软件的代价是延迟 $\alpha$ 下面的一个底，没有线缆和交换机可以降低它。并且它显示 RDMA 是为了什么。本小节没有任何东西是对数据中心网络的测量。

我们给三样东西计时，每一件叠在前一件之上。第一件是操作系统没有库在上面的路径：两个 Python 进程在环回接口上经 TCP 套接字来回传一条消息，那是内核没有卡在后面的网络路径。第二件是 gloo，PyTorch 对 CPU 上张量所用的集合通信库，在两个和四个进程、它的*秩*（rank）之间，经同样的环回路径跑一次全归约。第三件是这台机器两张卡上的 NCCL。自行其是时，NCCL 在那里使用共享内存（:numref:`sec_lm_server_paths`）。再往下调用里的四个环境变量关掉它的对等、共享内存和 InfiniBand 传输，并把它的套接字绑到环回接口。

每一次扫描在消息尺寸上跑，并按 :numref:`sec_lm_server_paths` 拟合：延迟 $\alpha$ 来自至多 64 KiB 的消息，带宽 $\beta$ 来自 4 MiB 及以上的。正如本章各处，单元格展示这台机器上的一次记录运行，并在你的机器上重复几个点作为现场核对，它告诉你你的机器是否像我们的（:numref:`subsec_lm_hw_measure`）。括号是记录运行三个进程上的 95% 区间。对经内核、没有线的一次往返，几十微秒会是一个公平的猜测。库加上什么，是开放的问题。

```{.python .input #networks-gloo-floor}
%%tab pytorch
tcp = d2l.loopback_sweep(backend='tcp', ranks=(2,), max_bytes=2**24)
floor = d2l.loopback_sweep(backend='gloo', ranks=(2, 4), max_bytes=2**24)
```

内核的路径，从 Python 驱动，一次往返大约要 40 µs，每个方向 20 µs。gloo 的全归约在两个秩上要 340 µs，在四个上要 1.1 ms。$k$ 个秩上的环形全归约前后相接跑 $2(k-1)$ 步（:numref:`subsec_mg-ring`），两个秩上两步、四个上六步，因此 gloo 每步花费 170 到 190 µs。它的延迟随步数增长，每一步花费内核单向传一条消息所需的八到九倍。gloo 延迟的较大部分是 gloo。

给在自己机器上重复这一点的读者一句警告。我们的测量程序把每一个 gloo 秩钉到它自己的一个物理核上。留给操作系统的放置，这台机器上同样的扫描给出大约两倍这些延迟。先钉，再测量。

```{.python .input #networks-nccl-socket}
%%tab pytorch
sock = d2l.loopback_sweep(
    backend='nccl', ranks=(2,), max_bytes=2**28,
    env='NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 NCCL_IB_DISABLE=1 '
        'NCCL_SOCKET_IFNAME=lo')
```

NCCL 在两张卡上经套接字的一次全归约大约需要 120 µs，每步 60 µs。它 1.6 GB/s 的 $\beta$ 是 NCCL 默认套接字设置的，我们没有调它，因为这里的题目是 $\alpha$。

让我们把传输并排放在一起。`transport_ladder` 加上 :numref:`sec_lm_server_paths` 这台机器的共享内存路径，以及两行引述：400 Gb/s InfiniBand 端口上一次 RDMA 写的往返，以及经 NVLink 的一跳。第一列的延迟并不全是一类，列 `alpha of` 说出每一个是什么：一整次全归约、一次往返，或单独一跳。列 `per msg` 把它们放在一个尺度上，一条消息一个方向的时间，那是一次全归约的 $\alpha$ 除以它的环步数，或往返的一半。

```{.python .input #networks-floor-compare}
%%tab pytorch
quoted = d2l.quoted_latencies()
ladder = d2l.transport_ladder(tcp, floor, sock, d2l.box_alpha_beta(),
                              quoted=quoted)
rdma = quoted.set_index('transport').alpha_us['RDMA, one NDR port']
assert (ladder[ladder.source == 'measured'].alpha_us > rdma).all()  # N2
```

列 `per msg` 有三项我们尚未遇见。一跳 NVLink 被引述为 1.5 µs，一条 RDMA 消息 2.5 µs，这台机器上 NCCL 的共享内存路径每步需要 5.5 µs，四张卡上一次全归约大约 30 µs。其他行是我们刚刚读过的那些。我们测量的每一种传输都慢于引述的 RDMA 数字，尽管它们没有一条有线要越过。

内核的路径花费大约是一条 RDMA 消息的八倍。这就是表里两行里 RDMA 的理由：它的增益是它去掉的软件。就集合通信库而言，它加上每步它自己的代价，可以超过传输的若干倍。一次裸 RDMA 写的延迟，网络测试所报告的，因此不是一次集合通信的延迟。测得的带宽，在 1.4 到 5.2 GB/s 之间，是一台机器内部复制的速率，对线什么也不说。引述的行显示线承载什么。至于延迟，一百微秒对吉字节的梯度什么也不是，对单个词元的激活却很多。

## 并行轴的放置（Placement of the Parallel Axes）
:label:`subsec_lm_hw_layout`

我们现在可以回到开篇的问题。一个模型沿若干*轴*（axis）分到芯片上，大作业同时使用若干条。数据并行（data parallelism）把模型复制到 $k$ 组芯片，给每一组批量（batch）的一份，并每步把梯度加一次。流水线并行（pipeline parallelism）把层的堆切成 $p$ 个阶段，在不同芯片上。张量并行（tensor parallelism）把每一个权重矩阵分到 $t$ 块芯片上（:numref:`subsec_mg-splitting`）。专家并行（expert parallelism），对混合专家（mixture of experts）（:numref:`sec_moe`），把专家放在 $e$ 块芯片上，并把每一个词元（token）送到持有它的专家的那些芯片。数字 $t$、$e$、$p$ 和 $k$ 是各轴的*度数*（degree）。

每一条轴都交换字节，每一条轴原则上都可以使用任何一张网络。要决定，我们为每一条轴和每一条链路计算一个数字，*通信对计算比*（communication-to-compute ratio）$\rho$：一块芯片花在发送上的时间，除以它花在算术上的时间。在 $\rho = 0.1$，什么也不重叠的一步比它的算术长 10%。

### 一条链路上的张量并行（Tensor Parallelism on a Link）

我们从张量并行开始。它是最容易计数的轴，也是在每一层内部交谈的两条之一。

在度数 $t$ 的张量并行下，$t$ 块芯片各自持有一层每一个权重矩阵的一片，并对每一个词元计算该层输出的它那一部分。各部分必须在下一层能使用它们之前被加起来。这在前向传播里注意力块之后要一次全归约、MLP 之后一次，反向传播里再两次 :cite:`Shoeybi.Patwary.Puri.ea.2019`。计数有五步。

1. *消息。* 对一个词元，一层的输出有 $d$ 个元素，其中 $d$ 是模型的宽度，每个 $b_\textrm{el}$ 字节。
1. *发送的字节。* 在环形全归约里，每一块芯片发送消息的 $2(t-1)/t$ 倍（:numref:`subsec_mg-ring`）。四次全归约每芯片、每词元、每层发送 $8\,\frac{t-1}{t}\, d\, b_\textrm{el}$ 字节。
1. *发送它们的时间。* 一个方向承载 $\beta$ 字节每秒的链路，需要这些字节除以 $\beta$。
1. *算术。* 训练对权重矩阵的每一个参数，每个词元花费 6 次 FLOP（:numref:`sec_scaling-laws`）。有 $N_\textrm{layer}$ 个这样参数的一层，每个词元花费 $6 N_\textrm{layer}$ 次 FLOP。每一块芯片做其中的 $1/t$，以它在训练中达到的速率 $P_\textrm{eff}$。
1. *比。* 我们把第 3 步的时间除以第 4 步的时间：

$$
\rho_\textrm{tp} \;=\; \frac{8\,\frac{t-1}{t}\, d\, b_\textrm{el} \,/\, \beta}{6 N_\textrm{layer} \,/\, (t\, P_\textrm{eff})}
\;=\; \frac{4}{3}\,(t-1)\,\frac{d\, b_\textrm{el}}{N_\textrm{layer}}\, R_\textrm{link},
\qquad R_\textrm{link} = \frac{P_\textrm{eff}}{\beta}.
$$
:eqlabel:`eq_lm_hw_rho_tp`

词元数已经消掉：没有批量大小使张量并行更便宜。剩下三个因子。第一个，$t - 1$，随度数增长，因为每一块加上的芯片缩小每一块芯片算术的份额，而它发送的字节几乎保持不变。第二个把一个激活的字节与一层的参数相比较。因为 $N_\textrm{layer}$ 按 $d^2$ 增长，这个因子按 $1/d$ 下降：宽模型比窄模型更容易拆。第三个，$R_\textrm{link}$，是 :numref:`sec_perf_model` 的脊点（ridge point）$P / \beta$，那里写成 $I^*$，链路代替内存。它数链路搬动一个字节时芯片本可以做的 FLOP。:numref:`subsec_lm_hw_offload` 为 GPU 与主机内存之间的链路计算过它，那里它决定哪些状态可以离开卡。这里它决定哪些芯片可以共享一个矩阵。

在我们代入数字之前，关于 $P_\textrm{eff}$ 的一句话。它是芯片在一个训练步上达到的速率，不是它规格表的峰值，因为算得更慢的芯片给它的链路更多时间。（:numref:`subsec_lm_hw_calibrate` 对一张测得卡最好的单次乘积用过同一个字母。一个步上的平均更低。）对我们没有跑过的集群，我们不知道它。我们全程假定稠密 bf16 峰值的 0.4。这样一个份额是模型浮点运算利用率（model FLOPs utilization, MFU），0.4 大约是 Llama 3 的报告为它最大的运行所给的 :cite:`Grattafiori.Dubey.Jauhri.ea.2024`。在峰值本身，本节每一个比都会高 2.5 倍。

现在是最小的情形。Qwen3-8B 的一层有 $d = 4{,}096$ 和 $N_\textrm{layer} = 1.93$ 亿参数，注意力投影里 4,200 万、MLP 里 1.51 亿，它的激活是 bf16，因此 $b_\textrm{el} = 2$。一张 A100 在它 312 TFLOP/s 的 0.4 交出略低于 125 TFLOP/s，NVLink 每个方向承载 300 GB/s，因此 $R_\textrm{link} = 416$ FLOP 每字节。对 $t = 8$，

$$
\rho_\textrm{tp} \;=\; \frac{4}{3} \cdot 7 \cdot \frac{4{,}096 \cdot 2}{1.93 \cdot 10^{8}} \cdot 416 \;\approx\; 0.16.
$$

经 NVLink 共享每一个矩阵的八张 A100，花在发送上的时间是花在计算上的六分之一。同样八块芯片在八个不同节点里，会经慢 12 倍的网卡交谈，比会是 2：每秒算术两秒等待。

这个计数缺一项：我们在这台机器上费那么大劲测量的延迟 $\alpha$。在训练里它可以丢掉。一次全归约的消息是芯片手里每一个词元的激活，这个模型一条 4,096 个词元的序列已经做成 32 MiB。25 GB/s 的端口需要多于一毫秒才能通过它们，NVLink 要那一时间的十二分之一，对照每条消息几微秒的引述延迟。在解码里正好相反。一步发送几个词元的激活，若干千字节。$S / \beta$ 这一项消失，软件下限是剩下的全部。没有批量大小使张量并行更便宜，因此是关于字节的一句话：一旦延迟算数，小批量使它更贵。

### 另外三条轴（The Other Three Axes）

另外三个比以同样方式得出，这里各一两句就够；一道练习要细节。

度数 $e$ 的专家并行把每一个词元送到它的专家并收集结果，前向和反向。这些是每一层四次全到全（all-to-all）交换，其中每一块芯片向每一块其他芯片发送不同的一片（:numref:`tab_collectives`）。一个词元作为 $d\, b_\textrm{el}$ 字节旅行到它的 $K$ 个专家各自，专家的 $1 - 1/e$ 份额坐在另一块芯片上。要对照这些字节的算术是专家的。内宽 $d_\textrm{ff}$ 的专家有 $3\, d\, d_\textrm{ff}$ 个参数，对 $K$ 个专家各自的每一个参数六次 FLOP，一个词元花费 $18\, K d\, d_\textrm{ff}$ 次 FLOP。计数在全到全期间给每一块芯片它链路的满速率，这对交换机为真，对树或环面不为真（:numref:`sec_lm_server_paths`）。

流水线并行在前向传播里把一个词元的激活送到下一阶段，在反向传播里把同样大小的梯度送到上一阶段，$2 d\, b_\textrm{el}$ 字节，对照一个阶段参数的 $6 N_\textrm{stage}$ 次 FLOP。数据并行每步把全部 $N$ 个参数的梯度绕环送一次，$b_g$ 字节每元素时 $2\,\frac{k-1}{k}\, N b_g$ 字节，对照一个副本在一步里处理的 $n_\textrm{tok}$ 个词元的 $6 N n_\textrm{tok}$ 次 FLOP。像以前那样相除，

$$
\begin{aligned}
\rho_\textrm{ep} &= \frac{2\, b_\textrm{el}}{9\, d_\textrm{ff}} \left(1 - \frac{1}{e}\right) R_\textrm{link}, \\
\rho_\textrm{pp} &= \frac{d\, b_\textrm{el}}{3\, N_\textrm{stage}}\, R_\textrm{link}, \\
\rho_\textrm{dp} &= \frac{b_g}{3\, n_\textrm{tok}}\, \frac{k-1}{k}\, R_\textrm{link}.
\end{aligned}
$$
:eqlabel:`eq_lm_hw_rho_axes`

公式在除字节的东西上不同。张量并行和专家并行在每一层内部交换激活，一个词元的字节对照一层、或一个专家的算术。流水线并行每个阶段交换同样的激活一次，对照该阶段的全部层。数据并行每步说一次，它的字节对照该步的每一个词元，因此它是更大批量使它更便宜的唯一一条轴。在专家并行的比里，宽度 $d$ 和每个词元的专家数 $K$ 已经消掉。剩下的是专家的内宽：窄专家对它接收的每一个字节做很少算术。

`layer_params` 从一份配置数 $N_\textrm{layer}$：注意力投影和 MLP，或者对混合专家，一个词元所用的 $K$ 个专家。`axis_ratio` 持有四个公式。在代码里，`b` 是 $b_\textrm{el}$，`T` 是 $n_\textrm{tok}$。

```{.python .input #networks-axis-ratio-def}
%%tab pytorch
def layer_params(cfg):  #@save
    """Matmul parameters of one transformer layer that a token uses: the
    attention projections plus the MLP (K experts of width d_ff for a
    mixture of experts)."""
    d, d_h = cfg.hidden_size, cfg.head_dim
    attn = 2 * d * d_h * (cfg.num_attention_heads + cfg.num_key_value_heads)
    K = getattr(cfg, 'num_experts_per_tok', 0) or 1
    d_ff = (cfg.moe_intermediate_size if K > 1 else cfg.intermediate_size)
    return attn + K * 3 * d * d_ff

def axis_ratio(axis, cfg, link_ridge, b, t, e, n_stage, b_g, T, k):  #@save
    """D1: communication over compute time of one parallel axis ('tp',
    'ep', 'pp', 'dp') on a link of ridge R = P_eff / beta (FLOP per byte),
    with no overlap and attention FLOPs ignored; NaN for 'ep' of a dense
    model."""
    d, R, N_layer = cfg.hidden_size, link_ridge, layer_params(cfg)
    d_ff = getattr(cfg, 'moe_intermediate_size', None) or math.nan
    N_stage = cfg.num_hidden_layers * N_layer / n_stage
    rho = {'tp': lambda: 4 / 3 * (t - 1) * d * b / N_layer * R,
           'ep': lambda: 2 * b * (1 - 1 / e) / (9 * d_ff) * R,
           'pp': lambda: d * b / (3 * N_stage) * R,
           'dp': lambda: b_g / (3 * T) * R * (k - 1) / k}
    return rho[axis]()
```

我们对一项可以想象的作业求这些比。Qwen3-8B 在 1,024 条各 4,096 个词元的全局批量上训练，分到 $k = 8$ 个副本，带 $p = 4$ 个流水线阶段，以及度数 8 或 2 的张量并行。专家那一行属于 Qwen3-30B-A3B，它的专家内宽 768，在 $e = 8$。激活和梯度是 bf16。三列是三条链路：A100 节点内部的 NVLink、该节点的一张网卡，以及这台机器卡之间的路径。三列都用同一块芯片，125 TFLOP/s 的 A100，因此它们只在链路上不同。

```{.python .input #networks-axis-ratios}
%%tab pytorch
cfg_8b = d2l.hw_config('Qwen/Qwen3-8B')
cfg_moe = d2l.hw_config('Qwen/Qwen3-30B-A3B')
s, tokens_per_step, k = 4096, 1024 * 4096, 8  # sequence, tokens, replicas
par = dict(b=2, b_g=2, t=8, e=8, n_stage=4, T=tokens_per_step // k, k=k)
mfu = 0.4  # achieved share of the peak (an assumption)
P_eff = mfu * a100.p16_tflops * 1e12  # FLOP/s
ridges = {link: P_eff / beta for link, beta in
          d2l.link_betas(systems, d2l.box_alpha_beta()).items()}
cases = {'tp8 (8B)': ('tp', cfg_8b, {}), 'tp2 (8B)': ('tp', cfg_8b, {'t': 2}),
         'pp4 (8B)': ('pp', cfg_8b, {}), 'dp8 (8B)': ('dp', cfg_8b, {}),
         'ep8 (30B-A3B)': ('ep', cfg_moe, {})}
rho = pd.DataFrame({link: {row: axis_ratio(axis, cfg, R, **(par | deg))
                           for row, (axis, cfg, deg) in cases.items()}
                    for link, R in ridges.items()})
d2l.show_ratios(rho)
attn = d2l.flops_per_token(cfg_8b, T=s, causal_half=True) / \
    d2l.flops_per_token(cfg_8b) - 1
print(f'every column: one A100 at MFU {mfu:g}, {P_eff / 1e12:.0f} TFLOP/s')
print(f'ignored, both lower the ratios: attention adds {attn:.0%} to the '
      f'FLOPs at s = {s:,};')
print('overlap f multiplies a ratio by 1 - f')
assert (rho.loc['pp4 (8B)'] < rho.loc['tp8 (8B)']).all()  # D1's ordering
```

左上角的项是我们手算的 0.16。第一列整体显示两类轴。度数 8 的张量并行和专家并行即使在 NVLink 上也靠近 0.2。流水线并行和数据并行停在千分之一以下。各轴相差的不是一点，这正是使放置它们成为可能的东西。

向右每一步把一行乘以两个带宽的比。跨过网卡，度数 8 的张量并行站在 2.0，专家并行在 2.5，即使张量并行最小的度数、两块芯片，也花费 0.28。没有便宜的办法跨过这张网卡跑张量并行。流水线并行和数据并行仍然低于百分之一。在这台机器的链路上没有什么是便宜的。张量并行在 21 是不可能的，即使流水线并行和数据并行，在像 A100 那样快的芯片后面，也会花费 8% 和 6%。

输出的最后几行点名公式忽略的东西。注意力自己的算术在这个序列长度上给 FLOP 加上 7%，与算术重叠的通信只对不重叠的那一部分计数。两处修正都降低这些比，因此就它们而言，表错在偏高一侧。

专家那一行需要一句评论。宽度 768 的专家每个词元做的算术如此之少，度数 8 的专家并行比同样度数的张量并行更爱交谈。按公式，宽一倍的专家会把它的比减半，以一字节格式旅行的激活也会。

### 布局计算器（The Layout Calculator）

:numref:`sec_lm_server_paths` 从每一种集合通信跑得多频繁到达一条规则：张量并行在节点内部，数据并行跨节点。实践者早已遵循它 :cite:`Narayanan.Shoeybi.Casper.ea.2021`，表现在给它放上了数字。规则没有说的是哪一个度数，以及在哪一个系统上。一个域可以持有 8 块芯片，或 72，或 9,216，链路后面的芯片速度相差若干倍。计算器把这些比变成对整个系统的判决。

一个*布局*给每一条轴一个度数。各轴嵌套：$t$ 块芯片共享矩阵，$e$ 个这样的组共享专家，$p$ 个这样的组形成一条流水线。数据并行的 $k$ 个副本以不同方式计数。共享专家的 $e$ 个组各自在批量自己的那一部分上工作。它是除专家以外一切的一个副本，它被计入 $k$。因此一项作业持有 $t\,p\,k$ 块芯片，我们下面将遇见的 `ep8 pp4 dp256` 描述其中 1,024 块，不是 8,192。

若一条轴所跨越的全部芯片装进一个域，它跑在纵向扩展链路上，否则跑在横向扩展网络上。若它的比在重叠之后至多是阈值 $\epsilon$，它*适合*，我们取 0.15。

重叠是一条轴的通信在芯片计算时进行的份额 $f$，算数的比是 $\rho\,(1 - f)$。计算器对张量并行假定 $f = 0$，它的下一次矩阵乘积必须等和，对专家并行 0.5，对流水线并行和数据并行 0.9，它们的消息可以在其他层或其他批量被计算时旅行。这四个值是字典里的假定，不是测量，它们是本节最大胆的假定：下面两项判决取决于它们。后面一章用从测得部件组成的成本模型替换它们，以及一阶的比。

计算器在一处细化数据并行的比。公式消掉 $N$，理解是一块芯片发送的梯度与它的词元所用的参数一样大。那并不完全如此。一块芯片还持有嵌入，在混合专家里它持有每一个专家，而一个词元只用少数几个。因此计算器把 $\rho_\textrm{dp}$ 乘以一块芯片所持有的参数，除以一个词元所用的参数。从配置，这个商对 Qwen3-8B 大约是 1.2，对 Qwen3-30B-A3B 大约是 11，或者当度数 8 的专家并行把专家铺到八块芯片上时大约 1.9。

除了这些比，计算器报告一个布局每块芯片所需要的内存：每个参数训练状态的 16 字节，分到张量、流水线和专家轴的芯片上。激活不被计数。

```{.python .input #networks-layout-def}
%%tab pytorch
AXIS_OVERLAP = {'tp': 0.0, 'ep': 0.5, 'pp': 0.9, 'dp': 0.9}  #@save

def layout_fit(cfg, system, layout, tokens_per_step, p_eff=None, eps=0.15,
               overlap=AXIS_OVERLAP, b=2, b_g=2, mfu=1.0):  #@save
    """Per axis of a layout (degrees t, e, p, k) on a systems-table row:
    the link it lands on (scale-up when the ranks it spans fit in one
    domain), that link's ridge, GB per chip and step, the ratio after
    overlap and whether it fits; attrs: the training state per chip.
    P_eff is p_eff, else mfu times the chip's dense bf16 peak."""
    P = p_eff or mfu * system.p16_tflops * 1e12
    t, e, p, k = (layout[a] for a in 'tepk')
    degree = {'tp': t, 'ep': e, 'pp': p, 'dp': k}
    span = {'tp': t, 'ep': t * e, 'pp': t * e * p, 'dp': t * p * k}
    par = dict(b=b, b_g=b_g, t=t, e=e, n_stage=p, T=tokens_per_step / k, k=k)
    mem = d2l.state_per_chip(cfg, system, layout)
    t_c = (6 * cfg.num_hidden_layers * layer_params(cfg) * tokens_per_step
           / (t * p * k * P))  # compute seconds per chip and step
    t_axis = {'ep': t_c * d2l.expert_flop_share(cfg)}  # ep: expert FLOPs
    held = mem['n_held'] * t * p / (cfg.num_hidden_layers * layer_params(cfg))
    rows = {}
    for axis in (a for a in degree if degree[a] > 1):
        up = span[axis] <= system.domain_chips
        beta = 1e9 * (system.up_gbs_dir if up
                      else system.scaleout_gbs_per_chip)
        rho = axis_ratio(axis, cfg, P / beta, **par) * (
            held if axis == 'dp' else 1)
        rows[axis] = dict(degree=degree[axis], ridge=P / beta,
                          link='scale-up' if up else 'scale-out',
                          gb_per_step=rho * t_axis.get(axis, t_c) * beta / 1e9,
                          ratio=rho * (1 - overlap[axis]))
    fit = pd.DataFrame.from_dict(rows, orient='index')
    fit['fit'] = fit.ratio <= eps
    fit.attrs.update(mem, eps=eps)
    return fit
```

`layout_for` 提出我们随后检验的布局。在一个域内部，它对稠密模型取张量并行，对混合专家取专家并行，各自取最大的二的幂，至多 8，其比适合。它加上四个流水线阶段，并把 1,024 块芯片的一项作业的其余部分给数据并行。没有横向扩展网络的系统，这里是这台机器，在它拥有的芯片上跑这项作业。

```{.python .input #networks-layout-for}
%%tab pytorch
def layout_for(cfg, system, degrees, job_chips, tokens_per_step, **kw):  #@save
    """The usual placement of a job of job_chips chips (all the system's
    chips when it has no scale-out network): the largest power-of-two t,
    then e, up to degrees and one domain, whose ratio fits (layout_fit
    with the keywords kw); p pipeline stages; data parallelism over the
    rest."""
    n = job_chips if system.has_scaleout else int(system.chips)
    D = int(min(system.domain_chips, n))

    def place(t, e):
        p = min(degrees['p'], n // (t * e))
        return dict(t=t, e=e, p=p, k=n // (t * p))

    def fits(axis, t, e):
        return layout_fit(cfg, system, place(t, e), tokens_per_step,
                          **kw).fit[axis]

    powers = lambda cap: [2**i for i in range(int(math.log2(cap)), 0, -1)]
    t = next((t for t in powers(min(degrees['t'], D)) if fits('tp', t, 1)), 1)
    e = next((e for e in powers(min(degrees['e'], D // t))
              if fits('ep', t, e)), 1)
    return place(t, e)
```

我们要七个系统和两个模型。输出的第一行点名计算器排除的系统，以及为什么：Helios 和 Trn3 UltraServer 都不陈述 bf16 速率，第二个也不陈述链路速率。在表里，一个单元格列出落在纵向扩展链路（`up`）或横向扩展网络（`out`）上的轴及其度数，因此 `tp4` 是跨四块芯片的张量并行，括号里的轴超过 $\epsilon$。标题为 `GB` 的列给出每块芯片的训练状态。表下面单元格画一张图，表读完之后我们再来。

```{.python .input #networks-layout-fit}
%%tab pytorch
job_chips = 1024
degrees = {'8B': (cfg_8b, dict(t=8, e=1, p=4)),
           '30B-A3B': (cfg_moe, dict(t=1, e=8, p=4))}
chosen = d2l.stated_rates(systems.loc[[
    '8 x A100 SXM 40 GB', 'HGX B200', 'GB200 NVL72', 'Helios (72 x MI455X)',
    'Trn3 UltraServer', 'TPU v7 pod', 'this box (4 x RTX 4090)']])
fits = []
for _, system in chosen.iterrows():
    for cfg, deg in degrees.values():
        layout = layout_for(cfg, system, deg, job_chips, tokens_per_step,
                            mfu=mfu)
        fits.append(layout_fit(cfg, system, layout, tokens_per_step, mfu=mfu))
d2l.plot_layout_fit(fits)
d2l.show_layout_fit(fits)
```

从 Qwen3-8B 开始。在每一个带交换纵向扩展链路的系统上，张量并行落在域内部，A100 节点上度数 4，两个 B200 系统上度数 2，数据并行跨过网卡，经 64 或 128 个副本。A100 节点上度数 8 是我们手算的 0.16，差一点点错过 $\epsilon$。流水线并行去有空间的任何地方。两块芯片乘四个阶段是八块芯片，一整台 HGX B200 和一台 NVL72 的九分之一，因此在 B200 系统上流水线留在域内部。四块芯片乘四个阶段超过 A100 节点的八块芯片，它的流水线跨过网卡，那里它几乎不花什么。

度数藏着一个意外。B200 的链路比 A100 的快三倍，然而 B200 被授予更小的度数。原因是脊。B200 比 A100 快的程度多于它的链路，因此它的链路脊更高，大约每字节 1,000 次 FLOP 对照 416，每一个比随脊增长。更快的芯片让它自己的链路看起来更慢。

NVL72 得到与八张 B200 的节点同样的布局。它的域大九倍，对这个模型没有一项判决改变，因为张量并行的度数受链路的脊限制，不受域的大小限制。更大的域提供的是更大模型更大组的空间，一道练习探索这一点。

TPU pod 把整项作业持有在一个域里，没有什么必须跨过网卡。但是计算器完全不授予它张量并行。环面的一条轴在一块快芯片后面承载 200 GB/s，这做成比 A100 节点高十倍以上的脊，度数 2 到大约四分之一，而允许的是 0.15。

这项判决对 pod 说得比对我们的约定更少，实践显示这一点。PaLM 在 TPU pod 内部训练，它的权重矩阵被拆成十二路 :cite:`chowdhery2022palm`。三件事把这样一次运行与我们的计数分开。Qwen3-8B 是窄模型，因子 $1/d$ 惩罚它。跨越环面两条轴的一组芯片，有我们的表授予它的两倍链路。并且这些机器的编译器把一次集合通信和依赖它的矩阵乘积切成片，使流量在乘积进行时旅行 :cite:`Wang.Wei.Sabne.ea.2022`，而我们假定它一点也不。比是一次计数，它站得住。判决建立在我们的两项约定上，在环面上两者都太谨慎。

对混合专家，专家并行在域内部取代张量并行：A100 节点上度数 8，B200 节点上度数 2，NVL72 上没有。后两者相差很少。厂商把机架的 GPU 额定为比节点的高大约十分之一，在同样的链路后面，因此节点上度数 2 的 0.14 在机架上变成 0.16，在 $\epsilon$ 的另一侧。这又是更快的芯片让它的链路看起来更慢，在边缘上，没有人应当按它规划一个机架。

一张织物上 72 张 GPU 的机架，是为把专家铺得很宽而建的。它能否这样做取决于重叠，我们假定一半，并且可以为更多而建一个调度。DeepSeek-V3 背后的团队把他们的专家铺到八个节点上，跨过网卡 :cite:`Liu.Feng.Xue.ea.2024`。他们的报告把那里通信对计算的比放在大约一，与我们的比表跨过网卡所示的 2.5 同一数量级，并描述一个被设计成把所有这些流量藏在算术后面的调度。因此计数是正确的数量级，重叠是一个调度所达到的任何东西。我们假定一半，没有测量它。

较不预期的结果在括号里。数据并行，稠密模型的安静轴，对混合专家在两个 B200 系统和 TPU pod 上都超过 $\epsilon$。一个原因是混合专家的梯度覆盖它的全部参数，而一个词元的算术覆盖它所用的少数专家，那就是上面至多 11 的因子。另一个是 256 个副本给每一个每步留下四条序列。补救可以从 $\rho_\textrm{dp}$ 读出：每个副本每步更多词元，来自更大的批量或更少的副本。数据并行只在每一个副本在两次交换之间有足够东西可算时，才是安静的轴。

这台机器是最后一行。计算器把它的四张卡做成一条流水线，因为张量并行在它的链路上是不可能的。表下面的一行说出为什么这没有帮助：Qwen3-8B 的 131 GB 训练状态，在四张 24 GB 的卡上每卡到 33 GB。一个布局必须通过两项检验，这些比只是其中之一。

在图里，同样的判决作为几何出现。每一个布局的每一条轴是一个点。它的水平位置是它所落链路的脊，它的高度是重叠之后的比。颜色点名轴，标记点名系统。实心标记落在纵向扩展链路上，空心的在横向扩展网络上。张量并行和专家并行的点落在虚线以下三倍因子以内，正如在 `layout_for` 试过下一个度数并且它失败的任何地方它们必须如此。流水线的点落在它下面很远，数据并行的点随脊爬升，直到对混合专家它们越过这条线。对固定的布局，一个比与它链路的脊成正比，因此同样链路后面更快的芯片把它的每一个点向右并向上移动同样的因子。

### 阈值（The Threshold）

这些判决欠阈值多少？$\epsilon$ 为 0.15 说我们接受比它的算术长至多 15% 的一步，没有什么把那个数字强加给我们。下一个单元格对照更严和更松的阈值读同样布局的轴，并列出改变的每一项判决。

```{.python .input #networks-epsilon}
%%tab pytorch
d2l.show_epsilon(fits, eps_values=(0.05, 0.3))
flips = [x for f in fits for x in f.ratio.dropna()
         if (x <= 0.05) != (x <= 0.3)]
assert flips  # N4: the boundary moves with epsilon
```

在 $\epsilon = 0.05$，五项判决改变，它们是张量并行和专家并行的五个放置，它们的比落在 0.057 和 0.14 之间。在 $\epsilon = 0.3$，一项改变：TPU pod 上混合专家的数据并行，在 0.21，现在通过。没有一项流水线判决移动，稠密模型的数据并行也没有。

再看一次更松阈值所改变的那项判决。它的 0.21 是重叠 0.9 从 2.1 的比留下的，这里规则 $\rho\,(1 - f)$ 越界了。发送两秒、计算一秒的芯片，无论调度如何，都不能在少于两秒里完成它的步。固定重叠只是小比的公平模型。大于一的比至多能甩掉可以藏在后面的那一秒算术。

单元格也有一个盲点。它重读布局所含的轴，`layout_for` 拒绝的度数不在任何布局里。三次拒绝靠近这条线：A100 节点上度数 8 的张量并行在 0.16，NVL72 上度数 2 的专家并行在 0.16，以及 TPU pod 上度数 2 的张量并行在大约四分之一。$\epsilon = 0.3$ 的计算器会授予全部三个。

因此计算器以两种置信度说话。它在两端是坚定的。流水线处处通过，超过一个数量级。跨过网卡的度数 8 张量并行站在 2.0，我们刚刚看见没有调度藏得住二的比。在两端之间，域内部张量或专家并行的度数是边缘上的决定。它随 $\epsilon$、随假定的重叠、随假定的 MFU 0.4，以及正如 NVL72 所显示的，随规格表里的十分之一而移动。这些比是计数，我们为它们站台。把计数靠近这条线的轴推多远，是测量的问题。

### 跨数据中心的训练（Training across Data Centers）

有一条链路比网卡还慢：两栋楼、或两座城市之间的线。数据并行活过了网卡，因为它每步说一次。跨数据中心的训练，有时称为*跨域扩展*（scale-across），靠说得比那更少来活过长距离线。在 DiLoCo 里，每个站点独自训练 $H$ 步。然后各站点交换它们的参数移动了多远，一个伪梯度（pseudo-gradient），外层优化器平均并应用它 :cite:`Douillard.Feng.Rusu.ea.2023`。Streaming DiLoCo 一次同步参数的一部分，并让交换与随后的内层步重叠 :cite:`Douillard.Donchev.Rush.ea.2025`。交换是否保持隐藏是计数的问题：线必须在 $H$ 步的时间里承载一次同步的 $N b_g$ 字节。单元格对 Qwen3-8B 的 82 亿参数、bf16、每 100 步一次同步、以及两秒的步求这个值，两秒是我们对这样一次运行的假定。

```{.python .input #networks-diloco}
%%tab pytorch
def diloco_wan_bandwidth(n_params, bytes_per_param, h_steps, t_step_s):  #@save
    """Bytes/s a WAN must carry to hide one synchronization of the
    parameters every h_steps steps of t_step_s seconds."""
    return n_params * bytes_per_param / (h_steps * t_step_s)

t_step_s = 2.0  # seconds per optimizer step of an 8B run (an assumption)
n_8b = d2l.ServingModel(cfg_8b, a100).n_params()[0]
wan = diloco_wan_bandwidth(n_8b, bytes_per_param=2, h_steps=100,
                           t_step_s=t_step_s)
print(f'WAN rate that hides a bf16 sync every 100 steps: '
      f'{wan * 8 / 1e9:.2f} Gb/s ({wan / 1e6:.0f} MB/s)')
```

线必须承载 0.66 Gb/s，大约是 A100 节点一张网卡端口的三百分之一。每一步一次交换会需要一百倍那么多，66 Gb/s，日夜不停，越过两座城市之间的线。两次交换之间有一百步时，带宽不是跨站点训练挡路的东西。两次交换之间走一百步独自训练的模型，是否学得和同步训练的一样好，是关于优化的问题，两篇论文是去找答案的地方。

## 两个节点之间的 RDMA（RDMA between Two Nodes）
:label:`subsec_lm_hw_two_nodes`

本节仍有两个数字是引述：一条导轨的带宽，以及一次 RDMA 写的延迟。要测量它们需要两个节点，这台机器是一个。实验已经设计好，等待两个各八张 A100 卡的节点，每张 GPU 一张 RDMA 网卡。在八条导轨依次各自上，标准工具 `ib_write_bw` 和 `ib_write_lat` 给从一个节点到另一个的 2 字节到 8 MiB 的 RDMA 写计时，然后 `fit_perftest` 为每一条导轨拟合 $\alpha$ 和 $\beta$。今天单元格印出一行状态（C-T4 是那次计划运行的代码）。
<!-- campaign: lm-hw-cluster-nccl-v1 -->

```{.python .input #networks-cluster-twin}
%%tab pytorch
d2l.show_fits(d2l.fit_perftest(d2l.hw_campaign_log('cluster-nccl')))
```

我们对这次运行预期什么？两件事，每一件都可以被反驳。一条导轨的带宽落在它端口速率的 20% 以内，因此在 200 Gb/s 的端口上至少 20 GB/s。远低于那个的带宽会先把我们送到网卡的配置和交换机上的邻居，我们会在一天的另一个时刻重复这次运行，然后才相信它。一次小写的延迟，`ib_write_lat` 对一个方向报告的，比这台机器上内核路径一个方向、完全没有线时所花的 20 µs 低一个数量级，靠近引述的 2.5 µs。几十微秒的延迟会意味内核仍在路径上。在日志存在之前，25 GB/s 和一次往返的 5 µs 是引述。

这个测试不能回答一个问题，因为它依次跑导轨：八条导轨同时是否交出一条导轨的八倍？同样两个节点将用全部导轨上和一条导轨上的一次全归约回答它，那个比较属于下一节。
<!-- campaign: lm-hw-cluster-nccl-v1 -->

即使两个参数都被测量，本节仍会剩下一项假定。每一个比都理所当然地认为，集合通信以链路的速率绕环搬动它的字节，并且它的延迟不要紧。硬件两者都不许诺。库对每一条消息选择一种算法和一种协议，依据消息的尺寸，以及一张它相信链路能做什么的表。它是否选得好，是 :numref:`sec_lm_collectives` 的主题。

## 小结

一个集群有两张网络：在纵向扩展域内部，一块芯片向其他芯片每秒发送数百吉字节，离开域时它经网卡发送，在我们表的系统里慢 6 到 18 倍。一个域由它的芯片数、它每芯片每方向的速率（厂商的数字必须减半）以及它的内存来描述。横向扩展网络是相同交换机的胖树，两层连接 $r^2/2$ 个端点，并在超额订阅 $o$ 下给每一个端点跨叶 $\beta / o$。软件给它的延迟设一个底：在一台机器上，一条消息经内核大约花费 20 µs，经集合通信库至多 190 µs，对照 RDMA 引述的 2.5 µs。每一条并行轴有一个与它链路的脊 $P_\textrm{eff} / \beta$ 成正比的通信对计算比：张量并行和专家并行，在我们的例子里 NVLink 上靠近 0.2，属于域内部，而流水线并行和数据并行，那里低于千分之一，可以跨过网卡。这些比是计数。装进一个域的度数另外取决于假定的阈值、重叠和利用率，同样链路后面更快的芯片被授予更小的度数。

## 练习

1. **另外三个比。**
    1. 从正文点名的字节和 FLOP，推出 :eqref:`eq_lm_hw_rho_axes` 的 $\rho_\textrm{ep}$、$\rho_\textrm{pp}$ 和 $\rho_\textrm{dp}$。$K$ 和 $d$ 在 $\rho_\textrm{ep}$ 里何处消掉？
    1. 写 $N_\textrm{layer} = c\, d^2$，对 Qwen3-8B 计算 $c$，并用 $c$ 和 $d$ 表达 $\rho_\textrm{tp}$。有同样 $c$ 的模型宽一倍。哪一个张量并行度数给它 Qwen3-8B 在度数 8 所拥有的比？
    1. 分片训练（:numref:`sec_sharding`）每步对参数跑两次全收集和一次归约散射，数据并行字节的 1.5 倍。写出它的比。它属于表里两类轴的哪一类，当一个副本每步处理一条 4,096 个词元的序列时，它还留在那里吗？
   :exlabel:`ex_lm_hw_net-ratios`

1. **两个方向。** `d2l.systems_table()` 保存按引述的速率（`scaleup_gbs_per_chip`）、一个说出它是否把两个方向加在一起的标志（`scaleup_dir`），以及它来自的页面（`source_url`）。
    1. 对你选择的三行，打开页面并决定所陈述的速率是否把两个方向加在一起。你同意那个标志吗？
    1. 用 600 GB/s 代替 300 GB/s，重新计算 NVLink 上 $t = 8$ 的 Qwen3-8B 的 $\rho_\textrm{tp}$。`layout_for` 那时会在 A100 节点上选择哪一个度数，表会印出每块芯片多少训练状态？
    1. 在环面那一行，加载器取一条轴的两条链路。对沿一条轴成一线的四块芯片之间的全归约，你会用哪一个速率，对一个立方体的 64 块芯片之间的全到全用哪一个？给出你的推理；可辩护的答案不止一个。
   :exlabel:`ex_lm_hw_net-directions`

1. **三层的胖树。**
    1. 推出没有超额订阅的三层胖树的 $r^3/4$ 个端点和 $5r^2/4$ 座交换机，并用 `fat_tree(radix=8, tiers=3)` 核对两者。
    1. 一个集群有 384 个各八张网卡的节点。为什么基数 64 的两层交换机不能在没有超额订阅的情况下连接它们？两层够用的最小超额订阅是多少，它给一个端点留下跨叶多少带宽？
    1. 在基数 64、八条导轨、没有超额订阅的两层网络里，多少个节点共享一组？一组里哪些 GPU 对相隔一座交换机，仅导轨网络给其他对哪一条路径？
   :exlabel:`ex_lm_hw_net-three-tiers`

1. **两片叶上的一项作业。** 一项数据并行作业占用超额订阅 $o$ 的两片叶的每一个朝下端口，没有其他作业使用它们的上行链路。
    1. 它的全归约的环先访问一片叶的全部端点，然后另一片的全部。它的多少跳使用上行链路？在哪一个 $o$ 作业失去带宽？
    1. 环改为在两片叶之间交替。每一跳得到什么速率，在哪一个 $o$ 作业已经失去它带宽的一半？
    1. 作业跑全到全代替环。它的流量的哪一份跨过叶，在哪一个 $o$ 它已经失去它带宽的一半？
    1. 在你为一项慢作业责怪网络之前，你会问调度器哪两个问题？
   :exlabel:`ex_lm_hw_net-two-leaves`

1. [code] **给大型混合专家的一个机架。** 用 `d2l.hw_config('Qwen/Qwen3-235B-A22B')` 加载 Qwen3-235B-A22B 的配置；不需要权重。
    1. 按每个参数 16 字节计算它的训练状态。它装得进一台 GB200 NVL72 的内存吗？
    1. 在行 `systems.loc['GB200 NVL72']` 上，对 $t\, e\, p \le 72$ 且 $k = 1$ 的每一个二的幂布局，以 `mfu=0.4` 调用 `layout_fit`，每步词元数由你选择。列出每一条轴都适合的布局，带它们每块芯片的内存。
    1. 随着度数缩小，两项检验里哪一项先失败，比还是一块芯片的内存（`hbm_gb_per_chip`）？在 $\epsilon = 0.3$，你的答案如何改变？
   :exlabel:`ex_lm_hw_net-nvl72`

1. **重叠及其极限。** 一块芯片每步计算一秒，它的一条轴发送 $\rho$ 秒。
    1. 在最好可能的调度下，这一步有多长？$\rho\,(1 - f)$ 里的哪一个重叠 $f$ 对应这个调度，作为 $\rho$ 的函数？
    1. 比表的哪些项，没有调度能把它们带到 $\epsilon = 0.15$ 以下？
    1. 关于 DeepSeek-V3 的报告为它跨节点的专家并行给出大约一的比。第一部分对一个把所有这些都藏起来的调度说了什么，当专家变成一半宽时，那个调度发生什么？
   :exlabel:`ex_lm_hw_net-overlap`

1. **两个站点之间的一条线。** 步要两秒，正如正文。
    1. 两个站点由一条 1 Gb/s 的线连接。它们可以多频繁地同步 bf16 的 Qwen3-8B 而不等这条线，开篇 700 亿参数的模型又多频繁？
    1. Streaming DiLoCo 以每个参数 4 比特发送它的伪梯度。这对上一部分改变什么？当交换与随后的内层步重叠时，我们计数的哪一项改变？
    1. 两个站点相隔 3,000 km 光纤。按本节每米 5 ns，线缆给一次交换加上什么？对四条轴中的哪一条，线缆不再是该忘掉的那一项？
   :exlabel:`ex_lm_hw_net-wan`

1. [code] **你的机器的软件下限。** 写两个进程之间经环回接口上 TCP 套接字的乒乓，设定 `TCP_NODELAY`，消息尺寸从 64 字节到 16 MiB。
    1. 从至多 64 KiB 的消息拟合 $\alpha$，从 4 MiB 及以上的拟合 $\beta$，并把两者与传输表的第一行相比较。
    1. 把两个进程钉到一个逻辑 CPU、一个物理核的两个逻辑 CPU，以及两个物理核，再重复测量。两个参数里哪一个移动，为什么？
    1. 把每一条消息作为两次写发送，4 字节的头然后是载荷，一次带 `TCP_NODELAY`、一次不带。解释你对小消息看见什么。
   :exlabel:`ex_lm_hw_net-floor`

1. **缺一个速率的系统。** Helios 陈述纵向扩展速率，我们表里每芯片每方向 1,810 GB/s，没有 bf16 速率。
    1. 对没有重叠、$\epsilon = 0.15$ 的 Qwen3-8B，计算度数 8、4 和 2 的张量并行在这些链路上适合的最大 $P_\textrm{eff}$。
    1. HGX B200 在大约每字节 1,000 次 FLOP 的链路脊上被授予度数 2。Helios 在哪一个 $P_\textrm{eff}$ 会有这个脊？
    1. UALink 1.0 那一行每个域有 1,024 块芯片，没有速率。选择一个每芯片每方向的速率和一块芯片，把这一行加到表的一份拷贝上，并在它上面跑计算器。你的两个选择里哪一个决定判决？
   :exlabel:`ex_lm_hw_net-missing-rate`

1. **全部导轨对一条导轨。** 一个节点有八张 25 GB/s 的网卡。两个这样的节点之间的带宽测试在一条导轨上到达 23 GB/s。
    1. 点名八条导轨同时跑时所共享、而一条导轨独自拥有的三项资源，节点内部和外部。
    1. 对它们各自，描述一次会显示它是否限制八条导轨的测量。
    1. [needs two nodes with RDMA] 在一条导轨上以及全部导轨同时，在 64 KiB 和 8 MiB 跑 `ib_write_bw --report_gbits`，用 `d2l.parse_perftest` 读日志，并归因差别。
   :exlabel:`ex_lm_hw_net-rails`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §22.6]{.kicker}

纵向扩展域与横向扩展网络<br>**两张网络 · 每个域三个数字 · 胖树 · 软件下限 · 通信对计算比 · 布局**
:::
:::

::: {.slide title="700 亿参数的训练状态离开节点"}
[问题]{.kicker}

700 亿参数的稠密模型在混合精度训练里每个参数持有 16 字节。那个状态住在哪里？

@!networks-opening

::: {.d2l-note}
在存下任何激活之前就需要四个各八张 A100 40 GB 的节点，离开节点的路比穿过它的路慢 12 倍。哪些流量可以走慢路？
:::
:::

::: {.slide title="两张网络以及它们之间的边界"}
[想法]{.kicker}

每一种拆分模型的方式，对每一次 FLOP 交换可数的字节。那个数字说出拆分可以住在边界的哪一侧。

| | 纵向扩展域 | 横向扩展网络 |
|---|---|---|
| 连接 | 一个节点、机架或 pod 的芯片 | 各域 |
| 由什么建成 | 专用链路和交换机，或环面 | 每张 GPU 一张网卡、线缆、交换机的胖树 |
| 每芯片每方向的速率 | 数百 GB/s | 数十 GB/s |
| 如何增长 | 更大的机器 | 更多机器 |
| A100 节点 | NVLink，300 GB/s | InfiniBand，25 GB/s |
:::

::: {.slide title="三个数字描述一个域"}
[纵向扩展域]{.kicker}

- **每个域的芯片：** 一次拆分的多少块芯片可以坐在快链路上。一块板上八块，机架里 72 或 144，环面里数千。
- **每芯片每方向的速率：** 随后每一个公式的 $\beta$。
- **域的内存：** 哪些模型装得下而不离开它。占用四个 A100 节点的 1.13 TB，不到一台 GB200 NVL72 的十分之一。

::: {.d2l-note .warn}
厂商把两个方向加在一起。A100 的 NVLink 600 GB/s 是出去 300 GB/s、进来 300 GB/s，发送的芯片用一个方向。引述的和在这里被减半。
:::
:::

::: {.slide title="每芯片每方向的系统" layout="tall-output"}
[引述的行；最后一行测得]{.kicker}

空白单元格是来源没有陈述的数字。环面那一行数一条轴的两条链路。

@!networks-systems

::: {.d2l-note}
从 A100 到 B200 节点，速率变成三倍，域停在八块芯片。机架把它扩展到 72 和 144 块芯片，TPU pod 到数千，经只有邻居共享的链路。
:::
:::

::: {.slide title="横向扩展：每张 GPU 一张网卡，以及 RDMA"}
[横向扩展网络]{.kicker}

- **每张 GPU 一张网卡：** A100 节点上 200 Gb/s（25 GB/s），H100 和 B200 节点上 400 Gb/s。一块芯片向它的域内发送，比向域外快 6 到 18 倍。
- **RDMA：** 发送者的卡写进接收进程的内存，两台机器的内核都不处理字节。它的增益是它去掉的软件。
- **InfiniBand：** 发送者只对照宣布的缓冲空间发送，因此没有分组因没有地方而被丢掉。HDR 是它 200 Gb/s 的一代，NDR 是 400 Gb/s 的那一代。
- **RoCE：** 以太网上的同样传输，缓冲区溢出时丢掉分组，必须被配置成它不这样做。
:::

::: {.slide title="节点之间一条消息的代价"}
[延迟预算]{.kicker}

跟随 $S$ 字节从一个节点的 GPU 到另一个节点的 GPU。一条链路的线 $\alpha + S / \beta$，其中 $\alpha$ 被拆开：

| 项 | 大小 | 决定 |
|---|---|---|
| 两端的软件和网卡 | 固定 | 小消息 |
| 路径上的交换机 | 每跳固定 | 小消息 |
| 线缆 | 每米 5 ns：30 m 为 150 ns | 什么也不决定 |
| 字节，$S / \beta$ | 25 GB/s 上每 MiB 42 µs | 梯度 |
:::

::: {.slide title="由相同交换机建成的胖树"}
[拓扑]{.kicker}

- 基数 $r$ 的叶在 $r_\downarrow$ 个端口上持有端点，并用它 $r_\uparrow$ 条上行链路之一到达每一座脊。
- 有 $r_\uparrow$ 座脊，一座脊的 $r$ 个端口允许 $r$ 片叶：$r\, r_\downarrow$ 个端点。
- $r_\uparrow = r_\downarrow = r/2$ 时没有叶是瓶颈：$3r/2$ 座交换机上 $r^2/2$ 个端点。基数 64 给出 96 座交换机上 2,048 个端点，任何两个至多相隔三座交换机。
- 第三层到达 $5r^2/4$ 座交换机上 $r^3/4$ 个端点。

::: {.d2l-note .rule}
超额订阅 $o = r_\downarrow / r_\uparrow$ 把更多端点放到一座交换机上。当整片叶向其他叶发送时，每一个端点得到 $\beta / o$。叶内部的流量保持 $\beta$。
:::
:::

::: {.slide title="导轨：每一个节点的网卡 i 在叶 i 上"}
[训练集群]{.kicker}

一个节点有八张网卡，它们不共享一片叶。一组节点共享八片叶，每条*导轨*一片：

| | 叶 0 | 叶 1 | ... | 叶 7 |
|---|---|---|---|---|
| 节点 A | 网卡 0 | 网卡 1 | ... | 网卡 7 |
| 节点 B | 网卡 0 | 网卡 1 | ... | 网卡 7 |

- 组里每一个节点的 GPU 3 离每一个其他节点的 GPU 3 一座交换机。配对相同编号的集合通信不用上行链路。
- 上行链路是带宽失去的地方：靠超额订阅，以及当哈希把两条大流放到同一条上行链路上时。
- **仅导轨：** 导轨之间没有链路。GPU 3 经它自己的 GPU 5 到达另一个节点的 GPU 5：先 NVLink，然后导轨 5。
:::

::: {.slide title="计数与跨叶带宽，已核对"}
[由构造]{.kicker}

网络被建成一张图，一座交换机一座交换机。跨叶的带宽是那张图上的最大流，不是公式。

@!networks-fat-tree

::: {.d2l-note}
在 $o = 2$：端点多三分之一、交换机少十一座，跨叶带宽一半。一片叶内部的作业从不注意，因此问调度器节点在哪里。
:::
:::

::: {.slide title="一台机器能对一张网络测量什么"}
[软件下限]{.kicker}

- **没有线：** 这台机器是一个节点。它可以给一条消息在到达线之前所穿过的软件计时，那是没有线缆或交换机可以降低的代价。
- **内核：** 两个 Python 进程在环回接口上的 TCP 乒乓。
- **gloo：** PyTorch 对 CPU 张量的集合通信库；2 和 4 个秩上经环回 TCP 的全归约。
- **经套接字的 NCCL：** 它的共享内存、对等和 InfiniBand 传输被关掉。

::: {.d2l-note .warn}
这些都不是数据中心网络。测量之前把每一个秩钉到它自己的物理核上：未钉时，这台机器上 gloo 的延迟大约高一倍。
:::
:::

::: {.slide title="传输的阶梯"}
[在这台机器上测得；两行引述]{.kicker}

列 `per msg` 把每一个延迟放在一个尺度上，一条消息一个方向：一次全归约的 $\alpha$ 除以它的环步数，或往返的一半。

@!networks-floor-compare

::: {.d2l-note}
每条消息：RDMA 2.5 µs（引述），内核大约 20 µs，gloo 的一步 170 到 190 µs。RDMA 的增益是它去掉的软件，集合通信库每步可以比它的传输花费更多。
:::
:::

::: {.slide title="通信对计算：张量并行"}
[推导]{.kicker}

$\rho$ 是一块芯片花在发送上的时间除以它花在算术上的时间。在 $\rho = 0.1$，没有重叠的一步长 10%。

- **消息：** 每个词元 $d\, b_\textrm{el}$ 字节，宽度 $d$ 的一层输出。
- **发送的字节：** 每层四次环形全归约，每次每芯片 $2(t-1)/t$ 条消息。
- **算术：** 每个词元每层 $6 N_\textrm{layer}$ 次 FLOP，每芯片其中的 $1/t$，以达到的速率 $P_\textrm{eff}$。

$$\rho_\textrm{tp} = \frac{4}{3}\,(t-1)\,\frac{d\, b_\textrm{el}}{N_\textrm{layer}}\, R_\textrm{link}, \qquad R_\textrm{link} = \frac{P_\textrm{eff}}{\beta}$$

::: {.d2l-note .rule}
词元消掉：没有批量大小使张量并行更便宜。$R_\textrm{link}$ 是链路代替内存的脊点：链路搬动一个字节时芯片本可以做的 FLOP。
:::
:::

::: {.slide title="最小情形：八张 A100 上的 Qwen3-8B"}
[数字]{.kicker}

经 NVLink，芯片发送的时间是它们计算的六分之一。跨过网卡，它们会为每秒算术等待两秒。

| 量 | 值 |
|---|---|
| 宽度 $d$ 和每元素字节 | 4,096 和 2（bf16） |
| 一层的矩阵参数，$N_\textrm{layer}$ | 1.93 亿 |
| 达到的速率 $P_\textrm{eff}$ | 312 TFLOP/s 峰值的 0.4（假定的 MFU） |
| NVLink 每个方向 | 300 GB/s，因此 $R_\textrm{link} = 416$ FLOP/字节 |
| NVLink 上 $t = 8$ 的 $\rho_\textrm{tp}$ | 0.16 |
| 跨过网卡的同样情形，慢 12 倍 | 2.0 |

::: {.d2l-note}
计数丢掉延迟。在训练里一条消息是兆字节（一条序列：32 MiB），字节决定。在解码里它是千字节，软件下限决定。
:::
:::

::: {.slide title="四条轴，四个比"}
[什么除字节]{.kicker}

只有数据并行随更大批量变得更便宜。每一个比是这个因子乘以 $R_\textrm{link}$：

| 轴 | 交换 | 对照 | 因子 |
|---|---|---|---|
| 张量，度数 $t$ | 每层 4 次激活的全归约 | 一层的 FLOP | $\frac{4}{3}(t-1)\, d\, b_\textrm{el} / N_\textrm{layer}$ |
| 专家，度数 $e$ | 每层 4 次激活的全到全 | 专家的 FLOP | $2 b_\textrm{el} (1 - 1/e) / (9 d_\textrm{ff})$ |
| 流水线，$p$ 个阶段 | 激活向前，梯度向后 | 一个阶段的 FLOP | $d\, b_\textrm{el} / (3 N_\textrm{stage})$ |
| 数据，$k$ 个副本 | 梯度，每步一次 | 一步的全部词元 | $b_g (k-1) / (3 k\, n_\textrm{tok})$ |
:::

::: {.slide title="三条链路上的比"}
[一张 A100 后面的 Qwen3-8B 和 Qwen3-30B-A3B]{.kicker}

@!networks-axis-ratios

::: {.d2l-note}
两类轴：NVLink 上靠近 0.2（度数 8 的张量、专家），以及低于千分之一（流水线、数据）。跨过网卡，即使两路张量并行也花费 0.28。
:::
:::

::: {.slide title="布局计算器"}
[规则与假定]{.kicker}

- **布局：** 度数 $(t, e, p, k)$：张量组在专家组内部，专家组在流水线内部。专家组计入 $k$ 个副本，因此一项作业持有 $t\,p\,k$ 块芯片。
- **落地：** 若一条轴所跨越的芯片装进一个域，它用纵向扩展链路，否则用横向扩展网络。
- **适合：** $\rho\,(1 - f) \le \epsilon = 0.15$，重叠 $f$ 对张量为 0，对专家为 0.5，对流水线和数据并行为 0.9。
- **放置：** 适合的最大二的幂张量或专家度数，四个阶段，数据并行覆盖 1,024 块芯片的其余部分。
- **内存：** 每个参数训练状态的 16 字节，分到张量、流水线和专家轴上。

::: {.d2l-note .warn}
阈值、重叠和 MFU 0.4（达到的峰值速率份额）是假定，不是测量。
:::
:::

::: {.slide title="五个系统上的判决"}
[算出]{.kicker}

一个单元格列出纵向扩展链路（`up`）和横向扩展网络（`out`）上的轴及其度数。`GB` 是每块芯片的训练状态。

@!networks-layout-fit[out=1]

::: {.d2l-note}
张量并行以适合的度数落在域内部：A100 节点上 4，更快的 B200 后面 2。括号里，超过 $\epsilon$：混合专家的数据并行，每个副本四条序列。`ep8 pp4 dp256` 是 1,024 块芯片：专家组计入副本。
:::
:::

::: {.slide title="更快的芯片让它的链路看起来更慢"}
[每一条轴在它链路的脊上]{.kicker}

::: {.cols .vc}
::: {.col}
- 每一个点是一个布局的一条轴：横向是它链路的脊，向上是重叠之后的比。
- 张量点和专家点落在 $\epsilon$ 以下三倍因子以内，凡是下一个度数被试过并且失败的地方。流水线落在下面很远。
- 对固定的布局，一个比与脊成正比，因此更快的芯片把它的点向右并向上移动。
:::

::: {.col .fig}
@!networks-layout-fit[out=2]
:::
:::
:::

::: {.slide title="阈值是一种选择"}
[敏感性]{.kicker}

同样的布局，对照更严和更松的阈值来读：

@!networks-epsilon

::: {.d2l-note}
全部五个张量和专家放置在 $\epsilon = 0.05$ 落下，没有一项流水线判决移动。0.3 处的改变是重叠规则越界：0.21 是 2.1 的比的十分之一。单元格不能放松一次拒绝。三次靠近，在 0.3 会通过：A100 节点上张量度数 8（0.16），NVL72 上专家度数 2（0.16），TPU pod 上张量度数 2（大约 0.25）。
:::
:::

::: {.slide title="实践反驳的两项判决"}
[假定失败的地方]{.kicker}

这些比是计数，站得住。一项判决只和为它假定的重叠和链路速率一样好。

| 判决 | 实践 | 出错的假定 |
|---|---|---|
| TPU pod 上没有张量并行 | PaLM：pod 内部权重矩阵拆成 12 路 | 环面一条轴的链路；重叠 0，而编译器把集合通信与它的矩阵乘积重叠 |
| NVL72 上没有专家并行 | DeepSeek-V3：专家跨 8 个节点，比靠近 1，被它的调度藏起来 | 重叠 0.5；判决在额定速度的十分之一上翻转 |

::: {.d2l-note .rule}
只有远大于一的比才无法挽救：发送两秒、计算一秒的芯片，不能在少于两秒里完成它的步。
:::
:::

::: {.slide title="跨数据中心的训练"}
[跨域扩展]{.kicker}

- **DiLoCo：** 每个站点独自走 $H$ 步，然后各站点交换它们的参数移动了多远，外层优化器应用平均。
- **Streaming DiLoCo：** 参数的各部分依次，与随后的内层步重叠。
- **若线在 $H$ 步的时间里承载 $N b_g$ 字节，则隐藏。**

@!networks-diloco

::: {.d2l-note}
大约是一张 200 Gb/s 端口的三百分之一，对两秒的步（假定）；每一步一次交换会需要 66 Gb/s。带宽不是障碍。100 步独自训练是否同样好，是优化的问题。
:::
:::

::: {.slide title="待定：两个 A100 节点之间的 RDMA"}
[待检验的预测]{.kicker}

尚未运行。两个各八张 A100 的节点、每张 GPU 一张 RDMA 网卡，裁定两行：每一条导轨依次上 2 字节到 8 MiB 的 RDMA 写。在那之前，25 GB/s 和一次往返的 5 µs 是引述。

| 量 | 预测 | 什么会反驳它 |
|---|---|---|
| 一条导轨的带宽 | 端口的 20% 以内：至少 20 GB/s | 远更少，在网卡配置和邻居被排除之后 |
| 一次小 RDMA 写的延迟，单向 | 比内核的 20 µs 低一个数量级，靠近 2.5 µs | 几十微秒：内核仍在路径上 |

::: {.d2l-note}
八条导轨同时是否交出一条导轨的八倍，这个测试不能说。同样的节点用全部导轨上和一条导轨上的一次全归约回答它。
:::
:::

::: {.slide title="核对：脊、树与线"}
[核对]{.kicker}

1. 一块芯片在每个方向 250 GB/s 的链路后面达到 500 TFLOP/s。链路的脊是多少，Qwen3-8B 在 $t = 2$ 的 $\rho_\textrm{tp}$ 是多少？
2. 交换机有 32 个端口。没有超额订阅的两层胖树连接多少个端点，在多少座交换机上？
3. 一条线承载 1 Gb/s。两个站点可以多频繁地交换有 100 亿参数的模型的一份 bf16 拷贝，而不等这条线？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** (1) 2,000 FLOP/字节；
$\frac{4}{3} \cdot 1 \cdot \frac{8{,}192}{1.93 \cdot 10^{8}} \cdot 2{,}000 \approx 0.11$。
(2) $32^2 / 2 = 512$ 个端点，在 $48$ 座交换机上。
(3) 20 GB 是 160 Gb：每 160 s。
:::
:::
:::

::: {.slide title="小结：两张网络与四条轴"}
[要点]{.kicker}

| 问题 | 回答 | 数字 |
|---|---|---|
| 什么描述一个域？ | 芯片、每芯片每方向的速率、内存 | A100 节点：8 块芯片、300 GB/s、0.32 TB |
| 出去的路慢多少？ | 每张 GPU 一张网卡 | 6 到 18 倍；A100 节点上 12 |
| 胖树有多大？ | 两层 $r^2/2$ 个端点，跨叶 $\beta / o$ | 基数 64 时 2,048 个端点 |
| 软件花费什么？ | 延迟下面的一个底 | 每条消息：内核 20 µs，gloo 至多 190 µs，RDMA 2.5 µs（引述） |
| 哪些轴留在域内部？ | 张量并行和专家并行 | NVLink 上 0.16 和 0.21；跨过网卡 2.0 和 2.5 |
| 哪些轴可以跨越？ | 流水线并行和数据并行 | NVLink 上低于 0.001，跨过网卡低于 0.01 |
| 什么移动边界？ | 阈值、重叠、MFU 和芯片的速度 | A100 节点上度数 4，B200 后面 2 |
:::
