# 大规模集合通信（Collective Communication at Scale）
:label:`sec_lm_collectives`

每当我们的四张 GPU 交换梯度（gradient），我们就调用一个函数 `all_reduce`，并想象它背后只有一种算法（algorithm），即 :numref:`subsec_mg-ring` 的环。在 :numref:`sec_lm_server_paths` 里我们又进一步，用两个拟合出来的数概括整次调用：一个延迟（latency）和一个带宽（bandwidth），小消息的固定时间，大消息的速率。这两个数对我们很有用。一次好的拟合容易让人忘记：有人决定了被拟合的是什么。

那个“有人”就是库。NCCL 在 GPU 上执行 PyTorch 的全归约（all-reduce），它为这项运算知道若干种算法，也知道把一块字节从一张 GPU 交给下一张的若干种办法。它对每一次调用重新选择，依据是消息的尺寸和机器的布线。邮政服务对一张明信片和一个集装箱区别对待，理由相同：派得最快的，很少是每小时搬得最多的。我们从未看见这次选择，因为它总是替我们做好了。库有哪些备选，它选得好吗？在四张 GPU 上，答案几乎无关紧要。在一千张上，正如我们将要计算的，这个选择决定一次小的全归约要花不到一毫秒还是二十毫秒，而一个训练步可能为每一层发出这样一次调用。

我们不需要集群就能看见这个问题是真实的。两个观察来自*这台机器*（the box），本章这样称呼构建本书的那台机器：一台 PCIe 服务器里的四张 RTX 4090 卡（:numref:`fig_pcie_topology`）。下一个单元格从一次记录运行里印出它们，本节稍后会拆开那次运行。

```{.python .input #collectives-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #collectives-extras}
%%tab pytorch
import collections
import heapq
import itertools
import pandas as pd
from torch import distributed as dist
```

```{.python .input #collectives-opening}
%%tab pytorch
n = torch.cuda.device_count()  # sizes the live checks below
ab = d2l.box_alpha_beta()  # sec_lm_server_paths' all-reduce on all cards
d2l.coll_symptoms(d2l.hw_box_log('box-coll'), ab)
```

第一行关于一条 128 KiB 的消息。NCCL 自行其是时，用我们写成 Ring/LL 的组合跑它，需要 99 µs。被强制使用另一种组合 Ring/Simple 时，它需要 82。（LL 代表低延迟（low latency）；两种协议我们都在下面遇见。）第二行按 :numref:`subsec_lm_hw_box_collectives` 的约定，给出 Ring/Simple 的两个总线带宽（bus bandwidth），在那种约定下一次环形全归约读起来就是一条链路的速率。NCCL 做决定时假定 24 GB/s。:numref:`sec_lm_server_paths` 拟合到大消息的那条线——NCCL 对那些消息跑 Ring/Simple——是 2.4。因此库在选择，它的选择并不总是最快的，并且它根据一份错了十倍的机器描述来决定。那次选择是否真的是更慢的那一个，需要比一对计时更多的小心，正如我们将会看见。无论如何，问题仍然成立。

我们的工具是一次计数。一次集合通信（collective）的时间，是步数乘以一步的延迟，加上它最忙的链路必须承载的字节，除以那条链路的速率。一种*算法*固定步数和字节。一种*协议*（protocol），即一张 GPU 得知另一张的字节已经到达的约定，固定一步的延迟，并拿走速率的一份。库保存两者的一张表，并挑出预测时间最小的那一对。我们对四种算法数步数和字节，看协议以及一次集合通信在一张 GPU 上占用什么，然后在这台机器上检验 NCCL 的选择。:numref:`sec_lm_networks` 为一个以链路速率运行的环，计算了它的通信对计算的比值。这里我们弄清一个库实际跑的是什么。

## 算法（Algorithms）
:label:`subsec_lm_hw_coll_algos`

要比较算法，我们需要几个字母。一个*秩*（rank）是集合通信的一个参与者，对我们来说是一张 GPU 连同驱动它的进程。我们用 $G$ 表示秩的数目。它就是 :numref:`sec_lm_server_paths` 的 $k$，改名是因为集群还需要另外两个计数：$n$ 个*节点*（node），集群这样称呼它的服务器，每个节点 $g$ 张 GPU，于是 $G = ng$。和以前一样，每一个秩贡献一条 $S$ 字节的消息，一条链路每个方向每秒承载 $\beta$ 字节。延迟 $\alpha$ 需要一句小心。从这里起，它是从一个秩到下一个秩的单步延迟。一次拟合为一整次调用报告的延迟，正如 :numref:`sec_lm_server_paths` 所做的，对算法的每一步各含一个这样的 $\alpha$。

方法对每一种算法都相同。我们数必须前后相接的步，因为每一步花费一个 $\alpha$。我们也数最忙的秩所发送的字节，因为它们全部经过一条速率 $\beta$ 的链路。本小节其余部分就是这次计数，做四遍。

我们在 :numref:`subsec_mg-ring` 数过环，并在 :numref:`subsec_lm_hw_box_collectives` 带上延迟数过它。它跑一次归约散射（reduce-scatter）和一次全收集（all-gather），各 $G - 1$ 步，每一步每一个秩把 $S/G$ 字节传给它的邻居。因此

$$
T_\textrm{ring} = 2(G-1)\Bigl(\alpha + \frac{S}{G\beta}\Bigr)
= 2(G-1)\,\alpha + \frac{2(G-1)}{G}\,\frac{S}{\beta}.
$$
:eqlabel:`eq_lm_hw_ring_time`

当 GPU 自己做加法时，第二项已经小到不能再小 :cite:`Patarasuk.Yuan.2009`：无论有多少秩，没有一个秩发送多于 $2S$ 字节。第一项才是麻烦。在四张 GPU 上，环有六步。在 1,024 张 GPU 上它有 2,046 步，每步 10 µs 时，无论消息多大，最初的 20 ms 都会过去。

一棵树的步更少。把秩排成一棵二叉树。叶把它的数据送给它的父节点，每一个父节点把收到的加到自己的数据上并把结果向上送，根最后持有和，和再沿同样的边向下走。若一片叶离根 $d$ 跳，往返要 $2d$ 步，而 $d$ 大约是 $\log_2 G$：1,024 个秩要 20 步，环那里是 2,046。字节是另一回事。若每一个秩在发送任何东西之前都等一整条消息，每一跳承载全部 $S$ 字节，一跳接一跳，传输要 $2d\,S/\beta$。这就是 :numref:`subsec_lm_hw_box_collectives` 的树。两处改进把它修好 :cite:`Sanders.Speck.Traff.2009`，NCCL 从它的 2.4 版起两者都用过。

第一处是*流水线*（pipelining）。消息被切成小块，一个秩一旦加完一块就转发它。树的所有层于是同时在工作，传输的长度就是最忙的秩所需要的，无论深度如何。哪一个秩最忙？有两个孩子的秩。上行时它从每个孩子接收 $S$ 字节，并向它的父节点发送 $S$。下行时它接收 $S$，并向每个孩子发送 $S$。这使它链路的每个方向有 $3S$ 字节。一片叶发送 $S$ 并接收 $S$。二叉树大约一半的秩是叶，它们的链路有三分之二的时间闲着。

第二处改进让闲着的链路工作。建第二棵树，角色对调，使第一棵树的每一片叶成为第二棵的内部秩，并把消息的一半经每一棵送出。一个秩于是作为一棵树的内部秩搬动 $\tfrac{3}{2}S$ 字节，作为另一棵的叶搬动 $\tfrac{1}{2}S$，每个方向 $2S$，并且

$$
T_\textrm{tree} = 2d\,\alpha + \frac{2S}{\beta}.
$$
:eqlabel:`eq_lm_hw_tree_time`

这就是*双二叉树*（double binary tree）。比较两个公式。按字节，树比环稍差，差因子 $G/(G-1)$。在延迟上它好因子 $(G-1)/d$，而那个因子很大。

NCCL 的树有一个细节对 $d$ 要紧。在一个节点内部 NCCL 不分叉。一个节点的 $g$ 张 GPU 形成一条链，只有链的两端被接到跨节点的二叉树里。一片叶于是离根 $d = (g - 1) + \lceil \log_2 n \rceil$ 跳。`tree_allreduce_time` 以这种方式计算 $d$，节点内部的跳用一个延迟，节点之间的跳用另一个。

<!-- Figure slot: fig_lm_hw_ring_tree: a ring of 8 ranks next to NCCL's two
binary trees on 8 ranks; each tree carries one half of the message, and
every rank is a leaf in one tree and an inner rank in the other. -->

```{.python .input #collectives-closed-forms-def}
%%tab pytorch
def ring_allreduce_time(S, G, alpha, beta):  #@save
    """Seconds of a ring all-reduce of S bytes on G ranks: 2 (G - 1)
    steps, each sending S / G bytes over a link of beta bytes/s and paying
    alpha seconds of latency."""
    return 2 * (G - 1) * (alpha + S / (G * beta))

def tree_allreduce_time(S, n, g, a_in, a_out, beta, pipelined=True):  #@save
    """Seconds of a double-binary-tree all-reduce of S bytes across n
    nodes whose g GPUs form a chain: a leaf is g - 1 hops (latency a_in)
    plus ceil(log2 n) hops (a_out) from its root, paid up and down.
    Pipelined in small chunks, every rank sends 2 S bytes in all;
    unpipelined (one tree), every hop carries the whole message."""
    up = math.ceil(math.log2(n))
    latency = (g - 1) * a_in + up * a_out
    if pipelined:
        return 2 * latency + 2 * S / beta
    return 2 * (latency + (g - 1 + up) * S / beta)
```

### 环对树（Ring against Tree）
:label:`subsec_lm_hw_ring_tree`

两者之中哪一个更快，取决于消息的尺寸，我们可以说出它们在哪里换位。从 :eqref:`eq_lm_hw_ring_time` 减去 :eqref:`eq_lm_hw_tree_time`：

$$
T_\textrm{ring} - T_\textrm{tree}
= 2\alpha\,(G - 1 - d) - \frac{2S}{G\beta}.
$$

树节省 $2(G - 1 - d)$ 步，环节省字节的 $G$ 分之一。差在

$$
S^* = G\,\alpha\beta\,(G - 1 - d),
$$
:eqlabel:`eq_lm_hw_ring_tree`

处消失，并且对每一条小于 $S^*$ 的消息，树是更快的算法。把三个因子逐个读一遍是有教益的。乘积 $\alpha\beta$ 是 :numref:`subsec_lm_hw_measure_links` 的半带宽尺寸，即一条消息在链路上所花时间等于一步延迟的那个尺寸。因子 $G - 1 - d$ 数节省的步。因子 $G$ 出现，是因为环只节省字节的 $G$ 分之一，因此一条消息必须大 $G$ 倍，这份节省才抵得上多出来的步。三个因子合起来大约按 $G^2$ 增长：规模加倍的集群，其交叉点在四倍的消息处。

让我们为 16 个秩、后面是 200 Gb/s 的网卡（NIC）代入数字，即 $\beta = 25$ GB/s，以及 $\alpha = 10$ µs，于是 $\alpha\beta$ 是 250 kB。若每一个秩坐在自己的节点里，树是二叉的，$d = 4$，并且 $S^* = 16 \times 250\ \textrm{kB} \times 11 = 44$ MB。在两个各八张 GPU 的节点上，NCCL 的树有 $d = 7 + 1 = 8$，$S^*$ 落到 $16 \times 250\ \textrm{kB} \times 7 = 28$ MB。两种情形里，我们给每一跳同样的速率和同样的延迟，节点内部和节点之间都一样。对速率这几乎无害，因为两种算法都必须等它们最慢的跳，也就是网卡。对延迟这是一种理想化，练习会回到它。单元格计算两个尺寸，并断言两个时间函数在那里一致。

```{.python .input #collectives-closed-forms}
%%tab pytorch
G, alpha, beta = 16, 10e-6, 25e9  # ranks, s, bytes/s (a 200 Gb/s NIC)
for n_nodes, g in ((16, 1), (2, 8)):  # one rank per node; two nodes of 8
    d = (g - 1) + math.ceil(math.log2(n_nodes))  # hops, leaf to root
    S_star = G * alpha * beta * (G - 1 - d)  # D1
    t = ring_allreduce_time(S_star, G, alpha, beta)
    assert math.isclose(
        t, tree_allreduce_time(S_star, n_nodes, g, alpha, alpha, beta))
    print(f'{n_nodes} x {g}: d = {d}, S* = {S_star / 1e6:.0f} MB (ring = '
          f'tree = {t * 1e3:.2f} ms there)')
```

在 16 个秩上，两种算法在几十兆字节处换位，那里无论哪一种都要两到四毫秒。低于那个尺寸树更快，高于它环更快。因为 $S^*$ 随秩数的平方增长，随着集群变大，环的领地迅速缩小（练习 :exref:`ex_lm_hw_coll-crossover`）。对 1,024 个秩、节点各八张，同样的计数给出 $d = 14$ 以及大约 260 GB 的 $S^*$，而一个训练步几乎没有一次调用发送那么大的消息。正是为这样的集群，NCCL 才获得了它的树。环是给少数秩和大消息的算法。

### 层次归约与网内归约（Hierarchical and In-Network Reduction）
:label:`subsec_lm_hw_coll_hier`

两个公式都只含一个 $\beta$。一个集群有两个（:numref:`sec_lm_networks`）：节点内部的链路，有 NVLink 的地方就是它，以及节点之间的网卡，慢一个数量级。环拿两种链路怎么办？环是一支车队。每一步所有秩同时把一段传给邻居，最慢的那个做完时这一步才结束。在穿过两个各八张 GPU 的节点的环里，十六条边里有十四条留在一个节点内部，两条从一个节点跨到另一个。这两条为全部十六条定步调，快链路在等。

*层次全归约*（hierarchical all-reduce）避开这一点：环一步做完的事，它分三个阶段做。首先，每个节点的 GPU 在它们自己之间、经快链路跑一次归约散射。之后，一个节点的 GPU $i$ 持有该节点对消息第 $i$ 片的和，那是 $S/g$ 字节。其次，所有节点里编号为 $i$ 的 GPU 彼此全归约它们的片。在为训练而建的服务器上，每一张 GPU 有自己的网卡，每个节点的网卡 $i$ 接到同样的交换机上，这些交换机合起来称为*导轨* $i$（rail）（:numref:`subsec_lm_hw_fat_tree`）。因此第二阶段的 $g$ 次全归约并排运行，每一次在自己的导轨上。第三，每个节点内部的一次全收集把完成的片分发出去。若中间阶段是跨 $n$ 个节点的环，三个阶段要

$$
T_\textrm{hier} =
2(g-1)\Bigl(\alpha_\textrm{in} + \frac{S}{g\,\beta_\textrm{in}}\Bigr)
+ 2(n-1)\Bigl(\alpha_\textrm{out} + \frac{S}{g\,n\,\beta_\textrm{out}}\Bigr),
$$
:eqlabel:`eq_lm_hw_hier_time`

节点内部的链路有一个延迟和一个速率，网卡有另一对。慢网络现在每张网卡承载 $S/g$ 的消息，而环把整条消息的段推过单独一张。每个节点在发送之前先加起来。

增益有多大？取最抬举这个想法的情形：没有延迟，并且节点内部的链路快到第一项消失。经一张网卡离开每个节点的环要 $2(G-1)S/(G\beta_\textrm{out})$，两个时间的比是

$$
\frac{T_\textrm{ring}}{T_\textrm{hier}}
= \frac{2(G-1)/G}{2(n-1)/(g\,n)} = \frac{G-1}{n-1}.
$$

对两个各八张的节点这是 15，随着节点数增长它落到 $g$。里面乘了两个效应。一个节点的 $g$ 张网卡并行工作，这解释因子 $g$。并且越过的字节更少，因为一个节点把它的和只送一次，而环把部分和来回传。在两个节点上，八张网卡合起来每个方向承载 $S$ 字节，对照环的那一张网卡上的 $\tfrac{15}{8}S$。若一个节点只有一张网卡，它的 $g$ 片必须排队等它，第一个效应就丢了。`hier_allreduce_time` 为这种情形有一个参数 `rails`。

一个公平的反对：环难道不能也用全部八张网卡吗？能。一个库可以并排跑环的 $g$ 份拷贝，每一份在消息的 $g$ 分之一上，并且每一份用秩的另一种次序，使每一份经自己的网卡在节点之间越过。NCCL 就是这样做的，我们在下面以通道（channel）这个名字遇见这些拷贝。第一个效应于是也属于环。层次全归约保住的是第二个效应，我们两个节点的 $\tfrac{15}{8}$，它随节点增加趋于 1，以及它更少的步数。比 $(G-1)/(n-1)$ 是相对一个被限制为每节点一张网卡的环的增益，仅此而已。

最后一种算法改了规则。只要只有 GPU 能相加，环的带宽项就是最优的。会相加的交换机做得更好。每一张 GPU 把它的 $S$ 字节向交换机送一次，交换机在流经过时把它们加起来并返回和，整个运算要

$$
T_\textrm{net} = \alpha + \frac{S}{\beta}.
$$

InfiniBand 交换机以 SHARP 这个名字提供这一点 :cite:`Graham.Bureddy.Lui.ea.2016`，NVSwitch 的近几代在一台服务器或一个机架内部提供它，NCCL 在那里把这种算法称为 NVLS。一张 GPU 链路上的字节从 $2(G-1)S/G$ 落到 $S$，几乎减半。这对基准有一个有趣的后果。总线带宽把 $S/t$ 乘以 $2(G-1)/G$，使环读起来就是它链路的速率（:numref:`subsec_lm_hw_box_collectives`）。把同样的因子用到网内归约上，会报告几乎两倍于链路的速率。这样一个数字没有错，错的只是相信它在测量一条链路。

```{.python .input #collectives-hier-forms-def}
%%tab pytorch
def hier_allreduce_time(S, n, g, a_in, b_in, a_out, b_out, rails=1):  #@save
    """Seconds of a hierarchical all-reduce on n nodes of g GPUs:
    reduce-scatter in the node, a ring all-reduce of each GPU's shard of
    S / g across the nodes, all-gather in the node. The g shards leave a
    node on its `rails` NICs (rails = g: one per GPU), each at b_out
    min(rails, g) / g."""
    intra = 2 * (g - 1) * (a_in + S / (g * b_in))  # both intra stages
    b_shard = b_out * min(rails, g) / g
    return intra + ring_allreduce_time(S / g, n, a_out, b_shard)

def sharp_allreduce_time(S, alpha, beta):  #@save
    """Seconds of an in-network all-reduce (SHARP, NVLS): each GPU sends S
    once to the switches and receives the reduced S once."""
    return alpha + S / beta
```

下一个单元格为两个各八张 GPU 的节点上一次 1 GB 的全归约，求三个公式的值。网卡和延迟是上一个例子的。节点内部我们假定 NVLink 3 每个方向 300 GB/s，从 :numref:`sec_lm_server_paths` 的链路表引述。下面所有数字都是算出的，没有一个是测得的。

```{.python .input #collectives-hier-forms}
%%tab pytorch
n_nodes, g, S = 2, 8, 1e9  # two nodes of eight GPUs, one 1 GB all-reduce
b_in = d2l.links_table(show=False).loc['NVLink 3 (A100 SXM)',
                                       'gbs_per_dir'] * 1e9
flat = ring_allreduce_time(S, n_nodes * g, alpha, beta)  # through one NIC
hier = {rails: hier_allreduce_time(S, n_nodes, g, alpha, b_in, alpha, beta,
                                   rails) for rails in (g, 1)}
print(f'1 GB on {n_nodes} x {g}: flat ring through one NIC per node '
      f'{flat * 1e3:.0f} ms')
print(f'hierarchical: {hier[g] * 1e3:.0f} ms on {g} NICs per node '
      f'({flat / hier[g]:.1f}x), {hier[1] * 1e3:.0f} ms on one '
      f'({flat / hier[1]:.1f}x)')
limit = {n: ring_allreduce_time(S, n * g, 0, beta) / hier_allreduce_time(
    S, n, g, 0, math.inf, 0, beta, rails=g) for n in (2, 8, 64)}
print(f"alpha = 0, b_in = inf, on {', '.join(map(str, limit))} nodes: "
      + ', '.join(f'{x:.1f}x' for x in limit.values()) + f' (g = {g})')
t_net = sharp_allreduce_time(S, alpha, beta)
busbw = d2l.nccl_busbw_factor('all_reduce', n_nodes * g) * S / t_net
print(f'in-network: {t_net * 1e3:.0f} ms (flat ring {flat * 1e3:.0f} ms), '
      f'busbw {busbw / 1e9:.0f} GB/s on {beta / 1e9:.0f} GB/s links')
```

经每节点一张网卡的环需要 75 ms。层次全归约在每一张 GPU 有自己的网卡时需要 11 ms，少 6.8 倍，在节点只有一张时需要 46 ms，少 1.6 倍。6.8 达不到理想的 15，因为节点内部的阶段不是瞬时的：它们大约占 11 ms 的一半。单元格还为 2、8 和 64 个节点印出理想比 $(G-1)/(n-1)$，从 15 走向 $g = 8$。至于我们反对意见里的八份拷贝、每张网卡一份的环？单元格没有印它。按同样的计数它大约需要 10 ms，不多于层次全归约。在两个节点上，层次全归约在网卡上省下的，又在节点内部的阶段里丢掉。

网内归约要 40 ms，在 25 的链路上总线带宽为 47 GB/s。再看一次那 40 ms。它几乎是层次全归约 11 ms 的四倍。需要特殊交换机的算法，输给了不需要任何特殊交换机的算法吗？在这次比较里它输了，理由是有教益的。我们的公式让每一张 GPU 把它的整条消息推过它的网卡。会相加的交换机把一张网卡上的字节减半。先在节点内部相加，把它们除以 $g$。因此集群两者都做：一个节点的 GPU 先加，交换机再加节点送出的东西。NCCL 为 SHARP 准备的算法，它称为 CollNet，就是这样工作的。

还剩一种集合通信，专家并行（expert parallelism）的全到全（all-to-all）（:numref:`subsec_lm_hw_bisection`），在节点之间它以一种别扭的方式遇见导轨。一张 GPU 所发送的 $g/G$ 留在它自己的节点里。其余经它的网卡离开。但是一个节点的 GPU $i$ 和另一个节点的 GPU $j$ 接到不同的导轨上，因此它们之间的消息必须在某处换导轨。它可以在网络的上层换，那里导轨相遇。从 2.12 版起，NCCL 偏好 :numref:`subsec_lm_hw_fat_tree` 为仅导轨网络所描述的那条路，并称它为 PXN：发送者先经 NVLink 把字节交给它自己节点的 GPU $j$，那张 GPU 的网卡在正确的导轨上，消息于是留在一条导轨上。绕道邻居是更短的路。无论走哪条路，一张网卡每个方向承载 $(1 - g/G)\,S$ 字节，在大集群上这几乎是整条消息，`d2l.a2a_inter_node_time` 把这个计数变成时间。连同上面的环和层次形式，它就是 :numref:`chap_lm_parallelism` 用来计算每一条并行轴的通信时间的东西。

### 闭式的仿真（Simulation of the Closed Forms）
:label:`subsec_lm_hw_coll_sim`

公式建立在计数上，计数假定了一些事：延迟和传输只是相加，最忙的秩从不被晾着等，两棵树的块互不挡路。在让公式决定任何事之前，我们用一次仿真核对它们，那次仿真什么都不假定，并逐条搬动每一条消息。这次核对关乎我们的算术。它对任何硬件什么也不说。

仿真需要树本身。NCCL 从秩的二进制位推出它的第一棵树。在八个秩上，秩 0 是根，秩 4 是它唯一的孩子，秩 2 和 6 是秩 4 的孩子，奇数秩是叶，离根三跳。第二棵树是镜像，秩 $7 - r$ 占据秩 $r$ 的位置，于是偶数秩成为叶。对奇数个秩，第二棵树改移一个秩。`double_binary_tree` 把两棵树都作为从秩到其父节点的映射返回。

```{.python .input #collectives-trees-def}
%%tab pytorch
def double_binary_tree(G):  #@save
    """NCCL's two trees over G ranks as {rank: parent} dicts (None at the
    root). In the first, the odd ranks are leaves; the second mirrors it
    (even G) or shifts it by one (odd G), so that every leaf of one tree
    is interior in the other."""
    def tree(rank_at):  # rank_at(position) -> rank
        parent = {}
        for p in range(G):
            bit = p & -p  # the lowest set bit: p's level in the tree
            up = None if p == 0 else (p ^ bit) | (bit << 1)
            if up is not None and up >= G:
                up = p ^ bit
            parent[rank_at(p)] = None if up is None else rank_at(up)
        return parent
    second = (lambda p: G - 1 - p) if G % 2 == 0 else (lambda p: (p + 1) % G)
    return tree(lambda p: p), tree(second)
```

仿真器的规则很少。所有秩挂在一座理想交换机上。每一个秩有一个发送端口和一个接收端口，各自速率 $\beta$。一条消息占用它发送者的端口和它接收者的端口同样长的时间，即它的字节除以 $\beta$，并在 $\alpha$ 之后到达。一个端口一次服务一条消息，最低的块优先。环按公式所数的，每秩每步搬一段 $S/G$ 字节。树把消息的每一半切成块，并把每一块从叶沿两棵树之一向上送，再从根向下送回来。

```{.python .input #collectives-simulator-def}
%%tab pytorch
def sim_collective(topo, algo, S, chunks):  #@save
    """Seconds of an all-reduce of S bytes, simulated message by message.
    Every rank has a sending and a receiving port of topo['beta'] bytes/s;
    a port serves its waiting messages lowest chunk first, a message
    passes both ports at once and arrives topo['alpha'] s later. 'ring':
    2 (G - 1) steps of one S / G segment; 'tree': each half of S, cut into
    chunks, is reduced up one of the two trees and broadcast down it."""
    import heapq, itertools  # not in the d2l library preamble
    G, alpha, beta = topo['G'], topo['alpha'], topo['beta']
    Msg = collections.namedtuple('Msg', 'src dst nbytes chunk tag')
    tick, events, free, waiting = itertools.count(), [], {}, {}
    def at(t, *event):
        heapq.heappush(events, (t, next(tick), event))
    def serve(t, port):  # start the next waiting message if the port is idle
        if waiting.get(port) and free.get(port, 0.0) <= t:
            msg = heapq.heappop(waiting[port])[2]
            free[port] = t + msg.nbytes / beta
            at(free[port], 'port free', port, msg)
            if port[0] == 'out':  # cut-through: the receiver starts too
                offer(t, ('in', msg.dst), msg)
    def offer(t, port, msg):  # queue msg at port, ordered by its chunk
        heapq.heappush(waiting.setdefault(port, []),
                       (msg.chunk, next(tick), msg))
        serve(t, port)
    def send(t, *fields):  # fields: src, dst, nbytes, chunk, tag
        msg = Msg(*fields)
        offer(t, ('out', msg.src), msg)
    trees = double_binary_tree(G)
    kids = [{r: [c for c in tr if tr[c] == r] for r in tr} for tr in trees]
    def reduced(t, k, r, j):  # chunk j of tree k is summed at rank r
        for dst in kids[k][r] if trees[k][r] is None else [trees[k][r]]:
            send(t, r, dst, S / 2 / chunks, j,
                 (k, 'down' if trees[k][r] is None else 'up'))
    if algo == 'ring':
        for r in range(G):
            send(0.0, r, (r + 1) % G, S / G, 0, 0)  # tag: the step
    else:
        for j, k in itertools.product(range(chunks), range(2)):
            for r in trees[k]:
                if not kids[k][r]:  # a leaf starts chunk j up its tree
                    reduced(0.0, k, r, j)
    got, end = collections.Counter(), 0.0
    while events:
        t, _, (kind, port, msg) = heapq.heappop(events)
        if kind == 'port free':
            serve(t, port)
            if port[0] == 'in':
                end = max(end, t + alpha)
                at(t + alpha, 'arrived', None, msg)
            continue
        if algo == 'ring':  # tag: the step
            if msg.tag + 1 < 2 * (G - 1):
                send(t, msg.dst, (msg.dst + 1) % G, msg.nbytes, msg.chunk,
                     msg.tag + 1)
            continue
        k, way = msg.tag  # tree k, 'up' or 'down'
        if way == 'down':
            for c in kids[k][msg.dst]:
                send(t, msg.dst, c, msg.nbytes, msg.chunk, msg.tag)
        else:
            got[k, msg.dst, msg.chunk] += 1
            if got[k, msg.dst, msg.chunk] == len(kids[k][msg.dst]):
                reduced(t, k, msg.dst, msg.chunk)
    return end
```

两项的公式最可能在两项相等处失败，因此我们在那里以及两侧远处检验。我们取 4 到 32 个秩，每个在自己的节点里，于是树是二叉的，$d = \lceil \log_2 G \rceil$。对树，两项在*平衡尺寸*（balance size）$S_b = d\,\alpha\beta$ 处相等，这里它落在 0.5 到 1.25 MB 之间。单元格在 $0.01\,S_b$、$S_b$ 和 $100\,S_b$ 处仿真环和树，每一半 1,000 块，并列表给出仿真时间偏离公式多少个百分点。

```{.python .input #collectives-simulator}
%%tab pytorch
factors = (0.01, 1, 100)  # S / S_b: far below, at and far above balance
closed_form = {
    'ring': lambda S, G: ring_allreduce_time(S, G, alpha, beta),
    'tree': lambda S, G: tree_allreduce_time(S, G, 1, alpha, alpha, beta)}
cols = [f'{f:g} S_b (%)' for f in factors]
rows = []
for G in (4, 8, 16, 32):
    d = math.ceil(math.log2(G))  # depth of NCCL's binary tree
    S_b, topo = d * alpha * beta, d2l.sim_topology(G, alpha, beta)
    for algo, model in closed_form.items():
        rows.append([G, algo] + [100 * (sim_collective(
            topo, algo, f * S_b, chunks=1000) / model(f * S_b, G) - 1)
            for f in factors])
err = pd.DataFrame(rows, columns=['G', 'algo'] + cols)
err[cols] = err[cols].round(1) + 0.0  # + 0.0: no '-0.0' in the table
d2l.show_table(err, digits=dict.fromkeys(cols, 1), width=79)
d2l.sim_summary(err)  # claim C1, read from the table
assert (err[err.algo == 'ring'][cols].abs() < 1e-6).all().all()  # exact
assert (err[[cols[0], cols[-1]]].abs() < 1).all().all()  # C1: far from S_b
assert (err[cols] < 1).all().all()  # C1: less than 1% above the closed form
```

环与 :eqref:`eq_lm_hw_ring_time` 一致到最后一位，正如它必须的：仿真器执行的正是公式所数的那些步。树在它两项之一占主导的任何地方，一致到半个百分点以内。在平衡尺寸处它不一致。那里仿真的树比 :eqref:`eq_lm_hw_tree_time` 更快，在 4 个秩上快四分之一，在 8、16 和 32 上快 8%、12% 和 5%。它从未慢过 0.3% 以上。

我们至少可以说出时间必须落在哪两个极限之间。这些树上没有一次全归约快过两项中较大的那一项：最忙的端口有 $2S$ 字节要搬，并且某一块必须爬 $d$ 跳再下来。公式收取两项之和，仿佛在最忙的端口仍在工作时，延迟一点也不能过去。两项相等时，较大项与和相差两倍，一项占主导时几乎没有差别，这就是表的模式。仿真时间落在两个极限之间的何处，并不随秩数以任何规则的方式改变，这一部分我们没有算出来。对我们使用公式的目的，结果是令人放心的：在一项占主导处它是准确的，在中间它错在悲观一侧。块的数目也要紧，练习 :exref:`ex_lm_hw_coll-chunks` 接过它。

## 协议（Protocols）
:label:`subsec_lm_hw_protocols`

一种算法说出哪一个秩向谁发送什么。它不说出接收的秩如何得知字节已经到来，而这比听起来更不平凡。两张 GPU 经一块缓冲区通信，一张写、另一张读，写者做完时没有任何东西打断读者。读者的线程必须一直看。若它们读得太早，就把过期的字节加进和里，并且没有错误消息会说出来。协议就是告诉读者缓冲区何时可以安全读取的约定。NCCL 有三种 :cite:`Hu.Shen.Bonato.ea.2025`。

*Simple* 把数据和信号分开送。发送者写一大块，然后推进一个计数器，接收者盯着它。中间它必须确保块在计数器之前可见，靠一次内存屏障（memory fence），一条等到所有更早的写都已完成的指令。除数据以外没有别的越过链路，因此 Simple 以路径的满速率运行。屏障和块的尺寸使它成为每步延迟最高的协议。

*LL*，低延迟，把数据和信号一起送。缓冲区被分成 8 字节的行，其中 4 字节持有数据、4 字节持有一个标志，一行由单次存储写出。接收者读一行，从标志看出它是不是一直在等的那一行。LL 不需要屏障也不需要计数器，它的延迟是三种里最低的。但是越过链路的一切有一半是标志，因此 LL 至多达到速率的一半。

*LL128* 用 128 字节的行做同样的事，120 字节数据、8 字节标志。这许诺低延迟以及满速率的十六分之十五，人们可能奇怪另外两种协议为什么存在。陷阱是那一次存储。128 字节的一行必须整行、按序到达，NVLink 保证这一点，PCIe 不保证。因此 NCCL 只在 GPU 由 NVLink 相连的地方启用 LL128。:numref:`tab_lm_hw_protocols` 把三种并排放在一起。

:NCCL 的三种协议：什么越过链路，其中多少是数据，以及 NCCL 在哪里启用该协议。
:label:`tab_lm_hw_protocols`

| 协议 | 链路上的单位 | 一个单位里的数据 | 一步的延迟 | 启用处 |
|---|---|---|---|---|
| Simple | 一块，然后一个计数器 | 全部 | 最高 | 处处 |
| LL | 8 字节的一行 | 4 字节，一半 | 最低 | 处处 |
| LL128 | 128 字节的一行 | 120 字节，15/16 | 低 | 链路是 NVLink 的地方 |

因此小消息应当走 LL，大消息走 Simple，在允许的地方 LL128 夹在它们之间。此外，一步的延迟既属于协议也属于链路，因此一个 $\alpha$ 是算法与协议这一对的性质。我们把这样的一对写成 Ring/LL 或 Tree/Simple。:numref:`sec_lm_server_paths` 为每一种集合通信拟合的那一个延迟，描述的是库沿扫描碰巧选中的那些对。

一句警告是应当的。环境变量 `NCCL_PROTO` 在任何机器上强制一种协议，包括 LL128，NCCL 的文档写明，在硬件不支持的地方启用 LL128 可能损坏数据。再往下我们仍在这台机器上强制它，因为一次测量可以冒训练作业不能冒的风险。我们把它的曲线标成已禁用，并且从不把它算作一次选择。一次又快又有时出错的全归约，对谁都没有用。

<!-- Figure slot: fig_lm_hw_protocols: the bytes on the link under Simple (a
block of data, a fence, a counter), LL (8-byte lines of 4 data and 4 flag
bytes) and LL128 (128-byte lines of 120 data and 8 flag bytes). -->

## 通道与 SM（Channels and SMs）
:label:`subsec_lm_hw_channels`

到目前为止，一次集合通信是链路上的流量。在 GPU 上它是一个程序。当 PyTorch 调用 `all_reduce` 时，NCCL 在每一张 GPU 上启动一个计算核（kernel），计算核跑在 SM 上，即也跑每一次矩阵乘积的那些流式多处理器（streaming multiprocessor）（:numref:`subsec_hw-gpu`）。它的线程从张量（tensor）和入站链路的缓冲区加载数，把它们相加，并把结果存进出站链路的缓冲区。我们已经遇见过这个计算核。在这台机器上，把它经主机内存里一块共享缓冲区的复制、而不是 PCIe 链路，把 NCCL 限制在几个 GB/s（:numref:`subsec_lm_hw_box_collectives`）。

一个环或一对树不能让一条快链路忙碌，也不能利用若干张网卡。因此 NCCL 并排跑一种算法的若干份拷贝。每一份拷贝是一条*通道*。一条通道有它自己的环次序或它自己的树、它自己的消息片、它自己的缓冲区，以及 GPU 上它自己的一块线程。这些就是我们用来对照层次全归约的那些环的拷贝。更多通道每秒搬更多字节。它们也从 GPU 正在做的其他事那里拿走 SM 和内存带宽，训练期间那就是反向传播（backward pass）。我们在 :numref:`sec_multi_gpu_concise` 看见过这个效应，那里一次全归约在旁边跑时计算变慢了，这也是为什么 :numref:`chap_lm_parallelism` 不能把与计算重叠的通信当作免费。NCCL 因此对通道很节省：小消息得到很少几条，只有大消息得到全部。

有多少条通道，它们按什么次序访问秩，经哪一种传输？环境变量 `NCCL_DEBUG=INFO` 被设定时，NCCL 自己说出来。它的日志很长。`nccl_info` 在该变量被设定时跑一次短的全归约扫描，并把日志浓缩成几行。单元格在你的机器上跑，描述你的机器。下面的输出是这台机器的。

```{.python .input #collectives-debug-header}
%%tab pytorch
info = d2l.nccl_info(gpus=tuple(range(min(n, 4))))  # NCCL_DEBUG=INFO, digested
```

依次读各行。秩之间的传输是 `SHM`，主机内存里的一块共享缓冲区，正如 :numref:`sec_lm_server_paths` 所发现的。有四条通道，每一条按次序 0、1、2、3 跑它的环。第一条通道的树是链 3、2、1、0：正如我们说过的，在一个节点内部，NCCL 的树不分叉。这限制了这台机器能展示什么。$d = G - 1 = 3$ 时，树的步数与环一样多，:eqref:`eq_lm_hw_ring_tree` 给出 $S^* = 0$，环与树的交叉点不能在单个节点上出现。

然后是 NCCL 自己的机器模型，为它准备使用的每一对给出一个延迟和一个带宽。输出称它为调谐器（tuner）的模型，这个名字我们稍后解释。`nccl_info` 把带宽换算成总线带宽，好让它们与我们的拟合相比较。对照我们已知的来读这个模型。LL128 对被禁用，正如在没有 NVLink 的机器上应当如此。Ring/LL 被记为 Ring/Simple 带宽的一半，12 对 24 GB/s，以及不到它延迟的三分之一，这正是我们刚才给出的两种协议的记述。树对被记为远少于环对的带宽，LL 下 4.3 对 12 GB/s，Simple 下 16.5 对 24，延迟同一数量级。若把表走一遍，没有任何消息尺寸还让一棵树排第一。相应地，NCCL 在整次扫描里跑环：到 128 KiB 是 Ring/LL，从 512 KiB 起是 Ring/Simple。这次扫描的尺寸相差四倍，因此变化落在两者之间的某处。

## 调谐器（The Tuner）
:label:`subsec_lm_hw_tuner`

我们现在可以说出 NCCL 如何选择。进程组被创建时，NCCL 探查机器：:numref:`sec_lm_server_paths` 的 PCIe 树、NVLink 和网卡。它寻找链路最好的环和树，并从它找到的东西填进我们刚才读过的那张表，为全归约以及每一种其他集合通信。然后，在每一次调用时，它计算

$$
t = \textrm{latency} + \frac{\textrm{size}}{\textrm{bandwidth}}
$$

对每一个已启用的对，并取 $t$ 最小的那一对。NCCL 的这一部分称为*调谐器*。它的公式又是 :numref:`subsec_lm_hw_measure_links` 的那条线，这一次用来决定而不是描述。

让我们用手重做它的一次决定。公式要的是以每秒消息字节计的带宽，那是日志的总线带宽除以 $2(G-1)/G = 1.5$：Ring/LL 为 8 GB/s，Ring/Simple 为 16 GB/s。两个预测时间在

$$
S = \frac{(43 - 13)\ \mu\textrm{s}}
{1/(8\ \textrm{GB/s}) - 1/(16\ \textrm{GB/s})} = 480\ \textrm{kB},
$$

处相等，或大约 470 KiB，介于我们看见选择改变的 128 和 512 KiB 之间。

表的条目从哪里来？NCCL 启动时什么也不计时。它从描述各类链路和三种协议的常数计算每一个条目。表是机器的一个模型，我们的开篇单元格显示一个模型可以离一台机器有多远：假定 24 GB/s，交出 2.4。选择因此受损吗？

### 强制的对（Forced Pairs）
:label:`subsec_lm_hw_forced_pairs`

有一种直接的办法弄清。环境变量 `NCCL_ALGO` 和 `NCCL_PROTO` 把决定从调谐器拿走，并对所有尺寸强制一对。我们在这台机器的四张卡上，从 8 字节到 256 MiB、按二的因子跑全归约，一次按 NCCL 的选择，一次对 Ring 或 Tree 与 LL、LL128 或 Simple 的六对各自。若调谐器是对的，默认在任何地方都不慢于最好的强制对。

强制可能以计时显示不出的方式出错。NCCL 可能拒绝一对、挂起、返回错误的和，或悄悄跑另一对而不是被请求的那一对。因此每一对先在日志打开、并核对其结果的情况下跑一次，失败的对被丢掉并在输出里点名。在这台机器上六对全部通过。对两对 LL128，鉴于上面的警告，这证明得很少，图把它们画成虚线并标成 “off”。

正如本章各处，单元格展示一次记录运行，三次独立进程的中位数，并在你的机器上重复几个点作为现场核对（:numref:`subsec_lm_hw_measure`）。图显示每一个强制对的时间除以默认的时间。默认因此是 1 处的粗线，低于 1 的曲线是更快的一对。竖直虚线标出强制的 Ring/Simple 超过强制的 Ring/LL 的尺寸。

```{.python .input #collectives-forced-pairs}
%%tab pytorch
pairs = d2l.nccl_algo_proto_sweeps('box')  # every NCCL_ALGO x NCCL_PROTO
d2l.plot_algo_crossover(pairs)
units = d2l.protocol_order(pairs)  # Ring/LL at 8 B, Ring/Simple at 256 MiB
assert (units > -3).all()  # C2: neither size clearly the other way round
```

图有三个区域。左边，低于几千字节，没有强制对接近默认。它们全部要 1.3 到 1.6 倍那么久，包括 Ring/LL，正是默认在那里使用的那一对。这不应当发生：被强制的 Ring/LL 和被选中的 Ring/LL 应当是同一个程序。要么强制改变的多于这一对，要么这台机器上的小消息从一个进程到下一个取两个时间之一，而默认抽到了较短的那个。我们没有追查是哪一个，在追查之前，离开 1 的曲线不是对调谐器的判决。右边，从几十兆字节起，所有对都落在默认的十分之一以内：对这台机器上的大消息，算法和协议都不要紧。差别在中间，几千字节到几兆字节之间。那里曲线上下台阶，有一对 Tree/Simple 在接近 1 MiB 处需要默认的三倍以上。

现场核对，输出的第一行，并不令人安心。它九个点里有一个与记录运行相差 42%。这是同一配置两次运行之间的差别，并且与图左边的差距一样大。这类计时从一个会话走到下一个。因此下面每一次比较都在记录会话内部、并以该会话自己的噪声为单位来做。

另外两行检验协议让我们预期的：最小消息 LL 领先，最大消息 Simple 领先。两对之间的差距用*噪声单位*（noise unit）来量。一个单位是两对在三次进程上的中位绝对偏差里较大的那个，并且至少是较快时间的 2%。少于三个单位的差距我们称为噪声。（为了对调谐器下判决，我们将不得不把单位放大。）在 8 字节，Ring/LL 需要 36 µs，Ring/Simple 需要 38。在 256 MiB，Ring/Simple 需要 169 ms，Ring/LL 需要 174。两个差距都有预期的符号，并且都在噪声以内。在这台机器上，两种协议在图的中间有差别，在两端几乎没有。

要给这些对放上数字，我们按 :numref:`subsec_lm_hw_box_collectives` 的做法拟合每一对：从至多 64 KiB 的消息得到整次调用的延迟 $\alpha$，从 4 MiB 及以上的消息得到作为总线带宽的 $\beta$，带三次进程上的 95% 区间。两次拟合预测两对在哪里换位，方式与调谐器表的两行相同。Ring/Simple 应当在

$$
S_\times = \frac{\alpha_\textrm{Simple} - \alpha_\textrm{LL}}
{\phi\,\bigl(1/\beta_\textrm{LL} - 1/\beta_\textrm{Simple}\bigr)},
\qquad \phi = \frac{2(G-1)}{G}.
$$

处超过 Ring/LL。分子是 Simple 在每一次调用上输掉的延迟，分母是它每字节赢得的时间。单元格印出拟合、这个预测，以及虚线所标的测得交叉点。

```{.python .input #collectives-fit-pairs}
%%tab pytorch
fits = d2l.fit_pairs(pairs)
d2l.show_pair_fits(fits)
```

先看带宽。每一对，无论它的算法和协议，都落在 2.1 到 2.5 GB/s 之间。NCCL 的表给 LL 一半于 Simple 的带宽。测得时，两对环有 2.31 和 2.34 GB/s，它们的区间重叠。这又是 :numref:`sec_lm_server_paths` 的发现。那里计算核经主机内存里共享缓冲区的复制设定了默认的速率。相等的平台暗示同样的复制设定每一对的速率，并且一种协议的开销消失在它们后面。延迟也比表的更靠近。强制对有 31 到 39 µs，Ring/LL 比 Ring/Simple 领先大约 5 µs，而表许诺 30。默认的延迟低于任何强制对，这就是图左边区域的一个数字。

现在是交叉点。测得时，Ring/Simple 在 87 KiB 超过 Ring/LL。拟合预测 600 KiB，多了七倍。原因在公式里。它的分子是两个延迟之间 5 µs 的差，它的分母是两个互为倒数的带宽之间的差，而那两个带宽一致到大约百分之一。更糟的是，Ring/LL 带宽的区间 2.21 到 2.42 GB/s 包含 Ring/Simple 的，因此数据甚至不能决定分母的符号。按这些拟合，两条线可能几乎在任何地方相交，或哪里也不相交。输出的最后一行从另一侧显示同样的弱点。在 16 KiB 和 1 MiB 之间，每一次拟合偏离它自己的测量几十个百分点，Ring/LL 最多 78%，而两条拟合线彼此最多相差 11%。拟合错得比它们彼此相差的更多。

一对的拟合线是那一对的好概括：它给出它的延迟和它的平台。两条几乎相等的线之差不是任何东西的好概括。一个模型可以在扫描两端都把两对各自描述得很好，却仍然说不出一对在哪里超过另一对。两对在这台机器上何处换位，由图中间曲线的台阶裁定，而一条直线没有台阶。

我们回到那个问题：默认是对的吗？图的左边区域告诉我们检验必须怎样布置。我们把强制运行与强制运行相比较。在每一个尺寸，NCCL 在那里所选那一对的强制拷贝，遇见调谐器所启用的那些里最好的另一个强制对。噪声单位相应地增大。它现在是三个量里最大的：两个时间的中位绝对偏差、时间的 2%，以及该尺寸上的*强制代价*（cost of forcing），我们指默认与它自己选择的强制拷贝之间的差。这个名字声称的多于我们所知，因为差可能属于进程而不属于强制。作为尺子，无论哪种情形它都管用。

```{.python .input #collectives-tuner-verdict}
%%tab pytorch
regret = d2l.tuner_regret(pairs)
```

强制 NCCL 自己的选择，中位数花费 7%，在 64 字节处花费 49%，这又是图的左边区域。单位被这项代价放大之后，在 26 个尺寸里的 24 个上，没有已启用的对以多于三个噪声单位胜过 NCCL 的选择。两个例外里，输出点名差距最大的那一个，它就是我们开篇单元格的尺寸。在 128 KiB，两对都被强制时，Ring/Simple 比 Ring/LL 快 15%，大约七个噪声单位。输出的最后一行解释这次失手。NCCL 的表在 470 KiB 从 Ring/LL 换到 Ring/Simple，正如我们手算的。强制对在 87 KiB 换位。在两个尺寸之间，调谐器留在 LL，尽管 Simple 已经超过它，而 128 KiB 落在中间。

我们应当怎样评判调谐器？它是一张表，表是一个模型，对一台把每一个字节都经主机内存中转的机器，这个模型很差：它的带宽高了两到十倍。然而我们的检验能分辨的最大失手是 15%，在真正的交叉点与假定的交叉点之间的一个尺寸上。原因是一次决定需要的少于一次预测。调谐器只须给这些对排序，一张错的表只在真正的交叉点与假定的交叉点之间把它们排错。这就是拟合从另一侧教给我们的。在交叉点附近两个时间几乎相等，没有模型能可靠地给它们排序：那些把每一对都描述得很好的拟合，把交叉点放错了七倍。远离交叉点时，一次排序经得起大误差。在这台机器上还有第二个、不那么光彩的原因：这些对相差如此之小，少数错误选择也做不成多少伤害。调谐器对它表里的每一个带宽都错了，对 26 次决定里的 24 次都对了。

对实践随之而来的是什么？把选择留给 NCCL。`NCCL_ALGO` 和 `NCCL_PROTO` 是像这一次这样的实验的仪器：对所有尺寸都被强制的一对，对其中一些尺寸是错的一对，并且在这台机器上，小消息的强制运行更慢，原因我们未能追查。像我们这样的扫描，在一种情形下值得它的时间：一项作业一遍又一遍发送同一尺寸的消息，正如张量并行（tensor parallelism）对它的激活所做的，并且机器不是表为之写成的那种。扫描显示那个尺寸是否落在假定的交叉点与真正的交叉点之间。并且在你为一次慢的集合通信责怪 NCCL 之前，读它的日志。传输、通道和表说出 NCCL 对机器相信什么，错误的信念在那里比在一次计时里更容易找到。

## 用手写层次全归约（The Hierarchical All-Reduce by Hand）
:label:`subsec_lm_hw_hier_by_hand`

我们推出的那种形式的层次全归约，节点之间每一条导轨上一个环，不在 `NCCL_ALGO` 的取值里。（CollNet 在，但它需要会相加的交换机。）我们的形式可以写成十几行，因为 `torch.distributed` 把它的三个阶段作为函数提供。我们需要两种进程组：一种给一个节点的秩，`intra_group`，一种给共享一条导轨的秩，`inter_group`。`reduce_scatter_tensor` 让每一个秩留下该节点之和的它那一片，第二组上的 `all_reduce` 把片跨节点加起来，`all_gather_into_tensor` 再把消息拼回去。两组不必使用同一个库。若第二组使用 gloo，即 PyTorch 对 CPU 张量的集合通信所用的库，片经锁页主机内存里的一次复制越过。

```{.python .input #collectives-hier-code}
%%tab pytorch
def hier_allreduce(tensor, intra_group, inter_group):  #@save
    """All-reduce tensor in place over every rank in three stages:
    reduce-scatter among the ranks of intra_group, all-reduce of each
    rank's shard across inter_group, all-gather in intra_group. The groups
    may use different backends: a CUDA tensor crosses a gloo group through
    a pinned host copy. tensor.numel() must be a multiple of the size of
    intra_group."""
    from torch import distributed as dist  # not in the d2l preamble
    flat = tensor.view(-1)
    shard = flat.new_empty(flat.numel() // dist.get_world_size(intra_group))
    dist.reduce_scatter_tensor(shard, flat, group=intra_group)
    if shard.is_cuda and dist.get_backend(inter_group) == 'gloo':
        host = torch.empty(shard.shape, dtype=shard.dtype, pin_memory=True)
        host.copy_(shard)
        dist.all_reduce(host, group=inter_group)
        shard.copy_(host)
    else:
        dist.all_reduce(shard, group=inter_group)
    dist.all_gather_into_tensor(flat, shard, group=intra_group)
    return tensor
```

这台机器没有第二个节点，因此我们假装。GPU 0 和 1 形成一个“节点”，GPU 2 和 3 形成另一个，每一对在自己的主机桥后面，对内部用 NCCL。对与对之间，从 GPU 0 到 GPU 2、从 GPU 1 到 GPU 3，片经环回接口上的 gloo 旅行，那是操作系统没有卡在后面的网络路径，每张 GPU 一条“导轨”。这些就是 :numref:`subsec_lm_hw_software_floor` 计过时的那些 gloo 组，那里说过的在这里成立：这仿真一张慢网络，它不是数据中心网络。表在两个尺寸上有五行。其中两行是基线：全部四个秩上经 gloo 的平坦全归约，其中每一条链路都慢，以及经 NCCL 的平坦全归约。第三行是我们的三阶段函数。最后两行，为了定向，是对内部的一次全归约和对之间的一次，各自单独。模型列是 :eqref:`eq_lm_hw_ring_time` 和 :eqref:`eq_lm_hw_hier_time`，用 :numref:`subsec_lm_hw_box_collectives` 的 NCCL 拟合和 :numref:`subsec_lm_hw_software_floor` 的 gloo 拟合。

```{.python .input #collectives-hier-run}
%%tab pytorch
hier = d2l.hier_vs_flat('box')  # 2 x 2: NCCL pairs, gloo across them
at = hier[hier['size'] == 2**28].set_index('variant')  # 256 MiB
gain = at.us['flat gloo'] / at.us['hierarchical']
predicted = at.model_us['flat gloo'] / at.model_us['hierarchical']
if not np.isnan(predicted):  # NaN without the two earlier sections' fits
    assert abs(gain / predicted - 1) < 0.2  # C4: the closed form predicts it
```

三次调用给出正确的和。输出的最后一行把结果与所有秩输入之和相比较，和在 CPU 上算出，两者在舍入以内一致。并且在越过慢路径之前先在对内部相加，帮助的程度大约就是计数所说的：在 256 MiB，我们的函数比经 gloo 的平坦全归约快 1.4 倍，公式预测 1.6。它慢于经 NCCL 的平坦全归约。这并不意外，因为那一个从不走慢路径。

实验的两个极限应当说出来。我们的慢网络慢得方式不对。输出比较两种传输：NCCL 经主机内存的路径有 gloo 带宽的 1.7 倍，以及它延迟的三十四分之一，而一张网卡与 NVLink 的差别主要在带宽，在我们的例子里差十二倍。因此我们所计时的不是导轨的效应。并且模型严重错过一行，对之间的阶段，它要 122 ms，公式说 66。公式漏掉了我们的 gloo 阶段在 GPU 与锁页主机内存之间所做的复制。它们是否解释这个差距，我们没有测量。

### 对两个节点的预测（Predictions for Two Nodes）
:label:`subsec_lm_hw_coll_two_nodes`

本节有三件事超出这台机器。深于一条链的树需要若干节点。导轨的效应需要每一张 GPU 一张网卡。网内归约需要会归约的交换机。:numref:`subsec_lm_hw_two_nodes` 所等待的那次运行，在两个各八张 A100 GPU 的节点上，每张 GPU 一张直接读写 GPU 内存的网卡（RDMA），也将服务本节。它在 16 个秩上重复强制对，并把我们的 `hier_allreduce` 与 NCCL 的默认相比较，一次用全部网卡，一次用变量 `NCCL_IB_HCA` 把 NCCL 限制为每节点一张网卡。下面的单元格已为日志准备好，在那之前它印出一行状态。
<!-- campaign: lm-hw-cluster-nccl-v1 -->

```{.python .input #collectives-cluster-twin}
%%tab pytorch
d2l.show_pair_fits(d2l.fit_pairs(d2l.hw_campaign_log('cluster-nccl')))
```

我们现在承诺三项预测，好让那次运行可以反驳我们。

第一，强制的 Ring 和强制的 Tree 在 :eqref:`eq_lm_hw_ring_tree` 的 $S^*$ 的两倍因子以内换位，取 $G = 16$ 和 $d = 8$。公式要一步的延迟和一条链路的速率，一整次调用的拟合两者都不交出。对 $\alpha$，我们将取强制 Ring 的拟合延迟除以它的 $2(G-1) = 30$ 步，对 $\beta$ 取一条导轨的速率，:numref:`subsec_lm_hw_two_nodes` 在同一次运行里测量它。用我们例子的值，$S^*$ 是 28 MB。若节点内部的一跳比节点之间的一跳便宜得多，它升向 56 MB（练习 :exref:`ex_lm_hw_coll-crossover`）。因此 14 到 56 MB 之间的交叉点确认这次计数。完全没有交叉点，或在几百千字节处有一个，将意味着步或字节不是我们所假定的。NCCL 的日志印出它的树，那时将是该去看的地方。

第二，一个节点的八张网卡全部在用时，我们的三次调用在大尺寸上大约与 NCCL 的默认一样久。NCCL 的通道已经铺到各张网卡上，按我们的计数，八份拷贝的环那时与层次全归约一样快。留给我们可赢的很少。

第三，每节点一张网卡时，层次全归约相对平坦环的优势，从我们例子大约 7 的因子缩到小于 2。若 NCCL 在一张网卡上的默认是这样一个环，我们的函数大约以那个幅度胜过它。若不是，日志将显示默认在环的位置跑了哪一种算法。随这第三个实验附一句小心。被限制为一张网卡的节点也是一种常见事故，由 `NCCL_IB_HCA` 的错误取值或一张宕掉的网卡造成，它看起来像一张慢网络。在你相信一个慢结果之前，读日志的传输行。

在那次运行存在之前，环与树的交叉点和导轨的效应仍然是计数。有了跨节点的集合通信，我们到达本章必须计时的最后一项运算，并且像它之前的每一项运算一样，我们以秒测量它。电和硬件用别的单位付钱。:numref:`sec_lm_energy_cost` 把秒换算成焦耳和钱。

## 小结

一次集合通信的时间，是它顺序步的数目乘以一步的延迟，加上它最忙链路上的字节除以那条链路的速率。环发送最少的字节，每秩 $2(G-1)S/G$，但需要 $2(G-1)$ 步。双二叉树在 $2d$ 步里发送 $2S$，$d$ 大约是 $\log_2 G$，并且在 $S^* = G\alpha\beta(G-1-d)$ 以下是两者里更快的。在我们的例子里，对 16 个秩这是 28 到 44 MB，对一千个秩它超过一个训练步所发送的几乎每一条消息。节点之间，层次全归约先在每个节点内部加起来，然后在每张网卡上全归约一片 $S/g$。相对每节点一张网卡的环，它最多快 $(G-1)/(n-1)$ 倍。相对在全部网卡上以 $g$ 份拷贝运行的环，它只保住更小的字节和步数。会相加的交换机把带宽项降到 $S/\beta$。协议设定一步的延迟以及承载数据的那一份速率，一次集合通信是一个计算核，它的通道占用 SM。NCCL 从一张给机器建模的表里挑算法和协议。在这台机器上，表的带宽高了两到十倍，选择仍在 26 个尺寸里的 24 个上落在最好强制对的噪声以内；最大失手是 15%，在 128 KiB。远离交叉点时，一次排序经得起大误差，靠近时它经不起任何误差。环与树的交叉点和导轨的效应，是两个节点上的一次运行将裁定的预测。

## 练习

1. **两棵树。** 一棵流水线化的二叉树把一条 $S$ 字节的消息从叶送到根再送回来。
    1. 有两个孩子的秩发送多少字节，接收多少？对一片叶，以及对 NCCL 的树的根——它只有一个孩子——回答同样的问题。
    1. 两棵树各承载 $S/2$，一棵的每一片叶是另一棵的内部秩。证明没有一个秩发送多于 $2S$ 字节。在 `double_binary_tree(8)` 返回的两棵树里，哪些秩发送得更少？
    1. GPU 自己做加法的任何算法，每秩不能发送少于 $2(G-1)S/G$ 字节 :cite:`Patarasuk.Yuan.2009`。树的第三处改进在 8 个秩上、以及在 1,024 个秩上，还能再赢多少？
   :exlabel:`ex_lm_hw_coll-two-trees`

1. **更大集群上的交叉点。** 取各八张 GPU 的节点，$\alpha = 10$ µs、$\beta = 25$ GB/s，正如正文。
    1. 对 2、4 和 16 个节点，用 NCCL 的 $d = (g-1) + \lceil \log_2 n \rceil$，计算 :eqref:`eq_lm_hw_ring_tree` 的 $S^*$。
    1. 有 $N$ 个参数的模型，其梯度在 fp32 下有 $4N$ 字节。在三个集群各自上，从哪一个 $N$ 起，环是整份梯度的全归约里更快的算法？
    1. 正文对所有跳用一个 $\alpha$。设节点内部的一跳花费 $\alpha_\textrm{in}$，节点之间的一跳花费 $\alpha_\textrm{out} > \alpha_\textrm{in}$。环的每一步等它最慢的跳。重新推出 $S^*$。小的 $\alpha_\textrm{in}$ 有利于环还是树？
   :exlabel:`ex_lm_hw_coll-crossover`

1. **网内归约。** 每一张 GPU 有一条每个方向速率 $\beta$ 的链路，接到一个交换机网络。
    1. 论证无论交换机做什么，没有一次全归约能少于 $S/\beta$。
    1. 一次达到这个界的全归约，在 $G$ 个秩上，基准报告什么总线带宽，对大的 $G$ 它的极限是什么？
    1. 一个 16 个秩、链路 25 GB/s 的集群，为全归约报告 47 GB/s 的总线带宽，为全收集报告 24 GB/s。哪一种算法跑了全归约？为什么会相加的交换机不能帮助全收集？
   :exlabel:`ex_lm_hw_coll-in-network`

1. **导轨。** 考虑 $n$ 个各 $g$ 张 GPU 的节点上的层次全归约，没有延迟，并且节点内部的链路远快于网卡。
    1. 证明每张网卡每个方向承载 $2(n-1)S/(ng)$ 字节，并推出相对经每节点一张网卡的环的比 $(G-1)/(n-1)$。
    1. 假定一个节点只有一张网卡。推出这种情形的比，并对两个各八张的节点求它的值。正文的单元格为这种配置印出 1.6。什么解释这个差别？
    1. 现在把网卡还给每一张 GPU，并让环也使用全部网卡，以 $S/g$ 字节的 $g$ 份拷贝、在不同网卡上跨节点越过。证明比与上一部分相同，并找出它对许多节点的极限。在大集群上，层次全归约的优势还剩下什么？
    1. 现在把延迟放回去。数环、NCCL 的树，以及以环为中间阶段的层次全归约的顺序步，在 2 个各 8 张的节点上和在 16 个各 8 张的节点上。对更大的集群，你会怎样改中间阶段？
   :exlabel:`ex_lm_hw_coll-rails`

1. **从两次拟合得到的交叉点。** 用正文的拟合表：对 Ring/LL，$\alpha = 33$ µs、$\beta = 2.31$ GB/s，区间 2.21 到 2.42；对 Ring/Simple，$\alpha = 38$ µs、$\beta = 2.34$ GB/s。
    1. 用 $S_\times$ 的公式、$\phi = 1.5$，再现大约 600 KiB 的预测交叉点。
    1. 用 Ring/LL 的 $\beta$ 在其区间两端各自求预测的值。拟合能对交叉点说什么？
    1. 提出一种不经过 $\alpha$ 和 $\beta$ 来定位交叉点的办法，并说出哪一种噪声限制它。你会怎样安排运行，使机器的缓慢漂移互相抵消？
   :exlabel:`ex_lm_hw_coll-fits`

1. [code] **块。** 对 16 个秩上的树，在 $S = 100\,S_b$ 处跑 `sim_collective`，每一半用 10、100 和 1,000 块。
    1. 相对 :eqref:`eq_lm_hw_tree_time` 的偏离如何依赖块的数目？
    1. 一块只有在它完全到达之后才能被转发。估计这在一条 $d$ 跳、每一半 $C$ 块的路径上加上的时间，并把估计与你的三次运行相比较。
    1. 在真实的库里，一块不是免费的：每一块需要它自己的标志，或对计数器的它自己的更新。NCCL 的哪一种协议有最小的单位，你的估计对那种协议为什么适合小消息暗示了什么？
   :exlabel:`ex_lm_hw_coll-chunks`

1. [code] **通道。** 变量 `NCCL_MIN_CTAS` 和 `NCCL_MAX_CTAS` 限制通道的数目。每一条通道作为一个线程块运行，CUDA 称它为 CTA，2.17 之前的 NCCL 版本把这两个变量称为 `NCCL_MIN_NCHANNELS` 和 `NCCL_MAX_NCHANNELS`。它们在进程组被创建时被读取。
    1. 在一台带宽受 NCCL 计算核的复制限制的机器上，正如这台机器，更多通道应当加快一次 256 MiB 的全归约吗？应当加快一次 4 KiB 的吗？写下你的预测和你的理由。
    1. 在你的全部 GPU 上，把通道数固定为 1、2、4 和 8，给两次全归约计时，并与你的预测相比较。
    1. 跑 `d2l.nccl_info`，从它的表计算调谐器从它给小消息的对换到它给大消息的对的尺寸。日志所报告的选择在那里改变吗？
   :exlabel:`ex_lm_hw_coll-channels`

1. [code] **计算旁边的一次集合通信。** 在两张 GPU 上，让一个进程组在循环里跑 64 MiB 的全归约，以 `async_op=True` 启动，同时同样的进程在第二个循环里以 bf16 乘两个 $4{,}096 \times 4{,}096$ 个数的矩阵。
    1. 测量每个循环单独的速率，以及两者一起的速率。两者之中哪一个变慢得更多？
    1. 把通道数固定为 1 和 4（见上一题）再重复。一条通道从矩阵乘积拿走什么？
    1. 这个结果对一个把全归约藏在反向传播后面的训练步意味着什么？
   :exlabel:`ex_lm_hw_coll-overlap`

1. **给单张网卡的全归约。** 这道练习是开放的。一个集群有各八张 GPU 的节点，节点内部有快链路，每节点一张网卡。
    1. 用 `hier_allreduce` 时，一个节点的八片排队等网卡。设计一种全归约，其中节点先归约到尽可能少的字节，数它的步和经网卡的字节，并把两者与平坦环以及一条导轨上的 `hier_allreduce` 相比较。
    1. 用 `torch.distributed` 写出你的设计，并对照 CPU 上的一个和核对它，正如正文所做的。在单台机器上你可以用 gloo 组检验它的正确性。这样一种检验能对它的速度说什么，不能说什么？
    1. 这一部分需要这样一个集群。在那里把你的设计与 NCCL 的默认相比较，并在 NCCL 的日志里读默认跑了哪一种算法。
   :exlabel:`ex_lm_hw_coll-one-nic`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §22.7]{.kicker}

大规模集合通信<br>**环与双二叉树 · 层次归约与网内归约 · 协议 · 通道 · NCCL 的调谐器**
:::
:::

::: {.slide title="一次调用，若干种跑法"}
[问题]{.kicker}

`all_reduce` 是一次调用。在它背后，NCCL 对每一条消息重新挑一种算法（Ring、Tree）和一种协议（LL、Simple），依据是它的尺寸和机器的布线。*这台机器*上的两个观察，一台 PCIe 服务器里的四张 RTX 4090 卡：

@!collectives-opening

::: {.d2l-note}
总线带宽（“busbw”）把尺寸除以时间，使环读起来就是一条链路的速率。库在选择，它的选择并不总是最快的，它对机器的描述错了十倍。它有哪些备选，它选得好吗？
:::
:::

::: {.slide title="数步数和字节"}
[方法]{.kicker}

一次集合通信的时间 = 顺序步 $\times$ 一步的延迟 $\alpha$
$+$ 最忙链路上的字节 $/$ 那条链路的速率 $\beta$。$G$ 个秩是 $n$ 个各 $g$ 张 GPU 的节点，每一个秩贡献 $S$ 字节。

| 算法 | 顺序步 | 最忙链路上的字节 | 适合 |
|---|---|---|---|
| 环 | $2(G-1)$ | $2(G-1)S/G$ | 少数秩、大消息 |
| 双二叉树 | $2d$，$d \approx \log_2 G$ | $2S$ | 许多秩、小消息 |
| 层次 | $2(g-1) + 2(n-1)$ | 每张网卡 $2(n-1)S/(ng)$，节点内 $2(g-1)S/g$ | 内部有快链路的节点 |
| 网内 | 1 | $S$ | 会相加的交换机 |
:::

::: {.slide title="环：最少的字节，最多的步"}
[算法 1]{.kicker}

归约散射和全收集，各 $G-1$ 步，每一步每秩 $S/G$ 字节：

$$T_\textrm{ring} = 2(G-1)\,\alpha + \frac{2(G-1)}{G}\,\frac{S}{\beta}$$

- **字节：** 无论有多少秩，没有一个秩发送多于 $2S$。当 GPU 自己做加法时，没有算法发送得更少。
- **步：** 四张 GPU 上 6 步，1,024 张 GPU 上 2,046 步。每步 10 µs 时，无论消息多大，最初的 20 ms 都会过去。

::: {.d2l-note .rule}
环的带宽项是最优的，它的延迟项随秩数增长。
:::
:::

::: {.slide title="从一棵树到两棵"}
[算法 2]{.kicker}

- **一棵朴素的树**在 $2d$ 步里向上归约、向下广播，但每一跳承载整条消息：$2d\,S/\beta$。
- **流水线**按块转发消息。最忙的秩，有两个孩子的那个，每个方向搬 $3S$ 字节，一片叶只搬 $S$。
- **第二棵树**对调角色，每棵树承载一半：每秩 $\tfrac{3}{2}S + \tfrac{1}{2}S = 2S$。

$$T_\textrm{tree} = 2d\,\alpha + \frac{2S}{\beta}$$

::: {.d2l-note .rule}
NCCL 的树在节点内部是一条链，跨节点是二叉的：
$d = (g-1) + \lceil \log_2 n \rceil$。
:::
:::

::: {.slide title="八个秩上 NCCL 的两棵树"}
[一个具体情形]{.kicker}

第二棵树是第一棵的镜像，秩 $7 - r$ 占据秩 $r$ 的位置。一棵树的每一片叶是另一棵的内部秩，因此没有链路闲着。

| 秩 | 在第一棵树里 | 在第二棵树里 |
|---|---|---|
| 0 | 根 | 1 下面的叶 |
| 4 | 0 唯一的孩子 | 5 下面的叶 |
| 2 和 6 | 4 的孩子 | 1 和 5 下面的叶 |
| 1 和 5 | 2 和 6 下面的叶 | 3 的孩子 |
| 3 | 2 下面的叶 | 7 唯一的孩子 |
| 7 | 6 下面的叶 | 根 |
:::

::: {.slide title="环还是树：交叉点"}
[推导]{.kicker}

$T_\textrm{ring} - T_\textrm{tree} = 2\alpha\,(G-1-d) - 2S/(G\beta)$：
树节省步，环节省字节的 $G$ 分之一。树在

$$S^* = G\,\alpha\beta\,(G-1-d)$$

以下更快。

- $\alpha\beta$ 是其字节所花时间等于其延迟的那条消息，$G-1-d$ 数每个方向节省的步。
- $S^*$ 大约按 $G^2$ 增长：1,024 个秩、节点各八张，大约 260 GB。对 16 个秩、10 µs 和 25 GB/s：

@!collectives-closed-forms
:::

::: {.slide title="环是一支车队"}
[两种链路]{.kicker}

环的每一步等它最慢的边。在两个各八张 GPU 的节点上，14 条边在节点内部跑，2 条经网卡，这两条定步调。层次全归约有三个阶段：

1. 每个节点内部、经快链路的归约散射；
2. 所有节点里编号为 $i$ 的 GPU 之间，对片 $i$、$S/g$ 字节的全归约，每一次在自己的网卡和导轨上；
3. 每个节点内部的全收集。

$$T_\textrm{hier} = 2(g-1)\Bigl(\alpha_\textrm{in} + \frac{S}{g\,\beta_\textrm{in}}\Bigr) + 2(n-1)\Bigl(\alpha_\textrm{out} + \frac{S}{g\,n\,\beta_\textrm{out}}\Bigr)$$
:::

::: {.slide title="导轨，以及发送之前先相加"}
[数字里的层次全归约]{.kicker}

两个各八张 GPU 的节点上一次 1 GB 的全归约：25 GB/s 的网卡、每步 10 µs，节点内部是引述的 NVLink 3 的 300 GB/s。算出的，不是测得的。

@!collectives-hier-forms

::: {.d2l-note}
没有延迟、并且节点内链路瞬时，增益是
$(G-1)/(n-1)$：$g$ 张网卡并行工作，一个节点把它的和只送一次，八张网卡上 $S$，对照环的那一张上的 $\tfrac{15}{8}S$。$g$ 份拷贝、每张网卡一份的环，也有第一个因子。
:::
:::

::: {.slide title="网内归约"}
[算法 4]{.kicker}

- 只要只有 GPU 能相加，环才是最优的。会相加的交换机做得更好：每一张 GPU 把它的 $S$ 字节送一次，并接收和一次。InfiniBand 交换机以 SHARP 提供这一点，NVSwitch 以 NCCL 称为 NVLS 的算法提供。
- 单独它输给上一张幻灯片的层次全归约，40 ms 对 11：会相加的交换机把一张网卡上的字节减半，节点内部的相加把它们除以 $g$。集群两者都做（NCCL 的 CollNet）。

$$T_\textrm{net} = \alpha + \frac{S}{\beta}$$

::: {.d2l-note .warn}
总线带宽把 $S/t$ 乘以 $2(G-1)/G$，使环读起来就是它链路的速率。对网内归约，它会在 25 的链路上报告 47 GB/s：正确，并且不是对一条链路的测量。
:::
:::

::: {.slide title="全到全遇见导轨"}
[一条更短的绕路]{.kicker}

- 跨节点的全到全里，一张 GPU 字节的 $g/G$ 留在它的节点里，其余经它的网卡离开。
- 一个节点的 GPU $i$ 和另一个节点的 GPU $j$ 坐在不同的导轨上，因此它们的消息必须在某处换导轨。
- **在网络里：** 在交换机的上层，那里导轨相遇。
- **在节点里（PXN）：** 发送者经 NVLink 把字节交给它自己节点的 GPU $j$，那张 GPU 的网卡在正确的导轨上。消息于是留在一条导轨上。
:::

::: {.slide title="用仿真核对公式" layout="tall-output"}
[逐条消息]{.kicker}

一座理想交换机，每秩一个发送端口和一个接收端口，速率 $\beta$，每条消息 $\alpha$，每一半 1,000 块。尺寸围绕树的平衡尺寸 $S_b = d\,\alpha\beta$；相对公式的偏离以百分计。

@!collectives-simulator

::: {.d2l-note}
公式在一项占主导处成立。没有一次运行快过较大的那一项，公式收取两项之和。它们在平衡尺寸处相差最多，那里树比它的公式最多快四分之一。
:::
:::

::: {.slide title="协议：接收者如何知道"}
[三种约定]{.kicker}

接收者轮询发送者所写的一块缓冲区，没有任何东西告诉它字节何时完整。协议做这件事。它设定一步的延迟，因此
$\alpha$ 属于像 Ring/LL 这样的一对。

::: {.d2l-note .warn}
`NCCL_PROTO` 可以在 NCCL 禁用 LL128 的地方强制它。那可能损坏数据。
:::

| 协议 | 链路上的单位 | 一个单位里的数据 | 延迟 | 启用处 |
|---|---|---|---|---|
| Simple | 一块，屏障之后一个计数器 | 全部 | 最高 | 处处 |
| LL | 8 字节的一行，一次存储 | 4 字节，一半 | 最低 | 处处 |
| LL128 | 128 字节的一行，一次存储 | 120 字节，15/16 | 低 | 仅经 NVLink |
:::

::: {.slide title="集合通信是一个计算核"}
[通道与 SM]{.kicker}

- NCCL 在每一张 GPU 上启动一个计算核。它的线程跑在 SM 上：它们从张量和入站缓冲区加载，相加，并存进出站缓冲区。
- 一条**通道**是算法的一份拷贝，有它自己的环次序或树、它自己的消息片、它自己的缓冲区和它自己的一块线程。若干条通道是一个环使用若干张网卡的方式。
- 更多通道每秒搬更多字节，并给反向传播留下更少的 SM 和更少的内存带宽。小消息得到很少几条通道。

::: {.d2l-note .warn}
因此与计算重叠的通信不是免费的。
:::
:::

::: {.slide title="NCCL 自己对这台机器的记述" layout="tall-output"}
[NCCL_DEBUG=INFO，浓缩]{.kicker}

@!collectives-debug-header

::: {.d2l-note}
主机内存里一块共享缓冲区作为传输；在一个节点内部是一条链的树，因此那里 $d = G-1$、$S^* = 0$；没有 NVLink 时 LL128 被禁用；Ring/LL 被记为 Ring/Simple 带宽的一半。
:::
:::

::: {.slide title="调谐器是一张表"}
[NCCL 如何选择]{.kicker}

- 进程组被创建时，NCCL 探查 PCIe 树、NVLink 和网卡，并为算法与协议的每一对填进一个延迟和一个带宽。它什么也不计时：条目来自每类链路和每种协议的常数。
- 每一次调用时，它取延迟 $+$ 尺寸 $/$ 带宽最小的那一对。
- **手算：** Ring/LL 在 13 µs 和 8 GB/s，Ring/Simple 在 43 µs 和 16
  GB/s，以每秒消息字节计。它们在
  $30\ \mu\textrm{s} \times 16\ \textrm{GB/s} = 480$ kB 处相交。

::: {.d2l-note .warn}
表是一个模型：为 Ring/Simple 假定 24 GB/s 的总线带宽，交出 2.4。
:::
:::

::: {.slide title="强制每一对"}
[检验调谐器]{.kicker}

::: {.cols .vc}
::: {.col}
- `NCCL_ALGO` 和 `NCCL_PROTO` 强制一对。四张卡，8 字节到 256
  MiB，时间相对默认。
- **左边：** 每一个强制对要 1.3 到 1.6 倍那么久，连默认所用的那一对也是。强制还是进程造成这一点，没有被追查。
- **右边：** 所有对都在默认的十分之一以内。
- **中间：** 这些对有差别。虚线是 LL128，NCCL 在这里禁用它。
:::

::: {.col .fig .big}
@!collectives-forced-pairs[out=2]
:::
:::
:::

::: {.slide title="每一对一个延迟和一个速率" layout="tall-output"}
[拟合]{.kicker}

@!collectives-fit-pairs

::: {.d2l-note}
每一对落在 2.1 到 2.5 GB/s：限制的是路径，不是协议。交叉点在 87 KiB，拟合预测 600。两条几乎相等的线之差什么也不预测。
:::
:::

::: {.slide title="默认是对的吗？"}
[判决]{.kicker}

强制对强制：NCCL 自己选择的拷贝，对照最好的另一个已启用对，以噪声为单位（运行之间的偏差、强制的代价、至少 2%）。

@!collectives-tuner-verdict

::: {.d2l-note}
调谐器对它表里的每一个带宽都错了，对 26 次决定里的 24 次都对了。远离交叉点时，一次排序经得起大误差，靠近时它经不起任何误差：表只在真正的交叉点与假定的交叉点之间出错。
:::
:::

::: {.slide title="三次调用里的层次全归约"}
[torch.distributed]{.kicker}

两种进程组：一个节点的秩，以及共享一条导轨的秩。

@-collectives-hier-code[9-20]

::: {.d2l-note}
组可以使用不同的库。CUDA 张量经锁页主机内存里的一次复制越过一个 gloo 组。
:::
:::

::: {.slide title="这台机器上两个仿真的节点" layout="tall-output"}
[一台机器能展示什么]{.kicker}

卡的对作为节点，内部用 NCCL，对之间经环回用 gloo。不是数据中心网络。

@!collectives-hier-run

::: {.d2l-note .warn}
正确的和，比全 gloo 快 1.4 倍（公式 1.6），慢于朴素 NCCL，后者从不走慢路径。Gloo 主要因延迟而更慢：这不是导轨的效应。
:::
:::

::: {.slide title="待定：带 RDMA 的两个节点"}
[待检验的预测]{.kicker}

尚未运行：两个各八张 A100 GPU 的节点，每张 GPU 一张 RDMA 网卡。这台机器的任何数字都不能代替它们的。

| 量 | 预测 | 什么会反驳它 |
|---|---|---|
| 16 个秩上强制 Ring 与强制 Tree 的交叉点 | 在 $S^*$ 的两倍因子以内，$\alpha$ = Ring 的拟合延迟除以它的 30 步，$\beta$ = 一条导轨的速率；例子的值 28 MB，若节点内部的跳快得多则走向 56 MB | 没有交叉点，或在几百 kB 处有一个 |
| 三次调用对照默认，全部网卡 | 大尺寸上大约相等：NCCL 的通道已经使用全部网卡 | 无论哪边有清楚的差距 |
| 层次对照平坦环，每节点一张网卡 | 增益从大约 7 落到 2 以下 | 没有下降：在日志里读默认跑了什么 |
:::

::: {.slide title="核对：步、表与总线带宽"}
[核对]{.kicker}

1. 64 个秩，8 个各 8 张的节点，$\alpha = 10$ µs、$\beta = 25$ GB/s。
   NCCL 的树的 $d$ 是多少，$S^*$ 是多少？
2. 一张调谐器的表给对 A 记 10 µs 和 5 GB/s，给对 B 记 40
   µs 和 20 GB/s。它在哪一个消息尺寸从 A 换到 B？
3. 在 16 个秩、链路 25 GB/s 上，基准为全归约报告 47 GB/s 的总线带宽。基准坏了吗？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** (1) $d = 7 + 3 = 10$，
$S^* = 64 \times 250\ \textrm{kB} \times 53 = 848$ MB。
(2) $30\ \mu\textrm{s} / (1/5 - 1/20)\ \textrm{s/GB} = 200$ kB。
(3) 没有：网内归约报告 $\tfrac{15}{8} \times 25$ GB/s。
:::
:::
:::

::: {.slide title="小结：算法、协议与调谐器"}
[要点]{.kicker}

| 问题 | 回答 | 数字 |
|---|---|---|
| 什么设定一次集合通信的时间？ | 步乘延迟，加上最忙链路上的字节除以它的速率 | 环：$2(G-1)$ 步；树：$2d$ |
| 环还是树？ | 在 $S^* = G\alpha\beta(G-1-d)$ 以下是树 | 16 个秩 28 到 44 MB（例子） |
| 两种链路？ | 先在节点内部相加，然后每张网卡全归约一片 $S/g$ | 相对经一张网卡的环最多 $(G-1)/(n-1)$ |
| 协议设定什么？ | 一步的延迟和数据的那一份 | LL 一半，LL128 15/16，Simple 全部 |
| NCCL 如何选择？ | 在一张给机器建模的表上取最小 | 表在 470 KiB 改变，这些对在 87 |
| 它在这台机器上的选择对吗？ | 26 个尺寸里 24 个在噪声以内 | 最大失手 15%，在 128 KiB |
:::
