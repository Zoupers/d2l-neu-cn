# 加速器设计（Accelerator Design）
:label:`sec_lm_accelerator_design`

迟早每位实践者都会拿到两张规格表（datasheet），并被问该租哪一块芯片。:numref:`sec_hardware` 为我们准备了一种答案。它用峰值运算速率 $P$、内存带宽（memory bandwidth）$\beta$ 和内存容量（memory capacity）$C$ 描述一块图形处理器（graphics processing unit, GPU）。它也解释了为什么前者已经跑赢后者：运算单元填满裸片（die）的面积，而搬运字节的导线必须从它的边缘出去。它的表 :numref:`tab_gpu_specs` 里有四块 GPU。今天可供选择的部件比那更多样。有带堆叠内存的数据中心 GPU、消费级卡、云厂商为自己的机架设计的芯片、完全没有片外内存的芯片，以及一块有整片晶圆（wafer）那么大的处理器。每一张规格表都用最大的字号印出它最大的数字，而且很少两次是同一个数字。

让我们把问题说具体。我们想让 Qwen3-8B——一个有 80 亿参数（parameter）的开放模型（model）——为一位用户一次写一个词元（token）。桌上有三块部件：一块数据中心 GPU、一张消费级显卡，以及一块把全部内存都放在裸片上的芯片。第一块的 FLOP/s 几乎是第二块的五倍，而描述第三块的那一页根本没有给出 FLOP/s 数字。哪一块写得最快？

本节的答案是：一块芯片就是一份预算。它的设计者有固定的裸片面积、固定的瓦数和固定的封装边缘长度，规格表上的每一个数字都记录了预算花到了哪里。规格表数字的三个比值概括了这笔花费，并且在任何人在它上面跑程序之前，就说出一块部件擅长什么。我们为十八块部件算出这些比值，并把它们画在同一个平面上。然后我们做规格表替我们做不到的事：拿一块芯片，测量它是否交出规格表所说的东西。

```{.python .input #accelerator-design-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```


```{.python .input #accelerator-design-extras}
%%tab pytorch
import pandas as pd
```


本节背后的表是一份数据文件，每块芯片一行。每一行都带着它转录自的页面和我们阅读它的日期，因为规格表会变，已宣布的部件出货时数字也可能不同。厂商什么都没说的地方，单元格是空的。我们不做估计。

```{.python .input #accelerator-design-chip-specs}
%%tab pytorch
def chip_specs():  #@save
    """The accelerator table, one row per chip (indexed by name): memory
    (GB, TB/s), on-chip SRAM (MB), dense peaks (TFLOP/s) in 16, 8 and 4
    bits, power (W), scale-up and scale-out bandwidth (GB/s), each row with
    its source and retrieval date. NaN where the vendor states nothing."""
    df = d2l._hw_static('hw-chip-specs').set_index('chip')
    d2l._check_specs(df)  # sources, dates, and the book's four rows
    return df
```


下一个单元格取三行。H100 是一块数据中心 GPU，封装里有成叠的*高带宽显存*（high-bandwidth memory, HBM）。RTX 5090 是一张消费级卡，它的 GDDR 内存焊在 GPU 周围的电路板上。第三块是 Groq 的 LPU（厂商所称的 “language processing unit”），裸片上有 230 MB 的 SRAM，并且没有片外内存。

为一位用户解码（decoding）时，每个词元都要把每一个权重（weight）读一遍，因此按 :numref:`subsec_hw-two-workloads` 的单流界限，一个词元至少要花 $W / \beta$，其中 $W$ 是权重以字节计的大小。`hw_config` 取来模型的配置而不取它的权重，:numref:`subsec_lm_hf_memory` 的 `config_memory` 再把它换成字节。“chips, at least” 这一列是内存装得下这些权重的最少芯片数。暂时忽略 “sweep” 这一列。它有自己的一小节。

```{.python .input #accelerator-design-three-chips}
%%tab pytorch
specs = d2l.chip_specs()
cfg_8b = d2l.hw_config('Qwen/Qwen3-8B')
W_8b = d2l.config_memory(cfg_8b, 1, 1)['weights']  # bytes in bf16
three = specs.loc[['H100 SXM', 'RTX 5090', 'Groq LPU'],
                  ['mem_type', 'mem_gb', 'mem_bw_tbs', 'p16_tflops']].copy()
three['step_ms'] = W_8b / 1e9 / three.mem_bw_tbs  # GB / (TB/s) = ms
three['sweep_ms'] = three.mem_gb / three.mem_bw_tbs
three['chips'] = np.ceil(W_8b / (three.mem_gb * 1e9)).astype(int)
print(f'Qwen3-8B weights in bf16: W = {W_8b / 1e9:.1f} GB')
d2l.show_table(three, headers={
    'mem_type': 'memory', 'mem_gb': 'GB', 'mem_bw_tbs': 'TB/s',
    'p16_tflops': 'TFLOP/s', 'step_ms': 'W/beta (ms)',
    'sweep_ms': 'sweep (ms)', 'chips': 'chips, at least'})
```

在 bf16 下，Qwen3-8B 的权重占 16.4 GB。H100 每个词元至少要 4.9 ms，RTX 5090 至少要 9.1 ms。将近五倍的算术给出的解码速率还不到两倍，因为速率跟着带宽这一列走，3.35 对 1.79 TB/s，而 FLOP/s 这一列从未进入。第三行在 TFLOP/s 下什么都没有，时间却短得多，0.2 ms。它带着一个条件。一块芯片装下 230 MB，所以这些权重至少需要 72 块芯片，一个词元要依次穿过它们全部：每块芯片大约用 3 微秒读完自己那一份，72 个这样的阶段要 0.2 ms。这些都是从引述的规格表数值算出的界限，没有人测量过它们。它们足以说明三位设计者用三种方式花掉了预算，也说明规格表的一列不会告诉我们怎么花的。

## 一块芯片的预算（The Budget of a Chip）
:label:`subsec_lm_hw_budget`

:numref:`subsec_hw-shoreline` 论证过：运算单元填满裸片的面积，而导线从它的周长——*岸线*（shoreline）——出去，因此把裸片的边长加倍，运算变成四倍，带宽只加倍。那个论证把裸片当作一块有两个性质的正方形。它的设计者看到的是三份预算，每一份都花在好几样东西上。

第一份预算是面积。光刻一次曝光大约 858 $\textrm{mm}^2$ 的一个场，即光刻场极限（reticle limit），用通常方法做出的裸片不会更大。（我们表里唯一的例外是 Cerebras 晶圆，它用跨过边界的导线把许多曝光场接在一起。）在这个场里面，设计者放置四类电路：产出 FLOP/s 的矩阵单元，在 GPU 上就是张量核心（tensor core）；由 SRAM 做成的片上内存，它装着寄存器和缓存；内存控制器和 *PHY*，即驱动片外导线的模拟电路；以及控制逻辑。它们的面积加起来至多是一个光刻场：

$$
A_\textrm{matrix} + A_\textrm{SRAM} + A_\textrm{PHY} + A_\textrm{control}
\;\le\; A_\textrm{reticle} \approx 858\ \textrm{mm}^2.
$$
:eqlabel:`eq_lm_hw_areabudget`

这个不等式是平凡的，它的后果却不是：每一平方毫米的缓存，都是不算任何东西的一平方毫米。厂商不公布他们如何划分面积，所以规格表只显示结果。GPU 设计者把 SRAM 保持得很小。RTX 4090 有 88 MB 缓存——72 MB 的 L2 缓存，加上它 128 个*流式多处理器*（streaming multiprocessor, SM；:numref:`subsec_hw-gpu` 里那些运算单元块）各自的 128 KB——旁边是 24 GB 内存。H100 有 83 MB，旁边是 80 GB，大约是千分之一。本节的测量会表明这几兆字节值多少。另一极端的芯片把大部分面积花在 SRAM 上，并且没有别的内存。

第二份预算是功率。规格表写明一块芯片可以抽取的瓦数，从我们表里 A100 卡的 250 W 到 B300 的 1,400 W，而一个机架只能供给并冷却这么多。这些瓦花在同样的四类电路上，而且并不均匀：按 :numref:`subsec_hw-energy` 的数字，从片外内存读 64 位，大约要花 500 次乘法那么多能量。因此，一个设计每做一次浮点运算（FLOP）搬多少字节，就决定了它的瓦往哪里去。一块到达极限的芯片只有一个补救办法，就是降低时钟。我们会抓住自己的卡正在这样做。

第三份预算是边缘。内存和链路沿着封装的周长接上。每一叠 HBM 都需要裸片旁边的一段边缘，每一组 *SerDes* 通道也一样——那是 NVLink、PCIe 和以太网背后的高速串行发送器。边缘给内存堆叠的数目和通道的数目封了顶，也就给通往内存和其他芯片的带宽封了顶。在三份预算里，它是改进得最慢的一份，因为把裸片接到封装上的焊球，缩小得远比晶体管慢。设计者靠把几块裸片放进同一个封装来把它加大：B200 接起两块光刻场大小的裸片，它的八叠 HBM 坐在加倍后的边缘上。

<!-- Figure slot: fig_lm_hw_chip_budget: a stylized floorplan with the three
budgets annotated (area split among matrix units, SRAM, PHYs and control;
power; package edge with HBM stacks and SerDes lanes); fractions
illustrative. -->

### HBM、GDDR、LPDDR 与 SRAM（HBM, GDDR, LPDDR and SRAM）
:label:`subsec_lm_hw_memmenu`

接到边缘上的东西，是在少数几种内存之间做选择。:numref:`tab_lm_hw_memmenu` 列出它们，并拿主机（host）的 DDR 内存作比较。没有哪一种在所有事情上都最好。每一种之所以存在，是因为它在一件事情上最好。

:加速器（accelerator）可以使用的几种内存，数值取自我们表中的芯片（2026 年 11 月读取）以及 :numref:`subsec_hw-bytes`。破折号表示我们读到的页面没有给出数字。每 GB 成本是一个名次，1 最贵。
:label:`tab_lm_hw_memmenu`

| 内存 | 接口 | 带宽 | 容量 | 每 GB 成本 | 它最擅长什么 |
|---|---|---|---|---|---|
| 裸片上的 SRAM | 没有封装导线 | 每芯片 80 TB/s（Groq LPU） | 每芯片 0.23 GB；一片晶圆上 44 GB | 1 | 不靠边缘的带宽 |
| HBM | 到 HBM3e 每叠 1,024 根线，HBM4 为 2,048 | 每叠 0.7–1 TB/s（H100、B200）；每芯片 1.6–23 TB/s | 每芯片 40–432 GB | 2 | 每毫米边缘的带宽 |
| GDDR | 384 根线，每根 21 Gb/s（RTX 4090） | 每卡 1.0–1.8 TB/s | 每卡 24–32 GB；已宣布 128 GB | 3 | 用电路板上普通封装得到的带宽 |
| LPDDR | — | 一对服务器 CPU 最高 1 TB/s | — | 4 | 每瓦的容量和带宽 |
| DDR | — | 每个 CPU 插槽大约 0.5 TB/s | 每个插槽几百 GB | 5 | 每美元的容量，可更换模块 |

HBM 是把边缘换成带宽的昂贵办法，边缘上装得下的堆叠数目同时给它的带宽和容量封了顶。GDDR 用普通封装里的内存芯片达到 1 TB/s，消费级卡正是这样才负担得起。我们表里的两张卡分别带 24 GB 和 32 GB。唯一宣布了更大容量的 GDDR 部件，带 128 GB 的 Rubin CPX，还没有给出带宽。LPDDR 是从手机走进服务器的低功耗内存，它用比 DDR 更少的瓦来存放和搬动字节，适合必须装得多、搬得少的部件。裸片上的 SRAM 没有导线可数：它的带宽是周围逻辑能吸收的多少，它的容量是剩下的面积有多少。

HBM 这一行可以用 :numref:`subsec_hw-bytes` 的规则来核对：带宽等于线的根数乘以每根线的速率。在直到 HBM3e 的各代里，一叠内存经 1,024 根数据线与处理器交谈，HBM4 把这个数目加倍。因此，把一块芯片的内存带宽除以它的堆叠数再除以 1,024，就得到一根线的速率。H100 用五叠 HBM3，B200 用八叠 HBM3e。

```{.python .input #accelerator-design-hbm-stack}
%%tab pytorch
stack_bits = 1024  # HBM interface width per stack (JEDEC)
stacks = {'H100 SXM': 5, 'B200': 8}
for chip, n_stacks in stacks.items():
    beta = specs.loc[chip, 'mem_bw_tbs']  # TB/s
    rate = beta * 1e12 * 8 / (n_stacks * stack_bits) / 1e9  # Gb/s per pin
    print(f'{chip} ({specs.loc[chip, "mem_type"]}): {beta:.2f} TB/s over '
          f'{n_stacks} stacks x {stack_bits:,} pins = {rate:.1f} Gb/s per pin')
```

H100 内存的一根线（输出里叫做一个引脚）承载 5.2 Gb/s，B200 的一根线承载 7.8 Gb/s。对照 RTX 4090 的 GDDR 每根线 21 Gb/s：HBM 并不是靠快的线取胜。它的线只有显卡那些线的四分之一快，根数却是十三倍，5,120 对 384。从 H100 到 B200，带宽增长了 2.4 倍，其中 1.6 倍来自堆叠数目，1.5 倍来自每根线的速率。前一个因子需要第二块裸片的边缘。这就是用数字写出来的岸线论证。

## 五个数字与三个比值（Five Numbers and Three Ratios）
:label:`subsec_lm_hw_ratios`

心里有了这几份预算，一张规格表就缩成五个数字。三个我们已经知道：峰值速率 $P$（每种数制各有一个，除非另说，我们用稠密（dense）的 16 位速率）、内存带宽 $\beta$ 和容量 $C$。另外两个描述链路。*纵向扩展*（scale-up）带宽是一块芯片与它直接接线的那些芯片交换字节的速率，例如经 NVLink。*横向扩展*（scale-out）带宽是这块芯片在把它的服务器连到集群其余部分的网络接口上所占的份额。数字本身随每一代增长，对一个设计说得很少。它们的比值说出这个设计偏向什么，其中三个要紧。

*脊点*（ridge point）$R = P / \beta$，单位是每字节的浮点运算，是芯片从内存读出一个字节的时间里能做的算术（:numref:`sec_perf_model` 把它写成 $I^*$）。一次运算每搬动一个字节，至少要做 $R$ 次浮点运算，否则运算单元就在等内存。RTX 4090 上脊点是 164 FLOP/字节，H100 上是 295。

*扫过时间*（sweep time）$C / \beta$ 是把全部内存读一遍的时间。吉字节除以太字节每秒就是毫秒：24 GB 在 1.008 TB/s 下，RTX 4090 上给出 23.8 ms。（厂商的吉字节通常是二进制的，这会让这样的时间短几个百分点。下面没有任何结论依赖于此。）

*每浮点运算的链路字节*（link bytes per FLOP），即一条链路的带宽除以 $P$，说出一块芯片能把自己算过的东西告诉邻居多少。每一种链路各有这样一个比值。取 H100 的纵向扩展链路。它的 NVLink 每个方向搬 450 GB/s，对照 989 TFLOP/s，每做 2,200 次浮点运算送出一个字节，而芯片每做 295 次就读自己内存的一个字节。一块 H100 在把一个字节送给邻居的时间里，读自己内存的七个字节。当本章把一个模型分到多块芯片上时，这个比值会再出现。

计算这些比值时，规格表的三个习惯需要小心。第一个关乎 $P$。好几家厂商印出一个 “with sparsity” 的速率，它是稠密速率的两倍，并假定一半权重已被剪到零。我们的表只收*稠密*速率，把两者混在一起是读规格表时最常见的错误。第二个关乎链路。厂商把一条链路写成两个方向之和，因此为 H100 印出的 900 GB/s 是每个方向 450 GB/s。我们的表存放厂商所印的数字，而 :numref:`tab_gpu_specs` 按一个方向计数。第三个关乎 $\beta$。有多块裸片的部件，其内存带宽是各裸片之和：每块裸片以那一速率中属于自己的份额读自己的堆叠，邻居的堆叠只能经裸片之间的链路来读。

`derive_ratios` 把这些比值加到表上，连同片上 SRAM 占内存的比例，后者我们在上面用过。它按厂商印出的样子去除链路数字，因此对 H100，它的纵向扩展比值是我们刚才手算的那个的两倍。

```{.python .input #accelerator-design-derive-ratios}
%%tab pytorch
def derive_ratios(df):  #@save
    """Add the design ratios to a chip table: the ridge point (FLOP/byte,
    dense 16-bit), the sweep time C / beta (ms), the scale-out and
    scale-up bytes per FLOP, and on-chip SRAM as a fraction of memory."""
    out = df.copy()
    out['ridge16'] = df.p16_tflops / df.mem_bw_tbs  # TFLOP/s over TB/s
    out['sweep_ms'] = df.mem_gb / df.mem_bw_tbs
    flops = df.p16_tflops * 1e12
    out['net_bytes_per_flop'] = df.scaleout_gbs * 1e9 / flops
    out['scaleup_bytes_per_flop'] = df.scaleup_gbs * 1e9 / flops
    out['hbm_fraction_sram'] = df.sram_mb / (1000 * df.mem_gb)
    return out
```

### 设计平面（The Design Plane）
:label:`subsec_lm_hw_plane`

其中两个比值做成一张地图。下一个单元格按扫过时间（横轴）和脊点（纵轴）放置每一块芯片；标记的面积是芯片的内存容量。厂商没有给出稠密 16 位速率的芯片没有脊点，只按扫过时间放到平面下方的那一条带上。

```{.python .input #accelerator-design-ratios-plane}
%%tab pytorch
ratios = d2l.derive_ratios(specs)
d2l.plot_chip_plane(ratios)
```

先看主面板。高度说出一块芯片对它能读的每一个字节有多少算术。靠近顶端的部件是为每用一个字节就做几百次浮点运算的工作而造的：H100 坐在 295 FLOP/字节，TPU v7 和 MI355X 在 313。最低的是 117 的 RTX 5090、153 的 80 GB A100 和 164 的 RTX 4090。靠左意味着扫过短。训练（training）要平面的顶端和一个大标记，因为每个权重会遇见成千上万个词元，优化器（optimizer）的状态也必须装得下。预填充（prefill）要顶端，对标记不那么在意。解码要左边缘，理由由下一小节推出。

再看横轴的尺度。每一块有片外内存的部件都落在 15 到 39 ms 之间，尽管容量相差十倍以上。:numref:`subsec_hw-two-workloads` 为四块 GPU 找到接近 20 ms 的扫过时间。跨四家厂商、六年的部件，扫过时间保持在三倍以内。然后看那条带。它装着两块厂商没有给出 16 位速率的 HBM 部件，MI455X 和 Trainium3，旁边是两块只有 SRAM 的部件，它们在两三微秒里扫过自己的内存。在这条带的对数轴上，这两块坐在其他一切左边四个数量级，没有任何有片外内存的部件靠近它们。有一块部件完全缺席：Rubin CPX 既还没有给出带宽，也没有给出 16 位速率，因此它两个坐标都没有。

这张图里没有任何东西是测出来的。一块芯片坐在哪里，是关于它规格表的事实，即便这块芯片从未上过电，位置也会一样。

### 扫过时间下限（The Sweep-Time Floor）
:label:`subsec_lm_hw_sweep_floor`

解码为什么要关心扫过时间？:numref:`subsec_hw-two-workloads` 为一条流回答过：若权重填满这张卡，每个词元读 $C$ 字节，并花 $C / \beta$。不过，在一张满卡上跑一条流，是使用 GPU 的少见方式。一台服务器把许多用户组成批量（batch），每人有自己的缓存。组成批量能逃出这个界限吗？

让我们数一数服务 $b$ 条各 $L$ 个词元的序列的一次解码步的字节。这一步把权重读一次，共 $W$ 字节，无论批量多大。对每一条序列，它还要读该序列的键值缓存（key–value cache），共 $L k_\textrm{KV}$ 字节，其中 $k_\textrm{KV}$ 是一个词元留下的缓存。Qwen3-8B 在它 36 层的每一层里，为宽度 128 的 8 个头（head）各存一个键（key）和一个值（value），因此在 bf16 下它留下 $k_\textrm{KV} = 2 \cdot 36 \cdot 8 \cdot 128 \cdot 2$ 字节，即 144 KiB。这一步在这些字节被读完之前不能结束，因此它至少要花

$$
t_\textrm{step} \;\ge\; \frac{W + b L k_\textrm{KV}}{\beta}.
$$

分子也是这一步留在内存里的东西，因此它不能超过 $C$。现在，只要还装得下，运营者就会继续加序列，因为每加一条序列都会产出词元。当卡满了，
$W + b L k_\textrm{KV} = C$，并且

$$
t_\textrm{step} \;\ge\; \frac{C}{\beta}.
$$
:eqlabel:`eq_lm_hw_sweep_floor`

模型、批量和上下文（context）长度全都消掉了。一张满卡每次扫过至多完成一步，无论它装满的是什么。在普通解码里，一步为每条序列产出一个词元，因此一张满卡每次扫过至多给每位用户一个词元。组成批量正是一张卡变满的方式，所以它通向这个界限，而不是绕开它。

取 40 GB、1.555 TB/s 的 A100 PCIe 卡。它的扫过要 $40 / 1.555 = 25.7$ ms，因此任何填满这张卡、每步解码一个词元的模型，都不能给一位用户超过每秒 39 个词元。

这个界限有一个起初令人吃惊的后果。压缩权重并不降低一张满卡的下限。一半大小的权重给更多序列腾出空间，运营者把它们加上，这一步仍像从前一样读 $C$ 字节。压缩服务更多用户。只有在内存还空着的时候，它才让每位用户更快。

更多的卡能帮忙吗？在*张量并行*（tensor parallelism）下，$c$ 块芯片各持有每一个权重矩阵的一片，并同时处理同一个词元。合在一起，它们持有 $cC$ 字节，并以 $c\beta$ 去读，而 $cC / (c\beta) = C / \beta$。八块 A100 以八倍带宽扫过八倍内存，仍到达同样的 26 ms。更多芯片服务更多用户，或服务更大的模型。一旦它们满了，它们并不让任何一位用户更快。这个下限属于芯片的设计，只有三样东西能降低它：扫过更短的芯片、留空的内存，或者每一步并不读完全部权重的模型，例如练习 :exref:`ex_lm_hw_accel-moe-floor` 里的混合专家（mixture of experts）。第四个补救办法让下限留在原处，却从每一步里得到更多：一步同时核对若干起草的词元，可以每次扫过交给一位用户若干词元。这就是推测解码（speculative decoding）的想法（:numref:`sec_lm_speculative`）。

`sweep_floor` 为一张芯片表计算这个界限。服务器要给激活（activation）和分配器留出余量，因此这个函数只填满内存的一个比例 $\mu = 0.9$。它找出在权重旁边装得下的、由 $L$ 个词元组成的序列的最大批量 $b_\textrm{max}$、该批量下的步时间，以及步时间所允许的每位用户词元速率。

```{.python .input #accelerator-design-sweep-floor-def}
%%tab pytorch
def sweep_floor(specs, cfg, L, mem_util=0.9):  #@save
    """The decode floor of a model that fills each chip: the largest batch
    b_max of sequences of L tokens whose weights W and KV cache fit
    mem_util of memory, the step time (W + b_max L k_KV) / beta that every
    step at that batch needs (ms), and the per-user token rate it allows."""
    mem = d2l.config_memory(cfg, L, 1)
    W, kv = mem['weights'], mem['kv_cache']  # bytes; KV of one sequence
    C, beta = specs.mem_gb * 1e9, specs.mem_bw_tbs * 1e12
    b_max = np.floor((mem_util * C - W) / kv)
    b_max = b_max.where(b_max >= 1)  # NaN: the weights alone do not fit
    floor_ms = (W + b_max * kv) / beta * 1e3
    return pd.DataFrame({'sweep_ms': C / beta * 1e3, 'b_max': b_max,
                         'floor_ms': floor_ms, 'user_tps_max': 1e3 / floor_ms})
```

我们对 Qwen3-8B、8,192 个词元的上下文，在十五块有片外内存并给出带宽的芯片上运行它。这样一条序列有 1.2 GB 缓存，是一块 Groq 芯片内存的五倍，因此只有 SRAM 的部件需要另一种计算，它跟在表后面。取 $\mu = 0.9$ 时，印出的下限大约是扫过时间的十分之九：对 A100 PCIe 卡，预期 23 ms，而满卡给出的是 25.7。

```{.python .input #accelerator-design-sweep-floor}
%%tab pytorch
L = 8192  # tokens per sequence
off_chip = specs[specs.mem_type != 'SRAM']
floor = d2l.sweep_floor(off_chip, cfg_8b, L).dropna()
d2l.show_table(floor.sort_values('floor_ms'), digits={'b_max': 0}, headers={
    'sweep_ms': 'sweep (ms)', 'b_max': 'b_max', 'floor_ms': 'floor (ms)',
    'user_tps_max': 'tokens/s per user'})
```

这些芯片在服务多少用户上相差将近八十倍，在服务每位用户有多快上相差不到三倍。装得下的批量从 RTX 4090 上的 4 条序列到 MI455X 上的 308 条。下限从 13.5 到 35 ms，也就是每位用户每秒 28 到 74 个词元。原因就在表本身。从 2020 年的 A100 到 2026 年的 Rubin GPU，设计者大致与容量同步地增加带宽，因此二者的商停在原处。他们没有这样做的地方，下限就移动了。两行 A100 共用一块裸片。80 GB 卡的内存是 40 GB 卡的两倍，带宽是它的 1.3 倍，它的下限却高出一半：按这个界限，更大的卡对每位用户反而更慢。

每秒四十个词元比任何人阅读都快。对一个在回答之前推理 10,000 个词元的模型，它就慢了，那位用户要等四分钟。

只有 SRAM 的芯片做相反的选择。它的扫过只要微秒，它的难处是容量：模型必须切成一块芯片大小的碎片。设一块芯片有 $S_c$ 字节 SRAM，其中比例 $\eta$ 可以装权重，其余装激活和缓冲区（buffer）。于是一个 $W$ 字节的模型占用 $N_c = \lceil W / (\eta S_c) \rceil$ 块芯片。一个词元依次穿过它们，若它在每一块里花时间 $t_\textrm{stage}$，它就花费 $N_c\, t_\textrm{stage}$ 芯片秒，租用价格再把它变成美元。我们取 $\eta = 0.8$。这是我们的假定，不是厂商的数字，单元格会把它印出来。

```{.python .input #accelerator-design-sram-chips-def}
%%tab pytorch
def sram_chips_needed(model_bytes, sram_bytes, eta=0.8):  #@save
    """Chips of sram_bytes each that hold model_bytes when a fraction eta
    of every chip is usable (the rest holds activations and buffers)."""
    return math.ceil(model_bytes / (eta * sram_bytes))
```

我们为 Qwen3-8B 和一个稠密的 70B 配置数芯片：Qwen3 的层设计配上 Llama 3 70B 的尺寸（80 层，宽度 8,192），合计 706 亿参数。

```{.python .input #accelerator-design-sram-chips}
%%tab pytorch
eta = 0.8  # usable fraction of each chip's SRAM
W_70b = d2l.config_memory(d2l.HW_SHAPES['dense-70b'], 1, 1)['weights']
for chip in ('Groq LPU', 'Cerebras WSE-3'):
    S_c = specs.loc[chip, 'mem_gb'] * 1e9
    for model, W in (('Qwen3-8B', W_8b), ('dense 70B', W_70b)):
        N_c = d2l.sram_chips_needed(W, S_c, eta)
        print(f'{model} ({W / 1e9:.0f} GB) on {chip} ({S_c / 1e9:g} GB '
              f'each, eta {eta}): {N_c} chip{"s" if N_c > 1 else ""}')
```

Qwen3-8B 占用 90 块 Groq 那种芯片，70B 配置占用 767 块。90 超过开篇的 72，是因为每块芯片只有 $\eta = 0.8$ 装权重。晶圆把第一个模型装在一块芯片上，第二个装在五块上。于是微秒级的扫过带着一份很长的零件清单：767 块芯片，以及它们之间的链路，只为了一个权重装得进一块 B200 内存的模型。这个设计放弃每块芯片的容量——GPU 在这方面最多——去换带宽——GPU 在这方面最少。GPU 厂商已经注意到了。2025 年 12 月，NVIDIA 取得了 Groq 推理（inference）技术的非独占许可。而 :citet:`He.Huang.Mu.ea.2025` 表明，把一个语言模型（language model）布置到一片晶圆上需要什么。

## 一块芯片的测量（Measurements of One Chip）
:label:`subsec_lm_hw_measure`

到目前为止的一切都来自规格表。规格表是厂商对最好情形的陈述，而服务器里的一块芯片，按它在那里遇到的时钟、温度和功率上限来跑。所以我们测量。对象是*这台机器*（the box）上的一张卡，本章这样称呼本书所依托的那台机器：一台 PCIe 服务器里的四张 RTX 4090 卡（:numref:`fig_pcie_topology`）。我们一级一级爬上 :numref:`subsec_hw-bytes` 的内存层次，然后是数制，并把每一个结果与它的规格表数字相比较。这类微基准（microbenchmark）是解剖一块 GPU 的既有办法 :cite:`Abdelkhalik.Arafa.Santhi.ea.2022,Luo.Fan.Li.ea.2024`。我们的小到可以在一本笔记本（notebook）里跑。

一次测量好不好，取决于它的规程，而我们的规程在本章每一节都相同，因此我们只陈述一次。一个计算核（kernel）先预热，然后在 GPU 上至少计时五次，我们保留中位数。每一组测量在三个分开的进程里跑。我们报告的数字是三个中位数的中位数，进程之间的散布，是两行之间的差别必须超过、我们才把它叫做差别的噪声。

下面的表和图展示这台机器上这样一次*记录运行*（recorded run）。当你执行一个单元格时，它在你的 GPU 上再测几个点，并用一行印出来，即*现场核对*（live check）：在 RTX 4090 上印与记录运行的最大差别，在任何其他 GPU 上印你的数值。我们不把关于硬件的任何主张建立在那一行上，但它教人谨慎。在本节里，它在记录运行的同一张卡上、另一天读到最高 8%，而这台机器里另一张 RTX 4090 在同样的时钟下，从它的 L2 缓存回答大约慢 10%。同一型号的卡并不是彼此的复制品，一张卡从一天到下一天也不是自己的复制品。进程之间的散布告诉我们一次运行里哪些行有差别。它并不向重复这次运行的读者许诺第二位数字。

最后，我们不固定这张卡的时钟。卡在每一种负载下自己选择时钟，因此每一个速率都与测得它时的时钟和功率一起记录。

先看对象本身。`env_fingerprint` 收集标识这张卡及其软件的东西。每一个测得的点都与这份记录一起写入日志。

```{.python .input #accelerator-design-fingerprint}
%%tab pytorch
env = d2l.env_fingerprint()
d2l.show_env(env)
```

有两行稍后要紧。450 W 的功率上限是一项设置：它可以在 150 到 510 W 之间移动。而这张卡可以选择的最高时钟 3.12 GHz，远高于 :numref:`subsec_hw-gpu` 计算规格表峰值时所用的 2.52 GHz。卡实际选择哪一个时钟取决于负载，我们会看到。PCIe 那一行显示通往主机的链路空闲在它最慢的一代。本节没有任何东西使用那条链路。

### 内存带宽（Memory Bandwidth）

我们从内存开始。两个计算核流过一个 fp32 数的数组：一次读取把它加总，一次复制把它写到第二个数组。复制把每一个字节搬两次，一次进来、一次出去，我们把两次都算上。不说清这一点时，引述的带宽会相差两倍。我们把*工作集*（working set），即数组的大小，从 256 KiB 变到 4 GiB，因为 :numref:`sec_perf_model` 警告过，小到能放进 L2 缓存的操作数可以超过 $\beta$。在这张卡上，L2 缓存有 72 MB（按卡自己的报告是 72 MiB）。这样的操作数超过 $\beta$ 多少，就是问题。速率对工作集的曲线，内存层次的每一级有一个台阶，我们把它叫做*带宽阶梯*（bandwidth ladder）。

小工作集需要一项预防。启动一个计算核要几微秒，这张卡在这段时间里本可以读完若干兆字节，因此对 256 KiB 只走一遍，计的会是启动。于是读取计算核在一次启动里对一个小数组走许多遍，合计至少 256 MiB。复制则从一张 *CUDA 图*（CUDA graph）重放，那是一串记录下来的计算核，运行时中间不回到 Python。

```{.python .input #accelerator-design-copy-bench}
%%tab pytorch
def hw_copy_bench(nbytes, kind='copy', repeats=20, graph=True):  #@save
    """Bandwidth (GB/s) of streaming nbytes of fp32 on the GPU: 'read'
    reads them `passes` times in one kernel (passes x nbytes moved), 'copy'
    copies them once (2 nbytes: read + write). Returns gbs, ms per call
    (median of repeats) and its MAD."""
    x = torch.empty(nbytes // 4, device='cuda').uniform_()
    if kind == 'read':
        passes = max(1, 2**28 // nbytes)  # at least 256 MiB per kernel
        fn, moved = (lambda: d2l.read_passes(x, passes)), passes * nbytes
    else:
        y = torch.empty_like(x)
        fn, moved = (lambda: y.copy_(x)), 2 * nbytes
    ms, mad = d2l._hw_stats(d2l._hw_time(fn, repeats, graph))
    return dict(gbs=moved / ms / 1e6, ms=ms, mad=mad)
```

`hw_bandwidth_ladder` 在各个工作集上跑这个函数，`plot_ladder` 画出速率并带上规格表那条线。预期右边有一个刚好低于 1,008 GB/s 的平台，左边有更快的东西。

```{.python .input #accelerator-design-ladder}
%%tab pytorch
ladder = d2l.hw_bandwidth_ladder(sizes=2**np.arange(18, 33),
                                 kinds=('read', 'copy'))
d2l.plot_ladder(ladder, specs,
                reference=d2l.hw_campaign_log('a100-microbench'))
```

在 1 GiB 以上，读取交出 950 GB/s，是规格表上 1,008 GB/s 的 94%，复制在读写都计入时交出 920 GB/s。对流式访问，规格表准到几个百分点以内。

图的左半边是规格表没有提到的。对 4 到 64 MiB 的工作集，读取跑到 5,000 GB/s，是 DRAM 速率的五倍：第一遍之后数组住在 L2 缓存里，通往内存的导线是闲着的。（印出的那一行对 4 到 36 MiB 取平均，即装得进缓存一半的那些大小。）悬崖出现在数组不再装得下的地方，对读取是在 64 到 128 MiB 之间。复制早一个台阶就掉下来，因为它需要源和目的同时在缓存里。

在 4 MiB 以下，两条曲线再次下降，原因不同。每一次复制都是自己的一个计算核，带着固定代价，小的复制藏不住它。读取只为启动付一次，但为了在小数组上让所有 SM 忙碌，我们的计算核给每一个更小的块，于是任何时刻在途的加载更少。当我们在下面测量延迟（latency）时，会看到在途的加载正是带宽由之构成的东西。读取曲线的左端，关于我们的计算核说得比关于缓存更多。

一个把工作集保持在几十 MiB 以下的计算核，看到的是一张带宽为规格表五倍的卡。记住这个数字。下一节就建在它上面。

输出的最后一行说，同样的测量还没有在 A100 上跑过；C-T2 是那次计划运行的代码。我们在本节末尾回到它。
<!-- campaign: lm-hw-a100-microbench-v1 -->

### 按数制的算术速率（Arithmetic Rate by Number Format）

现在看算术。两个 8,192 行和列的矩阵的一次乘积大约是一万亿次浮点运算，并且远在脊点之上，因此它的速度就是它所运行的那种格式的计算屋顶。我们在五种格式里给它计时。fp32 跑在普通运算单元上。tf32 跑在张量核心上，内存里是 fp32 的数，乘法器里是 10 位尾数（mantissa）。bf16 和 fp16 是两种 16 位格式，fp8 每个数存一个字节。:numref:`subsec_hw-gpu` 从这张卡的时钟推出它的规格表峰值：fp32 和 tf32 为 82.6 TFLOP/s，16 位格式为 165，fp8 为 330。它把最后一个数字叫做名义值，因为那一章里没有任何东西跑过它。这里我们跑它。

fp8 需要多一步。它的 E4M3 格式有一个符号、4 位指数和 3 位尾数，最大的值是 448。因此每个矩阵在舍入之前先除以一个尺度，使它最大的元素靠近 448，乘积之后再乘回两个尺度。我们从 :numref:`sec_lm_low_precision` 取量化器，并让 `torch._scaled_mm` 施加这些尺度。fp8 的张量核心存在于这张卡这一代以及更晚的卡上。在更老的 GPU 上，`hw_matmul_op` 拒绝这种格式，`hw_dtype_ladder` 跳过它并记录原因。

```{.python .input #accelerator-design-matmul-bench}
%%tab pytorch
def hw_matmul_op(m, n, k, dtype, device='cuda'):  #@save
    """A zero-argument (m x k) @ (k x n) product in a format: 'fp32',
    'tf32' (both FP32 storage), 'bf16', 'fp16', or 'fp8' (E4M3 with
    per-tensor scales through torch._scaled_mm, bf16 output; only on a GPU
    with fp8 tensor cores)."""
    if dtype == 'fp8' and not d2l.has_fp8_cores(device):
        raise ValueError(f'fp8 needs fp8 tensor cores (sm_89 or newer); '
                         f'{d2l.device_name(device)} has none')
    A = torch.randn(m, k, device=device)
    B = torch.randn(n, k, device=device)  # B.T is (k, n), column-major
    if dtype == 'fp8':
        (A8, s_A), (B8, s_B) = (d2l.fp8_quant(X, granularity='tensor')
                                for X in (A, B))
        return lambda: torch._scaled_mm(A8, B8.T, scale_a=s_A, scale_b=s_B,
                                        out_dtype=torch.bfloat16)
    store = {'fp32': torch.float32, 'tf32': torch.float32,
             'bf16': torch.bfloat16, 'fp16': torch.float16}[dtype]
    A, Bt = A.to(store), B.to(store).T
    return lambda: A @ Bt

def hw_matmul_bench(m, n, k, dtype, repeats=20, graph=True):  #@save
    """TFLOP/s of hw_matmul_op (2 m n k FLOPs per product): tflops, ms per
    product (median of repeats) and its MAD."""
    fn = hw_matmul_op(m, n, k, dtype)
    with d2l._hw_tf32(dtype == 'tf32'):
        ms, mad = d2l._hw_stats(d2l._hw_time(fn, repeats, graph))
    return dict(tflops=2 * m * n * k / ms / 1e9, ms=ms, mad=mad)
```

`hw_dtype_ladder` 在每种格式里把卡预热一秒，给乘积计时，并在它运行时记录 SM 时钟和板卡功率。预期 16 位速率靠近 165 TFLOP/s，fp8 靠近它的两倍。

```{.python .input #accelerator-design-dtype-ladder}
%%tab pytorch
dtypes = d2l.hw_dtype_ladder(n=8192,
                             formats=('fp32', 'tf32', 'bf16', 'fp16', 'fp8'))
```

bf16 达到 160 TFLOP/s，是规格表的 97%，fp8 达到 330，是它那个数字的 99%，并且是 bf16 速率的两倍。名义上的 fp8 数字是真的。连同 94% 的读取，这些是本节要紧的结果：在一次很大的运算上，这张卡交出它的规格表，上下几个百分点。散布那一列说出在这次运行里一行可以信到什么程度。三个进程最坏在 1.4% 以内相符，因此两行之间几个百分点的差别不是噪声。

有两行看起来不对：tf32 高于规格表，到 106%，fp32 远低于，到 55%。时钟那一列解释了第一行，对第二行只解释了不到一半。规格表峰值是某一个时钟上的速率，这里是 2.52 GHz。卡以 2.73 GHz 跑 tf32，在这个时钟上规格表峰值按比例变成 108%，它达到了 106%。它以 2.07 GHz 跑 fp32，在那里峰值按比例变成 82%，它达到了 55%。低时钟是功率预算在起作用。在这一行里，板卡抽取了 464 W，比任何其他行都多，并且略高于它 450 W 的上限，而到达上限的卡会降低时钟。时钟所允许的还有三分之一仍然不见。表没有说它去了哪里，一道练习接过这个问题。细节可以忘掉。习惯不能：没有时钟和功率的速率，是半次测量。

第三处古怪只解释了一半。bf16 和 fp16 共用一个规格表峰值，fp16 却落后 8 个点，150 对 160 TFLOP/s。一份性能分析显示，在这个尺寸上，库为 fp16 选择的计算核与为 bf16 选择的不同。在一次交替两种格式的单独运行里，这个计算核每个时钟周期做的工作略少，在同样时钟下抽取更多功率，而在时钟放开时，卡为 fp16 保持了更低的时钟。我们的表显示同样的差距，2.49 对 2.58 GHz，尽管一对时钟读数并不能证明它。这些效应合起来大约解释八个点里的五个。其余的去了哪里，我们没有测量。

表里缺一种格式。Blackwell 卡有 4 位数制的张量核心。这张卡没有，:numref:`sec_lm_low_precision` 在它上面模拟那些格式。下一个单元格在硬件存在的地方给一次原生 4 位乘积计时，走的是我们自己还没能在这样的卡上跑过的一条分支。在这台机器上它什么也不测，并印出两行说明这一点（`sm_89` 是这张卡的架构名，`sm_100` 和 `sm_120` 是 Blackwell 卡的）。

```{.python .input #accelerator-design-the-format-ladder-1}
%%tab pytorch
fp4 = d2l.hw_fp4_matmul(n=8192, formats=('nvfp4', 'mxfp4'))
```

### 片上内存与延迟（On-Chip Memory and Latency）

层次里还剩两级，两级都在芯片上。第一级是离算术最近的内存。在这张卡上，L1 缓存和计算核可以当作暂存空间使用的*共享内存*（shared memory），是每个 SM 一块 128 KB 的 SRAM，每个时钟周期交出 128 字节。因此，有 128 个 SM、时钟 2.6 GHz 时，这张卡至多能加载 $128 \cdot 128 \cdot 2.6 \times 10^9$ 字节每秒，即 43 TB/s。我们用一个每个 SM 反复读一小块的计算核来检验这个界限。它是一个普通循环，不是调过的计算核。

第二级是延迟，即第一个字节到达之前的时间。带宽计算核把它藏起来，因为它们成千上万次加载同时在途。要看见它，一个线程沿着一条指针链走，这条链被布置成穿过工作集的一个随机循环。每一次加载的地址是上一次的结果，因此没有两次加载重叠，每次加载的时间就是工作集所落入的那一级的延迟。

```{.python .input #accelerator-design-smem-latency}
%%tab pytorch
smem = d2l.hw_smem_bench()
lat = d2l.hw_latency_bench(sizes=2**np.arange(12, 31))
d2l.plot_latency(lat)
```

L1 交出 36 TB/s，是界限的 86%，将近 DRAM 速率的四十倍。延迟曲线有三级，台阶靠近两个缓存的大小：链装进一个 SM 的 L1 缓存时每次加载 17 ns，装进 L2 缓存时 98 ns，从 DRAM 则是 220 ns。

把带宽和延迟放在一起看。L2 只比 DRAM 快大约两倍，交出的字节却是五倍。而一个等每一次加载完成才发出下一次的线程，从 DRAM 每 220 ns 收到四个字节，也就是每秒 18 兆字节，而同一张卡流式传输是每秒 950 吉字节。两个速率之间五万倍的因子，就是流式计算核保持在途的那些加载：950 GB/s 乘以 220 ns，任何时刻大约有 210 KB 在途，正是 :numref:`subsec_hw-gpu` 用 Little 定律估计的那个量。它也是读取曲线左端的可能原因：在途加载很少的计算核受延迟约束，而不是受带宽约束。在 GPU 上，带宽是卡的性质，延迟则是程序不能提前发出加载时所承受的东西。

### 规格表与测量（Datasheet and Measurement）

记录运行的最后一个单元格把每一级放到它的参照旁边。

```{.python .input #accelerator-design-datasheet-vs-measured}
%%tab pytorch
d2l.datasheet_vs_measured(specs.loc['RTX 4090'], ladder, dtypes, smem, fp4)
```

L2 那一行没有参照，因为没有厂商公布过，L1 那一行的参照是我们算出的界限，如表的脚注所说。规格表是设计，测量是校准。规格表有数字的地方，这张卡的校准对流式访问以及 bf16 和 fp8——这块部件用来训练和服务的格式——落在几个百分点以内。规格表沉默的地方，测量发现得最多：缓存值五倍和四十倍的带宽。

### A100 上的同样测量（The Same Measurements on an A100）
:label:`subsec_lm_hw_a100_twin`

这一部分更大的实验是为数据中心芯片设计的，即 40 GB 的 A100 PCIe 卡，它的行已经出现在平面和下限表里。它在每一份预算上都与 RTX 4090 不同：用 HBM 代替 GDDR，1,555 GB/s；108 个 SM；40 MB 的 L2 缓存；250 W 的上限；并且没有 fp8 的张量核心。我们还没有在它上面跑过本节的测量。在跑过之前，下面的单元格只印规格表那一列。
<!-- campaign: lm-hw-a100-microbench-v1 -->

```{.python .input #accelerator-design-a100-twin}
%%tab pytorch
d2l.datasheet_vs_measured(specs.loc['A100 PCIe 40 GB'],
                          d2l.hw_campaign_log('a100-microbench'))
```

下面是我们的预测，写出来是为了让那次运行能够证明我们错了。流式读取至少达到规格表的 85%，大约 1,320 GB/s 或更多；RTX 4090 达到了它自己那个数字的 94%。小工作集以该速率的若干倍被读取，平台结束得比 RTX 4090 更早，后者的读取一直保持到 64 MiB。它在哪里结束，我们只作宽松的预测。A100 的 L2 缓存分成两个分区，各自服务接到它上面的 SM。若两个分区都装下整个数组，平台在 20 MB 附近结束；若各自装自己的一半，则在 40 附近。格式表没有 fp8 行，并记录这张卡没有 fp8 张量核心。在一张 40 GB 的 A100 PCIe 卡上跑一次本节的微基准，就能裁定全部三点。低于 85% 的读取，会让我们先去看卡的时钟和卡上的其他进程，然后才相信它。在这次运行存在之前，RTX 4090 的任何数字都不能代替 A100 的数字。
<!-- campaign: lm-hw-a100-microbench-v1 -->

无论 A100 返回什么，两张表描述的都是最善意的情形：对一个大数组做一次运算，用硬件喜欢的格式。一次矩阵乘积达到了规格表的 97%。注意力（attention）是两次乘积，中间夹着一个 softmax，而一个把它们一个接一个跑的库，会把每一个得分（score）写到内存再读回来。一个计算核必须做什么，才能保住那 97%？:numref:`sec_lm_kernels` 接过这个问题。

## 小结

一块芯片是裸片面积、功率和封装边缘的一份预算，它的规格表记录预算如何被花掉：面积花在算术和片上 SRAM 上，边缘花在内存堆叠和链路通道上。规格表数字的三个比值，在任何程序在它上面跑之前就给一块部件定位：脊点 $P / \beta$、扫过时间 $C / \beta$，以及每浮点运算的链路字节。扫过时间是任何填满芯片的模型一次解码步时间的下限，对每一种批量大小、对张量并行下任意数目的芯片都成立。在十五块有片外内存的芯片上，这个下限在 90% 内存时停在 13.5 到 35 ms 之间，而只有 SRAM 的芯片以微秒扫过，一个模型需要几十到几百块芯片。在一次很大的运算上，一张 RTX 4090 把规格表交到几个百分点以内：在我们的记录运行里，带宽的 94%，以及 bf16 和 fp8 峰值的 97% 到 99%。它的 L2 缓存以 DRAM 速率的五倍服务几十 MiB 的工作集。A100 上的同样测量是一个预测，一次运行将裁定它。

## 练习

1. **混合专家的下限。** 一个混合专家模型有 $W_s$ 字节的共享权重，以及 $E$ 个各 $W_e$ 字节的专家（expert），每个词元使用其中 $K$ 个。
    1. 写出一条 $L$ 个词元的序列的步时间下界，并在 $W_s + E W_e$ 填满这张卡时把它与 $C / \beta$ 相比较。
    1. 一个 $b$ 个词元的批量把每个词元均匀随机地路由到 $K$ 个专家。证明这一步所读专家的期望数目是 $E \bigl(1 - (1 - K/E)^b\bigr)$，并写出该批量的步时间界限。
    1. 对 $E = 128$ 和 $K = 8$，在哪个批量大小上一步会读一半专家？这对服务许多用户的一张满卡的下限说明什么？
   :exlabel:`ex_lm_hw_accel-moe-floor`

1. **给大模型的一片晶圆。** Qwen3-235B-A22B 有 2,350 亿参数，其中一个词元使用 220 亿。
    1. 在 bf16、$\eta = 0.8$ 下，多少片 44 GB 的晶圆装得下它？多少块 0.23 GB 的芯片？
    1. 假定一个词元在一块芯片上花的时间与它在那里读的字节成正比。把这个模型每个词元的芯片秒，与同样总大小的一个稠密模型的相比较。
    1. 在 $\mu = 0.9$ 下，多少块 80 GB 的 GPU 装得下同样的权重？按上一道练习，为什么它们服务一位用户可以比扫过时间所暗示的更快？
   :exlabel:`ex_lm_hw_accel-wafer`

1. **手算下限。** 对 Qwen3-8B 使用 $W = 16.4$ GB 和 $k_\textrm{KV} = 144$ KiB。
    1. 在 $L = 8{,}192$ 和 $\mu = 0.9$ 下求 RTX 4090 的 $b_\textrm{max}$。它那一行印出 21.0 ms 的下限，尽管 $0.9 \cdot 23.8 = 21.4$ ms。缺掉的 0.4 ms 从哪里来，表里哪些芯片这个差距最大？
    1. 在 $\mu = 0.9$ 下，一张 RTX 4090 装得下的单条序列最长上下文是多少，那里的步时间界限是多少？
    1. 把权重量化到 4 位。一张满的 RTX 4090 的下限会变吗？什么会变，独自拥有这张卡的用户得到什么？
   :exlabel:`ex_lm_hw_accel-floor-by-hand`

1. [code] **半峰值工作集。** :numref:`subsec_hw-bytes` 把 $n$ 字节的一次传输建模为 $t(n) = \alpha + n / \beta$，它在 $n_{1/2} = \alpha \beta$ 处达到峰值带宽的一半。
    1. 在你的 GPU 上对 $n$ 从 4 KiB 到 256 MiB 给 `d2l.hw_copy_bench(n, 'copy', graph=False)` 计时，并对 L2 边缘以下的尺寸拟合 $\alpha$ 和 $\beta$。$n_{1/2}$ 是多少？
    1. 用 `graph=True` 重做。两个参数里哪一个变了，为什么？
    1. 在哪个张量（tensor）尺寸以下，框架（framework）里的一次逐元素（elementwise）运算花在启动上的时间多于花在字节上的时间？
   :exlabel:`ex_lm_hw_accel-half-peak`

1. [code] **两个方向。** `d2l.chip_specs()` 的 `scaleup_gbs` 列按厂商印出的样子存放链路带宽。
    1. 对照 :numref:`tab_gpu_specs` 核对 H100 和 B200 两行的数字是两个方向之和，并计算两块芯片在一个方向上的每浮点运算链路字节。
    1. 在张量并行下，芯片至少在每一层把它们的部分结果加一次。对解码步里的每一条序列，一块芯片于是送出一个模型宽度的向量，对 Qwen3-8B 是 bf16 下的 4,096 个数。估计一块芯片在一步里为一条序列送出的字节，并与它从内存读的字节相比较。这样一步是否受链路带宽限制？链路还有什么可能限制它？
    1. 表里哪些行，你无法从来源页判断那个数字是否是两个方向之和？
   :exlabel:`ex_lm_hw_accel-directions`

1. **规格表时钟上的速率。** 格式表印出每一次乘积运行时的 SM 时钟，规格表峰值假定 2.52 GHz。
    1. 正文把 tf32 和 fp32 的规格表峰值按比例换到它们那一行的时钟。对 bf16、fp16 和 fp8 做同样的事，并重新计算比例。哪些差距缩小、哪些增大，bf16 与 fp16 之间的差距怎样？
    1. 对 fp32，时钟所允许的还有三分之一仍然不见。提出一次测量，把让运算单元闲着的计算核，与等待内存的计算核区分开。
    1. 为什么把测得的速率按比例换到 2.52 GHz 再引述那些数字是错的？
   :exlabel:`ex_lm_hw_accel-clock`

1. [code] **用数字看缓存。**
    1. 从测得的速率和延迟，计算使 DRAM 和 L2 保持在其带宽上的在途字节，并把两者都表示成每个 SM 的 4 字节加载。
    1. 预测一次复制离开你的 GPU 的 L2 缓存时的工作集（芯片表的 `notes` 列给出它所覆盖芯片的缓存大小），并用 `d2l.hw_copy_bench` 在边缘两侧各取几个尺寸核对这个预测。
    1. 若你的驱动程序允许你读性能计数器（我们的需要管理员权限），在边缘两侧各取一个工作集，在 Nsight Compute 下跑一遍读取，并把它报告的 L2 命中率与两个平台相比较。
   :exlabel:`ex_lm_hw_accel-cache`

1. **本版之后的一块芯片。** 选一块 2026 年 11 月之后发布的加速器，只根据它的规格表为它加一行。
    1. 规格表给出五个数字中的哪些，哪些是稠密的，哪些是方向或裸片之和？
    1. 把这块芯片放到平面上，并为 Qwen3-8B 计算它在下限表里的那一行。
    1. 它的设计者把哪一份预算花得与它所替换的部件不同，为的是哪一种工作负载（workload）？
   :exlabel:`ex_lm_hw_accel-new-chip`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §22.1]{.kicker}

加速器设计<br>**面积、功率与边缘 · 内存的种类 · 脊点 · 扫过时间 · 解码下限 · 一张卡的测量**
:::
:::

::: {.slide title="哪一块芯片解码 Qwen3-8B 最快？"}
[问题]{.kicker}

一位用户，一次一个词元。每个词元把全部 16.4 GB 的 bf16 权重读一遍，因此一个词元至少要 $W / \beta$。

@!accelerator-design-three-chips

::: {.d2l-note}
将近 5 倍的 FLOP/s 给出的解码速率还不到两倍：速率跟着带宽这一列走。SRAM 芯片最快，至少要 72 块芯片，每块 3 µs。
:::
:::

::: {.slide title="一块芯片是面积、功率与边缘的一份预算"}
[想法]{.kicker}

规格表上的每一个数字，都记录设计者如何花掉三份预算中的一份。

| 预算 | 极限 | 花在 | 它设定的规格表数字 |
|---|---|---|---|
| 裸片面积 | 一个光刻场，大约 858 mm² | 矩阵单元、SRAM、PHY、控制 | 峰值 FLOP/s、缓存大小 |
| 功率 | 每芯片瓦数（250 到 1,400 W）以及每机架 | 算术与搬动字节 | 一种负载能保持的时钟 |
| 封装边缘 | 焊球间距；每封装的裸片数 | 内存堆叠、SerDes 通道 | 内存带宽与容量、链路带宽 |

- 每一 mm² 的缓存都不算任何东西：RTX 4090 有 88 MB 缓存，旁边是 24 GB 内存，H100 的缓存是它内存的千分之一。
- 边缘改进得最慢；B200 用第二块裸片把它加倍。
:::

::: {.slide title="加速器可以使用的几种内存"}
[接到边缘上的东西]{.kicker}

没有哪一种在所有事情上都最好。每一种在一件事情上最好，每 GB 成本从顶行到底行下降。

| 内存 | 带宽 | 容量 | 最擅长 |
|---|---|---|---|
| 裸片上的 SRAM | 每芯片 80 TB/s | 每芯片 0.23 GB | 不靠边缘的带宽 |
| HBM | 每芯片 1.6–23 TB/s | 40–432 GB | 每 mm 边缘的带宽 |
| GDDR | 每卡 1.0–1.8 TB/s | 24–32 GB | 用普通封装得到的带宽 |
| LPDDR | 两块 CPU 最高 1 TB/s | — | 每瓦的容量和带宽 |
| DDR | 每个插槽大约 0.5 TB/s | 几百 GB | 每美元的容量，可更换 |
:::

::: {.slide title="HBM 靠线的根数取胜，不靠线的速度"}
[带宽 = 线的根数 × 每根线的速率]{.kicker}

到 HBM3e，一叠有 1,024 根数据线（HBM4：2,048）。带宽除以堆叠数再除以 1,024，就是一根线的速率，输出把它叫做一个引脚。

@accelerator-design-hbm-stack

::: {.d2l-note}
RTX 4090 的 GDDR：384 根线，每根 21 Gb/s。H100 的 HBM：5,120 根线，每根 5.2 Gb/s。从 H100 到 B200：堆叠贡献 1.6 倍，速率贡献 1.5 倍，而这些堆叠需要第二块裸片的边缘。
:::
:::

::: {.slide title="五个规格表数字，三个比值"}
[读一张规格表]{.kicker}

这些数字：峰值速率 $P$、内存带宽 $\beta$、容量 $C$，以及纵向扩展和横向扩展的链路带宽。它们的比值说出一个设计偏向什么。

| 比值 | 含义 | RTX 4090 | H100 |
|---|---|---|---|
| 脊点 $R = P / \beta$ | 每读一个字节可用的浮点运算 | 164 FLOP/字节 | 295 FLOP/字节 |
| 扫过时间 $C / \beta$ | 把全部内存读一遍的时间 | 23.8 ms | 23.9 ms |
| 每浮点运算的链路字节 | 一块芯片能告诉邻居多少 | PCIe，每个方向 32 GB/s：每 5,200 次浮点运算 1 字节 | NVLink，每个方向 450 GB/s：每 2,200 次浮点运算 1 字节 |

- 一块 H100 在把一个字节送给邻居的时间里，读自己内存的七个字节。
- GB 除以 TB/s 就是毫秒。
:::

::: {.slide title="规格表里的三个陷阱"}
[易错处]{.kicker}

- **稠密还是稀疏。** 一个 “with sparsity” 的速率是稠密速率的两倍，并假定一半权重为零。A100 把 312 和 624 TFLOP/s 并排印出。
- **两个方向。** 一条链路被写成两个方向之和：H100 的 NVLink 的 900 GB/s 是每个方向 450 GB/s。
- **多块裸片。** 内存带宽是各裸片之和。每块裸片以属于自己的份额读自己的堆叠，邻居的只能经裸片之间的链路来读。

::: {.d2l-note .warn}
把稠密和稀疏的数字混在一起是最常见的错误。页面什么都没说的地方，让单元格空着：我们为 Groq LPU 引用的那一页没有 FLOP/s 数字。
:::
:::

::: {.slide title="设计平面：脊点对扫过时间"}
[一次看全部芯片]{.kicker}

::: {.cols .vc}
::: {.col}
- **向上：** 每读一个字节更多浮点运算，为训练和预填充。
- **向左：** 更短的扫过，为解码。
- **标记面积：** 内存容量。
- 每一块有片外内存的部件：15 到 39 ms。只有 SRAM 的部件：2 到 3 µs，在下方的带里。

::: {.d2l-note}
这里没有任何东西是测出来的。一块芯片的位置是关于它规格表的事实。
:::
:::

::: {.col .fig .big}
@!accelerator-design-ratios-plane
:::
:::
:::

::: {.slide title="一张满卡每次扫过完成一步"}
[扫过时间下限]{.kicker}

对 $b$ 条各 $L$ 个词元的序列，一步把权重读一次，并读每条序列的缓存，每个词元 $k_\textrm{KV}$ 字节：

$$t_\textrm{step} \;\ge\; \frac{W + b L k_\textrm{KV}}{\beta}$$

同样这些字节必须装得下，$W + b L k_\textrm{KV} \le C$，运营者一直加序列直到卡满：

$$t_\textrm{step} \;\ge\; \frac{C}{\beta}$$

::: {.d2l-note .rule}
模型、批量和上下文消掉。A100 PCIe 40 GB：40 GB 在 1.555 TB/s 下是每步 25.7 ms，每步一个词元时每位用户至多每秒 39 个词元。
:::
:::

::: {.slide title="更多芯片并不降低下限"}
[张量并行]{.kicker}

- $c$ 块芯片持有每一个权重矩阵的切片：$cC$ 字节，以 $c\beta$ 读取。
- $cC / (c\beta) = C / \beta$：八块 A100 以八倍带宽扫过八倍内存，仍到达同样的 26 ms。
- 更多芯片服务更多用户或更大的模型，更小的权重给更多序列腾出空间。两者都不让一位用户更快：一张满卡每步读 $C$ 字节。

| 补救 | 例子 | 效果 |
|---|---|---|
| 扫过更短的芯片 | 裸片上的 SRAM | 更低下限 |
| 留空的内存 | Qwen3-8B 独自放在一块 H100 上：至少 4.9 ms | 更低下限 |
| 跳过权重的模型 | 混合专家 | 更低下限 |
| 每步若干词元 | 推测解码 | 同样下限，每次扫过更多词元 |
:::

::: {.slide title="各芯片上的下限：Qwen3-8B，8,192 个词元"}
[十五块芯片，内存的 90%]{.kicker}

装得下的批量从 4 到 308 条序列，将近 80 倍。每步时间相差不到 3：从 2020 到 2026，带宽大约与容量增长得一样快。

| 芯片 | 扫过（ms） | $b_\textrm{max}$ | 下限（ms） | 每位用户词元/秒 |
|---|---|---|---|---|
| R200（Rubin） | 15.0 | 201 | 13.5 | 74.1 |
| RTX 5090 | 17.9 | 10 | 15.9 | 63.0 |
| MI455X | 18.5 | 308 | 16.7 | 60.0 |
| RTX 4090 | 23.8 | 4 | 21.0 | 47.5 |
| H100 SXM | 23.9 | 46 | 21.5 | 46.6 |
| A100 PCIe 40 GB | 25.7 | 16 | 23.0 | 43.5 |
| A100 SXM 80 GB | 39.2 | 46 | 35.3 | 28.3 |
:::

::: {.slide title="只有 SRAM 的芯片：微秒级扫过，许多芯片"}
[相反的选择]{.kicker}

一个 $W$ 字节的模型占用 $N_c = \lceil W / (\eta S_c) \rceil$ 块各 $S_c$ 字节的芯片，一个词元花费 $N_c\, t_\textrm{stage}$ 芯片秒。

@accelerator-design-sram-chips

::: {.d2l-note}
$\eta = 0.8$ 是我们的假定。767 块芯片以及它们的链路，只为了一个权重装得进一块 B200 内存的模型。
:::
:::

::: {.slide title="测量一块芯片：规程"}
[从规格表到测量]{.kicker}

- 预热，在 GPU 上计时，保留中位数。三个进程：报告中位数的中位数；它们的散布是差别必须超过的噪声。
- 表展示一次记录运行；每个单元格在你的 GPU 上加上现场核对。这里它读到最高 8%，另一张 RTX 4090 从 L2 回答慢 10%。
- 时钟不固定：每一个速率都与时钟和功率一起记录。

@!accelerator-design-fingerprint
:::

::: {.slide title="内存带宽：DRAM 到 94%，L2 到五倍"}
[内存]{.kicker}

::: {.cols .vc}
::: {.col}
- **DRAM 读取**，1 到 4 GiB：950 GB/s，规格表 1,008 GB/s 的 94%。
- **复制：** 920 GB/s，读写都计入。
- **L2**，4 到 64 MiB：5,000 GB/s，DRAM 的五倍。
- 复制早一个台阶离开 L2：源和目的必须都装得下。
:::

::: {.col .fig .big}
@!accelerator-design-ladder[out=2]
:::
:::
:::

::: {.slide title="按格式的算术：bf16 到 97%，fp8 到 99%"}
[算术]{.kicker}

每种格式里两个 8,192 乘 8,192 矩阵的一次乘积，以及它运行时的时钟和功率。

@!accelerator-design-dtype-ladder

::: {.d2l-note}
fp8 以 bf16 速率的两倍运行。在一次很大的乘积上，这张卡交出它的规格表，上下几个百分点。没有 4 位那一行：这张卡没有 4 位张量核心，Blackwell 卡有。
:::
:::

::: {.slide title="没有时钟的速率是半次测量"}
[读时钟那一列]{.kicker}

规格表峰值是某一个时钟上的速率，这里是 2.52 GHz。卡按负载选择时钟。

| 格式 | 占规格表 | 时钟与功率 | 读法 |
|---|---|---|---|
| tf32 | 106% | 2.73 GHz | 在这个时钟上峰值按比例变成 108% |
| fp32 | 55% | 2.07 GHz，464 W | 在 450 W 上限；时钟允许 82%，其余仍未解释 |
| bf16 | 97% | 2.58 GHz | fp16 的参照 |
| fp16 | 89% | 2.49 GHz | 更低时钟上的另一个库计算核：8 个点里的 5 个；其余未测量 |
:::

::: {.slide title="L1 加载与每一级的延迟"}
[片上内存]{.kicker}

::: {.cols .vc}
::: {.col}
- **L1：** 36 TB/s，43 TB/s 界限的 86%（128 个 SM，每时钟 128 字节，2.6 GHz）。
- **一个追逐指针的线程：** L1 里 17 ns，L2 里 98 ns，DRAM 里 220 ns。
- 每 220 ns 四个字节是 18 MB/s；流式是 950 GB/s。五万倍的因子是在途的加载，大约 210 KB。
:::

::: {.col .fig .big}
@!accelerator-design-smem-latency[out=2]
:::
:::
:::

::: {.slide title="一张 RTX 4090 上的规格表与测量"}
[校准]{.kicker}

规格表是设计，测量是校准。

@!accelerator-design-datasheet-vs-measured

::: {.d2l-note}
没有厂商给出 L2 速率，L1 的参照是算出的界限。规格表省略的缓存，值 DRAM 速率的 5 倍和大约 40 倍。
:::
:::

::: {.slide title="待定：A100 上的同样测量"}
[一个待核对的预测]{.kicker}

尚未运行。在一张 A100 PCIe 40 GB 上跑一次这些微基准，就能裁定每一行，RTX 4090 的任何数字都不能代替 A100 的。

| 量 | 规格表 | 预测 |
|---|---|---|
| 流式读取 | 1,555 GB/s | 至少它的 85%：1,320 GB/s 或更多 |
| 从 L2 读取 | 40 MB 的 L2，两个分区 | DRAM 速率的若干倍；平台在 20 到 40 MB 之间结束 |
| bf16、tf32、fp32 | 312、156、19.5 TFLOP/s | 这次运行测量这些比例 |
| fp8 | 没有张量核心 | 没有这一行 |
:::

::: {.slide title="核对：下限、芯片数与在途字节"}
[核对]{.kicker}

1. 一个模型填满一张读 2.039 TB/s 的 80 GB 卡。一位用户每秒能得到多少词元？在八张这样的卡上呢？
2. 在 $\eta = 0.8$ 下，多少块 0.23 GB 的芯片装得下 16.4 GB 权重？
3. 一张卡流式传输 950 GB/s，并在 220 ns 里回答一次有依赖的加载。它流式传输时有多少字节在途？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** (1) $80 / 2.039 = 39.2$ ms 每步，因此每步一个词元时每秒 25.5 个词元，一张卡或八张卡都一样。
(2) $16.4 / (0.8 \cdot 0.23) = 89.1$，因此 90 块芯片。
(3) 大约 210 KB。
:::
:::
:::

::: {.slide title="小结：规格表说了什么、省略了什么"}
[要点]{.kicker}

| 问题 | 回答 | 数字 |
|---|---|---|
| 一块芯片是什么？ | 面积、功率与边缘的一份预算 | 每个光刻场 858 mm²；每叠 HBM 1,024 根线 |
| 一块部件坐在哪里？ | 脊点 $P / \beta$、扫过 $C / \beta$、每浮点运算的链路字节 | 117–313 FLOP/字节；15–39 ms |
| 一块满芯片解码有多快？ | 每次扫过一步，任意批量、任意芯片数 | 每步一个词元时每位用户 28–74 词元/秒 |
| 只有 SRAM 的芯片改变什么？ | 微秒级扫过，许多芯片 | 90 和 767 块芯片 |
| 一张卡交出它的规格表吗？ | 在一次很大的运算上，是 | 读取 94%，bf16 97%，fp8 99% |
| 规格表省略什么？ | 缓存 | L2 五倍，L1 大约四十倍 DRAM |
:::
