# 计算核、瓦片与融合（Kernels, Tiles and Fusion）
:label:`sec_lm_kernels`

本书到目前为止最快的代码是别人写的。在 :numref:`sec_attention-at-scale` 里，我们推出了分块的在线 softmax（online softmax），把它写成对键（key）的分块做 Python 循环，然后给框架（framework）的融合 FlashAttention 计算核（kernel）计时，对照我们的循环，却没有打开它。在 :numref:`sec_compilation` 里，我们看着编译器（compiler）把一串逐元素（elementwise）运算并成一个计算核，并读到像 FlashAttention 这样的分块计算核仍然是手写的。上一节给了我们终于往里看的理由。它发现，一次很大的矩阵乘积跑到卡的规格表（datasheet）速率的 97%。注意力（attention）是两次矩阵乘积，中间夹着一个 softmax。它保住那 97% 吗？保住它的代码长什么样？

让我们取 :numref:`sec_lm_reference_model` 参考模型的一层注意力——一个有 1.38 亿参数（parameter）的解码器（decoder）——在 4,096 个词元（token）的序列上，用三种方式计算它：用我们的循环，用交给 `torch.compile` 的同一个循环，以及用库的融合计算核。三者做同样的算术，并在舍入以内返回同样的数。它们花的时间并不相同。最慢的大约是最快的 75 倍。上一节芯片表里最快的芯片，NVIDIA 的 Rubin GPU，在 16 位算术上比我们的消费级卡快 24 倍。一张卡上的三个程序，相差的倍数是那两块芯片的三倍。

解释这个差别的想法是*瓦片*（tile）。一个快的计算核把它的操作数切成小到能坐进芯片自己内存里的瓦片，它的速度由每一个字节从进入那块内存到离开之间参与多少算术来决定。我们对矩阵乘积的一块瓦片计算这个量，那里只要两行。然后我们用 Triton :cite:`Tillet.Kung.Cox.2019`——一种嵌在 Python 里的计算核语言——写出两个计算核：一个归一化（normalization）层用来学这门语言，以及注意力计算核本身，我们让它与库的计算核对赛。最后我们问，这些里有多少是编译器替我们做的。

```{.python .input #kernels-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #kernels-extras}
%%tab pytorch
import pandas as pd
import triton
import triton.language as tl
```

## 注意力的三种写法（Three Versions of Attention）
:label:`subsec_lm_hw_three_ways`

我们需要两种注意力形状。参考模型有 18 层，宽度 768。每一层有 12 个维度 64 的查询（query）头（head），每三个共享 4 个键值（key–value）头中的一个。这就是 :numref:`sec_kv-cache-reduction` 的分组查询注意力（grouped-query attention），我们给模型一个 8 条序列的批量（batch）。

Qwen3-8B，上一节的开放模型，有 32 个查询头和 8 个维度 128 的键值头，它的一条序列就足以让一张卡忙碌。两种形状都在 4,096 个词元上跑。`attention_shapes` 把它们印出来。它最后两列数一个键值头的键和值（value），以字节计，以及占该单元格所运行 GPU 的 L2 缓存的比例。

```{.python .input #kernels-shapes}
%%tab pytorch
specs = d2l.chip_specs()
R = d2l.r2_config('r2').arch  # the reference model's architecture
cfg_8b = d2l.hw_config('Qwen/Qwen3-8B')
shapes = {'reference': (R, 8), 'Qwen3-8B': (cfg_8b, 1)}  # (config, batch)
seq = 4096  # tokens per sequence
d2l.attention_shapes(shapes, seq,
                     l2_bytes=torch.cuda.get_device_properties(0).L2_cache_size)
```

一个头的键和值，对参考模型占 1 MiB，对 Qwen3-8B 占 2 MiB，是 72 MiB 缓存的几个百分点。

现在回想 :numref:`sec_attention-at-scale` 的在线 softmax。对每一个查询，它保持三个运行中的统计量：到目前为止见到的最大得分（score）$m$，得分的指数 $e^{a_j - m}$ 之和 $s$，以及由它们加权的值之和 $\mathbf{o}$。当一块新的得分 $a_j$ 连同它的值 $\mathbf{v}_j$ 到来时，最大值可能升高，已经累加的东西就被重新缩放：

$$
\begin{aligned}
m' &= \max\big(m, \max\nolimits_j a_j\big), \\
s' &= s\, e^{m - m'} + \sum\nolimits_j e^{a_j - m'}, \\
\mathbf{o}' &= \mathbf{o}\, e^{m - m'} + \sum\nolimits_j e^{a_j - m'}\, \mathbf{v}_j.
\end{aligned}
$$

最后一块之后，$\mathbf{o} / s$ 就是这个查询的注意力输出，得分矩阵的任何一行都从未需要完整出现。本节注意力的每一种写法都跑这个循环。它们只在循环运行时得分住在哪里上不同。

我们的第一种写法是 :numref:`subsec_attn-chunked` 的 `chunked_attention`，扩展到批量和分组的头。它以 512 个键为一块走过键。共享一个键值头的查询头被叠成对着它的行，因此没有键被复制。每一块的两次乘积在张量核心（tensor core）上以 bf16 运行，得分和三个统计量保持在 fp32。

```{.python .input #kernels-chunked-attention}
%%tab pytorch
def chunked_causal_attention(q, k, v, chunk=512):  #@save
    """Exact causal attention of q (B, H, N, d) against k and v
    (B, H_kv, N, d), one chunk of keys at a time with the online softmax;
    the H // H_kv query heads sharing a key-value head are stacked as rows
    against it (GQA without copying k and v)."""
    B, H, N, d = q.shape
    H_kv = k.shape[1]
    Q = q.reshape(B, H_kv, H // H_kv * N, d)  # a group's queries as rows
    pos_q = torch.arange(N, device=q.device).repeat(H // H_kv)[:, None]
    lowest = torch.finfo(torch.float32).min
    m = torch.full((B, H_kv, Q.shape[2], 1), lowest, device=q.device)
    s = torch.zeros_like(m)
    O = torch.zeros(Q.shape, device=q.device)
    for start in range(0, N, chunk):
        Kc, Vc = k[:, :, start:start + chunk], v[:, :, start:start + chunk]
        pos_k = torch.arange(start, start + Kc.shape[2], device=q.device)
        a = (Q @ Kc.transpose(-2, -1)).float() / math.sqrt(d)
        a.masked_fill_(pos_k > pos_q, lowest)
        m_new = torch.maximum(m, a.amax(-1, keepdim=True))
        scale = torch.exp(m - m_new)  # rescale the past
        P = torch.exp(a - m_new)
        s = s * scale + P.sum(-1, keepdim=True)
        O = O * scale + (P.to(Vc.dtype) @ Vc).float()
        m = m_new
    return (O / s).to(q.dtype).view(B, H, N, d)
```

现在对赛。`time_attention` 在参考形状上给每一种写法计时，并数一次调用启动多少个计算核。库的计算核经由 `F.scaled_dot_product_attention` 到达，表里缩写为 SDPA，`sdpa_causal` 确保回答的是 FlashAttention 计算核，而不是回退实现。

速率数的是*有用的*浮点运算（FLOP）。对一条 $L$ 个词元的序列和维度 $d_h$ 的头，完整得分矩阵的两次乘积每个头要 $4 L^2 d_h$ 次浮点运算，而因果查询只需要对角线以下的那一半，因此我们对每个头、每条序列记 $2 L^2 d_h$（表的脚注把 $L$ 写成 $N$）。算出被掩码（mask）的得分再丢掉的写法，不为它们得分。对 8 条序列和 12 个维度 64 的头，一次调用做 $2 \cdot 8 \cdot 12 \cdot 4{,}096^2 \cdot 64$ 次有用的浮点运算，大约 206 GFLOP，因此一次花 1 ms 的调用会跑到 206 TFLOP/s。本节每一个速率都可以这样核对。

与本章各处一样，表是本书所依托的那台机器上一张 RTX 4090 的记录运行（recorded run），最后一行在你的 GPU 上重复其中两次计时，作为现场核对（live check）（:numref:`subsec_lm_hw_measure` 描述规程）。

```{.python .input #kernels-three-ways}
%%tab pytorch
q, k, v = d2l.attention_inputs(R, batch=8, seq=seq)
ways = d2l.time_attention({
    'chunked': d2l.chunked_causal_attention,
    'compiled': torch.compile(d2l.chunked_causal_attention),
    'SDPA': d2l.sdpa_causal}, q, k, v)
```

循环大约要 105 ms，编译后的循环 18 ms，库的计算核 1.4 ms：第一和最后之间大约 75 倍，同一张卡上同样的算术。以有用的浮点运算计，三者大约跑到 2、11 和 146 TFLOP/s，而规格表说 165。最后一列显示变了什么。循环每次调用启动 167 个计算核，编译后的循环 19 个，库一个。

很容易把责任推给启动。它们是较小的那一部分：按 :numref:`subsec_hw-bytes` 为一次即时（eager）运算报告的 10 到 100 µs 主机（host）时间，167 次启动至多解释 105 ms 的六分之一。更大的那一部分是那些计算核各自对内存做了什么。这个批量的一块得分有 $8 \cdot 4 \cdot 12{,}288 \cdot 512$ 个元素，在 fp32 下是 0.8 GB，循环体里几乎每一个计算核都从卡的内存读这样一个数组、写一个，或两者都做。数一数遍数（练习 :exref:`ex_lm_hw_kernels-traffic`），每块大约 11 GB，每次调用 90 GB。按上一节为这张卡测得的 950 GB/s，搬 90 GB 要 95 ms。这个循环实际上是一个搬得分的程序，顺带做一点算术。

这就是 :numref:`sec_attention-at-scale` 的诊断：分块给循环分配的内存封了顶，却不改变它的访存量（memory traffic）。融合计算核算出同样的得分，却一个也不送到内存。它怎样做到这一点？我们能自己写出这样的计算核吗？若能，是什么让它在一张规格表写着 165 的卡上停在 146 TFLOP/s？

## 瓦片与复用（Tiles and Reuse）
:label:`subsec_lm_hw_tiles`

一个 GPU 计算核是许多独立的*程序*（program）同时执行的一个函数。（CUDA 把它们叫做线程块。）从 :numref:`subsec_hw-gpu` 回想：RTX 4090 有 128 个流式多处理器（streaming multiprocessor, SM），一个 SM 以 32 个为一组的线程束（warp）跑线程，它的张量核心在一条指令里乘小块数字瓦片。一个程序是一个 SM 上的一小把线程束。它拥有输出的一块，即一块瓦片，并做三件事。它把瓦片所需的操作数从内存装进 SM 的寄存器，常常经由*共享内存*（shared memory），即计算核自己管理的 SM 暂存空间。它计算。然后它存下瓦片。在装入和存出之间，数字在芯片上，对它们做算术不搬任何字节。这使瓦片成为复用的单位：一个程序用它装入的每一个数做的算术越多，计算核对内存带宽（bandwidth）的依赖就越少。

一个 SM 一次能装下多少个程序，叫做它的*占用率*（occupancy），极限是片上内存。一个 SM 有 256 KiB 的寄存器文件，即 65,536 个 32 位寄存器，一个线程至多可以用其中 255 个。一个八个线程束的程序，若线程用满它们可以用的全部，就要 $8 \cdot 32 \cdot 255 = 65{,}280$ 个寄存器，并独占这个 SM。一个四个线程束、每个线程只需一半寄存器的程序，给另外三个留出空间。共享内存是同类的第二道极限。上一节把它当作这张卡一个 SM 在共享内存和它的 L1 缓存之间划分的那 128 KB SRAM 的一部分遇见过，一个 SM 上的程序必须把它分开。小程序在其中一些等内存时让 SM 忙碌。大程序持有大瓦片。

一个计算核通常有比芯片一次能跑的更多的瓦片。程序于是一轮一轮地发给 SM，这些轮叫做*波*（wave）。若最后一波几乎是空的，它跑的时候芯片大部分闲着，多一块瓦片的计算核，花的时间和多一整波的计算核一样长。

最后，启动有固定代价：设备（device）上几微秒，即时框架里几十微秒的主机时间。融合计算核只付一次。我们刚看到，对大张量（tensor）这是较小的节省，更大的节省是计算核之间的访存量，融合把它去掉。

### 一块瓦片的屋顶条件（The Roof Condition for a Tile）
:label:`subsec_lm_hw_tile_roof`

一块瓦片必须多大？一般的计算核很难推理，因此让我们从最简单的一个开始，一个 $M \times K$ 矩阵与一个 $K \times N$ 矩阵的乘积 $\mathbf{C} = \mathbf{A}\mathbf{B}$。注意力需要对它做一处改动。

一个程序拥有 $\mathbf{C}$ 的一块 $T_m \times T_n$ 瓦片。这块瓦片依赖于 $\mathbf{A}$ 的 $T_m$ 行和 $\mathbf{B}$ 的 $T_n$ 列，每一条长度都是 $K$，程序并不把它们整段装入。它以深度 $T_k$ 的板沿着 $K$ 走：装入 $\mathbf{A}$ 的一块 $T_m \times T_k$ 和 $\mathbf{B}$ 的一块 $T_k \times T_n$，在张量核心上把它们乘起来，并把结果加到从不离开寄存器的 $T_m T_n$ 个累加器上。设 $b_\textrm{el}$ 是操作数每个元素的字节数，bf16 为 2（代码把它叫做 `b`）。一块板装入 $b_\textrm{el} T_k (T_m + T_n)$ 字节，并做 $2 T_m T_n T_k$ 次浮点运算，因此瓦片的强度，以每装入一字节的浮点运算计，是

$$
I(T_m, T_n) \;=\; \frac{2\, T_m T_n}{b_\textrm{el}\,(T_m + T_n)},
$$

对边长 $T$ 的正方形瓦片则是 $T / b_\textrm{el}$。板的深度消掉了，因此计算核把 $K$ 切得多细并不进入。这个公式有一个熟悉的形状。:numref:`sec_perf_model` 发现，整个矩阵乘积的强度由它最小的那个维度支配。一块瓦片是一个小的矩阵乘积，它服从同一条规则，只是把矩阵的边换成瓦片的边：进入寄存器的每一个数，在那里遇见 $T$ 个伙伴。

只有字节来得够快，张量核心才保持忙碌。度量是芯片的*脊点*（ridge point）（:numref:`subsec_lm_hw_ratios`），即它从内存读出一个字节的时间里能做的算术：对峰值速率 $P$ 和内存带宽 $\beta$，$R = P / \beta$。从 DRAM 喂进来的瓦片，若强度达到 $R$，就让张量核心忙碌，对正方形瓦片这要求

$$
T \;\ge\; b_\textrm{el} R.
$$
:eqlabel:`eq_lm_hw_tile_roof`

瓦片的 $T^2$ 个累加器保持在 fp32，每个 4 字节，因此它们占 $4 T^2 \ge 4\, b_\textrm{el}^2 R^2$ 字节。这第二个不等式才是要记住的。一块瓦片所需的片上内存随脊点的*平方*增长。一代芯片若增加算术快过增加带宽，就向它的计算核要二次方更多的空间。

`tile_intensity` 和 `tile_roof` 计算这两个公式，后者针对上一节芯片表的各行。

```{.python .input #kernels-tile-roof-def}
%%tab pytorch
def tile_intensity(Tm, Tn, b=2):  #@save
    """FLOPs per byte loaded of a Tm x Tn output tile: each K-slab of depth
    T_k brings b T_k (Tm + Tn) bytes for 2 Tm Tn T_k FLOPs."""
    return 2 * Tm * Tn / (b * (Tm + Tn))

def tile_roof(rows, b=2, rf_kib=256):  #@save
    """For each chip (a chip_specs row): the ridge R = P / beta (FLOP per
    byte, dense 16-bit), the smallest square tile T = ceil(b R) that
    reaches it from DRAM, its FP32 accumulators 4 T^2 (KiB), and the
    register file of one SM (KiB)."""
    R = rows.p16_tflops / rows.mem_bw_tbs  # TFLOP/s over TB/s
    T = np.ceil(b * R).astype(int)
    return pd.DataFrame({'ridge': R, 'T': T, 'acc_kib': 4 * T**2 / 2**10,
                         'rf_kib': rf_kib})
```

我们印出四块正方形 bf16 瓦片的强度，然后印出 :eqref:`eq_lm_hw_tile_roof` 在两块芯片上要求的瓦片：我们测量的 RTX 4090，以及我们引述过规格表的 A100。（表把这一列标成 “T >= bR”，用 $b$ 表示 $b_\textrm{el}$。）

```{.python .input #kernels-tile-roof}
%%tab pytorch
for T in (64, 128, 256, 512):
    print(f'{T} x {T} tile: {d2l.tile_intensity(T, T):.0f} FLOP per byte')
d2l.show_table(d2l.tile_roof(specs.loc[['RTX 4090', 'A100 PCIe 40 GB']]),
               digits={'ridge': 0}, headers={
                   'ridge': 'ridge FLOP/B', 'T': 'T >= bR',
                   'acc_kib': 'accumulator KiB',
                   'rf_kib': 'register KiB/SM'})
```

一块 128 × 128 的瓦片，每装入一个字节做 64 次浮点运算。按规格表，RTX 4090 的脊点在 164 FLOP/字节，因此一块能被卡的内存喂饱的瓦片需要边长 328，它的累加器会占 420 KiB。一个 SM 总共只有 256 KiB 寄存器。在 A100 上，瓦片会是 402 宽，累加器 631 KiB。在两块芯片上，单块瓦片都不能从 DRAM 到达屋顶。

然而乘积确实跑在屋顶上：上一节测到一次达到它的 97%。必须有比 DRAM 更快的东西在喂这些瓦片，上一节也找到了。L2 缓存以大约 DRAM 五倍的速度服务几十 MiB 的工作集（working set）。对照那个速率，脊点坐在 164 的五分之一，大约 33 FLOP/字节，一块 128 的瓦片绰绰有余地越过它。

缓存能做到这一点，是因为瓦片共享它们的操作数。$\mathbf{C}$ 一行里并排的两块瓦片需要 $\mathbf{A}$ 的同样那些行，一列里的两块瓦片需要 $\mathbf{B}$ 的同样那些列。若缓存从一块板的第一次使用一直持有到最后一次，DRAM 就把每一个操作数字节供给一次，这正是整个乘积强度背后的计数，而各块瓦片的读取由缓存服务。

这个 “若” 里藏着一个条件。缓存保留最近用过的东西。因此共享一块板的瓦片必须大约同时跑，一波程序所读的东西必须一起装进缓存。计算核靠给程序编号的顺序来安排这一点：Triton 自己教程里的矩阵乘积，没有别的理由就把程序按组重新编号。

因此一个快的计算核活在两级复用上。寄存器必须持有一块对 L2 的速率来说足够大的瓦片，L2 必须持有一起跑的那些瓦片所共享的东西。在这块芯片上，第一个条件容易满足。第二个取决于操作数的大小和程序的顺序，对每一个新计算核都要核对。下面我们用一个瓦片由我们控制的计算核来检验这个论证。在 128 × 128 时，单靠 DRAM 可以按 64 FLOP/字节乘以上一节为这张卡内存测得的 0.95 TB/s 来喂它，也就是 61 TFLOP/s。

<!-- Figure slot: fig_lm_hw_tile_reuse: one output tile of a matrix
product, the two operand slabs it loads at each step along K, and the bytes
loaded against the FLOPs performed. -->

### Transformer 所乘的形状（The Shapes a Transformer Multiplies）
:label:`subsec_lm_hw_gemm_shapes`

一个语言模型（language model）向计算核库要哪些乘积？一个解码器层把它的激活（activation）与四个权重（weight）矩阵相乘：到查询、键和值的投影，实现里融成一次乘积；注意力的输出投影；门控前馈层的两个输入矩阵，也融合，下面叫做 gate-up；以及它的输出矩阵，叫做 down。模型以与输出嵌入（embedding）的乘积结束，即头。用输出的记号，它们每一个都把一个 $M \times K$ 的激活矩阵与一个 $K \times N$ 的权重矩阵相乘，其中 $M$ 是这一步的词元数。注意力得分也是乘积，不过不是与权重，我们稍后处理它们。`gemm_shapes` 列出一个模型的五个乘积及其浮点运算。（GEMM 是通用矩阵乘积那个库例程的传统名字。）

```{.python .input #kernels-gemm-shapes-def}
%%tab pytorch
def gemm_shapes(cfg, tokens):  #@save
    """The weight products of one forward pass over `tokens` tokens of a
    decoder (an Arch or a Transformers config): per product, the shape
    M x N x K of one layer's matmul and the GFLOP over all layers (the head
    once). The attention scores are not weight products."""
    L, d, H, H_kv, d_h, f, V, _ = d2l.arch_dims(cfg)  # _: tied or not
    products = [('QKV', (H + 2 * H_kv) * d_h, d, L), ('out', d, H * d_h, L),
                ('gate-up', 2 * f, d, L), ('down', d, f, L), ('head', V, d, 1)]
    return pd.DataFrame([
        dict(name=name, M=tokens, N=n, K=k, gflop=2 * tokens * n * k * c / 1e9)
        for name, n, k, c in products])
```

下一个单元格印出两个模型的乘积，连同整个乘积的强度 $2MNK / (b_\textrm{el}(MK + KN + MN))$，取两个 $M$ 值。一行是为一位用户解码（decoding）一个词元。有 4,096 行时，模型在那样长度的序列上训练（training），或读一段提示（prompt）。

```{.python .input #kernels-gemm-shapes}
%%tab pytorch
b = 2  # bytes per bf16 element
table = pd.concat({name: d2l.gemm_shapes(cfg, seq).set_index('name')
                   for name, (cfg, _) in shapes.items()})
for M in (1, seq):
    table[M] = 2 * M * table.N * table.K / (
        b * (M * table.K + table.K * table.N + M * table.N))
d2l.show_table(table[['N', 'K', 'gflop', 1, seq]], digits={1: 1, seq: 0},
               headers={'gflop': 'GFLOP*', 1: 'FLOP/B, M=1',
                        seq: f'FLOP/B, M={seq:,}'})
print(f'* all layers (the head once), M = {seq:,} tokens')
```

在 4,096 行时，每一个乘积都远在 164 的脊点之上：参考模型从 350 到 630 FLOP/字节，Qwen3-8B 大约从 1,400 到 2,000，它的矩阵更宽。在一行时，每一个乘积都停在 1.0。没有计算核能改变这一点。一块瓦片不能有比乘积更多的行，因此 $M = 1$ 时，装入的每一个权重参与一次乘法和一次加法，然后就走了。这一列就是解码和训练表现得像两台不同机器的原因。FLOP 那一列说出权重乘积在哪里做算术：前馈层的两次乘积在参考模型里大约承担 60%，在 Qwen3-8B 里大约 70%。（表省略的注意力得分，在这个长度上并不小。以有用的浮点运算计，它们让参考模型付出的代价与它的 gate-up 乘积一样多。）

脊点以上的乘积跑在屋顶上吗？上一节给一次立方乘积计了时。`hw_shape_sweep` 用 :numref:`sec_lm_accelerator_design` 的基准，给 Qwen3-8B 的五个乘积在 $M$ 从 512 到 16,384 行之间各自计时，图把达到的速率对 $M$ 画出，规格表峰值画成虚线。

```{.python .input #kernels-shape-sweep}
%%tab pytorch
sweep = d2l.hw_shape_sweep(cfg_8b, M=2**np.arange(9, 15))
d2l.plot_shape_sweep(sweep, specs,
                     reference=d2l.hw_campaign_log('a100-microbench'))
```

这次扫描的中位数是 166 TFLOP/s，对照规格表的 165：真实模型的典型乘积跑在屋顶上。虚线以上的点不是错误。规格表假定 2.52 GHz 的时钟，扫描期间卡选择了 2.49 到 2.79 GHz 之间的时钟，倒数第二行报告了这一点。

有一个点远远偏离。4,096 行上的头乘积跑到 109 TFLOP/s，比中位数低三分之一。这不是噪声，因为它会重复，输出里的计算核名字指向原因。这些乘积由 cuBLAS 执行，NVIDIA 的矩阵例程库，它对每一种形状从许多预编译计算核里选一个。在 2,048 行时它挑一块 128 × 128 瓦片，变体名字带着 `stages_32x1`。在 4,096 行时它挑同样的瓦片，变体名字缺少那一部分。库是封闭的，因此名字是我们仅有的东西，我们没能在这个形状上跑另一个变体，看它是否会更快。名字和速率确实说出的是：库为每一种形状挑一个计算核，而在这个形状上它的挑选比邻近尺寸上的挑选慢三分之一。随之而来的建议很短：测量你的模型所跑的形状，在它跑它们的词元数上，不要从一次立方乘积下结论。输出的最后一行说，同样的扫描还没有在 A100 上跑过（C-T2 是那次计划运行的代码）。本节末尾说出我们对那块芯片的预期。
<!-- campaign: lm-hw-a100-microbench-v1 -->

### 波量化（Wave Quantization）
:label:`subsec_lm_hw_waves`

库还藏着第二个效应，波。取一个 $M = K = 4{,}096$ 的乘积，让列数 $N$ 以 64 为步增长。一个固定 128 × 128 瓦片的计算核有 $32 \lceil N / 128 \rceil$ 块瓦片。若 128 个 SM 各自一次跑一块瓦片，一波就是 128 块瓦片，也就是四列瓦片，或矩阵的 512 列。一般地，一波覆盖 $n_\textrm{SM} T_m T_n / M$ 列。刚过 512 的每一个倍数，新的一波以四分之一的 SM 在干活、其余闲着开始，因此速率应当在那里掉下去再爬回来：周期 512 列的锯齿，在波很少的地方最深。

我们用两个计算核检验这一点。一个是 cuBLAS。另一个是 `d2l.tile_matmul`，一个固定 128 × 128 瓦片、八个线程束的矩阵乘积，本书的库用十几行 Triton 写出，就是我们下面要接手的那门语言。它也是我们答应拿去对照 DRAM 能喂的那 61 TFLOP/s 的计算核。一个 SM 一次跑它的一个程序，是一个假定，但并不大胆。这个计算核的一个程序在共享内存里保持至多三对操作数板，bf16 下每一对 32 KiB，而一个 SM 的共享内存和 L1 缓存合计有 128 KB SRAM。第二个程序会找不到空间。

```{.python .input #kernels-sawtooth}
%%tab pytorch
wave = d2l.hw_wave_sweep(M=4096, K=4096, N=range(1024, 8193, 64))
d2l.plot_wave(wave)
```

固定瓦片产生锯齿，在 115 到 163 TFLOP/s 之间，测得的周期是 512 列，与预测相符，这确认每个 SM 一个程序。齿在图的左边最深，那里两三波构成这个乘积，在右边变浅，那里有十六波。cuBLAS 在整个范围里停在 159 到 178 TFLOP/s，它的计算核名字显示三种瓦片：128 × 128、128 × 64 和 64 × 128。为每一种形状选择瓦片，是库避开几乎空的最后一波的办法。于是波量化是真的，手写的计算核感受它的全部，因为它只有一种瓦片，除非作者提供更多。

每一颗齿的顶端了结关于两级复用的论证。在那里，计算核以 163 TFLOP/s 运行，而 DRAM 只能以 61 喂那块瓦片。其余的字节来自 L2，我们可以说出是哪些。假定芯片按启动网格的顺序处理，CUDA 并不保证这一点。这个计算核的一波于是是四列瓦片。它的程序读全部 $\mathbf{A}$，即 32 MiB，以及 $\mathbf{B}$ 的 4 MiB，合起来装进 72 MiB 的缓存。$\mathbf{A}$ 从一波到下一波留在那里，而 $\mathbf{B}$ 的每一块板从 DRAM 来一次。

## Triton 里的计算核（Kernels in Triton）
:label:`subsec_lm_hw_triton`

现在我们自己写计算核。在 Triton 里，瓦片是编程的单位。我们写一个程序的代码；它的变量是住在寄存器里的数字瓦片；编译器把每一块瓦片分到程序的线程上，并发出给张量核心的指令。Triton 随 PyTorch 一起发布，PyTorch 自己的编译器为它融合的计算核生成 Triton 代码（:numref:`sec_compilation`）。六个概念足以读懂本章的每一个计算核。

- **程序。** 一个计算核在程序网格上启动，`kernel[grid](...)`。`tl.program_id` 告诉一个程序它在网格里的位置，从而告诉它哪一块瓦片是自己的。
- **瓦片。** `tl.load` 把一整块瓦片从内存读进寄存器，`tl.store` 把一块写回去。瓦片的形状在计算核编译时固定，这就是尺寸被声明为 `tl.constexpr` 的原因。掩码盖住会落在数组末尾之外的元素。
- **块指针。** 一块瓦片的地址可以写成指针算术，一个基址加上一块偏移瓦片。对二维数组有更短的形式：`tl.make_block_ptr` 描述数组里一个固定形状的窗口，`tl.advance` 滑动这个窗口。
- **乘积。** `tl.dot` 在张量核心上乘两块瓦片。
- **线程束。** `num_warps` 设定多少个线程束、从而多少个线程，共享一个程序的瓦片。
- **阶段。** `num_stages` 设定编译器让一个循环的多少块瓦片在途，好让下一块瓦片在当前这些被乘的时候已经从内存上路。

最后两个不是计算核代码的一部分。它们在计算核启动时传入，一个计算核可以为它们的任意组合编译。Triton 也可以替我们选：装饰器 `triton.autotune` 接受一份配置列表，在第一次调用时给每一种计时，并保留最快的。我们改为手搜，因为输掉的那些配置才是有教益的。

### 一个 RMSNorm 计算核（An RMSNorm Kernel）
:label:`subsec_lm_hw_rmsnorm`

我们的第一个计算核是 RMSNorm，:numref:`sec_transformer-block` 的归一化：每一行 $d$ 个数的 $\mathbf{x}$ 除以它均方的根，再乘以一个增益向量，$\mathbf{y} = \boldsymbol{\gamma} \odot \mathbf{x} / \sqrt{\operatorname{mean}(\mathbf{x}^2) + \epsilon}$。它是仍然有东西可融合的最简单计算核：对行的一次归约，随后是使用其结果的一次逐元素运算。一个程序取一行。

```{.python .input #kernels-rmsnorm-kernel}
%%tab pytorch
@triton.jit  #@save
def _rmsnorm_kernel(X, W, Y, d, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)  # one program per row
    cols = tl.arange(0, BLOCK)
    mask = cols < d
    x = tl.load(X + row * d + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    r = tl.rsqrt(tl.sum(x * x, axis=0) / d + eps)
    tl.store(Y + row * d + cols, (x * r * w).to(Y.dtype.element_ty),
             mask=mask)

def triton_rmsnorm(x, weight, eps=1e-6):  #@save
    """RMSNorm over the last dimension of x in one Triton kernel (one
    program per row, FP32 accumulation)."""
    X = x.reshape(-1, x.shape[-1]).contiguous()
    Y = torch.empty_like(X)
    _rmsnorm_kernel[(X.shape[0],)](X, weight, Y, X.shape[1], eps,
                                   BLOCK=triton.next_power_of_2(X.shape[1]))
    return Y.view_as(x)
```

从上往下读这个计算核。程序问哪一行是自己的。`X + row * d + cols` 是一块地址瓦片，行的每一个元素一个，`tl.load` 把它们全部取来。`BLOCK` 是行长向上取到 2 的幂，掩码把多余的抹掉。从那里到 `tl.store`，行在寄存器里：平方和、倒数根和缩放都不碰内存。计算核把 $\mathbf{x}$ 读一次，把 $\mathbf{y}$ 写一次，这个计算不能用更少的字节完成。计算核下面的启动器每行启动一个程序。

为了比较，我们需要同样的计算，按人们在 PyTorch 里写的样子，那里每一个运算都是自己的一个计算核，读一个数组、写一个。

```{.python .input #kernels-rmsnorm-formula}
%%tab pytorch
def rms_norm_formula(x, weight, eps=1e-6):  #@save
    """RMSNorm as written: x / sqrt(mean(x^2) + eps) * weight."""
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + eps) * weight
```

我们在 8 条各 4,096 个词元、宽度 4,096 的激活上，对照 PyTorch 的 `F.rms_norm` 核对这个计算核，那是 fp32 下 512 MiB 的数组。然后我们给四种写法计时：我们的计算核、公式、`torch.compile` 下的公式，以及 `F.rms_norm` 本身，那是 PyTorch 开发者写的融合计算核。速率把必须搬动的字节——数组的一次读和一次写——除以时间，表把它与上一节读取这张卡内存的 950 GB/s 相比较。在看之前，数一数公式对这么大的数组走几遍：平方读一次写一次，均值读一次，两次乘法各自读一次写一次。这就成了七遍，而需要的是两遍，因此公式应当比融合计算核大约慢 3.5 倍。

```{.python .input #kernels-rmsnorm-check}
%%tab pytorch
d = 4096
x = torch.randn(8 * 4096, d, device='cuda')  # 8 sequences of 4,096 tokens
w = torch.randn(d, device='cuda')
d2l.check_close(d2l.triton_rmsnorm(x, w), F.rms_norm(x, (d,), w, eps=1e-6),
                atol=1e-5)
norms = d2l.time_fns({
    'Triton': d2l.triton_rmsnorm, 'formula': d2l.rms_norm_formula,
    'formula, compiled': torch.compile(d2l.rms_norm_formula),
    'F.rms_norm': lambda x, w: F.rms_norm(x, (d,), w, eps=1e-6)},
    x, w, nbytes=2 * x.nbytes)
```

计算核与 PyTorch 的相符到 $2 \cdot 10^{-6}$。它搬动 906 GB/s，是卡的内存所交出的 95%。对一个必须读写每一个字节的计算核，这就是屋顶。公式启动六个计算核，花 3.4 倍的时间，接近我们数出的 3.5。现在看第三行。编译后的公式是一个计算核，跑到 902 GB/s，在噪声以内与我们的速率相同。对围绕一次归约的一串逐元素运算，编译器写出我们写过的那个计算核。我们写自己的是为了学这门语言，谁也不该再写这一个。最后一行是一个意外。PyTorch 自己的融合计算核达到 660 GB/s，大约是读取速率的 70%，明显低于两者。我们没有测量为什么。首先要核对的，会是它是否对数组走了第三遍。

### 一个融合注意力计算核（A Fused Attention Kernel）
:label:`subsec_lm_hw_flash_kernel`

对注意力，编译器不会写出这个计算核，本节最后一部分会表明这一点，因此这里的工作值得做。设计是 FlashAttention-2 的 :cite:`Dao.2024`，它需要对分块矩阵乘积做一处改动。在那里，一个程序的累加器留在寄存器里，两个操作数的板从旁边经过。在这里，一个程序拥有查询的一块瓦片，即一个头的 `block_q` 个连续行。它在寄存器里保持查询本身，以及它那些行的在线 softmax 的三个运行统计量，`block_k` 个键和值的瓦片从旁边经过。对其中每一块，程序用 `tl.dot` 算出一块得分瓦片，更新最大值与和，把得分变成权重，并用第二次 `tl.dot` 把权重乘以值的瓦片加到累加器上。一个得分只存在于寄存器里，并且只存在到下一块键瓦片到来。键用尽时，程序把累加器除以和，存下它的输出瓦片，然后结束。

两个循环的顺序是这个设计所改变的。第一个 FlashAttention :cite:`Dao.Fu.Ermon.ea.2022` 把对键瓦片的循环放在外面，把对查询瓦片的循环放在里面，因此一块查询瓦片的部分输出和统计量，对每一块键瓦片都要去内存再回来一次。:citet:`Dao.2024` 交换了这两个循环。一块查询瓦片于是从头到尾属于一个程序，它的统计量留在寄存器里，一个头的查询瓦片在不同的 SM 上并行运行，彼此无话可说。除以 $s$ 也推迟到最后。按作者的测量，结果达到 A100 峰值速率的 50% 到 73%。

四个细节完成这个计算核。第一，网格有两个轴，沿序列的查询瓦片，以及序列与头的对。程序从不彼此交谈，因为每一行查询都由拥有它的那个程序完成。第二，因果掩码（causal mask）把键瓦片分成三类。在程序的第一个查询之前结束的瓦片不需要掩码。跨过对角线的瓦片逐元素加掩码。在程序的最后一个查询之后开始的瓦片从不装入，这个*因果跳过*（causal skip）省掉一半工作。计算核对前两类各有一个循环。两者调用同一个辅助函数 `_attend`，一个编译期常量切换掩码，好让没有掩码的循环里不含任何掩码的痕迹。第三，分组的头只花一行：当 $g$ 个查询头共享一个键值头时，查询头 $h$ 读头 $\lfloor h / g \rfloor$ 的键和值。第四，指数按 2 的幂来算，因子 $\log_2 e$ 折进得分的尺度。硬件的指数计算的是 2 的幂，因此这每个得分省掉一次乘法。

下一个单元格很长。一个计算核要当作整体来读，就像读一个证明，把它切成三个单元格会藏起作为它要点的那两个循环。对照本节开头的循环来读 `_attend`：`m`、`s` 和 `acc` 就是 $m$、$s$ 和 $\mathbf{o}$。

<!-- Figure slot: fig_lm_hw_flash_tiles: a query tile sweeping the tiles of
keys and values with the running maximum, sum and accumulator in registers;
the tiles beyond the diagonal, which the causal skip never loads, shaded. -->

```{.python .input #kernels-flash-kernel}
%%tab pytorch
@triton.jit  #@save
def _attend(q, K_tile, V_tile, m, s, acc, start, rows, N, scale,
            MASK: tl.constexpr, CAUSAL: tl.constexpr, BLOCK_K: tl.constexpr):
    """One key-value tile of the online softmax of a query tile."""
    k = tl.load(K_tile, boundary_check=(0,))
    a = tl.dot(q, tl.trans(k)) * scale  # scores in log2 units
    if MASK:  # a tile on the diagonal, or past the last key
        cols = start + tl.arange(0, BLOCK_K)
        keep = cols[None, :] < N
        if CAUSAL:
            keep = keep & (rows[:, None] >= cols[None, :])
        a = tl.where(keep, a, float('-inf'))
    m_new = tl.maximum(m, tl.max(a, axis=1))
    alpha = tl.exp2(m - m_new)  # rescale the past
    p = tl.exp2(a - m_new[:, None])
    v = tl.load(V_tile, boundary_check=(0,))
    acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
    return m_new, s * alpha + tl.sum(p, axis=1), acc

@triton.jit  #@save
def _flash_fwd_kernel(Q, K, V, O, sm_scale, N, H, GROUP: tl.constexpr,
                      D: tl.constexpr, BLOCK_Q: tl.constexpr,
                      BLOCK_K: tl.constexpr, CAUSAL: tl.constexpr):
    i, bh = tl.program_id(0), tl.program_id(1)  # query tile, (batch, head)
    b, h = bh // H, bh % H
    q_base = bh * N * D
    kv_base = (b * (H // GROUP) + h // GROUP) * N * D  # the shared KV head
    Q_tile = tl.make_block_ptr(Q + q_base, (N, D), (D, 1), (i * BLOCK_Q, 0),
                               (BLOCK_Q, D), (1, 0))
    K_tile = tl.make_block_ptr(K + kv_base, (N, D), (D, 1), (0, 0),
                               (BLOCK_K, D), (1, 0))
    V_tile = tl.make_block_ptr(V + kv_base, (N, D), (D, 1), (0, 0),
                               (BLOCK_K, D), (1, 0))
    q = tl.load(Q_tile, boundary_check=(0,))
    m = tl.full([BLOCK_Q], float('-inf'), tl.float32)
    s = tl.zeros([BLOCK_Q], tl.float32)
    acc = tl.zeros([BLOCK_Q, D], tl.float32)
    scale = sm_scale * 1.4426950408889634  # e^x = 2^(x log2 e)
    rows = i * BLOCK_Q + tl.arange(0, BLOCK_Q)
    if CAUSAL:  # full tiles below the diagonal, then the diagonal tiles
        lo = i * BLOCK_Q // BLOCK_K * BLOCK_K
        hi = tl.minimum((i + 1) * BLOCK_Q, N)  # later keys: skipped
    else:
        lo, hi = N // BLOCK_K * BLOCK_K, N
    for start in range(0, lo, BLOCK_K):
        m, s, acc = _attend(q, K_tile, V_tile, m, s, acc, start, rows, N,
                            scale, False, CAUSAL, BLOCK_K)
        K_tile = tl.advance(K_tile, (BLOCK_K, 0))
        V_tile = tl.advance(V_tile, (BLOCK_K, 0))
    for start in range(lo, hi, BLOCK_K):
        m, s, acc = _attend(q, K_tile, V_tile, m, s, acc, start, rows, N,
                            scale, True, CAUSAL, BLOCK_K)
        K_tile = tl.advance(K_tile, (BLOCK_K, 0))
        V_tile = tl.advance(V_tile, (BLOCK_K, 0))
    O_tile = tl.make_block_ptr(O + q_base, (N, D), (D, 1), (i * BLOCK_Q, 0),
                               (BLOCK_Q, D), (1, 0))
    tl.store(O_tile, (acc / s[:, None]).to(O.dtype.element_ty),
             boundary_check=(0,))

def flash_attention_triton(q, k, v, causal=True, block_q=128,  #@save
                           block_k=64, num_warps=4, num_stages=2):
    """Attention forward of q (B, H, N, d) against k and v (B, H_kv, N, d)
    in one Triton kernel: one program per query tile and head, the online
    softmax over key-value tiles; no dropout, no backward. Offsets are
    32-bit: each tensor holds fewer than 2^31 elements."""
    q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
    B, H, N, D = q.shape
    o = torch.empty_like(q)
    grid = (triton.cdiv(N, block_q), B * H)
    _flash_fwd_kernel[grid](q, k, v, o, 1 / math.sqrt(D), N, H,
                            GROUP=H // k.shape[1], D=D, BLOCK_Q=block_q,
                            BLOCK_K=block_k, CAUSAL=causal,
                            num_warps=num_warps, num_stages=num_stages)
    return o
```

末尾的启动器布置网格，并把瓦片尺寸连同 `num_warps` 和 `num_stages` 一起传入。这个计算核没有暂退法（dropout），也没有反向传播（backward pass）；练习 :exref:`ex_lm_hw_kernels-backward` 接手后者。

计算核对吗？我们把它与从完整得分矩阵以 fp32 算出的注意力相比较。与库的计算核做逐位比较会是错误的检验，因为两者都在 bf16 里乘、以不同顺序加，而我们自己的顺序随瓦片尺寸改变。`attention_error` 报告相对最大输出的最大误差，我们接受 2%。

```{.python .input #kernels-flash-check}
%%tab pytorch
for name, shape in shapes.items():
    d2l.attention_error(d2l.flash_attention_triton, shape, seq, name=name)
```

在两种形状上，误差大约是最大输出的 $2 \cdot 10^{-3}$，是我们允许的十分之一，也是八位有效位格式里乘积所预期的大小。

在给计算核计时之前，让我们预测它相对屋顶站在哪里。取一条 $L$ 个词元的序列和 $T_q$ 行的查询瓦片。每一块查询瓦片把它那个头的全部键和值读一次，因此计算核把它们读 $L / T_q$ 遍。对两次乘积的 $4 L^2 d_h$ 次浮点运算，那是 $(L / T_q) \cdot 2 L d_h b_\textrm{el}$ 字节，对照 DRAM 的强度是

$$
\frac{4 L^2 d_h}{(L / T_q)\; 2 L d_h\, b_\textrm{el}}
\;=\; \frac{2\, T_q}{b_\textrm{el}}.
$$

序列长度、头维度和键瓦片的大小全都消掉了，因果跳过把浮点运算和字节同样减半。这就是我们宣布过的、对瓦片公式的那一处改动。在矩阵乘积里，两个操作数都从累加器旁边流过，边长 $T$ 的正方形瓦片达到 $T / b_\textrm{el}$。在这里，查询装入一次并留下。只有键和值在流，它们的每一个字节遇见瓦片的全部 $T_q$ 行，这使同样的边长得到两倍的强度。

对 bf16 下 128 行的瓦片，那是 128 FLOP/字节，仍低于 164 的脊点。若每一次重读都来自 DRAM，屋顶线（roofline）会把计算核限制在 $128 \times 0.95$ TB/s，大约 122 TFLOP/s，64 行瓦片则限制在 61。现在回想本节的第一张表。一个头的键和值是 1 或 2 MiB。它们从 DRAM 进入缓存一次，每一个注意这个头的查询瓦片都从那里读它们：共享它的三个或四个查询头，各自 32 块 128 行的瓦片。我们为矩阵乘积遇见的那个条件——L2 持有一起跑的瓦片所共享的东西——无论程序顺序如何都满足。一次调用的全部键和值，参考批量 32 MiB，Qwen3-8B 16 MiB，都小于缓存。（练习 :exref:`ex_lm_hw_kernels-long-context` 接手它们并非如此的情形。）因此计算核应当跑在计算屋顶附近，它的瓦片高度应当几乎不要紧。

### 瓦片尺寸、线程束与库计算核（Tile Size, Warps and the Library Kernel）
:label:`subsec_lm_hw_kernel_sweep`

`flash_sweep` 给计算核计时：查询瓦片 64 和 128 行，键瓦片 32、64 和 128 行，4 或 8 个线程束，每种形状十二种配置，对照库的计算核和开篇的编译循环。表为每一种形状保留三种最快的配置和最慢的一种。

```{.python .input #kernels-flash-sweep}
%%tab pytorch
flash = d2l.flash_sweep(shapes, seq, block_q=(64, 128), block_k=(32, 64, 128),
                        num_warps=(4, 8))
```

这就是本节的结果。在参考形状上，我们最好的配置跑到 148 TFLOP/s，库的计算核 146：不到六十行 Triton 就赶上随 PyTorch 发布的计算核。它们之间的两个百分点不是胜利。它们在扫描的噪声以内，十二次计时里最好的一次，拿去对照单独一次时，会被它的挑选所美化。在 Qwen3-8B 的形状上，最好的配置达到 133，对照 144，略高于十分之九。编译循环比库的计算核慢七到十三倍。预测也成立：用 64 行瓦片——DRAM 能以 61 TFLOP/s 喂它们——计算核跑到 146。键和值正从 L2 来。

那么注意力保住那 97% 吗？没有。以有用的浮点运算计，库的计算核在两种形状上都跑到规格表速率的略低于十分之九，165 TFLOP/s 里的 146 和 144，我们的在参考形状上也一样，而普通乘积落到那个速率的几个百分点以内。那十分之一去了哪里？有一部分我们能算。对角线上的瓦片产生随后被掩码丢掉的得分，有用计数不为它们记分；对这个长度上的 128 行瓦片，它们是算术的 3%。其余的我们没有拆开。最可能的一部分是 softmax：在每一对瓦片的两次乘积之间，一个程序在普通运算单元上取最大值、指数与和，在一个线程束里这些指令并不与它的乘积重叠。因果跳过和那个循环各自再添两项代价。程序的长度相差很大，因为第一块查询瓦片读 128 个键，最后一块读全部 4,096 个，而每一步都重新缩放整个累加器。

表还带着一个警告。最慢的配置跑到最快的一半以下，而且它们并不古怪：一块 64 行瓦片配 8 个线程束。因此尺寸需要被理解，编译器给了我们手段。对每一种编译过的配置，Triton 记录一个线程用多少寄存器，以及它不得不*溢出*（spill）多少个 32 位字。溢出的值是没有寄存器剩下的那个；线程把它放在内存里，需要时再装回来。`triton_spills` 把这两个数印在测得的速率旁边，用 “ref” 表示参考形状，“8B” 表示 Qwen3-8B，“w4” 表示 4 个线程束。

```{.python .input #kernels-spill}
%%tab pytorch
d2l.triton_spills(d2l.flash_attention_triton, flash)
```

一块瓦片必须装进它的线程，正如它必须装进它的 SM。寄存器计数停在 255 的地方，一个线程已经用满它可以用的全部，:eqref:`eq_lm_hw_tile_roof` 的算术以缩小的形式回来。在头维度 128 时，一块 128 行查询瓦片的累加器持有 16,384 个 fp32 数，一块 128 × 128 瓦片的得分又是同样多。合起来它们占 128 KiB，一个 SM 寄存器文件的一半，还没算任何操作数。四个线程束是 128 个线程，因此每个线程得在它的 255 个寄存器里持有这些数中的 256 个。编译器每个线程溢出 248 个字，这个配置跑到 75 TFLOP/s。在 8 个线程束上，同样的瓦片摊到两倍的线程上，溢出 22 个字，并以 133 成为它那一列最快的配置。

就这张表所能说明的，几个溢出的字无害，一百个则不然。在 128 行查询瓦片的配置里，溢出 1 到 99 个字的那些，在两种形状上都跑到最好那个的 98% 到 100%，而最好的那些自己溢出 10 和 22 个字。溢出 100 个字或更多的那些，在参考形状上跑到最好的 84%，对 Qwen3-8B 跑到 57% 到 80%。这条规则只朝一个方向走。没有溢出的配置并不因此就快：在参考形状上，8 个线程束上的 128 行瓦片什么也不溢出，却跑到最好的 84% 和 87%。这些配置在瓦片和线程束上也不同，不只在溢出上，因此这些百分比并不孤立溢出的效应。它们是读编译器报告的经验法则。

查询瓦片的高度在参考形状上几乎不要紧，正如字节计数所说，一旦键和值坐在 L2 里就会如此。4 个线程束上的六种配置里有五种彼此在 3% 以内，从 64 × 32 到 128 × 64。指望更高的查询瓦片更快、直到寄存器耗尽的读者，在这里找不到这一点。

表里还有我们解释不了的结果，我们把它们列在一处，免得有人把它们当作已经理解。全表最强的效应就在其中：在参考形状上，8 个线程束上的 64 行瓦片跑到同样瓦片配 4 个线程束的大约一半速度，一个溢出也没有，而对 Qwen3-8B 只有最小的瓦片被减半。我们刚遇见的、8 个线程束上无溢出的 128 行瓦片，在参考形状上损失八分之一到六分之一，编译器的报告没有显示原因。在头维度 128 时，只要不严重溢出，更高的瓦片就是更好的那个，例如键瓦片 32、4 个线程束时 132 对 116 TFLOP/s，尽管字节计数并不给它优势。而在参考形状上赶上库的那个计算核，在头维度 128 时停在它的十分之九，那里每一种 128 行配置的线程都在 255 个寄存器上。寄存器和溢出并不是计算核速度的全部记述。表作为建议所支持的是谦逊的：给 64 行瓦片 4 个线程束，给头维度 128 的 128 行瓦片它的 8 个，并在另一块芯片上相信任何一条规则之前先跑扫描。

## 编译器的极限（Limits of the Compiler）
:label:`subsec_lm_hw_compiler_limits`

我们从一个比即时循环快将近六倍、比融合计算核慢十三倍的编译循环开始。编译器做了什么，为什么停在那里？`inductor_kernels` 在性能分析器下跑编译循环，并列出一次调用启动的计算核。Inductor，`torch.compile` 里生成计算核的那一部分 :cite:`Ansel.Yang.He.ea.2024`，按它融合的运算给每一个计算核命名，因此名字是它那些决定的记录。

```{.python .input #kernels-inductor-kernels}
%%tab pytorch
d2l.inductor_kernels(torch.compile(d2l.chunked_causal_attention), q, k, v)
```

167 次启动里，剩下 19 次。十六次是库的矩阵乘积，八块里每一块一次给得分、一次给加权的值。另外三次是 Inductor 生成的计算核，它们合起来装着全部八块的 softmax 算术：掩码、最大值、指数、和以及重新缩放。这就是 :numref:`sec_compilation` 所描述的融合，它去掉即时循环的大部分访存量。但看它意味着什么。一个服务八块的归约计算核，需要八块的得分同时在。因此编译后的程序先算出全部得分，在这个形状上 bf16 下 3.2 GB，然后 softmax，然后与值的八次乘积。编译器撤销了分块。在线 softmax 被发明出来就是为了避开的那张得分矩阵，又完整地回到内存里。

原因在于这类编译器能看见什么。它融合逐元素或归约的运算，因为对那些运算，已知对数据走一遍就够。矩阵乘积它交给库，当作一个有自己瓦片的封闭盒子。要到达我们的计算核，它得打开两个这样的盒子，并围绕它们之间的 softmax 重新分块，好让一块得分瓦片在一个程序里被产生、被消费、被忘掉。那是另一种算法，它的发明者花了一篇论文才找到 :cite:`Dao.Fu.Ermon.ea.2022`。选项 `mode='max-autotune'` 并不改变这一点。它为每一次单独的乘积尝试若干瓦片，并让乘积链保持原样（练习 :exref:`ex_lm_hw_kernels-autotune`）。

因此分工是清楚的。逐元素运算和归约的链属于编译器，它赶上了我们的 RMSNorm 计算核。当一个很大的中间结果躺在两次矩阵乘积之间、并且算法允许它被一块一块地消费时，手写一个计算核才值得。

我们的计算核是给 2022 年芯片的一次前向传播（forward pass），有两条工作线越过它。FlashAttention-3 :cite:`Shah.Bikshandi.Zhang.ea.2024` 把同样的调度适配到更快的芯片。H100 的脊点在 295 FLOP/字节，将近我们的两倍，按作者的测量，FlashAttention-2 只用到那块芯片的大约 35%。H100 有一个自己把瓦片从内存复制进共享内存的单元，张量内存加速器（Tensor Memory Accelerator）。新的计算核把它的线程束专门化：一些只发出这样的复制，另一些只计算，好让加载和算术重叠，一块瓦片的 softmax 在张量核心乘下一块时运行。softmax，我们没能合上的那个差距的最可能原因，被藏在乘积后面。论文报告最高达到 H100 峰值速率的 75%。RTX 4090 和 A100 都没有这个复制单元，因此这个计算核在这里仍是文字。

另一条线把这个想法带到训练步的其余部分，最清楚的情形是损失（loss）。头乘积为每一个词元和词表（vocabulary）的每一项写出一个 logit。对 Qwen3-8B 的 4,096 个词元，那是 $4{,}096 \times 151{,}936$ 个数，fp32 下 2.5 GB，交叉熵（cross-entropy）随后把它们读回若干次。融合实现为一块词元算出 logit，从它们取出损失和梯度（gradient），然后丢掉它们，好让 logit 矩阵从不作为整体存在。Liger Kernel :cite:`Hsu.Dai.Kothapalli.ea.2024` 是一套用于训练的 Triton 计算核，里面有这个交叉熵，以及 RMSNorm 和旋转位置编码（rotary position embedding）的融合版本。在它们每一个里，一个很大的中间结果在被产生的地方被消费。

## A100 上的同样计算核（The Same Kernels on an A100）
:label:`subsec_lm_hw_kernels_a100`

本节测过的一切都是在一张 RTX 4090 上测的。上一节的 A100 PCIe 40 GB 有 108 个 SM 而不是 128，40 MB 的 L2 缓存，略多于我们的一半，更高的脊点 201 FLOP/字节，以及每个 SM 同样的 256 KiB 寄存器。本节的测量还没有在它上面重复，下面的单元格印出一行状态，代替一张表。关于那块芯片，有一件事我们不用跑就知道。它那块边长 402、累加器 631 KiB 的屋顶瓦片，比我们的更装不进寄存器，因此它的计算核像我们的一样依赖它的 L2。那是规格表上的算术，它有三个一次运行可以反驳的后果。

固定的 128 × 128 瓦片，单靠 DRAM 可以按 $64 \times 1.555$ TB/s、大约 100 TFLOP/s 来喂，应当跑到远高于那个速率。若不是，A100 的 L2 就没有为这个计算核做我们的 L2 所做的事。同一计算核的锯齿，齿应当相距 384 或 512 列，平均相距 432 列，即 $108 \cdot 128 \cdot 128 / 4{,}096$。间距不均匀，是因为瓦片一次来 32 块，矩阵每 128 列一列瓦片，而一波取其中 108 块，因此新的一波在三列或四列瓦片之后开始。在我们的卡上，一波是四列瓦片，周期是干净的 512。平均 864 列会意味着 A100 的一个 SM 持有两个这样的程序。最后，一个头的键和值，1 或 2 MiB，至多大约是那块 L2 的 5%，因此我们预期我们的注意力计算核再次靠近库的。我们在任何运行之前设定的门槛更宽：在两种形状上都在库的计算核的两倍以内，并且至少比即时循环快十倍。落在这些界限之外的比值会让我们回到计算核。我们对 4,096 行上头乘积的那个凹陷不做预测。它属于一个库对一块芯片上一种形状的选择。

本节的测量，在一张 A100 PCIe 40 GB 上重复，裁定全部三点。在那之前，本节的数字是一张 RTX 4090 的，不是任何其他芯片的。
<!-- campaign: lm-hw-a100-microbench-v1 -->

```{.python .input #kernels-a100-twin}
%%tab pytorch
d2l.flash_sweep_table(d2l.hw_campaign_log('a100-microbench'))
```

一块 A100 会改变本节的数字。它不会改变它们所立的东西：这里每一个乘积都有成千上万行，有成千上万行时屋顶就在够得着的地方，对库的矩阵例程在大多数形状上如此，对注意力上六十行 Triton 也如此，而没有任何矩阵例程覆盖注意力。把行拿走，这一切就都没了。一次解码步把每一个权重矩阵与每位用户的一行相乘。对一位用户，那是每字节 1 次浮点运算，对 64 位用户大约是 64：一次解码步里唯一的复用是跨用户的复用，没有任何瓦片、缓存或编译器能加上工作负载（workload）里并不包含的复用。那时决定速度的是什么，是下一节的主题，而服务解码的那些计算核——:numref:`sec_lm_decode_kernels` 用本节的词汇写出它们——从那个事实出发。

## 小结

一个计算核是瓦片穿过内存层次的一份调度，它的速度由每一个字节在芯片上时参与多少次浮点运算来决定：对矩阵乘积的正方形瓦片是 $T / b_\textrm{el}$。一块单靠 DRAM 就能喂饱的瓦片，需要边长 $b_\textrm{el} R$，以及随脊点平方增长的累加器，多于 RTX 4090 和 A100 上一个 SM 的寄存器所能装下的。计算核到达屋顶，是因为 L2 缓存保留一起跑的瓦片所共享的东西：一块固定的 128 × 128 瓦片在 DRAM 只能以 61 喂它的地方跑到最高 163 TFLOP/s，在最后一波几乎空时跑到 115。在 Triton 里，不到六十行把一块查询瓦片和在线 softmax 的统计量留在寄存器里，在参考形状上赶上 PyTorch 的 FlashAttention 计算核，在 Qwen3-8B 的形状上达到它的十分之九。注意力并不保住普通乘积的那 97%：库的计算核跑到规格表速率的略低于十分之九，在参考形状上仍比作为框架运算循环的同一算法快大约 75 倍。编译器融合逐元素链和归约，做得和我们手写一样好，它并不把一串矩阵乘积跨过一个 softmax 来分块，而无论我们还是编译器，都帮不了只有一行的乘积。

## 练习

1. **循环的访存量。** 取本节的参考形状，8 条序列、4 个键值头、12,288 行叠起来的查询，以及 512 个键的块。
    1. 列出 `chunked_causal_attention` 循环体里读写一块得分各有一个元素的数组的那些运算，以及它们各自搬动的字节（这样一个数组在 bf16 下有 0.4 GB，在 fp32 下有 0.8 GB）。确认正文引述的每块 11 GB。
    1. 在 950 GB/s 下预测一次调用的时间，并与测得的 105 ms 相比较。你的计数漏掉了哪些运算，它们大到足以解释这个差别吗？
    1. 用 `inductor_kernels` 印出的计算核列表，对编译循环重复这个计数：每一个得分或权重的数组现在写一次、读一次或两次。把你的预测与测得的 18 ms 相比较。
   :exlabel:`ex_lm_hw_kernels-traffic`

1. **一块瓦片的形状。**
    1. 证明在累加器数目 $T_m T_n$ 给定的所有瓦片里，正方形的强度最大。
    1. 编译循环用库的一块 256 × 128 瓦片跑了它的一次乘积。它在 bf16 下的强度是多少，在 RTX 4090 上 DRAM 能以什么速率喂它？
    1. 8 位的操作数有 $b_\textrm{el} = 1$，上一节测得 8 位峰值速率是 bf16 速率的两倍。证明 :eqref:`eq_lm_hw_tile_roof` 所要求的瓦片，边长和累加器都与 bf16 相同。用一句话解释，为什么更窄的格式并不让屋顶更容易到达。
   :exlabel:`ex_lm_hw_kernels-tile-shapes`

1. **长上下文下的键和值。** 考虑 Qwen3-8B 在一条 32,768 个词元的序列上，用本节的计算核和 128 行查询瓦片。
    1. 计算核把一个头的键和值读多少次，它对照 DRAM 的强度是多少？
    1. 一个头的键和值有多少字节，全部 8 个键值头的呢？把两者都与 L2 的 72 MiB 相比较。
    1. [code] 假定程序按启动网格的顺序开始，因此一个头的查询瓦片在下一个头的之前。解释为什么这个顺序对你从上一部分得出的结论要紧。然后用 `d2l.attention_inputs` 和 `d2l.Benchmark` 在 4,096 和 32,768 个词元上给计算核计时，并以有用的浮点运算比较两个速率。
   :exlabel:`ex_lm_hw_kernels-long-context`

1. [code] **多一块瓦片。** 设 $n_\textrm{SM}$ 是你的 GPU 的 SM 数（RTX 4090 上 128，A100 上 108）。
    1. `d2l.tile_matmul` 使用 128 × 128 的瓦片。对 $K = 4{,}096$ 和 $N = 128$，一个有 $M = 128\, n_\textrm{SM}$ 行的乘积有多少块瓦片、多少波？再多 128 行的那个呢？
    1. 预测两个时间的比值，然后用 `d2l.Benchmark` 测量它。
    1. 用 `tile=(128, 64)` 跑更大的那个乘积。现在有多少块瓦片，你测到什么？说出一个有瓦片选择的计算核在这个形状上应当做什么。
    1. 在本节的波实验里，$\mathbf{B}$ 的每 128 列加上 32 块瓦片。对一块有 108 个 SM、每个 SM 持有一个程序的芯片，在哪些列数上新的一波开始？证明锯齿的齿相距 384 或 512 列，平均相距 432。前五个里哪一个最深？
   :exlabel:`ex_lm_hw_kernels-wave`

1. **注意力计算核的占用率。** 使用参考形状上溢出表的寄存器计数。
    1. 配置 64 × 32、4 个线程束的多少个程序装得进一个 SM 的 65,536 个寄存器？配置 128 × 128、8 个线程束的呢？
    1. 在参考形状上，两种配置各自的启动网格有多少个程序，它们构成多少波？
    1. 有因果跳过时，查询瓦片 $i$（从零计）的程序读前 $i + 1$ 块查询瓦片的键。最长的程序对平均程序的比值是多少？解释为什么波量化对这个计算核比对矩阵乘积的固定瓦片更不要紧。
   :exlabel:`ex_lm_hw_kernels-occupancy`

1. **反向传播。** :numref:`sec_attention-at-scale` 指出，FlashAttention 只存每一个查询的对数归一化因子 $m + \log s$，并在反向传播期间重计算得分。
    1. 给定对输出的梯度，写出对 $\mathbf{V}$、得分、$\mathbf{Q}$ 和 $\mathbf{K}$ 的梯度，针对一块查询瓦片和一块键瓦片的一对。数矩阵乘积，包括重计算得分的那一次，并预测反向对前向时间的比值。
    1. 这些梯度里哪些在查询瓦片上累加，哪些在键瓦片上累加？这对“每个程序完成自己的瓦片”这条规则意味着什么，一次反向传播需要多少个计算核？
    1. [code] Triton 文档的融合注意力教程包含一次反向传播。它的计算核期望键值头与查询头一样多，因此先展开参考形状的键和值（`repeat_interleave(3, dim=1)`）。给前向和反向计算核计时，并把比值与你的预测相比较。
   :exlabel:`ex_lm_hw_kernels-backward`

1. [code] **给编译循环做自动调优。** 用 `mode='max-autotune'` 编译 `d2l.chunked_causal_attention`。
    1. 在参考形状上给它计时，并用 `d2l.inductor_kernels` 列出它的计算核。列表里哪些行变了，哪些没有？
    1. 解释为什么对单独一次矩阵乘积的任何瓦片选择，都不能去掉编译循环留在内存里的那 3.2 GB 得分。
    1. 把块减到 64 个键，测量即时循环和编译循环的时间以及峰值内存（`d2l.peak_memory`）。对它们各自改变了什么，为什么？
   :exlabel:`ex_lm_hw_kernels-autotune`

1. **融合进投影的归一化。** 一个解码器层先做 RMSNorm，再做对查询、键和值的投影。把两者融合，省掉归一化后激活的一次写和一次读。
    1. 对 Qwen3-8B 在 bf16 下的 4,096 个词元，计算融合省下的字节，以及它们在 950 GB/s 下所花的时间。与投影在 160 TFLOP/s 下的时间相比较。收益能有多大？
    1. 对一个词元重复这个计算。现在哪些字节支配这一步？
    1. 一行的范数是对全部 $K$ 列的求和，而乘积的一块瓦片以板沿着 $K$ 走。描述一个正确的融合计算核。一个程序必须在它的第一块板之前算出它那些行的范数，还是可以在行走期间收集它们并在最后施加？（增益乘列，范数除行。）在任一种设计里，一行的范数在该行的瓦片之间被计算多少次，它的字节从内存的哪一级被服务？
    1. [code] 写出这个计算核，从 `d2l.tile_matmul` 背后的计算核出发，并对照两个分开的计算核测量它。
   :exlabel:`ex_lm_hw_kernels-fused-norm`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §22.2]{.kicker}

计算核、瓦片与融合<br>**瓦片与复用 · 屋顶条件 · 波量化 · Triton · 融合注意力计算核 · 编译器的极限**
:::
:::

::: {.slide title="一层注意力，三种写法：75 倍"}
[问题]{.kicker}

参考模型的注意力（12 个查询头、4 个键值头、头维度 64），在 8 条各 4,096 个词元的序列上。三行的算术相同。速率数有用的浮点运算：只有对角线以下的得分得分。

@!kernels-three-ways

::: {.d2l-note}
一串框架运算的循环、编译后的同一循环，以及 SDPA：PyTorch 的 `scaled_dot_product_attention`，一个融合计算核。融合计算核做了什么不同的事，我们能写出它吗？
:::
:::

::: {.slide title="即时循环是一个搬得分的程序"}
[105 ms 去了哪里]{.kicker}

- 一块得分有 $8 \cdot 4 \cdot 12{,}288 \cdot 512$ 个元素：fp32 下 0.8 GB。循环体对这样的数组走来走去，直到每块大约 11 GB、每次调用 90 GB 被搬走。
- 卡以 950 GB/s 读它的内存，因此 90 GB 要 95 ms。启动 167 个计算核至多解释时间的六分之一。

| 写法 | 每次调用的计算核 | 一个得分住在哪里 | ms |
|---|---|---|---|
| 即时循环 | 167 | 在 DRAM 里，被一个又一个计算核读写 | 105 |
| 编译循环 | 19 | 在 DRAM 里，全部块同时在（bf16 下 3.2 GB） | 18 |
| 融合计算核 | 1 | 在寄存器里，直到下一块键瓦片到来 | 1.4 |
:::

::: {.slide title="一个计算核是许多程序，每个拥有一块瓦片"}
[词汇]{.kicker}

在装入和存出之间，一个程序的数字在芯片上，对它们做算术不搬任何字节。瓦片是复用的单位。

| 术语 | 含义 | 在 RTX 4090 上 |
|---|---|---|
| 程序 | 计算核的一个实例，一个 SM 上的几个线程束（CUDA 里的线程块） | 128 个 SM，每个线程束 32 个线程 |
| 瓦片 | 一个程序拥有的那块输出；它的操作数经过寄存器 | 张量核心乘瓦片 |
| 占用率 | 一个 SM 一次持有的程序，受它的寄存器和共享内存限制 | 每个 SM 65,536 个寄存器，每个线程至多 255 |
| 波 | 发给 SM 的一轮程序 | 几乎空的最后一波让大多数 SM 闲着 |
| 启动 | 开始一个计算核的固定代价 | 设备上微秒，即时模式下几十微秒 |
:::

::: {.slide title="瓦片强度：每装入一字节的浮点运算"}
[推导]{.kicker}

一个程序拥有 $\mathbf{C} = \mathbf{A}\mathbf{B}$ 的一块 $T_m \times T_n$ 瓦片，并以深度 $T_k$ 的板沿着 $K$ 走。

- 一块板装入 $b_\textrm{el} T_k (T_m + T_n)$ 字节，并做 $2 T_m T_n T_k$ 次浮点运算，$b_\textrm{el}$ 是每个元素的字节数：

$$I(T_m, T_n) = \frac{2\, T_m T_n}{b_\textrm{el}\,(T_m + T_n)}, \qquad I = \frac{T}{b_\textrm{el}} \ \textrm{for a square tile}$$

- 板的深度消掉。一块瓦片是一个小的矩阵乘积：装入的每一个数遇见 $T$ 个伙伴。
- 脊点 $R = P / \beta$，峰值速率除以内存带宽，是芯片读一个字节时能做的算术。要从 DRAM 到达它，正方形瓦片需要 $T \ge b_\textrm{el} R$，以及 $4 T^2 \ge 4 b_\textrm{el}^2 R^2$ 字节的 fp32 累加器。

::: {.d2l-note .rule}
一块瓦片所需的片上内存随脊点的平方增长。
:::
:::

::: {.slide title="没有单块瓦片能从 DRAM 到达屋顶"}
[用数字写的屋顶条件]{.kicker}

正方形 bf16 瓦片的强度，以及每块芯片会需要的瓦片（表头用 $b$ 表示 $b_\textrm{el}$）：

@!kernels-tile-roof

::: {.d2l-note .warn}
RTX 4090：边长 328，累加器 420 KiB。A100：402，631 KiB。一个 SM 总共只有 256 KiB 寄存器。
:::
:::

::: {.slide title="两级复用：寄存器与 L2 缓存"}
[为什么乘积仍跑在屋顶上]{.kicker}

- 相邻的瓦片共享操作数板。若 L2 从一块板的第一次使用一直持有到最后一次，DRAM 就把每一个操作数字节供给一次。
- 缓存保留最近用过的东西：共享一块板的瓦片必须大约同时跑，一波所读的必须装进 L2。
- 寄存器必须持有一块对 L2 的速率来说足够大的瓦片，L2 必须持有一起跑的瓦片所共享的东西。对每一个计算核核对第二个。

| 一块 128 × 128 的 bf16 瓦片（64 FLOP/字节）由谁来喂 | 来源的速率 | 对照它的脊点 | 界限 |
|---|---|---|---|
| DRAM | 测得 0.95 TB/s（规格表 1.01） | 164 FLOP/字节，按规格表 | 61 TFLOP/s |
| L2 缓存，72 MiB | 大约 DRAM 的 5 倍 | 大约 33 FLOP/字节 | 计算屋顶 |
:::

::: {.slide title="权重乘积：一行时每字节 1 次浮点运算" layout="tall-output"}
[Transformer 所乘的形状]{.kicker}

每一次权重乘积把 $M$ 行激活与一个 $K \times N$ 矩阵相乘。一行时（解码）和 4,096 行时（训练、预填充）的强度：

@!kernels-gemm-shapes
:::

::: {.slide title="测量模型所跑的形状"}
[一张 RTX 4090 上的形状扫描]{.kicker}

::: {.cols .vc}
::: {.col}
- Qwen3-8B 的五个乘积，512 到 16,384 行：中位数 166 TFLOP/s，规格表 165。
- 虚线以上的点：卡跑到最高 2.79 GHz，规格表假定 2.52 GHz。
- 4,096 行上的头乘积跑到 109 TFLOP/s，低三分之一：cuBLAS 为这个形状挑了它 128 × 128 计算核的另一个变体。
:::

::: {.col .fig .big}
@!kernels-shape-sweep[out=2]
:::
:::
:::

::: {.slide title="波量化：512 列的锯齿"}
[瓦片对 SM]{.kicker}

::: {.cols .vc}
::: {.col}
- $M = K = 4{,}096$，固定 128 × 128 瓦片：$32 \lceil N / 128 \rceil$ 块瓦片，每波 128 块。
- 一波覆盖 $n_\textrm{SM} T_m T_n / M = 512$ 列。测得周期：512 列。
- 固定瓦片：115 到 163 TFLOP/s。cuBLAS：159 到 178，整个范围里三种瓦片。
- 一块 DRAM 只能以 61 喂的瓦片跑到 163 TFLOP/s：L2 在干活。
:::

::: {.col .fig .big}
@!kernels-sawtooth[out=2]
:::
:::
:::

::: {.slide title="Triton：一个程序的代码，瓦片作为变量"}
[这门语言]{.kicker}

编译器把每一块瓦片摊到程序的线程上。`triton.autotune` 可以通过给一份配置列表计时来选择 `num_warps` 和 `num_stages`。

| 概念 | 在 Triton 里 | 含义 |
|---|---|---|
| 程序 | `kernel[grid](...)`，`tl.program_id` | 启动网格里的一个位置，从而是它拥有的瓦片 |
| 瓦片 | `tl.load`、`tl.store`、`tl.constexpr` | 在内存和寄存器之间搬动的固定形状块 |
| 块指针 | `tl.make_block_ptr`、`tl.advance` | 在二维数组上滑动的窗口 |
| 乘积 | `tl.dot` | 张量核心上两块瓦片的乘积 |
| 线程束 | `num_warps` | 共享一个程序瓦片的那些线程 |
| 阶段 | `num_stages` | 在算术之前保持在途的循环瓦片 |
:::

::: {.slide title="第一个计算核：一次读、一次写的 RMSNorm"}
[每行一个程序]{.kicker}

每一行除以它均方的根，再乘以增益：对行的一次归约，然后是使用它的一次逐元素运算。

@-kernels-rmsnorm-kernel[1-10]

::: {.d2l-note}
在 `tl.load` 和 `tl.store` 之间，行在寄存器里。计算核把 $\mathbf{x}$ 读一次，把 $\mathbf{y}$ 写一次。
:::
:::

::: {.slide title="编译器写出这个计算核，做得和我们一样好"}
[给 RMSNorm 计时]{.kicker}

512 MiB 的 fp32 激活。速率是数组的一次读加一次写除以时间，对照卡读它内存的 950 GB/s。

@!kernels-rmsnorm-check

::: {.d2l-note}
公式在需要 2 遍的地方走了 7 遍，花 3.4 倍的时间。编译之后，它赶上我们的计算核。PyTorch 自己的 `F.rms_norm` 只达到读取速率的 70%，一个未决问题。
:::
:::

::: {.slide title="融合注意力：每块查询瓦片一个程序"}
[FlashAttention-2 的设计]{.kicker}

- 一个程序拥有一个头的 `block_q` 行查询。它在寄存器里保持查询以及它那些行的统计量 $m$、$s$ 和 $\mathbf{o}$。
- `block_k` 个键和值的瓦片从旁边经过：用 `tl.dot` 算得分，更新 $m$ 和 $s$，得到权重，再用第二次 `tl.dot` 加进 $\mathbf{o}$。
- 一个得分住在寄存器里，直到下一块键瓦片到来。最后程序除以 $s$ 一次，并存储它的输出瓦片。
- 程序从不通信。有分组的头时，查询头 $h$ 读键值头 $\lfloor h / g \rfloor$。

::: {.d2l-note .rule}
在线 softmax：$m' = \max(m, \max_j a_j)$，$s' = s\,e^{m - m'} + \sum_j e^{a_j - m'}$，$\mathbf{o}' = \mathbf{o}\,e^{m - m'} + \sum_j e^{a_j - m'}\mathbf{v}_j$。输出是 $\mathbf{o} / s$。
:::
:::

::: {.slide title="在线 softmax 的一块键值瓦片"}
[内层一步]{.kicker}

得分以 $\log_2$ 为单位，好让 `exp2` 代替指数；`m`、`s` 和 `acc` 就是 $m$、$s$ 和 $\mathbf{o}$。

@-kernels-flash-kernel[5-18]
:::

::: {.slide title="两个循环：未加掩码的瓦片，然后是对角线"}
[因果跳过]{.kicker}

第一个查询之前的键瓦片不需要掩码，`MASK` 是编译期常量，因此第一个循环不含掩码代码。对角线上的瓦片加掩码。最后一个查询之后的瓦片从不装入：一半的工作。

@-kernels-flash-kernel[40-54]
:::

::: {.slide title="为什么它跑在屋顶附近：K 和 V 留在 L2"}
[计算核搬动的字节]{.kicker}

$T_q$ 行的每一块查询瓦片读它那个头的全部键和值，因此对一条 $L$ 个词元的序列，它们被读 $L / T_q$ 次：

$$\frac{4 L^2 d_h}{(L / T_q)\; 2 L d_h\, b_\textrm{el}} = \frac{2\, T_q}{b_\textrm{el}}$$

- bf16 下 128 行时 128 FLOP/字节，低于 164 的脊点。单靠 DRAM：至多 122 TFLOP/s，64 行瓦片则 61。
- 一个头的键和值是 L2 的几个百分点，因此重读来自缓存。

@!kernels-shapes
:::

::: {.slide title="不到六十行 Triton 赶上库计算核"}
[结果]{.kicker}

每种形状十二种配置，对照 PyTorch 的 FlashAttention 计算核（SDPA），在一张 RTX 4090 上以有用的因果 TFLOP/s 计。对照 fp32 参照的误差大约是最大输出的 $2 \cdot 10^{-3}$。

| 形状 | 配置（`block_q` × `block_k`） | TFLOP/s | 占 SDPA |
|---|---|---|---|
| 参考 | 128 × 64，4 个线程束（最快） | 148 | 大约 100% |
| 参考 | 64 × 64，8 个线程束（最慢） | 68 | 不到一半 |
| 参考 | 编译循环 | 11 | 8% |
| Qwen3-8B | 128 × 128，8 个线程束（最快） | 133 | 大约 90% |
| Qwen3-8B | 64 × 32，8 个线程束（最慢） | 64 | 不到一半 |
| Qwen3-8B | 编译循环 | 21 | 14% |

::: {.d2l-note}
库的计算核跑到规格表 165 TFLOP/s 里的 146 和 144：注意力保住略低于十分之九，而不是普通乘积的 97%。
:::
:::

::: {.slide title="寄存器：一块瓦片必须装进它的线程"}
[读编译器的报告]{.kicker}

- 在 $d_h = 128$ 时，一块 128 × 128 瓦片的累加器和得分是 32,768 个 fp32 数：4 个线程束上每个线程 256 个，而一个线程有 255 个寄存器。
- 128 行瓦片、溢出 1 到 99 个字：最好的 98% 到 100%。100 或更多：57% 到 84%。
- 没有溢出不是保证：8 个线程束上的 64 行瓦片可以在没有溢出时跑到一半速度。

| Qwen3-8B：瓦片、线程束 | TFLOP/s | 每线程寄存器 | 溢出的字 |
|---|---|---|---|
| 128 × 128，8 个线程束 | 133 | 255 | 22 |
| 128 × 32，8 个线程束 | 129 | 255 | 0 |
| 128 × 64，4 个线程束 | 107 | 255 | 108 |
| 128 × 128，4 个线程束 | 75 | 255 | 248 |
| 64 × 32，4 个线程束 | 116 | 203 | 0 |
| 64 × 32，8 个线程束 | 64 | 174 | 0 |
:::

::: {.slide title="编译器停在哪里"}
[编译循环，一个计算核一个计算核]{.kicker}

@!kernels-inductor-kernels

- 三个生成的计算核装着全部八块的 softmax 算术，因此全部得分同时存在：bf16 下 3.2 GB。分块被撤销了。
- 融合逐元素链和归约是编译器的工作。围绕一个 softmax 把两次乘积重新分块，是另一种算法。
- `max-autotune` 为单独的乘积尝试瓦片，并让链保持原样。
:::

::: {.slide title="越过我们的前向计算核"}
[每种设计改变什么]{.kicker}

| 设计 | 它改变什么 |
|---|---|
| FlashAttention | 键瓦片在外层循环：一块查询瓦片的输出和统计量，对每一块键瓦片都去内存 |
| FlashAttention-2 | 查询瓦片在外层循环，每块一个程序；除以 $s$ 一次。其作者报告 A100 峰值的 50% 到 73% |
| FlashAttention-3 | 只加载或只计算的线程束，好让 softmax 与乘积重叠；需要 H100 的张量内存加速器。其作者报告最高 H100 峰值的 75%，对照 FlashAttention-2 的大约 35% |
| 融合的训练计算核 | 对词元块做交叉熵，从不持有全部 logit：Qwen3-8B 的 4,096 个词元在 fp32 下 2.5 GB |
:::

::: {.slide title="待定：A100 PCIe 40 GB 上的同样计算核"}
[待核对的预测]{.kicker}

尚未运行。在一张 A100 PCIe 40 GB（108 个 SM、40 MB 的 L2、脊点 201 FLOP/字节）上重复这些测量，裁定每一行，RTX 4090 的任何数字都不能代替 A100 的。不用跑就知道的：它的屋顶瓦片边长 402，累加器 631 KiB，因此它的计算核依赖 L2。

| 量 | 预测 | 什么会反驳它 |
|---|---|---|
| 固定 128 × 128 瓦片 | 远高于 DRAM 能喂的 100 TFLOP/s（$64 \times 1.555$ TB/s） | 靠近 100 的速率：L2 没有服务这些瓦片 |
| 锯齿 | 齿相距 384 或 512 列，平均 432 | 平均 864：每个 SM 两个程序 |
| 注意力计算核 | 靠近库的计算核；门槛是两种形状上都在 2 倍以内，并且是即时循环的 10 倍 | 落在门槛之外的比值 |
:::

::: {.slide title="核对：瓦片、波与重读"}
[核对]{.kicker}

1. 一块正方形 bf16 瓦片边长 256。它每装入一字节做多少次浮点运算，0.95 TB/s 的 DRAM 能以什么速率喂它？
2. 一块芯片有 108 个 SM，每个持有一个带 128 × 128 瓦片的程序。一个有 4,096 行的乘积，一波平均覆盖多少列，为什么它的锯齿齿距不均匀？
3. 16,384 个词元、128 行查询瓦片、头维度 128、bf16 下的注意力：一个头的键和值被读多少次，它们有多少字节？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** (1) 128 FLOP/字节，大约 122 TFLOP/s。(2) $108 \cdot 128 \cdot 128 / 4{,}096 = 432$ 列；瓦片每 128 列来 32 块，因此一波在 3 或 4 列瓦片之后开始，384 或 512 列。(3) 128 次；$16{,}384 \cdot 128 \cdot 2 \cdot 2$ 字节，即 8 MiB。
:::
:::
:::

::: {.slide title="小结：什么把一个计算核放到屋顶上"}
[要点]{.kicker}

| 问题 | 回答 | RTX 4090 上的数字 |
|---|---|---|
| 什么决定一个计算核的速度？ | 一个字节在芯片上时参与的浮点运算 | 128 × 128 的 bf16 瓦片：64 FLOP/字节 |
| 单块瓦片能从 DRAM 到达屋顶吗？ | 不能：它的累加器随脊点的平方增长 | 边长 328，420 KiB，对照 256 KiB 寄存器 |
| 什么合上这个差距？ | L2 持有一起跑的瓦片所共享的东西 | DRAM 喂 61 的地方 163 TFLOP/s |
| 固定瓦片的代价是什么？ | 最后一波里闲着的 SM | 512 列的锯齿，115 到 163 TFLOP/s |
| 我们能写出注意力计算核吗？ | 能，不到六十行 Triton | 大约库计算核的 100% 和 90%，库本身在 165 TFLOP/s 里的 146 |
| 编译器做什么？ | 它融合逐元素链和归约，不融合跨过 softmax 的乘积 | RMSNorm：与我们的相等；注意力：8% 到 14% |
| 这一切何时都帮不上？ | 在一行时 | 每一个权重乘积都在 1 FLOP/字节 |
:::
