# 混合架构（Hybrid Architectures）
:label:`sec_hybrids`

<!-- execution: locked; requires: gpu-2h -->

本章的每一个模型都改进了固定大小的状态（fixed-size state）*怎样*被更新，从门（gate）到选择性的动态，再到做误差校正（error correction）的 delta 规则（delta rule），但它们没有一个能够存储比状态的大小所允许的更多信息。当用户把一张有 64 个产品编码和价格的表贴进提示（prompt），并要其中的 20 个时，Transformer 回头查看它完整的键值缓存（key–value cache, KV cache），取回精确的词元（token），而一个纯粹的循环模型只有它在知道哪些条目会被查询之前、压缩进固定状态里的那些东西。上下文内检索（in-context retrieval）——出现在少样本提示（few-shot prompting）、检索增强生成（retrieval-augmented generation）和代码编辑里——正是固定状态的序列模型撞上硬天花板的地方。

生产中的循环语言模型（language model）采取的补救是务实的：在循环块之间交错进一小部分完整的注意力（attention）层（layer）。下面我们建立固定状态回忆（recall）的两条基本界限——一条信息论的比特计数界，以及 Welch 关于键（key）重叠的几何下界——在多查询联想回忆（associative recall）和字节级（byte-level）的 WikiText-103 上比较纯的门控 DeltaNet（Gated DeltaNet）、纯注意力和一个 `GA` 混合，消融（ablation）那次把相邻的键词元和值词元配成对的短逐通道卷积（depthwise convolution），量化 256K 上下文（context）长度上推理（inference）时键值缓存的节省，并汇总本章涵盖的全部序列记忆。

```{.python .input #hybrids-hybrid-architectures}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #hybrids-hybrid-architectures}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 固定大小状态的界限（Limits of a Fixed-Size State）

### 数比特（Counting Bits）

由鸽巢原理（pigeonhole principle），一份有 $M$ 个数、每个存 $b$ 比特的状态，至多有 $2^{Mb}$ 种不同的配置。要区分并复现从大小为 $V$ 的词表（vocabulary）里抽出的、长度为 $k$ 的全部 $V^k$ 种序列，状态必须满足 :cite:`Jelassi.Brandfonbrener.Kakade.ea.2024`：

$$Mb \ge k \log_2 V.$$
:eqlabel:`eq_hy-counting`

因此一个固定状态能够回忆的词元个数的最大值随状态大小 $M$ 线性增长，并且与上下文长度 $T$ 完全无关；而 Transformer 的键值缓存随 $T$ 线性增长，并且永不饱和。

实践中，线性的矩阵记忆远在用尽原始比特计数之前就撞上几何界限。在下面的联想回忆基准里，一条序列至多存储 64 对，键从 128 个符号里抽，值从 4 个符号里抽（表的信息至多 $128 \times 2 = 256$ 比特，64 个值则是 $64 \times 2 = 128$ 比特），而两层 `GatedDeltaNet`、每层 8 个 $4 \times 4$ 的 float32 状态的头，持有 $256 \times 32 = 8{,}192$ 比特——是所需比特的 $30$ 倍以上。为什么一份矩阵记忆在远低于它的原始比特计数时就丢失键值对？

### 重叠的键（Overlapping Keys）

无论矩阵头 $\mathbf{S} \in \mathbb{R}^{d_v \times d_k}$ 是加法更新（:numref:`sec_matrix-state`），还是经由 delta 规则走向最小二乘（least squares）拟合（:numref:`sec_deltanet`），要对任意的值做精确的线性读出 $\mathbf{S}\mathbf{k}_j = \mathbf{v}_j$，所存的键都必须线性无关——而 $\mathbb{R}^{d_k}$ 至多容纳 $d_k$ 个线性无关的向量。一旦所存键的个数 $m$ 超过头的维度 $d_k$，无论训练（training）怎样选取它们，这些键*必定*重叠。

**命题（Welch 界）。** 设 $\mathbf{k}_1, \ldots, \mathbf{k}_m$ 是 $\mathbb{R}^{d_k}$ 中的单位向量，且 $m > d_k$。那么所有不同的对 $i \neq j$ 上，平均的平方内积（inner product）至少是 :cite:`Welch.1974`：

$$\frac{m - d_k}{d_k\,(m - 1)}.$$
:eqlabel:`eq_hy-welch`

**证明。** 令 $\mathbf{G} = \sum_{i=1}^m \mathbf{k}_i \mathbf{k}_i^\top \in \mathbb{R}^{d_k \times d_k}$。它的迹是 $\sum_{i=1}^m \|\mathbf{k}_i\|^2 = m$，因此它的 $d_k$ 个特征值（eigenvalue）求和为 $m$。由 Cauchy–Schwarz，这些特征值的平方之和等于 $\|\mathbf{G}\|_F^2 = \sum_{i,j} (\mathbf{k}_i^\top \mathbf{k}_j)^2$，至少是 $m^2 / d_k$。减去 $m$ 个对角项 $(\mathbf{k}_i^\top \mathbf{k}_i)^2 = 1$，在 $m(m - 1)$ 个非对角对上至少留下 $m^2 / d_k - m = m(m - d_k)/d_k$。$\blacksquare$

在维度 $d_k = 4$ 的头里，$m = 64$ 个单位键的平均平方重叠至少是 $60 / (4 \times 63) \approx 0.24$——与随机单位向量几乎分不出来（$1/d_k = 0.25$）。把头加宽到 $d_k = 16$，把 Welch 地板降到 $48 / (16 \times 63) \approx 0.05$。

这预言了多查询联想回忆上两个清楚的实验迹象：

1. 纯 `GatedDeltaNet` 的栈会随着所存的对数 $n$ 长过它的状态容量（capacity）而变差，而把它每层的状态条目翻成四倍（在固定宽度 $d = 32$ 下，从 $8 \times 4^2 = 128$ 到 $2 \times 16^2 = 512$），会把变差推移到大约 $4\times$ 更高的对数负载。
2. 只把两个循环块里的一个换成完整的因果（causal）注意力（`GA`），容量的下跌就整个消失，因为注意力层把每一个词元留在它的缓存（cache）里。

## 有一层注意力时的回忆（Recall with One Attention Layer）

### 四个模型（Four Models）

我们在多查询联想回忆上测试四个两块的 `d2l.SeqLM` 模型（$d = 32$）（`num_keys=128`，`num_values=4`，负载 $n \in \{4, 8, 16, 32, 64\}$）：

- **`Gated DeltaNet`（`GG`）：** 8 个大小为 4 的头（每层 $128$ 个状态条目）；
- **`Gated DeltaNet, 4x state`（`GG, num_heads=2`）：** 2 个大小为 16 的头（每层 $512$ 个状态条目，参数（parameter）个数相同）；
- **`attention`（`AA`）：** 2 头的因果注意力（`d2l.AttentionMixer`），在 $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$ 上有同样的宽度为 4 的逐通道因果卷积，并且没有位置编码（positional encoding）（`rope=False`）；
- **`hybrid`（`GA`）：** 块 1 是 `GatedDeltaNet`，块 2 是 `AttentionMixer`。

```{.python .input #hybrids-four-models-2}
%%tab pytorch
def recall_model(layout, num_heads=8, conv_width=4, num_hiddens=32):
    """SeqLM whose mixers are given by letters: G(ated DeltaNet) with
    num_heads heads, A(ttention) with two; tokens: 4 values, 128 keys, and
    the filler."""
    make = {'G': lambda: d2l.GatedDeltaNet(
                num_hiddens, num_heads, conv_width=conv_width,
                timescales=(256, 2048)),
            'A': lambda: d2l.AttentionMixer(num_hiddens, num_heads=2,
                                            conv_width=4, rope=False)}
    return d2l.SeqLM(4 + 128 + 1, num_hiddens, [make[c]() for c in layout])
```

```{.python .input #hybrids-four-models-2}
%%tab jax
jax.config.update('jax_default_matmul_precision', 'float32')  # Not TF32

def recall_model(layout, num_heads=8, conv_width=4, num_hiddens=32):
    """SeqLM whose mixers are given by letters: G(ated DeltaNet) with
    num_heads heads, A(ttention) with two; tokens: 4 values, 128 keys, and
    the filler."""
    rngs = nnx.Rngs(d2l.get_key())  # A new initialization each call
    make = {'G': lambda: d2l.GatedDeltaNet(
                num_hiddens, num_heads, conv_width=conv_width,
                timescales=(256, 2048), rngs=rngs),
            'A': lambda: d2l.AttentionMixer(num_hiddens, num_heads=2,
                                            conv_width=4, rope=False,
                                            rngs=rngs)}
    return d2l.SeqLM(4 + 128 + 1, num_hiddens, [make[c]() for c in layout],
                     rngs=rngs)
```

### 回忆的参数扫描（The Recall Sweep）

我们用 `d2l.train_recall` 把每种架构的两个随机种子（seed）训练 2,000 次更新，并跨对数负载评估准确率（accuracy）。

```{.python .input #hybrids-the-recall-sweep-2}
%%tab pytorch, jax
arms = {'Gated DeltaNet': dict(layout='GG'), 'attention': dict(layout='AA'),
        'hybrid': dict(layout='GA'),
        'Gated DeltaNet, 4x state': dict(layout='GG', num_heads=2)}
recall = {}
for name, arm in arms.items():
    models = [recall_model(**arm) for _ in range(2)]
    recall[name] = [d2l.train_recall(model, num_keys=128) for model in models]
    print(f'{name:25s} {d2l.num_params(models[0]):,} parameters')
```

现在把每个实验臂（arm）的两次运行上的回忆曲线取平均，并把准确率画成所存对数 $n \in \{4, 8, 16, 32, 64\}$ 的函数：

```{.python .input #hybrids-the-recall-sweep-3}
%%tab pytorch, jax
pairs = list(recall['hybrid'][0])
runs = {name: np.array([[run[n] for n in pairs] for run in two])
        for name, two in recall.items()}  # Two rows, one per run
d2l.plot(pairs, [r.mean(0) for r in runs.values()], 'pairs in the sequence',
         'recall, mean of two runs', legend=list(runs), xscale='log',
         ylim=(0, 1.05), fmts=('-o', '-s', '--x', '-^'), figsize=(4.5, 3),
         legend_loc='lower left')
d2l.plt.xticks(pairs, pairs)  # Ticks at the numbers of pairs
print(f'{"pairs":25s}', ''.join(f'{n:>11d}' for n in pairs))
for name, r in runs.items():
    print(f'{name:25s}', ''.join(f'{a:6.2f}/{b:.2f}' for a, b in r.T))
```

两条预言都成立：

1. **`GatedDeltaNet` 的状态容量缩放：** 每层 128 个状态条目时（`GG`），回忆从 4 对时的大约 $1.00$ 掉到 32 对时的 $0.6$ 到 $0.7$ 之间，64 对时大约 $0.5$。把状态翻成四倍、达到每层 512 个条目（`Gated DeltaNet, 4x state`），回忆一直到 32 对都保持在 $1.00$ 附近。在 64 对时它回忆起大多数的对，大约在 $0.8$ 到 $1.0$ 之间，视那一次运行而定。
2. **一层注意力恢复精确回忆：** `attention`（`AA`）和 `hybrid`（`GA`）在每一次运行里、在直到 64 对的每一个负载上都达到 $1.00$ 的回忆——与 :citet:`Waleffe.Byeon.Riach.ea.2024` 的大规模发现一致。

### 短卷积（The Short Convolution）

为什么我们在循环混合器和注意力混合器前面放一次宽度为 4 的逐通道因果卷积？在联想回忆里，每个值在词元 $t$ 到达，紧接在它的键于词元 $t - 1$ 到达*之后*。没有局部的词元混合（`conv_width=1`），单独一层矩阵状态在第 $t$ 步只看得到值词元，无法把它绑定到前面的键词元上。我们把 `GG` 的 `conv_width` 设为 1，来消融这个卷积：

```{.python .input #hybrids-the-recall-sweep-4}
%%tab pytorch, jax
no_conv = [d2l.train_recall(recall_model('GG', conv_width=1), num_keys=128)
           for _ in range(2)]  # Width 1: only scales and shifts each channel
print(f'{"pairs":25s}', ''.join(f'{n:>11d}' for n in pairs))
for name, (a, b) in [('Gated DeltaNet', recall['Gated DeltaNet']),
                     ('without the convolution', no_conv)]:
    print(f'{name:25s}', ''.join(f'{a[n]:6.2f}/{b[n]:.2f}' for n in pairs))
```

去掉宽度为 4 的因果卷积，会在每一个负载上拉低回忆（大约 10 到 35 个百分点，连 4 对的回忆也掉到 $0.8$ 到 $0.9$ 之间）。

## 同等大小下的语言建模（Language Modeling at Equal Size）

纯 `GatedDeltaNet`（`GGGG`）、3 比 1 的混合（`GGGA`），以及纯因果的 `attention`（`AAAA`），在我们的字节级 WikiText-103 基准上（`d2l.SeqLM`，宽度 $d = 256$ 的 4 个块）比较起来如何？我们问两次：先在本章一直用的 128 字节窗口上，再在 1,024 字节的窗口上，看更长的上下文是否把固定状态和不断增长的缓存分开。两次都训练 8,000 步，而不是前面各节的 1,000 步，因为模型要到训练较晚的时候才学会使用远处的上下文。因此下面的损失（loss）低于前面正文表格里的那些，不能拿来和它们比。

### 短窗口（Short Windows）

我们先加载 128 字节的 `WikiText103` 数据集（dataset）：

```{.python .input #hybrids-language-modeling-3}
%%tab pytorch, jax
data = d2l.WikiText103(batch_size=64, num_steps=128)
```

要公平，这个比较还需要再加一个实验臂。Mamba、门控线性注意力（gated linear attention, GLA）和 Gated DeltaNet 都在循环之前用宽度为 4 的因果卷积混合相邻词元，而我们正文基准里的注意力混合器一直没有。于是 `GatedDeltaNet` 对 `attention` 的领先，可能属于卷积，而不属于记忆。我们像回忆实验里那样，在第四个实验臂里给注意力同样的卷积。

为此，`text_model(layout, d)` 构造一个 4 块的 `d2l.SeqLM`，它的混合器遵循一个四字母的 `layout` 字符串：`'G'`（`GatedDeltaNet`，4 个头），`'A'`（`AttentionMixer`，8 个头），`'C'`（同样的注意力，前面加一次宽度为 4 的因果卷积），以及 `'R'`（一个 `GRU`，留给下面更长的窗口）：

```{.python .input #hybrids-language-modeling-4}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32
text_mixers = {'R': lambda d: d2l.Recurrent(d2l.init_lecun(
                   nn.GRU(d, d, batch_first=True))),
               'G': lambda d: d2l.GatedDeltaNet(d, num_heads=4),
               'A': lambda d: d2l.AttentionMixer(d, num_heads=8),
               'C': lambda d: d2l.AttentionMixer(d, num_heads=8,
                                                 conv_width=4)}

def text_model(layout, d):  # 256 byte values; one block per letter
    return d2l.SeqLM(256, d, [text_mixers[c](d) for c in layout]).to(
        d2l.try_gpu())
```

```{.python .input #hybrids-language-modeling-4}
%%tab jax
jax.config.update('jax_default_matmul_precision',
                  'tensorfloat32')  # fp32 matmuls may use tf32
text_mixers = {
    'R': lambda d, rngs: nnx.RNN(nnx.GRUCell(
        d, d, recurrent_kernel_init=nnx.initializers.lecun_normal(),
        rngs=rngs), unroll=8),
    'G': lambda d, rngs: d2l.GatedDeltaNet(d, num_heads=4, rngs=rngs),
    'A': lambda d, rngs: d2l.AttentionMixer(d, num_heads=8, rngs=rngs),
    'C': lambda d, rngs: d2l.AttentionMixer(d, num_heads=8, conv_width=4,
                                            rngs=rngs)}

def text_model(layout, d):  # 256 byte values; one block per letter
    rngs = nnx.Rngs(d2l.get_key())
    return d2l.SeqLM(256, d, [text_mixers[c](d, rngs) for c in layout],
                     rngs=rngs)
```

我们经由 `d2l.text_table`，在宽度 $d = 256$ 上把 `'GGGG'`、`'GGGA'`、`'AAAA'` 和 `'CCCC'` 各训练两遍，每遍 8,000 步：

```{.python .input #hybrids-language-modeling-5}
%%tab pytorch, jax
arms = {'Gated DeltaNet': ('GGGG', 256), 'hybrid': ('GGGA', 256),
        'attention': ('AAAA', 256),
        'attention, conv': ('CCCC', 256)}  # Width 256, four blocks each
trained = d2l.text_table(text_model, arms, data, num_steps=8000)
```

在 128 字节的窗口上，四个实验臂里有三个收在一起：`Gated DeltaNet` 大约是每字节 $1.16$ 奈特（nat），`GGGA` 混合与带卷积的注意力大约是 $1.15$。只有不带卷积的 `attention` 单独落在后面，大约落后 $0.03$，在 $1.18$。在这个长度上，损失由局部句法主导：一个窗口的前 16 个字节之后它几乎不再变化（:numref:`subsec_deep-rnn`），因此这张表主要度量一个混合器把相邻字节结合得好不好。

于是，卷积解释了普通注意力的全部差距。有了它，注意力与混合持平。二者领先 `Gated DeltaNet` 至多 $0.01$，大约就是同一个实验臂两次运行之间的差别，所以我们不从中读出排名。在短窗口上，矩阵记忆和缓存都没有一种局部混合解释不了的优势，混合模型那单独的一层注意力也没有我们测得到的增添。那一层要紧的地方，是需要精确的长程查找之处（练习 :exref:`ex_hybrids-recall-in-text`）。窗口一旦够长，它在真实文本上还要紧吗？

### 长窗口（Long Windows）

128 字节的窗口既显不出固定状态相对于不断增长的缓存失去了什么，也显不出向量状态相对于矩阵记忆失去了什么。因此我们在 1,024 字节的窗口上训练四种混合器：一叠 `GRU`（`'RRRR'`）、`Gated DeltaNet`、`GGGA` 混合，以及带卷积的注意力。批量（batch）大小从 64 降到 8，使每一步仍然看到同样多的字节，8,000 步仍然看到同样多的文本。

```{.python .input #hybrids-language-modeling-at-equal-size-1}
%%tab pytorch, jax
long_data = d2l.WikiText103(batch_size=8, num_steps=1024)  # Same bytes/step
long_arms = {'GRU': ('RRRR', 256), 'Gated DeltaNet': ('GGGG', 256),
             'hybrid': ('GGGA', 256), 'attention, conv': ('CCCC', 256)}
long_trained = d2l.text_table(text_model, long_arms, long_data,
                              num_steps=8000)  # Long context needs training
```

对一个窗口取平均，会藏起每个模型的收获落在窗口的什么位置。一个用上整个上下文的模型，会随着位置增长继续变好；一个只摘要最近若干字节的模型，则会很早停止变好。为了把二者分开，我们把两次运行的验证损失，在长度逐倍加长的位置区间 $[a, 2a)$ 上取平均，从字节 16–31 直到字节 512–1,023：

```{.python .input #hybrids-language-modeling-at-equal-size-2}
%%tab pytorch, jax
losses = {name: np.mean([d2l.loss_by_position(model, long_data)
                         for model in models], 0)  # Mean of the two runs
          for name, models in long_trained.items()}
starts = [16, 32, 64, 128, 256, 512]  # Bands [a, 2a) of positions
bands = {name: [loss[a:2 * a].mean() for a in starts]
         for name, loss in losses.items()}
d2l.plot(starts, list(bands.values()), 'positions [a, 2a) in the window',
         'validation loss (nats/byte)', legend=list(bands), xscale='log',
         fmts=('-o', '-s', '--x', '-^'), figsize=(4.5, 3))
d2l.plt.xticks(starts, starts)  # Ticks at the first position of each band
print(f'{"positions":16s}', ''.join(f'{f"{a}-{2 * a - 1}":>10s}'
                                   for a in starts))
for name, band in bands.items():
    print(f'{name:16s}', ''.join(f'{v:10.3f}' for v in band))
```

更长的窗口帮助我们在两种长度上都训练过的每一个模型。`Gated DeltaNet` 收在 $1.11$ 到 $1.12$ 之间，混合收在 $1.07$ 到 $1.08$ 之间，而在 128 字节的窗口上它们是 $1.16$ 和 $1.15$。带卷积的注意力在大多数运行里收在大约 $1.07$。大约五次运行里有一次收在 $1.12$ 附近，原因我们下面给出。`GRU` 达到 $1.09$。它是最慢的实验臂，而且慢出一大截，每步时间大约是下一个最慢者的两倍或更多，因为它是唯一一个把窗口一步接一步处理的。

在短窗口上持平的三个实验臂，不再持平，表的各列显示它们在哪里分开。从一个窗口的前 128 个字节到最后的 512 个字节，`GRU` 的损失下降大约 $0.07$，`Gated DeltaNet` 下降大约 $0.08$。混合收获大约 $0.13$，注意力在大多数运行里收获大约 $0.16$。图把这份收获定位得更细。直到第 127 个字节，固定状态都站得住：`GRU` 在每一个区间里都最低，注意力在开头的几个区间里最高，混合与纯 `Gated DeltaNet` 分不出来。过了第 128 个字节，`GRU` 和 `Gated DeltaNet` 再收获的就很少了，到最后一个区间大约再有 $0.03$。混合继续下降。它在第 128 个字节处把 `Gated DeltaNet` 甩在后面，从第 256 个字节起也低于 `GRU`。在字节 512–1,023，它领先 `Gated DeltaNet` 大约 $0.05$，领先 `GRU` 大约 $0.02$。这份领先全部来自它第四个块里的那一层注意力。

注意力下降得最远，但并不是每一次运行都如此。大多数运行在字节 512–1,023 上收在 $1.03$ 到 $1.04$，大约领先混合 $0.02$，是四个模型里最好的。大约五次里有一次滞后。它整体收在 $1.12$ 左右，最后一个区间大约 $1.10$，并不比 `Gated DeltaNet` 更好。图显示的是表里两次运行的均值，因此其中一次若是这样的运行，注意力曲线就收在混合的上面，而不是下面。

两类运行只差一个事件。在开头大约一千步里，所有运行跟着同一条训练损失。在大多数运行里，损失随后突然下降大约 $0.05$，发生在 1,000 步到 5,000 步之间的某一步。滞后的运行平滑地下降，始终不出现这次下跌。这次下跌就是注意力学会复制的时刻。文本会重复自己：一个名字、一个日期或一个短语，常常在一千字节之内再次出现。一个模型若能找到它刚刚读过的那些字节更早的一次出现，并预测当时跟在它们后面的那个字节，就会在每一次这样的重复上有收获。:citet:`Olsson.Elhage.Nanda.ea.2022` 把这条回路称为*归纳头*（induction head），我们在 :numref:`sec_what-attention-computes` 里见过它。我们可以直接检验。在第二半重复第一半、长度为 512 字节的窗口上，出现过这次下跌的运行，预测第二份拷贝的损失是第一份的 $0.6$ 到 $0.8$。滞后的运行对两份拷贝的预测损失几乎相同，贯穿全部 8,000 步。在一个窗口的前 128 个字节上，没什么可复制的，两类运行分不出来。

滞后的运行并不不稳定。它的损失不发散，梯度（gradient）也和其他运行一样大。它只是晚了。回路形成的那一步随随机种子而变，而余弦调度（cosine schedule）在大约第 6,000 步之后留下的学习率（learning rate）已经很小，因此到那时还没有形成这条回路的运行，就再也不会形成它。短卷积在这里的作用和在回忆任务里一样：没有它，大多数运行到第 5,000 步还没有出现下跌。我们也试过别的学习率、不用权重衰减（weight decay），以及不同的注意力头个数。失手在某一种情形下变得更少，但没有一种情形下消失。这种突然的下跌，在网络必须用各自单独几乎没用的零件去组装一条回路时很典型，也是在给两种架构排名之前、要训练不止一个随机种子的好理由。

于是，有了长上下文和足够的训练，文本显示出回忆任务所显示的东西的一种较弱的形式。不断增长的缓存从远处的字节上收获最多，三层循环之中的单独一层注意力收回这份收获的很大一部分，而单独一份固定状态收获最少。128 字节的窗口上没有远处的字节可用，这就是短窗口的那张表显不出这一点的原因。

## 推理时的内存（Inference Memory）

在自回归（autoregressive）生成期间，每条序列的内存既决定最大的服务批量，也决定受内存带宽限制的解码（decoding）速度：

- **分组查询注意力（grouped-query attention, GQA）层**（$n_\textrm{kv} = 8$ 个维度 $d_\textrm{head} = 128$ 的键值头，16 位浮点数）：每个词元存储 $2 \times n_\textrm{kv} \times d_\textrm{head} \times 2 = 4\textrm{ KB}$——在 $T = 128\textrm{K}$ 个词元时，每一层达到 $512\textrm{ MB}$。
- **循环 / 矩阵状态层**（例如宽度 $4{,}096$、有 $8{,}192$ 个通道（channel）、状态维度 $128$、16 位浮点数的 Mamba-2）：存储固定的 $8{,}192 \times 128 \times 2 = 2\textrm{ MB}$，*与上下文长度无关*（仅仅 $512$ 个词元之后，就被注意力层的键值缓存超过）。

在混合架构里，只有注意力层累积不断增长的键值缓存（:numref:`fig_hy-cache`）。一个有 4 层注意力的 32 层模型（8 层里有 1 层，如 Jamba :cite:`Lieber.Lenz.Bata.ea.2024`）把 256K 词元的缓存从 $32\textrm{ GB}$ 削到 $4\textrm{ GB}$，而 3 比 1 的 Gated DeltaNet 混合，例如 Qwen3-Next :cite:`Qwen.Team.2025` 与 Kimi Linear :cite:`Kimi.Team.2025b`，把键值缓存减小到 $1/4$。

![生成期间每条序列所持的内存，相对上下文长度，对象是一个 32 层的模型，带分组查询注意力（8 个维度 128 的键值头）和 Mamba-2 大小的循环状态，数为 16 位。Transformer 的缓存在 256K 个词元时达到 32 GB；纯粹的循环模型在每一个长度上都停在 64 MB；有 4 层注意力的混合持有 Transformer 缓存的八分之一。](../img/mdl-modernrnn-hybrid-cache.svg)
:label:`fig_hy-cache`

## 本章几种记忆的比较（The Chapter's Memories Compared）
:label:`subsec_hy-memories`

:numref:`tab_hy-memories` 把本章搭过的每一种序列混合器与因果注意力和混合放在一起比较（$d$ 表示模型宽度，$N$ 表示状态维度，Mamba 里 $H = 2d$ 是扩展后的通道数，$h$ 是头的个数，$T$ 是序列长度）。

:本章的记忆。文本：字节级 WikiText-103 上、128 字节窗口的验证损失，单位是每字节奈特，每个模型两次运行；参数个数在括号里。本节的模型训练了 8,000 步，其余的训练了 1,000 步，因此只有步数相同的损失才能比较。在 1,024 字节的窗口上、8,000 步之后，带卷积的注意力在大多数运行里领先，排在混合、GRU 和 Gated DeltaNet 之前。
:label:`tab_hy-memories`

| 记忆 | 生成时每层的状态 | 训练 | 合成任务 | 文本 |
| :-- | :-- | :-- | :-- | :-- |
| LSTM、GRU | $2d$、$d$ | 一步接一步 | 从接近 1 出发的门把一个符号保留 200 步；从一半出发，50 步就丢掉 | 1.29 到 1.30（4.3 M、3.8 M） |
| minGRU | $d$ | 扫描（scan） | 100 步之后停留在随机水平；用上 S4D 的时间尺度（timescale），1,000 步之后仍能回忆 | 1.34 到 1.35（2.8 M） |
| S4D | $dN$ | 卷积或扫描 | 1,000 步之后仍能回忆；选择性复制（selective copying）上至多五次里有一次 | 未训练 |
| Mamba | $HN$ | 扫描 | 选择性复制上 0.98 或更高 | 1.30（4.0 M） |
| 门控线性注意力 | $d^2/h$ | 分块 | 128 个条目时大约回忆起 64 对的一半，512 个条目时更多 | 未训练 |
| Gated DeltaNet | $d^2/h$ | 带三角求解的分块 | 被改写的键里 0.95 或更多，对照门控线性注意力大约 0.9 | 8,000 步之后 1.16（3.6 M） |
| 注意力 | $2dT$ | 在所有位置上的融合注意力 | 每一个负载上的每一对 | 1.38 到 1.39；8,000 步之后 1.18，带宽度为 4 的卷积时 1.15（3.3 M） |
| 混合 | 循环状态，再加上每一层注意力的 $2dT$ | 两者都有 | 每一对，注意力在两个块中的一个里 | 8,000 步之后 1.15（3.5 M） |

横着读这些列，设计上的权衡可以概括成：

- 对于**低功耗的流式处理，或连续的传感器 / 音频处理**，若并不要求精确查找任意的过去词元，经典的门控循环或选择性状态空间模型（selective state space model）提供紧凑的 $O(1)$ 状态处理。
- 对于**长上下文的基础模型（foundation model）**，把可分块并行的 delta 规则矩阵循环（`GatedDeltaNet`）或选择性状态空间模型（`Mamba-2`）与一小部分完整注意力层交错（$1{:}3$ 到 $1{:}7$），就把并行的线性时间训练、$4\times$–$8\times$ 更小的推理键值缓存，以及精确的内容寻址回忆结合在一起。

## 小结

一份有 $M$ 个数、每个 $b$ 比特的固定大小状态，至多能区分 $2^{Mb}$ 段历史（要回忆来自词表 $V$ 的 $k$ 个词元，需要 $Mb \ge k \log_2 V$）。在矩阵状态层里，容量更早地被几何约束住：由 Welch 界，$m > d_k$ 个 $\mathbb{R}^{d_k}$ 中的单位键，平均平方重叠至少是 $(m - d_k)/(d_k(m - 1))$，于是在加法更新和 delta 规则更新下都造成跨键干扰。在多查询联想回忆上，纯 `GatedDeltaNet` 模型一旦对数长过它的状态条目就开始变差，而把状态条目翻成四倍，容量按比例缩放；把单独一个循环块换成完整注意力（`GA`），则在所有负载上恢复 $100\%$ 的回忆。混合器前面一次宽度为 4 的因果卷积是必需的，这样相邻的键词元和值词元才能在单独一层之内绑定。在字节级文本上差别更小，而且取决于窗口的长度。在 128 字节的窗口上，`Gated DeltaNet`、混合，以及带卷积的注意力，在 8,000 步之后彼此相差大约 $0.01$ 每字节奈特以内，而普通注意力大约 $0.03$ 的差距，一旦它有了同样的卷积就消失。在 1,024 字节的窗口上，模型在第 128 个字节之后分开：注意力在大多数运行里从远处的上下文收获最多，混合次之，纯 `Gated DeltaNet` 收获最少。生成期间，混合模型只有注意力层需要不断增长的键值缓存，推理缓存的内存按注意力层所占的比例削减。

## 练习

1. **计数界。** 一个模型读入来自词表 $V$ 的、长度为 $k$ 的一串词元，然后必须把它复现出来。
    1. 对这样一个模型证明 :eqref:`eq_hy-counting`：它在读和写之间的状态有 $M$ 个 $b$ 比特的数，而它的输出是该状态的一个确定性函数。
    1. 改为假设：当这串词元均匀抽取时，模型输出错误串的概率至多是 $\epsilon$。证明 $Mb \ge k \log_2 V + \log_2(1 - \epsilon)$。（提示：数一数每个状态能够正确解码的串。）
    1. 一个有 48 层 Mamba-2 状态、每层在 16 位数下占 2 MB 的模型，对一个 50,000 大小的词表，至多能复制多少个词元？为什么这个大小的模型在实践中没有一个接近这个数目？

1. **许多用户的内存。** 一块 80 GB 的 GPU 在服务一个 32 层的模型，缓存大小如 :numref:`fig_hy-cache`，其中 16 GB 已被权重（weight）占用。
    1. 用 Transformer、有 4 层注意力的混合，以及循环模型，这块 GPU 一次能同时服务多少条 128K 词元的序列？
    1. 键值头更少的分组查询注意力，以及缓存用 8 位数，各自把缓存减半。把两者都用到 Transformer 和混合上，并重新计数。这两种改动里，哪一种也能缩小混合的循环状态，而在两种改动之后，这些状态占混合内存的多大一份？

1. **重叠与训练。**
    1. 训练能把一个头的键做得比随机键好多少？用随机单位键的平均平方重叠 $1/d_k$ 去除界 :eqref:`eq_hy-welch`，并对维度 4、8、16 和 32 里的 64 个键计算这个比。在这些头里，哪些上头上训练出来的键可以明显好于随机的键？
    1. [code] 用 4,000 次和 8,000 次更新（`d2l.train_recall` 的 `num_updates`）训练参数扫描里那个小的 Gated DeltaNet 模型。它对 32 对和 64 对的回忆接近混合了吗？这个答案说明，小模型缺的是训练还是容量？
    1. [code] 从 64 个和从 512 个可能的键里抽取键（`num_keys`，并把 `recall_model` 的词表改成与之匹配）。一条序列仍然至多存储 64 对。为什么可能的键的个数竟然能改变回忆？

1. [code] **注意力放在哪里、放多少？**
    1. 训练混合 `AG`，注意力在第一个块，并把它的回忆与 `GA` 比较。注意力层的位置要紧吗？考虑哪一层能够把每个键和跟在它后面的值带到一起。
    1. 训练同样宽度的四块模型 `GGGG`、`GGGA` 和 `GAGA`。再加两层循环，把回忆曲线移动的距离，是否像每层状态变成四倍那样远？四层里的一层注意力是否仍然回忆起每一对？

1. [code] **文本里的回忆。** 在字节级 WikiText-103 的验证窗口里，标出这样的位置：该字节补全了一串至少八个字节、而这串字节在同一个窗口里更早已经出现过。
   :exlabel:`ex_hybrids-recall-in-text`
    1. 比较训练好的 Gated DeltaNet、混合和注意力模型（`trained`）在被标出的位置上和在所有其他位置上的损失。注意力在回忆上的优势，是否出现在文本重复自己的地方？
    1. 用 512 字节的窗口再做一次（`num_steps=512`，每步的窗口更少）。被标出的位置所占的份额怎样变化，模型之间的差别又随之怎样变化？

1. [code] **看着复制回路形成。** 构造 1,024 字节的验证窗口，其第二半重复第一半。在普通的 1,024 字节窗口上训练带卷积的注意力（`'CCCC'`），并且每 250 步记录训练损失，以及重复窗口的第二半上的损失与第一半上的损失之比。
    1. 这个比在哪一步降到 1 以下，训练损失是否在同一步下跌？
    1. 用几个随机种子再做一次。下跌的那一步变化有多大，而在 8,000 步之内没有下跌的一次运行看起来是什么样？

[讨论](https://d2l.discourse.group/t/36785)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §12.8]{.kicker}

混合架构：把循环与全局注意力结合起来<br>**信息与 Welch 容量界 · 门控 DeltaNet 与注意力的混合 · 局部卷积绑定 · 键值缓存的缩放**
:::
:::

::: {.slide title="为什么每一个固定大小的状态都会撞上上下文内的天花板（Why Every Fixed-Size State Hits an In-Context Ceiling）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **查询之前的压缩极限：** 固定的循环状态 $\mathbf{S}_t$ 必须在*知道*哪 $20$ 个键会被查询之前，把全部 $64$ 对提示压缩进去。
- **查询之后的注意力查找：** 完整注意力保留原始的键值表，以 $O(T)$ 的内存代价做精确的随机访问。
- **混合原则：** 每 3–7 层循环交错进 1 层稀疏（sparse）注意力。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-table-lookup-ceiling
:::
:::
:::

::: {.slide title="界限 1：信息论的比特计数界（Limit 1: The Information-Theoretic Bit-Counting Bound）"}
[鸽巢容量极限]{.kicker}

::: {.cols .vc}
::: {.col}
$$M b \ge k \log_2 V \implies k_{\max} \le \frac{M b}{\log_2 V}$$

- **原始比特很充裕：** 我们的 2 层 `GG` 模型（$8$ 个 $4 \times 4$ 的头）持有 **$8{,}192$ 个 `float32` 比特**，而 $64$ 个四值答案只携带 **$128$ 比特**（小 $30$ 倍以上）。
- **线性代数的瓶颈（bottleneck）：** 矩阵记忆在耗尽原始浮点比特之前很久，就在秩 $d_k$ 处饱和。
:::

::: {.col .fig}
@fig:ch12-mrnn-pigeonhole-vs-algebra
:::
:::
:::

::: {.slide title="界限 2：线性无关与 Welch 的重叠界（Limit 2: Linear Independence and Welch's Overlap Bound）"}
[几何容量极限]{.kicker}

::: {.cols .vc}
::: {.col}
$$\operatorname{mean}_{i \neq j}\,(\mathbf{k}_i^\top \mathbf{k}_j)^2 \ge \frac{m - d_k}{d_k\,(m - 1)} \quad (m > d_k)$$

- **秩 $d_k$ 的 Gram 亏缺：** $\mathbf{G} = \sum_{i=1}^m \mathbf{k}_i \mathbf{k}_i^\top \in \mathbb{R}^{d_k \times d_k}$ 的迹是 $m$、秩 $\le d_k$，因此 Cauchy–Schwarz 迫使 $\|\mathbf{G}\|_F^2 \ge m^2 / d_k$。
- **普遍的线性地板：** 适用于*每一种*线性矩阵读出 $\mathbf{y} = \mathbf{S}\mathbf{q}$（`GLA`、`DeltaNet`、`Longhorn`）。
:::

::: {.col .fig}
@fig:ch12-mrnn-welch-bound-geometry
:::
:::
:::

::: {.slide title="Welch 界对训练出来的键嵌入预言了什么（What Welch's Bound Predicts for Trained Key Embeddings）"}
[从理论到实验]{.kicker}

::: {.cols .vc}
::: {.col}
- **在 $d_k = 4$、$m = 64$：** Welch 下界（$0.2381$）是随机重叠（$1/4 = 0.2500$）的 **$95.2\%$**，留给梯度下降去减小串扰的余地几乎为零。
- **在 $d_k = 16$、$m = 64$：** Welch 界下降 $5$ 倍，到 **$0.0476$**，预言在模型宽度固定为 $d = 32$ 时，头的宽度变成四倍会带来 $4\times$ 的容量跃升。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-welch-dk4-vs-dk16
:::
:::
:::

::: {.slide title="联想回忆上的四种 2 块架构（Four 2-Block Architectures on Associative Recall）"}
[受控的实验设计]{.kicker}

::: {.cols .vc}
::: {.col}
- **四种对齐的 2 块栈（$d = 32$）：**
  1. `GG`（$8$ 个 $4 \times 4$ 的头，每层 $128$ 个浮点数）。
  2. `GG, 4x state`（$2$ 个 $16 \times 16$ 的头，每层 $512$ 个浮点数，参数相同）。
  3. `AA`（$2$ 层完整的因果注意力）。
  4. `GA` 混合（`GatedDeltaNet` $\to$ `Attention`，键值缓存为 $50\%$）。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-four-recall-layouts
:::
:::
:::

::: {.slide title="多查询联想回忆：4 到 64 个键值对（Multi-Query Associative Recall: 4 to 64 Key–Value Pairs）"}
[回忆参数扫描的结果]{.kicker}

两次训练运行上的平均回忆（$2{,}000$ 次 AdamW 更新，在对数负载 $n \in \{4, 8, 16, 32, 64\}$ 上循环；随机水平 $= 0.25$）：

@!hybrids-the-recall-sweep-3
:::

::: {.slide title="1 层注意力抬高天花板；4 倍状态把它平移（1 Attention Layer Lifts the Ceiling; 4x State Shifts It）"}
[解读回忆的参数扫描]{.kicker}

::: {.cols .vc}
::: {.col}
- **$4\times$ 的状态缩放（`GG` 对 `GG, 4x state`）：** 把头的条目从每层 $128$ 个浮点数翻成 $512$ 个，在参数个数相同的情况下，把 64 对的回忆从 **大约 $0.5$ 抬到 $0.8$ 与 $1.0$ 之间**。
- **为什么短卷积要紧：** 相邻词元 $(k_i, v_i)$ 需要宽度为 4 的因果卷积，这样第 $t$ 步的外积 $\mathbf{v}_t \mathbf{k}_t^\top$ 才能把两个词元绑在一起。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-conv4-key-value-binding
:::
:::
:::

::: {.slide title="为什么宽度为 4 的因果卷积是必需的（Why the Width-4 Causal Convolution Is Essential）"}
[局部词元绑定的消融]{.kicker}

若把 `GatedDeltaNet` 前面宽度为 $4$ 的逐通道因果卷积去掉、令 `conv_width=1`，会发生什么？

@!hybrids-the-recall-sweep-4

- **为什么 `conv_width=1` 即便在 $4$ 对时也失败：** 在我们的序列格式里，键词元 $k_i$ 在第 $t - 1$ 步到达，它的值词元 $v_i$ 在第 $t$ 步到达。没有局部感受野（receptive field）的混合（`conv_width=1`），第 $t$ 步的线性投影 $(\mathbf{k}_t, \mathbf{v}_t)$ 只看得到值词元 $v_i$，无法在单独一层之内把它绑定到前面的键词元 $k_i$。
- **宽度为 4 的因果卷积桥接相邻词元：** 把连续 $4$ 步混进 $(\mathbf{Q}, \mathbf{K}, \mathbf{V})$，让第 $t$ 步从位置 $t-1$ 抽出 $\mathbf{k}_t$、从位置 $t$ 抽出 $\mathbf{v}_t$，一次外积写入就完成绑定。
:::

::: {.slide title="WikiText-103 的字节：GGGG、GGGA 混合与注意力（WikiText-103 Bytes: GGGG, GGGA Hybrid, and Attention）"}
[语言建模基准]{.kicker}

比较 4 块、宽度 256 的 `Gated DeltaNet`（`GGGG`）、3 比 1 的 `hybrid`（`GGGA`，注意力在第 4 块）、纯因果的 `attention`（`AAAA`），以及前面加了同样的宽度为 4 的因果卷积的注意力（`CCCC`），对象是 128 字节的 WikiText-103 窗口，训练 $8{,}000$ 步：

@!hybrids-language-modeling-5
:::

::: {.slide title="1,024 字节窗口上按位置的损失（Loss by Position on 1,024-Byte Windows）"}
[更长的上下文把这些记忆分开]{.kicker}

::: {.cols .vc}
::: {.col}
- **设置：** 批量 $8 \times 1{,}024$ 字节的窗口，$8{,}000$ 步（每步字节数相同），按位置区间 $[a, 2a)$ 对两次运行取平均。
- **固定状态变平：** `GRU` 一直领先到第 $127$ 个字节，而 `GRU` 和 `GGGG` 在第 $128$ 个字节之后都只再收获约 $0.03$。
- **混合继续下降：** 开头与 `GGGG` 相当，然后在字节 $512$–$1{,}023$ 领先它约 $0.05$、领先 `GRU` 约 $0.02$。
- **注意力：** 一旦归纳头形成，在最后一个区间达到 $1.03$–$1.04$（大约 5 次里有 1 次停在 $1.10$ 附近，把均值抬高）。
:::

::: {.col .fig .big}
@!hybrids-language-modeling-at-equal-size-2[out=2]
:::
:::
:::

::: {.slide title="陷阱：短窗口的损失掩盖检索上的欠缺（Pitfall: Short-Window Loss Masks Retrieval Deficits）"}
[做基准时的洞见]{.kicker}

::: {.cols .vc}
::: {.col}
- **短窗口损失（`T = 128`，$8{,}000$ 步）：** `GGGG`（约 $1.16$ 每字节奈特）、`GGGA` 和带卷积的注意力（二者约 $1.15$）收在一起；普通的 `AAAA` 落在 $1.18$，只是因为缺少局部混合。损失在第 16 个字节之后几乎不变，关于回忆什么也没说。
- **长程回忆（$m = 64$ 对，2 个块）：** `GG`（$d_k = 4$）饱和在约 $50\%$，而混合 `GA` 达到 **$100\%$ 的回忆**。在 $1{,}024$ 字节的窗口上，3:1 的 `GGGA`（**每字节 $1.07$–$1.08$ 奈特**）领先 `GGGG`（$1.11$–$1.12$），键值缓存只有 $25\%$。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-perplexity-vs-retrieval
:::
:::
:::

::: {.slide title="推理内存的缩放：分组查询的缓存对固定状态（Inference Memory Scaling: GQA Cache vs. Fixed State）"}
[服务与生成的占用]{.kicker}

在规模上做自回归解码时（$16$ 位的 `float16` / `bfloat16`），每条序列的内存决定最大批量，以及受内存带宽限制的延迟（latency）：

| 层的类型（宽度 $d = 4{,}096$，$16$ 位浮点数） | 每层内存的公式 | 在 $T = 512$ | 在 $T = 128\text{K}$ | 在 $T = 256\text{K}$ |
| :--- | :--- | :---: | :---: | :---: |
| **分组查询注意力（$8$ 个键值头 $\times 128$）** | $2 \times 8 \times 128 \times 2\text{ B} \times T = 4\text{ KB} \times T$ | $2\text{ MB}$ | **$512\text{ MB}$** | **$1{,}024\text{ MB}$** |
| **Mamba-2 / Gated DeltaNet（$8{,}192 \times 128$ 的状态）** | $8{,}192 \times 128 \times 2\text{ B} = \mathbf{2\text{ MB}}$ | $2\text{ MB}$ | **$2\text{ MB}$** | **$2\text{ MB}$** |

- **在 512 个词元处交叉：** 到 $T = 128\text{K}$ 个词元时，单独一层分组查询注意力的键值缓存比一份循环矩阵状态**大 $256$ 倍**（$512\text{ MB}$ 对 $2\text{ MB}$）。
:::

::: {.slide title="前沿混合架构里的键值缓存节省（KV Cache Savings in Frontier Hybrid Architectures）"}
[32 层的内存缩放]{.kicker}

::: {.cols .vc}
::: {.col}
- **$256\text{K}$ 词元上的 32 层 Transformer：** 每条序列 $32 \times 1\text{ GB} = \mathbf{32\text{ GB}}$ 的键值缓存。
- **8 层里 1 层的混合（Jamba，$4$ 层注意力 $+$ $28$ 层 Mamba）：** $4 \times 1\text{ GB} + 28 \times 2\text{ MB} \approx \mathbf{4.06\text{ GB}}$（**减小到 $1/8$**）。
- **4 层里 1 层的混合（Qwen3-Next 与 Kimi Linear，3:1 的 Gated DeltaNet $+$ 注意力）：** 把键值缓存**减小到 $1/4$**，同时保留完整的上下文内检索。
:::

::: {.col .fig .big}
![](../img/mdl-modernrnn-hybrid-cache.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="第 §{num:chap_modern_rnn} 章序列混合器的总比较（1/2）（Master Comparison of Chapter §{num:chap_modern_rnn} Sequence Mixers (1/2)）"}
[架构上的综合]{.kicker}

| 序列混合器 | 生成时的状态 / 层 | 并行训练方法 | 关键的合成基准结果 | WikiText-103（$d=256$） |
| :--- | :---: | :--- | :--- | :---: |
| **LSTM / GRU（§{sec_lstm}）** | $2d$ / $d$ | 顺序的（$T$ 步） | 保持门偏置为 $+5$ 时，在 $T=200$ 的回忆上为 $1.00$ | **$1.29$–$1.30$**（$4.3\text{M}$ / $3.8\text{M}$） |
| **minGRU（§{sec_linear-recurrence}）** | $d$ | 结合扫描（associative scan） | 用上 S4D 的时间尺度，在 $T=1000$ 的回忆上为 $1.00$ | $1.34$–$1.35$（$2.8\text{M}$） |
| **S4D（§{sec_ssm}）** | $dN$ | FFT 卷积或扫描 | 固定延迟上 $T=1000$ 时为 $1.00$；选择性复制 $\le 0.20$ | — |
| **Mamba（§{sec_mamba}）** | $HN$（$H=2d$） | 扫描 + 伴随扫描 | 在 $1{,}024$ 步的选择性复制上 **$0.98+$** | **$1.30$**（$4.0\text{M}$） |
:::

::: {.slide title="第 §{num:chap_modern_rnn} 章序列混合器的总比较（2/2）（Master Comparison of Chapter §{num:chap_modern_rnn} Sequence Mixers (2/2)）"}
[架构上的综合]{.kicker}

| 序列混合器 | 生成时的状态 / 层 | 并行训练方法 | 关键的合成基准结果 | WikiText-103（$d=256$） |
| :--- | :---: | :--- | :--- | :---: |
| **门控线性注意力（§{sec_matrix-state}）** | $d^2 / h$ | 分块的通用矩阵乘 + 扫描 | 回忆按 $d^2/h$ 缩放；把重新绑定的键叠加起来 | — |
| **Gated DeltaNet（§{sec_deltanet}）** | $d^2 / h$ | 分块求解 + 扫描 | 短间隔的重新绑定键上 **$0.96+$**；在 $n \gg d_k$ 时饱和 | $8{,}000$ 步时 $1.16$（$3.6\text{M}$） |
| **因果注意力** | $2dT$ | Flash / 融合的通用矩阵乘 | 在所有对数负载上 **$1.00$**；运算 $O(T^2)$、缓存 $O(T)$ | $1.38$–$1.39$；$8{,}000$ 步时 $1.18$，带卷积时 $1.15$（$3.3\text{M}$） |
| **混合（`GA` / `GGGA`，§{sec_hybrids}）** | 固定状态 + 稀疏的 $2dT$ | 分块 + 注意力 | 在所有对数负载上 **$1.00$**，缓存小 $4\times$–$8\times$ | $8{,}000$ 步时 $1.15$（$3.5\text{M}$） |
:::

::: {.slide title="何时选择哪一种序列架构（When to Choose Which Sequence Architecture）"}
[设计准则]{.kicker}

::: {.cols .vc}
::: {.col}
- **无界的流式处理与边缘（`Mamba` / `S4D` / `GRU`）：** 最适合音频、机器人和传感器流，它们要求每一步的内存和延迟严格为常数 $O(1)$。
- **长上下文的基础模型（3:1 或 7:1 的混合）：** 把分块的 `GatedDeltaNet` / `Mamba-2` 与稀疏的分组查询注意力层交错，带来很快的预填充（prefill）、小 $4\times$–$8\times$ 的键值缓存，以及 $100\%$ 的精确检索。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-architecture-decision-tree
:::
:::
:::

::: {.slide title="概念检查：Welch 界与混合的内存（Concept Check: Welch's Bound and Hybrid Memory）"}
[检查你的理解]{.kicker}

把下面三道收尾的计算做出来：

1. 按照 Welch 界，$m = 33$ 个单位键在维度 $d_k = 8$ 的头里，最小可能的平均平方内积是多少，对照随机单位键又是多少？
2. 一块 $80\text{ GB}$ 的 GPU 装着 $16\text{ GB}$ 的模型权重，剩下 $64\text{ GB}$ 给推理缓存。在 $T = 128\text{K}$ 个词元时（每一层分组查询注意力 $512\text{ MB}$，每一层循环 $2\text{ MB}$），一个 32 层的 Transformer 能同时服务多少条 $128\text{K}$ 词元的序列，对照一个有 $4$ 层注意力的 32 层混合？
3. 为什么 `conv_width=1` 的 1 层矩阵记忆，在键和值于相邻词元 $(t-1, t)$ 上到达时会失败？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. Welch 地板：$\frac{33 - 8}{8 \times (33 - 1)} = \frac{25}{256} \approx \mathbf{0.0977}$（对照随机单位键的 $1/8 = \mathbf{0.1250}$）。
2. **32 层 Transformer：** $32 \times 0.5\text{ GB} = 16\text{ GB/条} \implies 64 / 16 = \mathbf{4\text{ 条序列}}$。**32 层混合（$4$ 层注意力 $+$ $28$ 层循环）：** $4 \times 512\text{ MB} + 28 \times 2\text{ MB} \approx 2.10\text{ GB/条} \implies \lfloor 64 / 2.10 \rfloor = \mathbf{30\text{ 条序列}}$（服务并发高 $7.5$ 倍）。
3. 当 `conv_width=1` 时，第 $t$ 步的 $\mathbf{k}_t$ 与 $\mathbf{v}_t$ 只是 $x_t$（值词元）的函数，因此 $\mathbf{v}_t \mathbf{k}_t^\top$ 永远看不到键词元 $x_{t-1}$；宽度为 4 的因果卷积把 $(x_{t-1}, x_t)$ 混进同一步。
:::
:::

::: {.slide title="小结：混合架构与固定状态的界限（Summary: Hybrid Architectures and Fixed-State Limits）"}
[要点]{.kicker}

| 原则 / 组件 | 数学或架构上的结果 | 实践含义 |
| :--- | :--- | :--- |
| **比特计数界** | $M b \ge k \log_2 V \implies k_{\max} = O(M)$ | 固定状态的回忆容量与上下文长度 $T$ 无关 |
| **Welch 重叠界** | 当 $m > d_k$ 时，$\operatorname{mean}_{i \neq j}(\mathbf{k}_i^\top \mathbf{k}_j)^2 \ge \frac{m - d_k}{d_k(m - 1)}$ | 一旦所存的键多过头的宽度 $d_k$，线性矩阵读出就变差 |
| **状态宽度的缩放** | $h$ 个 $d_h \times d_h$ 的头持有 $d \cdot d_h$ 个条目 | 在固定宽度 $d$ 下把头的维度 $d_h$ 变成四倍，键值对的回忆容量也变成四倍 |
| **短的因果卷积** | 在 QKV 之前的宽度为 4 的逐通道因果 `Conv1d` | 对把相邻的键词元和值词元绑进一次矩阵写入是必需的 |
| **循环–注意力混合** | 3:1 或 7:1 的 `GatedDeltaNet` / `Mamba-2` $+$ 分组查询注意力 | 恢复 $100\%$ 的联想回忆，同时把 $128\text{K}$–$256\text{K}$ 的键值缓存削减到 $1/4$–$1/8$ |
:::
