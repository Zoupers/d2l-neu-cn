# 预训练数据路径（The Pretraining Data Path）
:label:`sec_lm_data_path`

:numref:`sec_gpt` 的 GPT 从一份文件取数据。我们把文件读进一个长数组，抽取随机偏移，并在每一处切出一个 128 字节的窗口。没有人记录这次运行见过哪些窗口，也没有人需要记录：运行在一块 GPU 上不到一分钟就结束了，若它死掉，我们只会重新启动它。

一次预训练（pretraining）运行不能这样随便。它的语料（corpus）是一批文档（document），即便在本章的小语料里也有大约十万篇，长度从一段话到一本短书。运行持续数小时或数天，因此迟早会被打断，并且必须从停下的地方继续。而且若干块 GPU 共享每一个批量（batch）。从磁盘上的词元（token）到一个训练（training）步所看到的批量之间，可能出什么错？

结果是相当多，而且几乎没有一件会抛出错误。若文档首尾相接铺开，就像我们铺那一份文件的文本那样，一篇文档会读到它前面那些陌生人的文本。一次重启的运行会重复它的一部分数据，并且永远到不了它本该见到的一些窗口。这些运行照样训练，并且各自报告一个损失（loss）。

补救是一条要求，本节把它变成代码和测试：*第 $t$ 步的批量是文件、随机种子（seed）和 $t$ 的函数，此外什么都不依赖。* 它不得依赖于运行被重启了多少次，也不得依赖于有多少块 GPU 分担工作。这条要求还有后一半，关乎从批量算出什么：模型对一篇文档的输出，以及这一步的损失，都不得依赖于批量是怎样打包（pack）或划分的。具备这两条性质的运行可以重复、可以恢复，两次运行可以在同一批批量上比较，而一个造成损害的批量可以用它的步号点名并去掉。

我们从两种失败开始，用小到可以打印出来的情形。然后我们分四部分搭起这条路径：从 :numref:`chap_lm_data` 的词元文件切出的窗口、窗口内的注意力（attention）、损失，以及递送窗口、并可在任何一步停下的流（stream）。这一切的代价测量放在最后。

```{.python .input #data-path-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #data-path-the-pretraining-data-path-1}
%%tab pytorch
import collections
```

## 两种无声的失败（Two Silent Failures）

长度不等的文档可以用两种方式放进等长的行。*填充*（padding）给每篇文档单独一行，并用填充词元填满该行的其余部分。*打包*（packing）把文档一篇接一篇写下，每篇以一个文本结束符（end-of-text token, EOS）收尾，再把得到的流切成长度为 $T$ 个词元的窗口。打包不浪费任何位置，预训练流水线通常打包。它也把互不相关的文档放进同一个窗口，而因果注意力（causal attention）让每个词元读到它左边的一切。一篇讲养蜂的页面，得以查阅一篇讲税法的页面的结尾。

推理（inference）时一篇文档独自站着，因此打包使训练与使用不同。我们从 :numref:`subsec_composing-masks` 知道补救：一个*文档掩码*（document mask），它让一个查询（query）看见一个键（key），仅当该键不晚于该查询（因果规则）并且属于同一篇文档。下一个单元格把长度为 5、4 和 3 个词元的三篇文档打包进一个长度为 12 的窗口。它打印掩码，查询为行、键为列，每一个允许的对标一个 `1`。然后它把窗口交给一个小的、未经训练的模型，即我们在下面构建的 `PackedGPT`，它连同词元一起接受每个词元的文档下标和位置。单元格把窗口里第二篇文档的 logit 与它作为模型唯一输入时的 logit 相比较。若掩码起作用，二者在舍入误差之内一致。

```{.python .input #data-path-opening-leak}
%%tab pytorch
torch.manual_seed(0)
vocab, lengths = 128, torch.tensor([5, 4, 3])  # three documents, one window
T = int(lengths.sum())
model = d2l.PackedGPT(vocab, num_hiddens=64, num_heads=4, num_kv_heads=2,
                      num_blks=2, max_len=T, backend='sdpa').eval()
X = torch.randint(1, vocab, (1, T))
X[0, lengths.cumsum(0) - 1] = 0  # each document ends in EOS (id 0)
doc = torch.repeat_interleave(torch.arange(len(lengths)), lengths)
same = doc[:, None] == doc[None, :]  # query and key in the same document
causal = torch.ones(T, T, dtype=torch.bool).tril()
print('\n'.join(''.join('1' if m else '.' for m in row)
                for row in same & causal))
pos = torch.cat([torch.arange(n) for n in lengths.tolist()])
doc2 = slice(int(lengths[0]), int(lengths[:2].sum()))  # second document
with torch.no_grad():
    alone = model(X[:, doc2])
    masked = model(X, d2l.PackCtx(doc[None], pos[None]))[:, doc2]
    unmasked = model(X)[:, doc2]  # causal attention across the window
for name, logits in (('masked:  ', masked), ('unmasked:', unmasked)):
    print(f'max |logit change| of doc 2, {name} '
          f'{(logits - alone).abs().max():.1e}')
```

掩码由三个三角形组成，每篇文档一个。有了它，第二篇文档的 logit 与它独自时的 logit 一致到大约 $10^{-7}$，即 fp32 的舍入误差。没有它，它们移动大约 0.3，而这个模型还什么都没学会。这不是舍入的事：一个升高 0.3 的 logit 把它的词元的赔率乘以 $e^{0.3} \approx 1.35$。因此文档掩码是正确性的问题，我们将用检验正确性的方式来测试它，也就是用一个等式。

第二种失败不需要模型。一次运行用带种子的置换打乱它的窗口，并按批量消耗这个置换。在第 40 步进程死掉。重启脚本，像许多同类脚本一样，用一个新种子抽出一次新的打乱，并在*那个*置换的第 40 步继续。

单元格对 10,000 个窗口、每批 64 个把这件事演一遍，并查看崩溃之后的十步。这些批量里有多少是未中断运行本会使用的，它们的 640 个窗口里又有多少是运行已经见过的？第二个数我们可以预言。到第 40 步，运行已经消耗了 10,000 个窗口中的 2,560 个，因此一次新打乱抽出的每一个窗口，大约有四分之一的概率先前已经见过。我们预期 640 个里大约有 160 个重复。

```{.python .input #data-path-opening-restart}
%%tab pytorch
r = d2l.reseeded_restart_overlap(n_seq=10_000, batch=64, crash_step=40,
                                 steps=50)
print(f're-seeded restart: {r.naive_match} of {r.steps} later batches as '
      f'planned, {r.naive_seen} of {r.windows} windows repeated')
print(f'stateless cursor: {r.stateless_match} of {r.steps} later batches as '
      f'planned, {r.stateless_seen} repeated')
```

十个批量里没有一个是计划中的批量，640 个窗口里有 177 个是重复，接近预言的四分之一（练习 :exref:`ex_lm_data_path-restart-count` 问它有多接近）。输出的第二行属于补救，即一条从步号计算每个批量的流：十个批量全部如计划，并且没有任何重复。

我们现在可以说我们对一条数据路径要求什么。:numref:`tab_lm_pdp_exactness` 区分三个层次。

:一次训练运行的三个精确性层次。
:label:`tab_lm_pdp_exactness`

| 层次 | 保证 | 由谁提供 |
|---|---|---|
| 相同数据 | 磁盘上相同的词元、相同的顺序 | 每个文件带哈希的词元文件（:numref:`subsec_lm_tok_reference`） |
| 相同批量 | 第 $t$ 步的批量只依赖于文件、随机种子和 $t$，并且它的损失不依赖于批量如何打包或划分 | 本节 |
| 相同算术 | 每一步之后每个权重（weight）里相同的比特 | 确定性计算核（deterministic kernel）（:numref:`subsec_deterministic_arithmetic`），以速度为代价 |

第一层已在 :numref:`chap_lm_data` 达到，第二层是本节的工作。第三层超出一条数据路径所能给出的。随机种子固定一次运行抽出哪些数，并不固定一个 GPU 计算核把它们相加的顺序（:numref:`sec_repro`），因此两次在完全相同批量上的运行仍可能在最后几位上不同。一个可复现的数据集（dataset）并不使一次运行可复现。

## 用文档掩码打包（Packing with Document Masks）

打包要做三个决定：从磁盘读什么，一个词元如何得知它属于哪篇文档，以及如何告诉注意力。我们按这个顺序处理它们，然后数一数打包对文档做了什么。

### 作为分片的语料（The Corpus as Shards）

磁盘上没有新东西。数据路径读取 :numref:`subsec_lm_tok_reference` 写下的词元文件：每篇文档被分词一次，使用 32,768 个片段的参考分词器（tokenizer），并存储为它的词元编号加上一个 EOS，其编号为 0。一个*分片*（shard）是一份连续文档的文件，一个扁平的编号数组。旁边放着每篇文档从何处开始的索引，以及一份带有每个文件 SHA-256 哈希的清单（manifest）。编号存成 `uint16`，因为十六位对这个词表（vocabulary）已经够用。格式有一处细节值得记住：超过 65,536 个片段的词表会在 `uint16` 里毫无抱怨地绕回去，这就是格式在那里改用 `uint32` 的原因。

训练从不碰文本。抽取、过滤和分词（tokenization）已经做过一次，训练时剩下的是整数的复制。连读取也交给操作系统。文件以*内存映射*（memory map）打开：进程像索引一个数组那样索引一份文件，系统只取被碰到的那些页。这就是数据路径后来显得便宜的原因。生产流水线常常把这一部分交给库，例如流式模式的 Hugging Face `datasets` 或 `torchdata`。我们自己写它，因为它短，并且因为其中每一个决定在下面都要紧。

单元格加载训练分片和验证分片，并打印它们的大小。

```{.python .input #data-path-shards}
%%tab pytorch
train, val = d2l.reference_shards('100m'), d2l.reference_shards('val')
for name, shards in (('train', train), ('val', val)):
    print(f'{name}: {shards.n_tokens:,} tokens in {shards.n_docs:,} '
          f'documents ({shards.n_shards} shard, {shards.dtype.name})')
ell = np.diff(train.offsets(0))  # document lengths, EOS included
print(f'mean document length: {ell.mean():.0f} tokens '
      f'(median {np.median(ell):.0f})')
```

训练集（training set）是一个分片，一亿个词元、95,793 篇文档。验证集（validation set）持有 840 万个词元，来自训练中不出现的文档。平均文档有 1,044 个词元，中位数只有 628，因此少数长文档持有词元的一大部分。当我们数一个窗口切开的文档时，会再次遇到这条长尾。

### 文档编号与位置（Document Ids and Positions）

掩码必须知道，对窗口的每一个词元，该词元属于哪篇文档。位置编码（positional encoding）被告知该词元在其文档里走了多远；它是否需要被告知，是我们在下面解决的问题。这两个量都可以从 EOS 词元读出，一旦 :numref:`tab_lm_pdp_conventions` 的约定定下来。它们看起来吹毛求疵。其中每一条约定都防止一个永远不会自己宣告的错误。

:打包窗口的约定。
:label:`tab_lm_pdp_conventions`

| 问题 | 约定 | 理由 |
|---|---|---|
| 一个 EOS 属于哪篇文档？ | 它所结束的那篇文档 | 模型必须学会文档在何处结束，因此 EOS 像任何其他词元一样是一个目标 |
| 从 EOS 预测什么？ | 什么都不预测：该位置的目标被忽略 | 下一个词元开始一篇不相关的文档，视野里没有任何东西能预测它 |
| 位置从何处开始？ | 在每篇文档的开头以及每个窗口的开头从 0 开始 | 于是一篇文档在窗口里与独自时有相同的位置，这是学到的位置表所需要、而 RoPE 不需要的（下面展示）；被窗口边界切开的文档作为一段碎片继续，并有它自己的位置 |
| 若一页把 EOS 词元的名字当作文本包含进去怎么办？ | 它被编码为普通文本（:numref:`subsec_lm_tok_reference`） | 编号 0 只出现在文档结束的地方 |

`doc_ids_from_eos` 用几行向量化代码算出这两个量。一个词元的文档下标，是严格位于它之前的 EOS 词元个数：对 EOS 指示量做累积和，再减去该词元自己的指示量。一篇文档从该下标与左边词元不同的地方开始。一个词元的位置，是它在窗口里的下标减去其文档开始处的下标，而对开始下标的一次运行最大值，把最近的开始带到每一个词元。

```{.python .input #data-path-doc-ids}
%%tab pytorch
#@save
def doc_ids_from_eos(tokens, eos_id=0):
    """Document index and position within the document of every token of a
    packed window (last axis); an EOS belongs to the document it ends."""
    is_eos = (tokens == eos_id).int()
    doc_ids = torch.cumsum(is_eos, -1) - is_eos   # EOS strictly before t
    t = torch.arange(tokens.shape[-1], device=tokens.device).expand_as(tokens)
    starts = torch.where(doc_ids != F.pad(doc_ids, (1, 0))[..., :-1], t, 0)
    first = torch.cummax(starts, -1).values       # where t's document starts
    return doc_ids.to(tokens.dtype), (t - first).to(tokens.dtype)
```

一个七个词元的测试窗口覆盖会出错的情形。

```{.python .input #data-path-doc-ids-fixture}
%%tab pytorch
doc_ids, pos_ids = doc_ids_from_eos(torch.tensor([5, 6, 0, 7, 0, 0, 8]))
print('doc_ids:', doc_ids.tolist())
print('pos_ids:', pos_ids.tolist())
```

窗口持有四篇文档：`5 6 EOS`，然后 `7 EOS`，然后一篇只由其 EOS 构成的文档，然后第四篇的开头。两个相邻的 EOS 词元，是差一错误会弄错的情形。这里空文档得到它自己的下标和位置 0，正如它应当的那样。

### 打包注意力（Packed Attention）

有了 `doc_ids`，掩码就是一行：查询 $i$ 可以看见键 $j$，若二者带有相同的文档下标并且 $j \leq i$。:numref:`subsec_composing-masks` 为六个词元构建了这个掩码。新的是，我们需要它对一次持续数小时的运行的每一个窗口都成立，因此掩码到达注意力计算核（attention kernel）的形式要紧。`PackedAttention` 提供三种形式，并把它们称作后端（backend）。

- `'sdpa'` 完整构建布尔掩码，每个窗口 $T \times T$ 个条目，并把它交给缩放点积注意力（scaled dot-product attention）。它在任何设备（device）上都能跑，下面在 CPU 上的检查使用它。
- `'flex'` 把规则本身，即函数 `doc_mask_mod`，交给 FlexAttention :cite:`Dong.Feng.Guessous.ea.2025`。如 :numref:`sec_windowed-linear-attention` 所示，FlexAttention 把这样一条规则求值成一个*块掩码*（block mask），它记录得分（score）矩阵的哪些 $128 \times 128$ 瓦片含有一个允许的对，并且它的计算核跳过其他瓦片。
- `'math'` 显式计算得分。它为后面一个在 softmax 之前改得分的实验而存在，在那之前可以忘掉它。

三者之中，`'flex'` 是 GPU 上的训练运行所用的那一个。`'sdpa'` 在那里，是因为完整写出的掩码容易检查，而一条关于正确性的规则应当有一种任何人都能检视的形式。

该类从 :numref:`sec_lm_d2l_checkpoint` 的 `Qwen3Attention` 继承其余一切，包括它的旋转位置编码（rotary position embedding, RoPE）。它唯一的新参数是 `ctx`，即 `doc_ids` 与 `pos_ids` 这一对，若不给，该类的行为就像它的父类。FlexAttention 针对给它的形状编译。一条预训练流在每一步递送相同的形状，因此这只发生一次。

```{.python .input #data-path-packed-attention}
%%tab pytorch
#@save
PackCtx = collections.namedtuple('PackCtx', ['doc_ids', 'pos_ids'])

#@save
def doc_mask_mod(doc_ids):
    """FlexAttention's mask predicate for packed windows."""
    return lambda b, h, q, k: (doc_ids[b, q] == doc_ids[b, k]) & (k <= q)

#@save
class PackedAttention(d2l.Qwen3Attention):
    """Qwen3Attention for packed windows: given ctx (a PackCtx), a query sees
    the earlier keys of its own document only. Backends: 'sdpa' (boolean
    mask), 'flex' (FlexAttention block mask, CUDA), 'math' (explicit scores,
    needed for an attention-logit softcap); 'auto' picks flex on CUDA."""
    def __init__(self, num_hiddens, num_heads, num_kv_heads, *,
                 backend='auto', softcap=None, **kwargs):
        super().__init__(num_hiddens, num_heads, num_kv_heads, **kwargs)
        self.backend, self.softcap = backend, softcap

    def forward(self, X, keys=None, values=None, mask=None, tables=None,
                ctx=None):
        backend = d2l._attn_backend(self, X, ctx)
        if backend == 'causal':  # one document per row: Qwen3Attention
            return super().forward(X, keys, values, mask, tables)
        if mask is None:  # PackedGPT builds the mask once for all blocks
            mask = d2l._doc_mask(ctx, backend, X.shape[1], X.device)
        q, k, v = self.qkv(X, tables=tables)
        gqa = self.num_kv_heads < self.num_heads
        if backend == 'flex':
            Y = d2l._flex_attention()(q, k, v, block_mask=mask,
                                      enable_gqa=gqa)
        elif backend == 'sdpa':
            Y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask,
                                               enable_gqa=gqa)
        else:
            Y = d2l._math_attention(q, k, v, mask, self.softcap)
        return self.W_o(Y.transpose(1, 2).flatten(2))
```

模型是 `Qwen3GPT` 加上两处。进入 RoPE 的位置是按文档的位置 `pos_ids`，掩码在每次前向传播（forward pass）构建一次，并由所有块共享。为了下面的一项检查，模型可以用一张学到的绝对位置表替换 RoPE，由 `pos_ids` 索引。

```{.python .input #data-path-packed-gpt}
%%tab pytorch
#@save
class PackedGPT(d2l.Qwen3GPT):
    """Qwen3GPT for pretraining on packed windows: forward(X, ctx) with
    per-document positions and the document mask, and the final hidden
    states for a chunked loss (return_hidden=True)."""
    def __init__(self, vocab_size, num_hiddens, num_heads, num_kv_heads,
                 num_blks, *, pos='rope', backend='auto', softcap=None,
                 qk_norm=False, rope_theta=1e4, max_len=4096, **kwargs):
        self.packed_options = dict(rope=pos == 'rope', backend=backend,
                                   softcap=softcap)
        super().__init__(vocab_size, num_hiddens, num_heads, num_kv_heads,
                         num_blks, qk_norm=qk_norm, rope_theta=rope_theta,
                         max_len=max_len, **kwargs)
        self.pos = pos
        if pos == 'learned':  # an absolute table, indexed by pos_ids
            self.pos_emb = nn.Embedding(max_len, num_hiddens)
            nn.init.normal_(self.pos_emb.weight, std=0.02)

    def CausalAttention(self, d, H, *, bias, rope, num_kv_heads):
        return PackedAttention(d, H, num_kv_heads, bias=bias,
                               **self.attn_options, **self.packed_options)

    def forward(self, X, ctx=None, return_hidden=False, logits_to_keep=None):
        pos = (ctx.pos_ids if ctx is not None
               else torch.arange(X.shape[1], device=X.device))
        H, tables = self.token_emb(X), None
        if self.pos == 'learned':
            H = H + self.pos_emb(pos.long())
        else:  # RoPE angles of each token's position within its document
            tables = d2l._packed_rope_tables(self, pos)
        mask = d2l._packed_mask(self, ctx, X)  # once for every block
        for blk in self.blks:
            H = blk(H, mask, tables=tables, ctx=ctx)
        if logits_to_keep is not None:
            H = H[:, -logits_to_keep:]
        H = self.norm(H)
        W = self.lm_head.weight if hasattr(self, 'lm_head') else \
            self.token_emb.weight
        return (H, W) if return_hidden else F.linear(H, W)
```

现在我们可以正经测试第一个单元格的主张。长度为 5 和 9 个词元的两篇文档共享一个窗口，我们在五种设定下，把每篇文档在窗口里的 logit 与它独自时的 logit 相比较：RoPE 或学到的表，位置在每篇文档处重启或贯穿窗口，掩码开或关。有一个条目值得预言。有 RoPE 和掩码时，位置是否重启要紧吗？让我们在跑单元格之前把论证做完。

**命题。** *在带有旋转位置和文档掩码的模型里，打包窗口的每一个词元在每一层的状态，都与其文档作为模型唯一输入时相同，无论位置是否在每篇文档处重启。*

**证明。** 我们对层做归纳。在输入处主张成立，因为嵌入（embedding）只依赖于词元，而 RoPE 不往嵌入上加任何东西。

现在假定主张在某个块之下成立。该块的注意力给词元 $i$ 一个对掩码所允许的键的加权和。这些是它自己文档里更早的词元，与文档独自时相同的键。一对的得分依赖于 $i$ 和 $j$ 的状态——按假设它们一致——并且经由 RoPE 依赖于两个位置之差（:numref:`subsec_pos-rope`）。当两个位置被移动同样的量时，差不变，因此它不在乎计数从何处开始。归一化（normalization）和前馈层（feed-forward layer）各自作用在每个词元上。因此块之上的状态也一致。$\blacksquare$

证明也表明学到的表在何处不同。它把绝对位置的一个向量加到嵌入上，因此除非位置重启，基始情形就不成立。

```{.python .input #data-path-packed-equals-alone}
%%tab pytorch
vocab, lengths = 128, torch.tensor([5, 9])  # two documents, one window
T, n_1 = int(lengths.sum()), int(lengths[0])
torch.manual_seed(0)
X = torch.randint(1, vocab, (1, T))
X[0, lengths.cumsum(0) - 1] = 0  # EOS ends each document
doc_ids = torch.repeat_interleave(torch.arange(2), lengths)[None]
reset = torch.cat([torch.arange(n) for n in lengths.tolist()])[None]
no_reset = torch.arange(T)[None]
settings = {  # name: (position scheme, pos_ids, document mask)
    'RoPE, reset': ('rope', reset, True),
    'RoPE, no reset': ('rope', no_reset, True),
    'RoPE, unmasked': ('rope', no_reset, False),
    'learned, reset': ('learned', reset, True),
    'learned, no reset': ('learned', no_reset, True)}
delta = {}
for name, (pos, pos_ids, masked) in settings.items():
    torch.manual_seed(0)
    net = PackedGPT(vocab, num_hiddens=64, num_heads=4, num_kv_heads=2,
                    num_blks=2, max_len=T, pos=pos, backend='sdpa').eval()
    one_doc = torch.zeros_like(doc_ids)  # unmasked: one document
    ctx = PackCtx(doc_ids if masked else one_doc, pos_ids)
    with torch.no_grad():
        alone = torch.cat([net(X[:, :n_1]), net(X[:, n_1:])], 1)
        delta[name] = (net(X, ctx) - alone).abs().max().item()
print(f'{"setting":<18} max |Δ|')
for name, value in delta.items():
    print(f'{name:<18} {value:.1e}')
exact = ('RoPE, reset', 'RoPE, no reset', 'learned, reset')
assert max(delta[k] for k in exact) <= 1e-5
assert min(delta['RoPE, unmasked'], delta['learned, no reset']) >= 1e-3
```

输出逐行与论证一致。有 RoPE 和掩码时，logit 与独自时的 logit 一致到舍入，无论是否重启。没有掩码时它们移动大约 0.3。学到的表在重启时通过，没有重启时失败大约 0.5。流在每一种情形都递送按文档的位置：计算它们不花什么，并且它们使同一个批量对两类模型都正确。

### 被窗口边界切开的文档（Documents Cut by a Window Boundary）

打包有一项代价是掩码够不着的。窗口的网格对文档一无所知，因此一条窗口边界落进大多数文档的中间。边界之后的那部分文档作为一段碎片打开下一个窗口，它的前几个词元几乎没有上下文（context）可据以预测，尽管文档本来有很多可提供。有多少词元生活在被切开的文档里？

考虑一篇 $m$ 个词元的文档，EOS 算在内。若一条边界落进它连续词元之间的 $m - 1$ 个间隙之一，它就被切开，而边界相隔 $T$ 个词元。假定文档开始的地方相对于网格均匀分布。这看起来大胆，我们会测试它。于是一条边界以概率 $(m - 1)/T$ 落进间隙之一，或者一旦 $m - 1 \geq T$ 就以必然。按词元给每篇文档加权，被切开文档里的词元份额是

$$
f_{\textrm{cut}}(T) = \frac{\mathbb{E}\left[m \min\left(1, \frac{m - 1}{T}\right)\right]}{\mathbb{E}[m]},
$$
:eqlabel:`eq_lm_pdp_cut`

其中期望（expectation）跑过语料的文档。长文档进入两次，一次因为它们更可能被切开，一次因为它们持有更多词元。在长度为 1,024 的窗口里，一篇 513 个词元的文档有一半时间被切开，一篇 2,000 个词元的文档总是被切开。注意公式只需要长度的直方图（histogram），此外什么都不需要。单元格对六种窗口长度求值，在训练分片的实际网格上数被切开的文档，并在对数轴上画出直方图。

```{.python .input #data-path-window-cuts}
%%tab pytorch
offsets = train.offsets(0).astype(np.int64)  # the stream the run packs
ell, starts = np.diff(offsets), offsets[:-1]  # document lengths and starts
print(f'{"T":>5} {"predicted":>10} {"measured":>9}')
for T in (256, 512, 1024, 2048, 4096, 8192):
    predicted = (ell * np.minimum(1, (ell - 1) / T)).sum() / ell.sum()
    cut = starts // T != (starts + ell - 1) // T  # a window boundary inside
    print(f'{T:>5} {predicted:>10.3f} {ell[cut].sum() / ell.sum():>9.3f}')
edges = np.logspace(np.log10(ell.min()), np.log10(ell.max()), 40)
counts, _ = np.histogram(ell, edges)
d2l.plot(np.sqrt(edges[:-1] * edges[1:]), [counts],
         'document length (tokens)', 'documents', xscale='log')
```

预言与计数在每一种长度上都一致到 0.001 以内，因此均匀开始是一个安全的假定。在 1,024 个词元的窗口上，全部词元的 86% 属于某条边界切开的文档。在 4,096 上仍是一半，在 8,192 上是三分之一，这是直方图峰值（靠近 600 个词元）右侧长尾的工作。

切开不是错误。碎片里的每一次预测都是有效预测，只是来自更短的上下文。这个数度量的是，语料有多少模型从未整篇见过，而在小模型的窗口长度上，这是其中的大部分。

然而并非每一次切开都是被迫的。一篇比窗口更长的文档，无论我们做什么，都必须在某处被切开。一篇本可以装进窗口的文档被切开，只因为网格碰巧落在它上面，而边界后面的词元于是从比窗口本有空间更少的上下文来预测。这在损失上付出什么代价，我们在这里不测量。对第二类切开的补救，是像把包裹装进箱子那样把整篇文档装进窗口，并且只切开那些比窗口更长的，代价是一些填充 :cite:`Ding.Wang.Paolini.ea.2024`（练习 :exref:`ex_lm_data_path-cuts`）。我们保留朴素网格。它是常见做法，并且它使一个窗口只是其下标的函数，下面的流依赖于这一点。

## 按词元加权的损失（The Token-Weighted Loss）

:numref:`sec_gpt` 里的损失，是一个批量所有位置上的平均交叉熵（cross-entropy）。此后有两件事变了。有些目标现在被忽略，因此有效目标的个数因窗口而异。并且一个优化器（optimizer）步不再整块看到它的批量：梯度累积（gradient accumulation）把它分成依次处理的微批量（micro-batch）（:numref:`subsec_mp-accumulation`），若干块 GPU 再在它们之间划分它。

在我们的打包窗口里，一步的各块大小相差不大：一个窗口为其中每一个 EOS 丢掉一个目标，而平均文档大约有一千个词元。但同一个损失函数（loss function）会遇到计数相差很大倍数的块，例如填充的行，或者提示被忽略、只有答案是目标的行。因此我们现在把规则定下来，在它不花什么的地方。

一步的损失应当是什么，并无疑问。它是这一步所有有效目标的损失之和，除以它们的个数 $n$，使得无论这一步如何划分，每个目标都有权重 $1/n$。假定微批量 $k$ 有 $n_k$ 个有效目标，平均损失为 $\bar\ell_k$。*按词元加权的损失*（token-weighted loss）是

$$
\ell = \frac{\sum_k n_k \bar\ell_k}{\sum_k n_k}
= \frac{\mathbb{E}_k[n_k \bar\ell_k]}{\bar n}
\quad \textrm{with} \quad \bar n = \mathbb{E}_k[n_k].
$$

这里 $\mathbb{E}_k$ 表示对一步的微批量做朴素平均。没有任何东西是随机的：第二种形式只是把分子和分母除以微批量的个数，我们马上会需要它。

方便的替代让每个微批量报告自己的平均，再对这些报告取平均，$\tilde\ell = \mathbb{E}_k[\bar\ell_k]$。这是 :numref:`subsec_mp-accumulation` 的配方，并且当所有 $n_k$ 相等时它是正确的。否则二者相距多远？权重 $w_k = n_k/\bar n$ 平均为一，并且 $\ell = \mathbb{E}_k[w_k \bar\ell_k]$。乘积的均值是均值的乘积加上协方差（covariance），因此

$$
\tilde\ell - \ell = -\textrm{Cov}_k\left(\frac{n_k}{\bar n}, \bar\ell_k\right).
$$
:eqlabel:`eq_lm_pdp_cov`

两个损失相差微批量的大小与其平均损失之间的协方差。当所有微批量大小相同时，或者当大小与损失在这一步的微批量上不相关时，它们一致。当小的微批量是难的那些时，协方差为负，均值的均值就偏高。一个小例子表明偏了多少。一个微批量有 1,024 个目标、平均损失 3.0，另一个有 300 个目标、平均损失 4.0。按词元加权的损失是 $(1{,}024 \cdot 3.0 + 300 \cdot 4.0)/1{,}324 = 3.23$，而均值的均值是 3.50。均值的均值给 300 个词元中的每一个，3.4 倍于 1,024 个中每一个的权重，在损失里如此，在梯度（gradient）里同样如此。

在代码里，`token_weighted_loss` 分别返回求和的负对数似然（negative log-likelihood）和有效目标的个数，并把除法留给调用者，只有调用者知道整步的计数。值为 $-100$ 的目标被忽略。流把这个值写进*跟随*每一个 EOS 的目标，即下一篇文档的第一个词元，而 EOS 本身仍是一个目标（:numref:`tab_lm_pdp_conventions`）。一条给注意力加掩码却忘掉这个目标的数据路径，是在要求模型从另一页的最后一个位置猜出这一页的第一个词。另外两个函数分段计算同一个损失，我们在加权检查之后再讲它们。它们也接受对 logit 的平方对数归一化子的惩罚，即 :numref:`sec_practice` 的 $z$ 损失（$z$-loss），本节没有任何东西把它打开。

```{.python .input #data-path-losses}
%%tab pytorch
#@save
def token_weighted_loss(logits, labels, ignore_index=-100):
    """Summed next-token NLL over the valid targets (fp32) and their count."""
    logits = logits.flatten(0, -2)
    sum_nll = F.cross_entropy(logits.to(torch.promote_types(
        logits.dtype, torch.float32)), labels.flatten(),
        ignore_index=ignore_index, reduction='sum')
    return sum_nll, (labels != ignore_index).sum()

#@save
def lm_loss_terms(h, W, y, ignore_index=-100):
    """Summed NLL and summed logsumexp^2 over the valid targets y, from the
    fp32 logits of hidden states h under output weights W."""
    logits = F.linear(h, W)
    logits = logits.to(torch.promote_types(logits.dtype, torch.float32))
    lse, valid = torch.logsumexp(logits, -1), y != ignore_index
    nll = lse - logits.gather(-1, y.clamp(min=0)[:, None])[:, 0]
    return torch.stack([torch.where(valid, nll, 0.0).sum(),
                        torch.where(valid, lse ** 2, 0.0).sum()])

#@save
def chunked_lm_loss(hidden, weight, labels, chunk=8192, z_loss=0.0,
                    ignore_index=-100):
    """token_weighted_loss(F.linear(hidden, weight), labels), chunk
    positions at a time: each chunk's logits are recomputed in the backward
    pass instead of stored. z_loss adds z_loss * logsumexp^2 per valid
    target (the z-loss of a pretraining run)."""
    H, y = hidden.flatten(0, -2), labels.flatten()
    nll, z = sum(torch.utils.checkpoint.checkpoint(
        lm_loss_terms, H[i:i + chunk], weight, y[i:i + chunk], ignore_index,
        use_reentrant=False) for i in range(0, len(y), chunk))
    return nll + z_loss * z, (y != ignore_index).sum()
```

下一个单元格先求值那个小例子。然后它在八个大小不等、带随机 logit 的微批量上检查一般陈述，用 fp64，以免舍入模糊比较。跨微批量累积的和，与对所有词元的一次遍历相比较，均值的均值则与 :eqref:`eq_lm_pdp_cov` 的预言相比较。

```{.python .input #data-path-token-weighting}
%%tab pytorch
n_k, ell_k = torch.tensor([1024., 300.]), torch.tensor([3.0, 4.0])
print(f'two batches: token-weighted {(n_k * ell_k).sum() / n_k.sum():.2f}, '
      f'mean of means {ell_k.mean():.2f}')
vocab = 128
torch.manual_seed(0)
counts = [1024, 900, 512, 1024, 300, 1000, 700, 1024]  # valid targets
batches = [(torch.randn(n, vocab, dtype=torch.float64),  # fp64: exact checks
            torch.randint(0, vocab, (n,))) for n in counts]
N = sum(counts)
sums = [token_weighted_loss(Z, y)[0] for Z, y in batches]
single = token_weighted_loss(torch.cat([Z for Z, _ in batches]),
                             torch.cat([y for _, y in batches]))[0] / N
accumulated = sum(sums) / N
ell_k = torch.stack(sums) / torch.tensor(counts)  # mean loss per batch
w = torch.tensor(counts, dtype=torch.float64) / (N / len(counts))  # n/n̄
cov = ((w - 1) * (ell_k - ell_k.mean())).mean()
print(f'eight batches: accumulated − single pass = {accumulated - single:.1e}')
print(f'mean of means − single pass = {ell_k.mean() - single:.4f}')
print(f'predicted −Cov(n/n̄, l̄) = {-cov:.4f}')
assert abs(accumulated - single) <= 1e-6
assert abs(ell_k.mean() - single + cov) <= 1e-6
```

累积求和并一次除以全局计数，复现一次遍历到 fp64 的最后几位。均值的均值偏了 0.006 奈特（nat），协方差在打印出的每一位上都预言了这一间隙。这里间隙小，因为 logit 是随机的，因此大小与损失只因偶然相关。在小例子里，短的微批量是难的那个，间隙是 0.27。

第二个关切是内存。一个微批量的 logit 构成一个矩阵，每个位置一行，词表的每个片段一列。对 8 个长度为 1,024 个词元的窗口和 32,768 个片段，这是 $8 \cdot 1{,}024 \cdot 32{,}768 \cdot 4$ 字节，即 fp32 下的 1 GiB。这大约是宽度 384 的一层隐藏状态（hidden state）的 85 倍——那是我们下面训练的小模型的宽度——而反向传播（backpropagation）同时持有若干这样的矩阵。

`chunked_lm_loss` 把激活检查点（activation checkpointing）（:numref:`subsec_mp-checkpointing`）——前向传播少存、反向传播重算——只用在输出层上。为此 `PackedGPT` 可以返回它最终的隐藏状态和输出矩阵，以代替 logit（`return_hidden=True`）。该函数一次计算 `chunk` 个位置的 logit，每个块保留两个和（`lm_loss_terms`）并丢掉 logit，反向传播再算第二次。单元格在上面的大小上测量两种做法的峰值内存（peak memory），计在输入的内存之上，并比较损失和梯度。

```{.python .input #data-path-chunked-memory}
%%tab pytorch
B, T, d, vocab = 8, 1024, 384, 32768  # t1 widths, the R2 vocabulary
if torch.cuda.is_available():
    torch.manual_seed(0)
    h = torch.randn(B, T, d, device='cuda', requires_grad=True)
    W = (0.02 * torch.randn(vocab, d, device='cuda')).requires_grad_()
    y = torch.randint(0, vocab, (B, T), device='cuda')
    losses = {  # the mean NLL, computed both ways
        'full logits': lambda: F.cross_entropy(F.linear(h, W).flatten(0, 1),
                                               y.flatten()),
        'chunked (1,024 positions)': lambda: chunked_lm_loss(
            h, W, y, chunk=1024)[0] / y.numel()}
    kept = {}

    def forward_backward(name):  # keeps the loss and gradients to compare
        loss = losses[name]()
        kept[name] = (loss.detach(), torch.autograd.grad(loss, (h, W)))
    for name in losses:  # memory above the inputs, forward and backward
        gib = d2l.peak_memory(forward_backward, name) / 2**30
        print(f'{name}: {gib:.1f} GiB peak')
    (l_full, g_full), (l_chunk, g_chunk) = kept.values()
    grad_gap = max((a - b).abs().max() for a, b in zip(g_full, g_chunk))
    print(f'max |Δ| loss / grad: {(l_full - l_chunk).abs():.1e} / '
          f'{grad_gap:.1e}')
else:
    print(f'GPU not available; the full logits alone take '
          f'{B * T * vocab * 4 / 2**30:.1f} GiB (B·T·V·4 bytes)')
```

完整 logit 在峰值大约需要 3 GiB，分块损失大约 0.7 GiB，损失相同，梯度在 fp32 舍入之内相同。代价是每步多走一遍输出层。在 4,096 个词元的窗口上，批量的每一行给 logit 的每一份拷贝再加半个吉字节，而分块损失正是使输出层不再给批量设限的东西。

## 可恢复的流（A Resumable Stream）

我们回到在第 40 步死掉的那次运行。它的重启失败，是因为运行的顺序被放在了错误的地方：放在一个随机数生成器里，在那个死掉的进程内部。修理是把顺序哪里都不存，并从步号计算每一个批量。

构造很简单，几乎简单到令人难堪。把语料的窗口从 0 编号。窗口 $i$ 由从 $iT$ 到 $(i + 1)T$ 的词元组成，比 $T$ 多一个，因为目标是输入错开一位。从一个以随机种子与轮（epoch）这一对为种子的生成器，抽出窗口下标的一次置换。当置换用尽时，轮前进，并抽出一次新的置换。

一步消耗置换的一片。第 $t$ 步的*全局批量*（global batch），即所有 GPU 在这一步一起处理的 $G$ 个窗口，由条目 $tG$ 到 $(t + 1)G - 1$ 组成。若若干进程分担工作，每个有一个*秩*（rank）$r = 0, 1, \ldots$，代码把它们的个数称作*世界大小*（world size）。秩为 $r$ 的进程取该片中位置为 $r$ 模世界大小的每一个条目。对 $G = 4$ 和两个秩，第 0 步使用置换的前四个条目：秩 0 收到第一个和第三个，秩 1 收到第二个和第四个。

这套配方里没有任何东西记住任何东西，因此流能做重启脚本做不到的三件事。它*恢复*（resume）：一个被告知已经消耗了多少批量的新进程，产生旧进程本会产生的批量。它是*弹性的*（elastic）：一步的全局批量不依赖于世界大小，只有它在各秩之间的划分依赖于世界大小，因此一次运行可以在一块、两块或四块 GPU 上继续，并且仍在每一步训练相同的窗口。并且它可以*跳过*（skip）。一个后来发现造成损害的批量——:numref:`sec_practice` 用回退到检查点（checkpoint）并去掉肇事批量来处理的情形——用它的步号去掉。后面的步向前挪一，此外什么都不变。

流的状态是一个整数，即已消耗的批量个数。`state_dict` 把它连同随机种子、轮和跳过的步的列表一起保存。它还保存三个在保存与加载之间不得改变的值：窗口长度、全局批量，以及一个*布局哈希*（layout hash），由清单的文件哈希算出。换一种分词或另一种窗口，同一个步号就会点名别的词元，而 `load_state_dict` 拒绝继续。

前面各章的 `d2l.DataModule` 类包裹 PyTorch 的 `DataLoader`，后者是为并行解码并增广样例的工作进程而建的。它的位置坐在迭代器和生成器里，每个工作进程一份，而 :numref:`sec_repro` 表明工作进程多么容易最终拿到同一个生成器的拷贝。词元文件不需要解码，因此 `PackedStream` 不用工作进程，并在预训练中取代 `DataModule` 的位置。

```{.python .input #data-path-packed-stream}
%%tab pytorch
#@save
class PackedStream:
    """Windows of seq_len + 1 tokens at offsets i * seq_len of a shard set.
    Step s takes slice s of a permutation seeded by (seed, epoch), with the
    steps in skip removed; rank r takes every world-th window of it.
    Targets after an EOS are -100."""
    def __init__(self, shards, seq_len, global_batch, seed=0, rank=0, world=1,
                 epoch=0, skip=()):
        self.shards, self.seq_len, self.global_batch = (shards, seq_len,
                                                        global_batch)
        self.seed, self.rank, self.world, self.epoch = seed, rank, world, epoch
        self.skipped = tuple(sorted(set(skip)))
        self.n_seq = (shards.n_tokens - 1) // seq_len
        self.steps_per_epoch = self.n_seq // global_batch
        self.layout_hash, self.step = d2l._layout_hash(shards), 0

    def batch(self, step):
        idx = d2l._window_indices(self, step)  # step's permutation slice
        W = torch.from_numpy(d2l._windows(self, idx[self.rank::self.world]))
        X, Y = W[:, :-1].contiguous(), W[:, 1:].clone()
        Y[X == self.shards.eos_id] = -100  # the next token starts a document
        doc_ids, pos_ids = doc_ids_from_eos(X.int(), self.shards.eos_id)
        return dict(input_ids=X, labels=Y, doc_ids=doc_ids, pos_ids=pos_ids)

    def __iter__(self):  # the cursor: step counts the batches consumed
        while True:
            self.step += 1
            yield self.batch(self.step - 1)

    def state_dict(self):
        return dict(version=1, seed=self.seed, epoch=self.epoch,
                    step=self.step, skip=list(self.skipped),
                    layout_hash=self.layout_hash, seq_len=self.seq_len,
                    global_batch=self.global_batch)

    def load_state_dict(self, state):
        for key in ('layout_hash', 'seq_len', 'global_batch'):
            if state[key] != getattr(self, key):
                raise ValueError(f'{key} {getattr(self, key)} != '
                                 f'{state[key]}')
        self.seed, self.epoch, self.step = (state['seed'], state['epoch'],
                                            state['step'])
        self.skipped = tuple(state['skip'])
```

方法 `batch` 就是整条数据路径的六行：置换的那一片、从分片读出的窗口、错开一位并在每个 EOS 之后写成 $-100$ 的目标，以及文档下标和位置。下一个单元格在训练分片上检查三项承诺和布局哈希，窗口为 1,024 个词元，全局批量为 64。在第 37 步恢复的流是故意用错误种子创建的，最后一项检查把一份为另一种窗口长度保存的状态交给 `load_state_dict`。

```{.python .input #data-path-resume}
%%tab pytorch
T, G = 1024, 64  # the t1 window and global batch (sequences)
stream = PackedStream(train, T, G, seed=0)
stream.step = 37  # the run dies here; a fresh process resumes
resumed = PackedStream(train, T, G, seed=1)  # the state restores seed 0
resumed.load_state_dict(stream.state_dict())
identical = sum(torch.equal(stream.batch(37 + s)['input_ids'],
                            b['input_ids'])
                for s, b in zip(range(50), resumed))
print(f'resume at 37: {identical} of 50 batches identical')

def windows(world):  # the windows of steps 0-9 on all ranks, sorted
    ranks = [PackedStream(train, T, G, rank=r, world=world)
             for r in range(world)]
    return sorted(row.numpy().tobytes() for s in range(10) for rank in ranks
                  for row in rank.batch(s)['input_ids'])
one, two, four = windows(1), windows(2), windows(4)
print(f'world sizes 1, 2, 4: {"same" if one == two == four else "different"}'
      f' {len(one)} windows at 10 steps')
skipped = PackedStream(train, T, G, skip=(3,))
physical = next(p for p in range(10) if torch.equal(
    skipped.batch(3)['input_ids'], stream.batch(p)['input_ids']))
print(f'skip=(3,): logical step 3 = physical step {physical}')
try:
    stream.load_state_dict(PackedStream(train, 2 * T, G).state_dict())
except ValueError as e:
    print(f'layout check: ValueError: {e}')
assert identical == 50 and one == two == four and physical == 4
```

这一切都成立，并且作为等式成立。恢复之后五十个批量里五十个完全相同，保存的状态覆盖了错误的种子。用一个、两个和四个秩，运行在十步里处理同样的 640 个窗口。单元格比较的是十步合在一起；每一步也一致，这一点由构造得出，因为各秩只划分它们那一步的那一片。跳过的流的第 3 步是不跳过的流的第 4 步，错误的布局抛出 `ValueError`。在任何机器上，这四行都不应当读出别的。

### 数据并行（Data Parallelism）

有若干秩时，损失的问题回来了。在分布式数据并行（distributed data parallelism, DDP，:numref:`sec_multi_gpu_concise`）下，每个秩计算它自己损失的梯度，而一次全归约（allreduce）——把一个张量（tensor）在所有秩上求和并把结果交给每一个秩的运算——对梯度取平均。若每个秩用它自己的有效目标计数去除它的求和损失，平均后的梯度属于对各秩的均值的均值，而 :eqref:`eq_lm_pdp_cov` 说出那错了多少。

修理再多一次全归约，每个秩一个整数。在反向传播之前，各秩把它们的计数加总成全局计数 $n$。令 $s_r$ 为秩 $r$ 的求和损失，$R$ 为秩的个数。每个秩反向传播 $R s_r / n$，而 DDP 对各秩所取的平均给出

$$
\frac{1}{R} \sum_{r} \nabla \frac{R\, s_r}{n} = \nabla \frac{\sum_r s_r}{n}.
$$

因子 $R$ 与平均相消，剩下的是整步按词元加权损失的梯度。

单元格在一个进程内模拟两个秩，分别有 1,000 和 300 个有效目标。第二个秩的输入被移动，因此两个秩在损失和梯度上系统性地不同。若它们被抽得一样，两种划分方式只会因偶然不同，就像上面对随机 logit 的均值的均值那样。单元格把两种方式都与持有全部数据的单个进程的梯度相比较。

```{.python .input #data-path-ddp}
%%tab pytorch
def ddp_loss(sum_loss, n_valid_global, world):
    """One rank's loss: DDP averages the ranks' gradients, so scaling by
    world over the global count of valid targets yields the gradient of
    the global token-weighted mean."""
    return sum_loss * world / n_valid_global

vocab = 128
torch.manual_seed(0)
W = torch.randn(vocab, 16, requires_grad=True)  # logits h W^T
ranks = [(torch.randn(n_r, 16) + r, torch.randint(0, vocab, (n_r,)))
         for r, n_r in enumerate((1000, 300))]  # unequal valid counts
N, world = sum(len(y) for _, y in ranks), len(ranks)

def ddp_grad(loss_of):  # DDP: the mean of the ranks' gradients
    return torch.stack([torch.autograd.grad(loss_of(
        *token_weighted_loss(h @ W.T, y)), W)[0]
        for h, y in ranks]).mean(0)
sum_all, n_all = token_weighted_loss(torch.cat([h for h, _ in ranks]) @ W.T,
                                     torch.cat([y for _, y in ranks]))
single = torch.autograd.grad(sum_all / n_all, W)[0]
glob = ddp_grad(lambda s, n: ddp_loss(s, N, world))
local = ddp_grad(lambda s, n: s / n)  # each rank divides by its own count
print(f'global count: max |Δ grad| = {(glob - single).abs().max():.1e}')
print(f'local count: max |Δ grad| = {(local - single).abs().max():.4f}')
assert (glob - single).abs().max() <= 1e-6
assert (local - single).abs().max() >= 1e-3
```

用全局计数时，平均后的梯度与单进程梯度一致到舍入。用局部计数时，它的最大误差大约是 0.07，比第一行的舍入高出七个数量级。这个单元格里没有任何 GPU 交换任何东西。下一节的训练循环在真实进程之间做同样的全归约。

## 测量（Measurements）

到目前为止，几乎每一项检查都是一个等式或一个计数，这类检查在任何机器上读出相同。还剩三个问题需要秒表或一次训练运行：打包相对填充得到什么，掩码和流的代价是什么，以及掩码是否改变模型。

### 四条流水线的吞吐量（Throughput of Four Pipelines）

我们给一个模型在四种准备其输入的方式下的训练步计时。模型是 :numref:`sec_lm_reference_model` 的小型预设，一个宽度 384、有 2,500 万个参数（parameter）的解码器（decoder），代码把它称作 `t1`，编译后在一块 RTX 4090 上运行。每一步处理 65,536 个位置，或者作为 64 个长度为 1,024 个词元的窗口，或者作为 16 个长度为 4,096 的窗口。

- `padded`：每行一篇文档，在 $T$ 个词元之后切开，该行其余部分填充；
- `packed`：朴素因果注意力下的打包窗口，即第一个单元格的泄漏变体；
- `sdpa-mask`：带稠密布尔掩码的打包窗口；
- `flex-mask`：带 FlexAttention 块掩码的打包窗口。

我们计数的是每秒*有用*词元，也就是只计有效目标。一个填充位置与任何其他位置花费同样多的计算，却什么都不教。表给出 50 步上的中位数和四分位距（interquartile range, IQR），即持有中间一半步的范围，连同填充份额和峰值内存。只有当两条流水线的范围不重叠时，我们才称它们不同。这些范围描述一次会话的步，对第二次会话什么都不说，因此百分之几的差别不是一项发现。

```{.python .input #data-path-throughput}
%%tab pytorch
tp = d2l.packing_throughput(
    d2l.r2_config('t1'), pipelines=('padded', 'packed', 'sdpa-mask',
                                    'flex-mask'),
    seq_lens=(1024, 4096), steps=50)
d2l.plot_intervals(
    tp.pipeline.unique(),
    {f'T = {T}': (g.tok_s / 1e3, g.tok_s_q1 / 1e3, g.tok_s_q3 / 1e3)
     for T, g in tp.groupby('T')},
    'pipeline', 'useful tokens/s (thousands)')
print(f'{"pipeline":<10} {"T":>5} {"useful tok/s":>13} {"IQR":>10} '
      f'{"padding":>8} {"peak GiB":>9}')
for r in tp.itertuples():  # tokens/s in thousands: median, quartiles
    iqr = f'{r.tok_s_q1 / 1e3:.0f}-{r.tok_s_q3 / 1e3:.0f}k'
    row = (f'{r.tok_s / 1e3:>12.0f}k {iqr:>10} {r.padding:>8.0%} '
           f'{r.peak_gib:>9.1f}' if r.status == 'ok' else f'{r.status:>13}')
    print(f'{r.pipeline:<10} {r.T:>5} {row}')
```

先看填充。在 1,024 个词元的窗口上，填充流水线里 38% 的位置是填充，在 4,096 上是 78%，因为一篇大约 600 个词元的中位文档填不满这样一行。因此打包在短窗口上递送大约 1.6 倍的每秒有用词元，在长窗口上超过 4 倍。填充还有第二项代价，表没有显示：一篇文档超出其前 $T$ 个词元的任何内容都从未被读到。

现在看掩码。稠密布尔掩码在 1,024 个词元上花费四分之一的吞吐量，在 4,096 上超过一半，并且它把峰值内存从大约 7 GiB 抬到大约 10 和 19 GiB。内存告诉我们加上的是哪一类工作。对同样数目的位置，长窗口上多出来的内存是四倍大，这正是一张覆盖窗口全部 $T^2$ 个对的表的增长方式。`packed` 和 `flex-mask` 流水线的计算核从不持有这样一张表（:numref:`sec_attention-at-scale` 表明融合的注意力计算核如何避开它）。块掩码在 1,024 个词元上至多花费百分之几，这次运行里是 2%。在 4,096 上它的范围与没有掩码的流水线重叠，并且在两种长度上它都不需要比完全没有掩码更多的内存。掩码在对的计算核下几乎免费，在错的计算核下昂贵。

建议很短：打包，在 GPU 上用块掩码，并把稠密掩码留给 CPU 和测试，那里我们要的正是它的简单。生产代码还走第三条路，把累积的文档长度交给用于变长序列（sequence）的注意力计算核，例如 FlashAttention 包的 `flash_attn_varlen_func`，它把一行里的文档当作分开的序列。

### 数据等待（Data Wait）

一块等待其输入的 GPU 以全价闲着。一步花在等待其批量上的时间称作*数据等待*（data wait）。单元格给流计时，批量为 64 个长度为 1,024 个词元的窗口，并把结果对照上表 `flex-mask` 训练步的时长。

```{.python .input #data-path-data-wait}
%%tab pytorch
batches = iter(PackedStream(train, 1024, 64))  # the t1 window, batch
t_batch = d2l.Benchmark(lambda: next(batches), warmup=5, repeats=50).time
t_step = tp.set_index(['pipeline', 'T']).step_ms[('flex-mask', 1024)] / 1e3
print(f'stream: {1e3 * t_batch:.1f} ms per batch (64 × 1,024 tokens)')
print(f't1 training step ({tp.gpu.iloc[0]}): {1e3 * t_step:.0f} ms; '
      f'data wait {t_batch / t_step:.1%} of a step')
```

流需要远低于一步的 1%。这一行的数字因运行而变，因为它是现场计时的，数量级不变。经由内存映射读取整数，即便对一个小模型，相对一个训练步也便宜，并且流在训练进程内部做这件事，不用工作进程。若份额很大，该看的地方会是读取，因为打包本身每个批量只加几次比较和两次累积运算。

### 有掩码与无掩码的训练（Training with and without the Mask）

掩码是否改变训练所产生的模型？我们把小型预设训练六次，每次 2,500 万个词元：有掩码和无掩码，随机种子 0、1 和 2。同一种子的两次运行共享它们的初始权重，并且多亏了流，共享它们的批量，因此它们只在注意力可以看见什么上不同。两个模型都在文档掩码下验证，使得每篇文档被独自阅读，正如推理时那样。对这三对，单元格报告配对差的均值，带一个 95% 的 $t$ 区间。它对两个自由度的乘数是 4.3，而大样本会是 1.96。

```{.python .input #data-path-mask-runs}
%%tab pytorch
runs = d2l.packing_comparison(d2l.r2_config('t1'), tokens=25_000_000,
                              seeds=(0, 1, 2))
for r in runs.table.itertuples():
    print(f'seed {r.seed}: masked {r.masked:.3f}, unmasked {r.unmasked:.3f}')
diff = runs.table.unmasked - runs.table.masked
mean, half = d2l.t_interval(diff)
print(f'paired difference (unmasked − masked): {mean:.3f} ± {half:.3f} '
      f'(95% t, {len(diff) - 1} dof)')
print('no conclusion' if abs(mean) <= half else
      f'unmasked {"higher" if mean > 0 else "lower"}: the interval excludes 0')
```

这么短的一次运行之后，六个损失都靠近 5.2 奈特。三个差有两种符号，它们的区间从大约 $-0.09$ 到 $+0.12$ 奈特。因此实验所支持的是一个界：在 2,500 万个词元上，掩码至多把验证损失改变大约十分之一奈特，如果它改变的话。任何更小的东西超出三个随机种子，我们不能说它是否在那里。无掩码模型对它窗口里的陌生人做什么，可以更直接地测量。

对无掩码模型的一个查询，把它放在*其他*文档更早词元上的注意力权重称作它的*泄漏*（leak）。softmax 给每一个可见的键一些权重，因此泄漏在任何模型里都为正。有用的比较是与均匀注意力会放在那里的份额，均匀是对所有可见键而言。单元格画出无掩码模型、种子 0 的每一个块的泄漏，并把均匀份额画成虚线。二者都对至少能看见另一篇文档一个词元的查询、对注意力头（attention head）、以及对 64 个验证窗口里持有多于一篇文档的那些取平均。区间是跨窗口的 95% 区间。

```{.python .input #data-path-leak}
%%tab pytorch
leak = runs.leak
axes = d2l.plot_intervals(leak.layer + 1,
                          {'unmasked, seed 0': (leak.leak, leak.lo, leak.hi)},
                          'block', 'attention mass on other documents',
                          reference=leak.uniform.iloc[0])  # uniform attention
axes.set_ylim(bottom=0)
uniform = leak.uniform.iloc[0]
below = (leak.layer[leak.hi < uniform] + 1).tolist()  # 95% interval below
run = len(below) > 1 and below == list(range(below[0], below[-1] + 1))
names = f'{below[0]}–{below[-1]}' if run else ', '.join(map(str, below))
print(f'uniform-attention share {uniform:.2f}; leak below it in '
      f'{len(below)} of {len(leak)} blocks' + (f' ({names})' if below else ''))
print('leak / uniform share, block 1 to {}: {}'.format(
    len(leak), ' '.join(f'{x:.2f}' for x in leak.leak / uniform)))
```

均匀份额是 0.67。对一个平均文档几乎填满窗口的语料，这可能看起来高。但窗口里第一篇文档的查询看不见其他文档，不被计数，而对每一个更晚的查询，其文档开始之前的所有词元都属于别人。第一个块几乎像均匀注意力那样盲目地注意，并把均匀份额的大约十分之九放在其他文档上。从第二个块起，泄漏清楚地落在线以下。它在第 7 块降到均匀份额的大约七分之一，并在最后一块有所上升，一个随机种子解释不了这一点。

很容易得出结论：模型从未被告知要守在一篇文档里，却学会了把目光从邻居移开。图并不显示这一点。其他文档的键总是更远的那些，而一个训练过的模型倾向于偏好近的键，无论它们属于哪篇文档，因此线以下的泄漏可能只不过是对近期文本的口味。图确实显示的是，softmax 不能闭上眼睛，而第一个块几乎不去试。即便泄漏最少的块，也把均匀份额的七分之一给其他文档，这大约是这里所计查询的注意力的十分之一。掩码用一行去掉全部这些。我们有一个模型和一个随机种子，因此这些数给出一个方向，仅此而已。

数据路径现在做了我们要求它做的事，代价不到一步的百分之一。其余九十九属于模型和它的优化器，到目前为止我们是凭信任收下的。

## 小结

一次预训练运行应当能够说出它在每一步训练了哪些词元，我们通过使第 $t$ 步的批量成为词元文件、随机种子和 $t$ 的函数得到了这一点。固定网格上的窗口、对它们下标的带种子置换，以及对已消耗批量的计数，给出一条在打断之后恢复、不依赖于 GPU 数目、并且可以按步号跳过一个批量的流。打包进同一窗口的文档，由一个只允许文档内注意力的掩码隔开，有了它，一篇文档的 logit 等于它独自时的 logit。旋转位置为此不需要按文档重启，学到的表需要。一步的损失是对所有有效目标求和再除以它们的全局计数，跨微批量和秩，而均值的均值与它相差大小与损失之间的协方差。打包递送了填充的 1.6 倍到超过 4 倍的每秒有用词元，文档掩码作为块掩码几乎免费、作为稠密掩码昂贵，流占用不到一步的 1%。无掩码训练至多把验证损失改变大约十分之一奈特，这是三个随机种子在 2,500 万个词元上所能显示的全部，而无掩码模型仍把均匀份额的七分之一到十分之九的注意力放在其他文档上。

## 练习

1. **词元权重与序列权重。**
    1. 证明按词元加权的损失对一个有效目标的 logit 的梯度是 $(\textrm{softmax}(\mathbf{z}) - \mathbf{e}_y)/n$，其中 $\mathbf{e}_y$ 是该目标的独热（one-hot）向量，$n$ 是这一步有效目标的个数。
    1. 一个批量持有两行，一行有 1,000 个有效目标，一行有 10 个。一个损失函数先在每一行内取平均，再对两行取平均。短行的一个词元在梯度里比长行的一个词元重多少倍？以这种方式训练的模型，以牺牲哪些文档为代价去拟合语料的哪些文档？
    1. 证明在 DDP 下，各秩对 `ddp_loss` 梯度的平均，是这一步按词元加权损失的梯度。计数能否改在反向传播之后再全归约？那时每个秩必须反向传播什么，并且在裁剪（clipping）和优化器步之前梯度必须发生什么？
   :exlabel:`ex_lm_data_path-weights`

1. **位置重启。** 本节的命题表明 RoPE 不需要位置重启，它的证明表明学到的表需要。
    1. 对 :numref:`subsec_pos-sinusoidal` 的正弦位置编码（sinusoidal encoding），论证在何处失败？它被加到嵌入上，但其内积依赖于位置差。
    1. 一个带学到的表的模型，在长度为 1,024 个词元的打包窗口上训练，没有重启，并且有文档掩码。窗口末尾一篇 50 个词元的文档用过表的哪些行？当这个模型在推理时被交给一个 50 个词元的提示时，你预期什么？
   :exlabel:`ex_lm_data_path-restart`

1. **被切开的文档。**
    1. 对一个语料，其中一半文档有 100 个词元、一半有 10,000 个，在 $T = 1{,}024$ 处求值 :eqref:`eq_lm_pdp_cut`。为什么被切开文档里的词元份额，比被切开文档的份额大那么多？
    1. 假定文档整篇装进窗口，并且只有比窗口更长的文档被切开。在这一方案下推导被切开文档里的词元份额。
    1. [code] 对表中的六种窗口长度，在训练分片的文档长度上（数切开的那个单元格的数组 `ell`）求值你的公式并比较。然后在长度上实现首次适应递减，把每一篇比 $T$ 更长的文档分成完整窗口和一个余数，并报告 $T = 1{,}024$ 和 $4{,}096$ 处的填充份额。一个窗口是否仍是其下标的函数？
   :exlabel:`ex_lm_data_path-cuts`

1. **重启，计数。** 一次在 $M$ 个窗口上、批量为 $G$ 的运行在第 $c$ 步崩溃，并用一次新的置换重启。
    1. 推导接下来 $u$ 个批量里运行已经见过的窗口的期望个数，以及在二项近似下它的标准差（standard deviation）。单元格的 177 是否落在期望的两个标准差之内？
    1. 第二个重启脚本保留种子并从第 0 步重新开始。对一次在第 40 步崩溃的 50 步运行，哪些窗口被重复，哪些从未被见到？
    1. 第三个脚本保留种子，抽出 40 个批量并丢掉它们。在什么条件下它复现计划中的批量，并且一旦涉及若干秩或一个被跳过的批量，为什么它仍是一个脆弱的设计？
   :exlabel:`ex_lm_data_path-restart-count`

1. **块掩码的瓦片。** FlexAttention 跳过得分矩阵中掩码不允许任何对的每一个 $128 \times 128$ 瓦片。
    1. 对一个长度为 $T$ 个词元、持有等长 $m$ 的文档的窗口，其中 $128 \ll m \ll T$，估计因果三角形的瓦片里含有允许对的份额。
    1. [code] 用 `doc_ids_from_eos` 构建前 64 个训练窗口在 $T = 4{,}096$ 处的布尔文档掩码，把它切成瓦片并测量这一份额。把它与你对平均文档长度的估计相比较。
    1. 你的计数是否有助于解释，为什么在这一窗口长度上 `flex-mask` 流水线与 `packed` 流水线一样快？为了确认，你会测量什么？
   :exlabel:`ex_lm_data_path-tiles`

1. **均匀份额。** 泄漏是与均匀注意力放在其他文档上的注意力份额相比较的，对至少能看见这样一个键的查询取平均。
    1. 一个窗口持有两篇等长文档。证明当文档增长时，均匀份额趋于 $\ln 2 \approx 0.69$。
    1. 证明对 $D$ 篇等长文档，它趋于 $d \ln(1 + 1/d)$ 在 $d = 1, \ldots, D - 1$ 上的平均，并对 $D = 4$ 求值。
    1. 测得的份额对一个平均文档大约有一千个词元的语料、长度为 1,024 个词元的窗口是 0.67。为什么持有单篇文档的窗口并不降低这个数，而持有许多短文档的窗口对它做什么？
   :exlabel:`ex_lm_data_path-uniform`

1. [code] **没有数组的置换。** `PackedStream` 存储全部窗口下标的一次置换，每个窗口 8 字节。对四万亿个词元的语料、在 $T = 4{,}096$ 处，这在每个进程里大约是 8 GB。
    1. 从下一个四的幂上的 Feistel 网络，构造 $\{0, \ldots, M - 1\}$ 上的一个带密钥双射，用带密钥哈希作为它的轮函数，并用循环行走回到定义域：再次施加网络，直到结果小于 $M$。检查它对 $M = 10{,}000$ 是双射，并且两个分开的进程算出相同的顺序。为什么轮函数不可以是 Python 内置的 `hash`？
    1. 在 `PackedStream` 的一份拷贝里用你的双射替换置换，并重复本节的四项检查。流的状态现在是什么？
   :exlabel:`ex_lm_data_path-feistel`

1. **一条保持精确的混合。** 一条流要从五个来源之一以固定概率抽出每一个窗口，并且第 $t$ 步的批量仍要是文件、随机种子和 $t$ 的函数。你把每个来源内部的位置存在哪里，并且如何在第 $t$ 步找到它，而不重放它之前的步？三项性质（恢复、弹性、跳过）中哪一项最难保持？:numref:`sec_lm_continued_pretraining` 构建这样一条流。
   :exlabel:`ex_lm_data_path-mixture`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §21.1]{.kicker}

每个批量都是文件、随机种子和步的函数<br>**打包 · 文档掩码 · 按词元加权的损失 · 可恢复的流 · 吞吐量**
:::
:::

::: {.slide title="从一次单文件运行到一次预训练运行"}
[问题]{.kicker}

一个小 GPT 可以从一份文件切出随机窗口，并且从不记录是哪些。一次预训练运行不能这样随便。

::: {.d2l-note .rule}
第 $t$ 步的批量是文件、随机种子和 $t$ 的函数，此外什么都不依赖。
:::

| | 小运行 | 预训练运行 |
|---|---|---|
| 语料 | 一份文件，随机偏移 | 95,793 篇文档和 1 亿个词元；平均长度 1,044 个词元，中位数 628 |
| 打断 | 重新开始 | 在运行停下的那一步恢复 |
| 设备 | 一块 GPU | 若干进程划分每个批量 |
| 失败 | 可见 | 无声：每一个坏掉的变体都训练并报告一个损失 |
:::

::: {.slide title="失败 1：打包的文档互相阅读" layout="tall-output"}
[无声的失败]{.kicker}

::: {.cols}
::: {.col}
- **打包**把文档首尾相接写下，每篇以一个 EOS 收尾，并切出长度为 $T$ 个词元的窗口，因此没有位置花在填充上。
- 因果注意力于是让一个词元读到它窗口里每一篇更早的文档。
- **文档掩码**只允许一个对，若键不更晚并且位于同一篇文档：对长度为 5、4 和 3 个词元的文档是三个三角形。
- 未经训练模型的第二篇文档：有掩码时等于它独自时的 logit，没有掩码时改变 0.3。
:::

::: {.col .fig .big}
@!data-path-opening-leak
:::
:::
:::

::: {.slide title="失败 2：一次给打乱重新设种子的重启"}
[无声的失败]{.kicker}

一次在 10,000 个窗口上、批量为 64 的运行在第 40 步死掉。重启抽出一次新的置换，并在它的第 40 步继续。到那时已经用了 2,560 个窗口，因此接下来 640 个里大约四分之一应当是重复。

@data-path-opening-restart

::: {.d2l-note .warn}
两种失败都不抛出错误。对这一种的补救，是一条从步号计算每个批量的流。
:::
:::

::: {.slide title="三个精确性层次"}
[要求]{.kicker}

一个可复现的数据集并不使一次运行可复现：随机种子固定抽出哪些数，并不固定一个 GPU 计算核把它们相加的顺序。一条数据路径可以递送中间那一层。

| 层次 | 保证 | 由谁提供 |
|---|---|---|
| 相同数据 | 磁盘上相同的词元、相同的顺序 | 每个文件带哈希的词元文件 |
| 相同批量 | 任何重启之后、任意数目 GPU 上第 $t$ 步的批量；一个不依赖于批量如何打包或划分的损失 | 本套幻灯片的流、掩码和损失 |
| 相同算术 | 每一步之后每个权重里相同的比特 | 确定性计算核，以速度为代价 |
:::

::: {.slide title="词元分片：磁盘上的整数，训练中没有文本"}
[语料]{.kicker}

每篇文档被分词一次（32,768 个片段），并存储为它的编号加上一个 EOS（编号 0）：一个扁平的 `uint16` 数组，一份文档偏移的索引，以及一份每个文件带 SHA-256 哈希的清单。

@data-path-shards

::: {.d2l-note}
少数长文档持有词元的一大部分。超过 65,536 个片段的词表会在 `uint16` 里绕回去，因此格式在那里改用 `uint32`。
:::
:::

::: {.slide title="从 EOS 词元得到文档编号与位置"}
[打包]{.kicker}

::: {.cols .vc}
::: {.col}
- **一个 EOS 属于它所结束的文档**，并且是一个目标：模型必须学会文档在何处结束。
- **从 EOS 什么都不预测：** 下一个词元开始一篇不相关的文档，因此那个目标被忽略（$-100$）。
- **位置重启**于每篇文档的开头以及窗口的开头，那里一篇被切开的文档作为碎片继续。
:::

::: {.col .fig}
窗口 `5 6 EOS 7 EOS EOS 8`（EOS 的编号为 0）持有四篇文档，其中第三篇只有它的 EOS：

@!data-path-doc-ids-fixture

`doc_ids` 计数严格位于一个词元之前的 EOS 词元，`pos_ids` 减去其文档开始处的下标。
:::
:::
:::

::: {.slide title="把掩码交给计算核的三种方式"}
[打包注意力]{.kicker}

规则是一行。在 $T = 4{,}096$ 处，要紧的是注意力计算核以何种形式收到它。

@-data-path-packed-attention[5-7]

| 后端 | 计算核收到什么 | 用途 |
|---|---|---|
| `sdpa` | 稠密布尔掩码，每个窗口 $T \times T$ 个条目 | 任何设备；测试中的参考 |
| `flex` | 规则，编译成 $128 \times 128$ 瓦片的块掩码；没有允许对的瓦片被跳过 | GPU 上的训练 |
| `math` | 显式得分 | 改得分的实验 |
:::

::: {.slide title="为什么旋转位置不需要重启"}
[打包等于独自]{.kicker}

**主张。** 有文档掩码时，每一个词元在窗口里每一层的状态，都与其文档作为唯一输入时相同。

- **输入：** 嵌入只依赖于词元；RoPE 不往它上面加任何东西。
- **上一块：** 掩码允许该词元自己文档里更早的键，与独自时相同的键。得分依赖于两个状态——由归纳相等——以及位置差 $p_i - p_j$。
- **一次平移相消：** $p_i$ 和 $p_j$ 上相同的偏移使 $p_i - p_j$ 不变。归一化和前馈层各自作用在每个词元上。

::: {.d2l-note .rule}
学到的表在输入处加上绝对位置的一个向量，因此除非位置重启，第一步就不成立。
:::
:::

::: {.slide title="五种设定下打包等于独自"}
[打包等于独自]{.kicker}

长度为 5 和 9 个词元的文档共享一个窗口。每篇文档的 logit 与它独自时的 logit 相比较；表给出最大绝对差。

@!data-path-packed-equals-alone

::: {.d2l-note}
凡归纳预言之处，都等于 fp32 舍入；没有掩码时 0.3；学到的表没有重启时 0.5。流总是递送按文档的位置，因此一个批量对两类模型都正确。
:::
:::

::: {.slide title="被窗口边界切开的文档"}
[打包的代价]{.kicker}

::: {.cols .vc}
::: {.col}
- 窗口的网格忽略文档。边界之后，一篇文档作为一段碎片继续，它的前几个词元几乎没有上下文。
- 一篇 $m$ 个词元的文档有 $m - 1$ 个间隙。在均匀分布的开始下，一条边界以概率 $\min(1, (m-1)/T)$ 落进其中一个。
- 按词元给文档加权，得到被切开文档里的词元份额：

$$f_{\textrm{cut}}(T) = \frac{\mathbb{E}[m \min(1, (m-1)/T)]}{\mathbb{E}[m]}$$
:::

::: {.col .fig}
@!data-path-window-cuts[out=2]
:::
:::
:::

::: {.slide title="预言与计数的切开份额"}
[打包的代价]{.kicker}

::: {.cols .vc}
::: {.col}
- 预言只用长度；计数用训练分片的真实网格。它们一致到 0.001 以内。
- 在 $T = 1{,}024$ 处，全部词元的 **86%** 位于被切开的文档里，在 4,096 处是**一半**，在 8,192 处是**三分之一**：直方图的长尾。
- 长文档必须在某处被切开；短文档只被网格切开。最佳适应打包只切开比窗口更长的文档，代价是一些填充。
:::

::: {.col .fig}
@!data-path-window-cuts[out=1]
:::
:::
:::

::: {.slide title="按词元加权的损失与均值的均值"}
[损失]{.kicker}

微批量 $k$ 有 $n_k$ 个有效目标，平均损失 $\bar\ell_k$；$\mathbb{E}_k$ 是对一步的微批量做朴素平均，$\bar n = \mathbb{E}_k[n_k]$。

$$\ell = \frac{\sum_k n_k \bar\ell_k}{\sum_k n_k} = \frac{\mathbb{E}_k[n_k \bar\ell_k]}{\bar n}, \qquad \tilde\ell = \mathbb{E}_k[\bar\ell_k], \qquad \tilde\ell - \ell = -\textrm{Cov}_k\Bigl(\frac{n_k}{\bar n}, \bar\ell_k\Bigr)$$

- $\ell$ 给这一步每一个有效目标相同的权重，无论这一步如何划分；$\tilde\ell$ 让每个微批量报告自己的平均。
- 它们相差大小与损失的协方差：大小相等时为零，当小的微批量是难的那些时 $\tilde\ell$ 偏高。
- 1,024 个目标在 3.0，300 个在 4.0：$\ell = 3.23$，$\tilde\ell = 3.50$。300 个词元中的每一个得到了 3.4 倍的权重。
:::

::: {.slide title="累积求和，一次除以全局计数"}
[损失]{.kicker}

八个微批量，300 到 1,024 个目标，fp64 下的随机 logit：累积的和对照对所有词元的一次遍历，均值的均值对照协方差。

@!data-path-token-weighting

::: {.d2l-note .warn}
给损失也加掩码，而不只是给注意力。EOS 之后的目标是一篇不相关文档的第一个词元，被设为 $-100$；否则模型必须从另一页的最后一个位置猜出这一页的第一个词。
:::
:::

::: {.slide title="分块使 logit 离开峰值内存"}
[损失]{.kicker}

8 个长度为 1,024 个词元的窗口、32,768 个片段上的 logit 占 $8 \cdot 1{,}024 \cdot 32{,}768 \cdot 4$ 字节，即 fp32 下的 1 GiB：大约是宽度 384 的一层隐藏状态的 85 倍，而反向传播持有若干份拷贝。

@!data-path-chunked-memory

::: {.d2l-note}
`chunked_lm_loss` 一次计算一块位置的 logit，保留两个和，并在反向传播中重算每一块。这是只对输出层的激活检查点，代价是再走一遍它。
:::
:::

::: {.slide title="状态是一个整数的流"}
[可恢复的流]{.kicker}

批量从步号计算，步与步之间什么都不记住。

@-data-path-packed-stream[17-23]

::: {.d2l-note .rule}
窗口下标的置换以（种子，轮）为种子。第 $t$ 步取条目 $tG$ 到 $(t+1)G - 1$，秩 $r$ 取该片中位置为 $r$ 模秩数的每一个条目。状态是一个计数，与种子、跳过的步以及文件布局的哈希一起保存。
:::
:::

::: {.slide title="恢复、弹性、跳过与布局检查"}
[可恢复的流]{.kicker}

- **恢复：** 在第 37 步停下的流，被恢复进一条用错误种子创建的流，状态覆盖它。
- **弹性：** 一步的全局批量不依赖于秩的数目；只有它在它们之间的划分依赖于秩的数目。
- **跳过：** 一个造成损害的批量用它的步号去掉，后面的步向前挪一。
- **布局：** 为另一种窗口长度保存的状态被拒绝。

@!data-path-resume
:::

::: {.slide title="若干秩：在反向之前全归约计数"}
[数据并行]{.kicker}

DDP 对各秩的梯度取平均。一个用它自己的有效目标计数去除的秩，贡献给均值的均值。令 $s_r$ 为秩 $r$ 的求和损失，$R$ 为秩数，全局计数 $n = \sum_r n_r$，每个秩反向传播 $R s_r / n$：

$$\frac{1}{R} \sum_r \nabla \frac{R\, s_r}{n} = \nabla \frac{\sum_r s_r}{n}.$$

因子 $R$ 抵消 DDP 的平均；代价是每个秩一次整数的全归约。两个模拟秩，分别有 1,000 和 300 个目标：

@!data-path-ddp
:::

::: {.slide title="四条流水线下的每秒有用词元"}
[测量]{.kicker}

::: {.cols .vc}
::: {.col}
- 一块 RTX 4090 上 2,500 万参数的解码器，每步 65,536 个位置；50 步上的中位数和四分位数。
- **填充**在 $T = 1{,}024$ 处浪费 38% 的位置，在 4,096 处浪费 78%，因此打包给出 1.6 倍和超过 4 倍的每秒有用词元。
- **稠密掩码：** 在 1,024 处慢四分之一，在 4,096 处慢超过一半。
- **块掩码：** 这次运行里在 1,024 处慢 2%，在 4,096 处没有可测的代价。
:::

::: {.col .fig}
@!data-path-throughput[out=2]
:::
:::
:::

::: {.slide title="用对的计算核，掩码几乎免费"}
[测量]{.kicker}

@!data-path-throughput[out=1]

::: {.d2l-note}
稠密掩码把峰值内存从大约 7 GiB 抬到 10 和 19 GiB，正如一张覆盖窗口全部 $T^2$ 个对的表会做的那样。打包，在 GPU 上用块掩码，并把稠密掩码留给测试。流本身占用不到一步的 1%。
:::
:::

::: {.slide title="无掩码模型仍在读它的邻居"}
[有掩码与无掩码的训练]{.kicker}

::: {.cols .vc}
::: {.col}
- 三个配对随机种子、2,500 万个词元：损失差有两种符号。**没有高于大约 0.1 奈特的效应**；更小的分辨不出来。
- **泄漏：** 对能看见其他文档的查询，放在其他文档更早词元上的注意力权重。均匀注意力会在那里放 0.67（虚线）。
- 第 1 块泄漏均匀份额的大约十分之九，第 7 块大约七分之一。其他文档是更远的键，因此对近期文本的口味可能解释这一下降。
- softmax 不能给出零权重；掩码用一行去掉泄漏。
:::

::: {.col .fig}
@!data-path-leak[out=2]
:::
:::
:::

::: {.slide title="检查：三道快速计算"}
[检查]{.kicker}

1. 一篇 513 个词元的文档被打包进长度为 1,024 的窗口。它被切开的可能性有多大？一篇 3,000 个词元的文档呢？
2. 两个秩持有 1,000 和 300 个有效目标，求和损失为 $s_0$ 和 $s_1$。每个秩反向传播哪个损失？
3. 一次在两块 GPU 上的运行在第 100 步死掉，并在四块上恢复。第 100 步训练哪些窗口？

::: {.d2l-note .fragment .fade-up}
**答案。** (1) $512/1{,}024 = 1/2$；必然，因为 $m - 1 \geq T$。
(2) $2 s_r / 1{,}300$：求和损失乘以秩数，再除以全局计数。(3) 与计划相同的 $G$ 个窗口；只有它们在各秩之间的划分改变。
:::
:::

::: {.slide title="小结：路径的每一部分及其测试"}
[要点]{.kicker}

| 部分 | 规则 | 检查 | 测得 |
|---|---|---|---|
| 文档掩码 | 同一文档并且不更晚 | 打包的 logit 等于独自的 logit | 作为块掩码至多百分之几，作为稠密掩码是吞吐量的四分之一到超过一半 |
| 位置 | 在每篇文档处重启 | 学到的表需要，RoPE 不需要 | 学到的表没有它时 logit 改变 0.5 |
| 损失 | 对有效目标求和，除以全局计数 | 累积等于一次遍历；均值的均值偏了 $-\textrm{Cov}$ | 两批量情形里 3.23 对 3.50 |
| 分块损失 | 一次一块位置的 logit | 相同的损失和梯度 | 0.7 GiB 代替 3 GiB |
| 流 | 从文件、种子和步计算批量 | 恢复、任意数目的秩、跳过 | 不到一步的 1% |
| 打包 | 固定网格上的窗口 | 从长度预言切开份额 | 填充的 1.6 倍到超过 4 倍的有用词元 |
:::
