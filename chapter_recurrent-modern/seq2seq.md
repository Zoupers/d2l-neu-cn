# 序列到序列学习（Sequence-to-Sequence Learning）
:label:`sec_seq2seq`

前几章的语言模型（language model）延续的是单条序列（sequence）：读入文本，预测下一个词元（token）。许多任务要把一条序列映射到另一条长度不同的序列，位置之间并不一一对齐（alignment）：译者读入一句英语、写出一句法语，或者语音识别器把一段音频转写成词。翻译是 2014 年神经网络（neural network）第一次与基于短语的统计系统比肩的那项基准（benchmark） :cite:`Sutskever.Vinyals.Le.2014,Cho.Van-Merrienboer.Gulcehre.ea.2014`。它们的架构很简单：一个循环网络（recurrent network）读入源序列，另一个写出目标序列，中间传递的是单个固定宽度的状态（state）向量（vector）。

这个设计的后继你已经见过，即交叉注意力（cross-attention）（:numref:`chap_attention`）和 Transformer 编码器–解码器（encoder–decoder）（:numref:`sec_transformer`），发明它们就是为了绕开那个单向量瓶颈（bottleneck）。为什么在这里重访 2014 年的设计？因为那个瓶颈正是本章的中心问题：后面各节的每一个循环模型，都把过去压缩进一个固定大小的状态。这里我们建立编码器–解码器这一抽象，以及标准的词面翻译指标（`chrF` 与 `BLEU`），再在字符串反转（string reversal）基准上直接测量：输入变长时，单个固定状态向量能携带多少信息。

```{.python .input #seq2seq-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #seq2seq-imports}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #seq2seq-encoder-decoder-models-for-sequence-transduction-1}
%%tab pytorch, jax
import collections
```

## 编码器–解码器抽象（The Encoder--Decoder Abstraction）
:label:`sec_encoder-decoder`

把一条序列映射到另一条长度可变的序列（*序列到序列学习*，或称*序列转导*（sequence transduction）），自然分成两个模块（module）（:numref:`fig_encoder_decoder`）：*编码器*吃进源序列，把它摘要成一个状态；*解码器*吃进那个状态，一次一个词元地生成目标序列。解码器关于源序列所学到的一切，都必须穿过那个状态。

![编码器–解码器架构：编码器把源序列读成一个状态，解码器从该状态生成目标序列。](../img/mdl-modernrnn-encoder-decoder.svg)
:label:`fig_encoder_decoder`

给定源序列 $x_1, \ldots, x_T$ 与目标序列 $y_1, \ldots, y_{T'}$（$T'$ 不必等于 $T$），解码器像语言模型一样，把条件概率自回归（autoregressive）地分解开（:numref:`sec_language-model`），只是每一个因子还以编码器状态 $\mathbf{c}$ 为条件：

$$P(y_1, \ldots, y_{T'} \mid x_1, \ldots, x_T) = \prod_{t'=1}^{T'} P(y_{t'} \mid y_1, \ldots, y_{t'-1}, \mathbf{c}).$$
:eqlabel:`eq_seq2seq_conditional`

注意源序列在右边消失了，只留下 $\mathbf{c}$：这个等式成立，仅当 $\mathbf{c}$ 保留了解码器将会需要的、关于源序列的一切。训练（training）时，我们在教师强制（teacher forcing）下最小化下一个词元的交叉熵（cross-entropy）（:numref:`subsec_teacher-forcing`），喂进去的是真实的前一个目标词元；推理（inference）时，解码器把自己发出的词元送回去，直到产生序列结束词元。

2014 年有两组人提出了这个循环设计。:citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014` 用门控循环单元（gated recurrent unit, GRU）编码器–解码器（:numref:`sec_gru`），在统计翻译系统内部给短语对打分；:citet:`Sutskever.Vinyals.Le.2014` 则用经由单个向量相连的深层长短期记忆（long short-term memory, LSTM），把英语端到端（end-to-end）地译成法语。值得注意的是，Sutskever 等人把源句子*反向*喂给编码器，使译文开头的词与对应的源词只隔几个循环步——梯度（gradient）路径因此变短，状态必须容纳的信息总量却并不改变。

循环的编码器和解码器后来被 Transformer 取代（例如用于语音的 Whisper :cite:`radford2023whisper`，以及视觉–语言描述模型），但编码器–解码器这一抽象留了下来。:numref:`sec_transformer` 里变掉的是：传给解码器的状态，成了源序列每个词元一个向量的一条序列，而不再是整个源序列共用的单个向量。这里我们保留 2014 年的单向量状态，因为它的容量（capacity）上限正是我们要测的量。

## 给翻译打分（Scoring Translations）
:label:`sec_translation-scoring`

人工评估太慢，放不进训练循环，因此机器翻译（machine translation）模型靠与参考译文（reference translation）的词面 $n$ 元语法（$n$-gram）重叠来打分。2014 年的论文报告的是 BLEU；现代评估基准则建议改用字符级的 chrF :cite:`Popovic.2015,Kocmi.Federmann.Grundkiewicz.ea.2021`。这里两种都实现[，并在 :numref:`sec_lm_scoring` 中复用]{.content-visible when-profile="staging"}。

**chrF** 比较字符 $n$ 元语法（空格去掉），阶取 $n = 1, \ldots, 6$，从而避开对分词（tokenization）的敏感，并给共享的词干，或差一点对上的屈折变化，记上部分分数。对每个阶 $n$，精确率（precision）是候选 $n$ 元语法出现在参考译文里的比例，召回率（recall）是参考译文的 $n$ 元语法出现在候选里的比例（用多重集交集 `p & r`，使重复的 $n$ 元语法被截断（clip）在参考译文的计数上）。把六个阶的精确率和召回率各自平均，得到 $P$ 与 $R$，chrF 计算 $F_\beta$ 分数：

$$F_\beta = \frac{(1 + \beta^2)\, P R}{\beta^2 P + R}.$$

$\beta = 2$ 时，召回率比精确率更重。

```{.python .input #seq2seq-chrf}
%%tab pytorch, jax
def chrf(pred, label, n=6, beta=2):  #@save
    """chrF (Popovic, 2015): character n-gram F-score."""
    def ngrams(s, k):
        s = s.replace(' ', '')
        return collections.Counter(s[i:i + k] for i in range(len(s) - k + 1))
    prec = rec = 0.0
    for k in range(1, n + 1):
        p, r = ngrams(pred, k), ngrams(label, k)
        overlap = sum((p & r).values())
        if sum(p.values()) and sum(r.values()):
            prec += overlap / sum(p.values())
            rec += overlap / sum(r.values())
    prec, rec = prec / n, rec / n
    if prec + rec == 0:
        return 0.0
    return (1 + beta**2) * prec * rec / (beta**2 * prec + rec)
```

**BLEU** :cite:`Papineni.Roukos.Ward.ea.2002` 测量截断后的词 $n$ 元语法精确率 $p_n$（$n = 1, \ldots, k$），再把它们的加权几何平均乘上一个*简短惩罚*（brevity penalty），使又短、精确率又高的片段无法借此抬高分数：

$$\text{BLEU} = \exp\!\left(\min\!\left(0, 1 - \frac{\text{len}_{\text{label}}}{\text{len}_{\text{pred}}}\right)\right) \prod_{n=1}^{k} p_n^{1/2^n}.$$
:eqlabel:`eq_bleu`

因为它是乘积，任意一阶 $n \le k$ 上只要有一个精确率 $p_n = 0$，句子级 BLEU 就被打成 $0$。（标准的语料级 BLEU 把 $n \le 4$ 的各阶按 $1/4$ 等权，并在整个测试集上汇总计数；零计数在那里很少见。）

```{.python .input #seq2seq-bleu}
%%tab pytorch, jax
def bleu(pred_seq, label_seq, k):  #@save
    """Compute the BLEU."""
    pred_tokens, label_tokens = pred_seq.split(' '), label_seq.split(' ')
    len_pred, len_label = len(pred_tokens), len(label_tokens)
    score = math.exp(min(0, 1 - len_label / len_pred))
    for n in range(1, min(k, len_pred) + 1):
        num_matches, label_subs = 0, collections.defaultdict(int)
        for i in range(len_label - n + 1):
            label_subs[' '.join(label_tokens[i: i + n])] += 1
        for i in range(len_pred - n + 1):
            if label_subs[' '.join(pred_tokens[i: i + n])] > 0:
                num_matches += 1
                label_subs[' '.join(pred_tokens[i: i + n])] -= 1
        score *= math.pow(num_matches / (len_pred - n + 1), math.pow(0.5, n))
    return score
```

为了看这两个指标在单句上如何分道扬镳，我们给三份候选打分：一份逐字拷贝，一处近似错误（near miss）——六个词里的第三个词屈折写错——以及一句成立的同义改写（paraphrase）。六个词的句子里，每一个 4 元语法都碰到第三个词，因此近似错误上 $p_4 = 0$，$k = 4$ 的 BLEU 变成零，而 chrF 只损失与那个多出来的 *s* 重叠的字符 $n$ 元语法。

```{.python .input #seq2seq-scoring-translations-1}
%%tab pytorch, jax
reference = 'we will visit our grandparents tomorrow'
candidates = {'copy': reference,
              'near miss': 'we will visits our grandparents tomorrow',
              'paraphrase': 'we are going to see our grandparents tomorrow'}
for name, candidate in candidates.items():
    print(f'{name:10s}  chrF {chrf(candidate, reference):.2f}  '
          f'BLEU {bleu(candidate, reference, k=4):.2f}')
```

近似错误的 chrF 为 0.91、BLEU 为 0.00；保住了意思的同义改写，chrF 为 0.67、BLEU 为 0.00。两个指标数的都是表面重叠，不是语义，因此现代评估把 chrF（或用于历史比较的语料级 sacreBLEU :cite:`Post.2018`）与学到的神经评估器配在一起，例如 COMET :cite:`Rei.Stewart.Farinha.ea.2020`，或大语言模型（large language model, LLM）评判。

## 固定状态的瓶颈（The Fixed-State Bottleneck）

一条输入序列，有多少能穿过单个状态向量？自然语言把长度和句法上的罕见缠在一起，所以我们用 :numref:`subsec_reversal-task` 的合成字符串反转基准，把状态容量单独隔出来：反转一条随机字符串，它由 $T$ 个从 16 个符号的字母表里均匀抽取的独立字母组成。字母相互独立，已经解出的字母对下一个字母提供的信息就是零——每一个字母都必须穿过编码器的最终状态 $\mathbf{c}$。反转也自然地把编码器的最后一个词元最先交给解码器，与 Sutskever 等人把输入反转之后的顺序一致。

每个小批量（minibatch）都抽取新的随机字符串。`Reversal` 把源字符串，以及右移后的反转目标（前面冠一个起始词元 `V`），装进同一个张量（tensor）`X`，交给 `d2l.train_steps`。

```{.python .input #seq2seq-the-fixed-state-bottleneck-1}
%%tab pytorch
class Reversal:
    """Fresh batches of random strings and their reversals."""
    def __init__(self, length, batch_size=128, num_letters=16):
        self.length, self.batch_size = length, batch_size
        self.num_letters = num_letters

    def batch(self, batch_size):
        V = self.num_letters  # Letters 0 to V - 1; V is the start token
        src = torch.randint(0, V, (batch_size, self.length),
                            device=d2l.try_gpu())
        tgt = src.flip(1)
        dec_in = torch.cat([torch.full_like(tgt[:, :1], V), tgt[:, :-1]], 1)
        return torch.cat([src, dec_in], 1), tgt

    def train_dataloader(self):
        while True:
            yield self.batch(self.batch_size)
```

```{.python .input #seq2seq-the-fixed-state-bottleneck-1}
%%tab jax
class Reversal:
    """Fresh batches of random strings and their reversals."""
    def __init__(self, length, batch_size=128, num_letters=16):
        self.length, self.batch_size = length, batch_size
        self.num_letters = num_letters

    def batch(self, batch_size, key):
        V = self.num_letters  # Letters 0 to V - 1; V is the start token
        src = jax.random.randint(key, (batch_size, self.length), 0, V)
        tgt = src[:, ::-1]
        dec_in = jnp.concatenate([jnp.full_like(tgt[:, :1], V),
                                  tgt[:, :-1]], 1)
        return jnp.concatenate([src, dec_in], 1), tgt

    def train_dataloader(self):
        key = d2l.get_key()
        while True:
            key, subkey = jax.random.split(key)
            yield self.batch(self.batch_size, subkey)
```

按原始比特数，16 个等概率字母里的每一个携带 $\log_2 16 = 4$ 比特，因此长度为 $T$ 的字符串携带 $4T$ 比特（$T = 8$ 时 32 比特；$T = 64$ 时 256 比特）。原则上，64 个单精度浮点数占 2,048 比特，容得下 512 个字母。一个训练好的 GRU，实际上能经由 64 个或 256 个浮点数，装进并取出多少个字母？

按照 :numref:`fig_seq2seq_details` 与 :citet:`Cho.Van-Merrienboer.Gulcehre.ea.2014`，GRU 编码器的最终状态 $\mathbf{c}$ 既用来初始化 GRU 解码器（$\mathbf{s}_0 = \mathbf{c}$），又在每一个解码步拼到输入嵌入（embedding）上：

$$\mathbf{s}_{t'} = g(y_{t'-1}, \mathbf{c}, \mathbf{s}_{t'-1}).$$
:eqlabel:`eq_seq2seq_s_t`

![反转任务上展开（unrolled）的 GRU 编码器–解码器。编码器读入源序列；最终状态 $\mathbf{c}$ 启动解码器，并进入解码的每一步。解码器读的是反转字符串，跟在起始词元后面、向右移了一位，并预测这条反转字符串。](../img/mdl-modernrnn-seq2seq.svg)
:label:`fig_seq2seq_details`

```{.python .input #seq2seq-the-fixed-state-bottleneck-2}
%%tab pytorch
class Reverser(nn.Module):
    """A GRU encoder whose final state starts and conditions a GRU decoder."""
    def __init__(self, num_letters, num_hiddens, num_inputs=32):
        super().__init__()  # One more embedding: the start token
        self.embedding = nn.Embedding(num_letters + 1, num_inputs)
        self.encoder = nn.GRU(num_inputs, num_hiddens, batch_first=True)
        self.decoder = nn.GRU(num_inputs + num_hiddens, num_hiddens,
                              batch_first=True)
        self.head = nn.Linear(num_hiddens, num_letters)
        d2l.init_lecun(self)
        nn.init.normal_(self.embedding.weight, std=num_inputs ** -0.5)

    def forward(self, X):  # X: the source, then the decoder input
        src, dec_in = X.chunk(2, dim=1)
        _, c = self.encoder(self.embedding(src))  # (1, batch, num_hiddens)
        context = c[0, :, None].expand(-1, dec_in.shape[1], -1)
        dec_X = torch.cat([self.embedding(dec_in), context], -1)
        return self.head(self.decoder(dec_X, c)[0])
```

```{.python .input #seq2seq-the-fixed-state-bottleneck-2}
%%tab jax
class Reverser(nnx.Module):
    """A GRU encoder whose final state starts and conditions a GRU decoder."""
    def __init__(self, num_letters, num_hiddens, num_inputs=32, *, rngs):
        lecun = {'recurrent_kernel_init': nnx.initializers.lecun_normal()}
        self.embedding = nnx.Embed(num_letters + 1, num_inputs, rngs=rngs,
            embedding_init=nnx.initializers.normal(num_inputs ** -0.5))
        self.encoder = nnx.RNN(nnx.GRUCell(
            num_inputs, num_hiddens, rngs=rngs, **lecun), return_carry=True)
        self.decoder = nnx.RNN(nnx.GRUCell(
            num_inputs + num_hiddens, num_hiddens, rngs=rngs, **lecun))
        self.head = nnx.Linear(num_hiddens, num_letters, rngs=rngs)

    def __call__(self, X):  # X: the source, then the decoder input
        src, dec_in = jnp.split(X, 2, axis=1)
        c, _ = self.encoder(self.embedding(src))  # (batch, num_hiddens)
        context = jnp.broadcast_to(c[:, None], (*dec_in.shape, c.shape[-1]))
        dec_X = jnp.concatenate([self.embedding(dec_in), context], -1)
        return self.head(self.decoder(dec_X, initial_carry=c))
```

每个模型用 AdamW 训练 1,000 步，小批量是 128 条新字符串，学习率从 $3 \times 10^{-3}$ 余弦衰减（cosine decay）到零（`d2l.LMOptimizer` 与 `d2l.train_steps`），与 :numref:`sec_transformer` 一致。我们在教师强制下，用 1,000 条新字符串评估逐字母准确率（accuracy）：字母相互独立，喂入真实的前一个词元并不会泄漏下一个目标字母，同时也避免早期的解码错误干扰对状态容量的测量。

```{.python .input #seq2seq-the-fixed-state-bottleneck-3}
%%tab pytorch
def reversal_accuracy(num_hiddens, length):
    """Train a fresh model for 1,000 steps; return its per-letter accuracy."""
    data = Reversal(length)
    model = Reverser(data.num_letters, num_hiddens).to(d2l.try_gpu())
    optimizer = d2l.LMOptimizer(model, lr=3e-3, num_steps=1000, warmup=0,
                                weight_decay=0.0)
    d2l.train_steps(model, data, optimizer, 1000)
    X, Y = data.batch(1000)
    with torch.inference_mode():
        return (model(X).argmax(-1) == Y).float().mean().item()
```

```{.python .input #seq2seq-the-fixed-state-bottleneck-3}
%%tab jax
def reversal_accuracy(num_hiddens, length):
    """Train a fresh model for 1,000 steps; return its per-letter accuracy."""
    data = Reversal(length)
    model = Reverser(data.num_letters, num_hiddens,
                     rngs=nnx.Rngs(d2l.get_key()))
    optimizer = d2l.LMOptimizer(model, lr=3e-3, num_steps=1000, warmup=0,
                                weight_decay=0.0)
    d2l.train_steps(model, data, optimizer, 1000)
    X, Y = data.batch(1000, d2l.get_key())
    return float((model(X).argmax(-1) == Y).mean())
```

状态宽度取 64 和 256，长度取 $T \in \{8, 16, 32, 64\}$，各跑两个随机种子（seed）（随机猜中的准确率是 $1/16 \approx 0.06$）。

```{.python .input #seq2seq-the-fixed-state-bottleneck-4}
%%tab pytorch, jax
lengths, widths = (8, 16, 32, 64), (64, 256)
print('width' + ''.join(f'{f"T = {T}":>12}' for T in lengths))
for num_hiddens in widths:
    row = [[reversal_accuracy(num_hiddens, T) for _ in range(2)]
           for T in lengths]
    print(f'{num_hiddens:5d}' + ''.join(f'   {a:.2f}/{b:.2f}' for a, b in row))
```

宽度为 64 时，准确率从 $T = 8$ 的 0.99 降到 $T = 16$ 的大约 0.73，再降到 $T = 64$ 的 0.26–0.27。把状态宽度翻两番、加到 256，能把准确率一直到 $T = 16$ 都保持在 0.99，并在 $T = 64$ 找回大约一半的字母。即便如此，有效容量也只是原始浮点比特的一小部分：在 $T = 16$，字符串只携带 64 比特（宽度 64 时，每个状态浮点数 1 比特），却仍有四分之一的字母丢掉。再者，让状态宽度与序列长度成比例地放大，仍然在退步（宽度 64 上 $T = 8$ 达到 0.99，宽度 256 上 $T = 32$ 只到约 0.80），因为网络还得把靠前的字母送过一条更长的非线性（nonlinear）循环更新链。

神经机器翻译在 2014 年撞上了同一个瓶颈 :cite:`Cho.Van-Merrienboer.Bahdanau.ea.2014`，于是 :citet:`Bahdanau.Cho.Bengio.2014` 引入交叉注意力，让解码器能回头看每一个编码器状态（:numref:`sec_attention-scoring-functions`，:numref:`sec_transformer`）——300 步之内就把长度为 12 的反转做对，代价是一份随输入长度线性增长的缓存（cache）。本章剩下的部分走的是互补的那条路：保持固定大小的状态，使它能够并行（parallel）地训练，把它从向量扩展成键值（key–value）矩阵记忆，最后再与一小部分注意力（attention）层合在一起。

## 小结

编码器–解码器架构把可变长度的源序列映射到可变长度的目标序列：把源序列摘要成编码器状态 $\mathbf{c}$，再让自回归解码器以 $\mathbf{c}$ 为条件。翻译质量通常用字符 $n$ 元语法的重叠（chrF）来衡量，或用带简短惩罚的词 $n$ 元语法精确率（BLEU），再辅以学到的语义指标。在合成的字符串反转上，单个固定宽度的 GRU 状态向量随序列变长迅速变差，每个状态坐标存下的有效比特远少于 1。这同时推动了注意力机制（attention mechanism），以及本章其余部分要建立的、结构化的、容量更高的循环状态。

## 练习

1. **BLEU 对上 chrF。** 用 `bleu` 给近似错误和同义改写在 $k = 1, 2, 3, 4$ 上打分，并从 $n$ 元语法的计数解释每一个值。然后构造一个候选，使 chrF 与 BLEU 在任一方向上分歧尽可能大，并说明这个候选利用了每个指标的哪一条性质。
1. **穿过状态的比特。** 本节的计数论证说：$N$ 个各有 $b$ 比特的数，至多取 $2^{Nb}$ 个值。
    1. 证明：要无差错地反转 16 个字母上、每一个长度为 $T$ 的字符串，需要 $Nb \ge 4T$。
    1. 令 $p$ 为解码器的逐字母准确率，测量方式与本节相同，输入用的是正确的前一个字母。用 Fano 不等式（Fano's inequality）（:numref:`subsec_mdl-fano`）和互信息（mutual information）的链式法则（chain rule）证明：关于这条字符串，至少有
       $T\,(4 - H_\textrm{b}(1 - p) - (1 - p)\log_2 15)$
       比特穿过了 $\mathbf{c}$，其中 $H_\textrm{b}$ 是以比特计的二元熵（binary entropy）。
    1. 对表里的每一格算出这个下界，并与 $32N$ 比较。训练好的编码器在每个数上用了多少比特？这个数依赖 $T$ 吗？
    1. 在每个长度上，把宽度为 64 的模型再训练到四倍时长。哪些长度增益最大？随长度的下跌消失了吗？你的答案说明，设下限制的是状态，还是训练？
1. **把 Sutskever 的技巧撤掉。** 我们的反转任务，已经是 Sutskever 等人把源序列反转之后的那种布局：最先要写的字母，是最后读到的那个。把这个技巧撤掉：把源序列反向喂给编码器，使解码器必须按编码器读入的顺序把字符串抄出来。
    1. 对每个字母，在反转和抄写里各数一遍：读到它和写出它之间隔了多少步。哪个任务的平均依赖更短？哪个任务的最短那一条依赖更短？
    1. 在宽度 64、$T = 16$ 上训练两个任务，测量总体准确率，以及每个输出位置上的准确率。哪个任务更好学？这与 :citet:`Sutskever.Vinyals.Le.2014` 主张把源序列反转的论证一致吗？
1. **每一步都给上下文。** 像 Sutskever 等人那样，只把上下文（context）$\mathbf{c}$ 当作解码器的初始状态传入，而不在每一步都当作输入。各个长度上的准确率会怎样变？对一个小模型，把上下文重复送进去为什么可能有帮助？

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1062)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/18022)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §12.2]{.kicker}

序列到序列学习与固定状态的瓶颈（Sequence-to-Sequence Learning and the Fixed-State Bottleneck）<br>**编码器–解码器抽象 · chrF 与 BLEU 打分 · 字符串反转 · 有效比特容量**
:::
:::

::: {.slide title="从单流预测到序列转导（From Single-Stream Prediction to Sequence Transduction）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **未对齐的转导：** 翻译、语音识别和摘要（summarization）把源序列 $x_{1:T}$ 映到目标序列 $y_{1:T'}$，$T' \neq T$，重排也不是单调的。
- **2014 年的瓶颈设计：** 编码器循环神经网络（recurrent neural network, RNN）把 $x_{1:T}$ 压成一个固定向量 $\mathbf{c} \in \mathbb{R}^d$，解码器循环神经网络由此生成 $y_{1:T'}$。
- **为什么要测量它：** 它给出单个循环向量确切的比特容量。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-transduction-bottleneck
:::
:::
:::

::: {.slide title="编码器–解码器架构（The Encoder–Decoder Architecture）"}
[架构抽象]{.kicker}

![](../img/mdl-modernrnn-encoder-decoder.svg){.nostretch width=86%}

- **编码器模块：** 吃进任意长度 $T$ 的源词元 $x_1, \ldots, x_T$，产生一个固定维的摘要状态 $\mathbf{c}$。
- **解码器模块：** 吃进 $\mathbf{c}$，一步一个词元地生成目标 $y_1, \ldots, y_{T'}$，直到发出序列结束词元。

::: {.d2l-note .rule}
**信息瓶颈不变量：** 解码器关于源序列所知的一切，都必须穿过状态 $\mathbf{c}$。
:::
:::

::: {.slide title="作为带条件自回归模型的解码器（The Decoder as a Conditioned Autoregressive Model）"}
[概率表述]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(y_{1:T'} \mid x_{1:T}) = \prod_{t'=1}^{T'} P(y_{t'} \mid y_{<t'}, \mathbf{c})$$

- **充分统计量（sufficient statistic）假设：** 仅当 $\mathbf{c}$ 留住了 $y_{1:T'}$ 需要的每一处源序列细节时，这个分解才成立。
- **训练与推理：** 在真实前缀上用**教师强制**并行训练；自回归解码，直到 `<eos>`。
:::

::: {.col .fig}
@fig:ch12-mrnn-conditioned-decoder
:::
:::
:::

::: {.slide title="2014 年神经机器翻译的突破（The 2014 Neural Machine Translation Breakthrough）"}
[历史背景]{.kicker}

::: {.cols .vc}
::: {.col}
- **Cho 等人与 Sutskever 等人（2014）：** 提出用 GRU 给短语打分，以及经由单个向量 $\mathbf{c}$ 的 4 层 LSTM 英$\to$法翻译。
- **源序列反转的技巧：** 喂入 $x_T, \ldots, x_1$，使 $x_1$ 紧挨 $y_1$，把开头的滞后从 $T+1$ 步砍到 2 步。
- **20 词之墙：** 句子一超过 $20$–$30$ 个词，质量仍然崩溃。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-sutskever-reversal
:::
:::
:::

::: {.slide title="词面评估：字符 n 元语法 F 分数（chrF）（Lexical Evaluation: Character N-Gram F-Score (chrF)）"}
[翻译指标]{.kicker}

::: {.cols .vc}
::: {.col}
$$F_\beta = \frac{(1 + \beta^2)\, P R}{\beta^2 P + R}, \qquad \beta = 2$$

- **字符 $1\ldots 6$ 元语法：** 去掉空格，计数字符子串，奖励共享的词干，而且不依赖分词器（tokenizer）。
- **偏重召回（$\beta = 2$）：** 把候选计数截断在参考计数上（`p & r`），召回率的权重是精确率的 $4\times$。
:::

::: {.col .fig}
@fig:ch12-mrnn-chrf-pipeline
:::
:::
:::

::: {.slide title="词 n 元语法精确率与简短惩罚（BLEU）（Word N-Gram Precision and Brevity Penalty (BLEU)）"}
[翻译指标]{.kicker}

::: {.cols .vc}
::: {.col}
$$\text{BLEU} = \exp\!\left(\min\!\left(0, 1 - \frac{\text{len}_{\text{label}}}{\text{len}_{\text{pred}}}\right)\right) \prod_{n=1}^{k} p_n^{w_n}$$

- **简短惩罚（BP）：** 对那些过短、想靠 1 元语法精确率抬高分数的候选，施以指数惩罚。
- **零匹配很脆：** 任意一个 $p_n = 0$，都会让整个句子级 BLEU 的乘积塌成 $0$。
:::

::: {.col .fig}
@fig:ch12-mrnn-bleu-formula
:::
:::
:::

::: {.slide title="陷阱：句子级 BLEU 归零，以及同义改写（Pitfall: Sentence-Level BLEU Zeroes vs. Paraphrases）"}
[指标的失效模式]{.kicker}

在 6 个词的参考译文 `'we will visit our grandparents tomorrow'` 上，比较 `chrF` 和句子级 `BLEU`（$k = 4$）：

@!seq2seq-scoring-translations-1

- **近似错误（第 3 个词是 `'visits'`）：** 6 个词的句子里只有三个词 4 元语法（`1..4`、`2..5`、`3..6`），而且*每一个*都含第 3 个词——于是 $p_4 = 0$ 把 BLEU 打成 **$0.00$**，`chrF` 仍给出 **$0.91$**。
- **语义上的同义改写（`'are going to see'`）：** BLEU 为 **$0.00$**，`chrF` 为 **$0.67$**——比那个不合语法的近似错误还低。

::: {.d2l-note}
把字符级 `chrF`（或语料级 `sacreBLEU`）与学到的语义评估器配在一起，例如 COMET，或大语言模型评判。
:::
:::

::: {.slide title="用随机字符串反转隔离状态容量（Isolating State Capacity with Random String Reversal）"}
[瓶颈实验]{.kicker}

::: {.cols .vc}
::: {.col}
- **均匀的独立同分布（independent and identically distributed, i.i.d.）字符串（$V = 16$）：** 反转 $T$ 个随机字母（每个字母 $4$ 比特），迫使全部 $4T$ 比特穿过 $\mathbf{c} \in \mathbb{R}^d$。
- **没有语言模型可走的捷径：** 已经解出的字母 $y_{<t'}$ 关于 $y_{t'}$ 的互信息为零。
- **一开始就排好的顺序：** 最后的输入 $x_T$ 最先发出（$y_1 = x_T$），而 $x_1$ 必须存活 $2T$ 步。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-reversal-task
:::
:::
:::

::: {.slide title="字符串反转上展开的 GRU 编码器–解码器（Unrolled GRU Encoder–Decoder on String Reversal）"}
[模型架构]{.kicker}

![](../img/mdl-modernrnn-seq2seq.svg){.nostretch width=85%}

$$\mathbf{s}_{t'} = g(y_{t'-1}, \mathbf{c}, \mathbf{s}_{t'-1}), \qquad \mathbf{s}_0 = \mathbf{c}$$

- 按照 Cho 等人（2014），编码器的最终状态 $\mathbf{c} \in \mathbb{R}^d$ 既初始化 GRU 解码器（$\mathbf{s}_0 = \mathbf{c}$），又在每一个解码步 $t'$ 拼到词元嵌入上，使解码器不必为了记住 $\mathbf{c}$ 去花状态容量。
:::

::: {.slide title="信息论上的容量，对上学到的装填（Information-Theoretic Capacity vs. Learned Packing）"}
[比特计数]{.kicker}

::: {.cols .vc}
::: {.col}
- **硬件上的原始比特，对上字符串的熵（entropy）：** $d = 64$ 的 `float32` 向量持有 $2{,}048$ 个原始比特，而 $T \in \{8, 16, 64\}$ 个字母只需要 $32, 64, 256$ 比特（每个浮点数 $0.5$ 到 $4.0$ 比特）。
- **教师强制下的探测：** 测量梯度下降（gradient descent）实际往 $\mathbf{c}$ 里装填了多少比特，而不把推演（rollout）的误差一层层叠上去。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-bit-budget-bars
:::
:::
:::

::: {.slide title="不同长度与宽度上的经验容量（Empirical State Capacity Across Lengths and Widths）"}
[反转基准的结果]{.kicker}

$1{,}000$ 步 AdamW 之后，在 $1{,}000$ 条新字符串上的逐字母、教师强制准确率（批量大小 $128$，每格两个种子；随机猜中 $= 1/16 \approx 0.06$）：

@!seq2seq-the-fixed-state-bottleneck-4
:::

::: {.slide title="为什么训练好的循环状态每个浮点数装不满 1 比特（Why Trained Recurrent States Pack Under 1 Bit/Float）"}
[解读这个瓶颈]{.kicker}

反转容量表里，有三点定量的发现特别醒目：

- **过了每个浮点数 0.5 比特就掉得很陡：** 宽度 $d = 64$ 时，准确率从 $T = 8$（每个浮点数 $0.5$ 比特）的 **$0.99$**，降到 $T = 16$（每个浮点数 $1$ 比特）的 **$0.72\text{--}0.74$**，再降到 $T = 64$（每个浮点数 $4$ 比特）的 **$0.26\text{--}0.27$**。
- **更宽的状态把曲线往右推：** 把状态宽度翻两番到 $d = 256$，在 $T = 16$ 仍保持 **$0.99$**，并在 $T = 64$ 找回大约一半的字母（$0.50$–$0.51$）。
- **宽度按比例放大，仍然在退步：** 每个状态浮点数对应的字母数保持不变（$T/d = 1/8$）时，$d = 64$ 的 $T = 8$ 达到 $0.99$，而 $d = 256$ 的 $T = 32$ 掉到约 $0.80$，因为靠前的字符必须穿过 $4\times$ 那么多次非线性的 GRU 转移。
:::

::: {.slide title="离开单向量瓶颈的两条路（Two Escape Routes from the Single-Vector Bottleneck）"}
[架构上的岔路]{.kicker}

::: {.cols .vc}
::: {.col}
- **路线 1 — 交叉注意力（第 §{num:chap_transformers} 章）：** 保留全部 $T$ 个编码器状态 $[\mathbf{h}_1, \ldots, \mathbf{h}_T]$，以便精确地动态查找，内存（memory）代价是 $O(T)$。
- **路线 2 — 结构化（structured）状态与矩阵状态（§§{sec_linear-recurrence}–§{num:sec_hybrids}）：** 升级到并行的线性扫描（linear scan）、$d_v \times d_k$ 的外积（outer product）键值矩阵、delta 规则（delta rule）的擦除，以及稀疏的 3:1 注意力混合（hybrid），从而把推理时的状态保持在 $O(1)$。
:::

::: {.col .fig .big}
@fig:ch12-mrnn-two-escape-routes
:::
:::
:::

::: {.slide title="概念检查：n 元语法指标与状态的比特预算（Concept Check: N-Gram Metrics and State Bit Budgets）"}
[检查你的理解]{.kicker}

用下面三个问题检验你的理解：

1. 为什么 $k = 4$ 的句子级 BLEU 给六个词的近似错误 *we will visits our grandparents tomorrow* 打出恰好 $0.0$，尽管六个词里有五个是对的？
2. 测量编码器状态 $\mathbf{c}$ 的容量时，为什么要在教师强制下评估字符串反转的准确率？
3. 若宽度为 $64$ 的编码器，在 $16$ 个字母的字母表上、对长度 $T = 8$ 的随机字符串达到 $100\%$ 的反转准确率，它在每个状态坐标上传输了多少有效比特？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. 六个词的句子里，每一个词 4 元语法都包含第 3 个词，因此写错的 *visits* 使没有一个 4 元语法对得上，$p_4 = 0$，乘积就被打成零。
2. 自由运行着解码时，$t'=1$ 步一个错误词元就会把解码器的循环轨迹带偏，并污染后面的步；随机字母相互独立，教师强制关于 $y_{t'}$ 泄漏的信息为零，同时把 $\mathbf{c}$ 里装了什么单独隔出来。
3. 每个字母携带 $\log_2 16 = 4$ 比特，于是 $8$ 个字母把 $32$ 比特放在 $64$ 个浮点数上：**$0.5\text{ effective bits per float}$**（原始比特有 $32$ 个）。
:::
:::

::: {.slide title="小结：序列到序列学习与容量（Summary: Sequence-to-Sequence Learning and Capacity）"}
[要点]{.kicker}

| 组成部分 / 概念 | 数学形式 | 关键性质 / 限制 |
| :--- | :--- | :--- |
| **编码器** | $\mathbf{c} = f_{\text{enc}}(x_1, \ldots, x_T) \in \mathbb{R}^d$ | 把可变长度的源序列压成固定大小的向量 $\mathbf{c}$ |
| **自回归解码器** | $\prod_{t'=1}^{T'} P(y_{t'} \mid y_{<t'}, \mathbf{c})$ | 假定 $\mathbf{c}$ 留住了目标所需的全部源信息 |
| **chrF 指标** | $F_2 = \frac{5PR}{4P + R}$，作用在字符 $1\ldots 6$ 元语法上 | 对屈折和分词都稳；奖励词干的部分重叠 |
| **BLEU 指标** | $\exp(\min(0, 1 - \ell_{\text{ref}}/\ell_{\text{cand}})) \prod_{n=1}^k p_n^{w_n}$ | 几何乘积在句子级上，只要任一 $p_n = 0$ 就塌成 $0$ |
| **固定向量瓶颈** | $d$ 个浮点数里、随机字符串的 $4T$ 比特 | 训练好的 GRU 装填 $< 1\text{ bit/float}$（$d=64$ 时，从 $T=8 \to 64$，$0.99 \to 0.26$） |
| **架构上的补救** | 交叉注意力（$O(T)$ 缓存）对上矩阵状态（$O(1)$） | 注意力存下全部词元；§{sec_linear-recurrence}–§{num:sec_hybrids} 构建又快、容量又高的状态 |
:::

