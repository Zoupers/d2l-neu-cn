# 词嵌入（Word Embeddings）
:label:`sec_lm_word_embeddings`

:numref:`sec_gpt` 的语言模型（language model）以一张表开头，表里为词表（vocabulary）中的每个词元（token）存一行数。梯度下降（gradient descent）把这张表连同其余一切一起填满，我们却从未问过它的行意味着什么。这里有一个本可以问的问题。*Physician* 和 *doctor* 是不同的词元，训练（training）里没有任何东西说它们可以互换。它们的行最终仍会靠近吗？

训练之前，没有理由认为它们会靠近。查一行，就等于用一个*独热*（one-hot）向量乘这张表：除了该词索引处为 1，其余全是 0。独热向量完全不携带相似度：任意两个不同的词都正交（orthogonal），*doctor* 离 *physician* 与离 *banana* 一样远。行里无论有什么相似度，都是训练放进去的。20 世纪 50 年代，语言学家 Zellig Harris 和 J. R. Firth
:cite:`Harris.1954,Firth.1957` 提出了它可能从何而来：出现在相似上下文（context）里的词，往往意思也相近；用 Firth 的话说，“你应当从一个词所结交的同伴来认识它”。医师和医生结交同样的同伴。两者都给病人看病，都开处方。

这个问题的意义超出词表清单。本章后面，邻近的向量是否意味着相关的事物，决定一次搜索能否找到回答问题的段落；而词向量（word vector）是这一想法的最小情形。本节问的是：学到的词向量记录了文本的哪一种统计量。这是深度学习（deep learning）里少有的、我们可以把答案写下来再加以核对的情形。我们训练 word2vec 的跳元模型（skip-gram）
:cite:`Mikolov.Chen.Corrado.ea.2013,Mikolov.Sutskever.Chen.ea.2013`，它使词向量便宜到可以从数十亿个词里学到。然后我们算出它的得分（score）收敛到什么 :cite:`Levy.Goldberg.2014`，并在一份只有四个不同词的玩具语料库（corpus）上、以及维基百科的一片切片上核对该结果。两种直接从计数计算向量的方法，展示方法的选择有多要紧；而人们对哪些词相近的判断，则充当标尺。本节以任何这样的向量都做不到的事收尾：给一个词两种意思。

```{.python .input #word-embeddings-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #word-embeddings-imports-extras}
%%tab pytorch
import collections
import hashlib
import json
import os
import pandas as pd
import scipy.sparse.linalg
import time
import transformers
from safetensors import safe_open
```

接下来三个单元是准备，初读可以跳到
:numref:`subsec_lm_cooccurrence`。它们固定每种方法共有的东西：两侧各五个词的窗口，以及 100 维的向量，并点出数据的来源。与 :numref:`chap_lm_pretrained` 一样，耗时长的结果被存下来：这里是
:numref:`subsec_lm_we_eval` 的 23 次运行，环境变量
`D2L_RERUN=we-grid` 会在一块 GPU 上大约十分钟内重跑它们。

```{.python .input #word-embeddings-config}
%%tab pytorch
GPU = torch.cuda.is_available()
# A job given a GPU (CUDA_VISIBLE_DEVICES set) must not fall back to the CPU
assert GPU or not os.environ.get('CUDA_VISIBLE_DEVICES'), (
    'a GPU is assigned, but PyTorch sees none')
device = d2l.try_gpu()
ARTIFACTS = {  # measured result: (registered key, file a regeneration writes)
    'we-grid': ('lm-enc-we-grid-v1', 'lm-enc-we-grid.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)  # D2L_RERUN=we-grid regenerates the grid
assert GPU or not RERUN, 'regenerating the grid needs a GPU'
N_WORDS, MIN_COUNT, WINDOW = 3_000_000, 10, 5  # the corpus slice, the window
DIM, K, T_SUB, ALPHA = 100, 5, 1e-4, 0.75  # width, noise words, subsampling
EPOCHS, BATCH, LR = 5, 1024, 2e-3  # SGNS: centers per minibatch, Adam
SEEDS = (0, 1, 2)
TIC = time.time()
print(f'device {device}, RERUN={",".join(sorted(RERUN)) or False}')
```

```{.python .input #word-embeddings-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['wikitext-103-raw-train-0'] = (
    'https://huggingface.co/datasets/Salesforce/wikitext/resolve/'
    'b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-103-raw-v1/'
    'train-00000-of-00002.parquet',
    '3cbc792dfc0eeedf8d7333acdc15a9f536032d9a')
d2l.DATA_HUB['wordsim353'] = (  # Finkelstein et al.'s combined ratings
    'https://raw.githubusercontent.com/piskvorky/gensim/'
    '37f90ec121eb7cd401448a947e80953e0c53ccdc/gensim/test/test_data/'
    'wordsim353.tsv', '5207d1bb6dd863994fa4032f48f149bf28a5468e')
d2l.DATA_HUB['simlex999'] = (
    'https://huggingface.co/datasets/Yuti/SimLex-999/resolve/'
    'e87197824261f272ad1e9c02e32db3144bbeb0ca/data/'
    'train-00000-of-00001.parquet',
    'f3b074e2e08f83aa469f2d05c5b789b5ad2d3c49')
d2l.DATA_HUB['lm-enc-we-grid-v1'] = (  # D2L_RERUN=we-grid, RTX 4090
    d2l.LM_DATA_URL + 'lm-enc-we-grid-v1.json',
    '8c6bc0c598c8493fa407b3662f7a26472522169e')
```

```{.python .input #word-embeddings-glove-hub}
%%tab pytorch
d2l.DATA_HUB['glove.6b.50d'] = (d2l.DATA_URL + 'glove.6B.50d.zip',
                                '0b8703943ccdb6eb788e6f091b8946e82231bc4d')
d2l.DATA_HUB['glove.6b.100d'] = (d2l.DATA_URL + 'glove.6B.100d.zip',
                                 'cd43bfb07e44e6f27cbcc7bc9ae3d80284fdaf5a')
```

## 共现计数与人类评分（Co-occurrence Counts and Human Ratings）
:label:`subsec_lm_cooccurrence`

一个词由其同伴来认识，这一想法称为
*分布假说*（distributional hypothesis）。要用它，必须让“同伴”可计数，
于是我们在文本上滑动一个窗口，数每个词在每个其他词附近出现多少次。我们还需要一把标尺，用来衡量从这类计数里出来的向量，并且最好在任何向量存在之前就定下来。
标准的那一把，是人们对哪些词相近的判断。

### WikiText-103 的一片切片（A Slice of WikiText-103）

我们的文本是 WikiText-103
:cite:`Merity.Xiong.Bradbury.ea.2016` 的前三百万个词，这是一份维基百科文章的集合，站点编辑把它们评为优良或特色。我们丢掉标题，
把文本改成小写，按空白切开，并保留由字母组成的词元，允许一个撇号，如 *'s*。行尾变成一个
任何窗口都不跨越的间断。出现少于十次的词离开这条流，
与 word2vec 一样，因为它们的行几乎没有东西可训练。

```{.python .input #word-embeddings-slice}
%%tab pytorch
def check_sha1(path, key):  # d2l.download checks only a cached file
    with open(path, 'rb') as f:
        got = hashlib.sha1(f.read()).hexdigest()
    assert got == d2l.DATA_HUB[key][1], f'{path}: sha1 {got}'
    return path

path = check_sha1(d2l.download('wikitext-103-raw-train-0', os.path.join(
    '..', 'data', 'wikitext-103')), 'wikitext-103-raw-train-0')
lines, n = [], 0
for line in pd.read_parquet(path)['text']:
    line = line.strip().lower()
    if not line or line.startswith('= '):  # an empty line or a heading
        continue
    words = [w for w in line.split() if w.replace("'", '', 1).isalpha()]
    lines.append(words[:N_WORDS - n])
    n += len(lines[-1])
    if n == N_WORDS:
        break
vocab = d2l.Vocab([w for words in lines for w in words], min_freq=MIN_COUNT)
V = len(vocab)
ids = np.concatenate([np.array(vocab[words] + [-1]) for words in lines])
oov = np.mean(ids[ids >= 0] == vocab.unk)
ids = ids[ids != vocab.unk]  # word ids, -1 at each line end
counts = np.bincount(ids[ids >= 0], minlength=V)
print(f'{n:,} tokens in {len(lines):,} lines, '
      f'{len(collections.Counter(w for l in lines for w in l)):,} types\n'
      f'vocabulary {V:,} (count >= {MIN_COUNT}), {oov:.1%} of tokens '
      'outside it')
```

三百万个词元用到大约 86,000 个不同的词。出现十次及以上的词表项只剩 17,997 个，而被丢掉的词
只占词元的 5%。词频下限（frequency cutoff）丢掉大多数
词型，却丢掉很少词元。这是 Zipf 定律在起作用
（:numref:`subsec_natural-lang-stat`）：一个词的频率大致按其位次的幂下降，因此少数词构成一段文本的大部分。

### 计数矩阵（The Count Matrix）

令 $X_{wo}$ 为词 $o$ 出现在词 $w$ 的 $W = 5$
个位置之内的次数。我们称 $w$ 为*中心*（center）词，称 $o$ 为*上下文*（context）
词。每一对都从两端各计一次，因此 $\mathbf{X}$ 是对称的。
`cooccurrence_counts` 把它建成稀疏矩阵，每个距离 $d = 1, \ldots, W$ 做一次稀疏加法，并丢掉跨越
间断的对。

```{.python .input #word-embeddings-cooccurrence}
%%tab pytorch
#@save
def cooccurrence_counts(corpus, vocab_size, window=5, weighting='uniform'):
    """Word-context counts within `window` positions as a symmetric
    scipy.sparse.csr_matrix (float64). `corpus` is a 1-D array of word ids
    with -1 at sentence breaks, which no pair crosses; `weighting` is
    'uniform' (each pair counts 1) or 'harmonic' (1/distance)."""
    import scipy.sparse
    if weighting not in ('uniform', 'harmonic'):
        raise ValueError(f'unknown weighting {weighting!r}')
    corpus = np.asarray(corpus)
    sentence = np.cumsum(corpus < 0)  # the sentence of each position
    X = scipy.sparse.csr_matrix((vocab_size, vocab_size))
    for d in range(1, window + 1):  # all pairs at distance d
        a, b = corpus[:-d], corpus[d:]
        ok = (a >= 0) & (b >= 0) & (sentence[:-d] == sentence[d:])
        a, b = a[ok], b[ok]
        w = 1.0 if weighting == 'uniform' else 1.0 / d
        X = X + scipy.sparse.csr_matrix(  # duplicate entries are summed
            (np.full(2 * len(a), w), (np.r_[a, b], np.r_[b, a])),
            shape=(vocab_size, vocab_size))
    return X
```

哪些词对的计数最大？这个问题值得在读输出之前先猜一猜。

```{.python .input #word-embeddings-counts}
%%tab pytorch
tic = time.time()
X = d2l.cooccurrence_counts(ids, V, WINDOW)
print(f'{X.nnz:,} nonzero counts of {V * V:,} ({X.nnz / V**2:.2%}), '
      f'{X.sum():,.0f} (word, context) pairs, {time.time() - tic:.1f} s')
# X[w, o]: how often o occurs in the window of w; X is symmetric, so its
# upper triangle lists each pair of words once
upper = scipy.sparse.triu(X).tocoo()
for i in np.argsort(-upper.data)[:5]:
    a, b = (vocab.idx_to_token[j] for j in (upper.row[i], upper.col[i]))
    print(f'    {a:>5} {b:<5} {upper.data[i]:9,.0f}')
```

*The* 胜出，它与自身配对，并与另外四个功能词（function word）配对：*of*、
*in*、*and*、*to*。这不是 Firth 心里的那种同伴。原始计数
主要度量两个词有多频繁，而不是它们是否属于
一起。还要注意这张矩阵有多
空：它的 3.24 亿个格子里只有 2% 持有计数。

点互信息（pointwise mutual information）校正频率
（:numref:`subsec_mdl-pmi`）。它比较一对词出现的频繁程度，与
若两个词独立放置时会出现的频繁程度。记
$p(w, o) = X_{wo} / \sum_{w', o'} X_{w'o'}$ 为所有对中
属于 $(w, o)$ 的份额，并记 $p(w)$ 和 $p(o)$ 为它的行和与列和。
于是

$$\textrm{pmi}(w, o) = \log \frac{p(w, o)}{p(w)\, p(o)}$$

对相互吸引的对为正，对相互排斥的对为负。

```{.python .input #word-embeddings-pmi}
%%tab pytorch
row = np.asarray(X.sum(axis=1)).ravel()  # p(w) is row / X.sum()
for a, b in (('the', 'of'), ('the', 'the'), ('prime', 'minister')):
    i, j = vocab.token_to_idx[a], vocab.token_to_idx[b]
    print(f'pmi({a}, {b}) = {np.log(X[i, j] * X.sum() / (row[i] * row[j])):.2f}'
          f' from {X[i, j]:,.0f} pairs')
```

按这一度量，*the* 和 *of* 这对第二大计数只是弱
关联，pmi 为 0.36，而 *the* 甚至排斥自身（$-0.27$）：
两个 *the* 出现在彼此五个词之内的次数，少于其
频率所预测的。*Prime* 和 *minister* 只在 166 个窗口里相遇，但
它们的 pmi 是 6.55，因此它们一起出现的次数大约是
偶然预测的 700 倍。对那 98% 从未出现的对，pmi 是
$-\infty$，任何输出有限的模型都无法再现这个值。下面每一种
方法都必须决定如何处理这些对。

### 人类相似度评分（Human Similarity Ratings）

*WordSim353* :cite:`Finkelstein.Gabrilovich.Matias.ea.2002` 持有 353
对由人评分的词，其评分把相关性（relatedness）与
相似度（similarity）混在一起：*cup* 和 *coffee* 得分高。*SimLex-999*
:cite:`Hill.Reichart.Korhonen.2015` 持有 999 对只按相似度评分的词。*Clothes* 和 *closet* 在 WordSim353 里被评为密切相关，
在那里得分却低。壁橱是存放衣服的地方，这使二者
相关而不相似。

要给一张向量表打分，我们计算每一对已评分词的余弦，
再计算余弦与评分之间的 Spearman 相关 $\rho$。
秩相关只用两个列表的次序，因此余弦和评分的尺度
都不重要。`spearman_eval` 还报告一个 95%
自助法（bootstrap）区间，做法与 :numref:`sec_lm_eval_suites` 一样，对词对
重采样 2,000 次。

```{.python .input #word-embeddings-spearman}
%%tab pytorch
#@save
SpearmanResult = collections.namedtuple(
    'SpearmanResult', 'rho ci n_covered n_total cosines')

#@save
def spearman_eval(embeddings, vocab, pairs, n_boot=2000, seed=0):
    """Spearman correlation between the cosine similarities of embeddings
    and the human scores of `pairs` (a DataFrame with columns word1, word2,
    score), on the pairs whose two words `vocab` (a d2l.Vocab or a
    TokenEmbedding) holds; `ci` is the 95% percentile interval of n_boot
    resamples of those pairs (nan for n_boot=0), `cosines` their cosines."""
    from scipy.stats import rankdata
    idx = vocab.token_to_idx
    covered = [w1 in idx and w2 in idx
               for w1, w2 in zip(pairs.word1, pairs.word2)]
    p = pairs[covered]
    Z = F.normalize(torch.as_tensor(embeddings).float(), dim=1)
    i = torch.tensor([idx[w] for w in p.word1], dtype=torch.long)
    j = torch.tensor([idx[w] for w in p.word2], dtype=torch.long)
    cos = (Z[i] * Z[j]).sum(1).double().numpy()
    human = p.score.to_numpy(np.float64)

    def rho(a, b):  # Pearson correlation of the ranks, along the last axis
        a, b = rankdata(a, axis=-1), rankdata(b, axis=-1)
        a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
        return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))

    ci = (math.nan, math.nan)
    if n_boot:
        b = np.random.default_rng(seed).integers(0, len(p), (n_boot, len(p)))
        ci = tuple(np.quantile(rho(cos[b], human[b]), [0.025, 0.975]))
    return SpearmanResult(float(rho(cos, human)), tuple(map(float, ci)),
                          len(p), len(pairs), cos)
```

含有词表外之词的对无法打分。丢掉它会在没有警告的情况下缩小测试集，因此我们数一数还剩下多少对。

```{.python .input #word-embeddings-similarity-data}
%%tab pytorch
SOURCES = {'WordSim353': 'wordsim353', 'SimLex-999': 'simlex999'}
SETS = {
    'WordSim353': pd.read_csv(d2l.download_keyed('wordsim353'), sep='\t',
                              comment='#', header=None),
    'SimLex-999': pd.read_parquet(d2l.download_keyed('simlex999'))}
covered = {}
for name, df in SETS.items():
    df = df.iloc[:, :3].set_axis(['word1', 'word2', 'score'], axis=1)
    SETS[name] = df = df.assign(word1=df.word1.str.lower(),
                                word2=df.word2.str.lower())
    covered[name] = sum(w1 in vocab.token_to_idx and w2 in vocab.token_to_idx
                        for w1, w2 in zip(df.word1, df.word2))
    print(f'{name}: {covered[name]} of {len(df)} pairs covered')
```

这片切片覆盖 WordSim353 的 353 对中的 295 对，以及 SimLex-999 的 999 对中的 865 对。因此，在另一份词表下算出的相关，
是另一份测试集上的相关。

随机向量得多少分？平均当然是零，但任何一次抽取都不是零。对 $n$ 对没有关联的词，秩相关的
标准差约为 $1/\sqrt{n - 1}$，对 295
对是 0.058，对 865 对是 0.034。二十张随机表应当在零的两侧大约铺开这些量的两倍。

```{.python .input #word-embeddings-floor}
%%tab pytorch
floor = {name: [d2l.spearman_eval(
    torch.randn(V, DIM, generator=torch.Generator().manual_seed(s)), vocab,
    p, n_boot=0).rho for s in range(20)] for name, p in SETS.items()}
for name, r in floor.items():
    print(f'{name}: random vectors, rho mean {np.mean(r):+.3f}, '
          f'range [{min(r):+.3f}, {max(r):+.3f}] over 20 seeds')
```

在 WordSim353 上它们确实如此，从 $-0.10$ 到 $+0.13$。在 SimLex-999 上它们
稍窄一些，从 $-0.05$ 到 $+0.04$。一种方法必须先越过这条
地板，它的相关才有意义；在 WordSim353 上，0.1 的相关
什么也不说明。

## 带负采样的跳元模型（Skip-Gram with Negative Sampling）
:label:`subsec_negative-sampling`

拿 :numref:`sec_gpt` 的 GPT，去掉词元表与输出层之间的一切，并让它预测一个词周围的词，而不是下一个词。剩下的就是跳元模型。它保留两张表，
每个词一行。$\mathbf{V}$ 的行 $\mathbf{v}_w$，即
*中心向量*（center vector），在 $w$ 坐在窗口中间时使用；而
$\mathbf{U}$ 的行 $\mathbf{u}_o$，即*上下文向量*（context vector），在 $o$ 是邻居之一时使用。模型用内积（inner product）给一对词打分 $s(w, o) =
\mathbf{u}_o^\top \mathbf{v}_w$。那个 GPT 两端共用一张表，
读入词元并给它们打分。跳元模型不绑定它的
表，而且有很好的理由。若只有一张表，一个词与自身的得分
会是 $\|\mathbf{v}_w\|^2$，它永不取负，因此模型会
给每个词至少对半的机会，在下面的记号里即 $\sigma(\|\mathbf{v}_w\|^2) \geq 1/2$，
成为它自己的邻居。然而我们这片切片里的大多数词，从未出现在自身五个位置之内。

显而易见的预测器是词表上的 softmax，$p(o \mid w) =
\exp(s(w, o)) / \sum_{o'} \exp(s(w, o'))$。它的归一化项需要对每一行打分：在我们的切片上，每个观察到的对要 17,997 个得分，而对完整词表则要数百万个。GPT 也计算这样的归一化项，但
在那里它只是许多层当中的一项代价。跳元模型没有层，因此
归一化项几乎会是它的全部工作，而 word2vec 是为了在普通处理器上跑过数十亿个词而写的。*负采样*（negative sampling）
用几次二元分类替换那一次大分类
:cite:`Mikolov.Sutskever.Chen.ea.2013`，这样训练的跳元模型
简称 SGNS。模型学会把观察到的上下文词
$o$ 与从分布 $P$ 抽出的 $K$ 个噪声词（noise word）$o_1, \ldots, o_K$ 区分开，
我们取 $K = 5$。对一个观察到的对，
损失（loss）是

$$\ell(w, o) = -\log \sigma\big(\mathbf{u}_o^\top \mathbf{v}_w\big) - \sum_{k=1}^{K} \log \sigma\big(-\mathbf{u}_{o_k}^\top \mathbf{v}_w\big),$$
:eqlabel:`eq_lm_sgns_loss`

其中 $\sigma(s) = 1/(1 + e^{-s})$ 是 sigmoid。第一项把
真实对的得分往上推，求和则把噪声
对的得分往下推。现在一对只需 $1 + K = 6$ 次内积，而不是 17,997 次。

我们把中心词与一个上下文词或噪声词组成的每一个被打分的对称为一个
*槽*（slot）；:numref:`fig_lm_sgns_pmi` 展示一个观察到的对的六个槽。`sgns_loss` 把 :eqref:`eq_lm_sgns_loss` 算成二元
交叉熵（binary cross-entropy），并按槽报告。开始时每个得分都是
零，一个槽的代价是 $\log 2 \approx 0.693$。

![带负采样的跳元模型。中心词 *steam* 五个位置之内的每个词都是上下文词。对 (*steam*, *piston*) 由中心向量 $\mathbf{v}_w$（$\mathbf{V}$ 的一行）与上下文向量 $\mathbf{u}_o$（$\mathbf{U}$ 的一行）的内积打分。它的 $K = 5$ 个噪声词按与 $n(o)^{0.75}$ 成正比的概率抽出，以目标 0 填满其余槽。右：:numref:`subsec_lm_sgns_pmi` 玩具语料库的最优得分，噪声按频率抽取；该小节推导并解释它们。](../img/mdl-lm-encoders-sgns-pmi.svg)
:label:`fig_lm_sgns_pmi`

```{.python .input #word-embeddings-sgns-loss}
%%tab pytorch
#@save
def sgns_loss(v, u, centers, contexts_negatives, labels, masks):
    """Skip-gram with negative sampling: the binary cross-entropy of the
    scores u_o^T v_w of each center (centers, shape (B,)) with its context
    and noise words (contexts_negatives, (B, L)), labels 1 for a context
    word and 0 for a noise word, averaged over the slots where masks is 1.
    v and u are the center and the context tables (nn.Embedding)."""
    scores = torch.einsum('bd,bld->bl', v(centers), u(contexts_negatives))
    loss = F.binary_cross_entropy_with_logits(
        scores, labels.float(), weight=masks.float(), reduction='sum')
    return loss / masks.sum()
```

### word2vec 配方（The word2vec Recipe）
:label:`subsec_lm_word2vec_recipe`

word2vec 配方的三项选择，决定损失看见哪些对。
第一项和第三项是工程，代码跑起来之后读者可以忘掉。第二项，0.75 次幂，看起来任意，却是要记住的那一项，因为它会在下面的分析里回来。

第一项选择是*下采样*（subsampling）。带 *the* 的对主导计数，
对两个词都几乎不说明什么，却会占去大部分训练时间。
因此，一个占文本份额 $f(w)$ 的词，其每一次出现都以概率

$$\max\left(1 - \sqrt{t / f(w)},\, 0\right), \quad t = 10^{-4}.$$

被丢掉。比 $t$ 更稀有的词总是保留，而占文本 1% 的词
以概率 $\sqrt{10^{-4}/10^{-2}} = 0.1$ 被保留。决定按每次出现作出，因此高频词仍留在词表里，并
丢掉它的大多数出现。变稀之后的流上的窗口于是
伸得更远。

第二项选择是噪声分布。若按频率抽取，稀有
词几乎永远不会充当噪声词，也就几乎没有东西把它的
得分往下推。取而代之，$o$ 以概率 $P_\alpha(o) \propto
n(o)^\alpha$ 抽出，其中 $n(o)$ 计 $o$ 的出现次数，且 $\alpha =
0.75$。$\alpha = 1$ 时噪声词按频率抽取，$\alpha
= 0$ 时均匀抽取。中间的幂把频率压平：一个比另一个频繁 100
倍的词，只被抽到大约 32 倍那么多次。

第三项选择是窗口。近邻比远邻更能说明一个词，因此 word2vec 对每个中心词从 $1, \ldots, W$ 均匀抽出一个宽度 $b$，并使用 $b$ 个位置之内的上下文词。距离为 $d$ 的词于是以概率 $(W - d + 1)/W$ 被使用，因此
距离 1 到 5 带有权重 1、0.8、0.6、0.4 和 0.2。

中心词的上下文词个数不同，因此一个小批量（minibatch）给每个
中心一行 60 个槽：$2W = 10$ 个窗口位置各一个上下文槽，随后每个上下文槽再跟 $K = 5$ 个噪声槽。
掩码（mask）标出空的窗口位置，被掩掉的上下文槽及其噪声槽不得进入损失，否则模型会学会给
填充（padding）打分。下一个单元准备一轮（epoch），并打印一个小批量的一行。

```{.python .input #word-embeddings-sgns-data}
%%tab pytorch
def keep_mask(ids, counts, t, rng):
    """Which positions survive subsampling: a word of frequency f is kept
    with probability min(1, sqrt(t / f)), independently per occurrence;
    breaks (-1) are always kept."""
    f = counts / counts.sum()
    keep = np.minimum(1.0, np.sqrt(t / np.maximum(f, 1e-30)))
    return (ids < 0) | (rng.random(len(ids)) < keep[np.maximum(ids, 0)])

def noise_table(counts, alpha):
    """The noise distribution, proportional to count^alpha over the words
    that occur."""
    w = np.where(counts > 0, counts.astype(np.float64) ** alpha, 0.0)
    return torch.tensor(w / w.sum(), dtype=torch.float32)

def pairs(ids, window, rng):
    """Each center with the ids of its context words as a row of 2 window
    slots (-1 where a slot is empty): a window size b in 1..window is drawn
    per center, and a context word lies at most b positions away in the
    same sentence. Centers without a context word are dropped."""
    n, pos = len(ids), np.arange(len(ids))
    sentence, b = np.cumsum(ids < 0), rng.integers(1, window + 1, n)
    ctx = np.full((n, 2 * window), -1)
    for d in range(1, window + 1):
        for col, j in ((window - d, pos - d), (window + d - 1, pos + d)):
            inside = (j >= 0) & (j < n)
            j = np.clip(j, 0, n - 1)
            ok = inside & (d <= b) & (sentence[j] == sentence) & (ids[j] >= 0)
            ctx[ok, col] = ids[j[ok]]
    keep = (ids >= 0) & (ctx >= 0).any(1)
    return ids[keep], ctx[keep]

def sgns_batches(centers, ctx, noise, K, batch_size, gen):
    """Shuffled minibatches (centers, contexts_negatives, labels, masks):
    the 2 window context slots, then K noise words per slot, drawn from
    noise; a noise word counts only if its context slot does."""
    dev = noise.device
    c, ctx = torch.from_numpy(centers).to(dev), torch.from_numpy(ctx).to(dev)
    S = ctx.shape[1]
    labels = torch.cat([torch.ones(S), torch.zeros(S * K)]).to(dev)
    perm = torch.randperm(len(c), generator=gen, device=dev)
    for i in range(0, len(perm), batch_size):
        idx = perm[i:i + batch_size]
        x = ctx[idx]
        neg = torch.multinomial(noise, len(idx) * S * K, replacement=True,
                                generator=gen).view(len(idx), S * K)
        m = (x >= 0).float()
        yield (c[idx], torch.cat([x.clamp(min=0), neg], 1),
               labels.expand(len(idx), -1),
               torch.cat([m, m.repeat_interleave(K, 1)], 1))

rng, gen = np.random.default_rng(0), torch.Generator(device).manual_seed(0)
centers, ctx = pairs(ids[keep_mask(ids, counts, T_SUB, rng)], WINDOW, rng)
print(f'one epoch: {len(centers):,} of {np.sum(ids >= 0):,} positions are '
      f'centers ({np.mean(ctx >= 0) * 2 * WINDOW:.1f} context words each)')
batch = next(sgns_batches(centers, ctx, noise_table(counts, ALPHA).to(device),
                          K, BATCH, gen))
for part, x in zip(('centers', 'contexts_negatives', 'labels', 'masks'),
                   batch):
    print(f'{part:>18}: {tuple(x.shape)}')
tokens = vocab.to_tokens(batch[0].tolist())  # the first row whose center
r = next(i for i, w in enumerate(tokens)  # is a word of four or more letters
         if w.isalpha() and len(w) >= 4)
words = [vocab.idx_to_token[x] if m else '<pad>' for x, m in zip(
    batch[1][r].tolist(), batch[3][r].tolist())]
j = batch[3][r, :2 * WINDOW].argmax().item()  # the first filled slot
print(f'row {r}: center {tokens[r]!r}')
print('    context slots, offsets -5..-1 and +1..+5:\n       ',
      ' '.join(words[:2 * WINDOW]))
print(f'    noise words of slot {j} ({words[j]!r}):',
      ' '.join(words[2 * WINDOW + j * K:2 * WINDOW + (j + 1) * K]))
print(f'    labels: {int(batch[2][r].sum())} ones, then zeros; masks keep '
      f'{int(batch[3][r].sum())} of {batch[3].shape[1]} slots')
```

下采样去掉一半位置：280 万里有 140 万作为中心存活下来。一个小批量是 1,024 行这样的一块。在打印出的
那一行里，中心是 *years*，抽出的窗口只有一个词宽，因此掩码
保留两个上下文槽 *era* 和 *francis*，以及它们的 10 个噪声槽：
60 个里的 12 个。

### 训练（Training）

两张 17,997 行、100 列的表持有 $\mathbf{V}$ 和
$\mathbf{U}$。我们按 word2vec 的做法初始化它们：中心行小而
随机，上下文行为零，因此每个得分都从零开始。word2vec
程序随后跑带衰减学习率（learning rate）的普通随机梯度下降（stochastic gradient descent）；我们则让 Adam 更新两张表。每一轮都抽出
新的下采样、新的窗口和新的噪声词。我们评估中心
表 $\mathbf{V}$，并为比较评估和 $\mathbf{V} + \mathbf{U}$，
这是 GloVe 作者用作词向量的东西。每个槽的损失
从 $\log 2$ 起步，而要击败的相关是随机向量的那些。

```{.python .input #word-embeddings-sgns-train}
%%tab pytorch
def train_sgns(ids, counts, alpha=ALPHA, subsample=True, seed=0,
               epochs=EPOCHS, verbose=True):
    """Train SGNS on the id stream; returns the center and the context
    tables V and U as CPU tensors."""
    torch.manual_seed(seed)
    rng, gen = np.random.default_rng(seed), torch.Generator(device)
    gen.manual_seed(seed)
    v, u = nn.Embedding(V, DIM), nn.Embedding(V, DIM)
    nn.init.uniform_(v.weight, -0.5 / DIM, 0.5 / DIM)  # as word2vec does
    nn.init.zeros_(u.weight)
    v, u = v.to(device), u.to(device)
    opt = torch.optim.Adam([v.weight, u.weight], lr=LR)
    noise = noise_table(counts, alpha).to(device)
    for epoch in range(epochs):
        tic, total, n = time.time(), 0.0, 0
        kept = ids[keep_mask(ids, counts, T_SUB, rng)] if subsample else ids
        centers, ctx = pairs(kept, WINDOW, rng)
        for batch in sgns_batches(centers, ctx, noise, K, BATCH, gen):
            loss = d2l.sgns_loss(v, u, *batch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total, n = total + loss.item(), n + 1
        if verbose:
            print(f'epoch {epoch + 1}: loss {total / n:.4f}, '
                  f'{time.time() - tic:.1f} s')
    return v.weight.detach().cpu(), u.weight.detach().cpu()

def report(E, name):
    """Spearman correlation with both rating sets, with intervals."""
    out = [f'{s} {r.rho:.3f} [{r.ci[0]:.3f}, {r.ci[1]:.3f}]' for s, r in
           ((s, d2l.spearman_eval(E, vocab, p)) for s, p in SETS.items())]
    print(f'{name:>10}: ' + '; '.join(out))

tic = time.time()
sgns_v, sgns_u = train_sgns(ids, counts)
print(f'{time.time() - tic:.0f} s')
report(sgns_v, 'SGNS V')
report(sgns_v + sgns_u, 'SGNS V+U')
```

在一块 GPU 上训练不到半分钟。每个槽的损失按一轮平均，从第一轮的 0.46 降到第五轮的 0.37，中心向量与评分的相关在 WordSim353 上为 $\rho = 0.56$，在 SimLex-999 上为 0.18。两个区间的下端，0.48 和 0.11，也远高于随机地板。SimLex-999
是更难的测试，因为窗口记录哪些词一起出现，
那是相关性，而 SimLex-999 要的是相似度。*Hot* 和
*cold* 共享上下文，却并不相似。和
$\mathbf{V} + \mathbf{U}$ 得分稍高，0.58 和 0.20。论文
报告哪一张表并不一致，因此我们全程固定 $\mathbf{V}$；
这一差别是否真实，见练习 :exref:`ex_lm_we-tables`。

## 分解共现统计（Factorizing Co-occurrence Statistics）
:label:`subsec_lm_sgns_pmi`

损失教会了得分什么？答案是本节的主要结果，而且只需几行。假定向量有足够的
维数，使每个得分 $s(w, o)$ 都可以自由选择。对一张
100 列的表，这是一个大胆的假定，我们会回到它。损失在语料库上求和之后，就拆成每一对一个逻辑回归（logistic regression）。对 $(w, o)$ 作为正例（positive example）出现 $X_{wo}$ 次。它作为
噪声对大约出现 $K\, n_w\, P(o)$ 次，其中 $n_w = \sum_o X_{wo}$
计以 $w$ 为中心的观察到的对：这 $n_w$ 对中的每一对
抽出 $K$ 个噪声词，每一次抽取以概率 $P(o)$ 等于 $o$。

让我们解一个这样的问题。一个自由得分 $s$ 遇到 $a$
个正例和 $b$ 个负例，其损失为 $-a \log \sigma(s) - b \log
\sigma(-s)$。由于 $\sigma'(s) = \sigma(s)(1 - \sigma(s))$ 且
$\sigma(-s) = 1 - \sigma(s)$，它的导数是

$$-a\,\big(1 - \sigma(s)\big) + b\, \sigma(s),$$

它在 $\sigma(s) = a/(a + b)$ 处为零，也就是在 $s = \log(a/b)$ 处。
最好的得分是两个计数之比的对数。在我们的
情形里，这个比是 $X_{wo} / (K n_w P(o))$，而由于
$X_{wo}/n_w = p(w, o)/p(w)$，它的对数拆成三项。
最优是

$$s^*(w, o) = \log \frac{X_{wo}}{K\, n_w\, P(o)} = \textrm{pmi}(w, o) - \log K + \log \frac{p(o)}{P(o)}.$$
:eqlabel:`eq_lm_sgns_optimum`

在最优处，跳元模型用一对词的点互信息给它打分，再向下平移 $\log K$，加上一个依赖于
噪声的偏移。噪声按频率抽取时偏移消失，得分矩阵
$\mathbf{V}\mathbf{U}^\top$ 分解平移后的 PMI 矩阵
:cite:`Levy.Goldberg.2014`。这相当令人惊讶。一个以神经网络（neural network）身份到来、在数十亿个词上用随机梯度下降训练的模型，结果竟在逼近一张我们本可以从计数写下来的统计表。附录要求对任意噪声分布给出完整证明（:numref:`sec_mdl-mi-estimation` 的练习
:exref:`ex_mdl-mutual-information-negative-sampling-pmi`）。

当 $\alpha = 0.75$ 时偏移留下，并且它只依赖于上下文词。稀有词作为噪声被抽到的次数多于其频率，
$P(o) > p(o)$，因此偏移降低它的得分。word2vec 作者
选择 0.75 次幂，是因为它比 0 或 1 效果更好；最优
说明它为何有效 :cite:`Levy.Goldberg.Dagan.2015`。它抵消了
PMI 最出名的弱点：两个只相遇一次的稀有词会得到
一个非常大的值。

这一结果只在最优处成立，并且只在得分自由时成立。一张
100 列的表无法表示一张任意的 17,997 行矩阵，而对
那 98% 没有计数的对，最优是 $-\infty$。我们先在
它必须精确成立的地方核对这一结果：一份小到可以有自由得分的语料库。然后我们用两种方式直接分解计数，
最后测量我们训练出的模型靠近了多少。

### 玩具语料库（A Toy Corpus）

玩具语料库有 40 个词元、四个词：*ice*、*steam*、*solid* 和
*gas*。窗口为一个词时，全部 16 对都出现，因此每个最优都是
有限的。该单元用 float64 下的 L-BFGS，对每一对一个自由得分最小化期望损失，一次噪声按频率，一次 $\alpha =
0.75$。第一种情形下，每个得分应当是其对的 pmi 减去
$\log 5 \approx 1.609$，也就是 :numref:`fig_lm_sgns_pmi` 右侧的矩阵。

```{.python .input #word-embeddings-toy-pmi}
%%tab pytorch
TOY = ('ice ice steam gas steam ice solid ice steam gas ice solid steam '
       'solid steam gas gas steam gas steam steam ice gas steam solid gas '
       'steam solid solid ice solid ice ice solid gas steam gas steam gas '
       'solid').split()
toy_words = ['ice', 'steam', 'solid', 'gas']
Xt = d2l.cooccurrence_counts([toy_words.index(w) for w in TOY], 4,
                             window=1).toarray()
n_w, n_o, total = Xt.sum(1), Xt.sum(0), Xt.sum()
pmi = np.log(Xt * total / np.outer(n_w, n_o))

def free_optimum(X, K, P):
    """Scores s(w, o), one free number per pair, minimizing the expected
    SGNS loss: X[w, o] positives, K X[w].sum() P(o) noise draws."""
    X, P = torch.tensor(X), torch.tensor(P)
    s = torch.zeros_like(X, requires_grad=True)
    opt = torch.optim.LBFGS([s], max_iter=500, tolerance_grad=1e-12,
                            tolerance_change=1e-16,
                            line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss = (X * F.softplus(-s) + K * X.sum(1, keepdim=True) * P
                * F.softplus(s)).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return s.detach().numpy()

show4 = lambda A: pd.DataFrame(A, toy_words, toy_words).round(3)
print('counts (window 1):', show4(Xt).astype(int), sep='\n')
opt = {}
for alpha in (1.0, 0.75):
    P = n_o ** alpha / (n_o ** alpha).sum()
    s = opt[alpha] = free_optimum(Xt, K, P)
    shifted = pmi - np.log(K)
    err = [np.abs(s - shifted).max(),
           np.abs(s - shifted - np.log(n_o / total / P)).max()]
    print(f'alpha = {alpha}: max |s* - (pmi - log K)| = {err[0]:.1e}, '
          f'max |s* - (pmi - log K + log(p/P))| = {err[1]:.1e}')
    assert err[1] < 1e-6  # the stated optimum, for either noise
for alpha, s in opt.items():
    print(f's* for alpha = {alpha}:', show4(s), sep='\n')
```

两项预测都成立到 $10^{-7}$，即优化器的精度，而
$\alpha = 0.75$ 时只有把偏移算进去才成立。偏移本身
在这里很小，至多 0.05，因为四个词出现得差不多
频繁（它们的行和为 17、24、17 和 20），因此 0.75 次幂几乎
不改变噪声分布。在切片上，词计数跨越
若干个十的幂，同一偏移把稀有上下文词的得分移动得远更多。

有一项可以手算核对。*Steam* 和 *gas* 在 78 对里一起出现 13
次，它们的行和为 24 和 20，因此它们的 pmi 是
$\log(13 \cdot 78 / (24 \cdot 20)) \approx 0.75$，十六个里最大的。减去 $\log 5$ 得到 $-0.86$，即图中最深的两个格子，以及 $\alpha = 1$ 时打印表里最大的一项。
因此每个最优得分都是负的。负得分并不说
两个词互相排斥，只说它们相遇的次数少于偶然预测的 $K$ 倍（练习 :exref:`ex_lm_we-toy-k`）。

### 正 PMI 与截断 SVD（Positive PMI and the Truncated SVD）

如果跳元模型逼近一张已知矩阵，为什么不算出这张矩阵并直接分解它？障碍在于，一对从未出现的词的 pmi 是 $-\infty$，而几乎所有对都从未出现。标准
补救是*正 PMI*（positive PMI），$\max(\textrm{pmi}(w, o), 0)$，它把
每个缺失的对留在零，并使矩阵保持稀疏。它也丢掉
负值，那些值只说明一对词比偶然更稀有，而小语料库对它们估计很差。`ppmi` 可以先把上下文
分布升到幂 $\alpha$，这是平滑噪声的对应物
:cite:`Levy.Goldberg.Dagan.2015`，我们与跳元模型一样取 $\alpha = 0.75$。它也可以减去一个平移，这里我们把它留在零。
跳元模型最优里的 $\log K$ 来自它的 $K$ 个噪声词，而
对计数的分解并不抽取噪声词。此外，平移 $\log 5 \approx
1.6$ 会把 pmi 落在 0 与 1.6 之间的每一对都置为零，也就是那些弱关联的对。这样做是否有帮助，留给
练习 :exref:`ex_lm_we-toy-k`。

给定秩的最佳分解有闭式（closed form）。由
Eckart–Young 定理（:numref:`subsec_mdl-eckart-young`），保留 $k$ 个最大奇异值（singular value）的截断
SVD（truncated SVD）是 Frobenius 范数下的最佳秩 $k$
逼近。它的误差是被丢掉的奇异值平方和的平方根。作为词向量，我们取
左奇异向量（left singular vector），并按其奇异值的平方根缩放，这把每个奇异值在词与
上下文之间均分，正如 $\mathbf{V}$ 和 $\mathbf{U}$ 拆分得分。我们称该方法为 SVD-PPMI。

```{.python .input #word-embeddings-ppmi}
%%tab pytorch
#@save
def ppmi(counts, alpha=1.0, shift=0.0):
    """Positive (shifted) PMI of a count matrix as a scipy.sparse.csr_matrix:
    max(log(p(w, o) / (p(w) p_alpha(o))) - shift, 0), where p_alpha(o) is
    proportional to n(o)^alpha over the contexts that occur."""
    import scipy.sparse
    C = scipy.sparse.coo_matrix(counts)
    total = C.sum()
    p_w = np.asarray(C.sum(1)).ravel() / total
    n_o = np.asarray(C.sum(0)).ravel()
    p_o = np.where(n_o > 0, n_o ** alpha, 0.0)
    p_o = p_o / p_o.sum()
    pmi = (np.log(C.data / total) - np.log(p_w[C.row])
           - np.log(p_o[C.col]) - shift)
    keep = pmi > 0
    return scipy.sparse.csr_matrix(
        (pmi[keep], (C.row[keep], C.col[keep])), shape=C.shape)
```

该单元计算切片的正 PMI 及其秩 100 的 SVD，并
在 2,000 个最频繁词的块上核对误差公式，
那里完整 SVD 很便宜。

```{.python .input #word-embeddings-svd}
%%tab pytorch
def svd_embed(M, k, seed=0):
    """Word vectors U_k Sigma_k^(1/2) from the top-k singular triplets."""
    U, S, _ = scipy.sparse.linalg.svds(M, k=k, rng=np.random.default_rng(seed))
    order = np.argsort(-S)
    return torch.tensor(U[:, order] * np.sqrt(S[order]), dtype=torch.float32)

tic = time.time()
M = d2l.ppmi(X, alpha=ALPHA)
svd_vecs = svd_embed(M, DIM)
print(f'PPMI: {M.nnz:,} positive entries; rank-{DIM} SVD in '
      f'{time.time() - tic:.0f} s')
# Eckart-Young on the block of the 2,000 most frequent words: the residual
# of the truncated SVD equals the root sum of the discarded sigma_i^2
B = M[1:2001, 1:2001].toarray()  # row 0 is <unk>
U, S, Vt = scipy.sparse.linalg.svds(B, k=DIM, rng=np.random.default_rng(0))
tail = np.sqrt(np.sum(np.linalg.svd(B, compute_uv=False)[DIM:] ** 2))
rel = abs(np.linalg.norm(B - (U * S) @ Vt) - tail) / tail
print(f'||B - B_k||_F = {tail:.4f} (relative difference to the bound '
      f'{rel:.1e})')
assert rel < 1e-8
report(svd_vecs, 'SVD-PPMI')
```

在 650 万个非零计数里，550 万个的 pmi 为正，残差与公式相符到舍入误差。这些向量与评分的相关在 WordSim353 上为 0.57，在 SimLex-999 上为 0.19，两者都与跳元模型相差大约百分之一。它们只花了几秒线性
代数，没有学习率要选，也没有噪声要抽。

### GloVe

GloVe :cite:`Pennington.Socher.Manning.2014` 用加权最小二乘直接拟合计数的对数。用我们的记号，它最小化

$$\sum_{w, o:\, X_{wo} > 0} h(X_{wo}) \big(\mathbf{u}_o^\top \mathbf{v}_w + b_w + c_o - \log X_{wo}\big)^2, \qquad h(x) = \min\big((x / x_{\max})^{0.75},\, 1\big),$$
:eqlabel:`eq_lm_glove`

带偏置 $b_w$ 和 $c_o$，且 $x_{\max} = 100$。权重 $h$ 让
频繁的对计得更多，直到一个上限。偏置吸收两个词计数的对数，因此内积再次落到接近
一个 pmi，只差一个常数。GloVe 与另外两种方法在
若干方面不同。它用学到的偏置拟合对数计数。它自己的指数
0.75 在 $h$ 里面，按计数给整对加权；GloVe 里没有任何东西
平滑上下文词的分布，而跳元模型的噪声指数和 `ppmi` 的上下文指数会这样做。不过首先要看的差别，是求和的指标，它只跑过非零
计数。一对从未出现的词从不进入损失，而
跳元模型在其噪声词里遇到这样的对，SVD 则拟合正 PMI 的那些零。

我们使用论文的优化器设置：学习率 0.05 的 AdaGrad，50 遍，以及两张表之和作为词向量。计数是另外两种方法的窗口计数，更新按小批量而不是按计数进行。我们不调它：词相似度没有开发划分，而在已评分的对上调参，就是在答案上调参。

```{.python .input #word-embeddings-glove}
%%tab pytorch
GLOVE = dict(epochs=50, lr=0.05, batch_size=65536, x_max=100)  # the paper's

def train_glove(X, epochs, lr, batch_size, x_max, seed=0, verbose=True):
    """GloVe on the nonzero entries of X; returns W + W~ on the CPU."""
    torch.manual_seed(seed)
    gen = torch.Generator(device).manual_seed(seed)
    C = X.tocoo()
    rows, cols = (torch.tensor(a, dtype=torch.long, device=device)
                  for a in (C.row, C.col))
    log_x = torch.tensor(np.log(C.data), dtype=torch.float32, device=device)
    h = torch.tensor(np.minimum((C.data / x_max) ** 0.75, 1),
                     dtype=torch.float32, device=device)
    W, Wt = (((torch.rand(V, DIM, device=device) - 0.5) / DIM)
             .requires_grad_() for _ in range(2))
    b, bt = (torch.zeros(V, device=device, requires_grad=True)
             for _ in range(2))
    # The paper's AdaGrad: squared gradients summed from 1, so a small
    # gradient makes a small step
    opt = torch.optim.Adagrad([W, Wt, b, bt], lr=lr,
                              initial_accumulator_value=1.0)
    for epoch in range(epochs):
        total = 0.0
        perm = torch.randperm(len(log_x), generator=gen, device=device)
        for i in range(0, len(perm), batch_size):
            j = perm[i:i + batch_size]
            r, c = rows[j], cols[j]
            err = (W[r] * Wt[c]).sum(1) + b[r] + bt[c] - log_x[j]
            loss = 0.5 * (h[j] * err ** 2).sum()
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
        if verbose and (epoch + 1) % 10 == 0:
            print(f'epoch {epoch + 1}: loss {total / len(log_x):.4f}')
    return (W + Wt).detach().cpu()

tic = time.time()
glove_vecs = train_glove(X, **GLOVE)
print(f'{time.time() - tic:.0f} s')
report(glove_vecs, 'GloVe')
```

损失在第十遍与第五十遍之间减半，向量与评分的相关在 WordSim353 上为 0.29，在 SimLex-999 上为 0.14。
在 WordSim353 上，这是另外两种方法所达到的一半，这一差距我们
在 :numref:`subsec_lm_we_eval` 再谈。

### 训练后的得分与平移后的 PMI（Trained Scores and Shifted PMI）

玩具语料库在每个得分都自由的地方确认了最优。我们在切片上的跳元模型靠近 :eqref:`eq_lm_sgns_optimum` 到什么程度？
我们把它的得分 $\mathbf{u}_o^\top \mathbf{v}_w$ 与右边
对 2,000 个最频繁的对作比较。右边必须使用
跳元模型被展示过的计数，它们与原始窗口计数在
两方面不同。下采样删掉了高频词的大多数出现，因此
窗口越过它们。抽出的宽度按
$(W - d + 1)/W$ 给距离 $d$ 加权，这与对宽度 1 到 5 的固定
窗口计数取平均相同。在自由得分最优处，每个点都会落在
虚线恒等线上。

```{.python .input #word-embeddings-scatter}
%%tab pytorch
# The counts SGNS is shown: windows over the subsampled stream (they reach
# past the deleted words), and a window size drawn from 1..WINDOW, which
# averages the fixed-window counts; three subsampling draws
rng = np.random.default_rng(0)
kept = [ids[keep_mask(ids, counts, T_SUB, rng)] for _ in range(3)]
X_seen = (sum(d2l.cooccurrence_counts(k, V, b) for k in kept
              for b in range(1, WINDOW + 1)) / (len(kept) * WINDOW)).tocoo()
top = np.argsort(-X_seen.data)[:2000]  # the most frequent (w, o) pairs
w, o = X_seen.row[top], X_seen.col[top]
n_word = np.asarray(X_seen.sum(1)).ravel()
n_ctx, N = np.asarray(X_seen.sum(0)).ravel(), X_seen.sum()
P = counts ** ALPHA / (counts ** ALPHA).sum()  # the noise of training
pmi_top = np.log(X_seen.data[top] * N / (n_word[w] * n_ctx[o]))
target = pmi_top - np.log(K) + np.log(n_ctx[o] / N / P[o])
score = (sgns_v[w] * sgns_u[o]).sum(1).numpy()
print(f'Pearson r = {np.corrcoef(target, score)[0, 1]:.2f} over {len(top)} '
      f'pairs; mean score - target {np.mean(score - target):+.2f}')
lim = [target.min(), target.max()]  # the diagonal, over the targets
d2l.plot([target, lim], [score, lim],
         r'$\mathrm{pmi}(w, o) - \log K + \log(p(o) / P(o))$',
         r'SGNS score $\mathbf{u}_o^\top \mathbf{v}_w$', fmts=('.', 'k--'),
         figsize=(3.5, 3.5))
```

这些点以大约 0.9 的 Pearson 相关跟着这条线，几乎没有
偏移可言。目标为负的地方云很窄，而在强关联的对之间铺得很开：它们大多数得分
落在线下方，还有一缕冲过线。“跳元模型就是 PMI
分解”是关于最优的陈述；训练五轮的模型
对频繁对靠近它，而不是停在它上面。

## 评估词向量（Evaluating Word Vectors）
:label:`subsec_lm_we_eval`

我们从一片切片得到三张表：SGNS、SVD-PPMI 和 GloVe。哪一张
最好？:citet:`Levy.Goldberg.Dagan.2015` 论证说，答案对方法的依赖比看起来更少：诸如噪声指数这样的设置，一种
方法的配方固定了、另一种却省略了，它们移动结果的程度与
方法的选择一样大。我们在切片上检验这一点。

### 方法与设置（Methods and Settings）

有没有哪项设置把 $\rho$ 移动得与方法选择一样多？为了弄清，23 次存下的运行同时变动两者：SGNS 的噪声指数 $\alpha \in
\{0, 0.75, 1\}$，带与不带下采样，各三个随机种子（seed）；
GloVe 三个种子；以及不需要种子的 SVD-PPMI，上下文
指数取 1 和 0.75。该单元打印种子 0 的 $\rho$ 及其区间
和各种子上的范围。作为现场核对，它的最后一行把
存下的 SGNS 默认运行与上面我们训练的那次并排放。

```{.python .input #word-embeddings-grid}
%%tab pytorch
def grid_row(method, E, seconds, **settings):
    """One run of the grid: its settings, rho and interval per rating set,
    and the cosines of the covered pairs (for paired comparisons)."""
    row = dict(method=method, seconds=round(seconds, 1), **settings)
    for name, p in SETS.items():
        r = d2l.spearman_eval(E, vocab, p)
        row[name] = dict(rho=r.rho, ci=r.ci, n=r.n_covered,
                         cosines=np.round(r.cosines, 6).tolist())
    return row

def write_json(path, records):
    with open(path, 'w') as f:
        json.dump(records, f)

ALPHAS = (0.0, 0.75, 1.0)  # SGNS noise exponents; SVD-PPMI takes 1 and ALPHA
CONFIG = json.loads(json.dumps(dict(  # everything the grid's numbers rest on
    corpus=hashlib.sha1(ids.astype(np.int64).tobytes()).hexdigest(), V=V,
    window=WINDOW, dim=DIM, K=K, t_sub=T_SUB, alpha=ALPHA, alphas=ALPHAS,
    epochs=EPOCHS, batch=BATCH, lr=LR, seeds=SEEDS, glove=GLOVE,
    sets={name: dict(sha1=d2l.DATA_HUB[SOURCES[name]][1], n=covered[name])
          for name in SETS})))

if 'we-grid' in RERUN:
    rows = []
    for seed in SEEDS:
        for alpha in ALPHAS:
            for sub in (True, False):
                tic = time.time()
                E, _ = train_sgns(ids, counts, alpha, sub, seed, verbose=False)
                rows.append(grid_row('SGNS', E, time.time() - tic,
                                     alpha=alpha, subsample=sub, seed=seed))
        tic = time.time()
        E = train_glove(X, **GLOVE, seed=seed, verbose=False)
        rows.append(grid_row('GloVe', E, time.time() - tic, alpha=None,
                             subsample=False, seed=seed))
    for alpha in (1.0, ALPHA):  # deterministic: one run each
        tic = time.time()
        E = svd_embed(d2l.ppmi(X, alpha=alpha), DIM)
        rows.append(grid_row('SVD-PPMI', E, time.time() - tic, alpha=alpha,
                             subsample=False, seed=0))
    d2l.lm_save_rerun(ARTIFACTS['we-grid'][1], lambda path: write_json(
        path, dict(config=CONFIG, runs=rows)))
key, file = ARTIFACTS['we-grid']
with open(d2l.lm_artifact(key, file if 'we-grid' in RERUN else None)) as f:
    grid = json.load(f)
assert grid['config'] == CONFIG, 'the grid was made with other settings'
grid = grid['runs']

def setting(r):
    return r['method'] + ('' if r['method'] == 'GloVe' else
                          f", alpha={r['alpha']:g}") + (
        ', subsampled' if r['subsample'] else '')

def runs(method, **settings):  # the grid's runs of one setting, by seed
    return sorted((r for r in grid if r['method'] == method and all(
        r[k] == v for k, v in settings.items())), key=lambda r: r['seed'])

summary = {}
for r in grid:
    if r['seed'] == 0:
        same = runs(r['method'], alpha=r['alpha'], subsample=r['subsample'])
        summary[setting(r)] = {}
        for name in SETS:
            rho = [s[name]['rho'] for s in same]
            summary[setting(r)][name] = (
                f"{r[name]['rho']:.3f} [{r[name]['ci'][0]:.2f}, "
                f"{r[name]['ci'][1]:.2f}]"
                + (f'; seeds [{min(rho):.3f}, {max(rho):.3f}]'
                   if len(same) > 1 else ''))
for name in SETS:  # one table per benchmark: the page's width
    print(pd.DataFrame(summary).T[[name]].to_string())
default = runs('SGNS', alpha=ALPHA, subsample=True)[0]
live = {name: d2l.spearman_eval(sgns_v, vocab, p, n_boot=0).rho
        for name, p in SETS.items()}
# The same on the device that made the grid; another device draws other
# random numbers, so the two then differ by a few hundredths
print('this run vs the grid (SGNS defaults, seed 0): ' + '; '.join(
    f"{n} {live[n]:.3f} vs {default[n]['rho']:.3f}" for n in SETS))
```

在 WordSim353 上，九行分成两组：SGNS 和 SVD-PPMI 的每一种设置都落在 0.52 与 0.59 之间，而 GloVe 独自停在 0.29。
在 SimLex-999 上，所有运行都落在 0.13 与 0.21 之间。即便 GloVe 区间的下端，0.18 和 0.08，也越过随机地板。图的左侧展示每种
方法在其默认设置下，带种子 0 的区间，
每个种子画成一个叉。右侧面板放大跳元模型。它展示
噪声指数改变时 $\rho$ 移动多远，以默认运行为基准，即带下采样的 $\alpha = 0.75$，其各种子均值
坐在虚线零线上。实线保留下采样，虚线
丢掉它；每条线是三个种子上的均值，其带
跨越它们。

```{.python .input #word-embeddings-grid-plot}
%%tab pytorch
methods = {'SGNS': runs('SGNS', alpha=ALPHA, subsample=True),
           'SVD-PPMI': runs('SVD-PPMI', alpha=ALPHA), 'GloVe': runs('GloVe')}
series, seeds = {}, {}
for k, name in enumerate(SETS):  # seed 0 and its interval; all seeds
    first = [rs[0][name] for rs in methods.values()]
    series[name] = ([d['rho'] for d in first], [d['ci'][0] for d in first],
                    [d['ci'][1] for d in first])
    xs, ys = zip(*[(i + 0.15 * (2 * k - 1), r[name]['rho'])
                   for i, rs in enumerate(methods.values()) for r in rs])
    seeds[name] = (xs, ys)
with d2l.plt.rc_context({'font.size': 12}):  # legible on a slide
    fig, axes = d2l.plt.subplots(1, 2, figsize=(7.5, 3.8))
    d2l.plot_intervals(list(methods), series, 'method', r'Spearman $\rho$',
                       axes=axes[0], marks={'seeds': ('x', seeds)})
    bands, styles = {}, []
    for k, name in enumerate(SETS):  # mean over seeds; the band spans them;
        # each set's rho less that of the setting used, at 0 on the plot
        for sub in (True, False):
            rho = np.array([[r[name]['rho'] for r in runs(
                'SGNS', alpha=a, subsample=sub)] for a in ALPHAS]) - np.mean(
                    [r[name]['rho'] for r in runs('SGNS', alpha=ALPHA,
                                                  subsample=True)])
            bands[f"{name}{'' if sub else ', no subsampling'}"] = (
                rho.mean(1), rho.min(1), rho.max(1))
            styles.append((f'C{k}', '-' if sub else '--'))
    d2l.plot_intervals(ALPHAS, bands, r'noise exponent $\alpha$',
                       rf'$\rho - \rho(\alpha = {ALPHA})$', kind='band',
                       reference=0.0, axes=axes[1])
    for line, band, (color, style) in zip(axes[1].lines, axes[1].collections,
                                          styles):  # hue: rating set, as left
        line.set(color=color, linestyle=style)
        band.set_color(color)
    axes[0].legend(fontsize='small')
    axes[1].get_legend().remove()  # below the figure: the bands fill it
    fig.legend(*axes[1].get_legend_handles_labels(), loc='lower center',
               ncol=2, fontsize='small')
    d2l.plt.tight_layout(rect=(0, 0.15, 1, 1))
```

SGNS 是否优于 SVD-PPMI？左侧它们的区间几乎
完全重叠，但这并不能了结，因为不成对的区间
会高估一个差的不确定性。两张表都在
同一批对上打分，对一张表难的对，往往对另一张也难。因此与 :numref:`sec_lm_eval_suites` 一样，我们在
同一批项目上比较它们。秩相关不是逐项得分的均值，因此
下一个单元重采样这些对，并在每次重采样上重算两个相关。种子范围说明一个差从一次运行到另一次运行移动多少。

```{.python .input #word-embeddings-grid-compare}
%%tab pytorch
def rank_corr(a, b):  # Spearman along the last axis, as in spearman_eval
    from scipy.stats import rankdata
    a, b = rankdata(a, axis=-1), rankdata(b, axis=-1)
    a, b = a - a.mean(-1, keepdims=True), b - b.mean(-1, keepdims=True)
    return (a * b).sum(-1) / np.sqrt((a * a).sum(-1) * (b * b).sum(-1))

sgns = runs('SGNS', alpha=ALPHA, subsample=True)
COMPARE = {  # name: (kind, runs A, runs B); a single run pairs every seed
    'SGNS - SVD-PPMI': ('method', sgns, runs('SVD-PPMI', alpha=ALPHA)),
    'SGNS - GloVe': ('method', sgns, runs('GloVe')),
    'SVD-PPMI - GloVe': ('method', runs('SVD-PPMI', alpha=ALPHA),
                         runs('GloVe')),
    'alpha 0.75 - 0': ('setting', sgns, runs('SGNS', alpha=0.0,
                                             subsample=True)),
    'alpha 1 - 0.75': ('setting', runs('SGNS', alpha=1.0, subsample=True),
                       sgns),
    'SVD alpha 0.75 - 1': ('setting', runs('SVD-PPMI', alpha=ALPHA),
                           runs('SVD-PPMI', alpha=1.0)),
    'subsampling on - off': ('setting', sgns, runs('SGNS', alpha=ALPHA,
                                                   subsample=False))}
rows = []
for label, (kind, A, B) in COMPARE.items():
    n = max(len(A), len(B))  # 3 seeds, or 1 (SVD) repeated
    pairs_ab = list(zip(A * (n // len(A)), B * (n // len(B))))
    for name, p in SETS.items():
        idx = vocab.token_to_idx
        human = p[[w1 in idx and w2 in idx for w1, w2 in
                   zip(p.word1, p.word2)]].score.to_numpy()
        a, b = (np.array(r[name]['cosines']) for r in (A[0], B[0]))
        assert len(a) == len(b) == len(human)  # the same pairs, in order
        boot = np.random.default_rng(0).integers(0, len(human),
                                                 (2000, len(human)))
        diff = rank_corr(a[boot], human[boot]) - rank_corr(b[boot],
                                                           human[boot])
        by_seed = [x[name]['rho'] - y[name]['rho'] for x, y in pairs_ab]
        rows.append(dict(comparison=label, kind=kind, set=name,
                         delta=rank_corr(a, human) - rank_corr(b, human),
                         ci_lo=np.quantile(diff, 0.025),
                         ci_hi=np.quantile(diff, 0.975),
                         seed_lo=min(by_seed), seed_hi=max(by_seed)))
deltas = pd.DataFrame(rows)
print(deltas.round(3).to_string(index=False))
for kind in ('method', 'setting'):
    d = deltas[deltas.kind == kind]
    big = d.loc[d.delta.abs().idxmax()]
    print(f'largest |delta rho| by {kind}: {abs(big.delta):.2f} '
          f'({big.comparison}, {big.set})')
```

PMI 的两种分解无法区分。SGNS 与 SVD-PPMI
在 WordSim353 上相差 0.01，在 SimLex-999 上相差更少，区间
跨过零。这正是 :eqref:`eq_lm_sgns_optimum` 让我们
对两张密切相关矩阵的两种分解所预期的。

0.75 次幂在 WordSim353 上对跳元模型有一点帮助。图的右侧，WordSim353 那条线在 0.75 处达到峰值，并向两端各下降大约百分之三。在表里，0.75 在每个种子上都以二到四个百分点胜过按频率的噪声，区间不含
零，并以相近的量胜过均匀噪声，处在可检测的边缘。在 SimLex-999 上它没有帮助：那条线从 $\alpha = 0$ 起缓缓
向下倾斜，均匀噪声在每个种子上都领先一到两个
百分点，同样处在可检测的边缘。下采样
改变 $\rho$ 的量，其符号在种子之间翻转，小到
三个种子显示不出来。在这片切片上，它的好处是速度：一轮
的中心少了一半。

大的差距只属于 GloVe。两种分解在 WordSim353 上都以大约
0.3 超过它，每个种子都是如此。在 SimLex-999 上，三种方法
得分都低，差距是 0.05，其区间包含零。因此我们
出发去检验的主张，在两种分解 PMI 的方法之间成立：那里检测不到方法之差，而一项设置，即
噪声指数，有可检测的效应。对 GloVe 它不成立。

GloVe 为什么落后？它的损失从未看见一对不出现的词，而
在三百万个词上，那是 98% 的对。损失里没有任何东西
把一个词与它从未遇见的上下文的得分往下推，而一个稀有
词，非零计数很少，几乎没有几项把它固定住。下一个单元把每个评分集里被覆盖的对，按其较稀有词的计数中位数切开，并在每一半上给种子 0 的表打分。

```{.python .input #word-embeddings-grid-rare}
%%tab pytorch
idx, rows = vocab.token_to_idx, {}
for name, p in SETS.items():
    p = p[[w1 in idx and w2 in idx for w1, w2 in zip(p.word1, p.word2)]]
    rarer = np.minimum(*(counts[[idx[w] for w in col]]
                         for col in (p.word1, p.word2)))
    rare = rarer < np.median(rarer)  # the pairs of rarer words
    for method, rs in methods.items():  # seed 0 of the grid-plot settings
        cos = np.array(rs[0][name]['cosines'])
        for half, m in (('rare half', rare), ('frequent half', ~rare)):
            rows.setdefault((name, half), {})[method] = rank_corr(
                cos[m], p.score.to_numpy()[m])
print('Spearman rho on each half of the covered pairs, split at the median '
      'count of the rarer word')
print(pd.DataFrame(rows).round(2).to_string())
```

在 WordSim353 上，GloVe 在两半都落后：在较稀有词的对上 0.21 对 0.53 和 0.54，在频繁的对上 0.40 对 0.61。差距在稀有词之间更宽，大约 0.3 对 0.2，方向与论证的第二部分所预测的一致，尽管每一侧只有一半的
对，这一差别是粗的。更要紧的是，频繁词之间仍有
差距。稀有并不是全部故事：从未进入损失的
对，也让 GloVe 在频繁词上付出代价。在
SimLex-999 上，每种方法得分都低，两半相差几个
百分点。

不是优化器的问题。在这里未展示的运行里，更多遍数、更小
小批量、其他学习率以及论文的距离加权
计数，都让 GloVe 远远落后于另外两种方法。更多文本会缩小
差距，练习 :exref:`ex_lm_we-glove-corpus` 测量缩小多少。Swivel :cite:`Shazeer.Doherty.Evans.ea.2016` 是针对
这一弱点设计的：它的损失给从未出现的对单独一项。我们的测量针对三百万个词，而 GloVe 是为
数十亿而建的。它已发布的向量，在六十亿个词元上训练，是
本节最后两项测试所用的那些。

对自己的语料库，SVD-PPMI 是很好的首选。它是
确定性的，只需几秒，并在两个集合上都与 SGNS 相当，其
上下文指数没有造成可检测的差别。SGNS 在文本上
流式处理，并能扩展到计数矩阵放不进内存的语料库；
用 SGNS 时，使用 0.75 次幂。

### 最近邻（Nearest Neighbors）

一个相关概括了一千对。一个词的最近邻，即与其行余弦最大的那些行，展示一张表
关于一个词学到了什么。

```{.python .input #word-embeddings-neighbors-def}
%%tab pytorch
#@save
def nearest_neighbors(E, vocab, word, k=5, exclude_self=True):
    """The k rows of E nearest to word's row in cosine, as a list of
    (token, cosine). vocab is a d2l.Vocab or a TokenEmbedding (whose
    unknown token at index 0 is never returned), or a Hugging Face
    tokenizer, for which word must be a single token."""
    if hasattr(vocab, 'token_to_idx'):
        i, skip = vocab.token_to_idx[word], [0]
        name = lambda j: vocab.idx_to_token[j]
    else:
        ids = vocab.encode(word, add_special_tokens=False)
        if len(ids) != 1:
            raise ValueError(f'{word!r} is {len(ids)} tokens, not one')
        i, skip, name = ids[0], [], lambda j: vocab.decode([j])
    Z = F.normalize(torch.as_tensor(E)[:len(vocab)].float(), dim=1)
    cos = Z @ Z[i]
    cos[skip + ([i] if exclude_self else [])] = -math.inf
    top = torch.topk(cos, k)
    return [(name(int(j)), float(c)) for c, j in zip(top.values, top.indices)]
```

*doctor* 是否如开头所希望的那样，落在 *physician* 旁边？

```{.python .input #word-embeddings-neighbors}
%%tab pytorch
tables = {'SGNS': sgns_v, 'SVD-PPMI': svd_vecs, 'GloVe': glove_vecs}
n_of = lambda w: f'{w} ({counts[vocab.token_to_idx[w]]:,} times)'
for w in ('doctor', 'chip', 'stock', 'bank'):  # a line per method
    print(n_of(w) + ''.join(f'\n  {m:9s} ' + ', '.join(
        t for t, _ in d2l.nearest_neighbors(E, vocab, w))
        for m, E in tables.items()))
print('on the slice: ' + n_of('physician'))
```

并没有。*Physician* 在切片上只出现 38 次，而 *doctor* 出现 205 次，那里的 *doctor* 多半是 *Doctor
Who* 里的 Doctor（Amy、Torchwood、TARDIS），或 *The X-Files* 里的角色
（Scully、Mulder、Skinner）。*Chip* 出现 30 次、义项很多，
每种方法得到的列表都像噪声。*Stock* 展示
更有意思的东西。在 SGNS 下，它的邻居来自金融
（*enterprises*、*financing*、*bankrupt*、*profits*），在 SVD-PPMI 下
多半来自好莱坞（*pictures*、*paramount*、*goldwyn*）：一个词，
两个义项，而方法决定哪一个赢得它的行。*Bank* 在三种方法下都坐在瑞士银行中间。GloVe 的列表总体上最嘈杂，与它的相关一致。最近邻描述的是语料库，不是
语言，而这片切片的文章里有不少
电视。

### 类比（Analogies）

词向量还有两项测试很出名，两者最好都当作关于评估的警示故事来读。第一项是类比：*king* $-$
*man* $+$ *woman* 靠近 *queen*。这类测试通常跑在
数十亿个词上训练的向量上，因此我们加载预训练的 GloVe-6B
向量，GloVe 作者在维基百科和新闻电讯的六十亿个词元上训练了它们。

```{.python .input #word-embeddings-token-embedding}
%%tab pytorch
#@save
class TokenEmbedding:
    """Token Embedding."""
    def __init__(self, embedding_name):
        self.idx_to_token, self.idx_to_vec = self._load_embedding(
            embedding_name)
        self.unknown_idx = 0
        self.token_to_idx = {token: idx for idx, token in
                             enumerate(self.idx_to_token)}

    def _load_embedding(self, embedding_name):
        idx_to_token, idx_to_vec = ['<unk>'], []
        data_dir = d2l.download_extract(embedding_name)
        # GloVe website: https://nlp.stanford.edu/projects/glove/
        # fastText website: https://fasttext.cc/
        with open(os.path.join(data_dir, 'vec.txt'), 'r') as f:
            for line in f:
                elems = line.rstrip().split(' ')
                token, elems = elems[0], [float(elem) for elem in elems[1:]]
                # Skip header information, such as the top row in fastText
                if len(elems) > 1:
                    idx_to_token.append(token)
                    idx_to_vec.append(elems)
        idx_to_vec = [[0] * len(idx_to_vec[0])] + idx_to_vec
        return idx_to_token, d2l.tensor(idx_to_vec)

    def __getitem__(self, tokens):
        indices = [self.token_to_idx.get(token, self.unknown_idx)
                   for token in tokens]
        vecs = self.idx_to_vec[d2l.tensor(indices)]
        return vecs

    def __len__(self):
        return len(self.idx_to_token)
```

对类比 $a : b :: c : x$，称为 3CosAdd 的方法用词
$x$ 作答，其单位向量与 $\mathbf{b} -
\mathbf{a} + \mathbf{c}$ 的余弦最大，三者都已归一化。若偏移 $\mathbf{b}
- \mathbf{a}$ 相对 $\mathbf{c}$ 很小，最近的词就是 $c$
自身，因此标准评估把查询词从
答案里排除。我们跑五个类比，带与不带这一排除。

```{.python .input #word-embeddings-analogy}
%%tab pytorch
check_sha1(d2l.download('glove.6b.100d'), 'glove.6b.100d')
glove6b = d2l.TokenEmbedding('glove.6b.100d')
Z6b = F.normalize(glove6b.idx_to_vec.float(), dim=1)

def analogy(a, b, c, exclude=True):
    """3CosAdd: the word x maximizing cos(x, b - a + c), for a : b :: c : x."""
    i = [glove6b.token_to_idx[w] for w in (a, b, c)]
    scores = Z6b @ (Z6b[i[1]] - Z6b[i[0]] + Z6b[i[2]])
    scores[[0] + (i if exclude else [])] = -math.inf  # 0 is <unk>
    return glove6b.idx_to_token[int(scores.argmax())]

QUERIES = [('man', 'woman', 'king'), ('paris', 'france', 'tokyo'),
           ('bad', 'worst', 'big'), ('walk', 'walked', 'go'),
           ('do', 'did', 'see')]
n_input = 0
for a, b, c in QUERIES:
    x, y = analogy(a, b, c), analogy(a, b, c, exclude=False)
    n_input += y in (a, b, c)
    print(f'{a}:{b} :: {c}:?  excluded -> {x:<8} not excluded -> {y}')
print(f'{n_input} of {len(QUERIES)} answers are a query word when the '
      'query words are not excluded')
```

排除查询词时，五个答案都对：*queen*、
*japan*、*biggest*、*went* 和 *saw*。不排除时，五个答案里有两个是查询词：*man* : *woman* :: *king* 得到 *king*，
*do* : *did* :: *see* 得到 *see*。那个出名的类比之所以成立，是因为
方法禁止答案 *king*，正如 :citet:`Linzen.2016` 指出的。一个
类比准确率（accuracy）若不问输入是否被排除，就几乎没有意义。

### 偏差（Bias）

词向量记录其文本的关联，包括刻板印象
:cite:`Bolukbasi.Chang.Zou.ea.2016`。第二项测试用一个方向去探测它们：沿 $\mathbf{he} -
\mathbf{she}$ 的单位向量 $\mathbf{g}$，以及每个词的单位向量在其上的投影。Bolukbasi 等人提出的修复的一个简化版本，从每个词里去掉
在 $\mathbf{g}$ 上的投影，使得没有词偏向
任何一边。

:citet:`Gonen.Goldberg.2019` 论证说，这是把偏差藏起来而不是
去掉它，我们可以检验这一论证。去掉之后，我们找出每个
职业的十个最近邻，并平均它们的*原来的*
投影。若去掉已经抹掉关联，一个职业的新邻居
偏向 *she* 或 *he* 的程度不会超过偶然所允许的。若它只是藏起来，它们的偏向仍会跟随该职业
自己原来的偏向。

```{.python .input #word-embeddings-bias}
%%tab pytorch
PROFESSIONS = ['nurse', 'receptionist', 'librarian', 'housekeeper',
               'hairdresser', 'nanny', 'secretary', 'homemaker', 'dancer',
               'teacher', 'engineer', 'carpenter', 'mechanic', 'architect',
               'programmer', 'surgeon', 'captain', 'philosopher',
               'scientist', 'manager']
g = F.normalize(Z6b[glove6b.token_to_idx['he']]
                - Z6b[glove6b.token_to_idx['she']], dim=0)
Z_hidden = F.normalize(Z6b - (Z6b @ g)[:, None] * g, dim=1)  # all words
lean = Z6b @ g  # every word's original projection on he - she
rows = []
for w in PROFESSIONS:
    near = [[glove6b.token_to_idx[t] for t, _ in
             d2l.nearest_neighbors(Z, glove6b, w, k=10)]
            for Z in (Z6b, Z_hidden)]
    i = glove6b.token_to_idx[w]
    rows.append(dict(word=w, before=float(lean[i]),
                     after=float(Z_hidden[i] @ g),
                     overlap=len(set(near[0]) & set(near[1])),
                     # the original lean of its neighbors after removal
                     neighbors=float(lean[near[1]].mean())))
bias = pd.DataFrame(rows).sort_values('before')
print(bias.round(3).to_string(index=False))
assert bias.after.abs().max() < 1e-6  # zero by construction
print(f'median overlap of the top 10 neighbors: '
      f'{bias.overlap.median():.0f} of 10\ncorrelation of a profession\'s '
      f'original projection with its neighbors\' after removal: '
      f'{np.corrcoef(bias.before, bias.neighbors)[0, 1]:.2f}')
```

去掉之前，*homemaker*（$-0.37$）和 *nurse*（$-0.28$）偏向
*she*，而 *manager*（$+0.28$）和 *captain*（$+0.21$）偏向
*he*。这些数字描述 GloVe-6B 的语料库如何使用这些词：
*secretary* 偏向 *he*（$+0.18$），大概因为在新闻电讯里
secretary 常常是国务卿（Secretary of State）。去掉之后，每个
投影按构造为零，而邻域几乎不变。
中位职业保留其 10 个最近邻中的 9 个，新
邻居仍按该词原来的方向偏向，在 20 个职业上相关约为
0.9。关联散布在许多
方向上，去掉其中一个，只是把它从一个探针那里藏起来。

## 静态向量与语言模型的表（Static Vectors and a Language Model's Table）
:label:`subsec_lm_static_vs_table`

我们回到本节开头的那张表。Qwen3-0.6B
:cite:`Yang.Li.Yang.ea.2025`，如 :numref:`sec_lm_d2l_checkpoint` 那样用 `d2l.load_qwen3` 加载，在其 5.96 亿个参数里有一张 151,936 行、
宽 1,024 的词元表。该单元计算这张表
占模型的份额，以及四个词的最近邻。对
开头的问题，它打印 *doctor* 与 *physician* 的余弦，
以及 *physician* 在 *doctor* 的邻居中的位次。

```{.python .input #word-embeddings-qwen-table}
%%tab pytorch
QWEN = 'Qwen/Qwen3-0.6B'
model = d2l.load_qwen3(QWEN, device=device)
tok = transformers.AutoTokenizer.from_pretrained(QWEN,
                                                 revision=model.revision)
table = model.token_emb.weight.detach().float()
n_params = sum(p.numel() for p in model.parameters())
_, _, files = d2l._qwen3_files(QWEN, model.revision)
n_file = 0
for path in files:  # what the checkpoint stores, from the file headers
    with safe_open(path, 'pt') as f:
        n_file += sum(math.prod(f.get_slice(k).get_shape()) for k in f.keys())
print(f'table {tuple(table.shape)}: {table.numel():,} of {n_params:,} '
      f'parameters ({table.numel() / n_params:.1%})\n  the checkpoint file '
      f'holds {n_file:,} numbers')
tied = (model.hf_config['tie_word_embeddings']
        and not hasattr(model, 'lm_head'))
print(f'tied: {tied}; the output layer multiplies by the same table')
assert tied and abs(table.numel() / n_params - 0.261) < 5e-4
words = ['doctor', 'bank', 'river', 'money']
near = lambda E, v, w: ', '.join(repr(t) for t, _ in
                                 d2l.nearest_neighbors(E, v, w))
for w in words:  # a line per table
    print(f'{w}\n  Qwen3-0.6B table   {near(table, tok, " " + w)}\n'
          f'  SGNS (this slice)  {near(sgns_v, vocab, w)}')
index = {'SGNS': (sgns_v, vocab.token_to_idx),
         'GloVe-6B': (Z6b, glove6b.token_to_idx),
         'Qwen3 table': (table, {w: tok.encode(' ' + w)[0] for w in words})}
for o in ('river', 'money'):  # one vector for both senses of "bank"
    print(f'cos(bank, {o}): ' + ', '.join(
        f'{m} {F.cosine_similarity(E[ix["bank"]], E[ix[o]], dim=0):.2f}'
        for m, (E, ix) in index.items()))
index['Qwen3 table'][1]['physician'], = tok.encode(' physician')  # one token
for m, (E, ix) in index.items():  # the opening's question, in numbers
    Z = F.normalize(E[:len(tok) if m == 'Qwen3 table' else None].float(),
                    dim=1)  # the table's rows for real tokens
    c = Z @ Z[ix['doctor']]
    c[[ix['doctor']] + ([0] if m != 'Qwen3 table' else [])] = -math.inf
    p = c[ix['physician']]  # index 0 of the word tables is <unk>
    print(f'{m:12s} cos(doctor, physician) {p:.2f}; physician is neighbor '
          f'{int((c > p).sum()) + 1:,} of {int(c.isfinite().sum()):,}')
del model, table
d2l.lm_free()
print(f'notebook: {time.time() - TIC:.0f} s')
```

这张表持有 5.96 亿个参数中的 1.56 亿个，即 26%：模型的四分之一是一张查找表。它是绑定的，因此输出层
乘的是同一矩阵。检查点（checkpoint）文件为每一次使用各存一份表，因此它持有的数比模型的参数更多，
从文件数出来的计数会高估模型的大小。

Qwen 表里的邻居与 SGNS 的邻居种类不同。*Doctor* 坐在 *doctors*、*Doctor*、doctor 的中文词，以及去掉前导空格的自身旁边，另外三个词
也同样坐在它们的拼写和译文中间。这张表有两项
工作。它把词元交给上面的层，那些层从上下文算出它的意思。因为它是绑定的，它也给该词元作为下一个词元打分，而 *doctor* 和 *Doctor* 在同样的地方被预测，因此
它们的行最终靠近。

现在我们可以回答一开始的问题。在 GloVe-6B 向量里，
在六十亿个词元上训练，*physician* 是离 *doctor* 最近的一行，
余弦 0.77。在 Qwen 的表里它排第六（0.65），紧跟在
*doctor* 自身的拼写和译文之后。在我们三百万个词的切片上，SGNS 把它放在大约 18,000 里的第 977 位，余弦 0.44：
*physician* 在那里很稀有，而 *doctor* 结交的是 *Doctor
Who*。只要文本足够、它们结交同样的同伴，训练确实会把同义词放到彼此旁边。

这样的表并不要求类别必须是词。任何取值很多的
分类变量都可以有一张：商店编号、
产品代码、邮政编码或用户 id。:citet:`Guo.Berkhahn.2016`
用一个从表格数据做预测的网络训练了这样的*实体嵌入*（entity embedding），行为相近的类别最终得到邻近的
行，正如同伴相似的词那样。对一家商店，每个取值一行
正是我们想要的，因为一家商店无论出现在哪里都是同一家商店。

一个词则不是。在我们切片上的 SGNS 下，*bank* 更靠近 *river*
（0.53）而不是 *money*（0.32），尽管它的最近邻是瑞士
银行。在 GloVe-6B 里次序反过来（0.33 和 0.57），而在 Qwen 的
表里两个余弦都不大（0.24 和 0.22）。每张表把 *bank* 放在
一个点上，而它的语料库决定这个点落在河岸与
保管我们钱的银行之间的何处。从词周围的句子算出的向量不必做选择，而
:numref:`sec_lm_bert` 会算出这样一个向量。

## 小结

词向量记录一个词在其他词附近出现的频繁程度，并与偶然情形下会出现的频繁程度相比较。在自由得分的最优处，带负采样的跳元模型用一对词的点互信息减去 $\log K$ 给它打分，再加上由噪声分布设定的偏移。
一份只有四个不同词的玩具语料库把这一点确认到优化器的精度，而在维基百科三百万个词上训练的模型，对频繁对紧跟着它。正 PMI 矩阵的截断 SVD
在几秒内算出这样的分解，并且在人类相似度评分上无法与跳元模型区分；而损失跳过从未出现之对的 GloVe，在这么小的语料库上落后。比较词
向量需要被覆盖的对、随机地板和成对差，
类比和偏差测试也需要对协议同样小心。每一张
静态表，无论是 word2vec 的还是语言模型的，都给一个词一个向量，
因此只要文本足够，*physician* 可以落在 *doctor* 旁边，但 *bank*
不能有两种意思；从上下文算出的向量接下来登场。

## 练习

1. **下采样与最优。** 相对频率 $f(w) > t$ 的词 $w$，其每一次出现以概率 $r_w =
   \sqrt{t/f(w)}$ 被保留；更稀有的词有 $r_w = 1$。
    1. 证明：在一份有 $N$ 个词元的语料库里，$w$ 被保留的出现次数的期望是 $N\sqrt{t f(w)}$。下采样因此用频率与 $t$ 的几何平均替换频率。它对两个高频词计数之比做了什么？
    1. 忽略删除之后窗口伸得更远这一点，使得一对以概率 $r_w r_o$ 存活，并像代码那样保留由完整计数算出的噪声分布
       $P$。证明：下采样文本上的自由得分最优是
       $s^*(w, o) + \log r_o - \log \bar r_w$，其中 $\bar r_w = \sum_{o'}
       r_{o'} X_{wo'} / \sum_{o'} X_{wo'}$。中心词的保留率为什么会消掉？
    1. 下采样把哪些得分降得最多，它的效应与 :eqref:`eq_lm_sgns_optimum` 里噪声指数的效应相比如何？
    1. 原文中距离为 6 的一对，可以进入跳元模型看见的计数。解释如何进入，并说明哪些对从中获益最多。

1. [code] **其他噪声词个数下的最优。** 用 $K = 1$、5 和 15 重跑 :numref:`subsec_lm_sgns_pmi` 的玩具核对。
    1. 运行之前，根据打印出的计数预测：在 $K = 1$ 且噪声按频率抽取时，哪些最优
       得分为正，以及为什么。然后核对你的预测，并核对最优
       对每个 $K$ 都遵循 :eqref:`eq_lm_sgns_optimum`。
    1. $\alpha = 0.75$ 时打印出的最优得分表并不
       对称，尽管计数是对称的：*steam* 和 *gas* 一种次序得
       $-0.86$，另一种次序得 $-0.81$。从 :eqref:`eq_lm_sgns_optimum` 的偏移解释这两个
       值。
    1. 从计数里删掉 *steam*–*gas* 这一对，把它的两项都置为零，再跑一次优化器。随着迭代进行，它的
       得分发生什么，正 PMI 和 GloVe 各自如何避开这个问题？
    1. 回到切片上，对 $K
       = 5$ 和 15 用 `shift=np.log(K)` 计算 SVD-PPMI，这正是跳元模型最优里包含的平移。
       在两个评分集上，用 :numref:`subsec_lm_we_eval` 那样的成对区间，把 $\rho$ 与未平移的 SVD-PPMI 比较。
       平移去掉了矩阵的哪些项，去掉它们有没有帮助？
   :exlabel:`ex_lm_we-toy-k`

1. [code] **类比准确率与宽度。** ● 下载 Google 类比集
   `questions-words.txt`（Apache-2.0），并在切片上用
   `DIM` $\in \{25, 50, 100, 300\}$ 训练 SGNS，每种三个种子。
    1. 报告被覆盖的问题个数，以及带与不带排除查询词的 3CosAdd 准确率，并给出种子范围。两种协议之差在哪个宽度上缩小？
    1. 对只在不排除时失败的那些问题，返回的是哪个查询
       词？把答案与 $\mathbf{b} -
       \mathbf{a}$ 的长度相对于 $\mathbf{c}$ 的长度联系起来。

1. [code] **中心表、上下文表，还是它们的和。** 在两个评分集上评估默认
   运行的 $\mathbf{U}$、$\mathbf{V}$ 和 $\mathbf{V} + \mathbf{U}$，差的成对区间按 :numref:`subsec_lm_we_eval` 计算。
    1. 你能检测出哪些差别？
    1. 解释为什么这一选择对跳元模型要紧，而对 Qwen3-0.6B 的绑定表并不出现。
    1. 用 $\mathbf{V} + \mathbf{U}$ 时，两个词的余弦含有
       项 $\mathbf{v}_w^\top \mathbf{u}_{w'}$。用
       :eqref:`eq_lm_sgns_optimum` 说明这些项度量什么。
   :exlabel:`ex_lm_we-tables`

1. [code] **连续词袋。** 连续词袋（continuous bag of words），word2vec 的另一个模型
   :cite:`Mikolov.Chen.Corrado.ea.2013`，把预测反过来：一个窗口里上下文向量的均值预测中心词。用每个窗口 $K$ 个噪声词实现
   它，并用同样的轮数预算和同样的噪声分布训练。在两个评分
   集上比较 $\rho$，并给出相对 SGNS 的成对区间，以及每轮秒数。
   连续词袋少做哪些更新，这对稀有词预测什么？

1. [code] **GloVe 与语料库大小。** ● :numref:`subsec_lm_we_eval` 的正文声称，GloVe 的差距随更多
   文本而缩小。检验它。对前两部分，把 `N_WORDS` 设为 3000 万，并
   跳过网格的那些单元，它们存下的结果属于
   三百万词的切片。
    1. 测量最频繁的 18,000 个词的计数矩阵中零项的份额。
    1. 用同样的设置训练 GloVe，并在更大的切片上计算 SVD-PPMI，用成对
       区间比较它们在 WordSim353 上的 $\rho$。零的份额下降时，差距是否缩小？
    1. 正文说，把 GloVe 的损失拟合得更好并不能合上
       差距。核对一种情形：在三百万词切片上再用十倍遍数训练一次 GloVe，并把
       损失和 $\rho$ 与 50 遍的那些比较。
   :exlabel:`ex_lm_we-glove-corpus`

1. [extended] **分类列的嵌入。** ●● 取 :numref:`sec_kaggle_house` 的房价，以及一个取值很多的分类列，例如街区。
    1. 证明：宽度为 $d$ 的表再接一个线性层，是独热向量的一个秩至多为 $d$ 的线性函数。在
       线性模型下，它何时才能与独热特征有任何不同？
    1. 用独热
       特征、以及宽度 $d \in \{2, 4, 32\}$ 的表，拟合 :numref:`sec_kaggle_house` 的线性模型，然后再
       在每一种上面接一个小的多层感知机（MLP）。在三个种子上比较该节的 $k$ 折验证
       误差。
    1. 画出宽度为 2 的表的各行，并说明价格相近的街区是否彼此靠近。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §19.1]{.kicker}

词嵌入（Word Embeddings）<br>**共现计数 · 带负采样的跳元模型 · 平移后的 PMI · SVD 与 GloVe · 评估 · 语言模型的表**
:::
:::

::: {.slide title="独热向量使每一对词都正交（One-Hot Vectors Make Every Pair of Words Orthogonal）"}
[问题]{.kicker}

- 词表有 17,997 项：每个词是长度为 17,997、只有一个 1 的向量。
- cos(*doctor*, *physician*) = cos(*doctor*, *banana*) = 0。
- 语言模型的词元表：独热向量乘这张表 = 每个词元一行。训练里没有任何东西说哪些词相近。

::: {.d2l-note .warn}
学到的一行记录文本的哪一种统计量，我们能否核对它？
:::
:::

::: {.slide title="学完这套幻灯片，你能够（By the End of This Deck You Can）"}
[目标]{.kicker}

- 计数共现，并把它们变成点互信息；
- 训练带负采样的跳元模型（SGNS）并解释其配方；
- 说出 SGNS 收敛到什么，并在玩具语料库上精确核对；
- 用 SVD 以闭式计算词向量；
- 公平比较词向量：覆盖、区间、成对差；
- 说出静态向量无法表示什么。

**想法：** 相似上下文里的词得到相似的向量。“你应当从一个词所结交的同伴来认识它”（Firth，1957）。

**贯穿例子：** WikiText-103（维基百科）的前 300 万个词，出现至少 10 次的词所成的词表（17,997 项），宽度为 5 的窗口，100 维向量，$K = 5$ 个噪声词。
:::

::: {.slide title="词向量打开本章的第一步（Word Vectors Open the Chapter's First Movement）"}
[本节位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 步骤 | 节 |
|---|---|
| 向量 | **词嵌入** |
| | 预训练编码器 |
| | 来自对比训练的文本嵌入 |
| 查找 | 稀疏、稠密与近似检索 |
| 使用找到的内容 | 检索增强生成 |
| | RAG 中的失败与修复 |
:::

::: {.col .narrow}
- **用到：** GPT 的绑定词元表；截断 SVD。
- **略过：** 连续词袋、fastText、层序 softmax、多种语言的向量。
:::
:::
:::

::: {.slide title="原始计数度量频率；PMI 度量关联（Raw Counts Measure Frequency; PMI Measures Association）"}
[共现计数]{.kicker}

$X_{wo}$：词 $o$ 出现在词 $w$ 的 5 个位置之内的频繁程度。

- 650 万个非零计数，占 3.24 亿个格子的 2%。
- 最大计数：*the*–*the* 141,058，*the*–*of* 116,432，*the*–*in*
  69,654。

$$\textrm{pmi}(w, o) = \log \frac{p(w, o)}{p(w)\, p(o)}$$

$p(w, o)$：所有对中的份额；$p(w)$、$p(o)$：它的边缘。当一对出现得比独立所预测的更频繁时为正：pmi(*the*, *of*) =
0.36，pmi(*the*, *the*) = $-0.27$，pmi(*prime*, *minister*) = 6.55，仅来自
166 个窗口。

::: {.d2l-note}
98% 的对从未出现：它们的 pmi 是 $-\infty$。
:::
:::

::: {.slide title="人类评分评判词向量；随机向量达到 0.13（Human Ratings Judge Word Vectors; Random Vectors Reach 0.13）"}
[人类相似度评分]{.kicker}

| 集合 | 人们按什么给词对评分 | 切片覆盖 |
|---|---|---|
| WordSim353 | 相关性与相似度：*cup*–*coffee* 高 | 353 中的 295 |
| SimLex-999 | 只按相似度：*clothes*–*closet* 低 | 999 中的 865 |

- $\rho$：词对余弦与评分之间的 Spearman 相关；95% 区间来自对词对重采样。
- 随机向量，20 个种子：$-0.10$ 到 $0.13$，以及 $-0.05$ 到 $0.04$。

::: {.d2l-note}
一种方法必须先越过这条地板，它的 $\rho$ 才有意义。
:::

[Finkelstein et al., 2002; Hill, Reichart and Korhonen, 2015]{.small}
:::

::: {.slide title="负采样每对只需 6 个得分，而不是 17,997（Negative Sampling Needs 6 Scores per Pair, Not 17,997）"}
[带负采样的跳元模型]{.kicker}

中心向量 $\mathbf{v}_w$（表 $\mathbf{V}$），上下文向量
$\mathbf{u}_o$（表 $\mathbf{U}$），得分 $\mathbf{u}_o^\top
\mathbf{v}_w$；噪声词 $o_1, \ldots, o_K$ 从噪声
分布 $P$ 抽出；sigmoid $\sigma(s) = 1/(1 + e^{-s})$：

$$\ell(w, o) = -\log \sigma(\mathbf{u}_o^\top \mathbf{v}_w) - \sum_{k=1}^{K} \log \sigma(-\mathbf{u}_{o_k}^\top \mathbf{v}_w)$$

- 没有层的 GPT，预测一个词的邻居。
- 词表上的 softmax：每对 17,997 个得分。负采样：
  $1 + K = 6$ 个二元得分，例如 (*steam*, *piston*) 目标为 1，五个
  噪声词目标为 0。

::: {.d2l-note}
两张表：若只有一张，一个词与自身的得分 $\|\mathbf{v}_w\|^2$
永远不能为负，然而大多数词从未出现在自身附近。
:::
:::

::: {.slide title="三项选择决定损失看见哪些对（Three Choices Decide Which Pairs the Loss Sees）"}
[word2vec 配方]{.kicker}

| 选择 | 规则 | 为什么 |
|---|---|---|
| 下采样 | 以概率 $\max(1 - \sqrt{t/f(w)}, 0)$ 丢掉每次出现，$t = 10^{-4}$ | 带 *the* 的对教得少，代价最大 |
| 噪声 | $P(o) \propto n(o)^{0.75}$ | 稀有词被抽到的次数多于其频率 |
| 窗口 | 每个中心宽度 $b \sim \{1, \ldots, 5\}$ | 近词计得更多：距离 $d$ 加权 $(6 - d)/5$ |

$f(w)$：文本中属于 $w$ 的份额；$n(o)$：$o$ 的出现次数。

- 一个槽是一个被打分的对。小批量的一行：10 个上下文槽，每个
  带 5 个噪声槽，共 60 个。
- 空的上下文槽及其噪声槽被掩出损失。

::: {.d2l-note}
要记住的是 0.75 次幂：它会在最优里回来。
:::
:::

::: {.slide title="核对：下采样和 0.75 次幂有多强？（Check: How Strong Are Subsampling and the 0.75 Power?）"}
[核对]{.kicker}

一个词占文本的 1%。一次出现以什么概率被保留？一个词比另一个频繁 100 倍。它作为噪声被抽到的次数多多少？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 以 $\sqrt{10^{-4}/10^{-2}} = 0.1$ 保留。被抽到
$100^{0.75} \approx 32$ 倍那么多次，而不是 100 倍。在切片上，下采样
留下 280 万个位置中的 140 万个作为中心。
:::
:::
:::

::: {.slide title="五轮给出与人类评分相关 0.56 的向量（Five Epochs Give Vectors That Correlate 0.56 with Human Ratings）"}
[训练]{.kicker}

::: {.cols .vc}
::: {.col}
@!word-embeddings-sgns-train
:::

::: {.col .narrow}
- 每个槽的损失（一个被打分的对，真实或噪声）；它从 $\log 2 =
  0.693$ 起步。
- $\mathbf{V}$ 的 $\rho$：0.56（0.48 到 0.64）和 0.18；随机向量
  至多达到 0.13 和 0.04。
- V+U，两张表之和：稍高一点。
- SimLex-999 更难：窗口记录相关性，不是相似度。
:::
:::
:::

::: {.slide title="I. 得分自由时，每一对都是它自己的逻辑回归（I. With Free Scores, Each Pair Is Its Own Logistic Regression）"}
[最优]{.kicker}

假定每个得分 $s(w, o)$ 都可以自由选择。在语料库上求和后，对 $(w, o)$ 出现

- 作为正例 $X_{wo}$ 次（它的计数）；
- 作为噪声对 $K\, n_w\, P(o)$ 次：以 $w$ 为中心的 $n_w = \sum_o X_{wo}$
  对中的每一对抽出 $K$ 个噪声词，每一次以
  概率 $P(o)$ 等于 $o$。

一个自由得分遇到 $a$ 个正例和 $b$ 个负例：

$$-a \log \sigma(s) - b \log \sigma(-s) \;\Rightarrow\; -a(1 - \sigma(s)) + b\,\sigma(s) = 0 \;\Rightarrow\; s = \log \frac{a}{b}$$

::: {.d2l-note}
最好的得分是正例与负例之比的对数。
:::
:::

::: {.slide title="II. 在自由得分最优处，SGNS 得分是平移后的 PMI（II. At the Free-Score Optimum, SGNS Scores Are Shifted PMI）"}
[最优]{.kicker}

取 $a = X_{wo}$，$b = K\, n_w\, P(o)$，$p$ 为词频：

$$\boxed{s^*(w, o) = \log \frac{X_{wo}}{K\, n_w\, P(o)} = \textrm{pmi}(w, o) - \log K + \log \frac{p(o)}{P(o)}}$$

- 噪声按频率（$P = p$）：得分矩阵 $\mathbf{V}\mathbf{U}^\top$
  分解 $\textrm{pmi} - \log K$。
- 幂 0.75：稀有上下文词得到更低的得分，对抗 PMI 偏向
  稀有对。

::: {.d2l-note .warn}
只在得分自由时成立：100 列装不下每一个 pmi，也没有有限
得分能达到 $-\infty$。
:::

[Levy and Goldberg, 2014; Levy, Goldberg and Dagan, 2015]{.small}
:::

::: {.slide title="四词语料库把最优确认到 10⁻⁷（A Four-Word Corpus Confirms the Optimum to 10⁻⁷）"}
[玩具语料库]{.kicker}

右：四个词的 40 个词元，窗口 1，$K = 5$。L-BFGS 把
$\textrm{pmi} - \log K$ 匹配到 $10^{-7}$；最大的 pmi 0.75 低于
$\log 5$，因此每个最优得分都是负的。

![](../img/mdl-lm-encoders-sgns-pmi.svg)
:::

::: {.slide title="正 PMI 的 SVD 是闭式对应物（The SVD of Positive PMI Is the Closed-Form Counterpart）"}
[分解计数]{.kicker}

- 正 PMI：$\max(\textrm{pmi}, 0)$。缺失的对留在 0，因此
  矩阵保持稀疏：550 万个正项。
- 秩 100 的截断 SVD，几秒。词向量：左奇异向量
  按 $\sqrt{\sigma_i}$ 缩放，$\sigma_i$ 为奇异值。
- Eckart–Young：最佳秩 $k$ 逼近，残差
  $\sqrt{\sum_{i > k} \sigma_i^2}$（核对到舍入误差）。

| | WordSim353 | SimLex-999 |
|---|---|---|
| SGNS | 0.56 | 0.18 |
| SVD-PPMI | 0.57 | 0.19 |
:::

::: {.slide title="GloVe 拟合对数计数，但只在计数非零处（GloVe Fits Log Counts, but Only Where a Count Is Nonzero）"}
[GloVe]{.kicker}

$$\sum_{X_{wo} > 0} h(X_{wo}) \big(\mathbf{u}_o^\top \mathbf{v}_w + b_w + c_o - \log X_{wo}\big)^2$$

- $h(x) = \min((x/100)^{0.75}, 1)$：频繁的对计得更多，直到一个上限。
- 偏置 $b_w$、$c_o$ 吸收 $w$ 和 $o$ 的对数计数：内积再次接近一个 pmi，只差一个常数。
- 论文的优化器设置用在我们的计数上，未调参：$\rho = 0.29$ 和
  0.14。

::: {.d2l-note}
一对从未出现的词从不进入损失：这片切片上 98% 的对。
:::
:::

::: {.slide title="训练后的 SGNS 得分跟随平移后的 PMI，r ≈ 0.9（Trained SGNS Scores Follow Shifted PMI, r ≈ 0.9）"}
[训练后的得分]{.kicker}

::: {.cols .vc}
::: {.col .narrow}
@!word-embeddings-scatter
:::

::: {.col}
- 2,000 个最频繁的对；虚线：自由得分最优。
- SGNS 看见的计数：下采样后的流，以及抽出的窗口宽度，
  它们对宽度 1 到 5 的固定窗口取平均。
- 0 以下很紧；在强关联的对之间，大多数得分够不到
  这条线，有些冲过它。
:::
:::
:::

::: {.slide title="SGNS 与 SVD-PPMI 一致；GloVe 在 WordSim353 上落后（SGNS and SVD-PPMI Agree; GloVe Trails on WordSim353）"}
[评估]{.kicker}

@!word-embeddings-grid-plot

- 左：默认设置，种子 0 及其区间，叉表示 3 个种子。每个
  区间都越过随机地板。
- 右：SGNS，$\rho$ 减去它在 $\alpha = 0.75$ 处的值；3 个种子的均值与范围。
:::

::: {.slide title="核对：SGNS 是否优于 SVD-PPMI？（Check: Is SGNS Better than SVD-PPMI?）"}
[核对]{.kicker}

在 WordSim353 上，SGNS 得 0.56，SVD-PPMI 在同样的 295 对上得 0.57。
不成对区间：0.48 到 0.64，以及 0.48 到 0.65。哪一个更好？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 在同一批重采样的对上给两者打分：差是
$-0.01$，区间 $-0.08$ 到 0.05。检测不到差别。报告
“相近”，而不是一个次序。
:::
:::
:::

::: {.slide title="PMI 分解打平；大差距只属于 GloVe（PMI Factorizations Tie; the Large Gap Is GloVe's Alone）"}
[成对差]{.kicker}

| 比较（WordSim353） | $\Delta\rho$ | 区间 | 种子 |
|---|---|---|---|
| SGNS − SVD-PPMI | −0.01 | −0.08 到 0.05 | −0.02 到 −0.01 |
| SGNS − GloVe | 0.27 | 0.17 到 0.38 | 0.27 到 0.30 |
| 噪声 0.75 − 0 | 0.03 | 0.003 到 0.07 | 0.01 到 0.04 |
| 噪声 0.75 − 1 | 0.04 | 0.01 到 0.06 | 0.02 到 0.04 |
| 下采样开 − 关 | 0.03 | −0.02 到 0.08 | −0.01 到 0.04 |

- GloVe 从未看见那 98% 不出现的对。它在较稀有词的对上落后
  大约 0.3，在频繁的对上落后 0.2。不是
  优化器；更多文本缩小差距。
- SimLex-999：方法之间检测不到差别；对噪声
  指数，均匀噪声稍稍领先，处在可检测的边缘。

::: {.d2l-note .rule}
SVD-PPMI：确定性，几秒，在这里与 SGNS 一样好。SGNS：保留 0.75
次幂，它在 WordSim353 上每个种子都胜过 1（SimLex-999 上则否）。
:::
:::

::: {.slide title="邻居描述语料库：在维基百科上，一位医生会穿越时间（Neighbors Describe the Corpus: On Wikipedia a Doctor Travels in Time）"}
[最近邻]{.kicker}

| 词 | SGNS | SVD-PPMI |
|---|---|---|
| doctor | vincent, amy, torchwood, tardis, utterson | scully, skinner, mulder, jackman, amy |
| stock | enterprises, purchasing, financing, bankrupt, profits | pictures, shops, paramount, share, goldwyn |
| bank | ubs, winterthur, asset, swiss, banks | ubs, winterthur, merger, suisse, banks |

- *stock*：SGNS 是金融，SVD-PPMI 是电影公司；一行，两个
  义项。

::: {.d2l-note}
*Physician* 在 SGNS 下是大约 18,000 里的第 977 位：它在切片上出现 38 次（*doctor* 205 次），而这片切片里的医生来自 *Doctor Who*
和 *The X-Files*。
:::
:::

::: {.slide title="3CosAdd 找到 Queen，只因为 King 被排除（3CosAdd Finds Queen Only Because King Is Excluded）"}
[类比]{.kicker}

$a : b :: c : x$ 由 $\arg\max_x \cos(\mathbf{x}, \mathbf{b} -
\mathbf{a} + \mathbf{c})$ 作答，在 GloVe-6B、100 维上：

@!word-embeddings-analogy

::: {.d2l-note .rule}
说明查询词是否被排除。若不排除，$\mathbf{b} - \mathbf{a} + \mathbf{c}$ 的最近词
常常是 $c$（Linzen，2016）。
:::
:::

::: {.slide title="去掉 He–She 方向，只是把偏差从一个探针那里藏起来（Removing the He–She Direction Hides the Bias from One Probe）"}
[偏差]{.kicker}

20 个职业在 GloVe-6B 中沿
$\mathbf{he} - \mathbf{she}$ 的单位向量上的投影，然后去掉该投影：

| | homemaker | nurse | captain | manager |
|---|---|---|---|---|
| 去掉前的投影 | −0.37 | −0.28 | 0.21 | 0.28 |
| 保留的前 10 个邻居 | 5 | 9 | 8 | 8 |

- 去掉之后每个投影都是 0；中位职业保留 10 个邻居中的 9
  个。
- 新邻居原来的偏向跟随该词的偏向：相关约 0.9。

[Bolukbasi et al., 2016; Gonen and Goldberg, 2019]{.small}
:::

::: {.slide title="语言模型的表把拼写归在一起，Bank 仍是一个点（A Language Model's Table Groups Spellings, and Bank Stays One Point）"}
[静态向量]{.kicker}

Qwen3-0.6B，一个语言模型，把它的输出层绑定到它的词元表。

| 词 | Qwen3-0.6B 表中最近的行 |
|---|---|
| doctor | ' doctors', ' Doctor', '医生', 'Doctor', 'doctor' |
| bank | ' Bank', 'bank', 'Bank', '银行', '_bank' |

| 余弦 | SGNS（切片） | GloVe-6B | Qwen3 表 |
|---|---|---|---|
| *bank*, *river* | 0.53 | 0.33 | 0.24 |
| *bank*, *money* | 0.32 | 0.57 | 0.22 |
| *doctor*, *physician*（位次） | 0.44（第 977） | 0.77（第 1） | 0.65（第 6） |

::: {.d2l-note}
每个词一行：语料库决定 *bank* 坐在它两个
义项之间的何处。
:::
:::

::: {.slide title="核对：Qwen3-0.6B 有多少是它的词元表？（Check: How Much of Qwen3-0.6B Is Its Token Table?）"}
[核对]{.kicker}

Qwen3-0.6B：151,936 个词元、宽 1,024，596,049,920 个参数，输出
层绑定到这张表。表占多大份额？一份把输入和输出的表分开存储的文件持有多少个数？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** $151{,}936 \times 1{,}024 = 155{,}582{,}464$，即 26.1%。该
文件持有 $596{,}049{,}920 + 155{,}582{,}464 = 751{,}632{,}384$。
:::
:::
:::

::: {.slide title="词向量是共现计数的一种分解（A Word Vector Is a Factorization of Co-occurrence Counts）"}
[回顾]{.kicker}

- 计数：650 万个非零，占矩阵的 2%。PMI 把关联
  与频率分开。
- SGNS：每对 $1 + K$ 次二元决定。它的自由得分最优是
  $\textrm{pmi} - \log K$ 加上噪声偏移：在玩具
  语料库上精确到 $10^{-7}$，在切片上 $r \approx 0.9$。
- SVD-PPMI 与 SGNS 相当（WordSim353 上 0.57 和 0.56）。GloVe 在那里落后
  大约 0.3；它的损失从未看见那 98% 不出现的对。
- 类比需要排除查询词；去掉一个方向，只是把
  偏差从一个探针那里藏起来。
- 同义词需要文本：*physician* 在
  GloVe-6B 里是离 *doctor* 最近的一行，在切片上是第 977 位。
- 每个词一个点，在 word2vec 的表里和在 Qwen3-0.6B 的表里都是如此，后者占该模型的四分之一。

**下一节：** 一个编码器，给每个词元一个由其句子算出的向量。
:::
