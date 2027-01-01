# 去重与去污染（Deduplication and Decontamination）
:label:`sec_lm_dedup`

<!-- Rights rule P1 (for maintainers): no cell prints text of our own crawl
extraction (c0, c1, c2). Displayed text is FineWeb's (ODC-By) from the audit
stream and its same-host documents, or benchmark items under their licences;
everything else about the crawl is counts, hashes and ids. -->

:numref:`sec_lm_quality_filtering` 的过滤器（filter）一次只评判一个页面。
它们能把一份手册和一则爱情咒语广告分开，却注意不到自己刚刚第三次留下了同一份手册。网上到处是这样的重复。镜像站点整页复制，博客把一篇帖子加上一段再发一遍，商店软件则在成千上万件商品下面印同一则银行卡支付说明。在带有重复的语料（corpus）上训练的模型（model）会一遍又一遍读到这些文本，而模型读得多的东西，它会学会逐字复现。这些重复还占用了本可以更好地用在新文本上的算力（compute）。

精确重复（exact duplicate）容易找到：给每份文档（document）做哈希（hash），再查找相等的哈希。
真正要紧的重复很少是精确的。下面的单元格打印 FineWeb 输出里同一音乐博客的两篇帖子，第二篇是第一篇加上一段，而它们的 SHA-256 哈希毫无共同之处。要抓住这样一对，我们需要一种相似度（similarity）度量，而比较每一对文档则做不到：该单元格测得每对大约八微秒，对我们这条流的 20,000 份文档是半小时，对十亿份则大约是 $10^5$ 年。

出路要回到 Andrei Broder：他在 1997 年需要在 AltaVista 搜索引擎的索引里找出近重复（near-duplicate）页面。给每份文档一个短的*签名*（signature），使得两个签名在任一位置上一致的概率等于这两份文档的相似度。把签名切成片段，用这些片段作为哈希表（hash table）的键，相似的文档就会在同一个桶（bucket）里相遇，而不必与其余文档比较。片段如何切开决定一个阈值（threshold），我们可以像调任何分类器（classifier）那样，在带标签的对上调节它。本节构建这个签名，对照其推导加以核验并加以调节，然后补上两种能看见文档签名看不见的东西的方法：本来不同的文档所共享的长片段，以及用别的话表达同一意思的文档。本节最后落到最要紧的那些重复——泄漏进训练数据的测试题——以及 :numref:`sec_lm_crawl` 开始写下的清单（manifest）的最后三个阶段。

```{.python .input #dedup-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #dedup-extras}
%%tab pytorch
import collections
import difflib
import gzip
import hashlib
import io
import itertools
import json
import os
import pathlib
import re
import resource
import sys
import textwrap
import time
import unicodedata
import pandas as pd
from datasketch import MinHash, MinHashLSH
from scipy import stats
```

本笔记本（notebook）里的一切都在 CPU 上运行，使用四个工作进程（worker process），几分钟即可完成，大约占用 7 GiB 内存。有两项输入曾在 GPU 上做过一次，并从已登记的文件读取：由 Qwen3.5-4B 写出的释义（paraphrase）测试题，以及由 Qwen3-Embedding-0.6B 做出的测试题嵌入（embedding）和 FineWeb 文档窗口（window）的嵌入。带标签的对、对我们这次爬取的决定、清单以及本节的数字也都已登记，这样读者的一次运行可以与我们的对照。把 `D2L_RERUN` 设为 `ARTIFACTS` 中的名字，会在新名字下重新生成那些文件。`dedup-plants` 和 `dedup-emb` 需要 GPU，而 `dedup-plants` 单独运行，或与 `dedup-pairs` 一起运行，因为检测器（detector）会在写出植入（plant）题的那个单元格之前读取它们。最后一个单元格把本次运行算出的任何结果与已登记的结果比较。

```{.python .input #dedup-config}
%%tab pytorch
K = 128            # MinHash rows per signature
TAU = 0.8          # a pair is a near-duplicate when its Jaccard is >= TAU
R_GRID = (4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 16)  # rows; b = K // r
SEEDS = (0, 1, 2)  # hash seeds 0xD2 + s (seed 0 is the specification's)
N_GRAM = 13        # word n-grams of the decontamination index (GPT-3)
N_WORKERS = min(4, os.cpu_count())  # each spawned worker imports d2l
PARAPHRASER = 'Qwen/Qwen3.5-4B'      # writes the paraphrased plants (GPU)
EMBEDDER = 'Qwen/Qwen3-Embedding-0.6B'
GPU = torch.cuda.is_available()
ARTIFACTS = {  # name: (registered key, file a regeneration writes)
    'dedup-plants': ('lm-contam-plant-v1', 'lm-contam-plant-v1.jsonl'),
    'dedup-pairs': ('lm-dedup-pairs-v1', 'lm-dedup-pairs-v1.jsonl.gz'),
    'dedup-emb': ('lm-data-dedup-emb-v1', 'lm-data-dedup-emb-v1.npz'),
    'dedup-results': ('lm-data-dedup-results-v1',
                      'lm-data-dedup-results-v1.json'),
    'dedup-c2': ('lm-c2-docs-v1', 'lm-c2-docs-v1.jsonl.gz'),
    'dedup-manifest': ('lm-corpus-manifest-v1', 'lm-corpus-manifest-v1.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)
assert GPU or not ({'dedup-plants', 'dedup-emb'} & RERUN), (
    'these regenerations need a GPU')
# The plants are written by a run of their own, with the pairs at most (the
# detectors read them before the cell that makes them); register, then the
# rest. A regeneration run compares only with what is registered already.
assert 'dedup-plants' not in RERUN or RERUN <= {'dedup-plants',
                                                'dedup-pairs'}, (
    'regenerate dedup-plants (and dedup-pairs) first, then register them')
PLANTS_PENDING = 'dedup-plants' in RERUN
R, TIMES, MEM = {}, {}, {}  # results (compared at the end); wall clocks
# and memory sizes (depend on the machine and Python: never compared)
ATTRIBUTION = ('Text: FineWeb, HuggingFaceFW/fineweb, CC-MAIN-2025-05 '
               '(ODC-By 1.0)')


def say(*args, sep=' '):
    """print, each line wrapped to the page's 100 columns."""
    print('\n'.join(l if len(l) <= 100 else textwrap.fill(
        l, 100, subsequent_indent='    ', break_long_words=False,
        break_on_hyphens=False) for l in sep.join(map(str, args)).split('\n')))


say(f'K={K}, TAU={TAU}, seeds {[hex(0xD2 + s) for s in SEEDS]}, '
    f'workers {N_WORKERS}, GPU={GPU}, regenerating: '
    f'{", ".join(sorted(RERUN)) or "none"}')
```

已登记的文件里没有一份持有我们这次爬取的文本。带标签的对存成文档编号和编辑参数，读取它们的单元格从 FineWeb 的流重建每一对的两段文本。植入的测试集（test set）持有按其许可存放的基准题目、FineWeb 编号和字符偏移，并对每一条释义保存其提示（prompt）的哈希以及模型的修订版本。嵌入只来自 FineWeb 文本和基准题目。对我们这次爬取的决定以及清单，则是编号、原因代码、计数和哈希。

<!-- Registered (run step, 2026-11-21): the six keys of the `#@save` block below. The section also reads `lm-data-audit-stream-v1` (with the host_pair rows), `lm-data-emb-qwen3emb-v1`, `lm-c1-docs-v1` and `lm-data-quality-results-v1` (20.2), `lm-c0-docs-v1` and `lm-data-crawl-results-v1` (20.1), and the reference tokenizer `lm-r2-tokenizer-v1` (20.6); GSM8K and ARC-Challenge through chapter 18's keys, MMLU through chapter 18's loader. -->

```{.python .input #dedup-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-contam-plant-v1'] = (  # 100 GSM8K, ARC-Challenge and
    # MMLU test items each, verbatim, reformatted and paraphrased by
    # Qwen3.5-4B, with FineWeb ids and offsets (20.3); MIT, CC BY-SA 4.0
    d2l.LM_DATA_URL + 'lm-contam-plant-v1.jsonl',
    '54e171c603a7133729715881267efb4e2f35a503')
d2l.DATA_HUB['lm-dedup-pairs-v1'] = (  # 12,000 labelled pairs as ids and
    # edit parameters, no text (20.3)
    d2l.LM_DATA_URL + 'lm-dedup-pairs-v1.jsonl.gz',
    '366ff9d4242d86faffa6796c1af130cb022c8860')
d2l.DATA_HUB['lm-data-dedup-emb-v1'] = (  # Qwen3-Embedding vectors of the
    # benchmark items and of 128-word windows of FineWeb documents (20.3)
    d2l.LM_DATA_URL + 'lm-data-dedup-emb-v1.npz',
    'a1d73933ad4fa3a34b53427802c003962d2c0532')
d2l.DATA_HUB['lm-c2-docs-v1'] = (  # keep or drop, stage and reason for
    # every c0 document, no text (20.3)
    d2l.LM_DATA_URL + 'lm-c2-docs-v1.jsonl.gz',
    '9bb87a9e2572038a42f64fcd921ab8661f26b0d4')
d2l.DATA_HUB['lm-corpus-manifest-v1'] = (  # the nine-stage manifest of
    # lm-corpus-v1 (20.3)
    d2l.LM_DATA_URL + 'lm-corpus-manifest-v1.json',
    '4c2ff314b12af6863aadf776801939e2853637e2')
d2l.DATA_HUB['lm-data-dedup-results-v1'] = (  # 20.3's numbers
    d2l.LM_DATA_URL + 'lm-data-dedup-results-v1.json',
    '90e8d6b236630aad59762b8d13824acf35492f5d')

DEDUP_KEYS = tuple(key for key, _ in ARTIFACTS.values())
UPSTREAM = ('lm-data-audit-stream-v1', 'lm-data-emb-qwen3emb-v1',
            'lm-c1-docs-v1', 'lm-data-quality-results-v1', 'lm-c0-docs-v1',
            'lm-data-crawl-results-v1', 'lm-r2-tokenizer-v1', 'gsm8k-test',
            'arc-challenge-test')
for name, keys in (('this section', DEDUP_KEYS), ('upstream', UPSTREAM)):
    say(f'{name}: registered', ', '.join(
        k for k in keys if k in d2l.DATA_HUB) or 'none', '| pending:',
        ', '.join(k for k in keys if k not in d2l.DATA_HUB) or 'none')
say('MMLU test:', d2l.EVAL_TASKS['mmlu'].dataset,
    d2l.EVAL_TASKS['mmlu'].revision[:8], '(chapter 18 loader)')
```

开头的单元格读取 :numref:`sec_lm_quality_filtering` 审计流（audit stream）的 20,000 份文档，再加 6,000 份，来自 1,500 个主机（host）、每个主机四页，这样同一站点的页面可以彼此比较。它找出并非完全相同、却最相似的一对同主机页面，打印它们不同的那些行，然后给 1,000 份文档之间所有对的精确比较计时。

```{.python .input #dedup-opening}
%%tab pytorch
STREAM = pd.read_parquet(d2l.lm_artifact('lm-data-audit-stream-v1'))
SLICE = STREAM[STREAM.role.isin(['stream', 'host_pair'])].reset_index(
    drop=True)
SLICE['host'] = [d2l._url_host(u) for u in SLICE.url]
STREAM_S = SLICE[SLICE.role == 'stream'].reset_index(drop=True)
TEXT = dict(zip(SLICE.id, SLICE.text))
HOSTS = SLICE[SLICE.role == 'host_pair'].groupby('host').id.apply(list)
HOST_PAIRS = [p for ids in HOSTS for p in itertools.combinations(ids, 2)]
say(f'slice: {len(STREAM_S):,} stream documents and '
    f'{(SLICE.role == "host_pair").sum():,} same-host documents '
    f'({len(HOSTS):,} hosts, {len(HOST_PAIRS):,} same-host pairs)')

host_sets = {i: set(d2l.shingles(TEXT[i]))
             for i in SLICE.id[SLICE.role == 'host_pair']}
J_host = np.array([d2l.jaccard_exact(host_sets[a], host_sets[b])
                   for a, b in HOST_PAIRS])
top = int(np.argmax(np.where(J_host < 1.0, J_host, -1.0)))
a, b = HOST_PAIRS[top]  # the most similar same-host pair that is not equal
same_hash = (hashlib.sha256(TEXT[a].encode()).digest()
             == hashlib.sha256(TEXT[b].encode()).digest())
host_of = dict(zip(SLICE.id, SLICE.host))
small, large = sorted((host_sets[a], host_sets[b]), key=len)
say(f'\nmost similar same-host pair below J = 1: {host_of[a]}, '
    f'J = {J_host[top]:.3f}, containment of the smaller '
    f'{d2l.containment(small, large):.3f}, '
    f'{len(TEXT[a].split()):,} and {len(TEXT[b].split()):,} words, '
    f'SHA-256 equal: {same_hash}')
diff = [line for line in difflib.unified_diff(
    TEXT[a].split('\n'), TEXT[b].split('\n'), lineterm='', n=0)
        if line[:1] in '+-' and line[:3] not in ('---', '+++')]
for line in diff[:6]:  # the lines in which the two pages differ
    say('  ' + (line if len(line) <= 96 else line[:95] + '…'))
say(ATTRIBUTION)

sets = [set(d2l.shingles(t)) for t in STREAM_S.text[:1000]]
t0 = time.perf_counter()
for i in range(len(sets)):
    for j in range(i + 1, len(sets)):
        d2l.jaccard_exact(sets[i], sets[j])
TIMES['all_pairs_1000'] = time.perf_counter() - t0
per_pair = TIMES['all_pairs_1000'] / (1000 * 999 / 2)
say(f'\nexact Jaccard of all pairs of 1,000 documents: measured '
    f'{TIMES["all_pairs_1000"]:.1f} s ({1e6 * per_pair:.1f} µs per pair);'
    ' extrapolated (quadratic):')
for n in (20_000, 10**9):
    sec = n * (n - 1) / 2 * per_pair
    say(f'  {n:>13,} documents: {sec:.3g} s = {sec / 3600:.3g} hours = '
        f'{sec / 3.156e7:.3g} years')
R['opening'] = dict(pair=[a, b], J=J_host[top], n_hosts=len(HOSTS),
                    n_host_pairs=len(HOST_PAIRS), same_sha256=same_hash)
del host_sets, sets
```

这两页分别长 193 词和 268 词，唯一的差别是较长的那一页多了一段关于 Bandcamp 上两张 EP 的文字。它们的哈希不同，因此精确方法把它们当作两份文档。:numref:`subsec_lm_dedup_jaccard` 的相似度 $J$ 把它们放在 0.70，低于我们将使用的 0.8 阈值，而较短一页出现在较长一页中的份额是 1.00。这些数字里哪一个描述“一份重复”，是本节的第一个决定。计时是第二个事实。一种在这条流的 20,000 份文档上要花半小时的二次方法，在 $10^9$ 份文档上大约要 $10^5$ 年，再多的硬件也填不平这样大的缺口。方法必须避开比较各对，而不是把各对比较得更快。

## 精确重复（Exact Duplicates）
:label:`subsec_lm_dedup_exact`

文档哈希能找出副本。我们用 SHA-256 对每份文档的 NFC 文本做哈希，并保留每个哈希的第一份文档。NFC 在这里要紧，正如它在 :numref:`sec_lm_crawl` 里要紧：同一个“é”写成一个码点（code point）或两个码点会给出不同的字节，而不同的字节给出不同的哈希。两段不同文本在 SHA-256 下碰撞（collision）并不是实际需要担心的事，因此相等的哈希意味着相等的文本。

把同一想法用到行上，就能找出共享的部分。给至少五个词的每一行做哈希，并统计包含它的文档数。出现在许多文档里的一行几乎总是样板文字（boilerplate）：一则 cookie 说明、一条导航栏、博客或商店软件印在每篇帖子下面的文字。这样的一行是片段（span）问题，不是文档问题。携带它的文档彼此不同，删掉它们会为了去掉一句话而丢掉它们的内容。C4 在片段这一层处理了这件事：语料中出现超过一次的每一个三句片段，除一份外全部丢弃 :cite:`raffel2020exploring`。

有一个陷阱属于这里，因为它容易犯下又难以察觉。去重（deduplication）必须发生在切成训练集（training set）与验证集（validation set）之前。切开之后，同一页的副本会落到两边，验证损失（validation loss）就部分地在度量模型把它的训练集记得有多好。

```{.python .input #dedup-exact}
%%tab pytorch
def nfc_sha256(text):
    return hashlib.sha256(unicodedata.normalize('NFC', text).encode(
        'utf-8')).hexdigest()

def paragraphs(text, min_words=5):
    """The distinct lines of a document with at least min_words words."""
    return {p.strip() for p in text.split('\n')
            if len(p.split()) >= min_words}

C0 = d2l.c0_documents()
with gzip.open(d2l.lm_artifact('lm-c1-docs-v1'), 'rt') as f:
    FLAGS = {r['id']: r for r in map(json.loads, f)}
C1 = [d for d in C0 if not FLAGS[d.id]['codes']]
for name, texts in (('slice', SLICE.text.tolist()),
                    ('c1', [d.text for d in C1])):
    h = collections.Counter(map(nfc_sha256, texts))
    para = collections.Counter(p for t in texts for p in paragraphs(t))
    shared = {p for p, c in para.items() if c > 1}
    docs = sum(bool(paragraphs(t) & shared) for t in texts)
    R.setdefault('exact', {})[name] = dict(
        docs=len(texts), distinct=len(h), copies=len(texts) - len(h),
        paragraphs=len(para), shared_paragraphs=len(shared),
        docs_with_shared=docs)
    say(f'{name}: {len(texts):,} documents, {len(h):,} distinct NFC '
        f'hashes ({len(texts) - len(h):,} exact copies); {len(shared):,} '
        f'of {len(para):,} distinct paragraphs occur in more than one '
        f'document, and {docs:,} documents contain one')

# five paragraphs shared by different slice documents (by count, ties by
# the paragraph's hash), each with the two documents of lowest id
by_para = collections.defaultdict(list)
for i, t in sorted(TEXT.items()):
    for p in paragraphs(t):
        by_para[p].append(i)
common = sorted((p for p, ids in by_para.items() if len(ids) > 1),
                key=lambda p: (-len(by_para[p]), nfc_sha256(p)))[:5]
say()
for p in common:
    ids = by_para[p]
    say(f'{len(ids):>4} documents, e.g. {ids[0][10:18]}… and '
        f'{ids[1][10:18]}…: {p[:100]!r}')
say(ATTRIBUTION)
R['exact']['common'] = [len(by_para[p]) for p in common]
```

FineWeb 的输出完全没有精确重复：26,000 份文档，26,000 个互不相同的哈希。然而有 1,482 行出现在它的不止一份文档里，并且有 1,742 份文档——大约十五分之一——至少包含其中一行。出现最频繁的是 36 份文档里的一则安全银行卡支付说明，其次是商店软件印在商品下面的说明，以及 WordPress 的 “Your email address will not be published”。我们自己的爬取在规则之后、即 c1，在 1,032 份文档中有 12 份精确重复。还没有任何步骤对它去过重，而 FineWeb 在我们抽取这条流之前，已经在其转储（dump）内部去掉了副本。

## MinHash 与分带（MinHash and Banding）
:label:`subsec_lm_dedup_minhash_banding`

精确哈希只回答一个问题：相等还是不相等。它不能“有一点相等”：改一个字符，两份摘要就毫无共同之处。近重复需要一种相似度，以及一种不必做开头单元格所计时的全部对比较就能找出相似对的办法。下面三个小节构建这一点。我们把相似度定义为两个词序列集合的重叠，说明每份文档 128 个数的签名可以估计它，再把签名切成充当哈希键的带，使得相似的文档在一个桶里相遇，而不相似的几乎从不如此。

### 作为集合重叠的相似度（Similarity as Set Overlap）
:label:`subsec_lm_dedup_jaccard`

一份文档通过 *瓦片化*（shingling）变成一个集合：它的 *瓦片*（shingle）是它连续 $n$ 个词的片段。FineWeb 使用 $n = 5$
:cite:`Penedo.Kydlicek.BenAllal.ea.2024`，我们也如此。对两份文档及其瓦片集合 $A$ 与 $B$，Broder 定义了两种重叠度量，

$$
J(A, B) = \frac{|A \cap B|}{|A \cup B|}, \qquad
C(A, B) = \frac{|A \cap B|}{|A|}.
$$

*相似度*（resemblance）或 Jaccard 相似度（Jaccard similarity）$J$ 是对称的，并且只对相等的集合等于 1。$A$ 在 $B$ 中的*包含度*（containment）$C$ 问的是 $A$ 有多少出现在 $B$ 里。开头那一对正是二者不一致的情形。当 $A$ 落在 $B$ 里面时，包含度是 1，而相似度是 $|A|/|B|$，因此一页被截到一半长度时，按 $C$ 是完美匹配，按 $J$ 则很差。FineWeb 与本节使用 $J$。于是，一份被截断的副本只有在页面的大部分仍在时才算作重复，这是一种选择，应当被认作选择。在 :numref:`sec_anchor` 里见过框的交并比（intersection over union）的读者已经认识 $J$，只是那里用像素面积代替瓦片的计数。

代码遵循一份固定规范（specification），好让两份实现可以逐位比较。文本规范化为 NFC 并转成小写，一个词是正则表达式（regular expression） `\w+` 的一次匹配。少于五个词的文档没有瓦片，随后也没有签名，因此它从不与任何东西匹配。瓦片用 blake2b 做哈希，从不用 Python 内置的 `hash`，后者在每个进程里都会重新加盐：建立在它上面的签名会随运行而变，由它们算出的每一个清单哈希也会如此。

```{.python .input #dedup-shingle-def}
%%tab pytorch
#@save
def shingles(text, n=5):
    """The word n-grams of text as strings (the MinHash specification):
    NFC, lowercase, the regex \\w+ tokens, n consecutive tokens joined by
    one space. Empty if text has fewer than n words."""
    import unicodedata
    import regex
    words = regex.findall(r'\w+', unicodedata.normalize('NFC', text).lower())
    return [' '.join(words[i:i + n]) for i in range(len(words) - n + 1)]

#@save
def jaccard_exact(a, b):
    """The resemblance |A & B| / |A | B| of two shingle collections taken
    as sets; 0 if both are empty."""
    a = a if isinstance(a, (set, frozenset)) else set(a)
    b = b if isinstance(b, (set, frozenset)) else set(b)
    inter = len(a & b)
    union = len(a) + len(b) - inter
    return inter / union if union else 0.0

#@save
def containment(a, b):
    """The containment |A & B| / |A| of A in B (Broder); 0 if A is empty."""
    a = a if isinstance(a, (set, frozenset)) else set(a)
    b = b if isinstance(b, (set, frozenset)) else set(b)
    return len(a & b) / len(a) if a else 0.0
```

网页彼此有多相似？该单元格给全部 26,000 份文档做瓦片，并计算 5,000 对随机对以及 5,000 对来自同一主机的页面的精确 $J$。

```{.python .input #dedup-jaccard-hist}
%%tab pytorch
t0 = time.perf_counter()
SH = {i: set(d2l.shingles(t)) for i, t in TEXT.items()}
TIMES['shingle_slice'] = time.perf_counter() - t0
sizes = np.array([len(s) for s in SH.values()])
mem = sum(sys.getsizeof(s) + sum(map(sys.getsizeof, s)) for s in SH.values())
say(f'{len(SH):,} documents: shingles per document median '
    f'{np.median(sizes):,.0f}, 90th percentile '
    f'{np.percentile(sizes, 90):,.0f}; all shingle sets take '
    f'{mem / 2**30:.2f} GiB as Python sets, signatures of {K} rows '
    f'{len(SH) * K * 8 / 2**20:.0f} MiB')
rng = np.random.default_rng(0)
ids = STREAM_S.id.to_numpy()
rand = [tuple(ids[rng.choice(len(ids), 2, replace=False)])
        for _ in range(5000)]
host = [HOST_PAIRS[i] for i in rng.choice(len(HOST_PAIRS), 5000,
                                          replace=False)]
J_rand, J_same = (np.array([d2l.jaccard_exact(SH[x], SH[y]) for x, y in ps])
                  for ps in (rand, host))
edges = np.linspace(0, 1, 51)
counts = [np.histogram(j, edges)[0].astype(float) for j in (J_rand, J_same)]
for c in counts:
    c[c == 0] = np.nan  # empty bins are left out on the log scale
d2l.plot((edges[:-1] + edges[1:]) / 2, counts, 'exact Jaccard of the pair',
         'pairs', legend=['random pairs', 'same-host pairs'], yscale='log',
         xlim=[0, 1], fmts=('o-', 's--'), figsize=(4.5, 3))
for name, j in (('random', J_rand), ('same-host', J_same)):
    say(f'{name:>9} pairs: median J {np.median(j):.3f}, 99th percentile '
        f'{np.percentile(j, 99):.3f}, J >= {TAU}: {np.sum(j >= TAU)}')
MEM['shingle_sets'] = mem
R['jaccard'] = dict(median_shingles=np.median(sizes),
                    random=np.percentile(J_rand, [50, 90, 99]).tolist(),
                    same_host=np.percentile(J_same, [50, 90, 99]).tolist(),
                    random_dup=int(np.sum(J_rand >= TAU)),
                    same_host_dup=int(np.sum(J_same >= TAU)))
del SH  # 1.8 GiB: the signatures below replace the sets
```

一份文档的瓦片中位数（median）是 360，全部瓦片集合作为 Python 集合共占 1.76 GiB；128 个数的签名占 25 MiB，大约少七十倍。两页随机页面直到第 99 百分位数（percentile）都不共享任何五词序列。同一站点的页面通过它们的模板共享得更多，图在对数尺度上显示它们的尾部，但即便它们的第 99 百分位也是 0.32，两个样本里都没有一对达到 0.8。这就是方法必须利用的形状。几乎每一对都远低于阈值，值得省下的工作，是根本不去看那些对。

### MinHash（MinHash）
:label:`subsec_lm_dedup_minhash`

让我们从一个贵得跑不起来的思想实验开始。把所有可能的瓦片按随机次序 $\pi$ 排列，并令 $h_\pi(A)$ 为 $A$ 中在此次序下最先出现的那个瓦片，即 $A$ 在 $\pi$ 下的*最小值*（minimum）。两份文档在这一个值上一致的概率，我们可以算出来。

**命题。** *对均匀随机的次序 $\pi$ 以及非空集合 $A$ 与 $B$，$\Pr[h_\pi(A) = h_\pi(B)] = J(A, B)$。*

**证明。** 令 $x^*$ 为 $A \cup B$ 中在 $\pi$ 下最先出现的元素。次序是均匀的，因此并集的每个元素都同样可能是 $x^*$，而 $x^*$ 落入一个子集的概率是该子集的大小除以并集的大小，正如 :numref:`sec_prob` 里任何均匀选取那样。若 $x^*$ 落在 $A \cap B$ 中，它就是两个集合的最小值，两个值一致。若 $x^*$ 落在 $A$ 中但不在 $B$ 中，它是 $A$ 的最小值，而 $B$ 的最小值出现得更晚，因此两个值不同；角色对调后同样成立。因此两个值恰好在 $x^* \in A \cap B$ 时一致，其概率为 $|A \cap B| / |A \cup
B|$。$\blacksquare$

一次次序给出一次成功概率为 $J$ 的抛硬币。*MinHash 签名*（MinHash signature）用 $k$ 个独立次序重复这一实验，并存储这 $k$ 个最小值。两个签名一致的位置所占份额估计 $J$，又因为一致位置的个数是 $k$ 次试验的二项计数（:numref:`sec_prob`），该估计是无偏的，并且方差可以写下来：

$$
\hat J = \frac{1}{k}\sum_{i=1}^{k}
\mathbf{1}\bigl[h_{\pi_i}(A) = h_{\pi_i}(B)\bigr],
\qquad
\mathbb{E}[\hat J] = J,
\qquad
\operatorname{Var}[\hat J] = \frac{J(1 - J)}{k}.
$$
:eqlabel:`eq_lm_dedup_minhash`

值得注意的是签名并不依赖什么。无论文档有 50 个瓦片还是 50,000 个，它都有 $k$ 个数，而两个签名无需文档就能估计相似度。估计是有噪声的：在 $J =
0.8$ 且 $k = 128$ 时，标准差是 $\sqrt{0.16/128} \approx 0.035$，因此位于 0.75 与 0.85 的对并不能被可靠地区分开。

所有可能瓦片的随机次序无法存储，因此实现改用哈希函数（hash function）。每个瓦片被哈希成小于素数 $p = 2^{61} - 1$ 的一个数 $x$，签名的位置 $i$ 是对该文档的瓦片取 $(a_i x + c_i) \bmod p$ 的最小值。对 $a_i \neq 0$，这个映射是 $\{0, \ldots, p - 1\}$ 上的双射（bijection），因此它确实给瓦片排了序，但它只是大约 $p^2$ 个这样的映射之一，而不是在所有次序中的均匀选取，命题只近似成立。这是否要紧，是一个要靠测量回答的问题。规范固定了其余每一项选择：

1. NFC、小写、`\w+` 词、由一个空格连接的五个词的瓦片；
2. 每个瓦片由 blake2b 以 8 字节摘要做哈希，读成小端整数并对 $p$ 取模；
3. $i = 1, \ldots, 128$ 的 $(a_i, c_i)$ 从
   `numpy.random.default_rng(0xD2)` 抽取，为 $[1, p)$ 中的整数；
4. 乘积 $a_i x$ 精确计算。

最后一点藏着一个陷阱。两个因子都小于 $2^{61}$，因此它们的乘积最多需要 122 位，而 NumPy 的 `uint64` 算术会静默丢掉 64 位以上的一切。该库把乘法拆成 32 位的两半。

<!-- Figure pending (write step CODE REQUEST): ![…](../img/mdl-lm-data-minhash.svg) :label:`fig_lm_minhash`, generated by tools/gen_mdl_lm_data_figures.py; the prose does not reference it yet. -->

```{.python .input #dedup-minhash-def}
%%tab pytorch
#@save
MINHASH_PRIME = (1 << 61) - 1  # the Mersenne prime 2^61 - 1

#@save
def minhash_signature(shingle_list, k=128, seed=0xD2):
    """The MinHash signature, a (k,) uint64 array, of a shingle collection:
    row i is the minimum over shingles of (a_i x + c_i) mod p, where x is
    the shingle's blake2b hash (8 bytes, little-endian) mod p, p = 2^61 - 1
    and (a, c) are drawn from numpy.random.default_rng(seed). None for an
    empty collection (fewer words than the shingle size): such a document
    never matches."""
    if not shingle_list:
        return None
    x = np.unique(d2l._shingle_hashes(shingle_list)) % np.uint64(
        d2l.MINHASH_PRIME)
    a, c = d2l._minhash_params(k, seed)
    return d2l._minhash_rows(x, a, c)  # exact mulmod: 32-bit halves

#@save
MINHASH_FIXTURE = (  # five strings whose signatures the library pins
    'The quick brown fox jumps over the lazy dog.',
    'Deduplication keeps one copy of every document in the corpus.',
    'Café crème: une boisson chaude, servie le matin avec du pain.',
    'ONE two Three four FIVE six seven, eight; nine: ten!',
    'Near-duplicate pages differ only by a date or a sidebar.')
MINHASH_FIXTURE_SHA256 = (  # of their k = 128, seed 0xD2 signatures' bytes
    'b9b07bf416ce76f2b5cf1ae3d12fc617bdfa5bc7e464230c6bca1ada3bda0195')
```

我们在相似度由我们选定的集合上检查这个估计量：对从 0.1 到 0.9 的每个 $J$，取 200 对、并集为 200 个随机词。若哈希族表现得像随机次序，$\hat J$ 的均值落在 $J$ 的三个标准误（standard error）之内，各对之间的方差接近 $J(1 - J)/k$。同样这些对再经过 datasketch 的 `MinHash`，一份独立实现。最后，五个固定字符串的签名——库钉扎了它们的哈希——与用 Python 整数写出、从不溢出的规范版本逐位置比较。

```{.python .input #dedup-minhash-check}
%%tab pytorch
rng = np.random.default_rng(0)
rows, n_pairs, U = [], 200, 200  # 200 pairs per J, unions of 200 shingles
for J in np.round(np.arange(0.1, 1.0, 0.1), 1):
    ours, oracle = [], []
    for _ in range(n_pairs):
        words = [f'w{x}' for x in rng.integers(0, 2**62, U)]
        inter = round(J * U)
        a_only = (U - inter) // 2
        A, B = words[:inter + a_only], words[:inter] + words[inter + a_only:]
        assert d2l.jaccard_exact(A, B) == J  # (distinct draws: 2^62 range)
        ours.append(np.mean(d2l.minhash_signature(A, K)
                            == d2l.minhash_signature(B, K)))
        ma, mb = MinHash(num_perm=K), MinHash(num_perm=K)
        ma.update_batch([w.encode() for w in A])
        mb.update_batch([w.encode() for w in B])
        oracle.append(ma.jaccard(mb))
    se = math.sqrt(J * (1 - J) / K / n_pairs)  # of the mean of n_pairs
    rows.append(dict(J=J, bias=np.mean(ours) - J,
                     z=(np.mean(ours) - J) / se,
                     var_ratio=np.var(ours, ddof=1) / (J * (1 - J) / K),
                     z_datasketch=(np.mean(oracle) - J) / se))
D1 = pd.DataFrame(rows)
say(D1.round(4).to_string(index=False))
assert (D1.z.abs() <= 3).all() and (D1.z_datasketch.abs() <= 3).all()
assert D1.var_ratio.between(0.7, 1.3).all()
say(f'95% half-width at J = 0.8, k = {K}: '
    f'{1.96 * math.sqrt(0.8 * 0.2 / K):.4f}')

def reference(shingle_list, k=K, seed=0xD2):
    """The specification in Python integers: no NumPy arithmetic."""
    p = d2l.MINHASH_PRIME
    a, c = np.random.default_rng(seed).integers(1, p, size=(2, k),
                                                dtype=np.uint64)
    xs = {int.from_bytes(hashlib.blake2b(s.encode('utf-8'), digest_size=8)
                         .digest(), 'little') % p for s in shingle_list}
    return [min((int(ai) * x + int(ci)) % p for x in xs)
            for ai, ci in zip(a, c)]

sigs = [d2l.minhash_signature(d2l.shingles(t), K)
        for t in d2l.MINHASH_FIXTURE]
same = [s.tolist() == reference(d2l.shingles(t))
        for s, t in zip(sigs, d2l.MINHASH_FIXTURE)]
say(f'fixture: signatures equal to the Python-integer specification: '
    f'{sum(same)} of {len(same)}')
assert all(same), 'not bit-exact to the specification'
fix = hashlib.sha256(b''.join(s.astype('<u8').tobytes() for s in sigs))
say(f'fixture signatures: SHA-256 {fix.hexdigest()[:16]}…, pinned '
    f'{d2l.MINHASH_FIXTURE_SHA256[:16]}…')
assert fix.hexdigest() == d2l.MINHASH_FIXTURE_SHA256, 'fixture changed'
R['minhash'] = dict(table=D1.to_dict('list'), fixture=fix.hexdigest(),
                    reference_equal=sum(same))
```

在每一个箱里，偏差都在两个标准误之内（最大的 $|z|$ 是
1.85），方差则在其公式的 0.88 到 1.16 倍之间。Datasketch
表现相同。固定样例的签名在全部五个字符串上都等于整数参照，它们的哈希也等于钉扎的那个，因此规范的任何实现都可以用这五个字符串自测。于是，对这种大小的集合，$(a x + c) \bmod p$ 族与随机次序一样好，而 $J = 0.8$ 处的 95% 半宽是 $1.96 \sqrt{0.8 \cdot 0.2 / 128}
= 0.069$，正如公式所说。

### 分带与 S 曲线（Banding and the S-Curve）
:label:`subsec_lm_dedup_lsh`

一对的 $J$ 估计仍让我们在比较各对。*分带*（banding）
把签名变成一次搜索。把每个签名的 $k = br$ 个位置切成 $b$ 条各含 $r$ 个位置的带，并把每条带哈希后作为桶的键。若两份文档至少在一条带上共享一个桶，它们就成为*候选对*（candidate pair）。对相似度为 $s$ 的一对，一个位置以概率 $s$ 一致，而这些位置来自不同的哈希函数，因此整条带以概率 $s^r$ 一致。全部 $b$ 条带都不一致的概率是 $(1 - s^r)^b$，该对成为候选的概率是

$$
P(s) = 1 - (1 - s^r)^b.
$$
:eqlabel:`eq_lm_dedup_scurve`

对小的 $s$，曲线接近 $b s^r$，很小；对接近 1 的 $s$，它接近 1；中间则陡然上升，这给了它名字，*S 曲线*（S-curve）。其导数 $P'(s) = b r s^{r-1} (1 - s^r)^{b-1}$ 在
$(r - 1)(1 - s^r) = (b - 1) r s^r$ 处最大，也就是在 $s^* = ((r - 1)/(br -
1))^{1/r}$，接近 $(1/b)^{1/r}$。每带更多行把台阶向右移，更多带把它向左移。最小的情形需要四个数。
取 $b = r = 2$，$P(s) = 1 - (1 - s^2)^2$，在 $s = 0.5$ 时为 0.4375，在 $s = 0.9$ 时为
0.964，因此四个值的签名已经在大多数时候把这两种相似度分开。

预算 $k$ 由内存和哈希代价固定，因此设计问题是如何切开它。一个自然的答案是把 S 曲线与阈值 $\tau$ 处的理想台阶比较。曲线在 $\tau$ 左侧下方的面积
计入低于阈值却成为候选的对，曲线在 $\tau$ 右侧上方的面积
计入被漏掉的重复，两个权重说明每一种错误的代价：

$$
E(b, r) = w_{\textrm{fp}} \int_0^{\tau} P(s)\, ds
+ w_{\textrm{fn}} \int_{\tau}^{1} \bigl(1 - P(s)\bigr)\, ds.
$$
:eqlabel:`eq_lm_dedup_br`

`best_br` 在 $b = \lfloor k/r \rfloor$ 下对 $r$ 最小化 $E$，正如
datasketch 的 `MinHashLSH` 在内部所做的那样。该积分对 $[0, 1]$ 中的每一种相似度同等加权，这一假定随后会起作用。

```{.python .input #dedup-lsh-def}
%%tab pytorch
#@save
def scurve(s, b, r):
    """The probability that a pair of Jaccard s becomes a candidate under b
    bands of r rows: 1 - (1 - s^r)^b."""
    return 1 - (1 - np.asarray(s, dtype=float) ** r) ** b

#@save
def _br_error(b, r, tau, w_fp=1.0, w_fn=1.0, n_grid=20_001):
    """The weighted error areas of an S-curve against the step at tau:
    w_fp times the area under P on [0, tau] (pairs below the threshold that
    become candidates) plus w_fn times the area above P on [tau, 1]
    (trapezoid rule on n_grid points)."""
    s = np.linspace(0, 1, n_grid)
    P = d2l.scurve(s, b, r)
    lo, hi = s <= tau, s >= tau
    return (w_fp * np.trapezoid(P[lo], s[lo])
            + w_fn * np.trapezoid(1 - P[hi], s[hi]))

#@save
def best_br(k, tau, w_fp=1.0, w_fn=1.0):
    """The (b, r) with b = k // r that minimizes the weighted error areas
    of its S-curve against the step at tau (the smallest r on a tie)."""
    errors = {(k // r, r): d2l._br_error(k // r, r, tau, w_fp, w_fn)
              for r in range(1, k + 1)}
    return min(errors, key=errors.get)

#@save
def lsh_candidates(sigs, b, r, *, max_bucket=1000, seed=0):
    """Candidate pairs (i, j), i < j, of signatures (a sequence of arrays,
    None for an empty document) that agree in all r rows of at least one of
    b bands; the bucket key of band j is blake2b (8 bytes) of its rows'
    bytes. A bucket with more than max_bucket members (templated pages) is
    cut to max_bucket members drawn with default_rng((seed, j)). Returns
    (set of pairs, report of bucket sizes and the cut buckets)."""
    import itertools
    pairs, sizes, cut = set(), collections.Counter(), []
    rows = [i for i, s in enumerate(sigs) if s is not None]
    for j in range(b):
        buckets = collections.defaultdict(list)
        for i in rows:
            band = sigs[i][j * r:(j + 1) * r].astype('<u8')
            buckets[hashlib.blake2b(band.tobytes(), digest_size=8)
                    .digest()].append(i)
        for members in buckets.values():
            if len(members) < 2:
                continue
            sizes[len(members)] += 1
            if max_bucket and len(members) > max_bucket:
                cut.append((j, len(members)))
                members = sorted(np.random.default_rng((seed, j)).choice(
                    members, max_bucket, replace=False).tolist())
            pairs.update(itertools.combinations(members, 2))
    return pairs, dict(n_pairs=len(pairs), bucket_sizes=dict(sizes),
                       largest=max(sizes, default=0), cut=cut)

#@save
def union_find_clusters(n, pairs):
    """Connected components of n items under pairs, by union-find (path
    compression, union by size); each item's label is the smallest index
    of its component, so the result does not depend on the pair order."""
    parent, size = list(range(n)), [1] * n
    def find(i):
        root = i
        while parent[root] != root:
            root = parent[root]
        while parent[i] != root:
            parent[i], i = root, parent[i]
        return root
    for i, j in pairs:
        ri, rj = find(i), find(j)
        if ri != rj:
            if size[ri] < size[rj]:
                ri, rj = rj, ri
            parent[rj] = ri
            size[ri] += size[rj]
    roots = np.array([find(i) for i in range(n)], dtype=np.int64)
    low = np.full(n, n, dtype=np.int64)
    np.minimum.at(low, roots, np.arange(n))
    return low[roots]

#@save
def near_dedup(texts, threshold=0.8, ngram=5, num_perm=128, seed=0, *,
               workers=1):
    """The indices of texts to keep after near-duplicate removal: MinHash
    signatures (hash seed 0xD2 + seed), banding at best_br(num_perm,
    threshold), union-find clusters; each cluster keeps its lowest index.
    workers > 1 computes the signatures in separate processes."""
    sigs = d2l._minhash_texts(texts, num_perm, (0xD2 + seed,), ngram,
                              workers)[0xD2 + seed]
    pairs, _ = d2l.lsh_candidates(sigs, *d2l.best_br(num_perm, threshold))
    labels = d2l.union_find_clusters(len(sigs), pairs)
    return [i for i in range(len(sigs)) if labels[i] == i]
```

```{.python .input #dedup-scurve-check}
%%tab pytorch
paper = (0.56, 0.77, 0.92, 0.988)  # FineWeb's matched probabilities
ours = [round(float(d2l.scurve(s, 14, 8)), 2 if p < 0.98 else 3)
        for s, p in zip((0.7, 0.75, 0.8, 0.85), paper)]
say('(14, 8) at s = 0.7, 0.75, 0.8, 0.85:', ours, '| paper:', paper)
assert tuple(ours) == paper
say(f'b = r = 2: P(0.5) = {d2l.scurve(0.5, 2, 2):.4f}, '
    f'P(0.9) = {d2l.scurve(0.9, 2, 2):.4f}')
s = np.linspace(0, 1, 200_001)
for b, r in ((14, 8), (9, 13), (20, 5)):
    slope = np.gradient(d2l.scurve(s, b, r), s)
    steep = ((r - 1) / (b * r - 1)) ** (1 / r)
    say(f'({b}, {r}): steepest at {s[np.argmax(slope)]:.4f}; '
        f'((r - 1)/(br - 1))^(1/r) = {steep:.4f}; '
        f'(1/b)^(1/r) = {(1 / b) ** (1 / r):.4f}')
    assert abs(s[np.argmax(slope)] - steep) < 1e-4

BR = d2l.best_br(K, TAU)
brute = {(b, r): d2l._br_error(b, r, TAU) for r in range(1, K + 1)
         for b in range(1, K // r + 1)}  # every b r <= K
best = min(brute, key=brute.get)
say(f'best_br({K}, {TAU}) = {BR}, error {d2l._br_error(*BR, TAU):.4f}; '
    f'brute force over b r <= {K}: {best}, error {brute[best]:.4f}')
assert BR == (9, 13) and abs(brute[best] - d2l._br_error(*BR, TAU)) < 1e-9
for r in (12, 13, 14):
    say(f'  ({K // r}, {r}): error {d2l._br_error(K // r, r, TAU):.4f}, '
        f'P({TAU}) = {d2l.scurve(TAU, K // r, r):.3f}')
lsh = MinHashLSH(threshold=TAU, num_perm=K)
DS_BR = (lsh.b, lsh.r)
BR5 = d2l.best_br(K, TAU, w_fn=5.0)
say(f'datasketch MinHashLSH(threshold={TAU}, num_perm={K}): (b, r) = '
    f'{DS_BR}; best_br with w_fn = 5: {BR5}')
R['scurve'] = dict(paper=list(ours), best_br=list(BR), brute=list(best),
                   datasketch=list(DS_BR), best_br_w5=list(BR5))
```

FineWeb 的设置——112 个位置分成 14 条各 8 行的带——在相似度 0.7、0.75、0.8 和 0.85 处给出候选概率 0.56、0.77、0.92 和 0.988，正是其论文报告的四个值。它最陡的点在 0.71，因为 FineWeb 瞄准的是大约 75% 相似的页面。最陡点与公式一致到四位小数。在等权重下，128 个位置对 $\tau = 0.8$ 的最佳切开是 $(9, 13)$，`best_br`、对所有 $br \leq 128$ 的穷举搜索以及 datasketch 都同样找到它。位于阈值的一对在那里以概率 0.40 成为候选，最陡点落在 0.84，因此这个最优会漏掉比它放进的边界非重复更多的边界重复。把漏检的权重加到五倍，选择移到 $(12, 10)$。

要在数据上调节 $(b, r)$，我们需要相似度已知的对。这条流给不出近重复，因为 FineWeb 在我们从中抽取之前已经用 MinHash 对其转储去过重，因此这些对是通过编辑流中的文档做出来的。从 2,000 份至少 50 词的文档出发，生成器各做三份副本，每份副本做一次随机编辑：以 1% 到 30% 的比率替换或删除词，插入一块 20 到 200 词的样板文字，打乱段落，或把文本截断到其词数的 30% 到 90%。然后是 3,000 对来自同一主机的不同页面，它们共享模板，以及 3,000 对随机对。标签是最终文本的精确 $J \geq 0.8$。这使任务成为对草图（sketch）的检验：把已知的 $J$ 估计得足够好，以便对它取阈值。$J \geq 0.8$ 是否是重复的正确定义，是另一个问题，任何带标签的对都无法裁定。这些对按基底文档的 SHA-256 分成训练与测试两半，使得一份文档的副本留在一起。

```{.python .input #dedup-pairs-def}
%%tab pytorch
#@save
DUP_PAIRS_SPEC = dict(  # the labelled pair set lm-dedup-pairs-v1
    n_base=2000, variants=3, min_words=50,
    ops=('sub', 'del', 'boiler', 'shuffle', 'trunc'),
    rates=(0.01, 0.02, 0.05, 0.1, 0.2, 0.3),  # of the words, sub and del
    boiler_words=(20, 200), trunc=(0.3, 0.9),
    n_neg_host=3000, n_neg_random=3000, ngram=5, tau=0.8)

#@save
def pair_texts(row, texts, vocab=None):
    """The two texts of a labelled pair: texts[a] and texts[b], or texts[a]
    and its perturbed copy by row['op'] and row['params'] (vocab: the
    substitution words, needed for 'sub')."""
    a = texts[row['a']]
    if row['b'] is not None:
        return a, texts[row['b']]
    return a, d2l._dup_perturb(a, row['op'], row['params'], vocab)

#@save
def make_dup_pairs(docs, spec, seed=0):
    """The labelled pairs of spec from docs (a DataFrame with id, url, text
    and role 'stream' or 'host_pair'): spec['variants'] perturbed copies of
    each of spec['n_base'] stream documents (the first of a seeded
    permutation with at least spec['min_words'] words), pairs of different
    documents of one host (neg_host) and random stream pairs (neg_random).
    Each row: pair_id, a, b (None for a copy), op, params (with the copy's
    seed), J, C (containment of the smaller shingle set in the larger),
    label (J >= tau) and split (train or test by the SHA-256 of a)."""
    import itertools
    import regex
    rng = np.random.default_rng(seed)
    texts = dict(zip(docs.id, docs.text))
    stream = docs.id[docs.role == 'stream'].tolist()
    vocab = d2l._dup_vocab(texts[i] for i in stream)
    long_enough = (stream[i] for i in rng.permutation(len(stream))
                   if len(regex.findall(r'\w+', texts[stream[i]]))
                   >= spec['min_words'])
    todo = []
    for a in itertools.islice(long_enough, spec['n_base']):
        for _ in range(spec['variants']):
            op = str(rng.choice(spec['ops']))
            params = dict(seed=int(rng.integers(2**31)))
            if op in ('sub', 'del'):
                params['rate'] = float(rng.choice(spec['rates']))
            elif op == 'boiler':
                lo, hi = spec['boiler_words']
                params['words'] = int(rng.integers(lo, hi + 1))
            elif op == 'trunc':
                params['frac'] = round(float(rng.uniform(*spec['trunc'])), 4)
            todo.append((a, None, op, params))
    hosts = docs[docs.role == 'host_pair'].assign(
        host=[d2l._url_host(u) for u in docs.url[docs.role == 'host_pair']])
    same = [p for ids in hosts.groupby('host').id.apply(list)
            for p in itertools.combinations(ids, 2)]
    for k in sorted(rng.choice(len(same), spec['n_neg_host'],
                               replace=False).tolist()):
        todo.append((*same[k], 'neg_host', {}))
    seen = set()
    while len(seen) < spec['n_neg_random']:
        i, j = sorted(rng.choice(len(stream), 2, replace=False).tolist())
        if (i, j) not in seen:
            seen.add((i, j))
            todo.append((stream[i], stream[j], 'neg_random', {}))
    rows = []
    for n, (a, b, op, params) in enumerate(todo):
        row = dict(pair_id=f'p{n:05d}', a=a, b=b, op=op, params=params)
        sa, sb = (set(d2l.shingles(t, spec['ngram']))
                  for t in d2l.pair_texts(row, texts, vocab))
        small, large = (sa, sb) if len(sa) <= len(sb) else (sb, sa)
        J = d2l.jaccard_exact(sa, sb)
        half = int(hashlib.sha256(a.encode('utf-8')).hexdigest(), 16) % 2
        rows.append(dict(row, J=J, C=d2l.containment(small, large),
                         label=bool(J >= spec['tau']),
                         split=('train', 'test')[half]))
    return rows
```

```{.python .input #dedup-pairs}
%%tab pytorch
PAIRS_KEY, PAIRS_FILE = ARTIFACTS['dedup-pairs']
VOCAB = d2l._dup_vocab(STREAM_S.text)
if 'dedup-pairs' in RERUN:
    t0 = time.perf_counter()
    rows = d2l.make_dup_pairs(SLICE, d2l.DUP_PAIRS_SPEC, seed=0)
    say(f'made {len(rows):,} pairs in {time.perf_counter() - t0:.0f} s')
    d2l.lm_save_rerun(PAIRS_FILE, lambda f: d2l.write_docs(f, rows))
with gzip.open(d2l.lm_artifact(
        PAIRS_KEY, PAIRS_FILE if 'dedup-pairs' in RERUN else None),
        'rt') as f:
    PAIR_ROWS = [json.loads(line) for line in f]  # b is None for copies
PAIRS = pd.DataFrame(PAIR_ROWS)
t0 = time.perf_counter()
PAIR_TEXT = [d2l.pair_texts(row, TEXT, VOCAB) for row in PAIR_ROWS]
J_live = np.array([d2l.jaccard_exact(d2l.shingles(x), d2l.shingles(y))
                   for x, y in PAIR_TEXT])
TIMES['pairs_regen'] = time.perf_counter() - t0
gap = np.abs(J_live - PAIRS.J.to_numpy()).max()
say(f'{len(PAIRS):,} pairs regenerated from the stream in '
    f'{TIMES["pairs_regen"]:.0f} s; largest |J - stored J| {gap:.1e}')
assert gap <= 1e-12, 'the regenerated texts differ from the registered ones'
counts = PAIRS.groupby(['op', 'split']).size().unstack()
counts['label rate'] = PAIRS.groupby('op').label.mean().round(3)
counts['median J'] = PAIRS.groupby('op').J.median().round(3)
say(counts.to_string())
R['pairs'] = dict(n=len(PAIRS), by_op=PAIRS.op.value_counts().to_dict(),
                  labels=int(PAIRS.label.sum()))
```

重建的文本精确复现每一个存下的 $J$。表显示这些编辑把一页推过阈值的方式有多么不均匀。打乱的段落最常仍是重复，因为只有跨越段落边界的那些瓦片会改变。替换造成的损害出人意料。每个被改的词最多去掉五个瓦片，因此替换率 $q$ 使每份文档大约 $x =
(1 - q)^5$ 份额的瓦片保持完好，于是 $J = x/(2 - x)$。五十个词里改一个给出 $J \approx 0.82$，是一份重复；二十个词里改一个给出
$0.63$，不是。截断是包含度的情形：一份被截到其词数份额
$f$ 的副本有 $J \approx f$，因此只有保留页面至少 80% 的副本被标为重复。

推导预言，精确相似度为 $J_i$ 的一对以概率 $P(J_i)$ 成为候选，而这些对让我们可以检验这一点。我们检验
13 种设置：128 个位置、$r$ 从 4 到 16 的 12 种切开，以及 FineWeb 在前 112 个位置上的 $(14, 8)$，每种三个哈希种子。在宽度为 0.05 的每个 $J$ 箱里，候选个数是概率不同的独立试验之和，即一个*泊松二项*（Poisson-binomial）计数，其精确分布给出期望计数
$\sum_i P(J_i)$ 周围的 95% 区间。用箱中心处的曲线是不行的：在 $(9, 13)$ 上，它在 0.80 与 0.85 之间从 0.40 升到 0.69。表现如推导所说的哈希，大约让 5% 或更少的（设置、箱、种子）格子落在其区间之外；有缺陷的哈希会留下多得多。

```{.python .input #dedup-scurve-measure}
%%tab pytorch
t0 = time.perf_counter()
key_a = PAIRS.a.tolist()
key_b = [r['b'] if r['b'] is not None else r['pair_id'] + '/b'
         for r in PAIR_ROWS]
doc_text = dict(zip(key_a, (x for x, _ in PAIR_TEXT)))
doc_text.update(zip(key_b, (y for _, y in PAIR_TEXT)))
uniq = list(doc_text)
pos = {k: i for i, k in enumerate(uniq)}
ia, ib = (np.array([pos[k] for k in keys]) for keys in (key_a, key_b))
PSIGS = d2l._minhash_texts([doc_text[k] for k in uniq], K,
                           [0xD2 + s for s in SEEDS], 5, N_WORKERS)
CONFIGS = [(K // r, r) for r in R_GRID] + [(14, 8)]  # (14, 8): rows 0-111
DECIDE = {}
for s in SEEDS:
    Sg, ok = d2l._sig_matrix(PSIGS[0xD2 + s], K)
    both = ok[ia] & ok[ib]
    for b, r in CONFIGS:
        DECIDE[b, r, s] = d2l._band_match(Sg[ia], Sg[ib], b, r) & both
cand, rep = d2l.lsh_candidates(PSIGS[0xD2], 9, 13)  # the bucket pipeline
via = np.array([(min(i, j), max(i, j)) in cand for i, j in zip(ia, ib)])
assert (via == DECIDE[9, 13, 0]).all() and not rep['cut']
TIMES['scurve_measure'] = time.perf_counter() - t0
say(f'{len(uniq):,} distinct pair documents, {len(SEEDS)} seeds, '
    f'{len(CONFIGS)} settings: {TIMES["scurve_measure"]:.0f} s; bucket '
    f'pipeline at (9, 13) = per-pair band test on all {len(PAIRS):,} pairs')

J = PAIRS.J.to_numpy()
BINS = np.minimum((J / 0.05).astype(int), 19)
table = []
for b, r in CONFIGS:
    p = d2l.scurve(J, b, r)
    for g in np.unique(BINS):
        m = BINS == g
        lo, hi = d2l._pb_interval(p[m])
        for s in SEEDS:
            obs = int(DECIDE[b, r, s][m].sum())
            table.append(dict(b=b, r=r, seed=s, bin=g * 0.05, n=int(m.sum()),
                              J_mean=J[m].mean(), expected=p[m].sum(), lo=lo,
                              hi=hi, observed=obs, inside=lo <= obs <= hi))
SC = pd.DataFrame(table)
inf = SC[SC.n >= 30]
per = inf.groupby(['b', 'r']).inside.mean()
n_out, n_cells = int((~inf.inside).sum()), len(inf)
bound = stats.binom.ppf(0.999, n_cells, 0.05)
say(f'{n_cells} (setting, bin, seed) cells with n >= 30: {n_out} outside '
    f'their 95% interval (a correct hash: about 5% or fewer, at most '
    f'{bound:.0f} at the 0.999 level); share inside per (b, r): '
    + ', '.join(f'{b}x{r} {v:.2f}' for (b, r), v in per.items()))
assert n_out <= bound, 'the candidate rates depart from the S-curve'
show = SC[(SC.b == 9) & (SC.r == 13) & (SC.n >= 30)].pivot_table(
    index=['bin', 'n', 'J_mean', 'expected', 'lo', 'hi'], columns='seed',
    values='observed').reset_index()
say('\n(9, 13): observed candidates per seed against the expected count '
    'and its interval')
say(show.round(3).to_string(index=False))

s_grid = np.linspace(0, 1, 501)
theory = [(14, 8), (9, 13), (20, 5), (8, 16), (450, 20)]
d2l.set_figsize((5, 3.5))
ax = d2l.plt.gca()
d2l.plot_intervals(s_grid, {f'{b} x {r}': (d2l.scurve(s_grid, b, r),) * 3
                            for b, r in theory}, 'exact Jaccard of the pair',
                   'P(candidate)', kind='band', axes=ax)
ax.axvline(TAU, linestyle='--', color='black', linewidth=0.8,
           label=f'threshold {TAU}')
pooled = SC[SC.n >= 30].groupby(['b', 'r', 'bin']).agg(
    J_mean=('J_mean', 'first'), n=('n', 'first'), obs=('observed', 'sum'),
    exp=('expected', 'first')).reset_index()
xs = pooled[(pooled.b == 14) & (pooled.r == 8)].J_mean.to_numpy()
series, exp_marks = {}, {}
for b, r in ((14, 8), (9, 13)):
    q = pooled[(pooled.b == b) & (pooled.r == r)]
    ci = np.array([d2l.wilson_ci(o, 3 * n) for o, n in zip(q.obs, q.n)])
    series[f'{b} x {r} measured'] = (q.obs / (3 * q.n), ci[:, 0], ci[:, 1])
    exp_marks[f'{b} x {r} measured'] = (xs, q.exp / q.n)
d2l.plot_intervals(xs, series, 'exact Jaccard of the pair', 'P(candidate)',
                   axes=ax, marks={'expected (bin mean of the curve)': (
                       'x', exp_marks)})
ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))  # beside the axes
R['scurve_measure'] = dict(n_cells=n_cells, n_outside=n_out,
                           inside=per.round(4).to_dict(),
                           table=SC.round(6).to_dict('list'))
```

在至少有 30 对的 780 个格子中，有 19 个落在其区间之外，即 2.4%，而上界在 0.999 水平上是 59。每一种设置都至少把 93% 的格子留在区间内。在 $(9, 13)$ 的表中，从 0.80 到 0.85 的箱
持有 813 对，期望 445 个候选，区间从 418 到 473，
三个种子给出 431、438 和 429；低于 0.5 时没有任何一对成为
候选。图对照五条理论曲线显示同样的吻合，其中包括 RefinedWeb 的 450 条各 20 行的带
:cite:`penedo2023refinedweb`，而桶流水线（pipeline）做出与逐对检验相同的决定。这些区间把一个箱里的对当作独立，尽管一份文档的三份副本共享瓦片，但到上界的余量很宽。草图做到了推导所说的事。

现在我们像对待超参数（hyperparameter）那样选择 $(b, r)$。在训练对上，我们统计每种设置的假阳性（false positive）与假阴性（false negative），对三个种子取平均，并在漏检权重为
$w_{\textrm{fn}} = 1$ 以及权重为 5 时，取错误最少的设置。在测试对上，我们报告
精确率（precision）、召回率（recall）与 F1，并把所选设置与网格上的邻居以及 :eqref:`eq_lm_dedup_br` 的最优比较，所用的自助法（bootstrap）对基底文档重采样，因为一份文档及其副本一起移动。

```{.python .input #dedup-choose}
%%tab pytorch
y = PAIRS.label.to_numpy()
cluster = PAIRS.a.to_numpy()  # a base document and its copies, together
split = {name: (PAIRS.split == name).to_numpy() for name in ('train', 'test')}

def prf(pred, m):
    tp, fp, fn = (np.sum(v[m]) for v in (pred & y, pred & ~y, ~pred & y))
    return dict(P=tp / max(tp + fp, 1), R=tp / max(tp + fn, 1),
                F1=2 * tp / max(2 * tp + fp + fn, 1), FP=fp, FN=fn)

rows = []
for (b, r) in CONFIGS + ([DS_BR] if DS_BR not in CONFIGS else []):
    if (b, r, 0) not in DECIDE:  # datasketch's setting, if not on the grid
        for s in SEEDS:
            Sg, ok = d2l._sig_matrix(PSIGS[0xD2 + s], K)
            DECIDE[b, r, s] = (d2l._band_match(Sg[ia], Sg[ib], b, r)
                               & ok[ia] & ok[ib])
    for name, m in split.items():
        per_seed = pd.DataFrame([prf(DECIDE[b, r, s], m) for s in SEEDS])
        rows.append(dict(b=b, r=r, split=name, **per_seed.mean().to_dict(),
                         F1_min=per_seed.F1.min(), F1_max=per_seed.F1.max()))
GRID = pd.DataFrame(rows)
train = GRID[(GRID.split == 'train') & GRID.r.isin(R_GRID)
             & (GRID.b * GRID.r <= K) & (GRID.b == K // GRID.r)]
CHOSEN = {}
for w in (1, 5):
    err = train.FP + w * train.FN
    best_row = train.loc[err.idxmin()]
    CHOSEN[w] = (int(best_row.b), int(best_row.r))
say('the grid, means over three seeds (FP, FN: counts on the split):')
say(GRID.round(3).to_string(index=False))
steps = abs(R_GRID.index(CHOSEN[1][1]) - R_GRID.index(BR[1]))
say(f'\nchosen on train: w_fn = 1 -> {CHOSEN[1]}, w_fn = 5 -> '
    f'{CHOSEN[5]}; the D3 optimum {BR} is {steps} grid step(s) from the '
    f'w_fn = 1 choice; FineWeb (14, 8) on 112 rows and datasketch '
    f'{DS_BR} are rows of the table')

def f1_diff_ci(pa, pb, m, n_boot=2000, seed=0):
    """F1(pa) - F1(pb) on the pairs m with a cluster-bootstrap 95% interval
    (base documents resampled; per-pair decisions averaged over seeds)."""
    g = np.unique(cluster[m], return_inverse=True)[1]
    C = np.random.default_rng(seed).multinomial(
        g.max() + 1, np.full(g.max() + 1, 1 / (g.max() + 1)), size=n_boot)
    def f1(pred):
        yy = y[m].astype(float)
        tp, fp, fn = (np.bincount(g, v) for v in (
            pred * yy, pred * (1 - yy), (1 - pred) * yy))
        point = 2 * tp.sum() / (2 * tp.sum() + fp.sum() + fn.sum())
        return point, 2 * (C @ tp) / (2 * (C @ tp) + C @ fp + C @ fn)
    (fa, ra), (fb, rb) = f1(pa[m]), f1(pb[m])
    return fa - fb, np.quantile(ra - rb, [0.025, 0.975])

def mean_decision(b, r):
    return np.mean([DECIDE[b, r, s] for s in SEEDS], axis=0)

def compare(br, br2, w):
    """F1(br) - F1(br2) and the weighted errors per pair that br saves
    against br2, on the test pairs, with cluster-bootstrap intervals."""
    pa, pb = mean_decision(*br), mean_decision(*br2)
    d, (lo, hi) = f1_diff_ci(pa, pb, split['test'])
    cost = lambda p: p * ~y + w * (1 - p) * y  # weighted errors per pair
    eb = d2l.paired_bootstrap(cost(pb)[split['test']],
                              cost(pa)[split['test']], n_boot=2000,
                              cluster=cluster[split['test']])
    say(f'test, w_fn = {w}: F1 of {br[0]} x {br[1]} minus {br2[0]} x '
        f'{br2[1]}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]; weighted errors per '
        f'pair saved: {eb.mean:+.4f} [{eb.ci[0]:+.4f}, {eb.ci[1]:+.4f}]')
    return [d, lo, hi, eb.mean, *eb.ci]

R['choose'] = dict(grid=GRID.round(6).to_dict('list'),
                   chosen={str(w): list(v) for w, v in CHOSEN.items()},
                   d3=list(BR), steps=steps, boot={}, expected={})
for w, (b, r) in CHOSEN.items():
    i = R_GRID.index(r)
    for r2 in R_GRID[max(i - 1, 0):i + 2]:
        if r2 != r:
            R['choose']['boot'][f'{w}:{r}-{r2}'] = compare(
                (b, r), (K // r2, r2), w)
R['choose']['boot']['1:chosen-d3'] = compare(CHOSEN[1], BR, 1)

# D3 weighs similarities uniformly on [0, 1]; the expected weighted error
# under the training pairs' own similarities is a sum over those pairs
J_tr, y_tr = PAIRS.J.to_numpy()[split['train']], y[split['train']]
for w in (1, 5):
    exp_err = {}
    for r in R_GRID:
        p = d2l.scurve(J_tr, K // r, r)
        exp_err[K // r, r] = float(np.sum(p * ~y_tr + w * (1 - p) * y_tr))
    arg = min(exp_err, key=exp_err.get)
    say(f'w_fn = {w}: expected weighted error on train under the pairs\' '
        f'J: least at {arg} ({exp_err[arg]:.1f}); at the D3 optimum '
        f'{BR}: {exp_err[BR]:.1f}; measured choice {CHOSEN[w]}')
    assert arg == CHOSEN[w], 'the hashed choice departs from its expectation'
    R['choose']['expected'][str(w)] = dict(argmin=list(arg),
                                           at_argmin=exp_err[arg],
                                           at_d3=exp_err[BR])

tr, te = (GRID[(GRID.split == n) & (GRID.b == K // GRID.r)
               & GRID.r.isin(R_GRID)] for n in ('train', 'test'))
ax = d2l.plot_intervals(
    np.array(R_GRID), {
        'train': (tr.F1, tr.F1_min, tr.F1_max),
        'test': (te.F1, te.F1_min, te.F1_max)},
    'rows per band r (b = 128 // r)', 'F1 against J >= 0.8',
    marks={f'chosen, w_fn = {w}': (m, {'train': (
        [CHOSEN[w][1]], tr.F1[tr.r == CHOSEN[w][1]].to_numpy() + 0.015)})
        for w, m in ((1, 'v'), (5, 'D'))})  # a marker above the point
_ = ax.legend(loc='center left', bbox_to_anchor=(1.02, 0.5))  # beside
```

在 $w_{\textrm{fn}} = 1$ 时，训练对选择 $(11, 11)$，在
$w_{\textrm{fn}} = 5$ 时它们选择 $(14, 9)$：对漏检加更重的权重，会把选择移向每带更少的行，正如推导所暗示的。在测试
对上，$(11, 11)$ 达到精确率 0.86、召回率 0.89 与 F1 0.87，在 F1 上以 $+0.04$ $[+0.03, +0.05]$ 领先等权重最优 $(9, 13)$。它对网格上邻居的领先很小：相对 $(12, 10)$，F1 之差
未被分辨出来，尽管它当初被选中所依据的错误计数以一个很小但已分辨的幅度更低。FineWeb 的 $(14, 8)$ 在我们的标签上召回率 0.99、精确率 0.72，因为一条为 0.75 建造的曲线会把许多介于 0.7 与
0.8 之间的对算作重复。

为什么这些对与 :eqref:`eq_lm_dedup_br` 不一致？哈希没有过错；上面的测量已经表明这一点。积分对 0 与 1 之间的每一种相似度同等加权，而这些对并非如此：大多数负例坐在 $J = 0$，那里每一种设置都对，而副本挤在阈值周围。
用这些对自身的相似度替换均匀权重，使得期望加权误差为 $\sum_i [P(J_i)(1 - y_i) + w_{\textrm{fn}}(1 -
P(J_i))\, y_i]$，其最小值落在 $(11, 11)$ 与 $(14, 9)$，
正是哈希决定所选的两种设置；该单元格断言了这一点。推导对曲线是对的，对数据是错的。一次部署
应当在它实际要判定的那些对的相似度上调节 $(b, r)$，而带标签的对，即便是合成的，也是看见它们的最便宜办法。

在带标签的对上看起来正确的阈值，在规模上仍可能失败。由期望的线性性，在 $N$ 份文档中候选的期望个数是 $\sum_{i < j} P(s_{ij})$，即对的个数乘以 $P$ 在它们相似度上的均值。几乎所有对都不相似，因此总数
远在阈值之下就被决定，由 $P(0.3)$ 与 $P(0.5)$ 决定，而来自那一大块的每一个候选都像真正的候选一样，要付出一次查找和一次合并。这个计数也可以通过模板爆炸。套用模板的页面共享整条带，因此单个
桶可以收集成千上万份文档，而有 $m$ 份文档的桶
产生 $m(m - 1)/2$ 对。因此 `lsh_candidates` 把任何超过
`max_bucket` 个成员的桶切到一个带种子的样本，并报告每一次切割。

```{.python .input #dedup-cost}
%%tab pytorch
N = 10**6
for br in (CHOSEN[1], (14, 8)):
    p3, p5 = d2l.scurve(0.3, *br), d2l.scurve(0.5, *br)
    exp = N * (N - 1) / 2 * 1e-3 * p5
    say(f'{br}: P(0.3) = {p3:.2e}, P(0.5) = {p5:.4f}; N = 10^6 with 0.1% '
        f'of pairs at s = 0.5: {exp:.2e} expected candidate pairs')
t0 = time.perf_counter()
SLICE_SIGS = d2l._minhash_texts(SLICE.text, K, (0xD2,), 5,
                                N_WORKERS)[0xD2]
TIMES['slice_signatures'] = time.perf_counter() - t0
n = len(SLICE)
say(f'slice: {n:,} signatures in {TIMES["slice_signatures"]:.0f} s '
    f'({N_WORKERS} workers); candidate pairs, per 1,000 documents, and '
    'scaled by (N/n)^2 to N = 10^6 (a measured count, not a corpus '
    'estimate: FineWeb is already deduplicated within its dump):')
R['cost'] = dict(n=n)
for br in (CHOSEN[1], (14, 8), (32, 4)):
    cand, rep = d2l.lsh_candidates(SLICE_SIGS, *br)
    say(f'  {br}: {len(cand):,} pairs, {len(cand) / (n / 1000):.2f} per '
        f'1,000, {len(cand) * (N / n) ** 2:.2e} scaled; largest bucket '
        f'{rep["largest"]} members, {len(rep["cut"])} cut to max_bucket')
    R['cost'][f'{br[0]}x{br[1]}'] = dict(candidates=len(cand),
                                         largest_bucket=rep['largest'],
                                         cut=len(rep['cut']))
```

在 $(11, 11)$ 上，相似度为 0.3 的一对以概率 $2
\times 10^{-5}$ 成为候选，在 FineWeb 的 $(14, 8)$ 上大约是 $10^{-3}$，多五十倍。对一百万份文档、其中 0.1% 的对相似度为 0.5，
两种设置分别期望大约 $3 \times 10^6$ 与 $3 \times 10^7$ 个候选。在
我们的切片上，两种设置都不产生任何一个候选，即便宽松的
$(32, 4)$ 也只找到 104 对，大约每千份文档四对，没有
超过六个成员的桶。这是对一份已经去过重的语料的测量，不是对一次原始爬取的估计，巨大的桶正是住在那里。

## 从对到去重后的语料（From Pairs to a Deduplicated Corpus）
:label:`subsec_lm_dedup_cluster`

候选对还不是一份语料。把它们当作图的边；*簇*（cluster）是它的连通分量（connected component），`union_find_clusters` 用并查集（union-find）以几乎线性的时间算出它们。簇是传递的：若 A 像 B 且 B
像 C，三者会落入同一个簇，即便 A 与 C 低于阈值，正如一页的一串修订那样。每个簇保留一份
文档，保留哪一份是一种选择。我们保留编号最低的那一份，使得结果既不依赖对的次序，也不依赖一次随机
抽取。保留质量得分最高的文档或最长的那一份
也合理，无论用哪条规则，它都属于清单。函数 `near_dedup` 把瓦片化、签名、分带和簇包在一次
调用里，:numref:`sec_lm_instruction_data` 把它用在指令数据（instruction data）上。

去重还需要一个范围。FineWeb 对每一次 Common Crawl 转储
单独去重 :cite:`Penedo.Kydlicek.BenAllal.ea.2024`。其作者试过
把所有转储放在一起去重，发现这并没有改进在结果上训练的模型：在较旧的转储里，全局去重后幸存的文档，比它去掉的那些更差地充当训练数据。全局
去重听起来更严因而更好，而按他们的证据，它
并非如此。我们的语料是一次转储的一个归档范围，因此这个问题只在最后一道练习里回来。

```{.python .input #dedup-dedup-run}
%%tab pytorch
cand, rep = d2l.lsh_candidates(SLICE_SIGS, *BR)
LABELS = d2l.union_find_clusters(len(SLICE), cand)
keep = [i for i in range(len(SLICE)) if LABELS[i] == i]
t0 = time.perf_counter()
assert d2l.near_dedup(SLICE.text.tolist(), TAU, workers=N_WORKERS) == keep
TIMES['near_dedup'] = time.perf_counter() - t0
size = collections.Counter(LABELS.tolist())
FLAGGED = np.array([size[c] > 1 for c in LABELS])  # in a cluster of two+
say(f'slice, near_dedup(threshold={TAU}) at {BR}: {len(keep):,} of '
    f'{len(SLICE):,} kept; by role: ' + ', '.join(
        f'{role} {FLAGGED[(SLICE.role == role).to_numpy()].mean():.2%} in '
        'clusters' for role in ('stream', 'host_pair')))
R['dedup_run'] = dict(slice_kept=len(keep), slice_largest_bucket=rep[
    'largest'])

# our own crawl after quality filtering (c1) has not been deduplicated:
# clusters by size, with host counts and Jaccard ranges (no text, rule P1),
# at the setting chosen on the training pairs, which the manifest uses
c1_text = [d.text for d in C1]
c1_sigs = [d2l.minhash_signature(d2l.shingles(t), K) for t in c1_text]
c1_cand, c1_rep = d2l.lsh_candidates(c1_sigs, *CHOSEN[1])
c1_lab = d2l.union_find_clusters(len(C1), c1_cand)
c1_keep = [i for i in range(len(C1)) if c1_lab[i] == i]
c1_keep_d3 = d2l.near_dedup(c1_text, TAU)  # its default (b, r): D3's
c1_size = collections.Counter(c1_lab.tolist())
multi = {c: k for c, k in c1_size.items() if k > 1}
say(f'c1 at {CHOSEN[1]} (chosen on train; the manifest below): '
    f'{len(c1_keep):,} of {len(C1):,} kept; {len(multi)} clusters of two '
    f'or more ({sum(multi.values())} documents); largest bucket '
    f'{c1_rep["largest"]}, cut buckets: {c1_rep["cut"] or "none"}')
say(f'c1 by near_dedup(threshold={TAU}) at its default {BR}: '
    f'{len(c1_keep_d3):,} kept')
largest = sorted(multi, key=lambda c: (-multi[c], C1[c].id))[:5]
c1_sets = {}
for c in largest:
    members = np.flatnonzero(c1_lab == c)
    for i in members:
        c1_sets.setdefault(i, set(d2l.shingles(C1[i].text)))
    Js = [d2l.jaccard_exact(c1_sets[c], c1_sets[i]) for i in members[1:]]
    hosts = {d2l._url_host(C1[i].url) for i in members}
    say(f'  {len(members):>3} documents on {len(hosts)} host(s), J to the '
        f'representative {min(Js):.2f}-{max(Js):.2f}')
R['dedup_run'].update(c1_kept=len(c1_keep), c1_kept_d3=len(c1_keep_d3),
                      c1_clusters=len(multi),
                      c1_in_clusters=sum(multi.values()),
                      c1_largest=[multi[c] for c in largest])
```

切片保留全部 26,000 份文档，正如在 FineWeb 自己用更宽松设置去过重之后所预期的。我们的爬取则不同。在 $(11, 11)$——训练对上选出、也是清单所用的设置——c1
保留其 1,032 份文档中的 1,014 份。它的 13 个簇持有 31 份文档；最大的是同一页在三个主机上的四份副本，接下来的是
同一站点内的副本。`near_dedup` 的默认是等权重
最优 $(9, 13)$，因为一个库无法知道读者的对，它
多保留一份文档。

### 子串重复（Substring Duplicates）
:label:`subsec_lm_dedup_substring`

MinHash 比较整份文档，而有些重复活在它们的部分里。
两页本来不同、各有几百词的页面所共享的 60 词页脚，大约增加 56 个共享瓦片，并把 $J$ 留在 0.1 附近。$(b, r)$ 的任何设置都不会标出这样的对，也不该标出，因为这些页
是不同的，然而模型会在成千上万页上把一个页脚读成千上万次。Lee 及其同事（2022）例如在 C4 中发现一句 61
词的句子出现了超过 60,000 次。他们的*精确子串*（exact-substring）
去重找出每一个至少 50 个词元（token）、出现超过一次的片段，并去掉除一份以外的全部副本。

工具是*后缀数组*（suffix array）：词元序列全部后缀的起始位置，按字典序排序。一个片段的两次出现开启两个
以它开头的后缀，因此它们会排在彼此旁边，重复
表现为相邻后缀的长公共前缀（longest common prefix）。数组 `lcp`
存储排序后每个后缀与前一个共享的前缀长度，每一个至少为 50 的条目都标出一个出现两次的 50 词元片段。*前缀倍增*（prefix doubling）先按第一个词元排序，再按前两个作为秩对排序，再按前四个，每一轮是一次整数对的排序，因此 $\log n$ 轮 $O(n \log n)$ 完成这项工作。Kasai
算法在 $O(n)$ 内计算 `lcp`，因为从位置 $i$ 的后缀到 $i + 1$ 的后缀，公共前缀最多缩短
一。Lee 及其同事的生产工具用 Rust 写成，并在整个
语料上建数组，内存随语料增长。我们的在 NumPy 上对切片的 2 MiB 运行，用 :numref:`sec_lm_tokenizers` 的参考分词器切成词元，并在每份文档后放一个唯一分隔符，使得没有重复跨越
文档边界。

```{.python .input #dedup-sa-def}
%%tab pytorch
#@save
def suffix_array(ids):
    """The suffix array of an integer sequence by prefix doubling: sa[i] is
    the start of the i-th smallest suffix (a suffix that is a prefix of
    another sorts first). Ranks by the first 2^k tokens, sorted with
    np.lexsort, until all ranks differ: O(n log^2 n)."""
    ids = np.asarray(ids, dtype=np.int64)
    n = len(ids)
    if n == 0:
        return np.zeros(0, dtype=np.int64)
    rank = np.unique(ids, return_inverse=True)[1].astype(np.int64)
    k = 1
    while True:
        second = np.full(n, -1, dtype=np.int64)
        second[:n - k] = rank[k:] if k < n else second[:0]
        sa = np.lexsort((second, rank))
        r1, r2 = rank[sa], second[sa]
        new = np.empty(n, dtype=np.int64)
        new[sa] = np.concatenate([[0], np.cumsum(
            (r1[1:] != r1[:-1]) | (r2[1:] != r2[:-1]))])
        rank = new
        if rank[sa[-1]] == n - 1 or k >= n:
            return sa
        k *= 2

#@save
def lcp_array(ids, sa):
    """lcp[i] = the length of the longest common prefix of the suffixes
    sa[i - 1] and sa[i] (lcp[0] = 0), by Kasai's algorithm in O(n)."""
    s, sa = [int(v) for v in ids], [int(v) for v in sa]
    n = len(s)
    rank = [0] * n
    for i, p in enumerate(sa):
        rank[p] = i
    lcp, h = [0] * n, 0
    for i in range(n):
        if rank[i] > 0:
            j = sa[rank[i] - 1]
            while i + h < n and j + h < n and s[i + h] == s[j + h]:
                h += 1
            lcp[rank[i]] = h
            h = max(h - 1, 0)
        else:
            h = 0
    return np.array(lcp, dtype=np.int64)

#@save
def repeated_spans(ids, sa, lcp, min_len):
    """The maximal repeats of at least min_len tokens, as (start, length,
    count): every interval of the suffix array whose suffixes share a
    prefix of that length (found with a stack over lcp), kept if extending
    it one token to the left would not keep all its occurrences equal.
    start is the first position of an occurrence; longest first."""
    n, out, stack = len(sa), [], [(0, 0)]  # (lcp value, left bound)
    for i in range(1, n + 1):
        cur, lb = (int(lcp[i]) if i < n else 0), i - 1
        while cur < stack[-1][0]:
            length, lb = stack.pop()
            if length >= min_len:
                occ = sa[lb:i]
                left = {int(ids[p - 1]) if p > 0 else None for p in occ}
                if len(left) > 1 or None in left:
                    out.append((int(occ.min()), length, len(occ)))
        if cur > stack[-1][0]:
            stack.append((cur, lb))
    return sorted(out, key=lambda t: (-t[1], -t[2], t[0]))
```

```{.python .input #dedup-substring}
%%tab pytorch
rng = np.random.default_rng(0)
for _ in range(20):  # against the definition on short random strings
    x = rng.integers(0, 3, int(rng.integers(1, 400)))
    sa = d2l.suffix_array(x)
    assert sa.tolist() == sorted(range(len(x)), key=lambda i: x[i:].tolist())
    naive = [0] + [next((h for h in range(len(x)) if h >= len(x) - max(
        sa[i], sa[i - 1]) or x[sa[i] + h] != x[sa[i - 1] + h]))
                   for i in range(1, len(x))]
    assert d2l.lcp_array(x, sa).tolist() == naive

TOK = d2l.r2_tokenizer()  # the reference tokenizer (sec_lm_tokenizers)
order = SLICE.sort_values('id')
nbytes = np.cumsum([len(t.encode('utf-8')) for t in order.text])
sample = order.iloc[:int(np.searchsorted(nbytes, 2 * 2**20)) + 1]
doc_ids = d2l._doc_token_ids(TOK, sample.text.tolist())
seq = np.concatenate([np.append(np.asarray(t, dtype=np.int64), -1 - d)
                      for d, t in enumerate(doc_ids)])  # unique separators
starts = np.cumsum([0] + [len(t) + 1 for t in doc_ids])[:-1]
t0 = time.perf_counter()
sa = d2l.suffix_array(seq)
lcp = d2l.lcp_array(seq, sa)
spans = d2l.repeated_spans(seq, sa, lcp, 50)
TIMES['suffix_array'] = time.perf_counter() - t0
longest = np.maximum(lcp, np.append(lcp[1:], 0))  # per SA rank
cover = np.zeros(len(seq) + 1, dtype=np.int64)
for p, m in zip(sa[longest >= 50], longest[longest >= 50]):
    cover[p] += 1
    cover[p + m] -= 1
covered = np.cumsum(cover[:-1]) > 0
doc_of = np.searchsorted(starts, np.arange(len(seq)), side='right') - 1
n_cov = np.bincount(doc_of[covered], minlength=len(doc_ids))
touched = n_cov >= 50
flag = dict(zip(SLICE.id, FLAGGED))
in_mh = np.array([flag[i] for i in sample.id])
say(f'{len(sample):,} documents, {nbytes[len(sample) - 1] / 2**20:.2f} '
    f'MiB, {len(seq) - len(doc_ids):,} tokens: suffix array and LCP in '
    f'{TIMES["suffix_array"]:.1f} s; {len(spans):,} maximal repeats of 50+ '
    f'tokens covering {covered.mean():.2%} of the tokens')
for start, length, count in spans[:3]:
    d = doc_of[start]
    text = TOK.decode(seq[start:start + length].tolist()).replace('\n', ' ')
    say(f'  {length} tokens x {count} (from {sample.id.iloc[d][10:18]}…): '
        f'{text[:100]!r}')
say(f'documents with 50+ repeated tokens: {touched.sum()}; of these in a '
    f'MinHash cluster: {in_mh[touched].sum()}; MinHash-clustered '
    f'documents in the sample: {in_mh.sum()}')
say(ATTRIBUTION)
R['substring'] = dict(docs=len(sample), tokens=len(seq) - len(doc_ids),
                      spans=len(spans), covered=covered.mean(),
                      longest=[list(t[1:]) for t in spans[:3]],
                      touched=int(touched.sum()),
                      touched_minhash=int(in_mh[touched].sum()))
```

样本有 627 份文档和大约 450,000 个词元，数组花一两秒。它包含三个至少 50 个词元的极大重复，覆盖其词元的 0.08%：一个博客邀请读者阅读更新帖子的页脚、一份软件手册里的函数签名，以及美利坚合众国宪法第四修正案。所涉四份文档没有一份在 MinHash 簇里。这样小的样本装不下那些出现 60,000 次的句子，但它显示了这一类，也显示了一个陷阱。精确子串去重
会从引用它的两页之一删掉该修正案，无论
那一页在讲什么。同样的陷阱在去污染里还会回来。

### 语义重复（Semantic Duplicates）
:label:`subsec_lm_dedup_semantic`

第三位亲戚工作在不同的空间里。*SemDeDup*（Abbas 及其
同事，2023）嵌入每一份文档，用 k 均值（k-means）对向量聚类，
并在每个簇内去掉与另一成员的余弦相似度（cosine similarity）超过 $1 - \varepsilon$ 的文档。簇做的是带对 MinHash 所做的事：它们把比较限制在已经接近的文档上，因此对 $k$ 个簇，一遍的代价是 $O(n^2/k)$ 而不是 $O(n^2)$。与 MinHash 的唯一差别
是相似度。两段在嵌入空间里接近的文本可以共享
很少的词，而这正是该方法的要点。我们使用 :numref:`sec_lm_quality_filtering` 为整条流登记的 Qwen3-Embedding
向量（:numref:`sec_lm_text_embeddings` 描述这类向量编码什么），
:numref:`sec_lm_retrieval` 的 k 均值、64 个簇，并在其簇中一个更早的成员比阈值更近时去掉一份文档。

```{.python .input #dedup-semantic}
%%tab pytorch
emb = np.load(d2l.lm_artifact('lm-data-emb-qwen3emb-v1'))
assert (emb['stream_ids'] == STREAM_S.id.to_numpy().astype(str)).all()
sub = np.arange(len(STREAM_S))  # the whole stream (vectors registered)
X = emb['stream'][sub].astype(np.float64)  # k-means casts to float32
X /= np.linalg.norm(X, axis=1, keepdims=True)
_, assign = d2l.kmeans(X, 64, seed=0)
assign = assign.numpy()
best_sim, partner = np.full(len(sub), -1.0), np.full(len(sub), -1)
for c in range(64):  # within a cluster: the most similar earlier document
    m = np.flatnonzero(assign == c)
    if len(m) < 2:
        continue
    sim = X[m] @ X[m].T
    sim[np.triu_indices(len(m))] = -np.inf
    best_sim[m[1:]] = sim[1:].max(axis=1)
    partner[m[1:]] = m[sim[1:].argmax(axis=1)]
mh = np.array([flag[i] for i in STREAM_S.id.iloc[sub]])
q = np.quantile(best_sim[best_sim > -1], [0.5, 0.99, 1.0])
say(f'{len(sub):,} stream documents in 64 clusters; cosine to the most '
    f'similar earlier member: median {q[0]:.3f}, 99th percentile '
    f'{q[1]:.3f}, largest {q[2]:.3f}')
rows, before = [], np.zeros(len(sub), dtype=bool)
for eps in (0.05, 0.1, 0.15, 0.2, 0.3):
    gone = best_sim > 1 - eps
    rows.append(dict(eps=eps, removed=int(gone.sum()), fraction=gone.mean(),
                     also_minhash=int((gone & mh).sum())))
    new = np.flatnonzero(gone & ~before)  # removed first at this eps
    before = gone
    for j in new[np.argsort(best_sim[new])][:2]:  # nearest the threshold
        x, z = STREAM_S.id.iloc[sub[j]], STREAM_S.id.iloc[sub[partner[j]]]
        J_xz = d2l.jaccard_exact(d2l.shingles(TEXT[x]), d2l.shingles(TEXT[z]))
        say(f'eps {eps}: cosine {best_sim[j]:.3f}, J {J_xz:.2f}\n    '
            f'{TEXT[x][:90]!r}\n    {TEXT[z][:90]!r}')
SEM = pd.DataFrame(rows)
say(SEM.round(5).to_string(index=False))
say(f'documents in MinHash clusters among them: {mh.sum()}')
say(ATTRIBUTION)
R['semantic'] = dict(SEM.round(6).to_dict('list'), n=len(sub),
                     cos_quantiles=q.round(6).tolist())
```

一份文档到其最相似的更早邻居的余弦中位数是 0.46，第 99 百分位是 0.70，最大是 0.94。这些数字属于这个
嵌入器（embedder），因此 $\varepsilon$ 也必须属于它：在这里什么都不去掉的阈值，在一个不相关文本之间余弦坐在 0.8 的模型下可能去掉很多，而 SemDeDup 的取值并不能迁移到我们这里。在 $\varepsilon =
0.1$ 时，该方法去掉一份文档，一份 MinHash 漏掉的真正近重复：来自同一模板、关于签署文件的两页，余弦 0.94、$J
= 0.17$，其措辞被逐短语改过。从 $\varepsilon = 0.15$
起，它去掉的是别的东西，同一主题上的不同页面：在线赌博、
论文代写服务、水管工关于冻管的建议、Ericeira 的冲浪，
全部 $J$ 接近 0。在 $\varepsilon = 0.3$ 时它去掉 181 份文档，即这条流的 0.9%。第二篇关于冻管的文章该不该去掉，是一个关于一份语料对每个主题该持有多少的问题。D4（Tirumala 及其
同事，2023）建立在 SemDeDup 之上，为多样性选择文档，而
:numref:`sec_lm_data_mixtures` 用训练运行接过比例的问题。

## 去污染（Decontamination）
:label:`subsec_lm_dedup_decontam`

最要紧的重复不是彼此复制的页面，而是被复制进训练数据的测试题，即污染（contamination）。:numref:`subsec_lm_eval_contamination` 从模型一侧看过这件事，比较 GSM8K 问题上的准确率（accuracy）与其变体上的准确率。这里我们从数据一侧看：
*去污染*在任何模型看见之前，去掉与评估题目重叠的训练文本。GPT-3 的作者 :cite:`brown2020language` 在其训练数据与测试集之间查找重叠的 13 词序列，忽略大小写与标点，并从训练中去掉重叠的文档。过滤器里的一个缺陷把一部分重叠留在原处，他们的论文测量了它的影响，而没有重新训练。我们把同一检验建成一个
索引：每道测试题的每一个 13 词序列，按瓦片那样规范化并做哈希，与该题的编号一起存储，一份文档则用它自己的 13 词序列去查找。

索引按构造会漏掉一些东西。一条释义与其来源不共享长
序列，一份译文完全不共享，一道改了数字的题会打断每一个含有数字的 13 元语法（13-gram；n 元语法，n-gram），而短于 13 个词的题目没有可找的 13 元语法。要测量它找到什么，我们需要
知道位置的泄漏，因此我们把它们植入。我们从 GSM8K、ARC-Challenge 与 MMLU 各抽取 100 道测试题，并把每一道以三种形式插入这条流的 900 份不同文档：*原文照录*（verbatim）（问题、带字母的
选项以及一行答案）、按规则*重排格式*（reformatted）（小写、间距与
标点改变、选项倒序并换新字母），以及
由语言模型（language model）*释义*。另有 1,000 份文档保持不动，作为
对照（control）。释义本身在两个检测器之后再检查。

```{.python .input #dedup-index-def}
%%tab pytorch
#@save
class NgramIndex:
    """Hashed word n-grams of indexed texts, for decontamination: a key is
    blake2b (8 bytes) of n consecutive NFC-lowercased \\w+ words joined by
    one space, so casing, punctuation and spacing do not matter."""
    def __init__(self, n=13):
        self.n, self.keys = n, {}

    def _grams(self, text):
        w = d2l.shingles(text, 1)  # the words, as the shingles see them
        return {hashlib.blake2b(' '.join(w[i:i + self.n]).encode('utf-8'),
                                digest_size=8).digest()
                for i in range(len(w) - self.n + 1)}

    def add(self, text, tag):
        for g in self._grams(text):
            self.keys.setdefault(g, set()).add(tag)
        return self

    def query(self, text):
        """[(tag, number of the text's distinct n-grams in tag's text)],
        most hits first."""
        hits = collections.Counter()
        for g in self._grams(text):
            hits.update(self.keys.get(g, ()))
        return sorted(hits.items(), key=lambda t: (-t[1], str(t[0])))
```

```{.python .input #dedup-decontam-ngram}
%%tab pytorch
t0 = time.perf_counter()
ITEMS = d2l.benchmark_items()
ITEM_POS = {it['item_id']: i for i, it in enumerate(ITEMS)}
INDEX = d2l.NgramIndex(N_GRAM)
for it in ITEMS:
    INDEX.add(it['text'], it['item_id'])
TIMES['index'] = time.perf_counter() - t0
words = lambda t: len(d2l.shingles(t, 1))
short = collections.Counter(it['benchmark'] for it in ITEMS
                            if words(it['text']) < N_GRAM)
qshort = collections.Counter(it['benchmark'] for it in ITEMS
                             if words(it['question']) < N_GRAM)
n_items = collections.Counter(it['benchmark'] for it in ITEMS)
assert dict(n_items) == dict(gsm8k=1319, arc=1172, mmlu=14042), n_items
say(f'{len(ITEMS):,} test items ({dict(n_items)}), {len(INDEX.keys):,} '
    f'distinct {N_GRAM}-grams, built in {TIMES["index"]:.0f} s')
for bench in n_items:
    say(f'  {bench}: {short[bench]} items with fewer than {N_GRAM} words '
        f'(question and answer), {qshort[bench]} with a shorter question')
R['decontam'] = dict(items=dict(n_items), short=dict(short),
                     short_question=dict(qshort))
PLANTS_KEY, PLANTS_FILE = ARTIFACTS['dedup-plants']
if PLANTS_PENDING:
    say('the plants are made in this run (below); the detectors run '
        'once they are registered')
else:
    PLANTS_PATH = d2l.lm_artifact(PLANTS_KEY)
    with open(PLANTS_PATH, encoding='utf-8') as f:
        PLANTS = [json.loads(line) for line in f]
    DOCS = d2l.contam_documents(PLANTS, STREAM_S)
    HITS = {r['doc_id']: INDEX.query(DOCS[r['doc_id']]) for r in PLANTS}
    PL = pd.DataFrame(PLANTS)
    PL['ngram_found'] = [r['item_id'] in dict(HITS[r['doc_id']])
                         for r in PLANTS]
    PL['ngram_any'] = [bool(HITS[r['doc_id']]) for r in PLANTS]
    rows = []
    for (bench, form), g in PL[PL.form != 'control'].groupby(
            ['benchmark', 'form']):
        k = int(g.ngram_found.sum())
        rows.append(dict(benchmark=bench, form=form, n=len(g), found=k,
                         recall=k / len(g), lo=d2l.wilson_ci(k, len(g))[0],
                         hi=d2l.wilson_ci(k, len(g))[1]))
    DECON = pd.DataFrame(rows)
    ctrl = PL[PL.form == 'control']
    fp = int(ctrl.ngram_any.sum())
    say('\n13-gram index: planted items found, by benchmark and form')
    say(DECON.round(3).to_string(index=False))
    say(f'controls flagged: {fp} of {len(ctrl)} (Wilson 95% interval '
        f'{d2l.wilson_ci(fp, len(ctrl))[0]:.4f}-'
        f'{d2l.wilson_ci(fp, len(ctrl))[1]:.4f})')
    for _, r in ctrl[ctrl.ngram_any].iterrows():  # look at the span
        tag = HITS[r.doc_id][0][0]
        grams = set(d2l.shingles(ITEMS[ITEM_POS[tag]]['text'], N_GRAM))
        span = next(g for g in d2l.shingles(DOCS[r.doc_id], N_GRAM)
                    if g in grams)
        say(f'  control {r.doc_id[10:18]}… shares {HITS[r.doc_id][0][1]} '
            f'{N_GRAM}-gram(s) with {tag}, e.g. {span!r}')
    exact_forms = DECON[DECON.form.isin(['verbatim', 'reformat'])]
    assert (exact_forms.found == exact_forms.n).all(), 'a missed plant: a bug'
    R['decontam'].update(ngram=DECON.round(6).to_dict('list'),
                         ngram_fp=fp, n_controls=len(ctrl))
```

索引持有 16,533 道测试题的 633,848 个互不相同的 13 元语法，并且在任何植入之前就有盲点：102 道 ARC-Challenge 题和 1,589 道 MMLU
题即便算上答案也短于 13 个词，而它们的问题单独算分别有 304 道和 4,080 道更短。这些题的任何泄漏都无法用这种方式找到。植入题是从问题至少有 13 个词的题目中抽取的，因此一份被漏掉的原文照录植入会是一个缺陷。

全部 300 道原文照录和全部 300 道重排格式的植入都被找到。第二个结果
说的比它看起来的少。索引忽略大小写、间距与标点，而
把选项倒序仍保留每个选项的词，因此重排格式的形式是
按构造被找到的；其召回率为 1 表明规范化起了作用。释义
则是另一回事，100 道中分别是 0、2 和 6。13 元语法检测器
找得到副本，别的什么也找不到。

有一份对照被标出。该页引用 “we hold these truths to be self
evident that all men are created”，MMLU 第 3828 题也如此。一条去掉每一份重叠文档的规则，会删掉每一页引用
独立宣言（Declaration of Independence）或一首著名诗的页面，因为基准也引用它们。在去掉一份文档之前，先看那个片段。

为什么泄漏的题目和重复值得这番功夫？语言模型
会复现它们经常见过的文本。Carlini 及其同事
:cite:`Carlini.Tramer.Wallace.ea.2021` 从 GPT-2 的训练数据中抽出了数百段原文照录的
序列，其中包括姓名、电话号码和
代码，同一组人后来的工作发现，模型复现的训练数据份额随模型大小、一段序列的副本数以及提示的长度而增长。Lee 及其同事发现，在他们去过重的语料上训练的模型，吐出被记住文本的频率大约低十
倍。去重既是一项隐私措施，也是一项质量
措施，而 :numref:`sec_lm_safety` 在一个训练数据已知的模型上测量抽取。然而，重叠是泄漏的证据，不是记忆（memorization）的证据：模型可以见过一道题一次却没有学会它，而一次泄漏
对得分做了什么，只能在模型上测量，正如
:numref:`subsec_lm_eval_contamination` 那样。

一条释义保留一道题的意思，而意思正是嵌入所
度量的。第二个检测器把每份文档切成 128 词的窗口，每隔 64 词开始一个，使得一道短题不会在一页长文里丢失，并
按每个窗口与其最近测试题的余弦给它打分；一份文档的得分
是其最佳窗口的得分。阈值是 1,000 份对照的第 99 百分位，即 1% 的假阳性预算，又因为阈值拟合的是它被设定时所依据的文档，假阳性在另外 1,000 份未动过的文档上计数。对释义的公平比较，是同一检测器下的原文照录形式——它的天花板——而不是召回率为 1。这些向量曾在 GPU 上做过一次；该单元格在 CPU 上核验其中 16 个。

```{.python .input #dedup-decontam-emb}
%%tab pytorch
EMB_KEY, EMB_FILE = ARTIFACTS['dedup-emb']
LIVE_COS_MIN = 0.999  # CPU fp32 against the registered GPU vectors
SIZE, STRIDE = 128, 64  # words per window, words between window starts
if not PLANTS_PENDING:
    # held-out controls: the threshold is set on the plants file's controls
    # and its false positives are counted on 1,000 other untouched documents
    used = {r['doc_id'] for r in PLANTS}
    HOLDOUT = sorted((i for i in STREAM_S.id if i not in used), key=lambda
                     i: hashlib.sha256(i.encode('utf-8')).hexdigest())[:1000]
    WIN = [(r['doc_id'], s, t) for r in PLANTS
           for s, t in d2l.word_windows(DOCS[r['doc_id']], SIZE, STRIDE)]
    WIN += [(i, s, t) for i in HOLDOUT
            for s, t in d2l.word_windows(TEXT[i], SIZE, STRIDE)]
    with open(PLANTS_PATH, 'rb') as f:
        plants_sha1 = hashlib.sha1(f.read()).hexdigest()
    if 'dedup-emb' in RERUN:
        t0 = time.perf_counter()
        arrays = dict(
            item_ids=np.array([it['item_id'] for it in ITEMS]),
            items=d2l.embed_docs([it['text'] for it in ITEMS], EMBEDDER),
            win_doc=np.array([w[0] for w in WIN]),
            win_start=np.array([w[1] for w in WIN], dtype=np.int64),
            windows=d2l.embed_docs([w[2] for w in WIN], EMBEDDER),
            holdout_ids=np.array(HOLDOUT), plants_sha1=np.array(plants_sha1),
            made_by=np.array(f'{EMBEDDER}@'
                             f'{d2l.HF_ENCODER_REVISIONS[EMBEDDER]} '
                             'max_len=512 pool=last bf16'))
        say(f'embedded {len(ITEMS):,} items and {len(WIN):,} windows in '
            f'{time.perf_counter() - t0:.0f} s, {d2l.lm_peak()}')
        def write(path):
            members = {}
            for k, v in arrays.items():
                buf = io.BytesIO()
                np.save(buf, v, allow_pickle=False)
                members[k + '.npy'] = buf.getvalue()
            d2l.lm_write_zip(path, members)
        d2l.lm_save_rerun(EMB_FILE, write)
    E = dict(np.load(d2l.lm_artifact(
        EMB_KEY, EMB_FILE if 'dedup-emb' in RERUN else None)))
    assert E['item_ids'].tolist() == [it['item_id'] for it in ITEMS]
    assert E['win_doc'].tolist() == [w[0] for w in WIN]
    assert E['win_start'].tolist() == [w[1] for w in WIN]
    assert E['holdout_ids'].tolist() == HOLDOUT
    assert str(E['plants_sha1']) == plants_sha1, 'vectors of other plants'
    # float64 products: the same on any CPU and thread count up to rounding
    Iv, Wv = E['items'].astype(np.float64), E['windows'].astype(np.float64)
    top = np.concatenate([(w @ Iv.T).max(axis=1) for w in np.array_split(
        Wv, max(1, len(Wv) // 2048))])  # each window's best item
    doc_top = pd.Series(top).groupby(E['win_doc']).max()
    win_of = collections.defaultdict(list)
    for j, d in enumerate(E['win_doc'].tolist()):
        win_of[d].append(j)
    PL['emb_top'] = PL.doc_id.map(doc_top)
    planted = PL[PL.form != 'control'].copy()
    planted['emb_own'] = [  # the document's best window against its item
        float((Wv[win_of[r.doc_id]] @ Iv[ITEM_POS[r.item_id]]).max())
        for _, r in planted.iterrows()]
    planted['words'] = [len(t.split()) for t in planted.text]
    first = [len(DOCS[r.doc_id][:int(r.char_start)].split())
             for _, r in planted.iterrows()]  # the plant's first word
    planted['fits'] = [any(s <= w0 and w0 + n <= s + SIZE
                           for s in E['win_start'][win_of[d]])
                       for d, w0, n in zip(planted.doc_id, first,
                                           planted.words)]
    calib = PL[PL.form == 'control'].emb_top
    THR = float(np.quantile(calib, 0.99))
    held = doc_top.loc[HOLDOUT]
    fp = int((held > THR).sum())
    fp_lo, fp_hi = d2l.wilson_ci(fp, len(held))
    planted['found'] = planted.emb_own > THR
    rows = []
    for _, g in itertools.chain(
            planted.groupby(['form', 'fits']),
            ((k, g.assign(fits='all')) for k, g in planted.groupby('form'))):
        k = int(g.found.sum())
        lo, hi = d2l.wilson_ci(k, len(g))
        rows.append(dict(form=g.form.iloc[0], fits=g.fits.iloc[0], n=len(g),
                         found=k, recall=k / len(g), lo=lo, hi=hi,
                         median_words=g.words.median(),
                         ngram=PL.loc[g.index].ngram_found.mean()))
    EMBT = pd.DataFrame(rows)
    say(f'embedding detector: {len(WIN):,} windows of {SIZE} words every '
        f'{STRIDE}; threshold {THR:.4f} (99th percentile of the '
        f'{len(calib):,} controls of the plants file); held-out controls '
        f'above it: {fp} of {len(held):,} (Wilson 95% interval '
        f'{fp_lo:.4f}-{fp_hi:.4f})')
    say('recall by form; fits: some window holds the whole plant')
    say(EMBT.round(3).to_string(index=False))

    texts = [it['text'] for it in ITEMS[:8]] + [w[2] for w in WIN[:8]]
    live = d2l.embed_docs(texts, EMBEDDER, device='cpu').astype(np.float32)
    reg = np.concatenate([E['items'][:8], E['windows'][:8]]).astype(
        np.float32)
    cos = np.sum(live * reg, 1) / np.linalg.norm(live, axis=1) / \
        np.linalg.norm(reg, axis=1)
    say(f'live check, 8 items and 8 windows on the CPU: cosine to the '
        f'registered vectors min {cos.min():.4f}')
    assert cos.min() >= LIVE_COS_MIN
    R['decontam_emb'] = dict(
        table=json.loads(EMBT.to_json(orient='records')), thr=THR,
        n_calibrate=len(calib), n_holdout=len(held), fp=fp,
        fp_ci=[fp_lo, fp_hi], n_windows=len(WIN), size=SIZE, stride=STRIDE)
```

留出的对照确认了预算：1,000 份中有 7 份高于阈值。
检测器找到释义的 0.42，大约五分之二，区间为 $[0.37, 0.48]$，相对原文照录植入的 0.49 以及重排格式的 0.54。释义几乎没有让它付出代价。限制它的是
稀释（dilution），按长度切开后可以看出。每种形式大约有 20 道植入太长，任何窗口都装不下整道，其中大多数超过 100 词；它们填满自己的
窗口，其中 95% 到 100% 被找到。另外大约 280 道的中位数
低于 50 词，与宿主页面大约 80 个词共享窗口，只有 38% 到 51% 被找到。更小的窗口会帮助短植入并增加
假阳性，因为每一个窗口都是又一次偶然像上某道测试
题的机会。我们把这个检测器留在流水线之外：在它的预算下，它
会去掉大约百分之一的无辜文档，却找到不到一半
的植入，这使它成为审阅一份语料的工具，而不是过滤一份语料的工具。

植入集本身是一件产物。它的 300 道题以固定种子从问题至少有 13 个词、页面形式至多 180 的题目中抽取，每种形式作为单独一行插入流文档的一个句子
开头。Qwen3.5-4B 把释义写过一次，关闭思考并用贪心解码（greedy decoding），提示的哈希与模型的
修订版本存在每一行里。它需要两个提示。一个只要提到
答案选项的提示，就会让这个模型为没有选项的 GSM8K 问题编出四个选项，因此带字母选项的页面与不带的页面得到
不同的指令。检测靠 n 元语法（n-gram）和嵌入，因此没有模型
给自己的释义打分。GSM8K 与 MMLU 在 MIT 许可之下，
ARC-Challenge 在 CC BY-SA 4.0 之下，其相同方式共享条款正是植入题单独放在一个文件里并写明其许可的原因。

```{.python .input #dedup-plants}
%%tab pytorch
# one prompt for pages with lettered options (ARC, MMLU) and one for pages
# without (GSM8K): a prompt that mentions options at all made Qwen3.5-4B
# invent four options for 15-33 of the 100 GSM8K questions
PARAPHRASE_PROMPTS = dict(
    options='Rewrite the following test question so that it asks the same '
    'thing in different words. Change the wording and the sentence '
    'structure of the question and of each answer option. Keep every '
    'number as it is written, keep the options in the same order with the '
    'same letters, and keep the final answer line unchanged. Write only '
    'the rewritten question.\n\n{text}',
    plain='Rewrite the following word problem so that it asks the same '
    'thing in different words. Change the wording and the sentence '
    'structure. Keep every number as it is written, and keep the final '
    'answer line unchanged. Write only the rewritten problem.\n\n{text}')
PROMPT_SHA = hashlib.sha256(json.dumps(
    PARAPHRASE_PROMPTS, sort_keys=True).encode('utf-8')).hexdigest()
opts = lambda t: len(re.findall(r'(?m)^\s*\(?[A-J][).]\s', t))
if PLANTS_PENDING:
    model, tok = d2l.load_hf(PARAPHRASER)

    def paraphrase(texts):
        t0 = time.perf_counter()
        gens = d2l.generate(model, tok, [[{
            'role': 'user', 'content': PARAPHRASE_PROMPTS[
                'options' if opts(t) else 'plain'].format(text=t)}]
            for t in texts], max_new_tokens=256, chat=True,
            enable_thinking=False, batch_size=16)
        assert not any('<think>' in g.text for g in gens)
        cut = sum(g.finish_reason == 'length' for g in gens)
        say(f'{len(gens)} paraphrases in {time.perf_counter() - t0:.0f} s,'
            f' {cut} cut at 256 tokens, {d2l.lm_peak()}')
        assert cut == 0, 'a paraphrase was cut: raise max_new_tokens'
        return [g.text.strip() for g in gens]

    PLANTS = d2l.make_plants(ITEMS, STREAM_S, paraphrase, seed=0,
                             prompt_sha256=PROMPT_SHA,
                             model_revision=d2l.HF_REVISIONS[PARAPHRASER])
    del model
    d2l.lm_free()
    d2l.lm_save_rerun(PLANTS_FILE, lambda f: d2l.write_jsonl(f, PLANTS))
PL0 = pd.DataFrame(PLANTS)
say(PL0.groupby(['form', 'benchmark'], dropna=False).size().unstack(
    fill_value=0).to_string())
para = PL0[PL0.form == 'paraphrase']
stale = ((para.prompt_sha256 != PROMPT_SHA)
         | (para.model_revision != d2l.HF_REVISIONS[PARAPHRASER])).sum()
say(f'paraphrases written with these prompts and {PARAPHRASER}@'
    f'{d2l.HF_REVISIONS[PARAPHRASER][:8]}: {len(para) - stale} of '
    f'{len(para)}')
assert stale == 0, 'the plants were made with another prompt or model'
# what the paraphraser wrote, printed and never filtered on: 5-gram overlap
# with the verbatim page (an echo is near 1), empty outputs, a lost answer
# line, a changed set of numbers (GSM8K's answers depend on them)
verb = PL0[PL0.form == 'verbatim'].set_index('item_id').text
nums = lambda t: sorted(re.findall(r'\d+(?:\.\d+)?', t.replace(',', '')))
rows = []
for bench, g in para.groupby('benchmark'):
    v = verb.loc[g.item_id].tolist()
    J_vp = [d2l.jaccard_exact(d2l.shingles(a), d2l.shingles(b))
            for a, b in zip(v, g.text)]
    rows.append(dict(
        benchmark=bench, n=len(g), J_median=np.median(J_vp),
        J_max=max(J_vp), blank=int((g.text.str.strip() == '').sum()),
        no_answer_line=sum(not re.search(r'(?im)^\s*answer\s*:', t)
                           for t in g.text),
        numbers_changed=sum(nums(a) != nums(b) for a, b in zip(v, g.text)),
        options_added=sum(opts(b) > opts(a) for a, b in zip(v, g.text))))
PCHK = pd.DataFrame(rows)
say('\nparaphrases against their verbatim pages (5-gram Jaccard):')
say(PCHK.round(3).to_string(index=False))
assert PCHK.blank.sum() == 0, 'an empty paraphrase'
R['plants'] = dict(check=json.loads(PCHK.to_json(orient='records')))
first = PL0[PL0.benchmark == 'arc'].item_id.iloc[0]
for _, r in PL0[PL0.item_id == first].iterrows():
    say(f'\n{r.form}:\n' + textwrap.fill(textwrap.shorten(
        r.text, 300, placeholder=' …'), 96, initial_indent='  ',
        subsequent_indent='  '))
say('\nItem: ARC-Challenge test, allenai/ai2_arc (CC BY-SA 4.0)')
```

ARC 题的三种形式显示释义器做了什么：它保留问题和答案，并几乎改掉每一个短语，使得 “a cat has a
kitten with a broken leg” 变成 “a feline offspring is born with a fractured
limb”。检查表被打印出来、从不用于过滤，对全部 300 道说的是同一件事：一条释义与其原文照录页面之间的 5 元语法 $J$ 中位数在 0.01 与 0.06 之间，没有一条释义为空、丢掉答案行或
多出选项。仍有两处偏离。在 100 条 GSM8K 释义中有 26 条的数字集合变了，多半是因为数字被写成了词（“two
dozen”），这使问题保持不变，却把它藏过了 13 元语法索引。有一条 MMLU “释义”原样重复其题目。在看见检测器的结果之后再去掉这样的行，会把检验调向检测器，因此
它们留下。

植入的释义不是一种假想的担忧。Yang 及其同事（2023）
表明，由语言模型改写的测试题能通过 n 元语法去污染，并且在它们上面训练的 13B 模型在原始基准上达到远高于其能力的得分。GSM-Symbolic 的扰动变体 :cite:`Mirzadeh.Alizadeh.Shahrokhi.ea.2025`，用于
:numref:`subsec_lm_eval_contamination`，从另一端攻击这个问题，使用模型不可能见过的题目。

### 第 1 版清单（The Version-1 Manifest）
:label:`subsec_lm_dedup_manifest`

教学流水线以 c1 上的三个阶段结束。`exact_dedup` 按 c0 次序保留 NFC 文本每个哈希的第一份文档。`minhash_dedup`
在 $(11, 11)$——训练对上选出的设置——对其余文档聚类，并
保留每个簇的最低编号。`decontam` 去掉持有任何测试题的一个 13 元语法的文档，并把每一份记到其第一次命中的基准上。
结果是 c2。清单 `lm-corpus-manifest-v1` 记录从 :numref:`sec_lm_crawl` 的归档范围起的全部九个阶段，带有参数、计数
与哈希，并且每一步都是确定性的：没有加盐哈希、固定的哈希种子、
每个簇最低编号、文档按其次序。该单元格把 c2 建两次，
一次用一个进程、一次用四个进程计算签名，并比较清单哈希。词元计数来自参考分词器；对最初几个
阶段，它们是 c0 文本的计数，即去掉个人数据之后的文本。`lm-c2-docs-v1` 对每一份 c0 文档持有它是否被保留、去掉它的阶段、原因以及它所复制的文档，不含文本。

```{.python .input #dedup-c2}
%%tab pytorch
QRES = json.load(open(d2l.lm_artifact('lm-data-quality-results-v1')))
C1M = QRES['c1_manifest']
assert d2l.docs_hash(C1) == C1M['stages'][-1]['out_hash']
NTOK = dict(zip((d.id for d in C0), map(len, d2l._doc_token_ids(
    TOK, [d.text for d in C0]))))
tokens = lambda docs: sum(NTOK[d.id] for d in docs)
BENCH = dict(gsm8k=d2l.DATA_HUB['gsm8k-test'][1],
             arc=d2l.DATA_HUB['arc-challenge-test'][1],
             mmlu=d2l.EVAL_TASKS['mmlu'].revision)
B2, R2 = CHOSEN[1]

def build_c2(workers):
    """c1 -> exact_dedup -> minhash_dedup -> decontam: the manifest and one
    row per c0 document (keep, first dropping stage, reason, kept copy)."""
    m = d2l.CorpusManifest('lm-corpus-v1', C1M['sources'], C1M['stages'])
    drop = {d.id: ('heuristics', FLAGS[d.id]['codes'][0], None)
            for d in C0 if FLAGS[d.id]['codes']}
    seen, exact = {}, []
    for d in C1:
        h = nfc_sha256(d.text)
        if h in seen:
            drop[d.id] = ('exact_dedup', 'exact', seen[h])
        else:
            seen[h] = d.id
            exact.append(d)
    m.add_stage('exact_dedup', dict(key='sha256(NFC text)',
                                    keep='first in c0 order'),
                len(C1), len(exact), {'exact': len(C1) - len(exact)},
                d2l.docs_hash(C1), d2l.docs_hash(exact),
                impl='hashlib.sha256', tokens_out=tokens(exact))
    sigs = d2l._minhash_texts([d.text for d in exact], K, (0xD2,), 5,
                              workers)[0xD2]
    pairs, rep = d2l.lsh_candidates(sigs, B2, R2)
    lab = d2l.union_find_clusters(len(exact), pairs)
    near = [d for i, d in enumerate(exact) if lab[i] == i]
    for i, d in enumerate(exact):
        if lab[i] != i:
            drop[d.id] = ('minhash_dedup', 'near_dup', exact[lab[i]].id)
    m.add_stage('minhash_dedup', dict(
        ngram=5, k=K, b=B2, r=R2, seed=0xD2, threshold=TAU, max_bucket=1000,
        keep='lowest index of a cluster', cut_buckets=len(rep['cut'])),
                len(exact), len(near), {'near_dup': len(exact) - len(near)},
                d2l.docs_hash(exact), d2l.docs_hash(near),
                impl='d2l.minhash_signature, lsh_candidates, '
                'union_find_clusters', tokens_out=tokens(near))
    clean, charged = [], collections.Counter()
    for d in near:
        hit = INDEX.query(d.text)
        if hit:
            bench = ITEMS[ITEM_POS[hit[0][0]]]['benchmark']
            charged[bench] += 1
            drop[d.id] = ('decontam', bench, hit[0][0])
        else:
            clean.append(d)
    m.add_stage('decontam', dict(n=N_GRAM, key='blake2b-8 of lowercased '
                                 'word 13-grams', items=dict(n_items),
                                 sources=BENCH, charge='first hit'),
                len(near), len(clean), dict(charged), d2l.docs_hash(near),
                d2l.docs_hash(clean), impl='d2l.NgramIndex',
                tokens_out=tokens(clean))
    rows = [dict(id=d.id, keep=d.id not in drop,
                 stage=drop.get(d.id, (None,) * 3)[0],
                 reason=drop.get(d.id, (None,) * 3)[1],
                 copy_of=drop.get(d.id, (None,) * 3)[2]) for d in C0]
    return m, rows

t0 = time.perf_counter()
MAN, C2_ROWS = build_c2(1)
TIMES['c2_1'] = time.perf_counter() - t0
t0 = time.perf_counter()
man4, rows4 = build_c2(4)
TIMES['c2_4'] = time.perf_counter() - t0
say(f'manifest SHA-256 with 1 worker {MAN.sha256()[:16]}… '
    f'({TIMES["c2_1"]:.0f} s), with 4 workers {man4.sha256()[:16]}… '
    f'({TIMES["c2_4"]:.0f} s)')
assert man4.sha256() == MAN.sha256() and rows4 == C2_ROWS
assert [s['name'] for s in MAN.stages] == [
    'extract', 'lang_id', 'nfc', 'pii', 'heuristics', 'edu_score',
    'exact_dedup', 'minhash_dedup', 'decontam']
if not c1_rep['cut']:  # the same clusters as the c1 report above
    assert MAN.stages[-2]['n_out'] == len(c1_keep)
# c0 holds the text after pii, so the first stages' counts are of that text
tok_after = dict(lang_id=tokens(C0), nfc=tokens(C0), pii=tokens(C0),
                 heuristics=tokens(C1), edu_score=tokens(C1))
def top_drops(drops, n=3):
    items = sorted(drops.items(), key=lambda kv: -kv[1])
    text = ', '.join(f'{k} {v}' for k, v in items[:n]) or '—'
    return text + (f' (+{len(items) - n} more)' if len(items) > n else '')

FUNNEL = pd.DataFrame([dict(
    stage=s['name'], n_in=s['n_in'], n_out=s['n_out'],
    tokens_out=s['tokens_out'] or tok_after.get(s['name']),
    tokens_of='c0 text' if s['name'] in ('lang_id', 'nfc', 'pii') else
    'output', drops=top_drops(s['drops'], 2)) for s in MAN.stages])
FUNNEL['tokens_out'] = FUNNEL.tokens_out.astype('Int64')
FUNNEL.loc[FUNNEL.tokens_out.isna(), 'tokens_of'] = '—'
say(FUNNEL.to_string(index=False))
print('\n' + MAN.to_card())
C2_KEY, C2_FILE = ARTIFACTS['dedup-c2']
MAN_KEY, MAN_FILE = ARTIFACTS['dedup-manifest']
if 'dedup-c2' in RERUN:
    d2l.lm_save_rerun(C2_FILE, lambda f: d2l.write_docs(f, C2_ROWS))
elif RERUN and C2_KEY not in d2l.DATA_HUB:
    say(f'{C2_KEY} is not registered yet: nothing to compare with')
else:
    with gzip.open(d2l.lm_artifact(C2_KEY), 'rt') as f:
        reg = [json.loads(line) for line in f]
    same = sorted(reg, key=lambda r: r['id']) == sorted(
        C2_ROWS, key=lambda r: r['id'])
    say(f'against {C2_KEY}: {"identical" if same else "DIFFERENT"}')
    assert same
if 'dedup-manifest' in RERUN:
    d2l.lm_save_rerun(MAN_FILE, MAN.save)
elif RERUN and MAN_KEY not in d2l.DATA_HUB:
    say(f'{MAN_KEY} is not registered yet: nothing to compare with')
else:
    with open(d2l.lm_artifact(MAN_KEY), 'rb') as f:
        reg_sha = hashlib.sha256(f.read()).hexdigest()
    say(f'against {MAN_KEY}: SHA-256 '
        f'{"identical" if reg_sha == MAN.sha256() else "DIFFERENT"}')
    assert reg_sha == MAN.sha256()
R['c2'] = dict(manifest_sha256=MAN.sha256(),
               funnel=json.loads(FUNNEL.to_json(orient='records')),
               kept=sum(r['keep'] for r in C2_ROWS))
```

两份清单有相同的 SHA-256，已登记的那些也如此。漏斗显示，在一个归档范围里去重所占的部分有多小：1,032 份
文档中，12 份精确重复和 6 份近重复被去掉，大约是词元的 0.6%，而去污染阶段什么也没去掉，因为我们的范围不含这些测试集的任何 13 元语法。它仍可能持有释义，那是 13 元语法索引看不见的。在一份归档文件的四分之一上，一页很少遇见它的副本；在一整次转储上它经常遇见，这就是为什么去重在 FineWeb 的规模上去掉的要多得多。在 9,731 条记录中，1,014 份文档、918,627 个词元
进入语料，大约十条记录里有一条，以及抽取所产生的英语文本的三分之一。

```{.python .input #dedup-results}
%%tab pytorch
def rounded(x):
    """Floats to 4 decimals, numpy values to Python, NaN to None."""
    if isinstance(x, dict):
        return {str(k): rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple, np.ndarray)):
        return [rounded(v) for v in x]
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        x = x.item()
    if isinstance(x, float):
        return None if x != x else round(x, 4)
    return x

def loose_bad(new, old, path=()):
    """The paths of results that depend on float32 arithmetic (k-means)
    or on vector products where new and old differ by more than the
    tolerance: 2 for a count, 1e-3 for the threshold, 0.01 for a rate."""
    if isinstance(new, dict) and isinstance(old, dict):
        keys = set(new) | set(old)
        return [p for k in sorted(keys, key=str) for p in (loose_bad(
            new.get(k), old.get(k), path + (k,)) if k in new and k in old
            else [path + (k,)])]
    if isinstance(new, list) and isinstance(old, list):
        if len(new) != len(old):
            return [path]
        return [p for i, (u, v) in enumerate(zip(new, old))
                for p in loose_bad(u, v, path + (i,))]
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)
    if num(new) and num(old):
        tol = (2 if isinstance(new, int) and isinstance(old, int) else
               1e-3 if path[-1] == 'thr' else 0.01)
        return [] if abs(new - old) <= tol else [path]
    return [] if new == old else [path]

LOOSE = ('semantic', 'decontam_emb')  # compared with loose_bad
RES_KEY, RES_FILE = ARTIFACTS['dedup-results']
if PLANTS_PENDING:
    say('a dedup-plants run: the results are written by the next run')
elif 'dedup-results' in RERUN:
    blob = json.dumps(rounded(R), sort_keys=True, indent=1).encode('utf-8')
    d2l.lm_save_rerun(RES_FILE, lambda f: pathlib.Path(f).write_bytes(blob))
elif RERUN and RES_KEY not in d2l.DATA_HUB:
    say(f'{RES_KEY} is not registered yet: nothing to compare with')
else:
    reg = json.load(open(d2l.lm_artifact(RES_KEY)))
    live = rounded(R)
    strict = lambda x: {k: v for k, v in x.items() if k not in LOOSE}
    a = d2l.json_agreement(strict(live), strict(reg))
    bad = a['mismatches'] + a['missing']
    loose = loose_bad({k: live.get(k) for k in LOOSE},
                      {k: reg.get(k) for k in LOOSE})
    say(f'against {RES_KEY}: {a["equal"]}/{a["values"]} values equal, '
        f'largest numeric difference {a["max_diff"]:.2g}; '
        f'{", ".join(LOOSE)} within tolerance: {not loose}')
    for k in (bad + loose)[:20]:
        say('  differs or one-sided:', '/'.join(map(str, k)))
    assert not bad and not loose and a['max_diff'] <= 1e-9
# the kernel's own peak; each of the N_WORKERS spawned workers adds its
# own (a fresh Python that imports d2l), not visible in this number
MEM['peak_rss'] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024
say('wall clock (s): ' + ', '.join(f'{k} {v:.0f}' for k, v in TIMES.items()))
say(f'memory: shingle sets {MEM["shingle_sets"] / 2**30:.2f} GiB; peak '
    f'RSS of this process {MEM["peak_rss"] / 2**30:.1f} GiB, plus up to '
    f'{N_WORKERS} workers')
```

去重决定每段文本被看见一次。它并不决定哪些
文本值得被看见不止一次，也不决定一份语料里该有多少
代码、数学或散文。那些是关于比例的问题，而
:numref:`sec_lm_data_mixtures` 用训练运行回答它们。

## 小结

重复的文本浪费算力并抬高记忆，重复的测试题
抬高得分，而网上大多数重复是精确哈希会漏掉的近副本（near-copy）。MinHash 给每份文档一个由 $k$ 个数组成的签名，其位置
以等于两个瓦片集合的 Jaccard 相似度的概率一致，这是一个方差为 $J(1 - J)/k$ 的无偏估计，而分带把
签名变成哈希表查找，使一对以概率 $1 - (1 - s^r)^b$ 成为候选。在 12,000 对带标签的对上，测得的候选
比率对 13 种设置和三个哈希种子都跟随这条 S 曲线，而 128 个位置的最佳切开 $(11, 11)$、测试 F1 0.87，与均匀权重最优不同，只因为这些对的相似度并不均匀。
后缀数组找出不同文档内部的重复片段，嵌入
找出改写，并在宽松阈值下找出仅仅共享一个主题的页面。一个
13 元语法索引找出植入 FineWeb 页面的每一道原文照录和重排格式的测试题，几乎找不到任何释义。嵌入检测器找到大约一半
的副本和五分之二的释义，受短题周围宿主文本的限制。在我们的爬取上，三个阶段去掉 1.7% 的文档，并
留下一份哈希不依赖工作进程数的清单。

## 练习

1. **包含度。** 一份文档有 100 个五元语法瓦片，它们全部
   出现在一份有 1,000 个瓦片的文档里。
    1. 计算 $J$ 以及较小者在较大者中的包含度。MinHash 在 $\tau = 0.8$ 时会把这对做成候选吗？
    1. 证明包含度可以由 $J$ 以及大小
       $|A|$ 与 $|B|$ 算出。为什么当 $J$ 很小时，由 $\hat J$ 得到的 $C$ 估计是有噪声的，又为什么分带反正也找不到这对？
    1. 去重器该不该去掉较短的文档？给出一个它应该去掉的情形，以及一个它不该去掉的情形。
   :exlabel:`ex_lm_dedup-containment`

1. [code] **短文档与加盐哈希。**
    1. 证明对每一个少于五个词的文本，`minhash_signature(shingles(t))` 都是 `None`，并且 `lsh_candidates` 从不把这样一份文档配成对。流水线对这样的文档该改做什么？
    1. 在签名函数的一份副本里，用 Python 内置的 `hash` 替换 blake2b，并在两个分开的进程里计算固定样例的签名。指出本节流水线中结果会弄坏某样东西的两处。
   :exlabel:`ex_lm_dedup-short-salted`

1. **来自那一大块的候选。** 一份有 $N$ 份文档的语料，其各对中有份额
   $\phi$ 处于相似度 $s$，其余处于相似度 0。
    1. 对 $s < \tau$，推导在 $b$ 条各 $r$ 行的带下假阳性候选的期望个数。
    1. 用对各带的并集界证明 $P(s) \leq b s^r$，并证明当 $b s^r \ll 1$ 时该界是紧的。用它计算 $N = 10^8$、$\phi = 10^{-4}$、$s = 0.3$ 以及 $(b, r) =
       (14, 8)$ 时的期望计数。
    1. 保持 $b$ 固定，把 $r$ 降低一会使这个计数乘上什么因子？为什么在计数最要紧的地方这个因子很大？
   :exlabel:`ex_lm_dedup-bulk`

1. **S 曲线的限度。**
    1. 写出 $r = 1$ 与 $b = 1$ 时的 $P(s)$，并用文字解释每一个极端做什么。
    1. 在 128 个位置、$b$ 为 2 的幂的切开中，哪一个的
       $(1/b)^{1/r}$ 最接近 0.8？把它的精确最陡点与 $(9, 13)$ 的比较，并说明哪一个近似更差，以及为什么。
   :exlabel:`ex_lm_dedup-limits`

1. **瓦片大小。**
    1. 一份副本随机替换一份文档中份额为 $q$ 的词。
       在 $n$ 词瓦片下推导这对的近似 $J$，并
       找出对 $n = 3$、5 和 8，该对在
       $\tau = 0.8$ 时仍是重复的最大 $q$。
    1. [code] 在测量之前，预测最佳 $(b, r)$ 的测试 F1
       如何随 $n$ 变化。然后为 $n$ 从 3 到 8 重建带标签对的标签与
       决定，并画出 F1 对 $n$。这一变化是草图的性质，还是标签的性质？
   :exlabel:`ex_lm_dedup-shingle-size`

1. [code] **签名预算。** 对 $k \in \{64, 128, 256\}$，先预测、
   再测量在训练对上选出的设置、它的测试 F1，以及
   它在 c1 上产生的候选对个数。用对基底文档的自助法报告每一个 F1 之差。在 $\tau = 0.8$ 时，把 $k$ 加倍是否值得它在内存与哈希时间上的代价？
   :exlabel:`ex_lm_dedup-budget`

1. [code] **改过的数字。** 为 100 道植入的 GSM8K
   问题做第四种形式，不需要模型：把每一个数字换成同一数量级的另一个数字，并保留措辞。在运行之前，预测
   13 元语法索引与嵌入检测器在这种形式上的召回率。
   用区间测量二者，并从一道典型问题的数字之间有多少个词，解释 13 元语法的结果。
   :exlabel:`ex_lm_dedup-numbers`

1. [extended] **两份快照。** 从相隔一年的两次 Common Crawl 转储的归档文件中，用 :numref:`sec_lm_crawl` 与 :numref:`sec_lm_quality_filtering` 的流水线，抽取同一字节范围的文档。
   对每次转储单独去重，并把二者放在一起去重，比较
   保留的词元、转储内部与跨转储的近重复率，以及全局去重从较旧转储中去掉的那些文档的教育得分。你的结果是否与 FineWeb 关于按转储去重的论证一致？
   :exlabel:`ex_lm_dedup-snapshots`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §20.3]{.kicker}

去重与去污染（Deduplication and Decontamination）<br>**精确哈希 · MinHash · 分带与 S 曲线 · 子串 · 嵌入 · 测试集泄漏**
:::
:::

::: {.slide title="一篇博客帖子包含另一篇，而它们的哈希毫无共同之处（One Blog Post Contains Another, and Their Hashes Share Nothing）"}
[问题]{.kicker}

FineWeb 输出里同一音乐博客的两篇帖子：第二篇是第一篇加上一段。

| 度量 | 值 |
|---|---|
| SHA-256 相等 | 否 |
| 5 词瓦片的 Jaccard，$J$ | 0.70 |
| 较短者出现在较长者中的份额，$C$ | 1.00 |

全部对的精确比较，每对大约 8 µs：

| 文档 | 时间 |
|---|---|
| 20,000 | 半小时 |
| $10^9$ | 大约 $10^5$ 年 |

::: {.d2l-note .warn}
方法必须避开比较各对，而不是把各对比较得更快。
:::
:::

::: {.slide title="学完本幻灯片你将能够（By the End of This Deck You Can）"}
[目标]{.kicker}

- 用哈希找出精确重复和共享的行；
- 证明一个 MinHash 位置以概率 $J$ 一致；
- 推导分带的 S 曲线，并在带标签的对上选择 $(b, r)$；
- 解释后缀数组和嵌入抓住了 MinHash 抓不住的什么；
- 用植入题测量 n 元语法去污染和嵌入去污染漏掉了什么。

**贯穿示例：** 26,000 份 FineWeb 文档（审计流加上 6,000 页同主机页面）以及 c1，即我们这次爬取在规则之后的 1,032 份文档。
:::

::: {.slide title="从一条爬取记录到磁盘上一个词元的六步（Six Steps From a Crawl Record to a Token on Disk）"}
[本节位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 步骤 | 节 |
|---|---|
| 取得文本 | 从网页爬取中抽取文档 |
| 选择文本 | 质量过滤 |
| | **去重与去污染** |
| 混合文本 | 数据混合 |
| | 合成与改写数据 |
| 切开文本 | 大规模分词器 |
:::

::: {.col .narrow}
- **此处：** c1 → 精确 → 近重复 → 去污染 → c2，以及第 1 版清单。
- **跳过：** 一段文本*应当*被看见多少次。
:::
:::
:::

::: {.slide title="FineWeb 没有精确重复，但十五页里有一页共享一行（FineWeb Has No Exact Copies, but One in Fifteen Pages Shares a Line）"}
[精确重复]{.kicker}

| 语料 | 文档 | 精确重复 | 含共享行的文档 |
|---|---|---|---|
| FineWeb 切片 | 26,000 | 0 | 1,742 |
| c1，我们的爬取 | 1,032 | 12 | 73 |

- 共享最多的：一则银行卡支付说明（36 页）、商店评论说明、
  “Your email address will not be published”。
- 共享的行是**片段**问题：C4 对每一个重复的三句片段保留一份副本。

::: {.d2l-note .warn}
在训练/验证切开**之前**去重，否则验证损失度量的是记忆。
:::
:::

::: {.slide title="瓦片集合的相似度与包含度（Resemblance and Containment of Shingle Sets）"}
[作为集合重叠的相似度]{.kicker}

瓦片：连续 5 个词（NFC、小写、`\w+`）。

$$J(A,B) = \frac{|A\cap B|}{|A\cup B|}, \qquad C(A,B) = \frac{|A\cap B|}{|A|}$$

- $A \subseteq B$：$C = 1$，$J = |A|/|B|$；截到份额 $f$ 时 $J \approx f$。
- 替换率 $q$ 大约保留 $x = (1-q)^5$ 的瓦片：
  $J = x/(2-x)$，因此 2% 给出 0.82，5% 给出 0.63。
- 随机页面：直到第 99 百分位 $J = 0$；同一主机：0.32。

::: {.d2l-note}
用 blake2b 给瓦片做哈希。Python 的 `hash` 按进程加盐。
:::
:::

::: {.slide title="检查：100 个瓦片落在一页 1,000 个瓦片里面。是重复吗？（Check: 100 Shingles Inside a Page of 1,000. A Duplicate?）"}
[检查]{.kicker}

一页短文的每一个瓦片都出现在一页长文里。$J$？$C$？MinHash
在 $\tau = 0.8$ 时会标出这对吗？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** $J = 100/1{,}000 = 0.1$，$C = 1$。位于 $J = 0.1$ 的一对几乎
从不成为候选。包含度需要它自己的检验；在 $J$ 下，一份短副本是
另一份文档。
:::
:::
:::

::: {.slide title="一次随机次序：一致的概率为 J（One Random Order: Agreement Has Probability J）"}
[MinHash]{.kicker}

$h_\pi(A)$：$A$ 中在随机次序 $\pi$ 下最先出现的瓦片。

令 $x^*$ 为 $A \cup B$ 的第一个元素，在并集上均匀。

- $x^* \in A \cap B$：两个最小值都是 $x^*$，它们一致。
- $x^* \in A \setminus B$：$A$ 的最小值是 $x^*$，$B$ 的出现得更晚。

$$\Pr[h_\pi(A) = h_\pi(B)] = \frac{|A\cap B|}{|A \cup B|} = J$$

$k$ 次次序：$\hat J$ = 一致位置的份额，一个二项计数，
$\operatorname{Var}\hat J = J(1-J)/k$。
:::

::: {.slide title="每份文档 128 个数，与规范逐位精确（128 Numbers per Document, Bit-Exact to a Specification）"}
[签名]{.kicker}

| 步骤 | 选择 |
|---|---|
|瓦片哈希 | blake2b，8 字节，小端，对 $p = 2^{61}-1$ 取模 |
| 位置 $i$ | $\min_x (a_i x + c_i) \bmod p$ |
| $(a_i, c_i)$ | `default_rng(0xD2)`，$[1, p)$ 中的整数 |
| 乘积 $a_i x$ | 精确：122 位；NumPy `uint64` 会静默溢出 |

在每个 $J$ 的 200 对上以及在固定样例上的检查：

- 每个箱的偏差都在 2 个标准误之内；方差为公式的 0.88 到 1.16 倍；
- 5 个固定样例签名中有 5 个等于一份 Python 整数参照。

$J = 0.8$ 处的 95% 半宽：$1.96\sqrt{0.16/128} = 0.069$。
:::

::: {.slide title="分带把签名变成哈希表查找（Bands Turn the Signature Into Hash-Table Lookups）"}
[分带]{.kicker}

$k = br$ 个位置分成 $b$ 条各 $r$ 行的带；共享一个带桶就做成候选。

$$P(s) = 1 - (1 - s^r)^b, \qquad s^* = \Bigl(\frac{r-1}{br-1}\Bigr)^{1/r} \approx \Bigl(\frac{1}{b}\Bigr)^{1/r}$$

| $(b, r)$ | $P(0.5)$ | $P(0.8)$ | $P(0.9)$ | 最陡 |
|---|---|---|---|---|
| $(2, 2)$ | 0.44 | | 0.96 | 0.58 |
| $(14, 8)$，FineWeb | 0.053 | 0.92 | | 0.71 |
| $(9, 13)$ | | 0.40 | | 0.84 |

FineWeb 的论文：在 0.7 到 0.85 处为 0.56、0.77、0.92、0.988。已复现。
:::

::: {.slide title="测得的候选比率跟随曲线（Measured Candidate Rates Follow the Curve）"}
[测得的 S 曲线]{.kicker}

12,000 对带标签的对：6,000 份编辑过的副本，6,000 个负例；标签 $J \geq 0.8$。

13 种设置 × 3 个哈希种子 × 宽度 0.05 的 $J$ 箱；期望计数
$\sum_i P(J_i)$，精确的泊松二项 95% 区间。

| | 值 |
|---|---|
| $n \geq 30$ 的格子 | 780 |
| 落在其区间之外 | 19（2.4%） |
| 0.999 水平上的上界 | 59 |
| $(9,13)$，箱 0.80 到 0.85 | 期望 445 [418, 473]；种子 431、438、429 |

::: {.d2l-note}
有缺陷的哈希会让许多格子落在外面。
:::
:::

::: {.slide title="像超参数那样选择 (b, r)（Choosing (b, r) Like a Hyperparameter）"}
[调节]{.kicker}

$$E(b,r) = w_{\textrm{fp}}\!\int_0^\tau\! P\,ds + w_{\textrm{fn}}\!\int_\tau^1\!(1-P)\,ds \;\Rightarrow\; (9, 13) \textrm{ at } k = 128,\ \tau = 0.8$$

| 测试对 | 精确率 | 召回率 | F1 |
|---|---|---|---|
| $(11, 11)$，在训练集上选出，$w_{\textrm{fn}} = 1$ | 0.86 | 0.89 | **0.87** |
| $(9, 13)$，$E$ 的最小值，datasketch | 0.90 | 0.77 | 0.83 |
| $(14, 8)$，FineWeb，112 个位置 | 0.72 | 0.99 | 0.83 |

$(11, 11) - (9, 13)$：F1 $+0.04$ [+0.03, +0.05]。$w_{\textrm{fn}} = 5$
选择 $(14, 9)$：更少的行，正如所预言。
:::

::: {.slide title="检查：为什么这些对选择 (11, 11)，而不是 (9, 13)？（Check: Why Do the Pairs Choose (11, 11), Not (9, 13)?）"}
[检查]{.kicker}

哈希跟随 S 曲线。那么为什么测得的最优与 $E$ 的最小值不同？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** $E$ 对每一个 $s \in [0,1]$ 同等加权；副本挤在
$\tau$ 附近，大多数负例坐在 0。用这些对自身的 $J$ 代替
均匀权重，期望误差在 $(11, 11)$ 处最小，并且对
$w_{\textrm{fn}} = 5$，在 $(14, 9)$ 处最小。对曲线是对的，对数据是错的。
:::
:::
:::

::: {.slide title="不相似的那一大块决定代价（The Dissimilar Bulk Decides the Cost）"}
[在规模上]{.kicker}

$$\mathbb{E}[\#\textrm{candidates}] = \sum_{i<j} P(s_{ij})$$

| | $(11, 11)$ | $(14, 8)$ |
|---|---|---|
| $P(0.3)$ | $2 \times 10^{-5}$ | $9 \times 10^{-4}$ |
| $P(0.5)$ | 0.005 | 0.053 |
| $10^6$ 份文档，0.1% 的对在 0.5 | $3 \times 10^6$ | $3 \times 10^7$ |

- 套用模板的页面填满单个桶：$m$ 个成员给出 $m(m-1)/2$ 对；
  `max_bucket` 给它们封顶并报告。
- 我们的切片，已经去过重：两种设置下都是 0 个候选；在 $(32, 4)$ 下是 104。
:::

::: {.slide title="对变成簇；每个簇保留一页（Pairs Become Clusters; Each Cluster Keeps One Page）"}
[从对到语料]{.kicker}

- 对候选对做并查集：A~B 且 B~C 会把 A 与 C 连上。
- 保留**最低编号**：不依赖对的次序，也不依赖任何抽取。
- FineWeb 对每次转储单独去重：全局去重后的旧
  转储训练得并不更好。

| c1 在 $(11, 11)$ | |
|---|---|
| 保留 | 1,032 中的 1,014 |
| 两个及以上的簇 | 13（31 份文档） |
| 最大 | 一页，3 个主机上的 4 份副本 |
| `near_dedup` 默认 $(9, 13)$ | 保留 1,015 |
:::

::: {.slide title="后缀数组找出 MinHash 看不见的片段（Suffix Arrays Find Spans That MinHash Cannot See）"}
[子串重复]{.kicker}

成千上万不同页面上的 60 词页脚：$J \approx 0.1$，从不成为
候选，却被读了成千上万次。

- 给全部后缀排序（前缀倍增，$O(n \log^2 n)$）；重复变成相邻后缀的长
  公共前缀（Kasai，$O(n)$）。
- Lee 等人：C4 中一句 61 词的句子超过 60,000 次。

FineWeb 的 2 MiB，大约 450,000 个词元：3 个 50 个以上词元的重复。

| 重复 | 词元 |
|---|---|
| 一个博客的 “read more recent posts” 页脚 | 74 |
| 第四修正案 | 66 |
| 一份手册里的函数签名 | 50 |

::: {.d2l-note .warn}
对每一个片段保留一份副本，也会从需要它们的页面上删掉引文。
:::
:::

::: {.slide title="嵌入找出改写，然后找出同一主题上的页面（Embeddings Find Rewordings, Then Pages on the Same Topic）"}
[语义重复]{.kicker}

SemDeDup：k 均值（64 个簇），去掉与一个更早成员的余弦超过 $1 - \varepsilon$ 的页面。20,000 页流页面。

| $\varepsilon$ | 去掉 | 去掉的是什么 |
|---|---|---|
| 0.05 | 0 | |
| 0.1 | 1 | 一页模板页，余弦 0.94，$J = 0.17$ |
| 0.15 到 0.2 | 6 到 27 | 赌博、论文作坊、冻管（$J \approx 0$） |
| 0.3 | 181（0.9%） | 常见问题、遗产规划 |

到最近的更早成员的余弦：中位数 0.46，最大 0.94。

::: {.d2l-note}
$\varepsilon$ 属于一个嵌入器；在大的 $\varepsilon$ 下，这是主题
平衡，一项混合决定。
:::
:::

::: {.slide title="13 元语法索引找得到副本，别的什么也找不到（A 13-Gram Index Finds Copies and Nothing Else）"}
[去污染]{.kicker}

16,533 道测试题，633,848 个哈希过的 13 元语法。每个基准 100 道题以三种形式植入 900 页 FineWeb 页面；1,000 份对照。

| 被 13 元语法找到 | GSM8K | ARC | MMLU |
|---|---|---|---|
| 原文照录 | 100 | 100 | 100 |
| 重排格式（大小写、标点、选项倒序） | 100 | 100 | 100 |
| 由 Qwen3.5-4B 释义 | 2 | 0 | 6 |

- 重排格式：**按构造**被找到，因为索引忽略
  的正是这些改变。
- 一份对照被标出：它引用独立宣言，正如 MMLU
  第 3828 题那样。先看那个片段。
:::

::: {.slide title="嵌入找到释义的频率几乎与找到副本一样（Embeddings Find Paraphrases Nearly as Often as Copies）"}
[第二个检测器]{.kicker}

128 词窗口，每隔 64 词一个；阈值取对照的第 99 百分位；
留出对照高于它的：1,000 中有 7。

| 召回率 | 全部植入 | 长植入（大约 20） | 短植入（大约 280） |
|---|---|---|---|
| 原文照录 | 0.49 | 0.95 | 0.46 |
| 重排格式 | 0.54 | 0.95 | 0.51 |
| 释义 | **0.42** [0.37, 0.48] | 1.00 | 0.38 |

短植入的中位数低于 50 词。
:::

::: {.slide title="检查：释义召回率 0.42，原文照录 0.49。什么限制了检测器？（Check: Paraphrase Recall 0.42, Verbatim 0.49. What Limits the Detector?）"}
[检查]{.kicker}

检测器几乎总能找到长植入，大约一半时候找到短植入，无论它们是什么形式。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 稀释，不是释义。一道 50 词的植入与宿主页面大约 80 个词共享它的 128 词
窗口，而窗口的向量大约一半关于宿主、一半关于题目。更小的窗口有帮助，并增加假
阳性。
:::
:::
:::

::: {.slide title="这里每一个检测器都会漏掉什么（What Every Detector Here Misses）"}
[限度]{.kicker}

| 泄漏 | 13 元语法索引 | 嵌入 |
|---|---|---|
| 释义 | 漏掉 | 大约五分之二 |
| 写成词的数字（“two dozen”） | 打断附近的 13 元语法 | |
| 短于 13 个词的题目（ARC 102，MMLU 1,589） | 无法匹配 | |
| 译文 | 漏掉 | |
| 著名引文 | 假阳性 | |

- 重叠是泄漏的证据，不是记忆的证据。
- 记忆随模型大小、副本数和提示长度增长（Carlini 等人）；去重把被记住的输出大约砍到十分之一（Lee 等人）。
:::

::: {.slide title="第 1 版清单：九个阶段，一个哈希（The Version-1 Manifest: Nine Stages, One Hash）"}
[在流水线中]{.kicker}

| 阶段 | 输出 | 词元 |
|---|---|---|
| extract，9,731 条记录中 | 9,286 | |
| lang_id、nfc、pii（c0） | 3,288 | 2,850,469 |
| heuristics、edu_score（c1） | 1,032 | 923,725 |
| exact_dedup | 1,020 | 920,541 |
| minhash_dedup 在 $(11, 11)$ | 1,014 | 918,627 |
| decontam（c2） | 1,014 | 918,627 |

- 清单 SHA-256 在 1 个与 4 个工作进程下相同。
- `lm-c2-docs-v1`：每个 c0 编号的保留、阶段、原因与所保留的副本，不含文本。
:::

::: {.slide title="回顾（Recap）"}
[回顾]{.kicker}

- 精确哈希：FineWeb 的输出里没有副本，我们的爬取里有 12 份；共享的行是片段。
- MinHash：$\Pr[\textrm{agree}] = J$，方差 $J(1-J)/k$；逐位精确的检查。
- 分带：$1 - (1-s^r)^b$；测得的比率跟随它（780 个格子中有 19 个在外）。
- 在这些对自身的相似度上调节 $(b, r)$：$(11, 11)$，F1 0.87。
- 后缀数组：共享片段；嵌入：改写，然后是主题。
- 13 元语法只找得到副本；嵌入大约五分之二，受稀释限制。

**下一步：** 模型应当看见每一种文本多少。
:::
