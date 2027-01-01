# 来自对比训练的文本嵌入（Text Embeddings from Contrastive Training）
:label:`sec_lm_text_embeddings`

在 :numref:`sec_lm_bert` 里，我们一次一项任务地微调（fine-tune）一个编码器（encoder）：在它的词元（token）向量之上加一个小头，在数千个带标签例子上训练，判断一句是否蕴涵另一句。搜索要的是别的东西。假定本书的一位读者想知道，书里旧的 `load_array` 辅助函数如何决定要不要打乱数据。在书的数千个段落（passage）里某处，有写出此事的那一段，而没有任何标签集描述这个问题，或下一个问题。我们想要的是每段文本一个向量，对每个段落算一次、对每个问题算一次，使得回答某个问题的段落离它最近。

ModernBERT，即 :numref:`sec_lm_bert` 的编码器，对每个词元返回一个 768 个数的向量。它被预训练来填被隐藏的词元，而那个目标里没有任何东西要求一整段文本的向量。无论如何要得到一个，显而易见的办法是把词元向量平均。往下读之前先猜一猜：若我们把书的每个段落、以及关于它的一个问题的向量都平均，十个最近的段落里有多经常会包含一个回答该问题的段落？

答案会令人沮丧，而修补有一段历史。
:citet:`Reimers.Gurevych.2019` 发现，平均后的 BERT 向量判断两句的相似度，比平均后的 GloVe 词向量更差
（:numref:`sec_lm_word_embeddings`），而在相关句子对上训练编码器修好了这一点。他们的后继者选定了一种对比损失（contrastive loss）：给编码器看一个问题、它的答案和一批其他段落，并要它挑出答案。我们先弄清平均向量为何失败，再弄清对比损失要的是怎样一种向量排布，最后在 20,000 个与本书无关的对上训练一个嵌入器（embedder），并拿它与一个在多得多的数据上训练的已发布嵌入器对照。

```{.python .input #text-embeddings-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #text-embeddings-extras}
%%tab pytorch
import collections
import json
import pandas as pd
import time
import zipfile
from safetensors.torch import load as load_safetensors
from safetensors.torch import save as save_safetensors
from sentence_transformers import SentenceTransformer
from sentence_transformers.sentence_transformer.losses import (
    MultipleNegativesRankingLoss)
```

除原始编码器外，还出现两个模型，各自固定到一次修订：Qwen3-Embedding-0.6B，一个已发布的嵌入器，以及 Qwen3-Reranker-0.6B，它把问题和段落一起读。训练本节的模型在一块 RTX 4090 上大约 13 分钟；一次正常构建改为下载检查点及其训练记录。没有 GPU 时，笔记本只搜索问题所问文档的段落，这是一个更容易的问题；正文引用 GPU 那次运行。本单元以及其后两个单元是设置，可以略读：诸如 Matryoshka 前缀和审计分桶之类的名字，会在用到它们的地方解释。

```{.python .input #text-embeddings-config}
%%tab pytorch
ENC = 'answerdotai/ModernBERT-base'  # the raw encoder of the last section
EMB_QWEN, RERANKER = 'Qwen/Qwen3-Embedding-0.6B', 'Qwen/Qwen3-Reranker-0.6B'
GPU = torch.cuda.is_available()
SMALL = not GPU  # the CPU path: the chunks of the dev documents only
DTYPE = torch.bfloat16 if GPU else torch.float32
ARTIFACTS = {  # name: (stored key, the file a regeneration writes)
    'emb-train': ('lm-enc-emb-results-v1', 'lm-enc-emb-results.json'),
    'emb-ckpt': ('lm-enc-modernbert-embed-v1', 'lm-enc-modernbert-embed.zip'),
    'emb-ckpt-mrl': ('lm-enc-modernbert-embed-mrl-v1',
                     'lm-enc-modernbert-embed-mrl.zip')}
RERUN = d2l.lm_rerun(ARTIFACTS)  # D2L_RERUN: one run writes all three
RERUN = set(ARTIFACTS) if RERUN else RERUN
assert GPU or not RERUN, 'regenerating the results needs a GPU'
N_PAIRS, N_HELD, B, TAU = 20_000, 300, 64, 0.05
LRS, SEEDS = (1e-5, 3e-5, 1e-4), (0, 1, 2)
N_CAND, LR_SEED = 5_000, 3  # held-out candidates; the lr check's own seed
MRL_DIMS = (768, 512, 256, 128, 64)  # the Matryoshka prefixes
HARD_RANKS, AUDIT_N = (11, 50), 500  # mined negatives; audited per bucket
BUCKETS = ((1, 5), (6, 10), (11, 30), (31, 50))
MAX_LEN = {'chunk': 1024, 'query': 128, 'nq_query': 48, 'nq_passage': 160}
PREFIX = {'query': 'query: ', 'passage': 'passage: '}  # E5's convention
QWEN = d2l._EMBEDDERS[EMB_QWEN]  # pooling, padding side, query format
INSTRUCT = QWEN['query_format']  # from the model card
CARD_TASK = ('Given a web search query, retrieve relevant passages that '
             'answer the query')  # the model card's default task
OUR_TASK = 'Given a question about the book, retrieve passages that answer it'
assert d2l.BOOK_TASK == CARD_TASK  # the task the chapter's retriever uses
CONFIG = dict(  # what the results are made with; reading them checks it
    model=ENC, revision=d2l.HF_ENCODER_REVISIONS[ENC], corpus=d2l.R3_VERSION,
    pairs=N_PAIRS, held=N_HELD, cands=N_CAND, batch=B, tau=TAU, lrs=LRS,
    lr_seed=LR_SEED, seeds=SEEDS,
    mrl_dims=MRL_DIMS, hard_ranks=HARD_RANKS, audit_n=AUDIT_N,
    buckets=BUCKETS, max_len=MAX_LEN, prefix=PREFIX, pooling='mean',
    reranker=RERANKER, reranker_revision=d2l.HF_ENCODER_REVISIONS[RERANKER])

def result_path(name):
    """The file this run regenerates for name, else the stored one."""
    key, file = ARTIFACTS[name]
    return d2l.lm_artifact(key, file if name in RERUN else None)

def read_result(name):
    """The results of name, checked against this notebook's settings."""
    with open(result_path(name)) as f:
        result = json.load(f)
    assert result['config'] == json.loads(json.dumps(CONFIG)), \
        f'{name} was made with other settings: D2L_RERUN={name}'
    return result

print(pd.DataFrame({'model': [ENC, EMB_QWEN, RERANKER], 'revision': [
    d2l.HF_ENCODER_REVISIONS[m][:12] for m in (ENC, EMB_QWEN, RERANKER)]},
                   index=['encoder', 'embedder', 'reranker']))
print(f'query instruction: {INSTRUCT!r}')
print(f'GPU: {GPU}; regenerating: {", ".join(sorted(RERUN)) or "none"}')
```

```{.python .input #text-embeddings-revisions}
%%tab pytorch
#@save
d2l.HF_ENCODER_REVISIONS['Qwen/Qwen3-Embedding-0.6B'] = (
    '97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3')
d2l.HF_ENCODER_REVISIONS['Qwen/Qwen3-Reranker-0.6B'] = (
    'e61197ed45024b0ed8a2d74b80b4d909f1255473')
```

```{.python .input #text-embeddings-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['nq-pairs'] = (
    'https://huggingface.co/datasets/sentence-transformers/'
    'natural-questions/resolve/f9e894e1081e206e577b4eaa9ee6de2b06ae6f17/'
    'pair/train-00000-of-00001.parquet',
    '545c1495f10231652b59e67f7ab02e6d21252fd0')
d2l.DATA_HUB['lm-enc-emb-results-v1'] = (  # D2L_RERUN=emb-train, RTX 4090
    d2l.LM_DATA_URL + 'lm-enc-emb-results-v1.json',
    'd0bd19be14746bdb7216a190a20a8abaca4145d5')
d2l.DATA_HUB['lm-enc-modernbert-embed-v1'] = (  # contrastive, seed 0, bf16
    d2l.LM_DATA_URL + 'lm-enc-modernbert-embed-v1.zip',
    'f0de3203bde6008307a9782b45733085b02f89e2')
d2l.DATA_HUB['lm-enc-modernbert-embed-mrl-v1'] = (  # Matryoshka, bf16
    d2l.LM_DATA_URL + 'lm-enc-modernbert-embed-mrl-v1.zip',
    '17b1215b6d2e2ba5d8e7ef78621afe0894718095')
```

## 作为文本向量的池化编码器状态（Pooled Encoder States as Text Vectors）
:label:`subsec_lm_emb_pooling`

在任何训练之前，我们需要一条规则，把一段文本的词元向量变成一个向量，以及一种衡量这类向量检索得好不好的办法。

### 池化与归一化（Pooling and Normalization）

把词元向量变成一个向量，常见有三种办法。*CLS 池化*（CLS pooling）取第一个位置的向量，BERT 风格的分词器在那里放一个特殊词元（special token）`[CLS]`；BERT 用句子对任务训练了那个位置。*均值池化*（mean pooling）平均所有真实词元的向量。*末词元池化*（last-token pooling）取最后一个词元的向量，这是解码器的自然选择，其因果注意力只让最后一个位置看见整段文本。`pool_hidden` 通过注意力掩码（attention mask）找出真实词元，因此无论一批在右侧还是左侧填充都能工作。

```{.python .input #text-embeddings-pool-def}
%%tab pytorch
#@save
def pool_hidden(hidden, attention_mask, mode):
    """One vector per sequence from hidden states (B, T, m): the first
    ('cls'), the mean ('mean') or the last ('last') of the positions the
    mask keeps; left and right padding both work."""
    mask = attention_mask.to(hidden.dtype)
    if mode == 'mean':
        return (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
    rows = torch.arange(hidden.shape[0], device=hidden.device)
    if mode == 'cls':
        return hidden[rows, attention_mask.argmax(1)]
    if mode == 'last':
        T = attention_mask.shape[1]
        return hidden[rows, T - 1 - attention_mask.flip(1).argmax(1)]
    raise ValueError(f'unknown pooling {mode!r}')
```

每个池化后的向量随后被缩放到单位长度，使得两个向量的点积就是它们夹角的余弦。没有这一步，一个向量碰巧很长的段落会对每个问题都排得很高。`embed_texts` 按相近长度分批编码文本，并按输入次序返回向量。长于 `max_len` 个词元的文本会被截断，函数会打印截了多少：答案落在截断之后的段落再也找不到，而后面没有任何东西会注意到。

```{.python .input #text-embeddings-embed-def}
%%tab pytorch
#@save
def embed_texts(model, tokenizer, texts, pooling='mean', batch_size=64,
                max_len=512, normalize=True, prefix='', padding_side=None,
                device=None):
    """Vectors (N, m), float32 on the CPU, of prefix + text for each text:
    pooled last hidden states of an encoder, unit length if normalize.
    Batches hold texts of similar length; the output is in input order."""
    device = device or next(model.parameters()).device
    side = padding_side or tokenizer.padding_side
    pad = tokenizer.pad_token_id
    ids = tokenizer([prefix + t for t in texts], truncation=True,
                    max_length=max_len)['input_ids']
    full = tokenizer([prefix + t for t in texts])['input_ids']
    n_cut = sum(len(a) < len(b) for a, b in zip(ids, full))
    if n_cut:
        print(f'{n_cut} of {len(texts)} texts truncated to {max_len} tokens')
    order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
    out = torch.empty(len(ids), model.config.hidden_size)
    for j in range(0, len(order), batch_size):
        rows = [ids[i] for i in order[j:j + batch_size]]
        T = max(len(r) for r in rows)
        fill = lambda r, v: ([v] * (T - len(r)) + r if side == 'left'
                             else r + [v] * (T - len(r)))
        X = torch.tensor([fill(r, pad) for r in rows], device=device)
        mask = torch.tensor([fill([1] * len(r), 0) for r in rows],
                            device=device)
        with torch.inference_mode():
            h = model(input_ids=X, attention_mask=mask).last_hidden_state
            z = d2l.pool_hidden(h.float(), mask, pooling)
            if normalize:
                z = F.normalize(z, dim=-1)
        out[order[j:j + batch_size]] = z.cpu()
    return out
```

### 书上的原始向量（Raw Vectors on the Book）

我们的集合就是本书本身，去掉语言模型部分，沿节边界切成至多 512 个 Qwen3 分词器词元的段落。:numref:`sec_lm_retrieval` 描述这种切法，并构建词计数排序器 BM25，它充当我们的下限。问题来自本书的问题集，它像任何基准一样按文档分成训练、开发和测试，也持有书无法回答的问题。我们使用可回答的开发问题。起草并核对它们的是语言模型，不是人（:numref:`sec_lm_rag` 说明如何做），并且每个问题都从一段文本起草，即它的*金标准片段*（gold span）。若金标准片段至少有一半落在一个段落里，或该段落至少有一半落在金标准片段里，该段落就算对该问题*相关*（relevant）；另一段被判定为回答该问题的片段以同样方式计数。关于同一文档的问题并不独立，因此我们的区间重采样文档，与 :numref:`sec_lm_eval_suites` 一样。

我们的主要度量是*召回率@k*（Recall@k）。若至少有一个相关段落出现在最先检索到的 $k$ 个之中，该问题得 1，否则得 0，因此对问题的平均就是答案到达前 $k$ 名读者的问题份额。另两个度量看次序。*MRR@10* 用其第一个相关段落排名的倒数给问题打分，若前十名里没有则为 0。*nDCG@10* 让排名 $r$ 的相关段落计 $1/\log_2(r + 1)$。它把前十个排名上的和除以最佳可能次序下的值，因此当相关段落排在最前时它为 1。取一个唯一相关段落排在第三的问题：它得 Recall@1 $= 0$，Recall@10 $= 1$，MRR@10 $= 1/3$，nDCG@10 $= 1/\log_2 4 = 0.5$。Recall@10 问答案是否到来，另外两个问它是否来得早。一旦读结果的人在前几名之后就停下，这就要紧。

```{.python .input #text-embeddings-metrics-def}
%%tab pytorch
#@save
def retrieval_metrics(ranked_ids, gold_ids, ks=(1, 5, 10, 100)):
    """Per-query metrics of ranked lists against gold sets (binary
    relevance): recall@k is 1 if a relevant id is among the first k (the
    question is answerable from what was retrieved), mrr@10 the reciprocal
    rank of the first relevant id within 10, ndcg@10 the discounted gain
    over the ideal ordering. NaN for a query with an empty gold set."""
    out = {f'recall@{k}': [] for k in ks} | {'mrr@10': [], 'ndcg@10': []}
    for ranked, gold in zip(ranked_ids, gold_ids):
        gold = set(gold)
        if not gold:
            for v in out.values():
                v.append(np.nan)
            continue
        rel = np.array([i in gold for i in ranked], dtype=float)
        for k in ks:
            out[f'recall@{k}'].append(float(rel[:k].any()))
        hits = np.flatnonzero(rel[:10])
        out['mrr@10'].append(1 / (hits[0] + 1) if len(hits) else 0.0)
        disc = 1 / np.log2(np.arange(2, 12))
        idcg = disc[:min(len(gold), 10)].sum()
        out['ndcg@10'].append((rel[:10] * disc[:len(rel[:10])]).sum() / idcg)
    return {k: np.array(v) for k, v in out.items()}
```

下一个单元加载语料库和问题，并用 BM25 给段落排序。BM25 在每个段落里数问题的词，把罕见词的权重抬高，并且不涉及训练。

```{.python .input #text-embeddings-book}
%%tab pytorch
FULL = d2l.book_corpus('sections')
CORPUS = d2l.BookCorpus(FULL.manifest, FULL.docs.values(), [
    c for c in FULL.chunks if FULL.split_of(c['doc_id']) == 'dev'],
                        FULL.tag) if SMALL else FULL
CHUNKS = CORPUS.texts('dense')
ITEMS = d2l.book_qa('dev', answerable=True)
QUESTIONS = [q['question'] for q in ITEMS]
GOLD = [d2l.gold_chunk_ids(q, CORPUS) for q in ITEMS]
CLUSTER = [q['gold_spans'][0]['doc_id'] for q in ITEMS]  # one per document
RANKED = {'BM25': [[h.chunk_id for h in hits] for hits in d2l.BookRetriever(
    CORPUS, dense=None).search_batch(QUESTIONS, k=10)]}
METRICS = {'BM25': d2l.retrieval_metrics(RANKED['BM25'], GOLD, ks=(1, 5, 10))}

def ci(x):
    """Mean of per-question scores with its document-clustered interval."""
    b = d2l.bootstrap_ci(x, cluster=CLUSTER)
    return f'{b.mean:.3f} [{b.ci[0]:.3f}, {b.ci[1]:.3f}]'

print(f'{len(CORPUS):,} chunks of {len({c["doc_id"] for c in CORPUS.chunks})}'
      f' documents; {len(ITEMS)} questions from {len(set(CLUSTER))} '
      f'documents, {np.mean([len(g) for g in GOLD]):.2f} relevant chunks each')
print(f'BM25: Recall@10 {ci(METRICS["BM25"]["recall@10"])}, '
      f'nDCG@10 {ci(METRICS["BM25"]["ndcg@10"])}')
if SMALL:
    print('CPU path: the chunks of the dev documents only, an easier problem; '
          'the numbers in the text come from the GPU run over all chunks')
```

书有 5,324 个段落，220 个问题问到其中 32 份文档。BM25 对 96% 的问题在前十名里找到一个相关段落。这个下限很高，原因更多在我们的问题，而不是在 BM25。语言模型在阅读回答它的段落时起草每个问题，并借用了段落的罕见词：`load_array`、“unified memory”。BM25 奖励的正是这类词。从未见过该段落的用户往往用别的话来问，会给 BM25 更少可抓住的东西。这为本章其余部分定下尺度：在这些问题上，任何方法在数词之上都几乎没有空间，而一种在这里毫无增益的技术，可能只是无处可去。

现在看原始编码器，用 CLS 池化和均值池化。每个问题与余弦最高的十个段落匹配。对前三个问题，我们打印最佳段落和相关段落的标题；第二个是我们的 `load_array` 问题。

```{.python .input #text-embeddings-opening}
%%tab pytorch
encoder, enc_tok = d2l.load_encoder(ENC, dtype=DTYPE)

def top10(S, keep=None):
    """Ids of the ten best chunks per row of the scores S (queries, chunks),
    among the chunks keep marks if given."""
    S = S if keep is None else S.masked_fill(~keep, -torch.inf)
    return [[CORPUS.ids[i] for i in row]
            for row in S.topk(10).indices.tolist()]

RAW = {}  # pooling: unit vectors of the questions and of the chunks
for pooling in ('cls', 'mean'):
    RAW[pooling] = (
        d2l.embed_texts(encoder, enc_tok, QUESTIONS, pooling,
                        max_len=MAX_LEN['query']),
        d2l.embed_texts(encoder, enc_tok, CHUNKS, pooling, batch_size=16,
                        max_len=MAX_LEN['chunk']))
mu = RAW['mean'][1].mean(0)  # the mean chunk vector, removed from both sides
RAW['centered'] = tuple(F.normalize(Z - mu, dim=-1) for Z in RAW['mean'])
ROWS = dict(zip(('raw CLS', 'raw mean', 'raw centered mean'), RAW.values()))
for name, (Q, X) in ROWS.items():
    RANKED[name] = top10(Q @ X.T)
    METRICS[name] = d2l.retrieval_metrics(RANKED[name], GOLD, ks=(1, 5, 10))
print(f'Recall@10: raw mean {ci(METRICS["raw mean"]["recall@10"])}, '
      f'BM25 {ci(METRICS["BM25"]["recall@10"])}')
top1 = lambda name: len({r[0] for r in RANKED[name]})  # distinct passages
print(f'distinct passages at rank 1 for the {len(QUESTIONS)} questions: '
      f'raw mean {top1("raw mean")}, BM25 {top1("BM25")}')
for i in range(3):  # the first three questions, top 1 against gold
    d2l.print_wrapped(f'\n{QUESTIONS[i]}\n  top 1: '
          f'{CORPUS.header(CORPUS[RANKED["raw mean"][i][0]])}\n  gold:  '
          f'{CORPUS.header(CORPUS[min(GOLD[i])])}', width=96)
del encoder
d2l.lm_free()
```

因此开篇那一猜的答案是 6%：均值池化对 6% 的问题把一个相关段落放进前十，对照 BM25 的 96%。作为尺度，随机抽出的十个段落大约会对 $10 \times 1.35 / 5{,}324 \approx 0.25\%$ 的问题包含一个相关段落。平均大约比偶然好 25 倍，仍然几乎没有用处。我们的 `load_array` 问题落在书的实用函数页上，比回答它的训练实用函数段落高一个标题。关于饱和注意力的问题落在注意力章的引言，而不是关于得分方差和 $1/\sqrt{d}$ 因子的小节。关于统一内存机器的问题，由工具章回答，落在一节关于注意力的开头。三个最高段落都打开一页或一节，而这三者并非例外。BM25 把 220 个问题送到 210 个不同的第一段落；平均向量只把它们送到 73 个，因此少数宽泛段落收集了许多几乎没有共同点的问题的第一名。最好时，向量大致知道一段文本住在书的哪里；最坏时，如统一内存那个问题，连这一点也不知道。它们对文本说了什么所知甚少。没有任何段落达到我们编码段落时的 1,024 个 ModernBERT 词元上限（模型接受 8,192），因此截断不是原因。

### 各向异性（Anisotropy）

第一条线索是原始向量彼此有多相似。把不同文本的向量之间的平均余弦称为一组向量的*各向异性*（anisotropy）：当它们的方向没有偏好时接近 0，当全部指向同一方向时为 1。对单位向量 $\mathbf{z}_1, \ldots, \mathbf{z}_n$，展开它们之和的平方长度：

$$
\Big\|\sum_{i=1}^n \mathbf{z}_i\Big\|^2 = \sum_{i=1}^n \|\mathbf{z}_i\|^2 + \sum_{i \neq j} \mathbf{z}_i^\top \mathbf{z}_j = n + n(n-1)\,\bar c,
$$

其中 $\bar c$ 是 $n(n-1)$ 个有序对上的平均余弦。解出 $\bar c$，并以 $\bar{\mathbf{z}}$ 为平均向量，

$$
\bar c = \frac{n \|\bar{\mathbf{z}}\|^2 - 1}{n - 1} \approx \|\bar{\mathbf{z}}\|^2.
$$
:eqlabel:`eq_lm_anisotropy`

因此平均余弦就是平均向量的平方长度，差一个 $1/n$ 阶的项。指向许多方向的向量在其平均里抵消；共享一个方向的向量，其平均几乎与它们每一个一样长。若向量确实共享一个方向，就有一个显而易见的修补：在归一化之前，从问题和段落里同样减去平均段落向量。开篇单元已经算出这个*中心化*（centered）变体，以便我们能与其他变体一起测量它。下一个单元还定义 `align_uniform`，用于我们在 :numref:`subsec_lm_emb_align_uniform` 遇到的两个量。

```{.python .input #text-embeddings-geometry-def}
%%tab pytorch
#@save
def anisotropy(Z, n_pairs=200_000, seed=0):
    """Mean cosine similarity between distinct rows of Z, over n_pairs
    random pairs, or over all pairs if n_pairs is None or covers them."""
    Z = F.normalize(torch.as_tensor(Z, dtype=torch.float64), dim=-1)
    n = len(Z)
    if n_pairs is None or n_pairs >= n * (n - 1) // 2:
        G = Z @ Z.T
        return float((G.sum() - G.diagonal().sum()) / (n * (n - 1)))
    rng = np.random.default_rng(seed)
    i, j = rng.integers(n, size=n_pairs), rng.integers(n - 1, size=n_pairs)
    j = j + (j >= i)  # a partner other than i, uniformly
    return float((Z[i] * Z[j]).sum(-1).mean())

#@save
def align_uniform(Zx, Zy, t=2.0, Zu=None):
    """Wang and Isola's alignment, the mean squared distance between the
    unit vectors of positive pairs (rows of Zx and Zy), and uniformity,
    the log of the mean of exp(-t ||z - z'||^2) over the distinct pairs
    of the rows of Zu, or of all rows of Zx and Zy if Zu is None."""
    Zx, Zy = (F.normalize(torch.as_tensor(Z, dtype=torch.float64), dim=-1)
              for Z in (Zx, Zy))
    Zu = (torch.cat([Zx, Zy]) if Zu is None else F.normalize(
        torch.as_tensor(Zu, dtype=torch.float64), dim=-1))
    sq = torch.pdist(Zu) ** 2
    uniformity = torch.logsumexp(-t * sq, 0) - math.log(len(sq))
    return float(((Zx - Zy) ** 2).sum(-1).mean()), float(uniformity)
```

我们在 2,000 个随机段落上，对 CLS 池化、均值池化和中心化均值池化测量各向异性，并在 float64 下核对 :eqref:`eq_lm_anisotropy`。

```{.python .input #text-embeddings-anisotropy}
%%tab pytorch
SAMPLE = np.random.default_rng(0).choice(len(CORPUS), min(2000, len(CORPUS)),
                                         replace=False)
print(pd.DataFrame([dict(pooling=name, anisotropy=d2l.anisotropy(X[SAMPLE]),
                         recall_10=METRICS[name]['recall@10'].mean(),
                         ndcg_10=METRICS[name]['ndcg@10'].mean())
                    for name, (Q, X) in ROWS.items()]).round(3).to_string(
                        index=False))
Z = F.normalize(ROWS['raw mean'][1][SAMPLE].double(), dim=-1)  # in float64
n = len(Z)
exact = d2l.anisotropy(Z, n_pairs=None)  # every pair
identity = ((Z.sum(0) ** 2).sum() - n) / (n * (n - 1))
print(f'mean cosine over all {n * (n - 1) // 2:,} pairs {exact:.6f}, from '
      f'the sum of the vectors {identity:.6f}\n  squared length of the mean '
      f'vector {(Z.mean(0) ** 2).sum():.6f}')
assert abs(exact - identity) < 1e-9
```

这张表先了结 CLS 池化：220 个问题里没有一个找到相关段落，不比偶然更好。掩码词元损失只给它隐藏的位置打分，而 :numref:`sec_lm_bert` 的破坏规则从不隐藏 `[CLS]` 这样的特殊词元。ModernBERT 也没有句子对任务。它的预训练里没有任何东西曾要求第一个位置的最终向量去描述文本。

均值池化失败的原因不那么显而易见。原始段落向量共享一个方向：两个无关段落之间的平均余弦，CLS 池化为 0.95，均值池化为 0.94（公式把它再现到六位数字）。因此平均向量的长度约为 $\sqrt{0.94} \approx 0.97$，每个段落向量都落在它周围一个狭窄的锥里。:citet:`Ethayarajh.2019` 在 BERT 和 GPT-2 上层的词元向量里发现了类似的锥，而 :citet:`Li.Zhou.He.ea.2020` 把它的形状追溯到词频：在原始空间里，一段文本的词有多常见，比文本的意思更能移动它的向量。这么窄的锥是对失败的一种诱人解释。中心化把它放到检验之下。

中心化去掉了锥：各向异性降到 0.001，而 Recall@10 仍停在 0.05。因此共享方向并不是伤害检索的东西，无论它看起来多么醒目。中心化之后剩下的，仍是被训练来预测隐藏词元的词元状态的平均，而开篇已经展示这样一种平均知道什么：大致一段文本住在书的哪里。预训练里没有任何东西要求一个问题靠近回答它的段落。那种关系必须被教出来，用属于一起的文本对。共享方向还会回来，作为训练必须缩小的东西。

## 对比训练（Contrastive Training）
:label:`subsec_lm_emb_contrastive`

假定我们有属于一起的文本对，一个问题和回答它的段落。那么一个问题的向量应当离它自己的段落比离任何其他段落更近。取一批 $B$ 个对，把问题编码为单位向量 $\mathbf{q}_1, \ldots, \mathbf{q}_B$，把段落编码为单位向量 $\mathbf{d}_1, \ldots, \mathbf{d}_B$，其中 $\mathbf{d}_i$ 是问题 $i$ 的段落，并用余弦 $c_{ij} = \mathbf{q}_i^\top \mathbf{d}_j$ 给每个问题对照每个段落打分。对 $B$ 个段落的 softmax 被要求指向正确的那一个：

$$
\ell = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{\exp(c_{ii}/\tau)}{\sum_{j=1}^{B} \exp(c_{ij}/\tau)}.
$$
:eqlabel:`eq_lm_infonce`

这个损失里没有新东西：它是一个交叉熵，其类别是该批的段落。另外 $B - 1$ 个段落是问题 $i$ 的*负例*（negatives），并且它们不花钱：它们的向量本来就会为它们自己的问题算出来。*温度*（temperature）$\tau$ 去除余弦；在 $\tau = 0.05$ 时，0.1 的余弦差变成 2 的 logit 差。

这个损失是 InfoNCE :cite:`Oord.Li.Vinyals.2018`。数学附录证明它从下方界住问题与段落之间的互信息（mutual information）$I$，$I \geq \log B - \ell$，这个界从不超过 $\log B$（:numref:`sec_mdl-infonce`）。有 64 个候选时，无论模型多好，损失最多只能认证 $\log 64 \approx 4.16$ 纳特；更大的批量抬高天花板。

```{.python .input #text-embeddings-infonce-def}
%%tab pytorch
#@save
def info_nce_loss(q, d, tau=0.05, hard_neg=None, symmetric=False):
    """InfoNCE with in-batch negatives for unit vectors q, d (B, m), row i
    of d the positive passage of query i: the cross-entropy of the scores
    q_i . d_j / tau over all d_j, and over all hard_neg_j too if given.
    symmetric averages in the passage-to-query direction (each d_i
    against all q_j). Returns the loss and the share of queries whose
    positive scores highest."""
    S = q @ (d if hard_neg is None else torch.cat([d, hard_neg])).T / tau
    labels = torch.arange(len(q), device=q.device)
    loss = F.cross_entropy(S, labels)
    if symmetric:
        loss = (loss + F.cross_entropy(S[:, :len(q)].T, labels)) / 2
    return loss, (S.argmax(1) == labels).float().mean()
```

损失作用在哪些负例上？把 $p_{ij}$ 写成问题 $i$ 对段落 $j$ 的 softmax 权重，把 $\delta_{ij}$ 写成 $i = j$ 时为 1、否则为 0。对 :eqref:`eq_lm_infonce` 关于一个余弦求导得到

$$
\frac{\partial \ell}{\partial c_{ij}} = \frac{p_{ij} - \delta_{ij}}{\tau B}, \qquad p_{ij} = \frac{\exp(c_{ij}/\tau)}{\sum_{k=1}^{B} \exp(c_{ik}/\tau)},
$$
:eqlabel:`eq_lm_infonce_grad`

即每个交叉熵的 softmax 减目标，再乘以 $1/(\tau B)$。一步以权重 $1 - p_{ii}$ 抬高 $c_{ii}$，并以权重 $p_{ij}$ 压低每个 $c_{ij}$；一行的权重加起来为一，因此对负例的推加起来等于对正例的拉。这种推远非均匀：余弦相差 $\Delta$ 的两个负例，收到的权重之比为 $e^{\Delta/\tau}$。该单元对照自动微分核对梯度，并打印那个比值。

```{.python .input #text-embeddings-infonce-grad}
%%tab pytorch
gen = torch.Generator().manual_seed(0)
q, d = (F.normalize(torch.randn(32, 16, generator=gen, dtype=torch.float64),
                    dim=-1).requires_grad_() for _ in range(2))
loss, _ = d2l.info_nce_loss(q, d, TAU)
loss.backward()
P = torch.softmax(q @ d.T / TAU, dim=1).detach()
G = (P - torch.eye(len(q), dtype=P.dtype)) / (TAU * len(q))  # dL/dc_ij
err = max((q.grad - G @ d.detach()).abs().max().item(),
          (d.grad - G.T @ q.detach()).abs().max().item())
pull_push = (G.sum(1)).abs().max().item()  # 1 - p_ii = sum_{j != i} p_ij
print(f'largest gradient error {err:.1e}; largest |pull - push| per query '
      f'{pull_push:.1e}')
assert err < 1e-10 and pull_push < 1e-12
print(pd.DataFrame({'score gap': [0.1, 0.3], f'weight ratio at tau={TAU}':
                    np.exp(np.array([0.1, 0.3]) / TAU)}).round(1))
```

自动微分与公式相符到 $10^{-16}$。在 $\tau = 0.05$ 时，一个比另一个更靠近问题 0.1 的负例收到 7.4 倍的推，更靠近 0.3 的收到 403 倍。低温度几乎把全部梯度放在看起来最像答案的少数负例上，即*难负例*（hard negatives）。当它们是真正的负例时这有帮助，当它们不是时这有害。同样的权重说明一批何时停止教学：一旦正确段落几乎拿走全部 softmax，$1 - p_{ii}$ 和每个 $p_{ij}$ 都接近零，随机负例几乎不再贡献什么。

### 对齐与均匀性（Alignment and Uniformity）
:label:`subsec_lm_emb_align_uniform`

损失要的是怎样一种向量排布？梯度一次一批地回答这个问题，这对图画来说太局部。:citet:`Wang.Isola.2020` 通过让批量增长，对全部数据回答了它。这是本节最难的一步，而我们后来关于已训练嵌入器几何所测量的一切都回指它。从一个问题的损失里减去 $\log B$，并把 $B$ 移进对数：

$$
\ell_i - \log B = -\frac{c_{ii}}{\tau} + \log \frac{1}{B} \sum_{j=1}^{B} e^{c_{ij}/\tau}.
$$

随着 $B$ 增长，段落从数据中抽出，平均趋向 $\mathbb{E}_{\mathbf{d}}\, e^{\mathbf{q}_i^\top \mathbf{d}/\tau}$；正例是 $B$ 中的一项，它的份额消失。对单位向量，$\mathbf{q}^\top \mathbf{d} = 1 - \tfrac{1}{2}\|\mathbf{q} - \mathbf{d}\|^2$。把这一点代入两项，常数 $-1/\tau$ 和 $+1/\tau$ 抵消，再对问题平均得到

$$
\lim_{B \to \infty} \big(\ell - \log B\big) = \frac{1}{2\tau}\, \mathbb{E}\big[\|\mathbf{q} - \mathbf{d}^+\|^2\big] + \mathbb{E}_{\mathbf{q}} \Big[\log \mathbb{E}_{\mathbf{d}}\, e^{-\|\mathbf{q} - \mathbf{d}\|^2/(2\tau)}\Big],
$$
:eqlabel:`eq_lm_align_uniform`

其中 $\mathbf{d}^+$ 是问题 $\mathbf{q}$ 的段落。第一项，*对齐*（alignment），是正例对内部的均方距离。第二项，*均匀性*（uniformity），是对全部段落平均的一个高斯核的对数，当段落与每个问题都保持距离时它很小。在大批量极限里，损失只剩这两项：一项把对拉到一起，另一项把所有向量推开。

损失的均匀性项比较问题与段落。要只按段落比较嵌入器，Wang 和 Isola 在两个独立段落 $\mathbf{z}$ 和 $\mathbf{z}'$ 上测量同一个核，

$$
\mathcal{U}_t = \log \mathbb{E}\, e^{-t\|\mathbf{z} - \mathbf{z}'\|^2},
$$

它也随向量散开而下降。损失自己的核有 $t = 1/(2\tau) = 10$；我们用他们的 $t = 2$，以便我们的数字能与他们的比较。`align_uniform` 在不同段落对上计算对齐和 $\mathcal{U}_2$。

让我们从展示两项之间张力的最小情形开始。把四个单位向量放在圆上，点 1 和 2 构成一个正例对，点 3 和 4 构成另一个。每个点充当一个问题，其段落是它的搭档，因此该批有四行，并且每个问题也在段落里遇见自己，作为其搭档的段落。一个正方形，点在 0°、90°、180° 和 270°，把它们散得尽可能远，但把每个点放在离其搭档四分之一圈处。把四个都坍缩到一个点上，使它们完美对齐。第三种配置把每一对放在一个点上，并把两个点放在相对两侧。InfoNCE 偏好哪一种？这四个点就是全部数据，因此这一批在没有近似的情况下计算 :eqref:`eq_lm_align_uniform` 的右边。

```{.python .input #text-embeddings-uniformity}
%%tab pytorch
rows = []
for name, deg in {'square': (0, 90, 180, 270),
                  'two coincident pairs': (0, 0, 180, 180),
                  'all coincident': (0, 0, 0, 0)}.items():
    rad = np.radians(deg)
    Z = torch.tensor(np.stack([np.cos(rad), np.sin(rad)], 1))
    align, unif = d2l.align_uniform(Z[[0, 2]], Z[[1, 3]])
    row = dict(configuration=name, alignment=align, uniformity=unif)
    for tau in (0.05, 0.5):  # every point a query; its partner the positive
        loss, _ = d2l.info_nce_loss(Z, Z[[1, 0, 3, 2]], tau)
        row[f'tau {tau}'] = loss.item() - math.log(4)
    rows.append(row)
print('InfoNCE - log 4 in the last two columns, at two temperatures')
print(pd.DataFrame(rows).round(3).to_string(index=False))
```

正方形有最好的均匀性，$\mathcal{U}_2 = -4.4$，以及最差的对齐，2.0，而 InfoNCE 重重惩罚它。每个问题在余弦 1 处找到自己作为负例，并在余弦 0 处找到搭档。在 $\tau = 0.05$ 时那是 20 的 logit 间隙，以及比 $\log 4$ 高 18.6 纳特的损失。坍缩给出完美对齐，以及一次盲目猜测的损失，$\log 4$。相对两侧上两对重合的配置在两个温度下都赢。每个问题于是在自己的点上找到两个段落，它的搭档和它自己，因此 softmax 至多能在它们之间均匀分开：损失约为 $\log 2$，比 $\log 4$ 低 $\log 2$。温度设定一种坏排布要花多少纳特：在 $\tau = 0.5$ 时，正方形花 0.87 纳特而不是 18.6。

坍缩是各向异性的极端，而损失拒绝它。更一般地，一个共享方向给均匀性能下降多远设了上限，而证明只要一行。

**命题。** *对从同一分布抽出的单位向量，各向异性为 $a$（两次独立抽取之间的平均余弦），对每个 $t > 0$，均匀性 $\mathcal{U}_t$ 至少为 $-2t(1 - a)$。*

**证明。** 对数是凹的，因此由 Jensen 不等式，$\log \mathbb{E}\, e^{X} \geq \mathbb{E}\, X$。取 $X = -t\|\mathbf{z} - \mathbf{z}'\|^2 = -t(2 - 2\mathbf{z}^\top \mathbf{z}')$，其期望是 $-2t(1 - a)$。$\blacksquare$

均匀性 $\mathcal{U}_t$ 从不超过 0，即它的最差值，而当 $a$ 接近 1 时它也不能远低于 0。同样的论证适用于 :eqref:`eq_lm_align_uniform` 的那一项，用问题与段落之间的平均余弦代替 $a$。降低该项的训练必须降低那个平均余弦，而由于对齐把每个问题保持在其段落附近，这意味着缩短平均向量：对比训练降低各向异性，因为它否则做不成自己的工作。逆命题不成立，正如中心化所显示的；那正是对齐项的用处。

### 在问答对上训练（Training on Question-Answer Pairs）
:label:`subsec_lm_emb_train`

书的问题是我们用来测试的，因此我们在别处的对上训练并测量迁移。`train_embedder` 在问答段落对的批量上，用均值池化向量最小化 :eqref:`eq_lm_infonce`。问题得到前缀 `query: `，段落得到 `passage: `，这是 E5 嵌入器的约定 :cite:`Wang.Yang.Huang.ea.2022`，它让一个编码器能区别对待两侧。带预热和线性衰减的 AdamW、范数 1 处的裁剪以及 bf16 补全这份配方。这些都不是嵌入器特有的，细节可以从代码里读出。

重复是例外，并且需要小心。若一批里两个对共享一个段落，那个段落是一个问题的正例，又是另一个问题的负例，损失就会把第二个问题推离它自己的答案。这样一个段落是*假负例*（false negative）。`no_duplicate_batches` 在训练对内部防止它们：一个会重复批里已有问题或段落的对，等到后面的批。

```{.python .input #text-embeddings-train-def}
%%tab pytorch
#@save
def no_duplicate_batches(queries, passages, batch_size, seed=0,
                         negatives=None):
    """Batches of indices into the pairs (queries[i], passages[i]), in a
    seeded random order, none holding a query text twice or a passage text
    twice (with negatives[i], an extra passage per pair, counted among the
    passages): a duplicate would be a negative of its own query. A pair
    that would repeat a text waits for a later batch."""
    pending = collections.deque(
        np.random.default_rng(seed).permutation(len(queries)).tolist())
    batches = []
    while pending:
        batch, seen, waiting = [], set(), []
        while pending and len(batch) < batch_size:
            i = pending.popleft()
            texts = {('q', queries[i]), ('p', passages[i])}
            if negatives is not None:
                texts.add(('p', negatives[i]))
            if texts & seen:
                waiting.append(i)
            else:
                batch.append(i)
                seen |= texts
        pending.extendleft(reversed(waiting))
        batches.append(batch)
    return batches

#@save
def train_embedder(model, tokenizer, pairs, *, pooling='mean', tau=0.05,
                   batch_size=64, lr=3e-5, steps=None, epochs=1,
                   hard_negs=None, mrl_dims=None, q_prefix='query: ',
                   d_prefix='passage: ', max_len_q=48, max_len_d=160,
                   seed=0):
    """Train an encoder in place on (query, passage) pairs: InfoNCE with
    in-batch negatives at temperature tau, plus hard_negs[i] as one more
    candidate per pair if given; with mrl_dims, the mean of the losses on
    the leading mrl_dims coordinates (Matryoshka). Batches from
    no_duplicate_batches; AdamW (weight decay 0.01 on matrices), linear
    warmup over the first 10% of the steps then linear decay, gradients
    clipped to norm 1, bf16 autocast on a GPU. Returns the loss per step,
    the steps, the training seconds and the peak GPU memory in GiB."""
    device = next(model.parameters()).device
    cuda = device.type == 'cuda'
    qs, ds = [q for q, _ in pairs], [d for _, d in pairs]
    plan = [b for e in range(epochs) for b in d2l.no_duplicate_batches(
        qs, ds, batch_size, seed + e, hard_negs)]
    steps = steps or len(plan)

    def embed(texts, prefix, max_len):  # pooled, not yet unit length
        ids = tokenizer([prefix + t for t in texts], truncation=True,
                        max_length=max_len)['input_ids']
        T = max(map(len, ids))
        X = torch.tensor([r + [tokenizer.pad_token_id] * (T - len(r))
                          for r in ids], device=device)
        M = torch.tensor([[1] * len(r) + [0] * (T - len(r)) for r in ids],
                         device=device)
        with torch.autocast(device.type, torch.bfloat16, enabled=cuda):
            h = model(input_ids=X, attention_mask=M).last_hidden_state
        return d2l.pool_hidden(h.float(), M, pooling)

    def loss_fn(b):
        q, d = embed([qs[i] for i in b], q_prefix, max_len_q), embed(
            [ds[i] for i in b], d_prefix, max_len_d)
        h = (None if hard_negs is None else
             embed([hard_negs[i] for i in b], d_prefix, max_len_d))
        cut = lambda Z, k: None if Z is None else F.normalize(Z[:, :k], dim=-1)
        dims = mrl_dims or (q.shape[1],)
        return sum(d2l.info_nce_loss(cut(q, k), cut(d, k), tau, cut(h, k))[0]
                   for k in dims) / len(dims)

    model.train()
    torch.manual_seed(seed)
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {'params': [p for p in params if p.ndim >= 2], 'weight_decay': 0.01},
        {'params': [p for p in params if p.ndim < 2], 'weight_decay': 0.0}],
        lr=lr)
    n_warm = max(1, round(0.1 * steps))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (
        (s + 1) / n_warm if s < n_warm else
        max(0.0, (steps - s) / max(1, steps - n_warm))))
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0, losses = time.perf_counter(), []
    for s in range(steps):
        loss = loss_fn(plan[s % len(plan)])
        loss.backward()
        nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        losses.append(loss.detach())
    if cuda:
        torch.cuda.synchronize(device)
    model.eval()
    return dict(loss=torch.stack(losses).tolist(), steps=steps,
                seconds=time.perf_counter() - t0,
                peak_gib=(torch.cuda.max_memory_allocated(device) / 2**30
                          if cuda else float('nan')))
```

这些对来自 Natural Questions :cite:`Kwiatkowski.Palomaki.Redfield.ea.2019`：人们键入搜索引擎的问题，每个配一段回答它的维基百科段落。我们在由一次带种子的排列选出的 20,000 个对上训练。为选择学习率，我们留出 300 个更晚的对，其问题和段落在训练里任何地方都不出现，使得最能记住训练段落的那个速率得不到任何好处。对每个留出问题，我们给 5,000 个未见过的段落排序并打 MRR@10 分，这里它就是该问题自己段落排名的倒数。

```{.python .input #text-embeddings-nq}
%%tab pytorch
nq = pd.read_parquet(d2l.download_keyed('nq-pairs'))
perm = np.random.default_rng(0).permutation(len(nq))
TRAIN_IDX = perm[:N_PAIRS]
PAIRS = list(nq.iloc[TRAIN_IDX][['query', 'answer']].itertuples(
    index=False, name=None))
qtext, ptext = nq['query'].to_numpy(), nq['answer'].to_numpy()
seen_q, seen_p = {q for q, _ in PAIRS}, {d for _, d in PAIRS}
unseen = [i for i in perm[N_PAIRS:]  # rows sharing no text with training
          if qtext[i] not in seen_q and ptext[i] not in seen_p]
HELD = [(qtext[i], ptext[i]) for i in unseen[:N_HELD]]
CANDS = list(dict.fromkeys([d for _, d in HELD] + [  # distinct passages
    ptext[i] for i in unseen[N_HELD:]]))[:N_CAND]
shared = collections.Counter(d for _, d in PAIRS)
print(f'{len(nq):,} pairs, {nq.answer.nunique():,} distinct passages\n'
      f'training on {len(PAIRS):,} pairs with {len(shared):,} distinct '
      f'passages ({sum(n for n in shared.values() if n > 1):,} pairs share '
      f'theirs)\n{len(HELD)} unseen pairs held out for the learning rate, '
      f'ranked among {len(CANDS):,} unseen passages')
```

在 20,000 个训练对里，3,236 个与另一个对共享段落，即采样器保持分开的那些重复。下一个单元持有编码、排序、打分、挖掘和检查点的辅助函数。

```{.python .input #text-embeddings-run-defs}
%%tab pytorch
DEV = torch.tensor([CORPUS.split_of(c['doc_id']) == 'dev'
                    for c in CORPUS.chunks])
FULL_INDEX = {c: i for i, c in enumerate(FULL.ids)}

def fresh():
    """The raw encoder in fp32, to train (with bf16 autocast)."""
    return d2l.load_encoder(ENC, dtype=torch.float32)[0]

def encode(model, texts, kind, prefix=''):
    return d2l.embed_texts(model, enc_tok, texts, 'mean', max_len=MAX_LEN[
        kind], prefix=prefix, batch_size=16 if kind == 'chunk' else 64)

def book_rankings(model):
    """The top 10 per dev question over the corpus and over the dev
    documents only, as indices into the full corpus."""
    S = encode(model, QUESTIONS, 'query', PREFIX['query']) @ encode(
        model, CHUNKS, 'chunk', PREFIX['passage']).T
    return {name: [[FULL_INDEX[c] for c in row] for row in top10(S, keep)]
            for name, keep in (('top10', None), ('top10_dev', DEV))}

def stored(run):
    """A stored run's top 10 over this build's corpus, as chunk ids."""
    return [[FULL.ids[i] for i in row]
            for row in run['top10_dev' if SMALL else 'top10']]

def nq_rr(model):
    """Reciprocal rank (0 beyond 10) of each held-out question's passage
    among the unseen candidate passages."""
    S = encode(model, [q for q, _ in HELD], 'nq_query', PREFIX['query']) @ \
        encode(model, CANDS, 'nq_passage', PREFIX['passage']).T
    gold = [[CANDS.index(d)] for _, d in HELD]
    return d2l.retrieval_metrics(S.topk(10).indices.tolist(), gold, ks=(
        10,))['mrr@10']

def mine(model, depth=50):
    """The distinct training passages and, per training question, the
    depth passages the model ranks highest, its own text left out."""
    texts = sorted({d for _, d in PAIRS})
    where = {t: i for i, t in enumerate(texts)}
    own = torch.tensor([where[d] for _, d in PAIRS])
    Q = encode(model, [q for q, _ in PAIRS], 'nq_query', PREFIX['query'])
    D = encode(model, texts, 'nq_passage', PREFIX['passage'])
    ranks = []
    for i in range(0, len(Q), 1024):
        S = Q[i:i + 1024] @ D.T
        S[torch.arange(len(S)), own[i:i + 1024]] = -torch.inf
        ranks.append(S.topk(depth).indices)
    return texts, torch.cat(ranks).numpy()

def write_json(obj):
    def write(path):
        with open(path, 'w') as f:
            json.dump(obj, f)
    return write

BASE = dict(model=ENC, revision=d2l.HF_ENCODER_REVISIONS[ENC],
            pooling='mean', prefix=PREFIX)  # how a checkpoint is used

def save_ckpt(model):
    """A writer for the encoder's weights as a zip of bf16 safetensors."""
    members = {'model.safetensors': save_safetensors({
        k: v.to(torch.bfloat16).contiguous().cpu()
        for k, v in model.state_dict().items()}),
               'base.json': json.dumps(BASE).encode()}
    return lambda path: d2l.lm_write_zip(path, members)

def load_ckpt(path):
    """The raw encoder with the trained weights of a checkpoint zip."""
    model, _ = d2l.load_encoder(ENC, dtype=DTYPE)
    with zipfile.ZipFile(path) as z:
        assert json.loads(z.read('base.json')) == BASE, f'{path}: other base'
        model.load_state_dict(load_safetensors(z.read('model.safetensors')))
    return model.eval()
```

训练运行先试三个学习率，全部用种子 3，没有任何报告的模型使用它，使得报告的模型不是一次选择的赢家，并在留出对上给它们打分。然后它用种子 0、1 和 2 训练选定的速率，这显示 Recall@10 仅因训练噪声会移动多少，并保存种子 0 的模型。

```{.python .input #text-embeddings-train}
%%tab pytorch
if 'emb-train' in RERUN:
    TIC = time.perf_counter()
    OUT = dict(config=CONFIG, qids=[q['qid'] for q in ITEMS], lr_check={},
               runs={})

    def train(lr, seed=0, **kw):
        """A fresh encoder trained on PAIRS, cast to DTYPE (bf16 on a GPU:
        evaluated as the saved weights are), and its training record."""
        model = fresh()
        r = d2l.train_embedder(
            model, enc_tok, PAIRS, tau=TAU, batch_size=B, lr=lr, seed=seed,
            q_prefix=PREFIX['query'], d_prefix=PREFIX['passage'],
            max_len_q=MAX_LEN['nq_query'], max_len_d=MAX_LEN['nq_passage'],
            **kw)
        return model.to(DTYPE), dict(
            lr=lr, seed=seed, seconds=r['seconds'], peak_gib=r['peak_gib'],
            steps=r['steps'], loss=[round(v, 4) for v in r['loss']])

    for lr in LRS:  # (a) the learning rate, on held-out NQ pairs
        model, _ = train(lr, LR_SEED)  # a seed no reported model uses
        OUT['lr_check'][str(lr)] = nq_rr(model).round(4).tolist()
        del model
        d2l.lm_free()
    OUT['lr'] = max(LRS, key=lambda lr: np.mean(OUT['lr_check'][str(lr)]))
    for seed in SEEDS:  # (b) the chosen rate, three seeds: training noise
        model, info = train(OUT['lr'], seed)
        OUT['runs'][f'contrastive seed {seed}'] = info | book_rankings(model)
        if seed == SEEDS[0]:  # kept for mining, and saved
            R2 = model
            d2l.lm_save_rerun(ARTIFACTS['emb-ckpt'][1], save_ckpt(R2))
        del model
        d2l.lm_free()
```

### 难负例与假负例（Hard Negatives and False Negatives）
:label:`subsec_lm_emb_hardneg`

从维基百科随机抽出的段落很少关于某个给定问题的主题，而由 :eqref:`eq_lm_infonce_grad`，这类容易的负例几乎得不到梯度。难负例，即当前模型为一个问题排得很高、却不是它的段落的那些段落，才是梯度作用其上的那些。为何不有意提供它们？用模型自己搜索来找到它们称为*挖掘*（mining）。我们用种子 0 模型挖掘：对每个训练问题，它给不同的训练段落排序，自己的除外，并从排名 11 到 50 均匀抽出一个难负例。

为何不从顶部抽？排在第一的段落常常是一个碰巧不是带标签那个的正确答案，而对照它训练会把问题推离一个答案。我们测量这有多经常。对 500 个训练问题，我们从四个排名桶各取一个挖出的段落，并问 Qwen3-Reranker-0.6B 该段落是否回答该问题。重排序器（reranker）是 :numref:`sec_lm_bert` 意义上的交叉编码器（cross-encoder）：它把问题和段落一起读，并回答是或否。是的概率高于 0.5 就把一个段落标为大概相关。这些标签来自模型，不是来自人。

```{.python .input #text-embeddings-mine}
%%tab pytorch
if 'emb-train' in RERUN:
    texts, ranks = mine(R2)  # with the seed-0 model
    R2 = None
    d2l.lm_free()
    rng = np.random.default_rng(0)
    lo, hi = HARD_RANKS
    HARD = [texts[ranks[i, rng.integers(lo - 1, hi)]]
            for i in range(len(PAIRS))]
    reranker = d2l.load_hf(RERANKER, d2l.HF_ENCODER_REVISIONS[RERANKER],
                           dtype=DTYPE)
    OUT['audit'] = [  # P(yes) of one mined passage per bucket
        d2l.rerank_yes_no(*reranker, PAIRS[i][0], [
            texts[ranks[i, rng.integers(a - 1, b)]] for a, b in BUCKETS])
        .round(4).tolist()
        for i in rng.choice(len(PAIRS), AUDIT_N, replace=False)]
    del reranker
    d2l.lm_free()
```

在选定速率、种子 0 下接着有两个变体。一个把挖出的负例作为每个问题的又一个候选加上，使得每个问题看见 128 个段落。另一个，即 *Matryoshka* 模型，训练可缩短的向量，损失定义在 :numref:`subsec_lm_emb_compress`，并被保存。

```{.python .input #text-embeddings-train-variants}
%%tab pytorch
if 'emb-train' in RERUN:
    for name, kw in (('contrastive + hard negatives', dict(hard_negs=HARD)),
                     ('Matryoshka', dict(mrl_dims=MRL_DIMS))):  # (d), (e)
        model, info = train(OUT['lr'], **kw)
        OUT['runs'][name] = info | book_rankings(model)
        if name == 'Matryoshka':
            d2l.lm_save_rerun(ARTIFACTS['emb-ckpt-mrl'][1], save_ckpt(model))
        del model
        d2l.lm_free()
    OUT['minutes'] = (time.perf_counter() - TIC) / 60
    d2l.lm_save_rerun(ARTIFACTS['emb-train'][1], write_json(OUT))
    print(f'regenerated in {OUT["minutes"]:.1f} min; {d2l.lm_peak()}')
```

下一个单元读取训练运行所记录的东西：先是学习率核对和每次运行的摘要，然后是审计，以及对留出问题和被审计问题的区间。

```{.python .input #text-embeddings-train-read}
%%tab pytorch
EMB = read_result('emb-train')
assert EMB['qids'] == [q['qid'] for q in ITEMS], 'other dev questions'
best = np.array(EMB['lr_check'][str(EMB['lr'])])
lr_rows = []
for lr, rr in EMB['lr_check'].items():  # intervals over the 300 questions
    rr = np.array(rr)
    b, r = d2l.bootstrap_ci(rr), d2l.paired_bootstrap(best, rr)
    lr_rows.append({'lr': lr, 'MRR@10': b.mean, 'low': b.ci[0],
                    'high': b.ci[1], 'chosen minus this': r.mean,
                    'delta low': r.ci[0], 'delta high': r.ci[1]})
print(pd.DataFrame(lr_rows).round(3).to_string(index=False))
print('chosen lr:', EMB['lr'])
print(pd.DataFrame({name: dict(
    seconds=r['seconds'], peak_gib=r['peak_gib'], steps=r['steps'],
    loss_first_10=np.mean(r['loss'][:10]), loss_last_10=np.mean(r['loss'][
        -10:])) for name, r in EMB['runs'].items()}).T.round(2))
relevant = np.array(EMB['audit']) > 0.5  # (questions, buckets)
rates = [d2l.bootstrap_ci(col.astype(float)) for col in relevant.T]
print(pd.DataFrame({'mined ranks': [f'{a}-{b}' for a, b in BUCKETS],
                    'probably relevant': [b.mean for b in rates],
                    'low': [b.ci[0] for b in rates],
                    'high': [b.ci[1] for b in rates]}).round(3).to_string(
                        index=False))
print('falls from bucket to bucket:', bool(np.all(np.diff(
    relevant.mean(0)) <= 0)))
```

学习率 $10^{-4}$，我们试过的最大者，以留出对上 0.87 的 MRR@10 获胜。$3 \times 10^{-5}$ 在噪声之内接近它，而 $10^{-5}$ 没有，因此最优在网格顶部是平坦的。一轮，313 步，在一块 RTX 4090 上大约一分钟。损失从前十步的约 3.2 纳特降到后十步的 0.05。模型是在记忆吗？记忆解释不了它：每个对只见一次，而文本从不出现在训练里的留出对得 0.87。模型几乎每次都在 64 个里挑出正确段落，因此按上面的梯度权重，随机负例到一轮结束时几乎没有剩下可教的。

审计显示为何顶部排名被放过。在排名 1 到 5 的挖出段落里，重排序器称 30% 大概相关：按它的判断，那里近三分之一的“负例”是答案。份额随每个桶下降，到 10%、2% 和低于 1%，因此从排名 11 到 50 挖掘，按重排序器的标签，把假负例保持在百分之一或二。

到目前为止，没有任何模型见过关于本书的问题。已训练的编码器在那里能否检索到什么，以及挖出的负例是否有帮助，是下一部分的主题，那里二者与一个已发布嵌入器一起遇见书的问题。

## 书上已训练与已发布的嵌入器（Trained and Released Embedders on the Book）
:label:`subsec_lm_emb_llm`

我们的编码器见过 20,000 个关于维基百科的对，一次。在它遇见书的问题之前，让我们看看它将在那里面对的竞争。

### 已发布的嵌入器（Released Embedders）

已发布的嵌入器在多得多的数据上、分阶段训练。E5
:cite:`Wang.Yang.Huang.ea.2022` 先在从网上收集的弱对上训练，例如标题与其文章，再在带挖出难负例的较小带标签集上训练。Qwen3-Embedding
:cite:`Zhang.Li.Long.ea.2025` 让一个更大的 Qwen3 模型写出它的弱对，然后在带标签且过滤过的合成对上连同难负例训练，最后合并它的若干检查点。RocketQA :cite:`Qu.Ding.Liu.ea.2021`
引入了我们的审计所模仿的那一步：一个交叉编码器过滤挖出的负例，使得假负例被丢掉而不是被推开。

Qwen3-Embedding-0.6B 从一个 Qwen3 家族的预训练解码器出发，并保留其因果注意力。随之而来三条约定，而一个违背其中任何一条使用的模型会加载并运行而不抱怨。错误的池化或填充会读到错误词元的状态。指令的措辞改变查询向量编码什么，朝一个必须被测量的方向。

- **末词元池化。** 在因果注意力下，只有最后一个位置看见了整段文本。
- **左填充。** 短文本在左侧填充，使得每一行的最后一个位置持有一个真实词元。
- **查询侧的一条指令。** 一个问题以 `Instruct: {task}\nQuery:{query}` 进入。段落在没有它的情况下编码，因此一个段落索引服务于许多任务。任务是自由文本。模型卡的默认值，`Given a web search query, retrieve relevant passages that answer the query`，是本章所用的那一条。我们起初为书写的措辞，`Given a question about the book, retrieve passages that answer it`，在下面与它对照测量。

末词元池化不是走出因果注意力的唯一办法。有些配方改为去掉因果掩码，并用双向注意力微调解码器，使得每个位置看见整段文本
:cite:`BehnamGhader.Adlakha.Mosbach.ea.2024,Lee.Roy.Xu.ea.2025`；
:numref:`sec_lm_encoders_fr` 说明每种配方改了什么。

### 在书上比较（Comparison on the Book）

现在所有模型回答同样的 220 个问题。20,000 个关于维基百科的对，能把我们带到一本关于深度学习的书有多远？该单元还核对两个保存的检查点再现训练时记录的排序。

```{.python .input #text-embeddings-ladder}
%%tab pytorch
for name, key in (('contrastive seed 0', 'emb-ckpt'),
                  ('Matryoshka', 'emb-ckpt-mrl')):
    model = load_ckpt(result_path(key))
    ROWS[name] = (encode(model, QUESTIONS, 'query', PREFIX['query']),
                  encode(model, CHUNKS, 'chunk', PREFIX['passage']))
    del model
    d2l.lm_free()
emb, emb_tok = d2l.load_encoder(EMB_QWEN, dtype=DTYPE,
                                padding_side=QWEN['padding_side'])
X5 = d2l.BookRetriever(FULL, dense=EMB_QWEN).chunk_vectors().float().cpu()[
    [FULL_INDEX[c] for c in CORPUS.ids]]
for name, fmt, task in (
        ('Qwen3-Embedding', '{query}', None),
        ('Qwen3-Embedding + our task', INSTRUCT, OUR_TASK),
        ('Qwen3-Embedding + card task', INSTRUCT, CARD_TASK)):
    ROWS[name] = (d2l.embed_texts(emb, emb_tok, [fmt.format(
        task=task, query=q) for q in QUESTIONS], QWEN['pooling'],
                                  max_len=MAX_LEN['query']), X5)
RANKED |= {name: top10(Q @ X.T) for name, (Q, X) in ROWS.items()}
RANKED |= {name: stored(EMB['runs'][name]) for name in (
    'contrastive seed 1', 'contrastive seed 2',
    'contrastive + hard negatives')}
METRICS |= {name: d2l.retrieval_metrics(r, GOLD, ks=(1, 5, 10))
            for name, r in RANKED.items()}
aniso = {name: f'{d2l.anisotropy(ROWS[name][1][SAMPLE]):.3f}'
         for name in ROWS}  # three decimals: the page's width
print(pd.DataFrame({name: {k: f'{m[k].mean():.3f}' for k in m
                          if k != 'ndcg@10'} | {
    'ndcg@10 [CI]': ci(m['ndcg@10']), 'anisotropy': aniso.get(name, 'n/a')}
                    for name, m in METRICS.items()}).T.to_string())
print('distinct passages at rank 1: ' + ', '.join(f'{n} {top1(n)}' for n in (
    'BM25', 'raw mean', 'contrastive seed 0', 'Qwen3-Embedding')))
for name in ('contrastive seed 0', 'Matryoshka'):  # live against stored
    reg = stored(EMB['runs'][name])
    same = np.mean([a == b for a, b in zip(RANKED[name], reg)])
    agree = np.mean(METRICS[name]['recall@10'] == d2l.retrieval_metrics(
        reg, GOLD, ks=(10,))['recall@10'])
    print(f'live {name} model against its stored ranking:\n  same top 10 '
          f'for {same:.3f} of the questions, same Recall@10 for {agree:.3f}')
    assert SMALL or agree >= 0.98, f'{name}: checkpoint and results differ'
```

走了大部分路。对比训练把编码器变成检索器（retriever）：种子 0 的 Recall@10 从 0.06 升到 0.76，三个种子跨越 0.73 到 0.78，各向异性从 0.94 降到 0.52，正如命题所说它必须如此。第一名也散开了：220 个问题现在落在 188 个不同的第一段落上，对照训练前的 73。模型仍落后于 BM25，并且在结果次序上比在它找到什么上落后更多：它的 nDCG@10 约为 0.52，BM25 为 0.82，区间相距很远。保存的检查点对至少 99.5% 的问题再现记录的 Recall@10，尽管 bf16 舍入让近乎平局的段落交换位置。

Qwen3-Embedding 对 98% 或更多的问题，在我们提出查询的三种方式各自下，都在前十名里找到一个相关段落。在第一名上它并不比 BM25 更好：BM25 的 Recall@1 为 0.76，对照没有指令或带模型卡任务的 Qwen3-Embedding 约 0.70，以及带我们那条的 0.67。

下一个单元在同样问题上计算成对差，区间重采样文档，并标明每个差是否超过三个种子的范围。第二张表在一个寻找度量和两个次序度量上，比较 Qwen3-Embedding 与 BM25，以及查询的三种形式彼此比较。

```{.python .input #text-embeddings-ladder-compare}
%%tab pytorch
def delta(a, b, metric='recall@10'):
    """Paired difference b - a of a per-question metric, with its interval."""
    r = d2l.paired_bootstrap(METRICS[b][metric], METRICS[a][metric],
                             cluster=CLUSTER)
    return {'from': a, 'to': b, 'delta': r.mean, 'low': r.ci[0],
            'high': r.ci[1]}

seed_r10 = [METRICS[f'contrastive seed {s}']['recall@10'].mean()
            for s in SEEDS]
seed_range = max(seed_r10) - min(seed_r10)
best_raw = max(('raw CLS', 'raw mean', 'raw centered mean'),
               key=lambda n: METRICS[n]['recall@10'].mean())
D = pd.DataFrame([delta(a, b) for a, b in dict.fromkeys((  # no repeats
    ('raw mean', 'BM25'), ('raw mean', 'contrastive seed 0'),
    ('raw centered mean', 'contrastive seed 0'),
    (best_raw, 'contrastive seed 0'),
    ('contrastive seed 0', 'contrastive + hard negatives'),
    ('contrastive seed 0', 'Qwen3-Embedding + card task'),
    ('Qwen3-Embedding', 'Qwen3-Embedding + card task')))])
D['CI excludes 0'] = (D.low > 0) | (D.high < 0)
D['beyond seed range'] = D.delta.abs() > seed_range
print(D.round(3).rename(columns={'CI excludes 0': 'excl. 0',
                                  'beyond seed range': 'beyond seeds'})
      .to_string(index=False))
print(f'Recall@10 of the three seeds: {np.round(seed_r10, 3)}, range '
      f'{seed_range:.3f}; best raw pooling: {best_raw}')
fmt = lambda d: f'{d["delta"]:+.3f} [{d["low"]:+.3f}, {d["high"]:+.3f}]'
print('\npaired differences, to - from, on three measures:')
short = lambda n: (n.replace('Qwen3-Embedding', 'Qwen3')  # the page's width
                   .replace(' + card task', '+card').replace(' + our task',
                                                             '+ours'))
print(pd.DataFrame({f'{short(t)} - {short(f)}': {
    m: fmt(delta(f, t, m)) for m in ('recall@1', 'mrr@10', 'recall@10')}
    for f, t in (('BM25', 'Qwen3-Embedding'),
                 ('BM25', 'Qwen3-Embedding + card task'),
                 ('BM25', 'Qwen3-Embedding + our task'),
                 ('Qwen3-Embedding', 'Qwen3-Embedding + our task'),
                 ('Qwen3-Embedding', 'Qwen3-Embedding + card task'),
                 ('Qwen3-Embedding + our task',
                  'Qwen3-Embedding + card task'))}).T
      .to_string())
gain = D[(D['from'] == best_raw) & (D['to'] == 'contrastive seed 0')].iloc[0]
assert SMALL or gain.low > 0, 'no gain from contrastive training: a bug'
```

在 20,000 个从不提及本书的对上做对比训练，把 Recall@10 相对原始均值池化抬高 70 个点，超过种子范围 4.5 个点的十五倍。这是本节的结果。预训练编码器里没有任何东西说一个问题应当靠近哪个段落，而在别人的问题上做一分钟对比训练就把它放到那里。

已发布的嵌入器再加约 20 个点，而那个差距捆在一起若干原因。Qwen3-Embedding 有更大的骨干，在多得多的文本上预训练。它见过多得多的训练对，其中许多由语言模型写出。并且它可能读过本书，本书已在网上多年。这次运行分不开这些原因，而最后一条使 0.99 乐观了一个我们无法测量的量。ModernBERT 的预训练文本 :cite:`Warner.Chaffin.Clavie.ea.2024` 也可能包含本书，但原始编码器的 0.06 显示，仅有这种暴露检索不到任何东西；0.76 测量的是通用对迁移了什么。

挖出的难负例在它那一次运行里抬高了每个度量：Recall@10 约 3 个点，区间触及零，其他度量 3 到 5。那是梯度权重所预测的方向，但一次运行对照 4.5 个点的种子散布并不能确立它。比较还有第二个弱点。该变体给每个问题 128 个候选而不是 64，因此即便一次清楚的增益也可能来自更多负例，而不是更难的负例。要了结这个问题，需要该变体的若干种子，以及每个问题一个随机额外负例的对照；我们没有跑它们。

最后，我们起初为书写的指令使 Qwen3-Embedding 变差。每个次序度量都随它变低：MRR@10 约 0.03，区间不含零，Recall@1 低 3 个点，nDCG@10 低 2。Recall@10 移动了 $-0.014$，区间触及零。这与模型卡相反，模型卡报告指令带来 1% 到 5% 的增益，并建议为手头任务写一条。当一次测量与一种如此确立的技术矛盾时，第一个嫌疑是我们自己的设置。

过错在指令本身，还是在我们的指令？格式是模型卡的，如下面的库核对所确认，而第二张表的最后两行回答这个问题。模型卡自己的任务，同一格式里一句关于网页搜索查询的话，在三个度量上都与没有指令持平，每个区间都含零，并在 MRR@10 上领先我们的措辞 0.033，区间从 0.012 到 0.053。过错在我们的措辞。一句对人类读者把任务描述得很好的话，把相关段落在模型排序里往下推，而只有对照没有指令的一次测量才显示出来。模型卡的任务在这里也不带来增益；在抄写其段落罕见词的问题上，指令可能几乎没有可加的。

因此本章其余部分使用模型卡的任务，库把它存为 `d2l.BOOK_TASK`。我们取它是因为它是模型卡的默认值，而不是因为它在这里领先：在这些问题上选出的措辞，会把它们的噪声带进后来对它们的每一次测量。自己的措辞是像任何其他参数一样的参数，并且必须在不同于用来评估它的那些问题上选择；练习 :exref:`ex_lm_emb-instruction` 用训练问题做这件事。

第二张表也了结与 BM25 的比较。没有指令时，Qwen3-Embedding 在十名之内找到相关段落的问题份额比 BM25 多约 4 个点，区间从 1 到 6 个点，而二者在第一名或按 MRR@10 都无法区分。带模型卡任务时图景相同：十名之内多约 3 个点，区间从 0.5 到 6 个点，并且第一名上没有区间能分辨的差别。带我们起初的措辞时，BM25 更经常把相关段落放在第一：Recall@1 多 9 个点，MRR@10 多 0.065，两个区间都不含零。在重复其段落罕见词的问题上，数那些词仍是挑出顶部段落的一种强办法。

### 训练之后的几何（Geometry after Training）

训练是否如 :eqref:`eq_lm_align_uniform` 所预测的那样改变几何？我们在一个开发问题和它的一个相关段落的所有对上测量对齐，并在 2,000 个抽样段落上测量 $\mathcal{U}_2$。图把段落向量投影到它们延伸最远的两个方向上，由一次不减均值的 SVD 找到，使得共享方向仍作为一根长的平均向量（那颗星）可见。

```{.python .input #text-embeddings-alignment}
%%tab pytorch
CIDX = {c: j for j, c in enumerate(CORPUS.ids)}
qi, cj = map(list, zip(*[(i, CIDX[c]) for i, g in enumerate(GOLD)
                         for c in sorted(g)]))
print(f'alignment over {len(qi)} (question, relevant chunk) pairs, '
      f'uniformity over {len(SAMPLE):,} chunks')
print(pd.DataFrame({name: dict(zip(('alignment', 'uniformity'), (
    d2l.align_uniform(Q[qi], X[cj], Zu=X[SAMPLE])))) for name, (Q, X) in (
        (n, ROWS[n]) for n in ('raw mean', 'contrastive seed 0',
                               'Qwen3-Embedding + card task'))}).T.round(3))
_, axes = d2l.plt.subplots(1, 2, figsize=(7, 3.6))
circle = np.linspace(0, 2 * np.pi, 200)
for ax, name in zip(axes, ('raw mean', 'contrastive seed 0')):
    Z = ROWS[name][1][SAMPLE].double()
    V = torch.linalg.svd(Z, full_matrices=False).Vh[:2]  # uncentered
    V = V * torch.sign(V @ Z.mean(0))[:, None]  # the mean on the + side
    P, m = (Z @ V.T).numpy(), (Z.mean(0) @ V.T).numpy()
    d2l.plot([P[:, 0], np.cos(circle), [m[0]]],
             [P[:, 1], np.sin(circle), [m[1]]], xlabel=name,
             legend=(['chunks', 'unit circle', 'mean vector']
                     if name == 'raw mean' else None),  # one legend
             fmts=('C0.', 'k-', 'C3*'), axes=ax)
    ax.set_aspect('equal')
```

训练把对推开了：对齐，即对内部的均方距离，从原始均值池化的 0.19 长到 0.60。这似乎与对齐项的拉矛盾，直到我们把它与段落一般相距多远比较。对单位向量，$\|\mathbf{z} - \mathbf{z}'\|^2 = 2 - 2\,\mathbf{z}^\top \mathbf{z}'$，因此两个随机段落的均方距离为 $2 - 2a$，其中 $a$ 是各向异性。表把两个距离并排放置（:numref:`tab_lm_emb_distances`）。

:问题与其相关段落之间的均方距离（对齐）与两个随机段落之间的均方距离（$2 - 2a$），以及它们的比值。
:label:`tab_lm_emb_distances`

| 模型 | 问题到其段落 | 两个随机段落 | 比值 |
|---|---|---|---|
| 原始均值池化 | 0.19 | $2 - 2 \times 0.940 = 0.12$ | 0.6 |
| 对比，种子 0 | 0.60 | $2 - 2 \times 0.522 \approx 0.96$ | 1.6 |
| Qwen3-Embedding，模型卡任务 | 0.61 | $2 - 2 \times 0.283 \approx 1.43$ | 2.4 |

训练之前，一个问题离它自己的段落，比两个随机段落彼此相距更远。训练把一切都推开了，并且无关段落比对比推开得多得多：训练之后，两个随机段落的距离是一个问题与其段落的 1.6 倍，对 Qwen3-Embedding 是 2.4 倍。检索依赖这个比值。$\mathcal{U}_2$ 的值 $-0.23$、$-1.82$ 和 $-2.78$，刚好在命题的界 $-4(1 - a)$ 之上，即 $-0.24$、$-1.91$ 和 $-2.87$：在三个空间里，共享方向都限制了散布。在图里，原始向量绕一根长度 0.97 的平均向量形成一条细弧，训练后的向量绕一根长度约 $\sqrt{0.52} \approx 0.72$ 的平均形成宽得多的帽。训练缩短了平均向量，但没有去掉它。

## 更小的向量（Smaller Vectors）
:label:`subsec_lm_emb_compress`

到目前为止，Qwen3-Embedding 的每个段落向量都是 1,024 个数。在 float32 下那是每个段落 4 KB（我们存储的副本用 float16，一半），对本书约 22 MB，任何机器都注意不到。一个 $10^8$ 个网页段落的索引大约需要 400 GB，而一次精确搜索对每个问题都读完全部。少一些字节时，0.99 还能留下多少？我们可以保留更少的坐标，或每个坐标更少的比特。

### 截断与量化（Truncation and Quantization）

*截断*（truncation）保留前 $k$ 个坐标并把它们重新缩放到单位长度。在用普通损失训练的模型里，前几个坐标并不比其他坐标更重要。*Matryoshka 表示学习*（Matryoshka representation learning）
:cite:`Kusupati.Bhatt.Rege.ea.2022` 通过对前缀平均损失使它们如此，

$$
\ell_{\textrm{MRL}} = \frac{1}{|\mathcal{K}|} \sum_{k \in \mathcal{K}} \ell^{(k)},
$$

其中 $\ell^{(k)}$ 是在前 $k$ 个坐标上、重新归一化后的损失 :eqref:`eq_lm_infonce`，$\mathcal{K}$ 是一组宽度。每个前缀于是必须自己就是一个嵌入，正如一套俄罗斯套娃里的每个娃娃都是一个完整的娃娃。我们的 Matryoshka 模型用 $\mathcal{K} = \{768, 512, 256, 128, 64\}$ 训练。Qwen3-Embedding 支持这类前缀：它的模型卡允许从 32 到 1,024 个坐标的任何宽度。

*量化*（quantization）以更低精度保留全部坐标。最简单的形式 int8，把每个坐标存在一个字节里，每个坐标一个尺度，取自语料库里的最大值，是 float32 字节的四分之一。

二值向量走得更远，只保留每个坐标的符号，一个比特。两个这样的向量用它们的*汉明距离*（Hamming distance）比较，即不同比特的数目：每个机器字一次 XOR 和一次人口计数。为何符号应当保持相似度？对一个随机方向 $\mathbf{r}$，$\mathbf{r}^\top \mathbf{a}$ 与 $\mathbf{r}^\top \mathbf{b}$ 的符号以概率 $\theta/\pi$ 不同，其中 $\theta$ 是 $\mathbf{a}$ 与 $\mathbf{b}$ 之间的夹角 :cite:`Charikar.2002`。嵌入器的坐标不是随机方向，因此公式并不精确，但符号一致仍随夹角增大而下降。

汉明距离丢掉幅度：查询几乎为 0 的一个坐标，与它最大的那个一样计数。*重打分*（rescoring）在查询侧修补这一点。它取汉明距离下的前 100 个段落，并按 float 查询与段落符号的点积重新排序，因此段落仍保持每个坐标一个比特。

```{.python .input #text-embeddings-compress-def}
%%tab pytorch
#@save
def truncate_embeddings(Z, dim):
    """The first dim coordinates of each row of Z, rescaled to unit length."""
    return F.normalize(Z[:, :dim], dim=-1)

#@save
def binarize(Z):
    """The signs of Z (N, m) as bits, eight per byte: uint8 (N, m / 8)."""
    return np.packbits(np.asarray(Z) > 0, axis=1)

#@save
def hamming_scores(Qbits, Dbits):
    """The number of equal bits of each packed query and each packed
    document (m minus their Hamming distance): int32 (nq, nd)."""
    pop = np.unpackbits(np.arange(256, dtype=np.uint8)[:, None], axis=1).sum(
        1, dtype=np.uint8)  # set bits per byte value
    out = np.empty((len(Qbits), len(Dbits)), np.int32)
    for i in range(0, len(Qbits), 16):
        out[i:i + 16] = 8 * Qbits.shape[1] - pop[
            Qbits[i:i + 16, None] ^ Dbits[None]].sum(-1, dtype=np.int32)
    return out
```

该单元对普通对比模型、Matryoshka 模型和 Qwen3-Embedding，测量 Recall@10 对照每个向量的字节数。二值得分经常平局；平局按带种子的随机次序放置，而不是按语料库次序，后者会偏爱书里靠前的段落。

```{.python .input #text-embeddings-compress}
%%tab pytorch
def recall10(S):
    return d2l.retrieval_metrics(top10(S), GOLD, ks=(10,))['recall@10']

MODELS = {'contrastive': 'contrastive seed 0', 'Matryoshka': 'Matryoshka',
          'Qwen3-Embedding': 'Qwen3-Embedding + card task'}
R10, rows = {}, []
gen = torch.Generator().manual_seed(0)  # breaks ties of equal bit counts
for label, name in MODELS.items():
    Q, X = ROWS[name]
    m = X.shape[1]
    for dim in (m, 512, 256, 128, 64, 32, 16):
        R10[label, dim] = recall10(d2l.truncate_embeddings(Q, dim) @
                                   d2l.truncate_embeddings(X, dim).T)
        rows.append((label, f'float32, {dim}', 4 * dim, R10[label, dim]))
    scale = X.abs().max(0).values / 127  # int8: one scale per coordinate
    rows.append((label, f'int8, {m}', m, recall10(
        Q @ (torch.round(X / scale).to(torch.int8).float() * scale).T)))
    Xb = d2l.binarize(X)
    H = torch.from_numpy(d2l.hamming_scores(d2l.binarize(Q), Xb)).float()
    H += 0.5 * torch.rand(H.shape, generator=gen)  # ties in random order
    rows.append((label, f'binary, {m}', m // 8, recall10(H)))
    top = H.topk(100).indices  # rescored: float query, document signs
    signs = torch.from_numpy(np.unpackbits(Xb, axis=1)).float() * 2 - 1
    S = torch.full_like(H, -torch.inf).scatter_(1, top, torch.einsum(
        'qm,qkm->qk', Q, signs[top]))
    R10[label, 'binary + rescoring'] = recall10(S)
    rows.append((label, f'binary + rescoring, {m}', m // 8,
                 R10[label, 'binary + rescoring']))
MEM = pd.DataFrame(rows, columns=['model', 'format', 'bytes', 'recall@10'])
MEM['recall@10'] = MEM['recall@10'].map(np.mean)
MEM['GB per 10^8 vectors'] = MEM['bytes'] * 1e8 / 1e9
print(MEM.round(3).to_string(index=False))
lines = [MEM[(MEM.model == l) & MEM.format.str.startswith('float')]
         for l in MODELS]
points = [MEM[(MEM.model == l) & MEM.format.str.startswith('binary +')]
          for l in MODELS]
labels = list(MODELS) + [f'{l}, binary, rescored' for l in MODELS]
d2l.plot([t.bytes.tolist() for t in lines + points],
         [t['recall@10'].tolist() for t in lines + points],
         'bytes per vector', 'Recall@10', xscale='log', figsize=(5, 3.5),
         legend=labels, fmts=('C0-o', 'C1-s', 'C2-^', 'C0*', 'C1*', 'C2*'))
d2l.plt.gca().legend(labels, loc='upper left', bbox_to_anchor=(1, 1));
```

对 Qwen3-Embedding，int8 没有我们能看见的代价：Recall@10 在四分之一字节下仍停在 0.99。二值向量保持 0.96，加重打分保持 0.98，在 1/32 的字节下。截断代价更大：1,024 个坐标里取 128 个时 0.92，取 64 个时 0.88，再往下召回率崩掉，在 32 个坐标时 0.68，这是模型卡允许的最小宽度，在 16 个时 0.36，低于它。比较同样大小的两种格式。全部 1,024 个坐标的符号填满 128 字节，float32 下 32 个坐标也是；前者保持 0.96，后者 0.68。在相等字节下，许多粗糙坐标的排序远好于少数精确坐标。这是本小节要记住的事实；格式本身是需要时再查的细节。

我们的两个模型因截断损失更多。从全宽到 128 个坐标，普通模型从 0.76 降到 0.69，Matryoshka 模型从 0.74 降到 0.66；在 32 个坐标时二者都接近 0.4，在 16 个时接近 0.15。二者之间哪些差别是真的？二者都是单一种子，因此一个差别既要对照全宽模型的种子范围来读，也要对照它自己的区间来读。

```{.python .input #text-embeddings-compress-compare}
%%tab pytorch
pairs = [(f'Matryoshka - contrastive, {k}', R10['Matryoshka', k],
           R10['contrastive', k]) for k in (128, 64, 32, 16)]
pairs += [(f'{l}: binary + rescoring - float', R10[l, 'binary + rescoring'],
           R10[l, ROWS[n][1].shape[1]]) for l, n in MODELS.items()]
C = pd.DataFrame([dict(comparison=c, delta=r.mean, low=r.ci[0], high=r.ci[1])
                  for c, r in ((c, d2l.paired_bootstrap(a, b, cluster=CLUSTER))
                               for c, a, b in pairs)])
C['CI excludes 0'] = (C.low > 0) | (C.high < 0)
C['beyond seed range'] = [  # a tie is not; one model's two formats: no
    '' if 'binary' in c else d > seed_range + 1e-9  # training noise
    for c, d in zip(C.comparison, C.delta.abs())]
print(C.round(3).to_string(index=False))
print(f'seed range of Recall@10 at full width (a proxy for the training '
      f'noise\n  at smaller widths): {seed_range:.3f}')
```

带重打分的二值向量使 Qwen3-Embedding 和 Matryoshka 模型损失 1 到 2 个点，区间触及零，并使普通模型损失约 4 个点，区间不含零。这些是同一组已训练权重在同样问题上的两种格式，因此训练噪声不起作用，仅成对区间就决定。种子范围只在比较两个分别训练的模型时才要紧，如下面那样。即便每个段落 128 字节，Qwen3-Embedding 仍远领先于我们全精度的模型。

然而 Matryoshka 模型在任何宽度上都不领先。差别从 128 个坐标时的 $-0.03$ 到 16 个时的 $+0.02$，每个区间都含零，并且每个差别都落在种子范围之内。这应当使我们起疑。:citet:`Kusupati.Bhatt.Rege.ea.2022` 发现优势随前缀缩短而增长，而当一种被接受的方法未能显示其效应时，代码是第一个嫌疑。检验是向两个模型问它们被训练过的那种问题：Natural Questions 的 300 个留出对，每个问题在任何训练批都不包含的 5,000 个段落里搜索，在同样宽度上。

```{.python .input #text-embeddings-compress-nq}
%%tab pytorch
# In domain: Recall@10 of the 300 held-out NQ questions among the 5,000
# unseen NQ passages, both checkpoints truncated to the same widths
NQ_GOLD = [[CANDS.index(d)] for _, d in HELD]
NQ_R10 = {}
for label, key in (('contrastive', 'emb-ckpt'),
                   ('Matryoshka', 'emb-ckpt-mrl')):
    model = load_ckpt(result_path(key))
    Q = encode(model, [q for q, _ in HELD], 'nq_query', PREFIX['query'])
    X = encode(model, CANDS, 'nq_passage', PREFIX['passage'])
    del model
    d2l.lm_free()
    for k in (Q.shape[1], 128, 64, 32, 16):
        S = d2l.truncate_embeddings(Q, k) @ d2l.truncate_embeddings(X, k).T
        NQ_R10[label, k] = d2l.retrieval_metrics(
            S.topk(10).indices.tolist(), NQ_GOLD, ks=(10,))['recall@10']
rows = []
for k in (Q.shape[1], 128, 64, 32, 16):  # questions resampled: one each
    r = d2l.paired_bootstrap(NQ_R10['Matryoshka', k],
                             NQ_R10['contrastive', k])
    rows.append({'width': k, 'contrastive': NQ_R10['contrastive', k].mean(),
                 'Matryoshka': NQ_R10['Matryoshka', k].mean(),
                 'delta': r.mean, 'low': r.ci[0], 'high': r.ci[1]})
NQ_C = pd.DataFrame(rows)
NQ_C['CI excludes 0'] = (NQ_C.low > 0) | (NQ_C.high < 0)
print(f'NQ, {len(HELD)} held-out questions among {len(CANDS):,} passages: '
      'Recall@10')
print(NQ_C.round(3).to_string(index=False))
```

在那里损失做了它的论文所报告的事。直到 64 个坐标，两个模型持平。在 32 个坐标时，Matryoshka 模型保持 0.83 的 Recall@10，对照 0.76，在 16 个时保持 0.62，对照 0.51：增益约 8 和 11 个点，区间不含零，甚至低于它训练过的最短前缀。代码没有过错。在书上，同样的比较给出 $-0.01$ 和 $+0.02$，区间排除那种大小的增益。损失在它被训练的分布上起作用，而在本书上它的优势没有迁移过来。

为何没有？两种设置在若干方面不同，最容易检验的是长度。训练把每个 Natural Questions 段落截到 160 个词元，而书的段落，按 Qwen3 分词器的 512 个词元切开，被整段编码。也许一个短前缀从未学会概括一段长文本。下一个单元把书的段落截到它们的前 160 个词元，并再次比较两个检查点。

```{.python .input #text-embeddings-compress-160}
%%tab pytorch
R160 = {}  # the book's questions; its passages cut to 160 tokens
for label, key in (('contrastive', 'emb-ckpt'),
                   ('Matryoshka', 'emb-ckpt-mrl')):
    model = load_ckpt(result_path(key))
    Q = encode(model, QUESTIONS, 'query', PREFIX['query'])
    X = encode(model, CHUNKS, 'nq_passage', PREFIX['passage'])
    del model
    d2l.lm_free()
    for k in (Q.shape[1], 128, 64, 32, 16):
        R160[label, k] = recall10(d2l.truncate_embeddings(Q, k) @
                                  d2l.truncate_embeddings(X, k).T)
rows = []
for k in (Q.shape[1], 128, 64, 32, 16):
    r = d2l.paired_bootstrap(R160['Matryoshka', k], R160['contrastive', k],
                             cluster=CLUSTER)
    rows.append({'width': k, 'contrastive': R160['contrastive', k].mean(),
                 'Matryoshka': R160['Matryoshka', k].mean(), 'delta': r.mean,
                 'low': r.ci[0], 'high': r.ci[1]})
C160 = pd.DataFrame(rows)
C160['CI excludes 0'] = (C160.low > 0) | (C160.high < 0)
print(f'the book, passages cut to {MAX_LEN["nq_passage"]} tokens: Recall@10')
print(C160.round(3).to_string(index=False))
```

这次截断触及 5,324 个段落中的 4,824 个，并使两个模型在全宽下都损失召回率，因为有些答案落在前 160 个词元之后。我们在找的那个差距没有出现。在 32 和 16 个坐标时，Matryoshka 模型领先约 2 个点，区间含零，并且达不到它在 Natural Questions 上获得的 8 和 11 个点。长度被排除。剩下的是材料本身：与其段落共享罕见词的深度学习问题，对照 Natural Questions 的常识问题。那个差别的哪一部分要紧我们不知道；练习 :exref:`ex_lm_emb-matryoshka` 提出下一个检验。

因此在实践中：直到其 768 个坐标中的 64 个，普通对比模型在两种设置里都与 Matryoshka 模型一样能截断。再往下，Matryoshka 训练才是在像其训练数据那样的数据上保持召回率的东西，而它在其他数据上是否有帮助，必须在自己的问题上测量。

## 使用已发布的嵌入器（Using a Released Embedder）
:label:`subsec_lm_emb_practice`

### 一次库核对（A Library Check）

在实践中，已发布的嵌入器通过诸如 sentence-transformers 这样的库加载，它从其仓库里的文件读取池化、归一化和提示；填充侧我们自己传入，如模型卡所要求。它是否做了我们推导的事？该单元核对仓库的查询提示和池化，用两种方式编码 16 个段落和 4 个问题，并把库的对比损失 `MultipleNegativesRankingLoss`（尺度 $1/\tau$）与 `info_nce_loss` 比较。

```{.python .input #text-embeddings-production}
%%tab pytorch
st = SentenceTransformer(
    EMB_QWEN, revision=d2l.HF_ENCODER_REVISIONS[EMB_QWEN],
    device='cuda' if GPU else 'cpu', model_kwargs={'dtype': DTYPE},
    processor_kwargs={'padding_side': QWEN['padding_side']})
assert st.prompts['query'] == INSTRUCT.format(task=CARD_TASK, query='')
assert st[1].pooling_mode == 'lasttoken' and QWEN['pooling'] == 'last'
prompt = INSTRUCT.format(task=d2l.BOOK_TASK, query='')
ours = torch.cat([d2l.embed_texts(emb, emb_tok, CHUNKS[:16], QWEN['pooling'],
                                  max_len=MAX_LEN['chunk']),
                  d2l.embed_texts(emb, emb_tok, [prompt + q for q in
                                                 QUESTIONS[:4]],
                                  QWEN['pooling'])])
theirs = torch.cat([st.encode(texts, prompt=p, normalize_embeddings=True,
                              convert_to_tensor=True).float().cpu()
                    for texts, p in ((CHUNKS[:16], ''),
                                     (QUESTIONS[:4], prompt))])
cos = (ours * theirs).sum(-1).min().item()
q16, d16 = ROWS['Qwen3-Embedding + card task'][0][:16], X5[[
    CIDX[min(g)] for g in GOLD[:16]]]
gap = abs(MultipleNegativesRankingLoss(st, scale=1 / TAU)
          .compute_loss_from_embeddings([q16, d16], None).item()
          - d2l.info_nce_loss(q16, d16, TAU)[0].item())
print(f'smallest cosine, sentence-transformers against embed_texts: '
      f'{cos:.4f}; |MNRL - InfoNCE| = {gap:.1e}')
assert cos >= (0.99 if GPU else 0.999) and gap < 1e-5
del st, emb
d2l.lm_free()
```

两种编码相符到余弦至少 0.998，即 bf16 算术留下的差别，而库的损失等于 :eqref:`eq_lm_infonce`，差 $7 \times 10^{-6}$。库从仓库读取约定，底下的方法就是上面推导的那一个。库无法核对的是写进指令的任务是否适合该模型；那一点，如我们所见，必须被测量。

### 选择嵌入器（Choosing an Embedder）

已发布的嵌入器在 MTEB，即大规模文本嵌入基准（Massive Text Embedding Benchmark）
:cite:`Muennighoff.Tazi.Magne.ea.2023` 上排序，它对许多任务和语言的得分取平均。对任务的平均对一个领域几乎说明不了什么：一个模型可以靠把新闻聚得好而上升，并且有些模型的训练数据与基准重叠。可靠的选择办法就是本节所遵循的：关于你自己文档的几百个问题，一个词计数下限，以及区间重采样文档的成对差。若你能做到，让没有刚刚读过答案的人来写问题；否则，如这里，下限会出来很高。在本书上，这个程序并不加冕单一赢家。已发布的嵌入器找到略多的答案，而 BM25 至少同样经常把答案放在第一。支持嵌入器的理由落在用不同于其段落的话来表述的问题上，而这套问题几乎不含这类问题。因此我们两者都保留：一个已发布的嵌入器，内存紧时用 int8 或带重打分的二值向量，旁边放 BM25。只有当这样一集显示出差距时，在该领域的对上训练才是下一步，而那时训练问题必须来自不同于评估问题的文档。

对比训练做出扫描可以比较的向量。它并不使扫描变便宜，而一个取决于精确标识符的问题，仍可能被本节的每个向量漏掉。:numref:`sec_lm_retrieval` 构建服务于这些向量的索引，以及抓住它们漏掉之物的词索引。

## 小结

搜索需要每段文本一个向量，而平均一个预训练编码器的词元向量并不能提供一个有用的。在书的问题上，平均对 6% 的问题在前十名里找到一个相关段落，而数词对 96% 找到一个。平均向量共享一个方向，但去掉它没有帮助，因为预训练从未要求一个问题靠近它的答案。对比训练恰好要求这一点，办法是让每个问题从一批里挑出它的段落；在大批量极限里，损失把对拉到一起并把所有向量推开，这迫使共享方向缩小。在通用对上这样一分钟的训练把 Recall@10 抬高 70 个点，而一个已发布的嵌入器走得更远，并在每个坐标一个比特时几乎保持全部召回率。挖出的负例必须来自顶部排名之下，那里一个重排序器判定近三分之一是答案。其他每一个选择，从一条指令的措辞到一个向量的宽度，都必须在我们自己的问题上测量。我们起初写的指令降低了第一名，而模型卡自己的措辞没有代价，并且是本章所用的那一条。Matryoshka 训练在它自己的数据上保持了优势，但在本书上没有。

## 练习

1. **被认证的信息。** 一个用 256 个对的批量训练的模型报告 InfoNCE 损失为 0.1 纳特。
    1. 这个损失认证了问题与段落之间多少互信息，而在这个批量大小下任何损失最多能认证多少？
    1. 我们的训练在批量 64 时结束于约 0.05 纳特。这两个认证对哪个模型更好说了什么，以及为何接近 0 的损失不能给用不同批量大小训练的模型排序？
   :exlabel:`ex_lm_emb-certified`

1. **来自分母的均匀性。** 仔细推导 :eqref:`eq_lm_align_uniform`。
    1. 对一个有限批量，其负例从段落中独立抽出，证明对批量的期望 $\log \frac{1}{B - 1}\sum_{j \neq i} e^{c_{ij}/\tau}$ 至多为 $\log \mathbb{E}_{\mathbf{d}}\, e^{\mathbf{q}_i^\top \mathbf{d}/\tau}$。正例自己的项把有限批量的值推向哪一边？小批量高估还是低估均匀性项？
    1. 证明 :eqref:`eq_lm_align_uniform` 的均匀性，对数在对问题的期望之内，至多等于对数在外面的版本，在同一核宽度下，当两个期望都跑在独立抽取上时（一个点可能被抽两次）。
    1. 对 :numref:`subsec_lm_emb_align_uniform` 的三种四点配置，在 $t = 1/(2\tau)$ 处计算两个版本，并核对表的两列 InfoNCE。解释为何 `align_uniform`，它只对不同对平均，对这些配置给出的值不高于任一版本，在这些配置里每个点看见同样的距离。构造一组点，使它对对数在里面的版本更高。
   :exlabel:`ex_lm_emb-uniformity`

1. [code] **温度。** ● 在 $\tau \in \{0.02, 0.05, 0.1, 0.2\}$、$B = 64$ 和选定学习率下训练对比模型，每个用种子 0、1 和 2，并报告开发问题上的 Recall@10，带对照 $\tau = 0.05$ 的成对、按文档聚类的区间。
    1. 描述 Recall@10 对照 $\tau$ 的形状，并用负例的权重比 $e^{\Delta/\tau}$ 解释它（:eqref:`eq_lm_infonce_grad`）。很低的温度对一个假负例的梯度做什么？
    1. 哪些差别超过种子范围？
   :exlabel:`ex_lm_emb-temperature`

1. [code] **末词元池化与填充。** 用 Qwen3-Embedding 编码三个不同长度的问题，在右侧填充。
    1. 取每一行最后一个位置的隐藏状态，如同忽略掩码的代码会做的那样，并证明对两个较短的问题，它是一个填充词元的状态。与 `d2l.pool_hidden(..., 'last')` 比较。
    1. 用这种方式编码全部开发问题，并报告相对正确池化的 Recall@10 变化及其区间。
    1. Qwen3 的填充词元就是分词器附加到每段文本的同一个 `<|endoftext|>`。为何填充位置上的状态仍与文本真实结尾处的状态不同，以及为何损害可能比你预期的更小？
   :exlabel:`ex_lm_emb-padding`

1. [code] **选择一条指令。** ● 我们起初写的指令降低了 Qwen3-Embedding 在开发问题上的次序度量，而模型卡的默认任务使它们与没有指令持平。
    1. 从 `d2l.book_qa('train')` 取 200 个可回答问题，并对每个搜索全书。比较没有指令、带我们起初的任务（设置单元的 `OUR_TASK`）、带模型卡的默认任务（`CARD_TASK`，即本章的 `d2l.BOOK_TASK`）以及带你自己的两种措辞时的 MRR@10，使用成对、按文档聚类的区间。
    1. 只在这些训练问题上选择最好的措辞，然后在开发问题上评估它一次。它的优势是否还在？为何在开发问题上选出的措辞会高估它？
   :exlabel:`ex_lm_emb-instruction`

1. **对称损失。** :eqref:`eq_lm_infonce` 的对称变体，平均问题在段落中选择的损失，以及段落在问题中选择的损失。
    1. 推导对称损失的 $\partial \ell / \partial c_{ij}$。
    1. 令段落 $j$ 回答问题 $i$，与 $\mathbf{d}_i$ 一样好，使得 $c_{ij} = c_{ii}$。$c_{ij}$ 在每个方向上以什么权重被压低，并且那个权重如何随 $\tau$ 下降而变化？
   :exlabel:`ex_lm_emb-symmetric`

1. [code] **为何 Matryoshka 训练没有迁移过来。** 在留出的 Natural Questions 对上，Matryoshka 模型在 32 和 16 个坐标时比截断的普通模型多保持约 8 和 11 个点的 Recall@10；在书上它一点也没有保持，即便书的段落被截到训练的 160 个词元。
    1. 问题不同：书的问题与其段落共享罕见词。提出一次对存储检查点的测量，检验这是否解释缺失的增益，并运行它。练习 :exref:`ex_lm_emb-other-words` 改写后的问题是一个起点。
    1. 把段落截到 160 个词元使两个模型在全宽下都损失召回率。找出因这次截断而失去其相关段落的开发问题，并核对每个的金标准片段是否落在该段落的前 160 个词元之后。
    1. 把 32 和 16 加进训练前缀 $\mathcal{K}$ 并再次训练。在那些宽度上 Natural Questions 改变了什么，书上又改变了什么？
   :exlabel:`ex_lm_emb-matryoshka`

1. [extended] **适应本书。** ●● 在来自 `d2l.book_qa('train')` 的一个问题与它的一个相关段落的对上，微调种子 0 的对比模型，难负例只从 `train` 文档的段落里挖掘。
    1. 报告开发问题上 Recall@10 的增益，带成对、按文档聚类的区间，对照三次微调运行的种子范围。
    1. 解释若负例从全书所有段落挖掘，什么会泄漏进开发得分，并测量它是否泄漏。
    1. 适应后的模型是否缩小了与 Qwen3-Embedding 的差距？
   :exlabel:`ex_lm_emb-adapt`

1. [code] **用其他话问的问题。** 我们的问题借用其段落的罕见词。改写 40 个开发问题，使它们用其他话问同一件事，把也出现在相关段落里的每个标识符和技术术语换成一段描述，用手或用 :numref:`sec_lm_rag` 的本地生成器。
    1. 按 Recall@10 和 Recall@1，用成对、按文档聚类的区间，在原始问题和改写问题上比较 BM25 与 Qwen3-Embedding。BM25 的 0.96 还留下多少，它在第一名上的地位是否还在？
    1. 哪类问题损失最多，哪种方法更受苦？
   :exlabel:`ex_lm_emb-other-words`

1. [code] **核对重排序器的标签。** 审计的标签来自 Qwen3-Reranker-0.6B，不是来自人。用存储的种子 0 检查点再次挖掘，抽出 30 个训练问题，并对每个从排名 1 到 5 取一个段落。
    1. 在看重排序器的“是”概率之前，用手把每个段落标为相关或不相关。报告你与它的标签（概率高于 0.5）的一致率，带区间。
    1. 重排序器把哪类段落称为答案而你不会，或反过来？你的标签会如何改变对排名 11 到 50 的选择？
   :exlabel:`ex_lm_emb-audit-labels`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §19.3]{.kicker}

来自对比训练的文本嵌入<br>**池化 · 各向异性 · InfoNCE · 对齐与均匀性 · 难负例 · 解码器嵌入器 · 更小的向量**
:::
:::

::: {.slide title="平均后的编码器向量对 6% 的书问题找到答案（Averaged Encoder Vectors Find the Answer for 6% of Book Questions）"}
[问题]{.kicker}

用 220 个问题搜索书的 5,324 个段落。相关段落是否在十个最近的之中？

| 排序 | 为检索而训练 | Recall@10 |
|---|---|---|
| BM25：数问题的词 | 无 | 0.96 |
| ModernBERT，其词元向量的均值 | 无 | 0.06 |

“书的 `load_array` 辅助函数如何决定要不要打乱？”
平均向量落在实用函数页上，比答案高一个标题。220 个问题共享 73 个不同的第一段落；在 BM25 下，210 个。

::: {.d2l-note .warn}
编码器每个词元给一个向量。没有任何东西训练它每段文本给一个向量。
:::
:::

::: {.slide title="到本幻灯片结束时你能够（By the End of This Deck You Can）"}
[目标]{.kicker}

- 把词元向量池化成每段文本一个单位向量；
- 测量一组向量共享一个方向有多强；
- 推导对比损失的梯度及其大批量极限；
- 在问答段落对上训练嵌入器并审计挖出的负例；
- 通过测量选择已发布的嵌入器和存储格式。

**贯穿例子：** 本书作为 5,324 个段落；关于其中 32 份文档的 220 个问题，由语言模型从段落起草；BM25（词计数）作为下限；`load_array` 问题。
:::

::: {.slide title="搜索需要的是每段文本一个向量（One Vector per Text Is What Search Needs）"}
[此处何在]{.kicker}

::: {.cols .vc}
::: {.col}
| 推进 | 节 |
|---|---|
| 向量 | 词嵌入 |
| | 预训练编码器 |
| | **来自对比训练的文本嵌入** |
| 寻找 | 稀疏、稠密与近似检索 |
| 使用 | 检索增强生成 |
| | RAG 中的失败与修复 |
:::

::: {.col .narrow}
- **用到：** ModernBERT（每个词元一个向量）、交叉熵、互信息。
- **略过：** 大语料库的索引、编码器预训练。
:::
:::
:::

::: {.slide title="三种池化方式，并且始终归一化（Three Ways to Pool, and Always Normalize）"}
[池化]{.kicker}

| 池化 | 读取 | 自然适用于 |
|---|---|---|
| CLS | 第一个位置 | 带句子级任务的编码器 |
| 均值 | 真实词元上的平均 | 编码器 |
| 末词元 | 最后一个真实词元 | 解码器：只有它看见整段文本 |

- 注意力掩码标出填充，因此左填充和右填充都能工作。
- 缩放到单位长度：点积变成余弦。未归一化时，长向量对每个查询都排得很高。
- 原始 ModernBERT 用 CLS 池化：Recall@10 = 0。它的掩码词元损失从不给第一个位置打分。
:::

::: {.slide title="原始向量共享一个方向：平均余弦 0.94（Raw Vectors Share One Direction: Mean Cosine 0.94）"}
[各向异性]{.kicker}

各向异性：不同对的平均余弦 $\bar c$。对单位向量 $\mathbf{z}_1, \ldots, \mathbf{z}_n$，均值为 $\bar{\mathbf{z}}$，$\|\sum_i \mathbf{z}_i\|^2 = n + n(n-1)\,\bar c$，因此

$$\bar c = \frac{n\|\bar{\mathbf{z}}\|^2 - 1}{n - 1} \approx \|\bar{\mathbf{z}}\|^2.$$

| 池化，2,000 个书段落 | 各向异性 | Recall@10 |
|---|---|---|
| CLS | 0.95 | 0.00 |
| 均值 | 0.94 | 0.06 |
| 均值，中心化 | 0.00 | 0.05 |

::: {.d2l-note}
中心化，减去平均向量，去掉共享方向，并让 Recall@10 停在 0.05：共享方向不是原因。
:::
:::

::: {.slide title="核对：平均余弦 0.94。一个段落离平均方向有多远？（Check: A Mean Cosine of 0.94. How Far Is a Passage from the Mean Direction?）"}
[核对]{.kicker}

2,000 个原始段落的单位向量，不同对之间平均余弦 0.94。一个典型向量与平均方向之间的夹角是多少？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** $\mathbf{z}_i^\top \bar{\mathbf{z}}/\|\bar{\mathbf{z}}\|$ 的均值是 $\|\bar{\mathbf{z}}\| \approx \sqrt{0.94} \approx 0.97$，约 14 度的余弦：一个典型夹角。段落填满一个狭窄的锥。
:::
:::
:::

::: {.slide title="批里的其他段落就是负例（The Other Passages of the Batch Are the Negatives）"}
[InfoNCE]{.kicker}

$B$ 个对，单位向量 $\mathbf{q}_i$（问题）和 $\mathbf{d}_i$（其段落），余弦 $c_{ij} = \mathbf{q}_i^\top \mathbf{d}_j$，温度 $\tau$：

$$\ell = -\frac{1}{B} \sum_{i=1}^{B} \log \frac{e^{c_{ii}/\tau}}{\sum_{j=1}^{B} e^{c_{ij}/\tau}}$$

- 一个 $B$ 路交叉熵：每个问题 $B - 1$ 个负例，已经编码。
- 问题与段落的互信息 $I$：$I \geq \log B - \ell$，一个从不超过 $\log B$ 的界。在 $B = 64$ 时，4.16 纳特。

::: {.d2l-note}
候选数目 $B$ 给损失能认证的东西设上限：$\log B$。
:::
:::

::: {.slide title="更靠近 0.3 的负例得到 403 倍的推（A Negative 0.3 Closer Gets 403 Times the Push）"}
[梯度]{.kicker}

$$\frac{\partial \ell}{\partial c_{ij}} = \frac{p_{ij} - \delta_{ij}}{\tau B}, \qquad p_{ij} = \mathrm{softmax}_j(c_{ij}/\tau), \qquad \delta_{ij} = [i = j]$$

- 对正例的拉：$1 - p_{ii}$。对负例的总推：相同。
- 余弦相差 $\Delta$ 的两个负例：权重比 $e^{\Delta/\tau}$。
- $p_{ii} \to 1$：每个权重消失，容易的批停止教学。

@!text-embeddings-infonce-grad

::: {.d2l-note .warn}
低温度把梯度放在最难的负例上，无论真假。
:::
:::

::: {.slide title="随着批量增长，InfoNCE 变成对齐加均匀性（As the Batch Grows, InfoNCE Becomes Alignment Plus Uniformity）"}
[推导]{.kicker}

I. $\ell_i - \log B = -c_{ii}/\tau + \log \frac{1}{B}\sum_j e^{c_{ij}/\tau}$

II. $B \to \infty$：平均变成 $\mathbb{E}_{\mathbf{d}}\, e^{\mathbf{q}_i^\top \mathbf{d}/\tau}$

III. 单位向量：$\mathbf{q}^\top \mathbf{d} = 1 - \tfrac12 \|\mathbf{q} - \mathbf{d}\|^2$；$1/\tau$ 抵消：

$$\ell - \log B \to \underbrace{\frac{1}{2\tau}\mathbb{E}\|\mathbf{q} - \mathbf{d}^+\|^2}_{\text{alignment}} + \underbrace{\mathbb{E}_{\mathbf{q}} \log \mathbb{E}_{\mathbf{d}}\, e^{-\|\mathbf{q} - \mathbf{d}\|^2/(2\tau)}}_{\text{uniformity}}$$

::: {.d2l-note}
只剩两项：一项把对拉到一起，一项把所有向量推开。
:::

*来源：Wang and Isola (2020)。*
:::

::: {.slide title="四个点：相对两侧上两对重合获胜（Four Points: Two Coincident Pairs on Opposite Sides Win）"}
[最小情形]{.kicker}

单位圆上的对 (1, 2) 和 (3, 4)；每个点是一个问题，其段落是它的搭档，因此它也在段落里遇见自己。

| 排布 | 对齐 | $\mathcal{U}_2$ | InfoNCE $- \log 4$，$\tau = 0.05$ | $\tau = 0.5$ |
|---|---|---|---|---|
| 正方形：0°、90°、180°、270° | 2.0 | $-4.4$ | 18.6 | 0.87 |
| 对重合：0°、0°、180°、180° | 0.0 | $-1.1$ | $-0.69$ | $-0.68$ |
| 全部在 0° | 0.0 | 0.0 | 0.0 | 0.0 |

::: {.d2l-note}
正方形：自己在余弦 1，搭档在 0，logit 间隙 20。重合的对：搭档与自己平局，损失 $\log 2$。
:::
:::

::: {.slide title="向量共享一个方向时均匀性无法改善（Uniformity Cannot Improve While the Vectors Share a Direction）"}
[命题]{.kicker}

只在段落上测量（Wang and Isola），对独立段落 $\mathbf{z}, \mathbf{z}'$：$\mathcal{U}_t = \log \mathbb{E}\, e^{-t\|\mathbf{z} - \mathbf{z}'\|^2}$。损失自己的项有 $t = 1/(2\tau)$；我们在 $t = 2$ 测量。

Jensen，$\log \mathbb{E} e^X \geq \mathbb{E} X$，各向异性为 $a$：

$$\mathcal{U}_t \;\geq\; -2t\,(1 - a)$$

原始均值池化：$a = 0.94$，因此 $\mathcal{U}_2 \geq -0.24$；测得 $-0.23$。

::: {.d2l-note}
要把向量散开，训练必须缩短平均向量。
:::
:::

::: {.slide title="20,000 个维基百科对，一轮，一分钟（20,000 Wikipedia Pairs, One Epoch, One Minute）"}
[训练]{.kicker}

- Natural Questions：带维基百科段落的搜索问题；本书测量迁移。
- `query: ` / `passage: ` 前缀，均值池化，$B = 64$，$\tau = 0.05$。
- 学习率 $10^{-4}$，在 300 个留出对上选定。
- 没有任何批把一段文本持有两次：它会成为它自己问题的负例。
- 313 步，一块 RTX 4090 上约 60 s；种子 0、1、2。

损失：3.2 纳特（前十步）到 0.05（后十步）。
:::

::: {.slide title="核对：B = 64 时最终损失 0.05 纳特认证什么？（Check: What Does a Final Loss of 0.05 Nats at B = 64 Certify?）"}
[核对]{.kicker}

界：$I \geq \log B - \ell$。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** $\log 64 - 0.05 \approx 4.11$ 纳特，最多 4.16。模型几乎每次都在 64 个里挑出它的段落，因此 $p_{ii} \approx 1$，梯度权重消失。更难的负例或更大的批量给它更多可学的；那是否有帮助必须被测量。
:::
:::
:::

::: {.slide title="前 5 名挖出负例中有三分之一回答该问题（A Third of the Top-5 Mined Negatives Answer the Question）"}
[难负例]{.kicker}

难负例：模型排得很高、却不是带标签答案的段落。由种子 0 模型挖掘；500 个问题，每个桶一个段落，由 Qwen3-Reranker-0.6B 判定，它把问题和段落一起读（一个模型，不是人）：

| 挖出的排名 | 大概相关 |
|---|---|
| 1 到 5 | 30% |
| 6 到 10 | 10% |
| 11 到 30 | 2% |
| 31 到 50 | 低于 1% |

加上一个来自排名 11 到 50 的负例：一次运行里 Recall@10 +0.03，区间触及 0，并且 128 个候选而不是 64。尚未显示有帮助。

::: {.d2l-note .rule}
在顶部排名之下挖掘，用一个把问题和段落一起读的模型审计，并把增益与种子范围比较。
:::
:::

::: {.slide title="解码器嵌入器在最后一个词元处读取其向量（A Decoder Embedder Reads Its Vector at the Last Token）"}
[Qwen3-Embedding-0.6B]{.kicker}

- 带因果注意力的 Qwen3 解码器，在多得多的对上训练：由更大的 Qwen3 模型写出的弱对，然后带难负例的带标签对，然后检查点的合并。
- **末词元池化**，**左填充**：每一行以一个真实词元结束。
- **查询指令**：`Instruct: {task}\nQuery:{query}`；段落裸着。任务是自由文本。

::: {.d2l-note .warn}
错误的约定不引发错误。池化和填充错误读到错误的词元；指令的效应必须被测量。
:::
:::

::: {.slide title="核对：右填充，最后一个位置。向量读到什么？（Check: Right Padding, Last Position. What Does the Vector Read?）"}
[核对]{.kicker}

一批三个问题，在右侧填充；代码取每一行位置 $T - 1$ 的隐藏状态。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 对每个短于最长者的问题，一个填充词元的状态。通过注意力掩码索引最后一个真实词元，或在左侧填充。
:::
:::
:::

::: {.slide title="对比训练加 70 个点；已发布嵌入器再加约 20（Contrastive Training Adds 70 Points; a Released Embedder About 20 More）"}
[书上的结果]{.kicker}

| 模型 | Recall@1 | Recall@10 | nDCG@10 | 各向异性 |
|---|---|---|---|---|
| BM25 | 0.76 | 0.96 | 0.82 | |
| 原始均值池化 | 0.04 | 0.06 | 0.04 | 0.94 |
| 对比，3 个种子 | 0.36 到 0.41 | 0.73 到 0.78 | 0.50 到 0.53 | 0.52（种子 0） |
| 对比 + 1 个难负例 | 0.42 | 0.80 | 0.56 | |
| Qwen3-Embedding，模型卡任务 | 0.70 | 0.99 | 0.81 | 0.28 |

成对：原始 $\to$ 对比 Recall@10 +0.70，种子散布的 15 倍；对比 $\to$ Qwen3-Embedding +0.23。

::: {.d2l-note .warn}
问题借用其段落的罕见词：这里没有任何嵌入器在第 1 名胜过 BM25。Qwen3-Embedding 也可能在网上读过本书。
:::
:::

::: {.slide title="我们的指令降低第一名；模型卡的没有代价（Our Instruction Lowers the First Ranks; the Card's Costs Nothing）"}
[指令]{.kicker}

Qwen3-Embedding，220 个书问题。相对没有指令的变化，成对，区间跨文档。我们的任务：关于本书的问题；模型卡的：网页搜索查询。

| 指令里的任务 | Recall@1 | MRR@10 | Recall@10 |
|---|---|---|---|
| 我们的任务 | $-0.032$ [$-0.068$, 0.000] | $-0.026$ [$-0.048$, $-0.004$] | $-0.014$ [$-0.028$, 0.000] |
| 模型卡的任务 | +0.005 [$-0.025$, +0.034] | +0.007 [$-0.012$, +0.027] | $-0.005$ [$-0.015$, 0.000] |

模型卡报告指令带来 +1 到 5%。这里两种措辞都不增益：我们的降低第一名，而模型卡的任务在 MRR@10 上领先它 0.033 [0.012, 0.053]。本章从此使用模型卡的任务（`d2l.BOOK_TASK`）。

::: {.d2l-note .rule}
从模型卡的措辞出发，并把任何其他措辞对照没有指令来测试。措辞是一个参数：在训练问题上选择它，绝不要在你报告的那些问题上。
:::
:::

::: {.slide title="训练把随机段落推开得比对更快（Training Spreads Random Passages Apart Faster Than Pairs）"}
[几何]{.kicker}

对各向异性为 $a$ 的单位向量，两个随机段落的均方距离为 $2 - 2a$。对齐：一个问题到其段落的均方距离。

| 模型 | 问题到其段落 | 两个随机段落 | 比值 |
|---|---|---|---|
| 原始均值池化 | 0.19 | 0.12 | 0.6 |
| 对比，种子 0 | 0.60 | 0.96 | 1.6 |
| Qwen3-Embedding | 0.61 | 1.43 | 2.4 |

::: {.d2l-note}
训练也把对推开了，但无关段落推开得多得多。检索依赖这个比值。
:::
:::

::: {.slide title="Int8 没有可测损失；1,024 个符号胜过 32 个浮点数（Int8 Loses Nothing Measurable; 1,024 Signs Beat 32 Floats）"}
[更小的向量]{.kicker}

| Qwen3-Embedding 存储为 | 字节 | Recall@10 | 每 $10^8$ 的 GB |
|---|---|---|---|
| float32，1,024 个坐标 | 4,096 | 0.99 | 410 |
| int8，1,024 | 1,024 | 0.99 | 102 |
| float32，前 128 | 512 | 0.92 | 51 |
| float32，前 32 | 128 | 0.68 | 12.8 |
| 二值 + 重打分，1,024 | 128 | 0.98 | 12.8 |

::: {.d2l-note}
在相等字节下，许多粗糙坐标的排序远好于少数精确坐标。
:::
:::

::: {.slide title="符号估计夹角；重打分恢复查询的幅度（Signs Estimate Angles; Rescoring Restores the Query's Magnitudes）"}
[二值向量]{.kicker}

- 随机方向 $\mathbf{r}$：$P(\mathrm{sign}\,\mathbf{r}^\top\mathbf{a} \neq \mathrm{sign}\,\mathbf{r}^\top\mathbf{b}) = \theta/\pi$。
- 汉明距离：XOR 和人口计数。它忽略幅度。
- 重打分：按汉明取前 100，按 float 查询 $\cdot$ 段落符号重新排序。段落保持一个比特。

| 模型 | float | 二值 + 重打分 |
|---|---|---|
| 对比，普通 | 0.76 | 0.72 |
| 对比，Matryoshka | 0.74 | 0.72 |
| Qwen3-Embedding | 0.99 | 0.98 |

::: {.d2l-note}
在 1/32 的字节下损失约 1 到 4 个点。
:::
:::

::: {.slide title="Matryoshka 训练在它被训练的地方有帮助，在本书上没有（Matryoshka Training Helps Where It Was Trained, Not on the Book）"}
[截断]{.kicker}

$\ell_{\textrm{MRL}}$：在前 $k$ 个坐标上、重新归一化后的 InfoNCE 的均值，对 $k \in \{768, 512, 256, 128, 64\}$。

| 768 中的前 $k$ 个 | NQ，普通 | NQ，Matryoshka | 书，普通 | 书，Matryoshka |
|---|---|---|---|---|
| 64 | 0.91 | 0.92 | 0.60 | 0.58 |
| 32 | 0.76 | 0.83 | 0.41 | 0.40 |
| 16 | 0.51 | 0.62 | 0.14 | 0.16 |

::: {.d2l-note}
在留出的 Natural Questions 上：32 和 16 时 +8 和 +11 个点，区间不含 0。在书上：在噪声之内，即便其段落被截到训练的 160 个词元。长度不是原因。
:::
:::

::: {.slide title="排行榜平均并不选择你的嵌入器（A Leaderboard Average Does Not Choose Your Embedder）"}
[选择]{.kicker}

- MTEB 对许多任务和语言取平均；一个领域是一小部分。
- 自己构建：关于你的文档的几百个问题，最好由没有刚刚读过答案的人写出，以及一个 BM25 下限。
- 用成对差、跨文档的区间和种子范围来比较。
- 在书上，嵌入器在十名之内找到更多（没有指令时 Recall@10 +0.04，带模型卡任务时 +0.03；区间不含 0）。在第 1 名二者持平，而一旦加上我们起初的措辞，BM25 领先。两者都保留，嵌入器用 int8 或二值 + 重打分。

::: {.d2l-note .rule}
库加载模型的池化和提示。对照模型卡核对它们。
:::
:::

::: {.slide title="核对：一亿个段落作为 1,024 比特向量。多少 GB？（Check: A Hundred Million Passages as 1,024-Bit Vectors. How Many GB?）"}
[核对]{.kicker}

Qwen3-Embedding，二值：每个坐标一个比特，$10^8$ 个段落。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 1,024 比特是 128 字节，而 $128 \times 10^8$ 字节是 12.8 GB，对照 float32 下的 410 GB。带重打分时，Recall@10 保持在 0.99 中的 0.98。
:::
:::
:::

::: {.slide title="收束（Recap）"}
[收束]{.kicker}

- 原始均值池化：Recall@10 0.06；BM25 0.96。平均余弦 0.94 = 平均向量的平方长度；去掉它没有帮助。
- InfoNCE：$B - 1$ 个免费负例，$\log B$ 天花板，梯度权重 $e^{\Delta/\tau}$；大批量极限 = 对齐 + 均匀性。
- 20,000 个对，一分钟：Recall@10 +0.70。重排序器称前 5 名挖出段落的 30% 是答案：在它们之下挖掘。
- Qwen3-Embedding：0.99，可能读过本书；128 字节时 0.98。我们起初的指令措辞使 MRR@10 损失 0.03；模型卡的没有代价，本章使用它。

**下一节：** 对 5,324 个段落，一次平坦扫描就是一次矩阵乘积。数百万个段落，以及关于精确标识符的问题，需要一个索引和旁边的一个词索引。
:::
