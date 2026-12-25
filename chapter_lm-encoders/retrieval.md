# 稀疏、稠密与近似检索（Sparse, Dense and Approximate Retrieval）
:label:`sec_lm_retrieval`

在 :numref:`sec_lm_text_embeddings` 结束时，我们有一个嵌入器，它把回答关于本书几乎任何问题的段落放进十个最近的之中。我们用最简单的办法找到那些段落：把问题的向量与每个段落的向量比较，对一本书就是一次矩阵乘积。还剩两个疑虑。同样的乘积能否服务于一座图书馆，那里每个问题都要读每个存下的向量？而一个点名某个函数的问题，例如 `load_array`，又如何？一个向量记录一段文字讲的是什么，它可能偏好一段只是讨论该主题的文字。

搜索引擎在神经网络之前很久就遇到了这两个问题。对精确的词，它们建了词索引，为每个词列出包含它的段落，并用 BM25 给那些段落排序。BM25 是 1990 年代中期的一条规则，至今仍是 Lucene 搜索库的默认。对规模，它们放弃了精确性：一个*近似最近邻*（approximate nearest-neighbor）索引只看一小部分向量，并接受它有时会漏掉最近的那一个。我们已经遇见过 BM25，作为 :numref:`sec_lm_text_embeddings` 的下限，它找到了 96% 的问题；本节把它打开。

两个旧答案仍然成立。词索引和向量索引在不同的问题上失败，因此一个好的检索器两者都保留，合并它们的排序，并让一个更慢的模型重排前几名。对一个大集合，近似索引用一点召回率换来大量速度和内存。我们构建每一块，并以本部分其余部分所调用的检索器收尾。

四个设置单元先来，第一次阅读可以跳过它们。它们钉住本章的嵌入器 Qwen3-Embedding-0.6B，以及把问题和段落一起读的 Qwen3-Reranker-0.6B。需要数分钟才能算出的结果连同其设置一起存储；设置 `D2L_RERUN` 会重新生成它们。

```{.python .input #retrieval-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #retrieval-extras}
%%tab pytorch
import bm25s
import collections
import faiss
import hashlib
import json
import os
import pandas as pd
import platform
import pytrec_eval
import re
import time
import transformers
import warnings
```

```{.python .input #retrieval-config}
%%tab pytorch
EMB, RERANKER = d2l.DEFAULT_EMBEDDER, 'Qwen/Qwen3-Reranker-0.6B'
GPU = torch.cuda.is_available()
SMALL = not GPU  # the CPU path: fewer questions embedded and reranked live
DTYPE, DEVICE = (torch.bfloat16, 'cuda') if GPU else (torch.float32, 'cpu')
ARTIFACTS = {  # name: (stored key, the file a regeneration writes)
    'ret-stress-emb': ('lm-enc-r3-stress-emb-v1', 'lm-enc-r3-stress-emb.npz'),
    'ret-rerank': ('lm-enc-ret-rerank-v2', 'lm-enc-ret-rerank.json'),
    'ret-ann': ('lm-enc-ann-v1', 'lm-enc-ann.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)
assert GPU or not RERUN & {'ret-stress-emb', 'ret-rerank'}, \
    'encoding and reranking for a regeneration need a GPU'
K_RRF, DEPTH = 60, 100  # fusion constant; candidates kept per retriever
RR_DEPTHS, RR_MAX_LEN, RR_BATCH = (20, 100), 1024, 32  # reranked prefixes
RR_LIVE = None if GPU else 8  # dev questions reranked live (None: all)
N_TUNE_DENSE = None if GPU else 1_000  # train questions embedded for fusion
BM25_GRID = dict(k1=(0.9, 1.2, 1.5, 2.0), b=(0.4, 0.75, 0.9),
                 split_identifiers=(True, False))
LAMBDAS = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)  # dense weight
STRESS_N = None  # all; 20_000 is the reduced path for small machines
N_NQ_QUERIES, N_WARM, BUILD_THREADS = 1_000, 100, 8
NLIST = 1024 if STRESS_N is None else 128  # IVF cells: about sqrt(16 N)
NPROBES = (1, 2, 4, 8, 16, 32, 64)
PQ_MS, PQ_SEEDS = (64, 32), (0, 1, 2)  # sub-vectors; k-means seeds
HNSW_M, EF_CONSTRUCTION, EF_SEARCHES = 32, 200, (16, 32, 64, 128, 256)
QUERY = d2l._EMBEDDERS[EMB]  # pooling, padding side, query format
NQ_TASK = ('Given a web search query, retrieve relevant passages that '
           'answer the query')  # the model card's task for web questions
REV = {m: d2l.HF_ENCODER_REVISIONS[m] for m in (EMB, RERANKER)}
faiss.omp_set_num_threads(BUILD_THREADS)  # builds; timed searches use one
CONFIG = {  # what each result is made with; reading it checks this
    'ret-stress-emb': dict(model=EMB, revision=REV[EMB],
                           corpus=d2l.R3_VERSION, nq_skip=20_000,
                           n_queries=N_NQ_QUERIES, task=NQ_TASK, max_len=512),
    'ret-rerank': dict(model=RERANKER, revision=REV[RERANKER], embedder=EMB,
                       embedder_revision=REV[EMB], corpus=d2l.R3_VERSION,
                       bm25=d2l.BookRetriever.BM25_PARAMS, k_rrf=K_RRF,
                       depths=RR_DEPTHS, max_len=RR_MAX_LEN, batch=RR_BATCH,
                       instruction=d2l.BOOK_TASK, view='dense'),
    'ret-ann': dict(stress=ARTIFACTS['ret-stress-emb'][0], n=STRESS_N,
                    nlist=NLIST, nprobes=NPROBES, pq_ms=PQ_MS, seeds=PQ_SEEDS,
                    hnsw=(HNSW_M, EF_CONSTRUCTION), ef=EF_SEARCHES,
                    queries=N_NQ_QUERIES, threads=BUILD_THREADS)}
# The chunk vectors (ret-stress-emb, ret-rerank) and the dev questions
# (ret-rerank) these results depend on are added as sha1s once loaded.

def result_path(name):
    """The file this run regenerates for name, else the stored one."""
    key, file = ARTIFACTS[name]
    return d2l.lm_artifact(key, file if name in RERUN else None)

def read_result(name, strict=True):
    """The results of name, checked against this notebook's settings; with
    strict=False, None when they were made with other settings."""
    with open(result_path(name)) as f:
        result = json.load(f)
    if result['config'] == json.loads(json.dumps(CONFIG[name])):
        return result
    assert not strict, f'{name} was made with other settings: D2L_RERUN={name}'
    return None

def write_result(name, **fields):
    """Write a regenerated result with its settings and machine."""
    def write(path):
        with open(path, 'w') as f:
            json.dump(dict(config=CONFIG[name], machine=machine(), **fields),
                      f)
    d2l.lm_save_rerun(ARTIFACTS[name][1], write)

def machine():
    """CPU, cores, load, threads and GPU: the timings depend on them."""
    try:
        with open('/proc/cpuinfo') as f:
            cpu = next(l.split(':', 1)[1].strip() for l in f
                       if l.startswith('model name'))
    except (OSError, StopIteration):
        cpu = platform.processor() or platform.machine()
    gpu = 'none'
    if GPU:
        free, total = torch.cuda.mem_get_info()
        gpu = (f'{torch.cuda.get_device_name()}, {(total - free) / 2**30:.1f}'
               f' of {total / 2**30:.0f} GiB in use')
    return dict(cpu=cpu, cores=os.cpu_count(), load=os.getloadavg()[0],
                torch_threads=torch.get_num_threads(),
                faiss_threads=faiss.omp_get_max_threads(), gpu=gpu)

print(pd.DataFrame({'model': [EMB, RERANKER], 'revision': [
    REV[m][:12] for m in (EMB, RERANKER)]}, index=['embedder', 'reranker']))
print(f'GPU: {GPU}; regenerating: {", ".join(sorted(RERUN)) or "none"}')

def show_machine(m, threads=True):
    """Print machine() in two lines; threads: the counts set now."""
    print(f'{m["cpu"]}, {m["cores"]} cores, load {m["load"]:.1f}' + (
        f'; threads: torch {m["torch_threads"]}, Faiss {m["faiss_threads"]}'
        if threads else '') + f'\nGPU: {m["gpu"]}')

show_machine(machine(), threads=False)  # the counts are set where they run
print(f'threads: {BUILD_THREADS} for each Faiss build, one for each timed '
      'search')

def signflip_p(d, cluster, n=10_000):
    """Two-sided sign-flip p-value of the mean of the per-document mean
    differences: each document's mean keeps or flips its sign at random."""
    m = np.array([d[cluster == c].mean() for c in np.unique(cluster)])
    flips = np.random.default_rng(0).choice([-1.0, 1.0], (n, len(m)))
    return np.mean(np.abs(flips @ m) >= abs(m.sum()) - 1e-12)

def boot(a, b=None, cluster=None):
    """Mean of per-question scores a (or of a - b, paired) with its 95%
    interval, documents resampled. Marked *: fewer than 100 questions or
    30 documents; with fewer than 30 documents, questions are resampled (an
    interval that ignores the documents' correlation: likely too narrow),
    and a paired difference gets a document-level sign-flip p. cluster:
    each question's document, by default that of the dev questions."""
    cluster = CLUSTER if cluster is None else cluster
    by_doc = len(set(cluster)) >= 30
    with warnings.catch_warnings():  # few items: the * and the note say so
        warnings.simplefilter('ignore')
        r = (d2l.bootstrap_ci(a, cluster=cluster if by_doc else None)
             if b is None else d2l.paired_bootstrap(
                 a, b, cluster=cluster if by_doc else None))
    f = '.3f' if b is None else '+.3f'
    out = f'{r.mean:{f}} [{r.ci[0]:{f}}, {r.ci[1]:{f}}]'
    if by_doc and len(a) >= 100:
        return out
    if by_doc or b is None:
        return out + '*'
    p = signflip_p(np.asarray(a, float) - np.asarray(b, float), cluster)
    return out + f'* (sign-flip p {p:.3f}, {len(set(cluster))} documents)'
```

```{.python .input #retrieval-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-book-r3-v1'] = (  # book commit 098bf463, corpus r3.1
    d2l.LM_DATA_URL + 'lm-book-r3-v1.zip',
    '0b7f11e044a4838139ac02dffb6e2d7eb32b48b8')
d2l.DATA_HUB['lm-enc-r3-emb-qwen3emb06b-sec512-v1'] = (  # float16, dense view
    d2l.LM_DATA_URL + 'lm-enc-r3-emb-qwen3emb06b-sec512-v1.npy',
    '5bf63b97609399841b4fcd925734b98327634b91')
d2l.DATA_HUB['lm-enc-r3-stress-emb-v1'] = (  # D2L_RERUN=ret-stress-emb
    d2l.LM_DATA_URL + 'lm-enc-r3-stress-emb-v1.npz',
    'f9fbf41eba47b50a034ee5d7f0a6fa33f28c26a1')
d2l.DATA_HUB['lm-enc-ret-rerank-v1'] = (  # D2L_RERUN=ret-rerank
    d2l.LM_DATA_URL + 'lm-enc-ret-rerank-v1.json',
    '93299ee93a052d3e21f4ed49d8b259400382dc81')
d2l.DATA_HUB['lm-enc-ret-rerank-v2'] = (  # v1 with the model card's task
    d2l.LM_DATA_URL + 'lm-enc-ret-rerank-v2.json',
    '4ff13c3c0493e15313feda407b0dc20680539014')
d2l.DATA_HUB['lm-enc-ann-v1'] = (  # D2L_RERUN=ret-ann, AMD EPYC 7502
    d2l.LM_DATA_URL + 'lm-enc-ann-v1.json',
    'aadf07c143fa936ca556c105644c35052c30bf18')
```

在构建任何东西之前，我们在本书问题集的 220 个可回答开发问题上，单独跑 BM25 和单独跑嵌入器，并问回答该问题的段落是否在前十名之中。`d2l.BookRetriever`，即本节收尾的检索器，已经在库里并提供两者；`d2l.book_qa` 加载问题，`d2l.gold_chunk_ids` 标出回答每个问题的块（:numref:`sec_lm_rag` 展示两者）。在全部问题上计数，两个检索器出来很接近。它们是否在同样的问题上成功？

```{.python .input #retrieval-opening}
%%tab pytorch
RET = d2l.BookRetriever()  # BM25 and the embedder over the book corpus
FULL = RET.corpus
DEV = d2l.book_qa('dev', answerable=True)
QUESTIONS = [q['question'] for q in DEV]
GOLD = [d2l.gold_chunk_ids(q, FULL) for q in DEV]
CLUSTER = np.array([q['gold_spans'][0]['doc_id'] for q in DEV])
IDENT = np.array(['identifier' in q['flags'] for q in DEV])

HITS = {m: RET.search_batch(QUESTIONS, k=10, mode=m)
        for m in ('bm25', 'dense')}
FOUND = {m: d2l.retrieval_metrics([[h.chunk_id for h in hits] for hits in H],
                                  GOLD, ks=(10,))['recall@10']
         for m, H in HITS.items()}
RET.release()  # the query encoder leaves the GPU; the chunk vectors stay
print(f'{len(DEV)} dev questions; Recall@10: BM25 {boot(FOUND["bm25"])}, '
      f'dense {boot(FOUND["dense"])}')
print(f'found by exactly one: '
      f'{boot((FOUND["bm25"] != FOUND["dense"]).astype(float))}; BM25 alone '
      f'{(FOUND["bm25"] > FOUND["dense"]).sum():.0f}, dense alone '
      f'{(FOUND["dense"] > FOUND["bm25"]).sum():.0f}')
for win, lose in (('bm25', 'dense'), ('dense', 'bm25')):
    i = next(i for i in range(len(DEV))
             if FOUND[win][i] > FOUND[lose][i])  # the first one
    d2l.print_wrapped(f'\nfound by {win} alone ({DEV[i]["qid"]}'
                      f'{", identifier" if IDENT[i] else ""}): '
                      f'{QUESTIONS[i]}', width=96)
    for m in ('bm25', 'dense'):
        rank = next((h.rank for h in HITS[m][i] if h.chunk_id in GOLD[i]),
                    None)
        print(f'  {m}: first relevant chunk at rank {rank or "> 10"}')
```

它们并不。嵌入器在 0.99 的问题上成功，BM25 在 0.96，差距约 3 个点，然而在 220 个里的 11 个，即 5%，恰好只有其中一个成功：BM25 单独成功 2 个，嵌入器单独成功 9 个。该单元打印每一种的第一个问题。

第一个就是上面让我们担心的情形：一个点名某个函数的问题。它问注意力章的 `softmax_weights` 在把得分乘以 `scale` 之后返回什么，而 BM25 匹配那个罕见名字，把持有该函数的段落排在第一。嵌入器把问题读成关于注意力得分及其尺度，它确实如此，并用该主题的段落填满它的前十名，其中两个来自持有该函数的那个小节；带代码本身的块并不在其中。第二个问题问准确率如何被 “computed”，而其段落写的是 “calculated based on correctness ... for all the pixels”，一种嵌入器看穿了的释义，把该段落排在第一，而词计数没有。一个检索器匹配词，另一个匹配主题，并且各自在对方不会被愚弄的地方被愚弄。

## 作为语料库的本书（The Book as a Corpus）
:label:`subsec_lm_book_corpus`

本章每一个检索数字都在一个集合上测量。它如何建成的多数细节可以忘掉；有两件不能忘：它留下书的哪一部分，以及它如何划分文档。

### 内容与清理（Contents and Cleaning）

语料库是本书在其源的一次提交上的样子。语言模型部分被排除：它的笔记本持有在这份语料库上的实验的问题、答案和结果，而一个能读到它们的检索器会通过检索问题本身来作答。阁楼、本部分所取代的两个较旧自然语言章，以及书首，也都被留下。每份源文件在这些清理规则下变成一份文档：

- 每个多框架单元只保留 PyTorch 代码，因此代码不会出现多次；
- 幻灯片、练习以及几乎只有导入的单元被切掉；
- 交叉引用变成它们指向的标题，引用被去掉，使得一个块读起来像文本；
- 数学留在文本里，但从词索引所读的那份副本里去掉。

未展示的库函数应用这些规则，并把每份文档切成检索器所排序的*块*（chunks）。训练、开发和测试问题的划分按文档进行，按每章之内其名称的哈希，因此没有任何训练问题是从开发或测试文档起草的。

```{.python .input #retrieval-book-corpus-def}
%%tab pytorch
#@save
def book_corpus(chunking='sections', *, size=256, overlap=0, source='hub',
                root=os.path.join('..', 'data', 'lm')):
    """The book corpus (artifact lm-book-r3-v1) under one chunking:
    'sections' (structure-aware, up to 512 tokens) or 'fixed' (windows of
    size tokens sharing overlap tokens: 256 and 0 or 64 are shipped). With
    source='local' it is rebuilt in memory from the git checkout named by
    the environment variable D2L_BOOK_ROOT."""
    tag = 'sec512' if chunking == 'sections' else f'fix{size}o{overlap}'
    if tag not in ('sec512', 'fix256o0', 'fix256o64'):
        raise ValueError(f'no shipped chunking {chunking!r} with size '
                         f'{size} and overlap {overlap}')
    if source == 'local':
        import transformers
        rev = d2l.HF_REVISIONS[d2l.R3_TOKENIZER]
        tok = transformers.AutoTokenizer.from_pretrained(d2l.R3_TOKENIZER,
                                                         revision=rev)
        manifest, docs, chunks = d2l._r3_local(os.environ['D2L_BOOK_ROOT'],
                                                tok, rev)
        if 'lm-book-r3-v1' in d2l.DATA_HUB:  # what changed since the release
            shipped = d2l._r3_read_zip(d2l.download_keyed(
                'lm-book-r3-v1', root), ())[0]['files']
            drift = sorted(set(shipped.items()) ^ set(
                manifest['files'].items()))
            if drift:
                print(f'warning: {len({d for d, _ in drift})} files differ '
                      f'from the registered corpus')
        chunks = chunks[tag]
    else:
        path = d2l.download_keyed('lm-book-r3-v1', root)
        manifest, docs, chunks = d2l._r3_read_zip(path, (tag,))
        chunks = chunks[tag]
    if manifest['corpus_version'] != d2l.R3_VERSION:
        raise ValueError(
            f'{manifest["corpus_version"]} is not corpus version '
            f'{d2l.R3_VERSION}: delete {root}/lm-book-r3-v1 and download again')
    return d2l.BookCorpus(manifest, docs, chunks, tag)
```

下一个单元打印语料库清单所记录的内容，以及一个块。

```{.python .input #retrieval-corpus}
%%tab pytorch
FIXED = d2l.book_corpus('fixed', size=256, overlap=64)
m = FULL.manifest
print(f'book commit {m["book_commit"][:8]}, corpus {FULL.version}: '
      f'{m["counts"]["docs"]} documents, ' + ', '.join(
          f'{m["counts"]["docs_" + s]} {s}' for s in ('train', 'dev', 'test')))
print('chunks: ' + ', '.join(f'{m["counts"]["chunks_" + t]:,} {t}'
                             for t in m['chunking']))
print('sec512 tokens per chunk, quantiles:\n   ',
      m['token_quantiles']['sec512'])
print(f'{m["unresolved_refs"]["count"]} references to labels outside the '
      f'corpus')
print(pd.DataFrame(m['excluded']).groupby('reason').agg(
    directories=('directory', 'size'), files=('files', 'sum')))
c = FULL['sec512:chapter_transformers/kv-cache#001']
print(f'\n{c["id"]}\n{" > ".join(c["heading_path"])}\ncharacters '
      f'{c["char_start"]}-{c["char_end"]}, {c["n_tokens"]} tokens, '
      f'{c["kind"]}\n{c["text"][:300]} ...')
assert all(c['text'] == FIXED.docs[c['doc_id']]['text'][
    c['char_start']:c['char_end']] for c in FIXED.chunks)
```

语料库持有 232 份文档，168 份用于训练，开发和测试各 32 份。默认分块做出 5,324 个至多 512 个词元的块，中位数 364，即 :numref:`sec_lm_text_embeddings` 所搜索的那些段落。清单还按原因计数被留下的目录，以及 19 个目标落在语料库之外的交叉引用。诸如 `sec512:chapter_transformers/kv-cache#001` 的 id 点名分块、文档和位置，因此一个存储的结果可以点名块而不带它们的文本。每个块以三种*视图*（views）被读，即为一位读者准备的其文本副本：`display` 给作答的语言模型，`dense`（代码单元在 30 行后截断）给嵌入器，以及 `sparse`，去掉那些 LaTeX 会用诸如 `mathbf` 的词元填满词索引的数学。

一份文档应当如何切开？*节块*（section chunks）在其标题下打包整段、列表、方程和代码单元，直到 512 个词元。*固定窗口*（fixed windows）一次取 256 个词元，这里与下一个窗口共享 64 个，无论边界落在何处。本节检索节块；窗口留给 :numref:`sec_lm_rag`，它比较语言模型如何从每一种作答。我们用两种方式切开一章引言。

```{.python .input #retrieval-chunking-demo}
%%tab pytorch
tok = transformers.AutoTokenizer.from_pretrained(
    d2l.R3_TOKENIZER, revision=d2l.HF_REVISIONS[d2l.R3_TOKENIZER])
doc = FULL.docs['chapter_generative-adversarial-networks/index']
for name, chunks in (
        ('sections', d2l.chunk_sections(doc, tok)),
        ('fixed, 256 tokens, 64 shared', d2l.chunk_fixed(
            doc, tok, size=256, overlap=64, tag='fix256o64'))):
    print(f'{name}: {len(chunks)} chunks of {doc["n_tokens"]} tokens')
    for c in chunks:
        print(f'  {c["id"]}\n      chars {c["char_start"]:4d}-'
              f'{c["char_end"]:4d}  {c["n_tokens"]:3d} tokens  '
              f'{c["text"][:28]!r}')
assert [(c['char_start'], c['char_end']) for c in d2l.chunk_sections(
    doc, tok)] == [(c['char_start'], c['char_end']) for c in FULL.chunks
                   if c['doc_id'] == doc['doc_id']]
```

节分块器把引言的文本及其资源列表作为两个块返回。四个窗口里有三个从句子中间开始。

### 测量检索（Measuring Retrieval）

问题和度量就是 :numref:`sec_lm_text_embeddings` 的那些，决定相关性的规则也是，只是用块代替段落：若一个块覆盖至少一个回答片段的一半，或该块至少有一半落在一个回答片段之内，该块就相关。因为规则双向工作，它同样对待落在长片段里的短块，以及围着短片段的长块。:numref:`tab_lm_ret_metrics` 收集这些度量以供查阅。

:一个问题的一份排序列表的度量；报告的值是对问题的平均。$r$ 是第一个相关块的排名，$\mathrm{rel}_i$ 在排名 $i$ 的块相关时为 1，否则为 0。
:label:`tab_lm_ret_metrics`

| 度量 | 一个问题的值 | 奖励 |
|:--|:--|:--|
| Recall@$k$ | 若 $r \le k$ 则为 1，否则为 0 | 前 $k$ 个块里有一个答案 |
| MRR@10 | 若 $r \le 10$ 则为 $1/r$，否则为 0 | 第一个相关块靠近顶部 |
| nDCG@10 | $\sum_{i \le 10} \mathrm{rel}_i / \log_2(i + 1)$，除以其在最佳次序下的值 | 每个相关块都靠近顶部 |

Recall@$k$，`trec_eval` 工具称之为 success@$k$，对一个把前 $k$ 个块交给语言模型的系统最要紧；nDCG@10 对一个早早停下的读者要紧。Recall@10 也随块的大小增长，因此它不能比较分块方式。

三个小问题用手核对定义，并用 `pytrec_eval`，即 `trec_eval` 的 Python 绑定，核对我们的 `d2l.retrieval_metrics`。问题 0 有一个相关块，在排名 3：Recall@1 为 0，Recall@5 为 1，MRR 为 $1/3$，nDCG@10 为 $1/\log_2 4 = 0.5$。问题 1 有两个，在排名 1 和 4；它的 nDCG@10 值得在往下读之前算一算。问题 2 的块没有被检索到，每个度量都是 0。

```{.python .input #retrieval-metrics-demo}
%%tab pytorch
ranked = [list('abcde'), list('fghij'), list('klmno')]
gold = [{'c'}, {'f', 'i'}, {'z'}]  # the third query's chunk is missed
ours = d2l.retrieval_metrics(ranked, gold, ks=(1, 5))
qrel = {f'q{i}': {d: 1 for d in g} for i, g in enumerate(gold)}
run = {f'q{i}': {d: float(5 - j) for j, d in enumerate(r)}
       for i, r in enumerate(ranked)}
ref = pytrec_eval.RelevanceEvaluator(
    qrel, {'success.1,5', 'recip_rank', 'ndcg_cut.10'}).evaluate(run)
table = pd.DataFrame({
    'Recall@1': ours['recall@1'], 'Recall@5': ours['recall@5'],
    'MRR@10': ours['mrr@10'], 'nDCG@10': ours['ndcg@10'],
    'trec_eval': [', '.join(f'{ref[q][k]:.3f}' for k in (
        'success_1', 'success_5', 'recip_rank', 'ndcg_cut_10'))
                  for q in qrel]}, index=list(qrel))
print(table.round(3))
for i, q in enumerate(qrel):
    assert np.allclose([ours[k][i] for k in ('recall@1', 'recall@5', 'mrr@10',
                                             'ndcg@10')], [ref[q][k] for k in (
        'success_1', 'success_5', 'recip_rank', 'ndcg_cut_10')])
```

问题 1 的 nDCG@10 是 $(1 + 1/\log_2 5)/(1 + 1/\log_2 3) = 0.877$，低于 1，因为它的第二个块坐在排名 4 而不是 2。两列相符，该单元断言这一点。

## 词索引与 BM25（Word Indexes and BM25）
:label:`subsec_lm_bm25`

找到一段文字的最古老办法印在每本教科书的后面：一个索引，为每个词列出它出现的页。搜索引擎的词索引做同样的事，并加上一条规则，决定先读哪些页。

### 倒排索引（The Inverted Index）

把索引写成矩阵 $\mathbf{W}$，词表的每一项一行，每个块一列，并且仅当项 $t$ 出现在块 $d$ 里时 $W_{td} > 0$。按行存成稀疏矩阵，第 $t$ 行列出包含 $t$ 的块。一个块是一列词；索引把这一点反过来，变成每个词一列块，因此得名*倒排索引*（inverted index）。若 $\mathbf{n}$ 计数每一项在问题里出现多少次，全部块的得分就是一次稀疏乘积，$\mathbf{n}^\top \mathbf{W}$，它只触及问题各项的那些行：一个十个词的问题读十个列表，并让索引的其余部分不动，无论语料库多大。

在一本技术书里，什么算一项需要小心。`bm25_tokenize` 保留小写的词和数字，不做词干还原。一个标识符被整段保留，也在点、下划线和大小写处切开：`d2l.book_corpus` 也产出 `d2l`、`book` 和 `corpus`，而 `BookRetriever` 产出 `book` 和 `retriever`。一个只点名标识符一部分的问题仍然能匹配。

```{.python .input #retrieval-bm25-tokenize}
%%tab pytorch
#@save
def bm25_tokenize(text, split_identifiers=True):
    """Lower-cased words and numbers of text; an identifier such as
    d2l.book_corpus or BookRetriever also gives its parts (d2l, book,
    corpus; book, retriever) when split_identifiers is set."""
    out = []
    for tok in re.findall(r'\w+(?:\.\w+)*', text):
        out.append(tok.lower())
        if not split_identifiers or re.fullmatch(r'[\d.]+', tok):
            continue
        parts = []
        for p in re.split(r'[._]+', tok):
            if re.search(r'[a-z][A-Z]|[A-Z][A-Z][a-z]', p):  # camelCase
                parts += re.findall(r'[A-Z]+(?![a-z])|[A-Z]?[a-z0-9]+|\d+', p)
            elif p:
                parts.append(p)
        if len(parts) > 1:
            out += [p.lower() for p in parts]
    return out
```

### BM25 得分（The BM25 Score）

哪些数进入 $\mathbf{W}$？出现在少数块里的词，比出现在全部块里的词说得更多。一个把某个词用了五次的块，比用了一次的块更关于它，但并不是五倍。而一个长块碰巧包含许多词。BM25 把每一条直觉变成一个因子：

$$
W_{td} = \mathrm{idf}(t)\, \frac{\mathrm{tf}_{td}}{\mathrm{tf}_{td} + k_1 \left(1 - b + b\, |d| / \overline{|d|}\right)}, \qquad \mathrm{idf}(t) = \log\left(1 + \frac{N - \mathrm{df}_t + 0.5}{\mathrm{df}_t + 0.5}\right).
$$
:eqlabel:`eq_lm_bm25`

这里 $\mathrm{tf}_{td}$ 计数项 $t$ 在块 $d$ 里的次数，$|d|$ 是块的长度，$\overline{|d|}$ 是平均长度，$N$ 是块的数目，$\mathrm{df}_t$ 是包含 $t$ 的块数。一个块的得分把问题各项上的 $W_{td}$ 加起来。

几个数字显示每个因子做什么。对一个平均长度的块，那个分数是 $\mathrm{tf}/(\mathrm{tf} + k_1)$：在 $k_1 = 1.2$ 时，一次出现贡献 idf 的 0.45，两次 0.63，五次 0.81，并且无论重复多少次都不超过整个 idf。参数 $b$ 随长度缩放 $k_1$：在 $b = 0.75$ 时，一个两倍于平均长度的块面对 $1.2 \times 1.75 = 2.1$，一次出现贡献 0.32。在书的 5,324 个块里，出现在一个块里的项有 idf $\log(1 + 5323.5/1.5) \approx 8.2$，出现在一半块里的项 $\log 2 \approx 0.69$。对数里的 1，Lucene 的选择，使一个非常常见的项的权重不会变成负的。

公式看起来比它实际更琐碎：它的常数是约定，而要记住的是那三条直觉。那个分数本身是一条简单曲线，代替一个粗糙模型，其中词的计数服从两个泊松分布之一，取决于文档是否关于该词 :cite:`Robertson.Zaragoza.2009`。这么简单的公式仍然难以击败，说明在像本书这样的文本上，回答一个问题的段落通常与问题最罕见的词共享。

```{.python .input #retrieval-bm25-def}
%%tab pytorch
#@save
class BM25Index:
    """BM25 over tokenized documents: W[t, d] = idf(t) tf / (tf + k1 (1 - b
    + b |d| / avgdl)) with Lucene's idf log(1 + (N - df + 0.5) / (df +
    0.5)), stored as a sparse matrix; a query's scores are the sum of the
    rows of its tokens."""
    def __init__(self, docs_tokens, k1=1.2, b=0.75, idf='lucene'):
        from scipy import sparse
        if idf != 'lucene':
            raise ValueError("only idf='lucene' is implemented")
        self.k1, self.b, self.vocab = k1, b, {}
        rows, cols = [], []
        for d, toks in enumerate(docs_tokens):
            for t in toks:
                rows.append(self.vocab.setdefault(t, len(self.vocab)))
                cols.append(d)
        N, V = len(docs_tokens), len(self.vocab)
        tf = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                               shape=(V, N))  # duplicates are summed
        tf.sum_duplicates()
        self.doc_len = np.array([len(t) for t in docs_tokens], dtype=float)
        df = np.diff(tf.indptr)
        self.idf = np.log1p((N - df + 0.5) / (df + 0.5))
        norm = k1 * (1 - b + b * self.doc_len / self.doc_len.mean())
        tf.data = (np.repeat(self.idf, df) * tf.data
                   / (tf.data + norm[tf.indices]))
        self.W = tf  # (vocabulary, documents)

    def scores(self, query_tokens):
        """BM25 score of every document (a repeated token counts twice)."""
        ids = [self.vocab[t] for t in query_tokens if t in self.vocab]
        if not ids:
            return np.zeros(self.W.shape[1])
        return np.asarray(self.W[ids].sum(axis=0)).ravel()

    def search(self, query_tokens, k):
        """Indices and scores of the k best documents, best first."""
        s = self.scores(query_tokens)
        ids = np.argsort(-s, kind='stable')[:k]
        return ids, s[ids]
```

我们对照 `bm25s` 核对 `BM25Index`，`bm25s` 是一个快速 BM25 库，其 `lucene` 变体计算 :eqref:`eq_lm_bm25`。我们给它我们的词元，使得只比较打分，并用两种方式给 200 个训练问题打分。

```{.python .input #retrieval-bm25-oracle}
%%tab pytorch
TOKENS = {s: [d2l.bm25_tokenize(t, s) for t in FULL.texts('sparse')]
          for s in (True, False)}  # the chunks, with and without splitting
TRAIN = d2l.book_qa('train', answerable=True)
index = d2l.BM25Index(TOKENS[True], k1=1.2, b=0.75)
oracle = bm25s.BM25(method='lucene', k1=1.2, b=0.75)
oracle.index(bm25s.tokenization.Tokenized(
    ids=[[index.vocab[t] for t in toks] for toks in TOKENS[True]],
    vocab=index.vocab), show_progress=False)
agree, worst = [], 0.0
for q in TRAIN.subset(200, seed=0):
    toks = d2l.bm25_tokenize(q['question'])
    ids = [index.vocab[t] for t in toks if t in index.vocab]
    if not ids:  # no word of the question occurs in the book
        continue
    s, r = index.scores(toks), oracle.get_scores(ids)
    agree.append(np.argmax(s) == np.argmax(r))
    worst = max(worst, np.max(np.abs(s - r) / np.maximum(np.abs(r), 1e-6)))
print(f'rank-1 agreement {np.mean(agree):.3f} on {len(agree)} questions; '
      f'largest relative score difference {worst:.1e}')
assert np.mean(agree) >= 0.99 and worst <= 1e-4
```

二者对全部 200 个问题把同一个块放在第一，并且它们的得分相对相符到 $4 \times 10^{-7}$。

### 在训练问题上调参（Tuning on Training Questions）

$k_1 = 1.2$ 和 $b = 0.75$ 是惯用默认，Lucene 的也在其中。它们适合一本技术书吗？我们在 5,614 个训练问题上搜索 $k_1$、$b$ 和标识符切开的网格，从不在开发上：在它被打分的那些问题上选出的设置，会把它自己的运气报告成增益。规则取最高的 Recall@10，然后 nDCG@10，然后最靠近默认的设置。`BookRetriever` 存储该选择，该单元断言二者相符。

```{.python .input #retrieval-bm25-tune}
%%tab pytorch
def bm25_scores(index, token_lists):
    """BM25 scores (queries, documents): the queries' term counts times W."""
    from scipy import sparse
    pairs = [(i, index.vocab[t]) for i, toks in enumerate(token_lists)
             for t in toks if t in index.vocab]
    rows, cols = zip(*pairs) if pairs else ((), ())
    counts = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)),
                               shape=(len(token_lists), len(index.vocab)))
    return (counts @ index.W).toarray()

def top_ids(S, k, corpus=FULL):
    """Chunk ids of the k best scores of each row of S, best first."""
    order = np.argsort(-S, axis=1, kind='stable')[:, :k]
    return [[corpus.ids[i] for i in row] for row in order]

TRAIN_GOLD = [d2l.gold_chunk_ids(q, FULL) for q in TRAIN]
TRAIN_TOKENS = {s: [d2l.bm25_tokenize(q['question'], s) for q in TRAIN]
                for s in (True, False)}
rows = []
for s in BM25_GRID['split_identifiers']:
    for k1 in BM25_GRID['k1']:
        for b in BM25_GRID['b']:
            index = d2l.BM25Index(TOKENS[s], k1=k1, b=b)
            ranked = [r for j in range(0, len(TRAIN), 1024) for r in top_ids(
                bm25_scores(index, TRAIN_TOKENS[s][j:j + 1024]), 10)]
            m = d2l.retrieval_metrics(ranked, TRAIN_GOLD, ks=(10,))
            rows.append(dict(split_identifiers=s, k1=k1, b=b,
                             recall=m['recall@10'].mean(),
                             ndcg=m['ndcg@10'].mean(),
                             dist=math.hypot(k1 - 1.2, b - 0.75)))
GRID = pd.DataFrame(rows)
best = GRID.sort_values(['recall', 'ndcg', 'dist', 'split_identifiers'],
                        ascending=[False, False, True, False]).iloc[0]
BM25_BEST = dict(k1=float(best.k1), b=float(best.b),
                 split_identifiers=bool(best.split_identifiers))
print(f'Recall@10 of {len(TRAIN):,} training questions:')
print(GRID.pivot_table('recall', ['split_identifiers', 'k1'], 'b').round(3))
print('chosen:', BM25_BEST, f'(nDCG@10 {best.ndcg:.3f})')
assert BM25_BEST == d2l.BookRetriever.BM25_PARAMS, \
    'the stored BM25 parameters of BookRetriever differ from this choice'
```

网格几乎不动：在全部 24 个设置上 Recall@10 落在 0.915 到 0.934 之间。长度归一化最要紧，从 $b = 0.4$ 到 0.9 有一到两个点，而切开标识符使任何条目移动都不超过 0.004。规则选择 $k_1 = 1.2$ 和 $b = 0.9$ 并切开，比默认更强的长度归一化，用于从 14 个词元到 512 个的块。这么平坦的网格几乎不留空间，我们不应当期望该选择在开发上显示出来。下一个单元在选定参数和默认参数下给开发问题排序，每个问题保留 100 个块用于融合，并给 BM25 计时。

```{.python .input #retrieval-bm25-dev}
%%tab pytorch
RANKED, MS = {}, {}  # top-100 chunk ids per dev question; ms per question
for name, p in (('BM25 (k1 1.2, b 0.75)', dict(
        k1=1.2, b=0.75, split_identifiers=BM25_BEST['split_identifiers'])),
                ('BM25', BM25_BEST)):
    index = d2l.BM25Index(TOKENS[p['split_identifiers']], k1=p['k1'],
                          b=p['b'])
    run = lambda: bm25_scores(index, [d2l.bm25_tokenize(
        q, p['split_identifiers']) for q in QUESTIONS])
    S_BM25 = run()  # also the warm-up pass
    RANKED[name] = top_ids(S_BM25, DEPTH)
    seconds = []
    for _ in range(5):  # the median of five timed passes
        t0 = time.perf_counter()
        run()
        seconds.append(time.perf_counter() - t0)
    MS[name] = np.median(seconds) / len(DEV) * 1e3
BM25 = index  # the chosen parameters; S_BM25 holds their dev scores
assert np.allclose(S_BM25, [RET.bm25.scores(d2l.bm25_tokenize(
    q, BM25_BEST['split_identifiers'])) for q in QUESTIONS])
for name in RANKED:
    r10 = d2l.retrieval_metrics(RANKED[name], GOLD, ks=(10,))['recall@10']
    print(f'{name}: dev Recall@10 {boot(r10)}, {MS[name]:.2f} ms per '
          f'question with tokenization')
```

调参没有改变开发问题能看见的任何东西：两种设置都对其中 0.96 把一个相关块放进前十。BM25 在一个 CPU 核上回答一个开发问题大约 0.2 ms，包括分词，无论哪种设置。

本小节的两个选择，哪些字符串算项，以及计数如何变成权重，都是手工做出的。学习得到的稀疏检索保留倒排索引，但让编码器选择项及其权重，包括块从未使用的词（:numref:`sec_lm_encoders_fr`）。

## 稠密检索、融合与重排序（Dense Retrieval, Fusion and Reranking）
:label:`subsec_lm_dense_hybrid`

词索引漏掉释义，嵌入器漏掉罕见的精确词。稠密搜索代价多少，两份列表如何组合，以及一个把问题和段落一起读的更慢模型又加上什么？

### 平坦扫描（The Flat Scan）

令 $\mathbf{X} \in \mathbb{R}^{N \times m}$ 持有 $N$ 个块的单位向量，每个 $m = 1{,}024$ 个坐标，并令 $\mathbf{Q} \in \mathbb{R}^{B \times m}$ 持有 $B$ 个问题的单位向量。全部余弦是一次乘积，$\mathbf{S} = \mathbf{Q}\mathbf{X}^\top$，随后取每一行最大的十个条目。它花费 $2NmB$ 次浮点运算，并读一次 $\mathbf{X}$，float16 下每个条目两个字节，因此一个问题每读一个字节做一次运算。这对 GPU 来说算术太少：一块 RTX 4090 在其算术而不是其内存设定节奏之前，大约需要每读一个字节 160 次运算（:numref:`sec_perf_model` 的屋顶线模型）。因此对一个问题的扫描受内存限制，而一批问题共享它读到的每个向量。该单元先对照再次编码的 64 个块核对存储的块向量。

```{.python .input #retrieval-dense}
%%tab pytorch
X = RET.chunk_vectors()  # (N, m) unit vectors, float16, on DEVICE
X_SHA1 = hashlib.sha1(X.cpu().numpy().tobytes()).hexdigest()
for name in ('ret-stress-emb', 'ret-rerank'):  # results made from them
    CONFIG[name]['chunk_vectors'] = X_SHA1
CONFIG['ret-rerank']['dev_questions'] = hashlib.sha1(json.dumps(
    [[q['qid'], q['question']] for q in DEV]).encode()).hexdigest()
TEXTS = FULL.texts('dense')  # what the embedder (and the reranker) reads
encoder = d2l.load_encoder(EMB, padding_side=QUERY['padding_side'],
                           dtype=DTYPE)

def embed_queries(encoder, questions, task=d2l.BOOK_TASK):
    """Unit vectors of questions with the model card's instruction."""
    return d2l.embed_texts(*encoder, [QUERY['query_format'].format(
        task=task, query=q) for q in questions], pooling=QUERY['pooling'],
                           max_len=512)

check = np.random.default_rng(0).choice(len(FULL), 64 if GPU else 16,
                                        replace=False)
again = d2l.embed_texts(*encoder, [TEXTS[i] for i in check],
                        pooling=QUERY['pooling'], max_len=1024, batch_size=16)
cos = (again * X[torch.as_tensor(check)].float().cpu()).sum(1)
print(f'chunk vectors sha1 {X_SHA1[:12]}; {len(check)} chunks encoded '
      f'again: min cosine {cos.min():.4f}')
assert cos.min() >= (0.999 if GPU else 0.99)

def dense_scores(Q):
    """Cosines (questions, chunks) as the retriever computes them."""
    return (Q.to(X.device, X.dtype) @ X.T).float().cpu().numpy()

t0 = time.perf_counter()
Q_DEV = embed_queries(encoder, QUESTIONS)
S_DENSE = dense_scores(Q_DEV)
RANKED['dense'] = [[FULL.ids[i] for i in row] for row in torch.from_numpy(
    S_DENSE).topk(DEPTH, dim=1).indices.tolist()]  # as the retriever ranks
MS['dense'] = (time.perf_counter() - t0) / len(DEV) * 1e3
assert all(r[:10] == [h.chunk_id for h in hits]
           for r, hits in zip(RANKED['dense'], HITS['dense']))
TUNE = TRAIN if N_TUNE_DENSE is None else TRAIN.subset(N_TUNE_DENSE, seed=0)
Q_TUNE = embed_queries(encoder, [q['question'] for q in TUNE])
del encoder
d2l.lm_free()
for name in ('BM25', 'dense'):
    r10 = d2l.retrieval_metrics(RANKED[name], GOLD, ks=(10,))['recall@10']
    print(f'{name}: dev Recall@10 {boot(r10)}, {MS[name]:.2f} ms per question')
```

再次编码的块与存储的向量相符到余弦 0.9998。220 个开发问题在一批里编码时，稠密检索每个问题大约 1 ms，并且两个检索器都再现开篇单元的 Recall@10。其中有多少是扫描？我们单独给扫描计时，对一个问题和一次对全部 220 个，在两个矩阵上。书的那个，11 MB，装进 GPU 的 72 MB 二级缓存；一个 $2^{17}$ 个随机单位向量的合成矩阵，256 MiB，每次扫描都必须从内存来。

```{.python .input #retrieval-dense-timing}
%%tab pytorch
def scan_seconds(Q, X, reps=50):
    """Median seconds of the scores Q X^T and their top 10."""
    times = []
    for r in range(reps + 5):  # the first five warm up
        if GPU:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        (Q @ X.T).topk(10, dim=1)
        if GPU:
            torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    return np.median(times[5:])

m = X.shape[1]
P_PEAK, BANDWIDTH = 165.2e12, 1.008e12  # RTX 4090: bf16 FLOP/s, bytes/s
MATRICES = {'book': X}  # 11 MB: it stays in a GPU's L2 cache (72 MB here)
if GPU:  # 2^17 random unit vectors, 256 MiB: read from memory every time
    g = torch.Generator(device='cuda').manual_seed(0)
    R = torch.randn(2**17, m, generator=g, device='cuda')
    MATRICES['synthetic'] = (R / R.norm(dim=1, keepdim=True)).to(X.dtype)
    del R
for name, Xm in MATRICES.items():
    for B in (1, len(DEV)):
        t = scan_seconds(Q_DEV[:B].to(Xm.device, Xm.dtype), Xm)
        flops, nbytes = 2 * len(Xm) * m * B, 2 * (len(Xm) + B) * m  # 16 bit
        line = (f'{name:9s} N {len(Xm):7,}, batch {B:3d}: {t * 1e3:.3f} ms, '
                f'{t / B * 1e3:.4f} ms per question\n    {flops / 1e9:5.2f} '
                f'GFLOP, {nbytes / 2**20:5.1f} MiB; achieved '
                f'{nbytes / t / 1e9:4.0f} GB/s, {flops / t / 1e12:5.2f} '
                f'TFLOP/s')
        if GPU and '4090' in torch.cuda.get_device_name():
            roof = max(flops / P_PEAK, nbytes / BANDWIDTH)
            line += f'; roofline {roof * 1e3:.4f} ms'
        print(line)
del MATRICES
```

对本书，扫描可以忽略。一个问题大约 0.05 ms，主要是启动核并等待它们的固定代价，全部 220 个一起大约 0.1 ms。上面那一毫秒几乎全部是编码器对问题的前向，并且没有任何索引能使对本书的稠密搜索明显更快。

一个装不进缓存的矩阵表现如屋顶线所预测。一个问题以约 800 GB/s 读合成矩阵，是该卡带宽的五分之四，用 0.33 ms。一批 220 个问题每字节做约 220 次运算，越过脊点，因此现在由算术设定界限。该批大约 0.7 ms，约为该卡峰值速率的一半：每个问题 0.003 ms，因为每次读到的向量服务于全部 220 个。

### 融合（Fusion）

两份列表都不包含对方，因此我们把它们组合起来。*倒数排名融合*（reciprocal-rank fusion，RRF） :cite:`Cormack.Clarke.Buettcher.2009` 忽略得分，并给块 $d$ 得分

$$
s(d) = \sum_{r} \frac{1}{k + \mathrm{rank}_r(d)},
$$
:eqlabel:`eq_lm_rrf`

对包含 $d$ 的排序 $r$ 求和。原论文在一次试点实验里固定 $k = 60$，发现它接近最优但并不关键，并且再也没有调过它；我们保留它。一个在一份列表里第一、在另一份里第三的块得 $1/61 + 1/63 \approx 0.0323$，一个只在一份列表里第一的块得 $1/61 \approx 0.0164$：一致胜过单独的一个第一名。排名 10 只比排名 1 少 13%，因此 RRF 接近列表之间的一次投票，并对靠前的排名有轻度偏好。只需要排名，它就能把 9 的 BM25 得分与 0.6 的余弦融合，而不问二者各自意味着什么。

```{.python .input #retrieval-rrf-def}
%%tab pytorch
#@save
def rrf_fuse(rankings, k=60, weights=None):
    """Reciprocal-rank fusion: each id scores sum_r w_r / (k + rank_r) over
    the rankings (lists of ids, best first) that contain it. Returns
    [(id, score)], best first, ties in order of first appearance."""
    weights = [1.0] * len(rankings) if weights is None else weights
    score, first = {}, {}
    for w, ranking in zip(weights, rankings):
        for r, i in enumerate(ranking, start=1):
            score[i] = score.get(i, 0.0) + w / (k + r)
            first.setdefault(i, len(first))
    return sorted(score.items(), key=lambda x: (-x[1], first[x[0]]))
```

得分本身不能简单相加：在它们的原始尺度上，和会是 BM25 的排序加上一点噪声。加权的替代办法先对每份列表做 *z 得分*（z-score），减去它在块上的均值并除以其标准差，然后加上 $\lambda$ 倍稠密得分和 $1 - \lambda$ 倍 BM25 得分，$\lambda$ 在训练问题上选定。该单元还计算一个神谕的召回率，它对每个问题取两个检索器中找到相关块的那一个。

```{.python .input #retrieval-fusion}
%%tab pytorch
def zscore(S):
    """Each row of S shifted and scaled to mean 0 and variance 1."""
    sd = S.std(1, keepdims=True)
    return np.where(sd > 0, (S - S.mean(1, keepdims=True)) / np.where(
        sd > 0, sd, 1), 0)

def best_lambda(S_bm25, S_dense, gold):
    """The dense weight of the z-scored sum with the best Recall@10 (then
    nDCG@10, then the weight nearest 0.5) on the questions given."""
    Zb, Zd, rows = zscore(S_bm25), zscore(S_dense), []
    for lam in LAMBDAS:
        m = d2l.retrieval_metrics(top_ids(lam * Zd + (1 - lam) * Zb, 10),
                                  gold, ks=(10,))
        rows.append((-m['recall@10'].mean(), -m['ndcg@10'].mean(),
                     abs(lam - 0.5), lam))
    return min(rows)[-1]

LAMBDA = best_lambda(bm25_scores(BM25, [d2l.bm25_tokenize(
    q['question'], BM25_BEST['split_identifiers']) for q in TUNE]),
                     dense_scores(Q_TUNE),
                     [d2l.gold_chunk_ids(q, FULL) for q in TUNE])
t0 = time.perf_counter()
RANKED['RRF'] = [[i for i, _ in d2l.rrf_fuse([b, d], k=K_RRF)][:DEPTH]
                 for b, d in zip(RANKED['BM25'], RANKED['dense'])]
MS['RRF'] = (MS['BM25'] + MS['dense']
             + (time.perf_counter() - t0) / len(DEV) * 1e3)
t0 = time.perf_counter()
RANKED['weighted'] = top_ids(LAMBDA * zscore(S_DENSE)
                             + (1 - LAMBDA) * zscore(S_BM25), DEPTH)
MS['weighted'] = (MS['BM25'] + MS['dense']
                  + (time.perf_counter() - t0) / len(DEV) * 1e3)
M = {n: d2l.retrieval_metrics(r, GOLD) for n, r in RANKED.items()}
print(f'dense weight lambda = {LAMBDA} (chosen on {len(TUNE):,} training '
      f'questions)')
print(pd.DataFrame({n: {'Recall@10': boot(M[n]['recall@10']),
                        'nDCG@10': boot(M[n]['ndcg@10']),
                        'Recall@100': f'{M[n]["recall@100"].mean():.3f}'}
                    for n in ('BM25', 'dense', 'RRF', 'weighted')}).T)
b10, d10 = M['BM25']['recall@10'], M['dense']['recall@10']
print(f'found by exactly one of BM25 and dense: '
      f'{boot((b10 != d10).astype(float))}; by either: '
      f'{boot(np.maximum(b10, d10))}')
```

选定的权重是 $\lambda = 0.7$，主要是稠密。两种融合都保持嵌入器 0.99 的 Recall@10，并且排序至少与两份列表中较好的那份一样好：RRF 的 nDCG@10 为 0.86，加权和为 0.88，对照 BM25 的 0.82 和嵌入器的 0.81。加权和略领先于 RRF，但只在训练问题上调过权重时如此；RRF 不需要任何权重，这就是本节末尾的检索器使用它的原因。神谕显示两份列表合在一起持有多少：它对每个问题都在前十名里找到一个相关块。融合也对每个问题找到一个，但只在它的前 100 名之内。

### 重排序（Reranking）

到目前为止两个检索器都把问题和块分开编码。这样一个*双编码器*（bi-encoder）在任何问题到来之前就把每个块向量算一次，但一个块的向量必须预先应付任何人可能问的每个问题。一个交叉编码器，像 :numref:`sec_lm_bert` 的 MNLI 分类器，把问题和块作为一个输入一起读，并给这一对打分。它的注意力可以把问题的一个词与回答它的句子连起来，代价是每一对一次前向，因此它只能重排双编码器找到的一份短列表 :cite:`Nogueira.Cho.2019`。

Qwen3-Reranker-0.6B 是一个被当作交叉编码器使用的解码器。它的提示陈述一条指令、问题和块，并要求 “yes” 或 “no”。得分是 :numref:`subsec_lm_label_reader` 的标签打分，带两个标签，

$$
P(\text{yes}) = \frac{e^{z_{\text{yes}}}}{e^{z_{\text{yes}}} + e^{z_{\text{no}}}},
$$

其中 $z_{\text{yes}}$ 和 $z_{\text{no}}$ 是两个词元的 logit：在排除其他每一个答案时 “yes” 的概率。`rerank_yes_no` 构建模型卡的提示，并截断块使得提示装进 1,024 个词元。

```{.python .input #retrieval-rerank-def}
%%tab pytorch
#@save
def rerank_yes_no(model, tokenizer, query, docs, instruction=None,
                  batch_size=16, max_len=1024):
    """P(yes) of a yes/no reranker (Qwen3-Reranker) that each document
    meets the query: the model card's prompt with the document cut to fit
    max_len tokens, scored by the normalized probability of 'yes' against
    'no' as the next token."""
    instruction = instruction or ('Given a web search query, retrieve '
                                  'relevant passages that answer the query')
    head = ('<|im_start|>system\nJudge whether the Document meets the '
            'requirements based on the Query and the Instruct provided. '
            'Note that the answer can only be "yes" or "no".<|im_end|>\n'
            f'<|im_start|>user\n<Instruct>: {instruction}\n'
            f'<Query>: {query}\n<Document>: ')
    tail = '<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n'
    enc = lambda s: tokenizer(s, add_special_tokens=False)['input_ids']
    room = max_len - len(enc(head)) - len(enc(tail))
    prompts = [head + tokenizer.decode(enc(d)[:room]) + tail for d in docs]
    lp = d2l.label_logprobs(model, tokenizer, prompts, ['yes', 'no'],
                            sep='', batch_size=batch_size)
    return torch.exp(lp[:, 0]).numpy()
```

重排序器以稠密视图读每个块，并以嵌入器的任务 `d2l.BOOK_TASK` 读每个问题，即两张模型卡都作为默认给出的那句关于网页搜索查询的话。我们没有为它写自己的任务：我们起初为书写的指令使嵌入器排序变差（:numref:`subsec_lm_emb_llm`），而给重排序器的措辞也必须以同样方式在训练问题上选择。我们重排融合后的前 20 个和前 100 个块；100 个的得分需要数分钟计算，以存储形式到来。重排序器只排列它被给予的块，因此重排前 20 个使 Recall@20 和 Recall@100 停在原处。一张重排前 20 个却抬高 Recall@100 的表，测量的是别的东西。

```{.python .input #retrieval-rerank}
%%tab pytorch
reranker = d2l.load_hf(RERANKER, revision=REV[RERANKER], dtype=DTYPE)
TEXT_OF = dict(zip(FULL.ids, TEXTS))  # the dense view: headings, then text
D0, D1 = RR_DEPTHS

def rerank(rows, depth):
    """P(yes) of the first depth fused chunks of the dev questions rows, as
    {question id: {chunk id: P(yes)}} in fused order, and the seconds per
    question. The first D0 chunks are one call, as the live run scores
    them, so the two runs share their batches."""
    P, t0 = {}, time.perf_counter()
    for i in rows:
        ids = RANKED['RRF'][i][:depth]
        p = np.concatenate([d2l.rerank_yes_no(
            *reranker, QUESTIONS[i], [TEXT_OF[c] for c in part],
            instruction=d2l.BOOK_TASK, batch_size=RR_BATCH,
            max_len=RR_MAX_LEN) for part in (ids[:D0], ids[D0:]) if part])
        P[DEV[i]['qid']] = dict(zip(ids, p.tolist()))
    return P, (time.perf_counter() - t0) / len(rows)

def reorder(fused, p_yes, depth):
    """The fused list with its first depth ids sorted by P(yes) (by chunk
    id; ties and ids without a score keep the fused order)."""
    head = fused[:depth]
    return (sorted([c for c in head if c in p_yes], key=lambda c: -p_yes[c])
            + [c for c in head if c not in p_yes] + fused[depth:])

if 'ret-rerank' in RERUN:
    P, sec = rerank(range(len(DEV)), D1)
    write_result('ret-rerank', p_yes=P, seconds_per_question=sec)
REG = read_result('ret-rerank')
live = range(len(DEV)) if RR_LIVE is None else range(RR_LIVE)
P0, sec0 = rerank(live, D0)  # the shorter depth, live
same = np.mean([list(REG['p_yes'][q['qid']]) == RANKED['RRF'][i][:D1]
                for i, q in enumerate(DEV)])
cover = np.mean([c in REG['p_yes'][q['qid']] for i, q in enumerate(DEV)
                 for c in RANKED['RRF'][i][:D1]])
diff = np.array([abs(p - REG['p_yes'][qid][c]) for qid, ps in P0.items()
                 for c, p in ps.items() if c in REG['p_yes'][qid]])
print(f'live against stored: same fused top {D1} for {same:.3f} of the '
      f'questions; P(yes) of {len(diff):,} pairs\n  differ by at most '
      f'{diff.max():.4f}')
assert cover >= (0.99 if GPU else 0.9), 'stored for other fused lists'
assert not GPU or np.quantile(diff, 0.99) <= 0.02, 'P(yes) disagree'
for depth in RR_DEPTHS:  # every row reorders the live fused lists
    scores = P0 if depth == D0 and RR_LIVE is None else REG['p_yes']
    RANKED[f'RRF + rerank@{depth}'] = [
        reorder(RANKED['RRF'][i], scores[q['qid']], depth)
        for i, q in enumerate(DEV)]
    MS[f'RRF + rerank@{depth}'] = MS['RRF'] + 1e3 * (
        sec0 if depth == D0 else REG['seconds_per_question'])
print(f'reranking {D0} chunks: {sec0 * 1e3:.0f} ms per question on '
      f'{DEVICE} (live' + ('' if RR_LIVE is None else '; scores stored') + ')')
print(f'reranking {D1} chunks: {REG["seconds_per_question"] * 1e3:.0f} ms '
      f'per question (stored, {REG["machine"]["gpu"].split(",")[0]})')
del reranker
d2l.lm_free()
```

重排 20 个块在 GPU 上每个问题大约四分之一秒，100 个块大约 1.2 s。这使得重排序器远是最贵的阶段：BM25、嵌入器和融合加起来每个问题大约一毫秒，问题在一批里编码。存储的得分与一次现场运行相符到打印出的数字。

延迟交互介于两种设计之间：它为每个块的每个词元存储一个向量，并在搜索时把它们与问题的词元向量匹配（:numref:`sec_lm_encoders_fr`）。

### 比较检索器（Comparing the Retrievers）

下一个单元打印每个检索器带跨文档区间的度量、每个问题的时间，以及在同样问题上的成对差。它还把问题分成两半。一个*标识符问题*（identifier question）是其问题或参考答案包含代码的问题，例如一个带点的名字或一次调用；220 个里有 80 个是。它们只来自 28 份文档，太少而不能重采样，因此对它们由一次符号翻转检验决定：它随机翻转每份文档平均差的符号，并问总和有多经常离零与观察到的一样远。

```{.python .input #retrieval-stack}
%%tab pytorch
R0, R1 = (f'RRF + rerank@{n}' for n in RR_DEPTHS)
ORDER = ['BM25 (k1 1.2, b 0.75)', 'BM25', 'dense', 'RRF', 'weighted', R0, R1]
M = {n: d2l.retrieval_metrics(RANKED[n], GOLD) for n in ORDER}
KS = ('recall@1', 'recall@5', 'recall@10', 'mrr@10', 'ndcg@10')
TAB = pd.DataFrame({n: {k: boot(M[n][k]) for k in KS} | {
    'recall@100': f'{M[n]["recall@100"].mean():.3f}',
    'ms': f'{MS[n]:.1f}'} for n in ORDER}).T
print(TAB[list(KS[:3])].to_string())  # two tables: the page's width
print(TAB[list(KS[3:]) + ['recall@100', 'ms']].to_string())
better = max(('BM25', 'dense'), key=lambda n: M[n]['recall@10'].mean())
DELTAS = [  # (row, against, metric, questions)
    ('BM25', 'BM25 (k1 1.2, b 0.75)', 'recall@10', 'all'),
    *[('dense', 'BM25', k, sub) for k in ('recall@10', 'ndcg@10')
      for sub in ('all', 'identifier', 'other')],
    *[('RRF', n, k, 'all') for n in ('BM25', 'dense')
      for k in ('recall@10', 'ndcg@10')],
    ('weighted', 'RRF', 'recall@10', 'all'),
    ('weighted', 'RRF', 'ndcg@10', 'all'),
    (R0, 'RRF', 'ndcg@10', 'all'), (R0, 'RRF', 'recall@10', 'all'),
    (R1, R0, 'ndcg@10', 'all'), (R1, R0, 'recall@10', 'all')]
rows = []
for a, b, k, sub in DELTAS:
    keep = {'all': IDENT | ~IDENT, 'identifier': IDENT, 'other': ~IDENT}[sub]
    rows.append({'difference': f'{a} - {b}', 'metric': k,
                 'questions': f'{sub} ({keep.sum()})', 'mean [95% CI]': boot(
                     M[a][k][keep], M[b][k][keep], CLUSTER[keep])})
D = pd.DataFrame(rows)
col = D['mean [95% CI]']  # the sign-flip note goes below the table
D['mean [95% CI]'] = col.str.replace(r' \(.*\)$', '', regex=True)
print(D.to_string(index=False))
for line in [f'  {d}, {m}, {q}: {n}' for d, m, q, n in zip(
        D.difference, D.metric, D.questions,
        col.str.extract(r' \((.*)\)$')[0]) if isinstance(n, str)]:
    print(line)
print(f'the better single retriever on dev is {better}')
print('* fewer than 100 questions or 30 documents: the interval is '
      'unreliable; with fewer\n  than 30 documents it resamples questions, '
      'ignores their correlation within a\n  document and is likely too '
      "narrow; the sign-flip p over the documents' mean\n  differences "
      'decides')
d2l.use_svg_display()
_, axes = d2l.plt.subplots(1, 2, figsize=(8.5, 3.6), layout='constrained')
for ax, k in zip(axes, ('recall@10', 'ndcg@10')):
    cis = [d2l.bootstrap_ci(M[n][k], cluster=CLUSTER) for n in ORDER]
    d2l.plot_intervals(ORDER, {k: ([r.mean for r in cis], [
        r.ci[0] for r in cis], [r.ci[1] for r in cis])}, 'retriever',
                       f'dev {k}', axes=ax)
```

在全部问题上，嵌入器比 BM25 对多约 3 个点的问题在前十名里找到一个相关块，区间从 0.5 到 6 个点，并且二者排序一样好：它们的 nDCG@10 相差 0.01，在噪声之内。划分显示各自在哪里更强。在其他问题上，嵌入器多找到 6 个点，区间不含零。在标识符问题上，二者找到相关块的频率大约相同（BM25 多两个问题），但 BM25 把它排得更高，nDCG@10 约高 0.09，符号翻转检验拒绝把这个差当作偶然（p 0.007）。开篇单元在一个问题里显示了原因：嵌入器把关于一个函数的段落放在同一主题的其他段落中间，而函数的精确名字把它抬到 BM25 的顶部。

融合保持嵌入器的召回率，并且排序比任何一份列表都更好。它在 nDCG@10 上胜过嵌入器约 0.05，胜过 BM25 约 0.04，两个区间都不含零，并且它对 80% 的问题把一个相关块放在第一，对照 BM25 的 76% 和嵌入器的 70%。重排前 20 个再次改善排序。它给融合的 nDCG@10 加上约 0.03，区间从 0.005 到 0.05，并且是到完美排序剩余距离的五分之一，并把那 80% 抬到 84%。图显示同样的事：检索器在 Recall@10（左）上差别很小，在 nDCG@10（右）上差别更大。

两处改动没有增益，并且二者都没有可增益的空间。调 BM25 没有在任何一个问题上改变开发 Recall@10，正如平坦网格所预测。重排 100 个块而不是 20 个没有移动 nDCG@10，并且花了五倍时间，因为除一个问题外，前 20 个融合块已经持有一个相关块。

“稠密检索胜过 BM25” 是关于一份语料库、一套问题和一个模型的主张。我们的问题从书的段落起草并复用它们的罕见词（:numref:`sec_lm_text_embeddings`），这使得数词成为一个非常高的下限。BEIR 基准 :cite:`Thakur.Reimers.Ruckle.ea.2021` 发现，在一个集合上训练的稠密检索器在另一个集合上常常低于 BM25。在二者之后仍然成立的建议是保留词索引并融合，而不是选择：两者都跑并融合它们，每个问题大约一毫秒，并覆盖两种失败。

## 近似最近邻（Approximate Nearest Neighbors）
:label:`subsec_lm_ann`

对本书，平坦扫描不需要帮助，但它的代价随集合增长。131,072 个向量的合成矩阵在 GPU 上每个问题已经要 0.33 ms。一亿个网页段落，每个 1,024 个坐标、每个坐标两个字节，持有约 200 GB 向量；扫描它们每个问题大约要四分之一秒，如果它们能装进卡的话。我们从零构建两个近似索引，通过 Faiss 使用第三个，Faiss 是一个带 Python 接口的向量索引 C++ 库，并在一个更大的集合上测量全部三个。

### 倒排文件（Inverted Files）

第一个索引又是词索引，用簇代替词。k-means 把空间切成 $n_{\text{list}}$ 个单元，每个持有离一个质心最近的向量，向量按单元分组存储。一个问题找到它的 $n_{\text{probe}}$ 个最近质心，并只扫描它们的单元。在单元大小相等时它比较

$$
n_{\text{list}} + n_{\text{probe}}\, \frac{N}{n_{\text{list}}}
$$

个向量而不是 $N$ 个：先是质心，然后是被探测的单元。索引放弃的是精确性：一个刚好落在未探测单元边界另一侧的邻居永远看不见（:numref:`fig_lm_ivf_pq` 右侧）。`kmeans` 交替把每个向量分配给它最近的质心，并把每个质心移到其向量的均值（Lloyd 算法），从 k-means++ 种子出发，这些种子把最初的质心散开。`IVFIndex` 按单元存储向量，并精确扫描被探测的单元。

```{.python .input #retrieval-kmeans-ivf-def}
%%tab pytorch
#@save
def kmeans(X, n_clusters, n_iter=20, seed=0):
    """Lloyd's k-means of the rows of X from a seeded k-means++ start:
    (centroids (n_clusters, d), assign (N,)) as tensors on X's device,
    assign naming each row's nearest centroid. A cluster that loses all
    its rows keeps its centroid."""
    X = torch.as_tensor(X, dtype=torch.float32)
    x2, gen = (X ** 2).sum(1), torch.Generator().manual_seed(seed)

    def nearest(C):  # ||x||^2 is the same for every centroid: left out
        c2 = (C ** 2).sum(1)
        return torch.cat([(c2 - 2 * Xb @ C.T).argmin(1)
                          for Xb in X.split(8192)])

    def pick(d2):  # a row drawn with probability proportional to d2
        w = d2.double().cpu().clamp(min=0)
        if w.sum() == 0:
            return torch.randint(len(X), (1,), generator=gen).item()
        return torch.multinomial(w, 1, generator=gen).item()

    C = [X[pick(torch.ones(len(X)))]]
    d2 = x2 - 2 * X @ C[0] + C[0] @ C[0]
    for _ in range(1, n_clusters):  # k-means++: far rows are likelier
        C.append(X[pick(d2)])
        d2 = torch.minimum(d2, x2 - 2 * X @ C[-1] + C[-1] @ C[-1])
    C = torch.stack(C)
    for _ in range(n_iter):
        assign = nearest(C)
        counts = torch.bincount(assign, minlength=n_clusters)
        sums = torch.zeros_like(C).index_add_(0, assign, X)
        keep = counts > 0
        C[keep] = sums[keep] / counts[keep, None]
    return C, nearest(C)

#@save
class IVFIndex:
    """Inverted file index: the k-means cells of the training vectors; a
    query scans the vectors of its nprobe nearest cells exactly, by
    squared Euclidean distance (for unit vectors, the cosine order)."""
    def __init__(self, nlist, nprobe=1):
        self.nlist, self.nprobe = nlist, nprobe

    def train(self, X, n_iter=20, seed=0):
        self.centroids = d2l.kmeans(X, self.nlist, n_iter, seed)[0]

    def _cells(self, X, n):
        """The n nearest cells of each row of X."""
        d = (self.centroids ** 2).sum(1) - 2 * X @ self.centroids.T
        return d.topk(n, dim=1, largest=False).indices

    def add(self, X):
        """Store the rows of X (ids 0, 1, ...) grouped by cell."""
        X = torch.as_tensor(X, dtype=torch.float32)
        cell = self._cells(X, 1)[:, 0]
        self.ids = torch.argsort(cell, stable=True)
        self.X = X[self.ids]
        sizes = torch.bincount(cell, minlength=self.nlist)
        self.start = torch.cat([torch.zeros(1, dtype=torch.long),
                                sizes.cumsum(0)])  # cell c: start[c:c + 2]

    def search(self, Q, k):
        """(distances, ids) of the k nearest stored rows per query, nearest
        first, among the probed cells; id -1 where they hold fewer."""
        Q = torch.as_tensor(Q, dtype=torch.float32)
        D = torch.full((len(Q), k), torch.inf)
        I = torch.full((len(Q), k), -1, dtype=torch.long)
        for j, cells in enumerate(self._cells(Q, self.nprobe).tolist()):
            rows = torch.cat([torch.arange(self.start[c], self.start[c + 1])
                              for c in cells])
            top = ((self.X[rows] - Q[j]) ** 2).sum(1).topk(
                min(k, len(rows)), largest=False)
            n = len(top.values)
            D[j, :n], I[j, :n] = top.values, self.ids[rows[top.indices]]
        return D, I
```

### 乘积量化（Product Quantization）

倒排文件仍然完整存储每个向量。Faiss 的 CPU 索引持有 float32，是我们存储的 float16 向量字节的两倍，因此一个向量占 4 KB；从此以后的字节计数都是 float32。
:citet:`Jegou.Douze.Schmid.2011` 改为存储一个短码，并从码计算距离而不解码它。这是本节最巧妙的想法，而值得理解的一步是距离如何能从码上读出。

把 $\mathbf{x} \in \mathbb{R}^m$ 切成 $M$ 个块 $\mathbf{x}^{(1)}, \ldots, \mathbf{x}^{(M)}$，每个 $m/M$ 个坐标。对每个位置 $j$，在该位置的块上用 k-means 学一个 $K$ 个质心 $\mathbf{c}_{j,0}, \ldots, \mathbf{c}_{j,K-1}$ 的码本，并用其最近质心的索引 $i_j$ 替换 $\mathbf{x}^{(j)}$。码 $(i_1, \ldots, i_M)$ 占 $M \log_2 K$ 比特，在 $K = 256$ 时每个块一个字节，而重建 $\hat{\mathbf{x}}$ 把选出的质心拼接起来。$M$ 个各有 $K$ 个条目的码本命名 $K^M$ 个重建；这种小码本的乘积给方法起了名字。

最小情形可以手算（:numref:`fig_lm_ivf_pq` 左侧）。取 $m = 4$、$M = 2$ 和 $K = 2$，前两个坐标的码本为 $\{(1, 0), (0, 1)\}$，后两个为 $\{(1, 1), (-1, 0)\}$。对 $\mathbf{x} = (0.9, 0.2, -0.8, 0.1)$，第一块最近于 $(1, 0)$（平方距离 0.05 对照 1.45），第二块最近于 $(-1, 0)$（0.05 对照 4.05），因此码是 $(0, 1)$，并且 $\hat{\mathbf{x}} = (1, 0, -1, 0)$。现在取问题 $\mathbf{y} = (1, 1, 0, 0)$。它的第一块 $(1, 1)$ 离第一个码本的两个质心平方距离都是 1；它的第二块 $(0, 0)$ 离第二个码本的那些是 2 和 1。把这四个数放进一张表 $T$，$\mathbf{y}$ 到该码的平方距离是 $T_1[0] + T_2[1] = 1 + 1 = 2$，两次查表读出，不解码任何东西。到 $\mathbf{x}$ 的精确平方距离是 1.30。

![乘积量化与倒排文件。左：手算情形，$m = 4$、$M = 2$、$K = 2$。$\mathbf{x}$ 的每一块被替换为其最近质心的索引（质心旁是平方距离），因此码是 $(0, 1)$。对问题 $\mathbf{y}$，表 $T_j[i]$ 持有 $\mathbf{y}$ 的每一块到每个质心的平方距离，到该码的距离是码所选出的两个条目之和。右：k-means 把平面切成 $n_{\textrm{list}} = 8$ 个单元（质心为菱形）；问题扫描其 $n_{\textrm{probe}} = 2$ 个最近单元的点（阴影），并漏掉它最近的点，该点刚好落在边界另一侧。](../img/mdl-lm-encoders-ivf-pq.svg)
:label:`fig_lm_ivf_pq`

查表在一般情况下也成立，因为平方距离是对坐标的和，因此也是对块的和。对一个保持精确的问题 $\mathbf{y}$，

$$
\|\mathbf{y} - \hat{\mathbf{x}}\|^2 = \sum_{j=1}^{M} \big\|\mathbf{y}^{(j)} - \mathbf{c}_{j,i_j}\big\|^2 = \sum_{j=1}^{M} T_j[i_j].
$$
:eqlabel:`eq_lm_adc`

表 $T_j[i] = \|\mathbf{y}^{(j)} - \mathbf{c}_{j,i}\|^2$ 有 $MK$ 个条目，并且只依赖问题，因此每个问题用 $Km$ 次乘加构建一次，在 $K = 256$ 时相当于 256 次精确距离的代价；此后每个码花费 $M$ 次查表，无论 $m$ 是多少。只有存储的向量被量化，因此得名*非对称距离计算*（asymmetric distance computation）。在 $m = 1{,}024$、$M = 64$ 和 $K = 256$ 时，一个码占 64 字节，对照 float32 下的 4,096，外加整个集合 1 MiB 的码本。

距离错多少？把 $\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}}$ 写成量化误差。三角不等式一次对每个问题界住误差，

$$
\big|\, \|\mathbf{y} - \mathbf{x}\| - \|\mathbf{y} - \hat{\mathbf{x}}\| \,\big| \le \|\mathbf{e}\|,
$$

因此量化得好的向量排序也好。在手算情形里，距离的误差 $|\sqrt{1.30} - \sqrt{2}| = 0.27$，停在 $\|\mathbf{e}\| = \sqrt{0.10} = 0.32$ 之下。与距离一样，$\|\mathbf{e}\|^2$ 是对块的和，因此量化器的均方误差是其 $M$ 个码本畸变之和，每个由其自己的 k-means 最小化。

平均而言我们可以说得更多。代入 $\mathbf{y} - \mathbf{x} = (\mathbf{y} - \hat{\mathbf{x}}) - \mathbf{e}$ 得到

$$
\|\mathbf{y} - \mathbf{x}\|^2 = \|\mathbf{y} - \hat{\mathbf{x}}\|^2 - 2\,(\mathbf{y} - \hat{\mathbf{x}})^\top \mathbf{e} + \|\mathbf{e}\|^2.
$$

收敛时每个质心是其单元的均值，因此 $\mathbf{e}$ 的每一块在其码本的每个单元里均值为零。随之而来两件事。$\hat{\mathbf{x}}$ 的每一块在一个单元内是常数，因此 $\hat{\mathbf{x}}^\top \mathbf{e}$ 平均为零；而对一个与 $\mathbf{x}$ 独立的问题，$\mathbf{y}^\top \mathbf{e}$ 也是。因此中间项平均消失。对存储的向量平均，非对称距离比真实平方距离小平均畸变，并且对每个问题小同样的量。单独一对可以朝任一方向：手算情形高估了。一个对每个向量都相同的平移会让排序不动。重新排列邻居的是随向量变化的那一部分：交叉项，它平均为零但对每个向量并不为零，以及 $\|\mathbf{e}\|^2$。界把二者一起限制：两个彼此比它们的量化误差更近的邻居可以交换位置。

乘积量化器压缩每个向量，正如低秩近似所做的（:numref:`sec_mdl-svd-low-rank`），但秩 $r$ 近似把每个向量投影到一个共享子空间上，而量化器为每一块挑选有限多个点之一：它的重建形成一个网格，不是一个子空间。`ProductQuantizer` 为每一块拟合一个码本，并把每个索引存在一个字节里。它的参数遵循 Faiss：`m` 是块的数目，即我们的 $M$，`nbits` 是 $\log_2 K$。

```{.python .input #retrieval-pq-def}
%%tab pytorch
#@save
class ProductQuantizer:
    """Product quantization: a vector of d coordinates is cut into m
    sub-vectors, each replaced by the index of the nearest of 2^nbits
    centroids of its own k-means codebook (one byte per sub-vector here).
    A query's squared distances to all codes are sums of m entries of a
    table computed once per query: the asymmetric distance."""
    def __init__(self, m, nbits=8):
        if not 1 <= nbits <= 8:
            raise ValueError('codes are stored as one byte per sub-vector')
        self.m, self.nbits = m, nbits

    def _split(self, X):  # (..., d) -> (..., m, d / m)
        X = torch.as_tensor(X, dtype=torch.float32)
        if X.shape[-1] % self.m:
            raise ValueError(f'{X.shape[-1]} coordinates in {self.m} parts')
        return X.reshape(*X.shape[:-1], self.m, X.shape[-1] // self.m)

    def fit(self, X, n_iter=20, seed=0):
        S = self._split(X)
        self.codebooks = torch.stack([d2l.kmeans(  # (m, 2^nbits, d / m)
            S[:, j], 2 ** self.nbits, n_iter, seed)[0] for j in range(self.m)])
        return self

    def encode(self, X):
        """Codes (N, m), uint8: the nearest centroid of each sub-vector."""
        S, c2 = self._split(X), (self.codebooks ** 2).sum(-1)
        return torch.cat([(c2 - 2 * torch.einsum(
            'nmd,mkd->nmk', block, self.codebooks)).argmin(-1)
                          for block in S.split(1024)]).to(torch.uint8)

    def decode(self, codes):
        """The reconstructions x-hat (N, d) of codes."""
        codes = torch.as_tensor(codes).long()
        return self.codebooks[torch.arange(self.m), codes].flatten(1)

    def adc_table(self, q):
        """(m, 2^nbits) squared distances of q's sub-vectors to the
        centroids."""
        return ((self._split(q)[:, None, :] - self.codebooks) ** 2).sum(-1)

    def adc_search(self, q, codes, k):
        """(distances, ids) of the k codes nearest to the query q, or to
        each row of q, by m table look-ups per code."""
        q = torch.as_tensor(q, dtype=torch.float32)
        codes = torch.as_tensor(codes).long()  # a no-op if already int64
        if q.ndim == 2:
            out = [self.adc_search(row, codes, k) for row in q]
            return tuple(torch.stack(t) for t in zip(*out))
        d = self.adc_table(q)[torch.arange(self.m), codes].sum(1)
        top = d.topk(min(k, len(d)), largest=False)
        return top.values, top.indices
```

该单元核对手算情形，然后在 64 维里 16 个高斯的混合中的 20,000 个点上核对五条主张，这是我们知道其结构、并且小到可以逐对核对的合成数据，$M = 8$、$K = 256$：(1) 表给出到重建的距离；(2) 界成立；(3) $\mathbf{y}^\top \mathbf{e}$ 和 $\hat{\mathbf{x}}^\top \mathbf{e}$ 平均为零；(4) Faiss 在给定我们的码本时分配我们的码；(5) 畸变是各块畸变之和。

```{.python .input #retrieval-pq-check}
%%tab pytorch
pq = d2l.ProductQuantizer(2, nbits=1)  # m = 4, M = 2, K = 2, set by hand
pq.codebooks = torch.tensor([[[1., 0.], [0., 1.]], [[1., 1.], [-1., 0.]]])
x, y = torch.tensor([[0.9, 0.2, -0.8, 0.1]]), torch.tensor([1., 1., 0., 0.])
code = pq.encode(x)
x_hat, table = pq.decode(code), pq.adc_table(y)
adc_hand = table[torch.arange(2), code[0].long()].sum()  # two look-ups
print(f'code {code[0].tolist()}, x_hat {x_hat[0].tolist()}')
print(pd.DataFrame(table.numpy(), index=['j = 1', 'j = 2'],
                   columns=['i = 0', 'i = 1']))
print(f'ADC {adc_hand:.2f}; |y - x_hat|^2 {((y - x_hat) ** 2).sum():.2f}; '
      f'|y - x|^2 {((y - x) ** 2).sum():.2f}; |d - d_A| '
      f'{abs((y - x).norm() - (y - x_hat).norm()):.3f} <= |x - x_hat| '
      f'{(x - x_hat).norm():.3f}')
rng = np.random.default_rng(0)  # 16 Gaussians in R^64
mu = 2 * rng.standard_normal((16, 64))
draw = lambda n: torch.tensor(mu[rng.integers(16, size=n)]
                              + rng.standard_normal((n, 64)))
Xg, Yg = draw(20_000).float(), draw(1_000).float()
pq = d2l.ProductQuantizer(8, nbits=8).fit(Xg)
codes = pq.encode(Xg)
Xh = pq.decode(codes)
adc = torch.stack([pq.adc_table(y)[torch.arange(8), codes.long()].sum(1)
                   for y in Yg[:20]]).double()  # (20 queries, all codes)
exact = ((Yg[:20, None].double() - Xh.double()) ** 2).sum(-1)
print(f'(1) table against reconstruction distances: largest relative '
      f'difference {((adc - exact).abs() / exact).max():.1e}')
qi, xi = rng.integers(1_000, size=10**5), rng.integers(20_000, size=10**5)
Y, X0, X1 = Yg.double()[qi], Xg.double()[xi], Xh.double()[xi]
gap = ((Y - X0).norm(dim=1) - (Y - X1).norm(dim=1)).abs()
print(f'(2) |d - d_A| <= |x - x_hat| on {len(qi):,} pairs: '
      f'{(gap <= (X0 - X1).norm(dim=1) + 1e-9).float().mean():.4f}')
se = lambda v: v.std() / len(v) ** 0.5  # standard error of a mean
cross, own = (Y * (X0 - X1)).sum(1), (X1 * (X0 - X1)).sum(1)
print(f'(3) mean (standard error) of y^T e {cross.mean():.4f} '
      f'({se(cross):.4f}), of x_hat^T e {own.mean():.4f} ({se(own):.4f})')
fpq = faiss.IndexPQ(64, 8, 8)
faiss.copy_array_to_vector(pq.codebooks.numpy().ravel(), fpq.pq.centroids)
fpq.is_trained = True
same = (fpq.sa_encode(Xg.numpy()) == codes.numpy()).all(1).mean()
print(f'(4) Faiss codes with our codebooks equal ours for {same:.4f} of '
      f'the vectors')
err2 = ((Xg - Xh) ** 2).double()  # (N, 64): squared error per coordinate
blocks = err2.reshape(-1, 8, 8).sum(-1).mean(0)  # each block's distortion
print(f'(5) mean |e|^2 {err2.sum(1).mean():.3f} = sum of the 8 blocks\' '
      f'distortions {blocks.sum():.3f}\n    ('
      + ', '.join(f'{b:.2f}' for b in blocks) + ')')
assert abs(adc_hand - 2.0) < 1e-6
assert ((adc - exact).abs() / exact).max() < 1e-5
assert bool((gap <= (X0 - X1).norm(dim=1) + 1e-9).all())
assert abs(cross.mean()) < 3 * se(cross) and abs(own.mean()) < 3 * se(own)
assert same >= 0.999
assert abs(err2.sum(1).mean() - blocks.sum()) < 1e-9 * blocks.sum()
```

五条都成立。表与重建距离相对相符到 $2 \times 10^{-7}$，界在每一对上成立，并且 $\mathbf{y}^\top \mathbf{e}$ 和 $\hat{\mathbf{x}}^\top \mathbf{e}$ 的均值落在零的约一个标准误之内，噪声单独也会把它们放在那里。Faiss 给每个向量分配我们的码。均方误差约 36，是八个约 4.5 的块畸变之和；对照 64，即一个点离其自己高斯中心的均方距离，它说明码保住了簇，并丢掉了簇内位置的大部分。

两个索引可以组合。*IVF-PQ* 在倒排文件的每个单元里，存储其向量相对该单元质心的偏移的码。一个问题像以前一样探测 $n_{\text{probe}}$ 个单元，并用为它自己相对该单元质心的偏移所建的表给每个单元的码打分。每个向量于是花费它的码和一个 8 字节 id；粗糙质心和码本由整个集合共享。偏移比向量更短，因此同样的码本以更小的误差量化它们。不过有一个代价，并且容易忽略。两个靠近的向量常常共享一块的码，于是它们共享其重建：在那一块里，它们之间的比较误差不超过它们自己的小差别。普通码在任何地方都给靠近的向量这种共享。偏移只把它给同一单元里的邻居；边界两侧的两个邻居从不同质心编码，它们的误差独立。哪种效应获胜取决于一个问题的邻居散布在多少个单元上，而我们将测量二者。

### 可导航小世界图（Navigable Small-World Graphs）

第三个索引不需要单元。把每个向量连到少数近邻，并通过行走来搜索：从某处出发，移到离问题最近的那个邻居，并在没有更近的时停下。在一张建得好的图上，几十步就能穿过数百万个向量，正如一条短的熟人链连接两个陌生人。行走也可能停得太早，停在一个比它自己所有邻居都更靠近问题、但并不是总体上最近的向量上。

一次从远离问题处出发的行走需要许多短步。*分层可导航小世界图*（hierarchical navigable small-world graphs，HNSW） :cite:`Malkov.Yashunin.2020` 因此加上层。每个向量都在底层，一个按几何缩小的随机子集也在上面各层，那里的链接很长。一次搜索在顶层穿过集合，并在底层细化其答案。

三个旋钮设定这张图。这里每个向量每层至多保留 32 条链接（Faiss 的参数 `M`），底层至多两倍。构建器在选择链接时保留 $\mathit{efConstruction}$ 个候选。一次搜索在底层不只保留一个当前向量，而是一份 $\mathit{efSearch}$ 个候选的列表，因此它可以从死胡同退回；更长的列表找到更多真正的邻居，并花更长时间。前两个旋钮可以在需要时查阅；$\mathit{efSearch}$ 是用户转动的那一个，在搜索时并且不必重建。链接是 4 字节 id，因此底层 64 条给每个向量加上 256 字节，上面各层再多一点，旁边是向量本身的 4,096 字节。一张图需要的内存大约与平坦索引一样多。

### 测量索引（Measuring the Indexes）

要看见一个索引在工作，我们需要比书更多的向量。压力集合在书的块向量之外，加上约 62,500 个来自 Natural Questions 的维基百科段落，即 :numref:`sec_lm_text_embeddings` 训练所用的搜索问题与段落对；它们来自其对比训练未使用的那些对。同一模型嵌入它们，并且其中 1,000 个问题充当计时查询。离题段落扩大草堆，而不使书的问题更难：该集合测试一个索引能否找到精确最近邻，而不是检索有多难。

```{.python .input #retrieval-stress}
%%tab pytorch
if 'ret-stress-emb' in RERUN:
    nq = pd.read_parquet(d2l.download_keyed('nq-pairs'))
    rows = np.random.default_rng(0).permutation(len(nq))[20_000:]
    passages = list(dict.fromkeys(nq.answer.iloc[rows]))  # distinct, in order
    at = {p: j for j, p in enumerate(passages)}
    pick = rows[np.random.default_rng(0).choice(len(rows), N_NQ_QUERIES,
                                                replace=False)]
    encoder = d2l.load_encoder(EMB, padding_side=QUERY['padding_side'],
                               dtype=DTYPE)
    P = d2l.embed_texts(*encoder, passages, pooling=QUERY['pooling'],
                        max_len=512)
    Q = embed_queries(encoder, nq['query'].iloc[pick].tolist(), NQ_TASK)
    del encoder
    d2l.lm_free()
    d2l.lm_save_rerun(ARTIFACTS['ret-stress-emb'][1], lambda path: np.savez(
        path, X=np.concatenate([X.cpu().numpy(), P.half().numpy()]),
        ids=np.array(FULL.ids + [f'nq:{j}' for j in range(len(passages))]),
        Q=Q.half().numpy(), q_gold=np.array([len(FULL) + at[p] for p in
                                             nq.answer.iloc[pick]]),
        config=json.dumps(CONFIG['ret-stress-emb'])))
with np.load(result_path('ret-stress-emb')) as Z:
    assert json.loads(str(Z['config'])) == json.loads(json.dumps(
        CONFIG['ret-stress-emb'])), 'D2L_RERUN=ret-stress-emb'
    XS, STRESS_IDS = Z['X'][:STRESS_N].astype(np.float32), Z['ids'][:STRESS_N]
    QS = Z['Q'].astype(np.float32)
    book_diff = np.abs(Z['X'][:len(FULL)].astype(np.float32)
                       - X.float().cpu().numpy()).max()
assert book_diff == 0, 'the stress file holds other book chunk vectors'
QD = Q_DEV.numpy()
print(f'{len(XS):,} vectors of {XS.shape[1]} coordinates '
      f'({XS.nbytes / 2**20:,.0f} MiB in float32), '
      f'{np.mean(np.char.startswith(STRESS_IDS, "sec512:")):.3f} of them '
      f'book chunks;\n  {len(QS):,} timed questions; book vectors differ from '
      f'the chunk vectors by at most {book_diff:.1e}')
```

该集合持有 67,853 个向量，float32 下 265 MiB。对每个索引沿其旋钮，下一个单元测量两种召回率。*对照精确搜索的召回率*（recall against exact search）是索引对 1,000 个计时问题返回的精确十个最近邻的份额；它测量索引。*任务召回率*（task recall）是 220 个开发问题在全部 67,853 个向量里搜索的 Recall@10；它测量结果的读者所看见的。该单元还记录一个 CPU 线程上单问题搜索的中位数（p50）和 95 百分位延迟，以及每个向量的字节数。

倒排文件有 1,024 个单元，接近 $\sqrt{16 N}$，即在 16 次探测时使比较向量数最小的那个计数（一道练习推导它）。IVF-PQ 存储 64 字节码，用三个 k-means 种子构建，以及 32 字节码。标为 “ours” 的行给出 `IVFIndex` 以及扫描全部码的 `ProductQuantizer` 的召回率；它们的延迟是普通 PyTorch 代码的延迟，对量化器则是扫描每个码的延迟，而不是那些方法的延迟。

```{.python .input #retrieval-ann}
%%tab pytorch
d = XS.shape[1]
exact = faiss.IndexFlatL2(d)
exact.add(XS)
TRUE = exact.search(QS, 10)[1]  # the exact ten nearest of each question
ROWS = []

def threads(n):
    faiss.omp_set_num_threads(n)
    torch.set_num_threads(n)

def build(key, data, seed=0):
    """A Faiss index from its factory string, trained and filled with data
    (k-means seeded), and its build seconds."""
    threads(BUILD_THREADS)
    t0 = time.perf_counter()
    index = faiss.index_factory(data.shape[1], key)
    if key.startswith('IVF'):
        faiss.extract_index_ivf(index).cp.seed = seed
        if 'PQ' in key:
            index.pq.cp.seed = seed
    if key.startswith('HNSW'):
        index.hnsw.efConstruction = EF_CONSTRUCTION
    index.train(data)
    index.add(data)
    return index, time.perf_counter() - t0

def latency(search, Q):
    """p50 and p95 (ms) of one-question searches on one thread, after
    warm-up searches with the dev questions."""
    threads(1)
    for q in QD[:N_WARM]:
        search(q[None])
    t = []
    for q in Q:
        t0 = time.perf_counter()
        search(q[None])
        t.append(time.perf_counter() - t0)
    threads(BUILD_THREADS)
    return np.median(t) * 1e3, np.percentile(t, 95) * 1e3

def overlap(found, true):
    """Recall@10 against exact search: the share of the true ten found."""
    return np.mean([len(set(a) & set(b)) / 10 for a, b in zip(found, true)])

def record(family, knob, search, code_bytes, index_bytes, build_s, seed=0):
    """Recall against exact search, dev Recall@10, and one-thread latency."""
    threads(BUILD_THREADS)
    task = d2l.retrieval_metrics([[STRESS_IDS[i] for i in r if i >= 0]
                                  for r in search(QD)[1]], GOLD, ks=(10,))
    p50, p95 = latency(search, QS)
    ROWS.append(dict(family=family, knob=knob, seed=seed,
                     recall=overlap(search(QS)[1], TRUE),
                     task_recall=task['recall@10'].mean(), p50=p50, p95=p95,
                     code_bytes=code_bytes, index_bytes=index_bytes,
                     build_s=build_s))

def size(index):
    return len(faiss.serialize_index(index)) / index.ntotal

index, t = build('Flat', XS)
record('flat', '', lambda Q: index.search(Q, 10), 4 * d, size(index), t)
for fam, key, code in [('IVF-Flat', f'IVF{NLIST},Flat', 4 * d)] + [
        (f'IVF-PQ{M_}', f'IVF{NLIST},PQ{M_}', M_) for M_ in PQ_MS]:
    for seed in (PQ_SEEDS if fam == f'IVF-PQ{PQ_MS[0]}' else PQ_SEEDS[:1]):
        index, t = build(key, XS, seed)
        for p in (NPROBES if seed == PQ_SEEDS[0] else (16,)):
            faiss.extract_index_ivf(index).nprobe = p
            record(fam, f'nprobe {p}', lambda Q: index.search(Q, 10), code,
                   size(index), t, seed)
if STRESS_N is None:  # the reduced path builds no graph
    index, t = build(f'HNSW{HNSW_M}', XS)
    for ef in EF_SEARCHES:
        index.hnsw.efSearch = ef
        record(f'HNSW{HNSW_M}', f'efSearch {ef}',
               lambda Q: index.search(Q, 10), 4 * d, size(index), t)
threads(BUILD_THREADS)
t0 = time.perf_counter()
ivf = d2l.IVFIndex(NLIST, nprobe=16)
ivf.train(XS)
ivf.add(XS)
record('IVF-Flat (ours)', 'nprobe 16', lambda Q: [
    a.numpy() for a in ivf.search(Q, 10)], 4 * d, (ivf.X.numel() * 4 + len(
        ivf.ids) * 8 + ivf.centroids.numel() * 4) / len(XS),
       time.perf_counter() - t0)
t0 = time.perf_counter()
pq = d2l.ProductQuantizer(PQ_MS[0]).fit(XS)
codes = pq.encode(XS)  # one byte per sub-vector
idx = codes.long()  # the table look-ups take int64: converted once
record(f'PQ{PQ_MS[0]} (ours)', 'all codes', lambda Q: [
    a.numpy() for a in pq.adc_search(Q, idx, 10)], PQ_MS[0], (
        codes.numel() + pq.codebooks.numel() * 4) / len(XS),
       time.perf_counter() - t0)
if GPU:  # every question at once: a batched point, not a batch-1 latency
    XG = torch.from_numpy(XS).cuda()
    QG = torch.from_numpy(QS).cuda()
    secs = scan_seconds(QG, XG, reps=20)
    found = (QG @ XG.T).topk(10, dim=1).indices.cpu().numpy()
    ROWS.append(dict(family='flat, GPU, batched', knob=f'{len(QS)} at once',
                     seed=0, recall=overlap(found, TRUE),
                     p50=secs / len(QS) * 1e3, code_bytes=4 * d))
    del XG, QG
TABLE = pd.DataFrame(ROWS)
show_machine(machine())
print(TABLE.round({'recall': 4, 'task_recall': 4, 'p50': 4, 'p95': 4,
                   'index_bytes': 1, 'build_s': 1}).rename(columns={
    'task_recall': 'task rec.', 'code_bytes': 'code B',
    'index_bytes': 'index B', 'build_s': 'build s'}).to_string(index=False))
seeds = TABLE[(TABLE.family == f'IVF-PQ{PQ_MS[0]}') & (TABLE.knob ==
                                                        'nprobe 16')]
print(f'IVF-PQ{PQ_MS[0]}, nprobe 16, k-means seeds {list(seeds.seed)}: '
      f'recall {seeds.recall.min():.3f} to {seeds.recall.max():.3f}')
if 'ret-ann' in RERUN:
    write_result('ret-ann', rows=json.loads(TABLE.to_json(orient='records')))
reg = read_result('ret-ann', strict=False)
if reg is None:  # e.g. the reduced path, STRESS_N set
    print(f'the stored table was made with other settings than these '
          f'(N = {len(XS):,}, {NLIST} cells): no comparison')
else:
    reg = pd.DataFrame(reg['rows'])
    both = TABLE.merge(reg, on=['family', 'knob', 'seed'],
                       suffixes=('', '_reg'))
    both['recall_diff'] = (both.recall - both.recall_reg).abs()
    both['p50_ratio'] = both.p50 / both.p50_reg
    print(both.groupby('family', sort=False).agg(
        largest_recall_difference=('recall_diff', 'max'),
        median_p50_live_over_stored=('p50_ratio', 'median')).round(3))
```

倒排文件做了计数所预测的事。在 16 次探测时它比较约 $1{,}024 + 16 \times 66 \approx 2{,}100$ 个向量而不是 67,853 个，少 33 倍，并且比平坦扫描快约 35 倍，约 0.4 ms 对照 16 ms。它损失召回率：在 16 次探测时它返回精确邻居的 0.85，我们的 `IVFIndex` 与 Faiss 的一样多，在 64 次时 0.94。存储的表与这次运行相符，召回率和延迟在约 10% 之内相同。

乘积量化用召回率换内存。IVF-PQ 每个向量存储 149 字节：64 字节码、8 字节 id，以及摊到这个集合上的 62 字节粗糙质心和 15 字节码本。那比平坦索引少 27 倍，但对照精确搜索的召回率停在 0.6 附近：三个 k-means 种子在 16 次探测时 0.59 到 0.60，在 64 次时只有 0.62。32 字节的码损失明显更多（0.52 对照约 0.6，远在种子散布之外）。这些就是界所允许的交换：彼此比它们的量化误差更近的邻居。不过有一行不合。我们的 `ProductQuantizer`，它编码向量本身并扫描每个码，达到 0.69，多于任何探测次数下的 IVF-PQ，尽管 IVF-PQ 编码更短的偏移，本应做出更小的误差。

该怪探测，还是该怪编码？六十四次探测仍停在 0.62，这已经指向编码。下一个单元了结它。它用 64 字节码为 1 到 1,024 个单元构建 IVF-PQ，并探测每个单元，使得没有邻居因为落在未探测单元里而被漏掉；一个单元就是普通乘积量化。对每一种它打印对照精确搜索的召回率、码的均方误差 $\|\mathbf{e}\|^2$，以及每个问题的十个精确邻居中落在最近那个的单元里的份额。

```{.python .input #retrieval-ivfpq-cells}
%%tab pytorch
cells_rows = []
for nlist in [1] + [n for n in (16, 64, 256) if n < NLIST] + [NLIST]:
    key = f'PQ{PQ_MS[0]}' if nlist == 1 else f'IVF{nlist},PQ{PQ_MS[0]}'
    index, t = build(key, XS)
    if nlist > 1:  # every cell probed: the coding is all that differs
        faiss.extract_index_ivf(index).nprobe = nlist
        cell = faiss.extract_index_ivf(index).quantizer.search(XS, 1)[1][:, 0]
    else:
        cell = np.zeros(len(XS), dtype=int)
    err = ((XS - index.sa_decode(index.sa_encode(XS))) ** 2).sum(1).mean()
    cells_rows.append({'cells': nlist, 'vectors per cell': len(XS) // nlist,
                       'recall': overlap(index.search(QS, 10)[1], TRUE),
                       'mean |e|^2': err, 'top 10 in the cell of the 1st':
                       (cell[TRUE] == cell[TRUE[:, :1]]).mean()})
print(f'PQ{PQ_MS[0]} codes; residual codes in every cell, all cells probed')
print(pd.DataFrame(cells_rows).round(3).to_string(index=False))
```

偏移兑现了它们的承诺：随着单元缩小，码的均方误差从 0.41 降到 0.30。召回率朝相反方向移动，从一个单元时的 0.70 到 1,024 个单元时的 0.63，尽管每个单元都被探测。最后一列解释它。一个单元时，每一对邻居以同样方式编码，并且两个共享一块之码的靠近向量共享其重建：在那一块里，它们的比较误差不超过它们自己的小差别。在 1,024 个单元时，一个问题的十个精确邻居里只有约一半落在最近那个的单元里。另一半对照其他质心编码，它们的误差变得独立。一旦误差不再被共享，更小的误差帮助很少。探测全部 1,024 个单元只把召回率抬到 0.63，从 64 次探测时的 0.62：IVF-PQ 在这个集合上相对普通码所损失的，损失在编码里，不在探测里。

无论码损失什么，惯常的修补是用保存在磁盘上的精确向量，对最好的一百个候选重打分。（:numref:`subsec_lm_emb_compress` 里二值向量的重打分是一个更便宜的亲戚：它使用精确的问题，但把段落保持在一个比特。）

图在这个规模上获胜。HNSW 在 $\mathit{efSearch} = 32$ 时约 0.3 ms 返回精确邻居的 0.97，在 256 时不到 2 ms 返回 0.998，每个向量在向量本身之外 272 字节，几乎全部是链接，并用八个线程构建约 15 s。

任务召回率下降少得多，因为它需要十个里有一个相关块，而对照精确搜索的召回率计数全部十个邻居。16 次探测的 IVF-Flat 漏掉 15% 的精确邻居，只损失约 0.02 的任务召回率。IVF-PQ64 漏掉 40%，并损失 0.05 到 0.09，取决于 k-means 种子。对照精确搜索的召回率测量索引，任务召回率测量用户注意到的东西。

```{.python .input #retrieval-tradeoff}
%%tab pytorch
PLOT = TABLE[(TABLE.seed == 0) & ~TABLE.family.str.contains('batched')]
families = list(PLOT.family.unique())
_, axes = d2l.plt.subplots(1, 2, figsize=(8.5, 3.6), layout='constrained')
for ax, col, label in zip(axes, ('recall', 'task_recall'), (
        'Recall@10 against exact search', 'dev Recall@10 (task)')):
    lines = [PLOT[PLOT.family == f] for f in families]
    d2l.plot([t.p50.tolist() for t in lines], [t[col].tolist() for t in lines],
             'p50 latency (ms), one question', label, xscale='log',
             legend=families if col == 'task_recall' else None, axes=ax,
             fmts=[f'C{i}-' for i in range(len(lines))],
             legend_loc='lower right')
    for i, t in enumerate(lines):
        ax.scatter(t.p50, t[col], s=10 + 150 * t.code_bytes / (4 * d),
                   color=f'C{i}', alpha=0.6)
```

在左图里，HNSW 在它达到的每个延迟上都位于其他每条曲线之上，而 IVF-PQ，标记最小，在低召回率处变平。在右图里，多数曲线爬到平坦扫描 0.99 的几个点之内，延迟只是它的一小部分。最后一个单元在单线程搜索里挑出返回至少 0.95 精确邻居的最快者，并把它对照平坦扫描。

```{.python .input #retrieval-crossover}
%%tab pytorch
cpu = TABLE[~TABLE.family.str.contains('batched') & (TABLE.seed == 0)]
good = cpu[cpu.recall >= 0.95].sort_values('p50')
flat = cpu[cpu.family == 'flat'].iloc[0]
hnsw = good[good.family == f'HNSW{HNSW_M}'].head(1)
for _, r in hnsw.iterrows():  # the fastest HNSW search with recall >= 0.95
    print(f'{r.family}, {r.knob}: recall {r.recall:.3f} at p50 {r.p50:.3f} ms;'
          f' flat scan {flat.p50:.2f} ms, {flat.p50 / r.p50:.2g} times longer')
if hnsw.empty:
    print(f'no HNSW{HNSW_M} search reaches recall 0.95' if STRESS_N is None
          else 'no HNSW graph on the reduced path')
print(f'fastest configuration with recall >= 0.95 at N = {len(XS):,}: '
      f'{good.iloc[0].family}' + (f', {good.iloc[0].knob}'
                                 if good.iloc[0].knob else ''))
```

该单元挑出 $\mathit{efSearch} = 32$ 的 HNSW，在同一线程上比平坦扫描快约 50 倍。哪个索引正确取决于机器以及问题如何到来。对一次回答一个问题、并且有内存放下向量的 CPU，图是正确的索引。当问题成批到来并且向量装得进 GPU 时，float16 下 24 GB 大约一千万个，精确扫描是正确的索引。GPU 以每个 0.005 ms 扫描全部 1,000 个计时问题，并返回精确邻居的 0.9994；不足是 float16 舍入，它使向量并不完全是单位长度，因此内积和距离对少数近乎平局的排序不同。而当内存是限制时，IVF-PQ 把十亿个向量保持在 64 GB 的码里，而不是 4 TB 的 float32。

## 本书检索器（The Book Retriever）
:label:`subsec_lm_book_retriever`

上面的一切现在成为本部分其余部分所调用的检索器。BM25 在稀疏视图上运行，参数在训练问题上选定。嵌入器精确扫描存储的块向量，因为在 5,324 个块时没有任何索引更快，而 $k = 60$、不需要调过权重的 RRF 融合两份列表。除非给检索器一个重排序器并且一次搜索设置 `rerank_k`，重排序器是关着的，因为它给每次搜索加上约四分之一秒。用 `index='hnsw'` 或 `'ivfpq'` 时，一个 Faiss 索引在首次使用时构建。嵌入器是检索器和后面各章共享的一个常数。

```{.python .input #retrieval-default-embedder}
%%tab pytorch
#@save
# The embedder that the retriever, this chapter and later chapters use
DEFAULT_EMBEDDER = 'Qwen/Qwen3-Embedding-0.6B'
```

一次搜索返回 `Hit` 记录：块 id、最终得分和排名、文本和标题路径，以及每一阶段的得分，使得调用者能看见一个块为何被找到。

```{.python .input #retrieval-retriever-def}
%%tab pytorch
#@save
Hit = collections.namedtuple('Hit',
                             'chunk_id score rank text heading_path scores')

#@save
class BookRetriever:
    """Hybrid retrieval over the book corpus: BM25 over the 'sparse' view
    and a dense embedder over the 'dense' view, fused by reciprocal rank,
    optionally reranked by a yes/no reranker (which reads the 'dense' view
    with the embedder's instruction, BOOK_TASK). dense=None gives a
    BM25-only retriever; index 'flat' scans all chunk vectors, 'hnsw' and
    'ivfpq' build Faiss indexes on first use."""
    # BM25 parameters chosen on the book's training questions
    BM25_PARAMS = dict(k1=1.2, b=0.9, split_identifiers=True)

    def __init__(self, corpus=None, dense=DEFAULT_EMBEDDER, index='flat',
                 reranker=None, fusion='rrf', rrf_k=60, device=None,
                 cache=True, bm25_params=None):
        if fusion != 'rrf' or index not in ('flat', 'hnsw', 'ivfpq'):
            raise ValueError(f'fusion {fusion!r} or index {index!r}')
        self.corpus = d2l.book_corpus() if corpus is None else corpus
        self.bm25_params = dict(self.BM25_PARAMS if bm25_params is None
                                else bm25_params)
        p = self.bm25_params
        self.bm25 = d2l.BM25Index(
            [d2l.bm25_tokenize(t, p['split_identifiers'])
             for t in self.corpus.texts('sparse')], k1=p['k1'], b=p['b'])
        self.dense, self.index, self.reranker = dense, index, reranker
        self.rrf_k, self.cache = rrf_k, cache
        self.device = device or ('cuda' if torch.cuda.is_available()
                                 else 'cpu')
        self._X = self._ann = self._enc = self._rr = self._texts = None

    def _encoder(self):
        if self._enc is None:
            dtype = torch.bfloat16 if self.device != 'cpu' else torch.float32
            self._enc = d2l.load_encoder(
                self.dense, padding_side=d2l._EMBEDDERS[self.dense][
                    'padding_side'], dtype=dtype, device=self.device)
        return self._enc

    def chunk_vectors(self):
        """Unit vectors of the chunks (N, m), float16: the registered set
        for this embedder if there is one, else the local cache, else
        encoded now (and cached)."""
        if self._X is None:
            spec, c = d2l._EMBEDDERS[self.dense], self.corpus
            rev = d2l.HF_ENCODER_REVISIONS[self.dense]
            key = d2l._emb_cache_key(c.version, c.tag, 'dense', self.dense,
                                     rev, 1024, spec['pooling'], '')
            reg = d2l._R3_EMB_KEYS.get(self.dense)
            X = (np.load(d2l.download_keyed(reg)) if c.tag == 'sec512'
                 and reg in d2l.DATA_HUB else
                 d2l._emb_cache_load(key) if self.cache else None)
            if X is None:
                model, tok = self._encoder()
                X = d2l.embed_texts(model, tok, c.texts('dense'),
                                    pooling=spec['pooling'], max_len=1024,
                                    batch_size=16).half().numpy()
                if self.cache:
                    d2l._emb_cache_save(key, X)
            assert X.shape[0] == len(c), 'chunk vectors do not match corpus'
            self._X = torch.tensor(X, device=self.device)
        return self._X

    def _dense_search(self, queries, depth):
        spec = d2l._EMBEDDERS[self.dense]
        model, tok = self._encoder()
        Q = d2l.embed_texts(model, tok, [spec['query_format'].format(
            task=d2l.BOOK_TASK, query=q) for q in queries],
            pooling=spec['pooling'], max_len=512)
        X = self.chunk_vectors()
        if self.index == 'flat':
            S = (Q.to(X.device, X.dtype) @ X.T).float().cpu()
            s, i = S.topk(min(depth, len(X)), dim=1)
            return i.numpy(), s.numpy(), S.numpy()
        if self._ann is None:
            import faiss
            Xf = np.ascontiguousarray(X.float().cpu().numpy())
            m = Xf.shape[1]
            if self.index == 'hnsw':
                self._ann = faiss.IndexHNSWFlat(m, 32,
                                                faiss.METRIC_INNER_PRODUCT)
                self._ann.hnsw.efConstruction, self._ann.hnsw.efSearch = (
                    200, 128)
            else:
                nlist = max(1, len(Xf) // 64)
                self._ann = faiss.index_factory(
                    m, f'IVF{nlist},PQ64', faiss.METRIC_INNER_PRODUCT)
                if len(Xf) < 256 * 39:  # below what Faiss asks per codebook
                    print(f'IVF-PQ: codebooks of 256 centroids trained on '
                          f'{len(Xf):,} vectors')
                    self._ann.pq.cp.min_points_per_centroid = 1
                self._ann.train(Xf)
                self._ann.nprobe = 16
            self._ann.add(Xf)
        s, i = self._ann.search(np.ascontiguousarray(Q.numpy()), depth)
        keep = i >= 0  # Faiss pads with id -1 when it finds fewer
        return [r[k] for r, k in zip(i, keep)], [
            r[k] for r, k in zip(s, keep)], None

    def search_batch(self, queries, k=10, mode='hybrid', rerank_k=None):
        """search for each of several queries."""
        if mode not in ('bm25', 'dense', 'hybrid'):
            raise ValueError(f'mode {mode!r}')
        if self.dense is None:
            if mode == 'dense':
                raise ValueError('a BM25-only retriever has no dense mode')
            mode = 'bm25'
        if rerank_k and not self.reranker:
            raise ValueError('rerank_k needs a retriever with a reranker')
        depth = max(100, k, rerank_k or 0)
        p, ids = self.bm25_params, self.corpus.ids
        bm25 = [self.bm25.scores(d2l.bm25_tokenize(q, p['split_identifiers']))
                for q in queries]
        if mode != 'bm25':
            di, ds, dense_all = self._dense_search(queries, depth)
        out = []
        for j, q in enumerate(queries):
            stages = {'bm25': bm25[j]}
            bm_rank = np.argsort(-bm25[j], kind='stable')[:depth]
            if mode == 'bm25':
                ranked = [(int(i), float(bm25[j][i])) for i in bm_rank]
            else:
                dense_s = (dense_all[j] if dense_all is not None else
                           dict(zip(di[j].tolist(), ds[j].tolist())))
                stages['dense'] = dense_s
                if mode == 'dense':
                    ranked = list(zip(di[j].tolist(), ds[j].tolist()))
                else:
                    ranked = d2l.rrf_fuse([bm_rank.tolist(), di[j].tolist()],
                                          k=self.rrf_k)[:depth]
                    stages['rrf'] = dict(ranked)
            if rerank_k:
                if self._texts is None:
                    self._texts = self.corpus.texts('dense')
                top = [i for i, _ in ranked[:rerank_k]]
                pr = d2l.rerank_yes_no(*self._reranker(), q,
                                       [self._texts[i] for i in top],
                                       instruction=d2l.BOOK_TASK)
                stages['rerank'] = dict(zip(top, pr.tolist()))
                order = np.argsort(-pr, kind='stable')
                ranked = ([(top[o], float(pr[o])) for o in order]
                          + ranked[rerank_k:])  # the rest as fused
            hits = []
            for r, (i, s) in enumerate(ranked[:k], start=1):
                c = self.corpus.chunks[i]
                hits.append(d2l.Hit(c['id'], s, r, c['text'],
                                    c['heading_path'], {
                    name: float(v[i]) if not isinstance(v, dict)
                    else v.get(i) for name, v in stages.items()}))
            out.append(hits)
        return out

    def search(self, query, k=10, mode='hybrid', rerank_k=None):
        """The k best chunks for query as a list of Hit, best first; with
        rerank_k, the reranker reorders the first rerank_k of the fused
        ranking."""
        return self.search_batch([query], k, mode, rerank_k)[0]

    def _reranker(self):
        if self._rr is None:
            self._rr = d2l.load_hf(
                self.reranker,
                revision=d2l.HF_ENCODER_REVISIONS[self.reranker],
                device_map={'': self.device})
        return self._rr

    def release(self):
        """Free the GPU models (query encoder, reranker); a later search
        loads them again."""
        self._enc = self._rr = None
        d2l.lm_free()
```

我们用其默认设置问检索器本章引言的那个问题：书里旧的 `load_array` 辅助函数如何决定要不要打乱？:numref:`sec_lm_text_embeddings` 的原始编码器漏掉了它的段落。除五个命中外，该单元打印单独 BM25、单独嵌入器和融合下第一个相关块的排名。

```{.python .input #retrieval-retriever}
%%tab pytorch
retriever = BookRetriever()
item = next(q for q in DEV if q['qid'] == 'dev-0001')  # the introduction's
for h in retriever.search(item['question'], k=5):      # load_array question
    d2l.print_wrapped(f'{h.rank}. {h.chunk_id}\n   '
                      f'{" > ".join(h.heading_path)}\n   ' + ', '.join(
                          f'{k} {v:.3f}' for k, v in h.scores.items()
                          if v is not None), width=96)
gold = d2l.gold_chunk_ids(item, retriever.corpus)
first = {name: next((h.rank for h in retriever.search(
    item['question'], k=100, mode=mode) if h.chunk_id in gold), 'beyond 100')
         for name, mode in (('BM25', 'bm25'), ('embedder', 'dense'),
                            ('fusion', 'hybrid'))}
print(f'{len(gold)} relevant chunks; rank of the first: ' + ', '.join(
    f'{name} {r}' for name, r in first.items()))
retriever.release()
```

融合把相关块放在第一：书的实用函数一节里的训练实用函数。三种排序都把它放在第一，但裕度非常不同，而这个差别就是比较里标识符差距的缩影。BM25 以很大裕度把该块排在第一，得分 25 对照任何其他块至多 15，因为问题点名 `load_array` 和 `DataLoader`。嵌入器以余弦 0.001 把它放在第一，刚好领先 “A Loader for Every Epoch”，一个关于一般数据加载器的块：本节开篇所担心的那次近失。单独一份列表给出的融合得分至多 $1/61 \approx 0.016$。这个块的 0.033 是两个第一名的 $2/61$。另外四个命中关于加载，数据或保存的权重，在书的别处：在主题上，并且对这个问题没有用处。

前十名里有一个相关块还不是一个答案。语言模型应当读哪些块，以什么次序，读它们多少词元，而当它的答案回来是错的时，是检索失败了还是阅读失败了？:numref:`sec_lm_rag` 把这些块交给一个生成器，并单独测量系统的每一阶段。

## 小结

检索器必须在任何大小的集合里，快速找到回答一个问题的少数段落。由 BM25 排序的词索引，按词的罕见程度给词加权，以及一个向量索引，在不同的问题上失败：在本书上，220 个问题里有 5% 恰好只有其中一个成功。在涉及代码的问题上，BM25 把相关块排得更高。倒数排名融合只从排名合并两份列表，而一个把问题和块一起读的交叉编码器把合并列表的顶部重排成我们测到的最好排序，每个问题大约四分之一秒。当一个集合超出精确扫描时，近似索引放弃精确性。倒排文件扫描少数单元，乘积量化每个向量存储少数几个字节并从一张表读距离，而分层图走向邻居，在我们的测量里比单线程扫描快约 50 倍。编码每个向量相对其单元质心的偏移使误差更小，却仍然找到更少的邻居，因为不同单元里的靠近向量不再共享它们的误差。对照精确搜索的召回率高估了读者所损失的。

## 练习

1. **字节与查表。** 一个 $10^6$ 个段落的集合用 $m = 1{,}024$ 个坐标嵌入。
    1. 比较 float16 存储每个向量的内存，与 $M = 64$ 个块、每个码本 $K = 256$ 个质心的乘积量化器，以及与 $M = 128$、$K = 16$。把码本算进去，摊到集合上。
    1. 计数非对称距离计算下一个问题的运算：构建表并扫描每个码。在哪个 $N$ 之下，构建表比扫描更贵？
    1. 与同一集合的一次精确 float16 扫描的乘加比较。二者中哪一个在 CPU 上受内存带宽限制，以及为何在一张 16,384 个条目的表里查表很快？
   :exlabel:`ex_lm_ret-pq-bytes`

1. **用手做倒数排名融合。**
    1. 在两份长列表里，一个排名为 $(1, 4)$ 的块与一个排名为 $(2, 2)$ 的块竞争。在 $k = 0$ 时谁赢，在 $k = 60$ 时谁赢？大的 $k$ 奖励什么？
    1. BM25 把三个块排成 $(a, b, c)$，嵌入器把它们排成 $(c, a, b)$。计算 $a$、$b$ 和 $c$ 在 $k = 0$ 和 $k = 60$ 时的融合次序，并用 `d2l.rrf_fuse` 核对。
    1. 证明当任一检索器的得分被替换为它们的任何严格递增函数时，RRF 的次序不变。构造三个块，使得一个离群的 BM25 得分改变 $\lambda = 0.5$ 时 z 得分加权和的次序。
   :exlabel:`ex_lm_ret-rrf`

1. **单元的数目。** 有 $N$ 个向量、$n_{\text{list}}$ 个大小相等的单元时，一个问题比较 $n_{\text{list}} + n_{\text{probe}} N / n_{\text{list}}$ 个向量。
    1. 证明这在 $n_{\text{list}} = \sqrt{n_{\text{probe}} N}$ 时最小，并求出最小代价。
    1. 在 $N = 10^6$ 和 $n_{\text{probe}} = 16$ 时，把最小代价与平坦扫描比较。我们压力索引的 1,024 个单元对 16 次探测是否接近最优？
    1. k-means 的单元大小并不相等。一个问题倾向于探测哪些单元，而这会抬高还是降低期望代价？测量压力索引的单元大小，以及一个问题实际比较的向量数。
    1. 正文把 IVF-PQ 的低召回率归咎于对照不同质心编码的邻居。检验这个解释：Faiss 可以在单元内部编码向量本身（在训练之前，对 `faiss.extract_index_ivf` 返回的索引设置 `by_residual = False`）。在 1,024 个单元时，用两种编码在 16 次探测以及探测每个单元时测量对照精确搜索的召回率。先预测结果。哪种编码获胜，赢多少，并且它是否符合那个解释？
   :exlabel:`ex_lm_ret-ivf-cells`

1. **非对称距离的偏差。** 正文显示，对一个与数据独立的问题，非对称距离平均低估平方距离，低估量为平均畸变。
    1. 现在令问题是存储向量之一，$\mathbf{y} = \mathbf{x}$。精确距离和非对称距离给出什么，误差朝哪一边？为何这在搜索存储段落的近重复时要紧？
    1. 也量化问题，并把这个对称距离的期望误差与非对称距离的期望误差比较。
    1. 在核对单元的高斯混合上核对两个答案。
   :exlabel:`ex_lm_ret-adc-bias`

1. [code] **图的旋钮。** ● 先从行走如何停下预测，每层更多链接是否应当在固定的 $\mathit{efSearch}$ 下抬高召回率，以及它们应当花费什么。然后，对压力集合上的 HNSW，测量 $\mathit{efSearch} \in \{16, 32, 64, 128, 256, 512\}$ 在每层 8、16、32 和 64 条链接（Faiss 的 `M`）时对照精确搜索的召回率和 p50 延迟，并记录每种链接数的构建时间和每个向量的字节数。哪一种以最低延迟达到 0.95 的召回率，它在内存和构建时间上花费什么，以及你的预测在哪里错了？
   :exlabel:`ex_lm_ret-hnsw`

1. [code] **BM25 的开关。** 在训练问题上，切开标识符使网格的每一格 Recall@10 变化小于 0.004。找出在 $k_1 = 1.2$ 和 $b = 0.9$ 时关掉切开后第一个命中改变的训练问题。其中有多少是标识符问题，它们朝哪一边移动？从它们的词元解释为何平均把它们藏起来。
   :exlabel:`ex_lm_ret-bm25-switches`

1. [code] **块大小与召回率。** Recall@10 随块的大小增长。加载没有重叠的 256 个词元窗口，`d2l.book_corpus('fixed', size=256, overlap=0)`，并在这些窗口下和在节块下测量开发问题上 BM25 的 Recall@10，连同前十个块的读者会读的词元数。哪种分块“获胜”，按哪个度量？提出一种对二者都公平的比较。
   :exlabel:`ex_lm_ret-chunk-size`

1. [extended] **你自己的一行。** ●● 做下列之一。
    1. 加上一个学习得到的稀疏检索器 SPLADE :cite:`Formal.Piwowarski.Clinchant.2021`（已发布的检查点 `naver/splade-v3`），或一个延迟交互检索器 ColBERT :cite:`Khattab.Zaharia.2020`（`lightonai/GTE-ModernColBERT-v1`，建在 ModernBERT 上），作为开发问题上比较的一行，以及权衡图上的一个点，并带上它每个块的索引大小。
    1. 为一个比压力集合大 $10^4$ 倍的集合设计一个索引，预算为每个问题 100 ms 和 16 GB 内存。从本节的测量估计它的召回率，并说明你会先做哪一次测量。
   :exlabel:`ex_lm_ret-open`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §19.4]{.kicker}

稀疏、稠密与近似检索<br>**本书语料库 · BM25 · 平坦扫描 · 融合 · 重排序 · 倒排文件 · 乘积量化 · HNSW**
:::
:::

::: {.slide title="BM25 与嵌入器各自找到对方漏掉的问题（BM25 and the Embedder Each Find Questions the Other Misses）"}
[问题]{.kicker}

关于本书的 220 个开发问题。回答的段落是否在前十名之中？

| 检索器 | Recall@10 |
|---|---|
| BM25：加权词计数 | 0.96 |
| Qwen3-Embedding-0.6B：每段文本一个向量 | 0.99 |
| 二者之一 | 1.00 |

220 个问题里有 11 个，即 5%，恰好只有其中一个成功：BM25 单独 2 个，嵌入器单独 9 个。

- 仅 BM25：问题点名一个函数 `softmax_weights`；嵌入器把同一主题的十个其他段落排在它之上。
- 仅嵌入器：问题说 “computed”，段落说 “calculated”。

::: {.d2l-note .warn}
而对 $10^8$ 个段落的平坦扫描，每个问题读 200 GB 的 float16 向量。
:::
:::

::: {.slide title="到本幻灯片结束时你能够（By the End of This Deck You Can）"}
[目标]{.kicker}

- 用 BM25 对照倒排索引给问题打分；
- 估计平坦稠密扫描何时受内存限制；
- 按排名融合两种排序，并用交叉编码器重排顶部；
- 推导乘积量化的非对称距离；
- 读一张召回率、延迟和内存的权衡并选择索引。

**贯穿例子：** 本书作为 5,324 个块；由语言模型而不是人写出并核对的 220 个开发问题；其中有 “How does `load_array` decide whether to shuffle?”
:::

::: {.slide title="两个索引找到段落；近似索引使搜索变快（Two Indexes Find the Passages; an Approximate Index Makes Search Fast）"}
[此处何在]{.kicker}

::: {.cols .vc}
::: {.col}
| 推进 | 节 |
|---|---|
| 向量 | 词嵌入 |
| | 预训练编码器 |
| | 来自对比训练的文本嵌入 |
| 寻找 | **稀疏、稠密与近似检索** |
| 使用 | 检索增强生成 |
| | RAG 中的失败与修复 |
:::

::: {.col .narrow}
- **检索什么：** 一个词索引和一个向量索引，合并，然后重排序。
- **多快：** 精确扫描，或一个近似索引。
- **略过：** 训练检索器、学习得到的稀疏检索、延迟交互。
:::
:::
:::

::: {.slide title="语料库是一次提交上的本书，去掉问它的那一部分（The Corpus Is the Book at One Commit, Without the Part That Asks About It）"}
[本书语料库]{.kicker}

| 保留 | 留下 |
|---|---|
| 其他各章，232 份文档 | 语言模型部分：其笔记本持有问题 |
| PyTorch 标签页 | 阁楼、正在退役的 NLP 章、书首 |
| 引用作为标题，文本里的数学 | 幻灯片、练习、文献引用、仅导入的单元 |

- 按**文档**划分，在每章之内：168 训练，32 开发，32 测试。
- 视图：`display` 给生成器，`dense`（长代码截断）给嵌入器，`sparse`（去掉数学）给 BM25。
:::

::: {.slide title="节块跟随文本；窗口切开句子（Section Chunks Follow the Text; Windows Cut Through Sentences）"}
[分块]{.kicker}

GAN 章引言，789 个词元：

| 分块 | 块（词元） | 块从何处开始 |
|---|---|---|
| 节，至多 512 个词元 | 2（459，316） | 在文本处，在资源列表处 |
| 256 的窗口，共享 64 | 4（256，256，256，213） | 四个里三个在句子中间 |

全书：5,324 个节块，中位数 364 个词元；9,447 个窗口。

诸如 `sec512:chapter_transformers/kv-cache#001` 的 id 在一个语料库版本之内保持固定。
:::

::: {.slide title="核对：相关块在排名 1 和 4。nDCG@10 是多少？（Check: Relevant Chunks at Ranks 1 and 4. What Is nDCG@10?）"}
[度量]{.kicker}

$r$：第一个相关块的排名；$\mathrm{rel}_i \in \{0, 1\}$。
Recall@$k$ 问是否，MRR 和 nDCG 问有多早。

| 度量 | 一个问题 |
|---|---|
| Recall@$k$ | 若 $r \le k$ 则为 1 |
| MRR@10 | 若 $r \le 10$ 则为 $1/r$ |
| nDCG@10 | $\sum_{i \le 10} \mathrm{rel}_i / \log_2(i+1)$ 除以其最佳值 |

| 相关排名 | Recall@1 | Recall@5 | MRR@10 | nDCG@10 |
|---|---|---|---|---|
| 3 | 0 | 1 | 0.333 | 0.500 |
| 1 和 4 | 1 | 1 | 1 | ? |

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** $\dfrac{1 + 1/\log_2 5}{1 + 1/\log_2 3} = \dfrac{1.431}{1.631} = 0.877$。
第二个块坐在排名 4 而不是 2。`pytrec_eval` 相符。
:::
:::
:::

::: {.slide title="倒排索引是一个稀疏的项乘块矩阵（An Inverted Index Is a Sparse Term-by-Chunk Matrix）"}
[词索引]{.kicker}

- $\mathbf{W}$：每一项一行，每个块一列；仅当项 $t$ 出现在块 $d$ 里时 $W_{td} > 0$。
- 第 $t$ 行是包含 $t$ 的块的列表。
- 问题项计数 $\mathbf{n}$：全部分数 $= \mathbf{n}^\top\mathbf{W}$，只触及问题的那些行。
- 项：小写的词和数字；诸如 `BookRetriever` 的标识符也被切成 `book`、`retriever`。

::: {.d2l-note}
一个十个词的问题读十个列表，无论语料库多大。
:::
:::

::: {.slide title="BM25 使重复的词饱和并折减长块（BM25 Saturates Repeated Words and Discounts Long Chunks）"}
[BM25]{.kicker}

$$W_{td} = \mathrm{idf}(t)\,\frac{\mathrm{tf}_{td}}{\mathrm{tf}_{td} + k_1\big(1 - b + b\,|d|/\overline{|d|}\big)}, \quad \mathrm{idf}(t) = \log\Big(1 + \frac{N - \mathrm{df}_t + 0.5}{\mathrm{df}_t + 0.5}\Big)$$

$\mathrm{tf}_{td}$：$t$ 在块 $d$ 里的计数；$|d|$：其长度；
$\mathrm{df}_t$：包含 $t$ 的块；$N$：全部块。

| 出现次数，$k_1 = 1.2$，$b = 0.75$ | 1 | 2 | 5 | $\infty$ |
|---|---|---|---|---|
| idf 的份额，平均长度 | 0.45 | 0.63 | 0.81 | 1 |
| idf 的份额，两倍平均 | 0.32 | 0.49 | 0.70 | 1 |

::: {.d2l-note}
罕见词计数最多：在 5,324 个块上，出现在一个块里的项 idf 为 8.2，出现在一半块里的项为 0.69。
:::
:::

::: {.slide title="在训练问题上调 BM25 在开发上没有增益（Tuning BM25 on Training Questions Gains Nothing on Dev）"}
[核对与调参]{.kicker}

- 对 200 个训练问题中的 200 个，与 `bm25s` 库有相同的第一块；得分相符到 $4 \times 10^{-7}$。
- 在 5,614 个训练问题上 24 个设置的网格：Recall@10 从 0.915 到 0.934。
- 选定：$k_1 = 1.2$，$b = 0.9$，标识符切开。
- 开发 Recall@10：两种设置下都是 0.96，在每个问题上相同。

::: {.d2l-note .rule}
在训练问题上调参，绝不要在你报告的那些问题上。平坦网格不给调参留下显示的空间。
:::
:::

::: {.slide title="平坦扫描是一次矩阵乘积，在批量 1 时受内存限制（A Flat Scan Is One Matrix Product, Limited by Memory at Batch 1）"}
[平坦扫描]{.kicker}

$\mathbf{S} = \mathbf{Q}\mathbf{X}^\top$，$N$ 个块，$B$ 个问题，$m = 1{,}024$：$2NmB$ 次运算，float16 下读 $2Nm$ 字节。一个问题：每字节一次运算。RTX 4090 的脊点，计算和内存花费相等时间处：每字节约 160 次运算。

| 矩阵 | 批量 | 测得 | 屋顶线 |
|---|---|---|---|
| 书，$N = 5{,}324$，11 MB | 1 | 0.05 ms | 0.011 ms |
| 合成，$N = 131{,}072$，256 MiB | 1 | 0.33 ms | 0.27 ms |
| 合成，$N = 131{,}072$，256 MiB | 220 | 0.7 ms | 0.36 ms |

批量 220：每字节约 220 次运算，越过脊点，因此由算术设定界限；每个问题 0.003 ms。

::: {.d2l-note}
对本书，编码问题（一批 220 个时每个约 1 ms）比扫描更贵。
:::
:::

::: {.slide title="倒数排名融合需要排名，不需要得分（Reciprocal-Rank Fusion Needs Ranks, Not Scores）"}
[融合]{.kicker}

$$s(d) = \sum_r \frac{1}{k + \mathrm{rank}_r(d)}, \qquad k = 60$$

- 一份列表第一，另一份第三：$1/61 + 1/63 = 0.0323$。
- 只在一份列表第一：$1/61 = 0.0164$。
- 排名 10 比排名 1 少 13%：接近一次投票。
- 得分融合必须先对每份列表做 z 得分（减去其均值，除以其标准差）；稠密权重 $\lambda = 0.7$ 在训练问题上选定。

*来源：Cormack、Clarke 和 Büttcher（2009），他们发现 $k = 60$ 接近最优但并不关键。*
:::

::: {.slide title="交叉编码器读这一对，因此它只能重排一份短列表（A Cross-Encoder Reads the Pair, So It Can Only Reorder a Short List）"}
[重排序]{.kicker}

| | 双编码器 | 交叉编码器 |
|---|---|---|
| 读取 | 问题和块分开 | 这一对一起 |
| 块上的工作 | 一次，在任何问题之前 | 每个问题一次 |
| 每个问题的代价 | 一次编码，一次扫描 | 每个候选一次前向 |
| 书上每个问题的 ms | 约 1（成批） | 20 个约 230，100 个约 1,200 |

Qwen3-Reranker-0.6B：对 “Does this chunk meet the query?”，$P(\text{yes}) = e^{z_\text{yes}} / (e^{z_\text{yes}} + e^{z_\text{no}})$

::: {.d2l-note}
20 个块每个问题约四分之一秒：对一份短列表负担得起，对整个集合不行。
:::
:::

::: {.slide title="核对：我们重排前 20 个。Recall@100 会怎样？（Check: We Rerank the First 20. What Happens to Recall@100?）"}
[核对]{.kicker}

重排序器给融合后的前 20 个块打分，并按 $P(\text{yes})$ 排序。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 什么也不发生，Recall@20 也不动。重排序只排列它被给予的块；它只对低于其深度的 $k$ 改变 Recall@$k$。
:::
:::
:::

::: {.slide title="融合改善排序，重排 20 个再次改善，100 个没有加上任何东西（Fusion Improves the Ranking, Reranking 20 Improves It Again, 100 Adds Nothing）"}
[检索器比较]{.kicker}

| 开发，220 个问题 | Recall@1 | Recall@10 | nDCG@10 | ms |
|---|---|---|---|---|
| BM25 | 0.76 | 0.96 | 0.82 | 约 0.2 |
| 嵌入器 | 0.70 | 0.99 | 0.81 | 约 1 |
| RRF | 0.80 | 0.99 | 0.86 | 约 1 |
| RRF + rerank@20 | 0.84 | 0.99 | 0.89 | 约 230 |
| RRF + rerank@100 | 0.84 | 0.99 | 0.89 | 约 1,200 |

在同样问题上成对：融合排序好于嵌入器（nDCG@10 +0.05）和好于 BM25（+0.04），两个区间都不含 0；重排 20 个再加 0.03；重排 100 个没有加上任何东西。

::: {.d2l-note}
20 之外没有空间：除一个问题外，前 20 个融合块已经持有一个相关块。
:::
:::

::: {.slide title="在标识符问题上 BM25 把相关块排得更高（On Identifier Questions BM25 Ranks Relevant Chunks Higher）"}
[BM25 对照嵌入器]{.kicker}

标识符问题：问题或其参考答案包含代码，例如一个带点的名字或一次调用。

| 嵌入器 − BM25 | Recall@10 | nDCG@10 |
|---|---|---|
| 全部，220 | +0.03，区间不含 0 | 在噪声之内 |
| 标识符，80 | 在噪声之内（BM25 多两个） | **BM25 领先 0.09**（p 0.007） |
| 其他，140 | +0.06，区间不含 0 | 在噪声之内 |

标识符问题来自 28 份文档。符号翻转检验：随机翻转每份文档的平均差；p 是总和一样大的频率。

::: {.d2l-note .warn}
“稠密胜过 BM25” 是关于一份语料库、一套问题和一个模型的主张。
:::
:::

::: {.slide title="倒排文件扫描 1,024 个单元中的 16 个：少 33 倍向量，快约 35 倍（An Inverted File Scans 16 of 1,024 Cells: 33 Times Fewer Vectors, About 35 Times Faster）"}
[倒排文件]{.kicker}

k-means 把空间切成 $n_\text{list}$ 个单元；一个问题扫描其 $n_\text{probe}$ 个最近单元：

$$\text{vectors compared} = n_\text{list} + n_\text{probe}\,N / n_\text{list}$$

$N = 67{,}853$：$1{,}024 + 16 \times 66 \approx 2{,}100$ 而不是 67,853。
在一个 CPU 线程上测得：约 0.4 ms 对照 16 ms。

::: {.d2l-note .warn}
未探测单元边界另一侧的邻居永远看不见：对照精确搜索的召回率 0.85。
:::
:::

::: {.slide title="乘积量化每个向量存储 64 字节并从一张表读距离（Product Quantization Stores 64 Bytes per Vector and Reads Distances from a Table）"}
[推导]{.kicker}

I. 把 $\mathbf{x} \in \mathbb{R}^m$ 切成 $M$ 个块；用 $K$ 个质心 $\mathbf{c}_{j,i}$ 中最近者的索引 $i_j$ 替换块 $j$。

II. 平方距离是对坐标的和，因此对一个精确的问题 $\mathbf{y}$

$$\|\mathbf{y} - \hat{\mathbf{x}}\|^2 = \sum_{j=1}^M T_j[i_j], \qquad T_j[i] = \|\mathbf{y}^{(j)} - \mathbf{c}_{j,i}\|^2$$

III. 表：每个问题一次 $Km$ 次乘加；然后每个码 $M$ 次查表。

$m = 1{,}024$，$M = 64$，$K = 256$：64 字节而不是 float32 下的 4,096；码本 1 MiB。IVF-PQ 在倒排文件内部编码相对单元质心的偏移：误差更小，但边界两侧的邻居不再共享码。
:::

::: {.slide title="核对：两次手算查表。问题离该码有多远？（Check: Two Look-Ups by Hand. How Far Is the Question From the Code?）"}
[最小情形]{.kicker}

$m = 4$，$M = 2$，$K = 2$；码本 $\{(1,0), (0,1)\}$ 和 $\{(1,1), (-1,0)\}$；$\mathbf{x} = (0.9, 0.2, -0.8, 0.1)$，$\mathbf{y} = (1, 1, 0, 0)$。

| | 质心 0 | 质心 1 |
|---|---|---|
| $(1, 1)$ 的 $T_1$ | 1 | 1 |
| $(0, 0)$ 的 $T_2$ | 2 | 1 |

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 码 $(0, 1)$，$\hat{\mathbf{x}} = (1, 0, -1, 0)$：
$T_1[0] + T_2[1] = 2$，而真实平方距离是 1.30。距离的误差 $|\sqrt{1.30} - \sqrt{2}| = 0.27 \le \|\mathbf{x} - \hat{\mathbf{x}}\| = 0.32$。
:::
:::
:::

::: {.slide title="在单元内编码偏移降低误差，却仍然损失邻居（Coding Offsets Within Cells Lowers the Error and Still Loses Neighbors）"}
[IVF-PQ，每个单元都被探测]{.kicker}

@!retrieval-ivfpq-cells

- 更多单元：更短的偏移，均方误差 0.41 → 0.30。
- 然而对照精确搜索的召回率从 0.70 降到 0.63：在 1,024 个单元时，十个最近的里只有一半与第一个共享单元。

::: {.d2l-note}
具有相同码的靠近向量共享它们的误差；跨过边界时误差独立。损失在编码里，不在探测里。
:::
:::

::: {.slide title="HNSW 行走一张分层图；它的内存主要是向量（HNSW Walks a Layered Graph; Its Memory Is Mostly the Vectors）"}
[图]{.kicker}

- 每个向量连到近邻；一次搜索朝问题行走，并在没有邻居更近时停下，可能停在死胡同。
- 上层持有一个缩小的随机子集，带长链接；行走在那里穿过，并在底层细化。
- 每层至多 32 条链接（Faiss 的 `M`），底层 64；构建时 $\mathit{efConstruction} = 200$ 个候选。
- 搜索时 $\mathit{efSearch}$ 个候选让行走从死胡同退回：用召回率换时间的那个旋钮。
- 内存：每个向量 4,096 字节向量加上图的 272。

*来源：Malkov 和 Yashunin（2020）；这里用 Faiss 构建。*
:::

::: {.slide title="HNSW 达到精确邻居的 0.97，比扫描快约 50 倍（HNSW Reaches 0.97 of the Exact Neighbors About 50 Times Faster Than the Scan）"}
[权衡，67,853 个向量]{.kicker}

@!retrieval-tradeoff

标记面积：每个向量的字节数。左：对照精确搜索的召回率。右：书的问题的开发 Recall@10。
:::

::: {.slide title="任务召回率下降远小于对照精确搜索的召回率（Task Recall Drops Far Less Than Recall Against Exact Search）"}
[哪种召回率]{.kicker}

| 索引，一个 CPU 线程 | 对照精确搜索 | 开发 Recall@10 |
|---|---|---|
| 平坦扫描 | 1.00 | 0.99 |
| IVF-Flat，16 次探测 | 0.85 | 0.97 |
| IVF-PQ，64 字节，16 次探测 | 0.59–0.60 | 0.90–0.94 |

IVF-PQ：三个 k-means 种子上的范围。

对照精确搜索计数全部十个邻居；读者需要十个里有一个相关块。

::: {.d2l-note}
对照精确搜索的召回率测量索引；任务召回率测量用户注意到的东西。
:::
:::

::: {.slide title="BookRetriever 按排名融合 BM25 与嵌入器；重排序器可选（BookRetriever Fuses BM25 and the Embedder by Rank; the Reranker Is Optional）"}
[本书检索器]{.kicker}

- BM25（$k_1 = 1.2$，$b = 0.9$）以及对存储的 Qwen3-Embedding-0.6B 向量的精确扫描，用 $k = 60$ 的 RRF 融合。
- `rerank_k` 加上 Qwen3-Reranker-0.6B；`index='hnsw'` 或 `'ivfpq'` 为更大的集合构建一个 Faiss 索引。
- 每个 `Hit` 携带每一阶段的得分：

| “How does `load_array` decide whether to shuffle?” | 该段落的排名 |
|---|---|
| BM25：名字匹配，得分 25 对照至多 15 | 1 |
| 嵌入器：领先 “A Loader for Every Epoch” 0.001 | 1 |
| 融合，$1/61 + 1/61 = 0.033$ | 1 |
:::

::: {.slide title="核对：十亿个向量和 128 GB 内存。哪个索引？（Check: A Billion Vectors and 128 GB of Memory. Which Index?）"}
[核对]{.kicker}

每个向量的字节数：float32 4,096；HNSW 约 4,370；IVF-PQ64 码 64。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** Float32 需要 4 TB，图更多，因此用 IVF-PQ：64 GB 的码加上 id。用磁盘上的精确向量对最好的候选重打分，因为 64 字节码在这里只找到精确邻居的约 0.6。
:::
:::
:::

::: {.slide title="收束（Recap）"}
[收束]{.kicker}

- BM25 0.96，嵌入器 0.99 Recall@10；5% 只被其中一个找到；两者一起找到全部 220 个。
- BM25 把标识符问题排得更高：nDCG@10 高 0.09。`load_array` 问题：BM25 以很大裕度第一，嵌入器以 0.001 第一。
- RRF：相对嵌入器 nDCG@10 +0.05，相对 BM25 +0.04；rerank@20：再加 0.03，每个问题约四分之一秒。
- 67,853 个向量：HNSW 精确邻居的 0.97，比单线程扫描快约 50 倍；IVF-PQ 每个向量 64 字节，对照精确搜索的召回率约 0.6，任务召回率在 k-means 种子上 0.90 到 0.94。
- 在更多单元里编码偏移：误差更小（0.41 → 0.30），找到的邻居更少（0.70 → 0.63）。

**下一节：** 语言模型应当读哪些块，以及当它的答案是错的时哪一阶段失败了。
:::
