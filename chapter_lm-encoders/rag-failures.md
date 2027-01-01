# 检索增强生成中的失败与修复（Failures and Fixes in Retrieval-Augmented Generation）
:label:`sec_lm_rag_fixes`

假定你已经建成 :numref:`sec_lm_rag` 的流水线（pipeline），并正看着它答错的 21 个 `dev` 问题。自然的冲动是开始修复。大多数建造这类系统的人都有一个偏爱的修补：更小的块（chunk）、改写后的查询（query）、提示（prompt）里更多的段落（passage）、对生成器（generator）更严厉的指令。每一种都说得通，并且每一种都有一篇报告增益的论文。然而这条基线（baseline）已经把一个相关块放进 220 个可回答问题中 213 个的上下文（context），而打开 :numref:`sec_lm_rag` 的那个错误答案，其段落排在第一。这些偏爱里哪一种能帮助这样一个系统，我们又如何知道？

本节由测量来选择。我们一次改变一个阶段（stage），并在同样的问题上与基线比较。我们按丢掉错误答案的第一个阶段给它们分类。并且我们测试最大那一类的修复，它在任何失败被计数之前就写下，而 240 个 `test` 问题只被读一次。这些都不是新的：医学已经这样运行临床试验数十年，对照在同样的病人上测量，分析在数据进来之前固定。这里程序将比任何修补都更要紧。随后一段短推导问：仅凭答案，能否教会检索器（retriever）生成器能用哪些段落。本节以更长的上下文窗口（context window）不断提出的问题收尾：当整章都能装进提示时，检索（retrieval）是否还需要？

开头的单元加载 :numref:`sec_lm_rag` 所建成的东西：它的配置（configuration）、带两个检索器的语料库（corpus）、记录下的答案连同评判模型（judge）的裁决（verdict），以及库里用于成对区间（paired interval）的辅助函数。它们不含新想法，第一次阅读可以跳到 :numref:`subsec_lm_rag_stages`。与那里一样，一次正常运行回放记录下的答案和裁决，而 `D2L_RERUN` 重新生成它们。

```{.python .input #rag-failures-failures-and-fixes-in-retrieval-augmented-generation-1}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #rag-failures-failures-and-fixes-in-retrieval-augmented-generation-2}
%%tab pytorch
import json
import os
import pandas as pd
import random
import re
import textwrap
import time
import transformers
import warnings
```

```{.python .input #rag-failures-failures-and-fixes-in-retrieval-augmented-generation-3}
%%tab pytorch
# The settings of the previous section: reading its records checks them
d2l.HF_REVISIONS['Qwen/Qwen3.5-9B'] = (  # pinned in the notebook, as there
    'c202236235762e1c871ad0ccb60c8ee5ba337b9a')
GEN, RERANKER = d2l.RAG_GENERATOR, d2l.RAG_RERANKER
EMB = d2l.DEFAULT_EMBEDDER
REV = {GEN: d2l.HF_REVISIONS[GEN],
       **{m: d2l.HF_ENCODER_REVISIONS[m] for m in (EMB, RERANKER)}}
GPU = torch.cuda.is_available()
ARTIFACTS, CONFIGS = d2l.RAG_ARTIFACTS, d2l.RAG_CONFIGS
BASE, STAGES, CONTROLS = d2l.RAG_BASE, d2l.RAG_STAGES, d2l.RAG_CONTROLS
RERUN = d2l._rag_rerun()  # here: rag-cards, -gen-stages, -gen-fix
assert GPU or not RERUN - {'rag-cards'}, 'answers need a GPU'
K, BUDGET, DEPTH = BASE['k'], BASE['budget'], 50  # passages; tokens; ranking
BATCH = BASE['batch']  # prompts per batch
QUICK = False  # True: 80 stratified dev and test items (development only)
assert not (QUICK and RERUN), 'QUICK results are never saved'
CONCURRENCY, N_CARDS = 8, 50  # requests in flight when judged; cards
CARD_GIB = 21.5  # estimates; measured peaks add 0.4-1.5 (23.6 GiB usable)
```

```{.python .input #rag-failures-failures-and-fixes-in-retrieval-augmented-generation-4}
%%tab pytorch
QA = {s: d2l.book_qa(s) for s in ('train', 'dev', 'test')}  # test: once
DEV, TEST = (QA[s].subset(80) if QUICK else QA[s] for s in ('dev', 'test'))
ITEMS = {q['qid']: q for qa in QA.values() for q in qa}
CORPUS = d2l.book_corpus()  # structure-aware chunks of at most 512 tokens
FIXED = d2l.book_corpus('fixed', size=256, overlap=64)
RET = {'sections': d2l.BookRetriever(CORPUS, reranker=RERANKER),
       'fixed': d2l.BookRetriever(FIXED, reranker=RERANKER)}
CHUNKS = {c['id']: c for R in RET.values() for c in R.corpus.chunks}
CLUSTER = d2l._rag_clusters(ITEMS.values(), CORPUS)  # qid: its document
mem = lambda m, n, b: d2l.config_memory(transformers.AutoConfig
                                        .from_pretrained(m, revision=REV[m]),
                                        n, b)
g, e, r = mem(GEN, 3300, BATCH), mem(EMB, 512, 16), mem(RERANKER, 1024, 16)
KEEP_GEN = (g['weights'] + e['weights'] + r['weights'] + max(
    e['activations'], r['activations'])) / 2**30 < CARD_GIB
print(f'{len(DEV)} dev and {len(TEST)} test questions; {len(CORPUS):,} '
      f'section chunks and {len(FIXED):,} windows')
```

```{.python .input #rag-failures-failures-and-fixes-in-retrieval-augmented-generation-6}
%%tab pytorch
GENS = d2l._rag_load_gens(RERUN)  # the answers and their verdicts
JUD = d2l._rag_load_judgments(d2l._rag_run_path('rag-judge', RERUN))
boot, ci, paired = d2l._rag_boot, d2l._rag_ci, d2l._rag_paired
scores = lambda c, split='dev': d2l._rag_scores(  # per-question scores
    c, split, GENS, JUD, RET, ITEMS, CLUSTER, CONCURRENCY)
ready = lambda *c, split='dev': d2l._rag_ready(  # are all of c's verdicts in?
    c, split, GENS, JUD, RERUN, CONCURRENCY)
S = {'base': scores('base')} if ready('base') else {}
print(f'{len(GENS):,} recorded answers in {GENS.config.nunique()} '
      f'configurations, {len(JUD):,} judgments')
if S:
    print(f'baseline accuracy on dev: '
          f'{boot(S["base"].accuracy, cluster=S["base"].cluster)}')
```

## 一次改变一个阶段（Changing One Stage at a Time）
:label:`subsec_lm_rag_stages`

在我们生成哪怕一个答案之前，我们已经大致知道检索一侧的一处改动能增益多少。可回答问题上的准确率（accuracy）是命中上的准确率与未命中上的准确率的混合：命中（hit）是上下文持有一个相关块的那些问题，未命中（miss）是其余的（:numref:`sec_lm_rag`）。基线在 220 个可回答问题中有 213 次命中，因此一个完美检索器大约能加上 0.02，远在 240 个问题所给出的约 $\pm 0.03$ 的成对区间之内。检索在本书上几乎没有剩下的空间，因为问题从它的段落起草并复用它们的词（:numref:`sec_lm_text_embeddings`）；在一个更难的集合上，这一平衡可以反过来。对上下文的次序或长度的改动作用在生成器如何阅读上，而混合并不界住它们。

分块（chunking）先来，因为它可以在任何答案被生成之前测量。节块（section chunk）跟随书的标题和段落。256 个词元（token）的固定窗口（fixed window），重叠 64，不顾文本切开。二者中哪一个覆盖更多？Recall@$k$ 不能公平地比较它们，因为五个节块持有的文本多于五个窗口。预算（budget）为 $T$ 个词元下的覆盖（coverage），即 :numref:`subsec_lm_rag_pipeline` 的 `cov@T`，改为固定文本量：它是可回答问题中，按排名次序取到 $T$ 个词元的前若干块持有至少一个金标准片段（gold span）一半的份额。

```{.python .input #rag-coverage}
%%tab pytorch
ANS = [q for q in DEV if q['answerable']]
mode = 'hybrid' if GPU else 'bm25'  # the CPU path: no dense vectors of
COV = {}                            # the 9,447 fixed windows
for name, tag in (('sections', 'sec512'), ('fixed', 'fix256o64')):
    R = RET[name]
    hits = R.search_batch([q['question'] for q in ANS], k=DEPTH, mode=mode)
    R.release()
    for T in (1000, 2000, 3000):
        COV[tag, T] = np.array([d2l.cov_at_budget(
            [h.chunk_id for h in hs], q, R.corpus, T)
            for hs, q in zip(hits, ANS)], float)
cl = np.array([CLUSTER[q['qid']] for q in ANS])
print(f'{len(ANS)} answerable dev questions, {mode} retrieval')
print(pd.DataFrame({T: {'sections': boot(COV['sec512', T], cluster=cl),
                        'fixed 256/64': boot(COV['fix256o64', T], cluster=cl),
                        'fixed - sections': boot(COV['fix256o64', T],
                                                 COV['sec512', T], cl)}
                    for T in (1000, 2000, 3000)}).T.rename_axis('cov@T')
      .to_string())
```

当预算紧时节块覆盖更多：在 1,000 个词元时问题的 0.91，对照窗口的 0.86，一个 0.05 的间隙，其区间排除零。一节把一个片段完整持有，而一个窗口可能把它切开，并且重叠窗口把预算的一部分花在它们重复的文本上。到 3,000 个词元时二者都找得到空间，间隙缩小到 0.01，远在噪声之内。

覆盖说金标准文本在上下文里，并不说生成器使用它。为此我们必须生成。每一个回答问题的配置都是实验的一个臂（arm），如 :numref:`sec_lm_rag`。基线用倒数排名融合 BM25 和稠密（dense）排序，并按最好优先传递前五个节块，没有重排序器（reranker）。下一个单元用五个改变它的臂回答 240 个 `dev` 问题：

- 固定窗口代替节块，每个问题至多得到其基线上下文的词元数；
- 由生成器把问题改写成一个搜索查询，并由重排序器重排融合后的前 50；
- 基线上下文按相反次序，最好的块挨着问题；
- 1,500 个词元的预算，按排名次序填满，没有五个块的限制；
- 同样，预算为 6,000 个词元。

第二个臂弯曲一次一处改动的规则，并且是有意的。一个改写后的查询可能偏离问题，因此它与一个护栏一起测试：重排序器读原来的问题，并重排改写所找到的东西。因此该臂给基线加上两个阶段，其结果属于这一对。

第六个臂是对照（control）而不是候选。装填在会超过基线词元数的那个窗口之前停止，因此固定窗口得到的上下文词元略少于基线，而一次损失可能来自缺失的词元而不是来自切开。对照 `fixed-over` 装填窗口，直到它们超过基线的词元数不到一个窗口，因此得到的上下文略多于基线。

```{.python .input #rag-stages}
%%tab pytorch
def context_tokens(recs):
    """Tokens of the context of each answer record: the budget that
    'fixed' gets for the same question."""
    return {r['qid']: sum(CHUNKS[i]['n_tokens'] for i in r['context_ids'])
            for r in recs}

if 'rag-gen-stages' in RERUN:
    names = os.environ.get('D2L_RAG_STAGES', ','.join(STAGES + CONTROLS))
    names = names.split(',')
    assert set(names) <= set(STAGES + CONTROLS), names
    path = d2l._rag_run_path('rag-gen-stages', RERUN)  # the others are kept
    if not os.path.exists(path):  # from an earlier run, else registered
        path = d2l.lm_registered(ARTIFACTS['rag-gen-stages'][0])
    recs = [r for r in d2l._rag_records([path]).to_dict('records')
            if r['config'] not in names]
    tokens = context_tokens(GENS[(GENS.config == 'base') &
                                 (GENS.split == 'dev')].to_dict('records'))
    for name in names:
        c = CONFIGS[name]
        budgets = ({q: t + c.get('over', 0) for q, t in tokens.items()}
                   if c['budget'] == 'base' else None)
        recs += d2l._rag_run_configs([name], DEV, RET, KEEP_GEN, DEPTH,
                                     budgets=budgets)
    d2l._rag_save_gens('rag-gen-stages', recs)
    GENS = d2l._rag_load_gens(RERUN)
rows, BEST = [], None
for c in STAGES + CONTROLS:
    if not (ready('base', c) and 'base' in S):
        continue
    s = scores(c)
    d = s.merge(S['base'], on='qid', suffixes=('', '_b'))
    r = ci(d.accuracy, d.accuracy_b, d.cluster)[0]
    tokens = context_tokens(GENS[(GENS.config == c) & (GENS.split == 'dev')]
                            .to_dict('records'))
    rows.append({'configuration': c,
                 'accuracy': boot(s.accuracy, cluster=s.cluster),
                 'faithful': boot(s.faithful, cluster=s.cluster),
                 'cite precision': boot(s.cite_precision, cluster=s.cluster),
                 'accuracy - base': boot(d.accuracy, d.accuracy_b, d.cluster),
                 'context tokens': f'{np.mean(list(tokens.values())):,.0f}',
                 's per answer': f'{s.latency_s.mean():.2f}',
                 'delta': r.mean, 'excludes 0': r.ci[0] > 0 or r.ci[1] < 0})
if rows:
    T = pd.DataFrame(rows)
    for cols in (['accuracy', 'faithful', 'cite precision'],  # two tables:
                 ['accuracy - base', 'context tokens', 's per answer']):
        print(T[['configuration'] + cols].to_string(index=False))  # width
    print(f'intervals excluding 0: {list(T.configuration[T["excludes 0"]])}')
if sum(r['configuration'] in STAGES for r in rows) == len(STAGES):
    stages = T[T.configuration.isin(STAGES)]  # the rule of the fix step
    BEST = stages.configuration[stages.delta.idxmax()]
    print(f'the largest dev gain: {BEST}')
```

没有一处改动可测地抬高了准确率。唯一的增益，来自 6,000 个词元的预算，约 +0.01，区间从 $-0.03$ 到 +0.05；相反次序以及带重排序的改写，结果大约与基线持平。在检索一侧，这正是混合所预测的。在生成器一侧，这是一个发现：生成器并没有因为另一种次序或三倍的文本而可测地读得更好。

两处损失教得更多。固定窗口损失了 0.09。它们的上下文比基线略少，约 1,600 个词元对照 1,700，但对照排除了词元计数：以约 1,800 个词元，窗口仍然损失了 0.05。覆盖只解释不到一半的损失。在接近窗口自身的预算下，它们的覆盖落后 0.02 到 0.05。一个掉出覆盖的问题最坏从命中上的准确率落到未命中上的准确率，约低 0.6，因此这样的间隙至多能花费约 0.01 到 0.03。其余是切开本身，而覆盖对它是盲的：它把金标准片段的一半计为找到，而一个窗口可以持有那一半并切掉另一半里的关键事实（key fact）（练习 :exref:`ex_lm_rag-whole-span`）。跟随文档结构的块把一个段落保持完整，并且它们给出了更好的答案。

更少的上下文在覆盖下降处花费准确率。1,500 个词元的预算，约 1,300 个上下文词元，损失了 0.06，而覆盖从 2,000 个词元时的 0.97 降到 1,000 个词元时的 0.91。相比之下，更多的上下文对准确率什么也没做：6,000 个词元的预算，约 5,800 个上下文词元，没有可测的增益，并把每个答案的时间翻了一倍。

一条事先固定的规则把 `dev` 增益最大的阶段改动带到 `test`，只读一次，以看这么小的增益能否在新问题上存活。该单元的最后一行点名 6,000 个词元的预算，以 240 个里两个裁决领先于其他。但 `test` 已经被读过。它被读过一次，用评判模型更早的 8 比特构建的裁决，当时同一条规则点名相反次序。一个在每次裁决改动之后再次被读的测试集（test set）会变成开发数据，因此我们不再读它：相反次序是 `test` 被读时所带的阶段改动，在下一小节的末尾。

## 按阶段的失败（Failures by Stage）
:label:`subsec_lm_rag_failures`

没有一处改动在平均上有帮助。也许那 21 个错误答案以不同方式失败，每一个需要它自己的修补，而它们上的平均把这一点藏起来。为了弄清，`classify_failure` 按流水线次序对每个错误答案问六个问题，并把答案归咎于丢掉它的第一个阶段：

1. 一个不可回答问题被作答了：一次*错误作答*（false answer）。
2. 第一阶段前 50 里没有相关块：*未检索到*（not retrieved）。
3. 一个相关块在前 50 里但不在上下文里：*排名过低*（ranked low）。
4. 一个相关块在上下文里而答案弃答（abstain）：一次*错误弃答*（false abstention）。
5. 一个相关块在上下文里，并且答案忠实于段落，却不正确：*被忽略*（ignored）。答案停留在段落之内，仍然漏掉其中一个所持有的关键事实。
6. 一个相关块在上下文里而答案不忠实：*未得到支持*（unsupported）。

次序比名字更要紧：第一个成立的问题决定，因此每个错误答案恰好得到一个类别。名字反过来描述答案做了什么，而不是为何；*被忽略*说事实在那里却没有进入答案，而这就是规则所能看见的全部。:numref:`fig_lm_rag_stages` 把每个类别放在其阶段旁边。

```{.python .input #rag-failures-failures-by-stage-1}
%%tab pytorch
#@save
def classify_failure(result, item, judge_out, corpus, depth=50):
    """The stage at which an answer failed: 'correct'; an unanswerable item
    answered: 'false_answer'; an answerable one: 'not_retrieved' (no
    relevant chunk in the first-stage top depth), 'ranked_low' (one there,
    none in the context), 'false_abstain' (one in the context, yet the
    answer abstains), 'ignored' (faithful to the context, not correct) or
    'unsupported' (not faithful). 'unjudged' when the judge gave no
    verdict that the class depends on: such an answer has no class."""
    r = result._asdict() if hasattr(result, '_asdict') else result
    true = lambda v: isinstance(v, (bool, np.bool_)) and bool(v)
    given = lambda v: isinstance(v, (bool, np.bool_))
    if not given(judge_out['correct']):
        return 'unjudged'
    if true(judge_out['correct']):
        return 'correct'
    if not item['answerable']:
        return 'false_answer'
    rel = d2l.gold_chunk_ids(item, corpus)
    if not rel & set(r['context_ids']):
        return ('ranked_low' if rel & set(list(r['ranked_ids'])[:depth])
                else 'not_retrieved')
    if d2l._rag_abstained(r['answer']):
        return 'false_abstain'
    if not given(judge_out.get('faithful')):
        return 'unjudged'
    return 'ignored' if true(judge_out['faithful']) else 'unsupported'
```

每个类别有它自己的修复（:numref:`tab_lm_rag_fixes`），在任何类别被计数之前，连同 :numref:`sec_lm_rag` 的配置写进 `d2l.RAG_FIXES`。

:失败类别（failure class）、每一类归咎的阶段，以及在失败被计数之前为它写下的修复。
:label:`tab_lm_rag_fixes`

| 类别 | 阶段 | 事先写下的修复 |
|---|---|---|
| 未检索到 | 第一阶段检索 | 把改写后问题的第三种排序与 BM25 和稠密排序融合 |
| 排名过低 | 重排序、组装 | 重排前 100 并传递八个块 |
| 被忽略 | 生成 | 引用支持句，然后作答；最好的段落放在两端；留出 500 个新词元 |
| 未得到支持 | 生成 | 丢掉它所引用的段落不支持的每一句，由生成器评判 |
| 错误作答 | 生成 | 在 `train` 上调过的重排序器得分之下弃答 |
| 错误弃答 | 生成 | 在段落之后陈述弃答规则 |

为何先把修复写下？一个在读过失败之后选定的修复拟合于它们，并且它在同样问题上的增益是乐观的，如同任何在测试数据上做出的选择。修复事先固定之后，数据只决定哪一类最大，而笔记本（notebook）按规则做出那个决定。实验科学称此为*预注册*（pre-registration）：分析在数据被看见之前写下。它是本节的硬纪律，因为它禁止我们在读过一次失败之后最想做的那一件事，即为它发明一个修复。

下一个单元带区间计数各类别，并打印五张*失败卡片*（failure card），即一次失败连同其问题、答案、排序和裁决的记录。评判模型的三个裁决是 :numref:`sec_lm_rag` 的那些：若一个答案陈述每一个关键事实，它就是正确的；若段落支持其中的每一条陈述，它就是忠实（faithful）的；若它所引用的段落本身就足够，它就是得到支持的。Claude Opus 5.5 也读了每张卡片并标注其类别，而该单元把这些标签，再次是一个模型的，与规则的比较。

```{.python .input #rag-failures}
%%tab pytorch
CLASSES = ['not_retrieved', 'ranked_low', 'ignored', 'unsupported',
           'false_answer', 'false_abstain']

def classes(config, split='dev'):
    """The failure class (or 'correct') of each judged answer."""
    s = scores(config, split)
    corpus = RET[CONFIGS[config]['chunking']].corpus
    return s.assign(cls=[d2l.classify_failure(r, ITEMS[q], v, corpus, DEPTH)
                         for q, r, v in zip(s.qid, s.record, s.verdicts)])

def class_shares(cls):
    """Count, share and 95% interval of each class among cls (items
    resampled: a multinomial bootstrap)."""
    out = {}
    for c in CLASSES:
        x = (cls == c).to_numpy(float)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            r = d2l.bootstrap_ci(x) if len(x) > 1 else None
        out[c] = (int(x.sum()), x.mean() if len(x) else np.nan,
                  *(r.ci if r else (np.nan, np.nan)))
    return pd.DataFrame(out, index=['count', 'share', 'lo', 'hi']).T

def cites_relevant(row):
    """Whether an answer cites a passage that holds a gold span."""
    ctx, gold = row.record['context_ids'], d2l.gold_chunk_ids(ITEMS[row.qid],
                                                              CORPUS)
    return any(ctx[int(n) - 1] in gold for n in row.record['cited_ids']
               if 0 < int(n) <= len(ctx))  # citations count from 1

LARGEST = FIX = None
if ready('base'):
    BC = classes('base')
    fails = BC[~BC.cls.isin(['correct', 'unjudged'])]
    SH = class_shares(fails.cls)
    SH['cites a relevant passage'] = [
        sum(cites_relevant(r) for r in fails[fails.cls == c].itertuples())
        for c in CLASSES]
    n_un = (BC.cls == 'unjudged').sum()
    print(f'{len(fails)} of {len(BC) - n_un} judged base answers on dev are '
          f'not correct ({n_un} unjudged, left out)')
    print(SH.assign(count=SH['count'].astype(int), share=lambda d: d.apply(
        lambda r: f'{r.share:.2f} [{r.lo:.2f}, {r.hi:.2f}]', axis=1))
          [['count', 'share', 'cites a relevant passage']].to_string())
    LARGEST = max(CLASSES, key=lambda c: SH.loc[c, 'count'])  # ties: order
    nxt = max((c for c in CLASSES if c != LARGEST),
              key=lambda c: SH.loc[c, 'count'])
    most = SH.loc[LARGEST, 'lo'] > SH.loc[nxt, 'hi']
    FIX = f'fix-{LARGEST}'
    print(f'the largest class: {LARGEST} ({"most failures: its interval "
          "lies above the next" if most else "the intervals overlap"}, '
          f'next {nxt})\nits fix, written down before counting: '
          f'{ {k: v for k, v in CONFIGS[FIX].items() if BASE[k] != v} }')
    rng = random.Random(0)
    sample = sorted(rng.sample(list(fails.qid), min(N_CARDS, len(fails))))
    F_ = fails.set_index('qid')
    cards = [dict(
        qid=q, type=ITEMS[q]['type'], question=ITEMS[q]['question'],
        reference=ITEMS[q]['reference'], key_facts=ITEMS[q]['key_facts'],
        answer=F_.loc[q, 'answer'], ranked_ids=F_.loc[q, 'record'][
            'ranked_ids'][:10], context_ids=F_.loc[q, 'record']['context_ids'],
        relevant=sorted(d2l.gold_chunk_ids(ITEMS[q], CORPUS)),
        cited_ids=F_.loc[q, 'record']['cited_ids'],
        verdicts=F_.loc[q, 'verdicts'], rule=F_.loc[q, 'cls'], labeller=None)
        for q in sample]
    for card in cards[:5]:
        hit = bool(set(card['relevant']) & set(card['context_ids']))
        print('\n' + textwrap.fill(
            f'[{card["rule"]}] {card["qid"]} ({card["type"]}): '
            f'{card["question"]}', 96, subsequent_indent='    '))
        print(textwrap.fill(f'answer: {card["answer"][:300]}', 96,
                            initial_indent='  ', subsequent_indent='    '))
        print(f'  relevant chunk in the context: {hit}\n  verdicts: '
              f'{card["verdicts"]}')
    if 'rag-cards' in RERUN:  # the agent's labels are added before upload
        d2l.lm_save_table(ARTIFACTS['rag-cards'][1], pd.DataFrame(cards),
                          on=['qid'], key=ARTIFACTS['rag-cards'][0])
    path = d2l._rag_run_path('rag-cards', RERUN)
    labelled = [c for c in (d2l.read_jsonl(path).to_dict('records')
                            if path else []) if c.get('labeller')]
    if labelled:
        rule = dict(zip(BC.qid, BC.cls))  # by the current verdicts
        agent = pd.Series({c['qid']: c['labeller']['label']
                           for c in labelled})
        now = agent.index.map(rule)
        print(f'\nthe agent ({labelled[0]["labeller"]["model"]}) against the '
              f'rule on {len(agent)} cards: agreement '
              f'{np.mean(agent.values == now.values):.2f}')
        print(pd.crosstab(pd.Series(now, name='rule'),
                          pd.Series(agent.values, name='agent')))
        f = now != 'correct'  # the cards of failures
        a, r = agent.values[f], now.values[f]
        print(f'on the {f.sum()} failures: the agent agrees with the rule on '
              f'{(a == r).sum()},\n  calls {(a == "correct").sum()} correct '
              f'and blames another stage on '
              f'{((a != r) & (a != "correct")).sum()}')
    else:
        print('\nthe cards carry no labels of a second labeler yet')
```

21 次失败中没有一次发生在第一阶段检索，而这正是命中率让我们预期的。被忽略是最大的一类，8 次失败或它们的 0.38，但它的区间 [0.19, 0.57] 与未得到支持的区间重叠，后者是 7 次失败和 [0.14, 0.52]。二十一次失败是一个小样本，要分成六路，并且它们说不出两类中哪一类更大。

最后一列显示两个最大类别所共有的东西。8 个被忽略答案中有 5 个引用一个持有答案的段落，而全部 7 个未得到支持的也如此。在这些答案里，生成器找到了正确的段落，甚至指向了它。然后它漏掉了段落所陈述的一个关键事实，或加上了一条它们并不支持的主张。

我们能在多大程度上信任这些类别？21 次失败每一个都有一张卡片，而标注者（labeler）在其中 12 张上与规则一致，0.57。它称 4 个为正确，并在 5 个上归咎于另一个阶段。那四个是标注者接受而我们的评分不接受的答案。在三个里，评判模型坚持一个标注者发现已被陈述、尽管笨拙的关键事实。在一个里，一个不可回答问题用 :numref:`sec_lm_rag` 的弃答句 “I cannot answer this from the provided passages” 以外的话被拒绝，而这是我们的评分计为拒绝的唯一回复。在另外五个归属里，三个把一个未得到支持的答案追溯到一个排在上下文之下的相关块：答案超出了它的段落，因为它所需要的段落缺失了。

规则和标注者关于一个答案是否错的分歧，大约与关于它在何处出错的分歧一样经常。两个最大类别表现不同，这对接下来要紧。规则即将挑选的类别，被忽略，是标注者最经常确认的：8 个答案中的 6 个。在 7 个未得到支持的答案里它只确认 2 个，并把 3 个归咎于排序。

让我们回到打开 :numref:`sec_lm_rag` 的那个答案。它由一条固定规则挑选：按问题 id，第一个 `dev` 答案，其上下文持有一个相关块，评判模型称其不正确，并且其卡片被标注者给了与规则相同的类别。要求两个评分者一致时，这个例子不太可能、尽管并非一定是评判模型的错误。

```{.python .input #rag-opening-item}
%%tab pytorch
# The rule: the first base dev answer (in qid order) with a relevant chunk
# in its context that the judge called incorrect, and whose failure card
# carries the same class from the second labeler as from the rule: a
# failure of the pipeline that two graders agree on, not a judge error
path = d2l._rag_run_path('rag-cards', RERUN)
LABEL = {c['qid']: c['labeller']['label'] for c in (
    d2l.read_jsonl(path).to_dict('records') if path else [])
    if c.get('labeller')}
if 'base' in S and LABEL:
    B = S['base']
    cls = [d2l.classify_failure(r, ITEMS[q], v, CORPUS, DEPTH)
           for q, r, v in zip(B.qid, B.record, B.verdicts)]
    pick = [(q, c) for q, c, h in zip(B.qid, cls, B.hit) if h == 1 and c in (
        'ignored', 'unsupported', 'false_abstain') and LABEL.get(q) == c]
    d2l.print_wrapped(f'{len(pick)} base answers qualify: ' + ', '.join(
        f'{q} ({c})' for q, c in pick), width=96)
    row = B.set_index('qid').loc[pick[0][0]]
    q, rec = ITEMS[pick[0][0]], row.record
    rel = d2l.gold_chunk_ids(q, CORPUS)
    rank = next(i for i, c in enumerate(rec['ranked_ids'], 1) if c in rel)
    wrap = lambda t: textwrap.fill(t, 96, subsequent_indent='    ')
    print('\n' + wrap(f'{q["qid"]} ({q["type"]}): {q["question"]}'))
    print(wrap(f'reference: {q["reference"]}'))
    print(wrap(f'key facts: {q["key_facts"]}'))
    print(f'first relevant chunk at rank {rank}; context:')
    for n, c in enumerate(rec['context_ids'], 1):
        print(f'  [{n}] {c.split(":")[1]}' + (' (relevant)' if c in rel
                                               else ''))
    n, c = next((n, c) for n, c in enumerate(rec['context_ids'], 1)
                if c in rel)
    last = re.split(r'(?<=[.!?])\s+', CHUNKS[c]['text'].strip())[-1]
    print(wrap(f'last sentence of [{n}]: {last}'))
    print(wrap(f'answer: {rec["answer"]}'))
    print(f'verdicts: {row.verdicts}\nclass: {pick[0][1]}, by the rule and '
          'by the second labeler')
```

回答的段落排在第一，并且它的最后一句，打印在上面并在 :numref:`sec_lm_rag` 开头被引用，持有缺失的关键事实。答案引用第二和第三个段落，并漏掉不会给出任何警告。该段落既没有缺失也没有被矛盾。它被忽略了。而缺失的事实正是用户最需要的：没有任何东西告诉你，你的模型有一部分没有在训练。

规则取失败最多的类别，被忽略，尽管 21 次失败不能把它排在未得到支持之上；一条事先固定的规则无论如何决定，而这正是它的用途。它的修复要求生成器在作答之前先引用：抄写段落中回答该问题的句子，每一句带其段落编号，然后才写出答案。一个已经被抄出来的事实应当更难被漏掉。该修复还把最好的段落放在上下文的两端，即模型读得最可靠的位置，并允许 500 个新词元而不是 300，因为引用（citation）先来。

这不是 `test` 被读时所带的修复。用评判模型更早的 8 比特构建时，未得到支持一类更大，11 次失败对照 10 次，因此规则挑选了针对未得到支持答案的修复，而 `test` 被读了一次，带着那个修复和相反次序。那个修复在答案写出之后核对它。答案被拆成句子，并对每一句询问生成器：它所引用的段落是否支持其中的每一个事实，一个从两个标签的概率读出的是或否，如同重排序器读它的得分（score）。核对拒绝的句子被丢掉，不引用任何东西的句子也被丢掉，因为没有任何东西能支持它；一个没有剩下句子的答案弃答。用 4 比特评判模型时，两类换了位置，差一次失败，这在 21 次失败的噪声之内。我们不为新的选择再次读 `test`。该单元只在 `dev` 上运行针对被忽略答案的修复，并报告 `dev` 上的两个修复，以及在它们被读过的地方，`test` 上更早的修复和相反次序。

```{.python .input #rag-fix}
%%tab pytorch
def tune_threshold():
    """The reranker score below which the false-answer fix abstains: the
    cut that best separates train unanswerable items from as many train
    answerable ones (balanced accuracy), by the best reranker score of
    each base context."""
    un = [q for q in QA['train'] if not q['answerable']]
    an = d2l.BookQA([q for q in QA['train'] if q['answerable']],
                    'train').subset(len(un), seed=0)
    pipe = d2l.RAGPipeline(RET['sections'], None, None, k=K,  # retrieval
                           budget_tokens=BUDGET, depth=DEPTH,
                           abstain_below=0.0)
    s = np.array([p['top_score'] for p in pipe.prepare(un + list(an))])
    y = np.r_[np.ones(len(un)), np.zeros(len(an))]
    cuts = np.unique(s)
    bal = [((s[y == 1] < t).mean() + (s[y == 0] >= t).mean()) / 2
           for t in cuts]
    print(f'abstain below {cuts[np.argmax(bal)]:.3f} (train balanced '
          f'accuracy {max(bal):.2f})')
    return float(cuts[np.argmax(bal)])

def read_rule(recs):
    """The rule that test was read with (a dict), from the records of
    rag-gen-fix: the only records that carry one. None before test."""
    rules = {r for r in recs if isinstance(r, str)}
    assert len(rules) <= 1, 'test is read once'
    return json.loads(rules.pop()) if rules else None

if 'rag-gen-fix' in RERUN:
    assert FIX, 'the fix needs the judged base run (rag-judge)'
    assert BEST, 'test is read once, with the best stage: judge every stage'
    t = time.time()
    thr = tune_threshold() if LARGEST == 'false_answer' else None
    run = lambda name, items, **kw: d2l._rag_run_config(
        name, items, RET, KEEP_GEN, DEPTH, **kw)
    path = d2l.lm_registered(ARTIFACTS['rag-gen-fix'][0])
    old = d2l._rag_records([path]).to_dict('records') if path else []
    if read_rule([r.get('rule') for r in old]) is None:  # test, once
        recs = run(FIX, DEV, threshold=thr)
        base = run('base', TEST)  # the only reads of test in the chapter
        recs += base
        for name in [FIX] + ([BEST] if CONFIGS[BEST] != CONFIGS[FIX]
                             else []):
            recs += run(name, TEST, budgets=context_tokens(base) if
                        CONFIGS[name]['budget'] == 'base' else None,
                        threshold=thr if name == FIX else None)
        rule = json.dumps(dict(largest=LARGEST, fix=FIX, best=BEST,
                               threshold=thr))  # what test was read with
        recs = [dict(r, rule=rule) for r in recs]
    else:  # test was read with an earlier rule: the new fix on dev only
        old = [r for r in old if r['config'] != FIX or r['split'] != 'dev']
        recs = old + [dict(r, rule=None) for r in run(FIX, DEV,
                                                      threshold=thr)]
    d2l._rag_save_gens('rag-gen-fix', recs)
    GENS = d2l._rag_load_gens(RERUN)
    print(f'rag-gen-fix regenerated in {(time.time() - t) / 60:.1f} min, '
          f'{d2l.lm_peak()}')
RULE = read_rule(GENS.rule) if 'rule' in GENS else None
READ = []  # the configurations read on test, besides the baseline
if RULE:
    READ = [RULE['fix']] + ([RULE['best']] if RULE['best'] != RULE['fix']
                            else [])
    print(f'test was read once, with the fix {RULE["fix"]} and the stage '
          f'{RULE["best"]}' + ('' if RULE['threshold'] is None else
                              f', abstaining below a reranker score of '
                              f'{RULE["threshold"]:.3f} (tuned on train)'))
    if FIX != RULE['fix']:  # the verdicts changed after test was read
        print(f'with the verdicts as they stand now the rule picks {FIX}; '
              'it is run on dev only,\n  and test is not read again')
    if BEST != RULE['best']:  # stage deltas within noise: a tie can move
        print(f'with the verdicts as they stand now the largest dev gain is '
              f'{BEST};\n  test was read once, with {RULE["best"]}, and is '
              'not read again')
    BEST = RULE['best']  # the stage that test was read with

FIXES = [FIX] + [c for c in READ if c != FIX and CONFIGS[c] != CONFIGS[
    BEST]]  # the fix of the rule now, then the one test was read with
if FIX and ready('base', FIX):
    rows = []
    for split, arms in (('dev', FIXES + [BEST] * bool(BEST)),
                        ('test', READ)):
        for c in arms:
            if not ready('base', c, split=split):
                continue
            a, b = scores(c, split), scores('base', split)
            rows.append({'split': split, 'configuration': c,
                         'accuracy - base': paired(a, b, 'accuracy'),
                         'cite precision - base': paired(
                             a, b, 'cite_precision')})
    print(pd.DataFrame(rows).to_string(index=False))
    arms = ['base'] + [BEST] * bool(BEST) + FIXES
    print('accuracy:\n' + pd.DataFrame({split: {c: boot(
        scores(c, split).accuracy, cluster=scores(c, split).cluster)
        for c in arms if (split == 'dev' or c in ['base'] + READ)
        and ready(c, split=split)} for split in ('dev', 'test')}
                                       ).to_string())
    b = scores('base').set_index('qid')
    AFTER = {}
    for fx in FIXES:
        if not ready(fx):
            continue
        f, AFTER[fx] = scores(fx).set_index('qid'), classes(fx)
        lost = b.index[b.answerable & (b.accuracy == 1)
                       & (f.accuracy[b.index] == 0)]
        print(f'\n{fx}: {len(lost)} answerable dev questions right in base, '
              'wrong with the fix\n(by class: ' + ', '.join(
                  f'{c} {n}' for c, n in AFTER[fx].set_index('qid').cls[
                      lost].value_counts().items()) + '); the first:')
        if not len(lost):
            continue
        q = min(lost)  # the first answerable dev question the fix lost
        d2l.print_wrapped(f'{q}: {ITEMS[q]["question"]}', width=96)
        for name, sc in (('base', b), (fx, f)):
            print(textwrap.fill(f'{name}: {sc.answer[q][:300].rstrip()} ...',
                                96, initial_indent='  ',
                                subsequent_indent='    '))
    print(pd.DataFrame({'base': BC.cls.value_counts(), **{
        fx: d.cls.value_counts() for fx, d in AFTER.items()}})
          .reindex(CLASSES + ['correct', 'unjudged']).fillna(0).astype(int)
          .to_string())
```

两个修复都没有奏效。针对被忽略答案的修复把 `dev` 准确率从 0.91 降到 0.83，差 0.08，区间从 $-0.14$ 到 $-0.04$，并且它所瞄准的类别反而变大，从 8 个被忽略答案到 17 个。抄写句子并没有让生成器陈述它所需要的事实。更大的损害来自一个意外的侧面：基线在 20 个不可回答问题中的 19 个上拒绝，修复只拒绝 7 个，因此错误作答从 1 升到 13。被要求引用时，生成器在问题附近的段落里找到可以引用的句子并从它们作答，或用自己的话解释段落不够，而没有我们的评分计为拒绝的弃答句。该修复丢掉了基线答对的 16 个可回答问题，其中 11 个落入被忽略一类本身。

针对未得到支持答案的修复做得更差。它把准确率在 `dev` 上从 0.91 降到 0.77，在 `test` 上从 0.86 降到 0.78，差 0.15 和 0.09，并且两个成对区间都排除零。然而它做了它被建成要做的事：引用精确率（citation precision）上升，在 `dev` 上 0.02，在 `test` 上 0.04，区间在零之上。它所保留的答案更好地引用了它们的段落，并且其中更少是对的。它丢掉了基线答对的 36 个可回答 `dev` 问题，并且它所瞄准的类别几乎没有动，从 7 个未得到支持的答案到 6 个。

那 36 个去了哪里？十四个变成错误弃答：答案什么也没剩下，而一个空答案弃答。二十一个变成被忽略：剩下的忠实于段落并且缺少一个关键事实。核对只是修复的一半。另一半丢掉每一个不引用任何东西的句子，未经阅读，因为没有段落能支持它。那一半假定一个引用它所陈述之物的生成器，而我们的并不总是如此。被要求引用其段落时，它可能在一句里陈述答案，并在下一句里引用段落。

它丢掉的第一个问题，即该单元所打印的，是本章引言的 `load_array` 问题。基线的答案用三句说，一句也没有引用，`is_train` 作为 `shuffle` 传给 `DataLoader`；第四句为它们全部引用了段落。修复只保留了第四句：“This behavior is defined in the function signature and implementation within the provided code [1].” 它得到支持，并且它什么也没有回答。练习 :exref:`ex_lm_rag-tolerant` 问 36 个里有多少只因未引用的句子而丢掉。

两个修复都从 `dev` 失败中选定，因此 `dev` 本可以讨好它们；它们在那里仍然输掉，并且对在 `test` 上被读的那一个，`test` 同意。我们现在也不去寻找一个更好的修复，例如一个保留未引用句子的：一个通过看这些结果找到的修复，需要一个新的测试集才能被相信。本节的结果里，这是要记住的那一个。两个看似合理的修补，每一个都在任何失败被计数之前写下并按规则应用，使系统变差，并且它们所瞄准的失败里没有任何东西警告我们。一个修复是否奏效取决于它的机制以及它所作用的模型的习惯，并且只有一次运行把二者一起测试。

阶段改动并不比噪声更好。在 `test` 上相反次序把准确率改变了 +0.004，区间从 $-0.03$ 到 +0.04，而在 `dev` 上，用 4 比特评判模型的裁决，改变了 $-0.008$。更早的裁决把它排在阶段改动的第一，而新的裁决把 6,000 个词元的预算排在第一；`test` 无论哪边都什么也找不到。一条挑选近乎相等的数中最大者的规则挑选的是噪声。我们不为任何其他改动再次读 `test`：一个在 `dev` 上每次改动之后再次被读的测试集变成开发数据。

图一眼显示这些结果。左边，两个修复都把失败移进其他类别：引用修复移进被忽略和错误作答，句子核对移进被忽略和错误弃答。右边是闭卷（closed-book）（没有段落的臂）、基线、相反次序和两个修复在 `dev` 上的准确率和引用精确率。叉号是 `test`，只读一次，针对基线、相反次序和针对未得到支持答案的修复：0.86、0.87 和 0.78。后两个落在它们的 `dev` 区间之内，而基线的落在它自己的区间之下一点，该区间从 0.87 到 0.95。两套独立的 240 个问题的准确率仅因噪声就会相差那么多；与基线的差，把每个问题与它自己配对，在两个划分上一致。每个臂都与基线比较，而不是与其他臂比较。

```{.python .input #rag-failure-plot}
%%tab pytorch
if FIX and ready('closed', 'base', FIX):
    d2l.use_svg_display()
    steps = ['closed', 'base'] + [BEST] * bool(BEST) + FIXES
    dev = {c: scores(c) for c in steps}
    test = {c: scores(c, 'test') for c in steps[1:]  # read once, if at all
            if c in ['base'] + READ and ready(c, split='test')}
    series, waterfall, marks = {}, {}, {'test': ('x', {})}
    for name, df in [('base', BC)] + list(AFTER.items()):
        sh = class_shares(df.cls[df.cls != 'unjudged'])  # judged only
        series[name] = (sh.share, sh.lo, sh.hi)
    for m, label in (('accuracy', 'accuracy'),
                     ('cite_precision', 'citation precision')):
        est = [ci(dev[c][m], cluster=dev[c].cluster)[0] for c in steps]
        waterfall[label] = tuple(  # closed book cites nothing: no point
            [np.nan if r is None else f(r) for r in est]
            for f in (lambda r: r.mean, lambda r: r.ci[0],
                      lambda r: r.ci[1]))
        xs = [i for i, c in enumerate(steps) if c in test]
        marks['test'][1][label] = (xs, [test[steps[i]][m].mean()
                                        for i in xs])
    with d2l.plt.rc_context({'font.size': 14}):  # legible on a slide
        _, axes = d2l.plt.subplots(1, 2, figsize=(10, 4.4),
                                   layout='constrained')
        d2l.plot_intervals([c.replace('_', ' ') for c in CLASSES], series,
                           'failure class', 'share of dev questions',
                           axes=axes[0])
        axes[0].set_ylim(top=1.7 * axes[0].get_ylim()[1])  # room for
        axes[0].legend(loc='upper right')  # the legend above the bars
        d2l.plot_intervals(steps, waterfall, 'configuration', 'dev score',
                           axes=axes[1], marks=marks)
```

在这些修复之外有一大片本节并不测量的文献，从变换查询并在生成期间再次检索，到用强化学习（reinforcement learning）学到的检索、压缩上下文和结构化索引（:numref:`sec_lm_encoders_fr`）。这些方法中的每一种都可以用本节的程序来评判。

## 对检索到的文档边缘化（Marginalizing over Retrieved Documents）
:label:`subsec_lm_rag_marginal`

一个稠密检索器在一个问题和一个相关段落的对上训练，用对比损失（contrastive loss）（:numref:`sec_lm_text_embeddings`）。没有人告诉它生成器能否使用它所找到的段落。仅凭答案能否教会它这一点？我们的流水线甚至不能问，因为它把检索当作预处理：段落被选定、拼接并阅读。给检索增强生成（retrieval-augmented generation, RAG）其名字的模型 :cite:`Lewis.Perez.Piktus.ea.2020` 改为把检索到的文档当作一个隐变量（hidden variable），这使系统成为一个概率模型，其查询编码器（query encoder）和生成器可以一起训练。这是我们关于 RAG 的两节里唯一的证明。它很短，并且它的最后一行回答刚才问的问题。

设 $x$ 为问题，$y = (y_1, \ldots, y_n)$ 为答案，$z$ 为一份文档。检索器给每份文档一个得分 $s_z$ 和概率 $p(z \mid x) = \mathrm{softmax}(\mathbf{s})_z$，而生成器一次读一份文档。*RAG-Sequence* 为整个答案抽取一份文档：

$$p_S(y \mid x) = \sum_z p(z \mid x) \prod_{t=1}^{n} p(y_t \mid x, z, y_{<t}).$$
:eqlabel:`eq_lm_rag_seq`

*RAG-Token* 可以为每个词元抽取一份新文档：

$$p_T(y \mid x) = \prod_{t=1}^{n} \sum_z p(z \mid x)\, p(y_t \mid x, z, y_{<t}).$$
:eqlabel:`eq_lm_rag_token`

RAG-Sequence 问哪一份文档解释答案；RAG-Token 让每个词元由支持它的无论哪一份文档来解释。对一份文档二者重合。它们不同的最小情形有两份文档和两个词元。设 $p(z \mid x) = (0.6, 0.4)$，设文档 1 给两个词元概率 0.9 和 0.2，文档 2 给 0.1 和 0.8。那么

$$
\begin{aligned}
p_S &= 0.6 \cdot 0.9 \cdot 0.2 + 0.4 \cdot 0.1 \cdot 0.8 = 0.140,\\
p_T &= (0.6 \cdot 0.9 + 0.4 \cdot 0.1)(0.6 \cdot 0.2 + 0.4 \cdot 0.8) = 0.2552.
\end{aligned}
$$

每份文档支持答案的一半，并且只有 RAG-Token 把两半合起来：多段落问题的最小形式。我们的流水线也合起段落，通过对它们的拼接做注意力（attention），用一个长提示而不是每份文档一次短的通过。

对语料库的求和太大，因此它在 $p(z \mid x)$ 最大的 $k$ 份文档上运行，即检索到的集合 $\mathcal{K}$。那丢掉了什么？写 $L_z = p(y \mid x, z)$，$p_S^{(k)}$ 为限制在 $\mathcal{K}$ 上的和，以及 $m_k = \sum_{z \in \mathcal{K}} p(z \mid x)$ 为检索器在 $\mathcal{K}$ 上的质量。（实现通常在 $\mathcal{K}$ 上重新归一化 $p(z \mid x)$；练习 :exref:`ex_lm_rag-topk` 显示下面的界仍然成立。）丢掉的项非负，并且每个 $L_z$ 至多为 $\max_z L_z$，因此

$$0 \le p_S - p_S^{(k)} = \sum_{z \notin \mathcal{K}} p(z \mid x)\, L_z \le (1 - m_k) \max_z L_z.$$
:eqlabel:`eq_lm_rag_topk`

截断误差（truncation error）至多是检索器放在检索到的集合之外的概率质量，因为没有 $L_z$ 超过 1。一个概率尖锐的检索器损失很少；一个把质量铺开的检索器可以损失很多，无论其排序有多好。

生成器如何教检索器？我们对 :eqref:`eq_lm_rag_seq` 的对数关于一个得分求导。

**命题。** 设 $p(z \mid x, y) = p(z \mid x) L_z / p_S(y \mid x)$ 为答案已知之后文档上的后验（posterior）。那么

$$\frac{\partial \log p_S(y \mid x)}{\partial s_z} = p(z \mid x, y) - p(z \mid x).$$
:eqlabel:`eq_lm_rag_grad`

**证明。** 写 $\log p_S = \log \sum_{z'} e^{s_{z'}} L_{z'} - \log
\sum_{z'} e^{s_{z'}}$。第一项关于 $s_z$ 的导数是 $e^{s_z} L_z / \sum_{z'} e^{s_{z'}} L_{z'}$，即后验；第二项的是 $e^{s_z} / \sum_{z'} e^{s_{z'}}$，即先验（prior）。$\blacksquare$

让我们读这个结果。因为后验是 $p(z \mid x)\, L_z / p_S$，梯度（gradient）是 $p(z \mid x)(L_z / p_S - 1)$：一份文档的得分在它比文档平均更好地解释答案时上升，按检索器的概率加权，并在它解释得更差时下降。没有标签说哪份文档是相关的。那是仅从答案能学到的很多。但它是通过生成器的眼睛学到的。若生成器忽略每一份文档，$L_z$ 对所有都相同，后验等于先验，并且检索器什么也学不到。若它忽略一个相关段落而其他段落很好地解释答案，被忽略的段落落到平均之下，并且它的得分下降。因此对我们问题的回答是一个有保留的是：检索器学习生成器使用哪些段落，而那些并不总是相关的那些。

这一形式是一般的。取潜在选择 $z$ 上的任何边缘似然（marginal likelihood），并对其对数关于 $p(z \mid x)$ 的参数求导。结果是后验下的一个期望，$\nabla \log p(y \mid x) = \mathbb{E}_{p(z \mid x, y)}[\nabla \log p(z \mid x)]$，即 :numref:`sec_mdl-latent-em-elbo` 的 E 步所计算的同一个后验。对一个 softmax 先验，它是后验减去先验。该单元对照自动微分（autograd）核对梯度、对每个 $k$ 的界、一份和三份文档的两种边缘化，以及手算的情形。

```{.python .input #rag-marginal}
%%tab pytorch
g = torch.Generator().manual_seed(0)
s = torch.randn(8, dtype=torch.float64, generator=g, requires_grad=True)
L = torch.rand(8, dtype=torch.float64, generator=g)  # p(y | x, z)
prior = s.softmax(0)  # the retriever's p(z | x)
torch.log((prior * L).sum()).backward()
post = (prior * L / (prior * L).sum()).detach()
err = (s.grad - (post - prior.detach())).abs().max().item()
print(f'gradient of log p(y | x) - (posterior - prior): {err:.1e}')
assert err < 1e-12
p, gaps = (prior * L).sum().item(), []
order = prior.argsort(descending=True)
for k in range(1, 9):  # p_S^(k): the k documents of largest prior
    top = order[:k]
    gap = p - (prior[top] * L[top]).sum().item()
    bound = (1 - prior[top].sum().item()) * L.max().item()
    assert -1e-15 <= gap <= bound + 1e-15
    gaps.append((k, gap, bound))
print(pd.DataFrame(gaps, columns=['k', 'p - p_k', 'bound']).round(4)
      .to_string(index=False))
s2 = s.detach().clone().requires_grad_()
torch.log((s2.softmax(0) * 0.3).sum()).backward()  # a constant likelihood
assert s2.grad.abs().max() < 1e-15

def p_seq_tok(pz, P):
    """RAG-Sequence and RAG-Token probabilities of an answer: pz the
    retriever's probabilities (D,), P the token probabilities (D, T)."""
    return (pz * P.prod(1)).sum().item(), (pz @ P).prod().item()

P3 = torch.rand(3, 3, dtype=torch.float64, generator=g)
pz3 = torch.rand(3, dtype=torch.float64, generator=g).softmax(0)
seq, tok_ = p_seq_tok(pz3, P3)
one = p_seq_tok(torch.ones(1, dtype=torch.float64), P3[:1])
assert abs(seq - tok_) > 1e-6 and abs(one[0] - one[1]) < 1e-15
print(f'three documents, three tokens: p_S {seq:.4f}, p_T {tok_:.4f}; '
      f'one document: both {one[0]:.4f}')
pz = torch.tensor([0.6, 0.4], dtype=torch.float64)  # the case by hand
P = torch.tensor([[0.9, 0.2], [0.1, 0.8]], dtype=torch.float64)
print('two documents, two tokens:\n  p_S = 0.6 * 0.9 * 0.2 + 0.4 * 0.1 * '
      '0.8 = {:.3f}\n  p_T = (0.6 * 0.9 + 0.4 * 0.1)(0.6 * 0.2 + 0.4 * 0.8) '
      '= {:.4f}'.format(*p_seq_tok(pz, P)))
```

梯度与后验减去先验相符到舍入误差，低于 $10^{-16}$；每一个截断误差都落在其界上或之下（在 $k = 5$ 时，0.028 对照 0.037）；并且手算的情形给出 0.140 和 0.2552。

## 代价与长上下文（Cost and Long Context）

我们的流水线拼接而不是边缘化，并且每个段落加上生成器必须阅读的提示词元。每个阶段在时间上花费多少？最后一个单元报告每个配置的词元和每个答案的秒数，然后一次一个问题地给检索和重排序计时。

```{.python .input #rag-cost}
%%tab pytorch
print(GENS[GENS.split == 'dev'].groupby('config', sort=False).agg(
    prompt_tokens=('n_prompt_tokens', 'mean'),
    new_tokens=('n_new_tokens', 'mean'),
    s_per_answer=('latency_s', 'mean')).round(2).to_string())
R = RET['sections']
qs = [q['question'] for q in DEV.subset(50 if GPU else 3, seed=1)]
depth = DEPTH if GPU else 5  # the CPU path reranks five chunks of one
R.search_batch(qs[:1], k=DEPTH)  # load the query encoder
t = time.time()
hits = [R.search(q, k=DEPTH) for q in qs]
t_ret = (time.time() - t) / len(qs)
pipe = d2l.RAGPipeline(R, None, None, rerank_k=depth)  # no generation
pipe._rerank(qs[:1], [[h.chunk_id for h in hits[0][:2]]])  # load it
rr = qs if GPU else qs[:1]
t = time.time()
pipe._rerank(rr, [[h.chunk_id for h in hs[:depth]] for hs in hits])
t_rr = (time.time() - t) / len(rr)
R.release()
print(f'one question at a time: retrieval {1000 * t_ret:.0f} ms '
      f'({len(qs)} questions), reranking {depth} chunks {1000 * t_rr:.0f} '
      f'ms ({len(rr)} questions)')
```

第一阶段检索便宜，每个问题约 30 ms。重排 50 个块不便宜：约半秒，几乎是生成器花在一个基线答案上的时间的一半。容易忘记重排序器，一个 0.6 billion 参数的模型，对每个问题读 50 对问题和块。基线不用它，并且阶段实验没有给出加上它的理由。

提示是上下文加上指令和问题，大约再多 240 个词元。生成时间在 1,500 和 2,100 个提示词元之间几乎不动，每个答案约 1.1 到 1.3 s。在 6,300 个词元时它翻倍，到 2.6 s，部分因为这样长的提示以四而不是八的批量运行。带重排序的改写每个答案约 1.9 s，因为生成器先写出查询，然后重排序器读 50 个块。

这就留下更长的上下文窗口不断提出的问题。若生成器能读 6,000 个词元，为何不读整章，并且完全不检索？在这套集合上，三倍于基线的上下文没有可测的增益，并且 :numref:`sec_lm_rag` 的神谕（oracle）显示，生成器在只给正确段落时，仍然大约十四个问题里答错一个。更多文本治不好一个忽略它已经拥有之物的生成器。:numref:`chap_lm_agents` 的智能体（agent）走第三条路，只在它们决定需要时才检索。整章在相等代价下，是否会在需要若干段落的问题上胜过检索，仍然开放。练习 :exref:`ex_lm_rag-long-context` 设置该实验。

## 小结

一个准确率数字说不出一个检索增强生成器该修什么，而一个偏爱的修复是猜测；本节让测量来选择。一次改变一个阶段，在同样的问题上带成对区间，没有在任何地方可测地抬高准确率：检索没有空间，如命中份额所预测，并且生成器并没有因为另一种次序或更多文本而读得更好。固定窗口和更小的预算降低了它。按丢掉错误答案的第一个阶段给它们分类，把它们大多分在超出其段落的答案和漏掉其自身上下文所持有事实的答案之间，并且 21 次失败说不出哪一类更大。两个事先写下的修复都降低了准确率。对被忽略一类，先引用再作答，在 `dev` 上损失 0.08，并破坏了不可回答问题上的弃答。对未得到支持一类，以及在 `test` 上被读的那一个修复，对照其引用核对每一句，在 `dev` 上损失 0.15，在 `test` 上损失 0.09，通过去掉携带答案的句子，其中包括核对从未读过的未引用句子：瞄准一类的一处改动可以造出其他类。原来的 RAG 模型对检索到的文档边缘化，并且它的检索器学习后验减去先验：生成器使用的段落，它们并不总是相关的那些。整章放进一个长上下文（long context）能否取代检索，仍然开放。

## 练习

1. **截断误差与召回率。** 从 :eqref:`eq_lm_rag_topk` 出发。
    1. 证明该界是紧的：给出得分和似然，使得 $p_S - p_S^{(k)} = (1 - m_k) \max_z L_z$。
    1. 假定恰好一份文档 $z^*$ 回答每个问题，并且检索器是校准（calibrated）的：$p(z \mid x)$ 是 $z$ 为 $z^*$ 的概率。证明 $1 - m_k$ 在问题上的期望等于 $z^*$ 不在前 $k$ 里的概率，即一减去 Recall@$k$。
    1. 基线的五个块对 220 个可回答问题中的 213 个持有一个相关块，因此 Recall@5 $\approx 0.97$。若检索器是校准的，该界会对五份文档上的 RAG-Sequence 承诺什么？为何 BM25 或稠密得分上的 softmax 很少在这个意义上校准，并且你会如何在 `train` 上校准它？
    1. 实现通常在 $\mathcal{K}$ 上重新归一化检索器的概率并使用 $p_S^{(k)} / m_k$。证明误差 $p_S - p_S^{(k)} / m_k$ 可以取任一符号，并且其绝对值服从同一条界。
   :exlabel:`ex_lm_rag-topk`

1. [extended] **长上下文对照检索。** ●● 把整章放进提示，而不是五个检索到的块。
    1. 先预算内存。从 Qwen3.5-9B 的配置（32 层中 8 个全注意力层，4 个宽度 256 的键值头，bf16），计算每个词元的缓存字节以及 32,000 个词元时的缓存，并用 `d2l.config_memory` 核对这样一个提示能否与权重一起装进一块 24 GB 卡。与 Qwen3-4B 比较，它的 36 层全部做注意力。
    1. 对 20 个 `multihop` `dev` 问题，从其金标准片段的文档构建约 32,000 个词元的上下文，并用书的其他文档填满。带成对区间，把准确率和每个答案的秒数与基线比较。
    1. 哪一个胜出，代价是什么，并且这么多文档里的 20 个问题能否决定它？
   :exlabel:`ex_lm_rag-long-context`

1. **两种边缘化。** 使用 :eqref:`eq_lm_rag_seq`
   和 :eqref:`eq_lm_rag_token`。
    1. 证明 RAG-Sequence 和 RAG-Token 对一个词元的答案给出相同的概率，无论文档数目如何。
    1. $p_T \ge p_S$ 总是成立吗？证明它，或给出一个两份文档和两个词元的反例。
    1. 每一种边缘化偏爱哪一类答案，并且其中哪一种能被一个贪心解码器（greedy decoder）一次一个词元地求值？
   :exlabel:`ex_lm_rag-marginals`

1. [code] **核对去掉了什么。** 未得到支持一类的修复丢掉每一个不引用任何东西的句子，以及每一个被其核对拒绝的被引用句子。使用 `GENS` 里记录下的答案；不需要生成，也不需要评判模型。
    1. 对该修复丢掉的 36 个可回答 `dev` 问题中的每一个，逐句比较基线的答案与修复的答案。有多少只丢掉了不引用任何东西的句子？
    1. 哪些问题类型在基线的答案里有最多未引用的句子？为何一个生成器可能让陈述答案的那一句不被引用，并引用解释它的那一句？
    1. 在运行任何东西之前，写下该修复的一个保留未引用句子的变体，并预测其效应。为何其结果不可以在 `test` 上读，并且要相信它需要什么？
   :exlabel:`ex_lm_rag-tolerant`

1. [code] **拆开修复。** 为被忽略一类写下的修复，即规则用 4 比特评判模型挑选的那个，一次改变三个设置：
   `RAG_FIXES['ignored']`。
    1. 定义三个臂，每一个只改变其中一个：单独的引用提示（`dict(d2l.RAG_BASE, prompt='quote')`）、单独的把最好段落放在两端的次序，以及单独的留出 500 个新词元。在你运行它们之前，预测哪一个携带损失。
    1. 在 `dev` 上生成三个臂，用本地评判模型评判它们，并报告每一个与基线的成对差以及每个臂的失败类别。没有一块 24 GB GPU 给评判模型时，比较不可回答问题上的弃答，这不需要评判模型。
    1. 与记录在 `GENS` 里的捆绑 `fix-ignored` 比较。三个效应是否加起来等于捆绑的？答案对把一个修复事先写成捆绑说明了什么，并且为何这些结果不可以在 `test` 上读？
   :exlabel:`ex_lm_rag-split-fix`

1. **两个评分者的失败计数。** 标注者称 21 次失败中的 4 次为正确。
    1. 从 :numref:`subsec_lm_rag_failures` 打印的规则对照标注者的表，把那四个答案当作正确重新计数各类别。最大的一类是否改变？
    1. 用失败单元的自助法（bootstrap），或用对二项份额的正态近似，计算剩余失败中最大一类份额的一个区间。现在各类别能否被排序？
    1. 要决定在那四个上哪一个评分者是对的需要什么，并且为何问第三个模型不会了结它？
   :exlabel:`ex_lm_rag-two-graders`

1. [code] **整个片段的覆盖。** 当一个问题的块持有一个金标准片段的一半时，覆盖把该问题计为被覆盖。
    1. 写 `d2l.cov_at_budget` 的一个变体，要求整个金标准片段，并在 1,000、2,000 和 3,000 个词元时重新计算节块和固定窗口的覆盖。（没有 GPU 时，对二者都用 BM25 排序。）
    1. 窗口与节之间的间隙是否变大，并且它现在是否更接近窗口在准确率上的损失？
    1. 金标准片段也可以跨过一节的边界。它们多久发生一次，并且你会在分块器里改什么？
   :exlabel:`ex_lm_rag-whole-span`

1. [code] **一个更小的生成器。** 用同一家族的 Qwen3.5-4B 替换 Qwen3.5-9B，并保持其他一切固定。
    1. 在你运行它之前，预测哪一个失败类别增长最多，以及神谕上下文相对基线的增益是否变得可测。
    1. 重新生成 `base`、`closed` 和 `oracle` 臂，评判它们，并报告带区间的类别份额以及与更大生成器的成对差。没有一块 24 GB GPU 给评判模型时，比较不需要评判模型的东西：弃答率、错误弃答和引用精确率。
   :exlabel:`ex_lm_rag-smaller`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §19.6]{.kicker}

检索增强生成中的失败与修复<br>**一次一处改动 · 按阶段的失败 · 事先选定的修复 · 对文档边缘化 · 代价**
:::
:::

::: {.slide title="21 个答案是错的，尽管检索为 220 个中的 213 个找到了段落（21 Answers Are Wrong, Though Retrieval Finds the Passage for 213 of 220）"}
[问题]{.kicker}

- 基线：关于本书的 240 个 `dev` 问题的 0.91。
- 它在可回答问题上的 20 个错误里，15 个上下文里有段落。
- 偏爱的修补：更小的块、查询改写、更多上下文。
- `dev`（240 个问题）选择；`test`（另外 240 个）只读一次。

::: {.d2l-note .warn}
哪一种修补能帮助这样一个系统，我们又如何知道？
:::
:::

::: {.slide title="到本幻灯片结束时你能够（By the End of This Deck You Can）"}
[目标]{.kicker}

- 从命中份额预测一个完美检索器的增益；
- 一次改变一个阶段，读一个成对区间；
- 把每个错误答案归咎于丢掉它的第一个阶段；
- 测试一个事先写下的修复，一次；
- 推导 RAG-Sequence、RAG-Token 以及检索器的梯度。

**贯穿例子：** 240 个 `dev` 问题；Qwen3.5-9B 作答，
Qwen3.8-27B 评判。
:::

::: {.slide title="定位失败先于修复它们（Locating Failures Comes Before Fixing Them）"}
[此处何在]{.kicker}

::: {.cols .vc}
::: {.col}
| 推进 | 节 |
|---|---|
| 向量 | 词嵌入 |
| | 预训练编码器 |
| | 文本嵌入 |
| 寻找 | 稀疏、稠密与近似检索 |
| 使用找到的内容 | 检索增强生成 |
| | **RAG 中的失败与修复** |
:::

::: {.col .narrow}
- **用到：** 上一节的问题集、评判模型、基线和成对区间。
- **略过：** 一起训练检索器和生成器（推导，不运行）；
  智能体循环内部的检索。
:::
:::
:::

::: {.slide title="有 220 个中的 213 次命中，一个完美检索器大约能加上 0.02（With 213 of 220 Hits, a Perfect Retriever Could Add About 0.02）"}
[任何运行之前的预测]{.kicker}

$$\text{accuracy} = h\, a_1 + (1 - h)\, a_0$$

- *命中*：上下文持有一个相关块。$h$：命中份额，213/220。
- 命中上 $a_1 = 0.93$，未命中上 $a_0 = 0.29$。
- 完美检索器，$a_1$ 不变：
  $(1 - h)(a_1 - a_0) \approx 0.032 \times 0.64 \approx 0.02$。

::: {.d2l-note}
在 240 个问题所能分辨的 $\pm 0.03$ 之内：检索在这里没有空间。
:::
:::

::: {.slide title="在小预算下节块比固定窗口覆盖更多（Section Chunks Cover More Than Fixed Windows at Small Budgets）"}
[相等词元下的分块]{.kicker}

| 预算 $T$，220 个问题 | 节 | 固定 256/64 | 固定 − 节 |
|---|---|---|---|
| 1,000 个词元 | 0.91 | 0.86 | $-0.05$ [$-0.09$, $-0.01$] |
| 2,000 个词元 | 0.97 | 0.95 | $-0.02$ [$-0.05$, +0.01] |
| 3,000 个词元 | 0.99 | 0.97 | $-0.01$ [$-0.04$, +0.01] |

`cov@T`：按排名次序取到 $T$ 个词元的前若干块，持有一个金标准片段的一半。

::: {.d2l-note}
在相等词元下比较分块，而不是相等的 $k$：五个节持有的文本多于五个窗口。
:::
:::

::: {.slide title="没有阶段改动抬高准确率；两处降低了它（No Stage Change Raised Accuracy; Two Lowered It）"}
[一次一处改动]{.kicker}

| 改动，240 个 `dev` 问题 | 上下文词元 | 准确率 − 基线 | 区间排除 0 |
|---|---|---|---|
| 基线：5 个节块，没有重排序器 | 1,700 | | |
| 固定窗口 | 1,600 | $-0.09$ | 是 |
| 改写 + 重排前 50（两处改动） | 1,700 | $-0.01$ | 否 |
| 相反次序 | 1,700 | $-0.01$ | 否 |
| 预算 1,500，没有 5 个块的限制 | 1,300 | $-0.06$ | 是 |
| 预算 6,000，没有 5 个块的限制 | 5,800 | +0.01 | 否 |

基线排序：BM25 和稠密，由倒数排名融合。

::: {.d2l-note}
如对检索所预测；并且三倍的文本也没有帮助生成器。
:::
:::

::: {.slide title="切开，而不是词元计数，花费了固定窗口的准确率（The Cut, Not the Token Count, Cost Fixed Windows Their Accuracy）"}
[一个对照]{.kicker}

| 臂 | 上下文词元 | 准确率 − 基线 |
|---|---|---|
| 固定窗口，直到基线的词元数 | 1,600 | $-0.09$ |
| 对照：窗口刚超过基线的词元数 | 1,800 | $-0.05$ |

- 接近这些预算的覆盖落后 0.02 到 0.05：至多值
  0.01 到 0.03 的准确率。
- 覆盖计数片段的一半；一个窗口可以切掉关键事实。

::: {.d2l-note}
跟随文本结构的块给出更好的答案。
:::
:::

::: {.slide title="每个错误答案被归咎于丢掉它的第一个阶段（Each Wrong Answer Is Blamed on the First Stage That Lost It）"}
[按阶段的失败]{.kicker}

| 类别 | 条件，按此次序核对 | 21 个中 | 答案引用一个相关块 |
|---|---|---|---|
| 错误作答 | 不可回答，却被作答 | 1 | 0 |
| 未检索到 | 前 50 里没有相关块 | 0 | 0 |
| 排名过低 | 在前 50 里，不在上下文里 | 5 | 0 |
| 错误弃答 | 在上下文里，答案弃答 | 0 | 0 |
| 被忽略 | 在上下文里，忠实，漏掉一个关键事实 | 8 | 5 |
| 未得到支持 | 在上下文里，不忠实 | 7 | 7 |

::: {.d2l-note}
被忽略 0.38 [0.19, 0.57]，未得到支持 0.33 [0.14, 0.52]：21 次失败
不能给二者排序。
:::
:::

::: {.slide title="修复在任何失败被计数之前写下（Fixes Are Written Down Before Any Failure Is Counted）"}
[预注册]{.kicker}

| 类别 | 其修复 |
|---|---|
| 未检索到 | 改写后的查询作为第三种排序 |
| 排名过低 | 重排前 100，传递 8 个块 |
| 被忽略 | 引用，然后作答；最好的段落放在两端；500 个新词元 |
| 未得到支持 | 丢掉其引用不支持的句子 |
| 错误作答 | 在 `train` 上调过的重排序器得分之下弃答 |
| 错误弃答 | 段落之后的弃答规则 |

::: {.d2l-note}
一条规则挑选最大的一类，并把最大的阶段增益带到
`test`，只读一次：用更早的 8 比特评判模型时，未得到支持和相反
次序。
:::
:::

::: {.slide title="核对：Dev 上最大的阶段增益是两个裁决。Test 将显示什么？（Check: The Largest Stage Gain on Dev Is Two Verdicts. What Will Test Show?）"}
[核对]{.kicker}

在 8 比特评判模型的裁决下，相反次序在 `dev` 上以 240 个里两个裁决领先。规则把它带到 `test`。在 4 比特评判模型的裁决下它是
$-0.008$，并且 6,000 个词元的预算改为领先。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** +0.004，区间 $-0.03$ 到 +0.04：又是噪声。挑选
近乎相等的数中最大者挑选的是噪声。
:::
:::
:::

::: {.slide title="第二个标注者确认大多数被忽略答案和少数未得到支持的答案（A Second Labeler Confirms Most Ignored Answers and Few Unsupported Ones）"}
[第二个标注者]{.kicker}

Claude Opus 5.5 标注了 21 次失败的卡片。

| 标注者 | 失败 |
|---|---|
| 与规则一致 | 12 |
| 称答案正确 | 4 |
| 归咎于另一个阶段 | 5 |

在那 4 个里：3 个里评判模型坚持一个标注者发现已被陈述的关键事实；1 个
不可回答问题用其他话被拒绝。标注者确认 8 个被忽略答案中的 6
个，但 7 个未得到支持的里只有 2 个。
:::

::: {.slide title="回答的段落排在第一，而答案忽略了它（The Answering Passage Was Ranked First, and the Answer Ignored It）"}
[一次失败]{.kicker}

**问题。** 放在普通 Python 列表里的 PyTorch 模块会怎样？

- 段落 [1] 结尾：“Modules in a plain list stay unregistered, without any
  warning.”
- 答案引用 [2] 和 [3]，并且从不说没有任何东西警告。

::: {.d2l-note}
既没有缺失也没有被矛盾。被忽略，规则和标注者都这么说；
并且缺失的事实正是用户需要的那一个。
:::
:::

::: {.slide title="两个事先选定的修复都降低了准确率（Both Fixes Chosen in Advance Lowered Accuracy）"}
[先引用；核对每个被引用的句子]{.kicker}

| 准确率 − 基线 | 引用，然后作答（被忽略） | 句子核对（未得到支持） |
|---|---|---|
| `dev` | $-0.08$ [$-0.14$, $-0.04$] | $-0.15$ [$-0.19$, $-0.10$] |
| `test`，只读一次 | 未读 | $-0.09$ [$-0.14$, $-0.04$] |

- 基线：`dev` 上 0.91，`test` 上 0.86。
- 句子核对抬高了引用精确率（`dev` +0.02，`test` +0.04）：它做了它被建成要做的事。
- `test` 被读了一次，带着更早评判模型的选择；规则的新
  选择只在 `dev` 上运行。
:::

::: {.slide title="每个修复填满了它所瞄准之外的类别（Each Fix Filled Classes Other Than the One It Aimed At）"}
[失败去了哪里]{.kicker}

| `dev` 答案 | 基线 | 先引用 | 句子核对 |
|---|---|---|---|
| 正确 | 219 | 199 | 184 |
| 排名过低 | 5 | 6 | 5 |
| 被忽略 | 8 | 17 | 31 |
| 未得到支持 | 7 | 5 | 6 |
| 错误作答 | 1 | 13 | 0 |
| 错误弃答 | 0 | 0 | 14 |

- 先引用：所瞄准的类别翻倍，并且 20 个不可回答
  问题中的 13 个被作答。
- 句子核对：未引用的句子未经阅读被丢掉；空答案弃答。

::: {.d2l-note .rule}
用它所作用的模型的习惯测试一个修复的机制。从不
在同样的数据上寻找一个更好的修复。
:::
:::

::: {.slide title="在 Test 上，与基线的每一个差都与 Dev 一致（On Test, Every Difference from the Baseline Agrees with Dev）"}
[结果一览]{.kicker}

@!rag-failure-plot

左边：每个类别的 `dev` 答案份额。右边：带 95%
区间的 `dev` 得分；叉号是 `test`，只读一次。闭卷：没有段落。
:::

::: {.slide title="原来的 RAG 把检索到的文档当作一个隐变量（The Original RAG Treats the Retrieved Document as a Hidden Variable）"}
[从流水线到模型]{.kicker}

- 我们的流水线：检索、拼接、阅读。检索器从不被告知
  生成器能否使用一个段落。
- RAG：生成器一次读一份文档 $z$；答案的
  概率对文档求和，按检索器的
  $p(z \mid x)$ 加权。

::: {.d2l-note}
然后仅凭答案就给检索器一个梯度。
:::
:::

::: {.slide title="核对：哪一个更大，RAG-Sequence 还是 RAG-Token？（Check: Which Is Larger, RAG-Sequence or RAG-Token?）"}
[两种边缘化]{.kicker}

问题 $x$，答案 $y_1 \ldots y_n$，文档 $z$ 带检索器
概率 $p(z \mid x)$：

$$p_S = \sum_z p(z \mid x) \prod_t p(y_t \mid x, z, y_{<t})$$

$$p_T = \prod_t \sum_z p(z \mid x)\, p(y_t \mid x, z, y_{<t})$$

两份文档，$p(z \mid x) = (0.6, 0.4)$；词元概率
$(0.9, 0.2)$ 和 $(0.1, 0.8)$。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** $p_S = 0.140$，$p_T = 0.2552$：每份文档支持答案的一半，
并且只有 RAG-Token 把两半合起来。
:::
:::
:::

::: {.slide title="保留前 k 份文档至多损失它们之外的质量（Keeping the Top k Documents Loses at Most the Mass Outside Them）"}
[截断]{.kicker}

$L_z = p(y \mid x, z)$；$\mathcal{K}$：$p(z \mid x)$ 最大的 $k$ 份
文档；$m_k$：它们的总概率。

$$0 \le p_S - p_S^{(k)} \le (1 - m_k) \max_z L_z$$

- 八份随机文档，$k = 5$：损失 0.028，界 0.037。

::: {.d2l-note}
一个尖锐的检索器损失很少；一个把质量铺开的可以损失很多，
无论其排序有多好。
:::
:::

::: {.slide title="检索器学习生成器使用什么，而不是什么是相关的（The Retriever Learns What the Generator Uses, Not What Is Relevant）"}
[训练信号]{.kicker}

当 $p(z \mid x) = \mathrm{softmax}(\mathbf{s})_z$：

$$\frac{\partial \log p_S}{\partial s_z} = \underbrace{\frac{p(z \mid x) L_z}{p_S}}_{\text{posterior}} - \underbrace{p(z \mid x)}_{\text{prior}}$$

- 若 $L_z > p_S$，即平均，得分上升；否则下降。不需要相关性
  标签。对照自动微分核对到 $10^{-16}$ 之内。

::: {.d2l-note}
生成器忽略每一份文档：没有信号。忽略一个其他段落胜过的相关段落：
该段落被压下去。
:::
:::

::: {.slide title="第一阶段检索花费毫秒；重排序和长提示花费秒（First-Stage Retrieval Costs Milliseconds; Reranking and Long Prompts Cost Seconds）"}
[代价]{.kicker}

| 每个问题 | 提示词元 | 秒 |
|---|---|---|
| 检索 | | 0.03 |
| 重排 50 个块（不在基线里） | | 0.5 |
| 闭卷 | 90 | 0.8 |
| 基线 | 1,900 | 1.2 |
| 预算 6,000 | 6,300 | 2.6 |
| 修复：核对每一句（仅答案） | 1,900 | 1.2 |

Qwen3.5-9B 在一块 RTX 4090 上，批量 8（在 6,000 个词元时为 4）；检索
和重排序一次一个问题。
:::

::: {.slide title="核对：有 70% 的命中，一个完美检索器能加上什么？（Check: With 70% Hits, What Could a Perfect Retriever Add?）"}
[核对]{.kicker}

另一个集合：一个相关块对 70% 的问题到达上下文；命中上准确率 0.9，未命中上 0.2。

$$\text{accuracy} = h\, a_1 + (1 - h)\, a_0$$

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** $0.3 \times 0.7 = 0.21$，是我们的 0.02 的十倍。在那里，先修
检索。
:::
:::
:::

::: {.slide title="回顾（Recap）"}
[回顾]{.kicker}

- 220 个中的 213 次命中：大约 0.02 可增益；没有阶段改动可测地有帮助。
- 固定窗口 $-0.09$，并且即使词元多于基线也是 $-0.05$：切开花费准确率。预算 1,500：$-0.06$。
- 最大一类：被忽略，21 个中的 8 个，旁边是未得到支持，7 个：太少而不能排序。
- 两个事先选定的修复都输掉：引用在 `dev` 上 $-0.08$；句子
  核对在 `dev` 上 $-0.15$，在 `test` 上 $-0.09$。
- 梯度 = 后验 − 先验：检索器学习生成器
  使用什么。
:::

::: {.slide title="下一节：上下文里的整章，或按需检索（Next: Whole Chapters in the Context, or Retrieval on Demand）"}
[下一节]{.kicker}

三倍的上下文没有可测的增益，时间却翻倍。
一个 32,000 个词元的上下文里的整章，是否会在需要若干段落的问题上胜过检索？智能体走第三条路：它们
在决定需要时才检索。
:::
