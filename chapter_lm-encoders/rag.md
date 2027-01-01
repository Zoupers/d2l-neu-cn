# 检索增强生成（Retrieval-Augmented Generation）
:label:`sec_lm_rag`

<!-- Judge calibration (resolved 2026-11-24, per Alex): the 4-bit judge is reported on
both sets. labels-v2 (100 Qwen3.5-9B answers, about $1.83 of OpenRouter calls) fails
the acceptance rule only through κ (3 consensus-wrong answers, all passed), and the
text reports it as measured; on the earlier set (labels-v1, its calibration half)
the judge passes the rule. Details: ch19/AUTHOR_DECISIONS.md. -->

在 :numref:`sec_lm_retrieval` 里，我们建了一个检索器，它对关于本书的几乎每个问题都能找到回答它的段落。然而没有人提问是为了收到一份排序列表。显而易见的下一步是把段落交给一个语言模型，并读它的答案。因此让我们把检索器接到一个生成器 Qwen3.5-9B 上，并问它：放在普通 Python 列表里、而不是 `nn.Sequential` 里的 PyTorch 模块会怎样。回答的段落排在第一回来，它的最后一句写着 “Modules in a plain list stay unregistered, without any warning.” 模型写出四句流畅的关于注册的话，引用第二和第三个段落，并漏掉第一个段落所加上的那一个事实：不会发出任何警告。因此段落就在那里，在顶部。是模型跳过了它，还是它所引用的段落把它引向别处？若该段落排在第十并被排除在提示之外，答案读起来可能完全一样。我们如何区分这些情形？

这类系统称为*检索增强生成*（retrieval-augmented generation，RAG），得名于 2020 年一篇把检索器的查询编码器与生成器一起训练的论文 :cite:`Lewis.Perez.Piktus.ea.2020`。今天这个名字覆盖任何检索段落并把它们放进提示的流水线。这样一条流水线是一串阶段：形成一个查询，检索段落，重排序，装进上下文，并由生成器阅读。当答案是错的时，任何阶段都可能有过错，并且每个阶段需要不同的修补。一个准确率数字说不出是哪一个。本节和下一节的想法，是通过单独测量每个阶段来定位一次失败。

流水线本身很快就能建成。大部分工作，以及本节的大部分，花在仪器上：我们知道其答案和来源段落的问题，以及一个我们有理由信任的评分器。两者在手之后，我们在两个界之间测量一条基线：没有段落的下限，以及只有回答段落的上限。:numref:`sec_lm_rag_fixes` 然后一次改变一个阶段，并按造成失败的阶段给失败分类。

```{.python .input #rag-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #rag-extras}
%%tab pytorch
import collections
import concurrent.futures
import json
import os
import pandas as pd
import random
import re
import shutil
import textwrap
import time
import transformers
import zipfile
```

随后的两个单元是设置，读者可以跳过。它们钉住模型：Qwen3.5-9B 生成，:numref:`sec_lm_retrieval` 的嵌入器和重排序器检索，以及一个更大的 Qwen 模型评分，它在下面与评判模型一起引入。生成并评判每个答案需要数小时 GPU，因此答案和裁决只记录了一次。一次正常运行回放它们，并再生成少数几个作为现场核对；环境变量 `D2L_RERUN` 重新生成它们。

```{.python .input #rag-revisions}
%%tab pytorch
# Pinned in this notebook, not in the library: adding it to the saved
# HF_REVISIONS would change the fingerprint of every chapter-18 notebook
d2l.HF_REVISIONS['Qwen/Qwen3.5-9B'] = (
    'c202236235762e1c871ad0ccb60c8ee5ba337b9a')
```

```{.python .input #rag-config}
%%tab pytorch
GEN, RERANKER = d2l.RAG_GENERATOR, d2l.RAG_RERANKER
EMB, JUDGE = d2l.DEFAULT_EMBEDDER, d2l.RAG_JUDGE_LOCAL
REV = {GEN: d2l.HF_REVISIONS[GEN],
       **{m: d2l.HF_ENCODER_REVISIONS[m] for m in (EMB, RERANKER)}}
GPU = torch.cuda.is_available()
T0 = time.time()  # a judging run stops JUDGE_MINUTES after this
ARTIFACTS, CONFIGS = d2l.RAG_ARTIFACTS, d2l.RAG_CONFIGS
QA_KEY = 'lm-book-qa-v2'  # the question set
RERUN = d2l._rag_rerun()  # D2L_RERUN, checked against the run order
assert GPU or not RERUN - {'rag-cards'}, 'answers and judgments need GPUs'
MAX_NEW = d2l.RAG_BASE['max_new_tokens']  # new tokens per answer
BATCH, DEPTH = d2l.RAG_BASE['batch'], 50  # prompts per batch; ranking kept
QUICK = False  # True: 80 stratified dev and test items (development only)
assert not (QUICK and RERUN), 'QUICK results are never saved'
N_LIVE = 8 if GPU else 2  # base answers generated again in a normal run
JUDGE_MINUTES, CHUNK = 50, 512  # a judging run's minutes; answers per save
CONCURRENCY = 8  # judge requests in flight per server (one server per GPU)
N_REPEAT = 60  # base answers judged twice
CARD_GIB = 21.5  # estimates; measured peaks add 0.4-1.5 (23.6 GiB usable)
print(pd.DataFrame({'model': [GEN, EMB, RERANKER, JUDGE['model']],
                    'revision': [REV[GEN][:12], REV[EMB][:12],
                                 REV[RERANKER][:12], JUDGE['revision'][:12]]},
                   index=['generator', 'embedder', 'reranker', 'judge']))
print(f'judge: thinking {"on" if JUDGE["thinking"] else "off"}, greedy, at '
      f'most {JUDGE["max_new_tokens"]:,} new tokens (no separate budget for '
      f'the reasoning),\n  4-bit weights (W4A16), one copy per GPU, served by '
      f'vLLM {JUDGE["vllm"]}')
print(f'GPU: {GPU}; regenerating: {", ".join(sorted(RERUN)) or "none"}')
```

## 本书上的一套问题（A Question Set over the Book）
:label:`subsec_lm_book_qa`

要测量一个 RAG 系统，我们需要知道其答案的问题，并且需要知道每个答案写在语料库的何处。公开基准给我们前者，但不给我们语料库上的后者，并且它们当中任何一个都可能出现在我们所用每个模型的训练数据里。因此我们在本书上建一套：我们知道它的内容，每个可回答问题有一个金标准片段，即回答它的那段书文，并且我们决定它如何划分。该套所依据的记录下的模型回复随它一起发布（`lm-book-qa-api-cache-v1`），因此其构建可以在没有任何 API 调用的情况下核对。下一个单元注册该套，并随之注册本节和下一节的每一个记录下的工件；眼下只有问题集要紧。

```{.python .input #rag-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-book-qa-v1'] = (  # corpus r3.1; 5,865 train, 240 dev, 240 test
    d2l.LM_DATA_URL + 'lm-book-qa-v1.zip',
    '3b8dba5ceae43c88274e52ce6ae7525884ea4168')
d2l.DATA_HUB['lm-book-qa-api-cache-v1'] = (  # its drafts, checks, verdicts
    d2l.LM_DATA_URL + 'lm-book-qa-api-cache-v1.zip',
    '962322fd53b3573daeaa50a92d3f53f25a25572d')
d2l.DATA_HUB['lm-book-qa-v2'] = (  # v1, closed-book flag by the 27B judge
    d2l.LM_DATA_URL + 'lm-book-qa-v2.zip',
    '65a524857b50dfdffa4e75f217b5af66256bd025')
d2l.DATA_HUB['lm-rag-judge-labels-v1'] = (  # 200 pairs, frontier labels
    d2l.LM_DATA_URL + 'lm-rag-judge-labels-v1.zip',
    '2f10e6f4314644e7ebdf7ac7a8c1b3e7182f98d8')
d2l.DATA_HUB['lm-rag-gen-base-v1'] = (  # closed, base, oracle, base-repeat
    d2l.LM_DATA_URL + 'lm-rag-gen-base-v1.jsonl',
    '78065bff472577631de5d7cac287323e77427e7f')
d2l.DATA_HUB['lm-rag-gen-base-v2'] = (  # v1 with the model card's task
    d2l.LM_DATA_URL + 'lm-rag-gen-base-v2.jsonl',
    '9701221a6ec07e4c524b1ebd063af3dbdf5101f4')
d2l.DATA_HUB['lm-rag-gen-stages-v1'] = (  # the five stage changes, dev
    d2l.LM_DATA_URL + 'lm-rag-gen-stages-v1.jsonl',
    '7c08b175e12fe3138742f46e14720df1ab45e277')
d2l.DATA_HUB['lm-rag-gen-stages-v2'] = (  # v1 and the control fixed-over
    d2l.LM_DATA_URL + 'lm-rag-gen-stages-v2.jsonl',
    'bfd5ba324efcc683b06ded6d96c04b56ca806cb0')
d2l.DATA_HUB['lm-rag-gen-stages-v3'] = (  # v2 with the model card's task
    d2l.LM_DATA_URL + 'lm-rag-gen-stages-v3.jsonl',
    '350230216f0f4a43c34b55bf6af720e537392b61')
d2l.DATA_HUB['lm-rag-gen-fix-v1'] = (  # dev: fix; test: base, fix, stage
    d2l.LM_DATA_URL + 'lm-rag-gen-fix-v1.jsonl',
    'd94ed6b1f942ea5ca0df0292c5e7cc81bd834d50')
d2l.DATA_HUB['lm-rag-gen-fix-v2'] = (  # card's task: fix-unsupported
    d2l.LM_DATA_URL + 'lm-rag-gen-fix-v2.jsonl',
    '2a980b4961883ecdd3eac2a4a31b8de2d621f004')
d2l.DATA_HUB['lm-rag-gen-fix-v3'] = (  # v2 and the fix the rule picks with
    d2l.LM_DATA_URL + 'lm-rag-gen-fix-v3.jsonl',  # the 4-bit judge, dev only
    '7ffa13c3cf4b5d28a7f420c6b247dda1d176b379')
d2l.DATA_HUB['lm-rag-cards-v1'] = (  # 31 base failures, labelled by a model
    d2l.LM_DATA_URL + 'lm-rag-cards-v1.jsonl',
    'dd66f91cc44070f7e2256c63d5e5caf912c4054e')
d2l.DATA_HUB['lm-rag-cards-v2'] = (  # 26 base failures with the card's task
    d2l.LM_DATA_URL + 'lm-rag-cards-v2.jsonl',
    'ed510addb6e39fe5c54cab40a6283be4d908a80d')
d2l.DATA_HUB['lm-rag-cards-v3'] = (  # 21 base failures by the 4-bit judge
    d2l.LM_DATA_URL + 'lm-rag-cards-v3.jsonl',
    '75b61c6e9ddf0563d9f4bda766dbee22f7b9f2ab')
d2l.DATA_HUB['lm-rag-judge-v1'] = (  # verdicts on the base and stage answers
    d2l.LM_DATA_URL + 'lm-rag-judge-v1.jsonl',
    '8e128dbe149cf3f22b3d0979368c679c5d43c371')
d2l.DATA_HUB['lm-rag-judge-cache-v1'] = (  # the judge's recorded replies
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v1.zip',
    '12402e3f6d7675bcd3f2667743607677129abd4e')
d2l.DATA_HUB['lm-rag-judge-v2'] = (  # v1 and the verdicts on the fix run
    d2l.LM_DATA_URL + 'lm-rag-judge-v2.jsonl',
    '8e8ad8b9f63e000005e40f060c4e926e66c3312f')
d2l.DATA_HUB['lm-rag-judge-cache-v2'] = (  # every recorded reply
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v2.zip',
    '9b68fb8b52733e7909000165121512892f4b022c')
d2l.DATA_HUB['lm-rag-judge-v3'] = (  # v2, missing verdicts judged again
    d2l.LM_DATA_URL + 'lm-rag-judge-v3.jsonl',  # with 6,000 new tokens
    '28d257ee9b9545e7035917e6612d978faf8d259d')
d2l.DATA_HUB['lm-rag-judge-cache-v3'] = (  # v2 and those longer replies
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v3.zip',
    '8711571c3c94646d17215c522aec15d7a3cd269c')
d2l.DATA_HUB['lm-rag-judge-v4'] = (  # v3 and the verdicts on fixed-over
    d2l.LM_DATA_URL + 'lm-rag-judge-v4.jsonl',
    '0169be597e978728e6559cd191c91cb8e30281c5')
d2l.DATA_HUB['lm-rag-judge-cache-v4'] = (  # v3 and those replies
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v4.zip',
    'cf57712b285710ee87c0a7c56aab0600d13dac7a')
d2l.DATA_HUB['lm-rag-judge-v5'] = (  # card's task: base and stages
    d2l.LM_DATA_URL + 'lm-rag-judge-v5.jsonl',
    '664337072badcb67b147684cd7935c77b4169ab0')
d2l.DATA_HUB['lm-rag-judge-v6'] = (  # v5 and the verdicts on the fix run
    d2l.LM_DATA_URL + 'lm-rag-judge-v6.jsonl',
    '16fe5b4040697906e84fc99476e42c151fc93dd7')
d2l.DATA_HUB['lm-rag-judge-cache-v6'] = (  # every reply with the card's task
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v6.zip',
    '3f6a32485e092cb233ab4fc5dec761843c8ba68a')
d2l.DATA_HUB['lm-rag-judge-labels-v2'] = (  # 100 pairs of Qwen3.5-9B,
    d2l.LM_DATA_URL + 'lm-rag-judge-labels-v2.zip',  # frontier labels
    'c798cfd7faa27664a77c0ec895ec6d3ab7608166')
d2l.DATA_HUB['lm-rag-judge-v7'] = (  # the 4-bit judge, 12,000 new tokens:
    d2l.LM_DATA_URL + 'lm-rag-judge-v7.jsonl',  # every arm judged again
    '3305609e58fbce4dea8a302cb038f653d6edd503')
d2l.DATA_HUB['lm-rag-judge-cache-v7'] = (  # its replies, one file per GPU
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v7.zip',
    '09cd4f7b0e363d60528ddb0ff1bb33416fd9fb66')
d2l.DATA_HUB['lm-rag-judge-v8'] = (  # v7 and the verdicts on fix-ignored
    d2l.LM_DATA_URL + 'lm-rag-judge-v8.jsonl',
    '41b154d29b97ebc8394108fc71812f2998aa8965')
d2l.DATA_HUB['lm-rag-judge-cache-v8'] = (  # v7 and those replies
    d2l.LM_DATA_URL + 'lm-rag-judge-cache-v8.zip',
    '1894f3cced3bacc29bfe38cf45b92a3dce9eca8f')
d2l.DATA_HUB['lm-rag-judge-v1cal-v1'] = (  # the 4-bit judge on the 198
    d2l.LM_DATA_URL + 'lm-rag-judge-v1cal-v1.zip',  # labeled Qwen3-4B answers
    'dd6f34de4b95b45e43bea58a03b769a30badd6d3')
```

每个条目持有

- 一个问题和一个参考答案；
- 它的*关键事实*（key facts），正确回答必须包含的短陈述；
- 金标准片段，作为 :numref:`sec_lm_retrieval` 清理后文档里的字符范围；
- *替代片段*（alternative spans），书中也回答它的其他段落；
- 诸如 `identifier`（问题或参考点名书中代码的一个函数或变量）或 `general_knowledge`（不看书也能回答）的标志。

哪些块相关取决于语料库如何切开，因此条目存储片段，而 `gold_chunk_ids` 对任何分块计算块。

```{.python .input #rag-qa-def}
%%tab pytorch
#@save
def book_qa(split='dev', answerable=None, types=None, n=None, seed=0,
            root=os.path.join('..', 'data', 'lm')):
    """The book's question set (artifact lm-book-qa-v2), one split: a
    BookQA (a list of item dicts), optionally only answerable (or only
    unanswerable) items, only some question types, and a stratified
    sample of n items."""
    items = d2l._book_qa_read(split, root)
    if answerable is not None:
        items = [q for q in items if q['answerable'] == answerable]
    if types is not None:
        items = [q for q in items if q['type'] in types]
    qa = d2l.BookQA(items, split)
    return qa if n is None else qa.subset(n, seed)

def gold_chunk_ids(item, corpus, min_overlap=0.5, include_alt=True):
    """Ids of the chunks of corpus relevant to a question: those that
    overlap one of its gold spans (and, with include_alt, the passages
    judged to answer it as well) by at least min_overlap of the span's or
    of the chunk's characters."""
    spans = item['gold_spans'] + (item.get('alt_spans', []) if include_alt
                                  else [])
    return {i for s in spans for i in corpus.span_to_chunk_ids(
        s['doc_id'], s['char_start'], s['char_end'], min_overlap)}
```

该套由模型写出并核对，分四步：

1. 一个起草者 DeepSeek-V4.1-Flash，对每个*锚块*（anchor chunk），即从书中抽出的一段，写出两个候选问题，每个带参考、关键事实和逐字证据。它来自我们的生成器和评判模型所属的 Qwen 家族之外。
2. 规则去掉这样的候选：其证据不是书的子串；其措辞假定读者没有的上下文（“in the passage above”）；它抄写锚的一串词（仅词重叠就会找到答案，并使检索看起来容易）；或它几乎重复另一个。
3. 一个核对者 Qwen3.8-27B，测试每个问题是否独立成立，以及其参考是否得到支持、完整且唯一。对邻近段落的一次搜索收集也回答它的其他段落。
4. 一个前沿模型 Claude Opus 5.5，在新的上下文里核验每一个 `dev` 和 `test` 条目。

条目由模型核对，不是由人，并且这个选择是有意的。模型核对快、便宜并且被记录，因此任何人都可以回放它们。核验者的 620 次调用花费约 \$7，整套包括起草和核对约 \$15；一个人对照其段落核对 480 个条目需要许多小时。核对可能漏掉的是模型所共有的东西。一个被起草者、核对者和核验者以同样方式误读的参考会通过每一次核对，并且核验者可能读过这本公开的书，并接受一个它能凭记忆回答的问题。核对者也是我们下面所用的评判模型，因此一个它放过的错误参考后来被用来给答案评分。对抗共有盲点的保护，是与其他家族的模型一致，而练习 :exref:`ex_lm_rag-hand-labels` 把人工标签与核验者的比较。

```{.python .input #rag-qa-stats}
%%tab pytorch
QA = {s: d2l.book_qa(s) for s in ('train', 'dev', 'test')}  # test: once
DEV, TEST = (QA[s].subset(80) if QUICK else QA[s] for s in ('dev', 'test'))
ITEMS = {q['qid']: q for qa in QA.values() for q in qa}
with zipfile.ZipFile(d2l.download_keyed(QA_KEY)) as z:
    MANIFEST = json.loads(z.read('manifest.json'))
VERIFIER = MANIFEST['snapshots'][MANIFEST['models']['verifier']['requested']]
assert all(q['verified_by'] == VERIFIER for s in ('dev', 'test')
           for q in QA[s]) and all(q['verified_by'] is None
                                   for q in QA['train'])
print(pd.DataFrame({s: qa.stats()['items'] for s, qa in QA.items()})
      .to_string())
served = lambda role: sorted({f'{q[role]["served"]} ({q[role]["provider"]})'
                              for qa in QA.values() for q in qa})
print(f'drafter: {served("drafter")}\nchecker: {served("checker")}\n'
      f'every dev and test item verified by {VERIFIER}')
print(pd.DataFrame({s: {
    'answerable': sum(q['answerable'] for q in qa),
    'book-specific': sum('general_knowledge' not in q['flags'] for q in qa),
    'closed-book correct (Qwen3-4B)': sum(bool(q['closed_book_correct'])
                                          for q in qa),
    'with alternative spans': sum(bool(q['alt_spans']) for q in qa),
    'identifier': sum('identifier' in q['flags'] for q in qa)}
    for s, qa in QA.items()}))
STAGE_ROWS = {'s3_reject_evidence': 'evidence not verbatim',
              's3_reject_context_phrase': 'context phrase',
              's3_reject_lexical': 'lexical copy', 's3_reject_near_duplicate':
              'near duplicate', 's4_reject': 'checker (Qwen3.8-27B)',
              's5_reject_answers_better': 'a neighbour answers better',
              's5_reject_contradicts': 'a neighbour contradicts',
              's5_reject_answered': 'unanswerable, but answered',
              's5_cross_split_alt': 'alternative in another split',
              's8_reject': 'verifier (frontier)'}
stats = MANIFEST['stats']
print(pd.DataFrame({v: stats.get(k, {}) for k, v in STAGE_ROWS.items()}).T
      .fillna(0).astype(int).loc[:, list(MANIFEST['quota'])].to_string())
print(f'alternative spans: {sum(stats["s5_alt_spans"].values())} in '
      f'{sum(stats["s5_alt_items"].values())} candidates')
print('frontier verifier against the checker, per check (dev and test pool):')
print(pd.DataFrame(MANIFEST['verifier_vs_checker']).T[['n', 'agree', 'kappa']]
      .astype(float).round(2))
spend = MANIFEST['spend_usd']  # recorded by the build, per call
print('API spend in US$ per model:\n' + pd.Series(spend['per_model']).round(2)
      .to_string() + f'\n  total {sum(spend["per_model"].values()):.2f}; '
      f'the verifier\'s check of dev and test: '
      f'{spend["per_stage"]["s8-verify"]["calls"]} calls, '
      f'{spend["per_stage"]["s8-verify"]["usd"]:.2f}')
```

在 `dev` 和 `test` 里，配额是 120 个由一个段落回答的问题，40 个要求解释的，以及数值、代码、多段落（`multihop`）和不可回答问题各 20 个。`train` 只通过了规则和核对者，并且它不带替代片段，替代片段只保留在给答案打分的地方。列 `closed-book correct` 记录 Qwen3-4B，一个比我们的生成器更小的模型，在没有段落时是否答对，由下面引入的评判模型评分；对我们自己的生成器，我们稍后测量这一点。

抄写锚的词是最常见的拒绝理由，比其他所有理由加起来还多。核对者拒绝了 165 个不可回答候选和 133 个代码候选，但只有 146 个单段落候选，尽管 `dev` 和 `test` 持有的单段落问题是二者任一的六倍：一个书不回答的问题，或一个关于其代码的问题，是最难写好的一类。另有 42 个本意不可回答的候选被邻近段落回答了。

在一个条目是否通过上，核验者和核对者在二者都核对过的 536 个 `dev` 和 `test` 候选的 84% 上一致。这听起来像一致，但二者都放过大多数条目，因此它们默认一致。*Cohen 的 κ*（Cohen's κ）对此作出校正。它把观察到的一致 $p_o$ 与两个具有相同通过率的评分者凭偶然会达到的一致 $p_e$ 比较：

$$\kappa = \frac{p_o - p_e}{1 - p_e}.$$

完美一致时它为 1，偶然水平的一致时为 0。两个各自大约十个里放过九个、并且彼此独立的评分者，会在 $p_e = 0.9^2 + 0.1^2 = 0.82$ 的条目上一致。两枚各自十次里九次正面朝上的硬币也会做得一样好。对照这一点，84% 几乎没有更好，而 κ 是 $(0.84 - 0.82)/0.18 \approx 0.1$；测得的值是 0.12。逐项核对表显示极端情形。在答案是否唯一上，二者在 96% 的条目上一致，而 κ 是 0.00：二者几乎把每个答案都称为唯一，并且其中一个怀疑的少数并不是另一个所怀疑的那些。因此每个模型拒绝的条目大多是不同的，并且该套很可能仍持有第三次核对会拒绝的条目：仅核验者就在每一个更早步骤都放过之后拒绝了 67 个条目。在这里或任何别处，一个一致率在对照仅偶然会给出的比率之前几乎没有意义，而我们将用同样的检验来要求我们答案的评判模型。

这里是每一类的第一个 `dev` 条目及其金标准片段。

```{.python .input #rag-qa-examples}
%%tab pytorch
CORPUS = d2l.book_corpus()  # structure-aware chunks of at most 512 tokens

def span_text(s, width=240):
    """The text of a span, shortened for printing."""
    text = CORPUS.docs[s['doc_id']]['text'][s['char_start']:s['char_end']]
    text = ' '.join(text.split())
    return text if len(text) <= width else text[:width] + ' ...'

for t in MANIFEST['quota']:
    q = next(q for q in QA['dev'] if q['type'] == t)
    for line in (f'[{t}] {q["qid"]}: {q["question"]}',
                 f'  reference: {q["reference"]}',
                 f'  key facts: {q["key_facts"]}',
                 *(f'  gold span in {s["doc_id"]}: {span_text(s)}'
                   for s in q['gold_spans'])):
        print(textwrap.fill(line, 96, subsequent_indent='    '))
```

问题点名它们所问的东西（“the book's `training_memory_gib` helper”），并且大多数需要本书：NVIDIA 为一个 RTX 5090 系统规定的 1000 W 不是常识。不可回答的问题是一个关于注意力、而书并不回答的看似合理的问题。反对抄写的规则比它听起来更窄。它拒绝一个重复其段落五个词的一串、或其词汇大多与段落重合的问题；第一个条目以另一种次序复用段落的词并通过。当我们测量检索时，我们会遇见其后果。

划分按文档而不是按问题进行：若从同一段落起草的两个问题分别落在 `train` 和 `dev`，一个在 `train` 上调过的系统就会见过一个 `dev` 答案的段落。该单元对每个条目核对，其锚和片段落在它自己划分的文档里，并且每个锚块至多服务于一个可回答的评估条目。

```{.python .input #rag-qa-leakage}
%%tab pytorch
split_of = CORPUS.split_of
anchor_doc = lambda cid: CORPUS[cid]['doc_id']
for s, qa in QA.items():
    for q in qa:
        docs = ({anchor_doc(a) for a in q['anchor_ids']} |
                {x['doc_id'] for x in q['gold_spans'] + q['alt_spans']})
        assert {split_of(d) for d in docs} == {s}, q['qid']
train_docs = {anchor_doc(a) for q in QA['train'] for a in q['anchor_ids']}
eval_docs = {x['doc_id'] for s in ('dev', 'test') for q in QA[s]
             for x in q['gold_spans']}
assert not train_docs & eval_docs  # no dev or test span meets a train anchor
uses = collections.Counter(a for s in ('dev', 'test') for q in QA[s]
                           if q['answerable'] for a in q['anchor_ids'])
assert max(uses.values()) == 1  # one answerable item per anchor chunk
for s in ('dev', 'test'):
    counts = collections.Counter(q['type'] for q in QA[s])
    fills = sum('type_shortfall_fill' in q['flags'] for q in QA[s])
    assert all(counts[t] == n for t, n in MANIFEST['quota'].items()) or fills
print(pd.DataFrame({s: {
    'documents': len({x['doc_id'] for q in qa for x in q['gold_spans']}),
    'anchor chunks': len({a for q in qa for a in q['anchor_ids']}),
    'shortfall fills': sum('type_shortfall_fill' in q['flags'] for q in qa)}
    for s, qa in QA.items()}))
print('every anchor and span lies in a document of its split; quotas met')
```

一个问题是否有相关块取决于书如何切开。`gold_chunk_ids` 在一个块与金标准或替代片段重叠至少该片段字符的一半、或该块的一半时，称该块相关，即 :numref:`sec_lm_retrieval` 的规则。我们需要它对两种切法成立，因为下一节比较它们：:numref:`sec_lm_retrieval` 的节块（`sec512`：至多 512 个词元，在标题处切开），以及 256 个词元的固定窗口，不顾文本切开，或者没有重叠（`fix256o0`），或者重叠 64 个词元（`fix256o64`），使得在一个边界被切开的句子在下一个里完整出现。

下一个单元核对每个可回答条目在每种分块下都有一个相关块，并显示两种分块如何非常不同地切开一个金标准片段。

```{.python .input #rag-qa-gold}
%%tab pytorch
CHUNKINGS = {'sec512': CORPUS,
             'fix256o0': d2l.book_corpus('fixed', size=256, overlap=0),
             'fix256o64': d2l.book_corpus('fixed', size=256, overlap=64)}
FIXED = CHUNKINGS['fix256o64']
answerable = {s: [q for q in QA[s] if q['answerable']]
              for s in ('dev', 'test')}
print(pd.DataFrame({s: {tag: np.mean([bool(d2l.gold_chunk_ids(q, c))
                                      for q in qs])
                        for tag, c in CHUNKINGS.items()}
                    for s, qs in answerable.items()}).round(3))
q = next(q for q in answerable['dev'] if len(d2l.gold_chunk_ids(
    q, CORPUS, include_alt=False)) != len(d2l.gold_chunk_ids(
        q, FIXED, include_alt=False)))
print(f'\n{q["qid"]} ({q["type"]}): gold span(s) ' + ', '.join(
    f'{s["doc_id"]} [{s["char_start"]}, {s["char_end"]})'
    for s in q['gold_spans']))
for tag in ('sec512', 'fix256o64'):
    c = CHUNKINGS[tag]
    d2l.print_wrapped(f'  {tag}: ' + ', '.join(
        f'{i.split("#")[-1]} [{c[i]["char_start"]}, {c[i]["char_end"]})'
        for i in sorted(d2l.gold_chunk_ids(q, c, include_alt=False))),
        width=96)
```

每个可回答条目在三种分块下都有一个相关块，如规则所要求。`dev-0001` 的金标准片段，即本章引言的 `load_array` 问题，落在两个节块里，但落在五个重叠窗口里，因此“前五个里有一个相关块”在两种分块下意味着非常不同的文本量。

## 流水线及其测量（The Pipeline and Its Measurements）
:label:`subsec_lm_rag_pipeline`

这套问题上的一条流水线有五个阶段（:numref:`fig_lm_rag_stages`）。查询是问题，或它的一次改写。第一阶段检索和可选的重排序来自 :numref:`sec_lm_retrieval`：BM25 和稠密排序由倒数排名融合，然后也许由一个交叉编码器重排。上下文组装决定哪些块进入提示、以什么次序、在一个词元预算之内，而生成器写出带编号引用的答案，或拒绝作答。除第一个之外的每个阶段都可以在没有其后阶段的情况下测量；查询只通过检索对它做什么来显示自己。正是这一性质将让我们定位一次失败。

![检索增强生成器的五个阶段，从上到下，以及单独看见每一个的测量。它们下面的评判模型不是一个阶段，而是给答案评分的仪器，给出准确率和忠实性。右侧的失败类别把一个错误答案归咎于丢掉它的第一个阶段；它们在下一节定义并计数。](../img/mdl-lm-encoders-rag-stages.svg)
:label:`fig_lm_rag_stages`

### 上下文组装与提示（Context Assembly and the Prompt）

Recall@$k$，即前 $k$ 个里有相关块的问题份额，不能比较分块方式，因为五个节块持有的文本多于五个窗口。*预算下的覆盖*（coverage at a budget）为 $T$ 个词元，`cov@T`，改为固定文本量：按排名次序取块，直到下一个会超过 $T$ 个词元，并问它们是否持有至少一个金标准片段的一半。

`assemble_context` 以同样方式构建真实上下文。它跳过一个其嵌入与已经取到的某一个余弦高于 0.95 的块，因为一个近重复加上词元而不加信息。然后它按排名给块排序，按相反次序（最好的挨着问题），或把最好的放在两端（`edges`）。最后一种次序在那里，是因为语言模型使用长上下文的开头和结尾好于其中间 :cite:`Liu.Lin.Hewitt.ea.2024`。

```{.python .input #rag-stage-defs}
%%tab pytorch
#@save
def cov_at_budget(ranked_chunk_ids, item, corpus, budget_tokens):
    """Whether the chunks of corpus taken in rank order until the next one
    would pass budget_tokens tokens cover at least half the characters of
    one of the item's gold spans (or alternative spans)."""
    taken, used = collections.defaultdict(list), 0
    for cid in ranked_chunk_ids:
        c = corpus[cid]
        if used + c['n_tokens'] > budget_tokens:
            break
        used += c['n_tokens']
        taken[c['doc_id']].append((c['char_start'], c['char_end']))
    for s in item['gold_spans'] + item.get('alt_spans', []):
        a, b = s['char_start'], s['char_end']
        covered = np.zeros(b - a, dtype=bool)
        for lo, hi in taken.get(s['doc_id'], ()):
            covered[max(lo, a) - a:max(min(hi, b) - a, 0)] = True
        if b > a and covered.mean() >= 0.5:
            return True
    return False

def assemble_context(hits, budget_tokens=3000, order='rank', dedup_cos=0.95,
                     embed=None, k=None):
    """The passages for the prompt: hits (chunk dicts with n_tokens, best
    first) taken in rank order, skipping a near duplicate of one already
    taken (cosine above dedup_cos between the unit vectors that embed(hits)
    returns; no check without embed), until k are taken or the next would
    pass budget_tokens; then ordered 'rank' (best first), 'reverse' (best
    last, next to the question) or 'edges' (the best at both ends, the
    weakest in the middle). Returns (passages, tokens used)."""
    if order not in ('rank', 'reverse', 'edges'):
        raise ValueError(f'unknown order {order!r}')
    hits = list(hits)
    V = (torch.as_tensor(embed(hits)).float()
         if embed is not None and hits else None)
    keep, used = [], 0
    for i, h in enumerate(hits):
        if (k is not None and len(keep) == k
                or used + h['n_tokens'] > budget_tokens):
            break
        if V is not None and keep and (V[keep] @ V[i]).max() > dedup_cos:
            continue  # a near duplicate of a passage already taken
        keep.append(i)
        used += h['n_tokens']
    out = [hits[i] for i in keep]
    if order == 'reverse':
        out = out[::-1]
    elif order == 'edges':  # ranks 1, 3, 5, ..., then ..., 4, 2
        out = out[0::2] + out[1::2][::-1]
    return out, used
```

提示是固定的。它要求根据编号段落作答，每个段落显示在其标题路径之下，每条陈述之后一个引用，并且若段落缺少答案，则恰好是句子 “I cannot answer this from the provided passages.” 没有段落时它变成闭卷提示。下一节的阶段改动改变上下文或查询，并让这个提示不动。本小节所有细节里，弃答句对得分最要紧：仅它就决定每一个不可回答问题。

```{.python .input #rag-prompt-defs}
%%tab pytorch
#@save
ABSTAIN = 'I cannot answer this from the provided passages.'

#@save
def rag_prompt(question, hits, abstain=ABSTAIN):
    """Chat messages asking for an answer from numbered passages (hits: Hit
    records or dicts with heading_path and text), each statement citing
    them as [n], or the abstention string; hits=None gives the closed-book
    prompt (no passages, no citations)."""
    if hits is None:
        system = ('You answer questions about the textbook Dive into Deep '
                  'Learning. If you do not know the answer, reply exactly: '
                  + abstain)
        user = f'Question: {question}\nAnswer in at most four sentences.'
    else:
        system = ('You answer questions about the textbook Dive into Deep '
                  'Learning using only the numbered passages. After each '
                  'statement, cite the passage numbers that support it, for '
                  'example [2]. If the passages do not contain the answer, '
                  'reply exactly: ' + abstain)
        get = lambda h, k: h[k] if isinstance(h, dict) else getattr(h, k)
        passages = '\n\n'.join(
            f'[{n}] {" > ".join(get(h, "heading_path"))}\n{get(h, "text")}'
            for n, h in enumerate(hits, start=1))
        user = (f'Passages:\n{passages}\n\nQuestion: {question}\n'
                f'Answer in at most four sentences.')
    return [{'role': 'system', 'content': system},
            {'role': 'user', 'content': user}]

def parse_citations(answer, n_chunks):
    """The passage numbers an answer cites ([1], [1][3], [1, 3]), in order
    of first mention, without numbers outside 1..n_chunks."""
    out = []
    for group in re.findall(r'\[(\d+(?:\s*,\s*\d+)*)\]', answer):
        for n in map(int, group.split(',')):
            if 1 <= n <= n_chunks and n not in out:
                out.append(n)
    return out
```

`RAGPipeline` 把各块拼在一起。它很长，因为它携带下一节打开的每一个选项，而第一次阅读只需要 `prepare` 和 `answer`。它们分三个阶段运行，使得生成器从不在嵌入器和重排序器共享其 GPU 时生成。若被要求，生成器写出一个改写后的查询。检索器在生成器等待时搜索、重排序并组装。然后检索器的模型离开 GPU，生成器以贪心方式作答，在左填充的八个一批里。两个查询选项 `hyde` 和 `decompose` 在本章从不打开，可以跳过；:numref:`sec_lm_encoders_fr` 描述二者。

```{.python .input #rag-pipeline-def}
%%tab pytorch
#@save
RAGResult = collections.namedtuple('RAGResult', [
    'qid', 'question', 'query_used', 'ranked_ids', 'context_ids', 'answer',
    'cited_ids', 'abstained', 'n_prompt_tokens', 'n_new_tokens',
    'latency_s'])

#@save
class RAGPipeline:
    """Retrieval-augmented generation over the book corpus. The question,
    or a query the generator writes (rewrite='generator'), goes to the
    retriever; rewrite='fuse' adds the query's ranking to the question's
    in RRF, hyde embeds a passage the generator writes on the dense side,
    decompose fuses the rankings of up to two sub-questions. The reranker
    may reorder the first rerank_k chunks; assemble_context packs at most
    k of them (k=None: as many as fit) into budget_tokens; the generator
    answers with the fixed grounded prompt (or a variant of a
    pre-registered fix), greedily, in batches. verify drops sentences
    whose citations the generator finds unsupportive; abstain_below
    abstains when the reranker's best score for the context is lower."""
    def __init__(self, retriever, model, tokenizer, k=5, budget_tokens=3000,
                 order='rank', rewrite=None, hyde=False, decompose=False,
                 rerank_k=None, max_new_tokens=300, *, depth=50,
                 dedup_cos=0.95, prompt='fixed', verify=False,
                 abstain_below=None):
        if rewrite not in (None, 'generator', 'fuse'):
            raise ValueError(f'unknown rewrite {rewrite!r}')
        if (rerank_k or abstain_below is not None) and not retriever.reranker:
            raise ValueError('reranking needs a retriever with a reranker')
        self.retriever, self.model, self.tokenizer = (retriever, model,
                                                      tokenizer)
        self.k, self.budget_tokens, self.order = k, budget_tokens, order
        self.rewrite, self.hyde, self.decompose = rewrite, hyde, decompose
        self.rerank_k, self.max_new_tokens = rerank_k, max_new_tokens
        self.depth, self.dedup_cos, self.prompt = depth, dedup_cos, prompt
        self.verify, self.abstain_below = verify, abstain_below
        self._dense = self._pos = None

    def prepare(self, questions, budgets=None):
        """Phases 1 and 2. Per question (a string or an item dict): the
        query used, the first-stage ranking (depth chunk ids), the context
        (chunk dicts in prompt order) and its tokens, the reranker's best
        score (None without one) and whether to abstain unasked."""
        R, t0 = self.retriever, time.time()
        qs = [self._question(q) for q in questions]
        query = qs  # phase 1: the generator writes queries
        if self.rewrite:
            query = self._write([d2l._rag_rewrite_prompt(q) for q in qs], 20)
        dense = (self._write([d2l._rag_hyde_prompt(q) for q in qs], 120)
                 if self.hyde else qs)
        extra = [[r] if self.rewrite == 'fuse' else [] for r in query]
        if self.decompose:
            subs = self._write([d2l._rag_decompose_prompt(q) for q in qs], 60)
            extra = [e + [l.strip() for l in s.splitlines() if l.strip()][:2]
                     for e, s in zip(extra, subs)]
        main = query if self.rewrite == 'generator' else qs
        ids = lambda H: [[h.chunk_id for h in hs] for hs in H]
        pool = max(100, self.depth, self.rerank_k or 0)  # phase 2
        if not (self.hyde or any(extra)):  # the retriever's own fusion
            ranked = ids(R.search_batch(main, k=pool))
        else:  # BM25 of the question, dense of `dense`, more rankings: RRF
            bm = ids(R.search_batch(main, k=pool, mode='bm25'))
            de = (ids(R.search_batch(dense, k=pool, mode='dense'))
                  if R.dense else [[] for _ in qs])
            flat = [e for es in extra for e in es]
            more = iter(ids(R.search_batch(flat, k=pool)) if flat else [])
            ranked = [[i for i, _ in d2l.rrf_fuse(
                [b, d] + [next(more) for _ in es], k=R.rrf_k)][:pool]
                for b, d, es in zip(bm, de, extra)]
        cand, top = ranked, [None] * len(qs)
        if self.rerank_k:
            rr = self._rerank(qs, [r[:self.rerank_k] for r in ranked])
            cand = [[c for c, _ in r] for r in rr]
            top = [r[0][1] if r else None for r in rr]
        budgets = budgets or [self.budget_tokens] * len(qs)
        embed = self._embed if self.dedup_cos and R.dense else None
        out = []
        for j in range(len(qs)):
            ctx, used = d2l.assemble_context(
                [R.corpus[c] for c in cand[j]], budgets[j], self.order,
                self.dedup_cos, embed, self.k)
            out.append(dict(query_used=query[j], context=ctx,
                            ranked_ids=ranked[j][:self.depth],
                            n_context_tokens=used, top_score=top[j],
                            abstain=False))
        if self.abstain_below is not None:
            need = [j for j, o in enumerate(out)
                    if o['top_score'] is None and o['context']]
            rr = self._rerank([qs[j] for j in need], [
                [c['id'] for c in out[j]['context']] for j in need])
            for j, r in zip(need, rr):
                out[j]['top_score'] = r[0][1]
            for o in out:
                o['abstain'] = (o['top_score'] is not None and
                                o['top_score'] < self.abstain_below)
        for o in out:
            o['seconds'] = (time.time() - t0) / max(len(qs), 1)
        return out

    def answer(self, questions, batch_size=8, contexts=None):
        """Phase 3 after prepare (or with the contexts given; a context of
        None is the closed-book prompt): the retriever's models leave the
        GPU, then batched greedy generation. One RAGResult per question."""
        prep = self.prepare(questions) if contexts is None else contexts
        self.retriever.release()
        go = [j for j, p in enumerate(prep) if not p.get('abstain')]
        gen = dict(zip(go, self._generate(
            [d2l._rag_fix_prompt(self._question(questions[j]),
                                 prep[j]['context'], self.prompt)
             for j in go], self.max_new_tokens, batch_size) if go else []))
        answers = {j: (d2l._rag_quoted_answer(g[0]) if self.prompt == 'quote'
                       else g[0]) for j, g in gen.items()}
        if self.verify:
            answers = self._verified(answers, prep, batch_size)
        out = []
        for j, q in enumerate(questions):
            ctx = prep[j]['context'] or []
            text = answers.get(j, d2l.ABSTAIN)
            _, n_prompt, n_new, secs = gen.get(j, ('', 0, 0, 0.0))
            out.append(d2l.RAGResult(
                q.get('qid') if isinstance(q, dict) else None,
                self._question(q), prep[j].get('query_used'),
                list(prep[j].get('ranked_ids') or []),
                [c['id'] for c in ctx], text,
                d2l.parse_citations(text, len(ctx)), d2l._rag_abstained(text),
                n_prompt, n_new, round(prep[j].get('seconds', 0) + secs, 4)))
        return out

    @staticmethod
    def _question(q):
        return q['question'] if isinstance(q, dict) else q

    def _generate(self, messages, max_new_tokens, batch_size):
        """(text, prompt tokens, new tokens, seconds) per chat: greedy,
        thinking off, left padding; Transformers' generate keeps only the
        last position's logits at the prefill (logits_to_keep=1)."""
        tok, model = self.tokenizer, self.model
        texts = [tok.apply_chat_template(m, tokenize=False,
                                         add_generation_prompt=True,
                                         enable_thinking=False)
                 for m in messages]
        eos = model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        out = []
        for b in range(0, len(texts), batch_size):
            enc = tok(texts[b:b + batch_size], return_tensors='pt',
                      padding=True, padding_side='left',
                      add_special_tokens=False).to(model.device)
            t = time.time()
            with torch.no_grad():
                ids = model.generate(
                    **enc, max_new_tokens=max_new_tokens, do_sample=False,
                    temperature=None, top_p=None, top_k=None,
                    pad_token_id=tok.pad_token_id)
            secs = (time.time() - t) / len(enc['input_ids'])
            new = ids[:, enc['input_ids'].shape[1]:].tolist()
            for row, n_prompt in zip(new, enc['attention_mask'].sum(1)):
                n = next((i + 1 for i, x in enumerate(row) if x in eos),
                         len(row))
                out.append((tok.decode(row[:n], skip_special_tokens=True)
                            .strip(), int(n_prompt), n, secs))
        return out

    def _write(self, messages, max_new_tokens):
        """The generator's short replies (queries, passages)."""
        return [t for t, *_ in self._generate(messages, max_new_tokens, 8)]

    def _rerank(self, queries, id_lists):
        """Per query, (chunk id, P(yes)) pairs of its chunks, best first."""
        R = self.retriever
        if self._dense is None:
            self._dense = dict(zip(R.corpus.ids, R.corpus.texts('dense')))
        model, tok = R._reranker()
        out = []
        for q, ids in zip(queries, id_lists):
            p = (d2l.rerank_yes_no(model, tok, q, [self._dense[i] for i in
                                                   ids],
                                   instruction=d2l.BOOK_TASK)
                 if ids else np.zeros(0))
            out.append([(ids[i], float(p[i]))
                        for i in np.argsort(-p, kind='stable')])
        return out

    def _embed(self, hits):
        """Unit vectors of chunk dicts, from the retriever's chunk vectors."""
        R = self.retriever
        if self._pos is None:
            self._pos = {c: i for i, c in enumerate(R.corpus.ids)}
        return R.chunk_vectors()[[self._pos[h['id']] for h in hits]].float(
            ).cpu()

    def _verified(self, answers, prep, batch_size):
        """answers without the sentences whose cited passages the generator
        says do not support them (P(yes) below P(no)); a sentence without
        a citation goes too, and an answer left empty abstains."""
        jobs, sents = [], {}
        for j, a in answers.items():
            ctx = prep[j]['context'] or []
            sents[j] = re.split(r'(?<=[.!?])\s+', a.strip())
            for i, s in enumerate(sents[j]):
                cited = d2l.parse_citations(s, len(ctx))
                if cited and not d2l._rag_abstained(a):
                    jobs.append((j, i, d2l._rag_verify_prompt(
                        s, [ctx[c - 1] for c in cited])))
        keep = set()
        if jobs:
            lp = d2l.label_logprobs(self.model, self.tokenizer,
                                    [m for *_, m in jobs], ['yes', 'no'],
                                    chat=True, enable_thinking=False,
                                    batch_size=batch_size)
            keep = {(j, i) for (j, i, _), l in zip(jobs, lp) if l[0] > l[1]}
        return {j: a if d2l._rag_abstained(a) else ' '.join(
            s for i, s in enumerate(sents[j]) if (j, i) in keep) or d2l.ABSTAIN
                for j, a in answers.items()}
```

### 自由文本答案的评判模型（A Judge for Free-Text Answers）

自由文本里的答案不能靠字符串匹配评分：“`is_train` is passed as `shuffle`” 和 “the data are shuffled exactly when `is_train` is true” 用不同的话给出同一个答案。它们需要一个会读的评分器。`rag_judge` 把问题、参考、关键事实、段落以及答案引用了其中哪些，给第二个模型看，即思考开启的 Qwen3.8-27B，并要求裁决。第一个是准确率所依赖的那个：若一个答案陈述每一个关键事实，并且没有任何与参考矛盾的东西，它就是*正确*（correct）的。

另两个裁决问答案从何而来，而这正是想核对它的用户所依赖的。若答案里的每一条事实陈述都得到其上下文里段落的支持，无论参考说什么，它就是*忠实*（faithful）的；若它所引用的段落本身就足够，它就是*得到支持*（supported）的。三者可以在每个方向上不一致。一个凭记忆的答案可以正确而不忠实；一个忠实重复不完整段落的答案，忠实而错误。微妙的情形是第三个：一个依据段落 [1] 却只引用 [2] 的答案是忠实而未得到支持的，因为支持在上下文里，但引用指向别处。

有些得分不需要评判模型。对不可回答问题的答案由字符串匹配决定：包含弃答句的回复是正确的，单独或在一段解释之后，而任何没有它的回复，无论多么礼貌地拒绝，都算作一个答案并且不正确。对一个可回答问题带弃答句的回复也不正确。*引用精确率*（citation precision）是被引用段落中相关的份额，*引用召回率*（citation recall）是上下文里相关段落中答案所引用的份额。

```{.python .input #rag-judge-defs}
%%tab pytorch
#@save
def rag_judge(judge, tokenizer, item, result, context_texts, batch_size=8,
              thinking=None, max_new_tokens=None):
    """The judge's verdicts on an answer: 'correct' (every key fact stated,
    nothing contradicting the reference), 'faithful' (every statement
    supported by the passages given) and 'supported' (the cited passages
    alone support it). result is a RAGResult or a dict with answer and
    cited_ids (1-based passage numbers). An abstention (the abstention
    sentence in the answer, d2l._rag_abstained) is decided without the
    judge: it is correct exactly for an unanswerable item.
    Without passages only 'correct' is judged. item, result and
    context_texts may also be lists (a list of verdicts comes back, judged
    in batches). judge is a d2l.ChatAPI (tokenizer None; batch_size
    requests in flight; its client sets the thinking switch, records and
    replays) or a Transformers model with its tokenizer. With thinking
    (default: on for a d2l.ChatAPI, off for a model) the judge reasons
    first and its verdict is read after the reasoning; a reply cut off at
    max_new_tokens (default 3,000 with thinking, 64 without) counts as
    malformed. A verdict missing from the judge's JSON after one retry is
    None. A request that fails in transport twice (the server is down, an
    error status) is not a verdict: rag_judge raises, and a recording
    client keeps the replies that did arrive."""
    single = isinstance(item, dict)
    items, results, contexts = (([item], [result], [context_texts])
                                if single else (item, result, context_texts))
    api = hasattr(judge, 'achat')
    thinking = api if thinking is None else thinking
    max_new_tokens = max_new_tokens or (3000 if thinking else 64)
    verdicts, jobs = [], []
    for i, (q, r, ctx) in enumerate(zip(items, results, contexts)):
        r = r._asdict() if hasattr(r, '_asdict') else r
        answer, ctx = r['answer'].strip(), list(ctx or [])
        abstained = d2l._rag_abstained(answer)
        v = {'correct': None, 'faithful': None, 'supported': None}
        if abstained or not q['answerable']:
            v['correct'] = abstained and not q['answerable']
        if abstained:
            v['faithful'] = True  # an abstention states nothing
        verdicts.append(v)
        keys = [] if abstained else [
            k for k in ('correct', 'faithful', 'supported')
            if v[k] is None and (k == 'correct' or ctx)]
        if keys:
            cited = r.get('cited_ids') or []
            jobs.append((i, keys, d2l._rag_judge_messages(
                q, answer, ctx, cited)))
    failed = []
    for attempt in range(2):  # one retry, with the malformed reply shown
        if not jobs:
            break
        replies = d2l._rag_judge_replies(
            judge, tokenizer, [m for _, _, m in jobs], thinking,
            max_new_tokens, batch_size)
        retry = []
        for (i, keys, messages), reply in zip(jobs, replies):
            if isinstance(reply, BaseException):  # no reply: ask again
                if attempt == 0:
                    retry.append((i, keys, messages))
                else:
                    failed.append(reply)
                continue
            parsed = (None if reply is None else
                      d2l._rag_parse_json(reply, keys))
            if parsed is None and attempt == 0:
                retry.append((i, keys, messages + [
                    {'role': 'assistant', 'content': reply or ''},
                    {'role': 'user', 'content': d2l.RAG_JUDGE_V1['retry']}]))
            for k in keys:
                verdicts[i][k] = None if parsed is None else parsed[k]
        jobs = retry
    if failed:
        raise RuntimeError(f'{len(failed)} judge requests failed twice, '
                           f'first: {failed[0]!r}') from failed[0]
    return verdicts[0] if single else verdicts

def citation_metrics(results, items, corpus):
    """Per item, from gold ids: precision (the share of the cited passages
    that are relevant), recall (the share of the relevant passages in the
    context that are cited) and n_cited; NaN where a share has nothing to
    divide by. results are RAGResults or mappings with context_ids and
    cited_ids (1-based passage numbers)."""
    rows = []
    for r, q in zip(results, items):
        r = r._asdict() if hasattr(r, '_asdict') else r
        rel, ctx = d2l.gold_chunk_ids(q, corpus), list(r['context_ids'])
        cited = [ctx[n - 1] for n in r['cited_ids'] if 1 <= n <= len(ctx)]
        found = [c for c in ctx if c in rel]
        rows.append(dict(
            qid=q['qid'], n_cited=len(cited),
            precision=np.mean([c in rel for c in cited]) if cited else np.nan,
            recall=np.mean([c in cited for c in found]) if found else np.nan))
    return pd.DataFrame(rows)
```

## 基线答案（Baseline Answers）

基线使用节块、混合检索、在 3,000 个词元之内按排名次序的前五个块，以及固定提示。我们用它以及另外三种配置回答 240 个 `dev` 问题。我们把每一次这样的运行称为一个*臂*（arm），借用临床试验各组的词。*闭卷*（closed-book）臂不给段落：一个下限。*神谕*（oracle）臂只给金标准片段的块，正如一个完美检索器会做的：检索的一个上限。（不可回答问题没有金标准片段，因此在那里神谕保留检索到的段落。）而 `base-repeat` 用同样设置在其他批次里回答同样的问题，这将告诉我们仅噪声会产生多大的差别。

生成器和评判模型各自需要整块 GPU。在加载任何东西之前，我们用 :numref:`subsec_lm_hf_memory` 的 `d2l.config_memory` 估计什么装得下：八个 3,300 个词元的提示的生成，以及四个 6,300 个词元的提示，大约是下一节最大上下文的长度；检索阶段，生成器在其 GPU 上空闲；以及评判模型。

```{.python .input #rag-memory}
%%tab pytorch
CFG = {m: transformers.AutoConfig.from_pretrained(m, revision=r)
       for m, r in [(GEN, REV[GEN]), (EMB, REV[EMB]),
                    (RERANKER, REV[RERANKER]),
                    (JUDGE['model'], JUDGE['revision'])]}
mem = lambda m, n, b, **kw: {k: v / 2**30 for k, v in d2l.config_memory(
    CFG[m], n, b, **kw).items()}
B6 = CONFIGS['budget-6000']['batch']
g8, g4 = mem(GEN, 3300, BATCH), mem(GEN, 6300, B6)
e, r = mem(EMB, 512, 16), mem(RERANKER, 1024, 16)
j = mem(JUDGE['model'], 5000, CONCURRENCY,  # judgments in flight per card,
        dtype_bytes=1, conv_bytes=2)  # keys and values in FP8
jt = getattr(CFG[JUDGE['model']], 'text_config', CFG[JUDGE['model']])
emb = 2 * jt.vocab_size * jt.hidden_size / 2**30  # input and output (Gi)
w4 = (j['params'] - emb) * (4 + 16 / 128) / 8  # GiB: 4 bits, and a bf16
# scale per 128 weights; the embeddings stay in bf16, two bytes per weight
table = pd.DataFrame({  # GiB
    f'generation, 3,300 x {BATCH}': (g8['weights'], g8['kv_cache'] +
                                     g8['recurrent_state'],
                                     g8['activations']),
    f'generation, 6,300 x {B6}': (g4['weights'], g4['kv_cache'] +
                                  g4['recurrent_state'], g4['activations']),
    'retrieval phase': (g8['weights'] + e['weights'] + r['weights'], 0.0,
                        max(e['activations'], r['activations'])),
    'judge, 4-bit weights': (w4 + 2 * emb, j['kv_cache'] +
                             j['recurrent_state'], 0.0)},
    index=['weights', 'KV and state', 'activations']).T
table['total'] = table.sum(axis=1)
table['limit'] = ['one 24 GB GPU'] * 4
print(table.to_string(float_format='{:.1f}'.format))
print(f'GiB; the judge stores four bits per weight, with a bf16 scale per '
      f'128 weights (W4A16),\nexcept its input and output embeddings, which '
      f'stay in bf16 ({2 * emb:.1f} GiB of the '
      f'{table.weights.iloc[-1]:.1f});\none copy runs on each card, and vLLM '
      f'reserves 95% of the card for weights, cache and activations')
assert table.total.iloc[:2].max() < CARD_GIB  # generation fits one card
KEEP_GEN = table.total.iloc[2] < CARD_GIB  # the generator idles on the card
print('retrieval phase: the generator stays on the card' if KEEP_GEN else
      'retrieval phase: the generator leaves the card and comes back')
```

生成器的权重占 16.7 GiB，因此它得到一整块 24 GB GPU。它的缓存很小。Qwen3.5-9B 是 :numref:`subsec_lm_hf_config` 所描述的那种混合：它的 32 层里只有 8 层存储键和值，其他层携带一个固定大小的状态，因此八个 3,300 个词元的提示对缓存和状态一共需要 1.2 GiB。21.3 GiB 的估计留下了分配器的余量。完整运行里测得的峰值，这些批次 21.7 GiB，四个长提示 22.4 GiB，仍然装得下，因此批量保持为八。评判模型，一个 27B 模型，装进一块卡，因为它的检查点每个权重存储四比特，每 128 个权重一个 bf16 尺度（W4A16：4 比特权重，16 比特激活），输入嵌入和输出矩阵除外，它们保持 bf16。那两个矩阵，各自有词表那么宽，占评判模型 16.4 中的 4.7 GiB，超过四分之一。加上八个在途请求的缓存，估计达到 18.8 GiB。因此每块 24 GB GPU 持有它自己的一份，答案在各份之间分开。

下一个单元加载记录下的答案，并列出本节的四个臂。一次正常运行还再次生成第一个记录下的批次，并把流水线的成批生成与 :numref:`sec_lm_d2l_checkpoint` 的普通解码循环 `d2l.generate` 比较；差别意味着一个填充错误。

```{.python .input #rag-baseline}
%%tab pytorch
RET = {'sections': d2l.BookRetriever(CORPUS, reranker=RERANKER),
       'fixed': d2l.BookRetriever(FIXED, reranker=RERANKER)}
CHUNKS = {c['id']: c for R in RET.values() for c in R.corpus.chunks}
if 'rag-gen-base' in RERUN:
    d2l._rag_save_gens('rag-gen-base', d2l._rag_run_configs(
        ['closed', 'base', 'oracle', 'base-repeat'], DEV, RET, KEEP_GEN,
        DEPTH))
GENS = d2l._rag_load_gens(RERUN)  # every arm of this section and the next
ARMS = ['closed', 'base', 'oracle', 'base-repeat']  # this section's arms
G = GENS[(GENS.split == 'dev') & GENS.config.isin(ARMS)]
print(G.assign(context_tokens=[sum(CHUNKS[i]['n_tokens'] for i in c)
                               for c in G.context_ids])
      .groupby('config').agg(
          answers=('qid', 'size'), context_tokens=('context_tokens', 'mean'),
          prompt_tokens=('n_prompt_tokens', 'mean'),
          new_tokens=('n_new_tokens', 'mean')).reindex(ARMS).round(0)
      .astype(int))

LIVE = d2l.BookQA(list(DEV)[:N_LIVE], 'dev')  # the recorded run's first
live = d2l._rag_run_config('base', LIVE, RET, KEEP_GEN, DEPTH)  # batch, rerun
print(f'live generation: {d2l.lm_peak()}')
ref = GENS[GENS.config == 'base'].set_index('qid')
tok = d2l._rag_generator()[1]  # only the tokenizer: freeing frees the model

def prefix_share(a, b):
    """The share of tokens before the first difference of two texts."""
    x, y = (tok(s, add_special_tokens=False)['input_ids'] for s in (a, b))
    n = next((i for i, (u, v) in enumerate(zip(x, y)) if u != v),
             min(len(x), len(y)))
    return n / max(len(x), len(y), 1)

same = [prefix_share(r['answer'], ref.answer[r['qid']]) for r in live]
ctx = sum(r['context_ids'] == list(ref.context_ids[r['qid']]) for r in live)
print(f'{N_LIVE} base answers generated again: {ctx} with the recorded '
      f'context, {sum(s == 1 for s in same)} identical answers\n  tokens '
      f'agreeing before the first difference: {np.mean(same):.3f}')
oracle = d2l.generate(*d2l._rag_generator(), [d2l.rag_prompt(
    q['question'], [CHUNKS[i] for i in r['context_ids']])
    for q, r in zip(LIVE, live)], chat=True, enable_thinking=False,
    max_new_tokens=MAX_NEW, batch_size=BATCH)
same = [prefix_share(r['answer'], g.text.strip())
        for r, g in zip(live, oracle)]
agree = sum(s == 1 for s in same) >= N_LIVE - 1 and np.mean(same) >= 0.95
print(f'the same prompts through d2l.generate: {sum(s == 1 for s in same)} '
      f'of {N_LIVE} identical\n  tokens agreeing before the first '
      f'difference: {np.mean(same):.3f}: ' + (
          'the two loops agree' if agree else
          'a padding or logits_to_keep bug'))
assert agree, 'batched generation differs from the plain decoding loop'
d2l._rag_free_generator()  # the card goes to the retriever and the judge
```

五个节块持有约 1,700 个词元，并且从不达到预算，因为五个至多 512 个词元的块至多持有 2,560。五个块的限制，而不是预算，界住基线的上下文。（预算计数语料库分词器的词元，它们与生成器的提示词元不同。）答案大约到 110 个词元。现场批次再现记录下的答案，并且两个解码循环逐词元相符。

### 核对评判模型（Checking the Judge）

从此以后每一个准确率都依赖一个模型的裁决。我们为何应当相信它们？我们分两步回答：先看裁决本身，然后对照在没有评判模型的情况下做出的标签核对它们。

下一个单元加载本节和下一节每个答案的记录下的裁决，并从评判模型记录下的回复再次评判其中十二个，这既不需要 GPU 也不需要密钥。思考在这里有一个缺点：一个长时间推理的评判模型可能在给出裁决之前用完词元。因此我们允许至多 12,000 个新词元，包括推理，并在裁决回来格式不对时再问一次，并展示该回复。仍然没有裁决的答案是*未评判*（unjudged）的。它被排除在准确率和失败计数之外，而不是归咎于生成器。

```{.python .input #rag-judge}
%%tab pytorch
LABELS = d2l.api_unpack('lm-rag-judge-labels-v1')  # the judge's selection
REC_DIR = os.path.join('..', 'data', 'lm-api', 'record',
                       ARTIFACTS['rag-judge-cache'][0])
VERDICTS = ['correct', 'faithful', 'supported']
ANSWERS = {(r['config'], r['qid']): r for r in GENS.to_dict('records')}
JUDGE_ID = f'{JUDGE["model"]}@{JUDGE["revision"]}'

def passage(cid):
    c = CHUNKS[cid]
    return ' > '.join(c['heading_path']) + '\n' + c['text']

def judge_client(backend, cache, mode='replay', url='http://127.0.0.1/v1'):
    """The judge through a local vLLM server or OpenRouter (same weights,
    BF16), recording to or replaying from cache."""
    if backend == 'local':
        return d2l.rag_judge_client(url, cache=cache, mode=mode)
    with open(os.path.join(LABELS, 'listing.json')) as f:
        listing = json.load(f)
    client = d2l.openrouter_api(
        'qwen/qwen3.8-27b', 'deepinfra/bf16', listing=listing, cache=cache,
        mode=mode, cost_cap_usd=15.0, reasoning={'enabled': True})
    client.timeout = 3600.0  # a request may take minutes
    return client

def judge_records(clients, recs, concurrency, backend, first=0):
    """Judgment records of answer records (dicts). clients: one judge
    client per server; an answer goes to the server its key picks, so a
    request that repeats meets the same server and cache; concurrency:
    requests in flight per server. first: the index of clients[0]."""
    part = [int(d2l._rag_answer_key(r), 16) % len(clients) for r in recs]
    out = [None] * len(recs)

    def work(k):
        idx = [i for i, p in enumerate(part) if p == k]
        v = d2l.rag_judge(clients[k], None, [ITEMS[recs[i]['qid']]
                                             for i in idx],
                          [recs[i] for i in idx],
                          [[passage(c) for c in recs[i]['context_ids']]
                           for i in idx], batch_size=concurrency,
                          max_new_tokens=JUDGE['max_new_tokens'])
        for i, x in zip(idx, v):
            out[i] = dict(x, server=first + k)

    with concurrent.futures.ThreadPoolExecutor(len(clients)) as ex:
        list(ex.map(work, range(len(clients))))  # raises what work raised
    return [dict(config=r['config'], qid=r['qid'], concurrency=concurrency,
                 backend=backend, judge=JUDGE_ID,
                 answer_sha=d2l._rag_answer_key(r),
                 max_new_tokens=JUDGE['max_new_tokens'], **x)
            for r, x in zip(recs, out)]

def no_verdict(v, rec):
    """Whether the judge left out a verdict it was asked for on answer
    record rec (its reply cut off or malformed, twice)."""
    if d2l._rag_abstained(rec['answer']):
        return False  # decided by rule
    keys = VERDICTS if len(rec['context_ids']) else ['correct']
    return any(v[k] is None for k in keys)

JUD_FILE = d2l._rag_run_path('rag-judge', RERUN)
if 'rag-judge' in RERUN:
    d2l._rag_free_generator()
    for R in RET.values():
        R.release()
    big = sum(torch.cuda.get_device_properties(i).total_memory > 22 * 2**30
              for i in range(torch.cuda.device_count()))
    vllm = os.environ.get('D2L_VLLM') or shutil.which('vllm')
    backend = ('local' if vllm and big else 'openrouter'
               if os.environ.get('OPENROUTER_API_KEY') else None)
    assert backend, ('judging needs vLLM (D2L_VLLM) and a 24 GB GPU, or '
                     'OPENROUTER_API_KEY for the same model on OpenRouter')
    old = d2l._rag_load_judgments(JUD_FILE if os.path.exists(JUD_FILE) else
                                  d2l.lm_registered(ARTIFACTS['rag-judge'][0]))
    key = dict(zip(zip(GENS.config, GENS.qid), GENS.answer_sha))
    rule = set(zip(GENS.config[GENS.abstained], GENS.qid[GENS.abstained]))
    rows = [r for r in old.to_dict('records')  # this judge, these answers
            if r['judge'] == JUDGE_ID and
            key.get((r['config'], r['qid'])) == r.get('answer_sha')]
    print(f'{len(old) - len(rows)} verdicts of another judge or on answers '
          'no longer present')
    rows = [r for r in rows  # abstentions: decided again, by rule (no call)
            if (r['config'], r['qid']) not in rule]
    done = {(r['config'], r['qid']) for r in rows
            if r['concurrency'] == CONCURRENCY}
    todo = [r for r in GENS.to_dict('records')
            if (r['config'], r['qid']) not in done]
    os.makedirs(REC_DIR, exist_ok=True)
    servers = d2l.rag_judge_servers() if backend == 'local' else []
    try:
        with concurrent.futures.ThreadPoolExecutor(max(1, len(servers))) as ex:
            urls = (list(ex.map(lambda s: s.start(), servers)) if servers
                    else ['http://127.0.0.1/v1'])
        print(f'judge backend: {backend}, {len(urls)} server(s), ready '
              f'{(time.time() - T0) / 60:.1f} min after the start')
        clients = [judge_client(backend, os.path.join(
            REC_DIR, f'judge-{k}.jsonl'), 'record', u)
            for k, u in enumerate(urls)]
        last = 0.0  # a chunk starts only if it should end within budget
        # a request that fails twice raises: the chunks saved so far stay,
        # the recorded replies too, and the next run resumes
        while todo and time.time() - T0 + last < 60 * JUDGE_MINUTES:
            t = time.time()
            rows += judge_records(clients, todo[:CHUNK], CONCURRENCY, backend)
            todo, last = todo[CHUNK:], time.time() - t
            d2l.write_jsonl(JUD_FILE, rows)  # a stopped run resumes here
            print(f'{len(rows)} judged, {len(todo)} to go, '
                  f'{(time.time() - T0) / 60:.1f} min')
        base = sorted(r['qid'] for r in rows if r['config'] == 'base' and
                      r['concurrency'] == CONCURRENCY and
                      r['qid'].startswith('dev'))
        if (not todo and not any(r['concurrency'] != CONCURRENCY
                                 for r in rows)
                and len(base) >= N_REPEAT
                and time.time() - T0 + last < 60 * JUDGE_MINUTES):
            pick = set(random.Random('repeat|0').sample(base, N_REPEAT))
            rows += judge_records(  # one server, twice the requests in flight
                [judge_client(backend, os.path.join(
                    REC_DIR, 'judge-rep16.jsonl'), 'record', urls[0])],
                [r for r in GENS.to_dict('records') if r['config'] == 'base'
                 and r['qid'] in pick and not r['abstained']],  # by rule
                2 * CONCURRENCY, backend)
    finally:
        for server in servers:
            server.stop()
    print(f'{len(todo)} answers still to judge: run D2L_RERUN=rag-judge '
          'again' if todo else 'every answer is judged')
    d2l.lm_save_table(ARTIFACTS['rag-judge'][1], pd.DataFrame(rows),
                      on=['config', 'qid', 'concurrency'],
                      key=ARTIFACTS['rag-judge'][0])
    members = {f: open(os.path.join(REC_DIR, f), 'rb').read()
               for f in sorted(os.listdir(REC_DIR))}
    members['manifest.json'] = json.dumps(dict(
        judge=JUDGE, prompt='RAG_JUDGE_V1', backends=sorted(
            {r['backend'] for r in rows}), concurrency=CONCURRENCY,
        repeat_concurrency=2 * CONCURRENCY, n=len(rows)), indent=1).encode()
    d2l.lm_save_rerun(ARTIFACTS['rag-judge-cache'][1],
                      lambda p: d2l.lm_write_zip(p, members))
    print(f'rag-judge: {(time.time() - T0) / 60:.1f} min since the start')
JUD = d2l._rag_load_judgments(JUD_FILE)
assert (JUD.judge == JUDGE_ID).all(), 'verdicts of another judge'
judged = JUD[JUD.concurrency == CONCURRENCY].merge(  # on these answers
    GENS[['config', 'qid', 'answer_sha']], on=['config', 'qid',
                                               'answer_sha'])
cache = (REC_DIR if 'rag-judge' in RERUN else
         d2l.lm_registered(ARTIFACTS['rag-judge-cache'][0]) and
         d2l.api_unpack(ARTIFACTS['rag-judge-cache'][0]))
first = (judged[(judged.config == 'base') & ~judged.qid.map(  # judged by
    lambda q: ANSWERS['base', q]['abstained'])]  # the model, not by rule
    .sort_values('qid').head(12))
if cache and len(first):  # replayed from the cache: no server, no GPU
    again = pd.concat([pd.DataFrame(judge_records(
        [judge_client(g.backend.iloc[0], os.path.join(
            cache, f'judge-{int(k)}.jsonl'))],
        [ANSWERS[c] for c in zip(g.config, g.qid)], CONCURRENCY,
        g.backend.iloc[0], first=int(k)))
        for k, g in first.groupby('server')]).sort_values('qid')
    assert (again[VERDICTS].astype(str).values ==
            first[VERDICTS].astype(str).values).all()
    print(f'{len(first)} base judgments replayed from the judge cache: '
          'identical')
here = judged.merge(G[['config', 'qid']])  # this section's dev arms
print(pd.DataFrame({
    'answers': G.groupby('config').size(),
    'judged': here.groupby('config').size(),
    'unjudged': here.assign(none=here.correct.isna()).groupby(
        'config').none.sum()}).reindex(ARMS).fillna(0).astype(int).to_string())
print('unjudged: no verdict on correctness after the one retry (left out '
      'of accuracy)')
```

回放的裁决与记录下的相符，并且四个臂的每个答案都有裁决。

评判模型本身由测量选定。来自其他家族的两个前沿模型，Claude Opus 5.5 和 Gemini 4 Argon，给一个更早、更小的生成器 Qwen3-4B 的 200 个答案打了标签，而三个大小的九个 Qwen 候选评判同样的答案，思考开启和关闭。思考关闭时每个候选都宽松，放过许多两个标注者都称为错的答案。思考开启时，评判模型在决定之前走完关键事实，而这正是抓住缺失事实的东西；然而较小的候选常常推理到它们的回复被截断，并且与标注者一致得更少。200 个答案的一半服务于这次选择，另外 100 个测试它。选定的评判模型然后以 8 比特权重运行；以 4 比特权重它必须再次通过测试。那套集合有第二个缺陷：我们的生成器强于 Qwen3-4B，它的错误可能更微妙。因此同样两个标注者还给 `dev` 上 Qwen3.5-9B 的 100 个基线答案打了标签，即*校准集*（calibration set）。下一个单元在两套集合上，把评判模型与每个标注者以及与他们的*共识*（consensus），即二者一致的那些答案，比较。在 `correct` 上，校准集一百个裁决里有十个是规则的而不是评判模型的，因为答案弃答。

```{.python .input #rag-judge-validation}
%%tab pytorch
CAL_LABELS = d2l.api_unpack('lm-rag-judge-labels-v2')  # this generator's
V1_VERDICTS = d2l.api_unpack('lm-rag-judge-v1cal-v1')  # this judge on v1
read = lambda d, f: [json.loads(l) for l in open(os.path.join(d, f))]

def by_rule(p, v):
    """Verdicts v (dict) with correct decided by rule as rag_judge does:
    an abstention is correct exactly for an unanswerable question, and an
    answer to an unanswerable question is wrong."""
    v = dict(v)
    if d2l._rag_abstained(p['answer']):
        v.update(correct=not ITEMS[p['qid']]['answerable'], faithful=True)
    elif not ITEMS[p['qid']]['answerable']:
        v['correct'] = False
    return v

def kappa(a, b):
    """Cohen's kappa of two 0/1 arrays."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    pe = a.mean() * b.mean() + (1 - a.mean()) * (1 - b.mean())
    return ((a == b).mean() - pe) / (1 - pe) if pe < 1 else 1.0

def agreement(a, b, n_boot=2000, seed=0):
    """Agreement and kappa with 95% intervals, pairs resampled."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    rng = np.random.default_rng(seed)
    boot = [(a[i] == b[i]).mean() for i in rng.integers(0, len(a), (
        n_boot, len(a)))]
    rng = np.random.default_rng(seed)
    kb = [kappa(a[i], b[i]) for i in rng.integers(0, len(a), (
        n_boot, len(a)))]
    q = lambda x: np.quantile(x, [0.025, 0.975])
    return ((a == b).mean(), *q(boot)), (kappa(a, b), *q(kb))

def calibrate(cal, v, lab, name):
    """Print the judge's agreement with each labeler and their consensus,
    the labelers' with each other and the rule's decision on acceptance;
    cal: the labeled answers, v: the judge's verdicts on them (dicts),
    lab: qid -> labels."""
    rows = []
    for k in ('correct', 'faithful'):
        for who, field in (('frontier', f'{k}_frontier'),
                           ('second', f'{k}_second'), ('consensus', k)):
            keep = [(x[k], lab[p['qid']][field]) for p, x in zip(cal, v)
                    if None not in (x[k], lab[p['qid']][field])]
            (acc, alo, ahi), (kap, klo, khi) = agreement(*zip(*keep))
            rows.append({'verdict': k, 'against': who, 'pairs': len(keep),
                         'agreement': f'{acc:.2f} [{alo:.2f}, {ahi:.2f}]',
                         'kappa': f'{kap:.2f} [{klo:.2f}, {khi:.2f}]'})
    print(f'{name}:\n' + pd.DataFrame(rows).to_string(index=False))
    for k in ('correct', 'faithful'):
        pairs = [(lab[p['qid']][f'{k}_frontier'],
                  lab[p['qid']][f'{k}_second']) for p in cal]
        print(f'the two labelers on {k}: kappa '
              f'{kappa(*zip(*[t for t in pairs if None not in t])):.2f}')
    wrong = [x['correct'] for p, x in zip(cal, v)
             if lab[p['qid']]['correct'] is False]  # both labelers: wrong
    print(f'the judge passes {sum(w is True for w in wrong)} of the '
          f'{len(wrong)} answers both labelers call wrong')
    for k in ('correct', 'faithful'):  # the rule, written down beforehand
        (acc, _, _), (_, klo, _) = agreement(*zip(*[
            (x[k], lab[p['qid']][k]) for p, x in zip(cal, v)
            if None not in (x[k], lab[p['qid']][k])]))
        print(f'judge against the consensus on {k}: agreement {acc:.2f}, '
              f'kappa interval from {klo:.2f}:\n  ' + (
                  'accepted (agreement >= 0.8, kappa interval above 0.4)'
                  if acc >= 0.8 and klo > 0.4 else 'not accepted: claims '
                  'that rest on it carry the agreement'))

cal = read(CAL_LABELS, 'pairs.jsonl')  # base answers on dev, as recorded
lab = {r['qid']: r for r in read(CAL_LABELS, 'dev_judge_labels.jsonl')}
jb = judged[judged.config == 'base'].set_index('qid')
assert all(jb.answer_sha[p['qid']] == d2l._rag_answer_key(p)
           for p in cal), 'labels on other answers than the judged ones'
v = [{k: None if (x := jb.loc[p['qid'], k]) is None else bool(x)
      for k in VERDICTS} for p in cal]  # Python bools
graded = [not d2l._rag_abstained(p['answer']) for p in cal]
unans = [not ITEMS[p['qid']]['answerable'] for p in cal]
print(f'{len(cal)} calibration answers of {GEN}, base on dev; '
      f'{sum(not g or u for g, u in zip(graded, unans))} are decided by '
      f'rule on correct\n  ({len(cal) - sum(graded)} abstain, '
      f'{sum(g and u for g, u in zip(graded, unans))} answer an '
      'unanswerable question); unjudged (left out): '
      f'{sum(x["correct"] is None for x in v)}')
calibrate(cal, v, lab, 'this generator\'s answers (labels-v2)')

# The earlier set: 100 answers of Qwen3-4B, the half of labels-v1 that
# did not serve the judge's selection, judged by this judge
old_cal = [p for p in read(LABELS, 'pairs.jsonl') if p['set'] ==
           'calibration']
v1 = {r['qid']: r for r in read(V1_VERDICTS, 'verdicts.jsonl')}
assert {r['judge'] for r in v1.values()} == {JUDGE_ID}
old_cal = [p for p in old_cal if p['qid'] in v1]  # those it was asked
lab1 = {r['qid']: r for r in read(LABELS, 'dev_judge_labels.jsonl')}
print()
calibrate(old_cal, [by_rule(p, {k: v1[p['qid']][k] for k in VERDICTS})
                    for p in old_cal], lab1,
          f'the earlier set: {len(old_cal)} answers of Qwen3-4B (labels-v1)')
old = next(c for c in json.load(open(os.path.join(
    LABELS, 'candidates', 'table.json'))) if c['name'] == 'qwen35-4b-off')
oc = old['calibration']['correct']
print(f'the old judge (Qwen3.5-4B, thinking off) there on correct: '
      f'agreement {oc["acc"]:.2f}, kappa {oc["kappa"]:.2f} '
      f'[{oc["k_lo"]:.2f}, {oc["k_hi"]:.2f}];\n  it passes '
      f'{old["calibration"]["false_correct"][0]} of the '
      f'{old["calibration"]["false_correct"][1]} answers the labelers call '
      'wrong')
if len(JUD) and 2 * CONCURRENCY in JUD.concurrency.values:
    J = JUD[JUD.config == 'base']
    n16 = (J.concurrency == 2 * CONCURRENCY).sum()
    both = J.groupby('qid').filter(lambda g: g.concurrency.nunique() == 2)
    changed = both.groupby('qid').apply(lambda g: (g[VERDICTS].astype(
        str).nunique() > 1).any(), include_groups=False)
    print(f'judged again on one server at concurrency {2 * CONCURRENCY} '
          f'(first run {CONCURRENCY} per server):\n  {changed.sum()} of '
          f'{len(changed)} answers changed a verdict (of {N_REPEAT} drawn, '
          f'{N_REPEAT - n16} abstentions are decided by rule)')
```

我们接受一个与共识的一致至少为 0.8、并且其 κ 区间保持在 0.4 之上、远离偶然的评判模型。在更早的集合上评判模型轻松通过。它在 `correct` 裁决的 97% 上与共识一致，在 `faithful` 的 94% 上一致，κ 为 0.91 和 0.80，并且它放过两个标注者都称为错的 21 个答案中的零个。这些数字讨好，因为共识留下标注者不一致的那些难答案。公平的比较是与每个标注者单独比较。在那里评判模型在 `correct` 上达到 κ 0.89 和 0.77，而标注者彼此达到 0.81：评判模型大约与第三个标注者一样可靠。它所取代的评判模型，一个思考关闭的 4B 模型，放过了那 21 个错误答案中的 14 个，而这正是选择本意要去掉的宽松。

在我们自己生成器的答案上，同样的规则拒绝评判模型，而 κ 几乎不告诉我们原因。评判模型在 `correct` 裁决的 97% 上与共识一致，在 `faithful` 的 98% 上一致，然而 `correct` 上的 κ 是 0.00，区间从 0.00 到 1.00。这就是我们在核对者和核验者那里遇见的效应：Qwen3.5-9B 答得好，并且在标注者一致的 93 个答案里，他们只称 3 个为错。错误答案如此之少，几乎全部一致都是仅份额所预测的一致，而区间说 κ 可以是任何值。不过这三个答案确实告诉我们一些事。每一个都漏掉一个关键事实，而评判模型放过全部三个：它对一个被省略的事实是宽松的，而这是生成器最常见的错误。标注者彼此一致得比在更早的集合上更少，`correct` 上 κ 0.47，`faithful` 上 0.64。如规则所规定，依赖评判模型的主张携带它的一致而不是 κ。宽松也设定一个方向。在这些答案上评判模型偏向放过，因此它所报告的准确率，若有偏向，是偏高的。这些标签上的任何校准都去不掉的最后一个限度：标签来自模型，不是来自人。

给想重新生成裁决的读者一个实用说明。这需要 vLLM，一个在 GPU 上成批处理许多请求的推理服务器，这里是每块 24 GB GPU 上评判模型 4 比特权重的一份。vLLM 钉住它自己的 PyTorch，因此它住在自己的环境里（`uv venv`，然后 `uv pip install vllm==0.33.0`），其 `vllm` 可执行文件由变量 `D2L_VLLM` 点名。没有这样一块 GPU 时，同一个模型，以 bf16，可以在 OpenRouter 上调用，每 1,000 次评判约 \$3。然而其他权重在某些答案上给出其他裁决：在 Qwen3-4B 的 198 个带标签答案上，评判模型的 8 比特和 4 比特构建在 `correct` 上大约十五个答案里有一个不一致。

### 基线报告（The Baseline Report）

在平均之前，一个答案。本章以询问书里旧的 `load_array` 辅助函数如何决定要不要打乱其数据开始，而 :numref:`sec_lm_retrieval` 的检索器把写出此事的段落排在第一。下一个单元打印生成器对该问题在没有段落时、以及带基线的五个段落时的回复，每个带评判模型的裁决。

```{.python .input #rag-load-array}
%%tab pytorch
# The question of the chapter's introduction, about load_array (dev-0001),
# answered without passages and by the baseline, with the judge's verdicts
item = ITEMS['dev-0001']
wrap = lambda t, first='': textwrap.fill(t, 96, initial_indent=first,
                                         subsequent_indent='    ')
print(wrap(f'question: {item["question"]}'))
print(wrap(f'reference: {item["reference"]}'))
for c in ('closed', 'base'):
    rec = ANSWERS[c, item['qid']]
    jv = judged[(judged.config == c) & (judged.qid == item['qid'])]
    verdicts = ', '.join(f'{k} {jv[k].iloc[0]}' for k in VERDICTS
                         if len(jv) and pd.notna(jv[k].iloc[0]))
    print(f'\n{c}, {len(rec["context_ids"])} passages; judge: '
          f'{verdicts or "no verdict"}')
    print(wrap(rec['answer'], '    '))
```

没有段落时，生成器发明一个看似合理的机制，一个由调用者设置的 `shuffle` 参数，并且从不提及 `is_train`；评判模型把答案标为错。带五个检索到的块时，它说 `is_train` 作为 `shuffle` 传给 `DataLoader`，这是书的答案，并且它引用它从中取出这一点的段落。这是系统在做它被建成要做的事：评判模型称该答案正确、忠实并且得到支持。

在报告里每个比率都带一个重采样文档的 95% 区间，因为从同一文档起草的问题共享其难度，并且臂之间的每个差都在同样问题上成对（:numref:`sec_lm_eval_suites`，:numref:`subsec_mdl-paired-comparisons`）。

报告有一行值得在读之前预测。`base-repeat` 把同样的 240 个提示以贪心解码送给同一个模型，只有每批八个里的邻居不同。它的答案会有多少改变？

```{.python .input #rag-baseline-report}
%%tab pytorch
CLUSTER = d2l._rag_clusters(ITEMS.values(), CORPUS)  # qid: its document
boot, paired = d2l._rag_boot, d2l._rag_paired  # 'mean [95% interval]'
scores = lambda c, split='dev': d2l._rag_scores(  # per-question scores
    c, split, GENS, JUD, RET, ITEMS, CLUSTER, CONCURRENCY)
ready = lambda *c, split='dev': d2l._rag_ready(  # are all of c's verdicts in?
    c, split, GENS, JUD, RERUN, CONCURRENCY)
S = {c: scores(c) for c in ('closed', 'base', 'oracle', 'base-repeat')
     if ready(c)}
METRICS = ['recall@5', 'cov@3000', 'accuracy', 'faithful', 'cite_precision',
           'cite_recall', 'supported']
if len(S) == 4:
    rows = {c: {m: boot(S[c][m], cluster=S[c].cluster) for m in METRICS}
            for c in ('closed', 'base', 'oracle')}
    for m in ('recall@5', 'cov@3000'):  # the oracle bypasses retrieval
        rows['oracle'][m] = 'n/a'
    for c in rows:
        s = S[c]
        rows[c]['abstain, unanswerable'] = boot(
            s.abstained[~s.answerable], cluster=s.cluster[~s.answerable])
        rows[c]['abstain, answerable'] = boot(
            s.abstained[s.answerable], cluster=s.cluster[s.answerable])
    print(pd.DataFrame(rows).to_string())
    print('unjudged, left out of accuracy: ' + ', '.join(
        f'{c} {S[c].accuracy.isna().sum()}' for c in S))
    B = S['base']
    ans = lambda m: m.answerable_a
    spec = lambda m: m.answerable_a & m.book_specific_a
    print(pd.DataFrame([
        ('base - closed', 'all', paired(B, S['closed'], 'accuracy')),
        ('oracle - base', 'all', paired(S['oracle'], B, 'accuracy')),
        ('oracle - base', 'answerable', paired(S['oracle'], B, 'accuracy',
                                               ans)),
        ('base - closed', 'book-specific, answerable',
         paired(B, S['closed'], 'accuracy', spec)),
        ('base-repeat - base', 'all (other batches only)',
         paired(S['base-repeat'], B, 'accuracy'))],
        columns=['difference', 'questions', 'accuracy [95% CI]'])
          .to_string(index=False))
    print(f'oracle - base on faithful: {paired(S["oracle"], B, "faithful")}')
    C = S['closed'][S['closed'].answerable & S['closed'].book_specific]
    Bs = B[B.answerable & B.book_specific]
    print(f'book-specific answerable questions ({len(C)}): closed book '
          f'{boot(C.accuracy, cluster=C.cluster)},\n  '
          f'base {boot(Bs.accuracy, cluster=Bs.cluster)}')
    A = B[B.answerable].merge(S['closed'][['qid', 'accuracy']], on='qid',
                              suffixes=('', '_closed'))
    for name, m in (('a relevant chunk in the context', A.hit == 1),
                    ('no relevant chunk in the context', A.hit == 0),
                    ('closed-book arm correct', A.accuracy_closed == 1),
                    ('closed-book arm wrong', A.accuracy_closed == 0)):
        print(f'base accuracy, {name} ({m.sum()}): '
              f'{boot(A.accuracy[m], cluster=A.cluster[m])}')
if {'base', 'base-repeat'} <= set(GENS.config):  # answers, not verdicts
    b, r = (GENS[(GENS.config == c) & (GENS.split == 'dev')].set_index('qid')
            for c in ('base', 'base-repeat'))
    r = r.loc[b.index]
    same_ctx = b.context_ids.map(tuple) == r.context_ids.map(tuple)
    differ = b.answer != r.answer
    print(f'base and base-repeat (same questions, other batches): '
          f'{(~same_ctx).sum()} of {len(b)} contexts differ\n  (the query '
          f'embeddings were batched differently too);\n  with the same '
          f'context {differ[same_ctx].sum()} of {same_ctx.sum()} answers '
          f'differ')
print('* fewer than 100 questions (documents resampled)\n+ fewer than 30 '
      'documents: questions resampled, an interval that is likely too '
      'narrow')
```

240 个上下文里没有一个改变，然而 240 个答案里有 95 个改变了：40%。准确率的移动小于其噪声：差是 $-0.017$，区间从 $-0.04$ 到 +0.01，包含零。没有任何东西坏了。当一个提示批次的填充改变时，每个矩阵乘积的形状也改变，并且 GPU 可能以另一种次序加上同样的 bf16 数；logit 移动几个舍入步。凡是两个最可能的词元近乎平局之处，这就翻转贪心选择，并且从那个词元起答案走上另一条路。:numref:`subsec_lm_hf_kernels` 在把一批从一个提示改成两个时遇见了同样的近乎平局。

因此贪心解码只对固定的批量、精度和核是确定的。一次评估必须把它所比较的配置以同样方式成批，或者把重新成批计为噪声（:numref:`sec_lm_scoring`）。这里重新成批使准确率移动至多约 0.04，并且对流水线的一处改动必须做得比那更好，我们才相信它。评判模型的服务器也成批处理其请求，因此同样的效应到达裁决：以两倍在途请求再次评判时，54 个答案里有 5 个改变了裁决。每个臂都以同样的并发评判，因此这种噪声加宽成对区间，而不是偏爱某一个臂。

知道噪声的大小之后，报告的其余部分读起来很快。对 97% 的可回答问题，前五个里有一个相关块：检索在这里几乎已经解决。这不应当使我们惊讶。问题从书的段落起草，并且像第一个例子一样常常复用它们的词，而 :citet:`Lee.Chang.Toutanova.2019` 观察到，当提问的人已经知道答案时，仅 BM25 就检索得很好。有那些块时，生成器正确回答全部 `dev` 问题的 0.91，没有它们时 0.32，增益约 0.6。闭卷得分不是零，也不应当是：书是公开的，并且有些问题问的是常识。在核对者标为本书特有的 145 个可回答问题上，闭卷准确率降到 0.15，对照有检索时的 0.91。那一对数字就是支持检索的理由。段落也并不只是唤起生成器的记忆：基线大约十个可回答问题里正确回答九个，无论闭卷臂在那里是对还是错。

答案大多来自它们的段落。评判模型称其中 0.93 忠实，并发现被引用段落对 0.87 足够。引用精确率是 0.72，召回率 0.88；从金标准片段算的精确率是严格的，因为引用一个不是金标准的支持段落会计为不利于它。基线在 20 个不可回答问题中的 19 个上弃答，并在 1% 的可回答问题上弃答。

神谕臂正确回答全部问题的 0.93。它的上下文对每个可回答问题都持有一个相关块，这就是为何其引用精确率按构造为 1.00，并且其 Recall@5 和覆盖是 `n/a`：它绕过检索器。它的答案也不更忠实：0.94 对照基线的 0.93，一个区间从 $-0.03$ 到 +0.04 的差。在可回答问题上它相对基线的增益是 +0.02，区间从 $-0.03$ 到 +0.07，并且无法与零区分。为何这么少？当一个问题的上下文持有一个相关块时，称该问题为一次*命中*（hit）。令 $h$ 为可回答问题中命中的份额，$a_1$ 和 $a_0$ 为命中上和未命中上的准确率。那么可回答问题上的准确率是

$$\textrm{accuracy} = h\, a_1 + (1 - h)\, a_0.$$
:eqlabel:`eq_lm_rag_hit`

准确率是检索成功有多经常、以及生成器在每种情形下做得有多好的混合。这里 220 个上下文里有 213 个持有一个相关块，$h = 213/220$，$a_1 = 0.93$，并且在七次未命中上 $a_0 = 0.29$。一个完美检索器只能把那七次未命中变成命中。若命中上的准确率保持在 $a_1$，它会加上 $(1 - h)(a_1 - a_0) \approx 0.032 \times 0.64 \approx 0.02$：检索已经没有空间显示增益，而神谕的 +0.02 与那个估计相符。大胆的一步是假定 $a_1$ 不动。神谕只传递金标准块，约 480 个上下文词元对照基线的 1,700，因此也去掉可能分散生成器的段落。那是否抬高命中上的准确率，240 个问题说不出。

本节所有东西里，分解 :eqref:`eq_lm_rag_hit` 是要记住的结果。在尝试任何一处改动之前，它说先改进哪个阶段，而这里它指向生成器：可回答问题上的 20 个错误里，15 个是在上下文里有相关段落时做出的。

本节开篇的那个错误答案是那十五个之一：它的段落在上下文里，排在第一。哪一阶段丢掉了它们每一个，并且另一种分块、查询或上下文是否会救回一些？:numref:`sec_lm_rag_fixes` 一次改变一个阶段，并按阶段给失败分类。

## 小结

当一个检索增强生成器答错时，一个准确率数字说不出它的哪一阶段失败了，尽管每个阶段需要不同的修补。定位失败需要仪器：语料库上带已知答案和金标准片段的问题，这里由模型而不是人起草并核对；一个在读任何准确率之前对照独立标签核对过的评判模型；以及对每个阶段的单独测量，在没有段落的下限与只有正确段落的上限之间。在本书上，基线正确回答 `dev` 问题的 0.91，对照没有段落时的 0.32。检索几乎已经解决，分解 $h\,a_1 + (1-h)\,a_0$ 几乎不给完美检索器留下可加的，并且大多数错误答案在上下文里有相关段落：生成器限制准确率。bf16 下的贪心解码也依赖批量，它改变了 40% 的答案，而没有改变准确率。

## 练习

1. [code] **回答段落的位置。** 取基线上下文恰好持有一个相关块的可回答 `dev` 问题。构建五个块的上下文，相关块放在位置 1 到 5，另外四个按排名次序。
    1. 预测准确率如何依赖位置，然后测量它，带对照位置 1 的成对区间。评判需要评判模型服务器独占一块 24 GB GPU。只有一块 GPU 时，改为测量答案在每个位置引用相关段落有多经常，这不需要评判模型。
    1. 结果是否显示 :citet:`Liu.Lin.Hewitt.ea.2024` 在长上下文里发现的中间下陷？从书的更多块构建更长的上下文，直到它显示，或直到 6,000 个词元，并报告中间位置落后的长度，如果有的话。只有一块 GPU 时，再次计数对相关段落的引用，而不是评判。
   :exlabel:`ex_lm_rag-position`

1. [code] **引用精确率对照支持。** 从金标准片段算的引用精确率把每一个不是金标准的被引用段落计为错误。
    1. 收集至少引用一个金标准块之外段落的基线答案。带着它们的段落读其中 20 个，并计数确实支持其句子的引用。
    1. 把引用精确率与评判模型对每个答案的 `supported` 裁决比较。它们在多少个答案上不一致，并且在你的 20 个上，二者中哪一个更经常是对的？
   :exlabel:`ex_lm_rag-citations`

1. **先改进哪个阶段。** 一位同事的流水线对 90% 的问题把一个相关块放进上下文，并且其准确率在有相关块时为 0.7，没有时为 0.2。
    1. 用 :eqref:`eq_lm_rag_hit` 计算它的准确率，以及带神谕上下文时的准确率，假定给定命中时的准确率保持在 0.7。哪一个增益更多：一个完美检索器，还是把给定命中时的准确率抬到 0.8？
    1. 为何“给定命中时的准确率保持在 0.7”是一个假定？说出一种完美检索器也会改变给定命中时准确率的方式，并说明为何本节的神谕臂说不出它是否如此。
    1. 假定两种配置在 240 个问题的 10% 上不一致。估计准确率成对差的标准误，以及一个 95% 区间会与零分开的最小增益。240 个问题能检测两种改进中的哪一种？
   :exlabel:`ex_lm_rag-invest`

1. **没有信息的一致。** 在一个条目的答案是否唯一上，核验者和核对者在 536 个条目的 96% 上一致，κ = 0.00。
    1. 写下 536 个条目上的一张计数表（二者都通过，只有核验者通过，只有核对者通过，二者都拒绝），一致为 0.96 且 κ = 0。两个评分者之一必须做什么？
    1. 证明 κ = 0 恰好当二者都拒绝的条目份额等于两个评分者拒绝率的乘积。
    1. 一个评判模型放过 95% 的答案，一个标注者放过 90%。无论答案如何，二者能达到的最大 κ 是多少？这对比较生成器以不同比率答对的各套答案上的 κ 意味着什么？
   :exlabel:`ex_lm_rag-kappa`

1. [code] **人工标签对照核验者。** 抽出 20 个 `dev` 条目和 10 个被前沿核验者拒绝的候选（来自 `lm-book-qa-api-cache-v1` 的记录下的回复），种子 0，并隐藏哪个是哪个。
    1. 对每一个，读问题、参考和金标准片段，并自己决定它是否独立成立，参考是否得到支持且完整，以及答案是否唯一。
    1. 计算你与核验者的一致以及 Cohen 的 κ，带自助法区间。30 个条目能显示什么，不能显示什么？
    1. 读你不一致的那些条目。它们是模型的错误，还是你的？
   :exlabel:`ex_lm_rag-hand-labels`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §19.5]{.kicker}

检索增强生成<br>**本书上的一套问题 · 阶段及其测量 · 一个核对过的评判模型 · 下限、基线与上限**
:::
:::

::: {.slide title="回答段落排在第一，答案仍然漏掉它的事实（The Answering Passage Was First, and the Answer Still Missed Its Fact）"}
[问题]{.kicker}

**问题：** 在 PyTorch 里，放在普通 Python 列表里、而不是 `nn.Sequential` 里的模块会怎样？

- 段落 [1]，排在第一：“... Modules in a plain list stay unregistered, without any warning.”
- 答案：四句关于注册的话，引用 [2] 和 [3]。没有任何关于警告的内容。
- 评判模型：错；忠实；得到支持。

::: {.d2l-note .warn}
基线正确回答 240 个问题的 0.91。段落被跳过了？被邻居误导了？对其他问题，排得太低？一个准确率数字说不出。
:::
:::

::: {.slide title="到本幻灯片结束时你能够（By the End of This Deck You Can）"}
[目标]{.kicker}

- 构建一套带金标准段落、并且划分之间没有泄漏的问题；
- 测量每个阶段：召回率、词元预算下的覆盖、准确率、忠实性、引用；
- 在信任其准确率之前核对一个模型评判者；
- 界住一个更好的检索器能加上什么，在没有段落的下限与神谕上限之间。

**贯穿例子：** 本书作为 5,324 个节块；关于 32 份文档的 240 个 `dev` 问题，其中包括本章的 `load_array` 问题；Qwen3.5-9B 作答，Qwen3.8-27B 评判。
:::

::: {.slide title="检索器找到段落；本幻灯片测量用它们做了什么（A Retriever Finds Passages; This Deck Measures What Is Done with Them）"}
[此处何在]{.kicker}

::: {.cols .vc}
::: {.col}
| 推进 | 节 |
|---|---|
| 向量 | 词嵌入 |
| | 预训练编码器 |
| | 来自对比训练的文本嵌入 |
| 寻找 | 稀疏、稠密与近似检索 |
| 使用 | **检索增强生成** |
| | RAG 中的失败与修复 |
:::

::: {.col .narrow}
- **用到：** 由倒数排名融合的 BM25 + 稠密搜索、一个重排序器、成对自助法区间。
- **略过：** 改变阶段、给失败分类并测试修复（下一节）；智能体循环内部的检索。
:::
:::
:::

::: {.slide title="你自己语料库上的一套问题带来金标准段落（A Question Set over Your Own Corpus Comes with Gold Passages）"}
[问题集]{.kicker}

| 类型 | 单段落 | 解释 | 数值 | 代码 | 多跳 | 不可回答 |
|---|---|---|---|---|---|---|
| `dev`、`test` 各 | 120 | 40 | 20 | 20 | 20 | 20 |

- 条目：问题、参考、**关键事实**、**金标准片段**（字符范围）、替代片段、标志。
- 按**文档**划分：166 `train`，32 `dev`，32 `test`，使得一个在 `train` 上调过的系统从未见过一个 `dev` 答案的段落。
- 若一个块重叠一个片段的一半，或它自己的一半，该块就相关。

::: {.d2l-note}
片段，不是块 id：相关性对任何分块重新计算。
:::
:::

::: {.slide title="模型起草、核对并核验每一个问题，中间有规则（Models Drafted, Checked and Verified Every Question, with Rules Between）"}
[该套如何做成]{.kicker}

| 步骤 | 由 |
|---|---|
| 每个段落起草两个问题 | DeepSeek-V4.1-Flash |
| 逐字证据，没有 “the passage above”，没有抄写的词，没有近重复 | 规则 |
| 独立成立？得到支持？完整？唯一？ | Qwen3.8-27B |
| 核验每一个 `dev` 和 `test` 条目 | Claude Opus 5.5 |

核验者：620 次调用，约 \$7；整套约 \$15。

::: {.d2l-note .warn}
模型共有的盲点通过每一次核对。核验者可能读过本书。核对者也是评判模型。
:::
:::

::: {.slide title="核对：核验者与核对者在 84% 的条目上一致。那是一致吗？（Check: Verifier and Checker Agree on 84% of Items. Is That Agreement?）"}
[核对]{.kicker}

二者大约十个里放过 9 个。Cohen 的 kappa 用评分者自己的通过率下的偶然一致 $p_e$ 校正观察到的一致 $p_o$：

$$\kappa = \frac{p_o - p_e}{1 - p_e}$$

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** $p_e \approx 0.9^2 + 0.1^2 = 0.82$，因此 $\kappa \approx (0.84 - 0.82)/0.18 \approx 0.1$（测得：0.12）。几乎不高于偶然：各自拒绝的少数条目大多是不同的。
:::
:::

::: {.fragment .fade-up}
极端情形，“答案是否唯一？”：96% 一致，κ = 0.00。
:::
:::

::: {.slide title="五个阶段，各有自己的测量（Five Stages, Each with Its Own Measurement）"}
[流水线]{.kicker}

| 阶段 | 决定 | 由什么测量 |
|---|---|---|
| 查询 | 问题或改写 | 其后的阶段 |
| 检索 | BM25 + 稠密，融合 | Recall@$k$ |
| 重排序 | 顶部候选的次序 | Recall@$k$ |
| 组装 | 块、次序、词元预算 | 覆盖 `cov@T` |
| 生成 | 带引用的答案或弃答 | 准确率、忠实性、引用 |

::: {.d2l-note}
`cov@T`：按排名次序填到 $T$ 个词元的上下文，是否持有一个金标准片段的一半？相等的文本，不是相等的块数。
:::
:::

::: {.slide title="一个固定提示；每一处阶段改动只改变上下文或查询（One Fixed Prompt; Every Stage Change Alters Only the Context or the Query）"}
[有依据的生成]{.kicker}

> **系统：** 只用编号段落回答关于 *Dive into Deep Learning* 的问题；每条陈述之后引用，例如 [2]；否则恰好回复：*I cannot answer this from the provided passages.*
>
> **用户：** 段落：[1] 标题路径，文本 ... 问题：... 至多用四句作答。

- Qwen3.5-9B：思考关闭，贪心，bf16，批量 8，左填充。
- 闭卷：同样，没有段落。
- 不可回答问题：包含弃答句的回复是正确的；任何其他回复是一个错误答案（字符串匹配，没有评判模型）。
:::

::: {.slide title="正确、忠实与得到支持是三个不同的裁决（Correct, Faithful and Supported Are Three Different Verdicts）"}
[评判模型决定什么]{.kicker}

| 答案 | 正确 | 忠实 | 得到支持 |
|---|---|---|---|
| 对，凭记忆，不是来自段落 | 是 | 否 | 否 |
| 重复一个不完整段落，并引用它 | 否 | 是 | 是 |
| 依据 [1]，只引用 [2] | 任一 | 是 | 否 |

- **正确：** 每一个关键事实，没有任何与参考矛盾的东西。
- **忠实：** 每一条陈述都得到上下文里段落的支持。
- **得到支持：** 被引用的段落本身就足够。

::: {.d2l-note}
准确率依赖*正确*；另外两个说明读者能否对照其来源核对答案。
:::
:::

::: {.slide title="在 Qwen3-4B 的答案上评判模型是第三个标注者；在我们的答案上 κ 几乎说明不了什么（On Qwen3-4B's Answers the Judge Is a Third Labeler; on Ours κ Says Little）"}
[一个先核对过的评判模型]{.kicker}

Qwen3.8-27B，思考开启，4 比特权重，每块 24 GB GPU 一份；答案由两个前沿模型标注。`correct` 上的 κ：

| | Qwen3-4B 答案 | Qwen3.5-9B 答案（我们的） |
|---|---|---|
| 评判模型对照 Claude Opus 5.5 | 0.89 | −0.04 |
| 评判模型对照 Gemini 4 Argon | 0.77 | 0.52 |
| 两个标注者 | 0.81 | 0.47 |
| 评判模型对照他们的共识 | 0.91 [0.80, 1.00] | 0.00 [0.00, 1.00] |
| 与共识的一致 | 0.97 | 0.97 |
| 两个标注者都判错：评判模型放过 | 21 个中的 0 个 | 3 个中的 3 个 |

::: {.fragment .fade-up}
我们的十次里对九次：只有 3 个错误答案时，偶然解释几乎全部一致，因此 κ 没有信息。三个各自漏掉一个关键事实。
:::

::: {.d2l-note .warn}
在我们的答案上评判模型偏向宽松：准确率，若有偏向，偏高。标签由模型给出，不是由人。
:::
:::

::: {.slide title="没有段落时生成器发明；有段落时它找到 `is_train`（Without Passages the Generator Invents; with Them It Finds `is_train`）"}
[一个答案]{.kicker}

**问题：** 书里旧的 `load_array` 如何决定其 `DataLoader` 是否打乱？**参考：** 它传递 `shuffle=is_train`。

| 上下文 | 答案，节略 | 评判模型 |
|---|---|---|
| 无 | “relies on the `shuffle` argument passed to the `DataLoader` constructor” | 错 |
| 五个块，正确的那个第一 | “passes this `is_train` value directly to the `DataLoader` constructor as the `shuffle` parameter ... [1]” | 正确、忠实、得到支持 |

::: {.d2l-note}
检索把一个看似合理的发明变成书的答案，并且答案引用它从中而来的段落。
:::
:::

::: {.slide title="核对：同样的 240 个提示在其他批次里。多少答案改变？（Check: The Same 240 Prompts in Other Batches. How Many Answers Change?）"}
[核对]{.kicker}

`base-repeat`：同一模型，同一上下文，贪心解码；只有每批 8 个里的邻居不同。

::: {.fragment .fade-up}
- 240 个上下文里 0 个不同；240 个答案里 95 个不同。
- 准确率：$-0.017$，区间 [$-0.04$，+0.01]：在噪声之内。
- bf16：另一种填充改变求和的次序；logit 移动几个舍入步并翻转近乎平局。
- 评判模型的服务器也成批：54 个答案里 5 个改变了裁决。
:::

::: {.d2l-note .rule}
贪心解码只对固定的批量、精度和核是确定的。以同样方式成批，或者把重新成批计为噪声。
:::
:::

::: {.slide title="检索把准确率从 0.32 抬到 0.91；神谕没有加上可测的东西（Retrieval Lifts Accuracy from 0.32 to 0.91; an Oracle Adds Nothing Measurable）"}
[下限、基线、上限]{.kicker}

| 240 个 `dev` 问题 | 闭卷 | 基线 | 神谕 |
|---|---|---|---|
| 准确率 | 0.32 | 0.91 | 0.93 |
| 引用精确率 | | 0.72 | 1.00（按构造） |
| 弃答，不可回答 | 20 个中的 10 个 | 20 个中的 19 个 | 20 个中的 18 个 |

- 基线 − 闭卷：+0.60 [+0.53, +0.66]；本书特有：0.15 → 0.91。
- 神谕 − 基线，全部问题：+0.01 [$-0.03$, +0.06]。检索已经没有空间显示增益。
:::

::: {.slide title="核对：220 次里 213 次命中。完美检索器能加上什么？（Check: 213 of 220 Hits. What Can a Perfect Retriever Add?）"}
[核对]{.kicker}

可回答问题上的准确率：
$$\textrm{accuracy} = h\, a_1 + (1 - h)\, a_0$$

$h = 213/220$：上下文持有一个相关块（一次*命中*）的可回答问题份额；命中上准确率 $a_1 = 0.93$，七次未命中上 $a_0 = 0.29$。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 若 $a_1$ 不动，$(1 - h)(a_1 - a_0) \approx 0.032 \times 0.64 \approx 0.02$。神谕测得 +0.02 [$-0.03$, +0.07]，如所预测。20 个错误里有 15 个在上下文里有相关段落。
:::
:::
:::

::: {.slide title="收束（Recap）"}
[收束]{.kicker}

- 240 个带金标准片段的 `dev` 问题，由模型做成并核对。
- 五个阶段，各有自己的测量；`cov@T` 比较分块方式。
- `load_array`：没有段落时发明一个 `shuffle` 参数，有段落时找到 `is_train`。
- 评判模型对照每个标注者，在 Qwen3-4B 的答案上：κ 0.89 和 0.77；标注者彼此：0.81。在我们的答案上，3 个错误答案：κ 没有信息。
- 重新成批在 bf16 下改变了 40% 的答案；准确率在噪声之内移动。
- 闭卷 0.32，基线 0.91，神谕 0.93：生成器限制准确率。
:::

::: {.slide title="下一节：哪一阶段丢掉了每个错误答案？（Next: Which Stage Lost Each Wrong Answer?）"}
[下一节]{.kicker}

基线留下 21 个错误的 `dev` 答案，20 个可回答的里有 15 个在上下文里有相关段落。下一节一次改变一个阶段，按阶段给失败分类，并测试一个事先选定的修复。
:::
