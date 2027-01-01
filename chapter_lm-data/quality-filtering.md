# 质量过滤（Quality Filtering）
:label:`sec_lm_quality_filtering`

上一节把一份 Common Crawl 归档（archive）文件的四分之一变成了
3,288 份英语文档（document），并以一个谜题收尾：其中大约十分之七
不在 FineWeb 里，尽管 FineWeb 是从同一份文件构建的。有什么东西
判定它们不值得保留。凡是翻过一次爬取（crawl）的人，都不必
再被说服这种判断是必要的。手册和新闻
报道旁边，坐着产品目录、链接列表、为
搜索引擎写的关键词页、经过把词语换成同义词的程序处理过的文章，
以及爱情咒语广告。在所有这些之上训练的模型（model），会把它们全部
学进去。

两类过滤器（filter）做出这一判断。较老的一类是一组规则，
由读过许多坏页面的人写下：词太少、
重复行太多、以句号结尾的行太少。较新的一类是
分类器（classifier）。一个大型语言模型（language model）读一份几十万
页的样本，并按书面评分细则（rubric）给每一页打分，一个小模型学会
预测该得分（score），预测上的阈值（threshold）则为数十亿
页——大型模型永远不会读到的那些——做出决定。FineWeb-Edu
:cite:`Penedo.Kydlicek.BenAllal.ea.2024` 就是这样建成的，其评分细则
询问一页对学校教学有多有用。同一时期的其他开放
语料（corpus）也用廉价分类器做选择，尽管并不
总是在大型模型的得分上训练：DCLM 的分类器学会把
指令数据（instruction data）与随机网页区分开，Nemotron-CC 则组合若干个。

两类过滤器都去掉网页的大部分，并且都应用某人写下的
质量（quality）定义。规则用表面统计量来定义它。
分类器从评分细则、以及应用该
评分细则的模型那里继承它，包括那个模型的口味。下面印出的两页展示两种
定义都在工作。一页广告“死亡咒语”，并通过我们
实现的每一条规则。另一页是一家软件公司招聘工程师的指南，平实
而有信息量，我们的分类器却把它去掉。面对第二页，
自然的本能是调整阈值。更好的问题是：
过滤器所说的质量是什么意思，以及它去掉了谁的页面。

本节构建两类过滤器，在 Qwen3.8-27B 写下的标签（label）上训练一个分类器，选择其阈值，并按
国家、站点种类和语言审计（audit）它去掉了什么。它在审计所指的地方结束：过滤器
保留其标注员（annotator）喜欢的东西，而只有
:numref:`sec_lm_data_mixtures` 所设置的那种训练（training）运行，才能说那是否是模型
所需要的。

```{.python .input #quality-filtering-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #quality-filtering-extras}
%%tab pytorch
import collections
import concurrent.futures
import gzip
import hashlib
import io
import json
import multiprocessing
import os
import pathlib
import re
import textwrap
import time
import zlib
import pandas as pd
import transformers
from sentence_transformers import SentenceTransformer
```

本笔记本（notebook）计算的大部分内容都很便宜：规则在八个 CPU
进程上运行，一个 0.6B 参数（parameter）的模型给困惑度（perplexity）打分，一个嵌入器（embedder）编码
爬取文档，线性分类器（linear classifier）在数秒内训练完毕，因此一次构建在一块 GPU 上只需
几分钟。有两步很昂贵，构建从已登记文件读取它们的
结果：用 Qwen3.8-27B 给 22,000 份文档打标签
在四块 GPU 上大约花了一小时，而对 200 份被去掉文档的审阅又多花了几
分钟。已标注文档和审计流（audit stream）的向量
也已登记，连同已发布 FineWeb-Edu 分类器的得分。
没有 GPU 时，笔记本读取每一项已登记结果，并且只在一个小样本上给
困惑度打分。把 `D2L_RERUN` 设为 `ARTIFACTS` 中的名字，会在
新名字下再生成那些文件，最后一个单元把本次运行算出的任何结果与
已登记结果比较。

```{.python .input #quality-filtering-config}
%%tab pytorch
def say(*args, sep=' '):
    """print, each line wrapped to the page's 100 columns."""
    print('\n'.join(l if len(l) <= 100 else textwrap.fill(
        l, 100, subsequent_indent='    ', break_long_words=False,
        break_on_hyphens=False) for l in sep.join(map(str, args)).split('\n')))


LABELLER = d2l.EDU_LABELLER_LOCAL['model']  # the rubric's scores (vLLM)
EMBEDDER = 'Qwen/Qwen3-Embedding-0.6B'
PPL_MODEL = 'Qwen/Qwen3-0.6B-Base'   # the perplexity filter's reference
RELEASED = 'HuggingFaceFW/fineweb-edu-classifier'
MAX_LEN = 512             # tokens of a document that every model reads
THRESH_LABEL = 3          # "educational": a score of 3 or more
SCORE_PREFIX = 'Educational score: '  # the labeller's own spacing (pilot)
EXTRA_SPACE = True  # also count a second space before the digit
LABEL_CONCURRENCY = 1  # requests in flight per labeller server: see below
JUDGE_MAX_TOKENS = 12_000  # the review's reasoning judge: no thinking cap
GPU = torch.cuda.is_available()
SMALL = not GPU  # the CPU path: registered labels, vectors and scores
DTYPE = torch.bfloat16 if GPU else torch.float32
ARTIFACTS = {  # name: (registered key, file a regeneration writes)
    'edu-label-pilot': ('lm-edu-annot-22k-v1', 'edu-label-pilot.parquet'),
    'edu-label-0': ('lm-edu-annot-22k-v1', 'edu-label-0.parquet'),
    'edu-label-1': ('lm-edu-annot-22k-v1', 'edu-label-1.parquet'),
    'quality-emb': ('lm-data-emb-qwen3emb-v1', 'lm-data-emb-qwen3emb-v1.npz'),
    'quality-results': ('lm-data-quality-results-v1',
                        'lm-data-quality-results-v1.json'),
    'quality-flags': ('lm-c1-docs-v1', 'lm-c1-docs-v1.jsonl.gz'),
    'removal-labels': ('lm-data-removal-labels-v1',
                       'lm-data-removal-labels-v1.jsonl')}
RERUN = d2l.lm_rerun(ARTIFACTS)
GPU_NAMES = {'edu-label-pilot', 'edu-label-0', 'edu-label-1', 'quality-emb',
             'removal-labels'}
assert GPU or not RERUN & GPU_NAMES, 'these regenerations need a GPU'
RERUN_DIR = os.path.join('..', 'data', 'lm', 'rerun')
R = {}  # what this run measures; written or compared in the last cell
pins = {m: d2l.HF_REVISIONS.get(m) or d2l.HF_ENCODER_REVISIONS.get(m)
        for m in (EMBEDDER, PPL_MODEL)}
pins[LABELLER] = d2l.EDU_LABELLER_LOCAL['revision']
pins[RELEASED] = d2l.LM_DATA_SOURCES['fineweb-edu-classifier'][2]
print(f'GPU={GPU}, SMALL={SMALL}, regenerating: '
      f'{", ".join(sorted(RERUN)) or "none"}')
for m, rev in pins.items():
    print(f'  {m}@{rev[:8]}')
```

注册表（registry）增加七个文件。22,000 份已标注文档和审计
流是 FineWeb 文本，其 ODC-By 许可允许我们在署名后托管，
而每一个打印其文本的单元也打印署名。没有任何从我们自己的爬取文本派生的东西被托管。爬取
文档的标志持有 id、原因码（reason code）和得分；它们的向量由我们
不得再分发的文本算出，缓存在算出它们的机器上；审阅
文件持有文档 id 和评判者（judge）的一句理由。

<!-- Registrations: the audit stream (2026-11-20) and the six artifacts of the 2026-11-21 regeneration (four RTX 4090s, vLLM 0.33.0, RedHatAI/Qwen3.8-27B-INT4 at 71dface3); a new regeneration writes new versions (-v2) and never overwrites these. -->

```{.python .input #quality-filtering-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-data-audit-stream-v1'] = (  # FineWeb text, ODC-By: the
    # audit stream, six FineWeb-2 slices, same-host documents (20.3);
    # tools/build_lm_data_sources.py audit-stream
    d2l.LM_DATA_URL + 'lm-data-audit-stream-v1.parquet',
    '231fc997824464048a579b133d235f6103dbf957')
d2l.DATA_HUB['lm-edu-annot-22k-v1'] = (  # FineWeb text, ODC-By: 22,000
    # documents with Llama-3-70B's and Qwen3.8-27B's scores (20.2)
    d2l.LM_DATA_URL + 'lm-edu-annot-22k-v1.parquet',
    '4a1c7d61d13569c381eacf0421c9be071c06b201')
d2l.DATA_HUB['lm-data-emb-qwen3emb-v1'] = (  # embeddings and released
    # classifier scores of the annotations and the stream (20.2)
    d2l.LM_DATA_URL + 'lm-data-emb-qwen3emb-v1.npz',
    'dbd67d20099a04c590c1cfaaa7f19a9ea2256550')
d2l.DATA_HUB['lm-data-quality-results-v1'] = (  # 20.2's numbers
    d2l.LM_DATA_URL + 'lm-data-quality-results-v1.json',
    'e7bb769dcf59c793d5a45b586fa4fcd7c798bef2')
d2l.DATA_HUB['lm-quality-head-v1'] = (  # the regression head (20.2)
    d2l.LM_DATA_URL + 'lm-quality-head-v1.npz',
    '4f646fc8adb2503267b2904ecdff2521604e06fd')
d2l.DATA_HUB['lm-c1-docs-v1'] = (  # c0 ids with rule codes and edu_score,
    # no text (20.2)
    d2l.LM_DATA_URL + 'lm-c1-docs-v1.jsonl.gz',
    'd820ecb7bebfbcc9ca5e88e4e7f9edca8a4432de')
d2l.DATA_HUB['lm-data-removal-labels-v1'] = (  # Qwen3.8-27B's keep or drop
    # on 200 removed stream documents, ids and rationales (20.2)
    d2l.LM_DATA_URL + 'lm-data-removal-labels-v1.jsonl',
    '5d9dcdb686c6747538cbd512f2e1dfb881805f1c')

QUALITY_KEYS = ('lm-edu-annot-22k-v1', 'lm-data-audit-stream-v1',
                'lm-data-emb-qwen3emb-v1', 'lm-quality-head-v1',
                'lm-c1-docs-v1', 'lm-data-quality-results-v1',
                'lm-data-removal-labels-v1')
say('registered:', ', '.join(k for k in QUALITY_KEYS if k in d2l.DATA_HUB)
    or 'none', '| pending:', ', '.join(
        k for k in QUALITY_KEYS if k not in d2l.DATA_HUB) or 'none')
```

第一个单元从两个数据集（dataset）的行数算出这份转储（dump）中 FineWeb-Edu 保留多少，并打印那两页。两页都来自审计
流——下面引入的 FineWeb 输出的一份样本——并且都由
规则选出，而不是由我们选出。第一页是在通过每一条规则且至少有 1,500
个字符的页面中，我们分类器得分最低的那一页。第二页是在我们
分类器去掉、而本节末尾的审阅会保留的页面中，得分最低的那一页。

```{.python .input #quality-filtering-opening}
%%tab pytorch
ATTRIBUTION = ('Text: FineWeb, HuggingFaceFW/fineweb, CC-MAIN-2025-05 '
               '(ODC-By 1.0)')
kept, total = 19_287_119, 265_662_695  # the two dataset cards' row counts
print(f'FineWeb-Edu keeps {kept:,} of FineWeb\'s {total:,} documents of '
      f'CC-MAIN-2025-05: {kept / total:.2%}')
STREAM = pd.read_parquet(d2l.lm_artifact('lm-data-audit-stream-v1'))
S = STREAM[STREAM.role == 'stream'].reset_index(drop=True)
REG = d2l.lm_registered('lm-data-quality-results-v1')
REG = None if REG is None else json.load(open(REG))
if REG is None:
    print('the two excerpts are chosen by rules later in this notebook; '
          'they appear once its results are registered')
else:
    by_id = S.set_index('id').text
    phone = re.compile(r'\+?\d[\d ()./-]{7,}\d')  # spam prints numbers
    for title, key in (
            ('passes every rule, at least 1,500 characters, lowest score '
             'of our classifier', 'low_score_id'),
            ('removed by our classifier, labelled "keep" in the review, '
             'lowest score', 'kept_label_id')):
        doc = REG['opening'].get(key)
        if doc is None:
            continue
        say(f'\n{title} ({doc}):')
        text = phone.sub(lambda m: '<PHONE>' if sum(map(str.isdigit, m[0]))
                         >= 9 else m[0], d2l.scrub_pii(by_id[doc][:600])[0])
        print(textwrap.fill(text.replace('\n', ' ') + ' …',
                            100, initial_indent='  ',
                            subsequent_indent='  '))
    print('\n' + ATTRIBUTION)
```

FineWeb-Edu 大约每十四份 FineWeb 文档保留一份。第一页说明
单靠规则为什么做不成这一刀。它很长，句子以句号
结尾，使用足够多的常见英语词，并且不重复任何一行，因此它通过
每一条规则；只有读者——人或模型——才会注意到它在卖咒语，
并把一个电话号码印了两次（此处已遮盖）。第二页展示相反的
失败。它以一个面试平台的推销开场，随后变成
一份招聘软件工程师的指南，连贯，并对合适的读者有用。一份要求
用来教小学生的材料的评分细则几乎不给它任何分数，而学会了该评分细则的分类器把它去掉。把
这两页记在心里。下面的一切，都是在数十亿的规模上，在这类页面之间做决定的一种方式。

## 没有标签的过滤器（Filters Without Labels）
:label:`subsec_lm_quality_rules`

最老的过滤器完全不需要带标签的数据。要么人们写下坏页面
看起来是什么样，要么一个干净文本的语言模型说出一页有多令人惊讶。

### 启发式规则（Heuristic Rules）

规则最先出现，因为它们几乎不花代价，并且说明自己为何触发。
DeepMind 的 Gopher 模型是在由其中两族过滤过的文本上训练的
:cite:`rae2021scaling`。*质量*规则约束一份文档的简单统计量：
词数在 50 到 100,000 之间，平均词长在 3 到 10
个字符之间，`#` 符号和省略号很少，至多 90% 的行以
项目符号开头、至多 30% 以省略号结尾，至少 80% 的词
含有一个字母，并且至少出现八个常见英语词中的两个，例如
*the*、*of* 和 *with*。*重复*规则抓住把同一件事说许多次的页面：
重复的行和段落，以及落在最频繁的 2、3、4 元语法（n-gram）内部、或落在出现
不止一次的 5 到 10 元语法内部的字符过多。C4 :cite:`raffel2020exploring` 增加了一条关于句子的规则：
一旦把短行、JavaScript 警告和 cookie 通知搁到一边，一份
文档至少需要五个句子，并且它的任何一行都不得包含
“lorem ipsum”或花括号。

FineWeb :cite:`Penedo.Kydlicek.BenAllal.ea.2024` 保留了这两族，并增加了
自己的规则，这些规则是靠在每个候选过滤器的输出上训练小模型选定的：以句末标点结尾的行太少、
不足 30 个字符的行太多、重复行中的字符太多，以及
每个词的换行太多。其论文报告，前三条合在一起去掉
大约 22% 的词元（token），并且它丢掉了 C4 那条去掉每一行
没有句末标点的规则，那一条单独就去掉了大约 30%。我们的阈值
是 datatrove 的，即产出该语料的代码，
:numref:`tab_lm_quality_rules` 列出十五条规则及其原因码。

:启发式规则，按 `heuristic_filters` 应用它们的顺序。阈值是 datatrove 0.10.1 的，即 FineWeb 所运行的代码。
:label:`tab_lm_quality_rules`

| 族 | 来源 | 原因码 | 它抓住什么 |
|:--|:--|:--|:--|
| Gopher 重复 | Rae 等人（2021），表 A1 | `gopher_dup_text`、`gopher_top_ngram`、`gopher_dup_ngram` | 重复的行和段落；被一个短语或被重复的 5 到 10 元语法主导的文本 |
| Gopher 质量 | Rae 等人（2021） | `gopher_words`、`gopher_word_len`、`gopher_symbols`、`gopher_bullets`、`gopher_ellipsis`、`gopher_alpha`、`gopher_stop_words` | 碎片和文字墙、关键词列表、数字表、话题标签云、没有英语功能词的文本 |
| C4 | Raffel 等人（2020），按 FineWeb 所运行的方式 | `c4_quality` | 少于五个句子、占位文本、代码 |
| FineWeb | Penedo 等人（2024） | `fw_line_punct`、`fw_short_lines`、`fw_dup_chars`、`fw_list_ratio` | 菜单、链接列表、导航、重复行 |

每条规则都有一个稳定的原因码，`heuristic_filters` 按此
顺序返回每一条触发规则的码；空列表保留该文档。
去掉文档的阶段把每一份记到第一条触发的规则上，
即 :numref:`sec_lm_crawl` 的记账规则，这样清单（manifest）可以说出每条规则去掉了多少
文档，而各单元仍能计数每一条
触发过的规则。

```{.python .input #quality-filtering-rules-def}
%%tab pytorch
#@save
GOPHER_CFG = {  # reason code: thresholds, in the order FineWeb applies them
    # Gopher repetition (Rae et al., 2021, Table A1)
    'gopher_dup_text': dict(para=0.3, para_chars=0.2, line=0.3,
                            line_chars=0.2),
    'gopher_top_ngram': dict(top={2: 0.2, 3: 0.18, 4: 0.16}),
    'gopher_dup_ngram': dict(dup={5: 0.15, 6: 0.14, 7: 0.13, 8: 0.12,
                                  9: 0.11, 10: 0.10}),
    # Gopher quality
    'gopher_words': dict(min=50, max=100_000),  # words with a letter or digit
    'gopher_word_len': dict(min=3, max=10),     # their mean length
    'gopher_symbols': dict(max=0.1),     # '#' or ellipses per token
    'gopher_bullets': dict(max=0.9),     # lines starting with a bullet
    'gopher_ellipsis': dict(max=0.3),    # lines ending with an ellipsis
    'gopher_alpha': dict(min=0.8),       # tokens with a letter
    'gopher_stop_words': dict(min=2, words=('the', 'be', 'to', 'of', 'and',
                                            'that', 'have', 'with')),
    # C4 (Raffel et al., 2020) as FineWeb ran it: no line-punctuation rule
    'c4_quality': dict(min_sentences=5, min_line_words=3, max_word_len=1000),
    # FineWeb's own rules (Penedo et al., 2024; datatrove 0.10.1 values)
    'fw_line_punct': dict(min=0.12),     # lines ending in . ! ? (and CJK)
    'fw_short_lines': dict(max=0.67, chars=30),
    'fw_dup_chars': dict(max=0.01),      # characters in repeated lines
    'fw_list_ratio': dict(max=0.3)}      # newlines per token

#@save
def heuristic_filters(text, cfg=None):
    """The reason codes of the rules in cfg (default GOPHER_CFG) that fire
    on text, in cfg's order; an empty list keeps the document. Thresholds
    and their direction follow datatrove's filters; words are word and
    punctuation tokens (d2l._rule_words), so an unspaced script has few,
    very long words."""
    cfg = d2l.GOPHER_CFG if cfg is None else cfg
    words = d2l._rule_words(text)
    alnum = [w for w in words if not d2l._rule_is_symbol(w)]
    n_tok, n_chr = max(len(words), 1), max(len(text), 1)
    all_lines = text.splitlines() or ['']
    lines = [l for l in text.split('\n') if l.strip()] or ['']
    paras = re.split(r'\n{2,}', text.strip())
    breaks = re.split(r'\n+', text)
    stops = lambda c: len(set(words) & set(c['words']))
    checks = {
        'gopher_dup_text': lambda c: (
            d2l._rule_dups(paras)[0] / len(paras) > c['para'] or
            d2l._rule_dups(paras)[1] / n_chr > c['para_chars'] or
            d2l._rule_dups(breaks)[0] / len(breaks) > c['line'] or
            d2l._rule_dups(breaks)[1] / n_chr > c['line_chars']),
        'gopher_top_ngram': lambda c: any(
            d2l._rule_top_ngram(words, n) / n_chr > f
            for n, f in c['top'].items()),
        'gopher_dup_ngram': lambda c: any(
            d2l._rule_dup_ngram(words, n) / n_chr > f
            for n, f in c['dup'].items()),
        'gopher_words': lambda c: not c['min'] <= len(alnum) <= c['max'],
        'gopher_word_len': lambda c: bool(alnum) and not (
            c['min'] <= np.mean([len(w) for w in alnum]) <= c['max']),
        'gopher_symbols': lambda c: max(
            text.count('#'), text.count('...') + text.count('…')
        ) / n_tok > c['max'],
        'gopher_bullets': lambda c: np.mean([
            l.lstrip().startswith(('•', '-')) for l in all_lines]) > c['max'],
        'gopher_ellipsis': lambda c: np.mean([
            l.rstrip().endswith(('...', '…')) for l in all_lines]) > c['max'],
        'gopher_alpha': lambda c: np.mean([
            any(ch.isalpha() for ch in w) for w in words or ['']]) < c['min'],
        'gopher_stop_words': lambda c: stops(c) < c['min'],
        'c4_quality': lambda c: d2l._rule_c4(text, c),
        'fw_line_punct': lambda c: np.mean([
            l.endswith(d2l._TERMINAL_PUNCT) for l in lines]) < c['min'],
        'fw_short_lines': lambda c: np.mean([
            len(l) <= c['chars'] for l in lines]) > c['max'],
        'fw_dup_chars': lambda c: d2l._rule_dups(lines)[1] / max(
            len(text.replace('\n', '')), 1) > c['max'],
        'fw_list_ratio': lambda c: text.count('\n') / n_tok > c['max']}
    return [code for code, c in cfg.items() if checks[code](c)]
```

每条规则都配有一个固定样例（fixture），一份简短的手写文档，它触发那条
规则而不触发其他规则。一段关于河谷的平实段落什么也不触发，
每个固定样例把它改得刚好足以打破一条规则：一个句子重复
四次、每个句子变成项目符号、插入一串年份数字。
漂移的阈值，或与旧规则重叠的新规则，
会立刻让这张表失败。

```{.python .input #quality-filtering-rules-fixtures}
%%tab pytorch
#@save
_FIXTURE_BASE = (  # a plain paragraph that every rule keeps
    'The river rises in the hills to the north and flows south through '
    'the valley for about forty kilometres.\nFarmers along its banks have '
    'used the water to irrigate their fields of wheat and barley for '
    'centuries.\nIn spring the snow melts and the river floods the low '
    'meadows, which is why the old villages stand on higher ground.\nToday '
    'a small dam near the town holds back some of that water, and the lake '
    'behind it is popular with anglers and families with children.\nThe '
    'local museum has a fine exhibition that explains how the valley '
    'changed over the last two hundred years.')

#@save
QUALITY_FIXTURES = {  # reason code: a document that fires exactly that code
    'keep': _FIXTURE_BASE,
    'gopher_dup_text': '\n\n*\n\n'.join(_FIXTURE_BASE.split('\n')),
    'gopher_top_ngram': _FIXTURE_BASE.replace(
        'about forty kilometres.', 'about forty kilometres. ' +
        'cheap flights cheap flights cheap flights cheap flights '
        'cheap flights to the coast.'),
    'gopher_dup_ngram': _FIXTURE_BASE.replace(
        'centuries.', 'centuries. ' + ' '.join(
            ['Each autumn they store the grain in wooden barns near the '
             'mill.'] * 4)),
    'gopher_words': (
        'Rain fell on the hills overnight.\nThe river rose by morning.\n'
        'Farmers moved their sheep uphill.\nSchools stayed open as usual.\nBy '
        'noon the water began to drop.'),
    'gopher_word_len': (
        'Telecommunications infrastructure modernization necessitates '
        'comprehensive interdisciplinary collaboration.\nInternationalization '
        'requirements complicate straightforward implementation strategies '
        'considerably.\nSophisticated electromechanical instrumentation '
        'guarantees extraordinarily reproducible measurements.\nUnprecedented '
        'computational capabilities revolutionized pharmaceutical development '
        'methodologies.\nEnvironmental sustainability considerations '
        'increasingly influence architectural decisionmaking.\nParliamentary '
        'representatives overwhelmingly supported comprehensive '
        'transportation legislation.\nMicroelectronics manufacturers '
        'anticipate extraordinary semiconductor shortages throughout '
        'Southeast Asia.\nThe '
        'characteristically understated documentation and the '
        'multidisciplinary acknowledgements impressed reviewers.'),
    'gopher_symbols': _FIXTURE_BASE.replace(
        'centuries.', 'centuries. ' + ' '.join(
            '#' + t for t in ('farm wheat barley water valley river spring '
                              'snow flood dam lake museum anglers families '
                              'meadows villages hills history fishing').split()
        ) + '.'),
    'gopher_bullets': '\n'.join(
        '- ' + s.strip() + '.' for s in _FIXTURE_BASE.split('.') if s.strip()),
    'gopher_ellipsis': _FIXTURE_BASE.replace('.\n', ' and more...\n'),
    'gopher_alpha': _FIXTURE_BASE.replace(
        'centuries.', 'centuries. Yearly yields were ' +
        ' '.join(str(v) for v in range(1903, 1990, 2)) + '.'),
    'gopher_stop_words': (
        'Fresh bread comes out from our ovens every morning at six.\nOur '
        'bakers use stone mills for whole grain rye flour.\nCustomers love '
        'almond croissants filled from pastry cream made in house.\nWe bake '
        'wedding cakes for small or large parties on request.\nGluten free '
        'loaves are available on Fridays at both shops.\nGift vouchers make '
        'great presents for friends who enjoy good food.\nPlease ask staff '
        'about seasonal specials before you order online.'),
    'c4_quality': _FIXTURE_BASE.replace(
        'centuries.', 'centuries. Lorem ipsum dolor sit amet, consectetur.'),
    'fw_line_punct': _FIXTURE_BASE.replace('.\n', '\n').replace(
        'years.', 'years'),
    'fw_short_lines': (
        'The river rises in the hills\nto the north and flows south\nthrough '
        'the valley for about\nforty kilometres.\nFarmers along its banks '
        'have\nused the water to irrigate\ntheir fields of wheat and\nbarley '
        'for centuries.\nIn spring the snow melts and\nthe river floods the '
        'low\nmeadows, which is why the\nold villages stand on higher\n'
        'ground.\nToday a small dam near the\ntown holds back some of that\n'
        'water, and the lake behind\nit is popular with anglers\nand '
        'families with children.\nThe local museum has a fine\nexhibition '
        'that explains how\nthe valley changed over the\nlast two hundred '
        'years.'),
    'fw_dup_chars': _FIXTURE_BASE + '\nRead more about the valley.\n'
                    'Read more about the valley.',
    'fw_list_ratio': (
        'Blacksmiths tapestries fishermen\nOld town\nCathedrals architects '
        'musicians\nWaterfalls farmhouses sculptors\nNew bridge\nCarpenters '
        'woodcarvers gardeners\nStorytellers travellers lanterns.\nQuiet '
        'lanes\nMonasteries shepherdess chestnuts\nInnkeepers fishermen '
        'surveyors\nRiver mills\nTapestries musicians engineers\nArchitects '
        'sculptors vineyards\nStone walls\nFarmhouses gardeners orchards.\n'
        'Woodcarvers lanterns pilgrims\nOver the hills and\nTravellers '
        'chestnuts blacksmiths\nShepherdess surveyors cathedrals\nGreen '
        'fields\nFishermen engineers waterfalls\nMusicians vineyards '
        'carpenters.\nBright mornings\nSculptors orchards storytellers\n'
        'Gardeners pilgrims monasteries\nCold winters\nLanterns blacksmiths '
        'innkeepers\nChestnuts cathedrals tapestries\nLong summers\nSurveyors '
        'waterfalls architects.')}

rows = []
for code, text in d2l.QUALITY_FIXTURES.items():
    fired = d2l.heuristic_filters(text)
    rows.append(dict(fixture=code, fired=', '.join(fired) or '(keep)',
                     ok=fired == ([] if code == 'keep' else [code])))
print(pd.DataFrame(rows).to_string(index=False))
assert all(r['ok'] for r in rows), 'a fixture fires another rule'
assert set(d2l.QUALITY_FIXTURES) - {'keep'} == set(d2l.GOPHER_CFG)
```

我们的规则是一次重新实现，而 FineWeb 实际运行的代码是
datatrove 的。一张用 datatrove 0.10.1 在其自己的环境中算过一次的表，
在我们爬取文档中的 2,000 份上比较两者，分别针对每一族
过滤器，以及按 FineWeb 所运行的整条序列。

```{.python .input #quality-filtering-rules-parity}
%%tab pytorch
PARITY_FILE = os.path.join('..', 'data', 'lm', 'datatrove-parity-v1.json')
if 'quality-results' in RERUN:  # computed once by the sources builder
    assert os.path.exists(PARITY_FILE), (
        f'{PARITY_FILE} is missing: run tools/build_lm_data_sources.py '
        'before regenerating quality-results')
    PARITY = json.load(open(PARITY_FILE))
else:
    PARITY = REG.get('parity') if REG else None
R['parity'] = PARITY
if PARITY is None:  # results registered before the table existed
    print('datatrove parity table pending (tools/build_lm_data_sources.py '
          f'writes {PARITY_FILE})')
else:
    say(f'{PARITY["n_docs"]:,} c0 documents, datatrove '
        f'{PARITY["datatrove_version"]}; per filter, the share of '
        'documents on which both implementations decide alike:')
    print(pd.DataFrame(PARITY['filters']).to_string(index=False))
    for reason, count in PARITY['disagreements'].items():
        print(f'  {count:4d}  {reason}')
```

对重复、C4 和 FineWeb 各族，两种实现在超过 99% 的文档上做出相同决定，
对 Gopher
质量规则以及整条序列，则大约在 96% 上相同。分歧有平常的
原因。最大的一处——datatrove 因字母词太少而去掉、而我们保留的 58 份文档——来自分词器（tokenizer）：datatrove 和我们的
正则表达式把文本切成词的方式不同，因此靠近
80% 阈值的文档可能落在任一侧。C4 的 11 份来自句子切分，
datatrove 用 NLTK 的句子切分器做这件事，而我们在句号
后跟空格处切开。在序列中，27 份文档未通过我们的行标点
规则却通过了 datatrove 的，因为 datatrove 的 C4 过滤器在
FineWeb 的规则看到文本之前就删掉了一些行，并且因为 datatrove 接受多得多的
字符作为句末标点。我们保留自己的实现，它短到
足以阅读，而这张表记录它在何处偏离 FineWeb 的实现。

现在把规则用到两份语料上。第一份是 c0，即
:numref:`sec_lm_crawl` 的爬取文档，还没有任何质量过滤器（quality filter）碰过它们。第二份是
*审计流*：同一份转储的 FineWeb 输出中的 20,000 份文档，取其某一个文件每隔
45 行的一行，不含我们归档文件的那些行。FineWeb 已经
对这些流应用过这些规则，因此一条仍在那里触发的规则
标出我们的实现与 FineWeb 的实现不一致的地方。该单元还
把规则应用到 FineWeb-2——FineWeb 的多语言后继——六种语言中每种 500 份文档上，
FineWeb-2 用适配该语言的规则过滤了每一种语言。

```{.python .input #quality-filtering-rules-run}
%%tab pytorch
def run_rules(texts):
    with concurrent.futures.ProcessPoolExecutor(
            min(8, os.cpu_count()),
            mp_context=multiprocessing.get_context('spawn')) as ex:
        return list(ex.map(d2l.heuristic_filters, texts, chunksize=100))

t0 = time.time()
C0 = d2l.c0_documents()  # rebuilt from the pinned range (cached)
C0_CODES = dict(zip([d.id for d in C0], run_rules([d.text for d in C0])))
STREAM['codes'] = run_rules(STREAM.text.tolist())
S['codes'] = STREAM.codes[STREAM.role == 'stream'].to_list()
print(f'rules on {len(C0):,} c0 and {len(STREAM):,} stream documents: '
      f'{time.time() - t0:.0f} s')

def histogram(codes):
    first = collections.Counter(c[0] for c in codes if c)
    fired = collections.Counter(x for c in codes for x in c)
    return first, fired

rows = []
for name, codes in (('c0', list(C0_CODES.values())), ('stream', S.codes)):
    first, fired = histogram(codes)
    for code in d2l.GOPHER_CFG:
        rows.append(dict(corpus=name, code=code, first=first[code],
                         fired=fired[code]))
hist = pd.DataFrame(rows).pivot(index='code', columns='corpus',
                                values=['first', 'fired'])
hist = hist.reindex(list(d2l.GOPHER_CFG)).fillna(0).astype(int)
print(hist.to_string())
for name, codes in (('c0', list(C0_CODES.values())), ('stream', S.codes)):
    n_drop = sum(bool(c) for c in codes)
    print(f'{name}: {len(codes):,} in, {n_drop:,} removed '
          f'({n_drop / len(codes):.1%}), {len(codes) - n_drop:,} kept')
pairs = collections.Counter(
    (a, b) for c in C0_CODES.values() for i, a in enumerate(c)
    for b in c[i + 1:])
say('c0, rules that fire together most often:',
    '; '.join(f'{a} + {b} ({n:,})' for (a, b), n in pairs.most_common(3)))

FW2_LANGS = ('deu_Latn', 'swh_Latn', 'hin_Deva', 'cmn_Hani', 'jpn_Jpan',
             'tha_Thai')
rows = []
for lang in FW2_LANGS:
    codes = STREAM.codes[STREAM.role == f'fw2_{lang}']
    k, n = sum(bool(c) for c in codes), len(codes)
    lo, hi = d2l.wilson_ci(k, n)
    first = collections.Counter(c[0] for c in codes if c).most_common(1)
    other = sum(bool(set(c) - {'gopher_stop_words'}) for c in codes)
    rows.append(dict(language=lang, n=n, removed=k, rate=k / n, lo=lo,
                     hi=hi, top_rule=first[0][0] if first else '-',
                     rate_without_stop_words=other / n))
LANG_TABLE = pd.DataFrame(rows)
print('FineWeb-2 (each already filtered with its own language rules), '
      'under these English rules:')
print(LANG_TABLE.round(3).to_string(index=False))
R['rules'] = dict(hist=hist.reset_index().to_dict('list'),
                  c0_removed=sum(bool(c) for c in C0_CODES.values()),
                  stream_removed=int(S.codes.map(bool).sum()),
                  pairs=[[a, b, n] for (a, b), n in pairs.most_common(3)],
                  languages=LANG_TABLE.to_dict('records'))
```

在 c0 上，规则去掉 3,288 份文档中的 2,256 份，大约 69%；在流上它们
去掉 20,000 份中的 317 份，即 1.6%。列 `first` 说出每一次去掉
记到哪条规则上：重复文本以 571 份文档领先，随后是字母词太少
（403）和词太少（322）。列 `fired` 讲的是
另一个故事。行标点规则在 1,150 份文档上触发，重复字符规则在 937 份上触发，但两者在顺序中都来得晚，因此它们的
文档通常记到更早的规则上。最常一起触发的对——字母词与行标点、以及行标点与
短行——描述的是一类页面：一列没有句号的短行，
例如菜单、链接列表或产品表。因此清单的去掉
计数依赖于规则的顺序，而保留下来的文档集合
并不依赖。

在流上，FineWeb 的四条规则从不触发，这正是一次忠实的
重新实现应当给出的。确实触发的是基于词的 Gopher 规则
（字母词 108 次，词数 104），也就是一致性表发现差异的那些规则：流上那 1.6% 的大部分，是靠近
词数阈值、而两个分词器计数不同的文档。

六种语言展示英语规则在别处做什么。德语和斯瓦希里语
分别失去 96% 和 93% 的文档，几乎全部落在停用词（stop word）规则上，该规则
要求八个英语功能词中的两个；没有那条规则，它们会
失去 28% 和 16%。汉语、日语和泰语失去每一份文档。这些
文字不用空格分隔词，因此两个标点之间的一串字符算作一个“词”，一页只有很少的长词和许多
标点词元，词数规则或字母词规则在每一
页上触发。印地语确实在词之间放空格，也失去每一份文档，但
原因在我们的代码，而不在规则。我们的词模式使用 Python 的
`\w`，它不把天城文的元音符号算作词字符，
因此每个词碎成一两个字母的碎片，平均词
长落到 3 以下。datatrove 的分词器把符号与其
字母留在一起，因此印地语的 100% 度量的是我们的重新实现，而不是
FineWeb 所运行的规则。这些文档中的每一份都已经通过 FineWeb-2
针对其语言的自身过滤器。泰语上 100% 的去掉率度量的是
规则，而不是泰语网页。

### 困惑度过滤器（Perplexity Filters）
:label:`subsec_lm_quality_ppl`

另一种廉价过滤器把规则换成一个语言模型。CCNet
（Wenzek 等人，2020）在每种语言的维基百科上训练一个小型 n 元语法模型，
用它给每一个爬取到的段落打分，并把爬取切成
低、中、高困惑度的三份；低的那一份最像维基百科。这个想法很吸引人：干净文本的模型应当觉得干净文本
可预测。我们用一个已发布的小型解码器（decoder）Qwen3-0.6B-Base 作为
干净文本的模型来检验它。该单元计算每份文档在其前 512 个词元上的平均负
对数似然（negative log-likelihood, NLL）每词元，针对 3,000 份流
文档，并打印最可预测的十份和最不可预测的十份。

```{.python .input #quality-filtering-ppl}
%%tab pytorch
N_PPL = 60 if SMALL else 3000  # stream documents scored
model, tok = d2l.load_hf(PPL_MODEL, dtype=DTYPE)
dev = next(model.parameters()).device
sample = S.sample(n=N_PPL, random_state=0).reset_index(drop=True)
ids = tok(sample.text.tolist(), truncation=True, max_length=MAX_LEN,
          add_special_tokens=False)['input_ids']
nll, t0 = np.empty(len(ids)), time.time()
for b in d2l._edu_batches([len(r) for r in ids], 8, 8 * MAX_LEN):
    T = len(ids[b[0]])  # right padding: the mask hides the tail
    X = torch.tensor([ids[i] + [0] * (T - len(ids[i])) for i in b],
                     device=dev)
    mask = torch.tensor([[1] * len(ids[i]) + [0] * (T - len(ids[i]))
                         for i in b], device=dev)
    with torch.inference_mode():
        z = model(input_ids=X, attention_mask=mask).logits[:, :-1].float()
        ce = F.cross_entropy(z.transpose(1, 2), X[:, 1:], reduction='none')
        nll[b] = ((ce * mask[:, 1:]).sum(1) / mask[:, 1:].sum(1)).cpu()
print(f'{len(ids):,} documents in {time.time() - t0:.0f} s, {d2l.lm_peak()}')
del model
d2l.lm_free()
sample['nll'] = nll
q = np.quantile(nll, [0.05, 0.25, 0.5, 0.75, 0.95])
print('NLL per token (nats), 5/25/50/75/95th percentiles:',
      ' '.join(f'{v:.2f}' for v in q))
order = sample.sort_values('nll')
for title, part in (('lowest', order.head(10)), ('highest', order.tail(10))):
    print(f'\n10 {title}:')
    for _, r in part.iterrows():
        print(f'  {r.nll:5.2f}  {r.text[:80]!r}')
print('\n' + ATTRIBUTION)
if not SMALL:
    R['ppl'] = dict(n=len(ids), quantiles=q.tolist(),
                    lowest=order.id.head(10).tolist(),
                    highest=order.id.tail(10).tolist())
```

中位数（median）文档大约花费每词元 2.9 奈特（nat）。最可预测的
文档并不是最好的那些。它们是论坛的模板文本（boilerplate）（“Please be
mindful of our community standards”）以及一串流畅、泛泛的讲解：
“Operating systems are the software that manages ...”、“In today's digital
age, a strong online presence is crucial ...”、“Greetings, readers! I am
excited to delve into the topic of ...”。其中许多读起来像是语言模型
写的，而语言模型觉得这类文本可预测，原因显而易见。最不可预测的文档大多是同义改写文本（spun text）（“As have
a peek at these guys you can see regarding the a lot more than pokies”），
连同少数诚实的非正式页面，例如园艺博客上的一条评论
和一个铁路照片站点。困惑度度量的是与
参照模型训练数据的相似程度。很低的值标出模板文本和
机器写出的散文，很高的值标出同义改写文本，也标出不寻常但
真实的写作，两端都不是质量的定义。

## 基于模型标签的分类器（Classifiers on Model Labels）
:label:`subsec_lm_quality_classifier`

规则和困惑度过滤器用品容易计算、却远离我们真正关心之物的统计量来定义质量。分类器配方把
定义移进文字。有人写下评分细则，一个大模型把它应用到一份
文档样本上，一个小模型学会从一份文档预测大模型的得分，
小模型预测上的阈值选出
语料。大模型也许读五十万份文档；小的那个
读数十亿。FineWeb-Edu 是最知名的实例。Llama-3-70B-Instruct
在一份可加评分细则下给 450,000 份 FineWeb 文档打了分，一个
冻结（frozen）的 1.09 亿参数编码器（encoder）上的回归头（regression head）学会了这些得分，语料
保留四舍五入后的预测至少为 3 的文档。DCLM（Li 等人，
2024）则训练一个 fastText 分类器，把指令风格文本
以及一个讲解论坛里评价很高的回答，与随机网页分开，并
按该分类器的得分保留其池中的前十分之一。Nemotron-CC（Su 等
人，2024）组合若干分类器，并把文档分进质量
分桶，混合可以为它们分别加权，而不是在一个
阈值处切开。

评分细则就是定义。FineWeb-Edu 的评分细则询问“该页是否具有很高的
教育价值，并且能否在从小学到初中各年级的教学这一教育场景中有用”，并一次给一分：
第一分给“与教育主题相关的一些基本信息”，第三分
若摘录“适合教育用途并引入与学校课程相关的关键概念”，第五分仅当它“在其
教育价值上出色”。一页关于招聘工程师的文字至多得到第一
分，无论它写得多好。`EDU_RUBRIC` 逐字持有已发布的提示（prompt）；
它所打分的摘录是一份文档的前 1,500 个字符。

```{.python .input #quality-filtering-label-def}
%%tab pytorch
#@save
EDU_RUBRIC = (  # the released annotation prompt (HuggingFaceFW/fineweb-edu-
    # llama3-annotations, ODC-By); the extract is the text's first 1,500
    # characters (the released prompts hold such a cut)
    'Below is an extract from a web page. Evaluate whether the page has a '
    'high educational value and could be useful in an educational setting '
    'for teaching from primary school to grade school levels using the '
    'additive 5-point scoring system described below. Points are '
    'accumulated based on the satisfaction of each criterion:\n\n'
    '- Add 1 point if the extract provides some basic information relevant '
    'to educational topics, even if it includes some irrelevant or '
    'non-academic content like advertisements and promotional material.\n'
    '- Add another point if the extract addresses certain elements '
    'pertinent to education but does not align closely with educational '
    'standards. It might mix educational content with non-educational '
    'material, offering a superficial overview of potentially useful '
    'topics, or presenting information in a disorganized manner and '
    'incoherent writing style.\n'
    '- Award a third point if the extract is appropriate for educational '
    'use and introduces key concepts relevant to school curricula. It is '
    'coherent though it may not be comprehensive or could include some '
    'extraneous information. It may resemble an introductory section of a '
    'textbook or a basic tutorial that is suitable for learning but has '
    'notable limitations like treating concepts that are too complex for '
    'grade school students. \n'
    '- Grant a fourth point if the extract highly relevant and beneficial '
    'for educational purposes for a level not higher than grade school, '
    'exhibiting a clear and consistent writing style. It could be similar '
    'to a chapter from a textbook or a tutorial, offering substantial '
    'educational content, including exercises and solutions, with minimal '
    'irrelevant information, and the concepts aren\'t too advanced for '
    'grade school students. The content is coherent, focused, and valuable '
    'for structured learning.\n'
    '- Bestow a fifth point if the extract is outstanding in its '
    'educational value, perfectly suited for teaching either at primary '
    'school or grade school. It follows detailed reasoning, the writing '
    'style is easy to follow and offers profound and thorough insights '
    'into the subject matter, devoid of any non-educational or complex '
    'content.\n\nThe extract:\n{extract}\n\nAfter examining the extract: \n'
    '- Briefly justify your total score, up to 100 words.\n'
    '- Conclude with the score using the format: “Educational score:  '
    '<total points>”\n\nRemember to assess from the AI Assistant '
    'perspective, utilizing web search knowledge as necessary. To evaluate '
    'the response in alignment with this additive scoring model, we’ll '
    'systematically attribute points based on the outlined criteria.')

#@save
def edu_label_scores(model, tokenizer, prompts, batch_size=16, *,
                     max_batch_tokens=24_576, prefix='Educational score: ',
                     extra_space=False):
    """(len(prompts), 6) float64: the probabilities of the next tokens
    '0' ... '5' after each prompt as a user turn of the chat template
    (non-thinking), the assistant's answer started with prefix. Prompts are
    sorted by length and left-padded into batches of at most batch_size
    rows and max_batch_tokens tokens with padding (a longer prompt runs
    alone); only the last position's logits are computed; rows come back
    in input order. The prompt is tokenized as if the digit followed the
    prefix, so a prefix ending in spaces splits as in the model's own text.
    With extra_space, the probability of digit d also counts the answers
    that write one more space first: p(d) + p(space) p(d | space). The six
    probabilities need not sum to one: the rest is what the model puts on
    other tokens."""
    ids, digits, space = d2l._edu_label_ids(tokenizer, prompts, prefix,
                                            extra_space)
    want = digits + ([space] if extra_space else [])
    pad = tokenizer.pad_token_id
    pad = tokenizer.eos_token_id if pad is None else pad
    device = next(model.parameters()).device

    def last_probs(ids):
        out = np.empty((len(ids), len(want)))
        for b in d2l._edu_batches([len(r) for r in ids], batch_size,
                                  max_batch_tokens):
            T = len(ids[b[0]])
            X = torch.tensor([[pad] * (T - len(ids[i])) + ids[i] for i in b],
                             device=device)
            mask = torch.tensor([[0] * (T - len(ids[i])) + [1] * len(ids[i])
                                 for i in b], device=device)
            pos = (mask.cumsum(-1) - 1).clamp(min=0)
            with torch.inference_mode():
                z = model(input_ids=X, attention_mask=mask, position_ids=pos,
                          use_cache=False, logits_to_keep=1).logits[:, -1]
                out[b] = z.float().log_softmax(-1)[:, want].exp().cpu().numpy()
        return out

    P = last_probs(ids)
    if not extra_space:
        return P
    Q = last_probs([x + [space] for x in ids])
    return P[:, :6] + P[:, 6:7] * Q[:, :6]

```

已发布协议要求模型写一段至多 100
词的理由，然后写 “Educational score: N”。每份文档生成一百个词
是慢的部分，解析它们也很脆弱，因此我们跳过它。
`edu_label_scores` 让模型的回答以文本
`Educational score: ` 开始，并从一次前向传播（forward pass）读出
六个数字作为下一个词元的概率。标签是最可能的数字，而
*期望得分*（expected score）$\sum_d d\,p(d) / \sum_d p(d)$ 把模型的
不确定性保留为 0 到 5 之间的一个数。有一个细节比它看起来
更重要。已发布格式在数字前放两个空格，因此模型可能
先写第二个空格再写数字。有 `extra_space` 时，数字 $d$ 的概率是
$p(d) + p(\textrm{space})\, p(d \mid \textrm{space})$；对
Qwen3.8-27B，那第二条路径大约持有 15% 的概率，忽略
它会改变大约百分之一的标签。

标注器（labeller）是 RedHat 的 W4A16 构建中的 Qwen3.8-27B，权重以 4
比特存储、激活以 16 比特计算（:numref:`sec_lm_gptq`），它能装进
一块 24 GB RTX 4090，而其 bf16 权重的 54 GB 则装不进。一个 vLLM
服务器每块 GPU 持有一份副本，`edu_label_scores_served` 把
`edu_label_scores` 会喂给本地模型的同样词元 id 发给它。每个服务器一次接受
一个请求。这比它需要的更慢，并且是
有意的。把并发请求组成批量（batch）的服务器，会随批量改变其
浮点加法的顺序，因此一个提示的概率
依赖于哪些其他提示与它共享批量，一次接近的平局可以翻转其
标签。一次一个请求时，每个服务器对同一提示返回相同的比特
（:numref:`sec_lm_deterministic_inference` 解释原因）。一次构建读取
标签，核验与它们一起存储的溯源（provenance），并打印试点（pilot）的检查：
32 个提示在另一台服务器上、以相反顺序再次打分。

```{.python .input #quality-filtering-label-live}
%%tab pytorch
LABEL_KEY = 'lm-edu-annot-22k-v1'
PROVENANCE = dict(labeller=f'{LABELLER}@{pins[LABELLER]}',
                  server=f'vLLM {d2l.EDU_LABELLER_LOCAL["vllm"]}',
                  score_prefix=SCORE_PREFIX, extra_space=EXTRA_SPACE)
if LABEL_KEY not in d2l.DATA_HUB:
    print(f'{LABEL_KEY} is not registered yet')
else:  # the labeller runs on four GPUs: a build reads its labels
    reg = pd.read_parquet(d2l.lm_artifact(LABEL_KEY))
    for k, v in PROVENANCE.items():
        assert (reg[k] == v).all(), f'the labels were made with another {k}'
    say('labels by', ', '.join(f'{k} {v!r}' for k, v in PROVENANCE.items()))
    one = reg[reg.qwen_probs_one.notna()]  # the pilot's check, stored
    P1, P = (np.stack(one[c].to_numpy()) for c in ('qwen_probs_one',
                                                    'qwen_probs'))
    print(f'{len(one)} prompts scored twice (another server, another '
          f'order): largest |dp| {np.abs(P1 - P).max():.4f}, same label '
          f'{np.mean(P1.argmax(1) == P.argmax(1)):.3f}')
```

该检查一致到打印出的最后一位。标签只制作过一次，分成
`D2L_RERUN` 可以再生成的三部分：`edu-label-pilot` 给
2,000 行测试（test）行打标签，`edu-label-0` 和 `edu-label-1` 给 18,000 行训练行和
2,000 行验证（validation）行打标签。四台服务器，每块 RTX 4090 一台，在大约一小时内给全部 22,000
行打了标签。试点还多做一件事。它按已发布协议，在每一测试行上向模型要一份先写理由的回答，并
计数模型在冒号和数字之间写了什么：2,000 份回答中有 1,970 份
使用一个空格、30 份使用两个，这把 `SCORE_PREFIX` 固定为
一个空格，并保留对第二个空格的校正。同样这些回答是同一模型对测试行的第二次
标注（annotation），下面的标签噪声（label noise）上限需要它。

```{.python .input #quality-filtering-label-regen}
%%tab pytorch
ANNOT_FILE = os.path.join(RERUN_DIR, 'lm-edu-annot-22k-v1.parquet')
LABEL_PARTS = {  # name: (splits, positions in the sample's order)
    'edu-label-pilot': ('test', range(20000, 22000)),
    'edu-label-0': ('train', range(0, 9000)),
    'edu-label-1': ('train+val', range(9000, 20000))}
# the released format "Educational score:  N", and the markdown forms that
# instruction models write ("**Educational score:** 3", "...: **3**")
SCORE_RE = re.compile(r'Educational score:([\s*]*)(\d)', re.IGNORECASE)
MERGED = False  # whether this run wrote ANNOT_FILE

def with_servers(work):
    """work(urls) with one labeller server per visible GPU, stopped after."""
    servers = d2l.edu_label_servers()
    try:
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(len(servers)) as ex:
            urls = list(ex.map(lambda s: s.start(), servers))
        print(f'{len(urls)} labeller servers ready in '
              f'{time.time() - t0:.0f} s')
        return work(urls)
    finally:
        for s in servers:
            s.stop()

def label_part(name, base, urls, tok):
    splits, positions = LABEL_PARTS[name]
    rows = base.iloc[list(positions)]
    assert rows.split.isin(splits.split('+')).all(), f'{name}: other rows'
    t0 = time.time()
    P = d2l.edu_label_scores_served(urls, tok, rows.prompt.tolist(),
                                    model=LABELLER, prefix=SCORE_PREFIX,
                                    extra_space=EXTRA_SPACE,
                                    concurrency=LABEL_CONCURRENCY)
    print(f'{name}: {len(rows):,} rows in {time.time() - t0:.0f} s on '
          f'{len(urls)} servers')
    part = pd.DataFrame(dict(row=rows.row.to_numpy(), qwen_probs=list(P)))
    part = part.assign(**PROVENANCE)  # checked when the parts are merged
    if name == 'edu-label-pilot':
        # a server batches concurrent requests, which changes the order of
        # the additions and so the bits, so each server takes one at a
        # time; then 32 prompts across the length range give the same bits
        # on the last server, in reverse order
        order = np.argsort(rows.prompt.str.len().to_numpy(), kind='stable')
        pick = order[np.linspace(0, len(rows) - 1, 32).astype(int)]
        one = d2l.edu_label_scores_served(
            urls[-1:], tok, rows.prompt.iloc[pick[::-1]].tolist(),
            model=LABELLER, prefix=SCORE_PREFIX, extra_space=EXTRA_SPACE,
            concurrency=1)[::-1]
        dp = np.abs(one - P[pick]).max()
        same = np.mean(one.argmax(1) == P[pick].argmax(1))
        print(f'32 prompts again, on one server in reverse order: largest '
              f'|dp| {dp:.4f}, same label {same:.3f}')
        assert dp <= 1e-6, 'the scores depend on the server or the order'
        alone = [None] * len(part)
        for j, i in enumerate(pick):
            alone[i] = one[j]
        part['qwen_probs_one'] = alone
        # the released protocol on every pilot row (justify, then score):
        # the second annotation of the test rows
        just = rows
        t0 = time.time()
        with concurrent.futures.ThreadPoolExecutor(16 * len(urls)) as ex:
            gens = list(ex.map(lambda i: d2l._vllm_post(
                urls[i % len(urls)], '/chat/completions', dict(
                    model=LABELLER, temperature=0, seed=0, max_tokens=512,
                    messages=[{'role': 'user',
                               'content': just.prompt.iloc[i]}],
                    chat_template_kwargs={'enable_thinking': False})),
                range(len(just))))
        gens = [g['choices'][0]['message'] for g in gens]
        gens = [g.get('content') or g.get('reasoning_content') or ''
                for g in gens]
        found = [SCORE_RE.search(g) for g in gens]
        seps = collections.Counter(m.group(1) for m in found if m)
        print(f'{len(gens):,} justification-first answers in '
              f'{time.time() - t0:.0f} '
              f's; unparsable {sum(m is None for m in found)}; text between '
              'the colon and the digit: ' + ', '.join(
                  f'{k!r} {n}' for k, n in seps.most_common()))
        part['qwen_just_score'] = pd.array(
            [int(m.group(2)) if m else None for m in found], dtype='Int64')
        part['qwen_just_sep'] = [m.group(1) if m else None for m in found]
        part['qwen_just_text'] = gens
    # a temporary name, then a rename: a part written by another process
    # (the parts may run at once) is either absent or complete
    path = d2l.lm_save_table(f'{name}.{os.getpid()}.tmp.parquet', part,
                             on='row', key=LABEL_KEY)
    os.replace(path, os.path.join(RERUN_DIR, ARTIFACTS[name][1]))

if RERUN & set(LABEL_PARTS):
    base = d2l._edu_annot_sample()  # the 22,000 sampled rows, unlabelled
    tok = transformers.AutoTokenizer.from_pretrained(
        LABELLER, revision=pins[LABELLER])
    with_servers(lambda urls: [label_part(name, base, urls, tok) for name
                               in sorted(RERUN & set(LABEL_PARTS))])
    parts = [os.path.join(RERUN_DIR, ARTIFACTS[n][1]) for n in LABEL_PARTS]
    if all(map(os.path.exists, parts)):  # merge; the same bytes from any run
        lab = pd.concat([pd.read_parquet(p) for p in parts],
                        ignore_index=True)
        for k, v in PROVENANCE.items():  # all parts under this protocol
            assert (lab[k] == v).all(), f'a part has another {k}: rerun it'
        assert lab.row.is_unique and len(lab) == len(base)
        lab['qwen_probs_one'] = [x if isinstance(x, np.ndarray) else None
                                 for x in lab.qwen_probs_one]
        full = base.merge(lab, on='row', validate='1:1')
        P = np.stack(full.qwen_probs.to_numpy())
        full['qwen_score'] = P.argmax(1)
        full['qwen_expected'] = (P * np.arange(6)).sum(1) / P.sum(1)
        tmp = ANNOT_FILE + f'.{os.getpid()}.tmp'
        full.sort_values('row').to_parquet(tmp, index=False,
                                           compression='zstd')
        os.replace(tmp, ANNOT_FILE)
        MERGED = True
        print(f'merged {len(full):,} rows into {ANNOT_FILE}, sha1 '
              f'{hashlib.sha1(open(ANNOT_FILE, "rb").read()).hexdigest()}')
```

我们的标签来自比 FineWeb-Edu 更新的模型。这 22,000 份文档
是已发布标注的一份样本，因此每一份还带着
Llama-3-70B-Instruct 在 2024 年按同一提示给它的得分。比较
两者很容易，也容易误读。与一个标注器一致，并不能表明哪些
标签更好：两个标注器不一致之处，任一方都可能错，而
第三个模型只会再加一种意见。这里的比较是
描述性的。它告诉我们两个模型如何使用量表，以及它们是否
以同样方式给文档排序；练习 :exref:`ex_lm_quality-two-labellers` 比较
两个标注器产出的过滤器。

```{.python .input #quality-filtering-agreement}
%%tab pytorch
def load_annotations():
    """The labelled rows, sorted by row: this run's merge, else the
    registered file, else (a pilot run) the sample with the pilot's labels
    only."""
    if MERGED:
        print('labels: this run\'s merge')
        return pd.read_parquet(ANNOT_FILE)
    if LABEL_KEY in d2l.DATA_HUB:
        print(f'labels: {LABEL_KEY}')
        return pd.read_parquet(d2l.lm_artifact(LABEL_KEY))
    print('labels: the pilot\'s rows only')
    lab = pd.read_parquet(os.path.join(RERUN_DIR,
                                       ARTIFACTS['edu-label-pilot'][1]))
    df = d2l._edu_annot_sample().sort_values('row', ignore_index=True)
    df = df.merge(lab, on='row', how='left')
    P = np.stack([p if isinstance(p, np.ndarray) else np.full(6, np.nan)
                  for p in df.qwen_probs])
    df['qwen_score'] = pd.array(np.where(np.isnan(P[:, 0]), np.nan,
                                         np.nan_to_num(P).argmax(1)),
                                dtype='Int64')
    df['qwen_expected'] = (P * np.arange(6)).sum(1) / P.sum(1)
    return df

def boot_ci(stat, n, n_boot=1000, seed=0):
    """stat(rows) and its 95% percentile bootstrap interval over n rows."""
    rng = np.random.default_rng(seed)
    reps = [stat(rng.integers(n, size=n)) for _ in range(n_boot)]
    return stat(np.arange(n)), np.nanquantile(reps, [0.025, 0.975])

def kappa_ci(a, b, n_boot=1000, seed=0):
    """Binary kappa and its percentile bootstrap interval over rows."""
    a, b = np.asarray(a, dtype=bool), np.asarray(b, dtype=bool)
    return boot_ci(lambda i: d2l.cohen_kappa(a[i], b[i]), len(a), n_boot,
                   seed)

def spearman(x, y):
    return pd.Series(x).rank().corr(pd.Series(y).rank())

ANNOT = load_annotations()
lab = ANNOT[ANNOT.qwen_score.notna()]
q, l = lab.qwen_score.astype(int).to_numpy(), lab.llama_score.to_numpy()
e = lab.qwen_expected.to_numpy()
mass = np.stack(lab.qwen_probs.to_numpy()).sum(1)
say(f'{len(lab):,} rows; probability on the six digits (a second space '
    f'counted): median {np.median(mass):.3f}, 1st percentile '
    f'{np.quantile(mass, 0.01):.3f}')
assert np.median(mass) >= 0.9, 'the label is an argmax over little mass'
SHARES = pd.DataFrame({'score >=': range(1, 6),
                       'Qwen3.8-27B': [np.mean(q >= k) for k in range(1, 6)],
                       'Llama-3-70B': [np.mean(l >= k) for k in range(1, 6)]})
print('share of the rows at or above each score:')
print(SHARES.round(4).to_string(index=False))
rho, (rho_lo, rho_hi) = boot_ci(lambda i: spearman(e[i], l[i]), len(e))
kb, (kb_lo, kb_hi) = kappa_ci(q >= THRESH_LABEL, l >= THRESH_LABEL)
qwk = d2l.quadratic_kappa(q, l)
share_l = np.mean(l >= THRESH_LABEL)  # Qwen cut at Llama's share
km = d2l.cohen_kappa(e >= np.quantile(e, 1 - share_l), l >= THRESH_LABEL)
print(f'ranking: Spearman of the expected score against Llama-3-70B\'s '
      f'score {rho:.3f} [{rho_lo:.3f}, {rho_hi:.3f}]')
say(f'labels: exact agreement {np.mean(q == l):.3f}; quadratic-weighted '
    f'kappa {qwk:.3f}; binary (score >= {THRESH_LABEL}) kappa {kb:.3f} '
    f'[{kb_lo:.3f}, {kb_hi:.3f}]; with Qwen cut at Llama\'s share '
    f'({share_l:.3f}) {km:.3f}')
print('rows: Llama-3-70B score, columns: Qwen3.8-27B score')
print(pd.crosstab(pd.Series(l, name='llama'), pd.Series(q, name='qwen'))
      .reindex(index=range(6), columns=range(6), fill_value=0).to_string())

just = []
if 'qwen_just_text' in lab:  # the pilot's justification-first answers
    n_gen = int(lab.qwen_just_text.notna().sum())
    just = lab[lab.qwen_just_score.notna()]
    print(f'\n{n_gen:,} justification-first answers, {n_gen - len(just)} '
          'without a parsable score')
    assert n_gen - len(just) <= 0.1 * n_gen, 'the score format changed'
if len(just):
    jq = just.qwen_just_score.astype(int).to_numpy()
    dq = just.qwen_score.astype(int).to_numpy()
    jk, (jk_lo, jk_hi) = kappa_ci(jq >= THRESH_LABEL, dq >= THRESH_LABEL)
    say(f'the two protocols of Qwen3.8-27B on {len(jq):,} rows: '
        f'exact agreement {np.mean(jq == dq):.3f}, quadratic-weighted '
        f'kappa {d2l.quadratic_kappa(jq, dq):.3f}, binary kappa {jk:.3f} '
        f'[{jk_lo:.3f}, {jk_hi:.3f}]; share >= {THRESH_LABEL}: digit '
        f'probabilities {np.mean(dq >= THRESH_LABEL):.4f}, justification '
        f'first {np.mean(jq >= THRESH_LABEL):.4f}')
    print('rows: digit probabilities, columns: justification first')
    print(pd.crosstab(pd.Series(dq, name='digits'),
                      pd.Series(jq, name='justified'))
          .reindex(index=range(6), columns=range(6), fill_value=0)
          .to_string())
    R['protocol'] = dict(n=len(jq), unparsable=n_gen - len(jq),
                         exact=np.mean(jq == dq),
                         qwk=d2l.quadratic_kappa(jq, dq),
                         kappa_bin=[jk, jk_lo, jk_hi],
                         share_digits=np.mean(dq >= THRESH_LABEL),
                         share_justified=np.mean(jq >= THRESH_LABEL))
R['agreement'] = dict(n=len(lab), exact=np.mean(q == l), qwk=qwk,
                      kappa_bin=[kb, kb_lo, kb_hi], kappa_matched=km,
                      spearman_expected=[rho, rho_lo, rho_hi],
                      shares=SHARES.to_dict('list'),
                      digit_mass=[np.median(mass), np.quantile(mass, 0.01)])
```

两个模型使用量表的方式非常不同。Llama-3-70B 给大约 9% 的文档打出 3
或更高，Qwen3.8-27B 给大约 1.4%；在 2 或更高时
份额是 31% 和 6%。交叉表显示大约一分的偏移。在 Llama 打了 3 分的 1,610 份文档中，Qwen 把 837 份打成 1，634
份打成 2，138 份打成 3。然而两者以同样方式给文档排序：Qwen 的期望得分与 Llama 得分的 Spearman 相关（Spearman correlation）
大约是 0.76，区间很窄。阈值处的二元一致，Cohen kappa（Cohen's kappa）为
0.24，之所以低，是因为两者在量表的不同位置切开；把
Qwen 的期望得分切开，使它保留 Llama 的份额，会把 kappa 提高到 0.65。
分歧主要是量表上的，而不是排序上的。

我们保留评分细则自己的切分——Qwen 量表上教育得分（educational score）3 或更高——作为本节对“教育性”的定义。在更严的量表上，这做成一个
比 FineWeb-Edu 更严的过滤器，下面的阈值单元说出它保留多少。

第二种协议测量另一件事，即一个模型标签的稳定性。被要求先写理由时，同一个 Qwen3.8-27B 只在测试行的一半上给出相同得分，
大多是把 1 移到 0，然而在 3 处的二元决定上以 kappa 0.66 一致。它的得分更低：1.05% 的
行达到 3，而数字协议下是 1.80%。下一个单元把
Qwen 的得分固定为训练标签，并划分这些行。

```{.python .input #quality-filtering-labels-choice}
%%tab pytorch
complete = ANNOT.qwen_score.notna().all()
TRAIN_LABEL = 'qwen_score'  # always: the released labels are compared only
OTHER_LABEL = 'llama_score'
print(f'training labels: {TRAIN_LABEL}' + (
    '' if complete else
    ' (Qwen labels cover the pilot rows only: this run is a pilot)'))
if not complete:
    assert not RERUN & {'quality-results', 'quality-flags'}, (
        'regenerate edu-label-0 and edu-label-1 before the results')
    ANNOT['qwen_score'] = ANNOT.qwen_score.fillna(-1).astype(int)
ANNOT['qwen_score'] = ANNOT.qwen_score.astype(int)
SPLIT = {k: ANNOT[ANNOT.split == k].reset_index(drop=True)
         for k in ('train', 'val', 'test')}
print({k: len(v) for k, v in SPLIT.items()})
```

小模型是一个带线性头（linear head）的冻结嵌入器。`embed_docs` 用 Qwen3-Embedding-0.6B 编码
每份文档的前 512 个词元，并按
:numref:`sec_lm_text_embeddings` 的方式池化（pooling）：它取最后一个词元的向量，在
左侧填充，使最后一个词元始终是真实词元，并且不加
指令，Qwen 的嵌入器把指令留给查询。向量具有单位
长度，并以 16 比特存储。

```{.python .input #quality-filtering-embed-def}
%%tab pytorch
#@save
def embed_docs(texts, model_id='Qwen/Qwen3-Embedding-0.6B', max_len=512,
               batch=64, pool='last', device=None):
    """(len(texts), d) float16 unit vectors of documents under a frozen
    embedder, in input order: d2l.load_encoder and d2l.embed_texts with
    the model's padding side (left for last-token pooling), the first
    max_len tokens, batches of similar length; bf16 on a GPU, fp32 on the
    CPU."""
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    side = d2l._EMBEDDERS.get(model_id, {}).get(
        'padding_side', 'left' if pool == 'last' else 'right')
    model, tok = d2l.load_encoder(
        model_id, dtype=torch.bfloat16 if device == 'cuda' else torch.float32,
        device=device, padding_side=side)
    Z = d2l.embed_texts(model, tok, list(texts), pooling=pool,
                        batch_size=batch, max_len=max_len, padding_side=side)
    del model
    d2l.lm_free()
    return Z.numpy().astype(np.float16)
```

22,000 份已标注文档和 20,000 份流文档的向量
已登记，连同已发布分类器对同一批
文档的得分。爬取文档的向量不能托管，因此一次构建把它们
算一次并在本地缓存（cache）。两项现场检查守卫已登记
向量：64 份测试文档被再次嵌入，分别由 `embed_docs` 和
sentence-transformers 库完成，两者都必须与已登记向量匹配到
余弦（cosine）0.999。

```{.python .input #quality-filtering-embed}
%%tab pytorch
EMB_KEY = 'lm-data-emb-qwen3emb-v1'
if 'quality-emb' in RERUN:
    t0 = time.time()
    annot = d2l.embed_docs(ANNOT.text, EMBEDDER, MAX_LEN)
    stream = d2l.embed_docs(S.text, EMBEDDER, MAX_LEN)
    t_emb = (time.time() - t0) / (len(ANNOT) + len(S))
    t0 = time.time()
    rel_annot = d2l.released_edu_scores(ANNOT.text)
    rel_stream = d2l.released_edu_scores(S.text)
    t_rel = (time.time() - t0) / (len(ANNOT) + len(S))
    print(f'embedded and scored {len(ANNOT) + len(S):,} documents: '
          f'{1e3 * t_emb:.1f} and {1e3 * t_rel:.1f} ms each, {d2l.lm_peak()}')
    arrays = dict(annot_rows=ANNOT.row.to_numpy(), annot=annot,
                  stream_ids=S.id.to_numpy().astype(str), stream=stream,
                  released_annot=rel_annot, released_stream=rel_stream,
                  ms_per_doc=np.array([1e3 * t_emb, 1e3 * t_rel]))
    def write(path):
        members = {}
        for k, v in arrays.items():
            buf = io.BytesIO()
            np.save(buf, v, allow_pickle=False)
            members[k + '.npy'] = buf.getvalue()
        d2l.lm_write_zip(path, members)
    d2l.lm_save_rerun(ARTIFACTS['quality-emb'][1], write)
EMB = dict(np.load(d2l.lm_artifact(
    EMB_KEY, ARTIFACTS['quality-emb'][1] if 'quality-emb' in RERUN
    else None)))
assert (EMB['annot_rows'] == ANNOT.row.to_numpy()).all()
assert (EMB['stream_ids'] == S.id.to_numpy().astype(str)).all()

n_check = 16 if SMALL else 64  # live: our vectors and sentence-transformers
texts = SPLIT['test'].text[:n_check].tolist()
live = d2l.embed_docs(texts, EMBEDDER, MAX_LEN).astype(np.float32)
reg = EMB['annot'][ANNOT.index[ANNOT.split == 'test'][:n_check]].astype(
    np.float32)
st = SentenceTransformer(EMBEDDER, revision=pins[EMBEDDER],
                         device='cuda' if GPU else 'cpu',
                         model_kwargs=dict(dtype=DTYPE))
st.max_seq_length = MAX_LEN
oracle = st.encode(texts, batch_size=16, normalize_embeddings=True)
del st
d2l.lm_free()
cos_reg, cos_st = (np.sum(live * x, 1) / np.linalg.norm(x, axis=1)
                   / np.linalg.norm(live, axis=1) for x in (reg, oracle))
say(f'{n_check} test texts, cosine of embed_docs to the registered '
    f'vectors: min {cos_reg.min():.4f}; to sentence-transformers: min '
    f'{cos_st.min():.4f}')
assert SMALL or min(cos_reg.min(), cos_st.min()) >= 0.999

C0_EMB_CACHE = pathlib.Path('..', 'data', 'lm', 'c0', 'emb-qwen3emb-v1.npz')
C0_SHA = [hashlib.sha256(d.text.encode('utf-8')).hexdigest() for d in C0]
C0_EMB_KEY = f'{EMBEDDER}@{pins[EMBEDDER]} max_len={MAX_LEN} pool=last'
cache = dict(np.load(C0_EMB_CACHE)) if C0_EMB_CACHE.exists() else {}
if cache and str(cache.get('made_by', '')) != C0_EMB_KEY:
    print(f'{C0_EMB_CACHE} was made by {cache.get("made_by")}: discarded')
    cache = {}
have = dict(zip(cache.get('sha256', []), cache.get('emb', [])))
missing = [i for i, h in enumerate(C0_SHA) if h not in have]
if missing and GPU:  # the c0 vectors: never hosted (rule P1), cached here
    t0 = time.time()
    Z = d2l.embed_docs([C0[i].text for i in missing], EMBEDDER, MAX_LEN)
    have.update(zip([C0_SHA[i] for i in missing], Z))
    np.savez(C0_EMB_CACHE, sha256=np.array(list(have)),
             emb=np.stack(list(have.values())), made_by=np.array(C0_EMB_KEY))
    print(f'embedded {len(missing):,} c0 documents in '
          f'{time.time() - t0:.0f} s (cached in {C0_EMB_CACHE})')
    missing = []
C0_EMB = None if missing else np.stack([have[h] for h in C0_SHA])
print('c0 vectors:', f'{len(C0):,} from the local cache or this run'
      if C0_EMB is not None else
      f'{len(missing):,} of {len(C0):,} not cached and no GPU: c0 scores '
      'are read from the registered flags')
```

两者匹配到余弦 0.9998 或更好。输出的另一行
同样重要：64 段文本中有 29 段长于 512 个词元，因此我们的
分类器，与已发布的那个一样，按开头来判断一份长文档。

在固定向量上，分类器是一个线性模型，并在数秒内训练完毕。
`fit_quality_head` 要么拟合对得分的回归（regression），如已发布
分类器所做，要么拟合对二元标签“得分至少
3”的逻辑回归（logistic regression），即 :numref:`sec_softmax` 的 softmax 回归（softmax regression）的两类情形。
两者都使用全批量 AdamW，从零权重和最佳常数开始。
哈希袋（hashed bag）分类器 `HashedBagClassifier` 是 fastText（Joulin 等人，2017）的模型，即
DCLM 所用的分类器，用 PyTorch 写出。一份文档的词一元语法（unigram）和二元语法（bigram）被
哈希（hash）进一张大约一百万个嵌入（embedding）的表，它们的
向量被平均，平均值被映射到一个 logit。它既不需要
GPU，也不需要预训练（pretraining）模型，这使它成为没有这两者的读者的路径。

```{.python .input #quality-filtering-heads-def}
%%tab pytorch
#@save
def fit_quality_head(X, y, kind='regression', epochs=200, lr=1e-3,
                     weight_decay=0.0, seed=0):
    """A linear head on fixed features, full-batch AdamW: kind='regression'
    fits the score by squared error, kind='logistic' a 0/1 label by
    logistic loss. Starts at zero weights and the best constant; returns
    the nn.Linear and the loss per epoch."""
    if kind not in ('regression', 'logistic'):
        raise ValueError(f'kind is regression or logistic, not {kind!r}')
    torch.manual_seed(seed)
    X = torch.as_tensor(np.array(X, dtype=np.float32))
    y = torch.as_tensor(np.array(y, dtype=np.float32))
    head = nn.Linear(X.shape[1], 1)
    with torch.no_grad():
        head.weight.zero_()
        m = y.mean()
        head.bias.fill_(m if kind == 'regression' else
                        torch.logit(m.clamp(1e-6, 1 - 1e-6)))
    loss_fn = (nn.MSELoss() if kind == 'regression'
               else nn.BCEWithLogitsLoss())
    opt = torch.optim.AdamW(head.parameters(), lr=lr,
                            weight_decay=weight_decay)
    losses = []
    for _ in range(epochs):
        opt.zero_grad()
        loss = loss_fn(head(X)[:, 0], y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return head, losses

#@save
class HashedBagClassifier(nn.Module):
    """fastText's classifier: word n-grams of the lower-cased,
    whitespace-split text, hashed into num_buckets rows (zlib.crc32) of an
    embedding table, averaged, and mapped to num_outputs logits."""
    def __init__(self, num_buckets=2**20, dim=64, ngrams=(1, 2),
                 num_outputs=1):
        super().__init__()
        self.num_buckets, self.ngrams = num_buckets, tuple(ngrams)
        self.bag = nn.EmbeddingBag(num_buckets, dim, mode='mean',
                                   sparse=True)
        self.out = nn.Linear(dim, num_outputs)
        nn.init.uniform_(self.bag.weight, -1 / dim, 1 / dim)  # as fastText
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def hash_ids(self, text):
        import zlib
        w = text.lower().split()
        return [zlib.crc32(' '.join(w[i:i + n]).encode('utf-8'))
                % self.num_buckets for n in self.ngrams
                for i in range(len(w) - n + 1)]

    def featurize(self, texts):
        """(ids, offsets) of a batch of texts for nn.EmbeddingBag."""
        ids = [self.hash_ids(t) for t in texts]
        offsets = np.cumsum([0] + [len(x) for x in ids[:-1]])
        return (torch.tensor([i for x in ids for i in x], dtype=torch.long),
                torch.tensor(offsets, dtype=torch.long))

    def forward(self, ids, offsets):
        return self.out(self.bag(ids, offsets))
```

下一个单元在训练行上训练两个头，并在它们的
文本上训练袋，并读取已发布分类器的已登记得分。每个分类器
得到自己的阈值 $t^*$，即在验证行上 F1 得分（F1 score）最好的那个；
测试行只用于最终数字。在测试标签上选择阈值，会把 400 次尝试中最好的一次报告得仿佛它只是一次。
验证行和测试行是已发布分类器自己的留出集（hold-out），我们
从其训练代码复现了它（分层 90/10 划分，随机种子（seed）42；
复现的留出集给出该分类器卡片上的混淆矩阵（confusion matrix），直到
舍入），因此这一比较对已发布分类器也是样本外的。

```{.python .input #quality-filtering-heads}
%%tab pytorch
def best_threshold(y, s, name=''):
    """The score threshold with the largest F1 (keep s >= t) on (y, s),
    among quantiles of s that keep 0.5% to 99% of the rows."""
    cand = np.unique(np.quantile(s, np.linspace(0.01, 0.995, 400)))
    f1 = [d2l.binary_f1(y, s >= t) for t in cand]
    i = int(np.argmax(f1))
    if i in (0, len(cand) - 1):
        print(f'WARNING: {name} t* is at the edge of the search grid')
    return float(cand[i])

def train_bag(texts, y, epochs=15, lr=0.5, batch=32, seed=0):
    """SGD on the hashed bag, summed loss (a step per document, as
    fastText), the rate decaying linearly to zero."""
    torch.manual_seed(seed)
    bag = d2l.HashedBagClassifier()
    feats = [torch.tensor(bag.hash_ids(t), dtype=torch.long) for t in texts]
    y = torch.as_tensor(np.asarray(y), dtype=torch.float32)
    opt = torch.optim.SGD(bag.parameters(), lr=lr)
    steps, step = epochs * math.ceil(len(texts) / batch), 0
    for _ in range(epochs):
        for b in torch.randperm(len(texts)).split(batch):
            for g in opt.param_groups:
                g['lr'] = lr * (1 - step / steps)
            ids = torch.cat([feats[i] for i in b])
            offsets = torch.tensor(np.cumsum([0] + [len(feats[i])
                                                   for i in b[:-1]]))
            loss = F.binary_cross_entropy_with_logits(
                bag(ids, offsets)[:, 0], y[b], reduction='sum')
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
    return bag

def bag_scores(bag, texts, batch=256):
    with torch.no_grad():
        return np.concatenate([torch.sigmoid(bag(*bag.featurize(
            texts[i:i + batch]))[:, 0]).numpy()
                               for i in range(0, len(texts), batch)])

X = {k: torch.tensor(EMB['annot'][(ANNOT.split == k).to_numpy()],
                     dtype=torch.float32) for k in SPLIT}
X['stream'] = torch.tensor(EMB['stream'], dtype=torch.float32)
Y = {k: SPLIT[k][TRAIN_LABEL].to_numpy() for k in SPLIT}
t0 = time.time()
reg_head, reg_loss = d2l.fit_quality_head(X['train'], Y['train'],
                                          'regression', epochs=500, lr=1e-2)
log_head, log_loss = d2l.fit_quality_head(
    X['train'], Y['train'] >= THRESH_LABEL, 'logistic', epochs=500, lr=1e-2)
print(f'heads: {time.time() - t0:.0f} s; final training loss: regression '
      f'{reg_loss[-1]:.3f} (MSE), logistic {log_loss[-1]:.3f}')
t0 = time.time()
bag = train_bag(SPLIT['train'].text.tolist(), Y['train'] >= THRESH_LABEL)
print(f'hashed bag: {time.time() - t0:.0f} s on the CPU')
released = {k: EMB['released_annot'][(ANNOT.split == k).to_numpy()]
            for k in SPLIT} | {'stream': EMB['released_stream']}
with torch.no_grad():
    SCORES = {'regression head': {k: reg_head(x)[:, 0].numpy()
                                  for k, x in X.items()},
              'logistic head': {k: torch.sigmoid(log_head(x)[:, 0]).numpy()
                                for k, x in X.items()}}
t0 = time.time()
SCORES['hashed bag'] = {k: bag_scores(bag, SPLIT[k].text.tolist())
                        for k in SPLIT}
bag_ms = 1e3 * (time.time() - t0) / len(ANNOT)
SCORES['hashed bag']['stream'] = bag_scores(bag, S.text.tolist())
SCORES['released'] = released
T_STAR = {m: best_threshold(Y['val'] >= THRESH_LABEL, s['val'], m)
          for m, s in SCORES.items()}
say('thresholds t* (best validation F1):',
    ', '.join(f'{m} {t:.3f}' for m, t in T_STAR.items()))

n_live = 16 if SMALL else 2000  # the released classifier, live
live = d2l.released_edu_scores(SPLIT['test'].text[:n_live].tolist())
gap = np.abs(live - released['test'][:n_live])
print(f'released classifier live on {n_live} test rows: largest difference '
      f'to the registered scores {gap.max():.3f}')
assert gap.max() < (0.05 if GPU else 0.1)
R['thresholds'] = T_STAR
```

这些阈值已经说出一些东西。回归头的 $t^*$ 大约是
1.6，远低于标签的 3。每份文档有一个标签，但冻结向量上的线性头
不能把每一份文档区分开，并且在平方损失（squared loss）下它
预测它彼此混淆的那些文档的平均得分。只有
1.4% 的标签在 3 或更高时，这样一组文档几乎从不
有接近 3 的均值。头的预测挤在 0 和 2 之间，其
阈值必须在那个量表上读。已发布
分类器在 Llama 更宽松的量表上训练，对照 Qwen 的标签得到大约
2.9 的阈值。最后一行在 2,000 行测试行上现场检查已发布分类器：其得分与已登记得分相差至多
0.016。

该表在测试行上比较四个分类器。它的后半
对照每个标注器的二元标签有一个 F1 和一个 AUC（ROC 曲线下面积），以及
对照 Qwen 的 F1 的一个区间。

```{.python .input #quality-filtering-clf-table}
%%tab pytorch
MAIN = 'regression head'  # "our classifier" from here on
test, rows, correct = SPLIT['test'], [], {}
n_params = {'regression head': EMB['annot'].shape[1] + 1,
            'logistic head': EMB['annot'].shape[1] + 1,
            'hashed bag': sum(p.numel() for p in bag.parameters()),
            'released': 109_483_009}
ms = {'regression head': EMB['ms_per_doc'][0],
      'logistic head': EMB['ms_per_doc'][0], 'hashed bag': bag_ms,
      'released': EMB['ms_per_doc'][1]}
for m, s in SCORES.items():
    pred = s['test'] >= T_STAR[m]
    row = dict(classifier=m, threshold=T_STAR[m],
               retained=pred.mean(), params=n_params[m], ms_per_doc=ms[m])
    for lab in (TRAIN_LABEL, OTHER_LABEL):
        y = test[lab].to_numpy() >= THRESH_LABEL
        row[f'F1 {lab}'] = d2l.binary_f1(y, pred)
        row[f'AUC {lab}'] = d2l.rank_auc(y, s['test'])
    if m in ('regression head', 'released'):
        ref = TRAIN_LABEL if m != 'released' else 'llama_score'
        row['MAE'] = np.mean(np.abs(s['test'] - test[ref].to_numpy()))
    correct[m] = pred == (test[TRAIN_LABEL].to_numpy() >= THRESH_LABEL)
    rows.append(row)
y = test[TRAIN_LABEL].to_numpy() >= THRESH_LABEL
pred = {m: s['test'] >= T_STAR[m] for m, s in SCORES.items()}
rng = np.random.default_rng(0)
boot = {m: [] for m in pred} | {'diff': []}
for _ in range(2000):  # resample rows, every classifier on the same rows
    i = rng.integers(len(y), size=len(y))
    for m, p in pred.items():
        boot[m].append(d2l.binary_f1(y[i], p[i]))
    boot['diff'].append(boot[MAIN][-1] - boot['released'][-1])
for row in rows:  # each test F1 on the training labels with its interval
    row['F1 lo'], row['F1 hi'] = np.quantile(boot[row['classifier']],
                                             [0.025, 0.975])
CLF = pd.DataFrame(rows)
say(f'{len(test):,} test rows (parameters: the trained part; the heads '
    f'also run the frozen {EMBEDDER}; F1 lo/hi: bootstrap interval of '
    f'F1 {TRAIN_LABEL})')
wide = CLF.round(3).rename(columns=lambda c: c.replace('_score', ''))
left = ['classifier', 'threshold', 'retained', 'params', 'ms_per_doc', 'MAE']
print(wide[left].to_string(index=False))
print(wide[[c for c in wide if c not in left[1:]]].to_string(index=False))
d_f1 = d2l.binary_f1(y, pred[MAIN]) - d2l.binary_f1(y, pred['released'])
lo, hi = np.quantile(boot['diff'], [0.025, 0.975])
acc = d2l.paired_bootstrap(correct[MAIN], correct['released'])
say(f'{MAIN} minus released, on {TRAIN_LABEL}: F1 {d_f1:+.3f} '
    f'[{lo:+.3f}, {hi:+.3f}] (paired bootstrap over rows); accuracy '
    f'{acc.mean:+.3f} [{acc.ci[0]:+.3f}, {acc.ci[1]:+.3f}]')
R['classifiers'] = CLF.drop(columns='ms_per_doc').to_dict('records')
R['f1_diff'] = [d_f1, lo, hi]
```

测试行在 2,000 行中只有 36 个正例（positive example），因此每个 F1 都带着一个
两侧大约宽 0.12 的区间，这张表必须连同它一起读。
对照 Qwen 的标签，回归头达到 F1 0.44，逻辑头
0.56；它们的区间重叠，我们不对它们排序。哈希袋
明显更差，为 0.26。ROC 曲线下面积只问正例是否得分高于负例（negative example），更容易读：三个嵌入分类器都达到大约 0.98，袋为 0.90。我们的头中经过训练的
部分是冻结的 0.6B 参数嵌入器之上的 1,025 个数；袋的 6,700 万参数几乎全是它的哈希表（hash table）；
已发布分类器的 1.09 亿是一个冻结编码器和一个小头。
嵌入器是慢的部分，在 GPU 上每份文档几毫秒，并且是
已发布分类器较小编码器的数倍。

要紧的比较是我们的头对照已发布分类器。测试行上的成对自助法（bootstrap）给出 F1 差 $-0.02$，区间从 $-0.14$ 到 $+0.09$，准确率（accuracy）没有差别。在 Qwen 的
标签上，在 Llama 标签上训练的分类器与在
Qwen 标签上训练的一样好，这正是共享排序所预言的：每个阈值吸收其
标注器的量表。在 Llama 的标签上，已发布分类器领先（F1
0.54 对 0.42），正如它在自己学会的标签上应当如此。

### 标签噪声与 F1 上限（Label Noise and the F1 Ceiling）
:label:`subsec_lm_quality_ceiling`

任何分类器在这些标签上能打到多高？标签是有噪声的，一个
知道真相的分类器，仍会在标注器出错的地方被判错。两段简短推导把这一点说精确。

用 $\pi$ 表示正标签的份额，$\textrm{TPR}$ 表示分类器保留的正例份额（其召回率（recall），真正例率（true positive rate, TPR）），$\rho$ 表示它保留的全部文档份额，即*保留比例*（retained fraction）。被保留的正例占
全部文档的份额 $\pi\,\textrm{TPR}$，因此精确率（precision）是
$\pi\,\textrm{TPR}/\rho$，精确率 $P$ 与召回率
$R$ 的调和平均（harmonic mean）简化为

$$
\textrm{F1} = \frac{2PR}{P + R}
= \frac{2\,(\pi\,\textrm{TPR}/\rho)\,\textrm{TPR}}{\textrm{TPR}\,(\pi + \rho)/\rho}
= \frac{2\pi\,\textrm{TPR}}{\pi + \rho}.
$$
:eqlabel:`eq_lm_quality_f1_retention`

F1 只通过召回率和保留比例依赖于阈值。在固定召回率下，过滤器保留得越多它越低，而一个
过滤器能做到的最好，是恰好保留正例，$\rho = \pi$ 且
$\textrm{TPR} = 1$。

现在设每份文档有一个真实标签 $y^*$，以概率
$\pi^*$ 为正，并设标注器以概率 $\eta$ 在任一
方向翻转它，且与文档独立。一个完美预测 $y^*$ 的分类器保留真正例，其中份额 $1 - \eta$ 带着
正标签，因此它对照标签的精确率是 $1 - \eta$。它的召回率
是属于真正例的正标签份额：

$$
R_{\max} = \frac{\pi^*(1-\eta)}{\pi^*(1-\eta) + (1-\pi^*)\,\eta},
\qquad
\textrm{F1}_{\max} = \frac{2\,(1-\eta)\,R_{\max}}{(1-\eta) + R_{\max}}.
$$
:eqlabel:`eq_lm_quality_f1_ceiling`

没有分类器能对照这些标签做得更好：翻转不依赖于
文档，因此文档中没有任何东西能预测它们。召回率是
稀有类受苦的地方。它的分母把被翻成正的负例
$(1-\pi^*)\eta$ 加到真正例 $\pi^*(1-\eta)$ 上，而当
正例占文档的 1% 时，0.5% 的翻转率已经使正标签的三分之一成为任何分类器都找不到的被翻转负例。

要使用上限，我们需要 $\eta$。同一批文档的两次标注若
独立、对称且以同一速率翻转，则以概率 $d = 2\eta(1-\eta)$ 不一致，因此 $\eta = (1 - \sqrt{1 - 2d})/2$，而
观测到的正例份额 $\pi^*(1 - 2\eta) + \eta$ 随后给出 $\pi^*$。
同一模型做出一个在任何估计之前就能核验的预言：
两次标注有相同的期望正例份额。我们有两个
第二次标注的候选，该检查对两者都适用。Llama 的
标签以很大差距未通过它，正例 9.1% 对 Qwen 的 1.4%，这是
量表之差而不是噪声之差。Qwen 自己在测试行上先写理由的
回答也未通过它，不那么明显：正例 1.05%
对数字协议下的 1.80%。因此该单元从它们算出的上限，是在一个我们的数据并不支持的对称模型下的值，我们把它放在一个不需要噪声模型的数字旁边来读：一种协议对照另一种协议打分的
F1。对称估计也是
乐观的。一个模型的两种协议共有的错误对它不可见，
因此真实上限更低。因此，一个高于上限的分类器会是
警告信号：它意味着翻转确实依赖于文档，并且
分类器学会了其标注器的系统性错误。

该单元在 50 个阈值处核验恒等式，并对照一百万份文档的模拟核验上限，然后估计 $\eta$ 和上限。

```{.python .input #quality-filtering-ceiling}
%%tab pytorch
def f1_ceiling(pi, eta):
    """F1 against noisy labels of a perfect classifier of the true label:
    precision 1 - eta, recall pi(1 - eta) / (pi(1 - eta) + (1 - pi) eta)."""
    p = 1 - eta
    r = pi * (1 - eta) / (pi * (1 - eta) + (1 - pi) * eta)
    return 2 * p * r / (p + r)

s, y = SCORES[MAIN]['test'], test[TRAIN_LABEL].to_numpy() >= THRESH_LABEL
gap = 0.0
for t in np.quantile(s, np.linspace(0.02, 0.98, 50)):  # D1, the identity
    pred = s >= t
    pi, rho, tpr = y.mean(), pred.mean(), pred[y].mean()
    gap = max(gap, abs(d2l.binary_f1(y, pred) - 2 * pi * tpr / (pi + rho)))
print(f'F1 = 2 pi TPR / (pi + rho) at 50 thresholds: largest gap {gap:.1e}')
assert gap < 1e-12

rng, n, rows = np.random.default_rng(0), 10**6, []
for eta in (0.02, 0.05, 0.10):  # D2: closed form against simulation
    pi_true = 0.0926  # the released classifier card's share of scores >= 3
    truth = rng.random(n) < pi_true
    noisy = truth ^ (rng.random(n) < eta)
    prec, rec = noisy[truth].mean(), truth[noisy].mean()
    r_cf = pi_true * (1 - eta) / (pi_true * (1 - eta) + (1 - pi_true) * eta)
    se_p, se_r = (math.sqrt(v * (1 - v) / k) for v, k in (
        (1 - eta, truth.sum()), (r_cf, noisy.sum())))
    ok = abs(prec - (1 - eta)) < 3 * se_p and abs(rec - r_cf) < 3 * se_r
    rows.append(dict(eta=eta, closed_form=f1_ceiling(pi_true, eta),
                     simulated=2 * prec * rec / (prec + rec), within_3se=ok))
print(pd.DataFrame(rows).round(4).to_string(index=False))
assert all(r['within_3se'] for r in rows)

# the second annotation: the same labeller's justification-first scores
q1, q2 = dq >= THRESH_LABEL, jq >= THRESH_LABEL  # on the test rows
def implied(i):
    """eta from the disagreement d = 2 eta (1 - eta), the true prior from
    the observed one, and the ceiling they give."""
    d = np.mean(q1[i] != q2[i])
    eta = (1 - math.sqrt(max(1 - 2 * d, 0))) / 2
    pi_obs = np.mean(np.r_[q1[i], q2[i]])
    pi_true = (pi_obs - eta) / (1 - 2 * eta)
    return eta, f1_ceiling(pi_true, eta)
eta, ceil = implied(np.arange(len(q1)))
rng = np.random.default_rng(0)
boot = np.array([implied(rng.integers(len(q1), size=len(q1)))
                 for _ in range(1000)])
(eta_lo, ceil_lo), (eta_hi, ceil_hi) = np.quantile(boot, [0.025, 0.975], 0)
say(f'the two protocols disagree on {np.mean(q1 != q2):.4f} of '
    f'{len(q1):,} test rows: eta {eta:.4f} [{eta_lo:.4f}, {eta_hi:.4f}], '
    f'ceiling F1 {ceil:.3f} [{ceil_lo:.3f}, {ceil_hi:.3f}]')
p_q, p_l = (np.mean(ANNOT[c].to_numpy() >= THRESH_LABEL)
            for c in ('qwen_score', 'llama_score'))
say('equal symmetric noise implies equal shares of positives; '
    f'Qwen3.8-27B {p_q:.3f} against Llama-3-70B {p_l:.3f}; on the test '
    f'rows, digit protocol {q1.mean():.4f} against justification first '
    f'{q2.mean():.4f}')
up, down = int((q1 & ~q2).sum()), int((~q1 & q2).sum())
n_dis = up + down  # two-sided binomial test of an even split
p_split = min(1.0, 2 * sum(math.comb(n_dis, k) for k in range(
    min(up, down) + 1)) / 2**n_dis)
say(f'of the {n_dis} disagreements, {up} have digits >= 3 and justification '
    f'first < 3, {down} the reverse: an even split gives one this uneven '
    f'with probability {p_split:.4f}')
pp_f1 = lambda i: 2 * np.sum(q1[i] & q2[i]) / (q1[i].sum() + q2[i].sum())
rng2 = np.random.default_rng(1)
pp_lo, pp_hi = np.quantile([pp_f1(rng2.integers(len(q1), size=len(q1)))
                            for _ in range(1000)], [0.025, 0.975])
PP_F1 = pp_f1(np.arange(len(q1)))
say(f'one protocol scored against the other (no noise model): F1 2 x '
    f'{int(np.sum(q1 & q2))} / ({int(q1.sum())} + {int(q2.sum())}) = '
    f'{PP_F1:.3f} [{pp_lo:.3f}, {pp_hi:.3f}]')
f1s = CLF.set_index('classifier')[f'F1 {TRAIN_LABEL}']
say('measured test F1:', ', '.join(f'{m} {v:.3f}' for m, v in f1s.items()),
    '| all below the symmetric-model ceiling:', bool((f1s < ceil).all()),
    '| all below the protocol F1:', bool((f1s < PP_F1).all()))
R['ceiling'] = dict(identity_gap=gap, simulation=rows,
                    eta=[eta, eta_lo, eta_hi], f1=[ceil, ceil_lo, ceil_hi],
                    second='justification first', below=bool((f1s < ceil)
                                                             .all()))
```

恒等式成立到舍入误差，闭式（closed form）在三个噪声水平上与
模拟一致。两种协议在 2,000 行测试行中的 19 行上不一致，在对称模型下这给出 $\eta \approx 0.005$
以及大约 0.80 的上限 F1，区间从 0.68 到 0.89。
这些不一致本身拒绝那个模型。在 19 行中的 17 行，数字
协议打出 3 或更高，而先写理由的协议更低；若两个方向同样可能，至少这样不均匀的一次划分出现的概率
不到千分之一。不需要噪声模型的数字来自
前面打印的两种协议的交叉表：数字协议下 36 个正例，先写理由协议下 21 个，两者之下 19 个。
因此一种协议对照另一种打分达到 F1
$2 \cdot 19 / (36 + 21) \approx 0.67$，它说出当以第二种方式提问时，Qwen3.8-27B
把自己的标签复现得有多好。四个分类器
都低于 0.80，它们的 F1 值 0.26 到 0.56 也低于 0.67，
尽管逻辑头的区间达到 0.68，并不排除它。标签噪声因此解释了分类器错误的一部分，
而只有 36 个正例时，对它的任何估计都不精确。一道练习要求
非对称噪声下的上限。

## 选择阈值（Choosing a Threshold）
:label:`subsec_lm_quality_threshold`

阈值把得分变成决定，而正确的那个取决于
语料用来做什么。在验证行上，$t^*$ 最大化 F1，它
同等权衡精确率和召回率。透过
:eqref:`eq_lm_quality_f1_retention` 来读，每个阈值也是一个保留
比例，而保留比例是一次预训练运行所关心的：
乘以爬取的规模，它给出留下来可供训练的词元。一次
受数据限制的运行——否则它会重复其词元
（:numref:`sec_lm_budgets`）——应当保留更多并接受更低的精确率。一次
受计算限制的运行——反正永远不会读完其全部数据——可以
负担高阈值，并把步数花在最好的文档上。该单元
在测试行上对照保留比例画出精确率、召回率和 F1，把每个分类器的 $t^*$ 换成它保留的流文档
和词元份额，并扫过回归头的切分。

```{.python .input #quality-filtering-threshold}
%%tab pytorch
fig, axes = d2l.plt.subplots(1, 3, figsize=(10, 3), sharey=True)
y = test[TRAIN_LABEL].to_numpy() >= THRESH_LABEL
rho_max = max(np.mean(SCORES[m]['test'] >= T_STAR[m]) for m in SCORES)
xmax = min(1.0, max(0.4, rho_max + 0.1))  # every t* marker in view
curves = {}
for m in ('regression head', 'hashed bag', 'released'):
    s = SCORES[m]['test']
    ts = np.quantile(s, np.linspace(0.01, 0.995, 120))
    pred = s[None] >= ts[:, None]
    tp = (pred & y).sum(1)
    curves[m] = dict(rho=pred.mean(1), precision=tp / np.maximum(
        pred.sum(1), 1), recall=tp / y.sum(),
        f1=2 * tp / (y.sum() + pred.sum(1)))
for ax, metric in zip(axes, ('precision', 'recall', 'f1')):
    d2l.plot([c['rho'] for c in curves.values()],
             [c[metric] for c in curves.values()], 'retained fraction',
             metric if metric != 'f1' else 'F1', legend=list(curves)
             if metric == 'recall' else None, xlim=[0, xmax], axes=ax,
             fmts=('-', '--', ':'), legend_loc='lower right')
    for i, m in enumerate(curves):  # each classifier's t*, chosen on val
        s = SCORES[m]['test'] >= T_STAR[m]
        v = dict(precision=y[s].mean(), recall=s[y].mean(),
                 f1=d2l.binary_f1(y, s))[metric]
        ax.plot(s.mean(), v, 'o', color=f'C{i}')
d2l.plt.show()

tokens = S.token_count.to_numpy()  # GPT-2 tokens, as released
print(f'on the {len(S):,}-document stream (FineWeb-Edu kept 7.26% of this '
      'dump):')
rows = []
for m in ('regression head', 'logistic head', 'hashed bag', 'released'):
    keep = SCORES[m]['stream'] >= T_STAR[m]
    rows.append(dict(classifier=m, documents=keep.mean(),
                     tokens=tokens[keep].sum() / tokens.sum()))
keep = np.round(np.clip(SCORES['released']['stream'], 0, 5)) >= 3
rows.append(dict(classifier='released, int_score >= 3 (FineWeb-Edu)',
                 documents=keep.mean(), tokens=tokens[keep].sum()
                 / tokens.sum()))
RETAIN = pd.DataFrame(rows)
print(RETAIN.round(4).to_string(index=False))
yt = test[TRAIN_LABEL].to_numpy() >= THRESH_LABEL
rows = []  # the cut on our head's predicted score: what it keeps and finds
for t in sorted({1.0, 1.5, 2.0, 2.5, 3.0, round(T_STAR[MAIN], 3)}):
    keep, pred = SCORES[MAIN]['stream'] >= t, SCORES[MAIN]['test'] >= t
    rows.append(dict(cut=t, documents=keep.mean(),
                     tokens=tokens[keep].sum() / tokens.sum(),
                     precision=yt[pred].mean() if pred.any() else np.nan,
                     recall=pred[yt].mean(), F1=d2l.binary_f1(yt, pred)))
SWEEP = pd.DataFrame(rows)
say(f'{MAIN}, keep a document whose predicted score is at least the cut '
    f'(t* = {T_STAR[MAIN]:.3f}); stream shares, test precision and recall '
    f'against {TRAIN_LABEL} >= {THRESH_LABEL}:')
print(SWEEP.round(4).to_string(index=False))
print(f'of 1e12 tokens of such a dump, {MAIN} keeps about '
      f'{1e12 * RETAIN.tokens[0]:.2g}')
R['retention'] = RETAIN.to_dict('records')
R['sweep'] = SWEEP.to_dict('records')
```

先看保留份额。FineWeb-Edu 自己的规则——已发布
分类器四舍五入后的得分至少为 3——保留我们流中 7.1% 的文档
和大约 10% 的词元，接近 FineWeb-Edu 从整份转储
保留的 7.26% 文档。我们的头在 $t^*$ 处保留大约 3% 的文档和
大约 5% 的词元，大约是 FineWeb-Edu 词元的一半。这是
更严量表在起作用：得分 3 在 Qwen 的量表上比在 Llama 的量表上稀有数倍，寻找它的过滤器保留得更少。词元份额超过
文档份额，因为被保留的文档比平均更长。

扫掠展示这一权衡。在 1.5 处切分保留 5% 的文档并找到
92% 的教育性测试行，精确率为 0.27；$t^*$ 保留 3%，召回率
0.67；在 2.0 处切分保留 0.3%，精确率 0.64，但只找到
正例的五分之一。在 2.5 及以上，头什么也不保留，原因
就是我们在 $t^*$ 处遇到的：它的预测从未达到标签自己的
阈值。在这样一万亿词元的转储中，$t^*$ 保留大约 500 亿。
需要更多词元的运行把切分下移，并接受它加上的大部分，按评分细则，并不是教育性的。

因此清单存储得分，而不是决定。`lm-c1-docs-v1`
把每份爬取文档的预测得分记到三位小数，阈值是其阶段的一个参数，因此 :numref:`sec_lm_data_mixtures` 可以
把得分的各带作为分开的来源来加权，而不必再次给任何东西打标签。

## 审计去掉（Auditing Removals）
:label:`subsec_lm_quality_audit`

一个去掉 97% 文档的过滤器，会去掉某些种类的页面
多于其他种类，审计询问是哪些。它有两部分：一张按组的去掉率表，每组带一个区间，以及对被去掉
文档的阅读。我们形成三种分组。国家代码域（.uk、.au、.in 以及
其他，对照 .com）是英语多样性的一个代理（proxy），并且是弱的：
许多英国写作住在 .com 上，而 .in 域说出站点在何处
注册，而不是谁写了它。宿主类别按名称上的规则，把宿主分进 edu_gov、wiki、forum、news、blog、shop 和 other。六种
FineWeb-2 语言只在规则下进入，因为分类器是在英语上训练的，对泰语无话可说。这一切都在 FineWeb 的输出上测量，因此审计看不见 FineWeb 自己的过滤器和
去重（deduplication）在抽出流之前去掉了什么。

区间需要小心。来自同一站点的文档彼此相似：它们共享
模板、作者和主题，过滤器倾向于对它们做出同样决定。一个
对文档再抽样的自助法，把一个站点的 3,000 页当作 3,000 个
样本，并报告一个远过窄的区间。`audit_removals` 在每组内对
整个注册域再抽样，即*聚类自助法*（cluster bootstrap），并把
不足 100 份文档或不足 10 个域的组标为太少而无法
报告。

```{.python .input #quality-filtering-audit-def}
%%tab pytorch
#@save
def audit_removals(df, keep, by, ref=None, n_boot=2000, cluster=None,
                   seed=0):
    """Removal rate per group of df[by] with a 95% percentile bootstrap
    interval, resampling whole clusters (df[cluster], e.g. the registered
    domain; each row its own cluster if None) within each group; with ref,
    the difference of each group's rate to ref's and its interval. keep is
    a boolean array or a column name. Groups with fewer than 100 rows or
    10 clusters are marked too_few."""
    removed = ~np.asarray(df[keep] if isinstance(keep, str) else keep,
                          dtype=bool)
    groups = df[by].to_numpy()
    clusters = (df[cluster].to_numpy() if cluster is not None
                else np.arange(len(df)))
    rng, reps, rows = np.random.default_rng(seed), {}, []
    for g in sorted(set(groups)):
        m = groups == g
        cl = pd.factorize(clusters[m])[0]
        G = cl.max() + 1
        r = np.bincount(cl, removed[m], G)
        n = np.bincount(cl, minlength=G)
        draws = rng.integers(G, size=(n_boot, G))
        reps[g] = r[draws].sum(1) / n[draws].sum(1)
        lo, hi = np.quantile(reps[g], [0.025, 0.975])
        rows.append(dict(group=g, n=int(m.sum()), n_clusters=int(G),
                         removal=r.sum() / n.sum(), lo=lo, hi=hi))
    out = pd.DataFrame(rows)
    if ref is not None:
        base = out.set_index('group').removal[ref]
        out['diff'] = out.removal - base
        d = np.array([np.quantile(reps[g] - reps[ref], [0.025, 0.975])
                      for g in out.group])
        out['diff_lo'], out['diff_hi'] = d[:, 0], d[:, 1]
    out['too_few'] = (out.n < 100) | (out.n_clusters < 10)
    return out
```

该单元对流应用三种决定：仅规则、仅我们的
分类器在 $t^*$ 处，以及两者。对每一组它报告去掉
率及其相对参照组的差——国家代码的参照是 .com，宿主类别的参照是 “other”——并带一个聚类自助法区间。它
在流的两半上重复审计，按注册域划分，使
没有站点出现在两半中，并且只在其符号在两半中相同
时保留一项发现。受检验的主张正是审计存在的理由：组合过滤器以一个超出区间、不同于参照的速率去掉某一组，并且分类器在规则之外对这一
差有贡献。第二部分从仅分类器
实验臂（arm）读出。在 FineWeb 的输出上，规则去掉得如此之少，以至于仅分类器
臂和组合臂几乎重合。

为什么有人该关心哪些组失去更多？一个以分类器得分为键的过滤器，按构造就是一次协变量偏移（covariate shift）：它改变
模型训练所用输入的分布，朝向分类器被训练去偏好的任何东西（:numref:`sec_environment-and-distribution-shift`）。
Gururangan 等人（2022）发现，GPT-3 所用的过滤器——一个被训练去把策展文本与随机网页区分开的分类器——偏好来自
更大、更富裕、更城市化地区的美国高中报纸的文章。Dodge 等人（2021）发现，C4 的禁用词表不成比例地去掉了
非洲裔美国人和西班牙裔对齐英语中的文本，以及提到男同性恋和女同性恋者的文本。两个过滤器都不是
为此设计的。两者都这样做了，因为它们的质量观念是从
并非均匀抽自写作之人的文本中学会的。

```{.python .input #quality-filtering-audit}
%%tab pytorch
CCTLDS = ('.com', '.uk', '.au', '.ca', '.in', '.ng', '.za', '.ph', '.ie',
          '.nz')
S['domain'] = S.url.map(d2l.registered_domain)
S['cctld'] = S.url.map(d2l._cctld)
S['host_class'] = S.url.map(d2l.host_class)
assert S.groupby('domain').half.nunique().max() == 1  # halves share no domain
S['keep_heur'] = ~S.codes.map(bool)
S['keep_clf'] = SCORES[MAIN]['stream'] >= T_STAR[MAIN]
S['keep_both'] = S.keep_heur & S.keep_clf
ARMS = {'heuristics': 'keep_heur', 'classifier': 'keep_clf',
        'both': 'keep_both'}
say('stream halves:', S.half.value_counts().sort_index().to_dict(),
    '| removal rates:', {a: round(float(1 - S[k].mean()), 3)
                         for a, k in ARMS.items()})

def audit(df):
    """The two groupings and three arms on df, one long table."""
    out = []
    for by, ref, sub in (('cctld', '.com', df[df.cctld.isin(CCTLDS)]),
                         ('host_class', 'other', df)):
        for arm, keep in ARMS.items():
            t = d2l.audit_removals(sub, keep, by, ref=ref, cluster='domain')
            out.append(t.assign(grouping=by, arm=arm,
                                ref=t.group == ref))
    return pd.concat(out, ignore_index=True)

AUDIT = {'all': audit(S)} | {h: audit(S[S.half == h]) for h in 'AB'}
full = AUDIT['all']
show = full[~full.ref & ~full.too_few]
for h in 'AB':
    other = AUDIT[h].set_index(['grouping', 'group', 'arm'])
    key = list(zip(show.grouping, show.group, show.arm))
    show = show.assign(**{f'diff_{h}': other['diff'].reindex(key).to_numpy(),
                          f'too_few_{h}': other.too_few.reindex(
                              key).to_numpy()})
show = show.assign(same_sign=np.sign(show.diff_A) == np.sign(show.diff_B))
cols = ['grouping', 'group', 'arm', 'n', 'n_clusters', 'removal', 'diff',
        'diff_lo', 'diff_hi', 'diff_A', 'diff_B', 'same_sign']
print(show[cols].round(3).rename(columns={'n_clusters': 'domains',
                                          'same_sign': 'same'})
      .to_string(index=False))
few = full[full.too_few & (full.arm == 'both')].group.tolist()
print('too few (under 100 documents or 10 domains):', ', '.join(few) or '-')

beyond = show[(show.arm == 'both') & ((show.diff_lo > 0) |
                                      (show.diff_hi < 0))]
clf = show[show.arm == 'classifier'].set_index(['grouping', 'group'])
c4 = [(g, b) for g, b in zip(beyond.grouping, beyond.group)
      if (clf.diff_lo[(g, b)] > 0 or clf.diff_hi[(g, b)] < 0) and
      clf.same_sign[(g, b)] and beyond.set_index(['grouping', 'group'])
      .same_sign[(g, b)]]
say('groups whose combined removal rate differs from the reference '
    'beyond its interval, with the classifier-only interval excluding 0 '
    'and the same sign in both halves:',
    ', '.join(f'{g}={b}' for g, b in c4) or 'none')

fig, (ax1, ax2) = d2l.plt.subplots(1, 2, figsize=(10, 3.5),
                                   gridspec_kw=dict(width_ratios=(2.2, 1)))
groups = show[show.arm == 'both'].group.tolist()
series = {}
for arm in ARMS:
    t = show[show.arm == arm].set_index('group').reindex(groups)
    series[arm] = (100 * t['diff'], 100 * t.diff_lo, 100 * t.diff_hi)
d2l.plot_intervals(groups, series, 'group (country-code domain or host '
                   'class)', 'removal rate minus reference (pp)',
                   reference=0, axes=ax1)
d2l.plot_intervals(list(LANG_TABLE.language), {'heuristics': (
    100 * LANG_TABLE.rate, 100 * LANG_TABLE.lo, 100 * LANG_TABLE.hi)},
    'FineWeb-2 language', 'removal rate (%)', axes=ax2)
d2l.plt.show()
R['audit'] = dict(table=show[cols].to_dict('records'), too_few=few,
                  c4_groups=[f'{g}={b}' for g, b in c4],
                  halves=S.half.value_counts().sort_index().to_dict())
```

总体比率框住其余一切：规则去掉流的 1.6%，
分类器去掉 97.2%。有两组通过每一项检验。分类器去掉 .au
页面的比率比 .com 页面高 1.9 个百分点，区间从 0.9 到
2.7 个百分点，并且在两半中符号相同；去掉 shop 宿主的比率比其他宿主高 2.6
个百分点。两个百分点的差比它看起来更要紧，因为到达语料的是过滤器保留的东西：大约 3% 的
.com 页面对照大约 1% 的 .au 页面，544 中的 6 页，因此澳大利亚站点
以大约 .com 站点三分之一的比率进入语料。六页
很少，因此三分之一是一个粗略数字；差上的区间才是
测得的陈述。商店是评分细则按写下的方式在工作，因为产品页几乎教不了什么。规则有一项自己的发现：它们去掉新闻页的频率比其他页低 1.4 个百分点，在
两半中都如此。其他国家代码显示出区间包含
零的差，而 .ie、.ng、.ph 和 wiki 宿主太少而无法报告。这些数据
不能说出 .au 为何不同。国家代码是弱代理，这项发现
是去阅读 .au 去掉的理由，而不是关于澳大利亚英语的结论。

比率说出每组失去多少，而不是这些失去是否是错误。为此，必须有人阅读被去掉的页面。我们抽出 100 份我们的
分类器去掉而规则保留的文档，全部得分在 $t^*$ 的 0.3 以内，
那里错误最可能发生，以及 100 份规则去掉的文档，无论
分类器如何决定。标签不来自人。它们再次来自
Qwen3.8-27B，这次作为打开推理的评判者，在一份两行评分细则下，该细则问的是与训练评分细则不同的问题：
读者会不会希望这一页出现在一份通用训练语料里？
推理没有预算。比如说一千个词元的预算，可能在
模型想到一半时停下它，并迫使它给出尚未达到的裁决，因此每份回复最多可以使用 16,384 词元上下文中的 12,000 个词元；实际上回复
很短，没有一份被截断。与标注器不同，评判者每台服务器一次接受十个
请求，这使审阅更快，但不能
复现到比特：组成批量会改变算术，如我们上面所见，
因此再生成的审阅可以改变接近平局的页面的裁决。
审阅并不独立于它所检查的过滤器，因为同一模型写下了
训练标签，而对同样 200 页的人工阅读会是
更强的检验。该单元报告每一臂被标为 “drop” 的份额，即
*去掉精确率*（removal precision），带一个 Wilson 区间（Wilson interval），并打印其中五页。

```{.python .input #quality-filtering-review}
%%tab pytorch
REMOVAL_RUBRIC = (  # what the review labels mean (two lines)
    'keep: a reader would want this page in a general-purpose training '
    'corpus (informative, coherent prose, code or data, in any register).\n'
    'drop: spam, boilerplate, link or product lists, machine-generated or '
    'broken text, or nothing a reader could learn from.')
rng = np.random.default_rng(0)
near = np.abs(SCORES[MAIN]['stream'] - T_STAR[MAIN]) <= 0.3
arms = {  # the stream passed FineWeb's rules, so few documents fail ours,
    # and of those the classifier keeps few: the second arm takes them all
    'classifier only': np.flatnonzero(S.keep_heur & ~S.keep_clf & near),
    'heuristics': np.flatnonzero(~S.keep_heur)}
picked = {a: np.sort(rng.choice(i, min(100, len(i)), replace=False))
          for a, i in arms.items()}
say('removed-document pools:', {a: len(i) for a, i in arms.items()},
    '| reviewed:', {a: len(i) for a, i in picked.items()})
REVIEW = pd.concat([S.iloc[i].assign(arm=a) for a, i in picked.items()],
                   ignore_index=True)
REVIEW['score'] = np.concatenate([SCORES[MAIN]['stream'][i]
                                  for i in picked.values()])
LABELS_KEY = 'lm-data-removal-labels-v1'
RUBRIC_SHA = hashlib.sha256(REMOVAL_RUBRIC.encode()).hexdigest()
REVIEW_ASK = (  # the judge's instruction; the document follows it
    'A quality filter removed the web page below from a corpus for '
    'pretraining a language model. Decide with this rubric whether the '
    'page should have been kept:\n\n' + REMOVAL_RUBRIC + '\n\nAnswer with '
    'one line of JSON and nothing else: {"label": "keep" or "drop", '
    '"rationale": "<one sentence>"}\n\nThe page (its first 3,000 '
    'characters):\n\n')

def judge_removals(urls, docs, per_server=10):
    """The judge's label and rationale for each of docs: thinking on,
    greedy, at most JUDGE_MAX_TOKENS new tokens, no reasoning budget."""
    import threading
    gates = [threading.Semaphore(per_server) for _ in urls]
    def one(i):
        body = dict(model=LABELLER, temperature=0, seed=0,
                    max_tokens=JUDGE_MAX_TOKENS,
                    messages=[{'role': 'user', 'content': REVIEW_ASK +
                               docs.text.iloc[i][:3000]}],
                    chat_template_kwargs={'enable_thinking': True})
        with gates[i % len(urls)]:
            d = d2l._vllm_post(urls[i % len(urls)], '/chat/completions',
                               body, timeout=3600.0)
        c = d['choices'][0]
        text = (c['message'].get('content') or '').split('</think>')[-1]
        found = re.findall(r'\{[^{}]*\}', text)
        try:
            v = json.loads(found[-1])
            assert v['label'] in ('keep', 'drop')
        except (IndexError, ValueError, KeyError, AssertionError):
            v = dict(label=None, rationale=text[-300:])
        return dict(id=docs.id.iloc[i], label=v['label'],
                    rationale=str(v.get('rationale', '')),
                    finish=c['finish_reason'],
                    tokens=d['usage']['completion_tokens'])
    with concurrent.futures.ThreadPoolExecutor(per_server * len(urls)) as ex:
        return pd.DataFrame(list(ex.map(one, range(len(docs)))))

if 'removal-labels' in RERUN:
    t0 = time.time()
    got = with_servers(lambda urls: judge_removals(urls, REVIEW))
    print(f'judged {len(got)} removals in {time.time() - t0:.0f} s; reply '
          f'tokens median {got.tokens.median():.0f}, largest '
          f'{got.tokens.max()}; cut off {(got.finish == "length").sum()}, '
          f'without a label {got.label.isna().sum()}')
    assert got.label.notna().all(), 'a reply without a verdict'
    got = got.assign(labeller=f'{LABELLER}@{pins[LABELLER]} thinking, '
                     f'max_tokens {JUDGE_MAX_TOKENS}',
                     rubric_sha256=RUBRIC_SHA)
    d2l.lm_save_rerun(ARTIFACTS['removal-labels'][1], lambda f:
                      d2l.write_jsonl(f, json.loads(got.to_json(
                          orient='records'))))
if LABELS_KEY not in d2l.DATA_HUB and 'removal-labels' not in RERUN:
    print(f'{LABELS_KEY} not registered: removal precision pending')
    R['review'] = None
else:
    labels = d2l.read_jsonl(d2l.lm_artifact(
        LABELS_KEY, ARTIFACTS['removal-labels'][1]
        if 'removal-labels' in RERUN else None))
    assert (labels.rubric_sha256 == RUBRIC_SHA).all(), 'another rubric'
    REVIEW = REVIEW.merge(labels[['id', 'label', 'rationale', 'labeller']],
                          on='id', how='left', validate='1:1')
    assert REVIEW.label.notna().all(), (  # t* or the heads have changed
        f'{REVIEW.label.isna().sum()} sampled documents have no label: '
        'label the new sample and register it as the next version')
    rows = []
    for a, t in REVIEW.groupby('arm'):
        k = int((t.label == 'drop').sum())
        lo, hi = d2l.wilson_ci(k, len(t))
        rows.append(dict(arm=a, n=len(t), drop=k, precision=k / len(t),
                         lo=lo, hi=hi))
    PREC = pd.DataFrame(rows)
    say(f'labeller: {REVIEW.labeller.iloc[0]}; removal precision (share '
        'labelled "drop"):')
    print(PREC.round(3).to_string(index=False))
    for _, r in REVIEW.sample(5, random_state=0).iterrows():
        say(f'\n[{r.arm}, score {r.score:.2f}, label {r.label}] '
            f'{r.rationale}')
        print(textwrap.fill(r.text[:300].replace('\n', ' ') + ' …', 100,
                            initial_indent='  ', subsequent_indent='  '))
    print('\n' + ATTRIBUTION)
    say(f'judge replies: median {labels.tokens.median():.0f} tokens, largest '
        f'{labels.tokens.max()}, cut off at max_tokens '
        f'{(labels.finish == "length").sum()} of {len(labels)}')
    R['review'] = PREC.to_dict('records')
    R['review_judge'] = dict(labeller=REVIEW.labeller.iloc[0],
                             tokens_median=float(labels.tokens.median()),
                             tokens_max=int(labels.tokens.max()),
                             cut_off=int((labels.finish == 'length').sum()))
long = S[S.keep_heur & (S.text.str.len() >= 1500)]
R['opening'] = dict(low_score_id=long.id.iloc[int(np.argmin(
    SCORES[MAIN]['stream'][long.index]))])
if R['review'] is not None:
    kept = REVIEW[(REVIEW.label == 'keep') & (REVIEW.arm == 'classifier only')]
    R['opening']['kept_label_id'] = (kept.sort_values('score').id.iloc[0]
                                     if len(kept) else None)
```

两臂差别鲜明。在分类器靠近其阈值的去掉中，
评判者大约会丢掉十分之一（区间为 100 中的 6 到 19）；在规则的去掉中，大约 70%（区间 60% 到 78%）。靠近其阈值时，
分类器大多去掉一份通用语料会保留的页面，就像
本节开头的招聘指南。规则大多去掉
没有人会想念的页面，例如一条牛仔裤的产品描述，尽管
并不总是如此：一篇关于希腊神话人物厄律西克同的百科条目，以及一位
按摩治疗师的职业简介，被规则去掉，并被判定
值得保留。分类器正在做它被训练去做的事。它寻找
教小学生的页面，按那份评分细则，它去掉的页面是
正确地去掉的；评判者的评分细则更宽。0.11 与
0.70 之间的差距，是两种质量定义之间的差距，在它们之间做选择
是关于语料的决定，而不是关于分类器的决定。

最后的比较把我们的分类器和已发布分类器并排放在
整条流上，各自在自己的阈值处。

```{.python .input #quality-filtering-agree-stream}
%%tab pytorch
a = SCORES[MAIN]['stream'] >= T_STAR[MAIN]
b = SCORES['released']['stream'] >= T_STAR['released']
k, (k_lo, k_hi) = kappa_ci(a, b)
say(f'on the stream, {MAIN} and the released classifier keep '
    f'{a.mean():.3f} and {b.mean():.3f}; they agree on '
    f'{np.mean(a == b):.3f} of the documents, Cohen\'s kappa {k:.3f} '
    f'[{k_lo:.3f}, {k_hi:.3f}]')
R['stream_kappa'] = [k, k_lo, k_hi]
```

它们分别保留 2.9% 和 3.6% 的文档，并在其中 96.7% 上一致，但这一一致的大部分是在两者都去掉的文档上。Cohen kappa 折扣掉
偶然期望的一致，大约是 0.47。两个测试 F1 相同的分类器选出明显不同的语料。

## 流水线中的过滤器（The Filter in the Pipeline）
:label:`subsec_lm_quality_pipeline`

过滤器作为 :numref:`sec_lm_crawl` 语料清单的两个阶段进入。`heuristics` 阶段去掉文档，并把每一份记到
第一条触发的规则上。`edu_score` 阶段什么也不去掉。它附上
得分，并把阈值、头的 SHA-256 和嵌入器的
修订作为参数记录下来，因此稍后的阶段，或一位读者，可以应用任何阈值，
并确切知道是哪个模型产出了这些得分。标志文件
`lm-c1-docs-v1` 对每份爬取文档持有其 id、其原因码和
其得分，没有文本。

```{.python .input #quality-filtering-c1}
%%tab pytorch
FLAGS_KEY = 'lm-c1-docs-v1'
HEAD_KEY, HEAD_FILE = 'lm-quality-head-v1', 'lm-quality-head-v1.npz'
head_arrays = {'weight.npy': reg_head.weight.detach().numpy()[0],
               'bias.npy': reg_head.bias.detach().numpy()}
head_bytes = {}
for k, v in head_arrays.items():
    buf = io.BytesIO()
    np.save(buf, v.astype(np.float32), allow_pickle=False)
    head_bytes[k] = buf.getvalue()
head_sha = hashlib.sha256(b''.join(head_bytes[k] for k in sorted(
    head_bytes))).hexdigest()  # of the registered file's exact weights
if C0_EMB is not None:
    with torch.no_grad():
        c0_score = reg_head(torch.tensor(C0_EMB, dtype=torch.float32)
                            )[:, 0].numpy()
else:  # the CPU path: the scores of the registered flags
    assert FLAGS_KEY in d2l.DATA_HUB and 'quality-flags' not in RERUN, (
        'c0 scores need c0 vectors: run once on a GPU')
    with gzip.open(d2l.lm_artifact(FLAGS_KEY), 'rt') as f:
        reg_rows = {r['id']: r for r in map(json.loads, f)}
    c0_score = np.array([reg_rows[d.id]['edu_score'] for d in C0])
    live = d2l.embed_docs([d.text for d in C0[:8]], EMBEDDER, MAX_LEN)
    with torch.no_grad():
        s8 = reg_head(torch.tensor(live, dtype=torch.float32))[:, 0].numpy()
    gap8 = np.abs(s8 - c0_score[:8]).max()
    print('live check on 8 c0 documents (CPU, fp32): largest score '
          f'difference to the registered flags {gap8:.3f}')
    assert gap8 <= 0.05, 'the registered flags come from other vectors'
FLAG_ROWS = [dict(id=d.id, codes=C0_CODES[d.id],
                  edu_score=round(float(v), 3)) for d, v in zip(C0, c0_score)]
kept = [d for d in C0 if not C0_CODES[d.id]]
first = collections.Counter(C0_CODES[d.id][0] for d in C0 if C0_CODES[d.id])
c0m = json.load(open(d2l.lm_artifact('lm-data-crawl-results-v1')))[
    'c0_manifest']
assert d2l.docs_hash(C0) == c0m['stages'][-1]['out_hash']
m = d2l.CorpusManifest('c1', c0m['sources'], c0m['stages'])
m.add_stage('heuristics', dict(cfg=d2l.GOPHER_CFG, charge='first rule'),
            len(C0), len(kept), first, d2l.docs_hash(C0), d2l.docs_hash(kept),
            impl='d2l.heuristic_filters')
m.add_stage('edu_score', dict(threshold=round(T_STAR[MAIN], 4),
                              head=MAIN, head_sha256=head_sha,
                              embedder=f'{EMBEDDER}@{pins[EMBEDDER]}',
                              max_len=MAX_LEN, labels=TRAIN_LABEL),
            len(kept), len(kept), {}, d2l.docs_hash(kept),
            d2l.docs_hash(kept), impl='d2l.embed_docs + linear head')
for s in m.stages[-2:]:
    say(json.dumps({k: s[k] for k in ('name', 'n_in', 'n_out', 'drops')}))
above = sum(C0_CODES[d.id] == [] and v >= T_STAR[MAIN]
            for d, v in zip(C0, c0_score))
say(f'c0 documents kept by the rules with edu_score >= t*: {above:,} of '
    f'{len(kept):,} (the flag keeps the score; the threshold is a '
    'parameter)')
if 'quality-flags' in RERUN:
    d2l.lm_save_rerun(ARTIFACTS['quality-flags'][1],
                      lambda f: d2l.write_docs(f, FLAG_ROWS))
elif C0_EMB is not None:  # GPU: live scores against the registered flags
    with gzip.open(d2l.lm_artifact(FLAGS_KEY), 'rt') as f:
        reg_rows = {r['id']: r for r in map(json.loads, f)}
    codes_same = all(reg_rows[r['id']]['codes'] == r['codes']
                     for r in FLAG_ROWS)
    diff = np.array([abs(reg_rows[r['id']]['edu_score'] - r['edu_score'])
                     for r in FLAG_ROWS])
    flip = sum((reg_rows[r['id']]['edu_score'] >= T_STAR[MAIN]) !=
               (r['edu_score'] >= T_STAR[MAIN]) for r in FLAG_ROWS)
    say(f'against {FLAGS_KEY}: reason codes '
        f'{"identical" if codes_same else "DIFFER"}; edu_score largest '
        f'difference {diff.max():.3f}; {flip} decisions '
        'flip (each within that difference of t*)')
    assert codes_same and diff.max() <= 0.01  # bf16 tolerance (spec)
    assert flip <= np.sum(np.abs(c0_score - T_STAR[MAIN]) <= diff.max())
R['c1_manifest'] = m.to_dict()
```

规则保留 3,288 份爬取文档中的 1,032 份，其中 20 份得分达到或
高于 $t^*$，大约 2%，与流一致。最后一个单元把本次运行算出的每一个
数字与已登记结果比较，并把清单和
头的权重与其已登记副本比较。

```{.python .input #quality-filtering-results}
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

RES_KEY, RES_FILE = ARTIFACTS['quality-results']
results = rounded(R)
blob = json.dumps(results, sort_keys=True, indent=1).encode('utf-8')
if 'quality-results' in RERUN:
    d2l.lm_save_rerun(RES_FILE, lambda f: pathlib.Path(f).write_bytes(blob))
    d2l.lm_save_rerun(HEAD_FILE, lambda f: d2l.lm_write_zip(f, head_bytes))
else:
    def comparable(x):
        """x without the perplexity results (GPU only) and the head's hash
        (the weights' last bits depend on the CPU's thread count; they are
        compared to 1e-5 below)."""
        if isinstance(x, dict):
            return {k: comparable(v) for k, v in x.items()
                    if k not in ('ppl', 'head_sha256')}
        return [comparable(v) for v in x] if isinstance(x, list) else x
    reg = json.load(open(d2l.lm_artifact(RES_KEY)))
    live, old = comparable(results), comparable(reg)
    a = d2l.json_agreement(live, old)
    same = old['c1_manifest'] == live['c1_manifest']
    say(f'against {RES_KEY}: {a["equal"]}/{a["values"]} values equal, '
        f'largest numeric difference {a["max_diff"]:.2g}; c1 manifest '
        f'{"identical" if same else "DIFFERS"}')
    ALLOWED = set()  # paths whose non-numeric values may differ: none
    bad = [k for k in a['mismatches'] + a['missing'] if k not in ALLOWED]
    for k in bad[:20]:
        print('  differs or one-sided:', '/'.join(map(str, k)))
    head = dict(np.load(d2l.lm_artifact(HEAD_KEY)))
    w_gap = np.abs(head['weight'] - head_arrays['weight.npy']).max()
    bits = reg['c1_manifest'] == results['c1_manifest']  # with the hash
    print(f'head weights against {HEAD_KEY}: largest difference {w_gap:.1e}'
          f' (bit-identical: {bits})')
    assert same and not bad and a['max_diff'] <= 0.005 and w_gap < 1e-5
```

本节的每一个过滤器去掉文档，都是因为它们不同于
某物：不同于英语功能词，不同于参照模型的训练
数据，不同于 Llama 或 Qwen 认为一位学校教师会使用的东西。留下来的
偏向标注员的口味。审计可以展示它偏向何处，但不能
说出在结果上训练的模型因此更好还是更差。那
需要除数据以外一切固定的训练运行，即
:numref:`sec_lm_data_mixtures` 的方法，其网页文本是按发布状态的 FineWeb-Edu，
由 Llama-3-70B 的标签过滤。

## 小结

质量过滤器决定模型从网页的哪一部分学习，并且它
遵循某人写下的质量定义：表面统计量上的规则，或一份由大模型应用、由小分类器
学会的评分细则。Gopher、C4 和 FineWeb 规则去掉我们爬取
文档的大约三分之二，并在其中大约 96% 上与 FineWeb 的代码一致。它们去掉每一份
汉语、日语和泰语文档——这些语言的词不用空格分隔——
而我们的词模式去掉每一份印地语文档。困惑度最低的文档是模板文本和机器写出的散文。Qwen3.8-27B 在 FineWeb-Edu 的评分细则下，从其下一个词元概率给
文档打分，使用一个远比 Llama-3-70B 更严的量表（在 3 或更高处大约 1.4% 对 9%），
却以同样方式给文档排序。冻结嵌入器上的线性头学会其
标签，大约与已发布分类器一样好。两者都停留在 Qwen 以第二种方式被提问时复现自己标签的大约 0.67 的 F1
之下。由于 $\textrm{F1} = 2\pi\,\textrm{TPR}/(\pi + \rho)$，阈值是
对保留比例的选择，此处大约是文档的 3%。一次对整个站点再抽样的审计发现，分类器更常去掉澳大利亚域和
商店，并且靠近其阈值时，它大多去掉一份通用语料会保留的页面。

## 练习

1. **一张卡片上的两个 F1 得分。** 已发布分类器的卡片报告
   F1 为 82%，“当用得分阈值 3 转换成二分类器（binary classifier）时”，以及一份分类报告，其中得分 5 的 F1 为 0.02。
    1. 解释为什么两者都可以为真，以及各自对把
       分类器在 3 处用作过滤器说出了什么。
    1. 卡片在其 46,867 行留出集上的混淆矩阵有这些
       行——真实得分 0 到 5——和这些列——预测得分 0 到 5：
       (2791, 2858, 45, 0, 0, 0)、(919, 22343, 3180, 69, 1, 0)、
       (3, 3225, 6330, 757, 7, 0)、(1, 66, 1473, 1694, 173, 0)、
       (0, 4, 98, 420, 283, 2)、(0, 0, 18, 85, 21, 1)。计算正类“得分至少 3”的 F1。对两个类别的哪一种平均
       给出 82%？
    1. [code] 我们的测试行抽自这一留出集。计算已发布
       分类器在其四舍五入得分 3 处对照 Llama 标签的 F1，并
       把它与表中 $t^*$ 处的 0.54 比较。两者为何不同？
   :exlabel:`ex_lm_quality-card`

1. **回归上的阈值。**
    1. 为什么在测试行上最大化 F1 的阈值处的 F1，是部署时 F1 的一个乐观估计？说出两种避免
       该偏差的办法。
    1. 在一个头无法区分的文档中，份额 $q$ 被
       标为 3，其余为 1。证明在它们上面最小化期望平方误差的预测是 $1 + 2q$，
       并找出它达到 2.5 时的 $q$。用这一点解释为什么我们的
       回归头在 2.5 的切分处什么也不保留。
    1. 逻辑头的概率在 0.5 的切分处会有同样的问题吗？把它的 $t^*$ 与 0.5 比较并解释。
   :exlabel:`ex_lm_quality-regression`

1. **一次错误去掉的代价。** 一次爬取在等长文档中持有 $T$ 个词元，其中份额 $\pi$ 被标为教育性。
    1. 使用 :eqref:`eq_lm_quality_f1_retention`，写出保留比例为 $\rho$、得分 F1 的过滤器所去掉的教育性
       词元，用 $T$、$\pi$、$\rho$ 和 F1 表示。
    1. 代入本节的数字（$\pi \approx 0.014$，$\rho \approx
       0.029$，$\textrm{F1} \approx 0.44$），取 $T = 10^{12}$。$t^*$ 去掉多少
       教育性词元？
    1. 一个处于 :eqref:`eq_lm_quality_f1_ceiling` 噪声上限的分类器保留相同的 $\rho$。界定它去掉的教育性词元，并说出你的界何时是空的。
       更好的分类器能收回损失的哪一部分，哪一部分在标签里？
   :exlabel:`ex_lm_quality-false-removal`

1. **非对称噪声。** ● 标注器以概率 $\eta_1$ 漏掉一个真正例，并以概率 $\eta_0$ 从真正负例发明一个正例。
    1. 推导一个完美预测真实标签的分类器对照标签的精确率、召回率和 F1。
    1. 取 $\pi^* = 0.0926$ 和 $\eta_1 = 0.02$，找出使这一上限等于 $\eta = 0.05$ 处对称上限的 $\eta_0$。
    1. 我们的两种协议在 19 行测试行上不一致，其中 17 行朝一个
       方向。每种协议的 $\eta_0$ 和 $\eta_1$ 能否仅从两次标注估计？第三次标注会增加什么？
   :exlabel:`ex_lm_quality-asymmetric`

1. [code] **两个标注器，两个过滤器。** 在 Llama 的得分上训练第二个回归头，在验证行上对照
   Llama 的标签选择其阈值，并把两个头都应用到流上。报告各自
   保留的份额、它们带区间的 Cohen kappa，以及它们的决定相差最大的宿主类别和
   国家代码。然后预测两份过滤后的语料中哪一份会训练出更好的模型，并说出
   :numref:`sec_lm_data_mixtures` 的代理运行如何检验你的预测。
   :exlabel:`ex_lm_quality-two-labellers`

1. [code] **袋落后多远？** 在测量之前，陈述你对一个在 CPU 上运行的过滤器会接受的、哈希袋与回归头之间最大的
   F1 差距。用测试行上的成对自助法测量该差距。然后试着在没有 GPU 的情况下缩小它：更多
   轮（epoch）、字符 n 元语法，或在得分而不是二元标签上训练袋。哪一项改变有帮助，改进是否大于
   其区间？
   :exlabel:`ex_lm_quality-bag`

1. [code] **一次人工审阅。** 自己阅读 200 份被审阅的文档，并
   在审阅单元的两行评分细则下给每一份打标签，不要
   看评判者的标签。计算每一臂的去掉精确率
   及其 Wilson 区间，以及你的标签与评判者标签之间的 Cohen kappa。你的标签是否改变关于两臂的结论？在你
   与评判者不一致之处，你们谁遵循了评分细则？
   :exlabel:`ex_lm_quality-human-review`

1. [extended] **质量还是文字？** 选择六种 FineWeb-2
   语言中你能读的一种。抽出其中 50 份被英语规则
   去掉的文档，把每一份标为值得保留或不值得，并记录哪条规则首先触发。这些去掉是质量问题还是文字伪迹？改写触发最多的规则，使它们适合该语言（针对该文字的分词器、该语言的停用词），并再次报告去掉率和
   你的标签的精确率。
   :exlabel:`ex_lm_quality-script`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §20.2]{.kicker}

质量过滤（Quality Filtering）<br>**启发式规则 · 困惑度 · 基于模型标签的分类器 · 标签噪声 · 阈值 · 审计**
:::
:::

::: {.slide title="一页卖咒语的页面通过每一条规则；一份招聘指南未通过分类器（A Spell-Selling Page Passes Every Rule; a Hiring Guide Fails the Classifier）"}
[问题]{.kicker}

FineWeb-Edu 保留一次爬取中 FineWeb 的 265,662,695 份文档的 **7.26%**。

| 页面，来自 FineWeb 的输出 | 规则 | 我们的分类器 |
|---|---|---|
| “I NEED REVENGE DEATH SPELL … Call/WhatsApp ‹phone›”，1,500+ 字符 | 保留 | 这类页面中得分最低 |
| 一家公司招聘软件工程师的指南，前面是推销 | 保留 | 去掉 |

::: {.d2l-note .warn}
在调节阈值之前：过滤器所说的质量是什么意思，以及它去掉了谁的页面？
:::
:::

::: {.slide title="学完本幻灯片你将能够（By the End of This Deck You Can）"}
[目标]{.kicker}

- 实现带原因码的 Gopher、C4 和 FineWeb 规则，并对照 FineWeb 的代码检查它们；
- 说出困惑度度量什么，以及它不度量什么；
- 用大模型的下一个词元概率给文档打标签，并在冻结嵌入器上训练线性头；
- 在标签噪声下界定可达到的 F1；
- 把阈值变成保留的词元，并用站点级区间审计去掉。

**贯穿示例：** 我们的 3,288 份爬取文档（c0），以及同一爬取的 FineWeb 输出中的 20,000 份文档（*审计流*）。
:::

::: {.slide title="从一条爬取记录到磁盘上一个词元的六步（Six Steps From a Crawl Record to a Token on Disk）"}
[本节位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 步骤 | 节 |
|---|---|
| 取得文本 | 从网页爬取中抽取文档 |
| 选择文本 | **质量过滤** |
| | 去重与去污染 |
| 混合文本 | 数据混合 |
| | 合成与改写数据 |
| 切分文本 | 大规模分词器 |
:::

::: {.col .narrow}
- **此处：** c0 → 规则 → 得分 → 清单中的标志（c1）。
- **跳过：** 重复、混合，以及过滤器是否有助于训练。
:::
:::
:::

::: {.slide title="十五条规则，每条带一个原因码（Fifteen Rules, Each With a Reason Code）"}
[启发式规则]{.kicker}

| 族 | 抓住 | 码 |
|---|---|---|
| Gopher 重复 | 重复的行、段落、n 元语法 | 3 |
| Gopher 质量 | 50 到 100,000 个词；平均长度 3 到 10；80% 的词含字母；8 个停用词中的 2 个（*the, of, with, …*） | 7 |
| C4 | 少于 5 个句子、“lorem ipsum”、`{` | 1 |
| FineWeb | 没有句末标点的行、短行、重复字符、每词换行 | 4 |

一份文档记到**第一条**触发的规则上。
阈值：datatrove 0.10.1，即构建 FineWeb 的代码。
:::

::: {.slide title="规则去掉我们爬取的三分之二，以及 FineWeb 输出的 1.6%（The Rules Remove Two Thirds of Our Crawl and 1.6% of FineWeb's Output）"}
[规则在工作]{.kicker}

| 语料 | 进入 | 去掉 |
|---|---|---|
| c0，我们的爬取文档 | 3,288 | 2,256（69%） |
| 审计流，FineWeb 的输出 | 20,000 | 317（1.6%） |

- c0，记到的第一条规则：重复文本 571，字母词 403，词数
  322。
- 行标点在 1,150 份 c0 文档上*触发*，但在顺序中来得晚。
- 对照 datatrove，在 2,000 份 c0 文档上：96% 到 99.9% 做出相同决定；
  差距是词和句子的切分。

::: {.d2l-note}
在流上，FineWeb 自己的四条规则从不触发。
:::
:::

::: {.slide title="英语规则去掉每一页汉语、日语和泰语页面；我们的词模式去掉每一页印地语页面（English Rules Remove Every Chinese, Japanese and Thai Page; Our Word Pattern Every Hindi Page）"}
[其他语言]{.kicker}

| FineWeb-2，每种 500 页 | 去掉 | 第一条规则 |
|---|---|---|
| 德语 | 96% | 停用词 |
| 斯瓦希里语 | 93% | 停用词 |
| 印地语 | 100% | 平均词长（我们的 `\w`） |
| 汉语、泰语 | 100% | 字母词 |
| 日语 | 100% | 词数 |

- 汉语、日语、泰语：没有空格，因此标点之间的一串算一个“词”。
- 印地语有空格，但我们的 `\w` 跳过天城文元音符号，词
  碎裂；datatrove 的分词器保留它们。这是我们代码的伪迹。

::: {.d2l-note .warn}
每一页都已通过 FineWeb-2 针对其语言的规则。
:::
:::

::: {.slide title="检查：去掉停用词规则。还剩多少德语？（Check: Drop the Stop-Word Rule. How Much German Is Left?）"}
[检查]{.kicker}

该规则要求 *the, be, to, of, and, that, have, with* 中的 2 个。
有它时，德语失去 96%。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 没有它，德语失去 28%，斯瓦希里语失去 16% 而不是 93%。汉语、
日语、泰语和印地语仍失去 100%：它们的失去来自词
规则（对印地语，来自我们的词模式），而不是来自英语词汇。
:::
:::
:::

::: {.slide title="最可预测的页面读起来像机器写出的（The Most Predictable Pages Read as Machine-Written）"}
[困惑度]{.kicker}

平均每词元 NLL，前 512 个词元，Qwen3-0.6B-Base，3,000 页流页面：
中位数 **2.9 奈特**。

| 最低 NLL | 最高 NLL |
|---|---|
| “Please be mindful of our community standards” | “As have a peek at these guys you can see regarding the …” |
| “In today's digital age, a strong online presence is crucial …” | 关于老虎机、贷款、Discord 的同义改写文本 |
| “Greetings, readers! I am excited to delve into …” | 一条园艺博客评论、一个铁路照片站点 |

::: {.d2l-note}
低困惑度意味着与模型训练文本相似，而不是质量。
:::
:::

::: {.slide title="大模型给样本打标签；小模型给网页打标签（A Large Model Labels a Sample; a Small Model Labels the Web）"}
[配方]{.kicker}

1. 一份评分细则：“对从小学到初中各年级的教学……有用”。
2. 一个大模型给样本打分，0 到 5 分，一分对应一条准则。
3. 一个小模型学会该得分；一个阈值做出选择。

| 语料 | 标注器 | 小模型 | 规则 |
|---|---|---|---|
| FineWeb-Edu | Llama-3-70B，45 万页 | 冻结的 1.09 亿编码器 + 回归 | 四舍五入得分 ≥ 3 |
| DCLM | 指令数据与讲解对照网页 | fastText | 前 10% |
| Nemotron-CC | 若干分类器 | 集成（ensemble） | 质量分桶 |
:::

::: {.slide title="从六个下一个词元概率读出得分（Read the Score From Six Next-Token Probabilities）"}
[打标签]{.kicker}

回答前缀 `Educational score: `；一次前向传播：

$$p(d) \;+\; p(\textrm{space})\,p(d \mid \textrm{space}), \qquad d = 0, \ldots, 5$$

- 标签：$\arg\max_d$。期望得分：$\sum_d d\,p(d) / \sum_d p(d)$。
- 第二条空格路径大约持有 15% 的概率。
- Qwen3.8-27B，4 比特权重，每块 24 GB GPU 一份；22,000 页在四块上大约
  一小时。

::: {.d2l-note .warn}
组成批量会改变算术，接近的平局会翻转。一次一个请求：
任何服务器上相同的比特。
:::
:::

::: {.slide title="Qwen 大约比 Llama 严一分，但以同样方式给页面排序（Qwen Is About a Point Stricter Than Llama, but Ranks Pages Alike）"}
[两个标注器]{.kicker}

| 22,000 页的份额 | 得分 ≥ 1 | ≥ 2 | ≥ 3 | ≥ 4 |
|---|---|---|---|---|
| Llama-3-70B（2024） | 0.88 | 0.31 | **0.091** | 0.018 |
| Qwen3.8-27B | 0.82 | 0.064 | **0.014** | 0.0001 |

- Spearman，Qwen 的期望得分对照 Llama 的得分：**0.76**。
- 在 ≥ 3 处的 kappa：0.24；把 Qwen 按 Llama 的份额切开：0.65。

::: {.d2l-note}
与一个标注器一致，并不能表明哪些标签更好；训练
运行做出决定。
:::
:::

::: {.slide title="线性头在 Qwen 的标签上匹配已发布分类器（A Linear Head Matches the Released Classifier on Qwen's Labels）"}
[分类器]{.kicker}

2,000 行测试行，36 个正例（Qwen ≥ 3）；$t^*$ 来自 2,000 行验证行。

| 分类器 | 训练参数 | F1 [95% 区间] | AUC |
|---|---|---|---|
| 回归头，冻结的 0.6B 嵌入器 | 1,025 | 0.44 [0.32, 0.55] | 0.98 |
| 逻辑头，同一嵌入器 | 1,025 | 0.56 [0.41, 0.68] | 0.98 |
| 哈希袋，fastText，CPU | 67M | 0.26 [0.17, 0.34] | 0.90 |
| 已发布，在 Llama 上训练 | 仅头 | 0.47 [0.35, 0.57] | 0.98 |

成对：回归头 − 已发布 F1 = −0.02 [−0.14, +0.09]。
:::

::: {.slide title="检查：回归头的最佳阈值是 1.6。为什么不是 3？（Check: The Regression Head's Best Threshold Is 1.6. Why Not 3?）"}
[检查]{.kicker}

标签是“得分 ≥ 3”；头用平方误差拟合得分。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 冻结向量上的线性头不能把每一页区分开；
在平方误差下，它预测它混淆的那些页面的平均得分。只有
1.4% 的标签达到 3，因此这样一组几乎从没有接近 3 的均值：
预测挤在 0 和 2 之间。在 2.5 处切分什么也不保留。
:::
:::
:::

::: {.slide title="F1 只通过召回率和保留依赖于阈值（F1 Depends on the Threshold Only Through Recall and Retention）"}
[一个恒等式]{.kicker}

$\pi$：正标签的份额；TPR：召回率；$\rho$：保留的文档份额。

$$\textrm{precision} = \frac{\pi\,\textrm{TPR}}{\rho}
\quad\Rightarrow\quad
\textrm{F1} = \frac{2PR}{P+R} = \frac{2\pi\,\textrm{TPR}}{\pi + \rho}$$

- 最好情形：恰好保留正例，$\rho = \pi$，TPR $= 1$。
- 在固定召回率下，保留更多会降低 F1。
- 在 50 个阈值处核验：最大差距 $6 \times 10^{-17}$。
:::

::: {.slide title="Qwen 以大约 0.67 的 F1 复现自己的标签（Qwen Reproduces Its Own Labels at an F1 of About 0.67）"}
[标签噪声]{.kicker}

若标签以概率 $\eta$ 在任一方向翻转真实标签 $y^*$，一个
完美预测 $y^*$ 的分类器得分

$$P = 1 - \eta, \qquad R = \frac{\pi^*(1-\eta)}{\pi^*(1-\eta) + (1-\pi^*)\eta}$$

- 两种 Qwen 协议在 2,000 行中的 19 行上不一致：$\eta \approx 0.005$，
  上限 **0.80** [0.68, 0.89]，*如果*噪声是对称的。
- 它不是：正例 1.80% 对 1.05%；19 行中的 17 行朝一个方向。
- 不需要模型：一种协议对照另一种，36 和 21 个正例，19 个
  共有：F1 $= 2 \cdot 19/(36+21) \approx$ **0.67**。
- 分类器 0.26 到 0.56：低于两者（逻辑头的区间达到
  0.68）。
:::

::: {.slide title="在标签自己的 3 处切开什么也不保留（Cutting at the Label's Own 3 Keeps Nothing）"}
[阈值]{.kicker}

回归头，流份额以及测试精确率和召回率（Qwen ≥ 3）：

| 切分 | 文档 | 词元 | 精确率 | 召回率 |
|---|---|---|---|---|
| 1.5 | 5.1% | 8.0% | 0.27 | 0.92 |
| $t^* = 1.61$ | 2.9% | 4.8% | 0.33 | 0.67 |
| 2.0 | 0.3% | 0.5% | 0.64 | 0.19 |
| 2.5、3.0 | 0 | 0 | — | 0 |

- FineWeb-Edu 的规则在同一条流上保留 7.1% 的文档、9.9% 的词元。
- 受数据限制的运行切得更低；受计算限制的运行切得更高。
:::

::: {.slide title="对站点再抽样，而不是对页面，并要求两半符号相同（Resample Sites, Not Pages, and Demand the Same Sign in Both Halves）"}
[审计]{.kicker}

- 分组：国家代码域（英语多样性的弱代理）、按名称规则的宿主类别、六种语言（仅规则）。
- 区间：对**注册域**做自助法；一个站点的 3,000 页
  不是 3,000 个样本。
- 太少：不足 100 份文档或 10 个域。
- 两半按域划分；一项发现需要两半中一个符号。

::: {.d2l-note}
以分类器得分为键的过滤器，是朝向分类器所偏好之物的一次协变量偏移。
:::
:::

::: {.slide title="分类器以 .com 比率的三分之一保留 .au 页面（The Classifier Keeps .au Pages at a Third of the .com Rate）"}
[审计结果]{.kicker}

| 组 | 臂 | 去掉 − 参照 | 95% 区间 |
|---|---|---|---|
| .au 对照 .com | 分类器 | +1.9 个百分点 | [+0.9, +2.7] |
| shop 对照 other | 分类器 | +2.6 个百分点 | [+1.9, +3.1] |
| news 对照 other | 规则 | −1.4 个百分点 | [−1.7, −0.9] |
| .uk、.ca、.in、.nz、.za | 分类器 | 区间包含 0 | |

分类器去掉流的 97.2%：它保留大约 3% 的 .com 页面
和大约 1% 的 .au 页面（544 中的 6 页），因此三分之一是粗略的。
:::

::: {.slide title="检查：去掉率 97.0% 和 98.9%。一个小差别？（Check: Removal Rates of 97.0% and 98.9%. A Small Difference?）"}
[检查]{.kicker}

一个过滤器去掉组 A 的 97.0% 和组 B 的 98.9%。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 不是。语料收到的是被保留的东西：A 的 3.0% 和 B 的 1.1%，
因此 B 以大约 A 的三分之一的比率进入。当过滤器保留得很少时，比较
保留，而不是去掉。
:::
:::
:::

::: {.slide title="靠近其阈值时，分类器大多去掉值得保留的页面（Near Its Threshold the Classifier Mostly Removes Pages Worth Keeping）"}
[阅读去掉]{.kicker}

评判者：Qwen3.8-27B，打开推理且不设上限，评分细则“读者会不会希望这一页出现在一份通用语料里？”

| 各 100 页被去掉的页面 | 判定为 “drop” | 95% 区间 |
|---|---|---|
| 仅分类器，得分在 $t^*$ 的 0.3 以内 | 0.11 | [0.06, 0.19] |
| 规则 | 0.70 | [0.60, 0.78] |

- 规则去掉、判定保留：一篇关于希腊神话人物的条目。
- 评判者也写下了标签：并不独立。

::: {.d2l-note}
分类器遵循其评分细则；差距在两种质量定义之间。
:::
:::

::: {.slide title="清单存储得分；阈值是一个参数（The Manifest Stores the Score; the Threshold Is a Parameter）"}
[在流水线中]{.kicker}

| 阶段 | 进入 | 出去 | 记录 |
|---|---|---|---|
| `heuristics` | 3,288 | 1,032 | 按第一条原因码的去掉 |
| `edu_score` | 1,032 | 1,032 | 阈值 1.611、头 SHA-256、嵌入器修订 |

- 每个 c0 id 的标志：原因码和得分，没有文本。
- 1,032 份中有 20 份得分达到或高于 $t^*$，大约 2%。
- 得分带可以成为混合来源，而不必重新打标签。
:::

::: {.slide title="回顾（Recap）"}
[回顾]{.kicker}

- 规则：c0 失去 69%，FineWeb 的输出失去 1.6%；与 datatrove 一致 96%；
  无空格文字上失去 100%，印地语上通过我们的词模式失去 100%。
- 最低困惑度：模板文本和机器写出的散文。
- Qwen：在 ≥ 3 处 1.4%，对照 Llama 的 9%；Spearman 0.76。
- 头 F1 0.44，已发布 0.47：没有差别；Qwen 对照自己 0.67。
- $t^*$ 保留大约 3% 的文档、5% 的词元。
- 审计：.au 和商店被去掉得更多；靠近 $t^*$ 时评判者保留 100 中的 89。

**下一步：** 同一页，或几乎同一页，出现许多次。
:::
