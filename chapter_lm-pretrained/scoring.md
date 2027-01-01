# 给语言模型打分（Scoring Language Models）
:label:`sec_lm_scoring`

在 :numref:`sec_lm_prompting` 中，我们通过比较四个标签词的对数概率（log-probability）来给新闻标题分类。除了与自由生成的一次比较之外，该节的每一个准确率（accuracy）都来自这一种读取答案的方式，并且该节以询问这一选择对一个分数做什么而结束。假定现在我们想知道两个小模型中哪一个更擅长小学科学，并取一道题：植物从空气中吸入哪种气体来制造它们的食物？选项是氧气、二氧化碳、氮气和水蒸气。我们如何查明一个模型回答什么？

至少有三种方式（:numref:`fig_lm_scoring_conventions`）。我们可以比较模型赋予每个答案文本的概率。我们可以把选项列在字母 A 到 D 之后，并比较四个字母的概率。或者我们可以让模型写，并在它所写的内容里寻找一个字母。三种做法都合理，并且没有任何东西保证它们一致。

![一道多项选择题在三种打分约定下。（a）完形：每个答案文本的对数概率，在其词元上求和或平均（高亮）。（b）字母：每个选项字母的对数概率，在列出选项的提示之后。（c）生成式：模型写出一条回复，解析器提取回复所承诺的字母。](../img/mdl-lm-pretrained-scoring-conventions.svg)
:label:`fig_lm_scoring_conventions`

因此一个*分数*（score）是一种约定（convention）：一条在实验之前固定的规则，把模型（model）的输出变成一个数。该领域不得不学会把规则写下来。2023 年，Open LLM Leaderboard 的维护者[报告](https://huggingface.co/blog/open-llm-leaderboard-mmlu)说，一个基准（benchmark）的三种实现给同样的模型不同的分数和不同的顺序。三个程序在如何写提示（prompt）以及如何读取答案上不同。*评测框架*（evaluation harness）是一个程序，它在固定规则下对任何模型运行固定基准；诸如 lm-evaluation-harness :cite:`Biderman.Schoelkopf.Sutawika.ea.2024` 的框架和诸如 OLMES :cite:`Gu.Tafjord.Kuehl.ea.2025` 的标准，存在就是为了把规则钉扎（pin）下来。

本部分后面的章节通过我们在这里打造的打分器报告它们的比较，因此我们带着一些细心来打造它们。我们从 :numref:`sec_lm_prompting` 的读出（read-out）出发，并一步一步扩展它：从一个词元（token）到整段答案，从答案到连续文本，以及从概率到模型写出的文本，那里由解析器（parser）、有时由一个程序决定什么算对。最后，五个检查点（checkpoint）在八种约定下遇见 500 道科学题，我们询问约定能否决定两个模型中哪一个领先。

```{.python .input #scoring-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #scoring-imports-extras}
%%tab pytorch
import collections
import functools
import json
import os
import re
import sys
import textwrap
import time
import unicodedata
import huggingface_hub
import pandas as pd
import transformers
```

## 数据集与检查点（Datasets and Checkpoints）

这一部分是准备。匆忙的读者可以略读它的三个单元格，并在需要某个名称时回来。本节使用三个公开数据集（dataset），每一个都钉扎到其仓库的一个提交，使得文件不能在我们脚下改变（:numref:`subsec_lm_hf_hub`）。ARC-Challenge :cite:`Clark.Cowhey.Etzioni.ea.2018` 持有来自学校科学考试的多项选择题，被选中是因为两种简单的基线（baseline）方法答错了它们。GSM8K :cite:`Cobbe.Kosaraju.Bavarian.ea.2021` 持有小学算术的文字题，wikitext-2 是维基百科文章的一份样本。

单元格还登记两份固定输入的文件，我们在使用它们之处描述它们，以及*测得结果*的文件，其中四份由本节读取。生成几千条答案在一块 GPU 上要花将近一小时，因此这个笔记本（notebook）的一次正常运行从登记的文件读取这样的结果，并现场重复较便宜的测量，正如 :numref:`subsec_lm_grid` 对其提示网格所做的。

```{.python .input #scoring-data-hub}
%%tab pytorch
#@save
# Several of these files share a name: fetch them with d2l.download_keyed
d2l.DATA_HUB['arc-challenge-test'] = (
    'https://huggingface.co/datasets/allenai/ai2_arc/resolve/'
    '210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/'
    'test-00000-of-00001.parquet',
    '029435570dd5b680c95603f2f51a93218fa30cb2')
d2l.DATA_HUB['arc-challenge-train'] = (
    'https://huggingface.co/datasets/allenai/ai2_arc/resolve/'
    '210d026faf9955653af8916fad021475a3f00453/ARC-Challenge/'
    'train-00000-of-00001.parquet',
    '43a863338c7852a03fc5ab79f7c80b88e01a192d')
d2l.DATA_HUB['gsm8k-train'] = (
    'https://huggingface.co/datasets/openai/gsm8k/resolve/'
    '740312add88f781978c0658806c59bc2815b9866/main/'
    'train-00000-of-00001.parquet',
    '2328586d74d5426d030f29ac85a485f58514efbd')
d2l.DATA_HUB['gsm8k-test'] = (
    'https://huggingface.co/datasets/openai/gsm8k/resolve/'
    '740312add88f781978c0658806c59bc2815b9866/main/'
    'test-00000-of-00001.parquet',
    'b0c27c2f1cb845ba83b135c7e2575070b33ca967')
d2l.DATA_HUB['wikitext-2-raw-test'] = (
    'https://huggingface.co/datasets/Salesforce/wikitext/resolve/'
    'b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/'
    'test-00000-of-00001.parquet',
    'ab23bd60c20d2e169a8dc2d139ab6e7bf8b74e91')
# Fixed inputs: lm-evaluation-harness's scores on 200 ARC items
# (tools/oneshot/make_lm_eval_arc_fixture.py) and the held-out texts
# (tools/oneshot/make_lm_heldout_texts.py)
d2l.DATA_HUB['lm-eval-reference-arc-v1'] = (
    d2l.LM_DATA_URL + 'lm-eval-reference-arc-v1.json',
    'c0bdeb8593b0ba75406025d06e8cbea9016a2c71')
d2l.DATA_HUB['lm-heldout-texts-v1'] = (
    d2l.LM_DATA_URL + 'lm-heldout-texts-v1.json',
    '11b0ed4fead96910fba1078b2d9f5ee5b6a59b69')
# This section's measured results, written by a run with D2L_RERUN (the
# keys in use are in ARTIFACTS below). The next section reads
# lm-gsm8k-samples-v2 and lm-arc-scores-v3; the API section reads the
# problem ids of lm-gsm8k-samples-v1
d2l.DATA_HUB['lm-gsm8k-samples-v1'] = (
    d2l.LM_DATA_URL + 'lm-gsm8k-samples-v1.jsonl',
    '11b561b6fb07d19016f5a00b4a5dcf35d3dbbb07')
d2l.DATA_HUB['lm-gsm8k-samples-v2'] = (
    d2l.LM_DATA_URL + 'lm-gsm8k-samples-v2.jsonl',
    'e02bde69f9fca1f0af49d1170088d87a304ceb0f')
d2l.DATA_HUB['lm-bpb-v3'] = (
    d2l.LM_DATA_URL + 'lm-bpb-v3.csv',
    '1afa5c853c605511c3c5d8f41ee4607ee7bfd12b')
d2l.DATA_HUB['lm-arc-generations-v5'] = (
    d2l.LM_DATA_URL + 'lm-arc-generations-v5.jsonl',
    'c4f2733f91d489a0b89101531a037f12e77a03c8')
d2l.DATA_HUB['lm-arc-scores-v3'] = (
    d2l.LM_DATA_URL + 'lm-arc-scores-v3.parquet',
    '7f3e186697deceed231f826da256c2fce646eef1')
```

我们给五个检查点打分。回想 :numref:`sec_lm_hf_models`：*基座*（base）模型只被训练来续写文本，*后训练*（post-trained）模型则被其作者进一步训练来遵循指令并维持对话。Qwen3-0.6B 和 Qwen3.5-0.8B 是我们想比较的两个后训练模型，我们在任何分数存在之前，在这里把它们命名为我们的一对。它们的基座孪生加入对连续文本的测量，以及与一个独立实现的比较；Qwen3-1.7B 作为一个更大的模型加入关于推理（reasoning）的实验。

字典 `ARTIFACTS` 点名四份测得结果，`result` 返回每一份的登记文件，除非环境变量 `D2L_RERUN` 要求这次运行重新生成它。下面若干核对以 fp32 为参考，因此两行 `allow_tf32` 关闭 tf32（:numref:`sec_hardware`），后者会用 10 位尾数（mantissa）计算矩阵乘积。

```{.python .input #scoring-setup}
%%tab pytorch
BASES = ['Qwen/Qwen3-0.6B-Base', 'Qwen/Qwen3.5-0.8B-Base']
PAIR = ['Qwen/Qwen3-0.6B', 'Qwen/Qwen3.5-0.8B']  # the pre-declared pair
MODELS = [BASES[0], PAIR[0], BASES[1], PAIR[1], 'Qwen/Qwen3-1.7B']
GPU = torch.cuda.is_available()
# A job given a GPU (CUDA_VISIBLE_DEVICES set) must not fall back to the CPU
assert GPU or not os.environ.get('CUDA_VISIBLE_DEVICES'), (
    'a GPU is assigned, but PyTorch sees none')
ARTIFACTS = {  # measured result: (registered key, file a regeneration writes)
    'bpb': ('lm-bpb-v3', 'lm-bpb.csv'),
    'gsm8k-samples': ('lm-gsm8k-samples-v2', 'lm-gsm8k-samples.jsonl'),
    'arc-generations': ('lm-arc-generations-v5', 'lm-arc-generations.jsonl'),
    'arc-scores': ('lm-arc-scores-v3', 'lm-arc-scores.parquet')}
RERUN = d2l.lm_rerun(ARTIFACTS)  # D2L_RERUN=1: all four; unset: none
assert GPU or not RERUN, 'regenerating the artifacts needs a GPU'

def result(name):
    """The file of a measured result: the one this run regenerated if
    D2L_RERUN names it, else the registered one."""
    key, file = ARTIFACTS[name]
    return d2l.lm_artifact(key, file if name in RERUN else None)

torch.backends.cuda.matmul.allow_tf32 = False  # fp32 means IEEE fp32
torch.backends.cudnn.allow_tf32 = False
ieee_fp32 = lambda: not (torch.backends.cuda.matmul.allow_tf32 or
                         torch.backends.cudnn.allow_tf32)
transformers.logging.set_verbosity_error()  # no notices or progress bars
transformers.logging.disable_progress_bar()
huggingface_hub.utils.disable_progress_bars()
print(f'GPU={GPU}, RERUN={",".join(sorted(RERUN)) or False}')
```

从 ARC-Challenge 的 1,172 个测试条目中，我们用带随机种子（seed）的置换取 500 个，并以同样方式取 GSM8K 的 1,319 道测试题中的 100 道。规则是前缀稳定的：100 个条目的子集是我们 500 个的前 100 个，因此在更少条目上的更便宜实验仍与完整实验可比较。单元格还从训练划分取五个已解答条目作为演示（demonstration）。它们的正确字母是 A、B、C、D 和 A，故意铺开，使得演示不教给模型一个偏爱的字母。这是否有效，在本节末尾核对。

```{.python .input #scoring-data}
%%tab pytorch
def arc_items(df):
    """(id, question, options, gold index) per row; the index also reads
    the items labelled 1 to 4 instead of A to D."""
    return [(r.id, r.question, list(r.choices['text']),
             list(r.choices['label']).index(r.answerKey))
            for r in df.itertuples()]

def subset(n_total, n, seed=0):  # prefix-stable: subset(N, m) starts
    return np.random.default_rng(seed).permutation(n_total)[:n]  # (N, n)

arc_test, arc_train = (arc_items(pd.read_parquet(d2l.download_keyed(
    f'arc-challenge-{split}'))) for split in ('test', 'train'))
ARC = [arc_test[i] for i in subset(len(arc_test), 500)]
ARC_IDS, GOLD = [it[0] for it in ARC], np.array([it[3] for it in ARC])
SHOTS, shot_ids = [], []  # in train order, gold letters A, B, C, D, A
for letter in 'ABCDA':
    it = next(it for it in arc_train if len(it[2]) == 4 and
              'ABCD'[it[3]] == letter and it[0] not in shot_ids)
    shot_ids.append(it[0])
    SHOTS.append(it[1:])
gsm_train = pd.read_parquet(d2l.download_keyed('gsm8k-train'))
gsm_test = pd.read_parquet(d2l.download_keyed('gsm8k-test'))
GSM_IDS = subset(len(gsm_test), 100)  # row indices of the test file
print(f'ARC-Challenge: {len(ARC)} of {len(arc_test):,} test items; options '
      f'per item {dict(collections.Counter(len(it[2]) for it in ARC))}')
print('demonstrations (id, gold letter):')
for i, shot in zip(shot_ids, SHOTS):
    print(f'    {i} ({"ABCD"[shot[2]]})')
print(f'GSM8K: {len(GSM_IDS)} of {len(gsm_test):,} test problems')
```

几乎所有条目都有四个选项，三个有五个，三个有三个，因此猜测大约四次里对一次。本节的输出把一个条目的正确选项称为它的*金标准*（gold）选项，正如该领域所做的。

## 似然分数（Likelihood Scores）
:label:`subsec_lm_loglik`

语言模型（language model）给任何可能跟在提示之后的文本分配一个概率。要把这变成一道多项选择题的答案，我们必须决定提示是什么、我们比较哪些文本，以及我们如何比较它们。让我们从开头两个决定开始，它们是布局（layout）的问题。

### 完形格式与字母格式（Cloze and Letter Formats）

`d2l.format_mc` 把一个条目写成一条提示和一份*选项*（choice）列表，即其概率将被比较的那些文本。它有两种主要格式。在*完形*（cloze）格式中，提示是问题后接 `Answer:`，选项是各选项的文本。这个名字是 OLMES 所用的，来自完形填空，读者在文本中填一个空。在*字母*（letter）格式中——OLMES 称之为多项选择表述——提示把选项列在字母 A、B、C 等等之后，选项就是那些字母。（第三种格式 `mmlu` 是没有单词 `Question:` 的字母格式，正如一个广泛使用的基准书写其条目。）作为 `shots` 传入的已解答条目以同样格式写出，并放在前面作为演示。

```{.python .input #scoring-format-mc}
%%tab pytorch
#@save
def format_mc(question, options, fmt='cloze', *, shots=()):
    """A multiple-choice item as (prompt, choices). 'cloze': the prompt
    'Question: {question}\\nAnswer:' and each option after a space;
    'letter': 'Question: {question}', a line 'A. {option}' per option and
    'Answer:', with the letters ' A', ' B', ... as choices (OLMES's
    multiple-choice formulation); 'mmlu': the same without 'Question: ',
    as the MMLU paper and lm-evaluation-harness's mmlu tasks write it. Each
    shot, a tuple (question, options, answer_index), is rendered the same
    way with its answer and put before the item, separated by a blank line.
    Callers that want a header (such as MMLU's subject line) prepend it
    themselves."""
    if fmt not in ('cloze', 'letter', 'mmlu'):
        raise ValueError(f'unknown fmt: {fmt!r}')

    def render(q, opts):
        opts = [str(o) for o in opts]  # also numpy arrays, pandas Series
        if not opts:
            raise ValueError(f'no options for {q!r}')
        if fmt == 'cloze':
            return f'Question: {q}\nAnswer:', [' ' + o for o in opts]
        if len(opts) > 26:
            raise ValueError(f'{len(opts)} options, but 26 letters')
        letters = [chr(ord('A') + i) for i in range(len(opts))]
        lines = [q if fmt == 'mmlu' else f'Question: {q}'] + [
            f'{a}. {o}' for a, o in zip(letters, opts)]
        return '\n'.join(lines + ['Answer:']), [' ' + a for a in letters]
    blocks = []
    for q, opts, a in shots:
        prompt, choices = render(q, opts)
        if not 0 <= a < len(choices):
            raise ValueError(f'answer index {a} for {len(choices)} options')
        blocks.append(prompt + choices[a])
    prompt, choices = render(question, options)
    return '\n\n'.join(blocks + [prompt]), choices
```

这里是关于植物的问题，两种格式都有，并带有在 Qwen3-0.6B-Base 的分词器（tokenizer）下每个选项加到其提示上的词元。

```{.python .input #scoring-format-print}
%%tab pytorch
TOK = {m: transformers.AutoTokenizer.from_pretrained(
    m, revision=d2l.HF_REVISIONS[m]) for m in BASES}
tok = TOK[BASES[0]]
question = 'Which gas do plants take in from the air to make their food?'
options = ['oxygen', 'carbon dioxide', 'nitrogen', 'water vapor']
for fmt in ('cloze', 'letter'):
    prompt, choices = d2l.format_mc(question, options, fmt)
    n = len(tok(prompt, add_special_tokens=False).input_ids)
    print(prompt)
    for c in choices:  # the continuation: tokens beyond the prompt's
        cont = tok(prompt + c, add_special_tokens=False).input_ids[n:]
        print(f'    {c!r:17} ids {cont}, pieces '
              f'{[tok.decode(i) for i in cont]}')
```

在完形格式中，选项是词或词对：`' oxygen'` 是一个词元，`' carbon dioxide'` 是两个。在字母格式中，每个选项都是单个词元，一个带前导空格的字母。两种格式也询问不同的东西。完形格式问一个答案作为问题的续写有多可能，并且模型从未看见那个答案与什么竞争。字母格式要求模型读四个选项、选一个并点名其字母，而点名字母是知道答案之外的第二种技能。:citet:`Robinson.Rytting.Wingate.2023` 发现这种技能在 2022 年的模型中分布非常不均，其中有些几乎不能把一个字母绑定到其选项。今天的小模型能否做到，是我们将要测量的。

一个模型对关于植物的问题回答什么？我们还不能说。首先我们打造打分器，并确保它可以信任。一旦比较选项的规则就位，植物就得到它们的答案，500 道考题则在 :numref:`subsec_lm_flips` 得到它们的。

### 续写与词元边界（Continuations and the Token Boundary）

一个选项的分数是给定提示时其词元的对数概率。若选项 $c$ 给提示 $x$ 加上词元 $c_1, \ldots, c_m$，链式法则（chain rule）给出

$$
\ell(c \mid x) = \log P(c \mid x) = \sum_{t=1}^{m} \log p(c_t \mid x, c_{<t}),
$$
:eqlabel:`eq_lm_loglik`

并且全部 $m$ 项来自对提示和选项一起的一次前向传播（forward pass），因为模型一次预测其输入的每一个下一个词元。对 `' carbon dioxide'`，求和有两项：提示之后 `' carbon'` 的对数概率，以及提示和 `' carbon'` 之后 `' dioxide'` 的对数概率。这是 :numref:`subsec_lm_label_reader` 的读出，每个标签多于一个词元，并且没有它在标签上的重新归一化。

求和默认我们能说出哪些词元属于选项。分词器并不承诺这一点。提示和选项合在一起的词元不必以提示的词元开头：若我们以一个空格结束提示，那个空格会被吸收进答案的第一个词元，正如 :numref:`subsec_lm_label_reader` 对标签词所发现的。打分器遵循 lm-evaluation-harness 的规则。提示末尾的空白移到选项前面，提示和整段文本分别分词，*续写*（continuation）是整段超出提示词元的部分。

这条规则仍然可能失败。当选项接上之后提示的最后一个词元改变时，发生一次*合并*（merge），于是被打分的词元不再拼出我们本意的文本。下一个单元格把 500 个条目写成我们将要打分的四种格式，并在两个分词器下计数合并。（第四种格式 `uncond` 把每个选项放在光秃的提示 `Answer:` 之后。下面的一种归一化需要它。）

```{.python .input #scoring-format-merges}
%%tab pytorch
FORMATS = {  # (prompt, choices) of the 500 items in each scored format
    'cloze': [d2l.format_mc(q, o) for _, q, o, _ in ARC],
    'uncond': [('Answer:', d2l.format_mc(q, o)[1]) for _, q, o, _ in ARC],
    'letter0': [d2l.format_mc(q, o, 'letter') for _, q, o, _ in ARC],
    'letter5': [d2l.format_mc(q, o, 'letter', shots=SHOTS)
                for _, q, o, _ in ARC]}
merges = collections.defaultdict(dict)
for m, t in TOK.items():
    for fmt, items in FORMATS.items():
        heads = t([p for p, cs in items for _ in cs],
                  add_special_tokens=False).input_ids
        whole = t([p + c for p, cs in items for c in cs],
                  add_special_tokens=False).input_ids
        merges[fmt][m] = sum(w[:len(h)] != h for h, w in zip(heads, whole))
    assert all(len(t(' ' + a, add_special_tokens=False).input_ids) == 1
               for a in 'ABCDEFGHIJ')  # ' A' to ' J' are single tokens
print(f'prompt-choice pairs per format: '
      f'{sum(len(cs) for _, cs in FORMATS["cloze"]):,}; merges:')
print(pd.DataFrame(merges))
```

2,000 对提示与选项中没有一对合并，在任何格式、任一分词器下都没有。因此下面每一个分数都是它声称在打分的那段文本的对数概率。单元格中的断言确认从 `' A'` 到 `' J'` 的字母是单个词元。边界规则是一个细节，一旦核对过就可以忘掉，并且对每一个新分词器和每一种新提示格式都必须再核对。

一次前向传播产生不止一个分数。对数概率之和偏爱短答案，如下一小节所示，通常的补救是把它除以一个长度。因此对每一个选项，`ScoreComponents` 保留求和的对数概率 `ll`，以及三个可以用来相除的长度：词元、字符和字节。本节比较选项的每一条规则都是这四个数的函数，并且有一条规则还需要第二次传播。

```{.python .input #scoring-components}
%%tab pytorch
#@save
ScoreComponents = collections.namedtuple(  # each (N, C_max), padded with
    'ScoreComponents', 'll n_tokens n_chars n_bytes')  # -inf (ll) and 0
```

`d2l.score_choices` 计算它们。其中三步承载想法。它在左侧填充（padding）提示，使得一个批量（batch）的每一行都以它的续写结束。它只保留预测续写词元的那些位置上的隐藏状态（hidden state）：这些模型的输出层有 150,000 到 250,000 行，每一条提示每一个位置的 logit 会用没人读的数填满 GPU。并且它像 `d2l.label_logprobs` 那样，在 fp32 中对这些少数状态施加输出层和对数 softmax，因为 bf16 的 logit 落在一张粗糙的网格上，接近的选项会并列（:numref:`subsec_lm_label_reader`）。其余是组批，最长的输入在前。

```{.python .input #scoring-score-choices}
%%tab pytorch
#@save
def score_choices(model, tokenizer, prompts, choices, norm='token', *,
                  batch_size=8, return_components=False):
    """Log-likelihood scores (N, C_max) of each choice after its prompt,
    -inf in padded columns; the prediction is argmax(-1). choices holds N
    lists (ragged) or one list shared by all prompts. norm divides the
    summed log-probability ll: 'sum' by 1, 'token' by the continuation's
    tokens, 'char' and 'byte' by the length and UTF-8 length of the choice
    without one leading whitespace character (lm-evaluation-harness's
    acc_norm and acc_bytes). The continuation is the suffix of
    encode(prompt + choice) beyond encode(prompt), trailing prompt
    whitespace moved to the choice, no BOS (see _lm_continuations). With
    return_components=True, returns ScoreComponents, from which every norm
    follows. The scored positions are projected by the output layer in
    fp32 (as label_logprobs does) and log-softmaxed in fp32. In bf16 an
    item's score depends on which items share its batch, so a different
    call over the same items (another batch size or item set) agrees only
    up to that batch drift, not bit for bit."""
    if norm not in ('sum', 'token', 'char', 'byte'):
        raise ValueError(f'unknown norm: {norm!r}')
    rows, inputs, conts, texts, shape = d2l._lm_continuations(
        tokenizer, prompts, choices, d2l._lm_max_len(model))
    head = d2l._label_output_layer(model)  # a plain linear layer, or None
    if head is not None:  # its weights in fp32, once per call
        W = head.weight.float()
        bias = None if head.bias is None else head.bias.float()
    pad = getattr(tokenizer, 'pad_token_id', None) or 0
    device = next(model.parameters()).device
    order = sorted(range(len(rows)), key=lambda r: (-len(inputs[r]), r))
    ll = torch.empty(len(rows), dtype=torch.float64)
    for s in range(0, len(order), batch_size):  # longest inputs first
        b = order[s:s + batch_size]
        x, m = [inputs[r] for r in b], [len(conts[r]) for r in b]
        y = torch.tensor([t for r in b for t in conts[r]], device=device)
        with torch.inference_mode():
            if head is None:  # a d2l GPT, or a soft-capped output layer
                H = d2l._lm_cont_logits(model, x, m, pad)
            else:  # left padding: every row ends with its continuation
                T = max(map(len, x))
                X = torch.tensor([[pad] * (T - len(r)) + r for r in x],
                                 device=device)
                mask = torch.tensor([[0] * (T - len(r)) + [1] * len(r)
                                     for r in x], device=device)
                pos = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)
                H = d2l._lm_unwrap(model).get_decoder()(
                    input_ids=X, attention_mask=mask, position_ids=pos,
                    use_cache=False).last_hidden_state
                H = torch.cat([H[k, T - mk:] for k, mk in enumerate(m)])
            lp = []  # fp32, at most 1,024 scored positions at a time
            for i in range(0, len(y), 1024):
                z = H[i:i + 1024].float()
                z = z if head is None else F.linear(z, W, bias)
                lp.append(z.log_softmax(-1).gather(
                    -1, y[i:i + 1024, None])[:, 0])
            lp = torch.cat(lp).double()
        ll[b] = torch.stack([v.sum() for v in lp.split(m)]).cpu()
    comps = d2l._lm_components(rows, ll, conts, texts, shape)
    if return_components:
        return comps
    return comps.ll / {'sum': 1, 'token': comps.n_tokens,
                       'char': comps.n_chars, 'byte': comps.n_bytes}[norm]
```

本部分后面的章节导入这个函数，因此我们对照三个独立参考核对它。`hand_loop` 以最朴素的方式求 :eqref:`eq_lm_loglik` 的值，从完整序列的对数 softmax，一次一个选项。给八个条目的批量打分，必须给出逐条打分所给出的。并且在字母格式中，我们在四个字母上重新归一化的分数，必须复现带标签词 A 到 D 的 `d2l.label_logprobs`。

```{.python .input #scoring-check-def}
%%tab pytorch
def hand_loop(model, tok, prompt, choice):
    """log P(choice | prompt) from the log-softmax of the whole sequence."""
    n = len(tok(prompt, add_special_tokens=False).input_ids)
    ids = tok(prompt + choice, add_special_tokens=False).input_ids
    with torch.inference_mode():
        z = model(torch.tensor([ids], device=model.device)).logits[0]
    lp = z.float().log_softmax(-1)
    return sum(lp[t - 1, ids[t]].item() for t in range(n, len(ids)))

def scorer_errors(model, tok, items, letter_prompts):
    """Largest differences between score_choices and three references."""
    prompts, choices = zip(*items)
    hand = torch.tensor([[hand_loop(model, tok, p, c) for c in cs]
                         for p, cs in items])
    total = d2l.score_choices(model, tok, prompts, choices, 'sum',
                              batch_size=1)  # as the loop: no batch drift
    one = d2l.score_choices(model, tok, prompts, choices, batch_size=1)
    eight = d2l.score_choices(model, tok, prompts, choices, batch_size=8)
    letters = d2l.score_choices(model, tok, letter_prompts,  # one prompt
                                [' A', ' B', ' C', ' D'], 'sum',  # at a
                                batch_size=1)  # time: no batch drift
    labels = d2l.label_logprobs(model, tok, letter_prompts, list('ABCD'),
                                batch_size=1)
    return [('sum vs hand loop', (total - hand).abs().max().item(), 1e-4),
            ('batch 8 vs 1', (eight - one).abs().max().item(), 1e-4),
            ('letters vs label_logprobs',
             (letters.log_softmax(-1) - labels).abs().max().item(), 1e-5)]
```

我们在 fp32 中对两个基座检查点的前八个四选项条目运行核对，并在 bf16 中再做一次字母核对。Qwen3.5 是左填充的精细情形。它是一个混合体，其循环层把状态从一个词元带到下一个（:numref:`sec_lm_hf_models`），提示前面的填充不得泄漏进那个状态。

```{.python .input #scoring-check-scorer}
%%tab pytorch
assert ieee_fp32()  # the fp32 checks assume IEEE fp32 matrix products
first8 = [i for i, it in enumerate(ARC) if len(it[2]) == 4][:8]
items = [FORMATS['cloze'][i] for i in first8]
letter_prompts = [FORMATS['letter0'][i][0] for i in first8]
model, tok = d2l.load_hf(BASES[1], dtype=torch.float32)
rows = [(BASES[1], *r)
        for r in scorer_errors(model, tok, items, letter_prompts)]
del model
d2l.lm_free()
base32, tok32 = d2l.load_hf(BASES[0], dtype=torch.float32)  # kept below
rows += [(BASES[0], *r)
         for r in scorer_errors(base32, tok32, items, letter_prompts)]
if GPU:  # bf16: both read one hidden state through an fp32 output layer
    base16, _ = d2l.load_hf(BASES[0])  # kept below
    letters = d2l.score_choices(base16, tok32, letter_prompts,
                                [' A', ' B', ' C', ' D'], 'sum', batch_size=1)
    labels = d2l.label_logprobs(base16, tok32, letter_prompts, list('ABCD'),
                                batch_size=1)
    rows.append((BASES[0], 'letters vs label_logprobs, bf16',
                 (letters.log_softmax(-1) - labels).abs().max().item(), 1e-5))
print(pd.DataFrame(rows, columns=['model', 'check', 'max error', 'tolerance'])
      .to_string(index=False, float_format='%.1e'))
assert all(err < tol for *_, err, tol in rows)
```

在加载器的报告之下，每一个误差都低于其容差：对照手写循环以及在批量大小之间低于 $10^{-4}$ 奈特（nat），对照 `label_logprobs` 低于 $10^{-5}$，bf16 与 fp32 都如此。打分器加总了正确的项，字母格式是 :numref:`sec_lm_prompting` 的读出换了一个名字。左填充对两种架构（architecture）在 fp32 中都无害。这一限制要紧。在 fp32 中，Qwen3.5 运行其循环层的参考代码，而下面的实验在 bf16 中运行，并用一个融合计算核（fused kernel）代替它（:numref:`sec_lm_hf_models`）。在那里，两种架构的批量大小都不再一致，:numref:`subsec_lm_nondeterminism` 测量差多少。Qwen3.5-0.8B 移动得比没有循环层的 Qwen3-0.6B 更少，因此没有任何东西指向泄漏。

### 长度归一化（Length Normalization）

求和 :eqref:`eq_lm_loglik` 是一个字符串的对数概率，而长字符串是不大可能的。每一个再加的词元都把概率乘以一个小于一的因子，因此无论问题是什么，求和都偏爱短答案。那是缺陷吗？若我们想知道模型最可能写出哪个字符串，它不是。若我们想知道模型觉得哪个答案最合适，答案的长度就不应当对它不利。通常的修补把求和除以一个长度。让我们算出这何时改变预测。

取两个选项，$a$ 有 $l_a$ 个词元，$b$ 更少，$l_b < l_a$，并设 $m_a = \ell_a / l_a$ 和 $m_b = \ell_b / l_b$ 为它们每个词元的平均对数概率，二者都为负。均值规则在 $|m_a| < |m_b|$ 时选 $a$。求和规则在 $l_a |m_a| < l_b |m_b|$ 时选 $a$，这要求更多，因为 $a$ 更长。当第一个条件成立而第二个失败时，两条规则意见不同：

$$
1 < \frac{|m_b|}{|m_a|} < \frac{l_a}{l_b}.
$$
:eqlabel:`eq_lm_norm_flip`

用话说，较长的答案按词元更好，但好得不够补偿它的长度。于是均值选长答案，求和选短答案。二者没有别的方式意见不同：当均值偏好较短的答案时，求和更偏好它。

对最小的情形，我们回到植物，用我们虚构的数字。（测得的数字在本小节末尾。）假定一个模型给 `' carbon dioxide'` 的两个词元各以对数概率 $-1.0$ 奈特，求和 $-2.0$，并给 `' oxygen'` 的单个词元 $-1.5$。比率 1.5 落在 1 与 2 之间，因此均值选二氧化碳，求和选氧气。正确答案因为有两个词元长而输掉。在 $|m_a|$ 和 $|m_b|$ 的平面上，该条件描述过原点的两条线之间的一个楔形，并且随着长度变得更不相等，楔形张开。这给我们一个可检验的预测：在选项长度相差更多的条目上，规则应当更经常意见不同。当所有选项长度相同时，楔形是空的，这就是字母格式——每个选项一个词元——不需要归一化的原因。

词元属于分词器，因此框架更愿意除以答案的字符数或字节数。`norm='char'` 和 `norm='byte'` 这样做，二者只对 ASCII 之外的文本不同。三种比率都去掉对短答案的偏好。它们保留另一种：由常见词构成的答案比由罕见词构成的答案更可能，无论问题是什么。:citet:`brown2020language` 在 GPT-3 论文中遇见了这一点。在大多数任务上，他们按每个词元的概率比较答案。在 ARC 和另外两个任务上，他们减去同一答案在光秃提示 `Answer:` 之后的对数概率，因为那在开发数据上给出更好的结果：

$$
\ell(c \mid x) - \ell(c \mid \texttt{Answer:}).
$$

这个差估计问题与答案的点互信息（pointwise mutual information, PMI）（:numref:`subsec_mdl-pmi`）：问题把答案的概率抬高了多少。一个常见词并不因为常见而得到任何好处，因为它在 `Answer:` 之后也常见。OLMES 为 ARC-Challenge 规定这条规则。它对每个选项需要第二次前向传播，而这正是格式 `uncond` 的用途。

我们现在对一条完形提示有四条规则：求和、每个词元和每个字符的比率，以及 PMI。哪一条是对的？每一条都可以辩护，并且它们是不同的规则。一份报告至少能做的，是说明它用了哪一条。

打分器已经核对，规则已经摆上桌面，因此我们终于可以把开篇的问题交给一个模型。下一个单元格用 Qwen3-0.6B-Base 在 fp32 中给植物问题的四个选项打分。对每个选项，它打印两个长度、四条规则下各自的分数，以及字母格式中该选项字母的对数概率，在四个字母上重新归一化。

```{.python .input #scoring-plants-rules}
%%tab pytorch
prompt, choices = d2l.format_mc(question, options)  # the plants, cloze
c = d2l.score_choices(base32, tok32, [prompt], [choices], batch_size=1,
                      return_components=True)
u = d2l.score_choices(base32, tok32, ['Answer:'], [choices], batch_size=1,
                      return_components=True)  # after the bare prompt
ll, n_tok, n_chr = (v[0].numpy() for v in (c.ll, c.n_tokens, c.n_chars))
rules = {'sum': ll, 'per token': ll / n_tok, 'per char': ll / n_chr,
         'PMI': ll - u.ll[0].numpy()}
letter_prompt, letters = d2l.format_mc(question, options, 'letter')
rules['letter'] = d2l.score_choices(base32, tok32, [letter_prompt],
                                    [letters], 'sum', batch_size=1)[0]
rules['letter'] = rules['letter'].log_softmax(-1).numpy()  # over 4 letters
print(f'{BASES[0]}, fp32, log-probabilities in nats')
print(pd.DataFrame({'tokens': n_tok, 'chars': n_chr, **rules},
                   index=options).round(3).to_string())
print(textwrap.fill('picked: ' + ', '.join(
    f'{r} {options[v.argmax()]!r}' for r, v in rules.items()), 79,
    subsequent_indent='    '))
```

二氧化碳在每一条规则下都获胜。模型是对的，并且这一次我们所有的规则都一致。各列显示一致如何发生。在求和之下，`' carbon dioxide'` 的两个词元合计 $-7.8$ 奈特，`' oxygen'` 的单个词元 $-8.9$，因此较长的答案尽管更长仍领先一个奈特。用 :eqref:`eq_lm_norm_flip` 的术语，每个词元的均值是 $-3.9$ 和 $-8.9$。它们的比率大约是 2.3，楔形在 $l_a / l_b = 2$ 处结束。模型偏好二氧化碳，偏好得足以补偿第二个词元，尽管并不多：若它觉得氧气再多一点超过一个奈特更可能，求和就会选氧气，正如我们虚构的情形。

PMI 列说明问题抬高了每一个选项的概率，抬高 2.5 到 4.3 奈特，并且二氧化碳抬得最多。在字母格式中，模型给 B 对数概率 $-0.15$，即大约 0.86 的概率。因此开篇的问题有了答案，并且在这里是同一个答案五次。不过一个条目对一种约定什么也了结不了。在 500 道考题上，规则常常分道扬镳，并且在 :numref:`subsec_lm_flips` 我们将遇见一位农夫，他的问题从一个模型得到三个不同的答案。

### 与参考框架的一致（Agreement with a Reference Harness）

一种约定只有在它的两种实现返回同样的数时才达到目的。开放模型的许多已发表分数来自 lm-evaluation-harness，因此我们逐条把我们的打分器与它比较。我们在开头登记的文件之一，持有框架在 Qwen3-0.6B-Base 下对 ARC-Challenge 前 200 个测试条目的对数似然（log-likelihood），在 fp32 中一次一个条目计算，以及它在指标 `acc` 和 `acc_norm` 下的预测。这些对应我们的 `'sum'` 和 `'char'`。文件记录模型的修订（revision）和数据集的提交，单元格断言二者都是我们所使用的。

```{.python .input #scoring-harness-compare}
%%tab pytorch
with open(d2l.download_keyed('lm-eval-reference-arc-v1')) as f:
    ref = json.load(f)
assert ref['dataset_revision'] == re.search(  # the pinned ARC commit
    r'/resolve/([0-9a-f]{40})/', d2l.DATA_HUB['arc-challenge-test'][0])[1]
assert ref['model'] == BASES[0]
assert ref['model_revision'] == d2l.HF_REVISIONS[BASES[0]]
first200 = arc_test[:200]  # in dataset order, as the harness ran them
assert [it[0] for it in first200] == [r['id'] for r in ref['items_data']]
prompts, choices = zip(*[d2l.format_mc(q, o) for _, q, o, _ in first200])

def against_harness(c, setting):
    """Largest |ll| difference and the predictions that differ, per norm."""
    diff, n_differ = 0.0, {}
    for i, r in enumerate(ref['items_data']):
        diff = max([diff] + [abs(c.ll[i, j].item() - v)
                             for j, v in enumerate(r['ll'])])
    for norm, key in (('sum', 'pred_acc'), ('char', 'pred_acc_norm')):
        s = c.ll / (1 if norm == 'sum' else c.n_chars)
        pred = s.argmax(-1).tolist()
        bad = [(r['id'], p, r[key], (s[i, p] - s[i, r[key]]).item())
               for i, (r, p) in enumerate(zip(ref['items_data'], pred))
               if p != r[key]]
        n_differ[norm] = len(bad)
        for item, p, h, gap in bad:
            print(f'    {setting}, {norm}: {item} ours {"ABCDE"[p]}, '
                  f'harness {"ABCDE"[h]}, margin {gap:.2e}')
    print(f'{setting}: max |ll difference| {diff:.1e}; predictions that '
          f'differ: {n_differ}')
    return diff, n_differ
```

我们像框架那样，在 fp32、批量大小 1 下给同样的 200 个条目打分，然后在 bf16、批量大小 8 下打分，那是下面实验的设置。若 fp32 是参考，为什么用 bf16？这些检查点以 bf16 存储，并且通常以它运行，内存是 fp32 的一半，并带有 :numref:`sec_lm_hf_models` 的融合计算核。一个模型应当按它将被使用的方式打分。

```{.python .input #scoring-harness-fixture}
%%tab pytorch
assert ieee_fp32()
diff, n_differ = against_harness(d2l.score_choices(
    base32, tok32, prompts, choices, batch_size=1, return_components=True),
    'fp32, batch 1')
assert diff < 2e-3 and max(n_differ.values()) <= 2
if GPU:
    against_harness(d2l.score_choices(base16, tok32, prompts, choices,
                                      return_components=True),
                    'bf16, batch 8')
    del base16
    d2l.lm_free()
```

在 fp32 中，200 个条目全部选项上的最大差值低于 $10^{-3}$ 奈特，并且在任一规则下没有预测不同。匹配依赖于一个容易弄错的细节：`acc_norm` 除以选项*不含*其前导空格的长度，每一个分母多一个字符，就会重排几乎并列的选项。在 bf16 中结果不同。单个对数似然移动多达 0.9 奈特，每条规则下有五个预测不同。对其中每一个，输出打印我们的选项在我们的分数中领先框架的选项多少，它称之为裕度（margin），并且在全部十个条目上，两个选项彼此靠近的程度超过分数的移动。参考仍然是 fp32 文件。因此这十个条目显示精度（precision）和批量对一个分数做什么，并且它们对框架什么也不说。

## 连续文本的似然（Likelihood of Running Text）
:label:`subsec_lm_bpb`

一道多项选择题在一小把词元上测试模型。语言模型最古老的测试使用一段文本的每一个词元：模型预测普通书写有多好？

### 跨分词器的每字节比特（Bits per Byte across Tokenizers）

在 :numref:`subsec_bits-per-byte` 中，我们用每个词元的困惑度（perplexity）测量这一点，看见它依赖于一个词元是什么，并通过把总惊异度（surprisal）除以文本的字节数来修补它。对一段 $B$ 字节、被分词器切成 $T$ 个词元的文本，

$$
\textrm{bpb} = \frac{1}{B} \sum_{t=1}^{T} -\log_2 P(x_t \mid x_{<t})
= \frac{T}{B} \log_2 \textrm{PPL},
$$
:eqlabel:`eq_lm_bpb`

其中 PPL 是每个词元的困惑度。困惑度为 16 的模型在一个词元上花费 $\log_2 16 = 4$ 比特，若其分词器把每四个字节做成一个词元，$T/B = 0.25$，它花费每字节 1 比特。在那更早的一节里，分词器是我们自己的。这里事情是实际的。两个模型家族有不同的分词器，输出层分别为 151,936 和 248,320 行，它们的困惑度不能按原样比较。

`d2l.bits_per_byte` 对一份文本列表计算 :eqref:`eq_lm_bpb`。它的两个决定本身就是约定。第一个关系到文本的第一个词元，它没有上下文（context）。函数在每一段文本前面放一个*文档边界词元*（document-boundary token）`<|endoftext|>`，即在这些模型的预训练（pretraining）数据中分隔文档的词元。它充当上下文并且不被打分，使得文本的每一个字节都被打分。第二个关系到比我们愿意处理的上下文更长的文本。它们在重叠窗口中打分，我们在第一次测量之后回到它们。

```{.python .input #scoring-bits-per-byte}
%%tab pytorch
#@save
def bits_per_byte(model, tokenizer, texts, ctx_len=2048, stride=None,
                  batch_size=4):
    """Bits per UTF-8 byte of texts: total negative log-likelihood in nats
    over ln 2 times the total bytes. Each text is put in Unicode NFC form
    (as Qwen's tokenizers do themselves, so the bytes counted are those
    scored), tokenized whole (no BOS) and preceded by one unscored
    document-boundary token (Qwen3: 151643, Qwen3.5: 248044); without one,
    its first tokens go unscored (see _lm_unscored_head). Windows of
    ctx_len input tokens (capped at the model's maximum input length, with
    a warning) advance by stride (default ctx_len // 2) and score every
    token once, the first window ctx_len tokens and each later one stride
    tokens, each with at least ctx_len - stride + 1 tokens of context;
    texts are scored independently. A model with a plain linear output
    layer runs its decoder on batch_size windows and projects the scored
    positions in fp32, 1,024 at a time; any other model runs one window at
    a time on its own logits."""
    import unicodedata
    texts = [texts] if isinstance(texts, str) else list(texts)
    texts = [unicodedata.normalize('NFC', str(t)) for t in texts]
    ctx_len = d2l._lm_ctx_len(model, ctx_len)
    stride = ctx_len // 2 if stride is None else stride
    if ctx_len < 1 or not 1 <= stride <= ctx_len:
        raise ValueError(f'need 1 <= stride <= ctx_len, got {stride}, '
                         f'{ctx_len}')
    b, windows, n_bytes = d2l._lm_boundary_id(tokenizer), [], 0
    for text, ids in zip(texts, d2l._lm_encode(tokenizer, texts)):
        if not ids:
            continue
        n_bytes += len(text.encode('utf-8'))
        if b is None:  # the text's first tokens have no context
            first, unscored = d2l._lm_unscored_head(tokenizer, text, ids)
            seq, n_bytes = ids, n_bytes - unscored
        else:  # the boundary token is the first one's context
            first, seq = 1, [b] + ids
        done = first - 1  # targets seq[first:done + 1] are scored
        while done < len(seq) - 1:  # inputs seq[start:end] predict
            end = min(max(ctx_len, done + 1) if done == first - 1
                      else done + stride, len(seq) - 1)
            start = max(end - ctx_len, 0)  # seq[start + 1:end + 1]
            windows.append((seq[start:end], seq[done + 1:end + 1]))
            done = end
    if not n_bytes:
        raise ValueError('no text to score')
    head = d2l._label_output_layer(model)  # a plain linear layer, or None
    if head is not None:
        W = head.weight.float()
        bias = None if head.bias is None else head.bias.float()
    size = 1 if head is None else batch_size
    device, nll = next(model.parameters()).device, 0.0
    for s in range(0, len(windows), size):
        w = windows[s:s + size]
        y = torch.tensor([t for _, ys in w for t in ys], device=device)
        with torch.inference_mode():
            if head is None:  # the model's own logits
                H = d2l._lm_cont_logits(model, [x for x, _ in w],
                                        [len(ys) for _, ys in w])
            else:  # right padding: decoder states of the scored positions
                T = max(len(x) for x, _ in w)
                X = torch.tensor([x + [0] * (T - len(x)) for x, _ in w],
                                 device=device)
                mask = (torch.arange(T, device=device) < torch.tensor(
                    [len(x) for x, _ in w], device=device)[:, None]).long()
                H = d2l._lm_unwrap(model).get_decoder()(
                    input_ids=X, attention_mask=mask,
                    use_cache=False).last_hidden_state
                H = torch.cat([H[k, len(x) - len(ys):len(x)]
                               for k, (x, ys) in enumerate(w)])
            for i in range(0, len(y), 1024):  # fp32, 1,024 at a time
                z = H[i:i + 1024].float()
                z = z if head is None else F.linear(z, W, bias)
                nll += F.cross_entropy(z, y[i:i + 1024],
                                       reduction='sum').item()
    return nll / (math.log(2) * n_bytes)
```

我们测量三段文本。第一段是 wikitext-2 的测试划分，六十篇维基百科文章，也是为此目的的标准文本。另外两段来自第二份固定输入文件：本书两节的散文，以及绘制其图的脚本之一，全部写在两个模型家族都已发布之后。为什么要两种文本？截至 2016 年的维基百科对两个模型都可用，并且几乎肯定是它们预训练数据的一部分。模型训练时还不存在的文本不可能是。

```{.python .input #scoring-texts}
%%tab pytorch
with open(d2l.download_keyed('lm-heldout-texts-v1')) as f:
    HELD = {t['name']: unicodedata.normalize('NFC', t['text'])
            for t in json.load(f)['texts']}
title = re.compile(r' = [^=].* = ')  # a top-level heading starts an article;
WIKI, prev = [], ''  # it follows an empty row (text rows can match too)
for line in pd.read_parquet(d2l.download_keyed('wikitext-2-raw-test')).text:
    if prev == '' and title.fullmatch(line.rstrip('\n')):
        WIKI.append('')
    if WIKI:
        WIKI[-1] += line
    prev = line
WIKI = [unicodedata.normalize('NFC', a) for a in WIKI]
assert len(WIKI) == 60  # the articles of wikitext-2's test split
BPB_TEXTS = {'wikitext-2': WIKI, 'held-out prose': [HELD['prose']],
             'held-out code': [HELD['code']]}
for name, texts in BPB_TEXTS.items():
    print(f'{name}: {len(texts)} text(s), '
          f'{sum(len(t.encode("utf-8")) for t in texts):,} bytes')
```

维基百科文本有 130 万字节，两段留出（held-out）文本分别有 68,000 和 56,000。在我们信任该函数之前，我们把它与一个缓慢的参考比较，后者逐窗口计算完整 logit，并计数每个词元被打分多少次。

```{.python .input #scoring-bpb-check}
%%tab pytorch
def naive_nll(model, tok, text, ctx_len, stride):
    """Total NLL in nats from full logits, window by window as
    bits_per_byte places them, and how often each position is scored."""
    seq = [d2l._lm_boundary_id(tok)] + tok(text, add_special_tokens=False
                                       ).input_ids
    nll, times, done = 0.0, np.zeros(len(seq), dtype=int), 0
    while done < len(seq) - 1:
        end = min(ctx_len if done == 0 else done + stride, len(seq) - 1)
        start = max(end - ctx_len, 0)  # seq[start:end] predicts the next
        with torch.inference_mode():
            z = model(torch.tensor([seq[start:end]], device=model.device))
        lp = z.logits[0].float().log_softmax(-1).cpu()
        t = torch.arange(done + 1, end + 1)  # the targets scored here
        nll -= lp[t - 1 - start, torch.tensor(seq)[t]].sum().item()
        times[t] += 1
        done = end
    return nll, times

assert ieee_fp32()
ids = tok32(HELD['prose'], add_special_tokens=False).input_ids
for n, ctx_len, stride in ((300, 512, 512), (3000, 512, 256)):
    text = tok32.decode(ids[:n])
    bpb = d2l.bits_per_byte(base32, tok32, text, ctx_len, stride)
    nll, times = naive_nll(base32, tok32, text, ctx_len, stride)
    full = nll / (math.log(2) * len(text.encode('utf-8')))
    assert times[0] == 0 and (times[1:] == 1).all()  # the reference scores
    # each token once, so matching it to 1e-6 tests bits_per_byte's windows
    print(f'{len(times) - 1:,} tokens, ctx {ctx_len}, stride {stride}:')
    print(f'    bpb {bpb:.6f}, full logits {full:.6f}, relative difference '
          f'{abs(bpb - full) / full:.1e}')
    assert abs(bpb - full) / full < 1e-6
del base32
d2l.lm_free()
```

两次运行都与参考一致到七位数字，单元格中的断言确认参考给每个词元打分一次，并且从不给边界词元打分。下一个单元格是管道：两个辅助函数，组装一行结果，并把这次运行与登记的表比较。

```{.python .input #scoring-bpb-def}
%%tab pytorch
def bpb_row(model_id, model, tok, text, ctx_len, stride):
    """Tokens, bytes, token perplexity and bits per byte of BPB_TEXTS[text]."""
    texts = BPB_TEXTS[text]
    T = sum(map(len, tok(texts, add_special_tokens=False).input_ids))
    B = sum(len(t.encode('utf-8')) for t in texts)
    bpb = d2l.bits_per_byte(model, tok, texts, ctx_len, stride)
    nll = bpb * math.log(2) * B  # nats
    vocab = d2l._lm_unwrap(model).config.get_text_config().vocab_size
    return dict(model=model_id, vocab=vocab,  # rows of the output layer
                boundary=d2l._lm_boundary_id(tok), text=text, ctx=ctx_len,
                stride=stride, T=T, B=B, nll=nll, bpb=bpb,
                ppl_tok=math.exp(nll / T))

def bpb_agreement(rows):
    """This run's rows against the registered table."""
    key = ARTIFACTS['bpb'][0]
    path = d2l.lm_registered(key)
    if path is None:
        return print(f'{key} is not registered yet')
    both = pd.DataFrame(rows).merge(pd.read_csv(path), suffixes=('', '_reg'),
                                    on=['model', 'text', 'ctx', 'stride'])
    print(f'{len(both)} of {len(rows)} rows in {key}; max |bpb '
          f'difference| {(both.bpb - both.bpb_reg).abs().max():.1e}')

def bpb_table(rows):
    """This run's rows if it regenerates the table, else the registered
    one."""
    return pd.DataFrame(rows) if 'bpb' in RERUN else pd.read_csv(
        result('bpb'))
```

现在是测量：两个基座模型在三段文本上，窗口为 2,048 个词元。对每一对，表给出词元数 `T` 和字节数 `B`、每字节词元 `tpb`、每个词元的困惑度以及每字节比特。

```{.python .input #scoring-bpb-models}
%%tab pytorch
bpb_rows = []
if GPU:
    for m in BASES:
        model, tok = d2l.load_hf(m)
        bpb_rows += [bpb_row(m, model, tok, t, 2048, 1024) for t in BPB_TEXTS]
        del model
        d2l.lm_free()
    bpb_agreement(bpb_rows)
bpb = bpb_table(bpb_rows).assign(model=lambda d: d.model.str.removeprefix(
    'Qwen/'), tpb=lambda d: d['T'] / d['B'])  # tokens per byte
for m, d in bpb.groupby('model', sort=False):
    print(f'{m}: boundary token {d.boundary.iloc[0]}, output layer of '
          f'{d.vocab.iloc[0]:,} rows')
main = bpb[(bpb.ctx == 2048) & (bpb.stride == 1024)]
print(main.set_index(['text', 'model'])[['T', 'B', 'tpb', 'ppl_tok', 'bpb']]
      .round(3).to_string())
tpb = main.pivot(index='text', columns='model', values='tpb')
print('tokens per byte, Qwen3 over Qwen3.5:')
for text, r in (tpb[BASES[0][5:]] / tpb[BASES[1][5:]]).items():
    print(f'    {text}: {r:.3f}')
```

在加载器的报告之下，第一行说这次运行把六行登记结果复现到大约四位小数。现在看表。首先考虑 Qwen3-0.6B-Base 对散文和对代码的两行。它在代码上的困惑度是 3.4，是它在散文上 10.5 的三分之一，这似乎在说代码容易三倍。但代码每字节取 0.36 个词元，散文 0.26，因此在代码上模型把比特花在更多、更小的词元上：每字节 0.64 比特对照 0.88。代码大约容易四分之一。即使对一个模型和一个分词器，两段文本上的困惑度也不可比较。

在两个模型之间，分词器结果比它们的词表大小所暗示的更接近。在维基百科和我们的散文上，它们的每字节词元一致到大约 1% 以内，困惑度和每字节比特说的是同一件事。在代码上，Qwen3 的分词器需要大约少 4% 的词元。在那里，困惑度 3.41 和 3.63 把两个模型按每个词元的比特拉开 5%，而每字节比特 0.64 和 0.71 把它们拉开 10%：按词元的比较只显示差距的一半。在这张表里，两种度量从未把模型排成不同顺序，因此没有发生什么戏剧性的事。换算仍然是我们有权做的唯一比较。

还有一次比较诱人得出结论。在维基百科上两个模型都接近 0.81，低于我们散文上的 0.88 和 0.87。把那个差叫做记忆（memorization）很诱人，我们应当抵制。两段文本同时在两个方面不同。一段可用于训练，另一段不可用；一段是百科全书，另一段是关于 GPU 的教科书。一次比较不能把两种效应分开。

### 滑动窗口（Sliding Windows）

一个模型一次读取有限数目的词元，而大多数维基百科文章更长。因此 `bits_per_byte` 在 `ctx_len` 个词元的窗口中给一段长文本打分，窗口按 `stride` 个词元前进。第一个窗口给它的全部词元打分。每一个更晚的窗口只给它最后 `stride` 个词元打分，并用它们前面的词元作为上下文，使得每一个词元被打分一次。

一个小情形显示这种模式。设文本在边界词元 $t_0$ 之后有十个词元 $t_1, \ldots, t_{10}$，`ctx_len` 为 4，`stride` 为 2。第一个窗口读取 $t_0, \ldots, t_3$ 并给 $t_1$ 到 $t_4$ 打分。第二个读取 $t_2, \ldots, t_5$ 并给 $t_5$ 和 $t_6$ 打分，第三个给 $t_7$ 和 $t_8$ 打分，第四个给 $t_9$ 和 $t_{10}$ 打分。十个词元各被打分一次，来自四个各有四个位置的窗口。

一般地，模型为 $T$ 个被打分的词元处理大约 $T \cdot \texttt{ctx\_len} /
\texttt{stride}$ 个位置。窗口一半的步幅把工作加倍，作为回报，第一个窗口之后没有任何词元是从少于半个窗口的上下文预测的。那有多要紧？我们用 Qwen3-0.6B-Base 在两种窗口长度上给维基百科打分，每一种都带整个窗口的步幅以及它的一半。

```{.python .input #scoring-bpb-windows}
%%tab pytorch
WINDOWS = [(512, 512), (512, 256), (2048, 2048)]  # (ctx, stride)
if GPU:
    model, tok = d2l.load_hf(BASES[0])
    rows = [bpb_row(BASES[0], model, tok, 'wikitext-2', c, s)
            for c, s in WINDOWS]
    del model
    d2l.lm_free()
    bpb_agreement(rows)
    bpb_rows += rows
    if 'bpb' in RERUN:
        d2l.lm_save_rerun(ARTIFACTS['bpb'][1], lambda path: pd.DataFrame(
            bpb_rows).to_csv(path, index=False, float_format='%.10g'))
bpb = bpb_table(bpb_rows)
w = bpb[(bpb.model == BASES[0]) & (bpb.text == 'wikitext-2')]
print(w.assign(step=np.where(w.stride == w.ctx, 'stride = ctx',
                             'stride = ctx/2'))
      .pivot(index='ctx', columns='step', values='bpb').round(4))
```

同一个模型在同一段文本上的分数介于每字节 0.81 与 0.93 比特之间。用不重叠的 512 个词元窗口时，每个窗口的开头词元几乎从无物预测，分数比同样长度的重叠窗口高 0.06。更长的窗口和重叠的窗口都给一个词元更多上下文，并且都降低分数。窗口设置与边界词元同样属于约定，一个不带它们的每字节比特数字不能与另一个比较。

## 生成的答案（Generated Answers）
:label:`subsec_lm_generative`

到目前为止模型还没有写出一个词。我们比较了我们提供的文本的概率。语言模型的大多数用法不同：模型写，并且必须有人决定它所写的是否正确。对自由文本有诸如 chrF 和 BLEU 的重叠度量（:numref:`sec_seq2seq`），它们计数输出与参考共享的字符或词序列，并且对二者此外一无所知。对有确定答案的任务我们可以做得更好。我们在输出中找到答案，并把它与钥匙（key）比较。找到它是精细的部分。

### 答案提取（Answer Extraction）

GSM8K 的第一道训练题读作：Natalia 四月向她的 48 个朋友卖了回形针，五月卖了其中一半；她一共卖了多少？被问到这一点的模型并不回复 `72`。它用一段话回复，而这段话里某处是它所意指的数字。找到这个数字的函数称为*提取器*（extractor），或解析器。GSM8K 的参考解答以诸如 `#### 72` 的一行结束，`d2l.extract_answer` 按这个顺序在三处寻找数字：最后一个 `####` 之后、最后一个 “the answer is” 之后，以及除非 `strict=True`，在文本末尾，那里它取全部数字中的最后一个。用 `kind='boxed'` 时它返回最后一个 `\boxed{...}` 的内容，那是我们稍后将用来索取字母的形式。

```{.python .input #scoring-extract-answer}
%%tab pytorch
#@save
def extract_answer(text, kind='gsm8k', strict=False):
    """The answer a generated text commits to, as a string, or None.
    'gsm8k': the first number after the last '####', else after the last
    'the answer is' (any case), else, unless strict, the last number in the
    text; commas and '$' are removed and the number is normalized ('1,000'
    and '1000.00' give '1000', '-0.50' and '−0.50' give '-0.5'); a hyphen
    right after a letter, digit or point is not a sign ('10-15' gives
    '15'). 'boxed': the content
    of the last \\boxed{...} whose braces match, stripped."""
    if kind == 'boxed':
        found, i = None, text.find('\\boxed{')
        while i != -1:
            depth = 0
            for j in range(i + 6, len(text)):  # from the opening brace
                depth += {'{': 1, '}': -1}.get(text[j], 0)
                if depth == 0:
                    found = text[i + 7:j].strip()
                    break
            i = text.find('\\boxed{', i + 1)
        return found or None
    if kind != 'gsm8k':
        raise ValueError(f'unknown kind: {kind!r}')
    from decimal import Decimal
    number = re.compile(r'(?:(?<![\w.])[-\u2212])?\$?'  # sign, not hyphen
                        r'(?:\d[\d,]*(?:\.\d+)?|\.\d+)')

    def normalize(s):
        d = Decimal(s.translate({ord(','): None, ord('$'): None,
                                 0x2212: '-'}))
        if d == d.to_integral_value():
            return str(int(d))
        return format(d.normalize(), 'f')
    for marker in ('####', 'the answer is'):
        ends = [k.end() for k in re.finditer(re.escape(marker), text, re.I)]
        m = number.search(text, ends[-1]) if ends else None
        if m:
            return normalize(m.group())
    found = None if strict else number.findall(text)
    return normalize(found[-1]) if found else None
```

十二条字符串显示这些规则做什么。

```{.python .input #scoring-extract-check}
%%tab pytorch
cases = [  # (text, kind, expected)
    ('so she has 18 left.\n#### 18', 'gsm8k', '18'),
    ('#### 1,234', 'gsm8k', '1234'),
    ('The total is $1,000.', 'gsm8k', '1000'),
    ('The temperature drops to -7 degrees.\n#### -7', 'gsm8k', '-7'),
    ('He pays 3.50 each, 2 times: 7.00.', 'gsm8k', '7'),
    ('The answer is 42.', 'gsm8k', '42'),
    ('the answer is 12, not 15 as first thought', 'gsm8k', '12'),
    ('First 5 apples, then 3 more, so 8 apples in all', 'gsm8k', '8'),
    ('I cannot tell from the question.', 'gsm8k', None),
    (r'So \boxed{B}, or perhaps \boxed{C}.', 'boxed', 'C'),
    (r'\boxed{ \frac{1}{2} }', 'boxed', r'\frac{1}{2}'),
    (r'The letter is B.', 'boxed', None)]
for text, kind, want in cases:
    got = d2l.extract_answer(text, kind)
    assert got == want, (text, got, want)
    print(f'{kind:5s} {got!s:12s} {text[:48]!r}')
```

标记胜过位置：第七条字符串给出 12，尽管 15 来得更晚。没有标记时取最后一个数字，这对苹果是对的，对一条以关于别的东西的评语结束的解答则会是错的。

要看见提取器在真实输出上工作，我们需要真实输出。我们请我们的一对模型解 100 道 GSM8K 题。每一条提示是 :numref:`subsec_lm_formats` 的 `chat_multi` 布局中的一段对话，其中每一个演示是它自己的一个用户回合和一个助手回合：前四道训练题及其参考解答，然后是题目。单元格打印 Qwen3-0.6B 所接收的第一条提示。它还定义我们将比较的三个提取器：一个只接受 `####` 行的、严格的那个，以及带其最后数字回退（fallback）的默认那个。

```{.python .input #scoring-gsm8k-prompts}
%%tab pytorch
GSM_DEMOS = [(q, re.sub(r'<<[^>]*>>', '', a))  # calculator notes removed
             for q, a in zip(gsm_train.question[:4], gsm_train.answer[:4])]
GSM_PROMPTS = [d2l.fewshot_prompt(GSM_DEMOS, q, template='chat_multi')
               for q in gsm_test.question.iloc[GSM_IDS]]
GSM_GOLD = [d2l.extract_answer(a) for a in gsm_test.answer.iloc[GSM_IDS]]
GSM_SAMPLER = dict(chat=True, enable_thinking=False, strategy='sample',
                   temperature=0.7, p=0.8, k=20, max_new_tokens=320)

def hash_only(text):
    """The number after the last '####', GSM8K's answer line, or None."""
    found = re.findall(r'####\s*(\$?-?[\d,]*\.?\d+)', text)
    return d2l.extract_answer('#### ' + found[-1]) if found else None

EXTRACTORS = {'#### only': hash_only,
              'strict': lambda text: d2l.extract_answer(text, strict=True),
              'last number': d2l.extract_answer}
tok = transformers.AutoTokenizer.from_pretrained(
    PAIR[0], revision=d2l.HF_REVISIONS[PAIR[0]])
text = tok.apply_chat_template(GSM_PROMPTS[0], tokenize=False,
                               add_generation_prompt=True,
                               enable_thinking=False)
first = text.index('<|im_end|>', text.index('<|im_start|>assistant')) + 11
last = text.rindex('<|im_start|>user')  # the question
for line in (text[:first] + '[three more demonstrations]\n' +
             text[last:]).split('\n'):
    print(textwrap.fill(line, 79))
```

提示以 `enable_thinking=False` 产生的空思考（thinking）块结束（:numref:`subsec_lm_templates`）。演示的解答以 `#### 72` 之类结束，因此模仿它们的模型会写出这样一行。

对每一道题，我们通过采样（sampling）为每个模型抽取八条解答，每一道题的第 $j$ 个样本用随机种子 $j$，并且最多 320 个新词元。采样器设置是 Qwen3 模型卡（model card）为不带思考的答案所推荐的那些。两个模型都使用它们，尽管 Qwen3.5-0.8B 的卡片为那个模型推荐另一些。这 1,600 段文本是后面各小节所读取的*样本池*（pool）。

生成它们是昂贵的一步，因此除非 `D2L_RERUN` 要求一份新的，单元格加载登记的样本池。

```{.python .input #scoring-gsm8k-pool}
%%tab pytorch
def gsm_records(model_id, gens, j):
    return [dict(model=model_id, revision=d2l.HF_REVISIONS[model_id],
                 problem_id=int(i), sample_idx=j, seed=j,
                 settings=GSM_SAMPLER, text=g.text,
                 n_tokens=len(g.token_ids), finish_reason=g.finish_reason,
                 **{'answer_' + k: f(g.text) for k, f in
                    zip(['hash', 'strict', 'loose'], EXTRACTORS.values())},
                 gold=gold, correct=EXTRACTORS['strict'](g.text) == gold)
            for i, g, gold in zip(GSM_IDS, gens, GSM_GOLD)]

if 'gsm8k-samples' in RERUN:
    records, tic = [], time.time()
    for m in PAIR:
        model, tok = d2l.load_hf(m)
        for j in range(8):  # sample j of every problem, with seed j
            records += gsm_records(m, d2l.generate(
                model, tok, GSM_PROMPTS, seed=j, batch_size=50,
                **GSM_SAMPLER), j)
        del model
        d2l.lm_free()
    print(f'{len(records):,} samples in {(time.time() - tic) / 60:.1f} '
          f'min, {d2l.lm_peak()}')
    key, file = ARTIFACTS['gsm8k-samples']
    d2l.lm_save_rerun(file, lambda path: d2l.write_jsonl(path, records))
    path = d2l.lm_registered(key)
    if path is not None:
        both = pd.DataFrame(records).merge(
            d2l.read_jsonl(path), on=['model', 'problem_id', 'sample_idx'])
        print(f'texts as in {key}: {(both.text_x == both.text_y).sum()} '
              f'of {len(both)}')
pool = d2l.read_jsonl(result('gsm8k-samples'))
assert all(s == GSM_SAMPLER for s in pool.settings)  # as the pool records
print('sampler of the pool:')
for k, v in GSM_SAMPLER.items():
    print(f'    {k}={v}')
print(pd.DataFrame({
    'samples': pool.groupby('model').size(),
    'cut at the budget': (pool.finish_reason == 'length').groupby(
        pool.model).mean().round(3),
    'mean tokens': pool.groupby('model').n_tokens.mean().round(0)}))
```

Qwen3-0.6B 的解答平均大约 150 个词元，其中不到 5% 达到 320 的预算。Qwen3.5-0.8B 写出更长的解答，其样本的 22.5% 在结束之前被切断。记住这个数。被切断的解答没有给出答案，因此我们在这个样本池上为 Qwen3.5-0.8B 测量的任何东西，部分是对我们预算的测量。一个模型典型解答两倍的预算，对另一个模型太紧。那是这个样本池的缺陷，并且对后面的 ARC 题，我们把预算设成很少有回复达到它们。

现在我们用三个提取器读取同样的 1,600 段文本，并把每一个结果与参考答案比较。

```{.python .input #scoring-extractors}
%%tab pytorch
answers = pd.DataFrame({name: pool.text.map(f)
                        for name, f in EXTRACTORS.items()})
right = answers.apply(lambda col: col == pool.gold)
print(right.groupby(pool.model).mean().round(3))
differ = answers.nunique(axis=1, dropna=False) > 1
print(f'extractors disagree on {differ.sum()} of {len(pool):,} generations')

def strict_source(text):
    """Where the strict extractor reads its number: on a '####' line that
    starts with it, bold or not (GSM8K's answer line), on a '####' line
    with words first (a markdown heading, '#### Final Answer: **52**'),
    after 'the answer is', or nowhere (None)."""
    ends = [k.end() for k in re.finditer('####', text)]
    rest = text[ends[-1]:] if ends else ''
    if re.search(r'\d', rest):
        return ('#### N' if re.match(r'[\s*]*\$?-?\.?\d', rest)
                else '#### heading')
    return ('the answer is' if d2l.extract_answer(text, strict=True)
            else None)

def bold_or_boxed(text):
    """Whether the text's last number sits in a **bold** span or a box."""
    found = list(re.finditer(r'\d[\d,]*', text))
    line = text[:found[-1].start()].split('\n')[-1] if found else ''
    return line.count('**') % 2 == 1 or '\\boxed{' in line

source = pool.text.map(strict_source).rename('read at')
print('strict answers by where they are read (correct ones in brackets):')
where = right.strict.groupby([pool.model, source]).agg(['size', 'sum'])
print((where['size'].astype(str) + ' (' + where['sum'].astype(str) + ')')
      .unstack(fill_value='0 (0)'))
only = right['last number'] & ~right['strict']  # credited by the fallback
capped = pool.finish_reason == 'length'
print(pd.DataFrame({'fallback alone credits': only, 'number in bold or box':
                    only & pool.text.map(bold_or_boxed), 'reply cut at budget':
                    only & capped}).groupby(pool.model).sum().to_string())
```

Qwen3-0.6B 的准确率是 0%、6% 或 42%，Qwen3.5-0.8B 的是 9%、9% 或 45%，仅取决于提取器。提取器在十段文本中超过九段上意见不同。

发生了什么？第二张表说明严格提取器在何处找到它的数字。Qwen3.5-0.8B 模仿演示，在其 800 个样本中的 131 个里写出一行 `#### N`。Qwen3-0.6B 这样做一次。它更愿意用诸如 `#### Final Answer: **52**` 的 markdown 标题收尾，那碰巧含有四个井号，严格提取器偶然在那里读到它的 121 个答案。

两个模型的大多数解答以又一种方式结束，结果用粗体或放在框里。最后数字回退比严格提取器每个模型多记大约 280 条解答，其中十之有九把数字放在粗体或框里：模型已经承诺了一个答案，用的是我们并未要求的格式。相反的错误也存在。被记分的解答中有 2 条和 13 条，文本在预算处被切断，因此模型尚未完成，而它所写的最后一个数字碰巧等于答案。

因此一个严格的解析器把知识与对格式的服从一起测量，一个宽松的解析器可以为一个从未给出的答案记分。这里第一种错误远大于第二种。无论哪一种，解析器都是指标（metric）的一部分，一个 GSM8K 准确率在我们知道是哪个解析器产生它之前意义很小。

### 样本池（Sample Pools）
:label:`subsec_lm_passk`

采样每次返回不同的解答，因此每题一个样本是一次带噪声的测量，而我们的样本池有八个。我们应当从若干样本报告什么？那取决于谁将使用它们。*pass@k* 是 $k$ 个样本中至少有一个正确的概率，这对能认出正确解答的用户才算数。*多数投票*（majority vote）的准确率对必须承诺一个答案的用户才算数。我们按这个顺序取它们。

二者都需要区间，并且从此以后所有区间都由函数 `boot` 计算。它有放回地重采样单元——这里是题目，后面是条目——10,000 次，并返回均值以及重采样均值的中央 95%（:numref:`subsec_mdl-bootstrap`）。给定两个数组时，它逐单元重采样它们的差，这使区间成为配对的，正如 :numref:`subsec_lm_grid`。该函数是一个替身（stand-in）：:numref:`sec_lm_eval_suites` 打造正经的工具，并询问这样一个区间假定什么。

```{.python .input #scoring-boot}
%%tab pytorch
@functools.cache  # the same resamples for every statistic over n units
def boot_counts(n, n_boot=10_000, seed=0):
    """(n_boot, n) resampling counts: how often each unit is drawn."""
    return np.random.default_rng(seed).multinomial(n, np.full(n, 1 / n),
                                                   size=n_boot)

def boot(a, b=None, n_boot=10_000, seed=0):
    """Mean of a, or of a - b paired by unit, and its 95% percentile
    interval over n_boot resamples of the units."""
    d = np.asarray(a, float) - (0 if b is None else np.asarray(b, float))
    means = boot_counts(len(d), n_boot, seed) @ d / len(d)
    return d.mean(), *np.percentile(means, [2.5, 97.5])

def show(e, digits=3):  # (mean, lo, hi) as text
    return f'{e[0]:.{digits}f} [{e[1]:.{digits}f}, {e[2]:.{digits}f}]'
```

#### 无偏的 pass@k 估计量（The Unbiased pass@k Estimator）

pass@k 来自代码生成，那里一个程序可以被测试，并且用户只要若干次尝试中有一次通过就满意。若样本独立，并且每一个以概率 $p$ 正确，则 pass@k 是 $1 -
(1-p)^k$。我们不知道 $p$。我们有 $n$ 个样本，其中 $c$ 个正确，明显的估计把 $c/n$ 放在 $p$ 的位置。我们称 $1 - (1 -
c/n)^k$ 为*插入*（plug-in）估计。它结果是有偏的，并且 :citet:`Chen.Tworek.Jun.ea.2021` 使用更好的一个。考虑从我们的 $n$ 个样本中选取 $k$ 个的全部 $\binom{n}{k}$ 种方式，并取含有一个正确样本的选取所占的份额：

$$
\hat U(n, c, k) = 1 - \binom{n-c}{k} \Big/ \binom{n}{k}.
$$
:eqlabel:`eq_lm_passk`

被减去的比率是只由错误样本组成的子集所占的份额。在最小的有趣情形中，我们有 $n = 4$ 个样本，其中 $c = 1$ 个正确，并且 $k = 2$。六对之中有三对避开正确样本，因此 $\hat U = 1 - 3/6 = 0.5$，而插入估计是 $1 - (3/4)^2 = 0.4375$。

**命题。**设 $n$ 个样本独立，并且每一个以概率 $p$ 正确。则 $\mathbb{E}[\hat U] = 1 - (1-p)^k$。

**证明。**任何固定的 $k$ 个样本的子集由 $k$ 个独立样本组成，因此它以概率 $1 - (1-p)^k$ 含有一个正确的。估计量 $\hat U$ 是这些指示量在全部子集上的平均，而平均具有其各项的期望。$\blacksquare$

另一方面，插入估计从不大于 $\hat U$，并且除非 $k = 1$、$c = 0$ 或 $c = n$，它更小（练习 :exref:`ex_lm_scoring-plugin`）。有一个朴素的理由。插入估计描述*有*放回地从我们的 $n$ 个样本中抽取 $k$ 个，那里一次抽取可能浪费在我们已经持有的样本上。估计量 $\hat U$ 无放回地抽取。为了计算，该比率更好写成 $\prod_{i=n-c+1}^{n} (1 - k/i)$，即 $c$ 个因子的乘积，从不形成大的二项式系数，而这就是 `d2l.pass_at_k` 求 :eqref:`eq_lm_passk` 之值的方式。

#### 估计量的方差（Variance of the Estimator）

对一道题，$\hat U$ 有多精确？正确样本数 $c$ 是二项的，因此方差是一个有限和，

$$
\textrm{Var}[\hat U] = \sum_{c=0}^{n} \binom{n}{c} p^c (1-p)^{n-c}\,
\hat U(n, c, k)^2 - \bigl(1 - (1-p)^k\bigr)^2,
$$
:eqlabel:`eq_lm_passk_var`

平方的均值减去均值的平方。两种情形可以手算核对。对 $k = 1$，估计量是 $c/n$，方差 $p(1-p)/n$。对 $k = n$，若有任何样本正确则为 1，否则为 0，一枚方差为 $(1-p)^n \bigl(1 - (1-p)^n\bigr)$ 的硬币。`d2l.pass_at_k_variance` 对任意 $k$ 求这个和的值。

```{.python .input #scoring-pass-at-k}
%%tab pytorch
#@save
def pass_at_k(n, c, k):
    """Unbiased pass@k from n samples of which c are correct: the
    probability that k of them, drawn without replacement, include a
    correct one, 1 - C(n - c, k) / C(n, k), in the product form
    1 - prod_{i = n - c + 1}^{n} (1 - k / i). Integer arrays broadcast."""
    n, c, k = np.broadcast_arrays(*(np.asarray(v) for v in (n, c, k)))
    if not all(np.issubdtype(v.dtype, np.integer) for v in (n, c, k)):
        raise TypeError('n, c and k must be integers')
    for bad, msg in ((c < 0, 'c < 0'), (c > n, 'c > n'), (k < 1, 'k < 1'),
                     (k > n, 'k > n')):
        if np.any(bad):
            raise ValueError(f'pass_at_k needs 0 <= c <= n, 1 <= k <= n: '
                             f'{msg}')
    out = np.empty(n.shape)
    for idx in np.ndindex(n.shape):
        ni, ci, ki = int(n[idx]), int(c[idx]), int(k[idx])
        out[idx] = 1.0 if ni - ci < ki else 1.0 - np.prod(
            1.0 - ki / np.arange(ni - ci + 1, ni + 1))
    return float(out) if out.ndim == 0 else out

#@save
def pass_at_k_variance(n, p, k):
    """Variance of pass_at_k(n, c, k) when c ~ Binomial(n, p): the sum over
    c of Binomial(c; n, p) (U(n, c, k) - (1 - (1 - p)^k))^2."""
    if not 0 <= p <= 1 or not 1 <= k <= n:
        raise ValueError(f'need 0 <= p <= 1 and 1 <= k <= n: {n}, {p}, {k}')
    if p in (0, 1):
        return 0.0
    c = np.arange(n + 1)
    log_pmf = (math.lgamma(n + 1) - np.array([math.lgamma(i + 1) + math.lgamma(
        n - i + 1) for i in c]) + c * math.log(p) + (n - c) * math.log1p(-p))
    U = pass_at_k(np.full(n + 1, n), c, np.full(n + 1, k))
    return float(np.sum(np.exp(log_pmf) * (U - (1 - (1 - p) ** k)) ** 2))
```

我们核对最小情形，并对一道题求均值、方差以及插入估计的偏置，其中 $n = 20$ 个样本、$p = 0.3$ 且 $k = 5$。

```{.python .input #scoring-passk-check}
%%tab pytorch
print(f'pass@2 from n=4, c=1: {d2l.pass_at_k(4, 1, 2):.4f}; '
      f'plug-in: {1 - (1 - 1 / 4) ** 2:.4f}')
n, p, k = 20, 0.3, 5
mean = 1 - (1 - p) ** k
var = d2l.pass_at_k_variance(n, p, k)
c = np.arange(n + 1)
pmf = np.array([math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in c])
plug = np.sum(pmf * (1 - (1 - c / n) ** k))
print(f'n={n}, p={p}, k={k}: mean {mean:.5f}, variance {var:.6f} '
      f'(sd {var ** 0.5:.4f}), plug-in mean {plug:.5f} '
      f'(bias {plug - mean:+.4f})')
```

对一道一个样本以概率 0.3 解出的题，20 个样本下 pass@5 是 0.83，插入估计平均偏低 0.036。不过看标准差：一道题是 0.13。无论我们估计得多仔细，单独一道题告诉我们的很少，这就是基准有许多题的原因。

#### 多数投票（Majority Voting）

pass@k 描述一个能认出正确样本的用户，例如通过运行测试。对一道算术题，没有人交给我们这样的测试。若我们必须承诺一个答案，一条自然的规则是取大多数样本同意的那个答案。这就是*多数投票*，对抽样的解答它以自洽性（self-consistency）之名出现 :cite:`wang2023self`。我们把八个样本上投票的准确率写作 maj@8。两个量按构造不同。若多数答案正确，则某个样本正确，因此在每一道题上 pass@8 至少是 maj@8。它可以大得多：七个同意错误答案的样本中有一个正确样本就通过，并且输掉投票。

下一个单元格首先确定每个样本*承诺*哪个答案。在其预算处被切断的样本不承诺任何答案。完成的样本承诺 `d2l.extract_answer` 所读到的，包括回退，因为我们刚刚看见回退大多读取粗体和框中的答案。没有答案的样本对 pass@k 是错的，并且不投票。所有区间重采样 100 道题。

```{.python .input #scoring-passk-pool}
%%tab pytorch
K = [1, 2, 4, 8]
# The answer a sample commits to: as for ARC, a reply cut at its token
# budget commits to none, and a finished one to the number extract_answer
# reads (its last-number fallback reads the bold or boxed final numbers)
pool['answer'] = [None if f == 'length' else d2l.extract_answer(t)
                  for t, f in zip(pool.text, pool.finish_reason)]
pool['solved'] = pool.answer == pool.gold

def majority(answers):
    """The most frequent answer, ties to the first one sampled; samples
    that commit to no answer (None) do not vote."""
    voted = [a for a in answers if isinstance(a, str)]
    counts = collections.Counter(voted)
    return max(voted, key=counts.__getitem__) if voted else None

est, rows = {}, {}
for m in PAIR:
    g = pool[pool.model == m].sort_values('sample_idx').groupby('problem_id')
    solved = g.solved.sum().to_numpy()  # solving samples of 8, per problem
    maj = (g.answer.agg(majority) == g.gold.first()).to_numpy(float)
    assert (d2l.pass_at_k(8, solved, 8) >= maj).all()
    for k in K:
        est[m, k] = boot(d2l.pass_at_k(8, solved, k))
        est[m, k, 'plug-in'] = np.mean(1 - (1 - solved / 8) ** k)
    est[m, 'maj'] = boot(maj)
    rows[m[5:]] = {**{f'pass@{k}': show(est[m, k]) for k in K},
                   **{f'plug-in@{k}': f'{est[m, k, "plug-in"]:.3f}'
                      for k in K},
                   'maj@8': show(est[m, 'maj']),
                   'maj@8 - pass@1': show(boot(maj, d2l.pass_at_k(8, solved,
                                                                  1))),
                   'answers per problem': f'{g.answer.count().mean():.2f}'}
print(pd.DataFrame(rows).to_string())
```

让我们读 Qwen3-0.6B 的那一列。单个样本 41% 的时候是对的，并且对 70% 的题，八个中至少有一个是对的。（当 $k = n = 8$ 时，无偏估计就是带有正确样本的题所占的份额。）插入估计说 64%，低了六点。八个样本上的投票在 48% 的题上是对的，比单个样本大约多 7 个百分点（区间从 2 到 11）。对 Qwen3.5-0.8B，投票大约增益 12 个百分点（7 到 18），尽管平均只有它八个样本中的 6.2 个承诺一个答案，对照 Qwen3-0.6B 的 7.6。投票有帮助，并且它除了样本本身什么也不用。它也仍比 pass@8 低 16 到 22 个百分点：在那么多题上，一条正确解答在样本池里，而投票没有找到它。如何在样本中选得更好，是 :numref:`chap_lm_reasoning` 的主题。至于两个模型，这个样本池不能把它们分开，并且我们回想 Qwen3.5-0.8B 超过五分之一的样本被切断并算作错误。

图把同样的数对照 $k$ 画出。实线是无偏估计及其在题目上的带。虚线是插入估计，随着 $k$ 增长落后得更多，菱形标记八个样本上的多数投票。

```{.python .input #scoring-passk-figure}
%%tab pytorch
ax = d2l.plot_intervals(
    K, {m[5:]: tuple(np.array([est[m, k] for k in K]).T) for m in PAIR},
    'k', 'pass@k', kind='band', xscale='log2', marks={
        'plug-in': ('--', {m[5:]: (K, [est[m, k, 'plug-in'] for k in K])
                           for m in PAIR}),
        'maj@8': ('D', {m[5:]: ([8], [est[m, 'maj'][0]]) for m in PAIR})})
ax.legend(loc='upper left', bbox_to_anchor=(1, 1), frameon=False);
```

#### 题内与题间方差（Variance within and between Problems）

图中的带很宽，两侧大约各八个百分点。每题更多样本会收窄它们吗？$M$ 道题上 $\hat U_i$ 的均值不确定，有两个原因。每一个 $\hat U_i$ 只基于题目 $i$ 的 $n$ 个样本，并且题目难度不同，而我们只抽取了其中 $M$ 道。若 $p_i$ 是一个样本解出题目 $i$ 的概率，全方差定律（law of total variance）（:numref:`subsec_mdl-conditional-expectation`）把二者分开：

$$
\textrm{Var}\Bigl[\frac{1}{M} \sum_{i=1}^{M} \hat U_i\Bigr]
= \frac{1}{M} \Bigl( \mathbb{E}\bigl[\textrm{Var}[\hat U_i \mid p_i]\bigr]
+ \textrm{Var}\bigl[1 - (1-p_i)^k\bigr] \Bigr).
$$

第一项是 :eqref:`eq_lm_passk_var` 在题目上的平均。它是*题内*方差，并且随 $n$ 增长而缩小。第二项是*题间*方差，并且完全不依赖于 $n$。单元格从 $\hat U_i$ 的散布估计总量，并从公式估计题内部分。对 $k = 1$，题目 $i$ 的题内方差是 $p_i
(1-p_i)/n$。用 $\hat p_i = c_i/n$，量 $\hat p_i (1 - \hat
p_i)/(n-1)$ 无偏地估计它，这就是代码除以 7 而不是 8 的原因。对 $k = 4$，单元格把 $\hat p_i$ 放在 $p_i$ 的位置，这只是近似正确。

```{.python .input #scoring-passk-variance-split}
%%tab pytorch
shares = []
for m in PAIR:
    solved = pool[pool.model == m].groupby('problem_id').solved.sum()
    M, p = len(solved), solved.to_numpy() / 8
    for k in (1, 4):
        total = d2l.pass_at_k(8, solved.to_numpy(), k).var(ddof=1) / M
        within = (p * (1 - p) / 7 if k == 1 else  # unbiased at k = 1
                  np.array([d2l.pass_at_k_variance(8, q, k) for q in p])
                  ).mean() / M
        shares.append(dict(model=m[5:], k=k, total=f'{total:.2e}',
                           within=f'{within:.2e}',
                           between=f'{total - within:.2e}',
                           within_share=f'{within / total:.2f}',
                           within_estimate='exact' if k == 1 else 'plug-in'))
print(pd.DataFrame(shares).to_string(index=False))
```

采样大约占方差的十分之一。其余来自我们碰巧抽取的是哪 100 道题。每题八个样本已经多于这个问题所需要的：八十个会把带收窄几个百分点，两倍那么多题会收窄几乎三分之一。样本池因其样本而值得，还有别的原因，因为 pass@k 至少需要 $k$ 个，并且投票需要若干个。练习 :exref:`ex_lm_scoring-budget` 算出如何在样本与题目之间划分预算。

### 执行检查（Execution Checks）

pass@k 是为程序做的，到目前为止我们把它用在算术上。对一个程序，与钥匙的比较让位于更强的东西：我们对照测试运行程序。`d2l.run_python_tests` 把一个程序及其测试写入一个空的临时目录，并在一个新的 Python 进程中运行它们，带有时间限制，以及在操作系统提供之处，对 CPU 时间和内存的限制。若测试无错误地跑到结束，它返回 `True`。

```{.python .input #scoring-run-tests}
%%tab pytorch
#@save
def run_python_tests(program, test_code, timeout=5.0):
    """True iff program followed by test_code runs to its end and the
    process exits with code 0, in a fresh `python -I` process, in an empty
    temporary directory, with stdin closed, within timeout seconds of
    wall-clock time and, on POSIX, within limits on CPU time and address
    space (1 GiB). Exiting early (sys.exit, os._exit, a unittest.main() of
    the program's own) fails, as in human-eval; on POSIX, any process the
    code started is killed when the call returns. This is not a sandbox:
    the code runs as the caller, can read and write the caller's files and
    reach the network. Run code you did not write in a container."""
    import secrets
    import subprocess
    import tempfile
    token = secrets.token_hex(16)  # written only once test_code has run
    with tempfile.TemporaryDirectory() as tmp:
        with open(os.path.join(tmp, 'main.py'), 'w') as f:
            f.write(program + '\n' + test_code + '\n')
        done = os.path.join(tmp, 'done')  # absolute: the code may chdir
        proc = subprocess.Popen(
            [sys.executable, '-I', '-c', d2l._run_limits(timeout) +
             "import runpy\nrunpy.run_path('main.py', run_name='__main__')\n"
             f'open({done!r}, "w").write({token!r})'],
            cwd=tmp, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, start_new_session=os.name == 'posix')
        try:
            if proc.wait(timeout=timeout) != 0:
                return False
            with open(done) as f:
                return f.read() == token
        except (subprocess.TimeoutExpired, OSError):
            return False
        finally:
            d2l._kill_session(proc)
```

函数 `add` 的四个手写版本显示四种结果。

```{.python .input #scoring-run-tests-check}
%%tab pytorch
add = 'def add(a, b):\n    return a + b'
tests = 'assert add(2, 3) == 5\nassert add(-1, 1) == 0'
programs = {'correct': add,
            'wrong': 'def add(a, b):\n    return a - b',
            'infinite loop': 'def add(a, b):\n    while True:\n        pass',
            'syntax error': 'def add(a, b)\n    return a + b'}
timeout = 5.0
for name, program in programs.items():
    tic = time.time()
    ok = d2l.run_python_tests(program, tests, timeout=timeout)
    elapsed = time.time() - tic
    print(f'{name:14s} passed={ok!s:5s}' + (  # only the loop runs long
        f' stopped after {elapsed:.0f} s' if name == 'infinite loop' else ''))
    assert ok == (name == 'correct') and elapsed < timeout + 1
```

正确的程序通过，错误的在一个断言上失败，语法错误在任何测试运行之前失败，无限循环在五秒后被停止。

注意该函数不做的事。程序以我们的权限运行：它可以读取我们的文件、删除它们并打开网络连接，而时间限制对其中任何一项都不保护。因此笔记本只运行我们自己写的程序。模型写出的代码属于容器或虚拟机（练习 :exref:`ex_lm_scoring-humaneval`）。HumanEval——使 pass@k 成为标准的那个基准——的作者在 2021 年发布其框架时，把执行那一行注释掉，并在其位置放了一条警告 :cite:`Chen.Tworek.Jun.ea.2021`。

### 回答之前的推理（Reasoning before Answering）

一个字母的似然测量模型会立刻说出什么，没有思考的余地。后训练检查点被训练成另做：写出通往答案的路，并且在思考打开时，先在思考块里斟酌（:numref:`subsec_lm_templates`）。一个从不让这样一个模型写的分数，可能误判它。因此我们也让模型用文本回答 ARC 条目，分两个*实验臂*（arm）。在二者中，模型以字母布局接收条目，作为一条以把正确选项的字母放进 `\boxed{}` 的请求结束的用户消息。

在*直接*（direct）臂中，思考关闭并且解码（decoding）是贪心的（greedy），这给出每题一条回复并且不需要随机种子。三个后训练检查点全部回答全部 500 个条目。在*推理*（reasoning）臂中，思考打开，回复用 Qwen3 模型卡为思考所推荐的设置采样。卡片劝阻在那种模式下使用贪心解码。因此两个实验臂在解码以及思考上都不同：我们比较使用一个模型的两种方式，而不是思考块单独的效应。Qwen3-0.6B 和 Qwen3-1.7B 在这个臂中回答前 100 个条目，更少是因为推理昂贵。Qwen3.5-0.8B 不参加：其模型卡警告，在思考打开时，其家族这个最小的模型容易陷入它回不来的思考循环。

每个实验臂有一个词元预算，直接回复 1,024 个新词元，推理回复 4,096 个，并且预算像其他一切一样属于约定。它们被设成很少有回复达到它们。一条确实达到其预算的回复尚未完成，`boxed_letter` 把它当作不承诺任何答案，无论它可能含有什么框。

```{.python .input #scoring-arc-arms}
%%tab pytorch
ASK = 'Put the letter of the correct option inside \\boxed{}.'
ARC_CHAT = [d2l.format_mc(q, o, 'letter')[0].removesuffix('Answer:') + ASK
            for _, q, o, _ in ARC]
# The budgets belong to the convention, and they are set so that few
# replies reach them: with thinking off the models still explain before the
# box, and with thinking on they deliberate for up to a few thousand tokens
ARMS = {  # arm: (models, subset items, batch size, settings of generate)
    'direct': ([PAIR[0], PAIR[1], 'Qwen/Qwen3-1.7B'], 500, 50, dict(
        strategy='greedy', enable_thinking=False, max_new_tokens=1024)),
    'reasoning': ([PAIR[0], 'Qwen/Qwen3-1.7B'], 100, 25, dict(
        strategy='sample', temperature=0.6, p=0.95, k=20, seed=0,
        enable_thinking=True, max_new_tokens=4096))}

def boxed_letter(text, n_options, finished=True):
    """The option a finished reply commits to in its last \\boxed{} after
    any thinking, or None; a reply cut at its token budget commits to none."""
    if not finished:
        return None
    s = d2l.extract_answer(text.split('</think>')[-1], 'boxed') or ''
    m = re.match(r'(?:\\text\{)?\(?([A-Z])(?![A-Za-z])', s)
    return m[1] if m and ord(m[1]) - ord('A') < n_options else None
```

下一个单元格读取登记的回复并汇总它们。一条回复若完成却没有框中可读的字母，则为*无效*（invalid）；若达到预算，则为*截断*（truncated）。二者在准确率中都算作错误，列 `among parsed` 给出剩下那些回复的准确率。

```{.python .input #scoring-arc-generate}
%%tab pytorch
if 'arc-generations' in RERUN:
    records, tic = [], time.time()
    for m in dict.fromkeys(ARMS['direct'][0] + ARMS['reasoning'][0]):
        model, tok = d2l.load_hf(m)
        for arm, (models, n, size, settings) in ARMS.items():
            if m in models:
                out = d2l.generate(model, tok, ARC_CHAT[:n], chat=True,
                                   batch_size=size, **settings)
                letters = [boxed_letter(g.text, len(it[2]),
                                        g.finish_reason != 'length')
                           for it, g in zip(ARC, out)]
                records += [dict(
                    model=m, revision=d2l.HF_REVISIONS[m], arm=arm,
                    item_id=it[0], settings=settings, batch_size=size,
                    seed=settings.get('seed'), text=g.text,
                    n_tokens=len(g.token_ids), finish_reason=g.finish_reason,
                    letter=a, correct=a == 'ABCDE'[it[3]])
                    for it, g, a in zip(ARC, out, letters)]
        del model
        d2l.lm_free()
    print(f'{len(records):,} replies in {(time.time() - tic) / 60:.1f} min, '
          f'{d2l.lm_peak()}')
    d2l.lm_save_rerun(ARTIFACTS['arc-generations'][1],
                      lambda path: d2l.write_jsonl(path, records))
arc_gen = d2l.read_jsonl(result('arc-generations'))
for arm, (models, n, size, settings) in ARMS.items():  # as the file records
    d = arc_gen[arc_gen.arm == arm]
    assert (d.groupby('model').size() == n).all() and set(d.model) == set(
        models) and (d.batch_size == size).all(), arm
    assert all(s == settings for s in d.settings), arm
    print(f'{arm}: {n} items per model, batch {size}, settings:')
    print(textwrap.fill(', '.join(f'{k}={v}' for k, v in settings.items()),
                        79, initial_indent='    ', subsequent_indent='    '))
at_cap = arc_gen.finish_reason == 'length'
replies = arc_gen.assign(model=arc_gen.model.str.removeprefix('Qwen/'),
                         invalid=arc_gen.letter.isna() & ~at_cap,
                         truncated=at_cap)
summary = replies.groupby(['model', 'arm'])
print(pd.DataFrame({
    'accuracy': summary.correct.mean().round(3),
    'among parsed': replies[replies.letter.notna()].groupby(
        ['model', 'arm']).correct.mean().round(3),
    'invalid': summary.invalid.mean().round(3),
    'truncated': summary.truncated.mean().round(3),
    'mean tokens': summary.n_tokens.mean().round(0)}).to_string())
```

无效和截断的回复与遵循指令以及我们的预算有关，与科学无关，并且它们并不罕见。Qwen3-0.6B 大约 10% 的直接回复从未把字母放进框里，Qwen3.5-0.8B 的 6% 在其 1,024 个词元用尽时仍在解释。它 0.71 的准确率把它们算作错误。也注意 “direct” 并不意味着短。思考关闭时，模型仍在框之前解释自己，平均 100 到 400 个词元。

一条推理回复在一个被打分的字母只取一个词元之处取一千多个词元，并且两个进行推理的模型在那个臂中的分数都高于直接臂。这个差是真实的吗？一个模型的两行覆盖不同的条目，100 对照 500，因此这张表不能说。我们在 :numref:`subsec_lm_reasoning_direct` 逐条做比较，一旦所有裁决都在一处。

## 不同约定下的排名（Rankings under Different Conventions）
:label:`subsec_lm_flips`

我们现在持有每一块：完形分数的四条规则、带演示和不带演示的字母格式，以及两个生成式实验臂。让我们把五个检查点在同样的 500 个条目上穿过似然约定，并把后训练的那些也穿过生成式实验臂，并询问开篇的问题：两个模型中哪一个更好？我们的一对是 Qwen3-0.6B 对照 Qwen3.5-0.8B。我们也现在、在观看之前再固定一次比较，以防没有任何约定逆转它们的顺序。两个模型之间的差距，在不带演示的字母格式下，是否与在完形求和——似然打分的两端——下相同？有八种约定时，事后总能找到一对看起来有趣的列。先点名比较，才使其区间意味着它所说的。

### 约定网格（The Convention Grid）

`CONVENTIONS` 按名称列出八种：完形格式在求和、每个词元、每个字符以及带 PMI 校正之下，不带演示以及带我们五个演示的字母格式（`letter-0` 和 `letter-5`），以及两个生成式实验臂。似然约定给每一个检查点纯文本，没有聊天模板，后训练的也包括在内。这是框架所做的，并且它给一个基座模型及其后训练孪生同样的输入。第一个单元格又是管道：两个辅助函数，在打分器的输出与每个条目和选项一行的表之间移动，那是分数被存储的形式。

```{.python .input #scoring-grid-def}
%%tab pytorch
def score_long(model, tok, model_id, fmt, batch_size=8):
    """Components of every choice of the 500 items in format fmt, one row
    per (item, choice), as the artifact lm-arc-scores stores them."""
    prompts, choices = zip(*FORMATS[fmt])
    c = d2l.score_choices(model, tok, prompts, choices,
                          batch_size=batch_size, return_components=True)
    i, j = np.nonzero(c.n_tokens.numpy())
    return pd.DataFrame({
        'model': model_id, 'revision': d2l.HF_REVISIONS[model_id],
        'fmt': fmt, 'item_id': np.array(ARC_IDS)[i], 'choice': j,
        'gold': GOLD[i],
        **{f: v.numpy()[i, j] for f, v in c._asdict().items()}})

def matrix(arc, model, fmt, col='ll'):
    """(items, 5) array of one column, in subset order; nan beyond an
    item's options."""
    d = arc[(arc.model == model) & (arc.fmt == fmt)]
    return d.pivot(index='item_id', columns='choice', values=col).reindex(
        index=ARC_IDS, columns=range(5)).to_numpy(float)
```

于是每一种似然约定都是对存储列的一行算术。`predict` 取最大分数中的第一个，`margin` 是一个条目的最好分数与亚军之间的距离。

```{.python .input #scoring-conventions}
%%tab pytorch
CONVENTIONS = ['cloze-sum', 'cloze-token', 'cloze-char', 'cloze-PMI',
               'letter-0', 'letter-5', 'gen-direct', 'gen-reasoning']
CLOZE = {'cloze-sum': None, 'cloze-token': 'n_tokens',
         'cloze-char': 'n_chars', 'cloze-byte': 'n_bytes'}

def convention_scores(arc, model, conv, col='ll'):
    """Scores (items, 5) of a likelihood convention, nan beyond options."""
    if conv in CLOZE:
        s = matrix(arc, model, 'cloze', col)
        return s if CLOZE[conv] is None else s / matrix(arc, model, 'cloze',
                                                        CLOZE[conv])
    if conv == 'cloze-PMI':  # minus log P(choice | 'Answer:')
        return (matrix(arc, model, 'cloze', col) -
                matrix(arc, model, 'uncond', col))
    return matrix(arc, model, {'letter-0': 'letter0',
                               'letter-5': 'letter5'}[conv], col)

def predict(s):  # first index of the largest score, as score_choices
    return np.nan_to_num(s, nan=-np.inf).argmax(1)

def margin(s):  # best minus second-best score
    top = -np.sort(-np.nan_to_num(s, nan=-np.inf), axis=1)
    return top[:, 0] - top[:, 1]
```

网格的分数已经登记。在 GPU 上，下一个单元格在 bf16、批量大小 8 下再次计算它们全部，并计数等于登记预测的那些预测。

```{.python .input #scoring-grid}
%%tab pytorch
key = ARTIFACTS['arc-scores'][0]
path = d2l.lm_registered(key)
reg = None if path is None else pd.read_parquet(path)
if GPU:
    parts = []
    for m in MODELS:
        model, tok = d2l.load_hf(m)
        parts.append(pd.concat([score_long(model, tok, m, fmt)
                                for fmt in FORMATS]))
        del model
        d2l.lm_free()
        print(f'{m[5:]}: {d2l.lm_peak()}')
        if reg is None:
            continue
        same = {}  # predictions as registered, per format
        for fmt in FORMATS:
            new, old = matrix(parts[-1], m, fmt), matrix(reg, m, fmt)
            bad = np.flatnonzero(predict(new) != predict(old))
            same[fmt] = len(ARC) - len(bad)
            for i in bad:
                print(f'    {fmt}: {ARC_IDS[i]} differs from {key} '
                      f'(margin there {margin(old)[i]:.3f})')
        print('    predictions as registered: ' + ', '.join(
            f'{fmt} {n}/{len(ARC)}' for fmt, n in same.items()))
    scores = pd.concat(parts, ignore_index=True)
else:
    print(f'no GPU: the grid is read from {key}')
```

在加载器的报告之下，每一个检查点在每一种格式下的全部 500 个预测都等于登记的那些。在固定的批量大小下，在同样的硬件和软件上，似然打分重复自身。现在我们改变批量大小。

### 作为约定一部分的批量大小（Batch Size as Part of the Convention）
:label:`subsec_lm_nondeterminism`

浮点加法不是结合的，因此一个和依赖于其各项的顺序（:numref:`subsec_deterministic_arithmetic`），并且 GPU 计算核按其输入的形状选择那个顺序（:numref:`subsec_lm_port_end_to_end`）。一个批量的形状就是这样一种输入。在 bf16 中，每一个乘积被舍入到八位有效位，因此一个条目的隐藏状态稍微依赖于与它同批的条目，并且 :numref:`subsec_lm_label_reader` 因此看见对数概率移动十分之一奈特。那会改变答案吗？我们在批量大小 1 下再给这一对打分一次，并且 Qwen3-0.6B 也在两种批量大小下以 fp32 打分。对每一种设置，表给出 500 个预测中改变的数目、一个分数的最大改变，以及裕度小于那个改变的条目数目。

```{.python .input #scoring-batch-size}
%%tab pytorch
BATCH_RUNS = [  # model, dtype, batch size, column of the re-scoring
    (PAIR[0], torch.bfloat16, 1, 'll_bs1'),
    (PAIR[1], torch.bfloat16, 1, 'll_bs1'),
    (PAIR[0], torch.float32, 1, 'll_fp32_bs1'),
    (PAIR[0], torch.float32, 8, 'll_fp32_bs8')]
if 'arc-scores' in RERUN:
    assert ieee_fp32()
    on, extra, tic = ['model', 'fmt', 'item_id', 'choice'], {}, time.time()
    for m, dtype, size, col in BATCH_RUNS:
        model, tok = d2l.load_hf(m, dtype=dtype)
        extra.setdefault(col, []).extend(
            score_long(model, tok, m, fmt, size)[on + ['ll']].rename(
                columns={'ll': col}) for fmt in ('cloze', 'letter0'))
        del model
        d2l.lm_free()
    print(f'{len(BATCH_RUNS)} re-scorings in {(time.time() - tic) / 60:.1f} '
          f'min, {d2l.lm_peak()}')
    for col, parts in extra.items():
        scores = scores.merge(pd.concat(parts), on=on, how='left')
    d2l.lm_save_rerun(ARTIFACTS['arc-scores'][1],
                      lambda path: scores.to_parquet(path, index=False))
arc = pd.read_parquet(result('arc-scores'))
drift_rows = []
for name, m, a, b in [('bf16, batch 8 vs 1', PAIR[0], 'll', 'll_bs1'),
                      ('bf16, batch 8 vs 1', PAIR[1], 'll', 'll_bs1'),
                      ('fp32, batch 1 vs 8', PAIR[0], 'll_fp32_bs1',
                       'll_fp32_bs8')]:
    for conv in ('cloze-sum', 'letter-0'):
        sa, sb = (convention_scores(arc, m, conv, c) for c in (a, b))
        change = np.nanmax(np.abs(sa - sb))
        changed = predict(sa) != predict(sb)  # count, and rate of 500
        drift_rows.append(dict(setting=name, model=m[5:], convention=conv,
                               changed=changed.sum(),
                               rate=round(float(changed.mean()), 3),
                               max_change=f'{change:.2g}',
                               below_change=(margin(sa) < change).sum()))
print(pd.DataFrame(drift_rows).to_string(index=False))
```

在 bf16 中，500 个预测中有 1 到 12 个随批量大小改变，最多大约 2%。单个分数在完形求和之下移动多达 1.1 奈特，对单个字母多达 0.8，并且有 55 到 150 个条目的裕度低于最大改变，因此其中任何一个都可能已经改变。在 fp32 中，分数在第四位小数移动，并且没有预测改变。

因此批量大小属于约定，紧挨着精度。在单个预测必须从一种组批重复到下一种之处，fp32 是解药，代价是两倍内存并且没有融合计算核。在 bf16 中我们需要一份宽限：两个模型之间不大于这种*批量漂移*（batch drift）的差，不得被读作一个差。

因此一个似然分数绑定于它的调用。同样的条目在同样的批量中两次给我们同样的预测。在另一种批量大小下，或在其他条目之中，预测只在漂移以内一致。生成的文本加上一种复杂：在一个批量改变的第一个词元之后，贪心解码沿着另一条路径继续。我们没有在两种批量大小下生成，因此对生成式约定，似然分数的漂移必须充当替身。

对我们这一对的比较，我们需要准确率之差的漂移。单元格计算在我们打分两次的四种约定下，这一对的差在批量大小 8 与 1 之间移动多远，并把最大的值给那些我们没有打分的约定。

```{.python .input #scoring-drift}
%%tab pytorch
def pair_difference(conv, col):
    acc = [(predict(convention_scores(arc, m, conv, col)) == GOLD).mean()
           for m in PAIR]
    return acc[1] - acc[0]

measured = {conv: abs(pair_difference(conv, 'll') -
                      pair_difference(conv, 'll_bs1'))
            for conv in ('cloze-sum', 'cloze-token', 'cloze-char',
                         'letter-0')}
DRIFT = {c: measured.get(c, max(measured.values())) for c in CONVENTIONS}
print('drift of the pair difference, batch 8 vs 1:')
print(pd.Series(measured).round(3).to_string())
print('not re-scored at batch 1, so given the largest:',
      ', '.join(c for c in CONVENTIONS if c not in measured))
```

这一对的差移动 0.2 到 1.0 个百分点。从此以后，一个模型只有在区间较近的一端离零比这更远时，才算领先另一个。

### 八种约定下的准确率（Accuracy under Eight Conventions）

`CORRECT` 为每一个检查点和每一种约定，持有每个条目一个裁决，对或错。填入它的单元格什么也不打印。

```{.python .input #scoring-verdicts}
%%tab pytorch
def gen_column(model, arm, col):
    """One column of a generative arm per subset item (nan if not run)."""
    d = arc_gen[(arc_gen.model == model) & (arc_gen.arm == arm)]
    return d.set_index('item_id')[col].reindex(ARC_IDS)

def correct(model, conv):
    """1 or 0 per subset item; nan where the convention did not run."""
    if conv.startswith('gen-'):
        return gen_column(model, conv[4:], 'correct').to_numpy(float)
    return (predict(convention_scores(arc, model, conv)) == GOLD
            ).astype(float)

CORRECT = {(m, c): correct(m, c) for m in MODELS for c in CONVENTIONS}
```

在任何平均之前，一个条目。单元格寻找 500 个中的第一个，在其上 Qwen3-0.6B 在完形求和、字母格式和直接臂下点名三个不同的字母。

```{.python .input #scoring-one-item}
%%tab pytorch
m = PAIR[0]
verdicts = pd.DataFrame({
    'cloze-sum': [chr(65 + i) for i in predict(convention_scores(
        arc, m, 'cloze-sum'))],
    'letter-0': [chr(65 + i) for i in predict(convention_scores(
        arc, m, 'letter-0'))],
    'gen-direct': gen_column(m, 'direct', 'letter').to_numpy()})
committed = verdicts['gen-direct'].notna().to_numpy()  # a parsed reply
n_verdicts = np.where(committed, verdicts.nunique(axis=1), 0)
rule = 3 if (n_verdicts == 3).any() else 2  # three letters, else two
assert (n_verdicts >= rule).any(), 'no item with two different letters'
i = int(np.argmax(n_verdicts >= rule))
_, q, opts, gold = ARC[i]
for line in [q] + [f'{a}. {o}' for a, o in zip('ABCDE', opts)]:
    print(textwrap.fill(line, 79, subsequent_indent='   '))
print(f'gold {"ABCDE"[gold]}; Qwen3-0.6B: ' + ', '.join(
    f'{k} {v}' for k, v in verdicts.iloc[i].items()))
print(f'the first item with {rule} different letters: {ARC_IDS[i]}')
print(f'items with at least two: {(n_verdicts > 1).sum()} of the '
      f'{committed.sum()} with a parsed direct reply')
```

一位农夫想知道是否该用海里的水浇她的蔬菜。按答案文本的概率打分，Qwen3-0.6B 说 D。按字母打分，它说 B。被要求写时，它说 C，那是正确的。这个条目不是奇观。在直接回复陈述一个字母的 451 个条目中，有 352 个在三种约定下得到至少两个不同的答案，超过四分之三。“模型回答什么？”是一个关于模型和约定合在一起的问题。

现在是平均。表给出每一个检查点在每一种约定下的准确率，后接其在条目上的 95% 区间宽度的一半。它的最后一行是另一种量，正确选项的每字节比特，我们会回到它。

```{.python .input #scoring-convention-table}
%%tab pytorch
ACC = {key: boot(c[~np.isnan(c)]) for key, c in CORRECT.items()
       if not np.isnan(c).all()}

def option_bpb(model):
    """(items, 5) bits per byte of every option in the cloze format, nan
    beyond an item's options: the log-probability of the option's tokens,
    its leading space included, over the bytes of the option text without
    that space (the harness's acc_bytes length)."""
    return -matrix(arc, model, 'cloze') / (
        matrix(arc, model, 'cloze', 'n_bytes') * math.log(2))

BPB_OPT = {m: option_bpb(m) for m in MODELS}
BPB_GOLD = {m: b[np.arange(len(ARC)), GOLD] for m, b in BPB_OPT.items()}
SHORT = {m: m[5:].replace('Qwen', 'Q') for m in MODELS}  # Q3-0.6B-Base

def plus_minus(e):  # the estimate and half the width of its interval
    return f'{e[0]:.3f} ±{(e[2] - e[1]) / 2:.3f}'

table = pd.DataFrame({SHORT[m]: {
    c: plus_minus(ACC[m, c]) for c in CONVENTIONS if (m, c) in ACC}
    for m in MODELS}).reindex(CONVENTIONS).fillna('')
table.loc['gold bpb'] = [plus_minus(boot(BPB_GOLD[m])) for m in MODELS]
print('accuracy (gold bpb: mean bits per byte of the gold option), with')
print('half the width of the 95% bootstrap interval over items:')
print(table.to_string())
print("predictions where 'char' and 'byte' differ, five checkpoints:",
      sum((predict(convention_scores(arc, m, 'cloze-char')) != predict(
          convention_scores(arc, m, 'cloze-byte'))).sum() for m in MODELS))
```

从上到下读 Qwen3-1.7B 的那一列。在完形求和之下，它正确回答 39% 的题，并不远高于猜测的 25%。在字母格式下它在 72% 上是对的，带五个演示时 76%，当它写出答案时 79%，当它先推理时，在前 100 个条目的 83% 上。这些数字之间模型什么也没有改变。39 度在摄氏是发烧，在华氏是寒冷的早晨，没有人报告一个而不带标度。一个基准准确率以同样方式需要它的约定。

其他列有同样的形状。在完形家族内部，PMI 在每一列都是最高分，比求和高 7 到 10 个百分点，这与 GPT-3 和 OLMES 对这个数据集的用法一致。每个词元和每个字符的比率比求和高 0 到 5 个百分点，并且整个家族停留在 0.46 或以下。这些增益中哪些是真实的？表的区间属于单个准确率，不能说。对同样条目施加的两条规则要求配对比较，我们在下面做。 （每个字符和每个字节的比率在 2,500 个预测中的 2 个上不同，因此表只列出前者。）字母格式对每一个检查点都比完形求和高出 21 到 34 个百分点，基座模型包括在内。

为什么这么多？看两条提示含有什么。完形提示从不展示选项。模型必须在不知道它与什么竞争的情况下，给正确答案的文本一个高概率，而像农夫那样的问题，“这是个好主意吗？”，没有它的四个答案几乎不成其为问题。字母提示展示全部四个并要求在它们之中选择，那是考试作者所设的任务。表不能说这解释了差距的多少。它确实说这些小模型把字母绑定到选项，并且 :citet:`Robinson.Rytting.Wingate.2023` 的发现描述的是其时代的模型。

在完形求和之下，五个检查点落在 29% 与 39% 之间，彼此接近并且离猜测不远，而这样一种约定几乎没有把模型分开的余地。对选项短、模型是当前模型的多项选择基准，因此字母格式是应当使用的那一种。OLMES 经由另一条路到达同一处：它给两种格式都打分，并报告更好的那一种。

表里还有一种模式。在似然约定之下，每一个后训练检查点的分数等于或低于其基座孪生。这些约定呈现纯文本，即基座模型被训练所用的输入。我们并未计划这次比较，因此我们记录它，并且不在它之上构建任何东西。

### 七种约定下的这一对（The Pair under Seven Conventions）

约定决定我们这一对中哪个模型领先吗？答案需要三步：这一对在每一种约定下的差、看一眼比准确率更平滑的分数，以及我们事先固定的比较。对两个模型都运行过的每一种约定，下一个单元格计算准确率的配对差，Qwen3.5-0.8B 减去 Qwen3-0.6B，连同其区间，并且只有当区间离开零超过漂移时，才把一个模型点名为领先。

```{.python .input #scoring-pair-diff}
%%tab pytorch
def paired(a, b):  # mean of a - b on the items both cover, with interval
    ok = ~(np.isnan(a) | np.isnan(b))
    return boot(a[ok], b[ok])

PAIR_CONVS = CONVENTIONS[:7]  # the conventions both models ran
PAIR_DIFF = {c: paired(CORRECT[PAIR[1], c], CORRECT[PAIR[0], c])
             for c in PAIR_CONVS}  # Qwen3.5-0.8B minus Qwen3-0.6B
ahead = {c: PAIR[1][5:] if lo > DRIFT[c] else PAIR[0][5:] if hi < -DRIFT[c]
         else 'neither' for c, (_, lo, hi) in PAIR_DIFF.items()}
print(pd.DataFrame({
    'difference': {c: show(e) for c, e in PAIR_DIFF.items()},
    'drift': {c: f'{DRIFT[c]:.3f}' + ('' if c in measured else ' (max)')
              for c in PAIR_CONVS},
    'ahead': ahead}).to_string())
print('ranking flips:', len(set(ahead.values()) - {'neither'}) == 2)
both = np.ones(len(ARC), bool)  # both direct replies commit to a letter
for m in PAIR:
    both &= gen_column(m, 'direct', 'letter').notna().to_numpy()
sub = [CORRECT[m, 'gen-direct'][both] for m in PAIR]
print(f'gen-direct on the {both.sum()} items where both replies commit: '
      f'{sub[0].mean():.3f} and {sub[1].mean():.3f},\n    difference '
      f'{show(boot(sub[1], sub[0]))}')
wrong = {}  # mean bpb of an item's wrong options
for m in PAIR:
    b = BPB_OPT[m].copy()
    b[np.arange(len(ARC)), GOLD] = np.nan
    wrong[m] = np.nanmean(b, 1)
print('Qwen3.5-0.8B - Qwen3-0.6B:')
for name, (d, lo, hi) in [
        ('cloze-char accuracy', PAIR_DIFF['cloze-char']),
        ('gold bpb', boot(BPB_GOLD[PAIR[1]], BPB_GOLD[PAIR[0]])),
        ('wrong-option bpb', boot(wrong[PAIR[1]], wrong[PAIR[0]])),
        ('wrong - gold bpb', boot(wrong[PAIR[1]] - BPB_GOLD[PAIR[1]],
                                  wrong[PAIR[0]] - BPB_GOLD[PAIR[0]]))]:
    print(f'    {name}: {show((d, lo, hi))}, |difference| over half-width '
          f'{abs(d) / ((hi - lo) / 2):.2f}')
```

对这一对，开篇问题的答案是否：没有任何约定把 Qwen3-0.6B 放在领先。在四种完形约定下，两个模型不能被分开，差介于 $-1$ 与 $+3$ 个百分点之间，区间两侧各四或五个百分点。在字母格式下，Qwen3.5-0.8B 不带演示时领先大约 11 个百分点，区间从 6 到 16，带演示时大约 8。在直接臂中它领先大约 20 个百分点（15 到 25）。因此排名并不翻转，而几乎同样尴尬的事情发生了。两个模型是否根本不同，以及相差多少，依赖于约定。完形排行榜的读者会称它们相等，生成式排行榜的读者会看见二十个百分点的差距。

直接臂中的差距带着我们从 :numref:`subsec_lm_generative` 知道的一项限定：它把 Qwen3-0.6B 没有框的回复算作错误。因此 `ranking flips` 之后的那一行在两条回复都陈述字母的 424 个条目上重复比较。在那里两个模型在 58% 和 76% 上是对的，差大约 18 个百分点（13 到 23）。差距的大部分在答案里，而不在格式里。

第二步关系到表的底行以及这份输出的最后四行。准确率把每个条目变成一个比特，对或错，并且在这些模型的完形准确率上，那些比特中许多是噪声。一个更平滑的分数是*金标准选项的每字节比特*：正确答案以比特计的负完形对数概率，除以其文本的字节。它是每个条目一个实数，并且在预测改变之前很久就移动。关于小模型和基准噪声的研究推荐这种连续分数 :cite:`Magnusson.Tai.Bogin.ea.2025,Heineman.Hofmann.Magnusson.ea.2025`。

它把我们这一对分开吗？输出把每一个差除以其区间宽度的一半，使得大于 1 的比率意味着区间排除零。对每个字符的准确率，比率是 0.4。对金标准每字节比特，它是 3.9：Qwen3.5-0.8B 在正确选项上每字节少花大约 0.16 比特，远在噪声之外。

在我们庆祝之前，看下一行。它在*错误*选项上也每字节少花 0.14 比特。Qwen3.5-0.8B 只是更善于预测 ARC 选项所由构成的那种文本，对或错。与知道答案有关的，是错误选项与正确选项之间的差距，而那个差距把这一对分开得并不比准确率更好，比率为 0.5。平滑分数更敏感，并且我们必须核对它对什么敏感。

现在是第三步，我们在观看之前固定的比较。对每一个模型，`gain` 是其在 letter-0 下与在完形求和下的准确率的配对差，问题是这一对的两个模型是否增益不同。单元格还打印每一个检查点的增益，并把每一个后训练检查点与其基座孪生比较。它的最后一张表做我们推迟的配对比较：每一条归一化的完形规则对照完形求和，对每一个检查点，以准确率百分点计。

```{.python .input #scoring-contrasts}
%%tab pytorch
def gain(m, col='ll'):  # letter-0 minus cloze-sum, correct per item
    return np.subtract(*((predict(convention_scores(arc, m, c, col)) ==
                          GOLD).astype(float)
                         for c in ('letter-0', 'cloze-sum')))

def verdict(e, drift, names, n=len(ARC)):  # nearer end beyond drift wins
    return (names[0] if e[1] > drift else names[1] if e[2] < -drift else
            f'not resolved at {n} items')

# Drift of these contrasts between batch sizes 8 and 1 (bf16), measured on
# the two models re-scored at batch 1; the largest stands for all of them
drift = max([abs(gain(m).mean() - gain(m, 'll_bs1').mean()) for m in PAIR]
            + [abs((gain(PAIR[1]) - gain(PAIR[0])).mean() -
                   (gain(PAIR[1], 'll_bs1') -
                    gain(PAIR[0], 'll_bs1')).mean())])
print(f'drift of the contrasts, batch 8 vs 1: {drift:.3f}')
e = boot(gain(PAIR[1]), gain(PAIR[0]))
print('pair, difference of (letter-0 - cloze-sum):')
print(f'    {show(e)} ('
      + verdict(e, drift, [m[5:] + ' gains more' for m in PAIR[::-1]]) + ')')
print('letter-0 - cloze-sum:')
for m in MODELS:
    e = boot(gain(m))
    print(f'    {m[5:]}: {show(e)} '
          f'({verdict(e, drift, ("letter-0 ahead", "cloze-sum ahead"))})')
print('post-trained - base, difference of (letter-0 - cloze-sum):')
for base, post in zip(BASES, PAIR):
    e = boot(gain(post), gain(base))
    print(f'    {post[5:]} - {base[5:]}: {show(e)}')
    print('        (' + verdict(e, drift, ('post-trained gains more',
                                          'base gains more')) + ')')
points = lambda e: (f'{100 * e[0]:+.1f} '  # in accuracy points
                   f'[{100 * e[1]:+.1f}, {100 * e[2]:+.1f}]')
print('normalized cloze rule minus cloze-sum, accuracy points:')
print(pd.DataFrame({c: {SHORT[m]: points(boot(CORRECT[m, c],
                                              CORRECT[m, 'cloze-sum']))
                        for m in MODELS}
                    for c in ('cloze-token', 'cloze-char', 'cloze-PMI')}
                   ).to_string())
```

Qwen3.5-0.8B 从字母格式比 Qwen3-0.6B 多增益大约 12 个百分点，区间从 5 到 18 个百分点，远离开 1.4 个百分点的漂移。这是本节测得的答案。两条可辩护的约定对我们这一对意见不同，一条看不见差，另一条看见清楚的差，并且这种意见不同本身被确立在噪声之外。输出的其余部分显示每一个检查点都从字母格式增益，21 到 34 个百分点，并且 500 个条目不能分辨一个后训练模型是否比其基座孪生增益更多或更少。

最后一张表了结我们在完形家族中留下未决的。PMI 对五个检查点中的每一个都比求和高 7 到 10 个百分点，并且它的每一个区间都离开零超过漂移。那个增益是真实的。每个词元和每个字符的比率增益介于 0 与 5 个百分点之间，并且它们十个区间中没有一个离开漂移。因此在求和的三种修补中，只有 GPT-3 和 OLMES 为这个数据集所选的那一种被表明在这里有帮助。除以长度也可能有帮助，但 500 个条目不能说。

### 推理与直接答案的比较（Reasoning and Direct Answers Compared）
:label:`subsec_lm_reasoning_direct`

我们仍欠两个生成式实验臂的比较。回想它们的设置：直接回复在思考关闭时贪心写出，在 1,024 个词元以内，推理回复在思考打开时采样，在 4,096 个以内。在前 100 个条目上，两个臂都持有 Qwen3-0.6B 和 Qwen3-1.7B 的回复，因此它们的裁决可以配对。

```{.python .input #scoring-reasoning-vs-direct}
%%tab pytorch
for m in ARMS['reasoning'][0]:
    n = ARMS['reasoning'][1]  # the first n subset items
    col = lambda arm, c: gen_column(m, arm, c).iloc[:n]
    cut = {arm: (col(arm, 'finish_reason') == 'length').mean()
           for arm in ARMS}
    binds = [arm for arm in ARMS if cut[arm] > 0.3]  # cuts over 30%: binds
    d = paired(CORRECT[m, 'gen-reasoning'], CORRECT[m, 'gen-direct'])
    r, g = (CORRECT[m, f'gen-{arm}'][:n] for arm in ('reasoning', 'direct'))
    both = (col('reasoning', 'letter').notna() &
            col('direct', 'letter').notna()).to_numpy()  # both committed
    differ = (col('reasoning', 'letter') != col('direct', 'letter'))[both]
    acc = [col(arm, 'correct')[both].astype(float).mean() for arm in ARMS]
    tokens = [col(arm, 'n_tokens').mean() for arm in ARMS]
    print(f'{m[5:]}, first {n} items: reasoning - direct {show(d)}')
    only = [int(((a == 1) & (b == 0)).sum()) for a, b in ((r, g), (g, r))]
    print(f'    accuracy {r.mean():.2f} and {g.mean():.2f}; right only with '
          f'reasoning {only[0]}, only directly {only[1]}')
    print('    (' + (f'{" and ".join(binds)} budget binds: no direction'
                     if binds else verdict(d, 0, ('reasoning ahead',
                                                  'direct ahead'), n))
          + '); cut at the budget: ' + ', '.join(
              f'{arm} {v:.2f}' for arm, v in cut.items()))
    print(f'    both replies commit to a letter on {both.sum()}: they differ '
          f'on {differ.sum()}')
    print(f'    accuracy there {acc[1]:.2f} (reasoning), {acc[0]:.2f} '
          f'(direct), descriptive')
    print(f'    mean tokens {tokens[1]:.0f} (reasoning), {tokens[0]:.0f} '
          f'(direct), 1 for a scored letter')
```

对 Qwen3-0.6B，推理领先大约 18 个百分点（7 到 29）。它的直接回复在这 100 个条目中的 49 个上是对的，因此其中一半是错的或不可读的，这给推理留下许多可修补的。推理回复在直接回复错过的 25 个条目上是对的，并且在直接回复曾经对的 7 个上是错的。

对 Qwen3-1.7B，估计大约是 7 个百分点偏向推理，区间从 0 到 15，因此在 100 个条目上这个增益未分辨。更大的模型在没有推理时已经在 100 个条目中的 76 个上是对的。那给推理留下 24 个可修：它修好 11 个并弄坏 4 个。十一对四看起来像增益，而十五个条目太少，不能证明一个。两个臂中几乎没有回复达到其预算，因此这些是关于模型的陈述，而不是关于我们的词元上限。

关于代价没有疑问。一条推理回复从 Qwen3-0.6B 取大约 1,000 个词元，从 Qwen3-1.7B 取 1,300 个，大约是它们直接回复的十倍和五倍，并且大约是一个被打分字母的单个词元的一千倍。

两个臂也逐条意见不同。在两条回复都承诺一个字母之处，较小的模型在 88 个条目中的 30 个上点名不同的字母，较大的在 95 个中的 16 个上。在那 88 个和 95 个条目上，推理在 66% 上是对的对照 56%，以及在 84% 上对照 80%。（输出称这些数字为描述性的，并且不给它们区间，因为回复本身选取了条目。）因此字母似然和推理臂测量一个模型的两种行为：它立刻说出什么，以及它在一页斟酌之后得出什么。对一个将在思考打开时被使用的模型，第二种才要紧，并且似然分数看不见它。七个百分点是否值得五倍的词元，由应用决定，并且有 100 个条目时我们还不能确信那七个。

### 长度散布与字母偏好（Length Spread and Letter Preferences）

本节早先的两个预测现在可以核对。第一个是楔形。条件 :eqref:`eq_lm_norm_flip` 说，当一个条目的选项长度相差更多时，求和与一条归一化规则更经常意见不同。我们按它们的*长度散布*（length spread）把 500 个条目分成三份，即最长选项的长度除以最短选项的长度，以字符计，并计数完形求和与每个字符的比率选择不同选项的次数，在五个检查点上汇集。

```{.python .input #scoring-length-spread}
%%tab pytorch
lengths = matrix(arc, MODELS[0], 'cloze', 'n_chars')  # same for all models
spread = np.nanmax(lengths, 1) / np.nanmin(lengths, 1)
tercile = pd.qcut(pd.Series(spread).rank(method='first'), 3,
                  labels=False).to_numpy()  # ties broken by item order
flips = np.stack([predict(convention_scores(arc, m, 'cloze-sum')) !=
                  predict(convention_scores(arc, m, 'cloze-char'))
                  for m in MODELS]).astype(float)  # (checkpoints, items)
pooled, C = flips.mean(0), boot_counts(len(ARC))

def ci(point, reps):  # a point estimate and its percentile interval
    return show((point, *np.percentile(reps, [2.5, 97.5])))

rates = []  # per resample; items are drawn with all checkpoints together
for t in range(3):
    inside = tercile == t
    rates.append(C[:, inside] @ pooled[inside] / C[:, inside].sum(1))
    print(f'tercile {t + 1}, spread {spread[inside].min():.2f} to '
          f'{spread[inside].max():.2f}: '
          f'{ci(pooled[inside].mean(), rates[t])}')
print('top - bottom:', ci(pooled[tercile == 2].mean() -
                          pooled[tercile == 0].mean(), rates[2] - rates[0]))
print(pd.DataFrame({f'tercile {t + 1}': flips[:, tercile == t].mean(1)
                    for t in range(3)},
                   index=[m.removeprefix('Qwen/') for m in MODELS]).round(3))
```

在选项最均匀的那三分之一条目中，两条规则在 17% 的预测上意见不同，在中间三分之一上 37%，在选项最不均匀的三分之一上 57%。最高三分之一比最低三分之一高出 40 个百分点（33 到 47），并且每一个检查点都显示同样的上升。楔形是真实的。在选项不均匀的条目中超过一半上，一个模型的答案由我们是否除以长度决定。ARC 的选项短；在它们是整句之处，效应有更多余地（练习 :exref:`ex_lm_scoring-hellaswag`）。

第二个关系到字母。一个字母分数可以被对字母本身的偏好左右，并且演示可以制造一个：五个答案大多是 C 的演示教会模型说 C。我们的覆盖 A 到 D，并且我们说过这应当防止它。单元格计数每一个检查点预测的字母，不带和带演示，旁边是正确字母。

```{.python .input #scoring-letter-bias}
%%tab pytorch
counts = {'gold': collections.Counter('ABCDE'[g] for g in GOLD)}
for m in MODELS:
    for conv in ('letter-0', 'letter-5'):
        counts[f'{m.removeprefix("Qwen/")} {conv}'] = collections.Counter(
            'ABCDE'[i] for i in predict(convention_scores(arc, m, conv)))
print(pd.DataFrame(counts).T.reindex(columns=list('ABCDE')).fillna(0)
      .astype(int))
```

不带演示时，Qwen3.5-0.8B 在 500 个条目中的 223 个上回答 D，而 D 在 123 个上正确，并且 Qwen3-0.6B 说 C 的次数大约是 C 正确次数的一半。带五个平衡的演示时，两个分布都接近正确的那个。（列 E 只能计数三个有五个选项的条目。）字母格式对其标签携带一个先验（prior），正如 :numref:`subsec_lm_calibration` 的提示，并且平衡的演示减少它（练习 :exref:`ex_lm_scoring-letters`）。

### 一张图中的网格（The Grid in One Figure）

最后一张图汇集网格：左侧是每一个检查点在全部 500 个条目上运行过的七种约定下的准确率，右侧是我们这一对的配对差。它的七个区间中有四个跨过零，三个没有。

```{.python .input #scoring-flip-figure}
%%tab pytorch
chance = np.mean([1 / len(it[2]) for it in ARC])
_, axes = d2l.plt.subplots(1, 2, figsize=(10, 3.5), gridspec_kw={
    'wspace': 0.3})
# The conventions run on all 500 items
d2l.plot_intervals(PAIR_CONVS, {m.removeprefix('Qwen/'): tuple(np.array(
    [ACC.get((m, c), (np.nan,) * 3) for c in PAIR_CONVS]).T)
    for m in MODELS}, 'convention', 'accuracy', reference=chance,
    axes=axes[0])
d2l.plot_intervals(PAIR_CONVS, {'Qwen3.5-0.8B - Qwen3-0.6B': tuple(np.array(
    [PAIR_DIFF[c] for c in PAIR_CONVS]).T)}, 'convention',
    'Qwen3.5-0.8B - Qwen3-0.6B', reference=0, axes=axes[1])
axes[0].legend(loc='lower left', bbox_to_anchor=(0, 1), ncol=3,  # above
               frameon=False);  # the panel, clear of every interval
```

本节每一个区间都来自几行自助法（bootstrap），它们把 500 个条目当作独立抽取，并且 GSM8K 样本池的带重采样题目并越过它们内部的样本。我们按区间是否排除零来判断差，并且有两次裁决是“未分辨”。要分辨七个百分点，需要多少个条目？配对检验加上什么？一个模型可能在训练中见过的基准是否仍测量任何东西，并且当没有钥匙可比较时我们做什么？:numref:`sec_lm_eval_suites` 为这些问题打造工具。

## 小结（Summary）

一个分数是一条把模型的输出变成一个数的规则，并且这条规则伸得比人们预期的更远：进入提示的格式、归一化和词元边界、一段长文本上的窗口、生成答案的解析器和词元预算、精度和批量大小。一个检查点在同样的 500 道 ARC-Challenge 题上，取决于规则，在 39% 与 79% 之间是对的，并且在它先推理的 100 道上 83%。仅解析器就把一个 GSM8K 准确率从 6% 移到 42%。规则的若干部分可以放在坚实的地面上：楔形条件说明求和与均值在何处意见不同，每字节比特在分词器改变后仍能存活，并且 pass@k 有一个无偏估计量，其不确定性大多来自题目的选择。对我们在开头固定的那一对模型，没有任何约定逆转排名，但它们之间的差距从完形打分下的无，到模型写出答案时的 20 个百分点。因此一次比较只有在一种被完整陈述的约定下才有意义。

## 练习

1. [code] **HellaSwag 上的归一化。** HellaSwag 要求一段短场景的四个结尾中最合理的那个。它的结尾是长度不等的整句。数据集 `Rowan/hellaswag` 是一组 parquet 文件，`huggingface_hub.hf_hub_download` 获取它们，`pd.read_parquet` 读取它们。
    1. 按本节的子集规则选取 2,000 个验证条目，以场景为提示、结尾为选项，在 `'sum'` 和 `'char'` 下，对两个基座检查点打分。与 ARC-Challenge 相比，归一化对准确率的效应有多大？
    1. 计算条目的长度散布，以及两条规则按三分之一的意见不同，正如 :numref:`subsec_lm_flips`。:eqref:`eq_lm_norm_flip` 是否解释两个基准之间的差？
   :exlabel:`ex_lm_scoring-hellaswag`

1. [code] **每一种约定下的校准。** 登记的分数 `result('arc-scores')` 对本题足够，并且它不需要 GPU。
    1. 对完形求和、每个字符的比率、PMI 和 letter-0，用 softmax 把每个条目的分数变成概率，并为 Qwen3-1.7B 计算期望校准（calibration）误差和一张可靠性图（:numref:`sec_classification`）。校准和准确率是否把四种约定排成同样的顺序？
    1. 每个字符分数的 softmax，是求和分数在一个随选项而变的温度下的 softmax。写下那个温度。它对选项长的条目上的置信度做什么？
    1. 在一半条目上为每一种约定拟合一个温度，并在另一半上计算校准误差。哪一种约定增益最多？

1. **手算每字节比特。**
    1. 一个模型在一段文本上达到每个词元困惑度 16。第二个分词器把第一个的每一个词元切成两个，并且第二个模型给每一段文本与第一个相同的概率。第二个模型的每个词元困惑度和每字节比特，相对于第一个是什么？
    1. `bits_per_byte` 用 $w$ 个词元的窗口和 $w/4$ 的步幅给一段长文本打分。模型为每个被打分的词元处理多少个位置，并且第一个窗口之后的一个词元至少从多少个词元的上下文预测？
    1. 在 :numref:`subsec_lm_bpb` 中，把步幅减半使 512 个词元的窗口分数降低 0.06 每字节比特，使 2,048 的窗口降低 0.02。为什么更长窗口的增益更小？

1. **插入估计与 pass@k 的方差。** 对一道 $p = 0.3$ 且 $k = 5$ 的题，:numref:`subsec_lm_passk` 从 $n = 20$ 个样本发现估计量 $\hat U$ 的方差为 0.018。
    1. 证明插入估计 $1 - (1 - c/n)^k$ 从不大于 $\hat U$，仅当 $k = 1$、$c = 0$ 或 $c = n$ 时相等。提示：把 $\binom{n-c}{k} / \binom{n}{k}$ 写成 $k$ 个因子的乘积，并把每一个因子与 $(n-c)/n$ 比较。
    1. 对大的 $n$，$\hat U$ 接近 $1 - (1 - c/n)^k$。把这个 $c/n$ 的函数在 $p$ 附近展开到一阶，并证明方差近似为 $k^2 p (1-p)^{2k-1} / n$。在 $n = 20$ 处求该近似的值。
    1. $n = 20$ 处两个值中哪一个更大，并且为什么它们的差随 $n$ 增长而缩小？
   :exlabel:`ex_lm_scoring-plugin`

1. **样本还是题目。** 对 pass@1，$M$ 道题、每题 $n$ 个样本的均值方差是 $(w/n + b)/M$，其中 $w = \mathbb{E}[p_i (1 - p_i)]$ 是题内方差，$b = \textrm{Var}[p_i]$ 是题间方差。
    1. 在 $nM$ 个样本的固定预算以及我们想要多少题目都可以时，哪个 $n$ 使方差最小？
    1. 假定写出并核对一道题的代价与 $r$ 个样本一样多，使得预算是 $M(n + r)$。用 $w$、$b$ 和 $r$ 求出最好的 $n$。
    1. 从 :numref:`subsec_lm_passk` 中方差单元格的输出，为两个模型估计 $w$ 和 $b$，并对 $r = 10$ 和 $r = 1000$ 求最好的 $n$ 的值。对样本池的哪些用途，那个 $n$ 太小，无论方差说什么？
   :exlabel:`ex_lm_scoring-budget`

1. [code] **最小贝叶斯风险。** ●● 多数投票需要一个提取器。最小贝叶斯风险（minimum Bayes risk）选择不需要：它返回平均而言与其他样本最相似的那个样本。登记的样本池足够，并且本题不需要 GPU。
    1. 为 GSM8K 样本池实现它，以整段解答之间的 `d2l.chrf` 作为相似度（:numref:`sec_seq2seq`），并把它的准确率与 maj@8 比较，在题目上配对。
    1. 证明多数投票是同一条规则，相似度为“若两个样本承诺同一答案则为 1，否则为 0”。
    1. 在哪些题上两条规则选择不同，并且其中哪一条在那里更经常是对的？

1. [code] **批量大小与裕度。** ● 当一个分数移动超过一个裕度时，预测随批量大小改变。本题需要 GPU。
    1. 用 Qwen3-0.6B 在批量大小 1 和 32、bf16 和 fp32 下，以完形格式给 500 个条目打分，并计数在完形求和下改变的预测。
    1. 对 bf16，画出分数改变的分布以及裕度的分布。从两个分布，在一个条目的改变独立于其裕度的假定下，预测改变的预测数目，并与计数比较。
    1. 批量大小 8 与 32 之间的漂移是否小于 1 与 32 之间的？答案对其来源暗示什么？

1. [code] **字母偏好。** ● 不带演示时，Qwen3.5-0.8B 在 500 个条目中的 223 个上选择 D。前两部分需要 GPU。第三部分可以在登记的分数上完成。
    1. 在其选项的四种循环旋转下给每一个四选项条目打分，使得每一个选项在每一个字母后面各站一次。预测跟随选项的次数有多少，跟随字母的次数有多少？
    1. 把每个选项的对数概率在四种旋转上平均，并从平均做预测。对 D 的偏好是否消失？把准确率与 letter-0 和 letter-5 比较，带配对区间。
    1. 旋转每个条目需要四次前向传播。改为从 50 个条目估计字母上的先验，从其对数减去其他条目的字母分数，正如 :numref:`subsec_lm_calibration` 的上下文校准所做的，并比较。
   :exlabel:`ex_lm_scoring-letters`

1. [code] **一次打分审计。** ●● Qwen3 报告 :cite:`Yang.Li.Yang.ea.2025` 列出 Qwen3-0.6B-Base 在 MMLU 基准上 5 样本准确率 52.81。数据集 `cais/mmlu` 是一组 parquet 文件，每个科目一个文件夹。
    1. 按本节的子集规则选取 1,000 道测试题，用 `d2l.format_mc` 在 `mmlu` 格式下打分。用每个科目的五道开发题作为演示，并在前面放上这一行 “The following are multiple choice questions (with answers) about {subject}.”。报告带自助法区间的准确率。它是否包含已发表的数？
    1. 一次改变约定的一部分：没有科目行、没有演示、带 `'char'` 的完形格式、批量大小 1、fp32。对每一次改变，列出与第一部分的配对差。
    1. 这些部分中哪些是一份报告必须陈述的，才能让读者把其数复现到一个百分点以内？

1. [extended] **容器中的 HumanEval。** ●● 在一个没有网络访问的容器中，从 Qwen3-1.7B 为 HumanEval 的 40 道题各抽取 10 个样本（数据集 `openai/openai_humaneval`），用 `d2l.run_python_tests` 运行它们，并报告 pass@1、pass@5 和 pass@10，带题目上的区间。把无偏估计与插入估计比较。容器保护什么，而 `run_python_tests` 的限制并不保护？
   :exlabel:`ex_lm_scoring-humaneval`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §18.4]{.kicker}

给语言模型打分<br>**似然分数 · 每字节比特 · 解析器 · pass@k · 推理 · 约定**
:::
:::

::: {.slide title="一个模型在同样的题上对 39% 或对 79%（One Model Is Right on 39% or on 79% of the Same Questions）"}
[问题]{.kicker}

Qwen3-1.7B 在 ARC-Challenge 上：四个选项的科学题，猜测给出 25%。

| 答案如何被读取 | 准确率 |
|---|---|
| 每个答案文本的概率，在其词元上求和 | 0.39 |
| 同样的，减去答案在 `Answer:` 之后的对数概率 | 0.46 |
| 选项字母的概率 | 0.72 |
| 字母，在五个已解答例子之后 | 0.76 |
| 模型写，解析器读取字母 | 0.79 |
| 模型先推理，再写（500 个条目中的 100 个） | 0.83 |

::: {.d2l-note .warn}
各行之间模型什么也没有改变。哪一个数是它的分数？
:::
:::

::: {.slide title="到这套幻灯片结束时你能够（By the End of This Deck You Can）"}
[目标]{.kicker}

- 用似然给一道多项选择题打分，在两种格式和四种归一化之下；
- 用每字节比特比较分词器不同的模型；
- 说出解析器、词元预算和批量大小对一个分数做什么；
- 无偏地估计 pass@k，并把它与多数投票区分开；
- 在若干约定下读取两个模型的配对差。

**想法：**一个**分数**是一种约定，一条事先固定的规则，把模型的输出变成一个数。

**贯穿例子：**500 道 ARC-Challenge 科学题和五个检查点。**基座**模型只被训练来预测下一个词元，**后训练**的则进一步在对话上训练。Qwen3-0.6B 和 Qwen3.5-0.8B 是要比较的一对，在任何分数之前固定。
:::

::: {.slide title="一次测量需要一条提示、一条打分规则和一条误差条（A Measurement Needs a Prompt, a Scoring Rule and an Error Bar）"}
[本节位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 动作 | 节 |
|---|---|
| 打开一个检查点 | 用 Hugging Face 使用预训练模型 |
| | 用本书自己的代码运行已发布检查点 |
| 测量它 | 提示与上下文学习 |
| | **给语言模型打分** |
| | 评测套件、评判者与误差条 |
| 内部与外部 | 可解释性 |
| | API 之后的模型 |
:::

::: {.col .narrow}
- **使用：**钉扎的加载器、生成器，以及标签读出（限制在标签词的词元上的 softmax）。
- **略过：**配对检验和样本量、被污染的基准、没有钥匙的答案。
:::
:::
:::

::: {.slide title="一道题有三种打分方式（One Question Has Three Ways to Be Scored）"}
[约定]{.kicker}

![](../img/mdl-lm-pretrained-scoring-conventions.svg){height=400px}

三种都合理，并且没有任何东西保证它们一致。这里（a）和（b）一致：Qwen3-0.6B-Base 偏好二氧化碳的文本，并给字母 B 概率 0.86。
:::

::: {.slide title="一个模型对一道题给出三个答案（One Model Gives Three Answers to One Question）"}
一位农夫想用附近海里的水浇她的蔬菜。这是个好主意吗？

| | 选项 | Qwen3-0.6B 在我们读取时选择它 |
|---|---|---|
| A | 是，因为海水很多。 | |
| B | 是，因为海水有许多天然肥料。 | 字母 |
| **C** | **否，因为海水对陆地上生长的植物太咸。** | 它写出的回复 |
| D | 否，因为海水比雨水污染得多。 | 答案文本 |

::: {.d2l-note .warn}
它写出的回复在 500 个条目中的 451 个上点名一个字母。在其中 352 个上，三种读法给出至少两个不同的答案。
:::
:::

::: {.slide title="似然分数在续写上对对数概率求和（A Likelihood Score Sums Log-Probabilities over the Continuation）"}
[似然分数]{.kicker}

$$\ell(c \mid x) = \sum_{t=1}^{m} \log p(c_t \mid x, c_{<t})$$

- $x$：提示。$c$：一个选项。$c_1, \ldots, c_m$：它的**续写**，它加到提示上的词元。一次前向传播给出全部项。
- `' oxygen'` 加上 1 个词元，`' carbon dioxide'` 2 个，字母 `' B'` 1 个。
- 对照 lm-evaluation-harness——一个给基准打分的标准程序——核对：在 32 位浮点中 200 个预测中的 200 个一致。

::: {.d2l-note .rule}
被打分的词元必须拼出选项。对每一个新分词器和每一种格式计数边界合并。这里：2,000 中的 0。
:::
:::

::: {.slide title="字母格式给一个词元打分并测试第二种技能（The Letter Format Scores One Token and Tests a Second Skill）"}
| | 完形 | 字母 |
|---|---|---|
| 提示 | `Question: …` `Answer:` | 问题，`A. …` 到 `D. …`，`Answer:` |
| 选项 | 选项的文本 | `' A'` 到 `' D'` |
| 每个选项的词元 | 一个或多个 | 一个 |
| 模型看见选项 | 否 | 是 |
| 询问 | 这个答案有多可能？ | 读、选、点名字母 |

- 前面有 $k$ 个已解答条目：letter-0、letter-5。
- 2022 年的模型常常不能把一个字母绑定到其选项（Robinson 等，2023）。

::: {.d2l-note}
当前的小模型能否点名字母，在下面测量。
:::
:::

::: {.slide title="求和与均值在由长度比设定的楔形内意见不同（Sum and Mean Disagree inside a Wedge Set by the Length Ratio）"}
[长度归一化]{.kicker}

选项 $a$：$l_a$ 个词元，每个词元的平均对数概率 $m_a$。选项 $b$：$l_b < l_a$ 个词元，均值 $m_b$。两个均值都为负。

- 若 $|m_a| < |m_b|$，均值选 $a$。若 $l_a |m_a| < l_b |m_b|$，求和选 $a$。

$$1 < \frac{|m_b|}{|m_a|} < \frac{l_a}{l_b}: \quad \text{the mean picks } a, \text{ the sum picks } b$$

| 每个词元的 $\log p$ | 二氧化碳，2 个词元 | 氧气，1 个词元 | 比率 | 求和选择 |
|---|---|---|---|---|
| 虚构 | 各 $-1.0$ | $-1.5$ | 1.5，在 $(1, 2)$ 内 | 氧气 |
| Qwen3-0.6B-Base | 各 $-3.9$ | $-8.9$ | 2.3，在外 | 二氧化碳 |

::: {.d2l-note}
每个选项一个词元：楔形是空的。字母不需要归一化。
:::
:::

::: {.slide title="意见不同随选项长度散布从 17% 升到 57%（Disagreement Rises from 17% to 57% with the Spread of Option Lengths）"}
一个条目的**长度散布**：其最长选项的字符除以其最短选项的。500 个条目分成三份，五个检查点汇集。

| 三分之一 | 长度散布 | 求和与每个字符规则意见不同 | 95% 区间 |
|---|---|---|---|
| 最均匀 | 1.00 到 1.29 | 0.17 | 0.14 到 0.21 |
| 中间 | 1.29 到 1.60 | 0.37 | 0.32 到 0.42 |
| 最不均匀 | 1.60 到 6.00 | 0.57 | 0.52 到 0.63 |

- 最高三分之一减去最低：0.40，区间 0.33 到 0.47。每一个检查点都显示上升。

::: {.d2l-note}
在不均匀条目中超过一半上，除以长度决定答案。
:::
:::

::: {.slide title="检查：每一条规则下哪个选项获胜？（Check: Which Option Wins under Each Rule?）"}
[检查]{.kicker}

**PMI** 规则：$\log P(c \mid \text{question}) - \log P(c \mid \texttt{Answer:})$，问题把答案的概率抬高了多少。

| 选项 | 词元 | 问题之后的 $\log P$ | `Answer:` 之后的 $\log P$ |
|---|---|---|---|
| $a$ | 1 | $-2.0$ | $-3.0$ |
| $b$ | 2 | $-3.0$ | $-7.0$ |

在求和、每个词元以及 PMI 下，哪个选项获胜？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。**求和：$a$，因为 $-2.0 > -3.0$。每个词元：$b$，因为 $-1.5 > -2.0$。PMI：$b$，因为 $-3.0 + 7.0 = 4.0$ 胜过 $-2.0 + 3.0 = 1.0$。三条可辩护的规则，两个答案。

在 ARC 上测量，与求和配对：PMI 对每一个检查点增益 7 到 10 个百分点。每个词元和每个字符增益 0 到 5，未分辨。
:::
:::
:::

::: {.slide title="每字节比特在分词器改变后仍能存活；困惑度不能（Bits per Byte Survives a Change of Tokenizer; Perplexity Does Not）"}
[连续文本]{.kicker}

$$\textrm{bpb} = \frac{1}{B} \sum_{t=1}^{T} -\log_2 P(x_t \mid x_{<t}) = \frac{T}{B} \log_2 \textrm{PPL}$$

$B$：文本的字节。$T$：它的词元。PPL：每个词元的困惑度。在 $T/B = 0.25$ 时困惑度 16 是每字节 1 比特。

| 留出代码 | 每字节词元 | PPL | 每字节比特 |
|---|---|---|---|
| Qwen3-0.6B-Base | 0.362 | 3.41 | 0.64 |
| Qwen3.5-0.8B-Base | 0.379 | 3.63 | 0.71 |

- 按词元两个模型相差 5%，按字节 10%。

::: {.d2l-note .rule}
按字节比较，也跨文本：一个模型在散文上困惑度 10.5，在代码上 3.4，但每字节比特 0.88 和 0.64。
:::
:::

::: {.slide title="窗口设置把一个分数从 0.93 移到 0.81（Window Settings Move One Score from 0.93 to 0.81）"}
一段长文本在 `ctx` 个词元的窗口中打分，窗口按 `stride` 前进，每个词元一次。一个不被打分的边界词元 `<|endoftext|>` 是第一个的上下文。

- 10 个词元，`ctx` 4，`stride` 2：窗口给 4、2、2 和 2 个词元打分。

| Qwen3-0.6B-Base，wikitext-2 | stride = ctx | stride = ctx/2 |
|---|---|---|
| ctx 512 | 0.93 | 0.87 |
| ctx 2,048 | 0.83 | 0.81 |

::: {.d2l-note .rule}
每个被打分词元更多上下文降低分数。每一个每字节比特数字都报告 `ctx`、`stride` 和边界词元。
:::
:::

::: {.slide title="2016 年的维基百科不是留出文本（Wikipedia from 2016 Is Not a Held-Out Text）"}
每字节比特，2,048 个词元的窗口，步幅 1,024：

| 文本 | 字节 | Qwen3-0.6B-Base | Qwen3.5-0.8B-Base |
|---|---|---|---|
| wikitext-2 测试，截至 2016 年的维基百科 | 1,290,000 | 0.81 | 0.82 |
| 两个发布之后写的散文 | 68,000 | 0.88 | 0.87 |
| 两个发布之后写的代码 | 56,000 | 0.64 | 0.71 |

- 第一段文本可用于预训练。另外两段当时还不存在。
- 0.81 对照 0.88 混合了两种差：见过或未见过，百科全书或教科书。

::: {.d2l-note}
一次比较不能把记忆与领域改变分开。
:::
:::

::: {.slide title="仅解析器就把 GSM8K 准确率从 6% 移到 42%（The Parser Alone Moves GSM8K Accuracy from 6% to 42%）"}
[生成的答案]{.kicker}

100 道算术文字题，每题 8 条抽样解答，在四个以一行 `#### 72` 结束的已解答例子之后。一个**提取器**找到数字。

| 提取器读取数字 | Qwen3-0.6B | Qwen3.5-0.8B |
|---|---|---|
| 只在一行 `#### N` 上 | 0.00 | 0.09 |
| 在 `####` 或 “the answer is” 之后（严格） | 0.06 | 0.09 |
| 否则文本中的最后一个数字 | 0.42 | 0.45 |

- Qwen3-0.6B 在 800 个样本中写出那一行一次。大多数答案以粗体或放在框里到来。
- 每个模型大约 280 条额外记分中，有 2 条和 13 条是在词元预算处被切断的回复。

::: {.d2l-note .rule}
严格的解析器把知识与格式一起测量。宽松的可以为一个从未给出的答案记分。
:::
:::

::: {.slide title="无偏的 pass@k 估计量是子集的一个份额（The Unbiased pass@k Estimator Is a Fraction of Subsets）"}
**pass@k：**若每一个以概率 $p$ 正确，则 $k$ 个样本中至少有一个正确的概率 $1 - (1-p)^k$。从 $n$ 个样本、其中 $c$ 个正确（Chen 等，2021）：

$$\hat U = 1 - \binom{n-c}{k} \Big/ \binom{n}{k}$$

- 持有一个正确样本的大小为 $k$ 的子集所占的份额。它是无偏的。
- $n = 4$，$c = 1$，$k = 2$：6 对中有 3 对错过正确样本。

@!scoring-passk-check

::: {.d2l-note}
**插入** $1 - (1 - c/n)^k$ 有放回地抽取，并且偏低，在第二行偏低 0.036。
:::
:::

::: {.slide title="八个样本上的投票增益 7 到 12 个百分点，并停留在 pass@8 之下（Voting over Eight Samples Gains 7 to 12 Points and Stays below pass@8）"}
::: {.cols .vc}
::: {.col .fig .big}
@!scoring-passk-figure
:::

::: {.col}
**maj@8：**8 个样本中最频繁答案的准确率。

| | Qwen3-0.6B | Qwen3.5-0.8B |
|---|---|---|
| pass@1 | 0.41 | 0.43 |
| maj@8 | 0.48 | 0.55 |
| pass@8 | 0.70 | 0.71 |
| 8 处的插入 | 0.64 | 0.66 |

- maj@8 减去 pass@1，在题目上配对：0.07（0.02 到 0.11）和 0.12（0.07 到 0.18）。

::: {.d2l-note}
在 16% 到 22% 的题上，一个正确样本在样本池里，而投票错过了它。
:::
:::
:::
:::

::: {.slide title="检查：每题 80 个样本会收窄带吗？（Check: Would 80 Samples per Problem Narrow the Band?）"}
[检查]{.kicker}

$M = 100$ 道题、每题 $n = 8$ 个样本的平均 pass@1 有一条 $\pm 8$ 个百分点的带。其方差是

$$\frac{1}{M}\Bigl(\underbrace{\mathbb{E}\bigl[p_i(1-p_i)\bigr]/n}_{\text{within problems}} + \underbrace{\textrm{Var}[p_i]}_{\text{between problems}}\Bigr),$$

其中 $p_i$ 是一个样本解出题目 $i$ 的概率。题内项的测得份额：0.07 和 0.09。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。**几乎不会。十倍的样本至多去掉题内项，不到方差的十分之一：带收窄不到 5%。两倍的题目把它收窄 29%。
:::
:::
:::

::: {.slide title="时间限制不是沙箱（A Time Limit Is Not a Sandbox）"}
[执行检查]{.kicker}

对代码，裁决来自运行测试，在一个带时间和内存限制的新 Python 进程中。一个函数的四个版本：

@!scoring-run-tests-check

- 进程以我们的权限运行。它可以读取并删除我们的文件，并到达网络。

::: {.d2l-note .warn}
模型写出的代码只在容器中运行。HumanEval 自己的框架发布时，其执行那一行被注释掉。
:::
:::

::: {.slide title="推理在 Qwen3-0.6B 上增益 18 个百分点，在 Qwen3-1.7B 上是未分辨的 7（Reasoning Gains 18 Points on Qwen3-0.6B and an Unresolved 7 on Qwen3-1.7B）"}
[回答之前的推理]{.kicker}

**直接：**思考关闭，贪心，最多 1,024 个词元。**推理：**思考打开，采样，最多 4,096。回复以框中的字母结束。

| 同样的 100 个条目 | Qwen3-0.6B | Qwen3-1.7B |
|---|---|---|
| 准确率，推理 / 直接 | 0.67 / 0.49 | 0.83 / 0.76 |
| 差，带配对 95% 区间 | 0.18（0.07 到 0.29） | 0.07（0.00 到 0.15） |
| 只在推理时对 / 只在直接时对的条目 | 25 / 7 | 11 / 4 |
| 每条回复的词元，推理 / 直接 | 1,019 / 91 | 1,321 / 242 |
| 二者都点名一个字母之处的不同字母 | 88 中的 30 | 95 中的 16 |

::: {.d2l-note}
一个被打分的字母是一个词元，并显示模型立刻说出什么。它在一千个词元的斟酌之后得出什么，是另一次测量。
:::
:::

::: {.slide title="批量大小改变最多 2% 的 bf16 预测，在 fp32 中一个也不改（Batch Size Changes up to 2% of bf16 Predictions and None in fp32）"}
[批量漂移]{.kicker}

bf16：16 位浮点，模型以它存储并运行。fp32：32 位。

| 批量 8 对照批量 1 | 模型 | 约定 | 500 中改变的预测 | 最大分数改变 |
|---|---|---|---|---|
| bf16 | Qwen3-0.6B | 完形，求和 | 6 | 1.1 奈特 |
| bf16 | Qwen3-0.6B | 字母 | 12 | 0.78 奈特 |
| bf16 | Qwen3.5-0.8B | 完形，求和 | 1 | 0.35 奈特 |
| bf16 | Qwen3.5-0.8B | 字母 | 7 | 0.27 奈特 |
| fp32 | Qwen3-0.6B | 二者 | 0 | 0.0001 奈特 |

- 浮点和依赖于其顺序，GPU 计算核按批量的形状选取那个顺序。

::: {.d2l-note .rule}
陈述精度和批量大小。模型之间低于这种**批量漂移**（这里 0.2 到 1.0 个百分点）的差不是一个差。
:::
:::

::: {.slide title="没有任何约定逆转这一对；差距从 0 到 20 个百分点（No Convention Reverses the Pair; the Gap Runs from 0 to 20 Points）"}
@!scoring-flip-figure

::: {.d2l-note}
右侧：Qwen3.5-0.8B 减去 Qwen3-0.6B，在 500 个条目上配对。完形：$-1$ 到 $+3$ 个百分点，区间含 0。字母：11（6 到 16）。写出：20（15 到 25），并且在两条回复都点名字母之处 18。观看之前固定：差距在字母下比在完形求和下大 12 个百分点（5 到 18）。
:::
:::

::: {.slide title="平滑分数更敏感，并且不只对知识敏感（A Smooth Score Is More Sensitive, and Not Only to Knowledge）"}
**正确选项的每字节比特：**$-\log_2 P(\text{correct option} \mid \text{question})$ 除以选项的字节。每个条目一个实数，而准确率是一个比特。

| Qwen3.5-0.8B 减去 Qwen3-0.6B | 差 | 差除以其区间半宽 |
|---|---|---|
| 准确率，完形每个字符 | 0.01 | 0.4 |
| 正确选项的每字节比特 | $-0.16$ | 3.9 |
| 错误选项的每字节比特 | $-0.14$ | 3.3 |
| 错误减去正确 | 0.02 | 0.5 |

- 比率大于 1：区间排除零。

::: {.d2l-note .warn}
Qwen3.5-0.8B 更好地预测 ARC 选项的文本，对或错。追踪答案的那一部分把这一对分开得并不比准确率更好。
:::
:::

::: {.slide title="检查：一个被报告的分数必须陈述什么？（Check: What Must a Reported Score State?）"}
[检查]{.kicker}

一张模型卡说 “ARC-Challenge: 72%”。在你把它与你自己的一个数比较之前，你需要知道什么？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。**格式（完形、字母或写出）以及演示；归一化；对写出的答案，提示、采样器、思考开或关、词元预算和解析器；精度和批量大小；条目；以及一个区间。对 Qwen3-1.7B，72% 是不带演示的字母格式。
:::
:::
:::

::: {.slide title="收束（Wrap-up）"}
- 一个分数是一条规则。一个检查点在同样的 500 道题上，取决于规则，在 39% 到 79% 上是对的，并且在它先推理时在 100 道的 83% 上。
- 求和与归一化规则在由长度比设定的楔形内意见不同：在均匀条目的 17% 上，在不均匀的 57% 上。
- 每字节比特跨分词器比较模型，并且依赖于窗口以及文本是否被见过。
- 解析器把 GSM8K 准确率从 6% 移到 42%。pass@k 有一个无偏估计量。投票比一个样本增益 7 到 12 个百分点。
- 推理：Qwen3-0.6B 18 个百分点，Qwen3-1.7B 未分辨的 7，代价是 10 倍和 5 倍的词元。
- 这一对从不交换位置，但其差距从 0 到 20 个百分点。

**下一节：**何时一个差是真实的，以及那需要多少个条目。
:::
