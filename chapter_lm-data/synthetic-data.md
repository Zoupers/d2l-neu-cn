# 合成与改写数据（Synthetic and Rephrased Data）
:label:`sec_lm_synthetic_data`

<!-- For maintainers. Plan: docs/llm/language_models_part_plan.md, "3.5
Synthetic and Rephrased Data"; blueprint docs/llm/blueprints/ch03_data.md,
section 3.5. Rights: the rephrased corpus is FineWeb-Edu text (ODC-By)
rewritten by an Apache-2.0 model and ships as text with its attribution;
Nemotron-CC-v2 (NVIDIA Data Agreement for Model Training) is cited, never
shipped. Every prose sentence that quotes an arm result says "at T1 scale
(8.1M-parameter proxies, 2^24 tokens)" (author ruling: 20.5 runs its proxy
comparison at T1). The judge runs with thinking on and no thinking budget
(author ruling R3, 2026-11-20); open for the author: max_tokens 12,000
leaves 4 of 60 replies without a verdict. -->

前面各节把网页给出的文本当作原料，决定留下什么、如何去掉副本，以及每一种文本读多少遍。到 :numref:`sec_lm_data_mixtures` 结束时，供给已经见底：一个被读许多遍的小来源，远不如同样大小的许多新鲜来源。语言模型（language model）给出一条几年前听起来还会显得古怪的出路。它可以写出更多文本。

下面是这个想法的最小版本，本节稍后会运行它。一个二十亿参数（parameter）的模型（model）读到一篇教育网页上关于口腔止痛漱口水的段落，并把它改写成百科全书的风格。改写比来源更干净，保留了每一条事实，而模型只花了几秒。如果一段可以改写，一百万段也可以，一次预训练（pretraining）运行就可以把每个来源按原文读一遍、再按改写读一遍，而不是把原文读两遍。Maini 及其同事（2024）用 C4 网页爬取（web crawl）做了这件事，并报告他们的模型大约快三倍就达到了同样的困惑度（perplexity）。此后，整份爬取也按同样方式被改写过。

生成文本（generated text）有代价，而且这些代价很难在任何一个单独例子里看出来。一次改写可以改掉一个数字或加上一条主张，读起来却仍然完全通顺。同一条提示（prompt）的多个样本，彼此相似的程度远高于不同的人写出的文档。而一个从模型文本中学习的模型，会连同内容一起学会生成器（generator）的习惯。本节测量这些代价。它构建一条改写（rephrase）流水线（pipeline）并检查产出，然后在同等预算（equal budget）的真实文本、改写数据（rephrased data）以及二者混合上训练小模型，并在两种文本上分别评估。两个问题收束本节：当模型一代接一代地向模型学习时会发生什么，以及究竟谁可以在生成文本上训练。

```{.python .input #synthetic-data-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #synthetic-data-extras}
%%tab pytorch
import collections
import gzip
import hashlib
import io
import concurrent.futures
import itertools
import json
import os
import pathlib
import re
import shutil
import tarfile
import textwrap
import time
import pandas as pd
from scipy import sparse
```

正文中展示的改写，大约 150 条，由 Qwen3.5-2B 以 bf16 在一块 GPU 上现场生成，只需几分钟。更大的一切都曾计算一次并登记：一份 470 万词元（token）的来源块及其改写组成的语料（corpus）、一个评判模型（judge）对其中六十条的结论，以及比较中的十五次训练运行。正常构建读取这些文件，并重复一次训练运行的开头作为核验；把 `D2L_RERUN` 设为 `ARTIFACTS` 中的一个名字，则会改为重新生成该文件。这些运行使用 :numref:`sec_lm_data_mixtures` 的更宽代理（proxy），规模取该节较小的 T1，因此比较的每一个结果都陈述在 T1 规模（8.1M 参数的代理，$2^{24}$ 个词元）。

```{.python .input #synthetic-data-config}
%%tab pytorch
REPHRASER = 'Qwen/Qwen3.5-2B'  # writes the rephrasings (non-thinking)
JUDGE = d2l.EDU_LABELLER_LOCAL['model']  # checks them: Qwen3.8-27B (vLLM)
JUDGE_MAX_TOKENS = 12_000  # the judge reasons first: no thinking budget
JUDGE_PER_SERVER = 1  # requests in flight per judge server: repeatable
PROXY_SMALL = d2l.ProxyCfg(num_hiddens=192, num_heads=3, num_blks=4,
                           warmup_frac=0.1)  # 26 of 256 steps: see below
TOKENS, U, VAL_U = 2**24, 2**21, 2**19  # per run; S1 and S2; validation
SEEDS, EPOCHS = (0, 1, 2), 8  # data-order seeds; arm A's passes over S1
CHUNK_TOKENS = 400            # the bound of chunk_doc
LEN_RATIO = (0.5, 1.5)  # a rewrite outside is dropped (cut short, padded)
FLAGS = dict(copy_rate=0.8, num_fidelity=1.0)  # past these: flagged, kept
SAMPLING = dict(temperature=0.7, top_p=0.9, seed=0)  # every rephrasing
GPU = torch.cuda.is_available()
SMALL = not GPU  # the CPU path: fewer, shorter live generations
DTYPE = torch.bfloat16 if GPU else torch.float32
N_LIVE = 4 if SMALL else 60          # live chunks per style
LIVE_MAX_SRC = 100 if SMALL else CHUNK_TOKENS  # their longest source
N_SAMPLES = 3 if SMALL else 9        # samples of one prompt (opening)
OPEN_MAX_SRC = 200                   # the opening chunk's longest source
NEW_TOKENS = 192 if SMALL else 512   # max_new_tokens of a live rephrase
SEED_TOKENS = 96 if SMALL else 300   # max_new_tokens from a seed
MIN_WORDS = 50                       # the seed comparison's shortest output
LIVE_BATCH, REGEN_BATCH, N_JUDGE = 32, 96, 60  # 96: a part in < 30 min
REGEN_TOKENS = 512                   # max_new_tokens of the corpus
EVAL_AT, LOG_EVERY, LIVE_TOKENS = (0.25, 0.5, 0.75, 1.0), 4, 2**20
ARTIFACTS = {  # name: (registered key, file a regeneration writes)
    'reph-s1': ('lm-rephrase-fwedu-5m-v1', 'reph-s1.jsonl.gz'),
    'reph-s2': ('lm-rephrase-fwedu-5m-v1', 'reph-s2.jsonl.gz'),
    'reph-val': ('lm-rephrase-fwedu-5m-v1', 'reph-val.jsonl.gz'),
    'reph-judge': ('lm-data-synth-results-v1', 'reph-judge.json'),
    'synth-arms': ('lm-data-synth-results-v1', 'synth-arms.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)
assert GPU or not RERUN, 'the regenerations generate text and train on a GPU'
assert GPU or not os.environ.get('CUDA_VISIBLE_DEVICES'), (
    'a GPU slot without CUDA: the small CPU path must not be captured')
RERUN_DIR = os.path.join('..', 'data', 'lm', 'rerun')
with torch.device('meta'):
    N_PARAMS = d2l.num_params(d2l._proxy_model(PROXY_SMALL))
TIER = (f'at T1 scale ({N_PARAMS / 1e6:.1f}M-parameter proxies, '
        f'2^{round(math.log2(TOKENS))} tokens per run)')
TAG = f'[{TIER}]'

def say(*args, sep=' '):
    """print, each line wrapped to the page's 100 columns."""
    print('\n'.join(l if len(l) <= 100 else textwrap.fill(
        l, 100, subsequent_indent='    ', break_long_words=False,
        break_on_hyphens=False) for l in sep.join(map(str, args)).split('\n')))

say(f'proxy comparison {TIER.replace(" scale", "")}; GPU={GPU}, '
    f'SMALL={SMALL}, regenerating: {", ".join(sorted(RERUN)) or "none"}')
PINS = {REPHRASER: d2l.HF_REVISIONS[REPHRASER],
        JUDGE: d2l.EDU_LABELLER_LOCAL['revision']}
for m, rev in PINS.items():
    say(f'  {m}@{rev[:8]}')
```

登记了两个文件。语料是 FineWeb-Edu 文本（ODC-By），由一个 Apache-2.0 模型改写，因此它以文本形式随书发行，并带上 ODC-By 所要求的署名（attribution），每一个打印出来的例子都带着它。结果文件持有评判模型的结论、十五次运行的日志，以及三行 Cosmopedia。

```{.python .input #synthetic-data-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-rephrase-fwedu-5m-v1'] = (  # FineWeb-Edu chunks and their
    # wiki-style rewrites by Qwen3.5-2B, 4.7M tokens (20.5); ODC-By
    d2l.LM_DATA_URL + 'lm-rephrase-fwedu-5m-v1.tar',
    '1b8598668e0959eeef5f4b0045cc7ed6574880e1')
d2l.DATA_HUB['lm-data-synth-results-v1'] = (  # the judge's verdicts, the 15
    # proxy runs of the five arms and three Cosmopedia rows (20.5)
    d2l.LM_DATA_URL + 'lm-data-synth-results-v1.json',
    'd27e4094b3936e83efc89b6ccc69760f538c49fd')

TAR_KEY, TAR_FILE = 'lm-rephrase-fwedu-5m-v1', 'lm-rephrase-fwedu-5m-v1.tar'
RES_KEY = 'lm-data-synth-results-v1'
UPSTREAM = ('lm-mix-web-20m-v1', 'lm-mix-val-1m-v1', 'lm-mix-runs-t1-v1',
            'lm-r2-tokenizer-v1')
for name, keys in (('this section', (TAR_KEY, RES_KEY)),
                   ('upstream', UPSTREAM)):
    say(f'{name}: registered', ', '.join(
      k for k in keys if k in d2l.DATA_HUB) or 'none', '| pending:',
        ', '.join(k for k in keys if k not in d2l.DATA_HUB) or 'none')
RESULTS = None  # the registered results: judge verdicts, runs, Cosmopedia

def write_json(path, obj):
    with open(path, 'w') as f:  # strict JSON: a missing value is null
        json.dump(obj, f, sort_keys=True, default=float, allow_nan=False)

if RES_KEY in d2l.DATA_HUB:
    with open(d2l.lm_artifact(RES_KEY)) as f:
        RESULTS = json.load(f)
```

## 合成数据的种类（Kinds of Synthetic Data）
:label:`subsec_lm_synth_kinds`

由模型写出的文本以四种方式进入训练。模型可以从一个种子（seed）写出新文档，例如一个主题、一份提纲或一个网页：一章教科书、一个故事、一道带解答的练习。它可以改写已有文档，就像那个例子。它可以为后训练（post-training）写出示范（demonstration），也就是教会一个预训练模型遵循指令的那些请求与回答。它还可以给数据打标签（label）：:numref:`sec_lm_quality_filtering` 的教育得分是由 Qwen3.8-27B 给出的，因此该节的分类器（classifier）是从合成数据（synthetic data）的标签中学到的。本节把前两种当作预训练数据来处理。

二者的差别在于它们能添加什么。一次尽职的改写改变文本的形式，却不改变其内容，因为事实就是来源的那些事实。从种子出发的一次生成可以添加内容，这既是它的许诺，也是它的风险，因为内容来自生成器的记忆，错误也包括在内。

流畅（fluency）在这里证明不了什么；一段流畅的文字可以带着一个错误的数字。生成数据必须按其效果来评判：用它训练的模型在留出（held-out）数据上改进了多少，与在同等代价下不用它训练的模型相比。生成文本能够有帮助的最著名演示是 phi-1（Gunasekar 及其同事，2023），一个 13 亿参数的代码模型，在大约 60 亿词元的过滤（filter）网页代码、以及大约 10 亿词元由 GPT-3.5 写出的教科书与练习上训练。它在 HumanEval 上达到 50.6% 的 pass@1，就其规模而言是一个很强的分数。这个结果是真实的，也是狭窄的。它涉及 HumanEval 所测试的那种短 Python 函数，论文本身也考察了它生成的练习是否像基准（benchmark），并且它并没有表明生成的教科书对一个通用语言模型而言，每个词元教给的东西多于好的真实文本。那个问题需要在同等代价下做受控比较，我们在下面以小规模运行它。

## 改写网页（Rephrasing the Web）
:label:`subsec_lm_synth_rephrase`

Maini 及其同事（2024）把他们的配方称为 WRAP，即网页改写增广预训练（web rephrase augmented pretraining）。一个现成的指令微调（instruction-tuned）模型以几种风格改写网页文本块，其中包括“像 Wikipedia 那样”以及问答形式，语言模型则在真实文本与改写文本各半上训练。在 C4——一份仍留有大量噪声的爬取——上，他们报告预训练大约快三倍，并且在同等算力下，在 Pile 的若干子集上困惑度平均低 10% 以上。他们把增益解释为两部分：改写比网页更干净，并且它们的风格更接近评估所用的文本。第二部分给出一个我们可以检验的预测，我们在评估时再回到它。

此后，改写已经达到整份爬取的规模。Nemotron-CC（Su 及其同事，2024）用质量分类器给 Common Crawl 排序，把低质量文档改写成更干净的文本，并把高质量文档变成问答对以及其他形式。它当前的发行版 Nemotron-CC-v2 加入了 2024 年与 2025 年的爬取，按其数据集卡片（dataset card），大约 2.5 万亿词元由 Mistral-NeMo-12B-Instruct 与 Qwen3-30B-A3B 写出；卡片还把 DeepSeek 以及其他 Qwen 模型列在其生成器之中。它按 NVIDIA Data Agreement for Model Training 发布，因此本书引用它，并不随书发行其中任何内容。FinePhrase（Niklaus 及其同事，2026）把 FineWeb-Edu——我们所用来源——改写成 4860 亿词元的常见问题、教程、表格与数学应用题，由 SmolLM2-1.7B-Instruct 生成，并按 ODC-By 发布。其作者在超过一万亿生成词元上比较了提示、生成器与来源。他们发现，大于大约十亿参数的生成器并不带来额外收益，并报告生成代价比先前的合成数据集（synthetic dataset）低至三十分之一。正是这一发现，使得一个二十亿参数的改写器（rephraser）在这里是合理的选择，而不只是便宜的选择。

我们的流水线是同一件事的缩微版。改写有四步：把文档切成块（chunk），把每一块包进一条提示，生成，再过滤回复。两条提示遵循 Maini 及其同事的两种风格：一段百科全书文字，以及一段问答对话。二者都以同一条指令结束：保留每一条事实、名称与数字，并且不添加任何东西。二者也都禁止 Markdown。小型指令微调模型喜欢用粗体标题和项目列表来回答，而一篇百科全书文章两者都没有。

块最多持有 400 个词元，并在句子结束处结束，因此模型改写的是它能一眼看住的一段文字，并且从不改写半句。`rephrase_docs` 把长度相近的提示批量（batch）送过 Transformers 的 `generate`，并为每条回复记录模型是结束了这一轮，还是词元用尽。一条词元用尽的回复停在句子中间，会被丢掉。还有一个细节对 Qwen 模型很重要。决定模型是否先在 `<think>` 块中思考的，是它的聊天模板（chat template），而不是它的权重（weight）（:numref:`sec_lm_hf_models`）。思考（thinking）文本在预训练语料中没有位置，因此调用模板时使用 `enable_thinking=False`，并且函数断言没有任何回复含有思考标记。

```{.python .input #synthetic-data-rephrase-defs}
%%tab pytorch
#@save
REPHRASE_PROMPTS = {  # style -> user prompt; {text} is the source chunk
    'wiki': (
        'Rewrite the following text as a clear, well-organized passage in '
        'the style of an encyclopedia article, in plain prose paragraphs '
        'without Markdown, headings or lists. Preserve every fact, name and '
        'number; add nothing that the text does not say. Reply with the '
        'passage only.\n\nText:\n{text}'),
    'qa': (
        'Rewrite the following text as a conversation of questions and '
        'answers in plain text without Markdown: each question on its own '
        'line starting with "Question:", each answer on its own line '
        'starting with "Answer:". Preserve every fact, name and number; add '
        'nothing that the text does not say. Reply with the conversation '
        'only.\n\nText:\n{text}')}

#@save
def _token_pieces(tokenizer):
    """The text of every token id decoded on its own, cached on the
    tokenizer (a byte of a multi-byte character decodes to U+FFFD)."""
    pieces = getattr(tokenizer, '_d2l_pieces', None)
    if pieces is None:
        pieces = tokenizer.batch_decode([[i] for i in range(len(tokenizer))])
        tokenizer._d2l_pieces = pieces
    return pieces

#@save
def chunk_doc(token_ids, tokenizer, max_tokens=400):
    """Split a document's token ids into chunks of at most max_tokens ids:
    sentences end at a line break or at ., ? or ! (closing quotes and
    brackets allowed) before white space; each chunk takes whole sentences
    while they fit, and a sentence longer than max_tokens is cut into
    pieces of max_tokens. The chunks concatenate to the document."""
    ids, pieces = [int(t) for t in token_ids], d2l._token_pieces(tokenizer)
    ends = []  # positions after which a sentence ends
    for k, t in enumerate(ids):
        p = pieces[t]
        after = pieces[ids[k + 1]] if k + 1 < len(ids) else ' '
        core = p.rstrip().rstrip('"\')]”’»')
        if k + 1 == len(ids) or '\n' in p or (core[-1:] in ('.', '?', '!')
                                              and (p[-1:].isspace() or
                                                   after[:1].isspace())):
            ends.append(k + 1)
    chunks, cur, start = [], [], 0
    for end in ends:
        sentence, start = ids[start:end], end
        if len(cur) + len(sentence) <= max_tokens:
            cur += sentence
            continue
        if cur:
            chunks.append(cur)
        while len(sentence) > max_tokens:  # an over-long sentence
            chunks.append(sentence[:max_tokens])
            sentence = sentence[max_tokens:]
        cur = sentence
    return chunks + [cur] if cur else chunks

#@save
def _synth_generate(model, tokenizer, prompts, max_new_tokens, batch,
                    temperature, top_p, seed, progress=None):
    """Generate a chat reply to every prompt (non-thinking template) in
    batches of similar length with left padding; batch k samples under the
    seed (seed, k). Returns (text, n_out, finish) per prompt in input
    order: finish is 'stop' when the model ended its turn and 'length'
    when max_new_tokens ran out first. progress: seconds between lines."""
    import transformers
    chat = [tokenizer.apply_chat_template(
        [{'role': 'user', 'content': p}], tokenize=False,
        add_generation_prompt=True, enable_thinking=False) for p in prompts]
    ids = tokenizer(chat, add_special_tokens=False)['input_ids']
    stop = model.generation_config.eos_token_id
    stop = [stop] if isinstance(stop, int) else list(stop)
    pad = (tokenizer.pad_token_id if tokenizer.pad_token_id is not None
           else stop[0])
    sample = temperature > 0
    cfg = transformers.GenerationConfig(  # nothing from the model's config
        max_new_tokens=max_new_tokens, do_sample=sample,
        temperature=temperature if sample else None,
        top_p=top_p if sample else None, top_k=0 if sample else None,
        eos_token_id=stop, pad_token_id=pad)
    device = next(model.parameters()).device
    order = sorted(range(len(ids)), key=lambda i: -len(ids[i]))
    out, t0, shown, n_new = [None] * len(ids), time.time(), time.time(), 0
    for k, a in enumerate(range(0, len(order), batch)):
        rows = order[a:a + batch]
        T = max(len(ids[i]) for i in rows)
        X = torch.tensor([[pad] * (T - len(ids[i])) + ids[i] for i in rows],
                         device=device)
        mask = torch.tensor([[0] * (T - len(ids[i])) + [1] * len(ids[i])
                             for i in rows], device=device)
        torch.manual_seed(int(np.random.SeedSequence(
            [seed, k]).generate_state(1)[0]))
        with torch.inference_mode():
            G = model.generate(input_ids=X, attention_mask=mask,
                               generation_config=cfg)
        for i, new in zip(rows, G[:, T:].tolist()):
            n = next((j for j, t in enumerate(new) if t in stop), None)
            new = new if n is None else new[:n]
            out[i] = (tokenizer.decode(new).strip(), len(new),
                      'length' if n is None else 'stop')
            n_new += len(new)
        if progress and time.time() - shown > progress:
            shown = time.time()
            print(f'  {a + len(rows):,} of {len(ids):,} prompts, '
                  f'{n_new / (shown - t0):,.0f} new tokens/s')
    return out

#@save
class _SynthRows(list):
    """The rows rephrase_docs keeps; .dropped holds the rows it dropped."""
    dropped = ()

#@save
def rephrase_docs(chunks, style, model_id='Qwen/Qwen3.5-2B',
                  max_new_tokens=512, batch=32, temperature=0.7, top_p=0.9,
                  seed=0, backend='hf', *, model=None, progress=None):
    """Rewrite each text of chunks in a style: a key of REPHRASE_PROMPTS,
    a prompt template with {text}, or a list of either, one per chunk.
    Non-thinking chat generation by model_id, or by model=(model,
    tokenizer) loaded once by the caller; backend='vllm' generates with
    vLLM instead (model: a vllm.LLM; request i samples under seed + i).
    Returns dict(index, src, out, n_out, finish) rows in
    input order; rows that ran out of tokens (finish 'length') are dropped
    and kept in .dropped. A reply with thinking text fails an assertion."""
    styles = style if isinstance(style, (list, tuple)) else [style] * len(
        chunks)
    prompts = [d2l.REPHRASE_PROMPTS.get(s, s).format(text=c)
               for s, c in zip(styles, chunks)]
    if backend == 'hf':
        m, tok = model or d2l.load_hf(model_id)
        outs = d2l._synth_generate(m, tok, prompts, max_new_tokens, batch,
                                   temperature, top_p, seed, progress)
    elif backend == 'vllm':  # the serving path, if vLLM is installed
        from vllm import LLM, SamplingParams
        rev = d2l.HF_REVISIONS.get(model_id)
        llm = model or LLM(model_id, revision=rev, tokenizer_revision=rev,
                           dtype='bfloat16', seed=seed,
                           gpu_memory_utilization=0.5)  # a shared card
        replies = llm.chat(
            [[{'role': 'user', 'content': p}] for p in prompts],
            [SamplingParams(temperature=temperature, top_p=top_p,
                            max_tokens=max_new_tokens, seed=seed + i)
             for i in range(len(prompts))],
            chat_template_kwargs=dict(enable_thinking=False))
        outs = [(r.outputs[0].text.strip(), len(r.outputs[0].token_ids),
                 'length' if r.outputs[0].finish_reason == 'length'
                 else 'stop') for r in replies]
    else:
        raise ValueError(f'unknown backend {backend!r}')
    rows = d2l._SynthRows()
    rows.dropped = []
    for i, (c, (text, n, finish)) in enumerate(zip(chunks, outs)):
        assert '<think>' not in text and '</think>' not in text, (
            f'chunk {i}: thinking text in the reply')
        (rows.dropped if finish == 'length' else rows).append(dict(
            index=i, src=c, out=text, n_out=n, finish=finish))
    return rows
```

我们怎样在不阅读的情况下分辨一次好的改写与一次坏的改写？有三个数字很便宜。*复制率*（copy rate）是两段文本字符 5 元语法（character 5-gram）集合的 Jaccard 相似度（Jaccard similarity）：对一份副本为 1，对一段与来源几乎不共享措辞的文本接近 0。一份副本什么也没添加，因此高复制率是一个警告。*数字保真度*（number fidelity）是来源的数字串在改写中再次出现的份额，这是对事实是否幸存的一个粗测。*长度比*（length ratio）用改写的长度除以来源的长度，按字符计，并抓住被截短或被填充的回复。对一组文本的多样性（diversity），我们统计它们全部 4 元语法中互异词 4 元语法的份额：当没有任何四词短语重复时为 1，当这些文本用同样的词说同样的事时则很小。

```{.python .input #synthetic-data-metric-defs}
%%tab pytorch
#@save
def synth_metrics(src, out):
    """Fidelity of a rewrite out of src: copy_rate, the Jaccard similarity
    of their sets of character 5-grams (1 for a copy); num_fidelity, the
    share of src's distinct digit strings (7, 1,300, 3.14) that are digit
    strings of out (1 if src has none); len_ratio, len(out) / len(src) in
    characters."""
    grams = lambda t: {t[i:i + 5] for i in range(len(t) - 4)}
    nums = lambda t: set(re.findall(r'\d+(?:[.,]\d+)*', t))
    a, b, s = grams(src), grams(out), nums(src)
    return dict(copy_rate=len(a & b) / len(a | b) if a | b else float(
        src == out), num_fidelity=len(s & nums(out)) / len(s) if s else 1.0,
                len_ratio=len(out) / max(len(src), 1))

#@save
def distinct_n(texts, n=4):
    """The share of distinct word n-grams among all word n-grams of texts
    (NFC, lowercase, \\w+ words, as d2l.shingles); 0.0 without n-grams."""
    grams = [g for t in texts for g in d2l.shingles(t, n)]
    return len(set(grams)) / len(grams) if grams else 0.0
```

现在看开篇的例子。来源是训练划分 S1 中第一个至少含三个数字、且至多 200 个词元的块。划分从 :numref:`sec_lm_data_mixtures` 的 FineWeb-Edu 网页池切出：S1 与 S2 各持有 $2^{21}$ 个词元的块用于训练（training），第三个划分持有该池单独验证（validation）文档中的 $2^{19}$ 个词元的块。一次改写之后，我们在温度（temperature）0.7 下把同一条提示再采样九次，这是本节每一次改写的设置。

```{.python .input #synthetic-data-opening}
%%tab pytorch
ATTRIBUTION = ('Source text: FineWeb-Edu (HuggingFaceFW/fineweb-edu, '
               f'sample-10BT, ODC-By 1.0); rewrites by {REPHRASER} '
               '(Apache-2.0)')
KEYS = d2l.MIX_CONFIGS['t1']['keys']
WEB = d2l.load_pool(KEYS['web-20m'])
VAL = d2l.load_pool(KEYS['web-val-1m'], 'web-val-1m')
TOK = d2l.r2_tokenizer()
EOS = WEB.meta['eos_id']
for P in (WEB, VAL):  # the reference tokenizer made both pools
    assert P.meta['tokenizer_sha256'] == d2l.R2_TOKENIZER_SHA256

def documents(pool):
    """(doc_id, token ids without the EOS) of every document of a pool."""
    root = pathlib.Path(pool.ids.filename).parent
    with gzip.open(root / pool.meta['docs'], 'rt') as f:
        ids = [json.loads(line)['doc_id'] for line in f]
    ends = np.flatnonzero(np.asarray(pool.ids) == EOS)
    assert len(ends) == len(ids) == pool.meta['n_docs']
    return [(i, pool.ids[a:b]) for i, a, b in zip(ids, np.r_[0, ends[:-1]
                                                               + 1], ends)]

def take_chunks(docs, budgets):
    """Consecutive runs of the documents' chunks, in order, one run per
    (split, budget): a run ends with the first chunk at which its chunks,
    each with its EOS, hold more than budget tokens, so a pool of them
    has budget // seq_len windows."""
    runs, cur, n = {}, [], 0
    for doc_id, ids in docs:
        for c in d2l.chunk_doc(ids, TOK, CHUNK_TOKENS):
            split, budget = budgets[len(runs)]
            cur.append(dict(chunk_id=f'{split}-{len(cur):05d}',
                            doc_id=doc_id, ids=c))
            n += len(c) + 1
            if n > budget:
                runs[split], cur, n = cur, [], 0
                if len(runs) == len(budgets):
                    return runs
    raise ValueError(f'fewer than {budgets} tokens in the pool')

DOCS = documents(WEB)
SPLITS = {**take_chunks(DOCS, [('S1', U), ('S2', U)]),
          **take_chunks(documents(VAL), [('val', VAL_U)])}
S1, S2, SV = SPLITS.values()
N_DOCS = {k: len({c['doc_id'] for c in v}) for k, v in SPLITS.items()}
print(pd.DataFrame([dict(split=k, pool='web val' if k == 'val' else 'web',
                         documents=N_DOCS[k], chunks=len(v),
                         tokens=sum(len(c['ids']) + 1 for c in v))
                    for k, v in SPLITS.items()]).to_string(index=False))

def side_by_side(a, b, width=46, head=('source', 'rewrite')):
    """Two texts in two columns, lines broken at width characters."""
    A, B = (textwrap.wrap(t.replace('\n', ' '), width) for t in (a, b))
    print(f'{head[0]:{width}} | {head[1]}')
    for x, y in itertools.zip_longest(A, B, fillvalue=''):
        print(f'{x:{width}} | {y}')

numbers = lambda t: set(re.findall(r'\d+(?:[.,]\d+)*', t))
OPEN = next(c for c in S1 if len(c['ids']) <= OPEN_MAX_SRC and len(
    numbers(TOK.decode(c['ids']))) >= 3)
OPEN_SRC = TOK.decode(OPEN['ids'])
GEN_MODEL = d2l.load_hf(REPHRASER, dtype=DTYPE)
one = d2l.rephrase_docs([OPEN_SRC], 'wiki', model=GEN_MODEL,
                        max_new_tokens=NEW_TOKENS, **SAMPLING)
OPEN_ROW = (list(one) + one.dropped)[0]
say(f'\n{OPEN["chunk_id"]} ({len(OPEN["ids"])} tokens), finish '
    f'{OPEN_ROW["finish"]}:')
side_by_side(OPEN_SRC, OPEN_ROW['out'])
say({k: round(v, 3) for k, v in d2l.synth_metrics(
  OPEN_SRC, OPEN_ROW['out']).items()})
many = d2l.rephrase_docs([OPEN_SRC] * N_SAMPLES, 'wiki', model=GEN_MODEL,
                         max_new_tokens=NEW_TOKENS, batch=N_SAMPLES,
                         **SAMPLING)
SAMPLES = [r['out'] for r in sorted(list(many) + many.dropped,
                                    key=lambda r: r['index'])]
say(f'\n{N_SAMPLES} samples of the same prompt at temperature '
    f'{SAMPLING["temperature"]}: distinct 4-grams '
    f'{d2l.distinct_n(SAMPLES, 4):.3f} (one sample alone: '
    f'{d2l.distinct_n(SAMPLES[:1], 4):.3f}); their first words:')
for s in SAMPLES[:3]:
    say('  ', textwrap.shorten(s, 100))
say(ATTRIBUTION)
```

这次改写正是人们所希望的。它保留了四倍有效、50 名患者中的 48 名，以及对味道的十六条抱怨，并且读起来比来源更像一篇百科全书。然而它的数字保真度是 0.67，因为模型把 “approximately 30 minutes” 写成了 “approximately thirty minutes”，而对数字串的检查把这算作丢失了一个数字。便宜的检查在这里错了，而且错在无害的方向。我们还会遇到它在另一个方向上出错的改写。

九个样本显示出第二种代价。它们在这里或那里差一个词，但打印出来的三条都以同样的十个词开头，并且九个样本的 4 元语法中互异的不到一半。温度 0.7 给了模型足够的自由去改一个词，却不够去改一篇文本。一个指令微调模型对一条提示有一个偏好回答，而采样探索的是那个回答的邻域。

在大规模生成之前，我们在池中的二十份文档上检查分块器（chunker）。

```{.python .input #synthetic-data-chunk-check}
%%tab pytorch
rng = np.random.default_rng(0)
lengths, full = [], 0
for i in rng.choice(len(DOCS), 20, replace=False):
    ids = DOCS[i][1].tolist()
    chunks = d2l.chunk_doc(ids, TOK, CHUNK_TOKENS)
    assert sum(chunks, []) == ids  # the chunks are the document
    assert TOK.decode(sum(chunks, [])) == TOK.decode(ids)
    lengths += [len(c) for c in chunks]
    full += sum(len(c) == CHUNK_TOKENS for c in chunks)
assert max(lengths) <= CHUNK_TOKENS
assert all(len(c['ids']) <= CHUNK_TOKENS for v in SPLITS.values() for c in v)
say(f'20 pool documents (seed 0) -> {len(lengths)} chunks, each the '
    f'document\'s tokens in order; median {np.median(lengths):.0f} tokens, '
    f'longest {max(lengths)}; {full} of exactly {CHUNK_TOKENS} (a cut '
    'inside an over-long sentence, or a sentence that fit exactly)')
```

每一份文档都能从其块中精确恢复，因此分块什么也没丢掉，而中位块持有所允许的 400 个词元中的 382 个。

现在把 S1 的六十个块按每种风格改写，批量大小为 32，最多 512 个新词元。两条规则决定哪些回复被留下：词元用尽的回复被丢掉，长度比落在 $[0.5, 1.5]$ 之外的回复也被丢掉，这抓住拒绝、被截短的回复以及被填充的回复。复制率与数字保真度只给回复打旗标（flag）。它们被报告出来，并不用于挑选，因为我们刚刚看到数字保真度误判了一次好的改写，而一份由会误判的度量挑出来的语料会继承它的错误。每一个阈值都是流水线的一个参数，记录在其清单（manifest）中，而不是关于什么构成一次好改写的主张。

```{.python .input #synthetic-data-live-120}
%%tab pytorch
pool = [c for c in S1 if len(c['ids']) <= LIVE_MAX_SRC]
LIVE = [pool[i] for i in sorted(np.random.default_rng(0).choice(
    len(pool), N_LIVE, replace=False))]
texts, rows = [TOK.decode(c['ids']) for c in LIVE], []
for style in d2l.REPHRASE_PROMPTS:
    t0 = time.time()
    got = d2l.rephrase_docs(texts, style, model=GEN_MODEL, batch=LIVE_BATCH,
                            max_new_tokens=NEW_TOKENS, **SAMPLING)
    say(f'{style}: {len(texts)} chunks in {time.time() - t0:.0f} s, '
        f'{len(got.dropped)} dropped (out of tokens)')
    rows += [dict(style=style, chunk_id=LIVE[r['index']]['chunk_id'],
                  finish=r['finish'], n_out=r['n_out'], src=r['src'],
                  out=r['out'], **d2l.synth_metrics(r['src'], r['out']))
             for r in list(got) + got.dropped]
say(d2l.lm_peak(), '| no thinking text in any of the', len(rows),
    'replies (asserted)')

def drop_reason(df):
    """Why a row is dropped: 'length' (out of tokens), 'len_ratio' (its
    length ratio is outside LEN_RATIO) or '' (kept)."""
    inside = df.len_ratio.between(*LEN_RATIO)
    return pd.Series(np.where(df.finish == 'length', 'length', np.where(
        inside, '', 'len_ratio')), index=df.index)

def flags(df):
    """The flags of FLAGS as boolean columns (flagged rows are kept)."""
    return pd.DataFrame(dict(
        copy=df.copy_rate > FLAGS['copy_rate'],
        numbers=df.num_fidelity < FLAGS['num_fidelity']), index=df.index)

LIVE_ROWS = pd.DataFrame(rows)
LIVE_ROWS['drop'] = drop_reason(LIVE_ROWS)
KEPT = LIVE_ROWS[LIVE_ROWS['drop'] == '']
assert (KEPT.out != '').all()
F_LIVE = flags(KEPT)
STYLE_TABLE = pd.DataFrame([dict(
    style=s, prompt_sha256=hashlib.sha256(
        d2l.REPHRASE_PROMPTS[s].encode()).hexdigest()[:12],
    kept=int((g['drop'] == '').sum()),
    out_of_tokens=int((g['drop'] == 'length').sum()),
    len_ratio_out=int((g['drop'] == 'len_ratio').sum()),
    len_ratio=KEPT.loc[g.index[g['drop'] == '']].len_ratio.mean(),
    copy_rate=KEPT.loc[g.index[g['drop'] == '']].copy_rate.mean(),
    all_numbers=(KEPT.loc[g.index[g['drop'] == '']].num_fidelity == 1
                 ).mean(),
    flagged=F_LIVE.loc[g.index[g['drop'] == '']].any(axis=1).mean())
    for s, g in LIVE_ROWS.groupby('style', sort=False)])
print(STYLE_TABLE.round(3).to_string(index=False))
fig, axes = d2l.plt.subplots(1, 2, figsize=(7, 2.6))
for ax, col, thr, lab in zip(axes, ('copy_rate', 'num_fidelity'),
                             (FLAGS['copy_rate'], FLAGS['num_fidelity']),
                             ('copy rate', 'number fidelity')):
    for style, g in KEPT.groupby('style', sort=False):
        ax.hist(g[col], bins=np.linspace(0, 1, 21), alpha=0.6, label=style)
    ax.axvline(thr, color='black', linestyle=':', linewidth=1)
    ax.set_xlabel(lab)
axes[0].set_ylabel('rewrites')
axes[0].legend()
fig.tight_layout()
pick = {'worst number fidelity': KEPT.num_fidelity.idxmin(),
        'highest copy rate': KEPT.copy_rate.idxmax(),
        'lowest copy rate': KEPT.copy_rate.idxmin()}
rest = [i for i in KEPT.index if i not in pick.values()]
for k, i in enumerate(np.random.default_rng(1).choice(
        rest, min(2, len(rest)), replace=False)):
    pick[f'random {k + 1}'] = i
for name, i in pick.items():
    r = KEPT.loc[i]
    say(f'\n{name}: {r.chunk_id}, {r["style"]}, copy {r.copy_rate:.2f}, '
        f'numbers {r.num_fidelity:.2f}, length ratio {r.len_ratio:.2f}')
    side_by_side(textwrap.shorten(r.src, 420), textwrap.shorten(r.out, 420))
say(ATTRIBUTION)
```

两种风格表现不同。百科全书风格表现良好：60 条回复中除大约一条外全部留下，改写的长度大约与来源相当。对话比来源更长。大约四分之一在结束之前就用尽了 512 个新词元，再加上那些落在长度范围之外的，只有略多于一半幸存。这些计数来自一次抽样运行，在其他硬件上它们会移动几个。一种扩展其来源的风格，需要比一种复述其来源的风格更大的预算，而没有任何提示能改变这一点。

直方图（histogram）显示旗标所看到的东西。复制率从大约 0.2 铺到 1。高于 0.8 的近重复（near-duplicate）包括几乎没有可改写内容的块，例如上面打印的那句医学免责声明。大约五分之三的百科全书改写、以及大约一半的对话，数字保真度为 1。复制率最低的那次改写把一篇关于酥油的博文变成一条百科全书条目，并丢掉了其中关于联盟链接的说明，这正是我们希望一次改写做到的。它在数字保真度上也得了 0，只有阅读它才能判断是否丢失了一条事实。便宜的检查是警报，不是结论。

### 从种子生成（Generating from Seeds）
:label:`subsec_lm_synth_seeds`

改写受其来源约束。从种子生成是它更自由的亲戚：来源只提供一个主题，模型则写出一篇关于它的新文本。Cosmopedia，超过 250 亿词元、由 Mixtral-8x7B-Instruct 写出并按 Apache-2.0 发布，是记录最完整的例子。它的提示转动三个旋钮：一段种子文本（一个网页、一份课程提纲、一段教科书文字）、一种格式（一本教科书、一篇博文、一个故事）以及一类受众（幼童、大学生、研究者）。其数据集卡片陈述了理由：改变提示的受众与风格会提高输出的多样性。我们打印其中三行，然后在小规模上检验这一主张。以开篇的块为种子，我们用一条朴素提示生成九篇文本，再用三种格式乘三类受众生成九篇，并把二者都与开篇的九次改写比较。每个输出都被截到最短者的长度，因为互异 $n$ 元语法的份额随文本变长而下降。多样性测量两次：一次用互异 4 元语法，一次用所有成对的词 5 元语法集合的平均 Jaccard 相似度，后者就是 :numref:`sec_lm_dedup` 的近重复度量。

```{.python .input #synthetic-data-seeds}
%%tab pytorch
COSMO_FILES = {  # first file of each configuration, at the pinned revision
    'web_samples_v2': 'data/web_samples_v2/train-00000-of-00118.parquet',
    'stanford': 'data/stanford/train-00000-of-00013.parquet',
    'stories': 'data/stories/train-00000-of-00043.parquet'}
COSMO_ROWS = None if RESULTS is None else RESULTS['cosmopedia']
if 'synth-arms' in RERUN:  # registered with the results of the runs
    _, repo, rev, _ = d2l.LM_DATA_SOURCES['cosmopedia']
    COSMO_ROWS = [dict(config=c, row=0, **{
        col: d2l.lm_hub_rows(repo, path, rev, 0, 1, col)[0][0]
        for col in ('format', 'audience', 'seed_data', 'text_token_length')},
                       text=d2l.lm_hub_rows(repo, path, rev, 0, 1)[0][0][:200])
                  for c, path in COSMO_FILES.items()]
if COSMO_ROWS is None:
    say(f'Cosmopedia rows: registered with {RES_KEY} (pending)')
else:
    for r in COSMO_ROWS:
        say(f'cosmopedia/{r["config"]} row {r["row"]}: format '
            f'{r["format"]!r}, audience {r["audience"]!r}, seed data '
            f'{r["seed_data"]!r}, {r["text_token_length"]} tokens:')
        say('  ', repr(r['text'][:200]))
    say('Cosmopedia (HuggingFaceTB/cosmopedia, Apache-2.0)')
FORMATS = ('textbook section', 'blog post', 'short story')
AUDIENCES = ('young children', 'high-school students', 'professionals')
COSMO_STYLE = ('Write a {fmt} for {aud} about the topic of the extract '
               'below. Use your own words and examples; do not copy the '
               'extract.\n\nExtract:\n{{text}}')
PLAIN = ('Write a text about the topic of the extract below. Use your own '
         'words and examples; do not copy the extract.\n\nExtract:\n{text}')
styled = [COSMO_STYLE.format(fmt=f, aud=a) for f in FORMATS
          for a in AUDIENCES]
outs = {}
for name, style in (('one plain prompt', [PLAIN] * 9),
                    ('3 formats x 3 audiences', styled)):
    got = d2l.rephrase_docs([OPEN_SRC] * 9, style, model=GEN_MODEL, batch=9,
                            max_new_tokens=SEED_TOKENS, **SAMPLING)
    outs[name] = [r['out'] for r in sorted(list(got) + got.dropped,
                                           key=lambda r: r['index'])]
outs['rephrasings (opening)'] = SAMPLES
K = min(len(d2l.shingles(t, 1)) for v in outs.values() for t in v)
assert K >= MIN_WORDS, f'an output of {K} words: a refusal or an empty reply'
cut = {k: [' '.join(d2l.shingles(t, 1)[:K]) for t in v]
       for k, v in outs.items()}

def mean_jaccard(texts):
    """Mean Jaccard similarity of the word 5-gram sets of all pairs."""
    sets = [set(d2l.shingles(t, 5)) for t in texts]
    return np.mean([d2l.jaccard_exact(a, b)
                    for a, b in itertools.combinations(sets, 2)])

DIVERSITY = pd.DataFrame([dict(setting=k, outputs=len(v),
                               distinct_4=d2l.distinct_n(v, 4),
                               jaccard_5=mean_jaccard(v))
                          for k, v in cut.items()])
say(f'\none seed ({OPEN["chunk_id"]}), every output cut to its first {K} '
    f'words, temperature {SAMPLING["temperature"]}:')
print(DIVERSITY.round(3).to_string(index=False))
gain = DIVERSITY.distinct_4[1] - DIVERSITY.distinct_4[0]
say('conditioning on format and audience', 'raises distinct 4-grams by '
    f'{gain:.3f}' if gain >= 0.02 else 'lowers distinct 4-grams by '
    f'{-gain:.3f}' if gain <= -0.02 else
    f'leaves distinct 4-grams about equal ({gain:+.3f})')
for k in ('one plain prompt', '3 formats x 3 audiences'):
    say(f'{k}, first output:', textwrap.shorten(outs[k][0], 160))
```

提示旋钮起作用了。各截到 70 个词之后，九篇条件化文本几乎不共享任何 4 元语法（互异份额 0.995，朴素提示则大约 0.76），并且它们成对的平均 Jaccard 相似度到小数点后三位为零。三种设置都以同一温度采样，因此增益只来自提示。朴素提示已经比改写变化得更多（大约 0.44），因为要求就一个主题写作给模型留下了要求改写所不给的余地。那份余地既是生成的要点，也是它的风险。第一条条件化输出是一篇写给幼童的教科书章节，关于 “the magic of mouthwash for stomach pain”；来源中的漱口水治疗的是口腔疼痛。来自提示的多样性是形式的多样性。内容是否保持真实是另一个问题，而生成器从它自己的记忆中回答这个问题。

### 检查生成文本（Checking Generated Text）
:label:`subsec_lm_synth_checks`

六十条现场改写太少，不足以用来训练。登记的语料持有 S1、S2 与验证划分每一个块的百科全书风格改写，用同一条提示、同一个模型和同样的采样设置生成一次（下一个单元展示如何生成）。我们加载它，核验其文件正是本笔记本（notebook）会写出的那些，并向它提出在规模上要紧的问题。丢掉了多少改写，又为什么丢掉？数字被保留的频率如何？改写是否比其来源更互相重复？生成器已知会退回到同样的措辞，而 :numref:`sec_lm_dedup` 的 MinHash 找出瓦片（shingle）集合的 Jaccard 相似度高于 0.8 的块对；我们对 128 个哈希（hash）值使用适合该阈值的带与行，$(b, r) = (9, 13)$。生成器是否复现了它在自己训练中见过的基准题目？一次改写可能带进来源从未有过的污染（contamination），因此我们在同一节所建的 GSM8K、ARC-Challenge 与 MMLU 索引中，对来源与改写同样搜索 13 元语法命中。

```{.python .input #synthetic-data-corpus-checks}
%%tab pytorch
GEN_ID = dict(  # how the corpus is generated; every row records it
    model_id=REPHRASER, model_revision=d2l.HF_REVISIONS[REPHRASER],
    style='wiki', prompt_sha256=hashlib.sha256(
        d2l.REPHRASE_PROMPTS['wiki'].encode()).hexdigest(),
    max_new_tokens=REGEN_TOKENS, chunk_tokens=CHUNK_TOKENS,
    batch=REGEN_BATCH, **SAMPLING)
NAMES = {('S1', 'src'): 'train_src_S1', ('S1', 'reph'): 'train_reph_S1',
         ('S2', 'src'): 'train_src_S2', ('S2', 'reph'): 'train_reph_S2',
         ('val', 'src'): 'val_src', ('val', 'reph'): 'val_reph'}

def open_corpus(tar):
    """The extracted corpus: its folder, meta.json and rephrase.jsonl;
    extracted afresh whenever the archive's sha1 changed."""
    root, stamp = pathlib.Path(tar).with_suffix(''), None
    with open(tar, 'rb') as f:
        sha1 = hashlib.file_digest(f, 'sha1').hexdigest()
    if (root / '.extracted').exists():
        stamp = (root / '.extracted').read_text()
    if stamp != sha1:  # never extracted, or another archive at this path
        shutil.rmtree(root, ignore_errors=True)
        root.mkdir()
        d2l.extract(str(tar), str(root))
        (root / '.extracted').write_text(sha1)
    with open(root / 'meta.json') as f:
        meta = json.load(f)
    with open(root / 'rephrase.jsonl', encoding='utf-8') as f:
        rows = pd.DataFrame([json.loads(line) for line in f])
    return root, meta, rows

def chunk_tokens(texts):
    """The token file of chunks: each chunk's ids, then the EOS."""
    return np.array([t for ids in d2l._doc_token_ids(TOK, texts)
                     for t in ids + [EOS]], dtype=np.uint16)

def corpus_report(root, meta, rows):
    """Checks and summaries of a rephrased corpus (asserts its files)."""
    kept = rows[rows.kept]
    for k, v in GEN_ID.items():  # made by this notebook's generation
        assert (rows[k] == v).all(), f'the corpus has another {k}'
    assert not rows.out_text.str.contains('<think>|</think>').any()
    assert (rows['drop'] == drop_reason(rows)).all()  # the length rules
    assert (rows.kept == (rows['drop'] == '')).all()
    assert (kept.out_text != '').all()
    table = []
    for (split, kind), name in NAMES.items():
        P = d2l.load_pool(root, name)
        ids = np.asarray(P.ids)
        if kind == 'src':  # the chunks of this notebook's pools, exactly
            want = np.array([t for c in SPLITS[split] for t in c['ids']
                             + [EOS]], dtype=np.uint16)
        else:  # the kept rewrites, tokenized as text
            want = chunk_tokens(kept[kept.split == split].out_text.tolist())
        assert np.array_equal(ids, want), name
        assert int((ids < 32).sum()) == int((ids == EOS).sum()) == P.meta[
            'n_docs']  # no special id inside a chunk
        table.append(dict(file=name, chunks=P.meta['n_docs'],
                          tokens=P.meta['n_tokens'],
                          bytes=P.meta['n_bytes_nfc'],
                          bytes_per_token=round(P.meta['n_bytes_nfc']
                                                / P.meta['n_tokens'], 2)))
    print(pd.DataFrame(table).to_string(index=False))
    for split in SPLITS:
        src, reph = (meta[f'{NAMES[split, k]}.bin']['n_tokens']
                     for k in ('src', 'reph'))
        say(f'{split}: rewrites / sources = {reph / src:.3f} in tokens')
    say(f'kept and dropped of {len(rows):,} chunks (length: out of '
        f'tokens; len_ratio: outside {LEN_RATIO}):')
    print(pd.crosstab(rows['split'], rows['drop'].replace('', 'kept'))
          .reindex(list(SPLITS)).to_string())
    fl = flags(kept)
    print(pd.DataFrame([dict(
        split=s, kept=len(g), copy_rate=g.copy_rate.mean(),
        all_numbers=(g.num_fidelity == 1).mean(),
        len_ratio_median=g.len_ratio.median(), **{
            f'flag_{k}': fl.loc[g.index, k].mean() for k in fl})
        for s, g in kept.groupby('split', sort=False)]).round(3).to_string(
            index=False))
    br = d2l.best_br(128, 0.8)
    assert br == (9, 13)
    dup = {}
    for kind, texts in (('sources', kept.src_text), ('rewrites',
                                                     kept.out_text)):
        sh = [d2l.shingles(t, 5) for t in texts]
        sigs = [d2l.minhash_signature(s) for s in sh]
        pairs, _ = d2l.lsh_candidates(sigs, *br)
        near = [(i, j) for i, j in pairs
                if d2l.jaccard_exact(sh[i], sh[j]) >= 0.8]
        dup[kind] = (len({i for p in near for i in p}) / len(texts),
                     len(near))
    say('near-duplicates (MinHash at (b, r) = (9, 13), verified Jaccard '
        '>= 0.8): ' + '; '.join(f'{k} {r:.2%} of chunks ({n} pairs)'
                                for k, (r, n) in dup.items()))
    index = d2l.NgramIndex(13)
    for it in d2l.benchmark_items():
        index.add(it['text'], it['benchmark'])
    hits = {k: [index.query(t) for t in texts] for k, texts in (
        ('sources', kept.src_text), ('rewrites', kept.out_text))}
    new = [h for h, s in zip(hits['rewrites'], hits['sources'])
           if h and not s]
    say('13-gram hits on GSM8K, ARC-Challenge, MMLU: ' + ', '.join(
      f'{k} {sum(map(bool, v))} chunks' for k, v in hits.items())
        + f'; rewrites with a hit their source lacks: {len(new)} '
        f'{collections.Counter(b for h in new for b, _ in h)}')
    return dict(dup=dup, hits={k: sum(map(bool, v))
                               for k, v in hits.items()})

CORPUS = None  # (folder, meta, rows) of the rephrased corpus
if TAR_KEY in d2l.DATA_HUB:
    CORPUS = open_corpus(d2l.download_keyed(TAR_KEY))
    REPORT = corpus_report(*CORPUS)
    say(ATTRIBUTION)
else:
    say(f'{TAR_KEY} is not registered yet: the regeneration below writes '
        'it')
```

在 14,305 个块中，留下了 13,809 条改写：77 条词元用尽，419 条落在长度范围之外。按字符计，中位改写与其来源一样长，然而改写所用词元大约少 9%。改写的一个词元大约覆盖 4.8 字节，来源则是 4.5，这是更平实、更常见的词的迹象，分词器（tokenizer）把它们编码成更大的片段。大约 70% 留下的改写保留了每一个数字，三个划分都一样，大约四分之一的复制率高于 0.8。

生成器并不在块与块之间重复自己。有两对来源是近重复，而没有一对改写是：在温度 0.7、每次来源不同的情况下，改写保持得与其来源一样互异。开篇的重复来自同一条提示的九个样本，而不是许多提示各一个样本。有一个来源块命中一条基准 13 元语法，而没有任何改写命中，因此生成器没有给这份语料添加污染。这一点必须对每一份语料检查，而不能假定。

语料是通过把 `D2L_RERUN` 设为 `reph-s1`、`reph-s2` 与 `reph-val` 生成的，在一块 RTX 4090 上批量大小为 96：每个训练划分大约二十分钟，验证大约六分钟。S1 持有该池前若干文档的块，直到 $2^{21}$ 个词元，S2 持有接下来的 $2^{21}$ 个，验证块来自该池的验证文档。每一部分写出自己的行，最后一部分把词元文件、行与数据集卡片组装成一个归档（archive）。

```{.python .input #synthetic-data-regen-rephrase}
%%tab pytorch
PARTS = {'reph-s1': 'S1', 'reph-s2': 'S2', 'reph-val': 'val'}
for name in (n for n in PARTS if n in RERUN):
    split = PARTS[name]
    texts, t0 = [TOK.decode(c['ids']) for c in SPLITS[split]], time.time()
    got = d2l.rephrase_docs(texts, 'wiki', model=GEN_MODEL,
                            batch=REGEN_BATCH, max_new_tokens=REGEN_TOKENS,
                            progress=60, **SAMPLING)
    secs = time.time() - t0
    part = sorted(list(got) + got.dropped, key=lambda r: r['index'])
    recs = [dict(chunk_id=SPLITS[split][r['index']]['chunk_id'], split=split,
                 src_doc_id=SPLITS[split][r['index']]['doc_id'],
                 n_src=len(SPLITS[split][r['index']]['ids']),
                 n_out=r['n_out'], finish=r['finish'], src_text=r['src'],
                 out_text=r['out'], **d2l.synth_metrics(r['src'], r['out']),
                 **GEN_ID) for r in part]
    for rec, why in zip(recs, drop_reason(pd.DataFrame(recs))):
        rec.update(drop=str(why), kept=str(why) == '')

    def write_part(path, recs=recs):
        with gzip.GzipFile(path, 'wb', mtime=0) as f:
            f.write(''.join(json.dumps(r, sort_keys=True, ensure_ascii=False)
                            + '\n' for r in recs).encode('utf-8'))

    d2l.lm_save_rerun(ARTIFACTS[name][1], write_part)
    say(f'{name}: {len(texts):,} chunks in {secs / 60:.1f} min, '
        f'{sum(r["n_out"] for r in part) / secs:,.0f} new tokens/s, '
        f'{len(got.dropped)} dropped; {d2l.lm_peak()}')
del GEN_MODEL
d2l.lm_free()

def read_part(name):
    with gzip.open(os.path.join(RERUN_DIR, ARTIFACTS[name][1]), 'rt',
                   encoding='utf-8') as f:
        return [json.loads(line) for line in f]

def write_tar(path):
    """The archive: six token files, meta.json, rephrase.jsonl, README.md;
    byte-identical for identical contents."""
    rows = [r for name in PARTS for r in read_part(name)]
    for r in rows:  # all three parts come from this generation
        assert all(r[k] == v for k, v in GEN_ID.items()), r['chunk_id']
    members, meta = {}, {}
    for (split, kind), name in NAMES.items():
        part = [r for r in rows if r['split'] == split]
        assert len(part) == len(SPLITS[split]), (split, len(part))
        if kind == 'src':
            for r, c in zip(part, SPLITS[split]):
                assert r['chunk_id'] == c['chunk_id']
            ids = np.array([t for c in SPLITS[split] for t in c['ids']
                            + [EOS]], dtype=np.uint16)
            texts = [r['src_text'] for r in part]
        else:
            texts = [r['out_text'] for r in part if r['kept']]
            ids = chunk_tokens(texts)
        data = ids.astype('<u2').tobytes()
        members[f'{name}.bin'] = data
        meta[f'{name}.bin'] = dict(
            split=split, kind=kind, n_tokens=len(ids), n_docs=len(texts),
            n_bytes_nfc=sum(len(t.encode('utf-8')) for t in texts),
            dtype='uint16', eos_id=EOS, vocab_size=len(TOK),
            tokenizer_sha256=d2l.R2_TOKENIZER_SHA256,
            sha256=hashlib.sha256(data).hexdigest(),
            source=WEB.meta['source'], revision=WEB.meta['revision'],
            license='odc-by', generator=None if kind == 'src' else
            f'{REPHRASER}@{d2l.HF_REVISIONS[REPHRASER]}')
    members['meta.json'] = json.dumps(meta, indent=1, sort_keys=True).encode()
    members['rephrase.jsonl'] = ''.join(
        json.dumps(r, sort_keys=True, ensure_ascii=False) + '\n'
        for r in rows).encode('utf-8')
    members['README.md'] = (
        f'# {TAR_KEY}\n\nFineWeb-Edu chunks (HuggingFaceFW/fineweb-edu, '
        f'sample-10BT @ {WEB.meta["revision"][:12]}, ODC-By 1.0) and their '
        f'wiki-style rewrites by {REPHRASER} @ '
        f'{d2l.HF_REVISIONS[REPHRASER][:12]} (Apache-2.0), generated for '
        'Dive into Deep Learning, sec_lm_synthetic_data. Rewrites are '
        'synthetic text; their rights follow the source and the '
        'generator. As the FineWeb-Edu card states, the use of the source '
        "is also subject to Common Crawl's Terms of Use "
        '(https://commoncrawl.org/terms-of-use). Rewrites that ran out of '
        f'tokens or whose length ratio is outside {LEN_RATIO} are kept in '
        'rephrase.jsonl (kept: false, drop: the reason) and left out of '
        'the token files.\n').encode()
    with tarfile.open(path, 'w', format=tarfile.USTAR_FORMAT) as t:
        for name, data in sorted(members.items()):
            info = tarfile.TarInfo(name)
            info.size, info.mtime, info.mode = len(data), 0, 0o644
            t.addfile(info, io.BytesIO(data))

TAR_BUILT = bool(RERUN & set(PARTS)) and all(os.path.exists(os.path.join(
    RERUN_DIR, ARTIFACTS[n][1])) for n in PARTS)
if TAR_BUILT:
    tar = d2l.lm_save_rerun(TAR_FILE, write_tar)
    CORPUS = open_corpus(tar)
    REPORT = corpus_report(*CORPUS)
elif RERUN & set(PARTS):
    say('the archive is assembled once all three parts are written')
```

数字保真度抓住丢失的数字，此外什么也不抓。一次改写可以保留每一个数位，却仍然改掉一个名称，或加上一条其来源从未作出的主张，而没有任何字符串检查能看见这一点。第二个模型可以，但有代价。我们的评判模型是 Qwen3.8-27B，也就是在 :numref:`sec_lm_quality_filtering` 中给文档打标签的那个模型，以 4 比特构建、由 vLLM 服务，每块 GPU 一个服务器。它比改写器大得多，并且是另一个模型，因此它并不给自己的写作打分；不过它属于同一家族，这一点值得记住。对 S1 的六十对，它阅读来源与改写，并回答一个问题：改写是否陈述了一条来源并不支持的主张？回答是一行 JSON，其中还引用第一条这样的主张，以便读者能够核验每一个结论（verdict）。

评判模型在回答之前先思考，我们也让它这样做。它的回复是贪心（greedy）的，限制在 16,384 的上下文（context）内最多 12,000 个新词元，并且没有单独的思考预算。结论已经登记；把 `D2L_RERUN` 设为 `reph-judge` 会重新生成它们，每块 GPU 一个评判服务器。

```{.python .input #synthetic-data-judge}
%%tab pytorch
SYNTH_JUDGE_V2 = (
    'Below are a source text and a rewrite of it.\n\nSource:\n{src}\n\n'
    'Rewrite:\n{out}\n\nDoes the rewrite state any claim (a fact, name, '
    'number, date or relation) that the source does not support? Answer '
    'with one line of JSON and nothing else: {{"answer": "Yes" or "No", '
    '"claim": "<the first unsupported claim, quoted from the rewrite, or '
    'empty>"}}')
JUDGE_SHA = hashlib.sha256(SYNTH_JUDGE_V2.encode()).hexdigest()
JUDGE_PROTOCOL = dict(thinking=True, temperature=0, seed=0,
                      max_tokens=JUDGE_MAX_TOKENS, thinking_budget=None,
                      per_server=JUDGE_PER_SERVER,
                      vllm=d2l.EDU_LABELLER_LOCAL['vllm'])

def judge_pairs(rows):
    """The N_JUDGE kept (source, rewrite) pairs of S1 the judge reads."""
    s1 = rows[(rows.split == 'S1') & rows.kept].reset_index(drop=True)
    return s1.iloc[np.sort(np.random.default_rng(0).choice(
        len(s1), min(N_JUDGE, len(s1)), replace=False))]

def judge_id(pairs):
    """What verdicts on these pairs record: judge, prompt, protocol, pairs."""
    return dict(model=JUDGE, revision=PINS[JUDGE], prompt_sha256=JUDGE_SHA,
                protocol=JUDGE_PROTOCOL, chunk_ids=pairs.chunk_id.tolist(),
                pairs_sha256=d2l.docs_hash(list(zip(
                    pairs.chunk_id, pairs.src_text + '\0' + pairs.out_text))))

def judged(part, pairs):
    """Whether a judge part holds verdicts on exactly these pairs."""
    return part is not None and all(part.get(k) == v
                                    for k, v in judge_id(pairs).items())

S1_PART = os.path.join(RERUN_DIR, ARTIFACTS['reph-s1'][1])
if CORPUS is not None and (TAR_BUILT or not RERUN & set(PARTS)):
    PAIRS = judge_pairs(CORPUS[2])  # the registered or just-built corpus
elif os.path.exists(S1_PART):  # S1 regenerated, the archive not yet built
    PAIRS = judge_pairs(pd.DataFrame(read_part('reph-s1')))
else:
    PAIRS = None
JUDGE_PART = None

def judge_claims(urls, pairs):
    """The judge's answer ('Yes', 'No', or None without a verdict) and the
    claim it names for each (source, rewrite) pair: chat completions with
    thinking on, greedy, at most JUDGE_MAX_TOKENS new tokens and no
    thinking budget. Server k judges pairs k, k + len(urls), ... one at a
    time, so a pair's reply does not depend on the others'."""
    def one(i, url):
        src, out = pairs[i]
        d = d2l._vllm_post(url, '/chat/completions', dict(
            model=JUDGE, temperature=0, seed=0, max_tokens=JUDGE_MAX_TOKENS,
            messages=[{'role': 'user', 'content': SYNTH_JUDGE_V2.format(
                src=src, out=out)}],
            chat_template_kwargs={'enable_thinking': True}), timeout=3600.0)
        c = d['choices'][0]
        text = (c['message'].get('content') or '').split('</think>')[-1]
        try:
            v = json.loads(re.findall(r'\{[^{}]*\}', text)[-1])
            assert v['answer'] in ('Yes', 'No')
        except (IndexError, ValueError, KeyError, TypeError, AssertionError):
            v = dict(answer=None, claim=text[-300:])
        return dict(answer=v['answer'], claim=str(v.get('claim') or ''),
                    finish=c['finish_reason'],
                    tokens=d['usage']['completion_tokens'])

    def serve(k):
        return [(i, one(i, urls[k])) for i in range(k, len(pairs),
                                                    len(urls))]

    with concurrent.futures.ThreadPoolExecutor(len(urls)) as ex:
        got = dict(r for rs in ex.map(serve, range(len(urls))) for r in rs)
    return pd.DataFrame([got[i] for i in range(len(pairs))])

if 'reph-judge' in RERUN:
    assert PAIRS is not None, 'the judge reads the S1 rewrites: reph-s1 first'
    servers, t0 = d2l.edu_label_servers(), time.time()
    try:  # one judge server per GPU of this run
        with concurrent.futures.ThreadPoolExecutor(len(servers)) as ex:
            urls = list(ex.map(lambda s: s.start(), servers))
        say(f'{len(urls)} judge servers ready in {time.time() - t0:.0f} s')
        t0 = time.time()
        got = judge_claims(urls, list(zip(PAIRS.src_text, PAIRS.out_text)))
    finally:
        for s in servers:
            s.stop()
    say(f'judged {len(PAIRS)} pairs in {time.time() - t0:.0f} s; reply '
        f'tokens median {got.tokens.median():.0f}, largest '
        f'{got.tokens.max()}; cut off {(got.finish == "length").sum()}, '
        f'without a verdict {got.answer.isna().sum()}')
    JUDGE_PART = dict(**judge_id(PAIRS), **{  # None for a missing answer
        k: json.loads(got[k].to_json(orient='values')) for k in (
            'answer', 'claim', 'finish', 'tokens')})
    d2l.lm_save_rerun(ARTIFACTS['reph-judge'][1],
                      lambda p: write_json(p, JUDGE_PART))
elif PAIRS is not None:  # a regeneration prefers its own newer file
    found = [('registered results', RESULTS and RESULTS['judge'])]
    path = os.path.join(RERUN_DIR, ARTIFACTS['reph-judge'][1])
    if os.path.exists(path):
        with open(path) as f:
            found.insert(len(found) if not RERUN else 0,
                         ('rerun file', json.load(f)))
    for where, part in found:
        if judged(part, PAIRS):
            JUDGE_PART = part
            break
        if part is not None:
            say(f'the verdicts of the {where} judged other pairs: ignored')
    assert RERUN or RESULTS is None or JUDGE_PART is RESULTS['judge'], (
        'the registered verdicts do not belong to the registered corpus')
if JUDGE_PART is None:
    say(f'judge verdicts: registered with {RES_KEY} (pending)')
else:
    V = PAIRS.assign(answer=JUDGE_PART['answer'], claim=JUDGE_PART['claim'],
                     tokens=JUDGE_PART['tokens']).reset_index(drop=True)
    ok = V.answer.notna().to_numpy()  # the judge gave a verdict
    assert ok.sum() >= len(V) // 2, 'most replies without a verdict'
    say(f'{JUDGE}, thinking, greedy, up to {JUDGE_MAX_TOKENS:,} new tokens '
        f'on {len(V)} S1 pairs: reply tokens median '
        f'{V.tokens.median():,.0f}, largest {V.tokens.max():,}; '
        f'{(~ok).sum()} replies reached the limit before a verdict and are '
        'left out')
    V = V[ok]
    says, lost = (V.answer == 'Yes').to_numpy(), (V.num_fidelity < 1
                                                  ).to_numpy()
    k, n = int(says.sum()), len(says)
    lo, hi = d2l.wilson_ci(k, n)
    say(f'the rewrite adds a claim in {k} of {n} ({k / n:.0%}, Wilson 95% '
        f'[{lo:.0%}, {hi:.0%}])')
    print(pd.crosstab(pd.Series(says, name='judge: adds a claim'),
                      pd.Series(lost, name='a number lost')).to_string())
    say(f'agreement with the number flags: {(says == lost).mean():.0%}')
    named = V[says & ~lost]
    say(f'claims the judge names where every number was kept '
        f'({len(named)} pairs; up to three):')
    for _, r in named.head(3).iterrows():
        say(f'  {r.chunk_id}:', textwrap.shorten(r.claim, 150))
```

评判模型需要那份余地。它的回复中位数大约 2,800 个词元，其中大部分是思考，因此一千个思考词元的预算会让其中大多数停在论证半途。即便在 12,000 个词元处，60 条回复中仍有 4 条在没有结论的情况下结束。它们被排除在外，比率在另外 56 条上计算。

按评判模型的阅读，改写在 56 对中的 39 对里添加了一条主张：70%，95% 区间从 57% 到 80%。许多被添加的主张很小。一条改写把 CMS Web Guide 称作 “an article”，另一条说某事 “had been known for years”。另一些并不小，例如一句关于美国支持叙利亚一场叛乱、以及另一场在巴林的句子。评判模型读得很严，并且没有人核验过它的结论，因此 70% 是一位严格读者用一条提示所报告的比率，而不是测得的错误率（error rate）。按那种阅读，一个二十亿参数的改写器，被告知不要添加任何东西，大多数时候仍会添加一点什么。

评判模型与数字检查只在一半的对上一致。在 25 对中，每一个数字都被保留，评判模型仍然发现了一条被添加的主张；在 3 对中，一个数字丢失了，评判模型却没有发现可反对之处。这些并不是矛盾。数字检查问的是丢失了什么，评判模型问的是添加了什么，而丢失的数字包括诸如 “thirty” 这样无害的改写。两种检查都不是真相。一条规模化的流水线会对每一行运行便宜的那一种，对一个样本运行昂贵的那一种，并把两个比率与数据一起公布。

## 同等预算与公平计账（Equal Budgets and Fair Accounting）
:label:`subsec_lm_synth_arms`

现在回到开篇的问题：改写文本对一个在其上训练的模型做了什么？为了公平计账（fair accounting），我们固定预算，只改变数据。每一次运行都把同一个代理模型训练 $2^{24}$ 个词元，五个实验臂（five arms）以不同方式填满那些词元：

- **A**，重复的真实文本：S1 读八遍；
- **B**，S1 及其改写，各读大约四遍，这是把 WRAP 配方用到一个固定来源上；
- **C**，单独的 S1 改写，读满整个预算（它们比 S1 短，因此几乎九遍）；
- **D**，新鲜的真实文本：该池的 $2^{24}$ 个词元读一遍，作为更多真实数据会给出什么的参照；
- **E**，S1 与另一个划分 S2 的改写，各读大约四遍：新的信息，但是以改写形式出现。

每一个池，包括 D 的池，都由块组成，每一块后面跟着一个文本结束词元，因此所有实验臂看到的文本都以同样方式切开。

在任何运行之前，:numref:`subsec_lm_mix_temperature` 的重复数据定律限制了 B 相对 A 能获得的增益。对读 $E$ 轮（epoch）的 $U$ 个唯一词元，它计数

$$
D'(U, E) = U + U R^* \bigl(1 - e^{-(E - 1)/R^*}\bigr), \qquad R^* \approx 15.4,
$$

有效词元（effective tokens）：重复在最初几轮几乎被完全计入，此后计入得越来越少。如果改写在其来源之外什么也没教，B 就值 A 对 $U$ 的八轮。如果它们与新鲜文本一样好，B 就值两个大小为 $U$ 的来源各读四遍。因此

$$
D'(U, 8) \le D'_B \le D'(2U, 4).
$$
:eqlabel:`eq_lm_synth_bounds`

下界假定变化的表面从不造成伤害。上界说，一次改写不可能好过一份同样大小的新文档，因为它并不添加事实。二者都使用 Muennighoff 及其同事在另一设定中拟合的一个常数 :cite:`Muennighoff.Rush.Barak.ea.2023`，因此它们是一条参照线，而不是一个预测。

```{.python .input #synthetic-data-bounds}
%%tab pytorch
lo, hi = float(d2l.effective_tokens(1, 8)), 2 * float(
    d2l.effective_tokens(1, 4))
assert abs(lo - 6.62) < 0.01 and abs(hi - 7.45) < 0.01
say(f"D'(U, 8) = {lo:.3f} U <= D'_B <= D'(2U, 4) = {hi:.3f} U: B can gain "
    f'at most {hi / lo - 1:.1%} effective tokens over A')
if CORPUS is not None:
    m = CORPUS[1]
    u_s, u_r = (m[f'{NAMES["S1", k]}.bin']['n_tokens'] for k in ('src',
                                                                  'reph'))
    lo_m = float(d2l.effective_tokens(u_s, TOKENS / u_s))
    hi_m = float(d2l.effective_tokens(u_s, TOKENS / 2 / u_s)
                 + d2l.effective_tokens(u_r, TOKENS / 2 / u_r))
    say(f'measured: S1 {u_s:,} tokens, its rewrites {u_r:,}; in units of '
        f"S1: D'_A = {lo_m / u_s:.2f}, the upper bound for B "
        f'{hi_m / u_s:.2f} ({hi_m / lo_m - 1:.1%})')
```

$U$ 的八轮值 $6.62\,U$，上界是 $7.45\,U$，因此 B 相对 A 最多能在有效词元上获得 12.5%；用改写的实测大小——比 S1 短 8%——裕度是 11.9%。那在损失（loss）上是多大的差别？实验臂 D 会给出一个尺度。它持有的有效词元比 A 大约多五分之一，而 B 的最佳情形略多于那一点的一半。每个实验臂三个随机种子（seed）很可能分辨不出这么大的增益，我们在训练之前而不是之后就这样说。一个来源更小、读得更勤的设计，在同等代价下给 B 留下多得多的余地，练习 :exref:`ex_lm_synth-room` 把它算出来。

### 五个实验臂（The Five Arms）
:label:`subsec_lm_synth_build`

这些实验臂成为 `train_proxy_lm` 的输入：一个池及其权重的字典。训练流按轮读取每个池的窗口（window），一个接一个，每一轮是一次新的置换（permutation）（:numref:`sec_lm_data_mixtures`），这正是该定律所假定的读法。改写改变长度，因此词元相等的实验臂在轮数上略有不同。表格为每个池打印其互异词元、每轮窗口数、所读轮数以及有效词元。

```{.python .input #synthetic-data-arms-build}
%%tab pytorch
ARM_DESC = {'A': 'real S1, repeated', 'B': 'S1 + rewrites of S1',
            'C': 'rewrites of S1 only', 'D': 'fresh real text',
            'E': 'S1 + rewrites of S2'}
ROOT = CORPUS[0]
POOL = {n: d2l.load_pool(ROOT, n) for n in (
    'train_src_S1', 'train_reph_S1', 'train_reph_S2', 'val_reph')}
S1P, R1P, R2P = (POOL[n] for n in ('train_src_S1', 'train_reph_S1',
                                   'train_reph_S2'))

def chunked(docs, n):
    """The first n tokens of the documents' chunks, each chunk followed by
    its EOS, as in S1's pool and the rewrites' pools."""
    out, total = [], 0
    for _, ids in docs:
        for c in d2l.chunk_doc(ids, TOK, CHUNK_TOKENS):
            out.append(np.array(c + [EOS], dtype=np.uint16))
            total += len(c) + 1
            if total >= n:
                return np.concatenate(out)[:n]
    raise ValueError(f'fewer than {n} tokens in the pool')

FRESH_IDS = chunked(DOCS, TOKENS + 1)  # one epoch, EOS placed as in A-C, E
assert np.array_equal(FRESH_IDS[:len(S1P.ids)], S1P.ids)  # D starts with S1
FRESH = d2l.TokenPool(FRESH_IDS, dict(WEB.meta, n_tokens=TOKENS + 1))
ARM_POOLS = {'A': {'real': S1P}, 'B': {'real': S1P, 'reph': R1P},
             'C': {'reph': R1P}, 'D': {'real': FRESH},
             'E': {'real': S1P, 'reph': R2P}}
ARM_WEIGHTS = {a: {d: 1 / len(p) for d in p} for a, p in ARM_POOLS.items()}
cfg, rows, MAX_EPOCHS = PROXY_SMALL, [], {}
for a, pools in ARM_POOLS.items():
    s = d2l._ProxyStream(pools, ARM_WEIGHTS[a], TOKENS, cfg.seq_len,
                         cfg.batch, 0, None, max_epochs=10**6)
    assert s.steps * cfg.batch * cfg.seq_len == TOKENS  # equal budgets
    MAX_EPOCHS[a] = math.ceil(max(s.epochs.values()) - 1e-9)
    assert MAX_EPOCHS[a] <= 2 * EPOCHS, f'{a}: a pool is far too short'
    for d, P in pools.items():
        n = len(P.ids)
        rows.append(dict(arm=a, arm_is=ARM_DESC[a], pool=d,
                         unique_tokens=n, windows=s.windows[s.names.index(d)],
                         epochs=s.epochs[d],
                         effective=float(d2l.effective_tokens(n, s.epochs[
                             d]))))
ARM_BUILD = pd.DataFrame(rows)
steps = TOKENS // (cfg.batch * cfg.seq_len)
say(f'{TAG} {TOKENS:,} trained tokens per arm ({steps} steps of '
    f'{cfg.batch} x {cfg.seq_len}):')
print(ARM_BUILD.round(3).to_string(index=False))
assert abs(ARM_BUILD.epochs[0] - EPOCHS) < 0.01  # A reads S1 eight times
```

所有实验臂都在 16,777,216 个词元上训练。A 恰好把 S1 读八遍，C 把更短的改写读 8.7 遍，B 与 E 在对 S1 的四遍旁边把改写读 4.4 遍。按该定律计数，B 与 E 持有大约 1550 万有效词元，A 为 1390 万。那就是 :eqref:`eq_lm_synth_bounds` 的上界，因为表格把改写当作新鲜文本来计数。

每个实验臂用三个数据顺序随机种子训练。配方是 :numref:`sec_lm_data_mixtures` 的配方，用它的峰值学习率（learning rate）与余弦调度（cosine schedule），并有两处改动。模型是 8.1M 参数的更宽代理，其中 6.3M 在其嵌入（embedding）表中。预热（warmup）持续步数的 10% 而不是 2%，因为在该节所选的学习率下，更宽的模型在只有五步预热时训练得不够稳。预热在任何实验臂被比较之前就已固定，五个实验臂共享它，练习 :exref:`ex_lm_synth-warmup` 测量它改变了什么。每次运行在两个集合上以每字节比特（bits per byte）评估：该池留出的真实文档，以及同一批文档的改写，分别在训练的四分之一、一半、四分之三以及结束时。正常构建读取已登记的运行，并把实验臂 A 的前一百万个词元重新训练作为现场核验；训练全部十五次运行（`D2L_RERUN=synth-arms`）在一块 GPU 上需要十到十五分钟。

```{.python .input #synthetic-data-arms-run}
%%tab pytorch
with open(d2l.lm_artifact('lm-mix-runs-t1-v1')) as f:
    LR = json.load(f)['lr_choice']['chosen']
CFG = PROXY_SMALL._replace(lr=LR)
EVAL_SETS = {'real': VAL, 'reph': POOL['val_reph']}
BYTE_LEN = d2l.token_byte_lengths(TOK)
CONFIG = json.loads(json.dumps(dict(
    proxy=CFG._asdict(), tokens=TOKENS, U=U, val_U=VAL_U, seeds=SEEDS,
    eval_at=EVAL_AT, log_every=LOG_EVERY, weights=ARM_WEIGHTS,
    max_epochs=MAX_EPOCHS, lr_from='lm-mix-runs-t1-v1',
    fresh='chunks of the web pool, EOS per chunk')))
CORPUS_SHA = {k: v['sha256'] for k, v in CORPUS[1].items()}

def run_arm(arm, seed, **kw):
    return d2l.train_proxy_lm(
        ARM_POOLS[arm], ARM_WEIGHTS[arm], TOKENS, CFG, seed=seed,
        eval_sets=EVAL_SETS, log_every=LOG_EVERY,
        max_epochs=MAX_EPOCHS[arm], eval_at=EVAL_AT, byte_lengths=BYTE_LEN,
        **kw)

if 'synth-arms' in RERUN:
    assert judged(JUDGE_PART, judge_pairs(CORPUS[2])), (
        'the results hold the verdicts on this corpus: reph-judge first')
    assert COSMO_ROWS is not None
    runs, t0 = [], time.time()
    for arm in ARM_POOLS:
        for seed in SEEDS:
            out = run_arm(arm, seed)
            runs.append(dict(run_id=f'{arm}-s{seed}', arm=arm, seed=seed,
                             **out))
            say(f'{arm}-s{seed}: real {out["final"]["real"]["bpb"]:.4f}, '
                f'rephrased {out["final"]["reph"]["bpb"]:.4f} bits per '
                f'byte, {out["throughput"]:,.0f} tokens/s, '
                f'{(time.time() - t0) / 60:.1f} min in all')
    res = dict(schema='d2l-synth-results/1', tier=TIER, config=CONFIG,
               corpus=CORPUS_SHA, pools=dict(web=WEB.meta['sha256'],
                                             val=VAL.meta['sha256']),
               runs=runs, judge=JUDGE_PART, cosmopedia=COSMO_ROWS,
               environment=dict(torch=torch.__version__, device=(
                   torch.cuda.get_device_name() if torch.cuda.is_available()
                   else 'cpu')))
    d2l.lm_save_rerun(ARTIFACTS['synth-arms'][1],
                      lambda p: write_json(p, res))
RES_PATH = d2l.lm_artifact(RES_KEY, ARTIFACTS['synth-arms'][1]
                           if 'synth-arms' in RERUN else None)
with open(RES_PATH) as f:
    RESULTS = json.load(f)
assert RESULTS['config'] == CONFIG, 'the runs had another configuration'
assert RESULTS['corpus'] == CORPUS_SHA and RESULTS['pools'] == dict(
    web=WEB.meta['sha256'], val=VAL.meta['sha256'])
assert judged(RESULTS['judge'], judge_pairs(CORPUS[2]))
REC = {r['run_id']: r for r in RESULTS['runs']}
assert list(REC) == [f'{a}-s{s}' for a in ARM_POOLS for s in SEEDS]
if GPU and not RERUN:
    live = run_arm('A', 0, stop_tokens=LIVE_TOKENS)
    logged = {s: l for s, _, l, _ in REC['A-s0']['log']}
    diff = max(abs(l - logged[s]) for s, _, l, _ in live['log'])
    say(TAG, f'arm A, seed 0, steps {LOG_EVERY}-{live["log"][-1][0]}: '
        f'largest difference from the registered losses {diff:.4f} nats '
        '(bf16; tolerance 0.02)')
    assert diff <= 0.02
else:
    say('live check skipped:', 'no GPU' if not GPU else
        'this run regenerates')
```

### 真实与改写验证（Real and Rephrased Validation）
:label:`subsec_lm_synth_results`

现场核验与已登记损失的匹配在 0.001 奈特（nat）以内。两个实验臂之间的差别只有在三个按随机种子配对的差值符号相同、并且它们的均值超过随机种子合并标准差（standard deviation）的两倍时才算数，该标准差从全部十五次运行、十个自由度（degrees of freedom）估计。否则我们写“在这一规模上未检测到差别”。下面的图在两个验证集上展示每个实验臂的三次运行及其均值，实验臂 A 周围有一条两个标准差的带，并在第三幅中画出 A、B 与 D 的真实验证曲线以及 A 各轮的边界。

```{.python .input #synthetic-data-arms-analysis}
%%tab pytorch
ARMS = list(ARM_POOLS)
BPB = {v: {a: np.array([REC[f'{a}-s{s}']['final'][v]['bpb'] for s in SEEDS])
           for a in ARMS} for v in EVAL_SETS}
SIGMA = {v: math.sqrt(np.mean([b[a].var(ddof=1) for a in ARMS]))
         for v, b in BPB.items()}  # pooled within-arm seed SD, 10 df

def verdict(x, y, v):
    """Seed-paired y - x on validation set v, and whether it is real."""
    d = BPB[v][y] - BPB[v][x]
    real = len(set(np.sign(d))) == 1 and abs(d.mean()) > 2 * SIGMA[v]
    return d, real

rows = []  # (x, y, validation set, claim, the sign of y - x it claims)
for x, y, v, claim, sign in (
        ('A', 'B', 'real', 'C3: B beats A', -1),
        ('C', 'B', 'real', 'C3b: B beats C', -1),
        ('B', 'E', 'real', 'C5: E beats B', -1),
        ('A', 'C', 'real', 'C4: C loses to A', 1),
        ('A', 'C', 'reph', 'C4: C wins on rewrites', -1)):
    d, real = verdict(x, y, v)
    rows.append(dict(claim=claim, difference=f'{y} - {x}', val=v,
                     diffs=np.round(d, 4).tolist(), mean=d.mean(),
                     real=real, holds=real and np.sign(d.mean()) == sign))
VERDICTS = pd.DataFrame(rows)
say(TAG, 'pooled seed SD of bits per byte: real '
    f'{SIGMA["real"]:.4f}, rephrased {SIGMA["reph"]:.4f} (10 df)')
print(VERDICTS.round(4).to_string(index=False))
for _, r in VERDICTS.iterrows():
    say(f'  {r.claim}: ' + ('holds' if r.holds else
                            'no difference detected at this scale'
                            if not r.real else 'the opposite holds'))
best = min(ARMS, key=lambda a: BPB['real'][a].mean())
say('lowest real-validation bits per byte: arm', best, '(D, fresh text, '
    'is the reference bound)' if best == 'D' else
    '(not D: a bug to look for, not a result)')
assert best == 'D' or RERUN, 'D is not best on real validation: a bug'
fig, axes = d2l.plt.subplots(1, 3, figsize=(11, 3))
for ax, v, name in zip(axes, EVAL_SETS, ('real validation',
                                         'rephrased validation')):
    m = [BPB[v][a].mean() for a in ARMS]
    d2l.plot_intervals(ARMS, {'mean': (m, m, m)}, 'arm',
                       f'{name}, bits per byte', axes=ax,
                       reference=BPB[v]['A'].mean(), marks={'seeds': (
                           '.', {'mean': (np.repeat(np.arange(len(ARMS)),
                                                    len(SEEDS)),
                                          np.concatenate([BPB[v][a] for a
                                                          in ARMS]))})})
    ax.axhspan(BPB[v]['A'].mean() - 2 * SIGMA[v],
               BPB[v]['A'].mean() + 2 * SIGMA[v], color='0.85', zorder=0)
curve = lambda a: np.mean([[e['domains']['real']['bpb'] for e in REC[
    f'{a}-s{s}']['evals']] for s in SEEDS], 0)
x = [e['tokens'] for e in REC['A-s0']['evals']]
d2l.plot(x, [curve(a) for a in 'ABD'], 'tokens',
         'real validation, bits per byte', legend=[
             f'{a}: {ARM_DESC[a]}' for a in 'ABD'], axes=axes[2])
per_step = CFG.batch * CFG.seq_len
for s in REC['A-s0']['epoch_starts']['real'][1:]:  # A's repeats begin
    axes[2].axvline(s * per_step, color='black', linestyle=':', linewidth=1)
fig.tight_layout()
ARM_TABLE = pd.DataFrame([dict(  # tokens in millions
    arm=a, unique_M=ARM_BUILD[ARM_BUILD.arm == a].unique_tokens.sum() / 1e6,
    effective_M=ARM_BUILD[ARM_BUILD.arm == a].effective.sum() / 1e6,
    real=BPB['real'][a].mean(), real_seeds=np.round(BPB['real'][a], 4)
    .tolist(), reph=BPB['reph'][a].mean(),
    reph_seeds=np.round(BPB['reph'][a], 4).tolist()) for a in ARMS])
say(TAG, 'bits per byte (mean and the three seeds; arms as above):')
print(ARM_TABLE.round(4).to_string(index=False))
```

随机种子彼此吻合得很紧，在两个集合上都大约到每字节比特 0.007，因此高于 0.014 的差别能够分辨。先读第一幅。在 T1 规模（8.1M 参数的代理，$2^{24}$ 个词元），新鲜文本最好，正如它必须如此：实验臂 D 比 A 低大约 0.03。实验臂 B 根本不比 A 低。均值差是 0.002，并且随机种子对其符号意见不一：在这一规模上未检测到差别。同一批块的改写没有添加任何可测量的东西。一个零结果（null result）正是该界使之成为可能的，但即便是它的最佳情形——略多于 D 的增益的一半——也会接近三个随机种子所能分辨的边缘，而我们并没有看到它。

仅用改写则是另一回事。在 T1 规模（8.1M 参数的代理，$2^{24}$ 个词元），实验臂 C 在真实验证上比 A 差大约每字节比特 0.07，而在改写验证上它赢大约 0.06。第二幅显示了这一反转：在改写上每个实验臂都胜过 A，那些读过改写的（B、C 与 E）胜过新鲜文本，而 C 最甚。回想 :numref:`sec_environment-and-distribution-shift`：一个在一种分布（distribution）的样本上训练、在另一种分布上测试的模型，会受到分布偏移（distribution shift）的影响。在生成器的输出上训练，把训练分布推向生成器的分布：一个读过改写器风格的模型觉得那种风格容易，而一个除此之外什么也没读过的模型在网页上更差。假如我们只在改写上评估，C 会是表中最好的实验臂。这就是 WRAP 解释的后半段在起作用：与评估匹配的风格帮助评估，无论它对其他文本做什么。

混合修复了大部分损害。在 T1 规模（8.1M 参数的代理，$2^{24}$ 个词元），B 在真实验证上比 C 好大约 0.06，每一个随机种子都如此。实验臂 E，以改写形式出现的新信息，在表中结束时低于 B，但低于的幅度小于阈值：在这一规模上未检测到差别。

改写是否表现得如 WRAP 所报告？在 WRAP 所测量的那种文本上，是的。实验臂 B 在改写验证上获得增益，那是一种不同于来源风格的文本，它在那里比 A 好大约每字节比特 0.05，多于新鲜文本。WRAP 的困惑度结果同样是在不同于其 C4 来源的文本上报告的，即 Pile 的子集，而它自己的解释——改写的风格更接近评估文本——预测了这一模式。在来源分布的留出文本上，WRAP 并未做出主张，同一批块的改写没有添加任何可测量的东西。在我们的规模上也几乎没有可获得的：该界允许 12% 更多的有效词元，而第三幅中 A 与 B 的曲线从第一次评估到最后一次都叠在一起，D 则拉开。改写是否在比 FineWeb-Edu 更嘈杂的来源上帮助更多——WRAP 解释的前半段——这次比较并不检验。能够带到任何规模的是规程（protocol）：同等词元、两个验证集、事先固定的噪声阈值，以及在运行之前算好的界。一条说合成数据有帮助的主张，应当带着这四样一起来。

## 递归训练与崩塌（Recursive Training and Collapse）
:label:`subsec_lm_synth_collapse`

到目前为止，一个在人类文本上训练的生成器，为一个同样读人类文本的模型写出数据。随着生成文本在网页上扩散，未来的爬取将包含更早模型的输出，未来的模型将从中学习。Shumailov 及其同事（2023）追问当这种递归训练（recursive training）重复发生、每个模型都在其前任的输出上训练时会发生什么，并把结果称为递归的诅咒（curse of recursion）。原始分布的稀有事件最先消失，模型收敛到比它们出发时的数据更窄的某种东西。

这一过程的最小模型是一个高斯（Gaussian）。第 0 代是真实分布 $\mathcal{N}(\mu, \sigma^2)$。拟合（fit）$t$ 从拟合 $t - 1$ 抽取 $n$ 个点，并用最大似然（maximum likelihood）估计它们的均值 $\hat\mu_t$ 与方差（variance）$\hat\sigma_t^2$。在*替换*（replace）模式下它只用那 $n$ 个点；在*累积*（accumulate）模式下它使用迄今抽出的全部点。令 $q = (n - 1)/n$，两种模式给出

$$
\begin{aligned}
\textrm{replace:}\quad & \mathbb{E}[\hat\sigma_T^2] = q^T \sigma^2, \qquad \operatorname{Var}(\hat\mu_T) = \sigma^2 (1 - q^T),\\
\textrm{accumulate:}\quad & \operatorname{Var}(\hat\mu_T) \approx \frac{\sigma^2}{n} \sum_{t=1}^{T} \frac{1}{t^2} < \frac{\pi^2}{6}\,\frac{\sigma^2}{n}.
\end{aligned}
$$
:eqlabel:`eq_lm_synth_collapse`

推导分三步。第一，$n$ 个点的最大似然方差被因子 $q$ 偏低，
$\mathbb{E}[\hat\sigma_t^2 \mid \hat\sigma_{t-1}^2] = q\, \hat\sigma_{t-1}^2$，
并且这些因子在各代上相乘。第二，均值在每一代走一步随机步，
$\hat\mu_t = \hat\mu_{t-1} + \hat\sigma_{t-1} z_t / \sqrt{n}$，其中 $z_t$
为标准正态且与过去独立，因此其方差是各步方差之和，$\sum_{t=1}^{T} q^{t-1} \sigma^2 / n = \sigma^2 (1 - q^T)$。
第三，在累积下，$n$ 个新点只占拟合 $t$ 背后 $nt$ 个点的份额 $1/t$，因此这一步缩小为
$\hat\sigma_{t-1} z_t / (t \sqrt{n})$；当 $\hat\sigma_{t-1} \approx \sigma$
时，步方差 $\sigma^2 / (n t^2)$ 有有限和。

这些公式描述两种不同的命运。在替换下，对 $n = 100$，拟合的散布每一代缩小 1%，而均值四处游荡，因此经过许多代之后，模型是围绕从原始分布随机抽出的一个点的狭窄分布。在累积下，均值停留在第一次拟合的误差之内，散布停留在真相附近。下面的模拟器（simulator）按所述方式用最大似然拟合。

```{.python .input #synthetic-data-collapse-def}
%%tab pytorch
#@save
def collapse_sim(n, generations, mode='replace', reps=1000, seed=0, mu=0.0,
                 sigma=1.0):
    """The Gaussian refit: generation 0 is N(mu, sigma^2); fit t (t >= 1)
    fits (mu, sigma^2) by maximum likelihood to the n points just sampled
    from fit t - 1 ('replace') or to all points sampled so far
    ('accumulate'). Returns, per generation 0..generations over reps
    repetitions, the mean of mu_t, its variance var_mu, the mean of
    sigma_t^2 and the Monte-Carlo standard errors se_var_mu, se_sigma2."""
    if mode not in ('replace', 'accumulate'):
        raise ValueError(f'unknown mode {mode!r}')
    rng = np.random.default_rng(seed)
    M, S = np.zeros((generations + 1, reps)), np.zeros((generations + 1,
                                                        reps))
    M[0], S[0] = mu, sigma**2
    total = np.zeros(reps), np.zeros(reps), 0  # sum, sum of squares, count
    for t in range(1, generations + 1):
        x = rng.normal(M[t - 1][:, None], np.sqrt(S[t - 1])[:, None],
                       (reps, n))
        s1, s2, k = x.sum(1), (x**2).sum(1), n
        if mode == 'accumulate':
            total = total[0] + s1, total[1] + s2, total[2] + n
            s1, s2, k = total
        M[t] = s1 / k
        S[t] = np.maximum(s2 / k - M[t]**2, 0)
    dev = M - M.mean(1, keepdims=True)
    var = (dev**2).mean(1) * reps / (reps - 1)
    m4 = (dev**4).mean(1)
    return dict(mean=M.mean(1), var_mu=var, mean_sigma2=S.mean(1),
                se_var_mu=np.sqrt(np.maximum(m4 - var**2, 0) / reps),
                se_sigma2=S.std(1, ddof=1) / math.sqrt(reps))
```

我们在 $n = 100$、20 代、1,000 次重复上核验闭式（closed form），然后转向文本。离散玩具取网页池的 200,000 个词，并在 20,000 个最频繁的词加上一个代表所有其他词的词元上拟合一个二元语法（bigram）模型。每一代从拟合模型采样一份同样大小的语料并重新拟合，或只在那份语料上（替换），或在迄今全部语料上（累积）。我们跟踪拟合模型仍能发出的词类型（type），以及原始类型中最稀有的十分之一发生了什么：有多少幸存，它们持有多少概率质量（probability mass）。

```{.python .input #synthetic-data-collapse}
%%tab pytorch
n, T, reps = 100, 20, 1000
SIM = {mode: d2l.collapse_sim(n, T, mode, reps, seed=0)
       for mode in ('replace', 'accumulate')}
q, t = (n - 1) / n, np.arange(T + 1)
r, acc = SIM['replace'], SIM['accumulate']
z_s = abs(r['mean_sigma2'][T] - q**T) / r['se_sigma2'][T]
z_m = abs(r['var_mu'][T] - (1 - q**T)) / r['se_var_mu'][T]
partial = np.r_[0, np.cumsum(1 / np.arange(1, T + 1)**2)] / n
bound = math.pi**2 / 6 / n
assert z_s < 3 and z_m < 3
assert acc['var_mu'][T] < bound + 3 * acc['se_var_mu'][T]
say(f'replace, T = {T}: E[sigma^2] {r["mean_sigma2"][T]:.4f} (closed form '
    f'q^T = {q**T:.4f}, {z_s:.1f} SE), Var(mu) {r["var_mu"][T]:.4f} '
    f'(1 - q^T = {1 - q**T:.4f}, {z_m:.1f} SE)')
say(f'accumulate, T = {T}: E[sigma^2] {acc["mean_sigma2"][T]:.4f}, '
    f'Var(mu) {acc["var_mu"][T]:.5f} (sum of 1/t^2 over n: '
    f'{partial[T]:.5f}; the bound pi^2 / (6n) = {bound:.5f})')

def corpus_words(n_words):
    words = []
    for _, ids in DOCS:
        words += d2l.shingles(TOK.decode(ids), 1)
        if len(words) >= n_words:
            return words[:n_words]

WORDS = corpus_words(200_000)
counts = collections.Counter(WORDS)
VOCAB = {w: i for i, (w, _) in enumerate(counts.most_common(20_000))}
V = len(VOCAB) + 1  # the last id is <unk>
seq0 = np.array([VOCAB.get(w, V - 1) for w in WORDS])
freq0 = np.bincount(seq0, minlength=V)[:V - 1]
TAIL = np.argsort(freq0, kind='stable')[:len(freq0) // 10]  # rarest 10%

def bigram_counts(seq):
    return sparse.csr_matrix((np.ones(len(seq) - 1), (seq[:-1], seq[1:])),
                             shape=(V, V))

def sample_bigram(C, uni, size, rng, length=200):
    """size words from the bigram counts C: chains of length words, each
    started from the unigram counts uni (also used after a dead end)."""
    C = C.tocsr()
    cum, start = np.cumsum(C.data), np.r_[0.0, np.cumsum(C.data)][C.indptr]
    rows = np.asarray(C.sum(1)).ravel()
    p_uni = uni / uni.sum()
    w = rng.choice(V, size // length, p=p_uni)
    out = [w]
    for _ in range(length - 1):
        dead = rows[w] == 0
        j = np.searchsorted(cum, start[w[~dead]] + rng.random(
            (~dead).sum()) * rows[w[~dead]], side='right')
        w = w.copy()
        w[~dead] = C.indices[j]
        w[dead] = rng.choice(V, dead.sum(), p=p_uni)
        out.append(w)
    return np.stack(out, 1).ravel()

TOY = {}
for mode in ('replace', 'accumulate'):
    rng, seq = np.random.default_rng(0), seq0
    C, uni = bigram_counts(seq0), np.bincount(seq0, minlength=V).astype(float)
    stats = []
    for g in range(11):  # the model fitted at generation g
        stats.append(dict(generation=g, types=int((uni[:-1] > 0).sum()),
                          tail_alive=(uni[TAIL] > 0).mean(),
                          tail_mass=uni[TAIL].sum() / uni.sum()))
        seq = sample_bigram(C, uni, len(seq0), rng)
        c, u = bigram_counts(seq), np.bincount(seq, minlength=V)
        C, uni = (c, u.astype(float)) if mode == 'replace' else (C + c,
                                                                 uni + u)
    TOY[mode] = pd.DataFrame(stats)
say(f'bigram toy: {len(WORDS):,} words, {V - 1:,} types plus <unk>; the '
    f'rarest 10% ({len(TAIL):,} types) hold '
    f'{np.isin(seq0, TAIL).mean():.2%} of the words. Per generation: types '
    'the model can still emit, the share of the rarest types still among '
    'them, and their probability mass:')
print(pd.concat({m: d.set_index('generation') for m, d in TOY.items()},
                axis=1).iloc[[0, 1, 2, 5, 10]].round(5).to_string())
fig, axes = d2l.plt.subplots(1, 2, figsize=(10, 3.6))
g = t[1:]  # the fitted generations (Var(mu) is 0 at generation 0)
d2l.plot(g, [r['mean_sigma2'][1:], q**g, acc['mean_sigma2'][1:],
             r['var_mu'][1:], 1 - q**g, acc['var_mu'][1:]], 'generation',
         'variance', fmts=('C0-', 'C0:', 'C1-', 'C2-', 'C2:', 'C3-'),
         yscale='log', axes=axes[0])
axes[0].axhline(bound, color='black', linestyle='--', linewidth=0.8)
axes[0].legend([r'$E[\hat\sigma^2]$, replace', '$q^t$',
                r'$E[\hat\sigma^2]$, accumulate', r'Var$(\hat\mu)$, replace',
                '$1 - q^t$', r'Var$(\hat\mu)$, accumulate',
                r'$\pi^2 / (6n)$'], loc='upper center', ncol=3, fontsize=8,
               bbox_to_anchor=(0.5, -0.22))
d2l.plot(TOY['replace'].generation, [TOY[m].types for m in TOY],
         'generation', 'word types the model emits', legend=list(TOY),
         axes=axes[1])
fig.tight_layout()
```

闭式成立。经过 20 代替换之后，平均拟合方差是 0.80，对照 $q^{20} = 0.82$，均值的方差是 0.17，对照 0.18，二者都在两个蒙特卡洛（Monte Carlo）标准误（standard error）之内。在累积下，均值的方差是 0.0157，低于界 $\pi^2/(6n) \approx 0.0164$，拟合方差停留在 0.99。

二元语法模型丢失词语。在替换下，一代之后它能发出 20,000 个类型中的 16,001 个，五代之后 10,238 个，十代之后 7,655 个；在累积下全部 20,000 个都留下。最稀有的十分之一是恰好出现一次的 2,000 个词，占 200,000 的 1%。一个只见过一次的词，在同样大小的重采样语料中平均大约出现一次，并且以大约 $e^{-1}$ 的概率完全不出现。一个未被抽到的类型得到计数零，重新拟合的模型再也发不出它。一代之后的幸存率 62%，接近 $1 - e^{-1} \approx 0.63$，十代之后这些词中还剩 17%。奇怪的是，它们的总概率并不缩小：它停留在 1% 附近，因为幸存者继承了丢失者的计数。尾巴是按类型丢失的，而不是作为下降的份额。

玩具在一个陈述清楚的规程下展示一种机制：每一代只从前一个模型的输出学习，没有新鲜数据，也没有过滤器。真实流水线保留真实数据，正如累积所做的那样，并且它们过滤自己生成的东西。Gerstgrasser 及其同事（2024）对线性模型证明，累积数据使测试误差无论经过多少代都保持有界，并在语言模型实验中发现同样的事。因此模型崩塌（model collapse）不是对该领域的预报。它是对一种做法的预报：一次又一次用生成数据替换真实数据，而这是谁也不该遵循的。

## 许可与披露（Licences and Disclosure）
:label:`subsec_lm_synth_rights`

谁可以在生成文本上训练？这个问题有两半。一次改写并不甩掉其来源的许可（licence）。我们对 FineWeb-Edu 的改写仍然是 ODC-By 下的 FineWeb-Edu 文本，并且如 FineWeb-Edu 卡片所说，也受 Common Crawl 使用条款约束。生成器也有它自己的条款。Qwen3.5-2B 按 Apache-2.0 发布，该许可对其输出不设条件，因此我们的语料带着来源的署名以及生成器的名字。其他许可确实设条件。例如 Llama 3 许可要求，借助 Llama 输出训练的模型在其名称开头带上 “Llama”，而 Nemotron-CC-v2 的卡片警告，在其上训练的模型可能受写出其中部分内容的 Qwen 与 DeepSeek 模型的条款约束。托管模型还加上第二份文件。如 :numref:`sec_lm_api` 所发现的，权重的许可可以允许在输出上训练，而运行它们的服务的条款却禁止这样做，因此在一个 API 模型写出哪怕一条训练例子之前，二者都要阅读。这些陈述描述许可，并不是法律意见；模型输出的法律地位在若干司法管辖区尚未确定。

实际规则是记录日后回答该问题所需的一切，以便披露（disclosure）。清单阶段 `rephrase` 持有生成器及其修订、提示的哈希、采样设置与随机种子、每个划分的文档与块、旗标与丢掉及其理由，以及输入与输出文本的哈希。数据集卡片用一行陈述合成份额。

```{.python .input #synthetic-data-manifest}
%%tab pytorch
_, meta, rows = CORPUS
MAN = d2l.CorpusManifest(TAR_KEY)
read = {c['doc_id'] for v in SPLITS.values() for c in v}  # source documents
MAN.add_source('fineweb-edu', 'hf://datasets/HuggingFaceFW/fineweb-edu/'
               'sample/10BT', revision=WEB.meta['revision'],
               license='odc-by', n_docs=len(read),
               bytes=sum(meta[f'{NAMES[s, "src"]}.bin']['n_bytes_nfc']
                         for s in SPLITS))
kept = rows[rows.kept]
fl = flags(kept)
gen = json.loads(rows[list(GEN_ID)].iloc[0].to_json())  # as recorded
assert all((rows[k] == v).all() for k, v in gen.items())  # one generation
MAN.add_stage(
    'rephrase', dict(generator=f'{gen["model_id"]}@{gen["model_revision"]}',
                     **{k: gen[k] for k in GEN_ID if k not in (
                         'model_id', 'model_revision')},
                     splits={s: dict(documents=N_DOCS[s],
                                     chunks=len(SPLITS[s])) for s in SPLITS},
                     flags={k: int(fl[k].sum()) for k in fl},
                     flag_thresholds=FLAGS, drop_len_ratio=LEN_RATIO,
                     order='length'),
    n_in=len(rows), n_out=len(kept),
    drops={k: int((rows['drop'] == k).sum()) for k in ('length',
                                                        'len_ratio')},
    in_hash=d2l.docs_hash(list(zip(rows.chunk_id, rows.src_text))),
    out_hash=d2l.docs_hash(list(zip(kept.chunk_id, kept.out_text))),
    impl='d2l.rephrase_docs', tokens_out=sum(
        meta[f'{NAMES[s, "reph"]}.bin']['n_tokens'] for s in SPLITS))
print(json.dumps(MAN.stages[-1], indent=1, sort_keys=True))
synth = sum(m['n_tokens'] for m in meta.values() if m['kind'] == 'reph')
share = synth / sum(m['n_tokens'] for m in meta.values())
print(MAN.to_card())  # a Markdown table: printed unwrapped
say(f'Contains synthetic text: {share:.0%} of its tokens were written by '
  f'{REPHRASER} from the FineWeb-Edu sources above.')
```

归档的词元中，48% 由模型写出，即三个划分的改写与其来源并列。卡片带着那个数字，好让任何在该数据上训练的人知道它。同样的检查在 :numref:`sec_lm_instruction_data` 中再次出现，那里一个模型为后训练写出指令与回答，生成文本成为主要原料而不是补充。对预训练，在我们的规模上仍有一个问题未决：一个更强的改写器，或一种添加结构而不是润色的风格，能否把实验臂 B 在真实文本上的零结果变成增益。

## 小结

语言模型可以改写已有文档，或从种子写出新文档，而这两类文本现在都以整份爬取的规模进入预训练。改写必须被检查。便宜的字符串度量抓住丢失的数字与近副本。一个严格的评判模型找出它们漏掉的被添加主张，按它的读法，一个二十亿参数模型的改写中大约 70% 添加了一条。两种检查看到不同的失败：丢失与添加。在一个温度下，把提示按格式与受众条件化，把互异 4 元语法从大约 0.76 提高到 0.995。在 T1 规模（8.1M 参数的代理，$2^{24}$ 个词元），与其自身来源混合的改写在真实文本上没有改变任何可测量的东西，落在重复数据定律所允许的 12% 之内，并在改写文本上有帮助。仅用改写使模型在改写上更好、在真实文本上更差，因此一条关于合成数据的主张需要两个验证集。每一代只在前一个模型的输出上训练会丢失方差与稀有词，而累积真实数据能防止这一点。生成文本的权利既跟随其来源，也跟随其生成器。

## 练习

1. **两条被打旗标的改写。** 一条改写的复制率为 0.95、数字保真度为 1.0；另一条的复制率为 0.05、数字保真度为 0.5。
    1. 其中任何一条是好的训练数据吗？在决定之前你会检查什么？
    1. 写出开篇那个块的一次改写，使其复制率低于 0.3、数字保真度为 1.0，却仍然是错的。本节的哪一项检查会抓住它？
   :exlabel:`ex_lm_synth-flags`

1. [code] **语料信守其承诺。** 只用已登记的归档，检查没有任何改写含有思考标记，每一行其 `finish` 为 `length` 或其长度比落在 $[0.5, 1.5]$ 之外的都被标为丢掉并且不出现在词元文件中，以及词元文件解码为留下的文本。这些性质中，哪一项会最先被聊天模板的一次改动破坏？
   :exlabel:`ex_lm_synth-corpus`

1. **改写预算。** 一个 $N_g$ 参数的生成器把一个 $L$ 个词元的块改写成大约 $L$ 个词元，一个 $N_s$ 参数的学生在该改写上训练。
    1. 计数生成的前向浮点运算次数（FLOPs）（提示的预填充（prefill）与回复的解码（decode），每个词元大约各 $2N_g$），以及对改写一遍的训练浮点运算次数（每个词元大约 $6N_s$）。在哪个比率 $N_g / N_s$ 下两种代价相等？
    1. 对本节（Qwen3.5-2B，其语言模型中大约 19 亿参数，以及 8.1M 参数的代理）以及一个为 80 亿参数、训练若干轮的学生写数据的 17 亿参数生成器，评估该比率。
    1. 解码受内存带宽限制，而不是算术（:numref:`sec_kv-cache`）。这使浮点运算次数成为生成在 GPU 时间上的代价的低估还是高估？
   :exlabel:`ex_lm_synth-budget`

1. **替换崩塌有多快。** 在替换模式下，每代 $n$ 个点：
    1. 证明 $\log \hat\sigma_t^2$ 是一步随机游走，其步长均值为负，并由此得出对每一个 $\epsilon > 0$，当 $T \to \infty$ 时 $P(\hat\sigma_T^2 < \epsilon \sigma^2) \to 1$。
    1. 对 $n = 100$，找出使 $\mathbb{E}[\hat\sigma_T^2] = \sigma^2/2$ 的代数，并把它与一次模拟中 $\hat\sigma_T^2$ 的中位数比较（扩展 `collapse_sim` 以返回它）。二者为何不同？
    1. 证明 $\operatorname{Var}(\hat\mu_T) \to \sigma^2$。极限模型是什么，它对原始分布知道多少？
   :exlabel:`ex_lm_synth-collapse-rate`

1. [code] **温度与多样性。** 在温度 0.3、0.7 与 1.0 下，以百科全书风格改写 60 个现场块。在运行之前，预测改写之间的互异 4 元语法、它们之中的近重复率以及数字保真度将如何移动。测量这三者。是否存在一个温度能提高多样性而不降低保真度，并且该增益与 :numref:`subsec_lm_synth_seeds` 的提示条件化相比如何？
   :exlabel:`ex_lm_synth-temperature`

1. [code] **遗漏。** 评判模型只问改写是否添加了一条主张。写第二条提示，询问改写是否漏掉了来源的一条事实，在同样的 60 对上运行它，并把它对照数字检查以及对照第一个结论列表。遗漏还是添加解释了更多丢失的数字？
   :exlabel:`ex_lm_synth-omissions`

1. [code] **一个更强的改写器。** 用 `Qwen/Qwen3.5-4B` 而不是 Qwen3.5-2B 改写 S1，保持提示、采样与过滤器不变。在运行之前，预测复制率、数字保真度以及实验臂 B 与 A 之间的差别是否会改变。然后测量保真度统计量，并用三个随机种子在新改写上训练实验臂 B。按本节的规则与原来的 B 比较，并说明在这里一个零结果意味着什么。
   :exlabel:`ex_lm_synth-stronger`

1. [code] **获得增益的余地。** 本节的实验臂 B 相对 A 最多能在有效词元上获得 11.9%。保持 $2^{24}$ 个词元的预算，但让 A 把一个 $U = 2^{19}$ 个词元的来源读 32 遍，让 B 把该来源及其改写各读 16 遍。
    1. 对该设计计算 :eqref:`eq_lm_synth_bounds` 的两边。B 多出多少余地？
    1. 在这一大小上用三个随机种子各运行 A、B 与 D，并在两个验证集上应用本节的规则。在运行之前，预测它将分辨哪些差别。
    1. 一个更小、读得更勤的来源也让 A 付出更多。两种设计中哪一种更好地回答开篇的问题，为什么？
   :exlabel:`ex_lm_synth-room`

1. [code] **预热与随机种子散布。** 这些实验臂在其步数的 10% 上预热；:numref:`sec_lm_data_mixtures` 的代理在 2% 上预热。在同一峰值学习率下用两种预热训练实验臂 A，各三个随机种子，并比较最终真实验证每字节比特的标准差。画出前 40 步的训练损失。差别从何而来，在每一种预热下，本节的规则能够分辨两个实验臂之间多小的差别？
   :exlabel:`ex_lm_synth-warmup`

1. [code] **新鲜数据对抗崩塌。** 扩展 `collapse_sim`，使每一代 $n$ 个点中有份额 $\phi$ 从真实分布抽出，其余从前一次拟合抽出，处于替换模式。找出使 $\mathbb{E}[\hat\sigma_T^2]$ 对所有 $T$ 都保持在 $0.9\,\sigma^2$ 以上的最小 $\phi$，先用模拟，再从期望方差的递归求出。对二元语法玩具做同样的事，并找出最稀有十分之一的类型停止消失的份额。这两个份额是否相近，它们应当相近吗？
   :exlabel:`ex_lm_synth-fresh`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §20.5]{.kicker}

合成与改写数据（Synthetic and Rephrased Data）<br>**改写 · 检查 · 从种子生成 · 同等预算 · 崩塌 · 许可**
:::
:::

::: {.slide title="一个 20 亿参数的模型几秒就能改写一页。要在一百万页上训练吗？（A 2B Model Rewrites a Page in Seconds. Train on a Million?）"}
[问题]{.kicker}

| 来源（FineWeb-Edu） | 改写（Qwen3.5-2B） |
|---|---|
| ... approximately 30 minutes before and after meals ... | ... approximately thirty minutes before and after each meal ... |
| Relief of oral pain was reported in 48 of the 50 patients. | Reports of relief of oral pain were recorded in 48 out of the 50 patients. |

- 每一条事实都保留了，然而数字保真度为 0.67：“30” 变成了 “thirty”。
- 同一条提示的九个样本：它们的 4 元语法中互异的不到一半。

::: {.d2l-note .warn}
流畅不等于忠实，许多样本也不等于许多文档。
:::
:::

::: {.slide title="学完本幻灯片你将能够（By the End of This Deck You Can）"}
[目标]{.kicker}

- 构建一条改写流水线：分块、提示、生成、过滤；
- 便宜地检查改写（复制率、数字、长度），并用评判模型检查；
- 在同等词元下比较训练数据，并事先给增益定界；
- 在高斯重新拟合中推导模型崩塌（model collapse）；
- 说出谁可以在生成文本上训练。

**贯穿示例：** FineWeb-Edu 块（S1、S2：各 $2^{21}$ 个词元），Qwen3.5-2B 作为改写器，在 $2^{24}$ 个词元上训练的 8.1M 参数代理。
:::

::: {.slide title="合成发生在混合之后、切分之前（Synthesis Comes After Mixing and Before Cutting）"}
[本节位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 步骤 | 节 |
|---|---|
| 取得文本 | 从网页爬取中抽取文档 |
| 选择文本 | 质量过滤 |
| | 去重与去污染 |
| 混合文本 | 数据混合 |
| | **合成与改写数据** |
| 切分文本 | 大规模分词器 |
:::

::: {.col .narrow}
- **此处：** 生成与改写的文档作为预训练数据。
- **跳过：** 由模型写出的后训练数据。
:::
:::
:::

::: {.slide title="改写改变形式；生成可以改变内容（A Rewrite Changes the Form; a Generation Can Change the Content）"}
[四种]{.kicker}

| 种类 | 添加 | 例子 |
|---|---|---|
| 从种子生成 | 新内容，来自生成器的记忆 | Cosmopedia、phi-1 |
| 改写一份文档 | 形式，不是事实 | WRAP、Nemotron-CC、FinePhrase |
| 示范 | 遵循指令 | 后训练集 |
| 标签 | 可供训练的信号 | 教育得分 |

::: {.d2l-note}
按生成数据在同等代价下对留出数据的效果来评判，绝不要按流畅来评判。
:::
:::

::: {.slide title="改写已经达到整份爬取的规模（Rephrasing Has Reached the Scale of Whole Crawls）"}
[改写语料]{.kicker}

| 语料 | 生成器 | 生成词元 | 许可 |
|---|---|---|---|
| Nemotron-CC-v2（改写、问答） | Mistral-NeMo-12B、Qwen3-30B-A3B | 大约 2.5T | NVIDIA Data Agreement |
| FinePhrase（FineWeb-Edu 的改写） | SmolLM2-1.7B-Instruct | 486B | ODC-By |
| Cosmopedia（从种子） | Mixtral-8x7B-Instruct | 25B | Apache-2.0 |

- WRAP：在 C4 上预训练大约快 3 倍；同等算力下困惑度低 10% 以上。
- FinePhrase：大于大约 10 亿参数的生成器并不带来额外收益。
:::

::: {.slide title="四步、两条丢掉规则、两个旗标（Four Steps, Two Drop Rules, Two Flags）"}
[流水线]{.kicker}

分块（≤ 400 个词元，在句子结束处）→ 提示 → 生成 → 过滤

| 规则 | 效果 |
|---|---|
| 回复词元用尽 | 丢掉 |
| 长度比在 $[0.5, 1.5]$ 之外 | 丢掉 |
| 复制率 > 0.8（5 元语法 Jaccard） | 打旗标，留下 |
| 丢失一个数字串 | 打旗标，留下 |

::: {.d2l-note}
提示：“Preserve every fact, name and number; add nothing.” 聊天模板关闭思考；回复中任何 `<think>` 都会使断言失败。
:::
:::

::: {.slide title="风格决定长度：对话会用尽词元（Style Sets the Length: Conversations Run Out of Tokens）"}
[现场改写，每种风格 60 个块，一次抽样运行]{.kicker}

| | 百科全书 | 问答 |
|---|---|---|
| 留下 | 59 | 34 |
| 用尽 512 个词元 | 0 | 16 |
| 长度比超出范围 | 1 | 10 |
| 每个数字都保留 | 63% | 50% |
| 平均复制率 | 0.53 | 0.47 |

现场计数在其他硬件上会移动几个。登记语料，14,305 个块：留下 13,809，大约 70% 保留每一个数字，同样字符少大约 9% 的词元。
:::

::: {.slide title="检查：这些改写中哪一条是好数据？（Check: Which of These Rewrites Is Good Data?）"}
[检查]{.kicker}

改写 1：复制率 0.95，数字保真度 1.0。<br>
改写 2：复制率 0.05，数字保真度 0.5。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 就这些数字所能说明的而言，都不是。第一条几乎是一份副本，什么也没添加；第二条不共享措辞，并且丢失了一半数字，或者只是把它们改写成了文字。旗标提出问题；阅读回答它们。
:::
:::
:::

::: {.slide title="一个严格的 270 亿参数评判模型在 70% 的改写中发现被添加的主张（A Strict 27B Judge Finds an Added Claim in 70% of Rewrites）"}
[评判模型]{.kicker}

Qwen3.8-27B（4 比特），开启思考，没有思考预算，12,000 个新词元；中位回复大约 2,800 个词元；60 条中有 56 条结论。

| | 丢失数字 | 每个数字都保留 |
|---|---|---|
| 评判模型：添加了主张 | 14 | 25 |
| 评判模型：没有添加主张 | 3 | 14 |

56 条中有 39 条添加了主张（95% 区间 57% 到 80%）；与数字检查的一致率：50%。

::: {.d2l-note}
数字检查看到丢失，评判模型看到添加。二者都运行。没有人核验过结论：70% 是一位严格读者的比率。
:::
:::

::: {.slide title="在一个温度下，格式与受众提高多样性（At One Temperature, Format and Audience Raise Diversity）"}
[从种子生成]{.kicker}

从一个种子得到九个输出，温度 0.7，各截到 70 个词：

| 提示 | 互异 4 元语法 | 平均 5 元语法 Jaccard |
|---|---|---|
| 改写，同一条提示 | 0.44 | 0.19 |
| “write about the topic” | 0.76 | 0.05 |
| 3 种格式 × 3 类受众 | 0.995 | 0.00 |

::: {.d2l-note .warn}
形式的多样性，不是真相的多样性：儿童版本把疼痛从口腔移到了胃。
:::
:::

::: {.slide title="五个实验臂以不同方式填满同样的 2²⁴ 个词元（Five Arms Fill the Same 2²⁴ Tokens Differently）"}
[同等预算]{.kicker}

| 实验臂 | 数据 | 轮 |
|---|---|---|
| A | 真实 S1 | 8 |
| B | S1 + S1 的改写 | 4 + 4.4 |
| C | S1 的改写 | 8.7 |
| D | 新鲜真实文本 | 1 |
| E | S1 + S2 的改写 | 4 + 4.4 |

每个实验臂三个数据顺序随机种子；在真实与改写验证文本上的每字节比特。
:::

::: {.slide title="重复数据定律把 B 的增益封顶在 12.5%（The Repeated-Data Law Caps B's Gain at 12.5%）"}
[运行之前定界]{.kicker}

$U$ 个互异词元读 $E$ 遍的有效词元：

$$D'(U, E) = U + U R^* \bigl(1 - e^{-(E-1)/R^*}\bigr), \quad R^* \approx 15.4$$

$$D'(U, 8) \le D'_B \le D'(2U, 4)$$

- 下界：改写什么新东西也没教。上界：改写与新鲜文本一样好。
- $6.62\,U \le D'_B \le 7.45\,U$；用实测改写大小，11.9%。
:::

::: {.slide title="检查：实验臂 B 相对 A 应当获得什么？（Check: What Should Arm B Gain over A?）"}
[检查]{.kicker}

新鲜文本（D）持有的有效词元比 A 大约多 21%，并且低大约每字节比特 0.03。随机种子噪声：$2\sigma \approx 0.014$。你对 B 预期什么？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 最多略多于 D 的增益的一半，接近三个随机种子所能分辨的边缘；零结果是可能的。测得：$+0.002$，随机种子对符号意见不一。
:::
:::
:::

::: {.slide title="仅用改写在改写上赢、在网页上输（Rewrites Alone Win on Rewrites and Lose on the Web）"}
[T1 规模的结果：8.1M 参数，2²⁴ 个词元]{.kicker}

每字节比特；先是实验臂 A，然后是每个实验臂相对 A 的差：

| 实验臂 | 真实验证 | 改写验证 |
|---|---|---|
| A 真实 S1，重复 | 1.92 | 1.80 |
| B + S1 的改写 | 0.00 | −0.05 |
| C 仅改写 | **+0.07** | **−0.06** |
| D 新鲜真实文本 | −0.03 | −0.03 |
| E + S2 的改写 | −0.01 | −0.05 |

已分辨：$2\sigma \approx 0.014$，三个随机种子同一符号。B − A 与 E − B：未检测到差别。B − C 在真实上：−0.06。
:::

::: {.slide title="在生成器的输出上训练会移动分布（Training on a Generator's Output Shifts the Distribution）"}
[解读结果]{.kicker}

- 一个读过改写器风格的模型觉得那种风格容易。
- 只在改写上评估会使 C 成为最好的实验臂。
- B 在改写文本上获得增益（−0.05），在真实文本上什么也没有；WRAP 同样是在不同于其来源的文本上测量其增益。
- 那正是 WRAP 的“风格匹配评估”所预测的模式。

::: {.d2l-note}
报告：同等词元、两个验证集、事先固定的噪声阈值、在运行之前算好的界。
:::
:::

::: {.slide title="用样本替换数据使方差按几何级数缩小（Replacing Data with Samples Shrinks the Variance Geometrically）"}
[高斯重新拟合]{.kicker}

拟合 $t$ 从拟合 $t-1$ 抽取 $n$ 个点；最大似然；$q = (n-1)/n$。

| | 替换 | 累积 |
|---|---|---|
| $\mathbb{E}[\hat\sigma_T^2]$ | $q^T\sigma^2$ | $\approx \sigma^2$ |
| $\operatorname{Var}(\hat\mu_T)$ | $\sigma^2(1 - q^T)$ | $< \frac{\pi^2}{6}\frac{\sigma^2}{n}$ |
| $n = 100$，$T = 20$，模拟 | 0.80 与 0.17 | 0.99 与 0.0157 |

::: {.d2l-note}
替换：围绕一个随机点的狭窄分布。累积：均值的步长按 $1/t$ 缩小。
:::
:::

::: {.slide title="二元语法模型按类型丢失其稀有词（A Bigram Model Loses Its Rare Words Type by Type）"}
[离散玩具：200,000 个词，20,000 个类型]{.kicker}

| 代 | 类型（替换） | 最稀有 10% 仍存活 | 它们的质量 | 类型（累积） |
|---|---|---|---|---|
| 0 | 20,000 | 100% | 1.0% | 20,000 |
| 1 | 16,001 | 62% | 1.0% | 20,000 |
| 5 | 10,238 | 27% | 1.0% | 20,000 |
| 10 | 7,655 | 17% | 1.1% | 20,000 |

::: {.d2l-note}
最稀有的词只出现一次；一个单例以大约 $e^{-1}$ 的概率错过一次重采样，计数为 0 的类型永不返回。
:::
:::

::: {.slide title="检查：多少代使方差减半？（Check: How Many Generations Halve the Variance?）"}
[检查]{.kicker}

替换模式，$n = 100$。经过多少代之后 $\mathbb{E}[\hat\sigma_T^2] = \sigma^2/2$？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** $q^T = 1/2$，因此 $T = \ln 2 / \ln(100/99) \approx 69$。每一步很慢，最终却是确定的：$\hat\sigma_T^2 \to 0$ 几乎必然。
:::
:::
:::

::: {.slide title="权利既跟随来源，也跟随生成器（Rights Follow Both the Source and the Generator）"}
[许可与披露]{.kicker}

- 来源：改写保留来源的许可（FineWeb-Edu：ODC-By，加上 Common Crawl 的条款）。
- 生成器：Qwen3.5 是 Apache-2.0；Llama 3 的许可要求借助其输出训练的模型名称中带有 “Llama”。
- 托管模型：阅读权重的许可与服务的条款。
- 记录生成器、修订、提示哈希、随机种子、丢掉；陈述合成份额（此处 48%）。

描述性说明，不是法律意见。
:::

::: {.slide title="回顾（Recap）"}
[回顾]{.kicker}

- 便宜的检查：70% 的改写保留每一个数字；“thirty” 被算作丢失。
- 一个严格的 270 亿参数评判模型：70% 的改写添加一条主张；与数字的一致率 50%。
- 一个温度下的提示条件化：互异 4 元语法 0.76 → 0.995。
- 在 T1 规模：B = A 落在噪声之内（界 12.5%）；C 在真实上差 0.07，在改写上赢 0.06。
- 替换会崩塌（$q^T$），累积保持有界；稀有词最先消失。

**下一步：** 大规模把文本切成词元。
:::
