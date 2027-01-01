# 大规模分词器（Tokenizers at Scale）
:label:`sec_lm_tokenizers`

<!-- For maintainers. Plan: docs/llm/language_models_part_plan.md, "3.6
Tokenizers at Scale"; blueprint docs/llm/blueprints/ch03_data.md, section
3.6. The reference tokenizer and the shard format (tab_lm_tok_shard_format)
are one-way doors that the next chapter reads; chapter spec part 1.6 is
normative. Rights: Belebele (CC BY-SA 4.0) is downloaded from its pinned
commit and never re-hosted; the slice and the shards are FineWeb-2 and
FineWeb-Edu text (ODC-By). Every sentence that quotes a small-LM or
extension result says that it is at T1 scale. Extension recipe: author
ruling R4 (2026-11-20); open for the author: the body-rate rule (the
largest rate at which the control stays within 1% of its start) was chosen
after the probe's grid. fig_lm_unigram_viterbi waits for its generator. -->

本部分的每一个模型都通过分词器（tokenizer）读取文本，而到目前为止我们一直
把分词器当作给定的。:numref:`sec_text-sequence` 构建了一个，即
字节级 BPE（byte-level BPE），并顺带注意到它对各语言并不平等：
GPT-2 的分词器在一个希腊语词上花费大约七个词元（token），而一个英语
词只需一个。那看起来像是旧分词器的一件趣事。它
不止于此，因为语言模型（language model）以词元计数一切。一种
对同一文本需要三倍词元的语言，训练与服务的计算（compute）也要三倍，
并且只能把三分之一的内容放进
上下文窗口（context window）。下面，十种语言中的同一批段落经过
四个已发布的分词器，而除最新的那个以外，印地语
版本的一段话需要英语版本数倍的词元。

回想那个分词器如何工作。字节级 BPE 从 256 个字节
值出发，因而任何字符串都能被编码（encode），并反复把最
频繁的相邻符号对合并（merge）成一个新符号，直到词表（vocabulary）
填满 :cite:`Sennrich.Haddow.Birch.2015,Radford.Wu.Child.ea.2019`。正则
表达式（regular expression）先把文本切成词、数字和标点，使
任何合并都不跨越这些边界，而少数特殊词元（special token）如
`<|endoftext|>` 则保留在合并之外。
:numref:`subsec_fertility-digits-glitch` 测量了这对
不同文字（script）和数字做了什么。

本节提出模型构建者必须在
第一次训练步骤之前回答的四个问题。合并是构建
词表的唯一方式吗？不是：一元语法模型（unigram model）给每个片段（piece）一个概率
并通过对它最大化来切分（segment）文本。分词器所
训练的文本对每种语言做了什么？词表应当多大？
答案是一个计算问题，并附有一段简短推导。以及，已训练
模型的词表事后能否更改？最后我们冻结
本部分其余内容所用的分词器，并写出
下一章用来训练的词元文件。分词器是语言模型的
一个组件，一旦模型在其上训练过，就不能廉价地更改，
因此这些选择值得比通常得到的更多思考。

```{.python .input #tokenizers-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #tokenizers-extras}
%%tab pytorch
import collections
import copy
import gzip
import hashlib
import itertools
import json
import os
import shutil
import tempfile
import textwrap
import time
import unicodedata
import warnings
import pandas as pd
import regex
import sentencepiece as spm
import tiktoken
import transformers
from scipy.interpolate import PchipInterpolator
from torch.utils.checkpoint import checkpoint
```

本节的大部分在 CPU 上运行。有两个实验需要 GPU：六个比较
分词器的小型语言模型，以及八次扩展已发布模型
词表的运行。一次正常构建（build）读取它们已登记（registered）的
结果，检查它们是否与本次构建的分词器、文本和
配置（configuration）相符，并重做其中的一部分。两者都很小，处于本章
所称的 T1 规模，下面的单元打印出那意味着什么。

```{.python .input #tokenizers-config}
%%tab pytorch
LANGS = ('eng_Latn', 'deu_Latn', 'rus_Cyrl', 'arb_Arab', 'hin_Deva',
         'cmn_Hani', 'jpn_Jpan', 'tha_Thai', 'swh_Latn', 'kor_Hang')
BELEBELE = {l: 'zho_Hans' if l == 'cmn_Hani' else l for l in LANGS}
V_SMALL = 16_384            # the small tokenizers' vocabulary
ALPHAS = (1.0, 0.3, 0.0)     # language weighting of tokenizer text
TOK_PROXY = d2l.ProxyCfg(num_hiddens=256, num_heads=4, num_blks=4,
                         seq_len=512, vocab_size=V_SMALL)
SEEDS, LOG_EVERY, LIVE_TOKENS = (0, 1), 4, 2**19
LM_EPOCHS = 1.0              # passes of each small LM over its 45 MB
EXT_MODEL, N_NEW = 'Qwen/Qwen3-0.6B-Base', 4_096
EXT_TRAIN = dict(embed_steps=50, embed_lr=3e-3, lr=1e-5, warmup=10,
                 steps=150, batch=8, micro_batch=4, seq_len=1024,
                 eval_at=(0, 25, 50, 100, 150), seeds=(0, 1),
                 loss_chunk=1024, final_lr_frac=0.1, curve_docs=100,
                 pool_tokens=2**22)
N_TOK_DOCS, R2_VOCAB = 80_000, 32_768  # the reference tokenizer
ARTIFACTS = {  # name: (registered key, file a regeneration writes)
    'tok-lm': ('lm-data-tok-results-v1', 'tok-lm.json'),
    'tok-extend': ('lm-data-tok-results-v1', 'tok-extend.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)
GPU = torch.cuda.is_available()
assert GPU or not RERUN, 'the regenerations train on a GPU'
assert GPU or not os.environ.get('CUDA_VISIBLE_DEVICES'), (
    'a GPU slot without CUDA: the small CPU path must not be captured')
SMALL = not GPU  # the CPU path: step-0 diagnostics on fewer texts
DEVICE = d2l.try_gpu()
N_EXT = (dict(hindi=8, passages=24, english=8, contexts=4, ctx_len=256)
         if SMALL else dict(hindi=500, passages=488, english=200,
                            contexts=200, ctx_len=1024))
RERUN_DIR = os.path.join('..', 'data', 'lm', 'rerun')

def say(*args, sep=' '):
    """print, each line wrapped to the page's 100 columns."""
    print('\n'.join(l if len(l) <= 100 else textwrap.fill(
        l, 100, subsequent_indent='    ', break_long_words=False,
        break_on_hyphens=False) for l in sep.join(map(str, args)).split('\n')))

with torch.device('meta'):
    N_PARAMS = d2l.num_params(d2l._proxy_model(TOK_PROXY))
TIER_LM = f'{N_PARAMS / 1e6:.1f}M-parameter LMs, one epoch over 45 MB'
TIER_EXT = (f'{EXT_MODEL.split("/")[1]}, {EXT_TRAIN["steps"]} steps of '
            f'{EXT_TRAIN["batch"]} x {EXT_TRAIN["seq_len"]:,} tokens')
TIER = f'at T1 scale ({TIER_LM}; {TIER_EXT})'  # registered with the runs
TIER_LM, TIER_EXT = (f'at T1 scale ({t})' for t in (TIER_LM, TIER_EXT))
say(f'small-LM comparison and extension {TIER.replace(" scale", "")}')
say(f'GPU={GPU}, SMALL={SMALL}, regenerating:',
    ', '.join(sorted(RERUN)) or 'none')
```

平行段落来自 Belebele 阅读理解（reading-comprehension）
基准（benchmark）（CC BY-SA 4.0），从钉扎的提交下载，从不
重新托管。十语言切片对九种语言是 FineWeb-2 文本，对英语是
FineWeb-Edu 文本 :cite:`Penedo.Kydlicek.BenAllal.ea.2024`，两者都是
ODC-By：每种语言约 4.5 MB 训练文本，其中十分之一留出（held out），
外加扩展实验用的 30,500 篇印地语文档。参考
分词器及其分片曾由 `tools/build_r2_shards.py` 构建一次；
本笔记本（notebook）读取并核验它们。两个 GPU 实验的结果
放在一个已登记文件 `lm-data-tok-results-v1` 里。

```{.python .input #tokenizers-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['belebele-eng_Latn'] = (  # FLORES passages, CC BY-SA 4.0
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/eng_Latn.jsonl',
    '39c6796587fef3057a50ff60ecfa3d99c65ada99')
d2l.DATA_HUB['belebele-deu_Latn'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/deu_Latn.jsonl',
    '2492011aa4718237cfaf71256150acb453184401')
d2l.DATA_HUB['belebele-rus_Cyrl'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/rus_Cyrl.jsonl',
    '9c17bbd2594ec9ea831ad887587a4a401f80c48d')
d2l.DATA_HUB['belebele-arb_Arab'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/arb_Arab.jsonl',
    'd409a6fda63a97566583558886f0414c8edd152a')
d2l.DATA_HUB['belebele-hin_Deva'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/hin_Deva.jsonl',
    'e7017e822412dd49ef24f24419bc3e2e45175285')
d2l.DATA_HUB['belebele-zho_Hans'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/zho_Hans.jsonl',
    'f7da1fed3c0c6d7e43a324bf8739231f2b346b6e')
d2l.DATA_HUB['belebele-jpn_Jpan'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/jpn_Jpan.jsonl',
    '2a3755b2eaea864e066f4414c3f64e0a53cca41a')
d2l.DATA_HUB['belebele-tha_Thai'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/tha_Thai.jsonl',
    '4aae5d586fe29db59bf12bfcbc9b75e816ca4380')
d2l.DATA_HUB['belebele-swh_Latn'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/swh_Latn.jsonl',
    '1c327092d52031a5d7dfffe5b7419e0f2f584bc8')
d2l.DATA_HUB['belebele-kor_Hang'] = (
    'https://huggingface.co/datasets/facebook/belebele/resolve/'
    '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2/data/kor_Hang.jsonl',
    '17fa36b78cef39784d497a7cf40caf678e83c955')
d2l.DATA_HUB['lm-data-fw2-slice-v1'] = (  # FineWeb-2, FineWeb-Edu: ODC-By
    d2l.LM_DATA_URL + 'lm-data-fw2-slice-v1.tar',
    '80ddb29c077df2fa73fb85f45197e32459ba4f56')
d2l.DATA_HUB['lm-r2-tokenizer-v1'] = (  # the reference tokenizer
    d2l.LM_DATA_URL + 'lm-r2-tokenizer-v1.json',
    '4e8dbe43379e205000c68cbec6798278761a38cd')
d2l.DATA_HUB['lm-fwedu-val-v1'] = (  # FineWeb-Edu validation shard: ODC-By
    d2l.LM_DATA_URL + 'lm-fwedu-val-v1.tar',
    '2675d35e9e0fb6a8e5b287c3928f5c014a8a34ab')
d2l.DATA_HUB['lm-fwedu-shards-100m-v1'] = (  # train-00000: ODC-By
    d2l.LM_DATA_URL + 'lm-fwedu-shards-100m-v1.tar',
    '66992765074d705d749c304b54f06fe5586f0c0f')
d2l.DATA_HUB['lm-fwedu-manifest-4b-v1'] = (  # 40 shards under fwedu-r2-v1/
    d2l.LM_DATA_URL + 'lm-fwedu-manifest-4b-v1.json',
    '2d97947273a7df83f494ad20bbb561bfbd2b336c')
d2l.DATA_HUB['lm-data-tok-results-v1'] = (  # small LMs and extension runs
    d2l.LM_DATA_URL + 'lm-data-tok-results-v1.json',
    'b0eb51e54b42e5273dc9b17ba416f9f998531548')

SLICE_KEY, RES_KEY = 'lm-data-fw2-slice-v1', 'lm-data-tok-results-v1'
R2_KEYS = ('lm-r2-tokenizer-v1', 'lm-fwedu-val-v1',
           'lm-fwedu-shards-100m-v1', 'lm-fwedu-manifest-4b-v1')
for name, keys in (('this section', (SLICE_KEY, RES_KEY) + R2_KEYS),
                   ('upstream', ('lm-mix-runs-t1-v1',))):
    say(f'{name}: registered', ', '.join(
        k for k in keys if k in d2l.DATA_HUB) or 'none', '| pending:',
        ', '.join(k for k in keys if k not in d2l.DATA_HUB) or 'none')

def open_tar(key):
    """The folder of a registered tar, extracted afresh whenever the
    registered sha1 differs from the one stamped at the last extraction."""
    path = d2l.download_keyed(key)
    root = os.path.join(os.path.dirname(path), 'files')
    stamp, old = os.path.join(root, '.sha1'), None
    if os.path.exists(stamp):
        with open(stamp) as f:
            old = f.read()
    if old != d2l.DATA_HUB[key][1]:
        shutil.rmtree(root, ignore_errors=True)
        os.makedirs(root)
        d2l.extract(path, root)
        with open(stamp, 'w') as f:
            f.write(d2l.DATA_HUB[key][1])
    return root

def write_json(path, obj):
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(obj, f, sort_keys=True, ensure_ascii=False)

ROOT = open_tar(SLICE_KEY)
SLICE = pd.read_parquet(os.path.join(ROOT, 'slice.parquet'))
HINDI = pd.read_parquet(os.path.join(ROOT, 'hindi.parquet'))
with open(os.path.join(ROOT, 'meta.json')) as f:
    SLICE_META = json.load(f)
TRAIN, HELD = ({l: SLICE[(SLICE.lang == l) & (SLICE.part == p)].text.tolist()
                for l in LANGS} for p in ('train', 'heldout'))
assert all(t == unicodedata.normalize('NFC', t) for t in SLICE.text)
RESULTS = None  # the registered results of both regenerations
if RES_KEY in d2l.DATA_HUB:
    with open(d2l.lm_artifact(RES_KEY), encoding='utf-8') as f:
        RESULTS = json.load(f)
assert RESULTS is not None or RERUN in (set(), set(ARTIFACTS)), (
    'the first generation makes both parts in one run (D2L_RERUN=1); a '
    'single part reads the other one from the registered results')
print(pd.DataFrame({
    'train docs': {l: len(TRAIN[l]) for l in LANGS},
    'train MB': {l: sum(len(t.encode()) for t in TRAIN[l]) / 1e6
                 for l in LANGS},
    'held-out docs': {l: len(HELD[l]) for l in LANGS}}).round(2))
print('Hindi extension documents:', HINDI.part.value_counts().to_dict())
```

:numref:`subsec_fertility-digits-glitch` 把分词器的*词元膨胀率*（fertility）
测成每个词的词元数。词作为跨语言的单位很差：泰语和
汉语在词之间不加空格，而一个德语复合词是单个
词。平行文本让我们可以不用词。Petrov 及其同事（2023）
把一种语言的*分词溢价*（tokenization premium）定义为：它在一组段落上的版本所需的词元数，
除以英语版本所需的数目。这些段落说的是同一件事，因此溢价为 2 意味着
对同一内容要两倍的计算和两倍的上下文。
`fertility_table` 还报告每词元字节数，以及那些是多字节字符的
单个字节的词元所占份额。这样一个词元意味着
分词器对该字符根本没有片段，只好把它拼写出来。

```{.python .input #tokenizers-fertility-def}
%%tab pytorch
#@save
def fertility_table(encoders, parallel, ref='eng_Latn'):
    """Per encoder and language: passages, UTF-8 bytes, tokens, bytes per
    token, tokens per passage, the share of byte-fallback tokens and the
    premium, the tokens a language needs over the tokens ref needs for
    translations of the same passages. encoders maps a name to encode(str)
    -> ids, or to (encode, fallback_ids); parallel maps a language to its
    passages, aligned across languages."""
    rows = []
    for name, enc in encoders.items():
        enc, fallback = enc if isinstance(enc, tuple) else (enc, ())
        fallback = set(fallback)
        for lang, passages in parallel.items():
            ids = [enc(p) for p in passages]
            n = sum(map(len, ids))
            n_bytes = sum(len(p.encode('utf-8')) for p in passages)
            rows.append(dict(
                encoder=name, lang=lang, passages=len(passages),
                bytes=n_bytes, tokens=n, bytes_per_token=n_bytes / n,
                tokens_per_passage=n / len(passages),
                fallback_share=sum(i in fallback for x in ids for i in x)
                / n))
    df = pd.DataFrame(rows)
    ref_tokens = df[df.lang == ref].set_index('encoder').tokens
    df['premium'] = df.tokens / df.encoder.map(ref_tokens)
    return df
```

我们比较四个已发布的分词器：GPT-2 的（2019）和 `o200k_base`
（OpenAI 2024 年的分词器），二者都经由 `tiktoken`，以及 Qwen3
与 Qwen3.5 的——本书这一部分所用的模型家族——从
钉扎的修订版加载。文本是 Belebele 在十种语言中每一种的 488 段互不相同的段落。（Belebele 把简体中文称作 `zho_Hans`；
FineWeb-2 把它称作 `cmn_Hani`。）

```{.python .input #tokenizers-opening}
%%tab pytorch
def belebele(lang):
    """The distinct passages of a Belebele language by link (a passage's
    link is the same in every language)."""
    with open(d2l.download_keyed('belebele-' + BELEBELE[lang]),
              encoding='utf-8') as f:
        return {r['link']: r['flores_passage'] for r in map(json.loads, f)}

def hf_tokenizer(model_id):
    return transformers.AutoTokenizer.from_pretrained(
        model_id, revision=d2l.HF_REVISIONS[model_id])

def encoder(tok):
    """(encode, fallback ids) of any tokenizer the section uses; special
    strings in a text stay text."""
    if hasattr(tok, 'encode_as_ids'):  # SentencePiece
        return tok.encode, d2l._fallback_ids(tok)
    return (lambda s: d2l._doc_token_ids(tok, [s])[0],
            d2l._fallback_ids(tok))

by_link = {lang: belebele(lang) for lang in LANGS}
LINKS = sorted(by_link['eng_Latn'])
assert all(sorted(p) == LINKS for p in by_link.values())
BELE = {lang: [p[k] for k in LINKS] for lang, p in by_link.items()}
RELEASED = {'GPT-2': tiktoken.get_encoding('gpt2'),
            'o200k_base': tiktoken.get_encoding('o200k_base'),
            'Qwen3': hf_tokenizer('Qwen/Qwen3-0.6B-Base'),
            'Qwen3.5': hf_tokenizer('Qwen/Qwen3.5-0.8B-Base')}
FERT = d2l.fertility_table({k: encoder(t) for k, t in RELEASED.items()},
                           BELE)
say(f'{len(LINKS)} passages per language')
say(FERT.pivot(index='lang', columns='encoder', values='premium')
    .loc[list(LANGS)].round(2))
say(FERT.pivot(index='lang', columns='encoder', values='bytes_per_token')
    .loc[list(LANGS)].round(2))
say(FERT.pivot(index='lang', columns='encoder', values='fallback_share')
    .loc[list(LANGS)].round(3))
PREM = FERT.set_index(['encoder', 'lang']).premium
# C1: English-centred tokenizers charge non-Latin scripts several times
assert min(PREM['GPT-2', l] for l in ('hin_Deva', 'tha_Thai')) > 3
assert PREM['Qwen3.5', 'hin_Deva'] < PREM['Qwen3', 'hin_Deva']
say(f"Hindi premium: Qwen3 {PREM['Qwen3', 'hin_Deva']:.1f}, "
    f"Qwen3.5 {PREM['Qwen3.5', 'hin_Deva']:.1f}")
```

GPT-2 的分词器对印地语需要英语七倍以上的词元，
对泰语需要九倍，而且它将近一半的印地语词元是孤立
字节。Qwen3 的分词器大了三倍，把泰语降到 2.6，却
让印地语停在 4.5，并且它四分之一的印地语词元仍是一个字符的
片段。Qwen3.5 的分词器再次把印地语溢价减半，降到 2.0。
注意 Qwen3.5 每个印地语词元读到的字节*更多*（6.1），多于每个
英语词元（4.8），却仍需要两倍的词元。原因在于
编码：一个天城文（Devanagari）字符在 UTF-8 中占三个字节，而一个
拉丁字母占一个，因此这些段落的印地语版本按字节计大约是英语的 2.6 倍长。每一份溢价都有一部分属于 UTF-8，
而任何分词器若不使用多字节片段，都无法去掉它。

## 一元语法模型（The Unigram Model）
:label:`subsec_lm_tok_unigram`

BPE 通过一连串决定来构建词表：合并最
频繁的一对，然后是下一个最频繁的，如此下去。编码按做出这些决定的顺序重放
它们，因此一个词的切分就是合并顺序所产生的结果。从来没有什么去比较同一个词的两种
切分并问哪一种更好。Kudo（2018）的*一元语法模型*
恰好问这个问题。它给词表的每个片段 $x$
一个概率 $p(x)$，把一次切分的片段当作
独立抽取，并偏好最可能的切分。训练
选择词表和概率，使语料（corpus）变得可能。

让我们把这一点写精确。词 $w$ 的一次切分 $\mathbf{s} = (x_1, \ldots, x_k)$
具有概率 $P(\mathbf{s}) = \prod_{m=1}^k p(x_m)$，而
该词的概率是 $P(w) = \sum_{\mathbf{s}} P(\mathbf{s})$，对它的全部切分求和。切分可以有指数多个，但它们有
简单的结构。把词的字符写在位置 $0$ 到 $n$，
并且每当子串 $w_{i:j}$ 是一个片段时，就从 $i$ 到 $j$ 画一条边。这就是该词的*词格*（lattice）。从 $0$ 到 $n$ 的每条路径都是一次
切分，其概率是沿途各边概率的乘积。对词 *sports*（写成 `▁sports`，带有
SentencePiece 的词首标记），一个已训练词表的词格
包含路径 `▁s|port|s` 和 `▁sp|ort|s` 等。

词格上所有路径的求和由动态规划（dynamic programming）计算。
前向和 $f_j$ 收集从 $0$ 到 $j$ 的每条路径的概率，
后向和 $g_i$ 收集从 $i$ 到 $n$ 的每条路径的概率：

$$
f_0 = 1, \quad f_j = \sum_{i < j} f_i\, p(w_{i:j}), \qquad
g_n = 1, \quad g_i = \sum_{j > i} p(w_{i:j})\, g_j,
$$

其中当 $w_{i:j}$ 不是片段时该项为零。于是 $P(w) = f_n$，而
$w$ 的一次切分使用从 $i$ 到 $j$ 这条边的概率
是经过它的全部路径所占的份额，$f_i\, p(w_{i:j})\, g_j / P(w)$。

训练最大化一份语料的对数似然（log-likelihood），其中词 $w$ 出现
$c_w$ 次，即 $\sum_w c_w \log P(w)$。切分是隐藏的，因此我们
使用期望最大化（expectation-maximization）。E 步计算片段 $x$ 被使用的期望次数
$N_x$，把每个词中标为 $x$ 的每条边上的边概率加起来。M 步选择新的概率，
使 $\sum_x N_x \log p(x)$ 在 $\sum_x p(x) = 1$ 的约束下最大。借助
拉格朗日乘子（Lagrange multiplier）$\lambda$，令
$\sum_x N_x \log p(x) - \lambda (\sum_x p(x) - 1)$ 的导数为零，得到
$N_x / p(x) = \lambda$，因此概率就是期望计数，
再归一化：

$$
N_x = \sum_w c_w \sum_{(i, j):\, w_{i:j} = x}
\frac{f_i\, p(w_{i:j})\, g_j}{P(w)},
\qquad
p_{\textrm{new}}(x) = \frac{N_x}{\sum_y N_y}.
$$
:eqlabel:`eq_lm_tok_em`

用话说，每个片段得到被使用的概率，并对语料本可以被切开的所有方式取平均。每一轮 EM 从不降低
似然；练习要求你证明这一点。

还有三个操作完成该模型。*维特比切分*（Viterbi segmentation）把
前向递推中的求和换成最大值，并记住哪条边胜出，
从而在与词长乘以最长片段成正比的时间内给出最可能路径；这就是 `d2l.viterbi_segment`。*剪枝*（pruning）
缩小词表，而单靠 EM 从不这样做。训练从
每个字符以及 100,000 个最频繁子串出发，运行两轮
EM，然后去掉那些去掉后损失似然最少的片段：一个片段的损失，是维特比切分使用它的频繁程度，
乘以去掉它之后其最佳切分变得不那么可能的程度。每轮保留
80%，直到达到目标大小，并保留每一个单
字符以使每个词仍可切分，这就是
`d2l.UnigramTokenizer` 的步骤。最后，因为该模型是概率的，它可以
*采样*切分：以与 $P(\mathbf{s})^{\beta}$ 成正比的概率抽取 $\mathbf{s}$，办法是在
$p(x)^{\beta}$ 上运行前向递推，然后从 $n$ 向后抽边。在 $\beta = 0$
时所有切分同等可能，而当 $\beta \to \infty$ 时样本
变成维特比路径。Kudo 在每次读到一个句子时都用一次新的
样本来训练翻译模型，使模型看到每个词的许多
切分，而不能依赖其中任何一种。他称此为
*子词正则化*（subword regularization）。（代码把 $\beta$ 称作 `alpha`，即 Kudo
给它的名字。）

<!-- Figure pending (write step CODE REQUEST): ![The segmentation lattice of one word: positions are nodes, pieces are edges labelled with their log-probabilities, and the Viterbi path is highlighted.](../img/mdl-lm-data-unigram-viterbi.svg) :label:`fig_lm_unigram_viterbi`, generated by tools/gen_mdl_lm_data_figures.py; the prose describes the lattice in words until it exists. -->

```{.python .input #tokenizers-viterbi-def}
%%tab pytorch
#@save
def _unigram_lattice(s, logp, max_len):
    """Edges (i, j, piece) of the segmentation lattice of s, by start i:
    s[i:j] is a piece of logp."""
    return [(i, j, s[i:j]) for i in range(len(s))
            for j in range(i + 1, min(len(s), i + max_len) + 1)
            if s[i:j] in logp]

#@save
def _unigram_fb(s, logp, max_len):
    """log P(s), summed over all segmentations of s, and each piece's
    posterior expected count in s (forward-backward on the lattice)."""
    n, edges = len(s), _unigram_lattice(s, logp, max_len)
    fwd, bwd = [-math.inf] * (n + 1), [-math.inf] * (n + 1)
    fwd[0] = bwd[n] = 0.0
    for i, j, x in edges:  # by start: fwd[i] is complete when read
        fwd[j] = d2l._logaddexp(fwd[j], fwd[i] + logp[x])
    for i, j, x in reversed(edges):  # by start, descending
        bwd[i] = d2l._logaddexp(bwd[i], logp[x] + bwd[j])
    counts = collections.Counter()
    for i, j, x in edges:
        counts[x] += math.exp(fwd[i] + logp[x] + bwd[j] - fwd[n])
    return fwd[n], counts

#@save
def viterbi_segment(text, logp, max_len, *, unk=None):
    """The most probable segmentation of text into pieces of logp (piece
    -> log-probability) of at most max_len characters; ties go to fewer
    pieces. With unk, a character that is no piece is a piece of
    log-probability unk (SentencePiece's rule for unknown characters)."""
    n = len(text)
    best, back = [(-math.inf, 0)] * (n + 1), [0] * (n + 1)
    best[0] = (0.0, 0)  # (log-probability, minus the number of pieces)
    for j in range(1, n + 1):
        for i in range(max(0, j - max_len), j):
            lp = logp.get(text[i:j], unk if j == i + 1 else None)
            if lp is not None and best[i][0] > -math.inf:
                cand = (best[i][0] + lp, best[i][1] - 1)
                if cand > best[j]:
                    best[j], back[j] = cand, i
    if best[n][0] == -math.inf:
        raise ValueError(f'no segmentation of {text!r}')
    out, j = [], n
    while j > 0:
        out.append(text[back[j]:j])
        j = back[j]
    return out[::-1]

#@save
def _unigram_sample(s, logp, max_len, alpha, rng):
    """A segmentation of s drawn with probability proportional to
    P(segmentation)^alpha: forward filtering, then backward sampling."""
    fwd, into = [-math.inf] * (len(s) + 1), collections.defaultdict(list)
    fwd[0] = 0.0
    for i, j, x in _unigram_lattice(s, logp, max_len):
        fwd[j] = d2l._logaddexp(fwd[j], fwd[i] + alpha * logp[x])
        into[j].append((i, x))
    out, j = [], len(s)
    while j > 0:
        w = np.array([fwd[i] + alpha * logp[x] for i, x in into[j]])
        p = np.exp(w - w.max())
        i, x = into[j][rng.choice(len(w), p=p / p.sum())]
        out.append(x)
        j = i
    return out[::-1]

#@save
class UnigramTokenizer:
    """A unigram language model over pieces (Kudo 2018), trained by EM
    with pruning: seed the vocabulary with every character and the
    seed_size most frequent substrings (scored by count times length),
    then alternate em_iters EM steps with keeping prune_frac of the pieces
    until vocab_size remain. Words are split at whitespace and marked by a
    leading U+2581, as SentencePiece marks them."""
    def __init__(self, vocab_size, seed_size=100_000, em_iters=2,
                 prune_frac=0.8, max_piece_len=12):
        self.vocab_size, self.seed_size = vocab_size, seed_size
        self.em_iters, self.prune_frac = em_iters, prune_frac
        self.max_len, self.pieces, self.history = max_piece_len, {}, []

    @staticmethod
    def _words(sentences):
        return collections.Counter('▁' + w for s in sentences
                                   for w in s.split())

    def _em_step(self, words, logp):
        """E: expected piece counts under logp; M: probabilities
        proportional to them. Returns the new log-probabilities and the
        corpus log-likelihood under the old ones."""
        counts, loglik = collections.Counter(), 0.0
        for w, c in words.items():
            logz, cw = d2l._unigram_fb(w, logp, self.max_len)
            loglik += c * logz
            for x, v in cw.items():
                counts[x] += c * v
        for x in logp:  # a character stays a piece, however rare
            if len(x) == 1 and counts[x] <= 0:
                counts[x] = 1e-6
        log_total = math.log(sum(counts.values()))
        return ({x: math.log(counts[x]) - log_total for x in logp
                 if counts[x] > 0}, loglik)

    def _prune(self, words, logp, keep):
        """The keep pieces whose removal costs the most likelihood: a
        piece's loss is its count in the Viterbi segmentations times what
        its log-probability gains over the best segmentation of its own
        string without it. Characters are always kept."""
        freq = collections.Counter()
        for w, c in words.items():
            for x in d2l.viterbi_segment(w, logp, self.max_len):
                freq[x] += c
        loss, others = {}, dict(logp)
        for x, lp in logp.items():
            if len(x) > 1:
                del others[x]
                alt = d2l.viterbi_segment(x, others, self.max_len)
                loss[x] = freq[x] * (lp - sum(others[a] for a in alt))
                others[x] = lp
        chars = [x for x in logp if len(x) == 1]
        ranked = sorted(loss, key=lambda x: (-loss[x], x))
        kept = set(chars) | set(ranked[:max(keep - len(chars), 0)])
        return {x: lp for x, lp in logp.items() if x in kept}

    def train(self, sentences):
        words = self._words(sentences)
        subs, chars = collections.Counter(), collections.Counter()
        for w, c in words.items():
            for i in range(len(w)):
                chars[w[i]] += c
                for j in range(i + 2, min(len(w), i + self.max_len) + 1):
                    subs[w[i:j]] += c
        seed = sorted(subs, key=lambda x: (-subs[x] * len(x), x))
        seed = {x: subs[x] * len(x) for x in seed[:self.seed_size]}
        seed.update(chars)
        total = sum(seed.values())
        logp = {x: math.log(v / total) for x, v in seed.items()}
        while True:
            for _ in range(self.em_iters):
                logp, loglik = self._em_step(words, logp)
                self.history.append((len(logp), loglik))
            if len(logp) <= self.vocab_size:
                break
            logp = self._prune(words, logp, max(
                self.vocab_size, int(len(logp) * self.prune_frac)))
        self.pieces = logp
        return self

    def encode(self, text):
        return [x for w in text.split() for x in d2l.viterbi_segment(
            '▁' + w, self.pieces, self.max_len)]

    def encode_sample(self, text, alpha=0.2, seed=0):
        """A segmentation drawn with probability proportional to
        P(segmentation)^alpha, word by word (subword regularization)."""
        rng = np.random.default_rng(seed)
        return [x for w in text.split() for x in d2l._unigram_sample(
            '▁' + w, self.pieces, self.max_len, alpha, rng)]
```

这一推导的每一步都可以在字母表 $\{a, b, c\}$ 上的短
字符串上用穷举（brute force）核验，那里所有切分都可以
列出。该单元把前向和与期望计数，同
枚举切分上的值相比较，把维特比与最佳
枚举切分相比较，把每一轮 EM 与前一轮相比较，并把
采样切分的频率与它们的概率相比较。

```{.python .input #tokenizers-em-checks}
%%tab pytorch
def segmentations(s, logp, max_len):
    """Every segmentation of s into pieces of logp (brute force)."""
    if not s:
        yield []
        return
    for j in range(1, min(max_len, len(s)) + 1):
        if s[:j] in logp:
            for rest in segmentations(s[j:], logp, max_len):
                yield [s[:j]] + rest

def random_pieces(rng, n=12, max_len=4):
    pieces = set('abc') | {''.join(rng.choice(list('abc'), k)) for k in
                           rng.integers(2, max_len + 1, n)}
    w = rng.random(len(pieces))
    return dict(zip(sorted(pieces), np.log(w / w.sum())))

rng, err, ties = np.random.default_rng(0), 0.0, 0
for _ in range(200):  # forward-backward and Viterbi against enumeration
    logp = random_pieces(rng)
    s = ''.join(rng.choice(list('abc'), rng.integers(1, 13)))
    segs = list(segmentations(s, logp, 4))
    lps = np.array([sum(logp[x] for x in g) for g in segs])
    logz, counts = d2l._unigram_fb(s, logp, 4)
    brute = collections.Counter()
    for g, lp in zip(segs, lps):
        for x in g:
            brute[x] += math.exp(lp - np.logaddexp.reduce(lps))
    err = max(err, abs(logz - np.logaddexp.reduce(lps)),
              *(abs(brute[x] - counts[x]) for x in set(brute) | set(counts)))
    v = d2l.viterbi_segment(s, logp, 4)
    top = [len(g) for g, lp in zip(segs, lps) if lp >= lps.max() - 1e-12]
    ties += len(top) > 1
    assert ''.join(v) == s and len(v) == min(top)
    assert sum(logp[x] for x in v) >= lps.max() - 1e-12
assert err < 1e-9
say(f'forward-backward vs enumeration: max difference {err:.1e}; '
    f'Viterbi = argmax on 200 strings ({ties} with tied maxima)')

toy = [''.join(rng.choice(list('abc'), rng.integers(3, 9)))
       for _ in range(5000)]
uni = d2l.UnigramTokenizer(vocab_size=0, max_piece_len=3)
words = collections.Counter(toy)
logp = random_pieces(np.random.default_rng(1), n=20, max_len=3)
lls = []
for _ in range(6):  # EM never lowers the corpus log-likelihood
    logp, ll = uni._em_step(words, logp)
    lls.append(ll)
assert all(b >= a - 1e-9 for a, b in zip(lls, lls[1:]))
say('EM log-likelihood:', ', '.join(f'{ll:,.1f}' for ll in lls))

s, alpha = 'abcabc', 0.2  # sampled segmentations against posteriors
logp = random_pieces(np.random.default_rng(2), n=40)
segs = [tuple(g) for g in segmentations(s, logp, 4)]
w = alpha * np.array([sum(logp[x] for x in g) for g in segs])
post = dict(zip(segs, np.exp(w - np.logaddexp.reduce(w))))
draws, rng = 10_000, np.random.default_rng(0)
freq = collections.Counter(tuple(d2l._unigram_sample(s, logp, 4, alpha, rng))
                           for _ in range(draws))
z = max(abs(freq[g] / draws - p) / math.sqrt(p * (1 - p) / draws)
        for g, p in post.items())
assert z < 3
say(f'{len(segs)} segmentations of {s!r}: sampled frequencies within '
    f'{z:.1f} standard errors of their posteriors')
```

前向–后向（forward-backward）与枚举一致到舍入误差，
对数似然在每一轮 EM 都上升，而对 `abcabc` 的七种
切分所做的 10,000 次采样落在其概率的 2.4 个标准误之内。200 个随机字符串中有四个具有两个概率相等的最佳切分；
维特比于是取片段更少的那一个。

现在来看一个真实词表。我们在切片中的 1 MB 英语上把 `UnigramTokenizer` 训练到 4,096 个片段，并在同一文本上训练 SentencePiece 的一元语法训练器——生产实现（Kudo 与 Richardson，2018）。然后我们把 SentencePiece 的片段和得分（score）装入我们的
`viterbi_segment`，并问它是否复现 SentencePiece 对 1,000 行留出文本的切分。SentencePiece 用附在随后片段上的 ▁（U+2581）标记词首，并用其 UTF-8 字节拼写没有片段的字符，即字节回退（byte fallback，`byte_fallback`）；`sp_viterbi`
模仿这两者。该单元还列出两种最佳切分接近的词，并在 $\beta = 0.2$ 时对一个句子采样五种切分。

```{.python .input #tokenizers-unigram-train}
%%tab pytorch
def first_bytes(texts, n_bytes):
    """Documents in order until n_bytes UTF-8 bytes."""
    out, b = [], 0
    for t in texts:
        if b >= n_bytes:
            break
        out.append(t)
        b += len(t.encode('utf-8'))
    return out

def lines(texts):
    return [l for t in texts for l in t.split('\n') if l.strip()]

eng_1mb = first_bytes(TRAIN['eng_Latn'], 1_000_000)
held_lines = lines(HELD['eng_Latn'])[:1000]
tic = time.time()
uni = d2l.UnigramTokenizer(4096).train(lines(eng_1mb))
t_ours = time.time() - tic
tic = time.time()
sp_uni = d2l.sp_train(eng_1mb, 'unigram', 4096)
t_sp = time.time() - tic
say(f'from scratch: {len(uni.pieces):,} pieces in {t_ours:.0f} s '
    f'({len(uni.history) // uni.em_iters} rounds); SentencePiece: '
    f'{t_sp:.1f} s')

def sp_viterbi(sp, text):
    """SentencePiece's segmentation recomputed by viterbi_segment from its
    pieces and scores: spaces become U+2581 (with the dummy prefix), a
    character that is no piece is spelled by its byte pieces."""
    logp, unk = d2l._sp_pieces_scores(sp)
    s = '▁' + text.replace(' ', '▁')
    out = []
    for x in d2l.viterbi_segment(s, logp, 16, unk=unk):
        out += ([x] if x in logp else
                [f'<0x{b:02X}>' for b in x.encode('utf-8')])
    return out

same = [sp_viterbi(sp_uni, l) == sp_uni.encode(l, out_type=str)
        for l in held_lines]
say(f'viterbi_segment reproduces SentencePiece on {sum(same)} of '
    f'{len(same)} held-out lines')
for l, ok in list(zip(held_lines, same)):
    if not ok:  # the first disagreements and their cause
        a, b = sp_viterbi(sp_uni, l), sp_uni.encode(l, out_type=str)
        k = next(i for i, (x, y) in enumerate(zip(a, b)) if x != y)
        say('  ours', a[k:k + 4], '| SentencePiece', b[k:k + 4])
assert sum(same) >= 0.99 * len(same)  # C2

logp_sp, _ = d2l._sp_pieces_scores(sp_uni)
shared = set(uni.pieces) & set(logp_sp)
say(f'vocabulary overlap: {len(shared):,} of {len(uni.pieces):,} pieces '
    f'({len(shared) / len(uni.pieces):.0%})')
two = []  # frequent words whose two best segmentations are close
for w, _ in d2l.UnigramTokenizer._words(held_lines).most_common():
    if not 7 <= len(w) <= 13:
        continue
    segs = sorted(((sum(uni.pieces[x] for x in g), g) for g in
                   segmentations(w, uni.pieces, 12)), reverse=True)[:2]
    if len(segs) == 2 and segs[0][0] - segs[1][0] < 1.0:
        two.append((w, segs))
    if len(two) == 5:
        break
for w, segs in two:
    say(w, ' | '.join(f'{" ".join(g)} ({lp:.1f})' for lp, g in segs))
sentence = held_lines[0][:80]
say('Viterbi:', ' '.join(uni.encode(sentence)))
for seed in range(5):
    say(f'sample {seed}:', ' '.join(uni.encode_sample(sentence, 0.2, seed)))
```

我们的纯 Python 训练器大约需要一分钟，而 SentencePiece 的 C++
需要一两秒，但模型是同一个：在
SentencePiece 的片段和得分上做维特比，复现了它全部 1,000 次
切分。两个训练器在四分之三的片段上一致
（4,096 个中的 3,067 个）。它们的播种与剪枝方式不同，而它们
意见不一的片段是那些命运本就接近的罕见片段。词表列出了
概率词典有、而合并表（merge table）没有的东西。对 *sports*，两条
最佳路径是 `▁s|port|s` 和 `▁sp|ort|s`，对数概率分别为 $-18.5$
和 $-19.3$ 奈特（nat），因此第一条的可能性是第二条的 $e^{0.8} \approx 2.2$ 倍。在 $\beta = 0.2$ 时该比值缩小到 $e^{0.16} \approx 1.17$，
几乎是抛硬币。这就是为什么该句子——一行留出的 FineWeb-Edu（ODC-By）——的采样切分看起来如此参差：*three* 在三次样本中保持完整，
在另外两次中散开，甚至 *Since* 也被
拼写出来一次。在这样的样本上训练的模型必须认出一个词，
无论它被怎样切开。

SentencePiece 的两个默认值会改变模型看到的文本，而两者都
没有说明这一点。它的默认归一化（normalization）`nmt_nfkc` 施加 Unicode 的
兼容性折叠（compatibility folding）：连字（ligature）变成字母，上标变成
数字，全角形式变成 ASCII。这对机器翻译（machine translation）方便，对预训练（pretraining）语料则是错的，因为其中 $x^2$ 与 x2 是
不同的东西。笔记本自己把每段文本归一化到 NFC（Unicode 正规形式 C），这
只把重音与其字母组合起来，并告诉 SentencePiece 不要动
文本。第二个默认值，字符覆盖率（character coverage）`character_coverage` 为 0.9995，把合计占训练文本 0.05% 的最罕见字符排除在词表之外；字节回退随后用字节拼写它们。

```{.python .input #tokenizers-sp-pitfalls}
%%tab pytorch
probe = ['ﬁnance', 'x² + y²', 'ＡＢＣ１２',
         'café', 'Ⅳ ①']
nfkc = spm.SentencePieceNormalizer(rule_name='nmt_nfkc')
say(pd.DataFrame({'text': probe,
                  'nmt_nfkc': [nfkc.normalize(s) for s in probe],
                  'changed': [nfkc.normalize(s) != s for s in probe]}))
jpn = first_bytes(TRAIN['jpn_Jpan'], 1_000_000)
rows = {}
for cov in (0.9995, 1.0):
    sp = d2l.sp_train(jpn, 'unigram', 4096, character_coverage=cov)
    fb = d2l._fallback_ids(sp)
    ids = [i for p in BELE['jpn_Jpan'] for i in sp.encode(p)]
    chars = {p for p in d2l._sp_pieces_scores(sp)[0] if len(p) == 1}
    rows[cov] = dict(single_characters=len(chars),
                     fallback_share=sum(i in fb for i in ids) / len(ids),
                     tokens=len(ids))
say(pd.DataFrame(rows).T.round(4).rename_axis('character_coverage'))
```

五个探测字符串中有四个在 `nmt_nfkc` 下改变；只有已经组合好的 *café*
幸存。在日语上，完全覆盖把 2,707 个单
字符保留为片段，而默认值保留 2,523 个。默认值把更多
Belebele 文本拼成字节（词元的 1.35%，对照 0.96%），却总共少用 0.8%
的词元，因为从罕见字符腾出的 184 个槽位给了
常见文本的更长片段。这就是覆盖率低于 1 的用途，并且
它是一个应当有意做出的选择。

一元语法模型与 BPE 产生同一种对象，即一份片段列表，并且二者都把一个词编码成一串片段。它们的差别在于
选择该序列的规则。BPE 按学到的顺序重放其合并。一元语法模型挑选最可能的切分，
并且可以采样其他切分。在本节其余部分，更有后果的
差别不在这两种算法之间，而在任何
分词器对不同语言所做的事情之间。

## 分词溢价（The Tokenization Premium）
:label:`subsec_lm_tok_premium`

分词器是拟合其训练文本的压缩器（compressor）。频繁字符串
变成单个片段，罕见字符串则由更小的片段拼出。因此在该文本中罕见的语言得到很少的片段和许多
词元。已发布的分词器通常在模型预训练数据的一个样本上训练，其中英语占主导，因此开篇的溢价
部分是训练文本的选择。我们可以用
:numref:`subsec_lm_mix_temperature` 的温度加权（temperature weighting）直接检验这一点：
它按与 $n_i^\alpha$ 成正比的方式，从有 $n_i$ 篇文档的来源采样：
在 $\alpha = 1$ 时与规模成正比，在 $\alpha = 0$ 时均匀。我们在十语言切片上训练
三个各有 16,384 个片段的字节级 BPE，语言按 FineWeb-2 的
文档计数以 $\alpha = 1$、$0.3$ 和 $0$ 加权。FineWeb-2 没有英语，因此给英语德语的
计数，使它在 $\alpha = 1$ 时像其他大型欧洲语言之一那样加权。（:numref:`sec_lm_data_mixtures` 改用 FineWeb 的英语计数，
大约是德语的五十倍，这在 $\alpha = 1$ 时会把
分词器文本的大约十分之九交给英语。）权重最大的
语言贡献其全部 4.5 MB 训练文本，其他语言
按比例更少。

这三个分词器，以及本节稍后的参考分词器，
用 Hugging Face 的 `tokenizers` 库构建，它从四个部分组装一个
分词器：归一化器（normalizer）（这里是 NFC）、预分词器（pre-tokenizer）（切分规则，然后是从字节到可打印符号的映射）、模型（BPE）以及
撤销字节映射的解码器（decoder）。切分规则 `R2_SPLIT_REGEX` 是
Qwen3 的。它匹配缩约词（contraction）、至多带一个前导非字母的字母串、单个数字、标点串、换行和空白（whitespace）。
`train_hf_bpe` 为任意词表大小和特殊词元列表构建这条流水线（pipeline），特殊词元取得最前面的编号。

```{.python .input #tokenizers-bpe-def}
%%tab pytorch
#@save
R2_SPLIT_REGEX = (r"""(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+"""
                  r"""|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)"""
                  r"""|\s+""")

#@save
def train_hf_bpe(texts, vocab_size, specials, regex=R2_SPLIT_REGEX,
                 min_frequency=2):
    """A byte-level BPE (Hugging Face tokenizers) trained on texts: NFC,
    the split regex, bytes as 256 base symbols, the special tokens first
    (ids 0, 1, ...), no BOS or EOS added on encode. Special-token strings
    inside a text are encoded as text (encode_special_tokens is set; the
    flag is not saved in tokenizer.json, so loaders set it again)."""
    from tokenizers import (Regex, Tokenizer, decoders, models, normalizers,
                            pre_tokenizers, trainers)
    tok = Tokenizer(models.BPE(dropout=None, byte_fallback=False,
                               unk_token=None))
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(regex), behavior='isolated', invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, trim_offsets=False,
                                 use_regex=False)])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size, min_frequency=min_frequency,
        special_tokens=list(specials), show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, trainer=trainer)
    if tok.get_vocab_size() != vocab_size:
        raise ValueError(f'trained {tok.get_vocab_size()} pieces, not '
                         f'{vocab_size}: too little text for this vocabulary')
    tok.encode_special_tokens = True
    return tok
```

```{.python .input #tokenizers-premium}
%%tab pytorch
SIZES = {l: SLICE_META['fw2_docs'][l] for l in LANGS if l != 'eng_Latn'}
SIZES = {'eng_Latn': SIZES['deu_Latn'], **SIZES}  # English: German's count
SCRIPTS = {'Latin': r'\p{Latin}', 'Cyrillic': r'\p{Cyrillic}',
           'Arabic': r'\p{Arabic}', 'Devanagari': r'\p{Devanagari}',
           'Han': r'\p{Han}', 'Kana': r'[\p{Hiragana}\p{Katakana}]',
           'Thai': r'\p{Thai}', 'Hangul': r'\p{Hangul}'}

def script_counts(tok):
    """Pieces per script: a piece counts for a script when every letter
    in it belongs to that script."""
    out = collections.Counter()
    for b in d2l._vocab_bytes(tok):
        try:
            letters = regex.findall(r'\p{L}', b.decode('utf-8'))
        except (AttributeError, UnicodeDecodeError):  # special, partial
            continue
        for name, rx in SCRIPTS.items():
            if letters and all(regex.fullmatch(rx, c) for c in letters):
                out[name] += 1
    return out

ALPHA_TOK, WEIGHTS, rows = {}, {}, {}
for a in ALPHAS:
    w = d2l.temperature_weights(SIZES, a)
    budget = {l: w[l] / max(w.values()) * sum(len(t.encode())
                                              for t in TRAIN[l])
              for l in LANGS}  # the most weighted language uses all of it
    texts = [t for l in LANGS for t in first_bytes(TRAIN[l], budget[l])]
    tic = time.time()
    ALPHA_TOK[a] = d2l.train_hf_bpe(texts, V_SMALL, ['<|endoftext|>'])
    WEIGHTS[a] = w
    rows[a] = dict(MB=sum(len(t.encode()) for t in texts) / 1e6,
                   seconds=time.time() - tic, **script_counts(ALPHA_TOK[a]))
say(pd.DataFrame(WEIGHTS).loc[list(LANGS)].round(4).rename(
    columns=lambda a: f'weight, alpha={a}'))
say(pd.DataFrame(rows).T.round(1).rename_axis('alpha'))
FERT_A = d2l.fertility_table(
    {f'alpha={a}': encoder(t) for a, t in ALPHA_TOK.items()}, BELE)
PREM_A = FERT_A.pivot(index='lang', columns='encoder',
                      values='premium').loc[list(LANGS)]
say(PREM_A.round(2))
for l in ('swh_Latn', 'hin_Deva', 'tha_Thai'):  # C3: the smallest corpora
    p = [PREM_A.loc[l, f'alpha={a}'] for a in ALPHAS]
    say(f'{l}: premium ' + ' -> '.join(f'{x:.2f}' for x in p) +
        (' (falls as alpha falls)' if p[0] > p[1] > p[2] else
         ' (not monotone in alpha)'))
```

降低 $\alpha$ 把片段移向小语言。在 $\alpha = 1$ 时
印地语得到 0.8% 的权重，分词器有 93 个天城文
片段；在 $\alpha = 0$ 时印地语得到十分之一的文本，
分词器有 574 个天城文片段，印地语的溢价从 2.42 降到
1.77。斯瓦希里语是十份语料中最小的，从 1.88 降到 1.04，
几乎是英语的代价。这些片段来自某处。词表
大小固定，因此俄语从 1.30 升到 1.42，其西里尔文（Cyrillic）
片段从 2,597 降到 1,269，汉语从 0.95 升到 0.99。加权
把固定词表在各语言之间划分，而每一次划分都偏向
某一方。

即便在 $\alpha = 0$，印地语仍保持 1.77 的溢价，部分原因
在 BPE 之前。在切分规则中，`\p{L}+` 匹配字母，但 Unicode
把天城文的元音符号和 virama 归为组合标记（combining mark），
而不是字母。因此该规则在 BPE 看到 हिन्दी（*Hindi*）之前就把它切成 ह|िन|्द|ी，
而任何合并都不能跨越这些切口。参考
分词器共用这条规则，这对下一章的英语模型无害，
对印地语模型则不然。我们在 :numref:`sec_lm_quality_filtering` 中对英语质量规则的实现有同样的
缺陷：它的词模式，Python 的 `\w`，也跳过元音符号，因此它
把每个印地语词切成碎片并去掉了每一篇印地语文档。一个
把标记与其字母留在一起的词模式 `[\p{L}\p{M}]+`
避免这两种切口。

### 每字节比特与算法选择（Bits per Byte and the Choice of Algorithm）
:label:`subsec_lm_tok_bpb`

更少的词元只回答了问题的一半。一个把更多
文本装进每个词元的分词器使每次预测更难，而模型可能在每个词元上失去它在词元数上节省的东西。要比较分词器，我们需要一种
度量模型预测文本有多好、且不依赖于文本如何被切开的量。每词元困惑度（perplexity）不是这样的度量，因为
更长的词元各自携带更多惊异。:numref:`subsec_lm_bpb` 以及
:numref:`sec_lm_data_mixtures` 的混合改用*每字节比特*（bits per byte）：一段文本以比特计的总惊异度（surprisal）除以其 UTF-8 字节长度。若 $L$ 是以奈特计的每词元平均损失，
$\bar b$ 是每词元平均字节数，则

$$
\textrm{bpb} = \frac{L}{\bar b \ln 2},
$$
:eqlabel:`eq_lm_tok_bpb`

因此每词元字节数翻倍的分词器被允许每词元损失也翻倍。这就是编码附录
（:numref:`subsec_mdl-perplexity`）的每字符比特，只是用字节代替字符。随之而来有两条
告诫。对每个分词器，字节必须
在同一份归一化文本上计数，因为 NFC 前后的文本
长度可以不同。并且每字节比特是在一种语言上比较
模型：一个字节是整个英语字母，却只是天城文
字符的三分之一，而该字符的前两个字节几乎总是相同。

实验固定除分词器以外的一切。三个各有 16,384 个片段的
分词器在同样的 45 MB 十语言文本上训练：SentencePiece 的一元语法模型、SentencePiece 的 BPE，以及上面在 $\alpha = 0$ 训练的
字节级 BPE。然后每个分词器和每个随机种子（seed）各有一个小型 `d2l.GPT`，在该文本上训练一轮（epoch），并按语言打分。模型很小，文本很短，因此这里的一切
只在 T1 规模成立，不再更远。

```{.python .input #tokenizers-small-lms-def}
%%tab pytorch
def fingerprint(tok):
    if hasattr(tok, 'id_to_piece'):
        return d2l._sp_fingerprint(tok)
    return hashlib.sha256(tok.to_str(pretty=False).encode()).hexdigest()

def token_ids(tok, texts):
    if hasattr(tok, 'id_to_piece'):
        return tok.encode(list(texts))
    return d2l._doc_token_ids(tok, texts)

def eos_id(tok):
    return (tok.eos_id() if hasattr(tok, 'eos_id')
            else tok.token_to_id('<|endoftext|>'))

def as_pool(tok, texts):
    """Every text's ids followed by EOS, in one uint16 array."""
    return np.array([i for ids in token_ids(tok, texts)
                     for i in ids + [eos_id(tok)]], dtype=np.uint16)

@torch.no_grad()
def doc_nll(model, docs, eos, cfg, batch=32):
    """Summed NLL (nats) of every document, scored on its own after one
    EOS of context, in windows of seq_len tokens that advance by half a
    window (each token scored once, the later ones with at least half a
    window of context)."""
    L, windows = cfg.seq_len, []
    for k, ids in enumerate(docs):
        seq, done = [eos] + list(ids), 0  # targets seq[1:done + 1] scored
        while done < len(seq) - 1:
            end = min(L if done == 0 else done + L // 2, len(seq) - 1)
            windows.append((k, seq[max(end - L, 0):end + 1], end - done))
            done = end
    windows.sort(key=lambda w: len(w[1]))
    nll, model = np.zeros(len(docs)), model.eval()
    device = next(model.parameters()).device
    for a in range(0, len(windows), batch):
        ws = windows[a:a + batch]
        T = max(len(x) for _, x, _ in ws)
        X = torch.tensor([x + [0] * (T - len(x)) for _, x, _ in ws],
                         device=device)
        lp = d2l._per_token_nll(model, X, cfg).double().cpu().numpy()
        for r, (k, x, m) in enumerate(ws):
            nll[k] += lp[r, len(x) - 1 - m:len(x) - 1].sum()
    return nll

def lm_config(lr):
    """The small-LM runs' configuration, as their results file stores it."""
    return json.loads(json.dumps(dict(
        proxy=TOK_PROXY._replace(lr=lr)._asdict(), lr_from='lm-mix-runs-t1-v1',
        seeds=SEEDS, epochs=LM_EPOCHS, log_every=LOG_EVERY,
        vocab_size=V_SMALL)))

def train_small_lm(pool, seed, lr, stop_tokens=None):
    """One small LM on a token pool: one epoch (or stop_tokens); returns
    train_proxy_lm's record, the model and its configuration."""
    cfg = TOK_PROXY._replace(lr=lr)
    per_step = cfg.batch * cfg.seq_len
    tokens = int(LM_EPOCHS * (len(pool) - 1)) // per_step * per_step
    with tempfile.TemporaryDirectory() as d:
        ckpt = os.path.join(d, 'last.pt')
        out = d2l.train_proxy_lm(
            {'slice': pool}, {'slice': 1.0}, tokens, cfg, seed=seed,
            log_every=LOG_EVERY, stop_tokens=stop_tokens, ckpt=ckpt,
            ckpt_every=10**9, device=DEVICE)
        model = d2l._proxy_model(cfg, seed).to(DEVICE)
        model.load_state_dict(torch.load(ckpt, map_location=DEVICE,
                                         weights_only=False)['model'])
    return out, model, cfg
```

先看三个分词器。该单元训练两个 SentencePiece 模型，
用全部三个编码 45.7 MB 训练文本和评估文本，并记录分词器的指纹（fingerprint），正常
构建据此检查其分词器就是已登记运行所用的那些。

```{.python .input #tokenizers-small-lms-data}
%%tab pytorch
LM_TEXT = [t for l in LANGS for t in TRAIN[l]]
tic = time.time()
LM_TOKS = {'SP unigram': d2l.sp_train(LM_TEXT, 'unigram', V_SMALL),
           'SP BPE': d2l.sp_train(LM_TEXT, 'bpe', V_SMALL),
           'HF BPE': ALPHA_TOK[0.0]}
say(f'two SentencePiece models trained in {time.time() - tic:.0f} s')
POOLS = {k: as_pool(t, LM_TEXT) for k, t in LM_TOKS.items()}
EVAL_IDS = {k: {'heldout': {l: token_ids(t, HELD[l]) for l in LANGS},
                'belebele': {l: token_ids(t, BELE[l]) for l in LANGS}}
            for k, t in LM_TOKS.items()}
N_BYTES = {'heldout': {l: [len(x.encode()) for x in HELD[l]] for l in LANGS},
           'belebele': {l: [len(x.encode()) for x in BELE[l]]
                        for l in LANGS}}
TOK_INFO = {k: dict(fingerprint=fingerprint(t), train_tokens=len(POOLS[k]),
                    eos=eos_id(t), n_tokens={s: {l: [len(x) for x in v]
                                                 for l, v in d.items()}
                                             for s, d in EVAL_IDS[k].items()})
            for k, t in LM_TOKS.items()}
TEXT_HASH = d2l.docs_hash([(str(i), t) for i, t in enumerate(LM_TEXT)])
say(f'{sum(len(t.encode()) for t in LM_TEXT) / 1e6:.1f} MB of training '
    'text:', ', '.join(f'{k} {len(p):,} tokens' for k, p in POOLS.items()))
```

三个分词器把同样的字节切成几乎相同数目的
词元，彼此相差约 1%。每个分词器每个随机种子得到一个小型模型，
共两个随机种子，在同一文本自己的词元上训练一轮，因此六个模型读到同样的字节，但步数并不相同（32,768 个词元的 368 到 373 步）。配方与学习率（learning rate）是 :numref:`sec_lm_data_mixtures` 的 T1 运行所用的那些。每个模型
在每种语言留出的十分之一以及 Belebele
段落上打分。一次正常构建读取已登记的运行，检查它们使用了
本次构建的分词器、文本和配置，并重训一次运行的前
$2^{19}$ 个词元，把它的损失与已登记日志比较。

```{.python .input #tokenizers-small-lms}
%%tab pytorch
if 'tok-lm' in RERUN:
    with open(d2l.lm_artifact('lm-mix-runs-t1-v1')) as f:
        LR = json.load(f)['lr_choice']['chosen']
    runs = []
    for name in LM_TOKS:
        for seed in SEEDS:
            out, model, cfg = train_small_lm(POOLS[name], seed, LR)
            nll = {s: {l: np.round(doc_nll(model, v, TOK_INFO[name]['eos'],
                                           cfg), 4).tolist()
                       for l, v in d.items()}
                   for s, d in EVAL_IDS[name].items()}
            runs.append(dict(
                tokenizer=name, seed=seed, nll=nll, log=out['log'],
                **{k: out[k] for k in ('steps', 'n_params', 'throughput',
                                       'peak_mem', 'seconds')}))
            say(f'{name}, seed {seed}: {out["steps"]} steps of '
                f'{cfg.batch * cfg.seq_len:,} tokens, {out["seconds"]:.0f}'
                f' s, final loss {out["log"][-1][2]:.3f}', d2l.lm_peak())
            del model
            d2l.lm_free()
    TOKLM = json.loads(json.dumps(dict(
        schema='d2l-tok-lm/1', tier=TIER, text_hash=TEXT_HASH,
        config=lm_config(LR), tokenizers=TOK_INFO, n_bytes=N_BYTES,
        runs=runs)))  # as the file will read back
    d2l.lm_save_rerun('tok-lm.json', lambda p: write_json(p, TOKLM))
elif RESULTS is None:
    raise KeyError(f'{RES_KEY} is not registered: regenerate it with '
                   'D2L_RERUN=1, upload and register it')
else:
    TOKLM = RESULTS['tok-lm']
LR = TOKLM['config']['proxy']['lr']
# The runs used this build's tokenizers, text, bytes and configuration
assert TOKLM['config'] == lm_config(LR) and TOKLM['tier'] == TIER
assert TOKLM['text_hash'] == TEXT_HASH
assert TOKLM['n_bytes'] == json.loads(json.dumps(N_BYTES))
for name, info in json.loads(json.dumps(TOK_INFO)).items():
    assert TOKLM['tokenizers'][name] == info, f'{name} differs from its run'
say(f'{len(TOKLM["runs"])} runs {TIER_LM}, learning rate {LR:g} (from '
    f'{TOKLM["config"]["lr_from"]})')
if GPU and 'tok-lm' not in RERUN:  # live check: the start of one run
    out, model, _ = train_small_lm(POOLS['HF BPE'], 0, LR,
                                   stop_tokens=LIVE_TOKENS)
    reg = {s: l for s, _, l, _ in next(
        r for r in TOKLM['runs'] if r['tokenizer'] == 'HF BPE'
        and r['seed'] == 0)['log']}
    diff = max(abs(l - reg[s]) for s, _, l, _ in out['log'] if s in reg)
    say(f'live check, HF BPE seed 0, first {LIVE_TOKENS:,} tokens: '
        f'largest loss difference {diff:.4f} nats', d2l.lm_peak())
    assert diff < 0.02
    del model
    d2l.lm_free()
```

重训的运行起点与已登记日志相符，远在
0.02 奈特的容差之内。

在比较语言之前，先检查度量本身。在 100
篇留出文档上，该单元用三种方式计算每字节比特：由
每词元平均损失和每词元字节数，如
:eqref:`eq_lm_tok_bpb`；作为总损失除以总字节；以及作为
按文档取值的字节加权平均。

```{.python .input #tokenizers-bpb-identity}
%%tab pytorch
def run_of(name, seed):
    return next(r for r in TOKLM['runs']
                if r['tokenizer'] == name and r['seed'] == seed)

LN2, rows = math.log(2), {}
for name in LM_TOKS:  # 10 held-out documents per language: 100
    nll = np.concatenate([run_of(name, 0)['nll']['heldout'][l][:10]
                          for l in LANGS])
    N = np.concatenate([TOKLM['tokenizers'][name]['n_tokens']['heldout'][l]
                        [:10] for l in LANGS])
    B = np.concatenate([TOKLM['n_bytes']['heldout'][l][:10] for l in LANGS])
    L, bbar = nll.sum() / N.sum(), B.sum() / N.sum()
    ways = (L / (bbar * LN2), nll.sum() / (B.sum() * LN2),
            np.sum(B / B.sum() * nll / (B * LN2)))
    assert max(ways) - min(ways) < 1e-9
    rows[name] = dict(loss_per_token=L, perplexity=math.exp(L),
                      bytes_per_token=bbar, bpb=ways[0],
                      max_difference=max(ways) - min(ways))
say(f'100 held-out documents, seed 0 {TIER_LM}')
say(pd.DataFrame(rows).T.round(4))
```

三者完全一致，正如它们必须如此。该表也显示出陷阱。
困惑度把三个分词器放在 214、218 和 243，跨度
超过 10%，而每字节比特把它们放在 1.94、1.94 和 1.98，并且
前两个甚至在两种度量之间互换位置。每词元
困惑度比较的是共用一个分词器的模型，此外别无其他。

现在看语言。该图把每种
语言放在它在每个分词器下的溢价，以及小型模型在其 Belebele 段落上的每字节比特处，并用一条灰线连接
一种语言的三个分词器。表格加上两个随机种子上的范围，那是解读差异时所对照的噪声：小于两个随机种子范围中较大者的差异不予解释。
语言上的平均在分词器之间用 :numref:`sec_lm_eval_suites` 的成对自助法（paired bootstrap）比较，它对 488
段段落重采样。

```{.python .input #tokenizers-bpb-premium}
%%tab pytorch
def lang_bpb(name, seed, split, lang):
    nll = np.sum(run_of(name, seed)['nll'][split][lang])
    return nll / (np.sum(TOKLM['n_bytes'][split][lang]) * LN2)

TOKS = list(LM_TOKS)
tab = {}
for name in TOKS:
    n = {l: sum(TOKLM['tokenizers'][name]['n_tokens']['belebele'][l])
         for l in LANGS}
    for l in LANGS:
        b = [lang_bpb(name, s, 'belebele', l) for s in SEEDS]
        h = [lang_bpb(name, s, 'heldout', l) for s in SEEDS]
        tab[name, l] = dict(premium=n[l] / n['eng_Latn'],
                            bpb_belebele=np.mean(b), seed_range=np.ptp(b),
                            bpb_heldout=np.mean(h), heldout_range=np.ptp(h))
TAB = pd.DataFrame(tab).T.rename_axis(['tokenizer', 'lang'])
say(f'Belebele and held-out bits per byte {TIER_LM}')
WIDE = TAB.unstack(0).loc[list(LANGS)].round(3)
for part in (['premium', 'bpb_belebele', 'seed_range'],
             ['bpb_heldout', 'heldout_range']):
    say(WIDE[part].to_string())

def passage_bpb(name):
    """Per-passage bits per byte, averaged over languages and seeds."""
    B = np.array([TOKLM['n_bytes']['belebele'][l] for l in LANGS], float)
    return np.mean([np.array([run_of(name, s)['nll']['belebele'][l]
                              for l in LANGS]) / (B * LN2) for s in SEEDS],
                   axis=(0, 1))

macro = {name: passage_bpb(name) for name in TOKS}
for a, b in itertools.combinations(TOKS, 2):
    r = d2l.paired_bootstrap(macro[a], macro[b])
    say(f'macro bits per byte, {a} - {b}: {r.mean:+.4f} '
        f'[{r.ci[0]:+.4f}, {r.ci[1]:+.4f}] over {r.n} passages')
bpb = TAB.bpb_belebele.unstack(0).loc[list(LANGS)]
prem = TAB.premium.unstack(0).loc[list(LANGS)]
rng_ = TAB.seed_range.unstack(0).loc[list(LANGS)]
for l in LANGS:  # C4, per language: unigram against BPE at equal V
    d = bpb.loc[l, 'SP unigram'] - bpb.loc[l, 'SP BPE']
    noise = rng_.loc[l, ['SP unigram', 'SP BPE']].max()
    say(f'{l}: unigram - BPE {d:+.3f} bits per byte (seed range '
        f'{noise:.3f}): ' + ('not distinguished' if abs(d) <= noise
                             else 'differs'))
effect = (bpb['SP unigram'] - bpb['SP BPE']).abs() / bpb['SP BPE']
spread = prem.max() / prem.min()  # per tokenizer, across languages
say(f'unigram against BPE moves a language by at most {effect.max():.1%} '
    f'of its bits per byte ({effect.idxmax()}); under one tokenizer the '
    f'premium spans a factor of {spread.min():.2f}-{spread.max():.2f} '
    'across languages')

d2l.plot([prem[t].to_numpy() for t in TOKS] +
         [prem.loc[l].to_numpy() for l in LANGS],
         [bpb[t].to_numpy() for t in TOKS] +
         [bpb.loc[l].to_numpy() for l in LANGS],
         xlabel='premium (tokens relative to English)',
         ylabel='bits per byte (Belebele)', legend=TOKS,
         fmts=('o', 's', '^') + ('C7-',) * len(LANGS), figsize=(5, 3.5))
for l in LANGS:
    d2l.plt.gca().annotate(l[:3], (prem.loc[l].max(), bpb.loc[l].iloc[-1]),
                           xytext=(4, 0), textcoords='offset points',
                           fontsize=8)
```

在 T1 规模，算法几乎无关紧要。在相同
词表大小下，一元语法相对 BPE 至多把一种语言的每字节比特改变 3.6%
（泰语），而它们在语言上的平均相差 0.002 每字节比特，
区间几乎不排除零。两个 SentencePiece 模型都
比字节级 BPE 好大约 0.02 每字节比特。在图中
那些线很短。相比之下，溢价在每个分词器下都在语言之间变化很大：最贵的语言需要最便宜语言 1.5 到
1.8 倍的词元。十种语言中有七种显示出大于其随机种子范围的一元语法–BPE 差异，但这些
差异很小，方向两边都有，并且两个随机种子无法按语言给分词器排序。Bostrom 与 Durrett（2020）发现
一元语法模型在英语和日语上预训练 BERT 规模的模型时优于 BPE；我们的小模型在其规模上既不能确认也不能否定这一点。

有一个很大的分词器效应很突出：字节级 BPE 给印地语
1.77 的溢价，而 SentencePiece 的 BPE 为 1.32，并且三者中印地语每字节比特也最差（1.30 对 1.21，超出随机种子
范围）。这又是切分规则。SentencePiece 不在一种文字的词内部切开，而字节级 BPE 继承了每个
元音符号处的切口。因此分词器决定一种语言花费多少词元，远多于决定模型预测它有多好，至少在这一规模如此，而其
预分词（pre-tokenization）规则可以比其算法更要紧。最后，语言的纵向
次序说明得很少：汉语靠近每字节 3 比特，印地语靠近 1.2，因为它们的文字花费字节的方式
不同，而不是因为一种比另一种更难建模。

## 词表大小与预分词（Vocabulary Size and Pre-Tokenization）
:label:`subsec_lm_tok_vocab`

到目前为止每个分词器的词表大小都是按习惯选定的：这里 16,384，
GPT-2 为 50,257，Qwen3 为 151,669。有没有更好的理由来选一个
数目？词表两次进入模型。它设定
嵌入矩阵（embedding matrix）的大小，$V$ 行、宽度 $d$，在绑定嵌入（tied embeddings）时
它也是输出层，在每个位置为每个片段计算一个 logit。并且通过分词器，它设定一段文本变成多少词元。更大的 $V$ 使每个词元更贵，文本
更短。这一权衡可以写下来。

训练一个有 $N$ 个参数（parameter）的 Transformer，每个词元大约花费 $6N$ 次浮点运算（floating-point operation），前向传播（forward pass）中每个参数两次，反向传播（backward pass）中四次。令 $A$ 为词表
矩阵之外的参数。在绑定嵌入下，词表增加 $Vd$ 个参数，由输出层
每个位置使用一次（输入查找不花费计算）。
一个词元平均覆盖 $\bar b(V)$ 个字节，因此每字节文本的计算是

$$
C(V) = \frac{6\,(A + Vd)}{\bar b(V)}.
$$

要找到最好的 $V$，取对数并对
$\log V$ 求导：

$$
\frac{d \log C}{d \log V} = \frac{Vd}{A + Vd}
- \frac{d \log \bar b}{d \log V}.
$$

第一项是 *softmax 份额*（softmax share）$s(V)$，即词表矩阵中参数的比例。第二项是*压缩弹性*（elasticity of compression）
$\varepsilon(V)$：当词表增长百分之一时，每词元字节增长百分之多少。导数在二者
相等处为零，并且若 $\varepsilon$ 在该点附近大致恒定，我们就可以
解出 $V$：

$$
\varepsilon(V^*) = s(V^*) = \frac{V^* d}{A + V^* d},
\qquad
V^* = \frac{\varepsilon}{1 - \varepsilon} \cdot \frac{A}{d}.
$$
:eqlabel:`eq_lm_tok_vstar`

用话说，只要词表节省的词元比例超过它增加的计算比例，增大词表就是值得的。由于
压缩收益随词表增长而缩小，$\varepsilon$ 随
$V$ 下降而 $s$ 上升，交叉处是一个最小值。对一个有 24
个块、宽度 $d = 1{,}024$ 的模型，于是 $A = 12 \cdot 24 \cdot 1024^2 \approx
302$ 百万，并且 $\varepsilon = 0.1$，公式给出 $V^* = 32{,}768$。
有两个后果无需数字就能看见：更大的模型（更大的 $A$）
配得上更大的词表，随着片段增加仍能继续压缩的文本（更大的 $\varepsilon$）也是如此，例如同时有许多语言。

Tao 及其同事（2024）用一个还允许词表改变损失的模型达到同一方向，而我们的模型把损失固定。他们
例如估计，Llama 2 70B 若至少有 216,000 个片段，会比它的 32,000 个服务得更好。我们的模型是他们论证的计算那一半，并且足以看出已发布词表
所处的位置。

为测量 $\bar b(V)$，我们使用 BPE 的一个性质：合并按
顺序学到，因此已训练词表的前 $V$ 个编号，连同造成它们的合并，恰好就是训练若在 $V$ 处停止本会得到的分词器。因此一个 65,536 个片段的 BPE 给出每个更小尺寸上的 $\bar b$。我们在英语 FineWeb-Edu 文档上训练一个，在十语言切片上训练一个，在七个尺寸的留出文本上测量每词元字节，并把一条光滑递增曲线拟合到 $\log \bar b$ 对
$\log V$；其斜率就是弹性。一条
$\bar b = cV^{0.1}$ 的合成曲线对照公式检查代码。

```{.python .input #tokenizers-vocab}
%%tab pytorch
R2 = d2l.r2_tokenizer()
R2_RAW = d2l.r2_tokenizer(raw=True)
SHARDS = d2l.fwedu_shards('100m')

def shard_texts(shards, n_bytes, start=0):
    """Decoded documents of a shard set, in order, until n_bytes bytes."""
    out, b = [], 0
    for _, ids in shards.iter_docs(start):
        if b >= n_bytes:
            break
        out.append(R2_RAW.decode(ids[:-1].tolist()))
        b += len(out[-1].encode())
    return out

tic = time.time()
ENG = shard_texts(SHARDS, sum(len(t.encode()) for t in LM_TEXT))
BIG = {'English': d2l.train_hf_bpe(ENG, 65_536, ['<|endoftext|>']),
       'ten languages': d2l.train_hf_bpe(LM_TEXT, 65_536,
                                         ['<|endoftext|>'])}
say(f'two BPEs of 65,536 pieces, on {len(ENG):,} English documents and '
    f'on the slice ({sum(len(t.encode()) for t in ENG) / 1e6:.0f} and '
    f'{sum(len(t.encode()) for t in LM_TEXT) / 1e6:.0f} MB): '
    f'{time.time() - tic:.0f} s')
GRID = [2**k for k in range(10, 17)]
EVAL = {'English': HELD['eng_Latn'],
        'ten languages': [t for l in LANGS for t in HELD[l]]}

def bytes_per_token(tok, texts):
    return (sum(len(t.encode()) for t in texts)
            / sum(len(e.ids) for e in tok.encode_batch(texts)))

BBAR = pd.DataFrame({k: [bytes_per_token(d2l._bpe_prefix(BIG[k], V),
                                         EVAL[k]) for V in GRID]
                     for k in BIG}, index=GRID)
# log b-bar as a smooth monotone function of log V: its value and its
# slope (the elasticity) come from the same curve
LOG_BBAR = {k: PchipInterpolator(np.log(GRID), np.log(BBAR[k]))
            for k in BIG}
bbar = lambda k, V: np.exp(LOG_BBAR[k](np.log(V)))
elasticity = lambda k, V: LOG_BBAR[k].derivative()(np.log(V))
d, A = 1024, 12 * 24 * 1024**2   # the reference transformer of D3
share = lambda V: V * d / (A + V * d)
cost = lambda V, bb: 6 * (A + V * d) / bb  # FLOP per byte
say(pd.concat([BBAR.round(3).add_prefix('bytes/token, '),
               pd.DataFrame({k: elasticity(k, np.array(GRID, float))
                             for k in BIG}, index=GRID
                            ).round(3).add_prefix('elasticity, '),
               pd.Series({V: share(V) for V in GRID},
                         name='softmax share').round(3)], axis=1))

V = np.geomspace(1_000, 200_000, 20_001)  # D3 check on b-bar = c V^0.1
v_star = 0.1 * A / (d * 0.9)
v_grid = V[np.argmin(cost(V, V**0.1))]
assert abs(v_grid / v_star - 1) < 0.01
say(f'synthetic b-bar = c V^0.1: grid minimum {v_grid:,.0f}, formula '
    f'{v_star:,.0f}')
FINE = np.geomspace(GRID[0], GRID[-1], 2_001)
for k in BIG:  # the measured minimum and the elasticity crossing
    v_min = FINE[np.argmin(cost(FINE, bbar(k, FINE)))]
    gap = elasticity(k, FINE) - share(FINE)
    cross = FINE[np.argmax(gap < 0)] if (gap < 0).any() else None
    say(f'{k}: cost minimum at V = {v_min:,.0f}; elasticity falls to '
        'the softmax share at ' + (f'V = {cross:,.0f}' if cross else
                                   'no V in the grid'))
```

对英语，弹性从 1,024 个片段时的 0.24 降到
65,536 时的 0.04，而 $d = 1{,}024$ 时的 softmax 份额从 0.3% 升到 18%。
它们在大约 27,000 个片段附近交叉，这也是代价曲线有其
最小值的地方（两个数字一致，因为二者都来自同一条拟合曲线）。
十语言文本继续压缩得更久，在 32,768 个片段时弹性为 0.16，对照英语的 0.07，其最优移到大约
51,000 个片段。合成检查找回公式的 32,768。图的
右面板显示最小值有多平坦：词表为最优大小的一半
或两倍，每字节计算只多花费百分之几。
最优附近的任何整数都可以；代价模型并不能把
词表钉到优于两倍因子的精度。

已发布的分词器处在哪里？对每一个，我们在同一份英语留出文本上测量每词元字节，并从模型自己的
配置、在不加载权重的情况下，计算其参数在
词表矩阵中的份额。参考分词器被放在
下一章参考模型的宽度上，$d = 768$。

```{.python .input #tokenizers-vocab-released}
%%tab pytorch
def released_params(model_id):
    """(vocabulary rows, width, parameters) from the pinned configuration,
    on the meta device: no weights are loaded."""
    cfg = transformers.AutoConfig.from_pretrained(
        model_id, revision=d2l.HF_REVISIONS[model_id]).get_text_config()
    with torch.device('meta'), warnings.catch_warnings():
        warnings.simplefilter('ignore')  # kernels a CPU cannot run
        m = transformers.AutoModelForCausalLM.from_config(cfg)
    return cfg.vocab_size, cfg.hidden_size, d2l.num_params(m)

FIT = {'GPT-2': (50_257, 768, 124_439_808),  # OpenAI's released config
       'Qwen3': released_params('Qwen/Qwen3-0.6B-Base'),
       'Qwen3.5': released_params('Qwen/Qwen3.5-0.8B-Base'),
       'reference': (32_768, 768, 138_442_752),  # chap. 21's model
       'o200k_base': (200_019, None, None)}
TOKENIZERS = {**RELEASED, 'reference': R2}
rows = {}
for k, (Vk, dk, n) in FIT.items():
    bb = sum(len(t.encode()) for t in HELD['eng_Latn']) / sum(map(
        len, d2l._doc_token_ids(TOKENIZERS[k], HELD['eng_Latn'])))
    row = dict(V=Vk, bytes_per_token=bb)
    if dk:
        Ak = n - Vk * dk  # tied embeddings: one V x d matrix
        row.update(d=dk, non_embedding_M=Ak / 1e6,
                   softmax_share=Vk * dk / (Ak + Vk * dk),
                   GFLOP_per_kB=6 * (Ak + Vk * dk) / bb * 1e3 / 1e9)
    rows[k] = row
say('English held-out text; tied embeddings')
say(pd.DataFrame(rows).T.round(3))

fig, axes = d2l.plt.subplots(1, 2, figsize=(7, 2.8))
d2l.plot(GRID, [BBAR[k].to_numpy() for k in BIG], 'vocabulary size V',
         'bytes per token', legend=list(BIG), xscale='log', axes=axes[0],
         fmts=('-o', '--s'))
LABEL_AT = {'reference': ((-5, 5), 'right'), 'GPT-2': ((-5, 6), 'right'),
            'Qwen3': ((-4, -11), 'right'), 'Qwen3.5': ((0, -11), 'center'),
            'o200k_base': ((0, 6), 'center')}  # text clear of the curves
for k in TOKENIZERS:
    axes[0].plot(rows[k]['V'], rows[k]['bytes_per_token'], 'k^',
                 markersize=4)
    axes[0].annotate(k, (rows[k]['V'], rows[k]['bytes_per_token']),
                     xytext=LABEL_AT[k][0], textcoords='offset points',
                     ha=LABEL_AT[k][1], fontsize=7)
axes[0].set_xlim(700, 4e5)  # every released vocabulary on the panel
axes[0].set_ylim(1.85, 5.0)
axes[0].legend(list(BIG), loc='lower right')
c = cost(FINE, bbar('English', FINE)) / 1e9
d2l.plot(FINE, c, 'vocabulary size V', 'GFLOP per byte', xscale='log',
         axes=axes[1])
axes[1].plot(FINE[np.argmin(c)], c.min(), 'ko')
axes[1].text(0.95, 0.9, '$d = 1{,}024$', transform=axes[1].transAxes,
             ha='right')
for ax, n in zip(axes, (3, 2)):
    ax.set_xticks([1e3, 1e4, 1e5][:n], ['1K', '10K', '100K'][:n])
fig.tight_layout()
```

在英语上，五个分词器都覆盖每词元 4.4 到 4.7 个字节，
尽管它们的词表从 32,768 到 248,320 个片段不等。超过
几万个片段之后，英语几乎被压缩到了尽头。已发布的小模型把四分之一到三分之一的
参数花在词表矩阵上（GPT-2 small 31%，Qwen3-0.6B 26%，
Qwen3.5-0.8B 34%），参考模型为 18%。按代价模型，这些
小模型的词表多于英语所需。然而它们的词表
并不是只为它们选定的：一个分词器服务于整个
模型家族，规模直到数千亿参数，以及许多
语言，而 :eqref:`eq_lm_tok_vstar` 说这两者都把 $V$ 推高。参考分词器在本节稍后的训练分片上测量，
在英语散文上只需比 GPT-2 多 1% 的词元，而矩阵小 35%。

有几条实用规则来自模型未计入的代价。把 $V$ 向上取整
到 64 或 128 的倍数，使输出层的矩阵乘法适合
GPU 的分块；Qwen3 的分词器有 151,669 个编号，其矩阵有 151,936
行。为稍后阶段会需要的特殊词元预留编号，使
增加一个对话或工具词元并不意味着调整模型大小。并且在小模型中绑定
输入与输出嵌入，这把词表的
参数减半。

### 数字、空白与代码（Numbers, Whitespace and Code）
:label:`subsec_lm_tok_digits`

在学到任何合并之前，预分词规则已经决定了
分词器如何对待数字和代码的很大一部分。
:numref:`subsec_fertility-digits-glitch` 展示了 GPT-2 在 BPE 找到频繁碎片的地方切开 12345678，以及 `o200k_base` 把数字串切成至多三个一组。Qwen3、Qwen3.5 和参考
分词器走得更远，让每个数字成为自己的词元。对代码，要紧的是空白。缩进行以一串空格开始，而
没有长串片段的分词器会在每一个或每两个空格上花费一个词元。
我们测量这两者，一段充满数字的文字，以及本书自己的库 `d2l/torch.py` 的前 2,000 行。

```{.python .input #tokenizers-digits-code}
%%tab pytorch
VB = {k: d2l._vocab_bytes(t) for k, t in TOKENIZERS.items()}

def pieces(k, s):
    return '|'.join(VB[k][i].decode('utf-8', 'replace')
                    for i in d2l._doc_token_ids(TOKENIZERS[k], [s])[0])

say(pd.DataFrame({s: {k: pieces(k, s) for k in TOKENIZERS}
                  for s in ('12345678', '3.14159', '1,234,567')}))
NUMBERS = ('In 2019 the plant produced 1,234,567 tonnes, up 12.5% from '
           '1,097,393 in 2018; the price rose from $3,456.78 to $3,901.25 '
           'per unit, and 47 of its 365 days ran at 98.6% capacity.\n'
           '| year | output | share |\n| 2016 | 864,512 | 31.4% |\n'
           '| 2017 | 970,031 | 33.9% |\n| 2018 | 1,097,393 | 36.2% |\n')
with open(d2l.__file__, encoding='utf-8') as f:
    CODE = ''.join(itertools.islice(f, 2000))
rows = {}
for k, tok in TOKENIZERS.items():
    ids = d2l._doc_token_ids(tok, [NUMBERS])[0]
    digit_tokens = [i for i in ids if any(48 <= c <= 57 for c in VB[k][i])]
    code = d2l._doc_token_ids(tok, [CODE])[0]
    spaces = [len(b) for b in VB[k] if b and b.strip(b' ') == b'']
    rows[k] = dict(digits_per_token=sum(c.isdigit() for c in NUMBERS)
                   / len(digit_tokens),
                   code_tokens_per_line=len(code) / CODE.count('\n'),
                   code_bytes_per_token=len(CODE.encode()) / len(code),
                   longest_space_token=max(spaces, default=0))
say(pd.DataFrame(rows).T.round(2))
```

三条规则以三种方式切开 12345678。单个数字是唯一使每个数字都以同样方式、逐位切开的规则，从而使
模型处处以同一形式看到位值（place value）。它们在数字段落上大约花费 GPT-2 或 `o200k_base`
分组的两倍词元。在代码上，`o200k_base` 和 Qwen 分词器有长达 128 字节的
空白串片段，库的每一行大约需要 11 个词元。GPT-2 的没有，需要 19。参考分词器最长的空白片段是两个空格，需要 17.6，大约比
Qwen3 多 65%。它是在教育类网页散文上训练的，那里长串
空格很少。在它上面训练的模型读代码会很贵，并且
只有改变词表才能修好这一点，而这正是本节下一部分的主题。

## 扩展已训练的词表（Extending a Trained Vocabulary）
:label:`subsec_lm_tok_extend`

假定一个已训练模型的分词器把你关心的一种语言切碎。
Qwen3-0.6B-Base 就是例子：它的分词器对印地语需要英语 4.5 倍的
词元，而其继任者 Qwen3.5 的需要 2.0。Qwen3.5 的改进一部分是更大的词表，一部分是把组合标记与其字母留在一起的切分规则。用更好的分词器训练一个新模型，对大多数人来说够不着。我们能否改为给旧的那个添加片段？

给分词器添加片段很容易。难的问题是往嵌入矩阵的那些行里放什么，而在 Qwen3-0.6B 中这些行在
输入与输出之间共享。:numref:`sec_lm_word_embeddings` 表明，训练
把一个词元的行放在相似上下文中所用词元的行附近。初始化（initialization）决定新行在该空间中从哪里开始。
我们比较三种简单选择。*随机*行从模型
自己的初始化器抽取。*均值*行是所有旧行的均值，加上其标准差 1% 的噪声，使没有两行相等。
*分解*（decomposition）使用旧分词器：它把每个新片段拆成旧
片段，新行是它们各行的均值。WECHSEL
（Minixhofer 及其同事，2022）与 FOCUS（Dobler 与 de Melo，2023）
更仔细地放置新行，作为按辅助词嵌入与它相似的旧片段各行的加权平均；我们
描述它们而不实现它们。`extend_vocab` 为 Transformers 模型和分词器实现这
三种选择。它调整输入
矩阵的大小，并且若嵌入未绑定，也调整输出矩阵，并
更新 `config.vocab_size`。忘掉后两者中的任何一个是常见
错误，直到第一个新编号被使用之前都不产生错误。

```{.python .input #tokenizers-extend-def}
%%tab pytorch
#@save
def extend_vocab(model, tokenizer, new_pieces, init='random', seed=0):
    """Add new_pieces to a Transformers tokenizer (as added tokens, which
    are matched before the model's own segmentation) and rows for them to
    the model's input and, if untied, output matrices, initialized by
    init: 'random' (normal, the config's initializer_range), 'mean' (the
    mean of the old rows plus noise of 1% of their standard deviation, so
    that no two rows are equal) or 'decomp' (the mean of the old rows of
    the pieces the old tokenizer splits the new piece into). Returns
    (model, tokenizer) with config.vocab_size updated."""
    if init not in ('random', 'mean', 'decomp'):
        raise ValueError(f'unknown init {init!r}')
    pieces, n_old = list(new_pieces), len(tokenizer)
    parts = tokenizer(pieces, add_special_tokens=False)['input_ids']
    if tokenizer.add_tokens(pieces) != len(pieces):
        raise ValueError('a new piece is in the vocabulary already')
    out = model.get_output_embeddings()
    tied = out is None or out.weight is model.get_input_embeddings().weight
    old = [model.get_input_embeddings().weight] + ([] if tied
                                                   else [out.weight])
    old = [W.detach()[:n_old].float().cpu() for W in old]
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    mats = [model.get_input_embeddings().weight] + (
        [] if tied else [model.get_output_embeddings().weight])
    g = torch.Generator().manual_seed(seed)
    std = model.config.get_text_config().initializer_range
    k, d = len(pieces), old[0].shape[1]
    with torch.no_grad():
        for W, W0 in zip(mats, old):
            if init == 'random':
                new = torch.randn(k, d, generator=g) * std
            elif init == 'mean':
                new = W0.mean(0) + 0.01 * W0.std() * torch.randn(
                    k, d, generator=g)
            else:
                new = torch.stack([W0[ids].mean(0) for ids in parts])
            W[n_old:n_old + k] = new.to(W.device, W.dtype)
    model.config.get_text_config().vocab_size = len(tokenizer)
    return model, tokenizer
```

新片段来自一个在 30,000 篇印地语文档上训练的、有 8,192 个片段的字节级 BPE。它的切分规则把字母与其组合
标记留在一起，并且从不把空格放进片段内部。这对
英语很要紧。新片段作为*追加词元*（added token）加入，分词器
在自己的切分之前匹配它们，因此一个含有
ASCII 字符的新片段会改变某些英语文本被切开的方式。我们保留
至少含两个天城文字符、不含 ASCII 字节、并且
尚不在 Qwen3 词表中的片段，并按合并顺序加入其中的前 4,096 个。该单元随后检查 1,000 行英语得到
与从前相同的编号。

```{.python .input #tokenizers-extend-build}
%%tab pytorch
HI_REGEX = r"""[\p{L}\p{M}]+|\p{N}|[^\s\p{L}\p{M}\p{N}]+|\s+"""
HI_TRAIN = HINDI[HINDI.part == 'ext_train'].text.tolist()
HI_HELD = HINDI[HINDI.part == 'ext_heldout'].text.tolist()
tic = time.time()
hi_bpe = d2l.train_hf_bpe(HI_TRAIN, 8192, ['<|endoftext|>'], regex=HI_REGEX)
QWEN = RELEASED['Qwen3']
in_qwen, cand, NEW = QWEN.get_vocab(), 0, []
for i, b in enumerate(d2l._vocab_bytes(hi_bpe)):  # ids in merge order
    try:
        s = b.decode('utf-8')
    except (AttributeError, UnicodeDecodeError):  # special, partial
        continue
    if (len(b) > 1 and not any(c < 128 for c in b)
            and len(regex.findall(r'\p{Devanagari}', s)) >= 2):
        cand += 1
        if hi_bpe.id_to_token(i) not in in_qwen:
            NEW.append(s)
say(f'Hindi BPE in {time.time() - tic:.0f} s: {cand:,} Devanagari '
    f'pieces, {len(NEW):,} new to Qwen3; the first {N_NEW:,} are added')
assert len(NEW) >= N_NEW
NEW = NEW[:N_NEW]
EXT_TOK = copy.deepcopy(QWEN)
EXT_TOK.add_tokens(NEW)
ascii_lines = [l for l in lines(HELD['eng_Latn']) if l.isascii()][:1000]
assert len(ascii_lines) == 1000
assert (QWEN(ascii_lines, add_special_tokens=False)['input_ids']
        == EXT_TOK(ascii_lines, add_special_tokens=False)['input_ids'])
say(f'1,000 ASCII lines: the same ids before and after extension')
hb = sum(len(t.encode()) for t in HI_HELD)
for name, tok in (('Qwen3', QWEN), ('Qwen3 + Hindi', EXT_TOK),
                  ('Qwen3.5', RELEASED['Qwen3.5'])):
    n = sum(map(len, d2l._doc_token_ids(tok, HI_HELD)))
    say(f'{name}: {hb / n:.2f} bytes per token on 500 held-out Hindi '
        'documents')
say('new pieces:', ' '.join(NEW[:12]), '...', ' '.join(NEW[-6:]))
```

在印地语 BPE 至少含两个天城文字符的 7,154 个片段中，
7,153 个对 Qwen3 是新的。最先的那些是词尾和助词，例如
के、है 和 में；最后的那些是整词，例如 हिमाचल（Himachal）。
英语被切得与从前完全一样。扩展后的分词器每个词元读到 5.28 个印地语字节，对照从前的 2.79，接近 Qwen3.5 的 6.13，因此印地语
大约只需要从前一半的词元。这就是分词器
所能交付的全部好处，并且它还不是对模型的好处。模型能否使用新词元，取决于它们的行。

### 第零步的初始化（Initialization at Step Zero）
:label:`subsec_lm_tok_step0`

在任何训练之前，三项测量显示一次初始化做了什么。
第一项是新词元在英语文本上得到的概率，那里
它们都不该出现。若它很大，新行就劫持了
softmax，模型在训练开始之前就已经在英语上变差。
第二项是它们在印地语文本上得到的概率，那里大约一半
的下一个词元是新的。第三项是留出
印地语文档、Belebele 的印地语段落以及英语文档上的每字节比特。
每字节比特在这里是正确的度量，因为扩展后的与
原来的分词器以不同方式切开印地语。英语编号不变，因此
只有 softmax 的归一化器——它现在也对新增行求和——
能移动英语。该单元还检查分解的一个恒等式。
在绑定嵌入下，新词元的输出行是其
片段各行的均值，因此它的 logit 是它们 logit 的均值。

```{.python .input #tokenizers-extend-step0-def}
%%tab pytorch
@torch.no_grad()
def new_mass(model, tok, texts, lo):
    """Mean probability of the ids lo and above (the new tokens) over the
    positions of the first 256 tokens of each text."""
    out = []
    for ids in d2l._doc_token_ids(tok, texts):
        x = torch.tensor([ids[:256]], device=model.device)
        p = model(input_ids=x).logits[0].float().softmax(-1)
        out.append(p[:, lo:].sum(-1).mean().item())
    return np.array(out)

def bpb(model, tok, texts):
    return d2l.bits_per_byte(model, tok, texts, ctx_len=N_EXT['ctx_len'])

def step0(model, tok):
    """The step-0 diagnostics of one model and tokenizer: new-token mass on
    English and on Hindi contexts, Hindi, Belebele and English bits per
    byte, Hindi bytes per token, and per-passage Belebele bits per byte."""
    per = np.array([bpb(model, tok, [p]) for p in PASSAGES])
    w = np.array([len(p.encode()) for p in PASSAGES])
    k = N_EXT['contexts']
    en, hi = ((new_mass(model, tok, EN_DOCS[:k], LO),
               new_mass(model, tok, HI_DOCS[:k], LO)) if len(tok) > LO
              else (np.zeros(1), np.zeros(1)))
    n = sum(map(len, d2l._doc_token_ids(tok, HI_DOCS)))
    return dict(new_mass=float(en.mean()), new_mass_max=float(en.max()),
                hindi_new_mass=float(hi.mean()),
                hindi_bpb=bpb(model, tok, HI_DOCS),
                belebele_bpb=float((per * w).sum() / w.sum()),
                english_bpb=bpb(model, tok, EN_DOCS),
                hindi_bytes_per_token=sum(len(t.encode())
                                          for t in HI_DOCS) / n,
                per_passage=per.round(5).tolist())

@torch.no_grad()
def decomp_check(model, tok, n=64):
    """Largest |logit(new) - mean(logit(its pieces))| over the first n
    new tokens and the positions of two English contexts, and the
    rounding bound of the stored rows' dtype."""
    W = model.get_output_embeddings().weight
    parts = QWEN(NEW[:n], add_special_tokens=False)['input_ids']
    worst = 0.0
    for ids in d2l._doc_token_ids(tok, EN_DOCS[:2]):
        x = torch.tensor([ids[:128]], device=W.device)
        h = model.get_decoder()(input_ids=x).last_hidden_state[0].float()
        new = h @ W[LO:LO + n].float().T
        mean = torch.stack([(h @ W[p].float().T).mean(1) for p in parts], 1)
        tol = (1e-5 if W.dtype == torch.float32 else 2**-8) * (
            h.abs() @ W[LO:LO + n].float().abs().T) + 1e-5
        assert ((new - mean).abs() <= tol).all()
        worst = max(worst, (new - mean).abs().max().item())
    return worst
```

四个实验臂（arm）是带自己分词器的未扩展模型，即
*对照*，以及三种初始化（随机种子 0）。四个都读取同样的
500 篇印地语文档、488 段 Belebele 段落和 200 篇英语验证
文档，以 bf16 进行。

```{.python .input #tokenizers-extend-step0}
%%tab pytorch
BASE, _ = d2l.load_hf(EXT_MODEL, dtype=torch.float32 if SMALL
                      else torch.bfloat16)
VAL = d2l.fwedu_shards('val')
with gzip.open(os.path.join(VAL.root, 'val.jsonl.gz'), 'rt',
               encoding='utf-8') as f:
    VAL_TEXT = [json.loads(line) for line in f]
EN_DOCS = [r['text'] for r in VAL_TEXT[:N_EXT['english']]]
HI_DOCS, PASSAGES = HI_HELD[:N_EXT['hindi']], BELE['hin_Deva'][
    :N_EXT['passages']]
LO = len(QWEN)  # the first new id

tic = time.time()
STEP0 = {'control': step0(BASE, QWEN)}
for init in ('random', 'mean', 'decomp'):
    model, tok = d2l.extend_vocab(copy.deepcopy(BASE), copy.deepcopy(QWEN),
                                  NEW, init=init, seed=0)
    assert model.config.get_text_config().vocab_size == len(tok) == LO + N_NEW
    STEP0[init] = step0(model, tok)
    if init == 'decomp':
        say(f'decomposition identity: largest logit difference '
            f'{decomp_check(model, tok):.2e} ({model.dtype})')
    del model
    d2l.lm_free()
say(f'step 0 on {len(HI_DOCS)} Hindi documents, {len(PASSAGES)} Belebele '
    f'passages, {len(EN_DOCS)} English documents'
    + (' (the small CPU path)' if SMALL else ''),
    f'{time.time() - tic:.0f} s', d2l.lm_peak())
say(pd.DataFrame({k: {c: v for c, v in s.items() if c != 'per_passage'}
                  for k, s in STEP0.items()}).T.round(4))
per = {k: np.array(s['per_passage']) for k, s in STEP0.items()}
for init in ('mean', 'decomp'):  # C5 at step 0, over passages
    r = d2l.paired_bootstrap(per[init], per['random'])
    say(f'{init} - random, Belebele Hindi bits per byte: {r.mean:+.3f} '
        f'[{r.ci[0]:+.3f}, {r.ci[1]:+.3f}];',
        'lower than random' if r.ci[1] < 0 else 'not lower than random',
        '| new-token mass', 'below' if STEP0[init]['new_mass']
        < STEP0['random']['new_mass'] else 'NOT below', "random's")
```

没有任何初始化扰动英语。英语每字节比特在全部
四个实验臂中都是 0.8225，并且在任何英语文档上平均，新词元至多得到
0.07% 的概率。在印地语上各实验臂差别很大。
分解在印地语文本上给新词元 73% 的概率，
并达到 1.48 每字节比特。随机行得到 0.2%，达到 2.39。
均值行几乎什么也得不到，达到 2.89，在 Belebele 段落上比随机差
0.52 每字节比特（段落上的 95% 区间为
0.52 到 0.53）。对照通过 Qwen3 切碎的分词器读取印地语，
处于 0.62。

为什么均值比随机更差？每一行均值都是同一个向量，只差
1% 的噪声，因此每个新词元在每个位置都得到同一个 logit，即旧 logit 的平均。新词元赢不到
概率，并且作为输入它们无法被区分。均值
初始化是为另一个目的推荐的（Hewitt，2021，以及
Transformers 的 `resize_token_embeddings` 的默认值）：它防止新行
劫持 softmax，而它在这里做到了这一点。它对
新词元本身什么也不做。分解起步更好，因为新
词元的 logit 是其片段 logit 的均值（该恒等式成立到
bf16 舍入），而这恰好在片段很可能出现的地方很高，
也就是在印地语上。尽管如此，1.48 每字节比特仍远离对照的 0.62。
模型从未把新词元当作输入读过，它们的行只是
一个猜测。

### 继续训练（Continued Training）
:label:`subsec_lm_tok_ext_train`

在印地语上训练决定新行能否被学会。每个
扩展实验臂和对照都训练 150 步，每步 8 条长度为 1,024
词元的序列，分两个阶段，这是词表扩展的通常配方。在
前 50 步只有新行训练，学习率很高，为
$3 \times 10^{-3}$，而模型其余部分，包括共享矩阵的旧行，被冻结；对照没有新行，因此它等待。
然后每个参数以 $10^{-5}$ 的低速率训练 100 步。每个
阶段在 10 步上预热（warmup），并沿余弦衰减，使用 AdamW。

低的主体学习率（body rate）来自已发布基座模型是什么。它在
预训练结束时学习率已衰减到接近零，而再次提高
速率，在 8,192 个词元的小批量上，可能把它从结束处移开。一个因此变差的对照会让扩展
实验臂显得更好，因此主体学习率是对照——它
没有新东西可学——在印地语和英语上仍停在起点的最大速率。第一阶段的
速率是新行达到
最低印地语损失的那个。两者都是在既不在
训练池也不在评估集中的印地语文档上选定的，因此没有报告的数字是在它们上面调出来的。

所有实验臂读取同样的文档。扩展实验臂对它们需要更少的词元，因此在 150 步里它读到的印地语文本比对照更多。
权重以 fp32 存放，以 bf16 运算。梯度检查点（gradient checkpointing）以及
按 1,024 个位置分块计算的损失，使
$8{,}192 \times 155{,}765$ 的 logit 矩阵从不一次存在，并且
一次运行装进一块 GPU 的大约 14 GB。

```{.python .input #tokenizers-extend-train-def}
%%tab pytorch
def hindi_docs_for(tok, n_tokens):
    """The first Hindi training documents whose tokens under tok reach
    n_tokens."""
    k, n = 0, 0
    for ids in d2l._doc_token_ids(tok, HI_TRAIN[:5000]):
        k, n = k + 1, n + len(ids) + 1
        if n >= n_tokens:
            return HI_TRAIN[:k]
    raise ValueError('too few Hindi documents for the training pool')

def chunk_ce(h, W, y):
    """Summed cross-entropy of one chunk of positions; checkpointed, so
    its logits are recomputed in the backward pass, never stored."""
    with torch.autocast(h.device.type, dtype=torch.bfloat16,
                        enabled=h.device.type == 'cuda'):
        z = h @ W.T
    return F.cross_entropy(z.float(), y, reduction='sum')

def phase_lr(step):
    """(first phase?, learning rate) at step: the new rows alone at
    embed_lr for the first embed_steps steps, then every parameter at lr;
    each phase warms up over warmup steps and decays by a cosine."""
    E = EXT_TRAIN
    first = step < E['embed_steps']
    s, n = ((step, E['embed_steps']) if first else
            (step - E['embed_steps'], E['steps'] - E['embed_steps']))
    sched = d2l.ProxyCfg(1, 1, 1, warmup_frac=E['warmup'] / n,
                         final_lr_frac=E['final_lr_frac'])
    return first, (E['embed_lr'] if first else E['lr']) * d2l._lr_at(
        s, n, sched)

def train_ext(arm, seed, docs):
    """Continued training of one arm on docs: the new rows alone (body and
    old rows frozen; the control has none, so it waits), then everything
    at a low rate. Returns the Hindi curve, English before and after, the
    batch losses (None while the control waits) and the cost."""
    E = EXT_TRAIN
    model, tok = d2l.load_hf(EXT_MODEL, dtype=torch.float32)
    n_old = len(tok)
    if arm != 'control':
        model, tok = d2l.extend_vocab(model, tok, NEW, init=arm, seed=seed)
    eos = d2l._lm_boundary_id(tok)
    pool = np.array([i for ids in d2l._doc_token_ids(tok, docs)
                     for i in ids + [eos]], dtype=np.uint32)
    stream = d2l._ProxyStream({'hi': pool}, {'hi': 1.0}, E['steps'] * E[
        'batch'] * E['seq_len'], E['seq_len'], E['batch'], seed)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False
    W = model.get_output_embeddings().weight
    assert W is model.get_input_embeddings().weight, 'tied embeddings'
    for p in model.parameters():  # first phase: the new rows only
        p.requires_grad_(p is W)
    rows = torch.arange(len(W), device=W.device)[:, None] >= n_old
    hook = W.register_hook(lambda g: g * rows)
    opt = torch.optim.AdamW([W], lr=E['embed_lr'], betas=(0.9, 0.95),
                            weight_decay=0.0)
    curve, losses = [], []
    evaluate = lambda texts: bpb(model.eval(), tok, texts)
    english = {0: evaluate(EN_DOCS)}
    curve.append((0, evaluate(HI_HELD[:E['curve_docs']])))
    tic = time.time()
    for step in range(E['steps']):
        if step == E['embed_steps']:  # second phase: every parameter
            hook.remove()
            for p in model.parameters():
                p.requires_grad_(True)
            opt = torch.optim.AdamW(model.parameters(), lr=E['lr'],
                                    betas=(0.9, 0.95), weight_decay=0.0)
        first, lr = phase_lr(step)
        if first and arm == 'control':  # no new rows to train
            losses.append(None)
        else:
            model.train()
            for g in opt.param_groups:
                g['lr'] = lr
            X = torch.from_numpy(stream.batch(step)[0]).to(model.device)
            total = 0.0
            for Xm in X.split(E['micro_batch']):
                with torch.autocast(X.device.type, dtype=torch.bfloat16,
                                    enabled=X.device.type == 'cuda'):
                    H = model.get_decoder()(
                        input_ids=Xm[:, :-1]).last_hidden_state
                h, y = H.flatten(0, 1), Xm[:, 1:].flatten()
                loss = sum(checkpoint(
                    chunk_ce, h[i:i + E['loss_chunk']], W,
                    y[i:i + E['loss_chunk']], use_reentrant=False)
                    for i in range(0, len(y), E['loss_chunk'])) / (
                        X.shape[0] * E['seq_len'])
                loss.backward()
                total += loss.item()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            opt.zero_grad(set_to_none=True)
            losses.append(round(total, 4))
        if step + 1 in E['eval_at']:
            curve.append((step + 1, evaluate(HI_HELD[:E['curve_docs']])))
    english[E['steps']] = evaluate(EN_DOCS)
    out = dict(arm=arm, seed=seed, curve=curve, english=english,
               losses=losses, seconds=time.time() - tic,
               train_tokens=len(pool), peak=d2l.lm_peak())
    del model, opt
    d2l.lm_free()
    return out
```

八次运行，四个实验臂各有两个数据顺序随机种子，除非重新生成，否则从
已登记结果读取。印地语每字节比特沿训练在 100 篇留出文档上以 fp32 测量，因此它在第 0 步的值
与上表略有不同；英语在训练前后于 200
篇英语文档上测量。

```{.python .input #tokenizers-extend-train}
%%tab pytorch
if 'tok-extend' in RERUN:
    docs = hindi_docs_for(QWEN, EXT_TRAIN['pool_tokens'])
    runs = []
    for arm in ('control', 'random', 'mean', 'decomp'):
        for seed in EXT_TRAIN['seeds']:
            runs.append(train_ext(arm, seed, docs))
            r = runs[-1]
            say(f'{arm}, seed {seed}: Hindi bits per byte '
                + ' -> '.join(f'{v:.3f}' for _, v in r['curve'])
                + f', {r["seconds"]:.0f} s, {r["peak"]}')
    TOKEXT = dict(schema='d2l-tok-extend/1', tier=TIER, model=EXT_MODEL,
                  revision=d2l.HF_REVISIONS[EXT_MODEL], config=EXT_TRAIN,
                  n_eval=N_EXT, new_pieces=NEW, n_docs=len(docs),
                  step0=STEP0, runs=runs)
    TOKEXT = json.loads(json.dumps(TOKEXT))
    d2l.lm_save_rerun('tok-extend.json', lambda p: write_json(p, TOKEXT))
elif RESULTS is None:
    raise KeyError(f'{RES_KEY} is not registered: regenerate it with '
                   'D2L_RERUN=1, upload and register it')
else:
    TOKEXT = RESULTS['tok-extend']
assert TOKEXT['new_pieces'] == NEW, 'the new pieces differ from the runs'
assert {k: TOKEXT[k] for k in ('tier', 'model', 'revision', 'config')} == (
    json.loads(json.dumps(dict(tier=TIER, model=EXT_MODEL, config=EXT_TRAIN,
                               revision=d2l.HF_REVISIONS[EXT_MODEL])))), (
    'the registered runs used another model or configuration')
ARMS = ('control', 'random', 'mean', 'decomp')
steps = [s for s, _ in TOKEXT['runs'][0]['curve']]
curves = {a: np.array([[v for _, v in r['curve']] for r in TOKEXT['runs']
                       if r['arm'] == a]) for a in ARMS}
say(f'continued training on Hindi {TIER_EXT}')
say(pd.DataFrame({a: dict(zip(steps, c.mean(0))) for a, c in
                  curves.items()}).round(3).rename_axis('step'))
say(pd.DataFrame([dict(arm=r['arm'], seed=r['seed'], **{
    f'English bpb, step {s}': v for s, v in r['english'].items()})
    for r in TOKEXT['runs']]).round(3).to_string(index=False))
d2l.plot_intervals(steps, {a: (c.mean(0), c.min(0), c.max(0))
                           for a, c in curves.items()}, 'step',
                   'Hindi bits per byte', kind='band',
                   marks={'seeds': ('.', {a: (np.tile(steps, len(c)),
                                              c.ravel())
                                          for a, c in curves.items()})})
```

对照保持平坦，从 0.627 到 0.626 每字节比特，因此该配方
做了它被选来做的事。扩展实验臂在
第一阶段迅速改进，初始化之间的差距从第 0 步的
0.5 到 1.4 每字节比特缩小到第 150 步至多 0.2。分解
始终最好，结束于 0.85。均值在
25 步内超过随机，结束于 0.92，对照 1.03。一个说得通的理由是，随机
行是模型从未到过的区域里的小向量，而
均值行一旦训练把它们拉开，就从旧行之间起步。
英语几乎不动，从 0.822 到至多 0.832。

然而没有一个扩展实验臂达到对照。在 150 步、1.2
百万词元之后，最好的仍高出大约 0.2 每字节比特。在
这一预算下，扩展把印地语所需词元减半，并在预测上失去五分之一比特每字节。已发表的扩展
在多得多的文本上继续训练，常常是数十亿词元，而扩展后的模型需要多久才能赶上，是 150 步无法
说明的。新词元的数目并不是好处。好处是每字节更少的
词元，并且它只有在模型学会使用它们之后才到达模型。

### 字节补丁（Byte Patches）
:label:`subsec_lm_tok_patches`

本节的每一个分词器都在模型看到任何数据之前，一次性做出压缩决定，而扩展实验表明这一
决定有多难再改。Byte Latent Transformer（Pagnoni 及其
同事，2024）把决定移进模型。一个小型字节级
模型预测下一个字节，并且每当其
预测变得不确定时就开始一个新的*补丁*（patch），因此可预测的段落成为长
补丁，令人惊讶的成为短补丁。下面的玩具只模仿
边界规则，用一个在印地语文本上训练的字符三元语法（trigram）模型：当下一字符的熵（entropy）跳升时，补丁结束。它比较
补丁长度与词元长度，二者都以 UTF-8 字节计，因为
字节级词元可以是字符的一部分。它并不说明
模型从这样的补丁能学得多好。

```{.python .input #tokenizers-patches}
%%tab pytorch
text = ''.join(HI_TRAIN[:2000])
nxt = collections.defaultdict(collections.Counter)
for a, b, c in zip(text, text[1:], text[2:]):
    nxt[a + b][c] += 1
def entropy(ctx):
    n = np.array(list(nxt[ctx].values()), float)
    return float(-(n / n.sum() * np.log2(n / n.sum())).sum()) if len(n) else 8.
para = next(p for t in HI_HELD for p in t.split('\n') if len(p) > 300)
H = np.array([entropy(para[i - 2:i]) for i in range(2, len(para))])
cuts = [0] + [i + 2 for i in range(1, len(H)) if H[i] > H[i - 1] + 0.5]
patches = [len(para[a:b].encode()) for a, b in zip(cuts, cuts[1:]
                                                   + [len(para)])]
toks = {k: [len(VB[k][i]) for i in
            d2l._doc_token_ids(TOKENIZERS[k], [para])[0]]
        for k in ('Qwen3', 'Qwen3.5', 'reference')}
say(f'UTF-8 bytes per patch and per token, one Hindi paragraph of '
    f'{len(para.encode()):,} bytes')
say(pd.DataFrame({'entropy patches': pd.Series(patches).describe(),
                  **{f'{k} tokens': pd.Series(v).describe()
                     for k, v in toks.items()}}).round(2))
```

在一段 1,092 字节的段落上，熵规则做出 134 个平均
8.15 字节的补丁，对照 Qwen3 词元的 2.94 字节，以及
在英语上训练的参考分词器的 2.53 字节。Qwen3.5 的
分词器碰巧把该段落做成恰好 134 个词元，这是
巧合。即便一个带手设阈值的三元语法模型，也能产生与 Qwen3.5 词元一样长的单位。一个
学到的版本是否在同等计算下匹敌经过分词的模型，如 BLT 的
作者所报告，是我们在此引用而不检验的主张。

## 参考分词器及其分片（The Reference Tokenizer and Its Shards）
:label:`subsec_lm_tok_reference`

本部分其余内容中训练的每一个模型都通过一个
分词器读取文本，而下一章从只写一次的词元文件读取该文本。事后更改其中任何一个都意味着重训建立在它们之上的每一个模型，因此我们在这里、在 :numref:`tab_lm_tok_shard_format` 中固定二者，并检验
它们。参考分词器是字节级 BPE，因此任何字符串都能
在没有未知词元（unknown token）的情况下被编码。它有 32,768 个片段，是英语代价曲线平坦部分中的一个 2 的幂。它归一化到 NFC，
仅此而已，使用带单个数字的 Qwen3 切分规则，并把最前面的 32 个编号留给特殊词元。只有 `<|endoftext|>`，编号 0，出现在
预训练中，位于每篇文档的末尾。没有
序列开始（beginning-of-sequence，BOS）词元：一篇文档的结束就是下一篇开始所处的上下文。该分词器在打乱后的训练流的前 80,000
篇文档上训练，这些文档与验证集没有共同文档。我们拒绝的替代方案，GPT-2 的分词器，会
给参考模型一个大 53% 的嵌入矩阵、按频率切开的数字，以及对空白并不更好的处理。

有一条规则容易弄错：文档内部的特殊词元字符串是
文本。一篇关于分词器的网页可能包含字符
`<|endoftext|>`。若分词器把它们匹配为特殊编号，
文档会在中间结束，模型会学到该
字符串结束文档。已发布的分词器在这里不同；例如 Qwen3 的
会在普通文本内部匹配诸如 `<think>` 的追加词元。

:参考分词器及其分片（规范性；下一章读取它们）。
:label:`tab_lm_tok_shard_format`

| 字段 | 值 |
|---|---|
| 分词器 | 字节级 BPE，32,768 个片段，NFC，单个数字，无 BOS |
| 特殊编号 | 0 文本结束（end of sequence，EOS；每篇文档之后），1 填充（padding），2 与 3 对话轮次分隔符，4–31 保留 |
| `.bin` | 小端（little-endian）编号，至多 65,536 个编号时为 `uint16`，否则为 `uint32` |
| `.idx` | `uint32` 偏移（offset），每篇文档一个再加上词元计数；文档 $i$ 是编号 `offsets[i]` 到 `offsets[i+1]`，包含其收尾 EOS |
| `.meta.parquet` | `doc_id`、`n_tokens`，然后是 `url`、`dump`、`bucket`、`edu_score`、`int_score`、`gpt2_tokens`、`src_file`、`src_row` |
| `manifest.json` | `d2l-corpus/1`：来源、阶段、分词器哈希（hash）、格式、划分 |

`r2_tokenizer` 下载已提交的 `tokenizer.json`，对照库中记录的值检查其 SHA-256，并为 Transformers 包装它，
EOS 编号为 0，填充编号为 1，无 BOS，并且文本中的特殊字符串按文本编码。包装器是 `PreTrainedTokenizerFast`，Transformers 5
把它报告为 `TokenizersBackend`。哈希检查防范一种安静的
失败：一个检查点（checkpoint）若配上大小相同但不同的分词器文件，会在没有任何错误的情况下运行并产生胡话。

```{.python .input #tokenizers-r2-tok-def}
%%tab pytorch
#@save
R2_TOKENIZER_SHA256 = (  # of lm-r2-tokenizer-v1 (tools/build_r2_shards.py)
    'b1b4b45c36aac256ae4f4bd5e5fd595395242fc6949299cb0e2e25d2a5a656e3')

#@save
def r2_tokenizer(raw=False):
    """The reference tokenizer (artifact lm-r2-tokenizer-v1; its file is
    checked against R2_TOKENIZER_SHA256): a Transformers
    PreTrainedTokenizerFast with EOS <|endoftext|> = 0, pad <|pad|> = 1,
    no BOS, and special-token strings in text encoded as text; raw=True
    gives the tokenizers.Tokenizer itself."""
    if 'lm-r2-tokenizer-v1' not in d2l.DATA_HUB or not d2l.R2_TOKENIZER_SHA256:
        raise KeyError('lm-r2-tokenizer-v1 is not registered yet: it is '
                       'built by tools/build_r2_shards.py')
    return d2l._r2_from_file(d2l.download_keyed('lm-r2-tokenizer-v1'),
                             raw=raw, sha256=d2l.R2_TOKENIZER_SHA256)
```

分词器能否从其记录的输入重建？该单元检查
包装器的约定，解码训练分片的前 80,000 篇文档，用参考特殊词元在它们上面训练 `train_hf_bpe`，
对结果做哈希，并让文本经分词器往返。

```{.python .input #tokenizers-r2-retrain}
%%tab pytorch
say(type(R2).__name__, f'| {len(R2):,} ids | eos {R2.eos_token_id} | '
    f'bos {R2.bos_token_id} | pad {R2.pad_token_id} | SHA-256 '
    f'{d2l.R2_TOKENIZER_SHA256[:16]}...')
assert R2.eos_token_id == 0 and R2.bos_token_id is None
assert d2l._lm_boundary_id(R2) == 0 and len(R2) == R2_VOCAB
assert R2.encode('a b', add_special_tokens=False) == R2(
    'a b', add_special_tokens=False)['input_ids'] == R2_RAW.encode('a b').ids
SPECIAL_TEXT = ('A page about chat templates: <|endoftext|> ends a document, '
                '<|pad|> pads a batch, <|im_start|> and <|im_end|> wrap a '
                'turn.')
ids = R2.encode(SPECIAL_TEXT, add_special_tokens=False)
assert min(ids) >= 32 and R2.decode(ids) == SPECIAL_TEXT
say(f'special strings in text: {len(ids)} ordinary tokens, none below 32')

assert SHARDS.n_docs >= N_TOK_DOCS
tic = time.time()
DOCS = R2_RAW.decode_batch([SHARDS.doc(i)[:-1].tolist()
                            for i in range(N_TOK_DOCS)])
retrained = d2l.train_hf_bpe(DOCS, R2_VOCAB, d2l.R2_SPECIALS)
sha = hashlib.sha256(retrained.to_str(pretty=False).encode()).hexdigest()
say(f'retrained on the first {N_TOK_DOCS:,} training documents '
    f'({sum(map(len, DOCS)) / 1e6:.0f}M characters) in '
    f'{time.time() - tic:.0f} s: SHA-256 {sha[:16]}...',
    'equal to the committed file' if sha == d2l.R2_TOKENIZER_SHA256
    else 'DIFFERENT')
assert sha == d2l.R2_TOKENIZER_SHA256
texts = [r['text'] for r in VAL_TEXT[:10_000]]
assert R2_RAW.decode_batch([e.ids for e in R2_RAW.encode_batch(
    texts, add_special_tokens=False)]) == texts
assert [e.ids for e in R2_RAW.encode_batch(DOCS[:10_000])] == [
    SHARDS.doc(i)[:-1].tolist() for i in range(min(10_000, N_TOK_DOCS))]
meta = SHARDS.meta(0).iloc[:N_TOK_DOCS]
ratio = (meta.n_tokens - 1).sum() / meta.gpt2_tokens.sum()
say(f'round trips: {len(texts):,} validation texts and '
    f'{min(10_000, N_TOK_DOCS):,} training documents; reference tokens '
    f'per GPT-2 token: {ratio:.3f}')
del DOCS, retrained
```

在 3.78 亿个字符上重训，逐字节复现已提交的文件，因此分词器是记录下来的数据和代码的函数，而不是
某一次幸运运行的函数。提到全部四个特殊词元的句子
编码成 46 个普通词元，没有一个低于编号 32，并解码回
原样。在训练文档上，参考分词器对 GPT-2 的每一个词元需要 1.010 个词元。

词元文件固定词元如何存储。`write_shards` 把每篇
文档变成其编号后接一个 EOS，并把文档追加到一个分片，
直到它至少持有 `shard_tokens` 个词元。它只在
文档边界关闭分片，因此没有文档跨越两个分片。每个分片是三个
文件：`.bin` 存放原始小端编号，当每个编号
装进 16 位时为 `uint16`，否则为 `uint32`；`.idx` 存放每篇
文档的偏移，使从一个偏移到下一个的范围就是
带其收尾 EOS 的文档；以及 `.meta.parquet`，每篇
文档一行，供审计。
`manifest.json` 记录来源、处理阶段、
分词器的哈希和格式。`TokenShards` 通过内存映射（memory map）读取它们。它按全局索引找到文档，按全局
位置找到词元范围，跨越分片边界，而其 `verify` 重算每一个哈希，
并检查 EOS 结束每篇文档且不出现在别处。

```{.python .input #tokenizers-shards-def}
%%tab pytorch
#@save
def write_shards(docs, tokenizer, out_dir, split, shard_tokens=100_000_000,
                 eos_id=None, meta_fn=None, manifest=None, *, batch_docs=1000,
                 max_shards=None):
    """Tokenize documents into shards out_dir/{split}-{k:05d}.bin|.idx|
    .meta.parquet and return the split's manifest entry. docs yields
    (doc_id, text) or (doc_id, text, meta); each document becomes its ids
    and one EOS (eos_id, default the tokenizer's <|endoftext|>); special
    strings in a text stay text, and a special id inside a document is an
    error. A shard closes at the first document boundary at or after
    shard_tokens; ids are uint16 for vocabularies up to 65,536, else uint32.
    meta_fn(doc_id, text, meta) gives a document's extra meta columns
    (default: meta itself). With max_shards, writing stops when that many
    shards are closed (the rest of docs is not read). The entry is stored
    in manifest (a CorpusManifest, created if None), which is saved as
    out_dir/manifest.json."""
    import itertools
    os.makedirs(out_dir, exist_ok=True)
    vocab, eos, special = d2l._tok_info(tokenizer)
    eos = eos if eos_id is None else eos_id
    if eos is None:
        raise ValueError('the tokenizer has no <|endoftext|>: pass eos_id')
    dtype = np.dtype('uint16' if vocab <= 2**16 else 'uint32')
    special = np.array(sorted(special | {eos}), dtype=np.int64)
    shards, w, docs = [], None, iter(docs)
    while (len(shards) != max_shards
           and (batch := list(itertools.islice(docs, batch_docs)))):
        batch = [(d[0], d[1], d[2] if len(d) > 2 else None) for d in batch]
        for (doc_id, text, meta), ids in zip(
                batch, d2l._doc_token_ids(tokenizer, [b[1] for b in batch])):
            ids = np.asarray(ids, dtype=np.int64)
            bad = np.isin(ids, special)
            if bad.any():
                raise ValueError(f'document {doc_id}: special id '
                                 f'{int(ids[bad][0])} inside the text')
            if w is None:
                w = d2l._ShardWriter(out_dir, f'{split}-{len(shards):05d}',
                                     dtype)
            extra = meta_fn(doc_id, text, meta) if meta_fn else (meta or {})
            w.add(doc_id, np.append(ids, eos).astype(dtype), extra)
            if w.n_tokens >= shard_tokens:
                shards.append(w.close())
                w = None
                if len(shards) == max_shards:
                    break
    if w is not None:
        shards.append(w.close())
    entry = dict(n_tokens=sum(s['n_tokens'] for s in shards),
                 n_docs=sum(s['n_docs'] for s in shards), shards=shards)
    manifest = manifest or d2l.CorpusManifest(os.path.basename(
        os.path.normpath(out_dir)))
    manifest.splits = dict(manifest.splits or {}, **{split: entry})
    fmt = dict(dtype=dtype.name, eos_id=int(eos), endianness='little',
               doc_end='eos', idx_dtype='uint32',
               meta_required=['doc_id', 'n_tokens'])
    if manifest.format not in (None, fmt):
        raise ValueError(f'manifest format {manifest.format} != {fmt}')
    manifest.format = fmt
    manifest.tokenizer = manifest.tokenizer or dict(vocab_size=vocab)
    manifest.save(os.path.join(out_dir, 'manifest.json'))
    return entry

#@save
class TokenShards:
    """Read-only access to a shard set written by write_shards: documents
    by global index, token ranges by global position, per-shard meta, and
    verify(), which recomputes every file's SHA-256 and the EOS and offset
    invariants. max_tokens keeps the smallest prefix of shards holding at
    least that many tokens; fetch=True downloads missing files from the
    manifest's url and checks sha1 and SHA-256. A pickled copy (a data
    loader's worker) carries no memory maps; it opens its own."""
    def __init__(self, root, split='train', fetch=False, max_tokens=None):
        self.root, self.split, self.fetch = root, split, fetch
        with open(os.path.join(root, 'manifest.json'), encoding='utf-8') as f:
            self.manifest = json.load(f)
        shards = self.manifest['splits'][split]['shards']
        if max_tokens is not None:
            total = np.cumsum([s['n_tokens'] for s in shards])
            shards = shards[:int(np.searchsorted(total, max_tokens)) + 1]
        self.shards = shards
        fmt = self.manifest['format']
        self.dtype = np.dtype(fmt['dtype']).newbyteorder('<')
        self.eos_id = fmt['eos_id']
        self.vocab_size = (self.manifest.get('tokenizer') or {}).get(
            'vocab_size')
        self._docs = np.cumsum([0] + [s['n_docs'] for s in shards])
        self._toks = np.cumsum([0] + [s['n_tokens'] for s in shards])
        self.n_docs, self.n_tokens = int(self._docs[-1]), int(self._toks[-1])
        self.n_shards = len(shards)
        self._mm, self._idx = {}, {}

    def __getstate__(self):  # a worker process reopens the memory maps
        return dict(self.__dict__, _mm={})

    def _path(self, k, ext):
        s = self.shards[k]
        path = os.path.join(self.root, s['file'] + d2l._SHARD_EXT[ext])
        if not os.path.exists(path):
            if not self.fetch or 'url' not in s:
                raise FileNotFoundError(path)
            d2l._fetch_shard_file(s, ext, path)
        return path

    def shard(self, k):
        if k not in self._mm:
            self._mm[k] = np.memmap(self._path(k, 'bin'), dtype=self.dtype,
                                    mode='r')
        return self._mm[k]

    def offsets(self, k):
        if k not in self._idx:
            self._idx[k] = np.fromfile(self._path(k, 'idx'), dtype='<u4')
        return self._idx[k]

    def locate(self, i):
        """(shard, document within it, offset of its first token there)."""
        if not 0 <= i < self.n_docs:
            raise IndexError(i)
        k = int(np.searchsorted(self._docs, i, side='right')) - 1
        j = i - int(self._docs[k])
        return k, j, int(self.offsets(k)[j])

    def locate_token(self, t):
        """(shard, position within it) of global token position t."""
        if not 0 <= t < self.n_tokens:
            raise IndexError(t)
        k = int(np.searchsorted(self._toks, t, side='right')) - 1
        return k, t - int(self._toks[k])

    def doc(self, i):
        k, j, a = self.locate(i)
        return np.asarray(self.shard(k)[a:self.offsets(k)[j + 1]],
                          dtype=np.int32)

    def iter_docs(self, start=0):
        for i in range(start, self.n_docs):
            yield i, self.doc(i)

    def read(self, start, n):
        """n tokens from global position start, across shard boundaries."""
        if start < 0 or start + n > self.n_tokens:
            raise IndexError((start, n))
        out = []
        while n > 0:
            k, a = self.locate_token(start)
            take = min(n, self.shards[k]['n_tokens'] - a)
            out.append(np.asarray(self.shard(k)[a:a + take], dtype=np.int32))
            start, n = start + take, n - take
        return np.concatenate(out) if out else np.zeros(0, dtype=np.int32)

    def meta(self, k):
        return pd.read_parquet(self._path(k, 'meta'))

    def verify(self):
        """Recompute every file's SHA-256 and check that offsets start at 0,
        increase and end at the shard's token count, that EOS ends every
        document and occurs nowhere else, and that the meta rows match."""
        for k, s in enumerate(self.shards):
            for ext in d2l._SHARD_EXT:
                path = self._path(k, ext)
                if d2l._sha256_file(path) != s['sha256'][ext]:
                    raise ValueError(f'{path}: SHA-256 differs from the '
                                     'manifest')
            ids, idx = self.shard(k), self.offsets(k)
            name = s['file']
            if (len(idx) != s['n_docs'] + 1 or idx[0] != 0
                    or idx[-1] != len(ids) or len(ids) != s['n_tokens']
                    or (np.diff(idx.astype(np.int64)) <= 0).any()):
                raise ValueError(f'{name}.idx: offsets do not match the '
                                 'shard')
            if (np.asarray(ids[idx[1:].astype(np.int64) - 1]) != self.eos_id
                    ).any() or int((ids == self.eos_id).sum()) != s['n_docs']:
                raise ValueError(f'{name}.bin: EOS not exactly at the '
                                 'document ends')
            m = self.meta(k)
            if len(m) != s['n_docs'] or (m['n_tokens'].to_numpy()
                                         != np.diff(idx)).any():
                raise ValueError(f'{name}.meta.parquet: rows do not match '
                                 'the offsets')
        return True

#@save
def fwedu_shards(which='100m', fetch=True, max_tokens=None):
    """The reference shards of FineWeb-Edu under the reference tokenizer:
    which='val' (2^23 validation tokens), '100m' (train-00000, 10^8 tokens)
    or '4b' (the 40 training shards, downloaded one by one when first read).
    Each lives in ../data/lm/fwedu-r2-v1/<which>/, extracted on the first
    call (make that call once before starting several processes)."""
    keys = {'val': 'lm-fwedu-val-v1', '100m': 'lm-fwedu-shards-100m-v1',
            '4b': 'lm-fwedu-manifest-4b-v1'}
    if which not in keys:
        raise ValueError(f'which is one of {tuple(keys)}')
    key = keys[which]
    if key not in d2l.DATA_HUB:
        raise KeyError(f'{key} is not registered yet: it is built by '
                       'tools/build_r2_shards.py')
    root = os.path.join('..', 'data', 'lm', 'fwedu-r2-v1', which)
    path, sha1 = d2l.download_keyed(key), d2l.DATA_HUB[key][1]
    stamp = os.path.join(root, '.extracted-' + key)
    old = None
    if os.path.exists(stamp):
        with open(stamp) as f:
            old = f.read()
    if old != sha1:
        shutil.rmtree(root, ignore_errors=True)  # afresh when the
        os.makedirs(root)                        # registered sha1 changes
        if which == '4b':  # the manifest only; shards come when read
            shutil.copyfile(path, os.path.join(root, 'manifest.json'))
        else:
            d2l.extract(path, root)
        with open(stamp, 'w') as f:
            f.write(sha1)
    return d2l.TokenShards(root, 'val' if which == 'val' else 'train',
                           fetch=fetch, max_tokens=max_tokens)
```

下面的检查把 2,000 篇验证文档和特殊词元
句子写入一组临时的小分片，把一切读回并
检验不变量（invariant）。它们用 Qwen3 的
分词器写入同样的文档，其编号需要 32 位，这是下一章对
Qwen3 所走的路径，并且它们核验已登记的分片。续跑游标（resume cursor）对
训练很要紧：`locate(i)` 给出文档 $i$ 的分片和偏移，并且
从那里开始的迭代会从一次被中断的运行停下的地方继续。

```{.python .input #tokenizers-shards-demo}
%%tab pytorch
docs = [(r['doc_id'], r['text']) for r in VAL_TEXT[:2000]]
docs.append(('fixture-special-strings', SPECIAL_TEXT))
with tempfile.TemporaryDirectory() as tmp:
    entry = d2l.write_shards(docs, R2, tmp, 'val', shard_tokens=500_000)
    ts = d2l.TokenShards(tmp, 'val')
    ids = d2l._doc_token_ids(R2, [t for _, t in docs])
    assert ts.n_docs == len(docs) and ts.n_shards > 1
    assert all(np.array_equal(ts.doc(i), ids[i] + [0])
               for i in range(len(docs)))
    for k, s in enumerate(entry['shards']):
        x, idx = np.asarray(ts.shard(k)), ts.offsets(k)
        n = np.diff(idx)
        assert (x == 0).sum() == (x < 32).sum() == s['n_docs']
        assert np.array_equal(idx, np.concatenate([[0], np.cumsum(n)]))
    assert ts.verify()
    i = ts.n_docs // 2 + 1  # a resume cursor
    k, j, off = ts.locate(i)
    first = next(ts.iter_docs(start=i))
    assert first[0] == i and np.array_equal(
        first[1], ts.shard(k)[off:ts.offsets(k)[j + 1]])
    t = entry['shards'][0]['n_tokens'] - 5  # across the first boundary
    assert np.array_equal(ts.read(t, 10), np.concatenate(
        [ts.shard(0)[-5:], ts.shard(1)[:5]]))
    say(f'{ts.n_docs:,} documents, {ts.n_tokens:,} tokens in '
        f'{ts.n_shards} shards; doc {i} is shard {k}, document {j}, '
        f'token {off:,}; meta columns: {list(ts.meta(0).columns)}')
    q = d2l.write_shards(docs[:100] + docs[-1:], QWEN,
                         os.path.join(tmp, 'qwen'), 'val')
    tq = d2l.TokenShards(os.path.join(tmp, 'qwen'), 'val')
    assert tq.dtype == np.uint32 and tq.eos_id == 151643 and tq.verify()
    say(f'Qwen3: {tq.dtype}, EOS {tq.eos_id}, {tq.n_tokens:,} tokens; '
        f'the fixture ends in {tq.doc(tq.n_docs - 1)[-3:].tolist()}')
for name, ts in (('train', SHARDS), ('val', VAL)):
    i = ts.n_docs - 7
    k, j, off = ts.locate(i)  # the resume cursor of document i
    assert np.array_equal(next(ts.iter_docs(start=i))[1], ts.shard(k)[
        off:ts.offsets(k)[j + 1]]) and ts.verify()
    say(f'{name}: {ts.n_docs:,} documents, {ts.n_tokens:,} tokens, '
        f'{ts.n_shards} shard(s), {ts.dtype}, EOS {ts.eos_id}, '
        f'vocabulary {ts.vocab_size:,}; verified')
say(json.dumps(SHARDS.manifest['format']))
```

每个不变量都成立。2,001 篇文档变成 5 个分片中的 2,029,682 个词元，并且在 Qwen3 下该固定样例以其文本然后 EOS 151643 结束。
已登记的训练分片持有 95,793 篇
文档的 100,000,084 个词元，验证集持有 8,390,187 个词元，刚超过 $2^{23}$，
二者都是 `uint16`，并且都已核验。

还剩一项检查，并且很容易跳过。FineWeb-Edu 在每次爬取转储（crawl dump）内部去重，但不跨转储，因此同一页面可以在一个转储下位于
验证集，在另一个转储下位于训练集，而验证
损失于是会部分测量记忆。构建器的 `val_dedup`
阶段去掉了重复训练文档文本
或 URL 的验证文档。剩下的可以用 :numref:`sec_lm_dedup` 在词元编号上的精确 n 元语法（n-gram）匹配来测量：对验证集和训练分片中每一个 50 个词元的窗口做哈希，并在编号本身上确认每一次哈希匹配。

```{.python .input #tokenizers-leakage}
%%tab pytorch
stage = next(s for s in VAL.manifest['stages'] if s['name'] == 'val_dedup')
say(f"val_dedup: {stage['n_in']:,} validation documents in, "
    f"{stage['n_out']:,} out; dropped {stage['drops']}")
N = 50
tic = time.time()
v_ids = np.concatenate([np.asarray(VAL.shard(k)) for k in
                        range(VAL.n_shards)])
t_ids = np.asarray(SHARDS.shard(0))
hv, okv = d2l._rolling_ngram_hashes(v_ids, N, eos=0)
ht, okt = d2l._rolling_ngram_hashes(t_ids, N, eos=0)
t_pos = np.flatnonzero(okt)
order = np.argsort(ht[t_pos], kind='stable')
t_sorted = ht[t_pos][order]
j = np.minimum(np.searchsorted(t_sorted, hv), len(t_sorted) - 1)
starts = np.flatnonzero(okv & (t_sorted[j] == hv))
t_start = t_pos[order[j[starts]]]
span = np.arange(N)
same = (v_ids[starts[:, None] + span] == t_ids[t_start[:, None] + span]
        ).all(1)  # the hash match confirmed on the ids
starts = starts[same]
v_off = np.concatenate([[0], np.cumsum([VAL.shard(k).shape[0]
                                        for k in range(VAL.n_shards)])])
doc_starts = np.concatenate([VAL.offsets(k)[:-1].astype(np.int64)
                             + v_off[k] for k in range(VAL.n_shards)])
hit_doc = np.searchsorted(doc_starts, starts, 'right') - 1
hit_docs = np.unique(hit_doc)
cover = np.zeros(len(v_ids) + 1, np.int64)
np.add.at(cover, starts, 1)
np.add.at(cover, starts + N, -1)
covered = (np.cumsum(cover)[:-1] > 0).sum()
f_docs = len(hit_docs) / VAL.n_docs
say(f'{len(starts):,} validation 50-grams also in train-00000 '
    f'({SHARDS.shards[0]["n_docs"]:,} documents), {time.time() - tic:.0f}'
    f' s: {len(hit_docs):,} of {VAL.n_docs:,} validation documents '
    f'({f_docs:.2%}), {covered / VAL.n_tokens:.3%} of their tokens')
docs_of = collections.defaultdict(set)  # shared span -> its documents
for h, k in zip(hv[starts].tolist(), hit_doc.tolist()):
    docs_of[h].add(k)
first = {h: s for s, h in zip(starts[::-1], hv[starts][::-1].tolist())}
shown = []  # the most shared spans, one per group of documents
for h in sorted(docs_of, key=lambda h: (-len(docs_of[h]), first[h])):
    if not any(docs_of[h] & g for g in shown) and len(shown) < 3:
        shown.append(docs_of[h])
        s = first[h]
        say(f'{len(docs_of[h])} documents: '
            f'{R2_RAW.decode(v_ids[s:s + N].tolist())!r}'[:100])
if f_docs > 0.05:
    say('more than 5% of validation documents overlap: inspect the spans'
        ' above before reading this as boilerplate')
```

在 14,277 个验证候选中，658 个重复了训练文档的文本，
164 个重复了其 URL。去掉它们之后，8,341 篇验证文档中仍有 211 篇
（2.5%）与第一个训练分片共享一段 50 个词元的跨度，
覆盖全部验证词元的大约千分之三。这些共享
跨度，上面以 FineWeb-Edu 文本（ODC-By）打印，是样板文本（boilerplate）：一条出现在四篇文档中的
许可声明、一个演示网站的界面文本、一项
文章指标服务的再利用声明。这一残留是预期之中且很小的。它是
对照四十个训练分片中的一个测量的，而整个训练集
会找到更多同类内容。

本章的工作结束于一份清单（manifest）。它记录下一章
所读取的内容，连同其哈希、其来源和处理阶段，以及
四个产物的大小。

```{.python .input #tokenizers-chapter-manifest}
%%tab pytorch
M = d2l.CorpusManifest.load(os.path.join(SHARDS.root, 'manifest.json'))
say(f'{M.name} ({M.SCHEMA}), SHA-256 {M.sha256()[:16]}...')
src = M.sources[0]
say(pd.DataFrame([{k: src.get(k) for k in ('id', 'uri', 'revision',
                                           'license', 'n_docs')}]))
short = lambda files: ', '.join(f.split('/')[-1][:3] for f in files)
say(f"validation files {short(src['val_files'])}; train scope "
    f"{short(src['train_scope'])}; reserved {short(src['reserved'])}")
say(pd.DataFrame([{k: s.get(k) for k in ('name', 'n_in', 'n_out',
                                         'tokens_out', 'drops')}
                  for s in M.stages]).to_string(index=False))
say('tokenizer:', {k: v for k, v in M.tokenizer.items()
                   if k != 'specials'})
for key in R2_KEYS:
    if key not in d2l.DATA_HUB:
        say(f'{key}: pending')
        continue
    path = d2l.download_keyed(key)
    line = f'{key}: {os.path.getsize(path) / 1e6:,.2f} MB'
    if key == 'lm-fwedu-manifest-4b-v1':  # shards are fetched when read
        with open(path) as f:
            split = json.load(f)['splits']['train']
        gb = sum(s['bytes']['bin'] for s in split['shards']) / 1e9
        line += (f", listing {split['n_tokens']:,} tokens in "
                 f"{len(split['shards'])} shards ({gb:.1f} GB of .bin)")
    say(line)
```

来源是 FineWeb-Edu 在钉扎修订版上的 100 亿词元样本：580 万篇文档，按桶（bucket）分成验证与
训练并打乱。四十个各 $10^8$ 个词元的训练分片
持有 40 亿个词元、8 GB 编号，在首次读取时逐个分片下载。最后一个单元把一次正常构建与已登记
结果比较。

```{.python .input #tokenizers-results}
%%tab pytorch
PARTS = {'tok-lm': TOKLM, 'tok-extend': TOKEXT}
if RERUN:  # the registered file holds both parts
    merged = dict(schema='d2l-tok-results/1', **PARTS)
    d2l.lm_save_rerun(RES_KEY + '.json', lambda p: write_json(p, merged))
    say(f'regenerated: {", ".join(sorted(RERUN))}' + (
      '; the other part is the registered one'
      if len(RERUN) < len(ARTIFACTS) else ''))
else:
    reg = RESULTS['tok-extend']['step0']
    diff = {k: max(abs(STEP0[k][c] - reg[k][c]) for c in
                   ('hindi_bpb', 'belebele_bpb', 'english_bpb'))
            for k in STEP0}
    say('small-LM runs: tokenizers, texts and byte counts equal to the '
        'registered runs')
    if SMALL:
        say('step 0: the small CPU path scores fewer texts than the '
            'registered results; not compared')
    else:
        say('step 0, largest bits-per-byte difference from the registered '
            'values:', {k: round(v, 4) for k, v in diff.items()})
        assert max(diff.values()) < 0.01
```

这些分片就是 :numref:`sec_lm_data_path` 流式送入
参考模型训练的东西。切开它们所用的分词器现在
已冻结，带着它在英语散文上的长处以及在印地语和
代码上的代价，而扩展实验表明一个已训练模型适应新词表有多慢。模型是否应当在读取文本之前就把它切成
词元，是本部分留下未决的问题。

## 小结

分词器是拟合其训练文本的压缩器：以英语为中心的
分词器对印地语和泰语需要英语数倍的词元，而
在该文本中给小语言更多权重会把片段移向它们。一元语法模型用 EM
从前向–后向计数估计的片段概率，替换 BPE 的合并顺序，并带有剪枝；它用
维特比切分，并且可以为子词正则化采样切分。
分词器以每字节比特比较，从不以困惑度比较，并且在 T1
规模，一元语法相对 BPE 把一种语言的每字节比特移动了百分之几，远小于词元计数在语言之间的变化。每字节计算
在压缩弹性等于词表所占参数份额处最低，这有利于更大模型
以及多语言文本使用更大词表。片段可以加到已训练模型上，并且
分解初始化远领先于随机行或均值行，但
在 T1 规模，没有扩展模型在 150 步内达到未扩展模型。
参考分词器（字节级 BPE，32,768 个片段，EOS 0，无 BOS）可从其记录的输入复现，而其经过核验的分片就是
下一章用来训练的东西。

## 练习

1. **相同的每字节比特，不同的困惑度。** 两个模型在一段文本上达到
   相同的每字节比特。模型 A 报告每词元困惑度为 20，
   模型 B 为 40。用 :eqref:`eq_lm_tok_bpb`，哪一个
   分词器每词元覆盖更多字节，相差多少倍？对照
   小节 :numref:`subsec_lm_tok_bpb` 中三个小模型的表检查该
   关系。
   :exlabel:`ex_lm_tok-bpb`

1. **从游标续跑。** 使用 `d2l.fwedu_shards('val')`，选取 100
   个随机文档索引 $i$。对每一个，检查 `locate(i)` 返回一个
   游标，从它出发 `iter_docs(start=i)` 首先给出文档 $i$，并且
   编号与 `doc(i)` 相同。然后在不调用 `verify` 的情况下检查，
   编号 0 恰好出现在验证分片的位置
   `offsets(k)[1:] - 1`。若 `write_shards` 的哪一条性质坏了，每一项检查
   会抓住它？
   :exlabel:`ex_lm_tok-cursor`

1. **更大模型的词表。** 一个模型有
   $A = 7 \times 10^9$ 个非嵌入参数，宽度 $d = 4{,}096$，并且
   嵌入绑定，其分词器的压缩弹性在最优附近约为
   0.08。
    1. 用 :eqref:`eq_lm_tok_vstar` 求 $V^*$。若
       $\varepsilon$ 在二者之间保持 0.08，词表为 32,000 相对 $V^*$ 会多花费多少每字节计算？
    1. 改为假定要紧的代价是内存，即参数的数目，并且嵌入未绑定，因此
       词表贡献 $2Vd$。重做推导。$V^*$
       如何变化？
   :exlabel:`ex_lm_tok-vstar`

1. **EM 从不降低似然。** 证明
   :eqref:`eq_lm_tok_em` 的一轮从不减小 $\sum_w c_w \log P(w)$。把
   $\log P(w)$ 写成 $\log \sum_{\mathbf{s}} q(\mathbf{s}) P(\mathbf{s}) /
   q(\mathbf{s})$，其中 $q$ 是旧
   概率下切分上的后验（posterior），应用 Jensen 不等式（Jensen's inequality），并证明 M 步
   最大化所得下界，而该下界在旧概率处等于旧的
   对数似然。论证在哪里用到了
   每一次切分都是片段概率之积这一事实？
   :exlabel:`ex_lm_tok-em`

1. [code] **切分规则与印地语。** 更改 `R2_SPLIT_REGEX`，使一
   串字母保留其组合标记（用 `[\p{L}\p{M}]+` 代替
   `\p{L}+`），在 $\alpha = 0$ 重训字节级 BPE，并在 Belebele 上测量
   每种语言的溢价。字节级 BPE 的印地语溢价（1.77）与 SentencePiece BPE 的（1.32）之间的差距，
   切分规则解释了多少？还有哪些语言移动，为什么？
   :exlabel:`ex_lm_tok-split`

1. [code] **数字与算术。** 统计你自己一段文字中的数字如何被 GPT-2 的分词器、`o200k_base` 和参考
   分词器切开：同样长度的数字得到多少种不同的切分？然后用 `d2l.score_choices` 在 Qwen3-0.6B-Base 上给 200 道两个三位数的加法打分，在真
   和与三个只在一位数字上与它不同的和之间选择，一次按通常方式书写数字，一次在其数字之间加空格。
   Qwen3 无论哪种方式都把数字单个切开：它的输入改变了什么，
   准确率（accuracy）是否改变？对一个把 12345678 切成 `123|45|678` 的模型，你会预测什么？
   :exlabel:`ex_lm_tok-digits`

1. [code] **多少个新片段？** 用 1,024、4,096
   和 8,192 个新的印地语片段重复扩展，全部使用分解初始化和
   两阶段配方。在运行之前，预测每一种的印地语每词元字节、150 步之后的印地语每字节比特以及英语每字节比特。在这一预算内，更多片段是否总是有帮助？（一块大约 16 GB 的 GPU，大约 15 分钟。）
   :exlabel:`ex_lm_tok-npieces`

1. [code] **一个阶段还是两个。** 把两阶段配方换成单一
   阶段，其中每个参数以 $10^{-4}$ 训练 150 步，这是
   微调（fine-tuning）常用的速率，并使用同样的预热和余弦衰减。运行
   对照和分解实验臂，并每 10 步记录印地语和英语
   每字节比特。在运行之前，预测对照会发生什么，它没有新东西可学。然后比较两种配方下第 150 步分解实验臂与对照之间的差距。哪一种配方使扩展看起来更好，你会信任哪一种
   比较？（一块大约 16 GB 的 GPU，大约 10
   分钟。）
   :exlabel:`ex_lm_tok-onephase`

1. **用合并来扩展。**
   :numref:`subsec_lm_tok_extend` 的扩展把整个片段作为追加词元附加，
   分词器在自己的切分之前匹配它们。改为把
   印地语 BPE 的合并加到 Qwen3 的合并表，使扩展后的
   分词器成为一个每个新片段都由合并建成的 BPE。新合并的顺序以及切分规则必须满足什么，这才能
   工作？比较两个扩展后的分词器如何切开混合印地语
   与英语的文本，例如带有英语产品名的印地语句子，并
   说明你想要哪一种行为。
   :exlabel:`ex_lm_tok-merges`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §20.6]{.kicker}

大规模分词器（Tokenizers at Scale）<br>**一元语法模型 · 溢价 · 每字节比特 · 词表大小 · 扩展 · 分片**
:::
:::

::: {.slide title="在 GPT-2 下，同一段落让印地语花费英语 7.4 倍的词元（The Same Passage Costs Hindi 7.4× English's Tokens Under GPT-2）"}
[问题]{.kicker}

488 段 Belebele 段落的词元，相对英语（即*溢价*）：

| 语言 | GPT-2 | Qwen3 | Qwen3.5 | o200k_base |
|---|---|---|---|---|
| 德语 | 2.14 | 1.56 | 1.31 | 1.31 |
| 印地语 | 7.43 | 4.45 | 2.01 | 1.56 |
| 泰语 | 9.00 | 2.57 | 1.21 | 1.95 |
| 汉语 | 3.20 | 1.06 | 0.95 | 1.28 |

::: {.d2l-note .warn}
溢价为 2 意味着对同一内容要两倍的计算和一半的上下文。
:::
:::

::: {.slide title="学完本组幻灯片你将能够（By the End of This Deck You Can）"}
[目标]{.kicker}

- 训练一元语法分词器：前向–后向、EM、剪枝、维特比；
- 测量溢价，并以每字节比特比较分词器；
- 推导使每字节计算最小的词表大小；
- 给已训练模型添加片段，并在第 0 步检查初始化；
- 陈述参考分词器与分片格式。

**贯穿示例：** Belebele（488 段平行段落，10 种语言）、每种语言 4.5 MB 的 FineWeb-2 切片、Qwen3-0.6B-Base。
:::

::: {.slide title="切开文本是训练前的最后一步（Cutting Text Is the Last Step Before Training）"}
[本节位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 步骤 | 节 |
|---|---|
| 取得文本 | 从网页爬取中抽取文档 |
| 选择文本 | 质量过滤 |
| | 去重与去污染 |
| 混合文本 | 数据混合 |
| 生成文本 | 合成与改写数据 |
| 切开文本 | **大规模分词器** |
:::

::: {.col .narrow}
- **此处：** 词表、其代价，以及下一章的词元文件。
- **跳过：** BPE 合并规则（已经构建）、无分词器模型。
:::
:::
:::

::: {.slide title="一元语法模型给切分打分；BPE 重放合并（The Unigram Model Scores Segmentations; BPE Replays Merges）"}
[一元语法模型]{.kicker}

片段 $x$ 带有概率 $p(x)$；词 $w$ 有切分
$\mathbf{s} = (x_1, \ldots, x_k)$：

$$P(\mathbf{s}) = \prod_{m} p(x_m), \qquad P(w) = \sum_{\mathbf{s}} P(\mathbf{s})$$

**词格：** 位置 $0..n$ 是节点，对每个片段
$w_{i:j}$ 有一条边 $i \to j$；一条路径就是一次切分。

| `▁sports` 的路径 | 对数概率 |
|---|---|
| `▁s` · `port` · `s` | −18.5 |
| `▁sp` · `ort` · `s` | −19.3 |
:::

::: {.slide title="前向–后向给出期望计数；EM 再归一化它们（Forward-Backward Gives Expected Counts; EM Renormalizes Them）"}
[训练]{.kicker}

$$f_j = \sum_{i<j} f_i\, p(w_{i:j}), \qquad g_i = \sum_{j>i} p(w_{i:j})\, g_j, \qquad P(w) = f_n$$

$$N_x = \sum_w c_w \sum_{w_{i:j} = x} \frac{f_i\, p(w_{i:j})\, g_j}{P(w)}, \qquad p_{\textrm{new}}(x) = \frac{N_x}{\sum_y N_y}$$

- E 步：每个片段的期望使用次数；M 步：拉格朗日给出计数 / 总和。
- 剪枝：去掉那些去掉后损失似然最少的片段，每轮保留 80%。
- 维特比：把 $\sum$ 换成 $\max$。
:::

::: {.slide title="每一步都对照穷举检查（Every Step Checks Against Brute Force）"}
[检查]{.kicker}

| 检查 | 结果 |
|---|---|
| 前向–后向对照全部切分（200 个字符串） | 相等到 $10^{-14}$ |
| EM 对数似然，6 轮 | 每轮上升 |
| 我们的维特比在 SentencePiece 的片段上，1,000 行 | 1,000 行相同 |
| 我们的训练器对照 SentencePiece，4,096 个片段 | 75% 共享 |

::: {.d2l-note .warn}
SentencePiece 的默认 `nmt_nfkc` 改写文本：x² → x2，ﬁ → fi，
ＡＢＣ → ABC。自己归一化到 NFC 并传入 `identity`。
:::
:::

::: {.slide title="采样切分使词每次看起来都不同（Sampling Segmentations Makes Words Look Different Each Time）"}
[子词正则化]{.kicker}

以概率 $\propto P(\mathbf{s})^{\beta}$ 抽取 $\mathbf{s}$：
$\beta = 0$ 均匀，$\beta \to \infty$ 维特比。

| | 切分（一行 FineWeb-Edu，ODC-By） |
|---|---|
| 维特比 | `▁computer ▁scientists ▁have ▁release d ▁over ▁three` |
| 样本 | `▁ com p u ter ▁scientists ▁have ▁ r e l e a s ed ▁ over ▁three` |
| 样本 | `▁computer ▁scientists ▁have ▁release d ▁over ▁t h r e e` |

::: {.d2l-note}
每次读到一个句子都在一次新样本上训练：模型必须
认出一个词，无论它被怎样切开。
:::
:::

::: {.slide title="检查：β = 0.2 有多经常偏好 ▁s·port·s？（Check: How Often Does β = 0.2 Prefer ▁s·port·s?）"}
[检查]{.kicker}

`▁s|port|s` 的对数概率为 −18.5，`▁sp|ort|s` 为 −19.3。维特比总是
挑选第一条。在 $\beta = 0.2$ 时，它被采样的次数比
第二条多多少？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 概率之比为 $e^{0.8} \approx 2.2$；升到
$\beta = 0.2$ 次幂后为 $e^{0.16} \approx 1.17$。几乎是抛硬币，这就是
为什么 0.2 处的样本看起来如此参差。
:::
:::
:::

::: {.slide title="分词器的训练文本决定每种语言的溢价（A Tokenizer's Training Text Decides Each Language's Premium）"}
[语言加权]{.kicker}

字节级 BPE，16,384 个片段，语言按 FineWeb-2 文档计数 $n_i$ 以 $\propto n_i^{\alpha}$ 加权（英语：德语的计数）：

| | $\alpha = 1$ | $\alpha = 0.3$ | $\alpha = 0$ |
|---|---|---|---|
| 天城文片段 | 93 | 399 | 574 |
| 印地语溢价 | 2.42 | 1.91 | 1.77 |
| 斯瓦希里语溢价 | 1.88 | 1.34 | 1.04 |
| 俄语溢价 | 1.30 | 1.38 | 1.42 |

::: {.d2l-note}
固定词表在各语言之间划分。切分规则 `\p{L}+`
还在任何合并之前把 हिन्दी 切成 ह·िन·्द·ी。
:::
:::

::: {.slide title="以每字节比特比较分词器，从不以困惑度（Compare Tokenizers in Bits per Byte, Never in Perplexity）"}
[公平的度量]{.kicker}

$L$：每词元损失（奈特），$\bar b$：每词元字节。

$$\textrm{bpb} = \frac{L}{\bar b \ln 2}$$

在同样 45 MB 上的小型语言模型，100 篇留出文档：

| 分词器 | 困惑度 | 字节/词元 | 每字节比特 |
|---|---|---|---|
| SP 一元语法 | 214 | 3.99 | 1.94 |
| SP BPE | 218 | 4.01 | 1.94 |
| HF 字节级 BPE | 243 | 4.00 | 1.98 |
:::

::: {.slide title="一元语法相对 BPE 至多把一种语言的每字节比特移动 3.6%（Unigram vs BPE Moves a Language's Bits per Byte by at Most 3.6%）"}
[T1 规模的结果：7.3M 参数语言模型，在 45 MB 上训练一轮]{.kicker}

| | 结果 |
|---|---|
| 一元语法 − BPE，10 种语言的平均 | +0.002 每字节比特 [0.000, 0.004] |
| SentencePiece − 字节级 BPE | 大约 −0.02 每字节比特 |
| 最大的一元语法/BPE 效应，一种语言 | 其每字节比特的 3.6%（泰语） |
| 一种分词器下语言之间的溢价跨度 | 1.5× 到 1.8× |
| 印地语溢价，字节级对照 SentencePiece BPE | 1.77 对 1.32 |

::: {.d2l-note}
在这一规模，分词器决定一种语言花费多少词元，远多于决定它被预测得有多好。
:::
:::

::: {.slide title="最佳词表使压缩收益与 softmax 份额相等（The Best Vocabulary Equates Compression Gain and Softmax Share）"}
[词表大小]{.kicker}

$A$：非嵌入参数，$d$：宽度，绑定嵌入。

$$C(V) = \frac{6\,(A + Vd)}{\bar b(V)} \ \text{每字节浮点运算}$$

$$\frac{d \log C}{d \log V} = \underbrace{\frac{Vd}{A + Vd}}_{s(V)} - \underbrace{\frac{d \log \bar b}{d \log V}}_{\varepsilon(V)} = 0 \;\Rightarrow\; \boxed{V^* = \frac{\varepsilon}{1-\varepsilon}\cdot\frac{A}{d}}$$

更大的模型和多语言文本（更大的 $\varepsilon$）需要更大的
词表。
:::

::: {.slide title="测量：英语大约需要 27K 个片段，十种语言大约 51K（Measured: English Wants About 27K Pieces, Ten Languages About 51K）"}
[在留出文本上测量]{.kicker}

一个 65,536 个片段的 BPE 切到其前 $V$ 个编号；$s(V)$ 在 $d = 1{,}024$，
$A \approx 302$M。

| $V$ | 字节/词元，英语 | $\varepsilon$，英语 | $\varepsilon$，10 种语言 | $s(V)$ |
|---|---|---|---|---|
| 4,096 | 3.30 | 0.19 | 0.22 | 0.014 |
| 16,384 | 4.09 | 0.11 | 0.18 | 0.053 |
| 32,768 | 4.36 | 0.07 | 0.16 | 0.100 |
| 65,536 | 4.53 | 0.04 | 0.14 | 0.182 |

已发布的小模型把 26% 到 34% 的参数放在
词表矩阵中；一个分词器服务于整个模型家族。
:::

::: {.slide title="检查：最优在哪里？（Check: Where Is the Optimum?）"}
[检查]{.kicker}

一个 24 块的模型，$d = 1{,}024$，于是 $A = 12 \cdot 24 \cdot 1024^2$，并且
弹性恒为 $\varepsilon = 0.1$。$V^*$ 是多少？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** $A/d = 294{,}912$，并且 $V^* = \tfrac{0.1}{0.9} \cdot 294{,}912
= 32{,}768$。最小值是平坦的：一半或两倍该大小只多花费
百分之几。
:::
:::
:::

::: {.slide title="数字与空白规则在任何合并之前就已决定（Digit and Whitespace Rules Are Decided Before Any Merge）"}
[数字与代码]{.kicker}

| 分词器 | `12345678` | 数字/词元 | 代码词元/行 |
|---|---|---|---|
| GPT-2 | 123·45·678 | 2.12 | 19.25 |
| o200k_base | 123·456·78 | 2.07 | 10.63 |
| Qwen3 | 1·2·3·4·5·6·7·8 | 1.00 | 10.67 |
| 参考 | 1·2·3·4·5·6·7·8 | 1.00 | 17.64 |

::: {.d2l-note}
参考分词器最长的空白片段是两个空格：它读
Python 比 Qwen3 的贵 65%。
:::
:::

::: {.slide title="4,096 个印地语片段把 Qwen3 的印地语词元减半（4,096 Hindi Pieces Halve Qwen3's Hindi Tokens）"}
[扩展词表]{.kicker}

| 分词器 | 印地语每词元字节 |
|---|---|
| Qwen3 | 2.79 |
| Qwen3 + 4,096 个印地语片段 | 5.28 |
| Qwen3.5 | 6.13 |

共享嵌入矩阵的新行：

- **随机：** 模型的初始化器；
- **均值：** 旧行的均值 + 1% 噪声；
- **分解：** 它拆成的旧片段各行的均值。

新片段中无 ASCII：1,000 行英语保持其编号。
:::

::: {.slide title="分解起步遥遥领先；均值行起步落后于随机（Decomposition Starts Far Ahead; Mean Rows Start Behind Random）"}
[第 0 步，训练之前]{.kicker}

| 实验臂 | 新词元质量，印地语 | 印地语每字节比特 | 英语每字节比特 |
|---|---|---|---|
| 对照（无新片段） | | 0.62 | 0.8225 |
| 随机 | 0.2% | 2.39 | 0.8225 |
| 均值 | 0.01% | 2.89 | 0.8225 |
| 分解 | 73% | 1.48 | 0.8225 |

::: {.d2l-note}
相同的均值行共享一个 logit：没有被劫持的 softmax，但也没有给
新词元的质量。分解的 logit 是其片段 logit 的均值。
:::
:::

::: {.slide title="150 步之后各实验臂收敛，但没有一个达到对照（After 150 Steps the Arms Converge, but None Reaches the Control）"}
[T1 规模：Qwen3-0.6B-Base，150 步 × 8 × 1,024 词元]{.kicker}

阶段 1（50 步）：仅新行，学习率 $3\times10^{-3}$。阶段 2（100 步）：
全部，学习率 $10^{-5}$。

| 印地语每字节比特 | 第 0 步 | 50 | 150 |
|---|---|---|---|
| 对照 | 0.63 | 0.63 | 0.63 |
| 随机 | 2.38 | 1.25 | 1.03 |
| 均值 | 2.88 | 1.03 | 0.92 |
| 分解 | 1.49 | 0.96 | 0.85 |

::: {.d2l-note .warn}
在 1.2M 词元时，扩展把印地语的词元减半，但仍落后 0.2 每字节比特。主体学习率被设定为使对照——没有新东西可
学——保持平坦。
:::
:::

::: {.slide title="参考分词器及其分片在此冻结（The Reference Tokenizer and Its Shards Are Frozen Here）"}
[单向门]{.kicker}

| 字段 | 值 |
|---|---|
| 分词器 | 字节级 BPE，32,768 个片段，NFC，单个数字 |
| 特殊编号 | 0 文本结束（每篇文档之后），1 填充，2–3 对话，4–31 保留；无 BOS |
| `.bin` / `.idx` | 小端编号（至多 65,536 时为 `uint16`）/ `uint32` 偏移；一篇文档的范围包含其 EOS |
| 检查 | 在 80,000 篇文档上重训复现 SHA-256 |
| 数据 | 40 个分片中的 40 亿 FineWeb-Edu 词元；验证 $2^{23}$ 个词元 |

2.5% 的验证文档与一个训练分片共享一段 50 词元跨度：
样板文本。
:::

::: {.slide title="检查：若网页包含文本结束字符串会怎样？（Check: What If a Web Page Contains the End-of-Text String?）"}
[检查]{.kicker}

一篇关于分词器的网页把文本结束字符串
&lt;|endoftext|&gt; 当作文本包含在内。若分词器把它编码为编号 0，会出什么问题？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 文档在中间结束，分片的 EOS 不变量
被破坏，模型学到该字符串结束文档。参考
分词器把它编码为普通词元，全部编号 ≥ 32。
:::
:::
:::

::: {.slide title="回顾（Recap）"}
[回顾]{.kicker}

- 印地语溢价：7.4（GPT-2），4.5（Qwen3），2.0（Qwen3.5）。
- 一元语法：前向–后向计数上的 EM、维特比、采样；1,000 行中有 1,000
  行与 SentencePiece 一致。
- 加权 $\alpha$：1 → 0 把印地语溢价从 2.42 降到 1.77。
- 每字节比特，不是困惑度；T1 规模下一元语法相对 BPE ≤ 3.6%。
- $V^*$ 在 $\varepsilon = s$ 处：英语大约 27K，十种语言大约 51K。
- 扩展：词元减半，150 步后仍落后 0.2 每字节比特。

**下一步：** 把这些分片流式送入预训练。
:::
