# 数据混合（Data Mixtures）
:label:`sec_lm_data_mixtures`

<!-- For maintainers. Plan: docs/llm/language_models_part_plan.md, "3.4 Data
Mixtures"; blueprint docs/llm/blueprints/ch03_data.md, section 3.4. Rights:
the code pool (CodeParrot files under per-file licences) is built locally and
never hosted; only its meta and per-file attribution are registered. Every
prose sentence that quotes a T1 number says "at T1 scale" or names T1, and
its paragraph carries the mark "campaign: lm-mix-runs-t2-v1", so the step
that registers the T2 run set finds and rewrites it. -->

前三节决定了保留哪些文档（document）。然而，模型（model）并不是在一组文档上训练（training）的，而是在它们的一条流（stream）上训练的，总得有人决定每一种文本在这条流里出现得多频繁。假定我们希望下一章的模型会写散文、Python，以及偶尔一段证明。它的训练预算里，多少该给网页，多少该给代码，多少该给数学？已发布的模型把答案报到百分位。按其数据集卡片（dataset card），Olmo 3 的预训练（pretraining）混合（mixture）是 76% 网页文本、14% 科学 PDF、7% 代码和 2.6% 数学网页
:cite:`OLMo3.2025`。没有人推导出这样的数字。它们是超参数（hyperparameter），就像学习率（learning rate）一样，只有一处不同使它们昂贵：每一个候选（candidate）都需要一次自己的预训练运行。

出路就是 :numref:`sec_scaling-laws` 对模型规模与数据所走的那条：研究小模型，并希望它们能预测大模型。RegMix（Liu 及其同事，2024）以及 Ye 及其同事（2024）的数据混合定律（data mixing laws），把这一希望变成了一种方法。在随机选出的混合上训练许多小型*代理*（proxy）模型，拟合一个从混合权重（mixture weight）到每个域（domain）上损失（loss）的函数，再最小化该函数。这种方法带着两层担忧。短运行之后看起来最好的混合，稍后可能被超过，其损失曲线与另一条交叉；适合五百万参数（parameter）模型的混合，未必适合大一百倍的模型。本节为三个域——网页文本、Python 与数学——构建这一方法。它测量任何拟合函数都必须胜过的噪声（noise），并把选出的混合与均匀的域权重（domain weight）、以及 DoReMi 的权重相比较；DoReMi 优化的是另一个目标。第一层担忧交给训练运行，第二层交给一个大四倍的模型。跨语言的温度采样（temperature sampling）、重复（repetition）数据的价值，以及训练结束时的退火（annealing），都会顺路出现，因为它们各自改变应当如何解读一种混合。

```{.python .input #data-mixtures-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```


```{.python .input #data-mixtures-extras}
%%tab pytorch
import collections
import gzip
import hashlib
import itertools
import json
import os
import pathlib
import shutil
import subprocess
import sys
import textwrap
import time
import pandas as pd
import yaml
from scipy import optimize, spatial, stats
```


这里的一切都针对三个域 `web`、`code` 与 `math` 计算，并对照它们之上、在任何运行之前就固定在 `MIX_TARGETS` 里的两个目标分布（target distribution）来评判。`t_avg` 给各域同等权重。`t_dep`，$(0.7, 0.15, 0.15)$，代表一种主要阅读网页文本、并带一些代码与数学的部署（deployment）。它只是一个示例，事先固定，因为在看到结果之后再选目标，几乎能让任何混合看起来最好。一个启动器（launcher）`tools/run_mix_campaign.py` 做出本节的全部训练运行，并把它们存进一个已登记的运行集（run set）。正常构建（normal build）读取该文件，只在一次短的现场检查（live check）时需要 GPU。设置 `D2L_RERUN=mix-t1` 会在 `CUDA_VISIBLE_DEVICES` 所点名的 GPU 上重训全部 65 次运行，在四块 RTX 4090 上大约二十分钟，并把结果写到一个新名字下。

```{.python .input #data-mixtures-config}
%%tab pytorch
#@save
MIX_DOMAINS = ('web', 'code', 'math')

#@save
MIX_TARGETS = {  # target weights over MIX_DOMAINS, fixed before any run
    't_avg': (1 / 3, 1 / 3, 1 / 3), 't_dep': (0.7, 0.15, 0.15)}

def say(*args, sep=' '):
    """print, each line wrapped to the page's 100 columns."""
    print('\n'.join(l if len(l) <= 100 else textwrap.fill(
        l, 100, subsequent_indent='    ', break_long_words=False,
        break_on_hyphens=False) for l in sep.join(map(str, args)).split('\n')))


DOMAINS = MIX_DOMAINS
T_AVG, T_DEP = (np.array(MIX_TARGETS[k]) for k in ('t_avg', 't_dep'))
ARTIFACTS = {'mix-t1': ('lm-mix-runs-t1-v2', 'lm-mix-runs-t1-v2.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)
GPU = torch.cuda.is_available()
assert GPU or not RERUN, 'the mix-t1 regeneration trains on a GPU'
# The T2 campaign's logs replace the T1 run set once they are registered
T2 = 'lm-mix-runs-t2-v1' in d2l.DATA_HUB and not RERUN
RUNS_KEY = 'lm-mix-runs-t2-v1' if T2 else 'lm-mix-runs-t1-v2'
CONFIG = 't2' if T2 else 't1'
TAG = f'[at {CONFIG.upper()} scale]'
say(f'configuration {CONFIG}' + ('' if T2 else ' (the T2 campaign logs are '
    'not yet committed)'), '| regenerating:', ', '.join(sorted(RERUN))
    or 'none')
```


```{.python .input #data-mixtures-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-mix-web-20m-v1'] = (  # 20M reference-tokenizer tokens of
    # FineWeb-Edu's side buckets 1-7 (20.4); ODC-By
    d2l.LM_DATA_URL + 'lm-mix-web-20m-v1.tar',
    '02e073e66edbf4a7a83fa0936e4222a1ce3eab2f')
d2l.DATA_HUB['lm-mix-math-20m-v1'] = (  # 20M tokens of FineMath 4+ (20.4);
    # ODC-By
    d2l.LM_DATA_URL + 'lm-mix-math-20m-v1.tar',
    'aa1d5bf776548da1610d06148d339b33a57eb026')
d2l.DATA_HUB['lm-mix-val-1m-v1'] = (  # the web and mathematics validation
    # sets, 1M tokens each (20.4); ODC-By
    d2l.LM_DATA_URL + 'lm-mix-val-1m-v1.tar',
    '3b3aeb6a0b35c756b15d7fe05ea6a22ded3efd74')
d2l.DATA_HUB['lm-mix-code-meta-v1'] = (  # the code pool's meta and per-file
    # attribution, no code: CodeParrot's files are built locally (20.4)
    d2l.LM_DATA_URL + 'lm-mix-code-meta-v1.tar',
    '15ad995f32fb085771f2be54c5fd65b392c974c7')
d2l.DATA_HUB['lm-mix-web-150m-v1'] = (  # the T2 pools: 150M tokens of
    # FineWeb-Edu's side buckets 1-7 (20.4); ODC-By
    d2l.LM_DATA_URL + 'lm-mix-web-150m-v1.tar',
    'e38535606a46743f4d255d90cfab169f6f186297')
d2l.DATA_HUB['lm-mix-math-150m-v1'] = (  # 150M tokens of FineMath 4+
    # (20.4); ODC-By
    d2l.LM_DATA_URL + 'lm-mix-math-150m-v1.tar',
    '0b55675617bbd88e8cea96b99947e62a5ca76ddf')
d2l.DATA_HUB['lm-mix-val-2m-v1'] = (  # the T2 web and mathematics
    # validation sets, 2M tokens each (20.4); ODC-By
    d2l.LM_DATA_URL + 'lm-mix-val-2m-v1.tar',
    'dc2deae77f8ebc37a599d04c46b97ae229961edb')
d2l.DATA_HUB['lm-mix-code150-meta-v1'] = (  # the T2 code pool's meta and
    # attribution, no code (20.4)
    d2l.LM_DATA_URL + 'lm-mix-code150-meta-v1.tar',
    '139d6b2a3d463867cab48cd0b64986d7c0466996')
d2l.DATA_HUB['lm-mix-runs-t1-v1'] = (  # the 41 T1 runs, the selection,
    # DoReMi's weights and the T2 smoke (mix-t1 regeneration, 20.4)
    d2l.LM_DATA_URL + 'lm-mix-runs-t1-v1.json',
    '92abf76a5e9891ba3efe5c5daa5f2a021f05c9e4')
d2l.DATA_HUB['lm-mix-runs-t1-v2'] = (  # v1's runs without the staged arm,
    # plus the 27 runs of the v2 design (20.4)
    d2l.LM_DATA_URL + 'lm-mix-runs-t1-v2.json',
    '8b44a65a466ac5a938dcbe58eef6a89a130a7249')
d2l.DATA_HUB['lm-mix-runs-t2s-v1'] = (  # a small-scale test of the T2 code
    # path on four RTX 4090s: the T2 design at half its tokens (20.4)
    d2l.LM_DATA_URL + 'lm-mix-runs-t2s-v1.json',
    'dac131e52de0e8b0d8ae883f5005eee6c3dcf60d')

# lm-mix-runs-t2-v1 is added after the T2 campaign
MIX_KEYS = ('lm-mix-web-20m-v1', 'lm-mix-math-20m-v1', 'lm-mix-val-1m-v1',
            'lm-mix-code-meta-v1', 'lm-mix-runs-t1-v1', 'lm-mix-runs-t1-v2',
            'lm-mix-web-150m-v1',
            'lm-mix-math-150m-v1', 'lm-mix-val-2m-v1',
            'lm-mix-code150-meta-v1', 'lm-mix-runs-t2s-v1',
            'lm-mix-runs-t2-v1')
UPSTREAM = ('lm-r2-tokenizer-v1',)
for name, keys in (('this section', MIX_KEYS), ('upstream', UPSTREAM)):
    say(f'{name}: registered', ', '.join(
        k for k in keys if k in d2l.DATA_HUB) or 'none', '| pending:',
        ', '.join(k for k in keys if k not in d2l.DATA_HUB) or 'none')
```


## 作为超参数的混合权重（Mixture Weights as Hyperparameters）
:label:`subsec_lm_mix_weights`

$m$ 个域上的一个*混合*，是概率单纯形（probability simplex）上的权重向量 $\mathbf{w}$，$w_i \geq 0$ 且 $\sum_i w_i = 1$。每条训练序列（sequence）以概率 $w_i$ 从域 $i$ 抽取；我们的采样器（sampler）分配这些序列，使每个域在每一步都与其份额相差不超过一条序列，从而去掉份额本身的采样噪声。记 $b_i(\mathbf{w})$ 为在混合 $\mathbf{w}$ 上训练的模型、在域 $i$ 的留出（held-out）文本上的损失。我们将用两个目标来评判混合：平均 $\frac{1}{m}\sum_i b_i(\mathbf{w})$，也就是把 $\mathbf{t}$ 设为 `t_avg` 的目标加权损失 $\sum_i t_i b_i(\mathbf{w})$，以及把 $\mathbf{t}$ 设为 `t_dep` 的同一求和。

损失必须能跨域比较，而按词元（token）计的损失并不能。在我们的分词器（tokenizer）下，一个网页散文词元大约代表 4.5 字节文本，一个 Python 词元大约代表 2.4 字节，因此一个模型可以在代码上有更低的每词元损失，却仍然把代码预测得更差。因此我们报告*每字节比特*（bits per byte），如 :numref:`subsec_lm_bpb`：以奈特（nat）计的负对数似然（negative log-likelihood）之和，除以 $\ln 2$ 乘以被计分词元所代表的 UTF-8 字节数（`bpb_from_nll`）。每字节比特不依赖于分词器，因此用它们测到的增益是预测上的增益，而不是切分（segmentation）上的增益。要把损失上的差别记到混合头上，其余一切都必须固定：分词器、模型、训练词元数、学习率调度（learning-rate schedule）及其峰值（peak）、评估集（evaluation set），以及给数据排序的随机种子（seed）。

这项研究用同一套代码的两档（tier），在任何运行之前固定在 `MIX_CONFIGS` 里。T1 训练 460 万参数的代理，每次运行 $2^{24}$ 个词元，并装得进一块消费级 GPU。T2 训练 2030 万参数的代理，每次运行 $2^{27}$ 个词元，在大四倍的模型上用八倍词元，并打包成给更大机器的一次实验活动（campaign）。正文引用的每一个数字都来自 T1 运行，每一句这样的话都会写明。T2 设计在一半词元上、于四块 RTX 4090 上跑过的一次测试，只出现在 :numref:`subsec_lm_mix_transfer`，作为对更大代理的第一眼。完整的 T2 实验活动尚未运行。
<!-- campaign: lm-mix-runs-t2-v1 -->

```{.python .input #data-mixtures-configs}
%%tab pytorch
#@save
ProxyCfg = collections.namedtuple('ProxyCfg', (
    'num_hiddens num_heads num_blks seq_len batch micro_batch lr '
    'warmup_frac schedule decay_frac final_lr_frac weight_decay betas dtype '
    'vocab_size'), defaults=(1024, 64, 16, 1e-3, 0.02, 'cosine', 0.2, 0.1,
                             0.1, (0.9, 0.95), 'bfloat16', 32768))

#@save
MIX_EDGES = (  # seed-free training mixtures near the corners of the simplex
    (0.8, 0.1, 0.1), (0.1, 0.8, 0.1), (0.1, 0.1, 0.8))

#@save
MIX_CONFIGS = {  # the study's two tiers, fixed before any run
    't1': dict(  # one RTX 4090
        name='t1', domains=MIX_DOMAINS, targets=MIX_TARGETS, target='t_dep',
        proxy=ProxyCfg(num_hiddens=128, num_heads=2, num_blks=2),
        tokens=2**24, pool='20m', val='1m', pool_tokens=20_000_000,
        val_tokens=1_000_000, keys={
            'web-20m': 'lm-mix-web-20m-v1', 'math-20m': 'lm-mix-math-20m-v1',
            'web-val-1m': 'lm-mix-val-1m-v1',
            'math-val-1m': 'lm-mix-val-1m-v1'},
        code_meta='lm-mix-code-meta-v1', runs_key='lm-mix-runs-t1-v2',
        train=((1.0, 6), (0.3, 6)), edges=MIX_EDGES, held=4,
        design_seeds=(0, 1), cos_seeds=(1, 2, 3, 4), arm_seeds=(0, 1, 2),
        max_weight=0.9, lr_grid=(5e-4, 1e-3, 2e-3, 4e-3), lr_tokens=2**23,
        lr_tie=1e-3, eval_at=tuple(k / 8 for k in range(1, 9)),
        arm_eval_at=tuple(k / 20 for k in range(1, 21)), curve_windows=256,
        log_every=10, ckpt_every=256, stage_frac=0.8, select='mixlaw',
        compile=False, doremi=dict(eta=1.0, smooth=1e-3),
        pure_seeds=(1, 2),  # added in v2, with the three entries below
        lr_check=dict(lr=1e-3, seeds=(0, 1, 2), mixtures={
            'web': (1.0, 0.0, 0.0), 'edge': MIX_EDGES[0],
            'uniform': (1 / 3, 1 / 3, 1 / 3)}),
        anneal=dict(weights=MIX_EDGES[2], recency_frac=0.9),
        horizon=dict(factor=4, seeds=(0, 1), max_epochs=2)),
    't2': dict(  # the campaign package: run on a faster node
        name='t2', domains=MIX_DOMAINS, targets=MIX_TARGETS, target='t_dep',
        proxy=ProxyCfg(num_hiddens=320, num_heads=5, num_blks=8),
        tokens=2**27, pool='150m', val='2m', pool_tokens=150_000_000,
        val_tokens=2_000_000, keys={
            'web-150m': 'lm-mix-web-150m-v1',
            'math-150m': 'lm-mix-math-150m-v1',
            'web-val-2m': 'lm-mix-val-2m-v1',
            'math-val-2m': 'lm-mix-val-2m-v1'},
        code_meta='lm-mix-code150-meta-v1', runs_key='lm-mix-runs-t2-v1',
        train=((1.0, 8), (0.3, 8)), edges=MIX_EDGES, held=8,
        design_seeds=(0, 1), cos_seeds=(1, 2), arm_seeds=(0, 1, 2),
        max_weight=0.9, lr_grid=(5e-4, 1e-3, 2e-3, 4e-3), lr_tokens=2**25,
        lr_tie=1e-3, eval_at=tuple(k / 8 for k in range(1, 9)),
        arm_eval_at=tuple(k / 20 for k in range(1, 21)), curve_windows=256,
        log_every=10, ckpt_every=256, stage_frac=0.8, select='mixlaw',
        compile=True, doremi=dict(eta=1.0, smooth=1e-3))}
```


网页域是按发布原样的 FineWeb-Edu，也就是 :numref:`sec_lm_quality_filtering` 重建了其配方（recipe）的那份语料（corpus）。它的过滤器（filter）是已发布的分类器（classifier），在 Llama-3-70B 的标签（label）上训练，并在四舍五入得分（score）3 处切开，留下的文本大约是该节里按 Qwen3.8-27B 更严尺度切开时的两倍。本章按每篇文档 id 的哈希（hash）把它分成 256 个桶（bucket），因此一篇文档落在哪个桶只取决于它的 id，使用该语料的每一节都对哪篇文档在哪里达成一致。

```{.python .input #data-mixtures-bucket-def}
%%tab pytorch
#@save
def fwedu_bucket(doc_id):
    """The bucket (0-255) of a FineWeb-Edu document: the first 32 bits of
    the SHA-256 of its id string (as released, <urn:uuid:...>) mod 256."""
    return int(hashlib.sha256(doc_id.encode('utf-8')).hexdigest()[:8],
               16) % 256

#@save
FWEDU_BUCKETS = {  # bucket ranges of the chapter's FineWeb-Edu splits
    'val': range(0, 1),         # the reference model's validation set
    'side': range(1, 8),        # side pool: 20.4's and 20.5's web training text
    'side_val': range(8, 9),    # side validation
    'train': range(9, 256)}     # the reference model's training shards
```


三个词元池（token pool）如下。网页文本来自桶 1 到 7，桶 8 作为其验证集（validation set）。代码是 CodeParrot 清理过的 GitHub Python 文件，只保留文件自身许可宽松的那些（MIT、Apache 2.0、BSD 或 ISC）。这些文件各带许可（licence），因此本书只托管它们的元数据（metadata）与逐文件署名（attribution），并由 `tools/build_mix_pools.py` 在读者的机器上构建该池。数学是 FineMath 的最高质量档（4 及以上），由一个很像 :numref:`sec_lm_quality_filtering` 的分类器选出的、关于数学的网页。每个池都用 :numref:`sec_lm_tokenizers` 所训练的参考分词器（reference tokenizer）来分词（tokenization），并且每个池至少持有一次运行的全部词元预算，因此即便只在单一域上的运行，每个词元也只读一次。代码按仓库与路径分成池与验证集，FineWeb-Edu 按文档 id 划分，因此分叉与近重复（near-duplicate）可能落到划分的两侧；CodeParrot 做了精确去重（deduplication），但没有做模糊去重。在本节的模型规模与单轮（epoch）下，这一效应小到可以不管，但生产流水线（pipeline）会在 :numref:`sec_lm_dedup` 的近重复阶段之后再划分。

```{.python .input #data-mixtures-pools}
%%tab pytorch
C = d2l.MIX_CONFIGS[CONFIG]
POOLS, VALS = d2l.mix_pools(C)
for c in d2l.MIX_CONFIGS.values():  # a pure-domain run reads all its tokens
    assert c['pool_tokens'] >= c['tokens']
meta = {d: (POOLS[d].meta, VALS[d].meta) for d in POOLS if d in VALS}
if 'code' not in meta:  # CodeParrot's files are not hosted (their licences)
    say('code pool not built here: python tools/build_mix_pools.py '
        f'--config {CONFIG}; its meta comes from {C["code_meta"]}')
    tar = d2l.download_keyed(C['code_meta'])
    root = pathlib.Path(tar).with_suffix('')
    if not (root / 'meta.json').exists():
        root.mkdir(exist_ok=True)
        d2l.extract(tar, str(root))
    with open(root / 'meta.json') as f:
        m = json.load(f)
    meta['code'] = (m[f'code-{C["pool"]}.bin'], m[f'code-val-{C["val"]}.bin'])
POOL_TABLE = pd.DataFrame([dict(
    domain=d, split=split, tokens=m['n_tokens'], documents=m['n_docs'],
    bytes_per_token=m['n_bytes_scored'] / m['n_tokens'],
    tokenizer=m['tokenizer_sha256'][:12], here=d in POOLS)
    for d in DOMAINS for split, m in zip(('pool', 'val'), meta[d])])
say(POOL_TABLE.round(3).to_string(index=False))
assert POOL_TABLE.tokenizer.nunique() == 1, 'pools from different tokenizers'
assert (POOL_TABLE[POOL_TABLE.split == 'pool'].tokens >= C['tokens']).all()
for d, P in itertools.chain(POOLS.items(), VALS.items()):  # one EOS per doc
    eos = P.meta['eos_id']
    assert int((np.asarray(P.ids) == eos).sum()) == P.meta['n_docs'], d
for P, side in ((POOLS['web'], 'side'), (VALS['web'], 'side_val')):
    docs = pathlib.Path(P.ids.filename).with_suffix('.docs.jsonl.gz')
    with gzip.open(docs, 'rt') as f:
        ids = [json.loads(row)['doc_id'] for row in itertools.islice(f, 1000)]
    assert all(d2l.fwedu_bucket(i) in d2l.FWEDU_BUCKETS[side] for i in ids)
say('bucket rule: the first 1,000 web documents of the pool lie in '
    'buckets 1-7, those of the validation set (up to 1,000) in bucket 8')
```


网页文本与代码之间，每词元字节数几乎相差一倍，因此下面的损失一律按字节计。各池在文档数上也不同：两千万词元大约是 19,000 个网页、12,000 个数学页或 4,800 个 Python 文件，因此同一权重在每个域里给出的互异文档数差别很大。

### 温度采样与重复（Temperature Sampling and Repetition）
:label:`subsec_lm_mix_temperature`

在训练任何东西之前，值得先问一种混合在数据上要付出什么。当来源在规模上相差很大，就像语言那样，按规模成比例采样会饿死小来源，而均匀采样则会一遍又一遍地读小来源。*温度采样*在二者之间插值（interpolation）。有 $n_i$ 篇文档（或词元）的来源 $i$ 以如下概率被采样

$$
p_i = \frac{n_i^{\alpha}}{\sum_j n_j^{\alpha}},
\qquad
e_i = \frac{p_i D}{n_i} = \frac{D\, n_i^{\alpha - 1}}{\sum_j n_j^{\alpha}},
$$
:eqlabel:`eq_lm_mix_epochs`

其中 $D$ 是总共抽取的数目，$e_i$ 是来源 $i$ 的轮数。在 $\alpha = 1$ 时采样是成比例的，每个来源被读的次数相同，$e_i = D / \sum_j n_j$。在 $\alpha = 0$ 时是均匀的。对任何 $\alpha < 1$，因子 $n_i^{\alpha - 1}$ 随 $n_i$ 减小，因此最小的来源被重复得最多。多语言 BERT 以 $\alpha = 0.7$ 采样语言，XLM-R 与 mT5 以 $\alpha = 0.3$。

重复的词元不如新鲜的词元值钱。Muennighoff 及其同事在重复许多轮的数据上训练模型，发现最多大约四轮的重复相对新鲜数据几乎不改变损失，而超过之后，每一遍的价值都会衰减
:cite:`Muennighoff.Rush.Barak.ea.2023`。他们把这一效应用*有效*（effective）词元数来概括。对读了 $E$ 轮的 $U$ 个独特词元（unique token），重复次数 $R = E - 1$，

$$
D' = U + U R^* \bigl(1 - e^{-R/R^*}\bigr),
$$
:eqlabel:`eq_lm_mix_effective`

拟合常数（fitted constant）$R^* \approx 15.4$。对小的 $R$，指数接近 $1 - R/R^*$，且 $D' \approx U(1 + R) = UE$：重复按新鲜词元计数。对 $R \gg R^*$，价值饱和（saturation）在 $U(1 + R^*)$，再多的轮次什么也不增加。这一形式是 $dD'/dR = U e^{-R/R^*}$ 的积分（integral），即假定每一次重复都比前一次略不值钱；论文拟合了它，并没有推导它。三个短函数实现这些公式，以及代理运行（proxy run）将需要的随机混合采样器。

```{.python .input #data-mixtures-mix-defs}
%%tab pytorch
#@save
def temperature_weights(sizes, alpha):
    """Sampling probabilities p_i proportional to n_i ** alpha: alpha = 1
    samples in proportion to size, alpha = 0 uniformly. sizes is a dict or
    a sequence; the result has the same form."""
    n = np.array(list(sizes.values()) if isinstance(sizes, dict) else sizes,
                 dtype=float)
    p = np.exp(alpha * np.log(n) - (alpha * np.log(n)).max())
    p = p / p.sum()
    return dict(zip(sizes, p)) if isinstance(sizes, dict) else p

#@save
def effective_tokens(unique, epochs, r_star=15.4):
    """Effective data D' = U + U R* (1 - exp(-R / R*)) of `epochs` passes
    over `unique` tokens (R = epochs - 1 repeats): the data-constrained law
    of Muennighoff et al. with their fitted R*. Less than one epoch counts
    what was read."""
    E = np.asarray(epochs, dtype=float)
    R = np.maximum(E - 1, 0)
    return unique * np.minimum(E, 1) + unique * r_star * (1 - np.exp(
        -R / r_star))

#@save
def sample_mixtures(n, domains, concentration, seed, max_weight=0.9,
                    min_weight=0.0):
    """n mixtures over the domains, (n, m), drawn from the symmetric
    Dirichlet(concentration) and kept only when every weight lies in
    [min_weight, max_weight] (rejection), in the order drawn."""
    rng, m, out = np.random.default_rng(seed), len(domains), []
    while len(out) < n:
        w = rng.dirichlet(np.full(m, concentration))
        if min_weight <= w.min() and w.max() <= max_weight:
            out.append(w)
    return np.array(out)
```


第一次检查用三个玩具来源，分别有 1,000、100 和 10 篇文档，那里可以把 :eqref:`eq_lm_mix_epochs` 与一个模拟采样器相比较。然后我们把公式用到十种真实语言上：:numref:`sec_lm_tokenizers` 所用的九种 FineWeb-2 语言，文档计数于 2026-10-28 从数据集读出，以及来自 FineWeb 的英语——FineWeb-2 所扩展的英语语料——于 2026-11-16 读出。预算是 $10^{10}$ 篇文档，大约是十种加在一起的三分之一。

```{.python .input #data-mixtures-temperature}
%%tab pytorch
n_toy, D_toy = np.array([1000, 100, 10]), 100_000  # D1 on three toy sources
p = d2l.temperature_weights(n_toy, 0.3)
e = p * D_toy / n_toy
counts = np.random.default_rng(0).multinomial(D_toy, p)
se = np.sqrt(D_toy * p * (1 - p)) / n_toy
assert abs(p.sum() - 1) < 1e-12 and (np.abs(counts / n_toy - e) < 3 * se).all()
assert e[2] > e[1] > e[0]
say('D1 (alpha 0.3, sizes 1000/100/10): p =', p.round(4), '| epochs',
    e.round(1), '| simulated', (counts / n_toy).round(1))
FW_ROWS = {  # documents per language (FineWeb-2 configs; English: FineWeb)
    'eng (FineWeb)': 25_886_364_489, 'rus_Cyrl': 699_118_293,
    'cmn_Hani': 636_092_280, 'deu_Latn': 496_029_661,
    'jpn_Jpan': 400_164_452, 'arb_Arab': 62_019_605,
    'kor_Hang': 60_904_429, 'tha_Thai': 35_921_239,
    'hin_Deva': 22_151_227, 'swh_Latn': 1_218_969}
D_DOCS = 10**10  # documents drawn in all
rows = {}
for alpha in (1.0, 0.7, 0.3, 0.0):
    p = d2l.temperature_weights(FW_ROWS, alpha)
    for lang, n in FW_ROWS.items():
        rows[lang, f'p (alpha {alpha:g})'] = p[lang]
        rows[lang, f'epochs (alpha {alpha:g})'] = p[lang] * D_DOCS / n
TEMP = pd.Series(rows).unstack()[[f'{k} (alpha {a:g})' for a in (
    1.0, 0.7, 0.3, 0.0) for k in ('p', 'epochs')]].loc[list(FW_ROWS)]
for k in ('p', 'epochs'):  # sampling probability, then epochs per language
    say(TEMP[[c for c in TEMP.columns if c.startswith(k + ' ')]].to_string(
        float_format=lambda v: f'{v:.3g}'))
say('read more than four times (the repeated-data limit below):',
    {c.split()[-1][:-1]: list(TEMP.index[TEMP[c] > 4])
     for c in TEMP.columns if c.startswith('epochs')})
alphas = np.linspace(0, 1, 21)
d2l.plot(alphas, [[d2l.temperature_weights(FW_ROWS, a)[lang] for a in alphas]
                  for lang in FW_ROWS], 'alpha', 'sampling probability',
         yscale='log', figsize=(5, 3.5))
legend = d2l.plt.gca().legend(list(FW_ROWS), loc='center left',
                              bbox_to_anchor=(1, 0.5))
```


公式与模拟相符，最小的玩具来源被读了大约 1,400 次。真实语言在规模上显示出同样的效应。按规模成比例时，英语拿走 92% 的样本，每种语言都被读三分之一遍。在 $\alpha = 0.3$ 时英语降到大约三分之一，有 120 万篇文档的斯瓦希里语从样本的 0.004% 升到 1.7%，并被读 143 次。十种语言里有五种在 $\alpha = 0.3$ 时超过四轮；在 $\alpha = 0.7$ 时只有斯瓦希里语如此。温度采样并不创造数据。它决定小语言被重复得多频繁，下一格说明这样的重复值多少。

对有效数据定律（effective-data law），我们取 $U = 10^9$ 个独特词元，并评估四轮、饱和，以及把重复按新鲜词元计数会把其价值高估 10% 的那一点。

```{.python .input #data-mixtures-repetition}
%%tab pytorch
U = 1e9
four = float(d2l.effective_tokens(U, 4)) / (4 * U)
limit = float(d2l.effective_tokens(U, 1001)) / (U * (1 + 15.4))
E_10 = optimize.brentq(lambda E: E * U / d2l.effective_tokens(U, E) - 1.1,
                       1.01, 50)
assert abs(four - 0.932) < 0.005 and abs(limit - 1) < 1e-3
say(f"D'(4 epochs) / (4U) = {four:.3f}; D'(R = 1000) / (U (1 + R*)) = "
    f'{limit:.6f}; U E overstates D\' by 10% at E = {E_10:.2f} '
    f'(R = {E_10 - 1:.2f})')
```


四轮保住其名义价值的大约 93%，简单乘积 $UE$ 只在大约 4.8 轮时才偏差 10%，因此“最多四轮几乎免费”是对该定律的公允概括。不过饱和是严重的。被读 143 次的斯瓦希里语值 $U(1 + 15.4)$，大约是 143 份新鲜副本的 11%，因此 $\alpha = 0.3$ 的温度采样把斯瓦希里语份额的大部分花在几乎教不了什么的词元上。UniMax（Chung 及其同事，2023）据此得出结论，改为给每种语言的轮数设上限，而不是选择一个温度。在我们的三个域里，按构造没有任何池被读超过一次，因此重复在下面的实验里不起作用；它在 :numref:`sec_lm_synthetic_data` 回来，那里改写一个小来源，是从重复词元做出独特词元的一种办法。

## 代理运行与回归（Proxy Runs and Regression）
:label:`subsec_lm_mix_regmix`

RegMix 用五步把权重的选择变成一个回归（regression）问题。从单纯形上随机抽取许多混合。在每一种上训练一个小型代理模型（proxy model），其余一切固定。测量每个代理在每个域上的损失。拟合一个从权重到这些损失的函数。最小化拟合出的目标损失，并训练那个最小化的混合。RegMix 把梯度提升（gradient boosting）树拟合到 512 个一百万参数的代理上，然后在选出的混合上训练一个十亿参数、大一千倍的模型。我们的版本小得多，并用代理自身的噪声核验每一步。

### 代理模型（The Proxy Model）
:label:`subsec_lm_mix_proxy`

代理是本书的 `d2l.GPT`，词表（vocabulary）为参考分词器的 32,768，由 AdamW 训练，带预热（warmup）与衰减的学习率，如 :numref:`sec_scheduler`。`train_proxy_lm` 接收池、权重与词元预算，其数据流只依赖于三元组（随机种子、权重、词元）。池被切成 `seq_len + 1` 个词元的窗口（window），每个域的窗口在每一轮按新的随机顺序读取，序列到域的分配按上面的权重进行。一份 `stages` 列表在运行的给定分数处切换到其他权重，下面的退火实验臂（arm）就是这样训练的。损失以每个域的负对数似然之和与字节计数返回，因此可用 `bpb_from_nll` 换成每字节比特；若某个预算会把任何一个池读超过 `max_epochs` 次，该函数会拒绝，而不是悄悄重复词元。

```{.python .input #data-mixtures-proxy-defs}
%%tab pytorch
#@save
def bpb_from_nll(sum_nll_nats, n_bytes):
    """Bits per byte from a summed negative log-likelihood in nats and the
    number of UTF-8 bytes the scored tokens stand for."""
    return float(sum_nll_nats) / (math.log(2) * n_bytes)

#@save
def train_proxy_lm(pools, weights, tokens, cfg, seed=0, eval_sets=None,
                   stages=None, log_every=50, *, max_epochs=1,
                   stop_tokens=None, eval_at=(0.25, 0.5, 0.75, 1.0),
                   curve_windows=None, byte_lengths=None, ckpt=None,
                   ckpt_every=256, resume=None, compile=False, device=None):
    """Train a proxy d2l.GPT on `tokens` tokens of the mixture `weights`
    ({domain: weight}) of token pools, switching to the weights of each
    (fraction, weights) of `stages` at that fraction of the run. Returns
    the log [step, tokens, loss, seconds], the evaluations at the
    fractions eval_at (per domain of eval_sets, on the first curve_windows
    windows), the final evaluation on all windows, the epochs each pool was
    read, throughput, parameter count and peak memory. stop_tokens ends the
    run early on the same schedule and stream; ckpt/resume save and restore
    a checkpoint every ckpt_every steps."""
    device = device or d2l.try_gpu()
    stream = d2l._ProxyStream(pools, weights, tokens, cfg.seq_len, cfg.batch,
                              seed, stages, max_epochs)
    steps, per_step = stream.steps, cfg.batch * cfg.seq_len
    stop = steps if stop_tokens is None else min(steps,
                                                 stop_tokens // per_step)
    model = d2l._proxy_model(cfg, seed).to(device)
    opt = d2l._proxy_optimizer(model, cfg)
    if eval_sets and byte_lengths is None:
        byte_lengths = d2l.token_byte_lengths(d2l.r2_tokenizer())
    evaluate = lambda n: {d: d2l._proxy_eval(model, getattr(v, 'ids', v), cfg,
                                             byte_lengths, n)
                          for d, v in (eval_sets or {}).items()}
    key = d2l._proxy_fingerprint(weights, stages, tokens, seed, cfg)
    start, out = 0, dict(log=[], evals=[], final=None, seconds=0.0)
    if resume is not None:
        start, out = d2l._proxy_load(resume, model, opt, key)
    fwd = torch.compile(model) if compile else model
    at = {max(1, round(f * steps)): f for f in eval_at}
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)
    seconds = seconds0 = out['seconds']
    for step in range(start, stop):
        t0 = time.perf_counter()
        for g in opt.param_groups:
            g['lr'] = cfg.lr * d2l._lr_at(step, steps, cfg)
        X = torch.from_numpy(stream.batch(step)[0]).to(device)
        loss = 0.0
        for Xm in X.split(cfg.micro_batch):  # gradient accumulation
            l = d2l._per_token_nll(fwd, Xm, cfg).mean() * len(Xm) / len(X)
            l.backward()
            loss = loss + l.detach()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if ((step + 1) % log_every == 0 or step + 1 in at or step + 1 == stop
                or ckpt and (step + 1) % ckpt_every == 0):
            loss = float(loss)  # waits for the GPU, so the clock is right
            seconds += time.perf_counter() - t0
            out['log'].append([step + 1, (step + 1) * per_step, loss,
                               round(seconds, 3)])
        else:
            seconds += time.perf_counter() - t0
        if step + 1 in at and eval_sets:
            out['evals'].append(dict(frac=at[step + 1], step=step + 1,
                                     tokens=(step + 1) * per_step,
                                     domains=evaluate(curve_windows)))
        if ckpt and ((step + 1) % ckpt_every == 0 or step + 1 == stop):
            out['seconds'] = seconds
            d2l._proxy_save(ckpt, model, opt, step + 1, out, key)
    if stop == steps and eval_sets:
        out['final'] = evaluate(None)
    out.update(steps=steps, stopped_at=stop, n_params=d2l.num_params(model),
               epochs=stream.epochs, epoch_starts=stream.epoch_starts,
               seconds=seconds, throughput=(stop - start) * per_step / max(
                   seconds - seconds0, 1e-9),
               peak_mem=(torch.cuda.max_memory_allocated(device) / 2**30
                         if device.type == 'cuda' else None))
    return out
```


在任何 GPU 运行之前，四条性质在 CPU 上以 32 位浮点（32-bit float）、用宽度 32 的两块模型来检查。数据流必须是（随机种子、权重、词元）的函数。分配必须让每个域与其份额相差不超过一条序列。一个给每个词元概率 $1/32{,}768$ 的模型，恰好得每词元 15 比特，因此其每字节比特必须是 15 除以每词元字节数。两档的参数计数必须符合 :numref:`sec_scaling-laws` 的算术，$V d + 12 L d^2$，其中词表 $V$、宽度 $d$、$L$ 个块。

```{.python .input #data-mixtures-proxy-checks}
%%tab pytorch
tiny = d2l.ProxyCfg(32, 2, 2, seq_len=64, batch=8, micro_batch=4,
                    dtype='float32')
two = {d: POOLS[d] for d in ('web', 'math')}
w2 = {'web': 0.7, 'math': 0.3}
hashes = lambda s: [hashlib.sha256(s.batch(k)[0].tobytes()).hexdigest()
                    for k in range(10)]
streams = [d2l._ProxyStream(two, w2, 2**14, 64, 8, seed) for seed in (0, 0, 1)]
assert hashes(streams[0]) == hashes(streams[1]) != hashes(streams[2])
runs = [d2l.train_proxy_lm(two, w2, 20 * 8 * 64, tiny, seed=0, log_every=1,
                           device=torch.device('cpu')) for _ in range(2)]
assert abs(runs[0]['log'][19][2] - runs[1]['log'][19][2]) <= 1e-6
s = d2l._ProxyStream(two, w2, 10**4 * 64, 64, 1, seed=0)  # 10^4 sequences
web = np.cumsum(s.dom == 0)
lag = np.abs(web - 0.7 * np.arange(1, len(web) + 1)).max()
assert lag <= 1 and abs(web[-1] - 7000) <= 3 * math.sqrt(1e4 * 0.7 * 0.3)
say(f'same (seed, weights, tokens): the same 10 batches and the same loss '
    f'at step 20 ({runs[0]["log"][19][2]:.6f}); web share after 10^4 '
    f'sequences {web[-1] / 1e4:.4f}, never more than {lag:.2f} sequences '
    'from 0.7 n')
uni = d2l._proxy_model(tiny._replace(dtype='float64')).double()
nn.init.zeros_(uni.token_emb.weight)  # tied output: every logit is 0
BYTE_LEN = d2l.token_byte_lengths(d2l.r2_tokenizer())
r = d2l._proxy_eval(uni, VALS['web'].ids, tiny, BYTE_LEN, 32,
                    torch.device('cpu'))
assert abs(r['bpb'] / (15 * r['n_tokens'] / r['n_bytes']) - 1) < 1e-9
say(f'uniform model: {r["bpb"]:.6f} bits per byte = 15 / '
    f'{r["n_bytes"] / r["n_tokens"]:.4f} bytes per token')
with torch.device('meta'):
    N = {k: d2l.num_params(d2l._proxy_model(c['proxy']))
         for k, c in d2l.MIX_CONFIGS.items()}
for k, c in d2l.MIX_CONFIGS.items():
    p = c['proxy']
    arith = p.vocab_size * p.num_hiddens + 12 * p.num_blks * p.num_hiddens**2
    assert abs(N[k] / arith - 1) < 0.005
    flop = d2l.proxy_flops(p, c['tokens'], N[k])
    say(f'{k}: {N[k]:,} parameters (arithmetic {arith:,}; embedding '
        f'{p.vocab_size * p.num_hiddens:,}); {flop:.2g} FLOP per run')
TIER = (f'{CONFIG.upper()}: {N[CONFIG] / 1e6:.1f}M-parameter proxies, '
        f'2^{round(math.log2(C["tokens"]))} tokens per run')
say('this page reads', TIER)
```


四条都成立。参数计数也说明了代理自身的一些事：T1 代理的十分之九，其 460 万参数中的 420 万，是嵌入（embedding）表，它的两个 Transformer 块（Transformer block）大约持有 400,000。T2 代理有一半是嵌入。一个 T1 代理接近于一个“哪个词元跟在哪个词元后面”的模型，上面再加一点上下文（context），它所偏好的东西，只对那些先学会同样事情的模型，才构成关于混合的证据。当我们追问什么能够迁移（transfer）时，会回到这一点。

### 运行设计（The Run Design）
:label:`subsec_lm_mix_design`

该设计从两个 Dirichlet 分布抽取训练混合：六个浓度（concentration）1，在单纯形上均匀；六个浓度 0.3，把大部分质量放在某一权重很小的边附近。再加入三个靠近角点（corner）的固定混合，$(0.8, 0.1, 0.1)$ 及其置换（permutation）。没有它们，没有任何训练混合会把超过大约三分之二放在网页文本上，`t_dep` 的区域只能靠外推（extrapolation）到达；只从单纯形内部采样的设计，对其边缘说不了多少。四个留出混合用另一个随机种子从 Dirichlet(1) 抽取，从不用于拟合。其余运行测量噪声、实验臂与两项检查。每个纯域运行有三个随机种子，训练运行调度上的均匀混合再加四个随机种子，:numref:`subsec_lm_mix_choose` 的实验臂与 :numref:`subsec_lm_mix_anneal` 的退火实验臂各三个随机种子。检查在所选学习率的一半上训练三种混合，并在四倍词元上用两种调度训练均匀混合。没有任何权重超过 0.9。

```{.python .input #data-mixtures-design}
%%tab pytorch
TRAIN_W = np.vstack([d2l.sample_mixtures(n, DOMAINS, conc,
                                         C['design_seeds'][0], C['max_weight'])
                     for conc, n in C['train']] + [np.array(C['edges'])])
HELD_W = d2l.sample_mixtures(C['held'], DOMAINS, 1.0, C['design_seeds'][1],
                             C['max_weight'])
say(TAG, f'{len(TRAIN_W)} training mixtures (Dirichlet(1), Dirichlet(0.3), '
    f'{len(C["edges"])} near the corners) and {len(HELD_W)} held-out ones '
    f'(Dirichlet(1)), weights {DOMAINS}:')
say(pd.DataFrame(np.vstack([TRAIN_W, HELD_W]), columns=DOMAINS,
                 index=[f'train {k}' for k in range(len(TRAIN_W))]
                 + [f'held {k}' for k in range(len(HELD_W))]).round(3)
    .to_string())
SPECS = d2l.mix_run_specs(C)
for arm, W in (('train', TRAIN_W), ('held', HELD_W)):  # the launcher's design
    assert np.array_equal([s['weights'] for s in SPECS if s['arm'] == arm], W)
arms = collections.Counter(s['arm'] for s in SPECS)
say(f'{len(SPECS)} runs: ' + ', '.join(f'{n} {a}' for a, n in arms.items()))
```


两次留出抽取 `held 0` 与 `held 1` 碰巧几乎相等，都大约有 5% 代码，因此四个留出混合覆盖三个不同的点；其上的任何秩统计量（rank statistic）都是描述，而不是检验。

一次重新生成写出整个运行集。启动器先在均匀混合上、用运行词元的一半，从四个值里选出峰值学习率（peak learning rate）。然后它在所有可见 GPU 上按依赖顺序训练这些运行，拟合回归并用代码选出选定混合，训练 DoReMi 的权重，最后训练需要它们的实验臂。已登记的运行集是该设计的第二版。它原样保留第一版中第二版仍包含的 38 次运行，并加上额外随机种子、退火实验臂与检查的 27 次运行，事后用同一套代码在同一批卡上训练；指向已完成运行目录的启动器只训练缺失的那些。正常构建读取已登记的结果，该格断言它就是上面的设计，在这些池上用这个分词器训练。

```{.python .input #data-mixtures-regen}
%%tab pytorch
ROOT = pathlib.Path(d2l.__file__).resolve().parents[1]  # the book's repository
LAUNCHER = ROOT / 'tools' / 'run_mix_campaign.py'
if 'mix-t1' in RERUN:
    out_dir = os.path.join('..', 'data', 'lm', 'rerun', 'mix-t1')
    gpus = os.environ.get('CUDA_VISIBLE_DEVICES')  # one worker per card
    assert gpus, 'name the cards of the regeneration in CUDA_VISIBLE_DEVICES'
    t0 = time.time()
    subprocess.run([sys.executable, str(LAUNCHER), '--config', 't1', '--gpus',
                    gpus, '--out', out_dir, '--smoke-t2'], check=True)
    say(f'mix-t1: {(time.time() - t0) / 60:.1f} min wall clock')
    d2l.lm_save_rerun(ARTIFACTS['mix-t1'][1], lambda p: shutil.copy(
        os.path.join(out_dir, C['runs_key'] + '.json'), p))
RUNS_PATH = d2l.lm_artifact(RUNS_KEY, ARTIFACTS['mix-t1'][1]
                            if 'mix-t1' in RERUN else None)
with open(RUNS_PATH) as f:
    RUNS = json.load(f)
REC = {r['run_id']: r for r in RUNS['runs']}
# The run set is the design MIX_CONFIGS fixes, trained on these pools
assert RUNS['config'] == CONFIG and RUNS['tokens'] == C['tokens']
assert RUNS['mix_config'] == json.loads(json.dumps(C))
assert [r['run_id'] for r in RUNS['runs']] == [s['run_id'] for s in SPECS]
for s in SPECS:
    if s['weights'] is not None:
        assert REC[s['run_id']]['weights'] == s['weights'], s['run_id']
for d in DOMAINS:  # a local build must not stand in for the registered pool
    for here, ran in zip(meta[d], (RUNS['pools'][d], RUNS['val'][d])):
        assert here['sha256'] == ran['sha256'], f'{d}: not the runs\' pool'
        assert (here['tokenizer_sha256'] == ran['tokenizer_sha256']
                == d2l.R2_TOKENIZER_SHA256)
SEL, DOREMI_W = RUNS['selection'], RUNS['doremi']['weights']
assert (SEL['kind'], SEL['target']) == (C['select'], C['target'])
for s in C['arm_seeds']:  # the arms trained the selection and DoReMi's weights
    assert REC[f'regsel-s{s}']['weights'] == SEL['weights']
    assert REC[f'doremi-s{s}']['weights'] == DOREMI_W
    if f'staged-s{s}' in REC:  # a design without the anneal entry
        assert REC[f'staged-s{s}']['stages'] == [[C['stage_frac'],
                                                   SEL['weights']]]
for s in SPECS:  # fixed stages, rates and horizons as designed
    for k in ('stages', 'lr', 'tokens', 'max_epochs'):
        if s.get(k) is not None:
            assert REC[s['run_id']][k] == s[k], (s['run_id'], k)
say(TAG, f'{len(REC)} runs from {os.path.basename(RUNS_PATH)}; peak '
    f'learning rate {RUNS["lr_choice"]["chosen"]:g} (chosen on the uniform '
    'mixture: ' + ', '.join(f'{lr} -> {v:.4f} bpb' for lr, v in
                             RUNS['lr_choice']['mean_bpb'].items()) + ')')
```


在 T1 规模，学习率的选择清楚且落在内部：峰值 $2 \times 10^{-3}$ 在均匀混合上分别以 0.2 与 0.09 每字节比特胜过邻居 $10^{-3}$ 与 $4 \times 10^{-3}$。它只选一次，并用于每一次运行。按混合去调它会很诱人，因为每种混合有自己的最佳速率，但那样一来，损失上的差别就会把速率所做的事记到混合头上。
<!-- campaign: lm-mix-runs-t2-v1 -->

已登记的文件原则上可以是任何东西。下一格在这台机器上重训纯网页运行的前十六步，并把它的损失与记录下来的相比较。

```{.python .input #data-mixtures-live-check}
%%tab pytorch
if GPU and not RERUN:  # the regen cell checked the pool against the runs
    cfg = C['proxy']._replace(lr=REC['pure-web']['lr'])
    live = d2l.train_proxy_lm({'web': POOLS['web']}, {'web': 1.0},
                              C['tokens'], cfg, seed=0, log_every=10,
                              stop_tokens=2**20)
    logged = {s: l for s, _, l, _ in REC['pure-web']['log']}
    diff = max(abs(l - logged[s]) for s, _, l, _ in live['log'] if s % 10 == 0)
    say(TAG, f'pure-web, steps 10-{live["log"][-1][0]}: largest difference '
        f'from the registered losses {diff:.4f} nats (bf16; tolerance 0.02)')
    assert diff <= 0.02
else:
    say('live check skipped:', 'no GPU' if not GPU else
        'the regeneration above trained the same run')
```


同一次重新生成还在一块 RTX 4090 上对 T2 配置跑了一次短的冒烟测试（smoke test）：有无 `torch.compile` 的 100 步、一次检查点（checkpoint）、一次被杀掉的进程以及一次恢复（resume）。它测量 T2 实验活动将花费什么。*模型浮点运算利用率*（model FLOP utilization, MFU）是训练步达到的、占该卡峰值算术速率的份额，按 :numref:`sec_scaling-laws` 对 $N$ 个参数与 $D$ 个词元计 $6ND$ 次浮点运算（FLOP）。

```{.python .input #data-mixtures-smoke}
%%tab pytorch
SMOKE = RUNS.get('smoke')
two = lambda v: (v if not isinstance(v, float) else f'{v:.1e}' if 0 < abs(
    v) < 1e-3 else f'{float(f"{v:.2g}"):,g}')  # two significant figures
if SMOKE is None:
    say('no smoke record in this run set')
else:
    say(f'smoke of the {SMOKE["config"]} configuration on {SMOKE["device"]} '
        f'({SMOKE["steps"]} steps of {SMOKE["tokens_per_step"]:,} tokens):')
    say(pd.Series({k: two(SMOKE[k]) for k in (
        'n_params', 'tokens_per_s', 'tokens_per_s_compiled', 'mfu',
        'mfu_compiled', 'compile_seconds', 'peak_mem_gib',
        'resume_bf16_max_diff', 'rerun_bf16_max_diff', 'resume_fp32_max_diff',
        'campaign_compile', 'campaign_flop', 'predicted_a100_hours',
        'predicted_hours_here')}).to_string())
    assert SMOKE['resume_fp32_max_diff'] <= 1e-6
    assert SMOKE['resume_bf16_ok']  # 0.01 nats, deterministic kernels
```


T2 代理在编译（compile）后达到大约 30% MFU，峰值 8.4 GiB，并从检查点恢复而损失没有任何差别。同一 100 步的两次新鲜运行最多相差 0.03 奈特，因为这块卡上最快的 bf16 计算核（kernel）并不按固定顺序相加；因此重新生成的运行接近已登记的那些，而不是完全相同。整个 T2 设计，49 次运行、大约 $10^{18}$ 次浮点运算，在测得的利用率下大约合 3 个 A100 小时，或在一块 RTX 4090 上略多于五个小时。

现在回到开篇的第一层担忧。若混合的排名在训练中改变，就不能信任短运行来做选择。对 105 对训练混合中的每一对，我们比较它们在运行四分之一处与结束时的 `t_dep` 每字节比特。只有当两处差距都超过两次运行之差的噪声，即 $2\sqrt{2}$ 个随机种子标准差（standard deviation）时，一对才算交叉。训练运行共享同一个数据顺序（data order）随机种子，因此这一界是保守的。该格画出交叉最大的那一对，若没有一对合格，则画出早期差距最大的那一对。然后它打印三个纯域代理在每个域上的每字节比特，以及均匀混合按词元与按字节的损失。

```{.python .input #data-mixtures-opening-plot}
%%tab pytorch
def t_bpb(e, t=T_DEP):  # target-weighted bits per byte of one evaluation
    return float(sum(w * e[d]['bpb'] for w, d in zip(t, DOMAINS)))

def at_frac(rec, frac):
    return t_bpb(next(e for e in rec['evals'] if abs(e['frac'] - frac) < 1e-9)
                 ['domains'])

def seed_sd(frac):  # t_dep spread of the uniform seeds, pooled over both
    groups = [[at_frac(REC[f'{a}-s{s}'], frac) for s in C[k]] for a, k in (
        ('uniform-cos', 'cos_seeds'), ('uniform-wsd', 'arm_seeds'))]
    return math.sqrt(sum((len(g) - 1) * np.var(g, ddof=1) for g in groups)
                     / sum(len(g) - 1 for g in groups))

SD = {f: seed_sd(f) for f in (0.25, 1.0)}  # a gap of two runs: sqrt(2) SD
beyond_noise = lambda g: all(abs(x) > 2 * math.sqrt(2) * SD[f]
                             for x, f in zip(g[:2], (0.25, 1.0)))
train = [r for r in RUNS['runs'] if r['arm'] == 'train']
gaps = [(at_frac(a, 0.25) - at_frac(b, 0.25), at_frac(a, 1) - at_frac(b, 1),
         a, b) for a, b in itertools.combinations(train, 2)]
cross = [g for g in gaps if g[0] * g[1] < 0]
real_cross = [g for g in cross if beyond_noise(g)]
G = (max(real_cross, key=lambda g: abs(g[1])) if real_cross else
     max(gaps, key=lambda g: abs(g[0])))
A, B = G[2:]
say(TAG, f'{len(cross)} of {len(gaps)} pairs of training mixtures cross, '
    f'{len(real_cross)} with both gaps above 2 sqrt(2) seed SDs (SD '
    f'{SD[0.25]:.4f} at 25%, {SD[1.0]:.4f} at the end); ' + (
        'the pair with the largest final gap' if real_cross else
        'none beyond the noise: the pair with the largest early gap')
    + f': gap {G[0]:+.4f} at 25%, {G[1]:+.4f} at the end')
d2l.plot([[e['tokens'] for e in r['evals']] for r in (A, B)],
         [[t_bpb(e['domains']) for e in r['evals']] for r in (A, B)],
         'tokens', 't_dep bits per byte', legend=[
             'w = (' + ', '.join(f'{x:.2f}' for x in r['weights']) + ')'
             for r in (A, B)], figsize=(4.5, 3))
MATRIX = pd.DataFrame([[REC[f'pure-{a}']['final'][b]['bpb'] for b in DOMAINS]
                       for a in DOMAINS], columns=DOMAINS,
                      index=[f'trained on {a}' for a in DOMAINS])
say(TAG, 'bits per byte on each validation set (columns) of the '
    'pure-domain runs (rows):')
say(MATRIX.round(3).to_string())
say('each proxy is best on its own domain:', all(
    MATRIX.values[i, i] == MATRIX.values[:, i].min() for i in range(3)))
u = REC['uniform-wsd-s0']['final']
say(TAG, 'uniform mixture (WSD, seed 0) per domain:')
say(pd.DataFrame({d: dict(
    bytes_per_token=u[d]['n_bytes'] / u[d]['n_tokens'],
    bits_per_token=u[d]['nll'] / u[d]['n_tokens'] / math.log(2),
    bits_per_byte=u[d]['bpb']) for d in DOMAINS}).round(3).to_string())
```


在 T1 规模，这一担忧并未出现：大约十对里有一对在运行四分之一处与结束时交换位置，没有一对超过噪声。所画的那一对在两点都相差 0.15 每字节比特。这里早期排名预测晚期排名，这正是代理运行之所以可用；它还没有说小模型能预测大模型。

纯域矩阵说明混合为何是真正的选择。在 T1 规模，每个代理在自己的域上最好，对角线之外的代价又大又不对称。网页代理在 Python 上得 5.2 每字节比特，代码代理在网页文本上得 2.6，而数学代理在网页文本上达到 2.15，远更接近网页代理的 2.05。FineMath 是一组用英语散文写数学的网页，因此它所教的许多东西能带到网页文本上。最后一张表把先前的警告落到实处。按词元，代码看起来是最容易的域，5.1 比特对网页文本的 8.7；按字节它更难，2.1 对 1.9，因为一个 Python 词元代表更少的文本。
<!-- campaign: lm-mix-runs-t2-v1 -->

### 回归及其噪声底（Regression and Its Noise Floor）
:label:`subsec_lm_mix_floor`

三种回归把权重映射到按域的每字节比特。*岭回归*（ridge regression）对权重是线性的。由于三个权重之和为一，它们三个与一个截距（intercept）共线，因此岭回归使用两个自由权重与一个截距。*梯度提升*，浅树的集成（ensemble），是 RegMix 的学习器（learner）。第三种是 Ye 及其同事的*指数混合定律*（exponential mixing law），每个域 $i$ 一条曲线：

$$
b_i(\mathbf{w}) = c_i + k_i \exp\Bigl(\sum_j t_{ij} w_j\Bigr),
$$
:eqlabel:`eq_lm_mix_law`

每个域五个参数，从若干随机起点用最小二乘（least squares）拟合。负的 $t_{ii}$ 让域 $i$ 上的损失随其自身权重上升而下降，并在 $c_i$ 处走平；交叉项（cross term）$t_{ij}$ 说明其他域帮了多少或伤了多少。`choose_mixture` 在 5,000 个随机混合上最小化拟合出的目标损失，用 Nelder-Mead 把最好的一个打磨，权重写成 softmax，并停留在训练混合的凸包（convex hull）之内，也就是回归被拟合的地方。混合定律（mixing law）在任何运行之前就被固定为做选择的回归，理由与准确率（accuracy）无关。像岭回归这样对 $\mathbf{w}$ 线性的模型，预测出的目标损失也对 $\mathbf{w}$ 线性，而多面体（polytope）上的线性函数在顶点（vertex）取到最小值。岭回归永远只能选择所给区域的一个角点。该定律的指数可以把最优放在内部。

```{.python .input #data-mixtures-reg-defs}
%%tab pytorch
#@save
def fit_mixture_regression(W, L, kind='ridge', **kw):
    """A predictor f(w) -> per-domain losses fitted on mixtures W (n, m)
    and their losses L (n, k): 'ridge' on the first m - 1 weights and an
    intercept (alpha=1e-3, intercept not shrunk), 'gbm' (scikit-learn
    gradient boosting per output, seed 0) or 'mixlaw' (L_i = c_i + k_i
    exp(sum_j t_ij w_j) per output, least squares from `starts` seeded
    starts, default 8; init=params of an earlier fit is tried first).
    f takes (m,) or (n', m); f.params holds the fitted parameters."""
    W, L = np.asarray(W, dtype=float), np.asarray(L, dtype=float)
    design = lambda w: np.hstack([np.ones((len(w), 1)), w[:, :-1]])
    if kind == 'ridge':
        X = design(W)
        P = kw.get('alpha', 1e-3) * np.eye(X.shape[1])
        P[0, 0] = 0
        params = np.linalg.solve(X.T @ X + P, X.T @ L)
        predict = lambda w: design(w) @ params
    elif kind == 'gbm':
        from sklearn.ensemble import GradientBoostingRegressor
        opts = dict(n_estimators=200, learning_rate=0.05, max_depth=2)
        models = [GradientBoostingRegressor(random_state=0, **{**opts, **kw})
                  .fit(W, L[:, i]) for i in range(L.shape[1])]
        params = None
        predict = lambda w: np.stack([g.predict(w) for g in models], -1)
    elif kind == 'mixlaw':
        from scipy.optimize import least_squares
        rng, params = np.random.default_rng(0), []
        law = lambda p, w: p[0] + p[1] * np.exp(w @ p[2:])
        init, starts = kw.get('init'), kw.get('starts', 8)
        for i, y in enumerate(L.T):
            x0 = [] if init is None else [np.asarray(init[i], dtype=float)]
            x0 += [np.concatenate([[rng.uniform(0, y.min())],
                                   [rng.uniform(0.1, 2)],
                                   rng.normal(0, 1, W.shape[1])])
                   for _ in range(starts - len(x0))]
            fits = [least_squares(lambda p: law(p, W) - y, x, xtol=1e-15,
                                  ftol=1e-15, gtol=1e-15, max_nfev=5000)
                    for x in x0]
            params.append(min(fits, key=lambda r: r.cost).x)
        params = np.array(params)
        predict = lambda w: np.stack([law(p, w) for p in params], -1)
    else:
        raise ValueError(f'unknown kind {kind!r}')
    def f(w):
        w = np.asarray(w, dtype=float)
        return predict(w[None])[0] if w.ndim == 1 else predict(w)
    f.params = params
    return f

#@save
def choose_mixture(f, target, n_grid=5000, seed=0, max_weight=0.9,
                   within=None):
    """The mixture w with no weight above max_weight that minimizes the
    fitted target loss target @ f(w): the best of n_grid Dirichlet(1)
    points, polished by Nelder-Mead on w = softmax(z). within (n, m), if
    given, bounds the choice to the convex hull of those mixtures (where
    f was fitted, so the choice never rests on extrapolation). Returns
    (w, the predicted target loss)."""
    from scipy.optimize import minimize
    from scipy.spatial import Delaunay
    t = np.asarray(target, dtype=float)
    hull = None if within is None else Delaunay(np.asarray(within)[:, :-1])
    inside = lambda w: (np.ones(len(w), bool) if hull is None else
                        hull.find_simplex(w[:, :-1]) >= 0)
    G = d2l.sample_mixtures(n_grid, t, 1.0, seed, max_weight)
    G = G[inside(G)]
    vals = f(G) @ t
    softmax = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
    def loss(z):
        w = softmax(z)
        if w.max() > max_weight or not inside(w[None])[0]:
            return np.inf
        return float(f(w) @ t)
    res = minimize(loss, np.log(G[vals.argmin()]), method='Nelder-Mead',
                   options=dict(xatol=1e-8, fatol=1e-10, maxiter=4000))
    if res.fun < vals.min():
        return softmax(res.x), float(res.fun)
    return G[vals.argmin()], float(vals.min())
```


任何回归能做到多好？每一个测得的损失都带着来自数据顺序、标准差为 $\sigma$ 的噪声，我们用来对照预测的留出损失也同样嘈杂。因此无论预测器（predictor）多好，相对一次留出运行，都不能达到低于 $\sigma$ 的均方根误差（root-mean-square error）。拟合出的预测器还带着它所拟合的那些运行的噪声。取一个对 $p$ 个参数线性的模型，用最小二乘拟合到 $n$ 次运行，设计矩阵（design matrix）为 $\mathbf{X}$。它在新点 $\mathbf{x}$ 的预测是 $\hat y = \mathbf{x}^\top \hat{\boldsymbol\beta}$，且 $\hat{\boldsymbol\beta} - \boldsymbol\beta = (\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{X}^\top \boldsymbol\epsilon$，新观测是 $y = \mathbf{x}^\top \boldsymbol\beta + \epsilon'$，噪声独立。两项误差独立，因此

$$
\mathbb{E}\bigl[(\hat y - y)^2\bigr]
= \sigma^2 \bigl(1 + \mathbf{x}^\top (\mathbf{X}^\top \mathbf{X})^{-1}
\mathbf{x}\bigr),
\qquad
\frac{1}{n} \sum_{k=1}^{n} \mathbf{x}_k^\top (\mathbf{X}^\top
\mathbf{X})^{-1} \mathbf{x}_k = \frac{p}{n}.
$$
:eqlabel:`eq_lm_mix_floor`

第二个恒等式是帽矩阵（hat matrix）$\mathbf{X}(\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top$ 的迹（trace），等于 $p$。因此一个设定正确、有 $p$ 个参数的最小二乘模型，在设计点上平均达到均方根误差 $\sigma\sqrt{1 + p/n}$。我们把这一水平，连同对两个自由权重与一个截距线性的模型的 $p = 3$，称为*噪声底*（noise floor）。它是一把尺子，不是一条界。界是 $\sigma$，拟合参数更少的正确模型更接近它；混合定律每个域有五个参数，梯度提升更多。远高于噪声底的回归，是对函数形状搞错了。该格用模拟核验 :eqref:`eq_lm_mix_floor`，从训练运行调度上均匀混合的四个额外随机种子估计 $\sigma$，在训练运行上拟合三种回归，并只在留出运行上评判它们。

有两项设计事实限定这一比较。每一次训练与留出运行都使用同一个数据顺序随机种子，因此一部分噪声是共享的，从独立随机种子估出的噪声底，是留出误差所面对噪声的上界（upper bound）。同一套验证集选择学习率、拟合回归并给留出混合打分：“留出”指的是留出混合，而不是留出文本。这些选择的自由度（degrees of freedom）很少，一个学习率与两个自由权重，因此它们引入的偏差（bias）很小，但不是零。图的面板 (a) 对每个域画出预测对测得的每字节比特，带恒等线（identity line）与两倍噪声底的带；面板 (b) 把每一次运行放在单纯形上，按其 `t_dep` 损失着色，选定混合为一颗星。

```{.python .input #data-mixtures-regression}
%%tab pytorch
rng = np.random.default_rng(0)  # D4: n = 16 mixtures, linear truth
Wd, Wn = d2l.sample_mixtures(16, DOMAINS, 1.0, 0), d2l.sample_mixtures(
    200, DOMAINS, 1.0, 1)
beta, sigma = np.array([1.2, -0.3, 0.2]), 0.02
X, Xn = (np.hstack([np.ones((len(w), 1)), w[:, :2]]) for w in (Wd, Wn))
err = np.zeros(len(Wn))
for _ in range(5000):
    f = d2l.fit_mixture_regression(Wd, (X @ beta + sigma * rng.normal(
        size=16))[:, None], 'ridge', alpha=0.0)
    err += (f(Wn)[:, 0] - Xn @ beta - sigma * rng.normal(size=len(Wn)))**2
theory = sigma**2 * (1 + np.einsum('ij,jk,ik->i', Xn, np.linalg.inv(X.T @ X),
                                   Xn))
assert abs((err / 5000).mean() / theory.mean() - 1) < 0.03
say(f'D4: mean squared error at new mixtures {(err / 5000).mean():.3e}, '
    f'theory {theory.mean():.3e}; at the design points sigma^2 (1 + p/n) = '
    f'{sigma**2 * (1 + 3 / 16):.3e}')

final = lambda r: [REC[r]['final'][d]['bpb'] for d in DOMAINS]
cos = np.array([final(f'uniform-cos-s{s}') for s in C['cos_seeds']])
wsd = np.array([final(f'uniform-wsd-s{s}') for s in C['arm_seeds']])
sig_cos, sig_wsd = cos.std(0, ddof=1), wsd.std(0, ddof=1)
SIG_COS = math.sqrt((sig_cos**2).mean())  # over the domains, which are
SIG_SEED = math.sqrt((sig_wsd**2).mean())  # not independent: df = seeds - 1
train_ids = [r['run_id'] for r in RUNS['runs'] if r['arm'] == 'train']
held_ids = [r['run_id'] for r in RUNS['runs'] if r['arm'] == 'held']
Wt, Lt = (np.array([REC[r]['weights'] for r in train_ids]),
          np.array([final(r) for r in train_ids]))
Wh, Lh = (np.array([REC[r]['weights'] for r in held_ids]),
          np.array([final(r) for r in held_ids]))
FLOOR = SIG_COS * math.sqrt(1 + 3 / len(train_ids))
FITS = {k: d2l.fit_mixture_regression(Wt, Lt, k)
        for k in ('ridge', 'gbm', 'mixlaw')}
PRED = {k: f(Wh) for k, f in FITS.items()}
noise = {'sigma_cos': sig_cos, 'sigma_seed (WSD)': sig_wsd,
         'floor sigma_cos sqrt(1 + p/n)': np.full(3, FLOOR)}
noise.update({f'RMSE {k}': np.sqrt(((P - Lh)**2).mean(0))
              for k, P in PRED.items()})
noise.update({f'MAE {k}': np.abs(P - Lh).mean(0) for k, P in PRED.items()})
noise.update({f'Spearman {k}': [stats.spearmanr(P[:, i], Lh[:, i])[0]
                                for i in range(3)] for k, P in PRED.items()})
say(TAG, f'{len(train_ids)} training and {len(held_ids)} held-out runs; '
    f'pooled sigma_cos {SIG_COS:.4f}, sigma_seed {SIG_SEED:.4f} bits per '
    f'byte (ratio {max(SIG_COS, SIG_SEED) / min(SIG_COS, SIG_SEED):.1f})')
say(pd.DataFrame(noise, index=DOMAINS).T.round(4).to_string())
DF = len(C['cos_seeds']) - 1  # the seeds, not the domains, are independent
FLOOR_CI = FLOOR * np.sqrt(DF / stats.chi2.ppf([0.975, 0.025], DF))
rmse = math.sqrt(((PRED[C['select']] - Lh)**2).mean())
say(f'floor {FLOOR:.4f} (95% interval from {len(C["cos_seeds"])} seeds, '
    f'{DF} degrees of freedom: {FLOOR_CI[0]:.4f}-{FLOOR_CI[1]:.4f}); '
    f'{C["select"]} (the selecting '
    f'regression), held-out RMSE over all domains {rmse:.4f}:',
    'reaches only the noise floor' if rmse <= 1.5 * FLOOR else
    'does not reach the noise floor')

fig, axes = d2l.plt.subplots(1, 4, figsize=(13, 3.4), gridspec_kw=dict(
    width_ratios=(1, 1, 1, 1.5)))
for i, (ax, d) in enumerate(zip(axes, DOMAINS)):  # (a) one panel per domain
    lo, hi = Lh[:, i].min() - 3 * FLOOR, Lh[:, i].max() + 3 * FLOOR
    d2l.plot([P[:, i] for P in PRED.values()] + [[lo, hi]],
             [Lh[:, i]] * 3 + [[lo, hi]], f'predicted ({d})',
             'measured bits per byte' if i == 0 else None,
             legend=list(PRED) + ['identity'] if i == 0 else None,
             fmts=('o', 's', '^', 'k-'), axes=ax)
    ax.fill_between([lo, hi], [lo - 2 * FLOOR, hi - 2 * FLOOR],
                    [lo + 2 * FLOOR, hi + 2 * FLOOR], color='0.85', zorder=0)
ax2 = axes[3]  # (b) the simplex
ids = train_ids + held_ids + [r['run_id'] for r in RUNS['runs']
                              if r['arm'] in ('pure', 'uniform-cos')]
pts = d2l.barycentric(np.array([REC[r]['weights'] for r in ids]))
dots = ax2.scatter(*pts.T, c=[T_DEP @ final(r) for r in ids], cmap='viridis')
ax2.plot(*d2l.barycentric(np.array([RUNS['selection']['weights']])).T, '*',
         color='red', markersize=16, label='selected')
ax2.plot(*d2l.barycentric(np.vstack([np.eye(3), np.eye(3)[:1]])).T, 'k-',
         linewidth=0.8)
for (x, y), d in zip(d2l.barycentric(np.eye(3)), DOMAINS):
    ax2.annotate(d, (x, y), xytext=(0, -14 if y == 0 else 6),
                 textcoords='offset points', ha='center')
ax2.set_aspect('equal')
ax2.axis('off')
ax2.legend(loc='upper left', fontsize='small')
bar = fig.colorbar(dots, ax=ax2, label='t_dep bits per byte', shrink=0.8)
fig.tight_layout()
```


模拟与公式相符到百分之零点几以内。在真实运行上，在 T1 规模，噪声底大约是 0.01 每字节比特。它的 $\sigma$ 建立在四次运行上，因此只是粗略已知：95% 区间把随机种子、而不是每次运行的三个相关域，当作独立测量，大约从 0.006 到 0.04。在三个域上没有任何回归达到噪声底，在代码上没有一个接近；只有在网页文本上，那里每一个损失都彼此接近，混合定律与梯度提升才落到它下面。梯度提升最接近，留出误差（held-out error）大约 0.03，岭回归大约 0.06，混合定律大约 0.07。该定律的误差几乎全在一个域：在网页文本上它预测到千分之几，在代码上它偏差大约 0.12。代码的损失在其权重从零上升时陡降，网页代理在 Python 上得 5.2 每字节比特，两个留出混合停在 5% 代码，正是单条指数最难跟上的区域。因此这一方法在这一规模上的限度是定律的形状，而不是运行次数，因为更多运行降低噪声底，却不降低偏差。对训练混合的良好拟合对此什么也说明不了：该定律对十五次训练运行每个域有五个参数，梯度提升几乎可以精确匹配其训练点。
<!-- campaign: lm-mix-runs-t2-v1 -->

## 选择一种混合（Choosing a Mixture）
:label:`subsec_lm_mix_choose`

手里有了拟合函数，选择就是一次优化。该格最小化每一种回归对 `t_dep` 损失的预测，并对混合定律再做 `t_avg`、以及去掉训练凸包约束的版本。然后它在训练运行的 200 次自助法（bootstrap）重抽样（resample）上重新拟合该定律，看数据把所选权重确定到什么程度。

```{.python .input #data-mixtures-choose}
%%tab pytorch
pick = lambda f, t, W=Wt: d2l.choose_mixture(f, t, max_weight=C[
    'max_weight'], within=W)
choice = {k: pick(f, T_DEP) for k, f in FITS.items()}
choice[f'{C["select"]}, t_avg'] = pick(FITS[C['select']], T_AVG)
choice[f'{C["select"]}, no hull'] = pick(FITS[C['select']], T_DEP, None)
assert np.allclose(choice[C['select']][0], SEL['weights'], atol=1e-6), (
    'the launcher chose another mixture')
assert abs(choice[C['select']][1] - SEL['predicted']) < 1e-9
HULL = spatial.Delaunay(Wt[:, :-1])  # the region the regression has seen
say(TAG, 'selected mixtures (weights web, code, math) and their predicted '
    'target-weighted bits per byte (the last one free of the hull bound):')
for k, (w, v) in choice.items():
    where = ('inside the training mixtures' if HULL.find_simplex(w[:-1]) >= 0
             else 'extrapolated')
    say(f'  {k:18s} w = ({", ".join(f"{x:.3f}" for x in w)}), predicted '
        f'{v:.4f}, {where}')
B = 200  # bootstrap refits; the mixing law starts from the full fit
warm = (dict(init=FITS['mixlaw'].params, starts=1)
        if C['select'] == 'mixlaw' else {})
rng, boot = np.random.default_rng(0), []
for _ in range(B):
    k = rng.integers(0, len(Wt), len(Wt))
    boot.append(pick(d2l.fit_mixture_regression(Wt[k], Lt[k], C['select'],
                                                 **warm), T_DEP, Wt[k]))
bw, bv = np.array([w for w, _ in boot]), np.array([v for _, v in boot])
lo, hi = np.percentile(bv, [2.5, 97.5])
say(f'{C["select"]} on {B} bootstrap resamples of the training runs: '
    f'predicted t_dep {np.median(bv):.4f} [{lo:.4f}, {hi:.4f}]; weights '
    'from ' + ', '.join(f'{d} {a:.2f}-{b:.2f}' for d, a, b in zip(
        DOMAINS, *np.percentile(bw, [2.5, 97.5], axis=0))))
```


在 T1 规模选出的混合，是本节里读者最不会料到的结果。对一个把 70% 权重放在网页文本上的目标，混合定律选择每个域大约三分之一，$(0.34, 0.31, 0.35)$。在拟合出的定律里，网页损失几乎不随网页权重移动，而代码与数学上的损失随其自身权重陡降，因此优化器（optimizer）把词元从网页文本移到代码与数学；下一格查看那条平坦曲线背后的运行。这一选择是关于这些代理的陈述，不是给偏重网页的部署的建议，:numref:`subsec_lm_mix_transfer` 发现更大的代理会把它移向网页文本。没有凸包约束时该定律选出同一点，因此它并没有被压在其数据的边缘。岭回归如所承诺，选出一个角点，固定混合 $(0.1, 0.8, 0.1)$；梯度提升选出 $(0.24, 0.55, 0.22)$。对 `t_avg`，该定律把权重从网页文本移到数学，$(0.20, 0.36, 0.43)$。自助法令人清醒：跨重抽样，每个权重在大约 0.15 的范围内移动，网页从 0.25 到 0.38，代码从 0.24 到 0.43。这些运行确定的是一个邻域（neighborhood），而不是一个点。
<!-- campaign: lm-mix-runs-t2-v1 -->

平坦的网页曲线值得单独看一眼，因为纯网页运行在网页文本上的得分，比几种网页更少的混合还差，而更多网页词元本不该如此。该格打印训练调度上每一次运行的网页损失对其网页权重、纯域运行的随机种子散布，以及三种混合在所选峰值速率（peak rate）与其一半处的结果。

```{.python .input #data-mixtures-web-weight}
%%tab pytorch
cos_runs = [r for r in REC if REC[r]['arm'] in (
    'pure', 'pure-seed', 'train', 'held', 'uniform-cos')]  # the chosen rate
WEB = pd.DataFrame(dict(web_weight=[REC[r]['weights'][0] for r in cos_runs],
                        web_bpb=[REC[r]['final']['web']['bpb']
                                 for r in cos_runs]))
band = pd.cut(WEB.web_weight, [-0.01, 0.2, 0.4, 0.6, 0.85, 1.0])
say(TAG, 'web bits per byte of the runs on the training schedule, by web '
    f'weight (peak rate {RUNS["lr_choice"]["chosen"]:g}):')
say(WEB.groupby(band, observed=True).web_bpb.agg(
    ['count', 'mean', 'min', 'max']).round(4).to_string())
same = lambda r, w: np.allclose(REC[r]['weights'], w)
def spread(ids, d):  # mean and seed SD of a domain's bits per byte
    v = np.array([REC[i]['final'][d]['bpb'] for i in ids])
    return v.mean(), v.std(ddof=1) if len(v) > 1 else float('nan'), len(v)
for d, w in zip(DOMAINS, np.eye(3)):
    m, sd, n = spread([r for r in cos_runs if REC[r]['arm'].startswith(
        'pure') and same(r, w)], d)
    say(f'  pure-{d} on {d}: {m:.4f}, seed SD {sd:.4f} ({n} seeds)')
m, sd, n = spread([f'uniform-cos-s{s}' for s in C['cos_seeds']], 'web')
say(f'  uniform on web: {m:.4f}, seed SD {sd:.4f} ({n} seeds)')
chk = C['lr_check']
say(TAG, 'the same mixtures at two peak rates, web bits per byte:')
for name, w in chk['mixtures'].items():
    parts = []
    for lr, ids in ((RUNS['lr_choice']['chosen'], [
            r for r in cos_runs if same(r, w)]), (chk['lr'], [
            f'lrcheck-{name}-s{s}' for s in chk['seeds']])):
        m, sd, n = spread(ids, 'web')
        parts.append(f'{lr:g}: {m:.4f}' + (f' (SD {sd:.4f}, {n} seeds)'
                                           if n > 1 else ' (1 seed)'))
    say(f'  {name:8s} {tuple(round(x, 3) for x in w)}  ' + '; '.join(parts))
```


在这些混合当中，在 T1 规模网页损失几乎是平的：从 20% 到 85% 网页文本，它从大约 2.00 移到大约 1.98 每字节比特，而网页文本少于 20% 的运行可以丢掉半个比特。纯网页运行并不延续这条曲线。它们的均值大约 2.03，比 60% 到 85% 网页文本的混合更差，三个随机种子从 2.00 散到 2.05，随机种子标准差大约 0.025，而同一文本上均匀混合是 0.004；纯代码与纯数学运行在自己的域上同样不稳。在峰值速率的一半处，纯网页运行更稳，并落在 80% 网页混合的大约一个随机种子偏差之内（2.04 对 2.03），而均匀混合落在它们后面（2.07）。因此该设计在均匀混合上选出的速率，对只读单一域的代理来说太高，纯网页文本处的下降来自它，而不是来自其他域把网页文本教得比网页文本自己更好。选择并不建立在这些运行上：回归是在十五个训练混合上拟合的，其中没有一个是单一域。
<!-- campaign: lm-mix-runs-t2-v1 -->

若我们在看到留出误差之后再挑回归，就会挑梯度提升与一种偏重代码的混合。做选择的回归与目标事先固定这一规则，正是防止两种回归、两个目标与一个凸包约束变成一份菜单的东西。

### DoReMi
:label:`subsec_lm_mix_doremi`

DoReMi（Xie 及其同事，2023）不用回归来选择权重，并且在所优化的东西上有一处不同。它在默认混合上训练一个参考模型（reference model）。然后它训练一个代理，其在域上的损失权重 $\boldsymbol\alpha$ 在训练中被调整，以最大化代理相对参考的*超出*（excess）损失，从而使代理在它落后参考最多的域上最用力。这是一场极小极大（minimax）博弈（game），$\min_\theta \max_{\boldsymbol\alpha \in \Delta} \sum_i \alpha_i (\ell_i(\theta) - \ell_{\textrm{ref},i})$，权重上的那一步有闭式（closed form）。以 $g_{t,i}$ 为域 $i$ 在第 $t$ 步的超出损失，

$$
\boldsymbol\alpha_{t+1}
= \mathop{\mathrm{argmax}}_{\boldsymbol\alpha \in \Delta}
\langle \boldsymbol\alpha, \mathbf{g}_t \rangle
- \frac{1}{\eta} \textrm{KL}(\boldsymbol\alpha \,\|\, \boldsymbol\alpha_t)
\quad\Longrightarrow\quad
\alpha_{t+1,i} = \frac{\alpha_{t,i}\, e^{\eta g_{t,i}}}
{\sum_j \alpha_{t,j}\, e^{\eta g_{t,j}}},
$$
:eqlabel:`eq_lm_mix_doremi`

这由把拉格朗日函数（Lagrangian）的导数设为零得到：驻点（stationary point）条件给出 $\log(\alpha_i / \alpha_{t,i}) = \eta g_i$ 加上一个常数，归一化（normalization）固定该常数。然后权重与均匀分布（uniform distribution）的一点点混合，并对所有步取平均，该平均就是更大模型所训练的混合。超出损失在按域平均之前，相对参考模型在同一批量（batch）的同一词元上的损失，按词元在零处截断（clipping）。论文用一个 2.8 亿参数的代理，在 Pile 上为一个 80 亿参数的模型设定权重。我们的缩微版（miniature）用 T1 代理跟随它，把第一个均匀混合实验臂的最终检查点当作参考。

```{.python .input #data-mixtures-doremi-def}
%%tab pytorch
#@save
def doremi_weights(ref_model, proxy_model, domain_batches, steps, cfg,
                   eta=1.0, smooth=1e-3, *, lr=None):
    """DoReMi's domain weights: train proxy_model on the alpha-weighted
    domain losses while alpha follows each domain's excess loss over the
    frozen ref_model (per token, clipped at 0) by multiplicative weights.
    domain_batches(step) gives {domain: LongTensor (b, seq_len + 1)};
    lr(step) is the learning rate (default cfg.lr). Returns the
    step-averaged alpha and the per-step trace."""
    opt, trace, alpha = d2l._proxy_optimizer(proxy_model, cfg), [], None
    ref_model.eval()
    for step in range(steps):
        batches = domain_batches(step)
        if alpha is None:
            alpha = np.full(len(batches), 1 / len(batches))
        excess = []
        with torch.no_grad():  # both models on the same tokens
            for X in batches.values():
                nll = [torch.cat([d2l._per_token_nll(m, Xm, cfg) for Xm in
                                  X.split(cfg.micro_batch)])
                       for m in (proxy_model, ref_model)]
                excess.append(d2l._doremi_excess(*nll))
        alpha = d2l._doremi_step(alpha, excess, eta, smooth)
        for g in opt.param_groups:
            g['lr'] = cfg.lr if lr is None else lr(step)
        for a, X in zip(alpha, batches.values()):  # step on sum_i alpha_i l_i
            for Xm in X.split(cfg.micro_batch):
                (a * d2l._per_token_nll(proxy_model, Xm, cfg).mean()
                 * len(Xm) / len(X)).backward()
        nn.utils.clip_grad_norm_(proxy_model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        trace.append(dict(alpha=alpha.tolist(), excess=excess))
    return np.mean([t['alpha'] for t in trace], 0), trace
```


该格把闭式步与数值最大化相比较，并在一个已知鞍点（saddle point）的、三个二次损失的玩具上运行这场博弈。它构造一个批量，在其上截断一个域的平均超出损失会完全没有信号，而按词元截断则有。然后它打印已登记运行的权重。

```{.python .input #data-mixtures-doremi}
%%tab pytorch
a_t, g, eta = np.array([0.5, 0.3, 0.2]), np.array([0.4, 1.0, -0.2]), 0.7
softmax = lambda z: np.exp(z - z.max()) / np.exp(z - z.max()).sum()
kl_obj = lambda z: -(softmax(z) @ g - np.sum(softmax(z) * np.log(
    softmax(z) / a_t)) / eta)  # <alpha, g> - KL(alpha || alpha_t) / eta
num = softmax(optimize.minimize(kl_obj, np.zeros(3), method='BFGS',
                                options=dict(gtol=1e-12)).x)
gap = np.abs(num - d2l._doremi_step(a_t, g, eta, 0.0)).max()
assert gap < 1e-8
c, theta, alpha, path = np.array([0.0, 1.0, 3.0]), 0.0, np.full(3, 1 / 3), []
for _ in range(20000):  # l_i = (theta - c_i)^2, reference loss 0
    alpha = d2l._doremi_step(alpha, (theta - c)**2, 0.05, 1e-3)
    theta -= 0.01 * 2 * alpha @ (theta - c)
    path.append(alpha)
grid = np.linspace(-1, 4, 501)
A_ub = -((grid[None] - c[:, None])**2).T  # max v s.t. sum_i a_i l_i >= v
lp = optimize.linprog(np.r_[np.zeros(3), -1], A_ub=np.c_[A_ub, np.ones(
    len(grid))], b_ub=np.zeros(len(grid)), A_eq=[[1, 1, 1, 0]], b_eq=[1],
                      bounds=[(0, 1)] * 3 + [(None, None)])
saddle = np.abs(np.mean(path, 0) - lp.x[:3]).max()
assert saddle < 0.02
say(f'D3: closed-form step = numerical maximizer to {gap:.1e}; averaged '
    f'weights {np.mean(path, 0).round(3)} vs the saddle '
    f'{lp.x[:3].round(3)} (largest gap {saddle:.3f})')
torch.manual_seed(0)
ref, prox = (d2l._proxy_model(tiny, seed) for seed in (0, 1))
Xd = torch.randint(0, tiny.vocab_size, (2, tiny.seq_len + 1))
with torch.no_grad():
    lp_, lr_ = (d2l._per_token_nll(m, Xd, tiny) for m in (prox, ref))
per_token = torch.clamp(lp_ - lr_, min=0).mean().item()
per_domain = max((lp_ - lr_).mean().item(), 0.0)
_, tr = d2l.doremi_weights(ref, prox, lambda k: {'d': Xd}, 1, tiny)
assert abs(tr[0]['excess'][0] - per_token) < 1e-6
assert abs(per_domain - per_token) > 1e-3  # domain-level clipping differs
say(f'excess loss of a random batch: per token {per_token:.4f}, from the '
    f'domain mean {per_domain:.4f}; doremi_weights used '
    f'{tr[0]["excess"][0]:.4f}')
DOREMI_W = np.array(RUNS['doremi']['weights'])
steps = [0, len(RUNS['doremi']['trace']) // 4, len(RUNS['doremi']['trace'])
         // 2, len(RUNS['doremi']['trace']) - 1]
say(TAG, 'DoReMi weights (step average):', dict(zip(
    DOMAINS, DOREMI_W.round(3).tolist())), '| alpha at steps', {
    s + 1: np.round(RUNS['doremi']['trace'][s]['alpha'], 3).tolist()
    for s in steps})
```


这一步与玩具都与其推导相符。截断检查说明顺序为何要紧：在随机批量上，该域的平均超出损失为零，因此截断它什么也得不到，而按词元的截断保住代理在某些词元上更差的那 0.05 奈特。在 T1 规模，DoReMi 抬高代码并压低网页文本，$(0.17, 0.47, 0.36)$。该平均背后的轨迹在摆动：代码在四分之一处持有四分之三的权重，在一半处持有四分之一。只有 256 步时，如此不安分的序列的平均是一个嘈杂估计；论文的运行有许多千步之长。也请注意 DoReMi 是为什么而建的。它的博弈 :eqref:`eq_lm_mix_doremi` 给代理落后参考最多的域加权；它既不针对 `t_dep`，也不针对平均损失，因此没有理由指望它的混合在任一目标上获胜。
<!-- campaign: lm-mix-runs-t2-v1 -->

### 四个实验臂的比较（Four Arms Compared）
:label:`subsec_lm_mix_arms`

现在用各三个数据顺序随机种子训练三种混合：均匀、回归为 `t_dep` 选出的，以及 DoReMi 的权重。三者都用同一峰值的平稳后衰减（stable-then-decay）调度，从而只有数据不同，并且每个实验臂的随机种子 $s$ 与均匀实验臂的随机种子 $s$ 比较，后者以相同顺序看见其数据。只有三个随机种子时，任何自助法区间都说明不了多少，因此规则是直截了当的：只有当三个成对差（paired difference）同号、且其均值超过均匀实验臂的两个随机种子标准差时，一个实验臂才算与均匀不同。这些实验臂使用与训练运行不同的调度，因此它们的损失只彼此比较，从不与回归的预测比较。

```{.python .input #data-mixtures-arms}
%%tab pytorch
ARMS = ('uniform', 'regsel', 'doremi') + (('staged',) if 'staged-s0' in REC
                                         else ())
SEEDS = C['arm_seeds']
T = {a: np.array([T_DEP @ final(f'{"uniform-wsd" if a == "uniform" else a}'
                                f'-s{s}') for s in SEEDS]) for a in ARMS}
sig_t = T['uniform'].std(ddof=1)  # sigma_seed of t_dep bits per byte
rows = []
for a in ARMS:
    w = REC[f'{"uniform-wsd" if a == "uniform" else a}-s0']
    d = T[a] - T['uniform']
    real = a != 'uniform' and len(set(np.sign(d))) == 1 and abs(
        d.mean()) > 2 * sig_t
    rows.append(dict(arm=a, weights=np.round(w['weights'], 3).tolist(),
                     t_dep_mean=T[a].mean(),
                     diffs=np.round(d, 4).tolist(), real=real,
                     margin=abs(d.mean()) / (2 * sig_t)))  # rule needs > 1
ARM_TABLE = pd.DataFrame(rows)
say(TAG, f'sigma_seed of t_dep bits per byte {sig_t:.4f} (3 uniform '
    'seeds); differences seed-paired with uniform; margin = |mean '
    'difference| / (2 sigma_seed):')
say(ARM_TABLE.round(4).to_string(index=False))
ARM_DOMAINS = pd.DataFrame({a: dict(zip(DOMAINS, np.mean([final(
    f'{"uniform-wsd" if a == "uniform" else a}-s{s}') for s in SEEDS], 0)))
    for a in ARMS}).T  # DoReMi's objective is no single target
ARM_DOMAINS['t_dep'] = ARM_DOMAINS[list(DOMAINS)].values @ T_DEP
ARM_DOMAINS['t_avg'] = ARM_DOMAINS[list(DOMAINS)].values @ T_AVG
say(TAG, 'mean bits per byte of each arm over its seeds:')
say(ARM_DOMAINS.round(4).to_string())
ax = d2l.plot_intervals(
    list(ARMS), {'mean': ([T[a].mean() for a in ARMS],) * 3}, 'arm',
    't_dep bits per byte', reference=T['uniform'].mean(),
    marks={'seeds': ('.', {'mean': (np.repeat(np.arange(len(ARMS)),
                                              len(SEEDS)),
                                    np.concatenate([T[a] for a in ARMS]))})})
band = ax.axhspan(T['uniform'].mean() - 2 * sig_t,
                  T['uniform'].mean() + 2 * sig_t, color='0.85', zorder=0)
```


在 T1 规模，回归的实验臂在三个随机种子上都领先均匀，在 `t_dep` 上大约 0.007 每字节比特，落在噪声之内；这并不奇怪，因为选定混合接近均匀。DoReMi 的实验臂在 `t_dep` 上落后大约 0.01 到 0.02。规则称其为真实，但余量很小，重新生成运行集会把单次运行移动最多大约 0.02 每字节比特，因此我们把它读成“在 `t_dep` 上差大约 0.01，处在噪声边缘”。按域的表解释了符号。DoReMi 额外的代码权重把代码损失降低大约 0.1 每字节比特，并把网页损失抬高大约 0.05，而 `t_dep` 以 0.7 给网页文本加权。在平均目标上，同一实验臂比均匀好大约 0.025。一种方法，两个目标，两种裁决：一种混合只对一个说出来的目标才算好，而 DoReMi 的目标不是我们的任何一个。
<!-- campaign: lm-mix-runs-t2-v1 -->

## 退火与课程（Annealing and Curricula）
:label:`subsec_lm_mix_anneal`

另一个问题是，一种混合在训练中何时被读是否要紧。在 :numref:`sec_scheduler` 的平稳后衰减调度下，学习率在训练的大部分时间停在峰值，然后在最后五分之一的步上降到一个小值。模型最贴合它在学习率下降时所读的东西，这提示把最好的数据留到最后。这就是*退火*，如今已是标准做法。SmolLM2 的最后阶段，其 11 万亿词元的最后 10%，把数学抬到混合的 14%、代码抬到 24%，使用直到那时才放出的 FineMath 与教育代码（educational code），好让它们最算数。我们的缩微版是*退火*实验臂：80% 的词元用均匀混合，然后在数学角点 $(0.1, 0.1, 0.8)$ 上衰减。一个*近因*（recency）实验臂做同样的事，但在最后十分之一的步回到均匀混合，这问的是一旦训练在一般数据上继续，增益是否还在。二者都按随机种子与均匀实验臂成对。该格画出按域的曲线并标出阶段边界，并打印衰减期间每个域损失的变化，实验臂减去均匀。它还在 T1 的运行长度与四倍步数上，比较均匀混合上的两种调度。

```{.python .input #data-mixtures-staged}
%%tab pytorch
curve = lambda a, d: np.mean([[e['domains'][d]['bpb'] for e in REC[
    f'{a}-s{s}']['evals']] for s in SEEDS], 0)
ANNEAL = 'anneal' if 'anneal-s0' in REC else 'staged'
arms = ['uniform-wsd', ANNEAL] + (['recency'] if 'recency-s0' in REC else [])
run0 = REC[f'{ANNEAL}-s0']
x = [e['tokens'] for e in run0['evals']]
n_steps = run0['steps']
stages = REC[f'{arms[-1]}-s0']['stages']
starts = [n_steps - round((1 - f) * n_steps) for f, _ in stages]
fig, axes = d2l.plt.subplots(1, 3, figsize=(11, 3), sharex=True)
for ax, d in zip(axes, DOMAINS):
    d2l.plot(x, [curve(a, d) for a in arms], 'tokens', f'{d} bits per byte',
             legend=['uniform'] + arms[1:], axes=ax)
    for st in starts:  # each stage boundary
        ax.axvline(st * run0['tokens'] // n_steps, color='black',
                   linestyle=':', linewidth=1)
fig.tight_layout()
k0 = max(k for k, e in enumerate(run0['evals']) if e['step'] <= starts[0])
def paired(a, d, k):  # arm minus uniform, seed by seed, at evaluation k
    return np.array([REC[f'{a}-s{s}']['evals'][k]['domains'][d]['bpb']
                     - REC[f'uniform-wsd-s{s}']['evals'][k]['domains'][d][
                         'bpb'] for s in SEEDS])
say(TAG, 'stages of the', ', '.join(f'{a}: {REC[a + "-s0"]["stages"]}'
                                    for a in arms[1:]))
say(f'change during the decay (from step {starts[0]}), arm minus uniform, '
    f'seed-paired, bits per byte (mean, then the {len(SEEDS)} seeds):')
CHANGE = {}
for a in arms[1:]:
    for d in DOMAINS:
        c = paired(a, d, -1) - paired(a, d, k0)
        CHANGE[a, d] = c
        say(f'  {a:8s} {d:5s} {c.mean():+.4f}  {np.round(c, 4).tolist()}')
if 'recency' in arms:
    kept = CHANGE['recency', 'math'].mean() / CHANGE[ANNEAL, 'math'].mean()
    say(f'share of the mathematics gain left after the last '
        f'{1 - stages[1][0]:.0%} of the steps on uniform: {kept:.2f}')
if 'horizon-cos-s0' in REC:  # the schedules at two horizons, uniform mixture
    t_of = lambda a, seeds: np.array([T_DEP @ final(f'{a}-s{s}')
                                      for s in seeds])
    hs = C['horizon']['seeds']
    say(TAG, 'uniform mixture, t_dep bits per byte, cosine and '
        'stable-then-decay at the same peak:')
    for k, (cos_, wsd_) in ((1, (t_of('uniform-cos', C['cos_seeds']),
                                 t_of('uniform-wsd', SEEDS))),
                            (C['horizon']['factor'], (t_of('horizon-cos', hs),
                                                      t_of('horizon-wsd', hs)))):
        say(f'  {k * n_steps:5d} steps: cosine {cos_.mean():.4f} '
            f'({len(cos_)} seeds), stable-then-decay {wsd_.mean():.4f} '
            f'({len(wsd_)} seeds), gap {cos_.mean() - wsd_.mean():.4f}')
```


在 T1 规模，衰减在三个随机种子上都做出配方所预期的事。在学习率下降时读数学，相对均匀实验臂把数学损失降低大约 0.04 每字节比特，并把网页与代码损失分别抬高大约 0.02 与 0.07：模型最贴合它最后读到的东西。近因实验臂在十分之一的步回到均匀数据之后，保住大约三分之二的数学增益，并吐回网页文本与代码上大约一半的代价。因此退火增益的一部分，在这一规模大约三分之一，就是最朴素意义上的近因，并且数据一变它就消退。调度本身也要紧。在同一峰值速率下，均匀混合在平稳后衰减下，256 步之后在 `t_dep` 上比余弦（cosine）低大约 0.1 每字节比特，四倍步数之后低大约 0.05；差距随运行长度缩小，这就是为什么这些实验臂——全都在一种调度上——只彼此比较。
<!-- campaign: lm-mix-runs-t2-v1 -->

### 退火收益与近因（Annealing Gains and Recency）
:label:`subsec_lm_mix_recency`

更难的问题是退火增益意味着什么。若衰减在数学与问答对上运行，数学与问答（question answering）基准（benchmark）上的分数会上升，而且上升得很快。那一上升的一部分可以是*近因*：模型适应了它最后所读内容的格式（format）与词表，而不是获得了一种它原先没有的技能（skill），这类增益在训练于其他数据上继续时会消退。两项检查把这两种情形分开。一项测量退火域上、不像任何基准的留出数据的损失；另一项在退火之后于一般混合上继续训练，并问增益是否还在；上面的近因实验臂就是第二项检查的缩微版，在 T1 规模其数学增益的三分之一没有保住。Blakeney 及其同事（2024）提出在训练结束时对域做上采样（upsampling），作为检验哪些数据有帮助的廉价办法，该方法因其快而有价值。它不应被读成退火结束之后模型能做什么的度量。去污染（decontamination），如 :numref:`sec_lm_dedup`，在这里加倍要紧，因为退火数据常常被写成看起来像测试题。

### 两个已发布模型的课程（Curricula of Two Released Models）
:label:`subsec_lm_mix_cases`

Olmo 3 以少见的细节记录其数据，把它读成对上面一切的案例研究（case study），比把它当作可照抄的配方更好
:cite:`OLMo3.2025`。它的池 Dolma 3 持有 9.3 万亿词元，几乎全是 Common Crawl（8.1 万亿），另有 9700 亿转成文本的科学 PDF、1370 亿教育代码、340 亿 FineMath、210 亿 arXiv 与 40 亿 Wikipedia。预训练混合从中取 5.9 万亿词元。按两份数据集卡片的计数，Common Crawl 被下采样（subsampling）到其池的略多于一半，而代码被读大约三次，arXiv 大约两次半，FineMath 大约四次半。因此小而有价值的来源被上采样进 :eqref:`eq_lm_mix_effective` 开始给重复打折的范围，报告写明它避免把任何一个域重复超过几次。权重来自我们的方法在更大规模上。一群 3000 万参数的代理，数量是域数的五倍，各自训练 30 亿词元，每参数一百个词元（tokens per parameter），混合从以自然比例（natural proportions）为中心的 Dirichlet 分布抽取。每个评估任务（evaluation task）各有一个回归预测其每字节比特，混合在重复约束（repeat constraint）下最小化平均预测。预训练之后是 1000 亿词元的中期训练（mid-training）阶段，即 Dolmino 混合。它把最高质量的预训练数据与数学、代码、问答、指令遵循（instruction following）与推理轨迹（reasoning traces）合在一起，也就是前面几段的退火在规模上的样子。其候选数据用 100 亿词元的短退火来测试，一半候选、一半网页。:numref:`sec_lm_continued_pretraining` 接手那一阶段。

SmolLM2 展示另一种常见模式，四个阶段的课程（curriculum），每个阶段内部权重固定。前 6 万亿词元是网页文本与至多 10% 代码，完全没有数学，因为数学语料太小撑不下去；后来的阶段加入数学与教育代码；衰减阶段持有最高质量的集合。两份报告都不声称其比例对最终模型最优：Olmo 3 的是其代理在重复约束下所偏好的，SmolLM2 的则根据大型运行自身的评估在阶段之间修订。

## 跨规模迁移（Transfer Across Scale）
:label:`subsec_lm_mix_transfer`

到目前为止的一切都由 460 万参数的模型决定。有三件事限制这样的决定能走多远。第一是每参数词元数。T1 代理大约看见每参数 4 个词元，T2 代理大约 7 个，对照计算最优（compute-optimal）训练的大约 20
:cite:`hoffmann2022training`，以及 Olmo 3 那群代理的 100。训练不足（under-trained）的模型已经学会每个域的容易统计，却很少学会难的那些。第二是模型本身：参数大多是一张嵌入表的代理，学会哪个词元跟在哪个词元后面，而学会长程结构（long-range structure）的模型，可能对代码与数学给出相当不同的估价。第三是分词器：权重是词元序列的份额，而由于每词元字节数因域而异，同一权重在另一套分词器下，会把每个域不同份额的文本放进运行。RegMix 为一个比其代理大一千倍的模型做了选择，并用在大规模上训练的另外 64 种混合核验该选择；DoReMi 在 30 倍的因子上迁移。没有这样的核验，代理的排名是关于大模型的一个假设，而不是对它的测量。

T2 配置是那一核验的下一步，打包在 `tools/lm_campaigns.yaml` 里：同一设计，16 个 Dirichlet 训练混合与 8 个留出混合，2030 万参数，每次运行 $2^{27}$ 个词元。启动器在给它的任意多块 GPU 上运行它，给每一次运行做检查点，在时限（time limit）之后自行停止，并从停下的地方恢复。

```{.python .input #data-mixtures-t2-package}
%%tab pytorch
c2 = d2l.MIX_CONFIGS['t2']
say('T2 campaign:', f'python tools/run_mix_campaign.py --config t2 '
    '--gpus 0,1,2,3 --out ../data/lm/rerun/mix-t2 (a faster node)')
CAMPAIGNS = yaml.safe_load((ROOT / 'tools' / 'lm_campaigns.yaml').read_text())
for e in CAMPAIGNS['campaigns']:  # tools/lm_campaigns.yaml
    if not e['id'].startswith('20.'):  # other chapters' packages
        continue
    say(f"{e['id']}:")
    for k in ('status', 'config', 'command', 'runs', 'flop',
              'predicted_a100_hours', 'memory_gib_per_run', 'measured'):
        if e.get(k) is not None:
            say(f'  {k}: {e[k]}')
n2 = len(d2l.mix_run_specs(c2))
if SMOKE is not None:
    say(f'from the smoke on {SMOKE["device"]}: {SMOKE["campaign_flop"]:.2g} '
        f'FLOP for {n2} runs; A100-hours at the measured MFU '
        f'{two(SMOKE["predicted_a100_hours"])}, peak memory per run '
        f'{two(SMOKE["peak_mem_gib"])} GiB')
say('writes:', ', '.join([c2['runs_key']] + sorted(set(c2['keys'].values()))
                         + [c2['code_meta']]))
```


对迁移的第一次解读已经可能。T2 设计在一半词元、$2^{26}$ 每次运行上、于四块 RTX 4090 上跑过，用了 46 分钟；它是对 T2 代码路径的测试，以及对更大代理的第一眼，而不是 T2 的结果。两个规模都训练过的 22 种混合——纯域运行与共享的设计抽取——可以在两个规模上排名，回归、选择与实验臂可以在更大的那个上重复。

```{.python .input #data-mixtures-t2-test}
%%tab pytorch
TEST_KEY = 'lm-mix-runs-t2s-v1'  # four RTX 4090s, 2026-11-21
TEST_TAG = '[small-scale T2 test, 2^26 tokens per run: not the T2 result]'
with open(d2l.lm_artifact(TEST_KEY)) as f:
    TEST = json.load(f)
TR = {r['run_id']: r for r in TEST['runs']}
assert TEST['mix_config'] == json.loads(json.dumps(dict(  # t2, half tokens
    c2, name='t2s', runs_key=TEST_KEY, tokens=2**26, lr_tokens=2**24,
    pools_of='t2')))
fin = lambda r: np.array([TR[r]['final'][d]['bpb'] for d in DOMAINS])
shared = [r for r in REC if r in TR and REC[r]['arm'] in (
    'pure', 'train', 'held')]  # T1's design draws are a prefix of T2's
assert all(REC[r]['weights'] == TR[r]['weights'] for r in shared)
t1_t = np.array([T_DEP @ final(r) for r in shared])
t2_t = np.array([T_DEP @ fin(r) for r in shared])
top = lambda v: ', '.join(shared[k] for k in np.argsort(v)[:3])
say(TEST_TAG, f'{N["t2"] / 1e6:.1f}M-parameter proxies; peak learning '
    f'rate {TEST["lr_choice"]["chosen"]:g} (T1: '
    f'{RUNS["lr_choice"]["chosen"]:g})')
say(f'  t_dep bits per byte of the {len(shared)} mixtures both scales '
    f'trained: Spearman {stats.spearmanr(t1_t, t2_t)[0]:.2f}')
say(f'  best three at T1: {top(t1_t)}; in the test: {top(t2_t)}')
ids = {a: [r['run_id'] for r in TEST['runs'] if r['arm'] == a]
       for a in ('train', 'held')}
Wt2, Wh2 = (np.array([TR[r]['weights'] for r in ids[a]])
            for a in ('train', 'held'))
Lt2, Lh2 = (np.array([fin(r) for r in ids[a]]) for a in ('train', 'held'))
f2 = d2l.fit_mixture_regression(Wt2, Lt2, c2['select'])
cos2 = np.array([fin(f'uniform-cos-s{s}') for s in c2['cos_seeds']])
floor2 = math.sqrt((cos2.std(0, ddof=1)**2).mean() * (1 + 3 / len(Wt2)))
rmse2 = np.sqrt(((f2(Wh2) - Lh2)**2).mean(0))
fmt = lambda w: '(' + ', '.join(f'{x:.3f}' for x in w) + ')'
say(f'  {c2["select"]} held-out RMSE per domain {rmse2.round(4).tolist()}'
    f' against a floor of {floor2:.4f}')
say(f'  selected for t_dep {fmt(TEST["selection"]["weights"])} (T1 '
    f'{fmt(SEL["weights"])}); DoReMi {fmt(TEST["doremi"]["weights"])} '
    f'(T1 {fmt(DOREMI_W)})')
ARMS2 = ('uniform', 'regsel', 'doremi') + (  # the test's staged arm decays
    ('staged',) if 'staged-s0' in TR else ())  # on its selected mixture
wsd2 = {a: np.array([fin(f'{"uniform-wsd" if a == "uniform" else a}-s{s}')
                     for s in SEEDS]) for a in ARMS2}
T2T = {a: wsd2[a] @ T_DEP for a in ARMS2}
sig2 = T2T['uniform'].std(ddof=1)
for a in ARMS2[1:]:
    d = T2T[a] - T2T['uniform']
    real = len(set(np.sign(d))) == 1 and abs(d.mean()) > 2 * sig2
    say(f'  {a}: t_dep minus uniform {np.round(d, 4).tolist()} (2 '
        f'sigma_seed {2 * sig2:.4f}), ' + ('beyond the noise' if real
                                           else 'within the noise')
        + f'; mean per domain {wsd2[a].mean(0).round(4).tolist()}')
say(f'  uniform per domain {wsd2["uniform"].mean(0).round(4).tolist()};'
    ' cosine schedule ' + str(cos2.mean(0).round(4).tolist()))
```


排名只部分相符。在 22 种共享混合上，T1 与半长 T2 测试之间 `t_dep` 损失的秩相关（rank correlation）是 0.70，在 T1 规模最好的三种混合里只有一种进入测试里最好的三种。学习率的选择从 $2 \times 10^{-3}$ 移到 $10^{-3}$，对更宽的模型这是预期之中。混合定律的留出误差在代码上仍大约 0.07、在数学上大约 0.05，对照大约 0.02 的噪声底。它对 `t_dep` 的选择移向网页文本，到 $(0.44, 0.27, 0.30)$。那是网页权重大约 0.1 的移动，大约是 T1 自助法范围的宽度，并且这里回归的实验臂在噪声之外胜过均匀，三个随机种子上都大约 0.01 每字节比特。DoReMi 的权重移动最大，到 $(0.29, 0.30, 0.41)$，其实验臂与测试的分阶段实验臂（它在选定混合上衰减）一样，落在均匀的噪声之内。因此小型代理定位了一个好混合的邻域，却没有固定那个点：大四倍的模型偏好更多网页文本，并且在那个规模上它自己的选择胜过均匀。这一趋势是否延续到大一百倍的模型——混合实际被选择的那个规模——只有在那个规模上的一次运行才能回答。
<!-- campaign: lm-mix-runs-t2-v1 -->

## 小结

数据混合是一种超参数，每一次试验都要付出一次预训练运行，因此用小型代理模型来选择：在随机混合上训练代理，拟合一个从权重到按域每字节比特的函数，并最小化事先固定的目标损失。使各域可比较的是每字节比特，而不是每词元比特。没有任何拟合函数能比新运行自身的噪声 $\sigma$ 更好地预测该运行，设定正确的最小二乘拟合达到 $\sigma\sqrt{1 + p/n}$。在 T1 规模，混合的早期排名预测了晚期排名，没有任何回归达到大约 0.01 每字节比特的噪声底；指数混合定律在代码上失败。它对偏重网页的目标的选择接近均匀，因为在这些混合当中网页损失几乎不随网页权重移动；纯网页代理掉出那条曲线，只是因为共享学习率对单一域太高。DoReMi 的目标把权重移向代码，并在那个目标上略输。在一个大四倍的模型、以其计划词元的一半所做的测试里，混合的排名只部分相符（秩相关 0.7），所选权重移向网页文本并胜过均匀。在数学上退火降低了数学损失，当训练回到一般数据时，该增益的三分之一消退。代理定位的是好混合的一个区域，而不是一个点。温度采样改变来源上的混合，并受重复数据价值的限制，后者在几轮之后饱和。退火随时间改变混合，其增益可能是能力，也可能是近因。
<!-- campaign: lm-mix-runs-t2-v1 -->

## 练习

1. **预算中的重复。** 一次 1000 亿词元的运行，把权重 0.2 给一个有 20 亿独特词元的来源。
    1. 该运行读了该来源多少轮？用 :eqref:`eq_lm_mix_effective`，该来源贡献多少有效词元，这占其 200 亿名义词元的多大份额？用 `d2l.effective_tokens` 确认。
    1. 找出该来源的名义词元将其有效词元高估超过 10% 的那个权重。答案如何随运行规模改变？
    1. 该定律只有一个拟合常数。举出来源的一个性质，例如代码语料相对网页爬取（web crawl），你预期它会改变 $R^*$，并说明朝哪个方向。
   :exlabel:`ex_lm_mix-repetition`

1. **为目标份额选温度。** 三种语言分别有 $n_1 = 1000$、$n_2 = 100$ 与 $n_3 = 10$ 篇文档。
    1. 对两种语言，以闭式推导出使较小者获得样本份额 $s$ 的 $\alpha$。何时没有任何 $\alpha \in [0, 1]$ 可行？
    1. 对这三种语言，数值求出给最小者 10% 份额的 $\alpha$，以及在 $D = 10^5$ 时它被读的轮数。证明最小语言的份额对 $\alpha$ 单调（monotone），因此答案唯一。
   :exlabel:`ex_lm_mix-temperature`

1. **DoReMi 的那一步做什么。** 使用平滑之前的更新 :eqref:`eq_lm_mix_doremi`。
    1. 证明 $\alpha_{t+1,i} \geq \alpha_{t,i}$ 恰好当 $g_{t,i} \geq \frac{1}{\eta} \log \sum_j \alpha_{t,j} e^{\eta g_{t,j}}$，并且由 Jensen 不等式（Jensen's inequality），这一阈值高于加权平均 $\sum_j \alpha_{t,j} g_{t,j}$。由此得出：超出损失等于或低于加权平均的域，从不获得权重。
    1. 哪些权重是该更新的不动点（fixed point）？为什么该博弈的自然输出是迭代点（iterate）的平均，而不是最后一次迭代点？
    1. 因为超出损失按词元在零处截断，一个代理平均优于参考的域仍可能有 $g_{t,i} > 0$。构造一个具有这一性质的批量，并说明该行为是否可取。
   :exlabel:`ex_lm_mix-doremi`

1. **岭回归为何选角点。**
    1. 证明对 $\mathbf{w}$ 线性的预测目标损失，在多面体上的最小值在顶点。对 `t_dep`，岭回归选择训练混合凸包的哪个顶点，为什么是那一个？
    1. [code] 在 200 次自助法重抽样上，统计岭回归、梯度提升与混合定律各有多少次选出距凸包边界 0.05 以内的点。这一计数对用它们各自做选择说明了什么？
   :exlabel:`ex_lm_mix-corners`

1. [code] **一条给代码的定律。** 画出训练运行测得的代码损失对代码权重。提出一条能跟上零权重附近陡降的定律，例如代码域的 $c + k (w_{\textrm{code}} + \epsilon)^{-\beta}$，并以其他域的权重作线性修正，在同一批训练运行上拟合它。把它按域的留出误差与混合定律的以及噪声底相比较。它对 `t_dep` 的选择会移动吗？
   :exlabel:`ex_lm_mix-code-law`

1. [code] **在代码上退火。** 训练退火与近因实验臂，衰减改在代码角点 $(0.1, 0.8, 0.1)$ 上而不是数学角点，三个随机种子，与均匀实验臂成对。
    1. 在运行之前，用退火一节（:numref:`subsec_lm_mix_anneal`）的数学结果，预测衰减期间代码与网页损失的变化。
    1. 测量二者，以及近因实验臂保住的代码增益份额。然后让每个退火模型及其均匀搭档，在均匀混合上以低的恒定学习率再继续 20% 的词元。现在增益还剩多少？这一答案对近因说明了什么？
   :exlabel:`ex_lm_mix-anneal`

1. [code] **排名会迁移吗？** 用 T2 代理形状、在 T1 的每次运行 $2^{24}$ 个词元上，于一块 GPU 训练 T1 设计（在 RTX 4090 上大约 40 分钟）。在运行之前，预测 `t_dep` 损失与 T1 的秩相关会更接近 1，还是更接近半长 T2 测试的 0.70——后者同时改变了模型规模与词元。测量它，比较两个规模上选出的权重，并说明两项改变中哪一项把选择移动得更多。
   :exlabel:`ex_lm_mix-transfer`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §20.4]{.kicker}

数据混合（Data Mixtures）<br>**域权重 · 温度与重复 · 代理回归 · DoReMi · 退火 · 迁移**
:::
:::

::: {.slide title="每一种候选混合都要付出一次预训练运行（Every Candidate Mixture Costs a Pretraining Run）"}
[问题]{.kicker}

Olmo 3 的预训练混合，来自其数据集卡片：

| 来源 | 份额 |
|---|---|
| 网页（Common Crawl） | 76% |
| 科学 PDF | 14% |
| 代码 | 7% |
| 数学网页 | 2.6% |

没有人推导这些数字，也没有人负担得起在全规模上尝试每一个候选。

::: {.d2l-note .warn}
域权重是超参数。在小型代理运行上拟合它们。
:::
:::

::: {.slide title="学完本组幻灯片你将能够（By the End of This Deck You Can）"}
[目标]{.kicker}

- 用每字节比特跨域比较损失；
- 计算温度采样重复了什么，以及重复值多少；
- 拟合从权重到损失的回归，并知道其噪声底；
- 为固定目标选择一种混合，并说出 DoReMi 优化的是什么；
- 判断代理的选择是否迁移。

**贯穿示例：** 一个 460 万参数 GPT 的 65 次运行，每次 $2^{24}$ 个词元，在网页文本（FineWeb-Edu）、Python（CodeParrot，宽松许可）与数学（FineMath）上。
:::

::: {.slide title="混合发生在选择之后、切开之前（Mixing Comes After Choosing and Before Cutting）"}
[本节位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 步骤 | 节 |
|---|---|
| 取得文本 | 从网页爬取中抽取文档 |
| 选择文本 | 质量过滤 |
| | 去重与去污染 |
| 混合文本 | **数据混合** |
| | 合成与改写数据 |
| 切开文本 | 大规模分词器 |
:::

::: {.col .narrow}
- **此处：** 每一种文本被读得多频繁。
- **跳过：** 已发布模型的中期训练阶段。
:::
:::
:::

::: {.slide title="按词元，代码看起来最容易；按字节，它最难（Per Token, Code Looks Easiest; per Byte, It Is Hardest）"}
[可比较的损失]{.kicker}

均匀混合，一个代理：

| | 网页 | 代码 | 数学 |
|---|---|---|---|
| 每词元字节 | 4.56 | 2.42 | 3.00 |
| 每词元比特 | 8.73 | 5.13 | 6.63 |
| 每字节比特 | 1.92 | 2.12 | 2.21 |

$$\textrm{bpb} = \frac{\sum \textrm{NLL (nats)}}{\ln 2 \cdot \#\textrm{UTF-8 bytes}}$$

::: {.d2l-note}
每字节比特不依赖于分词器。固定：分词器、模型、词元、调度、评估集、数据顺序。
:::
:::

::: {.slide title="温度采样把最小的来源重复得最多（Temperature Sampling Repeats the Smallest Sources Most）"}
[多种来源]{.kicker}

$p_i \propto n_i^{\alpha}$；轮数 $e_i = p_i D / n_i \propto n_i^{\alpha - 1}$。

十种语言，抽取 $10^{10}$ 篇文档：

| 语言 | 文档 | 份额，$\alpha = 1$ | 份额，$\alpha = 0.3$ | 轮数，$\alpha = 0.3$ |
|---|---|---|---|---|
| 英语 | 25.9B | 0.915 | 0.345 | 0.13 |
| 印地语 | 22M | 0.0008 | 0.042 | 18.7 |
| 斯瓦希里语 | 1.2M | 0.00004 | 0.017 | 143 |

::: {.d2l-note}
$\alpha = 0.7$（多语言 BERT），$0.3$（XLM-R、mT5）。采样并不创造数据；它选择重复什么。
:::
:::

::: {.slide title="重复在最多四轮几乎免费，然后饱和（Repeats Are Almost Free up to Four Epochs, Then Saturate）"}
[重复]{.kicker}

$U$ 个独特词元，$E$ 轮，$R = E - 1$ 次重复：

$$D' = U + U R^* \bigl(1 - e^{-R/R^*}\bigr), \qquad R^* \approx 15.4$$

| 轮数 | $D' / (UE)$ |
|---|---|
| 4 | 0.93 |
| 4.8 | 0.91 |
| $\infty$ | $D' \to 16.4\, U$ |

::: {.d2l-note}
小的 $R$：$D' \approx UE$。大的 $R$：再多的轮次什么也不增加
（Muennighoff 等人的拟合）。
:::
:::

::: {.slide title="核对：斯瓦希里语被读 143 次。值多少份新鲜副本？（Check: Swahili Read 143 Times. Worth How Many Fresh Copies?）"}
[核对]{.kicker}

用 $D' = U + U R^* (1 - e^{-R/R^*})$，取 $R^* = 15.4$ 与 $R = 142$。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** $e^{-142/15.4} \approx 10^{-4}$，因此 $D' \approx 16.4\,U$：大约是 143 份新鲜副本的 11%。在 $\alpha = 0.3$ 时斯瓦希里语份额的大部分被浪费；UniMax 改为给每种语言的轮数设上限。
:::
:::
:::

::: {.slide title="RegMix：采样混合、训练代理、拟合、最小化（RegMix: Sample Mixtures, Train Proxies, Fit, Minimize）"}
[方法]{.kicker}

| 运行 | 混合 | 用途 |
|---|---|---|
| 15 次训练 | 6 个 Dirichlet(1)，6 个 Dirichlet(0.3)，3 个角点 | 拟合 |
| 4 次留出 | Dirichlet(1)，另一个随机种子 | 评判拟合 |
| 9 次纯域，7 次均匀 | 一个域；随机种子 | 矩阵；噪声 |
| 3 × 3 个随机种子 | 均匀、选定、DoReMi | 实验臂 |
| 2 × 3 个随机种子 | 在数学上退火，再回到均匀 | 退火 |
| 9 + 4 | 一半速率；4 倍步数 | 检查 |

- 峰值学习率在均匀上只选一次：$2 \times 10^{-3}$（四个值的内部），从不按混合选。
- 目标事先固定：$t_{\textrm{avg}} = (\tfrac13, \tfrac13, \tfrac13)$，
  $t_{\textrm{dep}} = (0.7, 0.15, 0.15)$，在（网页、代码、数学）上。
:::

::: {.slide title="每个代理在自己的域上最好（Each Proxy Is Best on Its Own Domain）"}
[混合为何是一种选择]{.kicker}

纯域代理的每字节比特：

| 训练于 | 网页 | 代码 | 数学 |
|---|---|---|---|
| 网页 | **2.05** | 5.23 | 3.31 |
| 代码 | 2.57 | **2.02** | 3.06 |
| 数学 | 2.15 | 3.46 | **2.24** |

::: {.d2l-note}
对角线之外的代价又大又不对称。FineMath 是关于数学的英语散文：在网页文本上，其代理远比代码代理更接近网页代理。
:::
:::

::: {.slide title="105 对中早期排名预测晚期排名（Early Rankings Predict Late Ones in 105 Pairs）"}
[曲线会交叉吗？]{.kicker}

对 15 个训练混合的每一对，比较运行 25% 处与结束时的 $t_{\textrm{dep}}$ 损失。

| | 对数 |
|---|---|
| 全部对 | 105 |
| 顺序交换 | 10 |
| 两点都超过 $2\sqrt2$ 个随机种子标准差的交换 | 0 |

::: {.d2l-note}
在这一规模，短运行给混合的排名与完整运行一样。小模型是否像大模型那样给它们排名，是另一个问题。
:::
:::

::: {.slide title="设定正确的最小二乘拟合达到 σ√(1 + p/n)（A Correct Least-Squares Fit Reaches σ√(1 + p/n)）"}
[噪声底]{.kicker}

没有预测器能胜过 $\sigma$，即留出运行自身的噪声。
最小二乘，$n$ 次运行，$p$ 个参数，正确模型：

$$\mathbb{E}\bigl[(\hat y - y)^2\bigr] = \sigma^2 \bigl(1 + \mathbf{x}^\top (\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{x}\bigr)$$

在设计上平均：帽矩阵的 $\operatorname{tr}$ 是 $p$，因此
$\sigma^2 (1 + p/n)$。

- $p = 3$ 的噪声底：大约 0.01 每字节比特；一把尺子，不是一条界。
- $\sigma$ 建立在均匀混合的四个随机种子上，因此是粗略的。
- 模拟：4.79e-4 对预测的 4.78e-4。
:::

::: {.slide title="在留出混合上，每一种回归都在代码上错过噪声底（On Held-Out Mixtures, Every Regression Misses the Floor on Code）"}
[三种回归]{.kicker}

混合定律：$b_i(\mathbf w) = c_i + k_i \exp\bigl(\sum_j t_{ij} w_j\bigr)$。

| 留出 RMSE（bpb） | 网页 | 代码 | 数学 |
|---|---|---|---|
| 岭回归 | 0.03 | 0.06 | 0.07 |
| 梯度提升 | 0.01 | 0.03 | 0.05 |
| 混合定律 | 0.003 | 0.12 | 0.04 |
| 噪声底 | 0.01 | 0.01 | 0.01 |

::: {.d2l-note .warn}
该定律在代码上失败，其损失在代码权重接近零时陡降。更多运行降低噪声底，而不是偏差。
:::
:::

::: {.slide title="70% 网页的目标选出大约三分之一网页（A 70%-Web Target Selects About One Third Web）"}
[选择]{.kicker}

在训练混合的凸包内最小化拟合出的 $t_{\textrm{dep}}$ 损失：

| 回归 | （网页、代码、数学） |
|---|---|
| 混合定律（事先固定） | (0.34, 0.31, 0.35) |
| 岭回归 | (0.10, 0.80, 0.10)，一个角点 |
| 梯度提升 | (0.24, 0.55, 0.22) |

200 次自助法重拟合：网页 0.25 到 0.38，代码 0.24 到 0.43。

::: {.d2l-note}
在拟合出的定律里，网页损失几乎不随网页权重移动；代码与数学随其自身权重下降。这些运行固定的是一个邻域，而不是一个点。
:::
:::

::: {.slide title="核对：岭回归为何总是选择一个角点？（Check: Why Does Ridge Always Choose a Corner?）"}
[核对]{.kicker}

岭回归把每个 $b_i$ 预测为对 $\mathbf w$ 线性。选择在训练混合的凸包上最小化
$\sum_i t_i b_i(\mathbf w)$。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 线性函数之和仍是线性的，多面体上的线性函数在顶点取到最小值。岭回归永远选不出内部混合；混合定律的指数可以。
:::
:::
:::

::: {.slide title="DoReMi 最大化最坏的超出损失，而不是你的目标（DoReMi Maximizes the Worst Excess Loss, Not Your Target）"}
[不同的目标]{.kicker}

$\min_\theta \max_{\boldsymbol\alpha \in \Delta} \sum_i \alpha_i (\ell_i(\theta) - \ell_{\textrm{ref},i})$；
超出 $g_i$ 按词元在 0 处截断。

$$\alpha_{t+1,i} = \frac{\alpha_{t,i}\, e^{\eta g_{t,i}}}{\sum_j \alpha_{t,j}\, e^{\eta g_{t,j}}}$$

| | 网页 | 代码 | 数学 |
|---|---|---|---|
| 第 65 步的权重 | 0.03 | 0.75 | 0.22 |
| 第 129 步的权重 | 0.15 | 0.25 | 0.60 |
| 256 步上的平均 | 0.17 | 0.47 | 0.36 |
:::

::: {.slide title="三个实验臂：一种方法，两个目标，两种裁决（Three Arms: One Method, Two Targets, Two Verdicts）"}
[实验臂]{.kicker}

各三个随机种子，与均匀成对；只有当三个差同号且均值超过 $2\sigma_{\textrm{seed}}$（大约 0.01）时才算真实。

| 实验臂减去均匀 | $t_{\textrm{dep}}$ | $t_{\textrm{avg}}$ | 代码 |
|---|---|---|---|
| 回归的选择 | 大约 −0.007 | 大约 −0.008 | 0.00 |
| DoReMi | 大约 +0.015 | 大约 −0.025 | −0.10 |

::: {.d2l-note}
DoReMi 降低代码损失并抬高网页损失：在偏重网页的目标上更差，处在噪声边缘；在平均上更好。
:::
:::

::: {.slide title="退火在学习率下降时读最好的数据（Annealing Reads the Best Data While the Learning Rate Falls）"}
[退火]{.kicker}

- 平稳后衰减：80% 的步用峰值速率，最后 20% 衰减。
- SmolLM2 在 11T 词元的最后 10%：14% 数学、24% 代码，直到那时才放出。
- 我们的退火实验臂在 $(0.1, 0.1, 0.8)$ 上衰减：相对均匀，数学 −0.04 bpb，网页 +0.02，代码 +0.07，三个随机种子都如此。
- 最后 10% 的步回到均匀：数学增益的三分之二仍在。

::: {.d2l-note .warn}
基准上的增益可能是近因。检查该域的留出损失，然后继续训练，看增益是否还在。
:::
:::

::: {.slide title="Olmo 3 用更大的代理跑同一方法（Olmo 3 Runs the Same Method With Larger Proxies）"}
[一份已发布的混合]{.kicker}

| 来源 | 池（词元） | 混合（词元） | 轮数 |
|---|---|---|---|
| Common Crawl | 8.14T | 4.51T | 0.55 |
| 代码（Stack-Edu） | 137B | 409B | 3.0 |
| arXiv | 21.4B | 50.9B | 2.4 |
| FineMath 3+ | 34.1B | 151B | 4.4 |

- 权重来自一群 3000 万参数的代理，各自 30 亿词元，Dirichlet 混合，每个任务一个回归。
- 然后是 1000 亿词元的中期训练，用最好的数据加上任务数据。
:::

::: {.slide title="核对：代理的十分之九是其嵌入表（Check: Nine Tenths of the Proxy Is Its Embedding Table）"}
[核对]{.kicker}

460 万参数中有 420 万是嵌入；它大约看见每参数 4 个词元，对照计算最优训练的大约 20。它对混合的排名，能告诉你关于一个 10 亿参数模型的什么？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 一个假设，而不是一次测量。它学会了哪个词元跟在哪个词元后面，而不是长程结构；更大的模型可能对代码与数学给出不同估价。RegMix 用在大规模上训练的 64 种混合核验了其选择。
:::
:::
:::

::: {.slide title="大四倍：秩相关 0.70，选择移向网页（Four Times Larger: Rank Correlation 0.70, the Choice Moves to Web）"}
[迁移]{.kicker}

在一半 T2 词元上的测试：2030 万参数，$2^{26}$ 个词元，四块 RTX 4090 上 46 分钟。完整的 T2 实验活动（$2^{27}$ 个词元）尚未运行。

| | 460 万代理 | 2030 万代理 |
|---|---|---|
| 峰值学习率 | $2 \times 10^{-3}$ | $10^{-3}$ |
| 为 $t_{\textrm{dep}}$ 选定 | (0.34, 0.31, 0.35) | (0.44, 0.27, 0.30) |
| 选定减去均匀 | 噪声之内 | 大约 −0.01，三个随机种子都如此 |
| DoReMi 权重 | (0.17, 0.47, 0.36) | (0.29, 0.30, 0.41) |

22 种共享混合的秩相关：0.70。
:::

::: {.slide title="回顾（Recap）"}
[回顾]{.kicker}

- 用每字节比特比较各域；代码是每词元 5.1 比特，但每字节 2.1。
- 温度 $\alpha = 0.3$ 把斯瓦希里语读 143 次，值新鲜数据的 11%。
- 早期排名预测晚期排名：105 对中 0 对在噪声之外交叉。
- 正确拟合的噪声底大约 0.01 bpb；最好的回归 0.03，混合定律 0.07（代码）。
- 偏重网页的目标选出大约三分之一网页；DoReMi 把权重移向代码。
- 在 4 倍规模：秩相关 0.70，选择移向网页并获胜。

**下一步：** 为太小的域做出独特词元。
:::
