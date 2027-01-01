# 继续预训练：库内部（仅构建，不列入目录）（Continued Pretraining: Library Internals (build-only, unlisted)）

<!--
This file is not listed in `_quarto.yml`/`CHAPTER_NUMBERING` and is
never rendered or executed as a notebook: `make lib` only scans it for
`#@save` blocks, and `gen_notebooks.py` excludes it via `LIB_ONLY_FILES`.
It holds the library code of :numref:`sec_lm_continued_pretraining`
that the section explains in a sentence but does not show
(docs/code-guide.md 7.1):

- the section's registries: committed results (`PRETRAIN_ARTIFACTS`) and
  the long regeneration jobs (`PRETRAIN_JOBS`), each the page's call
  written a second time;
- the bookkeeping of `MixStream` (its state, iteration and window reads);
- the data: the book's train and held-out sections (`book_split`), the
  token shards of the two tiers (`cpt_data`; T1: the hosted R2-tokenized
  shards; T2: the local Qwen-tokenized shards, whose summary is the hosted
  manifest);
- per-document losses (`_doc_nll`), the evaluation sets and the suite;
- GSM8K in two formats (`score_gsm8k`: 8-shot completion and a ChatML
  turn with thinking) on a Transformers copy of an arm's weights;
- the arm driver `cpt_arms` (one resumable job folder per arm, the
  re-warmed schedule, fresh or restored AdamW moments, the evaluation
  grid, the equal-domain-token evaluation, the merge of the arms with the
  base's numbers), the D2 probe and the arms' plots;
- the frontier test behind the replay claim (`frontier_excess`: the
  replay arm against the chord between two no-replay arms) and the
  early general-loss gaps behind the cold-restart claims (`early_gaps`);
- the SmolLM3 trajectory (`smollm3_trajectory`: the cloze suite, bits per
  byte with no prefix token on four domains, calibration and GSM8K in two
  formats per checkpoint; the conditional MATH-500 and GSM-Symbolic
  rungs), the page's live GSM8K check (`smollm3_gsm8k`), the changes
  between stages (`stage_deltas`, `answer_deltas`), the calibration table,
  the MATH-500 table (`answer_table`) and the two plots.

Every block is tagged `%%tab pytorch` and imports what it needs beyond the
library preamble inside its functions (`transformers`, `huggingface_hub`,
`fcntl`, `subprocess`, `unicodedata`).
-->

<!-- Not rendered; it sets the "Defined in" suffix of the docstrings. -->
:label:`sec_lm_continued_pretraining`

## 登记表（Registries）

托管输入（d2l-data R2）：Qwen 分词的 T2 数据的摘要（分片本身由 `tools/build_pretraining_data.py --stage cpt-qwen-traces` 重建，从不托管），以及 R2 分词的 T1 切片。推理轨迹语料只保留完整轨迹（`lm-cpt-qwen-manifest-v4`、`lm-traces-12m-v2`、`lm-traces-val-v2`，2026-11-28 上传：作者排除了在数据集生成上限处被截断、从不关闭其思考块的轨迹；它们取代了 manifest-v3 以及 2026-11-27 的 v1 tar，后者保留每一种结尾），并取代了 peS2o 那一套（`lm-cpt-qwen-manifest-v1`、`lm-pes2o-12m-v1`、`lm-pes2o-val-v1`，2026-11-25 上传）。它们的登记，以及 peS2o 结果（`lm-cpt-runs-v1`、`lm-cpt-t1-v1`）和 `lm-cpt-t1-v2`（在保留全部结尾的 tar 上训练）的登记，在轨迹语料结果（`lm-cpt-runs-v2`、`lm-cpt-t1-v3`）于 2026-11-29 登记时去掉了；一旦没有分支点名这些对象，修剪工具就把它们列出。T2 实验臂在配方 2 上训练（`lm-cpt-qwen-manifest-v6`，2026-12-09 上传）：至多 8,192 个词元的完整 OpenThoughts3 轨迹，与 Qwen3-8B 为 GSM8K、MATH 和 AQuA-RAT 问题所写、并且到达已知答案的短解答混合（`lm-cpt-short-qwen3-8b-v1`），带配方 1 的留出集。它取代了 `lm-cpt-qwen-manifest-v5`（2026-11-30，NuminaMath-CoT 的短解答），后者的登记去掉了。Manifest-v4（配方 1）保持登记：构建器的检查把重建的回放、通用和领域验证分片以及留出 id，与它的布局哈希比较（回放和通用验证等于 manifest-v1 的），T1 切片是配方 1 的。`lm-fwedu-replay-12m-v1` 服务两者，以及 21.5 的 T1 回放。

```{.python .input #continued-pretraining-lib-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-fwedu-replay-12m-v1'] = (
    d2l.LM_DATA_URL + 'lm-fwedu-replay-12m-v1.tar',
    '46232cacbe8b9eb30ca7ce6a2d3f7e14ac765c24')
d2l.DATA_HUB['lm-smollm3-trajectory-v1'] = (
    d2l.LM_DATA_URL + 'lm-smollm3-trajectory-v1.json.gz',
    '03aa35aca040cab3b127e3870b45c11b147b94b7')
d2l.DATA_HUB['lm-smollm3-trajectory-v3'] = (
    d2l.LM_DATA_URL + 'lm-smollm3-trajectory-v3.json.gz',
    'dd97b83a90b0e4214806d53b6d91dc7abaf991b8')
d2l.DATA_HUB['lm-cpt-t1-v3'] = (
    d2l.LM_DATA_URL + 'lm-cpt-t1-v3.json.gz',
    'cecb4cabd2a96676d33323e8307a46fdbe145fee')
d2l.DATA_HUB['lm-cpt-runs-v4'] = (
    d2l.LM_DATA_URL + 'lm-cpt-runs-v4.json.gz',
    '1e4ecfa5188eefbd39421ba31bc811c3ff3b5056')
d2l.DATA_HUB['lm-cpt-qwen-manifest-v4'] = (
    d2l.LM_DATA_URL + 'lm-cpt-qwen-manifest-v4.json.gz',
    'd93b5c34c7a93ba6ce48fc0f2375dbfe52154e6e')
d2l.DATA_HUB['lm-cpt-qwen-manifest-v6'] = (
    d2l.LM_DATA_URL + 'lm-cpt-qwen-manifest-v6.json.gz',
    '0c9170e1af76089402a9c178106edc22cb542373')
d2l.DATA_HUB['lm-traces-12m-v2'] = (
    d2l.LM_DATA_URL + 'lm-traces-12m-v2.tar',
    '980c2433b6ba8eed19a5c20221c3f1602c5c7272')
d2l.DATA_HUB['lm-traces-val-v2'] = (
    d2l.LM_DATA_URL + 'lm-traces-val-v2.tar',
    'fb99121aa3cc15c9f96012d082f830adb5fdd6fe')
```

本节的结果。一次重新生成运行把尚未算出的结果显示为待定（用 T1 实验臂作为 Qwen 实验臂的替身），而不是失败。实验臂在轨迹语料上的结果是 `lm-cpt-runs-v4`（manifest-v6 上的配方 2，2026-12-10 上传；它取代了 `lm-cpt-runs-v3`，即在 manifest-v5 上训练的实验臂，以及 `lm-cpt-runs-v2`，在配方 1 上训练，它们的登记去掉了）和 `lm-cpt-t1-v3`（它们存储的配置点名它们所训练的数据，因此来自另一语料的结果被拒绝；一项测试检查没有产物名指向一个被替换的键）。SmolLM3 轨迹是 `lm-smollm3-trajectory-v3`（无前缀词元的每字节比特、轨迹领域、校准、带抽样聊天回复的 GSM8K 和 MATH-500；它取代了贪心的 `lm-smollm3-trajectory-v2`，后者的登记去掉了）；`lm-smollm3-trajectory-v1` 保持登记，因为版本 2 复制它的按题目完形填空得分。

```{.python .input #continued-pretraining-lib-artifacts}
%%tab pytorch
#@save
d2l.PRETRAIN_ARTIFACTS['cpt-qwen-manifest'] = (
    'lm-cpt-qwen-manifest-v6', 'json-table')
d2l.PRETRAIN_ARTIFACTS['cpt-traces-12m'] = ('lm-traces-12m-v2', 'shards')
d2l.PRETRAIN_ARTIFACTS['cpt-traces-val'] = ('lm-traces-val-v2', 'shards')
d2l.PRETRAIN_ARTIFACTS['cpt-fwedu-replay-12m'] = (
    'lm-fwedu-replay-12m-v1', 'shards')
d2l.PRETRAIN_ARTIFACTS['cpt-t1'] = (
    'lm-cpt-t1-v3', 'json-table')
d2l.PRETRAIN_ARTIFACTS['cpt-runs'] = (
    'lm-cpt-runs-v4', 'json-table')
d2l.PRETRAIN_ARTIFACTS['smollm3-trajectory'] = (
    'lm-smollm3-trajectory-v3', 'json-table')
```

轨迹语料训练选取的 Hub 输入（配方 2，作者裁定 2026-11-29）：OpenThoughts3-1.2M 的全部 120 个 parquet 文件（其至多 8,192 个词元的完整轨迹）。短解答（作者裁定 2026-12-09，取代 NuminaMath-CoT 的）不从 Hub 读取：`tools/gen_cpt_short.py` 用 Qwen3-8B 在 GSM8K、MATH 和 AQuA-RAT 训练问题上生成它们，并把正确的收集进一份文件，即托管的 `lm-cpt-short-qwen3-8b-v1`，构建器读取它（它的钉扎以及卡片的许可是构建器的 `SHORT_PINS`）。配方 1 的每隔十取一的子集（数据路径登记表里的 `PRETRAIN_SOURCE_FILES['openthoughts3']`）仍然定义留出集和 T1 替身。

```{.python .input #continued-pretraining-lib-sources}
%%tab pytorch
#@save
d2l.PRETRAIN_SOURCE_FILES['openthoughts3-all'] = tuple(
    f'data/train-{k:05d}-of-00120.parquet' for k in range(120))
d2l.DATA_HUB['lm-cpt-short-qwen3-8b-v1'] = (
    d2l.LM_DATA_URL + 'lm-cpt-short-qwen3-8b-v1.jsonl.gz',
    'c6750852ec39a4eed38b1b67d99b165ecc208354')
d2l.DATA_HUB['lm-cpt-short-qwen3-8b-v1-notices'] = (  # licence notices
    d2l.LM_DATA_URL + 'lm-cpt-short-qwen3-8b-v1.json',
    '6ddc361c607d47240c46509860eca584f1a75741')
```

`tools/lm_regen.py` 所跑的长时间作业（各一块卡）：四个 Qwen 实验臂、它们的评测与合并（`cpt-qwen-evals`：基座和每一个实验臂的完整评测集、套件以及两种格式下的 GSM8K）、六个 SmolLM3 检查点以及 MATH-500 梯级的三个，以及 T1 实验臂（它们也作为笔记本重新生成来跑，大约 75 分钟）。

```{.python .input #continued-pretraining-lib-jobs}
%%tab pytorch
#@save
d2l.PRETRAIN_JOBS['cpt-t1'] = ('cpt_arms', lambda: d2l._cpt_t1_call())
d2l.PRETRAIN_JOBS['cpt-qwen-A'] = ('cpt_arms', lambda: d2l._cpt_qwen_call())
d2l.PRETRAIN_JOBS['cpt-qwen-B'] = ('cpt_arms', lambda: d2l._cpt_qwen_call())
d2l.PRETRAIN_JOBS['cpt-qwen-C'] = ('cpt_arms', lambda: d2l._cpt_qwen_call())
d2l.PRETRAIN_JOBS['cpt-qwen-A2'] = ('cpt_arms',
                                    lambda: d2l._cpt_qwen_call())
d2l.PRETRAIN_JOBS['cpt-qwen-evals'] = ('cpt_arms',
                                       lambda: d2l._cpt_qwen_call())
d2l.PRETRAIN_JOBS['smollm3-0'] = ('smollm3_trajectory',
                                  lambda: d2l._smollm3_call())
d2l.PRETRAIN_JOBS['smollm3-1'] = ('smollm3_trajectory',
                                  lambda: d2l._smollm3_call())
d2l.PRETRAIN_JOBS['smollm3-2'] = ('smollm3_trajectory',
                                  lambda: d2l._smollm3_call())
d2l.PRETRAIN_JOBS['smollm3-3'] = ('smollm3_trajectory',
                                  lambda: d2l._smollm3_call())
d2l.PRETRAIN_JOBS['smollm3-4'] = ('smollm3_trajectory',
                                  lambda: d2l._smollm3_call())
d2l.PRETRAIN_JOBS['smollm3-5'] = ('smollm3_trajectory',
                                  lambda: d2l._smollm3_call())
# the MATH-500 rung (_SMOLLM3_RUNGS), ruled in by the gate in run 4
d2l.PRETRAIN_JOBS['smollm3-math-2'] = ('smollm3_trajectory',
                                       lambda: d2l._smollm3_call())
d2l.PRETRAIN_JOBS['smollm3-math-4'] = ('smollm3_trajectory',
                                       lambda: d2l._smollm3_call())
d2l.PRETRAIN_JOBS['smollm3-math-5'] = ('smollm3_trajectory',
                                       lambda: d2l._smollm3_call())
```

## 页面的调用（The Page's Calls）

页面传入的配置（加载检查把它们与已提交运行比较）、Qwen 重新生成的实验臂名字，以及套件。在 T1，`cold-plateau` 从平台状态的权重出发，带新鲜的矩，在分支的速率和调度下，因此它与 `branch` 只在矩上不同（`moments='fresh'`）。

```{.python .input #continued-pretraining-lib-calls}
%%tab pytorch
#@save
CPT_TASKS = ('hellaswag', 'arc_easy', 'arc_challenge', 'piqa', 'sciq',
             'winogrande')

#@save
_CPT_QWEN_NAMES = {'A': 'cpt-qwen-A', 'B': 'cpt-qwen-B', 'C': 'cpt-qwen-C',
                   'A′': 'cpt-qwen-A2'}

#@save
def _cpt_qwen_call():
    """cpt_arms' arguments in the page's T2 cell."""
    arms = {'A': dict(peak_lr=1e-4, replay=0.0, data_seed=0),
            'B': dict(peak_lr=1e-4, replay=0.25, data_seed=0),
            'C': dict(peak_lr=1e-5, replay=0.0, data_seed=0),
            'A′': dict(peak_lr=1e-4, replay=0.0, data_seed=1)}
    return dict(arms=arms, base='Qwen/Qwen3-0.6B-Base', tokens=80_000_000,
                seq_len=2048, batch_tokens=262_144, warmup=10,
                final_frac=0.1)

def _cpt_t1_call():
    """cpt_arms' arguments in the page's T1 cell."""
    arms = {'A': dict(peak_lr=3e-4, replay=0.0, data_seed=0),
            'A′': dict(peak_lr=3e-4, replay=0.0, data_seed=1),
            'A″': dict(peak_lr=3e-4, replay=0.0, data_seed=2),
            'B': dict(peak_lr=3e-4, replay=0.25, data_seed=0),
            'cold': dict(peak_lr=None, replay=0.0, data_seed=0, warmup=0),
            'cold-plateau': dict(peak_lr=None, replay=0.0, data_seed=0,
                                 warmup=0, start='plateau',
                                 schedule='linear', moments='fresh'),
            'branch': dict(peak_lr=None, replay=0.0, data_seed=0, warmup=0,
                           start='plateau', schedule='linear')}
    return dict(arms=arms, base='r2', tokens=12_000_000, seq_len=1024,
                batch_tokens=65_536)

def cpt_qwen_runs():
    """The four Qwen3-0.6B-Base arms as the section's T2 cell computes
    them (cpt_arms); while they are pending, the T1 arms under a printed
    label."""
    return cpt_arms(**_cpt_qwen_call())
```

## 混合流：状态与窗口读取（Mixed Streams: State and Window Reads）

`MixStream`（在页面上）把它的游标保持为一张只由种子算出的表；它的状态是种子、步号以及其流的布局，因此一次恢复的运行重建同样的游标。流 k 的第 j 个窗口是它对全部窗口的按轮置换的第 j 项（`PackedStream` 自己所用的置换），因此一条流交给混合的窗口以同样的次序到来，无论混合的权重如何。

```{.python .input #continued-pretraining-lib-mix}
%%tab pytorch
#@save
def _epoch_perm(stream, e):
    """The permutation of all windows of stream in its epoch e (the one
    PackedStream's own steps take slices of), cached per stream."""
    key = (stream.seed, stream.epoch + int(e))
    cached = getattr(stream, '_perm', None)
    if cached is None or cached[0] != key:
        stream._perm = (key, np.random.default_rng(list(key)).permutation(
            stream.n_seq))
    return stream._perm[1]

def _stream_windows(stream, start, n):
    """Windows start, ..., start + n - 1 of stream's permutation order
    (epochs follow each other), as an int64 array (n, seq_len + 1)."""
    if n == 0:
        return np.empty((0, stream.seq_len + 1), dtype=np.int64)
    pos = np.arange(start, start + n, dtype=np.int64)
    idx = np.empty(n, dtype=np.int64)
    for e in np.unique(pos // stream.n_seq):
        sel = pos // stream.n_seq == e
        idx[sel] = _epoch_perm(stream, e)[pos[sel] % stream.n_seq]
    return d2l._windows(stream, idx)

def _window_batch(W, eos_id):
    """A PackedStream batch from windows W (n, T + 1)."""
    W = torch.from_numpy(np.ascontiguousarray(W))
    X, Y = W[:, :-1].contiguous(), W[:, 1:].clone()
    Y[X == eos_id] = -100  # the next token starts a document
    doc_ids, pos_ids = d2l.doc_ids_from_eos(X.int(), eos_id)
    return dict(input_ids=X, labels=Y, doc_ids=doc_ids, pos_ids=pos_ids)

def _mix_tokens(mix, step, streams):
    """Tokens the streams with the given indices gave before step."""
    return int(mix.cursors(step)[list(streams)].sum()) * mix.seq_len
```

```{.python .input #continued-pretraining-lib-mix-state}
%%tab pytorch
@d2l.add_to_class(d2l.MixStream)  #@save
def __iter__(self):
    while True:  # the cursor: step counts the batches consumed
        self.step += 1
        yield self.batch(self.step - 1)

@d2l.add_to_class(d2l.MixStream)  #@save
def state_dict(self):
    return dict(version=1, kind='mix', seed=self.seed, step=self.step,
                weights=[float(w) for w in self.weights],
                global_batch=self.global_batch, seq_len=self.seq_len,
                streams=[[s.layout_hash, s.seed, s.epoch]
                         for s in self.streams])

@d2l.add_to_class(d2l.MixStream)  #@save
def load_state_dict(self, state):
    mine = self.state_dict()
    for key in ('kind', 'weights', 'global_batch', 'seq_len', 'streams'):
        if state.get(key) != mine[key]:
            raise ValueError(f'{key}: {mine[key]} != {state.get(key)}')
    if state['seed'] != self.seed:  # the cursors follow from the seed
        self._cum = self._cum[:1]
    self.seed, self.step = state['seed'], state['step']
```

## 数据（The Data）

领域流是 T2 下 Qwen3 分词器的 ChatML 推理，每段对话一篇文档，每篇文档的 id 是其 ChatML 文本的 sha1。它的训练选取（配方 2，作者裁定 2026-11-29）按词元混合长短推理：60% 是至多 8,192 个词元的完整 OpenThoughts3-1.2M 轨迹，按 id 次序，40% 是短演算解答（作者裁定 2026-12-09：由 Qwen3-8B 在非思考模式下于 GSM8K、MATH 和 AQuA-RAT 训练问题上生成，只有在答案与参考一致时才保留；它们取代了 NuminaMath-CoT 的），包装成轨迹的格式（解答在思考块里，然后是其框起来的答案），不同的问题优先；小的学生从短链比从长链学得更好，并从它们学会停下（Li 等，2025，arXiv:2502.12143）。留出集和 T1 替身是配方 1 的，来自 OpenThoughts3 文件的一个钉扎的十分之一（`PRETRAIN_SOURCE_FILES['openthoughts3']`；T1 下参考分词器的纯文本 `User: …\nAssistant: …`）；它的 `split.json` 和 `heldout.jsonl.gz` 位于 `cpt-qwen-traces-v1`（`--stage cpt-qwen-heldout`，T2 构建的一项前提）。回放是 FineWeb-Edu 文件 005；评测集是留出轨迹（500 段其问题没有任何训练文档问过的对话；`val_domain` 是它们整段对话的前 220 万个词元）、FineWeb-Edu 的验证分片，以及留出的书章节（书从不被训练）。T1 读取托管的 R2 分词分片（或在它们上传之前，构建器的本地输出）；T2 读取本地的 Qwen 分词分片（`uint32`，从不托管），由 `tools/build_pretraining_data.py --stage cpt-qwen-traces` 在一次重新生成第一次需要它们时构建（它下载大约 30 GB 的 parquet）。OpenThoughts3 的大多数轨迹停在其生成上限；两种选取都只保留完整的（存在 `</think>`，低于长度上限），清单按结尾计数每个划分的文档和词元（全部完整），以及每个混合成分被每条规则丢掉的文档。书只用于评测：它的留出章节（`shards['val_book']`）在任一处分词器下第一次使用时从书语料构建（数秒；确定的），它的训练章节根本不在分片里。

数据进入每个实验臂的作业身份以及每个结果存储的配置（`_cpt_data_id`）：在 T2 是已提交清单对四条词元流的布局哈希（本地分片对照它们检查），在 T1 是托管 tar 的 sha1。因此来自另一语料的文件夹或结果被拒绝，从不复用。书的章节被排除在身份之外：书的文本在构建之间会变，并且它从不被训练。

```{.python .input #continued-pretraining-lib-data}
%%tab pytorch
#@save
CptData = collections.namedtuple('CptData', ['table', 'shards', 'label'])

#@save
_CPT_STREAMS = (  # key, row label, source, licence
    ('traces', 'domain: reasoning traces',
     'OpenThoughts3-1.2M + Qwen3-8B CoT', 'Apache-2.0, MIT'),
    ('replay', 'replay: FineWeb-Edu', 'FineWeb-Edu file 005', 'ODC-By'),
    ('val_domain', 'val: held-out traces', 'question-disjoint',
     'Apache-2.0'),
    ('val_general', 'val: FineWeb-Edu', 'FineWeb-Edu validation',
     'ODC-By'),
    ('val_book', 'held-out book', 'never trained', 'CC BY-SA 4.0'))

#@save
_CPT_T1_TRACES = 'OpenThoughts3-1.2M'  # T1 keeps recipe 1's selection
_CPT_T1_LICENCE = 'Apache-2.0'  # its licence (the T2 mix adds MIT)

#@save
_CPT_DIRS = {  # 'heldout': recipe 1's split.json and held-out set
    't1': os.path.join('..', 'data', 'lm', 'cpt-t1-traces-v1'),
    # v3: the mix with Qwen3-8B solutions (manifest v6); v2 backs v5
    't2': os.path.join('..', 'data', 'lm', 'cpt-qwen-traces-v3'),
    'heldout': os.path.join('..', 'data', 'lm', 'cpt-qwen-traces-v1')}

#@save
_CPT_T1_KEYS = {'traces': 'cpt-traces-12m', 'val_domain': 'cpt-traces-val',
                'replay': 'cpt-fwedu-replay-12m'}

#@save
def book_split(every=5):
    """The book's sections, sorted by document id, as (train, held_out)
    lists of (doc_id, text): every fifth section is held out."""
    with d2l._quiet():
        corpus = d2l.book_corpus()
    docs = sorted(corpus.docs.values(), key=lambda d: d['doc_id'])
    pairs = [(d['doc_id'], d['text']) for d in docs]
    held = [p for i, p in enumerate(pairs) if i % every == every - 1]
    return [p for i, p in enumerate(pairs) if i % every != every - 1], held

def _cpt_tokenizer(tier):
    """The tokenizer of a tier: the reference tokenizer (T1) or Qwen3's."""
    with d2l._quiet():
        if tier == 't1':
            return d2l.r2_tokenizer()
        import transformers
        name = 'Qwen/Qwen3-0.6B-Base'
        return transformers.AutoTokenizer.from_pretrained(
            name, revision=d2l.HF_REVISIONS[name])

def _locked(path):
    """An exclusive file lock (a context manager) for a build that several
    processes may start at once."""
    import fcntl

    @contextlib.contextmanager
    def lock():
        os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
        with open(path, 'w') as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.flock(f, fcntl.LOCK_UN)
    return lock()

def _book_shards(tier):
    """{'val_book': the held-out sections} as TokenShards under the tier's
    tokenizer, built on first use (the train sections are never trained,
    so they are not built)."""
    tag = 'r2' if tier == 't1' else 'qwen'
    root = os.path.join('..', 'data', 'lm', f'cpt-book-{tag}-v1')
    out = {}
    with _locked(root + '.lock'):
        for key, docs in (('val_book', book_split()[1]),):
            folder = os.path.join(root, key)
            if not os.path.exists(os.path.join(folder, 'manifest.json')):
                tmp = f'{folder}.{os.getpid()}.tmp'
                shutil.rmtree(tmp, ignore_errors=True)
                with d2l._quiet():
                    d2l.write_shards(docs, _cpt_tokenizer(tier), tmp,
                                     'train', shard_tokens=10 ** 9)
                os.makedirs(root, exist_ok=True)
                os.replace(tmp, folder)
            out[key] = d2l.TokenShards(folder, 'train')
    return out

def _cpt_t1_shards():
    """The T1 shards: the hosted ones, or the builder's local output before
    their upload."""
    out = {}
    for key, name in _CPT_T1_KEYS.items():
        local = os.path.join(_CPT_DIRS['t1'], key)
        if d2l.PRETRAIN_ARTIFACTS[name][0] in d2l.DATA_HUB:
            out[key] = d2l.load_artifact(name)
        elif os.path.exists(os.path.join(local, 'manifest.json')):
            out[key] = d2l.TokenShards(local, 'train')
        else:
            raise KeyError(f'{name} is not committed yet; build it with '
                           'tools/build_pretraining_data.py --stage '
                           'cpt-t1-traces')
    out['val_general'] = d2l.reference_shards('val')
    return dict(out, **_book_shards('t1'))

def _run_builder(stage):
    """Run tools/build_pretraining_data.py --stage stage (quietly)."""
    import subprocess
    import sys
    repo = os.path.dirname(os.path.dirname(os.path.abspath(d2l.__file__)))
    subprocess.run([sys.executable, os.path.join(
        repo, 'tools', 'build_pretraining_data.py'), '--stage', stage],
        check=True, cwd=repo, stdout=subprocess.DEVNULL)

def _cpt_manifest_committed():
    return d2l.PRETRAIN_ARTIFACTS['cpt-qwen-manifest'][0] in d2l.DATA_HUB

def _cpt_qwen_shards():
    """The T2 shards (Qwen tokens, local), built through the builder when
    missing; checked against the committed manifest when there is one."""
    keys = [k for k, *_ in _CPT_STREAMS if k != 'val_book']
    root = _CPT_DIRS['t2']
    have = lambda: all(os.path.exists(os.path.join(root, k,
                                                   'manifest.json'))
                       for k in keys)
    with _locked(root + '.lock'):
        if not have():
            _run_builder('cpt-qwen-traces')
    out = {k: d2l.TokenShards(os.path.join(root, k), 'train') for k in keys}
    if _cpt_manifest_committed():
        layout = d2l.load_artifact('cpt-qwen-manifest').layout
        for k, s in out.items():
            if d2l._layout_hash(s) != layout[k]:
                raise ValueError(f'{k}: the local shards differ from the '
                                 'committed manifest; rebuild them')
    return dict(out, **_book_shards('t2'))

def chatml(messages):
    """A conversation (dicts with role and content) as ChatML text: per
    message <|im_start|>role, a newline, the content verbatim, <|im_end|>
    and a newline. These are the ChatML markers of Qwen3 and SmolLM3, not
    their full chat templates (Qwen3's adds a newline after <think> and an
    empty think block to a reply without one)."""
    return ''.join(f'<|im_start|>{m["role"]}\n{m["content"]}<|im_end|>\n'
                   for m in messages)

def trace_conversations():
    """The 500 held-out reasoning-trace conversations of the section's
    corpus (OpenThoughts3-1.2M; no training document asks their questions
    or has more than 20% of its 50-token windows in them), in id order: a
    DataFrame with doc_id, question_id, domain, source and messages (role,
    content). Every reply is complete (its </think> present, below the
    length cap). They are recipe 1's held-out set, unchanged by recipe 2's
    training selection (the same ids, the manifest's ids_sha1). Local
    only: read from recipe 1's folder (_CPT_DIRS['heldout'],
    cpt-qwen-traces-v1, whose split.json and heldout.jsonl.gz are a
    prerequisite of the T2 build), written on a fresh box by
    tools/build_pretraining_data.py --stage cpt-qwen-heldout (recipe 1's
    scan of 12 files, about 4 minutes; never the full T2 build), which
    runs the first time they are needed under the folder's lock; when the
    manifest is committed, the ids must be the ones it lists
    (ids_sha1)."""
    import gzip
    path = os.path.join(_CPT_DIRS['heldout'], 'heldout.jsonl.gz')
    if not os.path.exists(path):  # the builder takes the folder's lock
        _run_builder('cpt-qwen-heldout')
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        conv = pd.DataFrame([json.loads(line) for line in f])
    if _cpt_manifest_committed():
        want = d2l.load_artifact('cpt-qwen-manifest').ids_sha1['heldout']
        got = hashlib.sha1(' '.join(conv['doc_id']).encode()).hexdigest()
        if got != want:
            raise ValueError(f'{path} holds other conversations than the '
                             'committed manifest lists; rebuild it')
    return conv

def trace_windows(tokenizer, T=2048, n=None, render=chatml):
    """One window per held-out conversation (the first n; all 500 by
    default): the first min(T, length) token ids of render(messages) under
    tokenizer (a Transformers tokenizer), as int64 arrays (a few
    conversations are shorter than 2,048 tokens). With the default ChatML
    rendering the chat markers must be the tokenizer's own special tokens,
    so a window reads as the model's chat format does."""
    conv = trace_conversations()
    conv = conv if n is None else conv.iloc[:n]
    if render is chatml:
        marks = tokenizer.convert_tokens_to_ids(['<|im_start|>',
                                                 '<|im_end|>'])
        if None in marks or tokenizer.unk_token_id in marks:
            raise ValueError('the tokenizer has no ChatML markers')
    ids = tokenizer([render(m) for m in conv['messages']],
                    add_special_tokens=False, verbose=False)['input_ids']
    return [np.asarray(x[:T], dtype=np.int64) for x in ids]

def qwen3_val_tokens(n=4, T=512):
    """n sequences of T Qwen3 tokens, each the start of one FineWeb-Edu
    validation document of at least T tokens, as a LongTensor (n, T)."""
    import gzip
    tok, out = _cpt_tokenizer('t2'), []
    root = d2l.reference_shards('val').root
    with gzip.open(os.path.join(root, 'val.jsonl.gz'), 'rt') as f:
        for line in f:
            ids = tok(json.loads(line)['text'])['input_ids']
            if len(ids) >= T:
                out.append(ids[:T])
            if len(out) == n:
                break
    return torch.tensor(out)

def _shard_table(shards, tier='t2'):
    """stream, documents, tokens, source, licence of each stream (the
    traces' source names their rendering: ChatML at T2, plain text at T1,
    whose traces are recipe 1's OpenThoughts3-1.2M selection)."""
    form = {'t1': 'plain text', 't2': 'ChatML'}[tier]
    rows = []
    for k, label, src, lic in _CPT_STREAMS:
        if k == 'traces':
            src = f'{_CPT_T1_TRACES if tier == "t1" else src}, {form}'
            lic = _CPT_T1_LICENCE if tier == 't1' else lic
        rows.append((label, shards[k].n_docs, shards[k].n_tokens, src, lic))
    return pd.DataFrame(rows, columns=['stream', 'documents', 'tokens',
                                       'source', 'licence'])

def _cpt_qwen_regenerating():
    names = set(_CPT_QWEN_NAMES.values()) | {'cpt-qwen-evals'}
    return bool(d2l._regenerating() & names)

def cpt_data(tier='t2'):
    """The arms' data: CptData(table, shards, label). table: per stream
    (domain reasoning: at T2 long OpenThoughts3-1.2M traces and short
    Qwen3-8B solutions, 60:40 by tokens, at T1 OpenThoughts3-1.2M
    traces; replay FineWeb-Edu; the three evaluation sets: held-out
    traces, FineWeb-Edu validation, held-out book) documents, tokens,
    source and licence. 't1': the R2-tokenized shards.
    't2': in a normal run the committed manifest's table (no shard is
    opened, built or downloaded; shards is None); in a regeneration of the
    Qwen arms the local Qwen-tokenized shards. shards: 'traces', 'replay',
    'val_domain', 'val_general', 'val_book' (the book is evaluation
    only)."""
    if tier == 't1':
        shards = _cpt_t1_shards()
        return CptData(_shard_table(shards, 't1'), shards, '')
    if tier != 't2':
        raise ValueError(f"tier is 't1' or 't2', not {tier!r}")
    if _cpt_qwen_regenerating():
        shards = _cpt_qwen_shards()
        return CptData(_shard_table(shards), shards, '')
    if _cpt_manifest_committed():
        return CptData(d2l.load_artifact('cpt-qwen-manifest').table, None,
                       '')
    if d2l._regenerating():
        return d2l._show_label(CptData(pd.DataFrame(columns=[
            'stream', 'documents', 'tokens', 'source', 'licence']), None,
            'cpt-qwen-manifest pending'))
    raise KeyError('cpt-qwen-manifest is not committed yet')

def _cpt_data_id(tier):
    """The identity of a tier's training and evaluation streams (traces,
    replay, val_domain, val_general; the book is left out): T2 the
    committed manifest's layout hashes (the local shards are checked
    against them when they are opened), T1 the sha1 of each hosted tar
    (the local shards' layout hash before its upload) and the reference
    model's validation shards' layout hash."""
    keys = ('traces', 'replay', 'val_domain', 'val_general')
    if tier == 't2':
        if not _cpt_manifest_committed():
            raise KeyError('cpt-qwen-manifest is not committed yet')
        layout = d2l.load_artifact('cpt-qwen-manifest').layout
        return {k: layout[k] for k in keys}
    if tier != 't1':
        raise ValueError(f"tier is 't1' or 't2', not {tier!r}")
    out = {}
    for k, name in _CPT_T1_KEYS.items():
        key = d2l.PRETRAIN_ARTIFACTS[name][0]
        out[k] = (d2l.DATA_HUB[key][1] if key in d2l.DATA_HUB else
                  d2l._layout_hash(d2l.TokenShards(
                      os.path.join(_CPT_DIRS['t1'], k), 'train')))
    out['val_general'] = d2l._layout_hash(d2l.reference_shards('val'))
    return {k: out[k] for k in keys}
```

## 按文档的损失与套件（Losses per Document and the Suite）

评测像训练那样，在训练长度的窗口里、带文档掩码，读取一个评测集的前 `tokens` 个词元，并把每个目标的 NLL 加到它所属于的文档上（一篇文档的 EOS 属于它）。一个集的按词元加权损失，是其文档 NLL 之和除以其被打分词元之和。

```{.python .input #continued-pretraining-lib-losses}
%%tab pytorch
#@save
_CPT_EVAL_TOKENS = 2 ** 19  # the evaluations during training, per set

#@save
_CPT_FULL_TOKENS = 2 ** 21  # the full evaluation, per set (2.1M tokens)

#@save
_CPT_SETS = {'domain': 'val_domain', 'general': 'val_general',
             'book': 'val_book'}

#@save
def _token_nll(H, W, Y, chunk=2048):
    """Per-target NLL in fp32 from hidden states and the output weight,
    chunk positions at a time (0 where the target is ignored)."""
    h, y = H.flatten(0, -2), Y.flatten()
    out = torch.zeros(len(y), dtype=torch.float32, device=H.device)
    for i in range(0, len(y), chunk):
        logits = F.linear(h[i:i + chunk], W).float()
        out[i:i + chunk] = F.cross_entropy(logits, y[i:i + chunk],
                                           ignore_index=-100,
                                           reduction='none')
    return out.view(Y.shape)

@torch.no_grad()
def _doc_nll(model, shards, T, tokens=None, batch=8, chunk=2048):
    """Per-document summed NLL and scored targets (doc_id, sum_nll,
    n_tokens) on the first `tokens` tokens of shards (all if None), in
    windows of T tokens with document masks; the model in its own dtype
    under bf16 autocast on a GPU."""
    n_win = (shards.n_tokens - 1) // T
    if tokens is not None:  # tokens // T windows: full batches, one compile
        n_win = min(n_win, max(1, tokens // T))
    eos = shards.eos_id
    toks = shards.read(0, n_win * T + 1).astype(np.int64)
    doc = np.concatenate([[0], np.cumsum(toks == eos)[:-1]])
    dev = next(model.parameters()).device
    nll, cnt = np.zeros(doc[-1] + 1), np.zeros(doc[-1] + 1)
    was_training = model.training
    model.eval()
    for i in range(0, n_win, batch):
        rows = np.arange(i, min(i + batch, n_win))
        Wn = torch.from_numpy(np.stack([toks[j * T:(j + 1) * T + 1]
                                        for j in rows])).to(dev)
        X, Y = Wn[:, :-1], Wn[:, 1:].clone()
        Y[X == eos] = -100
        ctx = d2l.PackCtx(*d2l.doc_ids_from_eos(X.int(), eos))
        with torch.autocast(dev.type, torch.bfloat16,
                            enabled=dev.type == 'cuda'):
            H, Wt = model(X, ctx, return_hidden=True)
        loss = _token_nll(H, Wt, Y, chunk).cpu().numpy()
        valid = (Y != -100).cpu().numpy()
        d = doc[np.add.outer(rows * T, np.arange(1, T + 1))][valid]
        nll += np.bincount(d, weights=loss[valid], minlength=len(nll))
        cnt += np.bincount(d, minlength=len(cnt))
    model.train(was_training)
    keep = cnt > 0
    return pd.DataFrame(dict(doc_id=np.flatnonzero(keep), sum_nll=nll[keep],
                             n_tokens=cnt[keep].astype(np.int64)))

def _cpt_docs(model, shards, T, tokens):
    """Per-document rows (set, doc_id, sum_nll, n_tokens) of the three
    evaluation sets."""
    return pd.concat([_doc_nll(model, shards[k], T, tokens).assign(set=s)
                      for s, k in _CPT_SETS.items()], ignore_index=True)[
        ['set', 'doc_id', 'sum_nll', 'n_tokens']]

def _set_losses(docs):
    """{'<set>_loss': token-weighted loss} of per-document rows."""
    g = docs.groupby('set')[['sum_nll', 'n_tokens']].sum()
    return {f'{s}_loss': float(g.loc[s, 'sum_nll'] / g.loc[s, 'n_tokens'])
            for s in _CPT_SETS if s in g.index}

def suite_mean(items, by=('arm', 'step')):
    """The suite's mean accuracy (the mean over tasks of each task's mean
    score) per group of items."""
    by = list(by)
    per_task = items.groupby(by + ['task'])['score'].mean()
    return per_task.groupby(level=by).mean()

def _cpt_suite(tasks, n_max=None, n_task=None, name='cpt', batch_size=16):
    """An EvalSuite of tasks with at most n_max items each (all if None);
    n_task {task: n} sets single tasks; subsets seeded with 0."""
    out = []
    for t in tasks:
        task = d2l.EVAL_TASKS[t]
        n = (n_task or {}).get(t, n_max)
        if n is not None:
            with d2l._quiet():
                total = len(d2l._eval_load_rows(d2l._eval_canonical(task)))
            task = task._replace(n=min(n, total), subset_seed=0)
        out.append(task)
    with d2l._quiet():
        return d2l.EvalSuite(out, name=name, batch_size=batch_size)

def _suite_items(suite, model, tokenizer):
    """Per-item scores (task, item_id, score) of model on suite, under bf16
    autocast on a GPU (the model may hold fp32 master weights)."""
    dev = next(model.parameters()).device
    was_training = model.training
    model.eval()
    with d2l._quiet(), torch.autocast(dev.type, torch.bfloat16,
                                      enabled=dev.type == 'cuda'):
        res = suite.run(model, tokenizer)
    model.train(was_training)
    return res.per_item[['task', 'item_id', 'score']].reset_index(drop=True)
```

## 两种格式下的 GSM8K（GSM8K in Two Formats）
实验臂在一个测试集上得到了什么：500 道 GSM8K 测试题（第 18 章任务所抽取的带种子子集，种子 0），两种格式。补全格式是第 18 章的 `gsm8k_cot` 任务（八条写出的思维链，256 个新词元，在下一个 `Q:`、文档结束或一个 ChatML 或思考标记处停止，即标准评测框架的轮结束停止：lm-evaluation-harness 的 gsm8k-cot 在 `Q:`、`</s>` 和 `<|im_end|>` 处停止），这是基座模型的格式。聊天格式是一轮 ChatML 用户轮加上助手的生成提示，没有系统轮，也没有预填的 `<think>`：实验臂所训练的推理轨迹的格式。一条聊天回复得到 16,384 个新词元，并用 Qwen3 的思考模式设定抽样（温度 0.6、top-p 0.95、top-k 20；每题一个样本，由题目的 id 播种，`_gsm8k_seed`）；补全格式以及下面的强制答案贪心解码。贪心的聊天回复会循环：在第 3 次运行的试点里，实验臂 A 和 C 的每一条贪心回复都从大约第 600 个词元起逐字重复一段，直到预算，在 4,096 和 16,384 个词元下都如此（investigate/gsm8k16k；作者裁定 2026-11-29）。实验臂 A 已经学会一条轨迹在哪里关闭（在留出轨迹上教师强制时，它在 16 条里有 16 条把 `</think>` 首先放在其真实位置）；实验臂 C，在十分之一的学习率下，没有学会（16 条里 0 条）。一条聊天回复的答案是其最后一个 `</think>` 之后最后一个 `\boxed{}` 的内容，否则是 `extract_answer` 在那里找到的数（当它没有打开思考块时是整条回复）。一条在预算处被截断的回复没有答案，一条打开了思考块并在关闭它之前用 `<|im_end|>` 结束的回复也没有：那就是预先登记的得分。第二种读出从那些回复强制给出一个答案（预算强制，Muennighoff 等，2025，s1）：到目前为止的回复、若思考块开着则一个 `</think>`，以及提示 `The final answer is $\boxed{`，贪心继续最多 32 个词元直到关闭的花括号。自己答出的回复保持它们的得分；强制得分以每条被截断回复 32 个词元的代价给每一题一个数，被截断份额保持它自己的列（F21 审查发现 1：平均 15K 个词元的轨迹教会超过 4,096 的思考，因此单靠预先登记的得分可能测量的是思考长度，而不是技能）。按题目，表保持得分、强制得分、回复是否在预算处被截断、它是否打开并关闭了一个思考块、一条补全回复是否在一个 ChatML 或思考标记处结束（一个在包装轨迹上训练的实验臂可以用包装的尾巴 `</think>` 和 `<|im_end|>` 关闭一个 8-shot 答案；回复已经在那里结束，因此生成在标记处停止，对其之前的文本打分），以及新词元数。模型自己的文件还保持每条回复的文本、抽出的答案、强制续写及其答案，因此回复可以被阅读并重新打分，而不必再生成；合并后的产物只持有上面那些列。每个模型每种格式保持一份文件（`gsm8k-completion.json.gz`、`gsm8k-chat.json.gz`），在该格式自己的设定下（`_cpt_gsm8k_settings(format)`：题目、预算、解码、批量大小，以及 `_GSM8K_SCORER` 里该格式的打分器版本，每当该格式的答案或停止规则改变时升高），因此一份在更旧规则下打分的文件被拒绝，不被复用，对一种格式的改动留下另一种格式的文件有效：基座的聊天文件（在 16,384 个抽样词元下 19.6 GPU 小时）比第 4 次运行的补全停止活得更久。

生成在一个 Transformers Qwen3 模型上运行，它把不同长度的提示组成批量（左填充），实验臂的权重从本书的布局映射回来（`_qwen3_hf_state` 反转 `map_qwen3_state_dict`）。Qwen3-0.6B 的键值缓存每个位置花费 28 层 × 8 头 × 128 × 2 × 2 B = 112 KiB，在 8 条 16,384 + 300 个位置的聊天回复下大约 14 GiB；测得批量 8 峰值分配 16.3 GiB（第 3 次运行的试点）。强制答案预填充最多 16,700 个词元的提示，一次跑 2 条：在 8 时，预填充的 4 GiB 填充掩码（8 × 16.4K × 16.4K）在一块 24 GiB 的卡上，旁边已经用了 19 GiB，放不下。bf16 下带左填充的解码不是批量不变的，因此批量大小是每份缓存文件设定的一部分。一个模型的两种格式，当每一条聊天回复都跑到预算时，在一块 4090 上最多大约 20 小时（第 3 次运行的试点：16,384 下每题 144 秒），因此五个模型可以在分开的卡上并排打分：每个进程填满其模型的缓存文件（基座用 `_cpt_gsm8k_all(cfgs, arms=())`，一个实验臂用 `arms=[arm], base=False`，它不需要基座文件），`cpt-qwen-evals` 把它们读回来。一个回复跑到预算的模型也可以按题目分到各卡（`shard=(i, k)`）：分片从 32 的倍数的题目开始，因此每一个补全和聊天批量持有它在一次运行里所持有的题目，所有分片的强制答案随后在一遍里运行（`gsm8k_force`），因此它们的配对也是一次运行的；在同样的批量下舍入相同，因此合并后的文件等于一次运行的，直到非确定的 GPU 计算核。
```{.python .input #continued-pretraining-lib-gsm8k}
%%tab pytorch
#@save
_CPT_GSM8K = dict(n=500, seed=0, budget=dict(completion=256, chat=16384),
                  force=32,  # force: tokens after the forced-answer cue
                  decoding=dict(chat=dict(  # Qwen3's thinking-mode settings
                      strategy='sample', temperature=0.6, p=0.95, k=20)))

#@save
_GSM8K_BATCH = dict(completion=32, chat=8, force=2)  # per batch

#@save
def _gsm8k_seed(item_id):
    """An item's sampling seed: a function of its id alone, so a re-run
    with the same batches reproduces the reply, and in another order or
    subset the item draws the same random numbers (its reply can still
    change: batched bf16 logits depend on the batch). The base and every
    arm draw the same numbers per item."""
    import zlib
    return zlib.crc32(f'gsm8k:{item_id}'.encode())

#@save
_GSM8K_CUE = 'The final answer is $\\boxed{'  # budget forcing (s1)

#@save
_CHAT_MARKS = ('<|im_start|>', '<|im_end|>', '<think>', '</think>')

#@save
_GSM8K_SCORER = dict(  # per format: raise when its answer or stop rules change
    completion=3,  # 3: stops at the chat marks (run 4)
    chat=2)  # gsm8k_chat_answer, the box, forcing

#@save
_GSM8K_FORMATS = ('completion', 'chat')

#@save
_GSM8K_TEXT = ['text', 'pred', 'forced_pred', 'forced_text']  # local only

#@save
def gsm8k_items(n=500, seed=0):
    """n GSM8K test items (the seeded subset of chapter 18's tasks): dicts
    with id, question, reference and the 8-shot completion prompt of the
    gsm8k_cot task."""
    with d2l._quiet():
        suite = d2l.EvalSuite(['gsm8k_cot'], n=n, seed=seed)
    return suite.items('gsm8k_cot')

def gsm8k_chat_prompt(question):
    """One ChatML user turn and the assistant's generation prompt."""
    return (chatml([dict(role='user', content=question)])
            + '<|im_start|>assistant\n')

def _think_state(text):
    """(opened, closed): whether a reply opened a <think> block, and
    whether its last one is closed."""
    if '<think>' not in text:
        return False, '</think>' in text
    return True, '</think>' in text.split('<think>')[-1]

def gsm8k_chat_answer(text, finish_reason):
    """The answer of a chat reply, or None: a reply cut at the budget, or
    one that opened a think block and never closed it, has none; else,
    after the last </think> (in the whole reply when it did not think),
    the number in the last \\boxed{} if one holds a number, otherwise the
    number d2l.extract_answer finds there."""
    opened, closed = _think_state(text)
    if finish_reason == 'length' or (opened and not closed):
        return None
    tail = text.split('</think>')[-1]
    boxed = d2l.extract_answer(tail, 'boxed')
    return (boxed and d2l.extract_answer(boxed, 'gsm8k')) or \
        d2l.extract_answer(tail, 'gsm8k')

def gsm8k_force_prompt(prompt, text):
    """Budget forcing: the prompt, the reply so far, a closing </think>
    if a think block is open, and the answer cue."""
    opened, closed = _think_state(text)
    close = '\n</think>' if opened and not closed else ''
    return prompt + text + close + '\n\n' + _GSM8K_CUE

def _math500_seed(item_id):
    """A MATH-500 item's sampling seed, as _gsm8k_seed's but in its own
    namespace ('math500:'), so no MATH-500 id draws a GSM8K item's
    numbers."""
    import zlib
    return zlib.crc32(f'math500:{item_id}'.encode())

def _answer_rules(kind):
    """How score_gsm8k reads and compares answers of kind 'gsm8k' (the
    chain-of-thought format, stop at 'Q:', numbers compared as
    extract_answer writes them, seeds _gsm8k_seed) or 'math' (MATH-500's
    numeric subset: the Minerva format, stop at 'Problem:', values
    compared as fractions, seeds _math500_seed)."""
    if kind == 'gsm8k':
        num = lambda t: d2l.extract_answer(t, 'gsm8k')
        return dict(stop='Q:', completion=num, chat=gsm8k_chat_answer,
                    force_stop='}', forced=num, seed=_gsm8k_seed)
    if kind == 'math':
        return dict(stop='Problem:', completion=math_completion_answer,
                    chat=math_chat_answer, force_stop='}$',
                    forced=lambda t: math_prediction_value(
                        d2l.extract_answer('\\boxed{' + t + '}', 'boxed')),
                    seed=_math500_seed)
    raise ValueError(f"kind is 'gsm8k' or 'math', not {kind!r}")

def _ended_at_mark(tokenizer, g):
    """Whether the completion reply g (a Generation) ended at a chat
    marker. generate cuts the text before the stop string that ended a
    reply ('stop'), so the decoded tokens, whose text g.text begins,
    show which one it was; a marker inside the text also counts."""
    if any(m in g.text for m in _CHAT_MARKS):  # guard: generate cut it
        return True
    return g.finish_reason == 'stop' and tokenizer.decode(
        g.token_ids)[len(g.text):].startswith(_CHAT_MARKS)

def score_gsm8k(model, tokenizer, items, formats=('completion', 'chat'),
                budget=None, batch_size=None, chat_prompt=None, force=None,
                end_token='<|endoftext|>', decoding=None, kind='gsm8k'):
    """GSM8K replies of model per item and format ('completion':
    the 8-shot prompt; 'chat': chat_prompt(question), by default
    gsm8k_chat_prompt): a DataFrame with format, item_id, score (exact
    match), forced (the score with budget forcing: a chat reply without an
    answer of its own is continued from gsm8k_force_prompt for at most
    `force` tokens, default _CPT_GSM8K['force'], 0 = off; else the score),
    cut (stopped at the budget), thinks and closed (opened and closed a
    think block), chat_tokens (a chat reply wrote a ChatML or think
    marker; a completion ended at one), new_tokens, and the columns of
    _GSM8K_TEXT: the reply's text (a completion's without the string
    that stopped it), its answer (pred), the forced answer and the forced
    continuation's text (None when not forced). budget is {format: n},
    batch_size {format or 'force': n}; end_token is the tokenizer's
    document end (Qwen3's <|endoftext|>, SmolLM3's <|end_of_text|>),
    which ends a completion (as do 'Q:' and the strings of _CHAT_MARKS,
    stop strings, so the same for every tokenizer), and with <|im_end|>
    a chat reply. decoding is {format: generate's
    strategy and its settings}; a format without one, and the forced
    continuation, decode greedily; a sampled format draws one reply per
    item from the item's own seed (_gsm8k_seed) unless its entry gives
    generate's seed. kind 'math' scores MATH-500 items (_answer_rules:
    the stop 'Problem:' in place of 'Q:', MATH answers, _math500_seed)
    in the same two formats."""
    budget = {**_CPT_GSM8K['budget'], **(budget or {})}
    batch = {**_GSM8K_BATCH, **(batch_size or {})}
    force = _CPT_GSM8K['force'] if force is None else force
    chat_prompt = chat_prompt or gsm8k_chat_prompt
    rules = _answer_rules(kind)
    ids = {m: tokenizer.convert_tokens_to_ids(m) for m in
           (end_token, '<|im_end|>')}
    rows = []
    for fmt in formats:
        if fmt == 'completion':  # a chat marker ends the reply, as 'Q:'
            prompts, stop, eos = ([it['prompt'] for it in items],
                                  [rules['stop'], *_CHAT_MARKS],
                                  [ids[end_token]])
        elif fmt == 'chat':
            prompts, stop, eos = ([chat_prompt(it['question'])
                                   for it in items], None, list(ids.values()))
        else:
            raise ValueError(f"format is 'completion' or 'chat', not {fmt!r}")
        how = dict((decoding or {}).get(fmt) or {})
        if how.get('strategy', 'greedy') != 'greedy':
            how.setdefault('seed', [rules['seed'](it['id'])
                                    for it in items])
        gens = d2l.generate(model, tokenizer, prompts, budget[fmt],
                            eos_token_ids=eos, stop=stop,
                            batch_size=batch[fmt], **how)
        if fmt == 'chat':  # forced below (gsm8k_force)
            preds = [rules['chat'](g.text, g.finish_reason) for g in gens]
            forced, more_text = list(preds), [None] * len(gens)
            marked = [any(m in g.text for m in _CHAT_MARKS) for g in gens]
        else:  # the reply has ended at its first chat marker
            # guard: generate already stops at the markers and cuts them
            preds = [rules['completion'](g.text[:min(
                [g.text.find(m) for m in _CHAT_MARKS if m in g.text],
                default=None)]) for g in gens]
            forced, more_text = preds, [None] * len(gens)
            marked = [_ended_at_mark(tokenizer, g) for g in gens]
        right = lambda p, it: float(p is not None and p == it['reference'])
        for it, g, pred, fp, mt, mk in zip(items, gens, preds, forced,
                                           more_text, marked):
            opened, closed = _think_state(g.text)
            rows.append(dict(format=fmt, item_id=it['id'],
                             score=right(pred, it), forced=right(fp, it),
                             cut=g.finish_reason == 'length', thinks=opened,
                             closed=closed, chat_tokens=mk,
                             new_tokens=len(g.token_ids), text=g.text,
                             pred=pred, forced_pred=fp, forced_text=mt))
    res = pd.DataFrame(rows, columns=[c for c in _CPT_COLUMNS['gsm8k']
                                      if c != 'arm'] + _GSM8K_TEXT)
    return gsm8k_force(model, tokenizer, items, res, force, batch['force'],
                       chat_prompt, end_token, kind) if force else res

def gsm8k_force(model, tokenizer, items, res, force=None, batch_size=None,
                chat_prompt=None, end_token='<|endoftext|>', kind='gsm8k'):
    """Budget forcing (see score_gsm8k) of res's chat rows without an
    answer of their own (cut at the budget, or a think block never
    closed), in res's row order and batch_size (default
    _GSM8K_BATCH['force']) at a time, greedily for at most `force` tokens
    up to the box's closing brace; returns a copy of res with forced,
    forced_pred and forced_text set for those rows. res is score_gsm8k's
    frame computed with force=0, or the frames of item shards concatenated
    in item order, which gives the forced rows the batches of one run.
    kind 'math': MATH-500's forced answers (_answer_rules: the box closed
    by '}$', the value compared as a fraction)."""
    force = _CPT_GSM8K['force'] if force is None else force
    batch_size = batch_size or _GSM8K_BATCH['force']
    chat_prompt = chat_prompt or gsm8k_chat_prompt
    rules = _answer_rules(kind)
    eos = [tokenizer.convert_tokens_to_ids(m)
           for m in (end_token, '<|im_end|>')]
    item = {it['id']: it for it in items}
    if len(item) != len(items):
        raise ValueError('item ids are not unique')
    res = res.copy()
    todo = [r for r in res.index if force and res.at[r, 'format'] == 'chat'
            and (res.at[r, 'cut'] or (res.at[r, 'thinks']
                                      and not res.at[r, 'closed']))]
    if todo:
        more = d2l.generate(
            model, tokenizer, [gsm8k_force_prompt(
                chat_prompt(item[res.at[r, 'item_id']]['question']),
                res.at[r, 'text']) for r in todo], force,
            eos_token_ids=eos, stop=[rules['force_stop']],
            batch_size=batch_size)
        for r, m in zip(todo, more):
            fp = rules['forced'](m.text)
            ref = item[res.at[r, 'item_id']]['reference']
            res.at[r, 'forced'] = float(fp is not None and fp == ref)
            res.at[r, 'forced_pred'] = fp
            res.at[r, 'forced_text'] = m.text
    return res

def _qwen3_hf_state(state, cfg):
    """A Transformers Qwen3 state dict from a Qwen3GPT or PackedGPT state
    dict (map_qwen3_state_dict inverted: names back, and the RoPE rows of
    q_proj and k_proj and the gains of q_norm and k_norm permuted back to
    Transformers' split halves); no lm_head when the embeddings are
    tied. A KeyError lists the tensors not consumed or not produced."""
    kw = d2l.qwen3_gpt_kwargs(cfg)
    d_h = kw['head_dim'] or kw['num_hiddens'] // kw['num_heads']
    inv = torch.argsort(d2l.qwen3_rope_permutation(d_h))
    back = lambda W: W.unflatten(0, (-1, d_h))[:, inv.to(W.device)].flatten(
        0, 1)
    keep = lambda W: W
    layer = {'norm1': ('input_layernorm', keep),
             'attention.W_q': ('self_attn.q_proj', back),
             'attention.W_k': ('self_attn.k_proj', back),
             'attention.W_v': ('self_attn.v_proj', keep),
             'attention.W_o': ('self_attn.o_proj', keep),
             'attention.q_norm': ('self_attn.q_norm', back),
             'attention.k_norm': ('self_attn.k_norm', back),
             'norm2': ('post_attention_layernorm', keep),
             'ffn.W_g': ('mlp.gate_proj', keep),
             'ffn.W_1': ('mlp.up_proj', keep),
             'ffn.W_2': ('mlp.down_proj', keep)}
    names = {'token_emb': ('model.embed_tokens', keep),
             'norm': ('model.norm', keep)}
    for i in range(kw['num_blks']):
        names.update({f'blks.{i}.{ours}': (f'model.layers.{i}.{hf}', f)
                      for ours, (hf, f) in layer.items()})
    if not kw['tie_embeddings']:
        names['lm_head'] = ('lm_head', keep)
    left, out = dict(state), {}
    missing = [n for n in names if n + '.weight' not in left]
    for ours, (hf, f) in names.items():
        if ours + '.weight' in left:
            out[hf + '.weight'] = f(left.pop(ours + '.weight'))
    if left or missing:
        raise KeyError(f'not consumed: {sorted(left)}; missing: {missing}')
    return out

def _load_into_hf(hf, path):
    """Load the weights of a PackedGPT bf16 file (an arm's final
    checkpoint) into the Transformers Qwen3 model hf of the same shape."""
    from safetensors.torch import load_file
    state = load_file(path, device=str(hf.device))
    hf_state = _qwen3_hf_state(state, hf.config)
    missing, unexpected = hf.load_state_dict(hf_state, strict=False)
    tied = {'lm_head.weight'} if hf.config.tie_word_embeddings else set()
    if unexpected or set(missing) - tied:
        raise KeyError(f'{path}: missing {missing}, unexpected {unexpected}')

def _cpt_hf_qwen(name='Qwen/Qwen3-0.6B-Base'):
    """(Transformers model, tokenizer) of the pinned base, bf16, quietly."""
    with d2l._quiet():
        return d2l.load_hf(name, revision=d2l.HF_REVISIONS[name],
                           dtype=torch.bfloat16)

def gsm8k_shard_bounds(n, shards, align=32):
    """(start, stop) of each of shards contiguous item ranges of n items,
    the align-item blocks spread evenly, every start a multiple of align (a multiple of every batch size of
    _GSM8K_BATCH but 'force', which gsm8k_force runs over all shards), so
    each shard's batches are the batches of one run over all n items."""
    if any(align % b for f, b in _GSM8K_BATCH.items() if f != 'force'):
        raise ValueError(f'align {align} is not a multiple of {_GSM8K_BATCH}')
    blocks = -(-n // align)  # align-item blocks, spread evenly
    if not 1 <= shards <= blocks:
        raise ValueError(f'{n} items do not make {shards} shards of '
                         f'{align}-item blocks')
    ends = [align * (blocks * (i + 1) // shards) for i in range(shards)]
    return [(a, min(b, n)) for a, b in zip([0] + ends[:-1], ends)]

def _cpt_gsm8k_one(folder, ident, model_fn, items, shard=None):
    """score_gsm8k of the model model_fn() returns, one file per format
    (folder/gsm8k-<format>.json.gz) under ident, the model's identity,
    with that format's settings (_cpt_gsm8k_settings(format)): a file is
    read back when its identity matches and refused otherwise, and only
    the formats without a file are scored, so a change to one format's
    settings leaves the other format's file valid. shard=(i, k) scores
    only the i-th of k item shards (gsm8k_shard_bounds) without forcing,
    kept in folder/gsm8k-<format>-shard{i}of{k}.json.gz, and returns
    None (also when those shards or the formats' files are there); once
    all k shard files of a format are there, the call without shard
    merges them in item order (the item ids checked against items),
    forces the chat replies of all shards in one pass (gsm8k_force) and
    writes the format's file, which then equals one run's (the same
    batches, so the same rounding; differences can come only from
    nondeterministic GPU kernels). A shard whose file is there is
    checked and kept, not scored again. A file of the old layout (both
    formats in gsm8k.json.gz or gsm8k-shard*) is refused, not ignored.
    Returns the completion rows, then the chat rows."""
    path = lambda f: os.path.join(folder, f'gsm8k-{f}.json.gz')
    part = lambda f, i, k: os.path.join(folder,
                                        f'gsm8k-{f}-shard{i}of{k}.json.gz')
    want = lambda f, **kw: dict(ident, settings=_cpt_gsm8k_settings(f),
                                **kw)
    write = lambda p, res, config: d2l._write_result(
        p, 'json-table', res.reset_index(drop=True), dict(config=config,
                                                         label=''))
    old = [x for x in (os.listdir(folder) if os.path.isdir(folder) else [])
           if x == 'gsm8k.json.gz' or (x.startswith('gsm8k-shard')
                                       and x.endswith('.json.gz'))]
    if old:  # the layout before run 4: both formats in one file
        raise ValueError(f'{folder}: {sorted(old)} hold both formats under '
                         'one identity (the old layout): migrate the chat '
                         'rows to gsm8k-chat.json.gz or move them aside')
    done = {}
    for f in _GSM8K_FORMATS:
        if os.path.exists(path(f)):
            done[f] = d2l._read_result(path(f), 'json-table')
            d2l._check_config(done[f], want(f), path(f))
    todo = [f for f in _GSM8K_FORMATS if f not in done]
    if shard is not None:
        i, k = shard
        a, b = gsm8k_shard_bounds(len(items), k)[i]
        rest = []
        for f in todo:
            if os.path.exists(part(f, i, k)):  # done before: checked, kept
                d2l._check_config(d2l._read_result(part(f, i, k),
                                                   'json-table'),
                                  want(f, shard=[i, k, a, b]), part(f, i, k))
            else:
                rest.append(f)
        if rest:
            model, tok = model_fn()
            res = score_gsm8k(model, tok, items[a:b], formats=rest, force=0,
                              decoding=_CPT_GSM8K['decoding'])
            os.makedirs(folder, exist_ok=True)
            for f in rest:
                write(part(f, i, k), res[res['format'] == f],
                      want(f, shard=[i, k, a, b]))
        return None
    found = {}
    for f in todo:
        pre = f'gsm8k-{f}-shard'
        found[f] = sorted(x for x in (os.listdir(folder) if os.path.isdir(
            folder) else []) if x.startswith(pre) and x.endswith('.json.gz'))
    for f in [f for f in todo if found[f]]:  # merge a format's shards
        k = int(found[f][0].split('of')[1].split('.')[0])
        names = sorted(os.path.basename(part(f, i, k)) for i in range(k))
        if found[f] != names:
            raise FileNotFoundError(f'{folder}: shard files {found[f]}, '
                                    f'need {names}')
        parts = []
        for i, (a, b) in enumerate(gsm8k_shard_bounds(len(items), k)):
            r = d2l._read_result(part(f, i, k), 'json-table')
            d2l._check_config(r, want(f, shard=[i, k, a, b]), part(f, i, k))
            parts.append(r[r['format'] == f])
        res = pd.concat(parts, ignore_index=True)
        if res['item_id'].tolist() != [it['id'] for it in items]:
            raise ValueError(f"{folder}: the shards' {f} items are not the "
                             'items in order')
        if f == 'chat':
            model, tok = model_fn()
            res = gsm8k_force(model, tok, items, res)
        os.makedirs(folder, exist_ok=True)
        write(path(f), res, want(f))
        for x in found[f]:
            os.remove(os.path.join(folder, x))
        done[f] = res
    rest = [f for f in todo if f not in done]
    if rest:
        model, tok = model_fn()
        res = score_gsm8k(model, tok, items, formats=rest,
                          decoding=_CPT_GSM8K['decoding'])
        os.makedirs(folder, exist_ok=True)
        for f in rest:
            done[f] = res[res['format'] == f].reset_index(drop=True)
            write(path(f), done[f], want(f))
    return pd.concat([done[f] for f in _GSM8K_FORMATS], ignore_index=True)

def _cpt_gsm8k_settings(fmt=None):
    """The GSM8K settings of format fmt ('completion' or 'chat'), which
    every cached file of that format records: the items (n, seed), its
    budget, decoding (None: greedy) and batch size, its scorer version
    (_GSM8K_SCORER) and, for chat, the forced answers' tokens and batch.
    fmt None gives both formats' ({format: settings}), the T2 result's
    configuration."""
    if fmt is None:
        return {f: _cpt_gsm8k_settings(f) for f in _GSM8K_FORMATS}
    s = dict(n=_CPT_GSM8K['n'], seed=_CPT_GSM8K['seed'],
             budget=_CPT_GSM8K['budget'][fmt],
             decoding=_CPT_GSM8K['decoding'].get(fmt),
             batch=_GSM8K_BATCH[fmt], scorer=_GSM8K_SCORER[fmt])
    if fmt == 'chat':
        s.update(force=_CPT_GSM8K['force'], force_batch=_GSM8K_BATCH['force'])
    return d2l._jsonable(s)

def _cpt_gsm8k_all(cfgs, arms=None, base=True, shard=None):
    """GSM8K in both formats for the base and the final weights of every
    arm in arms (default: all of cfgs; T2), one Transformers model whose
    weights are swapped per arm; each model keeps one file per format
    (_cpt_gsm8k_one), whose settings include the batch sizes (batched
    decoding in bf16 is not batch-invariant) and the format's scorer
    version. Processes on separate
    cards fill the same per-model files with arms=() (the base only) and
    arms=[arm], which the merge then reads back; base=False leaves the
    base out (an arm's process then needs no base file: a sampled reply
    depends on its item's seed, not on what ran before); the result keeps
    only the columns of _CPT_COLUMNS['gsm8k'] (no reply text).
    shard=(i, k) scores the i-th of k item shards of every model asked for
    (see _cpt_gsm8k_one) and returns None; a call without shard merges a
    model's complete shards."""
    cfg0 = next(iter(cfgs.values()))
    arms = list(cfgs) if arms is None else list(arms)
    if set(arms) - set(cfgs):
        raise ValueError(f'no configuration for arms {set(arms) - set(cfgs)}')
    items = gsm8k_items(_CPT_GSM8K['n'], _CPT_GSM8K['seed'])
    hf = {}

    def model(path=None):  # loaded once, on first need
        if not hf:
            hf['m'], hf['tok'] = _cpt_hf_qwen(cfg0['base'])
            hf['path'] = None
        if path != hf['path']:
            if path is None:
                raise RuntimeError('the base must be scored before an arm')
            _load_into_hf(hf['m'], path)
            hf['path'] = path
        return hf['m'], hf['tok']
    out = [_cpt_gsm8k_one(
        os.path.join(d2l._job_root(), 'cpt', 't2-base'), dict(
            base=_cpt_base_id(cfg0)), model, items, shard)] if base else []
    for arm in arms:
        cfg = cfgs[arm]
        path = os.path.join(_cpt_job(cfg), 'ckpt',
                            f's{cfg["steps"]}.safetensors')
        out.append(_cpt_gsm8k_one(_cpt_job(cfg), dict(
            weights=_file_id(path)), lambda p=path: model(p), items, shard))
    hf.clear()
    d2l.lm_free()
    if shard is not None:
        return None
    names = (['base'] if base else []) + arms
    return pd.concat([r.assign(arm=a) for r, a in zip(out, names)],
                     ignore_index=True)[_CPT_COLUMNS['gsm8k']]

def gsm8k_tables(gsm):
    """The page's three GSM8K tables from runs.gsm8k, or None when it is
    empty (the T1 stand-in): per model the 8-shot, chat and forced-answer
    accuracies, the share of chat replies cut at the budget, the share
    that never close </think>, and the share of 8-shot replies ending at
    a chat marker; per arm the change against the base in points with the
    95% interval of the paired item bootstrap; and per arm the 8-shot
    change apart on the items where its reply ended at a chat marker
    (leaked, their number) and on the others (_gsm8k_leak_table), so the two
    can be compared."""
    if not len(gsm):
        return None
    gsm = gsm.assign(open=gsm['thinks'] & ~gsm['closed'])
    by = gsm.groupby(['arm', 'format'], sort=False)[[
        'score', 'forced', 'cut', 'open', 'chat_tokens']].mean().unstack(
        'format')
    pct = lambda v, d=1: f'{100 * v:.{d}f}%'
    rates = pd.DataFrame({
        'model': by.index,
        '8-shot': by['score', 'completion'].map(pct),
        'chat': by['score', 'chat'].map(pct),
        'forced': by['forced', 'chat'].map(pct),
        'cut': by['cut', 'chat'].map(lambda v: pct(v, 0)),
        'no </think>': by['open', 'chat'].map(lambda v: pct(v, 0)),
        '8-shot chat tokens': by['chat_tokens', 'completion'].map(
            lambda v: pct(v, 0))})
    rows = []
    for arm in [a for a in by.index if a != 'base']:
        row = dict(arm=arm)
        for name, fmt, key in (('8-shot', 'completion', 'score'),
                               ('chat', 'chat', 'score'),
                               ('forced', 'chat', 'forced')):
            wide = gsm[gsm['format'] == fmt].pivot_table(
                index='item_id', columns='arm', values=key)
            r = d2l.paired_bootstrap(wide[arm], wide['base'])
            row[name] = (f'{100 * r.mean:+.1f} [{100 * r.ci[0]:+.1f}, '
                         f'{100 * r.ci[1]:+.1f}]')
        rows.append(row)
    return rates, pd.DataFrame(rows, columns=['arm', '8-shot', 'chat',
                                              'forced']), _gsm8k_leak_table(gsm)

def _gsm8k_leak_table(gsm, min_items=10):
    """Per arm of gsm (not the base): leaked, the number of items whose
    8-shot reply ended at a chat marker, and the arm's 8-shot change
    against the base in whole points with the paired bootstrap's 95%
    interval on those items and on the others ('–' under min_items)."""
    import warnings
    comp = gsm[gsm['format'] == 'completion']
    wide = comp.pivot_table(index='item_id', columns='arm', values='score')
    pts = lambda v: '0' if round(v) == 0 else f'{round(v):+d}'
    rows = []
    for arm in [a for a in dict.fromkeys(comp['arm']) if a != 'base']:
        mine = comp[comp['arm'] == arm]
        leaked = set(mine.loc[mine['chat_tokens'].astype(bool), 'item_id'])
        pair = wide[[arm, 'base']].dropna()
        row = dict(arm=arm, leaked=len(leaked))
        for name, keep in (('8-shot Δ leaked', pair.index.isin(leaked)),
                           ('8-shot Δ not leaked',
                            ~pair.index.isin(leaked))):
            sub, row[name] = pair[keep], '–'
            if len(sub) >= min_items:
                with warnings.catch_warnings():  # often under 100 items
                    warnings.simplefilter('ignore')
                    r = d2l.paired_bootstrap(sub[arm], sub['base'])
                row[name] = (f'{pts(100 * r.mean)} [{pts(100 * r.ci[0])}, '
                             f'{pts(100 * r.ci[1])}]')
        rows.append(row)
    return pd.DataFrame(rows, columns=['arm', 'leaked', '8-shot Δ leaked',
                                       '8-shot Δ not leaked'])
```

## 实验臂（The Arms）

每个实验臂在 `../data/lm/rerun/ch21/cpt/` 下它自己的作业文件夹里训练，用 `_PretrainRun`（`d2l.pretrain` 的状态、日志和恢复机制）：每 50 步一份完整状态（实验臂完毕后删除），以及 bf16 下的最终权重。这一步是一块 GPU 上的 `pretrain_step`，带 151,936 词元词表的损失分块（2,048 个位置，因此一块的 fp32 logit 保持在 1.2 GB）；调度是线性预热，然后余弦衰减到峰值的 `final_frac`（或者，对平台分支，线性衰减到零）。中期评测（每个集 50 万个词元，只有损失）在第 0 步运行（第一次更新之前的训练模型，重新预热隆起的基线），最初 30 步每三步一次（隆起），然后每 15 步（T2）或 5 步（T1）一次。实验臂 A 还在第 15 步跑套件；在回放实验臂峰值速率下、没有回放的实验臂，在它们已经见过与回放实验臂整次运行所见一样多领域词元的那一步，得到一次完整评测（等词元核算）。合并在完整评测集和套件上评测基座以及每个实验臂的最终权重。

一个作业文件夹只按层级和实验臂命名，因此它记录它是从什么训练出来的：`arm.json`（实验臂开始时写入）和 `DONE` 持有实验臂的配置及其起点的身份（Qwen 的钉扎修订，或带其检查点和平台状态的 T1 预设），从任何其他东西训练出来的文件夹被拒绝而不是复用。一个 T2 实验臂在训练时最多保持三份大约 7 GB 的完整状态，因此它只在数据盘上有 `_CPT_MIN_FREE_GB` 空闲时才开始：它自己的三份状态、一个已经在跑的实验臂的第三份状态，以及一份余量（在 4090 机器上实验臂最多同时跑两个，其数据盘空闲不到 100 GB）。

```{.python .input #continued-pretraining-lib-arms}
%%tab pytorch
#@save
CptRuns = collections.namedtuple(
    'CptRuns', ['table', 'logs', 'base_docs', 'docs', 'equal', 'items',
                'gsm8k', 'label'])

#@save
_CPT_COLUMNS = {
    'table': ['arm', 'peak_lr', 'replay', 'steps', 'domain_tokens',
              'domain_loss', 'general_loss', 'book_loss', 'suite',
              'gsm8k_completion', 'gsm8k_chat', 'gsm8k_forced', 'tok_s',
              'gib'],
    'logs': ['arm', 'step', 'tokens', 'domain_tokens', 'lr', 'loss',
             'grad_norm', 'domain_loss', 'general_loss', 'book_loss'],
    'base_docs': ['set', 'doc_id', 'sum_nll', 'n_tokens'],
    'docs': ['arm', 'set', 'doc_id', 'sum_nll', 'n_tokens'],
    'equal': ['arm', 'step', 'domain_tokens', 'domain_loss',
              'general_loss', 'book_loss'],
    'items': ['arm', 'step', 'task', 'item_id', 'score'],
    'gsm8k': ['arm', 'format', 'item_id', 'score', 'forced', 'cut',
              'thinks', 'closed', 'chat_tokens', 'new_tokens']}

#@save
_CPT_MICRO = {'t1': 16, 't2': 1}  # sequences per micro-batch (D2 probe:
# Qwen3-0.6B with fp32 master weights runs out of 24 GB at 2 x 2,048)

#@save
_CPT_SUITE_STEP = 15  # arm A's early look at the suite

#@save
_CPT_MIN_FREE_GB = {'t1': 10, 't2': 40}  # free disk before an arm starts

#@save
def _arm_slug(arm):
    return {'A′': 'A2', 'A″': 'A3'}.get(arm, arm)

def _cpt_eval_steps(steps, tier, early=30):
    """Interim evaluation steps: every 3 up to `early` (T1 also steps 1
    and 2, where the cold arms' first updates act), then every 15 (T2) or
    5 (T1), and the last."""
    every, first = (15, set()) if tier == 't2' else (5, {1, 2})
    return sorted({s for s in first if s <= steps} | set(range(
        3, min(early, steps) + 1, 3)) | set(range(
            every, steps + 1, every)) | {steps})

def _cpt_configs(arms, base, tokens, seq_len, batch_tokens, warmup,
                 final_frac):
    """One JSON-able configuration per arm (defaults filled in)."""
    tier = 't2' if base.startswith('Qwen/') else 't1'
    steps, B = tokens // batch_tokens, batch_tokens // seq_len
    replay = {a.get('peak_lr'): a['replay'] for a in arms.values()
              if a.get('replay', 0) > 0}
    out = {}
    for name, a in arms.items():
        a = dict(dict(peak_lr=None, replay=0.0, data_seed=0, warmup=warmup,
                      start='final', schedule='cosine'), **a)
        a.setdefault('moments', 'restored' if a['start'] == 'plateau'
                     else 'fresh')
        if a['moments'] not in ('fresh', 'restored') or (
                a['moments'] == 'restored' and a['start'] != 'plateau'):
            raise ValueError(f'arm {name}: moments {a["moments"]!r}; only '
                             "the plateau state has moments to restore")
        r = replay.get(a['peak_lr']) if a['replay'] == 0 else None
        out[name] = dict(
            tier=tier, arm=name, base=base, steps=steps, seq_len=seq_len,
            global_batch=B, micro_batch=_CPT_MICRO[tier],
            final_frac=final_frac, z_loss=0.0 if tier == 't2' else 1e-4,
            equal_step=(round(steps * (1 - r)) if r and a['start'] ==
                        'final' else None),
            suite_step=_CPT_SUITE_STEP if name == 'A' else None, **a)
    return out

def _cpt_lr(step, cfg, peak):
    """The arm's learning rate at step (0-based)."""
    total, warmup = cfg['steps'], cfg['warmup']
    if step < warmup:
        return peak * (step + 1) / warmup
    if cfg['schedule'] == 'linear':  # the plateau branch: decay to zero
        return peak * (total - step) / (total - warmup)
    final = cfg['final_frac'] * peak
    t = (step - warmup) / max(1, total - warmup)
    return final + (peak - final) * 0.5 * (1 + math.cos(math.pi * t))

def _cpt_step(model, optimizer, micro_batches, cfg, n_valid, chunk=2048):
    """pretrain_step on one GPU with the loss chunk of a large vocabulary;
    it clips from the first step, so cfg.clip_from must be None."""
    if cfg.clip_from is not None:
        raise ValueError('_cpt_step clips from the first step; clip_from '
                         f'must be None, not {cfg.clip_from}')
    nll = 0.0
    for mb in micro_batches:
        ctx = d2l.PackCtx(mb['doc_ids'], mb['pos_ids'])
        with torch.autocast(mb['input_ids'].device.type, torch.bfloat16,
                            enabled=cfg.dtype == 'bf16'):
            H, W = model(mb['input_ids'], ctx, return_hidden=True)
            loss, _, part = d2l.chunked_lm_loss_and_nll(
                H, W, mb['labels'], chunk=chunk, z_loss=cfg.z_loss)
        (loss / n_valid).backward()
        nll = nll + part.detach()
    params = [p for g in optimizer.param_groups for p in g['params']]
    norm = torch.nn.utils.clip_grad_norm_(params, cfg.clip or math.inf)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    return dict(loss=nll / n_valid, grad_norm=norm,
                clipped=norm > (cfg.clip or math.inf))

def _arch_of(model, T):
    """The Arch of a PackedGPT at sequence length T."""
    c = model.config()
    return d2l.Arch(c['num_blks'], c['num_hiddens'], c['num_heads'],
                    c['num_kv_heads'], c['head_dim'], c['ffn_hidden'],
                    c['vocab_size'], T, c['rope_theta'], c['qk_norm'],
                    c['tie_embeddings'])

def _cpt_r2_files():
    """(preset, final bf16 checkpoint, plateau state) of the T1 base: the
    reference run's (committed, else its job folder), else the t1 run's."""
    for preset, key, last, plateau in (
            ('r2', 'lm-r2-s6000-v1', 6000, 5100),
            ('t1', 'lm-r2t1-s1526-v1', 1526, 1297)):
        state_key = key.replace(f's{last}', f's{plateau}-state')
        job = os.path.join(d2l._job_root(), f'{preset}-s0')
        with d2l._quiet():
            ckpt = (d2l.download_keyed(key) if key in d2l.DATA_HUB else
                    os.path.join(job, 'ckpt', f's{last}.safetensors'))
            state = (d2l.download_keyed(state_key) if state_key in
                     d2l.DATA_HUB else d2l._state_path(job, plateau))
        if os.path.isdir(state):
            state = next(os.path.join(state, f) for f in sorted(
                os.listdir(state)) if f.endswith('.pt'))
        if os.path.exists(ckpt) and os.path.exists(state):
            return preset, ckpt, state
    raise FileNotFoundError('the T1 arms start from the reference run (or '
                            "the t1 run): neither one's final checkpoint "
                            'and plateau state are available')

def _cpt_base(cfg, dtype=torch.float32, device='cpu'):
    """(model, AdamW state or None, the base run's peak rate, label) of an
    arm's starting point: Qwen3-0.6B-Base, or the reference model's final
    checkpoint (fresh moments) or its plateau state (its weights, with its
    moments restored unless cfg['moments'] is 'fresh')."""
    if cfg['tier'] == 't2':
        with d2l._quiet():
            q = d2l.load_qwen3(cfg['base'], dtype=dtype, device=device)
        return d2l.PackedGPT.adopt(q), None, None, ''
    preset, ckpt, state_path = _cpt_r2_files()
    label = '' if preset == 'r2' else 't1 preset'
    if cfg.get('start') == 'plateau':
        state = torch.load(state_path, map_location='cpu',
                           weights_only=False)
        model = d2l.PackedGPT.from_arch(d2l.Arch(**state['cfg']['arch']))
        model.load_state_dict(state['model'])
        optim = (None if cfg.get('moments', 'restored') == 'fresh'
                 else state['optim'])
        return (model.to(device, dtype), optim, state['cfg']['peak_lr'],
                label)
    model = d2l._load_bf16(ckpt, dtype, device)
    return model, None, d2l.r2_config(preset).peak_lr, label

def _cpt_job(cfg):
    return os.path.join(d2l._job_root(), 'cpt',
                        f'{cfg["tier"]}-{_arm_slug(cfg["arm"])}')

def _file_id(path):
    """sha1 of a file's size and its first and last MiB: quick, and enough
    to tell two trainings of one architecture apart."""
    import hashlib
    size = os.path.getsize(path)
    h = hashlib.sha1(str(size).encode())
    with open(path, 'rb') as f:
        h.update(f.read(2 ** 20))
        f.seek(max(0, size - 2 ** 20))
        h.update(f.read(2 ** 20))
    return h.hexdigest()

def _cpt_base_id(cfg):
    """What an arm starts from: Qwen's pinned revision, or the T1 preset
    and the identity of its final checkpoint or plateau state."""
    if cfg['tier'] == 't2':
        return [cfg['base'], d2l.HF_REVISIONS[cfg['base']]]
    preset, ckpt, state = _cpt_r2_files()
    return [preset, _file_id(state if cfg.get('start') == 'plateau'
                             else ckpt)]

def _cpt_identity(cfg):
    """The record of an arm in its job folder: configuration, base and
    data (_cpt_data_id), so a folder trained on another corpus is
    refused."""
    return dict(config=d2l._jsonable(cfg), base=_cpt_base_id(cfg),
                data=_cpt_data_id(cfg['tier']))

def _cpt_check_job(job, ident, name='DONE'):
    """Whether job holds file name; raise if that file records another
    arm (configuration or starting point) than ident."""
    path = os.path.join(job, name)
    if not os.path.exists(path):
        return False
    with open(path) as f:
        stored = json.load(f)
    d = d2l._config_diff(ident, {k: stored.get(k) for k in ident})
    if d:
        raise ValueError(f'{job} holds another arm ({d[0]}: {d[2]!r}, this '
                         f'arm has {d[1]!r}); move the folder away to '
                         'retrain it')
    return True

def _cpt_check_disk(cfg):
    """Refuse to start an arm with less than _CPT_MIN_FREE_GB free."""
    path = os.path.abspath(d2l._job_root())
    while not os.path.exists(path):
        path = os.path.dirname(path)
    free = shutil.disk_usage(path).free / 2 ** 30
    need = _CPT_MIN_FREE_GB[cfg['tier']]
    if free < need:
        raise OSError(f'{free:.0f} GiB free under {path}; a {cfg["tier"]} '
                      f'arm starts with at least {need} GiB')

def _cpt_train(model, mix, sets, cfg, job, optim_state=None, peak=None,
               tokenizer=None, suite=None, stop=None):
    """Train one arm (resumable in job; at most `stop` steps): the log
    rows, with the interim losses on the evaluation grid (unless
    cfg['evaluate'] is False); arm A's suite at its suite step and the
    equal-token per-document losses go to files in job."""
    dev = next(model.parameters()).device
    T = cfg['seq_len']
    pc = d2l.PretrainConfig(
        f'cpt-{_arm_slug(cfg["arm"])}', _arch_of(model, T), cfg['steps'],
        cfg['global_batch'], cfg['micro_batch'], peak, cfg['warmup'], 0,
        z_loss=cfg['z_loss'], compile=dev.type == 'cuda', probe_every=0,
        stats_every=0, val_every=0, ckpt_steps=(cfg['steps'],),
        state_every=50, seed=cfg['data_seed'], out_dir=job)
    run = d2l._PretrainRun(model, mix, pc, None, 'auto')
    if run.start == 0 and optim_state is not None:  # the plateau's moments
        run.optimizer.load_state_dict(optim_state)
    grid = (set(_cpt_eval_steps(cfg['steps'], cfg['tier']))
            if cfg.get('evaluate', True) else set())
    step0 = os.path.join(job, 'step0.json')
    if grid and run.start == 0:  # the arm's own start: the bump's baseline
        losses = _set_losses(_cpt_docs(run.raw, sets, T, _CPT_EVAL_TOKENS))
        with open(step0 + '.tmp', 'w') as f:
            json.dump(losses, f)
        os.replace(step0 + '.tmp', step0)
    for seg in run.segments():
        for step in range(seg.start, min(seg.total, stop or seg.total)):
            lr = _cpt_lr(step, cfg, peak)
            for group in run.optimizer.param_groups:
                group['lr'] = lr
            t0 = time.perf_counter()
            batch, micro, n_valid = run.batch(step)
            t1 = time.perf_counter()
            out = _cpt_step(run.model, run.optimizer, micro, pc, n_valid)
            done = step + 1
            row = dict(step=done, tokens=done * run.step_tokens, lr=lr,
                       domain_tokens=_mix_tokens(mix, done, (0,)), **out)
            if done in grid:
                row.update(_set_losses(_cpt_docs(run.raw, sets, T,
                                                 _CPT_EVAL_TOKENS)))
            if done == cfg.get('equal_step'):
                d2l._write_result(os.path.join(job, 'equal.json.gz'),
                                  'json-table', _cpt_docs(
                                      run.raw, sets, T, _CPT_FULL_TOKENS),
                                  dict(config=None, label=''))
            if done == cfg.get('suite_step'):
                d2l._write_result(os.path.join(job, 'suite.json.gz'),
                                  'json-table', _suite_items(
                                      suite, run.raw, tokenizer),
                                  dict(config=None, label=''))
            run.record(seg, row, batch, None, t1 - t0, t0)
            if run.stopped(row):
                raise FloatingPointError(f'{job}: non-finite loss at '
                                         f'step {done}')
    return run.finish()

def _cpt_mix(shards, cfg):
    """The arm's MixStream: reasoning-trace and replay windows in the
    shares (1 - r, r), the data seed for streams and mixture (the book is
    never trained). An arm sees each window at most once: a stream that
    the arm's cfg['steps'] would wrap is refused."""
    T, B, seed, r = (cfg['seq_len'], cfg['global_batch'], cfg['data_seed'],
                     cfg['replay'])
    keys = ('traces', 'replay')
    streams = [d2l.PackedStream(shards[k], T, B, seed=seed) for k in keys]
    mix = d2l.mix_streams(streams, (1 - r, r), B, seed=seed)
    for key, s, n in zip(keys, streams, mix.cursors(cfg['steps'])):
        if n > s.n_seq:
            raise ValueError(f'{key}: {cfg["steps"]} steps take {n} windows '
                             f'of {T} tokens, the stream has {s.n_seq}; an '
                             'arm sees its data once')
    return mix

def _cpt_suite_n(tier):
    return None if tier == 't2' else 2000  # T1: 2,000 items per task

def _cpt_arm_run(cfg):
    """Train one arm (or read its finished job folder): {log, equal,
    suite, peak_lr, gib, tok_s, label}."""
    job, ident = _cpt_job(cfg), _cpt_identity(cfg)
    done = os.path.join(job, 'DONE')
    if not _cpt_check_job(job, ident):
        _cpt_check_job(job, ident, 'arm.json')  # resume only the same arm
        _cpt_check_disk(cfg)
        os.makedirs(job, exist_ok=True)
        with open(os.path.join(job, 'arm.json'), 'w') as f:
            json.dump(ident, f)
        dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        torch._dynamo.reset()  # one process trains several arms: compile
        model, optim, old_peak, label = _cpt_base(cfg, device=dev)  # anew
        model.train()
        peak = cfg['peak_lr'] if cfg['peak_lr'] is not None else old_peak
        shards = cpt_data(cfg['tier']).shards
        tok = suite = None
        if cfg['suite_step']:
            tok, suite = _cpt_tokenizer(cfg['tier']), _cpt_suite(
                d2l.CPT_TASKS, n_max=_cpt_suite_n(cfg['tier']))
        if dev.type == 'cuda':
            torch.cuda.reset_peak_memory_stats(dev)
        with d2l._quiet():
            _cpt_train(model, _cpt_mix(shards, cfg), shards, cfg, job,
                       optim, peak, tok, suite)
        gib = (torch.cuda.max_memory_allocated(dev) / 2 ** 30
               if dev.type == 'cuda' else float('nan'))
        with open(done, 'w') as f:
            json.dump(dict(ident, peak_lr=peak, gib=gib, label=label), f)
        shutil.rmtree(os.path.join(job, 'state'), ignore_errors=True)
        del model
        d2l.lm_free()
    with open(done) as f:
        info = json.load(f)
    log = d2l._read_job_logs(job)
    step0 = os.path.join(job, 'step0.json')
    if os.path.exists(step0):  # the evaluation before the first update
        with open(step0) as f:
            log = pd.concat([pd.DataFrame([dict(
                step=0, tokens=0, domain_tokens=0, **json.load(f))]), log],
                            ignore_index=True)
    read = lambda name: (d2l._read_result(os.path.join(job, name),
                                          'json-table')
                         if os.path.exists(os.path.join(job, name))
                         else pd.DataFrame())
    steady = log.loc[log['step'] > 20, 'tok_s']
    return dict(log=log, equal=read('equal.json.gz'),
                suite=read('suite.json.gz'), peak_lr=info['peak_lr'],
                gib=info['gib'], tok_s=float(steady.median()),
                label=info['label'])

def _part(p):
    """A part as a dict, whether computed or read back from its file."""
    return p._asdict() if hasattr(p, '_asdict') else dict(p)

def _cpt_merge(parts, cfgs):
    """CptRuns from the arms' parts {arm: part}: the base and each arm's
    final weights on the full evaluation sets and the suite, and at T2 on
    GSM8K in two formats."""
    cfg0 = next(iter(cfgs.values()))
    tier, T = cfg0['tier'], cfg0['seq_len']
    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    shards, tok = cpt_data(tier).shards, _cpt_tokenizer(tier)
    suite = _cpt_suite(d2l.CPT_TASKS, n_max=_cpt_suite_n(tier))
    torch._dynamo.reset()
    base, _, _, label = _cpt_base(dict(cfg0, start='final'),
                                  torch.bfloat16, dev)
    base_docs = _cpt_docs(base, shards, T, _CPT_FULL_TOKENS)
    interim = _set_losses(_cpt_docs(base, shards, T, _CPT_EVAL_TOKENS))
    logs = [pd.DataFrame([dict(arm='base', step=0, tokens=0,
                               domain_tokens=0, **interim)])]
    items = [_suite_items(suite, base, tok).assign(arm='base', step=0)]
    del base
    d2l.lm_free()
    rows = [dict(arm='base', steps=0, domain_tokens=0,
                 **_set_losses(base_docs))]
    docs, equal = [], []
    for arm, cfg in cfgs.items():
        p = _part(parts[arm])
        if not _cpt_check_job(_cpt_job(cfg), _cpt_identity(cfg)):
            raise FileNotFoundError(f'{_cpt_job(cfg)}: arm {arm} not done')
        path = os.path.join(_cpt_job(cfg), 'ckpt',
                            f's{cfg["steps"]}.safetensors')
        model = d2l._load_bf16(path, device=dev)
        d = _cpt_docs(model, shards, T, _CPT_FULL_TOKENS)
        docs.append(d.assign(arm=arm))
        items.append(_suite_items(suite, model, tok).assign(
            arm=arm, step=cfg['steps']))
        del model
        d2l.lm_free()
        log = p['log']
        rows.append(dict(arm=arm, peak_lr=p['peak_lr'], replay=cfg['replay'],
                         steps=cfg['steps'], domain_tokens=int(
                             log['domain_tokens'].iloc[-1]),
                         tok_s=p['tok_s'], gib=p['gib'], **_set_losses(d)))
        logs.append(log.assign(arm=arm))
        if len(p['equal']):
            s = cfg['equal_step']
            equal.append(dict(arm=arm, step=s, domain_tokens=int(log.loc[
                log['step'] == s, 'domain_tokens'].iloc[0]),
                **_set_losses(p['equal'])))
        if len(p['suite']):
            items.append(p['suite'].assign(arm=arm, step=cfg['suite_step']))
    items = pd.concat(items, ignore_index=True)
    final = items[items['step'].isin([0, cfg0['steps']])]
    table = pd.DataFrame(rows)
    table['suite'] = table['arm'].map(suite_mean(final, by=('arm',)))
    C = _CPT_COLUMNS
    gsm = (_cpt_gsm8k_all(cfgs) if tier == 't2'
           else pd.DataFrame(columns=C['gsm8k']))
    for col, fmt, key in (('gsm8k_completion', 'completion', 'score'),
                          ('gsm8k_chat', 'chat', 'score'),
                          ('gsm8k_forced', 'chat', 'forced')):
        acc = gsm[gsm['format'] == fmt].groupby('arm')[key].mean()
        table[col] = table['arm'].map(acc)
    return CptRuns(table.reindex(columns=C['table']),
                   pd.concat(logs, ignore_index=True).reindex(
                       columns=C['logs']),
                   base_docs, pd.concat(docs, ignore_index=True)[C['docs']],
                   pd.DataFrame(equal, columns=C['equal']),
                   items[C['items']], gsm, label)

def _cpt_config(arms, base, tokens, seq_len, batch_tokens, warmup=10,
                final_frac=0.1):
    """The configuration stored with a cpt_arms result (data included;
    T2 also the GSM8K settings, which only T2 scores)."""
    tier = 't2' if base.startswith('Qwen/') else 't1'
    out = dict(arms=arms, base=base, tokens=tokens, seq_len=seq_len,
               batch_tokens=batch_tokens, warmup=warmup,
               final_frac=final_frac, data=_cpt_data_id(tier))
    return dict(out, gsm8k=_cpt_gsm8k_settings()) if tier == 't2' else out

def cpt_arms(arms, base, tokens, seq_len, batch_tokens, warmup=10,
             final_frac=0.1):
    """Continue base on reasoning traces with a replay share of
    FineWeb-Edu (the book is evaluated, never trained), one run per arm,
    and evaluate it: CptRuns(table, logs, base_docs, docs, equal, items,
    gsm8k, label). arms = {name: dict(peak_lr, replay, data_seed[, warmup,
    start, schedule, moments])}; peak_lr None is the base run's own peak;
    start 'plateau' starts from the reference run's plateau state instead
    of its final checkpoint, with its AdamW moments restored unless
    moments is 'fresh'; schedule 'cosine' (to final_frac of the peak) or
    'linear' (to zero). base 'Qwen/Qwen3-0.6B-Base' (T2: one regeneration
    per arm, cpt-qwen-A, -B, -C, -A2, merged with GSM8K by cpt-qwen-evals)
    or 'r2' (T1: the regeneration cpt-t1). Otherwise the committed result,
    whose stored configuration, data included, must match; while the Qwen
    arms are pending, the T1 arms under a printed label."""
    config = _cpt_config(arms, base, tokens, seq_len, batch_tokens,
                         warmup, final_frac)
    data = config['data']
    cfgs = _cpt_configs(arms, base, tokens, seq_len, batch_tokens, warmup,
                        final_frac)
    if not base.startswith('Qwen/'):
        res = d2l._pretrain_result('cpt-t1', lambda: _cpt_merge(
            {a: _cpt_arm_run(c) for a, c in cfgs.items()}, cfgs), config)
    else:
        missing = set(arms) - set(_CPT_QWEN_NAMES)
        if missing:
            raise ValueError(f'no regeneration name for arms {missing}')
        parts = {_CPT_QWEN_NAMES[a]: (lambda c=c: _cpt_arm_run(c),
                                      dict(c, data=data))
                 for a, c in cfgs.items()}
        names = {_CPT_QWEN_NAMES[a]: a for a in cfgs}
        res = d2l._pretrain_merged(
            'cpt-qwen-evals', parts, lambda r: _cpt_merge(
                {names[k]: v for k, v in r.items()}, cfgs), config,
            fallback=('cpt-t1', _cpt_config(**_cpt_t1_call())))
    return d2l._show_label(d2l._as_tuple(CptRuns, res, _CPT_COLUMNS))

def cpt_probe(micro_batches=(1, 2), steps=15, warmup=3):
    """The D2 probe of a T2 arm (arm A's configuration) on one GPU, per
    micro-batch size: peak GiB reserved, median seconds per step after
    compilation, tokens/s and the projected hours of a 305-step arm (no
    evaluations), as a DataFrame."""
    import tempfile
    rows = []
    dev = torch.device('cuda')
    for m in micro_batches:
        cfg = dict(_cpt_configs(**_cpt_qwen_call())['A'], micro_batch=m,
                   evaluate=False, equal_step=None, suite_step=None)
        torch._dynamo.reset()
        model = _cpt_base(cfg, device=dev)[0].train()
        shards = _cpt_qwen_shards()
        torch.cuda.reset_peak_memory_stats(dev)
        os.makedirs(d2l._job_root(), exist_ok=True)
        try:
            with tempfile.TemporaryDirectory(dir=d2l._job_root()) as job, \
                    d2l._quiet():
                log = _cpt_train(model, _cpt_mix(shards, cfg), shards, cfg,
                                 job, peak=cfg['peak_lr'],
                                 stop=steps + warmup)
            t = float(log['step_s'].iloc[warmup:].median())
        except torch.OutOfMemoryError:
            t = math.nan  # the row says so: gib is the card's limit
        B, T = cfg['global_batch'], cfg['seq_len']
        rows.append(dict(micro_batch=m, gib=torch.cuda.max_memory_reserved(
            dev) / 2 ** 30, step_s=t, tok_s=B * T / t,
                         arm_hours=cfg['steps'] * t / 3600))
        del model
        torch._dynamo.reset()
        d2l.lm_free()
    return pd.DataFrame(rows)
```

## 图与前沿测试（Plots and the Frontier Test）

```{.python .input #continued-pretraining-lib-plots}
%%tab pytorch
#@save
def plot_cpt_curves(runs, thin=('A′', 'A″')):
    """Held-out trace, general and held-out book loss against tokens, one
    panel each, per arm (the arms in `thin` as thin lines), with the base's
    loss as a dashed line."""
    fig, axes = d2l.plt.subplots(1, 3, figsize=(8, 2.6))
    logs = runs.logs.dropna(subset=['domain_loss'])
    base = logs[logs['arm'] == 'base']
    arms = [a for a in dict.fromkeys(logs['arm']) if a != 'base']
    for ax, s in zip(axes, ('domain', 'general', 'book')):
        for i, arm in enumerate(arms):
            g = logs[logs['arm'] == arm]
            ax.plot(g['tokens'] / 1e6, g[f'{s}_loss'], color=f'C{i}',
                    lw=0.8 if arm in thin else 1.6, label=arm)
        if len(base):
            ax.axhline(base[f'{s}_loss'].iloc[0], color='black', ls='--',
                       lw=1)
        ax.set_xlabel('tokens (millions)')
        ax.set_title(dict(domain='held-out traces', general='FineWeb-Edu',
                          book='held-out book')[s], fontsize=10)
    axes[0].set_ylabel('nats per token')
    if axes[0].get_legend_handles_labels()[0]:  # none while pending
        axes[0].legend(fontsize=8)
    fig.tight_layout()

#@save
Estimate = collections.namedtuple('Estimate', ['value', 'lo', 'hi', 'note',
                                               'ref'], defaults=('',))

#@save
def _estimate(x, note='', ref=''):
    """Estimate from replicates whose last entry is the point estimate."""
    if note:
        return Estimate(math.nan, math.nan, math.nan, note, ref)
    lo, hi = np.percentile(x[:-1], [2.5, 97.5])
    return Estimate(float(x[-1]), float(lo), float(hi), '', ref)

def frontier_excess(fg, arm='B', chord=('C', 'A')):
    """arm's domain gain minus the no-replay reference at arm's
    forgetting, in nats per token: an Estimate (value, lo, hi, note, ref)
    with the 95% interval from the document resamples of forgetting_gain
    (fg.attrs['draws']); ref names the reference. chord = (low, high) are
    two no-replay arms, low forgetting less. A no-replay frontier through
    the base (no gain, no forgetting) is concave, so between low's and
    high's forgetting the chord from low to high lies on or under it, and
    below low's forgetting so does the segment from the base to low: arm
    is measured against the chord, or against the segment if it forgets
    less than low (point estimates decide). Above high's forgetting
    nothing measured bounds the frontier, and at no forgetting (arm's
    point estimate <= 0) the segment's extension bounds it from above, not
    below: there the note says there is no verdict. A note also when an arm is missing, high does not forget more
    than low, or the reference's span of forgetting is not resolved from
    0 (its replicates would divide by about 0)."""
    low, high = chord
    draws = fg.attrs.get('draws', {})
    if not {arm, low, high} <= set(draws):
        missing = sorted({arm, low, high} - set(draws))
        return _estimate(None, f'needs arm {", ".join(missing)}: not in '
                         'this result')
    g, f = (lambda a: draws[a]['gain']), (lambda a: draws[a]['forget'])
    resolved = lambda x: np.percentile(x[:-1], 2.5) > 0
    if f(high)[-1] <= f(low)[-1]:
        return _estimate(None, f'{high} forgets no more than {low}: no '
                         'chord')
    if f(arm)[-1] <= 0:  # the segment's extension bounds from above there
        return _estimate(None, f'{arm} does not forget (outside the '
                         'measured no-replay range): no verdict')
    if f(arm)[-1] > f(high)[-1]:
        return _estimate(None, f"{arm}'s forgetting is outside the measured "
                         f"no-replay range (above {high}'s): no verdict")
    if f(arm)[-1] >= f(low)[-1]:
        span = f(high) - f(low)
        if not resolved(span):
            return _estimate(None, f'{high} minus {low} forgetting is not '
                             'resolved from 0: the chord is undefined')
        ref = g(low) + (g(high) - g(low)) * (f(arm) - f(low)) / span
        return _estimate(g(arm) - ref, ref=f'{low} → {high} chord')
    if not resolved(f(low)):
        return _estimate(None, f"{low}'s forgetting is not resolved from 0: "
                         'the segment is undefined')
    return _estimate(g(arm) - g(low) * f(arm) / f(low),
                     ref=f'base → {low} segment')

def replay_fractions(fg, arm='B', of='A'):
    """arm's domain gain and forgetting as fractions of arm `of`'s: two
    Estimates (kept, forgot) from the same document resamples (a paired
    ratio), or with a note when an arm is missing."""
    draws = fg.attrs.get('draws', {})
    if not {arm, of} <= set(draws):
        missing = sorted({arm, of} - set(draws))
        note = f'{arm} against {of}: needs arm {", ".join(missing)}'
        return _estimate(None, note), _estimate(None, note)
    return tuple(_estimate(draws[arm][k] / draws[of][k])
                 for k in ('gain', 'forget'))

def plot_tradeoff(fg, chord=('C', 'A')):
    """Domain gain against forgetting with 95% intervals per arm, the base
    at the origin, and the no-replay lower bound through the chord's arms
    (the segment from the base to the low arm, then the chord to the high
    arm), as a dashed line when both arms are there."""
    fig, ax = d2l.plt.subplots(figsize=(4.2, 3.2))
    ax.plot([0], [0], 'ks')
    ax.annotate('base', (0, 0), xytext=(6, -10), textcoords='offset points',
                fontsize=9)
    for i, r in enumerate(fg.itertuples()):
        ax.errorbar(r.forget, r.gain, xerr=[[r.forget - r.forget_lo],
                                            [r.forget_hi - r.forget]],
                    yerr=[[r.gain - r.gain_lo], [r.gain_hi - r.gain]],
                    fmt='o', color=f'C{i}', capsize=2, label=r.arm)
    ends = fg.set_index('arm').reindex(list(chord))
    if ends[['gain', 'forget']].notna().all().all():
        ax.plot([0, *ends['forget']], [0, *ends['gain']], color='black',
                ls='--', lw=1)
    ax.axhline(0, color='black', lw=0.6)
    ax.axvline(0, color='black', lw=0.6)
    ax.set_xlabel('forgetting (nats/token)')
    ax.set_ylabel('trace gain (nats/token)')
    if ax.get_legend_handles_labels()[0]:  # none while pending
        ax.legend(fontsize=8)
    fig.tight_layout()

def early_gaps(runs, pairs, seeds, within=40):
    """General-loss gaps over steps 1 to `within` (nats per token), at
    the evaluation steps the arms share: per pair (a, b) the largest
    a - b and its step; for `seeds` (one configuration, other data orders)
    the largest difference between any two of them and its step, the
    yardstick. Defined whether or not an arm has a transient (claims 8b
    and 8c, F21 review finding 3: rewarm_bump is NaN for a loss still
    rising at the window's end). A DataFrame comparison / gap / step; a
    comparison with an arm missing is left out."""
    logs = runs.logs.dropna(subset=['general_loss'])
    logs = logs[(logs['step'] > 0) & (logs['step'] <= within)]
    loss = logs.pivot_table(index='step', columns='arm',
                            values='general_loss')
    rows = []
    for a, b in pairs:
        d = (loss[a] - loss[b]).dropna() if {a, b} <= set(loss) else ()
        if len(d):
            rows.append(dict(comparison=f'{a} − {b}', gap=d.max(),
                             step=int(d.idxmax())))
    L = loss[[a for a in seeds if a in loss]].dropna()
    if L.shape[1] >= 2 and len(L):
        spread = L.max(axis=1) - L.min(axis=1)
        rows.append(dict(comparison=f"between {seeds[0]}'s seeds",
                         gap=spread.max(), step=int(spread.idxmax())))
    return pd.DataFrame(rows, columns=['comparison', 'gap', 'step'])
```

## SmolLM3 的轨迹（The SmolLM3 Trajectory）

`HuggingFaceTB/SmolLM3-3B-checkpoints` 的六个基座模型检查点（三个预训练阶段的末尾、两个长上下文阶段，以及中期训练（mid-training）检查点），每一个用四件仪器来读。词元计数：步数乘以阶段配置的全局批量（`smollm3-configs`：192 个副本，每个 3 条 4,096 个词元的序列，每步 2,359,296 个词元；长上下文阶段各在 20,000 步上保持每步 2,359,296 个词元）；中期训练加上博客的 1,400 亿个词元。

- **完形填空套件**（六个任务，MMLU 在一个带种子的 2,000 题子集上）：`lm-smollm3-trajectory-v1` 的按题目得分被复制，它们是在同样的钉扎、用同样的套件打的（版本 2 两者都不改）；没有那份产物时，或一旦某个钉扎与版本 1 所打分的不同（`_SMOLLM3_V1_PINS`），或其 MMLU 子集不是 `_SMOLLM3_CLOZE` 的，套件就重新打分。
- **无前缀词元的每字节比特**，在 500 篇 FineWeb-Edu 验证文档、500 篇 peS2o 验证文档、每一个留出的书章节，以及 500 段留出的推理轨迹对话上（`traces (seen)`：OpenThoughts3-1.2M，SmolLM3 的推理阶段在其上训练，用 `chatml` 渲染，每段一个前 2,048 个词元的窗口）。SmolLM3 用文档掩码、没有 BOS 来训练，因此一篇文档从位置 0 开始，其第一个词元没有上下文，不计分（以及直到其字符末尾的任何后续词元），它所拼出的字节也不计分（`_scored_doc`）。版本 1 则在每篇文档前放 `<|begin_of_text|>`，基座检查点从未在那个位置见过它：它使中期训练的第一个词元平均花费 26.5 奈特（nat），并把它的书上数字抬高大约 5%（S/investigate/smollm3/report.md，第 3 节）。长文档以 2,048 个词元的窗口读取，每次前进 1,024，每个目标只打一次分（`bits_per_byte` 的窗口）。
- **校准**，来自同样的前向传播：每篇文档在 softmax 温度 `_SMOLLM3_TEMPS` 下的损失（logit 除以 T）、T = 1 分布的熵，以及作为其 top-1 词元的目标个数（`_logit_stats`）。
- **两种格式下的 GSM8K**（`score_gsm8k`）：Qwen 实验臂的 500 道题和两种格式（8-shot 补全，预算 256；一轮带思考的 ChatML 用户轮，预算 4,096，答案在 `</think>` 之后，一条被截断的回复或一个从未关闭的思考块算作没有答案），带实验臂的解码（聊天回复在温度 0.6、top-p 0.95、top-k 20 下抽样，每题从其自己的种子抽一条；8-shot 格式贪心；作者裁定 2026-12-09，在发现 Qwen 实验臂的贪心聊天回复会循环之后）以及强制答案读出。
  提示对全部六个检查点相同：中期训练分词器的聊天模板是普通 ChatML，也就是 `gsm8k_chat_prompt`，而基座检查点不带任何模板。
  `<|end_of_text|>` 结束一次补全（`Q:` 和聊天标记也如此，与实验臂一样）。聊天回复一次跑 32 条：
  SmolLM3-3B 的键值缓存是 36 层 × 4 头 × 128 × 2 × 2 B =
  每个位置 72 KiB，在 32 条 4,096 + 300 个位置的回复下大约 10 GiB，旁边还有 5.8 GiB 的权重（用
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 启动，F21 审查）。

两个分词器服务全部六个检查点，因此每一个检查点都对同样的词元 id 打分：每字节比特和完形填空套件用 LC 64K 的（它把 `<code>` 读作文本，基座检查点见过这种写法），生成用中期训练的（它解码中期训练自己的 `<code>` 词元）。六个分支的分词器有同样的词表以及同样的 ChatML 和思考词元；中期训练把两个保留 id 变成 `<code>` 和
`</code>`。

每个检查点一次重新生成（`smollm3-0` 到 `-5`，在一块 4090 上各大约 85 分钟：最多分配 16 GiB，大约预留 21 GiB），六个都存在时合并。每一个把它的每字节比特行和它的 GSM8K 回复（连同其文本，以便可以阅读并重新打分）保存在
`../data/lm/rerun/ch21/smollm3/<checkpoint>/`，因此被打断的作业可以恢复；合并后的产物不含文本。每字节比特缓存和每一部分都记录打分版本（`_BPB_SCORER`）以及所读文本的身份（`_bpb_texts_id`：每个领域的篇数及其 NFC 形式的 SHA-1），因此其他文本或其他规则的缓存或部分被拒绝，合并对照它所读的文本检查每一部分。
表的 `forced` 列是带强制答案的聊天准确率，`cut` 是在预算处停下的聊天回复份额；一条被截断的回复在 `chat` 里得 0，因此 `chat / (1 - cut)` 是未被截断回复的准确率。对前 100 道 GSM8K 题的一道门决定有条件的梯级（S/fix/gates/smollm3_gate.py，计划 F26）。更难的 MATH-500 梯级在 LC 64K 或中期训练于 ChatML 下得分高于 85%、或二者相差不到 5 个百分点时运行。在贪心聊天回复上它没有触发（84% 和 63%；提交 `d78128bd6` 去掉了它的代码）；在第 4 次运行的抽样回复上（作者裁定 2026-12-09）它触发（LC 64K 73%，中期训练 70%），因此 `smollm3-math-2`、`-4` 和 `-5`，同一次合并的部分，为阶段 3、LC 64K 和中期训练在两种格式下给 MATH-500 的数值子集（`math500_items`，376 道题）打分：4-shot Minerva 提示，贪心，1,024 个新词元，在 `Problem:`、文档结束或一个聊天标记处停止；聊天轮按 GSM8K 的方式抽样（种子来自 `_math500_seed`，它们自己的命名空间），8,192 个新词元，一次 16 条回复（16 × 8,492 个位置、每个 72 KiB，大约 9 GiB 的缓存）；强制答案贪心，从由 `}$` 关闭的框里读取。一条预测在作为分数比较之前丢掉 `\$`、`\%`、一个度数符号或一个末尾的 `\text{}` 单位（`math_prediction_value`；参考保持严格）。每个检查点的回复在设定和 `_MATH_SCORER` 之下缓存（`math500.json.gz`），由 `answer_table` 按检查点报告，并由 `answer_deltas` 作为配对变化 S3 → LC64K 和 LC64K → mid 报告。
`smollm3-symbolic`，同一次合并的一部分，一旦其名字进入 `PRETRAIN_RERUN_NAMES`（带有像 `smollm3-0` 那样的 `PRETRAIN_JOBS` 和 `_RERUN_ARTIFACT` 条目），只在完整 GSM8K 显示中期训练相对 LC 64K 的聊天增益、其区间排除 0 时运行；它为 LC 64K 和中期训练给 GSM-Symbolic 打分（`gsm_symbolic_items`；第 18 章的 `gsm-symbolic-test`，CC BY-NC-ND 4.0：运行时读取，产物里不保留文本），由 `symbolic_check` 读取（中期训练相对 LC 64K 的两项聊天增益，带配对区间）。
`cloze_task_deltas` 给出页面只作为细线显示的按任务完形填空变化。`smollm3_gsm8k` 是页面的现场检查：两个检查点在 500 道题的前 n 道上，两种格式，没有强制答案，已提交的解码和批量大小。页面取 n = 32，每个检查点和每种格式一个批量，恰好是已提交运行的第一个批量：bf16 下的解码依赖于哪些回复共享一个批量，无论抽样（每题的种子固定其随机数，不固定其 logit）还是贪心（在中期训练的修复轮里用贪心解码测量：批量 32 的前 32 道题给出已提交的回复，32 条里 32 条；批量 25 的前 25 道题改变了每一条回复以及 25 个聊天得分里的 7 个，从 16 道正确变成 11 道），并且一个聊天批量大约跑 5 分钟，因为中期训练的回复跑到 4,096 个词元的预算，因此每个检查点两个批量会使正常运行超过 15 分钟。

```{.python .input #continued-pretraining-lib-smollm3}
%%tab pytorch
#@save
SmolTrajectory = collections.namedtuple(
    'SmolTrajectory', ['table', 'bpb', 'items', 'docs', 'answers', 'label'])

#@save
SMOLLM3_TASKS = ('hellaswag', 'arc_easy', 'arc_challenge', 'piqa',
                 'winogrande', 'mmlu')

#@save
_SMOLLM3 = {  # name: (row label, tokens seen in billions)
    'stage1': ('stage 1 end', 3_440_000 * 2_359_296 / 1e9),
    'stage2': ('stage 2 end', 4_200_000 * 2_359_296 / 1e9),
    'stage3': ('stage 3 end', 4_720_000 * 2_359_296 / 1e9),
    'lc32k': ('LC 32K', 4_740_000 * 2_359_296 / 1e9),
    'lc64k': ('LC 64K', 4_760_000 * 2_359_296 / 1e9),
    'mid': ('mid-training', 4_760_000 * 2_359_296 / 1e9 + 140)}

#@save
_SMOLLM3_DOMAINS = ('web', 'science', 'book', 'traces')

#@save
_SMOLLM3_TEMPS = (0.8, 1.0, 1.25, 1.5, 2.0)  # the calibration grid

#@save
_SMOLLM3_CTX = 2048  # window of the bits per byte; a trace's one window

#@save
_SMOLLM3_ANSWERS = {  # task: its items and what score_gsm8k is given
    # decoding: the Qwen arms' (chat sampled with a seed per item, 8-shot
    # greedy; author ruling 2026-12-09)
    'gsm8k': dict(n=500, seed=0, budget=dict(completion=256, chat=4096),
                  force=32, batch=dict(completion=32, chat=32, force=8),
                  decoding=_CPT_GSM8K['decoding'],
                  ids='e5e6d8e76651b2a68b27a087609cf599f911f941'),
    'gsm-symbolic': dict(instances=5, budget=dict(completion=256,
                                                  chat=4096),
                         force=32, batch=dict(completion=32, chat=32,
                                              force=8),
                         decoding=_CPT_GSM8K['decoding']),
    'math500': dict(budget=dict(completion=1024, chat=8192), force=32,
                    batch=dict(completion=16, chat=16, force=8),
                    decoding=_CPT_GSM8K['decoding'],
                    sample_seed='crc32(math500:{id})',  # _math500_seed
                    source='6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be',
                    shots='e502abc0c18a67c2025882abd60918552e37fd51',
                    ids='6f7c68ad46438322803ded5d83d43a21082926e7')}

#@save
_SMOLLM3_RUNGS = {  # conditional regeneration: (task, checkpoints)
    'smollm3-math-2': ('math500', ('stage3',)),
    'smollm3-math-4': ('math500', ('lc64k',)),
    'smollm3-math-5': ('math500', ('mid',)),
    'smollm3-symbolic': ('gsm-symbolic', ('lc64k', 'mid'))}

#@save
_MATH_SCORER = dict(  # per format: raise when math_value or its rules change
    completion=4,  # 3: stops at the chat marks (run 4), as GSM8K's;
    # 4: lenient answer forms (math_prediction_value, _math_box)
    chat=3)  # math_chat_answer, the box, forcing; 3: lenient answer forms

#@save
_BPB_SCORER = 1  # raise when _scored_doc, _doc_stats or _logit_stats change

#@save
_SMOLLM3_CLOZE = dict(tasks=list(SMOLLM3_TASKS), n_task=dict(mmlu=2000),
                      subset_seed=0)  # the cloze suite (_cpt_suite's seed)

#@save
_SMOLLM3_V1_PINS = {  # the revisions lm-smollm3-trajectory-v1 scored
    'stage1': 'd07a5a83dd011f3f084e9d2f1b47f51e524ca8d4',
    'stage2': 'eebe6fccea5aa05cf48b0e630d10eeee97f92fc5',
    'stage3': '20e7817e636d6b1f63cffbee0f384721b1f4bb67',
    'lc32k': '24cc7e71eb21218315ef02c257b192cdd263b302',
    'lc64k': 'd4d10f417b85b7e385c163118183748bd67a34f6',
    'mid': '0485ec16b618f88f6dbb27b23dbdecca1d6a1cdd'}

#@save
_MINERVA_DEMOS = [  # the 4-shot MATH prompt after Lewkowycz et al. (2022)
    ('Find the domain of the expression  $\\frac{\\sqrt{x-2}}'
     '{\\sqrt{5-x}}$.',
     'The expressions inside each square root must be non-negative. '
     'Therefore, $x-2 \\ge 0$, so $x\\ge2$, and $5 - x \\ge 0$, so '
     '$x \\le 5$. Also, the denominator cannot be equal to zero, so '
     '$5-x>0$, which gives $x<5$. Therefore, the domain of the expression '
     'is $\\boxed{[2,5)}$.\nFinal Answer: The final answer is $[2,5)$. I '
     'hope it is correct.'),
    ('If $\\det \\mathbf{A} = 2$ and $\\det \\mathbf{B} = 12,$ then find '
     '$\\det (\\mathbf{A} \\mathbf{B}).$',
     'We have that $\\det (\\mathbf{A} \\mathbf{B}) = (\\det \\mathbf{A})'
     '(\\det \\mathbf{B}) = (2)(12) = \\boxed{24}.$\nFinal Answer: The '
     'final answer is $24$. I hope it is correct.'),
    ('Terrell usually lifts two 20-pound weights 12 times. If he uses two '
     '15-pound weights instead, how many times must Terrell lift them in '
     'order to lift the same total weight?',
     'If Terrell lifts two 20-pound weights 12 times, he lifts a total of '
     '$2\\cdot 12\\cdot20=480$ pounds of weight.  If he lifts two 15-pound '
     'weights instead for $n$ times, he will lift a total of '
     '$2\\cdot15\\cdot n=30n$ pounds of weight.  Equating this to 480 '
     'pounds, we can solve for $n$:\n\\begin{align*}\n30n&=480\\\\\n'
     '\\Rightarrow\\qquad n&=480/30=\\boxed{16}\n\\end{align*}\nFinal '
     'Answer: The final answer is $16$. I hope it is correct.'),
    ('If the system of equations\n\n\\begin{align*}\n6x-4y&=a,\\\\\n'
     '6y-9x &=b.\n\\end{align*}has a solution $(x, y)$ where $x$ and $y$ '
     'are both nonzero, find $\\frac{a}{b},$ assuming $b$ is nonzero.',
     'If we multiply the first equation by $-\\frac{3}{2}$, we obtain\n\n'
     '$$6y-9x=-\\frac{3}{2}a.$$Since we also know that $6y-9x=b$, we have'
     '\n\n$$-\\frac{3}{2}a=b\\Rightarrow\\frac{a}{b}=\\boxed{-\\frac{2}'
     '{3}}.$$\nFinal Answer: The final answer is $-\\frac{2}{3}$. I hope '
     'it is correct.')]

#@save
def _smollm3_call():
    return dict(names=('stage1', 'stage2', 'stage3', 'lc32k', 'lc64k',
                       'mid'))

def _bpb_texts(n=500):
    """{domain: texts}: the first n FineWeb-Edu validation documents, the
    first n of peS2o's validation file 0, every held-out book section,
    and the held-out reasoning-trace conversations rendered with chatml
    (traces)."""
    import gzip
    from huggingface_hub import hf_hub_download
    root = d2l.reference_shards('val').root
    with gzip.open(os.path.join(root, 'val.jsonl.gz'), 'rt') as f:
        web = [json.loads(line)['text'] for _, line in zip(range(n), f)]
    _, repo, rev, _ = d2l.PRETRAIN_SOURCES['pes2o']
    with d2l._quiet():
        path = hf_hub_download(repo, 'data/v2/validation-00000-of-00002.'
                               'json.gz', repo_type='dataset', revision=rev)
    with gzip.open(path, 'rt') as f:
        science = [json.loads(line)['text'] for _, line in zip(range(n), f)]
    traces = [chatml(m) for m in trace_conversations()['messages']]
    return dict(web=web, science=science,
                book=[t for _, t in book_split()[1]], traces=traces)

def _smollm3_tokenizer(name):
    """The pinned tokenizer of checkpoint name ('lc64k' or 'mid'), with
    the config's clean_up_tokenization_spaces=True turned off (a BPE
    tokenizer ignores it, and warns on every decode that does not say so)."""
    import transformers
    _, repo, rev, _ = d2l.PRETRAIN_SOURCES[f'smollm3-{name}']
    with d2l._quiet():
        return transformers.AutoTokenizer.from_pretrained(
            repo, revision=rev, clean_up_tokenization_spaces=False)

def _smollm3_load(name):
    """Checkpoint name in bf16 on the GPU, quietly (no progress bars)."""
    from transformers.utils import logging as hf_logging
    _, repo, rev, _ = d2l.PRETRAIN_SOURCES[f'smollm3-{name}']
    bars = hf_logging.is_progress_bar_enabled()
    hf_logging.disable_progress_bar()  # a notebook shows them as widgets
    try:
        with d2l._quiet():
            model, _ = d2l.load_hf(repo, revision=rev)
    finally:
        if bars:
            hf_logging.enable_progress_bar()
    return model

def _scored_doc(tokenizer, text, limit=None):
    """(ids, first, n_bytes) of a document read with no prefix token: its
    token ids (no special tokens added; at most the first `limit`, fewer
    when the limit falls inside a character), how many of them go
    unscored at the start (the first token, which has no context, and the
    next ones up to the end of the character it starts, as
    _lm_unscored_head), and the UTF-8 bytes of the text the scored tokens
    spell."""
    dec = lambda x: tokenizer.decode(x, clean_up_tokenization_spaces=False)
    ids = tokenizer(text, add_special_tokens=False)['input_ids']
    spelled = text
    if limit is not None and len(ids) > limit:
        ids = ids[:limit]
        while ids and not text.startswith(dec(ids)):  # a cut character
            ids = ids[:-1]
        spelled = dec(ids)
    first = 1
    while first < len(ids):
        head = dec(ids[:first])
        if text.startswith(head) or '\ufffd' not in head:
            break
        first += 1
    head = dec(ids[:first]) if ids else ''
    return ids, first, len(spelled.encode('utf-8')) - len(
        head.encode('utf-8'))

def _logit_stats(z, y, temps=_SMOLLM3_TEMPS):
    """Per position of fp32 logits z (n, V) with targets y (n,): the NLL of
    y at each temperature in temps (the logits divided by T before the
    softmax), the entropy of the T = 1 distribution, and 1 where y is its
    top-1 token: an (n, len(temps) + 2) tensor."""
    logp = F.log_softmax(z, -1)
    nll = [F.cross_entropy(z / t, y, reduction='none') for t in temps]
    return torch.stack(nll + [-(logp.exp() * logp).sum(-1),
                              (z.argmax(-1) == y).float()], 1)

@torch.no_grad()
def _doc_stats(model, docs, ctx_len=_SMOLLM3_CTX, stride=None,
               batch_size=4, temps=_SMOLLM3_TEMPS):
    """Per document (ids, first) of docs, summed over its scored targets
    ids[first:]: the NLL at each temperature, the entropy and the top-1
    count of _logit_stats, and the number of targets, as an array (n_docs,
    len(temps) + 3). A Transformers model with a plain linear output layer
    reads windows of ctx_len tokens advancing by stride (default
    ctx_len // 2), every target scored once, as bits_per_byte does with no
    boundary token; the scored positions are projected in fp32, 1,024 at
    a time."""
    stride = ctx_len // 2 if stride is None else stride
    windows = []
    for d, (seq, first) in enumerate(docs):
        seq, done = list(seq), first - 1  # targets seq[first:done + 1] done
        while done < len(seq) - 1:
            end = min(max(ctx_len, done + 1) if done == first - 1
                      else done + stride, len(seq) - 1)
            start = max(end - ctx_len, 0)
            windows.append((d, seq[start:end], seq[done + 1:end + 1]))
            done = end
    head = d2l._label_output_layer(model)
    if head is None:
        raise ValueError('needs a Transformers model with a linear head')
    W = head.weight.float()
    bias = None if head.bias is None else head.bias.float()
    dev = next(model.parameters()).device
    decoder = d2l._lm_unwrap(model).get_decoder()
    out = np.zeros((len(docs), len(temps) + 3))
    for s in range(0, len(windows), batch_size):
        w = windows[s:s + batch_size]
        T = max(len(x) for _, x, _ in w)
        X = torch.tensor([x + [0] * (T - len(x)) for _, x, _ in w],
                         device=dev)
        mask = (torch.arange(T, device=dev) < torch.tensor(
            [len(x) for _, x, _ in w], device=dev)[:, None]).long()
        H = decoder(input_ids=X, attention_mask=mask,
                    use_cache=False).last_hidden_state
        H = torch.cat([H[k, len(x) - len(ys):len(x)]
                       for k, (_, x, ys) in enumerate(w)])
        y = torch.tensor([t for _, _, ys in w for t in ys], device=dev)
        stats = torch.cat([_logit_stats(F.linear(
            H[i:i + 1024].float(), W, bias), y[i:i + 1024], temps)
            for i in range(0, len(y), 1024)]).cpu().numpy()
        doc = np.concatenate([[d] * len(ys) for d, _, ys in w])
        np.add.at(out, doc, np.concatenate(
            [stats, np.ones((len(doc), 1))], 1))
    return out

def _stat_columns(temps=_SMOLLM3_TEMPS):
    return [f'nll_t{t:g}' for t in temps] + ['entropy', 'top1', 'tokens']

def _smollm3_docs(model, tokenizer, texts):
    """Per document of texts {domain: texts} (each in NFC form): domain,
    doc, bytes, the sums of _doc_stats and bpb (the T = 1 NLL in bits per
    scored byte); a trace is its first _SMOLLM3_CTX tokens."""
    import unicodedata
    rows, docs = [], []
    for dom, ts in texts.items():
        for i, t in enumerate(ts):
            ids, first, n_bytes = _scored_doc(
                tokenizer, unicodedata.normalize('NFC', t),
                _SMOLLM3_CTX if dom == 'traces' else None)
            if len(ids) > first:
                rows.append(dict(domain=dom, doc=i, bytes=n_bytes))
                docs.append((ids, first))
    out = pd.DataFrame(rows).join(pd.DataFrame(_doc_stats(model, docs),
                                               columns=_stat_columns()))
    out['tokens'] = out['tokens'].astype(np.int64)
    out['bpb'] = out['nll_t1'] / (math.log(2) * out['bytes'])
    return out

def math_value(s):
    """An answer that is a number, as a canonical string ('-5', '2/3',
    '5/4' for 1.25): an integer, a decimal or a simple fraction (a/b,
    \\frac{a}{b}, \\dfrac, \\tfrac, \\frac34; a sign before any of them),
    after removing $ signs, LaTeX spacing (\\!, \\,, \\;) and thousands
    separators (1,000 or 1{,}000); None for anything else (a unit, a
    variable, a list, a root, pi)."""
    from fractions import Fraction
    if s is None:
        return None
    t = str(s).strip()
    for junk in ('$', '\\!', '\\,', '\\;', '{,}'):
        t = t.replace(junk, '' if junk != '{,}' else ',')
    t = t.replace(' ', '').replace('\u2212', '-')
    m = (re.fullmatch(r'(-?)\\[dt]?frac\{(-?\d+)\}\{(-?\d+)\}', t)
         or re.fullmatch(r'(-?)\\[dt]?frac(\d)(\d)', t)
         or re.fullmatch(r'(-?)(\d+)/(\d+)', t))
    if m:
        if int(m.group(3)) == 0:
            return None
        v = Fraction(int(m.group(2)), int(m.group(3)))
        v = -v if m.group(1) else v
    elif re.fullmatch(r'-?(\d{1,3}(,\d{3})+|\d+)(\.\d+)?|-?\.\d+', t):
        v = Fraction(t.replace(',', ''))
    else:
        return None
    return str(v.numerator) if v.denominator == 1 else \
        f'{v.numerator}/{v.denominator}'

def math_prediction_value(s):
    """math_value of a model's answer after removing what may follow or
    precede a number in it: \\$ and \\%, a degree sign (^\\circ), a
    trailing unit in \\text{}, \\mbox{} or \\mathrm{}, also squared or
    cubed ('5\\text{ cm}' and '5 \\text{cm}^2' are 5), a word unit after
    the closing $ ('$5$ cm'), a trailing period, one variable and '='
    before the value ('x = 5') and a leading '+'. A mixed number, a list or
    a second '=' stays None. References stay strict (math500_items keeps
    only bare numbers)."""
    if s is None:
        return None
    t = str(s).strip()
    m = re.fullmatch(r'\$([^$]*)\$\s*[A-Za-z][A-Za-z ]*\.?', t)
    t = m.group(1) if m else t  # '$5$ cm': the math before a word unit
    for junk in ('\\$', '\\%', '%', '^\\circ', '^{\\circ}', '\\circ'):
        t = t.replace(junk, '')
    t = re.sub(r'(?<=[\d}.])\s*\\(?:text|textrm|mbox|mathrm)\s*\{[^{}]*\}'
               r'(?:\^\{?[23]\}?)?\s*\$?\s*$', '', t.strip())
    t = t.strip().rstrip('.').strip()
    t = re.sub(r'^[A-Za-z]\s*=\s*', '', t)  # one variable: 'x = 5'
    t = re.sub(r'^\+\s*(?=[\d.\\])', '', t)
    return math_value(t)

def _math_box(text):
    """The content of the last \\boxed{} of text ('\\boxed {5}' too), or
    None."""
    return d2l.extract_answer(re.sub(r'\\boxed\s+\{', r'\\boxed{', text),
                              'boxed')

def math_completion_answer(text):
    """The answer of a Minerva-format completion: the math_prediction_value
    of what follows its last 'final answer is' (up to '. I hope' or the
    line's end), else of its last \\boxed{}."""
    m = list(re.finditer(r'final answer is\s*(.*?)(?:\.\s*I hope|\n|$)',
                         text, re.I))
    v = math_prediction_value(m[-1].group(1).strip().rstrip('.')) \
        if m else None
    return v if v is not None else math_prediction_value(_math_box(text))

def math_chat_answer(text, finish_reason):
    """The answer of a chat reply to a MATH problem, or None: none for a
    reply cut at the budget or with a think block never closed (as
    gsm8k_chat_answer); else, after the last </think>, the
    math_prediction_value of the last \\boxed{}, else
    math_completion_answer's."""
    opened, closed = _think_state(text)
    if finish_reason == 'length' or (opened and not closed):
        return None
    tail = text.split('</think>')[-1]
    v = math_prediction_value(_math_box(tail))
    return v if v is not None else math_completion_answer(tail)

def _minerva_shots():
    """The 4-shot Minerva prefix of every MATH-500 completion prompt."""
    return ''.join(f'Problem:\n{q}\n\nSolution: {a}\n\n'
                   for q, a in _MINERVA_DEMOS)

def math500_items():
    """The MATH-500 problems whose reference answer is a number
    (math_value is not None), as gsm8k_items: dicts with id (the unique
    id), question, reference (canonical) and the 4-shot Minerva prompt
    ('Problem:' / 'Solution:')."""
    from huggingface_hub import hf_hub_download
    _, repo, rev, _ = d2l.PRETRAIN_SOURCES['math500']
    with d2l._quiet():
        path = hf_hub_download(repo, d2l.PRETRAIN_SOURCE_FILES['math500'][0],
                               repo_type='dataset', revision=rev)
    with open(path, encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    shots = _minerva_shots()
    return [dict(id=r['unique_id'], question=r['problem'],
                 reference=math_value(r['answer']),
                 prompt=f'{shots}Problem:\n{r["problem"]}\n\nSolution:')
            for r in rows if math_value(r['answer']) is not None]

def gsm_symbolic_items(instances=5):
    """GSM-Symbolic (apple/GSM-Symbolic, chapter 18's gsm-symbolic-test,
    CC BY-NC-ND 4.0: read at run time, never stored): instances 0 to
    instances - 1 of each of its 100 templates, as gsm8k_items (id
    'template-instance', question, reference, the 8-shot prompt of
    gsm8k_cot)."""
    with d2l._quiet():
        path = d2l.download_keyed('gsm-symbolic-test')
    with open(path, encoding='utf-8') as f:
        rows = sorted((json.loads(line) for line in f),
                      key=lambda r: (r['id'], r['instance']))
    return [dict(id=f'{r["id"]}-{r["instance"]}', question=r['question'],
                 reference=d2l.extract_answer(r['answer'], 'gsm8k',
                                              strict=True),
                 prompt=d2l.fewshot_prompt(d2l.GSM8K_COT_DEMOS,
                                           r['question'], 'qa'))
            for r in rows if r['instance'] < instances]

def _ids_sha1(items):
    """SHA-1 of the items' ids in order."""
    return hashlib.sha1('\n'.join(it['id'] for it in items).encode()
                        ).hexdigest()

def _smollm3_items(task):
    """The items of a reasoning task of _SMOLLM3_ANSWERS. GSM8K's and
    MATH-500's are checked against the SHA-1 of the ids in order that the
    settings record (in every cached and merged identity), MATH-500's
    also against the source revision and the SHA-1 of the Minerva shots,
    so that a changed subset, order, source or prompt is refused, not
    scored or paired with the committed replies of other items."""
    cfg = _SMOLLM3_ANSWERS[task]
    if task == 'gsm-symbolic':
        return gsm_symbolic_items(cfg['instances'])
    if task == 'math500':  # the source pin and the Minerva shots as well
        got = dict(source=d2l.PRETRAIN_SOURCES['math500'][2],
                   shots=hashlib.sha1(_minerva_shots().encode()).hexdigest())
        for k, v in got.items():
            if v != cfg[k]:
                raise ValueError(f'the MATH-500 {k} changed ({v}, the '
                                 f"settings record {cfg[k]}): regenerate "
                                 'the SmolLM3 MATH-500 answers')
        items = math500_items()
    else:
        items = gsm8k_items(cfg['n'], cfg['seed'])
    if _ids_sha1(items) != cfg['ids']:
        name = 'MATH-500' if task == 'math500' else 'GSM8K'
        raise ValueError(f'the {name} items changed (ids SHA-1 '
                         f'{_ids_sha1(items)}, the settings record '
                         f"{cfg['ids']}): regenerate the SmolLM3 answers")
    return items

def _smollm3_cached(name, what, ident, compute):
    """compute(), kept in ../data/lm/rerun/ch21/smollm3/<name>/<what>
    .json.gz under ident (read back when ident matches; a file of another
    setting is refused), so an interrupted regeneration resumes."""
    path = os.path.join(d2l._job_root(), 'smollm3', name,
                        f'{what}.json.gz')
    if os.path.exists(path):
        res = d2l._read_result(path, 'json-table')
        d2l._check_config(res, ident, path)
        return res
    res = compute()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    d2l._write_result(path, 'json-table', res, dict(config=ident, label=''))
    return res

def _smollm3_settings(task):
    """The settings a cached or merged answer file of task records
    (decoding and both formats' scorer versions included)."""
    scorer = _MATH_SCORER if task == 'math500' else _GSM8K_SCORER
    return d2l._jsonable(dict(_SMOLLM3_ANSWERS[task], scorer=scorer,
                              tokenizer=d2l.PRETRAIN_SOURCES[
                                  'smollm3-mid'][2]))

def _smollm3_answers(model, name, task, tokenizer):
    """score_gsm8k of checkpoint name on task (its settings in
    _SMOLLM3_ANSWERS), cached per checkpoint, with task and checkpoint
    columns. The replies (score_gsm8k with force=0) are cached first
    (<task>-replies.json.gz, removed once the forced file is written), so
    a failure in the forced pass (gsm8k_force) keeps hours of replies and
    a resumed run forces them without generating them again."""
    cfg = _SMOLLM3_ANSWERS[task]
    ident = dict(pin=d2l.PRETRAIN_SOURCES[f'smollm3-{name}'][2],
                 settings=_smollm3_settings(task))
    kind, end = ('math' if task == 'math500' else 'gsm8k'), '<|end_of_text|>'
    held = {}

    def items():
        if 'i' not in held:
            held['i'] = _smollm3_items(task)
        return held['i']

    def answers():
        raw = _smollm3_cached(name, f'{task}-replies', dict(
            ident, forced=False), lambda: score_gsm8k(
                model(), tokenizer, items(), budget=cfg['budget'],
                batch_size=cfg['batch'], force=0, decoding=cfg['decoding'],
                end_token=end, kind=kind))
        raw = raw.astype({c: object for c in ('forced_pred', 'forced_text')
                          if c in raw})  # read back: NaN columns
        return gsm8k_force(model(), tokenizer, items(), raw, cfg['force'],
                           cfg['batch']['force'], None, end, kind)
    res = _smollm3_cached(name, task, ident, answers)
    replies = os.path.join(d2l._job_root(), 'smollm3', name,
                           f'{task}-replies.json.gz')
    if os.path.exists(replies):
        os.remove(replies)
    return res.assign(task=task, checkpoint=_SMOLLM3[name][0])

def _smollm3_cloze(name):
    """Checkpoint name's per-item cloze scores from
    lm-smollm3-trajectory-v1, or None (score the suite afresh) when that
    artifact is not registered, when the checkpoint's pin is no longer the
    one version 1 scored (_SMOLLM3_V1_PINS), when the suite's tasks are
    not _SMOLLM3_CLOZE's, or when a subset task does not have
    _SMOLLM3_CLOZE's item count (MMLU's seeded 2,000)."""
    key = 'lm-smollm3-trajectory-v1'
    if key not in d2l.DATA_HUB or d2l.PRETRAIN_SOURCES[
            f'smollm3-{name}'][2] != _SMOLLM3_V1_PINS[name]:
        return None
    with d2l._quiet():
        items = d2l._read_result(d2l.download_keyed(key), 'json-table').items
    got = items[items['checkpoint'] == _SMOLLM3[name][0]]
    counts = got['task'].value_counts()
    if set(got['task']) != set(_SMOLLM3_CLOZE['tasks']) or any(
            counts.get(t, 0) != n
            for t, n in _SMOLLM3_CLOZE['n_task'].items()):
        return None
    return got[['task', 'item_id', 'score', 'checkpoint']].reset_index(
        drop=True)

def _bpb_texts_id(texts):
    """{domain: {n, sha1}} of texts {domain: texts}: their number and the
    SHA-1 of their NFC forms, so that a cached or merged reading of other
    texts is refused."""
    import unicodedata
    out = {}
    for dom, ts in texts.items():
        h = hashlib.sha1()
        for t in ts:
            h.update(unicodedata.normalize('NFC', t).encode('utf-8'))
            h.update(b'\0')
        out[dom] = dict(n=len(ts), sha1=h.hexdigest())
    return out

def _smollm3_point(name, texts):
    """One checkpoint (regeneration smollm3-k): per-item cloze scores,
    per-document bits per byte and calibration sums (docs), GSM8K in both
    formats with the replies' text (answers), its context length and the
    identity of the texts read (_bpb_texts_id)."""
    tok, chat_tok = _smollm3_tokenizer('lc64k'), _smollm3_tokenizer('mid')
    held = {}

    def model():  # loaded on first need: cached parts need no weights
        if 'm' not in held:
            held['m'] = _smollm3_load(name)
        return held['m']
    pin = d2l.PRETRAIN_SOURCES[f'smollm3-{name}'][2]
    items = _smollm3_cloze(name)
    if items is None:  # no committed scores to copy: score the suite
        suite = _cpt_suite(_SMOLLM3_CLOZE['tasks'],
                           n_task=_SMOLLM3_CLOZE['n_task'], name='smollm3',
                           batch_size=8)
        with d2l._quiet():
            res = suite.run(model(), tok)
        items = res.per_item[['task', 'item_id', 'score']].assign(
            checkpoint=_SMOLLM3[name][0])
    text_id = _bpb_texts_id(texts)
    docs = _smollm3_cached(name, 'docs', dict(
        pin=pin, ctx=_SMOLLM3_CTX, temps=_SMOLLM3_TEMPS, scorer=_BPB_SCORER,
        tokenizer=d2l.PRETRAIN_SOURCES['smollm3-lc64k'][2], texts=text_id),
        lambda: _smollm3_docs(model(), tok, texts)).assign(
            checkpoint=_SMOLLM3[name][0])
    answers = _smollm3_answers(model, name, 'gsm8k', chat_tok)
    import transformers
    _, repo, rev, _ = d2l.PRETRAIN_SOURCES[f'smollm3-{name}']
    with d2l._quiet():
        ctx = transformers.AutoConfig.from_pretrained(
            repo, revision=rev).max_position_embeddings
    held.clear()
    d2l.lm_free()
    return dict(items=items, docs=docs, answers=answers, ctx=int(ctx),
                texts=text_id)

def _smollm3_rung(task, names):
    """A conditional rung: task of _SMOLLM3_ANSWERS ('math500' or
    'gsm-symbolic') for checkpoints names, in both formats."""
    chat_tok, out = _smollm3_tokenizer('mid'), []
    for name in names:
        held = {}

        def model(name=name):  # loaded on first need
            if 'm' not in held:
                held['m'] = _smollm3_load(name)
            return held['m']
        out.append(_smollm3_answers(model, name, task, chat_tok))
        held.clear()
        d2l.lm_free()
    return dict(answers=pd.concat(out, ignore_index=True))

def _smollm3_answer_columns():
    return ['checkpoint', 'task'] + _CPT_COLUMNS['gsm8k'][1:]

def _smollm3_merge(results, names, texts=None):
    """SmolTrajectory from {part: result} of smollm3_trajectory (no reply
    text): table per checkpoint (tokens seen, context length, cloze mean,
    GSM8K 8-shot and chat accuracy, chat accuracy with forced answers,
    the share of chat replies cut at the budget, bits per byte per
    domain), bpb per domain, the per-item cloze
    scores, per-document rows and every answer row. The parts must have
    read the same texts (their _bpb_texts_id), and those must be texts
    when it is given (the texts a regeneration reads now)."""
    order = list(_smollm3_call()['names'])
    pts = {n: _part(results[f'smollm3-{order.index(n)}']) for n in names}
    ids = {n: pts[n]['texts'] for n in names if pts[n].get('texts')}
    want = texts if texts is not None else next(iter(ids.values()), None)
    for n, got in ids.items():
        d = d2l._config_diff(d2l._jsonable(want), d2l._jsonable(got))
        if d:
            raise ValueError(f'part smollm3-{order.index(n)} read other '
                             f'texts: {d[0]} {d[2]!r} != {d[1]!r}')
    label = [_SMOLLM3[n][0] for n in names]
    items = pd.concat([pts[n]['items'] for n in names], ignore_index=True)
    answers = pd.concat([pts[n]['answers'] for n in names] + [
        _part(r)['answers'] for p, r in results.items()
        if p in _SMOLLM3_RUNGS], ignore_index=True)[_smollm3_answer_columns()]
    docs = pd.concat([pts[n]['docs'] for n in names], ignore_index=True)
    g = docs.assign(bits=docs['bpb'] * docs['bytes']).groupby(
        ['checkpoint', 'domain'], sort=False)[['bits', 'bytes']].sum()
    bpb = (g['bits'] / g['bytes']).unstack('domain').reindex(
        index=label, columns=list(_SMOLLM3_DOMAINS)).rename_axis(
        'checkpoint').reset_index().rename_axis(columns=None)
    gsm = answers[answers['task'] == 'gsm8k'].groupby(
        ['checkpoint', 'format'])[['score', 'forced', 'cut']].mean().unstack(
        'format')
    acc = lambda col, fmt: gsm[col, fmt].reindex(label).to_numpy() if (
        col, fmt) in gsm else np.full(len(label), np.nan)
    table = pd.DataFrame({
        'checkpoint': label,
        'tokens': [f'{_SMOLLM3[n][1] / 1e3:.1f}T' for n in names],
        'ctx': [f'{pts[n]["ctx"] // 1024}K' for n in names],
        'cloze': suite_mean(items, by=('checkpoint',)).reindex(
            label).to_numpy(),
        '8-shot': acc('score', 'completion'), 'chat': acc('score', 'chat'),
        'forced': acc('forced', 'chat'), 'cut': acc('cut', 'chat')})
    table = table.merge(bpb, on='checkpoint', how='left')
    return SmolTrajectory(table, bpb, items, docs, answers, '')

def smollm3_trajectory(names):
    """SmolLM3-3B's checkpoints `names` (of 'stage1', 'stage2', 'stage3',
    'lc32k', 'lc64k', 'mid'): SmolTrajectory(table, bpb, items, docs,
    answers, label). table: checkpoint, tokens seen, context length, cloze
    mean, GSM8K accuracy in the 8-shot and chat formats, chat accuracy
    with forced answers (a cut reply's answer forced, as score_gsm8k's
    forced), the share of chat replies cut at the budget (a cut reply
    scores 0 in chat, so chat / (1 - cut) is the accuracy of the replies
    not cut) and bits per byte (no prefix token) on
    web, science, book and traces (seen); bpb: those four columns; items:
    per-item cloze scores; docs: per document its bytes, scored tokens,
    summed NLL at each temperature of _SMOLLM3_TEMPS, entropy and top-1
    count; answers: per item and format GSM8K (and the conditional rungs'
    MATH-500 or GSM-Symbolic) scores. The committed full-set result
    (regenerations smollm3-0 to smollm3-5, one checkpoint each, and the
    rungs ruled in: smollm3-math-2, -4 and -5)."""
    names = list(names)
    order = list(_smollm3_call()['names'])
    held = {}

    def texts():  # read once per process, and only by a regeneration
        if 't' not in held:
            held['t'] = _bpb_texts()
        return held['t']
    bpb = dict(ctx=_SMOLLM3_CTX, temps=_SMOLLM3_TEMPS, scorer=_BPB_SCORER)
    parts = {f'smollm3-{order.index(k)}': (
        lambda k=k: _smollm3_point(k, texts()), dict(
            name=k, pin=d2l.PRETRAIN_SOURCES[f'smollm3-{k}'][2], **bpb,
            cloze=_SMOLLM3_CLOZE, gsm8k=_smollm3_settings('gsm8k')))
        for k in names}
    for rung, (task, ckpts) in _SMOLLM3_RUNGS.items():
        if rung in d2l.PRETRAIN_RERUN_NAMES:  # ruled in by the gate (F26)
            parts[rung] = (lambda task=task, ckpts=ckpts: _smollm3_rung(
                task, ckpts), dict(task=task, checkpoints=list(ckpts),
                                   pins={c: d2l.PRETRAIN_SOURCES[
                                       f'smollm3-{c}'][2] for c in ckpts},
                                   settings=_smollm3_settings(task)))
    config = dict(names=names, **bpb, cloze=_SMOLLM3_CLOZE,
                  gsm8k=_smollm3_settings('gsm8k'),
                  rungs={r: _smollm3_settings(_SMOLLM3_RUNGS[r][0])
                         for r in parts if r in _SMOLLM3_RUNGS})
    res = d2l._pretrain_merged(None, parts, lambda r: _smollm3_merge(
        r, names, _bpb_texts_id(texts())), config)
    cols = ['checkpoint', *_SMOLLM3_DOMAINS]
    return d2l._show_label(d2l._as_tuple(SmolTrajectory, res, dict(
        table=['checkpoint', 'tokens', 'ctx', 'cloze', '8-shot', 'chat',
               'forced', 'cut', *_SMOLLM3_DOMAINS],
        bpb=cols, items=['task', 'item_id', 'score', 'checkpoint'],
        docs=['domain', 'doc', 'bytes', *_stat_columns(), 'bpb',
              'checkpoint'],
        answers=_smollm3_answer_columns())))

def smollm3_gsm8k(names, n=32):
    """GSM8K scored live for SmolLM3 checkpoints names on the first n of
    the 500 committed items, in both formats, with the committed settings
    (decoding: chat sampled with each item's seed, 8-shot greedy; budgets
    and batch sizes; no forced answers), one checkpoint loaded at a time:
    a DataFrame checkpoint, format, item_id, score, cut and the other
    flags of score_gsm8k (no text). A chat reply's random numbers depend
    on its item alone (_gsm8k_seed), but its logits in bf16 depend on
    which replies share a batch, and over thousands of tokens one flipped
    near-tie changes the rest of the reply, so n = 32, the committed
    batch, gives the committed replies of the first batch on the same GPU
    type (measured with greedy decoding on an RTX 4090: 32 of 32 equal;
    25 items in a batch of 25 changed every reply and 7 of the 25 chat
    scores, 16 correct to 11). The items are _smollm3_items('gsm8k'),
    checked against the ids the committed result was scored on."""
    cfg = _SMOLLM3_ANSWERS['gsm8k']
    items = _smollm3_items('gsm8k')[:n]
    tok, out = _smollm3_tokenizer('mid'), []
    for name in names:
        model = _smollm3_load(name)
        res = score_gsm8k(model, tok, items, budget=cfg['budget'],
                          batch_size=cfg['batch'], force=0,
                          decoding=cfg['decoding'],
                          end_token='<|end_of_text|>')
        out.append(res.drop(columns=_GSM8K_TEXT).assign(
            checkpoint=_SMOLLM3[name][0]))
        del model
        d2l.lm_free()
    res = pd.concat(out, ignore_index=True)
    return res[['checkpoint'] + [c for c in res.columns if c != 'checkpoint']]

def _paired_points(wide, a, b, n_boot, seed):
    """Mean and 95% interval of b - a in points over the rows of wide
    where both are present (paired items)."""
    import warnings
    keep = wide[[a, b]].notna().all(axis=1)
    if not keep.any():
        return math.nan, math.nan, math.nan
    with warnings.catch_warnings():  # a smoke run has under 100 items
        warnings.simplefilter('ignore')
        r = d2l.paired_bootstrap(wide[b][keep], wide[a][keep], n_boot,
                                 seed=seed)
    return 100 * r.mean, 100 * r.ci[0], 100 * r.ci[1]

#@save
_SMOLLM3_SHORT = {'stage 1 end': 'S1', 'stage 2 end': 'S2',
                  'stage 3 end': 'S3', 'LC 32K': 'LC32K', 'LC 64K': 'LC64K',
                  'mid-training': 'mid'}

#@save
def _transition(a, b):
    return f'{_SMOLLM3_SHORT.get(a, a)} → {_SMOLLM3_SHORT.get(b, b)}'

def _answer_wide(traj, task, fmt, value='score'):
    """Column value (score or forced) of task in format fmt: items x
    checkpoints."""
    a = traj.answers[(traj.answers['task'] == task)
                     & (traj.answers['format'] == fmt)]
    return a.pivot_table(index='item_id', columns='checkpoint',
                         values=value)

def answer_table(traj, task):
    """Per checkpoint of traj that has task's answers (in the table's
    order): n (items), 8-shot and chat accuracy, chat accuracy with forced
    answers, and cut, the share of chat replies stopped at the budget (the
    trajectory table's columns for GSM8K)."""
    a = traj.answers[traj.answers['task'] == task]
    cols = ['checkpoint', 'n', '8-shot', 'chat', 'forced', 'cut']
    if not len(a):
        return pd.DataFrame(columns=cols)
    g = a.groupby(['checkpoint', 'format'])[['score', 'forced', 'cut']
                                            ].mean().unstack('format')
    label = [c for c in traj.table['checkpoint'] if c in g.index]
    get = lambda col, fmt: g[col, fmt].reindex(label).to_numpy() if (
        col, fmt) in g else np.full(len(label), np.nan)
    n = a.groupby('checkpoint')['item_id'].nunique().reindex(label)
    return pd.DataFrame({'checkpoint': label, 'n': n.to_numpy(),
                         '8-shot': get('score', 'completion'),
                         'chat': get('score', 'chat'),
                         'forced': get('forced', 'chat'),
                         'cut': get('cut', 'chat')}, columns=cols)

def answer_deltas(traj, task, pairs=None, n_boot=2000, seed=0):
    """Paired changes (points, items paired, 95% bootstrap interval) of
    task's 8-shot and chat accuracy and its chat accuracy with forced
    answers between checkpoint pairs (a, b), by default each checkpoint
    holding task against the next one that does (for the MATH-500 rung:
    S3 → LC64K, which spans the two long-context stages, and LC64K →
    mid): columns transition, completion, chat, forced, each with _lo
    and _hi."""
    cols = ['transition'] + [f'{k}{q}' for k in ('completion', 'chat',
                                                 'forced')
                             for q in ('', '_lo', '_hi')]
    wide = {fmt: _answer_wide(traj, task, fmt)
            for fmt in ('completion', 'chat')}
    wide['forced'] = _answer_wide(traj, task, 'chat', 'forced')
    if pairs is None:
        held = set().union(*(w.columns for w in wide.values()))
        have = [c for c in traj.table['checkpoint'] if c in held]
        pairs = list(zip(have, have[1:]))
    rows = []
    for a, b in pairs:
        row = dict(transition=_transition(a, b))
        for fmt, t in wide.items():
            row[fmt], row[f'{fmt}_lo'], row[f'{fmt}_hi'] = (
                _paired_points(t, a, b, n_boot, seed)
                if {a, b} <= set(t.columns) else (math.nan,) * 3)
        rows.append(row)
    return pd.DataFrame(rows, columns=cols)

def symbolic_check(traj, n_boot=2000, seed=0):
    """The contamination check of the GSM-Symbolic rung: mid-training's
    chat gain over LC 64K (points, items paired, 95% interval) on GSM8K
    and on GSM-Symbolic, and the ratio of the second to the first (NaN
    while a task is missing); a ratio under 0.5 is the plan's sign that
    part of the GSM8K gain is memorized test items."""
    rows = []
    for task in ('gsm8k', 'gsm-symbolic'):
        r = answer_deltas(traj, task, [('LC 64K', 'mid-training')], n_boot,
                          seed).iloc[0]
        rows.append(dict(task=task, gain=r['chat'], lo=r['chat_lo'],
                         hi=r['chat_hi']))
    out = pd.DataFrame(rows)
    out['ratio'] = [math.nan, out['gain'][1] / out['gain'][0]
                    if out['gain'][0] else math.nan]
    return out

def cloze_task_deltas(traj, n_boot=2000, seed=0):
    """Per adjacent transition of traj and cloze task: the paired change
    of the task's accuracy in points (items paired) with its 95%
    bootstrap interval; columns transition, task, delta, lo, hi."""
    wide = traj.items.pivot_table(index=['task', 'item_id'],
                                  columns='checkpoint', values='score')
    names, rows = list(traj.table['checkpoint']), []
    for a, b in zip(names, names[1:]):
        for task in SMOLLM3_TASKS:
            if task not in wide.index.get_level_values('task'):
                continue
            d = _paired_points(wide.loc[task], a, b, n_boot, seed) if {
                a, b} <= set(wide.columns) else (math.nan,) * 3
            rows.append(dict(transition=_transition(a, b), task=task,
                             delta=d[0], lo=d[1], hi=d[2]))
    return pd.DataFrame(rows, columns=['transition', 'task', 'delta', 'lo',
                                       'hi'])

def stage_deltas(traj, n_boot=2000, seed=0):
    """Changes between adjacent checkpoints of traj, each with a 95%
    bootstrap interval: the cloze mean in points (every task weighs the
    same; items paired), GSM8K's 8-shot and chat accuracy and its chat
    accuracy with forced answers in points (items paired), and each
    domain's byte-weighted bits per byte in percent (documents paired).
    Columns transition, then cloze, gsm8k_completion, gsm8k_chat,
    gsm8k_forced, web, science, book and traces, each with _lo and
    _hi."""
    names = list(traj.table['checkpoint'])
    wide = traj.items.pivot_table(index=['task', 'item_id'],
                                  columns='checkpoint', values='score')
    tasks = wide.index.get_level_values('task')
    w = pd.Series(1 / tasks.map(tasks.value_counts()).to_numpy(),
                  index=wide.index)
    w = w / w.mean()  # every task weighs the same in the cloze mean
    answer = {f'gsm8k_{fmt}': _answer_wide(traj, 'gsm8k', fmt)
              for fmt in ('completion', 'chat')}
    answer['gsm8k_forced'] = _answer_wide(traj, 'gsm8k', 'chat', 'forced')
    docs = traj.docs.assign(bits=traj.docs['bpb'] * traj.docs['bytes'])
    keys = ['cloze', *answer, *_SMOLLM3_DOMAINS]
    rows = []
    for a, b in zip(names, names[1:]):
        row = dict(transition=_transition(a, b))
        row['cloze'], row['cloze_lo'], row['cloze_hi'] = _paired_points(
            wide.mul(w, axis=0), a, b, n_boot, seed)
        for k, t in answer.items():
            row[k], row[f'{k}_lo'], row[f'{k}_hi'] = (
                _paired_points(t, a, b, n_boot, seed)
                if {a, b} <= set(t.columns) else (math.nan,) * 3)
        for dom in _SMOLLM3_DOMAINS:
            d = docs[docs['domain'] == dom].pivot_table(
                index='doc', columns='checkpoint', values=['bits', 'bytes'])
            if not len(d) or not {a, b} <= set(d['bits'].columns):
                row.update(dict.fromkeys([dom, f'{dom}_lo', f'{dom}_hi'],
                                         math.nan))
                continue
            bits, n = d['bits'][[a, b]].to_numpy(), d['bytes'][a].to_numpy()
            idx = np.stack([*d2l.cluster_resample(np.arange(len(n)), n_boot,
                                                  seed), np.arange(len(n))])
            bpb = [bits[idx, k].sum(1) / n[idx].sum(1) for k in (0, 1)]
            est = _estimate(100 * (bpb[1] / bpb[0] - 1))
            row.update({dom: est.value, f'{dom}_lo': est.lo,
                        f'{dom}_hi': est.hi})
        rows.append(row)
    return pd.DataFrame(rows, columns=['transition'] + [
        f'{k}{q}' for k in keys for q in ('', '_lo', '_hi')])

def smollm3_calibration(traj):
    """Per checkpoint and domain of traj, token-weighted over the
    documents: loss (nats per token at T = 1), entropy, top-1 (accuracy),
    best T (the temperature of _SMOLLM3_TEMPS with the lowest loss), loss
    at best T, and recovered: the share of the loss's rise over the
    previous checkpoint that the best temperature takes back (NaN when
    the loss did not rise or the best temperature is 1)."""
    cols = ['checkpoint', 'domain', 'loss', 'entropy', 'top-1', 'best T',
            'loss at best T', 'recovered']
    if not len(traj.docs):
        return pd.DataFrame(columns=cols)
    stat = _stat_columns()
    g = traj.docs.groupby(['checkpoint', 'domain'], sort=False)[stat].sum()
    order = [(c, d) for c in traj.table['checkpoint']
             for d in _SMOLLM3_DOMAINS if (c, d) in g.index]
    g = g.loc[order]
    per = g[stat[:len(_SMOLLM3_TEMPS)]].div(g['tokens'], axis=0)
    best = per.to_numpy().argmin(1)
    out = pd.DataFrame(dict(
        checkpoint=[c for c, _ in order], domain=[d for _, d in order],
        loss=per['nll_t1'].to_numpy(),
        entropy=(g['entropy'] / g['tokens']).to_numpy(),
        top1=(g['top1'] / g['tokens']).to_numpy(),
        best=np.asarray(_SMOLLM3_TEMPS)[best],
        at_best=per.to_numpy()[np.arange(len(per)), best]))
    prev = dict(zip(traj.table['checkpoint'][1:], traj.table['checkpoint']))
    loss = out.set_index(['checkpoint', 'domain'])['loss']
    rise = np.array([loss[c, d] - loss.get((prev.get(c), d), math.nan)
                     for c, d in order])
    ok = (rise > 0) & (out['best'] != 1.0).to_numpy()
    out['recovered'] = math.nan
    out.loc[ok, 'recovered'] = (out['loss'] - out['at_best'])[ok] / rise[ok]
    out.columns = cols
    return out

def plot_smollm3(traj):
    """Across the checkpoints: accuracy (left; the cloze mean with its 95%
    interval over items, every task weighing the same, the six cloze
    tasks as thin lines, GSM8K 8-shot and chat, and MATH-500's where the
    rung scored it) and bits per byte per domain (right)."""
    import warnings
    fig, (ax1, ax2) = d2l.plt.subplots(1, 2, figsize=(8, 3.2))
    t = traj.table
    x = np.arange(len(t))
    ys, legend = [t['cloze'], t['8-shot'], t['chat']], [
        'cloze mean', 'GSM8K 8-shot', 'GSM8K chat']
    m = answer_table(traj, 'math500').set_index('checkpoint').reindex(
        t['checkpoint'])
    if m['chat'].notna().any():  # points only where the rung ran
        ys += [m['8-shot'].to_numpy(float), m['chat'].to_numpy(float)]
        legend += ['MATH-500 4-shot', 'MATH-500 chat']
    d2l.plot(x, ys, None, 'accuracy', legend=legend,
             fmts=('o-', 's--', '^-.', 'x:', '+:'), axes=ax1,
             figsize=(8, 3.2))
    per = traj.items.groupby(['checkpoint', 'task'])['score'].mean()
    for task in SMOLLM3_TASKS:
        ys = [per.get((c, task), math.nan) for c in t['checkpoint']]
        ax1.plot(x, ys, '-', color='C0', linewidth=0.6, alpha=0.35)
    lo, hi = [], []
    for c in t['checkpoint']:
        g = traj.items[traj.items['checkpoint'] == c]
        if not len(g):
            lo.append(math.nan), hi.append(math.nan)
            continue
        wt = 1 / g.groupby('task')['score'].transform('size')
        with warnings.catch_warnings():  # a smoke run has under 100 items
            warnings.simplefilter('ignore')
            r = d2l.bootstrap_ci(g['score'] * wt / wt.mean(), 2000)
        lo.append(r.ci[0]), hi.append(r.ci[1])
    ax1.errorbar(x, t['cloze'], yerr=np.abs(np.stack([
        t['cloze'] - lo, np.asarray(hi) - t['cloze']])), fmt='none',
        color='C0', capsize=3)
    d2l.plot(x, [traj.bpb[d] for d in _SMOLLM3_DOMAINS], None,
             'bits per byte',
             legend=['web', 'science', 'book', 'traces (seen)'],
             fmts=('o-', 's-', '^-', 'D--'), axes=ax2, figsize=(8, 3.2))
    for ax in (ax1, ax2):
        ax.set_xticks(x)
        ax.set_xticklabels(t['checkpoint'], rotation=30, ha='right',
                           fontsize=8)
        for text in (ax.get_legend().get_texts()
                     if ax.get_legend() is not None else ()):
            text.set_fontsize(7)
    fig.tight_layout()

def plot_smollm3_calibration(calib):
    """Entropy against loss (nats per token), one point per checkpoint
    and domain of smollm3_calibration's table, with the diagonal (a
    calibrated model's entropy equals its loss); the mid-training points
    are labelled."""
    if not len(calib):
        return
    doms = [d for d in _SMOLLM3_DOMAINS if d in set(calib['domain'])]
    sub = [calib[calib['domain'] == d] for d in doms]
    top = float(max(calib['loss'].max(), calib['entropy'].max())) * 1.05
    d2l.plot([s['loss'] for s in sub] + [[0, top]],
             [s['entropy'] for s in sub] + [[0, top]],
             'loss (nats per token)', 'entropy (nats per token)',
             legend=[*doms, 'entropy = loss'],
             fmts=[('o', 's', '^', 'D')[i] for i in range(len(doms))]
             + ['k:'], figsize=(4.2, 3.4))
    ax = d2l.plt.gca()
    for s in sub:
        for _, r in s[s['checkpoint'] == 'mid-training'].iterrows():
            ax.annotate('mid', (r['loss'], r['entropy']), fontsize=7,
                        xytext=(4, -8), textcoords='offset points')
```
