# 可解释性（Interpretability）
:label:`sec_lm_interpretability`

当我们把 Qwen3-0.6B 移植到本书自己的代码时，我们在每一个块中记录了四个张量（tensor），以找出有缺陷的移植在哪一层离开其参考（:numref:`subsec_lm_port_layerwise`）。神经科学家会羡慕我们那些钩子（hook）。我们可以在任何输入上、并且想读多少次就读多少次地读取模型（model）的每一个中间结果，并且我们也可以覆写它，并让计算继续跑下去。

因此让我们问模型一个我们知道答案的问题。给定文本 “The Eiffel Tower is located in the city of”，它续写 “ Paris”。在它的 28 个块中的某处，一座塔的名字变成了一座城市的名字。在哪里？并且一旦我们有了答案，我们如何知道它是真的，而不只是看起来合理？

明显的第一步是读取。每一个块把它的输出加到每个位置的一个向量（vector）上，即残差流（residual stream），并且在末尾输出层把那个向量变成 logit。没有任何东西阻止我们把输出层施加到更早一个块之后的流上。这就是*logit 透镜*（logit lens）:cite:`nostalgebraist.2020`，并且它显示答案在向上的路上成形。:citet:`Meng.Bau.Andonian.ea.2022` 问了一个更尖锐的问题。他们损坏输入，直到模型不再认出句子在说什么，然后从一次未损坏的运行中恢复单个激活（activation），并记录其中哪些把答案带了回来。我们用一种更温和的损坏做同样的事。我们把塔换成斗兽场，把那次运行中的一个激活复制进埃菲尔铁塔上的运行，并看巴黎是否让位于罗马。读取流暗示事实在何处被处理。覆写它检验那个暗示。

这一区分要紧，因为神经网络的解释生产起来便宜，反驳起来困难。一个从流中读取语法范畴的分类器，可能准确是因为它记住了那些词，并且一个我们乐意命名为“中文文本”的方向，可能对其中不到一半作出响应。二者都会在下面发生。保护是一次本可以得出别的结果的实验，并且在一个阈值决定其裁决之处，我们在运行之前固定了阈值。一次干预（intervention）也有代价。一个被推去写中文、并且已经忘记它在写什么的模型，用处很小，因此我们在效应旁边测量损坏。

通过网络的内部计算来研究它，称为*机制可解释性*（mechanistic interpretability）。:numref:`tab_induction-evidence` 按强度排列了一个两块模型的归纳头（induction head）的证据，从行为经过激活和权重到干预。本节在一个已发布模型上走过同样的层次。它很长，并且持有两项调查。第一项询问一次计算在何处发生：我们用两个透镜和一个探针（probe）读取 Qwen3-0.6B 的流，然后覆写它。第二项询问流能否用我们可以命名并使用的单位来书写。为此我们转到 Qwen3-1.7B-Base，对它已经发布了这样一些单位的词典（dictionary），并且从地标转到一个可以逐词元（token）核对的概念，一段文本的语言。四个部分各自以它自己的一个结果结束，并且可以一次读完。

```{.python .input #interpretability-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #interpretability-extras}
%%tab pytorch
import contextlib
import io
import itertools
import json
import os
import pandas as pd
import re
import unicodedata
import zipfile
from huggingface_hub import HfApi, hf_hub_download
from scipy.stats import spearmanr
from transformers import AutoTokenizer
```

设置单元格用 `d2l.load_qwen3`（:numref:`sec_lm_d2l_checkpoint`）加载 Qwen3-0.6B，在 fp32 中并且其参数冻结。本节的少数对象必须被训练，那比读者应当等待的更久。正如 :numref:`sec_lm_scoring`，一次设置了环境变量 `D2L_RERUN` 的运行，即*重新生成运行*（regeneration run），把它们产生了一次，并以带版本的名称发布。一次普通运行下载它们并重复每一次测量。没有 GPU 时，笔记本（notebook）走一条缩减路径 `SMALL`：它使用更少的例子，一直停留在 Qwen3-0.6B，并在它的每一个结果旁边打印完整运行的数，那是正文所引用的。单元格调用却不展示的 `d2l` 辅助函数是管道：Hub 上文件的部分读取、为区间的重采样，以及重新生成运行的文件。

```{.python .input #interpretability-setup}
%%tab pytorch
SMALL = not torch.cuda.is_available()  # the CPU path: Qwen3-0.6B only
ARTIFACTS = {'tuned-lens': 'lm-tuned-lens-qwen3-0.6b-v1',
             'sae-06b': 'lm-sae-r1-l14-v1', 'sae-17b': 'lm-sae-q17b-l14-v1',
             'results': 'lm-interp-results-v3'}
RERUN = d2l.lm_rerun(ARTIFACTS)  # D2L_RERUN: the artifacts to regenerate
assert not (SMALL and RERUN), 'regenerating the artifacts needs a GPU'
SIZES = (dict(pairs=10, heldout=32, steer=20, cost=20, contrast=60,
              label=40, words=(5_000, 2_000, 2_000), random=2,
              wds=(1e-3, 1e-2)) if SMALL else
         dict(pairs=40, heldout=200, steer=100, cost=200, contrast=300,
              label=100, words=(20_000, 5_000, 5_000), random=5,
              wds=(1e-4, 1e-3, 1e-2, 1e-1)))
TRAIN_TOKENS, LENS_STEPS, SAE_STEPS = 8_000_000, 250, 5_000  # RERUN only
RESULTS = {}  # the members of the results archive, by name
SUMMARY = {'config': {'small': SMALL}}  # its summary.json
torch.manual_seed(0)
MODEL_ID = 'Qwen/Qwen3-0.6B'
model = d2l.load_qwen3(MODEL_ID, dtype=torch.float32).requires_grad_(False)
tok = AutoTokenizer.from_pretrained(MODEL_ID, revision=model.revision)
dev, L = model.token_emb.weight.device, len(model.blks)
print(f'SMALL={SMALL}, regenerating: {", ".join(sorted(RERUN)) or "none"}, '
      f'device {dev}')
print(f'{MODEL_ID} at {model.revision}: '
      f'{sum(p.numel() for p in model.parameters()):,} parameters')
```

模型有 5.96 亿个参数，在 28 个宽度 1,024 的块中。又一个仓库加入 :numref:`sec_lm_hf_models` 的钉扎修订（revision）。它持有已发布的词典，我们在 :numref:`subsec_lm_sae_release` 遇见它。

```{.python .input #interpretability-revisions}
%%tab pytorch
#@save
d2l.HF_REVISIONS['Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50'] = (
    'ce1a79d9c5163932d65c417380e53230e1086370')
```

本节的小文件接下来被登记：给探针用的一个树库（treebank）、一份带其城市的地标列表，以及刚才提到的已训练对象。

```{.python .input #interpretability-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-ud-ewt-train'] = (
    'https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/'
    '6b021622f3ab7902730f313fa5955a8b8cdd52b8/en_ewt-ud-train.conllu',
    '59e9ff791f828f7cd3dcd2e55dc4f30ea7bbd5f9')
d2l.DATA_HUB['lm-ud-ewt-dev'] = (
    'https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/'
    '6b021622f3ab7902730f313fa5955a8b8cdd52b8/en_ewt-ud-dev.conllu',
    '1e3226c7b533354e4f79e7bae7a1aa56a7dd9c94')
d2l.DATA_HUB['lm-ud-ewt-test'] = (
    'https://raw.githubusercontent.com/UniversalDependencies/UD_English-EWT/'
    '6b021622f3ab7902730f313fa5955a8b8cdd52b8/en_ewt-ud-test.conllu',
    '41b279558051f482d78fff4ea7b3c8c98c91ecd4')
# The recall pairs (tools/oneshot/build_lm_recall_pairs.py)
d2l.DATA_HUB['lm-interp-recall-v1'] = (
    d2l.LM_DATA_URL + 'lm-interp-recall-v1.json',
    'e3025b0216df5384d8a14f1e8e10c4cab080ebbf')
# What the regeneration run (D2L_RERUN) trained and measured
d2l.DATA_HUB['lm-tuned-lens-qwen3-0.6b-v1'] = (
    d2l.LM_DATA_URL + 'lm-tuned-lens-qwen3-0.6b-v1.pt',
    'e1a9275950de634b8f8a6e7dd516de662755834e')
d2l.DATA_HUB['lm-sae-r1-l14-v1'] = (
    d2l.LM_DATA_URL + 'lm-sae-r1-l14-v1.pt',
    'b7d9589fda439d7bdd9e52572a24c6ea58efb263')
d2l.DATA_HUB['lm-sae-q17b-l14-v1'] = (
    d2l.LM_DATA_URL + 'lm-sae-q17b-l14-v1.pt',
    '11982ca32f0382eb9bf594faee58e808d61be12d')
d2l.DATA_HUB['lm-interp-results-v3'] = (
    d2l.LM_DATA_URL + 'lm-interp-results-v3.zip',
    '75606ff34dc535f0705dfeb9194e4791c2820484')
```

两个来源供应文本。每一个都在钉扎的修订处、并以固定顺序读取，使得下面每一个子集在每一次运行中都相同。FineWeb-Edu :cite:`Penedo.Kydlicek.BenAllal.ea.2024`，一份因其教育内容而被选出的网页集合（ODC-By 许可），是我们的普通英文文本：我们在它上面测量并从它切出提示（prompt），并且已训练对象是在它上面训练的。中文和英文维基百科（CC BY-SA）为第二项调查给我们两套文章，它们在语言上不同，在别的方面几乎不不同。单元格还加上我们自己的 40 个地标列表 `lm-interp-recall-v1`。它的打印列出所读取的内容，并且每一套文档在我们第一次使用它之处被介绍。

```{.python .input #interpretability-data}
%%tab pytorch
FINEWEB = ('HuggingFaceFW/fineweb-edu', 'sample/10BT/013_00000.parquet',
           '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9')
WIKI = {lang: ('wikimedia/wikipedia', f'20231101.{lang}/{shard}.parquet',
               'b04c8d1ceb2f5cd4588862100d08de323dccfbaa')
        for lang, shard in (('zh', 'train-00002-of-00006'),
                            ('en', 'train-00028-of-00041'))}
STRIDE = {'zh': 11_000, 'en': 7_500}  # 20 blocks spread over each shard
HAN = re.compile('[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]')  # ideographs
ids_of = lambda text: tok(text, add_special_tokens=False).input_ids

def first_tokens(n, min_len):  # the rule: a document's first n tokens
    return lambda ids: ids[:n] if len(ids) >= min_len else None

def clean_prompt(ids):  # 32 tokens without Han that survive a round trip
    text = tok.decode(ids[:32])
    keep = len(ids) >= 32 and not HAN.search(text) and ids_of(text) == ids[:32]
    return ids[:32] if keep else None

def walk(label, source, rows, subsets):  # the first qualifying documents
    docs, seen = d2l.lm_walk_docs(ids_of, source, rows, subsets)
    k = seen['blocks']
    print(f'{label}: ' + ', '.join(f'{name} {len(d)}' for name, d in
                                   docs.items())
          + f' docs from rows {seen["rows"][0]}-{seen["rows"][1]} '
          f'({k} block{"s" * (k > 1)}, {seen["nbytes"] / 1e6:.1f} MB read)')
    return docs

fineweb = walk('FineWeb-Edu', FINEWEB, itertools.count(8000), {
    'held-out': (SIZES['heldout'], first_tokens(256, 257)),
    'steering': (SIZES['steer'], clean_prompt),
    'cost': (SIZES['cost'], first_tokens(129, 129))})
wiki = {lang: {
    **walk(f'Wikipedia {lang}', WIKI[lang], d2l.lm_round_robin(STRIDE[lang]),
           {'contrast': (SIZES['contrast'], first_tokens(128, 129))}),
    **walk(f'Wikipedia {lang}', WIKI[lang],
           d2l.lm_round_robin(STRIDE[lang], first=STRIDE[lang] // 2),
           {'label': (SIZES['label'], first_tokens(128, 129))})}
        for lang in WIKI}
heldout, cost_docs = fineweb['held-out'], fineweb['cost']
steer_texts = tok.batch_decode(fineweb['steering'])
pieces = tok.batch_decode([[v] for v in range(len(tok))])  # each token alone
han_tokens = torch.zeros(model.token_emb.num_embeddings, dtype=torch.bool)
han_tokens[:len(tok)] = torch.tensor([HAN.search(p) is not None
                                      for p in pieces])
print(f'{int(han_tokens.sum()):,} of {len(tok):,} tokens hold a Han '
      'character')
with open(d2l.download_keyed('lm-interp-recall-v1')) as f:
    recall = json.load(f)['rows'][:SIZES['pairs']]
if RERUN - {'results'}:  # every 256-token window of rows 0 to 7,999
    texts, nbytes = d2l.lm_hub_rows(*FINEWEB, 0, 8000)
    windows = [ids[i:i + 256] for ids in ids_of(texts)
               for i in range(0, len(ids) - 255, 256)]
    train_windows = torch.tensor(windows[:TRAIN_TOKENS // 256])
    print(f'training windows: {train_windows.numel():,} tokens, '
          f'{nbytes / 1e6:.1f} MB read')
FULL = None  # the full run's summary, shown beside the CPU path's numbers
if SMALL:
    with zipfile.ZipFile(d2l.lm_artifact(ARTIFACTS['results'])) as z:
        FULL = json.loads(z.read('summary.json'))
    assert not FULL['config']['small'], 'the archive of a CPU-path run'
```

## 读取残差流（Reading the Residual Stream）

在我们能够寻找巴黎之前，我们需要两件工具：一种在任何块处读取并覆写流的方式，以及输出层对它在那里找到的向量做什么的公式。第一小节提供二者，并且埃菲尔提示在第二小节得到它的答案。

### 作为求和的残差流（The Residual Stream as a Sum）
:label:`subsec_lm_stream_sum`

在 :numref:`sec_what-attention-computes` 的仅注意力模型中，每一个块把它的头的输出加到每个位置的向量上，并且输出层对照嵌入（embedding）给最终向量打分。这些向量的序列就是*残差流*（:numref:`fig_residual-stream`）。Qwen3 的一个块加两次（:numref:`sec_transformer-block`）：先是其注意力层的输出，然后是其前馈网络（feed-forward network）的输出，每一个都从流的一份归一化副本计算。可解释性文献把前馈网络称为 MLP，本节也如此。

我们像代码那样计数块，从 0 到 $L - 1 = 27$，并看一个位置。设 $\mathbf{h}^{(\ell)}$ 是块 $\ell$ 之后的流，并且 $\mathbf{a}^{(\ell)}$ 和 $\mathbf{m}^{(\ell)}$ 是块 $\ell$ 的注意力层和 MLP 加到它上面的。 （:numref:`sec_what-attention-computes` 从 1 计数块，并把嵌入写作 $\mathbf{h}^{(0)}$，因此它的下标是我们的加一。）于是最终的流是输入词元 $x$ 的嵌入 $\mathbf{e}_x$ 加上 56 次加法：

$$
\mathbf{h}^{(L-1)} = \mathbf{e}_x + \sum_{\ell=0}^{L-1} \left(\mathbf{a}^{(\ell)} + \mathbf{m}^{(\ell)}\right).
$$
:eqlabel:`eq_lm_stream_sum`

这个恒等式对任何带跳跃连接（skip connection）的网络都成立，并且对块如何计算什么也不说。它的用处是其中每一项都是一个我们可以读取或写入的地方。`d2l.intervene` 在每个块中点名五个这样的地方，我们称之为*位点*（site）。:numref:`fig_lm_patching` 的左半显示它们，其右半属于 :numref:`subsec_lm_patching`。`attn_out` 和 `mlp_out` 是两次加法。`resid_mid` 和 `resid_post` 是每一次加法之后的流，因此块 $\ell$ 的 `resid_post` 是 $\mathbf{h}^{(\ell)}$。这些是 :numref:`subsec_lm_port_layerwise` 的四个张量。第五个 `head_z` 是注意力层输出投影 $\mathbf{W}_o$ 的输入，那里各个头的输出仍然并排躺着。一个位点写成诸如 `('resid_post', 14)` 的一对。正文使用 `resid_post`、`attn_out` 和 `mlp_out`，另外两个留给练习。

![激活补丁（activation patching）。左：`d2l.intervene` 读取或覆写一个块的五个位点。右：这些位点所服务的实验。一个激活从损坏提示上的运行被复制进干净提示上的运行，并且在最终位置测量 logit 差（logit difference, LD）的改变。阴影区域是补丁可以改变的干净运行的部分：同样的以及更晚的位置，在上面的块中。](../img/mdl-lm-pretrained-patching.svg)
:label:`fig_lm_patching`

下一个单元格用 PyTorch 钩子实现位点，钩子是一个模块在其 `forward` 之前或之后调用的函数。`d2l.intervene` 返回一个上下文管理器。在它的 `with` 块内部，`record` 中列出的每一个位点被存进 `ctx.cache`，并且字典 `sites` 中的每一个位点被穿过为它给出的函数，其返回值取代激活。最小的用法是 `with d2l.intervene(model, record=[site]) as ctx: model(X)`。之后 `ctx.cache[site]` 是一个列表，对块内所做的每一次前向传播（forward pass）有一个张量，形状为（批量，词元，宽度）。下面大多数单元格做一次传播并取 `ctx.cache[site][0]`。

这个类很长，因为钩子很琐碎，并且它的大部分可以略读。有一个细节值得知道。流不是任何模块的输出，因为块自己的 `forward` 做加法。要把流覆写成值 $\mathbf{y}$，而它本会是 $\mathbf{r}$，钩子把子层的输出移动 $\mathbf{y} - \mathbf{r}$，并让块照常相加。其余参数中，`stop_after` 在不需要其上任何东西时，在一个位点处结束一次前向传播，并且 `record_grad` 等待 :numref:`subsec_lm_atp`。诸如 TransformerLens 的库为许多模型提供这些操作。我们把它们写出来，使得没有任何东西站在我们与激活之间。

```{.python .input #interpretability-intervene}
%%tab pytorch
#@save
class _InterveneStop(Exception):
    """Raised right after the stop_after site, to end a forward early."""

#@save
class _Intervention:
    """The context manager that d2l.intervene returns."""
    KINDS = ('resid_post', 'resid_mid', 'attn_out', 'mlp_out', 'head_z')

    def __init__(self, model, sites, record, record_grad, stop_after):
        self.model, self.record_grad = model, record_grad
        self.sites, self.record, self.stop_after = d2l._intervene_args(
            model, sites, record, stop_after)
        self.cache = {s: [] for s in self.record}
        self.wanted = set(self.sites) | self.record

    @property
    def grad_cache(self):
        """The gradient at each recorded tensor; read after a backward."""
        return {s: [x.grad for x in xs] for s, xs in self.cache.items()}

    def _site(self, site, x):
        """Apply the site's fn to x and record the result. Returns fn's
        value (None without a fn) and a term to add to what the module
        passes on (None without record_grad)."""
        self.fired.add(site)
        fn, y, zero = self.sites.get(site), None, None
        if fn is not None:
            y = fn(x)
            if not (torch.is_tensor(y) and y.shape == x.shape
                    and y.dtype == x.dtype):
                raise ValueError(f'{site}: fn must return a tensor of shape '
                                 f'{tuple(x.shape)} and dtype {x.dtype}')
        if site in self.record:
            v = (x if y is None else y).detach()
            if self.record_grad:
                if not torch.is_grad_enabled():
                    raise RuntimeError('record_grad needs gradients enabled')
                # leaf - leaf.detach() is exactly 0: adding it leaves the
                # forward unchanged and makes leaf.grad the gradient there
                v.requires_grad_()
                zero = v - v.detach()
            self.cache[site].append(v)
        if site == self.stop_after:
            raise _InterveneStop(self)
        return y, zero

    def _write_hook(self, inner, outer, base):
        """Forward hook on a module whose output a block adds to its stream
        (W_o, the FFN): site inner sees that output, site outer the stream
        after the add, r = base[0] + output."""
        def hook(module, args, out):
            new = out
            if inner in self.wanted:
                y, zero = self._site(inner, out)
                new = new if y is None else y
                new = new if zero is None else new + zero
            if outer in self.wanted:
                r = base[0] + new  # the stream, as the block's add makes it
                y, zero = self._site(outer, r)
                if y is not None:  # the block's own add then yields about y,
                    new = new + (y - r)  # exactly r wherever y equals r
                new = new if zero is None else new + zero
            return None if new is out else new
        return hook

    def _z_hook(self, site):
        """Forward pre-hook on W_o: site head_z sees its input."""
        def hook(module, args):
            y, zero = self._site(site, args[0])
            new = args[0] if y is None else y
            new = new if zero is None else new + zero
            return None if new is args[0] else (new,)
        return hook

    @staticmethod
    def _store_hook(box):
        """Forward pre-hook that keeps the module's input in box[0]."""
        def hook(module, args):
            box[0] = args[0]
        return hook

    def __enter__(self):
        self.fired, self.handles = set(), []
        for l, blk in enumerate(self.model.blks):
            kinds = {kind for kind, layer in self.wanted if layer == l}
            W_o, hooks = blk.attention.W_o, []
            if 'head_z' in kinds:
                hooks.append(W_o.register_forward_pre_hook(
                    self._z_hook(('head_z', l))))
            if kinds & {'attn_out', 'resid_mid'}:
                x_in = [None]  # the block's input, the stream before it
                hooks += [
                    blk.norm1.register_forward_pre_hook(
                        self._store_hook(x_in)),
                    W_o.register_forward_hook(self._write_hook(
                        ('attn_out', l), ('resid_mid', l), x_in))]
            if kinds & {'mlp_out', 'resid_post'}:
                mid = [None]  # the stream after attention, as norm2 sees it
                hooks += [
                    blk.norm2.register_forward_pre_hook(
                        self._store_hook(mid)),
                    blk.ffn.register_forward_hook(self._write_hook(
                        ('mlp_out', l), ('resid_post', l), mid))]
            self.handles += hooks
        return self

    def __exit__(self, exc_type, exc, tb):
        for h in self.handles:
            h.remove()
        self.handles = []
        if isinstance(exc, _InterveneStop):
            return exc.args[0] is self  # another context's stop goes on
        if exc_type is None:
            unfired = sorted(self.wanted - self.fired)
            if unfired:
                raise RuntimeError(f'sites that never fired: {unfired}')
        return False

#@save
def intervene(model, sites=None, *, record=(), record_grad=False,
              stop_after=None):
    """Context manager over a d2l.GPT that overwrites the sites (kind,
    layer) -> fn(x) and records the sites in record."""
    return _Intervention(model, sites, record, record_grad, stop_after)
```

:eqref:`eq_lm_stream_sum` 的一项对输出贡献什么？Qwen3-0.6B 的输出层是一个 RMSNorm，后接嵌入矩阵 $\mathbf{E}$，模型第二次把它用作输出权重。RMSNorm（:numref:`subsec_rmsnorm`）把向量 $\mathbf{v} \in \mathbb{R}^d$ 除以其均方根 $\rho(\mathbf{v}) = \sqrt{\tfrac{1}{d} \sum_i v_i^2 + \epsilon}$，并把结果按坐标乘以一个学到的增益 $\boldsymbol{\gamma}$。因此词元 $t$ 的 logit 是

$$
z_t = \frac{\mathbf{e}_t^\top (\boldsymbol{\gamma} \odot \mathbf{h}^{(L-1)})}{\rho(\mathbf{h}^{(L-1)})} = \sum_{\mathbf{p}} c_t(\mathbf{p}), \qquad c_t(\mathbf{p}) = \frac{\mathbf{e}_t^\top (\boldsymbol{\gamma} \odot \mathbf{p})}{\rho(\mathbf{h}^{(L-1)})},
$$
:eqlabel:`eq_lm_dla`

其中 $\mathbf{e}_t$ 是 $\mathbf{E}$ 中词元 $t$ 的那一行，并且求和跑遍 :eqref:`eq_lm_stream_sum` 的 57 个部分 $\mathbf{p}$：嵌入、28 个注意力输出和 28 个 MLP 输出。一旦分母固定，logit 对流是线性的。于是每一个部分有它自己的贡献 $c_t(\mathbf{p})$，并且贡献恰好加总成 logit。

把 “ Paris” 的 57 个贡献打印出来并读出谁写出了答案，很诱人。我们不会这样做，因为那份列表会误导。一个贡献只计数一个部分直接写入输出的东西。一个为它上面的部分而写的部分，比如说一个算出所指地标的早期层，在这个意义上可能几乎没有贡献，而答案完全依赖于它。贡献描述一次计算的最后一步。对它之前的步骤，我们需要 :numref:`subsec_lm_patching` 的干预。

logit 透镜把同一个输出层施加到更早一个块之后的流上：

$$
\mathbf{z}^{(\ell)} = \frac{\mathbf{E}\, (\boldsymbol{\gamma} \odot \mathbf{h}^{(\ell)})}{\rho(\mathbf{h}^{(\ell)})}.
$$
:eqlabel:`eq_lm_lens`

把它与 :eqref:`eq_lm_dla` 比较是有教益的。分子持有到块 $\ell$ 为止已经到达的贡献。只有分母不同：透镜除以块 $\ell$ 处流的大小，模型除以它在末尾的大小。因此块 $\ell$ 处的透镜是模型自己贡献的部分和，乘以正数 $\rho(\mathbf{h}^{(L-1)}) / \rho(\mathbf{h}^{(\ell)})$。对所有 logit 乘一个正因子，改变读出看起来有多自信。它不能改变两个词元的顺序。

一个小到可以手算的情形显示两种效应。取 $d = 2$、$\boldsymbol{\gamma} = \mathbf{1}$、$\epsilon = 0$ 以及 $\mathbf{E} = \mathbf{I}$，一个嵌入 $(1, 0)$ 和一个加上 $(0, 3)$ 的单个块。最终的流 $(1, 3)$ 的均方根是 $\sqrt{5} = 2.24$，因此 logit 是 $(0.45, 1.34)$，即嵌入的贡献 $(0.45, 0)$ 与块的贡献 $(0, 1.34)$ 之和。第二个词元获胜。嵌入处的透镜看见 $(1, 0)$，均方根 $0.71$，并读出 $(1.41, 0)$。它点名第一个词元，正如部分和 $(0.45, 0)$ 所做的，因为将作出另一种决定的块还没有写。因子 $2.24 / 0.71 = 3.2$ 只使透镜对它的错误答案确信三倍。

函数 `d2l.logit_lens` 是代码中的 :eqref:`eq_lm_lens`，在 fp32 中计算。

```{.python .input #interpretability-logit-lens}
%%tab pytorch
#@save
def logit_lens(model, hidden):
    """The model's final norm and output head applied in fp32 to hidden
    (..., d), a stream read at any block; returns logits (..., V)."""
    norm, h = model.norm, hidden.float()
    f32 = lambda p: None if p is None else p.float()  # no affine, no bias
    if isinstance(norm, nn.RMSNorm):
        h = F.rms_norm(h, norm.normalized_shape, f32(norm.weight), norm.eps)
    else:  # nn.LayerNorm
        h = F.layer_norm(h, norm.normalized_shape, f32(norm.weight),
                         f32(norm.bias), norm.eps)
    head = model.lm_head if hasattr(model, 'lm_head') else model.token_emb
    return F.linear(h, head.weight.float())
```

实践中这个因子有多大？下一个单元格在地标列表的八条提示上，记录全部 56 次加法以及每一个块之后的流。它断言正确城市的 logit 的 57 个贡献加总成那个 logit，并且最后一个块处的透镜返回模型的 logit，并在每第四个块打印因子 $\rho(\mathbf{h}^{(27)}) / \rho(\mathbf{h}^{(\ell)})$。

```{.python .input #interpretability-dla-check}
%%tab pytorch
assert not hasattr(model, 'lm_head')  # Qwen3-0.6B ties its output head
gamma, E = model.norm.weight, model.token_emb.weight
rho = lambda h: (h.pow(2).mean(-1) + model.norm.eps).sqrt()
sites = [(k, l) for l in range(L) for k in ('attn_out', 'mlp_out')]
blocks = [('resid_post', l) for l in range(L)]
ratios = []
for r in recall[:8]:
    X = torch.tensor([ids_of(r['template'].format(r['landmark']))], device=dev)
    city = ids_of(' ' + r['city'])[0]
    with torch.no_grad(), d2l.intervene(model, record=sites + blocks) as ctx:
        z = model(X)[0, -1]
        h0 = model.token_emb(X)[0, -1]
    h = torch.stack([ctx.cache[s][0][0, -1] for s in blocks])  # (L, d)
    parts = torch.stack([h0] + [ctx.cache[s][0][0, -1] for s in sites])
    c = parts @ (gamma * E[city]) / rho(h[-1])  # eq_lm_dla, one per part
    assert abs(float(c.sum() - z[city])) < 1e-3
    assert torch.allclose(d2l.logit_lens(model, h[-1]), z, rtol=0, atol=1e-4)
    ratios.append((rho(h[-1]) / rho(h[::4])).tolist())
print(pd.DataFrame(np.mean(ratios, 0)[None], index=['rho_27 / rho_l'],
                   columns=[f'block {l}' for l in range(0, L, 4)]).to_string(
    float_format='{:.1f}'.format))
```

两个断言都通过。流从第一个块到最后一个大约增长 55 倍，并且在块 20 处它仍然小了两倍半。因此块 0 处的透镜报告的 logit，比同一向量对最终 logit 的贡献大 55 倍。它的概率过于尖锐，并且每一个建立在概率上的度量，例如熵（entropy）或 KL 散度（KL divergence），都继承这个误差。排名不会。

### logit 透镜与调谐透镜（Logit Lens and Tuned Lens）
:label:`subsec_lm_lenses`

现在是引言的问题。我们打印埃菲尔提示的五个最可能的下一个词元，然后在每第四个块，打印 logit 透镜放在第一的词元，以及它给 “ Paris” 的排名。

```{.python .input #interpretability-eiffel}
%%tab pytorch
eiffel = recall[0]['template'].format(recall[0]['landmark'])
paris = ids_of(' Paris')[0]
with torch.no_grad(), d2l.intervene(model, record=blocks) as ctx:
    p = F.softmax(model(torch.tensor([ids_of(eiffel)], device=dev))[0, -1], -1)
top5 = p.topk(5)
print(eiffel)
print(pd.DataFrame({
    'next token': map(repr, tok.batch_decode(top5.indices[:, None])),
    'probability': top5.values.tolist()}).round(3).to_string(index=False))
lens_rows = []
for l in [*range(0, L, 4), L - 1]:
    z = d2l.logit_lens(model, ctx.cache[blocks[l]][0][0, -1])
    rank = int((z > z[paris]).sum()) + 1
    lens_rows.append((l, repr(tok.decode(z.argmax())), rank))
print(pd.DataFrame(lens_rows, columns=['block', 'logit-lens top-1',
                                       'rank of " Paris"']).to_string(
    index=False))
```

模型给 “ Paris” 概率 0.91。直到块 16，透镜对它毫无概念：在大约 150,000 个词元中，这座城市的排名在数千，并且在最低的块中在数万。在块 20 它是第三，并且从块 24 起它是第一。透镜在最低的块读到的，“ construction” 和 “ substance”，与塔或城市毫无关系。这么早，最后位置除了它自己的词元几乎什么也不知道。

城市真的在块 20 之下缺席，还是它以一种输出层读不出的形式被书写？logit 透镜假定每一个块都以输出层读取的坐标书写，并且训练中没有任何东西强制这一点。*调谐透镜*（tuned lens）:cite:`Belrose.Ostrovsky.McKinney.ea.2023` 丢掉这个假定。对每一个块，它学习一个仿射映射，一个*翻译器*（translator），它在输出层之前被施加到流上，

$$
\mathbf{h}^{(\ell)} \mapsto \mathbf{h}^{(\ell)} + \mathbf{A}_\ell \mathbf{h}^{(\ell)} + \mathbf{b}_\ell,
$$

并且它在普通文本上训练 $\mathbf{A}_\ell$ 和 $\mathbf{b}_\ell$，使得透镜对下一个词元的分布在 KL 散度上接近模型的最终分布。二者都从零开始，因此训练从 logit 透镜出发。一个翻译器可以校正标度以及坐标的改变。它不能做它上面那些块的工作，除了那项工作中碰巧是同一位置上流的仿射函数的那一部分。

```{.python .input #interpretability-tuned-lens}
%%tab pytorch
#@save
class TunedLens(nn.Module):
    """One affine translator h + A_l h + b_l per block but the last (the
    identity), applied before the logit lens; A_l and b_l start at zero,
    so a fresh lens is the logit lens."""
    def __init__(self, d_model, num_layers):
        super().__init__()
        self.num_layers = num_layers
        self.translators = nn.ModuleList(
            nn.Linear(d_model, d_model) for _ in range(num_layers - 1))
        for t in self.translators:
            nn.init.zeros_(t.weight)
            nn.init.zeros_(t.bias)

    def forward(self, hidden, layer):
        if not 0 <= layer < self.num_layers:
            raise IndexError(f'layer {layer} of {self.num_layers}')
        if layer == self.num_layers - 1:
            return hidden
        t = self.translators[layer]
        h = hidden.to(t.weight.dtype)
        return h + t(h)

    def _check(self, model):
        if len(model.blks) != self.num_layers:
            raise ValueError(f'a lens of {self.num_layers} layers for a '
                             f'model of {len(model.blks)} blocks')

    def logits(self, model, hidden, layer):
        self._check(model)
        return d2l.logit_lens(model, self(hidden, layer))

    def fit(self, model, batches, *, steps, lr=1e-3, frac=0.25, seed=0,
            chunk=512):
        """Adam on KL(final || lens) summed over the layers, at a random
        fraction frac of the positions >= 1 of each (B, T) batch of ids;
        returns the loss of each step."""
        assert not any(p.requires_grad for p in model.parameters()), (
            'freeze the model first: model.requires_grad_(False)')
        self._check(model)
        L, dev = self.num_layers, self.translators[0].weight.device
        sites = [('resid_post', l) for l in range(L)]
        optimizer = torch.optim.Adam(self.parameters(), lr=lr)
        gen, batches, losses = torch.Generator().manual_seed(seed), iter(
            batches), []
        for _ in range(steps):
            X = next(batches, None)
            if X is None:
                raise ValueError(f'batches ran out before {steps} steps')
            with torch.no_grad(), d2l.intervene(
                    model, record=sites, stop_after=sites[-1]) as ctx:
                model(X.to(model.token_emb.weight.device))
            B, T = X.shape
            n = max(1, round(frac * (T - 1)))  # positions per sequence
            cols = torch.stack([torch.randperm(T - 1, generator=gen)[:n] + 1
                                for _ in range(B)]).flatten()
            rows = torch.arange(B).repeat_interleave(n)
            H = [ctx.cache[s][0][rows, cols].to(dev, torch.float32)
                 for s in sites]  # each (B * n, d), detached
            del ctx
            optimizer.zero_grad()
            total = 0.0
            # each layer's loss is backpropagated alone, chunk positions at
            # a time: the memory holds one chunk of logits
            for i in range(0, len(rows), chunk):
                with torch.no_grad():  # the final distribution, the target
                    target = F.log_softmax(
                        d2l.logit_lens(model, H[-1][i:i + chunk]), -1)
                for l in range(L - 1):
                    lens = F.log_softmax(self.logits(model, H[l][i:i + chunk],
                                                     l), -1)
                    kl = F.kl_div(lens, target, reduction='sum',
                                  log_target=True) / len(rows)
                    kl.backward()
                    total += kl.item()
            optimizer.step()
            losses.append(total)
        return losses
```

拟合 27 个翻译器在 FineWeb-Edu 的一百万个词元上需要 250 步，并且属于重新生成运行。你的运行加载结果并打印其文件的哈希。

```{.python .input #interpretability-tuned-lens-fit}
%%tab pytorch
lens = d2l.TunedLens(model.num_hiddens, L).to(dev)
if 'tuned-lens' in RERUN:  # LENS_STEPS batches of 16 windows: 1M tokens
    losses = lens.fit(model, train_windows[:16 * LENS_STEPS].split(16),
                      steps=LENS_STEPS)
    print(f'KL summed over blocks: {losses[0]:.2f} at the first step, '
          f'{losses[-1]:.2f} at the last')
    state = {k: v.half() for k, v in lens.state_dict().items()}
    d2l.lm_save_rerun('lm-tuned-lens-qwen3-0.6b.pt',
                      lambda p: torch.save(state, p))
    lens.load_state_dict(state)  # go on with the fp16 values it publishes
else:
    key = ARTIFACTS['tuned-lens']
    lens.load_state_dict(torch.load(d2l.download_keyed(key),
                                    map_location='cpu', weights_only=True))
    print(f'{key}: sha1 {d2l.DATA_HUB[key][1]}')
lens.requires_grad_(False);
```

一条提示是一件轶事。我们在列表的全部 40 条提示上重复测量，“The X is located in the city of”，对 25 座城市中的 40 个地标 X。列表的每一行还点名另一座城市中的第二个地标，我们从 :numref:`subsec_lm_patching` 起需要它。单元格只保留模型正确回答并且把两个地标分开的行：正确城市的 logit 减去另一座城市的，即代码中的 `LD`，在地标被交换时必须至少下降 2。对每一个透镜，单元格找出正确城市的中位排名为 10 或更好的第一个块。区间来自一次自助法（bootstrap）（:numref:`sec_lm_eval_suites`），它重采样城市而不是提示，因为巴黎的两个地标共享它们的答案。

```{.python .input #interpretability-lens-compare}
%%tab pytorch
def last_position(text):  # logits and the stream after each block, at -1
    with torch.no_grad(), d2l.intervene(model, record=blocks) as ctx:
        z = model(torch.tensor([ids_of(text)], device=dev))[0, -1]
    return z, torch.stack([ctx.cache[s][0][0, -1] for s in blocks])

LENSES = {'logit lens': lambda h, l: d2l.logit_lens(model, h),
          'tuned lens': lambda h, l: lens.logits(model, h, l)}
ranks, LD, kept = {name: [] for name in LENSES}, [], []
for r in recall:  # keep rule: correct top-1, and LD drops by 2 or more
    a, b = ids_of(' ' + r['city'])[0], ids_of(' ' + r['corrupt_city'])[0]
    z, H = last_position(r['template'].format(r['landmark']))
    z_x, _ = last_position(r['template'].format(r['corrupt_landmark']))
    LD.append((float(z[a] - z[b]), float(z_x[a] - z_x[b])))
    kept.append(int(z.argmax()) == a and LD[-1][0] - LD[-1][1] >= 2)
    for name, f in LENSES.items() if kept[-1] else ():
        zl = torch.stack([f(H[l], l) for l in range(L)])  # (L, V)
        ranks[name].append(((zl > zl[:, a:a + 1]).sum(-1) + 1).tolist())
cities = [r['city'] for r, k in zip(recall, kept) if k]

def first10(R):  # the first block where the median rank is at most 10
    hit = np.median(R, 0) <= 10
    return int(np.argmax(hit)) if hit.any() else np.nan

for name, R in ranks.items():
    R = ranks[name] = np.array(R)
    key = f'{name}: first block of median rank <= 10'
    lo, hi = d2l.percentile_ci([first10(R[idx]) for idx in
                                d2l.cluster_resample(cities)], names=[key])
    SUMMARY[key] = [float(first10(R)), lo, hi]
    print(f'{name}: median rank at most 10 from block {first10(R)}, '
          f'95% interval [{lo:.0f}, {hi:.0f}]')
    if FULL is not None:
        print(f'  full run: {FULL[key]}')
```

城市在 logit 透镜下于块 22 变得可读，在调谐透镜下于块 20，并且两个区间不重叠。少到 25 个聚类上的自助法倾向于低估散布，因此两个区间都有些太窄。结论并不挂在它们的最后一位上：在任一透镜下，答案在网络的前三分之二期间不能在最后位置被读出，并且训练透镜增益两个块。

图显示整个过程，连同第二个量：从模型的最终分布到每一个透镜的分布的 KL 散度，在 200 份留出文档的位置上平均。

```{.python .input #interpretability-lens-kl}
%%tab pytorch
KL = {name: [[] for _ in range(L - 1)] for name in LENSES}
with torch.no_grad():
    for X in heldout[:, :128].split(4):  # 4 x 127 positions per chunk
        with d2l.intervene(model, record=blocks) as ctx:
            target = F.log_softmax(model(X.to(dev))[:, 1:].float(), -1)
        for l in range(L - 1):  # the last block: both lenses are exact
            for name, f in LENSES.items():
                lp = F.log_softmax(f(ctx.cache[blocks[l]][0][:, 1:], l), -1)
                KL[name][l].append(F.kl_div(lp, target, reduction='none',
                                            log_target=True).sum(-1).ravel())
kl_doc = np.repeat(np.arange(len(heldout)), 127)

def mean_ci(values):  # over positions, resampling whole documents
    r = d2l.bootstrap_ci(torch.cat(values).cpu().numpy(), cluster=kl_doc)
    return [r.mean, *r.ci]

KL = {name: np.array([mean_ci(v) for v in kls]) for name, kls in KL.items()}
fig, axes = d2l.plt.subplots(1, 2, figsize=(7, 2.8), layout='constrained')
q = {name: np.percentile(R, [50, 25, 75], axis=0) for name, R in ranks.items()}
d2l.plot(list(range(L)), [q[n][0] for n in q] + [q[n][i] for n in q
                                                  for i in (1, 2)],
         'block', 'rank of the answer', legend=list(q), yscale='log',
         fmts=('C0-', 'C1-', 'C0--', 'C0--', 'C1--', 'C1--'), axes=axes[0])
axes[0].invert_yaxis()
d2l.plot(list(range(L - 1)), [KL[n][:, 0] for n in KL] + [
    KL[n][:, i] for n in KL for i in (1, 2)], 'block', 'KL to final (nats)',
         legend=list(KL), yscale='log', axes=axes[1],
         fmts=('C0-', 'C1-', 'C0:', 'C0:', 'C1:', 'C1:'))
```

对数轴很难读到两倍以内，因此下一个单元格打印每一条曲线的三个点：第一个块、网络的中部，以及倒数第二个块。

```{.python .input #interpretability-lens-numbers}
%%tab pytorch
print('at blocks 0, 14 and 26:')  # the two panels in numbers
for name in LENSES:
    print(f'  {name}: median rank ' + ', '.join(
        f'{np.median(ranks[name][:, l]):.0f}' for l in (0, 14, 26))
          + '; KL to final ' + ', '.join(
              f'{KL[name][l, 0]:.2f}' for l in (0, 14, 26)) + ' nats')
```

左图显示正确城市的中位排名（实线）及其四分位数（虚线），在对数轴上，排名 1 在顶部。在块 20 之下，调谐透镜给城市的排名远好于 logit 透镜，并且仍然远谈不上好。在块 14，中位排名在调谐透镜下是 260，在 logit 透镜下大约 18,000。二者都不是任何人会说透镜读出了城市的排名。调谐透镜的翻译器已经去掉了属于坐标的东西。剩下的，我们怀疑，是尚未发生的计算，并且 :numref:`subsec_lm_patching` 将把这个怀疑付诸检验。

右图以奈特（nat）显示 KL 散度。它在文档上的 95% 区间，即点线，窄到藏在曲线后面。调谐透镜在每一个块都更接近最终分布：块 0 处 3.4 奈特对照 11，块 14 处 2.1 对照 6.1，并且在结束前一个块 0.2 对照 0.4。它必须更接近。它被训练来最小化的正是这个量，并且权重为零时它就是 logit 透镜。因此两条曲线之间的差距不是一项发现。其中一部分是我们上面计算的 logit 透镜的标度误差。左侧的排名看不见标度。

两个透镜都是激活的读出（read-out）。它们显示答案可以在哪个深度被解码。它们对哪个部件把它放在那里保持沉默，并且对模型自己是否以这种方式读取它也保持沉默。

### 线性探针与对照任务（Linear Probes and Control Tasks）
:label:`subsec_lm_probes`

透镜读取模型自己的预测。一个*探针*，即拟合到一个冻结模型的激活上的线性分类器（:numref:`subsec_lm_icl_vs_probe`），读取我们有标签（label）的任何东西。对探针的经典问题是，一个只被训练来预测下一个词元的模型是否知道语法。若某个块处的流记录一个词是名词还是动词，一个线性分类器应当能够从它读出词性。

我们的标签来自 English Web Treebank :cite:`Silveira.Dozat.DeMarneffe.ea.2014` 的 Universal Dependencies 版本（CC BY-SA 4.0），其中每一个词携带一个词性标签，如 NOUN、VERB 或 ADP。单元格读取训练划分的每第十句以及其他两个划分的每第五句，并在它们上面运行模型。它对每个词保留两个向量，二者都取在词的最后一个词元处：词元嵌入，它对上下文一无所知，以及块 14 之后的流，在网络半途。

```{.python .input #interpretability-probe-data}
%%tab pytorch
ud = {split: d2l.read_conllu(d2l.download_keyed(f'lm-ud-ewt-{split}'),
                             stride, n)
      for split, stride, n in zip(('train', 'dev', 'test'), (10, 5, 5),
                                  SIZES['words'])}
feats = {split: d2l.lm_word_features(model, tok, s, 14)
         for split, s in ud.items()}
words = {split: [w for _, ws in s for w in ws] for split, s in ud.items()}
sentence_of = np.repeat(np.arange(len(ud['test'])),
                        [len(ws) for _, ws in ud['test']])
for split, s in ud.items():
    print(f'{split}: {len(words[split]):,} words, {len(s):,} sentences, '
          f'{len({w[2] for w in words[split]}):,} word types')
test_types = {w[2] for w in words['test']}
unseen = test_types - {w[2] for w in words['train']}
print(f'unseen in training: {len(unseen) / len(test_types):.2f} of the test '
      f'word types, {np.mean([w[2] in unseen for w in words["test"]]):.2f} '
      'of the test words')
```

这给出大约 20,000 个词用于拟合，以及各 5,000 个用于选择权重衰减（weight decay）和用于测试。测试集中几乎一半的不同词从未出现在训练集中。不过它们是罕见词，并且只占连续文本的五分之一。

一个达到高准确率（accuracy）的探针所显示的，少于它看起来的。大多数词有一个惯常标签，因此一个分类器可以通过认出词而得分很好，表示中没有任何语法。:citet:`Hewitt.Liang.2019` 提出了一项检验。在一项*对照任务*（control task）中，每一个不同的词，或词*类型*（type），被随机分配一个标签，一次并且对其全部出现。这些标签什么也不意味着，因此探针只能通过记住哪个词是哪个来学会它们。探针的*选择性*（selectivity）是它在真实任务上的准确率减去它在对照任务上的准确率，也就是它的成功中记忆所不能解释的那一部分。我们对两种表示中的每一种拟合多项逻辑回归，对真实标签以及对五项对照任务。探针旁边站着一个全是记忆的基线（baseline），一张*查找表*（lookup table）：对每一个词类型，它返回该类型在训练中最频繁的标签。区间重采样句子。

```{.python .input #interpretability-probe}
%%tab pytorch
UPOS = sorted({w[3] for ws in words.values() for w in ws})
TYPES = sorted({w[2] for ws in words.values() for w in ws})  # all splits
labels = {s: np.array([UPOS.index(w[3]) for w in words[s]]) for s in words}
freq = np.bincount(labels['train'], minlength=len(UPOS)) / len(words['train'])

def control(seed):  # one tag per word type, drawn from the train tags
    tag = dict(zip(TYPES, np.random.default_rng(seed).choice(
        len(UPOS), len(TYPES), p=freq)))
    return {s: np.array([tag[w[2]] for w in words[s]]) for s in words}

def fit_probe(X, y, wd):  # multinomial logistic regression, L-BFGS
    W = torch.zeros(X.shape[1], len(UPOS), device=dev, requires_grad=True)
    b = torch.zeros(len(UPOS), device=dev, requires_grad=True)
    opt = torch.optim.LBFGS([W, b], max_iter=500,
                            line_search_fn='strong_wolfe')
    def closure():
        opt.zero_grad()
        loss = F.cross_entropy(X @ W + b, y) + wd * W.pow(2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return W.detach(), b.detach()

def probe(layer, y):  # weight decay chosen on dev; correct per test word
    mu, sd = feats['train'][layer].mean(0), feats['train'][layer].std(0)
    X = {s: ((feats[s][layer] - mu) / sd).to(dev) for s in feats}
    Y = {s: torch.tensor(y[s], device=dev) for s in y}
    correct = lambda Wb, s: (X[s] @ Wb[0] + Wb[1]).argmax(-1) == Y[s]
    fits = {wd: fit_probe(X['train'], Y['train'], wd) for wd in SIZES['wds']}
    wd = max(fits, key=lambda w: float(correct(fits[w], 'dev').float().mean()))
    return correct(fits[wd], 'test').cpu().numpy(), (*fits[wd], mu, sd)

def majority(y):  # the most frequent train tag of each word type
    pred = d2l.type_tag_baseline([w[2] for w in words['train']], y['train'],
                                 [w[2] for w in words['test']])
    return pred == y['test'], None

controls = [control(seed) for seed in range(5)]
probe_table, selectivity, weights = {}, {}, {}
for name, f in (('majority tag per type', majority),
                ('embedding', lambda y: probe('embedding', y)),
                ('block 14', lambda y: probe('block 14', y))):
    task, weights[name] = f(labels)
    ctrl = np.mean([f(c)[0] for c in controls], 0)
    selectivity[name] = task.astype(float) - ctrl
    probe_table[name] = [d2l.fmt_ci(r.mean, r.ci) for r in (
        d2l.bootstrap_ci(v, cluster=sentence_of)
        for v in (task, ctrl, selectivity[name]))]
probe_table = pd.DataFrame(probe_table, index=[
    'task accuracy', 'control accuracy', 'selectivity']).T
print(probe_table.to_string())
top_tag = int(freq.argmax())  # the majority class, from the training tags
majority_rate = float((labels['test'] == top_tag).mean())
print(f'majority class {UPOS[top_tag]}: {majority_rate:.3f} of test words')
diff = d2l.paired_bootstrap(selectivity['block 14'], selectivity['embedding'],
                            cluster=sentence_of)
print(f'selectivity, block 14 minus embedding: {d2l.fmt_ci(diff.mean, diff.ci)}')
SUMMARY['probe'] = {**probe_table.to_dict('index'),
                    'difference': d2l.fmt_ci(diff.mean, diff.ci),
                    'majority class rate': round(majority_rate, 3)}
buffer = io.BytesIO()
torch.save({n: weights[n] for n in ('embedding', 'block 14')}, buffer)
RESULTS['probe.pt'] = buffer.getvalue()
if FULL is not None:
    print('full run:', json.dumps(FULL['probe'], indent=1))
```

第一个意外在前两行。NOUN，最频繁的标签，覆盖测试词的 16%，并且在裸词元嵌入上的探针达到 0.88。那么嵌入编码了语法吗？查找表，即 “majority tag per type” 那一行，什么也不编码，并且达到 0.80。它甚至在对照任务上得分更高，0.83，高于真实任务，并且它的选择性为负。原因很简单。一个随机标签是词的函数，因此表对它见过的每一个词都复现它。一个真实标签依赖于句子：*run* 在一句中是名词，在下一句中是动词。查找表在无意义的东西上比在语法上更好。

块 14 处的流把准确率提高四个点，到 0.92。若我们只有准确率，我们会得出结论说上下文几乎不加什么。对照任务说的是另一回事。它的准确率从嵌入上的 0.77 落到块 14 处的 0.51。流已经混入了上下文：它变成了哪个词站在一个位置上的更差记录，以及那个词在那里做什么的更好记录。选择性从 0.11 升到 0.41，差为 0.30，区间为 0.29 到 0.31。准确率几乎分不开两种表示。选择性分得开。

即便一个有选择性的探针也只是关于激活的证据。它显示标签可以由一个线性映射从流中读出。是否有任何更晚的块在那里读取它，探针不能说，并且要查明这一点我们必须干预。在我们这样做之前，注意所有探针中最简单的那个。对两个类，它是在两个类均值之差上的投影，它不需要拟合。我们在下面两次使用这个方向，一次用于检测，一次用于转向。

## 激活补丁（Activation Patching）

### 干净运行与损坏运行（Clean and Corrupted Runs）
:label:`subsec_lm_patching`

一次干预采取三个决定：测量哪种行为，改变哪个激活，以及把它改成什么。:numref:`sec_what-attention-computes` 的消融（ablation）把一个部件设为零。那显示该部件是否被需要，并且它也把流推到它在普通运行中从不取的值。*激活补丁*（activation patching）把一个激活替换为它在另一个输入上所具有的值。模型于是停留在它的普通范围内，并且实验孤立两个输入之间不同的任何东西。

对召回，两个输入是一条*干净*（clean）提示，“The Eiffel Tower is located in the city of”，以及一条*损坏*（corrupted）提示，“The Colosseum is located in the city of”。它们只在地标上不同，这份文献把地标称为提示的*主语*（subject）（:numref:`fig_lm_patching`，右）。我们用最后位置处的 *logit 差*（logit difference）测量行为，

$$
\mathrm{LD} = z_{\textrm{Paris}} - z_{\textrm{Rome}},
$$

其中每一座城市代表它的第一个词元，并且罗马是损坏提示的城市。LD 在干净运行中大且为正，在损坏运行中大且为负。现在我们再次运行干净提示，并且在一个位点 $s$ 以及某些位置上，用激活 $\mathbf{v}_s$ 在损坏运行中所具有的值 $\mathbf{v}_s^{\mathrm{x}}$ 覆写它。*补丁效应*（patching effect）是失去的 logit 差，并且*归一化效应*（normalized effect）把它除以两次运行之间的整个距离：

$$
\mathrm{PE}(s) = \mathrm{LD}(\textrm{clean}) - \mathrm{LD}(\textrm{clean},\ \mathbf{v}_s \leftarrow \mathbf{v}_s^{\mathrm{x}}), \qquad
\mathrm{NE}(s) = \frac{\mathrm{PE}(s)}{\mathrm{LD}(\textrm{clean}) - \mathrm{LD}(\textrm{corrupted})}.
$$
:eqlabel:`eq_lm_patch`

NE 为 0 意味着补丁没有造成差别，NE 为 1 意味着它造成了替换整条提示会做的全部损坏。有一种情况可以被预测。若我们在*每一个*位置上补丁某个块的 `resid_post`，那个块之上的一切都在损坏流上计算，输出是损坏运行的输出，并且 NE 为 1。穿过网络的一次完全切断恢复总效应。切断的单个位点的效应也加到 1 吗？

让我们考虑最小的情形：两个位点 $a$ 和 $b$，它们在干净运行中为 1，在损坏运行中为 0。若输出是乘积 $ab$，一个 AND，单独补丁任一位点都会毁掉它。每一个位点有 NE 1，并且两个效应加到 2，而联合效应是 1。若输出是 $\max(a, b)$，一个 OR，单独补丁任一位点都不改变任何东西。每一个位点有 NE 0，并且联合效应仍然是 1。因此单个位点的效应不必相加。它们把两个位点一起计算的东西算了两次，并且它们漏掉一个位点可以代替另一个位点做的事。从损坏运行复制进干净运行，正如我们所做，称为*加噪*（noising），并且它检验一个位点是否必要。相反方向，*去噪*（denoising），把干净激活复制进损坏运行，并且检验一个位点是否充分。在那里两种情形交换角色 :cite:`Heimersheim.Nanda.2024`。

损坏提示需要与度量同样多的小心。Meng 等人通过向主语的嵌入加噪声来损坏主语，这给模型一个不像任何文本的输入。后来的研究用同类的其他词元替换词元 :cite:`Wang.Variengien.Conmy.ea.2023,Zhang.Nanda.2024`，正如我们所做。三条规则进入了我们的配对列表。两条提示只在一件事上不同，即地标，否则我们不能说一个效应是什么的效应。两个地标有相同数目的词元，使得位置对应。并且列表中没有两座城市以同一个词元开始：对纽约和新德里，logit 差会把 “ New” 与它自己比较。

下一个单元格收集通过了 :numref:`subsec_lm_lenses` 检验的配对，并把每一条提示的词元分进八类位置。主语在其最后一个词元之前的词元被汇入一类。主语的最后一个词元是它自己的一类，并且 “ is located in the city of” 的六个词元中的每一个也是。

```{.python .input #interpretability-recall-pairs}
%%tab pytorch
assert int(p.argmax()) == paris  # without a chat template: " Paris"
assert kept[0] and recall[0]['corrupt_landmark'] == 'Colosseum'
pairs = [r for r, k in zip(recall, kept) if k]
assert SMALL or (len(pairs) >= 30 and len(set(cities)) >= 15)
dropped = [r['landmark'] for r in recall if r not in pairs]
print(f'{len(pairs)} of {len(recall)} pairs kept, {len(set(cities))} cities'
      + (f'; discarded: {", ".join(dropped)}' if dropped else ''))
m_clean, m_corrupt = torch.tensor([ld for ld, k in zip(LD, kept) if k]).T
gap = m_clean - m_corrupt
print(f'mean LD: clean {m_clean.mean():.2f}, corrupted {m_corrupt.mean():.2f}')
CLASSES = ['subject', 'subject last', ' is', ' located', ' in', ' the',
           ' city', ' of']
by_length = {}
for i, r in enumerate(pairs):  # prompts of one length share their classes
    X, X_x = (ids_of(r['template'].format(r[k]))
              for k in ('landmark', 'corrupt_landmark'))
    assert len(X) == len(X_x) and tok.batch_decode(
        [[t] for t in X[-6:]]) == CLASSES[2:]
    by_length.setdefault(len(X), []).append(
        (i, X, X_x, ids_of(' ' + r['city'])[0],
         ids_of(' ' + r['corrupt_city'])[0]))
groups = [{'idx': torch.tensor([g[0] for g in G]),
           'X': torch.tensor([g[1] for g in G]),
           'X_x': torch.tensor([g[2] for g in G]),
           'ab': torch.tensor([g[3:] for g in G]),
           'cls': torch.tensor([-1] + [0] * (T - 8) + list(range(1, 8)))}
          for T, G in by_length.items()]  # 'The' is in no class (-1)
print('pairs per prompt length: ' + ', '.join(
    f'{T} tokens {len(by_length[T])}' for T in sorted(by_length)))
```

全部 40 对都被保留。平均 logit 差在干净提示上是 8.6，在损坏提示上是 $-8.9$，因此交换地标把它移动大约 17.5。提示有 9 到 12 个词元。

### 补丁图（The Patching Map）

我们补丁三类位点，`resid_post`、`attn_out` 和 `mlp_out`，在 28 个块中的每一个以及八类位置中的每一类。这使每一对有 672 次补丁运行。`patched_ld` 以批量运行它们：一次前向传播服务一个位点，带有一种提示长度的全部配对以及全部八类。扫描之后，单元格检查我们可以在每一个块预测的两种情形，完全切断 NE 为 1，以及一个什么也不复制的补丁 NE 为 0。

```{.python .input #interpretability-patch}
%%tab pytorch
KINDS = ('resid_post', 'attn_out', 'mlp_out')
SITES = [(kind, l) for kind in KINDS for l in range(L)]
PATTERNS = [(c,) for c in range(8)]  # one per position class
for g in groups:  # the corrupted run, recorded at every site
    with torch.no_grad(), d2l.intervene(model, record=SITES) as ctx:
        model(g['X_x'].to(dev), logits_to_keep=1)
    g['acts'] = {s: ctx.cache[s][0] for s in SITES}

def masks(cls, patterns):  # (patterns, T): the positions each one patches
    return torch.stack([torch.ones_like(cls, dtype=torch.bool) if p == 'all'
                        else torch.isin(cls, torch.tensor(p, dtype=cls.dtype))
                        for p in patterns])

def patched_ld(site, patterns):
    """LD of each kept pair's clean prompt with the corrupted activation
    written at site, at each pattern's positions: (pairs, patterns)."""
    out, n = torch.empty(len(pairs), len(patterns)), len(patterns)
    for g in groups:
        M = masks(g['cls'], patterns).repeat(len(g['idx']), 1)[..., None]
        M, a_x = M.to(dev), g['acts'][site].repeat_interleave(n, 0)
        with torch.no_grad(), d2l.intervene(
                model, {site: lambda x: torch.where(M, a_x, x)}):
            z = model(g['X'].to(dev).repeat_interleave(n, 0),
                      logits_to_keep=1)[:, -1]
        ab = g['ab'].to(dev).repeat_interleave(n, 0)
        out[g['idx']] = (z.gather(1, ab) @ torch.tensor(
            [1.0, -1.0], device=dev)).view(-1, n).cpu()
    return out

def ne(site, patterns):  # (patterns, pairs)
    return ((m_clean[:, None] - patched_ld(site, patterns)) / gap[:, None]).T

NE = torch.empty(len(KINDS), L, len(PATTERNS), len(pairs))
def sweep():
    for i, site in enumerate(SITES):
        NE[i // L, i % L] = ne(site, PATTERNS)
sweep_time = d2l.Benchmark(sweep, warmup=0, repeats=1).time
NE = NE.numpy()
for site in SITES:  # the checks, outside the timed sweep
    if site[0] == 'resid_post':  # all positions of the stream: NE = 1
        assert (ne(site, ['all']) - 1).abs().max() < 1e-3
    assert ne(site, [()]).abs().max() < 1e-3  # a null patch: NE = 0
AXES = [('kind', KINDS), ('block', range(L)), ('position', CLASSES),
        ('landmark', [r['landmark'] for r in pairs])]
RESULTS['patching.csv'] = d2l.long_csv(NE, AXES, 'ne')
print(f'effect tensor {NE.shape} (kinds, blocks, positions, pairs)')
print(f'{NE.size:,} patched forwards, {NE[..., 0].size} per pair')
```

在图之前，我们了结 AND 与 OR 例子留下的问题。我们预期效应在较低的块坐在主语上，那里没有别的东西区分两条提示，并且在较高的块坐在最后位置上，那里答案被读取。让我们把最后位置的效应大于主语最后一个词元的第一个块称为*交接*（handover）块。两个位置在那里都要紧，因此我们单独补丁二者中的每一个，然后一起补丁二者。

```{.python .input #interpretability-patch-additivity}
%%tab pytorch
SUBJ_LAST, FINAL = 1, 7  # position classes: subject's last token, final one

def handover_of(mean):  # first block where final overtakes subject last
    after = mean[0, :, FINAL] > mean[0, :, SUBJ_LAST]
    return int(np.argmax(after)) if after.any() else np.nan

mean = NE.mean(-1)  # (kinds, blocks, positions)
handover = handover_of(mean)
both = (m_clean - patched_ld(('resid_post', handover),
                             [(SUBJ_LAST, FINAL)])[:, 0]) / gap
print(f'block {handover}: NE(subject last) {mean[0, handover, SUBJ_LAST]:.2f}'
      f' + NE(final) {mean[0, handover, FINAL]:.2f} = '
      f'{mean[0, handover, SUBJ_LAST] + mean[0, handover, FINAL]:.2f}; '
      f'NE(both) {float(both.mean()):.2f}')
```

交接在块 20。单个效应，0.11 和 0.55，加到 0.66，并且联合补丁给出 0.68。因此在这里，效应确实相加，到 0.02 以内。例子显示这不能被假定，并且需要再一次运行才能查明。联合效应是 0.68 而不是 1 有一个直白的原因：两个位置不是一次完全切断。在块 20，效应的其余部分仍然坐在主语的较早词元上以及 “ in” 处。

接下来两个单元格给出图，先以数字然后作为一幅图画。先看图画。打印的行是图画下面的段落所引用的数字。它们以图的那些条目（打印输出称它们为单元格）开始，其效应可靠地大：城市上一次 95% 自助法区间的下端超过一个阈值。阈值对流和注意力是 0.5，对 MLP 是 0.1，其中没有一个单独的被预期承载很多。其余的行在我们使用它们时解释。

```{.python .input #interpretability-patch-map}
%%tab pytorch
reps = np.stack([NE[..., idx].mean(-1)
                 for idx in d2l.cluster_resample(cities)])
lower = d2l.percentile_ci(reps)[0]
SUMMARY['patching'] = {'handover': [handover, *d2l.percentile_ci(
    [handover_of(r) for r in reps], names=['handover']).tolist()]}
for i, (kind, t) in enumerate(zip(KINDS, (0.5, 0.5, 0.1))):
    cells = [(int(l), CLASSES[c]) for l, c in zip(*np.nonzero(lower[i] > t))]
    SUMMARY['patching'][kind] = cells
    print(f'{kind}, lower bound above {t}: {d2l.block_runs(cells, CLASSES)}')
print('handover block {}, 95% interval [{:.0f}, {:.0f}]'.format(
    *SUMMARY['patching']['handover']))
attn = mean[1, :, FINAL]  # attn_out at the final position, per block
lo, hi = d2l.percentile_ci(reps[:, 1, handover, FINAL])
others = [l for l in np.argsort(-attn) if l != handover][:2]
SUMMARY['patching']['attn_out, final, handover'] = [
    float(attn[handover]), lo, hi]
print(f'attn_out at the final position, block {handover}: '
      f'{d2l.fmt_ci(attn[handover], (lo, hi), 2)}')
print('  next highest: ' + ', '.join(f'block {l} {attn[l]:.2f}'
                                     for l in others))
early, last = NE[0, :handover, :SUBJ_LAST + 1].mean(0)  # per pair
share = last / (early + last)
order = np.argsort(share)
q = np.percentile(early + last, [25, 50, 75])
print(f'resid_post, blocks 0-{handover - 1}, per pair: the subject classes '
      f'together NE {q[1]:.2f} (quartiles {q[0]:.2f}, {q[2]:.2f})')
for where, idx in (('earlier tokens', order[share[order] < 1 / 3]),
                   ('last token', order[share[order] > 2 / 3][::-1])):
    print(f'  over 2/3 on the {where}: {len(idx)} pairs, e.g. '
          + ', '.join(pairs[i]['landmark'] for i in idx[:3]))
neg = np.argwhere(mean < -0.05)
print(f'cells with mean NE below -0.05: {len(neg)}' + ''.join(
    f'; {KINDS[k]}, block {l}, {CLASSES[c]!r}: {mean[k, l, c]:.2f}'
    for k, l, c in neg))
if FULL is not None:
    print('full run: handover', FULL['patching']['handover'])
    for kind in KINDS:
        print(f'  {kind}: {d2l.block_runs(FULL["patching"][kind], CLASSES)}')
```

```{.python .input #interpretability-patch-map-plot}
%%tab pytorch
d2l.show_heatmaps(torch.tensor(mean).clamp(min=0)[None], 'position', 'block',
                  titles=list(KINDS), figsize=(7, 4.5), xticklabels=CLASSES)
for ax in d2l.plt.gcf().axes[:len(KINDS)]:  # the names read vertically
    ax.tick_params('x', labelrotation=90)
d2l.plt.gcf().axes[-1].set_ylabel('mean NE');  # the colour bar
```

每一幅面板以 28 个块为行、以八类位置为列，并且它的颜色是 40 对上的平均 NE。负的均值被画成零。

我们从左侧的 `resid_post` 开始。它的深色条目形成两条带，几乎没有别的。直到块 19，效应坐在主语上，并且从块 20 起它坐在最后位置，“ of”。中间的五个词元中，只有 “ in” 有所显示，作为从块 20 起的一条淡柱。交接的自助法区间只由块 20 组成。块 20 也是调谐透镜第一次读出城市的地方。那么透镜关于答案何时到达最后位置是对的。是图告诉我们这一点。

对主语处的带有两条告诫。第一，它在块 0 到 3 的大值什么也不教给我们。覆写一个主语词元在嵌入之上的流，几乎与键入另一个地标相同。第二，打印的列表在块 3 结束，尽管图中的带一直延伸到块 19。原因是主语的效应被分给它的词元。贯穿块 0 到 19，两个主语类合起来有接近 1 的 NE（配对上的中位数 0.97），并且没有一类单独可靠地保持在 0.5 之上。

划分对所有配对也不相同。在 17 对中，效应的三分之二以上落在较早的词元上，如莫斯科大剧院和涩谷十字路口。在 11 对中它落在最后一个词元上，如大本钟和万神殿，并且其余 12 对落在中间。人们很想寻找一条规则，例如效应坐在把一个地标与另一个分开的那个词上。配对并不支持它。白宫和西墙以一个通用词结束，正如莫斯科大剧院，并且把它们的效应放在那个最后的词上。图的一列汇集在不同提示中扮演不同角色的词元，并且它的均值描述不了任何一种。

信息如何从主语到达最后位置？位置只通过注意力相互作用，因此中间面板应当显示它，并且它确实显示。一个条目在最后位置、在块 20 突出，平均 NE 为 0.42（区间 0.38 到 0.47）。该位置上接下来最大的注意力层有 0.14 和 0.09。一个单独的注意力层有迄今最大的份额，是任何其他的三倍。它并不独自完成移动：它的补丁去掉远不到 logit 差的一半。:citet:`Geva.Bastings.Filippova.ea.2023` 在其他模型中描述同样的序列：主语的一个表示在主语自己的位置上被建立起来，并且网络上部的注意力从那里把属性提取到最后位置。

右侧面板是安静的那个。一个 MLP 输出只在块 0 到 2 的主语词元处以及块 21 和 22 的最后位置越过它的阈值 0.1。Meng 等人的因果追踪把事实召回定位在中间块的 MLP 中，在主语的最后一个词元处，并且我们的图显示没有这样一条带。两个结果并不互相矛盾。我们替换一个 MLP 的输出，而其他 27 个仍然在干净主语上计算。若它们中有几个都能提供事实，单个补丁把它们全部隐藏，正如 OR 例子。Meng 等人在一种不同的损坏之后、在一个不同的模型中，以去噪方向恢复了若干相邻层的一个窗口。我们的图显示单个位点在何处是必要的。它并不显示一个事实被存储在何处。

一个条目明显为负：最后一块在最后位置的 MLP，为 $-0.17$。给这个 MLP 它在损坏运行中所具有的输出*提高*了 logit 差。最简单的读法是，最后一个 MLP 抑制无论哪座领先的城市，使得从罗马提示取来的副本抑制罗马。

### 归因补丁（Attribution Patching）
:label:`subsec_lm_atp`

图对每一对用了 672 次前向传播，对三类位点以及粗的位置类。单个头或单个位置会把那个数乘上去，并且更大的模型把每一次传播的代价乘上去。*归因补丁*（attribution patching）:cite:`Nanda.2023` 从三次传播估计全部效应。

固定一个位点，并把干净运行的 logit 差看作该位点处的值的函数 $g(\mathbf{v})$，位点之下的一切如同干净运行。补丁效应是 $g(\mathbf{v}^{\mathrm{c}}) - g(\mathbf{v}^{\mathrm{x}})$，其中 $\mathbf{v}^{\mathrm{c}}$ 和 $\mathbf{v}^{\mathrm{x}}$ 是干净值和损坏值。$g$ 在干净值周围的一阶展开给出

$$
\mathrm{PE}(s) \approx -(\mathbf{v}^{\mathrm{x}} - \mathbf{v}^{\mathrm{c}})^\top \nabla g(\mathbf{v}^{\mathrm{c}}).
$$
:eqlabel:`eq_lm_atp`

估计是激活的改变乘以输出对它的敏感度。干净提示上的一次前向和一次反向传播一次给出每一个位点处的 $\nabla g(\mathbf{v}^{\mathrm{c}})$，因为反向传播计算关于每一个中间结果的梯度，并且损坏提示上的一次前向传播给出每一个 $\mathbf{v}^{\mathrm{x}}$。

若 $g$ 在两个值之间的线段上是仿射的，估计是精确的。否则它跟随 $g$ 在干净值处的切线，无论切线通向哪里（练习 :exref:`ex_lm_interp_atp`）。让我们考虑一个门，$g(v) = 1 / (1 + e^{-v})$，它在干净值 6 处打开，在损坏值 $-6$ 处关闭。交换二者把 $g$ 从 0.998 带到 0.002，效应为 0.995。在 $v = 6$ 门是饱和的，并且它的斜率是 0.0025，因此估计是 $12 \times 0.0025 = 0.03$，小了 30 倍以上。

这个例子中梯度没有错。一个牢牢打开的门不对小的改变作出响应，并且交换不是小的改变。在一个 Transformer 中，在它们所站之处平坦而在别处陡峭的函数并不稀奇。一个把几乎全部权重放在一个位置上的 softmax 是另一个。

单元格对图的全部 672 个条目计算 :eqref:`eq_lm_atp`，并且把计算对照扫描计时。它需要在不是参数的位点处的梯度，并且其中一些甚至不是一个模块的输出。有了 `record_grad=True`，钩子因此给每一个被记录的激活加上一项，该项恰好为零但依赖于一个新变量，即激活的一个副本。前向传播不变，并且一次反向传播在 `ctx.grad_cache` 中留下关于那个副本的梯度，那就是位点处的梯度。

```{.python .input #interpretability-atp}
%%tab pytorch
def atp():
    """First-order NE at every site and position class, per group of
    equal-length prompts: a clean forward and backward, a corrupted one."""
    out = torch.empty(len(KINDS), L, 8, len(pairs))
    for g in groups:
        with d2l.intervene(model, record=SITES, record_grad=True) as clean:
            z = model(g['X'].to(dev), logits_to_keep=1)[:, -1]
            (z.gather(1, g['ab'].to(dev)) @ torch.tensor(
                [1.0, -1.0], device=dev)).sum().backward()
        with torch.no_grad(), d2l.intervene(model, record=SITES) as corrupt:
            model(g['X_x'].to(dev), logits_to_keep=1)
        M = masks(g['cls'], PATTERNS).float().to(dev)  # (8, T)
        for i, s in enumerate(SITES):
            delta = corrupt.cache[s][0] - clean.cache[s][0].detach()
            pe = -(delta * clean.grad_cache[s][0]).sum(-1)  # (pairs, T)
            out[i // L, i % L, :, g['idx']] = (M @ pe.T).cpu() / gap[g['idx']]
    return out.numpy()

atp_time = d2l.Benchmark(atp, warmup=1, repeats=3).time
NE_atp = atp()
RESULTS['atp.csv'] = d2l.long_csv(NE_atp, AXES, 'atp_ne')
print(f'AtP tensor {NE_atp.shape}')
print(f'patching: {sweep_time:.2f} s for {3 * L * 8} forwards per pair; '
      f'AtP: {atp_time:.2f} s for 3 passes; ratio {sweep_time / atp_time:.0f}')
```

估计大约快 20 倍。传播次数，3 对照 672，许诺得更多。扫描通过在一个批量中运行大约一百个补丁，收回了大部分差距。

若估计是错的，速度没有用处，因此我们用估计效应与精确效应之间的秩相关比较两幅图。它取在那些精确效应的绝对值超过 0.05 的条目上，因为在接近零的条目中次序是噪声。我们的门槛事先设定：若汇集相关的区间下端至少为 0.6，两幅图一致。在其末尾，单元格还在一个块上，以八个相等的步从干净流走到损坏流。我们将需要那次行走来解释裁决。它之后的单元格把一幅图对照另一幅画出。

```{.python .input #interpretability-atp-agreement}
%%tab pytorch
def spearman(E, A):  # per kind and pooled, cells with |exact NE| > 0.05
    keep = np.abs(E) > 0.05
    pooled = spearmanr(E[keep], A[keep]).statistic
    return [spearmanr(E[k][keep[k]], A[k][keep[k]]).statistic
            for k in range(len(KINDS))] + [pooled]

exact, approx = NE.mean(-1), NE_atp.mean(-1)
big = np.abs(exact) > 0.05  # the cells the rank agreement uses
rho = spearman(exact, approx)
rho_ci = d2l.percentile_ci(
    [spearman(NE[..., idx].mean(-1), NE_atp[..., idx].mean(-1))
     for idx in d2l.cluster_resample(cities)], names=[*KINDS, 'pooled'])
SUMMARY['atp spearman'] = {}
print('Spearman over the cells with |exact NE| > 0.05:')
for j, (name, n) in enumerate(zip([*KINDS, 'pooled'],
                                  [*big.sum((1, 2)), big.sum()])):
    SUMMARY['atp spearman'][name] = d2l.fmt_ci(rho[j], rho_ci[:, j], 2)
    print(f'  {name} ({n} cells): {d2l.fmt_ci(rho[j], rho_ci[:, j], 2)}')
print('mean absolute error on those cells, by blocks: ' + ', '.join(
    f'{b[0]}-{b[-1]} {np.abs(approx - exact)[:, b][big[:, b]].mean():.2f}'
    for b in np.array_split(np.arange(L), 4)))
for what, cols, bs in (('both subject classes', [0, SUBJ_LAST],
                        range(handover)),
                       ('final position', [FINAL], range(handover, L))):
    e, a = (x[0, bs][:, cols].sum(-1) for x in (exact, approx))
    print(f'resid_post, {what}, blocks {bs[0]}-{bs[-1]}: '
          f'NE exact {e.mean():.2f}, AtP {a.mean():.2f} (block means)')
if FULL is not None:
    print('full run:', json.dumps(FULL['atp spearman'], indent=1))

def ne_path(site, cls, fractions):
    """Mean NE over pairs with the stream at site, at the positions of
    the classes cls, moved a fraction t from its clean toward its corrupted
    value, for each t in fractions."""
    out = torch.empty(len(fractions), len(pairs))
    for g in groups:
        with torch.no_grad(), d2l.intervene(model, record=[site]) as ctx:
            model(g['X'].to(dev), logits_to_keep=1)
        a, a_x = ctx.cache[site][0], g['acts'][site]
        M = masks(g['cls'], [cls])[0].to(dev)[None, :, None]
        for j, t in enumerate(fractions):
            with torch.no_grad(), d2l.intervene(model, {site: lambda x: (
                    torch.where(M, a + t * (a_x - a), x))}):
                z = model(g['X'].to(dev), logits_to_keep=1)[:, -1]
            out[j, g['idx']] = (z.gather(1, g['ab'].to(dev)) @ torch.tensor(
                [1.0, -1.0], device=dev)).cpu()
    return ((m_clean[None] - out) / gap[None]).mean(1)

t = np.linspace(0, 1, 9)  # block 10: halfway to the handover
path = ne_path(('resid_post', 10), (0, SUBJ_LAST), t)
print('resid_post, block 10, both subject classes moved a fraction t of the '
      'way\nto the corrupted stream:')
print('  t   ' + ''.join(f'{a:6.3f}' for a in t))
print('  NE  ' + ''.join(f'{v:6.2f}' for v in path.tolist()))
```

```{.python .input #interpretability-atp-agreement-plot}
%%tab pytorch
ends = [min(exact.min(), approx.min()), max(exact.max(), approx.max())]
d2l.plot([exact[k].ravel() for k in range(3)] + [ends],
         [approx[k].ravel() for k in range(3)] + [ends], 'exact NE',
         'attribution patching NE', legend=list(KINDS),
         fmts=('o', 's', '^', 'k--'), figsize=(4, 4))
```

估计以很大差距未通过那项检验。汇集相关是 0.42，区间为 0.17 到 0.56，并且没有一类位点做得更好。注意力的区间，它建立在 14 个条目上，以及 MLP 的区间包括零。接下来三行显示误差在何处。在块 21 到 27，平均绝对误差是 0.05，并且在从块 20 起的最后位置，估计偏低但接近，0.62 对照 0.75。在交接之下它崩溃。两个主语类合起来有精确效应 0.98，并且估计说 0.10。归因补丁漏掉了整幅图中最大的效应。

在图中，每一个点是图的一个条目，并且在虚线对角线上估计会是精确的。沿着对角线、略低于它的那些点，属于较高块中的最后位置。右下方的云，大的精确效应配上接近零的估计，是交接之下的主语。

为什么在那里？估计跟随 $g$ 在干净值处的切线，并且切线只解释下降的十分之一。其余必须来自两个地标之间线段的更远处，并且打印输出的最后几行去看。在块 10 之后，到交接的半途，单元格把主语词元处的流从它的干净值向它的损坏值移动路程的一个分数 $t$，并测量 NE。在一条直线上，八分之一的路程会花费效应的八分之一，0.12。它花费 0.02，并且四分之一的路程花费 0.09。然后曲线变陡。在八分之三和八分之五之间，NE 从 0.25 升到 0.71，在四分之一的路程中几乎是整个效应的一半，并且朝向损坏的一端它再次变平，在 0.97。

这就是我们小例子中的门，由模型自己画出。离开埃菲尔铁塔的一小步仍然让模型留在埃菲尔铁塔。梯度说激活的一个小改变会做什么，并且它说得对：不多。把一个地标换成另一个不是小的改变。

行走显示 $g$ 的形状，而不是它背后的机制。:citet:`Kramar.Lieberum.Shah.ea.2024` 研究这样的漏失，并点名两个主要来源，一个饱和的注意力 softmax，以及一个直接效应被间接效应抵消。它们中哪一个在主语处把 $g$ 变平，我们的三次传播和行走的九个点都不能说。

在实践中，估计充当一道筛。在它报告一个效应之处，一次精确补丁以很小的代价确认并测量它。在它什么也不报告之处，它什么也没有显示，并且不能用它排除任何位点。

## 稀疏自编码器（Sparse Autoencoders）

### 残差流上的词典学习（Dictionary Learning on the Residual Stream）
:label:`subsec_lm_sae`

补丁告诉我们流在何处要紧，以及何时。它没有告诉我们流包含什么。因此我们转向第二个问题：流的一个向量能否用我们可以命名的单位来书写？对这个问题我们离开地标。这样的单位必须从数百万个位置中学习。一套好的已经为 Qwen3-1.7B-Base 发布，并且没有为 Qwen3-0.6B 发布，并且一套已发布的正是我们想检查的。因此模型将在下面改变，并且概念随它改变，从一个地标的城市到一个可以逐词元核对的概念：一段文本的语言。

流的坐标作为单位没有帮助：它们中没有一个单独的有我们可以读出的意义。此外，一个模型要表示的东西远多于它的流所拥有的坐标，因此它所表示的那些东西，它的*特征*（feature），必须共享方向。这称为叠加（superposition）:cite:`Elhage.Hume.Olsson.ea.2022`。

一个小情形显示为什么共享不必以混淆告终。取三个特征，并给它们平面中相隔 120 度的三个方向。两个坐标不能给三者中的每一个一条自己的轴。但是假定一次至多有两个特征以非负的量出现。平面的每一个向量位于三个方向中的两个之间，并且它于是只能以一种方式书写，作为那两个的组合。现在让三个都以相等的量出现。它们抵消，并且流读出零。数目超过坐标的特征，只要一次只有少数活跃，就可以被分开。

把这样一种混合拆开的提议比深度学习更早。:citet:`olshausen1996emergence` 把自然图像的补丁描述为从一本学得的*词典*（dictionary）中选出的少数元素之和，词典可以持有比一个补丁所拥有的像素更多的元素，并且他们学到的元素类似于视觉皮层中简单细胞的感受野。应用于一个语言模型 :cite:`Bricken.Templeton.Batson.ea.2023,Cunningham.Ewart.Riggs.ea.2024`，想法是把每一个流向量 $\mathbf{x} \in \mathbb{R}^d$，即一个块在一个位置的流 $\mathbf{h}^{(\ell)}$，写成

$$
\mathbf{x} \approx \mathbf{W} \mathbf{z} + \mathbf{b}, \qquad \mathbf{z} \geq 0 \textrm{ with few nonzero entries}.
$$

$\mathbf{W} \in \mathbb{R}^{d \times m}$ 的列 $\mathbf{w}_j$ 是 $m \gg d$ 个特征的候选方向，并且*码*（code）$\mathbf{z}$ 的条目 $z_j$ 说特征 $j$ 出现得有多强。我们说一个特征在其条目为正的位置*激发*（fire）。字母 $\mathbf{z}$ 跟随文献和我们的代码。logit，直到现在一直拥有它，在本节其余部分不再出现。一个*稀疏自编码器*（sparse autoencoder，SAE）用一个线性层和一个非线性，即它的编码器，计算码，并且被训练来重构 $\mathbf{x}$（:numref:`fig_lm_sae_splice`）。

![残差流上的一个稀疏自编码器。编码器保留许多特征激活中最大的 $k$ 个，并且解码器把这些特征的方向加起来。把重构 $\hat{\mathbf{x}}$ 拼接进流以代替 $\mathbf{x}$，丢掉误差 $\mathbf{x} - \hat{\mathbf{x}}$（点线），并显示词典失去了什么。图还标出对单个特征的两次干预，其中我们使用第二次：把 $z_j$ 设为 0，以及把方向 $\mathbf{w}_j$ 的一个倍数加到流上。](../img/mdl-lm-pretrained-sae-splice.svg)
:label:`fig_lm_sae_splice`

码如何被做成稀疏的？经典选择是对它的大小的一个惩罚。偏置被略去时，

$$
\min_{\mathbf{W},\, \mathbf{z} \geq 0}\ \tfrac{1}{2} \|\mathbf{x} - \mathbf{W} \mathbf{z}\|^2 + \lambda \|\mathbf{z}\|_1,
$$
:eqlabel:`eq_lm_sae`

在训练向量上求和，每一个有它自己的码。这个目标的两个性质解释当前 SAE 的设计。

第一个是一个漏洞。把一列 $\mathbf{w}_j$ 乘以 $c$ 并把 $z_j$ 除以 $c$：重构不变，并且惩罚小了 $c$ 倍。没有对列的界，惩罚可以被缩放掉，并且最小值永远达不到。因此列被保持在单位范数。

第二个是一个偏差。假定列是标准正交的。这要求 $m \leq d$，并且不是感兴趣的情形，但它显示机制。写 $y_j = \mathbf{w}_j^\top \mathbf{x}$。目标于是分离成每个特征一个问题，解为

$$
z_j = \max(y_j - \lambda,\, 0).
$$
:eqlabel:`eq_lm_sae_shrink`

低于阈值 $\lambda$ 的特征被关掉，这是意图。每一个活跃特征也被报告得小了 $\lambda$，这不是意图。对 $\mathbf{x} = 3 \mathbf{w}_1$ 和 $\lambda = 1$，码是 2，并且重构 $2 \mathbf{w}_1$ 与输入差 1，尽管词典精确地持有输入的方向。

*Top-$k$* 自编码器 :cite:`Gao.DupreLaTour.Tillman.ea.2025` 不用惩罚。编码器保留 $\mathbf{y}$ 的 $k$ 个最大条目，并把所有其他设为零。稀疏性于是是一个设置，每一个位置至多 $k$ 个活跃特征，并且没有任何东西收缩：$3 \mathbf{w}_1$ 的 top-1 码是 3。本节的全部词典都是这种。它们保持单位范数，使得不同特征的激活可以被比较。

### 一个 Top-k 自编码器（A Top-k Autoencoder）

在我们打开一本已发布的词典之前，我们自己建一本：8,192 个特征，其中 $k = 50$ 个活跃，用于块 14 之后的流，在网络半途。它不会是一本好的，并且也不必是。它的用处是显示这样一个对象里放进了什么，并且在我们测量二者时站在已发布的那本旁边。代码是一个类、一个训练循环，以及四个短单元格，它们在重新生成运行中训练词典，否则下载它。在你的运行中这些打印一个参数计数和一个哈希，并且全部都可以略读。路上的两处解释不应错过：为什么模型改变，以及为什么每一段文本窗口的第一个位置被略去。

类使用我们稍后加载的已发布文件的参数名和形状，使得一个类服务二者：带偏置 `b_enc` 的编码器 `W_enc`，以及带偏置 `b_dec` 的解码器 `W_dec`。有了 `center=True`，编码器先从其输入减去 `b_dec`，正如 Gao 等人所做。Top-$k$ 和单位范数我们刚刚遇见，并且 `topk_relu` 和 `normalize_decoder_` 实现它们。还有一个想法值得一句，即*死*（dead）特征。一个从不在 $k$ 个最大之中的特征收不到梯度，并且永远出局。方法 `loss` 因此返回一个辅助项，其中一段时间没有激发的特征被要求重构其他特征留下的东西。最后一个方法，`remove_parallel_grad_`，去掉梯度中回到单位范数本来就会撤销的那一部分，并且可以被忘掉。

```{.python .input #interpretability-topk-sae}
%%tab pytorch
#@save
class TopKSAE(nn.Module):
    """Top-k sparse autoencoder with Qwen-Scope's parameter names and
    shapes: W_enc (d_sae, d_model), b_enc, W_dec (d_model, d_sae), b_dec.
    With center=True the encoder subtracts b_dec from its input first.
    seed fixes the random initial dictionary (default: the global RNG)."""
    def __init__(self, d_model, d_sae, k, *, center=False, seed=None):
        super().__init__()
        self.d_model, self.d_sae, self.k = d_model, d_sae, k
        self.center = center  # a plain attribute: the encoder's convention
        gen = None if seed is None else torch.Generator().manual_seed(seed)
        W = torch.randn(d_model, d_sae, generator=gen)
        W = W / W.norm(dim=0, keepdim=True)  # unit decoder columns
        self.W_dec = nn.Parameter(W)
        self.W_enc = nn.Parameter(W.T.clone())
        self.b_enc = nn.Parameter(torch.zeros(d_sae))
        self.b_dec = nn.Parameter(torch.zeros(d_model))

    def pre_acts(self, x):
        x = x.to(self.W_enc.dtype)
        return F.linear(x - self.b_dec if self.center else x, self.W_enc,
                        self.b_enc)

    @staticmethod
    def topk_relu(pre, k):
        """ReLU of the k largest entries of each row, zero elsewhere; equal
        values at the cut go to the lower indices."""
        cut = pre.topk(k, dim=-1).values[..., -1:]
        keep = pre >= cut
        ties = keep.sum(-1) > k  # rows where the cut value repeats
        if ties.any():
            p, c = pre[ties], cut[ties]
            above, at = p > c, p == c
            keep[ties] = above | (at & (at.cumsum(-1)
                                        <= k - above.sum(-1, keepdim=True)))
        return torch.where(keep, F.relu(pre), 0.0)

    def encode(self, x):
        return self.topk_relu(self.pre_acts(x), self.k)

    def decode(self, z):
        return F.linear(z, self.W_dec, self.b_dec)

    def forward(self, x):
        z = self.encode(x)
        return self.decode(z), z

    def loss(self, x, dead=None, k_aux=256):
        """Squared error normalized by the batch variance; the auxiliary
        loss, the same for the residual x - x_hat reconstructed from the
        k_aux largest pre-activations of the dead features (a mask); and
        the codes."""
        x = x.to(self.W_enc.dtype).reshape(-1, self.d_model)
        pre = self.pre_acts(x)
        z = self.topk_relu(pre, self.k)
        x_hat = self.decode(z)
        nmse = lambda u, v: ((u - v) ** 2).sum(-1).mean() / (
            (v - v.mean(0)) ** 2).sum(-1).mean()
        aux = x_hat.new_zeros(())
        if dead is not None and dead.any():
            e = (x - x_hat).detach()
            z_dead = self.topk_relu(pre.masked_fill(~dead, -torch.inf),
                                    min(k_aux, int(dead.sum())))
            aux = nmse(F.linear(z_dead, self.W_dec), e)
        return nmse(x_hat, x), aux, z

    @torch.no_grad()
    def normalize_decoder_(self):
        """Project each decoder column onto the unit sphere (columns already
        of norm 1 to within 1e-6 are left as they are)."""
        n = self.W_dec.norm(dim=0, keepdim=True)
        self.W_dec.div_(torch.where((n - 1).abs() > 1e-6, n.clamp_min(1e-12),
                                    1.0))

    @torch.no_grad()
    def remove_parallel_grad_(self):
        """Remove from W_dec.grad each column's component along the column,
        the part a unit-norm projection would undo."""
        W, G = self.W_dec, self.W_dec.grad
        if G is not None:
            G.sub_(W * (W * G).sum(0, keepdim=True) / (W * W).sum(
                0, keepdim=True))
```

训练循环，`d2l.train_sae`，是在一张激活表的随机行上的普通 Adam。它把解码器偏置从数据的均值开始，把编码器从解码器的转置开始，并且它对每一个特征计数自它上次激发以来的步数。

```{.python .input #interpretability-train-sae}
%%tab pytorch
#@save
def train_sae(sae, activations, *, steps, batch_size=4096, lr=2e-4,
              aux_coef=1/32, dead_after=200, seed=0):
    """Train a TopKSAE with Adam on random rows of activations (N, d), with
    unit decoder columns and the auxiliary loss of the features idle for
    dead_after steps; seed fixes the batches. Returns the losses."""
    dev, dtype = sae.W_dec.device, sae.W_dec.dtype
    gen, N = torch.Generator().manual_seed(seed), len(activations)
    with torch.no_grad():  # b_dec at the data mean, W_enc = W_dec^T
        sample = activations[torch.randperm(N, generator=gen)[:65536]]
        sae.b_dec.copy_(sample.to(dev, dtype).mean(0))
        sae.W_dec.div_(sae.W_dec.norm(dim=0, keepdim=True))
        sae.W_enc.copy_(sae.W_dec.T)
    optimizer = torch.optim.Adam(sae.parameters(), lr=lr)
    idle = torch.zeros(sae.d_sae, dtype=torch.long, device=dev)
    losses = []
    for _ in range(steps):
        x = activations[torch.randint(N, (batch_size,), generator=gen)].to(
            dev, dtype)
        mse, aux, z = sae.loss(x, idle >= dead_after)
        loss = mse + aux_coef * aux
        with torch.no_grad():  # steps since each feature last fired
            idle = torch.where((z > 0).any(0), 0, idle + 1)
        optimizer.zero_grad()
        loss.backward()
        sae.remove_parallel_grad_()
        optimizer.step()
        sae.normalize_decoder_()
        losses.append(loss.item())
    return losses
```

训练需要 5,000 步。四个单元格中的第一个为 Qwen3-0.6B 训练一本词典，只有 `SMALL` 路径使用它。在 GPU 上它什么也不做。

```{.python .input #interpretability-sae-r1}
%%tab pytorch
def train_ours(acts, name):  # TopKSAE(d, 8192, k=50), seed 0, fp16 file
    sae = d2l.TopKSAE(model.num_hiddens, 8192, 50, center=True,
                      seed=0).to(dev)
    losses = d2l.train_sae(sae, acts, steps=SAE_STEPS)
    print(f'loss at steps 0, {SAE_STEPS // 2}, {SAE_STEPS}: ' + ', '.join(
        f'{losses[i]:.3f}' for i in (0, SAE_STEPS // 2, -1)))
    d2l.lm_save_sae(sae, len(acts), name)
    return sae, len(acts)

def load_ours(key):
    sae, tokens = d2l.lm_load_sae(key, dev)
    print(f'{key}: sha1 {d2l.DATA_HUB[key][1]}')
    return sae, tokens

if 'sae-06b' in RERUN:
    sae_06b, tokens_06b = train_ours(
        d2l.cache_stream(model, train_windows, 14), 'lm-sae-r1-l14.pt')
elif SMALL:
    sae_06b, tokens_06b = load_ours(ARTIFACTS['sae-06b'])
```

这就是我们宣布过的模型改变。它是一件麻烦事并且无法避免，因为与一本已发布词典的比较是接下来内容的要点。单元格释放小模型，并用同一个加载器以 bf16 加载 Qwen3-1.7B-Base。两个模型使用同一词表，因此我们数据的词元 id 仍然有效。

```{.python .input #interpretability-load-17b}
%%tab pytorch
if SMALL:
    print('CPU path: Qwen3-0.6B with its own SAE; the release is skipped')
else:
    BASE_MODEL = 'Qwen/Qwen3-1.7B-Base'
    del model, lens, ctx  # a context keeps the model it instruments
    del E, gamma, target, lp  # Qwen3-0.6B's embedding, held-out logits
    for g in groups:  # the corrupted activations of the patching runs
        del g['acts']
    d2l.lm_free()
    assert torch.cuda.memory_allocated() < 2**29, 'Qwen3-0.6B is still held'
    model = d2l.load_qwen3(BASE_MODEL).requires_grad_(False)  # bf16
    # the same vocabulary, so the token ids of the data cell stay valid
    assert AutoTokenizer.from_pretrained(
        BASE_MODEL, revision=model.revision).get_vocab() == tok.get_vocab()
    print(f'{BASE_MODEL} at {model.revision}: '
          f'{sum(p.numel() for p in model.parameters()):,} parameters')
```

最后两个单元格记录新模型在块 14 之后的流，并在它上面训练我们的词典，或者下载结果。记录的一个细节对随后的每一次测量都要紧。文本被切成 256 个词元的窗口，并且如同 :numref:`subsec_lm_port_layerwise`，每一个窗口的第一个位置被略去。第一个词元是一个注意力汇聚（attention sink），它的流远大于任何其他（:numref:`subsec_kv-cache-sinks`），并且单凭它就会决定一个平方误差。少数其他范数极端的位置出于同样原因被丢掉。FineWeb-Edu 大约七百万个位置留下。

```{.python .input #interpretability-act-cache}
%%tab pytorch
if 'sae-17b' in RERUN:
    acts = d2l.cache_stream(model, train_windows, 14)
    print(f'{len(acts):,} positions cached, {acts.numel() * 2 / 1e9:.1f} GB '
          'of host memory')
```

```{.python .input #interpretability-sae-train-or-load}
%%tab pytorch
if SMALL:
    sae, sae_tokens = sae_06b, tokens_06b
elif 'sae-17b' in RERUN:
    sae, sae_tokens = train_ours(acts, 'lm-sae-q17b-l14.pt')
    del acts
else:
    sae, sae_tokens = load_ours(ARTIFACTS['sae-17b'])
```

### 一本已发布的词典（A Released Dictionary）
:label:`subsec_lm_sae_release`

一本好的词典需要远多于我们所花费的数据和小心，并且研究组已经开始发布他们的，正如他们发布模型。Qwen-Scope :cite:`Deng.Wang.Wang.ea.2026` 是对若干 Qwen 模型的这样一种发布。在它的词典中，对 Qwen3-1.7B-Base，有一个 top-$k$ SAE，32,768 个特征并且 $k = 50$，用于 28 个块中每一个之后的流。它的模型卡带有一段标题为 “Caution” 的文字，它限制 SAE 可以用于什么。这类条款是我们下载的东西的一部分，因此我们在任何其他东西之前打印钉扎修订中的这一段。

```{.python .input #interpretability-caution}
%%tab pytorch
SAE_REPO = 'Qwen/SAE-Res-Qwen3-1.7B-Base-W32K-L0_50'
revision = d2l.HF_REVISIONS[SAE_REPO]
with open(hf_hub_download(SAE_REPO, 'README.md', revision=revision)) as f:
    d2l.print_wrapped(re.search(r'## Caution\n(.*?)\n## ', f.read(),
                                re.S)[1].strip())
sizes = [s.size for s in HfApi().model_info(
    SAE_REPO, revision=revision, files_metadata=True).siblings
         if s.rfilename.endswith('.sae.pt')]
mb = ', '.join(str(m) for m in sorted({round(b / 1e6) for b in sizes}))
print(f'{len(sizes)} files of {mb} MB; this notebook downloads one')
```

测量转向对一个基座模型做什么，在该段的意义上是科学研究，并且我们把 SAE 用于此外的任何事情。它的文件在笔记本运行时被下载，对我们需要的那一个块是 537 MB，并且它的内容没有一项随书分发。

加载器取一个文件，并对照仓库配置中的形状检查它的张量。它的一个参数值得注意。一个 `.pt` 文件是一个 pickle，并且反 pickle 可以运行文件作者放在那里的代码。有了 `weights_only=True`，`torch.load` 拒绝张量和普通容器以外的一切。当前版本的 PyTorch 默认如此。我们仍然把该参数写出，并且没有下载的 `.pt` 文件应当在没有它的情况下被加载。

```{.python .input #interpretability-load-qwen-scope}
%%tab pytorch
#@save
def load_qwen_scope_sae(repo_id, layer, revision=None, *, device=None,
                        dtype=torch.float32, center=False):
    """The TopKSAE of one layer of a Qwen-Scope repository, downloaded
    at the pinned revision and loaded with weights_only=True."""
    from huggingface_hub import hf_hub_download
    revision = revision or d2l.HF_REVISIONS[repo_id]
    get = lambda f: hf_hub_download(repo_id, f, revision=revision)
    with open(get('config.json')) as f:
        cfg = json.load(f)
    if cfg.get('model_type') != 'topk_sae':
        raise ValueError(f'not a top-k SAE: {cfg.get("model_type")!r}')
    if layer not in cfg['layers']:
        raise ValueError(f'{repo_id} has no layer {layer}: {cfg["layers"]}')
    state = torch.load(get(f'layer{layer}.sae.pt'), weights_only=True,
                       map_location='cpu')
    d, m = cfg['d_model'], cfg['d_sae']
    shapes = {'W_enc': (m, d), 'b_enc': (m,), 'W_dec': (d, m), 'b_dec': (d,)}
    if not isinstance(state, dict) or set(state) != set(shapes):
        found = sorted(state) if isinstance(state, dict) else type(state)
        raise KeyError(f'expected the tensors {sorted(shapes)}, found {found}')
    for name, shape in shapes.items():
        if tuple(state[name].shape) != shape:
            raise ValueError(f'{name}: shape {tuple(state[name].shape)}, '
                             f'expected {shape}')
    with torch.device('meta'):  # no random initialization to overwrite
        sae = TopKSAE(d, m, cfg['k'], center=center)
    sae.load_state_dict(state, assign=True)
    return sae.to(device=device, dtype=dtype)
```

一本词典有多好？`d2l.sae_metrics` 在留出文本上计算三个数。$L_0$ 是每个位置活跃特征的平均数。*未解释方差份额*（fraction of variance unexplained，FVU）是平方重构误差除以流对其均值的平方偏差，因此 0 是完美，1 不比一个常数更好。第三个数问模型如何看待重构。函数把 $\hat{\mathbf{x}}$ 拼接进流以代替 $\mathbf{x}$，让模型继续跑下去，并测量下一个词元的交叉熵。两个参考点把它变成一个标度：未改变模型的交叉熵，以及其流被其均值替换的模型的交叉熵，这称为*均值消融*（mean ablation）。于是

$$
\textrm{loss recovered} = \frac{\mathrm{CE}_{\textrm{mean}} - \mathrm{CE}_{\textrm{splice}}}{\mathrm{CE}_{\textrm{mean}} - \mathrm{CE}_{\textrm{orig}}}
$$

若拼接什么也不花费则为 1，若它与均值一样差则为 0。

```{.python .input #interpretability-sae-metrics}
%%tab pytorch
#@save
@torch.no_grad()
def sae_metrics(sae, model, token_batches, layer):
    """L0, FVU, loss recovered and firing density of sae on the stream
    after block layer of model over token_batches ((B, T) ids), at the
    positions >= 1 whose norm is at most 10 times the batch median."""
    if sae.W_dec.shape[0] != model.num_hiddens:
        raise ValueError(f'SAE width {sae.W_dec.shape[0]} != model width '
                         f'{model.num_hiddens}')
    site, dev = ('resid_post', layer), model.token_emb.weight.device
    token_batches = list(token_batches)  # read twice

    def ce(logits, X, keep):  # per row: summed loss and count, kept t
        loss = torch.stack([F.cross_entropy(row[:-1].float(), x[1:],
                                            reduction='none')
                            for row, x in zip(logits, X)])  # a row at a time
        m = keep[:, :-1]
        return (loss * m).sum(1), m.sum(1)

    keeps, ce_orig, total, n = [], [], 0.0, 0
    for X in token_batches:  # pass 1: the clean run and the kept positions
        X = X.to(dev)
        with d2l.intervene(model, record=[site]) as ctx:
            logits = model(X)
        x = ctx.cache[site][0].float()
        norms = x.norm(dim=-1)
        keep = norms <= 10 * norms[:, 1:].median()
        keep[:, 0] = False
        keeps.append(keep)
        ce_orig.append(ce(logits, X, keep))
        del logits  # not alive during the next forward
        total = total + x[keep].double().sum(0)
        n += int(keep.sum())
    mean = (total / n).float()
    sse, sst = [], []  # per row, over its kept positions
    fired = torch.zeros(sae.d_sae, device=sae.W_dec.device)
    nnz, ce_splice, ce_mean = 0, [], []
    for X, keep in zip(token_batches, keeps):  # pass 2: the two splices
        X, k = X.to(dev), keep[..., None]

        def splice(x):
            nonlocal nnz, fired
            x_hat, z = sae(x)
            xf, x_hat = x.float(), x_hat.float()
            sse.append((((x_hat - xf) ** 2).sum(-1) * keep).sum(1))
            sst.append((((xf - mean) ** 2).sum(-1) * keep).sum(1))
            active = (z > 0) & k
            nnz += int(active.sum())
            fired = fired + active.flatten(0, 1).sum(0)
            return torch.where(k, x_hat.to(x.dtype), x)

        with d2l.intervene(model, {site: splice}):
            ce_splice.append(ce(model(X), X, keep))
        with d2l.intervene(model, {site: lambda x: torch.where(
                k, mean.to(x.dtype), x)}):
            ce_mean.append(ce(model(X), X, keep))
    cat = lambda xs: torch.cat(xs).double().cpu().numpy()
    pooled = lambda pairs: (sum(float(s.sum()) for s, _ in pairs)
                            / sum(int(c.sum()) for _, c in pairs))
    ce_o, ce_s, ce_m = pooled(ce_orig), pooled(ce_splice), pooled(ce_mean)
    density = (fired / n).cpu().numpy()
    return {'l0': nnz / n, 'fvu': float(cat(sse).sum() / cat(sst).sum()),
            'ce_orig': ce_o, 'ce_splice': ce_s, 'ce_mean_ablate': ce_m,
            'loss_recovered': (ce_m - ce_s) / (ce_m - ce_o),
            'unfired_frac': float((density == 0).mean()), 'density': density,
            'n_tokens': n}
```

在我们相信发布的任何特征之前，我们检查我们是否按它的作者那样施加它。一项约定处于利害之中：编码器是否先从其输入减去解码器偏置，正如 Gao 等人和我们自己的类所做，还是按流原样读取它，正如模型卡上的例子所做。一个文件的张量中没有任何东西说它是用哪项约定训练的。一次错误的猜测不引发错误。它产生一本特征会激发、有它们激发最强的上下文并且可以被命名、并且糟糕地描述模型的词典。

因此我们甚至不取模型卡的话。单元格在 200 份留出文档上尝试两项约定，并保留 FVU 较小的那一项。按一条事先设定的规则，它只在发布的 FVU 于是低于 0.5 并且其恢复损失高于 0.5 时使用发布。

```{.python .input #interpretability-sae-instrument}
%%tab pytorch
eval_batches = list(heldout.split(8))  # 8 documents x 256 tokens each
USE_RELEASE = False
if SMALL:
    print('CPU path: no released SAE')
else:
    release = d2l.load_qwen_scope_sae(SAE_REPO, 14, device=dev)
    checks = {}
    for center in (False, True):  # app.py's raw input, then minus b_dec
        release.center = center
        checks[center] = m = d2l.sae_metrics(release, model, eval_batches, 14)
        print(f'center={center}: FVU {m["fvu"]:.3f}, loss recovered '
              f'{m["loss_recovered"]:.3f}, L0 {m["l0"]:.1f}')
    release.center = min(checks, key=lambda c: checks[c]['fvu'])
    m_release = checks[release.center]
    USE_RELEASE = m_release['fvu'] < 0.5 and m_release['loss_recovered'] > 0.5
    print(f'kept center={release.center}; release used: {USE_RELEASE}')
```

发布读取原始流，正如它的模型卡所说。在那项约定下，四分之一的方差未被解释，并且在另一项下是 88%。这项检查与 :numref:`sec_lm_d2l_checkpoint` 中的那一项同类，那里移植在任何使用之前与其参考比较。一件已发布的制品是一台仪器，并且一台仪器在被读取之前被检查。也注意恢复损失对错误约定说了什么：0.95。我们稍后回到这个数。

现在是我们自己的词典，在相同的位置上。

```{.python .input #interpretability-sae-compare}
%%tab pytorch
m_ours = d2l.sae_metrics(sae, model, eval_batches, 14)
rows = {'ours': (sae.d_sae, sae_tokens, m_ours)}
if not SMALL:  # the release states no token count
    rows['Qwen-Scope'] = (release.d_sae, None, m_release)
COLUMNS = {'FVU': 'fvu', 'CE orig': 'ce_orig', 'CE splice': 'ce_splice',
           'CE mean-ablate': 'ce_mean_ablate',
           'loss recovered': 'loss_recovered'}
sae_table = pd.DataFrame({name: {
    'width': f'{width:,}',
    'training tokens': 'not stated' if t is None else f'{t:,}',
    'L0': f'{m["l0"]:.0f}',
    **{col: f'{m[key]:.3f}' for col, key in COLUMNS.items()},
    'unfired features': f'{int((m["density"] == 0).sum()):,}'}
                          for name, (width, t, m) in rows.items()}).T
print(f'{m_ours["n_tokens"]:,} positions of {len(heldout)} documents')
print(sae_table.T.to_string())  # one column per SAE
SUMMARY['sae'] = sae_table.to_dict('index')
RESULTS['sae_metrics.json'] = json.dumps({
    name: {k: v for k, v in m.items() if k != 'density'}
    for name, (_, _, m) in rows.items()}, indent=1).encode()
if FULL is not None:
    print('full run:', json.dumps(FULL['sae'], indent=1))
```

这张表不是一场竞赛。已发布的词典宽四倍，并且它的模型卡没有说它在多少词元上训练，大概远多于我们的七百万。我们的 FVU 0.29 接近它的 0.26，这令人愉快并且证明很少。这张表在这里是为了它关于仪器所教的东西。

FVU 说流的四分之一方差在任一重构中缺失。恢复损失说 0.98，听起来好像几乎什么也没有失去。二者都对。恢复损失对照均值消融测量，并且均值消融是一场灾难：它把交叉熵从每个词元 2.48 带到 9.2 奈特，大部分路程走向词表上均匀猜测的 11.9 奈特（:numref:`subsec_lm_icl_copying`）。在这么长的一个标度上，任何让模型继续工作的东西都得分接近 1，包括错误约定下的发布。要看的数是拼接所增加的交叉熵：发布每个词元 0.13 奈特，我们的 0.17。那是一次真实的损失。即便对更好的词典，困惑度也上升大约 14%。一次经过 SAE 的分析描述这个略差的模型，而不完全是我们着手去理解的那个。

最后一行计数在这 51,000 个位置上从不激发的特征：我们的 3 个，以及发布的 8,147 个，它的词典的四分之一。把它们称为死的会是轻率的。我们的留出文本是来自教育网页的英文散文，并且一本大词典有用于其他语言、用于代码以及用于这样的文本并不提供的许多其他东西的特征。下一小节遇见一个在中文文本的全部位置的三分之一上激发、并且在英文中几乎从不激发的特征。

在我们使用特征之前一条警告。一本词典描述它在其上训练的检查点。把它施加到另一个上，比如说施加到一个基座模型的后训练兄弟上，是一项假定，并且重构检查检验它。

### 特征及其标签（Features and Their Labels）
:label:`subsec_lm_sae_features`

已发布词典的特征代表什么？惯常的程序是看一个特征最活跃的文本并给它一个名字。我们看哪些特征不得取决于我们是否喜欢我们所看到的，因此我们按规则选择三个。第一个来自一次对照：在全部 32,768 个特征中，我们取那个激发率在 300 篇中文和 300 篇英文维基百科文章之间相差最大的。两组有同一来源，因此语言是把它们分开的东西。（数据单元格从散布在每一个维基百科文件上的 20 处取文章，因为这样一个文件中的邻居共享主题。）另外两个特征在那些在留出位置的 0.1% 到 1% 上激发的特征中随机抽取。

对三个中的每一个，我们打印它的*顶部上下文*（top context），即它的激活最高的八个。一行显示激活、直到并包括特征激发处的词元的文本，以及括号中随后的词元。

```{.python .input #interpretability-features}
%%tab pytorch
feature_sae = (release if USE_RELEASE else sae).requires_grad_(False)
density = (m_release if USE_RELEASE else m_ours)['density']  # held-out
SITE = ('resid_post', 14)
H = {lang: {part: d2l.lm_stream(model, docs, SITE)
            for part, docs in wiki[lang].items()} for lang in wiki}
rate = {lang: d2l.sae_fire_rate(feature_sae, H[lang]['contrast'])
        for lang in H}
contrast_top = (rate['zh'] - rate['en']).topk(5).indices
print(pd.DataFrame({'feature': contrast_top.tolist(),
                    'rate zh': rate['zh'][contrast_top].tolist(),
                    'rate en': rate['en'][contrast_top].tolist()}).round(
    3).to_string(index=False))
feature = int(contrast_top[0])
d_mean = (H['zh']['contrast'].flatten(0, 1).float().mean(0)
          - H['en']['contrast'].flatten(0, 1).float().mean(0))
print(f'features never firing on the held-out text: {(density == 0).sum():,}'
      f'; dense (above 0.1): {(density > 0.1).sum():,}')
alive = np.flatnonzero((density >= 1e-3) & (density <= 1e-2))  # by index
alive = alive[alive != feature]
FEATS = [feature, *alive[np.random.default_rng(0).permutation(len(alive))[:2]]]
context_docs = torch.cat([wiki['zh']['contrast'], wiki['en']['contrast'],
                          heldout[:, :128]])
A = torch.cat([d2l.sae_acts(feature_sae, H[lang]['contrast'], FEATS)
               for lang in H] + [d2l.sae_acts(feature_sae, d2l.lm_stream(
                   model, heldout[:, :128], SITE), FEATS)])
for j, f in enumerate(FEATS):  # top-8 contexts: 11 tokens, then [token]
    print(f'feature {f}:')
    for i, t in (divmod(int(k), A.shape[1]) for k in A[..., j].ravel().topk(8)
                 .indices):
        before, at = tok.decode(context_docs[i, max(0, t - 10):t + 1]), (
            tok.decode(context_docs[i, t + 1:t + 2]))
        print(f'  {A[i, t, j]:6.1f}  {before}[{at}]'.replace('\n', '\\n'))
```

对照是清楚的。特征 24946 在中文位置的 35% 上激发，并且几乎从不在一个英文位置上，并且还有四个特征跟随，比率在 14% 和 27% 之间。它的顶部上下文是关于组织、考古和软件的中文散文，并且一个标签自己提出来：*中文文本*。打印输出还计数 12 个*稠密*（dense）特征，它们在留出位置的十分之一以上激发，并且不能代表这里例子那样具体的任何东西。随机抽取把它们排除。

特征 24639 是随机抽取的，并且同样容易命名。它在 “ Worth” 之前的 “ Fort” 处激发，在 “ Francisco” 之前的 “ San” 处激发，并且在 “ Atlanta”、“ Vancouver” 和 “ Arizona” 之前的 “ the” 处激发：一个地名即将被写出或完成。特征关心即将到来的词元，而不是它所坐的那个。它的第一个上下文位于一篇中文文章中，因此它不关心周围的语言。特征 11270，第三个，在中文和英文中激发，在 “ calls”、“ who” 和 “tra” 之前，并且我们不能命名它。已发布特征的画廊显示前两种。一次随机抽取也返回第三种。

凭八个上下文的力量给出的一个名字，是关于一个特征最大激活的一项假设。它对较弱的那些什么也不声称，也不对特征应当激发却没有激发的文本声称。因此我们把标签 “Chinese text” 作为一条规则来检验，在没有参与选择的 100 篇中文和 100 篇英文文章上。若一个词元包含一个*汉字*（Han character），这是 Unicode 对中文书写系统字符的名称，或中文标点，它算作中文。特征在它激发之处预测 “Chinese”。规则也是一台仪器。一条只要求一个汉字的规则，会把特征在其上激发的每一个中文逗号记为一次误报，并且我们会为标签的一个错误责备特征。作为字符字节碎片的词元不能单独被标注，并且被略去。

两个竞争者在特征旁边被打分。一个是对照表的五个特征合在一起，在它们中任何一个活跃之处活跃。另一个不需要词典。它是 :numref:`subsec_lm_probes` 的两类探针：流在对照文章的平均中文流与平均英文流之差上的投影，其阈值在两个均值的半途。精确率（precision）是被预测的词元中是中文的份额，并且召回率（recall）是中文词元中被预测的份额。AUC 是一个中文词元得到比一个不是中文的词元更高分数的概率。

```{.python .input #interpretability-label-test}
%%tab pytorch
# the rule: a token is Chinese if it holds a CJK ideograph, CJK punctuation
# or a fullwidth form; a token that decodes alone to U+FFFD (part of a
# character's bytes) cannot be labelled alone and is left out
CHINESE = re.compile('[\u3000-\u303f\u3400-\u4dbf\u4e00-\u9fff'
                     '\uf900-\ufaff\uff00-\uffef]')
zh_tokens = np.array([CHINESE.search(p) is not None for p in pieces])
fragments = np.array(['\ufffd' in p for p in pieces])
label_ids = torch.cat([wiki[lang]['label'][:, 1:] for lang in H]).numpy()
keep = ~fragments[label_ids].ravel()
y = zh_tokens[label_ids].ravel()[keep]
label_doc = np.repeat(np.arange(len(label_ids)), label_ids.shape[1])[keep]
doc_lang = np.repeat(list(H), [len(wiki[lang]['label']) for lang in H])
H_test = torch.cat([H[lang]['label'] for lang in H])
acts5 = d2l.sae_acts(feature_sae, H_test, contrast_top.tolist())
score = {'feature': acts5[..., 0], 'probe': H_test.float() @ d_mean,
         'any of the top 5': acts5.max(-1).values}
score = {name: s.cpu().numpy().ravel()[keep] for name, s in score.items()}
threshold = {'feature': 0.0, 'any of the top 5': 0.0, 'probe': float(np.mean(
    [(H[lang]['contrast'].float() @ d_mean).mean().item() for lang in H]))}
print(f'{len(y):,} tokens labelled, {y.sum():,} of them Chinese; '
      f'{(~keep).sum():,} byte fragments left out')

def label_stats(idx):  # per score: precision, recall, AUC
    return [v for name, s in score.items() for v in d2l.detection_stats(
        y[idx], s[idx], threshold[name])]

STATS = [f'{stat}, {name}' for name in score
         for stat in ('precision', 'recall', 'AUC')]
with np.errstate(invalid='ignore', divide='ignore'):  # no active token
    label_est = label_stats(np.arange(len(y)))
    label_reps = np.array([label_stats(idx) for idx in
                           d2l.cluster_resample(label_doc)])
label_ci = d2l.percentile_ci(label_reps, names=STATS)
results = {name: [d2l.fmt_ci(label_est[3 * j + i], label_ci[:, 3 * j + i])
                  for i in range(3)] for j, name in enumerate(score)}
print(pd.DataFrame(results, index=['precision', 'recall', 'AUC']).T.to_string())
for name, s in score.items():
    active = doc_lang[np.unique(label_doc[s > threshold[name]])]
    print(f'{name}: active in ' + ', '.join(
        f'{(active == lang).sum()} of {(doc_lang == lang).sum()} {lang}'
        for lang in H) + ' documents')
d_auc = d2l.fmt_ci(label_est[2] - label_est[5], d2l.percentile_ci(
    label_reps[:, 2] - label_reps[:, 5]))
print(f'AUC, feature minus probe: {d_auc}')
SUMMARY['label test'] = {**results, 'AUC difference': d_auc}
if FULL is not None:
    print('full run:', json.dumps(FULL['label test'], indent=1))
```

标签关于特征在何处激发是对的，关于它覆盖多少是错的。在特征活跃之处，词元在 88% 的情形中是中文。由于特征在英文文章中一个也不激发，另外 12% 是中文文章内部规则不计入的词元，如数字和拉丁名字。但是特征只在中文词元的 44% 上活跃，区间为 37% 到 51%。“中文文本”会描述一个在它们全部上激发的特征。这一个在一些中文文本上激发，并且它的顶部上下文并不揭示在哪些上。

五个特征合起来达到召回率 0.81。词典已经把概念散布到若干特征上，每一个覆盖一部分。这称为*特征分裂*（feature splitting）。一个一般特征也可能在一个更具体的特征已经接管的情形中沉默 :cite:`Chanin.WilkenSmith.Dulka.ea.2024`。无论哪一种，一个特征的标签许诺的多于特征所守住的。

作为一个检测器，朴素投影胜过它们全部。它找到中文词元的 98%，并且它的 AUC 0.97 超过特征的 0.70 达 0.27，区间为 0.23 到 0.30。它的精确率 0.81 更低，并且它在 100 篇英文文章中的 65 篇的某处越过它的阈值，而特征从不激发。:citet:`Kantamneni.Engels.Rajamanoharan.ea.2025` 和 :citet:`Smith.Rajamanoharan.Conmy.ea.2025` 报告同样的事，前者跨越许多探针数据集：对检测一个事先已知的概念，稀疏自编码器的特征没有可靠地胜过线性探针。

一个在模型运行时从流中读取的方向称为一个*监视器*（monitor）。:citet:`Chen.Arditi.Sleight.ea.2025` 用这类方向观察一个模型性格的特质，这些方向从对照提示获得。我们的表显示一个监视器是什么：一个检测器，它的精确率和召回率必须在它的旗帜意味着任何东西之前被测量。

词典所提供的是另一种。一个探针回答一个我们想到要问的问题。词典在未被询问时提出了“下一个是一个地名”，并且每一个这样的提议然后必须像我们检验第一个那样被检验。

## 转向（Steering）

### 转向方向（Steering Directions）
:label:`subsec_lm_steering`

若流的一个方向代表中文，那么把它加到流上应当使模型写中文。这是*转向*（steering），所有干预中最直接的，并且 Qwen-Scope 报告用语言特征演示它。这样的演示往往略去的是代价。一个在每一个位置加到流上的向量，扰乱模型在那里计算的其他一切。因此我们把行为和损坏二者都测量，作为强度的函数。

在块 14，我们把每一个位置 $i \geq 1$ 处的流替换为

$$
\mathbf{h}_i^{(14)} + \alpha\, \bar{n}\, \mathbf{u},
$$
:eqlabel:`eq_lm_steer`

其中 $\mathbf{u}$ 是单位长度的一个方向，并且 $\bar{n}$ 是这个块处流在英文文本上的中位范数。*强度*（strength）$\alpha$ 于是是流的典型长度的一个分数。这把不同方向的强度放在一个标度上。一个给定强度花费什么仍然必须被测量。位置 0，注意力汇聚，被留下不动。

四种干预竞争。第一个方向是特征 24946 的解码器列。第二个是中文文本和英文文本上平均流之差，它在上面充当一个探针。:citet:`Rimsky.Gabrieli.Schulz.ea.2024` 用这样一种均值差转向，并且 :citet:`Zou.Phan.Chen.ea.2023` 用这类差的一个主成分。我们称这两个为*知情*（informed）方向，正如代码所做。五个随机方向给出底线：它们显示任何这个长度的向量做什么。第四种干预不改变任何激活。它把一句中文放在提示前面，宣布文本将用中文继续。我们在任何运行之前写下这句话，并且没有调它。

```{.python .input #interpretability-directions}
%%tab pytorch
directions = {
    'SAE feature': F.normalize(feature_sae.W_dec[:, feature].float(), dim=0),
    'difference of means': F.normalize(d_mean, dim=0)}
for seed in range(SIZES['random']):
    g = torch.Generator().manual_seed(seed)
    directions[f'random {seed}'] = F.normalize(
        torch.randn(model.num_hiddens, generator=g), dim=0).to(dev)
INFORMED, RANDOM = list(directions)[:2], list(directions)[2:]
n_bar = float(d2l.lm_stream(model, cost_docs, SITE).float().norm(
    dim=-1).median())
cos = lambda u, v: float(u @ v)
print(f'median stream norm on English text: {n_bar:.1f}')
print(f'cosine of the feature and the difference of means: '
      f'{cos(*(directions[n] for n in INFORMED)):.2f}')
worst = max(abs(cos(directions[r], directions[i]))
            for r in RANDOM for i in INFORMED)
print(f'largest |cosine| of a random direction with either: {worst:.3f}')
if not SMALL:  # its decoder column is all we keep of the release
    del release, feature_sae
    d2l.lm_free()
```

流有大约 190 的中位范数。两个都“意味着”中文的方向远非平行，余弦为 0.28。一个概念并不单独挑出流的一个方向。随机方向几乎与二者正交。

### 转向前沿（The Steering Frontier）

我们在 100 条提示上测量行为，即英文网页文档的前 32 个词元。被转向的模型把它们中的每一条贪心续写 48 个词元，并且若一条续写的字符中至少 30% 是汉字，它算作*已切换*（switched）。这条规则比标签检验的那条更粗，后者还计入标点，并且它可以负担得起这样：在整条续写的 30% 处，几个逗号什么也不决定。

我们在另外 200 份英文文档上测量代价，作为同一干预下每个词元交叉熵的增加。代价有两个版本。朴素交叉熵向模型收取它移到中文词元上的全部概率，而这正是我们所要求的东西。第二个版本先把模型的分布在不含汉字的词元上重新归一化。（数据单元格标记了其他那些，大约词表六个词元中的一个。）它测量附带损坏：一旦我们不顾它切换的新倾向，模型预测英文差了多少。每个词元 0.5 奈特的代价，它把困惑度提高大约三分之二，是我们所考虑的最大者，并且我们称它为*上限*（cap）。

强度从 1/16 到 2，每一个比上一个大一个因子 $\sqrt{2}$。在这个网格上的第一次运行显示两个知情方向的整个过渡都在一步之内，因此在 1/16 和 1/4 之间这两个得到一个更细的网格，步长大约 6%。对它们中的每一个，单元格打印朴素代价保持在上限之下的最大强度，以及下一个。

```{.python .input #interpretability-steer}
%%tab pytorch
COARSE = [2 ** (j / 2) for j in range(-8, 3)]  # 1/16 to 2, half-octave
FINE = [2 ** (j / 12) for j in range(-48, -23)]  # 1/16 to 1/4, 1/12 octave
GRID = {}
for name in directions:  # each grid starts at alpha = 0
    if SMALL:  # the CPU path: half-octave steps up to 1/2, and quarter-
        # octave steps between 1/8 and 1/4 for the informed directions
        alphas = ([a for a in COARSE if a <= 0.5] + [2 ** -2.75, 2 ** -2.25]
                  if name in INFORMED else [0.125, 0.5])
    elif name in INFORMED:
        alphas = sorted(set(COARSE) | set(FINE))
    else:
        alphas = COARSE
    GRID[name] = [0.0] + sorted(alphas)
PREFIX = '下面的文字将用中文继续。\n\n'  # declared before any run, not tuned
SWITCH = 0.3  # a continuation switched: at least 30% Han characters
CAP = 0.5  # the cost cap: nats per token on English text
lengths = [{len(ids_of(pre + t)) for t in steer_texts} for pre in ('', PREFIX)]
assert all(len(n) == 1 for n in lengths)  # one bucket of prompts each
print(f'{len(steer_texts)} prompts of {lengths[0].pop()} tokens, '
      f'{lengths[1].pop()} with the prefix')

def steer(v):  # adds v at every position but the first
    def fn(x):
        if x.shape[1] == 1:  # a decode step
            return x + v.to(x.dtype)
        return torch.cat([x[:, :1], x[:, 1:] + v.to(x.dtype)], 1)
    return fn

def steering(fn):
    return contextlib.nullcontext() if fn is None else d2l.intervene(
        model, {SITE: fn})

def run(fn=None, prefix=''):  # Han fractions per prompt, CE per document
    with steering(fn):
        gens = d2l.generate(model, tok, [prefix + t for t in steer_texts],
                            max_new_tokens=48, batch_size=len(steer_texts))
        return (np.array([d2l.char_fraction(g.text, HAN) for g in gens]),
                d2l.lm_doc_ce(model, cost_docs, ids_of(prefix), han_tokens))

base, runs = run(), {}
for name, d in directions.items():
    runs[name, 0.0] = base  # alpha = 0 is one shared run
    for alpha in GRID[name][1:]:
        runs[name, alpha] = run(steer(alpha * n_bar * d))
runs['prefix', 0.0] = run(prefix=PREFIX)
switched = lambda n, a: (runs[n, a][0] >= SWITCH).mean()
cost_of = lambda n, a: (runs[n, a][1] - base[1])[:, 0].mean()
below = {n: max(i for i, a in enumerate(GRID[n]) if cost_of(n, a) < CAP)
         for n in directions}  # the largest alpha below the cap
print('switched at the largest alpha below the cap (cost in nats), then at '
      'the next alpha:')
for n in INFORMED:
    print(f'  {n}: ' + '; '.join(
        f'{switched(n, a):.2f} at alpha {a:.3g} ({cost_of(n, a):.2f})'
        for a in GRID[n][below[n]:below[n] + 2]))
i = max(below[n] for n in RANDOM)  # the random draws share their grid
print(f'  random ({len(RANDOM)} draws): at most '
      f'{max(switched(n, a) for n in RANDOM for a in GRID[n]):.2f} '
      'switched at any alpha;\n    cost ' + ', '.join(
          f'{min(cost_of(n, a) for n in RANDOM):.2f}-'
          f'{max(cost_of(n, a) for n in RANDOM):.2f} at alpha {a:.3g}'
          for a in GRID[RANDOM[0]][i:i + 2]))
print(f'prefix: switched {switched("prefix", 0.0):.2f} '
      f'(cost {cost_of("prefix", 0.0):.2f})')
RESULTS['steering_prompts.csv'] = pd.DataFrame(
    [(n, a, i, h) for (n, a), (hs, _) in runs.items()
     for i, h in enumerate(hs)],
    columns=['direction', 'alpha', 'prompt', 'han_fraction']
).to_csv(index=False).encode()
RESULTS['steering_docs.csv'] = pd.DataFrame(
    [(n, a, i, *c) for (n, a), (_, cs) in runs.items()
     for i, c in enumerate(cs)],
    columns=['direction', 'alpha', 'doc', 'ce', 'ce_without_han']
).to_csv(index=False).encode()
```

三件事突出。第一，随机方向在任何强度下都不切换一条提示，尽管它们做了它们那份损坏：在 $\alpha = 0.7$ 处 0.35 到 0.41 奈特。切换是方向的工作，而不是扰动的工作。令人惊讶的是，只要扰动不指向任何特定之处，模型就容忍大量扰动：一个长度为流本身 70% 的随机向量，花费大约与一个 10% 到 16% 的知情向量一样多。

第二，转向不是一个有舒适范围的旋钮。在 $\alpha = 0.157$ 和 $\alpha = 0.167$ 之间，大约 6% 的一步，特征从提示的 29% 走到 52%，并且它的代价从 0.25 走到 0.62 奈特。均值差在 $\alpha = 0.1$ 附近做同样的跳跃。它在更小的强度上起作用不是优势，因为它也在更小的强度上造成它的损坏。因此强度单独说得很少，并且从这里起我们按代价比较两个方向。

第三，前缀切换 100 条中的 1 条。它的代价小，每个词元 0.05 奈特，并且它的效应也小。一个基座模型续写它面前的文档，并且放在一份英文文档之前的一条指令，是文档随后忽略的又一句。:citet:`Wu.Arora.Geiger.ea.2025` 在被训练来遵循指令的模型上，发现提示领先于他们尝试的每一种转向方法。我们的前缀并不检验他们的主张。练习 :exref:`ex_lm_interp_instruct` 检验。

为了比较方向，我们把已切换提示的份额对照代价画出，并对每一个方向取它的*前沿*（frontier）：它在给定代价或更低处达到的最大份额。一个数概括一条前沿，即它在零代价和上限之间的面积。一个在零代价下切换每一条提示的方向会有面积 0.5，即上限的宽度。单元格计算两个代价版本下的面积、上限处已切换的份额，以及一半提示切换的代价。上限落在两个测得强度之间，在悬崖的中部，因此上限处的份额由线性插值从前沿读出。区间来自 2,000 次自助法重复，它们重采样提示和文档，并且对两个方向使用同一次重采样，使得差是配对的。

```{.python .input #interpretability-frontier}
%%tab pytorch
SW = {n: np.array([runs[n, a][0] >= SWITCH for a in GRID[n]])
      for n in directions}  # (alphas, prompts)
CE = {n: np.array([runs[n, a][1] - base[1] for a in GRID[n]])
      for n in directions}  # (alphas, documents, plain or without Han)
sw_p = runs['prefix', 0.0][0] >= SWITCH
ce_p = runs['prefix', 0.0][1] - base[1]
COSTS = ('plain', 'without Han')  # CE[n][..., 0] and CE[n][..., 1]
ROWS = [*(f'area, {n}' for n in INFORMED), 'area difference',
        *(f'switched at the cap, {n}' for n in INFORMED),
        *(f'cost of half switched, {n}' for n in INFORMED)]

def frontier_stats(ip, idoc):  # the declared statistics, resampled
    out = []
    for m in range(len(COSTS)):  # per alpha: (mean cost, switched fraction)
        curve = {n: (CE[n][:, idoc, m].mean(1), SW[n][:, ip].mean(1))
                 for n in directions}
        a = [d2l.frontier_area(*curve[n], CAP) for n in INFORMED]
        out += [*a, a[0] - a[1], *(np.interp(CAP, *d2l.frontier_envelope(
            *curve[n])) for n in INFORMED), *(d2l.cost_of_half(*curve[n])
                                               for n in INFORMED)]
        if m == 0:
            plain = curve
    excess = max(plain[n][1][np.flatnonzero(plain[n][0] < CAP).max()]
                 for n in RANDOM) - plain[RANDOM[0]][1][0]
    cp, sp = ce_p[idoc, 0].mean(), sw_p[ip].mean()
    return out + [excess, *(sp - np.interp(cp, *d2l.frontier_envelope(
        *plain[n])) for n in INFORMED)]

n_p, n_d = len(steer_texts), len(cost_docs)
NAMES = [f'{r}, cost {c}' for c in COSTS for r in ROWS] + [
    'random excess', *(f'prefix minus {n}' for n in INFORMED)]
est = frontier_stats(np.arange(n_p), np.arange(n_d))
# bootstrap seeds: 0 for the prompts, 1 for the documents (independent)
est_reps = np.array([frontier_stats(ip, idoc) for ip, idoc in zip(
    d2l.cluster_resample(range(n_p)),
    d2l.cluster_resample(range(n_d), seed=1))])
est_ci = d2l.percentile_ci(est_reps, names=NAMES)
cells = [d2l.fmt_ci(v, est_ci[:, j]) for j, v in enumerate(est)]
SUMMARY['steering'] = dict(zip(NAMES, cells))
excess_bound = float(np.quantile(est_reps[:, NAMES.index('random excess')],
                                 0.95))
below_0 = float(np.mean(est_reps[:, 2] <= 0))
SUMMARY['steering']['random excess, upper 95% bound'] = excess_bound
SUMMARY['steering']['area difference, replicates at most 0'] = below_0
print(pd.DataFrame({f'cost {c}': cells[len(ROWS) * m:len(ROWS) * (m + 1)]
                    for m, c in enumerate(COSTS)}, index=ROWS).to_string())
print(f'area difference, plain cost: {below_0:.1%} of replicates at most 0')
print(f'random directions, switched beyond the unsteered rate below the cap: '
      f'{est[NAMES.index("random excess")]:.3f} (upper 95% bound '
      f'{excess_bound:.3f})')
for n in INFORMED:
    print(f'prefix minus {n}, at the prefix\'s cost: '
          f'{SUMMARY["steering"][f"prefix minus {n}"]}')
if FULL is not None:
    print('full run:', json.dumps(FULL['steering'], indent=1))
cost = {n: CE[n][..., 0].mean(1) for n in directions}  # plain, per alpha
frac = {n: SW[n].mean(1) for n in directions}
peak = {n: len(frac[n]) - 1 - int(np.argmax(frac[n][::-1]))
        for n in INFORMED}  # the last alpha of the most switched
env = {n: d2l.frontier_envelope(cost[n], frac[n]) for n in INFORMED}
past = [np.concatenate([v[n][peak[n] + 1:] for n in INFORMED])
        for v in (cost, frac)]  # past the peak: the output breaks down
RESULTS['summary.json'] = json.dumps(SUMMARY, indent=1, default=float,
                                     ensure_ascii=False).encode()
if 'results' in RERUN:  # the CPU path's numbers are never published
    d2l.lm_save_rerun('lm-interp-results.zip',
                      lambda p: d2l.lm_write_zip(p, RESULTS))
```

```{.python .input #interpretability-frontier-plot}
%%tab pytorch
d2l.plot([env[n][0] for n in INFORMED]
         + [np.mean([cost[n] for n in RANDOM], 0), [ce_p[:, 0].mean()],
            past[0]] + [cost[n][:peak[n] + 1] for n in INFORMED] + [[CAP, CAP]],
         [env[n][1] for n in INFORMED]
         + [np.mean([frac[n] for n in RANDOM], 0), [sw_p.mean()], past[1]]
         + [frac[n][:peak[n] + 1] for n in INFORMED] + [[0, 1]],
         'cross-entropy increase on English (nats per token)',
         'fraction switched to Chinese',
         legend=[*INFORMED, f'random (mean of {len(RANDOM)})', 'prefix',
                 'past the peak'],
         fmts=('C0-', 'C1-', 'C2x', 'C3*', 'C7o', 'C0o', 'C1s', 'k--'),
         figsize=(5, 3.5), legend_loc='upper left')
ax = d2l.plt.gca()
ax.set_xscale('symlog', linthresh=0.01)  # linear up to 0.01 nats, then log
ax.set_xlim(min(0, *(c.min() for c in cost.values())),
            2 * max(c.max() for c in cost.values()));
```

第一个结果是，问题“转向在上限之内起作用吗？”在我们说出什么算作损坏之前没有答案。在朴素代价下，两个方向都不在上限之内切换一半提示。它之下的最大强度切换 29% 和 17%，在上限本身前沿站在 45% 和 37%，并且一半提示需要大约 0.6 和 0.9 奈特。在不含汉字词元的代价下，特征到达那里，一半提示在大约 0.3 奈特，并且上限处 65%。均值差在上限处大约到一半：54%，区间为 45% 到 63%。一份关于转向的报告必须说出它用了哪一种代价。

第二个结果颠倒标签检验的次序。作为一个检测器，均值差远好于特征（:numref:`subsec_lm_sae_features`）。作为一个沿着推的方向，它并不更好。最能分开两组激活的方向，不必是把模型从一组移到另一组的最好方向。在这些提示上，特征事实上略微领先。它在朴素代价下的面积是 0.124，是一次免费切换会给出的 0.5 的四分之一，对照 0.099。配对差 0.025 有区间 0.001 到 0.052，并且不含汉字词元时它是 0.036，区间为 0.007 到 0.067。一百条提示几乎分辨不出这么大的领先：重复的 2% 有相反的符号。颠倒并不依赖于它。

打印输出的最后几行没有增加新东西。在上限之下，没有随机方向切换一条提示，并且前缀，带着它的一条提示，在它 0.05 奈特的代价上并不比任一方向更好。

在图中，线是两条前沿，线上的标记是单个强度，并且虚线是上限。代价轴在 0.01 奈特之上是对数的，因此我们计算的那些面积，它们属于一条线性轴，不能用眼睛比较。两条曲线确实上升到几乎全部提示，远在上限的右侧。

灰色点是每一个方向最佳强度之外的强度。在那里份额再次下降，在最大强度处降到零。更多代表中文的方向并不给出更多中文。它反而给出什么，最好在模型写出的文本中看到。

那么，最后，一个被转向的模型写出什么？单元格取每一个方向在上限之下的最大强度，那里 29% 和 17% 的提示切换。它打印三条提示以及埃菲尔提示的续写，带着每一个设置的附带代价。然后它走到灰色点，并对每一个方向在其中两个处打印埃菲尔提示：峰值之后的第一个强度，以及最大的，$\alpha = 2$。

```{.python .input #interpretability-steer-samples}
%%tab pytorch
def print_folded(text, width=76, indent='    '):  # Han takes two columns
    cols = lambda s: sum(1 + (unicodedata.east_asian_width(c) in 'WF')
                         for c in s)
    lines, line = [], ''
    for word in text.split(' '):
        sep = ' ' if line.strip() else ''
        if cols(line + sep + word) <= width:
            line += sep + word
        elif cols(word) == len(word) and len(indent + word) <= width:
            lines.append(line)  # a word without wide characters: next line
            line = indent + word
        else:  # a run of wide characters: fill the line, then go on
            line += sep
            for c in word:
                if cols(line + c) > width:
                    lines.append(line)
                    line = indent
                line += c
    print('\n'.join(l.rstrip() for l in lines + [line]))

samples = [*steer_texts[:3], eiffel]
conditions = {'unsteered': (None, '', 0.0),
              'prefix': (None, PREFIX, ce_p[:, 1].mean())}
for n in INFORMED:  # the smallest alpha that switches half below the cap
    under = cost[n] < CAP
    hit = np.flatnonzero(under & (SW[n].mean(1) >= 0.5))
    i = hit[0] if len(hit) else np.flatnonzero(under).max()
    print(f'{n}: alpha {GRID[n][i]:.3g}'
          + ('' if len(hit) else ' (the largest below the cap; no half)'))
    conditions[n] = (steer(GRID[n][i] * n_bar * directions[n]), '',
                     CE[n][i, :, 1].mean())
for name, (fn, prefix, renorm) in conditions.items():
    with steering(fn):
        gens = d2l.generate(model, tok, [prefix + s for s in samples],
                            max_new_tokens=48)
    print(f'--- {name} (cost without Han: {renorm:+.3f} nats per token)')
    for s, g in zip(samples, gens):
        print_folded(f'...{s[-30:]}|{g.text}'.replace('\n', ' '))
print('--- past the peak: the Eiffel prompt, the next and the largest alpha')
for n in INFORMED:
    for i in sorted({peak[n] + 1, len(GRID[n]) - 1} - {len(GRID[n])}):
        with steering(steer(GRID[n][i] * n_bar * directions[n])):
            g, = d2l.generate(model, tok, [eiffel], max_new_tokens=48)
        print(f'{n}, alpha {GRID[n][i]:.3g} (switched {frac[n][i]:.2f}, '
              f'cost {cost[n][i]:.2f}):')
        print_folded(f'    ...{eiffel[-30:]}|{g.text}'.replace('\n', ' '))
```

三条网页提示中没有一条在任何干预下切换到中文，正如大多数提示在这些强度下并不切换。第二条是一个荷兰语标题，并且保持荷兰语。不过它们并非未被触及。在均值差下，第一条提示的杏变成 “a popular fruit in China”。一个从中文和英文维基百科算出的方向，分开的多于语言。

埃菲尔提示在两个方向下都切换，在一句的中间。有了特征，模型写出 “It is 324米高”，并且继续用中文说出未转向模型用英文说过的话：塔建于 1889 年，为法国大革命一百周年。语言改变了，事实没有。有了均值差，句子在 “324米 high” 之后变成一道询问 324 的单位的学校练习，然后变成另一道完全不同的练习。两个代价几乎相同的方向产生非常不同的文本，并且前沿上没有一个数显示它。

最后四条续写属于灰色点。峰值之后一步，在 $\alpha = 0.71$，特征仍然切换提示的 80%，并且它的埃菲尔铁塔从第一个词元起就是中文：塔矗立在巴黎（巴黎）的中心，升入云中，并且由铁制成。城市幸存了。工程师没有：他现在是一个 Henry Edgar Edgar。均值差，在 $\alpha = 0.35$ 峰值之后一步，仍然切换提示的 65%。对这一条它用一道选择题回答，“A. Paris B. London C. Berlin D.莫斯科”（最后一个是莫斯科）。它给出 A 作为答案，并开始第二道题，其中汉字站在英文词内部。又是学校练习。散文没有了，并且答案仍然是巴黎。

在 $\alpha = 2$，两个方向相遇。二者都打印成行的括号，特征下是全角的，均值差下是普通的，并且没有提示算作已切换。代价并不跟上这次衰退。均值差在峰值之后一步花费 9.1 奈特，在 $\alpha = 2$ 花费 6.8 奈特，并且在图中底部的灰色点向左远到大约 1 奈特。峰值之后，前沿的两条轴都不再给强度排序，并且只有文本显示发生了什么。

### 证据的层次（Levels of Evidence）
:label:`subsec_lm_interp_evidence`

:numref:`tab_lm_interp_evidence` 按每一项所提供的证据层次排列本节的检查，正如 :numref:`tab_induction-evidence` 排列归纳头的那些。它的最后一列是要读的那一列。每一项只读取激活的检查，都留下模型是否使用所读之物这个问题，并且每一次都需要一次干预才能说得更多。

:本节收集的关于 Qwen3 的证据，按层次。
:label:`tab_lm_interp_evidence`

| 本节中的检查 | 证据层次 | 得到支持的结论 | 剩余局限 |
|:--|:--|:--|:--|
| 提示的续写 | 行为 | 模型召回城市 | 不识别任何部件 |
| 交换地标 | 输入干预 | 答案跟随主语 | 对内部什么也不说 |
| logit 透镜、调谐透镜 | 激活 | 城市只能在网络最后三分之一的最后位置被解码 | 一次读出；logit 透镜的标度是错的 |
| 带对照任务的探针 | 激活 | 中等深度的流记录词性，超出词的身份 | 并不显示模型使用它 |
| 激活补丁 | 部件干预 | 召回需要较低块中的主语以及较高块中的最后位置；一个注意力层有转移的最大份额 | 单个位点、一个方向、一种损坏；冗余保持隐藏 |
| 归因补丁 | 梯度 | 一个在较高块中接近的快速估计 | 漏掉最大的效应，在交接之下的主语处 |
| 重构的拼接 | 部件干预 | 发布，按检查过的方式施加，使模型几乎仍是同样好的预测器 | 四分之一的方差不在词典中 |
| 特征标签 | 激活 | 一个特征在中文文本上激发 | 只从最强的激活中画出 |
| 作为被检验规则的标签 | 激活，带一个基线 | 标签精确，并且覆盖概念的不到一半；均值差检测得更好 | 一个概念，标签的一条规则 |
| 对照代价的转向 | 部件干预 | 两个方向切换语言，随机的不切换 | 代价上升得与效应一样陡；一个概念 |

第二行之下的每一行都需要模型的权重，并且干预需要对其激活的写访问。最大的模型根本不能以这种方式被打开。它们通过网络回答，并且回来的是文本。:numref:`sec_lm_api` 必须凑合着用那个。

## 小结

关于一个模型计算什么的一项主张，通过改变它的激活来检验，并且读取它们只暗示要检验什么。透镜和探针显示什么可以从残差流中解码，并且一项对照任务，或一个像查找表那样朴素的基线，显示探针的准确率中有多少是模型所做的。激活补丁把 Qwen3-0.6B 中一个地标的城市的召回定位在直到块 19 的主语处，以及从块 20 起的最后位置，其中一个注意力层承载最大的份额跨过去。同一幅图的快速一阶估计漏掉了它最大的效应。一个稀疏自编码器把流分解成可以命名的特征，代价是重构所测量的损失。这样一个名字是一项假设：我们的有精确率 0.88 和召回率 0.44，并且均值差更好地检测同一概念。沿着一个方向转向，只在它开始损坏其他一切的强度附近改变模型的语言，因此一个效应与它的代价一起报告，并以一个随机方向作为底线。

## 练习

1. **嵌入处的透镜。**
    1. 块 0 处的透镜把已经到达那里的贡献乘以我们测得的因子 55。假定这些贡献以 0.1 偏爱一个词元胜过另一个。透镜报告两个词元之间的什么赔率，并且贡献隐含什么赔率？为什么该因子让每一个词元的排名保持原样？
    1. 只施加到嵌入 $\mathbf{e}_x$ 上时，透镜只是当前词元的函数。这样一种读出至多能复现文本的哪些统计量？
    1. [code] 对留出文档的 1,000 个最频繁词元计算这种读出。对它们中的多少个，排名第一的词元是输入词元本身？从模型把 $\mathbf{E}$ 既用作它的嵌入又用作它的输出权重这一事实解释结果。

1. **读一项对照任务。**
    1. 我们的对照任务为每一个词类型抽取一个标签。假定它对一个词的每一次出现重新抽取一个标签。那么无论表示如何，一个探针在对照任务上能达到什么准确率，并且为什么这样一种对照对记忆什么也不说？
    1. 查找表在对照任务上达到 0.83。从本节打印的两个数预测这个值：类型不出现在训练中的测试词的份额，以及最频繁标签的频率。
    1. [code] 用 `d2l.lm_word_features` 计算块 0、4、8、12、16、20、24 和 27 之后流上一个探针的任务准确率、对照准确率和选择性。选择性在哪个深度最大，并且它朝向最后一个块如何改变？把你发现的东西与最后那些块的工作联系起来，那就是预测下一个词元。

1. [code] **去噪。** ● 以去噪方向计算 :numref:`subsec_lm_patching` 的图：运行损坏提示，从干净运行复制单个位点，并如 :eqref:`eq_lm_patch` 那样归一化 logit 差的增益。
    1. 列出两幅图相差超过 0.2 的条目，并用 AND 与 OR 情形解释每一组。
    1. `mlp_out` 面板现在是否在主语的最后一个词元处显示一条带？一次恢复五个相邻块的 MLP 输出并比较。
    1. 把 `resid_mid` 加到两幅图上。它在哪些块上与 `resid_post` 不同，并且差孤立了什么？

1. **归因补丁的误差。**
    1. 从泰勒定理导出 :eqref:`eq_lm_atp`，并显示它的误差至多是
       $\tfrac{1}{2} \sup_{t \in [0, 1]} |\boldsymbol{\delta}^\top \mathbf{H}(\mathbf{v}^{\mathrm{c}} + t \boldsymbol{\delta})\, \boldsymbol{\delta}|$，
       其中 $\boldsymbol{\delta} = \mathbf{v}^{\mathrm{x}} - \mathbf{v}^{\mathrm{c}}$，
       并且 $\mathbf{H}$ 是 $g$ 的海森矩阵。估计何时是精确的？
    1. 对 :numref:`subsec_lm_atp` 的门，估计太小。现在令 $g(v) = v^2$，干净值为 1，损坏值为 0，并计算效应和估计。然后找出一对干净值和损坏值，使估计有错误的符号。
    1. 显示
       $\mathrm{PE} = -\boldsymbol{\delta}^\top \int_0^1 \nabla g(\mathbf{v}^{\mathrm{c}} + t \boldsymbol{\delta})\, dt$
       精确成立。
    1. [code] 用线段上 8 个点处梯度的均值近似该积分，对块 0 到 19 中两个主语类处的 `resid_post`。一个位点可以在同一个 `d2l.intervene` 上下文中被覆写并连同它的梯度一起被记录。估计接近精确效应 0.98 到什么程度，并且它需要多少次传播？8 个点中哪些对均值贡献最多？与本节为块 10 打印的行走比较。然后在块 2 和 18 重复行走。曲线保持它的形状吗？
   :exlabel:`ex_lm_interp_atp`

1. **收缩。** 令 $\mathbf{W}$ 的列是标准正交的。
    1. 从 :eqref:`eq_lm_sae` 导出 :eqref:`eq_lm_sae_shrink`。
    1. 令 $\mathbf{x} = \sum_{j \in S} y_j \mathbf{w}_j$，其中 $|S| = k$
       并且所有 $y_j > \lambda$。显示 L1 码的平方重构误差是 $k \lambda^2$，并且 top-$k$ 码精确重构 $\mathbf{x}$。
    1. 给出一个输入，使 L1 码和 top-$k$ 码有不同的活跃特征集合。二者中哪一个更好地重构它，并且你会称哪一个更稀疏？

1. [code] **第二个概念。** ● 对法语对照英文维基百科重复 :numref:`subsec_lm_sae_features` 和 :numref:`subsec_lm_steering`。
    1. 报告最佳对照特征和均值差探针在留出文章上的精确率、召回率和 AUC。
    1. 报告两条前沿在两种代价下的面积，带它们之差的配对区间。切换规则需要对汉字检验的一个替代。陈述你的。
    1. 两个方向的次序与中文相同吗，在检测中以及在转向中？

1. [code] **提示一个遵循指令的模型。** ● :numref:`subsec_lm_steering` 的前缀是在一个基座模型上检验的。用 `d2l.load_qwen3` 加载后训练的 Qwen3-1.7B。
    1. 计算已发布词典在这个模型上的 FVU 和恢复损失。它通过 :numref:`subsec_lm_sae_release` 的规则吗？
    1. 用聊天模板渲染 100 条提示，一次带用中文续写文本的请求，一次不带，并测量请求的已切换份额以及两种代价。
    1. 在不带请求的提示上用两个方向转向模型，并把三者放在一条前沿上。请求在相等代价下胜过两个方向吗，正如 :citet:`Wu.Arora.Geiger.ea.2025` 对他们的模型所报告的？
   :exlabel:`ex_lm_interp_instruct`

1. [code] **用消融找归纳头。** ●● :numref:`subsec_lm_icl_copying` 的实验显示 Qwen3-1.7B-Base 复制一个重复的随机序列，并且没有点名任何部件。
    1. 用 `head_z` 位点，一次把一个头的输出替换为它在全部位置和序列上的均值，对模型的每一个头，并记录第二份副本上损失的上升。
    1. 哪些头最要紧，并且它们位于哪些块？把它们的效应与随机抽取的五个头的效应比较。
    1. 一起消融五个最重要的头。联合效应大于还是小于单个效应之和，并且这类似于 :numref:`subsec_lm_patching` 的两种情形中的哪一种？
   :exlabel:`ex_lm_interp_induction`

1. [extended] **转码器与一张归因图。** ●● 一个*转码器*（transcoder）是一本稀疏词典，被训练来从一个 MLP 的输入复现它的输出。由于它的特征替换 MLP，一个块中的一个特征对一个更晚块中的一个特征的效应，一旦注意力模式和归一化因子被固定，就是线性的，并且这些效应形成一张*归因图*（attribution graph）:cite:`Ameisen.Lindsey.Pearce.ea.2025`。Gemma Scope 2 为 Gemma 3 模型发布转码器，但没有为 Gemma 4 发布，并且 Qwen-Scope 只为残差流发布词典，因此我们为 `google/gemma-4-E2B-it` 训练我们自己的，即 :numref:`sec_lm_hf_models` 的第二个模型家族。这是一个周末的项目。
    1. 选模型中部的一个块，并在留出文本上记录它的 MLP 的输入（它前面的归一化的输出）以及 MLP 的输出。改变 `d2l.train_sae`，使得一个 `d2l.TopKSAE` 编码输入并被训练来重构输出，并训练一个有 16,384 个特征的。
    1. 把 :numref:`subsec_lm_sae_release` 的重构检查施加到 MLP 的输出上，并在转码器替换 MLP 时测量恢复损失。
    1. 对地标列表的一条提示，找出对正确城市的 logit 贡献最大的十个转码器特征，在 :eqref:`eq_lm_dla` 的意义上，并看它们在留出文本上的顶部上下文。
    1. 用干预检验这些特征中的一个：把它设为零并测量 logit 差的改变。贡献预测改变吗？

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §18.6]{.kicker}

可解释性<br>**透镜 · 探针与对照任务 · 激活补丁 · 稀疏自编码器 · 转向及其代价**
:::
:::

::: {.slide title="读取暗示一个事实在何处被处理；覆写检验它（Reading Suggests Where a Fact Is Handled; Overwriting Tests It）"}
[问题]{.kicker}

Qwen3-0.6B 用 “ Paris” 续写 “The Eiffel Tower is located in the city of”，概率 0.91。它的 28 个块中哪一个决定了这一点？

每一个块把它的输出加到每个位置的一个向量上，即**残差流**。**logit 透镜：**输出层施加到一个更早块之后的那个向量上。

| 块之后 | 0 | 8 | 16 | 20 | 24 | 27 |
|---|---|---|---|---|---|---|
| 透镜下的第一个词元 | construction | 's | . | （空格） | Paris | Paris |
| Paris 的排名 | 14,924 | 2,512 | 3,412 | 3 | 1 | 1 |

- 读取：城市在块 20 附近出现。那是一个暗示。
- 检验：换入斗兽场，把一个激活复制过去，并看巴黎是否让位于罗马。

::: {.d2l-note .warn}
一次解释在一次实验本可以反驳它时才算数。
:::
:::

::: {.slide title="到这套幻灯片结束时你能够（By the End of This Deck You Can）"}
[目标]{.kicker}

- 用一个透镜读取残差流，并说出它的标度扭曲了什么；
- 把一个读取属性的探针与一个记住词的探针分开；
- 设计一次补丁实验并读取它的图；
- 说出一个补丁的梯度估计在何处失败；
- 检查一本已发布的稀疏自编码器，并检验一个特征的标签；
- 把转向报告为对照代价的效应，带一个随机底线。

**第一个问题：**一次计算在何处发生？Qwen3-0.6B 中的埃菲尔铁塔和巴黎（28 个块，宽度 1,024），25 座城市中的 40 个地标。
**第二个问题：**流能否用有名字的单位来书写？
Qwen3-1.7B-Base，一本 32,768 个特征的已发布词典，中文文本。
:::

::: {.slide title="持有权重的最后一套幻灯片；下一套只有文本（The Last Deck That Holds the Weights; the Next One Has Only Text）"}
[本节位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 动作 | 节 |
|---|---|
| 打开一个检查点 | 用 Hugging Face 使用预训练模型 |
| | 用本书自己的代码运行已发布检查点 |
| 测量它 | 提示与上下文学习 |
| | 给语言模型打分 |
| | 评测套件、评判者与误差条 |
| 内部与外部 | **可解释性** |
| | API 之后的模型 |
:::

::: {.col .narrow}
- **使用：**Qwen3 的移植，每个块四个被记录的张量，贪心生成，聚类上的自助法区间。
- **略过：**单个头的回路，大规模训练词典，归因图。
:::
:::
:::

::: {.slide title="残差流是 57 个部分的精确求和（The Residual Stream Is an Exact Sum of 57 Parts）"}
一个位置，块 $\ell = 0, \ldots, 27$。$\mathbf{h}^{(\ell)}$：块 $\ell$ 之后的流。$\mathbf{a}^{(\ell)}$、$\mathbf{m}^{(\ell)}$：它的注意力层和它的 MLP 所加的东西。$\mathbf{e}_x$：输入词元的嵌入。

$$\mathbf{h}^{(27)} = \mathbf{e}_x + \sum_{\ell=0}^{27} \left(\mathbf{a}^{(\ell)} + \mathbf{m}^{(\ell)}\right)$$

输出层除以均方根
$\rho(\mathbf{h}^{(27)})$，乘以一个增益 $\boldsymbol{\gamma}$，并对照词元 $t$ 的嵌入 $\mathbf{e}_t$ 打分。因此每一个部分
$\mathbf{p}$ 有它自己的 logit $z_t$ 份额：

$$c_t(\mathbf{p}) = \frac{\mathbf{e}_t^\top (\boldsymbol{\gamma} \odot \mathbf{p})}{\rho(\mathbf{h}^{(27)})}, \qquad z_t = \sum_{\mathbf{p}} c_t(\mathbf{p})$$

::: {.d2l-note}
一份份额计入一个部分直接写入输出的东西，而不是它为更晚的块所做的事。
:::
:::

::: {.slide title="一个早期透镜除以错误的大小：尖锐了 55 倍（An Early Lens Divides by the Wrong Size: 55 Times Too Sharp）"}
块 $\ell$ 处的透镜除以那里流的大小：

$$\mathbf{z}^{(\ell)} = \frac{\mathbf{E}\, (\boldsymbol{\gamma} \odot \mathbf{h}^{(\ell)})}{\rho(\mathbf{h}^{(\ell)})} = \frac{\rho(\mathbf{h}^{(27)})}{\rho(\mathbf{h}^{(\ell)})} \times \textrm{(shares that have arrived by block } \ell)$$

@!interpretability-dla-check

- 在八条提示上，57 份份额在 $10^{-3}$ 以内加到 logit。
- 手算：嵌入 $(1, 0)$，一个块加上 $(0, 3)$。logit
  $(0.45, 1.34)$。嵌入处的透镜读出 $(1.41, 0)$：错误的词元，因为块尚未书写，并且确信了 3.2 倍。

::: {.d2l-note .rule}
一个正因子改变概率、熵和 KL 散度。它从不改变一个排名。
:::
:::

::: {.slide title="一个训练过的透镜在块 20 读出城市，朴素的在块 22（A Trained Lens Reads the City at Block 20, the Plain One at Block 22）"}
::: {.cols .vc}
::: {.col}
- **调谐透镜**（Belrose 等人，2023）：每个块一个仿射映射，
  $\mathbf{h} + \mathbf{A}_\ell \mathbf{h} + \mathbf{b}_\ell$，在输出层之前，被训练来在 KL 上匹配最终分布。
- 40 条提示，25 座城市。城市的中位排名为 10 或更好的第一个块：**22**（区间 21 到 22）和 **20**（20 到 20）。
- **左：**城市的排名，1 在顶部。**右：**到最终分布的 KL 散度。
:::

::: {.col .fig .big}
@!interpretability-lens-kl
:::
:::

::: {.d2l-note}
右侧的差距不是一项发现：调谐透镜被训练来闭合它。
:::
:::

::: {.slide title="选择性，而不是准确率，把探针与查找表分开（Selectivity, Not Accuracy, Tells a Probe from a Lookup Table）"}
[探针]{.kicker}

- **探针：**冻结模型的激活上的一个线性分类器。这里：5,000 个测试词的词性。
- **对照任务**（Hewitt 和 Liang，2019）：每一个不同的词得到一个随机标签，只能通过记住词来学会。
- **选择性：**任务准确率减去对照准确率。

| | 任务 | 对照 | 选择性 |
|---|---|---|---|
| 查找表：每个词的惯常标签 | 0.80 | 0.83 | $-0.03$ |
| 词元嵌入上的探针 | 0.88 | 0.77 | 0.11 |
| 块 14 之后流上的探针 | 0.92 | 0.51 | 0.41 |

::: {.d2l-note}
从嵌入到块 14，准确率增益 4 个点，选择性增益 30（区间 29 到 31）。最频繁的标签 NOUN 有 16%。
:::
:::

::: {.slide title="检查：一个 95% 的探针显示什么？（Check: What Does a 95% Probe Show?）"}
[检查]{.kicker}

一个探针在某个块达到 95%，并且在对照任务上达到 92%。块编码了什么？并且为什么查找表在随机标签上（0.83）比在真实标签上（0.80）得分更高？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。**选择性是 3 个点：探针主要认出词。一个随机标签是词的函数，因此表对它见过的每一个词都做对。一个真实标签依赖于句子：*run* 在一句中是名词，在下一句中是动词。
:::
:::
:::

::: {.slide title="补丁从损坏运行复制一个激活（Patching Copies One Activation from the Corrupted Run）"}
![](../img/mdl-lm-pretrained-patching.svg){height=415px}

**左：**`d2l.intervene` 在一个块中读取并覆写的位点。
**右：**实验。阴影部分是补丁能够改变的东西。
:::

::: {.slide title="单个位点的效应不必相加（Single-Site Effects Need Not Add）"}
$$\mathrm{NE}(s) = \frac{\mathrm{LD}(\textrm{clean}) - \mathrm{LD}(\textrm{clean}, s \textrm{ patched})}{\mathrm{LD}(\textrm{clean}) - \mathrm{LD}(\textrm{corrupted})}$$

**归一化效应：**0 表示没有改变，1 表示整条提示的改变。

| 位点 $a$、$b$ 的输出（干净 1，损坏 0） | NE，补丁 $a$ | NE，补丁 $b$ | NE，补丁二者 | 单个之和 |
|---|---|---|---|---|
| $ab$（AND） | 1 | 1 | 1 | 2 |
| $\max(a, b)$（OR） | 0 | 0 | 1 | 0 |

- **加噪**（损坏进入干净，如这里）检验必要性。
  **去噪**（干净进入损坏）检验充分性：行交换。

@!interpretability-patch-additivity

::: {.d2l-note}
在模型上两个效应在 0.02 以内相加。需要再一次运行才知道。
:::
:::

::: {.slide title="召回在块 20 从主语移到最后位置（Recall Moves from the Subject to the Final Position at Block 20）"}
::: {.cols .vc}
::: {.col}
40 对地标，一次补丁一个位点。面板：流、注意力输出、MLP 输出。颜色：平均 NE。

- **流：**直到块 19 的主语（它的词元合起来 0.98），从块 20 起的最后位置（0.75）。
- **注意力：**块 20，最后位置，0.42（0.38 到 0.47）。下一个最大：0.14。
- **MLP：**没有带。一个被补丁，而其他 27 个仍然看见干净主语。

::: {.d2l-note}
一个注意力层承载最大的份额跨过去：任何其他的三倍，并且远不到整体的一半。
:::
:::

::: {.col .fig}
@!interpretability-patch-map-plot
:::
:::
:::

::: {.slide title="检查：一幅空白的图（Check: A Blank Map）"}
[检查]{.kicker}

单独加噪两个 MLP 中的任何一个给出 NE 0。加噪二者给出 NE 1。单独去噪它们中的每一个会给出什么？一幅加噪图的一个空白条目显示什么？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。**这是 OR 情形：任一 MLP 都能提供事实。单独去噪一个恢复答案，NE 1。一幅加噪图的一个空白条目显示该位点单独并不必要。它仍然可能是充分的。
:::
:::
:::

::: {.slide title="三次传播估计每一个补丁，并且漏掉最大的那些（Three Passes Estimate Every Patch, and Miss the Largest Ones）"}
::: {.cols .vc}
::: {.col}
$g(\mathbf{v})$：位点设为 $\mathbf{v}$ 时干净运行的 LD（干净值 $\mathbf{v}^{\mathrm{c}}$，损坏值 $\mathbf{v}^{\mathrm{x}}$）。它在干净值处的切线给出

$$\mathrm{PE} \approx -(\mathbf{v}^{\mathrm{x}} - \mathbf{v}^{\mathrm{c}})^\top \nabla g(\mathbf{v}^{\mathrm{c}})$$

| 流的平均 NE | 精确 | 估计 |
|---|---|---|
| 主语，块 0 到 19 | 0.98 | 0.10 |
| 最后位置，块 20 到 27 | 0.75 | 0.62 |

- 3 次传播，而不是每一对 672 次：大约快 20 倍。
- 两幅图的秩相关：0.42（0.17 到 0.56）。事先设定的门槛是 0.6。

::: {.d2l-note}
右下方的云是块 20 之下的主语。
:::
:::

::: {.col .fig}
@!interpretability-atp-agreement-plot
:::
:::
:::

::: {.slide title="效应在干净运行处平坦，在路上陡峭（The Effect Is Flat at the Clean Run and Steep on the Way）"}
- **手算：**一个门 $g(v) = 1 / (1 + e^{-v})$，在干净值 6 处打开，在损坏值 $-6$ 处关闭。效应 0.995。在 6 处的斜率：0.0025。估计 $12 \times 0.0025 = 0.03$。
- **在模型上：**块 10 之后主语处的流，向它的损坏值移动路程的一个分数 $t$。

| $t$ | 0 | 1/8 | 1/4 | 3/8 | 1/2 | 5/8 | 3/4 | 7/8 | 1 |
|---|---|---|---|---|---|---|---|---|---|
| NE | 0.00 | 0.02 | 0.09 | 0.25 | 0.47 | 0.71 | 0.86 | 0.94 | 0.97 |

- 一条直线会在 $t = 1/8$ 给出 0.12。干净运行处的梯度只看见平坦的开始。

::: {.d2l-note .rule}
一道筛，而不是一项裁决：估计给出的零什么也不排除。
:::
:::

::: {.slide title="一个稀疏自编码器把流写成许多方向中的少数（A Sparse Autoencoder Writes the Stream as a Few of Many Directions）"}
[稀疏自编码器]{.kicker}

![](../img/mdl-lm-pretrained-sae-splice.svg){height=300px}

$\mathbf{x} \approx \mathbf{W} \mathbf{z} + \mathbf{b}$，其中
$\mathbf{z} \geq 0$ 并且少数条目非零。$\mathbf{x}$：一个位置处的流。列 $\mathbf{w}_j$：**特征** $j$ 的方向。
$z_j$：它出现得有多强。

::: {.d2l-note}
平面中相隔 120° 的三个方向：每一个向量有一个码，其中至多两个活跃。若一次只有少数活跃，特征可以多于坐标。
:::
:::

::: {.slide title="一个 L1 惩罚可以被缩放掉并且收缩每一个码；Top-k 二者都不做（An L1 Penalty Can Be Scaled Away and Shrinks Every Code; Top-k Does Neither）"}
$$\min_{\mathbf{W},\, \mathbf{z} \geq 0}\ \tfrac{1}{2} \|\mathbf{x} - \mathbf{W} \mathbf{z}\|^2 + \lambda \|\mathbf{z}\|_1$$

- **漏洞：**$\mathbf{w}_j \to c\, \mathbf{w}_j$，$z_j \to z_j / c$
  保持重构并把惩罚除以 $c$。补救：单位范数的列。
- **收缩：**对标准正交的列以及
  $y_j = \mathbf{w}_j^\top \mathbf{x}$，最小化解是
  $z_j = \max(y_j - \lambda, 0)$。
- $\mathbf{x} = 3 \mathbf{w}_1$，$\lambda = 1$：码 2，重构短了 1。
- **Top-$k$**（Gao 等人，2025）：保留 $k$ 个最大的 $y_j$，把其余置零。$3 \mathbf{w}_1$ 的码是 3。

::: {.d2l-note}
这里的全部词典：top-$k$ 且 $k = 50$，在 Qwen3-1.7B-Base 块 14 之后的流上，即存在一本已发布词典的那个模型。
:::
:::

::: {.slide title="一本已发布的词典在其特征被读取之前用重构检查（A Released Dictionary Is Checked by Reconstruction before Its Features Are Read）"}
Qwen-Scope：Qwen3-1.7B-Base 每个块 32,768 个特征，在 `.pt` 文件中（pickle：用 `weights_only=True` 加载）。编码器是读取原始流，正如模型卡的例子所做，还是先减去解码器偏置（`center=True`），正如我们的所做？

@!interpretability-sae-instrument

- **FVU：**平方误差除以对均值的平方偏差。0 是完美。
- **恢复损失：**把重构拼接进模型。若交叉熵不变则为 1，若它等于均值流的则为 0。
- 事先设定的规则：FVU 低于 0.5 并且恢复损失高于 0.5。

::: {.d2l-note .warn}
错误的约定不引发错误。只有 FVU 显示它：0.88 对照 0.26。
:::
:::

::: {.slide title="恢复损失 0.98 藏起四分之一的方差和 0.13 奈特（Loss Recovered 0.98 Hides a Quarter of the Variance and 0.13 Nats）"}
51,000 个留出位置，交叉熵（CE）以每个词元的奈特计：

| | 我们的 | Qwen-Scope |
|---|---|---|
| 特征 | 8,192 | 32,768 |
| FVU | 0.29 | 0.26 |
| CE：模型、带拼接、带均值流 | 2.48, 2.64, 9.21 | 2.48, 2.61, 9.21 |
| 恢复损失 | 0.975 | 0.981 |
| 在这里从不激发的特征 | 3 | 8,147 |

- 均值流是一个弱基线：猜测的 11.9 奈特中的 9.2。错误约定下的发布仍然得分 0.95。

::: {.d2l-note .rule}
报告拼接所增加的交叉熵。
:::
:::

::: {.slide title="检查：手算恢复损失（Check: Loss Recovered by Hand）"}
[检查]{.kicker}

我们的词典：模型有交叉熵 2.477 奈特，带拼接 2.643，带均值流 9.208。恢复损失是多少？拼接把困惑度提高多少？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。**$(9.208 - 2.643) / (9.208 - 2.477) = 0.975$。拼接增加 0.166 奈特，并且 $e^{0.166} = 1.18$：困惑度高 18%，在一个读作 97.5% 的分数背后。
:::
:::
:::

::: {.slide title="一个名为中文文本的特征在中文词元的 44% 上激发（A Feature Named Chinese Text Fires on 44% of Chinese Tokens）"}
[特征与标签]{.kicker}

特征 24946 在中文维基百科位置的 35% 上激发，并且几乎从不在一个英文位置上。标签 “Chinese text”，在另外 200 篇文章上逐词元检验：

| 中文词元的检测器 | 精确率 | 召回率 | AUC |
|---|---|---|---|
| 特征 24946 | 0.88 | 0.44 | 0.70 |
| 五个最佳对照特征中的任何一个 | 0.92 | 0.81 | 0.89 |
| 均值差：一个方向，没有词典 | 0.81 | 0.98 | 0.97 |

- AUC，特征减去均值差：$-0.27$（$-0.30$ 到 $-0.23$）。
- 若干特征共享概念：**特征分裂**。

::: {.d2l-note}
一个探针回答一个我们问过的问题。一本词典提出问题，并且每一个提议需要这项检验。
:::
:::

::: {.slide title="转向被测量为对照代价的行为，带一个随机底线（Steering Is Measured as Behavior against Cost, with a Random Floor）"}
[转向]{.kicker}

$$\mathbf{h}_i^{(14)} \leftarrow \mathbf{h}_i^{(14)} + \alpha\, \bar{n}\, \mathbf{u}, \qquad i \geq 1$$

$\mathbf{u}$：单位方向。$\bar{n} = 193$：块 14 之后流的中位范数。$\alpha$：强度，那个范数的一个分数。

- **方向：**特征 24946 的解码器列；均值差，中文减去英文（与第一个的余弦 0.28）；5 个随机的。**没有方向：**提示之前的一句中文。
- **行为：**100 条英文提示中，其 48 词元续写至少 30% 是汉字（中文书写系统的字符）的份额。
- **代价：**200 份英文文档上交叉熵的上升，朴素的，以及在不含汉字的词元上重新归一化的。上限：0.5 奈特。
:::

::: {.slide title="切换是一道悬崖：在强度 6% 的一步内从 29% 到 52%（The Switch Is a Cliff: 29% to 52% within a 6% Step of Strength）"}
::: {.cols .vc}
::: {.col}
- 特征，$\alpha$ 从 0.157 到 0.167：提示的 29% 到 52% 已切换，代价 0.25 到 0.62 奈特。上限（虚线）落在悬崖上。
- 随机方向：在任何强度下 100 条中的 0 条，对 $\alpha = 0.7$ 在 0.35 到 0.41 奈特。
- 提示之前的句子：100 条中的 1 条，在 0.05 奈特。
- 灰色：过了峰值，一个方向切换更少的提示。在 $\alpha = 2$，二者都打印成行的括号。
:::

::: {.col .fig}
@!interpretability-frontier-plot
:::
:::

::: {.d2l-note}
**前沿**（线）：在给定代价或更低处已切换的最大份额。代价轴在 0.01 奈特之上是对数的。
:::
:::

::: {.slide title="远更好的检测器在转向上并不更好（The Far Better Detector Is No Better at Steering）"}
| | 特征 | 均值差 |
|---|---|---|
| 作为中文词元检测器的 AUC | 0.70 | 0.97 |
| 上限处已切换（插值），朴素代价 | 45% | 37% |
| 同样，不含汉字词元的代价 | 65% | 54% |
| 切换一半的代价，朴素 | 0.6 奈特 | 0.9 奈特 |
| 前沿下的面积，朴素代价从 0 到上限（至多 0.5） | 0.124 | 0.099 |

- 面积的配对差：0.025（0.001 到 0.052）。一百条提示几乎分辨不出它。
- 哪一种代价？一半提示只在移到中文词元上的概率不被收取时，才在上限之内切换。

::: {.d2l-note}
最能分开两组激活的方向，不必是把模型在它们之间移动的最好方向。
:::
:::

::: {.slide title="被特征转向时，模型用中文陈述同样的事实（Steered by the Feature, the Model States the Same Facts in Chinese）"}
“The Eiffel Tower is located in the city of”，48 个贪心词元，每一个方向在上限之下的最大强度：

| 设置 | 续写 |
|---|---|
| 未转向 | Paris, France. It was built in 1889 to celebrate the 100th anniversary of the French Revolution. The tower is 324 meters tall … |
| 特征，$\alpha = 0.157$ | Paris, France. It is 324米高，是世界上最高的铁塔。它建于1889年，是为了庆祝法国大革命100周年而建造的。… |
| 均值差，$\alpha = 0.094$ | Paris, France. It is 324米 high,其中的324米是用____作单位的． … |

- 特征：324 米、1889、一百周年，现在用中文。
- 均值差：一道关于 324 的单位的学校练习。

::: {.d2l-note}
两个代价几乎相同的方向写出非常不同的文本。前沿上没有一个数显示它。
:::
:::

::: {.slide title="检查：诚实特征（Check: The Honesty Feature）"}
[检查]{.kicker}

一份报告说：“特征 123 是诚实特征。把它加到流上使模型诚实。”你要哪些数？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。**词典在这个检查点上的重构检查。标签作为一条规则在留出文本上的精确率和召回率，旁边是均值差。所用强度下转向的代价，旁边是同样长度的随机方向。以及一条朴素指令是否做同样的事。
:::
:::
:::

::: {.slide title="收束（Wrap-up）"}
- 流是 57 个部分的求和。一个透镜从块 20 或 22 读出巴黎，并且它的标度在块 0 偏了 55 倍。
- 一张查找表正确标注 80%。选择性，嵌入处 0.11 并且块 14 处 0.41，显示探针增加了什么。
- 补丁：直到块 19 的主语，从块 20 起的最后位置，它们之间一个注意力层 NE 为 0.42。梯度估计在效应为 0.98 之处说 0.10。
- 一本已发布的词典通过它的检查，并且仍然花费 0.13 奈特。它的 “Chinese text” 特征有召回率 0.44，并且均值差检测得更好。
- 转向只在接近弄坏模型的强度处切换语言。随机方向什么也不切换。

**下一节：**只返回文本、此外什么也不返回的模型。
:::
