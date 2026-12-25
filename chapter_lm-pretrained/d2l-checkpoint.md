# 用本书自己的代码运行已发布检查点（A Released Checkpoint in the Book's Own Code）
:label:`sec_lm_d2l_checkpoint`

当我们把 GPT-2 加载进自己的 `GPT` 类时，两项检查让我们满意：模型（model）给一个英文句子一个看起来合理的概率（probability），并且它写出流畅文本（:numref:`subsec_gpt-loading`）。我们没有要求更严的东西。在 :numref:`sec_lm_hf_models` 中，Transformers 库随后为我们运行了一个当前模型，我们信任它的建模代码。这样一个模型也能在我们自己写的代码里运行吗？若它运行了，我们如何知道它运行得*正确*：与什么相同，精确到哪一位？

在独立实现里运行已发布权重，称为*移植*（porting）。推理（inference）引擎和从零重写 :cite:`Raschka.2024` 对它们支持的每一种架构都这样做。一次移植有两部分。第一部分是一份清单，列出已发布块与我们已经有的块之间的差别。对我们的例子 Qwen3-0.6B :cite:`Yang.Li.Yang.ea.2025`，清单很短：更宽的注意力头（attention head）、查询（query）和键（key）的归一化、旋转位置的另一种约定，以及几个常数。第二部分是与*参考实现*（reference implementation）的比较，即权重发布时所带的代码，这里是 Transformers。比较应当紧到舍入所允许的程度，而不更紧：两个正确程序不会一致到最后一位，而一个错误程序也很可能一致到第三位数字。

第二部分才是细心所在。后面各章会在本节的代码里微调、量化（quantize）、服务并拆开这一家族的模型。一个把 logit 移动百分之零点几的错误常数，不会在一段文本样本里显现，但它会移动建立在该模型上的每一次测量。在本节中，我们把 Qwen3-0.6B 写成 `d2l.GPT` 的子类，映射它的权重，并在 logit、它所生成的文本，以及逐层上，把结果与 Transformers 相比较。我们移植 Qwen3 而不是上一节的 Qwen3.5，因为 Qwen3.5 把注意力层与 :numref:`chap_modern_rnn` 的线性循环混在一起；:numref:`sec_lm_hybrids_at_scale` 移植那些。本节以一个移植缺陷结束：半精度（half precision）logit 的比较会接受它，尽管半精度正是权重被运送并且通常被运行的精度。只想使用模型的读者，可以在权重加载之后、:numref:`subsec_lm_port_name_map` 结束时停下。加载后的模型能否被信任，是更长的后半的主题。

```{.python .input #d2l-checkpoint-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #d2l-checkpoint-imports-extra}
%%tab pytorch
import collections
import gc
import huggingface_hub
import itertools
import json
import os
import sys
import transformers
from safetensors.torch import load_file
```

下面每一次比较都运行在同样的固定输入上，它们以词元（token）编号存在一个文件里，下一个单元格注册该文件。

```{.python .input #d2l-checkpoint-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-qwen3-port-prompts-v1'] = (
    d2l.LM_DATA_URL + 'lm-qwen3-port-prompts-v1.json',
    'b5840fad4ad3d8d1897c12d522def18f6eb8fa06')
```

文件装着 32 条 64 词元的提示（prompt）和一条 4,096 词元的提示。短提示分成八组、每组四条：英文散文、Python 代码、中文、LaTeX、算术行、另外四种语言、32 个随机词元后接它们自己的重复（模型只能靠复制来续写），以及由聊天模板（chat template）渲染的问题。一个只对稀有词元出错、或只在一轮聊天里出错的移植，不应因为缺少这类输入而通过。没有 GPU 时，笔记本缩小到三条 32 词元的提示。

```{.python .input #d2l-checkpoint-setup}
%%tab pytorch
QWEN, QWEN_17B_BASE, QWEN_8B = (
    'Qwen/Qwen3-0.6B', 'Qwen/Qwen3-1.7B-Base', 'Qwen/Qwen3-8B')
device = d2l.try_gpu()
SMALL = device.type == 'cpu'  # no GPU: 3 prompts of 32 tokens
# A job given a GPU (CUDA_VISIBLE_DEVICES set) must not fall back to SMALL
assert not (SMALL and os.environ.get('CUDA_VISIBLE_DEVICES')), (
    'a GPU is assigned, but PyTorch sees none')
# The tolerance rule below assumes IEEE fp32 matrix products (no TF32),
# which is PyTorch's default
assert torch.get_float32_matmul_precision() == 'highest'
transformers.logging.set_verbosity_error()  # no notices or progress bars
transformers.logging.disable_progress_bar()
huggingface_hub.utils.disable_progress_bars()
huggingface_hub.utils.logging.set_verbosity_error()
with open(d2l.download('lm-qwen3-port-prompts-v1',
                       os.path.join('..', 'data', 'lm'))) as f:
    prompts = json.load(f)
ids = torch.tensor(prompts['ids'])  # (32, 64): 8 categories of 4 prompts
texts = prompts['texts']  # the 28 prompts that are text (not random ids)
long_ids = torch.tensor(prompts['long']['ids'])
if SMALL:  # the first prompt of three categories, cut to 32 tokens
    rows = [0, 4, 8]
    texts = [texts[prompts['text_rows'].index(r)] for r in rows]
    ids, long_ids = ids[rows, :32], None
NEW_TOKENS = 16 if SMALL else 64  # generated per prompt
print(f'{len(ids)} prompts of {ids.shape[1]} tokens, {len(texts)} of them '
      f'as text; long prompt: '
      f'{"none" if long_ids is None else f"{len(long_ids):,} tokens"}')
```

## 把 Qwen3 块当作一份差异（The Qwen3 Block as a Diff）
:label:`subsec_lm_port_recipe_gaps`

:numref:`tab_modern-recipe` 用其配料描述 Qwen3：分组查询注意力（grouped-query attention）、每个子层之前的均方根归一化（RMSNorm）、查询–键归一化（QK-Norm）、旋转位置编码（RoPE），以及 SwiGLU 前馈网络（feed-forward network, FFN）。除 QK-Norm 外，`d2l.GPT` 全都有。然而一份配料清单并不给出形状，而检查点（checkpoint）只有在每一个形状都吻合时才能加载。

### 与本书 GPT 的差别（Differences from the Book's GPT）

我们用 Qwen3-0.6B 的宽度构建本书的 `GPT`（28 个宽度 1,024 的块，16 个查询头和 8 个键值头），并把它的张量放到已发布文件的张量旁边。为此不下载权重，也不分配内存。模型建在 PyTorch 的 meta 设备上，它记录形状而不持有数据（:numref:`subsec_count_without_alloc`），:numref:`sec_lm_hf_models` 的 `d2l.safetensors_header` 从文件头部读取名称和形状。

```{.python .input #d2l-checkpoint-recipe-diff}
%%tab pytorch
with torch.device('meta'):  # shapes only: no memory is allocated
    gpt_meta = d2l.GPT(151936, num_hiddens=1024, num_heads=16, num_blks=28,
                       num_kv_heads=8)
gpt_shapes = {k: tuple(v.shape) for k, v in gpt_meta.state_dict().items()}
header = d2l.safetensors_header(QWEN)  # name -> (shape, dtype)
roles = [('query, key, value', ['attention.W_qkv'],
          ['self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj']),
         ('attention output', ['attention.W_o'], ['self_attn.o_proj']),
         ('query, key norms', [], ['self_attn.q_norm', 'self_attn.k_norm']),
         ('FFN gate', ['ffn.W_g'], ['mlp.gate_proj']),
         ('FFN up', ['ffn.W_1'], ['mlp.up_proj']),
         ('FFN down', ['ffn.W_2'], ['mlp.down_proj']),
         ('norms', ['norm1', 'norm2'],
          ['input_layernorm', 'post_attention_layernorm'])]
print(f'{"role":19}{"d2l.GPT":21}Qwen3-0.6B (layer 0)')
for role, gpt_names, qwen_names in roles:
    left = [f'{n.split(".")[-1]} {gpt_shapes[f"blks.0.{n}.weight"]}'
            for n in gpt_names] or ['(no counterpart)']
    right = [f'{n.split(".")[-1]} {header[f"model.layers.0.{n}.weight"][0]}'
             for n in qwen_names]
    for i, (a, b) in enumerate(itertools.zip_longest(left, right,
                                                     fillvalue='')):
        print(f'{role if i == 0 else "":19}{a:21}{b}')
```

形状读作（输出，输入），只有两个块归一化吻合。第一行看起来像匹配，其实不是。我们的 `W_qkv` 的 2,048 行是三个矩阵叠在一起：查询 1,024 行，键和值各 512 行，它们的 8 个头宽度为 64。在已发布文件里，仅查询就填满 2,048 行，是模型宽度的两倍，因为 16 个头各自宽度为 128，而我们的是 64。输出投影 `o_proj` 出于同样原因读取 2,048 列。键和值（value）有各自的矩阵，各 1,024 行。两个长度为 128 的增益向量 `q_norm` 和 `k_norm` 没有对应物：它们是 :numref:`subsec_qk-norm` 的 QK-Norm，我们的块把它留给了一道练习。前馈网络宽度为 3,072，是模型宽度的三倍。我们的 SwiGLU 取宽度的八分之三，四舍五入为 2,731。

其他差别是形状揭示不了的设置。有些是配置文件的字段：RoPE 基、范数的 $\epsilon$，以及输出层是否与嵌入绑定。有两项只能从参考实现的源码得知：QK-Norm 施加在何处，以及 RoPE 把哪些坐标一起旋转。:numref:`tab_lm_qwen3_gaps` 列出这两类。这里 $d$ 是模型宽度，$H$ 是查询头数，$d_h$ 是一个头的宽度，$\theta$ 是 RoPE 频率 $\omega_i = \theta^{-2i/d_h}$ 的基。

:Qwen3-0.6B 与在相同宽度、深度和头数下构建的 `d2l.GPT` 不同的设置。最后一行在 Qwen3 家族内部也不同。
:label:`tab_lm_qwen3_gaps`

| 设置 | `d2l.GPT` | Qwen3-0.6B |
|:--|:--|:--|
| 头宽度 $d_h$ | $d/H = 64$ | 128 |
| 查询宽度 $H d_h$ | 1,024 | 2,048 |
| 投影 | 一个融合的 `W_qkv` | `q_proj`、`k_proj`、`v_proj` |
| QK-Norm | 无 | 每个头一个 RMSNorm，在 RoPE 之前 |
| RoPE 基 $\theta$ | $10^4$ | $10^6$ |
| RoPE 坐标对 | $(2i, 2i+1)$ | $(i, i + d_h/2)$ |
| 前馈宽度 | $\mathrm{round}(8d/3) = 2{,}731$ | 3,072 |
| RMSNorm $\epsilon$ | $10^{-5}$ | $10^{-6}$ |
| 输出层 | 与嵌入绑定 | 绑定；在 Qwen3-8B 中不绑定 |

九行里没有一行改变 Transformer 块是什么，大多数在下面成为构造参数。RoPE 坐标的配对是例外。它是权重如何存储的性质，:numref:`subsec_lm_port_name_map` 处理它。

### 带 QK-Norm 与更宽头的注意力（Attention with QK-Norm and a Wider Head）

`Qwen3Attention` 是本书的 `CausalAttention`（:numref:`sec_gpt`），投影被替换。它保留父类的 `forward`，后者调用 `qkv` 并把结果交给融合注意力计算核（kernel）`F.scaled_dot_product_attention`，它改变的是 `qkv` 所计算的内容。`qkv` 的十四行装着移植模型代码的想法，周围的构造函数是脚手架。三个矩阵 `W_q`、`W_k` 和 `W_v` 产生 $H$ 个查询头和 $H_\textrm{kv}$ 个键头与值头，宽度由显式的 `head_dim` 给出，因此查询宽度 $H d_h$ 不必等于模型宽度。有了 `qk_norm`，每个头的查询和键在被旋转之前经过一个 RMSNorm，这使注意力 logit 不随权重增长。一个长度为 $d_h$ 的增益向量服务于所有头。

第二个方法 `forward_step` 服务于带键值缓存（key–value cache, KV cache）的生成，如 :numref:`subsec_kv-cache-cached-forward`：它把新词元的键和值写入预分配的缓冲区（buffer），并注意迄今存储的一切。

有一个函数出现在类之前，看起来多余。`qwen3_rope_tables` 是移植的旋转角表。它与本书的 `d2l.rope_tables` 只差一个表达式：频率按 $1/\theta^{2i/d_h}$ 计算，即 Transformers 的算法，而不是本书的 $\theta^{-2i/d_h}$。纸面上二者是同一个数，为这点差别再保留一个函数看起来像迂腐。:numref:`subsec_lm_port_end_to_end` 测量这点差别在 fp32 里做什么。

```{.python .input #d2l-checkpoint-qwen3-attention}
%%tab pytorch
#@save
def qwen3_rope_tables(n, head_dim, theta, offset=0, device=None):
    """Cosines and sines, each (n, head_dim / 2) in fp32, of the RoPE angles
    of positions offset, ..., offset + n - 1, with the frequencies computed
    as Transformers computes them."""
    # 1 / theta^(2i/d) on the CPU, as Transformers builds its buffer; the
    # book's theta^(-2i/d) is equal in exact arithmetic but not in fp32
    inv = 1.0 / float(theta) ** (torch.arange(
        0, head_dim, 2, dtype=torch.float32, device='cpu') / head_dim)
    pos = torch.arange(n, dtype=torch.float32, device=device) + offset
    angles = pos[:, None] * inv.to(pos.device)[None, :]
    return torch.cos(angles), torch.sin(angles)

#@save
class Qwen3Attention(d2l.CausalAttention):
    """Causal attention with separate projections, an explicit head width,
    optional RMSNorm of queries and keys per head before RoPE (QK-norm),
    and a step that reads and writes a key-value cache."""
    def __init__(self, num_hiddens, num_heads, num_kv_heads, *, head_dim=None,
                 qk_norm=False, rope_theta=10000.0, norm_eps=1e-6, bias=False,
                 rope=True, causal=True):
        nn.Module.__init__(self)  # CausalAttention's would allocate W_qkv
        if not causal:
            raise ValueError('Qwen3Attention is causal only')
        self.num_heads, self.num_kv_heads = num_heads, num_kv_heads
        self.head_dim = head_dim or num_hiddens // num_heads
        self.qk_norm, self.rope, self.rope_theta = qk_norm, rope, rope_theta
        self.kv_hiddens = num_kv_heads * self.head_dim
        q_hiddens = num_heads * self.head_dim  # may differ from num_hiddens
        self.W_q = nn.Linear(num_hiddens, q_hiddens, bias=bias)
        self.W_k = nn.Linear(num_hiddens, self.kv_hiddens, bias=bias)
        self.W_v = nn.Linear(num_hiddens, self.kv_hiddens, bias=bias)
        self.W_o = nn.Linear(q_hiddens, num_hiddens, bias=bias)
        if qk_norm:  # one gain per coordinate of a head, shared by the heads
            self.q_norm = nn.RMSNorm(self.head_dim, eps=norm_eps)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=norm_eps)

    def qkv(self, X, offset=0, tables=None):
        B, T, _ = X.shape
        q = self.W_q(X).reshape(B, T, self.num_heads, self.head_dim)
        k = self.W_k(X).reshape(B, T, self.num_kv_heads, self.head_dim)
        v = self.W_v(X).reshape(B, T, self.num_kv_heads, self.head_dim)
        if self.qk_norm:  # normalize each head's query and key
            q, k = self.q_norm(q), self.k_norm(k)
        q, k, v = (u.transpose(1, 2) for u in (q, k, v))  # (B, heads, T, d_h)
        if self.rope:
            if tables is None:
                tables = qwen3_rope_tables(T, self.head_dim, self.rope_theta,
                                           offset, X.device)
            q, k = (d2l.rope(u, tables=tables) for u in (q, k))
        return q, k, v

    def forward_step(self, X, cache, tables=None):
        """Attention output for X at positions t, ..., t + T - 1, where cache
        = (ks, vs, t) holds this block's buffers, each (batch, kv heads,
        max_len, head_dim); writes the keys and values of X into them."""
        ks, vs, t = cache
        T = X.shape[1]
        q, k, v = self.qkv(X, t, tables)
        ks[:, :, t:t + T], vs[:, :, t:t + T] = k, v
        Y = F.scaled_dot_product_attention(
            q, ks[:, :, :t + T], vs[:, :, :t + T],
            attn_mask=d2l.causal_mask(T, t + T, X.device),
            enable_gqa=self.num_kv_heads < self.num_heads)
        return self.W_o(Y.transpose(1, 2).flatten(2))
```

### 前馈宽度与组装后的模型（The Feed-Forward Width and the Assembled Model）

`SwiGLU` 是本书的 `FeedForward`，宽度作为参数。`Qwen3GPT` 通过 `d2l.GPT` 自 :numref:`sec_gpt` 以来就有的两个开口组装模型。一个是它的参数 `ffn_factory`。另一个是它的类属性 `CausalAttention`，子类可以替换它。我们的子类用一个返回 `Qwen3Attention` 的方法替换它。一旦父类构造函数建好了块，子类就在每个范数里设置 $\epsilon$，并对不绑定的检查点加上输出层 `lm_head`。它的 `forward` 可以只对最后几个位置施加输出层（`logits_to_keep`）。词表有 151,936 个词元，否则一条 4,096 词元提示的 logit 在 fp32 里会占 2.5 GB。

```{.python .input #d2l-checkpoint-swiglu-gpt}
%%tab pytorch
#@save
class SwiGLU(d2l.FeedForward):
    """SwiGLU feed-forward network with an explicit hidden width."""
    def __init__(self, num_hiddens, hidden, bias=False):
        nn.Module.__init__(self)  # FeedForward's would allocate width 8d/3
        self.act = 'swiglu'
        self.W_g = nn.Linear(num_hiddens, hidden, bias=bias)
        self.W_1 = nn.Linear(num_hiddens, hidden, bias=bias)
        self.W_2 = nn.Linear(hidden, num_hiddens, bias=bias)

#@save
class Qwen3GPT(d2l.GPT):
    """d2l.GPT with Qwen3's head width, QK-norm, RoPE base, feed-forward
    width and normalization epsilon, and an optional untied output head."""
    def __init__(self, vocab_size, num_hiddens, num_heads, num_kv_heads,
                 num_blks, *, head_dim=None, qk_norm=True, rope_theta=1e6,
                 ffn_hidden=None, norm_eps=1e-6, tie_embeddings=True,
                 max_len=40960, bias=False):
        head_dim = head_dim or num_hiddens // num_heads
        ffn_hidden = ffn_hidden or round(8 * num_hiddens / 3)
        # read by CausalAttention below while GPT builds the blocks; a plain
        # attribute may be set before nn.Module.__init__ runs
        self.attn_options = dict(head_dim=head_dim, qk_norm=qk_norm,
                                 rope_theta=rope_theta, norm_eps=norm_eps)
        super().__init__(
            vocab_size, num_hiddens=num_hiddens, num_heads=num_heads,
            num_blks=num_blks, max_len=max_len, bias=bias,
            num_kv_heads=num_kv_heads,
            ffn_factory=lambda: SwiGLU(num_hiddens, ffn_hidden, bias))
        for blk in self.blks:
            blk.norm1.eps = blk.norm2.eps = norm_eps
        self.norm.eps = norm_eps
        self.head_width, self.rope_theta = head_dim, rope_theta
        if not tie_embeddings:
            self.lm_head = nn.Linear(num_hiddens, vocab_size, bias=False)
            nn.init.normal_(self.lm_head.weight, std=0.02)

    def CausalAttention(self, d, H, *, bias, rope, num_kv_heads):
        """The attention GPT builds in each block (a method, not a lambda,
        so that the model can be pickled)."""
        return Qwen3Attention(d, H, num_kv_heads, bias=bias, rope=rope,
                              **self.attn_options)

    def forward(self, X, logits_to_keep=None, tables=None):
        if tables is None:  # RoPE angles of positions 0, ..., T - 1
            tables = qwen3_rope_tables(X.shape[1], self.head_width,
                                       self.rope_theta, device=X.device)
        H = self.token_emb(X)
        for blk in self.blks:
            H = blk(H, tables=tables)
        if logits_to_keep is not None:  # the head only where logits are read
            H = H[:, -logits_to_keep:]
        H = self.norm(H)
        if hasattr(self, 'lm_head'):
            return self.lm_head(H)
        return F.linear(H, self.token_emb.weight)
```

另外三个方法构成带缓存的路径，它们没有新东西：它们是 :numref:`sec_kv-cache` 的缓存，为新的注意力再写一遍。`init_cache` 为每个块分配键和值，`forward_cached` 用 `forward_step` 让新词元穿过各块，`generate_cached` 从一条以词元编号给出的提示运行该节的循环。它用 `d2l.sample_logits` 抽取每个词元，这是本节稍后定义的采样器，并且它是父类 `generate` 的对应物，我们接下来对照它做检验。文本以及成批提示的接口 `d2l.generate`，在本节稍后建立在 `forward_cached` 之上。

```{.python .input #d2l-checkpoint-cached-path}
%%tab pytorch
@d2l.add_to_class(Qwen3GPT)  #@save
def init_cache(self, batch_size, max_len):
    """Zeroed keys and values for every block, each (blocks, batch, kv
    heads, max_len, head_dim)."""
    attn = self.blks[0].attention
    shape = (len(self.blks), batch_size, attn.num_kv_heads, max_len,
             attn.head_dim)
    p = self.token_emb.weight
    return (torch.zeros(shape, device=p.device, dtype=p.dtype),
            torch.zeros(shape, device=p.device, dtype=p.dtype))

@d2l.add_to_class(Qwen3GPT)  #@save
@torch.inference_mode()
def forward_cached(self, X, ks, vs, t):
    """Logits after the last of the new tokens X, which sit at positions
    t, t + 1, ...; writes their keys and values into the cache."""
    tables = qwen3_rope_tables(X.shape[1], self.head_width, self.rope_theta,
                               t, X.device)
    H = self.token_emb(X)
    for i, blk in enumerate(self.blks):  # the modules of blk.forward
        H = H + blk.attention.forward_step(blk.norm1(H), (ks[i], vs[i], t),
                                           tables)
        H = H + blk.ffn(blk.norm2(H))
    H = self.norm(H[:, -1])
    if hasattr(self, 'lm_head'):
        return self.lm_head(H), ks, vs
    return F.linear(H, self.token_emb.weight), ks, vs

@d2l.add_to_class(Qwen3GPT)  #@save
@torch.inference_mode()
def generate_cached(self, prefix, num_tokens, temperature=1.0, top_k=None):
    """Sample as generate does, but never recompute the prefix."""
    assert len(prefix) + num_tokens <= self.max_len, 'cache overflow'
    X = torch.tensor(prefix, device=self.token_emb.weight.device)[None]
    ks, vs = self.init_cache(1, len(prefix) + num_tokens)
    logits, ks, vs = self.forward_cached(X, ks, vs, 0)
    tokens = []
    for t in range(len(prefix), len(prefix) + num_tokens):
        tokens.append(d2l.sample_logits(logits, 'sample', temperature,
                                        k=top_k))
        if t + 1 < len(prefix) + num_tokens:  # logits for the next draw
            logits, ks, vs = self.forward_cached(tokens[-1][:, None], ks, vs,
                                                 t)
    return list(prefix) + torch.cat(tokens).tolist()
```

子类是否仍在计算 `d2l.GPT` 所计算的？让我们从可以精确核对的那一种情形开始，在任何下载之前：关掉每一个 Qwen3 设置时，子类应当就是本书的模型。单元格把一个小型 `d2l.GPT` 的权重复制进带本书设置的 `Qwen3GPT`，按行拆开融合的 `W_qkv`。然后它做三项比较：两个模型的 logit、移植的带缓存路径对照其完整前向传播，以及两个模型写出的贪心（greedy）续写。对 logit，我们预期一致到舍入或更好：与 `W_q`、`W_k` 和 `W_v` 的乘积是与 `W_qkv` 的乘积的行块，其余每一个运算都相同。带缓存路径以另一种顺序求值注意力，因此我们最多只能要求舍入误差。

```{.python .input #d2l-checkpoint-generalization}
%%tab pytorch
torch.manual_seed(0)
gpt = d2l.GPT(100, num_hiddens=64, num_heads=4, num_blks=2).eval()
port = Qwen3GPT(100, num_hiddens=64, num_heads=4, num_kv_heads=4,
                num_blks=2, qk_norm=False, rope_theta=1e4, norm_eps=1e-5,
                ffn_hidden=round(8 * 64 / 3)).eval()
state = {}
for name, W in gpt.state_dict().items():  # the fused W_qkv, split by rows
    if 'W_qkv' in name:
        for part, rows in zip(('W_q', 'W_k', 'W_v'), W.split(64)):
            state[name.replace('W_qkv', part)] = rows
    else:
        state[name] = W
port.load_state_dict(state, strict=True)
X = torch.randint(0, 100, (4, 32))
with torch.no_grad():
    book_tables = d2l.rope_tables(32, port.head_width)  # GPT's angles
    full = (port(X, tables=book_tables) - gpt(X)).abs().max().item()
    ks, vs = port.init_cache(4, 32)  # 16 tokens at once, then one by one
    steps = [port.forward_cached(X[:, :16], ks, vs, 0)[0]] + [
        port.forward_cached(X[:, t:t + 1], ks, vs, t)[0]
        for t in range(16, 32)]
    cached = (torch.stack(steps, 1) - port(X)[:, 15:]).abs().max().item()
prefix = X[0, :8].tolist()
same_greedy = (port.generate_cached(prefix, 16, top_k=1)
               == gpt.generate(prefix, 16, top_k=1))
print(f'max |logit difference| from d2l.GPT: {full:.1e}')
print(f'forward_cached against forward: {cached:.1e}')
print(f'same greedy tokens: {same_greedy}')
assert full <= 1e-5 and cached <= 1e-5 and same_greedy
```

logit 一致到最后一位，带缓存路径一致到优于百万分之一的 logit，两个模型写出相同的词元。`Qwen3GPT` 推广本书的模型，而不是替换它：前面各章为 `d2l.GPT` 写的代码可以在它上面运行。

构造函数的参数来自检查点的配置文件。`qwen3_gpt_kwargs` 把它的字段名翻译成我们的。同样重要的是，它拒绝移植没有实现的东西：Qwen3-0.6B 不用的设置，例如滑动窗口或注意力偏置，以及该家族的混合专家和 Qwen3.5 成员。一个忽略自己不认识的字段的移植，会在没有通知的情况下出错。

```{.python .input #d2l-checkpoint-gpt-kwargs}
%%tab pytorch
#@save
def qwen3_gpt_kwargs(cfg):
    """Qwen3GPT's arguments from a Qwen3 configuration (a dict or a
    Transformers config); raises on settings the port does not implement.
    A dict without head_dim, tie_word_embeddings or a RoPE base gets
    Transformers' Qwen3Config defaults (128, untied, 10,000)."""
    c = cfg if isinstance(cfg, dict) else cfg.to_dict()
    kind = c.get('model_type')
    if kind == 'qwen3_moe':
        raise NotImplementedError('qwen3_moe: expert layers are not ported')
    if kind and kind.startswith('qwen3_5'):
        raise NotImplementedError(
            f'{kind}: Qwen3GPT has no Gated DeltaNet layers; '
            'load this model with d2l.load_hf')
    if kind != 'qwen3':
        raise ValueError(f'not a Qwen3 configuration: {kind!r}')
    rope = c.get('rope_parameters') or {}  # where Transformers 5 keeps theta
    for name, value in [('use_sliding_window', c.get('use_sliding_window')),
                        ('rope_scaling', c.get('rope_scaling')),
                        ('rope_type', rope.get('rope_type', 'default')
                         != 'default'),
                        ('attention_bias', c.get('attention_bias'))]:
        if value:
            raise ValueError(f'{name} is not implemented in Qwen3GPT')
    return dict(
        vocab_size=c['vocab_size'], num_hiddens=c['hidden_size'],
        num_heads=c['num_attention_heads'],
        num_kv_heads=c['num_key_value_heads'],
        num_blks=c['num_hidden_layers'], head_dim=c.get('head_dim', 128),
        qk_norm=True, rope_theta=float(c.get('rope_theta') or rope.get(
            'rope_theta', 1e4)),
        ffn_hidden=c['intermediate_size'], norm_eps=c['rms_norm_eps'],
        tie_embeddings=c.get('tie_word_embeddings', False),
        max_len=c['max_position_embeddings'], bias=False)
```

对照发布版的第一项检验是参数计数，我们可以用三种方式得到它。我们数移植的参数。我们用 :numref:`sec_lm_hf_models` 的 `d2l.config_params` 从配置计算计数。我们把文件头部列出的形状加起来。Qwen3-0.6B 的文件把输出层存成嵌入的一份副本，我们把它减去。Qwen3-8B 有自己的输出层。

```{.python .input #d2l-checkpoint-param-count}
%%tab pytorch
def config_json(model_id):
    """The configuration file of a pinned Hub checkpoint, as a dict."""
    with open(huggingface_hub.hf_hub_download(
            model_id, 'config.json',
            revision=d2l.HF_REVISIONS[model_id])) as f:
        return json.load(f)

cfg, cfg_8b = config_json(QWEN), config_json(QWEN_8B)
header_8b = d2l.safetensors_header(QWEN_8B)  # an index and 5 shards
print(f'{"model":7}{"port":>15}{"configuration":>15}{"header":>15}  head')
for name, c, hdr in (('0.6B', cfg, header), ('8B', cfg_8b, header_8b)):
    kwargs = qwen3_gpt_kwargs(c)
    with torch.device('meta'):
        meta_port = Qwen3GPT(**kwargs)
    in_file = sum(math.prod(shape) for shape, _ in hdr.values())
    if kwargs['tie_embeddings'] and 'lm_head.weight' in hdr:
        in_file -= math.prod(hdr['lm_head.weight'][0])  # a stored copy
    counts = d2l.num_params(meta_port), d2l.config_params(c), in_file
    print(f'{name:7}' + ''.join(f'{n:>15,}' for n in counts) + '  '
          + ('tied' if kwargs['tie_embeddings'] else 'lm_head (untied)'))
    assert counts[0] == counts[1] == counts[2]
```

三个计数对两个检查点都一致到最后一个参数。这句话比听起来更弱，因为一个矩阵与其转置计数相同。每个张量是否有正确形状，以及正确的数是否到达正确的位置，是权重映射的事。

## 权重映射（The Weight Map）
:label:`subsec_lm_port_name_map`

对 GPT-2，从已发布文件到我们模型的映射是一张名称字典和一条规则，一次转置（:numref:`subsec_gpt-loading`）。Qwen3 需要一张名称字典，以及每层四个张量的一次置换（permutation）。:numref:`fig_lm_weight_map` 显示二者。它的大多数线是普通改名。被标出的四个张量是移植的难点，因为弄错它们不会产生错误消息。

![从 Qwen3-0.6B 检查点（左）到 `d2l.Qwen3GPT`（右）的权重映射。大多数张量被改名。`q_proj` 和 `k_proj` 的行以及 `q_norm` 和 `k_norm` 的增益，还在每个头内部被置换（P），因为 Transformers 旋转坐标对 $(i, i + d_h/2)$，而本书旋转对 $(2i, 2i+1)$。插图显示宽度 $d_h = 8$ 的一个头的置换。](../img/mdl-lm-pretrained-weight-map.svg)
:label:`fig_lm_weight_map`

### RoPE 配对约定（The RoPE Pairing Convention）

RoPE 按与位置成比例的角度旋转每个查询和键的坐标对（:numref:`subsec_pos-rope`）。哪些坐标组成一对是一种约定，模型的权重是在其中一种约定下训练的。本书配对相邻坐标：它在位置 $t$ 的旋转 $\mathbf{R}_t$ 把对 $(x_{2i}, x_{2i+1})$ 转过角度 $t\,\omega_i$。Transformers 配对向量的两半：它的旋转 $\mathbf{R}'_t$ 把 $(x_i, x_{i+d_h/2})$ 转过同一角度。在一种约定下训练、在另一种约定下运行的权重，会把错误的坐标一起旋转，而每一个形状仍然吻合。

补救是在权重里把坐标重排一次。设 $\mathbf{P}$ 是把每个 Transformers 对的两个成员移到彼此旁边的置换，$(\mathbf{P}\mathbf{x})_{2i} = x_i$ 且 $(\mathbf{P}\mathbf{x})_{2i+1} = x_{i+d_h/2}$。对 $d_h = 4$，它把 $(x_0, x_1, x_2, x_3)$ 送到 $(x_0, x_2, x_1, x_3)$：Transformers 的对 $(x_0, x_2)$ 和 $(x_1, x_3)$ 现在坐在本书期望其对所在的位置。置换之后按本书的方式旋转，于是等于置换之前按 Transformers 的方式旋转。因为置换矩阵是正交（orthogonal）的，位置 $s$ 的查询 $\mathbf{q}$ 与位置 $t$ 的键 $\mathbf{k}$ 的得分被保持：

$$
\mathbf{R}_t \mathbf{P} = \mathbf{P} \mathbf{R}'_t,
\qquad
(\mathbf{R}_s \mathbf{P}\mathbf{q})^\top (\mathbf{R}_t \mathbf{P}\mathbf{k})
= (\mathbf{R}'_s \mathbf{q})^\top \mathbf{P}^\top \mathbf{P}\, \mathbf{R}'_t \mathbf{k}
= (\mathbf{R}'_s \mathbf{q})^\top (\mathbf{R}'_t \mathbf{k}).
$$
:eqlabel:`eq_lm_rope_layout`

因此，在本书旋转下被置换的查询和键，给出 Transformers 所计算的注意力得分。因为 $\mathbf{P}\mathbf{q} = (\mathbf{P}\mathbf{W}_q)\mathbf{x}$，我们通过在每个头内部置换 `q_proj` 和 `k_proj` 的行来得到它们。

投影与旋转之间还站着一个运算，即 QK-Norm。RMSNorm 把输入除以坐标的均方根，任何置换都不改变它，并把每个坐标乘以它自己的增益。它与 $\mathbf{P}$ 交换，仅当增益 $\boldsymbol{\gamma}$ 随其坐标一起移动，$\mathbf{P}\,\mathrm{RMSNorm}_{\boldsymbol{\gamma}}(\mathbf{x}) =
\mathrm{RMSNorm}_{\mathbf{P}\boldsymbol{\gamma}}(\mathbf{P}\mathbf{x})$，因此 `q_norm` 和 `k_norm` 的增益也必须被置换。值从不被旋转，`v_proj` 和 `o_proj` 保持原样。

单元格定义置换的下标，并在带随机增益的随机查询和键上检验 :eqref:`eq_lm_rope_layout`，对照用四行写出的 Transformers 旋转。作为对照，检验在增益留在文件顺序时再做一次。

```{.python .input #d2l-checkpoint-rope-permutation}
%%tab pytorch
#@save
def qwen3_rope_permutation(head_dim):
    """Index idx with idx[2i] = i and idx[2i + 1] = i + head_dim / 2: taking
    row idx[j] of a head's rows as row j turns Transformers' split-half
    RoPE pairs into the book's interleaved pairs."""
    half = torch.arange(head_dim // 2)
    return torch.stack([half, half + head_dim // 2], 1).flatten()

# Check: the book's rotation of permuted queries and keys gives the scores
# of Transformers' rotation, if the QK-norm gain is permuted too
def rotate_half(x, cos, sin):  # Transformers' RoPE: pairs (i, i + d_h / 2)
    x1, x2 = x.chunk(2, -1)
    cos, sin = torch.cat([cos, cos], -1), torch.cat([sin, sin], -1)
    return x * cos + torch.cat([-x2, x1], -1) * sin

print('idx for d_h = 8:', qwen3_rope_permutation(8).tolist())
torch.manual_seed(0)
d_h, T = 128, 64
idx = qwen3_rope_permutation(d_h)
q, k = torch.randn(T, d_h), torch.randn(T, d_h)
gamma = 1 + 0.5 * torch.randn(d_h)  # a QK-norm gain
norm = lambda x, g: F.rms_norm(x, (d_h,), g, 1e-6)
tables = qwen3_rope_tables(T, d_h, 1e6)  # positions 0, ..., 63
hf_scores = (rotate_half(norm(q, gamma), *tables)
             @ rotate_half(norm(k, gamma), *tables).T)
port_scores = lambda g: (d2l.rope(norm(q[:, idx], g), tables=tables)
                         @ d2l.rope(norm(k[:, idx], g), tables=tables).T)
scale = hf_scores.abs().max()
with_p, without = ((port_scores(g) - hf_scores).abs().max() / scale
                   for g in (gamma[idx], gamma))
print(f'max |score difference| / max |score|: rows and gain permuted '
      f'{with_p:.1e}, gain not permuted {without:.1e}')
assert with_p <= 1e-5 and without > 1e-2
```

输出的第一行是宽度 8 的头的下标，即 :numref:`fig_lm_weight_map` 插图所画的情形：文件的第 0 行和第 4 行变成移植的第 0 行和第 1 行。行和增益都被置换时，得分一致到 fp32 舍入。忘掉增益时，最大差大约是最大得分的 80%。这是容易犯的错误，因为长度为 128 的增益向量在任一顺序下形状相同。

有一个后果在后面各章看进一个头时会要紧。移植的查询和键坐标处于本书的交错顺序，因此在与从 Transformers 记录的激活相比较之前，必须把它们置换回去。

### 严格核算与加载（Strict Accounting and Loading）

`map_qwen3_state_dict` 把从文件读出的张量变成 `Qwen3GPT` 的状态字典。它的核心是表 `layer`，把每个已发布名称与我们的名称以及一个函数 `keep` 或 `permute` 配对。施加该表之后，函数在两个方向上检查自己的工作，`KeyError` 点名任一侧剩下的东西。函数可以丢掉的唯一张量，是名为 `lm_head.weight` 的嵌入存储副本，并且只在核实它是副本之后。

PyTorch 用户会问，为什么 `load_state_dict(strict=True)` 不够。核算一个检查点需要三次比较，而严格加载只做其中最后一次。

1. *文件对照表：没有张量剩下。* 假定我们在模型和表里都忘掉了 QK-Norm。严格加载会静默成功。只有这项检查看见每层那两个没人要的张量。
1. *表对照文件：没有名称未被填上。* 这抓住文件缺少的张量，如下面的检验所示。
1. *所产生的名称对照模型的参数。* 这就是严格加载。映射器自己做不了这项比较，因为它从表由配置构建，从不看见模型。

我们把三者合在一起称为*严格核算*（strict accounting）。它廉价，并且在计算任何一个数之前，抓住最常见的移植错误（改名的张量、忘掉的模块、多一层）。

```{.python .input #d2l-checkpoint-map-load}
%%tab pytorch
#@save
def map_qwen3_state_dict(hf_state, cfg, rope_layout='permute'):
    """A Qwen3GPT state dict from a Transformers Qwen3 state dict. Renames
    every tensor and, per head, permutes the rows of q_proj and k_proj and
    the gains of q_norm and k_norm into the book's RoPE pairing
    (rope_layout='none' skips this). A KeyError lists every tensor not
    consumed and every key not produced."""
    assert rope_layout in ('permute', 'none'), rope_layout
    kw = qwen3_gpt_kwargs(cfg)
    d_h = kw['head_dim'] or kw['num_hiddens'] // kw['num_heads']
    idx = qwen3_rope_permutation(d_h)

    def permute(W):  # W: (heads * d_h, ...) rows, or one head's (d_h,) gains
        if rope_layout == 'none':
            return W
        return W.unflatten(0, (-1, d_h))[:, idx.to(W.device)].flatten(0, 1)

    keep = lambda W: W
    layer = {'input_layernorm': ('norm1', keep),
             'self_attn.q_proj': ('attention.W_q', permute),
             'self_attn.k_proj': ('attention.W_k', permute),
             'self_attn.v_proj': ('attention.W_v', keep),
             'self_attn.o_proj': ('attention.W_o', keep),
             'self_attn.q_norm': ('attention.q_norm', permute),
             'self_attn.k_norm': ('attention.k_norm', permute),
             'post_attention_layernorm': ('norm2', keep),
             'mlp.gate_proj': ('ffn.W_g', keep),
             'mlp.up_proj': ('ffn.W_1', keep),
             'mlp.down_proj': ('ffn.W_2', keep)}
    names = {'model.embed_tokens': ('token_emb', keep)}
    for i in range(kw['num_blks']):
        names.update({f'model.layers.{i}.{hf}': (f'blks.{i}.{ours}', f)
                      for hf, (ours, f) in layer.items()})
    names['model.norm'] = ('norm', keep)
    if not kw['tie_embeddings']:
        names['lm_head'] = ('lm_head', keep)
    left, state, missing = dict(hf_state), {}, []
    head = left.get('lm_head.weight')
    emb = left.get('model.embed_tokens.weight')
    if kw['tie_embeddings'] and head is not None:  # a stored copy of emb
        if not (head.is_meta or emb is None or torch.equal(head, emb)):
            raise ValueError('lm_head.weight differs from the tied embedding')
        del left['lm_head.weight']
    for hf, (ours, f) in names.items():
        if hf + '.weight' in left:
            state[ours + '.weight'] = f(left.pop(hf + '.weight'))
        else:
            missing.append(f'{ours}.weight (from {hf}.weight)')
    if left or missing:
        raise KeyError(f'not consumed: {sorted(left)}; '
                       f'not produced: {missing}')
    return state
```

`load_qwen3` 读取钉扎修订的配置和权重文件（库函数 `d2l._qwen3_files` 下载它们），构建模型，映射权重，并以评测模式返回模型。两个细节使它不把模型分配两次。它在 meta 设备上构建 `Qwen3GPT`，因此构造函数不初始化下一行会覆写的权重。并且它用 `assign=True` 加载，使每个参数*就是*被映射的张量。默认会复制进已有参数，而 meta 张量没有可复制进去的存储。对 Qwen3-8B 的 80 亿个参数，这避免先用随机数填满 32 GB。

```{.python .input #d2l-checkpoint-load-qwen3}
%%tab pytorch
#@save
def load_qwen3(model_id='Qwen/Qwen3-0.6B', revision=None, *,
               dtype=torch.bfloat16, device=None):
    """A pinned Qwen3 checkpoint from the Hugging Face Hub as a Qwen3GPT in
    eval mode: built on the meta device, then its mapped weights assigned.
    The tokenizer is loaded separately, at model.revision."""
    from safetensors.torch import load_file  # lazy, as in load_gpt2
    revision = revision or d2l.HF_REVISIONS[model_id]
    config_file, generation_file, weight_files = d2l._qwen3_files(
        model_id, revision)
    with open(config_file) as fh:
        cfg = json.load(fh)
    with torch.device('meta'):  # shapes only: no memory is allocated
        model = Qwen3GPT(**qwen3_gpt_kwargs(cfg))
    hf_state = {}
    for path in weight_files:
        hf_state.update(load_file(path))
    device = device or d2l.try_gpu()
    state = {name: W.to(device, dtype)
             for name, W in map_qwen3_state_dict(hf_state, cfg).items()}
    # assign=True: meta tensors cannot be copied into, so take the tensors
    model.load_state_dict(state, strict=True, assign=True)
    model.hf_config, model.revision = cfg, revision
    model.generation_config = None
    if generation_file is not None:
        import transformers
        with open(generation_file) as fh:
            model.generation_config = transformers.GenerationConfig.from_dict(
                json.load(fh))
    return model.eval()
```

在加载模型之前，我们在 Qwen3-0.6B 的已发布文件上运行映射器，并在删掉一个张量之后再运行一次。

```{.python .input #d2l-checkpoint-strict-accounting}
%%tab pytorch
hf_state = load_file(huggingface_hub.hf_hub_download(
    QWEN, 'model.safetensors', revision=d2l.HF_REVISIONS[QWEN]))
state = map_qwen3_state_dict(hf_state, cfg)
print(f'consumed {len(hf_state)} tensors, produced {len(state)} keys')
print('stored lm_head.weight equals the embedding (dropped):', torch.equal(
    hf_state['lm_head.weight'], hf_state['model.embed_tokens.weight']))
assert (len(hf_state), len(state)) == (311, 310)
del hf_state['model.layers.3.self_attn.k_norm.weight']
try:
    map_qwen3_state_dict(hf_state, cfg)
    raise AssertionError('a missing tensor went unnoticed')
except KeyError as e:
    print('KeyError:', e.args[0].replace('; ', '\n  '))
del hf_state, state
```

文件装着 311 个张量：28 层各 11 个、嵌入、最终范数，以及嵌入的存储副本，映射器核实并丢掉了它。这就留下移植所期望的 310 个张量。去掉一个 `k_norm` 后，错误点名无法被填上的参数，用我们的名称和文件的名称。

## 端到端一致（End-to-End Agreement）
:label:`subsec_lm_port_end_to_end`

模型加载了。它是否计算 Transformers 从同一文件所计算的函数？一个看起来合理的损失和流畅文本不能告诉我们，因为一个略微错误的移植两者都有。因此我们比较 logit。

这是本节最长的部分，它的六个步骤里有三个构成主线。我们确定“相等”应当意味着什么，并把答案变成一条规则；在 fp32 里施加该规则，那里舍入很小；再在半精度里施加它，权重通常在半精度下运行。另外三个是旁支。一条长提示解决我们留下未决的两个角度公式的问题，生成文本被比较，两个更大的模型被加载。

### 参考与容差（A Reference and a Tolerance）

同一模型的两个正确实现不会产生相同的浮点数。它们以不同顺序相加，融合不同运算，并在不同地方舍入。显而易见的检查——从 Transformers 的 logit 减去移植的 logit 并允许一个小容差——于是需要一个数，而手挑的数不行。取 $10^{-3}$，这是 Transformers 自己给贡献者的指南对新加入模型所要求的。我们会看到，它对 fp32 太松，对 bf16 太紧。因此我们改去测量容差，对照一次更高精度的运行。

从同一文件加载的三个模型各有一个角色，从这里起我们固定它们的名称。移植是我们的 `Qwen3GPT`。*fp64 参考*是在 fp64 下运行的 Transformers，即双精度，53 位有效位，对照 fp32 的 24 位。它的结果代表精确结果。而在工作精度 fp32 或 bf16 下的 Transformers 是标尺：它显示一个正确程序可以离 fp64 参考多远。

标尺需要一个决定。Transformers 有若干注意力实现，其中两个在这里要紧。它的*即时*（eager）注意力把得分矩阵、softmax 和加权和写成分开的张量运算。另一个按它所调用的函数称为 SDPA，`F.scaled_dot_product_attention`，即我们的移植也使用的融合计算核（:numref:`subsec_lm_hf_kernels`）。对标尺我们取即时注意力，有一个理由就够记住：它与移植不共享任何注意力代码。在选择要紧之处，即 bf16，我们也打印 SDPA 的结果。只有 fp64 参考使用 SDPA，因为即时代码在任何精度下都以 fp32 计算其 softmax。

```{.python .input #d2l-checkpoint-load-models}
%%tab pytorch
def release():  # return the memory of deleted models to the GPU
    gc.collect()
    torch.cuda.empty_cache()

ours32 = load_qwen3(QWEN, dtype=torch.float32, device=device)
hf32, tok = d2l.load_hf(QWEN, dtype=torch.float32,
                        attn_implementation='eager')
hf64, _ = d2l.load_hf(QWEN, dtype=torch.float64)  # SDPA keeps fp64 softmax
print(f'port: {d2l.num_params(ours32):,} parameters, a d2l.GPT: '
      f'{isinstance(ours32, d2l.GPT)}; Transformers: '
      f'{hf32.num_parameters():,}')
assert d2l.num_params(ours32) == hf32.num_parameters() == 596_049_920
```

加载报告点名每个 Transformers 模型的注意力代码，移植有 Transformers 所计数的 596,049,920 个参数。

设 $\mathbf{L}^{64}$ 为 fp64 参考的 logit。对工作精度 $b$，fp32 为 32、bf16 为 16，我们测量 Transformers 自己（下标 HF，代表 Hugging Face）离它们多远，以及我们的移植离它们多远：

$$
e^b_\textrm{HF} = \textrm{mean}\,\bigl|\mathbf{L}^b_\textrm{HF} - \mathbf{L}^{64}\bigr|,
\qquad
e^b_\textrm{ours} = \textrm{mean}\,\bigl|\mathbf{L}^b_\textrm{ours} - \mathbf{L}^{64}\bigr|,
\qquad
\textrm{accept if } e^b_\textrm{ours} \le 1.5\, e^b_\textrm{HF}.
$$
:eqlabel:`eq_lm_port_rule`

均值跑遍一条提示的全部位置和整个词表。规则要求移植离 fp64 参考不比同一精度下的 Transformers 更远，直到一个因子。因子 1.5 是一种约定，正如显著性检验的 5%。

32 条提示是一个样本，其他提示会给出另一个比率 $e^b_\textrm{ours} / e^b_\textrm{HF}$。它能有多不同？我们没有第二个样本，因此从第一个抽出新的：我们的 32 条提示，有放回，2,000 次，每次对两个误差取同样的提示。所得比率的中央 95% 是我们的区间。这一过程称为*自助法*（bootstrap）（:numref:`subsec_mdl-bootstrap`）。把配对保持在一起要紧：两个误差在同样的提示上很大，它们的比率比任一误差变化更小（:numref:`subsec_mdl-paired-comparisons`）。规则仅当整个区间落在 1.5 及以下时*通过*，仅当整个区间落在其上时*失败*。下面的函数是临时的；:numref:`sec_lm_eval_suites` 正经对待自助法，并构建本部分其余部分所用的版本。

```{.python .input #d2l-checkpoint-ratio-interval}
%%tab pytorch
def ratio_interval(a, b, num_samples=2000, seed=0):
    """a.mean() / b.mean() for paired per-item errors a, b, and the 95%
    percentile interval of the ratio over items resampled in pairs."""
    a, b = np.asarray(a), np.asarray(b)
    rows = np.random.default_rng(seed).integers(0, len(a),
                                                (num_samples, len(a)))
    ratios = a[rows].mean(1) / b[rows].mean(1)
    return a.mean() / b.mean(), np.percentile(ratios, [2.5, 97.5])

Rule = collections.namedtuple('Rule', 'ratio lo hi verdict')

def port_rule(e_ours, e_ref, factor=1.5):
    """The rule: passes if the whole interval of the ratio is at most
    factor, fails if it is above it, else undecided."""
    ratio, (lo, hi) = ratio_interval(e_ours, e_ref)
    verdict = ('passes' if hi <= factor else 'fails' if lo > factor
               else 'undecided')
    return Rule(ratio, lo, hi, verdict)

def rule_text(rule):
    """The ratio, its interval and the verdict, to two digits."""
    return f'{rule.ratio:.2g} [{rule.lo:.2g}, {rule.hi:.2g}] {rule.verdict}'
```

四个小辅助函数做测量。`logits` 读取任一类模型的 logit，`cached_logits` 经由 Transformers 模型的缓存读取其 logit，一次提示的一块。`mean_abs` 对每条提示计算 :eqref:`eq_lm_port_rule` 的误差，`batched_errors` 在给定批量大小下施加它。

```{.python .input #d2l-checkpoint-read-logits}
%%tab pytorch
def logits(model, X, **kwargs):
    """Logits of the port or of a Transformers model for the ids X."""
    with torch.inference_mode():
        out = model(X.to(next(model.parameters()).device), **kwargs)
    return getattr(out, 'logits', out)

def cached_logits(model, X, keep, chunk=1024):
    """The last keep logits of a Transformers model for the ids X, fed
    through its own cache chunk tokens at a time."""
    cache = None
    with torch.inference_mode():
        for s in range(0, X.shape[1], chunk):
            out = model(X[:, s:s + chunk].to(model.device), use_cache=True,
                        past_key_values=cache, logits_to_keep=keep)
            cache = out.past_key_values
    return out.logits

def mean_abs(L, R):
    """Per prompt: mean |L - R| over positions and vocabulary, in fp64."""
    return (L.double() - R.double()).abs().mean((1, 2)).cpu().numpy()

def batched_errors(model, ref, ids, batch_size):
    """mean_abs per prompt, model in batches of batch_size, ref in 4s."""
    e = []
    for X in ids.split(batch_size):
        L = logits(model, X)
        e += [mean_abs(L[j:j + 4], logits(ref, X[j:j + 4]))
              for j in range(0, len(X), 4)]
    return np.concatenate(e)
```

现在做 fp32 检查，在 32 条提示上、批量为四。若移植正确，比率应当接近 1。单元格还打印最坏的单个 logit，并检验同一批量上的两次运行是否给出相同的位。然后是一项对照。在不改动模型的变化下，比率移动多远？为了弄清，单元格用移植在批量 1、4 和 16 下重复该规则。

```{.python .input #d2l-checkpoint-fp32-check}
%%tab pytorch
e32_hf, e32_ours, delta32, ours_vs_hf = [], [], 0, 0
for X in ids.split(4):  # batches of 4 prompts
    L64, L_hf, L_ours = (logits(m, X) for m in (hf64, hf32, ours32))
    e32_hf.append(mean_abs(L_hf, L64))
    e32_ours.append(mean_abs(L_ours, L64))
    delta32 = max(delta32, (L_hf - L64).abs().max().item())
    ours_vs_hf = max(ours_vs_hf, (L_ours - L_hf).abs().max().item())
del L64, L_hf, L_ours  # per-batch logits: free their GPU memory
e32_hf, e32_ours = np.concatenate(e32_hf), np.concatenate(e32_ours)
rule32 = port_rule(e32_ours, e32_hf)
L1, L2 = logits(ours32, ids[:4]), logits(ours32, ids[:4])  # twice
deterministic, rerun = torch.equal(L1, L2), (L1 - L2).abs().max().item()
del L1, L2
print(f'fp32: e_HF {e32_hf.mean():.2e}, e_ours {e32_ours.mean():.2e}, '
      f'ratio {rule_text(rule32)}')
print(f'max |L_HF - L_64| {delta32:.1e}, max |L_ours - L_HF| '
      f'{ours_vs_hf:.1e}, deterministic: '
      + ('True' if deterministic else f'to within {rerun:.1e}'))
print(f'{"batch":>5}  {"ratio, Transformers in 4s":28}'
      'ratio, Transformers in the same batches')
batch_rules = {}
for b in (1, 4, 16):  # batch composition alone
    e_ours = batched_errors(ours32, hf64, ids, b)
    e_hf = batched_errors(hf32, hf64, ids, b)
    batch_rules[b] = port_rule(e_ours, e32_hf), port_rule(e_ours, e_hf)
    print(f'{b:5}  {rule_text(batch_rules[b][0]):28}'
          f'{rule_text(batch_rules[b][1])}')
if not SMALL:
    assert rule32.verdict == 'passes'
    assert all(r.verdict == 'passes' for rules in batch_rules.values()
               for r in rules)
```

两个实现平均大约离 fp64 参考 $4\times10^{-6}$。在最坏情形，Transformers 的单个 fp32 logit 大约离其 fp64 值 $10^{-4}$，移植的一个 logit 与 Transformers 的同一 logit 之间的最大差也是这个大小。移植通过，并且它是确定性的：同一批量上的两次运行给出相同的位。

表回答关于组批的问题，答案是一个警告。它的左列只改变移植提示如何组批，Transformers 保持批量为四，比率从大约 0.8 移到大约 1.2，尽管模型相同。另一种形状的矩阵乘积由另一串加法执行，其舍入误差不同 :cite:`He.2025`。这里甚至它们的大小也不同：一次一条提示时，移植的误差大约比四条时小五分之一，十六条时大约大五分之一，原因我们没有追溯。那一列的区间只有几个百分点宽。它们不可能警告我们，因为它们是从提示的选择构建的。一个区间回答它为之构建的问题，而不回答别的。

在右列，两个实现以同样方式组批，比率在每个批量大小都大约是 1：批量形状对移植舍入所做的，也对 Transformers 的舍入做。这就是规则应当被施加的方式，也是我们在本节其余部分施加它的方式。因子 1.5 于是留下充足余地，而一个正确移植在 1.2 或 1.3 会令人不安地接近它。无论哪种，比率的第二位数字意义不大。

### 长程上的旋转角（Rotary Angles at Long Range）

移植用 Transformers 的表达式 $1/\theta^{2i/d_h}$ 计算其旋转频率，而不是本书的 $\theta^{-2i/d_h}$。我们称这为迂腐，并许诺一次测量。在 fp32 里，两个表达式不必舍入相同，而角度是频率乘位置，因此频率最后一位的差别随位置增长。短提示结束于位置 63。要看见效应，我们需要那条 4,096 词元的提示。

单元格先数出不同的频率，并在三个位置打印角度的最大差。然后它用三张角度表，把长提示穿过移植三次。其输出的行 `transformers` 是按构建的移植，用 Transformers 的公式。行 `book` 用本书的公式。行 `exact` 在 fp64 里计算角度及其余弦和正弦，只把两张完成的表舍入到 fp32。人们会预期最精确的角度表现最好。

这项测量与短提示上的测量在两处不同。第一，只有一条长提示，因此自助法不能重采样提示。规则施加到最后 256 个位置的 logit 上，条目是 16 个连续位置的 16 个块：是块而不是单个位置，因为相邻位置的误差并不独立。

第二，每个变体被评判两次，原因是 Transformers 的 Qwen3 代码的一个细节：无论模型精度如何，它都以 fp32 计算其旋转角，以及其 RMSNorm。范数我们可以忘掉，因为它在每个位置以同样方式舍入一个向量。角度我们不能。fp64 参考带着 fp32 角度，因此比率的第一列对照原样的 fp64 参考测量全部误差，第二列对照被给予 fp64 角度的同一模型。

有一件事保持原样。移植和 fp32 下的 Transformers 各自一遍读取提示，因此二者以同样方式组批。只有 fp64 参考经由其缓存读取它，一次一块，两个误差都对照那一个参考测量，因此这些块不偏向任何一个程序。

```{.python .input #d2l-checkpoint-long-prompt}
%%tab pytorch
two_i = torch.arange(0, 128, 2, dtype=torch.float32) / 128
inv_hf, inv_book = 1.0 / 1e6 ** two_i, 1e6 ** -two_i  # equal in exact math
print(f'frequencies that differ: {(inv_hf != inv_book).sum()} of 64')
print('largest angle difference at position ' + ', '.join(
    f'{p:,}: {p * (inv_hf.double() - inv_book).abs().max():.1e}'
    for p in (63, 4095, 32767)))
inv64 = 1 / 1e6 ** (torch.arange(0, 128, 2, dtype=torch.float64) / 128)

class ExactRotary(nn.Module):
    """Transformers' rotary-embedding interface, with the angles in fp64."""
    def forward(self, x, position_ids):
        a = position_ids[..., None].double() * inv64.to(x.device)
        a = torch.cat((a, a), -1)
        return a.cos().to(x.dtype), a.sin().to(x.dtype)

if long_ids is not None:  # the last 256 of 4,096 positions, 16 blocks
    X = long_ids[None]
    blocks = lambda L, R: (L.double() - R).abs().mean(-1).reshape(
        16, 16).mean(1).cpu().numpy()
    exact = torch.arange(4096, dtype=torch.float64)[:, None] * inv64
    angles = {'transformers': None,  # the port's default, qwen3_rope_tables
              'book': d2l.rope_tables(4096, 128, base=1e6),
              'exact': (exact.cos().float(), exact.sin().float())}
    L_ours = {name: logits(ours32, X, logits_to_keep=256, tables=None
                           if t is None else tuple(u.to(device) for u in t))
              for name, t in angles.items()}
    L_hf = logits(hf32, X, logits_to_keep=256)  # one pass, as the port
    L64 = cached_logits(hf64, X, 256, chunk=512)  # Transformers: fp32 angles
    rotary, hf64.model.rotary_emb = hf64.model.rotary_emb, ExactRotary()
    L64_exact = cached_logits(hf64, X, 256, chunk=512)
    hf64.model.rotary_emb = rotary  # restore the reference
    refs = (L64, L64_exact)
    e_hf = [blocks(L_hf, R).mean() for R in refs]
    print(f'long prompt: e_HF {e_hf[0]:.1e} against the reference, '
          f'{e_hf[1]:.1e} against it with exact angles')
    print(f'{"port angles":14}{"ratio, fp64":28}'
          'ratio, fp64 with exact angles')
    for name, L in L_ours.items():
        rules = [port_rule(blocks(L, R), blocks(L_hf, R)) for R in refs]
        print(f'{name:14}{rule_text(rules[0]):28}{rule_text(rules[1])}')
        if name == 'transformers':
            assert rules[0].verdict == 'passes'
    del L_ours, L_hf, L64, L64_exact
```

64 个频率里有 24 个在最后一位不同。在一条 64 词元提示的末尾，角度于是相差百万分之几弧度，这就是短提示无法把公式分开的原因。在位置 4,095，差别是 $2.4\times10^{-4}$，在 32,767——仍在这个模型的上下文之内——是 $2\times10^{-3}$。

表的第一列是我们规则的裁决，它把预期颠倒过来。用 Transformers 的公式，移植以大约 1 的比率通过，正如它在短提示上所做的。用本书的公式，它以大约 2 失败；用三者中最精确的角度，它以大约 4.5 失败。

第二列解释这个奇怪的排序。一旦 fp64 参考有了精确角度，三个变体全部通过：两个公式以大约 1 的比率，精确角度以大约四分之一。Transformers 自己的 fp32 误差从另一侧讲同一个故事。对照原样的 fp64 参考，它大约是 $7\times10^{-6}$；对照带精确角度的参考，大约是 $3\times10^{-5}$，多出四倍以上。于是在 4,096 个词元处，角度的舍入是 Transformers 的 fp32 计算的最大误差。fp64 参考共享那个误差，因此我们的规则看不见它。而带任何其他角度的移植，包括更好的角度，被把全部差额算作它自己的错误。

于是第二个函数并不是迂腐。本书的公式并不比 Transformers 的更不精确；它舍入不同。规则测量的是与参考实现的一致，包括其舍入习惯，这与精确性不是一回事。对一次移植，一致是正确目标，因为任何剩下的差别于是指向一个错误。因此用参考实现的表达式、在其精度下计算移植的常数，无论改写看起来多么无害，并另行决定其算术是否是你想要的。

### 半精度（Half Precision）

已发布权重以 bf16 存储，并且通常以 bf16 运行，因此这是移植必须站住的精度。规则相同，$b = 16$，我们应当预期大得多的误差，因为 bf16 保留 8 位有效位，fp32 保留 24 位（:numref:`sec_numerics`）。单元格还回答三个旁支问题。Transformers 的 fp32 logit 能否代替 fp64 参考，从而省掉更大模型的 fp64 运行？组批现在把比率移动多远？当 Transformers 使用 SDPA——它的默认——时，什么会改变？

```{.python .input #d2l-checkpoint-bf16-check}
%%tab pytorch
del ours32
release()
ours16 = load_qwen3(QWEN, dtype=torch.bfloat16, device=device)
hf16, _ = d2l.load_hf(QWEN, dtype=torch.bfloat16,
                      attn_implementation='eager')
e16_hf, e16_ours, e16_ours_ref32 = [], [], []
for X in ids.split(4):
    L64, L32, L_hf, L_ours = (logits(m, X)
                              for m in (hf64, hf32, hf16, ours16))
    e16_hf.append(mean_abs(L_hf, L64))
    e16_ours.append(mean_abs(L_ours, L64))
    e16_ours_ref32.append(mean_abs(L_ours, L32))
del L64, L32, L_hf, L_ours
e16_hf, e16_ours, e16_ours_ref32 = map(np.concatenate,
                                       (e16_hf, e16_ours, e16_ours_ref32))
rule16 = port_rule(e16_ours, e16_hf)
change = e16_ours_ref32.mean() / e16_ours.mean() - 1
print(f'bf16: e_HF {e16_hf.mean():.2e}, e_ours {e16_ours.mean():.2e}, '
      f'ratio {rule_text(rule16)}')
print('e_ours against the fp32 instead of the fp64 reference: relative '
      f'change {change:.1e}')
print('ratio with the port in batches of ' + ', '.join(
    f'{b}: {batched_errors(ours16, hf64, ids, b).mean() / e16_hf.mean():.2f}'
    for b in (1, 4, 16)))
hf16.set_attn_implementation('sdpa')  # Transformers' default attention
e16_sdpa = np.concatenate([mean_abs(logits(hf16, X), logits(hf64, X))
                           for X in ids.split(4)])
hf16.set_attn_implementation('eager')  # eager again, as in e16_hf
print(f'Transformers bf16 with SDPA attention: e_HF {e16_sdpa.mean():.2e}, '
      f'ratio {rule_text(port_rule(e16_ours, e16_sdpa))}')
if not SMALL:
    assert rule16.verdict == 'passes'
```

误差现在是 logit 的百分之几，比 fp32 的高四个数量级，移植通过。这就结清了手挑容差 $10^{-3}$ 的账。在 fp32 里，Transformers 最坏的 logit 比那更接近其 fp64 值十倍。在这里，它的平均 logit 远了五十倍。

第一个旁支问题有一个直白的答案。对照这种大小的误差，Transformers 的 fp32 logit 可以代替 fp64 参考：移植的误差在第七位数字上变化。我们在下面为一个更大的模型使用这一点。

比率大约是 0.7，组批把它移动几个百分点。低于 1 的比率不是移植的功劳。它显示两个程序在哪里舍入。即时注意力把其得分和注意力权重作为 bf16 张量写到内存，各舍入一次，融合计算核不必这样做。两边都用融合计算核，即对照带 SDPA 的 Transformers，比率升到大约 0.9，因此离 1 的大部分距离属于注意力代码。第二个差别在 RMSNorm。PyTorch 的 `nn.RMSNorm` 把其结果舍入到 bf16 一次。Transformers 的范数舍入归一化后的向量，并在乘以增益之后再舍入一次。每个程序都是同一套权重的合法 bf16 求值，这就是规则是单侧的原因：它界定移植可以离 fp64 参考多远，而对更近的移植什么也不要求。

### 每个模型共用一个解码循环（One Decoding Loop for Every Model）

logit 被逐个数比较。要比较两个实现*写出*什么，必须有一个解码（decoding）循环驱动二者，否则文本上的差别可能来自采样器而不是模型。`d2l.generate` 就是那个循环。它服务于移植、一个 Transformers 模型，以及任何把词元编号映射到 logit 的模块，本章后面各节从它取文本。提示以字符串进入，每条提示出来一条 `Generation` 记录。

接下来五个单元格是库代码，什么也不打印。其中只有两个装着想法：一个函数 `step`，隐藏模型如何得到其下一个 logit；以及提示在左侧填充时位置的编号。跟随验证的读者可以先到下一小节的贪心比较，等后面某节调用 `d2l.generate` 时再回来。

采样器先来。`truncated_probs` 和 `sample_logits` 把 :numref:`sec_decoding` 的温度、top-$k$、top-$p$ 和 min-$p$ 规则施加到一批 logit 行上。在一个方面它们跟随 Transformers 而不是我们的 `sample_next`。当 top-$k$ 与 top-$p$ 组合时，top-$p$ 在前 $k$ 个之内计数概率质量（:numref:`subsec_lm_hf_generate`），因为随检查点附带的采样设置是为那种约定写的。

```{.python .input #d2l-checkpoint-sampler}
%%tab pytorch
#@save
Generation = collections.namedtuple(  # finish_reason: 'eos', 'stop', 'length'
    'Generation', 'text token_ids logprobs finish_reason')

#@save
def truncated_probs(logits, temperature=1.0, k=None, p=None, min_p=None):
    """Rows of logits (batch, vocab) -> the temperature-scaled distribution
    truncated by top-k, top-p and min-p and renormalized; ties in rank go
    to the smaller token id. As in Transformers and vLLM (and unlike
    sample_next of the book's section on decoding), top-p measures mass
    within the top k."""
    probs = F.softmax(logits.float() / temperature, -1)
    ranked, order = torch.sort(probs, dim=-1, descending=True, stable=True)
    keep = torch.full_like(order[:, :1], probs.shape[-1])  # tokens kept
    if k is not None:  # top-k: a fixed count
        keep = keep.clamp(max=k)
    if p is not None:  # top-p: the smallest head of mass at least p of
        cum = ranked.double().cumsum(-1)  # the top-k mass (1 without k)
        head = (cum < p * cum.gather(-1, keep - 1)).sum(-1, keepdim=True) + 1
        keep = torch.minimum(keep, head)
    if min_p is not None:  # min-p: a fraction of the top probability
        keep = torch.minimum(keep, (ranked >= min_p * ranked[:, :1]).sum(
            -1, keepdim=True))
    ranked = ranked * (torch.arange(probs.shape[-1], device=probs.device)
                       < keep)
    probs = torch.zeros_like(probs).scatter(-1, order, ranked)
    return probs / probs.sum(-1, keepdim=True)

#@save
def sample_logits(logits, strategy='greedy', temperature=1.0, k=None,
                  p=None, min_p=None, generator=None):
    """One token id per row of logits (batch, vocab): the argmax (ties to
    the smaller id), or a draw from truncated_probs by inverting its
    distribution function at a uniform from generator (a torch.Generator,
    or one per row)."""
    if strategy == 'greedy':
        return logits.argmax(-1)
    if strategy != 'sample':
        raise ValueError(f'unknown strategy: {strategy!r}')
    cdf = truncated_probs(logits, temperature, k, p, min_p).double().cumsum(-1)
    if isinstance(generator, (list, tuple)):  # one uniform per row
        u = torch.cat([torch.rand(1, generator=g, dtype=torch.float64)
                       for g in generator])
    else:
        u = torch.rand(len(cdf), generator=generator, dtype=torch.float64)
    u = u.to(cdf.device)[:, None] * cdf[:, -1:]  # in [0, total mass)
    return torch.searchsorted(cdf, u, right=True)[:, 0]
```

模型在如何得到下一行 logit 上不同。接下来三个函数各自返回提示之后的 logit，以及一个把所选词元映射到下一个 logit 的函数 `step`。对我们的移植，`_lm_cached_steps` 用提示填满键值缓存，然后一次喂一个词元。对任何其他把词元编号映射到 logit 的模块，包括 `d2l.GPT`，`_lm_recompute_steps` 在每一步重新运行整个序列。

```{.python .input #d2l-checkpoint-generate-paths}
%%tab pytorch
#@save
def _lm_cached_steps(model, ids, num_new):
    """Prefill equal-length prompts ids (lists of token ids) into the
    model's cache; returns the last logits and step(next_ids) -> logits."""
    X = torch.tensor(ids, device=model.token_emb.weight.device)
    ks, vs = model.init_cache(len(ids), X.shape[1] + num_new)
    t = X.shape[1]
    logits = model.forward_cached(X, ks, vs, 0)[0]

    def step(next_ids):  # next_ids: (batch,), at position t
        nonlocal t
        logits = model.forward_cached(next_ids[:, None], ks, vs, t)[0]
        t += 1
        return logits
    return logits, step

#@save
def _lm_recompute_steps(model, ids):
    """For any model mapping token ids to logits: each step runs the whole
    sequence again."""
    X = torch.tensor(ids, device=next(model.parameters()).device)

    def step(next_ids):
        nonlocal X
        X = torch.cat([X, next_ids[:, None]], 1)
        return model(X)[:, -1]
    return model(X)[:, -1], step
```

Transformers 模型带着自己的缓存，并且与我们的不同，带着注意力掩码，因此不同长度的提示可以共享一个批量。`_lm_hf_steps` 在左侧填充它们，这使每一行的最后一个位置仍是用来预测的那个。旋转位置不得随填充移动，因此函数从每一行的第一个真实词元开始编号位置，正如掩码的运行计数。

```{.python .input #d2l-checkpoint-generate-hf}
%%tab pytorch
#@save
def _lm_hf_steps(model, ids, pad_id):
    """Prompts of any lengths through a Transformers model and its cache:
    padded on the left, with positions counted from each prompt's first
    token, and logits computed at the last position only."""
    T = max(map(len, ids))
    X = torch.tensor([[pad_id] * (T - len(r)) + r for r in ids],
                     device=model.device)
    mask = torch.tensor([[0] * (T - len(r)) + [1] * len(r) for r in ids],
                        device=model.device)
    cache = None

    def run(X):
        nonlocal cache
        pos = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)[:, -X.shape[1]:]
        out = model(input_ids=X, attention_mask=mask, position_ids=pos,
                    past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = out.past_key_values
        return out.logits[:, -1]

    def step(next_ids):
        nonlocal mask
        mask = torch.cat([mask, mask.new_ones(len(ids), 1)], 1)
        return run(next_ids[:, None])
    return run(X), step
```

最后两个单元格结束一行并运行循环。`_lm_finish` 记录一行为何结束。`generate` 选择路径，把提示组成批量（对没有掩码的模型按相等长度），并运行循环：采样、记录、步进。我们不展示的库辅助函数提供其参数的默认值，经由分词器（tokenizer）的模板渲染聊天提示，并设置随机流。

```{.python .input #d2l-checkpoint-finish}
%%tab pytorch
#@save
def _lm_finish(tokens, logprobs, tokenizer, eos_ids, stop):
    """One row's Generation: a final end token is dropped, and the text is
    cut before the first stop string."""
    reason = 'length'
    if tokens and tokens[-1] in eos_ids:
        tokens, reason = tokens[:-1], 'eos'
    text = tokenizer.decode(tokens)
    cuts = [text.find(s) for s in stop or () if s in text]
    if cuts:
        text, reason = text[:min(cuts)], 'stop'
    if logprobs is not None:
        logprobs = logprobs[:len(tokens)]
    return Generation(text, tokens, logprobs, reason)
```

```{.python .input #d2l-checkpoint-generate}
%%tab pytorch
#@save
@torch.inference_mode()
def generate(model, tokenizer, prompts, max_new_tokens=None, *,
             strategy='greedy', temperature=1.0, k=None, p=None, min_p=None,
             seed=0, eos_token_ids=None, stop=None, chat=False,
             enable_thinking=None, return_logprobs=False, batch_size=8):
    """Continue each prompt (a string, or with chat=True also a list of
    messages) and return one Generation per prompt, in input order.
    strategy is 'greedy' or 'sample' (with truncated_probs's temperature,
    k, p and min_p). stop and eos_token_ids take one item or a list. seed
    is an int or a torch.Generator (one stream for the call) or a list of
    one int per prompt (each prompt's draws then depend only on its seed).
    A sampled text can still depend on the batch: batch and padding change
    the logits by rounding, which can flip a near-tie."""
    max_new_tokens, eos_ids, stop = d2l._lm_stopping(
        model, tokenizer, max_new_tokens, eos_token_ids, stop)
    ids = d2l._lm_prompt_ids(tokenizer, prompts, chat, enable_thinking)
    generators = d2l._lm_generators(seed, len(ids))
    hf = sys.modules.get('transformers')  # loaded if model is one of its
    if hf is not None and isinstance(d2l._lm_unwrap(model),
                                     hf.PreTrainedModel):
        pad = getattr(tokenizer, 'pad_token_id', None) or 0
        start = lambda rows: _lm_hf_steps(model, rows, pad)
        groups = [list(range(len(ids)))]  # left padding: input order
    else:  # no attention mask: batch only prompts of equal length
        if hasattr(model, 'forward_cached'):
            start = lambda rows: _lm_cached_steps(model, rows, max_new_tokens)
        else:
            start = lambda rows: _lm_recompute_steps(model, rows)
        groups = [[i for i in range(len(ids)) if len(ids[i]) == n]
                  for n in sorted({len(r) for r in ids})]
    out = [None] * len(ids)
    for rows in (g[j:j + batch_size] for g in groups
                 for j in range(0, len(g), batch_size)):
        logits, step = start([ids[i] for i in rows])
        gen = generators(rows)
        tokens = [[] for _ in rows]
        logprobs = [[] for _ in rows] if return_logprobs else None
        active = set(range(len(rows)))
        for n in range(max_new_tokens):
            nxt = sample_logits(logits, strategy, temperature, k, p, min_p,
                                gen)
            if return_logprobs:  # under the untruncated distribution
                lp = F.log_softmax(logits.float(), -1).gather(
                    -1, nxt[:, None])[:, 0].tolist()
            for j, token in enumerate(nxt.tolist()):
                if j in active:
                    tokens[j].append(token)
                    if return_logprobs:
                        logprobs[j].append(lp[j])
                    text = tokenizer.decode(tokens[j]) if stop else ''
                    if token in eos_ids or any(s in text for s in stop or ()):
                        active.discard(j)
            if not active or n == max_new_tokens - 1:
                break
            logits = step(nxt)
        for j, i in enumerate(rows):
            out[i] = _lm_finish(tokens[j], logprobs and logprobs[j],
                                tokenizer, eos_ids, stop)
    return out
```

### 贪心一致与接近的并列（Greedy Agreement and Near-Ties）

贪心文本的比较能给 logit 的比较加上什么？它不留情面，因为一个不同的词元改变它之后的一切。然而它并不敏感：词元只在两个最佳候选几乎相等时才改变，而移植可以出错却不经常发生这种事。我们把它用于两个更窄的目的：对照 Transformers 自己的 `generate` 方法检验我们的解码循环，以及看见仅舍入对一段文本做什么。

我们从 28 条文本提示中的每一条生成 64 个词元，用四个模型：移植和 Transformers，分别在 fp32 和 bf16。当两条续写不同时，单元格在第一个不同词元处查找 Transformers 的 fp32 logit 中两个最大者之间的间隙。若移植正确，差别只能在*接近的并列*（near-tie）处出现，那里这个间隙是舍入误差的大小。在 fp32 里那是低于大约 $10^{-4}$ 的间隙，这很少见。在 bf16 里那是大约 0.05 的间隙，这很常见。

```{.python .input #d2l-checkpoint-greedy}
%%tab pytorch
del hf64
release()
ours32 = load_qwen3(QWEN, dtype=torch.float32, device=device)
models = {'ours32': ours32, 'hf32': hf32, 'ours16': ours16, 'hf16': hf16}
gen = {name: [g.token_ids for g in generate(m, tok, texts, NEW_TOKENS)]
       for name, m in models.items()}
eos, agree = set(hf32.generation_config.eos_token_id), 0
for s in range(0, len(texts), 8):  # Transformers' own greedy loop
    batch = tok(texts[s:s + 8], padding=True, padding_side='left',
                return_tensors='pt').to(device)
    with torch.inference_mode():
        out = hf32.generate(**batch, do_sample=False,
                            max_new_tokens=NEW_TOKENS)
    for row, ours in zip(out[:, batch['input_ids'].shape[1]:].tolist(),
                         gen['hf32'][s:s + 8]):
        agree += row[:next((i for i, t in enumerate(row) if t in eos),
                           len(row))] == ours
print(f'generate on hf32 equals hf32.generate: {agree} of {len(texts)}')
assert agree == len(texts)

def first_split(a, b):
    """Index of the first token where two continuations differ, or None."""
    return None if a == b else next(
        (i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a),
                                                                len(b)))

def top2_gap(model, tokenizer, text, tokens):
    """The gap between the two largest logits after text and tokens."""
    X = torch.tensor([tokenizer(text, add_special_tokens=False).input_ids
                      + tokens])
    top = logits(model, X)[0, -1].float().topk(2).values
    return (top[0] - top[1]).item()

ref, bf16_error = gen['hf32'], e16_hf.mean()  # Transformers' bf16 error
for name in ('ours32', 'ours16', 'hf16'):
    split = [first_split(g, r) for g, r in zip(gen[name], ref)]
    diverged = [(i, n) for i, n in enumerate(split) if n is not None]
    gaps = [top2_gap(hf32, tok, texts[i], ref[i][:n])
            for i, n in diverged]
    print(f'{name}: {len(texts) - len(diverged)} of {len(texts)} identical '
          f'to hf32 over {NEW_TOKENS} tokens')
    if diverged:  # where the others first differ, and how close a tie
        print(f'  the others first differ at token '
              f'{np.median([n for _, n in diverged]):g} (median); top-2 gap '
              f'there {min(gaps):.1e} to {max(gaps):.1e},')
        print(f'  below the bf16 logit error ({bf16_error:.1e}) for '
              f'{sum(g < bf16_error for g in gaps)} of {len(gaps)}')
    if name == 'ours32':  # in fp32 only a near-tie may flip a token
        for (i, n), g in zip(diverged, gaps):
            print(f'  prompt {i}: token {n}, near-tie {g < 10 * delta32}')
        assert all(g < 10 * delta32 for g in gaps)
```

我们的循环在全部 28 条提示上复现 Transformers 的贪心循环，并且在 fp32 里移植在每一条上都写出与 Transformers 相同的 64 个词元。在 bf16 里，大约一半续写在途中某处离开 fp32 文本，对移植和 Transformers 都是如此；在那些离开的里面，一半在前二十个词元之内就已经离开。这两个计数依赖于组批，并不给实现排序。要紧的是离开处的间隙。在一半以上的情形里，它小于平均 bf16 logit 误差 0.05，并且从不高于大约 0.2。单个 logit 可以错得远超均值，正如 fp32 运行所示。这就是 bf16 推理的本性：同一个模型，凡是两个词元几乎并列之处，就留给舍入去决定。凡是逐词元比较两次 bf16 运行的人，无论是两个库、两个批量大小还是两块 GPU，都应在怀疑缺陷之前先看间隙。

一致确立之后，我们让移植经由聊天模板回答两个问题，模板的思考模式关闭（:numref:`sec_lm_hf_models`）。模型卡（model card）为带思考的回复推荐一套采样设置，为不带思考的回复推荐另一套。检查点的 `generation_config.json` 里的默认值是第一套，因此单元格自己传入第二套：温度 0.7、top-$k$ 为 20、top-$p$ 为 0.8。

```{.python .input #d2l-checkpoint-chat}
%%tab pytorch
questions = ['What does a key-value cache store, in one sentence?',
             'Name two differences between a base model and a chat model.']
for q, g in zip(questions, generate(  # the card's settings without thinking
        ours16, tok, questions, 32 if SMALL else 128, chat=True,
        enable_thinking=False, strategy='sample', temperature=0.7, k=20,
        p=0.8, seed=0)):
    print(q)
    for line in g.text.splitlines():  # the reply, wrapped
        if line.strip():
            d2l.print_wrapped('  ' + line, width=96)
    print(f'  ({g.finish_reason})')
```

回复流畅，第一条回答了一个我们没有问的问题。没有任何东西告诉这种大小的模型，我们指的是 :numref:`sec_kv-cache` 的缓存而不是键值存储，而一个正确的移植会像复现模型的能力一样忠实地复现它的误解。

### 更大的检查点（Larger Checkpoints）

同一个加载器服务于该家族的其他成员。对 Qwen3-1.7B-Base，我们用 Transformers 的 fp32 logit 代替 fp64 参考来重复 bf16 规则，上面的 bf16 结果允许这样做。Qwen3-8B 有 16 GB 的 bf16 权重，超过我们想在这里加载的，但它的结构可以在没有其数值的情况下被检验。我们用文件头部列出的形状创建 meta 张量，映射它们，并把它们赋给从其配置构建的 `Qwen3GPT`。

```{.python .input #d2l-checkpoint-ladder}
%%tab pytorch
del models, ours32, hf32, ours16, hf16  # models held them too
release()
if not SMALL:  # Qwen3-1.7B-Base: fp32 reference logits kept on the CPU
    hf32, _ = d2l.load_hf(QWEN_17B_BASE, dtype=torch.float32,
                          attn_implementation='eager')
    ref = [logits(hf32, X).cpu() for X in ids.split(4)]
    del hf32
    release()
    hf16, _ = d2l.load_hf(QWEN_17B_BASE, dtype=torch.bfloat16,
                          attn_implementation='eager')
    ours16 = load_qwen3(QWEN_17B_BASE, dtype=torch.bfloat16, device=device)
    e = {name: np.concatenate([mean_abs(logits(m, X), R.to(device))
                               for X, R in zip(ids.split(4), ref)])
         for name, m in (('hf', hf16), ('ours', ours16))}
    rule = port_rule(e['ours'], e['hf'])
    print(f'Qwen3-1.7B-Base, bf16, {len(ids)} prompts: ratio '
          f'{rule_text(rule)}')
    assert rule.verdict == 'passes'
    del hf16, ours16, ref
    release()
# Qwen3-8B: meta tensors with the header's shapes, mapped and assigned
dtypes = {'BF16': torch.bfloat16, 'F16': torch.float16, 'F32': torch.float32}
meta = {name: torch.empty(shape, dtype=dtypes[dtype], device='meta')
        for name, (shape, dtype) in header_8b.items()}
with torch.device('meta'):
    port_8b = Qwen3GPT(**qwen3_gpt_kwargs(cfg_8b))
state_8b = map_qwen3_state_dict(meta, cfg_8b)
port_8b.load_state_dict(state_8b, strict=True, assign=True)
print(f'Qwen3-8B dry run: {len(meta)} tensors consumed, {len(state_8b)} '
      f'keys produced, untied lm_head: {"lm_head.weight" in state_8b}, '
      f'all on meta: {all(p.is_meta for p in port_8b.parameters())}')
assert len(meta) == len(state_8b) and hasattr(port_8b, 'lm_head')
```

1.7B 模型对照即时注意力以大约 0.9 的比率通过。对 0.6B 模型，同一比较给出大约 0.7。我们没有追查这个差别；规则是单侧的，并不追问。8B 模型的干跑消耗全部 399 个张量，其中包括它单独的输出层。干跑证明名称和形状吻合。它不证明任何关于数值的事，一次被忘掉的置换会通过它。

## 定位失败的移植（Localizing a Failing Port）
:label:`subsec_lm_port_layerwise`

假定 logit 规则失败了。它会告诉我们有什么不对，在 310 个张量和十来个设置之中的某处。然而 Transformer 是一串层，误差不能在引起它的那一层之前出现。按执行顺序比较移植的中间结果与 fp64 参考的中间结果，就能找到那一层。

### 每层的相对误差（Relative Error per Layer）

我们在每个块里记录四个张量，按它们被计算的顺序：注意力的输出（`attn_out`）、该输出被加上之后的残差流（residual stream，`resid_mid`）、前馈网络的输出（`mlp_out`），以及块之后的流（`resid_post`）。`collect_hiddens` 用前向钩子捕获它们，`layer_errors` 对每个被捕获的张量 $\mathbf{A}$ 对照 fp64 参考 $\mathbf{A}^{64}$ 计算相对误差 $\|\mathbf{A} - \mathbf{A}^{64}\|_F /
\|\mathbf{A}^{64}\|_F$，对每条提示、每一层和每个捕获点。度量是相对的，因为流从第一个块到最后一个块增长若干数量级。

范数跑遍位置 1 到 $T-1$。位置 0 被留下有两个原因。第一，第一个词元是 :numref:`subsec_kv-cache-sinks` 的注意力汇聚（attention sink），即头在找不到可读之物时把权重放上去的位置，并且在这个模型里，它的隐藏状态在大多数块里比其他每一个都大得多，以至于单它就会决定 Frobenius 范数。第二，第一个词元只注意自己，因此它的注意力输出不依赖于查询或键，二者中任一的缺陷都让它保持精确。

还剩一个定义，并且是应当记住的那个。`first_divergence` 返回按执行顺序的第一个层和捕获点，在该处提示上的中位误差超过*地板*（floor）的十倍：正确实现在同一点和同一精度下所具有的误差。

```{.python .input #d2l-checkpoint-hooks}
%%tab pytorch
#@save
_HIDDEN_POINTS = ('attn_out', 'resid_mid', 'mlp_out', 'resid_post')

#@save
def collect_hiddens(model, input_ids):
    """Per layer, in execution order: the attention output, the residual
    stream after it, the FFN output, and the stream after the block; each
    (layers, batch, T, d) on the CPU, fp64 for an fp64 model, else fp32.
    model is a d2l.GPT or a Transformers Qwen3 model."""
    if isinstance(model, d2l.GPT):
        layers = [(b.attention, b.norm2, b.ffn, b) for b in model.blks]
    else:  # Transformers: attention, second norm and MLP of each layer
        layers = [(b.self_attn, b.post_attention_layernorm, b.mlp, b)
                  for b in model.model.layers]
    dtype = (torch.float64 if next(model.parameters()).dtype == torch.float64
             else torch.float32)
    caps = {name: [] for name in _HIDDEN_POINTS}

    def save(name, x):  # Transformers modules may return tuples
        x = x[0] if isinstance(x, tuple) else x
        caps[name].append(x.detach().to('cpu', dtype))

    handles = []
    try:
        for attn, norm2, ffn, blk in layers:
            handles += [
                attn.register_forward_hook(
                    lambda m, a, y: save('attn_out', y)),
                norm2.register_forward_pre_hook(  # the stream entering norm2
                    lambda m, a: save('resid_mid', a[0])),
                ffn.register_forward_hook(lambda m, a, y: save('mlp_out', y)),
                blk.register_forward_hook(
                    lambda m, a, y: save('resid_post', y))]
        with torch.inference_mode():
            model(input_ids)
    finally:
        for handle in handles:
            handle.remove()
    return {name: torch.stack(caps[name]) for name in _HIDDEN_POINTS}

#@save
def layer_errors(ref, ours, skip_first=1):
    """Relative Frobenius error of each capture of collect_hiddens against a
    reference over positions skip_first, ..., T - 1, per layer, capture
    point and prompt: an array (layers, 4, batch)."""
    errors = []
    for name in _HIDDEN_POINTS:
        r, o = (u[:, :, skip_first:].double().flatten(2)
                for u in (ref[name], ours[name]))
        errors.append(((o - r).norm(dim=-1) / r.norm(dim=-1)).numpy())
    return np.stack(errors, 1)

#@save
def first_divergence(errors, floor, factor=10.0):
    """The first (layer, capture point) in execution order whose median
    error over prompts exceeds factor times the median floor there (the
    clean port's error); None if there is none."""
    above = np.median(errors, -1) > factor * np.median(floor, -1)
    if not above.any():
        return None
    layer, point = np.argwhere(above)[0]  # row-major: layer by layer
    return int(layer), _HIDDEN_POINTS[point]
```

对正确的移植，我们预期没有发散：它的误差应当在每一层都是 Transformers 自己误差的大小。单元格在两种精度下测量两个实现。它打印 28 个块中五个之后流的误差，然后打印移植中位误差与 Transformers 中位误差之比在全部层和捕获点上的范围。当比率离开 0.5 到 2 的带——任一方向的两倍——该行点名那些层以及它们落在哪一侧。如前，移植也在批量 1 和 16 下运行，并且在 bf16 里与带 SDPA 的 Transformers 相比较。

```{.python .input #d2l-checkpoint-layer-errors}
%%tab pytorch
def errors_against(ref_model, models, ids, batch_size=4):
    """layer_errors of each model against ref_model on the ids, in batches
    of batch_size: a dict of arrays (layers, capture points, prompts)."""
    errors = {name: [] for name in models}
    for X in ids.split(batch_size):
        X = X.to(next(ref_model.parameters()).device)
        ref = collect_hiddens(ref_model, X)
        for name, m in models.items():
            errors[name].append(layer_errors(ref, collect_hiddens(m, X)))
    return {name: np.concatenate(e, -1) for name, e in errors.items()}

hf64, _ = d2l.load_hf(QWEN, dtype=torch.float64)
err, err_batch = {}, {}  # err_batch[bits, b]: the port in batches of b
for dtype, bits in ((torch.float32, 32), (torch.bfloat16, 16)):
    ours = load_qwen3(QWEN, dtype=dtype, device=device)
    hf, _ = d2l.load_hf(QWEN, dtype=dtype, attn_implementation='eager')
    err.update(errors_against(hf64, {f'ours{bits}': ours, f'hf{bits}': hf},
                              ids))
    for b in (1, 16):  # batch composition alone
        err_batch[bits, b] = errors_against(hf64, {'': ours}, ids, b)['']
    if bits == 16:  # Transformers' default attention instead of eager
        hf.set_attn_implementation('sdpa')
        err_sdpa16 = errors_against(hf64, {'': hf}, ids)['']
    del ours, hf
    release()
median = {k: np.median(e, -1) for k, e in err.items()}  # (layers, points)
layers = [0, 7, 14, 21, len(median['ours32']) - 1]
print('median relative error of resid_post at layer')
print(' ' * 6 + ''.join(f'{l:>9}' for l in layers))
for k, m in median.items():
    print(f'{k:6}' + ''.join(f'{m[l, 3]:9.1e}' for l in layers))

def ratio_range(e_ours, e_hf):
    """Port over Transformers, medians over prompts: its range over every
    layer and point, and the layers where it falls below 0.5 or rises
    above 2."""
    r = np.median(e_ours, -1) / np.median(e_hf, -1)
    low = sorted(set(np.nonzero(r < 0.5)[0].tolist()))
    high = sorted(set(np.nonzero(r > 2)[0].tolist()))
    return (f'{r.min():.2f} to {r.max():.2f}'
            + (f', below 0.5 at layers {low}' if low else '')
            + (f', above 2 at layers {high}' if high else ''))

print('port / Transformers (eager) over every layer and point')
for bits, name in ((32, 'fp32'), (16, 'bf16')):
    for b, e in ((1, err_batch[bits, 1]), (4, err[f'ours{bits}']),
                 (16, err_batch[bits, 16])):
        print(f'{name}, port in batches of {b:2}: '
              + ratio_range(e, err[f'hf{bits}']))
print('bf16, Transformers with SDPA:   '
      + ratio_range(err['ours16'], err_sdpa16))
```

在 fp32 里，两个实现从第一个块到最后一个都停留在 $10^{-6}$ 附近，它们的比率在每一层、每个捕获点和每个批量大小都停留在带内。移植一路与 Transformers 一致。

在 bf16 里，误差接近 $10^{-2}$，并且在每一层移植的误差都更小：在前几层大约是 Transformers 即时代码的一半，在某些捕获点刚好不到一半，在最后大约四分之三。因此前几层就是输出列为低于 0.5 的那些。这份清单不是警报。在这些层里，移植比即时注意力更接近 fp64 参考，正如它在 bf16 logit 里那样，并且出于同样原因。对照带 SDPA 的 Transformers，每一个比率都落在大约 0.85 到 0.95 之间。于是在每一层，bf16 移植离 fp64 参考都不比 Transformers 的两种注意力实现中的任一种更远。

输出的 fp32 行做第二项工作，并且对后面的内容它更重要。持有一个失败移植的人，没有正确移植可以用来测量地板。幸运的是，fp32 下的 Transformers 就在手边，并且在每一层和每个捕获点，它对照 fp64 参考的误差都在正确移植的两倍以内，无论提示如何组批。Transformers 自己可以当地板。

### 五个移植缺陷（Five Porting Bugs）

要看见方法在工作，我们需要会失败的移植。我们做五个，每一个都由一个疲倦的程序员可能做出的一处小改动，并且每一个都被选成严格核算看不见它。每一个张量仍被消耗，每一个形状仍吻合。

- **B1** 跳过 :eqref:`eq_lm_rope_layout` 的 RoPE 置换。
- **B2** 把 RoPE 基留在本书的 $10^4$。
- **B3** 交换每个前馈网络的门投影和上投影，两个形状相同的矩阵。
- **B4** 按名称作为字符串排序的顺序枚举层，于是 `layers.10` 跟在 `layers.1` 后面，块 2 收到第 10 层的权重。
- **B5** 在每个范数里把 $\epsilon$ 留在本书的 $10^{-5}$。

完全忘掉 QK-Norm 不在清单上，因为核算会立刻拒绝它，正如我们所见：`q_norm` 和 `k_norm` 的增益会留下未被消耗。单元格把每个变体建成一个状态字典和一组改过的构造参数，旁边是正确的移植，表称之为*干净*（clean）。

```{.python .input #d2l-checkpoint-bug-states}
%%tab pytorch
def build(state, cfg, dtype, device, **changes):
    """A Qwen3GPT with some arguments changed and its weights assigned from
    state; load_state_dict(strict=True) does the strict accounting."""
    with torch.device('meta'):
        model = Qwen3GPT(**{**qwen3_gpt_kwargs(cfg), **changes})
    model.load_state_dict({k: v.to(device, dtype) for k, v in state.items()},
                          strict=True, assign=True)
    return model.eval()

def swap_gate_up(state):
    """The gate projection's weights in W_1, the up projection's in W_g."""
    swap = {'W_g': 'W_1', 'W_1': 'W_g'}
    return {'.'.join(swap.get(part, part) for part in k.split('.')): v
            for k, v in state.items()}

def reorder_blocks(state, order):
    """Block j gets the weights of layer order[j]."""
    renamed = {}
    for k, v in state.items():
        parts = k.split('.')
        if parts[0] == 'blks':
            parts[1] = str(order.index(int(parts[1])))
        renamed['.'.join(parts)] = v
    return renamed

hf_state = load_file(huggingface_hub.hf_hub_download(
    QWEN, 'model.safetensors', revision=d2l.HF_REVISIONS[QWEN]))
clean = map_qwen3_state_dict(hf_state, cfg)
order = sorted(range(cfg['num_hidden_layers']), key=str)  # 0, 1, 10, ...
bugs = {  # name: (state dict, changed arguments of Qwen3GPT)
    'clean': (clean, {}),
    'B1 RoPE rows not permuted': (
        map_qwen3_state_dict(hf_state, cfg, rope_layout='none'), {}),
    'B2 rope_theta 1e4': (clean, {'rope_theta': 1e4}),
    'B3 gate and up swapped': (swap_gate_up(clean), {}),
    'B4 layers in string order': (reorder_blocks(clean, order), {}),
    'B5 every epsilon 1e-5': (clean, {'norm_eps': 1e-5})}
del hf_state
```

每个缺陷应当首先在哪里显现？B1 和 B2 在第一个注意力层起作用，B5 在它前面的范数里起作用，因此三者都应当在块 0 的注意力输出处发散，那是我们捕获的第一个点。B3 不动注意力，因此它应当首先在块 0 的第三个捕获点发散，即前馈网络的输出。B4 是有教益的那个：块 0 和 1 持有正确权重，因此这个移植应当一直干净到最后一位，直到块 2 的注意力。

对每个变体，单元格报告第一次发散以及那里的误差作为地板的倍数。我们确实拥有一个正确移植，因此单元格取其 fp32 误差作为地板。移植者会取 Transformers 的，因此单元格用那个地板重复搜索，并数出答案保持相同的移植。表加上两条 logit 规则的裁决。它的最后一列回答它自己的问题：在 32 条提示的 2,048 个位置中，有多少个位置上变体最可能的下一个词元是 fp64 参考的那个？

```{.python .input #d2l-checkpoint-bugs}
%%tab pytorch
floor, found = err['ours32'], {}  # floor: the clean port's layer errors
for name, (state, changes) in bugs.items():
    bug32, bug16 = (build(state, cfg, dtype, device, **changes)
                    for dtype in (torch.float32, torch.bfloat16))
    errors, e32, e16, top1 = [], [], [], 0
    for X in ids.split(4):
        X = X.to(device)
        errors.append(layer_errors(collect_hiddens(hf64, X),
                                   collect_hiddens(bug32, X)))
        L64, L32 = logits(hf64, X), logits(bug32, X)
        e32.append(mean_abs(L32, L64))
        e16.append(mean_abs(logits(bug16, X), L64))
        top1 += (L32.argmax(-1) == L64.argmax(-1)).sum().item()
    del bug32, bug16, L64, L32
    release()
    errors = np.concatenate(errors, -1)  # (layers, points, prompts)
    e32, e16 = np.concatenate(e32), np.concatenate(e16)
    found[name] = dict(errors=errors, where=first_divergence(errors, floor),
                       rules=(port_rule(e32, e32_hf), port_rule(e16, e16_hf)),
                       e16=e16, top1=top1)
del hf64
release()
print('every state dict passes strict accounting (load_state_dict)')
print(f'{"":26}{"diverges at":14}{"x clean":>9}  {"fp32 rule":15}'
      f'{"bf16 rule":15}top-1 of {ids.numel():,}')
for name, f in found.items():
    there, times = 'none', '-'
    if f['where'] is not None:
        layer, point = f['where']
        j = _HIDDEN_POINTS.index(point)
        over = np.median(f['errors'][layer, j]) / np.median(floor[layer, j])
        there, times = f'{layer}, {point}', f'{over:.2g}'
    print(f'{name:26}{there:14}{times:>9}  ' + ''.join(
        f'{f"{r.ratio:.2g} {r.verdict}":15}' for r in f['rules'])
        + f'{f["top1"]:>5}')
same = {name: first_divergence(f['errors'], err['hf32']) == f['where']
        for name, f in found.items()}  # the floor a porter has
print('the same first divergence with Transformers fp32 as the floor: '
      f'{sum(same.values())} of {len(same)}')
b4 = found['B4 layers in string order']
exact = np.array_equal(b4['errors'][:2], found['clean']['errors'][:2])
print(f'B4: blocks 0 and 1 bitwise equal to the clean port: {exact}')
# blocks 0 and 1 are correct; bitwise only on a deterministic device
assert b4['where'] == (2, 'attn_out') and (exact or not deterministic)
assert found['clean']['where'] is None
if not SMALL:  # the clean port passes both logit rules, B1-B4 fail both
    assert all(r.verdict == 'passes' for r in found['clean']['rules'])
    assert all(r.verdict == 'fails' for name, f in found.items()
               if name[:2] in ('B1', 'B2', 'B3', 'B4') for r in f['rules'])
```

每一项预测都成立。每个缺陷首先在它首先起作用之处发散，它在该点的误差比干净移植的高四到六个数量级。因此无论是十倍的阈值还是地板，都不是精细的选择。特别是，移植者所拥有的地板同样好用：用 fp32 下的 Transformers 代替干净移植，输出对全部六个移植报告同样的第一次发散，其中包括干净移植的“无”。几乎不可能不是这样。fp32 下的 Transformers 在每一层都在干净移植的两倍以内，而两倍对照四个数量级不可能要紧。前四个缺陷也使两条 logit 规则失败，fp32 规则的比率高于 $10^5$，bf16 规则的比率从 11 到 77。

最后一列显示一段文本能证明的多么少。带着错误的 RoPE 基，B2 仍在五个位置中的四个上与 fp64 参考在最可能的下一个词元上一致。若用一小把采样句子来评判，这样一个移植很容易通过。B5 在 2,048 个位置中不到十个上不一致，几乎不比干净移植更经常。流畅文本显示移植的大部分是对的，而移植必须在全部之中都对。

### logit 检查的限度（Limits of a Logit Check）

B5 与其他缺陷不同。fp32 规则以大约 2,000 的比率拒绝它。bf16 规则以 0.77 的比率接受它，旁边是干净移植的 0.73。为什么错误的 $\epsilon$ 在 bf16 里看不见，并且既然 $\epsilon$ 是为数值安全加上的一个小数，它到底为何要紧？

RMSNorm 把其输入 $\mathbf{x}$ 除以 $\sqrt{m + \epsilon}$，其中 $m$ 是 $\mathbf{x}$ 坐标的均方。把 $\epsilon$ 换成 $\epsilon'$，把输出按 $\sqrt{(m + \epsilon)/(m + \epsilon')}$ 重新缩放。对 $m \gg \epsilon'$，这是大约

$$\frac{\epsilon' - \epsilon}{2m}.$$

的相对变化。错误的 $\epsilon$ 在输入很大时无害，在输入很小时要紧。单元格打印第一个块和最后一个块每个范数输入处的 $m$，以及评判 B5 所需的数。

```{.python .input #d2l-checkpoint-b5}
%%tab pytorch
def mean_square(m, key):  # a hook: mean of x^2 per token, its median
    def hook(module, args):  # over the tokens after the first
        m[key] = (args[0][:, 1:].float() ** 2).mean(-1).median().item()
    return hook

clean32, m = build(clean, cfg, torch.float32, device), {}
norms, last = ('norm1', 'q_norm', 'k_norm', 'norm2'), len(clean32.blks) - 1
for layer in (0, last):  # the input of every norm of the first, last block
    blk = clean32.blks[layer]
    for n, module in zip(norms, (blk.norm1, blk.attention.q_norm,
                                 blk.attention.k_norm, blk.norm2)):
        module.register_forward_pre_hook(mean_square(m, (layer, n)))
logits(clean32, ids[:4])
del clean32, clean
release()
print('m, the mean square of the input of each norm (clean port, fp32)')
print(f'{"layer":>5}' + ''.join(f'{n:>9}' for n in norms))
for layer in (0, last):
    print(f'{layer:5}' + ''.join(f'{m[layer, n]:9.1e}' for n in norms))
b5, ok = found['B5 every epsilon 1e-5'], found['clean']
print(f'median relative error of resid_post at layer 0 and layer {last}')
for name, e in (('B5, fp32', b5['errors']), ('clean, fp32', ok['errors']),
                ('clean, bf16', err['ours16'])):
    print(f'  {name:12}' + ''.join(f'{np.median(e[l, 3]):9.1e}'
                                   for l in (0, last)))
for name, f in (('clean', ok), ('B5', b5)):
    print(f'{name}: fp32 rule {rule_text(f["rules"][0])}; bf16 rule '
          f'{rule_text(f["rules"][1])}')
ratio, (lo, hi) = ratio_interval(b5['e16'], ok['e16'])
print(f"B5's bf16 logit error against the clean port's: {ratio - 1:+.0%} "
      f'[{lo - 1:+.0%}, {hi - 1:+.0%}]')
```

模型的第一个范数读取词元嵌入，其均方是 $7.3\times10^{-4}$。那里公式给出 $4.5\times10^{-6} / 7.3\times10^{-4} \approx 0.6\%$，块 0 之后流的测得误差是 0.45%，是所预测的大小。在最后一个块，$m$ 是几百，公式给出大约 $10^{-8}$，小于一次 fp32 舍入。错误的 $\epsilon$ 在网络入口处造成损害，那里流仍然很小，后面的块把损害带下去。这就是逐层比较找到它的地方：B5 首先在块 0 的注意力输出处发散，那是我们在 `norm1` 之后捕获的第一个点。

现在与舍入比较。一次 bf16 舍入把一个数改变最多 $2^{-8} \approx 0.4\%$，bf16 下的干净移植在块 0 之后离 fp64 参考 0.5%，在块 27 之后 1%。B5 的误差在第一个块与那一样大，在最后一个更小。在其 bf16 logit 里，B5 比干净移植离 fp64 参考远大约 6%，区间排除零。因此缺陷可以在 bf16 里被检测到，但只有已经拥有正确移植来比较的人才能，而这样的人没有缺陷可找。对照 Transformers，仅组批就把一个正确移植在 0.71 和 0.76 之间移动，0.77 的比率不引起怀疑。我们说过比率的第二位数字意义不大。在这里它将不得不承担整个裁决。

六个移植落在正确实现的 fp32 误差与 bf16 误差之间的何处？最后一个单元格画出每个块之后流的误差，左边两种精度，右边缺陷，同一尺度。

```{.python .input #d2l-checkpoint-divergence-plot}
%%tab pytorch
resid_post = lambda e: np.median(e[:, 3], -1)  # median over prompts
precision = [resid_post(err[k]) for k in ('ours32', 'hf32', 'ours16', 'hf16')]
# right: the clean port in fp32 (from the bug cell) and in bf16, then B1-B5
porting = [resid_post(f['errors']) for f in found.values()]
porting.insert(1, precision[2])
names = ['clean fp32', 'clean bf16'] + [name.split()[0] for name in found][1:]
ylim = (min(map(min, precision + porting)) / 2,  # one scale for both
        max(map(max, precision + porting)) * 2)
# black and grey: a correct implementation in fp32 and bf16, in both panels
_, axes = d2l.plt.subplots(1, 2, figsize=(6.4, 3), sharey=True)
left = ['port fp32', 'Transformers fp32', 'port bf16', 'Transformers bf16']
with d2l.plt.rc_context({'legend.fontsize': 'small'}):
    d2l.plot(np.arange(len(floor)), precision, 'layer', 'relative error',
             left, ylim=ylim, yscale='log',
             fmts=('k-', 'k--', 'C7-', 'C7--'), axes=axes[0])
    d2l.plot(np.arange(len(floor)), porting, 'layer', None, names,
             ylim=ylim, yscale='log',
             fmts=('k-', 'C7-', 'C0-', 'C1-', 'C2-', 'C3-', 'C4-'),
             axes=axes[1])
    for ax, labels, ncol in ((axes[0], left, 2), (axes[1], names, 4)):
        ax.legend(labels, ncol=ncol, loc='lower center', frameon=False,
                  bbox_to_anchor=(0.5, 1), columnspacing=0.7,
                  handlelength=1.3)  # above the panel, clear of the curves
```

黑色曲线属于 fp32 下的正确实现，灰色属于 bf16 下的正确实现，两个面板都是如此。左边，移植（实线）与带即时注意力的 Transformers（虚线）在 fp32 里重合，在 bf16 里靠得很近。右边，黑色和灰色曲线再次是干净移植，缺陷用颜色。B1、B2 和 B3 从第一个块起就远在二者之上，B3 结束时高于 100。它产生的流到那时比它应当复现的大一百倍以上。B4 跟随黑色曲线两个块，然后离开它。B5 几乎平坦地跑，比黑色曲线高数千倍。应当拿来与它比较的是灰色曲线。B5 从它的高度开始，结束时大约低五倍：在任何深度，错误的 $\epsilon$ 都不升到正确 bf16 运行的舍入误差之上。

我们是否应当关心一个不大于正确运行舍入的误差？只在 bf16 里采样文本的读者几乎不必关心，假装不是这样是错的。但舍入没有偏好方向，而错误的 $\epsilon$ 有一个：它对每个词元、在每一次运行里，都把第一个范数的输出缩短大约百分之零点五。凡是以 fp32 运行权重的人，带着比正确移植大 2,000 倍的误差。凡是对许多提示取平均以测量一个小效应的人——比如说量化给模型带来的代价——会把大部分舍入平均掉，并留下偏置。关于 B5 的单元格在分辨一个 6% 的差别时正是这样做的，那个差别埋在大得多的舍入之下。因此对照 fp64 在 fp32 里检查移植，即使是只会以 bf16 运行的移植。半精度足以运行一个模型，却太粗，不足以检查一个。

移植被验证之后，模型不再有我们自己造成的意外。它写出什么，由它的权重以及给它读的词元决定。我们会称为模型能力的东西，有多少由后者——提示——决定，是下一个问题。

## 小结

后面各章在本书自己的代码里微调、量化并拆开 Qwen3 模型，因此本节确保代码计算的是已发布模型，而不是它的近亲。一次移植是一份与 `d2l.GPT` 的差别清单，变成子类，以及带严格核算的权重映射。对 Qwen3，映射包括两种旋转坐标配对之间的一次置换。移植是否计算正确的函数，对照 fp64 下的 Transformers 来决定。移植离这个参考可以不比工作精度下 Transformers 误差的 1.5 倍更远，两个程序以同样方式组批。匹配参考实现包括匹配其舍入，直到旋转频率的表达式。Qwen3-0.6B 在 fp32 和 bf16 里通过，在其 logit 和每一层。它在 fp32 里的贪心文本在全部 28 条提示上就是 Transformers 的，在 bf16 里文本在两个词元几乎并列之处分开。失败的移植由它的误差离开正确实现误差的第一层来定位。bf16 下 logit 的比较——已发布权重通常运行的精度——看不见 bf16 舍入大小的误差，例如错误的 $\epsilon$。fp32 检查拒绝它，逐层比较在第一个块找到它。因此对照 fp64 在 fp32 里检查移植，无论它将在何种精度下运行。

## 练习

1. [code] **不绑定的输出层。** Qwen3-8B 有自己的输出层，本节只在形状上检验了移植对它的处理。
    1. 从 Qwen3-0.6B 和 Qwen3-8B 的头部（`d2l.safetensors_header`），计算每个模型中嵌入和输出层所持有的参数份额，绑定层计一次。不绑定会给 0.6B 模型增加什么，以参数和 bf16 字节计？为什么大模型比小模型更容易负担自己的输出层？
    1. 可选，对一块有超过 20 GB 空闲内存和大约 40 GB 主存的 GPU：在 CPU 上计算 Qwen3-8B 对八条提示的 Transformers fp32 logit，然后依次加载 `d2l.load_qwen3(QWEN_8B)` 和 bf16 下的 Transformers，并施加 bf16 规则。这是用不绑定输出层的真实权重所做的唯一检验。
    1. 说出处理 `lm_head.weight` 时的一个错误，本节的干跑接受它，而用真实权重的检验拒绝它。你不必已经运行上一部分就能回答。

1. **宽度 4 的头的置换。** 设 $d_h = 4$，两个频率为 $\omega_0$ 和 $\omega_1$。
    1. 把本书的旋转 $\mathbf{R}_t$、Transformers 的旋转 $\mathbf{R}'_t$ 和置换 $\mathbf{P}$ 写成 $4 \times 4$ 矩阵，并验证 $\mathbf{R}_t \mathbf{P} = \mathbf{P} \mathbf{R}'_t$。
    1. 假定 `q_proj` 的行被置换而 `k_proj` 的行没有。证明位置 $s$ 的查询 $\mathbf{q}$ 与位置 $t$ 的键 $\mathbf{k}$ 的得分仍只通过 $t - s$ 依赖于位置，但等于 $\mathbf{q}^\top \mathbf{P}^\top \mathbf{R}_{t-s}\, \mathbf{k}$，而正确移植计算 $\mathbf{q}^\top \mathbf{P}^\top \mathbf{R}_{t-s}\, \mathbf{P}\mathbf{k}$。已经在 $s = t$ 时得分就是错的。它把查询和键的哪些坐标乘在一起？
    1. 解释为什么 `v_proj` 和 `o_proj` 不需要置换，以及为什么一个一致地置换 `v_proj` 的行和 `o_proj` 的列的移植也会是正确的。

1. **错误 $\epsilon$ 的大小。**
    1. 推导 RMSNorm 输出的相对变化 $(\epsilon' - \epsilon)/(2m)$。本节对模型的第一个范数求了它的值。对关于 B5 的单元格打印的另外七个 $m$ 值求它。第一个范数超过下一个最大的多少倍？由此估计一个在除第一个之外每个范数里 $\epsilon$ 都错的移植的误差。
    1. 对哪些 $m$，从 $\epsilon = 10^{-6}$ 到 $\epsilon' = 10^{-5}$ 的变化等于一次 $2^{-24}$ 的 fp32 舍入，对哪些 $m$ 等于一次 $2^{-8}$ 的 bf16 舍入？用第二个值解释为什么 B5 在第一个块的 bf16 里处于临界。
    1. 块 0 中 `norm1` 的输出小了因子 $1 - \delta$。证明在有 QK-Norm 时，注意力权重几乎不变，注意力输出以同一因子 $1 - \delta$ 一阶变化。把 $\delta$ 与 B5 在块 0 的 `attn_out` 处的中位误差相比较，你可以从 `found` 读出它。

1. [code] **作为位置函数的错误配对。** 用 `map_qwen3_state_dict(..., rope_layout='none')` 构建缺陷 B1，并在长提示的一段 512 词元上以 fp32 运行它。
    1. 画出它的 logit 与正确移植的 logit 之间的平均绝对差对照位置。解释为什么位置 0 是精确的。
    1. 描述误差在最初几个词元之外如何依赖于位置。用最大频率 $\omega_0 = 1$ 解释为什么错误配对——不同于长提示实验里舍入不同的频率——不需要长程就能造成损害。

1. [code] **成组的提示。** 32 条提示是八组、每组四条同类（行 $4c$ 到 $4c+3$ 构成组 $c$），`ratio_interval` 把它们当作独立来重采样。
    1. 改写 `ratio_interval` 以重采样整组，并把它施加到 `e32_ours` 与 `e32_hf` 以及 `e16_ours` 与 `e16_hf`。区间是否变宽，规则的裁决是否改变？
    1. 打印移植和 Transformers 每一组的平均 bf16 误差。哪类提示有最大误差，两个误差的比率是否比任一误差在各组之间更稳定？

1. [code] **采样与舍入。** 用 `strategy='sample'`、`p=0.95`、`batch_size=1` 以及每条提示一个随机种子调用 `d2l.generate`。
    1. 用 fp32 移植和 fp32 Transformers 模型为 28 条文本提示生成 64 个词元。在多少条提示上二者产生相同文本？用两个 bf16 模型重复。
    1. 现在单独运行 bf16 Transformers 模型，一次用 `batch_size=1`，一次用 `batch_size=8`。全部 28 条提示都有 64 个词元，因此两次运行都没有填充。解释为什么某些提示的样本改变了，尽管它们的随机数相同并且采样器是正确的。
    1. 采样文本是否比本节的贪心文本更早或更晚分开？用 bf16 logit 误差的大小解释你的发现。

1. [code] **移植者所拥有的地板。** 移植者没有正确移植，从 fp32 下的 Transformers 取 `first_divergence` 的地板，`err['hf32']`。用这个地板和十倍因子，本节对全部六个移植找到了与用正确移植地板时相同的第一次发散。
    1. 因子可以小到多少，才会使一个以批量 1、4 或 16 运行的正确移植（`err['ours32']` 和 `err_batch`）对照这个地板被报告？与五个缺陷中某一个发散时地板的最小倍数相比较。十倍因子在两侧留下多少余地？
    1. 从本节的数字预测，若移植和地板都在 bf16 下运行，逐层比较是否会报告 B5。然后核对：重新加载 fp64 参考，从其在 `bugs` 中的条目以 bf16 构建 B5，并用 `err['hf16']` 作为地板。

1. [code] **RMSNorm 里的两次舍入。** ● 本节把对照 Transformers 融合计算核的 bf16 比率 0.9 的一部分，归因于 RMSNorm 中舍入的顺序。检验这个解释。
    1. 写一个带 `nn.RMSNorm` 接口的模块，在 fp32 里归一化，舍入到输入的精度，然后乘以增益，并在随机 bf16 输入上把它的误差与 `nn.RMSNorm` 的相比较，以 fp64 计算作为真相。
    1. 用你的模块替换 bf16 移植的每一个范数，并对照带 SDPA 注意力的 Transformers 重复 bf16 规则。比率离 1 的距离有多少由范数解释？
    1. 以干净 bf16 移植为地板，`first_divergence` 是否报告你修改后的移植？说出十倍因子能定位什么、不能定位什么。

1. [extended] **另一个家族。** ●● 选择 :numref:`tab_modern-recipe` 中除 Qwen3 之外、你能访问其文件的一个稠密模型家族，并阅读其最小已发布检查点的配置和文件头部。
    1. 以 :numref:`tab_lm_qwen3_gaps` 的格式，列出它与 `d2l.GPT` 的差别。哪些行被 `Qwen3Attention` 和 `Qwen3GPT` 的参数覆盖，哪些需要新参数或新子类？
    1. 写出带严格核算的权重映射，并从参考实现的代码决定 RoPE 配对是否需要置换。
    1. 施加 fp32 规则和逐层比较。若规则失败，报告第一次发散以及它把你带到了哪里。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §18.2]{.kicker}

用本书自己的代码运行已发布检查点<br>
**把块当作差异 · 严格的权重映射 · 两种精度下的一条容差规则 · 定位失败的移植**
:::
:::

::: {.slide title="移植可以加载、写出流畅文本，并且仍然是错的（A Port Can Load, Write Fluent Text, and Still Be Wrong）"}
[问题]{.kicker}

Qwen3-0.6B 是 596,049,920 个数，随 Transformers 库发布。我们把它们加载进自己的 `d2l.GPT` 代码，每一个形状都吻合。两个错误常数，以及最可能的下一个词元仍是 Transformers 的那个的频率：

| 常数 | 错 | 对 | 最高词元被保留 |
|:--|:--|:--|:--|
| RoPE 基 | $10^4$ | $10^6$ | 五个位置中的四个 |
| RMSNorm $\epsilon$ | $10^{-5}$ | $10^{-6}$ | 超过 99% |

::: {.d2l-note .warn}
正确意味着与**什么**相同，精确到**哪一位**？
:::
:::

::: {.slide title="学完这套幻灯片，你将能够（By the End of This Deck You Can）"}
[目标]{.kicker}

- 列出已发布块与 `d2l.GPT` 的差别，并把清单变成子类；
- 写出核算每一个张量的权重映射，带两种 RoPE 布局之间的置换；
- 用测得的容差而不是手挑的容差来决定一致；
- 把失败的移植定位到首先发散的那一层；
- 说出 bf16 logit 检查看不见什么，以及应当改跑什么。

**贯穿例子：**Qwen3-0.6B（28 个宽度 1,024 的块，16 个宽度 128 的头，8 个键值头），32 条 64 词元的提示。
:::

::: {.slide title="后面各节在这个模型上测量，因此我们先检查它（Later Sections Measure on This Model, So We Check It First）"}
[本节位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 乐章 | 节 |
|---|---|
| 打开一个检查点 | 用 Hugging Face 使用预训练模型 |
| | **用本书自己的代码运行已发布检查点** |
| 测量它 | 提示与上下文学习 |
| | 给语言模型打分 |
| | 评测套件、评判者与误差条 |
| 内部与外部 | 可解释性 |
| | API 之后的模型 |
:::

::: {.col .narrow}
- **用到：**`d2l.GPT`、RoPE、键值缓存、GPT-2 的名称映射、safetensors 头部。
- **略去：**Qwen3.5 和其他混合模型，其循环层在架构章移植。
- **为何现在：**一个差百分之零点几的常数会移动后面每一次测量。
:::
:::
:::

::: {.slide title="在 Qwen3 的大小下，只有本书块的范数吻合（At Qwen3's Size, Only the Norms of the Book's Block Fit）"}
用 Qwen3-0.6B 的宽度构建的 `d2l.GPT`，对照已发布文件的第 0 层。形状读作（输出，输入）。

| 角色 | `d2l.GPT` | Qwen3-0.6B |
|:--|:--|:--|
| 查询、键、值 | `W_qkv` (2048, 1024) | `q_proj` (2048, 1024)、`k_proj`、`v_proj` (1024, 1024) |
| 注意力输出 | `W_o` (1024, 1024) | `o_proj` (1024, 2048) |
| 查询、键范数 | 无 | `q_norm`、`k_norm` (128) |
| FFN 门、上 | `W_g`、`W_1` (2731, 1024) | `gate_proj`、`up_proj` (3072, 1024) |
| FFN 下 | `W_2` (1024, 2731) | `down_proj` (1024, 3072) |
| 块范数 | `norm1`、`norm2` (1024) | 两个范数 (1024) |

**检查：**`W_qkv` 和 `q_proj` 都是 (2048, 1024)。它们吻合吗？

::: {.fragment .fade-up}
不。`W_qkv` 把 1,024 行查询叠在 512 行键和 512 行值上。`q_proj` 只持有查询：16 个宽度 128 的头。
:::
:::

::: {.slide title="九项设置分开两个模型（Nine Settings Separate the Two Models）"}
| 设置 | `d2l.GPT` | Qwen3-0.6B |
|:--|:--|:--|
| 头宽度 $d_h$ | 1,024 / 16 = 64 | 128 |
| 查询宽度，16 个头 | 1,024 | 2,048 |
| 投影 | 融合的 `W_qkv` | `q_proj`、`k_proj`、`v_proj` |
| QK-Norm | 无 | 每个头一个 RMSNorm，在 RoPE 之前 |
| RoPE 基 $\theta$ | $10^4$ | $10^6$ |
| RoPE 对 | $(2i, 2i+1)$ | $(i, i + d_h/2)$ |
| FFN 宽度 | 2,731 | 3,072 |
| RMSNorm $\epsilon$ | $10^{-5}$ | $10^{-6}$ |
| 输出层 | 绑定 | 绑定；在 Qwen3-8B 中不绑定 |

::: {.d2l-note}
八行是两个子类的设置。RoPE 对是所存储权重的性质，权重映射处理它们。
:::
:::

::: {.slide title="QK-Norm 与更宽的头是一个注意力子类（QK-Norm and a Wider Head Are One Attention Subclass）"}
```{.python #d2l-checkpoint-exercises-1}
def qkv(self, X, offset=0, tables=None):
    B, T, _ = X.shape
    q = self.W_q(X).reshape(B, T, self.num_heads, self.head_dim)
    k = self.W_k(X).reshape(B, T, self.num_kv_heads, self.head_dim)
    v = self.W_v(X).reshape(B, T, self.num_kv_heads, self.head_dim)
    q, k = self.q_norm(q), self.k_norm(k)   # QK-norm, per head
    q, k, v = (u.transpose(1, 2) for u in (q, k, v))
    q, k = (d2l.rope(u, tables=tables) for u in (q, k))
    return q, k, v                          # (B, heads, T, d_h)
```

- QK-Norm：每个头的查询和键上的一个 RMSNorm，在旋转之前。它使注意力 logit 不随权重增长。
- `head_dim` = 128 是一个参数：16 个头给出宽度 2,048 的查询。
- 融合注意力计算核从 `d2l.CausalAttention` 继承。
:::

::: {.slide title="关掉其特征后，子类就是本书的 GPT（With Its Features Off, the Subclass Is the Book's GPT）"}
@!d2l-checkpoint-generalization

- `Qwen3GPT(d2l.GPT)` 替换父类的 `CausalAttention`，经由 `ffn_factory` 传入其 SwiGLU，设置 $\epsilon$，若不绑定则加上 `lm_head`。
- 检验：一个小型 `d2l.GPT` 的权重放进没有 QK-Norm、带本书常数的 `Qwen3GPT`。第 1 行比较 logit，第 2 行比较键值缓存路径与完整前向传播。

::: {.d2l-note}
子类推广本书的模型：为 `d2l.GPT` 写的代码可以在它上面运行。
:::
:::

::: {.slide title="严格映射核算每一个张量（A Strict Map Accounts for Every Tensor）"}
@!d2l-checkpoint-strict-accounting

- 311 = 28 层 $\times$ 11 个张量 + 嵌入 + 最终范数 + 嵌入的一份存储副本（已核实，丢掉）。
- **严格核算：**没有张量剩下，没有名称未被填上（这里删掉了一个 `k_norm`），然后严格加载。
- 移植、配置和文件头部各自计数 596,049,920 个参数。

::: {.d2l-note .warn}
`load_state_dict(strict=True)` 只看见模型一侧。没有 QK-Norm 的移植会严格加载，并在文件里留下每层两个张量。
:::
:::

::: {.slide title="两种 RoPE 布局相差四个张量的一次置换（The Two RoPE Layouts Differ by a Permutation of Four Tensors）"}
::: {.cols .vc}
::: {.col .fig .big}
![](../img/mdl-lm-pretrained-weight-map.svg){height=520px}
:::

::: {.col}
- Transformers 旋转对 $(i, i + d_h/2)$，本书旋转对 $(2i, 2i+1)$，角度相同。
- 橙色：`q_proj`、`k_proj` 的行以及 `q_norm`、`k_norm` 的增益在每个头内部被置换。
- 其余一切被改名。
:::
:::
:::

::: {.slide title="被置换的查询和键复现 Transformers 的得分（Permuted Queries and Keys Reproduce Transformers' Scores）"}
$$\mathbf{R}_t \mathbf{P} = \mathbf{P} \mathbf{R}'_t
\;\Longrightarrow\;
(\mathbf{R}_s \mathbf{P}\mathbf{q})^\top (\mathbf{R}_t \mathbf{P}\mathbf{k})
= (\mathbf{R}'_s \mathbf{q})^\top (\mathbf{R}'_t \mathbf{k})$$

$\mathbf{R}_t$、$\mathbf{R}'_t$：本书与 Transformers 在位置 $t$ 的旋转。$\mathbf{P}$：$(\mathbf{P}\mathbf{x})_{2i} = x_i$，$(\mathbf{P}\mathbf{x})_{2i+1} = x_{i + d_h/2}$，且 $\mathbf{P}^\top \mathbf{P} = \mathbf{I}$。

- `q_proj`、`k_proj` 的行和两个增益都被置换：得分与 Transformers 的一致到 fp32 舍入。
- QK-Norm 的增益未被置换：最大差是最大得分的 80%。

::: {.d2l-note .warn}
QK-Norm 坐在投影与旋转之间，因此其增益必须随坐标移动。忘掉它不改变任何形状。
:::
:::

::: {.slide title="检查：宽度 4 的头的置换（Check: The Permutation for a Head of Width 4）"}
[检查]{.kicker}

$d_h = 4$。Transformers 旋转对 $(x_0, x_2)$ 和 $(x_1, x_3)$；本书旋转坐标 $(0, 1)$ 和 $(2, 3)$。哪个下标 `idx` 重排 `q_proj` 的行？`v_proj` 也必须被置换吗？

::: {.fragment .fade-up}
- `idx = [0, 2, 1, 3]`：移植的第 $j$ 行是文件的第 `idx[j]` 行。
- 不。值从不被旋转，因此 `v_proj` 和 `o_proj` 保持其顺序。
:::
:::

::: {.slide title="规则：离 fp64 不比 Transformers 自己更远（The Rule: No Further from fp64 Than Transformers Itself）"}
$$e^b_\textrm{ours} \le 1.5\, e^b_\textrm{HF},
\qquad e^b = \textrm{mean}\,\bigl|\mathbf{L}^b - \mathbf{L}^{64}\bigr|$$

$\mathbf{L}^{64}$：fp64（双精度）下 Transformers 的 logit，即 fp64 参考。$b$：工作精度，32（fp32）或 16（bf16）。HF：注意力被逐运算写出的 Transformers（即时）。Ours：移植。

- 两个正确程序因舍入而不同，因此容差被测量。
- 比率的区间：成对重采样 32 条提示，2,000 次（自助法）。仅当整个 95% 区间至多为 1.5 时通过。
:::

::: {.slide title="在 fp32 里移植离 fp64 与 Transformers 一样近（In fp32 the Port Is as Close to fp64 as Transformers Is）"}
@!d2l-checkpoint-fp32-check

- 两个误差都大约 $4 \times 10^{-6}$；没有 logit 相差超过大约 $10^{-4}$；两次运行给出相同的位。
- 左列：只有移植的批量大小改变，比率从 0.8 移到 1.2。右列：相等批量，比率大约 1。

::: {.d2l-note .warn}
提示上的区间对组批什么也不说。在两个程序以同样方式组批时施加规则。
:::
:::

::: {.slide title="匹配参考包括其角度的舍入（Matching a Reference Includes Its Rounding of the Angles）"}
一条 4,096 词元的提示，以及在移植里计算 RoPE 对 $i$ 的频率的三种方式。规则对照两个 fp64 参考的比率：

| 移植的频率 | 原样的 fp64 Transformers（fp32 角度） | 带 fp64 角度的同一模型 |
|:--|:--|:--|
| $1/\theta^{2i/d_h}$，如 Transformers | 大约 1，通过 | 大约 1，通过 |
| $\theta^{-2i/d_h}$，如本书 | 大约 2，**失败** | 大约 1，通过 |
| fp64 下的角度和表 | 大约 4.5，**失败** | 大约 0.25，通过 |

- 在 fp32 里，64 个频率中有 24 个在最后一位不同。在位置 4,095，角度相差 $2.4 \times 10^{-4}$。
- 规则测量与 Transformers 的一致，包括其舍入。

::: {.d2l-note}
用参考实现的表达式、在其精度下计算移植的常数。
:::
:::

::: {.slide title="在 bf16 里误差大 10,000 倍，移植通过（In bf16 the Errors Are 10,000 Times Larger, and the Port Passes）"}
bf16 下对照 fp64 参考的平均 logit 误差，32 条提示：

| Transformers 中的注意力 | 其误差 | 移植的误差 | 比率 |
|:--|:--|:--|
| 写出（即时） | 0.05 | 0.035 | 大约 0.7，通过 |
| 融合计算核（SDPA，其默认） | 0.04 | 0.035 | 大约 0.9，通过 |

- 在 fp32 里两个误差都是 $4 \times 10^{-6}$。
- 程序在不同地方舍入。低于 1 的比率不是移植的功劳。
- 组批把比率在 0.71 和 0.76 之间移动。

::: {.d2l-note .warn}
固定在 $10^{-3}$ 的容差对两种精度都不合适：最差的 fp32 logit 在它之内 10 倍，平均 bf16 logit 在它之外 50 倍。
:::
:::

::: {.slide title="检查：舍入能否翻转一个贪心词元？（Check: Can Rounding Flip a Greedy Token?）"}
[检查]{.kicker}

在 fp32 里没有 logit 偏离超过大约 $10^{-4}$。在 bf16 里平均 logit 误差是 0.05。在某一步，两个最佳词元相差 0.01。移植和 Transformers 在哪种精度下可能做出不同选择，这对 64 个词元的贪心续写意味着什么？

::: {.fragment .fade-up}
- 只在 bf16 里。一个不同的词元改变其后所有词元。
- fp32：文本完全相同，除非某个间隙落到 $10^{-4}$ 以下。bf16：文本在这样的接近并列处分开。
:::
:::

::: {.slide title="一个解码循环驱动移植、Transformers 以及任何模块（One Decoding Loop Drives the Port, Transformers, and Any Module）"}
| 模型 | 下一个 logit 来自 | 批量 |
|:--|:--|:--|
| `Qwen3GPT` | 其键值缓存 | 等长提示 |
| Transformers | 其自己的缓存、左填充、从掩码计数的位置 | 任意长度 |
| 任何 `ids -> logits` 模块 | 完整重计算 | 等长提示 |

```{.python #d2l-checkpoint-exercises-2}
logits, step = start(prompt_ids)          # logits after the prompt
for n in range(max_new_tokens):
    nxt = sample_logits(logits, strategy, temperature, k, p, min_p)
    logits = step(nxt)                    # one new token per row
```

`d2l.generate`：字符串进入，每条提示一条记录出来（文本、词元编号、对数概率、结束原因）。两个实现共用一个循环，因此文本上的差别来自模型而不是采样器。
:::

::: {.slide title="贪心文本在 fp32 里完全相同，在 bf16 里于接近的并列处分开（Greedy Text Is Identical in fp32 and Parts at Near-Ties in bf16）"}
28 条文本提示，每条 64 个新词元，全部经由 `d2l.generate`。与 fp32 下 Transformers 的续写完全相同：

| 模型 | 完全相同 | 其余 |
|:--|:--|:--|
| fp32 下的 Transformers，其自己的 `generate` | 28 中的 28 | |
| fp32 下的移植 | 28 中的 28 | |
| bf16 下的移植 | 大约一半 | 一半在 20 个词元之内分开 |
| bf16 下的 Transformers | 大约一半 | 一半在 20 个词元之内分开 |

- 离开处两个最佳 fp32 logit 之间的间隙：$4 \times 10^{-4}$ 到 0.2，大多低于平均 bf16 logit 误差 0.05。
- bf16 计数随组批移动，并不给两个程序排序。

::: {.d2l-note}
在比较两次 bf16 运行时怀疑缺陷之前，先看间隙。
:::
:::

::: {.slide title="误差不能在引起它的那一层之前出现（An Error Cannot Appear Before the Layer That Causes It）"}
在移植和 fp64 下的 Transformers 里，按执行顺序每个块记录四个张量：

| 捕获点 | 张量 |
|:--|:--|
| `attn_out` | 注意力的输出 |
| `resid_mid` | 注意力之后的残差流 |
| `mlp_out` | 前馈网络的输出 |
| `resid_post` | 块之后的残差流 |

- 张量 $\mathbf{A}$ 对照其 fp64 值 $\mathbf{A}^{64}$ 的误差：$\|\mathbf{A} - \mathbf{A}^{64}\|_F / \|\mathbf{A}^{64}\|_F$，32 条提示的中位数。
- 地板：正确实现在同一点的误差。发散：第一个高于地板 10 倍的点。

::: {.d2l-note}
移植者没有正确移植当地板。fp32 下的 Transformers 可以：它在每一点都停留在正确移植的 2 倍以内。
:::
:::

::: {.slide title="检查：五个通过严格核算的一行缺陷（Check: Five One-Line Bugs That Pass Strict Accounting）"}
[检查]{.kicker}

每一个张量都被消耗，每一个形状都吻合。每个移植首先在哪里离开正确的那个？

| 缺陷 | 那一处改动 |
|:--|:--|
| B1 | 跳过 RoPE 置换 |
| B2 | RoPE 基留在 $10^4$ |
| B3 | 每个 FFN 的门投影和上投影被交换 |
| B4 | 按字符串顺序取层，于是块 2 得到第 10 层 |
| B5 | 每个范数里 $\epsilon = 10^{-5}$ |

::: {.fragment .fade-up}
B1、B2、B5：块 0 的 `attn_out`。B3：块 0 的 `mlp_out`。B4：块 2 的 `attn_out`，块 0 和 1 精确到最后一位。
:::
:::

::: {.slide title="每个缺陷首先在它首先起作用之处发散（Each Bug First Diverges Where It First Acts）"}
| 移植 | 发散于块、点 | 误差 / 地板 | fp32 规则 | bf16 规则 | 最高词元被保留 |
|:--|:--|:--|:--|:--|:--|
| 正确 | 无处 | | 通过 | 通过 | 99.9% |
| B1 | 0，`attn_out` | $10^6$ | 失败 | 失败 | 3 中的 1 |
| B2 | 0，`attn_out` | $10^5$ | 失败 | 失败 | 5 中的 4 |
| B3 | 0，`mlp_out` | $10^6$ | 失败 | 失败 | 从不 |
| B4 | 2，`attn_out` | $10^6$ | 失败 | 失败 | 25 中的 1 |
| B5 | 0，`attn_out` | $10^4$ | 失败 | **通过** | 99.7% |

- 地板：正确移植的 fp32 误差。fp32 下的 Transformers，在它的 2 倍以内，给出同样的六个答案。
- 最高词元被保留：2,048 个位置中带有 fp64 参考最可能下一个词元的份额。B2 会通过一次对采样句子的阅读。
:::

::: {.slide title="检查：错误 Epsilon 的大小（Check: The Size of a Wrong Epsilon）"}
[检查]{.kicker}

RMSNorm 除以 $\sqrt{m + \epsilon}$，$m$ 是其输入的均方。用 $\epsilon' = 10^{-5}$ 代替 $\epsilon = 10^{-6}$，把输出改变大约 $(\epsilon' - \epsilon)/(2m)$。对词元嵌入 $m = 7.3 \times 10^{-4}$ 以及最后一个块 $m \approx 350$ 求值。一次舍入在 bf16 里是 $2^{-8} \approx 0.4\%$，在 fp32 里是 $2^{-24} \approx 6 \times 10^{-8}$。

::: {.fragment .fade-up}
- 嵌入：$4.5 \times 10^{-6} / 7.3 \times 10^{-4} \approx 0.6\%$，大约一次 bf16 舍入。
- 最后一个块：大约 $10^{-8}$，小于一次 fp32 舍入。
:::
:::

::: {.slide title="错误的 Epsilon 通过 bf16 logit 检查，并使 fp32 检查失败（A Wrong Epsilon Passes the bf16 Logit Check and Fails the fp32 One）"}
残差流对照 fp64 下 Transformers 的相对误差：

| 移植 | 块 0 之后 | 块 27 之后 |
|:--|:--|:--|
| 正确，fp32 | $10^{-6}$ | $10^{-6}$ |
| B5（错误 $\epsilon$），fp32 | 0.45% | 0.2% |
| 正确，bf16 | 0.5% | 1% |

- fp32 规则：B5 以大约 2,000 的比率失败，对照限度 1.5。
- bf16 规则：B5 以 0.77 通过，旁边是正确移植的 0.73。仅组批就把正确移植从 0.71 移到 0.76。
- 只有挨着正确移植，缺陷才在 bf16 里显现：其 logit 误差大约大 6%。

::: {.d2l-note .warn}
错误 $\epsilon$ 的误差在它被造成之处是一次 bf16 舍入，在其后每一层更小。
:::
:::

::: {.slide title="在任何深度，错误的 Epsilon 都不升到 bf16 舍入之上（At No Depth Does a Wrong Epsilon Rise above bf16 Rounding）"}
::: {.cols .vc}
::: {.col .fig .big}
@!d2l-checkpoint-divergence-plot
:::

::: {.col}
- 每个块之后残差流的相对误差，32 条提示的中位数。
- 黑色：fp32 下正确。灰色：bf16 下正确。左：移植（实线）叠在 Transformers（虚线）上。
- 右：B1、B2、B3 在块 0 离开正确移植，B4 在块 2。B5 平坦地跑，从灰色曲线到低于它五倍。
:::
:::

::: {.d2l-note .warn}
舍入没有方向；错误的 $\epsilon$ 把每个词元朝同一方向移动。对照 fp64 在 fp32 里检查移植，即使是只会以 bf16 运行的。
:::
:::

::: {.slide title="收束（Wrap-up）"}
[收束]{.kicker}

- **移植：**`d2l.GPT` 两个子类里的九项设置，311 个张量的严格映射，每层四个张量的一次置换。
- **规则：**至多是 Transformers 自己对照 fp64 误差的 1.5 倍，二者以同样方式组批。Qwen3-0.6B：fp32 大约 1，bf16 大约 0.7。
- **常数：**按参考实现计算它们的方式计算。本书的角度公式在 4,096 个词元上以大约 2 失败。
- **失败的移植：**找到第一次发散，以 fp32 下的 Transformers 为地板。五个缺陷在它们首先起作用之处发散。
- **精度：**在 fp32 里检查。错误的 $\epsilon$ 在那里以大约 2,000 失败，在 bf16 里以 0.77 通过。

**下一节：**提示决定模型行为的多少。
:::
