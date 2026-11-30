# 仅解码器语言模型（Decoder-Only Language Models, GPT）
:label:`sec_gpt`

单个 `TransformerBlock`（Transformer 块（Transformer block））（:numref:`sec_transformer-block`）把一列 $d$ 维词元（token）表示映射为形状同为 $(B, T, d)$ 的序列。要把一叠因果（causal）Transformer 块变成自回归（autoregressive）的**生成式预训练 Transformer（Generative Pre-trained Transformer, GPT）** :cite:`Radford.Narasimhan.Salimans.ea.2018,Radford.Wu.Child.ea.2019,brown2020language`，我们把 $L$ 个块包在两个边界层（layer）之间（:numref:`fig_gpt-stack`）：

1. **输入嵌入（embedding）：**词元嵌入表 $\mathbf{E} \in \mathbb{R}^{V \times d}$ 把离散词元 ID $x_1, \dots, x_T \in \{0, \dots, V-1\}$ 映射为 $\mathbb{R}^d$ 中的向量（若注意力（attention）内部并未使用旋转位置编码（rotary position embedding, RoPE），还可以加上可学习的绝对位置嵌入（absolute position embedding）$\mathbf{P} \in \mathbb{R}^{T_{\max} \times d}$）。
2. **最终归一化（normalization）与语言建模头：**在 $L$ 个因果 `TransformerBlock` 层之后，最后的归一化层使残差流（residual stream）$\mathbf{H}^{(L)}$ 保持稳定，线性头把每个位置 $t$ 投影为下一词元的 logit $\mathbf{Z} = \textrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$，并把输出投影的权重（weight）与输入嵌入表 $\mathbf{E}$ 做**权重绑定（weight tying）** :cite:`Press.Wolf.2017,Inan.Khosravi.Socher.2017`。

```{.python .input #gpt-a-gpt-from-scratch}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #gpt-a-gpt-from-scratch}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 从块到语言模型（From Blocks to a Language Model）
:label:`subsec_gpt-blocks-to-lm`

![自下而上的 GPT。表 $\mathbf{E}$ 把词元 ID 嵌入残差流；$L$ 个因果 `TransformerBlock` 层从残差流中读取，也向残差流写入；最终的归一化与转置表 $\mathbf{E}^\top$ 把每个位置的向量变成词表（vocabulary）上的 logit。这里所示的现代配置，在每个注意力层内部用旋转位置编码旋转查询（query）和键（key）；GPT-2 则在底部一次性加上可学习的位置向量。](../img/mdl-transformers-gpt-stack.svg)
:label:`fig_gpt-stack`

在每个块内部，`CausalAttention`（因果注意力）融合查询、键与值（value）的投影，支持**分组查询注意力（grouped-query attention, GQA）**（`num_kv_heads` $\le$ `num_heads`，:numref:`sec_multihead-attention`），并可选地用**旋转位置编码**旋转查询和键（`rope=True`，:numref:`sec_positional-information`），再施加因果掩码（causal mask），使位置 $t$ 只关注 $s \le t$ 的位置：

```{.python .input #gpt-from-blocks-to-a-language-model-4}
%%tab pytorch
class CausalAttention(nn.Module):  #@save
    """Fused causal self-attention, optionally rotary; num_kv_heads <
    num_heads shares each key-value head across a group of queries."""
    def __init__(self, num_hiddens, num_heads, *, bias=False, rope=False,
                 num_kv_heads=None):
        super().__init__()
        self.num_heads, self.rope = num_heads, rope
        self.num_kv_heads = num_kv_heads or num_heads
        self.kv_hiddens = self.num_kv_heads * (num_hiddens // num_heads)
        self.W_qkv = nn.Linear(num_hiddens, num_hiddens + 2 * self.kv_hiddens,
                               bias=bias)
        self.W_o = nn.Linear(num_hiddens, num_hiddens, bias=bias)

    def qkv(self, X, offset=0, tables=None):
        """Queries, keys, and values of X, each (batch, heads, length, head
        width), at positions offset, offset + 1, ...; tables, if given, are
        the d2l.rope_tables of these positions."""
        B, T, D = X.shape
        q, k, v = self.W_qkv(X).split([D, self.kv_hiddens, self.kv_hiddens],
                                      -1)
        q = q.reshape(B, T, self.num_heads, -1).transpose(1, 2)
        k, v = (u.reshape(B, T, self.num_kv_heads, -1).transpose(1, 2)
                for u in (k, v))
        if self.rope:
            q, k = (d2l.rope(u, offset, tables=tables) for u in (q, k))
        return q, k, v

    def forward(self, X, keys=None, values=None, mask=None, tables=None):
        # Self-attention: X also serves as the keys and the values, and the
        # mask is causal, so a block's mask argument must stay None
        if mask is not None:
            raise ValueError('CausalAttention applies its own mask')
        q, k, v = self.qkv(X, tables=tables)
        Y = F.scaled_dot_product_attention(
            q, k, v, is_causal=True,
            enable_gqa=self.num_kv_heads < self.num_heads)
        return self.W_o(Y.transpose(1, 2).flatten(2))  # (batch, length, d)
```

```{.python .input #gpt-from-blocks-to-a-language-model-4}
%%tab jax
class CausalAttention(nnx.Module):  #@save
    """Causal self-attention, optionally rotary; num_kv_heads < num_heads
    shares each key-value head across a group of queries."""
    def __init__(self, num_hiddens, num_heads, *, bias=False, rope=False,
                 num_kv_heads=None, rngs):
        self.num_heads, self.rope = num_heads, rope
        self.num_kv_heads = num_kv_heads or num_heads
        self.kv_hiddens = self.num_kv_heads * (num_hiddens // num_heads)
        self.W_qkv = d2l.Linear(num_hiddens,
                                num_hiddens + 2 * self.kv_hiddens,
                                use_bias=bias, rngs=rngs)
        self.W_o = d2l.Linear(num_hiddens, num_hiddens, use_bias=bias,
                              rngs=rngs)

    def qkv(self, X, offset=0, tables=None):
        """Queries, keys, and values of X, each (batch, heads, length, head
        width), at positions offset, offset + 1, ...; tables, if given, are
        the d2l.rope_tables of these positions."""
        B, T, D = X.shape
        q, k, v = jnp.split(self.W_qkv(X), [D, D + self.kv_hiddens], axis=-1)
        q = q.reshape(B, T, self.num_heads, -1).swapaxes(1, 2)
        k, v = (u.reshape(B, T, self.num_kv_heads, -1).swapaxes(1, 2)
                for u in (k, v))
        if self.rope:
            q, k = (d2l.rope(u, offset, tables=tables) for u in (q, k))
        return q, k, v

    @staticmethod
    @jax.checkpoint  # The backward pass recomputes the T x T weights
    def attend(q, k, v):
        """Causal attention of (batch, length, heads, head width) queries,
        keys, and values."""
        return jax.nn.dot_product_attention(q, k, v, is_causal=True)

    def __call__(self, X, keys=None, values=None, mask=None, tables=None):
        # Self-attention: X also serves as the keys and the values, and the
        # mask is causal, so a block's mask argument must stay None
        if mask is not None:
            raise ValueError('CausalAttention applies its own mask')
        q, k, v = self.qkv(X, tables=tables)
        Y = self.attend(*(u.swapaxes(1, 2) for u in (q, k, v)))
        return self.W_o(Y.reshape(*X.shape[:2], -1))  # (batch, length, d)
```

我们的 `GPT` 类把 `num_blks` 个可配置的 `TransformerBlock` 模块堆叠起来（默认 `norm='rms'`、`act='swiglu'`、`pos='rope'`、`pre_norm=True`，同时也支持 GPT-2 的 `norm='layer'`、`act='gelu'`、`pos='learned'`、`bias=True`），并把输出投影绑定到词元嵌入表 `token_emb`：

```{.python .input #gpt-from-blocks-to-a-language-model-1}
%%tab pytorch
class GPT(nn.Module):  #@save
    """Decoder-only transformer language model built from configurable
    blocks."""
    CausalAttention = CausalAttention  # A subclass may replace it

    def __init__(self, vocab_size, *, num_hiddens=256, num_heads=8,
                 num_blks=6, max_len=1024, pos='rope', norm='rms',
                 act='swiglu', pre_norm=True, bias=False, dropout=0,
                 num_kv_heads=None, ffn_factory=None):
        super().__init__()
        assert pos in ('rope', 'learned'), f'unknown pos: {pos!r}'
        self.pos, self.max_len, self.num_hiddens = pos, max_len, num_hiddens
        self.head_width = num_hiddens // num_heads
        self.token_emb = nn.Embedding(vocab_size, num_hiddens)
        nn.init.normal_(self.token_emb.weight, std=0.02)
        if pos == 'learned':
            self.pos_emb = nn.Embedding(max_len, num_hiddens)
            nn.init.normal_(self.pos_emb.weight, std=0.02)
        attn = lambda: self.CausalAttention(
            num_hiddens, num_heads, bias=bias, rope=pos == 'rope',
            num_kv_heads=num_kv_heads)
        self.blks = nn.ModuleList([
            d2l.TransformerBlock(num_hiddens, num_heads, dropout=dropout,
                                 norm=norm, act=act, pre_norm=pre_norm,
                                 bias=bias, attn_factory=attn,
                                 ffn_factory=ffn_factory)
            for _ in range(num_blks)])
        self.norm = (nn.RMSNorm if norm == 'rms'
                     else nn.LayerNorm)(num_hiddens, eps=1e-5)
        self.init_weights()

    def forward(self, X):                     # X: (batch, T) token ids
        H, tables = self.token_emb(X), None   # (batch, T, d)
        if self.pos == 'learned':
            H = H + self.pos_emb(torch.arange(X.shape[1], device=X.device))
        else:  # RoPE angles of positions 0, ..., T - 1, for every block
            tables = d2l.rope_tables(X.shape[1], self.head_width,
                                     device=X.device)
        for blk in self.blks:                 # L blocks, causal attention
            H = blk(H, tables=tables)
        return F.linear(self.norm(H), self.token_emb.weight)  # (batch, T, V)
```

```{.python .input #gpt-from-blocks-to-a-language-model-1}
%%tab jax
class GPT(nnx.Module):  #@save
    """Decoder-only transformer language model built from configurable
    blocks."""
    CausalAttention = CausalAttention  # A subclass may replace it

    def __init__(self, vocab_size, *, num_hiddens=256, num_heads=8,
                 num_blks=6, max_len=1024, pos='rope', norm='rms',
                 act='swiglu', pre_norm=True, bias=False, dropout=0,
                 num_kv_heads=None, ffn_factory=None, rngs):
        assert pos in ('rope', 'learned'), f'unknown pos: {pos!r}'
        self.pos, self.max_len, self.num_hiddens = pos, max_len, num_hiddens
        self.head_width = num_hiddens // num_heads
        init = nnx.initializers.normal(0.02)
        self.token_emb = d2l.Embed(vocab_size, num_hiddens,
                                   embedding_init=init, rngs=rngs)
        if pos == 'learned':
            self.pos_emb = nnx.Embed(max_len, num_hiddens,
                                     embedding_init=init, rngs=rngs)
        attn = lambda rngs: self.CausalAttention(
            num_hiddens, num_heads, bias=bias, rope=pos == 'rope',
            num_kv_heads=num_kv_heads, rngs=rngs)
        self.blks = nnx.List([
            d2l.TransformerBlock(num_hiddens, num_heads, dropout=dropout,
                                 norm=norm, act=act, pre_norm=pre_norm,
                                 bias=bias, attn_factory=attn,
                                 ffn_factory=ffn_factory, rngs=rngs)
            for _ in range(num_blks)])
        self.norm = (nnx.RMSNorm if norm == 'rms'
                     else nnx.LayerNorm)(num_hiddens, epsilon=1e-5, rngs=rngs)
        self.init_weights(rngs)

    def __call__(self, X):                    # X: (batch, T) token ids
        H, tables = self.token_emb(X), None   # (batch, T, d)
        if self.pos == 'learned':
            H = H + self.pos_emb(jnp.arange(X.shape[1]))
        else:  # RoPE angles of positions 0, ..., T - 1, for every block
            tables = d2l.rope_tables(X.shape[1], self.head_width)
        for blk in self.blks:                 # L blocks, causal attention
            H = blk(H, tables=tables)
        return self.token_emb.attend(self.norm(H))  # (batch, T, V), tied
```

遵循 GPT-2 :cite:`Radford.Wu.Child.ea.2019` 与 :numref:`subsec_signal-propagation`，`init_weights` 从 $\mathcal{N}(0, 0.02^2)$ 抽取线性层权重和嵌入权重，同时把每个块的两个残差输出投影（`attention.W_o` 与 `ffn.W_2`）按 $1 / \sqrt{2L}$ 缩放：

```{.python .input #gpt-from-blocks-to-a-language-model-5}
%%tab pytorch
@d2l.add_to_class(GPT)  #@save
def init_weights(self):
    """GPT-2's initialization of the linear layers: N(0, 0.02^2) weights and
    zero biases; W_o and W_2, which write to the stream, get std
    0.02 / sqrt(2L)."""
    L = len(self.blks)
    for name, m in self.named_modules():
        if isinstance(m, nn.Linear):
            std = 0.02 / (2 * L) ** 0.5 if name.endswith(
                ('W_o', 'W_2')) else 0.02
            nn.init.normal_(m.weight, std=std)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
```

```{.python .input #gpt-from-blocks-to-a-language-model-5}
%%tab jax
@d2l.add_to_class(GPT)  #@save
def init_weights(self, rngs):
    """GPT-2's initialization of the linear layers: N(0, 0.02^2) weights and
    zero biases; W_o and W_2, which write to the stream, get std
    0.02 / sqrt(2L)."""
    L = len(self.blks)
    for path, m in nnx.iter_graph(self):
        if isinstance(m, nnx.Linear):
            std = 0.02 / (2 * L) ** 0.5 if path[-1] in ('W_o', 'W_2') else 0.02
            m.kernel[...] = std * jax.random.normal(rngs.params(),
                                                    m.kernel.shape)
            if m.bias is not None:
                m.bias[...] = jnp.zeros(m.bias.shape)
```

## 在 WikiText-103 上训练字节级 GPT（Training a Byte-Level GPT on WikiText-103）
:label:`subsec_gpt-training`

为了让从零开始的实验自包含，并且不受分词器（tokenizer）伪影的影响，我们直接在来自 **WikiText-103** :cite:`Merity.Xiong.Bradbury.ea.2016` 的原始 UTF-8 字节（$V = 256$）上训练，小批量（minibatch）含 $B = 64$ 个长度为 $T = 128$ 字节的窗口（每步 $8{,}192$ 个词元）：

```{.python .input #gpt-training-the-model-1}
%%tab pytorch, jax
data = d2l.WikiText103(batch_size=64, num_steps=128)
print(f'{len(data.train) / 1e6:.0f}M training bytes, '
      f'{len(data.val) / 1e6:.2f}M validation bytes, '
      f'vocabulary of {len(data.vocab)}')
```

我们还定义了便捷构造函数 `gpt(...)`，用来构建一个刚刚初始化、即可训练的 `GPT`：

:begin_tab:`pytorch`
`gpt` 把模型移到 GPU 上，用 `torch.compile` 编译，并让 fp32 矩阵乘使用 tf32 张量核心（tensor core）。
:end_tab:

:begin_tab:`jax`
`gpt` 借助 `d2l.get_key()` 为每一个模型抽取一套新的随机权重。
:end_tab:

```{.python .input #gpt-training-the-model-3}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32

def gpt(*args, **kwargs):  # A fresh model, on the GPU, compiled
    return torch.compile(GPT(*args, **kwargs).to(d2l.try_gpu()))
```

```{.python .input #gpt-training-the-model-3}
%%tab jax
def gpt(*args, **kwargs):  # Fresh random weights for every model
    return GPT(*args, **kwargs, rngs=nnx.Rngs(d2l.get_key()))
```

### 自回归目标（The Autoregressive Objective）
:label:`subsec_gpt-objective`

给定输入窗口 $\mathbf{x} = (x_1, \dots, x_T)$ 与移位后的目标窗口 $\mathbf{y} = (x_2, \dots, x_{T+1})$，因果掩码保证输出 logit 的第 $t$ 行 $\mathbf{z}_t \in \mathbb{R}^V$ 只依赖于 $(x_1, \dots, x_t)$。训练在全部 $T$ 个位置上并行最小化平均交叉熵（cross-entropy）损失（loss）：

$$
\mathcal{L}(\boldsymbol{\theta}) = -\frac{1}{T}\sum_{t=1}^{T} \log \textrm{softmax}(\mathbf{z}_t)_{x_{t+1}}.
$$
:eqlabel:`eq_gpt-loss`

在初始化之后、任何学习发生之前，模型给每个字节大致均匀的概率 $1/V$，因此初始交叉熵损失接近 $\ln V = \ln 256 \approx 5.55$ 纳特（nat）/字节。我们先检视一对移位后的输入–目标窗口 `(X[0], Y[0])`，旁边是一个 $5 \times 5$ 的下三角因果掩码：

```{.python .input #gpt-the-objective}
%%tab pytorch, jax
start = data.train.tobytes().find(b'the European lobster')
X, Y = data.windows(data.train, [start])  # One window and its targets
print('X[0]:', repr(data.vocab.decode(X[0, :24].tolist())))
print('Y[0]:', repr(data.vocab.decode(Y[0, :24].tolist())))
print(np.asarray(d2l.causal_mask(5)).astype(int))
```

在一个验证小批量上评估刚刚初始化的 6 块 `GPT`（$\approx 4.79\textrm{M}$ 个参数（parameter）），可以确认它未经训练的交叉熵接近 $\ln 256 \approx 5.55$ 纳特/字节：

```{.python .input #gpt-from-blocks-to-a-language-model-2}
%%tab pytorch, jax
model = gpt(len(data.vocab), max_len=128)
loss = math.log(d2l.lm_perplexity(model, [next(data.val_dataloader())]))
print(f'{d2l.num_params(model) / 1e6:.2f}M parameters; loss before '
      f'training {loss:.2f} nats per byte, log 256 = {math.log(256):.2f}')
```

### 训练配方（The Training Recipe, `LMOptimizer`）

现代大语言模型（large language model, LLM）的预训练把 **AdamW**（:numref:`sec_adam`，默认使用标准动量（momentum）参数 $\beta_1 = 0.9, \beta_2 = 0.999$，大批量（batch）运行中则用 $\beta_2 = 0.95$）与**选择性权重衰减（selective weight decay）**（只对二维线性投影矩阵施加权重衰减 $\lambda = 0.1$，同时豁免嵌入、偏置（bias）以及一维归一化缩放）搭配起来，再接上**线性预热（linear warmup）后的余弦学习率（learning rate）衰减**（:numref:`sec_scheduler`），以及**全局梯度（gradient）范数裁剪**（$\|\nabla \mathcal{L}\|_2 \le 1.0$）：

```{.python .input #gpt-training-the-model-2}
%%tab pytorch
class LMOptimizer:  #@save
    """AdamW with weight decay on the weight matrices only, a linear warmup
    and a cosine decay of the learning rate, and gradient-norm clipping."""
    def __init__(self, model, lr, num_steps, warmup, weight_decay=0.1,
                 max_norm=1.0):
        named = list(model.named_parameters())
        # Embedding tables are named *emb* (token_emb, pos_emb) by convention
        decay = [p for n, p in named if p.ndim == 2 and 'emb' not in n]
        rest = [p for n, p in named if p.ndim != 2 or 'emb' in n]
        self.optimizer = torch.optim.AdamW(
            [{'params': decay, 'weight_decay': weight_decay},
             {'params': rest, 'weight_decay': 0.0}], lr=lr)
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda t: d2l.cosine_warmup(t, num_steps, warmup))
        self.params, self.max_norm = decay + rest, max_norm

    def zero_grad(self):
        self.optimizer.zero_grad()

    def step(self):
        nn.utils.clip_grad_norm_(self.params, self.max_norm)
        self.optimizer.step()
        self.scheduler.step()
```

```{.python .input #gpt-training-the-model-2}
%%tab jax
def lm_decay_mask(params):  #@save
    """Decay the weight matrices; exempt embeddings, gains, and biases."""
    # Embedding tables are named *emb* (token_emb, pos_emb) by convention
    return jax.tree_util.tree_map_with_path(
        lambda path, p: p.ndim == 2 and 'emb' not in str(path), params)

@optax.inject_hyperparams  #@save
def lm_adamw(lr=0.0, num_steps=1, warmup=0, weight_decay=0.0, max_norm=1.0):
    """The transformation of LMOptimizer, with its hyperparameters as state."""
    schedule = lambda t: lr * d2l.cosine_warmup(t, num_steps, warmup)
    return optax.chain(
        optax.clip_by_global_norm(max_norm),
        optax.adamw(schedule, weight_decay=weight_decay, mask=lm_decay_mask))

class LMOptimizer(nnx.Optimizer):  #@save
    """AdamW with weight decay on the weight matrices only, a linear warmup
    and a cosine decay of the learning rate, and gradient-norm clipping."""
    tx = lm_adamw()  # Shared by all instances: the step compiles once
    def __init__(self, model, lr, num_steps, warmup, weight_decay=0.1,
                 max_norm=1.0):
        super().__init__(model, LMOptimizer.tx, wrt=nnx.Param)
        hyperparams = dict(lr=lr, num_steps=num_steps, warmup=warmup,
                           weight_decay=weight_decay, max_norm=max_norm)
        for name, value in hyperparams.items():
            self.opt_state.hyperparams[name][...] = value
```

把 6 块的字节级 `GPT`（$d = 256, H = 8, L = 6$，参数量 $\approx 4.8\textrm{M}$）训练 1,000 步（$\approx 8.2\textrm{M}$ 字节），会把验证交叉熵压到远低于英文维基百科文本的经验一元（unigram）熵（entropy）$3.17$ 纳特/字节，也远低于经验二元（bigram）熵 $2.45$ 纳特/字节：

```{.python .input #gpt-training-the-modern-configuration}
%%tab pytorch, jax
model = gpt(len(data.vocab), max_len=128)
num_steps, every = 1000, 50
optimizer = LMOptimizer(model, lr=2e-3, num_steps=num_steps, warmup=100)
steps, train_curve, val_curve, timer = [], [], [], d2l.Timer()
for step in range(every, num_steps + 1, every):
    timer.start()
    losses = d2l.train_steps(model, data, optimizer, every)
    timer.stop()  # Training time only, without the validation passes
    steps.append(step)
    train_curve.append(sum(losses) / every)
    val_curve.append(math.log(d2l.lm_perplexity(model, data.val_dataloader())))
d2l.plot(steps, [train_curve, val_curve], 'step', 'loss (nats)',
         legend=['train', 'validation'], fmts=('-', '--'))
print(f'step {num_steps}: train {train_curve[-1]:.2f}, '
      f'validation {val_curve[-1]:.2f} nats per byte; '
      f'{timer.sum():.0f} s of training')
```

作为参照，我们直接用训练语料的前 $10\textrm{M}$ 字节计算经验一元字节熵和经验二元字节熵，用来核验这个 6 块的 Transformer 超出局部字符统计多远：

```{.python .input #gpt-training-the-model-4}
%%tab pytorch, jax
text = data.train[:10**7].astype(np.int64)  # The first 10M training bytes
V = len(data.vocab)
unigram = np.bincount(text, minlength=V) / len(text)
pairs = np.bincount(text[:-1] * V + text[1:], minlength=V * V).reshape(V, V)
bigram = pairs / np.maximum(pairs.sum(1, keepdims=True), 1)
p = unigram[unigram > 0]
print(f'unigram {-(p * np.log(p)).sum():.2f}, '
      f'bigram {-np.log(bigram[text[:-1], text[1:]]).mean():.2f} '
      f'nats per byte')
```

## 受控比较（Controlled Comparisons）
:label:`subsec_gpt-comparisons`

### 运行间波动与前馈网络激活（Run-to-Run Spread and FFN Activation, `SwiGLU` vs. `GELU`）
:label:`subsec_gpt-run-to-run`

为了把真正的架构改进和随机种子（random seed）的噪声分开，我们以默认的 `SwiGLU` 模型训练三个独立种子，再以参数量匹配的 `GELU` 模型（`act='gelu'`）训练三个种子：

```{.python .input #gpt-run-to-run-spread}
%%tab pytorch, jax
def train_lm(model, data, lr=2e-3, num_steps=1000, warmup=100):
    """Train with the recipe of the main run; return milliseconds per step."""
    optimizer = LMOptimizer(model, lr=lr, num_steps=num_steps, warmup=warmup)
    # One untimed call of 50 steps warms up (JAX compiles), the rest is timed
    bench = d2l.Benchmark(lambda: d2l.train_steps(model, data, optimizer, 50),
                          warmup=1, repeats=num_steps // 50 - 1)
    return 1000 * bench.time / 50

runs = {'swiglu': [val_curve[-1]], 'gelu': []}  # The main run comes first
times = {'swiglu': [], 'gelu': []}  # Milliseconds per step
for act, repeats in (('swiglu', 2), ('gelu', 3)):
    for _ in range(repeats):
        net = gpt(len(data.vocab), act=act, max_len=128)
        times[act].append(train_lm(net, data))
        runs[act].append(math.log(d2l.lm_perplexity(net,
                                                    data.val_dataloader())))
    print(f'{act:>6} ({d2l.num_params(net):,} parameters): validation '
          + ', '.join(f'{v:.3f}' for v in runs[act])
          + f'; mean {np.mean(runs[act]):.3f}, range {np.ptp(runs[act]):.3f}')
```

不同随机种子之间的运行间波动只有 $\sim 0.01$ 纳特/字节，而在相同的参数量与浮点运算（FLOP）预算下，`SwiGLU` 始终比 `GELU` 好 $\sim 0.06$ 纳特/字节。

借助 `train_lm`，我们还可以检验 :numref:`sec_transformer-block` 的另一项设计选择：归一化放在什么位置。在初始化时，:numref:`subsec_signal-propagation` 发现，在 `init_weights` 所使用的权重尺度 $0.02$ 上，后置归一化（post-norm）并没有问题：词元保持分开，查询的梯度得以保留。后置归一化是否也同样*训练*得好，则是另一个问题。我们用后置归一化的块（`pre_norm=False`）把同一个模型训练三次：一次用 500 步预热，一次用主实验的那 100 步，一次完全不用。这三次的峰值学习率都与主实验相同：

```{.python .input #gpt-run-to-run-spread-and-ffn-activation-swiglu-vs-gelu-1}
%%tab pytorch, jax
for warmup in (500, 100, 0):  # Post-norm: long, pre-norm's, and no warmup
    net = gpt(len(data.vocab), pre_norm=False, max_len=128)
    train_lm(net, data, warmup=warmup)
    loss = math.log(d2l.lm_perplexity(net, data.val_dataloader()))
    print(f'post-norm, warmup {warmup:>3}: validation {loss:.3f}')
```

答案取决于预热。用那 100 步预热可以把前置归一化（pre-norm）模型训练到约 $1.34$ 纳特/字节，后置归一化模型则停在 $3.17$，完全不预热的那一次也是如此。这个数字我们见过：它就是上面算出的一元熵，所以这两个模型学到的是每个字节出现得有多频繁，对排在它前面的字节则一无所获。早期的更新过大。当学习率在少数几步之内升到峰值时，注意力子层和前馈网络（feed-forward network, FFN）子层的输出会变得远大于它们被加到其上的那个已经归一化的残差流。这些归一化做完之后，每个词元最终几乎都落到同一个向量上，而从每个位置上的同一个向量出发，只能预测字节频率。那些还能再把词元拉开的梯度，会随词元散布（token spread）一起变小（:numref:`subsec_signal-propagation`），于是训练无法恢复。

用 500 步预热时，子层输出保持小于残差流，后置归一化模型训练到约 $1.38$ 纳特/字节，略微落后于前置归一化模型。因此，对前置归一化已经足够的预热，对后置归一化并不够。边界落在何处，我们无法断言：它并不尖锐，而在中等的预热长度上，有的运行能够训练，有的则会崩溃。这正是 :citet:`xiong2020layer` 对最初那个 Transformer 所报告的行为：后置归一化需要很长的预热，而前置归一化没有预热也能训练，并且收敛更快。

### 与匹配的循环基线比较（Comparing Against a Matched Recurrent Baseline）
:label:`subsec_gpt-rnn-baseline`

在**相同的参数量**（$d_{\textrm{rnn}} = 1920$，参数量 $\approx 4.7\textrm{M}$）和相同的训练步数下，我们这个 6 块的 `GPT` 与循环语言模型（`d2l.RNNLM`，:numref:`sec_rnn-scratch`）相比如何？我们在 $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ 上扫描循环神经网络（recurrent neural network, RNN）的学习率，并把验证损失作为窗口位置 $t \in \{0, \dots, 127\}$ 的函数来比较（`loss_by_position`）：

```{.python .input #gpt-against-a-recurrent-network-1}
%%tab pytorch
def rnnlm(vocab_size, num_hiddens):  # The tanh RNN LM of the Basics
    return d2l.RNNLM(d2l.RNN(256, num_hiddens), vocab_size).to(d2l.try_gpu())

@torch.inference_mode()
def loss_by_position(model, data):
    """Mean validation loss in nats at each position of the window."""
    device = next(model.parameters()).device
    total, count = 0, 0
    for X, Y in data.val_dataloader():
        logits = model(X.to(device))  # (batch, T, V)
        total += F.cross_entropy(logits.transpose(1, 2), Y.to(device),
                                 reduction='none').sum(0)
        count += len(X)
    return (total / count).tolist()
```

```{.python .input #gpt-against-a-recurrent-network-1}
%%tab jax
def rnnlm(vocab_size, num_hiddens):  # The tanh RNN LM of the Basics
    rngs = nnx.Rngs(d2l.get_key())
    return d2l.RNNLM(d2l.RNN(256, num_hiddens, rngs=rngs), vocab_size,
                     rngs=rngs)

@nnx.jit
def position_loss_sum(model, X, Y):
    """Loss in nats at each position, summed over the batch."""
    return optax.softmax_cross_entropy_with_integer_labels(model(X), Y).sum(0)

def loss_by_position(model, data):
    """Mean validation loss in nats at each position of the window."""
    total, count = 0, 0
    for X, Y in data.val_dataloader():
        total += position_loss_sum(model, jnp.asarray(X), jnp.asarray(Y))
        count += len(X)
    return (total / count).tolist()
```

现在，我们在每个候选峰值学习率 $\{10^{-3}, 2\times 10^{-3}, 4\times 10^{-3}\}$ 上训练两个 `RNNLM` 种子，并在窗口位置 $t \in \{0, 1, 4, 16, 64, 127\}$ 上把最好的一次循环运行与 `GPT` 做比较：

```{.python .input #gpt-against-a-recurrent-network}
%%tab pytorch, jax
rnn_runs = []  # (validation loss, model, ms per step) of every run
for lr in (1e-3, 2e-3, 4e-3):
    for _ in range(2):
        rnn = rnnlm(len(data.vocab), 1920)
        ms = train_lm(rnn, data, lr=lr)
        rnn_runs.append((np.mean(loss_by_position(rnn, data)), rnn, ms))
    print(f'RNN ({d2l.num_params(rnn):,} parameters), peak rate {lr:g}: '
          'validation ' + ', '.join(f'{r[0]:.3f}' for r in rnn_runs[-2:]))
best = min(rnn_runs, key=lambda run: run[0])
positions = (0, 1, 4, 16, 64, 127)
print('validation loss at positions', ', '.join(map(str, positions)))
for name, net, ms in (('GPT', model, np.mean(times['swiglu'])),
                      ('best RNN', *best[1:])):
    loss = loss_by_position(net, data)
    print(f'{name:>8}: ' + ' '.join(f'{loss[t]:.2f}' for t in positions)
          + f'; {ms:.1f} ms per training step')
```

在位置 $t = 0$（此时只有一个字节的上下文（context）可用），`GPT` 与 `RNNLM` 的损失几乎相同。随着更多前缀上下文变得可用（$t \to 127$），Transformer 的验证损失比循环神经网络下降得更陡，因为自注意力（self-attention）读取任何一个先前字节只需要 $O(1)$ 跳，而不是把历史压缩进 $t$ 次顺序的循环步骤。

## 从模型中采样（Sampling from the Model）
:label:`subsec_gpt-sampling`

自回归生成（`GPT.generate`）每次追加一个词元：每一步都把当前前缀送进模型，把最后一个位置的 logit $\mathbf{z}_t$ 除以**温度（temperature）** $\tau > 0$，可选地把**最高 $k$ 个（top-k）**以外的 logit 全部掩成 $-\infty$ :cite:`Fan.Lewis.Dauphin.2018`，再从 $\textrm{softmax}(\mathbf{z}_t / \tau)$ 中采样下一个词元（贪心解码（greedy decoding）就是极限 $\tau \to 0$，也就是 `top_k=1` 的情形）：

```{.python .input #gpt-sampling-from-the-model-1}
%%tab pytorch
@d2l.add_to_class(GPT)  #@save
@torch.inference_mode()
def generate(self, prefix, num_tokens, temperature=1.0, top_k=None):
    """Sample a continuation of the token-id list prefix."""
    ids = torch.tensor(prefix, device=next(self.parameters()).device)
    for _ in range(num_tokens):  # The tokens stay on the device
        logits = self(ids[None, -self.max_len:])[0, -1] / temperature
        if top_k is not None:
            cutoff = torch.topk(logits, top_k).values[-1]
            logits[logits < cutoff] = -torch.inf
        ids = torch.cat((ids, torch.multinomial(F.softmax(logits, -1), 1)))
    return ids.tolist()
```

```{.python .input #gpt-sampling-from-the-model-1}
%%tab jax
@nnx.jit(static_argnames='top_k')  #@save
def _gpt_sample_next(model, buf, t, key, temperature, top_k):
    """Sample the token after the first t tokens of buf and append it.

    A full buffer (t equal to its length) drops its oldest token first."""
    logits = model(buf)[0, t - 1] / temperature
    if top_k is not None:
        cutoff = jax.lax.top_k(logits, top_k)[0][-1]
        logits = jnp.where(logits < cutoff, -jnp.inf, logits)
    token = jax.random.categorical(key, logits)
    n = buf.shape[1]
    buf = jnp.where(t == n, jnp.roll(buf, -1, axis=1), buf)
    return buf.at[0, jnp.minimum(t, n - 1)].set(token), token

@d2l.add_to_class(GPT)  #@save
def generate(self, prefix, num_tokens, temperature=1.0, top_k=None):
    """Sample a continuation of the token-id list prefix."""
    n, ctx = self.max_len, list(prefix)[-self.max_len:]
    # One buffer of fixed shape (1, max_len): the step compiles once
    buf, t = jnp.asarray([ctx + [0] * (n - len(ctx))]), len(ctx)
    tokens = []
    for key in jax.random.split(d2l.get_key(), num_tokens):
        buf, token = _gpt_sample_next(self, buf, t, key, temperature, top_k)
        tokens.append(token)
        t = min(t + 1, n)
    return list(prefix) + [int(i) for i in jax.device_get(tokens)]
```

在三种 `(temperature, top_k)` 设置下，对 `'The history of the '` 做 120 字节续写，可以看出更低的温度与最高 $k$ 个过滤怎样用多样性换取局部连贯性：

```{.python .input #gpt-sampling-from-the-model-2}
%%tab pytorch, jax
prefix = data.vocab.encode('The history of the ')
for temperature, top_k in ((1.0, None), (0.7, 8), (2.0, None)):
    out = model.generate(prefix, 120, temperature=temperature, top_k=top_k)
    d2l.print_wrapped(f'T={temperature}, top_k={top_k}: '
                      + repr(data.vocab.decode(out)))
```

## 加载预训练的 GPT-2（Loading Pretrained GPT-2, `124M`）
:label:`subsec_gpt-loading`

由于我们的 `GPT` 类支持 `norm='layer'`、`act='gelu'`、`pos='learned'` 和 `bias=True`，它可以实例化 OpenAI 参数量为 124M 的 **GPT-2 Small** 架构（$V = 50{,}257, d = 768, H = 12, L = 12, T_{\max} = 1024$），并直接加载官方 `model.safetensors` 权重和字节级字节对编码（byte-pair encoding, BPE）分词器（`gpt2_tokenizer`）：

```{.python .input #gpt-loading-gpt-2-1}
%%tab pytorch, jax
#@save
GPT2_URL = 'https://huggingface.co/openai-community/gpt2/resolve/main/'
d2l.DATA_HUB['gpt2-weights'] = (
    GPT2_URL + 'model.safetensors',
    '89a76996d7c6ee89b86618a265483aab73e61d50')
d2l.DATA_HUB['gpt2-merges'] = (
    GPT2_URL + 'merges.txt', '396d4d8ec90cb02f4d56e049e0e4add868bcd943')
d2l.DATA_HUB['gpt2-encoder'] = (
    GPT2_URL + 'vocab.json', 'f0223209235343bc067d7da838328bced8085ae1')

def gpt2_tokenizer():  #@save
    """GPT-2's byte-level BPE tokenizer, assembled by tiktoken."""
    import tiktoken  # lazy: d2l itself does not require tiktoken
    from tiktoken.load import data_gym_to_mergeable_bpe_ranks
    return tiktoken.Encoding(
        'gpt2', explicit_n_vocab=50257,
        pat_str=d2l.BPETokenizer.GPT2_PATTERN,
        mergeable_ranks=data_gym_to_mergeable_bpe_ranks(
            d2l.download('gpt2-merges', '../data/gpt2'),
            d2l.download('gpt2-encoder', '../data/gpt2')),
        special_tokens={'<|endoftext|>': 50256})

enc = gpt2_tokenizer()
ids = enc.encode('Attention is all you need.')
print(ids, [enc.decode([i]) for i in ids])
```

:OpenAI 的 GPT-2 `safetensors` 检查点（checkpoint）键与我们的 `GPT` 模块属性之间的对应（`Conv1D` 权重的形状为 `(in, out)`）。
:label:`tab_gpt2-weight-map`

| 检查点张量 | `GPT` 属性 | 说明 |
|:--|:--|:--|
| `wte.weight` | `token_emb` | 与输出头共享（`V x d`） |
| `wpe.weight` | `pos_emb` | 1,024 个可学习位置向量 |
| `h.i.ln_1`, `h.i.ln_2` | `blks[i].norm1`, `blks[i].norm2` | 注意力之前与前馈网络之前的层归一化（layer normalization, LayerNorm） |
| `h.i.attn.c_attn` | `blks[i].attention.W_qkv` | 融合的 QKV（`Conv1D`） |
| `h.i.attn.c_proj` | `blks[i].attention.W_o` | 输出投影（`Conv1D`） |
| `h.i.mlp.c_fc`, `h.i.mlp.c_proj` | `blks[i].ffn.W_1`, `blks[i].ffn.W_2` | 两层 GELU 多层感知机（multilayer perceptron, MLP）（`Conv1D`） |
| `ln_f` | `norm` | 输出头之前的最终层归一化 |

:begin_tab:`pytorch`
`nn.Linear` 按 `(out, in)` 存储，因此 `load_gpt2` 会转置每一个 `Conv1D` 权重。
:end_tab:

:begin_tab:`jax`
`nnx.Linear` 的核（kernel）是 `(in, out)`，与 `Conv1D` 的布局一致，因此 `load_gpt2` 原样复制权重。
:end_tab:

```{.python .input #gpt-loading-gpt-2-2}
%%tab pytorch
def load_gpt2():  #@save
    """GPT-2 small (124M) as a GPT with the released weights, in eval
    mode."""
    from safetensors.torch import load_file  # lazy, like tiktoken above
    gpt2 = GPT(vocab_size=50257, num_hiddens=768, num_heads=12, num_blks=12,
               max_len=1024, pos='learned', norm='layer', act='gelu',
               pre_norm=True, bias=True)
    weights = load_file(d2l.download('gpt2-weights', '../data/gpt2'))
    with torch.no_grad():
        gpt2.token_emb.weight.copy_(weights['wte.weight'])
        gpt2.pos_emb.weight.copy_(weights['wpe.weight'])
        gpt2.norm.weight.copy_(weights['ln_f.weight'])
        gpt2.norm.bias.copy_(weights['ln_f.bias'])
        for i, blk in enumerate(gpt2.blks):
            modules = {f'h.{i}.ln_1': blk.norm1, f'h.{i}.ln_2': blk.norm2,
                       f'h.{i}.attn.c_attn': blk.attention.W_qkv,
                       f'h.{i}.attn.c_proj': blk.attention.W_o,
                       f'h.{i}.mlp.c_fc': blk.ffn.W_1,
                       f'h.{i}.mlp.c_proj': blk.ffn.W_2}
            for key, module in modules.items():
                W = weights[key + '.weight']  # Conv1D: (in, out)
                module.weight.copy_(W.T if W.ndim == 2 else W)
                module.bias.copy_(weights[key + '.bias'])
    return gpt2.eval()

gpt2 = load_gpt2().to(d2l.try_gpu())
print(f'{d2l.num_params(gpt2) / 1e6:.1f}M parameters')
```

```{.python .input #gpt-loading-gpt-2-2}
%%tab jax
def load_gpt2():  #@save
    """GPT-2 small (124M) as a GPT with the released weights, in eval
    mode."""
    from safetensors.numpy import load_file  # lazy, like tiktoken above
    gpt2 = GPT(vocab_size=50257, num_hiddens=768, num_heads=12, num_blks=12,
               max_len=1024, pos='learned', norm='layer', act='gelu',
               pre_norm=True, bias=True, rngs=nnx.Rngs(d2l.get_key()))
    weights = {k: jnp.asarray(v) for k, v in load_file(
        d2l.download('gpt2-weights', '../data/gpt2')).items()}
    gpt2.token_emb.embedding[...] = weights['wte.weight']
    gpt2.pos_emb.embedding[...] = weights['wpe.weight']
    gpt2.norm.scale[...] = weights['ln_f.weight']
    gpt2.norm.bias[...] = weights['ln_f.bias']
    for i, blk in enumerate(gpt2.blks):
        for norm, key in ((blk.norm1, f'h.{i}.ln_1'),
                          (blk.norm2, f'h.{i}.ln_2')):
            norm.scale[...] = weights[key + '.weight']
            norm.bias[...] = weights[key + '.bias']
        for linear, key in ((blk.attention.W_qkv, f'h.{i}.attn.c_attn'),
                            (blk.attention.W_o, f'h.{i}.attn.c_proj'),
                            (blk.ffn.W_1, f'h.{i}.mlp.c_fc'),
                            (blk.ffn.W_2, f'h.{i}.mlp.c_proj')):
            # Conv1D stores (in, out), exactly nnx.Linear's kernel layout
            linear.kernel[...] = weights[key + '.weight']
            linear.bias[...] = weights[key + '.bias']
    gpt2.eval()
    return gpt2

gpt2 = load_gpt2()
print(f'{d2l.num_params(gpt2) / 1e6:.1f}M parameters')
```

我们核验所加载的检查点：在《时间机器》（*The Time Machine*）的开篇段落上计算它的交叉熵（$\approx 3.9$ 纳特/词元，或困惑度（perplexity）$\approx 49$），并生成续写：

```{.python .input #gpt-loading-gpt-2-3}
%%tab pytorch
text = ("The Time Machine, by H. G. Wells. The Time Traveller was "
        "expounding a recondite matter to us.")
x = torch.tensor(enc.encode(text), device=d2l.try_gpu())[None]
with torch.inference_mode():
    logits = gpt2(x)
loss = F.cross_entropy(logits[0, :-1], x[0, 1:])
print(f'per-token loss {loss.item():.2f}, '
      f'perplexity {loss.exp().item():.0f}')
```

```{.python .input #gpt-loading-gpt-2-3}
%%tab jax
text = ("The Time Machine, by H. G. Wells. The Time Traveller was "
        "expounding a recondite matter to us.")
x = jnp.asarray(enc.encode(text))[None]
loss = optax.softmax_cross_entropy_with_integer_labels(
    gpt2(x)[0, :-1], x[0, 1:]).mean()
print(f'per-token loss {loss:.2f}, perplexity {jnp.exp(loss):.0f}')
```

预训练权重核验之后，我们可以用贪心解码（`top_k=1`）去提示 `gpt2.generate`，得到一段确定的续写：

```{.python .input #gpt-loading-gpt-2-4}
%%tab pytorch, jax
out = gpt2.generate(enc.encode('Alan Turing theorized that computers '
                               'would one day become'), 16, top_k=1)
d2l.print_wrapped(enc.decode(out))
```

换成随机的最高 $k$ 个采样（`temperature=0.8, top_k=50`），在 40 个子词（subword）词元上，得到的是一段流畅、富于变化的补全：

```{.python .input #gpt-loading-gpt-2-5}
%%tab pytorch, jax
out = gpt2.generate(enc.encode('The secret of a good deep learning '
                               'textbook is'), 40, temperature=0.8,
                    top_k=50)
d2l.print_wrapped(enc.decode(out))
```

## 现代配方（The Modern Recipe）
:label:`sec_modern-recipe`

把 2019 年的 `load_gpt2()` 配置和我们默认的 `GPT` 加以对照，可以看出定义现代开放权重（open-weights）、仅解码器语言模型的四项核心升级（:numref:`tab_modern-recipe`）：

1. **归一化：**无偏置的前置均方根归一化（root mean square normalization, RMSNorm）（:numref:`subsec_rmsnorm`）取代层归一化，并常与逐注意力头（attention head）的**查询–键归一化（query–key normalization, QK-Norm）**（:numref:`subsec_qk-norm`）或子层输出归一化（OLMo 2、Gemma 3）一起使用。
2. **位置：**在每个注意力层内部使用**旋转位置编码**（:numref:`sec_positional-information`），取代固定的可学习位置表 `wpe`。
3. **前馈网络：**无偏置的门控（gated）**`SwiGLU`**（或 `GeGLU`），取代两层 `GELU` 多层感知机。
4. **推理（inference）缓存与容量扩展：**用**分组查询注意力**、**滑动窗口注意力（sliding-window attention）**或**低秩潜变量压缩（low-rank latent compression, MLA）**来缩小键值缓存（key–value cache, KV cache）（:numref:`sec_kv-cache`），并用**混合专家（mixture of experts, MoE）**层（:numref:`sec_moe`）扩展总参数量，同时不增加每个词元的浮点运算次数（FLOPs）。

:七个开放权重模型家族的架构，如其技术报告所述，时间为 2023 年至 2025 年。注意力与缓存：:numref:`sec_kv-cache-reduction`。归一化：:numref:`sec_transformer-block`。位置：:numref:`sec_positional-information`。混合专家：:numref:`sec_moe`。
:label:`tab_modern-recipe`

| 模型 | 注意力与缓存 | 归一化 | 位置 | 前馈网络 | 稠密（dense）或混合专家 |
|:--|:--|:--|:--|:--|:--|
| Mistral 7B（2023） :cite:`Jiang.Sablayrolles.Mensch.ea.2023` | 分组查询注意力 $32{:}8$；滑动窗口 4096 | 均方根归一化，前置 | 旋转位置编码，基数 $10^4$ | SwiGLU | 稠密 |
| Llama 3（2024） | 分组查询注意力 $32{:}8$（8B）、$64{:}8$（70B）、$128{:}8$（405B） | 均方根归一化，前置 | 旋转位置编码，基数 $5 \times 10^5$ | SwiGLU | 稠密 |
| Qwen3（2025） :cite:`Yang.Li.Yang.ea.2025` | 分组查询注意力：$64{:}8$ 稠密（32B），$64{:}4$ 混合专家（235B-A22B） | 均方根归一化，前置；查询–键归一化 | 旋转位置编码，基数 $10^6$；YaRN | SwiGLU | 稠密，以及混合专家：128 个专家（expert），8 个激活专家 |
| OLMo 2/3（2024/25） :cite:`OLMo.2025,OLMo3.2025` | 多头注意力（multi-head attention, MHA）（7B），分组查询注意力（32B）；OLMo 3：4 层中有 3 层的窗口为 4096 | 子层输出上的均方根归一化；查询–键归一化 | 旋转位置编码 | SwiGLU | 稠密 |
| DeepSeek-V3（2024） :cite:`Liu.Feng.Xue.ea.2024` | 低秩潜变量压缩：键值被压缩到 512 维潜变量 | 均方根归一化，前置 | 解耦的旋转位置编码（64 维共享键） | SwiGLU | 混合专家：256 个专家 + 1 个共享专家，8 个激活专家 |
| Gemma 3（2025） :cite:`Gemma.Team.2025` | 分组查询注意力；局部:全局 $5{:}1$，窗口 1024 | 均方根归一化，前置与后置；查询–键归一化 | 旋转位置编码，全局基数 $10^6$，局部基数 $10^4$ | GeGLU | 稠密 |
| gpt-oss（2025） :cite:`OpenAI.2025` | 分组查询注意力 $64{:}8$；交替层上窗口 128；可学习的注意力下沉（attention sink） | 均方根归一化，前置 | 旋转位置编码；YaRN | SwiGLU，钳制（clamped） | 混合专家：128 或 32 个专家，4 个激活专家 |

## 小结

**仅解码器 GPT** 把 $L$ 个因果 `TransformerBlock` 层放在词元嵌入表 $\mathbf{E} \in \mathbb{R}^{V \times d}$ 与最终归一化加上权重绑定的输出投影 $\mathbf{E}^\top$ 之间，在一次并行前向中、于全部 $T$ 个序列位置上预测下一词元 logit（:eqref:`eq_gpt-loss`）。用 **AdamW**（有选择地对二维矩阵施加权重衰减）、线性预热、余弦衰减和梯度裁剪（`LMOptimizer`）来训练，我们这个 4.8M 参数的字节级 `GPT` 在 1,000 步之内就远低于英文文本的二元熵。在参数量与计算量都匹配的对照比较里，`SwiGLU` 比 `GELU` 大约好 $0.06$ 纳特/字节，对照的是 $0.01$ 纳特的种子波动；并且在更深的上下文位置 $t$ 上，`GPT` 相对匹配的 `RNNLM` 拉开持续扩大的优势。当代开放权重的大语言模型（:numref:`tab_modern-recipe`）共享这套前置归一化 `RMSNorm` + `RoPE` + `SwiGLU`/`GeGLU` 配方，主要差别在于如何压缩键值缓存（:numref:`sec_kv-cache`），以及是否用混合专家替换稠密前馈网络（:numref:`sec_moe`）。

## 练习

1. **消融（ablation）训练配方（`LMOptimizer`）。** `LMOptimizer` 把四种成分合在一起：选择性权重衰减（只在二维权重矩阵上 $\lambda = 0.1$）、线性预热（100 步）、余弦衰减，以及全局梯度裁剪（$\|\nabla \mathcal{L}\|_2 \le 1.0$）。把我们的 6 块字节级 `GPT` 训练 1,000 步，每次关掉其中一项：（a）对*所有*参数施加权重衰减，包括嵌入和均方根归一化的增益；（b）不做预热（`warmup=0`）；（c）学习率保持恒定（全程 `lr=2e-3`）；（d）不做梯度裁剪。哪一项单独的改动对验证损失伤害最大？
   :exlabel:`ex_gpt-recipe`

2. **审计 GPT-2 检查点的张量映射。** GPT-2 的 `model.safetensors` 文件里有 148 个权重/偏置张量（外加 12 个遗留的因果掩码缓冲区 `h.i.attn.bias`）。请写一段简短的检查，验证 `d2l.num_params(gpt2)` 等于文件中这 148 个参数张量的元素总数（$124{,}439{,}808$），并根据你所用框架的线性层权重布局，说明加载时 `c_attn.weight` 是否必须转置。
   :exlabel:`ex_gpt-checkpoint-mismatches`

3. **零层的绑定嵌入基线（$L = 0$）。** 考虑 `num_blks=0` 的 `GPT`：输入词元 $x_t$ 被嵌入为 $\mathbf{e}_{x_t}$，经 `RMSNorm` 归一化，再与 $\mathbf{E}^\top$ 做点积（dot-product），得到 logit $\mathbf{z}_t \propto \mathbf{e}_{x_t} \mathbf{E}^\top$。
   1. 一个 0 块的模型能够表示哪一类统计语言模型（$n$-gram 的阶）？
   2. 为什么把输入嵌入与输出嵌入按 $\mathbf{W}_{\textrm{LM}} = \mathbf{E}^\top$ 绑定之后，会迫使对称矩阵 $\mathbf{E}\mathbf{E}^\top$ 把最大的对角元赋给 $x_{t+1} = x_t$（当 $\mathbf{E}$ 的每一行范数都相等时）？未绑定的模型，或者只有 1 个块的模型，又怎样打破这个对称？
   :exlabel:`ex_gpt-tied-head`

4. **跨分词器比较每字节比特（字节级 GPT 与 BPE GPT-2）。** 字节级模型以纳特/字节报告交叉熵，而 GPT-2 以纳特/子词词元报告交叉熵。
   1. 证明：任意一段文本若含有 $N_B$ 个 UTF-8 字节，并且 `enc.encode` 把它切成 $N_T$ 个子词词元，那么一个每词元平均负对数似然（negative log-likelihood）为 $\mathcal{L}_{\textrm{tok}}$（单位是纳特/词元）的子词模型，其精确的**每字节比特（bits-per-byte, bpb）**就是 $\textrm{bpb} = \frac{N_T \, \mathcal{L}_{\textrm{tok}}}{N_B \ln 2}$。
   2. 在 WikiText-103 验证集的前 10,000 个字节上，用每字节比特同时评估我们这个 4.8M 参数的字节级 `model` 和预训练的 124M 参数 `gpt2`。
   :exlabel:`ex_gpt-bits-per-byte`

5. **Top-$p$（核采样，nucleus sampling）。** 为 `GPT.generate` 增加一个可选的 `top_p` 参数（$0 < p < 1$） :cite:`Holtzman.Buys.Du.ea.2020`，它把按温度缩放后的概率按降序排列，并掩掉最小前缀之外的词元，这个最小前缀的累积概率超过 $p$。在提示 `"Alan Turing theorized that computers would"` 上，比较 `gpt2` 使用 `top_p=0.9, temperature=0.8` 与未过滤的 `temperature=1.2` 时给出的补全。

6. **查询–键归一化下的学习率稳定性。** 在峰值学习率 $\eta \in \{2\times 10^{-3}, 6\times 10^{-3}, 1.5\times 10^{-2}\}$ 上训练我们的 6 块字节级 `GPT`，一边用标准的 `CausalAttention`，一边用在 `CausalAttention.qkv` 内部对 `q` 和 `k` 施加 `RMSNorm(d_h)` 的变体（:numref:`subsec_qk-norm`）。查询–键归一化会把最大稳定学习率推移多少？
   :exlabel:`ex_gpt-qk-norm-sensitivity`

[讨论](https://d2l.discourse.group/t/36775)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §11.2]{.kicker}

仅解码器语言模型（GPT）<br>**因果栈与绑定嵌入 · 字节级预训练 · SwiGLU 与循环神经网络基线 · 采样 · 加载 GPT-2 · 现代配方**
:::
:::

::: {.slide title="长度为 T 的一个窗口训练 T 个预测问题"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- 自回归语言模型依照链式法则（chain rule）把序列概率分解为 $P(x_{1:T+1}) = \prod_{t=1}^T P(x_{t+1} \mid x_{1:t})$。
- **并行教师强制（teacher forcing）：**不必为各个前缀分别做 $T$ 次前向，那些前缀的长度是 $1, \dots, T$；**仅解码器 GPT** 在因果掩码下，用**一次并行前向**为全部 $T$ 个前缀预测打分。
:::

::: {.col .fig}
@fig:ch11-tf-gpt-parallel-prefixes
:::
:::
:::

::: {.slide title="GPT 架构：嵌入、因果栈与绑定头"}
[架构总览]{.kicker}

::: {.cols .vc}
::: {.col}
- **输入嵌入（$\mathbf{E} \in \mathbb{R}^{V \times d}$）：**把离散词元 ID $x_1, \dots, x_T$ 映射为初始残差流向量，位于 $\mathbb{R}^{B \times T \times d}$ 之中。
- **因果 Transformer 栈（$L$ 个块）：**每个 `TransformerBlock` 都对残差流施加因果自注意力和逐位置的前馈网络。
- **最终归一化与权重绑定的输出头（$\mathbf{E}^\top$）：**把归一化后的残差流向量投影为词表上的 logit，$\mathbf{Z} = \mathrm{Norm}(\mathbf{H}^{(L)})\mathbf{E}^\top \in \mathbb{R}^{B \times T \times V}$，并复用 $\mathbf{E}$，从而省下 $V d$ 个参数（GPT-2 Small 中为 $38.6\text{M}$）。
:::

::: {.col .fig}
@fig:mdl-transformers-gpt-stack
:::
:::
:::

::: {.slide title="融合的因果自注意力：旋转位置编码与分组查询注意力"}
[因果注意力]{.kicker}

::: {.cols .vc}
::: {.col}
- **融合的 QKV 投影：**把 $\mathbf{X}$ 乘以一个矩阵 $\mathbf{W}_{qkv} \in \mathbb{R}^{d \times (d + 2 H_{\text{kv}} d_h)}$，再拆成 $H$ 个查询头和 $H_{\text{kv}} \le H$ 个键值头。
- **旋转位置编码 + 因果掩码（`is_causal=True`）：**按位置角旋转查询和键，并把 $s > t$ 掩成 $-\infty$，于是 $\partial \mathbf{z}_t / \partial \mathbf{x}_s = \mathbf{0}$。
:::

::: {.col .fig}
@fig:ch11-tf-gpt-fused-qkv-gqa
:::
:::
:::

::: {.slide title="位置信息：可学习的表与旋转位置编码"}
[位置编码]{.kicker}

::: {.cols .vc}
::: {.col}
- **`pos='learned'`（GPT-2，2019）：**在栈的底部一次性加上从 `pos_emb` 查得的一行 $\mathbf{p}_t \in \mathbb{R}^d$（形状为 $T_{\max} \times d$）；硬上限是 $T_{\max} = 1{,}024$。
- **`pos='rope'`（默认 / Llama / Qwen）：**在*每一*个注意力层内部，用预先算好的 `d2l.rope_tables(T, head_width)` 旋转 $(\mathbf{q}_t, \mathbf{k}_s)$，从而得到可以扩展到 $32\text{K}$–$1\text{M}$ 个词元的相对得分。
:::

::: {.col .fig .big}
@fig:ch11-tf-gpt-learned-vs-rope
:::
:::
:::

::: {.slide title="十行之内的完整 GPT 前向计算" only="pytorch"}
[前向实现]{.kicker}

给定形状为 `(batch, T)` 的词元 ID `X`，`GPT.forward` 在每一个位置上同时返回形状为 `(batch, T, V)` 的下一词元 logit：

```{.python #gpt-exercises-1}
def forward(self, X):                     # X: (batch, T) token ids
    H, tables = self.token_emb(X), None   # (batch, T, d)
    if self.pos == 'learned':
        H = H + self.pos_emb(torch.arange(X.shape[1], device=X.device))
    else:  # RoPE cosine/sine tables for positions 0, ..., T - 1
        tables = d2l.rope_tables(X.shape[1], self.head_width, device=X.device)
    for blk in self.blks:                 # L pre-norm causal Transformer blocks
        H = blk(H, tables=tables)
    return F.linear(self.norm(H), self.token_emb.weight)  # Weight-tied (batch, T, V)
```

::: {.d2l-note}
把输出投影绑定到 `self.token_emb.weight`，意味着罕见词元会在两处收到梯度更新：既在它们出现于输入前缀之时，也在它们于 softmax 分母中被拿来对比之时。
:::
:::

::: {.slide title="十行之内的完整 GPT 前向计算" only="jax"}
[前向实现]{.kicker}

给定形状为 `(batch, T)` 的词元 ID `X`，`GPT.__call__` 在每一个位置上同时返回形状为 `(batch, T, V)` 的下一词元 logit：

```{.python #gpt-exercises-2}
def __call__(self, X):                    # X: (batch, T) token ids
    H, tables = self.token_emb(X), None   # (batch, T, d)
    if self.pos == 'learned':
        H = H + self.pos_emb(jnp.arange(X.shape[1]))
    else:  # RoPE cosine/sine tables for positions 0, ..., T - 1
        tables = d2l.rope_tables(X.shape[1], self.head_width)
    for blk in self.blks:                 # L pre-norm causal Transformer blocks
        H = blk(H, tables=tables)
    return self.token_emb.attend(self.norm(H))  # Weight-tied (batch, T, V)
```

::: {.d2l-note}
经由 `self.token_emb.attend` 把输出投影绑定起来，意味着罕见词元会在两处收到梯度更新：既在它们出现于输入前缀之时，也在它们于 softmax 分母中被拿来对比之时。
:::
:::

::: {.slide title="按深度缩放的权重初始化（1/√(2L)）"}
[初始化]{.kicker}

::: {.cols .vc}
::: {.col}
- `init_weights` 从 $\mathcal{N}(0, 0.02^2)$ 抽取嵌入和投影，并把两个残差写回矩阵（`W_o`、`W_2`）按 $1/\sqrt{2L}$ 缩放。
- 有 $2L$ 个子层向前置归一化的残差流写入，因此从第 1 块起，初始残差流的方差就保持在嵌入方差附近。
:::

::: {.col .fig .narrow}
@fig:ch11-tf-gpt-depth-init
:::
:::

@gpt-from-blocks-to-a-language-model-5
:::

::: {.slide title="自回归交叉熵目标"}
[训练目标]{.kicker}

给定输入窗口 $\mathbf{x} = (x_1, \dots, x_T)$ 与移位后的目标 $\mathbf{y} = (x_2, \dots, x_{T+1})$，训练在全部 $B \times T$ 个位置上最小化平均负对数似然：

$$\mathcal{L}(\boldsymbol{\theta}) = -\frac{1}{BT} \sum_{b=1}^{B} \sum_{t=1}^{T} \log \mathrm{softmax}\bigl(\mathbf{z}_{b,t}(\boldsymbol{\theta})\bigr)_{x_{b, t+1}}$$

@!gpt-the-objective
:::

::: {.slide title="WikiText-103 上的字节级语言建模"}
[语料与初始化核对]{.kicker}

我们训练一个 6 块的字节级 `GPT`（$V = 256, d = 256, H = 8, L = 6, T = 128$，参数量 $4.79\text{M}$），语料是 **WikiText-103** 的 $270\text{M}$ 个原始 UTF-8 字节：

@gpt-training-the-model-1

@gpt-from-blocks-to-a-language-model-2

::: {.d2l-note}
**训练前的健全性检查：**在第 $0$ 步，随机 logit 给每个字节大致均匀的概率 $1/256$，因此初始损失（$5.5\text{--}5.7\text{ nats/byte}$）接近 $\ln 256 \approx 5.55\text{ nats/byte}$。
:::
:::

::: {.slide title="现代预训练优化器（optimizer，LMOptimizer）"}
[优化配方]{.kicker}

::: {.cols .vc}
::: {.col}
- `LMOptimizer` 把 AdamW（$\eta_{\max} = 2 \times 10^{-3}$）、线性预热 + 余弦衰减，以及全局梯度裁剪（$\le 1.0$）组合在一起：
  $$\eta_t = \eta_{\max} \cdot \frac{1}{2}\Bigl(1 + \cos\bigl(\pi \tfrac{t - t_w}{S - t_w}\bigr)\Bigr)$$
- **选择性权重衰减（只对二维矩阵取 $\lambda = 0.1$）：**豁免嵌入（`*emb*`）、一维 `RMSNorm` 增益，以及偏置。
:::

::: {.col .fig}
@fig:ch11-tf-gpt-lm-optimizer
:::
:::
:::

::: {.slide title="训练曲线与经验熵标尺"}
[训练结果]{.kicker}

::: {.cols .vc}
::: {.col}
- **快速收敛：**在 $1{,}000$ 步（$8.2\text{M}$ 字节，约为语料的 $\sim 3\%$）内，验证交叉熵从 $\approx 5.6$ 降到 **$1.34\text{ nats/byte}$**（$\approx 1.93\text{ bits/byte}$）。
- **同一批字节上、基于计数的基准：**
  - 均匀猜测（$\ln 256$）：**$5.55\text{ nats/byte}$**
  - 经验一元频率：**$3.17\text{ nats/byte}$**
  - 经验二元转移：**$2.45\text{ nats/byte}$**
:::

::: {.col .fig}
@!gpt-training-the-modern-configuration
:::
:::
:::

::: {.slide title="训练曲线与经验熵标尺（续）"}
[训练结果]{.kicker}

一元标尺和二元标尺，就是训练字节的前 $10\text{M}$ 个字节上的普通计数：

@gpt-training-the-model-4
:::

::: {.slide title="受控消融：种子波动与 SwiGLU 的收益"}
[实验严谨性]{.kicker}

为了把真正的架构改进和随机初始化噪声区分开，我们把 `act='swiglu'` 训练了三个独立种子，并把参数量匹配的 `act='gelu'` 也训练了三个种子：

@!gpt-run-to-run-spread

- **运行间可重复性很高：**在三个随机种子上，验证损失的变化**小于 $0.01\text{ nats/byte}$**。
- **`SwiGLU` 的优势在统计上很清楚：**在相同的参数量（$4.79\text{M}$）和每步耗时下，`SwiGLU` 比 `GELU` 好 **$\sim 0.06\text{ nats/byte}$**（$> 5\times$ 种子波动）。
- **后置归一化组：**带有同样 100 步预热、或者完全不预热的 `pre_norm=False` 块，会停在一元熵 **$3.17\text{ nats/byte}$**：子层输出长得超过了归一化后的残差流，所有词元都以同一个向量结束，训练无法恢复。用 500 步预热时，后置归一化训练到约 $1.38$，略落后于前置归一化（$1.34$）。
:::

::: {.slide title="与参数量匹配的循环模型比较"}
[Transformer 与 RNNLM]{.kicker}

我们训练一个匹配的 `d2l.RNNLM`（$d_{\text{rnn}} = 1{,}920$，参数量 $4.74\text{M}$），学习率取三个值，并按窗口位置 $t \in \{0, 1, 4, 16, 64, 127\}$ 查看验证损失：

@!gpt-against-a-recurrent-network

::: {.d2l-note}
**差距为何随上下文位置 $t$ 变大：**在 $t = 0$（1 字节上下文）时，两个模型的得分都约为 $2.5\text{ nats}$（二元上限是 $2.45$）。到了 $t = 16 \dots 127$，循环神经网络在约 $1.4\text{ nats}$ 处走平，因为历史必须挤过 $t$ 次顺序的 $\tanh$ 步骤，而 `GPT` 用 $O(1)$ 跳直接关注任何一个先前字节（约 $1.3\text{ nats}$）。
:::
:::

::: {.slide title="自回归解码：温度与最高 k 个"}
[采样机制]{.kicker}

::: {.cols .vc}
::: {.col}
- 在每一个解码步，`GPT.generate` 把 logit $\mathbf{z}_t \in \mathbb{R}^V$ 按**温度 $\tau > 0$**缩放，并截断到**最高 $k$ 个**候选：
  $$p_v = \frac{\exp(z_{t,v} / \tau)}{\sum_{u \in \mathcal{V}_k} \exp(z_{t,u} / \tau)}$$
:::

::: {.col .fig}
@fig:ch11-tf-gpt-sampling-pipeline
:::
:::
:::

::: {.slide title="自回归解码：温度与最高 k 个（续）"}
[采样机制]{.kicker}

$\tau = 0.7, k = 8$ 把概率质量集中到干净的英文单词上，而 $\tau = 2.0$ 则会向乱码摊平：

@!gpt-sampling-from-the-model-2
:::

::: {.slide title="加载预训练的 OpenAI GPT-2 Small（124M）"}
[检查点加载]{.kicker}

::: {.cols .vc}
::: {.col}
- 把 GPT-2 在 2019 年的设置（`norm='layer'`、`act='gelu'`、`pos='learned'`、`bias=True`）传给 `d2l.GPT`，就会实例化出完全一致的 **GPT-2 Small** 架构：
```{.python #gpt-exercises-3}
gpt2 = GPT(vocab_size=50257, num_hiddens=768,
           num_heads=12, num_blks=12, max_len=1024,
           pos='learned', norm='layer', act='gelu',
           pre_norm=True, bias=True)
```
:::

::: {.col .fig}
@fig:ch11-tf-gpt-checkpoint-map
:::
:::
:::

::: {.slide title="陷阱：在 PyTorch 中转置 Conv1D 权重" only="pytorch"}
[权重布局陷阱]{.kicker}

OpenAI 最初的 TensorFlow 版 GPT-2 代码使用 `Conv1D` 层，权重矩阵按 `(in_features, out_features)` 存储，而 PyTorch 的 `nn.Linear` 按 `(out_features, in_features)` 存储：

```{.python #gpt-exercises-4}
for i, blk in enumerate(gpt2.blks):
    modules = {f'h.{i}.ln_1': blk.norm1, f'h.{i}.ln_2': blk.norm2,
               f'h.{i}.attn.c_attn': blk.attention.W_qkv,
               f'h.{i}.attn.c_proj': blk.attention.W_o,
               f'h.{i}.mlp.c_fc': blk.ffn.W_1, f'h.{i}.mlp.c_proj': blk.ffn.W_2}
    for key, module in modules.items():
        W = weights[key + '.weight']                # Conv1D layout: (in, out)
        module.weight.copy_(W.T if W.ndim == 2 else W)  # Transpose 2D matrices
        module.bias.copy_(weights[key + '.bias'])
```

::: {.d2l-note .warn}
**静默错误隐患：**因为 `c_proj` 的形状是正方形 `(768, 768)`，忘掉 `.T` 也会通过每一项形状断言而不报错——只有在真实文本上做困惑度检查，才能抓住这个被转置的矩阵。
:::
:::

::: {.slide title="在 JAX 中匹配 Conv1D 与 nnx.Linear 的布局" only="jax"}
[权重布局陷阱]{.kicker}

OpenAI 最初的 TensorFlow 版 GPT-2 代码使用 `Conv1D` 层，权重矩阵按 `(in_features, out_features)` 存储——这正是 Flax 中 `nnx.Linear` 的核布局：

```{.python #gpt-exercises-5}
for i, blk in enumerate(gpt2.blks):
    for linear, key in ((blk.attention.W_qkv, f'h.{i}.attn.c_attn'),
                        (blk.attention.W_o, f'h.{i}.attn.c_proj'),
                        (blk.ffn.W_1, f'h.{i}.mlp.c_fc'),
                        (blk.ffn.W_2, f'h.{i}.mlp.c_proj')):
        linear.kernel[...] = weights[key + '.weight']  # Both use (in, out)
        linear.bias[...] = weights[key + '.bias']
```

::: {.d2l-note .warn}
**静默错误隐患：**如果忘了某个框架把线性层权重存成 `(in, out)` 还是 `(out, in)`，就会静默打乱 `c_proj` `(768, 768)` 这样的正方形投影，而且不抛出形状错误——加载后的检查点一定要用留出文本上的困惑度来核验。
:::
:::

::: {.slide title="用困惑度与文本核验加载的 GPT-2 Small"}
[检查点核验]{.kicker}

在《时间机器》上评估加载后的、参数量为 `124.4M` 的 `gpt2` 模型，得到的每词元交叉熵为 $3.89\text{ nats}$（困惑度 $e^{3.89} \approx 49$，均匀猜测则对应 $50{,}257$），以及连贯的贪心续写和采样续写：

@gpt-loading-gpt-2-3
:::

::: {.slide title="GPT-2 Small 的贪心续写与采样续写"}
[检查点核验]{.kicker}

@!gpt-loading-gpt-2-4

@!gpt-loading-gpt-2-5
:::

::: {.slide title="现代开放权重大语言模型的架构配方"}
[前沿比较]{.kicker}

::: {.cols .vc}
::: {.col}
- 2023–2025 年间每一个主要的开放权重、仅解码器家族，都共享我们默认的 `GPT` 主干（`RMSNorm`、`RoPE`、`SwiGLU`）。
- **前沿上的两条分化轴：**
  1. **键值缓存压缩（§{sec_kv-cache}）：**分组查询注意力（$32{:}8$ 或 $64{:}8$）、$5{:}1$ 的局部/全局窗口（Gemma 3），或低秩 MLA（DeepSeek-V3）。
  2. **前馈网络稀疏性（sparse）（§{sec_moe}）：**稠密的 `SwiGLU` 对比细粒度混合专家（$128$–$256$ 个专家）。
:::

::: {.col .fig .big}
@fig:ch11-tf-gpt-frontier-evolution
:::
:::
:::

::: {.slide title="概念检查：参数、困惑度与对称性"}
[检验你的理解]{.kicker}

用三道具体计算来检验你的理解：

1. **估算 GPT-2 Medium 的规模：**GPT-2 Medium 有 $L = 24$ 个块，宽度 $d = 1024$，词表 $V = 50{,}257$，可学习位置 $T_{\max} = 1024$，以及一个权重绑定的头。请估算它的总参数量。
2. **困惑度作为有效分支因子（branching factor）：**我们的字节级 GPT 达到 $1.35\text{ nats/byte}$，而 GPT-2 Small 在《时间机器》上的得分是 $3.89\text{ nats/token}$。每一种损失各对应于多少个等可能的选择？
3. **零层权重绑定的陷阱：**若 `num_blks=0`，且 $\mathbf{E}$ 的每一行都是单位范数，那么哪一个下一词元 $x_{t+1}$ 在 $\mathbf{z}_t = \mathbf{e}_{x_t}\mathbf{E}^\top$ 中总是得到最高的 logit？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$\approx 355\text{M}$ 个参数：**块中 $24 \times 12(1024)^2 \approx 302.0\text{M}$，`token_emb` 中 $+ 50{,}257 \times 1024 \approx 51.5\text{M}$，`pos_emb` 中 $+ 1.0\text{M}$。
2. 字节模型对应 **$e^{1.35} \approx 3.9$ 个字节**（出自 $256$ 个）；GPT-2 对应 **$e^{3.89} \approx 49$ 个子词词元**（出自 $50{,}257$ 个）。
3. **$x_{t+1} = x_t$（重复当前词元）：**对称的格拉姆矩阵（Gram matrix）$\mathbf{E}\mathbf{E}^\top$ 使 $\mathbf{e}_i^\top \mathbf{e}_j$ 在对角线 $j = i$ 上达到最大。注意力与前馈网络打破这一对称。
:::
:::

::: {.slide title="小结：构建并训练仅解码器 GPT"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **因果栈与绑定头：**融合的 $\mathbf{W}_{qkv}$、旋转位置编码、下三角掩码，以及共享的 $\mathbf{E} \in \mathbb{R}^{V \times d}$，在一次前向中训练全部 $T$ 个前缀预测。
- **`1/√(2L)` 初始化与 `LMOptimizer`：**只对二维矩阵做权重衰减的 AdamW，加上预热 + 余弦衰减，达到 $1.34\text{ nats/byte}$，用了 $1{,}000$ 步。
- **受控基线与 GPT-2 加载：**`SwiGLU` 比 `GELU` 好 $0.06\text{ nats}$；直接加载官方的 `124M` GPT-2。
:::

::: {.col .fig .big}
@fig:ch11-tf-gpt-summary
:::
:::
:::
