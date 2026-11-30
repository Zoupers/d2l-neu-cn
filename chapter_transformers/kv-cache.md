# 键值缓存与缓存缩减（The KV Cache and Cache Reduction）
:label:`sec_kv-cache`

仔细看 `GPT.generate`（:numref:`subsec_gpt-sampling`）在解码（decode）步骤 $t$ 做了什么：要采样词元（token）$t+1$，它就对长度为 $t$ 的整个前缀 $x_{1:t}$ 做一次完整的前向传播（forward pass），只读取最后一个 logit 向量 $\mathbf{z}_t \in \mathbb{R}^V$，追加 $x_{t+1}$，到了步骤 $t+1$ 又把 $x_{1:t+1}$ 重新送过全部 $L$ 个 Transformer 块（Transformer block）。因果注意力（causal attention）是下三角的，因此每一层（layer）里 $s \le t$ 的表示只依赖于词元 $1, \dots, s$，于是在步骤 $t$ 重算位置 $1, \dots, t-1$ 的键（key）和值（value），得到的就是步骤 $t-1$ 已经算好的同一批张量。在生成 $T$ 个词元的过程中，这种冗余重算把 $O(T^2)$ 个词元送过权重（weight）矩阵，而实际上送 $T$ 个就够了。

把过去的键和值存进**键值缓存（key–value cache, KV cache）**（:numref:`fig_kv-cache`），就能消除这种冗余：在步骤 $t$，每一层只把单个新词元 $x_t$ 投影成 $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$，把 $(\mathbf{k}_t, \mathbf{v}_t)$ 写入预分配缓冲区的槽位 $t$，再让 $\mathbf{q}_t$ 对已缓存的前缀 $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$ 做注意力。

去掉冗余的浮点运算次数（FLOPs），却暴露出硬件瓶颈：**显存容量（memory capacity）与显存带宽（memory bandwidth）**。单词元解码时，每生成一个词元，都必须把模型权重和整份键值缓存从 GPU 的高带宽显存（high-bandwidth memory, HBM）里搬出来，才能做完寥寥几次矩阵–向量积（matrix–vector product）。上下文（context）一长，或者批量（batch）一大，键值缓存就会涨到数十 GB，并给解码吞吐（throughput）封顶。本节前半部分建立带缓存的前向传播，并在硬件屋顶线（roofline）上分析**预填充（prefill）**、**解码**和**批量处理（batching）**。后半部分（:numref:`sec_kv-cache-reduction`）沿三个维度压缩键值缓存：注意力头（attention head）的数目（**分组查询注意力（grouped-query attention, GQA）/多查询注意力（multi-query attention, MQA）**）、通道（channel）宽度（**低秩（low-rank）键值投影**），以及序列（sequence）长度（**带注意力下沉（attention sink）的滑动窗口**）。

```{.python .input #kv-cache-generation-and-the-kv-cache}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #kv-cache-generation-and-the-kv-cache}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #kv-cache-generation-and-the-kv-cache-1}
%%tab jax
from functools import partial
```

## 从重算到缓存（From Recomputation to Caching）

![位置 $t$ 的一个解码步骤。朴素生成重算前缀的每一行键、每一行值和每一行得分（score），然后只用最后一行。有了键值缓存，过去的键和值从显存读出，这一步只计算一行新的键、一行新的值和一行新的得分。](../img/mdl-transformers-kv-cache.svg)
:label:`fig_kv-cache`

### 带缓存的前向传播（The Cached Forward Pass）
:label:`subsec_kv-cache-cached-forward`

为什么每个块缓存的是键和值 $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$，而不是查询（query）$\mathbf{Q}_{1:t}$ 或残差状态 $\mathbf{H}_{1:t}$？在因果掩码（causal mask）下，查询 $\mathbf{q}_s$（$s < t$）只在发出词元 $s+1$ 时用到，之后再也不会被引用。而把*旋转位置编码（rotary position embedding, RoPE）之后*的键 $\mathbf{k}_s$ 和值 $\mathbf{v}_s$（形状各为 $(B, H_{\textrm{kv}}, 1, d_h)$）缓存下来，过去的词元就不必再被 $\mathbf{W}_k, \mathbf{W}_v$ 重新投影，也不必再做一次旋转位置编码。

`init_cache` 为 $L$ 个块中的每一个预分配形状为 $(B, H_{\textrm{kv}}, T_{\max}, d_h)$、初始为零的键缓冲区和值缓冲区 `ks, vs`。:numref:`fig_mdl-transformers-kv-buffer` 展示了生成进行到中途的这样一个缓冲区：位置 $t$ 之前的槽位已经填好，当前步骤写入槽位 $t$，其余槽位仍是零，并被掩码遮住。

![位置 $t$ 这一步期间，一个块的缓存缓冲区（一条序列、一个键值头）。槽位 $0, \dots, t-1$ 保存更早步骤的键和值。这一步把 $\mathbf{k}_t$ 和 $\mathbf{v}_t$ 写入槽位 $t$。$t$ 之后的槽位仍是零，掩码把它们遮住，因此查询 $t$ 对槽位 $0, \dots, t$ 做注意力。](../img/mdl-transformers-kv-buffer.svg)
:label:`fig_mdl-transformers-kv-buffer`

`forward_cached(model, X, ks, vs, t)` 处理从位置偏移 `t` 开始的 $n$ 个新词元所组成的切片 `X`（把 `offset=t` 传给旋转位置编码，或去索引 `pos_emb[t:t+n]`），把它们的键和值写入 `[:, :, t:t+n, :]`，并对 `[:, :, :t+n, :]` 做注意力：

```{.python .input #kv-cache-the-cached-forward-pass-1}
%%tab pytorch
def init_cache(model, batch_size, max_len):
    """Zeroed keys and values: for every block one buffer of each, of
    shape (batch, kv heads, max_len, head width)."""
    attn = model.blks[0].attention
    shape = (batch_size, attn.num_kv_heads, max_len,
             attn.kv_hiddens // attn.num_kv_heads)
    p = next(model.parameters())
    cache = [torch.zeros(shape, device=p.device, dtype=p.dtype)
             for _ in range(2 * len(model.blks))]
    for u in cache:  # Fixed addresses, which a compiled step writes into
        torch._dynamo.mark_static_address(u)
    return cache[::2], cache[1::2]

def forward_cached(model, X, ks, vs, t):
    """Logits after the last of the new tokens X, which sit at positions
    t, t + 1, ...; writes their keys and values into the cache."""
    assert all(blk.pre_norm for blk in model.blks), 'pre-norm blocks only'
    T = X.shape[1]
    pos = t + torch.arange(T, device=X.device)  # t: an int or a tensor
    H, tables = model.token_emb(X), None
    if model.pos == 'learned':
        H = H + model.pos_emb(pos)
    else:  # RoPE angles of positions t, ..., t + T - 1, for every block
        tables = d2l.rope_tables(T, model.head_width, t, device=X.device)
    # Query t + i sees the filled positions 0, ..., t + i of the buffer
    mask = torch.arange(ks[0].shape[2], device=X.device) <= pos[:, None]
    for i, blk in enumerate(model.blks):  # Pre-norm, as in d2l.GPT
        attn = blk.attention
        q, k, v = attn.qkv(blk.norm1(H), t, tables)  # Rotated at t, ...
        ks[i][:, :, pos], vs[i][:, :, pos] = k, v    # Written in place
        # Attention over the whole buffer; each group of query heads
        # reads one key-value head: (batch, kv heads, group, T, max_len)
        q = q.unflatten(1, (attn.num_kv_heads, -1))
        S = q @ ks[i][:, :, None].transpose(-1, -2) / math.sqrt(q.shape[-1])
        Y = d2l.masked_softmax(S, mask) @ vs[i][:, :, None]
        H = H + attn.W_o(Y.flatten(1, 2).transpose(1, 2).flatten(2))
        H = H + blk.ffn(blk.norm2(H))
    return F.linear(model.norm(H[:, -1]), model.token_emb.weight), ks, vs
```

```{.python .input #kv-cache-the-cached-forward-pass-1}
%%tab jax
def init_cache(model, batch_size, max_len):
    """Zeroed keys and values: for every block one buffer of each, of
    shape (batch, max_len, kv heads, head width)."""
    attn = model.blks[0].attention
    shape = (batch_size, max_len, attn.num_kv_heads,
             attn.kv_hiddens // attn.num_kv_heads)
    dtype = model.token_emb.embedding[...].dtype
    cache = [jnp.zeros(shape, dtype) for _ in range(2 * len(model.blks))]
    return cache[::2], cache[1::2]

def forward_cached(model, X, ks, vs, t):
    """Logits after the last of the new tokens X, which sit at positions
    t, t + 1, ...; writes their keys and values into the cache."""
    assert all(blk.pre_norm for blk in model.blks), 'pre-norm blocks only'
    B, T = X.shape
    pos = t + jnp.arange(T)  # t: an int or a traced value
    H, tables = model.token_emb(X), None
    if model.pos == 'learned':
        H = H + model.pos_emb(pos)
    else:  # RoPE angles of positions t, ..., t + T - 1, for every block
        tables = d2l.rope_tables(T, model.head_width, t)
    # Query t + i sees the filled positions 0, ..., t + i of the buffer
    mask = jnp.arange(ks[0].shape[1]) <= pos[:, None]
    ks, vs = list(ks), list(vs)
    for i, blk in enumerate(model.blks):  # Pre-norm, as in d2l.GPT
        attn = blk.attention
        q, k, v = (u.swapaxes(1, 2)  # (batch, T, heads, head width)
                   for u in attn.qkv(blk.norm1(H), t, tables))
        # A write past the end of the buffer would not fail: XLA moves the
        # start back, so the caller keeps t + T within max_len
        ks[i] = jax.lax.dynamic_update_slice(ks[i], k, (0, t, 0, 0))
        vs[i] = jax.lax.dynamic_update_slice(vs[i], v, (0, t, 0, 0))
        Y = jax.nn.dot_product_attention(q, ks[i], vs[i], mask=mask)
        H = H + attn.W_o(Y.reshape(B, T, -1))
        H = H + blk.ffn(blk.norm2(H))
    return model.token_emb.attend(model.norm(H[:, -1])), ks, vs
```

借助 `forward_cached`，`generate_cached` 把生成分成两个阶段：（1）**预填充**，用一次并行调用处理长度为 $T_p$ 的整段提示（prompt）（`t = 0, n = T_p`）；（2）**解码**，每一步处理一个新采样出来的词元（在偏移 `t = T_p, T_p+1, ...` 处 `n = 1`）：

```{.python .input #kv-cache-the-cached-forward-pass-2}
%%tab pytorch
def sample(logits, temperature=1.0, top_k=None):
    """One token per row of logits (batch, vocab), as generate draws it."""
    logits = logits / temperature
    if top_k is not None:
        cutoff = torch.topk(logits, top_k).values[:, -1:]
        logits = logits.masked_fill(logits < cutoff, -torch.inf)
    return torch.multinomial(F.softmax(logits, -1), 1)

# One-token steps of fixed shape, compiled once and replayed as CUDA graphs
# (mode='reduce-overhead' sets the first option; the second turns off a
# one-pass softmax that does not apply to a single query over a long cache)
decode_step = torch.compile(forward_cached, dynamic=True, options={
    'triton.cudagraphs': True, 'online_softmax': False})

@torch.inference_mode()
def decode(model, logits, ks, vs, t, num_tokens, temperature=1.0,
           top_k=None):
    """Sample num_tokens tokens per sequence, the first from logits and
    each next one after a step at positions t, t + 1, ...; returns them as
    (batch, num_tokens), and the cache."""
    pos = torch.arange(t, t + num_tokens, device=logits.device)
    tokens = [sample(logits, temperature, top_k)]
    for i in range(num_tokens - 1):  # No step after the last token
        logits, ks, vs = decode_step(model, tokens[-1], ks, vs, pos[i])
        tokens.append(sample(logits, temperature, top_k))
    return torch.cat(tokens, 1), ks, vs

@d2l.add_to_class(d2l.GPT)
def generate_cached(self, prefix, num_tokens, temperature=1.0, top_k=None):
    """Sample as generate does, but never recompute the prefix."""
    assert len(prefix) + num_tokens <= self.max_len, 'cache overflow'
    X = torch.tensor(prefix, device=next(self.parameters()).device)[None]
    ks, vs = init_cache(self, 1, len(prefix) + num_tokens)
    with torch.inference_mode():  # Prefill: the whole prompt in one call
        logits, ks, vs = forward_cached(self, X, ks, vs, 0)
    tokens = decode(self, logits, ks, vs, len(prefix), num_tokens,
                    temperature, top_k)[0]
    return list(prefix) + tokens[0].tolist()
```

```{.python .input #kv-cache-the-cached-forward-pass-2}
%%tab jax
def sample(logits, key, temperature=1.0, top_k=None):
    """One token per row of logits (batch, vocab), as generate draws it."""
    logits = logits / temperature
    if top_k is not None:
        cutoff = jax.lax.top_k(logits, top_k)[0][:, -1:]
        logits = jnp.where(logits < cutoff, -jnp.inf, logits)
    return jax.random.categorical(key, logits)[:, None]

@partial(jax.jit, static_argnames=('graphdef', 'num_tokens', 'top_k'),
         donate_argnames=('ks', 'vs'))
def decode(graphdef, params, X, ks, vs, t, num_tokens, key,
           temperature=1.0, top_k=None):
    """Feed X at positions t, t + 1, ..., then sample num_tokens tokens
    per sequence; returns them as (batch, num_tokens), and the cache."""
    model = nnx.merge(graphdef, params)
    logits, ks, vs = forward_cached(model, X, ks, vs, t)  # Prefill
    first = sample(logits, jax.random.fold_in(key, 0), temperature, top_k)
    tokens = jnp.zeros((X.shape[0], num_tokens), jnp.int32).at[:, 0].set(
        first[:, 0])
    def step(i, carry):  # Feed token i - 1, sample token i
        ks, vs, tokens = carry
        logits, ks, vs = forward_cached(model, tokens[:, i - 1, None], ks, vs,
                                        t + X.shape[1] + i - 1)
        token = sample(logits, jax.random.fold_in(key, i), temperature, top_k)
        return ks, vs, tokens.at[:, i].set(token[:, 0])
    ks, vs, tokens = jax.lax.fori_loop(1, num_tokens, step, (ks, vs, tokens))
    return tokens, ks, vs

@d2l.add_to_class(d2l.GPT)
def generate_cached(self, prefix, num_tokens, temperature=1.0, top_k=None):
    """Sample as generate does, but never recompute the prefix."""
    assert len(prefix) + num_tokens <= self.max_len, 'cache overflow'
    ks, vs = init_cache(self, 1, len(prefix) + num_tokens)
    tokens = decode(*nnx.split(self), jnp.asarray(prefix)[None], ks, vs, 0,
                    num_tokens, d2l.get_key(), temperature, top_k)[0]
    return list(prefix) + jax.device_get(tokens)[0].tolist()
```

### 检验严格等价（Checking Exact Equivalence）
:label:`subsec_kv-cache-same-logits`

在给 `generate_cached` 计时之前，我们先验证：预填充一段提示，再逐个词元走过缓存，得到的 **logit 与一次性对完整序列运行 `model(X)` 完全相同**（差别只在浮点舍入 $\sim 10^{-6}$ 以内），`pos='rope'` 和 `pos='learned'` 都是如此：

```{.python .input #kv-cache-checking-the-cache-2}
%%tab pytorch
gpt = d2l.GPT
```

```{.python .input #kv-cache-checking-the-cache-2}
%%tab jax
def gpt(*args, **kwargs):  # Fresh random weights for every model
    return d2l.GPT(*args, **kwargs, rngs=nnx.Rngs(d2l.get_key()))
```

现在我们在两种位置嵌入（positional embedding）下各实例化一个 3 块的 `GPT`：旋转位置编码（`pos='rope'`），以及学习到的绝对位置嵌入（absolute position embedding，`pos='learned'`）。用一次调用预填充一段 $48$ 个词元的序列的前 $16$ 个词元，再逐词元走过其余 $32$ 个位置，并测量它与完整的、不带缓存的前向传播 `model(x)` 之间的最大绝对偏差：

```{.python .input #kv-cache-same-logits-measured-1}
%%tab pytorch
for pos in ('rope', 'learned'):
    model = gpt(vocab_size=97, num_hiddens=128, num_heads=4, num_blks=3,
                pos=pos).eval()
    x = torch.randint(0, 97, (1, 48))
    ks, vs = init_cache(model, 1, 48)
    with torch.inference_mode():
        full = model(x)[0, 15:]  # Logits after positions 15, ..., 47
        logits, ks, vs = forward_cached(model, x[:, :16], ks, vs, 0)
        outs = [logits]
        for t in range(16, 48):
            logits, ks, vs = forward_cached(model, x[:, t:t + 1], ks, vs, t)
            outs.append(logits)
    err = (torch.cat(outs) - full).abs().max()
    print(f'{pos}: max |full - cached| = {err:.1e}')
```

```{.python .input #kv-cache-same-logits-measured-1}
%%tab jax
with jax.default_matmul_precision('highest'):
    for pos in ('rope', 'learned'):
        model = gpt(vocab_size=97, num_hiddens=128, num_heads=4,
                    num_blks=3, pos=pos)
        model.eval()
        x = jax.random.randint(d2l.get_key(), (1, 48), 0, 97)
        full = model(x)[0, 15:]  # Logits after positions 15, ..., 47
        ks, vs = init_cache(model, 1, 48)
        logits, ks, vs = forward_cached(model, x[:, :16], ks, vs, 0)
        outs = [logits]
        for t in range(16, 48):
            logits, ks, vs = forward_cached(model, x[:, t:t + 1], ks, vs, t)
            outs.append(logits)
        err = jnp.abs(jnp.concatenate(outs) - full).max()
        print(f'{pos}: max |full - cached| = {err:.1e}')
```

### 测量从二次到线性的加速（Measuring the Quadratic-to-Linear Speedup）
:label:`subsec_kv-cache-speedup`

在一个 12 层、GPT-2 规模的模型（$d = 768, H = 12, L = 12$）上，比较一次覆盖 $n$ 个词元的无缓存前向传播的墙钟时间（wall-clock time）（`time_forward`，朴素解码在*每一步*都要重做它）和上下文长度为 $n$ 时一步带缓存解码的时间（`time_decode`），就能看出长上下文生成为什么必须使用缓存：

```{.python .input #kv-cache-same-logits-measured-2}
%%tab pytorch
torch.set_float32_matmul_precision('high')  # fp32 matmuls may use tf32
device = d2l.try_gpu()
model = gpt(vocab_size=50257, num_hiddens=768, num_heads=12, num_blks=12,
            max_len=4096).to(device).eval()  # GPT-2's vocabulary and size
print(f'{d2l.num_params(model) / 1e6:.0f}M parameters')
```

```{.python .input #kv-cache-same-logits-measured-2}
%%tab jax
model = gpt(vocab_size=50257, num_hiddens=768, num_heads=12, num_blks=12,
            max_len=4096)  # GPT-2's vocabulary and size
model.eval()
print(f'{d2l.num_params(model) / 1e6:.0f}M parameters')
```

接下来用 `d2l.Benchmark` 定义两个计时辅助函数：`time_forward(model, n)` 测量一次经过编译的、覆盖 $n$ 个词元的完整前缀前向传播，而 `time_decode(model, batch_size, n)` 对从上下文长度 $n$ 开始的 $32$ 步单词元带缓存解码，取其墙钟延迟（latency）的平均：

```{.python .input #kv-cache-checking-the-cache-3}
%%tab pytorch
def time_forward(model, n):
    """Seconds for a compiled forward pass over n random tokens."""
    device = next(model.parameters()).device
    x = torch.randint(0, model.token_emb.num_embeddings, (1, n),
                      device=device)
    forward = torch.compile(model)
    with torch.inference_mode():
        return d2l.Benchmark(lambda: forward(x)[:, -1]).time

def time_decode(model, batch_size, n):
    """Seconds per decode step for batch_size sequences at context n,
    averaged over 32 steps."""
    device = next(model.parameters()).device
    logits = torch.zeros(batch_size, model.token_emb.num_embeddings,
                         device=device)  # Uniform: random first tokens
    ks, vs = init_cache(model, batch_size, n + 32)
    return d2l.Benchmark(
        lambda: decode(model, logits, ks, vs, n, 33)).time / 32
```

```{.python .input #kv-cache-checking-the-cache-3}
%%tab jax
@partial(jax.jit, static_argnames='graphdef')
def last_logits(graphdef, params, X):
    """The step of naive generation: a forward pass over all of X."""
    return nnx.merge(graphdef, params)(X)[:, -1]

def time_forward(model, n):
    """Seconds for a forward pass over n random tokens."""
    graphdef, params = nnx.split(model)
    x = jax.random.randint(d2l.get_key(), (1, n), 0,
                           model.token_emb.num_embeddings)
    return d2l.Benchmark(lambda: last_logits(graphdef, params, x)).time

def time_decode(model, batch_size, n):
    """Seconds per decode step for batch_size sequences at context n,
    averaged over 32 steps."""
    graphdef, params = nnx.split(model)
    x = jax.random.randint(d2l.get_key(), (batch_size, 1), 0,
                           model.token_emb.num_embeddings)
    cache = init_cache(model, batch_size, n + 32)
    def run():
        nonlocal cache  # decode consumes the cache and returns it updated
        tokens, *cache = decode(graphdef, params, x, *cache, n - 1, 32,
                                d2l.get_key())
        return tokens
    return d2l.Benchmark(run).time / 32
```

把上下文长度 $n$ 按 2 的幂从 $256$ 扫到 $4{,}032$ 个词元，对比的是无缓存每一步的线性增长，以及带缓存解码步骤近乎平坦的延迟：

```{.python .input #kv-cache-checking-the-cache-4}
%%tab pytorch, jax
lengths, t_naive, t_cached = [256, 512, 1024, 2048, 4032], [], []
for n in lengths:
    t_naive.append(time_forward(model, n))
    t_cached.append(time_decode(model, 1, n))
    print(f'n={n:4d}: naive {1e3 * t_naive[-1]:5.1f} ms, '
          f'cached {1e3 * t_cached[-1]:4.1f} ms per token')
```

在双对数坐标上画出两条逐词元延迟曲线，可以看到朴素步骤的代价与上下文长度 $n$ 成比例增长，而缓存步骤近乎平坦（新的查询仍要和全部 $n$ 个已缓存的键计算得分，但这项代价的常数很小）：

```{.python .input #kv-cache-checking-the-cache-1}
%%tab pytorch, jax
d2l.plot(lengths, [[1e3 * t for t in t_naive], [1e3 * t for t in t_cached]],
         'context length', 'ms per token', legend=['naive', 'cached'],
         xscale='log', yscale='log')
```

在一段 $3{,}584$ 个词元的提示之后，再端到端（end-to-end）生成 $256$ 个新词元，把 `model.generate` 换成 `model.generate_cached`，墙钟时间能加快一个数量级以上：

```{.python .input #kv-cache-same-logits-measured-3}
%%tab pytorch, jax
prefix = list(range(3584))  # Any token ids will do for timing
for name, gen in (('naive ', model.generate),
                  ('cached', model.generate_cached)):
    t = d2l.Benchmark(lambda: gen(prefix, 256), warmup=1, repeats=1).time
    print(f'{name}: 256 tokens in {t:4.1f} s = {256 / t:5.1f} tokens/s')
```

## 显存容量与硬件屋顶线（Memory Capacity and the Hardware Roofline）
:label:`subsec_kv-cache-memory`

对于有 $L$ 个块、批量大小 $B$、序列长度 $n$、$H_{\textrm{kv}}$ 个宽度为 $d_h$ 的键值头、并且每个数占 $b$ 字节的模型（FP32 时 $b = 4$，BF16/FP16 时为 $2$，FP8 时为 $1$），每个块存储两个形状为 $(B, H_{\textrm{kv}}, n, d_h)$ 的张量（$\mathbf{K}$ 与 $\mathbf{V}$）。因此键值缓存的总占用为

$$
M_{\textrm{KV}}(n, B) \;=\; 2 \, b \, B \, L \, n \, H_{\textrm{kv}} \, d_h \;\;\textrm{bytes}.
$$
:eqlabel:`eq_kv-cache-bytes`

```{.python .input #kv-cache-memory-required-by-the-kv-cache-1}
%%tab pytorch, jax
#@save
def kv_cache_bytes(model, num_tokens, batch_size=1, bytes_per_elem=4):
    """Bytes of the keys and values of num_tokens positions in every block
    of a GPT, for batch_size sequences."""
    attn = model.blks[0].attention
    return (2 * len(model.blks) * attn.kv_hiddens * num_tokens * batch_size
            * bytes_per_elem)
```

在我们这个 124M 参数（parameter）的 FP32 模型上、于 $n = 4{,}096$ 个词元处计算 `kv_cache_bytes`，可以确认分到的缓存缓冲区与 :eqref:`eq_kv-cache-bytes` 一致（$288\textrm{ MiB}$），并且已经超过模型权重 $471\textrm{ MiB}$ 占用的一半：

```{.python .input #kv-cache-the-memory-bill}
%%tab pytorch, jax
bytes_per_param = 4  # fp32 weights
weight_bytes = bytes_per_param * d2l.num_params(model)
ks, vs = init_cache(model, 1, 4096)
print(f'cache buffers {sum(u.nbytes for u in ks + vs) / 2**20:.0f} MiB, '
      f'formula {kv_cache_bytes(model, 4096) / 2**20:.0f} MiB, '
      f'weights {weight_bytes / 2**20:.0f} MiB')
```

### 屋顶线上的预填充与解码（Prefill vs. Decode on the Roofline）
:label:`subsec_kv-cache-prefill-decode`

为什么一次 2,048 个词元的预填充，单次调用所花的时间，竟和大约 15 次单词元解码步骤处在同一个数量级？**屋顶线模型**（:numref:`fig_kv-cache-roofline`）用**算术强度（arithmetic intensity）**（高带宽显存与计算单元之间，每搬运一字节所完成的浮点运算次数）解释了这一差别：

- **预填充（$n = 2048$ 个词元并行，计算受限（compute-bound））：** 每个权重矩阵 $\mathbf{W}$ 从高带宽显存读出一次，再与 $B n$ 个词元向量相乘（在 $b_w N_{\textrm{params}}$ 个权重字节上做 $2 B n N_{\textrm{params}}$ 次浮点运算），算术强度为 $\sim 2 B n / b_w \gg 80\textrm{ FLOPs/byte}$，远高于 GPU 的脊点（ridge point），并使张量核心（Tensor Core）饱和。
- **单流（single-stream）解码（$B = 1, n = 1$，每步一个词元，显存带宽受限（memory-bandwidth bound））：** 每一步只做 $2 N_{\textrm{params}}$ 次矩阵–向量浮点运算，却要从高带宽显存搬出**全部** $b_w N_{\textrm{params}}$ 个权重字节，再加上 $M_{\textrm{KV}}(n, 1)$ 个缓存字节，算术强度为 $\le 2 / b_w \approx 0.5\textrm{ FLOPs/byte}$（FP32 下即此值，BF16 下则为 $1.0\textrm{ FLOP/byte}$），比计算屋顶（compute roof）低 $100\times$ 以上。

![RTX 4090 的 fp32 屋顶线。可达吞吐取二者中较小的一个：约 83 TFLOP/s 的计算屋顶，以及算术强度乘以约 1 TB/s 的显存带宽；两者在大约每字节 82 FLOPs 的脊点相交。GPT-2 规模的模型在 2,048 个词元的上下文里，一个解码步骤每字节只做 0.38 FLOPs，远远落在带宽斜坡的下段；2,048 个词元的预填充若只计入权重和缓存，大约是 780，位于屋顶之下。](../img/mdl-transformers-roofline.svg)
:label:`fig_kv-cache-roofline`

```{.python .input #kv-cache-prefill-is-compute-bound-decode-is-memory-bound}
%%tab pytorch, jax
t_prefill = time_forward(model, 2048)
t_decode = time_decode(model, 1, 2048)
```

把得到的词元吞吐和算术强度，与 $1\textrm{ TB/s}$ 的高带宽显存带宽预算相比较，就能看出单流解码为什么贴近显存带宽的上限，而一次 $2{,}048$ 个词元的预填充吞吐要高出 $100\times$ 以上：

```{.python .input #kv-cache-prefill-and-decode-1}
%%tab pytorch, jax
bandwidth = 1e12  # bytes/s, about an RTX 4090
flops = 2 * d2l.num_params(model)  # One decode step at context 2048
moved = weight_bytes + kv_cache_bytes(model, 2048)
print(f'prefill: {2048 / t_prefill:6.0f} tokens/s')
print(f'decode:  {1 / t_decode:6.0f} tokens/s, bandwidth ceiling '
      f'{bandwidth / moved:.0f} tokens/s')
print(f'FLOPs per byte: decode {flops / moved:.2f}, '
      f'prefill about {2048 * flops / moved:.0f}')
```

### 批量解码（Batched Decoding）
:label:`subsec_kv-cache-batching`

单流解码步骤（$B = 1$）把时间花在从高带宽显存搬出模型的权重字节 $M_{\textrm{weights}} = b_w N_{\textrm{params}}$ 上，因此同时解码一批 $B$ 条序列时，每一次权重读取都被全部 $B$ 个词元复用，同时还要读取 $B$ 份各不相同的键值缓存（$B \, M_{\textrm{KV}}(n, 1)$ 字节）。在显存带宽 $\mathcal{B}_{\textrm{HBM}}$（字节/秒）下，受带宽限制的解码吞吐（词元/秒）为

$$
\textrm{Throughput}(B, n) \;\le\; \frac{B \, \mathcal{B}_{\textrm{HBM}}}{M_{\textrm{weights}} + B \, M_{\textrm{KV}}(n, 1)}.
$$
:eqlabel:`eq_kv-cache-batch-throughput`

批量较小时（$B \, M_{\textrm{KV}} \ll M_{\textrm{weights}}$），吞吐几乎随 $B$ 线性增长（「免费批量（free batching）」）；当 $B$ 或 $n$ 变大（$B \, M_{\textrm{KV}} \gg M_{\textrm{weights}}$）时，键值缓存的读取主导高带宽显存的访存量（memory traffic），吞吐饱和在**键值带宽上限（KV-bandwidth ceiling）** $\mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$：

```{.python .input #kv-cache-batched-decoding}
%%tab pytorch, jax
batches, measured, bounds = [1, 4, 16, 64], [], []
for n in (128, 1024):
    measured.append([b / time_decode(model, b, n) for b in batches])
    nc = kv_cache_bytes(model, n)  # One sequence's cache
    bounds.append([b * bandwidth / (weight_bytes + b * nc) for b in batches])
    print(f'n={n}: ' + ', '.join(f'{r:.0f}' for r in measured[-1])
          + ' tokens/s')
d2l.plot(batches, measured + bounds, 'batch size', 'tokens per second',
         legend=['n=128', 'n=1024'], fmts=('C0-o', 'C1-s', 'C0:', 'C1:'),
         xscale='log', yscale='log', legend_loc='lower right')
```

## 缩小键值缓存（Shrinking the KV Cache）
:label:`sec_kv-cache-reduction`

因为显存容量（:eqref:`eq_kv-cache-bytes`）和大批量解码的吞吐上限（:eqref:`eq_kv-cache-batch-throughput`）都由每条序列的缓存大小 $M_{\textrm{KV}}(n, 1) = 2 b L n H_{\textrm{kv}} d_h$ 决定，现代 Transformer 架构就沿着三条正交（orthogonal）的轴，压缩乘积 $n \cdot H_{\textrm{kv}} \cdot d_h$：

1. **更少的键值头（$H_{\textrm{kv}} < H$）：** 分组查询注意力 :cite:`Ainslie.Lee-Thorp.Jong.ea.2023` 与多查询注意力 :cite:`Shazeer.2019` 让每个键值头由 $G = H / H_{\textrm{kv}}$ 个查询头共享（:numref:`fig_gqa`）。
2. **更窄的逐词元表示（$2 H_{\textrm{kv}} d_h \to r$）：** 低秩键值投影与多头潜变量注意力（Multi-Head Latent Attention, MLA）:cite:`Liu.Feng.Xue.ea.2024` 把所有头的键和值压进一个低维潜向量（:numref:`subsec_kv-cache-low-rank`）。
3. **更短的缓存上下文（$n \to w + s$）：** 滑动窗口注意力（sliding-window attention）驱逐早于窗口 $w$ 的词元，同时保留 $s \ge 1$ 个开头的**注意力下沉**词元 :cite:`Xiao.Tian.Chen.ea.2024`，使 softmax 的分母保持稳定（:numref:`subsec_kv-cache-sinks`）。

![查询头，以及它们所读取的键值头。多头注意力给每个查询头各自的键值头；分组查询注意力让每一组查询头共享一个；多查询注意力让所有查询头共享单独的一个。缓存的大小随键值头的数目成比例变化。](../img/mdl-transformers-gqa.svg)
:label:`fig_gqa`

### 轴 1：分组查询注意力与检查点继续训练（Grouped-Query Attention and Checkpoint Uptraining）
:label:`subsec_kv-cache-gqa-quality`

我们的 `CausalAttention` 类（:numref:`sec_gpt`）已经接受 `num_kv_heads`：令 $H_{\textrm{kv}} = H / G$，就会缩小 $\mathbf{W}_{qkv}$，并使 $M_{\textrm{KV}}$ 缩小的倍数为 $G = H / H_{\textrm{kv}}$。此外，:citet:`Ainslie.Lee-Thorp.Jong.ea.2023` 表明，已有的多头注意力（multi-head attention, MHA）检查点（checkpoint）（$H_{\textrm{kv}} = H$）可以转换成分组查询注意力或多查询注意力模型，办法是对每组 $G$ 个键投影头和值投影头做**均值池化（mean-pooling）**（`pool_heads`），再用原训练（training）预算的一小部分（$\sim 5\text{--}10\%$）做**继续训练（uptraining）**。

我们分两次运行，把两件事放在一起比较：一是把 6 个块、字节级（byte-level）的 `GPT`（$H = 8$）在 $H_{\textrm{kv}} \in \{8, 2\}$ 下从头训练 1,000 步（并且 $H_{\textrm{kv}} = 2$ 只训练 50 步）；二是把训练好的 $H_{\textrm{kv}} = 8$ 检查点降到 $H_{\textrm{kv}} = 2$，降的办法有均值池化，也有保留每组的第一个头，并且既看零样本（zero-shot，0 步），也看继续训练 50 步和 100 步（$10\%$）之后：

```{.python .input #kv-cache-reduction-cache-size-and-validation-loss-1}
%%tab pytorch
def pool_heads(target, source, pool):
    """Load the weights of source into target, which has fewer key-value
    heads. Each key (and value) projection of target is the mean of those
    of a group of consecutive heads of source (pool='mean'), or the first
    of them (pool='first')."""
    src, tgt = source.blks[0].attention, target.blks[0].attention
    group = src.num_kv_heads // tgt.num_kv_heads
    state = source.state_dict()
    for name, W in state.items():
        if name.endswith('W_qkv.weight'):  # Rows: d queries, keys, values
            q, k, v = W.split([W.shape[1], src.kv_hiddens, src.kv_hiddens])
            k, v = (u.unflatten(0, (tgt.num_kv_heads, group, -1))
                    for u in (k, v))
            k, v = ((u.mean(1) if pool == 'mean' else u[:, 0]).flatten(0, 1)
                    for u in (k, v))
            state[name] = torch.cat([q, k, v])
    target.load_state_dict(state)
    return target.to(next(source.parameters()).device)
```

```{.python .input #kv-cache-reduction-cache-size-and-validation-loss-1}
%%tab jax
def pool_heads(target, source, pool):
    """Load the weights of source into target, which has fewer key-value
    heads. Each key (and value) projection of target is the mean of those
    of a group of consecutive heads of source (pool='mean'), or the first
    of them (pool='first')."""
    src, tgt = source.blks[0].attention, target.blks[0].attention
    group = src.num_kv_heads // tgt.num_kv_heads
    def convert(path, W):
        if 'W_qkv' not in jax.tree_util.keystr(path):
            return W
        d = W.shape[0]  # Kernel columns: d queries, keys, values
        q, k, v = jnp.split(W, [d, d + src.kv_hiddens], axis=1)
        k, v = (u.reshape(d, tgt.num_kv_heads, group, -1) for u in (k, v))
        k, v = ((u.mean(2) if pool == 'mean' else u[:, :, 0]).reshape(d, -1)
                for u in (k, v))
        return jnp.concatenate([q, k, v], axis=1)
    nnx.update(target, jax.tree_util.tree_map_with_path(
        convert, nnx.state(source, nnx.Param)))
    return target
```

现在我们在 `WikiText103` 上、于 $H_{\textrm{kv}} \in \{8, 2\}$ 训练这个 6 个块、字节级的 `GPT`，并在继续训练 $0$、$50$ 和 $100$ 步时，用 `'mean'` 和 `'first'` 两种头池化来评估 `pool_heads`：

```{.python .input #kv-cache-cache-against-quality}
%%tab pytorch, jax
data = d2l.WikiText103(batch_size=64, num_steps=128)

def trained(num_kv_heads, num_steps=1000):
    """A d2l.GPT trained from scratch with the recipe of the GPT section."""
    lm = gpt(len(data.vocab), num_kv_heads=num_kv_heads)
    optimizer = d2l.LMOptimizer(lm, lr=2e-3, num_steps=num_steps,
                                warmup=min(100, num_steps // 10))
    d2l.train_steps(lm, data, optimizer, num_steps)
    return lm

def val_loss(lm):
    return math.log(d2l.lm_perplexity(lm, data.val_dataloader()))

for run in (1, 2):
    mha = trained(8)
    print(f'run {run}, trained from scratch: H_kv=8 {val_loss(mha):.2f}, '
          f'H_kv=2 {val_loss(trained(2)):.2f}, '
          f'H_kv=2 for 50 steps only {val_loss(trained(2, 50)):.2f}')
    for pool in ('mean', 'first'):
        lm = pool_heads(gpt(len(data.vocab), num_kv_heads=2), mha, pool)
        losses = [val_loss(lm)]
        optimizer = d2l.LMOptimizer(lm, lr=3e-4, num_steps=10**9, warmup=0)
        for _ in range(2):  # Uptraining at a constant rate
            d2l.train_steps(lm, data, optimizer, 50)
            losses.append(val_loss(lm))
        print(f'  H_kv=8 converted by {pool:5s}: {losses[0]:.2f}, after 50 '
              f'steps {losses[1]:.2f}, after 100 steps {losses[2]:.2f}')
```

让 4 个查询头共享键和值（$H_{\textrm{kv}} = 2$，键值缓存缩小 $4\times$），从头训练时没有可测量的质量损失（1.34–1.35，对照 1.34 奈特/字节（nat/byte））。头池化从接近 2.8 奈特/字节起步，100 步继续训练把均值池化的模型带到大约 1.47，大约收回了 90% 的差距；而从头只训练 50 步只能到大约 2.7，并且继续训练之后，保留每组第一个头的做法仍然落后于均值池化。

### 轴 2：低秩键值投影（Low-Rank Key–Value Projections）
:label:`subsec_kv-cache-low-rank`

如果不去减少头数 $H_{\textrm{kv}}$，能不能把第 $i$ 层每个词元的 $2 d$ 维拼接键值向量 $[\mathbf{k}_t; \mathbf{v}_t] \in \mathbb{R}^{2d}$ 压进一个秩为 $r$ 的子空间（$r \ll 2d$）？我们直接在预训练（pretraining）的 **GPT-2 Small**（`124M`，其中 $d = 768$，且 $2d = 1536$）上检验这件事，文本是《时间机器》（The Time Machine）里 $T = 1024$ 个词元的一段：

```{.python .input #kv-cache-compressing-the-cache-further-1}
%%tab pytorch
gpt2, enc = d2l.load_gpt2().to(device), d2l.gpt2_tokenizer()
fname = d2l.download(d2l.DATA_URL + 'timemachine.txt', '../data',
                     '090b5e7e70c295757f55df93cb0a180b9691891a')
tokens = torch.tensor(enc.encode(open(fname).read()), device=device)
x, calib = tokens[None, :1024], tokens[None, 1024:2048]
print(f'{len(tokens)} tokens of The Time Machine')
```

```{.python .input #kv-cache-compressing-the-cache-further-1}
%%tab jax
gpt2, enc = d2l.load_gpt2(), d2l.gpt2_tokenizer()
fname = d2l.download(d2l.DATA_URL + 'timemachine.txt', '../data',
                     '090b5e7e70c295757f55df93cb0a180b9691891a')
tokens = jnp.asarray(enc.encode(open(fname).read()))
x, calib = tokens[None, :1024], tokens[None, 1024:2048]
print(f'{len(tokens)} tokens of The Time Machine')
```

为了不改写 `GPT`，又能拦截并变换每一层内部的键和值，我们定义 `forward_blocks(model, X, attn_fn)`，它把第 $i$ 个块的注意力交给回调 `attn_fn(q, k, v, i)`；我们验证标准因果注意力与 `gpt2(x)` 的差别在 $10^{-5}$ 以内，同时在位置 $512 \dots 1023$ 上建立基线（baseline）`tail_loss`：

```{.python .input #kv-cache-compressing-the-cache-further-2}
%%tab pytorch
def forward_blocks(model, X, attn_fn):
    """The forward pass of a d2l.GPT with attention computed by
    attn_fn(q, k, v, i) in block i, on inputs of shape (batch, heads,
    length, head width)."""
    assert all(blk.pre_norm for blk in model.blks), 'pre-norm blocks only'
    H = model.token_emb(X)
    if model.pos == 'learned':
        H = H + model.pos_emb(torch.arange(X.shape[1], device=X.device))
    for i, blk in enumerate(model.blks):
        attn = blk.attention
        Y = attn_fn(*attn.qkv(blk.norm1(H)), i)
        H = H + attn.W_o(Y.transpose(1, 2).flatten(2))
        H = H + blk.ffn(blk.norm2(H))
    return F.linear(model.norm(H), model.token_emb.weight)

def tail_loss(logits, X):
    """Mean loss of the next-token predictions from position 512 on."""
    return F.cross_entropy(logits[0, 512:-1], X[0, 513:])

causal = lambda q, k, v, i: F.scaled_dot_product_attention(
    q, k, v, is_causal=True)
with torch.inference_mode():
    logits = forward_blocks(gpt2, x, causal)
    print(f'helper vs model: max deviation '
          f'{(logits - gpt2(x)).abs().max():.1e}')
    full = tail_loss(logits, x)
print(f'full attention: loss {full:.2f}, perplexity {full.exp():.0f}')
```

```{.python .input #kv-cache-compressing-the-cache-further-2}
%%tab jax
def forward_blocks(model, X, attn_fn):
    """The forward pass of a d2l.GPT with attention computed by
    attn_fn(q, k, v, i) in block i, on inputs of shape (batch, heads,
    length, head width)."""
    assert all(blk.pre_norm for blk in model.blks), 'pre-norm blocks only'
    H = model.token_emb(X)
    if model.pos == 'learned':
        H = H + model.pos_emb(jnp.arange(X.shape[1]))
    for i, blk in enumerate(model.blks):
        attn = blk.attention
        Y = attn_fn(*attn.qkv(blk.norm1(H)), i)
        H = H + attn.W_o(Y.swapaxes(1, 2).reshape(*X.shape, -1))
        H = H + blk.ffn(blk.norm2(H))
    return model.token_emb.attend(model.norm(H))

def tail_loss(logits, X):
    """Mean loss of the next-token predictions from position 512 on."""
    return optax.softmax_cross_entropy_with_integer_labels(
        logits[0, 512:-1], X[0, 513:]).mean()

def causal(q, k, v, i):
    """Fused causal attention; the kernel wants (batch, length, ...)."""
    return jax.nn.dot_product_attention(
        *(u.swapaxes(1, 2) for u in (q, k, v)), is_causal=True).swapaxes(1, 2)

logits = forward_blocks(gpt2, x, causal)
print(f'helper vs model: max deviation '
      f'{jnp.abs(logits - gpt2(x)).max():.1e}')
full = tail_loss(logits, x)
print(f'full attention: loss {full:.2f}, perplexity {jnp.exp(full):.0f}')
```

用这本书接下来的 1,024 个词元（`calib`），为每一层拼接起来的键值行拟合一个经验的主成分分析（principal component analysis, PCA）/奇异值分解（singular value decomposition, SVD）基 $\mathbf{U}_i \in \mathbb{R}^{2d \times r}$（`fit_bases`），再把被评估段落 `x` 的键和值投影到最大的 $r \in \{512, 256, 128\}$ 个方向上（`projected`），就可以衡量：即使不重新训练，GPT-2 的键值缓存有多可压缩：

```{.python .input #kv-cache-low-rank-keys-and-values}
%%tab pytorch
def kv_rows(k, v):
    """Keys and values of all heads of each token as one row: (T, 2d)."""
    return torch.cat([u[0].transpose(0, 1).flatten(1) for u in (k, v)], 1)

def fit_bases(model, X):
    """Right singular vectors of the key-value rows of X in every block."""
    bases = []
    def fit(q, k, v, i):
        bases.append(torch.linalg.svd(kv_rows(k, v), full_matrices=False)[2])
        return causal(q, k, v, i)
    forward_blocks(model, X, fit)
    return bases

def projected(bases, r):
    """Attention with keys and values projected onto the top r bases."""
    def attn_fn(q, k, v, i):
        P = bases[i][:r]  # (r, 2d), orthonormal rows
        KV = kv_rows(k, v) @ P.T @ P
        k, v = (u.unflatten(1, (k.shape[1], -1)).transpose(0, 1)[None]
                for u in KV.chunk(2, 1))
        return causal(q, k, v, i)
    return attn_fn

with torch.inference_mode():
    bases = fit_bases(gpt2, calib)
    for r in (512, 256, 128):
        loss = tail_loss(forward_blocks(gpt2, x, projected(bases, r)), x)
        print(f'rank {r} of 768: loss {loss:.2f}, '
              f'perplexity {loss.exp():.0f}')
```

```{.python .input #kv-cache-low-rank-keys-and-values}
%%tab jax
def kv_rows(k, v):
    """Keys and values of all heads of each token as one row: (T, 2d)."""
    return jnp.concatenate(
        [u[0].swapaxes(0, 1).reshape(u.shape[2], -1) for u in (k, v)], 1)

def fit_bases(model, X):
    """Right singular vectors of the key-value rows of X in every block."""
    bases = []
    def fit(q, k, v, i):
        bases.append(jnp.linalg.svd(kv_rows(k, v), full_matrices=False)[2])
        return causal(q, k, v, i)
    forward_blocks(model, X, fit)
    return bases

def projected(bases, r):
    """Attention with keys and values projected onto the top r bases."""
    def attn_fn(q, k, v, i):
        P = bases[i][:r]  # (r, 2d), orthonormal rows
        KV = kv_rows(k, v) @ P.T @ P
        k, v = (u.reshape(u.shape[0], k.shape[1], -1).swapaxes(0, 1)[None]
                for u in jnp.split(KV, 2, axis=1))
        return causal(q, k, v, i)
    return attn_fn

bases = fit_bases(gpt2, calib)
for r in (512, 256, 128):
    loss = tail_loss(forward_blocks(gpt2, x, projected(bases, r)), x)
    print(f'rank {r} of 768: loss {loss:.2f}, '
          f'perplexity {jnp.exp(loss):.0f}')
```

每个块只用一个矩阵和一个偏置（bias），从单独一个 $d$ 维输入算出它的 $2d$ 个键和值，因此它们落在只有 $d = 768$ 维的仿射子空间里，输出里的「of 768」就是这个意思。即便只是事后的线性投影，也能把 GPT-2 的键值向量压缩 $6\times$（从 $2d = 1536$ 中取 $r = 256$），而没有可测量的变差（3.61 对照 3.58 奈特）；$r = 128$ 的代价则超过半个奈特。若像 DeepSeek-V2/V3 的**多头潜变量注意力**那样，把这个低秩瓶颈端到端地训练 :cite:`Liu.Feng.Xue.ea.2024`，一个 512 维的潜向量就取代所有头的键和值，压缩达到 $>16\times$。

### 轴 3：滑动窗口与注意力下沉（Sliding Windows and Attention Sinks）
:label:`subsec_kv-cache-sinks`

第三条轴把缓存中存放的序列长度 $n$ 限制为最近 $w$ 个词元的滚动窗口（:numref:`sec_windowed-linear-attention`）。可是，若把纯滑动窗口（$w = 256$）用到预训练 GPT-2 的一段 1,024 个词元上，尾部词元（$t \ge 512$）的交叉熵（cross-entropy）会从 $\sim 3.6$ 奈特跳到 $8$ 奈特以上。

为了看出原因，`sink_mass` 测量位置 $t \ge 64$ 的查询在 GPT-2 的 12 层中、分配给**词元 0**（序列最开头的那个词元）的平均注意力概率：

```{.python .input #kv-cache-a-window-needs-a-sink-1}
%%tab pytorch
def sink_mass(model, X):
    """Mean attention weight on token 0 of the queries from position 64
    on, one entry per block."""
    masses = []
    def watch(q, k, v, i):  # Explicit causal attention
        scores = q @ k.transpose(-1, -2) / math.sqrt(q.shape[-1])
        alpha = d2l.masked_softmax(scores, d2l.causal_mask(
            q.shape[2], device=q.device))
        masses.append(alpha[..., 64:, 0].mean())
        return alpha @ v
    forward_blocks(model, X, watch)
    return masses

with torch.inference_mode():
    masses = sink_mass(gpt2, x)
print('mean attention weight on token 0 (uniform would be about 0.003)')
print('block ' + ''.join(f'{i:6d}' for i in range(len(masses))))
print('weight' + ''.join(f'{m:6.2f}' for m in torch.stack(masses).tolist()))
```

```{.python .input #kv-cache-a-window-needs-a-sink-1}
%%tab jax
def sink_mass(model, X):
    """Mean attention weight on token 0 of the queries from position 64
    on, one entry per block."""
    masses = []
    def watch(q, k, v, i):  # Explicit causal attention
        scores = q @ k.swapaxes(-1, -2) / math.sqrt(q.shape[-1])
        alpha = d2l.masked_softmax(scores, d2l.causal_mask(q.shape[2]))
        masses.append(alpha[..., 64:, 0].mean())
        return alpha @ v
    forward_blocks(model, X, watch)
    return masses

masses = sink_mass(gpt2, x)
print('mean attention weight on token 0 (uniform would be about 0.003)')
print('block ' + ''.join(f'{i:6d}' for i in range(len(masses))))
print('weight' + ''.join(f'{m:6.2f}' for m in jax.device_get(masses)))
```

在 GPT-2 的中层和上层，查询把**全部注意力权重（attention weight）的 30% 到将近 60% 放在词元 0 上**，不管位置 0 上到底是什么词。因为 softmax 的概率必须和为 $1$，当没有局部词元能够匹配时，注意力头就把最早的那些词元——对*每一个*因果查询都可见的唯一位置——当作默认的**注意力下沉** :cite:`Xiao.Tian.Chen.ea.2024`。一旦纯滑动窗口滑过位置 0（$t \ge w$），把词元 0 从 softmax 的分母里拿掉，就会迫使那 $30\text{--}60\%$ 的概率质量落到窗口内其余的词元上，并扰乱残差流（residual stream）。

只把 $s \in \{1, 4\}$ 个开头的注意力下沉词元固定在缓存最前面，并与最近的 $w = 256$ 个词元放在一起（缓存中一共 $w + s$ 个词元），就能把 GPT-2 的验证损失（loss）几乎完全恢复到全上下文基线：

```{.python .input #kv-cache-a-window-needs-a-sink-2}
%%tab pytorch
j = torch.arange(x.shape[1], device=device)
allowed = d2l.causal_mask(x.shape[1], device=device)
w = 256  # The window: each query sees itself and the 255 tokens before it
window = allowed & (j[:, None] - j[None, :] < w)
with torch.inference_mode():
    for nsink in (0, 1, 4):
        mask = window | (allowed & (j[None, :] < nsink))
        loss = tail_loss(forward_blocks(
            gpt2, x, lambda q, k, v, i: F.scaled_dot_product_attention(
                q, k, v, attn_mask=mask)), x)
        print(f'window {w} + {nsink} sink tokens: loss {loss:.2f}, '
              f'perplexity {loss.exp():.0f}')
print(f'full attention:            loss {full:.2f}, '
      f'perplexity {full.exp():.0f}')
```

```{.python .input #kv-cache-a-window-needs-a-sink-2}
%%tab jax
j = jnp.arange(x.shape[1])
allowed = d2l.causal_mask(x.shape[1])
w = 256  # The window: each query sees itself and the 255 tokens before it
window = allowed & (j[:, None] - j[None, :] < w)
for nsink in (0, 1, 4):
    mask = window | (allowed & (j[None, :] < nsink))
    loss = tail_loss(forward_blocks(
        gpt2, x, lambda q, k, v, i: jax.nn.dot_product_attention(
            *(u.swapaxes(1, 2) for u in (q, k, v)),
            mask=mask).swapaxes(1, 2)), x)
    print(f'window {w} + {nsink} sink tokens: loss {loss:.2f}, '
          f'perplexity {jnp.exp(loss):.0f}')
print(f'full attention:            loss {full:.2f}, '
      f'perplexity {jnp.exp(full):.0f}')
```

## 缓存缩减方法的比较（Comparison of Cache-Reduction Methods）

:按 $M_{\textrm{KV}} = 2 b B L n H_{\textrm{kv}} d_h$ 的三个因子，对键值缓存缩减机制的小结。
:label:`tab_kv-cache-reduction`

| 方法 | 被缩减的因子 | 每条序列存储的数值个数 | 是否需要训练？ |
|:--|:--|:--|:--|
| **共享键值头（分组查询注意力、多查询注意力）** :cite:`Shazeer.2019,Ainslie.Lee-Thorp.Jong.ea.2023` | 头数 $H_{\textrm{kv}} < H$ | $2 L n H_{\textrm{kv}} d_h$ | 需要：从头训练，或继续训练（$\sim 5\text{--}10\%$） |
| **低秩潜变量（多头潜变量注意力）** :cite:`Liu.Feng.Xue.ea.2024` | 宽度 $2 H_{\textrm{kv}} d_h \to r$ | $\approx L n r$（外加一个很小的旋转键） | 多头潜变量注意力需要训练；事后的奇异值分解基可以做到 $\sim 6\times$ |
| **带注意力下沉的滑动窗口** :cite:`Xiao.Tian.Chen.ea.2024` | 长度 $n \to w + s$ | $2 L (w + s) H_{\textrm{kv}} d_h$ | 当 $s \ge 1$ 时，可在预训练模型上零样本使用 |

## 小结

**键值缓存**保存过去词元在旋转位置编码之后的键和值，因此每个解码步骤只投影单独一个新词元（`n = 1`），把 $T$ 个生成词元上的投影工作从 $O(T^2)$ 次词元计算降到 $O(T)$（注意力得分从 $O(T^3)$ 降到 $O(T^2)$），同时得到完全相同的 logit。在硬件屋顶线上（:numref:`fig_kv-cache-roofline`），服务（serving）分成计算受限的**预填充**（以高算术强度并行处理 $n = T_p$ 个提示词元）和显存带宽受限的**解码**（每步 $n = 1$ 个词元，算术强度很低）。**批量解码**把权重读取摊销（amortize）到 $B$ 条并发序列上（:eqref:`eq_kv-cache-batch-throughput`），吞吐随 $B$ 线性增长，直到键值缓存的访存量占主导，吞吐在 $\mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$ 处饱和。要想同时提高容量和大批量下的吞吐，现代架构就沿三条正交的轴压缩 $M_{\textrm{KV}} = 2 b L n H_{\textrm{kv}} d_h$（:eqref:`eq_kv-cache-bytes`，:numref:`tab_kv-cache-reduction`）：头数（**分组查询注意力/多查询注意力**）、通道宽度（**低秩键值/多头潜变量注意力**）和序列长度（**带注意力下沉的滑动窗口**）。

## 练习

1. **70B 模型的缓存显存与批量上限。** Llama 3.1 70B 有 $L = 80$ 层、隐藏大小 $d = 8192$、$H = 64$ 个查询头（$d_h = 128$），以及 $H_{\textrm{kv}} = 8$ 个键值头，以 BF16 存储（$b = 2$ 字节）。
   1. 用 :eqref:`eq_kv-cache-bytes` 计算单条序列在完整上下文长度 $n = 131{,}072$（$128\textrm{K}$）上的键值缓存大小 $M_{\textrm{KV}}(n, 1)$，并与标准多头注意力（$H_{\textrm{kv}} = 64$）下缓存的开销相比较。
   2. 在一个 8 卡 GPU 节点上，总高带宽显存为 $8 \times 80 = 640\textrm{ GB}$（其中 $140\textrm{ GB}$ 存放 BF16 模型权重），剩余的 $500\textrm{ GB}$ 最多能放下批量大小为 $B$ 的多少条 $128\textrm{K}$ 词元序列？请分别给出分组查询注意力（$H_{\textrm{kv}} = 8$）和多头注意力（$H_{\textrm{kv}} = 64$）下的结果。
   :exlabel:`ex_kv-cache-70b`

2. **批量解码吞吐与键值带宽上限。** 在聚合高带宽显存带宽为 $\mathcal{B}_{\textrm{HBM}} = 24\textrm{ TB/s}$、$M_{\textrm{weights}} = 140\textrm{ GB}$ 的系统上，以上下文长度 $n = 32{,}768$ 服务 :exref:`ex_kv-cache-70b` 中的 70B 模型。
   1. 对分组查询注意力（$H_{\textrm{kv}} = 8$）和多头注意力（$H_{\textrm{kv}} = 64$），在批量大小 $B \in \{1, 8, 32, 128, 512\}$ 处计算带宽上界 :eqref:`eq_kv-cache-batch-throughput`。
   2. 每种配置在哪个批量大小 $B_{1/2}$ 处，达到其渐近上限 $\lim_{B \to \infty} \textrm{Throughput}(B, n) = \mathcal{B}_{\textrm{HBM}} / M_{\textrm{KV}}(n, 1)$ 的一半？
   :exlabel:`ex_kv-cache-70b-batch`

3. **跨 $K$ 条补全（completion）的前缀共享。** 设一个批量里的 $K = 16$ 条序列共享一段 $n_{\textrm{shared}} = 4096$ 个词元的公共系统提示（system prompt），并且每条已经各自生成了 $n_{\textrm{unique}} = 256$ 个互不相同的词元。当共享前缀的键值缓存每一步对全部 $K$ 条序列只存储并读取**一次**时，改写 :eqref:`eq_kv-cache-batch-throughput` 的分母，并计算该 70B 分组查询注意力模型在 $K = 16$ 时由此得到的吞吐加速比。
   :exlabel:`ex_kv-cache-shared-reads`

4. **INT8 / FP8 键值缓存量化（quantization）。** 在 `forward_blocks` 里，用按词元对称的 8 位整数量化存放 GPT-2 的缓存键和值：对每个词元向量 $\mathbf{u} \in \mathbb{R}^d$，计算尺度 $s = \max_j |u_j| / 127$，量化为 $\tilde{\mathbf{u}} = s \cdot \textrm{round}(\mathbf{u} / s)$，并在注意力中使用 $\tilde{\mathbf{u}}$。测量把键和值量化到 8 位（比我们的 FP32 缓存小 $4\times$，比 BF16 小 $2\times$）与量化到 4 位（`max / 7`，$8\times$ / $4\times$）时，`x` 上 `tail_loss` 的变化。
   :exlabel:`ex_kv-cache-quantization`

5. **注意力下沉与虚拟下沉 logit（$\textrm{softmax}_1$）。** :citet:`Xiao.Tian.Chen.ea.2024` 和 gpt-oss（:numref:`tab_modern-recipe`）指出，注意力头之所以需要注意力下沉，是因为标准 softmax 迫使注意力权重之和为 $1$。
   1. 把 `forward_blocks` 中的 softmax 换成 $\textrm{softmax}_1(\mathbf{s})_j = \frac{e^{s_j}}{e^{b} + \sum_{m} e^{s_m}}$（在分母里加上一个不属于任何词元的下沉 logit $b = 5.0$，而不添加任何值向量）。
   2. 在 GPT-2 上取 $b = 5.0$，评估纯滑动窗口（$w = 256, s = 0$ 个保留的下沉词元）。这个虚拟的分母 logit 消除了多少 $s = 0$ 时的损失尖峰？
   :exlabel:`ex_kv-cache-sink-logit`

6. **把低秩键值重建吸收进 $\mathbf{W}_q$ 和 $\mathbf{W}_o$。** 设第 $\ell$ 层把每个词元 $j$ 压缩成单个潜向量 $\mathbf{c}_j \in \mathbb{R}^r$（$r \ll d_h H$），头 $m$ 的键和值由此重建：$\mathbf{k}_{j,m} = \mathbf{c}_j \mathbf{B}_{k,m}$，以及 $\mathbf{v}_{j,m} = \mathbf{c}_j \mathbf{B}_{v,m}$（$\mathbf{B}_{k,m}, \mathbf{B}_{v,m} \in \mathbb{R}^{r \times d_h}$）。
   1. 证明 $\mathbf{q}_{t,m}\mathbf{k}_{j,m}^\top = (\mathbf{x}_t \mathbf{W}_{q,m} \mathbf{B}_{k,m}^\top)\mathbf{c}_j^\top$，并且 $\bigl(\sum_j \alpha_{t,j}^{(m)} \mathbf{v}_{j,m}\bigr)\mathbf{W}_{o,m} = \bigl(\sum_j \alpha_{t,j}^{(m)} \mathbf{c}_j\bigr)(\mathbf{B}_{v,m}\mathbf{W}_{o,m})$。
   2. 解释为什么在解码时把 $\mathbf{B}_{k,m}^\top$ 吸收进 $\mathbf{W}_{q,m}$、把 $\mathbf{B}_{v,m}$ 吸收进 $\mathbf{W}_{o,m}$，就可以始终不在高带宽显存中物化（materialize）完整的键 $\mathbf{k}_{j,m}$ 或值 $\mathbf{v}_{j,m}$；并解释为什么 DeepSeek-V2/V3 把旋转位置编码用在单独一条较窄的解耦键 $\mathbf{k}_j^{\textrm{RoPE}}$ 上，而不是去旋转 $\mathbf{c}_j \mathbf{B}_{k,m}$。
   :exlabel:`ex_kv-cache-absorbed`

7. **实现固定大小的流式环形缓冲（ring buffer）缓存。** 为 `init_cache` 和 `forward_cached` 写一个 `StreamingCache` 变体，每一层只预分配 $s + w$ 个词元槽位（把前 $s = 4$ 个注意力下沉位置留在槽位 $0 \dots s-1$，并在 $t \ge s$ 时于环形缓冲中覆写槽位 $s + ((t - s) \bmod w)$），并验证它用常数级的 $O(s + w)$ 缓存显存生成 2,048 个词元。`gpt2` 只有 1,024 个学习到的位置，因此要么使用带旋转位置的模型（`pos='rope'`），其位置下标可以无限增长，要么像 :citet:`Xiao.Tian.Chen.ea.2024` 那样，把 `gpt2` 的每个词元指定为其缓存槽位所对应的位置。
   :exlabel:`ex_kv-cache-streaming`

[讨论](https://d2l.discourse.group/t/36776)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §11.3]{.kicker}

键值缓存、硬件屋顶线与缓存缩减<br>**键值缓存 · 预填充与解码 · 算术强度 · 批量吞吐 · 分组查询注意力与继续训练 · 低秩多头潜变量注意力 · 注意力下沉**
:::
:::

::: {.slide title="朴素生成做了 250× 的冗余工作"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **朴素的 `GPT.generate`（$O(T^2)$ 工作量）：** 每生成一个词元，都把整个前缀 $3{,}584, 3{,}585, \dots, 3{,}839$ 重跑一遍（$950{,}144$ 次词元计算）。
- **为何重算过去是冗余的：** 在因果掩码下，位置 $s < t$ 的 $(\mathbf{k}_s, \mathbf{v}_s)$ 在词元 $t$ 到来时不再改变。
- **带缓存的生成（$O(T)$ 工作量）：** 提示处理一次，每个新词元也只处理一次（$3{,}840$ 次计算——**工作量少 $250\times$**）。
:::

::: {.col .fig .big}
@fig:ch11-tf-kv-recompute-vs-cache
:::
:::
:::

::: {.slide title="因果性冻结了过去的键和值"}
[缓存原理]{.kicker}

::: {.cols .vc}
::: {.col}
- **每个块要缓存什么：** 查询 $\mathbf{q}_s$（$s < t$）只在发出词元 $s+1$ 时用到，此后不再需要。未来步骤读到的，只有旋转位置编码之后的键 $\mathbf{K}_{1:t}$ 和值 $\mathbf{V}_{1:t}$。
- **阶段 1——预填充（$n = T_p$ 个词元）：** 用一次并行的前向传播处理整个提示（`offset = 0`），填入缓存的槽位 $0, \dots, T_p - 1$。
- **阶段 2——解码（每步 $n = 1$ 个词元）：** 只把最新的词元 $x_t$ 投影成 $(\mathbf{q}_t, \mathbf{k}_t, \mathbf{v}_t)$，写入槽位 $t$，并让 $\mathbf{q}_t$ 对已缓存的 $(\mathbf{K}_{0:t}, \mathbf{V}_{0:t})$ 做注意力。
:::

::: {.col .fig}
@fig:mdl-transformers-kv-cache
:::
:::
:::

::: {.slide title="预分配的静态缓冲区与位置偏移"}
[缓冲区结构]{.kicker}

::: {.cols .vc}
::: {.col}
- **固定形状的缓冲区分配（`init_cache`）：** 生成开始前，为每个块预分配形状为 $(B, H_{\text{kv}}, T_{\max}, d_h)$ 的全零张量 `ks[i], vs[i]`。
- **位置偏移 `t` 与布尔掩码：** 在偏移 $t$ 处旋转查询和键，并掩去尚未写入的槽位 $> t$（`arange(T_max) <= pos[:, None]`），使张量形状保持静态，从而编译器把解码步骤**只编译一次**。
:::

::: {.col .fig .big}
@fig:ch11-tf-kv-static-ring-buffer
:::
:::
:::

::: {.slide title="带缓存的一步：写入一个槽位，读出前缀" only="pytorch"}
[实现]{.kicker}

在 `forward_cached` 内部，每个前置归一化（pre-norm）块只投影新词元 `X`，把 `k, v` 就地写入 `pos = t + arange(T)`，并对整个缓冲区做注意力：

```{.python #kv-cache-exercises-1}
H = model.token_emb(X)                                # New tokens at pos = t, t+1, ...
for i, blk in enumerate(model.blks):
    q, k, v = blk.attention.qkv(blk.norm1(H), t, tables)  # RoPE rotated at offset t
    ks[i][:, :, pos], vs[i][:, :, pos] = k, v             # In-place cache update
    q = q.unflatten(1, (attn.num_kv_heads, -1))           # Group query heads per KV head
    S = q @ ks[i][:, :, None].transpose(-1, -2) / math.sqrt(q.shape[-1])
    Y = d2l.masked_softmax(S, mask) @ vs[i][:, :, None]
    H = H + attn.W_o(Y.flatten(1, 2).transpose(1, 2).flatten(2))
    H = H + blk.ffn(blk.norm2(H))
```

::: {.d2l-note}
用 `torch._dynamo.mark_static_address(u)` 标记缓存张量之后，`torch.compile` 在 `triton.cudagraphs=True` 下可以重放整个解码步骤，Python 调度开销接近于零。
:::
:::

::: {.slide title="带缓存的一步：写入一个槽位，读出前缀" only="jax"}
[实现]{.kicker}

在 `forward_cached` 内部，每个前置归一化块只投影新词元 `X`，更新 `ks[i], vs[i]` 的切片 `(0, t, 0, 0)`，并对整个缓冲区做注意力：

```{.python #kv-cache-exercises-2}
H = model.token_emb(X)                                # New tokens at pos = t, t+1, ...
for i, blk in enumerate(model.blks):
    q, k, v = (u.swapaxes(1, 2) for u in blk.attention.qkv(blk.norm1(H), t, tables))
    ks[i] = jax.lax.dynamic_update_slice(ks[i], k, (0, t, 0, 0))
    vs[i] = jax.lax.dynamic_update_slice(vs[i], v, (0, t, 0, 0))
    Y = jax.nn.dot_product_attention(q, ks[i], vs[i], mask=mask)
    H = H + blk.attention.W_o(Y.reshape(B, T, -1))
    H = H + blk.ffn(blk.norm2(H))
```

::: {.d2l-note}
把 `donate_argnames=('ks', 'vs')` 传给包住 `jax.lax.fori_loop` 的 `@jax.jit`，XLA 就可以就地改写被捐出的键值缓存缓冲区，而不必再分配副本。
:::
:::

::: {.slide title="验证 logit 完全一致"}
[正确性验证]{.kicker}

键值缓存**不是近似**：先预填充 $16$ 个词元，再逐个走过 $32$ 个，得到的 **logit 与一次无缓存地处理全部 $48$ 个相同**（只差舍入，$\sim 10^{-6}$），旋转位置和学习到的位置都是如此：

@kv-cache-same-logits-measured-1
:::

::: {.slide title="实测加速：4,000 个词元处超过 20×"}
[墙钟基准]{.kicker}

::: {.cols .vc}
::: {.col}
- **朴素步骤的时间随上下文 $n$ 线性增长：** 在 124M 参数的模型上重算整个前缀，到 $n = 4{,}032$ 时达到 $33\text{--}53\text{ ms/token}$，于是 256 个词元的续写要超过 $8\text{ seconds}$。
- **缓存步骤的时间保持平坦（$\sim 1\text{ ms/token}$）：** 投影单个词元，在整个 $4{,}096$ 个词元的范围内只要 $0.8\text{--}1.3\text{ ms}$。

@!kv-cache-same-logits-measured-3
:::

::: {.col .fig}
@!kv-cache-checking-the-cache-1
:::
:::
:::

::: {.slide title="键值缓存的显存占用公式"}
[显存记账]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 $L$ 个块、批量大小 $B$、长度 $n$、$H_{\text{kv}}$ 个宽度为 $d_h$ 的头上，以每个元素 $b$ 字节同时存储 $\mathbf{K}$ 与 $\mathbf{V}$，需要：
  $$M_{\mathrm{KV}}(n, B) = 2 \, b \, B \, L \, n \, H_{\mathrm{kv}} \, d_h \;\;\text{bytes}$$
- 在 GPT-2 Small（FP32，每词元 $72\text{ KiB/token}$）中，$n = 4{,}096$ 在 $B = 1$ 时占 $288\text{ MiB}$，**在 $B = 16$ 时占 $4.5\text{ GiB}$**（是权重的 $10\times$）。

@kv-cache-the-memory-bill
:::

::: {.col .fig}
@fig:ch11-tf-kv-footprint-formula
:::
:::
:::

::: {.slide title="为何单词元解码受显存带宽限制"}
[带宽下限]{.kicker}

::: {.cols .vc}
::: {.col}
- **计算与显存搬运：** 在 GPT-2 Small（$B = 1$）上，$2N \approx 2.5 \times 10^8\text{ FLOPs}$ 按 $83\text{ TFLOP/s}$ 只需 $0.003\text{ ms}$，但从 $1\text{ TB/s}$ 的高带宽显存搬走 $498\text{ MB}$ 的 FP32 权重，构成硬性的 **$0.50\text{ ms/token}$** 搬运下限。
- **实测延迟（$0.8\text{--}1.3\text{ ms/token}$）：** 大约落在权重流式搬运下限的 $1.6\text{--}2.6\times$ 以内（把长上下文的缓存字节算进去之后还会更近）。
:::

::: {.col .fig .big}
@fig:ch11-tf-kv-bandwidth-floor
:::
:::
:::

::: {.slide title="硬件屋顶线上的预填充与解码"}
[屋顶线模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **算术强度（$I = \text{FLOPs} / \text{Bytes}$）：** 峰值算力（$83\text{ TFLOP/s}$）与高带宽显存带宽（$1\text{ TB/s}$）之比，定出硬件**脊点** $I^* \approx 82\text{ FLOPs/byte}$。
- **解码（$n = 1, B = 1$）：** 做 $2N$ 次浮点运算，同时读取 $4N + M_{\text{KV}}$ 字节（上下文 $2{,}048$ 处 $I \approx 0.38\text{ FLOPs/byte}$）——比脊点低 $200\times$（**带宽受限**）。
- **预填充（$n = 2{,}048$ 并行）：** 每次读到的权重在 $2{,}048$ 个词元上复用（$I \approx 780\text{ FLOPs/byte}$）——远高于脊点（**计算受限**）。
:::

::: {.col .fig}
@fig:mdl-transformers-roofline
:::
:::
:::

::: {.slide title="测量预填充与解码的吞吐"}
[屋顶线验证]{.kicker}

::: {.cols .vc}
::: {.col}
- 把 2,048 个词元的预填充，与上下文 $2{,}048$ 处的单词元解码步骤放在一起做基准测试，证实两种服务区间之间有 $100\times$ 的差距：
- **首词元时间（time to first token, TTFT）**由计算受限的预填充决定，而**词元间延迟（inter-token latency, ITL）**由显存带宽受限的解码决定。

@kv-cache-prefill-and-decode-1
:::

::: {.col .fig}
@fig:ch11-tf-kv-ttft-vs-itl
:::
:::
:::

::: {.slide title="批量解码与键值带宽上限"}
[摊销权重读取]{.kicker}

同时解码 $B$ 条序列时，每一步为全部 $B$ 个词元只把模型权重 $M_{\text{weights}}$ 读取**一次**，但仍必须读取 $B$ 份不同的键值缓存（$B \cdot M_{\text{KV}}(n, 1)$ 字节）：

$$\mathrm{Throughput}(B, n) \le \frac{B \, \mathcal{B}_{\mathrm{HBM}}}{M_{\mathrm{weights}} + B \, M_{\mathrm{KV}}(n, 1)} \;\xrightarrow{\;B \to \infty\;}\; \frac{\mathcal{B}_{\mathrm{HBM}}}{M_{\mathrm{KV}}(n, 1)}$$

- **小批量区间（$B \, M_{\text{KV}} \ll M_{\text{weights}}$）：** 权重读取主导高带宽显存的访存量，因此总吞吐几乎随 $B$ 线性增长（「免费批量」）。
- **半饱和批量大小（$B_{1/2} = M_{\text{weights}} / M_{\text{KV}}(n, 1)$）：** 键值缓存的总字节数等于模型权重字节数时的批量大小（$n = 128$ 时 $B_{1/2} \approx 53$，但 $n = 1{,}024$ 时 $B_{1/2} \approx 6.6$）。
:::

::: {.slide title="实测解码吞吐与批量大小"}
[摊销权重读取]{.kicker}

@!kv-cache-batched-decoding
:::

::: {.slide title="缩小键值缓存的三条正交轴"}
[缓存压缩概览]{.kicker}

::: {.cols .vc}
::: {.col}
- 因为显存容量和大批量吞吐上限 $\mathcal{B}_{\text{HBM}} / M_{\text{KV}}(n, 1)$ 都与 $M_{\text{KV}}(n, 1) = 2 b L n H_{\text{kv}} d_h$ 成反比，现代大语言模型（large language model, LLM）把三个因子全部压缩：
  1. **头数（$H_{\text{kv}}$）：** 分组查询注意力与多查询注意力（$4\text{--}8\times$）。
  2. **特征（feature）宽度（$2 H_{\text{kv}} d_h$）：** 低秩奇异值分解 / 多头潜变量注意力（$6\text{--}16\times$）。
  3. **序列长度（$n$）：** 滑动窗口 $w$ 加上 $s$ 个注意力下沉。
:::

::: {.col .fig .big}
@fig:ch11-tf-kv-three-axes
:::
:::
:::

::: {.slide title="轴 1：分组查询注意力与多查询注意力"}
[共享键值头]{.kicker}

::: {.cols .vc}
::: {.col}
- **多头注意力（$H_{\text{kv}} = H$）：** 每个查询头都有自己专用的键头和值头。
- **多查询注意力（$H_{\text{kv}} = 1$，Shazeer 2019）：** 全部 $H$ 个查询头共享单独一个键头和值头，缓存缩小 $H\times$。
- **分组查询注意力（$1 < H_{\text{kv}} < H$，Ainslie 等人 2023）：** 把 $H$ 个查询头分成 $H_{\text{kv}}$ 组，每组大小为 $G = H / H_{\text{kv}}$，缓存缩小 $G\times$，同时质量与多头注意力相当（用于 Llama 3 和 Qwen3）。
:::

::: {.col .fig}
@fig:mdl-transformers-gqa
:::
:::
:::

::: {.slide title="用继续训练把多头注意力检查点转成分组查询注意力"}
[检查点继续训练]{.kicker}

能否把一个已经训练好的多头检查点（$H_{\text{kv}} = H$）转换成一个分组查询注意力模型（$H_{\text{kv}} = H/G$），而不必从头重新训练？

$$\mathbf{W}_k^{(\mathcal{G})} = \frac{1}{G}\sum_{h \in \mathcal{G}} \mathbf{W}_k^{(h)}, \qquad \mathbf{W}_v^{(\mathcal{G})} = \frac{1}{G}\sum_{h \in \mathcal{G}} \mathbf{W}_v^{(h)}$$

@!kv-cache-cache-against-quality

- **从头训练：** 分组查询注意力（$H_{\text{kv}} = 2$，缓存缩小 $4\times$）与多头注意力（$H_{\text{kv}} = 8$）同为 **$1.34\text{ nats/byte}$**。
- **均值池化加上 $5\text{--}10\%$ 的继续训练：** 零样本转换从接近 $2.8\text{ nats}$ 起步，但只需 $100$ 步（$10\%$）继续训练就恢复到 **$1.47\text{--}1.48\text{ nats}$**——远好于只保留第一个头（`first`），也远好于从头训练 50 步（$2.7\text{ nats}$）。
:::

::: {.slide title="轴 2：低秩键值子空间与潜变量注意力"}
[低秩键值压缩]{.kicker}

::: {.cols .vc}
::: {.col}
- **事后的奇异值分解投影（$6\times$）：** 把 GPT-2 的 $1{,}536$ 维 $[\mathbf{k}_t; \mathbf{v}_t]$ 投影到最大的 $r = 256$ 个奇异向量上，困惑度（perplexity）保持不变（$37$ 对 $36$）。
- **多头潜变量注意力（DeepSeek-V2/V3）：** 缓存一个共享潜变量 $\mathbf{c}_t \in \mathbb{R}^{r}$（$r = 512$），并在解码时把向上投影吸收进 $\mathbf{W}_q$ 和 $\mathbf{W}_o$。

@!kv-cache-low-rank-keys-and-values
:::

::: {.col .fig}
@fig:ch11-tf-kv-mla-absorption
:::
:::
:::

::: {.slide title="轴 3：没有注意力下沉，滑动窗口就会失败"}
[注意力下沉现象]{.kicker}

::: {.cols .vc}
::: {.col}
- 在预训练的 GPT-2 上，纯滑动窗口（$w = 256, s = 0$）使尾部困惑度从 **$36$ 跳到 $\approx 3{,}840$**。
- **为什么？** 因为 softmax 权重必须和为 $1$，空闲的头把权重的 $30\%\text{--}57\%$ 放在**词元 0**上。一旦 $t \ge w$ 就驱逐词元 0，就会扰乱残差流。

@!kv-cache-a-window-needs-a-sink-1
:::

::: {.col .fig}
@fig:ch11-tf-kv-sink-window
:::
:::
:::

::: {.slide title="用下沉词元恢复滑动窗口的困惑度"}
[StreamingLLM 与注意力下沉]{.kicker}

只把 $s \in \{1, 4\}$ 个开头的**注意力下沉**词元永久留在缓存槽位 $0 \dots s-1$ 里，并与 $w = 256$ 个滚动窗口槽位放在一起（缓存词元一共 $w + s$ 个，Xiao 等人 2024），即可零样本地治好这种崩溃：

@!kv-cache-a-window-needs-a-sink-2

::: {.d2l-note}
只保留一个注意力下沉词元（$s = 1$），就能把困惑度从 $\approx 3{,}840$ 降回 $47$（$s = 4$ 达到 $43$，而完整的 $1{,}024$ 个词元注意力是 $36$）。现代架构（例如 `gpt-oss`）更进一步，在 softmax 分母里给每个注意力头一个可学习的虚拟下沉偏置。
:::
:::

::: {.slide title="概念检查：屋顶线与键值缓存大小"}
[检查你的理解]{.kicker}

请完成下面三道关于服务的计算：

1. **70B 分组查询注意力的缓存占用：** Llama 3.1 70B 有 $L = 80$ 层、$H = 64$ 个查询头、宽度为 $d_h = 128$ 的 $H_{\text{kv}} = 8$ 个键值头，以及 BF16 权重（$140\text{ GB}$）和缓存（$b = 2\text{ B}$）。它的键值缓存每词元是多少千字节？单条序列的缓存占用在什么上下文长度 $n$ 上等于 $140\text{ GB}$ 的权重（分组查询注意力与多头注意力分别是多少）？
2. **半饱和批量大小：** 对 FP32 的 GPT-2 Small（$M_{\text{weights}} \approx 498\text{ MB}$，每词元 $72\text{ KiB/token}$），在上下文 $n = 4{,}096$ 时，键值缓存流量等于权重流量的批量大小 $B_{1/2}$ 是多少？在 $1\text{ TB/s}$ 下，解码吞吐的渐近上限是多少？
3. **窗口加注意力下沉的显存：** 在 GPT-2 Small（FP32）上生成 $100{,}000$ 个词元时，窗口 $w = 256$、注意力下沉 $s = 4$ 的流式缓存要用多少显存？
:::

::: {.slide title="概念检查：屋顶线与键值缓存大小（答案）"}
[检查你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. 分组查询注意力下为 **$2 \times 2 \times 80 \times 8 \times 128 = 327{,}680\text{ B} = 320\text{ KiB/token}$**（比多头注意力的 $2.5\text{ MiB/token}$ 小 $8\times$）。单条序列在分组查询注意力下，于 **$n \approx 427\text{K}$ 个词元**处等于 $140\text{ GB}$ 的权重，多头注意力则只有 **$53\text{K}$ 个词元**。
2. 当 $n = 4{,}096$ 时，一份缓存为 $302\text{ MB}$，因此 **$B_{1/2} = 498 / 302 \approx 1.6$ 条序列**，并且在任何批量大小下，吞吐都不会超过 $10^{12} / (3.02 \times 10^8) \approx \mathbf{3{,}310\text{ tokens/s}}$。
3. 在任何序列长度下都是**常数 $(256 + 4) \times 72\text{ KiB} = 18.3\text{ MiB}$**（对照不加窗口的 $100\text{K}$ 缓存，则要 $6.9\text{ GiB}$）。
:::
:::

::: {.slide title="小结：服务区间与键值缓存压缩"}
[要点]{.kicker}

| 概念 / 方法 | 数学关系 / 规则 | 系统与架构上的结论 |
| :--- | :--- | :--- |
| **带缓存的解码** | 缓存旋转位置编码之后的 $(\mathbf{K}_{1:t}, \mathbf{V}_{1:t})$，以 $n = 1$ 步进 | 把生成 $T$ 个词元时的权重浮点运算次数从 $O(T^2)$ 降到 $O(T)$，logit 保持相同 |
| **键值缓存占用** | $M_{\text{KV}}(n, B) = 2 b B L n H_{\text{kv}} d_h$ | 随批量 $B$ 和上下文 $n$ 线性增长（GPT-2 上 $n = 4096$ 时为 $288\text{ MiB}$） |
| **预填充与解码** | $I_{\text{prefill}} \approx \frac{2Bn}{b_w} \gg I^*$；$I_{\text{decode}} \le \frac{2}{b_w} \ll I^*$ | 预填充是**计算受限**（$>10^5\text{ tok/s}$）；解码是**带宽受限**（$\sim 10^3\text{ tok/s}$） |
| **批量解码** | $\text{Throughput}(B,n) \le \frac{B \mathcal{B}_{\text{HBM}}}{M_{\text{weights}} + B M_{\text{KV}}(n,1)}$ | 当 $B \ll B_{1/2}$ 时线性加速；在 $\mathcal{B}_{\text{HBM}} / M_{\text{KV}}(n,1)$ 处饱和 |
| **分组查询注意力 / 多查询注意力** | $G = H / H_{\text{kv}}$ 个查询头共享 1 个键值头 | 缓存缩小 $G\times$；多头注意力检查点经均值池化加上 $5\text{--}10\%$ 的继续训练即可转换 |
| **低秩 / 多头潜变量注意力与注意力下沉** | 秩为 $r$ 的潜变量 $\mathbf{c}_t \in \mathbb{R}^r$；窗口 $w + s$ 个注意力下沉 | 宽度压缩 $6\text{--}16\times$；$s \ge 1$ 个注意力下沉词元可防止滑动窗口的 softmax 崩溃 |
:::
