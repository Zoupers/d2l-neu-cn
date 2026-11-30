# 编码器、解码器与交叉注意力（Encoders, Decoders, and Cross-Attention）
:label:`sec_transformer`

我们迄今构建的每一个 Transformer 栈都是**因果解码器（causal decoder）**（:numref:`sec_gpt`）：三角掩码（mask）把词元（token） $i$ 限制为只能关注前缀（prefix）位置 $j \le i$，从而把单次前向传播变成 $T$ 个并行的下一词元预测（next-token prediction）。逐个生成词元时，因果掩码（causal mask）必不可少，因为未来的词元在推理（inference）时尚不存在。当*整个*输入序列（sequence）已经可用时，例如为检索嵌入（embedding）一篇文档、对词元分类、为翻译编码源句，或编码图像图块（patch）网格（:numref:`sec_vision-transformer`），禁止位置 $i$ 读取位置 $j > i$ 就会丢掉周围上下文（context）的一半。

取决于计算开始时哪些词元可用，以及输入与输出是否属于同一序列，同一个 `TransformerBlock`（Transformer 块（Transformer block），:numref:`sec_transformer-block`）支持三种典型接线（wiring）（:numref:`fig_three-wirings`）：

1. **仅编码器（encoder-only，双向自注意力（bidirectional self-attention））：**每个词元都关注每个词元（`is_causal=False`），在一次前向中算出完整输入序列的上下文感知表示（BERT :cite:`Devlin.Chang.Lee.ea.2018`、RoBERTa :cite:`Liu.Ott.Goyal.ea.2019`、视觉 Transformer（Vision Transformer, ViT） :cite:`Dosovitskiy.Beyer.Kolesnikov.ea.2021`）。
2. **仅解码器（decoder-only，因果自注意力）：**每个词元只关注自身以及更早的位置（`is_causal=True`），从而在单一同质栈中同时支持提示（prompt）读取与自回归生成（autoregressive generation）（GPT、Llama 3、Qwen3）。
3. **编码器–解码器（encoder–decoder，双向编码器 + 带交叉注意力的因果解码器）：**双向编码器把源序列 $\mathbf{X}_{\textrm{src}}$ 映射为上下文表示 $\mathbf{H}_{\textrm{enc}}$，因果解码器逐词元生成目标序列 $\mathbf{Y}_{\textrm{tgt}}$，同时通过**交叉注意力**查询 $\mathbf{H}_{\textrm{enc}}$（最初的 2017 年 Transformer :cite:`Vaswani.Shazeer.Parmar.ea.2017`、T5 :cite:`raffel2020exploring`、Whisper :cite:`radford2023whisper`）。

```{.python .input #encoders-decoders-encoders-decoders-and-cross-attention}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #encoders-decoders-encoders-decoders-and-cross-attention}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 编码器、解码器与编码器–解码器架构

![三种接线及其注意力模式（查询（query）位置向下、键（key）位置向右；填色单元格表示该查询可以关注该键）。仅编码器：每个词元关注每个词元。仅解码器：每个词元只关注自身及其过去。编码器–解码器：源双向关注自身，每个目标词元则通过交叉注意力关注完整的源（浅色单元格），并因果地关注自己的过去。第三幅图隐藏了一个结构事实：它的源行与目标行分属两个独立的栈，而且每个解码器块都读取最后一个编码器块的输出。](../img/mdl-transformers-three-wirings.svg)
:label:`fig_three-wirings`

## 双向上下文与掩码词元预测

### 双向编码器

去掉 `d2l.TransformerBlock` 的因果掩码，因果栈就变成**双向 Transformer 编码器**（`TransformerEncoder`），把一个由词元 ID 组成的输入批量（batch）（以及可选的填充掩码（padding mask））映射为形状 $(B, n, d)$ 的上下文表示：

```{.python .input #encoders-decoders-a-bidirectional-encoder-in-a-dozen-lines}
%%tab pytorch
class TransformerEncoder(nn.Module):
    """Bidirectional encoder: embeddings plus unmasked pre-norm blocks."""
    def __init__(self, vocab_size, num_hiddens=128, num_heads=4, num_blks=4,
                 max_len=64):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, num_hiddens)
        self.pos_emb = nn.Embedding(max_len, num_hiddens)
        for emb in (self.token_emb, self.pos_emb):
            nn.init.normal_(emb.weight, std=0.02)
        self.blks = nn.ModuleList([
            d2l.TransformerBlock(num_hiddens, num_heads)
            for _ in range(num_blks)])
        self.norm = nn.RMSNorm(num_hiddens, eps=1e-5)

    def forward(self, X, mask=None):
        H = self.token_emb(X) + self.pos_emb(
            torch.arange(X.shape[1], device=X.device))
        for blk in self.blks:
            H = blk(H, mask)  # by default no mask: all tokens see all
        return self.norm(H)
```

```{.python .input #encoders-decoders-a-bidirectional-encoder-in-a-dozen-lines}
%%tab jax
class TransformerEncoder(nnx.Module):
    """Bidirectional encoder: embeddings plus unmasked pre-norm blocks."""
    def __init__(self, vocab_size, num_hiddens=128, num_heads=4, num_blks=4,
                 max_len=64, *, rngs):
        init = nnx.initializers.normal(0.02)
        self.token_emb = nnx.Embed(vocab_size, num_hiddens,
                                   embedding_init=init, rngs=rngs)
        self.pos_emb = nnx.Embed(max_len, num_hiddens, embedding_init=init,
                                 rngs=rngs)
        self.blks = nnx.List([
            d2l.TransformerBlock(num_hiddens, num_heads, rngs=rngs)
            for _ in range(num_blks)])
        self.norm = nnx.RMSNorm(num_hiddens, epsilon=1e-5, rngs=rngs)

    def __call__(self, X, mask=None):
        H = self.token_emb(X) + self.pos_emb(jnp.arange(X.shape[1]))
        for blk in self.blks:
            H = blk(H, mask)  # by default no mask: all tokens see all
        return self.norm(H)
```

### 掩码语言建模（masked language modeling, MLM）目标

为什么双向栈不能用 :numref:`sec_gpt` 的下一词元预测目标来训练（training）？位置 $t$ 的目标是词元 $x_{t+1}$，而该词元正是位置 $t+1$ 的输入。若没有掩码，单个块就已经让位置 $t$ 关注位置 $t+1$，并在那里读到它自己的目标（:numref:`fig_mdl-transformers-leakage`），于是下一词元预测退化为平凡的复制。

![单个块中的下一词元预测。没有掩码时，位置 3 关注每一个输入，包括 $x_4$，而这正是它自己的目标。有因果掩码时，它只读取位置 1 到 3。](../img/mdl-transformers-leakage.svg)
:label:`fig_mdl-transformers-leakage`

**掩码语言建模**由 **BERT** :cite:`Devlin.Chang.Lee.ea.2018` 提出，用完形填空（cloze）任务取代下一词元预测：随机选取位置子集 $M \subset \{1, \dots, n\}$（通常为词元的 $p = 15\%$），在被破坏的输入 $\tilde{\mathbf{x}}$ 中把每个 $x_i$（$i \in M$）替换为专用的 `<mask>` 词元 ID，并且*只在被掩码的位置* $i \in M$ 上最小化重建原始词元的交叉熵（cross-entropy）：

$$
\mathcal{L}_{\textrm{MLM}}(\boldsymbol{\theta}) \;=\; -\frac{1}{|M|} \sum_{i \in M} \log P_{\boldsymbol{\theta}}(x_i \mid \tilde{\mathbf{x}}).
$$
:eqlabel:`eq_mlm`

我们在与 :numref:`sec_gpt` 完全相同的 WikiText-103 字节（byte）流上训练一个 4 块、字节级的 `MaskedLM`（$d = 128, H = 4, L = 4$），并把词元 ID `MASK = len(data.vocab)`（$256$）留给 `<mask>`：

```{.python .input #encoders-decoders-the-masked-token-objective}
%%tab pytorch
data = d2l.WikiText103(batch_size=64, num_steps=64)
MASK = len(data.vocab)  # id of the extra <mask> embedding row

def mask_tokens(X, p=0.15):
    mask = torch.rand(X.shape, device=X.device) < p
    return torch.where(mask, MASK, X), mask

class MaskedBytes:
    """The windows of data with masked bytes; labels -100 add no loss."""
    def __init__(self, data):
        self.data = data

    def train_dataloader(self):
        return self.masked(self.data.train_dataloader())

    def val_dataloader(self):
        return self.masked(self.data.val_dataloader())

    def masked(self, batches):
        for X, _ in batches:
            Xm, mask = mask_tokens(X)
            yield Xm, torch.where(mask, X, -100)

class MaskedLM(nn.Module):
    """An encoder with an output head tied to its token embedding."""
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder

    def forward(self, X):
        return F.linear(self.encoder(X), self.encoder.token_emb.weight)

device = d2l.try_gpu()
model = MaskedLM(TransformerEncoder(len(data.vocab) + 1)).to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3,
                              weight_decay=0.0)
losses = d2l.train_steps(model, MaskedBytes(data), optimizer, 2000)
print('masked loss at step 500/1000/2000: ' + '/'.join(
    f'{sum(losses[k-50:k]) / 50:.2f}' for k in (500, 1000, 2000)))
```

```{.python .input #encoders-decoders-the-masked-token-objective}
%%tab jax
data = d2l.WikiText103(batch_size=64, num_steps=64)
MASK = len(data.vocab)  # id of the extra <mask> embedding row

def mask_tokens(X, key, p=0.15):
    mask = jax.random.uniform(key, X.shape) < p
    return jnp.where(mask, MASK, X), mask

class MaskedBytes:
    """The windows of data with masked bytes; labels -100 add no loss."""
    def __init__(self, data):
        self.data = data

    def train_dataloader(self):
        return self.masked(self.data.train_dataloader())

    def val_dataloader(self):
        return self.masked(self.data.val_dataloader())

    def masked(self, batches):
        key = d2l.get_key()
        for X, _ in batches:
            key, sub = jax.random.split(key)
            Xm, mask = mask_tokens(jnp.asarray(X), sub)
            yield Xm, jnp.where(mask, X, -100)

class MaskedLM(nnx.Module):
    """An encoder with an output head tied to its token embedding."""
    def __init__(self, encoder):
        self.encoder = encoder

    def __call__(self, X):
        return self.encoder.token_emb.attend(self.encoder(X))

model = MaskedLM(TransformerEncoder(len(data.vocab) + 1,
                                    rngs=nnx.Rngs(d2l.get_key())))
optimizer = nnx.Optimizer(model, optax.adamw(1e-3, weight_decay=0.0),
                          wrt=nnx.Param)
losses = d2l.train_steps(model, MaskedBytes(data), optimizer, 2000)
print('masked loss at step 500/1000/2000: ' + '/'.join(
    f'{sum(losses[k-50:k]) / 50:.2f}' for k in (500, 1000, 2000)))
```

### 按可用上下文划分的损失（loss）
:label:`subsec_mlm-loss-by-position`

在 :numref:`subsec_gpt-rnn-baseline` 中，因果语言模型（language model）的逐位置验证损失从左侧（$t = 0$，一个字节的上下文）到右侧（$t = T - 1$，完整前缀上下文）单调下降。对双向 `MaskedLM` 在每个窗口位置 $t \in \{0, \dots, n-1\}$ 上评估重建损失时，`loss_by_position` 是什么样子？

```{.python .input #encoders-decoders-what-the-second-side-is-worth-1}
%%tab pytorch
def loss_by_position(model, batches):
    """Mean loss at each window position over the labels that are not -100,
    and the fraction of those labels predicted exactly."""
    device = next(model.parameters()).device
    model.eval()
    total = count = correct = 0
    with torch.no_grad():
        for X, Y in batches:
            X, Y = X.to(device), Y.to(device)
            logits, scored = model(X), Y != -100
            total += F.cross_entropy(logits.transpose(1, 2), Y,
                                     reduction='none').sum(0)  # 0 at -100
            count += scored.sum(0)
            correct += ((logits.argmax(-1) == Y) & scored).sum()
    return (total / count).cpu(), float(correct / count.sum())

def show(losses):
    return ' '.join(f'{float(v):.2f}' for v in losses)

masked = MaskedBytes(data)
pos_loss, accuracy = loss_by_position(model, masked.val_dataloader())
interior = slice(16, 48)  # positions 16 to 47 of the 64
print(f'masked accuracy {accuracy:.2f}')
print(f'loss at positions 0-3: {show(pos_loss[:4])}; 60-63: '
      f'{show(pos_loss[-4:])}; interior mean {pos_loss[interior].mean():.2f}')
```

```{.python .input #encoders-decoders-what-the-second-side-is-worth-1}
%%tab jax
@nnx.jit
def scored_losses(model, X, Y):
    logits = model(X)
    losses = optax.softmax_cross_entropy_with_integer_labels(
        logits, jnp.maximum(Y, 0))
    return losses, logits.argmax(-1) == Y

def loss_by_position(model, batches):
    """Mean loss at each window position over the labels that are not -100,
    and the fraction of those labels predicted exactly."""
    model.eval()
    total = count = correct = 0
    for X, Y in batches:
        Y = jnp.asarray(Y)
        losses, hit = scored_losses(model, jnp.asarray(X), Y)
        scored = Y != -100
        total += (losses * scored).sum(0)
        count += scored.sum(0)
        correct += (hit & scored).sum()
    return total / count, float(correct / count.sum())

def show(losses):
    return ' '.join(f'{float(v):.2f}' for v in losses)

masked = MaskedBytes(data)
pos_loss, accuracy = loss_by_position(model, masked.val_dataloader())
interior = slice(16, 48)  # positions 16 to 47 of the 64
print(f'masked accuracy {accuracy:.2f}')
print(f'loss at positions 0-3: {show(pos_loss[:4])}; 60-63: '
      f'{show(pos_loss[-4:])}; interior mean {pos_loss[interior].mean():.2f}')
```

双向编码器呈现一条对称的**浴盆（U 形）曲线**（bathtub (U-shaped) curve）：每个内部位置都同时享有左右上下文（约 1.5–1.6 奈特/字节（nats/byte）），损失只在两个窗口边缘上升（$t \approx 0$ 与 $t \approx n-1$，约 2.4 奈特/字节），那里上下文的一侧被窗口边界截断。在被掩码的句子上评估 `model`，可以看出右侧上下文如何为缺失的内部字节消歧：

```{.python .input #encoders-decoders-what-the-second-side-is-worth-2}
%%tab pytorch
snippet = 'Homarus gammarus , known as the European lobster or common '
ids = torch.tensor(data.vocab.encode(snippet), device=device)[None]
for pos in (11, 22, 28):
    Xm = ids.clone()
    Xm[0, pos] = MASK
    with torch.no_grad():
        logits = model(Xm)
    probs = F.softmax(logits[0, pos], -1)
    top = probs.topk(3)
    shown = snippet[:pos] + '_' + snippet[pos + 1:]
    print(f'{shown[:40]!r}... -> '
          + ', '.join(f'{data.vocab.decode([int(i)])!r} {p:.2f}'
                      for p, i in zip(top.values, top.indices)))
```

```{.python .input #encoders-decoders-what-the-second-side-is-worth-2}
%%tab jax
snippet = 'Homarus gammarus , known as the European lobster or common '
ids = jnp.asarray(data.vocab.encode(snippet))[None]
for pos in (11, 22, 28):
    Xm = ids.at[0, pos].set(MASK)
    probs = jax.nn.softmax(model(Xm)[0, pos])
    top = jnp.argsort(probs)[::-1][:3]
    shown = snippet[:pos] + '_' + snippet[pos + 1:]
    print(f'{shown[:40]!r}... -> '
          + ', '.join(f'{data.vocab.decode([int(i)])!r} {probs[i]:.2f}'
                      for i in top))
```

## 编码器–解码器中的交叉注意力

### 对齐已知的序列到序列任务
:label:`subsec_reversal-task`

为了在一个干净的序列到序列（sequence-to-sequence）对齐（alignment）问题上研究**编码器–解码器**（:numref:`fig_three-wirings`，右图），我们在字母表含 $V = 16$ 个字母（`a`--`p`）、长度 $T = 12$ 的字符串反转上训练：给定源字符串 $\mathbf{x} = (x_1, \dots, x_T)$，解码器接收 $\textrm{dec\_in} = (\texttt{<bos>}, x_T, x_{T-1}, \dots, x_2)$，并预测反转字符串 $\mathbf{y} = (x_T, x_{T-1}, \dots, x_1)$：

```{.python .input #encoders-decoders-a-task-whose-alignment-we-know}
%%tab pytorch
V, T = 16, 12   # 16 letters, strings of length 12
BOS = V         # decoder start token

def sample_batch(batch_size, device):
    src = torch.randint(0, V, (batch_size, T), device=device)
    tgt = src.flip(1)
    dec_in = torch.cat([torch.full((batch_size, 1), BOS, device=device),
                        tgt[:, :-1]], 1)
    return src, dec_in, tgt

def to_str(ids):
    return ''.join(chr(ord('a') + int(i)) for i in ids)

src, dec_in, tgt = sample_batch(1, device)
print(f'source {to_str(src[0])!r} -> target {to_str(tgt[0])!r}')
```

```{.python .input #encoders-decoders-a-task-whose-alignment-we-know}
%%tab jax
V, T = 16, 12   # 16 letters, strings of length 12
BOS = V         # decoder start token

def sample_batch(batch_size, key):
    src = jax.random.randint(key, (batch_size, T), 0, V)
    tgt = src[:, ::-1]
    dec_in = jnp.concatenate(
        [jnp.full((batch_size, 1), BOS), tgt[:, :-1]], 1)
    return src, dec_in, tgt

def to_str(ids):
    return ''.join(chr(ord('a') + int(i)) for i in ids)

src, dec_in, tgt = sample_batch(1, d2l.get_key())
print(f'source {to_str(src[0])!r} -> target {to_str(tgt[0])!r}')
```

### 解码器块与 `EncoderDecoder`

`DecoderBlock` 在因果自注意力与 SwiGLU 前馈网络（feed-forward network, FFN）之间插入一个**交叉注意力**子层（`d2l.MultiHeadAttention`，即多头注意力（multi-head attention））。在交叉注意力中，**查询来自解码器**（$\mathbf{Q} = \textrm{Norm}(\mathbf{Y})\mathbf{W}_q \in \mathbb{R}^{B \times T_{\textrm{dec}} \times d}$），而**键和值（value）来自编码器的顶层**（$\mathbf{K} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_k \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$，$\mathbf{V} = \mathbf{H}_{\textrm{enc}}\mathbf{W}_v \in \mathbb{R}^{B \times T_{\textrm{src}} \times d}$）。因为整个已编码源 $\mathbf{H}_{\textrm{enc}}$ 在解码开始之前就已经存在，交叉注意力**不使用因果掩码**：

```{.python .input #encoders-decoders-the-decoder-block-one-more-sublayer-1}
%%tab pytorch
class DecoderBlock(nn.Module):
    """Pre-norm decoder block: causal self-attention, cross-attention,
    FFN."""
    def __init__(self, num_hiddens, num_heads):
        super().__init__()
        self.norm1 = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.norm2 = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.norm3 = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.self_attention = d2l.MultiHeadAttention(num_hiddens, num_heads)
        self.cross_attention = d2l.MultiHeadAttention(num_hiddens, num_heads)
        self.ffn = d2l.FeedForward(num_hiddens)

    def forward(self, X, enc, mask=None, cross_mask=None):
        if mask is None:  # causal self-attention
            mask = d2l.causal_mask(X.shape[1], device=X.device)
        Y = self.norm1(X)
        X = X + self.self_attention(Y, Y, Y, mask)
        X = X + self.cross_attention(self.norm2(X), enc, enc, cross_mask)
        return X + self.ffn(self.norm3(X))
```

```{.python .input #encoders-decoders-the-decoder-block-one-more-sublayer-1}
%%tab jax
class DecoderBlock(nnx.Module):
    """Pre-norm decoder block: causal self-attention, cross-attention,
    FFN."""
    def __init__(self, num_hiddens, num_heads, *, rngs):
        self.norm1 = nnx.RMSNorm(num_hiddens, epsilon=1e-5, rngs=rngs)
        self.norm2 = nnx.RMSNorm(num_hiddens, epsilon=1e-5, rngs=rngs)
        self.norm3 = nnx.RMSNorm(num_hiddens, epsilon=1e-5, rngs=rngs)
        self.self_attention = d2l.MultiHeadAttention(num_hiddens, num_heads,
                                                     rngs=rngs)
        self.cross_attention = d2l.MultiHeadAttention(num_hiddens, num_heads,
                                                      rngs=rngs)
        self.ffn = d2l.FeedForward(num_hiddens, rngs=rngs)

    def __call__(self, X, enc, mask=None, cross_mask=None):
        if mask is None:  # causal self-attention
            mask = d2l.causal_mask(X.shape[1])
        Y = self.norm1(X)
        X = X + self.self_attention(Y, Y, Y, mask)
        X = X + self.cross_attention(self.norm2(X), enc, enc, cross_mask)
        return X + self.ffn(self.norm3(X))
```

`EncoderDecoder` 把一个 `TransformerEncoder`、一叠 `DecoderBlock` 层（layer）和一个线性输出头配对。注意，`decode(dec_in, enc)` 接收预先算好的编码器输出 `enc`，因此在自回归生成期间，编码器在源序列上**只运行一次**，而 `decode` 逐步走过目标词元：

```{.python .input #encoders-decoders-the-decoder-block-one-more-sublayer-2}
%%tab pytorch
class EncoderDecoder(nn.Module):
    """A causal decoder cross-attending into a bidirectional encoder."""
    def __init__(self, vocab_size, num_hiddens=128, num_heads=4,
                 num_blks=1, max_len=64):
        super().__init__()
        self.encoder = TransformerEncoder(vocab_size, num_hiddens,
                                          num_heads, num_blks, max_len)
        self.tgt_emb = nn.Embedding(vocab_size, num_hiddens)
        self.pos_emb = nn.Embedding(max_len, num_hiddens)
        for emb in (self.tgt_emb, self.pos_emb):
            nn.init.normal_(emb.weight, std=0.02)
        self.blks = nn.ModuleList([DecoderBlock(num_hiddens, num_heads)
                                   for _ in range(num_blks)])
        self.norm = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.head = nn.Linear(num_hiddens, vocab_size, bias=False)

    def decode(self, dec_in, enc):
        H = self.tgt_emb(dec_in) + self.pos_emb(
            torch.arange(dec_in.shape[1], device=dec_in.device))
        for blk in self.blks:
            H = blk(H, enc)
        return self.head(self.norm(H))

    def forward(self, src, dec_in):
        return self.decode(dec_in, self.encoder(src))
```

```{.python .input #encoders-decoders-the-decoder-block-one-more-sublayer-2}
%%tab jax
class EncoderDecoder(nnx.Module):
    """A causal decoder cross-attending into a bidirectional encoder."""
    def __init__(self, vocab_size, num_hiddens=128, num_heads=4,
                 num_blks=1, max_len=64, *, rngs):
        init = nnx.initializers.normal(0.02)
        self.encoder = TransformerEncoder(vocab_size, num_hiddens,
                                          num_heads, num_blks, max_len,
                                          rngs=rngs)
        self.tgt_emb = nnx.Embed(vocab_size, num_hiddens,
                                 embedding_init=init, rngs=rngs)
        self.pos_emb = nnx.Embed(max_len, num_hiddens, embedding_init=init,
                                 rngs=rngs)
        self.blks = nnx.List([DecoderBlock(num_hiddens, num_heads,
                                           rngs=rngs)
                              for _ in range(num_blks)])
        self.norm = nnx.RMSNorm(num_hiddens, epsilon=1e-5, rngs=rngs)
        self.head = d2l.Linear(num_hiddens, vocab_size, use_bias=False,
                               rngs=rngs)

    def decode(self, dec_in, enc):
        H = self.tgt_emb(dec_in) + self.pos_emb(jnp.arange(dec_in.shape[1]))
        for blk in self.blks:
            H = blk(H, enc)
        return self.head(self.norm(H))

    def __call__(self, src, dec_in):
        return self.decode(dec_in, self.encoder(src))
```

### 训练与自回归解码

在 128 条字符串的随机批量上把 `EncoderDecoder` 训练 300 步，并运行贪心（greedy）自回归解码（`reverse`），可以达到近乎完美的精确字符串反转：

```{.python .input #encoders-decoders-training-and-decoding-1}
%%tab pytorch
def train_reversal(model, num_steps=300):
    """Train on fresh batches of 128 strings; return the loss of each step."""
    optimizer = d2l.LMOptimizer(model, lr=1e-3, num_steps=num_steps,
                                warmup=0, weight_decay=0.0)
    losses = []
    for step in range(num_steps):
        src, dec_in, tgt = sample_batch(128, device)
        logits = model(src, dec_in)
        loss = F.cross_entropy(logits.flatten(0, 1), tgt.flatten())
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.detach())  # Stays on the device
    return torch.stack(losses).tolist()  # One transfer at the end

seq2seq = EncoderDecoder(V + 1).to(device)
losses = train_reversal(seq2seq)
print('loss at step 25/50/100/200/300: ' + '/'.join(
    f'{sum(losses[k-10:k]) / 10:.3f}' for k in (25, 50, 100, 200, 300)))
```

```{.python .input #encoders-decoders-training-and-decoding-1}
%%tab jax
@nnx.jit
def s2s_step(model, optimizer, src, dec_in, tgt):
    def loss_fn(model):
        logits = model(src, dec_in)
        return optax.softmax_cross_entropy_with_integer_labels(
            logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1)).mean()
    loss, grads = nnx.value_and_grad(loss_fn)(model)
    optimizer.update(model, grads)
    return loss

def train_reversal(model, num_steps=300):
    """Train on fresh batches of 128 strings; return the loss of each step."""
    optimizer = d2l.LMOptimizer(model, lr=1e-3, num_steps=num_steps,
                                warmup=0, weight_decay=0.0)
    key, losses = d2l.get_key(), []
    for step in range(num_steps):
        key, sub = jax.random.split(key)
        src, dec_in, tgt = sample_batch(128, sub)
        losses.append(s2s_step(model, optimizer, src, dec_in, tgt))
    return jax.device_get(losses)  # One transfer at the end

seq2seq = EncoderDecoder(V + 1, rngs=nnx.Rngs(d2l.get_key()))
losses = train_reversal(seq2seq)
print('loss at step 25/50/100/200/300: ' + '/'.join(
    f'{sum(losses[k-10:k]) / 10:.3f}' for k in (25, 50, 100, 200, 300)))
```

推理时，`reverse(model, src)` 把源序列编码一次，并从 `<bos>` 起每步贪心解码一个目标词元，在 $1{,}000$ 条留出的随机字符串上达到近乎完美的精确字符串匹配：

```{.python .input #encoders-decoders-training-and-decoding-2}
%%tab pytorch
def reverse(model, src):
    """Greedy decoding: the encoder runs once, the decoder once per token."""
    model.eval()
    with torch.no_grad():
        enc = model.encoder(src)
        out = torch.full((len(src), T + 1), BOS, device=src.device)
        for t in range(T):
            logits = model.decode(out[:, :t + 1], enc)
            out[:, t + 1] = logits[:, -1].argmax(-1)
    return out[:, 1:]

src, _, tgt = sample_batch(1000, device)
pred = reverse(seq2seq, src)
print(f'exact match on 1000 fresh strings: '
      f'{(pred == tgt).all(-1).float().mean():.3f}')
print(f'source {to_str(src[0])!r} -> predicted {to_str(pred[0])!r}')
```

```{.python .input #encoders-decoders-training-and-decoding-2}
%%tab jax
@nnx.jit
def next_token(model, enc, buf, t):
    return model.decode(buf, enc)[:, t].argmax(-1)

def reverse(model, src):
    """Greedy decoding: the encoder runs once, the decoder once per token."""
    model.eval()
    enc = model.encoder(src)
    buf = jnp.full((len(src), T + 1), BOS)
    for t in range(T):
        buf = buf.at[:, t + 1].set(next_token(model, enc, buf, t))
    return buf[:, 1:]

src, _, tgt = sample_batch(1000, d2l.get_key())
pred = reverse(seq2seq, src)
print(f'exact match on 1000 fresh strings: '
      f'{(pred == tgt).all(-1).mean():.3f}')
print(f'source {to_str(src[0])!r} -> predicted {to_str(pred[0])!r}')
```

### 阅读交叉注意力对齐
:label:`subsec_reading-alignment`

在字符串反转中，目标步 $t$ 输出源词元 $T - 1 - t$。因此，交叉注意力权重（attention weight）矩阵是否必须集中在反对角线（anti-diagonal） $(t, T - 1 - t)$ 上？我们来比较训练好的 `EncoderDecoder`——它有一个编码器块和一个解码器块（带编码器自注意力的 `with`）——与一个除此之外完全相同的模型，后者的编码器没有块、只有嵌入（`without`，因此编码器位置 $j$ 只能保存源词元 $j$ 的信息）：

```{.python .input #encoders-decoders-reading-the-alignment-1}
%%tab pytorch
def reversal_model(self_attention=True):
    model = EncoderDecoder(V + 1).to(device)
    if not self_attention:  # the encoder keeps embeddings and positions
        model.encoder = TransformerEncoder(V + 1, num_blks=0).to(device)
    train_reversal(model)
    return model

def alignment(model):
    """Exact match on 1000 fresh strings; the head-averaged cross-attention
    of 256 strings, and how often its largest weight in a row falls on the
    true source position."""
    src, _, tgt = sample_batch(1000, device)
    match = (reverse(model, src) == tgt).all(-1).float().mean()
    with torch.no_grad():
        src, dec_in, _ = sample_batch(256, device)
        model(src, dec_in)
    maps = model.blks[0].cross_attention.attention_weights.mean(1)
    want = torch.arange(T - 1, -1, -1, device=device)  # row t: column T-1-t
    return match, (maps.argmax(-1) == want).float().mean(), maps[0].cpu()
```

```{.python .input #encoders-decoders-reading-the-alignment-1}
%%tab jax
def reversal_model(self_attention=True):
    model = EncoderDecoder(V + 1, rngs=nnx.Rngs(d2l.get_key()))
    if not self_attention:  # the encoder keeps embeddings and positions
        model.encoder = TransformerEncoder(V + 1, num_blks=0,
                                           rngs=nnx.Rngs(d2l.get_key()))
    train_reversal(model)
    return model

def alignment(model):
    """Exact match on 1000 fresh strings; the head-averaged cross-attention
    of 256 strings, and how often its largest weight in a row falls on the
    true source position."""
    src, _, tgt = sample_batch(1000, d2l.get_key())
    match = (reverse(model, src) == tgt).all(-1).mean()
    src, dec_in, _ = sample_batch(256, d2l.get_key())
    model(src, dec_in)
    maps = model.blks[0].cross_attention.attention_weights.mean(1)
    want = jnp.arange(T - 1, -1, -1)  # row t: column T-1-t
    return match, (maps.argmax(-1) == want).mean(), maps[0]
```

对带编码器自注意力的 `with` 与不带编码器自注意力的 `without` 各运行六个独立种子，并绘制每组中反对角线对齐程度最低的交叉注意力热图，以此对照直接的位置查找与多层路由（routing）：

```{.python .input #encoders-decoders-reading-the-alignment}
%%tab pytorch, jax
encoders = {'with': [seq2seq] + [reversal_model() for _ in range(5)],
            'without': [reversal_model(False) for _ in range(6)]}
maps, titles = [], []
for name, models in encoders.items():
    runs = [alignment(m) for m in models]
    print(f'encoder {name} self-attention, six runs')
    print('  exact match:', ' '.join(f'{m:.3f}' for m, _, _ in runs))
    print('  rows on the true source position:',
          ' '.join(f'{100 * h:.0f}%' for _, h, _ in runs))
    _, hit, least = min(runs, key=lambda run: run[1])  # the least aligned
    maps.append(least)
    titles.append(f'{name}: {100 * hit:.0f}% of rows')
d2l.show_heatmaps(d2l.stack(maps)[None], xlabel='source position',
                  ylabel='target position', titles=titles, figsize=(6, 3),
                  cmap='Blues')
```

当编码器没有自注意力（`without`）时，交叉注意力*必须*直接看向反对角线 $(t, T - 1 - t)$，才能取回源词元 $T - 1 - t$。当编码器包含双向自注意力（`with`）时，编码器层在交叉注意力读取 $\mathbf{H}_{\textrm{enc}}$ 之前，就已经能够跨位置路由或重组源信息——:cite:`Jain.Wallace.2019` 的经典提醒是：多层网络中的原始注意力权重反映的是层间路由，而不是直接的词元到词元归因图。

## 作为接口的交叉注意力：固定大小的潜变量瓶颈（latent bottleneck）

因为交叉注意力只要求查询 $\mathbf{Q} \in \mathbb{R}^{B \times M \times d}$ 与键–值 $\mathbf{K}, \mathbf{V} \in \mathbb{R}^{B \times N \times d}$ 共享特征（feature）宽度 $d$，它就可以把内部处理长度 $M$ 与原始输入长度 $N$ 解耦（:numref:`fig_latent-bottleneck`）。

![潜变量瓶颈，输入长度为 $N$，有 $M$ 个学得的潜变量、宽度 $d$，以及 $L$ 个潜变量块。每个潜变量都读取每个输入（阴影带）；其中一个潜变量的读取被完整画出。一次交叉注意力读取的混合代价为 $O(MNd)$；此后每个潜变量自注意力层的混合代价为 $O(M^2d)$，整个栈合计 $O(LM^2d)$。这些项把批量大小、注意力头（attention head）数和宽度保持固定，并略去投影与前馈网络。](../img/mdl-transformers-latent-bottleneck.svg)
:label:`fig_latent-bottleneck`

在 **Perceiver** :cite:`Jaegle.Gimeno.Brock.ea.2021`（以及多模态视觉–语言重采样器（resampler） :cite:`alayrac2022flamingo`）中，一组学得的、$M \ll N$ 的潜变量查询向量 $\mathbf{Z}_0 \in \mathbb{R}^{M \times d}$ 以 $O(M N d)$ 次运算，对 $N$ 个词元的输入 $\mathbf{X} \in \mathbb{R}^{B \times N \times d}$ 做交叉注意力，此后 $L$ 个自注意力块以 $O(L M^2 d)$ 次运算处理长度为 $M$ 的紧凑潜变量数组，而不是 $O(L N^2 d)$：

```{.python .input #encoders-decoders-queries-need-not-come-from-a-sequence}
%%tab pytorch
class PerceiverEncoder(nn.Module):
    """M learned latents cross-attend into the input, then process among
    themselves."""
    def __init__(self, num_latents, num_hiddens, num_heads=4, num_blks=2):
        super().__init__()
        self.latents = nn.Parameter(
            0.02 * torch.randn(num_latents, num_hiddens))
        self.norm_q = nn.RMSNorm(num_hiddens, eps=1e-5)
        self.cross_attention = d2l.MultiHeadAttention(num_hiddens, num_heads)
        self.blks = nn.ModuleList([
            d2l.TransformerBlock(num_hiddens, num_heads)
            for _ in range(num_blks)])
        self.norm = nn.RMSNorm(num_hiddens, eps=1e-5)

    def forward(self, X):
        Z = self.latents.expand(X.shape[0], -1, -1)
        Z = Z + self.cross_attention(self.norm_q(Z), X, X)  # O(MN)
        for blk in self.blks:
            Z = blk(Z)                                       # O(M^2)
        return self.norm(Z)
```

```{.python .input #encoders-decoders-queries-need-not-come-from-a-sequence}
%%tab jax
class PerceiverEncoder(nnx.Module):
    """M learned latents cross-attend into the input, then process among
    themselves."""
    def __init__(self, num_latents, num_hiddens, num_heads=4, num_blks=2,
                 *, rngs):
        self.latents = nnx.Param(
            0.02 * jax.random.normal(rngs.params(),
                                     (num_latents, num_hiddens)))
        self.norm_q = nnx.RMSNorm(num_hiddens, epsilon=1e-5, rngs=rngs)
        self.cross_attention = d2l.MultiHeadAttention(num_hiddens, num_heads,
                                                      rngs=rngs)
        self.blks = nnx.List([
            d2l.TransformerBlock(num_hiddens, num_heads, rngs=rngs)
            for _ in range(num_blks)])
        self.norm = nnx.RMSNorm(num_hiddens, epsilon=1e-5, rngs=rngs)

    def __call__(self, X):
        Z = jnp.broadcast_to(self.latents[...],
                             (X.shape[0],) + self.latents.shape)
        Z = Z + self.cross_attention(self.norm_q(Z), X, X)  # O(MN)
        for blk in self.blks:
            Z = blk(Z)                                       # O(M^2)
        return self.norm(Z)
```

## 在三种接线之间选择
:label:`subsec_encdec-choosing`

* **仅编码器（`is_causal=False`）**在单次前向中给每个词元完整的双向上下文，因此成为稠密（dense）文本嵌入、重排序（reranking）、词元分类以及非自回归视觉骨干（backbone）的标准骨干（:numref:`sec_vision-transformer`）。
* **仅解码器（`is_causal=True`）**通过下一词元预测在序列词元的 $100\%$ 上训练（MLM 则为 $15\%$），并在单一统一的参数（parameter）栈与键值缓存（key–value cache, KV cache）中处理提示和生成的续写（:numref:`sec_kv-cache`），因此成为通用语言模型的主导架构。
* **编码器–解码器（带交叉注意力）**在输入与输出的模态（modality）或长度不同时最为合适——例如 Whisper 中从语音频谱图（spectrogram）到文本 :cite:`radford2023whisper`，或经由固定大小的潜变量交叉注意力接口压缩的高分辨率视觉/传感器阵列（:numref:`fig_latent-bottleneck`）。

## 小结

同一个 `TransformerBlock` 可以接成**双向编码器**（`is_causal=False`）、**因果解码器**（`is_causal=True`），或**带交叉注意力的编码器–解码器**（:numref:`fig_three-wirings`）。因为在下一词元预测下，未加掩码的自注意力会让每个位置读到自己的目标，双向编码器要用**掩码语言建模**（:eqref:`eq_mlm`）来训练，从而在窗口上产生对称的 U 形 `loss_by_position` 曲线。在**编码器–解码器**中，每个 `DecoderBlock` 把目标侧的因果自注意力、**交叉注意力**（解码器查询关注编码器的键和值）以及逐位置前馈网络交错在一起，因此编码器在源上运行一次，解码器则自回归地逐步生成。更一般地，用 $M \ll N$ 个学得查询向量做交叉注意力（`PerceiverEncoder`），可在 $O(M N d + L M^2 d)$ 时间内把 $N$ 个词元的输入压缩为一个 $M$ 个词元的潜变量瓶颈（:numref:`fig_latent-bottleneck`）。

## 练习

1. **BERT 的 80 / 10 / 10 掩码配方。** `mask_tokens` 把每个被选中的位置（字节的 $15\%$）替换为 `<mask>`。因为 `<mask>` 在微调（fine-tuning）或推理时从不出现，:citet:`Devlin.Chang.Lee.ea.2018` 有 $80\%$ 的时间把选中词元替换为 `<mask>`，有 $10\%$ 的时间替换为从词表（vocabulary）中均匀随机抽取的词元，还有 $10\%$ 的时间保持原词元不变。请在 `mask_tokens` 中实现这条 80 / 10 / 10 规则，并解释为什么保留 $10\%$ 不掩码与 $10\%$ 随机，会迫使编码器对*未掩码*词元以及 `<mask>` 词元都维持准确的表示。
   :exlabel:`ex_encdec-masking-recipe`

2. **不等长（ragged）序列到序列批量上的填充掩码。** 当一个批量含有长度 $(s_1, \dots, s_B) \le S$ 的变长源字符串，以及长度 $(t_1, \dots, t_B) \le T_{\textrm{dec}}$ 的目标字符串时，需要三个布尔（boolean）掩码：（a）一个 $(B, 1, S, S)$ 的编码器填充掩码，（b）一个 $(B, 1, T_{\textrm{dec}}, T_{\textrm{dec}})$ 的解码器因果加填充掩码，（c）一个 $(B, 1, T_{\textrm{dec}}, S)$ 的矩形交叉注意力源填充掩码。请编写辅助函数 `make_seq2seq_masks(src_len, tgt_len, S, T_dec)`，构造全部三个掩码，并验证在 `EncoderDecoder` 中向 `src` 追加填充词元不会改变未填充位置上的解码器 logit（softmax 之前的未归一化得分）。
   :exlabel:`ex_encdec-padding`

3. **改变掩码语言建模的掩码比例 $p$。** 在掩码比例 $p \in \{0.05, 0.15, 0.30, 0.50\}$ 下把 `MaskedLM` 训练 2,000 步，并在同一个 $p = 0.15$ 的验证集 `masked.val_dataloader()` 上评估全部四个模型。$p$ 如何在每一批量中受监督梯度（gradient）信号的数量，与每个掩码周围可用的未破坏上下文的多少之间做权衡？

4. **因果模型与双向模型中时间的正向与反向。** 因果语言模型从左到右处理文本（$x_1 \to x_n$）。把 `WikiText103` 中的每个字节窗口反转，使因果模型改为从右到左预测（$x_n \to x_1$），训练 1,000 步，并将其平均逐字节验证损失和 `loss_by_position` 曲线，与从左到右的因果模型以及双向 `MaskedLM` 比较。为什么总的联合对数似然 $\sum_{t=1}^n \log P(x_t \mid \textrm{past})$ 在理论上对时间反转不变，双向模型又在何处获得相对于两种单向的优势？
   :exlabel:`ex_encdec-times-arrow`

5. **内容寻址（content-addressed）与位置寻址（position-addressed）的交叉注意力对齐。** 在我们的字符串反转实验中，随机字符串里的每个字母都可能重复，因此需要位置来区分重复字母。请修改 `sample_batch`，使每条长度为 12 的字符串都是 12 个*互异*字母的随机排列，并在去掉编码器前向传播中的位置项之后训练 `EncoderDecoder`。为什么没有位置嵌入（positional embedding）的 1 层编码器，即使全部 12 个字母都互异，仍会在字符串反转上失败，而排序任务（按字母序 `a..p` 输出输入字母）在没有任何编码器位置嵌入时却能成功？
   :exlabel:`ex_encdec-depth-heads`

6. **用于序列到序列反转的 Perceiver IO。** Perceiver IO :cite:`Jaegle.Borgeaud.Alayrac.ea.2022` 把 `PerceiverEncoder`（$M$ 个学得的潜变量查询关注 $N$ 个词元的输入）与一个交叉注意力**解码器**配对，其中 $N_{\textrm{out}}$ 个目标位置嵌入 $\mathbf{Q}_{\textrm{out}} \in \mathbb{R}^{N_{\textrm{out}} \times d}$ 对 $M$ 个潜变量向量 $\mathbf{Z}^{(L)} \in \mathbb{R}^{B \times M \times d}$ 做交叉注意力。请构建一个 `PerceiverAutoencoder`，把 12 个字母的字符串编码为 $M \in \{2, 4, 8, 12\}$ 个潜变量（$d = 128$），并在一次并行的交叉注意力读出（readout）中解码出反转字符串。反转准确率（accuracy）如何随瓶颈大小 $M$ 变化？
   :exlabel:`ex_encdec-perceiver-reversal`

[讨论](https://d2l.discourse.group/t/36777)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §11.4]{.kicker}

双向编码器、编码器–解码器与交叉注意力<br>**三种块接线 · 掩码语言建模 · 序列到序列交叉注意力 · Perceiver 潜变量瓶颈**
:::
:::

::: {.slide title="已知全部输入时，因果掩码为何有害"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **完形消歧：**在 `Homarus gammarus, known as _he European lobster` 中，左侧前缀 `known as ` 允许数百种补全，而右侧上下文 `he European` 把缺失字节唯一确定为 `t`（概率 $96\text{--}97\%$）。
- **双侧上下文的收益：**在 WikiText-103 字节窗口上，重建一个被掩码字节的损失从单侧窗口边界的 **$\sim 2.4\text{ nats}$** 降到双侧内部的 **$\approx 1.55\text{ nats}$**。
:::

::: {.col .fig .big}
@fig:ch11-tf-enc-bidirectional-cloze
:::
:::
:::

::: {.slide title="一个 Transformer 块，三种典型接线"}
[架构分类]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 仅编码器（`is_causal=False`）：**每个词元在全部 $L$ 层的单次双向前向中关注每个词元（BERT、RoBERTa、ViT）。
- **2. 仅解码器（`is_causal=True`）：**每个词元只关注位置 $j \le i$，在一个同质栈中同时处理提示读取与生成（GPT、Llama 3、Qwen3）。
- **3. 编码器–解码器：**双向编码器把源映射为 $\mathbf{X}_{\text{src}} \to \mathbf{H}_{\text{enc}}$，因果解码器在经由**交叉注意力**读取 $\mathbf{H}_{\text{enc}}$ 的同时生成 $\mathbf{Y}_{\text{tgt}}$（2017 年的 Transformer、T5、Whisper）。
:::

::: {.col .fig}
@fig:mdl-transformers-three-wirings
:::
:::
:::

::: {.slide title="双向编码器去掉因果掩码" only="pytorch"}
[编码器实现]{.kicker}

去掉 `d2l.TransformerBlock` 的三角掩码，因果栈就变成 `TransformerEncoder`，把一个 $(B, n)$ 的词元 ID 批量映射为 $\mathbb{R}^{B \times n \times d}$ 中的双向上下文表示：

```{.python #encoders-decoders-exercises-1}
def forward(self, X, mask=None):          # X: (batch, n) token ids
    H = self.token_emb(X) + self.pos_emb(
        torch.arange(X.shape[1], device=X.device))
    for blk in self.blks:                 # Pre-norm d2l.TransformerBlock stack
        H = blk(H, mask)                  # mask=None -> all tokens attend to all
    return self.norm(H)                   # (batch, n, d) bidirectional embeddings
```

::: {.d2l-note}
每个输出向量 $\mathbf{h}_i^{(L)} \in \mathbb{R}^d$ 都从位置 $i$ 的视角概括整个序列；跨位置汇聚（pooling）（均值汇聚，或读取下标 0）为每篇文档产生一个固定宽度的嵌入。
:::
:::

::: {.slide title="双向编码器去掉因果掩码" only="jax"}
[编码器实现]{.kicker}

去掉 `d2l.TransformerBlock` 的三角掩码，因果栈就变成 `TransformerEncoder`，把一个 $(B, n)$ 的词元 ID 批量映射为 $\mathbb{R}^{B \times n \times d}$ 中的双向上下文表示：

```{.python #encoders-decoders-exercises-2}
def __call__(self, X, mask=None):         # X: (batch, n) token ids
    H = self.token_emb(X) + self.pos_emb(jnp.arange(X.shape[1]))
    for blk in self.blks:                 # Pre-norm d2l.TransformerBlock stack
        H = blk(H, mask)                  # mask=None -> all tokens attend to all
    return self.norm(H)                   # (batch, n, d) bidirectional embeddings
```

::: {.d2l-note}
每个输出向量 $\mathbf{h}_i^{(L)} \in \mathbb{R}^d$ 都从位置 $i$ 的视角概括整个序列；跨位置汇聚（均值汇聚，或读取下标 0）为每篇文档产生一个固定宽度的嵌入。
:::
:::

::: {.slide title="陷阱：编码器为何不能用下一词元损失来训练"}
[信息泄漏隐患]{.kicker}

::: {.cols .vc}
::: {.col}
- **第 1 层直接泄漏：**查询 $t$ 直接关注键 $t+1$，把目标嵌入 $\mathbf{e}_{x_{t+1}}$ 复制进 $\mathbf{h}_t^{(1)}$。
- **第 2 层多跳泄漏：**即使 $(t, t+1)$ 被掩掉，第 2 层的查询 $t$ 仍会关注位置 $t+2$（或 $t-1$），而该位置已在第 1 层读到了 $x_{t+1}$。
- **规则：**任何目标词元 $x_i$（$i \in \mathcal{M}$）都必须在第 1 层之前，于输入中被替换为 `<mask>`。
:::

::: {.col .fig .big}
@fig:ch11-tf-enc-multihop-leakage
:::
:::
:::

::: {.slide title="掩码语言建模（MLM）"}
[双向预训练（pretraining）]{.kicker}

**BERT**（Devlin 等人，2018）提出的**掩码语言建模**以概率 $p = 0.15$ 抽样位置的随机子集 $\mathcal{M} \subset \{1, \dots, n\}$，在 $\tilde{\mathbf{x}}$ 中把每个 $x_i$（$i \in \mathcal{M}$）替换为专用的 `<mask>` 词元 ID，并且*只*在被掩码子集 $\mathcal{M}$ 上计算交叉熵：

$$\mathcal{L}_{\mathrm{MLM}}(\boldsymbol{\theta}) = -\frac{1}{|\mathcal{M}|} \sum_{i \in \mathcal{M}} \log P_{\boldsymbol{\theta}}(x_i \mid \tilde{\mathbf{x}})$$

@!encoders-decoders-the-masked-token-objective

- **标签（label）掩码（`-100`）：**未掩码位置（$i \notin \mathcal{M}$，占词元的 $85\%$）的目标标签为 `-100`，使它们贡献上下文，而不向损失加入平凡的复制项。
- **样本效率权衡：**每个训练窗口只监督其词元的 $15\%$（$64$ 个中约 $10$ 个字节），而因果 GPT 监督词元的 $100\%$。
:::

::: {.slide title="跨窗口位置的 U 形损失曲线"}
[双侧上下文的价值]{.kicker}

在窗口位置 $t \in \{0, \dots, 63\}$ 上评估我们训练好的 4 块字节级 `MaskedLM`，与因果模型单调下降的曲线形成鲜明对比：

@!encoders-decoders-what-the-second-side-is-worth-1

- **对称的浴盆（U 形）轮廓：**内部位置（$t \in [16, 47]$）同时享有左右上下文，达到平坦的平均损失 **$\approx 1.55\text{ nats/byte}$**（精确字节准确率 $\approx 53\%$）。
- **$t = 0$ 与 $t = 63$ 处的边缘惩罚：**在上下文一侧被截断的两个窗口边界，损失跳到 **$2.36\text{--}2.44\text{ nats/byte}$**——这量化了拥有上下文另一侧所带来的 $\sim 0.85\text{-nat}$ 优势。
:::

::: {.slide title="右侧上下文如何消解含糊的空缺"}
[定性探查]{.kicker}

::: {.cols .vc}
::: {.col}
- 在 `'Homarus gammarus , known as the European lobster'` 中逐个掩码字节，可以看出双向注意力如何融合左右两侧的拼写约束：
- 在位置 28（`known as _he European`），编码器把 $96\text{--}97\%$ 的概率赋给 `'t'`；在位置 22（`kno_n as`），它把 $47\text{--}66\%$ 赋给 `'w'`。
:::

::: {.col .fig}
@fig:ch11-tf-enc-bathtub-curve
:::
:::
:::

::: {.slide title="右侧上下文如何消解含糊的空缺（续）"}
[定性探查]{.kicker}

该探查每次掩码一个字节，并打印编码器对它的前三个猜测：

@encoders-decoders-what-the-second-side-is-worth-2
:::

::: {.slide title="序列到序列对齐：字符串反转"}
[编码器–解码器基准]{.kicker}

::: {.cols .vc}
::: {.col}
- **教师强制（teacher forcing）的解码器输入（`dec_in`）：**前置 `<bos>`（`id = 16`），并把反转后的目标右移一格：`dec_in` $= (\texttt{<bos>}, x_T, \dots, x_2)$ 预测 `tgt` $= (x_T, \dots, x_1)$。
- **精确的真值对齐：**要发出目标位置 $t$，解码器必须沿**反对角线** $(t, T - 1 - t)$ 取回位置 $T - 1 - t$ 处的源词元（也就是 $x_{T - t}$）。
:::

::: {.col .fig}
@fig:ch11-tf-enc-string-reversal
:::
:::
:::

::: {.slide title="序列到序列对齐：字符串反转（续）"}
[编码器–解码器基准]{.kicker}

抽样一个批量，会构造出源、作为目标的反转串，以及移位后的解码器输入：

@encoders-decoders-a-task-whose-alignment-we-know
:::

::: {.slide title="解码器块：加入交叉注意力子层"}
[解码器块结构]{.kicker}

::: {.cols .vc}
::: {.col}
- 每个 `DecoderBlock` 在给定已编码源 $\mathbf{H}_{\text{enc}} \in \mathbb{R}^{B \times T_{\text{src}} \times d}$ 时，对目标流 $\mathbf{X} \in \mathbb{R}^{B \times T_{\text{dec}} \times d}$ 包含**三个**前置归一化（pre-norm）残差连接（residual connection）子层：
  $$\mathbf{U} = \mathbf{X} + \mathrm{SelfAttn}_{\mathrm{causal}}(\mathrm{Norm}_1(\mathbf{X}))$$
  $$\mathbf{V} = \mathbf{U} + \mathrm{CrossAttn}(\mathrm{Norm}_2(\mathbf{U}), \mathbf{H}_{\mathrm{enc}}, \mathbf{H}_{\mathrm{enc}})$$
  $$\mathbf{Y} = \mathbf{V} + \mathrm{FFN}(\mathrm{Norm}_3(\mathbf{V}))$$
:::

::: {.col .fig}
@fig:ch11-tf-enc-decoder-block
:::
:::
:::

::: {.slide title="用代码实现 DecoderBlock" only="pytorch"}
[实现]{.kicker}

注意，`self_attention` 对目标前缀施加因果掩码，而 `cross_attention` 关注整个已编码源 `enc`（只使用可选的源填充掩码 `cross_mask`）：

```{.python #encoders-decoders-exercises-3}
def forward(self, X, enc, mask=None, cross_mask=None):
    if mask is None:                      # Causal mask for target self-attention
        mask = d2l.causal_mask(X.shape[1], device=X.device)
    Y = self.norm1(X)
    X = X + self.self_attention(Y, Y, Y, mask)
    X = X + self.cross_attention(self.norm2(X), enc, enc, cross_mask)
    return X + self.ffn(self.norm3(X))
```

::: {.d2l-note}
在自回归推理期间，`enc = self.encoder(src)` 及其交叉注意力的键–值投影只依赖于源序列，因此可以**每个提示计算一次**并缓存（我们的 `reverse` 为求简单在每一步重算它们；只有编码器运行一次）。
:::
:::

::: {.slide title="用代码实现 DecoderBlock" only="jax"}
[实现]{.kicker}

注意，`self_attention` 对目标前缀施加因果掩码，而 `cross_attention` 关注整个已编码源 `enc`（只使用可选的源填充掩码 `cross_mask`）：

```{.python #encoders-decoders-exercises-4}
def __call__(self, X, enc, mask=None, cross_mask=None):
    if mask is None:                      # Causal mask for target self-attention
        mask = d2l.causal_mask(X.shape[1])
    Y = self.norm1(X)
    X = X + self.self_attention(Y, Y, Y, mask)
    X = X + self.cross_attention(self.norm2(X), enc, enc, cross_mask)
    return X + self.ffn(self.norm3(X))
```

::: {.d2l-note}
在自回归推理期间，`enc = self.encoder(src)` 及其交叉注意力的键–值投影只依赖于源序列，因此可以**每个提示计算一次**并缓存（我们的 `reverse` 为求简单在每一步重算它们；只有编码器运行一次）。
:::
:::

::: {.slide title="字符串反转上的训练与贪心解码"}
[端到端（end-to-end）序列到序列]{.kicker}

在每批 $128$ 条全新随机字符串上训练一个 1 块的 `EncoderDecoder`，在 $300$ 步内把交叉熵从 $\ln 16 \approx 2.77\text{ nats}$ 降到 $0.002\text{ nats}$，并在 $1{,}000$ 条未见测试字符串上达到 $100\%$ 的精确字符串匹配：

@!encoders-decoders-training-and-decoding-1

@!encoders-decoders-training-and-decoding-2
:::

::: {.slide title="在三个注意力层上组合掩码"}
[掩码规则]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 编码器自注意力 $(S \times S)$：**源填充掩码（$j < s_b$）。
- **2. 解码器自注意力 $(T_{\text{dec}} \times T_{\text{dec}})$：**因果下三角 $\land$ 目标填充掩码。
- **3. 交叉注意力 $(T_{\text{dec}} \times S)$：**源填充掩码**仅此一种**——绝不要对交叉注意力施加因果掩码，因为目标词元 $t = 0$ 必须立刻读取源词元 $S - 1$。
:::

::: {.col .fig .big}
@fig:ch11-tf-enc-three-masks
:::
:::
:::

::: {.slide title="陷阱：交叉注意力权重表示的是归因吗？"}
[可解释性陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **没有编码器自注意力（`without`，右侧热图）：**编码器槽位 $j$ 只保存词元 $x_j$，因此交叉注意力被强制落到精确的反对角线 $(t, T-1-t)$ 上（占行的 $100\%$）。
- **有编码器自注意力（`with`，左侧热图）：**两个模型都达到 $99.9\text{--}100\%$ 的反转准确率，但交叉注意力与反对角线对齐的行可以少到 $15\%\text{--}17\%$，因为编码器的自注意力层已经能够跨位置置换或折叠词元。
:::

::: {.col .fig}
@!encoders-decoders-reading-the-alignment
:::
:::
:::

::: {.slide title="交叉注意力作为固定大小的潜变量瓶颈"}
[Perceiver 架构]{.kicker}

::: {.cols .vc}
::: {.col}
- **把计算与输入长度 $N$ 解耦：**在 `CrossAttn` 中，输出序列长度等于**查询的数量 $M$**，而不是**键/值的数量 $N$**。
- **Perceiver（Jaegle 等人，2021）：**用 $M \ll N$ 个学得的潜变量查询向量 $\mathbf{Z}_0 \in \mathbb{R}^{M \times d}$，以 **$O(M N d)$** 的时间对 $N$ 个词元的输入做交叉注意力，再以 **$O(L M^2 d)$** 的时间在这个较短的潜变量数组上运行 $L$ 个自注意力块——从而消除 $O(L N^2 d)$ 的瓶颈。
:::

::: {.col .fig}
@fig:mdl-transformers-latent-bottleneck
:::
:::
:::

::: {.slide title="用十行实现 PerceiverEncoder" only="pytorch"}
[潜变量瓶颈代码]{.kicker}

::: {.cols .vc}
::: {.col}
```{.python #encoders-decoders-exercises-5}
def forward(self, X):
    Z = self.latents.expand(X.shape[0], -1, -1)
    Z = Z + self.cross_attention(
        self.norm_q(Z), X, X)   # O(M * N) read
    for blk in self.blks:
        Z = blk(Z)              # O(M^2) blocks
    return self.norm(Z)
```
:::

::: {.col .fig}
@fig:ch11-tf-enc-perceiver-flow
:::
:::
:::

::: {.slide title="用十行实现 PerceiverEncoder" only="jax"}
[潜变量瓶颈代码]{.kicker}

::: {.cols .vc}
::: {.col}
```{.python #encoders-decoders-exercises-6}
def __call__(self, X):
    Z = jnp.broadcast_to(self.latents[...],
        (X.shape[0],) + self.latents.shape)
    Z = Z + self.cross_attention(
        self.norm_q(Z), X, X)   # O(M * N) read
    for blk in self.blks:
        Z = blk(Z)              # O(M^2) blocks
    return self.norm(Z)
```
:::

::: {.col .fig}
@fig:ch11-tf-enc-perceiver-flow
:::
:::
:::

::: {.slide title="现代系统中如何在三种接线之间选择"}
[架构决策指南]{.kicker}

::: {.cols .vc}
::: {.col}
- **仅编码器：**单次并行前向中的完整双侧上下文（嵌入、重排序器、ViT）。
- **仅解码器：**每次前向用一个统一栈和键值缓存，对 $100\%$ 的词元计算得分（通用大语言模型（large language model, LLM）、代码、对话）。
- **编码器–解码器：**把长源信号编码一次，并经由交叉注意力解码紧凑目标（Whisper 语音到文本、Perceiver 重采样器）。
:::

::: {.col .fig .big}
@fig:ch11-tf-enc-wiring-decision
:::
:::
:::

::: {.slide title="概念检查：掩码、复杂度与接线选择"}
[检查你的理解]{.kicker}

请把下面三个架构问题想清楚：

1. **Perceiver 的得分数量：**假设一段音频或图像数组有 $N = 8{,}192$ 个词元，`PerceiverEncoder` 使用 $M = 64$ 个学得的潜变量和 $L = 6$ 个潜变量自注意力块。请比较 Perceiver 与一个 6 层全自注意力编码器中，每个注意力头的注意力得分对数量。
2. **交叉注意力缓存：**在从长度 $T_{\text{src}} = 1{,}000$ 的已编码源自回归解码 $T_{\text{dec}} = 100$ 个目标词元期间，交叉注意力的键投影与值投影 $\mathbf{H}_{\text{enc}}\mathbf{W}_k, \mathbf{H}_{\text{enc}}\mathbf{W}_v$ 要计算多少次？
3. **架构选择：**你需要把 $50\text{ million}$ 条产品描述嵌入为 $768$ 维向量，以便做最近邻搜索。你选择哪种接线，为什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **全编码器：**$6 \times 8192^2 \approx \mathbf{4.03 \times 10^8}$ 个得分对/头。**Perceiver：**$64 \times 8192 + 6 \times 64^2 = 524{,}288 + 24{,}576 \approx \mathbf{5.49 \times 10^5}$ 个得分对/头（**少 $734\times$**）。
2. **一次**，若在编码器刚结束时就缓存，因为目标词元生成过程中 $\mathbf{H}_{\text{enc}}$ 从不改变（像我们的 `reverse` 这样的朴素循环会在每一步重算它们）。
3. **仅编码器：**每个词元都受益于完整的双向上下文，并且每条描述在单次并行前向中完成嵌入，没有自回归解码循环。
:::
:::

::: {.slide title="小结：编码器、解码器与交叉注意力"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **双向编码器 + 掩码语言建模：**未加掩码的自注意力读取完整的左右上下文；把 $15\%$ 的词元替换为 `<mask>` 可以防止目标泄漏。
- **交叉注意力：**桥接分开的源栈与目标栈（$\mathbf{Q}$ 来自目标，$\mathbf{K}, \mathbf{V}$ 来自 $\mathbf{H}_{\text{enc}}$）。
- **Perceiver 潜变量瓶颈：**$M \ll N$ 个学得的查询把注意力代价从 $O(L N^2 d)$ 降到 $O(M N d + L M^2 d)$。
:::

::: {.col .fig .big}
@fig:ch11-tf-enc-summary
:::
:::
:::
