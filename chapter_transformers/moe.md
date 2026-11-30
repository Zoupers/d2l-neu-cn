# 混合专家（Mixture of Experts, MoE）
:label:`sec_moe`

在稠密（dense） Transformer（:numref:`sec_scaling-laws`）中，每个词元（token）都会用到每一个参数（parameter）：模型容量 $N \approx 12 L d^2$ 加倍，训练（training）代价（每个词元 $6 N$ 浮点运算次数（FLOPs））随之加倍，推理（inference）计算量（每个词元 $2 N$ 浮点运算次数）也加倍。能否在不增加每个词元所执行的激活参数（active parameters） $N_{\textrm{active}}$ 的前提下，增大模型所存储的参数容量 $N_{\textrm{total}}$？

回顾 :numref:`sec_transformer-block` 可知，前馈网络（feed-forward network, FFN）占一个稠密 Transformer 块（Transformer block）全部参数的三分之二（$12 d^2$ 中的 $8 d^2$），并且对每个词元向量 $\mathbf{x} \in \mathbb{R}^d$ **逐位置（position-wise）**地独立作用。**稀疏（sparse）混合专家**层（layer） :cite:`Jacobs.Jordan.Nowlan.ea.1991,Shazeer.Mirhoseini.Maziarz.ea.2017,Lepikhin.Lee.Xu.ea.2021,fedus2022switch` 利用了这种独立性（:numref:`fig_moe-layer`）：它把一个块里单独的前馈网络换成一组 $E$ 个并行的前馈网络**专家（expert）** $\{\textrm{FFN}_1, \dots, \textrm{FFN}_E\}$，并用一个轻量的线性**路由器（router）** $\mathbf{W}_r \in \mathbb{R}^{d \times E}$，只把每个词元 $\mathbf{x}$ 分发给它的 top-$k$ 个专家（$1 \le k \ll E$）。

```{.python .input #moe-mixture-of-experts}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #moe-mixture-of-experts}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 条件计算：存储参数与激活参数（Conditional Computation: Stored vs. Active Parameters）
:label:`subsec_moe-conditional`

在一个 $L$ 层的混合专家 Transformer 中，每个块有注意力（attention）参数 $P_{\textrm{attn}}$、$E$ 个中间宽度为 $w$ 的被路由 SwiGLU 专家（每个专家 $P_{\textrm{exp}} = 3 d w$ 个参数），以及 $E_{\textrm{shared}}$ 个始终激活的共享专家（shared expert） :cite:`Dai.Deng.Zhao.ea.2024`。全部 $E + E_{\textrm{shared}}$ 个专家都必须存入内存（$N_{\textrm{total}}$），但每个词元只执行 $k + E_{\textrm{shared}}$ 个专家（$N_{\textrm{active}}$）：

```{.python .input #moe-conditional-computation}
%%tab pytorch, jax
def moe_accounting(name, d, width, num_experts, num_active, num_layers,
                   shared=0, unit=1e9):
    """Expert parameters stored, and expert and router parameters active
    per token, in a stack of SwiGLU expert layers."""
    per_expert = 3 * d * width          # SwiGLU: three d x width matrices
    store = num_layers * (num_experts + shared) * per_expert
    active = num_layers * ((num_active + shared) * per_expert
                           + d * num_experts)      # + the router
    tag = 'B' if unit == 1e9 else 'M'
    print(f'{name:>12}: {store/unit:5.3g}{tag} in experts, '
          f'{active/unit:5.3g}{tag} active per token, '
          f'ratio {store/active:4.1f}x')
    return store, active

moe_accounting('ours', 128, 341, 8, 1, 2, unit=1e6)
moe_accounting('DeepSeek-V3', 7168, 2048, 256, 8, 58, shared=1)
store, active = moe_accounting('Mixtral 8x7B', 4096, 14336, 8, 2, 32)
attn = 32 * (2 * 4096 * 4096 + 2 * 4096 * 1024)  # GQA: 32 Q, 8 KV heads
emb = 2 * 32000 * 4096                           # embedding + output head
print(f'{"":>12}  with attention and embeddings: '
      f'{(store + attn + emb)/1e9:.1f}B stored, '
      f'{(active + attn + emb)/1e9:.1f}B active')
```

注意 $N_{\textrm{total}}$ 与 $N_{\textrm{active}}$ 支配着不同的系统资源：

- **每词元浮点运算次数（训练与预填充（prefill））**与 **$N_{\textrm{active}}$** 成比例（$C_{\textrm{train}} \approx 6 N_{\textrm{active}} D$）。
- **显存（VRAM）容量**与 **$N_{\textrm{total}}$** 成比例，因为全部 $E$ 个专家都必须驻留在设备内存中。
- **成批解码（decode）带宽：**当批量（batch）大小 $B = 1$ 时，一个词元只从高带宽显存（high-bandwidth memory, HBM）中读出 $k$ 个专家（$N_{\textrm{active}}$ 个权重（weight）字节）。然而在一批 $B$ 个词元中，不同词元会激活不同的专家：一旦 $B \gg E / k$，几乎全部 $E$ 个专家都会被该批量里的至少一个词元触及，因此每个解码步都会从高带宽显存中读出将近 **$N_{\textrm{total}}$** 的权重字节，同时执行 $2 B N_{\textrm{active}}$ 浮点运算次数。

## 混合专家层（A Mixture-of-Experts Layer）

### Top-$k$ 路由（Top-k Routing）

对每个词元 $\mathbf{x} \in \mathbb{R}^d$，路由器计算概率 $\mathbf{p}(\mathbf{x}) = \textrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$，选出由 $k$ 个得分（score）最高的专家组成的集合 $T(\mathbf{x}) \subset \{1, \dots, E\}$，把它们的原始概率保留为权重，$g_e(\mathbf{x}) = p_e(\mathbf{x})$（若在 $T(\mathbf{x})$ 上重新归一化，top-1 路由器就得不到梯度（gradient）；练习 :exref:`ex_moe-router-gradient`），并形成加权和：

$$
\textrm{MoE}(\mathbf{x}) \;=\; \sum_{e \in T(\mathbf{x})} g_e(\mathbf{x}) \, \textrm{FFN}_e(\mathbf{x}).
$$
:eqlabel:`eq_moe-layer`

![混合专家层有八个专家，每个词元激活其中两个。路由器为每一个专家打分。概率最高的两个专家会运行，它们的输出按各自的概率加权后相加。其余六个专家被存储起来，但对这个词元不做任何工作。](../img/mdl-transformers-moe.svg)
:label:`fig_moe-layer`

### 把词元分发到固定容量的专家缓冲区（Dispatching Tokens to Fixed-Capacity Expert Buffers）

在编译或分布式训练中，每个专家 $e \in \{1, \dots, E\}$ 会为一个含 $n$ 个词元的批量预先分配容量为 $S = \lceil \gamma \cdot n k / E \rceil$ 个槽位的固定缓冲区，其中 $n k / E$ 是每个专家在完美均衡时的负载，$\gamma \ge 1$ 是**容量因子（capacity factor）**（$\gamma = E$ 会令 $S = n k$，从而关闭丢弃）。如果以专家 $e$ 为目标的词元–专家分配超过 $S$ 个，多余的分配会被**丢弃**（对 :eqref:`eq_moe-layer` 的贡献为零，于是这些词元只通过周围块的残差连接（residual connection））。:numref:`fig_mdl-transformers-moe-capacity` 跟随六个词元走完这一分发过程。

![把六个词元分发给四个专家，每个词元取 top-2，容量因子 $\gamma = 1.25$，因此每个专家有 $S = 4$ 个槽位。分配按词元顺序在每个专家处排队。分给专家 1 的第五个和第六个分配落在其 $S$ 个槽位之外而被丢弃，因此词元 5 和词元 6 只得到它们的第二名专家。若一个词元的全部分配都被丢弃，它就只保留自己的残差。](../img/mdl-transformers-moe-capacity.svg)
:label:`fig_mdl-transformers-moe-capacity`

`MoELayer` 实现了路由器、向 $S$ 个槽位的缓冲区所作的分发，以及丢弃规则：

```{.python .input #moe-a-mixture-of-experts-layer-1}
%%tab pytorch
class MoELayer(nn.Module):
    """Token-choice top-k mixture of SwiGLU d2l.FeedForward experts, each
    with a buffer of S = capacity_factor * n k / E slots for n tokens."""
    def __init__(self, num_hiddens, num_experts, num_active,
                 capacity_factor=1.25):
        super().__init__()
        self.num_experts, self.num_active = num_experts, num_active
        self.capacity_factor = capacity_factor
        self.router = nn.Linear(num_hiddens, num_experts, bias=False)
        self.experts = nn.ModuleList([d2l.FeedForward(num_hiddens)
                                      for _ in range(num_experts)])
        # Added to the probabilities for the selection only; zero until a
        # balancing method moves it
        self.register_buffer('expert_bias', torch.zeros(num_experts))
        # Assignments per expert, dropped or not, and the dropped ones,
        # counted by record() until reset_stats()
        self.register_buffer('load', torch.zeros(num_experts))
        self.register_buffer('dropped', torch.zeros(()))

    def forward(self, X):
        x = X.reshape(-1, X.shape[-1])                 # (n, d): the tokens
        (n, d), E, k = x.shape, self.num_experts, self.num_active
        S = math.ceil(self.capacity_factor * n * k / E)  # slots per expert
        P = F.softmax(self.router(x), -1)              # (n, E)
        idx = (P + self.expert_bias).topk(k).indices   # (n, k)
        e = idx.flatten()                              # expert of each pair
        onehot = F.one_hot(e, E)                       # (n k, E)
        rank = (onehot.cumsum(0) * onehot).sum(1) - 1  # place in its queue
        slot = torch.where(rank < S, e * S + rank, E * S)  # E S: dropped
        buf = x.new_zeros(E * S + 1, d)                # + an overflow row
        buf[slot] = x.repeat_interleave(k, 0)
        Y = self.run_experts(buf[:-1].reshape(E, S, d)).reshape(E * S, d)
        Y = torch.cat([Y, Y.new_zeros(1, d)])[slot]    # dropped: zeros
        weights = P.gather(-1, idx)                    # (n, k): the p_i
        out = (weights[..., None] * Y.reshape(n, k, d)).sum(1)
        self.record(onehot.sum(0), (rank >= S).sum(), P)
        return out.reshape(X.shape)

    def run_experts(self, H):
        """Each expert's SwiGLU on its own buffer: (E, S, d) -> (E, S, d)."""
        W = lambda name: torch.stack(  # (E, d_in, d_out): one per expert
            [getattr(e, name).weight for e in self.experts]).mT
        return (F.silu(H @ W('W_g')) * (H @ W('W_1'))) @ W('W_2')

    def record(self, counts, num_dropped, P):
        """Add a batch's assignments per expert and drops to the totals,
        and keep its balancing loss, a measure of imbalance."""
        self.load += counts
        self.dropped += num_dropped
        f = counts / counts.sum()                      # this batch's shares
        self.aux_loss = self.num_experts * (f * P.mean(0)).sum()

    def reset_stats(self):
        self.load.zero_()
        self.dropped.zero_()
```

```{.python .input #moe-a-mixture-of-experts-layer-1}
%%tab jax
class MoELayer(nnx.Module):
    """Token-choice top-k mixture of SwiGLU d2l.FeedForward experts, each
    with a buffer of S = capacity_factor * n k / E slots for n tokens."""
    def __init__(self, num_hiddens, num_experts, num_active,
                 capacity_factor=1.25, *, rngs):
        self.num_experts, self.num_active = num_experts, num_active
        self.capacity_factor = capacity_factor
        self.router = d2l.Linear(num_hiddens, num_experts, use_bias=False,
                                 rngs=rngs)
        self.experts = nnx.List([d2l.FeedForward(num_hiddens, rngs=rngs)
                                 for _ in range(num_experts)])
        # Added to the probabilities for the selection only; zero until a
        # balancing method moves it
        self.expert_bias = nnx.Variable(jnp.zeros(num_experts))
        # Assignments per expert, dropped or not, and the dropped ones,
        # counted by record() until reset_stats(); the last batch's
        # balancing loss
        self.load = nnx.Variable(jnp.zeros(num_experts))
        self.dropped = nnx.Variable(jnp.zeros(()))
        self.aux_loss = nnx.Variable(jnp.zeros(()))

    def __call__(self, X):
        x = X.reshape(-1, X.shape[-1])                 # (n, d): the tokens
        (n, d), E, k = x.shape, self.num_experts, self.num_active
        S = math.ceil(self.capacity_factor * n * k / E)  # slots per expert
        P = jax.nn.softmax(self.router(x), -1)         # (n, E)
        _, idx = jax.lax.top_k(P + self.expert_bias[...], k)  # (n, k)
        e = idx.ravel()                                # expert of each pair
        onehot = jax.nn.one_hot(e, E, dtype=jnp.int32)  # (n k, E)
        rank = (onehot.cumsum(0) * onehot).sum(1) - 1  # place in its queue
        slot = jnp.where(rank < S, e * S + rank, E * S)  # E S: dropped
        buf = jnp.zeros((E * S, d), x.dtype).at[slot].set(
            jnp.repeat(x, k, 0), mode='drop')
        Y = self.run_experts(buf.reshape(E, S, d)).reshape(E * S, d)
        Y = Y.at[slot].get(mode='fill', fill_value=0)  # dropped: zeros
        weights = jnp.take_along_axis(P, idx, -1)      # (n, k): the p_i
        out = (weights[..., None] * Y.reshape(n, k, d)).sum(1)
        self.record(onehot.sum(0), (rank >= S).sum(), P)
        return out.reshape(X.shape)

    def run_experts(self, H):
        """Each expert's SwiGLU on its own buffer: (E, S, d) -> (E, S, d)."""
        W = lambda name: jnp.stack(  # (E, d_in, d_out): one per expert
            [getattr(e, name).kernel[...] for e in self.experts])
        return (jax.nn.silu(H @ W('W_g')) * (H @ W('W_1'))) @ W('W_2')

    def record(self, counts, num_dropped, P):
        """Add a batch's assignments per expert and drops to the totals,
        and keep its balancing loss, a measure of imbalance."""
        self.load[...] += counts
        self.dropped[...] += num_dropped
        f = counts / counts.sum()                      # this batch's shares
        self.aux_loss[...] = self.num_experts * (f * P.mean(0)).sum()

    def reset_stats(self):
        self.load[...] = jnp.zeros_like(self.load[...])
        self.dropped[...] = jnp.zeros(())
```

两个小工具 `moe_layers(model)` 与 `active_params(model)` 会收集网络中的全部 `MoELayer` 子模块，并统计单个词元的前向传播里有多少参数参与计算（专家组中的 $k / E$，再加上全部共享参数）：

```{.python .input #moe-dispatching-tokens-to-experts-1}
%%tab pytorch
def moe_layers(model):
    """The MoELayer modules of a model."""
    return [m for m in model.modules() if isinstance(m, MoELayer)]

def active_params(model):
    """Parameters used per token: all but the unselected experts."""
    return d2l.num_params(model) - sum(
        d2l.num_params(l.experts) * (l.num_experts - l.num_active)
        // l.num_experts for l in moe_layers(model))
```

```{.python .input #moe-dispatching-tokens-to-experts-1}
%%tab jax
def moe_layers(model):
    """The MoELayer modules of a model."""
    return [m for _, m in nnx.iter_graph(model) if isinstance(m, MoELayer)]

def active_params(model):
    """Parameters used per token: all but the unselected experts."""
    return d2l.num_params(model) - sum(
        d2l.num_params(l.experts) * (l.num_experts - l.num_active)
        // l.num_experts for l in moe_layers(model))
```

由于 `d2l.TransformerBlock`（:numref:`sec_transformer-block`）接受 `ffn_factory` 钩子，把稠密前馈网络替换成 8 专家、Top-2 的 `MoELayer`，只需要传入一个 lambda：

```{.python .input #moe-a-mixture-of-experts-layer-2}
%%tab pytorch
blk = d2l.TransformerBlock(256, num_heads=8,
                           ffn_factory=lambda: MoELayer(256, 8, 2))
X = torch.randn(4, 100, 256)
d2l.check_shape(blk(X), X.shape)  # The expert layer fits into the block
moe = MoELayer(256, num_experts=8, num_active=2)
print(f'{d2l.num_params(moe)} parameters stored, '
      f'{active_params(moe)} active per token')
```

```{.python .input #moe-a-mixture-of-experts-layer-2}
%%tab jax
blk = d2l.TransformerBlock(
    256, num_heads=8, rngs=nnx.Rngs(d2l.get_key()),
    ffn_factory=lambda rngs: MoELayer(256, 8, 2, rngs=rngs))
X = jax.random.normal(d2l.get_key(), (4, 100, 256))
d2l.check_shape(blk(X), X.shape)  # The expert layer fits into the block
moe = MoELayer(256, num_experts=8, num_active=2,
               rngs=nnx.Rngs(d2l.get_key()))
print(f'{d2l.num_params(moe)} parameters stored, '
      f'{active_params(moe)} active per token')
```

## 路由坍缩与负载均衡（Routing Collapse and Load Balancing）

### 不均衡的负载与正反馈（Uneven Load and Positive Feedback）
:label:`subsec_moe-init-load`

即便在初始化时，随机的路由器权重也会把更多词元送给一些专家，而不是另一些。在没有负载均衡（load balancing）机制的训练中，一条**正反馈回路（positive-feedback loop）**会把这种不对称放大成**路由坍缩（routing collapse）** :cite:`Shazeer.Mirhoseini.Maziarz.ea.2017`：第 1 步收到更多词元的那些专家会得到更大的梯度更新，在第 2 步更快地降低语言建模（language modeling）损失（loss），并在第 3 步被 $\nabla_{\mathbf{W}_r}\mathcal{L}$ 奖励以更高的路由器 logit。若不加遏制，这条回路的结局可能是少数专家占据大部分 top-$k$ 槽位，而其余专家收到的词元少到什么也学不会。

### 两种办法：辅助均衡损失与无损失偏置控制器（Auxiliary Balancing Loss vs. Loss-Free Bias Controller）

1. **Switch 辅助负载均衡损失（auxiliary loss）** :cite:`fedus2022switch`：设 $f_e = \frac{1}{n k} \sum_{t=1}^n \mathbb{I}[e \in T(\mathbf{x}_t)]$ 为含 $n$ 个词元的批量中分发给专家 $e$ 的路由槽位所占的经验比例，并设 $\bar{p}_e = \frac{1}{n}\sum_{t=1}^n p_e(\mathbf{x}_t)$ 为分配给专家 $e$ 的路由器概率均值。把 $\alpha \mathcal{L}_{\textrm{aux}}$ 加到训练损失上，其中

   $$
   \mathcal{L}_{\textrm{aux}} \;=\; E \sum_{e=1}^{E} f_e \, \bar{p}_e,
   $$
   :eqlabel:`eq_moe-aux`

   会惩罚负载很重的专家（$f_e$ 很大）上的高概率 $\bar{p}_e$，并在对所有 $e$ 都有 $f_e = 1/E$ 时达到最小值 $\mathcal{L}_{\textrm{aux}} = 1$。

2. **无损失的动态路由器偏置（bias）控制**（:citet:`Wang.Gao.Zeng.ea.2024`，用于 DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024`）：因为 $\nabla \mathcal{L}_{\textrm{aux}}$ 会把词元表示推向均匀路由，即便专门化本可以降低语言建模损失也是如此，所以这种方法不借助辅助梯度来均衡负载（DeepSeek-V3 只在其旁边保留一个非常小的按序列（sequence）均衡损失）。取而代之的是，每个专家维护一个不可微的选择偏置 $b_e$，*只*加在 top-$k$ 选择内部（$T(\mathbf{x}) = \textrm{argtop}_k(\mathbf{p}(\mathbf{x}) + \mathbf{b})$，从而使门控（gating）权重 $g_e(\mathbf{x})$ 保持无偏），并在每一步之后由速率为 $\eta_b$ 的符号控制器更新：

   $$
   b_e \;\leftarrow\; b_e \;+\; \eta_b \, \textrm{sign}\!\left(\frac{1}{E} - f_e\right).
   $$
   :eqlabel:`eq_moe-bias`

### 负载均衡方法的比较（Load-Balancing Methods Compared）
:label:`subsec_moe-balance-comparison`

我们给 `MoELayer` 加上 `balance(rate)`，并在 WikiText-103 上用 800 步比较一个 2 块、字节级 `GPT` 的五种配置（$E = 8, k = 1$，每个专家都是全宽前馈网络，因此这 1 个激活专家等于 1 个稠密前馈网络）：（1）初始化，（2）不做均衡，（3）**冻结路由器**对照（检验坍缩是否需要路由器与专家之间的反馈），（4）Switch 辅助损失（$\alpha = 0.01$），（5）无损失偏置控制（$\eta_b = 10^{-2}$）：

```{.python .input #moe-three-runs-one-budget-1}
%%tab pytorch
@d2l.add_to_class(MoELayer)
@torch.no_grad()  # Not a gradient step
def balance(self, rate):
    """The controller: move each bias one step toward the even load, then
    count the next batch's assignments afresh."""
    self.expert_bias += rate * torch.sign(self.load.mean() - self.load)
    self.load.zero_()

def train_moe_lm(model, data, optimizer, num_steps, aux_weight=0.0,
                 bias_rate=0.0):
    """d2l.train_steps with a balancing loss and the bias controller."""
    device = d2l.try_gpu()
    model.to(device)
    layers, losses = moe_layers(model), []
    for l in layers:
        l.reset_stats()
    while len(losses) < num_steps:
        for X, Y in data.train_dataloader():
            ce = F.cross_entropy(model(X.to(device)).flatten(0, 1),
                                 Y.to(device).flatten())
            optimizer.zero_grad()
            (ce + aux_weight * sum(l.aux_loss for l in layers)).backward()
            optimizer.step()
            for l in layers:
                l.balance(bias_rate)
            losses.append(ce.detach())
            if len(losses) == num_steps:
                return torch.stack(losses).tolist()
```

```{.python .input #moe-three-runs-one-budget-1}
%%tab jax
@d2l.add_to_class(MoELayer)
def balance(self, rate):
    """The controller: move each bias one step toward the even load, then
    count the next batch's assignments afresh."""
    load = self.load[...]
    self.expert_bias[...] += rate * jnp.sign(load.mean() - load)
    self.load[...] = jnp.zeros_like(load)

@nnx.jit  # aux_weight and bias_rate are traced: one compilation for all
def moe_train_step(model, optimizer, X, Y, aux_weight, bias_rate):
    def loss_fn(model):
        ce = optax.softmax_cross_entropy_with_integer_labels(
            model(X), Y).mean()
        aux = sum(l.aux_loss[...] for l in moe_layers(model))
        return ce + aux_weight * aux, ce
    (_, ce), grads = nnx.value_and_grad(loss_fn, has_aux=True)(model)
    optimizer.update(model, grads)
    for l in moe_layers(model):  # The controller: not a gradient step
        l.balance(bias_rate)
    return ce

def train_moe_lm(model, data, optimizer, num_steps, aux_weight=0.0,
                 bias_rate=0.0):
    """d2l.train_steps with a balancing loss and the bias controller."""
    for l in moe_layers(model):
        l.reset_stats()
    losses = []
    while len(losses) < num_steps:
        for X, Y in data.train_dataloader():
            losses.append(moe_train_step(model, optimizer, jnp.asarray(X),
                                         jnp.asarray(Y), aux_weight,
                                         bias_rate))
            if len(losses) == num_steps:
                return [float(l) for l in jax.device_get(losses)]
```

为了在验证集上检查路由是否均衡，`evaluate_moe` 记录验证交叉熵（cross-entropy）、排序后的各专家词元份额，以及被丢弃分配所占的比例；`measure` 则把所配置容量因子下的验证损失，与一个不截断的缓冲区（$S = n k$，丢弃数为零）相比较：

```{.python .input #moe-three-runs-one-budget-2}
%%tab pytorch, jax
def evaluate_moe(model, data):
    """Validation loss; each expert layer's shares of the validation
    tokens, busiest expert first; and the fraction of assignments dropped."""
    layers = moe_layers(model)
    for l in layers:
        l.reset_stats()
    loss = math.log(d2l.lm_perplexity(model, data.val_dataloader()))
    shares = [sorted((l.load / l.load.sum()).tolist(), reverse=True)
              for l in layers]
    dropped = sum(float(l.dropped) for l in layers) / sum(
        float(l.load.sum()) for l in layers)
    return loss, shares, dropped

def measure(model, data):
    """The validation loss, the same with buffers that drop nothing, the
    busiest expert's load in units of the even share, and the fraction
    dropped; and the shares."""
    layers = moe_layers(model)
    val, shares, dropped = evaluate_moe(model, data)
    peak = max(l.num_experts * s[0] for l, s in zip(layers, shares))
    capacity = [l.capacity_factor for l in layers]
    for l in layers:  # S = n k slots: room for every assignment
        l.capacity_factor = l.num_experts
    val_all = evaluate_moe(model, data)[0]
    for l, c in zip(layers, capacity):
        l.capacity_factor = c
    return (val, val_all, peak, dropped), shares
```

接下来我们加载 `WikiText103`，并定义 `small_gpt`：一个宽度 $d = 128$ 的 2 块字节级 `GPT`，当 `capacity_factor=None` 时使用稠密前馈网络，否则使用 8 专家 Top-1 的 `MoELayer`；同时定义 `freeze_router`，供冻结路由器的对照组使用：

```{.python .input #moe-balancing-methods-compared-1}
%%tab pytorch
data = d2l.WikiText103(batch_size=64, num_steps=128)

def small_gpt(vocab_size, capacity_factor=None):
    """Two blocks of width 128; with a capacity factor, each feed-forward
    network becomes eight experts with one active per token."""
    experts = lambda: MoELayer(128, 8, 1, capacity_factor=capacity_factor)
    model = d2l.GPT(vocab_size, num_hiddens=128, num_heads=4, num_blks=2,
                    ffn_factory=None if capacity_factor is None else experts)
    return model.to(d2l.try_gpu())

def freeze_router(model):
    """Keep every router at its initial weights: no gradient, no update."""
    for l in moe_layers(model):
        l.router.weight.requires_grad_(False)
```

```{.python .input #moe-balancing-methods-compared-1}
%%tab jax
data = d2l.WikiText103(batch_size=64, num_steps=128)

def small_gpt(vocab_size, capacity_factor=None):
    """Two blocks of width 128; with a capacity factor, each feed-forward
    network becomes eight experts with one active per token."""
    experts = lambda rngs: MoELayer(128, 8, 1,
                                    capacity_factor=capacity_factor, rngs=rngs)
    return d2l.GPT(vocab_size, num_hiddens=128, num_heads=4, num_blks=2,
                   ffn_factory=None if capacity_factor is None else experts,
                   rngs=nnx.Rngs(d2l.get_key()))

def freeze_router(model):
    """Keep every router at its initial weights: a Variable that is not a
    Param gets no gradient and no update."""
    for l in moe_layers(model):
        l.router.kernel = nnx.Variable(l.router.kernel[...])
```

驱动函数 `balancing_run` 会在选定的均衡方式下，以容量因子 $\gamma = 1.25$ 把一个全新的 `small_gpt` 训练 `num_steps=800` 步，并返回 `measure` 的汇总：

```{.python .input #moe-balancing-methods-compared-2}
%%tab pytorch, jax
def balancing_run(data, num_steps=800, frozen=False, aux_weight=0.0,
                  bias_rate=0.0):
    """Measure a fresh small MoE GPT after num_steps steps of training with
    one balancing setting."""
    model = small_gpt(len(data.vocab), capacity_factor=1.25)
    if frozen:
        freeze_router(model)
    if num_steps:
        optimizer = d2l.LMOptimizer(model, lr=2e-3, num_steps=num_steps,
                                    warmup=100)
        train_moe_lm(model, data, optimizer, num_steps, aux_weight,
                     bias_rate)
    return measure(model, data)
```

对五个均衡组各自运行两个独立的随机种子（seed），即可列出它们的验证损失（含缓冲区丢弃与不含缓冲区丢弃）、专家峰值负载和丢弃率：

```{.python .input #moe-three-runs-one-budget-3}
%%tab pytorch, jax
arms = {'initialization': dict(num_steps=0), 'no balancing': {},
        'frozen router': dict(frozen=True),
        'auxiliary loss': dict(aux_weight=0.01),
        'bias controller': dict(bias_rate=0.01)}
print(f'spaces: {(data.val == ord(" ")).mean():.1%} of the validation bytes')
print(f'{"two runs each":>15}  {"loss":^9}  {"no drops":^9}  '
      f'{"busiest":^9}  {"dropped":^7}')
shares = {}  # The first run's shares
for name, kwargs in arms.items():
    (a, shares[name]), (b, _) = [balancing_run(data, **kwargs)
                                 for _ in range(2)]
    print(f'{name:>15}  {a[0]:.2f} {b[0]:.2f}  {a[1]:.2f} {b[1]:.2f}  '
          f'{a[2]:3.1f}x {b[2]:3.1f}x  {a[3]:3.0%} {b[3]:3.0%}')
```

把两个混合专家层上取平均后、再按大小排列的专家词元份额，对着均匀的 $1/8 = 12.5\%$ 参考线画出来，就可以看出两种均衡机制如何防止路由坍缩：

```{.python .input #moe-three-runs-one-budget-4}
%%tab pytorch, jax
ranks = list(range(1, 9))
mean_shares = [[sum(rank) / len(rank) for rank in zip(*s)]
               for s in shares.values()]  # Mean over the layers
d2l.plot(ranks, mean_shares + [[1 / 8] * 8], 'expert, busiest first',
         'share of tokens', legend=list(shares) + ['even share'],
         fmts=('C7x:', 'C0o-', 'C4v:', 'C1s--', 'C2^-.', 'k-'),
         legend_loc='outside')
```

若不做均衡（`no balancing`），最忙的 3 个专家会拿走全部被路由词元的大约 $70\%$，而最闲的专家几乎什么也拿不到；在容量因子 $\gamma = 1.25$ 下，全部分配中有四分之一到三分之一会被丢弃。冻结路由器（`frozen router`）结束时偏斜稍轻，但全新模型（`initialization`）已经和不做均衡的模型差不多一样一边倒，因此在这个规模上，偏斜的很大一部分来自输入，而不是来自专家学习与路由器更新之间的反馈；每一行只有两次运行，不足以把这两者分开（练习 :exref:`ex_moe-feedback`）。Switch 辅助损失和无损失偏置控制器都能把每个专家维持在理想份额 $1/E = 12.5\%$ 附近（最忙的低于该份额的两倍，并且在 $\gamma = 1.25$ 时最多只有几个百分点被丢弃）。

## 混合专家语言模型（Mixture-of-Experts Language Models）

### 激活参数对齐下的混合专家 GPT 对比稠密 GPT（MoE GPT vs. Dense GPT at Matched Active Parameters）
:label:`subsec_moe-gpt`

把我们均衡后的 8 专家 Top-1 混合专家 GPT（$N_{\textrm{active}} = 0.43\textrm{M}$，$N_{\textrm{total}} = 2.26\textrm{M}$）与一个**激活参数和每词元浮点运算次数都完全相同**的稠密 GPT（$N_{\textrm{active}} = N_{\textrm{total}} = 0.43\textrm{M}$）放在一起，在 WikiText-103 上比较 6,000 个训练步，就可以展示稀疏条件容量的等浮点运算（IsoFLOP）优势：

```{.python .input #moe-a-mixture-of-experts-gpt-1}
%%tab pytorch, jax
capacity = {'dense': None, 'MoE': 2}  # The dense model has no buffers
models = {name: small_gpt(len(data.vocab), capacity_factor=c)
          for name, c in capacity.items()}
for name, model in models.items():
    print(f'{name:>5}: {d2l.num_params(model) / 1e6:5.2f}M parameters, '
          f'{active_params(model) / 1e6:.2f}M active per token')
```

在 Switch 辅助损失（$\alpha = 0.01$）下对两个模型各做两次独立运行，训练 $6{,}000$ 步，并且每 $250$ 步评估一次验证损失，就可以追踪稀疏模型在何时超过稠密基线（baseline）：

```{.python .input #moe-a-mixture-of-experts-gpt}
%%tab pytorch, jax
num_steps, every = 6000, 250
curves = {name: [] for name in capacity}  # Validation loss every 250 steps
for run in range(2):
    for name, c in capacity.items():  # Dense first, then MoE
        model = small_gpt(len(data.vocab), capacity_factor=c)
        optimizer = d2l.LMOptimizer(model, lr=2e-3, num_steps=num_steps,
                                    warmup=100)
        curve = []
        for _ in range(num_steps // every):  # Dense: no aux loss to add
            train_moe_lm(model, data, optimizer, every, aux_weight=0.01)
            curve.append(
                math.log(d2l.lm_perplexity(model, data.val_dataloader())))
        curves[name].append(curve)
    dense, moe = curves['dense'][-1], curves['MoE'][-1]
    ahead = next((every * (i + 1) for i, (m, d) in enumerate(zip(moe, dense))
                  if m < d), None)
    print(f'run {run + 1}: dense {dense[-1]:.3f}, MoE {moe[-1]:.3f}; '
          + (f'MoE ahead from step {ahead}, ' if ahead else 'MoE never ahead, ')
          + f'{evaluate_moe(model, data)[2]:.1%} dropped at the end')
d2l.plot(list(range(every, num_steps + 1, every)),
         [curves['dense'][0], curves['MoE'][0]], 'step',
         'validation loss (nats)', legend=['dense', 'MoE'], fmts=('-', '--'))
```

混合专家模型一开始落后于稠密模型，在前 2,000 步之内超过它，并在相同的每词元浮点运算代价下，以大约低 0.05 奈特（nat）的验证交叉熵结束。

### 已发布模型中的细粒度专家与共享专家（Fine-Grained and Shared Experts in Released Models）
:label:`subsec_moe-fine-grained`

近期的前沿混合专家系列（:numref:`tab_moe-experts`）从两个方面改进了 Mixtral 8x7B 那种粗粒度的 8 专家 Top-2 配方（:numref:`fig_moe-fine-grained`）：

1. **细粒度（fine-grained）专家切分：**把 $E$ 个全宽专家中的每一个切成 $m$ 个宽度为 $w / m$ 的专家，并把每个词元路由到这 $m E$ 个专家中的 $m k$ 个，这样存储参数量与激活参数量都保持不变，同时互不相同的激活专家组合数会增加，例如在 $m = 4$ 时从 $\binom{16}{2} = 120$ 增加到 $\binom{64}{8} \approx 4.4 \times 10^9$。已发布的模型走得更远，专家数为 $128$–$256$，其中 $4$–$8$ 个被激活，这也会降低激活比例。
2. **共享专家** :cite:`Dai.Deng.Zhao.ea.2024`：划出 $E_{\textrm{shared}} \ge 1$ 个不经路由、对*每一个*词元都执行的窄专家，让共享专家吸收常见的语法与格式变换，从而使被路由的专家能够专门化，又不必相互重复。

![花费同一批专家参数的三种方式。每个方框是一个专家，宽度与其大小成正比，高亮的专家是为一个词元所选中的那些。上：16 个专家，一个词元使用其中 2 个。中：同样的参数化为 64 个四分之一宽度的专家，一个词元使用其中 8 个。下：其中一个窄专家变成每个词元都使用的共享专家，并且每个词元从其余 63 个中选择 7 个。三行所存储的参数数量，以及每个词元所使用的参数数量，都相同。](../img/mdl-transformers-moe-fine.svg)
:label:`fig_moe-fine-grained`

:已发布混合专家语言模型的路由专家配置。
:label:`tab_moe-experts`

| 模型 | 每层专家数（$E$） | 激活的 $k$ | 专家宽度 / $d$ | 共享专家 | 存储参数 / 激活参数 |
|:--|:--:|--:|--:|:--:|--:|
| Mixtral 8x7B :cite:`Jiang.Sablayrolles.Roux.ea.2024` | 8 | 2 | 3.5 | 无 | 46.7B / 12.9B = 3.6 |
| DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` | 256 | 8 | 0.29 | 1 | 671B / 37B = 18 |
| Qwen3-235B :cite:`Yang.Li.Yang.ea.2025` | 128 | 8 | 0.38 | 无 | 235B / 22B = 11 |
| gpt-oss-120b :cite:`OpenAI.2025` | 128 | 4 | 1.0 | 无 | 117B / 5.1B = 23 |

## 小结

**混合专家**层（:eqref:`eq_moe-layer`）用 $E$ 个被路由的专家前馈网络替换稠密前馈网络，并且每个词元只激活 top $k \ll E$ 的专家，从而把**存储参数 $N_{\textrm{total}}$**（内存容量）与**激活参数 $N_{\textrm{active}}$**（每词元浮点运算次数）解耦。若没有负载均衡，专家利用率会严重偏斜：这种偏斜有很大一部分在初始化时就已经存在，而路由器与专家之间的正反馈可以把它放大成**路由坍缩**；**Switch 辅助损失** $\mathcal{L}_{\textrm{aux}} = E \sum_e f_e \bar{p}_e$（:eqref:`eq_moe-aux`）和**无损失的动态路由器偏置** $b_e \leftarrow b_e + \eta_b \textrm{sign}(1/E - f_e)$（:eqref:`eq_moe-bias`）则都能把专家负载维持在 $1/E$ 附近。在激活参数与训练浮点运算次数都对齐时，均衡的混合专家语言模型能达到比稠密 GPT 更低的验证交叉熵。近期的开放权重（open-weights）混合专家架构（:numref:`tab_moe-experts`）进一步把专家切分成**细粒度**的专家库（$E \in [128, 256], k \in [4, 8]$），以扩大组合式专门化，并且常常同时配有一个始终激活的**共享专家**（:numref:`fig_moe-fine-grained`）。

## 练习

1. **$k = 1$ 与 $k > 1$ 重新归一化下的路由器梯度。**许多混合专家层会把被选中的概率除以它们的和来重新归一化：$g_e(\mathbf{x}) = p_e(\mathbf{x}) / \sum_{j \in T(\mathbf{x})} p_j(\mathbf{x})$。
   1. 证明：若在 $k = 1$ 时也做同样的重新归一化，则 $g_{e^*}(\mathbf{x}) = p_e(\mathbf{x}) / p_e(\mathbf{x}) \equiv 1$ 为常数，因此 $\partial \textrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$，路由器永远收不到任务损失的梯度。
   2. 用代码验证：我们的 `MoELayer` 用原始概率为每个被选中的专家加权，从而避免了这一点（因此 $g_{e^*}(\mathbf{x}) = p_{e^*}(\mathbf{x})$，与 Switch Transformer :cite:`fedus2022switch` 相同）。
   :exlabel:`ex_moe-router-gradient`

2. **Switch 辅助损失的最小值与梯度。**考虑 $\mathcal{L}_{\textrm{aux}} = E \sum_{e=1}^E f_e \bar{p}_e$（:eqref:`eq_moe-aux`），其中 $f_e$ 被当作停止梯度（stop-gradient）的常数，且 $\sum_e \bar{p}_e = 1$。
   1. 对词元 $t$ 的路由器 logit $s_{t,e} = (\mathbf{x}_t \mathbf{W}_r)_e$ 计算 $\partial \mathcal{L}_{\textrm{aux}} / \partial s_{t,e}$，并证明它为零当且仅当所有经验负载都相等（$f_1 = \dots = f_E = 1/E$）。
   2. 借助柯西–施瓦茨（Cauchy--Schwarz）证明：当 $\bar{p}_e = f_e$ 时，$\mathcal{L}_{\textrm{aux}} \ge 1$，等号成立当且仅当 $f_e = 1/E$；并求出在完全的单专家坍缩（$f_1 = \bar{p}_1 = 1$）下它的最大值 $E$。

3. **把正反馈与输入分布偏斜拆开。**在 `balancing_run` 中，于步数 $100, 200, 400, 800$ 比较 `frozen router` 组与 `no balancing`。从全新模型的最忙专家份额出发（在我们的字节级模型里已经大约是三分之一），可训练路由器的最忙专家份额是否比冻结路由器更加远离这一起点，而且种子要多到能够分辨；如果把所有专家的输出投影 `W_2` 都初始化为零，使所有专家在早期步上产生相同的输出，又会发生什么？
   :exlabel:`ex_moe-feedback`

4. **无损失偏置控制器的步长动态。**用 `bias_rate` $\eta_b \in \{10^{-4}, 10^{-3}, 10^{-2}, 10^{-1}\}$ 运行 `balancing_run`，并画出各训练步上的最忙专家份额和验证损失。为什么过大的控制器步长（$\eta_b = 10^{-1}$）会使专家负载在步与步之间振荡？
   :exlabel:`ex_moe-bias-controller`

5. **小数据区间中混合专家的过拟合（overfitting）。**重复 6,000 步的 `dense` 与 `MoE` 比较（:numref:`subsec_moe-gpt`），但把 `data.train` 限制为只有它的前 $65{,}536$ 字节（$64\textrm{ KB}$），使模型把同一段文本过上几百遍。画出 `dense` 与 `MoE` 的训练损失和验证损失：为什么参数量为 $2.26\textrm{M}$ 的混合专家会比参数量为 $0.43\textrm{M}$ 的稠密模型快得多地记住这个小语料，并且更早开始过拟合，尽管两者每个词元使用的浮点运算次数完全相同？
   :exlabel:`ex_moe-data-regime`

6. **固定预算下的共享专家与细粒度。**实现一个 `SharedMoELayer`，它运行 1 个宽度为 $w$ 的始终激活共享专家，再加上 $E$ 个宽度为 $w$ 的被路由专家中的 Top-$k$ 个；并在存储的专家宽度与激活的专家宽度都对齐的条件下（每个块存储 $16 \times 170$、激活 $2 \times 170$），比较 `small_gpt` 内部的三种前馈网络配置：（a）粗粒度 $E = 8, k = 1, w = 340$，（b）中等 $E = 16, k = 2, w = 170$，（c）细粒度加共享 $E_{\textrm{shared}} = 1, E = 15, k = 1, w = 170$。比较它们在 800 步之后的验证损失。
   :exlabel:`ex_moe-granularity`

[讨论](https://d2l.discourse.group/t/36779)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §11.7]{.kicker}

稀疏混合专家 Transformer<br>**存储容量与激活容量 · top-k 路由 · 固定容量缓冲区 · 辅助损失与偏置控制 · 细粒度专家与共享专家**
:::
:::

::: {.slide title="打破容量与浮点运算次数的锁步"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **稠密 Transformer：**每个词元都去乘每一个权重矩阵（$N_{\text{active}} = N_{\text{total}}$）。
- **稀疏混合专家：**把每个块的前馈网络（$12d^2$ 个参数中的 $8d^2$ 个）换成一组 $E$ 个并行的前馈网络**专家**，并且只把每个词元路由到它的 top-$k$ 个专家（$1 \le k \ll E$）。
- **前沿规模：**`DeepSeek-V3` 存储 **$671\text{B}$** 个参数，但每个词元只激活 **$37\text{B}$**。
:::

::: {.col .fig .big}
@fig:ch11-tf-moe-dense-vs-sparse
:::
:::
:::

::: {.slide title="混合专家层内部的 Top-k 路由"}
[混合专家层结构]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性路由器（$\mathbf{W}_r \in \mathbb{R}^{d \times E}$）：**把词元 $\mathbf{x} \in \mathbb{R}^d$ 映射为专家概率 $\mathbf{p}(\mathbf{x}) = \mathrm{softmax}(\mathbf{x}\mathbf{W}_r) \in \Delta^{E-1}$。
- **稀疏 top-$k$ 选择：**选出得分最高的 $k$ 个专家的下标集合 $\mathcal{T}_k(\mathbf{x}) \subset \{1, \dots, E\}$，并形成加权和：
  $$\mathrm{MoE}(\mathbf{x}) = \sum_{e \in \mathcal{T}_k(\mathbf{x})} p_e(\mathbf{x}) \, \mathrm{FFN}_e(\mathbf{x})$$
- **未选中的专家做零工作：**其余 $E - k$ 个专家待在内存里，对词元 $\mathbf{x}$ 连一次浮点运算（FLOP）都不执行。
:::

::: {.col .fig}
@fig:mdl-transformers-moe
:::
:::
:::

::: {.slide title="存储参数（N_total）与激活参数（N_active）"}
[参数核算]{.kicker}

在一个有 $E$ 个中间宽度为 $w$ 的被路由 SwiGLU 专家（每个专家 $3 d w$ 个权重）以及 $E_{\text{shared}}$ 个始终激活的共享专家的 $L$ 块混合专家中：

@!moe-conditional-computation

| 资源 / 瓶颈 | 由谁决定 | 原因 |
| :--- | :---: | :--- |
| **训练与预填充的浮点运算次数** | **$N_{\text{active}}$** | 每个词元只执行 $k + E_{\text{shared}}$ 个专家（$C \approx 6 N_{\text{active}} D$） |
| **GPU 显存容量** | **$N_{\text{total}}$** | 全部 $E + E_{\text{shared}}$ 个专家都必须驻留在设备高带宽显存中 |
| **成批解码带宽** | **$N_{\text{active}} \to N_{\text{total}}$** | 当批量大小 $B \gg E/k$ 时，一批词元合在一起会触达几乎全部 $E$ 个专家 |
:::

::: {.slide title="路由器如何穿过离散的 Top-k 选择来学习"}
[路由器梯度]{.kicker}

::: {.cols .vc}
::: {.col}
- **可微门控 $p_e(\mathbf{x})$：**对每个被选中的专家 $e \in \mathcal{T}_k(\mathbf{x})$，链式法则穿过标量权重 $p_e(\mathbf{x})$ 求导：
  $$\frac{\partial \mathcal{L}}{\partial p_e(\mathbf{x})} = \bigl(\nabla_{\mathrm{MoE}(\mathbf{x})} \mathcal{L}\bigr)^\top \mathrm{FFN}_e(\mathbf{x})$$
- **$k = 1$ 时重新归一化的关键陷阱：**若在 **$k = 1$** 时重新归一化，则 $g_{e^*} = p_{e^*} / p_{e^*} \equiv 1$，使得 $\partial \mathrm{MoE}(\mathbf{x}) / \partial \mathbf{W}_r = \mathbf{0}$，路由器永远学不会。
:::

::: {.col .fig}
@fig:ch11-tf-moe-router-gradient
:::
:::
:::

::: {.slide title="固定容量缓冲区与词元丢弃"}
[编译分发]{.kicker}

::: {.cols .vc}
::: {.col}
- **静态缓冲区容量 $S$（$\gamma \ge 1$）：**编译好的 GPU/TPU 计算核（kernel）会分配一个形状为 $(E, S, d)$ 的静态缓冲区：
  $$S = \left\lceil \gamma \cdot \frac{n k}{E} \right\rceil$$
  其中 $\gamma = 1.25$ 在均匀负载之上提供 $25\%$ 的松弛余量。
- **溢出与词元丢弃：**任何排队位置满足 $\text{rank} \ge S$ 的分配都会被丢进一个虚拟溢出槽，并原封不动地穿过残差流（residual stream）。
:::

::: {.col .fig}
@fig:ch11-tf-moe-capacity-buffer
:::
:::
:::

::: {.slide title="向量化分发、成批 SwiGLU 与收集" only="pytorch"}
[MoELayer 实现]{.kicker}

`MoELayer.forward` 用独热（one-hot）累积和为每个词元的排队位置编号，把词元散射进 `buf`（槽位 `E * S` 用作虚拟溢出汇），在一次成批的 `bmm` 中运行全部 $E$ 个专家，再把结果收集回来：

```{.python #moe-exercises-1}
e = idx.flatten()                              # (n*k,) selected expert indices
onehot = F.one_hot(e, E)                       # (n*k, E) assignment indicator
rank = (onehot.cumsum(0) * onehot).sum(1) - 1  # Queue position 0, 1, ... in expert e
slot = torch.where(rank < S, e * S + rank, E * S)  # Slot E*S absorbs dropped tokens
buf = x.new_zeros(E * S + 1, d)
buf[slot] = x.repeat_interleave(k, 0)
Y = self.run_experts(buf[:-1].reshape(E, S, d)).reshape(E * S, d)
Y = torch.cat([Y, Y.new_zeros(1, d)])[slot]    # Dropped slots read zero row
weights = P.gather(-1, idx)                    # (n, k) raw probabilities p_e(x)
out = (weights[..., None] * Y.reshape(n, k, d)).sum(1)
```
:::

::: {.slide title="向量化分发、成批 SwiGLU 与收集" only="jax"}
[MoELayer 实现]{.kicker}

`MoELayer.__call__` 用独热累积和为每个词元的排队位置编号，把词元散射进 `buf`（`mode='drop'` 会忽略越界槽位 `E * S`），并行运行全部 $E$ 个专家，再收集结果（`mode='fill', fill_value=0`）：

```{.python #moe-exercises-2}
e = idx.ravel()                                # (n*k,) selected expert indices
onehot = jax.nn.one_hot(e, E, dtype=jnp.int32) # (n*k, E) assignment indicator
rank = (onehot.cumsum(0) * onehot).sum(1) - 1  # Queue position 0, 1, ... in expert e
slot = jnp.where(rank < S, e * S + rank, E * S)  # Out-of-bounds E*S is dropped
buf = jnp.zeros((E * S, d), x.dtype).at[slot].set(jnp.repeat(x, k, 0), mode='drop')
Y = self.run_experts(buf.reshape(E, S, d)).reshape(E * S, d)
Y = Y.at[slot].get(mode='fill', fill_value=0)  # Dropped slots read zeros
weights = jnp.take_along_axis(P, idx, -1)      # (n, k) raw probabilities p_e(x)
out = (weights[..., None] * Y.reshape(n, k, d)).sum(1)
```
:::

::: {.slide title="把 MoELayer 接进 TransformerBlock"}
[MoELayer 实现]{.kicker}

@moe-a-mixture-of-experts-layer-2
:::

::: {.slide title="不均衡路由因何出现：偏斜与反馈"}
[路由坍缩]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 输入分布偏斜（$t = 0$）：**高频字节（WikiText-103 中 `' '` 占 $18.9\%$，超过 $\gamma / E = 15.6\%$）以及共享的均值表示，会把初始 logit 推向 1–2 个专家。
- **2. 富者愈富的正反馈：**最忙的专家得到更多梯度更新，更快地降低损失，并被 $\nabla_{\mathbf{W}_r}\mathcal{L}$ 奖励以更高的 $p_e(\mathbf{x})$，这可能使闲置专家得到的词元少到学不会。
:::

::: {.col .fig .big}
@fig:ch11-tf-moe-collapse-loop
:::
:::
:::

::: {.slide title="办法一：Switch 辅助负载均衡损失"}
[辅助损失均衡]{.kicker}

::: {.cols .vc}
::: {.col}
- Switch Transformer（Fedus 等人，2022）增加一项辅助惩罚 $\alpha \mathcal{L}_{\text{aux}}$（$\alpha = 0.01$）：
  $$\mathcal{L}_{\mathrm{aux}} = E \sum_{e=1}^{E} f_e \, \bar{p}_e$$
- 因为 $f_e$ 是停止梯度，而 $\bar{p}_e$ 可微，$\partial \mathcal{L}_{\text{aux}} / \partial \bar{p}_e = E f_e$ 会压低过载的专家（$f_e > 1/E$），并在均匀路由下达到最小值 $\mathcal{L}_{\text{aux}} = 1$。
:::

::: {.col .fig}
@fig:ch11-tf-moe-switch-aux
:::
:::
:::

::: {.slide title="办法二：无损失的动态路由器偏置控制"}
[无损失均衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **DeepSeek-V3 的无损失偏置控制器（Wang 等人，2024）：**
  $$\mathcal{T}_k(\mathbf{x}) = \operatorname{argtop}_k\bigl(\mathbf{p}(\mathbf{x}) + \mathbf{b}\bigr), \qquad b_e \leftarrow b_e + \eta_b \, \mathrm{sign}\!\left(\frac{1}{E} - f_e\right)$$
- *只*移动 $\operatorname{argtop}_k$ 的选择阈值，同时让 $\sum_{e \in \mathcal{T}_k} p_e(\mathbf{x})\,\mathrm{FFN}_e(\mathbf{x})$ 里的门控权重 $p_e(\mathbf{x})$ 保持完全无偏（梯度干扰为零）。
:::

::: {.col .fig}
@fig:ch11-tf-moe-aux-vs-bias
:::
:::
:::

::: {.slide title="在 WikiText-103 上比较五种路由方式"}
[负载均衡消融（ablation）]{.kicker}

我们把一个 2 块、8 专家、Top-1 的字节级 GPT（$d = 128, \gamma = 1.25$）在五种路由配置下各训练 $800$ 步（每种两个随机种子）：

@!moe-three-runs-one-budget-3

- **不均衡与初始偏斜：**`initialization` 和 `no balancing` 都会把均匀份额的 $2.4\text{--}3.9\times$ 倍（全部词元的 $30\%\text{--}49\%$）送给单独一个最忙的专家，并丢弃 **$20\%\text{--}36\%$** 的分配。
- **两种办法都能治好坍缩：**`auxiliary loss`（$\alpha = 0.01$）和 `bias controller`（$\eta_b = 0.01$）都把最忙专家压在理想份额的 $2\times$ 以下，最多只丢弃几个百分点的分配，并把验证损失降低大约 **$0.1\text{--}0.25\text{ nats/byte}$**。
:::

::: {.slide title="各方法下专家负载份额的可视化"}
[负载分布]{.kicker}

::: {.cols .vc}
::: {.col}
- **排序后的专家份额（从最忙的专家 1 到最闲的专家 8）：**在 `no balancing`（`C0`）下，前 3 个专家拿走大约 $70\%$ 的词元，而最闲的几乎拿不到。
- **均匀利用（$1/8 = 12.5\%$）：**Switch 辅助损失（`C1`）和无损失偏置控制器（`C2`）都紧贴着那条代表均匀 $12.5\%$ 利用率的水平黑线，覆盖全部 8 个专家。
:::

::: {.col .fig}
@!moe-three-runs-one-budget-4
:::
:::
:::

::: {.slide title="等浮点运算设置：8 专家混合专家对比对齐的稠密 GPT"}
[受控基准设置]{.kicker}

稀疏条件容量能否在**激活参数与每词元浮点运算次数完全相同**的条件下胜过稠密 Transformer？我们在 $6{,}000$ 步（$49\text{M}$ 字节）上，把 2 块稠密 GPT 与 8 专家 Top-1 混合专家 GPT（$\gamma = 2$）作比较：

@moe-a-mixture-of-experts-gpt-1

- **相同的激活计算量（每个词元 $0.43\text{M}$ 个激活参数）：**每个词元在两个模型中执行的注意力矩阵乘法与前馈网络矩阵乘法次数完全相同。
- **$5.3\times$ 的存储参数容量：**混合专家模型存储 $2.26\text{M}$ 个参数（每层是 $8$ 个专家前馈网络，而不是 $1$ 个），并使用容量因子 $\gamma = 2$，使早期的高频字节突发不会丢弃任何分配。
:::

::: {.slide title="在相同的激活浮点运算次数下混合专家超过稠密 GPT"}
[等浮点运算学习曲线]{.kicker}

::: {.cols .vc}
::: {.col}
- **早期热身滞后（第 $0\text{--}1{,}500$ 步）：**混合专家模型一开始略微落后，因为 $8$ 个专家中的每一个每步只看到大约 $\sim 1/8$ 的梯度更新，而且它的输出被 $p_e(\mathbf{x}) \approx 1/8$ 缩放。
- **交叉以及大约 $\sim 0.05\text{-nat}$ 的收益：**在前 $2{,}000$ 步之内，专门化的专家超过稠密前馈网络，并在各个随机种子上都以低 **$0.05\text{ nats/byte}$** 结束——这与把稠密模型的浮点运算次数提高到三倍所获得的收益相当。
:::

::: {.col .fig}
@!moe-a-mixture-of-experts-gpt
:::
:::
:::

::: {.slide title="细粒度专家切分与共享专家"}
[现代混合专家设计]{.kicker}

::: {.cols .vc}
::: {.col}
- **1. 细粒度切分（DeepSeekMoE，Dai 等人，2024）：**把 $E = 16$ 个全宽专家（$k = 2$）切成 $m E = 64$ 个四分之一宽度的专家（$m k = 8$），存储参数与激活参数都保持不变，同时把激活组合从 $\binom{16}{2} = 120$ 提升到 $\binom{64}{8} \approx 4.4 \times 10^9$。
- **2. 始终激活的共享专家：**指定 $E_{\text{shared}} \ge 1$ 个专家在*每一个*词元上运行，以吸收常见的句法变换，使被路由的专家避免冗余。
:::

::: {.col .fig}
@fig:mdl-transformers-moe-fine
:::
:::
:::

::: {.slide title="前沿开放权重混合专家的专家配置"}
[前沿比较]{.kicker}

::: {.cols .vc}
::: {.col}
- **粗粒度路由（Mixtral 8x7B，2024）：**$E = 8$ 个全宽专家，top-$2$ 激活（总共 $47\text{B}$ / 激活 $13\text{B}$，容量比 $3.6\times$）。
- **细粒度专家（Qwen3、DeepSeek-V3、gpt-oss）：**$128\text{--}256$ 个窄专家（$w/d \in [0.29, 1.0]$），采用 top-$4$ 或 top-$8$ 路由，达到 **$11\times\text{--}23\times$ 的存储相对激活容量**；DeepSeek-V3 再增加一个共享专家。
:::

::: {.col .fig .big}
@fig:ch11-tf-moe-frontier-spectrum
:::
:::
:::

::: {.slide title="概念检查：混合专家的容量、损失与数据预算"}
[检查你的理解]{.kicker}

把下面三道混合专家设计计算做完：

1. **激活专家比例：**某一层有 $E = 64$ 个宽度为 $w$ 的被路由专家，每个词元激活 $k = 6$ 个，并包含 $E_{\text{shared}} = 2$ 个宽度同为 $w$ 的始终激活共享专家。单个词元会执行该层专家参数中的多大比例？
2. **计算 Switch 辅助损失：**在一个 $4$ 专家层（$E = 4$）中，一个小批量（minibatch）把 $50\%$ 的槽位路由到专家 1（$f_1 = \bar{p}_1 = 1/2$），并把 $1/6$ 分给专家 2、3、4 中的每一个（$f_e = \bar{p}_e = 1/6$）。$\mathcal{L}_{\text{aux}} = E \sum_{e=1}^4 f_e \bar{p}_e$ 等于多少？
3. **每个专家看到的词元：**在我们 $6{,}000$ 步的 WikiText-103 运行中（每步 $64 \times 128 = 8{,}192$ 字节），有多少训练字节经过稠密前馈网络，又有多少经过 8 专家 Top-1 混合专家层里每一个均衡后的专家？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$(k + E_{\text{shared}}) / (E + E_{\text{shared}}) = (6 + 2) / (64 + 2) = 8 / 66 \approx \mathbf{12.1\%}$**（外加轻量的 $d \times 64$ 路由器矩阵）。
2. **$\mathcal{L}_{\text{aux}} = 4 \times \bigl(\frac{1}{2}\cdot\frac{1}{2} + 3 \cdot \frac{1}{6}\cdot\frac{1}{6}\bigr) = 4 \times \bigl(\frac{1}{4} + \frac{1}{12}\bigr) = 4 \times \frac{1}{3} \approx \mathbf{1.333}$**（高于 $1.000$ 这一均衡最小值）。
3. **$6{,}000 \times 8{,}192 \approx \mathbf{49.2\text{M}\text{ bytes}}$** 经过稠密前馈网络，而每个 Top-1 专家只看到 $49.2\text{M} / 8 \approx \mathbf{6.1\text{M}\text{ bytes}}$——这解释了混合专家为何在极小的数据集（dataset）上很快过拟合，并且需要大规模的预训练（pretraining）语料。
:::
:::

::: {.slide title="小结：稀疏混合专家 Transformer"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **Top-$k$ 条件计算：**$\mathrm{MoE}(\mathbf{x}) = \sum_{e \in \mathcal{T}_k(\mathbf{x})} p_e(\mathbf{x})\,\mathrm{FFN}_e(\mathbf{x})$ 把存储容量 $N_{\text{total}}$ 与每词元浮点运算次数 $N_{\text{active}}$ 解耦。
- **静态缓冲区与均衡：**固定容量 $S = \lceil \gamma n k / E \rceil$，再加上 Switch 辅助损失，或无损失的动态偏置控制 $b_e$。
- **细粒度专家：**把 $E \to mE, k \to mk$ 这一拆分是前沿混合专家的模式；DeepSeek-V3 再增加一个共享专家。
:::

::: {.col .fig .big}
@fig:ch11-tf-moe-summary
:::
:::
:::
