# 训练、预填充与解码工作负载（Training, Prefill and Decode Workloads）
:label:`sec_lm_workload_hardware`

一个语言模型（language model）以三种方式遇见一块图形处理器（graphics processing unit, GPU）。它在上面被训练，它在上面读一段提示（prompt），它在上面写，一次一个词元（token）。我们对每一种都知道一些。训练是大的矩阵乘积，读提示也是，:numref:`subsec_hw-two-workloads` 把它叫做*预填充*（prefill）：两者都跑在计算屋顶上，以芯片的峰值运算速率。为一位用户写，或*解码*（decode），受内存带宽（memory bandwidth）限制，因为每个词元都读每一个权重（weight）。组成批量（batch）有帮助。一块芯片有一个*脊点*（ridge point），即它从内存读出一个字节的时间里能做的浮点运算（FLOP）次数，对 RTX 4090 是 164。:numref:`sec_perf_model` 把一个权重矩阵用到一批词元上，发现乘积在批量 128 和 256 之间变成计算受限（compute-bound），正如脊点所预言。而 :numref:`sec_lm_kernels` 刚刚表明，一个计算核（kernel）要到达计算屋顶需要多少小心，以及对只有一行的乘积，所有这些小心都是白费。

一个解码器（decoder）为每位用户乘一行。那么，收集 164 位用户、让卡跑在它的屋顶上，就够了吗？让我们在 Qwen3-8B 和这台机器（the box）的一张 RTX 4090 上试这个计划——本章测量的那台带四张这种卡的服务器（:numref:`fig_pcie_topology`）。问题是真的：只有一位用户时，算术单元在一步的 99% 以上无事可做。补救办法照样失败。有许多用户时，卡在批量到达脊点之前很久就用尽内存，因为每位用户带来一份别人无法共享的缓存。

本节的想法是：训练、预填充和解码坐在脊点的不同侧，并以不同方式填满内存，因此各自被同一张规格表（datasheet）的不同数字约束。我们先写下每一项工作负载（workload）向一块芯片要什么。解码随后得到我们大部分注意力，因为峰值速率、带宽和容量在那里相互作用。一个关于解码步时间的公式，给出解码会变成计算受限的批量、超过它就永远不会的上下文（context）长度，以及一条把用户看见的东西与 GPU 产出的东西联系起来的直线。最后我们对整项工作负载做前两节对单项运算所做的事：在这台机器上测量它们，并问一个从规格表建起来的模型（model）可以信到什么程度。

```{.python .input #workload-hardware-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #workload-hardware-extras}
%%tab pytorch
import pandas as pd
```

第一个单元格从 Hub 取 Qwen3-8B 的配置，不取它的权重，以及 :numref:`sec_lm_accelerator_design` 芯片表的两行：我们测量的 RTX 4090，以及作为规格表站在它旁边的 40 GB A100 PCIe 卡。它使用类 `ServingModel`，本节一步一步把它建起来。我们在推导之前先调用它一次，看看我们要去哪里。

```{.python .input #workload-hardware-opening}
%%tab pytorch
specs = d2l.chip_specs()
chip, a100 = specs.loc['RTX 4090'], specs.loc['A100 PCIe 40 GB']
cfg_8b, cfg_06b, cfg_moe = (d2l.hw_config(name) for name in (
    'Qwen/Qwen3-8B', 'Qwen/Qwen3-0.6B', 'Qwen/Qwen3-30B-A3B'))
m = d2l.ServingModel(cfg_8b, chip)
t_compute, t_memory, _ = m.decode_terms(b=1, L=2048)  # seconds
t_step = m.decode_step(b=1, L=2048)
print(f'Qwen3-8B weights in bf16: {m.weight_bytes() / 1e9:.1f} GB')
print(f'decode at b = 1, L = 2,048, datasheet bound: {t_step * 1e3:.1f} ms '
      f'per token ({1 / t_step:.0f} tokens/s)')
print(f'matrix units busy for {t_compute / t_step:.1%} of that step')
print(f'largest batch at L = 8,192 in 90% of {chip.mem_gb:.0f} GB: '
      f'b_max = {m.max_batch(8192)}')
```

在 bf16 下，权重占卡的 24 GB 里的 16.4 GB。按规格表，为一位用户、2,048 个词元上下文的一次解码步至少要 15.3 ms，即每秒 65 个词元，矩阵单元在其中忙碌 0.6%。有 8,192 个词元的上下文时，装得下的最大批量是四。芯片在批量为一时几乎闲着，在批量 164 之前很久就满了。那么，规格表的哪一个数字约束每一项工作负载？

## 三项工作负载的要求（Requirements of the Three Workloads）
:label:`subsec_lm_hw_cards`

对每一项工作负载，我们问三件事：一步需要多少次浮点运算，它搬多少字节，以及芯片必须持有多少字节。三者里最先碰到芯片极限的那个，就是约束这项工作负载的数字。三者都从模型的配置数出来。参数（parameter）由矩阵的形状得出，字节由参数得出。本小节做这个计数，并回答预填充和训练的三个问题。解码有下一小节专门给它。

<!-- Figure slot: fig_lm_hw_three_workloads: the requirements of the three workloads (FLOPs per step, bytes moved, bytes held) placed against the ridge -->

### 参数与字节（Parameters and Bytes）

我们把计数收在类 `ServingModel` 里，并按需要给它加方法。一个实例持有一份配置和芯片表的一行。从这一行它取峰值速率 $P$（FLOP/s）、内存带宽 $\beta$（字节每秒）和容量 $C$。对容量它使用比例 $\mu = 0.9$，正如 :numref:`subsec_lm_hw_sweep_floor` 所做的，给激活（activation）和分配器留出余量。参数 `calib` 稍后会用测得的速率替换规格表的速率。其余参数只在最后才需要。

```{.python .input #workload-hardware-serving-model}
%%tab pytorch
class ServingModel:  #@save
    """Time and memory of serving a dense Qwen3 or Qwen3-MoE configuration
    (or DeepSeek-V3's, with MLA and a shared expert) on n_chips identical
    chips (a chip_specs row): weights of dtype_bytes, KV entries of
    kv_bytes (or kv_bytes_override bytes per token), held kv_copies times
    (MLA's latent split over heads by tensor parallelism: on every chip),
    the fraction mem_util of memory usable. A calibration (hw_calibrate)
    replaces the datasheet's FLOP/s and bandwidth by measured ones."""
    def __init__(self, cfg, chip, calib=None, dtype_bytes=2, kv_bytes=2,
                 mem_util=0.9, kv_bytes_override=None, n_chips=1,
                 kv_copies=1):
        self.cfg, self.calib = d2l._hw_cfg(cfg), dict(calib or {})
        self.n_chips, self.kv_copies = n_chips, kv_copies
        self.dtype_bytes, self.kv_bytes = dtype_bytes, kv_bytes
        self.kv_override = kv_bytes_override
        P, beta = d2l.hw_rates(chip, calib, dtype_bytes)  # FLOP/s, byte/s
        self.P, self.beta = n_chips * P, n_chips * beta
        self.C = n_chips * chip.mem_gb * 1e9 * mem_util  # usable bytes
```

先看参数。每一层有四个注意力（attention）投影和一个由三个矩阵组成的门控多层感知机（multilayer perceptron, MLP）。有分组查询注意力（grouped-query attention）时，键（key）和值（value）的头（head）比查询（query）少，Qwen3-8B 里是 8 对 32。混合专家（mixture of experts）（:numref:`sec_moe`）把 MLP 换成 $E$ 个更小的，以及一个把每个词元送到其中 $K$ 个的路由器（router）。因此 `n_params` 返回两个计数：模型持有的每一个参数，以及一个词元使用的参数。对稠密（dense）模型，两者相符。潜在注意力和共享专家的分支，服务于只在本节最后一次比较里出现的一种架构（architecture）。

```{.python .input #workload-hardware-n-params}
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def experts(self):
    """(E, K, d_ff of an expert, MoE layers); (1, 1, d_ff, 0) when dense."""
    c = self.cfg
    E = getattr(c, 'num_experts', 0) or 0
    if E <= 1:
        return 1, 1, c.intermediate_size, 0
    dense = set(getattr(c, 'mlp_only_layers', None) or [])
    n_moe = sum(1 for i in range(c.num_hidden_layers)
                if i not in dense and (i + 1) % c.decoder_sparse_step == 0)
    return E, c.num_experts_per_tok, c.moe_intermediate_size, n_moe

@d2l.add_to_class(ServingModel)  #@save
def n_params(self):
    """(total, active): every expert, or the K experts a token uses (and
    the shared experts every token uses)."""
    c, (E, K, f, n_moe) = self.cfg, self.experts()
    d, n_layers, d_h = c.hidden_size, c.num_hidden_layers, c.head_dim
    attn = 2 * d * d_h * (c.num_attention_heads + c.num_key_value_heads)
    norms = 2 * d_h + 2 * d  # query and key norms, two layer norms
    if d2l._hw_mla(c):  # MLA: queries, keys and values from latents
        attn, norms = d2l._hw_mla_params(c)
    S = getattr(c, 'n_shared_experts', 0) or 0  # used by every token
    embed = c.vocab_size * d * (1 if c.tie_word_embeddings else 2) + d
    base = (embed + n_layers * (attn + norms)
            + (n_layers - n_moe) * 3 * d * c.intermediate_size)
    return (base + n_moe * ((E + S) * 3 * d * f + d * E),
            base + n_moe * ((K + S) * 3 * d * f + d * E))
```

接着是字节。这里要紧的是模型的三个数字，它们很容易混淆：卡必须持有的字节、一个词元被乘上的参数，以及一步所读的字节。

卡必须持有每一个权重，`weight_bytes`。Qwen3-8B 有 82 亿参数，在 bf16 下是 16.4 GB。一个词元被乘上的更少。输入嵌入（embedding）是一次查表，因此 `n_matmul` 减去它的 6 亿参数，我们把剩下的 76 亿写成 $N_\textrm{act}$。`n_body` 还去掉输出头，预填充只在最后一个位置需要它。我们把这个计数写成 $N_\textrm{body}$，对 Qwen3-8B 是 69.5 亿。所读的字节有这之后的单元格专门给它们。

第四种字节属于上下文，而不属于模型。键值缓存（key–value cache）为每一层、每一个键值头和每一个词元持有一个键和一个值（:numref:`subsec_kv-cache-memory`）：对宽度 $d_h$、每个数 $b_\textrm{el}$ 字节的 $H_\textrm{kv}$ 个头，每个词元 $k_\textrm{KV} = 2\, n_\textrm{layers} H_\textrm{kv}\, d_h\, b_\textrm{el}$ 字节。（那一节把层数写成 $L$。在本章，$L$ 是以词元计的上下文长度。）Qwen3-8B 有 36 层和 8 个宽度 128 的键值头，因此在 bf16 下一个词元占 $2 \cdot 36 \cdot 8 \cdot 128 \cdot 2 = 147{,}456$ 字节。这就是 :numref:`subsec_lm_hw_sweep_floor` 的每个词元 144 KiB。

```{.python .input #workload-hardware-bytes}
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def weight_bytes(self):
    return self.n_params()[0] * self.dtype_bytes

@d2l.add_to_class(ServingModel)  #@save
def kv_bytes_per_token(self):
    c, k = self.cfg, self.kv_override
    if k is None and d2l._hw_mla(c):  # a latent and a rotary key per layer
        k = (c.num_hidden_layers * (c.kv_lora_rank + c.qk_rope_head_dim)
             * self.kv_bytes)
    elif k is None:
        k = (2 * c.num_hidden_layers * c.num_key_value_heads * c.head_dim
             * self.kv_bytes)
    return k * self.kv_copies

@d2l.add_to_class(ServingModel)  #@save
def n_matmul(self):
    """N_act: active parameters less a separate input embedding table."""
    c = self.cfg
    lookup = 0 if c.tie_word_embeddings else c.vocab_size * c.hidden_size
    return self.n_params()[1] - lookup

@d2l.add_to_class(ServingModel)  #@save
def n_body(self):
    """N_act less the LM head: the matrix parameters of the layers."""
    return self.n_matmul() - self.cfg.vocab_size * self.cfg.hidden_size
```

第三个数字是一次解码步所读的权重字节：对稠密模型是除嵌入表以外的每一个权重，对 Qwen3-8B 是 15.1 GB，对混合专家更少，少多少取决于批量。我们在需要时再回到 `coverage` 参数。

```{.python .input #workload-hardware-three-workloads-three-requirement-cards-1}
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def read_bytes(self, b, coverage=None):
    """Weight bytes one step of b tokens reads; coverage: the fraction of
    experts they touch (a number, a function of b, or None for uniform
    routing)."""
    c, (E, K, f, n_moe) = self.cfg, self.experts()
    lookup = 0 if c.tie_word_embeddings else c.vocab_size * c.hidden_size
    W = self.weight_bytes() - lookup * self.dtype_bytes
    if n_moe == 0:
        return W
    frac = coverage(b) if callable(coverage) else coverage
    if frac is None:
        frac = d2l.moe_expert_coverage(E, K, b) / E
    expert_bytes = 3 * c.hidden_size * f * self.dtype_bytes
    return W - n_moe * E * expert_bytes * (1 - frac)
```

### 预填充（Prefill）

预填充把一段 $n$ 个词元的提示穿过模型一次，留下一份缓存和最后一个位置的 logit。每个词元与每一层的矩阵相乘，头跑一次，注意力把每个词元与所有更早的相比较。对宽度 $d$、词表（vocabulary）$V$ 个词元、$H$ 个宽度 $d_h$ 的查询头的模型，一次预填充的浮点运算是

$$
F_\textrm{prefill}(n) \;=\; 2 N_\textrm{body}\, n
\;+\; 2\, n_\textrm{layers} H d_h\, n^2 \;+\; 2 V d.
$$

第一项是各层的矩阵乘积。第二项是注意力：没有掩码（mask）时，得分（score）和对值的加权和每个头要 $4 n^2 d_h$ 次浮点运算，因果掩码（causal mask）让计算核跳过被掩的那一半时则是它的一半。第三项是头。除以 $P$ 得到时间，因为预填充坐在计算屋顶上：它的乘积有 $n$ 行，因此它们对权重的每一字节大约做 $n$ 次浮点运算，对任何超过几百个词元的提示都远在脊点之上。

二次项是著名的那一项。它何时要紧？依赖于 $n$ 的两项在*交叉提示长度*（crossover prompt length）处相等

$$
n_\times \;=\; \frac{N_\textrm{body}}{n_\textrm{layers} H d_h}.
$$

宽的模型对每一个注意力维度有许多矩阵参数，因此它的交叉来得晚。Qwen3-8B 有 36 层和 32 个宽度 128 的查询头，$6.95 \cdot 10^9 / (36 \cdot 32 \cdot 128)$ 大约是 47,000 个词元。远在交叉之下，一次预填充的时间几乎与提示成正比，芯片为此需要的是 FLOP/s。带宽几乎不进入。这就是那些把算术与 GDDR 内存而不是高带宽显存（high-bandwidth memory, HBM）配对、用于推理（inference）计算受限部分的加速器（accelerator）背后的推理。NVIDIA 已宣布的 Rubin CPX 就是这样一块部件。

`prefill_time` 取浮点运算的时间和把权重读一次并写缓存的时间中较大的那个。第二个只对大约短于脊点的提示获胜，那里乘积的行太少。

```{.python .input #workload-hardware-prefill}
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def prefill_time(self, n, b=1):
    """Seconds to prefill b prompts of n tokens up to the last position's
    logits: the larger of the FLOP time and the time to read the weights
    and write the cache."""
    c = self.cfg
    head = self.n_matmul() - self.n_body()  # V d, run on the last position
    attn = 2 * c.num_hidden_layers * c.num_attention_heads * c.head_dim * n**2
    flops = b * (2 * self.n_body() * n + 2 * head + attn)
    nbytes = self.read_bytes(b * n) + b * n * self.kv_bytes_per_token()
    return max(flops / self.P, nbytes / self.beta) + self.launch()

@d2l.add_to_class(ServingModel)  #@save
def prefill_crossover(self):
    """Prompt length at which attention FLOPs equal the FLOPs of the
    layers' matrix products."""
    c = self.cfg
    return self.n_body() / (c.num_hidden_layers * c.num_attention_heads
                            * c.head_dim)
```

### 训练（Training）

训练同时需要芯片的每一个数字，以及一个不在芯片上的数字。

浮点运算是熟悉的：对 $N$ 个矩阵参数，每个词元大约 $6N$，前向 $2N$、反向 $4N$（:numref:`sec_scaling-laws`），再加上注意力。我们从 :numref:`sec_lm_reference_model` 的 `flops_per_token` 取这个计数，因果注意力按一半计，并在两处为我们的基准所跑的东西做修正：未绑定的输入嵌入是一次查找，分块损失把头顶的前向传播（forward pass）算了两次。

状态按参数计数。权重、梯度（gradient）以及 AdamW 的两个矩，在 bf16 下占 8 字节。混合配方把权重和梯度保持在 bf16，并加上 fp32 的主权重（master weight）和两个矩，于是每个参数 $2 + 2 + 4 + 4 + 4 = 16$ 字节 :cite:`Rajbhandari.Rasley.Ruwase.ea.2020`。（:numref:`subsec_mp-anatomy` 数到 18，因为它的配方也把梯度保持在 fp32。）两者是不同的算法。一个 bf16 权重吸收不了远小于自身百分之一的更新，主副本的存在就是为了留下这样的更新（:numref:`sec_numerics`）。在状态之上，还有前向传播为反向传播（backward pass）留下的激活。

访存量（memory traffic）是浮点运算计数漏掉的那一部分。反向传播之后，纯配方的优化器（optimizer）读每一个权重、梯度和矩，并把四者中的三个写回，每个参数 14 字节。混合配方搬 28。更新是逐元素（elementwise）的，因此它以带宽 $\beta$ 运行，从张量核心（tensor core）得不到任何好处。下面我们的基准给纯配方计时，两者里更便宜的那个。

第二股字节流容易被忽略。损失（loss）在 fp32 的 logit 上工作，Qwen3 每个词元有 $V = 151{,}936$ 个。头算出它们，反向传播再算一次，softmax 和它的梯度又从它们上面走过。按我们的计数，每个 logit 大约被读或写十次。那大约是每个 logit 40 字节，每个词元 6 MB，2,048 个词元的一步 12 GB，是整个模型权重所占的四分之三。这是计数，不是测量。我们在构建期间单独给损失计时时，它搬动的字节多于计数所说，下面的拟合在把这个常数抬高时变化很小。模型保留这个计数。

不在芯片上的那个数字是网络。一旦状态摊到几块芯片上，每一步还要交换梯度，bf16 下 $2N$ 字节，全归约（all-reduce）对每一份副本大约搬两次，经过本章后半所考察的那些链路。

`TrainStepModel` 把一块芯片上一步的时间加起来：以 $P$ 计的浮点运算、以 $\beta$ 计的优化器和损失的访存量，以及启动，我们下面会讲到。

```{.python .input #workload-hardware-train-model}
%%tab pytorch
class TrainStepModel:  #@save
    """Seconds per training step on one chip: forward and backward at its
    FLOP/s, then one AdamW pass over the state at its bandwidth. Recipe
    'bf16_pure' keeps weights, gradients and both moments in bf16;
    'mixed16' adds fp32 master weights and fp32 moments."""
    state = {'bf16_pure': 8, 'mixed16': 16}  # bytes held per parameter
    traffic = {'bf16_pure': 14, 'mixed16': 28}  # bytes AdamW moves per one
    loss_bytes = 40  # per logit: about ten fp32 passes over the logits

    def __init__(self, cfg, chip, calib=None, recipe='bf16_pure'):
        self.cfg, self.chip, self.recipe = d2l._hw_cfg(cfg), chip, recipe
        self.serving = d2l.ServingModel(cfg, chip, calib)  # counts, rates
        self.N = self.serving.n_params()[0]

    def flops_per_token(self, s):
        """Chapter 21's count, less an untied input embedding (a lookup)
        plus the head's forward again (chunked_lm_loss recomputes it)."""
        c = self.cfg
        head = c.vocab_size * c.hidden_size
        lookup = 0 if c.tie_word_embeddings else head
        return (d2l.flops_per_token(c, T=s, causal_half=True)
                - 6 * lookup + 2 * head)
```

方法 `mfu` 报告*模型浮点运算利用率*（model FLOPs utilization, MFU）：计数赋予一秒内所处理词元的浮点运算，除以芯片的峰值速率。那句话里藏着两个约定。我们的分子把因果注意力按一半计，而上一章印出的 MFU 把它按全部计。我们的分母是规格表的 bf16 峰值，不是卡被测到达到的速率。凡是引述一个 MFU 的人，都应当点明两者。

```{.python .input #workload-hardware-train-step}
%%tab pytorch
@d2l.add_to_class(TrainStepModel)  #@save
def step_time(self, b, s, ckpt=False):
    """b sequences of s tokens; ckpt recomputes the forward pass."""
    m = self.serving
    flops = self.flops_per_token(s) * b * s * (4 / 3 if ckpt else 1)
    logits = self.cfg.vocab_size * b * s  # each one moved in fp32 by the loss
    return (flops / m.P + (self.traffic[self.recipe] * self.N
                           + self.loss_bytes * logits) / m.beta
            + m.launch(passes=3))  # forward, and backward twice its kernels

@d2l.add_to_class(TrainStepModel)  #@save
def mfu(self, tokens_per_s, s):
    """Model FLOPs utilization against the datasheet's bf16 peak."""
    return d2l.mfu(tokens_per_s, self.cfg, self.chip.p16_tflops * 1e12,
                   T=s, causal_half=True)
```

### 两块芯片上的 Qwen3-8B（Qwen3-8B on Two Chips）

现在我们可以回答 Qwen3-8B 在两块芯片上的三个问题。A100 那一列，与本节每一个 A100 的数字一样，是从引述的规格表算出的。里面没有任何东西是测出来的。

```{.python .input #workload-hardware-cards}
%%tab pytorch
s, n, L = 4096, 2048, 2048  # training sequence, prompt, decode context
cards = {}
for name, c in (('RTX 4090, datasheet', chip),
                ('A100 PCIe, datasheet', a100)):
    train, serve = d2l.TrainStepModel(cfg_8b, c), d2l.ServingModel(cfg_8b, c)
    state = {r: k * train.N / 1e9 for r, k in train.state.items()}  # GB
    cards[name] = {
        'train: GFLOP per token': train.flops_per_token(s) / 1e9,
        'train: state, pure bf16 (GB)': state['bf16_pure'],
        'train: state, mixed (GB)': state['mixed16'],
        'memory of the chip (GB)': c.mem_gb,
        'prefill: crossover n': serve.prefill_crossover(),
        f'prefill: {n:,} tokens (ms)': serve.prefill_time(n) * 1e3,
        'decode: k_KV (KiB per token)': serve.kv_bytes_per_token() / 2**10,
        f'decode: b = 1, L = {L:,} (ms)': serve.decode_step(1, L) * 1e3}
d2l.show_table(pd.DataFrame(cards))
```

让我们一项工作负载一项工作负载地读这张表。一个训练词元在 4,096 个词元的序列上花费 50 GFLOP，状态在纯 bf16 下是 65.5 GB，在混合配方下是 131 GB。它两张卡都装不下，最好也差 1.6 倍，最差超过 5 倍。对训练这么大的模型，容量是首先要核对的数字，再多的 FLOP/s 也补不上。这也是为什么下面我们的训练测量保留模型的全部宽度，只保留它 36 层里的几层。

预填充在权重之外持有得很少，并把它们读一次，它需要的是 $P$。交叉提示长度就是我们手算的那 47,000 个词元，因此对几千个词元的提示，注意力加上几个百分点，时间几乎与提示成正比。一段 2,048 个词元的提示，在 RTX 4090 上至少要 180 ms，在 A100 上至少要 95 ms，比例是它们的 bf16 峰值，165 和 312 TFLOP/s。

批量为一的解码几乎不做算术。它持有权重，以及上下文每个词元 144 KiB，并且每一步把这些全部读一遍，因此它的数字是 $\beta$：至少 15.3 ms 对 9.9 ms，比例是两个带宽。一块芯片有三个规格表数字，每一项工作负载读不同的一个。

## 解码步（The Decode Step）
:label:`subsec_lm_hw_decode_step`

解码有两种情形和一道墙，一个公式装着全部三个。让我们从可能正确的最简单假定推出它：一步花的时间，等于它的算术和它的访存量里较慢的那个。

一步服务 $b$ 条序列，每条有 $L$ 个词元的上下文，并为它们各自产出一个新词元。（我们把批量写成 $b$，:numref:`sec_perf_model` 把它叫做 $B$。）算术是 $b$ 个词元乘以矩阵参数，$2 N_\textrm{act}\, b$ 次浮点运算。访存量是 :numref:`subsec_lm_hw_sweep_floor` 所数的：权重一次，$W$ 字节，无论批量多大，以及对每一条序列它自己的 $L k_\textrm{KV}$ 字节缓存。并且所读的字节也必须装得下，装在内存可用的那一部分 $\mu C$ 里：

$$
t(b, L) \;=\; \max\left(\frac{2 N_\textrm{act}\, b}{P},\;
\frac{W + b L k_\textrm{KV}}{\beta}\right)
\quad\textrm{subject to}\quad W + b L k_\textrm{KV} \;\le\; \mu C.
$$
:eqlabel:`eq_lm_hw_decode_step`

最大值的第一个自变量是计算情形，第二个是带宽情形，约束是那道墙。记号里藏着一处简化。公式把 $W$ 写了两次，尽管 Qwen3-8B 的一步读 15.1 GB，卡持有 16.4 GB。差别是 1.2 GB 的嵌入表，代码把两者分开。在 $b = 1$ 时算术可以忽略，公式退化为 :numref:`subsec_hw-two-workloads` 的单流界限，每个词元的字节除以 $\beta$。这个公式值得记住，因为后面各章建在它上面。:citet:`Yuan.Shang.Zhou.ea.2024` 综述了跨许多模型和芯片的同一套推理屋顶线（roofline）看法。

公式省掉了注意力本身的算术，而且可以省。设 $g$ 是共享一个键值头的查询头数目。每一个缓存的数与这 $g$ 个头各自在一次乘法和一次加法里相遇，因此注意力对每一个缓存的数做 $2g$ 次浮点运算，对这一步所读缓存的每一字节做 $2g / b_\textrm{el}$ 次。对 Qwen3-8B，$g = 4$、每个数两字节，这是每字节 4 次浮点运算，对照 164 的脊点。注意力的时间就是它读取的时间，第二项已经把它算进去了。

公式也拆开一句常见的话。“解码是内存受限的”是真的，它意味着两件不同的事。在小批量时，所说的内存是权重，组成批量共享它们，因为一次读取服务每一条序列。在长上下文时，所说的是缓存，组成批量什么也不共享（:numref:`subsec_kv-cache-batching`）。第一种内存受限的解码，每加入一位用户，每个词元就更便宜。第二种不会。

下一个单元格里的名字 `eta_kv` 和 `launch` 属于更下面的校准。在那之前它们是一和零。

```{.python .input #workload-hardware-decode-step}
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def decode_terms(self, b, L, coverage=None):
    """Seconds of one decode step of b sequences at context L: matrix
    products, memory reads (weights, then every sequence's cache), and the
    launch term of a calibrated chip."""
    t_compute = 2 * self.n_matmul() * b / self.P
    eta_kv = self.calib.get('eta_kv', 1.0)  # fitted cache-read efficiency
    t_memory = (self.read_bytes(b, coverage) / self.beta
                + b * L * self.kv_bytes_per_token() / (eta_kv * self.beta))
    return t_compute, t_memory, self.launch()

@d2l.add_to_class(ServingModel)  #@save
def decode_step(self, b, L, coverage=None):
    t_compute, t_memory, t_launch = self.decode_terms(b, L, coverage)
    return float(np.maximum(t_compute, t_memory)) + t_launch  # NaN stays

@d2l.add_to_class(ServingModel)  #@save
def max_batch(self, L):
    """Largest b whose weights and caches fit (derivation D2)."""
    free = self.C - self.weight_bytes()
    return max(0, int(free // (L * self.kv_bytes_per_token())))
```

### 批量与上下文极限（Batch and Context Limits）

在哪个批量上一步变成计算受限？我们令最大值的两个自变量相等，并对 $b$ 求解。用脊点 $R = P / \beta$，这给出

$$
b^* \;=\; \frac{W}{2 N_\textrm{act} / R \;-\; L k_\textrm{KV}}.
$$
:eqlabel:`eq_lm_hw_b_star`

把分母读成一份预算是有教益的。$2 N_\textrm{act} / R$ 是矩阵单元花在一个词元上的时间里，内存交出的字节数。批量里的每一条序列贡献这么多字节的读取时间，并把其中 $L k_\textrm{KV}$ 用在它自己的缓存上。剩下的走向权重，$b^*$ 就是剩下的加起来等于 $W$ 的序列数。

完全不要上下文，$L = 0$，以及 bf16 权重。这一步对 $N_\textrm{act}$ 个参数各自读两字节，因此 $W = 2 N_\textrm{act}$，$b^* = R$。解码变成计算受限的那个批量，就是以序列计的脊点。:numref:`sec_perf_model` 为一个矩阵找到这个转折，在批量 128 和 256 之间，现在它对整个模型成立。另一方面，有足够上下文时，什么也不剩下。超过临界上下文

$$
L_\textrm{crit} \;=\; \frac{2 N_\textrm{act}}{R\, k_\textrm{KV}}
$$
:eqlabel:`eq_lm_hw_l_crit`

每一条序列带来的缓存多于它的算术所能覆盖的，无论批量多大，都不能让这一步变成计算受限。

对 RTX 4090 上的 Qwen3-8B，情形小到可以手算。一步读 15.1 GB 权重，因此预算是 15.1 GB 除以 164，即每条序列 92 MB，一个词元的上下文用掉其中 144 KiB。预算在大约 630 个词元之后花完。

`L_crit` 和 `b_star` 计算这两个量，上面的 `max_batch` 给出那道墙。因为 $L_\textrm{crit}$ 与 $k_\textrm{KV}$ 成反比，小十分之一的缓存把它移动十倍，这是 :numref:`sec_kv-cache-reduction` 缓存压缩的理由之一。

```{.python .input #workload-hardware-b-star}
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def L_crit(self):
    """Context beyond which no batch makes decode compute-bound."""
    k = self.kv_bytes_per_token() / self.calib.get('eta_kv', 1.0)
    return 2 * self.n_matmul() / (self.P / self.beta * k)

@d2l.add_to_class(ServingModel)  #@save
def b_star(self, L):
    """Batch at which decode turns compute-bound (inf beyond L_crit)."""
    k = self.kv_bytes_per_token() / self.calib.get('eta_kv', 1.0)
    slack = 2 * self.n_matmul() / (self.P / self.beta) - L * k
    return self.read_bytes(1) / slack if slack > 0 else math.inf
```

下一个单元格为两块芯片上的 Qwen3-8B，以及 RTX 4090 上权重 1.2 GB 的 Qwen3-0.6B，计算这些极限。

```{.python .input #workload-hardware-decode-limits}
%%tab pytorch
contexts = (512, 2048, 8192)
models = {'8B, RTX 4090': (cfg_8b, chip), '8B, A100 PCIe': (cfg_8b, a100),
          '0.6B, RTX 4090': (cfg_06b, chip)}
limits = {}
for name, (cfg, c) in models.items():
    sm = d2l.ServingModel(cfg, c)
    limits[name] = {'ridge R (FLOP/byte)': sm.P / sm.beta,
                    'L_crit (tokens)': sm.L_crit(),
                    'L_crit, embedding counted':
                        sm.L_crit() * sm.n_params()[1] / sm.n_matmul(),
                    'b* at L = 0': sm.b_star(0),
                    'b* at L = 512': sm.b_star(512)}
    for L in contexts:
        limits[name][f'b_max at L = {L:,}'] = sm.max_batch(L)
    assert all(sm.max_batch(L) < sm.b_star(L) for L in contexts)  # W3
print('from the datasheets (b* infinite: none)')
d2l.show_table(pd.DataFrame(limits).replace(math.inf, 'none'), digits=0)
```

第一行是每块芯片的脊点，第四行重复它：在 $L = 0$ 时，$b^*$ 等于 $R$，正如所推。$L_\textrm{crit}$ 对 RTX 4090 上的 Qwen3-8B 是 626 个词元，按 A100 的规格表是 512 个词元。下面一行把嵌入表算进被乘的参数，当参数计数来自模型卡片时人们就是这样做的；答案移动不到十分之一。对 Qwen3-0.6B，临界上下文是 63 个词元。小模型的权重是十四分之一，每个词元的缓存却超过四分之三，112 KiB，因此它的预算在一段文字之后就花完。

现在把 $b^*$ 与那道墙相比较。在 512 个词元的上下文时，RTX 4090 会在批量 898 变成计算受限，而它装得下 69。在 2,048 个词元时，这样的批量不存在，卡装得下 17。在 8,192 个词元时，它装得下 4。单元格断言，在表的每一个上下文上、在两块芯片上、对两个模型，墙都先到来。若本节有一个结果要记住，就是这一个。在一次对话或一份文档所产生的上下文长度上，解码永远到不了计算屋顶。它受带宽约束，直到被容量停住。

这个结果有两个条件，每一个都是一条出路。公式假定一步里每条序列一个新词元。一步同时核对若干起草的词元，对同样的字节做更多算术，后面一章会利用这一点。并且它假定这个大小的缓存：每个词元更小的缓存同时移动 $L_\textrm{crit}$ 和那道墙。

### 混合专家（Mixtures of Experts）
:label:`subsec_lm_hw_moe_bytes`

我们在第一小节分开的那三个数字，对稠密模型几乎是一个数字：持有的 82 亿参数、被乘的 76 亿，以及对后者每一个读两字节。混合专家把它们拉开，这正是它的目的。全部专家都必须被持有，因此总参数决定容量。一个词元只与 $K$ 个专家相乘，因此激活参数（active parameters）决定浮点运算（:numref:`sec_moe`）。一步的字节落在两者之间，落在取决于批量的地方，因为不同的词元选择不同的专家。

让我们从一个特别简单的路由器出发，事后再对照一个真实的来核对。假定 $b$ 个词元各自从 $E$ 个里均匀随机、彼此独立地挑 $K$ 个专家。一个词元错过某个给定专家的概率是 $1 - K/E$，它们全部错过它的概率是 $(1 - K/E)^b$。因此这一步在一层里所读专家的期望数目是

$$
E \left(1 - (1 - K/E)^b\right).
$$

Qwen3-30B-A3B 有 $E = 128$ 和 $K = 8$。一个词元碰到 8 个专家，11 个词元碰到一半，64 个词元碰到除两个以外的全部。让单条流变快的稀疏性，被一个不大的批量用完了。

```{.python .input #workload-hardware-moe-coverage}
%%tab pytorch
def moe_expert_coverage(E, K, b):  #@save
    """Expected number of distinct experts that b tokens touch when each
    picks K of E uniformly (and independently of the others)."""
    return E * (1 - (1 - K / E)**b)
```

真实的路由器并不均匀，因此我们记录了一个。Qwen3-30B-A3B 的路由器，一个 48 层的模型，读了 FineWeb-Edu 验证划分的 1,536 份文档——:numref:`chap_lm_data` 的语料（corpus）——以及 :numref:`sec_lm_scoring` 留出文本里的 64 个源代码窗口，各自切到 256 个词元。对每一条序列和每一层，我们保留在最后一个位置选中的八个专家，也就是一次解码步所计算的那个位置。批量 $b$ 下的覆盖，是随机抽取的 $b$ 条序列的并集里不同专家的数目，对层取平均；图里的带跨越 200 次抽取的 5% 到 95%。模型有 61 GB 权重，按层切开跑在这台机器的四张卡上，因此单元格加载记录结果，什么也不跑。

```{.python .input #workload-hardware-moe}
%%tab pytorch
cov = d2l.hw_moe_coverage('box')
d2l.plot_coverage(cov, d2l.moe_expert_coverage)
```

测得的路由器在每一个大于一的批量上，碰到的专家都少于公式。8 条散文序列的批量碰到均匀计数的 0.8，8 条代码序列的批量碰到 0.65；在 64 时比例大约是 0.7 和 0.6。同一种文本的序列共享专家，代码多于散文，这个差距在我们抽取的最大批量上也不闭合。

那是多少字节？下一个单元格为 Qwen3-30B-A3B、2,048 个词元的上下文，用均匀公式和测得的散文覆盖，计算 `read_bytes` 和步时间。这些时间不是测量。它们把一张 RTX 4090 的规格表带宽用到所读的字节上，仿佛卡装得下 61 GB，而它装不下。

```{.python .input #workload-hardware-moe-bytes}
%%tab pytorch
moe = d2l.ServingModel(cfg_moe, chip)
L = 2048
rows = {}
for b in (1, 8, 64):
    rows[b] = dict(uniform_gb=moe.read_bytes(b) / 1e9,
                   measured_gb=moe.read_bytes(b, cov.coverage) / 1e9,
                   uniform_ms=moe.decode_step(b, L) * 1e3,
                   measured_ms=moe.decode_step(b, L, cov.coverage) * 1e3)
table = pd.DataFrame(rows).T.dropna(axis=1)  # measured: NaN while pending
d2l.show_table(table.rename_axis('b'), headers={
    'uniform_gb': 'GB, uniform', 'measured_gb': 'GB, measured',
    'uniform_ms': 'ms, uniform', 'measured_ms': 'ms, measured'})
```

一条流读 61 GB 里的 6.1 GB。那不到稠密的 Qwen3-8B 每个词元所读的一半，而模型几乎是它的四倍大，预言的一步是 6.2 ms，稠密模型需要 15.3。在批量 8 时，这一步读 21 GB，均匀路由会读 26，在 64 时它读 42 GB，公式说 60，几乎是全部。在那里，真实路由器省下大约四分之一的一步，55 对 72 ms。于是混合专家在稠密模型需要一个数字的地方需要三个：它的总参数对应容量，它的激活参数对应浮点运算，以及它在所问批量上的覆盖对应字节。练习 :exref:`ex_lm_hw_work-moe-limits` 推出随之而来的极限。

## 校准与测量（Calibration and Measurement）
:label:`subsec_lm_hw_calibrate`

到目前为止每一个数字都来自规格表和一份配置。其中有对的吗？现在我们在这台机器的一张卡上测量三项工作负载并比较。规程是 :numref:`subsec_lm_hw_measure` 的：在 GPU 上重复计时的中位数，来自记录运行（recorded run）的表，以及每张表下面的现场核对（live check），它在你的 GPU 上重复几个点，我们不从中得出结论。

第一步用这张卡交出的东西替换规格表的 $P$ 和 $\beta$。`hw_calibrate` 从前两节的微基准（microbenchmark）读三个数字。$P_\textrm{eff}$ 是 :numref:`subsec_lm_hw_gemm_shapes` 形状扫描里最快的 bf16 乘积。$\beta_\textrm{eff}$ 是 :numref:`subsec_lm_hw_measure` 带宽测量里最大复制的速率，读写都计入。$\alpha_k$ 是 CUDA 图里一个计算核的固定代价：:numref:`subsec_hw-bytes` 那条线 $t(s) = \alpha + s / \beta$ 的截距，用最小二乘（least squares）对复制时间相对它们的尺寸拟合。

```{.python .input #workload-hardware-hw-calibrate}
%%tab pytorch
def hw_calibrate(device=None, log=None):  #@save
    """The chip as measured: P_eff_bf16 (FLOP/s), beta_eff (byte/s),
    alpha_k (seconds per kernel in a CUDA graph), the GPU, and the
    all-reduce's alpha_ar and beta_ar (None until 22.5's fit is committed).
    From log, the box-microbench tables, or measured now on device (about
    half a minute); None without a GPU or a committed log."""
    tables = d2l._calib_tables(log, device)  # copies by size, bf16 products
    if tables is None:
        return None
    copy, bf16_tflops, gpu = tables
    alpha_k, _, _ = d2l.fit_alpha_beta(2 * copy.bytes, copy.ms / 1e3)
    return dict(P_eff_bf16=bf16_tflops.max() * 1e12,  # the best product
                beta_eff=copy.gbs.iloc[-1] * 1e9,  # the largest copy
                alpha_k=alpha_k,  # the intercept: one kernel's fixed cost
                gpu=gpu, **d2l._calib_allreduce())  # None before 22.5
```

```{.python .input #workload-hardware-calibrate}
%%tab pytorch
calib = d2l.hw_calibrate(log=d2l.hw_box_log('box-microbench'))
d2l.show_calib(calib, chip, live=d2l.hw_calibrate())
```

最好的乘积跑到 172 TFLOP/s，比规格表高 4%。这不是测量误差。规格表峰值是某一个时钟上的速率，形状扫描期间卡选择了高于规格表 2.52 GHz 的时钟。:numref:`sec_lm_accelerator_design` 的 160 TFLOP/s 属于另一次乘积，8,192 行和列的那一次。一次大复制搬大约 920 GB/s，规格表的 91%，CUDA 图里的一个计算核在搬动任何字节之前要 0.8 µs。（关于全归约的那一行是给本章后半的。）

### 三个基准（Three Benchmarks）

每一项工作负载得到一个十几行的基准。三者都从配置用随机权重建模型，因此什么也不下载，三者都返回以毫秒计的中位数和中位绝对偏差。

解码基准给一步计时，其中 $b$ 条序列各自用一个新词元，在 $L$ 个词元的缓存上做注意力。缓存预先分配并且是满的，因此这一步把每一个缓存字节读一次，这一步从 CUDA 图重放，因此它的计算核之间没有 Python 在跑。若你测量自己的机器，有一个细节值得警告。给定掩码时，Transformers 库的默认注意力路径，对组里的每一个查询头，把每一个缓存的键和值复制一次，对 Qwen3-8B 是四次。没有服务计算核这样做，这个测试台避开那条路径。

```{.python .input #workload-hardware-decode-bench}
%%tab pytorch
def hw_decode_bench(model, b, L, steps=64):  #@save
    """Milliseconds per decode step of b sequences at context L: median
    and MAD over steps replays of one CUDA graph."""
    token = torch.randint(model.config.vocab_size, (b, 1), device='cuda')
    with torch.inference_mode():
        cache, refill = d2l.hw_static_cache(model, b, L)
        position = torch.tensor([L], device='cuda')

        def step():  # the cache holds L tokens again: every replay is alike
            refill()
            model(token, past_key_values=cache, cache_position=position,
                  logits_to_keep=1)
        times = d2l._hw_time(step, steps, max_inner=1)  # events, graph
    ms, mad = d2l._hw_stats(times)  # median and MAD
    return dict(ms=ms, mad=mad)
```

预填充基准把一段随机词元的提示穿过前向传播，只保留最后一个位置的 logit，用 :numref:`sec_lm_hf_models` 的 `hf_prefill`。区间在那些 logit 存在时结束。我们把这个量叫做*预填充时间*（prefill time）。一项服务的首词元时间更长，多出分词（tokenization），以及请求在队列里等待的时间。

```{.python .input #workload-hardware-prefill-bench}
%%tab pytorch
def hw_prefill_bench(model, n, b=1, repeats=5):  #@save
    """Milliseconds to prefill b random prompts of n tokens: median and MAD
    after one warm-up."""
    ids = torch.randint(model.config.vocab_size, (b, n), device='cuda')
    start, stop = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    times = []
    for _ in range(1 + repeats):
        start.record()
        out = d2l.hf_prefill(model, ids, n, keep=1)[0]
        stop.record()
        stop.synchronize()
        times.append(start.elapsed_time(stop))
        del out
    ms, mad = d2l._hw_stats(times[1:])  # median and MAD
    return dict(ms=ms, mad=mad)
```

训练基准在随机词元上跑一次前向传播、一次反向传播和一步融合的 AdamW，纯 bf16。损失用 :numref:`sec_lm_data_path` 的 `chunked_lm_loss` 一块一块地算，因为单是 4,096 个词元的 logit 在 bf16 下就会占 1.2 GB，在 fp32 下是它的两倍。因为完整的训练状态装不进这张卡，Qwen3-8B 这一系列保留全部宽度，以及 36 层里的一层、两层或三层。于是一步的时间应当与层数成线性，我们在外推之前核对它确实如此。

```{.python .input #workload-hardware-train-bench}
%%tab pytorch
def hw_train_bench(model, b, s, repeats=10, warmup=3, chunk=2048):  #@save
    """Milliseconds per training step on b random sequences of s tokens:
    median and MAD."""
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4, fused=True)
    ids = torch.randint(model.config.vocab_size, (b, s + 1), device='cuda')

    def step():
        hidden = model.model(input_ids=ids[:, :-1]).last_hidden_state
        loss, n = d2l.chunked_lm_loss(hidden, model.lm_head.weight,
                                      ids[:, 1:], chunk=chunk)
        (loss / n).backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
    times = d2l._hw_time(step, repeats, graph=False, max_inner=1,
                         warmup=warmup)  # CUDA events around eager steps
    ms, mad = d2l._hw_stats(times)  # median and MAD
    return dict(ms=ms, mad=mad)
```

### 网格与对照（The Grid and a Control）

记录运行覆盖一张点的网格：Qwen3-8B 在批量 1 到 64、上下文 512、2,048 和 8,192 个词元上的解码，以及 Qwen3-0.6B 的解码；两个模型对 256 到 16,384 个词元提示的预填充；截断的 Qwen3-8B 在一条和两条 2,048 个词元的序列上的训练，以及整个 Qwen3-0.6B。权重和缓存超过卡的 90% 的点，按 `max_batch`，被切掉并列出。

```{.python .input #workload-hardware-grid}
%%tab pytorch
grid = d2l.hw_workload_grid('box')
```

这次运行有 51 个点。Qwen3-8B 网格的六个点和 Qwen3-0.6B 的一个点不存在，因为卡满了：这就是上一小节的那道墙，被一个基准碰上。

输出随后转向启动。在 PyTorch 默认的*即时*（eager）执行里，Python 启动每一个计算核。一次即时解码步，对 Qwen3-8B 是重放图的两倍长，对 Qwen3-0.6B 是七倍长。小模型的一次即时步测量的是 CPU。

预填充和训练我们仍然即时地跑，正如实践中所跑的那样。它们的每一个计算核在几百或几千行上工作，因此对大模型，启动是一步的一小份。对小模型则不是，关于启动下限的那一行说出有多少。每个模型的一份副本，层和计算核相同但宽度为 256——输出把它叫做窄孪生——几乎不给 GPU 留下任何事做，因此它的时间就是 CPU 启动这些计算核所需的时间。这个*启动下限*（launch floor）对 Qwen3-8B 的一次预填充大约是 35 ms，对 Qwen3-0.6B 的一个训练步大约是 100 ms。无论多短的提示，都不能比它的下限更快地被预填充。

随机权重表现得像训练过的吗？对照连续三次给 Qwen3-8B 在 $b = 1$ 和 $L = 2{,}048$ 下计时：用随机权重，用 Hub 上发布的权重，再用随机权重。两个随机臂测量运行之间的噪声。

```{.python .input #workload-hardware-real-weights}
%%tab pytorch
control = d2l.hw_weight_control('Qwen/Qwen3-8B', b=1, L=2048)
```

三个臂都要 19.3 ms，并跑同样的 2,189 个计算核。发布的权重与随机的相差几微秒，小于噪声。对稠密模型，GPU 不知道权重是否有意义，这正是允许本章从配置出发工作的原因。路由器是例外，因为它的选择就是它所学会的，这就是为什么我们在上面记录了一个训练过的。

对照也产生了我们与规格表的第一次比较：测得 19.3 ms，而开篇单元格算出的界限是 15.3。四毫秒，测得一步的五分之一，没有着落。模型的哪一个假定要负责？

### 一步的四个模型（Four Models of a Step）
:label:`subsec_lm_hw_model_ladder`

我们用四个模型来回答，每一个都给前一个加上一项，并且我们在每一个模型没有见过的点上给它打分。

- **M0** 是规格表屋顶线：上面的公式，用芯片表的速率。
- **M1** 用测得的 $P_\textrm{eff}$ 和 $\beta_\textrm{eff}$ 替换 $P$ 和 $\beta$。
- **M2** 加上启动，它们是测得的，不是拟合的。CUDA 图里的一次解码步花费它的计算核数乘以 $\alpha_k$，一次即时步至少要它的启动下限。
- **M3** 加上三个拟合因子：$\eta_\textrm{compute}$ 为模型真正跑的那些计算核缩放 $P_\textrm{eff}$，$\eta_\textrm{kv}$ 缩放注意力计算核读缓存的速率，$\kappa$ 缩放 $\alpha_k$。

M3 的三个参数在网格的每第三个点上拟合，51 个里的 17 个。下面所有误差都是另外 34 个点上的误差。方法 `launch` 是 M2 加到一步上的那一项，`fit_workload_models` 随后拟合四个模型并给它们打分。

```{.python .input #workload-hardware-launch}
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def launch(self, passes=1):
    """Kernel cost of passes forward passes on a calibrated chip (M2):
    kernels per forward times alpha_k (times a fitted kappa in M3)."""
    k = self.calib
    return (passes * k.get('kernels_per_step', 0) * k.get('alpha_k', 0.0)
            * k.get('kappa', 1.0))
```

```{.python .input #workload-hardware-ladder}
%%tab pytorch
fits = d2l.fit_workload_models(grid, calib, chip)
```

表的每一项是留出点上的中位数和最大相对误差。规格表屋顶线在中位数上差四分之一到三分之一，最多差 95%。现在看第二行。用测得的速率替换规格表的速率，听起来是三项改进里最科学的，它只帮三项工作负载里的一项。解码的中位误差从 27% 降到 20%，因为解码在等内存，而卡以规格表的 91% 复制。训练不变，预填充略微变差，因为卡最好的乘积快过它的规格表，而一次真实的预填充更慢。规格表的预测是界限，并且偏向快的一侧，因此测得的速率只在它低于规格表时才有帮助。

屋顶线数浮点运算和字节。它不数计算核，第三行显示这个省略的代价。有了测得的启动，最大误差从 60% 到 95% 之间降到 30% 到 40% 之间，解码的中位误差再次下降，从 20% 到 12%。我们批量为一的那一步是一个好例子。以测得的 920 GB/s 读 15.1 GB，比以规格表速率多 1.4 ms，这是 M1 的贡献。这一步的 2,189 个计算核，每个 0.8 µs，合计 1.8 ms，这是 M2 的贡献。缺掉的四毫秒里有三毫秒，不用拟合任何东西就找到了。

M3 把中位误差带到训练和解码的 3%、预填充的 9%。它把 Qwen3-8B 全部 18 个留出点预测到 15% 以内，Qwen3-0.6B 的 11 个里有 10 个。规格表模型一个也做不到。另外五个留出点是 Qwen3-0.6B 的即时步，模型对它们的预测就是启动下限本身，正如我们在窄副本上测得的。这些点检验的是下限而不是模型，因此单元格把它们分开计数：五个里有四个在 15% 以内。

剩下的两个最大误差都属于 Qwen3-0.6B，并且在两处模型都预测了过短的时间。输出没有点名这些点。运行的记录点了。一个是 8,192 个词元的预填充，预测短了 16%。那段提示落在小模型自己的交叉长度之外，那里注意力做的算术多于矩阵乘积。另一个是一个训练步，模型只能用启动下限来约束的五个之一，而下限比测得的一步低 30%。模型没有一项对应既不是权重也不是缓存的访存量：每一层写出的激活、乘积之间的逐元素工作，以及训练里被留下并读回的激活。小模型，每一次乘积里算术很少，正是这种省略显现的地方。我们认为它是两次失手的原因，尽管我们没有加上这一项去看。

三个参数吸收了什么？真实模型的乘积，以及它们周围的逐元素工作，大约以最好乘积速率的 0.7 运行。注意力计算核以复制速率的 0.95 读缓存。真实解码图里的一个计算核，大约花费一次裸复制那 0.8 µs 的两倍。这些是这张卡、这个库和这些形状的性质。一个带三个拟合数字的模型是一次校准，我们应当预期在另一块芯片上重复它，而不是把它的数字带到那里。

输出的最后几行核对截断的训练系列。一步的时间是层数的一条直线，到 0.4 ms 以内：对一条 2,048 个词元的序列，每层 22.9 ms 加上 118 ms。截距是一步里不依赖于深度的那一部分，主要是头和损失，连同优化器对嵌入和头的那一遍，它大到相当于五层。延长到 36 层，这条线给出完整 Qwen3-8B 每步 0.94 s。这是从三个测得的深度外推到任何 24 GB 卡都跑不了的一步，M3 为它预测 0.95 s。这一步大约每秒处理 2,200 个词元。在每个词元将近 50 GFLOP 时，这是大约三分之二的 MFU，按上面点明的两个约定。有两条序列时，这一步大约要 1.8 s，略少于两倍长。

## 吞吐量–交互性前沿（The Throughput-Interactivity Frontier）
:label:`subsec_lm_hw_frontier`

解码服务器的运营者控制一个数字，批量。每位用户看见词元以速率 $u = 1/t$ 到达，即*交互性*（interactivity），GPU 每秒产出 $T_\textrm{gpu} = b/t$ 个词元，即它的*吞吐量*（throughput）。更大的批量抬高第二个、压低第一个。一个以什么速率换成另一个？

在带宽情形——我们发现唯一要紧的那一种——一步要 $t = (W + b L k_\textrm{KV}) / \beta$。对 $u = 1/t$ 解出批量，得到 $b L k_\textrm{KV} = \beta / u - W$，再乘以 $u$，我们得到

$$
T_\textrm{gpu} \;=\; \frac{\beta - W u}{L k_\textrm{KV}}.
$$
:eqlabel:`eq_lm_hw_frontier`

前沿是一条直线。它在 $u = \beta / W$ 处到达 $T_\textrm{gpu} = 0$，即单流界限，没有任何批量超过它。它的斜率是 $-W / (L k_\textrm{KV})$。对 2,048 个词元上下文的 Qwen3-8B，斜率的大小是 50，因此一位接受每秒少一个词元的用户，让卡多产出 50 个。线的高度与 $1 / L$ 成正比：长四倍的上下文，在同样交互性下给出四分之一的吞吐量。两样东西结束这条线。计算屋顶把它封在 $T_\textrm{gpu} \le P / (2 N_\textrm{act})$，容量在 $b_\textrm{max}$ 处把它切断。一个词元的成本沿着这条线来读，因为一百万个词元要 $10^6 / T_\textrm{gpu}$ 个 GPU 秒。:citet:`Pope.Douglas.Chowdhery.ea.2023` 用这些术语分析了大模型延迟（latency）与每词元成本之间的权衡。

```{.python .input #workload-hardware-frontier-def}
%%tab pytorch
@d2l.add_to_class(ServingModel)  #@save
def frontier(self, L, batches):
    """Per-user and per-GPU tokens/s at each context in L and batch in
    batches and at the capacity limit max_batch(L); regime 'bw', 'compute'
    or 'infeasible' (beyond max_batch)."""
    rows = []
    for L_i in np.atleast_1d(L):
        b_max = self.max_batch(int(L_i))
        for b in sorted(set(np.atleast_1d(batches)) | {max(b_max, 1)}):
            t_c, t_m, t_l = self.decode_terms(int(b), int(L_i))
            t = max(t_c, t_m) + t_l
            regime = ('infeasible' if b > self.max_batch(L_i) else
                      'compute' if t_c > t_m else 'bw')
            rows.append(dict(b=int(b), L=int(L_i), user_tps=1 / t,
                             gpu_tps=b / t / self.n_chips, regime=regime))
    return pd.DataFrame(rows)

@d2l.add_to_class(ServingModel)  #@save
def gpu_s_per_mtok(self, b, L):
    """GPU-seconds per million generated tokens at batch b, context L."""
    return 1e6 * self.decode_step(b, L) * self.n_chips / b
```

下一个单元格在 M3 下为 RTX 4090 上的 Qwen3-8B 画出这条线，三个上下文，各自到它的 $b_\textrm{max}$，横轴是交互性，纵轴是吞吐量。网格的测得解码点是那些圆点。在每一个批量上都相同的启动时间，作用像额外的权重字节，因此 M3 的前沿仍是一条直线。

```{.python .input #workload-hardware-frontier}
%%tab pytorch
m_fit = d2l.ServingModel(cfg_8b, chip, calib=fits['calib']['Qwen/Qwen3-8B'])
front = m_fit.frontier(L=(512, 2048, 8192), batches=2**np.arange(8))
measured = d2l.plot_frontier(front, m_fit, measured=grid, fits=fits)
for L, p in measured.groupby('L'):  # W2: along b, per GPU up, per user down
    assert p.gpu_tps.is_monotonic_increasing, L
    assert p.user_tps.is_monotonic_decreasing, L
```

沿着每一条系列，吞吐量随批量上升，交互性随批量下降，正如单元格所断言。用拟合速率时，计算屋顶在每秒 8,200 个词元，大约是卡在 512 个词元时装得下的最好点吞吐量的三倍，因此它在这里什么也不封顶。在十个留出点上，模型的步时间落在测量的低 7% 到高 4% 之间。那很接近。它不在线上，输出显示这些点在哪里离开它。

从一条序列到两条，加上一到略多于两毫秒，比第二条序列的缓存所能解释的大约多一毫秒。我们在构建期间取过、本页不展示的一份计算核轨迹给出原因。在 $b = 1$ 时，库把每一个权重矩阵与一个向量相乘，用一个以复制速率读权重的计算核。从 $b = 2$ 起，它切换到给张量核心的矩阵计算核，它把每一次乘积拆成若干部分再加起来，并以稍慢一点的速度读同样的字节。屋顶线数字节。哪个计算核读它们，由库决定。

随后每多一条序列，代价都多于读它的缓存：在 512 个词元的上下文时 0.12 ms 对照模型的 0.09，在 2,048 时 0.39 对 0.35，在 8,192 时 1.49 对 1.39。超额在相对意义上于短上下文最大，大约 40%，那里测得的系列在大批量时弯到线的左边。我们没有测量它去了哪里。

### 沿这条线的成本（Cost along the Line）

组成批量对一个词元的成本做什么？单元格在 M3 下计算前沿的三个点。

```{.python .input #workload-hardware-gpu-seconds}
%%tab pytorch
L = 2048
b_cap = m_fit.max_batch(L)
points = {f'interactive, b = 1, L = {L:,}': (1, L),
          f'capacity limit, b = {b_cap}, L = {L:,}': (b_cap, L),
          'short context, b = 64, L = 512': (64, 512)}
for label, (b, context) in points.items():
    cost = m_fit.gpu_s_per_mtok(b, context)
    print(f'{label}: {round(cost, -2):,.0f} GPU-seconds per million tokens')
```

卡上独自一位交互用户，每百万词元花费 20,100 个 GPU 秒，即五个半 GPU 小时。在 17 条序列的容量极限上，同样的上下文花费 1,500，13 倍，每一条流大约慢五分之一。在 512 个词元的上下文和 64 条序列时，成本是 400。本章最后一节把 GPU 秒换成焦耳和美元。

## 对其他芯片的预测（Predictions for Other Chips）

模型是对一张卡拟合的，但它的公式接受芯片表的任何一行，它们说出每一项工作负载压在芯片的哪一个数字上。预填充需要 $P$ 并让算术单元忙碌，解码让它们闲着，需要 $\beta$ 和 $C$。因此一个机群可以给每一个阶段它自己的一池芯片 :cite:`Patel.Choukse.Zhang.ea.2023,Zhong.Liu.Chen.ea.2024`，服务系统那一章会回到这个想法。

前沿加上关于解码的两句话。点 $u = \beta / W$ 限制一位用户能得到什么。在硬件一侧，只有读自己权重更快的芯片才移动它，这就是 :numref:`sec_lm_accelerator_design` 那些只有 SRAM 的部件的情形，凡是延迟比芯片数目更要紧的地方。（在软件里，一步核对若干起草的词元也移动它。）在长上下文时线很短，因为 $b_\textrm{max}$ 是一小把序列。更多容量把它加长，这就是内存非常大的部件的情形，每个词元更小的缓存也一样（:numref:`sec_kv-cache-reduction`）。

最后，为训练挑选的芯片，是为它的 FLOP/s 和它的网络链路挑选的。装得进一个节点的稠密模型，在解码里让两者大都闲着。跨许多节点服务的大型混合专家则不然，因为它的专家在每一步经网络交换词元 :cite:`Liu.Feng.Xue.ea.2024`。

### 规格表界限与公开基准（A Datasheet Bound and a Public Benchmark）
:label:`subsec_lm_hw_other_chips`

对我们并不拥有的芯片，`ServingModel` 从它的规格表返回一个界限，没有启动，也没有拟合因子。真实的服务系统跑在这样的界限之下多远？一个公开基准让我们看。[InferenceX](https://github.com/SemiAnalysisAI/InferenceX)，SemiAnalysis 的，公布当前加速器上开放模型的每 GPU 解码吞吐量对交互性。我们使用它对 DeepSeek-R1-0528 结果的一份快照，一个有 DeepSeek-V3 架构的模型 :cite:`Liu.Feng.Xue.ea.2024`，在八块芯片上用 8 位权重和缓存，每位用户每秒 45 个词元，上下文大约 8,700 个词元。那个架构是带一个共享专家和多头潜在注意力（multi-head latent attention）的混合专家，即 :numref:`sec_kv-cache-reduction` 的压缩缓存，`n_params` 和 `kv_bytes_per_token` 的额外分支就是为它存在的。

```{.python .input #workload-hardware-other-chips}
%%tab pytorch
snap = d2l.inferencex_snapshot()
ranks = d2l.rank_against(snap, specs)
```

快照在这个设定下包含我们表里的两块芯片，H200 和 MI355X。它们的界限是每 GPU 每秒 514 和 1,744 个词元，基准测到 85 和 166。真实系统跑在界限之下 6 倍和 11 倍，我们无法把这个因子在它的两个来源之间划分。界限取仍给每位用户每秒 45 个词元的最大批量，而基准跑了 16 和 32 个并发请求。并且界限不知道服务系统的任何开销，我们上面测得的启动只是其中第一项。

模型确实像基准那样给两块芯片排序。那是一对，规格表不用任何模型就决定了它，因为 MI355X 在带宽、容量和 8 位算术上都领先。于是，规格表界限不是对速率的估计，它是否给出一个次序，我们无法从一对来说。在其他行里，B200 有界限而没有名次，因为快照在这个设定下不含它，H100 和 RTX 4090 无法在八块芯片上装下这个模型。Groq 那一行比其他的更弱：它数 3,647 块芯片的 SRAM 带宽，既不数它们的算术，也不数它们之间的链路。

### A100 上的网格（The Grid on an A100）
:label:`subsec_lm_hw_workloads_a100`

本节测过的一切都是在一张 RTX 4090 上测的。实验是为数据中心卡设计的，40 GB 的 A100 PCIe，下面的单元格已经准备好在那里把四个模型拟合到网格的 Qwen3-8B 部分，训练系列用两层、四层和六层，因为那张卡装得更多。它的状态行说这次运行还不存在（C-T2 是那次计划运行的代码）。在它存在之前，本节的 A100 那一列仍是一张规格表。
<!-- campaign: lm-hw-a100-workloads-v1 -->

```{.python .input #workload-hardware-a100-twin}
%%tab pytorch
fits_a100 = d2l.fit_workload_models(d2l.hw_campaign_log('a100-workloads'),
                                    chip=a100)
```

下面是我们的预期，写出来是为了让那次运行能够反驳它。从规格表：临界上下文靠近 510 个词元；2,048 个词元上下文时 64 条序列，好让 RTX 4090 不得不切掉的批量 32 和 64 的两个网格点被测到；批量为一的一步至少 9.9 ms，2,048 个词元的预填充至少 95 ms。从方法：一个校准过的模型，它的三个因子在 A100 的三分之一点上重新拟合，在留出点上落到 15% 以内，以及一个差得更多的规格表屋顶线，因为芯片变快时启动并不缩小。在一张 40 GB 的 A100 PCIe 卡上跑一次那张网格，裁定这一切。若校准过的模型在那里以 M0 在这里失败的方式失败，那三个因子就是一张卡的偶然，用这四步来校准就不是一个方法。
<!-- campaign: lm-hw-a100-workloads-v1 -->

本节有两次字节装不下。容量在计算能够之前很久就停住了解码批量，一个 8B 模型的训练状态超过这张卡好几倍。一台服务器的内存远多于它的 GPU，只是更慢、更远。哪些字节可以住在那里而不让芯片停顿，是 :numref:`sec_lm_memory_tiers` 的问题。

## 小结

训练、预填充和解码使用同一块芯片，并被它规格表的不同数字约束：训练受容量和 FLOP/s，预填充受 FLOP/s，解码受带宽，直到容量停住它。一次解码步的时间，是算术项和内存项里较大的那个，并受容量约束，:eqref:`eq_lm_hw_decode_step`。由此得出解码会变成计算受限的批量——在零上下文时就是脊点——以及临界上下文，对 Qwen3-8B 是几百个词元，超过它就永远不会。混合专家把持有的字节、所读的字节和被乘的参数分开，它每步的字节随批量增长，对真实路由器比对均匀路由更慢。对照一张 RTX 4090 上的测量，规格表屋顶线在中位数上差四分之一到三分之一；测得的速率只帮解码，测得的启动代价帮每一项工作负载，三个拟合因子把留出点上的中位误差带到训练和解码的 3%、预填充的 9%。在带宽情形里，每 GPU 的吞吐量对每位用户每秒的词元是一条直线，沿着它，组成批量把一个词元的成本降低一个数量级，测得的点落在它的几个百分点以内。

## 练习

1. **混合专家的解码极限。** 在 :eqref:`eq_lm_hw_decode_step` 里，让一步所读的权重字节依赖于批量，$W(b)$。
    1. 对一个专家之外有 $W_s$ 字节、有 $n_\textrm{moe}$ 层、每层 $E$ 个各 $W_e$ 字节的专家、一个词元使用其中 $K$ 个的模型，在均匀路由下写出 $W(b)$。它在 $b = 1$ 和 $b \to \infty$ 时的值是多少？
    1. 证明 $L_\textrm{crit}$ 保持 :eqref:`eq_lm_hw_l_crit` 的形式，分子是激活参数。用 `d2l.ServingModel(cfg_moe, chip)` 为 RTX 4090 上的 Qwen3-30B-A3B 计算它，与 Qwen3-8B 的 626 个词元相比较，并从两个模型的计数解释差别。
    1. 方法 `b_star` 使用 $b = 1$ 时所读的字节。对低于 $L_\textrm{crit}$ 的上下文，找出 :eqref:`eq_lm_hw_decode_step` 两项数值相等的批量，一次用均匀覆盖，一次用 `cov.coverage`。`b_star` 的值小了多少倍，为什么测得的路由器给出两者里较小的 $b^*$？（`cov.coverage` 在抽取过的最大批量——256 条散文序列——之外保持它的值。说出那对路由器假定了什么。）
   :exlabel:`ex_lm_hw_work-moe-limits`

1. **交叉提示长度。**
    1. 当模型的宽度加倍、深度和注意力头保持不变时，$n_\times$ 怎样变？用 `d2l.ServingModel(cfg_06b, chip).prefill_crossover()` 为 Qwen3-0.6B 计算 $n_\times$。本节网格的哪些提示长度落在它之外？
    1. 对 Qwen3-8B 和 Qwen3-0.6B，一段 16,384 个词元的提示的浮点运算里，注意力占多大份额？拟合因子 $\eta_\textrm{compute}$ 对两种算术是一个数字。你对它给小模型长提示的预测有什么预期，正文报告了什么？
    1. 在哪个提示长度以下，RTX 4090 上 Qwen3-8B 的一次预填充在 `prefill_time` 里受带宽约束？用脊点表达这个答案。
   :exlabel:`ex_lm_hw_work-crossover`

1. **手算前沿。** 使用 RTX 4090 的规格表（$\beta = 1{,}008$ GB/s，$\mu C = 21.6$ GB），以及对 Qwen3-8B，持有的 16.4 GB 权重、所读的 15.1 GB，以及 $k_\textrm{KV} = 144$ KiB。
    1. 在 $L = 2{,}048$ 时，计算线到达 $T_\textrm{gpu} = 0$ 的点、它的斜率、$b_\textrm{max}$，以及在 $b_\textrm{max}$ 处的交互性和吞吐量。
    1. 计算 $b = 1$ 和 $b_\textrm{max}$ 时每百万词元的 GPU 秒。拟合过的模型印出 20,100 和 1,500。M1 到 M3 的哪些项解释这个差别？
    1. 证明不依赖于批量的启动时间 $t_\ell$ 让前沿仍是一条直线，并给出它的新斜率和它到达零的点。
    1. 一项服务承诺每位用户至少每秒 $u_0$ 个词元。证明这个承诺和容量都限制缓存的字节 $b L k_\textrm{KV}$，限制的量不依赖于 $L$，因此在每一个上下文上都是同一个在约束。它们在哪个 $u_0$ 切换？对 $u_0 = 40$ 和 $u_0 = 60$，给出 2,048 和 8,192 个词元上下文时最便宜的运行点。
   :exlabel:`ex_lm_hw_work-frontier`

1. **全深度训练步。** 截断系列对一条 2,048 个词元的序列给出每层 22.9 ms 加上 118 ms。
    1. 正文把外推的 36 层一步的 MFU 估计为大约三分之二。用 `d2l.TrainStepModel(cfg_8b, chip).mfu` 计算它。对照 $P_\textrm{eff}$ 再算一次，并把因果注意力按全部计（`d2l.mfu` 把约定作为参数）。三者里你会报告哪一个，你会在旁边写什么？
    1. 模型有 82 亿参数。在测得的复制速率下，AdamW 每个参数 14 字节的访存量要多久，损失每个 logit 40 字节的要多久？各自占 0.94 s 的多大份额？提出对训练步的一处改动，缩小两者里较大的那个。
    1. 对混合配方重复这一步的估计，它的优化器每个参数搬 28 字节。在 $\mu = 0.9$ 下，在任何激活之前，多少张 40 GB 的卡必须共享它的状态，这一步于是获得一张卡所没有的哪些访存量？
   :exlabel:`ex_lm_hw_work-train-step`

1. [code] **缓存的增长。** 构建 `d2l.hw_random_model('Qwen/Qwen3-0.6B')`，并对固定批量，为 512 到 8,192 之间的若干 $L$ 分配 `d2l.hw_static_cache(model, b, L)`。
    1. 在每次分配之后记录 `torch.cuda.memory_allocated()`，对 $L$ 拟合一条线，并把它的斜率与来自 `kv_bytes_per_token` 的 $b\, k_\textrm{KV}$ 相比较。
    1. 在每个 $L$ 上跑 `d2l.hw_decode_bench`，并对 $L$ 拟合步时间。斜率对应什么带宽，它与你的卡的复制速率相比如何？
    1. 两个拟合各自的截距里是什么？
   :exlabel:`ex_lm_hw_work-cache-growth`

1. [code] **即时解码与启动差距。** 对随机权重、$L = 2{,}048$ 的 Qwen3-0.6B，在批量 1、8 和 32 上给 `d2l.hw_eager_decode` 和 `d2l.hw_decode_bench` 计时。
    1. 两者的差别在批量上是常数吗？你的答案对时间去了哪里说明什么？
    1. 把差别除以一步的计算核数（`d2l.hf_step_kernels` 数它们），并把结果与 :numref:`tab_rules_of_thumb` 的每次调用主机时间以及 $\alpha_k$ 相比较。
    1. 从 Qwen3-8B 的 2,189 个计算核和你的每次调用主机时间，预测批量为一时 Qwen3-8B 的即时步，并与网格印出的两倍因子相比较。
   :exlabel:`ex_lm_hw_work-eager`

1. [code] **浮点运算计数的约定。** 在 `torch.utils.flop_counter.FlopCounterMode` 下跑一个小的因果模型的前向传播，一次用短序列，一次用长八倍的序列。
    1. 计数器包含注意力得分吗？它对因果掩码把它们减半吗？从计数如何随序列长度增长来判断两者。
    1. 把计数与带和不带 `causal_half=True` 的 `d2l.flops_per_token(cfg, T=s)` 相比较，并与 $2N$ 相比较。
    1. 对 Qwen3-8B，在 4,096 和 32,768 个词元的序列上，这些约定相差多少？写一句能让你发表的 MFU 可复现的话。
   :exlabel:`ex_lm_hw_work-flop-conventions`

1. **小十分之一的缓存。** 用 $k$ 为 Qwen3-8B 每个词元的字节，构建 `d2l.ServingModel(cfg_8b, chip, kv_bytes_override=k // 10)`。
    1. 在本节的三个上下文上重新计算 $L_\textrm{crit}$、$b_\textrm{max}$ 和前沿。线的三个特征里哪些移动：它到达零的点、它的斜率，还是它的终点？
    1. 在哪些上下文上，$b^*$ 现在在 RTX 4090 上先于 $b_\textrm{max}$ 到来，从而计算屋顶封住这条线？那里每百万词元的成本变成多少？
    1. 压缩缓存必须在注意力能用它之前展开，这抬高注意力每读一字节的浮点运算。用你选择的一个强度，给 `decode_terms` 加上一项注意力，并找出使这一项改变你对前两部分答案的那个强度。
   :exlabel:`ex_lm_hw_work-small-cache`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §22.3]{.kicker}

训练、预填充与解码工作负载<br>**要求 · 解码步 · 计算受限批量 · 临界上下文 · 专家覆盖 · 校准 · 前沿**
:::
:::

::: {.slide title="批量为一时闲着，脊点之前很久就满了"}
[问题]{.kicker}

一张 RTX 4090 在读一个字节的时间里做 164 次浮点运算，这是它的脊点，一个权重矩阵在批量 128 和 256 之间变成计算受限。解码服务器能收集 164 位用户，并让 Qwen3-8B 跑在计算屋顶上吗？

@!workload-hardware-opening

::: {.d2l-note}
只有一位用户时，矩阵单元在一步里工作 0.6%。有 8,192 个词元的上下文时，只装得下四位用户。规格表的哪一个数字约束每一项工作负载？
:::
:::

::: {.slide title="三项工作负载读三个规格表数字"}
[想法]{.kicker}

训练、预填充和解码坐在脊点的不同侧，并以不同方式填满内存，因此各自被一块芯片的不同数字约束。

| 工作负载 | 一步 | 受什么约束 | RTX 4090 上的 Qwen3-8B |
|---|---|---|---|
| 训练 | 每个词元 $6N$ 次浮点运算；每个参数 8 或 16 字节状态 | 容量 $C$，然后 $P$ | 24 GB 卡上 65.5 GB 状态 |
| 预填充 | 对每一个提示词元，各层每个矩阵参数 2 次浮点运算 | $P$ | 2,048 个词元至少 180 ms |
| 解码 | 读权重和每一条序列的缓存 | $\beta$，然后 $C$ | 一位用户每个词元至少 15.3 ms |
:::

::: {.slide title="从配置数出来的计数"}
[参数与字节]{.kicker}

每一项要求都从模型配置里的形状数出来。不需要权重。

| 计数 | 含义 | Qwen3-8B，bf16 |
|---|---|---|
| 持有的权重 | 每一个参数 | 82 亿，16.4 GB |
| $N_\textrm{act}$ | 一个词元被乘上的参数：激活的那些减去嵌入表，嵌入表是一次查找 | 76 亿 |
| $W$ | 一次解码步所读的权重字节：除嵌入表以外的全部 | 15.1 GB |
| $N_\textrm{body}$ | $N_\textrm{act}$ 减去输出头：一次预填充的乘积 | 69.5 亿 |
| $k_\textrm{KV}$ | 每个词元 $2\, n_\textrm{layers} H_\textrm{kv} d_h b_\textrm{el}$ 字节缓存，每个数 $b_\textrm{el}$ 字节 | 144 KiB |
| $\mu C$ | 可用内存，$\mu = 0.9$ | 24 GB 里的 21.6 GB |
:::

::: {.slide title="预填充：一项线性的和一项来得晚的二次的"}
[预填充]{.kicker}

一段 $n$ 个词元的提示穿过模型一次：

$$F_\textrm{prefill}(n) = 2 N_\textrm{body}\, n + 2\, n_\textrm{layers} H d_h\, n^2 + 2 V d$$

- **矩阵乘积、因果注意力、头一次。** 因果掩码把每个头的 $4 n^2 d_h$ 次浮点运算减半。
- **交叉**在 $n_\times = N_\textrm{body} / (n_\textrm{layers} H d_h)$：对 Qwen3-8B 是 47,000 个词元。远在它之下，时间几乎与提示成正比。
- **权重每字节约 $n$ 次浮点运算：** 预填充坐在计算屋顶上，需要 FLOP/s，不需要带宽。

::: {.d2l-note}
我们给前向传播计时，直到最后一个位置的 logit，即预填充时间。一项服务的首词元时间还要加上分词和排队。
:::
:::

::: {.slide title="训练：浮点运算、状态与访存量"}
[训练]{.kicker}

训练同时需要 $P$、$\beta$ 和 $C$，状态摊到几块芯片上之后还需要网络。纯 bf16 和混合配方是不同的算法：一个 bf16 权重会丢掉远低于自身 1% 的更新。

| 项 | 计数 | Qwen3-8B |
|---|---|---|
| 浮点运算 | 每个词元 $6N$ 加上注意力 | 4,096 个词元时每个词元 50 GFLOP |
| 状态，纯 bf16 | 每个参数 8 字节 | 65.5 GB |
| 状态，混合精度 | 每个参数 16 字节：bf16 权重和梯度，fp32 主权重和矩 | 131 GB |
| 优化器访存量，以 $\beta$ 计 | 每步每个参数 14 或 28 字节 | 逐元素：没有张量核心 |
| 损失访存量，以 $\beta$ 计 | 按计数每个 fp32 logit 40 字节；单独计时，损失搬得更多 | 每个词元 6 MB，2,048 个词元 12 GB |
| 经网络的梯度 | $2N$ 字节，每份副本大约搬两次 | 只在多块芯片上 |
:::

::: {.slide title="两块芯片上 Qwen3-8B 的要求"}
[两张规格表]{.kicker}

RTX 4090 是我们测量的卡。A100 那一列从引述的规格表算出。

@!workload-hardware-cards

::: {.d2l-note}
训练状态两张卡都装不下。预填充跟着 bf16 峰值走，165 和 312 TFLOP/s。批量为一的解码跟着带宽走。
:::
:::

::: {.slide title="解码步：算术与内存里较慢的那个"}
[模型]{.kicker}

一步为 $b$ 条各有 $L$ 个词元上下文的序列各自产出一个词元：

$$t(b, L) = \max\left(\frac{2 N_\textrm{act}\, b}{P},\; \frac{W + b L k_\textrm{KV}}{\beta}\right) \quad\textrm{subject to}\quad W + b L k_\textrm{KV} \le \mu C$$

- **算术：** $b$ 个词元乘以矩阵参数。
- **内存：** 权重一次，$W$ 字节，无论批量多大，以及每一条序列自己的缓存。
- **墙：** 所读的也必须装得下。（卡持有 16.4 GB 权重，一步读 15.1 GB。公式对两者都写成 $W$。）

::: {.d2l-note .rule}
在 $b = 1$ 时这就是单流界限，每个词元的字节除以 $\beta$：RTX 4090 上 2,048 个词元上下文的 Qwen3-8B 为 15.3 ms。
:::
:::

::: {.slide title="两种内存受限的解码"}
[易错处]{.kicker}

“解码是内存受限的”是真的，并且意味着两件事。注意力自己的算术可以省掉：每一个缓存的数与它那一组的 $g$ 个查询头在一次乘加里相遇，每字节缓存 $2g / b_\textrm{el}$ 次浮点运算，对 Qwen3-8B 是 4，对照 164 的脊点。

| | 小批量 | 长上下文 |
|---|---|---|
| 占主导的字节 | 权重，$W$ | 缓存，$b L k_\textrm{KV}$ |
| 被批量共享 | 是：一次读取服务每一条序列 | 否：每一条序列读自己的 |
| 加入一位用户时每个词元的成本 | 下降 | 不变 |
:::

::: {.slide title="计算受限批量就是以序列计的脊点"}
[批量与上下文极限]{.kicker}

令两项相等并对 $b$ 求解，用脊点 $R = P / \beta$：

$$b^* = \frac{W}{2 N_\textrm{act} / R - L k_\textrm{KV}}$$

- $2 N_\textrm{act} / R$ 是一份预算：矩阵单元在一个词元上工作时内存交出的字节。每一条序列把它的 $L k_\textrm{KV}$ 花在自己的缓存上，$b^*$ 条序列剩下的加起来等于 $W$。
- 没有上下文、bf16 权重：$W = 2 N_\textrm{act}$，因此 $b^* = R$。
- 超过临界上下文，什么也不剩下：

$$L_\textrm{crit} = \frac{2 N_\textrm{act}}{R\, k_\textrm{KV}}$$

::: {.d2l-note .rule}
RTX 4090 上的 Qwen3-8B：15.1 GB / 164 = 每条序列 92 MB，每个词元 144 KiB，因此预算在大约 630 个词元之后花完。
:::
:::

::: {.slide title="容量在计算之前约束" layout="tall-output"}
[来自规格表的极限]{.kicker}

@!workload-hardware-decode-limits

::: {.d2l-note}
在 512 个词元时，RTX 4090 会在批量 898 变成计算受限，而它装得下 69。每条序列每步一个新词元时，解码受带宽约束，直到被容量停住。
:::
:::

::: {.slide title="混合专家：字节随批量增长"}
[专家覆盖]{.kicker}

::: {.cols .vc}
::: {.col}
- 总参数决定容量，激活的决定浮点运算。一步的字节落在两者之间，并随批量增长。
- $b$ 个词元的均匀路由，每层碰到 $$E\,\bigl(1 - (1 - K/E)^b\bigr)$$ 个专家：对 $K = 8$，在 $b \approx 11$ 时是 128 的一半。
- Qwen3-30B-A3B 在真实文本上的路由器碰到得更少：在 $b = 8$ 时是均匀计数的 0.8（散文）和 0.65（代码），在 64 时大约 0.7 和 0.6。
:::

::: {.col .fig}
@!workload-hardware-moe[out=2]
:::
:::
:::

::: {.slide title="用测得路由器的每步字节"}
[Qwen3-30B-A3B，61 GB 权重]{.kicker}

2,048 个词元上下文时的所读字节和预言步时间，用均匀路由和测得的散文覆盖。

@!workload-hardware-moe-bytes

::: {.d2l-note}
一条流读 6.1 GB，不到稠密 Qwen3-8B 所读的一半。在批量 64 时，一步读 42 GB，公式说 60，省下四分之一的一步。这些时间把一张 RTX 4090 的规格表带宽用到这些字节上。它们不是测量，这张卡也装不下这个模型。
:::
:::

::: {.slide title="校准：测出来的芯片"}
[从规格表到测量]{.kicker}

三个数字替换规格表：最快的 bf16 乘积、最大的复制，以及 CUDA 图里一个计算核的固定代价。

@!workload-hardware-calibrate

::: {.d2l-note}
172 TFLOP/s 高于规格表，因为卡在这种负载下抬高时钟。规格表峰值是某一个时钟上的速率。
:::
:::

::: {.slide title="三个基准与一个对照"}
[规程]{.kicker}

- **解码：** 每条序列一个新词元，在一份满的、预先分配的缓存上；这一步从 CUDA 图重放，因此计算核之间没有 Python 在跑。
- **预填充：** 一段提示穿过前向传播，最后一个位置的 logit。
- **训练：** 前向、反向和融合的 AdamW，纯 bf16，带分块损失；Qwen3-8B 的 36 层里的 1 到 3 层，因为状态装不下。

@!workload-hardware-real-weights

::: {.d2l-note}
对稠密模型，GPU 不知道权重是否有意义。对计时，带随机权重的配置就够了。
:::
:::

::: {.slide title="网格：51 个点与启动下限" layout="tall-output"}
[记录运行]{.kicker}

@!workload-hardware-grid

::: {.d2l-note .warn}
小模型的一次即时步测量的是 CPU：对 Qwen3-0.6B 是图步的 7 倍。宽度 256、计算核相同的模型给出启动下限，对 Qwen3-8B 的一次预填充大约 35 ms。
:::
:::

::: {.slide title="一步的四个模型"}
[四毫秒去了哪里？]{.kicker}

批量为一的一步测得 19.3 ms，按规格表至少 15.3 ms。每个模型加上一项，全部在留出点上打分。

| 模型 | 加上 | 拟合 |
|---|---|---|
| M0 | 规格表的 $P$ 和 $\beta$ | 无 |
| M1 | 测得的速率：172 TFLOP/s 和 921 GB/s | 无 |
| M2 | 启动：图里计算核数乘以 $\alpha_k$，即时步用启动下限 | 无，测得 |
| M3 | 算术速率上的因子（$\eta_\textrm{compute}$）、缓存读取速率上的因子（$\eta_\textrm{kv}$）以及计算核代价上的因子（$\kappa$） | 51 个点里 17 个上的 3 个参数 |
:::

::: {.slide title="留出误差：启动最要紧" layout="tall-output"}
[屋顶线不数计算核]{.kicker}

@!workload-hardware-ladder

::: {.d2l-note}
测得的速率（M1）只帮解码：卡以规格表的 91% 复制，批量为一的一步上 1.4 ms。测得的启动（M2）加上 1.8 ms，2,189 个计算核各 0.8 µs。缺掉的 4 毫秒里的三毫秒，什么也没拟合。
:::
:::

::: {.slide title="前沿是一条直线"}
[吞吐量对交互性]{.kicker}

每位用户看见每秒 $u = 1/t$ 个词元，GPU 产出 $T_\textrm{gpu} = b/t$。在带宽情形里，消去批量得到

$$T_\textrm{gpu} = \frac{\beta - W u}{L k_\textrm{KV}}$$

- **在 $u = \beta / W$ 处为零：** 单流界限，没有任何批量超过它。
- **斜率 $-W / (L k_\textrm{KV})$：** 对 2,048 个词元的 Qwen3-8B 是 50。每位用户每秒少一个词元，卡就多 50 个。
- **高度与 $1/L$ 成正比：** 四倍上下文，四分之一吞吐量。
- **两个终点：** 计算屋顶 $P / (2 N_\textrm{act})$ 和容量极限 $b_\textrm{max}$。
:::

::: {.slide title="测得的点靠近这条线，并不在线上"}
[一张 RTX 4090 上的 Qwen3-8B]{.kicker}

::: {.cols .vc}
::: {.col}
- 线：校准过的模型，直到 $b_\textrm{max}$。圆点：测得。
- 在 10 个留出点上，模型的步时间在测量的低 7% 到高 4% 之间。
- 从一条序列到两条：大约多 1 ms。一份计算核轨迹（未展示）发现库从向量计算核切换到张量核心矩阵计算核。
- 随后每多一条序列，在 512 个词元时花费 0.12 ms，对照模型的 0.09。原因没有测量。
:::

::: {.col .fig .big}
@!workload-hardware-frontier[out=2]
:::
:::
:::

::: {.slide title="沿这条线的每百万词元 GPU 秒"}
[成本]{.kicker}

一百万个词元要 $10^6 / T_\textrm{gpu}$ 个 GPU 秒。

@!workload-hardware-gpu-seconds

::: {.d2l-note}
独自一位用户每百万词元花费五个半 GPU 小时。把卡填到 17 条序列便宜 13 倍，每一条流大约慢五分之一。
:::
:::

::: {.slide title="这条线对硬件说了什么"}
[四个后果]{.kicker}

前沿的每一个特征指向一类芯片。

| 观察 | 后果 |
|---|---|
| 预填充让 $P$ 忙碌；解码让它闲着，要 $\beta$ 和 $C$ | 预填充和解码各自一池芯片 |
| 没有任何批量给一位用户超过 $\beta / W$ | 延迟比芯片数目更要紧的地方，用只有 SRAM 的部件 |
| 长上下文时 $b_\textrm{max}$ 是一小把序列 | 长上下文用内存非常大的部件 |
| 训练芯片为 FLOP/s 和网络链路挑选 | 一个节点上稠密模型的解码让两者闲着；摊到许多节点的混合专家使用链路 |
:::

::: {.slide title="规格表界限对照公开基准"}
[其他芯片]{.kicker}

InferenceX，DeepSeek-R1-0528，八块芯片上的 8 位权重和缓存，每位用户每秒 45 个词元。真实系统跑在规格表界限之下 6 倍和 11 倍，界限取满足该速率的最大批量，并且不知道任何开销。在两者都排序的那一对上，次序相符，单靠规格表就决定了它。

| 芯片 | 界限，每 GPU 词元/秒 | InferenceX | 两者里的名次 |
|---|---|---|---|
| MI355X | 1,744 | 166 | 1 |
| H200 SXM | 514 | 85 | 2 |
| B200 | 1,577 | 不在快照里 | 未排序 |
| H100 SXM，RTX 4090 | 模型装不进八块芯片 | | |
:::

::: {.slide title="待定：A100 PCIe 40 GB 上的网格"}
[一个待核对的预测]{.kicker}

尚未运行。在一张 A100 PCIe 40 GB 上跑一次 Qwen3-8B 网格，裁定每一行。在那之前，A100 是一张规格表。

| 量 | 来源 | 预测 |
|---|---|---|
| 临界上下文 | 规格表 | 大约 510 个词元 |
| 2,048 个词元时的最大批量 | 规格表 | 64，RTX 4090 装得下 17 |
| 2,048 个词元时批量为一的解码步 | 规格表 | 至少 9.9 ms |
| 2,048 个词元的预填充 | 规格表 | 至少 95 ms |
| 校准过的模型，留出点 | 方法 | 15% 以内 |
| 规格表屋顶线，留出点 | 方法 | 差得更多 |
:::

::: {.slide title="核对：极限、斜率与专家"}
[核对]{.kicker}

1. 一块芯片的脊点是 300 FLOP/字节。一个稠密 bf16 模型有 100 亿矩阵参数，每个词元 100 KiB 缓存。它的临界上下文是多少？
2. Qwen3-8B 读 15.1 GB 权重，每个词元缓存 144 KiB。在 8,192 个词元的上下文时，它的前沿斜率是多少？
3. 一个路由器把每个词元均匀地送到 128 个专家里的 8 个。批量 4 每层碰到多少个专家？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** (1) $2 \cdot 10^{10} / (300 \cdot 102{,}400) \approx 650$ 个词元。(2) $15.1\ \textrm{GB} / (8{,}192 \cdot 144\ \textrm{KiB}) \approx 12.5$。(3) $128\,(1 - 0.9375^4) \approx 29$。
:::
:::
:::

::: {.slide title="小结：一块芯片上的三项工作负载"}
[要点]{.kicker}

| 问题 | 回答 | RTX 4090 上的 Qwen3-8B |
|---|---|---|
| 什么约束训练？ | 容量，然后 FLOP/s | 65.5 或 131 GB 状态；2,048 个词元一步 0.94 s，外推 |
| 什么约束预填充？ | FLOP/s | 注意力在 47,000 个词元时等于矩阵乘积 |
| 什么约束解码？ | 带宽，然后容量 | 临界上下文 626 个词元；2,048 个词元时 17 条序列 |
| 混合专家改变什么？ | 字节随批量增长 | Qwen3-30B-A3B：$b = 1$ 时 6.1 GB，64 时 42 GB |
| 规格表模型有多好？ | 差 25% 到 35%；校准之后 3% 到 9% | 测得 19.3 ms，对照 15.3 |
| 组成批量交换什么？ | 用交互性换吞吐量，沿着一条线 | 每百万词元从 20,100 降到 1,500 个 GPU 秒 |
:::
