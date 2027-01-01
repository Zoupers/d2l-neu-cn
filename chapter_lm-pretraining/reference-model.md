# 参考预训练运行（The Reference Pretraining Run）
:label:`sec_lm_reference_model`

有了 :numref:`sec_lm_data_path` 的数据路径，我们可以开始它为之而建的那份工作。这份工作会占用四块 GPU 一个晚上，没有人会盯着它。第二天早上会有一份文件，每一步一行数字，而某人——往往不是启动这次运行的人——必须据此判定运行是否顺利。日志（log）应当包含什么？在运行健康时，它的每一列应当读出什么？而当运行不健康时，日志又显示什么？

本节的想法是，前两个问题可以在运行开始之前回答。参数（parameter）的个数、每个词元（token）的算术、第一步的损失（loss）、一次 AdamW 更新的大小、一个注意力头（attention head）所能产生的最大得分（score）：每一项都有一个我们可以在纸上算出的值，然后都可以对照运行来检查。偏离其预言的那一列，是日志里值得读的部分，而一次偏离有一个机制。配方本身并不新：它的配料来自优化（optimization）和 Transformer 两章，我们在用到的地方用一句话重述每一项。新的是把运行本身当作研究对象。

这次运行训练本章的*参考模型*（reference model），一个有 1.38 亿个参数的解码器（decoder）。我们先构建模型并数清它的代价。然后我们训练它，并阅读它的日志、它的检查点（checkpoint），以及本章末尾会用到的一组更小的运行。最后我们把学习率（learning rate）抬高直到训练（training）失败，因为参考运行，正如我们即将看到的，提供不了可供研究的失败。

```{.python .input #reference-model-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #reference-model-the-reference-pretraining-run-1}
%%tab pytorch
import collections
import dataclasses
import pandas as pd
import tempfile
import time
import warnings
from torch.utils.flop_counter import FlopCounterMode
```

在解释任何事情之前，让我们向完成的日志询问这次运行最糟的一刻：梯度（gradient）范数（norm）相对于它之前一百步的中位数最大的那一步。若那次事件温和，不到中位数的三倍，单元格就转向本节末尾才会遇到的第二次运行：同一个模型，以十倍学习率训练 500 步。对那次运行，它报告损失最远高于参考运行的那一步。

```{.python .input #reference-model-opening}
%%tab pytorch
MILD, DELTA = 3, 0.3  # a mild event; a loss failure: DELTA above baseline
log = d2l.reference_run_log()
event = d2l.gradient_event(log, mild=MILD, delta=DELTA)
print(f'largest gradient event: step {event.step} (hour {event.hour:.1f}), '
      f'norm {event.ratio:.1f}× its running median'
      + (' (mild)' if event.mild else ''))
print(f'{event.source}, step {event.at}: largest attention logit '
      f'{event.max_logit:.0f} (layer {event.layer})')
change = (f'loss non-finite at step {event.nonfinite}' if event.nonfinite
          else f'loss change over the next 200 steps: {event.dloss:+.3f}')
print(f'{event.source}: {change}')
```

6,000 步里最糟的事件，是一个梯度范数为其近期中位数 2.9 倍，发生在最初十分钟之内，当时学习率仍在预热（warmup）。此外什么都没有发生。一次健康的运行是无聊的，它的日志也应当如此。

于是单元格去看十倍学习率的那次运行。那里最大的注意力 logit——进入模型任何一处注意力（attention）softmax 的最大得分——读出 131，大约是参考运行曾经记录过的最大值的三倍。现在看第三行：接下来 200 步的平均损失比此前各步低 1.8 奈特（nat）。一个读损失曲线的人看到一次训练得很好的运行，到目前为止它也确实如此。只有 logit 那一列显示出参考运行从未进入的一种状态。它是否无害，我们在本节最后一部分再问。要问得出来，我们需要一份比损失更多列的日志，并且需要知道每一列应当读出什么。

## 参考模型及其代价（The Reference Model and Its Cost）

前三项预言只关乎模型本身，在任何数据穿过它之前：它的大小、它的算术，以及它的第一个损失。

### 配置（The Configuration）

参考模型是 :numref:`sec_lm_d2l_checkpoint` 从一个已发布检查点移植过来的那类解码器：带均方根归一化（root mean square normalization, RMSNorm）的前置归一化（pre-norm）块、旋转位置、SwiGLU 前馈层（feed-forward layer），以及分组查询注意力（grouped-query attention, GQA），其中若干查询头共享一个键头和一个值头。它有 $L = 18$ 个宽度 $d = 768$ 的块。每个块有 $H = 12$ 个宽度 $d_h = 64$ 的查询头，它们共享 $H_{kv} = 4$ 个键值头，以及一个宽度 $f = 2{,}048$ 的前馈层。词表（vocabulary）是 :numref:`subsec_lm_tok_reference` 的参考分词器（tokenizer）的词表，$V = 32{,}768$ 个词元，输入嵌入（embedding）与输出层共享一个矩阵。一个训练窗口持有 $T = 4{,}096$ 个词元，我们把它简写为 4K。这个大小是一种折中：大到 4K 词元的窗口和共享的键值头有意义，又小到四块各 24 GB 的 GPU 能在一个晚上训练它。

一次运行不只是一个架构（architecture），因此它的描述在代码里有两部分。`Arch` 持有上面那些数。`PretrainConfig` 加上决定一次运行的其余一切：批量（batch）、学习率调度（schedule）、AdamW 的设定，以及运行记录和保存什么。它的大多数字段是日志和检查点的选项。现在可以略读，等到后面某个单元格用到其中一项时再查。

```{.python .input #reference-model-config}
%%tab pytorch
#@save
Arch = collections.namedtuple('Arch',
                              'L d H H_kv d_h f vocab T rope_base qk_norm tie')

@dataclasses.dataclass  #@save
class PretrainConfig:
    """One pretraining run: the architecture, the batch (in sequences of
    arch.T tokens), the WSD schedule, AdamW, and what the run saves."""
    preset: str
    arch: Arch
    steps: int
    global_batch: int
    micro_batch: int
    peak_lr: float
    warmup: int
    decay: int
    final_lr: float = 0.0
    betas: tuple = (0.9, 0.95)
    eps: float = 1e-8
    wd: float = 0.1
    clip: float = 1.0           # None: log the gradient norm, never clip
    clip_from: int = None       # clip after this many updates (None: all)
    z_loss: float = 1e-4
    dtype: str = 'bf16'
    compile: bool = True
    ddp: bool = False
    probe_every: int = 50       # update RMS per module
    stats_every: int = 50       # attention logit and entropy, log Z
    val_every: int = 250
    val_tokens: int = 2 ** 21
    ckpt_steps: tuple = ()      # bf16 weights after these steps
    state_steps: tuple = ()     # full training state after these steps
    state_every: int = 0        # and every state_every steps (last two kept)
    branches: tuple = ()        # (from_step, decay_steps) after the main run
    data: str = '100m'
    data_seed: int = 0
    seed: int = 0
    out_dir: str = None

    def accum(self, world):
        """Micro-batches per step on each of world GPUs."""
        if self.global_batch % (self.micro_batch * world):
            raise ValueError(f'{self.global_batch} sequences do not split '
                             f'into {world} x {self.micro_batch}')
        return self.global_batch // (self.micro_batch * world)
```

本章的模型和运行是*预设*（preset），两张表里的行，一张是形状，一张是调度。函数 `r2_config` 构建一个预设的配置，关键字参数替换单个字段，后面的单元格就是这样改学习率或随机种子（seed）的。

```{.python .input #reference-model-preset-tables}
%%tab pytorch
#@save
R2_ARCHS = {  # L, d, H, H_kv, f, qk_norm, T (head width 64, V = 32,768)
    'r2': (18, 768, 12, 4, 2048, False, 4096),
    'r2_short': (18, 768, 12, 4, 2048, False, 4096),
    't1': (8, 384, 6, 2, 1024, False, 1024),
    'fp8': (8, 768, 12, 4, 2048, True, 1024),
    'ladder-25m': (8, 384, 6, 2, 1024, False, 4096),
    'ladder-54m': (10, 576, 9, 3, 1536, False, 4096),
    'ladder-88m': (10, 768, 12, 4, 2048, False, 4096)}

#@save
R2_SCHEDULES = {  # sequences per step, steps, warmup, decay, peak LR, data
    'r2': (128, 6000, 300, 900, 6e-4, '4b'),
    'r2_short': (128, 2000, 100, 300, 6e-4, '4b'),
    't1': (64, 1526, 76, 229, 1e-3, '100m'),
    'fp8': (16, 1221, 60, 183, 1e-3, '100m'),
    'ladder-25m': (64, 1920, 48, 288, 1e-3, '4b'),
    'ladder-54m': (64, 4141, 104, 621, 8e-4, '4b'),
    'ladder-88m': (64, 6721, 168, 1008, 7e-4, '4b')}

#@save
def r2_config(preset='r2', **overrides):
    """The PretrainConfig of a preset; keyword arguments replace fields."""
    L, d, H, H_kv, f, qk_norm, T = R2_ARCHS[preset]
    arch = Arch(L, d, H, H_kv, d // H, f, 32768, T, 1e4, qk_norm, True)
    B, steps, warmup, decay, lr, data = R2_SCHEDULES[preset]
    # the largest micro-batch that fits a 24 GB card (r2 at 8 does not)
    micro = 16 if T < 4096 else 4 if preset.startswith('r2') else 8
    cfg = PretrainConfig(preset, arch, steps, B, micro_batch=micro,
                         peak_lr=lr, warmup=warmup, decay=decay, data=data,
                         **d2l._preset_saves(preset))
    return dataclasses.replace(cfg, **overrides)
```

```{.python .input #reference-model-presets}
%%tab pytorch
print(f'{"preset":>10} {"L":>3} {"d":>4} {"heads":>5} {"f":>5} {"T":>5} '
      f'{"batch tokens":>12} {"steps":>5} {"tokens":>13}')
for preset in R2_ARCHS:
    c = r2_config(preset)
    a, B = c.arch, c.global_batch * c.arch.T
    print(f'{preset:>10} {a.L:>3} {a.d:>4} {f"{a.H}/{a.H_kv}":>5} {a.f:>5} '
          f'{a.T:>5} {B:>12,} {c.steps:>5} {B * c.steps:>13,}')
```

本节里有三类行要紧。第一行 `r2` 是参考运行：6,000 步，每步 128 个窗口，总共大约 31.5 亿（3.15B）个词元。下面凡是表里打印 `r2` 的地方，都指参考模型。行 `t1` 是*小型预设*：一个 8 个块、宽度 384 的模型，窗口为 1,024 个词元，在一亿个词元上训练。它在一块 GPU 上几分钟就能训练完，因此我们负担得起把它训练许多次，用若干随机种子，以及会毁掉它的学习率。三行 `ladder` 是参考窗口上的更小模型；它们等到我们读完参考运行再出现。行 `r2_short` 和 `fp8` 本节不用。

### 参数（Parameters）

那是多少个参数？逐项数清它们是本节的第一项预言，也是最容易检查的。在每个块里，注意力的查询投影和输出投影是大小为 $d \times Hd_h$ 的矩阵，键和值投影是 $d \times H_{kv}d_h$。SwiGLU 有三个大小为 $d \times f$ 的矩阵，一个块的两个 RMSNorm 各有一个带 $d$ 个条目的增益向量。没有任何一层有偏置（bias）。绑定的嵌入只计一次，最终的 RMSNorm 再加 $d$：

$$
N = L\left(2dHd_h + 2dH_{kv}d_h + 3df + 2d\right) + Vd + d.
$$
:eqlabel:`eq_lm_ref_params`

用参考模型的数，每个块持有 6,292,992 个参数，嵌入持有 25,165,824 个。单元格求值公式，在 PyTorch 的 `meta` 设备（device）上构建模型——它保留形状、不分配内存——并计数。代码把这个计数称作 `P`。我们写 $N$，并把 $P$ 留给一块 GPU 的峰值吞吐量，正如 :numref:`sec_perf_model` 所做的。

```{.python .input #reference-model-param-count}
%%tab pytorch
cfg = r2_config('r2')
L, d, H, H_kv, d_h, f, V = (cfg.arch.L, cfg.arch.d, cfg.arch.H,
                            cfg.arch.H_kv, cfg.arch.d_h, cfg.arch.f,
                            cfg.arch.vocab)
P_formula = L * (2 * d * H * d_h + 2 * d * H_kv * d_h + 3 * d * f + 2 * d
                 + 2 * d_h * cfg.arch.qk_norm) + V * d + d
with torch.device('meta'):  # shapes only, no memory
    P = sum(p.numel() for p in d2l.PackedGPT.from_arch(cfg.arch).parameters())
assert P == P_formula
D = cfg.steps * cfg.global_batch * cfg.arch.T
print(f'parameters: {P_formula:,} (formula) = {P:,} (counted)')
print(f'embedding share: {V * d / P:.1%}')
print(f'tokens per parameter: {D / P:.1f}')
```

公式与计数一致到最后一个参数。嵌入持有其中的 18.2%；若用 GPT-2 词表的 50,257 个词元，它会持有四分之一，这是小模型更适合小词表的原因之一。这次运行对每一个参数读取 22.7 个词元。

### 每个词元的浮点运算与 MFU（FLOPs per Token and MFU）

第二项预言是算术。:numref:`sec_scaling-laws` 数出训练每个词元 $6N$ 次浮点运算（floating-point operation, FLOP）：一个有 $n$ 个权重（weight）的矩阵，在前向传播（forward pass）每个词元花费 $2n$ 次运算，在反向传播（backward pass）花费 $4n$ 次。两处细化使这个计数精确到足以与一台机器比较。只有做乘法的矩阵才花费什么，因此我们把 $N$ 换成 $N_{\textrm{mm}}$，即块矩阵和输出层的参数，把增益排除在外。并且注意力计算得分。对每个词元和每个块，$H$ 个头与键形成 $T$ 个宽度 $d_h$ 的内积，然后是 $T$ 个值的加权和。这在前向传播是 $4Hd_hT$ 次运算，在训练中是其三倍，因此每个词元的训练浮点运算次数是

$$
F = 6N_{\textrm{mm}} + 12LHd_hT.
$$
:eqlabel:`eq_lm_ref_flops`

嵌入矩阵表明参数与浮点运算是不同的东西。它进入 $N$ 一次，进入 $N_{\textrm{mm}}$ 一次，但理由不同。作为输入嵌入，它是一次查表，不花费算术。作为输出层，它是与全部 $V$ 行的一次矩阵乘积，是模型里最大的单一乘积。

第二项遵循一种约定，即 :citet:`chowdhery2022palm` 的约定：它按完整的 $T \times T$ 得分矩阵收费，尽管一个因果模型只需要对角线以下的一半。跳过被掩码那一半的实现做的工作更少，`causal_half=True` 就是那样计数的。这个选择不是细节。它对参考模型把 $F$ 改变超过五分之一，对小型预设改变十分之一，而每一个利用率数字都随之改变。我们把约定说一次，即完整矩阵，并在各处使用下面的函数。

把一次运行每秒完成的浮点运算次数，除以硬件所能完成的最多，得到*模型浮点运算利用率*（model FLOPs utilization, MFU）：

$$
\textrm{MFU} = \frac{(\textrm{tokens per second}) \cdot F}{(\textrm{number of GPUs}) \cdot P}.
$$

这里 $P$ 是一块 GPU 在这次运行的数字格式下的峰值算术吞吐量，即 :numref:`sec_perf_model` 的计算屋顶。对一块在 bf16 下做乘法的 RTX 4090，它是 165 TFLOP/s。MFU 为一半，是说 GPU 本可以做的算术里有一半进入了 $F$ 所计数的乘积。

```{.python .input #reference-model-flops}
%%tab pytorch
#@save
def flops_per_token(arch, T=None, causal_half=False):
    """Training FLOPs per token, 6 N_mm + 12 L H d_h T, of an Arch or a
    Transformers config (divide by 3 for a forward pass). N_mm counts the
    matrix parameters (the head once more when untied); T=None leaves out
    the attention scores; causal_half halves them."""
    L, d, H, H_kv, d_h, f, V, tie = d2l._arch_fields(arch)
    N_mm = L * (2 * d * H * d_h + 2 * d * H_kv * d_h + 3 * d * f) + V * d
    N_mm += 0 if tie else V * d
    attn = 0 if T is None else 12 * L * H * d_h * T // (2 if causal_half
                                                        else 1)
    return 6 * N_mm + attn

#@save
def mfu(tokens_per_s, arch, peak_flops, n_gpus=1, *, T=None,
        causal_half=False):
    """Model FLOPs utilization: achieved training FLOP/s over the peak of
    n_gpus; T defaults to the arch's sequence length, if it has one."""
    T = T if T is not None else getattr(arch, 'T', getattr(arch, 'seq_len',
                                                           None))
    F_tok = flops_per_token(arch, T=T, causal_half=causal_half)
    return tokens_per_s * F_tok / (peak_flops * n_gpus)
```

公式对吗？PyTorch 可以计数它所执行的运算的浮点运算次数。我们在它的计数器下跑一次前向和一次反向，仍在 `meta` 设备上，那里什么都不计算。

```{.python .input #reference-model-flops-check}
%%tab pytorch
T = cfg.arch.T
with torch.device('meta'):  # shapes only: no memory, no arithmetic
    model = d2l.PackedGPT.from_arch(cfg.arch)
    X = torch.randint(V, (1, T))
with FlopCounterMode(display=False) as counter:
    logits = model(X)
    F.cross_entropy(logits.flatten(0, 1).float(), X.flatten()).backward()
F_formula = flops_per_token(cfg.arch, T=T)
F_counted = counter.get_total_flops() / T
print(f'formula: {F_formula:,} FLOPs per token')
print(f'counted: {F_counted:,.0f}')
print(f'ratio: {F_counted / F_formula:.3f}')
```

两个数完全相同，每个词元 1.51 GFLOP，而这没有看起来那么令人印象深刻。PyTorch 的计数器只对矩阵乘积有公式，注意力也包括在内，并且它按完整的方阵给注意力收费，这正是我们的约定。因此一致只说明公式在乘积之中没有一项是错的或漏掉的。它并不说明一步不花费别的：归一化（normalization）、softmax 以及每一个逐元素（elementwise）运算，两边都不计数。我们很快会遇到它们的代价，作为我们测得的 MFU 与 1 之间距离的一部分。也注意两项如何比较。在 4K 词元的窗口上，注意力得分是算术的 45%，因此第二项在这里对 $6N$ 并不是一个小修正。

### 初始化时的损失（The Loss at Initialization）

第三项预言是日志将打印的第一个数。初始化（initialization）时，嵌入矩阵的条目是从标准差（standard deviation）$\sigma = 0.02$ 的正态分布中独立抽取的。最终的 RMSNorm 把一个单位 RMS 的向量 $\mathbf{h}$ 交给输出层，也就是平方长度为 $d$。词元 $w$ 的输出 logit 是 $\mathbf{h}$ 与嵌入矩阵第 $w$ 行的内积，而嵌入矩阵也是输出层，因此 logit 是方差（variance）为 $d\sigma^2$ 的独立正态变量。损失是它们指数之和的对数减去目标的 logit。目标的 logit 平均为零，而 $V$ 个正态变量的指数之和接近 $V$ 乘以它们的均值，$e^{d\sigma^2/2}$。因此

$$
\ell_0 \approx \ln V + \frac{d\sigma^2}{2} = 10.40 + 0.15 = 10.55.
$$

第一项是在词表上均匀猜测的损失。第二项说模型开始时略差于均匀，因为随机 logit 偏好某些错误词元。

```{.python .input #reference-model-init-loss}
%%tab pytorch
sigma = 0.02  # the initialization's standard deviation
predicted = math.log(V) + d * sigma ** 2 / 2
torch.manual_seed(0)
model = d2l.PackedGPT.from_arch(cfg.arch)
measured = d2l.val_loss(model, cfg, tokens=4 * T)  # four sequences
assert abs(measured - predicted) < 0.1
print(f'predicted: {predicted:.2f}')
print(f'measured: {measured:.2f}')
```

在四个窗口上测得的损失是 10.53。这是本节最便宜的测试。一个新模型若第一个损失离其预言超过十分之一奈特，就在初始化或损失里有故障，一次前向传播就能找到它。

## 训练循环及其日志（The Training Loop and Its Log）

其余预言关乎运行，要检查它们，我们需要训练模型并写下日志的循环。循环所记录的，正是我们三个问题中第一个的答案，因此我们在阅读它所写下的东西之前先构建它。

### 调度与参数组（The Schedule and the Parameter Groups）

学习率遵循 :numref:`sec_scheduler` 的预热–平稳–衰减（warmup–stable–decay）调度。它在最初 300 步线性上升，停在峰值 $6 \times 10^{-4}$，并在最后 900 步线性降到零。我们把这三部分称作*预热*、*平稳阶段*和*衰减*。平稳阶段里没有任何东西依赖于运行会有多长，我们稍后用这一性质，把一次运行在若干长度上收尾。AdamW 只对矩阵施加权重衰减（weight decay）；嵌入和增益被豁免（:numref:`subsec_adamw-what-not-to-decay`）。

我们全程使用 AdamW，不把它与其他优化器（optimizer）赛跑。别人已经以一节所不能及的仔细做过。对照仔细调过的 AdamW，对整块矩阵做预条件（preconditioning）的优化器，例如 Muon（:numref:`sec_muon`），对 1 亿参数的模型大约快 1.4 倍达到同一损失，而这一优势在 12 亿时缩小到大约 1.1 倍 :cite:`Wen.Hall.Ma.ea.2025`。这样大小的因子是受欢迎的，并且它不改变一份日志应当读出什么。一道练习在小型预设上尝试 Muon。

```{.python .input #reference-model-wsd}
%%tab pytorch
#@save
def wsd_lr(step, total, warmup, decay, peak, final=0.0):
    """Warmup-stable-decay: linear warmup, constant peak, linear decay to
    final over the last decay steps."""
    if step < warmup:
        return peak * (step + 1) / warmup
    if step < total - decay:
        return peak
    return final + (peak - final) * (total - step) / decay

#@save
def param_groups(model, wd):
    """AdamW groups: weight decay on the matrices, none on embeddings,
    position tables and gains."""
    decay, rest = [], []
    for name, p in model.named_parameters():
        no_decay = p.ndim < 2 or name.split('.')[0] in ('token_emb', 'pos_emb')
        (rest if no_decay else decay).append((name, p))
    return [dict(params=[p for _, p in g], names=[n for n, _ in g],
                 weight_decay=w) for g, w in ((decay, wd), (rest, 0.0))]
```

```{.python .input #reference-model-groups-check}
%%tab pytorch
groups = param_groups(model, cfg.wd)
n_t, n_p = ([len(g['params']) for g in groups],
            [sum(p.numel() for p in g['params']) for g in groups])
print(f'decayed tensors: {n_t[0]} ({n_p[0]:,} parameters); not decayed: '
      f'{n_t[1]} ({n_p[1]:,})')
steps = (0, cfg.warmup - 1, cfg.steps - cfg.decay,
         cfg.steps - cfg.decay // 2, cfg.steps - 1)
lrs = [wsd_lr(t, cfg.steps, cfg.warmup, cfg.decay, cfg.peak_lr)
       for t in steps]
print(f'lr at steps {", ".join(map(str, steps))}: '
      + ', '.join(f'{lr:.2e}' for lr in lrs))
```

块的 126 个矩阵，带 1.13 亿个参数，被衰减。另外 38 个张量（tensor），即嵌入和 37 个增益向量，不被衰减。学习率在第一步、预热结束、衰减开始和中间、以及最后一步，都如计划读出。

### 一步（One Step）

参考运行的一步不能一次装进一块 GPU。它的 128 个窗口分到四块 GPU 上，每块 GPU 把它的 32 个窗口作为八个各含四个的*微批量*（micro-batch）来处理，并累积梯度。:numref:`sec_lm_data_path` 表明累积的损失必须除以什么：整步的有效目标个数，跨所有微批量和所有 GPU。于是梯度是按词元加权的均值，并且等于一个大批量的梯度。下面的函数把这个计数作为 `n_valid` 接收。

除了累积，这一步里还有三件事值得一提。损失包括 :citet:`chowdhery2022palm` 的 z 损失（$z$-loss），即对输出 softmax 在 logit $o_w$ 上的归一化子 $Z = \sum_w e^{o_w}$ 的对数施加 $10^{-4}(\ln Z)^2$ 的惩罚。这一惩罚阻止输出 logit 整体漂移（:numref:`subsec_practice-spikes`），并且这一步返回 $\ln Z$ 的均值，以便观察漂移。梯度范数在裁剪（clipping）*之前*记录：在 1.0 处裁剪会重新缩放每一个范数超过 1 的梯度，而被裁剪的范数会把日志读者正在寻找的增长藏起来。并且 `clip_from` 可以在一次运行中间打开裁剪，本节末尾的一个实验需要这一点。

```{.python .input #reference-model-step}
%%tab pytorch
#@save
def pretrain_step(model, optimizer, micro_batches, cfg, n_valid, step=None):
    """One step on this rank's micro-batches; n_valid is the step's global
    count of valid targets, so the gradient is the token-weighted mean over
    every rank and micro-batch. step counts the updates before this one,
    as state_steps does, so clipping at cfg.clip starts at log step
    cfg.clip_from + 1. Returns loss, pre-clip norm, clipped and the mean
    log-partition log_z of the output softmax."""
    world, nll, lse = d2l._rank_world()[1], 0.0, 0.0
    for k, mb in enumerate(micro_batches):
        ctx = d2l.PackCtx(mb['doc_ids'], mb['pos_ids'])
        with d2l._no_sync(model, k < len(micro_batches) - 1):  # sync last
            with torch.autocast(mb['input_ids'].device.type, torch.bfloat16,
                                enabled=cfg.dtype == 'bf16'):
                H, W = model(mb['input_ids'], ctx, return_hidden=True)
                loss, _, part, part_lse = d2l.chunked_lm_loss_and_nll(
                    H, W, mb['labels'], z_loss=cfg.z_loss, return_lse=True)
            (loss * world / n_valid).backward()  # DDP averages the ranks
        nll, lse = nll + part.detach(), lse + part_lse.detach()
    on = step is None or cfg.clip_from is None or step >= cfg.clip_from
    clip = (cfg.clip if on else None) or math.inf
    params = [p for g in optimizer.param_groups for p in g['params']]
    norm = torch.nn.utils.clip_grad_norm_(params, clip)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    loss, log_z = d2l._all_reduce_sum(torch.stack([nll, lse])) / n_valid
    return dict(loss=loss, grad_norm=norm, clipped=norm > clip, log_z=log_z)
```

### 循环（The Loop）

循环设定学习率，从 :numref:`sec_lm_data_path` 的流取出这一步的批量，调用 `pretrain_step`，并记录一行。在那条流里，一步的批量只依赖于文件、随机种子和步，此外什么都不依赖，因此一次运行的任何一步都可以再演一遍，本节最后一部分会这样做许多次。下面是循环记录什么，以及多久一次。

- 每一步：损失、裁剪前的梯度范数、这一步是否被裁剪、每秒词元数，以及 MFU。
- 每 50 步：对每一种模块（module），它刚刚收到的更新的 RMS。
- 每 50 步，参考运行里每 10 步：对每个块，最大注意力 logit 和注意力权重的平均熵（entropy）——当查询只注意少数键时它很低——连同输出 softmax 的平均 $\ln Z$。
- 每 250 步：大约两百万个留出（held-out）词元上的验证损失（validation loss）。

注意力统计需要一提。快速注意力计算核（kernel）返回注意力的输出，从不返回它的得分，因此循环显式计算得分，每块 GPU 一条训练序列。监视器因此看到批量的一个样本，可能错过其中最大的 logit。

循环还写下两类文件。一个*检查点*持有权重。一个完整*状态*持有权重、优化器的矩、步，以及数据中的位置，也就是继续下去仿佛什么都没发生所需的一切。从一个状态，一次运行可以恢复、重放，或被给予一个不同的结尾。`hooks` 是每一步之后调用的函数；后面的单元格用它们记录批量并重新缩放权重。对多块 GPU 和文件的处理在库类 `_PretrainRun` 里。

```{.python .input #reference-model-pretrain}
%%tab pytorch
#@save
def pretrain(model, stream, cfg, val_fn=None, hooks=(), resume=None):
    """Train model on stream under cfg, then each of cfg.branches from its
    saved state; one row per step (a DataFrame). resume: a state file, or
    'auto' for the latest one in cfg.out_dir."""
    run = d2l._PretrainRun(model, stream, cfg, val_fn, resume)
    for seg in run.segments():  # the main run, then each branch
        for step in range(seg.start, seg.total):
            lr = wsd_lr(step, seg.total, cfg.warmup, seg.decay, cfg.peak_lr,
                        cfg.final_lr)
            for group in run.optimizer.param_groups:
                group['lr'] = lr
            t0 = time.perf_counter()
            batch, micro, n_valid = run.batch(step)  # this rank's part
            t1 = time.perf_counter()
            before = run.snapshot(step)  # weights before, at probe steps
            out = pretrain_step(run.model, run.optimizer, micro, cfg, n_valid,
                                step)
            row = dict(step=step + 1, tokens=(step + 1) * run.step_tokens,
                       lr=lr, **out)
            run.record(seg, row, batch, before, t1 - t0, t0)
            for hook in hooks:
                hook(step, run.raw, run.optimizer, batch, row)
            if run.stopped(row):  # a non-finite loss ends the segment
                break
    return run.finish()
```

循环的两项性质可以在 CPU 上、一个有两个块的玩具模型上几秒内检查。第一，累积不得改变这一步：一个含八个窗口的微批量，与四个各含两个的微批量，应当给出相同的损失。

```{.python .input #reference-model-loop-checks}
%%tab pytorch
train = d2l.reference_shards('100m')
toy = d2l.Arch(L=2, d=32, H=4, H_kv=2, d_h=8, f=64, vocab=V, T=32,
               rope_base=1e4, qk_norm=False, tie=True)

def toy_run(micro, out_dir=None, hooks=(), resume=None):
    c = PretrainConfig('toy', toy, steps=40, global_batch=8, micro_batch=micro,
                       peak_lr=3e-3, warmup=4, decay=8, dtype='fp32',
                       compile=False, probe_every=0, stats_every=0,
                       val_every=0, state_steps=(20,), out_dir=out_dir)
    torch.manual_seed(0)
    model = d2l.PackedGPT.from_arch(toy, backend='sdpa')
    stream = d2l.PackedStream(train, toy.T, c.global_batch)
    return pretrain(model, stream, c, hooks=hooks, resume=resume)

full, micro4 = toy_run(8), toy_run(2)  # one micro-batch of 8, four of 2
assert (full['loss'] - micro4['loss']).abs().max() < 1e-4
print(f'accumulation 1 vs 4: max |Δ loss| = '
      f'{(full["loss"] - micro4["loss"]).abs().max():.1e}')
```

两次运行的损失相差 $2 \times 10^{-6}$，这是舍入。第二，一个被杀掉的作业必须恢复到相同的批量上。这里经典的无声失败，是一次恢复的运行其调度从第零步重新开始。这样的运行会训练，它的损失看起来合理，而它的学习率直到结束都是错的。单元格在作业于第 20 步写下状态之后立刻杀掉它，再启动它，并与一个从未被打断的作业相比较。

```{.python .input #reference-model-loop-resume}
%%tab pytorch
seen = collections.defaultdict(dict)  # run: {step: its batch}
def keep(run):
    return lambda step, model, opt, batch, row: seen[run].__setitem__(
        row['step'], batch['input_ids'])

class Crash(Exception):
    pass

def crash_after_20(step, model, opt, batch, row):
    if row['step'] == 20:
        raise Crash  # the job dies after writing its step-20 state

full = toy_run(8, hooks=[keep('full')])
with tempfile.TemporaryDirectory() as job:
    try:
        toy_run(8, job, hooks=[crash_after_20])
    except Crash:
        pass
    resumed = toy_run(8, job, hooks=[keep('resumed')], resume='auto')
same = all(torch.equal(seen['full'][t], b) for t, b in seen['resumed'].items())
assert same and len(seen['resumed']) == 20
print(f'resume at step 20: batches {"identical" if same else "differ"}, '
      f'max |Δ loss| = {(full["loss"] - resumed["loss"]).abs().max():.1e}')
```

恢复的作业看到同样的 20 个批量，并且在 CPU 上、fp32 下，报告相同的损失直到最后一位。

### 小型预设的三个随机种子（Three Seeds of the Small Preset）
:label:`subsec_lm_ref_noise`

在阅读参考运行之前，我们需要一把尺子。当两次运行以相差 0.02 奈特的损失结束时，那是一个差别吗？答案取决于本应相同的两次运行相差多少，而弄清这一点的唯一办法，是把同一配置训练若干次。对参考模型我们负担不起，因此我们对小型预设这样做：三个随机种子，各自有自己的初始化和自己的数据顺序。

```{.python .input #reference-model-t1-runs}
%%tab pytorch
t1 = d2l.launch_pretrain([r2_config('t1', seed=s) for s in (0, 1, 2)],
                         n_gpus=1)
t1_cfg = r2_config('t1')
print(f'{"seed":>4} {"val loss":>8} {"val bits per byte":>17} '
      f'{"tokens/s":>8} {"MFU":>5}')
finals = []
for seed, g in t1[t1['run'] == 't1'].groupby('seed'):
    stable = g[g['step'].between(t1_cfg.warmup + 1,
                                 t1_cfg.steps - t1_cfg.decay)]
    finals.append(g['val_loss'].dropna().iloc[-1])
    bpb = d2l.val_bpb(finals[-1], t1_cfg)
    print(f'{seed:>4} {finals[-1]:8.3f} {bpb:17.3f}'
          f' {stable["tok_s"].median() / 1e3:7.0f}k '
          f'{stable["mfu"].median():5.2f}')
t1_spread = max(finals) - min(finals)
print(f'spread (max − min): {t1_spread:.3f}')
```

三次运行结束时彼此相差在 0.012 奈特之内。这个*种子散布*（seed spread），最大最终损失减去最小最终损失，是本章其余部分的尺子。当两次运行之间差别的 95% 区间不含零时，我们称它为*已分辨*（resolved）（:numref:`subsec_lm_eval_paired`）。在我们没有区间的地方，一个差别只有在它是种子散布的若干倍时才算数，任何更小的都是噪声。

这把尺子带着两点保留。三次运行给出散布的一个粗糙估计。并且我们将把参考模型——它大了五倍多，并且读取三十倍的词元——按小模型的散布来要求，没有更好的理由，只因为我们负担不起测量它自己的。这是大胆的一步。下面依赖它的比较落在散布的九倍及以上，因此即便散布大上若干倍，它们也会存活。

表的其余列很快就能读。第三列把损失表示成文本的每字节比特（bits per byte），它不依赖于分词器（:numref:`sec_lm_scoring`）。最后两列说小模型训练有多快：大约每秒 170,000 个词元，MFU 为 0.19。GPU 所提供的算术有五分之四未被使用。一旦我们有了参考运行的对应数字，我们就回到这个数。

### 参考运行的日志（The Reference Run's Log）

现在看运行本身。它在四块 RTX 4090 GPU 上训练，四块的梯度在每一步平均，如同 :numref:`sec_multi_gpu_concise`。它的日志随书发布。函数 `launch_pretrain` 返回给定配置的一次运行的已提交日志，正如它对上面三个随机种子所做的，并且只在请求时才训练。

```{.python .input #reference-model-reference-run}
%%tab pytorch
log = d2l.launch_pretrain(r2_config('r2'), n_gpus=4)
main = log[log['run'] == log['run'].iloc[0]]
run_cfg = r2_config(main['run'].iloc[0])  # t1 while the run is pending
stable = main[main['step'].between(run_cfg.warmup + 1,
                                   run_cfg.steps - run_cfg.decay)]
q1, med, q3 = stable['mfu'].quantile([0.25, 0.5, 0.75])
hours = (main['time'].iloc[-1] - main['time'].iloc[0]
         + main['step_s'].iloc[0]) / 3600
end = main['val_loss'].dropna().iloc[-1]
last = main.filter(like='max_logit_').dropna(how='all').iloc[-1].astype(float)
gpu = main['gpu'].iloc[0].replace('NVIDIA GeForce ', '')
print(f'tokens: {main["tokens"].iloc[-1]:,} in {main["step"].iloc[-1]:,} '
      'steps')
print(f'wall clock: {hours:.1f} h on {main["world"].iloc[0]} × {gpu} '
      f'(restarts: {main["job_start"].nunique() - 1})')
print(f'MFU (stable phase, median [IQR]): {med:.2f} [{q1:.2f}, {q3:.2f}]')
print(f'final val loss: {end:.2f} (bits per byte: '
      f'{d2l.val_bpb(end, run_cfg):.3f})')
print(f'largest attention logit at the end: {last.max():.0f} '
      f'(layer {int(last.idxmax().rsplit("_", 1)[1]) + 1})')
print(f'steps clipped: {main["clipped"].mean():.0%}')
```

这次运行花了 3.8 小时，从未重启。它结束于每个词元 3.03 奈特的验证损失，略低于每字节一比特。日志在两百万个留出词元上计算这个损失。后面两个单元格在验证集（validation set）的其他样本上给同一个最终检查点打分，一百万个词元和整个集合，并打印 3.031 和 3.015。第三位属于样本，不属于模型。

这次运行的 MFU 是 0.55：四块 GPU 峰值算术的略多于一半，进入了 $F$ 所计数的矩阵乘积和注意力得分。把这与小型预设的 0.19 比较。硬件相同，代码也相同。不同的是模型。小模型的一步由短窗口上的小矩阵乘积组成，它们远低于 GPU 的峰值运行（:numref:`sec_perf_model`），并且它时间的更大一部分花在浮点运算计数所排除的运算上。MFU 是模型与机器合在一起的性质。只对一个模型引用它，对另一个模型几乎说明不了什么。

只有 2% 的步被裁剪，结束时最大的注意力 logit 是 28。下一个单元格把日志的主要各列对照步画出。虚线标出预热结束和衰减开始。

```{.python .input #reference-model-dashboard}
%%tab pytorch
boundaries = (run_cfg.warmup, run_cfg.steps - run_cfg.decay)
d2l.plot_run_log(log, ['loss', 'grad_norm', 'rms', 'max_logit', 'mfu'],
                 marks=boundaries)
```

从上往下读这些面板。损失从预言的 10.5 下降，并在衰减开始时再弯一次。梯度范数从靠近 10 开始，在预热期间降到 1 以下，在平稳阶段保持平坦，并在衰减中随学习率下降。它只在最初几百步超过裁剪阈值，被裁剪的那 2% 就在那里。最大注意力 logit 在预热期间升到略高于 40，然后安定在 30 附近。它并不增长，我们稍后会看到增长是什么样。MFU 是一条平坦的线，在平稳阶段后半有若干凹陷，任何其他面板都没有对应：无论是什么拖慢了那些步，都不是模型。中间那个面板，更新的大小，值得单独一小节。

### 按模块的更新大小（Update Size by Module）

一次更新应当多大？对 Adam，在一个极端情形里有一个干净的答案。Adam 把梯度的运行均值除以它的平方的运行均值的平方根。假定一个坐标的梯度是纯噪声：步与步之间独立，均值为零，方差固定。分母于是接近梯度的标准差。分子用权重 $(1-\beta_1)\beta_1^k$ 对过去的梯度取平均，这样一个平均的方差是梯度的方差乘以 $(1-\beta_1)^2\sum_k \beta_1^{2k} = (1-\beta_1)/(1+\beta_1)$。以学习率为单位来度量，一个梯度是噪声的坐标的更新因此有 RMS

$$
\sqrt{\frac{1-\beta_1}{1+\beta_1}} = 0.229 \quad \textrm{for } \beta_1 = 0.9.
$$

我们把 0.229 称作*噪声值*（noise value）。在另一个极端，一个步与步之间保持不变的梯度给出一个学习率的更新（:numref:`sec_adam`）。因此每个单位学习率的更新 RMS 说出一个模块的梯度有多少在步与步之间是一致的。循环对每一种模块记录它，作为跨块的中位数，并且去掉了权重衰减。下面的单元格用两种单位比较平稳阶段与衰减：每个单位学习率，以及*绝对*，意思是乘以该阶段的学习率。

```{.python .input #reference-model-update-size-by-module-1}
%%tab pytorch
#@save
def update_rms_by_phase(log, cfg, stable_from):
    """Medians per module kind of the logged update RMS (columns rms_<kind>,
    in units of the learning rate) over the stable phase (steps stable_from
    to the decay's start) and the decay; abs_<phase> multiplies them by the
    phase's median learning rate: the size of the update itself."""
    run = log.set_index('step')
    rms = run.filter(like='rms_').dropna(how='all')
    decay_from = cfg.steps - cfg.decay
    out = {}
    for phase, rows in (('stable', rms.loc[stable_from:decay_from]),
                        ('decay', rms.loc[decay_from + 1:])):
        assert len(rows), f'the {phase} phase has no probe steps'
        out[phase] = rows.median()
        out[f'abs_{phase}'] = out[phase] * run.loc[rows.index, 'lr'].median()
    return pd.DataFrame(out).rename(lambda c: c.removeprefix('rms_'))
```

```{.python .input #reference-model-update-rms}
%%tab pytorch
beta1 = run_cfg.betas[0]
noise_floor = math.sqrt((1 - beta1) / (1 + beta1))
STABLE_FROM = run_cfg.steps // 6  # r2: step 1,000, past warmup's transient
MODULES = ['W_q', 'W_k', 'W_v', 'W_o', 'W_g', 'W_1', 'W_2', 'token_emb',
           'norm']
rms = update_rms_by_phase(main, run_cfg, STABLE_FROM).loc[MODULES]
per_lr = rms['decay'] / rms['stable']
absolute = rms['abs_decay'] / rms['abs_stable']
assert (absolute < 1).all(), 'an update grew in the decay'
print(f'update RMS per unit learning rate ({run_cfg.preset} run); '
      'absolute: times the median lr')
print(f'{"module":>9} {"stable":>7} {"decay":>7} '
      f'{f"stable ÷ {noise_floor:.3f}":>15} '
      f'{"decay ÷ stable: per lr":>23} {"absolute":>9}')
for m in MODULES:
    print(f'{m:>9} {rms.at[m, "stable"]:7.3f} {rms.at[m, "decay"]:7.3f} '
          f'{rms.at[m, "stable"] / noise_floor:15.2f} {per_lr[m]:23.2f} '
          f'{absolute[m]:9.2f}')
```

先看平稳阶段，第三列数字。每个模块都略低于噪声值，在它的 0.83 到 0.94 之间，有一个例外：值投影 `W_v` 在 0.73，它的线在上面的图里仍在上升。我们的模型产生不出低于一的比值，因为梯度的一致部分只会加到更新上。它的哪一条假定失败了？一个候选是独立性。若一个坐标相继的梯度倾向于指向相反方向，正如一步沿陡方向过冲时那样，它们在运行均值里相消，更新就落到噪声值以下。我们没有测量这一相关，并把这一短缺留作开放；一道练习算出它必须有多大。主要的读法仍然是确定的。在半百万词元的批量上，AdamW 在每个坐标里看到的梯度几乎全是噪声，而模型照样训练，靠的是在数千步上累积起来的那一小部分一致。靠近 0.23 的更新大小，是一个按设计工作的优化器所显示的。远离它的值，无论朝哪个方向，都是需要解释的偏离。

衰减需要两种单位，它们说的是不同的事。每个单位学习率，更新在衰减中略有上升，2% 到 19%，并保持靠近噪声值。更新本身是这个数乘以学习率。由于衰减的学习率平均大约是峰值的一半，绝对更新减半，如最后一列所示。运行在衰减中慢下来，因为我们让它慢下来。它的梯度看起来与此前差不多。

有一行不得像其他行那样读。嵌入的 RMS 对矩阵的所有行取平均，包括这一步的批量里不出现的词元的行。那些行收不到梯度，只按运行均值里剩下的东西移动，因此嵌入的比值并不把噪声与信号相比较。

### Epsilon 余量（Epsilon Headroom）

Adam 的分母并不正好是二阶矩的平方根。它是 $\sqrt{\hat v} + \epsilon$，其中 $\hat v$ 是平方梯度的运行均值，$\epsilon = 10^{-8}$，一个防止除以零、并且没有人去想的常数。我们应当想吗？若 $\sqrt{\hat v}$ 在许多坐标里降到 $\epsilon$ 的大小，它们的更新会缩小，而损失曲线里没有任何东西会宣告这一点。在规模上这已经发生过。:citet:`Molybog.Albert.Chen.ea.2023` 把 70 亿到 5460 亿参数模型里的损失尖峰，与梯度已降到 $\epsilon$ 大小的层联系起来。:citet:`Wortsman.Liu.Xiao.ea.2024` 发现他们最大模型的梯度 RMS 靠近 $10^{-8}$，并且更新随之缩小。OLMo 2 把 $10^{-5}$ 的 $\epsilon$——某些代码库的默认值——降到 $10^{-8}$，并看到它的梯度范数更早安定 :cite:`OLMo.2025`。

这项检查花费对优化器一份已保存状态的一次遍历：读出每个坐标的 $\sqrt{\hat v}$，并问它高出 $\epsilon$ 多少。我们对两个状态这样做，小型预设在其平稳阶段结束时，以及参考运行在其衰减开始时。然后我们用小型预设的又一次运行测试这一机制，其 $\epsilon$ 被设为它的矩阵的中位数 $\sqrt{\hat v}$，$5 \times 10^{-5}$，一个在运行之前就固定的值。

```{.python .input #reference-model-epsilon-headroom}
%%tab pytorch
PAIR_LR = 1e-3  # t1's peak rate; the T1 grid's clip cell at it is eps 1e-8
headroom = d2l.adam_eps_headroom(PAIR_LR)
if len(headroom.pair):  # the new eps: the t1 matrices' median, 1 digit
    assert headroom.eps == float(f'{headroom.matrix_median:.0e}')
    sci = lambda x: f'{x:.0e}'.replace('e-0', 'e-')
    print(f'{"model":>5} {"group":>9} {"median sqrt(v)":>14} '
          f'{"below 1e-5":>10} {"below 1e-7":>10}')
    for r in headroom.readout.itertuples():
        print(f'{r.model:>5} {r.group:>9} {r.median:14.1e} '
              f'{r.below_hi:10.2%} {r.below_lo:10.2%}')
    pair = headroom.pair
    base = pair[pair['eps'] == d2l.EPS_BASE].set_index('seed')
    new = pair[pair['eps'] == headroom.eps].iloc[0]
    print(f't1 pair at lr {sci(PAIR_LR)}: eps {sci(d2l.EPS_BASE)} → val '
          f'{base.at[0, "val_loss"]:.3f} (seed 1: '
          f'{base.at[1, "val_loss"]:.3f}), update RMS ÷ lr '
          f'{base.at[0, "update_rms"]:.3f}')
    print(f'{"":19} eps {sci(new["eps"])} → val {new["val_loss"]:.3f}, '
          f'update RMS ÷ lr {new["update_rms"]:.3f}')
```

先看中位数。它们在小模型（`t1`）里位于 $2 \times 10^{-5}$ 与 $10^{-4}$ 之间，在参考模型（`r2`）里位于 $5 \times 10^{-6}$ 与 $2 \times 10^{-5}$ 之间，比 $10^{-8}$ 高出数百到数千倍。只有嵌入有低于 $10^{-7}$ 的坐标，不到其中的 1%，那些是稀有词元的行。默认值对两个模型都安全。$10^{-5}$ 的 $\epsilon$ 就不会：参考模型矩阵的大多数坐标位于它以下。

最后两行是测试。用默认 $\epsilon$ 的那次运行，是带梯度裁剪的小型预设，取自本节最后一部分会遇到的一组运行。它的两个随机种子结束于 4.07，落在上面三个随机种子的范围之内。当 $\epsilon$ 在中位数时，每个单位学习率的更新减半，从 0.19 到 0.10，验证损失上升 0.15 奈特，超过种子散布的十倍。这是故意制造的一个大效应，用的是默认值五千倍的 $\epsilon$。它显示机制，并不是一项调参结果：$\epsilon$ 是对那些梯度很小的坐标的刹车。

参考模型的中位数比小模型低若干倍，因此它的余量更小。我们不能从两个还在训练长度和调度阶段上不同的状态读出一条模型大小的定律。我们能带走的是这个读数。对一个比本章任何东西都大得多的模型或批量，在信任 $10^{-8}$ 之前先看 $\sqrt{\hat v}$。

### 安静运行上的警报（Alarms on a Quiet Run）

日志有若干列可以警告麻烦：梯度范数、最大注意力 logit、损失本身。哪一列最先警告，是一个给陷入麻烦的运行的问题，我们在 :numref:`subsec_lm_ref_instabilities` 再谈。一次安静的运行可以回答一个更谦逊的问题，并且它应当先被回答：当什么都没出错时，一个警报多久响一次？

一个警报需要一个对每一条序列一视同仁的“移动”定义。我们的定义把一条序列与它自己近期的趋势相比较。对选定步之前的 200 步拟合一条直线。当序列在随后 200 步里的某一点，其 20 步均值离开那条线的预言超过三个标准误时，序列就*移动*了。因为参照是一条线，一条仍以其旧速率下降的曲线不算移动。（该函数作用在每十步一块的中位数上，也就是 logit 被记录的间隔。）

```{.python .input #reference-model-lead-lag}
%%tab pytorch
#@save
def moved(x, at, before=200, window=20, horizon=200, k=3, grid=10):
    """Steps after `at` until x moves (None within `horizon`): on blocks of
    `grid` steps (medians), the mean residual over `window` steps from the
    line fitted to the `before` steps before `at` leaves k standard errors
    of that line's prediction (residual scatter plus extrapolation)."""
    x = x.dropna()
    b = x.groupby((x.index - at) // grid).median()  # block j: at + grid * j
    ref, after = b.loc[-(before // grid):-1], b.loc[0:horizon // grid - 1]
    j, i = ref.index.to_numpy(float), after.index.to_numpy(float)
    line = np.polyfit(j, ref.to_numpy(), 1)
    s2 = ((ref - np.polyval(line, j)) ** 2).sum() / (len(j) - 2)
    w = max(1, window // grid)
    resid = (after - np.polyval(line, i)).rolling(w).mean()
    mid = pd.Series(i, after.index).rolling(w).mean() - j.mean()
    se = np.sqrt(s2 * (1 / w + 1 / len(j)
                       + mid ** 2 / ((j - j.mean()) ** 2).sum()))
    out = resid[resid.abs() > k * se]
    return int(grid * (out.index[0] + 1)) if len(out) else None
```

我们在运行中可能发生了什么的三步施加这项测试：调度的两个边界，以及开篇的梯度事件。作为对照，我们在平稳阶段里均匀间隔、什么都没发生的 20 步上施加它。

```{.python .input #reference-model-lead-lag-table}
%%tab pytorch
run = main.set_index('step')
series = {'grad norm': run['grad_norm'],
          'largest logit': run.filter(like='max_logit_').max(axis=1),
          'loss': run['loss']}
grid = max(int(np.median(np.diff(x.dropna().index)))  # the coarsest
           for x in series.values())                  # sampling, for all
decay_from = run_cfg.steps - run_cfg.decay
events = {'end of warmup': run_cfg.warmup, 'start of decay': decay_from,
          'gradient event' + (' (mild)' if event.mild else ''): event.step}
null = np.linspace(STABLE_FROM + 200, decay_from - 200, 20).round()
print(f'steps until each series moves ({run_cfg.preset} run)')
print(f'{"event":>23} ' + ' '.join(f'{k:>13}' for k in series))
for name, at in events.items():
    if at - 200 < STABLE_FROM:  # the line would extrapolate warmup's ramp
        print(f'{name:>23} {"(reference in warmup: not read)":>41}')
        continue
    lags = ['—' if m is None else f'+{m}'
            for m in (moved(x, at, grid=grid) for x in series.values())]
    print(f'{name:>23} ' + ' '.join(f'{m:>13}' for m in lags))
cells = []
for x in series.values():  # how often, and how late, each fires at random
    lags = [m for m in (moved(x, int(t), grid=grid) for t in null)
            if m is not None]
    cells.append(f'{len(lags)}/{len(null)}'
                 + (f', +{np.median(lags):.0f}' if lags else ''))
print(f'{"20 stable steps (null)":>23} '
      + ' '.join(f'{c:>13}' for c in cells))
```

三个事件里有两个位于预热之中或旁边，那里每一条序列都在弯曲，一条直线不是参照，因此单元格拒绝阅读它们。在衰减开始时，没有一条序列在 200 步内移动：学习率逐渐下降，其他一切也如此。最后一行是我们为此而来的数。在什么都没发生的步上，每一条序列在 20 次尝试里响一次，大约与同一测试在白噪声上响的次数一样多。一个每隔几百步对三列施加这样一项测试的读者，因此会在一次健康运行期间看到它响，并且应当在一次可疑运行期间相信它之前知道这一点。关于各列的顺序，表什么都不说，因为这次运行没有什么可警告的。要知道哪个监视器对麻烦作出反应，我们将不得不制造麻烦。

## 检查点与阶梯（Checkpoints and the Ladder）

日志说出运行是否如预言那样训练。它不能说出运行产生了什么。为此我们转向运行沿途保存的权重和状态：我们给它们打分，比较邻居，并用保存的状态以很小的代价得到更多完毕的运行。

### 检查点得分（Checkpoint Scores）

损失是我们能优化的，并不是我们想从语言模型得到的。因此运行的十一个检查点被打了两次分：在验证损失上，也表示成每字节比特，以及在五项多项选择任务及其全部题目上，使用 :numref:`sec_lm_eval_suites` 的评测套件。这些任务要求一个短场景的合理续写（HellaSwag）、学校科学问题的答案（ARC-Easy 和 SciQ）、日常物理推理（PIQA），以及一个代词的所指（Winogrande）。它们被选中，是因为这种大小的模型可以在它们上面高于随机。在 ARC-Challenge 或 MMLU 这类更难的任务上，一个有 1.38 亿个参数的模型会从第一个检查点到最后一个都靠近随机，而一列 25% 什么都不教。

```{.python .input #reference-model-checkpoint-evals}
%%tab pytorch
STEPS = (500, 1000, 2000, 3000, 4000, 4500, 4800, 5100, 5400, 5700, 6000)
SUITE = ('hellaswag', 'arc_easy', 'piqa', 'sciq', 'winogrande')
ev = d2l.reference_evals(STEPS, tasks=SUITE)
d2l.plot(ev.table['bpb'], ev.table[list(SUITE)].mean(axis=1),
         'validation bits per byte', 'suite mean accuracy', fmts=('o',))
print(f'{"step":>6} {"val loss":>8} {"BPB":>6} '
      + ' '.join(f'{t:>10}' for t in SUITE))
for _, r in ev.table.iterrows():
    print(f'{r["step"]:>6.0f} {r["val_loss"]:8.3f} {r["bpb"]:6.3f} '
          + ' '.join(f'{r[t]:10.3f}' for t in SUITE))
print(f'{"chance":>6} {"":>8} {"":>6} '
      + ' '.join(f'{ev.chance[t]:10.3f}' for t in SUITE))
```

除最后一列外，每一列都随训练改善。HellaSwag 从 26% 升到 31%，对照 25% 的随机水平；ARC-Easy 从 34% 到 46%；SciQ 从 40% 到 69%。Winogrande 从未离开 50%——它的随机水平——超过四个百分点，因此它的列是噪声，我们如实说出，而不是去读它。图把平均准确率（accuracy）对照每字节比特。十一个点靠近一条曲线，散布大约半个百分点：在这个套件上、在这个大小上，更低的验证损失就是更好的模型。这很方便，并且它并不被保证，这就是为什么对每一次新运行都值得画这张图。

最后几行显示衰减做什么。在第 5,100 步——衰减开始之处——与第 6,000 步之间，验证损失下降 0.11 奈特，与此前 2,100 步一样多。这是小型预设种子散布的九倍。

### 相邻检查点（Adjacent Checkpoints）

第 6,000 步的检查点在套件上是否优于第 5,700 步的那个？它们的准确率相差不到一个百分点，并且每一个都是在有限的题目集合上测量的。两个检查点回答相同的题目，因此正确的工具是 :numref:`subsec_lm_eval_paired` 的配对自助法（paired bootstrap），它对题目重采样，并查看每一次重采样上两个得分之差。

```{.python .input #reference-model-adjacent}
%%tab pytorch
items = ev.items.sort_values(['task', 'item_id'])
n_items = items[items['step'] == STEPS[-1]].groupby('task').size()

def suite_scores(step):
    """Per-item scores weighted so that their mean is the suite mean."""
    it = items[items['step'] == step]
    w = len(it) / (len(SUITE) * it['task'].map(n_items))
    return (it['score'] * w).to_numpy()

print(f'{"pair":>12} {"Δ accuracy":>10} {"95% CI":>16} {"resolved?":>13}')
for a, b in ((5100, 6000), (5700, 6000), (4000, 5100)):
    r = d2l.paired_bootstrap(suite_scores(b), suite_scores(a))
    lo, hi = r.ci
    resolved = 'yes' if lo > 0 or hi < 0 else 'not resolved'
    print(f'{f"{a} → {b}":>12} {100 * r.mean:+9.1f}p {100 * lo:+7.1f} to '
          f'{100 * hi:+.1f} {resolved:>13}')
```

整个衰减是已分辨的。从第 5,100 步到第 6,000 步，套件得到 0.9 个百分点，区间从 0.2 到 1.6，并且从 4,000 到 5,100 的那一段也是已分辨的。最后 300 步不是：0.2 个百分点，区间含零。损失说那些步有帮助，而这个套件不能确认。大约一个百分点的差别，处在五项任务所能看见的极限。比较自己运行的两个检查点的读者，应当预期同样的事。

### 按领域的每字节比特（Per-Domain Bits per Byte）

一个验证损失对许多种类的文本取平均。下一张图把它拆开。训练语料的验证文档是网页，我们按它们来自的站点种类分组：Wikipedia、大学（`edu`）、政府（`gov`）、`.org` 下的其他站点，以及其余。还加上一段根本不来自语料的文本：本书的留出章节，即 :numref:`subsec_lm_book_corpus` 所汇编的集合。

```{.python .input #reference-model-domains}
%%tab pytorch
domains = ev.domains.pivot(index='step', columns='domain', values='bpb')
d2l.plot(domains.index.to_numpy(), domains.to_numpy().T, 'step',
         'bits per byte', legend=list(domains), figsize=(5, 3))
```

五组网页文本靠得很近，结束时靠近每字节一比特，并且平行改善，衰减也包括在内。政府页面是五组里最容易的，Wikipedia 是最难的。这本书花费大约每字节 1.7 比特。它也全程改善，但一本充满公式和代码的教科书不像训练数据，并且仍然难预测得多。验证损失描述模型在像其训练数据那样的文本上，而一个数代表模型“那个”损失会把这一点藏起来。

### 分支点、平均与选择偏置（The Branch Point, Averaging and Selection Bias）

我们现在使用前面记下的平稳阶段的性质。在第 5,100 步，运行写下了一份完整状态。直到那一步，运行里没有任何东西依赖于它的总长度，因此这个状态是一个*分支点*（branch point）：任意长度的衰减都可以从它开始，而不必重复此前的 5,100 步（:numref:`subsec_scheduler-branching`）。运行还保留了两个更早的分支点，在第 1,275 步和第 2,550 步。它们将给我们更短的完毕运行，代价只是它们的衰减。

然而衰减是必要的吗？它去掉高学习率下最后几次更新留在权重里的噪声，而有一种更直接的办法做到这一点：对平稳阶段若干检查点的权重取平均（:numref:`subsec_practice-weight-averaging`）。让我们比较二者。

```{.python .input #reference-model-averaging}
%%tab pytorch
AVERAGED, VAL_TOKENS = (4000, 4500, 4800, 5100), 2 ** 20
models = d2l.load_reference_models(AVERAGED + (6000,), dtype=torch.float32)
states = [models[t].state_dict() for t in AVERAGED]
average = models[AVERAGED[0]]  # its weights become the average
average.load_state_dict({k: sum(st[k] for st in states) / len(states)
                         for k in states[0]})
loss = {t: d2l.val_loss(m, run_cfg, VAL_TOKENS) for t, m in (
    ('average', average), (5100, models[5100]), (6000, models[6000]))}
print(f'average of four stable checkpoints: {loss["average"]:.3f} '
      f'(s5100: {loss[5100]:.3f}; s6000 after decay: {loss[6000]:.3f})')
```

对平稳阶段四个检查点取平均，把损失从 3.14 降到 3.08，没有再走一步。衰减到达 3.03。因此平均收回衰减所给出的大约一半。它是评估一次仍在平稳阶段的运行的好办法，并不能代替把它收尾。

最后一项警告关乎检查点的选择。若我们按套件上的得分挑出十一个检查点里最好的那个，然后报告那个得分，我们报告的是十一个带噪声数字的最大值，它向上偏。为了测量这一偏置（bias），我们把题目随机分成两半，在一半上选择最好的检查点，在另一半上给它打分，并重复 200 次。

```{.python .input #reference-model-selection-bias}
%%tab pytorch
scores = items.pivot_table(index=['task', 'item_id'], columns='step',
                           values='score')
task = scores.index.get_level_values('task')
rng, gains, last = np.random.default_rng(0), [], STEPS[-1]
for _ in range(200):  # choose on one half of the items, re-score the other
    half = rng.random(len(scores)) < 0.5
    pick = scores[half].groupby(task[half]).mean().mean()
    other = scores[~half].groupby(task[~half]).mean().mean()
    best = pick.idxmax()
    gains.append((pick[best] - pick[last], other[best] - other[last]))
chosen, held = 100 * np.array(gains).T
print(f'best-of-11 on half the items: {chosen.mean():+.1f} points; on the '
      f'other half: {held.mean():+.1f} (bias {(chosen - held).mean():.1f} '
      f'± {(chosen - held).std():.1f} points)')
```

偏置是 0.1 个百分点，散布 0.3：没有我们能测量的。得分表表明原因。检查点稳步改善，最好的几乎总是最后一个，选择它几乎不算选择。选择偏置需要几乎打平的候选。它会在我们比较十一次在一个效应很小的超参数（hyperparameter）上不同的运行那天出现，而那一天才是该留出题目的日子。

### 阶梯（The Ladder）
:label:`subsec_lm_ref_ladder`

一次运行给出一个点：一个大小的模型，在一个词元数上训练，带一个最终损失。要说出损失如何依赖于大小和数据，我们需要更多的点，而分支点使它们负担得起。*阶梯*（ladder）由三个更小的模型组成，2,500 万、5,400 万和 8,800 万个参数，用同一套配方、一半的批量训练。每一个在大约每个参数 20 个词元上训练，并且从它的平稳阶段分出的两次衰减，也分别在大约每个参数 10 个和 5 个词元上把它收尾。参考运行的两个早期分支点对参考模型做同样的事。这从四次运行和八次短衰减给出十二个完毕的点。

```{.python .input #reference-model-ladder}
%%tab pytorch
LADDER = ('ladder-25m', 'ladder-54m', 'ladder-88m')
ladder = d2l.launch_pretrain([r2_config(p) for p in LADDER], n_gpus=4)
pts = d2l.ladder_evals(ladder, log, tasks=SUITE)
d2l.plot_ladder_runs(ladder, log)
```

这些线是四次运行的验证损失对照所读词元，点是分支出的结尾。在任何数字之前可以读出两件事。在相同词元上，更大的模型并不总是领先。早先，参考模型落后于三个更小的全部（仅它的预热就持续 1.57 亿个词元），并且只从大约 6 亿个词元起才领先于它们。并且每一条线都以向下的一弯结束，那是衰减。因此从平稳阶段取出的损失，绝不能与一次完毕运行的损失相比较。

```{.python .input #reference-model-ladder-table}
%%tab pytorch
done = pts.points[pts.points['finished'].astype(bool)]
print(f'{"size":>11} {"P":>11}   val loss (tokens per parameter)')
for size, g in done.sort_values(['P', 'tokens']).groupby('size', sort=False):
    print(f'{size:>11} {int(g["P"].iloc[0]):>11,} ' + ' '.join(
        f'{v:6.3f} ({n:4.1f})' for v, n in zip(g['val_loss'],
                                               g['tokens_per_param'])))
```

沿一行、沿一列读这张表。沿一行，把词元加倍把损失降低 0.15 到 0.6 奈特。沿一列，大小的每一步至少把它降低 0.13 奈特，超过种子散布的十倍。十二个点按大小和按预算排序，这一点毫无疑问。参考模型的点位于比其他点略多的每个参数词元处，如表所述，并且它的最后一项 3.015，是在整个验证集上打分的最终检查点。十二个点关于如何在参数与词元之间划分预算的最佳方式说了什么，是一个拟合的问题，:numref:`sec_lm_budgets` 把它做完。

## 不稳定性（Instabilities）
:label:`subsec_lm_ref_instabilities`

到目前为止每一列都如预言读出，开篇的最后一个问题仍然开放：当运行不健康时，日志显示什么？要看见一次偏离，我们必须制造一次。Transformer 在高学习率下一种有充分记录的失败，从注意力的得分开始 :cite:`Wortsman.Liu.Xiao.ea.2024`。（这些作者描述的另一种不稳定性，输出 logit 的漂移，是 z 损失所针对的。）我们先在纸上表明注意力的得分为什么会增长，然后列出补救，然后故意让运行失败。第二种失败，一个坏批量，放在最后。

### Logit 界与守恒定律（The Logit Bound and the Conservation Law）

一个*注意力 logit* 是进入注意力 softmax 的一个得分。对一个头里位置 $i$ 的查询和位置 $j$ 的键，它是

$$
s_{ij} = \frac{\mathbf{x}_i \mathbf{W}_Q \mathbf{W}_K^\top \mathbf{x}_j^\top}{\sqrt{d_h}},
$$

其中行向量 $\mathbf{x}_i$ 和 $\mathbf{x}_j$ 是块的归一化输入，$\mathbf{W}_Q, \mathbf{W}_K \in \mathbb{R}^{d \times d_h}$ 把它们投影到该头。（旋转位置旋转查询和键，不改变任何长度，因此我们把它们省去。）$s_{ij}$ 能变得多大？RMSNorm 给每一个输入至多 $g\sqrt{d}$ 的长度，其中 $g$ 是其增益的最大条目。一个矩阵把一个向量至多拉伸它的最大奇异值（singular value），即谱范数（spectral norm）$\|\mathbf{W}\|_2$。Cauchy–Schwarz 不等式于是给出

$$
|s_{ij}| \le \frac{g^2 d\, \|\mathbf{W}_Q\|_2\, \|\mathbf{W}_K\|_2}{\sqrt{d_h}}.
$$
:eqlabel:`eq_lm_ref_logit_bound`

于是架构里没有任何东西限制一个注意力 logit，除了两个权重矩阵的大小，并且这个界随它们的乘积增长。取一个小例子：对宽度 256、头宽 64、单位增益以及谱范数 4 和 5，界是 $256 \cdot 20 / 8 = 640$。（在参考模型的宽度 768 上，同样的范数会允许 1,920。）softmax 把两个 logit 之间 640 的差变成两个权重之间 $e^{640}$ 的比。远在那之前，这个头就已经只注意一个键。

查询–键归一化（query–key normalization, QK-Norm）（:numref:`subsec_qk-norm`）去掉对权重的依赖。它把每一个查询和每一个键归一化到单位 RMS，并乘以学到的增益 $\mathbf{g}_q$ 和 $\mathbf{g}_k$，使得 $|s_{ij}| \le \sqrt{d_h}\,\|\mathbf{g}_q\|_\infty \|\mathbf{g}_k\|_\infty$，无论投影变得多大。单元格对两种情形各抽取 $10^5$ 对随机输入。对 QK-norm，它还把输入乘以 1,000。

```{.python .input #reference-model-logit-bound}
%%tab pytorch
d_x, d_k, n = 256, 64, 10 ** 5  # width, head dimension, samples
torch.manual_seed(0)

def with_norm(W, s):  # W rescaled to spectral norm s
    return W * s / torch.linalg.matrix_norm(W, ord=2)

def unit_rms(v):
    return v / v.pow(2).mean(-1, keepdim=True).sqrt()

W_Q, W_K = with_norm(torch.randn(d_k, d_x), 4), with_norm(
    torch.randn(d_k, d_x), 5)
x_i, x_j = unit_rms(torch.randn(2, n, d_x))  # RMSNorm outputs, gain 1
score = ((x_i @ W_Q.T) * (x_j @ W_K.T)).sum(-1) / math.sqrt(d_k)
bound = d_x * 4 * 5 / math.sqrt(d_k)
g_q, g_k = 1 + torch.rand(d_k), 1 + torch.rand(d_k)  # QK-norm gains
q, k = g_q * unit_rms(1e3 * x_i @ W_Q.T), g_k * unit_rms(1e3 * x_j @ W_K.T)
score_n = (q * k).sum(-1) / math.sqrt(d_k)
bound_n = math.sqrt(d_k) * g_q.max() * g_k.max()
assert score.abs().max() <= bound and score_n.abs().max() <= bound_n
print(f'largest |s| over 1e5 samples: {score.abs().max():.1f} (bound '
      f'{bound:.0f})')
print(f'with QK-norm, inputs scaled by 1e3: largest |s| '
      f'{score_n.abs().max():.1f} (bound √d_h‖g_q‖∞‖g_k‖∞ = {bound_n:.1f})')
```

两个界都成立，并且没有一个接近。随机输入在允许 640 的地方到达 42。只有当一个查询沿着 $\mathbf{W}_Q$ 拉伸最多的方向、一个键沿着 $\mathbf{W}_K$ 的对应方向、并且两个投影平行时，界才被达到。随机向量一样都不做。训练可以全部做到，并且每当一个头从尖锐地注意中获益时，它就因这样做而得到奖励。界说出权重允许什么。权重为什么应当增长？

考虑最小的情形：一个查询权重 $a$ 和一个键权重 $b$，使得单位输入的 logit 是 $s = ab$。令 $G = \partial\ell/\partial s$ 为损失对 logit 的导数。带非常小步长的梯度下降，称作*梯度流*（gradient flow），以速率 $\dot a = -Gb$ 和 $\dot b = -Ga$ 改变两个权重，其中一点表示变化率。平方 $a^2$ 和 $b^2$ 于是都以速率 $-2Gab$ 改变，因此它们的差 $a^2 - b^2$ 从不改变：两个权重只能一起增长。logit 本身以速率

$$
\dot s = \dot a\, b + a\, \dot b = -G\,(a^2 + b^2), \qquad a^2 + b^2 \ge 2|s|.
$$

改变。只要损失要求更大的 logit，logit 就以至少与其自身大小成正比的速率增长。它已经越大，同一个梯度就把它移动得越快。这是正反馈，并且它内建于每一对训练过的矩阵的乘积。

对矩阵，同样的计算带着转置走通。把 $\mathbf{M} = \mathbf{W}_Q\mathbf{W}_K^\top$ 写成 logit 所依赖的乘积，并把 $\mathbf{G} = \partial\ell/\partial\mathbf{M}$。于是 $\dot{\mathbf{W}}_Q = -\mathbf{G}\mathbf{W}_K$ 和 $\dot{\mathbf{W}}_K = -\mathbf{G}^\top\mathbf{W}_Q$，并且

$$
\mathbf{W}_Q^\top\mathbf{W}_Q - \mathbf{W}_K^\top\mathbf{W}_K = \textrm{const},
\qquad
\dot{\mathbf{M}} = -\mathbf{G}\,\mathbf{W}_K\mathbf{W}_K^\top - \mathbf{W}_Q\mathbf{W}_Q^\top\,\mathbf{G}.
$$
:eqlabel:`eq_lm_ref_conservation`

第一个方程是一条守恒定律：训练对查询投影的大小做什么，它对键投影也做什么。第二个是反馈：乘积以由 $\mathbf{W}_Q\mathbf{W}_Q^\top$ 和 $\mathbf{W}_K\mathbf{W}_K^\top$ 设定的速率移动，而它们随乘积增长而增长。推导假定朴素梯度下降、小步长、没有权重衰减，我们应当说出没有这些假定时什么还存活。在 AdamW 下，差不再被精确守恒，并且权重衰减把两个矩阵都往回拉。反馈仍然在：logit 是两个训练过的矩阵的乘积，并且它移动的速率随它们的大小增长。单元格在一个小的双线性模型上检查守恒定律，用梯度下降训练 20,000 步。

```{.python .input #reference-model-conservation}
%%tab pytorch
m, w, r, eta = 64, 16, 4, 1e-4  # samples, width, rank, step size
X = torch.randn(m, w, dtype=torch.float64) / math.sqrt(w)
target = torch.randn(m, m, dtype=torch.float64)
A, B = 0.3 * torch.randn(2, w, r, dtype=torch.float64)  # W_Q, W_K
C0, G0 = A.T @ A - B.T @ B, A.T @ A
for _ in range(20_000):  # gradient descent on 1/2 ||X A B^T X^T - target||^2
    grad = X.T @ (X @ A @ B.T @ X.T - target) @ X  # dL/dM, M = A B^T
    A, B = A - eta * grad @ B, B - eta * grad.T @ A
drift = torch.linalg.norm(A.T @ A - B.T @ B - C0) / torch.linalg.norm(C0)
moved_q = torch.linalg.norm(A.T @ A - G0) / torch.linalg.norm(G0)
assert drift < 1e-2
print(f'relative drift of W_Qᵀ W_Q − W_Kᵀ W_K: {drift:.1e} (W_Qᵀ W_Q '
      f'itself moved {moved_q:.0%})')
```

矩阵 $\mathbf{W}_Q^\top\mathbf{W}_Q$ 在训练中改变 68%。它与 $\mathbf{W}_K^\top\mathbf{W}_K$ 的差改变千分之一，这是取有限步的误差。

### 监视器与补救（Monitors and Remedies）

日志的两列监视这一过程，`attn_logit_stats` 计算二者。一个块的最大注意力 logit 是原因。*注意力熵*（attention entropy）是效果。一个查询的注意力权重的熵，当查询均匀注意 $n$ 个键时是 $\ln n$，当它只注意一个时是零，我们记录它对一个块的查询和头的均值。靠近零的均值说该块的头已经锁在单个键上。当某个块的平均熵落到 0.1 奈特以下时，我们说一次运行已经*坍塌*（collapsed），这个阈值在下面任何一次运行之前就固定了。

有四种补救在用，每一种改一件事。

- *QK-norm* 按构造给 logit 设界，如上。它是架构的一部分，必须在训练之前选定。
- *QK-clip* 不动架构，修理权重。在一次优化器步之后，每一个最大 logit $S$ 超过阈值 $\tau$ 的头，其查询和键投影各乘以 $\sqrt{\tau/S}$。这把该头的 logit 乘以 $\tau/S$，并把最大的那个送回 $\tau$。Kimi K2，一个有一万亿参数的模型，就是这样以 $\tau = 100$ 训练的，在整个批量上取 $S$，其作者报告一条没有尖峰的损失曲线 :cite:`Kimi.Team.2025`。
- *软上限*（softcap）把每一个 logit $s$ 换成 $c\tanh(s/c)$，使得 softmax 永远看不到超过 $c$。权重仍然可以自由增长。
- *z 损失*作用在输出 softmax 上，而不是注意力上：它惩罚 $(\ln Z)^2$，并阻止输出 logit 的漂移。我们在每一次运行里把它保持在 $10^{-4}$，并且在这里不测量它的效应；一道练习去做。

当一次运行尽管有这一切仍然失败时，实践者*回退*（rewind）：他们回到失败之前的一个状态，并跳过此前的批量（:numref:`subsec_practice-spikes`）。我们在本节末尾再谈坏批量。下一个单元格还持有后面会用到的两个函数：一个构建坏批量，另一个把一组学习率浓缩成一个数。

```{.python .input #reference-model-instability}
%%tab pytorch
#@save
LogitStats = collections.namedtuple('LogitStats', ['max_logit', 'entropy'])

@torch.no_grad()  #@save
def attn_logit_stats(model, batch, max_seqs=1, chunk=512):
    """Largest attention logit (before a softcap) and mean attention entropy
    (of the softmax the block computes, after its softcap) of every head,
    per block, on the first max_seqs sequences of batch, from explicit
    scores (fused kernels return none); under DDP the maximum is over all
    ranks."""
    X, ctx = d2l._probe_inputs(batch, max_seqs, model)
    stats = {}
    for l, (attn, Y, tables) in enumerate(d2l._attention_inputs(model, X,
                                                                ctx)):
        q, k, _ = attn.qkv(Y, tables=tables)
        k = k.repeat_interleave(attn.num_heads // attn.num_kv_heads, 1)
        m, ent = d2l._chunked_logit_stats(q, k, ctx, chunk,
                                          getattr(attn, 'softcap', None))
        stats[l] = LogitStats(d2l._all_reduce_max(m), ent)
    return stats

#@save
def softcap(x, c):
    """Smoothly cap x to (-c, c)."""
    return c * torch.tanh(x / c)

#@save
def make_bad_batch(batch, kind='random', vocab=32768, seed=0, k=None,
                   period=None, pool=None):
    """A batch shaped like batch of one-document windows, targets shifted
    ids: uniform random ids >= 32 ('random'), one repeated id ('repeat'),
    or ('ngram') k of batch's rows (all if k is None; the others untouched)
    replaced by one n-gram of period of the ids >= 32 of pool (default:
    batch's own), repeated."""
    B, T = batch['input_ids'].shape
    g = torch.Generator().manual_seed(seed)
    pos = torch.arange(T, dtype=torch.int32).expand(B, T).contiguous()
    if kind == 'ngram':  # OLMo 2's spike shape
        pool = (batch['input_ids'] if pool is None else pool).flatten().cpu()
        pool = pool[pool >= 32]
        start = int(torch.randint(len(pool) - period + 1, (), generator=g))
        ids = pool[start:start + period].repeat(T // period + 1)[:T + 1]
        rows = torch.randperm(B, generator=g)[:k]
        bad = {key: v.clone() for key, v in batch.items()}
        for key, v in (('input_ids', ids[:-1]), ('labels', ids[1:]),
                       ('doc_ids', 0), ('pos_ids', pos[0])):
            bad[key][rows] = torch.as_tensor(v).to(bad[key])
        return bad
    if kind not in ('random', 'repeat'):
        raise ValueError(f'unknown bad-batch kind {kind!r}')
    ids = (torch.randint(32, vocab, (B, T + 1), generator=g) if kind ==
           'random' else torch.full((B, T + 1), 32 + seed % (vocab - 32)))
    return dict(input_ids=ids[:, :-1].contiguous(), labels=ids[:, 1:].clone(),
                doc_ids=torch.zeros_like(pos), pos_ids=pos)

#@save
def lr_sensitivity(final_losses, l0):
    """Wortsman et al.'s sensitivity: the mean over learning rates of
    min(loss, l0) - min(losses); a non-finite loss counts as l0."""
    x = torch.tensor([float(v) for v in final_losses], dtype=torch.float64)
    x = torch.where(torch.isfinite(x), x, l0).clamp(max=l0)
    return float((x - x.min()).mean())
```

第一项检查关乎 $c = 50$ 的软上限：它的值，以及它在远超上限处的导数。

```{.python .input #reference-model-softcap-check}
%%tab pytorch
logit = torch.linspace(-200, 200, 4001, requires_grad=True)
capped = softcap(logit, 50)
capped.sum().backward()
at_200 = logit.grad[(logit.detach() - 200).abs().argmin()]
assert capped.abs().max() < 50
print(f'softcap(s, 50): max |s| = {capped.abs().max():.2f} over s ∈ [−200, '
      f'200]; gradient at s = 200: {at_200:.1e}')
```

上限成立，并且它有一个副作用。在原始 logit 为 200 时，上限的导数大约是千分之一，因此远超上限的 logit 几乎收不到穿过它的梯度，损失几乎没有办法把它拉回来。软上限把一个大 logit 从 softmax 那里藏起来。它并不缩小它。

QK-clip 是几行。分组查询注意力加上一处复杂：一个键头服务若干查询头，并且它只能被一个因子缩放。该函数取这一组的最大 logit。设定这个最大值的头回到 $\tau$。这一组的其他头结束于 $\tau$ 以下，并且一个本来就在 $\tau$ 以下的头，其 logit 也被缩小，尽管它自己的查询权重不动。

```{.python .input #reference-model-qk-clip}
%%tab pytorch
#@save
def qk_clip_(model, stats, tau, alpha=0.5):
    """Rescale in place the query and key rows of every head whose largest
    logit S exceeds tau: W_q by (tau/S)^alpha, W_k by (tau/S)^(1-alpha); a
    key head shared by a group of query heads uses the group's maximum.
    Heads at or below tau (a largest logit can be negative) keep factor 1.
    Returns each block's per-head logit factors; {} under QK-norm."""
    import warnings
    raw = d2l._unwrap(model)
    if raw.blks[0].attention.qk_norm:
        warnings.warn('qk_clip_ does nothing under QK-norm')
        return {}
    factors = {}
    with torch.no_grad():
        for l, s in stats.items():
            attn = raw.blks[l].attention
            S = s.max_logit.to(attn.W_q.weight.device).float()
            S_kv = S.view(attn.num_kv_heads, -1).amax(1)  # per key head
            f_q = torch.where(S > tau, tau / S, 1.0) ** alpha
            f_k = torch.where(S_kv > tau, tau / S_kv, 1.0) ** (1 - alpha)
            d_h = attn.head_dim
            attn.W_q.weight.mul_(f_q.repeat_interleave(d_h)[:, None])
            attn.W_k.weight.mul_(f_k.repeat_interleave(d_h)[:, None])
            factors[l] = f_q * f_k.repeat_interleave(S.numel() //
                                                     S_kv.numel())
    return factors
```

下一个单元格在一个有一个块的玩具模型上检查该函数。（有两个块时，裁剪第一个会改变第二个的输入。）一次裁剪之后，设定其键头最大值的头应当有最大 logit $\tau$，并且 $\tau$ 以下的头的查询权重应当未被触动。

```{.python .input #reference-model-qk-clip-check}
%%tab pytorch
torch.manual_seed(0)
one_block = d2l.PackedGPT.from_arch(toy._replace(L=1), backend='sdpa').eval()
attn = one_block.blks[0].attention
with torch.no_grad():  # large logits in query heads 0-1 and key head 0
    attn.W_q.weight[:2 * toy.d_h] *= 6
    attn.W_k.weight[:toy.d_h] *= 3
batch = d2l.PackedStream(train, toy.T, 4).batch(0)
S = attn_logit_stats(one_block, batch)[0].max_logit
tau = 0.6 * float(S.max())
W_q0 = attn.W_q.weight.detach().clone()
qk_clip_(one_block, attn_logit_stats(one_block, batch), tau)
S1 = attn_logit_stats(one_block, batch)[0].max_logit
hit = S > tau
owns = hit & (S == S.view(toy.H_kv, -1).amax(1).repeat_interleave(
    toy.H // toy.H_kv))  # the head that sets its key head's maximum
err = float(((S1[owns] - tau).abs() / tau).max())
W_q1 = attn.W_q.weight.detach().clone()
below = torch.equal(W_q1.view(toy.H, toy.d_h, -1)[~hit],
                    W_q0.view(toy.H, toy.d_h, -1)[~hit])
assert err < 1e-5 and below
print(f'after clip: max logit = τ to {err:.1e} relative')
print(f'heads below τ: {"bit-identical" if below else "changed"}')
```

```{.python .input #reference-model-qk-clip-again}
%%tab pytorch
qk_clip_(one_block, attn_logit_stats(one_block, batch), tau)  # again
rounding = float(((attn.W_q.weight.detach() - W_q1).abs() / W_q1.abs()).max())
torch.manual_seed(0)
normed = d2l.PackedGPT.from_arch(toy._replace(L=1, qk_norm=True))
with warnings.catch_warnings(record=True) as caught:
    warnings.simplefilter('always')
    factors = qk_clip_(normed, attn_logit_stats(normed, batch), tau)
assert factors == {} and caught
print(f'second clip: weights move by at most {rounding:.0e} (rounding)')
print(f'under QK-norm: no layer clipped, {len(caught)} warning')
```

第二次裁剪除舍入外什么都不改，正如它应当的。并且在 QK-norm 下该函数拒绝行动，并带一条警告。归一化把裁剪乘进去的任何因子除掉，因此两种补救不能组合，必须选一个。

### 稳定学习率范围（The Stable Learning-Rate Range）

现在我们让运行失败。实验是小型预设上的一个网格：六个峰值学习率，从预设自己的 $10^{-3}$ 向上按二的因子到 $3.2 \times 10^{-2}$，两个随机种子，以及六个*实验臂*（arm）。一个实验臂是一组只在一项设定上不同的运行之一；代码及其表写 `variant`。

- `none`，基线（baseline），对注意力 logit 没有界。
- `qk_norm`、`qk_clip` 和 `softcap`（$c = 50$）是注意力的三种补救。
- `clip` 和 `warmup` 是带有实践者会先试的东西的基线，即在 1.0 处的梯度裁剪，以及四倍长的预热。

除 `clip` 外所有实验臂都不带梯度裁剪训练，并且每一次运行都用预设的完整调度，1,526 步。两个随机种子在初始化和数据顺序上不同。同一种子的所有实验臂看到相同的批量，因此实验臂可以成对比较。QK-clip 的阈值遵循一条事先固定的规则：一次健康运行在预热结束与第 400 步之间的最大 logit，向上取整到十的倍数。这给出 $\tau = 30$。

一条最终损失对照学习率的曲线，应当如何浓缩成一个数？:citet:`Wortsman.Liu.Xiao.ea.2024` 提出*学习率敏感度*（learning-rate sensitivity）：网格各速率上最终损失减去该实验臂最佳最终损失的均值，其中高于初始化损失的损失算作那个损失。敏感度为零意味着每一个速率同样好。（我们在 $\ln V = 10.40$ 处封顶，略低于我们在初始化时测得的 10.53；网格里没有一次运行靠近二者。）作为第二个参照点，我们训练一个完全没有块的模型，一个嵌入后面接输出层。这是一个二元语法（bigram）模型：它能学会哪个词元倾向于跟随哪个，此外什么都不能。

```{.python .input #reference-model-stable-lr}
%%tab pytorch
#@save
def tau_rule(log, lo, hi):
    """QK-clip's threshold, fixed before the run that uses it: ten times the
    ceiling of a tenth of the largest logit in log over steps lo to hi."""
    rows = log[log['step'].between(lo, hi)]
    return 10 * math.ceil(rows.filter(like='max_logit_').max().max() / 10)

#@save
def first_collapsed_rate(arms, variant, seed=None, floor=0.1):
    """The smallest learning rate at which an arm of variant (of seed, if
    given) had a layer whose mean attention entropy fell below floor nats
    at some statistics step; None if no rate collapsed."""
    hit = arms[(arms['variant'] == variant) & (arms['min_entropy'] < floor)]
    if seed is not None:
        hit = hit[hit['seed'] == seed]
    return float(hit['lr'].min()) if len(hit) else None

#@save
def departure(x, start, before=200, window=20, k=3):
    """The first step from start + before on at which the rolling median of
    x over window steps leaves k MAD around the median of x over the before
    steps from start (for a paired series, so no trend line); None if it
    never does."""
    x = x[x.index >= start].dropna()
    ref = x[x.index < start + before]
    center = ref.median()
    mad = (ref - center).abs().median()
    roll = x.rolling(window).median()
    out = roll[(roll.index >= start + before)
               & ((roll - center).abs() > k * mad)]
    return int(out.index[0]) if len(out) else None
```

```{.python .input #reference-model-stable-lr-arms}
%%tab pytorch
LRS = (1e-3, 2e-3, 4e-3, 8e-3, 1.6e-2, 3.2e-2)
VARIANTS = ('none', 'qk_norm', 'qk_clip', 'softcap', 'clip', 'warmup')
TAU_T1 = tau_rule(t1[t1['seed'] == 0], t1_cfg.warmup, 400)
inst = d2l.instability_arms(r2_config('t1', clip=None), lrs=LRS,
                            variants=VARIANTS, seeds=(0, 1), tau=TAU_T1)
arms = inst.table.assign(  # diverged: ln V, as the sensitivity counts it
    loss=inst.table['val_loss'].fillna(math.inf).clip(upper=math.log(V)))
mean = arms.groupby(['variant', 'lr'])['loss'].mean()  # of the two seeds
top = LRS[-1]
print(f'{"variant":>8} {"best lr":>7} {"sensitivity":>11} '
      f'{f"{top:g} − best":>12} {"largest logit":>13} '
      f'{f"> 1,000 at {top:g}":>21}')  # first step, at the top rate
for v in VARIANTS:
    m, g = mean[v], arms[arms['variant'] == v]
    at_top = g.loc[g['lr'] == top, 'first_logit_1000']  # one per seed
    hit = at_top.dropna()
    alarm = (f'step {int(hit.min()):,} ({len(hit)} of {len(at_top)})'
             if len(hit) else '—')  # the earliest, and how many seeds
    print(f'{v:>8} {m.idxmin():7g} {lr_sensitivity(m, math.log(V)):11.2f} '
          f'{m[top] - m.min():12.2f} {g["max_logit"].max():13,.0f} '
          f'{alarm:>21}')
print(f'zero-layer reference: {inst.zero_layer:.2f}')
print(f'τ (t1) = {inst.tau}')
```

每一行是一个实验臂。先读敏感度。没有 logit 界时它是 1.14 奈特：在网格上平均，基线相对它自己的最佳速率损失超过一奈特。有 QK-norm 时它是 0.12，有 QK-clip 时是 0.15。第四列对最高速率说同样的事，那里基线结束时高出其最佳 2.9 奈特，QK-norm 0.2，QK-clip 0.3。软上限的敏感度是 0.25，但在最高速率上它结束时高出其最佳大约一奈特。

现在看最后两行，带有每一套配方都包含的东西的基线。梯度裁剪让范围停在原处，敏感度为 1.10。四倍长的预热做得稍多：它的最佳速率是 $4 \times 10^{-3}$，而基线的是 $10^{-3}$，它的敏感度是 0.90。在最高速率上二者都像基线那样失败。它们都不给 logit 设界，logit 在三行里都到达大约一百万。

logit 那一列对两个实验臂需要小心。对软上限，它是上限之前的 logit。softmax 至多看到 50，而它背后的乘积到达 $10^5$，这正是 Kimi K2 的作者对软上限提出的反对。对 QK-clip，值 169 位于 $\tau = 30$ 以上，因为监视器在优化器步之后、该步裁剪之前读 logit，并且因为监视器和裁剪各自只看到一条序列。在没有界的三个实验臂里，最后一列显示增长开始得有多早：在最高速率上，基线的 logit 到第 50 步就超过 1,000。下一个单元格沿网格跟随基线。

```{.python .input #reference-model-stable-lr-edge}
%%tab pytorch
by_seed = arms.pivot_table('loss', 'lr', ['variant', 'seed'])
gap = by_seed['none'] - by_seed['qk_norm']  # paired: same seed, batches
spread = (by_seed['none'][0] - by_seed['none'][1]).abs()
noise = 3 * max(spread[LRS[0]],
                abs(by_seed['qk_norm'][0] - by_seed['qk_norm'][1])[LRS[0]])
clip_gap = mean['clip'] - mean['none']
dead = arms[arms['min_entropy'] < 0.1]
print(f'Δ = baseline − QK-norm (paired); 3 × seed difference at '
      f'{LRS[0]:g}: {noise:.3f}')
print(f'{"lr":>7} {"Δ seed 0":>9} {"Δ seed 1":>9} {"resolved":>9} '
      f'{"clip − none":>11} {"seed diff":>9} {"collapsed":>9}')
for lr in LRS:
    hit = ((dead['variant'] == 'none') & (dead['lr'] == lr)).any()
    print(f'{lr:7g} {gap.loc[lr, 0]:+9.3f} {gap.loc[lr, 1]:+9.3f} '
          f'{"yes" if (gap.loc[lr] > noise).all() else "no":>9} '
          f'{clip_gap[lr]:+11.3f} {spread[lr]:9.3f} '
          f'{"yes" if hit else "no":>9}')
base, low = arms[arms['variant'] == 'none'], dead[dead['variant'] == 'none']
print(f'collapsed baseline cells: {len(low)} of {len(base)}; finite: '
      f'{int(low["first_nonfinite"].isna().sum())}; above the zero-layer '
      f'loss: {int((low["loss"] > inst.zero_layer).sum())}')
print(f'{"":>21}' + ''.join(f'{v:>9}' for v in VARIANTS))
rates = [first_collapsed_rate(arms, v) for v in VARIANTS]
print(f'{"first collapsed rate":>21}'
      + ''.join(f'{"—" if r is None else f"{r:g}":>9}' for r in rates))
print(f'{"smallest entropy":>21}' + ''.join(
    f'{arms.loc[arms["variant"] == v, "min_entropy"].min():9.3f}'
    for v in VARIANTS))
```

这张表把基线与它的 QK-norm 配对相比较，即同一种子、相同批量的运行。在预设自己的速率上，基线在两个种子里都落后 0.03 奈特。那很少，但它超过 0.023，即这一速率上两个实验臂种子差中较大者的三倍，这是 `resolved` 那一列在这里代替区间所施加的测试。在 $2 \times 10^{-3}$ 和 $4 \times 10^{-3}$ 上，间隙在 0.05 到 0.14 奈特之间。在 $8 \times 10^{-3}$ 上它跳到 0.9 到 1.6 奈特之间，在两个最高速率上是 2.3 到 2.8。基线可用的范围在 $4 \times 10^{-3}$ 附近结束，是预设速率的四倍。

`clip − none` 那一列纠正一个预期，它旁边那一列说出这一纠正可以信任到什么程度。梯度裁剪确实降低基线的最终损失。在 $2 \times 10^{-3}$、$4 \times 10^{-3}$ 和 $1.6 \times 10^{-2}$ 上，增益大约是 0.1 奈特，明显高于两个种子之间的差。在 $8 \times 10^{-3}$ 和 $3.2 \times 10^{-2}$ 上，种子相差几乎与增益一样多或远更多，我们什么都不下结论。在较低速率上，裁剪几乎只在最初一百步活跃，因此它在那里得到的，是在训练开始时得到的。裁剪不做的是防止坍塌。被裁剪实验臂的第一个坍塌速率是网格的下一步，从那里起它像基线那样失败。

表下面的行描述失败。十二次基线运行里有七次坍塌，并且七次全部以有限损失结束。网格里没有一次运行产生 NaN。模型带着已经停止注意的注意力继续训练。七次里有四次结束于 6.47 以上，即二元语法模型的损失，它在一个速率上训练过一次，并且只有调过才会更好。一个注意力已经坍塌的模型，因此可以比一个没有注意力的模型更差。这就是要记录熵和 logit 的原因：在它的损失曲线里，一次坍塌的运行看起来像一次学得很慢的运行。

输出的最后两行说出哪些实验臂坍塌了。它们对每个实验臂给出它第一次坍塌的速率，以及它任何一次运行的任何一步上任何块所达到的最小熵。基线以及它带裁剪和长预热的两个亲戚，在某个速率上坍塌了。带注意力补救的三个实验臂一个都没有，而 QK-clip 最接近阈值，在最高速率上是 0.105 奈特。

这张表也迫使我们承认一点。QK-norm 在我们测试的每一个速率上都领先于基线，包括预设自己的，并且我们的模型所跟随的已发布解码器使用它。参考模型没有用 QK-norm 训练，理由属于本章而不是良好实践：有了 QK-norm，就不会有不稳定性可供研究，QK-clip 也无事可做。为了使用而训练模型的读者，应当打开 QK-norm。

```{.python .input #reference-model-stable-lr-plot}
%%tab pytorch
end = t1_cfg.steps - t1_cfg.decay  # the last step at the peak rate
end -= end % d2l.INST_STATS_EVERY  # its last statistics step
d2l.plot_lr_grid(arms, {'loss': ('final val loss', inst.zero_layer),
                        'max_logit': ('largest logit', TAU_T1),
                        'peak_entropy': (f'entropy at step {end:,} (nats)',
                                         None)},
                 VARIANTS, logy=['max_logit'])
```

图显示同样的运行，两个种子作为点，一条线穿过它们的均值。从右往左读面板。第三个显示熵最低的那个块在一步上的熵，即平稳阶段结束时，而表取的是整次运行的最小值。对没有界的三个实验臂，从 $8 \times 10^{-3}$ 起它在零或靠近零，而对 QK-norm 在每一个速率上都在 1.6 到 2.7 奈特之间。在第二个里，那三个实验臂的最大 logit 跨网格爬升四个数量级，而 QK-norm 的停在 15 到 32 之间。在第一个里，损失在熵到达零之处偏离，有一个例外。在 $8 \times 10^{-3}$ 上，长预热的实验臂在两个种子里都丢掉了它的熵，而它的损失仍然与 QK-norm 的持平。网格再往上一步，它像其他的那样失败。我们对一次不花费损失的坍塌没有解释，我们把它记作一项警告：低熵说出该往哪里看，并且它还不是对这次运行的判决。

软上限以另一种方式有教益。它的原始 logit 随基线的一起爬升，但它的熵从未落到大约 0.3 奈特以下，并且它的损失保持在其最佳的一奈特之内。一个大 logit 的大部分损害是经由 softmax 造成的。

### 坍塌开始时的监视器（Monitors at the Onset of Collapse）

我们现在可以问参考日志回答不了的问题。日志的哪一列警告坍塌，哪一列把坍塌与一次只是学得更慢的运行区分开？取基线在它坍塌的最低速率上，$4 \times 10^{-3}$、种子 0，以及它的 QK-norm 配对。单元格记录四个警报各自第一次响起的步：

- 最大 logit 超过 1,000；
- 最小熵落到 0.1 奈特以下；
- 梯度范数，相对于配对的，离开它在预热之后 200 步里曾有的范围；
- 损失，在 20 步上平均，高出配对 0.1 奈特。

四个阈值都在运行之前固定。输出的最后一行把损失警报施加到两个更低的速率上，在那里这个种子没有坍塌。

```{.python .input #reference-model-who-moves-first-at-t1}
%%tab pytorch
lr_c = first_collapsed_rate(arms, 'none', seed=0)
if lr_c is None:  # pre-registered: the claim is dropped
    print('no baseline rate collapsed: every entropy stayed above 0.1 nats')
else:
    start = t1_cfg.warmup  # the grad-norm band: the 200 steps from here
    steps = d2l.collapse_crossings(inst, lr_c, start, seed=0)
    rule = 'loss 0.1 above QK-norm'
    at = steps[rule]
    print(f'baseline at lr {lr_c:g} (first collapsed rate), seed 0')
    for name, s in steps.items():
        lead = ('' if s is None or at is None or s == at else
                f', {abs(at - s)} steps {"before" if s < at else "after"} '
                'the loss')
        never = (f'never (searched from step {start + 200})'
                 if name == 'grad norm moves' else 'never')
        print(f'{name:>22}: ' + (never if s is None else f'step {s:,}')
              + lead)
    calm = arms[(arms['variant'] == 'none') & (arms['seed'] == 0)
                & (arms['min_entropy'] >= 0.1)]  # the same rule, no collapse
    null = [(lr, d2l.collapse_crossings(inst, lr, start)[rule])
            for lr in sorted(calm['lr'])]
    print(f'{"loss rule, no collapse":>22}: ' + ', '.join(
        f'{"never" if s is None else f"step {s:,}"} at {lr:g}'
        for lr, s in null))
    tr = inst.traces[(inst.traces['seed'] == 0) & (inst.traces['lr'] == lr_c)]
    pair = tr[tr['variant'].isin(['none', 'qk_norm'])].copy()
    loss = pair.pivot(index='step', columns='variant', values='loss')
    gap = (loss['none'] - loss['qk_norm']).rolling(20).mean()  # the rule's
    pair['loss − QK-norm'] = pair['step'].map(gap).where(
        pair['variant'] == 'none')  # one line: the baseline's gap
    d2l.plot_traces(pair, ['max_logit', 'min_entropy', 'grad_norm',
                           'loss − QK-norm'],
                    by='variant', logy=['max_logit', 'grad_norm'],
                    dashed=['qk_norm'], refs={'loss − QK-norm': 0.1},
                    figsize=(5, 5), legend=dict(loc='lower right', ncol=2))
```

损失警报最先响起，在第 51 步，而熵直到 309 步之后才越过它的阈值。那么损失是早期警告吗？看最后一行：同一个警报也在 $10^{-3}$ 和 $2 \times 10^{-3}$ 上响起，那里什么都不坍塌。它报告带 QK-norm 的运行领先，在 $2 \times 10^{-3}$ 上 46 步之后，在 $10^{-3}$ 上 564 步之后，并且它不能把坍塌与一次普通的落后区分开。一个在每一次运行里都响的警报不是警告。

另外两个警报以相反的方式失败。logit 警报从不响：在这一速率上最大 logit 峰值低于 500，而 1,000 的阈值对它太高。梯度范数测试根本无法施加，因为它的参照窗口，预热之后的 200 步，在运行已经改变之后才开始。到第 90 步熵已经降到大约 0.2 奈特，因此这项测试会把运行与一个已经在走向坍塌的自身版本相比较。

剩下的是图。基线的熵在最初一百步内落到大约 0.2 奈特，在那里徘徊，并在第 360 步首次跌到 0.1 以下，而它的 QK-norm 配对保持大约 2 奈特。它的最大 logit 在运行的大部分时间里是配对的十倍以上。两次运行的梯度范数很难区分，并且损失间隙在健康运行里也会打开。因此有意义的两列是注意力熵和最大 logit，后者带一个适合该模型的阈值。它们以何种顺序越过，在这个规模上用处不大。

这里有两点保留。这个速率是一个边界情形：第二个种子的熵停在阈值之上一点点，并且这里的损失间隙并不比 $2 \times 10^{-3}$ 上更大。网格再往上一步，损失毫无疑问地失败。并且熵是特异的，但并非不会出错。在基线里，每一次结束时落后其配对 0.9 奈特或更多的运行都坍塌了，并且没有一次保持其熵的运行损失超过 0.14 奈特。但这次运行以及 $8 \times 10^{-3}$ 上两次长预热的运行，按我们的定义坍塌了，并且损失很少。

### 最大 Logit 与模型大小（The Largest Logit and Model Size）

学习率通常在小模型上调节，然后用在大模型上。对小模型安全的速率，对大模型也安全吗？:citet:`Wortsman.Liu.Xiao.ea.2024` 发现并非如此：没有 logit 界时，他们的模型发散的速率随模型增长而下降。我们可以用手边的形状测试这一点。四个模型，从小型预设到参考模型的形状，在 1,024 个词元的窗口上用网格基线的配方训练，300 步、四个速率、两个随机种子。统计量是第 300 步的最大 logit。为了使测试成为一项预言，对每个速率，把对数 logit 对照对数大小的一条线只拟合到三个更小的形状上。它对最大形状的预言，带一个 95% 区间，在那个形状被训练之前就存下来了。这里的大小指嵌入以外的参数，1,260 万到 1.133 亿，因为嵌入不参与注意力。

```{.python .input #reference-model-the-largest-logit-and-model-size-1}
%%tab pytorch
#@save
def logit_fit(runs, at, level=0.95):
    """Per rate: the least-squares line of log largest logit on log N
    through runs (columns lr, seed, N, logit), its slope with a level
    interval (slope_hw, the half-width), and its prediction at N = at with
    a level prediction interval for the mean of log logit over as many
    seeds as runs has, back in logit units. A rate with a non-finite logit
    (a diverged run) gets no line: dropping the point would censor the
    largest logits."""
    rows = []
    for lr, g in runs.groupby('lr'):
        x, y = np.log(g['N'].to_numpy(float)), np.log(g['logit'].to_numpy())
        n, x0 = len(x), math.log(at)
        if n < 3 or not np.isfinite(y).all():  # no interval from two points
            continue
        b, a = np.polyfit(x, y, 1)
        s = math.sqrt(((y - a - b * x) ** 2).sum() / (n - 2))  # residual sd
        sxx, t = ((x - x.mean()) ** 2).sum(), d2l.t_quantile(n - 2, level)
        h = t * s * math.sqrt(1 / g['seed'].nunique() + 1 / n
                              + (x0 - x.mean()) ** 2 / sxx)
        y0 = a + b * x0
        rows.append(dict(lr=lr, slope=b, slope_hw=t * s / math.sqrt(sxx),
                         intercept=a, predicted=math.exp(y0),
                         lo=math.exp(y0 - h), hi=math.exp(y0 + h)))
    return pd.DataFrame(rows, columns=['lr', 'slope', 'slope_hw', 'intercept',
                                       'predicted', 'lo', 'hi'])
```

```{.python .input #reference-model-the-largest-logit-and-model-size-2}
%%tab pytorch
SHAPES = ('t1', 'ladder-54m', 'ladder-88m', 'r2')  # the last one held out
xfer = d2l.size_transfer(SHAPES, lrs=(2e-3, 4e-3, 8e-3, 1.6e-2),
                         seeds=(0, 1), steps=300)
runs, held = xfer.table, xfer.table['shape'] == SHAPES[-1]
if xfer.gate == 'no-go':  # the pilot's pre-registered rule
    print(f'pilot: no size trend from {runs["N"].min() / 1e6:.1f}M to '
          f'{runs["N"].max() / 1e6:.1f}M parameters at 300 steps '
          '(gate failed)')
    for lr, g in runs.groupby('lr'):  # a diverged pilot run, if any
        if note := d2l.diverged_note(g):
            print(f'lr {lr:g}: {note}')
elif held.any():  # the full transfer ran
    N = runs.loc[held, 'N'].iloc[0]
    fit = logit_fit(runs[~held], at=N)
    assert np.allclose(fit.to_numpy(float),  # the prediction stored before
                       xfer.fit[fit.columns].to_numpy(float))  # r2 ran
    print(f'{"lr":>6} {"slope ± 95%":>12} '
          f'{f"logit at {N / 1e6:.1f}M, predicted [95%]":>32} '
          f'{"measured":>9}')
    for lr, g in runs.groupby('lr'):
        h = g[g['shape'] == SHAPES[-1]]  # the held-out runs at lr
        if lr not in fit['lr'].values:  # a diverged run at a smaller shape
            print(f'{lr:6g} no fit: {d2l.diverged_note(g.drop(h.index))}')
            continue
        r = fit[fit['lr'] == lr].iloc[0]
        pi = f'{r.predicted:,.0f} [{r.lo:,.0f}–{r.hi:,.0f}]'
        if h['first_nonfinite'].notna().any():
            m = f'diverged (step {h["first_nonfinite"].min():.0f})'
        else:  # the geometric mean of the two seeds
            m = math.exp(np.log(h['logit']).mean())
            m = f'{m:9,.0f} ' + ('inside' if r.lo <= m <= r.hi else 'outside')
        print(f'{lr:6g} {r.slope:5.2f} ± {r.slope_hw:.2f} {pi:>32} {m}')
    d2l.plot_size_transfer(xfer, fit, held=SHAPES[-1])
```

在每一个速率上斜率都为正，区间离开零，并且四个斜率里有三个靠近 1。在固定学习率和固定步上，最大注意力 logit 大约与模型大小成比例增长。留出的形状，用空心标记画出，与拟合一致到两个种子所能显示的程度：它测得的 logit 在全部四个速率上都落在预言区间之内。区间很宽，从一端到另一端可达一个数量级，并且测得值在三个较高速率上低于预言，因此“与拟合一致”是我们所能说的全部。实际后果足够确定。在一个大九倍的模型里，同样的速率在同一步产生大若干倍的 logit，并且在斜率为 1 之处大约大九倍。一个让小模型的注意力安然无事的速率，可能不让大模型的注意力安然无事，而显示这一点的监视器每隔几步花费一次探测。

### 十倍学习率（Ten Times the Learning Rate）

参考模型自己在高速率上会失败吗？全规模上的最后一个实验，以 $6 \times 10^{-3}$ 训练它 500 步，是它速率的十倍，参考配方其余不变，梯度裁剪也包括在内。一个实验臂照原样跑，一个带 QK-clip，其阈值 $\tau = 50$ 来自与此前相同的规则，施加到参考日志的第 300 到 500 步。参考运行的最初 500 步是基线。这就是本节开篇所看的那次运行。

```{.python .input #reference-model-ten-x}
%%tab pytorch
TAU = tau_rule(log, 300, 500)
t2 = d2l.instability_arms(r2_config('r2'), lrs=(6e-3,),
                          variants=('none', 'qk_clip'), steps=500, tau=TAU)
d2l.plot_traces(t2.traces, ['max_logit', 'loss'], by=['lr', 'variant'],
                logy=['max_logit'])
```

```{.python .input #reference-model-ten-x-table}
%%tab pytorch
names = {'baseline': 'baseline', 'none': 'no cure', 'qk_clip': '+ QK-clip'}
print(f'τ = {t2.tau}')  # TAU, or the T1 grid's τ while the arms are pending
print(f'{"arm":>18} {"final loss":>10} {"largest logit":>13} '
      f'{"first non-finite step":>21}')
for _, r in t2.table.iterrows():
    first = '—' if pd.isna(r['first_nonfinite']) else int(
        r['first_nonfinite'])
    print(f'{f"{r.lr:g} {names[r.variant]}":>18} {r["final_loss"]:10.3f} '
          f'{r["max_logit"]:13.0f} {first:>21}')
```

这次运行并不失败。在十倍学习率上，最大 logit 大约增长十倍，到大约 400（标为 “no cure” 的那一行），而损失对此毫无显示。相反，高速率上的两次运行在第 500 步都*领先*于基线，3.97 和 3.95 对 4.18，正如人们对训练早期更高速率所预期的。QK-clip 把 logit 保持在 50 到 70 之间，损失与没有它的实验臂相差在 0.02 奈特之内，因此它去掉增长，而我们看不到代价。

我们应当坦白说出这个实验不显示什么。五百步不是一次运行，并且我们不知道没有 QK-clip 的模型在剩下的 5,500 步里会做什么。开篇留下的问题，这样一个大小的 logit 是否无害，因此在全规模上没有解决。logit 增长以坍塌告终的证据，是小型预设上的网格。全规模上的运行加上三件事：参考配方有余量，一个 logit 可以在一条看起来比基线更好的损失曲线下增长十倍，并且 QK-clip 止住增长。

### Adam 下的一个坏批量（One Bad Batch under Adam）

一次运行出错的第二种方式与注意力无关。假定在三十亿个词元里某处有一个与其他不同的批量，并且它的梯度比此前任何梯度都大许多倍。参考运行没有遇到这样的批量，正如我们所见：它最糟的梯度是中位数的 2.9 倍。其他运行遇到过。Adam 对它做什么？

让我们计算这一步。假定一个坐标的梯度跳到一个远高于其历史的值。梯度的运行均值吸收新值的分数 $1 - \beta_1$，平方的运行均值吸收其平方的分数 $1 - \beta_2$，并且历史在二者里都可以忽略。更新是第一个与第二个的平方根之比，

$$
\frac{1-\beta_1}{\sqrt{1-\beta_2}} \textrm{ learning rates},
$$

对 $\beta_2 = 0.95$ 是 0.45，对 $\beta_2 = 0.999$ 是 3.2。（在第 300 步，二阶矩的偏差校正（bias correction）仍在工作，后者是 1.6。）坏梯度的大小已经相消。每一个坐标沿坏批量所指定的方向，移动学习率的一个固定倍数。把这与一次普通步比较，0.23 个学习率，方向多半是噪声。这里是语言模型用 $\beta_2 = 0.95$ 而不是 Adam 默认的 0.999 来训练的最简单理由：对平方梯度有短记忆时，分母在同一步内就追上一个突然的梯度。

实验重放历史。从小型预设的一份已保存状态，我们把训练继续两次，每次 150 步：一次在某一步替换进一个坏批量，一次把普通批量留在原处。两次重放在那一步之前和之后看到完全相同的数据，因此它们损失之差，即*超额损失*（excess loss），就是那一个批量的效应。

四件事被变动，如单元格里的元组 `ARMS` 所列：

- $\beta_2$，0.95 或 0.999，各自用一个直到已保存状态都用那个值训练的模型；
- 重放从之开始的状态：第 76 步（预热结束）、第 250 步，或第 1,297 步（平稳阶段结束）；
- 坏批量的种类：`random` 用均匀随机词元填满序列，`n-gram` 用一个七个词元的短语重复到窗口末尾来填满它们，这是 OLMo 2 在其尖峰之前的批量里发现的那类文本 :cite:`OLMo.2025`；
- 被替换的 64 条序列的个数：随机批量里全部，n 元语法（n-gram）批量里 1、8 或 64。

六个实验臂从已保存状态起带 1.0 的梯度裁剪再跑一次。所有其他重放不带裁剪运行，并且全部以恒定速率 $10^{-3}$ 运行。

在结果之前应当说出两个极限。重放在这块 GPU 上并不精确到比特。同一状态、相同批量的两次重放相差至多 0.0025 奈特，即*重放地板*（replay floor），低于大约两倍该值的超额什么都不意味。并且每一行是一次重放，因此我们读方向和粗略大小。

```{.python .input #reference-model-spike}
%%tab pytorch
ARMS = (  # β2, state (step), bad step, batch, sequences of 64, clip twin
    (0.95, 250, 300, 'random', 64, True),
    (0.95, 250, 300, 'ngram', 1, True),
    (0.95, 250, 300, 'ngram', 8, True),
    (0.95, 250, 300, 'ngram', 64, True),
    (0.999, 250, 300, 'random', 64, True),
    (0.999, 250, 300, 'ngram', 8, True),
    (0.95, 76, 80, 'ngram', 8, False),
    (0.95, 1297, 1301, 'ngram', 8, False))
spike = d2l.spike_replay(r2_config('t1', clip=None), ARMS, period=7,
                         source=300)
d2l.plot_spike(spike)
```

```{.python .input #reference-model-spike-table}
%%tab pytorch
def show(v, fmt):  # steps: None (NaN) = not back within the window
    if fmt != 'steps':
        return f'{v:{fmt}}'
    return f'>{d2l.SPIKE_WINDOW}' if pd.isna(v) else f'{v:.0f}'

def pair(r, col, fmt):  # no clip / clip; '—' where there is no clip twin
    twin = not pd.isna(r.peak_clip)
    return (f'{show(getattr(r, col), fmt)} / '
            + (show(getattr(r, col + '_clip'), fmt) if twin else '—'))

if len(spike.table):  # nothing but the label while the result is pending
    print(f'{"β2":>5} {"state":>5} {"batch":>10} {"norm÷med":>8} '
          f'{"peak excess":>15} {"steps < 2×floor":>15} '
          f'{"summed excess":>15}')
    for r in spike.table.itertuples():
        batch = 'random' if r.batch == 'random' else f'n-gram ×{r.k}'
        print(f'{r.beta2:>5g} {r.state:>5} {batch:>10} {r.norm_ratio:8.1f} '
              f'{pair(r, "peak", ".4f"):>15} {pair(r, "recover", "steps"):>15}'
              f' {pair(r, "total", ".2f"):>15}')
    print(f'replay floor (same state, same batches, no bad batch): '
          f'{spike.floor:.1e}')
```

带两个数的单元格读作“无裁剪 / 有裁剪”。`norm÷med` 那一列是坏批量的梯度范数除以带普通批量的重放的中位数范数。`steps < 2×floor` 那一列计数超额保持低于两倍地板之前的步数，`>100` 意味着它在窗口内没有做到。先看无裁剪的数。

一批噪声很贵，并且在长记忆下更贵。随机批量在峰值大约花费 0.6 奈特（$\beta_2 = 0.95$）和大约 2 奈特（0.999），那里第一步大三倍半。两种情形里，损失在 100 步之后都没有回到普通重放的损失。图显示超额起初很快下降，然后在远高于地板处持平：一个模型不会在一百个好步里忘掉一个坏步。一道练习问损害存在哪里。（$\beta_2$ 的两个值来自两次不同的训练运行，因此这比较两个模型，并不是配对差。它的方向与计算一致。）

重复的 n 元语法，携带它们的序列越多就越贵。64 条里的一条无法被检测：它的峰值 0.005 奈特低于两倍地板。八条给出峰值 0.03，六十四条给出峰值 0.11，并且求和超额以同样的顺序增长。一个批量里单独一篇退化文档是无害的。一个装满它们的批量不是。

状态也要紧。同样的八条序列批量，在第 250 步的状态上效应最大，在第 76 步较小，在平稳阶段结束时最小。后者也是运行在窗口内恢复的唯一一行，在 23 步之后。早先那一行应当带着保留来读，因为那一步的普通批量碰巧本身就是一次梯度事件。

现在看有裁剪的数。裁剪在每一个有真实超额的行里都降低了求和超额，在 $\beta_2 = 0.95$ 上因子为二到六，对 0.999 上的随机批量因子大约六十。对峰值有一个自然的预言：把范数 $n > 1$ 的梯度裁到范数 1，应当把损害按因子 $n$ 切开。表打印的是相对于中位数的范数，而不是 $n$ 本身，因此我们从记录的范数引用因子。在 $\beta_2 = 0.999$ 上预言成立。随机批量的梯度被缩小 24 倍，它的峰值下降 26 倍，而对 n 元语法批量两个因子都是 1.8。在 $\beta_2 = 0.95$ 上它不成立。随机批量的梯度被缩小 14 倍，它的峰值下降四倍。有六十四条坏序列时，因子是 17 和 1.7，并且有八条坏序列的批量的峰值根本不下降。

一个可能的理由是上面的计算。有 $\beta_2 = 0.95$ 时，单独一步把平方坏梯度的 5% 放进二阶矩，这足以让分母跟随梯度的尺度。更新于是几乎不依赖于那个尺度，把梯度缩小改变很少。有 0.999 时分数是 0.1%，分母滞后，并且更新与裁剪所缩小的梯度成正比。我们把这作为对每种设定两三行的一种读法提供；实验并不是为测试它而设计的。

裁剪前的梯度范数，即循环所记录的那个，显示除最小的以外每一个坏批量。对随机词元和六十四条坏序列，它是中位数的 30 倍以上，对八条是 2.5 到 5 倍，对一条则没有什么异常。

重放也提示一套程序，:numref:`tab_lm_inst_diagnosis` 把它汇总。当一个损失偏离它应当读出的值时，回到一份已保存状态，把那些步重放两次，一次如它们本来那样，一次把可疑批量换成另一个。若批量走了偏离也走了，原因是数据，并且那个批量被跳过。若它带着普通批量回来，原因是模型的状态，本节的补救适用。并且若相同批量的两次重放彼此不同，差别是机器的算术，它给其他一切设定地板。在我们的重放里，状态改变了一次尖峰的大小，从第 250 步起是地板的 13 倍，从第 1,297 步起是 4 倍。它从未产生一次。不需要坏批量的失败，是我们在网格上看到的坍塌。

:损失偏离它应当读出的值的三种原因，重放如何把它们区分开，以及本节所测量的例子。
:label:`tab_lm_inst_diagnosis`

| 原因 | 重放中的特征 | 这里测得 |
|---|---|---|
| 坏数据 | 偏离跟随一个批量，并且当另一个批量取代它时不出现 | 64 条里八条重复 n 元语法序列：从三个状态起，峰值超额为地板的 4 到 13 倍 |
| 不稳定状态 | 偏离带着普通批量出现，更低的速率或 logit 界去掉它 | 网格基线从 $4 \times 10^{-3}$ 起：没有坏批量时熵低于 0.1 奈特，而相同批量上的 QK-norm 不坍塌 |
| 数值 | 同一状态、相同批量的两次重放不同 | 这块 GPU 上至多 0.0025 奈特 |

### 重复 N 元语法过滤器（The Repeated N-gram Filter）

若坏批量是坏数据，最便宜的补救是去掉数据。OLMo 2 丢掉每一篇含有 1 到 13 个词元的 n 元语法连续重复 32 次或更多的文档，并报告因此尖峰更少，尽管并非没有 :cite:`OLMo.2025`。这样一条规则会标出我们训练窗口的多少？我们把它施加到小型预设训练集（training set）的 1,024 个词元窗口上。

```{.python .input #reference-model-olmo-2-s-repeated-n-gram-rule}
%%tab pytorch
flags = d2l.repeated_ngram_flags(train, T=1024, min_repeats=32, max_n=13)
k, n = len(flags.table), flags.windows
print(f"windows flagged by OLMo 2's rule: {k:,} of {n:,} ({k / n:.3%})")
if k:
    r = flags.table.iloc[0]
    print(f'example: n-gram of length {r["period"]} repeated '
          f'{r["repeats"]} times: {r["text"]}')
```

十万个窗口里六个，并且例子是一行项目符号，那是排版而不是一篇退化文档。训练集是按发布的 FineWeb-Edu，它背后的流水线已经施加了 :numref:`sec_lm_quality_filtering` 的重复规则，给这条规则留下几乎无可发现。这个计数也给我们的重放定位。在 97,656 个里有六个被标出的窗口，一个 64 个窗口的批量大约每 250 个批量含有其中一个，而一个批量里一条坏序列正是我们甚至无法检测的情形。一个有八条的批量属于一个跳过了这类过滤的语料。

我们从关于一份日志的三个问题开始。:numref:`tab_lm_ref_log` 收集答案：日志所含的各列、每一列在运行健康时读出什么，以及它在我们制造的失败里读出什么。

:训练日志的各列、每一列在本节健康运行里读出什么，以及它在故意制造的失败里读出什么。
:label:`tab_lm_ref_log`

| 列 | 健康运行 | 失败及其原因 |
|---|---|---|
| 第一步的损失 | $\ln V + d\sigma^2/2$，这里 10.55 | 偏离超过 0.1：初始化或损失有故障 |
| 裁剪前的梯度范数 | 预热期间下降，然后平坦；从未超过其近期中位数的 3 倍 | 一步达到中位数的若干倍到 30 倍：一个坏批量 |
| 每个单位学习率的更新 RMS | 每个矩阵略低于 0.229 | 那的一半：$\epsilon$ 与 $\sqrt{\hat v}$ 一样大 |
| 最大注意力 logit | 几十，不增长 | 几百步内几百及以上：对没有 logit 界的模型速率太高 |
| 最小注意力熵 | 在预设速率上，平稳阶段结束时 1.5 奈特或更多；有 QK-norm 时在每一个速率和每一步上都高于 0.6 | 低于 0.1 奈特：坍塌的注意力 |
| 验证损失 | 下降，衰减再加最后 0.1 奈特；小于若干种子散布（0.012 奈特）的差别是噪声 | 落后配对运行 1 到 3 奈特，全程有限：坍塌的注意力 |
| MFU | 平坦，在一个属于这个模型在这台机器上的值 | 没有其他列共享的凹陷：看机器 |

有一项设定在 GPU 为本节训练的任何运行里从未变动，无论健康还是坍塌：每一个矩阵乘积都在十六位浮点下计算。同样的 GPU 也在八位下做乘法，更新的在四位下。一次运行能否在那种算术下存活，以及它得到什么，是下一个问题。

## 小结

一次预训练（pretraining）运行通过它的日志来读，而日志的大多数列有一个可以在运行开始之前算出的值：参数计数、每个词元的浮点运算次数以及随之的 MFU、初始化时的损失、当梯度是噪声时一次 AdamW 更新的大小。我们的参考运行，一个有 1.38 亿个参数、在 31.5 亿个词元上训练的解码器，匹配了每一项预言，此外没有做什么值得注意的；它的检查点、权重平均和衰减，对照一个小型预设的种子散布来读。没有注意力 logit 界时，可用的学习率范围很窄。超出它，注意力在没有 NaN 或错误的情况下坍塌，因此损失只显示一次学得很慢的运行，而注意力熵和最大 logit 显示原因。QK-norm 和 QK-clip 去掉这一失败，而梯度裁剪和更长的预热做不到，并且由于最大 logit 随模型大小增长，在小模型上调好的速率在大模型上余量更少。一个坏批量是一种分开的失败，对平方梯度的短记忆、裁剪和干净数据对它有帮助。

## 练习

1. **两种计数里的嵌入。** 绑定的嵌入作为 $Vd$ 个参数进入 :eqref:`eq_lm_ref_params`，作为每个词元 $6Vd$ 次浮点运算进入 :eqref:`eq_lm_ref_flops`。
    1. 解释为什么输入查找不花费浮点运算，而输出层在前向传播花费 $2Vd$、在反向传播花费 $4Vd$。
    1. 若两个矩阵不再绑定，$N$ 和 $F$ 如何改变？
    1. 对参考模型，在 $T = 4{,}096$ 处 $F$ 的哪一份是输出层，在 $T = 1{,}024$ 处呢？这对小模型更大词表的代价说明什么？

1. **衰减的份额。** 一个预热–平稳–衰减调度把其步数的最后分数 $\delta$ 花在线性衰减到零上。忽略预热。
    1. 证明衰减持有所有学习率之和的分数 $\delta/(2-\delta)$，对 $\delta = 0.15$ 大约 8%。
    1. 在参考运行里，衰减把验证损失降低 0.11 奈特，与此前 2,100 步一样多。比较两段里每个单位求和学习率所得到的损失。这一比较关于衰减做什么说明什么？

1. **纸上的 QK-clip。** 一个头有最大 logit $S > \tau$。QK-clip 把它的查询投影乘以 $(\tau/S)^{\alpha}$，把它的键投影乘以 $(\tau/S)^{1-\alpha}$。
    1. 证明对该头的每一个 logit，无论 $\alpha$ 如何，都被乘以 $\tau/S$。
    1. 裁剪对该头的 $\mathbf{W}_Q^\top\mathbf{W}_Q - \mathbf{W}_K^\top\mathbf{W}_K$ 做什么？对哪个 $\alpha$，一个满足 $\mathbf{W}_Q^\top\mathbf{W}_Q = \mathbf{W}_K^\top\mathbf{W}_K$ 的头保持这一性质？
    1. 裁剪之后，被监视序列上的最大 logit 是 $\tau$。:eqref:`eq_lm_ref_logit_bound` 现在是否把下一个批量的 logit 界在 $\tau$？用你的答案解释网格表里的值 169。

1. **一次大梯度之后的 Adam。** 假定一个坐标在第 $t$ 步的梯度大到两个矩的历史都可以忽略，并且此后所有梯度都可以忽略。
    1. 以学习率为单位推导更新 $(1-\beta_1)/\sqrt{1-\beta_2}$，并证明二阶矩的偏差校正把 $\beta_2 = 0.999$ 的 3.2 在 $t = 300$ 变成 1.6。
    1. 证明 $k$ 步之后更新小了因子 $(\beta_1/\sqrt{\beta_2})^k$。对 $\beta_2 = 0.95$，它在多少步之后落到噪声值 0.229 以下，对 $t = 300$ 处的 $\beta_2 = 0.999$ 呢？
    1. 测得的超额损失持续超过 100 步。若损害不存在优化器的状态里，它存在哪里？

1. **离开噪声值的更新大小。** 取小型预设一个随机种子的日志（上面的 DataFrame `t1`，或你自己的一次运行：用 `d2l.PackedGPT.from_arch` 构建模型，用 `d2l.PackedStream` 构建流，并像玩具检查那样调用 `pretrain`）。
    1. 计算每一种模块在预热期间、平稳阶段和衰减中每个单位学习率的更新 RMS。哪些模块离 0.229 最远，朝哪个方向？
    1. 在参考运行的图里，嵌入从靠近 0.75 开始。一个步与步之间保持不变的梯度给出一个学习率的更新。解释为什么在最初几步里，靠近 1 的更新大小是可以预期的。
    1. 假定一个坐标的梯度均值为零、方差固定，并且相隔 $k$ 步的两步之间相关为 $\rho^{k}$，其中 $-1 < \rho < 1$。证明更新 RMS 是 $\sqrt{(1-\beta_1)(1+\beta_1\rho)/((1+\beta_1)(1-\beta_1\rho))}$ 个学习率。哪个 $\rho$ 可以解释键投影所显示的噪声值的 0.85，并且你如何在一次运行里测量 $\rho$？

1. **学习率与最大 logit。** 取大小迁移表的测得列。
    1. 当学习率加倍时，第 300 步的最大 logit 增长多少倍？
    1. 假定在 AdamW 下，$\mathbf{W}_Q$ 和 $\mathbf{W}_K$ 的每一个条目每步移动学习率的一个固定倍数。你会预期哪个因子？点名一个可能使测得因子更大的效应。

1. **高速率上的权重衰减。** PyTorch 的 AdamW 把权重衰减乘以学习率，因此网格最高速率上的基线被衰减得比预设速率上强 32 倍。鉴于衰减拉 $\mathbf{W}_Q$ 和 $\mathbf{W}_K$，预言这对 logit 增长是帮助还是伤害。然后在 $3.2 \times 10^{-2}$ 上训练小型预设的基线，不带梯度裁剪，一次用 `wd=0.1`，一次用 `wd=0.1 / 32`，并比较最大 logit、最小熵和最终损失。

1. **收尾一次运行的四种方式。** 训练小型预设，在第 1,297 步——其平稳阶段结束——保存一份完整状态。从这个状态，用预设的 229 步衰减收尾这次运行，用两倍长的衰减，用平稳阶段上权重的指数移动平均（exponential moving average, EMA）（:numref:`subsec_practice-weight-averaging`），以及用四个检查点的平均。验证损失里哪些差别是种子散布 0.012 奈特的若干倍？

1. **输出 logit 的漂移。** 步进函数返回 `log_z`，输出 softmax 的平均 $\ln Z$。用 QK-norm、峰值速率 $8 \times 10^{-3}$、十倍于其步数训练小型预设，一次用 `z_loss=1e-4`，一次用 `z_loss=0`（一块 GPU 上大约两小时）。十倍步数是十亿个词元，因此从更大的词元集合取它们，`data='4b'`，或者接受对预设一亿的十遍。$\ln Z$ 在两次运行里是否分开漂移，验证损失是否显示若干种子散布的差别？

1. **小型预设上的 Muon（开放）。** 对小型预设的矩阵，用 :numref:`sec_muon` 的 Muon 优化器替换 AdamW，并调节两个优化器的学习率。各自需要多少步才能到达本节 AdamW 运行的最终损失？这个比是否与 :citet:`Wen.Hall.Ma.ea.2025` 对 1 亿参数模型所报告的 1.4 倍因子一致？

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §21.2]{.kicker}

从日志读一次运行，一次一列预言<br>**预言的日志列 · MFU · 种子散布 · 检查点与阶梯 · 注意力 logit 增长 · QK-norm 与 QK-clip · 坏批量**
:::
:::

::: {.slide title="一次长运行从它的日志来读"}
[问题]{.kicker}

- 一份预训练作业占用四块 GPU 一个晚上，没有人盯着它。第二天早上，一份每步一行的文件必须说出运行是否顺利。
- 日志应当包含什么，每一列在健康运行里应当读出什么，而当运行不健康时它显示什么？

参考运行最糟的一刻，以及同一个模型在十倍学习率上：

@!reference-model-opening

::: {.d2l-note .warn}
在十倍速率上，最大注意力 logit 是参考运行的三倍，接下来 200 步的平均损失低 1.8 奈特。损失曲线显示一次训练得很好的运行。只有 logit 那一列显示出参考运行从未进入的一种状态。
:::
:::

::: {.slide title="日志的每一列都有一个预言值"}
[想法]{.kicker}

偏离预言是日志里值得读的部分，并且每一次偏离都有一个机制。

| 列 | 纸上预言 | 测得 |
|---|---|---|
| 参数 $N$ | 138,440,448 | 一致到最后一个参数 |
| 每个词元的训练浮点运算 $F$ | 在 4,096 个词元上 1.51 GFLOP | 相等（矩阵乘积） |
| 第一步的损失 | $\ln V + d\sigma^2/2 = 10.55$ | 10.53 |
| 更新 RMS，以学习率计 | 若梯度是噪声则为 0.229 | 0.17 到 0.22 |
| 最大注意力 logit | 由两个权重范数设界 | 大约 30，不增长 |
:::

::: {.slide title="参考模型：18 个块，宽度 768，4K 窗口"}
[模型]{.kicker}

- 带 RMSNorm、旋转位置、SwiGLU 和分组查询注意力的解码器：12 个宽度 64 的查询头共享 4 个键值头；32,768 个词元的绑定嵌入。
- `r2` 是参考运行，31.5 亿个词元。`t1` 是小型预设，几分钟就能训练完，并且可以用许多随机种子、以及会毁掉它的速率来跑。

@!reference-model-presets
:::

::: {.slide title="参数，逐项计数"}
[第一项预言]{.kicker}

$$N = L\left(2dHd_h + 2dH_{kv}d_h + 3df + 2d\right) + Vd + d$$

- 每个块：查询和输出投影（$d \times Hd_h$）、键和值投影（$d \times H_{kv}d_h$）、三个 SwiGLU 矩阵（$d \times f$）、两个增益向量。没有偏置。
- 绑定的嵌入计一次：这里是模型的 18.2%，用 GPT-2 的 50,257 个词元则是四分之一。

@!reference-model-param-count
:::

::: {.slide title="每个词元的浮点运算：矩阵加上注意力得分"}
[第二项预言]{.kicker}

$$F = 6N_{\textrm{mm}} + 12LHd_hT$$

- $6N_{\textrm{mm}}$：一个矩阵权重每个词元前向花费 2 次浮点运算，反向 4 次。嵌入查找免费；输出层是最大的单一乘积。
- $12LHd_hT$：完整 $T \times T$ 矩阵上的得分和加权和（PaLM 的约定）。只计因果一半会把 $F$ 降低超过五分之一。
- 在 $T = 4{,}096$ 处，注意力得分是 $F$ 的 45%。

@!reference-model-flops-check
:::

::: {.slide title="MFU：一次运行所用峰值算术的分数"}
[利用率]{.kicker}

$$\textrm{MFU} = \frac{(\textrm{tokens per second}) \cdot F}{(\textrm{number of GPUs}) \cdot P}$$

- $P$ 是一块 GPU 在这次运行的数字格式下的峰值算术速率：对一块在 bf16 下做乘法的 RTX 4090 是 165 TFLOP/s。
- 同样的硬件、同样的代码、两个模型。短窗口上的小矩阵乘积远低于峰值运行，并且 $F$ 所排除的运算占更大份额。MFU 属于模型与机器合在一起。

| 运行 | 模型与窗口 | MFU |
|---|---|---|
| 小型预设，一块 GPU | 2,500 万参数，1,024 个词元 | 0.19 |
| 参考运行，四块 GPU | 1.38 亿参数，4,096 个词元 | 0.55 |
:::

::: {.slide title="初始化时的损失是 ln V + dσ²/2"}
[第三项预言]{.kicker}

- 输出 logit 是单位 RMS 向量（$\|\mathbf{h}\|^2 = d$）与从 $\mathcal{N}(0, \sigma^2)$ 抽取的嵌入行的内积：方差为 $d\sigma^2$ 的独立正态变量。
- $V$ 个这样的指数之和的对数接近 $\ln V + d\sigma^2/2$，并且目标的 logit 平均为零。
- 有 $\sigma = 0.02$ 和 $d = 768$：$10.40 + 0.15 = 10.55$。

@!reference-model-init-loss

::: {.d2l-note}
第一个损失离其预言超过 0.1 奈特，是初始化或损失里的故障。一次前向传播就能找到它。
:::
:::

::: {.slide title="调度：预热、平稳阶段、衰减"}
[配方]{.kicker}

300 步预热，峰值 $6 \times 10^{-4}$，以及 6,000 步里最后 900 步的线性衰减：

@-reference-model-wsd[2-9]

::: {.d2l-note}
AdamW，$\beta_2 = 0.95$，权重衰减只作用在 126 个矩阵上，梯度裁剪在 1.0，z 损失 $10^{-4}(\ln Z)^2$。平稳阶段不依赖于运行的长度，因此衰减可以从其中任何状态分出。
:::
:::

::: {.slide title="循环记录什么，以及多久一次"}
[日志]{.kicker}

| 列 | 每隔 | 目的 |
|---|---|---|
| 损失、裁剪*之前*的梯度范数、每秒词元、MFU | 步 | 被裁剪的范数会藏起增长 |
| 每一种模块的更新 RMS，以学习率计 | 50 步 | 噪声或信号 |
| 每个块的最大注意力 logit 和注意力熵 | 50 步（`r2` 里 10） | 坍塌的原因与效果 |
| 输出 softmax 的平均 $\ln Z$ | 50 步（`r2` 里 10） | 输出 logit 的漂移 |
| 验证损失 | 250 步 | 200 万个留出词元 |
| 检查点与完整状态 | 选定的步 | 恢复、重放、分支 |
:::

::: {.slide title="玩具模型上对循环的两项检查"}
[正确性]{.kicker}

- **累积。** 一个含 8 个窗口的微批量，与四个各含 2 个的，必须给出同一步：损失除以这一步有效目标的全局计数。
- **恢复。** 一个在第 20 步写下状态之后被杀掉的作业，必须在相同的批量上继续。一个从第零步重新开始的调度，是经典的无声失败。

@!reference-model-loop-checks

@!reference-model-loop-resume
:::

::: {.slide title="三个随机种子给出尺子：0.012 奈特"}
[噪声]{.kicker}

小型预设训练三次，各自有自己的初始化和数据顺序：

@!reference-model-t1-runs

::: {.d2l-note .rule}
当一个差别的 95% 区间不含零时，它是*已分辨*的。没有区间时，不是若干种子散布的差别是噪声。更大的模型也被按这一散布要求，这是一项假定：它们自己的散布太贵，测不起。
:::
:::

::: {.slide title="参考运行：3.8 小时，没有事件"}
[运行]{.kicker}

::: {.cols .vc}
::: {.col}
- 四块 RTX 4090 上 31.5 亿个词元，没有重启；验证损失 3.03，略低于每字节一比特；MFU 0.55。
- 梯度范数只在早期超过裁剪阈值：2% 的步被裁剪。
- 最大注意力 logit 在预热中升到略高于 40，然后安定在 30 附近。它并不增长。
- 最糟的事件：一个梯度范数为其近期中位数 2.9 倍，在预热中。
:::

::: {.col .fig}
@!reference-model-dashboard
:::
:::
:::

::: {.slide title="Adam 对纯噪声的更新：0.229 个学习率"}
[更新大小]{.kicker}

- Adam 把梯度的运行均值除以它的平方的运行均值的平方根。
- 若梯度是噪声（独立的步、均值为零），分母是它的标准差，并且运行均值有其方差的 $(1-\beta_1)/(1+\beta_1)$：

$$\textrm{update RMS} = \sqrt{\frac{1-\beta_1}{1+\beta_1}} = 0.229 \textrm{ learning rates for } \beta_1 = 0.9$$

- 一个步与步之间保持不变的梯度给出 1 个学习率。测得值说出一个模块的梯度在步与步之间有多一致。
:::

::: {.slide title="每个矩阵都刚好坐在噪声值以下" layout="tall-output"}
[更新大小，测得]{.kicker}

@!reference-model-update-rms

::: {.d2l-note}
平稳阶段：噪声值的 0.83 到 0.94（值投影 0.73，仍在上升）。在衰减中，每个学习率的更新上升 2% 到 19%，绝对更新随学习率减半。
:::
:::

::: {.slide title="Epsilon 余量：在信任 1e-8 之前先读 √v" layout="tall-output"}
[Adam 的 epsilon]{.kicker}

Adam 除以 $\sqrt{\hat v} + \epsilon$。在 $\sqrt{\hat v}$ 降到 $\epsilon$ 之处，更新缩小，而损失曲线并不说出这一点。

@!reference-model-epsilon-headroom

::: {.d2l-note}
中位数是 $10^{-8}$ 的数百到数千倍：这里安全。在中位数上的 $\epsilon$，$5 \times 10^{-5}$，把更新减半并花费 0.15 奈特，这在一个被夸大的值上显示机制。
:::
:::

::: {.slide title="在安静运行上，一个警报在 20 次尝试里响一次"}
[假警报]{.kicker}

当一条序列的 20 步均值离开对之前 200 步拟合的线三个标准误时，它就*移动*了。测试在调度的边界上、以及平稳阶段 20 个安静步上施加：

@!reference-model-lead-lag-table

::: {.d2l-note}
在衰减开始时什么都不移动。在安静步上每一条序列在 20 次尝试里响一次，与在白噪声上一样频繁：在相信一个警报之前，先知道它的假警报率。哪一列最先警告，只能对一次陷入麻烦的运行来问。
:::
:::

::: {.slide title="在这个套件上损失与准确率一起移动"}
[检查点]{.kicker}

::: {.cols .vc}
::: {.col}
- 十一个检查点，五项多项选择任务及其全部题目：HellaSwag 26% 到 31%（随机 25%），ARC-Easy 34% 到 46%，SciQ 40% 到 69%。
- Winogrande 保持在随机的四个百分点之内，因此它的列是噪声。
- 衰减，第 5,100 到 6,000 步，把验证损失降低 0.11 奈特：种子散布的九倍。
:::

::: {.col .fig}
@!reference-model-checkpoint-evals[out=2]
:::
:::
:::

::: {.slide title="套件上的一个百分点处在分辨极限"}
[相邻检查点]{.kicker}

第 6,000 步的检查点在套件上是否优于第 5,700 步的那个？二者回答相同的题目，因此差别由对题目的配对自助法来测试：

@!reference-model-adjacent

::: {.d2l-note}
整个衰减是已分辨的，它之前的那一段也是。最后 300 步不是，尽管损失说它们有帮助。大约一个百分点的差别，处在五项任务所能看见的极限。
:::
:::

::: {.slide title="平均收回衰减的一半；没有选择偏置"}
[平均与选择]{.kicker}

- **平均**平稳阶段四个检查点的权重，去掉高学习率留在它们里面的一部分噪声，没有再走一步：

@!reference-model-averaging

- **选择。** 十一个检查点里最好的那个，是带噪声得分的最大值。在一半题目上选择、在另一半上打分，200 次：

@!reference-model-selection-bias

::: {.d2l-note}
从 3.14 到 3.08 靠平均，到 3.03 靠衰减。没有可测的选择偏置，因为最好的检查点几乎总是最后一个：偏置需要几乎打平的候选。
:::
:::

::: {.slide title="一个验证损失藏起文本的种类"}
[按领域的每字节比特]{.kicker}

::: {.cols .vc}
::: {.col}
- 验证文档按站点种类分组，加上一本不来自语料的留出书。
- 五组网页结束时靠近每字节一比特，并且平行改善，衰减也包括在内。
- 这本书花费大约每字节 1.7 比特：不像训练数据的文本仍然难得多。
:::

::: {.col .fig}
@!reference-model-domains
:::
:::
:::

::: {.slide title="阶梯：从四次运行得到十二个完毕的点"}
[分支点]{.kicker}

::: {.cols .vc}
::: {.col}
- 平稳阶段里的一份完整状态是一个*分支点*：任意长度的衰减都可以从它开始。
- 三个更小的模型（2,500 万、5,400 万、8,800 万）在大约每个参数 20 个词元上，带 10 和 5 处的分支衰减；参考运行同样。
- 按大小和按预算排序；最小间隙是 0.13 奈特，超过种子散布的十倍。
- 每一条线都以衰减的一弯结束：绝不要把平稳阶段的损失与完毕的损失相比较。
:::

::: {.col .fig}
@!reference-model-ladder
:::
:::
:::

::: {.slide title="注意力 logit 只由权重范数设界"}
[不稳定性]{.kicker}

$$s_{ij} = \frac{\mathbf{x}_i \mathbf{W}_Q \mathbf{W}_K^\top \mathbf{x}_j^\top}{\sqrt{d_h}}, \qquad |s_{ij}| \le \frac{g^2 d\,\|\mathbf{W}_Q\|_2\,\|\mathbf{W}_K\|_2}{\sqrt{d_h}}$$

- 宽度 256、头宽 64、谱范数 4 和 5：界是 640，而 softmax 把 640 的间隙变成 $e^{640}$ 的权重比。
- QK-norm 归一化查询和键：$|s_{ij}| \le \sqrt{d_h}\,\|\mathbf{g}_q\|_\infty\|\mathbf{g}_k\|_\infty$，无论权重如何。

@!reference-model-logit-bound
:::

::: {.slide title="查询与键权重一起增长"}
[机制]{.kicker}

- 最小情形：一个查询权重 $a$、一个键权重 $b$、logit $s = ab$，以及 $G = \partial\ell/\partial s$。梯度流给出 $\dot a = -Gb$ 和 $\dot b = -Ga$。
- 两个平方都以速率 $-2Gab$ 改变，因此 $a^2 - b^2$ 被守恒。
- $\dot s = -G\,(a^2 + b^2)$，其中 $a^2 + b^2 \ge 2|s|$：logit 越大，同一个梯度把它移动得越快。
- 对矩阵，$\mathbf{W}_Q^\top\mathbf{W}_Q - \mathbf{W}_K^\top\mathbf{W}_K$ 在梯度流下被守恒。AdamW 打破这条定律，并保留反馈。

@!reference-model-conservation
:::

::: {.slide title="四种补救，以及它们失败时的回退"}
[补救]{.kicker}

当某个块的平均注意力熵低于 0.1 奈特时，一次运行已经*坍塌*：它的头注意单个键。

| 补救 | 它改变什么 | 极限 |
|---|---|---|
| QK-norm | 归一化查询和键；logit 按构造有界 | 架构的一部分 |
| QK-clip | 一步之后，若一个头的最大 logit $S > \tau$，把它的 $\mathbf{W}_Q$ 和 $\mathbf{W}_K$ 按 $\sqrt{\tau/S}$ 缩放 | 看到一个样本；在 QK-norm 下无效 |
| 软上限 | softmax 之前 $s \mapsto c\tanh(s/c)$ | 原始 logit 增长；没有梯度把它拉回来 |
| z 损失 | 惩罚输出 softmax 的 $(\ln Z)^2$ | 输出 logit，不是注意力 |
| 回退 | 回到更早的状态并跳过批量 | 失败之后 |
:::

::: {.slide title="没有 logit 界时，坍塌在 4e-3 附近开始"}
[网格]{.kicker}

小型预设，完整调度：六个速率、两个随机种子、六个实验臂。虚线：一个没有块的二元语法模型的损失（左），以及 $\tau = 30$（中）。

@!reference-model-stable-lr-plot

::: {.d2l-note .warn}
从 $8 \times 10^{-3}$ 起，基线结束时高出其 QK-norm 配对 1 到 3 奈特，熵为零，无论有没有梯度裁剪。四倍长的预热多撑网格的一步，并从 $1.6 \times 10^{-2}$ 起失败。
:::
:::

::: {.slide title="敏感度：有 QK-norm 为 0.12，没有为 1.14"}
[网格的数字]{.kicker}

学习率敏感度：网格上最终损失减去该实验臂最佳损失的均值。

@!reference-model-stable-lr-arms

::: {.d2l-note .warn}
梯度裁剪（1.10）并不加宽范围，四倍长的预热（0.90）把它加宽网格的一步。二者都不给 logit 设界。QK-norm 在每一个测试速率上都领先；参考模型省略它，只是为了让不稳定性可以被研究。
:::
:::

::: {.slide title="坍塌在损失里只显示为缓慢学习"}
[监视器]{.kicker}

::: {.cols .vc}
::: {.col}
- 十二次基线运行里有七次坍塌。全部以有限损失结束，其中四次高于二元语法模型（6.47）。没有一次运行产生 NaN。
- 损失从第 51 步起高出 QK-norm 配对 0.1 奈特，但同一个警报在从不坍塌的速率上也响。
- 熵在 100 步内落到大约 0.2 奈特，并在第 360 步跌到 0.1 以下；最大 logit 是配对的十倍以上。这两列是特异的，尽管有一个实验臂丢掉了它的熵并保住了它的损失。
:::

::: {.col .fig}
@!reference-model-who-moves-first-at-t1[out=2]
:::
:::
:::

::: {.slide title="最大 logit 随模型大小增长"}
[大小迁移]{.kicker}

::: {.cols .vc}
::: {.col}
- 四种形状，嵌入以外 1,260 万到 1.133 亿个参数；300 步、四个速率、两个随机种子。
- 线拟合到三个更小的形状；对最大形状的预言在它运行之前就存下来了。
- 斜率靠近 1。留出的 logit（空心标记）落在全部四个 95% 区间之内，这些区间很宽。
- 在小模型上调好的速率，在大模型上余量更少。
:::

::: {.col .fig}
@!reference-model-the-largest-logit-and-model-size-2[out=2]
:::
:::
:::

::: {.slide title="十倍速率：logit 十倍，损失领先"}
[参考规模]{.kicker}

::: {.cols .vc}
::: {.col}
- 用参考配方、以 $6 \times 10^{-3}$ 训练 500 步：没有失败。
- 最大 logit 从 43 增长到大约 400。第 500 步的损失是 3.97，领先于基线的 4.18。
- $\tau = 50$ 的 QK-clip 把 logit 保持在 50 到 70 之间，损失相同。
- 500 步不是一次运行。坍塌的证据是网格。
:::

::: {.col .fig}
@!reference-model-ten-x
:::
:::
:::

::: {.slide title="一个坏批量：Adam 的步忽略它的大小"}
[坏批量]{.kicker}

::: {.cols .vc}
::: {.col}
- 在一个远高于其历史的梯度之后，Adam 把每一个坐标移动 $(1-\beta_1)/\sqrt{1-\beta_2}$ 个学习率：$\beta_2 = 0.95$ 时 0.45，0.999 时 3.2。一次普通步是 0.23。
- 从一份已保存状态出发的配对重放，有和没有坏批量，给出超额损失。重放地板：0.0025 奈特。
- 随机词元在峰值花费 0.6 奈特（$\beta_2 = 0.95$）和 2 奈特（0.999），并且 100 步之后没有愈合。
:::

::: {.col .fig .big}
@!reference-model-spike
:::
:::
:::

::: {.slide title="坏批量，测得：个数、β2 与裁剪" layout="tall-output"}
[坏批量，测得]{.kicker}

每一对读作“无裁剪 / 在 1.0 处裁剪”。

@!reference-model-spike-table

::: {.d2l-note}
重复的 n 元语法，携带它们的序列越多就越贵；64 条里的一条无法被检测。裁剪在每一个真实情形里切开求和超额。它对峰值的切开，在 $\beta_2 = 0.999$ 上匹配梯度被缩小的因子，在 0.95 上达不到它。
:::
:::

::: {.slide title="先干净数据，再靠重放诊断"}
[坏批量，实践中]{.kicker}

OLMo 2 丢掉含有 1 到 13 个词元的 n 元语法连续重复 32 次或更多的文档。在小型预设的训练窗口上，这条规则在 16,000 个窗口里找到一个，因此一个 64 个窗口的批量大约每 250 个批量持有一个被标出的窗口：

@!reference-model-olmo-2-s-repeated-n-gram-rule

当一个损失偏离时，从一份已保存状态重放，一次如它本来那样，一次把可疑批量换掉：

| 原因 | 重放中的特征 | 测得 |
|---|---|---|
| 坏数据 | 当另一个批量取代它时偏离走了 | 64 条里 8 条 n 元语法序列：峰值为地板的 4 到 13 倍 |
| 不稳定状态 | 偏离带着普通批量回来 | 网格基线从 $4 \times 10^{-3}$ 起：没有坏批量的坍塌 |
| 数值 | 相同批量的两次重放不同 | 这块 GPU 上至多 0.0025 奈特 |
:::

::: {.slide title="每一列读出什么，健康时与失败时"}
[日志，读过]{.kicker}

| 列 | 健康运行 | 失败及其原因 |
|---|---|---|
| 第一步的损失 | $\ln V + d\sigma^2/2 = 10.55$ | 偏离超过 0.1：初始化或损失 |
| 裁剪前的梯度范数 | 预热之后平坦，至多其近期中位数的 3 倍 | 一步达到中位数的若干倍到 30 倍：一个坏批量 |
| 更新 RMS，以学习率计 | 略低于 0.229 | 那的一半：$\epsilon$ 与 $\sqrt{\hat v}$ 一样大 |
| 最大注意力 logit | 几十，不增长 | 几百及以上：这一速率上没有 logit 界 |
| 最小注意力熵 | 在预设速率上 1.5 奈特或更多 | 低于 0.1 奈特：坍塌的注意力 |
| 验证损失 | 衰减再加最后 0.1 奈特 | 落后其配对 1 到 3 奈特，全程有限：坍塌 |
| MFU | 对一个模型在一台机器上平坦 | 没有其他列共享的凹陷：机器 |
:::

::: {.slide title="检查：对一份日志的三种读法"}
[检查]{.kicker}

1. 一个新模型，$V = 50{,}000$、$d = 1{,}024$、$\sigma = 0.02$，报告第一个损失 11.9。它健康吗？
2. 在平稳阶段，一个矩阵显示更新 RMS 为 0.11 个学习率。你检查什么？
3. 损失平滑下降，而第 7 块读出注意力熵 0.05 奈特。发生了什么？

::: {.d2l-note .fragment .fade-up}
**答案。** (1) 不健康：$\ln V + d\sigma^2/2 = 10.82 + 0.20 = 11.02$，而 11.9 偏离 0.9 奈特。(2) 噪声值 0.229 的一半：对照 $\epsilon$ 读 $\sqrt{\hat v}$。(3) 第 7 块的注意力已经坍塌，损失只把它显示为更慢的学习：降低速率，或用 QK-norm 或 QK-clip 给 logit 设界。
:::
:::

::: {.slide title="小结：列、预言、失败"}
[要点]{.kicker}

| 问题 | 答案 |
|---|---|
| 模型的代价 | $N = 138{,}440{,}448$；$F = 6N_{\textrm{mm}} + 12LHd_hT$，1.51 GFLOP；MFU 0.55 |
| 噪声的尺子 | 种子散布 0.012 奈特；已分辨意味着区间不含零 |
| 一份健康的日志 | 损失从 10.55 起；更新靠近 0.229 个学习率；logit 大约 30；没有事件 |
| 高速率上的失败 | logit 增长和熵坍塌；在损失里只是一次学得很慢的运行，并且没有 NaN |
| 注意力的补救 | QK-norm 或 QK-clip；梯度裁剪和更长的预热不给 logit 设界 |
| 一个坏批量 | $\beta_2 = 0.95$、裁剪、n 元语法过滤器；用重放来诊断 |
:::
