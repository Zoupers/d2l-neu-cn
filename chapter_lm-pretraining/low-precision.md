# 低精度训练（Low-Precision Training）
:label:`sec_lm_low_precision`

:numref:`sec_lm_reference_model` 的每一次运行都在十六位下计算矩阵乘积，我们对此没有多想。配方是 :numref:`sec_numerics` 的那一套：权重（weight）保存在 fp32，乘积在 bf16 下运行，其中一个操作数（operand）占用一半的字节，张量核心（tensor core）以两倍的速率做乘法（:numref:`sec_memory_precision`）。

自然会问，一个数的宽度能否再减半，而硬件暗示它可以。训练参考模型的那些 GPU 也会乘八位浮点数，简称 fp8，它们的数据表为它们列出了 bf16 速率的两倍（:numref:`tab_gpu_specs`）。它们之后的一代会乘四位数。这一切都是新近的。两种 fp8 格式在 2022 年提出 :cite:`Micikevicius.Stosic.Burgess.ea.2022`，关于在八位和四位下预训练（pretraining）的大模型的报告随后在 2024 年和 2025 年出现 :cite:`Liu.Feng.Xue.ea.2024,Abecassis.Agrusa.Ahn.ea.2025`。

在我们与那两倍之间站着两个问题。一个八位数有 256 个码，一个四位数有 16 个。Transformer 的激活（activation）、权重和梯度（gradient）能否用这么少的值写下来，而不伤害损失（loss）？若能，在一步训练（training）的末尾，矩阵乘积只是若干项之一时，那一倍里有多少真正到达？

每一个答案都建立在我们先前见过的一个想法上。第一个是损失缩放（loss scaling）（:numref:`subsec_loss_scaling`），它把小梯度乘以一个常数，使它们落在 fp16 有值的地方。一个只有十六个值的格式，对它所容纳的每一个张量（tensor）都需要这样一个常数。我们把它称为该张量的*缩放因子*（scale），而格式有多好，取决于它的缩放因子有多好：一个很大的条目可以把缩放因子拉得那么远，使得小条目落在零与格式的第一个值之间。第二个是阿姆达尔定律（Amdahl's law）背后的观察（:numref:`sec_multi_gpu`）：更快的矩阵乘积只缩短这一步里属于矩阵乘积的那一部分。

我们从舍入单个张量开始。我们以训练一个模型结束：在十六位下、在八位下，以及在四位下——后者我们必须模拟，因为我们的 GPU 没有它们——并给它计时。格式与数据表不会同样好地走出这一节。

```{.python .input #low-precision-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

在给各部分命名之前，让我们先看问题。下一个单元格取参考模型（:numref:`sec_lm_reference_model`）中间块的前馈层（feed-forward layer）的输入，对应四条各 1,024 个词元（token）的验证序列。它把这个张量舍入到一种称为 E4M3 的八位格式，以及一种称为 E2M1 的四位格式，各自先用整个张量一个缩放因子，再用每小块值各自一个缩放因子。做舍入的两个函数在本节稍后写出。对每一种情形，单元格打印回来变成零的非零条目所占的份额，以及*归一化均方误差*（normalized mean squared error, NMSE），即舍入的平方误差除以张量的平方大小。

```{.python .input #low-precision-opening}
%%tab pytorch
model = d2l.load_reference_models([6000])[6000]  # the reference run's end
X = d2l.mlp_input(model, block=len(model.blks) // 2, n_seqs=4, T=1024)

def dequant(q_scale):  # fp8 values times their scales, back in fp32
    q, scale = q_scale
    return q.float() * scale

casts = [('E4M3', 'one per tensor', dequant(d2l.fp8_quant(X))),
         ('E4M3', 'per 1x128 tile',
          dequant(d2l.fp8_quant(X, granularity='block1x128'))),
         ('E2M1', 'one per tensor',
          d2l.fake_quant_fp4(X.flatten(), X.numel(), scale='fp32')),
         ('E2M1', 'per 16 (NVFP4)', d2l.fake_quant_fp4(X))]
print(f'{"format":>6} {"scale":>15} {"zeroed":>7} {"NMSE":>7}')
for fmt, scale, Q in casts:
    Q = Q.reshape(X.shape)
    zeroed = ((Q == 0) & (X != 0)).float().mean()
    nmse = ((Q - X) ** 2).sum() / (X ** 2).sum()
    print(f'{fmt:>6} {scale:>15} {zeroed:>7.1%} {nmse:>7.4f}')
```

四位的那些行显示出问题。用整个张量一个缩放因子时，E2M1 把一半以上的条目变成零返回，其 NMSE 为 0.14，即七分之一。用每 16 个值一块一个缩放因子时，不到十分之一的条目丢失，误差低于 1%。这两行之间格式本身没有改变，改变的只是它那几个值被放到了哪里。八位的那些行看起来不同。E4M3 在两种缩放因子下几乎什么都不丢（份额舍入到 0.0%），其误差低于千分之一。八位在这个张量上有富余的范围，四位则没有。

## 操作数与格式（Operands and Formats）

### 每个线性层三次 GEMM（Three GEMMs per Linear Layer）

Transformer 的大部分算术由它的线性层完成，而一个线性层在每一步训练里做三次矩阵乘积。计算这种乘积的库把它称为 *GEMM*，即通用矩阵乘（general matrix multiply），我们采用这个名字。对一个每个词元一行的输入 $\mathbf{X}$ 和一个权重矩阵 $\mathbf{W}$，前向传播（forward pass）计算 $\mathbf{Y} = \mathbf{X}\mathbf{W}^\top$。反向传播（backward pass）接收损失关于 $\mathbf{Y}$ 的梯度，我们像代码那样把它写成 $\textrm{d}\mathbf{Y}$，并再计算两次乘积，

$$
\textrm{d}\mathbf{X} = \textrm{d}\mathbf{Y}\,\mathbf{W}
\qquad\textrm{and}\qquad
\textrm{d}\mathbf{W} = \textrm{d}\mathbf{Y}^\top\mathbf{X}.
$$

第一次把梯度交给下面一层，第二次是权重的梯度。于是有三次 GEMM，以及三个操作数，$\mathbf{X}$、$\mathbf{W}$ 和 $\textrm{d}\mathbf{Y}$，每一个都进入其中两次乘积。低精度训练（low-precision training）在计算乘积之前，把这三个操作数舍入到窄格式。这样一次舍入称为一次*转换*（cast）。乘积本身以十六位回来，这一步里的其余一切保持原样。

每个操作数应当得到哪种格式？有两种八位布局（:numref:`sec_hardware`）。*E4M3* 有四位指数和三位尾数（mantissa）。它在大约 18 个二的幂上每个二的幂提供八个值，其最大值是 448。*E5M2* 有五位指数和两位尾数，因此在大约 32 个二的幂上每个二的幂提供四个值，最大到 57,344。前者是精确格式，后者是宽范围格式。引入它们的提案 :cite:`Micikevicius.Stosic.Burgess.ea.2022` 把 E4M3 给 $\mathbf{X}$ 和 $\mathbf{W}$，把 E5M2 给 $\textrm{d}\mathbf{Y}$，理由是梯度的条目跨越的数量级比激活的条目多得多。把两者对调是一个容易犯的错误，练习 :exref:`ex_lm_low_precision-formats` 问它付出什么代价。并非每一套配方都遵循这一指派，一旦我们说清缩放因子如何选取，就会回到它。

操作数并不是一步训练里仅有的张量。:numref:`tab_lm_lowp_where` 列出被转换的那些和没有被转换的那些。

:fp8 训练中各张量的格式。
:label:`tab_lm_lowp_where`

| 张量 | 格式 | 理由 |
|---|---|---|
| 块内线性层的 $\mathbf{X}$ 和 $\mathbf{W}$ | E4M3 | 精度：每个二的幂八个值 |
| 同一批层的 $\textrm{d}\mathbf{Y}$ | E5M2，或在下一小节更细的缩放因子下用 E4M3 | 范围：梯度的条目相差若干数量级 |
| 三次乘积 $\mathbf{Y}$、$\textrm{d}\mathbf{X}$、$\textrm{d}\mathbf{W}$ | bf16 | 只有操作数是窄的 |
| 嵌入（embedding）、输出头、归一化、注意力得分（attention score）及其 softmax | bf16 或 fp32 | 没有与权重矩阵的乘积，或被发现对舍入敏感 |
| 损失 | fp32 | 与混合精度（mixed precision）相同 |
| 主权重（master weight）以及 AdamW 的两个矩 | fp32 | 每一项都累加远小于窄格式一步的增量 |

最后两行是 :numref:`sec_memory_precision` 的混合精度配方，每个参数 16 字节，低精度训练在那里什么都不改。第四行容纳已发表配方留下不动的那些算子 :cite:`Liu.Feng.Xue.ea.2024,Abecassis.Agrusa.Ahn.ea.2025`，其中大多数有一个能装进一个从句的理由。嵌入是一次查找，归一化和 softmax 是求和与逐元素运算：它们都不含窄格式能加速的乘积。输出头是一次乘积，而且是一次很大的乘积，但它的结果直接进入损失。对于注意力得分，报告用经验代替论证：这一行的算子被发现对舍入敏感，其中若干花费如此之少，转换它们也得不到什么。

这里应当先澄清一种混淆。一个以八位*存储*的检查点（checkpoint）是一份压缩文件，一个在八位下计算前向传播的模型是一种推理（inference）技术。两者都不是 fp8 训练，后者是每一步的三次 GEMM 都在八位操作数上运行，而优化器（optimizer）继续更新 fp32 权重。

### 转换到 fp8（Casting to fp8）

一次转换需要一个缩放因子，因为格式的值坐在固定的位置上，而数据并不如此。设 $Q$ 为格式的最大值，E4M3 为 448。转换找出张量中的最大幅度，代码称之为 `amax`，把缩放因子设为 $s = \textrm{amax}/Q$，并把 $x/s$ 舍入到格式的最近值。一个条目可能出两件事。若 $|x|/s$ 超过 $Q$，该条目在 $Q$ 处*饱和*（saturate）。当缩放因子由张量本身算出时这不会发生，但当缩放因子来自别处时可以发生。而若 $|x|/s$ 低于格式最小正值的一半，该条目*下溢*（underflow）到零。对 E4M3，这个阈值是 $2^{-10}$，因此一个条目只有在比其张量最大条目小大约 460,000 倍时才会丢失。这就是开篇的张量在八位下几乎什么都没丢的原因。

还剩两个选择。第一个是缩放因子的*粒度*（granularity）：整个张量一个、每行一个，或每块瓦片（tile）一个。DeepSeek-V3，一个其 fp8 训练被公开记录的大模型，把激活按 $1 \times 128$ 个值的瓦片缩放，把权重按 $128 \times 128$ 的块缩放 :cite:`Liu.Feng.Xue.ea.2024`。粒度也了结了我们上面留下的格式问题。每行或每瓦片一个缩放因子紧跟数据，从而提供 E4M3 所缺的范围。带有这种缩放因子的配方把 E4M3 给全部三个操作数，而把 E5M2 给梯度，出现在一个缩放因子必须服务整个张量的地方。

第二个选择是何时测量最大幅度。*当前缩放*（current scaling）在正在被转换的张量上测量它，这要在舍入它的那一遍之前再扫一遍张量。*延迟缩放*（delayed scaling）使用最近若干步最大值中的最大者，在我们的代码里是 16 步。这省掉额外的一遍，代价是张量在此期间可能已经变大。函数 `fp8_quant` 实现这两种选择。它的辅助函数 `d2l._fp8_tiles` 把张量重排成每块瓦片一行，而返回前一行的转换 `.to(dtype)` 舍入到最近值。

```{.python .input #low-precision-fp8-quant}
%%tab pytorch
#@save
def fp8_quant(x, fmt='e4m3', granularity='tensor', scale_mode='current',
              state=None):
    """Cast x to fp8: (q, scale) with q.float() * scale ≈ x. One scale per
    tensor, row, 1x128 tile or 128x128 block; current scaling takes the
    amax of x, delayed scaling the largest of the last 16 amaxes kept in
    state (a dict the call updates)."""
    dtype = {'e4m3': torch.float8_e4m3fn, 'e5m2': torch.float8_e5m2}[fmt]
    fmax = torch.finfo(dtype).max  # 448 (E4M3) or 57,344 (E5M2)
    tiles, untile = d2l._fp8_tiles(x.detach().float(), granularity)
    amax = tiles.abs().amax(-1, keepdim=True)  # one per tile
    if scale_mode == 'delayed':  # state: the caller's dict, kept per operand
        if state is None:
            raise ValueError('delayed scaling needs a state dict')
        history = state.get('amax', amax.expand(16, *amax.shape))
        state['amax'] = torch.cat([history[1:], amax[None]])
        amax = history.amax(0)  # from the earlier calls only
    scale = amax.clamp(min=1e-12) / fmax
    q = (tiles / scale).clamp(-fmax, fmax).to(dtype)  # saturate, round
    return untile(q), untile(scale)
```

## 缩放粒度与块缩放误差（Scaling Granularity and the Block-Scaling Error）

每块一个缩放因子能得到多少，一块必须小到什么程度？对四位格式，这个问题可以在纸上回答，因为它的网格小到可以写下来。这个答案也解释了开篇表格的两半。

### 误差对块大小（Error against Block Size）

E2M1 有一位符号、两位指数和一位尾数。它的非负值是

$$0,\ 0.5,\ 1,\ 1.5,\ 2,\ 3,\ 4,\ 6.$$

没有 5，也没有 2.5；这份清单是完整的。最大值是 $Q = 6$，相邻值之间的间距 $\Delta$ 到 2 为止是 0.5，到 4 为止是 1，然后是 2。一块值得到缩放因子 $s = \max_i |x_i| / Q$，块中的一个条目 $x$ 落在网格上的 $z = |x|/s$。舍入到最近的网格值，误差至多是 $z$ 处间距的一半。若我们把误差当作在该范围内均匀分布，只要数据散布在许多网格值上这就是合理的，它的均方就是宽度为 $s\Delta(z)$ 的均匀分布的均方：

$$\mathbb{E}\bigl[(\hat{x} - x)^2\bigr] \approx \frac{s^2\,\Delta(z)^2}{12}.$$
:eqlabel:`eq_lm_lowp_uniform`

用话说，一个条目的误差由该条目所落之处网格的间距设定，再乘以它那一块的缩放因子。网格有两部分，它们的行为不同。

从 $z = 1$ 向上，网格就是一个有 $m$ 位尾数的浮点数的网格，这里 $m = 1$：在一个二的幂 $2^e$ 与下一个之间，间距是 $\Delta = 2^{-m}\,2^e$。对落在该范围内的一个条目，比值 $\Delta/z$ 介于 $2^{-m}/2$（刚好低于下一个二的幂）与 $2^{-m}$（在 $2^e$ 本身）之间。现在 $x = sz$，因此由 :eqref:`eq_lm_lowp_uniform`，误差是 $x^2$ 的 $\Delta^2/(12 z^2)$ 倍，介于 $2^{-2m}/48$ 与 $2^{-2m}/12$ 之间。缩放因子已经消去。每一个条目都大约错了自身的同一分数，无论缩放因子把它放到哪里，我们把这称为*相对区制*（relative regime）。对 E2M1，$x^2$ 的这一分数从 0.005 到 0.021。

在 $z = 1$ 以下，间距不再随条目缩小。它停在网格的最小间距 $\Delta_{\min} = 0.5$，无论条目多小，误差都是 $s^2\Delta_{\min}^2/12 = s^2/48$。这是*绝对区制*（absolute regime），也是缩放因子唯一进入的地方。一个远低于其缩放因子的条目，被收取一份不考虑其大小的误差，而四位上出错的大部分都出在这里。

公式可以立刻对照开篇来检查。E4M3 有 $m = 3$，因此它的相对区制预言 NMSE 介于 0.0003 与 0.0013 之间。表格显示 0.0007 和 0.0005。八位的那些行就是相对区制，此外什么都没有。

现在让块变大。$K$ 个高斯幅度中的最大者随 $K$ 缓慢上升：平均而言，对 $K = 16$ 大约是 2.1 个标准差，对 $K = 128$ 是 2.8，对 $K = 1{,}024$ 是 3.4。更大的最大值意味着更大的缩放因子，而更大的缩放因子把块的更多部分推进绝对区制，并在那里向它们收取更多。下一个单元格用 `fake_quant_fp4` 把 $2^{20}$ 个高斯值按 8 到 1,024 的块舍入，这是我们在下一节写出的模拟器，这里用精确的缩放因子。它把测得的 NMSE 与模型比较，模型对每一个条目按其位置的间距收取 :eqref:`eq_lm_lowp_uniform` 的误差。我们预期大约 1% 的误差，落在相对区制的范围内，并缓慢上升。

```{.python .input #low-precision-block-error}
%%tab pytorch
x = torch.randn(2 ** 20, generator=torch.Generator().manual_seed(0))
BLOCKS = [8, 16, 32, 64, 128, 256, 512, 1024]

def model_nmse(x, block):
    """The uniform-error model: each value's error spread over its cell."""
    xb = x.reshape(-1, block)
    s = xb.abs().amax(-1, keepdim=True) / 6  # the block's scale
    z = xb.abs() / s                          # in grid units, 0 to 6
    cell = torch.where(z < 2, 0.5, torch.where(z < 4, 1.0, 2.0))
    return float(((s * cell) ** 2 / 12).sum() / (xb ** 2).sum())

fp32_scales = lambda xb, b: d2l.fake_quant_fp4(xb, b, scale='fp32')
measured = [d2l.block_nmse(x, fp32_scales, b) for b in BLOCKS]
modelled = [model_nmse(x, b) for b in BLOCKS]
ratio = [m / e for m, e in zip(modelled, measured)]
assert 1 < ratio[-1] < ratio[0] < 1.65  # claim 2: the ratio falls toward 1
print(f'{"block":>5} {"measured":>9} {"model":>7} {"ratio":>6}')
for b, e, m, r in zip(BLOCKS, measured, modelled, ratio):
    print(f'{b:>5} {e:>9.4f} {m:>7.4f} {r:>6.2f}')
d2l.plot(BLOCKS, [measured, modelled], 'block size', 'NMSE',
         legend=['measured', 'model'], xscale='log', fmts=('-o', '--s'),
         figsize=(4.5, 3))
```

误差从块大小 8 的 0.7% 增长到块大小 1,024 的 1.3%。块增大 128 倍时它甚至没有翻倍，因此高斯数据对块大小是宽容的。模型过于悲观，对最小的块偏高 58%，对最大的块偏高 5%。对小块，一个条目对此负责。块的最大条目被精确存储，因为缩放因子被选来把它放到 6 上，而模型却向它收取最宽的间距 $s^2/3$，那是绝对区制里一个条目收费的十六倍。8 个里有一个条目，对平均值就有差别。1,024 个里有一个则没有，而大块剩下的那几个百分点来自网格的顶端，在 4 与 6 之间。那里高斯密度下降得如此陡峭，条目并不像模型假定的那样在两个网格值之间均匀散布。

### 单个离群值（A Single Outlier）

高斯块是友好的情形。毁掉开篇四位转换的，是一个最大条目远在其余条目主体之外的张量。Transformer 以这类条目著称：在大语言模型里，少数激活超过典型激活若干数量级 :cite:`Sun.Chen.Kolter.ea.2024`。这个问题的最小实例，是带有一个离群值（outlier）的一块。设一块的条目标准差为 $\sigma$，除了一个大小为 $\rho\sigma$ 的条目。离群值设定缩放因子，$s = \rho\sigma/Q$。一旦 $\rho$ 为 8 或更大，几乎每一个其他条目都落在 $2s$ 以下，那里间距是 $s\Delta_{\min}$，由 :eqref:`eq_lm_lowp_uniform`，它们每一个的均方误差是 $s^2\Delta_{\min}^2/12$。除以它们的方差 $\sigma^2$，这是

$$
\textrm{NMSE} \approx \frac{\rho^2\,\Delta_{\min}^2}{12\,Q^2} = \frac{\rho^2}{1728}.
$$
:eqlabel:`eq_lm_lowp_outlier`

旁观者的误差随离群值的平方增长：$\rho = 8$ 时为 0.037，$\rho = 16$ 时是它的四倍。第二个效应也可以预言。当一个条目落在第一个网格步长的一半以下，即 $s/4 = \rho\sigma/24$ 时，它被舍入到零。在 $\rho = 24$ 时这个阈值是一个标准差，而大约三分之二的全部高斯值落在零的一个标准差之内。单元格构建 10,000 块各 16 个值、每块一个离群值。它报告其余 15 个条目的 NMSE，旁边是 :eqref:`eq_lm_lowp_outlier`，以及它们之中被舍入到零的份额。

```{.python .input #low-precision-outlier}
%%tab pytorch
B, N_BLOCKS = 16, 10_000
gen = torch.Generator().manual_seed(1)

def outlier_blocks(rho):  # blocks of 16 with one rho-sigma outlier each
    xb = torch.randn(N_BLOCKS, B, generator=gen)
    xb[:, 0] = rho
    q = d2l.fake_quant_fp4(xb, B, scale='fp32')
    rest, q = xb[:, 1:], q[:, 1:]  # the values the outlier's scale crushes
    return float(((q - rest) ** 2).sum() / (rest ** 2).sum()), float(
        (q == 0).float().mean())

print(f'{"ρ":>3} {"model":>7} {"measured":>9} {"zeroed":>7}')
for rho in (8, 16, 24, 32):
    nmse, zeroed = outlier_blocks(rho)
    formula = rho ** 2 / 1728  # rho^2 Delta_s^2 / (12 Q^2)
    if rho <= 16:
        assert abs(nmse / formula - 1) < 0.1  # claim 3
    print(f'{rho:>3} {formula:>7.4f} {nmse:>9.4f} {zeroed:>7.0%}')
```

公式与测量直到 $\rho = 24$ 都相符到 2% 以内。26%、49%、68% 和 82% 的归零份额，是一个标准正态变量落在零的 $\rho/24$ 之内的概率。在 $\rho = 32$ 时公式高出 8%，因为一个已经被舍入到零的条目错的是它自己的大小，不会更多，而这是均匀模型所不知道的。在 $\rho = 24$ 处误差没有发生什么特别的事。典型条目在那里开始消失，误差越过它继续增长，朝向 1。

我们现在可以读开篇的四位行。一个缩放因子下 0.143 的 NMSE，正是 :eqref:`eq_lm_lowp_outlier` 对 $\rho \approx 16$ 给出的：透过单个缩放因子来看，那个激活张量表现得像一块带有十六个标准差离群值的块。在 16 的块里，它的 NMSE 是 0.0087，并不比上表中 16 的高斯块更差。很少有块含有一个大条目，而在含有的地方，它伤害它的十五个邻居，不伤害别人。块缩放因子并不去掉离群值造成的损害。它把损害关起来。

## 四位格式（Four-Bit Formats）

### MXFP4 与 NVFP4 的模拟器（A Simulator for MXFP4 and NVFP4）

有两种四位格式在用。两者都存储带有每块一个缩放因子的 E2M1 值（:numref:`sec_hardware`），它们在块的大小和缩放因子的格式上不同。*MXFP4*，来自开放计算项目的微缩放格式 :cite:`Rouhani.Zhao.More.ea.2023`，使用 32 的块，以及一个是二的幂、以八位存储的缩放因子。缩放因子在 32 个值之间共享，这合起来是每个值 4.25 位。*NVFP4* 使用 16 的块和一个 E4M3 的缩放因子，上面再加一个整个张量的 fp32 缩放因子，把块缩放因子带进 E4M3 的范围。这合起来是每个值 4.5 位。

缩放因子的格式比人们可能预期的更要紧。二的幂是最便宜的缩放因子，因为它只移动指数，但它是粗糙的。通常的规则，也是我们的模拟器所遵循的，把它设为 $2^{\lfloor\log_2 \textrm{amax}\rfloor - 2}$。公式可以忘掉。它的后果不该忘掉：一块的最大条目落在一个止于 6 的网格上 4 与 8 之间的任何地方，因此在某些块里，恰恰是最大条目被裁剪。一个 E4M3 缩放因子有三位尾数，偏离意图中的缩放因子至多十六分之一。我们在下面测量这一差别付出什么。

我们的 GPU 两种格式都不乘。任何机器都能做的是*伪量化*（fake quantization）：把一个张量舍入到格式的网格上，并把结果以宽类型写回。函数 `fake_quant_fp4` 做这件事。它回答关于数值的问题，例如一次转换的误差及其对损失的影响。它关于速度或内存什么都不说，而一个经由它训练的模型，在任何一份预算会注意到的意义上，都不是在四位下训练的。除了舍入到最近，该函数还提供*随机舍入*（stochastic rounding），它以等于该值在网格上两个邻居之间位置的概率向上舍入，使得结果在平均上正确。为什么有人会想要舍入规则里的噪声，再过两小节就会清楚。

```{.python .input #low-precision-fake-quant}
%%tab pytorch
#@save
E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)  # the non-negative values

#@save
def fake_quant_fp4(x, block=16, scale='e4m3', rounding='rtn', dim=-1,
                   tensor_scale=True, generator=None):
    """x rounded to E2M1 times one scale per `block` values along dim.
    Scales: 'fp32'; 'e4m3' (NVFP4, under an fp32 tensor scale); 'pow2'
    (MXFP4's E8M0). Rounding: to nearest, ties to even ('rtn'), or
    stochastic ('sr')."""
    xt = x.float().movedim(dim, -1)
    xb = xt.reshape(-1, block)
    amax = xb.abs().amax(-1, keepdim=True)
    s = amax / 6  # the block's largest value lands on 6
    if scale == 'e4m3':  # block scales in E4M3, times one fp32 scale
        t = s.amax() / 448 if tensor_scale else s.new_ones(())
        t = torch.where(t > 0, t, 1.0)
        s = (s / t).to(torch.float8_e4m3fn).float() * t
    elif scale == 'pow2':  # 2^(floor(log2 amax) - 2): the top may clip
        s = torch.exp2(torch.floor(torch.log2(amax)) - 2)
    z = torch.where(s > 0, xb.abs() / s, 0.0).clamp(max=6)  # grid units
    grid = torch.tensor(E2M1, device=x.device)
    i = (torch.bucketize(z, grid, right=True) - 1).clamp(max=6)
    lo, hi = grid[i], grid[i + 1]  # the grid values around z
    frac = (z - lo) / (hi - lo)
    if rounding == 'sr':  # up with probability frac: unbiased
        up = frac > torch.rand(z.shape, generator=generator, device=z.device)
    else:  # to nearest; a tie goes to the even code (even index), as in E2M1
        up = (frac > 0.5) | ((frac == 0.5) & (i % 2 == 1))
    q = torch.where(up, hi, lo) * torch.sign(xb) * s
    return q.reshape(xt.shape).movedim(-1, dim).to(x.dtype)

#@save
def block_nmse(x, quantizer, block):
    """||Q(x) - x||^2 / ||x||^2 with Q = quantizer(blocks, block)."""
    xb = x.float().reshape(-1, block)
    return float(((quantizer(xb, block) - xb) ** 2).sum() / (xb ** 2).sum())
```

后面的章节会复用这个模拟器，因此它应当被测试。已经落在网格上的值必须原样回来，舍入到最近施加两次必须等于舍入一次，而许多次随机舍入的均值必须返回输入。单元格检查这三项，然后在 16 的高斯块上比较三种缩放因子。

```{.python .input #low-precision-fp4-checks}
%%tab pytorch
gen = torch.Generator().manual_seed(2)
on_grid = torch.tensor(E2M1 + tuple(-v for v in E2M1)) / 4  # 16 values
exact = all(torch.equal(fake_quant_fp4(on_grid, 16, s), on_grid)
            for s in ('fp32', 'pow2'))
DRAWS = 10 ** 5
v = torch.tensor([0.3, 1.2, 2.5, 4.7])  # between grid values (scale 1)
blocks = torch.cat([v, torch.tensor([6.0]), torch.zeros(11)]).repeat(DRAWS, 1)
mean = fake_quant_fp4(blocks, 16, 'fp32', 'sr', generator=gen)[:, :4].mean(0)
bias = float(((mean - v) / v).abs().max())
x = torch.randn(2 ** 20, generator=gen)
q = fake_quant_fp4(x)
idempotent = torch.equal(fake_quant_fp4(q), q)
n_fp32, n_e4m3, n_pow2 = (  # NMSE per scale format, blocks of 16
    block_nmse(x, lambda xb, b, s=s: fake_quant_fp4(xb, b, s), 16)
    for s in ('fp32', 'e4m3', 'pow2'))
assert exact and idempotent and bias < 0.01  # claim 5
assert n_e4m3 / n_fp32 < 1.06 and 1.3 <= n_pow2 / n_e4m3 <= 2.5  # claim 4
print(f'on-grid: {"exact" if exact else "not exact"}')
print(f'stochastic rounding bias: {bias:.1%} ({DRAWS:,} draws)')
print(f'round-to-nearest idempotent: {idempotent}')
print(f'NMSE fp32 / E4M3 scale / power-of-two (block 16): '
      f'{n_fp32:.4f} / {n_e4m3:.4f} / {n_pow2:.4f}')
print(f'power-of-two vs E4M3: ×{n_pow2 / n_e4m3:.1f}')
```

检查通过，100,000 次随机舍入的均值偏离一个很小的百分之几。一个 E4M3 缩放因子相对精确缩放因子在误差上大约多付 2%，0.0091 对 0.0089，因此每块八位对缩放因子已经够用。二的幂缩放因子使误差大 1.5 倍。三者都是在 16 的块上测量的，因此这是缩放因子单独的效应，MXFP4 更大的块还要叠加上去。在他们自己的训练运行里，NVFP4 配方的作者发现 MXFP4 需要大约多三分之一的词元才能到达 NVFP4 的损失 :cite:`Abecassis.Agrusa.Ahn.ea.2025`。

### 阿达马旋转（Hadamard Rotation）

若离群值造成损害，为什么不在转换之前把它去掉？一次旋转可以。设 $\mathbf{H}$ 是一个正交矩阵，$\mathbf{H}\mathbf{H}^\top = \mathbf{I}$。当两个操作数都沿乘积所求和的那一维旋转时，矩阵乘积不变，因为 $(\mathbf{A}\mathbf{H})(\mathbf{B}\mathbf{H})^\top = \mathbf{A}\mathbf{B}^\top$。而一次把所有坐标同等混合的旋转，把一个大条目摊到它们全体上。大小为 $n$、条目全是 $\pm 1/\sqrt{n}$ 的*阿达马矩阵*（Hadamard matrix）就是这样一种旋转，并且除了因子 $1/\sqrt{n}$，施加它只需要加法和减法。它有一个弱点。一个碰巧与它的某一行对齐的输入，例如一个常向量，会被变成单个尖峰，与我们想要的相反。随机翻转它各列的符号使这种事故不太可能，结果称为*随机阿达马变换*（random Hadamard transform）。NVFP4 配方对权重梯度 GEMM 的两个操作数施加一个大小为 16 的这种变换，该 GEMM 的求和跑过词元 :cite:`Abecassis.Agrusa.Ahn.ea.2025`。

让我们在我们理解的情形上试这个想法：带有一个 16 个标准差离群值的 16 的块。单元格按原样量化这块，并在旋转之后再量化一次，之后再把旋转解开。它报告离群值、其余 15 个条目以及整块的 NMSE。我们应当预期什么？旋转把离群值变成十六个大小为 $4\sigma$ 的条目，旋转后的小条目再给它们加上标准差为 $\sigma$ 的噪声。没有任何条目再靠近零，因此不应当有任何东西被舍入到零。但每一个条目现在都坐在网格的上半部，那里 E2M1 的间距最宽。

```{.python .input #low-precision-hadamard}
%%tab pytorch
gen = torch.Generator().manual_seed(3)
H = d2l._hadamard(16, generator=gen)  # random column signs
orth_err = float((H @ H.T - torch.eye(16)).abs().max())
assert orth_err < 1e-6
xb = torch.randn(10_000, 16, generator=gen)
xb[:, 0] = 16  # one outlier of 16 standard deviations per block
q_plain = fake_quant_fp4(xb)
q_rot = fake_quant_fp4(xb @ H.T) @ H  # rotate, quantize, rotate back

def part_nmse(q, cols):  # the NMSE of the values in columns cols
    return float(((q - xb)[:, cols] ** 2).sum() / (xb[:, cols] ** 2).sum())

print(f'max |H Hᵀ − I| = {orth_err:.0e}')
print(f'{"NMSE of":>14} {"plain":>7} {"rotated":>8}')
for part, cols in (('the outlier', [0]), ('the other 15', slice(1, None)),
                   ('the block', slice(None))):
    print(f'{part:>14} {part_nmse(q_plain, cols):>7.4f} '
          f'{part_nmse(q_rot, cols):>8.4f}')
```

矩阵是正交的，而旋转使这块变差。它的 NMSE 上升大约三分之一，十五个小条目上的误差上升四分之一，而块缩放因子原本精确存储的离群值，现在自己也带着一份误差。每块一个缩放因子已经把离群值关在它的块里。在那一块内部，旋转把网格精细间距底部的十五个条目，换成网格粗糙间距顶部的十六个条目。按上面的算术，它应当去掉的是那些零，它们在上一张表里是这样一类块的小条目的一半。单元格没有打印那个份额。它也没有测量均匀摊在一块上的误差，是否比一再被置零的小条目对训练伤害更小。

因此一块并不能作为配方的证据，我们也不把它当作任何证据来提供。这项测试还漏掉配方所拥有的两件事：那里被旋转的梯度是随机舍入的，而训练中算数的是乘积 $\textrm{d}\mathbf{W}$ 的误差，两个操作数都对它有贡献，而不是一个操作数的误差。旋转的证据是其作者的消融（ablation）。在他们 120 亿参数的模型上，当变换从权重梯度 GEMM 去掉时，损失变差。在另外两次 GEMM 上，变换使一个 12 亿参数的模型退化，作者怀疑它加入了抵消去掉离群值的舍入误差，也就是我们这块所显示的效应。他们补充说，在更少词元上训练的更小模型，可能并不需要配方的每一部分 :cite:`Abecassis.Agrusa.Ahn.ea.2025`。我们的四位层包含旋转，因为配方包含它。

### 梯度的随机舍入（Stochastic Rounding for Gradients）

舍入到最近有一个盲点。我们在 :numref:`sec_numerics` 里把它当作 fp32 主权重的理由：一次小于半个网格步长的更新，每一次都让一个值留在原处。主权重在 fp32 里是安全的，但在四位训练里，盲点在更早一个阶段回来，在梯度里。对 $\textrm{d}\mathbf{Y}$ 的一份相对其块缩放因子很小的贡献，在乘积被计算之前就被舍入到零，并且在它再次出现的每一个后续步里再次被舍入到零。fp32 权重忠实地把交给它们的一切加起来，而这份贡献它们从未被交给。舍入到最近每一次都犯同样的错，而相等的误差会加起来。

随机舍入用噪声交换这份偏置。由于一个从某个网格值到下一个走了分数 $f$ 的值，以概率 $f$ 向上舍入，每一个被舍入的值在平均上是对的，不同步的误差在很大程度上互相抵消，而总和到达。单元格在网格上保持一个运行总和，并向它加上 10,000 份各 0.2 个网格步长的贡献，每次加法之后舍入，每种规则各做一次。因为总和在所有时刻都是一个网格值，这与把每一份贡献舍入并把结果无误差地相加是同一回事，也就是 fp32 权重对一个被舍入的梯度所做的。精确总和是 2,000 步。

```{.python .input #low-precision-sr-sum}
%%tab pytorch
N_UPDATES, DELTA = 10_000, 0.2  # updates, each 0.2 of a grid step
u = torch.rand(N_UPDATES, generator=torch.Generator().manual_seed(4))
w_rtn, w_sr, rtn, sr = 0.0, 0.0, [], []
for k in range(N_UPDATES):
    w_rtn = round(w_rtn + DELTA)  # to the nearest grid value
    w_sr = math.floor(w_sr + DELTA + float(u[k]))  # up with prob. 0.2
    rtn.append(w_rtn)
    sr.append(w_sr)
exact = [DELTA * (k + 1) for k in range(N_UPDATES)]
assert w_rtn == 0  # claim 5: round-to-nearest loses every update
print(f'sum of {N_UPDATES:,} updates of {DELTA} steps: RTN {w_rtn:.1f}, '
      f'SR {w_sr:.1f} (exact {exact[-1]:,.0f})')
d2l.plot(list(range(1, N_UPDATES + 1)), [exact, sr, rtn], 'updates',
         'sum (grid steps)', legend=['exact', 'stochastic', 'to nearest'],
         fmts=('k:', '-', '--'), figsize=(4.5, 3))
```

舍入到最近在一万份贡献之后结束在它开始的地方。随机舍入到达距 2,000 几步之内，在图上它的线与精确线无法区分。它加上的是噪声：练习 :exref:`ex_lm_low_precision-sr` 表明，大约 40 步的偏离在这里本不会引人注目。这就是配方对梯度做随机舍入、对前向传播里的一切做舍入到最近的原因。一个梯度在数千步上被求和，其中噪声会平均掉，而偏置不会。前向传播没有这样的求和，随机舍入平均上把它的平方误差加倍，配方的作者报告，当激活或权重以这种方式舍入时训练会发散 :cite:`Abecassis.Agrusa.Ahn.ea.2025`。

## 低精度线性层（Low-Precision Linear Layers）

### fp8 层（The fp8 Layer）

我们有了转换，我们需要使用它们的层。`Fp8Linear` 是一个 `nn.Linear`，它的三次 GEMM 在 fp8 操作数上运行。自动微分对我们的转换一无所知，因此该层在一个 `torch.autograd.Function` 里带来自己的反向传播，这是 :numref:`sec_custom_layer` 的工具。前向传播把 $\mathbf{X}$ 和 $\mathbf{W}$ 转换到 E4M3，把它们相乘，并保留被转换的操作数。反向传播把 $\textrm{d}\mathbf{Y}$ 转换到 E5M2，并计算两次梯度乘积。舍入本身被当作恒等，这就是该节的直通估计器（straight-through estimator）。

乘积可以用两种方式计算，这一区分贯穿本节其余部分。*模拟*（simulated）意味着 fp8 操作数被转换回 fp32 并在那里相乘。这在任何设备上给出 fp8 操作数的数值，并且从不给出加速。*原生*（native）意味着 `torch._scaled_mm` 把八位操作数及其缩放因子交给张量核心，在一块有这种核心的 GPU 上。方法 `stats` 对每个操作数报告自上次调用以来饱和条目和归零条目的份额。我们会在末尾需要它。

```{.python .input #low-precision-fp8-linear}
%%tab pytorch
#@save
class _Fp8Matmul(torch.autograd.Function):
    """Y = X W^T and its two backward GEMMs on fp8 operands."""
    @staticmethod
    def forward(ctx, X, W, lin, training):
        x = lin.quant(X, 'x', training)  # (q, scale), E4M3
        w = lin.quant(W, 'w', training)
        ctx.lin, ctx.dtypes = lin, (X.dtype, W.dtype)
        ctx.save_for_backward(*x, *w)
        return d2l._fp8_mm(x, w, lin.native, d2l._out_dtype(X), tb=True)

    @staticmethod
    def backward(ctx, dY):
        xq, xs, wq, ws = ctx.saved_tensors
        dy, native = ctx.lin.quant(dY, 'dy'), ctx.lin.native  # E5M2
        dX = d2l._fp8_mm(dy, (wq, ws), native, ctx.dtypes[0])  # dY W
        dW = d2l._fp8_mm(dy, (xq, xs), native, ctx.dtypes[1], ta=True)
        return dX, dW, None, None  # dW = dY^T X

#@save
class Fp8Linear(nn.Linear):
    """nn.Linear with fp8 GEMMs: X, W in E4M3, dY in E5M2, fp32
    accumulation; simulated, or native (torch._scaled_mm, Ada or newer).
    While self.track, .stats() reports each training step's casts."""
    def __init__(self, in_features, out_features, bias=False,
                 granularity='tensor', scale_mode='current', native=False):
        super().__init__(in_features, out_features, bias=bias)
        self.granularity, self.scale_mode = granularity, scale_mode
        self.native, self.track, self.records = native, False, []
        self.state = {'x': {}, 'w': {}, 'dy': {}}  # delayed: amax histories

    def quant(self, t, role, training=True):
        """A cast of operand role; outside training (no gradients, e.g. a
        validation pass) the amax history is read but not updated."""
        fmt = 'e5m2' if role == 'dy' else 'e4m3'
        gran = d2l._fp8_granularity(self.granularity, role)
        state = self.state[role] if training else dict(self.state[role])
        q, s = fp8_quant(t, fmt, gran, self.scale_mode, state)
        if self.track and training:
            self.records.append(d2l._fp8_record(t, q, s, fmt, gran, role))
        return q, s

    def forward(self, X):
        Y = _Fp8Matmul.apply(X.reshape(-1, X.shape[-1]), self.weight, self,
                             torch.is_grad_enabled())
        Y = Y.reshape(*X.shape[:-1], -1)
        return Y if self.bias is None else Y + self.bias

    def stats(self):  # the mean per operand since the last call
        table, self.records = d2l._fp8_stats_table(self.records), []
        return table
```

该层可以在不训练任何东西的情况下被检查，而这些检查是预言。在相对区制里，一次到 E4M3 的转换有大约 $2^{-6}/24$ 的 NMSE，这是上面导出范围的中间，也是开篇测到的值。前向乘积有两个被舍入的操作数。它们的误差独立，因此它们的平方相对误差相加，乘积的相对误差应当大约是 $\sqrt{2 \cdot 2^{-6}/24} = 0.036$。在两次梯度乘积里，一个操作数在 E5M2 中，有两位尾数，同样的论证给出 $\sqrt{(2^{-4} + 2^{-6})/24} = 0.057$。单元格把模拟层与 `F.linear` 及其在 fp32 下的梯度比较。

```{.python .input #low-precision-fp8-checks}
%%tab pytorch
torch.manual_seed(0)
lin = Fp8Linear(512, 256)  # simulated, on the CPU
Xc = torch.randn(1024, 512, requires_grad=True)
Y, Y_ref = lin(Xc), F.linear(Xc, lin.weight)
dY = torch.randn_like(Y)
dX, dW = torch.autograd.grad(Y, (Xc, lin.weight), dY)
dX_ref, dW_ref = torch.autograd.grad(Y_ref, (Xc, lin.weight), dY)
rel = lambda a, b: float((torch.dist(a, b) / b.norm()).detach())
analytic = math.sqrt(2 * 2 ** -6 / 24)  # two E4M3 casts
assert rel(Y, Y_ref) < 2 * analytic  # claim 6
assert rel(dX, dX_ref) < 0.1 and rel(dW, dW_ref) < 0.1
print(f'forward error: {rel(Y, Y_ref):.1e} (analytic {analytic:.1e})')
print(f'input / weight grad error: {rel(dX, dX_ref):.1e} / '
      f'{rel(dW, dW_ref):.1e}')
```

两项预言都成立到百分之几以内。还剩两项检查。在一块有 fp8 张量核心的 GPU 上，原生乘积应当与模拟乘积相符，直到其 bf16 输出的舍入。而一个延迟缩放因子应当以我们说过的方式失败。我们给转换喂十六个条目介于 $-1$ 与 1 之间的张量，这填满它的历史，然后喂一个条目在 $-6$ 与 6 之间均匀散布的张量。缩放因子仍然相信最大值是 1，因此每一个超过 1 的条目都应当饱和，即张量的六分之五。

```{.python .input #low-precision-fp8-native}
%%tab pytorch
dev = d2l.try_gpu()
if d2l.has_fp8_cores(dev):  # Ada or newer
    sim = Fp8Linear(512, 256).to(dev)
    nat = Fp8Linear(512, 256, native=True).to(dev)
    nat.load_state_dict(sim.state_dict())
    Xg = torch.randn(1024, 512, device=dev, dtype=torch.bfloat16)
    err = rel(nat(Xg).float(), sim(Xg).float())
    assert err < 5e-3  # claim 6: bf16 output rounding, no more
    print(f'native vs simulated ({d2l.device_name(dev)}): {err:.1e}')
else:
    print('native vs simulated: skipped (needs an Ada or newer GPU)')
state = {}  # delayed scaling: a history of 16 amaxes near 1, then a jump
for _ in range(16):
    fp8_quant(2 * torch.rand(4096) - 1, scale_mode='delayed', state=state)
q, _ = fp8_quant(12 * torch.rand(4096) - 6, scale_mode='delayed', state=state)
saturated = float((q.float().abs() == 448).float().mean())
print(f'delayed scaling after a 6× jump: {saturated:.0%} saturated at 448')
```

原生乘积与模拟相符到优于千分之一，因此我们所模拟的就是硬件所计算的。而六个条目里有五个被裁剪，没有错误也没有警告。这就是延迟缩放的危险：当一个张量长得比它的历史更快时，转换无声地裁剪它，而知道这一点的唯一办法是去数。

### 四位层（The Four-Bit Layer）

四位层 `Fp4Linear` 遵循 NVFP4 论文的训练配方 :cite:`Abecassis.Agrusa.Ahn.ea.2025`。在前向传播里，$\mathbf{X}$ 和 $\mathbf{W}$ 被舍入到最近，权重按 $16 \times 16$ 个条目的瓦片缩放。瓦片的理由是，前向乘积沿行读取 $\mathbf{W}$，而输入梯度乘积沿列读取它。若只在一个方向上用 16 的块，两者会看到两个不同的被舍入矩阵，反向传播就会对前向传播从未计算过的函数求导。在反向传播里，梯度被随机舍入，权重梯度乘积的两个操作数在每 16 个词元一组上被一个随机阿达马矩阵旋转。

```{.python .input #low-precision-fp4-linear}
%%tab pytorch
#@save
class _Fp4Matmul(torch.autograd.Function):
    """Y = X W^T with NVFP4 operands (the NVFP4 recipe): simulated, or
    on FP4 tensor cores where the GPU has them (d2l._fp4_mm)."""
    @staticmethod
    def forward(ctx, X, W, lin):
        ctx.lin = lin
        ctx.save_for_backward(X, W)
        Wq = d2l._fp4_weight(W, lin.block, lin.weight_block2d,
                             scale=lin.scale)
        Xq = fake_quant_fp4(X, lin.block, lin.scale)
        return d2l._fp4_mm(Xq, Wq.T, lin, d2l._out_dtype(X), raw=(X, W.T))

    @staticmethod
    def backward(ctx, dY):
        (X, W), lin = ctx.saved_tensors, ctx.lin
        q = lambda t, r, dim=-1: fake_quant_fp4(t, lin.block, lin.scale,
                                                rounding=r, dim=dim)
        sr = 'sr' if lin.sr_grads else 'rtn'  # stochastic for gradients
        Wq = d2l._fp4_weight(W, lin.block, lin.weight_block2d, dim=0,
                             scale=lin.scale)
        dX = d2l._fp4_mm(q(dY, sr), Wq, lin, X.dtype, raw=(dY, W))  # dY W
        if lin.H is not None:  # rotate each 16 tokens: dY^T X is unchanged
            X, dY = d2l._rotate_rows(X, lin.H), d2l._rotate_rows(dY, lin.H)
        dW = d2l._fp4_mm(q(dY, sr, 0).T, q(X, 'rtn', 0), lin, W.dtype,
                         raw=(dY.T, X), weight=False)  # not in W's tiles
        return dX, dW, None  # dW = dY^T X, blocks along the tokens

#@save
class Fp4Linear(nn.Linear):
    """nn.Linear with NVFP4 (or MXFP4: block=32, scale='pow2') training
    GEMMs; native=None: on FP4 tensor cores where the GPU has them."""
    def __init__(self, in_features, out_features, bias=False, block=16,
                 weight_block2d=True, hadamard=16, sr_grads=True,
                 scale='e4m3', native=None):
        super().__init__(in_features, out_features, bias=bias)
        self.block, self.weight_block2d = block, weight_block2d
        self.sr_grads, self.scale, self.native = sr_grads, scale, native
        H = (d2l._hadamard(hadamard, torch.Generator().manual_seed(0))
             if hadamard else None)  # a random Hadamard transform
        self.register_buffer('H', H, persistent=False)

    def forward(self, X):
        Y = _Fp4Matmul.apply(X.reshape(-1, X.shape[-1]), self.weight, self)
        Y = Y.reshape(*X.shape[:-1], -1)
        return Y if self.bias is None else Y + self.bias
```

`Fp4Linear` 也有一条原生路径。Blackwell 一代的 GPU 有乘 E2M1 操作数的张量核心，在这样一块 GPU 上，该层把同样的被舍入操作数作为带有其块缩放因子的四位码交给它们。下一个单元格向库询问这台机器走哪条路径。

```{.python .input #low-precision-fp8-and-nvfp4-linear-layers-1}
%%tab pytorch
print(d2l.fp4_backend(d2l.try_gpu()))
```

它是模拟路径，正如本章所跑过的每一块 GPU 上那样。因此本节里每一个四位数都是关于数值的陈述。原生路径曾在一块 CPU 上测试，硬件调用被一个替身替换，那里它交出的码和缩放因子精确再现模拟器的操作数。它没有在一块 Blackwell GPU 上跑过。那里应当发生什么可以事先陈述。三次乘积中的每一次都应当与模拟的那一次相符，相对差别低于 $4 \times 10^{-3}$，这是 bf16 舍入：模拟器把它的操作数舍入到 bf16，而硬件不这样做。而一次原生运行的最终损失，应当与同一随机种子（seed）的模拟运行相差小于我们下面计算的再多一个种子的区间半宽。在有人在一块 Blackwell GPU 上跑这两项测试之前，这是一项预言，我们不为四位引用任何速度。:numref:`tab_lm_lowp_hardware` 总结什么在哪里运行。

:本节的格式在哪里被原生相乘。本章的 GPU 属于 Ada 一代。
:label:`tab_lm_lowp_hardware`

| GPU 一代 | bf16 | fp8 | MXFP4 与 NVFP4 |
|---|---|---|---|
| Ampere（A100） | 原生 | 模拟 | 模拟 |
| Ada（RTX 40 系列）与 Hopper（H100） | 原生 | 原生 | 模拟 |
| Blackwell（B200，RTX 50 系列） | 原生 | 原生 | 原生；路径已写出，尚未运行 |

## 代价模型与训练运行（The Cost Model and the Training Runs）

### GEMM 交叉点与阿姆达尔上界（The GEMM Crossover and Amdahl's Bound）

我们转向第二个问题。数据表把 fp8 乘积列为 bf16 乘积速率的两倍，在 RTX 4090 上是 330 对 165 TFLOP/s（:numref:`tab_gpu_specs`）。然而一步训练不是一次 GEMM，峰值速率之比不是加速，有两个分开的理由。

第一个理由是转换。操作数以 bf16 到达，必须在每一次乘积之前被转换，因为激活和梯度在每一步都是新的，而权重刚刚被更新。转换对张量核心不是工作。它是一遍扫过内存，每个值读两个字节、写一个字节。用 :numref:`sec_perf_model` 的语言，fp8 在计算受限（compute-bound）的计算核（kernel）里省时间，在带宽受限（bandwidth-bound）的计算核里花时间。让我们对一个权重矩阵为 $n \times n$、一步有 $M$ 个词元的层把两者都数一遍，其中 $M$ 远大于 $n$。

先是省下的时间。三次 GEMM 中的每一次跑过 $M$ 个词元和两个大小为 $n$ 的维度，这要 $2Mn^2$ 次浮点运算（FLOP），因此三次要 $6Mn^2$。若 bf16 达到其峰值速率 $P$ 的分数 $\eta$，而 fp8 快 $r$ 倍，fp8 省下时间 $(6Mn^2/\eta P)(1 - 1/r)$。

然后是花掉的时间。$\mathbf{X}$ 和 $\textrm{d}\mathbf{Y}$ 的转换各自读 $Mn$ 个两字节的值，并以一个字节写出，两个张量共 $6Mn$ 字节。权重再加 $3n^2$ 字节，只要 $M$ 远大于 $n$ 这就很少，我们把它丢掉。在内存带宽 $\beta_{\textrm{mem}}$，即 :numref:`sec_perf_model` 的 $\beta$ 下，对这些字节的一遍普通扫描要 $6Mn/\beta_{\textrm{mem}}$。真实的转换更慢，我们用 $\kappa \geq 1$ 表示它们慢了多少倍。

当 fp8 省下的多于花掉的时，它获胜。把两个时间都除以 $6Mn$，剩下一个只关乎宽度的条件：

$$n > n^* = \kappa\,\eta\,\frac{P}{\beta_{\textrm{mem}}}\,\frac{r}{r-1}.$$
:eqlabel:`eq_lm_lowp_crossover`

词元数已经消去。每个词元花费转换的 $6n$ 字节和乘积的 $6n^2$ 次浮点运算，因此一层的宽度就是其转换的算术强度（arithmetic intensity），以每字节浮点运算计。而 $P/\beta_{\textrm{mem}}$ 是 :numref:`sec_perf_model` 的脊点（ridge point），对 RTX 4090 上的 bf16 大约是每字节 164 次浮点运算。取 $r = 2$ 且 $\kappa = \eta = 1$，交叉点位于 $n^* \approx 330$：在理想转换下，fp8 会对每一个宽于脊点两倍的层获胜。真实的转换没有那么整齐。两次反向乘积需要 $\mathbf{X}$ 和 $\textrm{d}\mathbf{Y}$ 处于第二种内存布局，两次转置副本再读写另外 $4Mn$ 字节，这把交叉点移到 $n^* \approx 550\kappa$。至于 $\kappa$，我们必须测量它。

单元格给一个线性层的训练步计时，即前向乘积和两次反向乘积，对 $M = 16{,}384$ 个词元——下面那些运行一步就有这么多——以及对从 512 到 4,096 的宽度。它在 bf16 下、在带有一步所需转换的 fp8 下，以及在操作数事先已被转换的 fp8 下这样做，后者就是单独的 GEMM。这次扫描在一块不做别的事的 GPU 上、在它自己的进程里跑过，笔记本加载它存储的结果。

```{.python .input #low-precision-gemm-sweep}
%%tab pytorch
cfg = d2l.r2_config('fp8')  # the preset of the arms below
arch = cfg.arch
M = cfg.global_batch * arch.T  # tokens in one step of the arms
SHAPES = [(M, arch.d, n) for n in (arch.d, arch.H_kv * arch.d_h, arch.f)] + [
    (M, arch.f, arch.d)]  # W_q and W_o; W_k and W_v; W_g and W_1; W_2
sweep = d2l.fp8_gemm_sweep(m=M, ns=(512, 768, 1024, 1536, 2048, 3072, 4096),
                           shapes=SHAPES)
t = sweep.table.set_index('n')
ratio, n_max = t['fp8 with casts'] / t['bf16'], t.index[-1]
# claim 7: the crossover, the smallest n from which every larger n wins
wins = [n for n in ratio.index if (ratio[ratio.index >= n] > 1).all()]
if wins:
    print(f'fp8 with casts beats bf16 from n = {wins[0]:,} on '
          f'(n = {n_max:,}: ×{ratio[n_max]:.2f})')
else:
    print(f'fp8 with casts does not beat bf16 at n = {n_max:,} '
          f'(×{ratio[n_max]:.2f})')
print(f'fp8 without casts / bf16 at n = {n_max:,}: '
      f'×{t["fp8 GEMM only"][n_max] / t["bf16"][n_max]:.2f} (datasheet ×2)')
d2l.plot_gemm_sweep(sweep)
```

没有转换时，fp8 对最宽的层以 bf16 速率的 1.99 倍运行。数据表关于 GEMM 说的是真话。有转换时，fp8 直到 $n = 2{,}048$ 都比 bf16 慢，从 $n = 3{,}072$ 起更快，在 $n = 4{,}096$ 领先 16%，而数据表曾许诺两倍。若我们取 $\eta = 1$，介于 2,048 与 3,072 之间的交叉点对应 :eqref:`eq_lm_lowp_crossover` 里四到五的 $\kappa$：这次扫描的转换和副本，比它们的字节在数据表带宽下所需的时间长了四到五倍。一个跑在峰值速率以下的 bf16 乘积会使 $\kappa$ 更大。有三件事对此有贡献，扫描并不把它们分开。当前缩放下一份转换把它的张量读两次，一次找最大幅度，一次舍入。一份转置副本并不按顺序走过内存。而这次扫描跑在一个编译器故障的变通之下，我们下面会说到，它把每一份转置的 fp8 副本送过它自己的计算核，因此这一因子的一部分属于我们的工具，而不属于格式。

对我们即将训练的模型，这是不受欢迎的消息。它的线性层宽度是 768、2,048 和 256，它们全都位于交叉点之下。

第二个理由即使转换不花任何代价也仍然成立。它是阿姆达尔定律，我们在 :numref:`sec_multi_gpu` 里为被加上的 GPU 遇见过它，它对被去掉的位原样成立。若被转换的 GEMM 占 bf16 一步的份额 $\phi$，并且它们变快 $r$ 倍而其余一切不变，这一步快了因子

$$\frac{1}{(1 - \phi) + \phi/r}.$$
:eqlabel:`eq_lm_lowp_amdahl`

对 $\phi = 1/2$ 且 $r = 2$，这是 $4/3$，并且只有当这一步除了 GEMM 什么都没有时它才到达 $r$。转换只能加时间，因此对任何 $\kappa$，:eqref:`eq_lm_lowp_amdahl` 都是一个上界。它的输入不能从数据表读出。$\phi$ 也不能从浮点运算计数读出，因为乘积之间的计算核做很少的浮点运算，却花很多时间。两者都必须来自一次运行的剖析（profile）。

### 一个模型上的五个实验臂（Five Arms on One Model）

关于损失的问题也需要运行，而且每种格式不止一次：两次运行之间的差别，在我们知道只在随机种子上不同的两次运行结束时相距多远之前，什么都不意味着（:numref:`subsec_lm_ref_noise`）。用于比较的模型是与参考模型同一家族的解码器（decoder），用它自己的预设（preset）。

```{.python .input #low-precision-preset}
%%tab pytorch
a = cfg.arch  # the preset of the sweep cell
with torch.device('meta'):  # shapes only, no memory
    P = sum(p.numel() for p in d2l.PackedGPT.from_arch(a).parameters())
widths = (a.d, a.f, a.H_kv * a.d_h)
tokens = cfg.steps * cfg.global_batch * a.T
print(f'{P:,} parameters; QK-norm {"on" if a.qk_norm else "off"}; widths '
      f'{", ".join(map(str, widths))}, multiples of 16: '
      f'{all(w % 16 == 0 for w in widths)}')
print(f'{cfg.steps:,} steps × {cfg.global_batch} × {a.T:,} = {tokens:,} '
      f'tokens')
print(f'WSD: warmup {cfg.warmup}, decay from step {cfg.steps - cfg.decay:,} '
      f'over {cfg.decay}; peak learning rate {cfg.peak_lr:g}')
```

该模型有 7,550 万个参数，在 8 个块里。它的宽度是扫描放在交叉点之下的那三个：块的 768、前馈层内部的 2,048，以及键和值投影的 256。它们全都是 16 的倍数，这是 fp8 计算核对每一个维度的要求。该模型使用查询–键归一化（query–key normalization, QK-Norm）（:numref:`subsec_lm_ref_instabilities`），因此注意力 logit 在每一个实验臂（arm）里都有界。它以参考运行的方式在 2,000 万个词元上训练：带 fp32 主权重的 AdamW、一个预热（warmup）、保持恒定并衰减的学习率（learning rate），以及一个编译过的训练步。

如 :numref:`sec_lm_reference_model` 那样，一个实验臂是一组只在一项设定上不同的运行之一。这里有五个。

- `bf16` 是基线（baseline），有四个随机种子。现在没有人再在 fp32 下训练，相对 fp32 的加速会是 bf16 自己的。
- `tensorwise` 是 `torchao` 库 :cite:`Or.Jain.Vega-Myhre.ea.2025` 的 fp8 训练，每个张量一个当前缩放因子，$\mathbf{X}$ 和 $\mathbf{W}$ 用 E4M3，$\textrm{d}\mathbf{Y}$ 用 E5M2，原生并且在编译过的步之内。它有两个随机种子。
- `rowwise` 是同一库的配方，每行一个缩放因子，全部三个操作数都用 E4M3，有一个随机种子。它的缩放因子被舍入到二的幂，在我们的约定 $s = \textrm{amax}/Q$ 下向上舍入，使得没有条目饱和。
- `delayed` 使用我们的 `Fp8Linear`，带延迟缩放因子，并在每第十步记录操作数统计。它的乘积是原生的，但跑在编译过的步之外（表中的 `eager`），因此不为它显示速度。
- `nvfp4-mlp` 把模拟的 `Fp4Linear` 放在每一个前馈层的三个矩阵上，并把注意力留在 bf16。

fp8 实验臂转换块内的每一个线性层，即注意力的四个投影和前馈层的三个矩阵。嵌入和输出头在每一个实验臂里都留在 bf16。吞吐量（throughput）是第 200 到 400 步的中位数，在编译之后并且 GPU 已同步，IQR 是同样这些步上的四分位距。九次运行在一块 GPU 上大约要一小时，因此笔记本加载它们存储的结果。

```{.python .input #low-precision-arms}
%%tab pytorch
ARMS = {  # name: (recipe, seeds)
    'bf16': ('bf16', (0, 1, 2, 3)),
    'tensorwise': ('torchao-tensorwise', (0, 1)),
    'rowwise': ('torchao-rowwise', (0,)),
    'delayed': ('fp8-delayed', (0,)),
    'nvfp4-mlp': ('nvfp4-mlp', (0,))}
runs = d2l.lowp_arms(cfg, ARMS)  # speeds: '—' where fp8 runs outside compile
print(runs.table.to_string(index=False, na_rep='—', formatters={
    'val loss': '{:.3f}'.format, 'tok/s': '{:,.0f}'.format,
    'IQR': '{:,.0f}'.format, '÷bf16': '{:.2f}'.format,
    'GiB': '{:.1f}'.format}))
```

损失那一列很快就能读。三个 fp8 实验臂结束时与 bf16 相差不到 0.006 奈特（nat），四位实验臂结束时大约高出 0.04 奈特。0.006 奈特是否就是同一损失，取决于随机种子，我们马上会说到。把吞吐量除以 bf16 的那一列装着意外：每个张量一个缩放因子的 fp8 比 bf16 *慢* 7%，每行一个缩放因子时慢 30%。四分位距低于中位数的 1%，因此这不是测量里的噪声。峰值内存，即最后一列，在这两个实验臂里大约低十分之一，这一节省的来源我们没有追查。一个乘积跑得快两倍的格式，使这一步变慢了。在我们责怪任何东西之前，让我们算出什么是可能的。

第一次 bf16 运行被剖析了十步。剖析把计算核的时间分成块内线性层的 GEMM——这些是 fp8 所转换的——输出头的 GEMM，以及其余一切。份额 $\phi$ 是第一项除以整步。对 $r$ 我们取最好情形，即扫描在这个模型各层形状上、没有转换时的加速。单元格并排打印上界 :eqref:`eq_lm_lowp_amdahl`，以及 bf16 步与 `tensorwise` 步的剖析。它的图显示相对四个 bf16 种子均值的验证损失，四个种子的范围被涂阴影，以及三个吞吐量。

```{.python .input #low-precision-amdahl}
%%tab pytorch
ms = runs.profile.pivot_table('ms', 'kernels', 'arm', sort=False)  # per step
ms.loc['whole step'] = ms.sum()
s = ms.loc['block GEMMs', 'bf16'] / ms.loc['whole step', 'bf16']
COUNTS = [2, 2, 2, 1]  # per block: W_q, W_o | W_k, W_v | W_g, W_1 | W_2
r = float((sweep.shapes['bf16'] * COUNTS).sum() /
          (sweep.shapes['fp8 GEMM only'] * COUNTS).sum())
bound = 1 / ((1 - s) + s / r)  # casts only add time: an upper bound
print(f'GEMM share of a bf16 step: {s:.2f}; fp8 GEMM-only speedup: ×{r:.2f}')
print(f'end-to-end bound: ×{bound:.2f}')
print(ms[['bf16', 'tensorwise']].rename_axis(
    index=None, columns='ms per step').round(1).to_string())
d2l.plot_lowp_runs(runs, bound)
```

fp8 能够触及的 GEMM 是这个模型一步的五分之一。在宽度 768 和 1,024 个词元的窗口下，这一步的一半以上落在其他计算核那一行。剖析并不拆开这一行。它必定包含注意力的得分与加权和——这些是 fp8 并不转换的矩阵乘积——连同归一化、逐元素运算和优化器。块 GEMM 在这些形状上的最好加速是 1.86，因此由 :eqref:`eq_lm_lowp_amdahl`，这一步最多本可以获得 10%，并且转换不花任何代价。那就是天花板，也是图中的虚线。

毫秒表显示在它下面发生了什么。块里的 GEMM 确实变快了，从每步 31 ms 到 17 ms，几乎是扫描所许诺的全部。但 fp8 步还包含 18 ms 的 fp8 副本、其他计算核里多出的 8 ms——现在其中包括编译器融合进去的转换——以及主机上多出的 2 ms。十四毫秒被省下，二十八毫秒被花掉，157 ms 的一步变成 171 ms 的一步。

fp8 副本那一行需要一个解释，因为它是我们工具的故障，而不是格式的性质。本书用来构建的编译器（PyTorch 2.11 带 Triton 3.6）在把一次 fp8 转换与两种内存布局的存储融合时，会产生一个错误的计算核。因此我们的运行，像上面的扫描一样，把每一份 fp8 副本送过它自己的计算核，在训练步里这些副本就是那 18 ms。没有它们，这一步大约要 153 ms，并与 bf16 持平到百分之几以内，这是对表的算术，不是一次测量。即便一个无故障的编译器也会留下转换，并在它们之上留下 10% 的天花板。

`rowwise` 实验臂表现更差，对它我们能提供一个机制，但不能提供一次测量。一个缩放因子只有在它沿乘积所求和的那一维为常数时，才能从矩阵乘积里提出来。每个操作数进入两次沿不同维度求和的乘积，因此每行一个缩放因子时，它必须被转换两次，一次沿每一维带缩放因子。这使每层每步有六次转换，而每个张量一个缩放因子只需要三次。本页的剖析只覆盖 `tensorwise` 实验臂，那 30% 如何在转换、副本和乘积之间划分，我们说不出来。

已报告的 fp8 吞吐量收益属于大得多的模型；一组人在其他加速器上对一个 70 亿参数的模型测到最多大约三分之一 :cite:`Fishman.Chmiel.Banner.ea.2024`。从我们自己的数字得出的建议是，在转换之前先剖析。若 fp8 将要替换的乘积是这一步的五分之一，或者层窄于交叉点，数据表的两倍就不在提供之列。

### 损失与操作数统计（Loss and Operand Statistics）

fp8 实验臂的损失是不是 bf16 的损失？四个 bf16 种子有一个均值和一个标准差 $\hat\sigma$。若 fp8 什么都没改，一次 fp8 运行会是同一分布的又一次抽取，而再一次抽取以 95% 的概率落在均值的 $t_3\,\hat\sigma\sqrt{1 + 1/4}$ 之内。这里 $t_3 = 3.18$ 是三个自由度的学生分布的分位数（quantile），根号把四个运行均值的不确定性加到单次运行的散布上。

```{.python .input #low-precision-seed-noise}
%%tab pytorch
final = runs.losses.dropna(subset=['val_loss']).groupby(
    ['arm', 'seed'])['val_loss'].last()
bf16 = final['bf16'].to_numpy()
m, h = d2l.t_interval(bf16)  # mean, half-width of the 95% interval for it
sd = bf16.std(ddof=1)
half = h * math.sqrt(len(bf16) + 1)  # one more seed: t s sqrt(1 + 1/n)
lo, hi = m - half, m + half
print(f'bf16, {len(bf16)} seeds: {m:.3f} (SD {sd:.3f})')
print(f'95% interval for one more bf16 seed: [{lo:.3f}, {hi:.3f}]')
tw = final['tensorwise']
print(f'tensorwise seeds {", ".join(map(str, tw.index))}: '
      + ', '.join(f'{v:.3f} ({"inside" if lo <= v <= hi else "outside"})'
                  for v in tw))
```

bf16 种子以 0.008 奈特的标准差散布，再多一个种子应当结束在 4.57 与 4.62 之间。两次 `tensorwise` 运行都如此，实验臂表里的 `rowwise` 和 `delayed` 运行也如此。在其损失上，这个模型的 fp8 训练无法与 bf16 训练的又一个种子区分开。这与大规模所报告的相符：在 DeepSeek-V3 的配方下，在两个训练了大约一万亿个词元的模型上，损失保持在 bf16 损失的 0.25% 以内 :cite:`Liu.Feng.Xue.ea.2024`。注意我们的测试做不到什么。我们损失的四分之一百分点是 0.01 奈特，四个种子不会注意到那么大的差别。它们排除大约大三倍的差别。（上面图中的带子是四个种子的范围，它比这个区间更窄。）

`delayed` 实验臂让我们在同样的张量上比较选取缩放因子的两种方式。在每第十步，它对每个操作数记录在其延迟缩放因子下饱和的条目份额和下溢的条目份额，连同在当前缩放因子下会下溢的份额——当前缩放因子不会饱和。单元格在调度改变的两个点——预热结束和衰减开始——两侧各 50 步上对这些份额取平均。份额以百万分之几（ppm）计，最后一列把延迟下溢除以当前下溢。

```{.python .input #low-precision-scaling-stats}
%%tab pytorch
WINDOW = 50  # steps on either side of a phase change
phases = {'warmup end': cfg.warmup, 'decay start': cfg.steps - cfg.decay}
print(f'{"in ppm":>11} {"operand":>7} {"saturated":>9} {"underflow":>9} '
      f'{"(current)":>9} {"ratio":>6}')
for phase, step in phases.items():
    near = runs.stats[(runs.stats['step'] - step).abs() <= WINDOW]
    ppm = 1e6 * near.groupby('role').mean(numeric_only=True)
    for role in ('x', 'w', 'dy'):
        sat, under, cur = ppm.loc[role, ['saturation', 'underflow',
                                         'underflow_current']]
        under_ratio = f'{under / cur:.2f}' if cur > 0 else '—'
        print(f'{phase:>11} {role:>7} {sat:>9.3g} {under:>9.3g} {cur:>9.3g} '
              f'{under_ratio:>6}')  # ratio: delayed / current
d2l.plot_lowp_stats(runs.stats, marks=(cfg.warmup, cfg.steps - cfg.decay))
```

这张表里的一切都很小。大约一百万个条目里有一个饱和，或更少，最多一百万个里有几百个下溢。在此之内，操作数有差别。对权重，两种缩放因子给出同样的下溢，因为权重变化缓慢，它们的历史是好的向导。对激活，两种缩放因子在预热结束时一致，延迟缩放因子在衰减开始时大约多丢八分之一的条目。对梯度，它在预热结束时大约多丢一倍，在衰减开始时多丢 1.6 倍。缩放因子的构造暗示了原因。十六个近期最大值中的最大者，每当最大值从一个批量到另一个批量波动时，就位于一个典型最大值之上，梯度的最大值就是如此。缩放因子于是太大，更多小条目落到网格之下。

图在整次运行中显示同样的次序，以及预热早期饱和激活的一小阵爆发。这一切都没有伤害这次运行，其损失落在区间之内。延迟缩放的危险是我们上面安排的那次跳跃，这次运行并不包含它，而一次使用延迟缩放因子的运行应当为此记录它的饱和。

四位实验臂还在。单元格用种子的标准差表达它与 bf16 均值的距离，并点名它跑过的路径。

```{.python .input #low-precision-nvfp4-gap}
%%tab pytorch
gap = final['nvfp4-mlp'].mean() - m
where = 'inside' if lo <= m + gap <= hi else 'outside'
path = runs.table.set_index('arm').loc['nvfp4-mlp', 'native']
path = {'eager': 'native FP4'}.get(path, path)  # 'simulated' off Blackwell
print(f'NVFP4 ({path}, MLP) − bf16 mean: {gap:+.3f} = {gap / sd:.1f} '
      f'seed SDs, {where} the 95% interval')
```

模拟的四位运行结束时高出 bf16 0.035 奈特。那是种子标准差的四倍以上，并且在区间之外：再多一个 bf16 种子很少会结束得这么高。它也低于损失的 1%，并且是配方作者所报告的那种差距的大小。对一个在 10 万亿个词元上训练的 120 亿参数模型，他们的 NVFP4 损失在调度的平稳阶段保持在 fp8 基线的 1% 以内，并在衰减期间漂到大约 1.5%，下游任务上的准确率（accuracy）相当。他们通过在更高精度下结束运行，收回了大部分差距 :cite:`Abecassis.Agrusa.Ahn.ea.2025`。Nemotron 3 家族更大的模型在原生四位硬件上以 NVFP4 预训练，最多 25 万亿个词元，在其作者的消融里损失保持在 bf16 的 1% 以内 :cite:`Blakeman.Grattafiori.Basant.ea.2025`。一项后来的改进回到网格最宽的间隙，即我们被旋转的块撞上的 4 与 6 之间的那一个。它缩放某些块，使它们的最大条目落在 4 上，并报告更接近 bf16 的损失 :cite:`Cook.Guo.Xiao.ea.2025`。

:numref:`tab_lm_lowp_recipes` 把本节的配方放在已发表运行的配方旁边，后者的行从被引用的报告读出。其中有三件事值得看见。嵌入、输出头和归一化被 DeepSeek-V3 和 NVFP4 配方同样留下不动，八位如此，四位也如此。已发表的四位配方还把网络一端或两端的整块留在 bf16，两种 fp8 配方都不这样做。并且只有 DeepSeek-V3 守护一次乘积内部的求和，办法是把部分和移到 fp32。DeepSeek-V3 和 NVFP4 论文都陈述主权重留在 fp32，DeepSeek-V3 把 AdamW 的两个矩以 bf16 存储。

:本节以及三次已发表运行的低精度训练配方。
:label:`tab_lm_lowp_recipes`

| 配方 | 操作数与缩放因子 | 舍入与加法 | 留在更高精度 |
|---|---|---|---|
| `tensorwise`（本节） | $\mathbf{X}$、$\mathbf{W}$ 用 E4M3，$\textrm{d}\mathbf{Y}$ 用 E5M2；每个张量一个当前缩放因子 | 舍入到最近 | 嵌入、输出头、归一化、注意力得分 |
| `nvfp4-mlp`（本节，模拟） | 前馈层里的 NVFP4：16 的块，权重在 $16 \times 16$ 瓦片里 | 前向舍入到最近，梯度随机舍入；对权重梯度操作数做大小为 16 的阿达马旋转 | 以上全部，以及注意力的投影 |
| DeepSeek-V3 :cite:`Liu.Feng.Xue.ea.2024` | 全部操作数用 E4M3；激活按 $1 \times 128$ 瓦片、权重按 $128 \times 128$ 块的当前缩放因子 | 舍入模式未陈述；每 128 个元素把部分和移到 fp32 | 嵌入、输出头、专家门控、归一化、注意力算子 |
| NVFP4 预训练 :cite:`Abecassis.Agrusa.Ahn.ea.2025` | 全部操作数用 NVFP4；权重在 $16 \times 16$ 瓦片里 | 与 `nvfp4-mlp` 相同 | 前两个和最后八个块（线性层的 16%）、嵌入、输出头、归一化、注意力得分与 softmax |
| Nemotron 3 :cite:`Blakeman.Grattafiori.Basant.ea.2025` | 与上一行相同，在原生四位乘积上 | 与上一行相同 | 网络最后 15% 以及注意力的投影在 bf16；其状态空间层的输出投影在一种八位块格式里 |

我们自己的四位运行有 7,500 万个参数和 2,000 万个词元，只在其前馈层里用四位，并且没有四位硬件。它表明模拟配方训练稳定，以及它在这里付出什么。它留下两个问题未决，我们的 GPU 哪一个都关不上。一个是损失上的差距在模型变大时是否保持在百分之一以下，如配方作者所报告，还是需要他们在更高精度下的最后阶段这一补救。另一个是四位乘积在时间上得到什么，因为这里一次都没有跑过，而本节已经给出理由，不要从数据表取那个数。两者都是关于训练的问题。一旦训练结束，权重不再改变，可以被舍入一次，带着一步训练负担不起的更多小心，:numref:`chap_lm_compression` 从那里接过同样的格式。但一次运行结束时，训练并不总是结束。一个完毕的模型可以被再次加载，并在新文本上训练，它那时丢掉它所知道的什么，是下一个问题。

## 小结

八位和四位格式的值如此之少，以至于把它们放到数据上的缩放因子决定误差。每个张量一个缩放因子对激活上的 E4M3 已经够用，却毁掉 E2M1，那里一个 $\rho$ 个标准差的离群值使其块的其余部分留下 $\rho^2/1728$ 的归一化误差；每 16 一块的缩放因子把那份损害关在十五个邻居里。只有每个线性层三次 GEMM 的操作数被转换，而主权重、优化器状态、损失、归一化、嵌入、输出头和注意力得分留在更高精度。在梯度被随机舍入、使得小贡献在跨步求和中存活之后，前馈层里模拟的 NVFP4 付出不到损失的 1%，而 fp8 训练结束时的损失无法与又一个 bf16 种子区分开。在速度上，fp8 使我们 7,500 万参数模型的一步慢了 7%：它的 GEMM 跑快了 1.8 倍，但它们是这一步的五分之一，这把收益界在 10%，而转换连同一个编译器变通的副本，花费多于乘积所省下的。峰值速率之比只有对宽于交叉点的层、以及对主要由乘积组成的步，才变成加速，两个条件都用一次剖析来检查。

## 练习

1. **块大小。** 对高斯值，一块里平均最大幅度对 $K = 16$ 大约是 $2.1\sigma$，对 $K = 128$ 是 $2.8\sigma$。
    1. 假定每一个条目都在绝对区制。从 $K = 16$ 到 $K = 128$，E2M1 的 NMSE 会增长多少倍？与块大小表的测量列比较，并用两个区制解释差别。
    1. 对一块最大值为 $2.1\sigma$ 的 16，高斯条目的哪一份落在绝对区制，哪一份被舍入到零？
    1. NVFP4 在 16 个值的缩放因子上花费 8 位。8 的块和 128 的块每个值会花费多少位？用同一张表论证，从 16 减半到 8 是否值得它的那些位。
   :exlabel:`ex_lm_low_precision-blocks`

1. **范围与精度。**
    1. 最小正值对 E4M3 是 $2^{-9}$，对 E5M2 是 $2^{-16}$，对 E2M1 是 0.5，当一个条目落在该值的一半以下时它下溢。正文发现，带一个缩放因子的 E4M3 转换把条目保持到比张量最大条目低 460,000 倍。对 E5M2 和 E2M1 计算这个比值，并把三者都用十进制数量级表示。
    1. 在一个批量里，一层的梯度 $\textrm{d}\mathbf{Y}$ 有若干行，其范数在词元之间相差 $10^4$ 倍。在 E4M3 和 E5M2 下、每个张量一个缩放因子时，小行会发生什么？每行一个缩放因子时又会发生什么？
    1. 有人对调两种格式，把 E5M2 给 $\mathbf{X}$ 和 $\mathbf{W}$，把 E4M3 给 $\textrm{d}\mathbf{Y}$。用本节的论证预言前向乘积的相对误差，并说出这次对调在反向传播里冒什么风险。
   :exlabel:`ex_lm_low_precision-formats`

1. **随机舍入。** 一个值位于两个相距一步的网格值之间，走了分数 $f$。
    1. 证明随机舍入的平均误差为零、方差为 $f(1 - f)$，并且舍入到最近的平方误差是 $\min(f, 1 - f)^2$。把两者都对均匀分布的 $f$ 取平均。随机舍入使单次转换的均方误差增加多少倍？
    1. 本节的单元格加上了 10,000 份 $f = 0.2$ 的贡献。计算随机总和的标准差。单元格打印的结果是一个典型结果吗？
    1. 用两项结果解释为什么 NVFP4 配方对梯度做随机舍入、对激活做舍入到最近。
   :exlabel:`ex_lm_low_precision-sr`

1. **其他形状上的交叉点。**
    1. 一层把宽度 $k$ 映射到宽度 $n$。重复 :eqref:`eq_lm_lowp_crossover` 的推导，并证明调和平均 $2kn/(k + n)$ 取代 $n$。对本节模型的四种形状（768 到 768、768 到 256、768 到 2,048 以及 2,048 到 768）求它的值，并与测得的交叉点比较。
    1. 在推理时，权重被转换一次，只有前向乘积运行。推导这种情形的交叉点。在没有和有转置副本时，它是高于还是低于训练的交叉点？
    1. 推导假定 GEMM 是计算受限的。为什么它对 $M = 1$，即一个词元的解码，失败，窄格式在那里反而得到什么（:numref:`sec_perf_model`）？
   :exlabel:`ex_lm_low_precision-crossover`

1. **反向的阿姆达尔。** 使用 bf16 步的剖析。
    1. 假定在固定词元数下，GEMM 的时间随 $d^2$ 增长，其余一切的时间随 $d$ 增长。在 $r = 1.86$ 时，1.5 的上界需要哪一份份额 $\phi$，从 $d = 768$ 处的 $\phi = 0.2$ 出发，它在哪个宽度到达？点名剖析中对该假定可疑的一行。
    1. 输出头占用这一步的 20 ms，并且没有被转换。若它被转换，上界会是多少？从本节给出一个把它留在 bf16 的理由。
   :exlabel:`ex_lm_low_precision-amdahl`

1. [code] **跳跃之后的延迟缩放因子。** 在 CPU 上运行。
    1. 一个带有最大值接近 1 的历史的延迟缩放因子，遇见一个条目在 $-a$ 与 $a$ 之间均匀散布的张量。把饱和份额预言为 $a$ 的函数。本节的单元格对 $a = 6$ 测量了它；用 `fp8_quant` 对 $a = 2$ 和 $a = 20$ 检查你的公式。
    1. 在一个大张量之后，历史把它的最大值保持 16 次调用。给转换喂一个 $a = 100$ 的张量，然后喂单位方差的高斯张量。在接下来 20 次调用上测量 E4M3 和 E5M2 的下溢份额，并解释为什么这一半危险在 fp8 里是温和的。同样的历史会对 E2M1 做什么？
    1. 一个余量把缩放因子设为延迟值的两倍。它在 E4M3 里付出什么，为什么同样的余量在四位里负担不起？
   :exlabel:`ex_lm_low_precision-delayed`

1. [code] **训练中的块与缩放因子。** 这需要一块 GPU 大约 40 分钟。用 `d2l.r2_config('fp8', steps=305, decay=46)` 把预设缩短到 500 万个词元。把每一个块的三个前馈矩阵（`model.blks` 中每个 `blk` 的 `blk.ffn.W_g`、`W_1` 和 `W_2`）换成一个保留其权重的 `Fp4Linear`，分别用 16 和 32 的块，以及 `'e4m3'` 和 `'pow2'` 的缩放因子，并像 :numref:`sec_lm_reference_model` 那样，经由 `d2l.pretrain` 用两个随机种子训练四个变体中的每一个。最终损失的次序是否跟随模拟器检查里 NMSE 的次序？哪些差别大于你两个种子之间的差别？
   :exlabel:`ex_lm_low_precision-sweep`

1. [code] **来自 SwiGLU 的一个离群值。** 在长时间的 fp8 运行里，不稳定性已被追溯到 SwiGLU 前馈层，其隐藏激活是同一输入的两个投影的乘积，因此当两个权重向量对齐时它二次增长 :cite:`Fishman.Chmiel.Banner.ea.2024`。构建最小版本：一个宽度 256、带高斯输入的 SwiGLU 单元，其中两个投影矩阵的单独一对行被做成平行，并按因子 $c$ 放大。对 $c$ 从 1 到 1,024，测量进入第三个矩阵的乘积的一次 E4M3 转换的 NMSE，分别用每个张量一个缩放因子和 $1 \times 128$ 的瓦片，并对带 16 的块的 E2M1 做同样的事。每一次转换在哪个 $c$ 开始丢失普通条目，你的阈值与你在练习 :exref:`ex_lm_low_precision-formats` 里算出的范围如何比较？
   :exlabel:`ex_lm_low_precision-swiglu`
<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §21.3]{.kicker}

训练步矩阵乘积里的八位与四位<br>**缩放因子 · 块缩放误差 · 四位格式 · 转换与交叉点 · 阿姆达尔上界**
:::
:::

::: {.slide title="我们能否再把一个数的宽度减半？"}
[问题]{.kicker}

在 bf16 下训练、带 fp32 主权重，把每个操作数的字节减半，并把张量核心的速率加倍。更窄的格式存在。

::: {.d2l-note .rule}
两个问题。激活、权重和梯度能否用这么少的值写下来，而不伤害损失？以及那两倍里有多少在一步训练的末尾到达？
:::

| 格式 | 码 | 每个二的幂的值 | 最大值 | 数据表速率，RTX 4090 |
|---|---|---|---|---|
| bf16 | 65,536 | 128 | $3.4 \times 10^{38}$ | 165 TFLOP/s |
| fp8，E4M3 | 256 | 8 | 448 | 330 TFLOP/s |
| fp8，E5M2 | 256 | 4 | 57,344 | 330 TFLOP/s |
| 四位，E2M1 | 16 | 2 | 6 | 没有这样的张量核心 |
:::

::: {.slide title="整个张量一个缩放因子"}
[第一眼]{.kicker}

::: {.cols .vc}
::: {.col}
- **张量：** 1.38 亿参数参考模型中间块前馈层的输入，对应 $4 \times 1{,}024$ 个词元。
- **一次转换** 除以一个缩放因子，并舍入到格式的值。“归零”计数回来变成零的非零条目；NMSE 是平方误差除以张量的平方大小。
- **E2M1，一个缩放因子：** 一半以上的条目消失。用每 16 个值一个缩放因子时，不到十分之一消失，误差低于 1%。
- **E4M3** 两种方式都几乎什么都不丢（份额舍入到 0.0%）：八位在这里有富余的范围，四位没有。
:::

::: {.col .fig}
@!low-precision-opening
:::
:::
:::

::: {.slide title="每个线性层三次 GEMM，三个操作数"}
[操作数与格式]{.kicker}

一个线性层前向计算一次矩阵乘积（GEMM），反向两次。以 $\textrm{d}\mathbf{Y}$ 为损失关于 $\mathbf{Y}$ 的梯度：

$$\mathbf{Y} = \mathbf{X}\mathbf{W}^\top, \qquad \textrm{d}\mathbf{X} = \textrm{d}\mathbf{Y}\,\mathbf{W}, \qquad \textrm{d}\mathbf{W} = \textrm{d}\mathbf{Y}^\top\mathbf{X}$$

- **三个操作数**，每一个进入其中两次乘积。低精度训练只舍入（转换）这些；乘积以十六位返回。
- **$\mathbf{X}$ 和 $\mathbf{W}$ 用 E4M3：** 在大约 18 个二的幂上每个二的幂八个值。
- **当每个张量一个缩放因子时，$\textrm{d}\mathbf{Y}$ 用 E5M2：** 在大约 32 个二的幂上每个二的幂四个值，因为梯度的条目相差若干数量级。
- **更细的缩放因子提供范围：** 带每行或每块一个缩放因子的配方，对全部三个操作数都用 E4M3。
:::

::: {.slide title="什么被转换，什么留在更高精度"}
[操作数与格式]{.kicker}

fp8 *训练* 意味着每一步的 GEMM 里的八位操作数。一个以八位存储的检查点，或一次八位前向传播，是另一回事。

| 张量 | 格式 | 理由 |
|---|---|---|
| 块内线性层的 $\mathbf{X}$、$\mathbf{W}$ | E4M3 | 精度 |
| 同一批层的 $\textrm{d}\mathbf{Y}$ | E5M2，或带细缩放因子的 E4M3 | 范围 |
| $\mathbf{Y}$、$\textrm{d}\mathbf{X}$、$\textrm{d}\mathbf{W}$ | bf16 | 只有操作数是窄的 |
| 嵌入、输出头、归一化、注意力得分 | bf16 或 fp32 | 没有权重乘积，或对舍入敏感 |
| 损失 | fp32 | 与混合精度相同 |
| 主权重、AdamW 的矩 | fp32 | 它们累加小于窄格式一步的增量 |
:::

::: {.slide title="一次转换：缩放因子、饱和、下溢"}
[转换到 fp8]{.kicker}

缩放因子 $s = \textrm{amax}/Q$ 把一块瓦片（张量、一行、$1 \times 128$ 或 $128 \times 128$ 个值）的最大幅度放到格式的最大值 $Q$ 上，E4M3 为 448。

@-low-precision-fp8-quant[11-19]

::: {.d2l-note}
*当前*缩放在正在被转换的张量上测量最大值，多一遍扫描。*延迟*缩放取最近 16 个最大值中的最大者，并省掉那一遍；一个高于 $Qs$ 的条目于是**饱和**。一个条目在低于最小正值的一半时**下溢**到零：在 E4M3 里比最大值低 460,000 倍，在 E2M1 里低 24 倍。
:::
:::

::: {.slide title="E2M1 网格有两个区制"}
[块缩放误差]{.kicker}

E2M1 的非负值是 $0,\ 0.5,\ 1,\ 1.5,\ 2,\ 3,\ 4,\ 6$，其中 $Q = 6$。一块有缩放因子 $s = \max_i |x_i|/Q$，一个条目落在 $z = |x|/s$，那里间距是 $\Delta(z)$。舍入误差在一个间距上均匀：

$$\mathbb{E}\bigl[(\hat{x} - x)^2\bigr] \approx \frac{s^2\,\Delta(z)^2}{12}$$

| 区制 | 何处 | 误差 | 是否依赖缩放因子 |
|---|---|---|---|
| 相对 | $z \geq 1$：间距是 $2^{-m}$ 乘以 $z$ 下面的二的幂 | 介于 $x^2$ 的 $2^{-2m}/48$ 与 $2^{-2m}/12$ 之间 | 否 |
| 绝对 | $z < 1$：间距固定为 $\Delta_{\min} = 0.5$ | 每个条目 $s^2/48$ | 是 |

::: {.d2l-note}
一位尾数（$m = 1$）在相对区制给出 $x^2$ 的 0.005 到 0.021。对 E4M3（$m = 3$），范围是 0.0003 到 0.0013，开篇测到 0.0007。
:::
:::

::: {.slide title="高斯值的误差对块大小"}
[块缩放误差]{.kicker}

::: {.cols .vc}
::: {.col}
- **更大的块有更大的最大值：** 对 $K = 16$、128 和 1,024，平均 2.1、2.8 和 3.4 个标准差。缩放因子增长，更多条目落入绝对区制。
- **在 $2^{20}$ 个值上测量：** 块大小 8 的 NMSE 为 0.7%，块大小 1,024 为 1.3%。高斯数据对块大小是宽容的。
- **模型偏高** 在 $K = 8$ 时 58%：块的最大条目被精确存储，却被收取最宽的间距 $s^2/3$。$K = 1{,}024$ 时剩下的 5% 来自网格顶端，那里高斯值并不在 4 与 6 之间均匀散布。
:::

::: {.col .fig}
@!low-precision-block-error[out=2]
:::
:::
:::

::: {.slide title="单个离群值设定其块的缩放因子"}
[块缩放误差]{.kicker}

::: {.cols .vc}
::: {.col}
- 在标准差为 $\sigma$ 的条目之中，一个 $\rho\sigma$ 的条目设定 $s = \rho\sigma/Q$。其余条目落在间距为 $s\Delta_{\min}$ 的地方，其中 $\Delta_{\min} = 0.5$：

$$\textrm{NMSE} \approx \frac{\rho^2\Delta_{\min}^2}{12\,Q^2} = \frac{\rho^2}{1728}$$

- **归零：** 低于 $s/4 = \rho\sigma/24$ 的条目变成零。归零份额是 $|x| < \rho\sigma/24$ 的高斯概率。
- **开篇，被解释：** 一个缩放因子下 0.143 的 NMSE 对应 $\rho \approx 16$。块缩放因子把损害关在十五个邻居里。
:::

::: {.col .fig}
@!low-precision-outlier
:::
:::
:::

::: {.slide title="MXFP4 与 NVFP4：带每块一个缩放因子的 E2M1"}
[四位格式]{.kicker}

- **MXFP4：** 32 的块，带一个以 8 位存储的二的幂缩放因子，每个值 4.25 位。块最大值落在网格上 4 与 8 之间，并在 6 以上被裁剪。
- **NVFP4：** 16 的块，带一个 E4M3 缩放因子，上面再加每个张量一个 fp32 缩放因子，每个值 4.5 位。缩放因子偏离至多十六分之一。
- **伪量化：** `fake_quant_fp4` 舍入到网格上并返回宽类型。它测量数值，从不测量速度或内存。

它的检查，以及 16 的高斯块上三种缩放因子：

@!low-precision-fp4-checks
:::

::: {.slide title="阿达马旋转摊开一个离群值"}
[四位格式]{.kicker}

::: {.cols .vc}
::: {.col}
- **想法：** 对正交的 $\mathbf{H}$，$(\mathbf{A}\mathbf{H})(\mathbf{B}\mathbf{H})^\top = \mathbf{A}\mathbf{B}^\top$，而一个阿达马矩阵（条目 $\pm 1/\sqrt{n}$）把一个大条目摊到所有坐标上。
- **测试：** 带一个 $16\sigma$ 离群值的 16 的块，变成十六个靠近 $\pm 4\sigma$ 的条目。不应当有任何一个被归零，但它们全都坐在网格粗糙的顶部。
- **结果：** 块的 NMSE 上升三分之一。块缩放因子已经把离群值关起来。
- **配方的证据** 是其作者在 120 亿参数上的消融，只在权重梯度乘积上；在另外两次乘积上他们报告损害，在 12 亿参数上。
:::

::: {.col .fig}
@!low-precision-hadamard
:::
:::
:::

::: {.slide title="随机舍入保住小贡献"}
[四位格式]{.kicker}

::: {.cols .vc}
::: {.col}
- **舍入到最近的盲点：** 低于半个网格步长的梯度条目在每一步都变成零。fp32 权重从未收到它：10,000 份各 0.2 步的贡献加起来是零。
- **随机舍入** 以等于两个网格值之间分数 $f$ 的概率向上舍入。每一次舍入在平均上是对的，误差在很大程度上互相抵消，总和到达 2,000 附近。
- **它的代价是噪声：** 每次舍入方差 $f(1-f)$。对 $f$ 平均，这是舍入到最近均方误差的两倍。
- **因此配方：** 对梯度做随机舍入，它们在跨步上被求和；在前向传播里舍入到最近。
:::

::: {.col .fig}
@!low-precision-sr-sum[out=2]
:::
:::
:::

::: {.slide title="fp8 层：训练之前的预言"}
[线性层]{.kicker}

`Fp8Linear` 在自定义反向传播里把 $\mathbf{X}$、$\mathbf{W}$ 转换到 E4M3，把 $\textrm{d}\mathbf{Y}$ 转换到 E5M2。一次 E4M3 转换的 NMSE 接近 $2^{-6}/24$，一次 E5M2 转换接近 $2^{-4}/24$，两个独立舍入的操作数的平方相对误差相加：

$$\sqrt{2 \cdot 2^{-6}/24} = 0.036 \textrm{ forward}, \qquad \sqrt{(2^{-4} + 2^{-6})/24} = 0.057 \textrm{ for the gradients}$$

@!low-precision-fp8-checks

::: {.d2l-note}
两项预言都成立到百分之几以内，在任何训练运行之前。
:::
:::

::: {.slide title="原生乘积与一次安排的跳跃"}
[线性层]{.kicker}

- **模拟**乘积在 fp32 下把被舍入的操作数相乘：任何设备上的 fp8 数值，并且从不给出加速。
- **原生**乘积在 fp8 张量核心上运行。它们应当与模拟相符，直到一次 bf16 输出的舍入。
- **一次跳跃：** 一个延迟缩放因子见过十六个最大值接近 1 的张量，然后遇见条目在 $-6$ 与 6 之间均匀散布。每一个超过 1 的条目都应当饱和，即张量的六分之五。

@!low-precision-fp8-native

::: {.d2l-note .warn}
转换裁剪时没有错误也没有警告。一次带延迟缩放因子的运行必须数它的饱和条目。
:::
:::

::: {.slide title="四位层以及格式在哪里原生运行"}
[线性层]{.kicker}

- **前向：** $\mathbf{X}$ 和 $\mathbf{W}$ 舍入到最近；权重在 $16 \times 16$ 瓦片里，使得前向乘积与输入梯度乘积读取同一个被舍入矩阵。
- **反向：** 梯度被随机舍入；权重梯度乘积的两个操作数上，沿词元做一个大小为 16 的随机阿达马矩阵。

::: {.d2l-note .warn}
本套幻灯片里每一个四位数都是模拟的，不为四位引用任何速度。在 Blackwell 上，该层把同样的被舍入操作数交给张量核心。
:::

| GPU 一代 | fp8 | MXFP4、NVFP4 |
|---|---|---|
| Ampere（A100） | 模拟 | 模拟 |
| Ada（RTX 40 系列）、Hopper（H100） | 原生 | 模拟 |
| Blackwell（B200，RTX 50 系列） | 原生 | 原生；路径已写出，尚未运行 |
:::

::: {.slide title="一层的宽度就是其转换的强度"}
[代价模型]{.kicker}

$M$ 个词元的一步穿过一个 $n \times n$ 的层，$M \gg n$；bf16 在 $\eta P$，fp8 快 $r$ 倍，转换比带宽 $\beta_{\textrm{mem}}$ 下的一遍普通扫描慢 $\kappa$ 倍。

- **在三次 GEMM 里省下：** $6Mn^2$ 次浮点运算，因此时间 $(6Mn^2/\eta P)(1 - 1/r)$。
- **在转换 $\mathbf{X}$ 和 $\textrm{d}\mathbf{Y}$ 上花掉：** $6Mn$ 字节（每个值读 2、写 1），因此 $\kappa \cdot 6Mn/\beta_{\textrm{mem}}$。

$$n > n^* = \kappa\,\eta\,\frac{P}{\beta_{\textrm{mem}}}\,\frac{r}{r-1}$$

- $M$ 消去：每个词元，$6n^2$ 次浮点运算对 $6n$ 字节，因此 $n$ 是转换的算术强度。
- $P/\beta_{\textrm{mem}} \approx 164$ 次每字节浮点运算是 RTX 4090 的脊点：理想转换下 $n^* \approx 330$，带反向乘积的两次转置副本时 $550\kappa$。
:::

::: {.slide title="交叉点，被测量"}
[代价模型]{.kicker}

::: {.cols .vc}
::: {.col}
- **一层的训练步**，$16{,}384 \times n \times n$：bf16、带一步所需转换的 fp8，以及单独的 fp8 GEMM。
- **单独的 GEMM：** 在 $n = 4{,}096$ 是 bf16 的 1.99 倍。数据表关于 GEMM 是对的。
- **有转换：** 直到 $n = 2{,}048$ 更慢，从 3,072 起更快，在 4,096 领先 16%。取 $\eta = 1$，这对应四到五的 $\kappa$，其中一部分是这次构建里的编译器变通。
- **下面的模型** 宽度为 768、2,048 和 256，全都在交叉点之下。
:::

::: {.col .fig}
@!low-precision-gemm-sweep[out=2]
:::
:::
:::

::: {.slide title="来自剖析的阿姆达尔上界"}
[代价模型]{.kicker}

若被转换的 GEMM 占 bf16 一步的份额 $\phi$，并且变快 $r$ 倍而其余一切不变，这一步最多获得 $1/((1-\phi) + \phi/r)$。两项输入都来自一次剖析：

@!low-precision-amdahl[out=1]

::: {.d2l-note}
天花板是 10%，并且转换不花任何代价。事实上 GEMM 里省下 14 ms，花掉 28 ms：18 ms 的 fp8 副本（这次构建里一个编译器故障的变通）、其他计算核里多出的 8 ms（编译过的转换在那里运行）、主机上 2 ms。
:::
:::

::: {.slide title="一个模型上的五个实验臂"}
[训练运行]{.kicker}

一个 7,550 万参数的解码器（8 个块，宽度 768），2,000 万个词元，每一个实验臂同一套配方；吞吐量是编译过的步第 200 到 400 步的中位数。

@!low-precision-arms

::: {.d2l-note}
`tensorwise` 和 `rowwise` 是 fp8，分别每个张量或每行一个缩放因子，原生。`delayed` 是带延迟缩放因子的 `Fp8Linear`，`nvfp4-mlp` 是前馈层里模拟的 NVFP4；两者都没有可比的速度。
:::
:::

::: {.slide title="损失靠近种子带，吞吐量低于 bf16"}
[训练运行]{.kicker}

左：验证损失减去四个 bf16 种子的均值，其范围被涂阴影。右：相对 bf16 的吞吐量，1.10 的上界为虚线。

@!low-precision-amdahl[out=2]

::: {.d2l-note}
每个张量一个缩放因子时 fp8 慢 7%，每行一个时慢 30%，后者每层需要六次转换，而每个张量一个缩放因子需要三次（它的剖析未显示）。模拟的四位运行离开种子带，并保持在它之上。
:::
:::

::: {.slide title="fp8 对照种子噪声"}
[训练运行]{.kicker}

若 fp8 什么都没改，一次 fp8 运行会是又一个 bf16 种子，而再多一个种子以 95% 的概率落在四个均值的 $t_3\,\hat\sigma\sqrt{1 + 1/4}$ 之内（$t_3 = 3.18$）。

@!low-precision-seed-noise

@!low-precision-nvfp4-gap

::: {.d2l-note}
每一次 fp8 运行都结束在区间之内。模拟的 NVFP4 结束在区间之外，高出 bf16 不到损失的 1%，这是其作者在大规模所报告的差距大小。四个种子看不见 0.01 奈特的差别。
:::
:::

::: {.slide title="延迟缩放对照当前缩放"}
[操作数统计]{.kicker}

每个操作数饱和条目和归零条目的份额，以百万分之几计，在每第十步记录；虚线标记预热结束和衰减开始。

@!low-precision-scaling-stats[out=2]

::: {.d2l-note}
饱和大约是百万分之一或更少。延迟缩放因子对权重与当前缩放因子同样频繁地下溢，对激活最多多八分之一，对梯度多 1.6 到 2.2 倍，梯度的最大值从一个批量到另一个批量波动。在这里无害；危险是一次跳跃，因此要记录饱和。
:::
:::

::: {.slide title="大规模的已发表配方"}
[配方]{.kicker}

报告的损失差距：DeepSeek-V3 的 fp8 在 bf16 的 0.25% 以内；NVFP4 在平稳阶段低于 fp8 的 1%，在衰减中大约 1.5%，在 120 亿参数和 10 万亿个词元上。

| 配方 | 操作数与缩放因子 | 加法 | 留在更高精度 |
|---|---|---|---|
| DeepSeek-V3（fp8） | 处处 E4M3；激活 $1 \times 128$ 瓦片，权重 $128 \times 128$ 块 | 每 128 个元素把部分和移到 fp32 | 嵌入、头、专家门控、归一化、注意力 |
| NVFP4 预训练 | 处处 NVFP4；权重在 $16 \times 16$ 瓦片里 | 梯度随机舍入；对权重梯度操作数做阿达马 | 前两个和最后八个块、嵌入、头、归一化、注意力得分 |
| Nemotron 3 | 相同，在原生四位乘积上 | 相同 | 网络最后 15%、注意力投影 |
:::

::: {.slide title="检查：三项快速计算"}
[检查]{.kicker}

1. 一块 16 在高斯条目之中持有一个 $12\sigma$ 的条目。估计其余十五个的 E2M1 误差，以及一个条目变成零的大小以下。
2. 在一次剖析里，fp8 将要替换的 GEMM 占这一步的 40%，fp8 使它们跑快两倍。最大可能的加速是多少？
3. 一个延迟缩放因子见过接近 1 的最大值。下一个张量的条目在 $-4$ 与 4 之间均匀散布。哪一份份额饱和？

::: {.d2l-note .fragment .fade-up}
**答案。** (1) $\rho^2/1728 = 144/1728 \approx 0.08$；低于 $\rho\sigma/24 = \sigma/2$ 的条目变成零。(2) $1/(0.6 + 0.2) = 1.25$，在任何转换被支付之前。(3) 幅度超过 1 的每一个条目：四分之三。
:::
:::

::: {.slide title="小结：什么决定误差与速度"}
[要点]{.kicker}

| 问题 | 规则 | 这里测到的 |
|---|---|---|
| 一次转换的误差 | 由缩放因子设定：相对区制直到 $2^{-2m}/12$，绝对区制 $s^2/48$ | E4M3 为 0.0007；E2M1 一个缩放因子下 0.143，16 的块里 0.009 |
| 一个 $\rho\sigma$ 的离群值 | 对其块其余部分 NMSE $\rho^2/1728$ | 直到 $\rho = 24$ 在 2% 以内 |
| 四位下的梯度 | 随机舍入 | 10,000 份小贡献之和：舍入到最近为 0，随机大约 2,000 |
| fp8 下的损失 | E4M3 操作数，$\textrm{d}\mathbf{Y}$ 用 E5M2 或细缩放因子 | 在四个 bf16 种子的区间之内 |
| NVFP4 下的损失 | 16 的块，模型的部分在 bf16 | 模拟：高出 bf16 不到 1% |
| fp8 的速度 | 需要宽于 $n^*$ 的层，以及大的 GEMM 份额 $\phi$ | 只从 $n = 3{,}072$ 起更快；$\phi = 0.20$，上界 1.10，测到 0.93 |
:::
