# 长上下文训练（Long-Context Training）
:label:`sec_lm_long_context`

:numref:`sec_lm_reference_model` 的参考模型（reference model）已经读过三十亿个词元（token），并且一次从不超过 4,096 个，我们把这个窗口（window）缩写为 4K。模型读过的大多数东西还更短：其语料（corpus）的中位文档（document）是一页大约六百个词元的网页。一部小说有八万个或更多。假定我们希望模型一次读一部小说的几章，比如说 16K 个词元，是其窗口的四倍。必须改变什么？

在代码里，几乎什么都不用改。模型用旋转来编码位置，而 :numref:`subsec_pos-context-extension` 表明，重新缩放旋转角可以让一个训练完毕的模型接受比它训练时所见更长的输入。那只要一行，模型于是*接受* 16K 个词元。它是否*用上*它们是另一个问题，本节就是要把这两者分开。

这里有三个数容易混淆：模型接受的窗口、它训练时所在的窗口，以及它能找回自己读过的东西的距离。模型卡（model card）陈述第一个。把一篇长文档交给模型的读者关心第三个。一次成功扩展的通常证据，是在新位置上保持很低的损失（loss），而本节的想法是，这样的损失只对第一个数说话。它表明模型容忍这些位置。模型是否动用远处的词元，必须直接去问，用一项没有它们就解不开的任务。

:numref:`sec_lm_continued_pretraining` 在新数据上继续训练了一个完毕的模型，并且读取了一个已发布模型的长上下文（long-context）阶段，除了它们对长度的使用之外的一切。这里我们自己在一个新长度上继续训练一个模型，并且从最便宜的实验走到最贵的。首先我们重新缩放位置，并且什么都不训练。然后我们问在 16K 上训练付出什么、需要什么数据，并搭起上下文（context）的三项测量，每一项都带有对该测量本身的测试。最后我们以三种方式在 16K 上训练参考模型，并用全部三项来读结果。

```{.python .input #long-context-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #long-context-imports-extra}
%%tab pytorch
import pandas as pd
```

在解释任何东西之前，让我们先看模型。下一个单元格里的探针（probe）在本节稍后构建，眼下知道它问什么就够了。我们在一本书的一段里藏起八行形如 `key value` 的内容，并在这段之后点名其中一个键（key）。若在八个值（value）之中，模型把最高得分（score）给了站在这个键旁边的那一个，它就是对的。一次猜测八次里对一次。

单元格问两次。首先它取训练时的那个模型，寻找落在 128 到 256 个词元之前的值，以及 2K 到 4K 个词元之前的值，二者都在训练窗口之内。然后它施加最简单的重新缩放，位置插值（position interpolation, PI），它把每一个旋转角除以四，使得一个 16K 窗口的位置产生一个 4K 窗口的角。对这个模型，单元格打印一个 16K 窗口每一四分之一里的损失，以及在 128 到 256 个词元之前和 8K 到 16K 个词元之前找到的值所占的份额。

```{.python .input #long-context-opening}
%%tab pytorch
model = d2l.load_reference_model(device=d2l.try_gpu())  # trained at 4K
tok, L, s = d2l.lc_tokenizer(), model.max_len, 4
pct = lambda b: f'{b.rate:.0%} [{b.lo:.0%}, {b.hi:.0%}]'  # Wilson 95%
bins = d2l.recall_by_gap(d2l.needle_recall(
    model, d2l.needle_windows(tok, L, 100)), L).set_index('gap_lo')
print(f'trained window ({L // 1024}K): recall {pct(bins.loc[128])} '
      f'128-256 back, {pct(bins.loc[L // 2])} 2-4K back (chance 12.5%)')
d_head = model.blks[0].attention.head_dim
model.set_rope(d2l.rope_inv_freq(d_head, scheme='pi', s=s, L=L),
               scheme='pi', scale=s)  # model.max_len is now s * L
books = d2l.test_books(32, s * L)
pos = d2l.nll_by_position(model, books, range(0, s * L + 1, L))
print('PI at 16K, no training: loss by position ' + ', '.join(
    f'{b} {v:.2f}' for b, v in zip(pos['bucket'], pos['nll'])))
bins = d2l.recall_by_gap(d2l.needle_recall(
    model, d2l.needle_windows(tok, s * L, 100)), s * L).set_index('gap_lo')
near, far = bins.loc[128], bins.loc[s * L // 2]
print(f'recall at 128-256 back, query at 16K: {pct(near)}')
print(f'recall at 8K-16K back: {pct(far)}')
rising = (pos['lo'].iloc[1:] > pos['hi'].iloc[0]).any()
side = lambda b: 'above' if b.lo > 1 / 8 else 'at'
print(f'reading: loss {"rising" if rising else "flat"} beyond 4K; recall '
      f'{side(near)} chance 128-256 back, {side(far)} chance 8-16K back')
```

第一行说的是训练时的那个模型。它的括号是 95% Wilson 区间，即我们在 :numref:`chap_lm_data` 里用过的、关于一个比例的置信区间（confidence interval）。几百个词元之前的一个值，大约五次里找到四次。窗口远半边里的一个值，五次里找到不到一次，并不比一次猜测的八分之一高出多少。模型并不能跨越它训练时所在的窗口去检索（retrieve），因此我们三个数里的第二个已经超过了第三个。

其余各行说的是重新缩放后的模型。它的损失在窗口的四个四分之一里相同，大约 4.9 奈特（nat），按通常的读法扩展已经成功，因为 4K 之外没有任何东西变差。但有两件事不对。在它自己的窗口里，未改动的模型以每个词元大约 3.5 奈特预测这些书，这个数由下面全部方案的表打印出来，因此曲线是平的，却处在比先前差 1.4 奈特的水平上。并且在未改动的模型于短间隔上五次里找到四个值的地方，重新缩放后的那个大约五次里找到一次。因此 8K 到 16K 之前的失败对距离什么都不说。不训练的插值已经在每一个距离上毁掉了复制，而一条损失曲线可以在模型被降到的任何水平上保持平坦。

## 不训练的扩展（Extension without Training）

旋转位置编码（rotary position embedding, RoPE，:numref:`subsec_pos-rope`）把宽度为 $d_h$ 的一个注意力头（attention head）的查询（query）和键拆成 $d_h/2$ 对坐标，并在位置 $i$ 把第 $m$ 对旋转角 $i\omega_m$。频率 $\omega_m = 10000^{-2m/d_h}$ 从每个词元一弧度（radian）几何地下降到大约 $10^{-4}$。于是一个注意力得分（attention score）只通过角 $(i - j)\,\omega_m$ 依赖于位置 $i$ 和 $j$。

令 $T_0$ 为训练窗口，$T$ 为我们想要的窗口，$s = T/T_0$ 为*缩放*（scale）；这里 $T_0 = 4{,}096$ 且 $s = 4$。更长窗口的麻烦局限于慢的那些对。第 $m$ 对在训练窗口内转 $r_m = T_0\omega_m/2\pi$ 圈。一个快的对已经绕圆许多次，没有任何间隔能向它出示一个它没见过的角。一个 $r_m < 1$ 的对只见过一段弧，而长于 $T_0$ 的间隔把它带到那段弧之外。:numref:`subsec_pos-context-extension` 的三种方案，差别在于它们把哪些对放慢。

- *位置插值* :cite:`Chen.Wong.Chen.ea.2023` 把每一个频率除以 $s$。于是直到 $T$ 的所有间隔都产生训练中出现过的角。然而快的那些对也随其余一起被放慢，而它们正是把相邻词元区分开的那些。
- *NTK 感知缩放*（NTK-aware scaling）把底数从 $10000$ 抬到 $10000\,s^{d_h/(d_h-2)}$，这把 $\omega_m$ 乘以 $s^{-2m/(d_h-2)}$。最快的对不变，最慢的被除以 $s$，其余落在二者之间的一条几何曲线上。
- *YaRN* :cite:`Peng.Quesnelle.Fan.ea.2024` 按圈数逐对决定。在 $T_0$ 内转超过 32 圈的对保持其频率，转不到一圈的对被除以 $s$。对介于其间的那些对，一个权重 $\gamma_m$ 从 0 升到 1，在常见实现以及我们的实现里，对对下标（pair index）线性。

写成公式，YaRN 把频率换成

$$
\omega_m' = \omega_m \Bigl(1 - \gamma_m + \frac{\gamma_m}{s}\Bigr).
$$
:eqlabel:`eq_lm_lc_yarn`

$\gamma_m = 0$ 的对保持不动，$\gamma_m = 1$ 的对被插值。YaRN 还有第二部分。它把查询和键乘以 $0.1\ln s + 1$，因此每一个注意力 logit 按这个因子的平方增长，对 $s = 4$ 大约是 1.3，而 softmax 变得更尖。我们把这个因子称为*查询和键上的缩放*。它的作者通过在未经微调（fine-tuning）的模型上拟合得到这个公式，并把它与注意力的熵（entropy）联系起来。大概更长窗口里的一个查询面对更多的键，它的权重铺开，而更尖的 softmax 把它们重新收拢。这一解说是我们的，不是他们的，练习 :exref:`ex_lm_long_context-temperature` 问它能走多远。

对参考模型，这些对可以手算。它的头宽度为 $d_h = 64$，因此有 32 对，且 $\omega_m = 10000^{-m/32}$。对对下标求解 $T_0\omega_m/2\pi = r$ 得到

$$
m(r) = \frac{d_h}{2} \cdot \frac{\ln\bigl(T_0/(2\pi r)\bigr)}{\ln 10000},
$$

也就是 $m(32) = 10.5$ 且 $m(1) = 22.5$。第 0 到 10 对转超过 32 圈，保持不动；第 23 到 31 对转不到一圈，被插值；介于其间的十二对被混合。注意 $m(1)$ 在任何缩放之前对模型说了什么：它的 32 对里有 23 对在 4K 之内完成一圈，只有九对有可能遇到一个新角。

下面的函数返回每一种方案下的频率。它的参数 `L` 是训练窗口 $T_0$（在正文里，$L$ 计数块），`alpha` 和 `beta` 是界定斜坡（ramp）的圈数 1 和 32。

```{.python .input #long-context-rope-inv-freq}
%%tab pytorch
#@save
def rope_inv_freq(d_head, base=10000.0, scheme='none', s=1.0, L=4096,
                  alpha=1.0, beta=32.0):
    """RoPE frequencies of the d_head / 2 pairs for a window s times the
    trained length L: 'none' (the base frequencies), 'pi' (all divided by
    s), 'ntk' (the base raised by s^(d / (d - 2))), or 'yarn' (pairs that
    turn more than beta times within L kept, less than alpha times divided
    by s, a linear ramp over the pair index between)."""
    if scheme not in ('none', 'pi', 'ntk', 'yarn'):
        raise ValueError(f'unknown scheme {scheme!r}')
    if scheme == 'ntk':
        base = base * s ** (d_head / (d_head - 2))
    theta = 1.0 / base ** (torch.arange(0, d_head, 2, dtype=torch.float32,
                                        device='cpu') / d_head)
    if scheme == 'pi':
        return theta / s
    if scheme == 'yarn':  # the pair index m at which a pair turns r times
        m = lambda r: d_head * math.log(L / (2 * math.pi * r)) / (
            2 * math.log(base))
        ramp = ((torch.arange(d_head // 2) - m(beta))
                / (m(alpha) - m(beta))).clamp(0, 1)
        return theta * (ramp / s + 1 - ramp)
    return theta

#@save
def yarn_mscale(s):
    """YaRN's scale of queries and keys, 0.1 ln s + 1 (1 for s <= 1): the
    attention logits grow by its square, the softmax scale stays."""
    return 0.1 * math.log(s) + 1.0 if s > 1 else 1.0
```

下一个单元格对照我们刚刚导出的内容检查这个函数。在缩放 1 下，每一种方案都必须返回底数频率，插值必须是一次普通的除法，而 YaRN 必须给出 9 对被插值、12 对混合、11 对不动。最后一项检查把我们的频率与 Transformers 库的 YaRN 初始化相比较，后者除非被告知否则会把斜坡的两端舍入到整对。图显示每一对的 $\omega_m'/\omega_m$；代码把 $\omega$ 写成 $\theta$。

```{.python .input #long-context-scheme-checks}
%%tab pytorch
d_head, L_r2 = 64, 4096  # the reference model's head width and length
theta = d2l.rope_inv_freq(d_head)
same = max((d2l.rope_inv_freq(d_head, scheme=k, s=1) - theta).abs().max()
           for k in ('pi', 'ntk', 'yarn'))
print(f's = 1: max |Δ| {same:.1e}')
pi = d2l.rope_inv_freq(d_head, scheme='pi', s=4)
print(f'PI equals θ/s: {torch.equal(pi, theta / 4)}')
yarn = d2l.rope_inv_freq(d_head, scheme='yarn', s=4, L=L_r2)
ratio = yarn / theta
pairs = [int(m.sum()) for m in (ratio == 1 / 4, (ratio > 1 / 4) & (ratio < 1),
                                ratio == 1)]
print('YaRN pairs: {} interpolated, {} blended, {} untouched'.format(*pairs))
print(f'yarn_mscale(4) = {d2l.yarn_mscale(4):.4f}')
hf, _ = d2l.transformers_yarn(d_head, s=4, L=L_r2, truncate=False)
rounded, _ = d2l.transformers_yarn(d_head, s=4, L=L_r2, truncate=True)
print(f'vs Transformers (truncate=False): {(yarn - hf).abs().max():.1e}; '
      f'truncate=True differs by {(yarn - rounded).abs().max():.1e}')
assert same < 1e-6 and (yarn - hf).abs().max() < 1e-6  # as derived
assert torch.equal(pi, theta / 4) and pairs == [9, 12, 11]
ntk = d2l.rope_inv_freq(d_head, scheme='ntk', s=4)
d2l.plot(torch.arange(d_head // 2), [pi / theta, ntk / theta, ratio],
         'pair index m', 'θ′ / θ', legend=['PI', 'NTK', 'YaRN'],
         ylim=(0, 1.05), figsize=(4, 2.5))
```

全部检查通过，查询和键上的缩放是 1.14。图把三种方案并排显示。PI 是四分之一处的水平线，YaRN 是从一降到四分之一的斜坡。NTK 感知缩放走在它们之间，并且在两端都略有不对。它放慢了本不需要改变的快对，并且把第 23 到 30 对压缩得少于 $s$，使得它们仍离开其训练弧，第 23 对离开 43%（练习 :exref:`ex_lm_long_context-pairs`）。

实践中有两条警告。方案和缩放是模型的一部分。一个用一种方案扩展、却用另一种方案服务的检查点（checkpoint），会计算它从未训练过的角，这就是本节的检查点把二者都存进其配置的原因。并且查询和键上的缩放必须进入一次：一个同时还降低 softmax 温度（temperature）的实现会锐化两次。

到目前为止我们只改变了模型看见哪些角。模型用它们做什么，是训练和测量的事，二者都需要一些准备。

## 调度与数据（Schedule and Data）

### 长度的代价（The Cost of Length）

更长的窗口每个词元代价更高。:numref:`sec_lm_reference_model` 把每个词元的训练浮点运算（FLOP）计为

$$
F(T) = 6N_{\textrm{mm}} + 12LHd_hT,
$$

其中 $N_{\textrm{mm}}$ 是做乘法的矩阵里的权重数目，第二项计数 $L$ 个块、每个块 $H$ 个宽度 $d_h$ 的头的注意力得分。第一项不依赖于窗口，第二项与它成比例增长。我们把 $a(T) = 12LHd_hT/F(T)$ 写成代价的*注意力份额*（attention share）。下一个单元格对参考模型在 4K、8K 和 16K 上求值 $F$ 和 $a$。

```{.python .input #long-context-attention-share}
%%tab pytorch
arch, lengths = d2l.r2_config('r2').arch, (4096, 8192, 16_384)
F_mm = d2l.flops_per_token(arch)  # the weight matrices, no attention scores
cost = {T: d2l.flops_per_token(arch, T) for T in lengths}  # dense scores
half = {T: d2l.flops_per_token(arch, T, causal_half=True) for T in lengths}
flops = ' / '.join(f'{cost[T] / 1e9:.2f}' for T in lengths)
share = ' / '.join(f'{1 - F_mm / cost[T]:.2f}' for T in lengths)
share_half = ' / '.join(f'{1 - F_mm / half[T]:.2f}' for T in lengths)
print(f'F, dense attention: {flops} GFLOP per token at 4K / 8K / 16K')
print(f'attention share: {share} (causal half: {share_half})')
stage, total = 40e6, 100e6  # tokens at 8K, all tokens of the arm
saving = stage * (cost[8192] - cost[16_384]) / (total * cost[16_384])
print(f'{stage / 1e6:.0f}M of {total / 1e6:.0f}M tokens at 8K: '
      f"{saving:+.0%} of the arm's compute")
ratio = d2l.flop_counter_per_token(arch, 16_384) / cost[16_384]
print(f'FlopCounterMode at 16K (dense scores as well): ratio {ratio:.3f}')
assert abs(ratio - 1) < 0.03  # the count agrees with the profiler
print('16K windows, no document mask: '
      f'×{cost[16_384] / cost[4096]:.2f} the FLOPs of 4K windows')
```

4K 窗口里的一个词元花费 1.51 GFLOP，其中略不到一半用于注意力得分。在 16K 窗口里它花费 3.55 GFLOP，是前者的 2.35 倍，其中四分之三是得分。括号里的数字是一个跳过得分矩阵被掩码上半部分的计算核（kernel）的份额。我们保持完整矩阵的约定，剖析器（profiler）与公式一致，因为它计数同样的乘积。

第一个后果是一种调度（schedule）。8K 处的一个词元花费 2.19 GFLOP，因此一次在移到 16K 之前把其一亿个词元中的四千万个花在 8K 上的运行，节省其计算（compute）的 $0.4\,(1 - 2.19/3.55) = 15\%$。生产配方以这样的阶段加长窗口。最大的 Llama 3 模型用六个这样的阶段从 8K 走到 128K，并且每当短上下文评测已经恢复、并且一项针测试在新长度上被解开时就往前走 :cite:`Grattafiori.Dubey.Jauhri.ea.2024`。8K 上的一个阶段是否也改变结果、而不只是代价，是我们在下面测量的事情之一。

### 带长程依赖的数据（Data with Long-Range Dependencies）

第二个后果关乎什么填满窗口。一个计算整张得分矩阵的计算核，正如我们的计数所假定的，对 16K 窗口的每一个词元都收取 2.35 这个因子，无论窗口里装着什么。考虑若我们从参考语料打包（pack）它，它会装着什么。那里的平均文档大约有一千个词元（:numref:`sec_lm_data_path`；六百的中位数更小，因为有几页非常长）。因此一个窗口持有大约十六篇文档，并且在文档掩码（document mask）之下它们谁也看不见谁。这样一个窗口是首尾相接铺开的十六个短例子。它不含比一篇文档更长的依赖，并且对距离什么都不教，而每个词元的代价超过两倍。没有掩码时，词元确实跨文档注意，而它们在那里找到的是无关文本。

于是一个长窗口需要长文档，我们取书和长科学论文。单有长文档也不是答案。:citet:`Gao.Wettig.Yen.ea.2025` 把一个 80 亿参数的模型扩展到长窗口，发现只在长文档上训练伤害了它在长上下文任务上的得分。大约 40% 短数据的混合最好，并且掩码一个窗口内文档之间的注意力也有帮助。我们的运行把一半长文档与一半回放（replay）混合，回放就是 :numref:`sec_lm_continued_pretraining` 放进一次继续运行的那份旧文本份额。这里它由短文档组成，是模型训练时所见那类的新鲜页面，在文档掩码下打包。两半由该节带随机种子（seed）的混合抽取，因此单个批量（batch）的份额在一半附近波动，而一次恢复的运行读到它本会读到的东西。回放让短上下文技能留在训练里，同时长的那一半教新的长度。

## 上下文的三项测量（Three Measurements of Context）

为什么一项测量不够？损失是对全部词元的平均，而一段文本的大多数词元可以从其紧邻的周围预测出来。:citet:`Sun.Krishna.Mattarella-Micke.ea.2021` 给长程语言模型超过 2,000 个词元的上下文，发现这只改善了一小部分词元的预测，主要是那些可以从远处文本复制的词元。因此对全部词元的平均，对距离的使用是一件钝器。上面引用的数据混合研究从另一侧说出同一点：当其作者抬高长文档的份额时，书上的困惑度（perplexity）持续改善，而只用长文档时，长上下文任务上的得分下降。因此我们给损失加上两项更锋利的测量。一项分离出远处文本对其要紧的那些词元。另一项植入远处的依赖本身，我们从它开始，因为开篇已经用过它。

### 按间隔的针回忆（Needle Recall by Gap）

一根*针*（needle）是一行 `key value`，由两个常见词组成，每个都是单个词元，插入一本留出（held-out）的书的一处换行。一个窗口接收八根针。窗口之后是查询，一处换行后跟其中一个键，答案是下一个词元。

我们比较模型对窗口里八个值的得分，并把正确的值胜出的查询份额称为*回忆*（recall）。一次猜测以概率 1/8 为对。一个窗口的任何键或值都不出现在其文本里，因此每个查询有一个正确答案。

关心的量是*间隔*（gap），从查询回到值的词元数。间隔在 32 个词元与几乎整个窗口之间按对数均匀抽取，我们按间隔的倍频程箱（octave bin）报告回忆：32 到 64 个词元、64 到 128，如此直到窗口。

为什么按间隔索引，而针测试通常报告窗口长度以及针在其中的深度？因为间隔是注意力必须跨越的东西。查询之前 200 个词元的一个值，在 4K 窗口里与在 16K 窗口里提出同一项任务，而间隔的箱把不同窗口的模型放在同一条轴上。这项任务是 RULER :cite:`Hsieh.Sun.Kriman.ea.2024` 为测量上下文而汇集的合成任务家族里最容易的成员：一步字面复制。一个在某个间隔上失败的模型，对那个距离没有主张。一个通过的模型表明它能复制，仅此而已。

```{.python .input #long-context-recall-task}
%%tab pytorch
#@save
def needle_windows(tokenizer, L, n, seed=0, n_needles=8):
    """n needle windows of L tokens: test-book text with n_needles lines
    '<key> <value>' inserted after line breaks. The prefix holds the first
    L - 2 tokens; the query of needle j is '\\n<key j>' at positions L - 2
    and L - 1, its answer value j. A needle's gap runs from its value to
    the query (L - 1), log-uniform in (32, L - 64]. Returns
    Needles(prefix (n, L - 2), keys (n, k), values (n, k), gaps (n, k), nl)."""
    nl, = d2l._encode(tokenizer, '\n')
    key_pool, value_pool = d2l.needle_pools(tokenizer)
    text = d2l.test_books(n, L - 3 - 3 * n_needles, seed, tokenizer)
    ends, out = d2l._line_ends(tokenizer), ([], [], [], [])
    for i, t in enumerate(text):
        g = torch.Generator().manual_seed(seed * 1_000_003 + L * 1009 + i)
        gaps, at = d2l._needle_slots(ends[t], L, n_needles, g)
        words = d2l._text_words(tokenizer, t)
        keys = d2l._needle_pick(key_pool, words, t, n_needles, g)
        values = d2l._needle_pick(value_pool, words, t, n_needles, g)
        lines = torch.tensor([[k, v, nl] for (_, k), (_, v) in
                              zip(keys, values)])
        parts, prev = [], 0
        for j, a in enumerate(at.tolist()):  # after text token a
            parts += [t[prev:a + 1], lines[j]]
            prev = a + 1
        for x, v in zip(out, (torch.cat(parts + [t[prev:]]), lines[:, 0],
                              lines[:, 1], gaps)):
            x.append(v)
    return d2l.Needles(*map(torch.stack, out), nl)
```

在测量任何模型之前，先测试探针本身。一个查找被查询键的最近一次更早出现、并复制其后词元的*神谕*（oracle），必须在每一个长度上都得 100%。两个池里的每一个词，在窗口使用它的形式下都必须是单个词元。任何键或值都不得出现在其窗口的文本里，并且每一根针都必须坐在其间隔所说的地方，并且是窗口里同类中唯一的一根。这四项就是输出所称的试点检查。最后，倍频程箱必须划分这些查询。

```{.python .input #long-context-task-checks}
%%tab pytorch
nd = {n: d2l.needle_windows(tok, n, 20) for n in (4096, 16_384)}
w, (keys, values) = nd[16_384], d2l.needle_pools(tok)
print(f'window: {w.prefix.shape[1] + 2:,} tokens, {w.keys.shape[1]} '
      f'needles, gaps {int(w.gaps.min()):,} to {int(w.gaps.max()):,}; '
      f'{len(keys):,} keys, {len(values):,} values')
oracle = {}
for length, w in nd.items():
    checks = d2l.needle_diagnostics(tok, w)
    assert all(checks.values()), checks  # the pilot's checks of a miss
    rec = d2l.needle_oracle(w)
    assert d2l.recall_by_gap(rec, length)['n'].sum() == len(rec)  # bins
    oracle[length] = rec['correct'].mean()
print('oracle copier: ' + ', '.join(f'{h:.0%}' for h in oracle.values())
      + ' at 4K, 16K; the pilot checks hold at both')
```

在二十个 16K 窗口上，间隔从 34 到 16,000 个词元，针从 359 个键和 1,829 个值中抽取，神谕从未出错。

一个探针仍可能因与上下文无关的原因失败。假定我们把每一根针写成一个句子，“The value of amber anchor is 48213.”，并用 “The value of amber anchor is” 来问。这看起来更自然，但它问两件事：找到一个由两个词组成的键，然后复现一个长达若干词元的数。下一张表在同样的 200 个 1K 词元的书窗口上，把这个模板与我们的一步针对照（列 `one-hop`），这些窗口短到落在其中每一个模型的训练窗口之内。各行是神谕、小型预设（small preset）的 2,500 万参数模型（`t1`）、参考模型（`r2`），以及 Qwen3-0.6B-Base，即 :numref:`sec_lm_continued_pretraining` 继续训练过的那个已发布基座模型。最后一列是两种格式之间的差，按题目配对。

```{.python .input #long-context-format-table}
%%tab pytorch
probe = d2l.lc_probe_runs(t1_steps=(509, 1017, 1526),
                          r2_steps=(500, 1000, 2000, 3000, 4000, 6000))
d2l.show_lc_format(probe)
```

本章的两个模型在模板上失败：参考模型以猜测率作答，小模型低于它。（低于是可能的：被查询的那一行坐在窗口中间，因此一个返回最近一行的值的模型，正如小模型大概所做的，几乎总是错的。）在一步针上，同样的模型、在同样的窗口上，大约十次里对七次和大约十次里对四次。Qwen3-0.6B-Base 几乎总是解开两种格式，因此模板是可解的。它对我们这种大小的模型太难，原因在格式。若我们用了它，我们会报告参考模型在 500 个词元之前什么都检索不到，而这是假的。一个探针同时测量格式的技能和距离的技能，而格式应当容易到只剩下距离。

我们现在问一个模型复制到多远。下面的图显示 :numref:`sec_lm_reference_model` 两次运行的检查点上回忆对照间隔，各自在其训练长度上：小型预设在 1K，参考模型在 4K。为了用一个数概括这样一条曲线，我们把一个模型的*触及距离*（reach）定义为最大的那个倍频程箱的上沿，直到该箱每一个箱的 95% Wilson 下界都至少为 0.5。一个更弱的阈值给出第二个数：回忆*可检测到*（detectable to）最大的那个箱，直到该箱每一个下界都超过 0.25，即猜测率的两倍。两个阈值都是本节的约定，在运行之前固定。图的点线标出它们，虚线标出猜测率。

```{.python .input #long-context-reach-train}
%%tab pytorch
d2l.show_reach_train(probe)
```

复制出现得早而且突然。在第 509 步，小模型对每一个间隔都处在猜测率，在第 1,017 步它在最短间隔上十次里找到六个值。参考模型在第 500 步五次里找到一个值，已经高于随机，到第 1,000 步十次里找到七个。这大概是归纳头（induction head）的形成，即 :numref:`sec_what-attention-computes` 的两层回路，它找到当前词元的一次更早出现，并复制其后跟随的东西。我们没有打开检查点去寻找这条回路，但 :citet:`Olsson.Elhage.Nanda.ea.2022` 在训练早期观察到同样的突然起始。两次运行不足以成为关于步数或词元数的一条定律，我们也不主张任何一条。

触及距离是另一回事。一旦复制存在，它向更长间隔延伸得很慢。在第 1,000 步与第 6,000 步之间，参考模型在 256 到 1K 个词元之前的回忆上升 0.1，而其触及距离在连续四个检查点上是 1,024 个词元，只在最后一个才是 2,048。即便那时，它自己窗口的远半边也够不着，正如开篇所示。一个可能的原因是数据：在文档掩码之下，一个词元只能从它自己的文档复制，而参考语料里很少有文档在 2K 个词元之前提供任何东西。

这个数本身是脆弱的。参考模型在 1K 到 2K 之前的回忆接近一半，而阈值就坐在那里。因此它的触及距离在这里所用的 500 个窗口上读出 2,048，在后面一张表的 250 个窗口上读出 1,024。触及距离概括一条曲线。当必须比较两个模型时，我们比较它们在同一批查询上的回忆。

### 按位置的损失与长上下文增益（Loss by Position and the Long-Context Gain）

另外两项测量使用自然文本。*按位置的损失*（loss by position）是一个桶（bucket）的各位置上平均的下一词元损失，这里是一个 16K 窗口的四个四分之一。一本书之内的位置并不独立，因此它的区间重采样整个窗口。

*长上下文增益*（long-context gain）分离出 Sun 等人所指的那些词元。取一个稀有词，我们指的是落在最频繁的 2,000 个之外、并且拼出一个三个或更多字母的词的词元，并假定它先前在窗口里出现过，在 256 个词元之前更远处。给它打两次分：一次给它之前的整个窗口，一次给一段不含更早出现的短上下文。对短上下文，我们以 128 为步长滑动一个 256 个词元的窗口，使得每个词元看见它最后的 128 到 256 个词元。增益是第二个损失减去第一个，在这样的词元上按间隔的箱取平均。当模型因为拥有整个窗口而把重复的词预测得更好时，它为正。

```{.python .input #long-context-measures}
%%tab pytorch
#@save
def nll_by_position(model, windows, edges, ctx=None):
    """Mean next-token loss (nats) of windows (n, T + 1) in each position
    bucket [edges[k], edges[k + 1]), with a 95% interval from resampling
    whole windows: DataFrame(bucket, nll, lo, hi)."""
    nll = d2l.window_nlls(model, windows, ctx).double()  # (n, T)
    rows = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        part = nll[:, lo:hi]
        rows.append((d2l.bucket_name(lo, hi), *d2l.window_ci(
            part.sum(1), torch.full((len(part),), float(hi - lo)))))
    return pd.DataFrame(rows, columns=['bucket', 'nll', 'lo', 'hi'])

#@save
def long_context_gain(model, windows, short_len, long_len, min_gap,
                      rare_ids, edges):
    """Loss drop (nats) from seeing the whole window of long_len tokens
    instead of the last short_len / 2 to short_len tokens, on rare tokens
    whose previous occurrence lies at least min_gap back, per gap bucket
    (edges[k], edges[k + 1]]: DataFrame(bucket, gain, lo, hi, n)."""
    windows = torch.as_tensor(windows)[:, :long_len + 1]
    gain = (d2l.sliding_nlls(model, windows, short_len)
            - d2l.window_nlls(model, windows))
    gap = d2l.repeat_gaps(windows, rare_ids)  # 0: no earlier occurrence
    pairs = list(zip(edges[:-1], edges[1:]))
    sums, counts = d2l.gain_sums(gain, gap, pairs, min_gap)
    rows = [(d2l.bucket_name(lo, hi), *d2l.window_ci(sums[:, k],
                                                     counts[:, k]),
             int(counts[:, k].sum())) for k, (lo, hi) in enumerate(pairs)]
    return pd.DataFrame(rows, columns=['bucket', 'gain', 'lo', 'hi', 'n'])
```

两个函数都在已知答案的情形上检查。桶均值必须平均到整个窗口上的损失。对增益，我们构建一个来自词表（vocabulary）$V = 2{,}048$ 的 1,024 个互不相同的随机词元的序列（sequence），后面再跟同样的词元。一个会复制的模型，作为神谕的归纳头，应当在后一半上获得 $\ln V = 7.62$ 奈特，因为没有前一半时，那里的每一个词元都是 $V$ 个等可能之一。一个忽略其上下文的模型应当什么都得不到。

```{.python .input #long-context-measure-checks}
%%tab pytorch
edges = range(0, s * L + 1, L)
parts = d2l.nll_by_position(model, books[:4], edges)
whole = d2l.nll_by_position(model, books[:4], [0, s * L])
gap = abs(parts['nll'].mean() - whole['nll'][0])
print(f'bucket means average to the total: |Δ| {gap:.1e}')
assert gap < 1e-6
V, T, short = 2048, 2048, 256  # vocabulary, window, short context
torch.manual_seed(0)
x = torch.stack([torch.randperm(V)[:T // 2] for _ in range(8)])
repeat = torch.cat([x, x, x[:, :1]], 1)  # every token again T / 2 later
gain = {name: d2l.long_context_gain(
            m, repeat, short_len=short, long_len=T, min_gap=short,
            rare_ids=torch.arange(V), edges=[short, T])['gain'][0]
        for name, m in (('oracle', d2l.CopyOracle(V)),
                        ('unigram', d2l.UnigramModel(V)))}
print(f'long-context gain: oracle {gain["oracle"]:+.2f} nats, '
      f'unigram {gain["unigram"]:.3f}')
assert gain['oracle'] > 0.99 * math.log(V) and abs(gain['unigram']) < 1e-3
```

### 不训练的基线（The Baseline without Training）

在我们能测量任何东西之前，我们需要文本，下一张表列出它。前三行是我们上面要求的训练混合。它的长的一半由 PG-19 文集 :cite:`Rae.Potapenko.Jayakumar.ea.2019` 的 456 本书组成，公有领域文本，中位长度 80,000 个词元，以及 peS2o 语料中至少 8K 个词元的 858 篇科学论文。短回放由与参考语料同一来源的网页组成，参考运行一本都没有读过。最后一行持有 PG-19 的另外一百本书，没有任何运行读取它们。本节里书上的每一次损失和每一次针测量，都从它们以带随机种子的随机偏移切出窗口，对共享参考分词器（tokenizer）的每一个模型都相同。

```{.python .input #long-context-data}
%%tab pytorch
long = d2l.long_data('t2')
print(long.table.to_string(index=False, formatters={
    'documents': '{:,}'.format, 'tokens': '{:,}'.format,
    'median length': '{:,.0f}'.format}))
```

我们现在可以完成开篇的实验：每一种方案在缩放 4 下、不训练，在 64 个损失窗口和 250 个 16K 词元的针窗口上。表向每一种方案问两件事。损失是否从窗口的第一个四分之一到最后一个保持水平？模型是否仍跨越一个短间隔复制，128 到 256 个词元？行 `none` 在完全没有缩放的情况下让模型跑出其窗口，最后一行是没有其查询和键上缩放的 YaRN。`±` 之后的条目是 95% 区间的半宽。

```{.python .input #long-context-zeroshot}
%%tab pytorch
SCHEMES = {'none': dict(scheme='none', s=4), 'PI': dict(scheme='pi', s=4),
           'NTK': dict(scheme='ntk', s=4), 'YaRN': dict(scheme='yarn', s=4),
           'YaRN, mscale 1': dict(scheme='yarn', s=4, mscale=1.0)}
zs = d2l.lc_zeroshot('r2', schemes=SCHEMES, lengths=(4096, 16_384))
d2l.show_lc_zeroshot(zs)
```

没有缩放时，模型到窗口的最后一个四分之一丢掉 2.6 奈特。它也不再跨越一个短间隔复制，尽管 RoPE 是相对的，并且 200 个词元的间隔在位置 16K 看起来与在位置 300 相同。改变了的大概是更远处的 12K 个词元，它们的键现在以慢对从未见过的角竞争注意力。PI 使损失变平，在模型曾有 3.55 的地方是 4.9 奈特，并且什么都检索不到，正如开篇。NTK 感知缩放保持第一个四分之一的损失，到最后一个丢掉三分之一奈特，正如人们对一种让某些对离开其弧的方案所预期的，并且它也不复制。

YaRN 属于另一类。它的损失平坦在 3.59，与未缩放模型在其自己窗口里相差不到 0.04 奈特，并且它在短间隔上五次里找到四个值。4K 上的未缩放模型也如此，这是表下那一行里的对照。最后两行在同样的窗口和查询上把 YaRN 与其他方案相比较。它们的回忆取自 32 到 512 个词元的全部间隔，从这里起我们称之为*近回忆*（near recall）。它们确认了次序：在近回忆上以很大差距，在损失上对照 PI 超过一奈特，对照 NTK 感知缩放以已分辨的 0.03 奈特。并且查询和键上的缩放不是细节：没有它，短间隔上的回忆从 0.81 降到 0.55，触及距离降到零。

最后一列装着这张表的意外。YaRN 的触及距离是 8,192 个词元，而同一模型在没有缩放时在其窗口之内触及 1,024。一次什么都不训练的重新缩放，怎么能加长一个模型复制所跨越的距离？

这里有一种与数字相符的解读。YaRN 把九个最慢对的角除以四，因此 6K 个词元的间隔向它们出示训练中 1.5K 的间隔所出示的角。快对在任一间隔上都已经转了许多次，并不比先前更好地区分二者。对慢对来说，文本已经移近了四倍。未缩放模型大约找到 1K 到 2K 之前一半的值，并在 2K 到 4K 之前失败。不训练的 YaRN 在 4K 到 8K 之前找到三个里的两个，这是表省略的一个倍频程，并在 8K 到 16K 之前失败。它的曲线看起来像原来的被拉伸了四倍，并且若有什么不同，还略微抬高。

频率不是全部解释。表的最后一行有同样的频率而没有查询和键上的缩放，其触及距离为零。因此我们松松地持有这一解读。若它是对的，缩放把一个模型已有的范围移到更长的间隔，并且不创造任何范围。它也与我们关于数据所说的相接：慢对从未学会在大角上复制，因为很少有文档要求它们这样做，而 YaRN 借给它们它们确实学会了的那些角。练习 :exref:`ex_lm_long_context-scale-reach` 在其他缩放上测试这一解读。

## 训练过的实验臂（The Trained Arms）

### 长度调度（The Length Schedule）

我们现在训练。有三个实验臂（arm），只在窗口如何被扩展上不同的运行。每一个都从参考运行的最终检查点出发，并读取 1 亿个词元，大约是模型先前读过的 3%。两个实验臂从第一步起就在 16K 上训练，一个用 PI，一个用 YaRN。第三个是渐进 YaRN 实验臂，它在缩放 2 下于 8K 读取其最初的 4,000 万个词元，其余在缩放 4 下于 16K。

配方从情形得出。模型已经训练过，因此学习率（learning rate）很低：$10^{-4}$，参考运行峰值的六分之一，在 20 步预热（warmup）之后保持恒定，并在最后 15% 的步上线性衰减到零。优化器（optimizer）以新的矩出发，因为一个检查点持有权重而没有优化器状态，而预热正是这样一种冷启动所需要的（:numref:`sec_lm_continued_pretraining`）。一个批量持有 262,144 个词元，十六个 16K 窗口，平均一半来自长文档、一半来自回放。PI 和 YaRN 用数据顺序的三个随机种子运行，渐进实验臂用一个。

```{.python .input #long-context-schedule}
%%tab pytorch
ARMS = {  # stages: (window T, RoPE scale s, share of the tokens)
    'PI': dict(scheme='pi', stages=((16_384, 4, 1.0),), seeds=(0, 1, 2)),
    'YaRN': dict(scheme='yarn', stages=((16_384, 4, 1.0),), seeds=(0, 1, 2)),
    'YaRN-prog': dict(scheme='yarn', stages=((8_192, 2, 0.4),
                                             (16_384, 4, 0.6)), seeds=(0,))}
TOKENS = 100_000_000
print(f'{"arm":<10} {"stage 1":<20} {"stage 2":<20} {"tokens":<7} seeds')
for arm, a in ARMS.items():
    stages = [f'{T // 1024}K × {share * TOKENS / 1e6:.0f}M, s = {sc}'
              for T, sc, share in a['stages']] + ['-']
    print(f'{arm:<10} {stages[0]:<20} {stages[1]:<20} '
          f'{TOKENS / 1e6:<7.0f} {len(a["seeds"])}')
```

### 16K 上的三个实验臂（Three Arms at 16K）

下一张表每个实验臂一行，对其随机种子取平均。它很宽，因此让我们先说本节的问题坐在它的哪里：在中间那一列，`16K − 4K ctx`。4K 之外的词元有帮助吗？这一列取每个窗口后一半里的目标，并给它们打两次分，一次给整个窗口，一次给更少。较短的上下文是一个以 2K 为步长滑动的 4K 窗口，使得每个目标只看见它最后的 2K 到 4K 个词元。这一列打印第一个损失减去第二个，负值意味着更远处的上下文有帮助。其余各列我们边读边解释。

有两行充当参照。行 `base` 是用 PI 在不训练的情况下缩放的参考模型，带有未缩放模型的验证损失（validation loss）。Qwen3-0.6B-Base，其作者在 32K 的窗口上训练它 :cite:`Yang.Li.Yang.ea.2025`，只有回忆，因为它的损失是在另一个分词器的词元里。

```{.python .input #long-context-arms}
%%tab pytorch
lc = d2l.lc_arms(ARMS, base='r2', tokens=TOKENS, seq_len=16_384,
                 batch_tokens=262_144, peak_lr=1e-4, warmup=20,
                 decay_frac=0.15, long_share=0.5)
d2l.show_lc_table(lc)
d2l.plot_lc_train(lc.logs)
```

让我们依次取这些测量，从损失开始。我们先跳过第一列，即旧窗口之内的验证损失，直到我们问扩展付出了什么。列 `NLL 12-16K` 是测试书的 16K 窗口最后一个四分之一里的负对数似然（negative log-likelihood, NLL）。三个实验臂都在那里结束于 3.15 与 3.17 奈特之间，而 PI 曾从 4.9 开始，YaRN 从 3.6。这低于未缩放模型在其自己窗口里的 3.55，我们不应当把这个差别记在长度头上。实验臂在此期间已经读过五千万个长文档词元，其中大多数是书。它们在窗口第一个四分之一里的损失——那里完全不需要长上下文——也已经降到大约 3.2。

分离出长度的那一列，就是我们单独指出的那一列。最后 2K 到 4K 个词元之外的上下文现在把损失降低 0.02 奈特，而在不训练的模型那一行里，它把损失抬高大约同样多。符号已经翻转，区间远离零。效应很小。

回忆把方案分开。列 `near` 是近回忆，YaRN 保持它训练之前在短间隔上大约 0.8 的回忆，而 PI 已经从随机走回了大部分路程，到 0.67。列 `far` 是*远回忆*（far recall），即 4K 到 16K 全部间隔上的回忆，那里每一个实验臂大约四次里找到一个值，是猜测率的两倍。这个平均覆盖两个并不相同的倍频程，如下面的曲线将显示：实验臂在 4K 到 8K 之前大约五次里找到两个值，并且在 8K 之外处在猜测率。

最后两列用阈值说出同样的事。PI 的触及距离是 512 个词元，YaRN 是 4,096，并且每一个实验臂的回忆都可检测到 8,192 个词元，再远就没有了。Qwen3-0.6B-Base 在 4K 之外四次里找到三个值，其触及距离是整个窗口。于是探针在 16K 上是可解的。我们扩展后的模型并不解开它。

表下那一行把渐进实验臂与一次到位的 YaRN 在各自的随机种子 0 上相比较，二者无法区分。在损失上、在近回忆上和在远回忆上，配对差至多为 0.01，区间包含零。图显示每个实验臂第一个随机种子的训练损失，并在渐进实验臂切换到 16K 的地方有一条点线。它的曲线从第一步起就与一次到位 YaRN 的曲线重合，切换处没有什么可看。8K 上的阶段节省了 15% 的计算，而我们测不到任何代价，每个实验臂一个随机种子。两个触及距离，2,048 和 4,096，看起来像一个差别，其实不是：它们是两条曲线的阈值化读数，而配对比较无法把它们分开。

训练曲线也显示 PI 付出什么。它开始时高出 YaRN 远超过一奈特，需要大约 3,000 万个词元才降到它，即便那时曲线之间仍留着一条细缝。在运行结束时，表显示 PI 在测试书上落后 0.02 奈特。

接下来的两个面板显示两项损失测量。左边是三个训练过的实验臂以及两种不训练方案的按位置的损失。右边是每个窗口后一半里的目标的损失，作为它们被给予的上下文的函数。$c$ 个词元的上下文仍是一个以其长度一半滑动的窗口，使得每个目标看见它最后的 $c/2$ 到 $c$ 个词元，曲线相对于它在 $c = 256$ 处的值画出。它的单位是每字节比特（bits per byte）（:numref:`subsec_lm_bpb`），使得带有自己分词器的 Qwen3-0.6B-Base 可以画在同一面板里。一个接受上下文却不用它的模型，在右边给出一条平线。图例里*零样本*（zero-shot）意味着不训练，它有右边面板的颜色。在左边面板里，模型最好按其水平区分：训练过的实验臂位于 3.2 奈特附近，不训练的 YaRN 在 3.6 附近，不训练的 PI 在 4.9 附近。

```{.python .input #long-context-position}
%%tab pytorch
d2l.show_lc_loss(lc)
```

在左边，每一条曲线都水平，或随位置略微下降。这些模型无论训练与否，在新位置本身上都没有麻烦，它们在水平上不同。在右边，不训练的 PI 是唯一一个更多上下文反而更差的模型。不训练的 YaRN 至少与训练过的实验臂一样多地从上下文的最初 4K 个词元获利，然后略微上翘，而训练过的实验臂的曲线一直下降到完整窗口。最后那一步，从 4K 到整个窗口，是在 16K 上训练所加上的。上下文所给的大部分，它在最初一千个词元之内就给出。Qwen3-0.6B-Base 在每一个长度上都获得更多，带一点保留：PG-19 的书是公开的，并且大概在它的训练数据之中，这美化了它的损失。它的针回忆不受影响，因为针是随机的。

### 训练前后的检索（Retrieval before and after Training）

我们转向回忆对照间隔，并带着一个问题。未缩放模型在其窗口的最后一个倍频程、2K 到 4K 之前，丢掉了它的回忆。扩展是去掉了那次坍塌，还是只把它移到了新窗口的最后一个倍频程？左边面板显示 16K 上的实验臂，右边面板显示同样的模型在 4K 的旧窗口之内，带 Wilson 带。名为 `base` 的曲线在左边是不训练的 PI，在右边是未缩放模型，灰色曲线是 Qwen3-0.6B-Base。单元格还包含作为函数的触及距离定义，并打印每个实验臂在随机种子 0 上的触及距离。

```{.python .input #long-context-recall-grid}
%%tab pytorch
#@save
def reach(bins, lo=0.5, strict=False):
    """The upper edge of the largest octave bin of gap up to which every
    bin's lower 95% Wilson bound is at least lo (above lo if strict); 0
    when the first bin fails."""
    b = bins.sort_values('gap_lo')
    ok = (b['lo'] > lo if strict else b['lo'] >= lo).to_numpy()
    k = len(ok) if ok.all() else int(ok.argmin())  # bins that pass
    return int(b['gap_hi'].iloc[k - 1]) if k else 0

d2l.show_lc_recall(lc, reach)
```

在 16K 上，两个 YaRN 实验臂彼此叠在一起。它们在直到 256 个词元的间隔上五次里找到四个以上的值，在 512 到 2K 之间大约五次里三个，在 4K 到 8K 之间大约五次里两个。8K 之外它们回到猜测率。PI 大约低十分之一，直到曲线在 4K 与 8K 之间几乎相遇。因此对我们问题的回答是，坍塌已经移动。它曾坐在 4K 窗口的最后一个倍频程，现在坐在 16K 窗口的最后一个倍频程。Qwen3-0.6B-Base 表明它根本不必在那里。这个模型从最短间隔上的 0.99 降到最长间隔上的四分之三，因此一个比我们大四倍、由其作者给予一个长上下文阶段的模型，跨越整个窗口。

右边面板显示扩展在旧窗口之内做了什么。在 4K 上，未缩放模型在其最后一个倍频程坍塌，扩展后的模型则不然。打印出的差，`far − base top octave`，给这一点一个数。它们比较不同类的东西：一个实验臂的远回忆，即它在 16K 上最后两个倍频程的均值，被对照未缩放模型在其 4K 窗口唯一一个最后倍频程里的回忆。每个实验臂在 4K 之外找到的，比未缩放模型在 2K 到 4K 之前找到的多 7 到 9 个百分点。

我们不应当把这项改善记在训练头上。不训练的 YaRN 已经在 4K 窗口里于 2K 到 4K 之前找到大约十个值里的七个，而训练过的实验臂在右边面板里的曲线结束在那之下。因此要紧的比较是实验臂表做不到的那一个，因为它的 `base` 行是最弱的基线（baseline），不训练的 PI。让我们把训练过的 YaRN 实验臂对照不训练的 YaRN。

训练之前，YaRN 在 4K 到 8K 之前大约找到三个值里的两个，其触及距离是 8,192 个词元。经过 1 亿个词元的训练之后，上面的曲线在那个倍频程里显示大约五次里两个，触及距离是 4,096。训练改善了表里的每一个损失，并且它拿走了重新缩放后的模型先前在一个距离上的一部分检索。在我们自己的模型里，检索得最远的那个，是我们没有训练的那个。

我们警告过不要比较两个触及距离，因此让我们把这一对弄确实。不训练的模型的 250 个窗口，是每个训练过的随机种子被打分的 500 个里的前 250 个，因此它回答过的每一个查询，也都交给了训练过的实验臂。更大的样本偏向训练过的实验臂：更多查询使区间变窄，这使一个阈值更容易通过，而训练过的实验臂没有通过不训练的模型通过了的那个阈值。并且即便在较小的样本里，那个倍频程里也有大约两百个查询，三个里的两个与五个里的两个相距很远。还没有任何单元格打印的，是按查询配对的差，练习 :exref:`ex_lm_long_context-reach-lost` 从它开始。

我们没有预期这一点，并且我们没有确立其原因。训练期间所做的评测——下一小节会完整地读它们——给出一条线索。它们很粗，每次 50 个针窗口。但在全部三个随机种子上，远回忆在第一次评测时、在 1,700 万个词元之后，已经低于第一步之前，并且一直保持在那个水平直到结束。无论丢掉了什么，都是在运行的最初六分之一之内丢掉的。

这给候选解释排了次序。第一个是运行的起点。一个 $10^{-4}$ 的学习率，由一个带新矩的优化器在 20 步之内到达，可能在损失对它有任何话说之前就扰动那些复制的头。:numref:`sec_lm_continued_pretraining` 在另一个模型上、以这个速率观察过这样一种起点：没有回放时，旧文本上的损失在六步之后已经完成其上升的大部分，而四分之一的回放把那次早期上升削减到四分之一。YaRN 的作者以 $2 \times 10^{-5}$ 微调，是我们速率的五分之一。

第二个是数据。书可能对跨越数千个词元的字面复制提供太少回报，而回放什么都不提供。第三个是运行的长度。上面引用的配方在新长度上训练，直到该长度上的检索成功，并且它们在这上面花费的词元远多于我们。Qwen3 有数千亿，SmolLM3 有一千亿（:numref:`sec_lm_continued_pretraining`），最大的 Llama 3 模型大约 8,000 亿，对照我们的一亿。一亿可能只是太少，触及距离的丢失是一个过渡阶段，尽管一次在运行六分之一之后就完成、此后保持水平的丢失并不像那样。这些每一个都可以被测试（练习 :exref:`ex_lm_long_context-reach-lost`）。

在那之前，结果按测量成立：在这套配方下，在 16K 上训练改善了损失所测量的东西，并且没有改善 4K 之外的检索。实际后果不等原因。在训练之前和之后按间隔测量回忆，因为表里没有任何损失会显示出丢掉了什么。

### 重复词上的增益（The Gain on Repeated Words）

第三项测量是长上下文增益，按一个稀有词与其先前出现之间间隔的每一个倍频程。

```{.python .input #long-context-gain}
%%tab pytorch
d2l.show_lc_gain(lc)
```

增益在每一个间隔上、对每一个实验臂都为正，并且实验臂之间没有差别。一个大约 300 个词元之前最后出现的稀有词，用整个窗口比只用短上下文预测得好 1.5 奈特。一个 10K 个词元之前最后出现的，预测得好 0.1 奈特。这与远处上下文在全部词元上平均给出的 0.02 奈特相符：在这样一个间隔之后回来的稀有词很少，并且每一个获得的都很少。

增益有一个针所没有的限度。它把整个窗口与最后的 128 到 256 个词元相比较，因此其间的一切都有贡献，而不只是先前那次出现。一个 10K 个词元之前最后见到的词，可能更容易预测，因为最后的 2K 个词元讲的是同一主题。因此大间隔上的增益，是模型从那个距离取走什么的一个上界（练习 :exref:`ex_lm_long_context-gain`）。它在 8K 到 16K 之前为正，那里针回忆处在猜测率，单凭这一点证明不了多少。列 `16K − 4K ctx` 是更好的见证，因为它的比较已经包含最后的 2K 到 4K 个词元。二者合在一起说，训练过的模型从几千个词元之前的文本取走一点。其中是否有任何来自 8K 之外——那里针什么都找不到——二者都不能告诉。

### 恢复的次序（Order of Recovery）

三项测量以什么次序回来？训练期间，每个实验臂在其第一步之前被评测，然后每 64 步、大约 1,700 万个词元，在 50 个针窗口和 16 个 16K 测试窗口上。表给出四项判据各自首次被满足之后的词元数：

- **损失：** 窗口最后一个四分之一里的损失，在同样的书上，落在未缩放模型在其自己窗口里的损失的 0.05 奈特之内；
- **近回忆：** 其 Wilson 下界至少为 0.5；
- **远回忆：** 其 Wilson 下界高于 0.25；
- **增益：** 4K 之外的长上下文增益有一个高于零的下界。

条目 `at start` 意味着判据在第一步之前就成立。渐进实验臂的第一阶段在 8K 上评测，不被计入。

```{.python .input #long-context-first-steps}
%%tab pytorch
MARGIN = 0.05  # nats above the base's loss on its trained window
d2l.show_lc_first_steps(lc, margin=MARGIN)
```

只有 PI 有一个可读写的次序，并且在全部三个随机种子上相同。损失和增益在第一次评测时、在 1,700 万个词元之后满足其判据。近回忆在 5,000 万到 6,700 万个词元之后跟上，远回忆在 1 亿之内没有达到。一个只盯着损失的人，会在运行的六分之一之后宣布扩展完成，比模型能够再次跨越几百个词元复制早两三次评测。损失判据也是四项里最宽松的，因为实验臂在学习长度的同时也在学习这些书。

YaRN 在第一步之前就满足全部四项判据，因此给不出次序，渐进实验臂在其第一次 16K 评测时满足全部四项。然而一张首次跨越的表有一个盲点。它不能显示一项下降的测量，而 YaRN 的远回忆，正如我们所见，在此后每一次评测上都低于开始时。

于是在测量可以被排序的地方，损失最先恢复，检索最后。一个已经恢复的损失，高估了模型用其长度能做什么。

### 短上下文上的代价（The Cost at Short Context）

一次扩展不应当损害模型先前能做的事。下一张表对每个实验臂给出三个量相对基线的变化。第一个是参考语料上 4K 处的验证损失，它曾是实验臂表的第一列。第二个是 :numref:`sec_lm_reference_model` 五项多项选择任务上的平均准确率（accuracy），每项至多 2,000 道题。第三个是 4K 上的近回忆。区间按窗口、按题目和按查询配对。

```{.python .input #long-context-short-cost}
%%tab pytorch
d2l.show_lc_short(lc)
```

有代价，并且对 YaRN 它很小。它在 4K 上的验证损失高出基线 0.01 奈特，PI 的高出 0.03 奈特，二者都已分辨，也就是说它们的区间排除零。在任务上 PI 丢掉大约 0.8 个百分点。YaRN 丢掉大约半个百分点，这处在这个套件（suite）所能分辨的边缘，因为它的区间到达零，而渐进实验臂大小相近的损失没有被分辨。PI 还在旧窗口之内丢掉 8 个百分点的近回忆，YaRN 一点都不丢。这项代价在全规模上有一个对应物。SmolLM3 的两个长上下文阶段——:numref:`sec_lm_continued_pretraining` 从其公开检查点读取——合在一起把它在网页文本上的每字节比特抬高大约百分之零点五，这也是 YaRN 在 3.03 的损失上 0.01 奈特的量级。Llama 3 在其短上下文评测完全恢复时离开一个阶段。按那个标准，1 亿个词元对两种方案都还不太够。

### 小规模上的随机种子（Seeds at Small Scale）

三个随机种子只松松地界定两种方案之间的差别。因此我们在随机种子便宜的地方重复比较：在小型预设的模型上，在 1K 上训练，用每个实验臂 1,600 万个词元和数据顺序的五个随机种子扩展到 4K。阅读差别的规则事先固定。每个随机种子都在同样的评测窗口上打分，因此 YaRN 与 PI 之间的每一个差得到两个区间，一个跨随机种子，一个来自重采样窗口，并且我们只在二者都排除零的地方主张一个方向。输出打印二者中较宽的那个，并点名它。

```{.python .input #long-context-t1}
%%tab pytorch
ARMS_T1 = {  # the t1 checkpoint (trained at 1K) to 4K; seeds: data order
    'PI': dict(scheme='pi', stages=((4096, 4, 1.0),), seeds=(0, 1, 2, 3, 4)),
    'YaRN': dict(scheme='yarn', stages=((4096, 4, 1.0),),
                 seeds=(0, 1, 2, 3, 4)),
    'YaRN-prog': dict(scheme='yarn', stages=((2048, 2, 0.4),
                                             (4096, 4, 0.6)), seeds=(0,))}
t1 = d2l.lc_arms(ARMS_T1, base='t1', tokens=16_000_000, seq_len=4096,
                 batch_tokens=65_536)
d2l.show_lc_seeds(t1, lc, 'YaRN', 'PI')  # T2 never uses the stand-in
```

表有实验臂表的那些列，以用 PI 在不训练的情况下缩放的小模型作为其 `base` 行，并且多一列：旧的 1K 窗口之内 32 到 64 个词元之前的回忆。小规模以缩小版重复参考规模。训练把新位置上的损失从 5.3 带到大约 4.0 奈特，YaRN 以 512 个词元的触及距离结束，PI 以没有结束，旧窗口之外的回忆再次大约是猜测率的两倍。这里扩展也付出了旧窗口之内的一些复制：小模型先前在 32 到 64 个词元之前找到 0.76 的值，在 YaRN 之后找到 0.69，在 PI 之后找到 0.60。

表下的那些行承载比较，T1 表示小规模，T2 表示参考规模。用五个随机种子，YaRN 在全部三项测量上领先 PI，损失 0.05 奈特、近回忆 0.10、远回忆 0.05。在参考规模上它领先 0.02 奈特和近回忆的 0.13，远回忆相差不到 0.03。

于是在两种方案之间，选择很容易。YaRN 在训练之前更好，在训练之后于损失和近回忆上在两种规模上都更好，在短上下文上代价更小，并且在任何测量上都不更差。用它，并带上它在查询和键上的缩放。

## 朝向一百万个词元（Toward a Million Tokens）

已发布的模型宣称十万个词元和一百万个词元的窗口。什么把它们与我们的 16K 分开？一部分是投入，长上下文阶段里多三到四个数量级的词元，正如我们所见。更多词元、更温和的起点、更大的模型或其他数据能否合上我们的差距，这些运行说不出来。它们提供三项观察：触及距离在模型于 4K 上预训练（pretraining）时增长得很慢，当我们在 16K 上继续训练时它缩小了，以及一个大四倍、带有其作者的长上下文阶段的模型触及 16K。

一部分是算术。按 $F(T)$ 的公式，一百万个词元的窗口里一个词元花费大约 170 GFLOP，是 4K 处一个词元的一百多倍，并且几乎全部是注意力得分。参考模型为一个序列缓存在键值缓存（key–value cache, KV cache）里的键和值（:numref:`sec_kv-cache`）每个词元占用 18,432 字节，在那个长度上大约是 18 GB。带有这样窗口的模型并不对全部内容计算稠密注意力（dense attention），稀疏与线性形式的注意力是 :numref:`chap_lm_architectures` 的一个主题。

测量也必须增长。一根针是现有最容易的长上下文任务。诸如 HELMET :cite:`Yen.Gao.Hou.ea.2025` 的套件在长输入上测试问答（question answering）、摘要（summarization）和检索增强生成（retrieval-augmented generation），其作者报告合成测试并不能可靠地预言那些得分。一个能在一百万个词元之前找到一根针的模型，是否也能跟随贯穿一本书的论证，是我们三项测量中没有一项回答的问题。

## 小结

一个模型有三个长度：它接受的窗口、它训练时所在的窗口，以及它检索所跨越的距离。重新缩放 RoPE 用一行改变第一个，三种方案里只有 YaRN 在没有任何训练的情况下让参考模型在 16K 上保持完好。在 16K 上训练每个词元的代价是 4K 的 2.35 倍，并且按已发表的经验，需要与短文档混合的长文档；8K 上的第一个阶段节省了 15% 的计算，而没有可测的差别。我们用每个位置上的损失、用稀有重复词上的增益、以及用植入的针作为其间隔的函数的回忆来测量上下文。经过 1 亿个词元之后，损失最先恢复，最后几千个词元之外的上下文把它降低 0.02 奈特，但检索最好只到 4K，并且对 YaRN 它比训练之前触及得更近。一条在窗口上平坦的损失表明模型容忍这个窗口，只有一项需要远处词元的任务才表明模型是否用上它们。

## 练习

1. **对与圈数。** 令 $r_m = T_0\omega_m/2\pi$ 为 RoPE 第 $m$ 对在训练窗口内的圈数。
    1. 导出一对转 $r$ 圈时的对下标 $m(r)$，并核对 $d_h = 64$ 且 $T_0 = 4{,}096$ 时的计数 9、12 和 11。对宽度 128 的头，YaRN 的 1 圈和 32 圈界限是为之选取的，这三个计数是什么？
    1. 证明 NTK 感知缩放把 $\omega_m$ 乘以 $s^{-2m/(d_h-2)}$。对 $s = 4$ 且 $d_h = 64$，第 $m$ 对在 $sT_0$ 的窗口里遇到的最大角，超过它在训练中遇到的最大角多少倍？哪些对离开其训练弧，哪一对离开得最远？
    1. 在 YaRN 下哪些对遇到一个新角，在 PI 下哪些？用你的答案解释不训练的模型表里四种方案最后一个四分之一损失的次序。
   :exlabel:`ex_lm_long_context-pairs`

1. **温度与熵。** 一个查询以权重 $p_j \propto \exp(\lambda z_j)$ 注意 $n$ 个键。
    1. 证明权重的熵 $H$ 满足 $\mathrm{d}H/\mathrm{d}\lambda = -\lambda\,\textrm{Var}_p(z)$，因此锐化总是降低它。
    1. 对小方差 $\sigma^2$ 的得分，证明 $H \approx \ln n - \lambda^2\sigma^2/2$。YaRN 在 $s = 4$ 时把 $\lambda$ 抬高 1.30 倍。这去掉多少熵，它与四倍多的键给均匀分布加上的 $\ln 4$ 奈特如何比较？
    1. 鉴于第二部分，查询和键上的缩放能否意在保持注意力的熵不变？点名更长窗口对权重的另一个效应，而更尖的 softmax 会抵消它。
   :exlabel:`ex_lm_long_context-temperature`

1. **一种调度的代价。** 对参考模型，$F(T) = 0.83 + 0.166\,T/1{,}000$ GFLOP 每个词元。
    1. 一种调度在 4K 上读取其词元的 20%，在 8K 上 30%，在 16K 上 50%。对照全程在 16K 上的一次运行，它节省多少计算？
    1. 注意力份额在哪个窗口到达 0.9，在哪个到达 0.99？一百万个词元的窗口里一个词元花费多少？
    1. 一个跳过得分矩阵被掩码那一半的计算核把第二项减半。在这个计数下重新计算本节两阶段调度的节省。有了更好的计算核，渐进调度的理由变强还是变弱？

1. [code] **缩放与触及距离。** 本节把不训练的 YaRN 的触及距离，读作基线的触及距离移到长 $s$ 倍的间隔。
    1. 在运行任何东西之前，从基线按间隔的回忆预言：不训练的 YaRN 在 $s = 2$、8K 窗口里，以及在 $s = 8$、32K 窗口里，在哪个间隔降到一半以下。
    1. 各在 100 个针窗口上测试这一预言。跟随开篇单元格，用 `d2l.rope_inv_freq(..., scheme='yarn', s=s)`，并用 `d2l.yarn_mscale(s)` 作为 `model.set_rope` 的 `mscale` 参数。
    1. 从训练过的 YaRN 实验臂 `d2l.load_reference_model(preset='r2-16k-yarn')` 出发，在 $s = 8$ 和 32K 上重复实验。一个在缩放 4 上训练过的模型，是否比基线更好地容忍缩放 8？
   :exlabel:`ex_lm_long_context-scale-reach`

1. [code] **回忆与深度。** 针测试通常按针在窗口中的深度报告回忆，并且 :citet:`Liu.Lin.Hewitt.ea.2024` 发现，当相关文本在上下文的开头或结尾时模型答得最好，在中间时最差。查询在窗口末尾时，一根针的深度是一减去其间隔除以窗口长度。表 `lc.needles` 和 `lc.ref_needles` 每个查询一行（模型、随机种子、窗口长度、窗口、针、间隔、是否正确）。把 16K 上的查询对 Qwen3-0.6B-Base 和 YaRN 实验臂分成十个相等的深度箱。窗口最开头的针有没有任何优势的迹象？为什么相等的深度箱藏起了间隔箱所显示的大部分？

1. [code] **仅远处那次出现的增益。** 长上下文增益把整个窗口与至多 256 个词元的上下文相比较，因此一个稀有词元两次出现之间的文本对它有贡献。
    1. 定义一个变体，其中间隔为 $g$ 的一个词元的短上下文由其最后 $g - 1$ 个词元组成，即更早那次出现之后的一切。两个变体之间的差测量什么？
    1. 对训练过的 YaRN 实验臂，在测试书里间隔为 4K 到 8K 的几百个稀有词元上实现该变体，每个词元一次前向传播。为这个箱报告的 0.2 奈特还剩下多少？
   :exlabel:`ex_lm_long_context-gain`

1. [code] **小规模上的数据与方案。** 小型预设的模型用每个实验臂 1,600 万个词元从 1K 扩展到 4K，是一块 GPU 上的一次短运行。当环境变量 `D2L_RERUN` 被设为 `lc-t1` 时，最后一个代码单元格的调用改为训练而不是加载存储的结果，并且它随后训练 `ARMS_T1` 的每一个实验臂和随机种子，因此把字典缩减到你需要的。每次运行保留一个文件夹 `../data/lm/rerun/ch21/lc/t1-<arm>-s<seed>`，它记录其配置，并且库拒绝把另一种配置训练进去：在变体之间把文件夹移走。
    1. 用 `long_share` 为 0、0.5 和 1 训练 YaRN 实验臂的一个随机种子。表的哪些列对长文档的份额有响应，哪些没有？与长文档单独有害这一发现相比较。
    1. 加上一个 `scheme='ntk'` 的实验臂，并在训练之后把它与 PI 和 YaRN 相比较。不训练时方案的次序是否在训练后存活？

1. **为什么训练缩短了触及距离？** 经过 1 亿个词元之后，YaRN 实验臂检索得比不训练的 YaRN 更近。本节点名了三个候选原因：带有其学习率的运行起点、数据，以及运行的长度。
    1. [code] 本节用它们在 4K 到 8K 之前的回忆比较两个模型，没有配对区间。表 `lc.zs_needles` 和 `lc.needles` 每个查询一行（模型、随机种子、窗口长度、窗口、针、间隔、是否正确），并且前 250 个窗口在二者中相同。用 `d2l.recall_paired` 计算差，对每个随机种子，4K 到 8K 之前以及 2K 到 4K 之前。然后读 `lc.timeline` 里 YaRN 实验臂的计数 `far_k` 和 `far_n`。检索是何时丢掉的？
    1. 对每一个原因，描述一次会测试它的运行，并说出哪种结果算支持该原因、哪种算反对。鉴于你对第一部分的回答，每次运行可以有多短？
    1. 第四个提议是把针加进训练窗口。这样训练之后针回忆的上升，是否表明模型更好地使用长上下文？你还会额外测量什么？
    1. [code] 在小型预设的模型上执行你最便宜的测试，先检查不训练的 YaRN 在那里是否也比训练过的实验臂触及得更远。
   :exlabel:`ex_lm_long_context-reach-lost`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §21.5]{.kicker}

接受更长的窗口并不等于用上它<br>**RoPE 重新缩放 · 长度的代价 · 按间隔的针回忆 · 长上下文增益 · 三个训练过的实验臂**
:::
:::

::: {.slide title="一个模型的三个长度"}
[问题]{.kicker}

参考模型读过 31.5 亿个词元，并且一次从不超过 4,096（4K）个。我们希望它读 16K。

::: {.d2l-note .rule}
在新位置上保持很低的损失表明模型容忍它们。它是否动用远处的词元，必须直接去问，用一项没有它们就解不开的任务。
:::

| 长度 | 由什么设定 | 参考模型 |
|---|---|---|
| 接受的窗口 | 位置编码（positional encoding）：一行重新缩放 | 重新缩放后 16K |
| 训练的窗口 | 训练运行 | 4K |
| 检索的距离 | 训练教会模型跨越去复制的东西 | 1K 到 2K 个词元 |
:::

::: {.slide title="平坦的损失与毁掉的复制"}
[开篇实验]{.kicker}

八行 `key value` 藏在书的文本里；一个查询点名一个键，在八个值中猜测八次里对一次。先是未改动的模型，然后是位置插值（PI），它把每一个旋转角除以四，在 16K 上不训练。

@!long-context-opening

::: {.d2l-note .warn}
损失在 16K 上平坦在大约 4.9 奈特，高出模型在其自己窗口里的水平 1.4 奈特，短间隔上的回忆从五次里四次降到大约五次里一次。远处的失败对距离什么都不说：一条损失曲线可以在模型被降到的任何水平上保持平坦。
:::
:::

::: {.slide title="快对转许多圈，慢对只见一段弧"}
[不训练的扩展]{.kicker}

- **RoPE** 在位置 $i$ 把一个头的第 $m$ 对旋转 $i\omega_m$，其中 $\omega_m = 10000^{-2m/d_h}$；一个得分只看见 $(i - j)\,\omega_m$。
- **训练窗口 $T_0$ 内的圈数：** $r_m = T_0\omega_m/2\pi$。$r_m \ge 1$ 的对已经遇到每一个角。$r_m < 1$ 的对遇到一段弧，超出 $T_0$ 的间隔离开这段弧。
- **转 $r$ 圈的对下标：**

$$m(r) = \frac{d_h}{2} \cdot \frac{\ln\bigl(T_0/(2\pi r)\bigr)}{\ln 10000}$$

- **参考模型**（$d_h = 64$，32 对，$T_0 = 4{,}096$）：$m(32) = 10.5$ 且 $m(1) = 22.5$，因此 23 对在 4K 之内完成一圈，只有 9 对能遇到一个新角。
:::

::: {.slide title="窗口长 $s$ 倍的三种方案"}
[不训练的扩展]{.kicker}

::: {.cols .vc}
::: {.col}
- **PI** 把每一个频率除以 $s$。没有角是新的，但把邻居区分开的快对也被放慢。
- **NTK 感知缩放** 抬高底数，因此第 $m$ 对被乘以 $s^{-2m/(d_h-2)}$：快对改变尽管它们不必改变，第 23 到 30 对仍离开其弧，最多 43%。
- **YaRN** 保持转超过 32 圈的对，把转不到一圈的对除以 $s$，并在其间对对下标线性混合。
:::

::: {.col .fig}
@!long-context-scheme-checks[out=2]
:::
:::
:::

::: {.slide title="YaRN：一条斜坡与更尖的 softmax"}
[不训练的扩展]{.kicker}

$$\omega_m' = \omega_m \Bigl(1 - \gamma_m + \frac{\gamma_m}{s}\Bigr)$$

权重 $\gamma_m$ 对 $m$ 线性上升，从 $m(32)$ 处的 0 到 $m(1)$ 处的 1。查询和键还被乘以 $0.1\ln s + 1$，因此每一个注意力 logit 按其平方增长（$s = 4$ 时为 1.3）。

@!long-context-scheme-checks[out=1]

::: {.d2l-note .warn}
方案和缩放是模型的一部分，属于检查点。查询和键上的缩放必须进入一次：同时还降低 softmax 温度会锐化两次。
:::
:::

::: {.slide title="更长窗口的代价"}
[调度]{.kicker}

每个词元的训练浮点运算：做乘法的权重，加上 $L$ 个块、每个块 $H$ 个宽度 $d_h$ 的头的注意力得分，后者随窗口增长。

$$F(T) = 6N_{\textrm{mm}} + 12LHd_hT, \qquad a(T) = \frac{12LHd_hT}{F(T)}$$

@!long-context-attention-share

::: {.d2l-note}
16K 处的一个词元花费 4K 处一个词元的 2.35 倍。先把 1 亿个词元中的 4,000 万个花在 8K 上，节省 $0.4\,(1 - 2.19/3.55) = 15\%$。生产配方分阶段加长窗口，并在短上下文得分已经恢复、并且一项针测试被解开时往前走。
:::
:::

::: {.slide title="什么填满一个 16K 窗口"}
[数据]{.kicker}

参考语料的平均网页大约有 1,000 个词元。十六页填满一个窗口，并且在文档掩码之下谁也看不见谁：没有依赖比一篇文档更长。

@!long-context-data

::: {.d2l-note}
实验臂读取一半长文档（书、长论文）和一半短回放，在文档掩码之下。已发表的经验：单有长文档伤害长上下文任务，大约 40% 短数据的混合最好。
:::
:::

::: {.slide title="三项测量，三个问题"}
[测量上下文]{.kicker}

大多数词元从附近文本预测出来，因此对全部词元平均的损失，对距离的使用是一件钝器。

| 测量 | 问题 | 文本 |
|---|---|---|
| 按位置的损失 | 模型在新位置上是否预测得一样好？ | 自然文本，全部词元 |
| 长上下文增益 | 在稀有词元重复的地方，整个窗口是否有帮助？ | 自然文本，稀有重复词元 |
| 按间隔的针回忆 | 模型能否跨越给定距离复制一个词元？ | 植入的 `key value` 行 |
:::

::: {.slide title="针探针：一步字面复制"}
[针回忆]{.kicker}

- **针：** 一行 `key value`，两个单词元的词，在一本留出的书的一处换行；每个窗口八根；任何键或值都不出现在文本里。
- **查询：** 一处换行和一个键。八个值被打分，因此随机水平是 1/8。
- **间隔：** 从查询回到值的词元，从 32 到窗口按对数均匀。回忆按间隔的倍频程箱报告，间隔是注意力必须跨越的东西。

@!long-context-task-checks

::: {.d2l-note}
一个复制键的最近一次更早出现之后那个词元的神谕，必须在每一个长度上每次都对。
:::
:::

::: {.slide title="探针可能因错误的原因失败"}
[针回忆]{.kicker}

一个模板，“The value of amber anchor is 48213.”，问两件事：匹配一个由两个词组成的键，并复现一个长达若干词元的数。两种格式用同样的 200 个 1K 词元窗口（`one-hop` 是我们的一步针）；`t1` 是 2,500 万参数模型，`r2` 是参考模型。

@!long-context-format-table

::: {.d2l-note .warn}
我们的模型在模板上失败并解开一步针；一个 6 亿参数的已发布模型两种都解开。一个探针同时测量格式和距离，因此格式必须容易到只剩下距离。
:::
:::

::: {.slide title="触及距离：曲线的阈值化概括"}
[针回忆]{.kicker}

- **触及距离：** 回忆对照间隔的一条曲线的一个数：最大的那个倍频程箱的上沿，直到该箱每一个箱的 95% Wilson 下界都至少为 0.5。
- **可检测到：** 同样的做法，下界高于 0.25，即随机水平的两倍。
- 两个阈值都是约定，在运行之前固定。

@!long-context-reach-train[out=1]

::: {.d2l-note .warn}
参考模型在 1K 到 2K 之前的回忆接近 0.5，因此其触及距离在 500 个窗口上读出 2,048，在 250 个上读出 1,024。要比较两个模型，比较它们在同一批查询上的回忆。
:::
:::

::: {.slide title="复制出现得早；触及距离增长得慢"}
[预训练期间的针回忆]{.kicker}

小型预设（在 1K 上训练）和参考运行（在 4K 上训练）的检查点上按间隔的回忆；虚线：随机水平；点线：两个阈值。

@!long-context-reach-train[out=2]

::: {.d2l-note}
起始：在第 500 步附近处于或略高于随机，到第 1,000 步在短间隔上十次里六到七个值，大概是归纳头的形成。增长：256 到 1K 之前的回忆在接下来的 5,000 步上升 0.1。模型自己窗口的远半边仍够不着，很可能因为在文档掩码之下很少有文档在 2K 之前提供任何东西。
:::
:::

::: {.slide title="按位置的损失与长上下文增益"}
[自然文本上的两项测量]{.kicker}

- **按位置的损失：** 一个 16K 窗口每个四分之一的平均损失；区间重采样整个窗口，因为一本书里的位置并不独立。
- **长上下文增益：** 对一个先前出现落在 256 个词元之前更远处的稀有词，给定短上下文（一个以 128 滑动的 256 个词元窗口，因此是最后的 128 到 256 个词元）的损失，减去给定整个窗口的损失。
- **检查：** 词表 $V = 2{,}048$ 的 1,024 个随机词元，然后再来一遍同样的。一个复制者应当获得 $\ln V = 7.62$ 奈特，一个忽略上下文的模型什么都得不到。

@!long-context-measure-checks
:::

::: {.slide title="16K 上不训练的四种方案" layout="tall-output"}
[基线]{.kicker}

缩放 4，不训练；64 个损失窗口和 250 个针窗口。

@!long-context-zeroshot

::: {.d2l-note}
未缩放时，损失上升 2.6 奈特。PI 平坦但高出 1.4 奈特，NTK 感知缩放丢掉三分之一奈特；二者都不复制。YaRN 保持损失以及短间隔上五次里四个值，并且需要其查询和键上的缩放才能做到。
:::
:::

::: {.slide title="一种解读：重新缩放移动范围"}
[基线]{.kicker}

YaRN 把九个最慢对的角除以四。对它们来说，6K 的间隔看起来像训练中 1.5K 的间隔；快对在任一间隔上都已经转了许多次。频率不是全部解释：用同样的频率而没有查询和键上的缩放，触及距离是 0。

| | 未缩放模型在其 4K 窗口里 | 16K 上的 YaRN，不训练 |
|---|---|---|
| 回忆大约一半或更好 | 直到 1K 到 2K 之前 | 直到 4K 到 8K 之前（三个里两个） |
| 回忆远低于一半 | 2K 到 4K 之前（不到五次里一次） | 8K 到 16K 之前（八次里一次） |
| 触及距离 | 1,024 | 8,192 |
:::

::: {.slide title="每个 1 亿个词元的三个实验臂"}
[训练]{.kicker}

每个实验臂从参考运行的最终检查点出发，并读取模型先前读过的 3%。

@!long-context-schedule

::: {.d2l-note}
学习率 $10^{-4}$，参考峰值的六分之一：20 步预热、恒定、最后 15% 上线性衰减。新的优化器矩。十六个 16K 窗口的批量，平均一半长文档、一半回放。PI 和 YaRN 用数据顺序的三个随机种子，渐进实验臂用一个。
:::
:::

::: {.slide title="训练之后：损失、回忆与触及距离" layout="tall-output"}
[训练过的实验臂]{.kicker}

`16K − 4K ctx`：给定整个窗口的损失减去只给定最后 2K 到 4K 个词元的损失；`near` 覆盖 32 到 512 的间隔，`far` 覆盖 4K 到 16K 的间隔；`base` 是不训练的 PI。

@!long-context-arms[out=1]

::: {.d2l-note}
新位置上的损失处在旧位置的水平，远处上下文现在有帮助，降低 0.02 奈特。YaRN 保持近回忆在 0.8。4K 之外每一个实验臂四次里找到一个值（4K 到 8K 之前五次里两个，8K 之外随机）；一个由其作者训练到 32K 的 6 亿参数模型四次里找到三个。
:::
:::

::: {.slide title="一次到位与渐进训练重合"}
[训练过的实验臂]{.kicker}

::: {.cols .vc}
::: {.col}
- **PI** 开始时高出 YaRN 远超过一奈特，需要大约 3,000 万个词元才降到它；结束时仍剩 0.02 奈特。
- **渐进 YaRN**（点线：从 8K 切换到 16K）在损失、近回忆或远回忆上都无法与一次到位 YaRN 区分，计算少 15%。各一个随机种子。
- 它们的触及距离，2,048 和 4,096，是配对比较无法分开的曲线的阈值化读数。
:::

::: {.col .fig}
@!long-context-arms[out=2]
:::
:::
:::

::: {.slide title="按位置以及按所给上下文的损失"}
[训练过的实验臂]{.kicker}

@!long-context-position

::: {.d2l-note}
左边，按水平（图例的颜色是右边面板的颜色）：训练过的实验臂在 3.2 奈特附近，不训练的 YaRN 在 3.6 附近，不训练的 PI 在 4.9 附近；全都水平。右边：只有不训练的 PI 随更多上下文变差；训练过的实验臂一直获益到完整窗口，其中大部分在最初 1K 之内。
:::
:::

::: {.slide title="训练之后按间隔的回忆"}
[训练过的实验臂]{.kicker}

@!long-context-recall-grid[out=2]

::: {.d2l-note}
在 16K 上，YaRN 实验臂在直到 256 个词元之前五次里找到四个以上的值，4K 到 8K 之前五次里两个，并且在 8K 之外处在随机水平；PI 大约低十分之一。灰色曲线，一个带长上下文阶段的 6 亿参数模型，跨越整个窗口。
:::
:::

::: {.slide title="训练缩短了 YaRN 的触及距离"}
[训练过的实验臂]{.kicker}

::: {.d2l-note .warn}
训练改善了每一个损失，并拿走了一个距离上的一部分检索，在全部三个随机种子上于 1,700 万个词元的第一次评测时已经如此。原因尚未确立。候选：在 20 步预热之后、五倍于 YaRN 作者的学习率，对字面复制回报很少的数据，一次太短的运行。
:::

| 16K 上的 YaRN | 不训练 | 1 亿个词元之后 |
|---|---|---|
| 损失，窗口最后一个四分之一 | 3.58 | 3.15 |
| 来自最后 2K 到 4K 之外上下文的损失 | 小幅上升 | 低 0.02 奈特 |
| 4K 到 8K 之前的回忆，同样的窗口 | 三个里两个 | 五个里两个 |
| 触及距离 | 8,192 | 4,096 |
:::

::: {.slide title="按间隔的长上下文增益"}
[训练过的实验臂]{.kicker}

::: {.cols .vc}
::: {.col}
- 一个大约 300 个词元之前最后见到的稀有词，用整个窗口比用最后的 128 到 256 个词元预测得好 **1.5 奈特**。
- 一个 10K 个词元之前最后见到的获得 **0.1 奈特**。实验臂之间没有差别。
- **限度：** 两次出现之间的文本也有贡献，因此大间隔上的增益是来自那个距离的东西的上界。
- 它在 8K 到 16K 之前为正，那里针回忆处在随机水平；单凭这一点证明不了多少。
:::

::: {.col .fig}
@!long-context-gain[out=2]
:::
:::
:::

::: {.slide title="恢复的次序：损失最先，检索最后"}
[训练过的实验臂]{.kicker}

每项判据首次成立之前的词元数，来自每 1,700 万个词元的评测：损失落在基线在其窗口里的 0.05 奈特之内；近回忆下界至少 0.5；远回忆下界高于 0.25；4K 之外增益的下界高于零。

@!long-context-first-steps

::: {.d2l-note}
PI：损失和增益在 1,700 万个词元之后，近回忆在 5,000 万到 6,700 万之后，远回忆在 1 亿之内没有。YaRN 在第一步之前满足一切，给不出次序；首次跨越不能显示其远回忆随后下降。一个已经恢复的损失高估了模型用其长度能做什么。
:::
:::

::: {.slide title="短上下文上的代价"}
[训练过的实验臂]{.kicker}

相对基线的变化：4K 上的验证损失、五项多项选择任务上的平均准确率、4K 上的近回忆；配对的 95% 区间。

@!long-context-short-cost

::: {.d2l-note}
YaRN 付出 0.01 奈特和大约半个百分点，后者处在任务所能分辨的边缘。PI 付出 0.03 奈特、0.8 个百分点和近回忆的 8 个百分点。按完全恢复的标准，1 亿个词元对两种方案都还不太够。
:::
:::

::: {.slide title="跨随机种子与规模的 YaRN 对照 PI" layout="tall-output"}
[随机种子]{.kicker}

小规模（T1）：2,500 万参数模型，在 1K 上训练，用五个随机种子扩展到 4K。参考规模（T2）：三个随机种子。

@!long-context-t1

::: {.d2l-note}
YaRN 在两种规模上都在损失和近回忆上领先，在小规模上在远回忆上领先，并且在任何测量上都不更差。用 YaRN，并带上它在查询和键上的缩放。
:::
:::

::: {.slide title="从 16K 朝向一百万个词元"}
[展望]{.kicker}

- **投入：** 我们的长上下文阶段有 1 亿个词元；已发布的配方报告数千亿。
- **算术：** 同样的公式 $F(T)$，以及每个词元 18,432 字节的键和值缓存。带有这样窗口的模型并不对全部内容计算稠密注意力；稀疏与线性注意力接手。
- **测量：** 一根针是最容易的长上下文任务。长输入上的自然任务是下一层，合成测试并不能可靠地预言它们。

| 窗口 | 每个词元的 GFLOP | 注意力份额 | 缓存，一个序列 |
|---|---|---|---|
| 4K | 1.51 | 0.45 | 75 MB |
| 16K | 3.55 | 0.77 | 0.3 GB |
| 1M | 大约 170 | 高于 0.99 | 大约 18 GB |
:::

::: {.slide title="检查：三个快问"}
[检查]{.kicker}

1. 对 $d_h = 64$ 且 $T_0 = 4{,}096$，第 16 对在训练窗口内转多少圈？YaRN 对它做什么？
2. 一次运行在 8K 上读取 6,000 万个词元，然后在 16K 上读取 4,000 万个。对照 16K 上的 1 亿个词元，它节省多少计算？
3. 一个重新缩放后的模型直到 16K 有平坦的损失，其 100 个词元之前的针回忆处在随机水平。它在 10K 之前的失败对距离说什么？

::: {.d2l-note .fragment .fade-up}
**答案。** (1) $\omega_{16} = 0.01$，因此 $r = 40.96/2\pi \approx 6.5$ 圈：介于 1 与 32 之间，因此被混合。(2) $0.6\,(1 - 2.19/3.55) = 23\%$。(3) 什么都不说。复制在每一个间隔上都毁掉了，因此远处的失败不是距离的失败。
:::
:::

::: {.slide title="小结：每一项测量说了什么"}
[要点]{.kicker}

| 测量 | 不训练（YaRN） | 1 亿个词元之后 | 判定 |
|---|---|---|---|
| 按位置的损失 | 平坦在旧水平上 | 平坦，读过书之后更低 | 这些位置被容忍 |
| 来自远处上下文的损失 | 小幅上升 | 低 0.02 奈特 | 对长度的一点使用，学会了 |
| 长上下文增益 | 4K 之外为正 | 300 个词元处 1.5 奈特，10K 处 0.1 | 每个距离一个上界 |
| 短间隔上的针回忆 | 0.8 | 0.8（PI 0.67） | 用 YaRN 保持完好 |
| 针回忆，4K 到 8K 之前 | 三个里两个 | 五个里两个 | 训练之后更差 |
| 触及距离 | 8,192 | 4,096（PI 512） | 检索需要它自己的测试 |
:::
