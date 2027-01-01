# 超过计算最优点的训练预算（Training Budgets beyond the Compute Optimum）
:label:`sec_lm_budgets`

本章每一节都把两个数当作理所当然。参考模型有 1.38 亿个参数（parameter），并且它是在 31.5 亿个词元（token）上训练的。我们从未问过这两个数从何而来，也从未问过：一个大小减半、却读两倍词元、花费相同的模型，是否会对我们更好。

:numref:`sec_scaling-laws` 为这一选择给出了一条规则。一个语言模型（language model）的损失（loss），随其参数及其训练词元按幂律（power law）下降；而对固定数量的训练计算（training compute），最低损失大约在每个参数二十个词元处达到。同一节指出，人们发布并运行的小模型，是在每个参数数百或数千个词元上训练的，并用一句话给出了原因。一个模型被支付两次：一次在它被训练时，再一次为它生成的每一个词元；而这条规则只计入第一张账单。第二张账单随模型的大小、以及其用户将索取的词元数而增长。当那个数很大时，一个训练得更久的更小模型，以更低的总成本达到同样的损失。

模型应当小多少，这个答案又能被信任到什么程度？两个问题都被留下未决。本节我们把两张账单写进一个目标并求解它。那是容易的部分，它只需要一行微积分（calculus）。

这个答案只与进入它的三件事一样好，本节其余部分依次考察它们。一个生成的词元并不花费算术运算计数所暗示的那么多，因此我们在一块 GPU 上测量它的成本。训练更久需要更多文本，而被再次阅读的文本每次都更不值钱。并且这条定律有常数，它们属于拟合它们的语料（corpus）和分词器（tokenizer）。我们有来自 :numref:`subsec_lm_ref_ladder` 的十二次完毕运行，因此我们把定律拟合到它们，并问十二次运行能告诉我们多少。结果比人们所希望的更少，而知道少了多少，是本节最有用的结果。

```{.python .input #budgets-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #budgets-imports-extra}
%%tab pytorch
import pandas as pd
from scipy import optimize, special
```

## 计算最优规则与已发布模型（The Compute-Optimal Rule and Released Models）

让我们从这条规则、以及我们自己的模型开始。
:numref:`sec_scaling-laws` 把一个有 $N$ 个参数、在 $D$ 个词元上训练的模型的验证损失（validation loss）写成

$$
\mathcal{L}(N, D) = L_\infty + \frac{A}{N^\alpha} + \frac{B}{D^\beta}.
$$
:eqlabel:`eq_lm_bud_law`

第一项是一个没有任何模型达到的下限（floor）。第二项是模型因大小有限而失去的，第三项是它因只读过有限数量的文本而失去的。这一形式出自
:citet:`hoffmann2022training`，并按其训练所用的模型称为 Chinchilla 定律。训练每个词元大约花费 $6N$ 次浮点运算（floating-point operations, FLOPs），因此一份 $C$ 次浮点运算的预算接纳每一个满足 $6ND = C$ 的对，而 :numref:`sec_scaling-laws` 以闭式（closed form）给出了损失最低的那一对。有两套常数在使用：Hoffmann 等人发表的那些，以及 :citet:`Besiroglu.Erdil.Barnett.ea.2024` 对同一批运行的一次较晚的重新拟合（refit）。下一个单元格在参考运行的计算量下，用两套常数分别求闭式，并把结果放在我们所训练的旁边。在代码及其打印出的拟合里，下限 $L_\infty$ 称为 `E`，参考模型以其预设（preset）的名字 `r2` 出现。输出的最后一行是 :numref:`sec_scaling-laws` 单独点出的那个模型，Llama 3 8B
:cite:`Grattafiori.Dubey.Jauhri.ea.2024`。

```{.python .input #budgets-opening}
%%tab pytorch
FITS = {  # (E, A, B, α, β) of eq_chinchilla_law, as in sec_scaling-laws
    # Hoffmann et al. (2022); d2l.HOFFMANN_FIT (the simulated ladder) too
    'Hoffmann': (1.69, 406.4, 410.7, 0.34, 0.28),
    'Besiroglu': (1.82, 482.0, 2085.4, 0.348, 0.366)}  # their refit (2024)

def train_optimum(C, E, A, B, alpha, beta):
    """(N*, D*) of eq_chinchilla_optimum at training compute C = 6ND."""
    G = (alpha * A / (beta * B)) ** (1 / (alpha + beta))
    N = G * (C / 6) ** (beta / (alpha + beta))
    return N, C / (6 * N)

cfg = d2l.r2_config('r2')
D_r2 = cfg.steps * cfg.global_batch * cfg.arch.T  # training tokens
C_r2 = d2l.flops_per_token(cfg.arch) * D_r2  # 6ND, no attention term
N_r2 = C_r2 / (6 * D_r2)
print(f'reference model: {N_r2 / 1e6:.0f}M parameters, {D_r2 / 1e9:.2f}B '
      f'tokens, {D_r2 / N_r2:.1f} tokens per parameter')
train_opt = {k: train_optimum(C_r2, *fit) for k, fit in FITS.items()}
print('training-optimal at its compute: N* = ' + ', '.join(
    f'{N / 1e6:.0f}M ({k})' for k, (N, D) in train_opt.items())
    + '; D*/N* = ' + ', '.join(f'{D / N:.0f}' for N, D in train_opt.values()))
N_llama, D_llama = 8.0e9, 15e12  # Llama 3 8B: parameters, training tokens
print(f'Llama 3 8B: ≈ {D_llama / 1e12:.0f}T tokens / {N_llama / 1e9:.1f}B '
      f'≈ {D_llama / N_llama:,.0f} per parameter')
```

参考模型坐在规则把它放的地方。在它的计算量下，两套拟合都要求一个 1.24 亿到 1.32 亿个参数、每个参数 25 到 28 个词元的模型，而我们在每个参数 22.7 个词元上训练了 1.38 亿个参数。按这条规则，换一种划分并没有什么可赚。Llama 3 8B 则是另一回事。以大约 15 万亿个词元对 80 亿个参数，它站在每个参数几乎 1,900 个词元处，接近规则的二十的一百倍。它并不是例外，如 :numref:`tab_lm_bud_released` 所示。

:已发布模型的训练预算（training budget），来自它们的报告和模型卡（model cards），按每个参数的词元数排序。Qwen3 的报告对该家族的所有大小给出同一个词元计数。
:label:`tab_lm_bud_released`

| 模型 | 参数 $N$ | 训练词元 $D$ | $D/N$ |
|---|---|---|---|
| Chinchilla :cite:`hoffmann2022training` | 70B | 1.4T | 20 |
| 参考模型（本章） | 138M | 3.15B | 23 |
| Llama 3 405B :cite:`Grattafiori.Dubey.Jauhri.ea.2024` | 405B | 15.6T | 39 |
| OLMo 2 7B :cite:`OLMo.2025` | 7B | 4T | 570 |
| Llama 3 8B | 8B | 15T | 1,900 |
| SmolLM2 :cite:`BenAllal.Lozhkov.Bakouch.ea.2025` | 1.7B | 11T | 6,500 |
| Qwen3-0.6B :cite:`Yang.Li.Yang.ea.2025` | 0.6B | 36T | 60,000 |

表中两个最大的模型紧贴这条规则。在一百亿个参数以下，每一个模型都是在每个参数数百或数千个词元上训练的，最小的那个则是数万。同一家实验室在同一年，把 Llama 3 405B 训练在每个参数 39 个词元，把 Llama 3 8B 训练在 1,900。单凭训练计算解释不了第二个数。一个小模型之所以小，是因为有人打算经常运行它，而这一意图必须进入计算。

## 终身目标及其最优点（The Lifetime Objective and Its Optimum）

### 一阶条件（The First-Order Condition）

假定一个模型一旦训练完毕，将在其一生中生成 $D_{\textrm{inf}}$ 个词元。我们把这个数称为*需求*（demand）。一个生成的词元花费一次前向传播（forward pass），$2N$ 次浮点运算；而一个训练词元为前向与反向传播（backward pass）合计花费 $6N$。（模型作为提示（prompt）的一部分读入的词元，花费同样的一次前向传播，并且可以计为需求。）因此模型以浮点运算计的终身成本是

$$
C_{\textrm{life}}(N, D) = N\,(6D + 2D_{\textrm{inf}}).
$$
:eqlabel:`eq_lm_bud_cost`

这就是 :citet:`Sardana.Portes.Doubov.ea.2024` 提出的目标。随之而来还有第二处改动。:numref:`sec_scaling-laws` 的规则固定计算量并要求最低损失。一个被造出来使用的模型有一个要达到的质量，因此我们现在把损失固定在目标 $\ell$，并要求最低成本。候选者是 :eqref:`eq_lm_bud_law` 的等高线（contour）$\mathcal{L}(N, D) = \ell$ 上的那些对 $(N, D)$。要沿等高线移动，给两个损失起名字会有帮助，

$$
\Delta_N = \frac{A}{N^\alpha}, \qquad \Delta_D = \frac{B}{D^\beta},
\qquad \Delta_N + \Delta_D = \ell - L_\infty.
$$

等高线固定它们的和。一个更小的模型有更大的 $\Delta_N$，并且必须用更多词元来弥补，也就是用更小的 $\Delta_D$。

等高线上何处成本最低？用百分比来想最容易。参数多 1% 时，幂律 $A/N^\alpha$ 下降 $\alpha$ 个百分点，因此损失下降 $0.01\,\alpha\Delta_N$。同样，词元多 1% 使损失下降 $0.01\,\beta\Delta_D$。现在看这两步的成本。:eqref:`eq_lm_bud_cost` 里的两张账单都与 $N$ 成比例，因此参数多 1% 就多花费 1%，无论需求如何。词元只进入训练账单，因此词元多 1% 只使终身成本上升 $s$ 个百分点，其中 $s = 6D / (6D + 2D_{\textrm{inf}})$ 是训练在终身成本中所占的份额。在最优点，最后那百分之一的成本，无论花在哪一边，都必须使损失下降同样多。否则我们就可以把成本从一边移到另一边，并以更少的代价达到目标。因此
$\alpha\Delta_N = \beta\Delta_D / s$，或

$$
\alpha\,\Delta_N = \beta\,\Delta_D \left(1 + \frac{D_{\textrm{inf}}}{3D}\right).
$$
:eqlabel:`eq_lm_bud_foc`

括号是终身成本除以训练成本。没有需求时它等于一，条件就是训练最优点的平衡
$\alpha\Delta_N = \beta\Delta_D$，也就是 :numref:`sec_scaling-laws` 闭式的另一种面貌。有需求时括号超过一，因此 $\Delta_N$ 相对于 $\Delta_D$ 必须更大：最优模型更小，向其大小让出更多损失，并用词元把它收回。这就是全部效应，本节其余一切都是这个效应有多大的问题。（:numref:`sec_scaling-laws` 的练习 :exref:`ex_scaling-laws-training-for-inference` 用拉格朗日乘子（Lagrange multiplier）到达同一条件。）

该条件有一个解，并且我们可以说出它落在哪里。让 $N$ 沿等高线增长。左边随 $\Delta_N$ 下降。在右边，$\Delta_D$ 上升而 $D$ 下降，因此右边上升。两边相交一次。交点位于那个还能达到目标的最小模型之上，

$$
N_{\min} = \left(\frac{A}{\ell - L_\infty}\right)^{1/\alpha},
$$

对它而言 $\Delta_N$ 用尽全部额度，而 $\Delta_D$ 必须为零。这样一个模型需要无穷多个词元。更大的需求对每一个 $N$ 都抬高右边，并把交点向左移，朝向 $N_{\min}$，并且从不越过它。把 $N_{\min}$ 想成一堵墙：再多的文本也不能让一个更小的模型达到目标。

让我们手算一个情形。Hoffmann 等人发表了 $L_\infty = 1.69$、$A = 406.4$、$B = 410.7$、$\alpha = 0.34$ 和 $\beta = 0.28$。对目标 $\ell = 2.0$ 奈特（nat），有 0.31 奈特可以划分。没有需求时，平衡 $\alpha\Delta_N = \beta\Delta_D$ 把这份额度的份额 $\beta/(\alpha + \beta)$ 分给 $\Delta_N$，于是
$\Delta_N = 0.31 \cdot 0.28 / 0.62 = 0.14$ 且 $\Delta_D = 0.17$。指数更大的那一项拿走更小的份额，因为成本的每一个百分点从它那里去掉更多。把两个幂律反演得到
$N = (406.4/0.14)^{1/0.34} \approx 153$ 亿个参数，以及
$D = (410.7/0.17)^{1/0.28} \approx 1.2$ 万亿个词元，或每个参数 79 个词元。墙站在
$N_{\min} = (406.4/0.31)^{1/0.34} \approx 15$ 亿个参数。

有需求时没有闭式，因为 $D$ 现在也进入 :eqref:`eq_lm_bud_foc` 的括号，我们数值地求解 $\log N$。在下面的代码里，`a` 和 `b` 是 $\Delta_N$ 和 $\Delta_D$，而
`solve_optimum` 在墙与其右侧足够远的一点之间，寻找该条件的变号。

```{.python .input #budgets-solve-optimum}
%%tab pytorch
def lifetime_cost(N, D, D_inf):
    """Training plus inference FLOPs: 6N per training token, 2N per
    generated token."""
    return N * (6 * D + 2 * D_inf)

def contour_tokens(N, loss, E, A, B, alpha, beta):
    """The D at which N parameters reach the loss: L(N, D) = loss."""
    return (B / (loss - E - A * N ** -alpha)) ** (1 / beta)

def log_n_min(loss, E, A, B, alpha, beta):
    """log N_min: there a = A N^-α alone is loss - E, so b = 0 and the
    model needs infinitely many tokens."""
    return math.log(A / (loss - E)) / alpha

def solve_optimum(loss, D_inf, *fit):
    """(N*, D*) minimizing lifetime_cost on the contour L(N, D) = loss: the
    root in log N of α a = β b (1 + D_inf / 3D), a = A N^-α, b = loss-E-a."""
    E, A, B, alpha, beta = fit

    def foc(log_N):  # positive below the optimum, negative above it
        N = math.exp(log_N)
        a = A * N ** -alpha
        b = loss - E - a
        inv_D = (b / B) ** (1 / beta)  # 1/D on the contour: 0 at N_min
        return alpha * a - beta * b * (1 + D_inf * inv_D / 3)

    lo = log_n_min(loss, *fit)
    hi = lo + 1
    while foc(hi) > 0:  # foc falls in N: step up until it changes sign
        hi += 1
    N = math.exp(optimize.brentq(foc, lo + 1e-9, hi, xtol=1e-14, rtol=1e-14))
    return N, contour_tokens(N, loss, *fit)
```

下一个单元格在两套拟合下，对三种需求求解该条件：没有需求、$10^{12}$ 个生成词元——大约与训练最优模型在训练中所读的一样多——以及 $10^{13}$。它还做两项检查。没有需求时，根必须与闭式一致；并且在从 $10^9$ 到 $10^{15}$ 个词元的需求网格上，最优大小必须下降。

```{.python .input #budgets-optimum-checks}
%%tab pytorch
LOSS, DEMANDS = 2.0, (0, 1e12, 1e13)  # target loss (nats), generated tokens
print(f'{"fit":>9} {"D_inf":>6} {"N*":>7} {"D*":>7} {"D*/N*":>6} '
      f'{"lifetime FLOPs":>15}')
for name, fit in FITS.items():
    for D_inf in DEMANDS:
        N, D = solve_optimum(LOSS, D_inf, *fit)
        print(f'{name:>9} {D_inf:>6g} {N / 1e9:6.1f}B {D / 1e12:6.2f}T '
              f'{D / N:6.0f} {lifetime_cost(N, D, D_inf):15.2e}')
err = 0.0
for fit in FITS.values():  # no demand: the closed form, eq_chinchilla_optimum
    N0, D0 = solve_optimum(LOSS, 0, *fit)
    err = max(err, abs(N0 / train_optimum(6 * N0 * D0, *fit)[0] - 1))
grid = np.logspace(9, 15, 25)  # generated tokens
falls = all(np.all(np.diff([solve_optimum(LOSS, x, *fit)[0] for x in grid])
                   < 0) for fit in FITS.values())
print(f'closed form at D_inf = 0: relative error {err:.1e}; '
      f'N* decreasing in demand: {falls}')
assert err < 1e-8 and falls
```

第一行是我们的手算。在 Hoffmann 的常数下，$10^{12}$ 个词元的需求把最优大小从 153 亿降到 115 亿个参数，$10^{13}$ 个词元把它降到 65 亿，而每个参数的词元数从 79 升到 143 再到 600。更小的模型是否值得它更长的训练？把最后一列，与训练最优模型在同一需求下会花费的相比较。在 $10^{13}$ 个词元处，153 亿参数的模型有一张 $1.1 \times 10^{23}$ 次浮点运算的训练账单，以及一张
$2 \cdot 15.3 \times 10^{9} \cdot 10^{13} \approx 3.1 \times 10^{23}$
的推理（inference）账单，合计 $4.2 \times 10^{23}$。终身最优点花费
$2.8 \times 10^{23}$。它在训练上多花超过三分之一，并省下推理账单的一半以上。

在 Besiroglu 等人的重新拟合下，方向相同而水平不同。它的最优模型大三倍，并且在表中每一个需求下，每个参数读四分之一的词元。

一个被许诺每个参数二十个词元的读者，可能在第一行的 79 处停住。在 Hoffmann 自己的常数下，二十根本不是一个常数。他们的两个指数不同，这让最优比值随预算向上漂移：在我们参考模型的计算量处它是 28，而在大约大四万倍的预算处它是 79。重新拟合的指数几乎相等，其比值在每一个预算处都停在二十附近。

两套常数都不描述我们的模型，也不描述读者很可能去训练的任何模型。两者都拟合到同一家族模型、在一份语料、用一个分词器的同一批运行。能够带走的是结构：需求把最优点沿等高线推向墙，速率由指数设定。表中的数字说明这一结构。它们不是真实模型的性质，也不应当被当作那样来引用。

### 成本对照模型大小（Cost against Model Size）

最优点有多尖锐？这个问题要紧，因为没有人在模型发布之前知道对它的需求。下一个单元格画出等高线上每一个模型在四种需求下的终身成本，从略高于墙到大约 200 亿个参数。

```{.python .input #budgets-lifetime-cost}
%%tab pytorch
hoff = FITS['Hoffmann']
N_min = math.exp(log_n_min(LOSS, *hoff))  # the smallest model reaching LOSS
Ns = N_min * np.logspace(0.25, 1.1, 200)  # 1.8 to 12.6 times N_min
Ds = contour_tokens(Ns, LOSS, *hoff)  # their tokens on the contour
levels = (0, 1e11, 1e12, 1e13)  # generated tokens
optima = [solve_optimum(LOSS, x, *hoff) for x in levels]
(N_c, D_c), (N_s, D_s) = optima[0], optima[-1]  # training-optimal, smallest
D_even = 3 * (N_s * D_s - N_c * D_c) / (N_c - N_s)  # equal lifetime cost
costs = {x: lifetime_cost(Ns, Ds, x) for x in (*levels, D_even)}
dots = [(n, lifetime_cost(n, d, x)) for (n, d), x in zip(optima, levels)]
crosses = [(n, lifetime_cost(n, d, D_even)) for n, d in (optima[0],
                                                          optima[-1])]
d2l.plot_lifetime_cost(Ns, costs, dots, crosses)
```

每一条曲线显示在 Hoffmann 的常数下达到损失 2.0 的那些模型的终身成本，圆点标出其最小值。从形状可以读出两件事。第一，最小值是浅的、并且不对称。在左边，四条曲线都陡峭地、并且一起朝 15 亿个参数处的墙上升，那里无论需求如何，训练账单都无界增长。在右边它们缓慢上升。在 $10^{13}$ 个词元的需求下，一个大小为最优两倍的模型一生大约多花费三分之一，而一个大小为最优一半的模型几乎花费两倍。朝更大模型的误差是便宜的。朝墙的误差则不是。

第二，小需求什么都不改变。$10^{11}$ 个词元的曲线几乎无法与没有需求的曲线区分开。当推理账单与训练账单可比时，需求开始要紧。由于一个生成的词元花费一个训练词元的三分之一，这发生在模型生成的词元是它所读的若干倍时。

虚线曲线回答规划者会问的一个问题：从哪一个需求起，更长的训练被收回？取两个完毕的设计：153 亿参数的训练最优点，以及 $10^{13}$ 个词元的最优点，它有 65 亿个参数并读三倍的词元。更小的模型训练更贵、每个生成词元更便宜，因此在某个需求处，二者一生花费相同。这就是*盈亏平衡需求*（break-even demand），虚线曲线就是为它画的，两个设计以等高的十字标出。这里它大约是
$2.3 \times 10^{12}$ 个词元，大约是更大模型在训练中所读的两倍。低于它，更小的模型收不回它额外的训练。

这里有一条告诫。我们把需求当作任务的一个性质，对每一个达到该损失的模型都相同。一个更小的模型可能对同一任务需要更长的提示或更多推理词元，而这抬高了恰恰使它有吸引力的那个需求。训练也会移动需求：在 :numref:`sec_lm_continued_pretraining` 里，在推理轨迹（reasoning traces）上训练的一个阶段，把模型对同一批问题的中位回复长度变成了三倍。

### 两套拟合之间的分歧（Disagreement between the Two Fits）

我们有两套常数，它们给出不同的答案。对照我们试图做出的决定来测量，它们有多不同？下一个单元格在两套拟合下，计算从 $10^9$ 到 $10^{14}$ 的需求的最优每个参数词元数。规划者可以在两方面出错：关于常数，以及关于需求。单元格比较这两种误差。在每一个需求处，它把两套拟合之间的间隙，放在任一拟合下需求大十倍所会造成的变化旁边。

```{.python .input #budgets-ratio-band}
%%tab pytorch
demand = np.logspace(9, 14, 41)  # generated tokens, 8 points per decade
ratio = {k: np.array([D / N for N, D in (solve_optimum(LOSS, x, *fit)
                                         for x in demand)])
         for k, fit in FITS.items()}
assert all(np.all(np.diff(r) > 0) for r in ratio.values())  # claim 4
gap = np.abs(np.log(ratio['Hoffmann'] / ratio['Besiroglu']))[:-8]
tenfold = np.max([np.abs(np.log(r[8:] / r[:-8])) for r in ratio.values()], 0)
wide = demand[:-8][gap > tenfold]
if len(wide):  # below the grid a 10x change in demand moves neither curve
    start = 'up to' if wide[0] == demand[0] else (
        f'from {d2l.fmt_power(wide[0])} to')
    print('the fits differ by more than a 10× change in demand moves them:'
          f' every D_inf {start} {d2l.fmt_power(wide[-1])}')
else:
    print(f'the fits differ by at most {np.exp(gap.max()):.1f}× (D_inf = '
          f'{d2l.fmt_power(demand[gap.argmax()])}), less than a 10× change '
          'in demand moves them')
d2l.plot_ratio_band(demand, ratio)
```

两条曲线并肩而行：在每一个需求处，两套拟合相差大约四倍。直到大约 $7 \times 10^{11}$ 个生成词元，把需求误判十倍，使最优比值移动的幅度，小于在两套拟合之间做选择。在那个范围内，知道模型将被使用多少，不如知道哪一套常数是对的更值钱。超过它，需求接手。从 $10^{12}$ 到 $10^{13}$ 个词元，最优比值在任一拟合下都增长四倍，而两套拟合之间的四倍因子停在原处。

因此本节不点名任何最优比值。当两个设计在一套拟合下以一种方式比较、在另一套下以另一种方式比较时，比较是未决的，并且最好如实说出来。也要记住，两套拟合是对同一实验的读数。一份新语料或一个新分词器，可能与两者都相差多于它们彼此之间的相差，这就是为什么我们会在本节结束之前拟合自己的运行。不过首先，浮点运算计数本身值得再看一眼。

## 测得的推理成本（Measured Inference Cost）

目标 :eqref:`eq_lm_bud_cost` 把一个生成词元的价格定为一个训练词元的三分之一，因为它计数浮点运算。然而 GPU 时间按秒计费，而一秒解码（decode）所完成的浮点运算，远少于一秒训练。:numref:`subsec_kv-cache-prefill-decode` 给出了原因：一步若为每条序列产生一个词元，就要从内存读出模型的每一个权重（weight），以便用它做少量算术。

### 一条解码屋顶线（A Decode Roofline）

让我们数一步解码对 $b$ 条序列的字节和运算，每条序列在其键值缓存（key–value cache, KV cache）里有 $T$ 个词元。这一步把全部 $N$ 个权重读一次，每个 $w$ 字节，无论批量（batch）如何。它读每一条序列的缓存，每个缓存词元 $k$ 字节，对应全部块的键和值。并且它对每条序列做 $2N$ 次浮点运算。设 $\beta_{\textrm{mem}}$ 为以每秒字节计的内存带宽（memory bandwidth）。这是 :numref:`sec_perf_model` 的 $\beta$，这里需要一个下标，因为 $\beta$ 已被定律的指数占用。设 $P$ 为以每秒浮点运算计的峰值算术速率。那么这一步所花的时间不能少于两个时间中较大的那个，一个给字节，一个给算术，

$$
t_{\textrm{mem}} = \frac{Nw + bTk}{\beta_{\textrm{mem}}},
\qquad
t_{\textrm{cmp}} = \frac{2Nb}{P},
$$

并且由于它产生 $b$ 个词元，解码速率至多是

$$
r_{\textrm{dec}} = \frac{b}{\max(t_{\textrm{mem}},\, t_{\textrm{cmp}})}
$$
:eqlabel:`eq_lm_bud_roofline`

每秒词元。这是 :numref:`sec_perf_model` 对一步解码的屋顶线（roofline），并且它把算术加到 :numref:`subsec_kv-cache-batching` 的界上。

两个时间中哪一个更大？暂时把缓存放在一边。在 bf16 下一个权重有 $w = 2$ 字节，因此批量 $b$ 的一步在 $2N$ 字节上做 $2Nb$ 次浮点运算，也就是每字节 $b$ 次浮点运算。RTX 4090 在 bf16 下提供 $P = 165$ TFLOP/s，并且按其数据表（datasheet）提供 1,008 GB/s 的带宽（:numref:`tab_gpu_specs`），因此它能在一个字节到达所需的时间里完成 164 次浮点运算。在批量 1 时，GPU 对它读的每一个字节做一次运算，而它本可以做 164 次。小批量解码受内存限制，而缓存只会使之更甚。

至于缓存，参考模型有 18 个块，每个块有 4 个宽度 64 的键值头。键和值每个数两字节，得到每个缓存词元
$k = 2 \cdot 18 \cdot 4 \cdot 64 \cdot 2 = 18{,}432$ 字节，因此 1,024 个词元的上下文（context）给 277 MB 的权重再加上 19 MB。单元格对参考模型以及 Qwen3 家族的三个已发布模型——0.6、1.7 和 40 亿个参数——计算批量 1 时的界。

```{.python .input #budgets-decode-roofline}
%%tab pytorch
BW = 1008e9  # RTX 4090 memory bandwidth, bytes/s (NVIDIA's specification)
PEAK = d2l.GPU_PEAK_BF16['NVIDIA GeForce RTX 4090']  # dense bf16 FLOP/s
MODELS = ('r2', 'Qwen/Qwen3-0.6B', 'Qwen/Qwen3-1.7B', 'Qwen/Qwen3-4B')
CTX = 1024  # tokens already in each sequence's cache

def decode_roofline(N, w, kv_bytes, ctx, batch, bw=BW, peak=PEAK):
    """Tokens per second of a decode step: the larger of the memory time
    (weights once, every sequence's cache) and the compute time."""
    t_mem = (N * w + batch * ctx * kv_bytes) / bw
    t_cmp = 2 * N * batch / peak
    return batch / np.maximum(t_mem, t_cmp)

arch = cfg.arch
kv_r2 = 2 * arch.L * arch.H_kv * arch.d_h * 2  # keys and values, 2 bytes each
shapes = d2l.decode_shapes(MODELS)  # parameters and cache bytes per token
assert shapes['kv_bytes'][0] == kv_r2
print(f'KV cache per token: {kv_r2:,} bytes (reference model)')
roof = decode_roofline(shapes['params'], 2, shapes['kv_bytes'], CTX, 1)
print('roofline at batch 1, context 1,024 (tok/s): ' + ', '.join(
    f'{m.split("/")[-1]} {r:,.0f}' for m, r in zip(MODELS, roof)))
```

按这条界，参考模型对单条序列大约可以每秒解码 3,400 个词元，4B 模型 123。在批量 1 时，这条界几乎就是带宽除以权重的字节：三十倍的权重给出大约三十分之一的速率。到目前为止这是算术。屋顶线是一条界而不是一个预言，下一个问题是一个真实的解码器（decoder）能靠近它多少。

### 测得的解码速率（Measured Decode Rates）

函数 `d2l.decode_rates` 返回曾经做过的测量：在一块 RTX 4090 上、其上没有别的东西在跑，并且随书发布。对每一个模型，以及对 1、8、32 和 128 条序列的批量，一份 1,024 个位置的缓存被填入随机的键和值，然后再解码 128 个词元。一步的时间不依赖于缓存里装着什么。128 步的时间除以 128，表报告三次重复的中位数。

这一步是为本测量写下的一个普通 PyTorch 函数，输出称之为*即时*（eager）。这里这个词的意思是，运算就是按写下的模型的那些，没有一个被编译器融合。它并不意味着 Python 把它们一个一个启动：这一步被记录一次为 CUDA 图（CUDA graph）并重放，因此主机（host）并不分别启动每一个计算核（kernel）（:numref:`subsec_comp-overhead`）。

表打印每秒词元，其最后一列把批量 1 的速率除以屋顶线。这条屋顶线与上一个单元格的在两处细节上不同。测量的一步读取 $1{,}024 + 128$ 个位置的整个缓存缓冲区（buffer）。并且带宽是这块卡上一次大复制所达到的 918 GB/s，我们在下一小节测量它，用来代替数据表的数。

```{.python .input #budgets-decode-rates}
%%tab pytorch
NEW_TOKENS = 128  # decode steps per timed repeat
dec = d2l.decode_rates(MODELS, batches=(1, 8, 32, 128), ctx=CTX,
                       new_tokens=NEW_TOKENS)
rates, box = dec.rates, dec.box.iloc[0]  # box: the card's constants
BW_ACH = d2l.copy_bandwidth(box, BW)  # what a large copy reaches (next cell)
assert BW_ACH <= BW  # no kernel beats the datasheet
# A step reads the whole cache buffer of CTX + NEW_TOKENS slots
rates['roofline'] = decode_roofline(rates['params'], 2, rates['kv_bytes'],
                                    CTX + NEW_TOKENS, rates['batch'],
                                    bw=BW_ACH)
d2l.show_decode_table(rates)
d2l.plot_decode(rates)
```

先读最后一列。在批量 1 时，参考模型达到其屋顶线的四分之一，4B 模型达到五分之四。界被错过了，并且对最小的模型错过得最多。我们把下一小节献给这个间隙。

然后沿一行读。八条序列每秒解码的词元大约是一条的六倍。权重为整个批量只读一次，因此一步的最大部分是共享的。然而批处理（batching）并不免费。批量 8 的一步花费批量 1 的一步的 1.2 到 1.5 倍，因为先前读一份缓存的地方现在读八份。:eqref:`eq_lm_bud_roofline` 的字节计数预言 1.15 到 1.7。并且增益会消退：从批量 32 到批量 128，参考模型以四倍的序列得到 1.7 倍。在批量 128 时，它的一步读取 2.7 GB 的缓存和 0.28 GB 的权重。一个在我们数它的参数时还小的模型，在我们数它的用户让它记住什么时就不再小了。这就是为什么单凭参数个数是服务成本的一个糟糕度量。

最后一行的破折号是另一种限度。带 128 份缓存的 4B 模型装不进这块卡的 24 GB。容量决定哪些批量存在，带宽决定它们跑得多快。在图里，虚线屋顶线随缓存增长而弯下来，三个较小模型的测得曲线向它们靠拢。一步花得越久，其固定成本就越不要紧，而这些固定成本是我们的下一个题目。

### 批量 1 的一步的解剖（Anatomy of a Batch-1 Step）

为什么批量 1 的一步所花的时间，可达其字节所要求的四倍？一条对一个模型错过四倍、对另一个错过四分之一的界，在我们知道它漏掉了什么之前用处不大。它漏掉两件事，并且两者都可以测量。

第一是带宽本身。数据表的 1,008 GB/s 是内存接口所能交付的。要看一个计算核得到什么，我们把一块 2 GiB 的缓冲区从 GPU 内存的一处复制到另一处。一次复制读每一个字节并写下它，因此它搬动缓冲区大小的两倍。

第二是一步由许多运算组成，一串从几百到一千多个计算核：矩阵乘积、归一化（normalization）、加法、位置编码（positional encoding）的旋转、写入缓存的复制。:numref:`sec_perf_model` 表明，从 Python 启动的一次运算，在做任何工作之前大约花费十微秒，并且
:numref:`subsec_comp-overhead` 表明，CUDA 图去掉其中由主机贡献的那一部分。仍有东西剩下，因为每一个计算核仍必须在 GPU 上启动、运行并结束。我们用一张 1,000 个计算核的 CUDA 图测量剩下的部分，每一个计算核把两个数相加。设 $c$ 为每个计算核的这一成本，$n_k$ 为一步里计算核的个数，在一份剖析器（profiler）轨迹里计数。那么批量 1 的一步应当大约花费

$$
t_{\textrm{step}} \approx \frac{Nw + Tk}{\beta_{\textrm{mem}}} + n_k\,c,
$$
:eqlabel:`eq_lm_bud_step`

其中 $\beta_{\textrm{mem}}$ 用测得的带宽。第一项随模型大小增长。第二项随其运算个数增长，也就是随其深度而不是随其宽度。

单元格打印这块卡的两个常数和两张表。第一张表把两项放在测得的一步旁边。第二张表以三种方式跑同一步。*即时*是上一个单元格的测量。*编译*在图被记录之前，把这一步交给 `torch.compile`，它把逐元素（elementwise）运算的链融合成单个计算核（:numref:`sec_compilation`）。*专用*是一个为解码写下的服务引擎。我们使用 vLLM :cite:`Kwon.Li.Zhuang.ea.2023`，也就是在 :numref:`sec_lm_rag` 里跑评判模型的那个引擎，版本以输出所点名的为准。它在这里作为其种类的一个例子，这一列并不是引擎的排名。

```{.python .input #budgets-anatomy-of-a-batch-1-step}
%%tab pytorch
one = rates[rates['batch'] == 1].set_index('model')
st = dec.stacks.set_index('model')  # rows by model size
step_bytes = 2 * one['params'] + (CTX + NEW_TOKENS) * one['kv_bytes']
anatomy = pd.DataFrame(dict(
    weights_mb=2 * one['params'] / 1e6,
    kernels=st['eager_ops'],  # GPU operations of one eager step
    bytes_ms=1e3 * step_bytes / BW_ACH,  # bytes over the copy bandwidth
    fixed_ms=1e-3 * st['eager_ops'] * box['kernel_us']))  # n_k · c
anatomy['model_ms'] = anatomy['bytes_ms'] + anatomy['fixed_ms']
anatomy['eager'] = one['ms']  # measured: CUDA graph of the eager step
anatomy['compiled'] = st['compiled_ms']  # fused by torch.compile
anatomy['compiled_kernels'] = st['compiled_ops']  # its GPU operations
anatomy['dedicated'], anatomy['stack'] = st['dedicated_ms'], st['dedicated']
d2l.show_decode_anatomy(anatomy, box, BW)
d2l.plot_decode_anatomy(anatomy)
```

一次大复制达到 918 GB/s，即数据表的 91%，其二十次重复的四分位数舍入到同一个数。这就是属于屋顶线的带宽，上一张表已经用了它。CUDA 图里的一个计算核即使几乎无事可做，也花费 0.85 微秒。那不到从 Python 启动的十分之一，并且它不是零。

现在看第一张表。参考模型有 277 MB 的权重，每步启动 770 个计算核。读它的字节花费 0.32 ms，启动它的计算核花费 0.66 ms。这一步花在让计算核上路的时间，是花在屋顶线所计数的访存量（memory traffic）上的两倍。对 4B 模型，权重增长了三十倍而计算核仅仅翻倍，因此字节花费 8.9 ms、计算核 1.35 ms。沿表往下，固定成本在测得一步中的份额从大约一半降到大约八分之一。这就是为什么最小的模型错过其屋顶线最多：一个更窄的模型并不启动更少的计算核。四个模型有 18、28、28 和 36 个块，并且每一个无论宽度如何，每块大约启动 44 个计算核。

两项何时相等？当权重的字节花费与计算核一样久。对一千个计算核，那是
$0.85\,\textrm{ms} \times 918\,\textrm{GB/s} \approx 780$ MB，或 bf16 下 3.90 亿个参数。在大约 4 亿个参数以下，这块卡上批量 1 的一步解码主要由计算核启动组成。

两项并不能解释一切。它们的和对两个较大模型落在测得一步的 15% 以内，对两个较小模型则短缺大约四分之一：参考模型 0.4 ms，Qwen3-0.6B 0.7 ms。除以计算核个数，短缺在每一行都接近每个计算核半微秒。仿佛一个做真实工作的计算核，启动和结束的花费多于一个把两个数相加的。那是一个猜测。若它们的计算核以低于一次复制的带宽读取权重，两个较大模型也会显示出同样的短缺，而我们没有测量这段时间去了哪里。

第二张表显示可以做什么。编译把计算核个数砍到大约三分之一，这一步对参考模型缩短一半，对 4B 模型缩短六分之一。4B 模型编译后的一步花费 9.4 ms，对照其字节单独的 8.9 ms。在这个大小上，一个融合其计算核的解码器跑在带宽界的几个百分点之内，而剩下还能赚的，必须来自搬动更少的字节。

专用引擎对三个 Qwen3 模型比即时步更快：最小的快三分之一，最大的快七分之一。对两个较大的，它与编译步相符到几个百分点以内。对参考模型，它比我们普通的即时步更慢，1.42 对照 1.34 ms。一个服务引擎在每一步都在主机上做工作，例如调度请求和采样词元。一个可能的原因是，这项工作在 4B 模型的 9 ms 旁边看不见，在 0.3 ms 的权重旁边就不再小了。我们没有单独测量它。

在图里，每一根条把两项作为即时步的份额堆叠，标记显示三次测得的步。应当选什么？对一个几亿参数、一次解码一条序列的模型，计算核比字节更要紧，这一步应当被编译。对一个几十亿参数的模型，这一步就是它的字节。那里的选项是更大的批量，以及占用更少字节的权重。

对预算而言，解剖带着一条警告。终身目标按与 $N$ 成比例给一个生成词元收费，因此一个大小减半的模型以一半的成本生成。在批量 1、并且在几亿个参数以下，这并不是这块卡所做的。一个更窄的模型启动同样多的计算核，其一步几乎并不更短。在那个区制（regime）里，目标许诺从小模型得到的节省，GPU 并不交付。

### GPU 秒下的最优点（The Optimum in GPU-Seconds）

我们现在可以用一种单位说出两张账单：一块 RTX 4090 的秒，并再次求解这个问题。对训练，我们取参考运行测得的吞吐量（throughput），其模型浮点运算利用率（model FLOPs utilization, MFU）为 0.55（:numref:`sec_lm_reference_model`）。我们假定另一个大小的模型以同样的利用率训练，因此其每个词元的秒数与 $N$ 成比例。对解码，我们假定模型在批量 32 而不是批量 1 下被服务。大到要紧的需求来自许多同时的用户，而一台服务器把他们的请求收集成批量。这里我们不能直接使用测量，因为最优点落在 50 亿到 150 亿个参数之间，而我们能在这块卡上测量的最大模型有 40 亿。因此我们在批量 32 下使用屋顶线 :eqref:`eq_lm_bud_roofline`，带 4B 模型的缓存，作为对 $N$ 的依赖的一个公式，并把它乘以 4B 模型所达到的这条屋顶线的分数 $\eta$。在这个批量下计算核成本所剩下的，包含在 $\eta$ 里。（穿过四个测得速率的一条幂律会更差。它会把小模型的斜率——它们在批量 32 的步主要是缓存——延续进一个步主要是权重的范围。）

两个假定都是大胆的。一个一百亿参数的模型，不能在一块 24 GB 内存的卡上以任何有用的速度训练，而我们给它定价，仿佛它可以。计算是用这块卡的货币做的，而不是在这块卡上做的。

```{.python .input #budgets-measured-optimum}
%%tab pytorch
log = d2l.reference_run_log()  # r2's training log, or its labelled stand-in
train = d2l.training_rate(log)  # GPU-seconds per token at train.N
big = rates[rates['batch'] == 32].iloc[-1]  # the largest model, batch 32
measured = not math.isnan(big['tok_s'])
eta = big['tok_s'] / big['roofline'] if measured else 1.0  # its efficiency

def decode_seconds(N):  # GPU-seconds per generated token at batch 32
    return 1 / (eta * decode_roofline(N, 2, big['kv_bytes'],
                                      CTX + NEW_TOKENS, 32, bw=BW_ACH))

def gpu_seconds(N, D, D_inf):  # lifetime GPU-seconds on one RTX 4090
    return D * train.seconds * N / train.N + D_inf * decode_seconds(N)

def measured_optimum(loss, D_inf, *fit):
    """N* minimizing gpu_seconds on the contour, searched in log N."""
    def log_cost(log_N):
        N = math.exp(log_N)
        return math.log(gpu_seconds(N, contour_tokens(N, loss, *fit), D_inf))
    lo = log_n_min(loss, *fit)
    return math.exp(optimize.minimize_scalar(
        log_cost, bounds=(lo + 1e-6, lo + 10), method='bounded',
        options=dict(xatol=1e-9)).x)

print(f'{"D_inf":>6} {"N* (FLOPs)":>11} {"N* (GPU-s)":>11} {"ratio":>6}')
for D_inf in (1e11, 1e12, 1e13):
    N_f = solve_optimum(LOSS, D_inf, *hoff)[0]
    N_t = measured_optimum(LOSS, D_inf, *hoff)
    print(f'{d2l.fmt_power(D_inf):>6} {N_f / 1e9:10.1f}B {N_t / 1e9:10.1f}B '
          f'{N_t / N_f:6.2f}')
print(f'training at MFU {train.mfu:.2f}; decode at batch 32: roofline × '
      + (f'{eta:.2f} ({big["model"].split("/")[-1]} measured)' if measured
         else '1 (rates pending)'))
```

最后一行解释这张表。训练跑在这块卡峰值算术的 0.55。批量 32 的解码对 4B 模型达到其屋顶线的 0.77，而那条屋顶线是内存的一条界：每秒 1,684 个词元、每个 $2N$ 次浮点运算，大约是 14 TFLOP/s，不到峰值的十分之一。

这对两个价格做什么？取 4B 模型。一个生成词元花费一秒的 1/1,684，或 0.6 ms。参考运行在四块卡上为 31.5 亿个词元需要 3.8 小时（:numref:`sec_lm_reference_model`），也就是每个词元大约 17 微秒的 GPU 时间。4B 模型大 29 倍，因此在同样的利用率下，它的一个训练词元大约要 0.5 ms。以这块卡的秒计，一个生成词元因此大约花费与一个训练词元一样多，而浮点运算计数说的是三分之一。

最优点随之移动，并且比人们现在可能预期的更少。在 $10^{12}$ 和 $10^{13}$ 个生成词元处，最优模型比浮点运算计数下大约小六分之一和五分之一。在 $10^{11}$ 个词元处，两者相符到 4% 以内，因为这么小的需求一开始就几乎没有移动最优点。当一个生成词元的权重已经变成三倍时，移动为何如此温和？有两个原因。解码时间的一部分并不随模型缩小。在批量 32 时，4B 模型的一步在 8 GB 权重旁边读取大约 5 GB 的缓存，而计算把同样的缓存记到任何大小的模型上。只有随 $N$ 增长的那一部分价格才能移动最优点，而这一部分大约是一个训练词元的 0.7：浮点运算计数那个三分之一的两倍，而不是三倍。并且最优点无论如何都对需求反应温和。我们在上面看到，十倍的需求使最优模型缩小不到一半。

这次计算的需求只计数生成的词元。一段提示在其全部位置上的一遍里被处理，这与训练一样受算术限制（:numref:`subsec_kv-cache-prefill-decode`）。因此它的词元应当靠近浮点运算计数给它们的那个训练词元的三分之一。我们在这里没有测量一次预填充（prefill）。

移动的方向是普遍的。解码受内存限制，而训练主要是算术，因此秒的计数把最优点推向小模型，比浮点运算的计数推得更远。移动的大小属于这块卡、这个批量、这个上下文和这个解码器。在另一块加速器上，带宽、峰值及其比值都不同，并且一个大模型被摊到若干设备（device）上。速率依赖于什么，是 :numref:`chap_lm_hardware` 的题目。

## 重复数据（Repeated Data）

本节的每一个最优点都比规则要求更多词元：在 Hoffmann 常数下的手算情形里，每个参数 600 代替 79，以及 :numref:`tab_lm_bud_released` 里的数千。它们从哪里来？好文本是有限的（:numref:`chap_lm_data`），一次需要比它拥有的更多词元的运行，必须把其中一些再读一遍。
:numref:`subsec_lm_mix_temperature` 引入了 :citet:`Muennighoff.Rush.Barak.ea.2023` 对一个重复词元值多少的估计。若 $U$ 个不重复词元被读 $E$ 轮（epoch），也就是带 $R = E - 1$ 次重复，模型学到的大约与从

$$
D' = U + U R^* \left(1 - e^{-R/R^*}\right)
$$
:eqlabel:`eq_lm_bud_effective`

个新鲜词元学到的一样多，其中 $R^* \approx 15.4$ 是作者拟合到其运行的一个常数。（本小节的 $E$ 计数轮，如 :numref:`subsec_lm_mix_temperature`。它不是代码里的 `E`，后者是下限 $L_\infty$。）这一形式是实验的一份摘要，没有推导。其导数是规划者所需要的。在第 $E$ 轮再多一轮，加上 $dD'/dE = U e^{-(E-1)/R^*}$ 个有效词元，因此一轮的价值，以新鲜文本的轮来测量，在 $R^*$ 轮的尺度上指数衰减。单元格以两种方式检查 `d2l.effective_tokens`，即 :numref:`subsec_lm_mix_temperature` 的函数：一轮必须值 $U$，并且导数必须与有限差分（finite differences）一致。然后它在第 4、第 16 和第 40 轮求导数。

```{.python .input #budgets-repeated-data}
%%tab pytorch
U, R_star = 1.0, 15.4  # unique tokens (one unit); Muennighoff et al.'s R*
def eff(epochs):  # effective tokens D' of U unique tokens repeated
    return d2l.effective_tokens(U, epochs, r_star=R_star)

print(f'effective tokens at one epoch equal U: {eff(1.0) == U}')
epoch, h = np.array([4.0, 16.0, 40.0]), 1e-5  # epochs, step
fd = (eff(epoch + h) - eff(epoch - h)) / (2 * h)
marginal = U * np.exp(-(epoch - 1) / R_star)  # dD'/dE above one epoch
print(f'derivative vs finite differences: {np.abs(fd - marginal).max():.1e}')
print("marginal value dD'/dE at epoch 4 / 16 / 40: " + ' / '.join(
    f'{m:.2f}' for m in marginal) + ' of a fresh epoch')
epochs = np.linspace(1, 60, 237)
d2l.plot(epochs, [epochs * U, eff(epochs), np.full_like(epochs,
                                                       U * (1 + R_star))],
         'epochs over U unique tokens', "effective tokens D' / U",
         legend=['fresh data', 'repeated', 'limit U(1 + R*)'],
         fmts=('k:', '-', 'k--'), ylim=(0, 25), figsize=(4.5, 3))
```

第四轮仍值新鲜一轮的 0.82。第十六轮值 0.38，第四十轮值 0.08，即新鲜一轮的十二分之一。价值继续下降，因此从第四十轮起，大约需要再走 26 遍，才能学到与一轮新文本一样多，而此后可能跟随的全部遍数合计值 1.2 轮。在图里，有效词元很早就离开新鲜数据的点线，并在虚线极限 $U(1 + R^*) = 16.4\,U$ 之下变平。无论一份语料被读多少次，它从不值多于 16.4 份其大小、各读一次的语料。接近极限也很贵：十轮新鲜文本的价值，要 14.5 轮重复文本。

这何时会咬人？假定一份像 :numref:`tab_lm_bud_released` 里最大的那样的预算，36 万亿个词元，必须从 9 万亿的池里抽取，大约是 :numref:`subsec_lm_mix_cases` 所描述的池的大小。（配对是我们的：预算是一个模型的，池是另一个的。）那是四轮，并且按 :eqref:`eq_lm_bud_effective` 它们值 3.7 轮新鲜文本。大约 7% 的损失不会让任何规划者失眠。警告关乎进入几十轮的那些运行，而那些是文本很少的人的运行。

对预算而言，这意味着等高线的 $D$ 计数有效词元，而训练账单计数被处理的词元 $UE$。有足够新鲜文本时两者一致，本节没有任何东西改变。当文本短缺时，$\Delta_D$ 的每一次进一步降低都比定律所说的更贵，并且在 $\Delta_D = B\,(16.4\,U)^{-\beta}$ 以下，无论花费多少都得不到。墙向右移，最优点向更大的模型移回。练习 :exref:`ex_lm_budgets-repeated` 把这一点算出来。

## 在阶梯上拟合定律（Fitting the Law on the Ladder）

到目前为止的每一个最优点，都是用别人拟合到其他模型、在另一份语料、用另一个分词器的常数算出来的，并且两套已发表的集合相差四倍。凡是规划一次真实运行的人，都把定律拟合到他们自己的小运行并外推。我们有条件试一试。:numref:`subsec_lm_ref_ladder` 给我们留下了*阶梯*（ladder）：三个更小的模型，2,500 万、5,400 万和 8,800 万个参数，用参考模型的配方、以其一半的批量训练，以及参考模型本身。四个里的每一个都在大约每个参数 5、10 和 20 个词元处完毕。两个更短的预算，是由从运行的平稳阶段分支出的一次学习率（learning rate）衰减完毕的，平稳阶段是预热（warmup）与衰减之间学习率恒定的那一段。十二次运行能告诉我们常数吗？

### 阶梯的点（The Ladder's Points）

单元格列出十二个点。每一个都是一次完毕的运行，其学习率衰减到零，并且全部在同一批留出（held-out）词元上评估。

```{.python .input #budgets-ladder-points}
%%tab pytorch
pts = d2l.ladder_points()  # 21.2's ladder: finished and plateau points
fin = pts[pts['finished']].reset_index(drop=True)
print(f'{"size":>11} {"N":>6} {"tokens":>7} {"D/N":>5} {"val loss":>8}')
for r in fin.itertuples():
    print(f'{r.size:>11} {r.N / 1e6:5.0f}M {r.tokens / 1e9:6.2f}B '
          f'{r.tokens_per_param:5.1f} {r.val_loss:8.3f}')
```

大小跨越 5.5 倍，从 2,500 万到 1.38 亿个参数，词元跨越 25 倍，从 1.3 亿到 31.5 亿。损失从 4.6 降到 3.0 奈特。有十二个点和五个常数（$L_\infty$、$A$、$B$、$\alpha$ 和 $\beta$），还剩七个自由度（degrees of freedom）。两个跨度在下面会要紧。也要注意这里 $N$ 计数什么：全部参数，包括绑定嵌入（tied embedding）。嵌入是参考模型的 18%，并且是阶梯最小模型的一半，一道练习问这对拟合做什么。

### 拟合 Chinchilla 形式（Fitting the Chinchilla Form）

我们遵循 Hoffmann 等人的程序。定律被拟合到损失的对数，那里 :eqref:`eq_lm_bud_law` 的右边变成三个指数之和的对数。残差（residual）经由 Huber 损失进入，它对低于阈值的残差是二次的，这里是 $10^{-3}$，超过它则是线性的，因此一个坏点不能左右拟合。我们的残差将证明超过阈值的十倍，因此对我们而言，拟合主要最小化绝对偏差。目标有平坦方向和若干局部极小值。因此它由 L-BFGS :cite:`Liu.Nocedal.1989` 从许多起点最小化，并保留最好的结果。第一个单元格定义定律以及带其梯度（gradient）的目标，第二个定义搜索。

```{.python .input #budgets-fitting-the-chinchilla-form-1}
%%tab pytorch
def law(N, D, E, A, B, alpha, beta):  # eq_chinchilla_law
    return E + A / N ** alpha + B / D ** beta

def huber_objective(p, logN, logD, logL, delta=1e-3):
    """Huber loss of the residuals LSE(e, a − α log N, b − β log D) − log L,
    and its gradient in p = (e, a, b, α, β)."""
    e, a, b, alpha, beta = p
    terms = np.stack([np.full_like(logN, e), a - alpha * logN,
                      b - beta * logD])
    lse = np.logaddexp.reduce(terms, axis=0)  # log of the law's loss
    r = lse - logL
    g = np.exp(terms - lse) * np.clip(r, -delta, delta)  # softmax × ψ(r)
    grad = np.r_[g.sum(1), -g[1] @ logN, -g[2] @ logD]
    return special.huber(delta, r).sum(), grad
```

```{.python .input #budgets-fit-law}
%%tab pytorch
BOUNDS = [(-2, 3), (-5, 40), (-5, 40), (0, 3), (0, 3)]  # e, a, b, α, β
HOFFMANN_STARTS = np.stack(np.meshgrid(  # e, a, b, α, β: their grid
    np.arange(-1, 1.5, 0.5), np.arange(0, 30, 5), np.arange(0, 30, 5),
    np.arange(0, 2.5, 0.5), np.arange(0, 2.5, 0.5)), -1).reshape(-1, 5)
TOL = dict(ftol=1e-15, gtol=1e-14, maxiter=5000)  # the loss is about 1e-5

def fit_law(N, D, L, init=None, seed=0):
    """(E, A, B, α, β) minimizing huber_objective within BOUNDS (which keep
    exp() finite when a ladder cannot pin an exponent), refined from the 8
    best of HOFFMANN_STARTS, or from the 2 best of init and 7 perturbations
    of it."""
    data = np.log(N), np.log(D), np.log(L)
    if init is None:
        starts, refine = HOFFMANN_STARTS, 8
    else:
        p = np.r_[np.log(init[:3]), init[3:]]
        noise = np.random.default_rng(seed).standard_normal((7, 5))
        starts = np.clip(p + np.r_[np.zeros((1, 5)), 0.1 * noise],
                         *np.array(BOUNDS).T)
        refine = 2
    best = np.argsort([huber_objective(s, *data)[0] for s in starts])
    fit = min((optimize.minimize(huber_objective, starts[i], data, jac=True,
                                 method='L-BFGS-B', bounds=BOUNDS,
                                 options=TOL) for i in best[:refine]),
              key=lambda res: res.fun)
    return (*np.exp(fit.x[:3]), *fit.x[3:])
```

`fit_law` 有一个容易漏掉的细节，本节其余部分依赖于它。目标很小。一个在对数里残差为 0.01 的点，对它贡献大约 $10^{-5}$，十二个点合计大约 $10^{-4}$。SciPy 的 L-BFGS 例程在梯度的任何分量都不超过 $10^{-5}$ 时停止，或在一步使目标下降少于大约 $2 \times 10^{-9}$ 时停止。两个阈值都不随一个本身如此之小的目标而缩小。因此用其默认设定，例程过早宣布收敛，而拟合仍靠近其起点，结果依赖于它从哪里开始。`TOL` 里的设定把两条规则收紧许多个数量级。主拟合随后在 Hoffmann 等人网格的 4,500 个起点上求目标，并精炼最好的八个。当拟合被重复许多次时，我们会再次遇到停止规则。

```{.python .input #budgets-fitting-the-chinchilla-form-2}
%%tab pytorch
d2l.show_ladder_label(fin)  # a stand-in ladder's numbers carry its label
N, D, L = (fin[c].to_numpy(float) for c in ('N', 'tokens', 'val_loss'))
params = fit_law(N, D, L)
dof = len(L) - len(params)
rms = math.sqrt(np.sum((L - law(N, D, *params)) ** 2) / dof)
print('E = {:.2f}, A = {:.3g}, B = {:.3g}, α = {:.2f}, β = {:.2f}'.format(
    *params))
print(f'residual RMS: {rms:.4f} nats ({dof} degrees of freedom)')
```

拟合把下限放在 2.89 奈特，两个指数都靠近 0.8，超过已发表值的两倍。在我们据此做出任何事情之前，看残差和下限。残差是 0.05 奈特，是小型预设在 :numref:`subsec_lm_ref_noise` 里显示出的 0.012 奈特的种子散布的若干倍。这些点并不只因偶然围绕拟合曲面散布。在这个范围上，它们并不完全具有它的形状。失配的大部分坐在两个点上：参考模型最短和最长的预算，它也是唯一以其他模型两倍批量训练的那个大小。

并且 2.89 的下限只比阶梯最好的模型低 0.125 奈特。它说没有任何模型，无论多大、无论训练多久，能把我们 1.38 亿个参数改进超过八分之一奈特。这很难相信。仅阶梯的最后一步，从 8,800 万到 1.38 亿个参数、各大约二十个词元，就把损失降低了 0.15 奈特。有这么高的下限，剩下的损失很小，指数必须很陡才能产生它们。一个更低的下限配更缓的指数，也许几乎同样好地描述这十二个点。是否如此，是我们可以向程序本身提出的一个问题。

### 已知指数的恢复（Recovery of Known Exponents）

假定定律精确成立，带我们刚刚拟合的常数，并且我们的运行与它只相差 0.05 奈特的噪声、此外别无其他。程序会再次找到指数吗？这是一个关于程序和关于设计的问题，也就是关于跑了哪些大小和预算。它可以在不训练任何东西的情况下回答。单元格在同样十二个对 $(N, D)$ 上模拟 200 条阶梯，带残差大小的高斯噪声，并重新拟合每一条。一次重新拟合并不重复网格上的搜索。它从拟合常数及其七次随机扰动出发，并精炼最好的两个。

停止规则在这里最要紧。所有重新拟合都从同一处开始。若它们过早停止，它们都会停在附近，而它们的散布——我们的不确定性度量——会显得远小于实际。一个过早停止的优化器（optimizer）制造信心。

```{.python .input #budgets-recovery}
%%tab pytorch
d2l.show_ladder_label(fin)
rng = np.random.default_rng(0)
sims = np.array([fit_law(N, D, law(N, D, *params) + rng.normal(
    0, rms, len(L)), init=params)[3:] for _ in range(200)])
for j, name in enumerate(('α', 'β')):
    lo, med, hi = np.percentile(sims[:, j], [5, 50, 95])
    pinned = '' if hi - lo <= 0.3 else '; the ladder cannot pin this exponent'
    print(f'recovered {name}: median {med:.2f} (true {params[3 + j]:.2f}), '
          f'90% range [{lo:.2f}, {hi:.2f}]{pinned}')
```

在中位数上，重新拟合返回放进去的东西：$\alpha$ 为 0.74，$\beta$ 为 0.84，对照 0.74 和 0.82。这算不上什么壮举，因为每一次重新拟合都从真实常数出发。并且我们有一条阶梯，那是一次抽取，而各次抽取相距很远。十次里有九次，$\alpha$ 的恢复值落在 0.04 与 2.44 之间，六十倍。词元指数 $\beta$ 被保持在 0.63 与 1.04 之间，这更好，仍是 0.4 的范围。单元格按它的规则——90% 范围不应宽于 0.3——把两者都报告为未钉住。

两个指数之间的差别有一个朴素的原因。阶梯的词元变化 25 倍，并且每一个大小都在三个预算上被看到。大小变化 5.5 倍。在这么短的范围上，一个常数加一条幂律，在 $\log N$ 里几乎是一条直线。一条直线有两个参数，而定律在它上面花三个：下限 $L_\infty$、常数 $A$ 和指数 $\alpha$。它们可以彼此交换，拟合几乎不变。注意这项测试有多慷慨。定律按构造为真，噪声是高斯的，每一次重新拟合都从真实常数出发，而指数仍然无法被恢复。

### 指数的区间（Intervals for the Exponents）

模拟假定定律是对的。自助法（bootstrap）:cite:`Efron.1979` 并不如此：它对测得的点重采样。我们保持四个大小，并在每个大小之内，有放回地抽出其三个预算中的三个。这做 1,000 次，每次重新拟合，拟合指数的第 2.5 和第 97.5 百分位数构成一个 95% 区间。

```{.python .input #budgets-intervals}
%%tab pytorch
simulated = d2l.show_ladder_label(fin)
RESAMPLES = 1000  # 500 if cells 12-17 exceed 90 s on the committed ladder
rng = np.random.default_rng(1)
by_size = [np.flatnonzero(fin['size'] == s) for s in fin['size'].unique()]
draws = [np.concatenate([rng.choice(i, len(i)) for i in by_size])
         for _ in range(RESAMPLES)]  # budgets resampled within each size
boot = np.array([fit_law(N[i], D[i], L[i], init=params) for i in draws])
inside = {}
print(f'95% intervals from {RESAMPLES:,} resamples')
for j, name in ((3, 'α'), (4, 'β')):
    lo, hi = np.percentile(boot[:, j], [2.5, 97.5])
    inside[name] = [k for k, fit in FITS.items() if lo <= fit[j] <= hi]
    print(f'{name}: {params[j]:.2f} [{lo:.2f}, {hi:.2f}]; ' + ', '.join(
        f'{k} {fit[j]:g}' for k, fit in FITS.items()))
count = {2: 'both fits', 1: 'one fit', 0: 'neither fit'}
if simulated:  # generated from Hoffmann's constants: containment is circular
    print("simulated ladder: generated at Hoffmann's α and β, so no verdict")
else:
    print('published value inside the 95% interval: ' + '; '.join(
        f'{n} {count[len(k)]}' + (f' ({k[0]})' if len(k) == 1 else '')
        for n, k in inside.items()))
```

自助法在 $\alpha$ 上与模拟一致，其区间从 0.05 到 2.45，并且它对 $\beta$ 更不确定，从 0.18 到 0.99。输出的最后一行说，已发表的指数落在两个区间之内。很容易把这报告为与 Chinchilla 一致，而那会是错的。$\alpha$ 的区间也包含 0.1 和 2。一个几乎包含一切的区间什么都不确认：我们的阶梯与已发表指数相容，因为它与几乎任何指数都相容。

### 一个留出的点（A Withheld Point）

若拟合不能告诉我们它的指数，它至少能预言一个损失吗？恰当的测试是一次拟合没有见过的运行，而我们之中最难的选择是阶梯的角落：参考模型在其完整预算上，最大的模型带最多的词元。我们把它留出，用一次完整搜索拟合另外十一个点，并预言第十二个。区间来自碰巧不含该点的自助法重采样，每一次都给其预言加上残差大小的噪声。它不如预言干净：那些重新拟合从对全部十二个点的拟合出发，因此区间对它本应覆盖的那个点并不完全盲目。

```{.python .input #budgets-withheld}
%%tab pytorch
d2l.show_ladder_label(fin)
rng = np.random.default_rng(2)
w = int(np.lexsort((D, N))[-1])  # the largest model's largest budget
keep = np.arange(len(L)) != w
p_w = fit_law(N[keep], D[keep], L[keep])  # a full search: no start saw w
pred = law(N[w], D[w], *p_w)
out = [law(N[w], D[w], *p) + rng.normal(0, rms)
       for p, i in zip(boot, draws) if w not in i]
lo, hi = np.percentile(out, [2.5, 97.5])
print(f'predicted {pred:.3f} [{lo:.3f}, {hi:.3f}], measured {L[w]:.3f} '
      f'({len(out)} resamples without it)')
d2l.plot_ladder_fit(fin, lambda n, d: law(n, d, *p_w), w, (pred, lo, hi))
```

预言是 3.10 奈特，测量是 3.015，从 2.96 到 3.25 的区间包含它。因此拟合误差 0.08 奈特，偏悲观，对一次词元几乎是它所见任何运行两倍的运行。同一拟合分不清指数 0.1 与指数 2。两个陈述同时成立，下限、常数与指数之间的权衡是原因。三者的许多组合，在数据区域上描述几乎同一张曲面。它们在那里以及附近对损失一致，对常数则不一致。拟合到一条小阶梯的缩放定律（scaling law），是损失的一个尚可的预测器，却是其自身常数的一个糟糕证人。

我们也不应当把预言看得太重。其区间在每一侧宽 0.14 奈特，那是阶梯两个最大大小之间的差别。并且在图里，三个较大大小的拟合曲线，在右边缘彼此落在大约十分之一奈特之内。拟合对进一步的大小期望很少，而留出的运行做得比那更好。对全部十二个点的拟合并不期望更多。我们注意到它错过恰恰这个点，并且它错过的幅度几乎一样。一个最小化绝对偏差的拟合，无论看见该点与否，都不会朝单个点弯曲。

### 平台点（Plateau Points）

还有一项检查关乎哪些点可以进入拟合。阶梯的每一次衰减，都从该运行平稳阶段里的一个状态分支出来，那里学习率仍在其峰值。有八个这样的状态，每个大小两个，输出称之为*平台点*（plateau points）。使用它们很诱人：二十个点代替十二个，并且没有成本。但是一个学习率尚未衰减的模型不是一个完毕的模型。在参考运行里，仅衰减就把损失降低大约 0.11 奈特（:numref:`sec_lm_reference_model`），是种子散布的九倍。

警告是旧的。:citet:`kaplan2020scaling` 从一套长调度的中间检查点（checkpoint）读取其短预算的损失，Hoffmann 等人指出这样的损失太高，并使数据看起来不如它实际上那么有用（:numref:`sec_scaling-laws`）。后来的再分析把两项研究之间分歧的大部分归因于其他原因，其中包括嵌入是否被计数，以及小模型如何被调
:cite:`Pearce.Song.2024,Porian.Wortsman.Jitsev.ea.2024`。一个未完毕的点有偏，这一点并无争议。单元格把八个状态加进拟合。

```{.python .input #budgets-plateau}
%%tab pytorch
simulated = d2l.show_ladder_label(pts)
plateau = (~pts['finished']).sum()
if simulated:
    print('simulated ladder: no plateau points to add')
else:
    p_all = fit_law(*(pts[c].to_numpy(float) for c in (
        'N', 'tokens', 'val_loss')), init=params)
    shift, sd = np.subtract(p_all[3:], params[3:]), boot[:, 3:].std(0)
    print(f'with {plateau} plateau points: α = {p_all[3]:.2f}, '
          f'β = {p_all[4]:.2f}')
    print(f'shift vs the finished-point fit: Δα = {shift[0]:+.2f} '
          f'({shift[0] / sd[0]:+.1f} bootstrap SDs), Δβ = {shift[1]:+.2f} '
          f'({shift[1] / sd[1]:+.1f} SDs)')
```

有了平台点，$\alpha$ 从 0.74 移到 2.45，$\beta$ 从 0.82 移到 0.63。两次移动都不了结任何事。新的 $\alpha$ 是我们在没有平台点时算出的自助法区间的上端，新的 $\beta$ 落在其区间之内很远处。输出对 $\alpha$ 计数 2.1 个标准差，但对一个像这样不对称的区间，标准差是一把糟糕的尺子。一条不能点名其指数的阶梯，也不能在它们之中显示偏置。反对平台点的理由是直接的：一个未完毕模型与一个完毕模型之间的 0.11 奈特，超过拟合残差的两倍。一个点作为一次完毕的运行进入缩放拟合，否则根本不进入。

### 阶梯拟合下的终身最优点（The Lifetime Optimum under the Ladder's Fit）

我们在本节开始的地方结束，以终身最优点，现在用我们自己的常数。目标是阶梯所达到的损失，3.015 奈特。需求是没有、$10^{11}$ 和 $10^{12}$ 个词元，对一个在训练中读了 $3 \times 10^9$ 个词元的模型而言很大。每一个自助法拟合在能够求解时也被求解。一个下限高于目标、或墙远到天文数字的重采样拟合，没有可用的最优点，单元格计数其余的。

```{.python .input #budgets-ladder-optimum}
%%tab pytorch
d2l.show_ladder_label(fin)
target = L[w]  # the loss the ladder reaches: its largest finished point
MAX_LOG = 50  # usable: N_min and D_min between 1 and e^50

def reaches(loss, E, A, B, alpha, beta):  # D_min: N_min, roles swapped
    return (E < loss and min(alpha, beta) > 0
            and 0 < log_n_min(loss, E, A, B, alpha, beta) < MAX_LOG
            and 0 < log_n_min(loss, E, B, A, beta, alpha) < MAX_LOG)

usable = [p for p in boot if reaches(target, *p)]
print(f'{"D_inf":>6} {"N*":>5} {"95% range":>12} {"D*/N*":>6} '
      f'{"95% range":>12}')
for D_inf in (0, 1e11, 1e12):
    N_o, D_o = solve_optimum(target, D_inf, *params)
    sol = np.array([solve_optimum(target, D_inf, *p) for p in usable])
    n_lo, n_hi = np.percentile(sol[:, 0], [2.5, 97.5]) / 1e6
    r_lo, r_hi = np.percentile(sol[:, 1] / sol[:, 0], [2.5, 97.5])
    n_rng = f'[{n_lo:.0f}, {n_hi:.0f}]M'
    r_rng = f'[{d2l.fmt_sig(r_lo)}, {d2l.fmt_sig(r_hi)}]'
    print(f'{d2l.fmt_power(D_inf):>6} {N_o / 1e6:4.0f}M {n_rng:>12} '
          f'{d2l.fmt_sig(D_o / N_o):>6} {r_rng:>12}')
if len(usable) < len(boot):
    print(f'({len(usable)} of {len(boot)} resamples reach the target loss)')
```

在该拟合下，最优模型随需求增长从 2.58 亿缩到 1.51 亿再到 1.23 亿个参数，最优比值从每个参数 23 个词元升到 100 再到 348。方向如其所必须。我们在上面表明，对任何正指数，最优大小随需求下降，因此在 946 个可用拟合的每一个里都如此。阶梯对这一陈述既不增加也不减少。我们想从阶梯得到的是水平，而这里区间说得很明白。没有需求时，最优比值落在大约 5 与 400 之间。在 $10^{12}$ 个词元处，它落在大约 200 与 11,000 之间。每一行都跨越超过四十倍。

第一行需要一条警告。它说到达损失 3.015 的最便宜路线，是一个 2.58 亿个参数、每个 23 个词元的模型，也就是 59 亿个词元和 $9 \times 10^{18}$ 次浮点运算。参考运行以 1.38 亿个参数和 31.5 亿个词元达到这个损失，花费 $2.6 \times 10^{18}$ 次浮点运算，不到所谓最优点的三分之一。在损失上拟合并不远，因为其残差是 0.05 奈特。但目标位于拟合下限之上 0.125 奈特，而 0.05 奈特是那段距离的 40%。靠近其下限时，这种形式的定律把百分之一奈特变成计算的倍数。从这一行得不出关于参考模型大小的任何判定，其从 2,200 万到 4.12 亿个参数的区间也说同样的话。

那么，一条小阶梯能决定什么？它可以检查定律的形式以其运行描述到百分之几奈特，并且它可以预言附近一次运行的损失。它不能点名常数，因此它不能点名最优比值。为此，运行必须在大小上跨越远多于五倍。Hoffmann 等人在超过两百倍的大小范围上训练了超过 400 个模型，而对他们运行的两次读数仍相差四倍。

## 小结

一个模型被支付两次：在训练中，以及为它生成的每一个词元。当两张账单都被计入时，达到给定损失的最便宜模型更小，并且每个参数读的词元多于训练规则所规定的，而一阶条件
$\alpha\Delta_N = \beta\Delta_D\,(1 + D_{\textrm{inf}}/3D)$ 说出多多少。最小值是浅的，在小模型一侧有一堵墙，并且两套已发表的常数对其每个参数的词元数相差四倍。解码受内存限制：以我们 GPU 的秒计，一个生成词元大约花费与一个训练词元一样多，而不是三分之一，这把最优点进一步朝小模型移动了六分之一到五分之一。重复文本随每一轮失去价值，并且从不值多于大约十六份新鲜文本的语料。拟合到我们的十二次运行，定律把一个留出的损失预言到 0.08 奈特，并让其指数未定：一条小阶梯可以检查缩放定律的形式，并且它不能提供常数。

## 练习

1. **盈亏平衡需求。** 两个完毕的模型达到同一损失，一个较大的带 $(N_c, D_c)$，一个较小的带 $(N_s, D_s)$，其中
   $N_s < N_c$ 且 $N_sD_s > N_cD_c$。
    1. 证明它们的终身成本 :eqref:`eq_lm_bud_cost` 在需求 $D_{\textrm{even}} = 3\,(N_sD_s - N_cD_c)/(N_c - N_s)$ 处相等。
    1. 对最优点表的第一行和第三行求它的值，并与图例中的值比较。
    1. 不用计算解释，为什么训练最优点与需求 $D_{\textrm{inf}}$ 的最优点的盈亏平衡需求必须小于 $D_{\textrm{inf}}$。
   :exlabel:`ex_lm_budgets-break-even`

1. **证明一个模型合理的需求。** 对需求求解 :eqref:`eq_lm_bud_foc`：一个带 $(N, D)$ 的模型，对其自身损失在 $D_{\textrm{inf}} = 3D\,(\alpha\Delta_N/(\beta\Delta_D) - 1)$ 处是终身最优的。
    1. 对 Llama 3 8B，带 80 亿个参数和 15 万亿个词元，在 `FITS` 的两套常数下求它的值。该模型必须生成其训练词元的多少倍？
    1. 对一个大于其损失的训练最优点的模型，公式返回什么，那意味着什么？
    1. 第一部分的两个答案相差几乎三倍。把这一点与两套拟合之间的带子联系起来。
   :exlabel:`ex_lm_budgets-llama`

1. **重复数据下的预算。** 一份语料持有 $U$ 个不重复词元。一次运行把它读 $E \ge 1$ 轮，因此它处理 $UE$ 个词元，每个 $6N$ 次浮点运算，并且学到的如同从 :eqref:`eq_lm_bud_effective` 的 $D'(E)$ 个新鲜词元。
    1. 用 $E$ 代替 $D$，重复导致 :eqref:`eq_lm_bud_foc` 的论证。证明条件变成
       $\alpha\Delta_N = \beta\Delta_D\,(1 + D_{\textrm{inf}}/(3UE))\,\rho(E)$，
       其中 $\rho(E) = UE\,e^{-(E-1)/R^*}/D'(E)$，并且
       $\rho(1) = 1$ 且 $\rho$ 随 $E$ 递减。
    1. $\rho < 1$ 把最优大小朝哪个方向移动，为什么？
    1. 证明墙移到
       $N_{\min} = (A/(\ell - L_\infty - B\,(U(1 + R^*))^{-\beta}))^{1/\alpha}$。
       对 Hoffmann 的常数和 $\ell = 2.0$，目标要能被达到，需要多少不重复词元？
   :exlabel:`ex_lm_budgets-repeated`

1. **少一个点。** 把阶梯重新拟合十二次，每次去掉其中一个点，每次重新拟合以 `init=params` 开始。
    1. 哪一个点使 $\alpha$ 移动最多，哪一个使 $\beta$？它们是你预期的那些点吗？
    1. 把 $\alpha$ 的十二个值的范围与其自助法区间比较。为什么留一范围更窄？
    1. $N$ 计数全部参数，绑定嵌入持有其中的 $Vd$，即最小模型的一半。用嵌入之外的参数代替 $N$ 重新拟合（宽度和词表（vocabulary）在 `d2l.r2_config(size).arch` 里）。下限和 $\alpha$ 如何改变？你会用哪一种计数外推到一个几十亿参数的模型，为什么？
    1. 假定你还能负担一次运行。用恢复模拟在参考模型的第四个预算、与一个 3 亿参数、一个预算的模型之间做决定：把候选点加到十二个对 $(N, D)$，模拟，并比较 $\alpha$ 的 90% 范围。

1. **一次过早的停止。** 重新绑定 `TOL = dict(maxiter=5000)`，使 SciPy 的默认停止规则适用，并在不重新拟合 `params` 的情况下再次运行恢复单元格。
    1. 现在两个指数的 90% 范围有多宽？把它们与正文中的范围比较。
    1. 模拟的阶梯与先前相同。为什么范围更窄，两个结果中你应当相信哪一个？
    1. 一篇论文报告一个带狭窄自助法区间的缩放指数。在你相信该区间之前，你会询问拟合的哪些细节？

1. **其他价格下的最优点。** GPU 秒下的最优点使用了 0.55 的 MFU、32 的服务批量和 $\eta = 0.77$。
    1. 对 0.3 的 MFU 重新计算表的三个比值（重新绑定 `train = train._replace(seconds=train.seconds * 0.55 / 0.3)`），并分别对 $\eta = 0.5$。两者中哪一个更要紧，为什么它们朝相反方向起作用？
    1. 在 `decode_seconds` 里把 32 的批量换成 1 和 128。用 $t_{\textrm{mem}}$ 的两项解释变化的方向。
    1. 正文说，在大约 4 亿个参数以下，批量 1 的一步主要由计算核启动组成。这对编译后的一步仍然成立吗？使用解剖单元格的第二张表，并说出答案对参考模型意味着什么。

1. **激活参数与总参数。** 在一个混合专家（mixture of experts, MoE）模型里，每个词元穿过前馈权重的一小部分，因此模型有 $N_{\textrm{total}}$ 个参数，其中 $N_{\textrm{active}}$ 参与一个词元的计算。
    1. 两种计数中哪一种进入训练账单，哪一种进入以浮点运算计的推理账单，哪一种进入批量 1 和批量 128 时解码屋顶线 :eqref:`eq_lm_bud_roofline` 的项 $Nw$？
    1. 为什么拟合到稠密（dense）模型的定律 :eqref:`eq_lm_bud_law`，不能通过把任一种计数代入 $N$ 来应用？要为这类模型拟合一条定律，你需要哪些运行？

1. **第二条阶梯。** :numref:`subsec_scaling-laws-five-sizes` 打印了 WikiText-103 上五种模型大小在三个预算下的损失，该节的练习 :exref:`ex_scaling-laws-fit-grid` 要求一次拟合。
    1. 用 `fit_law` 拟合十五个点，并如本节那样计算 $\alpha$ 和 $\beta$ 的自助法区间。
    1. 给出三个理由，说明为什么这些指数不能与阶梯的那些比较，即使区间重叠。考虑两次拟合各自测量了什么，以及如何测量。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §21.6]{.kicker}

一个模型被支付两次：在训练中，以及为它生成的每一个词元<br>**终身目标 · 一阶条件 · 解码屋顶线 · 计算核固定成本 · 重复数据 · 拟合缩放定律**
:::
:::

::: {.slide title="参考模型在规则把它放的地方吗？"}
[问题]{.kicker}

一个有 $N$ 个参数、在 $D$ 个词元上训练的模型的损失，遵循一个下限加两条幂律。在固定的 $6ND$ 次浮点运算的训练计算下，最低损失在每个参数大约二十个词元附近达到。

$$\mathcal{L}(N, D) = L_\infty + \frac{A}{N^\alpha} + \frac{B}{D^\beta}$$

@!budgets-opening

::: {.d2l-note}
在两套已发表常数下，规则在参考运行的计算量处要求 124M 到 132M 个参数。我们训练了 138M。一个 8B 参数的已发布模型站在每个参数几乎 1,900 个词元处。
:::
:::

::: {.slide title="已发布的小模型无视规则"}
[问题]{.kicker}

来自报告和模型卡的预算，按每个参数的词元数排序。Qwen3 报告对该家族的所有大小给出同一个词元计数。

| 模型 | 参数 $N$ | 训练词元 $D$ | $D/N$ |
|---|---|---|---|
| Chinchilla | 70B | 1.4T | 20 |
| 参考模型 | 138M | 3.15B | 23 |
| Llama 3 405B | 405B | 15.6T | 39 |
| OLMo 2 7B | 7B | 4T | 570 |
| Llama 3 8B | 8B | 15T | 1,900 |
| SmolLM2 | 1.7B | 11T | 6,500 |
| Qwen3-0.6B | 0.6B | 36T | 60,000 |
:::

::: {.slide title="一个模型被支付两次"}
[终身目标]{.kicker}

一个将生成 $D_{\textrm{inf}}$ 个词元——即**需求**——的模型，每个训练词元支付 $6N$ 次浮点运算，每个生成词元支付 $2N$：

$$C_{\textrm{life}}(N, D) = N\,(6D + 2D_{\textrm{inf}})$$

- **新问题：** 把损失固定在目标 $\ell$ 并最小化成本。候选者落在等高线 $\mathcal{L}(N, D) = \ell$ 上。
- **两个和固定的损失：** 有限大小的 $\Delta_N = A/N^\alpha$，以及有限数据的 $\Delta_D = B/D^\beta$，并且 $\Delta_N + \Delta_D = \ell - L_\infty$。
- **沿等高线权衡：** 一个更小的模型向其大小让出更多损失，并且必须用更多词元把它收回。

::: {.d2l-note .rule}
两张账单都与 $N$ 成比例。词元只进入训练账单。
:::
:::

::: {.slide title="用百分比写的一阶条件"}
[终身目标]{.kicker}

- **参数多 1% 的收益：** 损失下降 $0.01\,\alpha\Delta_N$，终身成本上升 1%。
- **词元多 1% 的收益：** 损失下降 $0.01\,\beta\Delta_D$，成本只上升 $s$ 个百分点，其中 $s = 6D/(6D + 2D_{\textrm{inf}})$ 是训练在成本中的份额。
- **最优点：** 最后那百分之一的成本在两边使损失下降同样多，$\alpha\Delta_N = \beta\Delta_D/s$：

$$\alpha\,\Delta_N = \beta\,\Delta_D\left(1 + \frac{D_{\textrm{inf}}}{3D}\right)$$

::: {.d2l-note .rule}
括号是终身成本除以训练成本。没有需求时它是 1，条件就是训练最优点的平衡。有需求时最优模型更小，并读更多词元。
:::
:::

::: {.slide title="一个根，在一堵墙的右侧"}
[终身目标]{.kicker}

- **唯一性：** 当 $N$ 沿等高线增长时左边下降、右边上升，因此它们相交一次。
- **墙：** $N_{\min} = (A/(\ell - L_\infty))^{1/\alpha}$ 只有用无穷多个词元才达到目标。更多需求把根推向墙，并且从不越过它。
- **手算**（Hoffmann 等人：$L_\infty = 1.69$，$A = 406.4$，$B = 410.7$，$\alpha = 0.34$，$\beta = 0.28$；目标 $\ell = 2.0$，无需求）：0.31 奈特分成 $\Delta_N = 0.14$ 和 $\Delta_D = 0.17$。

$$N = \Bigl(\tfrac{406.4}{0.14}\Bigr)^{1/0.34} \approx 15.3\textrm{B}, \qquad D = \Bigl(\tfrac{410.7}{0.17}\Bigr)^{1/0.28} \approx 1.2\textrm{T}$$

::: {.d2l-note}
墙站在 $(406.4/0.31)^{1/0.34} \approx 1.5$B 个参数。有需求时，$D$ 出现在两边，根被数值地找到。
:::
:::

::: {.slide title="需求缩小最优模型"}
[终身目标]{.kicker}

目标损失 2.0 奈特；需求为没有、$10^{12}$ 和 $10^{13}$ 个生成词元；两套已发表常数。

@!budgets-optimum-checks

::: {.d2l-note}
在 $10^{13}$ 个词元处，训练最优的 15.3B 模型一生会花费 $4.2 \times 10^{23}$ 次浮点运算，最优点 $2.8 \times 10^{23}$。常数属于另一份语料和分词器：表显示结构，从不显示真实模型的性质。
:::
:::

::: {.slide title="一侧有墙的浅最小值"}
[终身目标]{.kicker}

::: {.cols .vc}
::: {.col}
- **不对称：** 在 $10^{13}$ 个词元处，最优大小的两倍大约多花费三分之一，最优大小的一半几乎花费两倍。
- **小需求看不见：** $10^{11}$ 个词元几乎不移动曲线。一旦模型生成它所读的若干倍，需求才算数。
- **盈亏平衡**（虚线，十字）：6.5B 的设计从大约 $2.3 \times 10^{12}$ 个生成词元起，对照 15.3B 的设计收回其更长的训练。
:::

::: {.col .fig .big}
@!budgets-lifetime-cost
:::
:::
:::

::: {.slide title="两套拟合，相距四倍"}
[终身目标]{.kicker}

::: {.cols .vc}
::: {.col}
- 两套已发表拟合是对同一批运行的读数，并且在每一个需求处，最优比值相差大约四倍。
- 直到大约 $7 \times 10^{11}$ 个生成词元，需求的十倍误差使最优比值移动的幅度，小于拟合的选择。
- 不能点名单一最优比值。两个设计的比较若在拟合之间翻转，就是未决的。
:::

::: {.col .fig .big}
@!budgets-ratio-band[out=2]
:::
:::
:::

::: {.slide title="一步解码受内存限制"}
[测得的推理成本]{.kicker}

对 $b$ 条序列、各有 $T$ 个缓存词元的一步，把 $N$ 个各 $w$ 字节的权重读一次，每个词元读 $k$ 个缓存字节，并对每条序列做 $2N$ 次浮点运算。

$$r_{\textrm{dec}} = \frac{b}{\max(t_{\textrm{mem}},\, t_{\textrm{cmp}})}, \qquad t_{\textrm{mem}} = \frac{Nw + bTk}{\beta_{\textrm{mem}}}, \qquad t_{\textrm{cmp}} = \frac{2Nb}{P}$$

- **强度：** 在 bf16 下，批量 $b$ 的一步每个权重字节做 $b$ 次浮点运算。一块 RTX 4090（165 TFLOP/s，1,008 GB/s）每字节能做 164 次。
- **缓存：** 18 个块，4 个宽度 64 的键值头，键和值各 2 字节：$k = 18{,}432$ 字节每个缓存词元。

@!budgets-decode-roofline
:::

::: {.slide title="测得速率对照屋顶线"}
[测得的推理成本]{.kicker}

一块 RTX 4090；1,024 个缓存词元，解码 128 个；这一步是没有融合的普通 PyTorch（“即时”），作为 CUDA 图重放；`r2` 是参考模型。屋顶线取一次大复制所达到的 918 GB/s。

@!budgets-decode-rates[out=1]

::: {.d2l-note .warn}
屋顶线是一条界，不是一个预言。在批量 1 时，参考模型达到它的四分之一，4B 模型达到五分之四。带 128 份缓存的 4B 模型装不进 24 GB。
:::
:::

::: {.slide title="批处理共享权重，不共享缓存"}
[测得的推理成本]{.kicker}

::: {.cols .vc}
::: {.col}
- **共享权重：** 八条序列每秒解码的词元大约是一条的六倍。
- **并不免费：** 批量 8 的一步花费批量 1 的一步的 1.2 到 1.5 倍，因为读八份缓存；字节计数预言 1.15 到 1.7。
- **饱和：** 在批量 128 时，参考模型每步读取 2.7 GB 的缓存和 0.28 GB 的权重。参数不是服务成本。
:::

::: {.col .fig .big}
@!budgets-decode-rates[out=2]
:::
:::
:::

::: {.slide title="批量 1 的一步的解剖：字节加计算核"}
[测得的推理成本]{.kicker}

::: {.cols .vc}
::: {.col}
$$t_{\textrm{step}} \approx \frac{Nw + Tk}{\beta_{\textrm{mem}}} + n_k\,c$$

- **带宽** $\beta_{\textrm{mem}}$：一次 2 GiB 复制所达到的，计入读和写的字节。
- **固定成本** $c$ 每个计算核：来自一张 1,000 个计算核的 CUDA 图，每一个把两个数相加。
- **计算核** $n_k$ 每步随深度增长，每块大约 44 个，而不随宽度。
:::

::: {.col .fig}
@!budgets-anatomy-of-a-batch-1-step[out=2]
:::
:::
:::

::: {.slide title="批量 1 时计算核启动主导小模型" layout="tall-output"}
[测得的推理成本]{.kicker}

时间以 ms 计；`kernels` 计数一步的 GPU 运算；专用是一个服务引擎，其种类的一个例子。

@!budgets-anatomy-of-a-batch-1-step[out=1]

::: {.d2l-note}
固定成本是参考模型一步的一半，是 4B 模型的八分之一。在大约 400M 个参数以下，批量 1 的一步主要是计算核启动。编译把计算核融合到三分之一；在 4B 时，编译后的一步落在其字节的大约 5% 以内。
:::
:::

::: {.slide title="GPU 秒下的最优点"}
[测得的推理成本]{.kicker}

两张账单都以一块 RTX 4090 的秒计：训练取参考运行的利用率，按与 $N$ 成比例缩放；解码在批量 32，如一台忙碌的服务器会做的，取屋顶线乘以 4B 模型所达到的分数 $\eta$。

@!budgets-measured-optimum

::: {.d2l-note}
对 4B 模型，一个生成词元花费 0.6 ms，一个训练词元在参考运行的利用率下大约 0.5 ms：大约相等，而浮点运算计数说的是三分之一。只有随 $N$ 增长的那一部分移动最优点，大约是一个训练词元的 0.7，因此在 $10^{12}$ 和 $10^{13}$ 个词元处最优模型小六分之一到五分之一。移动的大小属于这块卡和这个批量。
:::
:::

::: {.slide title="重复文本随每一轮失去价值"}
[重复数据]{.kicker}

::: {.cols .vc}
::: {.col}
$U$ 个不重复词元被读 $E$ 轮，$R = E - 1$，值

$$D' = U + UR^*\bigl(1 - e^{-R/R^*}\bigr)$$

个新鲜词元，带拟合的 $R^* \approx 15.4$。

- **边际轮：** 新鲜一轮的 $e^{-(E-1)/R^*}$，在第 4 轮是 0.82，第 16 轮是 0.38，第 40 轮是 0.08。
- **极限：** $16.4\,U$，无论多少遍。
- **预算：** 等高线计数 $D'$，训练账单计数 $UE$。
:::

::: {.col .fig}
@!budgets-repeated-data[out=2]
:::
:::
:::

::: {.slide title="把定律拟合到十二次运行"}
[拟合阶梯]{.kicker}

四个大小从 25M 到 138M 个参数，每一个在大约每个参数 5、10 和 20 个词元处完毕：十二个点，五个常数，七个自由度。

- **Hoffmann 等人的程序：** 用 Huber 损失拟合 $\log\mathcal{L}$；求 4,500 个起点的网格，并用 L-BFGS 精炼最好的八个。
- **陷阱：** 目标大约是 $10^{-4}$，SciPy 的默认停止阈值并不随它缩小。停在其共同起点附近的重新拟合，使每一个区间都太窄。

@!budgets-fitting-the-chinchilla-form-2

::: {.d2l-note .warn}
2.89 奈特的下限，比我们最好的模型低 0.125，很难相信：仅大小的最后一步就得到 0.15 奈特。残差是 0.012 奈特的种子散布的若干倍。
:::
:::

::: {.slide title="十二个点钉不住指数"}
[拟合阶梯]{.kicker}

从拟合定律加上残差大小的噪声得到 200 条模拟阶梯，然后对每个大小之内测得预算做 1,000 次自助法重采样。

@!budgets-recovery

@!budgets-intervals

::: {.d2l-note .warn}
大小跨越 5.5 倍：一个下限加一条幂律在 $\log N$ 里几乎是一条直线，三个常数对两个自由度。一个几乎包含一切的区间什么都不确认。
:::
:::

::: {.slide title="尚可的预测器，糟糕的证人"}
[拟合阶梯]{.kicker}

::: {.cols .vc}
::: {.col}
- **留出：** 参考模型在其完整预算上；另外十一个点用一次完整搜索拟合。
- **结果：** 预言 3.10 奈特，测量 3.015，误差 0.08。从 2.96 到 3.25 的区间来自从十二点拟合出发的重新拟合。
- **读法：** 下限、常数和指数的许多组合，在数据附近描述同一张曲面。它们对损失一致，对常数不一致。
:::

::: {.col .fig .big}
@!budgets-withheld[out=2]
:::
:::
:::

::: {.slide title="未完毕的运行不进入拟合"}
[陷阱]{.kicker}

每一个短预算都由从平稳阶段分支出的一次学习率衰减完毕。八个分支状态是**平台点**：拟合的更多数据，没有成本。

@!budgets-plateau

::: {.d2l-note .warn}
一个学习率尚未衰减的模型不是完毕的：在参考运行里，仅衰减就值大约 0.11 奈特，是种子散布的九倍。指数移动，但只在已经宽到显示不出偏置的区间之内。0.11 奈特是反对平台点的理由。
:::
:::

::: {.slide title="阶梯的终身最优点"}
[拟合阶梯]{.kicker}

目标：阶梯所达到的损失，3.015 奈特。范围来自达到它的自助法拟合。

@!budgets-ladder-optimum

::: {.d2l-note .warn}
方向对任何正指数都成立，因此阶梯对它什么都不增加。水平在每一行都跨越超过四十倍。靠近其下限时，定律把百分之一奈特变成计算的倍数：得不出关于参考模型大小的任何判定。
:::
:::

::: {.slide title="概念检查"}
[检查]{.kicker}

1. 在 Hoffmann 的常数下，损失 2.0 在下限之上留下 0.31 奈特。没有需求时，它们如何划分，为什么？
2. 以 918 GB/s 读取 277 MB 的权重花费 0.30 ms。为什么参考模型批量 1 的一步花费 1.34 ms？
3. 在一份语料上走完 40 轮之后，还要多少轮才能教到与一轮新鲜文本一样多？

::: {.d2l-note .fragment .fade-up}
1. $\alpha\Delta_N = \beta\Delta_D$ 给出 $\Delta_N = 0.31 \cdot 0.28/0.62 = 0.14$ 和 $\Delta_D = 0.17$：更大的指数拿走更小的份额。
2. 770 个计算核各 0.85 µs 加上 0.66 ms，并且这一步每个计算核大约还多半微秒，是这一计数所解释不了的。
3. 大约 26。第 40 轮值 $e^{-39/15.4} = 0.08$，价值继续下降：此后全部轮合计值 1.2。
:::
:::

::: {.slide title="小结：什么进入一份训练预算"}
[小结]{.kicker}

| 量 | 形式 | 我们发现了什么 |
|---|---|---|
| 终身成本 | 在目标损失处 $N(6D + 2D_{\textrm{inf}})$ | 更小的模型，每个参数更多词元 |
| 最优点 | $\alpha\Delta_N = \beta\Delta_D(1 + D_{\textrm{inf}}/3D)$ | 浅最小值，墙在 $N_{\min}$ |
| 已发表常数 | 同一批运行的两套拟合 | 最优比值相差四倍 |
| 解码步，批量 1 | 字节除以带宽加 $n_k c$ | 屋顶线的四分之一到五分之四 |
| GPU 秒，批量 32 | 测得的 MFU 和解码速率 | 最优点小六分之一到五分之一 |
| 重复数据 | $D' \le 16.4\,U$ | 第 40 轮值 0.08 |
| 十二点拟合 | 五个常数 | 损失被预言，指数未被钉住 |
:::
