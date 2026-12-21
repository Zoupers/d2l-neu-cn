# 数值稳定性与条件性（Numerical Stability and Conditioning）
:label:`sec_mdl-numerical-stability-conditioning`

本章到目前为止的每一次计算都在浮点（floating point）里进行，而我们把结果读作精确的实数。大多数时候，这个方便的虚构站得住。然而偶尔，训练损失（loss）会变成 `NaN`，或者一个线性求解器（linear solver）返回一个看起来完全合理、却错得很厉害的答案。在这一节里，我们问：有限精度算术何时取代优化算法来决定答案——以及我们能对此做什么。

两个小例子展示数值麻烦到来的两种方式。第一，三个 logit $(1000, 1001, 1002)$ 定义一个完全普通的 softmax，概率为 $(0.09, 0.24, 0.67)$。然而若按教科书公式原样求值，它会返回三次 `NaN`，即便在双精度（double precision）（fp64）里也是如此。第二，把 `np.linalg.solve` 用到一个 $12\times12$ 线性方程组上，返回的答案偏了 30%，尽管它是一个只在第十七位十进制数字上与所述方程组不同的方程组的精确解。第一种失败以 `NaN` 损失中止训练（training）；第二种则悄无声息地溜过去。

这两种失败有根本不同的原因。朴素的 softmax 公式要经过 $e^{1000}$，这个数大到任何标准浮点格式都装不下，而一个代数上等价、却从不形成 $e^{1000}$ 的改写，则精确到末位的几个单位。相比之下，那个 $12\times12$ 线性方程组如此敏感，以至于其数据第十六位上的一次舍入（rounding）误差，会把解挪到第一位，而无论怎样改写求解器，都无法消除这种敏感性。

为了把这两种情形分开，我们先考察计算机如何存储实数，以及每一次舍入引入多少误差。接着，我们改写 softmax 与交叉熵（cross-entropy），使它们从不经过格式装不下的数，并改写方差（variance），使它从不把几乎相等的大数相减。然后我们引入一个敏感性度量——函数的条件数（condition number）——它把坏算法与本身就难的问题分开。最后，我们看到线性方程组的条件数如何既支配最小二乘（least squares）求解能保住的位数，也像 :numref:`sec_mdl-gradient-based-optimization` 里那样，支配梯度下降（gradient descent）所需的步数。:numref:`sec_numerics` 展示现代训练在实践中如何使用低精度（low-precision）格式，这里我们则推导这些格式里的计算为何成功或失败。

有三个想法比任何一条具体公式都更要紧：浮点算术的相对舍入模型、不稳定算法会把一个良态（well-conditioned）问题绕经一个病态（ill-conditioned）中间步骤这一原则，以及把求解器的解误差与问题敏感性联系起来的界。关于求和顺序与岭正则化（ridge regularization）的小节，第一次阅读时可以跳过。

```{.python .input #numerical-stability-conditioning-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #numerical-stability-conditioning-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #numerical-stability-conditioning-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #numerical-stability-conditioning-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-numerical-stability-conditioning-numerical-stability-and-conditioning-1}
#@tab mxnet, tensorflow, jax
import ml_dtypes
from fractions import Fraction
```

```{.python .input #mdl-numerical-stability-conditioning-numerical-stability-and-conditioning-1}
#@tab pytorch
from fractions import Fraction
```

## 浮点算术（Floating-Point Arithmetic）
:label:`subsec_mdl-floating-point`

### 表示与间距（Representation and Spacing）

当我们请计算机存储 $1.1$ 时，它实际存下的是什么？在一个二进制小数点后只保留两位的玩具二进制格式里，机制最容易看清。在 $1$ 与 $2$ 之间，这种格式只能容纳四个值：$(1.00)_2=1$、$(1.01)_2=1.25$、$(1.10)_2=1.5$ 和 $(1.11)_2=1.75$。把这四个值乘以 $2$ 的幂，就填满其余区间：$2$ 与 $4$ 之间是 $2, 2.5, 3, 3.5$，$0.5$ 与 $1$ 之间是 $0.5, 0.625, 0.75, 0.875$。每一个*八度*（octave）——相邻两个 $2$ 的幂之间的区间 $[2^e, 2^{e+1})$——恰好容纳四个值，因此每当数量级加倍，相邻数之间的绝对间距也加倍。

落在网格点之间的任何实数，都被舍入到最近的那个：$1.1\mapsto1$（相对误差 $-0.091$）、$1.3\mapsto1.25$（误差 $-0.038$），以及 $3.3\mapsto3.5$（误差 $+0.061$）。中点是平局，而标准算术把平局打破到末位为 $0$ 的那个邻居：因此中点 $1.125$ 舍入到 $1$，误差为 $-0.111$。注意，没有任何相对误差超过 $1/8$。舍入至多把一个数移动半个间距，而在每一个八度里，半个间距都是该八度最小值的 $1/8$。:numref:`fig_mdl-opt-fp-number-line` 在实数轴上勾出这张网格。

![一种尾数（mantissa）为两位的玩具格式在实数轴上的浮点数（每个八度四个值，$\varepsilon_{\mathrm{mach}}=1/4$，最小正规（normal）数 $0.25$）。邻居之间的绝对间距在每一个 $2$ 的幂处加倍，而相对间距保持在 $\varepsilon_{\mathrm{mach}}$ 附近。在最小正规数之下，次正规（subnormal）数以同样的间距一直延续到零；轴断开之后，真实格式在其上溢（overflow）阈值处结束（fp16 在 $65504$，fp32 约在 $3.4\times10^{38}$）。](../img/mdl-opt-fp-number-line.svg)
:label:`fig_mdl-opt-fp-number-line`

真实的浮点格式以同样的方式工作，只是位数更多。一个浮点数是以 $2$ 为底的科学记数法，二进制小数点后有固定预算的 $p$ 个二进制数字，

$$
x = (-1)^s \cdot (1.b_1 b_2 \ldots b_p)_2 \cdot 2^{e},
$$
:eqlabel:`eq_mdl-opt-float-format`

由一个符号位 $s$、*尾数*（或 significand）位 $b_1,\ldots,b_p$，以及取自固定范围的整数指数 $e$ 指定。指数设定格式所能表示的数量级范围，而尾数设定它的相对精度。在八度 $[2^e, 2^{e+1})$ 内，相邻值相距 $2^{e-p}$。从 $1$ 到下一个可表示数的间距 $\varepsilon_{\mathrm{mach}}=2^{-p}$，称为*机器精度*（machine epsilon）；我们的玩具格式有 $p=2$ 以及 $\varepsilon_{\mathrm{mach}}=1/4$。

把实数 $x$ 舍入到最近的可表示值，至多把它移动半个间距 $2^{e-p-1}$。因为在整个八度里 $|x|\ge2^e$，相对误差至多为 $2^{-p-1}$。当一个值具有 :eqref:`eq_mdl-opt-float-format` 的形式且指数在范围内时，称它为*正规*的，每一个舍入到正规数的实数 $x$ 都满足

$$
\mathrm{fl}(x) = x\,(1 + \delta), \qquad |\delta| \le u = \tfrac12\,\varepsilon_{\mathrm{mach}} = 2^{-p-1} .
$$
:eqlabel:`eq_mdl-opt-rounding-model`

用话说，每一次舍入至多把一个数扰动 $2^{p+1}$ 分之一：对我们的玩具格式是 $8$ 分之一，对 fp32（$p=23$）大约是一千七百万分之一，对 bf16（$p=7$）是 $256$ 分之一。界 $u$ 称为*单位舍入*（unit roundoff）。标准 IEEE 算术把每一个基本运算的结果舍入到最近的可表示值，因此算得的和 $x\oplus y$ 等于 $(x+y)(1+\delta)$，其中 $|\delta|\le u$，并且同样的保证对 $-$、$\times$ 和 $/$ 也成立 :cite:`IEEE.754.2019,Goldberg.1991`。

这个干净的相对模型有三个例外。大于格式所能容纳的结果*上溢*到 $\infty$。小于最小正规数的结果*下溢*（underflow），逐步穿过填满剩余空隙直到零的*次正规*数。未定义运算，例如 $0/0$ 或 $\infty/\infty$，产生 `NaN`。这三者都是绝对尺度上的效应，而不是相对效应，我们会在把标准格式列上桌之后立刻回到它们。

### 格式（Formats）

深度学习（deep learning）依赖五种比双精度（fp64）更窄的格式。让我们直接从库里查看每一种格式的机器精度 $\varepsilon_{\mathrm{mach}}$、最小正规数和最大有限值：

```{.python .input #numerical-stability-conditioning-finfo}
#@tab pytorch
print(f'{"dtype":>14} {"eps":>10} {"smallest normal":>16} {"max":>10}')
for dt in [torch.float16, torch.float32, torch.bfloat16,
           torch.float8_e4m3fn, torch.float8_e5m2]:
    fi = torch.finfo(dt)
    print(f'{str(dt).removeprefix("torch."):>14} {fi.eps:10.3e} '
          f'{fi.smallest_normal:16.3e} {fi.max:10.3e}')
```

```{.python .input #numerical-stability-conditioning-finfo}
#@tab mxnet, tensorflow, jax
print(f'{"dtype":>14} {"eps":>10} {"smallest normal":>16} {"max":>10}')
for dt in [np.float16, np.float32, ml_dtypes.bfloat16,
           ml_dtypes.float8_e4m3fn, ml_dtypes.float8_e5m2]:
    fi = ml_dtypes.finfo(dt)                   # values have dtype dt
    print(f'{np.dtype(dt).name:>14} {float(fi.eps):10.3e} '
          f'{float(fi.smallest_normal):16.3e} {float(fi.max):10.3e}')
```

**fp32** 保留 $p=23$ 个尾数位（大约七位十进制数字），并一直达到 $3.4\times10^{38}$。**fp16** 保留 $p=10$ 位（大约三位十进制数字），但指数范围很窄：它在 $65504$ 以上上溢，而在 $2^{-14}\approx6.1\times10^{-5}$ 以下，它的值变成次正规的。**bf16**（库里的 `bfloat16`）做的是相反的取舍。它保留 fp32 的全部八个指数位，从而保住其巨大的动态范围（dynamic range），代价是只保留 $p=7$ 个尾数位（$\varepsilon_{\mathrm{mach}}=2^{-7}\approx
0.0078$，大约两到三位十进制数字）。注意，人们常为 bf16 引用的值 $2^{-8}$ 是它的单位舍入 $u=\varepsilon_{\mathrm{mach}}/2$。两种 fp8 格式把这一取舍推得更远：E4M3 保留三个尾数位（大约一位十进制数字），最高到 $448$，而 E5M2 保留两个尾数位，并带有 fp16 的指数范围。动态范围如此之小，fp8 只有在为每个张量（tensor）或每块值配一个单独的缩放因子时才实用。

因为 bf16 不过是一个 fp32 数的高 $16$ 位——同一个符号位、同样的八个指数位，以及前七个尾数位——把 fp32 转换成 bf16，就等于把低 $16$ 位舍掉。我们可以直接在原始位模式上用整数算术实现这一舍入。被丢弃的 $16$ 位的中点是 `0x8000`，因此我们加上 `0x7FFF`（比中点小一），若保留的最低位是 $1$ 再多加一，然后清掉低 $16$ 位。这个和当且仅当被丢弃部分严格高于中点，或恰好落在中点且保留位为奇数时，才会向保留位进位。这就是一行位操作里的向最近舍入、平局向偶数（round-to-nearest, ties-to-even）；练习 :exref:`ex_mdl-numerical-stability-conditioning-stochastic-rounding` 在它之上构造随机舍入（stochastic rounding）。让我们在一个高于中点的输入和两个精确平局上验证它：

```{.python .input #mdl-numerical-stability-conditioning-formats-1}
def to_bf16(x):
    """Round float32 to the nearest bfloat16, ties to even."""
    bits = np.atleast_1d(np.asarray(x, np.float32)).view(np.uint32)
    bits = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF0000
    return bits.astype(np.uint32).view(np.float32)

for x, expected in [(1 + 2**-8 + 2**-10, 1 + 2**-7),   # above the midpoint
                    (1 + 2**-8, 1.0),                  # tie, 1 is even
                    (1 + 3 * 2**-8, 1 + 2**-6)]:       # tie, 1 + 2^-6 is even
    print(f'{x:.8f} -> {to_bf16(x).item():.8f}   (expected {expected:.8f})')
```

正如所料，第一个输入落在 $1$ 与 $1+2^{-7}$ 之间的中点之上，并向上舍入。第二个恰好坐在那个中点上，并向下舍入到偶数邻居 $1$，而第三个坐在 $1+2^{-7}$ 与 $1+2^{-6}$ 之间的中点上，并向上舍入到偶数邻居 $1+2^{-6}$。接下来，让我们在 fp32 里检查同一条平局规则，观察间距如何随数量级增长，并找出每一种格式在不上溢的情况下所能取指数的最大 logit：

```{.python .input #numerical-stability-conditioning-spacing}
eps = np.finfo(np.float32).eps
one = np.float32(1.0)
print('1 + eps   != 1 :', one + eps != one)
print('1 + eps/2 == 1 :', one + np.float32(eps / 2) == one)
print('gap between float32 neighbors at 1    :', np.spacing(one))
print('gap between float32 neighbors at 2^20 :', np.spacing(np.float32(2.0**20)))
for dt in [np.float16, np.float32, np.float64]:
    print(f'{np.dtype(dt).name}: exp(x) overflows for x >',
          f'{np.log(np.finfo(dt).max):.2f}')
```

这里 $1+\varepsilon_{\mathrm{mach}}/2$ 是 $1$ 与其上邻居之间的中点，因此平局向偶数把它送回 $1$。半个间距的最坏情形舍入误差确实会发生，给出相对误差 $u/(1+u)$，刚好落在界 $|\delta|\le u$ 之内。与此同时，$2^{20}$ 处的间距是 $1$ 处间距的 $2^{20}$ 倍（大约一百万倍）。最后，末三行指出 $e^x$ 在何处上溢：fp16 里高于 $11.09$，fp32 里高于 $88.72$，fp64 里高于 $709.78$。

### 上溢、下溢与小更新（Overflow, Underflow, and Small Updates）

因为指数把加法尺度变成乘法尺度，即便并不夸张的 logit 也可能上溢。在 fp16 里，天花板 $\log 65504\approx11.09$ 稳稳落在普通未归一化分类器得分的范围之内。

在另一端，$e^{-x}$ 下溢。在最小正规数之下，格式逐步穿过次正规数，它们保持同样的绝对间距，同时一位一位地丢掉有效位，直到值一路舍入到 $0$。稍后取 $\log 0$ 产生 $-\infty$，反向传播（backward pass）则被 `inf` 或 `NaN` 填满。在 fp16 里，次正规数从 $2^{-14}\approx6.1\times10^{-5}$ 以下开始，最小的次正规数是 $2^{-24}\approx6\times10^{-8}$，而任何低于 $2^{-25}\approx3\times10^{-8}$ 的值都直接舍入到零。

加法引入第二个直接关系到训练的绝对阈值。一次梯度（gradient）步把权重（weight） $w$ 换成 $w-\eta g$。若更新 $\eta g$ 相对 $w$ 周围的间距很小，这个和就直接舍回 $w$，这一步消失得无影无踪。

**命题（小更新消失）。** *设 $w>0$ 是一种带 $p$ 个尾数位的格式里的浮点数，满足 $2^e\le w<2^{e+1}$，并设 $\Delta$ 为实数。若 $|\Delta|<2^{e-p-1}$，则 $\mathrm{fl}(w+\Delta)=w$，除非 $w=2^e$ 且 $\Delta<0$；在那种情形下，同样的结论对 $|\Delta|<2^{e-p-2}$ 成立。*

**证明。** 在 $[2^e, 2^{e+1}]$ 里，可表示数相距 $2^{e-p}$，因此 $w$ 的邻居是 $w\pm2^{e-p}$，只是在 $w=2^e$ 之下，较低的八度 $[2^{e-1},2^e)$ 开始，间距减半到 $2^{e-p-1}$。每当 $w+\Delta$ 离 $w$ 比离它那一侧相邻网格点更近——也就是每当 $|\Delta|$ 严格小于那个间距的一半——向最近数舍入就返回 $w$。$\blacksquare$

对满足 $2^e<w<2^{e+1}$ 的权重更新 $\Delta=-\eta g$，这条命题读作

$$
\mathrm{fl}(w-\eta g)=w \qquad \textrm{whenever } |\eta g|<2^{e-p-1}=u\,2^e .
$$
:eqlabel:`eq_mdl-opt-small-update`

简言之，任何小于大约 $u|w|$ 的更新都会丢失。相对模型 :eqref:`eq_mdl-opt-rounding-model` 很好地描述了乘积与商，但当我们把数量级相差很大的两个数相加时，它藏起了这个尖锐的绝对截止。

恰好坐在 $2$ 的幂上的权重，例如 $w=1$，落入命题的例外情形：因为 $1$ 以下间距减半，一次增加在低于 $u$ 时消失（如 :numref:`sec_numerics` 所检验），而一次减少已经在低于 $u/2$ 时消失。因此在 bf16 里，等于 $1$ 的权重会忽略任何小于 $2^{-9}\approx0.002$ 的减少，所以学习率（learning rate） $10^{-3}$ 配上数量级为 $1$ 的梯度，会让权重完全冻结。对应的阈值在 fp16 里是 $2^{-12}\approx2.4\times10^{-4}$，在 fp32 里是 $2^{-25}\approx3\times10^{-8}$——这就是为什么混合精度（mixed precision）训练要在 fp32 里保留一份权重的主副本。让我们检验跨过这些阈值的步（在 fp32 里计算 bf16 更新，再用 `to_bf16` 舍入）：

```{.python .input #mdl-numerical-stability-conditioning-overflow-underflow-and-small-updates}
one32, one16 = np.float32(1.0), np.float16(1.0)
print('bfloat16: 1 - 1e-3 ->', to_bf16(one32 - np.float32(1e-3)).item())
print('bfloat16: 1 - 2e-3 ->', to_bf16(one32 - np.float32(2e-3)).item())
print('fp16    : 1 - 1e-4 ->', one16 - np.float16(1e-4))
print('fp16    : 1 - 3e-4 ->', one16 - np.float16(3e-4))
print('fp32    : 1 - 1e-3 ->', one32 - np.float32(1e-3))
```

果然，$10^{-3}$ 的一步让 bf16 权重卡在 $1$，而 $2\times10^{-3}$ 越过 $0.00195$ 的阈值，跳到邻居 $1-2^{-8}=0.99609375$。类似地，fp16 吞掉 $10^{-4}$，并对 $3\times10^{-4}$ 作出反应，走到 $1-2^{-11}\approx0.9995$，而 fp32 则保住完整的更新。

梯度撞上的则是下溢阈值。在 fp16 里，低于 $6.1\times10^{-5}$ 的梯度失去精度，低于 $3\times10^{-8}$ 的梯度消失为零。在反向传播之前把损失乘以常数因子 $S$，会把每一个梯度放大 $S$ 倍，并把它们抬回正规范围；事后在 fp32 里除以 $S$，就恢复真实尺度（:numref:`subsec_loss_scaling` 覆盖实践工作流，练习 :exref:`ex_mdl-numerical-stability-conditioning-loss-scale-window` 确定 $S$ 的容许窗口）。

*随机舍入*（stochastic rounding） :cite:`Gupta.Agrawal.Gopalakrishnan.ea.2015` 以另一种方式去掉丢失更新的截止。它并不总是舍入到最近的网格点，而是按选定的概率随机向上或向下舍入，使存储值的期望（expectation）等于精确结果。对向最近舍入来说小得太多的更新，于是仍会在许多步上按期望累积（练习 :exref:`ex_mdl-numerical-stability-conditioning-stochastic-rounding`）。

## 稳定的 softmax 与交叉熵（Stable Softmax and Cross-Entropy）
:label:`subsec_mdl-stable-softmax`

Softmax、对数和指数（log-sum-exp）与交叉熵都要对 logit 取指数，因此三者都会迎头撞上我们刚算出的上溢与下溢阈值。为了把一切说具体，我们在这一小节里带着一个贯穿例子：一个两类分类器，logit 为 $\mathbf z=(0,t)$，真实标签（label）是不太可能的类别 $0$。它的概率是 $\mathrm{softmax}(\mathbf z)=\bigl(1/(1+e^t),\, e^t/(1+e^t)\bigr)$，它的对数和指数是 $\log(1+e^t)$，而类别 $0$ 的交叉熵损失在 $t$ 很大时是 $\log(1+e^t)\approx t$。这些输出没有一个是极端的：即便在 $t=100$，概率也是 $3.7\times10^{-44}$ 和 $1$，而损失干脆就是 $100$。

### 最大值平移（The Max Shift）

给定 logit $\mathbf z\in\mathbb R^n$，softmax 向量定义为

$$
\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^n e^{z_j}} .
$$

在 $t=100$，直接求这个公式会形成 $e^{100}$，它超过 fp32 的上溢天花板 $88.72$。第二个分量变成 `inf/inf`（`NaN`），第一个则塌成 $1/\infty=0$。注意，真实概率本身轻松装进 fp32；装不下的只是中间的指数。

幸好，把分子和分母乘以同一个正常数 $e^{-c}$ 并不改变比值，因此 softmax 是*移位不变*（shift-invariant）的：

$$
\mathrm{softmax}(\mathbf{z} - c\mathbf{1}) = \mathrm{softmax}(\mathbf{z})
\qquad \textrm{for every } c \in \mathbb{R}.
$$
:eqlabel:`eq_mdl-opt-softmax-shift`

从对数里面的和里提出 $e^c$，就得到 **对数和指数** 的同伴恒等式，$\mathrm{lse}(\mathbf{z}) = \log \sum_j e^{z_j}$，它是 softmax 分母的对数：

$$
\mathrm{lse}(\mathbf{z}) = c + \log \sum_{j=1}^n e^{z_j - c} .
$$
:eqlabel:`eq_mdl-opt-stable-lse`

两条恒等式对任何 $c\in\mathbb{R}$ 都成立，而选取 $c=\max_j z_j$ 使两次计算都安全。每一个平移后的指数 $z_j-c$ 于是至多为 $0$，因此没有任何指数会上溢。与此同时，最大的一项等于 $e^0=1$，因此和保证落在 $[1,n]$ 里，它的对数不可能下溢到 $-\infty$。让我们在 fp32 里的 $(0, 100)$、开篇 fp64 里的 $(1000, 1001, 1002)$，以及两种版本都保持有限的 $(0, 10)$ 上检验这一点——它们在那里返回的比特是否完全相同？

```{.python .input #numerical-stability-conditioning-stable-softmax}
def softmax_naive(z):
    e = np.exp(z)
    return e / e.sum()

def softmax_stable(z):
    e = np.exp(z - z.max())        # shift by the max: largest exponent is 0
    return e / e.sum()

z = np.array([0.0, 100.0], dtype=np.float32)
with np.errstate(over='ignore', invalid='ignore'):
    print('naive  softmax(0, 100):', softmax_naive(z))
print('stable softmax(0, 100):', softmax_stable(z))
z = np.array([1000.0, 1001.0, 1002.0])        # the opening's logits, fp64
with np.errstate(over='ignore', invalid='ignore'):
    print('naive  softmax(1000, 1001, 1002):', softmax_naive(z))
print('stable softmax(1000, 1001, 1002):', softmax_stable(z).round(4))
z = np.array([0.0, 10.0], dtype=np.float32)
a, b = softmax_naive(z), softmax_stable(z)
print('softmax(0, 10), naive minus stable, in ulps:',
      (a - b) / np.spacing(b))
```

在 $t=100$，平移后的 softmax 返回 $(3.8\times10^{-44}, 1)$，即真实的 $3.7\times10^{-44}$ 舍入到次正规网格上、还剩五位有效数字，而直接公式返回 $0$ 和 `NaN`。换成更高精度并不能治好这个问题：开篇的 logit $(1000, 1001, 1002)$ 即便在 fp64 里也会让 $e^{1000}$ 上溢，把直接公式变成三个 `NaN`，而平移后的版本干净地返回 $(0.09, 0.24, 0.67)$。在 $t=10$，两个公式要么一致到最后一位，要么相差一两个*末位单位*（unit in the last place, ulp），因为实数恒等式并不保证相同的舍入顺序。还剩一个边缘情形：最大值平移救不了非有限的 logit——若整行都是 $-\infty$，则 $c=-\infty$，而 $z_j-c$ 没有定义。

### 对数和指数的界（Bounds for Log-Sum-Exp）

对数和指数是每一个指数族（exponential family）模型的对数归一化子（log-normalizer）（:numref:`sec_mdl-exponential-family`），并且只差一次减法，它就是交叉熵损失。平移 :eqref:`eq_mdl-opt-stable-lse` 立刻告诉我们它离最大的 logit 有多近：

**命题（对数和指数夹逼）。** *对每一个 $\mathbf{z} \in \mathbb{R}^n$，*

$$
\max_j z_j \;\le\; \mathrm{lse}(\mathbf{z}) \;\le\; \max_j z_j + \log n .
$$

**证明。** 在 :eqref:`eq_mdl-opt-stable-lse` 里令 $c = \max_j z_j$。每一个指数 $e^{z_j - c}$ 都落在 $(0, 1]$ 里，而取到最大值的那一项等于 $1$，因此和落在 $[1, n]$ 里，它的对数落在 $[0, \log n]$ 里。加上 $c$ 就得到两条界。$\blacksquare$

因此对数和指数是一个*软最大值*（soft maximum）。在我们的两类例子里，$\mathrm{lse}(0,t)=\log(1+e^t)$ 与 $\max(0,t)$ 的差距保持在 $\log 2\approx0.69$ 以内，在两个 logit 打平的 $t=0$ 处达到全部差距，并在 $|t|$ 增大时紧贴最大值（:numref:`fig_mdl-opt-softplus-max`）。

![作为软最大值的对数和指数：$\mathrm{lse}(0,t)=\log(1+e^t)$ 与 $\max(0,t)$ 的差距保持在 $\log 2$ 以内，与 $n=2$ 的夹逼界相符。差距在两个 logit 打平的 $t=0$ 处达到峰值，并在 $|t|$ 增大时消失。](../img/mdl-opt-softplus-max.svg)
:label:`fig_mdl-opt-softplus-max`

此外，它的梯度就是 softmax 本身，$\partial\,\mathrm{lse}(\mathbf z)/\partial z_i=e^{z_i}/\sum_j e^{z_j}=\mathrm{softmax}(\mathbf z)_i$。这就是为什么交叉熵对 logit 的梯度，对标签 $y$，简化为 $\mathrm{softmax}(\mathbf z)-\mathbf e_y$；:numref:`sec_mdl-convexity` 也表明对数和指数是凸的（convex）。

从平移后的 logit 减去平移后的对数和指数，就得到 **对数 softmax**（log-softmax），直接计算对数概率，而从不形成概率本身：

$$
\log \mathrm{softmax}(\mathbf{z})_i = (z_i - c) - \log \sum_{j=1}^n e^{z_j - c},
\qquad c=\max_j z_j .
$$
:eqlabel:`eq_mdl-opt-log-softmax`

因为我们从不对最终结果取指数，一个微小的概率不可能在取对数之前下溢到零。注意 :eqref:`eq_mdl-opt-log-softmax` 里一个细微之处：代数上等价的形式 $z_i-\mathrm{lse}(\mathbf z)$ 在浮点里明显更差，因为它先形成大数 $\mathrm{lse}=c+\log\sum_j e^{z_j-c}$，再从大数 $z_i$ 里减去它。这种括号写法能差多少？让我们在 fp32 里、在 logit $(1000, 1001, 1002)$ 上比较两种形式：

```{.python .input #numerical-stability-conditioning-logsumexp}
z = np.array([1000.0, 1001.0, 1002.0], dtype=np.float32)
c = z.max()
s = np.log(np.exp(z - c).sum())           # log sum exp(z - c), in [0, log 3]
with np.errstate(over='ignore'):
    print('naive log(sum(exp(z))):', np.log(np.exp(z).sum()))
lse = c + s
print('lse = c + s           :', lse, '  float32 gap at 1002:', np.spacing(c))
log_p_sub = z - lse                       # forms lse, then subtracts it
log_p = (z - c) - s                       # never forms c + s
print(f'sum of exp(z - lse)    : {np.exp(log_p_sub).sum():.8f}')
print(f'sum of exp((z - c) - s): {np.exp(log_p).sum():.8f}')
```

直接计算上溢到 `inf`——即便在 fp64 里也会如此，因为 $1000>709.78$，而这正是开篇把 `inf/inf` 变成三个 `NaN` 的原因。平移后的值 $\mathrm{lse}=1002.4076$ 舒适地坐在夹逼 $[1002, 1002+\log 3]$ 之内。更有意思的是，两种对数 softmax 形式并不一致：对 $z_i-\mathrm{lse}$ 取指数得到的概率之和为 $1.0000132$，而 :eqref:`eq_mdl-opt-log-softmax` 之和为 $1.0000000$。

$z_i-\mathrm{lse}$ 为什么丢了精度？令人惊讶的是，减法本身一点误差都没有犯。每当两个浮点数彼此相差不超过两倍，它们的差就可以精确表示，因为二者都是较小数间距的倍数，它们的差不需要额外的位（Sterbenz 引理（Sterbenz's lemma），练习 :exref:`ex_mdl-numerical-stability-conditioning-exact-subtraction`）。

误差更早进入，是在 $\mathrm{lse}$ 被存储的时候。在 $1002$ 附近，fp32 数相距 $2^{-14}\approx6.1\times10^{-5}$，因此真实值 $1002.4076060$ 向下舍入了 $1.32\times10^{-5}$。每一个按 $z_i-\mathrm{lse}$ 算出的对数概率于是都偏高 $1.32\times10^{-5}$，每一个由此得到的概率都被因子 $e^{1.32\times10^{-5}}$ 放大，而它们的和超出 $1$ 达 $1.32\times10^{-5}$。指数上的绝对误差在取指数之后变成同样大小的相对误差，而减法只是暴露了已经坐在其输入里的误差——这正是 :numref:`subsec_mdl-catastrophic-cancellation` 的中心主题。

### 由 logit 计算交叉熵（Cross-Entropy from Logits）

标签 $y$ 的交叉熵损失就是负的对数 softmax，因此 :eqref:`eq_mdl-opt-log-softmax` 直接从 logit 给出它：

$$
-\log \mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y .
$$
:eqlabel:`eq_mdl-opt-ce-from-logits`

这样计算损失需要一次稳定的对数和指数和一次减法，而从不形成概率。在我们的贯穿例子里，类别 $0$ 的损失是 $\mathrm{lse}(0,t)-0=\log(1+e^t)$。若我们改为先计算概率，真实类别的概率 $e^{-t}/(1+e^{-t})\approx e^{-t}$ 一旦 $t>87.3$ 就掉到 fp32 的正规范围以下，并在 $t=104$ 附近完全下溢到零，把它的负对数送到 $\infty$。让我们用库的内置函数比较这两条路线，取跨过那道悬崖的 $t=103$ 和 $104$：

```{.python .input #numerical-stability-conditioning-cross-entropy}
#@tab mxnet
print('    t  CE from logits    CE via probabilities')
for t in [20.0, 60.0, 103.0, 104.0]:
    logits = mnp.array([[0.0, t]])        # the label is class 0, the unlikely one
    from_logits = -npx.log_softmax(logits, axis=1)[0, 0]
    from_probs = -mnp.log(npx.softmax(logits, axis=1))[0, 0]
    print(f'{t:5.0f}  {float(from_logits):15.4f}  {float(from_probs):15.4f}')
```

```{.python .input #numerical-stability-conditioning-cross-entropy}
#@tab pytorch
print('    t  CE from logits    CE via probabilities')
for t in [20.0, 60.0, 103.0, 104.0]:
    logits = torch.tensor([[0.0, t]])
    y = torch.tensor([0])                        # label = the unlikely class
    from_logits = F.cross_entropy(logits, y)
    probs = F.softmax(logits, dim=1)             # stable softmax, then...
    from_probs = -torch.log(probs[0, y])         # ...take the log yourself
    print(f'{t:5.0f}  {from_logits.item():15.4f}  {from_probs.item():15.4f}')
```

```{.python .input #numerical-stability-conditioning-cross-entropy}
#@tab tensorflow
print('  t  CE from logits  CE via probabilities  Keras from_logits=False')
for t in [20.0, 60.0, 103.0, 104.0]:
    logits = tf.constant([[0.0, t]])
    y = tf.constant([0])                         # label = the unlikely class
    from_logits = tf.keras.losses.sparse_categorical_crossentropy(
        y, logits, from_logits=True)[0]
    probs = tf.nn.softmax(logits)                # stable softmax, then...
    from_probs = -tf.math.log(probs[0, 0])       # ...take the log yourself
    keras = tf.keras.losses.sparse_categorical_crossentropy(
        y, probs, from_logits=False)[0]          # Keras on probabilities
    print(f'{t:3.0f}  {float(from_logits):14.4f}  {float(from_probs):20.4f}'
          f'  {float(keras):23.4f}')
```

```{.python .input #numerical-stability-conditioning-cross-entropy}
#@tab jax
print('    t  CE from logits    CE via probabilities')
for t in [20.0, 60.0, 103.0, 104.0]:
    logits = jnp.array([[0.0, t]])
    y = jnp.array([0])                           # label = the unlikely class
    from_logits = optax.softmax_cross_entropy_with_integer_labels(logits, y)
    from_probs = -jnp.log(jax.nn.softmax(logits)[0, 0])
    print(f'{t:5.0f}  {float(from_logits[0]):15.4f}  {float(from_probs):15.4f}')
```

直接从 logit 计算时，每一行的损失都等于 $t$，而概率路线在 $t=20$ 和 $60$ 与它相符。然而在 $t=103$，概率 $e^{-103}$ 落入次正规范围，接下来发生什么取决于库如何处理次正规数。

:begin_tab:`mxnet`
MXNet 的指数把次正规结果冲刷成 $0$，因此概率变成 $0$，损失在 $t=103$ 以及 $104$ 都已经跳到 `inf`。
:end_tab:

:begin_tab:`pytorch`
PyTorch 保留次正规数：$e^{-103}\approx1.32\times2^{-149}$ 舍入到最小的 fp32 次正规数 $2^{-149}$。只剩一位有效位，因此损失读作 $149\log 2=103.2789$——在第一位小数上就错了，而且没有任何警告。在 $t=104$，$e^{-104}<2^{-150}$ 舍入到 $0$，损失变成 `inf`。
:end_tab:

:begin_tab:`tensorflow`
TensorFlow 的 softmax 把次正规数冲刷到零，在 $t=103$ 和 $104$ 都产生 `inf`。最右一列表明，Keras 掩盖了同样的失败，而不是发出信号：在 `from_logits=False` 时，它在取对数之前把概率裁剪到 $[10^{-7}, 1-10^{-7}]$，并对大约 $16$ 以上的每一个 $t$ 返回 $16.1181=-\log 10^{-7}$——一个平坦的损失，因而梯度为零，完全无视模型的 logit。
:end_tab:

:begin_tab:`jax`
XLA 在编译后的运算里把次正规数冲刷到零，因此概率变成 $0$，损失在 $t=103$ 和 $104$ 都跳到 `inf`。
:end_tab:

实践上的要点很简单：在你真正需要一个概率之前，把损失、似然（likelihood）和后验（posterior）留在对数空间里。:numref:`subsec_softmax-implementation-revisited` 里的融合损失正是为此实现 :eqref:`eq_mdl-opt-ce-from-logits`，:numref:`sec_mdl-information_theory` 解释交叉熵度量什么，而 :numref:`sec_mdl-naive_bayes` 把数百个逐像素对数概率加起来，以避免同样的下溢。

## 灾难性相消（Catastrophic Cancellation）
:label:`subsec_mdl-catastrophic-cancellation`

### 函数的条件数（The Condition Number of a Function）
:label:`subsec_mdl-relative-condition-number`

在 fp32 里，在 $x=10^{-8}$ 处求 $\log(1+x)$ 返回 $0$——相对误差 100%——而库函数 `log1p` 返回 $10^{-8}$。$\log(1+x)$ 在 $x=0$ 附近本身就难算，还是公式该受责备？要系统地回答这类问题，我们需要一个量，它度量一个函数把输入误差放大得多厉害，并且与任何特定算法无关。

可微函数 $f$ 在满足 $f(x)\ne0$ 的点 $x$ 处的**相对条件数**（relative condition number），是 $x$ 的一个小相对扰动变成 $f(x)$ 的相对扰动时所乘的因子。把 $x$ 扰动到 $x(1+\delta)$，在一阶上把输出变成 $f(x(1+\delta))\approx f(x)+xf'(x)\,\delta$。把这一变化除以 $f(x)$，得到放大因子

$$
\kappa_f(x)=\left|\frac{x\,f'(x)}{f(x)}\right| .
$$
:eqlabel:`eq_mdl-opt-kappa-f`

例如，指数函数有 $\kappa_f(x)=|x|$：在 $x=88$，一个单位舍入的输入误差变成输出里的 $88$ 个单位。这正是我们刚在对数 softmax 单元格里看到的机制：指数上的绝对误差变成概率里同样大小的相对误差。注意，$\kappa_f$ 是精确数学函数的一阶性质。它丝毫不谈 $f$ 如何被求值，并且在 $f(x)=0$ 处失效，因为那里相对误差没有定义。

减法有两个输入，同样的一阶推理对二者都适用。假设 $\hat a=a(1+\delta_a)$ 与 $\hat b=b(1+\delta_b)$ 带着相对误差 $|\delta_a|,|\delta_b|\le u$，并假设减法本身是精确的。则 $\hat a-\hat b=(a-b)+(a\delta_a-b\delta_b)$，因此三角不等式把差的相对误差界为

$$
\frac{|(\hat a-\hat b)-(a-b)|}{|a-b|}
=\frac{|a\delta_a-b\delta_b|}{|a-b|}
\le \frac{|a| + |b|}{|a - b|}\; u .
$$
:eqlabel:`eq_mdl-opt-cancellation-factor`

因子 $(|a|+|b|)/|a-b|$ 是减法的条件数，并且每当 $a\approx b$ 时它就会爆炸。把两个已经带着舍入误差、又几乎相等的数相减，称为**灾难性相消**（catastrophic cancellation）：准确的前导数字互相抵消，把尾随数字里的噪声提升成答案的前导数字。作为参考，下表收集了若干常见问题的条件数：

| 问题 | $\kappa_f$ | 敏感区域 |
|----|----|----|
| $a-b$ | $(\lvert a\rvert+\lvert b\rvert)/\lvert a-b\rvert$ | 当 $a\approx b$ 时很大 |
| $\log(1+x)$ | $x/((1+x)\log(1+x))$ | 在 $x=10^{-8}$ 为 $1.000$，在 $x=0.5$ 为 $0.82$ |
| $e^x$ | $\lvert x\rvert$ | 对很大的 $\lvert x\rvert$ 很大 |
| $1-\cos x$ | $x\sin x/(1-\cos x)$ | 当 $x\to0$ 时趋于 $2$ |
| $\sqrt x$ | $1/2$ | 始终如此 |
| 均值为 $m$、散布为 $s$ 的数据的方差 | 至多 $2(1+\lvert m\rvert/s)$ | 下文推导 |

第二行解决了我们开篇的问题：$\log(1+x)$ 在 $x=0$ 附近完全良态（$\kappa_f\approx 1$）。朴素算法 `log(1 + x)` 失败，是因为它绕经一个病态的中间步骤。它先形成 $y=1+x$，再在 $y\approx 1$ 处求 $\log y$，而那里对数有 $\kappa_{\log}(y)=1/|\log y|\approx 1/x=10^8$。舍入 $1+x$ 在 $y$ 里引入数量级为 $u$ 的相对误差，再被 $\log$ 放大 $10^8$ 倍——在 fp32 里超过 100%。相比之下，`log1p` 写得使 $1+x$ 的舍入误差从不进入结果；对微小的 $x$，它干脆返回 $x$。

这给出整节的组织原则：*不稳定算法会把一个良态问题绕经一个病态中间步骤。* 每当 $\kappa_f$ 很小而算得的答案很差，算法就有过错，我们应当改写它。每当 $\kappa_f$ 本身很大，没有任何算法能挽救答案——我们必须改问题本身，这是 :numref:`subsec_mdl-conditioning-revisited` 的主题。

### 几乎相等的数相减（Subtraction of Nearly Equal Numbers）

让我们在代码里检验这一点。下面的单元格重复 $\log(1+x)$ 实验，然后把两个在前七位十进制数字上一致的 fp32 数相减，$1.0002344$ 与 $1.0002341$，它们的真实差是 $3.0\times10^{-7}$：

```{.python .input #numerical-stability-conditioning-log1p}
x = np.float32(1e-8)
print('float32 rounds 1 + x to:', np.float32(1.0) + x)
print('log(1 + x) =', np.log(np.float32(1.0) + x), '   log1p(x) =', np.log1p(x))
a, b = np.float32(1.0002344), np.float32(1.0002341)
print(f'stored a = {float(a):.10f}, b = {float(b):.10f}')
print('a - b =', a - b, '=', (a - b) / np.spacing(np.float32(1.0)), 'ulps of 1')
print('float64: log(1 + 1e-20) =', np.log(1 + 1e-20),
      '  log1p(1e-20) =', np.log1p(1e-20))
```

在 $1$ 与 $2$ 之间，每一个 fp32 差都是 $\varepsilon_{\mathrm{mach}}=1.19\times10^{-7}$ 的整数倍，而真实差 $3.0\times10^{-7}$ 并不落在那张网格上。减法返回了两个末位单位，$2.38\times10^{-7}$（偏小 20%），然而它再一次没有犯自己的误差。输入被存成 $1.0002343655$ 与 $1.0002341270$，它们的精确差就是单元格打印的那个；误差已经烤进存储的输入里。这里相消因子 :eqref:`eq_mdl-opt-cancellation-factor` 是 $2.0005/(3\times10^{-7})\approx7\times10^6$。乘以 $u\approx6\times10^{-8}$，它允许高达 $0.4$ 的相对误差，而观察到的 $0.2$ 稳稳落在界内。

同样的相消出现在 $0$ 附近的 $\log(1+x)$ 与 $e^x-1$（那里 `log1p` 与 `expm1` 避开它）、$0$ 附近的 $1-\cos x$（改写成 $2\sin^2(x/2)$），以及当 $b^2\gg 4|ac|$ 时的二次公式（练习 :exref:`ex_mdl-numerical-stability-conditioning-blame`）。在这些情形的每一个里，一次代数改写都去掉了那个惹事的减法。

有限差分（finite difference）是我们无法消除减法、只能接受折中的那一处。数值梯度检验把自动微分（automatic differentiation）与前向差分（forward difference） $(f(x+h)-f(x))/h$ 相比较。步长 $h$ 应当取多小？由泰勒定理（Taylor's theorem），数学上的截断误差（truncation error）大约是 $\tfrac h2|f''(x)|$，它随 $h\to 0$ 而缩小。与此同时，每一次函数求值带着大约 $u|f(x)|$ 的舍入误差，把它们的差除以 $h$ 会把该误差放大到大约 $2u|f(x)|/h$，它随 $h\to 0$ 而爆炸。总误差在两项平衡处取到最小，即

$$
h^\star=2\sqrt{\frac{u\,|f(x)|}{|f''(x)|}},
\qquad \textrm{with error about } 2\sqrt{u\,|f(x)f''(x)|} .
$$

因为最优误差按 $\sqrt{u}$ 缩放，最好的前向差分只保住格式大约一半的位数。对 $x=1$ 处的 $f=\sin$，这预测 fp64 里 $h^\star\approx2\times10^{-8}$（误差 $1.8\times10^{-8}$），fp32 里 $h^\star\approx5\times10^{-4}$。让我们在两种格式里把 $h$ 从 $10^{-2}$ 扫到 $10^{-12}$，直接看见这一取舍：

```{.python .input #mdl-numerical-stability-conditioning-subtraction-of-nearly-equal-numbers-1}
print('      h   error in fp64   error in fp32')
for h in 10.0 ** -np.arange(2, 13):
    err = [abs(float((np.sin(t(1) + t(h)) - np.sin(t(1))) / t(h)) - np.cos(1.0))
           for t in (np.float64, np.float32)]  # forward difference of sin at 1
    print(f'{h:7.0e}  {err[0]:14.1e}  {err[1]:14.1e}')
```

在 fp64 里，误差从 $h=10^{-2}$ 处的 $4\times10^{-3}$（那里截断占主导）随 $h$ 线性下降，到 $h=10^{-8}$ 附近大约 $10^{-8}$（任何一个单独 $h$ 上的精确值会随舍入噪声起伏），然后在 $h=10^{-12}$ 处随着相消接管而爬回 $4\times10^{-5}$。在 fp32 里，$h=10^{-3}$ 到 $10^{-4}$ 的甜点只留下大约三位正确数字；从 $h=10^{-8}$ 往下，$1+h$ 直接舍入到 $1$，使差商为 $0$，误差等于整个导数 $\cos 1=0.54$。这就是为什么数值梯度检验应当总是在 fp64 里跑。

也请注意，换成更高精度从不治好相消——它只是把失败推到更小的输入。更早那个 `log1p` 单元格的最后一行表明，`log(1 + 1e-20)` 在 fp64 里返回 $0$，正如 fp32 在 $10^{-8}$ 处所做的那样，而 `log1p` 在两种格式里都保持准确。重新表述表达式，去掉的是那个病态步骤本身 :cite:`Higham.2002`。

### 单遍方差（One-Pass Variance）

灾难性相消也藏在看起来完全无辜的公式里。计算样本方差是经典例子——并且它直接关系到深度学习，那里归一化层（normalization layer）与数据预处理流水线不停地计算方差。

对均值为 $m$、标准差（standard deviation）为 $s$ 的数据 $x_1,\ldots,x_N$，教科书恒等式

$$
\frac1N\sum_{i=1}^N(x_i-m)^2 = \frac1N\sum_{i=1}^N x_i^2 - m^2 ,
$$

诱使我们只累加 $x_i$ 与 $x_i^2$ 的和，在单遍里计算方差。在精确算术里这条恒等式无懈可击；在浮点里它是一个陷阱。每当 $s\ll|m|$，右边两项都坐在 $m^2$ 附近，而它们的差是 $s^2$，因此相消因子 :eqref:`eq_mdl-opt-cancellation-factor` 大约是 $2m^2/s^2$。对 $m=10^9$ 与 $s=1$，该因子达到 $2\times10^{18}$——比 fp64 所能吸收的 $10^{16}$ 还大两个数量级。

这份损失里有多少是问题本身逼出来的？让我们检查方差的条件数。把每一个输入 $x_i$ 扰动一个相对误差 $\delta_i$，满足 $|\delta_i|\le u$，把 $x_i$ 换成 $x_i+x_i\delta_i$。方差对 $x_i$ 的导数是 $\tfrac2N(x_i-m)$，因为 $m$ 的诱导变化乘上 $\sum_i(x_i-m)=0$。写成 $x_i=(x_i-m)+m$，方差的一阶变化因此是

$$
\frac2N\sum_{i=1}^N(x_i-m)\,x_i\delta_i
=\frac2N\sum_{i=1}^N(x_i-m)^2\delta_i+\frac{2m}N\sum_{i=1}^N(x_i-m)\,\delta_i .
$$

第一个和的大小至多为 $2s^2 u$。由柯西–施瓦茨不等式（Cauchy–Schwarz inequality），第二个的大小至多为 $2|m|u\cdot\frac1N\sum_i|x_i-m|\le 2|m|s\,u$。除以 $s^2$ 表明，方差的相对条件数至多为 $2(1+|m|/s)\approx 2|m|/s$，在这里大约是 $2\times10^9$（选取 $\delta_i=u\,\mathrm{sign}(x_i-m)$，对高斯数据给出 $1.6\,|m|/s$）。因此问题本身只允许 $2\times10^9 u\approx 2\times10^{-7}$ 的误差——大约七位准确数字。相比之下，朴素的单遍公式遭受数量级为 $(m/s)^2 u$ 的误差：它把条件数*平方*，正如正规方程（normal equations）将在 :numref:`subsec_mdl-conditioning-revisited` 里把矩阵的条件数平方。

一个稳定的单遍算法把所有偏差保持在尺度 $s$ 上，而不是 $m^2$。:citet:`Welford.1962` 维护一个运行均值 $m_k$ 和一个*中心化*平方的运行和 $M_k = \sum_{i \le k} (x_i - m_k)^2$，并用每一个新样本相对先前均值的偏差 $d_k=x_k-m_{k-1}$ 更新二者：

$$
m_k = m_{k-1} + \frac{d_k}{k},
\qquad
M_k = M_{k-1} + d_k\,(x_k - m_k).
$$
:eqlabel:`eq_mdl-opt-welford`

注意 $M_k$ 更新里的不对称：它把相对*旧*均值的偏差乘以相对*新*均值的偏差。正是这种不对称使递推精确：

**命题（Welford 递推）。** *取 $m_0 = M_0 = 0$，递推 :eqref:`eq_mdl-opt-welford` 对每一个 $k \ge 1$，在精确算术里满足*

$$
m_k = \frac{1}{k} \sum_{i=1}^k x_i,
\qquad
M_k = \sum_{i=1}^k (x_i - m_k)^2 .
$$

**证明。** 均值恒等式 $k\, m_k = (k-1)\, m_{k-1} + x_k$ 立刻由第一条递推得出。对 $M_k$，我们对 $k$ 归纳。利用 $m_k - m_{k-1} = d_k/k$ 与 $x_k - m_k = d_k\,(k-1)/k$，我们拆出第 $k$ 项，并把前 $k-1$ 项重新中心化到 $m_{k-1}$ 周围：

$$
\begin{aligned}
\sum_{i=1}^{k} (x_i - m_k)^2
&= \sum_{i=1}^{k-1} \left( (x_i - m_{k-1}) - \tfrac{d_k}{k} \right)^2 + (x_k - m_k)^2 \\
&= M_{k-1} + (k-1)\tfrac{d_k^2}{k^2} + \tfrac{(k-1)^2}{k^2}d_k^2 .
\end{aligned}
$$

交叉项消失，因为 $\sum_{i \le k-1} (x_i - m_{k-1}) = 0$，而归纳假设把第一个和认作 $M_{k-1}$。把剩下两项合起来得到 $\frac{k-1}{k}\,d_k^2 = d_k \cdot d_k\frac{k-1}{k} = d_k(x_k - m_k)$，这正是递推所加上的。$\blacksquare$

证明 Welford 递推在浮点里也保持准确是更难的一步，这里我们只勾勒直觉（完整分析见 :citet:`Higham.2002`）。乍一看，Welford 的更新仍在减大数，因为 $x_k$ 与 $m_{k-1}$ 都坐在 $10^9$ 附近。然而由 Sterbenz 引理，那次减法是精确的，而 $x_k$ 是精确的输入数据，因此 $d_k$ 里唯一的误差来自运行均值——在 $10^5$ 步上，在 $|m|$ 处至多几十个末位单位。因此加进 $M_k$ 的每一个量都是尺度为 $s$ 的偏差，于是更新里的舍入误差相对 $s^2$ 进入，而不是相对 $m^2$。即便均值里有一个常数偏移 $\varepsilon$，也只把中心化平方和移动 $N\varepsilon^2$，因为一阶项乘上 $\sum_i(x_i-m)=0$。在实践中，Welford 的误差与问题自身的敏感性相符，$u|m|/s\approx 1.1\times10^{-7}$，而朴素的单遍公式遭受 $(m/s)^2 u\approx 100$ 的误差。

让我们在 $10^5$ 个均值为 $10^9$、方差为 $1$ 的 fp64 样本上，比较全部三种方法——朴素单遍、Welford，以及一个两遍参考：

```{.python .input #numerical-stability-conditioning-welford}
rng = np.random.default_rng()
x = 1e9 + rng.normal(0.0, 1.0, size=100_000)    # mean 1e9, variance 1

naive = (x**2).mean() - x.mean()**2             # one pass, cancels
two_pass = ((x - x.mean())**2).mean()           # subtract the mean first

m, M = 0.0, 0.0                                 # Welford: one pass
for k, xk in enumerate(x, start=1):
    d = xk - m
    m += d / k                                  # m_k
    M += d * (xk - m)                           # M_k
welford = M / len(x)

print(f'naive E[x^2] - E[x]^2 : {naive:12.6f}   (= {naive / 128:.0f} x 128)')
print(f'Welford, one pass     : {welford:12.6f}')
print(f'two-pass reference    : {two_pass:12.6f}')
print(f'Welford vs two-pass   : {abs(welford - two_pass) / two_pass:.1e} relative')
print('float64 gap near 1e18 :', np.spacing(1e18))
```

朴素的单遍估计出来是 $128$ 的精确倍数（通常是 $0$、$\pm128$ 或 $\pm256$），离真实方差 $1$ 很远，并且常常为负。为什么是 $128$？$\frac1N\sum x_i^2$ 与 $m^2$ 都落在 $[2^{59}, 2^{60})$ 里，那里相邻的 fp64 数相距 $2^{59-52}=128$，因此它们的差只能是 $128$ 的倍数：我们预测的大约 $100$ 的误差，被量化到网格上。另一方面，Welford 递推与两遍参考至少相符到七位——并且常常八位或九位，因为符号相反的舍入误差在求和中部分相消。

每当方差在单遍里被累加，同样的谨慎都适用，例如在数据集上计算流式统计量。（批量归一化（batch normalization）为推理（inference）维护的运行矩是指数移动平均（exponential moving average），:numref:`sec_batch_norm`，它们并不把很大的运行和相减。）

### 求和顺序（Summation Order）

朴素方差与两遍参考都对 $10^5$ 个数求和，而在浮点里加法的顺序要紧。每一次加法引入一个因子 $(1+\delta_k)$，因此在朴素的从左到右求和里，第一项要穿过全部 $n-1$ 次舍入。在 $u$ 的一阶上，从左到右的和满足

$$
\Bigl|\mathrm{fl}\Bigl(\sum_{i=1}^n x_i\Bigr)-\sum_{i=1}^n x_i\Bigr|
\le(n-1)\,u\sum_{i=1}^n|x_i| .
$$

因为早先的项累积每一次后续加法的舍入误差，最坏情形误差随 $n$ 线性增长。*成对*（pairwise）求和通过递归地对数组的两半求和来避开这一点，因此每一项只穿过 $\log_2 n$ 次加法，界缩小到 $u\log_2 n\sum_i|x_i|$；NumPy 的 `sum` 使用这一想法的分块版本。Kahan 补偿求和更进一步，用一个运行校正变量携带每一次加法的舍入误差，以达到与 $n$ 无关的误差界（练习 :exref:`ex_mdl-numerical-stability-conditioning-summation-error-growth`）。让我们把 fp32 的 $0.1$（其存储值为 $0.100000001490\ldots$）的 $10^7$ 份拷贝既从左到右、也成对地加起来，把成对数组用零填充到 $2^{24}$ 个条目，并反复把相邻对相加：

```{.python .input #mdl-numerical-stability-conditioning-summation-order}
x = np.full(10_000_000, 0.1, dtype=np.float32)
exact = len(x) * float(x[0])                  # x[0] = 0.100000001490...
s = np.concatenate([x, np.zeros(2**24 - len(x), np.float32)])  # pad to 2^24
while len(s) > 1:                             # pairwise: add neighbors, halve
    s = s[0::2] + s[1::2]
print(f'in order (cumsum): {np.cumsum(x)[-1]:16.4f}')
print(f'pairwise         : {s[0]:16.4f}')
print(f'exact            : {exact:16.4f}')
```

从左到右的和停在 $1{,}087{,}937$——几乎偏高 9%，尽管仍在其界 $(n-1)u\sum_i|x_i|\approx6\times10^5$ 之内。成对求和落在 $1{,}000{,}000$，与精确和相差不到 $0.015$，并且稳稳落在其界 $u\log_2 n\sum_i|x_i|\approx1.4$ 之内。

从左到右漂移背后的罪魁，是抹掉小权重更新的同一个网格效应：每一个加数都被舍入到当前运行和的间距上。一旦和越过 $2^{19}=524{,}288$，fp32 数相距 $1/16$，因此 $0.1$ 等于 $1.6$ 个间距，每一次加法都向上舍入到两个间距 $0.125$——偏大 25%。在 $2^{20}$ 以上，间距加倍到 $1/8$，每一个加数再次舍入到 $0.125$；更早，在 $2^{17}$ 与 $2^{19}$ 之间，它向下舍入到 $0.09375$。因为浮点加法不满足结合律，跨 GPU 线程的并行归约，从一台设备或一次运行到另一次，不必产生完全相同的比特。幸好，Welford 递推也支持成对归约：练习 :exref:`ex_mdl-numerical-stability-conditioning-pairwise-merge` 里的合并规则把两份部分和的统计量合在一起，分布式训练正是这样跨设备合并运行矩的。

## 条件性（Conditioning）
:label:`subsec_mdl-conditioning-revisited`

矩阵的条件数与岭回归（ridge regression）的滤波因子（filter factor）在 :numref:`sec_mdl-svd-low-rank` 里展开。这里新的是前向误差（forward error）与后向误差（backward error）、一个度量后向误差的公式，以及正规方程在位数上的代价。

### 两条几乎平行的直线（Two Nearly Parallel Lines）
:label:`subsec_mdl-two-lines`

到目前为止，一次计算的答案是一个数。对线性方程组，它是一个向量，而 :numref:`subsec_mdl-condition-number` 在方程组

$$
x_1+x_2=2, \qquad x_1+1.0001\,x_2=2.0001 ,
$$

上表明这样一个答案可以有多脆弱。解是 $(1,1)$，而把第二个右端抬高 $10^{-4}$，即数据里 $3.5\times10^{-5}$ 的相对变化，会把它移到 $(0,2)$。每一个方程是平面里的一条直线，解是直线相交之处。这两条直线的斜率是 $-1$ 与 $-0.9999$，并以 $0.003^\circ$ 的角相交，因此稍微移动其中一条，就会让交点沿着另一条滑得很远（:numref:`fig_mdl-opt-two-lines`）。

![当直线几乎平行时，线性方程组是敏感的。(a) 两条互相垂直的直线在 $(1,1)$ 相交；把第二条移动 $0.1$，交点移动 5%：放大 $1$，$\kappa=1$。(b) 直线 $x_1+x_2=2$ 与 $x_1+1.1x_2=2.1$ 也在 $(1,1)$ 相交，但同样的移动把交点移到 $(0,2)$，即 $\mathbf{b}$ 变化 3.4% 带来 100% 的变化：放大 $29$，被 $\kappa\approx42$ 所界。正文的方程组用 $1.0001$ 代替 $1.1$，几何相同，夹角为 $0.003^\circ$，$\kappa\approx4\times10^4$。](../img/mdl-opt-two-lines.svg)
:label:`fig_mdl-opt-two-lines`

让我们从另一个方向读同一组数字。假设一个求解器对原方程组返回了 $\hat{\mathbf x}=(0,2)$。它的**前向误差**，即到真实解的距离，是 100%。然而 $(0,2)$ 是一个邻近问题的精确解，也就是把 $b_2$ 改变 $10^{-4}$ 的那个。数据的这种最小改变就是**后向误差**。后向误差很小的求解器精确地解出了一个邻近问题，却仍可能离答案很远。

离得多远是问题的性质，而不是求解器的性质。它再次是 :numref:`subsec_mdl-relative-condition-number` 的条件数，现在针对函数 $\mathbf b\mapsto\mathbf A^{-1}\mathbf b$：输入的相对变化变成输出的相对变化所能达到的最大因子，在所有右端以及变化的所有方向上取值。对奇异值（singular value）为 $\sigma_1\ge\cdots\ge\sigma_d>0$ 的矩阵，该因子是 $\kappa(\mathbf A)=\sigma_1/\sigma_d$（:numref:`subsec_mdl-condition-number`），而对这两条直线大约是 $4\times10^4$。移动 $(0,10^{-4})$ 实现了其中的 $2.8\times10^4$，因为它并不沿着被放得最大的那个方向。

### 后向误差与前向误差（Backward and Forward Error）

对线性方程组 $\mathbf A\mathbf x=\mathbf b$ 与一个算得的解 $\hat{\mathbf x}$，前向误差是 $\|\hat{\mathbf x}-\mathbf x\|/\|\mathbf x\|$，而后向误差是使 $\hat{\mathbf x}$ 精确的数据最小改变的大小。若一个算法的后向误差是 $u$ 的数量级，从而它返回一个与给定问题只差大约一次数据舍入的问题的精确答案，则称该算法是**后向稳定**（backward stable）的。奇异值分解（singular value decomposition, SVD）与 QR 分解（QR decomposition）是后向稳定的，实践中 `np.linalg.solve` 所用的带主元（pivoting）的 LU 分解（LU decomposition）也是。单遍方差则不是：任何数据集的方差都非负，因此一个负的输出不是任何数据的精确方差。

定义要求对数据的所有改变做一次极小化。幸好，对矩阵的改变它有闭式（closed form），可由残差（residual）算出。

**命题（由残差得到的后向误差）。** *设 $\hat{\mathbf x}\ne\mathbf 0$ 且 $\mathbf r=\mathbf b-\mathbf A\hat{\mathbf x}$。满足 $(\mathbf A+\Delta\mathbf A)\hat{\mathbf x}=\mathbf b$ 的最小 $\|\Delta\mathbf A\|_2$ 是 $\|\mathbf r\|/\|\hat{\mathbf x}\|$，由 $\Delta\mathbf A=\mathbf r\hat{\mathbf x}^\top/\|\hat{\mathbf x}\|^2$ 达到。*

**证明。** 任何这样的 $\Delta\mathbf A$ 都满足 $\Delta\mathbf A\hat{\mathbf x}=\mathbf b-\mathbf A\hat{\mathbf x}=\mathbf r$，因此 $\|\mathbf r\|\le\|\Delta\mathbf A\|\,\|\hat{\mathbf x}\|$。秩一矩阵 $\mathbf r\hat{\mathbf x}^\top/\|\hat{\mathbf x}\|^2$ 把 $\hat{\mathbf x}$ 映到 $\mathbf r$，它的范数（norm）是 $\|\mathbf r\|\,\|\hat{\mathbf x}\|/\|\hat{\mathbf x}\|^2=\|\mathbf r\|/\|\hat{\mathbf x}\|$。$\blacksquare$

相对 $\mathbf A$ 的大小，后向误差是

$$
\omega=\frac{\|\mathbf b-\mathbf A\hat{\mathbf x}\|}{\|\mathbf A\|\,\|\hat{\mathbf x}\|} .
$$
:eqlabel:`eq_mdl-opt-residual-backward-error`

小残差认证小后向误差，无论问题的条件如何。对两直线方程组里的 $\hat{\mathbf x}=(0,2)$，$\mathbf r=(0,-10^{-4})$，并且 $\omega=10^{-4}/(2.00005\cdot2)=2.5\times10^{-5}$。同时扰动 $\mathbf b$ 的版本归于 Rigal 与 Gaches（见 :citet:`Higham.2002`）。在浮点里，残差本身是带着舍入误差算出来的，因此打印出来低于大约 $u$ 的 $\omega$ 值是噪声。

条件数把后向误差转换成前向误差。这是应当记住的结果，它的证明只需要两个范数 $\|\mathbf A\|=\sigma_1$ 与 $\|\mathbf A^{-1}\|=1/\sigma_d$（:numref:`sec_mdl-svd-low-rank`）。

**命题（前向误差 $\le$ 条件数 $\times$ 后向误差）。** *设 $\mathbf{A}$ 可逆，设 $\mathbf{A}\mathbf{x} = \mathbf{b}$，并假设算得的 $\hat{\mathbf{x}}$ 精确求解一个邻近方程组，$(\mathbf{A} + \Delta\mathbf{A})\,\hat{\mathbf{x}} = \mathbf{b}$，其中 $\|\Delta\mathbf{A}\| \le \omega \|\mathbf{A}\|$。则*

$$
\frac{\|\hat{\mathbf{x}} - \mathbf{x}\|}{\|\hat{\mathbf{x}}\|}
\;\le\; \kappa(\mathbf{A})\, \omega .
$$
:eqlabel:`eq_mdl-opt-backward-forward`

**证明。** 从 $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ 减去 $\mathbf{A}\mathbf{x} = \mathbf{b}$，得到 $\mathbf{A}(\hat{\mathbf{x}} - \mathbf{x}) = -\Delta\mathbf{A}\,\hat{\mathbf{x}}$，从而 $\hat{\mathbf{x}} - \mathbf{x} = -\mathbf{A}^{-1}\Delta\mathbf{A}\,\hat{\mathbf{x}}$，并且

$$
\|\hat{\mathbf{x}} - \mathbf{x}\|
\le \|\mathbf{A}^{-1}\|\, \|\Delta\mathbf{A}\|\, \|\hat{\mathbf{x}}\|
\le \frac{1}{\sigma_d}\, \sigma_1\, \omega\, \|\hat{\mathbf{x}}\|
= \kappa(\mathbf{A})\,\omega\, \|\hat{\mathbf{x}}\| .
\qquad\blacksquare
$$

这里的误差是相对我们手头的向量 $\hat{\mathbf x}$ 来度量的。相对真实的 $\mathbf x$，代入 $\|\hat{\mathbf x}\|\le\|\mathbf x\|+\|\hat{\mathbf x}-\mathbf x\|$ 并对 $\|\hat{\mathbf x}-\mathbf x\|$ 求解，在 $\kappa\omega<1$ 时给出界 $\kappa\omega/(1-\kappa\omega)$，在一阶上相同。在两直线方程组上，$\kappa\omega=4\times10^4\cdot
2.5\times10^{-5}=1.0$，而相对 $\hat{\mathbf x}$ 的误差是 $\|(-1,1)\|/\|(0,2)\|=0.71$，落在界内。对右端而不是矩阵的误差，对应的界出现在 :numref:`subsec_mdl-condition-number`。

后向稳定的求解器有 $\omega\approx u$，对界取 $\log_{10}$ 得到经验法则

$$
\textrm{correct digits in } \hat{\mathbf{x}}
\;\approx\; \textrm{digits carried by the format} \;-\; \log_{10} \kappa(\mathbf{A}).
$$

这条法则是最坏情形。条件数 $\kappa=10^3$ 的矩阵可以丢掉 fp32 七位数字里的三位。本章的贯穿例子 $\tfrac12(x_1^2+1000x_2^2)$ 有那个 $\kappa$，却一位也不丢：它的矩阵是对角的，每一个未知数只做一次正确舍入的除法。

### 例子：希尔伯特矩阵（Example: The Hilbert Matrix）

**希尔伯特矩阵**（Hilbert matrix） $\mathbf H_{ij}=1/(i+j-1)$，$i,j=1,\ldots,n$，其条件数随 $n$ 指数增长：它的行以与上面两条直线同样的方式变得几乎平行。我们求解 $\mathbf H\mathbf x=\mathbf b$，其中 $\mathbf b=\mathbf H\mathbf 1$，精确解是 $\mathbf 1$，并把前向误差与经验法则以及后向误差 :eqref:`eq_mdl-opt-residual-backward-error` 相比较。在评判求解器之前有一句提醒。在 fp64 里计算 $\mathbf b=\mathbf H\mathbf 1$ 会舍入 $\mathbf b$ 的每一个分量，这是求解器开始之前一次相对大小为 $u$ 的数据改变。（把分量 $1/3$、$1/7$、…… 舍入在这里并无害处，因为 $\mathbf b$ 是由存储的矩阵构造的。）单是这一点要付出多少？每一个 fp64 数都是有理数，因此存储的方程组也可以完全不经舍入来求解，即在 `Fraction` 分量上做高斯–若尔当消元（Gauss–Jordan elimination）。表格把那次精确求解的误差与 `np.linalg.solve` 的误差并列报告。

```{.python .input #mdl-numerical-stability-conditioning-example-the-hilbert-matrix-1}
def solve_exact(A, b):
    """Gauss-Jordan elimination in exact rational arithmetic."""
    M = [[Fraction(a) for a in row] + [Fraction(c)] for row, c in zip(A, b)]
    n = len(M)
    for j in range(n):              # no pivoting: A is positive definite here
        for i in range(n):
            if i != j:
                r = M[i][j] / M[j][j]
                M[i] = [a - r * c for a, c in zip(M[i], M[j])]
    return np.array([float(M[i][n] / M[i][i]) for i in range(n)])
```

对维数 $n \in \{4, 6, 8, 10, 12\}$，我们现在构造 $n \times n$ 希尔伯特矩阵 `H` 与右端 `b = H @ x_true`，在条件数、前向误差、保留位数与后向误差上，把浮点求解器 `np.linalg.solve(H, b)` 与 `solve_exact(H, b)` 相比较：

```{.python .input #numerical-stability-conditioning-hilbert}
print(' n     kappa  forward error  digits kept  16 - log10 kappa  backward error'
      '  exact solve error')
for n in [4, 6, 8, 10, 12]:
    i = np.arange(n)
    H = 1.0 / (1.0 + i[:, None] + i[None, :])   # Hilbert matrix
    x_true = np.ones(n)
    b = H @ x_true
    x_hat = np.linalg.solve(H, b)
    kappa = np.linalg.cond(H)
    fwd = np.linalg.norm(x_hat - x_true) / np.linalg.norm(x_true)
    omega = (np.linalg.norm(b - H @ x_hat)
             / (np.linalg.norm(H, 2) * np.linalg.norm(x_hat)))
    exact = np.linalg.norm(solve_exact(H, b) - x_true) / np.linalg.norm(x_true)
    print(f'{n:2d}  {kappa:8.1e}  {fwd:13.1e}  {-np.log10(fwd):11.1f}'
          f'  {16 - np.log10(kappa):16.1f}  {omega:14.1e}  {exact:17.1e}')
```

保留的位数从 $n=4$ 时大约 $13$ 位，降到 $n=12$ 时远低于一位，而后向误差保持在大约 $10^{-16}$ 或更低：每一个算得的向量都求解一个与存储方程组只在第十六或第十七位上不同的方程组。那么，丢掉的位数该怪求解器吗？最后一列宣告它无罪。对存储方程组的精确求解，完全不犯任何舍入误差，却在每一行都以同样数量级的误差错过 $\mathbf 1$，对 $n=8$、$10$ 和 $12$ 大约是 $10^{-7}$、$10^{-4}$ 和 $10^{-1}$。位数是在 $\mathbf b$ 被存储时丢掉的，在任何求解器运行之前。经验法则大约悲观一位（视行而定，从大约半位到大约一位半），因为误差并不与被放得最大的方向对齐。在 $n=12$，$\kappa u\approx2$，界不再约束任何东西。最后几位小数随 LAPACK 构建而变；趋势不变。

### 正规方程的条件性（Conditioning of the Normal Equations）

最小二乘问题 $\min_{\mathbf{w}}\|\mathbf{A}\mathbf{w}-\mathbf{b}\|^2$，其中 $\mathbf A\in\mathbb R^{n\times d}$ 列满秩，由正规方程 $\mathbf{A}^\top\mathbf{A}\mathbf{w}=\mathbf{A}^\top\mathbf{b}$ 求解。这是一条代数上等价、却穿过一个条件更差的矩阵的路线（:numref:`subsec_mdl-condition-number`）：

$$
\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2 .
$$
:eqlabel:`eq_mdl-opt-kappa-squared`

我们以前见过这一点，在单遍方差里：方便的公式把问题的条件数平方。由经验法则，正规方程可以丢掉大约 $2\log_{10}\kappa$ 位。经由 QR（$\mathbf A=\mathbf Q\mathbf R$，其中 $\mathbf Q$ 标准正交（orthonormal）、$\mathbf R$ 为三角）或经由 SVD 的求解直接在 $\mathbf A$ 上工作，并丢掉大约 $\log_{10}\kappa$，*当残差 $\mathbf b-\mathbf A\mathbf w$ 很小时*。残差很大时，最小二乘问题本身更敏感：它的条件数大约是 $\kappa+\kappa^2\tan\theta$，其中 $\theta$ 是 $\mathbf b$ 与 $\mathbf A$ 的列空间（column space）之间的夹角。QR 与 SVD 那时也会丢掉接近 $2\log_{10}\kappa$ 位，但从不比问题所逼出的更多；正规方程无论残差如何都丢掉那么多。

本章的贯穿例子条件太好，显示不出差别：它的设计有 $\mathbf A^\top\mathbf A=\mathrm{diag}(1,1000)$，因此 $\kappa(\mathbf A)=\sqrt{1000}\approx32$。因此单元格从随机标准正交因子以及落在列空间里的右端（零残差）构造更难的设计，取 $\kappa(\mathbf A)=10^3$ 与 $10^6$。我们预期三位与六位的差距：

```{.python .input #numerical-stability-conditioning-normal-equations}
rng = np.random.default_rng()
n, d = 100, 10
for kappa in [1e3, 1e6]:
    U, _ = np.linalg.qr(rng.normal(size=(n, d)))    # orthonormal columns
    V, _ = np.linalg.qr(rng.normal(size=(d, d)))
    sigma = np.logspace(0, -np.log10(kappa), d)     # kappa(A) as chosen
    A = U * sigma @ V.T                             # A = U diag(sigma) V^T
    w_true = rng.normal(size=d)
    b = A @ w_true                                  # zero residual
    w_ne = np.linalg.solve(A.T @ A, A.T @ b)        # normal equations
    w_ls = np.linalg.lstsq(A, b, rcond=None)[0]     # SVD-based solve
    digits = [-np.log10(np.linalg.norm(w - w_true) / np.linalg.norm(w_true))
              for w in (w_ne, w_ls)]
    print(f'kappa(A) = {kappa:.0e}: normal equations keep {digits[0]:4.1f} '
          f'digits, lstsq keeps {digits[1]:4.1f}')
```

在 $\kappa(\mathbf A)=10^3$，正规方程保住大约 $10$ 到 $12$ 位，而 `lstsq` 大约 $14$ 位；在 $10^6$，大约 $4$ 到 $6$ 位，对大约 $11$ 到 $13$ 位。精确位数从一次运行到另一次会差一两位；差距散布在 $\log_{10}\kappa$ 周围，大多落在它的一位之内。这就是为什么 `lstsq` 与 :numref:`subsec_mdl-pseudoinverse` 的伪逆（pseudoinverse）从 SVD 出发，而不是从 $(\mathbf A^\top\mathbf A)^{-1}\mathbf A^\top$ 出发。

### 岭正则化与条件性（Ridge Regularization and Conditioning）

当 $\kappa(\mathbf A)$ 本身很大，因为特征（feature）几乎共线或设计秩亏时，任何算法选择都帮不上忙：必须改问题。有一种改变保住答案。**预条件子**（preconditioner）改变变量，使新问题条件更好，并且它的解映回原来的解。把 $\mathbf A$ 的每一列除以它的范数是一个例子（练习 :exref:`ex_mdl-numerical-stability-conditioning-feature-scaling`），而 :numref:`sec_mdl-adaptive-stochastic-methods` 的逐坐标步长在优化器（optimizer）内部做同样的事。

岭正则化也改变答案。它极小化 $\tfrac12\|\mathbf{A}\mathbf{w}-\mathbf{b}\|^2+\tfrac\lambda2\|\mathbf{w}\|^2$，其极小化点是

$$
\mathbf{w}_\lambda = (\mathbf{A}^\top\mathbf{A} + \lambda \mathbf{I})^{-1} \mathbf{A}^\top \mathbf{b} ,
$$
:eqlabel:`eq_mdl-opt-ridge-solution`

即 :numref:`subsec_mdl-pseudoinverse` 的岭解。设 $\sigma_1\ge\cdots\ge\sigma_d\ge0$ 是 $\mathbf A\in\mathbb R^{n\times d}$ 的奇异值，超出其秩时 $\sigma_i=0$。矩阵 $\mathbf A^\top\mathbf A+\lambda\mathbf I$ 有 $\mathbf A^\top\mathbf A$ 的特征向量（eigenvector）以及特征值（eigenvalue） $\sigma_i^2+\lambda\ge\lambda>0$。因此它是正定（positive definite）的，从而即便 $\mathbf A$ 秩亏也可逆，并且

$$
\kappa(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I})
= \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda} .
$$
:eqlabel:`eq_mdl-opt-ridge-kappa`

每当 $\sigma_1>\sigma_d$，这个比值随 $\lambda$ 严格递减（它的导数是 $(\sigma_d^2-\sigma_1^2)/(\sigma_d^2+\lambda)^2<0$），并在 $\lambda\to\infty$ 时趋于 $1$。加上 $\lambda$ 抬起谱的下限。当 $\lambda\ll\sigma_1^2$ 时它几乎不动上限，因此一旦 $\lambda\gg\sigma_d^2$，$\kappa$ 大约按 $1/\lambda$ 下降。二阶优化器的阻尼项，以及高斯过程（Gaussian process）回归（:numref:`chap_gp`）里加到核矩阵上的抖动（jitter），就是这个 $\lambda\mathbf I$ 的别名。

代价是一个不同的极小化点。在当前记号下，以 $\mathbf v_i$ 为 $\mathbf A$ 的右奇异向量（right singular vector），并以 $\mathbf w_0=\mathbf A^+\mathbf b$ 为最小范数最小二乘解，:numref:`subsec_mdl-pseudoinverse` 的滤波因子读作

$$
\mathbf w_\lambda=\sum_{i=1}^d\frac{\sigma_i^2}{\sigma_i^2+\lambda}\,(\mathbf v_i^\top\mathbf w_0)\,\mathbf v_i .
$$
:eqlabel:`eq_mdl-opt-filter-factors`

岭把 $\sigma_i$ 小的方向阻尼得最多，而这些正是未正则化求解把数据误差放大 $1/\sigma_i$ 的那些方向。:numref:`fig_mdl-opt-conditioning-ellipse` 在水平集（level set）上展示这一效应；每一幅都以它自己的极小化点为中心，因此极小化点朝原点的移动没有画出来。

![加上岭项 $\tfrac\lambda2\|\mathbf{w}\|^2$ 前后，最小二乘目标的水平集，按 $\kappa=16$ 绘制，使两幅都保持可读（贯穿例子的 $\kappa=1000$ 会画成一条线）。惩罚把 $\mathbf{A}^\top\mathbf{A}$ 的每一个特征值抬高 $\lambda$；半轴正比于 $1/\sqrt{\sigma_i^2+\lambda}$，在曲率（curvature）小的地方很长，山谷圆成一只碗。橙色：从同一起点、在每一幅各自最佳固定步长下的梯度下降迭代点；绿色箭头：主轴，按其曲率标注。](../img/mdl-opt-conditioning-ellipse.svg)
:label:`fig_mdl-opt-conditioning-ellipse`

同一个 $\kappa$ 也计数岭目标上梯度下降的步数。在最佳固定步长下，条件数 $\kappa>1$ 的二次函数上的梯度下降每一步把误差收缩 $\rho=(\kappa-1)/(\kappa+1)$（:numref:`sec_mdl-gradient-based-optimization`）。从原点出发，那里误差是 $-\mathbf w^\star$，经过 $k$ 步后它有相对误差 $\|\mathbf w_k-\mathbf w^\star\|/\|\mathbf w^\star\|\le\rho^k$，因此容差 $0<\mathrm{tol}<1$ 在

$$
k \le \left\lceil\frac{\log(1/\mathrm{tol})}{\log\frac{\kappa+1}{\kappa-1}}\right\rceil
\le \left\lceil\frac\kappa2\,\log\frac1{\mathrm{tol}}\right\rceil
\quad\textrm{steps.}
$$
:eqlabel:`eq_mdl-opt-gd-iteration-bound`

步之内达到。第二个不等式成立，因为 $\log\frac{\kappa+1}{\kappa-1}=2\,\mathrm{artanh}(1/\kappa)\ge2/\kappa$。对六位数字，它允许每单位 $\kappa$ 有 $\tfrac12\log10^6=6.9$ 步；超过二维的一次运行可以更早结束（练习 :exref:`ex_mdl-numerical-stability-conditioning-feature-scaling`）。

给定的 $\lambda$ 节省多少步，代价又是什么？我们在贯穿例子上度量二者。它的目标 $\tfrac12(w_1^2+1000w_2^2)-w_1-1000w_2$ 是最小二乘，其中 $\mathbf A^\top\mathbf A=\mathrm{diag}(1,1000)$ 且 $\mathbf A^\top\mathbf b=(1,1000)$。它的极小化点是 $(1,1)$，因此岭极小化点直接展示两个滤波因子。函数 `gd_iterations` 在最佳固定步长下跑梯度下降，并返回步数与岭极小化点：

```{.python .input #numerical-stability-conditioning-ridge}
def gd_iterations(AtA, Atb, lam, tol=1e-6):
    """GD steps at step 2/(L+mu) to reach relative error tol on ridge."""
    M = AtA + lam * np.eye(len(Atb))
    w_star = np.linalg.solve(M, Atb)
    mu, L = np.linalg.eigvalsh(M)[[0, -1]]
    eta, w, k = 2 / (L + mu), np.zeros(len(Atb)), 0
    while np.linalg.norm(w - w_star) > tol * np.linalg.norm(w_star):
        w, k = w - eta * (M @ w - Atb), k + 1
    return k, w_star

AtA, Atb = np.diag([1.0, 1000.0]), np.array([1.0, 1000.0])
print('lambda   kappa  steps  steps/kappa  ridge minimizer')
for lam in [0, 1, 10, 100, 1000]:
    kappa = (1000 + lam) / (1 + lam)
    k, w_star = gd_iterations(AtA, Atb, lam)
    print(f'{lam:6d} {kappa:7.1f} {k:6d} {k / kappa:12.2f}  {w_star.round(4)}')
```

当 $\lambda$ 从 $0$ 走到 $1000$，条件数从 $1000$ 降到 $2$，步数随之从 $6{,}908$ 降到 $13$。步数与 $\kappa$ 之比保持在 $6.9$ 附近（在小 $\kappa$ 处，近似 $2/\kappa$ 较松，向上取整到整步也要紧）。最后一列展示省下的步付出了什么。在 $\lambda=1$，慢方向 $\sigma^2=1$ 被减半到 $0.5$，而硬方向 $\sigma^2=1000$ 只移动 $0.1\%$。在 $\lambda=1000$，硬方向也被减半。对 $\lambda$ 的一次扫描同时展示 $\kappa$ 与步数：

```{.python .input #mdl-numerical-stability-conditioning-ridge-regularization-and-conditioning-1}
lams = np.logspace(-2, 3, 11)
kappas = (1000 + lams) / (1 + lams)
steps = [gd_iterations(AtA, Atb, lam)[0] for lam in lams]
d2l.plot(lams, [kappas, steps], 'lambda', None,
         legend=['kappa', 'GD steps to 1e-6'], xscale='log', yscale='log')
```

在对数–对数坐标上，两条曲线平行，相隔因子 $6.9$，并且当 $\lambda$ 稳稳落在特征值 $1$ 与 $1000$ 之间时，斜率接近 $-1$。因此岭同样地改善线性求解与梯度下降的条件性，并为二者付出把解缩小的代价。:numref:`subsec_mdl-weight-decay-duality` 表明惩罚 $\tfrac\lambda2\|\mathbf w\|^2$ 对应于对 $\|\mathbf w\|$ 的一个约束，因此为统计理由选取的 $\lambda$ 也设定计算的条件性。

这些工具没有一个覆盖在迭代的许多步上增长的误差，例如穿过一百层的梯度；:numref:`sec_numerical_stability` 接手这一点。

## 小结

一种浮点格式用大约 $p$ 位相对精度和一个有限的指数范围来存储数。每一次舍入引入至多 $u=2^{-p-1}$ 的相对误差，而上溢、下溢以及丢失的小更新是相对模型显示不出的绝对效应。Softmax 与交叉熵失败，是因为它们经过格式装不下的值，而单遍方差失败，是因为它把几乎相等的大数相减；它们的答案没有一个是极端的。最大值平移、由 logit 计算的交叉熵，以及 Welford 递推避开了那条弯路。相对条件数 $\kappa_f=|xf'/f|$ 把坏算法与难问题分开：当它很小而算得的答案很差时，算法该受责备。对线性方程组，$\kappa(\mathbf A)$ 把前向误差界为 $\kappa$ 乘以后向误差，后者由残差认证，因此大约丢掉 $\log_{10}\kappa$ 位，而经由正规方程则丢掉两倍。岭给每一个平方奇异值加上 $\lambda$，这既降低求解的 $\kappa$，也降低梯度下降的 $\kappa$，代价是按滤波因子 $\sigma_i^2/(\sigma_i^2+\lambda)$ 把解缩小。

## 练习

1. **损失缩放窗口。** 损失缩放（loss scaling）把损失乘以因子 $S$，从而把每一个梯度乘以 $S$，并在梯度被转换成 fp32 之后再除以 $S$。在 fp16 里，最小正规数是 $2^{-14} \approx 6.1 \times 10^{-5}$，最小次正规数是 $2^{-24} \approx 6.0 \times 10^{-8}$（低于 $2^{-25}$ 的值舍入到零），最大有限数是 $65504$。假设一个网络的精确非零梯度分量的大小在 $10^{-9}$ 与 $10^{-1}$ 之间，并且反向传播在 fp16 里计算缩放后的梯度。
    1. 找出所有使每一个缩放后的梯度都是正规 fp16 数的 $2$ 的幂 $S$。
    1. 一个更深网络的梯度大小在 $10^{-12}$ 与 $10^{-1}$ 之间。证明没有任何缩放能让它们全部保持正规。取避开上溢的最大 $2$ 的幂 $S$。大小为 $10^{-12}$ 的缩放后梯度保住多少有效位，它的相对舍入误差是多少？
    1. 动态损失缩放（:numref:`subsec_loss_scaling`）选取避开上溢的最大缩放，从而牺牲最小的那些梯度。为什么那是更好的一端去牺牲？
    1. 当梯度在 bf16 里计算时，前两小问的答案如何改变？
   :exlabel:`ex_mdl-numerical-stability-conditioning-loss-scale-window`

1. [code] **责备问题还是算法。** 下面每一个表达式都在 fp32 里求值。对每一个，计算所述区域里*函数*的相对条件数 :eqref:`eq_mdl-opt-kappa-f`，以及*按原样写出的公式*的相消因子 :eqref:`eq_mdl-opt-cancellation-factor`。判定该责备问题还是算法，并改写公式，使它的误差与问题的误差相符。把两种形式都对照 fp64 核对。
    1. $ax^2 + bx + c = 0$ 中绝对值较小的根，作为 $c$ 的函数，其中 $b > 0$ 且 $b^2 \gg 4|ac|$，例如 $a = c = 1$ 与 $b = 10^4$。（提示：乘以共轭。）
    1. 函数 $\log(1 - e^{-x})$，对 $x > 0$，它从 $\log q = -x$ 计算 $\log(1 - q)$，取 $x \in \{10^{-6}, 10^{-3}, 1, 20\}$。找出一个对小 $x$ 准确的表述和一个对大 $x$ 准确的表述，并选择一个切换点。
    1. logit $t$ 与标签 $1$ 的二元交叉熵（binary cross-entropy） $\log(1+e^{-t})$，取 $t\in\{-800,-50,0,50\}$。在这些值的哪一个上，按原样写出的公式上溢，在哪一个上它返回 $0$？证明 $\max(-t,0)+\mathrm{log1p}(e^{-|t|})$ 等于它，从不上溢，并且不丢位数。它是对数和指数夹逼的哪一部分？
    1. 在 $x=10^8$ 处的 $\sqrt{x+1}-\sqrt x$。
   :exlabel:`ex_mdl-numerical-stability-conditioning-blame`

    *第 2 部分改编自 Martin Mächler 的 [Accurately Computing log(1 − exp(−|a|))](https://cran.r-project.org/web/packages/Rmpfr/vignettes/log1mexp-note.pdf)，第 2 节。*

1. [code] **浮点里的正规方程。** 正规方程把条件数平方 :eqref:`eq_mdl-opt-kappa-squared`。
    1. 对 $\tau > 0$，:citet:`Lauchli.1961` 的 $(m + 1) \times m$ 矩阵 $\mathbf{A}$ 第一行全为 $1$，下面是 $\tau\mathbf{I}$。计算 $\mathbf{A}^\top\mathbf{A}$、$\mathbf{A}$ 的奇异值，以及 $\kappa(\mathbf{A})$。证明对 $\tau = 10^{-8}$，矩阵 $\mathbf{A}^\top\mathbf{A}$ 在 fp64 里舍入成一个奇异矩阵（singular matrix）。当 $\mathbf b$ 落在 $\mathbf A$ 的值域里时，:numref:`subsec_mdl-conditioning-revisited` 的经验法则对用这个 $\mathbf{A}$ 做基于 QR 的最小二乘求解，预测多少正确位数？残差很大时，预测有何变化？
    1. 修改 `#numerical-stability-conditioning-normal-equations` 单元格，对 $k = 2, \ldots, 10$ 扫描 $\kappa(\mathbf{A}) = 10^k$。把正规方程与 `lstsq` 的正确位数对 $k$ 作图，并加上两条经验法则直线 $16-2k$ 与 $16-k$。法则在哪个 $k$ 预测正规方程保不住任何正确位数，你在那里观察到什么？

1. [code] **作为预条件的特征缩放。** 用不同单位测量的特征，使设计矩阵（design matrix）各列的范数相差很大。设 $\mathbf{X}$ 是一个 $200 \times 5$ 矩阵，分量为标准正态，设 $\mathbf{A} = \mathbf{X}\,\mathrm{diag}(1, 3, 10, 30, 100)$，并设对一个随机的 $\mathbf{w}^\star$ 有 $\mathbf{b} = \mathbf{A}\mathbf{w}^\star$。
    1. 把 `#numerical-stability-conditioning-ridge` 单元格的 `gd_iterations`（它接受 $\mathbf A^\top\mathbf A$ 与 $\mathbf A^\top\mathbf b$）在 $\lambda = 0$ 处用到这个设计上。计算 $\kappa(\mathbf{A}^\top\mathbf{A})$，并把步数与界 :eqref:`eq_mdl-opt-gd-iteration-bound` 相比较。通过起点误差沿 $\mathbf A^\top\mathbf A$ 两个极端特征向量的分量，解释这一不足。
    1. 把 $\mathbf{A}$ 的每一列除以它的范数，并重复测量。重新缩放后问题的极小化点如何映回 $\mathbf{w}^\star$？
    1. :numref:`sec_mdl-curvature-methods` 的练习 :exref:`ex_mdl-gradient-based-optimization-newton-show-that-any` 第 2 部分，把新坐标 $\mathbf{u}$ 里、满足 $\mathbf{w} = \mathbf T\mathbf{u}$ 的梯度下降，写成原问题上由正定矩阵 $\mathbf P$ 预条件的梯度下降，更新为 $\mathbf{w} \leftarrow \mathbf{w} - \eta\,\mathbf{P}^{-1}\nabla f(\mathbf{w})$。哪一个 $\mathbf T$ 与哪一个 $\mathbf P$ 对应列缩放？$\mathbf P$ 与 $\mathbf{A}^\top\mathbf{A}$ 的对角线有何关系？
   :exlabel:`ex_mdl-numerical-stability-conditioning-feature-scaling`

1. [code] **随机舍入。** ● 随机舍入 :cite:`Gupta.Agrawal.Gopalakrishnan.ea.2015` 把落在相邻可表示值 $x_- < x_+$ 之间的实数 $x$，以概率 $q = (x - x_-)/(x_+ - x_-)$ 舍入到 $x_+$，否则舍入到 $x_-$。
    1. 证明舍入后的值有期望 $x$ 与方差 $q(1 - q)\Delta^2 \le \Delta^2/4$，其中 $\Delta = x_+ - x_-$。
    1. 一个 bf16 权重从 $w = 1$ 出发，接收 $K = 1000$ 次 $-10^{-4}$ 的更新，每一次之后做随机舍入。权重保持在 $[0.5, 1]$ 里，那里 bf16 间距是 $\Delta = 2^{-8}$。证明不同步的舍入误差不相关，并预测最终权重的均值与标准差。向最近舍入会产生哪个最终权重？
    1. 对一个正的 fp32 数，把它的位模式加上一个从 $\{0, \ldots, 2^{16} - 1\}$ 均匀随机抽取的整数，再清掉低 $16$ 位，就把它随机舍入到 bf16。解释为什么。在 :numref:`subsec_mdl-floating-point` 的 `to_bf16` 函数旁边实现这一舍入，并用 1000 次独立运行核对前一小问的预测。与接收同样更新的一份 fp32 主副本相比较。
   :exlabel:`ex_mdl-numerical-stability-conditioning-stochastic-rounding`

1. **精确减法。** ● 减法可以是精确的，却仍返回一个不准确的差。
    1. 证明界 :eqref:`eq_mdl-opt-cancellation-factor` 对适当的、满足 $|\delta_a|,|\delta_b|\le u$ 的 $\delta_a$ 与 $\delta_b$ 可以达到。
    1. 证明 Sterbenz 引理 :cite:`Sterbenz.1974`：若 $a$ 与 $b$ 是格式 :eqref:`eq_mdl-opt-float-format` 里的浮点数，且 $b/2 \le a \le 2b$，则 $a - b$ 是一个浮点数，因此算得的差是精确的。假定格式包含次正规数。
    1. 在 `#numerical-stability-conditioning-log1p` 单元格里，fp32 差 $a - b$ 以大约 20% 错过真实值 $3.0 \times 10^{-7}$。用 Sterbenz 引理与打印出的末位单位数验证减法是精确的，计算存储的 $a$ 与 $b$ 的相对误差，并核对第一小问的界覆盖该误差。
   :exlabel:`ex_mdl-numerical-stability-conditioning-exact-subtraction`

1. [code] **合并运行矩。** ● 数据并行（data parallelism）训练在分片（shard）上计算统计量再把它们合起来。设分片 $A$ 持有 $k_A$ 个值，均值为 $m_A$，中心化平方和为 $M_A$，并设分片 $B$ 持有 $k_B$ 个值，带有 $m_B$ 与 $M_B$。
    1. 用 $k_A$、$m_A$、$M_A$、$k_B$、$m_B$ 与 $M_B$，导出两个分片之并的均值 $m$ 与中心化平方和 $M$ 的精确公式。
    1. 证明 $k_B = 1$ 的情形就是 Welford 递推 :eqref:`eq_mdl-opt-welford`。
    1. 把 `#numerical-stability-conditioning-welford` 单元格的 $10^5$ 个样本，对 $j \in \{1, 4, 8\}$ 拆成 $2^j$ 个大小几乎相等的分片（`np.array_split`）。用 Welford 递推计算每个分片的统计量，在一棵二叉树里成对合并它们，并把方差与两遍参考相比较。再一次合并这些分片：把它们的和 $\sum_i x_i$ 与 $\sum_i x_i^2$ 相加，并应用单遍公式。解释差别。
   :exlabel:`ex_mdl-numerical-stability-conditioning-pairwise-merge`

1. [code] **求和误差的增长。** ● 设 $S_n = \sum_{i=1}^n x_i$，并设 $\hat S_n$ 是它的计算值。按顺序求和有最坏情形界 $|\hat S_n - S_n| \le (n - 1)\,u \sum_i |x_i| + O(u^2)$。
    1. 对 $n = 2^k$，递归成对求和把各项分成两半，递归地对每一半求和，再把两个结果相加。证明它满足 $|\hat S_n - S_n| \le u \log_2(n) \sum_i |x_i| + O(u^2)$。
    1. 对 $n \in \{2^4, 2^8, 2^{12}, 2^{16}, 2^{20}\}$ 个存储为 fp32、在 $[0, 1)$ 上均匀随机的数，对照一个 float64 参考，测量按顺序求和（`np.cumsum(x)[-1]`）、`np.sum`（一种分块成对求和）以及 Kahan 补偿求和 :cite:`Kahan.1965` 的相对误差。Kahan 方法保持一个校正 $c$：在每一次加法 $t = s + y$ 之后，它令 $c = (t - s) - y$，并从下一项减去 $c$。把三种误差对 $n$ 作图，并加上两条界。
    1. 按顺序求和测得的误差随 $n$ 如何增长，与它的最坏情形界相比如何，为什么？为什么正文里 $10^7$ 份 $0.1$ 的和如此接近最坏情形？
    1. 在大 $n$ 处，什么限制了两种准确方法的误差？
   :exlabel:`ex_mdl-numerical-stability-conditioning-summation-error-growth`

    *改编自 Steven G. Johnson 的 [MIT 18.335 Introduction to Numerical Methods, Problem Set 1](https://ocw.mit.edu/courses/18-335j-introduction-to-numerical-methods-spring-2019/6e6730885b20bd046cbde805d15a4835_MIT18_335JS19_pset1.pdf)，问题 4。*

1. [code] **混合精度迭代精化。** ●● 混合精度训练把大部分算术放在低精度里做，并把累积小校正的那些量保持在高精度里。迭代精化（iterative refinement） :cite:`Moler.1967,Carson.Higham.2018` 把同样的分裂用到 $\mathbf{A}\mathbf{x} = \mathbf{b}$： $O(n^3)$ 的分解在低精度里跑，只有 $O(n^2)$ 的残差工作在高精度里跑。从一个 fp32 解 $\mathbf{x}_0$ 出发，它重复
   $$
   \mathbf{r}_k = \mathbf{b} - \mathbf{A}\mathbf{x}_k, \qquad
   (\mathbf{A} + \Delta\mathbf{A}_k)\,\mathbf{d}_k = \mathbf{r}_k, \qquad
   \mathbf{x}_{k+1} = \mathbf{x}_k + \mathbf{d}_k,
   $$
   其中残差与更新在 fp64 里计算，校正 $\mathbf{d}_k$ 来自一次 fp32 求解。
    1. 把 fp32 求解建模为后向稳定的，$\|\Delta\mathbf{A}_k\| \le c\,u_{32}\,\|\mathbf{A}\|$，其中 $u_{32} = 2^{-24}$，$c$ 是一个适中的常数，并忽略 fp64 的舍入误差。证明误差 $\mathbf{e}_k = \mathbf{x}_k - \mathbf{x}$ 满足 $\mathbf{e}_{k+1} = (\mathbf{A} + \Delta\mathbf{A}_k)^{-1}
       \Delta\mathbf{A}_k\,\mathbf{e}_k$。用 $c\,\kappa(\mathbf{A})\,u_{32}$ 导出一个收缩因子，并说明它何时低于 $1$。
    1. 对 `#numerical-stability-conditioning-hilbert` 单元格的希尔伯特矩阵实现该迭代，取 $n = 3, \ldots, 10$，用 `np.linalg.solve` 作用在 $\mathbf{H}$ 与 $\mathbf{r}_k$ 的 fp32 拷贝上求校正。记录十次迭代上的前向误差，并把它的最终值与一次 fp64 求解的最终值相比较。对哪些 $n$，精化达到 fp64 求解的准确率？对哪些 $n$，它仍然收敛，但慢到在十次迭代内达不到那个准确率？对哪些 $n$，误差增长？
    1. 对每一个 $n$ 估计测得的每次迭代收缩，并把它与 $\kappa(\mathbf{H})\,u_{32}$ 以及 $\mathbf{I} - \hat{\mathbf{H}}^{-1}\mathbf{H}$ 的谱半径（spectral radius）相比较，其中 $\hat{\mathbf{H}}$ 是 $\mathbf{H}$ 的 fp32 拷贝，逆在 fp64 里施加。在这个实验里，哪一种扰动主导 $\Delta\mathbf{A}_k$，第一小问的界有多悲观？

[讨论](https://d2l.discourse.group/t/36832)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §35.8]{.kicker}

数值稳定性与条件性（Numerical Stability and Conditioning）<br>**IEEE 浮点 · 最大值平移的 softmax · 灾难性相消 · Welford 方差 · 矩阵条件性与岭**
:::
:::

::: {.slide title="数值失败的两副面孔：NaN 对无声漂移（Two Faces of Numerical Failure: NaN vs. Silent Drift）"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **容易问题上的不稳定算法：** 在 $\mathbf{z} = (1000, 1001, 1002)$ 上的朴素 softmax 使 $e^{1000} = \infty \implies \text{NaN}$ 上溢，被最大值平移改写 $\mathbf{z} - \max(\mathbf{z})$ 完全治好。
- **病态问题上的稳定求解器：** 在一个 $12 \times 12$ 希尔伯特方程组（$\kappa \approx 1.7 \times 10^{16}$）上，`np.linalg.solve` 的后向误差 $\omega \approx 10^{-16}$，却返回偏了 $30\%$ 的答案——需要问题正则化。
:::

::: {.col .fig .big}
@fig:ch35-opt-nan-vs-silent-drift
:::
:::
:::

::: {.slide title="二进制浮点网格与相对间距（Binary Floating-Point Grid and Relative Spacing）"}
[浮点算术]{.kicker}

::: {.cols .vc}
::: {.col}
一个正规浮点数是以 $2$ 为底的科学记数法，二进制小数点后有 $p$ 个尾数（mantissa，significand）位，以及一个整数指数 $e$：

$$x = (-1)^s \cdot (1.b_1 b_2 \ldots b_p)_2 \cdot 2^e$$

- **恒定的相对间距：** 每一个八度 $[2^e, 2^{e+1})$ 容纳 $2^p$ 个等距网格点，相隔 $2^{e-p}$。
- **机器精度与单位舍入：** $1$ 上方的间距是 $\varepsilon_{\mathrm{mach}} = 2^{-p}$。把任何实数 $x$ 舍入到最近的网格点，至多把它移动半个间距，因此 $\mathrm{fl}(x) = x(1 + \delta)$，相对误差被单位舍入 $u$ 所界：
  $$|\delta| \le u = \tfrac12\varepsilon_{\mathrm{mach}} = 2^{-p-1}$$
:::

::: {.col .fig}
@fig:mdl-opt-fp-number-line
:::
:::
:::

::: {.slide title="深度学习格式：动态范围对精度（Deep Learning Formats: Dynamic Range vs. Precision）"}
[浮点算术]{.kicker}

现代深度学习在五种比 `fp64`（$p = 52$，$u \approx 1.1 \times 10^{-16}$）更窄的格式上，用尾数精度（$p$）换取指数动态范围：

@!numerical-stability-conditioning-finfo

- **`fp16` 对 `bfloat16`：** `fp16` 保留 $p = 10$ 个尾数位（$\sim 3$ 位十进制数字），但只有 $5$ 个指数位，在 $65{,}504$ 处上溢。`bfloat16` 保留 `fp32` 的全部 $8$ 个指数位（达到 $3.4 \times 10^{38}$），同时把尾数截到 $p = 7$ 位（$\varepsilon_{\mathrm{mach}} = 2^{-7} \approx 7.8 \times 10^{-3}$，$u = 2^{-8} \approx 3.9 \times 10^{-3}$）。
:::

::: {.slide title="向最近舍入、平局向偶数与上溢天花板（Round-to-Nearest Ties-to-Even and Overflow Ceilings）"}
[浮点算术]{.kicker}

因为 `bfloat16` 不过是一个 `fp32` 字的高 $16$ 位，把 `fp32` 转换成 `bfloat16` 会舍掉低 $16$ 位，并把精确中点平局（`0x8000`）打破到保留最低位为偶数（$0$）的那个邻居：

@!mdl-numerical-stability-conditioning-formats-1

@!numerical-stability-conditioning-spacing
:::

::: {.slide title="小梯度更新何时完全消失（When Small Gradient Updates Vanish Completely）"}
[浮点算术]{.kicker}

乘法与除法服从相对模型 $\mathrm{fl}(x \odot y) = (x \odot y)(1 + \delta)$，而把小更新 $\Delta = -\eta g$ 加到权重 $w \in (2^e, 2^{e+1})$ 上，每当 $|\eta g|$ 小于 $w$ 周围网格间距 $2^{e-p}$ 的一半，就会撞上一个尖锐的绝对截止：

$$\mathrm{fl}(w - \eta g) = w \qquad \text{whenever } |\eta g| < 2^{e-p-1} = u\,2^e \quad (\text{or } u/2 = 2^{-p-2} \text{ when decreasing from } w = 1)$$

@!mdl-numerical-stability-conditioning-overflow-underflow-and-small-updates

::: {.d2l-note .warn}
在 `bfloat16`（$p = 7$）里，$w = 1$ 处的权重忽略任何小于 $2^{-9} \approx 0.00195$ 的减少，在 $\eta g = 10^{-3}$ 上完全冻结。因此混合精度训练把更新累加进一份 **`fp32` 权重主副本**（或使用无偏的**随机舍入**）。
:::
:::

::: {.slide title="移位不变性与最大值平移的 softmax（Shift Invariance and the Max-Shifted Softmax）"}
[稳定的 softmax]{.kicker}

直接求 $\mathrm{softmax}(\mathbf{z})_i = \frac{e^{z_i}}{\sum_{j=1}^n e^{z_j}}$，每当任何一个 logit 超过 $\log(\text{max float})$（`fp16` 里 $11.09$，`fp32` 里 $88.72$，`fp64` 里 $709.78$）就会上溢。把分子和分母乘以 $e^{-c}$，对任何 $c \in \mathbb{R}$ 都不改变 softmax：

$$\mathrm{softmax}(\mathbf{z}) = \mathrm{softmax}(\mathbf{z} - c\mathbf{1}), \qquad \mathrm{lse}(\mathbf{z}) = \log\sum_{j=1}^n e^{z_j} = c + \log\sum_{j=1}^n e^{z_j - c}$$

@!numerical-stability-conditioning-stable-softmax

- **为什么 $c = \max_j z_j$ 最优：** 每一个平移后的指数满足 $z_j - c \le 0$（使上溢不可能），而最大的一项是 $e^0 = 1$，使分母之和保持在 $[1, n]$（使分母下溢到 $0$ 不可能）。
:::

::: {.slide title="作为软最大值夹逼的对数和指数（Log-Sum-Exp as a Soft Maximum Sandwich）"}
[稳定的 softmax]{.kicker}

::: {.cols .vc}
::: {.col}
在 $\mathrm{lse}(\mathbf{z}) = c + \log\sum_{j=1}^n e^{z_j - c}$ 里令 $c = \max_j z_j$，证明 $\mathrm{lse}(\mathbf{z})$ 是硬最大值的一条光滑上包络：

$$\max_{1 \le j \le n} z_j \;\le\; \mathrm{lse}(\mathbf{z}) \;\le\; \max_{1 \le j \le n} z_j + \log n$$

- **证明：** 因为每一个 $e^{z_j - c} \in (0, 1]$，且取到最大值的那一项等于 $1$，和落在 $[1, n]$ 里，它的对数落在 $[0, \log n]$ 里。
- **梯度与交叉熵：** $\nabla\mathrm{lse}(\mathbf{z}) = \mathrm{softmax}(\mathbf{z})$，并且对 $n = 2$、$\mathbf{z} = (0, t)$，$\mathrm{lse}(0, t) = \log(1 + e^t)$ 是**软加函数**（softplus）激活（与 $\mathrm{ReLU}(t) = \max(0, t)$ 的差距在 $\log 2 \approx 0.693$ 以内）。
:::

::: {.col .fig}
![](../img/mdl-opt-softplus-max.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="给对数 softmax 加括号以避免舍入损失（Parenthesizing Log-Softmax to Avoid Rounding Loss）"}
[稳定的 softmax]{.kicker}

要在不下溢小概率的情况下计算对数概率 $\log\mathrm{softmax}(\mathbf{z})_i$，比较两个代数上相同的公式，其中 $c = \max_j z_j$ 且 $s = \log\sum_{j=1}^n e^{z_j - c} \in [0, \log n]$：

$$\text{Stable:}\quad (z_i - c) - s \qquad \text{vs.} \qquad \text{Naive subtraction:}\quad z_i - \underbrace{(c + s)}_{\mathrm{lse}(\mathbf{z})}$$

@!numerical-stability-conditioning-logsumexp

- **$z_i - \mathrm{lse}(\mathbf{z})$ 在何处丢了精度？** 在 $c = 1002$ 附近，`fp32` 网格点相距 $2^{-14} \approx 6.1 \times 10^{-5}$。形成 $c + s = 1002.4076$ 会把 $s$ 舍入到 $1002$ 的粗网格上，在减去 $z_i$ 之前丢掉 $1.32 \times 10^{-5}$。
:::

::: {.slide title="由 logit 计算交叉熵对概率下溢（Cross-Entropy from Logits vs. Probability Underflow）" only="pytorch"}
[稳定的 softmax]{.kicker}

真实类别 $y$ 的交叉熵损失是 $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$。在 $\mathbf{z} = (0, t)$、真实标签 $y = 0$ 上，精确损失是 $\log(1 + e^t) \approx t$。若我们先计算 `softmax` 概率，$p_0 \approx e^{-t}$ 在 $t = 87.3$ 以上下溢到次正规数，并在 $t = 104$ 下溢到 $0$：

@!numerical-stability-conditioning-cross-entropy

::: {.d2l-note .warn}
在 $t = 103$，PyTorch 把 $e^{-103} \approx 1.32 \times 2^{-149}$ 舍入到最小的 `fp32` 次正规数 $2^{-149}$（只保住 $1$ 位），返回 $149\log 2 = 103.2789$。在 $t = 104$，$p_0 = 0$ 且 $-\log p_0 = \infty$，而作用在 logit 上的 `F.cross_entropy` 是精确的。
:::
:::

::: {.slide title="由 logit 计算交叉熵对概率下溢（Cross-Entropy from Logits vs. Probability Underflow）" only="mxnet"}
[稳定的 softmax]{.kicker}

真实类别 $y$ 的交叉熵损失是 $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$。在 $\mathbf{z} = (0, t)$、真实标签 $y = 0$ 上，精确损失是 $\log(1 + e^t) \approx t$。若我们先计算 `softmax` 概率，$p_0 \approx e^{-t}$ 在 $t > 87.3$ 下溢到 `fp32` 正规下限以下：

@!numerical-stability-conditioning-cross-entropy

::: {.d2l-note .warn}
因为 MXNet 把次正规指数直接冲刷到 $0$，中间概率 $p_0$ 消失，$-\log p_0$ 在 $t = 103$ 就已经爆炸到 `inf`，而 `-npx.log_softmax(logits)` 保持精确。
:::
:::

::: {.slide title="由 logit 计算交叉熵对概率下溢（Cross-Entropy from Logits vs. Probability Underflow）" only="tensorflow"}
[稳定的 softmax]{.kicker}

真实类别 $y$ 的交叉熵损失是 $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$。在 $\mathbf{z} = (0, t)$、真实标签 $y = 0$ 上，精确损失是 $\log(1 + e^t) \approx t$。比较直接的 logit 交叉熵与概率交叉熵：

@!numerical-stability-conditioning-cross-entropy

::: {.d2l-note .warn}
TensorFlow 把次正规概率冲刷到 $0$（$t = 103$ 时为 `inf`）。更糟的是，`from_logits=False` 的 Keras 把概率裁剪到 $10^{-7}$，对所有 $t > 16$ 把损失冻结在 $-\log 10^{-7} = 16.1181$，并且**梯度为零**。
:::
:::

::: {.slide title="由 logit 计算交叉熵对概率下溢（Cross-Entropy from Logits vs. Probability Underflow）" only="jax"}
[稳定的 softmax]{.kicker}

真实类别 $y$ 的交叉熵损失是 $-\log\mathrm{softmax}(\mathbf{z})_y = \mathrm{lse}(\mathbf{z}) - z_y$。在 $\mathbf{z} = (0, t)$、真实标签 $y = 0$ 上，精确损失是 $\log(1 + e^t) \approx t$。若我们先计算 `softmax` 概率，$p_0 \approx e^{-t}$ 在 $t > 87.3$ 下溢到 `fp32` 正规范围以下：

@!numerical-stability-conditioning-cross-entropy

::: {.d2l-note .warn}
因为 XLA 把次正规浮点值冲刷到零，`jax.nn.softmax` 返回 $p_0 = 0$，并且 $-\log p_0 = \infty$ 在 $t = 103$ 就已经出现，而作用在原始 logit 上的 `optax.softmax_cross_entropy_with_integer_labels` 是精确的。
:::
:::

::: {.slide title="数学函数的相对条件数（Relative Condition Number of a Mathematical Function）"}
[灾难性相消]{.kicker}

为了把坏算法与本身就敏感的数学问题区分开，**相对条件数** $\kappa_f(x)$ 度量一个小的相对输入扰动 $\delta$ 在相对输出 $\frac{f(x(1+\delta)) - f(x)}{f(x)} \approx \frac{x f'(x)}{f(x)}\delta$ 里被放大的因子：

$$\kappa_f(x) = \left|\frac{x\,f'(x)}{f(x)}\right|, \qquad \text{and for subtraction } f(a, b) = a - b:\quad \kappa_{-}(a, b) = \frac{|a| + |b|}{|a - b|}$$

| 数学问题 $f$ | 相对条件数 $\kappa_f$ | 敏感区域 |
| :--- | :--- | :--- |
| **减法** $a - b$ | $(|a| + |b|) / |a - b|$ | 当 $a \approx b$ 时病态（**灾难性相消**） |
| **平移对数** $\log(1 + x)$ | $\left|\frac{x}{(1+x)\log(1+x)}\right|$ | 在 $x = 0$ 附近良态（当 $x \to 0$ 时 $\kappa_f \to 1$） |
| **指数** $e^x$ | $|x|$ | 对很大的 $|x|$ 病态（$x$ 的绝对误差 $\to$ 相对误差） |
| **样本方差**（均值 $m$，标准差 $s$） | $\le 2(1 + |m|/s)$ | 当 $s \ll |m|$ 时丢掉 $\approx \log_{10}(|m|/s)$ 位 |
:::

::: {.slide title="把不稳定算法与难问题分开（Separating an Unstable Algorithm from a Hard Problem）"}
[灾难性相消]{.kicker}

::: {.cols .vc}
::: {.col}
- **良态问题：** $f(x) = \log(1 + x)$ 在 $x = 0$ 附近有 $\kappa_f(x) = \left|\frac{x}{(1+x)\log(1+x)}\right| \to 1$。
- **不稳定的中间弯路：** 在 `fp32` 里于 $x = 10^{-8}$ 求 `log(1.0 + x)`，会把 $y = \mathrm{fl}(1 + 10^{-8}) = 1.0$ 舍入，而 $y = 1$ 附近的 $\log(y)$ 有 $\kappa_{\log}(y) = 1/|\log y| = 10^8$，把 $10^{-8}$ 的舍入误差放大到 $100\%$ 误差。
- **直接级数（`log1p`）：** 直接求 $x - x^2/2 + \cdots$，达到完整的机器精度。
:::

::: {.col .fig .big}
@fig:ch35-opt-log1p-detour
:::
:::
:::

::: {.slide title="Sterbenz 引理与存储输入里的相消（Sterbenz's Lemma and Cancellation in Stored Inputs）"}
[灾难性相消]{.kicker}

把两个几乎相等的 `fp32` 数 $a = 1.0002344$ 与 $b = 1.0002341$（真实差 $3.0 \times 10^{-7}$）相减，返回 $2.384 \times 10^{-7}$——误差 $20\%$：

@!numerical-stability-conditioning-log1p

- **Sterbenz 引理（1974）：** 每当两个浮点数满足 $b/2 \le a \le 2b$，它们的差 $a - b$ *可以精确表示*，舍入误差为零。
- **结果为何仍偏了 $20\%$：** 减法运算本身犯了零误差；它只是抵消了共有的前导位，并暴露了 $a$ 与 $b$ 最初被存到 $2^{-23} \approx 1.19 \times 10^{-7}$ 网格上时已经犯下的舍入误差。
:::

::: {.slide title="有限差分里的截断对相消（Truncation vs. Cancellation in Finite Differences）" layout="tall-output"}
[灾难性相消]{.kicker}

在经由前向差分 $\frac{f(x + h) - f(x)}{h}$ 的数值梯度检验里，我们无法用代数消去几乎相等的数的减法：

$$\text{Total Error}(h) \;\approx\; \underbrace{\frac{h}{2}\,|f''(x)|}_{\text{Taylor truncation error}} \;+\; \underbrace{\frac{2u\,|f(x)|}{h}}_{\text{cancellation of rounding noise}}$$

::: {.cols .vc}
::: {.col}
@!mdl-numerical-stability-conditioning-subtraction-of-nearly-equal-numbers-1
:::

::: {.col}
- **最优步长 $h^\star = 2\sqrt{\frac{u|f(x)|}{|f''(x)|}}$：** 极小化这个和得到最小误差 $\approx 2\sqrt{u|f(x)f''(x)|} \propto \sqrt{u}$，只保住格式**一半的位数**（`fp64` 里在 $h^\star \approx 10^{-8}$ 大约 $8$ 位，对 `fp32` 里在 $h^\star \approx 5 \times 10^{-4}$ 大约 $3.5$ 位）。
:::
:::
:::

::: {.slide title="朴素单遍方差为何把条件性平方（Why Naive One-Pass Variance Squares Conditioning）"}
[灾难性相消]{.kicker}

归一化层与数据流水线不停地计算样本方差 $s^2 = \frac{1}{N}\sum_{i=1}^N (x_i - m)^2$。当散布 $s$ 相对均值 $|m|$ 很小时，把问题固有的敏感性与教科书的单遍公式相比较：

$$\text{Two-Pass:}\quad \frac{1}{N}\sum_{i=1}^N (x_i - m)^2 \qquad \text{vs.} \qquad \text{Naive One-Pass:}\quad \frac{1}{N}\sum_{i=1}^N x_i^2 - m^2$$

- **方差问题的条件数：** 把每一个输入扰动 $x_i \mapsto x_i(1 + \delta_i)$，其中 $|\delta_i| \le u$，会把方差改变 $\frac{2}{N}\sum_i (x_i - m)x_i\delta_i$，给出相对条件数 $\kappa_{\mathrm{var}} \le 2(1 + |m|/s) \approx 2|m|/s$。对 `fp64`（$u \approx 1.1 \times 10^{-16}$）里的 $m = 10^9, s = 1$，问题允许 $\approx 7$ 位准确数字（$\kappa_{\mathrm{var}} u \approx 2 \times 10^{-7}$）。
- **$\frac{1}{N}\sum x_i^2 - m^2$ 里的灾难性相消：** 两项的大小都 $\approx m^2 = 10^{18}$，而它们的差是 $s^2 = 1$，因此减法条件数是 $\frac{2m^2}{s^2} = 2 \times 10^{18} > 1/u$，**把条件数平方**，并毁掉每一位数字。
:::

::: {.slide title="Welford 的稳定单遍方差递推（Welford's Stable One-Pass Variance Recursion）"}
[灾难性相消]{.kicker}

::: {.cols .vc}
::: {.col}
**Welford 算法（1962）** 在单次流式遍历里更新运行均值 $m_k$ 与中心化平方和 $M_k = \sum_{i=1}^k(x_i - m_k)^2$：

$$d_k = x_k - m_{k-1}, \quad m_k = m_{k-1} + \frac{d_k}{k}, \quad M_k = M_{k-1} + d_k(x_k - m_k)$$

- **零相消：** 每一个增量 $d_k(x_k - m_k)$ 是尺度为 $s^2 = O(1)$ 的中心化偏差，而不是 $m^2 = 10^{18}$，达到最优误差 $O(u|m|/s)$。
:::

::: {.col .fig}
@fig:ch35-opt-welford-vs-naive
:::
:::
:::

::: {.slide title="均值 $10^9$ 处的朴素方差对 Welford（Naive Variance vs. Welford at Mean 10⁹）"}
[灾难性相消]{.kicker}

在从 $\mathcal{N}(10^9, 1)$ 抽取的 $N = 10^5$ 个 `fp64` 样本上，比较朴素单遍 $\mathbb{E}[x^2] - (\mathbb{E}[x])^2$、Welford 的单遍递推，以及两遍参考：

@!numerical-stability-conditioning-welford

- 因为 $10^{18} \in [2^{59}, 2^{60})$，相邻 `fp64` 数相距 $2^{59-52} = 128$——因此朴素公式只能返回 $128$ 的整数倍（常常是 $0$ 或负数），而 Welford 与两遍参考相符到 $7+$ 位。
:::

::: {.slide title="求和顺序：从左到右对成对树（Summation Order: Left-to-Right vs. Pairwise Trees）"}
[求和稳定性]{.kicker}

在浮点里，加法不满足结合律：对 $n$ 个数求和时，累加树决定每一项穿过多少次舍入：

$$\text{Left-to-Right Error} \le (n - 1)\,u\sum_{i=1}^n |x_i| \qquad \text{vs.} \qquad \text{Pairwise Tree Error} \le (\log_2 n)\,u\sum_{i=1}^n |x_i|$$

@!mdl-numerical-stability-conditioning-summation-order

- **从左到右为何在 $10^7$ 份 $0.1$ 上漂移 $+8.8\%$：** 一旦运行中的 `fp32` 和越过 $2^{19} = 524{,}288$，网格间距是 $1/16 = 0.0625$，因此每一次 $+0.1$ 都向上舍入到两个网格步（$+0.125$）。成对求和保持尺度相等的部分和，把误差界削减 $O(n / \log_2 n)$。
:::

::: {.slide title="线性方程组的几何条件性（Geometric Conditioning of Linear Systems）"}
[矩阵条件性]{.kicker}

::: {.cols .vc}
::: {.col}
考虑求解线性方程组 $\mathbf{A}\mathbf{x} = \mathbf{b}$，其中两个方程 $x_1 + x_2 = 2$ 与 $x_1 + 1.0001\,x_2 = 2.0001$ 表示两条几乎平行、在 $\mathbf{x} = (1, 1)$ 相交的直线：

$$\mathbf{A} = \begin{pmatrix} 1 & 1 \\ 1 & 1.0001 \end{pmatrix}, \;\; \kappa(\mathbf{A}) \approx 4 \times 10^4$$

- **极端敏感性：** 把 $b_2$ 扰动 $+10^{-4}$（数据的相对变化 $3.5 \times 10^{-5}$）把交点移到 $\hat{\mathbf{x}} = (0, 2)$，即 **$100\%$ 的前向误差**。
- **前向误差对后向误差：** 对原方程组，$\hat{\mathbf{x}} = (0, 2)$ 有 $100\%$ 的**前向误差**，然而它的**后向误差**（使 $\hat{\mathbf{x}}$ 精确的最小相对数据扰动）只有 $3.5 \times 10^{-5}$。
:::

::: {.col .fig}
![](../img/mdl-opt-two-lines.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="后向误差、残差与后向稳定性（Backward Error, Residuals, and Backward Stability）"}
[矩阵条件性]{.kicker}

若 $\mathbf{A}\mathbf{x} = \mathbf{b}$ 的一个算法，其算得的解 $\hat{\mathbf{x}}$ 是邻近方程组 $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ 的精确解，且相对后向误差 $\omega = \|\Delta\mathbf{A}\|_2 / \|\mathbf{A}\|_2 = O(u)$，则称该算法是**后向稳定**的：

- **由残差 $\mathbf{r} = \mathbf{b} - \mathbf{A}\hat{\mathbf{x}}$ 得到后向误差的精确公式：**
  - 任何满足 $(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}$ 的扰动都必须映 $\Delta\mathbf{A}\hat{\mathbf{x}} = \mathbf{b} - \mathbf{A}\hat{\mathbf{x}} = \mathbf{r}$，因此 $\|\mathbf{r}\|_2 \le \|\Delta\mathbf{A}\|_2\,\|\hat{\mathbf{x}}\|_2$。
  - 秩一扰动 $\Delta\mathbf{A}^\star = \frac{\mathbf{r}\hat{\mathbf{x}}^\top}{\|\hat{\mathbf{x}}\|_2^2}$ 以谱范数（spectral norm） $\|\Delta\mathbf{A}^\star\|_2 = \frac{\|\mathbf{r}\|_2}{\|\hat{\mathbf{x}}\|_2}$ 达到等号，给出精确的相对后向误差：
    $$\omega = \min_{(\mathbf{A} + \Delta\mathbf{A})\hat{\mathbf{x}} = \mathbf{b}} \frac{\|\Delta\mathbf{A}\|_2}{\|\mathbf{A}\|_2} = \frac{\|\mathbf{b} - \mathbf{A}\hat{\mathbf{x}}\|_2}{\|\mathbf{A}\|_2\,\|\hat{\mathbf{x}}\|_2}$$
- **求解器质量的证书：** 小的相对残差 $\omega \approx u$ 证明求解器把工作做到了机器精度，无论前向误差最终有多大。
:::

::: {.slide title="前向误差界与丢失位数法则（Forward Error Bound and the Lost-Digits Rule）"}
[矩阵条件性]{.kicker}

::: {.cols .vc}
::: {.col}
相对后向误差 $\omega = \frac{\|\mathbf{b} - \mathbf{A}\hat{\mathbf{x}}\|_2}{\|\mathbf{A}\|_2\|\hat{\mathbf{x}}\|_2}$ 且 $\kappa(\mathbf{A}) = \sigma_1/\sigma_d$：

$$\frac{\|\hat{\mathbf{x}} - \mathbf{x}\|_2}{\|\hat{\mathbf{x}}\|_2} \le \kappa(\mathbf{A})\,\omega$$

- **丢失位数经验法则：** 对任何后向稳定的求解器（$\omega \approx u$），$\hat{\mathbf{x}}$ 大约保住 $\log_{10}(1/u) - \log_{10}\kappa(\mathbf{A})$ 位准确的十进制数字。
:::

::: {.col .fig}
@fig:ch35-opt-backward-forward-error
:::
:::
:::

::: {.slide title="在希尔伯特矩阵上宣告求解器无罪（Acquitting the Solver on the Hilbert Matrix）"}
[矩阵条件性]{.kicker}

希尔伯特矩阵 $H_{ij} = \frac{1}{i + j - 1}$ 的 $\kappa(\mathbf{H})$ 按 $O\big((1 + \sqrt{2})^{4n}/\sqrt{n}\big)$ 增长。在 `fp64` 里对照精确有理算术（`Fraction`）求解 $\mathbf{H}\mathbf{x} = \mathbf{b}$（$\mathbf{b} = \mathbf{H}\mathbf{1}$，真实解 $\mathbf{1}$），揭示位数实际在何处丢失：

@!numerical-stability-conditioning-hilbert

- 在 $n = 12$（$\kappa \approx 1.7 \times 10^{16}$），`np.linalg.solve` 的后向误差 $\omega \approx 10^{-16}$，而对存储的 `fp64` 方程组做一次*精确*有理求解，仍以 $14\%$ 错过 $\mathbf{1}$，与 $30\%$ 前向误差同一数量级：位数在 $\mathbf{b} = \mathbf{H}\mathbf{1}$ 被舍入到 `fp64` 时就已经丢掉。
:::

::: {.slide title="正规方程为何把 κ(A) 平方（Why the Normal Equations Square κ(A)）"}
[最小二乘条件性]{.kicker}

要求解线性最小二乘 $\min_{\mathbf{w}}\|\mathbf{A}\mathbf{w} - \mathbf{b}\|_2^2$（$\mathbf{A} \in \mathbb{R}^{n \times d}$ 列满秩），形成正规方程 $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ 会把奇异值平方 $\sigma_i(\mathbf{A}^\top\mathbf{A}) = \sigma_i(\mathbf{A})^2$，并**把条件数平方**：

$$\kappa(\mathbf{A}^\top\mathbf{A}) = \frac{\sigma_1(\mathbf{A})^2}{\sigma_d(\mathbf{A})^2} = \kappa(\mathbf{A})^2 \implies \text{loses } 2\log_{10}\kappa(\mathbf{A}) \text{ digits instead of } \log_{10}\kappa(\mathbf{A})$$

@!numerical-stability-conditioning-normal-equations

- 在 `fp64` 里 $\kappa(\mathbf{A}) = 10^6$ 时，求解 $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ 有 $\kappa(\mathbf{A}^\top\mathbf{A}) = 10^{12}$，只保住 $\sim 5$ 位，而 SVD/QR（`np.linalg.lstsq`）直接在 $\mathbf{A}$ 上工作，保住 $\sim 11$–$12$ 位。
:::

::: {.slide title="岭正则化抬起谱的下限（Ridge Regularization Lifts the Spectral Floor）"}
[正则化与条件性]{.kicker}

::: {.cols .vc}
::: {.col}
当 $\kappa(\mathbf{A})$ 本身巨大时，没有任何求解器算法能阻止数据噪声被放大；我们必须正则化问题。加上 $\tfrac{\lambda}{2}\|\mathbf{w}\|_2^2$ 把 $\mathbf{A}^\top\mathbf{A}$ 的每一个特征值向上移动 $\lambda > 0$：

$$\kappa(\mathbf{A}^\top\mathbf{A} + \lambda\mathbf{I}) = \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda}$$

- **SVD 滤波因子：** 取 $\mathbf{w}_0 = \mathbf{A}^+\mathbf{b}$，
  $$\mathbf{w}_\lambda = \sum_{i=1}^d \frac{\sigma_i^2}{\sigma_i^2 + \lambda}\,(\mathbf{v}_i^\top\mathbf{w}_0)\,\mathbf{v}_i$$
  岭阻尼噪声方向（$\sigma_i^2 \ll \lambda$），同时保住强方向（$\sigma_i^2 \gg \lambda$）。
:::

::: {.col .fig}
@fig:mdl-opt-conditioning-ellipse
:::
:::
:::

::: {.slide title="岭如何同时加快梯度下降（How Ridge Simultaneously Speeds Up Gradient Descent）"}
[正则化与条件性]{.kicker}

条件数 $\kappa(\lambda) = \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda}$ 同时支配线性求解的数值敏感性，以及在 $\eta^\star = \frac{2}{L + \mu}$ 处梯度下降的迭代次数 $k \le \big\lceil\frac{\kappa(\lambda)}{2}\log\frac{1}{\mathrm{tol}}\big\rceil$：

@!numerical-stability-conditioning-ridge

- 在我们的本章基准 $\mathbf{A}^\top\mathbf{A} = \mathrm{diag}(1, 1000)$ 上，真实未正则化极小化点为 $\mathbf{w}_0 = (1, 1)$，取 $\lambda = 100$ 把 $\kappa$ 从 $1000$ 降到 $10.9$，并把梯度下降步数从 $6{,}908$ 砍到 $76$——代价是按滤波因子 $\frac{1}{1 + 100} \approx 0.0099$ 把平坦坐标缩小的偏差。
:::

::: {.slide title="条件数与梯度下降步数的对数–对数缩放（Log–Log Scaling of Condition Number and GD Steps）"}
[正则化与条件性]{.kicker}

在 $\mathbf{A}^\top\mathbf{A} = \mathrm{diag}(1, 1000)$ 上把 $\lambda$ 从 $10^{-2}$ 扫到 $10^3$，表明达到 $10^{-6}$ 相对误差的梯度下降迭代次数，在三个数量级上跟踪 $\kappa(\lambda) = \frac{1000 + \lambda}{1 + \lambda}$：

@!mdl-numerical-stability-conditioning-ridge-regularization-and-conditioning-1

- 两条曲线在对数–对数坐标上保持平行，相隔常数因子 $\tfrac12\ln(10^6) \approx 6.9$ 步每单位 $\kappa$。
:::

::: {.slide title="概念检查：精度、相消与 κ（Concept Check: Precision, Cancellation, and κ）"}
[概念检查]{.kicker}

检验你对浮点算术、相消与条件性的掌握：

1. 一个参数等于 $w = 1.0$，梯度下降施加更新 $\eta g = 10^{-3}$。存储的参数在 `bfloat16`（$p = 7$）里会改变吗？在 `fp16`（$p = 10$）里呢？
2. 在 `fp64`（$u \approx 1.1 \times 10^{-16}$）里，为什么单遍方差公式 $\frac{1}{N}\sum x_i^2 - m^2$ 对均值 $m = 10^9$、标准差 $s = 1$ 的数据完全失败，而 Welford 的单遍算法保住 $\sim 7$ 位？
3. 若设计矩阵 $\mathbf{A}$ 有条件数 $\kappa(\mathbf{A}) = 10^6$ 且残差为零，在 `fp64`（$\sim 16$ 位）里，正规方程 $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ 与 QR/SVD 大约各保住多少准确的十进制数字？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1) `bfloat16`：否。** 从 $w = 1$ 减少需要 $|\eta g| > 2^{-p-2} = 2^{-9} \approx 0.00195 > 10^{-3}$，因此 $\mathrm{fl}(1 - 10^{-3}) = 1$。**`fp16`：是。** 它在 $1$ 以下的阈值是 $2^{-12} \approx 2.44 \times 10^{-4} < 10^{-3}$，走到 $0.99902$。**(2)** 方差问题有 $\kappa_{\mathrm{var}} \approx 2|m|/s = 2 \times 10^9$，丢掉 `fp64` $16$ 位里的 $9$ 位（Welford 保住 $\sim 7$ 位）。朴素公式把两个大小为 $m^2 = 10^{18}$ 的数相减，把条件因子平方到 $2m^2/s^2 = 2 \times 10^{18} > 1/u$（网格间距 $128$）。**(3) 正规方程**把 $\kappa$ 平方到 $\kappa(\mathbf{A}^\top\mathbf{A}) = 10^{12}$，大约保住 $16 - 12 = \mathbf{4\text{ 位}}$。**QR/SVD** 直接在 $\mathbf{A}$ 上工作（$\kappa = 10^6$），大约保住 $16 - 6 = \mathbf{10\text{ 位}}$。
:::
:::

::: {.slide title="小结：数值稳定性与条件性（Summary: Numerical Stability and Conditioning）"}
[要点]{.kicker}

| 现象 / 任务 | 朴素 / 不稳定路线 | 数值失败模式 | 稳定算法 / 补救 |
| :--- | :--- | :--- | :--- |
| **低精度更新** | 在 `bf16`/`fp16` 里直接更新权重 | 当 $|\eta g| < u\,2^e$ 时 $\mathrm{fl}(w - \eta g) = w$ | `fp32` 主权重 + 损失缩放 / 随机舍入 |
| **Softmax 与对数和指数** | $\frac{e^{z_i}}{\sum_j e^{z_j}}$ 与 $\log\sum_j e^{z_j}$ | 对 $z_i > 88.7$（`fp32`）有 $e^{z_i} \to \infty$（`NaN`） | 最大值平移 $c = \max_j z_j$：$\mathrm{lse}(\mathbf{z}) = c + \log\sum_j e^{z_j - c}$ |
| **交叉熵损失** | $-\log(\mathrm{softmax}(\mathbf{z})_y)$ | $p_y \to 0 \implies -\log p_y = \infty$ | 融合的 logit 损失 $(c - z_y) + \log\sum_j e^{z_j - c}$ |
| **近零与方差** | $\log(1 + x)$ 与 $\frac{1}{N}\sum x_i^2 - m^2$ | 灾难性相消（$\kappa \to \kappa^2$） | `log1p(x)` 与 Welford 的中心化递推 $M_k = M_{k-1} + d_k(x_k - m_k)$ |
| **大数组求和** | 从左到右循环 $\sum_{i=1}^n x_i$ | 误差线性增长：$(n-1)u\sum |x_i|$ | 成对树求和（$u\log_2 n\sum|x_i|$）或 Kahan 补偿 |
| **最小二乘与岭** | 正规方程 $\mathbf{A}^\top\mathbf{A}\mathbf{w} = \mathbf{A}^\top\mathbf{b}$ | 把条件数平方 $\kappa(\mathbf{A}^\top\mathbf{A}) = \kappa(\mathbf{A})^2$ | QR/SVD（`lstsq`）+ 岭阻尼 $\kappa = \frac{\sigma_1^2 + \lambda}{\sigma_d^2 + \lambda}$ |
:::
