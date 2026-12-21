# 码、压缩与困惑度（Codes, Compression, and Perplexity）
:label:`sec_mdl-coding-compression`

在 :numref:`sec_mdl-information_theory` 里，我们把熵（entropy）与
交叉熵（cross-entropy）解释成平均码字（codeword）长度，从而暗示：一个把损失（loss）做到每个符号 $x$ 比特（bit）的模型（model），应当能把一段文本压到大约
每个符号 $x$ 比特。然而我们只对一个方便的
信源核验过这一断言，它的惊异度（surprisal）碰巧都是整比特；我们从未
为任何其他分布（distribution）构造过码（code）。在真正造出这样的
码之前，对数损失（log-loss）与文件大小之间的联系仍只是一个类比。
本节通过提出两个问题来补上这一缺口：我们能否构造一个
长度与模型对数损失相匹配的码，以及实用的
压缩器（compressor）离这一极限有多近？

日常的压缩器已经暗示了答案。取《时间机器》（*The Time Machine*），
即 :numref:`sec_text-sequence` 里的那部小说，清洗到 173,428
个字符，字母表（alphabet）只有 27 个符号（26 个小写字母加空格）。
通用压缩器 `zlib` 用后向引用（back-reference）替换重复字符串，
再对符号逐个编码，把这段文本存成
每个字符 $2.84$ 比特（bits per character）。相比之下，一个很小的计数模型根据前面三个字符
预测每一个字符，边读边更新计数，把同一段文本压到每个字符 $2.55$ 比特。更好的
预测给出更短的文件，本节解释为什么。一旦
码把对数损失变成文件大小，章引言里每个字符 $1.2$ 奈特（nat）
那样的损失就变成具体的存储速率，
而比较两个模型，也就和比较它们产出的
文件长度一样直接。

我们分四步逼近这一结果。第一，我们问：当接收方必须解析一条符号之间没有分隔符的二进制流时，
码字可以短到什么程度。第二，我们度量强迫
每一个码字使用整比特的代价，并构造一种流码（stream code），
避免在每一个符号上都付这笔代价。第三，我们转向真实
文本，那里每一个字符都依赖过去，看一份文件最短能
到多短，以及学习一个模型的代价如何进入总长度。
最后，我们把这些码长接到困惑度（perplexity），即语言模型（language model）
在留出（held-out）文本上报告的指标。本节全程用比特
而不用奈特，因为码字是二进制串；回想 $x$ 比特
等于 $x \ln 2$ 奈特。

除本书的标准导入之外，我们需要 `re` 做文本预处理，
并以 `zlib` 作为基线（baseline）压缩器。

```{.python .input #mdl-coding-compression-codes-compression-and-perplexity}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mdl-coding-compression-codes-compression-and-perplexity}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mdl-coding-compression-codes-compression-and-perplexity}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #mdl-coding-compression-codes-compression-and-perplexity}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #mdl-coding-compression-codes-compression-and-perplexity-1}
import re
import zlib
```

## 符号码（Symbol Codes）

让我们从最简单的通信问题开始。发送方观察到一串
从 $k$ 个结果上的分布 $P$ 独立抽出的符号，
必须把它们传成一条符号之间没有分隔符的单一二进制串，
而接收方必须毫无歧义地恢复原来的
序列（sequence）。

### 前缀码与 Kraft 不等式（Prefix Codes and the Kraft Inequality）
:label:`subsec_mdl-kraft`

在符号码（symbol code）里，每一个结果 $i$ 被赋予一条二进制串，即它的
*码字*，长度为 $\ell_i$。没有分隔符时，接收方如何知道一个码字
在哪里结束、下一个从哪里开始？最简单的保证是
没有任何码字是另一个码字的前缀；这样的码称为
*无前缀*（prefix-free），或简称*前缀码*（prefix code）。电话号码遵循同一
规则：一旦你拨出的数字匹配一个有效号码，就没有更长的
号码以同一串数字开头，因此交换机立刻知道
号码已经完整。对四个符号，码 $0, 10, 110, 111$ 是
无前缀的，到来的流 `110010111` 只能以一种方式
解析，即 `110|0|10|111`。

![无前缀码 $0, 10, 110, 111$ 作为一棵二叉树。每一个码字是从根到一片叶子的路径（左边缘 $0$，右边缘 $1$），并且没有任何码字穿过另一个。深度为 $\ell$ 的叶子占用树的 $2^{-\ell}$ 份额；这里四片叶子耗尽了全部预算，$2^{-1} + 2^{-2} + 2^{-3} + 2^{-3} = 1$。符号 $a, b, c, d$ 及其概率属于上一节的二进（dyadic）信源。](../img/mdl-it-kraft-tree.svg)
:label:`fig_mdl-kraft-tree`

把前缀码画成一棵二叉树（:numref:`fig_mdl-kraft-tree`），
立刻揭示对码字长度的约束。长度为
$\ell$ 的码字停在深度 $\ell$ 的叶子上，并排除它下面的每一个后代，
占用整棵树的 $2^{-\ell}$ 份额。因为
不同码字不能重叠，它们占用的份额必须装进
同一棵树，总预算为 $1$，这使得短码字
昂贵。图中的长度 $(1, 2, 3, 3)$ 花费
$\tfrac12 + \tfrac14 + \tfrac18 + \tfrac18 = 1$，用尽了整棵树。
相比之下，四个长度为 $1$ 的码字需要预算 $2$，
这是不可能的，因为长度为 $1$ 的二进制串只有两条。
长度 $(1, 2, 4)$ 花费 $\tfrac12 + \tfrac14 + \tfrac1{16} = 0.8125$，
装得下还有余量，例如取 $0, 10, 1100$。

同一棵树也描述了
:numref:`sec_mdl-information_theory` 里是/否问题游戏的一种策略。每一个内部节点提出一个二元
问题，每一个码字记录通向某个符号的答案序列。
取 $0$ 表示是，码 $0, 10, 110, 111$ 先问“是第一个符号吗？”，
再问“是第二个吗？”，再问“是第三个吗？”。
上一节用 $1$ 表示是，得到的是镜像
$1, 01, 001, 000$。

**命题（Kraft 不等式（Kraft's inequality））。** *存在码字长度为 $\ell_1, \ldots, \ell_k$ 的无前缀二元码，当且仅当*

$$
\sum_{i=1}^k 2^{-\ell_i} \leq 1.
$$
:eqlabel:`eq_mdl-kraft`

**证明。** 把长度为 $\ell$ 的每一条二元码字 $c$ 与
半开区间 $[0.c,\, 0.c + 2^{-\ell})$ 对应，该区间由 $[0, 1)$ 中
二进制展开以 $c$ 开头的全部实数组成。例如，
码字 $10$ 对应 $[0.10_2, 0.11_2) = [\tfrac{1}{2},
\tfrac{3}{4})$，宽度为 $2^{-2}$。在
:numref:`fig_mdl-kraft-tree` 里，这个区间表示 $b$ 的叶子
连同它下面被去掉的整棵子树。任何两个这样的*二进*（dyadic）
区间要么嵌套要么不相交：若 $c$ 是 $c'$ 的前缀，则每一个
以 $c'$ 开头的数也以 $c$ 开头，因此区间
嵌套；否则 $c$ 与 $c'$ 在较短长度内的某个位置不一致，
于是没有数能同时以两者开头，区间不相交。因此
无前缀码对应 $[0, 1)$ 内部互不相交的区间，
其总宽度 $\sum_i 2^{-\ell_i}$ 至多为 $1$。

反过来，假设长度满足 :eqref:`eq_mdl-kraft`。把它们按
非降序排列，$\ell_1 \leq \cdots \leq \ell_k$，并从 $0$ 开始把宽度为
$2^{-\ell_i}$ 的区间并排放置。第 $i$ 个区间
始于 $s_i = \sum_{m < i} 2^{-\ell_m}$，终于
$s_i + 2^{-\ell_i} \leq 1$。因为每一个先前的长度都满足
$\ell_m \leq \ell_i$，$s_i$ 中的每一项 $2^{-\ell_m}$ 都是
$2^{-\ell_i}$ 的整数倍，因而 $s_i$ 本身也是
$2^{-\ell_i}$ 的整数倍。因此第 $i$ 个区间就是由 $s_i$ 的前 $\ell_i$ 个二进制位给出的码字的二进区间。由于这些
区间互不相交，证明的第一部分保证没有
码字是另一个的前缀。$\blacksquare$

值得注意的是，Kraft 的预算并不是坚持无前缀
码的产物。一个码称为*唯一可译*（uniquely decodable），如果码字的每一种拼接都只能以一种方式解析，即使某些码字是
另一些的前缀。McMillan 证明，每一个唯一可译码仍须
满足 :eqref:`eq_mdl-kraft` :cite:`McMillan.1956`
（习题 :exref:`ex_mdl-coding-compression-mcmillan`）。因此，唯一可译码能达到的任何一组
码字长度，前缀码已经都能达到，所以把注意力限制在前缀码上
并不损失什么。

### Shannon 长度与熵界（Shannon Lengths and the Entropy Bound）

知道了预算，我们现在可以问：哪些码字长度使
期望长度 $\mathbb{E}[\ell] = \sum_i p_i \ell_i$ 最小。频繁的符号
显然应当得到更短的码字，然而分配一个长度为 $1$ 的码字
已经消耗整个 Kraft 预算的一半。

为找到理想的平衡，让我们暂时放松整数约束，
把长度 $\ell_i$ 当作实数。留下未用的预算
绝不会有帮助，因为缩短任何一个码字都会严格减小
$\mathbb{E}[\ell]$，因此最优必须满足 $\sum_i 2^{-\ell_i} = 1$。
由等式约束优化的拉格朗日方法（Lagrange's method）
（:numref:`subsec_mdl-lagrange`），在极小值处目标的梯度（gradient）必须
与约束的梯度成比例。
$\mathbb{E}[\ell]$ 对 $\ell_i$ 的导数（derivative）是 $p_i$，而
$\sum_i 2^{-\ell_i}$ 的导数是 $-2^{-\ell_i}\ln 2$。因此对所有 $i$
有 $2^{-\ell_i} = c\, p_i$，其中 $c$ 是同一个常数。对 $i$ 把两边
相加迫使 $c = 1$，给出最优实数长度以及
由此得到的期望长度：

$$
\ell_i = \log_2 \frac{1}{p_i},
\qquad
\mathbb{E}[\ell] = \sum_i p_i \log_2 \frac{1}{p_i} = H_2(P).
$$

每个符号的理想长度就是它的*惊异度* $\log_2(1/p_i)$，即
:numref:`sec_mdl-information_theory` 里以比特度量的
自信息（self-information），而由此得到的期望长度是二元熵 $H_2(P)$。当然，实际码字必须有整数长度。对二进信源
$P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$，惊异度 $1, 2, 3, 3$
已经是整数，因此 :numref:`fig_mdl-kraft-tree` 的码以零浪费达到
$\mathbb{E}[\ell] = 1.75$ 比特 $= H_2(P)$。对
$P = (0.6, 0.3, 0.1)$，即本章贯穿的一对
分布中的第一个，惊异度是 $0.74$、$1.74$ 与 $3.32$ 比特。
把每一个向上取整到下一个整数，得到 *Shannon 长度*
$1, 2, 4$，也就是装进二叉树还有余量的那组长度。
它的 Kraft 和是 $0.8125$，期望长度是
$\mathbb{E}[\ell] = 0.6 + 0.6 + 0.4 = 1.6$ 比特，相比之下
$H_2(P) = 1.295$。

即使整数长度选得很仔细，任何前缀码也不能胜过
熵，而 Shannon 长度超出它从不超过一比特。两个
界都来自
:numref:`sec_mdl-information_theory` 里的同一个恒等式，即交叉熵分解，
这里以比特重述（下标 $2$ 与上标 $(2)$ 表示
以 $2$ 为底的对数）。模型 $Q$ 在从 $P$ 抽出的数据上的期望对数损失，
拆成 $P$ 的熵，以及从 $P$ 到 $Q$ 的 Kullback–Leibler
散度（Kullback–Leibler divergence）：

$$
\textrm{CE}_2(P, Q) = -\sum_i p_i \log_2 q_i
= H_2(P) + D_{\textrm{KL}}^{(2)}(P \| Q),
\qquad D_{\textrm{KL}}^{(2)}(P \| Q) \geq 0.
$$
:eqlabel:`eq_mdl-ce2-decomp`

这里 KL 散度（KL divergence）的非负性就是 Gibbs 不等式（Gibbs' inequality）：没有任何模型
能达到比信源真实熵更低的期望对数损失，
并且等号仅当 $Q = P$ 时成立。对我们贯穿的一对，$P = (0.6, 0.3,
0.1)$ 与 $Q = (0.2, 0.5, 0.3)$，三个量是
$1.867 = 1.295 + 0.571$ 比特（最后一位小数的舍入除外）。

**命题（熵界定码长）。** *设 $P$ 是一个分布，对所有 $i$ 有 $p_i > 0$（概率为零的符号不需要码字）。每一个无前缀二元码都满足
$\mathbb{E}[\ell] \geq H_2(P)$，等号当且仅当对每一个 $i$ 有
$p_i = 2^{-\ell_i}$。反过来，长度为
$\ell_i = \lceil \log_2 (1/p_i) \rceil$ 的* Shannon 码*（Shannon code）是无前缀的，并且满足
$\mathbb{E}[\ell] < H_2(P) + 1$。*

**证明。** 对下界，我们把码与它隐式定义的
概率分布比较。令 $Z = \sum_i 2^{-\ell_i}$，由
Kraft 不等式它满足 $Z \leq 1$，并定义归一化
分布 $q_i = 2^{-\ell_i}/Z$。解出 $\ell_i$ 得到
$\ell_i = -\log_2 q_i - \log_2 Z$，再在 $P$ 下取期望（expectation）
得到

$$
\mathbb{E}[\ell] = \sum_i p_i \ell_i
= -\sum_i p_i \log_2 q_i - \log_2 Z
= H_2(P) + D_{\textrm{KL}}^{(2)}(P \| Q) - \log_2 Z
\geq H_2(P).
$$
:eqlabel:`eq_mdl-code-length-decomp`

两个多余项都非负：由 Gibbs 不等式
$D_{\textrm{KL}}^{(2)}(P \| Q) \geq 0$，并且因为 $Z \leq 1$ 有 $-\log_2 Z \geq 0$。等号
要求两者都消失，即 $Q = P$ 且 $Z = 1$，或等价地
对所有 $i$ 有 $p_i = 2^{-\ell_i}$。对上界，Shannon 长度
满足 $2^{-\ell_i} \leq p_i$，因此 $\sum_i 2^{-\ell_i} \leq \sum_i p_i = 1$；
它们因而通过 Kraft 检验，并定义一个有效的前缀码。由于每一次
向上取整增加的严格少于一比特，$\ell_i < \log_2(1/p_i) + 1$，
再在 $P$ 下平均得到 $\mathbb{E}[\ell] < H_2(P) + 1$。$\blacksquare$

恒等式 :eqref:`eq_mdl-code-length-decomp` 甚至比它所建立的界
更有信息：它表明前缀码浪费比特
只有两种方式：要么隐含一个不同于 $P$ 的分布 $Q$，要么
留下一部分 Kraft 预算未用（$Z < 1$）。对我们贯穿的
分布 $P$，Shannon 码每个符号浪费 $1.6 - 1.295 = 0.305$ 比特，
其中只有 $0.005$ 比特来自失配，而 $0.300$ 比特
来自未用的预算。

合在一起，命题的两半把任何符号码的最优期望
长度夹在 $H_2(P)$ 与 $H_2(P) + 1$ 比特之间。这
正是 :numref:`sec_mdl-information_theory` 里承诺的
是/否问题期望个数的界。熵地板仅当
每一个概率都是 $\tfrac12$ 的精确幂时才达到。

更聪明的符号码能收回那一比特开销的多少？
Huffman 编码（Huffman coding）的算法 :cite:`Huffman.1952` 通过反复把两个概率最小的符号合并成一个组合
符号来构造最优前缀码
（习题 :exref:`ex_mdl-coding-compression-huffman`），它也是
`zlib` 内部使用的符号编码器。在我们贯穿的 $P$ 上，Huffman 的算法
选择长度 $1, 2, 2$，平均 $1.4$ 比特，只比
熵高 $0.1$ 比特，消除了 Shannon 码浪费的三分之二。然而即使
最优符号码也面对一道无法回避的墙：没有任何码字能短于
$1$ 比特，而在高度偏斜的信源上，这一比特地板几乎吞掉
全部节省。

考虑一个以概率 $0.9$ 发出 `a`、以概率 $0.1$ 发出 `b` 的信源。
它的熵是每个符号 $0.47$ 比特，每一个 `a`
只携带 $\log_2(1/0.9) = 0.15$ 比特的惊异度。尽管如此，每一个符号
码都必须在每一个 `a` 上至少花费整整一比特，超过其
信息含量的六倍。若 `a` 以概率 $0.999$ 出现，熵
降到每个符号 $0.011$ 比特，然而任何符号码仍花费 $1$ 比特。
那个“$+1$”代价就是每个符号取整一次的成本。一次编码 $n$ 个符号的块
把它摊销掉：把一个 $n$ 符号块当作
更大字母表里的单个符号，每个块只向上取整一次，把
每个符号的开销压到 $1/n$ 以下。即使只用 Huffman 的算法编码 `a`/`b` 符号的*对*，
也会立刻把速率从 $1$ 比特降到
每个原始符号 $0.645$ 比特。

### 失配码与交叉熵（Mismatched Codes and Cross-Entropy）

实践中，我们很少知道真实的数据分布 $P$；相反，我们
从模型 $Q$ 构造码。$Q$ 的 Shannon 码分配长度
$\ell_i = \lceil \log_2 (1/q_i) \rceil$，这要求对 $P$ 能发出的每一个
符号都有 $q_i > 0$。当这个码用在实际由 $P$ 生成的数据上时，
它的期望长度满足

$$
\textrm{CE}_2(P, Q) \;\leq\; \mathbb{E}_P[\ell] \;<\; \textrm{CE}_2(P, Q) + 1,
$$
:eqlabel:`eq_mdl-wrong-code-length`

因为对每一个符号 $i$ 都有 $\log_2(1/q_i) \leq \ell_i < \log_2(1/q_i) + 1$，
而在 $P$ 下平均保持两个不等式。
因此交叉熵就是为模型 $Q$ 设计的码的期望长度，
相差至多一比特的取整，并且由
:eqref:`eq_mdl-ce2-decomp`，KL 散度正是用 $Q$ 代替真实分布 $P$ 所付的精确代价。

让我们数值核验这些界。下面的单元为模型 `q` 构造
Shannon 码，在数据分布 `p` 下求它的期望长度，
并在交叉熵旁边报告 Kraft 和。我们
在匹配与失配的码下测试本节的两个信源：
二进信源配均匀模型，以及我们贯穿的 $P$ 配
$Q = (0.2, 0.5, 0.3)$。

```{.python .input #information-theory-coding}
def shannon_lengths(q):
    return [math.ceil(math.log2(1 / q_i)) for q_i in q]

def code_report(name, p, q):
    """The Shannon code built from q, used on data from p (all in bits)."""
    ells = shannon_lengths(q)
    kraft = sum(2 ** -ell for ell in ells)
    avg = sum(p_i * ell for p_i, ell in zip(p, ells))
    ce2 = -sum(p_i * math.log2(q_i) for p_i, q_i in zip(p, q))
    print(f'{name:<16} lengths {ells}  Kraft {kraft:.4f}  '
          f'E[ell] {avg:.3f}  CE2 {ce2:.3f}')

dyadic, uniform = [1/2, 1/4, 1/8, 1/8], [1/4] * 4
p, q = [0.6, 0.3, 0.1], [0.2, 0.5, 0.3]
code_report('dyadic, own', dyadic, dyadic)
code_report('dyadic, uniform', dyadic, uniform)
code_report('P, own', p, p)
code_report('P, code from Q', p, q)
```

两行匹配的结果复现了我们的手算：这里 `CE2` 等于
熵，期望长度是 $1.75$ 与 $1.6$ 比特。
失配的行揭示用错模型的代价。从 $Q$ 构造
Shannon 码给出长度 $3, 1, 2$，无意中把
最长的码字分给了 $P$ 最频繁的符号。在来自 $P$ 的数据上，它
平均每个符号 $2.3$ 比特，正好落在
:eqref:`eq_mdl-wrong-code-length` 所预言的区间
$1.867 \leq 2.3 < 2.867$ 之内。
均匀码给二进信源的每一个符号分配两比特；
没有任何取整，因此下界以等号成立，并且
$2.0 = 1.75 + 0.25$ 比特干净地拆成熵加上 $0.25$ 比特的 KL
散度。最后，Kraft 列显示每一个码留下多少未用预算：
二进信源为零，$P$ 的 Shannon 码为 $0.1875$，
从 $Q$ 构造的码为 $0.125$。

注意一处微妙：界 :eqref:`eq_mdl-wrong-code-length` 专门适用于
$Q$ 的 Shannon 码，而不是从 $Q$ 可能构造的每一个码。
$Q$ 的 Huffman 码长度为 $2, 1, 2$，用尽全部
Kraft 预算，并且在来自 $P$ 的数据上平均只有 $1.2 + 0.3 + 0.2 = 1.7 < 1.867$ 比特。
这并不矛盾：它隐含的分布是
$(\tfrac14, \tfrac12, \tfrac14)$ 而不是 $Q$，而那个二进
分布碰巧更靠近 $P$。如
:eqref:`eq_mdl-code-length-decomp` 所示，一个码的多余长度只取决于
它隐含的分布及其未用预算；$Q$ 只通过
它产生的码字长度起作用。

## 流码与描述长度（Stream Codes and Description Length）

符号码在每一个符号上都付一次取整代价。接下来我们构造一种
每条消息只取整一次的码，把它直接接到语言模型，
然后问如何把描述模型本身的代价计入。

### 算术编码（Arithmetic Coding）
:label:`subsec_mdl-arithmetic-coding`

对符号块编码消除了每个符号的取整损失，但它
直接撞上一堵组合墙：$100$ 个二元符号的块的码本
需要 $2^{100}$ 个条目，多到无法存储。我们
真正想要的是分组码的效率，却不要它的查找表（lookup table）：
整条消息的单一码字，从消息本身即时算出。
这类码称为*流码*，而
*算术编码*（arithmetic coding） :cite:`Rissanen.1976,Witten.Neal.Cleary.1987` 是
经典构造。算术编码不去查找码字，而是
把消息表示成 $[0, 1)$ 的一个子区间。
:numref:`fig_mdl-arith-intervals` 在十条符号的
消息 `aaaaaaaaba` 上说明这一想法，该消息由我们偏斜的信源生成，
$q(\texttt{a}) = 0.9$，并在真实模型下编码。

![在模型 $q(\texttt{a}) = 0.9$ 下对消息 aaaaaaaaba 做算术编码。(a) 每一个符号把当前区间收窄到模型分给它的子区间；十个符号之后剩余宽度是 $w = 0.9^9 \cdot 0.1 = 0.0387$，即该消息的概率。(b) 最终区间由完全落在其内部的一个二进区间来编码。与它重叠的两个长度为 $2^{-5}$ 的二进区间都不能完全装进内部，而从 $0.390625$ 到 $0.40625$、长度为 $2^{-6}$ 的区间可以。它的二进制地址 011001 就是码字：一条惊异度为 $4.69$ 比特的消息用了六比特。](../img/mdl-it-arith-intervals.svg)
:label:`fig_mdl-arith-intervals`

编码器（encoder）维持一个当前区间，初始为 $[0, 1)$。为编码
下一个符号 $x_i$，它把当前区间划分成每个可能符号一片，
宽度与模型的条件概率（conditional probability）
$q(\cdot \mid x_{<i})$ 成比例，并只保留
实际出现的那个符号对应的一片。每一步把
区间宽度乘以观测符号的概率，因此处理完
$x_1, \ldots, x_n$ 之后，最终区间的宽度是

$$
w = \prod_{i=1}^n q(x_i \mid x_{<i}),
$$

这恰好是模型赋给整条消息的概率。
因为长度为 $n$ 的不同消息落在互不相交的区间里，最终区间内部的任何
一点都唯一标识该消息：一个重放同一模型的解码器（decoder）
检查传来的数落在哪一片，输出对应的符号，并同步收窄自己的区间。
解码器还需要知道何时停止，要么预先知道 $n$，
要么包含一个专门的消息结束符号，我们在这里把
那笔成帧代价搁置。剩下的只是用二进制指定最终区间内部的一个点，
而 Kraft 证明里的二进区间
干净地完成这件事。

任何宽度为 $w$ 的区间，一旦我们选取 $\ell = \lceil \log_2(1/w) \rceil + 1$，
都保证包含一个长度为 $2^{-\ell}$ 的二进区间。
为什么？因为这一选取保证 $2^{-\ell} \leq w/2$，于是区间左端点处或之上的第一个
$2^{-\ell}$ 的倍数落在
它的左半边，而从那里开始、长度为 $2^{-\ell}$ 的二进区间
不能越过右端点。
:numref:`fig_mdl-arith-intervals` 的面板 (b) 展示了两种情形：长度为
$2^{-5}$ 的二进区间伸出最终区间的边缘，而一个
长度为 $2^{-6}$ 的则完全装进内部。由于
$\ell < \log_2(1/w) + 2$，由此得到的码字长度满足

$$
\ell \;<\; \sum_{i=1}^n \log_2 \frac{1}{q(x_i \mid x_{<i})} + 2,
$$
:eqlabel:`eq_mdl-arith-bound`

这意味着消息被编码成它在模型下的总惊异度，再加上
至多两个额外比特（在消息长度 $n$ 已知时）。取整现在
对整条消息发生一次，而不是每个符号一次。此外，
不同长度 $n$ 消息的码字标识互不相交的消息区间内部的二进区间，
因此由 Kraft 证明的前半部分，
它们构成消息上的前缀码。于是熵下界
对整条消息同样适用，正如它对单个符号适用：无论我们选择什么
模型，期望码长都不能落到
消息的熵以下。

让我们在 `aaaaaaaaba` 上运行这一区间收窄过程，并把它的长度
与逐符号的 Shannon 码比较。下面的单元跟踪
区间，抽出二进制码字，核验它的二进
区间装进最终区间，并印出两个比特计数。

```{.python .input #mdl-information-theory-from-symbol-codes-to-arithmetic-coding}
msg = 'aaaaaaaaba'                    # nine a's, one b
q = {'a': 0.9, 'b': 0.1}              # an i.i.d. model of the source

lo, hi = 0.0, 1.0
for ch in msg:                        # keep the observed symbol's slice
    width = hi - lo
    if ch == 'a':                     # 'a' owns the left 90% of the interval
        hi = lo + width * q['a']
    else:                             # 'b' owns the right 10%
        lo = lo + width * q['a']

ell = math.ceil(-math.log2(hi - lo)) + 1      # codeword length
m = math.ceil(lo * 2 ** ell)                  # first multiple of 2^-ell >= lo
assert lo <= m / 2 ** ell and (m + 1) / 2 ** ell <= hi
surprisal = -math.log2(math.prod(q[ch] for ch in msg))
shannon_bits = sum(math.ceil(math.log2(1 / q[ch])) for ch in msg)
print(f'final interval [{lo:.4f}, {hi:.4f}), width {hi - lo:.4f}')
print(f'surprisal {surprisal:.2f} bits, codeword {m:0{ell}b} ({ell} bits)')
print(f'symbol-by-symbol Shannon code: {shannon_bits} bits')
```

最终宽度 $0.0387$ 与乘积 $0.9^9 \cdot 0.1$ 相符，
正如预期。该消息有 $4.69$ 比特的惊异度，算术编码
把它存成 $6$ 比特（`011001`），而逐符号的 Shannon 码
需要 $13$ 比特，因为它在九个便宜的
`a` 上各花费整整一比特。因为这条特定字符串具有信源的平均组成
（九个 `a` 与一个 `b`），它的惊异度等于 $10\, H_2(0.9, 0.1) = 4.69$
比特；含两个 `b` 的消息会需要更多比特。

朴素的浮点收窄只对短消息有效。由于
宽度每一步缩小因子 $q$，大约一百个
符号之后，两个端点在双精度浮点数的 $53$ 比特
尾数（significand）之内变得无法区分
（习题 :exref:`ex_mdl-information-theory-exact-arithmetic-coding`）。
实用的算术编码器用定宽整数算术解决这一点，
并在两个端点对前导比特达成一致时立刻把它们发出，使
工作区间始终重缩放回满精度
:cite:`Witten.Neal.Cleary.1987`。有了重缩放，消息可以
任意长，并且两比特开销按符号消失：一段 $n$ 个符号的文本
以 $n$ 倍于模型以比特计的平均对数损失来存储。

### 作为压缩器的语言模型（A Language Model as a Compressor）
:label:`subsec_mdl-lm-compressor`

算术编码里没有任何地方假定符号独立。任何
条件模型 $q(\cdot \mid x_{<i})$ 都可以驱动区间收窄，
只要编码器与解码器在有限精度下逐比特算出相同的下一符号
概率。把一个自回归（autoregressive）
语言模型与算术编码器配对，你就得到一个做无损压缩（lossless compression）的压缩器：给定共享的分词器（tokenizer）、模型与编码器，任何文档
都压成它在模型下的总惊异度加上至多两比特。（
实用的文件格式会加上少量成帧开销，并且若模型本身
事先固定，双方必须已经拥有它。）

边学边用的最简单模型是计数模型。一个
*自适应 $m$ 阶模型*（adaptive order-$m$ model）根据紧挨在它前面的 $m$ 个字符预测每一个字符，
即它的*上下文*（context） $s$，使用

$$
q(x \mid s) = \frac{c(s, x) + \tfrac12}{c(s) + \tfrac{k}{2}},
$$

其中 $c(s, x)$ 计数到目前为止 $x$ 跟在 $s$ 后面的次数，
$c(s) = \sum_x c(s, x)$ 是上下文 $s$ 的总计数，$k$ 是
字母表大小。给每一个计数加上 $\tfrac12$ 保证没有任何
字符得到零概率（那会花费无穷多
比特）。关键是，模型在编码每一个字符*之后*更新计数。
因为解码器对它已经恢复的字符做同样的更新，
编码器与解码器保持同步，
并且从不需要传输任何模型参数（parameter）。

让我们在《时间机器》上测试这个压缩器。第一个单元下载
并把文本清洗到小写字母与空格，然后定义一个
函数，计算自适应码长，单位是每个字符的比特。

```{.python .input #mdl-coding-compression-a-language-model-as-a-compressor-1}
fname = d2l.download(d2l.DATA_URL + 'timemachine.txt',
                     sha1_hash='090b5e7e70c295757f55df93cb0a180b9691891a')
with open(fname) as f:
    text = re.sub('[^A-Za-z]+', ' ', f.read()).lower()   # 26 letters, space

def adaptive_bits(text, m, k):
    """Bits per character of the adaptive order-m model with half counts."""
    counts, totals, bits = {}, {}, 0.0
    for i, ch in enumerate(text):
        s = text[max(0, i - m):i]                # the context
        c = counts.setdefault(s, {})
        bits -= math.log2((c.get(ch, 0) + 0.5) / (totals.get(s, 0) + k / 2))
        c[ch] = c.get(ch, 0) + 1                 # learn after coding
        totals[s] = totals.get(s, 0) + 1
    return bits / len(text)
```

接下来我们评价长度从零到四的上下文，并把它们
与最高压缩级别的 `zlib` 比较。更长的上下文一旦计数被填满就预测得更好，
但它们也有多得多的计数
要学；输出显示这一权衡在哪里翻转。

```{.python .input #mdl-coding-compression-a-language-model-as-a-compressor-2}
k, n = len(set(text)), len(text)
freq = [text.count(ch) / n for ch in set(text)]
h_freq = -sum(f * math.log2(f) for f in freq)
print(f'{n} characters over {k} symbols, letter-frequency entropy '
      f'{h_freq:.3f} bits')
bits = [adaptive_bits(text, m, k) for m in range(5)]
for m, b in enumerate(bits):
    print(f'order {m}: {b:.2f} bits/char = {b * math.log(2):.2f} '
          f'nats/char, perplexity 2^bits = {2 ** b:.2f}')
print(f'zlib -9: {8 * len(zlib.compress(text.encode(), 9)) / n:.2f} bits/char')
print(f'order 0 minus the letter-frequency entropy: {bits[0] - h_freq:.4f} '
      f'bits/char, {(bits[0] - h_freq) * n:.0f} bits in all')
```

加上上下文把码长从无上下文时的每个字符 $4.08$ 比特
降到三个字符上下文时的每个字符 $2.55$ 比特，
胜过 `zlib` 的 $2.84$。然而加上第四个字符会把
增益逆转：四阶模型回升到每个字符 $2.78$ 比特。它的
$27^4 \approx 530{,}000$ 个可能上下文中，大多数在小说里出现得太少，
模型学不到它们的下一字符概率，而那些计数预热期间花费的每一个
额外比特都直接进入文件。

相比之下，完全没有上下文时几乎没有什么可学。
输出的第一行报告小说经验字母频率的熵，
每个字符 $4.078$ 比特，这是一个无上下文编码器若事先知道那些频率
所能达到的速率。零阶模型从零开始，
最后一行度量学习它们的确切代价：
每个字符仅 $0.0011$ 比特，或整本书 $183$ 比特。
学习 $26$ 个字母频率很便宜；学习五十万个上下文
则不然。（我们将在
:numref:`subsec_mdl-perplexity` 回到奈特与困惑度两列。）

自适应模型避免发送参数，代价是在文件开头学习期间预测得差。
预训练（pretrained）模型采取
相反的权衡：只要它的权重（weight）已经共享过一次，它从第一个字节起就能很好地压缩每一份文件。
:citet:`Deletang.Ruoss.Duquenne.ea.2023` 用一个
700 亿参数的语言模型展示这一权衡。用它的
下一词元（token）概率驱动算术编码器，把 ImageNet 图像块压到
原始大小的 $43.4\%$（相比 PNG 的 $58.5\%$），并把 LibriSpeech 音频压到
$16.4\%$（相比 FLAC 的 $30.3\%$）。那些数字不含模型
本身：按每个参数两字节计，权重占 $140$ GB，而每个数据集
占 $1$ GB，一旦计入模型大小，它就不再
胜过标准编解码器。

### 最小描述长度（Minimum Description Length）
:label:`subsec_mdl-mdl`

在我们的《时间机器》实验里，每一个自适应模型都为边走边学
计数付了代价。去掉这笔费用，排名完全翻转：
若我们先从整部小说收集计数，再用那些计数给同一部
小说打分，四阶胜过三阶，五阶胜过
四阶，如此下去，因为更大的查找表可以直接记住文本
（习题 :exref:`ex_mdl-information-theory-adaptive-compression`）。若只按
事后拟合数据的好坏来评判，更丰富的模型从不
落败。然而一个尚未拥有该模型的接收方，必须先被
送来它的描述。*最小描述长度*（minimum description length, MDL）原则
通过选择使模型与数据合在一起的总
码长最小的模型 $\mathcal{M}$ 来解决这一点：

$$
\hat{\mathcal{M}}
=\mathop{\mathrm{argmin}}_{\mathcal{M}}
\bigl[L(\mathcal{M})+L(\mathcal{D}\mid \mathcal{M})\bigr],
$$
:eqlabel:`eq_mdl-mdl`

其中 $L(\mathcal{M})$ 是指定该模型所需的比特数，
而 $L(\mathcal{D}\mid\mathcal{M})$ 是数据
$\mathcal{D}$ 在该模型下的对数损失，由前面的小节，它就是以比特计的码长。在 MDL 下，更精细的模型仅当
它在数据上节省的比特多于描述它的代价时才被偏好。在这个意义上，MDL 是以比特量化的奥卡姆剃刀（Occam's razor）。此外，
当模型描述来自一个先验分布，经由
$L(\mathcal{M}) = -\log_2 P(\mathcal{M})$ 时，最小化该和就是
最小化负对数先验减去对数似然（log-likelihood），因此 MDL 与
最大后验估计（maximum a posteriori estimation）重合（:numref:`subsec_mdl-map`）。

一个简单的抛硬币例子把两项都具体化。假设
$n = 1{,}000$ 次抛掷产生 $600$ 次正面。公平硬币假设
$\mathcal{M}_0$ 没有参数要传输，并以 $1$ 比特编码每一次抛掷，
给出 $L(\mathcal{D} \mid \mathcal{M}_0) = 1{,}000$ 比特。
有偏硬币假设 $\mathcal{M}_1$ 必须先传输它的偏置（bias）
$\theta$，这需要选择一个有限精度。因为 $n$ 次抛掷中正面的样本比例
在 $1/\sqrt{n}$ 的尺度上波动，
发送比 $1/\sqrt{n}$ 更细的 $\theta$ 数字，是在浪费比特去描述
采样噪声
（习题 :exref:`ex_mdl-information-theory-two-part-coin`）。$(0, 1)$ 上间距为
$1/\sqrt{n}$ 的网格有 $\sqrt{n}$ 个点，因此指出
最近的网格点花费
$L(\mathcal{M}_1) = \log_2 \sqrt{n} = \tfrac12 \log_2 1{,}000 \approx 5$
比特。给定 $\theta$，数据花费
$L(\mathcal{D} \mid \mathcal{M}_1) \approx 1{,}000\, H_2(0.6, 0.4) = 971$
比特，总计 $976 < 1{,}000$ 比特。因此 MDL 选择有偏
硬币：在参数上花费 $5$ 比特，在数据上节省 $29$ 比特。倘若
我们只观察到 $520$ 次正面，数据节省将只有 $1.2$
比特，少于 $5$ 比特的参数代价，MDL 会保留公平硬币。
以这种方式对每一个实参数收取 $\tfrac12 \log_2 n$ 比特，
称为*贝叶斯信息准则*（Bayesian information criterion）。

事实上，我们的《时间机器》实验已经在应用 MDL。
自适应码长是数据的一份有效完整描述，
学习模型的代价直接折进比特流。对
零阶模型，那份学习代价很小：对 $26$ 个自由字母
频率各收取
$\tfrac12 \log_2 n \approx 8.7$ 比特，预言大约 $226$ 比特，与我们实际观察到的 $183$ 比特
相当接近（该准则只保留领先的渐近
项）。对四阶模型，为每一个观察到的上下文学习一个单独分布，
花费的比特多于第四个上下文字符所节省的，
因此自适应码长自动偏好三阶。

注意，朴素的参数计数在这里会严重偏离。
四阶模型形式上有 $27^4 \cdot 26 \approx 14$ 百万个自由
频率；按每个 $8.7$ 比特计，贝叶斯信息准则会
对一部未压缩、按每个字符八比特只占 $1.4$
百万比特的小说，评估 $120$ 百万比特的惩罚。参数计数的
渐近假定数据远多于参数。实际上，那些
四字符上下文中的大多数从未出现，自适应码对它们不收取任何
费用。每当一个模型的参数多于数据，包括现代
神经网络（neural network），自适应码长就是仍然有意义的
描述长度（description length）。

## 熵率与典型序列（Entropy Rate and Typical Sequences）

到目前为止，我们把模型当作给定，并度量它的
码长。现在我们把问题反过来：对一个有记忆的信源，
*最好可能*模型的码可以短到什么程度？

### 熵率（The Entropy Rate）
:label:`subsec_mdl-entropy-rate`

对独立符号，基本的压缩地板是
单符号熵。然而真实文本充满依赖：`q` 之后
来 `u`，`th` 之后来 `e` 或 `a` 远比来 `z` 更常见。为
分析有记忆的信源，假设序列 $X_1, X_2, \ldots$ 是
*平稳的*（stationary），意思是任何一块符号的联合分布（joint distribution）
在时间平移下不变。

我们借助
:numref:`subsec_mdl-joint-conditional-entropy` 引入的联合熵与条件熵。本节余下部分，
$H$ 表示随机变量（random variable）以比特计的熵，而
$H_2(p_1, \ldots, p_k)$ 继续表示一个显式概率向量的二元熵。联合熵 $H(X_1, \ldots, X_n)$ 把
整个 $n$ 符号块当作单个随机变量，而
条件熵
$H(X_n \mid X_{<n}) = \mathbb{E}\big[-\log_2 p(X_n \mid X_{<n})\big]$
度量最好可能的下一符号预测器的期望对数损失，
即真实信源本身。反复应用链式法则（chain rule）
$H(X, Y) = H(X) + H(Y \mid X)$，把块熵拆成
条件熵之和，
$H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_{<i})$。信源的*熵率*（entropy rate）
是极限条件熵，或等价地，长块每个符号的极限熵：

$$
H_{\textrm{rate}} = \lim_{n \to \infty} \frac{1}{n} H(X_1, \ldots, X_n)
= \lim_{n \to \infty} H(X_n \mid X_{<n}).
$$
:eqlabel:`eq_mdl-entropy_rate`

因为块熵是 $n$ 个条件熵之和，
第一个表达式是第二个表达式中出现极限的那些项的滑动平均。对任何平稳信源，两个极限都存在且重合，并且
$\tfrac1n H(X_1, \ldots, X_n)$ 单调下降趋向
$H_{\textrm{rate}}$ :cite:`Cover.Thomas.1999`，这些事实我们当作已知。
直觉很直接：取条件从不增加熵
（:numref:`sec_mdl-information_theory`），因此每多一个符号的
上下文只能减少下一符号的不确定性，而非增序列的滑动平均
本身也非增。当符号
独立同分布（independent and identically distributed, i.i.d.）时，两个极限都立刻化为
$H(X_1)$。

一条两状态马尔可夫链（Markov chain）显示记忆能把地板压低多少。
假设该链发出 `a` 或 `b`，以概率 $0.9$ 停留在当前符号，
以概率 $0.1$ 切换。由对称性，两个
符号出现得同样频繁，因此单独看一个符号有
熵 $H(X_1) = 1$ 比特。然而给定前一个符号，下一个
符号表现得像一枚切换概率为 $0.1$ 的有偏硬币，因此
$H(X_n \mid X_{n-1}) = H_2(0.9, 0.1) = 0.47$ 比特，再往回看
不再增加新信息。单凭记忆就把基本地板从每个符号 $1$
比特砍到 $0.47$
（习题 :exref:`ex_mdl-coding-compression-markov-entropy-rate` 分析
一般的非对称两状态链）。

对任何平稳信源，任何唯一可译码都不能平均少于
每个符号 $H_{\textrm{rate}}$ 比特。事实上，任何 $n$ 符号块的码都是
$n$ 符号块字母表上的符号码；由
熵界（经 McMillan 定理推广到唯一可译码），
它必须每个块至少花费 $H(X_1, \ldots, X_n)$ 比特，并且
单调性保证 $H(X_1, \ldots, X_n) \geq n H_{\textrm{rate}}$。

同样重要的是，这一地板可以达到。由信源真实条件概率驱动的算术编码器，
按 :eqref:`eq_mdl-arith-bound` 花费严格少于
消息的惊异度加上两比特。由于
$n$ 符号块在其自身分布下的期望惊异度是
$H(X_1, \ldots, X_n)$，该编码器平均少于
每个符号 $\tfrac1n H(X_1, \ldots, X_n) + \tfrac2n$ 比特，当 $n$ 增长时它收敛到
$H_{\textrm{rate}}$。

在一个经典实验里，Shannon 请人们猜测印刷英语的下一个字母，
并得出结论：它的熵率大约落在每个字符
$0.6$ 到 $1.3$ 比特之间 :cite:`Shannon.1951`，远低于
均匀随机字母与空格所需的
$\log_2 27 = 4.75$ 比特。
注意，任何能工作的压缩器都建立熵率的一个*上*界：我们三阶计数模型的每个字符 $2.55$ 比特是
这样一个上界，而没有任何压缩器能证明一个下界。
回到章引言，一个每个字符损失 $1.2$ 奈特的语言模型达到每个字符 $1.73$ 比特，远低于我们
计数模型的 $2.55$，但仍高于 Shannon 范围的顶端。

今天最好的上界来自大语言模型。驱动一个
算术编码器，:citet:`Deletang.Ruoss.Duquenne.ea.2023` 的模型
把 Wikipedia 文本压到每字节不到一比特，落在 Shannon 的
范围之内。在我们把它读成英语的熵率之前，有三点保留：
模型大小未被计入，部分测试文本可能
在训练（training）中见过，并且 Wikipedia 标记的一个字节并不是 Shannon 的 $27$ 字母字母表里的一个符号。真实速率落在这些
界之下何处，无人知晓。

### 典型序列（Typical Sequences）
:label:`subsec_mdl-aep`

到目前为止我们界定的是*平均*码长。一条很长的
消息看起来是什么样，实际存在多少条可能的消息？回答
这一点从第二个角度照亮熵，把它当作计数可能消息之集的一个指数。本节其余部分没有任何内容依赖这一
小节，因此第一遍阅读时可以跳过。为使数字
具体，考虑独立的二元符号，它们以概率 $0.3$ 等于 $1$，
消息长度为 $n = 200$。

最可能的单条消息是全零，概率为
$0.7^{200} = 2^{-103}$。含 $60$ 个一、即期望计数的消息，概率为
$0.3^{60}\, 0.7^{140} = 2^{-176.3}$，等于 $2^{-nH}$，
其中 $H = H_2(0.3, 0.7) = 0.881$ 比特；这样的消息有
$\binom{200}{60} = 2^{172.2}$ 条。与此同时，字符串总数
在 $100$ 个一时达到峰值，有 $2^{195.9}$ 条字符串，但每一条的
概率是 $2^{-225}$，因此它们合在一起只携带
总概率质量的 $2^{-29}$。大多数消息都不太可能，而最可能的
消息并不具有代表性。

用 $x_{1:n}$ 表示序列 $x_1, \ldots, x_n$。因为符号
独立，每个符号的惊异度是独立同分布随机变量的样本均值，
每一个的期望都是 $H = H_2(P)$。由大数定律（law of large numbers），
该样本均值依概率收敛到它的期望：

$$
-\frac{1}{n}\log_2 P(X_{1:n})
=\frac{1}{n}\sum_{i=1}^n -\log_2 p(X_i)
\xrightarrow{P} H.
$$
:eqlabel:`eq_mdl-aep`

因此对任何固定容差 $\delta > 0$，一条长消息的
惊异度以趋近于一的概率落在 $nH$ 比特的 $n\delta$ 之内。
这一现象就是*渐近均分性*（asymptotic equipartition property, AEP），它所捕获的
消息构成容差 $\delta$ 下的*典型集*（typical set）：

$$
A_\delta = \Big\{x_{1:n} :\ \Big|-\frac1n \log_2 P(x_{1:n}) - H\Big| < \delta\Big\}.
$$
:eqlabel:`eq_mdl-typical-set`

**命题（AEP）。** *设 $X_1, \ldots, X_n$ 是从有限字母表上的分布 $P$ 独立抽出的样本，二元熵为 $H$，并设
$\delta > 0$。则：(i) 当 $n \to \infty$ 时 $P(A_\delta) \to 1$；(ii) 每一个
$x_{1:n} \in A_\delta$ 满足
$2^{-n(H+\delta)} < P(x_{1:n}) < 2^{-n(H-\delta)}$；以及 (iii)
$|A_\delta| \leq 2^{n(H+\delta)}$，而当
$P(A_\delta) \geq 1-\eta$ 时
$|A_\delta| \geq (1-\eta)\,2^{n(H-\delta)}$。*

**证明。** 第 (i) 部分由 :eqref:`eq_mdl-aep` 立刻得到，第 (ii) 部分
只是把 $A_\delta$ 的定义不等式取指数。对第 (iii) 部分，
把 (ii) 中的界对 $A_\delta$ 的全部成员求和，得到
$1 \geq P(A_\delta) > |A_\delta|\, 2^{-n(H+\delta)}$ 以及
$1 - \eta \leq P(A_\delta) < |A_\delta|\, 2^{-n(H-\delta)}$，由此
两个大小界直接得出。$\blacksquare$

因此在指数尺度上，几乎全部概率质量集中在
大约 $2^{nH}$ 条典型序列（typical sequence）上，每一条以大约
$2^{-nH}$ 的概率出现。记住“大约”藏着一个因子 $2^{\pm n\delta}$，
在有限长度上这并不小：对 $n = 200$ 与 $\delta = 0.1$，
那份松弛是 $2^{20}$。

AEP 直接引出 Shannon 的信源编码（source coding）定理
:cite:`Shannon.1948,Cover.Thomas.1999`。为压缩，给
$A_\delta$ 中的每一条序列分配一个长度为 $\lceil n(H+\delta) \rceil$ 比特的定长索引，
并对任何非典型消息宣布失败。每个
信源符号花费的比特数称为码的*速率*（rate）；这里速率是
$H + \delta$（取整除外），失败概率
$P(A_\delta^c) \to 0$。由于 $\delta > 0$ 可以取得任意小，
每一个高于 $H$ 的速率都可达到。（前置一个标志比特，并对非典型消息回退到未压缩副本，使该码在同一渐近速率下严格无损。）反过来，任何
速率 $R < H$ 的定长码只有 $2^{nR}$ 个码字，因此它最多能
表示一个至多 $2^{nR}$ 条消息的集合 $B$。选取
$\delta < H - R$，我们得到

$$
P(B) \leq P(B \cap A_\delta) + P(A_\delta^c)
< 2^{nR}\, 2^{-n(H-\delta)} + P(A_\delta^c) \to 0.
$$

因此每一个以低于 $H$ 的速率工作的定长码都以
趋于一的概率失败。同一定理对平稳遍历（ergodic）
信源成立，只需把 $H$ 换成 $H_{\textrm{rate}}$，这一推广我们不加证明地承认
:cite:`Cover.Thomas.1999`。

对我们的伯努利（Bernoulli）信源，我们可以*精确*计数典型集，因为含相同个数 $j$ 个一的所有
消息共享同一概率。
下面的单元按 $j$ 把全部 $2^{200}$ 条二元字符串分组，对满足
$\delta = 0.1$ 典型性条件的组求和计数与
概率，并把得到的大小与基准
$2^{nH} = 2^{176.3}$ 比较。

```{.python .input #mdl-information-theory-typical-sequences-and-the-source-coding-theorem}
n, p, delta = 200, 0.3, 0.1
j = np.arange(n + 1)                                 # number of ones
log_fact = np.concatenate([[0.0], np.cumsum(np.log(np.arange(1, n + 1)))])
log2_count = (log_fact[n] - log_fact[j] - log_fact[n - j]) / np.log(2)
bits_per_symbol = -(j * np.log2(p) + (n - j) * np.log2(1 - p)) / n
log2_prob_j = log2_count - n * bits_per_symbol       # log2 P(j ones)
h = -(p * np.log2(p) + (1 - p) * np.log2(1 - p))
typical = np.abs(bits_per_symbol - h) < delta
log2_size = np.logaddexp2.reduce(log2_count[typical])
prob = (2 ** log2_prob_j[typical]).sum()
print(f'H = {h:.3f} bits/symbol, nH = {n * h:.1f} bits')
print(f'typical: 2^{log2_size:.1f} of 2^{n} strings, '
      f'{j[typical].min()} <= j <= {j[typical].max()}')
print(f'probability they carry: {prob:.4f}')
print(f'bounds: {prob:.3f} * 2^{n * (h - delta):.1f} <= |A| '
      f'<= 2^{n * (h + delta):.1f}')
```

$2^{188.8}$ 条典型字符串，即含 $44$ 到 $76$
个一的那些，只占全部二元字符串的 $2^{11}$ 分之一，然而它们合在一起
携带概率 $0.989$。它们的计数超过 $2^{nH}$ 数千倍，
因为 $\delta = 0.1$ 允许最多 $76$ 个一的字符串，而这些远比
$60$ 附近的那些更多；尽管如此，大小仍舒适地
落在命题的界 $0.989 \cdot 2^{156.3}$ 与
$2^{196.3}$ 之内。让我们把概率与字符串份额都画成 $j$ 的函数，
看它们分离得有多干净。

```{.python .input #mdl-coding-compression-typical-sequences-1}
d2l.plot(j, [log2_prob_j, log2_count - n], 'j (number of ones)', 'log2',
         legend=['probability', 'fraction of strings'],
         ylim=[-60, 0])
```

两条曲线的峰值相距很远。概率质量在 $j = 60$ 处达到峰值，那里
字符串只占全部可能性的 $2^{-28}$ 份额；
字符串计数在 $j = 100$ 处达到峰值，那里它们的合概率
只有 $2^{-29}$。最可能的单条字符串（$j = 0$，全零）概率为
$2^{-103}$，完全掉出图外。典型
序列既不是最可能的字符串，也不是数量最多的那些；
它们生活在计数与单条
概率之积最大的那条窄带里。

典型集是证明的有力工具，尽管作为实用
编码器很笨拙。直接给它编索引，对每一条典型字符串花费 $189$ 比特，比
$nH = 176.3$ 多 $13$
比特，并且大约每一百条消息失败一次。相比之下，用真实模型的算术编码严格无损，
并且按 :eqref:`eq_mdl-arith-bound` 平均低于 $nH + 2 = 178.3$ 比特。
典型集给我们的是几何直觉：一条长消息几乎
必然反映信源的真实组成，并且大约 $2^{nH}$
条消息共享那一组成。

## 困惑度（Perplexity）

实践中，语言模型很少把性能报告成文件
大小。相反，它们在留出文本上报告一个数，*困惑度*，
它不过是本节的码长换了一种
单位。

### 作为分支因子的困惑度（Perplexity as a Branching Factor）
:label:`subsec_mdl-perplexity`

给定一段 $n$ 个词元的文本，以及一个赋予下一词元概率
$q(\cdot \mid x_{<i})$ 的模型，以奈特计的每个词元平均对数损失及其
指数，即*困惑度* :cite:`Jelinek.Mercer.Bahl.ea.1977`，
定义为

$$
\textrm{CE} = -\frac{1}{n}\sum_{i=1}^n \log q(x_i \mid x_{<i}),
\qquad
\textrm{PPL} = \exp(\textrm{CE})
= \Big(\prod_{i=1}^n q(x_i \mid x_{<i})\Big)^{-1/n}.
$$
:eqlabel:`eq_mdl-perplexity-def`

不写分布自变量时，$\textrm{CE}$ 表示模型
在这一特定文本上的经验损失；它对从信源抽出的文本的期望
是信源与模型之间的交叉熵。第二个
表达式表明，困惑度是分给观测词元的
概率的几何平均（geometric mean）的倒数。如
:numref:`subsec_perplexity` 所引入，困惑度有一个直接解释，即
*有效分支因子*（effective branching factor）：一个每一步都把概率
均匀铺在 $k$ 个词元上的模型，困惑度为 $k$，而
确定性序列上的完美预测器困惑度为 $1$。

:numref:`subsec_mdl-lm-compressor` 里《时间机器》的结果
在字符级文本上把这一点具体化。一个完全不知情的模型会在全部 $27$ 个符号里均匀猜测，给出困惑度 $27$。
只学习字母频率就把困惑度砍到 $16.91$（大约
每个字符 $17$ 个等可能选择），而使用三个字符的
上下文把它降到 $5.84$：平均而言，模型对下一个字符的不确定程度，大约相当于你对一枚六面骰子的一次投掷。注意我们的代码把困惑度算成 $2$ 的每个字符比特次幂，
而 :eqref:`eq_mdl-perplexity-def` 用 $e$ 的
每个字符奈特次幂；两者给出同一个数，因为对任何对数底 $b$
都有 $\textrm{PPL} = b^{\textrm{CE}_b}$
（习题 :exref:`ex_mdl-information-theory-show-that-perplexity-does`）。

### 困惑度地板（The Perplexity Floor）

正如码长不能落到熵率以下，困惑度也有一个
基本地板：对平稳信源，期望困惑度至少是
$2^{H_{\textrm{rate}}}$。因为 $\textrm{CE}$ 以奈特度量，
而 :eqref:`eq_mdl-entropy_rate` 里的 $H_{\textrm{rate}}$ 以
比特度量，因子 $\ln 2$ 在两者之间转换。

**命题（困惑度地板）。** *设 $X_1, \ldots, X_n$ 从平稳信源抽出，设 $q$ 是任何模型，并设 $\textrm{CE}$ 与
$\textrm{PPL}$ 是这段文本在 $q$ 下的经验损失与困惑度
:eqref:`eq_mdl-perplexity-def`。则*

$$
\mathbb{E}[\textrm{CE}] \geq H_{\textrm{rate}} \ln 2,
\qquad
\mathbb{E}[\textrm{PPL}] = \mathbb{E}\big[e^{\textrm{CE}}\big] \geq 2^{H_{\textrm{rate}}}.
$$
:eqlabel:`eq_mdl-ppl-floor`

**证明。** 固定任何前缀 $x_{<i}$。给定 $x_{<i}$ 时模型的期望下一词元损失
是真实条件
分布 $p(\cdot \mid x_{<i})$ 与 $q(\cdot \mid x_{<i})$ 之间的交叉熵，由
Gibbs 不等式，它至少是信源的条件熵。
对前缀平均得到
$\mathbb{E}[-\log q(X_i \mid X_{<i})] \geq \mathbb{E}[-\log p(X_i \mid
X_{<i})]$。因为序列的对数概率分解为
$\log p(x_{1:n}) = \sum_i \log p(x_i \mid x_{<i})$，对 $i$ 求和并
除以 $n$ 得到
$\mathbb{E}[\textrm{CE}] \geq \tfrac{\ln 2}{n} H(X_1, \ldots, X_n) \geq
H_{\textrm{rate}} \ln 2$，其中第二个不等式来自
每个符号的块熵单调下降。最后，由于 $e^x$
凸，Jensen 不等式（Jensen's inequality）给出
$\mathbb{E}[e^{\textrm{CE}}] \geq e^{\mathbb{E}[\textrm{CE}]}
\geq 2^{H_{\textrm{rate}}}$。$\blacksquare$

简言之，没有任何模型能在平均上比信源固有
随机性所允许的更不困惑。为得到尺度感，假设一段文本
的熵率是每个字符一比特，这是 Shannon 对英语
范围之内的一个值。那么任何字符级模型都不能胜过期望
困惑度 $2$，即每个字母一次公平抛硬币，而我们三阶
计数模型的 $5.84$ 会远高于地板。对真实文本，
地板与熵率本身一样不确定，我们只通过
上界知道它。

仔细注意，命题界定的是一个*期望*；
单独一段短文本的困惑度很容易跌到地板以下。再次考虑
我们以概率 $0.9$ 发出 `a` 的信源，其地板是
$2^H = 1.38$。即使在真实模型下，一条十符号字符串只要完全不含 `b`，
得分就会低于
$1.38$，而这以概率
$0.9^{10} = 35\%$ 发生。即使对来自该信源的一段长文本，困惑度
仍有近一半时间落到 $2^H$ 以下，尽管差距
随长度增长而消失。更
一般地，对由真实模型打分的遍历信源，单独一段长文本的困惑度
当 $n \to \infty$ 时收敛到 $2^{H_{\textrm{rate}}}$，这一事实我们承认。

### 跨分词器的困惑度（Perplexity across Tokenizers）

因为困惑度按词元平均，它的值直接依赖
分词器，因此两个模型只有在共享同一分词器时才能用原始困惑度比较。
:numref:`subsec_bits-per-byte` 在三种分词器上展示
这一陷阱，并通过把总
惊异度除以文本中的字节数来解决它。用本节的语言，
那一补救只是把困惑度换回
每单位原始文本的码长。一段 $n_{\textrm{char}}$ 个字符、分成
$n_{\textrm{tok}}$ 个词元的文本，总码长为
$n_{\textrm{tok}} \log_2 \textrm{PPL}$ 比特，给出

$$
\textrm{bpc} = \frac{n_{\textrm{tok}}}{n_{\textrm{char}}}\, \log_2 \textrm{PPL},
$$
:eqlabel:`eq_mdl-bpc`

其中分母只依赖文本本身。当每一个
字符是一个字节时，如我们的 27 符号文本，每字符比特与正文所用的每字节比特（bits per byte）
相同。

本节的每一个量，从码长到困惑度，都依赖
一个关键要求：编码器与解码器都必须能对每一个符号求值
模型概率 $q(x_i \mid x_{<i})$。当两个
分布只能通过样本（sample）接近时，例如把
生成模型（generative model）的输出与真实数据比较，就不存在这样的码。
:numref:`sec_mdl-divergences-distances` 与
:numref:`sec_mdl-test-functions-transport` 发展了在我们只有样本可用时比较
分布的方法。

## 小结

一旦配上合适的码，模型的对数损失就是文件大小。任何逐符号的前缀码都必须把每一个码字取整到整
比特，把它的最优期望长度放在 $H_2(P)$ 与
$H_2(P) + 1$ 比特之间。算术编码通过每条消息只取整一次，去掉那笔每个符号的代价：由任何下一符号模型驱动，包括
自回归语言模型，它把一条序列压成其总
惊异度加上至多两比特。在失配模型 $Q$ 下，期望
码长是交叉熵 $\textrm{CE}_2(P, Q)$，而 KL
散度度量用 $Q$ 代替 $P$ 的开销。在
《时间机器》上，一个自适应三阶计数模型把
文本压到每个字符 $2.55$ 比特并胜过 `zlib`，而四阶
更差，因为学习其更稀有上下文所花费的比特超过
多一个字符所节省的，这说明了最小描述长度原则。
对有记忆的平稳信源，任何唯一可译码都不能平均
少于熵率 $H_{\textrm{rate}}$ 的每个符号比特。最后，
困惑度不过是这一码长取指数：它充当
有效分支因子，服从期望下界
$2^{H_{\textrm{rate}}}$，并且只有在换回每字符比特或每字节比特之后，才能跨不同分词器比较。

## 练习

1. **McMillan 定理。** 一个码是唯一可译的，如果码字的每一种
   拼接都只能以一种方式解析。
    1. 证明码 $\{0, 01, 011\}$ 是唯一可译的但不是
       无前缀的，并检查它满足 Kraft 不等式。
    1. 证明每一个唯一可译码都满足 Kraft
       不等式 :eqref:`eq_mdl-kraft`。提示：把
       $\big(\sum_i 2^{-\ell_i}\big)^m$ 展开成对全部 $m$ 个
       码字的字符串的 $2^{-(\textrm{total length})}$ 之和，并按它们的总长度 $L$ 把字符串
       分组，其中 $m \leq L \leq m \ell_{\max}$。
       唯一可译性允许总长度为
       $L$ 的字符串至多 $2^L$ 条，因此该和至多为 $m \ell_{\max}$。取 $m$ 次根并令
       $m \to \infty$。
   :exlabel:`ex_mdl-coding-compression-mcmillan`

1. **Huffman 码。** Huffman 编码的算法 :cite:`Huffman.1952` 通过反复把两个概率最小的符号合并成
   一个概率为它们之和的符号，然后把 $0$ 与 $1$
   分给每一次合并的两个成员，来构造
   前缀码。
    1. 在 $P = (0.6, 0.3, 0.1)$ 与 $(0.4, 0.3, 0.2, 0.1)$ 上运行它。报告
       每一个码的码字长度与期望长度，并与
       Shannon 码及 $H_2$ 并列。
    1. 证明 Huffman 码在所有
       前缀码中具有最小期望长度。先证明在最优码中 $p_i > p_j$ 蕴含
       $\ell_i \leq \ell_j$，并且两个最长码字长度
       相同，并且可以取为树中的兄弟。然后证明
       合并两个概率最小的符号 $i, j$ 把
       问题减少一个符号，并且
       $\mathbb{E}[\ell] = \mathbb{E}[\ell'] + p_i + p_j$，其中 $\ell'$
       是合并后码的长度。用归纳法得出结论。
       提示：交换两个码字并比较期望长度。
    1. 对以概率 $0.9$ 发出 `a` 的信源，
       证明每一个符号码每个符号至少花费一比特。然后
       把符号的*对*当作四符号信源，用 Huffman 的
       算法编码，并核验正文的每个原始符号 $0.645$ 比特。对
       三元组做同样的事。每一种情形下相对熵的松弛与界 $1/n$ 相比如何？
    1. 考虑长度为
       $1, 2, \ldots, k-1, k-1$ 的线性猜测码。把概率排序，
       $p_1 \geq \cdots \geq p_k$，并证明只要对每一个
       $i$ 有 $p_i \geq \sum_{j > i} p_j$，Huffman 的算法就能
       返回这些长度，从而线性猜测此时是最优前缀码。
       信源 $(0.4, 0.3, 0.2, 0.1)$ 违反该条件。线性
       猜测对它是否最优？
   :exlabel:`ex_mdl-coding-compression-huffman`

1. [code] **精确算术编码。** ●
   :numref:`subsec_mdl-arithmetic-coding` 的区间收窄把 `lo` 与 `hi` 存成
   浮点数。抽取一条 $n = 1000$ 个符号的消息，每一个
   以概率 $0.9$ 为 `a`，否则为 `b`。
    1. 用模型
       $q(\texttt{a}) = 0.9$ 在这条消息上运行浮点收窄。经过多少个符号后 `hi - lo` 首次
       与概率之积相差超过 $0.1\%$，
       又经过多少个符号后它变成零？把两个答案都联系到
       双精度数的 $53$ 比特尾数。
    1. 用精确有理数（`fractions.Fraction`）重复收窄。
       像正文单元那样指出最终区间的一个点，写一个
       重放模型以恢复消息的解码器，并把
       码长与消息的惊异度以及
       $n H_2(0.9, 0.1)$ 比较。
    1. 用失配模型
       $q(\texttt{a}) = 0.7$ 编码同一条消息。把码长的增加与
       $n D_{\textrm{KL}}^{(2)}(P \| Q)$ 比较。为什么这两个数对
       单条消息会不同？
   :exlabel:`ex_mdl-information-theory-exact-arithmetic-coding`

1. [extended] **自适应上下文模型压缩。** ●● 正文的
   `adaptive_bits` 是 :eqref:`eq_mdl-mdl` 意义上的一份完整描述长度，
   学习模型的代价在它里面。
   由 :eqref:`eq_mdl-arith-bound`，由它的
   预测驱动的算术编码器至多多花费两比特。:citet:`Blier.Ollivier.2018`
   用这类预序贯码（prequential code）来度量深度
   网络的描述长度。
    1. 把正文的实验扩展到 $m = 0, 1, \ldots, 8$。对每一个 $m$，
       把自适应码长与计数取自
       整段文本的 $m$ 阶模型的每字符
       交叉熵比较，并与 `zlib` 比较。
    1. 解释为什么自适应码长对 $m$ 有一个极小值，而
       拟合模型的交叉熵持续下降。MDL 选择
       哪一阶？拟合模型的交叉熵漏掉了
       :eqref:`eq_mdl-mdl` 的哪一项？
    1. 设计一个组合若干阶上下文的自适应模型，
       例如当长上下文计数很少时回退到更短的上下文。报告你尝试过的每一个模型的每字符比特表，
       连同 `zlib`，以及一段关于最要紧的设计选择的文字。
   :exlabel:`ex_mdl-information-theory-adaptive-compression`

1. **硬币的两部分码。** ● 一段 $n$ 次硬币
   抛掷的序列 $\mathcal{D}$ 含 $j$ 次正面，且 $\hat\theta = j/n$。假设
   $\mathcal{M}_0$ 是公平硬币：它没有参数要描述，并且
   $L(\mathcal{D} \mid \mathcal{M}_0) = n$ 比特。假设
   $\mathcal{M}_1$ 是偏置为 $\theta$ 的硬币。它的编码器发送
   $(0, 1)$ 中间距为 $\Delta$ 的网格上最靠近 $\hat\theta$ 的点
   $\theta_q$，花费 $L(\mathcal{M}_1) = \log_2(1/\Delta)$ 比特，并且
   解码器知道 $n$ 与 $\Delta$。
    1. 用分解 :eqref:`eq_mdl-ce2-decomp` 证明
       $L(\mathcal{D} \mid \mathcal{M}_1) = n H_2(\hat\theta, 1 - \hat\theta)
       + n D_{\textrm{KL}}^{(2)}(\hat\theta \,\|\, \theta_q)$，其中 KL
       散度是这些
       参数的伯努利分布的 KL 散度。以奈特计，这一 KL 散度到二阶是
       $(\theta_q - \hat\theta)^2 / \big(2\hat\theta(1 - \hat\theta)\big)$。
       推导该展开，并证明 $\mathcal{M}_1$ 的总
       长度 :eqref:`eq_mdl-mdl` 超出
       $n H_2(\hat\theta, 1 - \hat\theta)$ 至多大约
       $\log_2(1/\Delta) + n\Delta^2 /
       \big(8\hat\theta(1 - \hat\theta) \ln 2\big)$ 比特。
    1. 哪个间距 $\Delta$ 使这一界最小？解码器必须在解码 $\theta_q$ 之前知道
       $\Delta$。为什么该码因此不能
       使用那个极小点？证明只依赖 $n$ 的间距 $\Delta = 1/\sqrt{n}$，
       只要 $\hat\theta$ 保持
       远离 $0$ 与 $1$，就给出
       $\tfrac{1}{2}\log_2 n + O(1)$ 比特的超出。
    1. 取 $n = 1000$ 以及近似
       $L(\mathcal{M}_1) + L(\mathcal{D} \mid \mathcal{M}_1) \approx
       n H_2(\hat\theta, 1 - \hat\theta) + \tfrac{1}{2}\log_2 n$ 比特。正文
       表明 $\mathcal{M}_1$ 在 $j = 600$ 时以 $24$ 比特获胜。
       在 $j = 520$ 时哪个假设获胜？$j$ 必须离 $n/2$ 大约多远
       $\mathcal{M}_1$ 才获胜，那相当于公平硬币下 $j$ 的多少个标准差（standard deviation） $\sqrt{n}/2$？
   :exlabel:`ex_mdl-information-theory-two-part-coin`

1. **两状态链的熵率。** $\{\texttt{a},
   \texttt{b}\}$ 上的一条链以概率 $0.1$ 从 `a` 走到 `b`，以概率 $0.3$ 从 `b`
   走到 `a`，并且它从平稳
   分布出发。
    1. 求平稳分布以及以比特计的 $H(X_1)$。
    1. 证明 $H(X_n \mid X_{n-1}) = \sum_s \pi_s H_2(r_s, 1 - r_s)$
       比特，其中 $\pi$ 是平稳分布，$r_s$ 是
       状态 $s$ 的离开概率，并且熵率等于这一
       值。计算它。
    1. 证明 $\tfrac1n H(X_1, \ldots, X_n) = \tfrac1n\big(H(X_1) +
       (n-1) H_{\textrm{rate}}\big)$，并且它下降到
       $H_{\textrm{rate}}$。
    1. 考虑两个极限。当两个离开概率都等于
       $\tfrac12$ 时，该链是独立同分布的，速率为 $1$ 比特。当两个
       离开概率都等于 $r$ 时，当 $r \to 0$ 时速率趋于 $0$，
       而 $H(X_1)$ 保持在 $1$ 比特。$H(X_1)$ 对
       该链压缩得有多好说了什么？
    1. [code] 模拟第一条链的 $10^5$ 步，并用
       正文的 `adaptive_bits` 在阶 $0$、$1$ 与 $2$ 上编码它们。哪些阶
       达到该速率，零阶长度收敛到什么？
   :exlabel:`ex_mdl-coding-compression-markov-entropy-rate`

1. [code] **典型集与高概率集。** ●
   :numref:`subsec_mdl-aep` 的代码把来自伯努利信源、$p = 0.3$、长度为 $n = 200$ 的二元字符串
   宣布为典型，当它每个符号的惊异度
   落在以比特计的熵 $H$ 的 $\delta = 0.1$ 比特之内。它
   找到 $2^{188.8}$ 条典型字符串，落在 AEP
   命题的界
   $0.989 \cdot 2^{156.3} \leq |A_\delta| \leq 2^{196.3}$ 之内，并且远高于 $2^{nH} = 2^{176.3}$。
    1. 哪条字符串最可能？计算它每个符号的惊异度，
       并判定它是否典型。为什么这条字符串对
       压缩无关紧要？
    1. 设 $A$ 是典型集，并设 $B$ 是任何满足
       $P(B) \geq 1 - \eta$ 的字符串集合。证明
       $P(A \cap B) \geq 1 - \eta - P(A^c)$，并得出
       $|B| \geq \big(1 - \eta - P(A^c)\big)\, 2^{n(H - \delta)}$。
    1. 概率至少为 $0.9$ 的最小集合按概率递减的顺序收集字符串。像代码那样按一的个数
       $j$ 把字符串分组，并对 $n = 200$、$1000$、$5000$ 与 $20000$ 计算该集合大小的
       $\tfrac{1}{n}\log_2$。
       把它与 $H$ 以及同一 $n$ 下的 $\tfrac{1}{n}\log_2 |A_\delta|$ 比较。两个集合中哪一个像 $2^{nH}$ 那样增长，为什么
       固定 $\delta$ 的典型集不这样？

   *改编自 David Tse，
   [EE376A/Stats376A: Information Theory, Homework 2](https://web.stanford.edu/~kedart/ee376a_winter1617/hw2.pdf)，
   第 6 题。*
   :exlabel:`ex_mdl-information-theory-typical-sets`

1. **跨分词器的困惑度。** 困惑度按词元计算，因此
   它依赖文本如何被切成词元。
    1. 证明对每一个对数底
       $b$，$b^{\textrm{CE}_b}$ 是同一个数，其中 $\textrm{CE}_b$ 是以
       $b$ 为底单位的每个词元交叉熵。
    1. 两个语言模型在同一段 $10^6$
       个字符的文本上评价。模型 A 的分词器把它切成
       $2.5 \times 10^5$ 个词元，A 达到每个词元困惑度
       $20$。模型 B 的分词器把它切成 $6.7 \times 10^5$
       个词元，B 达到每个词元困惑度 $8$。用 :eqref:`eq_mdl-bpc` 把两个
       结果都换成每字符比特。哪个模型
       更好地预测这段文本？
    1. 取该文本的熵率为每个字符一比特，这是
       :citet:`Shannon.1951` 对
       英语估计的范围之内的一个值。由 :eqref:`eq_mdl-ppl-floor`，
       期望的每个词元困惑度至少是 $2^{H}$，其中 $H$ 是以比特计的每个*词元*熵率。
       任何模型用 A 的分词器、以及用
       B 的分词器，期望上能达到的最低困惑度是多少？每一个模型离它的地板有多远？
    1. 用两句话解释为什么两个困惑度不能
       直接比较，而两个每字符比特的值可以。
   :exlabel:`ex_mdl-information-theory-show-that-perplexity-does`

[讨论](https://d2l.discourse.group/t/36865)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §37.2]{.kicker}

码、压缩与困惑度（Codes, Compression, and Perplexity）<br>**前缀码 · Kraft 不等式 · 算术编码 · MDL · 熵率 · AEP · 困惑度**
:::
:::

::: {.slide title="为什么更好的预测给出更短的文件？（Why Does Better Prediction Yield a Shorter File?）"}
[动机与核心问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **压缩《时间机器》（$173{,}428$ 个字符，$27$ 个符号）：** 原始 ASCII 占 $8.00\text{ bpc}$，固定的 27 符号码占 $4.75\text{ bpc}$，`zlib -9` 占 $2.84\text{ bpc}$，一个很小的自适应三阶字符模型达到 **$2.55\text{ bpc}$**。
- **预测 = 压缩：** 任何因果模型 $q(x_i \mid x_{<i})$ 配上算术编码器，把 $n$ 个符号存成 $-\sum_{i=1}^n \log_2 q(x_i \mid x_{<i}) + 2$ 比特。
:::

::: {.col .fig .big}
@fig:ch37-info-time-machine-bpc
:::
:::
:::

::: {.slide title="无前缀码与二元编码树（Prefix-Free Codes and Binary Coding Trees）"}
[无歧义解析]{.kicker}

接收方如何在符号之间没有分隔字符的情况下解析一条拼接的比特流？

::: {.cols .vc}
::: {.col}
- **无前缀保证：** 一个符号码是*无前缀*的，如果没有任何码字是另一个码字的前缀。流 `110010111` 在 $\{0, 10, 110, 111\}$ 下唯一且瞬时地解析为 `110|0|10|111`。
- **二叉树几何：** 长度为 $\ell_i$ 的每一个码字坐在深度 $\ell_i$ 的叶子上，并剪掉它下面的全部后代，消耗整棵二叉树的 $2^{-\ell_i}$ 份额。
- **耗尽这棵树：** 长度 $(1, 2, 3, 3)$ 花费 $\tfrac12 + \tfrac14 + \tfrac18 + \tfrac18 = 1$，不留下未用的叶子。
:::

::: {.col .fig}
@fig:mdl-it-kraft-tree
:::
:::
:::

::: {.slide title="Kraft 不等式：二进区间证明（Kraft's Inequality: The Dyadic Interval Proof）"}
[前缀码的存在性]{.kicker}

::: {.cols .vc}
::: {.col}
存在整数长度为 $\ell_1, \ldots, \ell_k$ 的无前缀二元码，当且仅当：

$$\sum_{i=1}^k 2^{-\ell_i} \le 1$$

- **必要性（$\Rightarrow$）：** 长度为 $\ell$ 的码字 $c$ 映到二进区间 $[0.c, 0.c + 2^{-\ell}) \subset [0, 1)$。无前缀 $\iff$ 区间不相交 $\implies$ 总宽度 $\le 1$。
- **充分性（$\Leftarrow$）：** 排序 $\ell_1 \le \cdots \le \ell_k$，并从左到右装填宽度 $2^{-\ell_i}$；每一个起点 $s_i$ 都是 $2^{-\ell_i}$ 的整数倍。
:::

::: {.col .fig}
@fig:ch37-info-kraft-dyadic-intervals
:::
:::
:::

::: {.slide title="最优码字长度匹配惊异度（Optimal Codeword Lengths Match Surprisal）"}
[拉格朗日乘子推导]{.kicker}

给定符号概率 $P = (p_1, \ldots, p_k)$，哪些码字长度在 Kraft 预算 $\sum_{i=1}^k 2^{-\ell_i} = 1$ 下使期望长度 $\mathbb{E}[\ell] = \sum_{i=1}^k p_i \ell_i$ 最小？

- **经由拉格朗日乘子的连续松弛：** 对拉格朗日量 $\sum_i p_i \ell_i + \lambda(\sum_i 2^{-\ell_i} - 1)$ 关于 $\ell_i$ 求导，得到 $p_i - \lambda (\ln 2) 2^{-\ell_i} = 0$，因此 $2^{-\ell_i} \propto p_i$。对 $i$ 求和迫使 $2^{-\ell_i} = p_i$：
  $$\ell_i^* = \log_2 \frac{1}{p_i}, \qquad \mathbb{E}[\ell^*] = \sum_{i=1}^k p_i \log_2 \frac{1}{p_i} = H_2(P)$$
- **整数取整（Shannon 码）：** 真实码字需要整数长度。把每一个理想长度向上取整，得到 **Shannon 长度** $\ell_i = \lceil \log_2(1/p_i) \rceil$，它们自动满足 $2^{-\ell_i} \le p_i$ 并通过 Kraft 检验（$\sum_i 2^{-\ell_i} \le \sum_i p_i = 1$）。
:::

::: {.slide title="前缀码的基本熵夹逼（The Fundamental Entropy Sandwich for Prefix Codes）"}
[Shannon 的信源编码界]{.kicker}

::: {.cols .vc}
::: {.col}
已用 Kraft 预算 $Z = \sum_i 2^{-\ell_i} \le 1$ 与隐含分布 $q_i = 2^{-\ell_i}/Z$ 下，期望长度拆成三项：

$$\mathbb{E}_P[\ell] = H_2(P) + D_{\textrm{KL}}^{(2)}(P \| Q) + (-\log_2 Z) \ge H_2(P)$$

- **Shannon 夹逼：** 选取 $\ell_i = \lceil \log_2(1/p_i) \rceil < \log_2(1/p_i) + 1$ 保证 $H_2(P) \le \mathbb{E}_P[\ell] < H_2(P) + 1$。
:::

::: {.col .fig}
@fig:ch37-info-entropy-waste-split
:::
:::
:::

::: {.slide title="Shannon 码对 Huffman 码与一比特地板（Shannon vs. Huffman Codes and the 1-Bit Floor）"}
[最优符号码]{.kicker}

::: {.cols .vc}
::: {.col}
- **Huffman 贪心合并：** 反复合并两个最稀有的符号，使 $Z = 1$，把 $P = (0.6, 0.3, 0.1)$ 上的期望长度从 Shannon 的 $1.60$ 比特砍到 $1.40$ 比特（$H_2 = 1.295$）。
- **一比特符号墙：** 因为每一个符号码字都有 $\ell_i \ge 1$，*任何符号码*都不能胜过每个符号 $1.00$ 比特——即使 $P(\texttt{a}) = 0.9$ 有 $H_2(P) = 0.469$ 比特。
:::

::: {.col .fig .big}
@fig:ch37-info-shannon-vs-huffman
:::
:::
:::

::: {.slide title="失配码：交叉熵就是文件长度（Mismatched Codes: Cross-Entropy Is File Length）"}
[在模型 Q 下编码]{.kicker}

当我们从模型 $Q$ 构造 Shannon 码 $\ell_i = \lceil \log_2(1/q_i) \rceil$，并把它用到来自 $P$ 的数据上时，它的期望码长被交叉熵 $\textrm{CE}_2(P, Q) = H_2(P) + D_{\textrm{KL}}^{(2)}(P \| Q)$ 夹住：

$$\textrm{CE}_2(P, Q) \le \mathbb{E}_P[\ell] < \textrm{CE}_2(P, Q) + 1$$

@!information-theory-coding
:::

::: {.slide title="算术编码：每条消息一个区间（Arithmetic Coding: One Interval per Message）"}
[流码]{.kicker}

**算术编码**通过把整条 $n$ 符号消息 $x_{1:n}$ 即时映到 $[0, 1)$ 中宽度为 $w = \prod_{i=1}^n q(x_i \mid x_{<i})$ 的子区间，在没有查找表的情况下达到分组编码的效率：

![](../img/mdl-it-arith-intervals.svg){width=100%}

- 在第 $i$ 步，编码器按 $q(\cdot \mid x_{<i})$ 的比例细分当前区间 $[lo, hi)$，并保留观测符号 $x_i$ 的那一片。
:::

::: {.slide title="算术编码的两比特开销界（The Two-Bit Overhead Bound of Arithmetic Coding）"}
[二进区间选取]{.kicker}

::: {.cols .vc}
::: {.col}
为指定完全落在宽度为 $w = \prod_{i=1}^n q(x_i \mid x_{<i})$ 的 $[lo, hi)$ 内部的一个二进区间 $[m 2^{-\ell}, (m+1)2^{-\ell})$，令 $\ell = \lceil\log_2(1/w)\rceil + 1$（$2^{-\ell} \le w/2$）：

$$\ell < \sum_{i=1}^n \log_2 \frac{1}{q(x_i \mid x_{<i})} + 2\text{ bits}$$

- **摊销取整：** 取整对整条消息发生*一次*，因此每个符号的开销 $2/n \to 0$，当 $n \to \infty$。
:::

::: {.col .fig}
@fig:ch37-info-arith-two-bit-overhead
:::
:::
:::

::: {.slide title="代码中的算术编码：6 比特对 13 比特（Arithmetic Coding in Code: 6 Bits vs. 13 Bits）"}
[现场演示]{.kicker}

在 10 符号消息 `aaaaaaaaba` 上（在 $q(\texttt{a}) = 0.9$ 下惊异度 $4.69$ 比特），算术编码输出 6 比特码字 `011001`，而逐符号的 Shannon 编码花费 13 比特：

@!mdl-information-theory-from-symbol-codes-to-arithmetic-coding

::: {.d2l-note .warn}
**系统陷阱（53 比特浮点下溢）：** 朴素的 IEEE-754 双精度（`float64`）在约 $100$ 个符号之后把 `hi - lo` 下溢到零。生产编码器使用定宽整数寄存器，并在 `lo` 与 `hi` 对最高位达成一致时把前导比特流出。
:::
:::

::: {.slide title="任何自回归语言模型都是压缩器（Any Autoregressive Language Model Is a Compressor）"}
[自适应与预训练模型]{.kicker}

因为算术编码只需要下一符号概率 $q(\cdot \mid x_{<i})$，*任何*因果预测器（从 $n$ 元语法（n-gram）表到 Transformer 大语言模型）都变成无损压缩器：

- **自适应 $m$ 阶计数模型：** 用加 $\tfrac12$（Krichevsky–Trofimov）平滑的运行计数（$k = 27$），根据前面的 $m$ 字符上下文 $s = x_{i-m:i}$ 预测字符 $x_i$：
  $$q(x \mid s) = \frac{c(s, x) + 1/2}{c(s) + k/2}$$
- **零参数传输开销：** 计数在编码每一个字符*之后*更新，因此解码器同步更新相同的计数，无需接收头表。
:::

::: {.slide title="任何自回归语言模型都是压缩器（续）（Any Autoregressive Language Model Is a Compressor (cont.)）"}
[自适应与预训练模型]{.kicker}

@mdl-coding-compression-a-language-model-as-a-compressor-1
:::

::: {.slide title="压缩《时间机器》：上下文权衡（Compressing The Time Machine: Context Trade-Off）"}
[经验压缩基准]{.kicker}

在《时间机器》（$173{,}428$ 个字符）上评价自适应上下文长度 $m \in \{0, 1, 2, 3, 4\}$，揭示一种偏差–方差 / 预热权衡：

@!mdl-coding-compression-a-language-model-as-a-compressor-2

- **为什么三阶获胜（$2.55$ bpc 对 `zlib` $2.84$ bpc）：** 三个字符捕获英语语素（morpheme），同时出现得足够频繁，能很快填满计数；四阶（$27^4 \approx 530{,}000$ 个上下文）在预热稀有上下文上浪费的比特，多于第四个字符所节省的。
:::

::: {.slide title="作为通用压缩器的预训练大语言模型（Pretrained LLMs as Universal Compressors）"}
[参数化对自适应权衡]{.kicker}

::: {.cols .vc}
::: {.col}
- **冻结的 70B 大语言模型 + 算术编码器（Delétang 等，2023）：** 把原始 ImageNet 块压到 **$43.4\%$**（胜过 PNG 的 $58.5\%$），并把 LibriSpeech 音频压到 **$16.4\%$**（胜过 FLAC 的 $30.3\%$）。
- **两部分 MDL 的陷阱：** 若接收方尚未持有 $140\text{ GB}$ 权重（每个参数 $2$ 字节），传输模型会把一份 $1\text{ GB}$ 的数据集膨胀到 $>14{,}000\%$。
:::

::: {.col .fig .big}
@fig:ch37-info-llm-universal-compressor
:::
:::
:::

::: {.slide title="最小描述长度（MDL）与 BIC（Minimum Description Length (MDL) and BIC）"}
[以比特计的奥卡姆剃刀]{.kicker}

::: {.cols .vc}
::: {.col}
**最小描述长度（MDL）**选择使两部分文件总大小最小的模型 $\mathcal{M}$：

$$\hat{\mathcal{M}} = \operatorname{argmin}_{\mathcal{M}}\big[L(\mathcal{M}) + L(\mathcal{D} \mid \mathcal{M})\big]$$

- **BIC 规则（每个参数 $\tfrac12\log_2 n$ 比特）：** 经验参数不确定性按 $1/\sqrt{n}$ 缩放，因此在 $n = 1{,}000$ 时 $\sqrt{n}$ 网格花费约 $5$ 比特。
- **自适应预序优势：** 只为文本流中实际出现的上下文付费。
:::

::: {.col .fig}
@fig:ch37-info-mdl-two-part-code
:::
:::
:::

::: {.slide title="有记忆平稳信源的熵率（Entropy Rate of Stationary Sources with Memory）"}
[序列的基本极限]{.kicker}

对有记忆的平稳随机过程 $X_1, X_2, \ldots$，每个符号的基本压缩地板是**熵率**：

$$H_{\textrm{rate}} = \lim_{n \to \infty} \frac{1}{n} H(X_1, \ldots, X_n) = \lim_{n \to \infty} H(X_n \mid X_{<n})$$

- **随上下文单调下降：** 由链式法则 $H(X_{1:n}) = \sum_{i=1}^n H(X_i \mid X_{<i})$ 以及取条件从不增加熵这一事实，$H(X_n \mid X_{<n})$ 及其 Cesàro 平均 $\frac{1}{n}H(X_{1:n})$ 单调下降到 $H_{\textrm{rate}}$。
- **粘滞马尔可夫链例子：** 设 $X_n \in \{\texttt{a}, \texttt{b}\}$ 以概率 $0.9$ 停留在当前状态，以概率 $0.1$ 切换。由对称性，边缘分布是均匀的（$H(X_1) = 1\text{ bit}$），但给定 $X_{n-1}$，转移熵是 $H_{\textrm{rate}} = H(X_n \mid X_{n-1}) = H_2(0.9, 0.1) = 0.469\text{ bits/symbol}$。
:::

::: {.slide title="达到并界定熵率（Achieving and Bounding the Entropy Rate）"}
[英语压缩阶梯]{.kicker}

::: {.cols .vc}
::: {.col}
- **基本地板：** 任何唯一可译的分组码都不能平均少于每个符号 $H_{\textrm{rate}}$ 比特，而真实条件模型下的算术编码达到 $\frac{1}{n}H(X_{1:n}) + \frac{2}{n} \to H_{\textrm{rate}}$。
- **英语递进（$\textrm{PPL} = 2^{\textrm{bpc}}$）：** 从均匀的 $4.75\text{ bpc}$（$\textrm{PPL} = 27$）降到一元语法 $4.08\text{ bpc}$、`zlib` $2.84\text{ bpc}$、三阶 $2.55\text{ bpc}$（$\textrm{PPL} = 5.84$）、神经语言模型 $1.73\text{ bpc}$，以及 Shannon 的人类界 $0.6\text{–}1.3\text{ bpc}$（$\textrm{PPL} \approx 1.5\text{–}2.5$）。
:::

::: {.col .fig .big}
@fig:ch37-info-english-compression-ladder
:::
:::
:::

::: {.slide title="渐近均分性（AEP）（The Asymptotic Equipartition Property (AEP)）"}
[典型序列]{.kicker}

对独立同分布抽取 $X_1, \ldots, X_n \sim P$，二元熵 $H = H_2(P)$，弱大数定律蕴含 $-\frac{1}{n}\log_2 P(X_{1:n}) = -\frac{1}{n}\sum_{i=1}^n \log_2 P(X_i) \xrightarrow{P} H$。容差 $\delta > 0$ 下的**典型集**是：

$$A_\delta = \left\{x_{1:n} : \left|-\frac{1}{n}\log_2 P(x_{1:n}) - H\right| < \delta\right\}$$

- **1. 集中（$P(A_\delta) \to 1$）：** 当 $n \to \infty$ 时，几乎全部概率质量集中在 $A_\delta$ 内部。
- **2. 概率均分：** 每一条典型序列 $x_{1:n} \in A_\delta$ 的概率满足 $2^{-n(H+\delta)} < P(x_{1:n}) < 2^{-n(H-\delta)}$。
- **3. 指数基数（$|A_\delta| \approx 2^{nH}$）：** 把概率界对 $A_\delta$ 求和，得到 $(1-\eta)2^{n(H-\delta)} \le |A_\delta| \le 2^{n(H+\delta)}$，证明给 $A_\delta$ 编索引花费 $n(H+\delta)$ 比特，而任何速率 $R < H$ 的定长码以概率 $\to 1$ 失败。
:::

::: {.slide title="典型序列并不是最可能的那些（Typical Sequences Are Not the Most Probable Ones）"}
[典型集的几何]{.kicker}

对 $n = 200$ 次独立同分布的 $\textrm{Bernoulli}(0.3)$ 比特（$H = 0.881\text{ bits}$，$nH = 176.3\text{ bits}$，$\delta = 0.1$），精确的二项求和计数典型集（$44 \le j \le 76$ 个一）：

@!mdl-information-theory-typical-sequences-and-the-source-coding-theorem
:::

::: {.slide title="把概率质量与字符串计数分开（Separating Probability Mass from String Counts）"}
[可视化 AEP 集中]{.kicker}

为什么典型集生活在 $j = np = 60$ 个一附近，而不是在 $j = 0$ 或 $j = 100$？

::: {.cols .vc}
::: {.col}
- **最可能的字符串（$j = 0$，全零）：** 单条概率为 $0.7^{200} = 2^{-103}$，但只有 $\binom{200}{0} = 1$ 条这样的字符串，因此它完全非典型（$0.515\text{ bits/symbol} \notin H \pm \delta$）。
- **数量最多的字符串（$j = 100$ 个一）：** 存在 $\binom{200}{100} = 2^{195.9}$ 条字符串，但每一条概率极小，为 $2^{-225}$，合计 $2^{-29}$。
- **典型带（$j \approx 60$）：** 乘积 $\binom{n}{j} p^j (1-p)^{n-j}$ 在 $2^{172.2}$ 条字符串各携带 $\approx 2^{-176.3}$ 处达到峰值。
:::

::: {.col .fig}
@!mdl-coding-compression-typical-sequences-1
:::
:::
:::

::: {.slide title="困惑度是取指数后的码长（Perplexity Is an Exponentiated Code Length）"}
[语言模型评价]{.kicker}

语言模型通过留出交叉熵损失 $\textrm{CE} = -\frac{1}{n}\sum_{i=1}^n \log q(x_i \mid x_{<i})$ 的指数，即**困惑度**，来报告：

$$\textrm{PPL} = \exp(\textrm{CE}) = 2^{\textrm{CE}_2} = \left(\prod_{i=1}^n q(x_i \mid x_{<i})\right)^{-1/n}$$

- **底数不变性：** 因为 $e^{\textrm{CE}} = 2^{\textrm{CE}/\ln 2} = b^{\textrm{CE}_b}$，无论损失以奈特还是比特计算，困惑度都相同。
- **有效分支因子：** 一个每一步都把概率均匀铺在 $k$ 个合理下一词元上的模型，有 $\textrm{CE}_2 = \log_2 k$ 比特且 $\textrm{PPL} = k$；完美的确定性预测器有 $\textrm{PPL} = 1$。
- **《时间机器》上的可解释性：** 三阶上下文把下一字符的不确定性从 $27$ 种可能降到有效分支因子 $5.84$（大约每个字符一次六面骰子投掷）。
:::

::: {.slide title="期望困惑度地板：2 的速率次幂（The Expected Perplexity Floor: 2 to the Rate）"}
[Gibbs + Jensen 推导]{.kicker}

在从熵率为每个词元 $H_{\textrm{rate}}$ 比特的平稳信源抽出的序列上，期望困惑度能低到哪里？

::: {.d2l-note .rule}
**命题（困惑度地板）：** 对任何平稳信源 $P$ 与任何自回归模型 $q$，$\mathbb{E}[\textrm{CE}] \ge H_{\textrm{rate}} \ln 2$ 且 $\mathbb{E}[\textrm{PPL}] = \mathbb{E}[e^{\textrm{CE}}] \ge 2^{H_{\textrm{rate}}}$。
:::

- **第 1 步（逐点 Gibbs 不等式）：** 以前缀 $x_{<i}$ 为条件，期望模型损失至少是真实条件熵：$\mathbb{E}[-\log q(X_i \mid X_{<i})] \ge \mathbb{E}[-\log p(X_i \mid X_{<i})]$。
- **第 2 步（链式法则与平稳性）：** 对 $i = 1, \ldots, n$ 平均得到 $\mathbb{E}[\textrm{CE}] \ge \frac{\ln 2}{n}H(X_{1:n}) \ge H_{\textrm{rate}} \ln 2$。
- **第 3 步（对凸函数 $e^x$ 的 Jensen 不等式）：** $\mathbb{E}[\textrm{PPL}] = \mathbb{E}[e^{\textrm{CE}}] \ge e^{\mathbb{E}[\textrm{CE}]} \ge e^{H_{\textrm{rate}}\ln 2} = 2^{H_{\textrm{rate}}}$。$\blacksquare$
  *（注意：该界适用于期望 $\mathbb{E}[\textrm{PPL}]$；在 $P(\texttt{a})=0.9$ 下，一条幸运的全 $\texttt{a}$ 的 10 字符字符串以概率 $0.9^{10} = 35\%$ 得分低于 $2^H = 1.38$。）*
:::

::: {.slide title="跨不同分词器比较困惑度（Comparing Perplexity Across Different Tokenizers）"}
[系统陷阱：词元粒度]{.kicker}

::: {.cols .vc}
::: {.col}
因为困惑度按*词元*定义，词表不同的模型必须经由**每字符比特（bits per character, bpc）**或**每字节比特（bits per byte, bpb）**来比较：

$$\textrm{bpc} = \frac{n_{\textrm{tok}}}{n_{\textrm{char}}}\log_2 \textrm{PPL}$$

- **粗子词对细字符（$10^6$ 个字符）：** 模型 A（$2 \times 10^5$ 个词元，$\textrm{PPL} = 32$）达到 **$1.00\text{ bpc}$**，尽管词元困惑度高 $4$ 倍，仍以 $33\%$ 胜过模型 B（$5 \times 10^5$ 个词元，$\textrm{PPL} = 8$，**$1.50\text{ bpc}$**）。
:::

::: {.col .fig}
@fig:ch37-info-tokenizer-bpc-normalization
:::
:::
:::

::: {.slide title="概念检查：前缀码、AEP 与困惑度（Concept Check: Prefix Codes, AEP, and Perplexity）"}
[检验你的理解]{.kicker}

检验你对信源编码与语言模型评价的掌握：

1. **Shannon 长度对 Huffman 长度：** 对 $P = (0.6, 0.3, 0.1)$（$H_2(P) = 1.295$ 比特），Shannon 规则产生的码字长度与期望码长，与 Huffman 的算法相比如何？
2. **典型集索引对算术编码：** 对 $n = 200$ 次 $\textrm{Bernoulli}(0.3)$ 抽取（$nH = 176.3$ 比特），给 $\delta = 0.1$ 的典型集（$2^{188.8}$ 条字符串）编索引花费 $189$ 比特。算术编码在期望长度与失败率上如何比较？
3. **均匀词表基线：** 一个刚初始化的大语言模型给词表中每一个词元分配均匀概率 $1/50{,}000$。它的困惑度，以及以每个词元比特和每个词元奈特计的损失是多少？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **符号码：** Shannon 把惊异度 $(0.74, 1.74, 3.32)$ 向上取整到 $(1, 2, 4)$，得到 $\mathbb{E}[\ell] = 1.60\text{ bits}$（$Z = 0.8125$）。Huffman 合并两个最稀有的符号，得到 $(1, 2, 2)$，以及 $\mathbb{E}[\ell] = 1.40\text{ bits}$（$Z = 1$）。
2. **AEP 对算术编码：** 给 $A_{0.1}$ 编索引花费 $189\text{ bits}$（比 $nH$ 多 $12.7$ 比特），并在 $A_{0.1}$ 之外的 $1.1\%$ 消息上失败；算术编码对*所有*消息严格无损，并且平均低于 $nH + 2 = 178.3\text{ bits}$。
3. **均匀大语言模型：** $\textrm{PPL} = 50{,}000$（分支因子）；损失是 $\log_2 50{,}000 \approx 15.61\text{ bits/token}$ 或 $\ln 50{,}000 \approx 10.82\text{ nats/token}$。
:::
:::

::: {.slide title="小结：信源编码与压缩指标（Summary: Source Coding and Compression Metrics）"}
[要点]{.kicker}

| 概念 / 方法 | 数学公式 / 界 | 每个符号的开销 | 深度学习 / 压缩中的角色 |
|:--|:---|:---|:---|
| **Kraft 不等式** | $\sum_{i=1}^k 2^{-\ell_i} \le 1$ | 精确的树 / 二进预算 | 前缀码 / 唯一可译码的必要且充分条件 |
| **Shannon 符号码** | $\ell_i = \lceil \log_2(1/q_i) \rceil$ | $\textrm{CE}_2(P, Q) \le \mathbb{E}_P[\ell] < \textrm{CE}_2 + 1$ | 把交叉熵与 KL 散度接到码字长度 |
| **算术编码** | 宽度为 $w = \prod_i q(x_i \mid x_{<i})$ 的子区间 | $< \frac{2}{n}$ 比特/符号（总计 $\le 2$ 比特） | 把任何自回归大语言模型变成通用压缩器 |
| **MDL 原则** | $\min_{\mathcal{M}}[L(\mathcal{M}) + L(\mathcal{D} \mid \mathcal{M})]$ | 每个参数约 $\frac{1}{2}\log_2 n$ 比特（BIC） | 直接以比特惩罚上下文 / 参数过拟合 |
| **熵率** | $H_{\textrm{rate}} = \lim_{n\to\infty} H(X_n \mid X_{<n})$ | 平稳序列的不可约地板 | 语言的基本压缩极限（约 $1$ bpc） |
| **困惑度与 BPC** | $\textrm{PPL} = e^{\textrm{CE}} = 2^{\textrm{CE}_2}$，$\textrm{bpc} = \frac{n_{\textrm{tok}}}{n_{\textrm{char}}}\log_2 \textrm{PPL}$ | $\mathbb{E}[\textrm{PPL}] \ge 2^{H_{\textrm{rate}}}$ | 评价大语言模型；$\textrm{bpc}$ 跨分词器归一化 |
:::
