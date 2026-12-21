# 熵、交叉熵与 KL 散度（Entropy, Cross-Entropy, and KL Divergence）
:label:`sec_mdl-information_theory`

分类器（classifier）训练时，我们最先查看的就是损失（loss）曲线，
并且很快学会读它的形状：下降的曲线是好消息，平坦的曲线则令人起疑。
纵轴上的数字更难解释。到目前为止，我们只能解释其中一个。一个刚初始化、
有十个类别（class）的分类器，会报告大约 $2.30$ 的损失；
:numref:`sec_mlp-implementation` 曾用这个值，对尚未训练的网络（network）
做健全性检查。那个数就是 $\ln 10$：当模型（model）仍把十个标签（label）
看得同样可能时，点名其中一个的代价。曲线的另一端提出更深的问题。最终损失 $0.6$
算好吗？曲线走平时，这个平台是训练出了毛病，还是数据本身无法回避的性质？
若有一部分标签是错的，任何模型又能指望把损失降到多低？

交叉熵（cross-entropy）损失是 $-\log q(y)$ 的平均，它度量模型对实际出现的标签
$y$ 有多惊讶。这个平均自然拆成两块。第一块是*熵*（entropy）：
已经知道标签真实分布的人，所经历的平均惊讶。因为熵由数据本身固定，
任何模型都不能把它降低。第二块是 *Kullback–Leibler（KL）散度*
（Kullback–Leibler (KL) divergence）：用一个不完美的模型代替真相时，
额外付出的惊讶。它从不取负值，并且只在模型与真实分布重合时消失。因此，
一个损失值只能对照这条不可约损失（irreducible loss）的地板来评判。

上一章我们已经遇到其中两个想法：最大似然（maximum likelihood）最小化交叉熵
（:numref:`subsec_mdl-nll-crossentropy`），而 KL 散度从不取负值
（:numref:`subsec_mdl-max-entropy-derivation`），
这一结果称为 Gibbs 不等式（Gibbs' inequality）。在那里，这些事实只是工具；
在这里，它们是我们的主要对象。我们从一副牌和一个四符号信源（source）开始，
那里的熵不过是在数是/否问题。随后我们比较成对的分布，
回到分类器找出它的损失地板（loss floor），最后考察目标被软化、
或结果是连续实数时，哪些东西会改变。

对数的底只是单位的选择：以 $2$ 为底，信息按*比特*（bit）度量；以 $e$ 为底，
则按*奈特*（nat）度量。**我们全程使用奈特**，
与数值库以及所报告训练损失里使用的自然对数 `log` 一致。数是/否问题时，
比特更方便，因此我们用下标 $2$ 标记以比特计的量，例如熵写作 $H_2$。一比特等于
$\ln 2 \approx 0.693$ 奈特。
:numref:`tab_mdl-it-notation` 汇总了本章使用的符号。

:信息论（information theory）这一章的符号。二元熵 $H_b(p)$ 是一个数的函数，而不是随机变量（random variable）的函数。互信息 $I(X;Y)$ 以及最后五行在后面各节定义。
:label:`tab_mdl-it-notation`

| 符号 | 含义 | 单位 |
|:--|:--|:--|
| $I(x) = -\log p(x)$ | 结果 $x$ 的自信息（self-information）（惊异度（surprisal））（按惯例，这个字母与互信息（mutual information） $I(X;Y)$ 共用） | 奈特 |
| $H(X)$，$H(P)$ | 离散随机变量（discrete random variable）或分布的熵；下标 $2$，如 $H_2$ 与 $\textrm{CE}_2$，标记比特 | 奈特 |
| $H_b(p)$ | 正面概率为 $p$ 的硬币的二元熵（binary entropy） | 奈特 |
| $h(X)$ | 连续随机变量（continuous random variable）的微分熵（differential entropy） | 奈特，依赖于 $X$ 的单位 |
| $D_{\textrm{KL}}(P \Vert Q)$ | 从 $P$ 到 $Q$ 的 KL 散度 | 奈特 |
| $\textrm{CE}(P, Q)$ | 从 $P$ 到 $Q$ 的交叉熵 | 奈特 |
| $k$ | 类别数（结果集合的大小） | |
| $n$ | 样本数，或一条消息中的符号数；$\mathbb{R}^n$ 中的维数 | |
| $\mathbf{p}$，$\mathbf{q}$ | $k$ 个类别上的概率向量（真相，模型） | |
| $\mathbf{z}$ | logit，且 $\mathbf{q} = \mathrm{softmax}(\mathbf{z})$ | |
| $\epsilon$ | 标签平滑（label smoothing）的质量（后面各节里，一个噪声变量） | |
| $\tau$ | 温度（temperature） | |
| $\rho$ | 标签噪声（label noise）率：所记录标签不是干净类别的概率 | |
| $H(X \mid Y)$，$I(X;Y)$ | 条件熵（conditional entropy），互信息 | 奈特 |
| $D_f(P \Vert Q)$ | 以散度函数 $f$ 定义的 $f$-散度（$f$-divergence） | |
| $T$ | 评论家（critic）：一个函数，它在两个分布下的平均给某个散度定界 | |
| $g$ | 积分概率度量（integral probability metric）的测试函数（test function） | |
| $\gamma$ | 两个分布的耦合（coupling）（传输方案（transport plan）） | |
| $N$ | 被比较的两份样本各自的点数；对比批量（contrastive batch）中的候选数 | |

```{.python .input #information-theory-imports}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #information-theory-imports}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #information-theory-imports}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #information-theory-imports}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 信息与熵（Information and Entropy）

### 自信息（Self-Information）

考虑关于一副刚洗过的牌的四条报告。“我看见一张牌”什么也没有传达，
因为该事件是确定的。“我看见一张红桃”把结果缩小到四种同样可能的花色之一，
“这是黑桃三”则从 $52$ 张同样可能的牌里单独点出一张，而报告整副牌的顺序，则从
$52!$ 种可能的排列里认定一种。事件越不可能，我们观察到它时学到的就越多。
Shannon :cite:`Shannon.1948` 用一个以概率（probability） $p(x)$ 发生的结果 $x$
的*自信息*来量化这个想法，

$$
I(x) = -\log p(x).
$$

这个量也称为该结果的*惊异度*，即 :numref:`subsec_info_theory_basics`
所用的术语：我们对一个结果越没有预期，它就越让我们惊讶。重要的是，
惊讶属于那个赋予概率的人，因此一个自信却错误的模型，
会觉得平常事件也深深令人惊讶。确定事件携带零信息，而把一个结果的概率减半，
会给它的惊异度加上 $\ln 2$ 奈特（一比特）。前三条牌的报告分别携带 $0$、
$\ln 4 \approx 1.39$ 与 $\ln 52 \approx 3.95$ 奈特。
以比特计——一比特是从一次公平抛硬币获得的信息——它们携带 $0$、$2$ 与 $5.70$。

为什么选对数？我们想要三条性质：确定事件携带零信息，更稀有的事件携带更多信息，
以及两个独立事件的信息相加。因为独立概率相乘，第三条要求写成
$I(p_1 p_2) = I(p_1) + I(p_2)$。满足这一恒等式的递减函数，只有 $-\log p$
的正倍数（:citet:`Csiszar.2008`；练习
:exref:`ex_mdl-information-theory-show-that-self-information` 走完证明）。
选择常数倍数，不过是选择单位。

![自信息 $I(x) = -\log p(x)$（单位：奈特）作为概率 $p$ 的函数。确定事件（$p = 1$）携带零信息，公平硬币（$p = \tfrac{1}{2}$）携带 $\ln 2 \approx 0.693$ 奈特，而当 $p \to 0$ 时曲线发散。](../img/mdl-it-self-info-curve.svg)
:label:`fig_mdl-self-info-curve`

:numref:`fig_mdl-self-info-curve` 画出这条曲线：它递减且凸，在 $p = 1$
处碰到零，并在 $p \to 0$ 时发散。第四条牌的报告，即整副牌的顺序，
落在这条曲线很远的地方，值为 $\ln 52!$。我们可以经由对数伽马函数计算它的值，
$\ln 52! = \ln \Gamma(53)$，而从不形成那个 68 位整数 $52!$。

```{.python .input #information-theory-self-information}
deck_order = math.lgamma(53)          # ln 52! without forming 52!
print(f'the order of the deck: {deck_order:.2f} nats '
      f'= {deck_order / math.log(2):.1f} bits')
```

点名一副洗过的牌的顺序，携带 $156$ 奈特，大约相当于 $226$ 次公平抛硬币的信息。

### 熵（Entropy）

只有结果到来之后，我们才能计算惊异度。在此之前，我们可以问：平均而言，
我们预期会有多惊讶。设 $X$ 是一个离散随机变量，以概率 $p_i$ 取值 $x_i$。它的
*熵*是其结果的期望自信息，

$$
H(X) = -\mathbb{E}_{x \sim P}[\log p(x)] = -\sum_i p_i \log p_i,
$$
:eqlabel:`eq_mdl-ent_def`

并约定 $0 \log 0 = 0$，这由连续性证明合理（$t \to 0$ 时 $t \log t \to 0$）：
不可能的结果什么也不贡献。因为熵只依赖于 $X$ 的分布 $P$，我们把 $H(P)$ 与
$H(X)$ 互换使用。

在有限集上，以比特计的熵有一个具体的操作含义：它数的是，
一个好的提问者平均需要多少个是/否问题，才能认定结果。取四个符号 $a, b, c, d$
上的分布 $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$。
我们将把这个例子贯穿本节，并称它为*二进信源*（dyadic source），
因为它的全部概率都是 $\tfrac12$ 的幂。一个好的提问者先问“是 $a$ 吗？”，
有一半时候就此了结。若不是，他们再问“是 $b$ 吗？”，然后问“是 $c$ 吗？”，
那里的“否”只留下 $d$。问题的期望个数是

$$
\tfrac12 \cdot 1 + \tfrac14 \cdot 2 + \tfrac18 \cdot 3 + \tfrac18 \cdot 3
= 1.75,
$$

这与以比特计的熵相符：
$H_2(P) = \tfrac12 \log_2 2 + \tfrac14 \log_2 4 + 2 \cdot \tfrac18 \log_2 8
= 1.75$ 比特，或 $1.213$ 奈特。每个结果都在 $\log_2(1/p_i)$ 个问题里被认定，
而这正是它以比特计的自信息。

相比之下，一个忽略概率的提问者会问“是 $a$ 还是 $b$？”，
然后问“是这两个里的哪一个？”，总是需要 $2$ 个问题。注意，
一种提问策略其实是伪装起来的二元码（binary code）：用 $1$ 表示是、用 $0$
表示否，认定一个结果的那串回答就变成它的码字（codeword），这里对 $a$、$b$、$c$
、$d$ 分别是 $1$、$01$、$001$ 与 $000$。这里平均问题数与熵相符，
是因为每个概率都是 $\tfrac12$ 的幂。用码的语言，
:numref:`sec_mdl-coding-compression` 证明这个计数从来不会差太远：
对有限集上的任何分布，最好的策略平均需要介于 $H_2$ 与 $H_2 + 1$ 之间的问题。

在代码里，函数 `entropy` 把零概率掩掉，从而实现 $0 \log 0 = 0$。
我们将在本节全程复用它，从二进信源开始。

```{.python .input #information-theory-definition}
def entropy(p):
    """Entropy of a probability vector, in nats (0 log 0 = 0 by masking)."""
    p = np.asarray(p, dtype=float)
    p = p[p > 0]
    return float(-np.dot(p, np.log(p)))

p_dyadic = np.array([1 / 2, 1 / 4, 1 / 8, 1 / 8])
h = entropy(p_dyadic)
print(f'H = {h:.3f} nats = {h / math.log(2):.2f} bits')
```

它返回我们用问题数出来的那 $1.75$ 比特。

因为 $0 \le p_i \le 1$，每一项 $-p_i \log p_i$ 都非负，所以 $H(X) \ge 0$，
等号只对点质量（point mass）（结果确定的变量）成立。还要注意，
熵只依赖于概率的列表，而不依赖于结果的数值或名称。一个以二进概率取值 $1$、
$100$、$10^6$ 与 $10^9$ 的变量，熵仍然是 $1.75$ 比特。

### 联合熵与条件熵（Joint and Conditional Entropy）
:label:`subsec_mdl-joint-conditional-entropy`

在机器学习（machine learning）里，标签总是与一个输入成对出现，
而一个字符总是跟在它前面的文本之后。因此我们既需要两个变量合在一起的熵，
也需要其中一个变量在另一个已知之后剩下的熵。前者不需要任何新东西：一对
$(X, Y)$ 连同联合概率质量函数（joint probability mass function） $p(x, y)$，
不过是一个结果为对的单一随机变量，所以它的*联合熵*（joint entropy）是
$H(X, Y) = -\mathbb{E}[\log p(X, Y)]$。*条件熵*是观察到 $X$ 之后，$Y$
里剩下的平均惊异度，

$$
H(Y \mid X) = -\mathbb{E}[\log p(Y \mid X)] = \sum_x p(x)\, H(Y \mid X = x),
$$

其中 $H(Y \mid X = x)$ 是条件分布 $p(\cdot \mid x)$ 的熵。因为
$\log p(x, y) = \log p(x) + \log p(y \mid x)$，对两边取期望就得到熵的
*链式法则*（chain rule）：

$$
H(X, Y) = H(X) + H(Y \mid X).
$$
:eqlabel:`eq_mdl-entropy-chain-rule`

用文字说，一对的熵，等于第一个变量的熵，
加上第一个已知之后第二个里剩下的不确定性。反复应用，链式法则给出
$H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_1, \ldots, X_{i-1})$：
一条序列的熵，是其各符号的熵之和，每一项都以全部先前符号为条件。
语言模型（language model）正是按这种从左到右的顺序、一次一个符号地预测文本。

提问游戏直接说明这一恒等式。设 $X$ 是第一个问题“是 $a$ 吗？”的回答，并设 $Y$
是二进信源的结果。因为回答是一次公平抛硬币，$H_2(X) = 1$ 比特。在“是”之后，
没有什么可再问（$0$ 比特）。在“否”之后，结果是 $b$、$c$ 或 $d$，概率为
$(\tfrac12, \tfrac14, \tfrac14)$，其熵是 $1.5$ 比特。对两种回答取平均，得到
$H_2(Y \mid X) = \tfrac12 \cdot 0 + \tfrac12 \cdot 1.5 = 0.75$ 比特。
由链式法则，$H_2(X, Y) = 1 + 0.75 = 1.75$ 比特：第一个回答提供一比特，
其余问题提供剩下的部分。这个和等于 $H_2(Y)$，正如它必须如此：知道结果 $Y$
就完全决定了回答 $X$，所以 $H(X \mid Y) = 0$，而反向顺序的链式法则写成
$H(X, Y) = H(Y) + 0$。

### 有限集上的最大熵（Maximum Entropy on a Finite Set）

一个有 $k$ 个结果的变量，熵能有多大？让我们从最小的情形开始，一次抛硬币。
正面概率为 $p$ 的 Bernoulli 变量具有*二元熵*

$$
H_b(p) = -p \log p - (1-p) \log(1-p),
$$

它是标量 $p$ 的函数，而不是随机变量的函数。
:numref:`fig_mdl-bernoulli-entropy` 画出这条曲线。熵在 $p \in \{0, 1\}$
处消失，那里结果是确定的；并在公平硬币处达到峰值，
$H_b(\tfrac12) = \ln 2 \approx 0.693$ 奈特（一比特）。一枚 $p = 0.1$
的偏置硬币有 $H_b(0.1) \approx 0.325$ 奈特，因为它的结果容易猜得多。

![二元熵 $H_b(p)$（单位：奈特），关于 $p = \tfrac{1}{2}$ 对称，并在那里达到峰值 $\ln 2 \approx 0.693$ 奈特。在确定性端点 $p = 0$ 与 $p = 1$，结果不携带惊讶，熵消失。曲线是凹的：任何弦都落在它下方。](../img/mdl-it-bernoulli-entropy.svg)
:label:`fig_mdl-bernoulli-entropy`

注意这条曲线是凹的：连接其上任意两点的弦都落在曲线下方。
它在均匀硬币处达到峰值，同样的原则对任意有限个结果都成立。若 $X$ 至多取 $k$
个值，则

$$
H(X) \leq \log k,
$$

当且仅当 $X$ 在全部 $k$ 个值上均匀时等号成立。均匀分布（uniform distribution）
把概率质量铺得尽可能均匀，使结果最大限度地难猜。对四个结果，上界是
$\log_2 4 = 2$ 比特，比二进信源的 $1.75$ 比特高出 $0.25$ 比特。
我们把证明稍稍推迟，直到 Gibbs 不等式就位，那时它只需一行。
因为那条不等式比较两个分布，我们接下来转向比较分布。

## KL 散度与交叉熵（KL Divergence and Cross-Entropy）

### Kullback–Leibler 散度（The Kullback--Leibler Divergence）

假设我们想度量一个模型 $Q$ 把真实分布 $P$ 误表示得有多糟。信息论用
*Kullback–Leibler（KL）散度*来回答，它也称为*相对熵*（relative entropy）
:cite:`Kullback.Leibler.1951`：当结果实际从 $P$ 抽出时，一个相信 $Q$
的人所付出的平均额外惊异度。在提问游戏里，以比特计的 KL 散度，是为 $Q$
设计的策略在从 $P$ 抽出的结果上平均需要的额外问题数，相差至多是向整问题取整。
设 $P$ 与 $Q$ 有概率质量函数（或密度（density）） $p$ 与 $q$。从 $P$ 到 $Q$
的 KL 散度是

$$
D_{\textrm{KL}}(P\|Q) = \mathbb{E}_{x \sim P} \left[ \log \frac{p(x)}{q(x)} \right].
$$
:eqlabel:`eq_mdl-kl_def`

期望里面的量是
$\log p(x) - \log q(x) = (-\log q(x)) - (-\log p(x))$，即相信 $Q$
的人的惊异度减去相信 $P$ 的人的惊异度。在 $Q$ 低估一个结果（$q(x) < p(x)$）
的地方它为正，在 $Q$ 高估它的地方它为负。KL 散度在真实分布 $P$
下对这个差取平均。

因为 $P$ 既提供样本，也提供分子，这个定义是非对称的：一般地，
$D_{\textrm{KL}}(P\|Q) \neq D_{\textrm{KL}}(Q\|P)$。
$p(x) = 0$ 的结果什么也不贡献，遵循约定 $0 \log(0/q) = 0$。然而，
若有任何结果满足 $p(x) > 0$ 而 $q(x) = 0$，则
$D_{\textrm{KL}}(P\|Q) = +\infty$。

一个小的数值例子使定义变得具体，我们将把它贯穿本节其余部分。设
$P = (0.6, 0.3, 0.1)$ 是真相，而 $Q = (0.2, 0.5, 0.3)$
是三个结果上的一个模型。则

$$
D_{\textrm{KL}}(P\|Q)
= 0.6 \ln\frac{0.6}{0.2} + 0.3 \ln\frac{0.3}{0.5} + 0.1 \ln\frac{0.1}{0.3}
= 0.659 - 0.153 - 0.110 = 0.396 \textrm{ nats},
$$

而反方向给出 $D_{\textrm{KL}}(Q\|P) = 0.365$ 奈特。以比特计，两个方向分别是
$0.571$ 与 $0.527$。它们不仅不同，而且第一个值告诉我们：一个相信 $Q$
的提问者，在从 $P$ 抽出的长串结果上平均，每个结果要比必要多问 $0.57$ 个问题。

下面是离散 KL 散度的代码，通过掩掉 $P$ 的零概率来实现 $0 \log 0 = 0$，
正如我们在 `entropy` 里所做的。我们在运行中的这一对上沿两个方向求值，
也在一个把第三个结果宣布为不可能的模型 $Q' = (0.5, 0.5, 0)$ 上求值。

```{.python .input #information-theory-definition-2}
def kl_divergence(p, q):
    """KL(P || Q) for two probability vectors, in nats; inf where q = 0 < p."""
    p, q = np.asarray(p, dtype=float), np.asarray(q, dtype=float)
    m = p > 0
    if np.any(q[m] == 0):
        return float('inf')
    return float(np.dot(p[m], np.log(p[m] / q[m])))

p = np.array([0.6, 0.3, 0.1])
q = np.array([0.2, 0.5, 0.3])
print(f'KL(P||Q) = {kl_divergence(p, q):.4f} nats, '
      f'KL(Q||P) = {kl_divergence(q, p):.4f} nats')
print(f"KL(P||Q') = {kl_divergence(p, [0.5, 0.5, 0.0])}")
```

第二行才是要记住的。模型 $Q'$ 给一个十次里出现一次的结果赋予零概率，
它的 KL 散度是无穷：一个把事件宣布为不可能的模型，在该事件发生时会无穷惊讶。

### Gibbs 不等式（Gibbs' Inequality）

平均额外惊异度会不会取负值？若会，一个错误的模型平均起来会比真相本身更不惊讶。
Gibbs 不等式 :cite:`Gibbs.1902` 排除了这一点：没有任何模型能在平均上胜过真相。
因为后面的一切都建立在这一结果上，我们把它作为对一个凹函数取平均的推论，
完整证明。对任何凹函数 $f$，以及任何均值有限的随机变量 $X$，*Jensen 不等式*
（Jensen's inequality）陈述

$$
\mathbb{E}[f(X)] \le f(\mathbb{E}[X]).
$$

用文字说，先平均再施加 $f$，得到更大的值。当 $X$ 取两个值时，这不过是
:numref:`fig_mdl-bernoulli-entropy` 里弦落在曲线下方的陈述。若 $f$ 严格凹，
等号只在 $X$ 以概率一为常数时成立（:numref:`subsec_mdl-jensen` 证明一般情形）
。我们只需要对一个函数使用 Jensen 不等式，即对数，它是严格凹的：
平均的对数至少是对数的平均。

**命题（Gibbs 不等式）。** *对同一空间上的任意分布 $P$ 与 $Q$，*

$$
D_{\textrm{KL}}(P\|Q) \geq 0,
$$

*当且仅当 $P = Q$ 时等号成立。*

**证明。** 若对某个满足 $p(x) > 0$ 的 $x$ 有 $q(x) = 0$，则散度是 $+\infty$，
没有什么可证，因此假定并非如此。把散度改写成 $x \sim P$ 下 $\log(q(x)/p(x))$
的平均再取负，并对对数应用 Jensen 不等式：

$$
\begin{aligned}
D_{\textrm{KL}}(P\|Q)
&= -\mathbb{E}_{x\sim P}\!\left[\log\frac{q(x)}{p(x)}\right]
\geq -\log \mathbb{E}_{x\sim P}\!\left[\frac{q(x)}{p(x)}\right] \\
&= -\log \!\!\sum_{x\,:\,p(x)>0}\!\! q(x)
= -\log Q(\textrm{supp}\,P)
\geq 0.
\end{aligned}
$$

前面的负号把 Jensen 的“至多”翻成“至少”。证明的其余部分发生在第二行。期望跑遍
$P$ 的支撑（support），即满足 $p(x) > 0$ 的结果集合。因子 $p(x)$ 消去，
留下该支撑的总 $Q$-概率，一个至多为 $1$ 的数，因此它的负对数非负。对连续密度，
同样的步骤成立，只是把求和换成积分。要使等号成立，两条不等式都必须取紧。
因为对数严格凹，第一条成为等式，只在对 $P$-几乎每一个 $x$（即在一个
$P$-概率为零的集合之外）都有 $q(x)/p(x)$ 等于某个常数 $c$ 时成立，而第二条要求
$Q(\textrm{supp}\,P) = 1$。再把 $q = c\,p$ 在 $P$ 的支撑上求和（或积分），
就迫使 $c = 1$，从而 $q = p$（对密度，仍在一个概率为零的集合之外）。
$\blacksquare$

证明建立在一个想法上。在真相上取平均时，比值 $q/p$ 至多为 $1$，
所以它的对数平均至多为 $0$，等号只在 $q/p$ 完全不变（即 $q = p$）时成立。
一个模型只有在它正确时，才不付出额外惊异度。

Gibbs 不等式立刻解决我们留下未证的均匀上界。对 $k$ 个结果上的任意分布 $P$，
以及同一集合上的均匀分布 $U$，
$D_{\textrm{KL}}(P\|U) = \sum_i p_i \log(k\,p_i) = \log k - H(P)$，它非负，
并且只在 $P = U$ 时消失。

它也证明，条件化平均而言不能增加熵。把一对 $(X, Y)$ 的联合分布，
与其边缘分布之积相比较。对数比是
$\log \frac{p(x, y)}{p(x)\,p(y)} = \log p(y \mid x) - \log p(y)$，
它在联合分布下的期望是 $H(Y) - H(Y \mid X)$。因为那个期望是一个 KL 散度，

$$
H(Y) - H(Y \mid X) = D_{\textrm{KL}}(p_{X,Y} \,\|\, p_X\, p_Y) \ge 0,
$$

当且仅当 $X$ 与 $Y$ 独立时等号成立。平均而言，知道 $X$ 从不使 $Y$ 更不确定。
然而，一次*特定*的观察却可以。假设当 $X = 0$ 时 $Y$ 确定为反面，而当 $X = 1$
时 $Y$ 是一枚公平硬币，其中 $X = 1$ 五次里出现一次。总体上，$Y$ 以概率 $0.1$
落到正面，所以 $H(Y) = H_b(0.1) \approx 0.325$ 奈特。观察到 $X = 1$，
会把我们对 $Y$ 的不确定性抬到 $\ln 2 \approx 0.693$ 奈特，然而条件熵对 $X$
的两个结果取平均，给出 $H(Y \mid X) = 0.2 \cdot 0.693 \approx 0.139$ 奈特，
不到 $H(Y)$ 的一半。

### 交叉熵（Cross-Entropy）

分类器用 KL 散度的一个近亲来训练。从 $P$ 到 $Q$ 的*交叉熵*，是相信 $Q$
的人在从 $P$ 抽出的结果上的平均惊异度，

$$
\textrm{CE}(P, Q) = -\mathbb{E}_{x \sim P} [\log q(x)].
$$
:eqlabel:`eq_mdl-ce_def`

在期望里面加上再减去 $\log p(x)$——只要 $H(P)$ 有限，
这就是合法的——就把模型的惊异度拆成真相自己的熵，加上超出的散度：

$$
\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P\|Q).
$$
:eqlabel:`eq_mdl-ce_decomp`

因此，交叉熵是一块不可约的熵地板，加上一份非负的超出：由 Gibbs 不等式，
$\textrm{CE}(P, Q) \ge H(P)$，当且仅当 $Q = P$ 时等号成立。
对我们运行中的这一对，
$\textrm{CE}(P, Q) = -(0.6 \ln 0.2 + 0.3 \ln 0.5 + 0.1 \ln 0.3) = 1.294$
奈特，而 $H(P) = 0.898$ 奈特；它们的差 $0.396$ 奈特，
正是我们先前算出的 KL 散度。因为 $H(P)$ 不依赖于 $Q$，关于 $Q$ 最小化交叉熵，
等价于最小化 KL 散度。离散数据上的最大似然做的正是这件事：
它的平均负对数似然（negative log-likelihood），
就是从经验数据分布到模型的交叉熵（:numref:`subsec_mdl-nll-crossentropy`）。

:numref:`fig_mdl-code-length-bars` 在提问游戏里，对二进信源 $P$ 与均匀模型
$U = (\tfrac14, \tfrac14, \tfrac14, \tfrac14)$ 说明这一分解。按 $P$ 来提问，
平均要 $H_2(P) = 1.75$ 个问题。在均匀策略下问两个固定问题，要
$\textrm{CE}_2(P, U) = 2$ 个问题，因此浪费是 $D_{\textrm{KL}}(P\|U) = 0.25$
比特。因为一种提问策略就是一个二元码，
这些同样的数就是以每符号比特计的平均码字长度。
（对这一特定的对，反向散度 $D_{\textrm{KL}}(U\|P)$ 碰巧也等于 $0.25$ 比特，
这就是为什么我们先前用了另一对来说明 KL 散度是非对称的。）

![分解 :eqref:`eq_mdl-ce_decomp`，针对二进信源 $P = (\tfrac{1}{2}, \tfrac{1}{4}, \tfrac{1}{8}, \tfrac{1}{8})$ 与均匀模型 $U$，单位为比特。按 $P$ 来提问平均要 $H_2(P) = 1.75$ 个问题，问两个固定问题要 $\textrm{CE}_2(P, U) = 2.0$，浪费是 $D_{\textrm{KL}}(P\|U) = 0.25$ 比特。](../img/mdl-it-code-length-bars.svg)
:label:`fig_mdl-code-length-bars`

### KL 散度的链式法则（The Chain Rule for KL Divergence）
:label:`subsec_mdl-kl-chain-rule`

熵沿一对拆开：$(X, Y)$ 里的惊讶，等于 $X$ 里的惊讶，加上 $Y$ 里剩下的惊讶
（:numref:`subsec_mdl-joint-conditional-entropy`）。KL 散度以同样的方式拆开，
理由也相同。设 $P_{X,Y}$ 与 $Q_{X,Y}$ 是两个联合分布，分解为
$p(x, y) = p(x)\,p(y \mid x)$ 与 $q(x, y) = q(x)\,q(y \mid x)$。比值
$p(x, y)/q(x, y)$ 的对数于是是两项之和，在 $P_{X,Y}$ 下取期望，
就得到 KL 散度的*链式法则*：

$$
D_{\textrm{KL}}(P_{X,Y}\|Q_{X,Y}) = D_{\textrm{KL}}(P_X\|Q_X) + \mathbb{E}_{x \sim P_X}\big[D_{\textrm{KL}}(P_{Y \mid x}\|Q_{Y \mid x})\big].
$$
:eqlabel:`eq_mdl-kl-chain`

一个关于这对的错误模型，要为它对 $X$ 的误差付出代价，然后平均而言，再为 $X$
已知之后它对 $Y$ 的误差付出代价。注意，平均跑遍真相 $P_X$，而不是模型。
这个恒等式只是一行代数，然而本书其余部分依赖它的三条推论。

第一，KL 散度在独立坐标上相加。若 $X$ 与 $Y$ 在 $P$ 与 $Q$ 下都独立，
条件项不再依赖于 $x$，这一对的散度就是两个散度之和。因此，
从我们运行中的这一对独立抽取十次，就把 $P$ 与 $Q$ 分开 $10 \cdot 0.396 = 3.96$
奈特，这就是为什么长样本比短样本更能把两个分布区分开。第二，
两个联合分布之间的散度，至少是它们边缘分布之间的散度，因为由 Gibbs 不等式，
条件项非负。丢掉一个变量，只会让两个分布更难区分。隐变量模型依赖这一点：
数据与隐变量上的联合散度，在相差一个常数的意义下，就是它们能计算的目标，
并且它比单在数据上的散度多出条件项，即证据下界（evidence lower bound）的间隙
（:numref:`sec_mdl-latent-em-elbo`）。第三，把这条法则反复应用到一条序列，给出

$$
D_{\textrm{KL}}(P_{X_1, \ldots, X_n}\|Q_{X_1, \ldots, X_n}) = \sum_{i=1}^n \mathbb{E}_{x_{<i} \sim P}\big[D_{\textrm{KL}}(P_{X_i \mid x_{<i}}\|Q_{X_i \mid x_{<i}})\big],
$$

所以一个自回归（autoregressive）模型在整条序列上的超出损失，
是它在各步超出损失之和。因此，把每一个下一个词元（token）预测好，
与把整条序列建模好，是同一件事；:numref:`subsec_mdl-perplexity` 用这一分解，
从下方给每一个语言模型的损失定界。

## 分类损失（The Classification Loss）

在一个 $k$ 类分类问题里，单个样本的目标是把全部质量放在所记录标签 $y$
上的独热（one-hot）分布，而模型输出一个预测分布
$\mathbf{q} = (q_1, \ldots, q_k)$。它们之间的交叉熵 :eqref:`eq_mdl-ce_def`
塌缩成单独一项 $-\log q_y$，这不过是模型对观察到的标签的惊异度。对 $n$
个标签为 $y_i$、预测为 $\mathbf{q}_i$ 的样本取平均，就得到*交叉熵损失*

$$
|\textrm{CE} = -\frac{1}{n} \sum_{i=1}^n \log q_{i, y_i},
$$

以奈特度量。深度学习框架直接从 *logit* $\mathbf{z}$ 计算这个损失，
即那些未归一化得分，其 softmax 是 $\mathbf{q}$。
它们在内部施加数值稳定的 log-softmax，因为先形成概率，对大的 logit 可能上溢，
对非常负的 logit 可能下溢到 $\log 0$
（:numref:`subsec_softmax-implementation-revisited`；
:numref:`subsec_mdl-stable-softmax` 推导稳定形式）。在随后的小节里，
我们拆开这个损失关于数据中的噪声、概率校准（calibration）
以及软化目标告诉我们什么。

### 不可约损失（The Irreducible Loss）
:label:`subsec_mdl-irreducible-loss`

在本节开头，我们问过：当有一部分标签是错的时，损失能降到多低。
在一个固定的训练集上，答案没有信息量：一个大到足以记住数据集的网络，
可以拟合每一个所记录的标签，包括那些错的，并把训练损失推向零。
这个问题只有在模型未见过的新鲜样本上才有真正的内容，而在那里，
独热目标并不是全部真相。在真实数据里，标签很少是输入的确定性函数：
同一幅图像可能因为真正的歧义或标注错误而收到不同的标签。对一个输入
$\mathbf{x}$，真相是其标签从中抽出的条件分布，
而所记录的标签是从中抽出的单个样本。

假设输入 $\mathbf{x}$ 与标签 $y \in \{1, \ldots, k\}$ 服从一个联合分布，其中
$p(\cdot \mid \mathbf{x})$ 是标签的真实条件分布，而 $q(\cdot \mid \mathbf{x})$
是任意模型的预测。随着新鲜样本数增长，它们的平均损失收敛到它在
$(\mathbf{x}, y)$ 上的期望，我们称之为*总体损失*（population loss）。
没有任何模型能把这个总体损失推到低于给定输入时标签的平均熵。

**命题（不可约分类损失）。** *任何模型的总体交叉熵损失满足*

$$
\begin{aligned}
\mathbb{E}_{(\mathbf{x}, y)}\big[-\log q(y \mid \mathbf{x})\big]
&= \mathbb{E}_{\mathbf{x}}\big[H(p(\cdot \mid \mathbf{x}))\big]
+ \mathbb{E}_{\mathbf{x}}\big[D_{\textrm{KL}}\big(p(\cdot \mid \mathbf{x}) \,\|\, q(\cdot \mid \mathbf{x})\big)\big] \\
&\ge \mathbb{E}_{\mathbf{x}}\big[H(p(\cdot \mid \mathbf{x}))\big],
\end{aligned}
$$
:eqlabel:`eq_mdl-irreducible-loss`

*当且仅当对几乎每一个 $\mathbf{x}$（即对一个概率为零的集合之外的全部输入）
都有 $q(\cdot \mid \mathbf{x}) = p(\cdot \mid
\mathbf{x})$ 时，等号成立。*

**证明。** 以 $\mathbf{x}$ 为条件。对 $y$ 的内层期望是交叉熵
$\textrm{CE}(p(\cdot \mid \mathbf{x}), q(\cdot \mid \mathbf{x}))$，所以分解
:eqref:`eq_mdl-ce_decomp` 在每一个 $\mathbf{x}$ 处逐点适用（全部熵都有限，
至多为 $\log k$）。再对 $\mathbf{x}$ 取外层期望，就得到这个恒等式。
由 Gibbs 不等式，每一个 KL 项都非负，而非负项的平均消失，
当且仅当它们几乎全部为零。$\blacksquare$

这块地板是给定输入时标签的条件熵
（:numref:`subsec_mdl-joint-conditional-entropy`）。它是数据的内在性质：
任何架构（architecture）、额外训练数据或更长的训练日程都不能把它降低。
在本节的全部结果里，每当你读一条损失曲线，就该记住这一条。
三种情形说明它意味着什么：

* 一个预测均匀分布的模型，在每一个输入上都承受 $\ln k$ 的交叉熵，与标签无关，
  从而给出 $k = 10$ 时熟悉的 $2.30$ 奈特。
* 当标签是输入的确定性函数时，每一个 $H(p(\cdot \mid \mathbf{x}))$ 都是零，
  完美模型达到损失 $0$。
* 在对称标签噪声下，干净类别由输入决定，而所记录标签以概率 $1 - \rho$
  与干净类别相符，并以概率 $\rho/(k-1)$ 落到其余 $k - 1$ 个类别中的每一个。
  在每一个输入处，条件熵是
  $H = -(1-\rho)\log(1-\rho) - \rho\log\tfrac{\rho}{k-1} = H_b(\rho) + \rho\log(k-1)$
  。
  对 $\rho = 0.1$ 与 $k = 10$，这块地板是 $0.325 + 0.220 = 0.545$ 奈特。只要
  $1 - \rho > \rho/(k-1)$，预测干净类别仍然最优，
  因此可达到的最高准确率（accuracy）是 $1 - \rho$（这里是 $90\%$）。

在运行下一个单元之前，先停下来猜一猜：在这种有噪声的设定里，一个把概率 $0.99$
赋给干净类别的自信预测器，损失是多少。它十次里对九次，并且每次都几乎确定。
代码把它与均匀预测器以及 *Bayes 预测器*（Bayes predictor）相比较，
后者报告真实条件分布 $q = p$。

```{.python .input #mdl-information-theory-the-irreducible-loss}
k, rho = 10, 0.1
p_noisy = np.array([1 - rho] + [rho / (k - 1)] * (k - 1))  # clean class first
predictors = {'uniform': np.full(k, 1 / k),
              'confident 0.99': np.array([0.99] + [0.01 / (k - 1)] * (k - 1)),
              'Bayes q = p': p_noisy}
print(f'floor = H(p) = {entropy(p_noisy):.3f} nats')
for name, q_hat in predictors.items():
    ce = float(-np.dot(p_noisy, np.log(q_hat)))
    print(f'{name:15s} CE = {ce:.3f} nats')
```

过度自信的预测器承受 $0.689$ 的损失，远在地板之上：
每一个被翻转的标签都让它惊讶，而它的高置信度（confidence）
在那十分之一被翻转的标签上付出的代价，远大于它在其余标签上的所得。
只有 Bayes 预测器到达地板。

我们现在可以回答开篇的问题：最终损失 $0.6$ 算好吗？在干净标签上，地板是零，
$0.6$ 仍给更好的模型留下很大空间。然而在这些有噪声的标签上，它落在离地板
$0.06$ 奈特之内，几乎没有留下空间。停在地板上的平台，不过是数据的性质；
只有停在地板之上的平台，才指向模型或其训练的局限。记住，
这一切都适用于新鲜数据。在一份留出的划分上，*低于*
地板的损失不可能来自更好的模型，练习
:exref:`ex_mdl-information-theory-label-noise-floor` 问它反而标志着什么。

到目前为止，我们为一个单一惩罚（$-\log q_y$）、未经改动的独热标签，
以及可数结果，推导了损失地板。在本节余下部分，我们依次放松这三条假设，
考察其他惩罚、软化目标，以及连续的实值结果。

### 恰当评分规则（Proper Scoring Rules）

损失地板只由真实条件概率达到，
而这正是我们若打算把分类器的输出解释为概率时所要的性质。
决策论（decision theory）给这一性质起了名字。一条*评分规则*（scoring rule）
在类别 $y$ 实际发生时，为报告概率向量 $\mathbf{q}$ 赋予惩罚 $S(\mathbf{q}, y)$
。若如实报告是最优的，这条规则就是*恰当的*（proper）：当标签服从 $\mathbf{p}$
时，期望惩罚 $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ 由报告
$\mathbf{q} = \mathbf{p}$ 达到最小。若这份如实报告是唯一的极小值点，它就是
*严格恰当的*（strictly proper）。交叉熵损失是*对数得分*（log score）
$S(\mathbf{q}, y) = -\log q_y$，而 Gibbs 不等式表明它是严格恰当的：
它的期望惩罚是 $\textrm{CE}(\mathbf{p}, \mathbf{q})$，在
$\mathbf{q} = \mathbf{p}$ 处唯一达到最小。

因此，在一个丰富到足以包含真相的模型类上的总体最优处，
用交叉熵训练的分类器输出真实条件概率。特别地，它的预测是*校准的*（calibrated）
：在模型对某一给定类别预测概率 $0.8$ 的全部输入里，该类别实际出现 $80\%$
的时候。（有限训练集或受限的模型类，在实践中仍可能让训练好的网络失准。）

对数得分并不是唯一的严格恰当评分规则。*Brier 得分*（Brier score）
$S(\mathbf{q}, y) = \sum_j (q_j - \mathbf{1}(j = y))^2$ 也是严格恰当的，
并且与对数得分不同，它对自信的错误施加有界惩罚，而 $-\log q_y$ 在那里发散
:cite:`Gneiting.Raftery.2007`。练习
:exref:`ex_mdl-information-theory-scoring-rule-is-strictly` 计算它的超出惩罚，
并考察一条看似合理、结果却并不恰当的规则。

### 标签平滑（Label Smoothing）

到目前为止，我们的训练目标一直是独热标签。把它换成一个更软的目标，
既改变损失向 logit 提出的要求，也改变它的地板落在哪里，
并且这样做有一个实际理由。独热目标要求 softmax 层实际上无法产生的东西：
要把概率 $1$ 赋给真实类别，它的 logit 必须比其余全部 logit 大无穷。结果是，
损失没有有限的极小值点，梯度下降（gradient descent）只要训练还在跑，
就继续把 logit 推得更开。*标签平滑* :cite:`Szegedy.Vanhoucke.Ioffe.ea.2016`
通过把独热目标 $\mathbf{e}_y$ 与全部 $k$ 个类别上均匀分布的一份 $\epsilon$
混合，来修复这一点：

$$
\mathbf{p}^\epsilon = (1 - \epsilon)\, \mathbf{e}_y + \frac{\epsilon}{k}\, \mathbf{1}.
$$
:eqlabel:`eq_mdl-label-smoothing-target`

在这个目标下，真实类别收到概率 $1 - \epsilon +
\epsilon/k$，而每一个其他类别收到 $\epsilon/k
$。训练目标是针对这个平滑目标的普通交叉熵 $\textrm{CE}(\mathbf{p}
^\epsilon, \mathbf{q})
$（与 :numref:`sec_training_recipes` 所用的同一损失）。它在 $\mathbf{q}
= \mathbf{p}^\epsilon$ 处达到最小，
而 softmax 可以用真实类别的 logit 与每一个竞争 logit 之间的有限间隙来达到：

$$
z_y - z_j = \log\frac{1 - \epsilon + \epsilon/k}{\epsilon/k}
= \log\!\Big(1 + \frac{k(1-\epsilon)}{\epsilon}\Big).
$$

对 $k = 10$ 个类别与 $\epsilon = 0.1$，这个最优 logit 间隙是
$\ln 91 \approx 4.51$，而最优处的损失等于平滑目标的熵，
$H(\mathbf{p}^\epsilon) = 0.500$ 奈特。

看看没有平滑时 logit 漂移得有多快，是有教益的。
考虑一个 logit 从零开始的单个样本，由步长（step size）为 $1$ 的梯度下降更新。
交叉熵关于 logit 的梯度是 $\mathbf{q} - \mathbf{p}^\epsilon$。在独热目标下，
全部错误类别保持并列，每一步把真实类别与其余类别之间的间隙 $g$ 加宽
$(1 - q_y) + q_j = k/(e^g + k - 1)$，一旦 $g$ 很大，这大约是 $k e^{-g}$。把
$g$ 增加 $k e^{-g}$，就把 $e^g$ 乘上 $e^{k e^{-g}} \approx 1 + k e^{-g}$，
从而每一步大约给 $e^g$ 加上 $k$。因此在 $t$ 步之后，我们预期 $e^g \approx kt$
，或 $g \approx \ln(kt)$。间隙从不停止增长，尽管它的增长是对数的：
十倍多的步数只加上 $\ln 10 \approx 2.30$。在 $10{,}000$ 步之后，我们预期
$g \approx \ln 10^5 \approx 11.51$。下一个单元既在没有平滑、
也在有平滑的情况下运行这次梯度下降。

```{.python .input #information-theory-label-smoothing}
k, checkpoints = 10, (10, 100, 1000, 10000)
for eps in (0.0, 0.1):
    p_eps = np.full(k, eps / k)
    p_eps[0] += 1 - eps                   # the true class first
    z = np.zeros(k)                       # the logits of one example
    for step in range(1, checkpoints[-1] + 1):
        q = np.exp(z - z.max())
        z -= q / q.sum() - p_eps          # gradient step, step size 1
        if step in checkpoints:
            log_q = z - z.max() - np.log(np.exp(z - z.max()).sum())
            print(f'eps = {eps}  step {step:5d}  gap = {z[0] - z[1]:5.2f}  '
                  f'loss = {-p_eps @ log_q:.4f}')
print(f'optimum for eps = 0.1: gap = ln 91 = {math.log(91):.2f}, '
      f'loss = H(p_eps) = {entropy(p_eps):.4f}')
```

在独热目标下，logit 间隙达到 $4.29$、$6.87$、$9.21$ 与 $11.51$。我们的近似
$\ln(kt)$ 预测 $4.61$、$6.91$、$9.21$ 与 $11.51$：
实际间隙一开始略低于估计（那里 $k e^{-g}$ 仍然粗糙），并从 $1{,}000$
步起吻合到两位小数。与此同时，损失继续一点点下降，却从未到达零。
在一个大到足以拟合其训练集的神经网络里，这种无界漂移表现为权重持续增长，
以及在每一个训练样本上、包括标错的那些，预测概率都接近 $1$。相比之下，在
$\epsilon = 0.1$ 时，间隙到第 $100$ 步就停在 $4.51$ 并保持在那里，而损失停在
$0.500$。

训练现在有一个有限的最优，尽管对一个平滑过的模型必须小心解释。
即使它毫无误差地预测平滑目标，它的训练损失也停在 $H(\mathbf{p}^\epsilon)$，
而不是零。此外，它的输出不再是真实条件概率：任何类别都不能收到大于
$1 - \epsilon + \epsilon/k$ 的概率（这里是 $0.91$）。在实践中，
$\epsilon = 0.1$ 是标准选择，:numref:`sec_training_recipes` 的训练配方采用它。
练习 :exref:`ex_mdl-information-theory-label-smoothing`
探讨标签平滑对错误类别的 logit 做了什么。

### 知识蒸馏（Knowledge Distillation）
:label:`subsec_mdl-distillation`

软目标也可以来自另一个训练好的模型。*知识蒸馏*（knowledge distillation）
:cite:`Hinton.Vinyals.Dean.2015` 训练一个紧凑的*学生*（student）网络，
去模仿一个更大的*教师*（teacher）网络[，一种在 :numref:`sec_lm_distillation`
里应用于语言模型的做法]{.content-visible when-profile="staging"}。
学生不是在独热标签上训练，而是在教师对各类别的完整概率分布上训练。
手写的“2”比它像“0”更像“7”，这一信息被独热标签丢掉了；
它活在教师对错误类别的 logit 里。（练习
:exref:`ex_mdl-information-theory-label-smoothing` 问，
为什么用标签平滑训练的教师传递的这种信息更少。）

与任何固定目标分布一样，当学生再现目标本身时，损失达到最小，所以分解
:eqref:`eq_mdl-ce_decomp` 在这里并不增加新东西。需要解释的是损失的尺度，
它带着一个乍看任意的因子。

因为训练良好的教师的 softmax 输出几乎是独热的，它赋给错误类别的概率通常太小，
对学生施加不了多少拉力。因此我们先把两个分布都*软化*：在施加 softmax 之前，
把 logit 除以一个*温度* $\tau > 0$：

$$
p_j^{(\tau)} = \mathrm{softmax}(\mathbf{z}^{\textrm{tea}}/\tau)_j, \qquad
q_j^{(\tau)} = \mathrm{softmax}(\mathbf{z}^{\textrm{stu}}/\tau)_j.
$$

取 $\tau > 1$ 会压缩 logit 之间的间隙，并把概率质量移向错误类别。
蒸馏损失是这些软化分布之间的 KL 散度，再乘以 $\tau^2$：

$$
\mathcal{L}_{\textrm{distill}}
= \tau^2\, D_{\textrm{KL}}\big(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\big).
$$
:eqlabel:`eq_mdl-distill-loss`

这个损失消失，当且仅当学生匹配软化后的教师。要看为什么需要因子 $\tau^2$，
让我们对未缩放的 KL 项关于一个学生 logit 求导。只有交叉熵部分
$-\sum_j p_j^{(\tau)} \log q_j^{(\tau)}$ 依赖于学生，而温度 $\tau$
下 log-softmax 的导数，是熟悉的 softmax 减目标表达式再乘以 $1/\tau$：

$$
\frac{\partial}{\partial z^{\textrm{stu}}_j}
D_{\textrm{KL}}\big(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)}\big)
= \frac{1}{\tau}\big(q_j^{(\tau)} - p_j^{(\tau)}\big).
$$

因此，每一个学生 logit 都被该类别上学生与教师软化概率之差推动，再除以 $\tau$。

在高温度下，那个概率差本身也缩小。减去平均 logit $\bar z$ 不改变 softmax，
而对大的 $\tau$，我们可以把
$e^{(z_j - \bar z)/\tau} \approx 1 + (z_j - \bar z)/\tau$ 展开到一阶。
因为中心化偏差 $z_j - \bar z$ 之和为零，softmax 的分母大约是 $k$，给出
$\mathrm{softmax}(\mathbf{z}/\tau)_j \approx \tfrac{1}{k}\big(1 + (z_j - \bar z)/\tau\big)$
。因此，$q_j^{(\tau)} - p_j^{(\tau)}$ 按 $1/\tau$ 缩小，而未缩放的梯度按
$1/\tau^2$ 缩小：

$$
\frac{1}{\tau}\big(q_j^{(\tau)} - p_j^{(\tau)}\big)
\;\approx\; \frac{1}{k\,\tau^2}\Big(\big(z^{\textrm{stu}}_j - \bar z^{\textrm{stu}}\big)
- \big(z^{\textrm{tea}}_j - \bar z^{\textrm{tea}}\big)\Big).
$$

把损失乘以 $\tau^2$，就抵消这种衰减，并在 $\tau$ 变化时保持梯度大小大致恒定。
这种稳定性在实践中必不可少，因为蒸馏损失很少单独使用：它通常以一个固定权重，
加到硬标签上的标准交叉熵损失上。没有 $\tau^2$ 因子，调节 $\tau$
会无意中改变两个损失的相对权重。有了它，
温度只控制学生看到教师那些小的错误类别概率的多少。

让我们用教师 logit $(5, 2, -1)$ 与学生 logit $(3, 3, 0)$ 数值地核验这一缩放。
两个向量的均值都是 $2$，所以 $\tau^2$ 乘以梯度应当收敛到
$\tfrac13\big((1, 1, -2) - (3, 0, -3)\big) = (-0.667, 0.333, 0.333)$，
其范数（norm）为 $0.816$。在下面的单元里，
我们用自动微分（automatic differentiation）
计算未缩放 KL 项在五个温度上的梯度，并比较乘以 $\tau^2$ 前后它的范数。

```{.python .input #information-theory-distillation}
#@tab mxnet
z_tea = mnp.array([5.0, 2.0, -1.0])
z_stu = mnp.array([3.0, 3.0, 0.0])
z_stu.attach_grad()                   # every backward() overwrites the grad
print(' tau  |grad|  |tau^2 grad|  tau^2 grad')
for tau in (1.0, 2.0, 5.0, 10.0, 20.0):
    with autograd.record():
        p_tau = npx.softmax(z_tea / tau)
        kl = (p_tau * (mnp.log(p_tau) - npx.log_softmax(z_stu / tau))).sum()
    kl.backward()
    g = z_stu.grad.asnumpy()
    print(f'{tau:4.0f}  {np.linalg.norm(g):.4f}  '
          f'{np.linalg.norm(tau**2 * g):12.3f}  {np.round(tau**2 * g, 3)}')
limit = (z_stu - z_stu.mean()) - (z_tea - z_tea.mean())
limit = limit.asnumpy() / len(limit)
print(f'limit {"":6s}  {np.linalg.norm(limit):12.3f}  {np.round(limit, 3)}')
```

```{.python .input #information-theory-distillation}
#@tab pytorch
z_tea = torch.tensor([5.0, 2.0, -1.0])
z_stu = torch.tensor([3.0, 3.0, 0.0], requires_grad=True)
print(' tau  |grad|  |tau^2 grad|  tau^2 grad')
for tau in (1.0, 2.0, 5.0, 10.0, 20.0):
    p_tau = torch.softmax(z_tea / tau, 0)
    kl = (p_tau * (torch.log(p_tau) - torch.log_softmax(z_stu / tau, 0))).sum()
    g = torch.autograd.grad(kl, z_stu)[0].numpy()
    print(f'{tau:4.0f}  {np.linalg.norm(g):.4f}  '
          f'{np.linalg.norm(tau**2 * g):12.3f}  {np.round(tau**2 * g, 3)}')
limit = (z_stu - z_stu.mean()) - (z_tea - z_tea.mean())
limit = limit.detach().numpy() / len(limit)
print(f'limit {"":6s}  {np.linalg.norm(limit):12.3f}  {np.round(limit, 3)}')
```

```{.python .input #information-theory-distillation}
#@tab tensorflow
z_tea = tf.constant([5.0, 2.0, -1.0])
z_stu = tf.Variable([3.0, 3.0, 0.0])
print(' tau  |grad|  |tau^2 grad|  tau^2 grad')
for tau in (1.0, 2.0, 5.0, 10.0, 20.0):
    with tf.GradientTape() as tape:
        p_tau = tf.nn.softmax(z_tea / tau)
        kl = tf.reduce_sum(
            p_tau * (tf.math.log(p_tau) - tf.nn.log_softmax(z_stu / tau)))
    g = tape.gradient(kl, z_stu).numpy()
    print(f'{tau:4.0f}  {np.linalg.norm(g):.4f}  '
          f'{np.linalg.norm(tau**2 * g):12.3f}  {np.round(tau**2 * g, 3)}')
limit = (z_stu - tf.reduce_mean(z_stu)) - (z_tea - tf.reduce_mean(z_tea))
limit = limit.numpy() / len(limit)
print(f'limit {"":6s}  {np.linalg.norm(limit):12.3f}  {np.round(limit, 3)}')
```

```{.python .input #information-theory-distillation}
#@tab jax
z_tea = jnp.array([5.0, 2.0, -1.0])
z_stu = jnp.array([3.0, 3.0, 0.0])

def distill_kl(z_stu, z_tea, tau):
    p_tau = jax.nn.softmax(z_tea / tau)
    return (p_tau * (jnp.log(p_tau) - jax.nn.log_softmax(z_stu / tau))).sum()

print(' tau  |grad|  |tau^2 grad|  tau^2 grad')
for tau in (1.0, 2.0, 5.0, 10.0, 20.0):
    g = np.asarray(jax.grad(distill_kl)(z_stu, z_tea, tau))
    print(f'{tau:4.0f}  {np.linalg.norm(g):.4f}  '
          f'{np.linalg.norm(tau**2 * g):12.3f}  {np.round(tau**2 * g, 3)}')
limit = (z_stu - z_stu.mean()) - (z_tea - z_tea.mean())
limit = np.asarray(limit) / len(limit)
print(f'limit {"":6s}  {np.linalg.norm(limit):12.3f}  {np.round(limit, 3)}')
```

没有 $\tau^2$ 因子，梯度会塌缩：它的范数从 $\tau = 1$ 时的 $0.64$ 降到
$\tau = 20$ 时的 $0.0021$，大约小了三百倍，而 $\tau$
的最后一次加倍大约把它除以四，正如 $1/\tau^2$ 所预测。计入该因子后，
范数保持在 $0.64$ 与 $0.92$ 之间。它略微超过渐近极限 $0.816$，在 $\tau = 5$
附近达到峰值，然后以 $1/\tau$ 量级的速率慢慢回落（在 $\tau = 20$ 时仍读到
$0.854$）。还要注意，在 $\tau = 1$ 时损失退化为普通 KL 散度，
而对一个独热教师（其熵为零），它变成普通交叉熵损失，
所以标准监督学习是一个特例。

## 密度的熵与 KL 散度（Entropy and KL Divergence for Densities）

到目前为止，每一个结果都是离散且可数的。相比之下，回归（regression）
目标是由概率密度描述的实数，所以求和变成积分。KL 散度完整地经受住这一过渡，
熵却没有：连续熵可以变成负的，并且依赖于变量被度量的单位。因此，
连续模型的负对数似然损失可以落到零以下，并且每当我们重新缩放数据，
它的地板就会移动。仍保留绝对含义的，是地板之上的超出，以及随之而来的、
在同一数据上评估的任意两个模型之间的损失差。（初读时，你可以跳过这三小节，
从本节最后一段继续。）

### 微分熵（Differential Entropy）
:label:`subsec_mdl-differential-entropy`

对一个密度为 $p$ 的连续随机变量 $X$，把离散熵里的求和换成积分，就得到*微分熵*
：

$$
h(X) = -\int p(x) \log p(x) \,dx.
$$
:eqlabel:`eq_mdl-diff-ent-def`

这是期望的负对数密度，而密度值并不是概率：它们携带 $1/x$ 的单位，
并且很容易超过 $1$。我们用小写 $h$ 把微分熵与离散的 $H$ 区分开，
因为两者的行为相当不同。

最简单的例子已经说明原因。$[0, a]$ 上的均匀密度在整个区间上等于 $1/a$，所以
$h = -\int_0^a \tfrac1a \log \tfrac1a \,dx = \log a$。当 $a = \tfrac12$ 时，
这给出 $-\ln 2 \approx -0.693$ 奈特，一个任何离散分布都永远不会有的负熵。
更糟的是，把同一长度改用厘米而不是米来度量，会把 $a$ 乘以 $100$，并给 $h$
加上 $\ln 100 \approx 4.61$ 奈特，尽管底下的不确定性一点也没有改变。

同样一类移动，在任何光滑换元（change of variables）下都会发生。若 $y = g(x)$
可逆且导数为 $g'$，则 $Y$ 在 $g(x)$ 处的密度是 $p_X(x)/\lvert g'(x)\rvert$，
因此

$$
h(Y) = h(X) + \mathbb{E}\big[\log\lvert g'(X)\rvert\big].
$$

对随机向量 $\mathbf{x} \in \mathbb{R}^n$，
定义与这条变换法则都保持完全相同的形式，只是积分跑遍 $\mathbb{R}^n$，
并用雅可比行列式（Jacobian determinant）
$\lvert\det \partial g/\partial \mathbf{x}\rvert$ 替换 $\lvert g'\rvert$。
拉伸一个变量会增加它的微分熵，而压缩它会把熵无界地往下推。正如我们将在
:numref:`subsec_mdl-gaussian-max-entropy` 推导的，标准差为 $\sigma$
的高斯（Gaussian）具有微分熵 $h = \tfrac12 \log(2\pi e \sigma^2)$，一旦
$\sigma < (2\pi e)^{-1/2} \approx 0.24$，它就变成负的。

幸运的是，KL 散度并不共享这种对单位的敏感性。若我们对数据密度 $p$ 与模型密度
$q$ 施加同一个换元，两者都被同一个雅可比因子相除，而它在比值 $p/q$ 里面消去。
因此 KL 散度对可逆重参数化（reparameterization）不变。例如，对 $[0, a_1]$
上的均匀密度 $p_1$ 与 $[0, a_2]$ 上的 $p_2$，且 $a_1 \le a_2$，
$\int p_1 \log(p_1/p_2)\,dx = \log(a_2/a_1)$：对 $a_1 = \tfrac12$ 与 $a_2 = 1$
，无论用米还是厘米度量，这都是 $\ln 2 \approx 0.693$ 奈特。
用来训练连续模型的交叉熵 $-\mathbb{E}_P[\log q]$ 与 $h$ 移动同一个常数，
而因为那个常数不依赖于模型，梯度与极小值点都保持不变。只要 $h(p)$ 有限，分解
:eqref:`eq_mdl-ce_decomp` 仍然成立，只是用 $h$ 代替 $H$，
所以密度上的最大似然在总体水平上最小化
$D_{\textrm{KL}}(p\|q_{\boldsymbol\theta})$。

还要注意，微分熵并不是细箱化下离散熵的简单极限。把实直线划分成宽度为 $\Delta$
的格子，并让 $X_\Delta$ 记录 $X$ 落在哪一格。对格子 $i$ 内的一点 $x_i$，
$P(X_\Delta = i) \approx p(x_i)\Delta$，并且

$$
H(X_\Delta) + \log \Delta \to h(X) \quad \textrm{as } \Delta \to 0
$$

只要 $p$ 足够正则，使黎曼和（Riemann sum）收敛到积分（例如，当 $p$ 连续，并且
$p$ 与 $p \log p$ 都黎曼可积（Riemann integrable））。离散熵 $H(X_\Delta)$
本身像 $\log(1/\Delta)$ 那样发散，因为更细的网格总是要求更多是/否问题，而
$h(X)$ 是减去这种增长之后剩下的有限偏移。对 $[0, 1]$ 上的均匀密度，取
$\Delta = \tfrac18$，八个格子同样可能，所以 $H_2(X_\Delta) = 3$ 比特，而
$\log_2 \Delta = -3$，它们之和是 $0 = h$。练习
:exref:`ex_mdl-information-theory-quantized-entropy` 证明这一极限，
并在一个高斯上数值地检验它。

### 高斯之间的 KL 散度（KL Divergence Between Gaussians）

当一个回归模型连同其不确定性一起预测一个实数时，它最常输出一个高斯：
一个均值和一个方差（variance）。把这样一个模型与数据相比较，
或把两个高斯模型彼此相比较，需要两个高斯之间的 KL 散度，
它有一个干净的闭式（closed form）。对 $P = \mathcal{N}(\mu_1, \sigma_1^2)$ 与
$Q = \mathcal{N}(\mu_2, \sigma_2^2)$，

$$
D_{\textrm{KL}}\!\left(\mathcal{N}(\mu_1,\sigma_1^2) \,\big\|\, \mathcal{N}(\mu_2,\sigma_2^2)\right)
= \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}.
$$
:eqlabel:`eq_mdl-gaussian_kl`

这个公式把标准差的对数比，与 $P$ 的方差和平方均值误差合在一起，
后两者都相对于模型的方差 $\sigma_2^2$ 来度量。正如 Gibbs 不等式所保证的，
它非负，并且只在 $\mu_1 = \mu_2$ 且 $\sigma_1 = \sigma_2$ 时消失。
它也明显是非对称的，因为 $\sigma_1$ 与 $\sigma_2$ 以不同方式进入。练习
:exref:`ex_mdl-information-theory-gaussian-kl` 直接从定义推导这一表达式。

从最简单的情形开始：方差相等的单位均值平移，$P = \mathcal{N}(0, 1)$ 与
$Q = \mathcal{N}(1, 1)$。这里公式在任一方向都化为
$(\mu_1 - \mu_2)^2/(2\sigma^2) = \tfrac12$ 奈特。现在改让方差不同：取
$P = \mathcal{N}(0, 1)$ 与 $Q = \mathcal{N}(0, 4)$，所以 $\sigma_2 = 2$。
代入给出 $D_{\textrm{KL}}(P\|Q) = \ln 2 + \tfrac18 - \tfrac12 \approx 0.318$
奈特，而反方向给出
$D_{\textrm{KL}}(Q\|P) = -\ln 2 + 2 - \tfrac12 \approx 0.807$ 奈特，大了 $2.5$
倍以上。

:numref:`fig_mdl-kl-integrand` 揭示每一个散度从哪里来。在两个方向上，
被积函数都在 $|x| = (8 \ln 2/3)^{1/2} \approx 1.36$ 处变号，那里两个密度相交。
在面板 (a) 里，宽模型解释窄数据：它在核心（$|x| < 1.36$，贡献 $+0.424$）
太惊讶，而在尾部比真相略不惊讶（贡献 $-0.106$）。在面板 (b) 里，
窄模型必须解释宽数据：核心贡献 $-0.240$，
而尾部——那里窄模型给实际发生的结果赋予微小概率——贡献可观的 $+1.046$。

![$\mathcal{N}(0,1)$ 与 $\mathcal{N}(0,4)$ 之间的 KL 散度从哪里来。(a) 由宽模型解释的窄分布：正的核心与略负的尾部之和为 $0.318$ 奈特。(b) 由窄模型解释的宽分布：窄模型赋予很小概率的尾部贡献 $1.05$ 奈特，对照核心的 $-0.24$，总计 $0.807$。两个方向上都在 $|x| = 1.36$ 处变号。](../img/mdl-it-kl-integrand.svg)
:label:`fig_mdl-kl-integrand`

窄模型被宽数据惊讶的程度，远大于宽模型被窄数据惊讶的程度。一般地，
每当发生它几乎已经排除的结果，KL 散度就严厉惩罚一个模型；
而当模型只是把额外概率铺到没有数据出现的区域时，惩罚保持温和。
这种非对称对沿一个方向而不是另一个方向拟合生成模型（generative model）
意味着什么，是 :numref:`sec_mdl-fwd-vs-rev-kl` 的主题。

这个定义也提示一种一般办法，在没有闭式时估计 KL 散度：从 $P$ 抽取样本，并对
$\log p(x) - \log q(x)$ 取平均。因为后面我们会依赖基于样本的估计，
值得在这一对高斯上检查它们有多准。下一个单元同时实现闭式，
以及蒙特卡洛（Monte Carlo）估计器连同它的标准误（standard error）。

```{.python .input #information-theory-example-1}
def gaussian_kl(mu1, sigma1, mu2, sigma2):
    """Closed-form KL(N(mu1, sigma1^2) || N(mu2, sigma2^2)), in nats."""
    return (math.log(sigma2 / sigma1)
            + (sigma1 ** 2 + (mu1 - mu2) ** 2) / (2 * sigma2 ** 2)
            - 0.5)

def gaussian_log_pdf(x, mu, sigma):
    """Log-density of N(mu, sigma^2) at x."""
    return (-0.5 * math.log(2 * math.pi * sigma ** 2)
            - (x - mu) ** 2 / (2 * sigma ** 2))

def mc_kl(mu1, sigma1, mu2, sigma2, n=200000):
    """Monte Carlo estimate of the same KL from n samples x ~ P, with its
    standard error."""
    x = np.random.default_rng().normal(loc=mu1, scale=sigma1, size=n)
    r = gaussian_log_pdf(x, mu1, sigma1) - gaussian_log_pdf(x, mu2, sigma2)
    return float(r.mean()), float(r.std() / math.sqrt(n))
```

对均值平移，我们可以事先预测估计器的精度。对数比是
$\log p(x) - \log q(x) = \tfrac12 - x$，它在 $P$ 下的方差为 $1$，所以
$n = 2 \cdot 10^5$ 个样本的平均具有标准误 $1/\sqrt{n} = 0.0022$。

然而，对方差不同的那一对，两个方向并不同样容易估计。在相差一个符号的意义下，
两者都对同一个函数取平均，$\ln 2 - \tfrac38 x^2$，但一个从窄高斯抽样，
另一个从宽高斯抽样，那里 $x^2$ 的起伏大四倍。让我们估计全部三个散度并检查。

```{.python .input #information-theory-example-2}
pairs = {'N(0,1) || N(1,1)': (0.0, 1.0, 1.0, 1.0),
         'N(0,1) || N(0,4)': (0.0, 1.0, 0.0, 2.0),
         'N(0,4) || N(0,1)': (0.0, 2.0, 0.0, 1.0)}
print(f'{"P || Q":18s} {"closed":>7s} {"sampled":>8s} {"std err":>8s}')
for name, args in pairs.items():
    estimate, std_err = mc_kl(*args)
    print(f'{name:18s} {gaussian_kl(*args):7.4f} {estimate:8.4f} {std_err:8.4f}')
```

标准误出来是 $0.0022$、$0.0012$ 与 $0.0047$，
并且每一个估计都落在闭式的几个标准误之内。注意，从宽高斯抽样的方向，
比它的反向嘈杂四倍，这意味着要达到同样精度，它需要十六倍的样本。
:numref:`fig_mdl-kl-integrand` 的面板 (b) 解释了原因：
这个散度的大部分来自尾部，那里对数比很大，而样本稀疏。我们将在
:numref:`sec_mdl-mi-estimation` 以大得多的规模再次遇到同样的抽样困难。

### 最大熵与高斯（Maximum Entropy and the Gaussian）
:label:`subsec_mdl-gaussian-max-entropy`

在有限集上，均匀分布使不确定性最大。实直线上哪一个密度扮演同样的角色？
没有任何约束时，没有一个能：没有密度能在整个 $\mathbb{R}$ 上均匀，
而拉伸一个密度会无限制地抬高它的微分熵。
假设我们改为固定高斯模型所报告的两个矩（moment），均值 $\mu$ 与方差 $\sigma^2$
。在具有这两个矩的全部密度里，高斯具有最大的微分熵。在这个精确意义上，
一个高斯噪声模型做出最少的假设：它承诺一个均值和一个方差，此外什么也不承诺。

证明模仿我们对均匀上界的一行论证，只多一个转折。在离散情形，
$-\log u(x) = \log k$ 在全部结果上是常数，所以每一个分布 $P$
到均匀模型的交叉熵都是同一个 $\log k$。这里，设 $\varphi$ 表示均值为 $\mu$、
方差为 $\sigma^2$ 的高斯密度。它的惊异度
$-\log \varphi(x) = \tfrac{1}{2}\log(2\pi\sigma^2) + \tfrac{(x-\mu)^2}{2\sigma^2}$
不再是常数，但它是 $x$ 的二次函数，
而二次函数的期望只通过我们固定的那两个矩依赖于 $P$。对每一个均值为 $\mu$、
方差为 $\sigma^2$ 的密度 $P$，

$$
\textrm{CE}(P, \varphi)
= \tfrac{1}{2}\log(2\pi\sigma^2) + \frac{\mathbb{E}_P\big[(x-\mu)^2\big]}{2\sigma^2}
= \tfrac{1}{2}\log(2\pi\sigma^2) + \tfrac{1}{2}
= \tfrac{1}{2}\log(2\pi e \sigma^2).
$$

值得注意的是，到 $\varphi$ 的交叉熵并不依赖于是哪一个这样的 $P$ 生成了数据。
取 $P = \varphi$，交叉熵就化为熵，所以这个常数就是高斯自己的微分熵，
即我们先前引用的闭式。对任何其他具有相同矩的密度 $P$，分解
:eqref:`eq_mdl-ce_decomp`（用 $h$ 代替 $H$）与 Gibbs 不等式给出

$$
h(P) = \textrm{CE}(P, \varphi) - D_{\textrm{KL}}(P\|\varphi)
\leq \tfrac{1}{2}\log(2\pi e \sigma^2) = h(\mathcal{N}(\mu, \sigma^2)),
$$
:eqlabel:`eq_mdl-gaussian-max-entropy`

当且仅当 $P = \mathcal{N}(\mu, \sigma^2)$ 时等号成立。（若 $h(P) = -\infty$，
不等式平凡成立。）这一上界里的间隙 $D_{\textrm{KL}}(P\|\varphi)$
也有直接的解释：它是当数据不是高斯时，
最好的可能高斯模型所付出的超出损失（练习
:exref:`ex_mdl-information-theory-gaussian-excess`）。

均匀分布与高斯分布是同一条原则的两个实例。每当一个候选密度的惊异度，
在满足约束的每一个分布下都平均到同一个常数，该候选就在它们全部之中使熵最大。
:numref:`subsec_mdl-max-entropy-derivation` 对任意统计量的期望上的约束，
完整一般地建立这一结果，那里使熵最大的分布形成一个指数族（exponential family）
。非负整数 $\{0, 1, 2, \ldots\}$ 上的几何分布（geometric distribution）
是第三个例子：它的惊异度对结果是仿射的，所以它在具有给定均值的、
非负整数上的全部分布里使熵最大。

让我们退一步，看看还剩下什么未决。先前，离散模型 $Q'$
给一个实际发生的结果赋予零概率，使它的 KL 散度无穷；
:numref:`fig_mdl-kl-integrand` 的窄高斯几乎如此，
把它的大部分散度积在它几乎已经排除的尾部。
一个把几个随机数映射成一幅图像的生成模型，
把它的全部概率质量放在像素空间里的一张薄曲面上。
若真实数据并不落在那张精确的曲面上，无论曲面紧挨着数据经过，
还是离数据有数英里远，KL 散度都是无穷。:numref:`sec_mdl-divergences-distances`
表明，每一个由密度比 $p/q$ 建成的散度都共享这种盲目，而
:numref:`sec_mdl-test-functions-transport` 发展仍能区分近与远的比较度量。
还有一个问题更近在手边。先前我们数过是/否问题，并把它们读成二元码字，
但只对一个惊异度是整比特的二进信源。:numref:`sec_mdl-coding-compression`
为任意信源构造码，并问一个真实的压缩器能有多接近熵。

## 小结

交叉熵损失度量模型在数据上的平均惊异度。
它分解为数据的熵——任何模型都不能把它降低——加上从数据到模型的 KL 散度，
后者由 Gibbs 不等式从不取负值，并且只对真实分布消失。因此，
任何损失值都必须对照它的不可约地板来评判，即给定输入时标签的条件熵；
在新鲜数据上，只有真实条件概率才能到达它。当输入唯一决定标签时，这块地板是零；
在速率为 $\rho$ 的对称标签噪声下，它是 $H_b(\rho) + \rho \log(k-1)$。

以比特计，
有限信源的熵等于认定一个结果所需的平均是/否问题数（相差至多一个问题），并且对
$k$ 个结果至多为 $\log_2 k$。软化目标会移动最优：
标签平滑造成一个有限的最优 logit 间隙，以及一块正的损失地板；
而知识蒸馏匹配一个软化后的教师，因子 $\tau^2$ 在温度变化时保持梯度尺度稳定。
对连续密度，微分熵可以是负的，并随度量单位移动，
而 KL 散度以及交叉熵的极小值点都保持不变。

## 练习

1. **自信息的唯一性。** ● 证明自信息在相差一个尺度的意义下是唯一的：若
   $(0, 1]$ 上的一个严格递减函数 $I(p)$ 满足 $I(1) = 0$，并且对全部
   $p_1, p_2 \in (0, 1]$ 有 $I(p_1 p_2) = I(p_1) + I(p_2)$，则对某个常数
   $c > 0$ 有 $I(p) = -c \log p$。对 $t \geq 0$ 使用函数 $g(t) = I(e^{-t})$。
   :exlabel:`ex_mdl-information-theory-show-that-self-information`

1. [code] **标签噪声地板。** $k$ 个类别上的标签以概率 $1-\rho$ 正确，
   否则在其余 $k-1$ 个类别上均匀，并且与输入独立。
    1. 假设干净标签是输入的函数。证明任何分类器的总体交叉熵至少是
       $H_b(\rho) + \rho\log(k-1)$，最优预测就是有噪声的条件分布本身，
       并且每当 $1 - \rho > \rho/(k-1)$ 时，最优准确率是 $1-\rho$。
    1. 对 $k = 10$ 与 $\rho = 0.05, 0.1, 0.2$ 求值这块地板。
    1. 一位同事报告，在一个已知每一份划分都有 $10\%$
       这种噪声的 10 类数据集上，验证损失为 $0.40$ 奈特。列出可能的解释，
       并说明地板排除了其中哪些、没有排除哪些。
    1. 在 Fashion-MNIST 上训练 :numref:`sec_softmax_scratch` 的 softmax 回归，
       并把训练与测试标签的 $10\%$ 按这种方式翻转。把测试损失与 $0.545$
       相比较，把测试准确率与 $90\%$ 相比较。间隙很大。
       Fashion-MNIST 违反了 (a) 的哪一条假设，线性模型自己的误差又加上了什么，
       以及你如何估计真正适用的地板？
   :exlabel:`ex_mdl-information-theory-label-noise-floor`

1. **其他评分规则。** 一条评分规则 $S(\mathbf{q}, y)$ 是严格恰当的，
   若期望惩罚 $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ 在
   $\mathbf{q} = \mathbf{p}$ 处唯一达到最小。对对数得分，
   这一性质就是 Gibbs 不等式。
    1. 证明期望 Brier 得分——其中
       $S(\mathbf{q}, y) = \sum_j (q_j - \mathbf{1}(j = y))^2$
       ——比如实报告的期望 Brier 得分多出 $\|\mathbf{q} - \mathbf{p}\|^2$，
       从而 Brier 得分是严格恰当的 :cite:`Gneiting.Raftery.2007`。
    1. 线性得分 $S(\mathbf{q}, y) = -q_y$ 奖励放在所观察类别上的概率。
       哪一份报告使它的期望惩罚最小？线性得分是恰当的吗？
       一个用它训练的分类器，对一个标签以概率 $0.6$ 为类别 $1$、以概率 $0.4$
       为类别 $2$ 的输入，会报告什么？
   :exlabel:`ex_mdl-information-theory-scoring-rule-is-strictly`

1. **歧义输入上的标签平滑。** ● 标签平滑用目标
   :eqref:`eq_mdl-label-smoothing-target` 训练。
    1. 在训练分布里，一个输入 $\mathbf{x}$ 以概率 $p(y \mid \mathbf{x})$
       携带标签 $y$。证明这个输入的期望平滑损失由 $\mathbf{q}
       ^*(\cdot \mid \mathbf{x}) = (1 - \epsilon)\,
       p(\cdot \mid \mathbf{x}) + \tfrac{\epsilon}{k}\mathbf{1}
       $ 达到最小。如何从 $\mathbf{q}^*$ 恢复 $p(\cdot \mid \mathbf{x})$？
       极小值点能赋给一个类别的最大概率是多少？
    1. 对一个 logit 为 $\mathbf{z}$ 且
       $\mathbf{q} = \mathrm{softmax}(\mathbf{z})$ 的样本，
       $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ 关于 $z_j$ 的梯度是
       $q_j - p^\epsilon_j$。对 $\epsilon > 0$，
       证明在每一个驻点（stationary point）处，全部错误类别的 logit 都相等。
    1. 在独热目标（$\epsilon = 0$）下，关于一个错误类别 logit 的梯度是 $q_j$，
       并且损失没有驻点。证明对一个样本的 logit 做梯度下降，
       仍会缩小两个错误类别 logit 之间的间隙，并解释为什么这种缩小在
       $q_y \to 1$ 时停滞。在一个网络里，全部样本的 logit 都由共享特征计算。
       因此，在用 $\epsilon = 0$ 训练时，错误类别 logit 之间的哪些差能够幸存？
       为什么用 $\epsilon > 0$ 训练会把它们去掉？
    1. :citet:`Muller.Kornblith.Hinton.2019` 观察到，用标签平滑训练的教师，
       在蒸馏损失 :eqref:`eq_mdl-distill-loss` 下产生更差的学生。
       用 (b) 与 (c) 的结果解释这一观察。
   :exlabel:`ex_mdl-information-theory-label-smoothing`

1. [code] **高温度下的蒸馏。** ●
   :citet:`Hinton.Vinyals.Dean.2015` 在他们的第 2.1 节陈述：在高温度下，蒸馏化为用平方误差匹配零均值 logit。
    1. 写 $q_j = p_j(1 + u_j)$，使得 $\sum_j p_j u_j = 0$，并把
       $D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) = -\sum_j p_j \log(1 + u_j)$
       展开到二阶，得到

       $$
       D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) =
       \frac{1}{2}\sum_j \frac{(q_j - p_j)^2}{p_j}
       + O\big(\|\mathbf{q} - \mathbf{p}\|^3\big).
       $$

       把这一展开与 :numref:`subsec_mdl-distillation` 里
       $\mathrm{softmax}(\mathbf{z}/\tau)$ 的大 $\tau$ 近似结合起来，证明当
       $\tau \to \infty$ 时，

       $$
       \tau^2 D_{\textrm{KL}}\big(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\big)
       \to \frac{1}{2k} \sum_{j=1}^k
       \Big(\big(z^{\textrm{stu}}_j - \bar z^{\textrm{stu}}\big)
       - \big(z^{\textrm{tea}}_j - \bar z^{\textrm{tea}}\big)\Big)^2.
       $$

    1. 对 $\tau = 1, 2, 5, 10, 100$，用 :numref:`subsec_mdl-distillation`
       的 logit `z_tea` $= (5, 2, -1)$ 与 `z_stu` $= (3, 3, 0)$ 求值
       $\tau^2 D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$，
       并与极限相比较。
    1. 在低温度下，哪些教师 logit 对损失几乎没有影响？
       :citet:`Hinton.Vinyals.Dean.2015` 论证这既可以是优点，也可以是缺点。
       根据教师自己的交叉熵训练对这些 logit 做了什么，为每一方各给出一个论证。
   :exlabel:`ex_mdl-information-theory-distillation-high-temperature`

1. [code] **量化熵对照微分熵。** 设 $X$ 有密度 $p$，并设 $X_\Delta$ 记录 $X$
   落在哪一格 $[i\Delta, (i+1)\Delta)$。
    1. 证明当 $p$ 连续，并且 $p$ 与 $p \log p$ 都黎曼可积时，随着
       $\Delta \to 0$ 有 $H(X_\Delta) + \log \Delta \to h(X)$。
       由积分的中值定理（mean value theorem），对格子里的某个 $x_i$ 写
       $P(X_\Delta = i) = p(x_i)\Delta$。
    1. 对 $[0, 1]$ 上的均匀密度，取 $\Delta = \tfrac18$，用手检查这一极限。
       对一个不能整除 $1$ 的格子宽度，例如 $\Delta = 0.3$，会发生什么？
    1. 对 $X \sim \mathcal{N}(0, 1)$，取 $\Delta = 0.5, 0.1, 0.01$，
       用高斯分布函数计算格子概率，数值地计算 $H(X_\Delta) + \log \Delta$，
       并与 $h = \tfrac12\log(2\pi e) \approx 1.4189$ 奈特相比较。（在
       $\Delta = 0.5$ 时，你应当得到 $1.4292$。）
    1. 为什么 $H(X_\Delta)$ 本身在 $\Delta \to 0$ 时发散？
       一个回归目标被箱化成宽度为 $\Delta$ 的格子，并用 softmax 分类器预测。
       它的损失在最好情况下接近哪一个量，
       并且在能与连续模型的负对数密度相比较之前，必须给它加上什么？
   :exlabel:`ex_mdl-information-theory-quantized-entropy`

1. **高斯 KL 散度。** 设 $P = \mathcal{N}(\mu_1, \sigma_1^2)$。
    1. 通过写出 $\mathbb{E}_{x\sim P}[\log p(x) - \log q(x)]$，并使用
       $\mathbb{E}_{x \sim P}[x] = \mu_1$ 与
       $\mathbb{E}_{x\sim P}[(x-\mu_1)^2] = \sigma_1^2$，推导闭式
       :eqref:`eq_mdl-gaussian_kl`。
    1. 设 $Q$ 有均值 $\mu_1 + \delta$ 与标准差 $\sigma_1 e^{\eta}$。把
       $D_{\textrm{KL}}(P\|Q)$ 与 $D_{\textrm{KL}}(Q\|P)$ 都展开到 $\delta$
       与 $\eta$ 的二阶。两个方向最先在哪一阶出现差别？
    1. 对 $P = \mathcal{N}(0, 1)$ 与 $Q = \mathcal{N}(0, 4)$ 求值二阶近似，
       并与两个方向的精确值 $0.318$ 与 $0.807$ 奈特相比较。
   :exlabel:`ex_mdl-information-theory-gaussian-kl`

1. **高斯模型的超出损失。** 一个回归模型对一个密度 $P$ 有均值 $\mu$、方差
   $\sigma^2$ 以及有限微分熵的目标，报告一个高斯 $\mathcal{N}(m, s^2)$。
    1. 证明 $\textrm{CE}(P, \mathcal{N}(m, s^2))$ 在 $m = \mu$ 与
       $s^2 = \sigma^2$ 处最小，并且这个最好的高斯模型比地板 $h(P)$ 高出
       $D_{\textrm{KL}}(P\|\varphi) = h(\varphi) - h(P)$，其中 $\varphi$ 是
       $\mathcal{N}(\mu, \sigma^2)$ 的密度。
    1. 对 $[0, a]$ 上的均匀密度求值超出，它的方差是 $a^2/12$；
       并对 Laplace 密度 $\tfrac{1}{2b} e^{-|x|/b}$ 求值，它的方差是 $2b^2$，
       微分熵是 $1 + \log(2b)$。（你应当得到大约 $0.176$ 与 $0.072$ 奈特。）
    1. 两个答案都不依赖于尺度 $a$ 或 $b$。不要计算，从
       :numref:`subsec_mdl-differential-entropy`
       关于单位变换所说的内容解释原因。
    1. 高斯对给定方差具有最大熵，所以没有密度有更高的地板。
       是否也存在最大的超出？考虑集中在两点 $\mu \pm \sigma$ 附近的密度。
       你的答案对一个有两个充分分离的模式的目标的高斯模型，说明了什么？
   :exlabel:`ex_mdl-information-theory-gaussian-excess`

[讨论](https://d2l.discourse.group/t/1104)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §37.1]{.kicker}

熵、交叉熵与 KL 散度<br>
**自信息 · Shannon 熵 · Gibbs 不等式 · 不可约损失 · 标签平滑 · 蒸馏**
:::
:::

::: {.slide title="损失曲线上的数字究竟意味着什么？（What Do Numbers on a Loss Curve Actually Mean?）"}
[动机与核心问题]{.kicker}

::: {.cols .vc}
::: {.col}
- **未训练的 10 类基线（$\ln 10 \approx 2.30$ 奈特）：** 均匀猜测
  （$q_j = 1/10$）每个样本付出 $2.30$ 奈特的惊讶。
- **干净与有噪声的地板（$0$ 对 $0.545$ 奈特）：** 干净的确定性标签地板为 $0$，
  而 $10\%$ 的对称标签噪声造成一块不可约地板 $H(Y \mid X) = 0.545$ 奈特。
- **诊断平台：** 停在 $0.60$ 奈特的平台，在干净标签上很差，但在 $10\%$
  标签噪声下，落在 Bayes 最优的 $0.055$ 奈特之内。
:::

::: {.col .fig .big}
@fig:ch37-info-loss-curve-landmarks
:::
:::
:::

::: {.slide title="自信息量化事件的惊异度（Self-Information Quantifies Event Surprisal）"}
[自信息]{.kicker}

观察到一个概率为 $p(x)$ 的结果 $x$，我们获得多少信息？

::: {.cols .vc}
::: {.col}
- **Shannon 的三条要求：**
  1. 确定事件（$p = 1$）携带零惊讶：$I(1) = 0$。
  2. 更稀有的事件携带严格更多的惊讶：$I(p)$ 随 $p$ 递减。
  3. 独立事件的惊讶可加：$I(p_1 p_2) = I(p_1) + I(p_2)$。
- **唯一的数学解：** 在相差一个尺度（对数的底）的意义下，
  满足这些公理的唯一函数是**自信息**（或*惊异度*）：
  $$I(x) = -\log p(x)$$
- **单位：** 以 $e$ 为底，信息按**奈特**度量；以 $2$ 为底，按**比特**度量
  （$1\text{ bit} = \ln 2 \approx 0.693\text{ nats}$）。
:::

::: {.col .fig}
@fig:mdl-it-self-info-curve
:::
:::
:::

::: {.slide title="跨尺度计算惊异度：52! 张牌（Computing Surprisal Across Scales: 52! Cards）"}
[实践中的自信息]{.kicker}

惊异度从单次抛硬币到巨大的组合空间，按对数缩放，而不会数值上溢：

| 从一副洗过的牌得到的观察 | 概率 $p(x)$ | 以奈特计的惊异度（$-\ln p$） | 以比特计的惊异度（$-\log_2 p$） |
|:--|:---|---:|---:|
| “我看见一张牌”（确定事件） | $1$ | $0.00$ | $0.00$ |
| “我看见一张红桃”（4 种花色之一） | $1/4$ | $\ln 4 \approx 1.39$ | $2.00$ |
| “这是黑桃三”（52 张之一） | $1/52$ | $\ln 52 \approx 3.95$ | $5.70$ |
| 整副 52 张牌的完整顺序 | $1/52!$ | $\ln \Gamma(53) \approx 156.36$ | $225.58$ |

@information-theory-self-information
:::

::: {.slide title="Shannon 熵是期望自信息（Shannon Entropy Is Expected Self-Information）"}
[离散熵]{.kicker}

::: {.cols .vc}
::: {.col}
对一个概率为 $p_i$ 的离散随机变量 $X \sim P$，**Shannon 熵**是期望惊异度：

$$H(X) = H(P) = -\mathbb{E}_{x \sim P}[\log p(x)] = -\sum_i p_i \log p_i$$

- **零概率规则（$0\log 0 = 0$）：** 不可能事件贡献零期望惊讶。
- **范围与不变性：** $0 \le H(P) \le \log k$（确定性时为 $0$，均匀时为
  $\log k$），只依赖于 $\mathbf{p}$，从不依赖于结果的值。
:::

::: {.col .fig}
@fig:ch37-info-shannon-entropy-axioms
:::
:::
:::

::: {.slide title="操作含义：最优的是/否问题（Operational Meaning: Optimal Yes/No Questions）"}
[熵与二元码]{.kicker}

在有限集上，以比特计的 $H_2(P)$ 数的是，
一种最优策略认定一个结果平均需要的是/否问题数：

- **二进信源：** 取四个符号 $\{a, b, c, d\}$ 上的
  $P = (\tfrac12, \tfrac14, \tfrac18, \tfrac18)$，其惊异度是 $(1, 2, 3, 3)$
  比特。
- **自适应提问策略：** 先问*“是 $a$ 吗？”*（有 $50\%$ 的时候用 $1$
  个问题结束游戏），然后问*“是 $b$ 吗？”*，再问*“是 $c$ 吗？”*（得到码字 `1`、
  `01`、`001`、`000`）：
  $$\mathbb{E}[\text{questions}] = \tfrac12 \cdot 1 + \tfrac14 \cdot 2 + \tfrac18 \cdot 3 + \tfrac18 \cdot 3 = 1.75\text{ bits} = H_2(P)$$

@information-theory-definition
:::

::: {.slide title="联合熵、条件熵、链式法则（Joint Entropy, Conditional Entropy, Chain Rule）"}
[对与序列]{.kicker}

::: {.cols .vc}
::: {.col}
因为 $\log p(x, y) = \log p(x) + \log p(y \mid x)$，
取期望就把联合不确定性可加地分解：

$$H(X, Y) = H(X) + H(Y \mid X)$$

- **自回归序列的链式法则：**
  $H(X_1, \ldots, X_n) = \sum_{i=1}^n H(X_i \mid X_{<i})$。
- **二进核对：** 问*“是 $a$ 吗？”*用掉 $H_2(X) = 1.00$ 比特，并留下
  $H_2(Y \mid X) = \tfrac12(0) + \tfrac12(1.5) = 0.75$ 比特，总计 $1.75$
  比特。
:::

::: {.col .fig}
@fig:ch37-info-entropy-chain-rule
:::
:::
:::

::: {.slide title="二元熵与均匀上界（Binary Entropy and the Uniform Upper Bound）"}
[最大离散熵]{.kicker}

一个在 $k$ 个结果上的离散随机变量，最多能有多不确定？

::: {.cols .vc}
::: {.col}
- **二元熵函数：** 对一枚正面概率为 $p \in [0, 1]$ 的 Bernoulli 硬币：
  $$H_b(p) = -p \log p - (1-p)\log(1-p)$$
- **严格凹与峰值：** $H_b(p)$ 在确定性端点 $p \in \{0, 1\}$ 消失，
  并唯一地在公平硬币 $p = \tfrac12$ 处达到峰值，那里
  $H_b(\tfrac12) = \ln 2 \approx 0.693$ 奈特（$1$ 比特）。
- **一般的 $k$ 结果天花板：** $k$ 个结果上的任何分布 $P$ 满足
  $H(P) \le \log k$，当且仅当 $P$ 均匀（$p_i = 1/k$）时等号成立。
:::

::: {.col .fig}
@fig:mdl-it-bernoulli-entropy
:::
:::
:::

::: {.slide title="KL 散度度量平均额外惊异度（KL Divergence Measures Average Extra Surprisal）"}
[Kullback–Leibler 散度]{.kicker}

假设数据从真实分布 $P$ 抽出，但我们用模型 $Q$ 来评估概率。**KL 散度**（或
*相对熵*）在 $P$ 下对我们的额外惊异度取平均：

$$D_{\textrm{KL}}(P \| Q) = \mathbb{E}_{x \sim P}\!\left[\log \frac{p(x)}{q(x)}\right] = \mathbb{E}_{x \sim P}\big[(-\log q(x)) - (-\log p(x))\big]$$

- **以比特计的操作含义：** $D_{\textrm{KL}}^{(2)}(P \| Q)$ 是当结果实际服从
  $P$ 时，为 $Q$ 设计提问策略所付出的、每符号*额外*是/否问题的期望个数。
- **运行中这一对上的计算：** 对 $P = (0.6, 0.3, 0.1)$ 与 $Q = (0.2, 0.5, 0.3)$
  ：
  $$D_{\textrm{KL}}(P \| Q) = 0.6 \ln\frac{0.6}{0.2} + 0.3 \ln\frac{0.3}{0.5} + 0.1 \ln\frac{0.1}{0.3} = 0.659 - 0.153 - 0.110 = 0.396\text{ nats}$$
- **固有的非对称性：** 把真相与模型的角色对调，得到
  $D_{\textrm{KL}}(Q \| P) = 0.365\text{ nats} \neq D_{\textrm{KL}}(P \| Q)$。
:::

::: {.slide title="KL 非对称性与零概率惩罚（KL Asymmetry and the Zero-Probability Penalty）"}
[代码中的 KL 散度]{.kicker}

若在 $p(x) > 0$ 处有 $q'(x) = 0$，惊异度 $-\log q'(x)$ 是无穷，并且
$D_{\textrm{KL}}(P \| Q') = +\infty$：

@information-theory-definition-2

::: {.d2l-note .warn}
**为什么 Softmax 从不输出零：** 因为对全部有限 logit $z_j$ 都有 $e^{z_j} > 0$
，softmax 分类器保证处处 $q_j > 0$，并避免无穷的 KL 损失。
:::
:::

::: {.slide title="Gibbs 不等式：没有任何模型胜过真相（Gibbs' Inequality: No Model Beats the Truth）"}
[基本定理]{.kicker}

::: {.cols .vc}
::: {.col}
对任意分布 $P$ 与 $Q$，**Gibbs 不等式**陈述 $D_{\textrm{KL}}(P \| Q) \ge 0$，
当且仅当 $P = Q$ 时等号成立：

$$D_{\textrm{KL}}(P \| Q) = -\mathbb{E}_{P}\!\left[\log\frac{q(x)}{p(x)}\right] \ge -\log Q(\textrm{supp}\,P) \ge 0$$

- **Jensen 步骤：** 严格凹的 $\log$ 给出
  $-\mathbb{E}_P[\log(q/p)] \ge -\log\mathbb{E}_P[q/p] = -\log Q(\textrm{supp}\,P) \ge 0$
  。
- **等号证书：** 严格凹迫使在 $\textrm{supp}\,P$ 上处处 $q(x)/p(x) = 1$，所以
  $P = Q$。
:::

::: {.col .fig}
@fig:ch37-info-gibbs-jensen-proof
:::
:::
:::

::: {.slide title="Gibbs 不等式的两条直接推论（Two Immediate Corollaries of Gibbs' Inequality）"}
[均匀上界与条件化]{.kicker}

Gibbs 不等式各用一行，就解决熵的两条基础性质：

- **1. 均匀分布使离散熵最大（$H(P) \le \log k$）：**
  把 $k$ 个结果上的任意分布 $P$，与均匀分布 $U = (1/k, \ldots, 1/k)$ 相比较：
  $$0 \le D_{\textrm{KL}}(P \| U) = \sum_{i=1}^k p_i \log\frac{p_i}{1/k} = \log k - H(P) \implies H(P) \le \log k$$
- **2. 条件化平均而言从不增加熵（$H(Y \mid X) \le H(Y)$）：**
  把联合分布 $p_{X,Y}$，与边缘分布的独立乘积 $p_X p_Y$ 相比较：
  $$H(Y) - H(Y \mid X) = \mathbb{E}_{p_{X,Y}}\!\left[\log\frac{p(x, y)}{p(x)p(y)}\right] = D_{\textrm{KL}}(p_{X,Y} \,\|\, p_X p_Y) \ge 0$$
  *（注意：一次单独的实现 $X = x$ 仍可能有 $H(Y \mid X = x) > H(Y)$，
  例如当一个稀有指示 $X=1$ 揭示一枚本来确定的硬币其实是公平的。）*
:::

::: {.slide title="交叉熵分解为熵加 KL（Cross-Entropy Decomposes into Entropy Plus KL）"}
[损失分解]{.kicker}

从 $P$ 到 $Q$ 的**交叉熵**，是 $Q$ 在从 $P$ 抽出的数据上经历的平均惊异度：

::: {.cols .vc}
::: {.col}
- **精确的可加拆分：** 在 $\textrm{CE}(P, Q) = -\mathbb{E}_P[\log q(x)]$
  里面加上再减去 $\log p(x)$，得到：
  $$\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q)$$
- **为什么最大似然估计最小化 KL：** 因为数据熵 $H(P)$ 不依赖于模型参数
  $\boldsymbol{\theta}$，最小化 $\textrm{CE}(P, Q_{\boldsymbol{\theta}})$
  与最小化 $D_{\textrm{KL}}(P \| Q_{\boldsymbol{\theta}})$ 相同。
- **运行中的例子：** 在 $(P, Q)$ 上，$1.294 = 0.898 + 0.396$ 奈特；
  在二进信源对均匀 $U$ 上，$2.00 = 1.75 + 0.25$ 比特。
:::

::: {.col .fig}
@fig:mdl-it-code-length-bars
:::
:::
:::

::: {.slide title="独热分类与稳定的 Log-Softmax（One-Hot Classification and Stable Log-Softmax）"}
[监督分类损失]{.kicker}

在 $k$ 类分类里，一般的交叉熵公式如何变成我们的训练损失？

- **单样本损失：** 对一个所记录标签 $y \in \{1, \ldots, k\}$，
  经验目标是独热向量 $\mathbf{e}_y$，所以
  $\textrm{CE}(\mathbf{e}_y, \mathbf{q}) = -\sum_{j=1}^k \mathbf{1}(j = y)\log q_j = -\log q_y$
  。
- **数据集经验负对数似然：** 对 $n$ 个训练样本
  $\{(\mathbf{x}_i, y_i)\}_{i=1}^n$ 取平均，给出：
  $$\mathcal{L}_{\textrm{CE}} = -\frac{1}{n}\sum_{i=1}^n \log q_{i, y_i}$$
- **经由 LogSumExp 的数值稳定性：** 先形成
  $q_j = e^{z_j}/\sum_\ell e^{z_\ell}$，对大的 logit 会上溢，
  对负的 logit 会下溢到 $\log 0 = -\infty$。框架直接在对数空间里减去
  $m = \max_\ell z_\ell$：
  $$\log q_y = (z_y - m) - \log \sum_{\ell=1}^k e^{z_\ell - m}$$
:::

::: {.slide title="不可约分类损失地板（The Irreducible Classification Loss Floor）"}
[总体损失分解]{.kicker}

::: {.cols .vc}
::: {.col}
在新鲜测试样本 $(\mathbf{x}, y) \sim P$ 上，
总体交叉熵拆成条件标签熵加上期望 KL：

$$\mathbb{E}_{(\mathbf{x}, y)}\big[-\log q(y \mid \mathbf{x})\big] = H(Y \mid X) + \mathbb{E}_{\mathbf{x}}\big[D_{\textrm{KL}}\big(p(\cdot \mid \mathbf{x}) \,\|\, q(\cdot \mid \mathbf{x})\big)\big]$$

- **唯一的全局最优：** 达到 $H(Y \mid X)$，当且仅当几乎处处
  $q(\cdot \mid \mathbf{x}) = p(\cdot \mid \mathbf{x})$。
- **对称噪声地板（速率 $\rho$，$k$ 个类别）：**
  $H(Y \mid X) = H_b(\rho) + \rho\log(k - 1)$。
:::

::: {.col .fig}
@fig:ch37-info-irreducible-floor-split
:::
:::
:::

::: {.slide title="对称标签噪声与过度自信的代价（Symmetric Label Noise and Overconfidence Cost）"}
[算例：10% 标签噪声]{.kicker}

在 $k = 10$ 个类别与 $\rho = 0.1$ 的标签噪声下，地板是
$H_b(0.1) + 0.1 \ln 9 = 0.325 + 0.220 = 0.545$ 奈特。
在这个有噪声的测试分布上比较三个预测器：

@!mdl-information-theory-the-irreducible-loss

::: {.d2l-note .warn}
**为什么过度自信有害：** 一个在干净类别上预测 $0.99$ 的分类器达到可能的最高
$90\%$ 准确率，却承受 $0.689$ 奈特的损失，因为每一个 $10\%$
被翻转的标签都施加 $-\ln(0.01/9) = 6.80$ 奈特的惊讶。
:::
:::

::: {.slide title="严格恰当评分规则与校准（Strictly Proper Scoring Rules and Calibration）"}
[决策论与校准]{.kicker}

::: {.cols .vc}
::: {.col}
- **严格恰当评分规则：** 一个惩罚 $S(\mathbf{q}, y)$，其期望得分
  $\mathbb{E}_{y \sim \mathbf{p}}[S(\mathbf{q}, y)]$ 由报告
  $\mathbf{q} = \mathbf{p}$ 唯一达到最小（从而保证校准的概率）。
- **对数得分（$-\log q_y$）：** 超出真相的部分是
  $D_{\textrm{KL}}(\mathbf{p} \| \mathbf{q}) \ge 0$；当 $q_y \to 0$ 时发散，
  严厉惩罚自信的错误。
- **Brier 得分（$\sum_j(q_j - \mathbf{1}_{j=y})^2$）：** 超出真相的部分是
  $\|\mathbf{q} - \mathbf{p}\|_2^2 \ge 0$；即使 $q_y = 0$，也被 $2$ 界定。
:::

::: {.col .fig .big}
@fig:ch37-info-proper-scoring-calibration
:::
:::
:::

::: {.slide title="标签平滑造成有限的最优间隙（Label Smoothing Creates a Finite Optimal Gap）"}
[软化目标]{.kicker}

在独热目标（$\mathbf{e}_y$）下，要达到 $q_y = 1$，需要无穷的 logit 间隙
$z_y - z_j \to \infty$，从而造成无界的权重增长与过度自信。**标签平滑**把
$\mathbf{e}_y$ 与均匀质量 $\epsilon \in (0, 1)$ 混合：

$$\mathbf{p}^\epsilon = (1 - \epsilon)\mathbf{e}_y + \frac{\epsilon}{k}\mathbf{1}$$

- **有限的最优 logit 间隙：** 最小化
  $\textrm{CE}(\mathbf{p}^\epsilon, \mathbf{q})$ 设定
  $q_y = 1 - \epsilon + \epsilon/k$ 与 $q_j = \epsilon/k$（$j \neq y$），
  softmax 在一个有限间隙处达到它：
  $$z_y - z_j = \log\frac{1 - \epsilon + \epsilon/k}{\epsilon/k} = \log\!\left(1 + \frac{k(1 - \epsilon)}{\epsilon}\right)$$
- **具体数字（$k = 10, \epsilon = 0.1$）：** 最优 logit 间隙是
  $\ln 91 \approx 4.51$，最大预测概率被封顶在 $0.91$，训练损失停在
  $H(\mathbf{p}^\epsilon) = 0.500$ 奈特，而不是 $0$。
:::

::: {.slide title="独热目标与平滑目标下的 Logit 漂移（Logit Drift Under One-Hot vs. Smoothed Targets）"}
[梯度动力学]{.kicker}

在对一个样本做梯度下降时
（$\nabla_{\mathbf{z}} \textrm{CE} = \mathbf{q} - \mathbf{p}^\epsilon$），
独热目标（$\epsilon = 0$）每一步把 logit 间隙 $g_t$ 加宽 $\approx k e^{-g_t}$
，造成对数漂移 $g_t \approx \ln(kt)$，而 $\epsilon = 0.1$ 把间隙停在
$\ln 91 = 4.51$：

@!information-theory-label-smoothing
:::

::: {.slide title="知识蒸馏与温度缩放（Knowledge Distillation and Temperature Scaling）"}
[教师–学生蒸馏]{.kicker}

在**知识蒸馏**里，一个紧凑的学生网络 $\mathbf{z}^{\textrm{stu}}$
训练去匹配教师错误类别概率里的暗知识（dark knowledge），办法是用温度
$\tau > 0$ 把两者都软化：

$$p_j^{(\tau)} = \mathrm{softmax}(\mathbf{z}^{\textrm{tea}}/\tau)_j, \qquad q_j^{(\tau)} = \mathrm{softmax}(\mathbf{z}^{\textrm{stu}}/\tau)_j, \qquad \mathcal{L}_{\textrm{distill}} = \tau^2 D_{\textrm{KL}}\!\left(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\right)$$

- **为什么乘以 $\tau^2$？** 未缩放的
  $D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$
  关于学生 logit $z_j^{\textrm{stu}}$ 的梯度是
  $\frac{1}{\tau}(q_j^{(\tau)} - p_j^{(\tau)})$。
- **高温度泰勒展开（$\tau \gg 1$）：** 展开
  $\mathrm{softmax}(\mathbf{z}/\tau)_j \approx \frac{1}{k}(1 + \frac{z_j - \bar{z}}{\tau})$
  表明，概率间隙按 $1/\tau$ 缩小，所以未缩放梯度按 $1/\tau^2$ 衰减：
  $$\frac{\partial}{\partial z_j^{\textrm{stu}}} D_{\textrm{KL}}\!\left(\mathbf{p}^{(\tau)} \,\|\, \mathbf{q}^{(\tau)}\right) \approx \frac{1}{k\tau^2}\Big(\big(z_j^{\textrm{stu}} - \bar{z}^{\textrm{stu}}\big) - \big(z_j^{\textrm{tea}} - \bar{z}^{\textrm{tea}}\big)\Big)$$
:::

::: {.slide title="在代码中核验 τ² 梯度缩放（Verifying the τ² Gradient Scaling in Code）"}
[蒸馏数值]{.kicker}

没有 $\tau^2$ 因子，把 $\tau$ 从 $1$ 升到 $20$，会把蒸馏梯度范数缩小
$300\times$（从 $0.64$ 到 $0.0021$）；乘以 $\tau^2$
则把梯度大小稳定在零均值 logit 匹配极限附近：

@!information-theory-distillation
:::

::: {.slide title="微分熵随坐标单位移动（Differential Entropy Shifts with Coordinate Units）"}
[连续随机变量]{.kicker}

对一个密度为 $p(x)$ 的连续随机变量 $X$，**微分熵**是
$h(X) = -\int p(x)\log p(x)\,dx$。与离散熵 $H(X)$ 不同，微分熵既不必非负，
也不对尺度不变：

- **负值与单位敏感性：** 对 $X \sim \mathrm{Unif}[0, a]$，$p(x) = 1/a$ 给出
  $h(X) = \log a$。在 $a = \tfrac12\text{ m}$ 时，
  $h(X) = -\ln 2 \approx -0.693$ 奈特；把同一长度记成厘米（$a = 50\text{ cm}$
  ）会加上 $\ln 100 \approx 4.61$ 奈特。
- **换元法则：** 在任何光滑双射 $\mathbf{y} = g(\mathbf{x})$ 下，
  雅可比矩阵移动 $h$：
  $$h(g(\mathbf{X})) = h(\mathbf{X}) + \mathbb{E}\big[\log |\det Dg(\mathbf{X})|\big]$$
- **量化极限与 KL 不变性：** 把 $X$ 箱化成宽度为 $\Delta$ 的格子，给出随着
  $\Delta \to 0$ 有 $H(X_\Delta) + \log \Delta \to h(X)$。在
  $D_{\textrm{KL}}(P \| Q) = \int p(x)\log\frac{p(x)}{q(x)}\,dx$ 里，
  雅可比因子在比值 $p/q$ 中消去，所以 **KL 散度对坐标重新缩放完全不变**。
:::

::: {.slide title="一元高斯之间的 KL 散度（KL Divergence Between Univariate Gaussians）"}
[闭式与尾部非对称]{.kicker}

比较两个高斯分布 $P = \mathcal{N}(\mu_1, \sigma_1^2)$ 与
$Q = \mathcal{N}(\mu_2, \sigma_2^2)$，得到一个精确闭式：

::: {.cols .vc}
::: {.col}
- **精确的高斯 KL 公式：**
  $$D_{\textrm{KL}}(P \| Q) = \log\frac{\sigma_2}{\sigma_1} + \frac{\sigma_1^2 + (\mu_1 - \mu_2)^2}{2\sigma_2^2} - \frac{1}{2}$$
- **宽模型对窄数据：**
  $D_{\textrm{KL}}(\mathcal{N}(0, 1) \| \mathcal{N}(0, 4)) = \ln 2 + \tfrac18 - \tfrac12 \approx 0.318$
  奈特。
- **窄模型对宽数据：**
  $D_{\textrm{KL}}(\mathcal{N}(0, 4) \| \mathcal{N}(0, 1)) = -\ln 2 + 2 - \tfrac12 \approx 0.807$
  奈特（由于 $|x| > 1.36$ 处沉重的尾部惊异度，大了 $2.5\times$）。
:::

::: {.col .fig}
![](../img/mdl-it-kl-integrand.svg){width=100%}
:::
:::
:::

::: {.slide title="蒙特卡洛 KL 估计与最大熵（Monte Carlo KL Estimation and Maximum Entropy）"}
[抽样方差与高斯最优性]{.kicker}

从 $n = 2 \times 10^5$ 个样本估计 $D_{\textrm{KL}}(P \| Q)$，
在对宽高斯抽样时嘈杂 $4\times$（要达到同等精度需要 $16\times$ 的样本），
因为散度活在稀疏的尾部：

@!information-theory-example-2

::: {.d2l-note .rule}
**高斯最大熵定理：** 因为高斯惊异度
$-\log \varphi(x) = \tfrac12\log(2\pi\sigma^2) + \frac{(x-\mu)^2}{2\sigma^2}$
是二次的，对*每一个*均值为 $\mu$、方差为 $\sigma^2$ 的密度 $P$，都有
$\textrm{CE}(P, \varphi) = \tfrac12\log(2\pi e\sigma^2) = h(\varphi)$。因此
$h(P) = h(\varphi) - D_{\textrm{KL}}(P \| \varphi) \le \tfrac12\log(2\pi e\sigma^2)$
，当且仅当 $P = \mathcal{N}(\mu, \sigma^2)$ 时等号成立。
:::
:::

::: {.slide title="概念检查：熵、噪声地板、单位（Concept Check: Entropy, Noise Floors, Units）"}
[检查你的理解]{.kicker}

做完这三道诊断计算：

1. **未训练基线：** 一个刚初始化的均匀分类器，在 $3$
   个类别上以奈特报告什么交叉熵损失，在 $10$ 个类别上以比特报告什么？
2. **可疑的验证损失：** 在一个每一份划分都有 $20\%$
   对称标签噪声的 10 类数据集上，不可约总体损失地板是多少？
   若一位同事报告验证损失为 $0.40$ 奈特，你必须得出什么结论？
3. **重新缩放连续目标：** 成年人身高大致是标准差 $\sigma = 0.07\text{ m}$
   的高斯。当身高换成厘米时，它们的微分熵 $h(X)$ 以及
   $D_{\textrm{KL}}(P \| Q)$ 会发生什么？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **未训练基线：** $3$ 个类别为 $\ln 3 \approx 1.10\text{ nats}$；$10$
   个类别为 $\log_2 10 = \frac{\ln 10}{\ln 2} \approx 3.32\text{ bits}$
   （$2.30\text{ nats}$）。
2. **噪声地板：** $H_b(0.2) + 0.2\ln 9 = 0.500 + 0.439 = 0.940\text{ nats}$
   （最高准确率 $80\%$）。验证损失 $0.40 < 0.940$
   不可能来自更好的模型——它标志着数据泄漏或被清理过的验证标签。
3. **单位：** 以米计，
   $h = \tfrac12\ln(2\pi e) + \ln 0.07 = 1.42 - 2.66 = -1.24\text{ nats}$。
   换成厘米把 $\sigma$ 乘以 $100$，给 $h$ 加上 $\ln 100 = 4.61\text{ nats}$，
   得到 $+3.36\text{ nats}$，而 $D_{\textrm{KL}}(P \| Q)$ 完全不变。
:::
:::

::: {.slide title="小结：信息论量（Summary: Information-Theoretic Quantities）"}
[要点]{.kicker}

| 量 | 数学定义 | 范围与不变性 | 深度学习中的角色 |
|:--|:---|:---|:---|
| **自信息** | $I(x) = -\log p(x)$ | $[0, \infty]$；在独立事件上可加 | 单样本负对数似然损失 |
| **离散熵** | $H(P) = -\sum_{i=1}^k p_i \log p_i$ | $[0, \log k]$；在均匀 $U$ 处达到峰值 | 不可约损失地板 $H(Y \mid X)$；期望问题数 |
| **微分熵** | $h(P) = -\int p(x)\log p(x)\,dx$ | $(-\infty, \infty)$；移动 $\mathbb{E}[\log|\det Dg|]$ | 固定方差下的高斯最大熵 $\tfrac12\log(2\pi e\sigma^2)$ |
| **KL 散度** | $D_{\textrm{KL}}(P \| Q) = \mathbb{E}_P[\log(p/q)]$ | $[0, \infty]$；$0 \iff P = Q$；尺度不变 | 额外惊异度；模型失配的惩罚 |
| **交叉熵** | $\textrm{CE}(P, Q) = H(P) + D_{\textrm{KL}}(P \| Q)$ | $[H(P), \infty]$；严格恰当的对数得分 | 分类器与大语言模型的标准训练目标 |
| **标签平滑** | $\mathbf{p}^\epsilon = (1-\epsilon)\mathbf{e}_y + (\epsilon/k)\mathbf{1}$ | 最优 logit 间隙 $\log(1 + k(1-\epsilon)/\epsilon)$ | 防止无界的 logit 漂移与过度自信 |
| **蒸馏损失** | $\tau^2 D_{\textrm{KL}}(\mathbf{p}^{(\tau)} \| \mathbf{q}^{(\tau)})$ | 在全部 $\tau > 0$ 上梯度尺度为 $\mathcal{O}(1)$ | 把教师的错误类别暗知识传给学生 |
:::
