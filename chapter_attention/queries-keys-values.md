# 查询、键和值（Queries, Keys, and Values）
:label:`sec_queries-keys-values`

循环神经网络（recurrent neural network, RNN）（:numref:`sec_rnn`）在知道后来的预测需要哪些细节之前，就把已经读到的一切压缩进一个固定大小的状态向量。例如，隐藏维度为 768 的循环模型在读取 1,024 个词元（token）时，必须用 768 个数概括全部 1,024 个位置。

数据库把记录原样存下来，从而避免过早压缩，直到查询（query）到来才决定检索什么。然而，精确的数据库查找是不连续的：给定键值对（key–value pair）$\mathcal{D}=\{(2,10),(5,20)\}$，精确查询 $q=5$ 返回 $20$，而 $q=4$ 匹配不到任何键（key）。为了能用梯度下降（gradient descent）来训练，我们用*软*查找取代硬查找：对每个键打分，例如用负平方距离 $a(q,k)=-(q-k)^2$，再经由 softmax 把得分（score）变成凸的权重（weight）。当 $q=4$ 时，键 $2$ 与 $5$ 的得分是 $-4$ 与 $-1$，权重为 $e^{-4}/(e^{-4}+e^{-1}) \approx 0.05$ 和 $0.95$，加权后的值（value）为 $0.05 \cdot 10 + 0.95 \cdot 20 \approx 19.5$。输出随查询光滑变化，可以扩展到任意数量的已存储记录，并且在查询之前不需要固定大小的瓶颈。

这种可微的键值查找就是注意力机制（attention mechanism） :cite:`Bahdanau.Cho.Bengio.2014`。我们先针对向量形式的查询、键和值表述注意力池化（attention pooling），再考察它的经典非参数前身 Nadaraya–Watson 核回归（Nadaraya–Watson kernel regression），其中单个带宽（bandwidth）参数（parameter）控制查找的尖锐程度。

```{.python .input #queries-keys-values-queries-keys-and-values}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #queries-keys-values-queries-keys-and-values}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 注意力作为可微查找（Attention as Differentiable Lookup）

设 $\mathcal{D} \stackrel{\textrm{def}}{=} \{(\mathbf{k}_1, \mathbf{v}_1), \ldots, (\mathbf{k}_m, \mathbf{v}_m)\}$ 是由 $m$ 个键值对组成的数据库，键 $\mathbf{k}_i \in \mathbb{R}^{d}$，值 $\mathbf{v}_i \in \mathbb{R}^{d_v}$。给定查询 $\mathbf{q} \in \mathbb{R}^{d}$，*注意力池化*返回各值的加权和：

$$\textrm{Attention}(\mathbf{q}, \mathcal{D}) \stackrel{\textrm{def}}{=} \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i) \mathbf{v}_i,$$
:eqlabel:`eq_attention_pooling`

其中 $\alpha(\mathbf{q},\mathbf{k}_i) \ge 0$，且 $\sum_{i=1}^m \alpha(\mathbf{q},\mathbf{k}_i) = 1$。因此输出是各值的凸组合（convex combination），在精确查找（独热权重向量）与平均池化（均匀权重 $1/m$）之间插值。

要把任意实值的相容性得分 $a(\mathbf{q}, \mathbf{k}_i)$ 映射成凸权重，我们使用 softmax 函数（:numref:`sec_softmax`）：

$$\alpha(\mathbf{q}, \mathbf{k}_i) = \frac{\exp(a(\mathbf{q}, \mathbf{k}_i))}{\sum_j \exp(a(\mathbf{q}, \mathbf{k}_j))}.$$
:eqlabel:`eq_softmax_attention`

由于 $\alpha_i = 1 / \big(1 + \sum_{j \neq i} e^{a_j - a_i}\big)$，权重只依赖于得分之差 $a_j - a_i$，并且在所有键上同加一个常数时保持不变。softmax 与这一线性组合关于 $\mathbf{q}$、$\mathbf{k}_i$ 和 $\mathbf{v}_i$ 都可微。

作为一个具体的向量例子，取 $a(\mathbf{q}, \mathbf{k}) = -\|\mathbf{q} - \mathbf{k}\|^2$，查询为 $\mathbf{q} = (1, 1)$，键为 $\mathbf{k}_1 = (1, 1)$、$\mathbf{k}_2 = (2, 1)$、$\mathbf{k}_3 = (0, 0)$，值为 $\mathbf{v}_1 = (1, 3)$、$\mathbf{v}_2 = (0, 0)$、$\mathbf{v}_3 = (4, 1)$。得分是 $0$、$-1$ 和 $-2$，得到的 softmax 权重为 $(1, e^{-1}, e^{-2}) / (1 + e^{-1} + e^{-2}) \approx (0.67, 0.24, 0.09)$，输出为

$$\mathbf{o} = 0.67\,(1, 3) + 0.24\,(0, 0) + 0.09\,(4, 1) \approx (1.0, 2.1).$$

请注意 :numref:`fig_qkv` 所说明的两个性质。第一，尽管 $\mathbf{k}_1$ 与 $\mathbf{q}$ 精确匹配，它只得到三分之二的权重；把得分放大 $10$ 倍（变为 $0, -10, -20$）会把 $99.995\%$ 的权重集中到 $\mathbf{k}_1$ 上。因此得分的量级决定 softmax 作出承诺的尖锐程度。第二，尽管 $\mathbf{v}_2 = (0, 0)$ 对求和的贡献为零，它 $0.24$ 的权重仍然通过稀释其他值把输出拉向原点。

![对查询 $\mathbf{q} = (1, 1)$ 在三个键值对中做软查找，键为 $(1, 1)$、$(2, 1)$、$(0, 0)$，值为 $(1, 3)$、$(0, 0)$、$(4, 1)$。得分 $s_i = -\|\mathbf{q} - \mathbf{k}_i\|^2$ 变成和为 1 的 softmax 权重 $\alpha_i$（左），输出 $\mathbf{o} \approx (1.0, 2.1)$ 是各值的加权和，即位于以这些值为顶点的三角形内部的一个点（右）。](../img/mdl-attention-soft-lookup.svg)
:label:`fig_qkv`

注意力规则 :eqref:`eq_attention_pooling` 对任意数量的记录 $m$ 都同样适用，因此单个层（layer）可以处理任意长度的序列（sequence），而无须把它们压缩进固定大小的状态。代价转移到了内存上：宽度为 768 的循环层只保留 768 个数，而 GPT-2 small 的一个有 12 个注意力头（attention head）的注意力层（每个头 $d = 64$）在 1,024 个词元上，为每个头存储 $2 \times 1{,}024 \times 64 = 131{,}072$ 条键和值，12 个头合计大约 $1.6 \times 10^6$ 个数。

## 使用固定核的注意力池化（Attention Pooling with Fixed Kernels）
:label:`sec_attention-pooling`

早在深度学习之前，*Nadaraya–Watson 核回归* :cite:`Nadaraya.1964,Watson.1964` 就把 :eqref:`eq_attention_pooling` 用于非参数回归，把训练（training）输入当作键，把训练标签（label）当作值，把固定的相似核（kernel）当作打分规则。

### 核与 Nadaraya–Watson 估计量（Kernels and the Nadaraya–Watson Estimator）

给定非负的相似核 $K(\mathbf{q}, \mathbf{k})$，例如带带宽 $\sigma > 0$ 的高斯核，

$$K(\mathbf{q}, \mathbf{k}) = \exp\left(-\frac{\|\mathbf{q} - \mathbf{k}\|^2}{2\sigma^2}\right),$$

跨键归一化后，就得到 *Nadaraya–Watson 估计量*：

$$f(\mathbf{q}) = \sum_i \mathbf{v}_i \frac{K(\mathbf{q}, \mathbf{k}_i)}{\sum_j K(\mathbf{q}, \mathbf{k}_j)}.$$
:eqlabel:`eq_nadaraya-watson`

对任意严格为正的核，:eqref:`eq_nadaraya-watson` 就是 softmax 注意力 :eqref:`eq_softmax_attention`，其得分为 $a(\mathbf{q}, \mathbf{k}) = \log K(\mathbf{q}, \mathbf{k})$。对高斯核，$a(\mathbf{q}, \mathbf{k}) = -\|\mathbf{q} - \mathbf{k}\|^2 / (2\sigma^2)$，当 $2\sigma^2 = 1$ 时便回到开头的例子。在密度与目标函数的正则性条件下，当 $m \to \infty$ 且 $\sigma \to 0$ 的速度适当时，$f(\mathbf{q})$ 收敛到条件期望 $\mathbb{E}[y \mid \mathbf{q}]$ :cite:`mack1982weak`。

### 带宽（The Bandwidth）

为了看出带宽 $\sigma$ 如何控制该估计量，我们在 $[0, 5)$ 上从 $y = 2\sin(x) + x + \epsilon$（$\epsilon \sim \mathcal{N}(0, 1)$）抽取 $n = 40$ 个带噪声的训练观测，并在一个稠密网格上计算预测。

```{.python .input #queries-keys-values-nadaraya-watson-regression-in-action-1}
%%tab pytorch
n = 40
x_train, _ = torch.sort(torch.rand(n) * 5)
y_train = 2 * torch.sin(x_train) + x_train + torch.randn(n)
x_val = torch.arange(0, 5, 0.1)
y_val = 2 * torch.sin(x_val) + x_val
```

```{.python .input #queries-keys-values-nadaraya-watson-regression-in-action-1}
%%tab jax
n = 40
x_train = jnp.sort(jax.random.uniform(d2l.get_key(), (n,)) * 5)
y_train = (2 * jnp.sin(x_train) + x_train
           + jax.random.normal(d2l.get_key(), (n,)))
x_val = jnp.arange(0, 5, 0.1)
y_val = 2 * jnp.sin(x_val) + x_val
```

该实现计算所有成对的查询–键距离，计算高斯核，归一化每个查询行，再乘以 `y_train`。

```{.python .input #queries-keys-values-nadaraya-watson-regression-in-action-2}
%%tab pytorch, jax
def nadaraya_watson(x_train, y_train, x_val, sigma):
    dists = x_val[:, None] - x_train[None, :]  # (queries, keys)
    k = d2l.exp(-dists**2 / (2 * sigma**2))
    attention_w = k / k.sum(1, keepdims=True)  # Normalize over the keys
    return attention_w @ y_train, attention_w
```

当 $\sigma \to 0$ 时，全部权重集中到最近的训练点上（1 近邻插值）；当 $\sigma \to \infty$ 时，所有权重趋于 $1/n$（全局样本均值）。下面画出 $\sigma \in \{0.1, 0.5, 2.0\}$。

```{.python .input #queries-keys-values-nadaraya-watson-regression-1}
%%tab pytorch, jax
sigmas = (0.1, 0.5, 2.0)
estimates = [nadaraya_watson(x_train, y_train, x_val, s)[0] for s in sigmas]
d2l.plot([x_val] * 4 + [x_train], estimates + [y_val, y_train], 'x', 'y',
         legend=[rf'$\sigma$ = {s:g}' for s in sigmas] + ['truth'],
         fmts=('-', 'm--', 'g-.', 'k:', 'C7o'), ylim=(-2.5, 9),
         figsize=(5, 3), legend_loc='upper left')
```

较窄的带宽（$\sigma = 0.1$）会过拟合（overfitting）个别带噪声的标签，而较宽的带宽（$\sigma = 2.0$）会过度平滑，趋向一条水平线。中间值 $\sigma = 0.5$ 除边界附近外都紧密跟踪真实曲线；在边界处，所有邻居都位于同一侧。实践中可以用留一交叉验证来选择 $\sigma$，这只需要把权重矩阵的对角线置零并重新归一化各行（练习 :exref:`ex_queries-keys-values-learned-metric`）。

更广泛地说，$1/\sigma^2$ 作为逆温度，在 softmax 之前乘以原始得分 $-\tfrac{1}{2}(q - k)^2$。放大得分会拉大成对差距，把 softmax 推向独热查找；缩小得分会压缩差距，把 softmax 推向均匀平均。我们将在点积（dot-product）注意力（:numref:`sec_attention-scoring-functions`）中看到同样的温度缩放。

## 注意力权重作为诊断（Attention Weights as a Diagnostic）

因为注意力矩阵 $\mathbf{A}$ 的每一行都是键上的一个概率分布，把 $\mathbf{A}$ 画成热图，就能看出每个查询查阅了哪些键。

```{.python .input #queries-keys-values-nadaraya-watson-regression-in-action-3}
%%tab pytorch, jax
w_narrow, w_wide = (nadaraya_watson(x_train, y_train, x_val, s)[1]
                    for s in (0.1, 2.0))
# show_heatmaps takes (rows of panels, columns of panels, queries, keys)
d2l.show_heatmaps(d2l.stack([w_narrow, w_wide])[None],
                  xlabel='training inputs (keys)',
                  ylabel='test inputs (queries)',
                  titles=[r'$\sigma$ = 0.1', r'$\sigma$ = 2'],
                  figsize=(7, 3), cbar='each')
```

当 $\sigma = 0.1$ 时，权重集中在最近训练输入周围的一条窄对角带上；当 $\sigma = 2.0$ 时，权重在整个数据集（dataset）上广泛铺开：没有任何权重超过均匀值 $1/40 = 0.025$ 的大约两倍；最大的大约是 $0.05$，属于边缘处的查询，它们远处的键仍然只得到大约 $0.002$。

在深度网络中查看注意力热图时，有两点需要注意：

1. **权重显示的是层看向何处，而不是它传递什么：**一个键可以获得很大的注意力权重（attention weight），即便它的值向量为零（如我们向量例子中的 $\mathbf{v}_2 = (0, 0)$），或者落在下游投影的零空间里。要验证一个注意力头的因果作用，需要干预实验（:numref:`sec_what-attention-computes`）。
2. **固定核强制使用静态的相似度量：**在 :eqref:`eq_nadaraya-watson` 中，每个查询都使用输入空间中相同的欧氏距离。然而在序列建模中，相关性依赖于上下文（context）和任务：一个动词可能需要若干个词元之外的句法主语。因此，学习得到的注意力层会在打分之前，把输入投影到可训练的查询空间、键空间和值空间。

## 小结

注意力池化计算值向量的凸组合 $\sum_i \alpha(\mathbf{q}, \mathbf{k}_i)\mathbf{v}_i$，其 softmax 权重 $\alpha(\mathbf{q}, \mathbf{k}_i)$ 在精确的字典查找与均匀平均池化之间光滑插值。与固定大小的循环状态不同，注意力用一条与配对数量 $m$ 无关的规则直接访问所有已存储的键值对，同时工作内存随 $m$ 线性增长。Nadaraya–Watson 核回归对应于使用固定欧氏相似核的注意力池化，其带宽 $\sigma$ 充当 softmax 的温度，支配偏差–方差权衡。尽管注意力热图可以显示查询与键的对齐，要超出固定的输入空间距离，就需要可训练的投影以及学习得到的打分函数。

## 练习

1. **两个值的平均。**设键 $\mathbf{k}_1, \ldots, \mathbf{k}_m$ 标准正交，得分取 $a(\mathbf{q}, \mathbf{k}) = \mathbf{q}^\top \mathbf{k}$，权重由 :eqref:`eq_softmax_attention` 给出。
    1. 对于查询 $\mathbf{q} = c\,(\mathbf{k}_a + \mathbf{k}_b)$，其中 $c > 0$，计算全部 $m$ 个权重，并证明当 $c \to \infty$ 时输出趋于 $\tfrac{1}{2}(\mathbf{v}_a + \mathbf{v}_b)$。
    1. 当 $m = 10$ 时，$c$ 必须多大，才能使被选中的两个键至少获得总权重的 99%？
    1. 现设各键正交，且 $\|\mathbf{k}_b\| = 2\,\|\mathbf{k}_a\|$。求一个再次对 $\mathbf{v}_a$ 与 $\mathbf{v}_b$ 取平均的查询，并说明当 $c \to \infty$ 时 $\mathbf{q} = c\,(\mathbf{k}_a + \mathbf{k}_b)$ 反而会返回什么。

    *改编自 Stanford CS224N，[作业 4](https://web.stanford.edu/class/cs224n/assignments_w25/a4.pdf)，第 1(b) 与 1(c) 题。*
   :exlabel:`ex_queries-keys-values-average-two-values`

1. [code] **有效键数。**对一个查询的权重 $\alpha_i(q)$，定义有效键数 $n_{\textrm{eff}}(q) = 1 / \sum_i \alpha_i(q)^2$。
    1. 设值为 $y_i = g(x_i) + \epsilon_i$，噪声相互独立、方差为 $s^2$，并固定各键。证明估计 :eqref:`eq_nadaraya-watson` 在 $q$ 处的方差为 $s^2 / n_{\textrm{eff}}(q)$。
    1. 对 `sigmas` 中的每个带宽，由 `nadaraya_watson` 返回的权重计算 `x_val` 中每个查询处的 $n_{\textrm{eff}}$，并画出这三条曲线。然后在固定 `x_train` 的情况下把 `y_train` 中的噪声重抽 200 次，并将每个查询处估计的标准差与 $1 / \sqrt{n_{\textrm{eff}}(q)}$ 相比较。

1. [code] **注意力的梯度（gradient）。** ● 设 $a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$，且对 $i = 1, \ldots, m$ 有 $\mathbf{k}_i = \mathbf{v}_i$。用 $p(\mathbf{k}_i; \mathbf{q})$ 表示由 softmax 归一化 :eqref:`eq_softmax_attention` 所定义的、键上的分布。
    1. 证明
       $$\nabla_{\mathbf{q}} \mathop{\textrm{Attention}}(\mathbf{q}, \mathcal{D}) = \textrm{Cov}_{p(\mathbf{k}_i; \mathbf{q})}[\mathbf{k}_i].$$
    1. 由此得出该雅可比矩阵（Jacobian）是半正定的，并确定它对哪些数据库为零矩阵。
    1. 设 $\mathbf{q} = c\,\mathbf{u}$，其中固定方向 $\mathbf{u}$ 使得恰好有一个键取得最大得分 $\mathbf{u}^\top \mathbf{k}_i$。求该雅可比矩阵在 $c \to \infty$ 时的极限，并说明这对用梯度下降训练查询意味着什么。
    1. 在 $m = 8$、$d = 4$ 的随机数据库上，用自动微分验证该恒等式与该极限。

1. [code] **把软查找当作检索。** ● 构造一个由 $m$ 个键组成的数据库，键从 $\mathbb{R}^{16}$ 中的单位球面上均匀抽取，值 $\mathbf{v}_i$ 是下标 $i$ 的独热指示，并用 :eqref:`eq_nadaraya-watson` 中那样归一化的、带宽为 $\sigma$ 的高斯核为它们加权，使输出就是权重向量。用某个已存储键的带噪副本 $\mathbf{q} = \mathbf{k}_i + \boldsymbol{\epsilon}$ 来查询，其中 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \tau^2 \mathbf{I})$。
    1. 证明对每一个 $\sigma > 0$，最大权重都落在离查询最近的键上，因此带宽不影响哪个下标胜出。它确实影响胜者分到多少权重。
    1. 在没有噪声时，正确键上的权重为
       $$\alpha_i = \frac{1}{1 + \sum_{j \neq i} \exp\big(-\|\mathbf{k}_i - \mathbf{k}_j\|^2 / 2\sigma^2\big)}.$$
       对随机单位向量近似 $\mathbf{k}_i^\top \mathbf{k}_j \approx 0$，从而 $\|\mathbf{k}_i - \mathbf{k}_j\|^2 \approx 2$，并推导使 $\alpha_i$ 降到 $0.9$ 的带宽，分别针对 $m = 20$ 和 $m = 200$。随着 $m$ 增大，$\sigma$ 必须如何缩小？
    1. 下一层若要使用查找的输出，就需要把大部分权重放在一个键上，而不仅仅是最大的那一份。当 $\alpha_i \geq 0.5$ 时，称该查询被检索到。对 $m = 20$ 和 $m = 200$，各用 (b) 中该 $m$ 的带宽，把 $\tau$ 从 $0$ 扫到 $1$，并画出检索准确率（accuracy）对 $\tau$ 的曲线。把权重计算为得分 $-\|\mathbf{q} - \mathbf{k}_j\|^2 / 2\sigma^2$ 的 softmax :eqref:`eq_softmax_attention`。解释为什么在 $\tau$ 固定时更大的 $m$ 会降低准确率，尽管查询到正确键的距离并没有改变。

1. [extended] **学习得到的度量。** ● 带学习距离的核回归 :cite:`Weinberger.Tesauro.2007` 用学习得到的相似度取代 :eqref:`eq_nadaraya-watson` 中的固定相似度。从 $[0, 5]^5$ 中均匀抽取 $n = 200$ 个输入 $\mathbf{x}_i$，标签为 $y_i = 2\sin(x_{i1}) + x_{i1} + \epsilon_i$，噪声是标准高斯噪声，因此只有第一个坐标起作用。用下式对查询与键打分
   $$a(\mathbf{q}, \mathbf{k}) = -\tfrac{1}{2} \|\mathbf{W}(\mathbf{q} - \mathbf{k})\|^2, \qquad \mathbf{W} = \textrm{diag}(w_1, \ldots, w_5),$$
   按 :eqref:`eq_softmax_attention` 归一化，并把 $\mathbf{W}$ 拟合到留一误差，其中在 $\mathbf{x}_i$ 处的估计排除配对 $(\mathbf{x}_i, y_i)$。在 $1000$ 个新输入上，对照无噪声函数测量测试误差。
    1. 通过对 $\sigma$ 的网格搜索，拟合各向同性核 $w_1 = \cdots = w_5 = 1/\sigma$。
    1. 从各向同性解出发，用梯度下降拟合这五个尺度。把学到的尺度与每个坐标的相关性相比较，并把测试误差与各向同性核、以及只在其最佳带宽上使用第一个坐标的先知（oracle）相比较。
    1. 把学到的度量与先知度量的留一误差同它们的测试误差相比较，并在 $n = 1000$ 时重复这一比较。这一结果对于从有限样本中学习相似度说明了什么？
    1. 满矩阵 $\mathbf{W} \in \mathbb{R}^{5 \times 5}$ 用同一个线性映射作用到查询和键上，而学习得到的注意力用单独的矩阵 $\mathbf{W}_q$ 与 $\mathbf{W}_k$ 映射它们。指出共享映射所保证、而分离映射会失去的得分 $a$ 的两个性质。
   :exlabel:`ex_queries-keys-values-learned-metric`

[讨论](https://d2l.discourse.group/t/36768)

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §10.1]{.kicker}

查询、键和值：从非参数平滑到注意力<br>**可微查找 · 凸组合 · Nadaraya–Watson 核回归 · 作为温度的带宽**
:::
:::

::: {.slide title="为什么固定大小的循环状态会丢失早期上下文"}
[动机]{.kicker}

::: {.cols .vc}
::: {.col}
- **具体的容量差距：**在读取 $n = 1{,}024$ 个词元的 GPT-2 small 规模模型（$d = 768$）中，词元表示一共持有 $1{,}024 \times 768 = 786{,}432$ 个数，而循环状态只保留 $768$ 个数。
- **过早概括：**循环神经网络在第 $t$ 步写下 $\mathbf{h}_t$ 时，并不知道词元 $t$ 在 $900$ 步之后是否还会被用到。
- **数据库这一替代：**把全部 $m$ 条记录原样存在 $O(md)$ 的内存里，只在**查询**到来时才检索相关的值。
:::

::: {.col .fig .big}
@fig:ch10-attn-qkv-state-vs-db
:::
:::
:::

::: {.slide title="为什么精确的数据库查找无法被训练"}
[从硬查找到软查找]{.kicker}

::: {.cols .vc}
::: {.col}
- **不连续的硬查找：**给定 $\mathcal{D} = \{(2, 10), (5, 20)\}$，精确查询 $q = 5$ 返回 $20$，而 $q = 4$ 找不到匹配（或在中点 $q = 3.5$ 处突然跳跃）。
- **几乎处处梯度为零：**分段常数的阶跃函数在跳跃之外是平坦的，因此它对查询和键的导数几乎处处为零。
- **可微松弛：**对*每一个*键相对查询打分，并返回全部已存储值的光滑 softmax 加权平均。
:::

::: {.col .fig .big}
@fig:ch10-attn-qkv-hard-vs-soft
:::
:::
:::

::: {.slide title="演算示例：两条标量记录上的软查找"}
[标量软查找]{.kicker}

::: {.cols .vc}
::: {.col}
- **用负平方距离打分：**在查询 $q = 4$ 处，键 $k_1 = 2$ 与 $k_2 = 5$ 的得分为 $a_1 = -(4-2)^2 = -4$ 和 $a_2 = -(4-5)^2 = -1$。
- **经由 softmax 归一化：**取指数并除以 $e^{-4} + e^{-1}$，得到权重 $\alpha_1 \approx 0.047$ 和 $\alpha_2 \approx 0.953$。
- **值的凸组合：**
  $$\textrm{Attention}(q=4, \mathcal{D}) = 0.047(10) + 0.953(20) \approx 19.53$$
:::

::: {.col .fig}
@fig:ch10-attn-qkv-scalar-trace
:::
:::
:::

::: {.slide title="在向量记录上形式化注意力池化"}
[数学表述]{.kicker}

::: {.cols .vc}
::: {.col}
- **注意力池化：**在 $m$ 条记录 $\mathcal{D} = \{(\mathbf{k}_i, \mathbf{v}_i)\}_{i=1}^m$ 上，$\mathbf{q}, \mathbf{k}_i \in \mathbb{R}^d$，且 $\mathbf{v}_i \in \mathbb{R}^{d_v}$：
  $$\textrm{Attention}(\mathbf{q}, \mathcal{D}) \stackrel{\textrm{def}}{=} \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i \in \mathbb{R}^{d_v}$$
- **单纯形（simplex）约束：**$\alpha(\mathbf{q}, \mathbf{k}_i) \ge 0$ 且 $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i) = 1$，把输出限制在 $\{\mathbf{v}_i\}$ 的凸包内。
- **插值的谱：**独热权重 $\mathbf{e}_{i^*}$ 恢复精确查找；均匀权重 $1/m$ 恢复平均池化。
:::

::: {.col .fig}
@fig:ch10-attn-qkv-simplex-spectrum
:::
:::
:::

::: {.slide title="从相容性得分到 softmax 权重"}
[softmax 归一化]{.kicker}

::: {.cols .vc}
::: {.col}
- **softmax 映射：**任意实数相容性得分 $a(\mathbf{q}, \mathbf{k}_i) \in \mathbb{R}$ 经由下式映射到单纯形：
  $$\alpha(\mathbf{q}, \mathbf{k}_i) = \frac{\exp(a(\mathbf{q}, \mathbf{k}_i))}{\sum_{j=1}^m \exp(a(\mathbf{q}, \mathbf{k}_j))}$$
- **平移不变性：**给所有得分加上任意与键无关的常数 $c(\mathbf{q})$ 都会消去，因此权重只依赖于差值 $a_j - a_i$。
- **数值稳定性：**减去 $M = \max_j a_j$ 把所有指数限制在不超过 $0$，从而避免上溢，或 $0/0$ 的下溢。
:::

::: {.col .fig}
@fig:ch10-attn-qkv-shift-invariance
:::
:::
:::

::: {.slide title="演算示例：平面上的向量软查找"}
[二维向量查找]{.kicker}

::: {.cols .vc}
::: {.col}
- **查询 $\mathbf{q} = (1, 1)$，共 3 条记录：**在 $s_i = -\|\mathbf{q} - \mathbf{k}_i\|^2$ 下，键 $(1,1)$、$(2,1)$ 和 $(0,0)$ 的得分为 $0, -1, -2$，权重为 $(0.67, 0.24, 0.09)$。
- **并不彻底的承诺：**即便精确匹配 $\mathbf{k}_1 = \mathbf{q}$，也只捕获 $67\%$ 的权重，除非把得分放大。
- **零值的稀释：**记录 2 的值为 $\mathbf{v}_2 = (0, 0)$，它对求和贡献为零，却吸收了 $24\%$ 的权重，并把 $\mathbf{o} \approx (1.03, 2.09)$ 拉向原点。
:::

::: {.col .fig .big}
@fig:ch10-attn-qkv-vector-trace
:::
:::
:::

::: {.slide title="几何观点：已存储值的凸包"}
[注意力的几何]{.kicker}

::: {.cols .vc}
::: {.col}
- **凸包不变量：**因为 $\alpha_i \ge 0$ 且 $\sum_{i=1}^m \alpha_i = 1$，输出 $\mathbf{o}$ 被严格限制在 $\{\mathbf{v}_1, \ldots, \mathbf{v}_m\}$ 的凸包内（以 $(1,3)$、$(0,0)$ 和 $(4,1)$ 为顶点的三角形）。
- **放大得分会收紧承诺：**把所有得分乘以 $10$（变为 $0, -10, -20$）会把 $99.995\%$ 的权重集中到 $\mathbf{k}_1$ 上，把 $\mathbf{o}$ 拉到顶点 $\mathbf{v}_1 = (1, 3)$。
- **不能外推：**softmax 注意力在已存储的值之间插值；它永远不能输出它们凸包之外的点。
:::

::: {.col .fig}
![软查找把得分映射为单纯形上的权重，并输出值三角形内部的一个点。](../img/mdl-attention-soft-lookup.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="长度无关与线性的内存增长"}
[系统规模]{.kicker}

::: {.cols .vc}
::: {.col}
- **与长度无关的规则：**注意力池化算子 $\sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\mathbf{v}_i$ 没有绑定到上下文长度 $m$ 上的参数。
- **线性的键值内存：**在 GPT-2 small（$d = 768, H = 12, d_h = 64$）中，当 $m = 1{,}024$ 时，一个头存储 $2 \times 1{,}024 \times 64 = 131{,}072$ 个浮点数（$12$ 个头共 $1.57\text{M}$ 个浮点数，而循环神经网络是 $768$ 个）。
- **直接的一跳访问：**词元 $m$ 经由 $\alpha(\mathbf{q}_m, \mathbf{k}_1)$ 直接对词元 $1$ 打分，而无须循环压缩。
:::

::: {.col .fig .big}
@fig:ch10-attn-qkv-memory-scaling
:::
:::
:::

::: {.slide title="经典前身：Nadaraya–Watson 回归"}
[非参数统计（1964）]{.kicker}

早在深度学习之前，Nadaraya（1964）与 Watson（1964）就把非参数回归表述为训练数据集 $\{(x_i, y_i)\}_{i=1}^n$ 上的注意力池化：

$$f(q) = \sum_{i=1}^n y_i \, \frac{K(q, x_i)}{\sum_{j=1}^n K(q, x_j)}, \qquad K(q, k) = \exp\!\left(-\frac{\|q - k\|^2}{2\sigma^2}\right)$$

- **数据库的对应：**训练输入 $x_i$ 充当**键**，训练标签 $y_i$ 充当**值**，测试位置 $q$ 充当**查询**。
- **与 softmax 注意力等价：**对任意严格为正的核 $K(q, k) > 0$，把 $K(q, x_i)$ 在各键上归一化，等同于得分为 $a(q, k) = \log K(q, k) = -\|q - k\|^2 / (2\sigma^2)$ 的 softmax 注意力。
- **统计相合性：**当 $n \to \infty$ 且带宽 $\sigma \to 0$ 的速度适当时，$f(q)$ 收敛到真实的条件期望 $\mathbb{E}[y \mid x = q]$。
:::

::: {.slide title="合成基准与向量化实现"}
[代码实现]{.kicker}

我们在 $[0, 5)$ 上从 $y = 2\sin(x) + x + \epsilon$（$\epsilon \sim \mathcal{N}(0, 1)$）抽取 $n = 40$ 个带噪声的观测，并通过广播计算所有查询–键距离：

::: {.cols .vc}
::: {.col}
- **广播得到的距离矩阵：**`x_val[:, None] - x_train[None, :]` 把 `(50, 1)` 对 `(1, 40)` 广播，形成成对差值 $q - k_i$ 的 `(50, 40)` 矩阵。
- **按行归一化：**`k / k.sum(1, keepdims=True)` 把每个查询行在全部 $40$ 个键上归一化，`attention_w @ y_train` 用一次矩阵–向量积算出全部 $50$ 个预测。
:::

::: {.col .fig}
@queries-keys-values-nadaraya-watson-regression-in-action-2
:::
:::
:::

::: {.slide title="带宽如何控制偏差–方差权衡"}
[可视化估计量]{.kicker}

::: {.cols .vc}
::: {.col}
- **窄带宽（$\sigma = 0.1$）：**低偏差、高方差；权重集中在最近的训练点上（$\to$ 当 $\sigma \to 0$ 时的 1 近邻插值），并追逐个别的噪声尖峰。
- **中间值（$\sigma = 0.5$）：**在内部紧密跟踪真实曲线 $2\sin(x) + x$，只在所有邻居都位于同一侧的边界附近滞后。
- **宽带宽（$\sigma = 2.0$）：**高偏差、低方差；权重拉平到 $1/n$ 附近，过度平滑到全局样本均值 $\bar{y}$。
:::

::: {.col .fig}
@!queries-keys-values-nadaraya-watson-regression-1
:::
:::
:::

::: {.slide title="带宽作为 softmax 的逆温度"}
[尖锐度旋钮]{.kicker}

::: {.cols .vc}
::: {.col}
- **把逆方差当作温度（$\beta = 1/\sigma^2$）：**
  $$\alpha_i(q) = \mathrm{softmax}_i\!\left(\frac{1}{\sigma^2} \cdot \left(-\frac{1}{2}\|q - k_i\|^2\right)\right)$$
- **低温（$\sigma \to 0$，很大的 $1/\sigma^2$）：**把成对得分差距拉向 $\Delta a / \sigma^2 \to \infty$，推动 softmax 趋向**独热 argmax** 查找。
- **高温（$\sigma \to \infty$，很小的 $1/\sigma^2$）：**把得分差距压缩到零附近，推动权重趋向**均匀的 $1/n$** 平均（令 $\sigma: 2.0 \to 0.1$ 会使得分差距乘以 $400\times$）。
:::

::: {.col .fig}
@fig:ch10-attn-qkv-temperature-dial
:::
:::
:::

::: {.slide title="有效键数与估计量方差"}
[统计诊断]{.kicker}

有多少个键真正对一个查询的预测有贡献？若 $y_i = g(x_i) + \epsilon_i$，观测噪声相互独立且 $\textrm{Var}(\epsilon_i) = s^2$，则注意力估计的条件方差为：

$$\textrm{Var}\!\left(\sum_{i=1}^n \alpha_i(q)\, y_i \,\middle|\, \mathbf{x}\right) = s^2 \sum_{i=1}^n \alpha_i(q)^2 = \frac{s^2}{n_{\textrm{eff}}(q)}, \qquad n_{\textrm{eff}}(q) \stackrel{\textrm{def}}{=} \frac{1}{\sum_{i=1}^n \alpha_i(q)^2}$$

- **有效样本量 $n_{\textrm{eff}}(q) \in [1, n]$：**衡量在查询 $q$ 处实际上平均了多少个训练值。
- **独热极限（$\sigma \to 0$）：**$\sum_i \alpha_i^2 = 1$ $\to$ $n_{\textrm{eff}}(q) = 1$，留下完整的单次观测噪声方差 $s^2$。
- **均匀极限（$\sigma \to \infty$）：**$\alpha_i = 1/n$ $\to$ $\sum_i \alpha_i^2 = 1/n$ $\to$ $n_{\textrm{eff}}(q) = n$，把噪声方差降到 $s^2/n$。
:::

::: {.slide title="检视注意力权重热图"}
[可视化诊断]{.kicker}

::: {.cols .vc}
::: {.col}
- **行随机矩阵：**$\mathbf{A} \in \mathbb{R}^{n_q \times n_k}$ 的每一行都是一个查询在键上的概率分布。
- **$\sigma = 0.1$ 时的对角带：**排序后的查询和键形成一条细的对角脊，每个查询只查阅 $2$–$3$ 个局部键。
- **$\sigma = 2.0$ 时的弥散片：**概率质量铺在几乎全部 $40$ 个键上，至多约为均匀基线（baseline）$1/40 = 0.025$ 的两倍（边缘处峰值 $\approx 0.05$）。
:::

::: {.col .fig}
@!queries-keys-values-nadaraya-watson-regression-in-action-3
:::
:::
:::

::: {.slide title="陷阱 1：超出范围的查询与下溢"}
[数值与统计陷阱]{.kicker}

::: {.cols .vc}
::: {.col}
- **凸包钳制：**当 $q \to \infty$、超出 $[0, 5)$ 时，最近的边界键 $x_{\max}$ 压过所有其他键，于是 $f(q) \to y_{\max}$（一条无法跟随线性趋势的平坦渐近线）。
- **Float32 下溢为 `NaN`：**在 $q = 15, \sigma = 0.5$ 处，指数 $-(q - x_i)^2/(2\sigma^2) < -200$ 使 `float32` 下溢，$\exp(-200) \to 0.0$，于是 `k / k.sum()` 算出 `0.0 / 0.0 = NaN`。
- **修复：**把对数得分 $-(q - k_i)^2/(2\sigma^2)$ 直接送入减去最大值之后的 `softmax`。
:::

::: {.col .fig .big}
@fig:ch10-attn-qkv-underflow-pitfall
:::
:::
:::

::: {.slide title="陷阱 2：为什么固定核与热图会误导"}
[可解释性与建模限度]{.kicker}

在构建深层注意力层之前，请记住固定核池化的两个根本局限：

- **1. 注意力权重显示的是层*看向何处*，而不是它*传递什么*：**在我们的二维向量例子中，键 $\mathbf{k}_2 = (2, 1)$ 获得了 $24\%$ 的注意力权重，尽管它的值 $\mathbf{v}_2 = (0, 0)$ 什么也没有传递。在深度网络中，一个被高度关注的词元，若其值落在下游投影的零空间里，因果效应就是零。
- **2. 固定的输入空间度量无法捕捉句法相关性或任务相关性：**Nadaraya–Watson 用单一的各向同性带宽 $\sigma$，在原始输入坐标中度量欧氏距离 $\|q - k\|^2$。
- **为什么深度网络要学习投影：**在语言或视觉中，寻找主语的动词或寻找先行词的代词，需要**学习得到的查询、键和值投影**（$\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$），从而由任务来定义相似度。
:::

::: {.slide title="概念检查：软查找、带宽与缩放"}
[检查你的理解]{.kicker}

根据 softmax 注意力的公式，解答下面三个问题：

1. **带宽减半：**在带宽 $\sigma$ 下，两个键的注意力权重之比为 $\alpha_1 / \alpha_2 = 2 : 1$。如果把带宽减半为 $\sigma / 2$，新的权重比 $\alpha_1' / \alpha_2'$ 是多少？
2. **标准正交键的平均：**设 $\mathbf{k}_1, \ldots, \mathbf{k}_m$ 标准正交，点积得分为 $a(\mathbf{q}, \mathbf{k}_i) = \mathbf{q}^\top \mathbf{k}_i$。对于查询 $\mathbf{q} = c\,(\mathbf{k}_1 + \mathbf{k}_2)$，当 $c \to \infty$ 时注意力输出会怎样？
3. **消失的查询梯度：**当 $c \to \infty$ 且 $\boldsymbol{\alpha}$ 收敛到单个获胜键上的独热向量时，梯度 $\nabla_{\mathbf{q}} \textrm{Attention}(\mathbf{q}, \mathcal{D})$ 会怎样？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **$16 : 1$。**把 $\sigma$ 减半会使 $1/\sigma^2$ 乘以 $4$，因此得分差 $\Delta$ 变成 $4\Delta$，而 $e^{4\Delta} = (e^\Delta)^4 = 2^4 = 16$。
2. **它收敛到 $\frac{1}{2}(\mathbf{v}_1 + \mathbf{v}_2)$。**键 $1$ 与键 $2$ 以得分 $c$ 并列，而所有其他键的得分为 $0$，因此它们的权重各自趋于 $e^c / (2e^c + m - 2) \to 1/2$。
3. **它消失（$\to \mathbf{0}$）。**一旦单个键占据权重 $1$，对 $\mathbf{q}$ 的小扰动就几乎不改变权重，softmax 的雅可比矩阵达到饱和。
:::
:::

::: {.slide title="小结：可微的键值查找"}
[要点]{.kicker}

::: {.cols .vc}
::: {.col}
- **软凸池化：**$\textrm{Attention}(\mathbf{q}, \mathcal{D}) = \sum_{i=1}^m \alpha(\mathbf{q}, \mathbf{k}_i)\,\mathbf{v}_i$，其中 $\boldsymbol{\alpha} \in \Delta^{m-1}$。
- **温度与有效键：**带宽 $\sigma$ 从最近邻（$\sigma \to 0, n_{\textrm{eff}} \to 1$）插值到均匀均值（$\sigma \to \infty, n_{\textrm{eff}} \to m$）。
- **减去最大值以保持稳定：**减去 $m(\mathbf{q}) = \max_j a(\mathbf{q}, \mathbf{k}_j)$，可以防止 `0/0 = NaN` 的下溢。
:::

::: {.col .fig .big}
@fig:ch10-attn-qkv-summary
:::
:::
:::
