```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('pytorch', 'tensorflow', 'jax')
```

# 多保真度超参数优化（Multi-Fidelity Hyperparameter Optimization）
:label:`sec_mf_hpo`

即便在中等规模数据集（dataset）上，训练神经网络（neural network）也可能很昂贵。
取决于配置空间（configuration space）（:numref:`sec_intro_config_spaces`），
超参数优化（hyperparameter optimization）需要数十到数百次函数求值
才能找到表现良好的超参数（hyperparameter）配置。正如我们在
:numref:`sec_rs_async` 中所见，我们可以通过利用并行资源显著加速 HPO 的总体墙钟时间（wall-clock time），但这并不减少所需的总
计算量。

在本节中，我们将说明如何加速超参数配置的
求值。随机搜索（random search）等方法给每次超参数
求值分配相同数量的
资源（例如轮数、训练数据点）。:numref:`img_samples_lc` 描绘了一组用不同超参数配置训练的神经网络的学习曲线。几轮之后，我们已经
能够从视觉上区分表现良好与次优
的配置。然而，学习曲线带噪声，我们可能仍需要
完整的 100 轮才能识别表现最好的那个。

![随机超参数配置的学习曲线](../img/samples_lc.svg)
:label:`img_samples_lc`

多保真度（multi-fidelity）超参数优化把更多资源
分配给有希望的配置，并提前停止表现差的配置的求值。
这加速了优化过程，因为我们可以用相同的总资源量尝试更多
配置。

更形式地，我们扩展 :numref:`sec_definition_hpo` 中的定义，
使我们的目标函数 $f(\mathbf{x}, r)$ 得到一个额外输入
$r \in [r_{\mathrm{min}}, r_{\mathrm{max}}]$，指定我们愿意为求值配置 $\mathbf{x}$ 花费的资源量。我们假定
误差 $f(\mathbf{x}, r)$ 随 $r$ 减小，而计算
代价 $c(\mathbf{x}, r)$ 增大。通常，$r$ 表示训练神经网络的
轮数，但它也可以是训练
子集大小或交叉验证折数。

```{.python .input #sh-intro-multi-fidelity-hyperparameter-optimization}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #sh-intro-multi-fidelity-hyperparameter-optimization}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #sh-intro-multi-fidelity-hyperparameter-optimization}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #sh-intro-multi-fidelity-hyperparameter-optimization-1}
%%tab pytorch, tensorflow, jax
from collections import defaultdict
from scipy import stats
```

```{.python .input #sh-intro-multi-fidelity-hyperparameter-optimization-2}
%%tab pytorch, tensorflow, jax
d2l.set_figsize()
```

## 逐次减半（Successive Halving）
:label:`sec_mf_hpo_sh`

把随机搜索适配到多保真度设定的最简单方式之一是
*逐次减半*（successive halving） :cite:`jamieson-aistats16,karnin-icml13`。基本
想法是从 $N$ 个配置开始，例如从
配置空间随机采样，并且每个只训练 $r_{\mathrm{min}}$ 轮。我们
然后丢弃表现最差的一部分试验，并把剩下的
训练更久。迭代这一过程，更少的试验运行更久，直到至少一次试验达到 $r_{\mathrm{max}}$ 轮。

更形式地，考虑最小预算 $r_{\mathrm{min}}$（例如 1 轮）、最大
预算 $r_{\mathrm{max}}$，例如先前例子中的 `max_epochs`，以及减半
常数 $\eta\in\{2, 3, \dots\}$。为简单起见，假定
$r_{\mathrm{max}} = r_{\mathrm{min}} \eta^K$，其中 $K \in \mathbb{N}$。初始
配置数目于是为 $N = \eta^K$。让我们定义层级集合
$\mathcal{R} = \{ r_{\mathrm{min}}, r_{\mathrm{min}}\eta, r_{\mathrm{min}}\eta^2, \dots, r_{\mathrm{max}} \}$。

一轮逐次减半如下进行。我们从运行 $N$ 次
试验直到第一个层级 $r_{\mathrm{min}}$ 开始。对验证误差排序后，我们保留
前 $1 / \eta$ 比例（相当于 $\eta^{K-1}$ 个配置）并
丢弃其余全部。幸存的试验被训练到下一个层级
（$r_{\mathrm{min}}\eta$ 轮），并重复该过程。在每个层级，
$1 / \eta$ 比例的试验幸存，并且它们的训练以
大 $\eta$ 倍的预算继续。在 $N$ 的这一特定选择下，只有一次
试验会被训练到完整预算 $r_{\mathrm{max}}$。一旦这样一轮
逐次减半完成，我们用一组新的初始
配置开始下一轮，迭代直到总预算花完。

![随机超参数配置的学习曲线。](../img/sh.svg)
:label:`fig_sh_learning_curves`

我们把 :numref:`sec_api_hpo` 中的 `HPOScheduler` 基类子类化，以便
实现逐次减半，允许一个通用的 `HPOSearcher` 对象
采样配置（在下面的例子中，这将是一个 `RandomSearcher`）。
此外，用户必须把最小资源 $r_{\mathrm{min}}$、最大
资源 $r_{\mathrm{max}}$ 与 $\eta$ 作为输入传入。在我们的调度器内部，我们维护一个
仍需在当前层级
$r_i$ 求值的配置队列。每当我们跳到下一个层级时，我们更新该队列。

```{.python .input #sh-intro-successive-halving-1  n=2}
%%tab pytorch, tensorflow, jax
class SuccessiveHalvingScheduler(d2l.HPOScheduler):  #@save
    def __init__(self, searcher, eta, r_min, r_max, prefact=1):
        self.save_hyperparameters()
        # Compute K, which is later used to determine the number of configurations
        self.K = int(np.log(r_max / r_min) / np.log(eta))
        # Define the rungs
        self.rung_levels = [r_min * eta ** k for k in range(self.K + 1)]
        if r_max not in self.rung_levels:
            # The final rung should be r_max
            self.rung_levels.append(r_max)
            self.K += 1
        # Bookkeeping
        self.observed_error_at_rungs = defaultdict(list)
        self.all_observed_error_at_rungs = defaultdict(list)
        # Our processing queue
        self.queue = []
```

开始时我们的队列为空，我们用
$n = \textrm{prefact} \cdot \eta^{K}$ 个配置填满它，这些配置首先在
最小层级 $r_{\mathrm{min}}$ 上求值。这里，$\textrm{prefact}$ 允许我们在不同上下文中复用
代码。就本节而言，我们固定
$\textrm{prefact} = 1$。每当资源变得可用并且 `HPOTuner`
对象查询 `suggest` 函数时，我们从队列返回一个元素。一旦
我们完成一轮逐次减半，这意味着我们已在最高资源水平 $r_{\mathrm{max}}$ 上评估了所有
幸存配置并且我们的队列
为空，我们就用一组新的、随机采样的
配置重新开始整个过程。

```{.python .input #sh-intro-successive-halving-2  n=12}
%%tab pytorch, tensorflow, jax
@d2l.add_to_class(SuccessiveHalvingScheduler)  #@save
def suggest(self):
    if len(self.queue) == 0:
        # Start a new round of successive halving
        # Number of configurations for the first rung:
        n0 = int(self.prefact * self.eta ** self.K)
        for _ in range(n0):
            config = self.searcher.sample_configuration()
            config["max_epochs"] = self.r_min  # Set r = r_min
            self.queue.append(config)
    # Return an element from the queue
    return self.queue.pop()
```

当我们收集到一个新数据点时，我们首先更新搜索器模块。
之后我们检查是否已经在当前层级收集了全部数据点。
如果是，我们对所有配置排序，并把前 $\frac{1}{\eta}$
个配置推入队列。

```{.python .input #sh-intro-successive-halving-3  n=4}
%%tab pytorch, tensorflow, jax
@d2l.add_to_class(SuccessiveHalvingScheduler)  #@save
def update(self, config: dict, error: float, info=None):
    ri = int(config["max_epochs"])  # Rung r_i
    # Update our searcher, e.g if we use Bayesian optimization later
    self.searcher.update(config, error, additional_info=info)
    self.all_observed_error_at_rungs[ri].append((config, error))
    if ri < self.r_max:
        # Bookkeeping
        self.observed_error_at_rungs[ri].append((config, error))
        # Determine how many configurations should be evaluated on this rung
        ki = self.K - self.rung_levels.index(ri)
        ni = int(self.prefact * self.eta ** ki)
        # If we observed all configuration on this rung r_i, we estimate the
        # top 1 / eta configuration, add them to queue and promote them for
        # the next rung r_{i+1}
        if len(self.observed_error_at_rungs[ri]) >= ni:
            kiplus1 = ki - 1
            niplus1 = int(self.prefact * self.eta ** kiplus1)
            best_performing_configurations = self.get_top_n_configurations(
                rung_level=ri, n=niplus1
            )
            riplus1 = self.rung_levels[self.K - kiplus1]  # r_{i+1}
            # Queue may not be empty: insert new entries at the beginning
            self.queue = [
                dict(config, max_epochs=riplus1)
                for config in best_performing_configurations
            ] + self.queue
            self.observed_error_at_rungs[ri] = []  # Reset
```

配置根据它们在当前
层级上观测到的性能排序。

```{.python .input #sh-intro-successive-halving-4  n=4}
%%tab pytorch, tensorflow, jax

@d2l.add_to_class(SuccessiveHalvingScheduler)  #@save
def get_top_n_configurations(self, rung_level, n):
    rung = self.observed_error_at_rungs[rung_level]
    if not rung:
        return []
    sorted_rung = sorted(rung, key=lambda x: x[1])
    return [x[0] for x in sorted_rung[:n]]
```

让我们看看逐次减半在我们的神经网络例子上表现如何。我们
将使用 $r_{\mathrm{min}} = 2$、$\eta = 2$、$r_{\mathrm{max}} = 10$，从而层级为
$2, 4, 8, 10$。

```{.python .input #sh-intro-successive-halving-5  n=5}
min_number_of_epochs = 2
max_number_of_epochs = 10
eta = 2
num_gpus=1

config_space = {
    "learning_rate": stats.loguniform(1e-2, 1),
    "batch_size": stats.randint(32, 256),
}
initial_config = {
    "learning_rate": 0.1,
    "batch_size": 128,
}
```

我们只是把调度器换成新的 `SuccessiveHalvingScheduler`。

```{.python .input #sh-intro-successive-halving-6  n=14}
searcher = d2l.RandomSearcher(config_space, initial_config=initial_config)
scheduler = SuccessiveHalvingScheduler(
    searcher=searcher,
    eta=eta,
    r_min=min_number_of_epochs,
    r_max=max_number_of_epochs,
)
tuner = d2l.HPOTuner(
    scheduler=scheduler,
    objective=d2l.hpo_objective_lenet,
)
tuner.run(number_of_trials=30)
```

我们可以可视化我们评估过的所有配置的学习曲线。
大多数配置被提前停止，只有表现更好的
配置幸存到 $r_{\mathrm{max}}$。把这与普通随机搜索比较，
后者会给每个配置分配 $r_{\mathrm{max}}$。

```{.python .input #sh-intro-successive-halving-7  n=19}
for rung_index, rung in scheduler.all_observed_error_at_rungs.items():
    errors = [xi[1] for xi in rung]
    d2l.plt.scatter([rung_index] * len(errors), errors)
d2l.plt.xlim(min_number_of_epochs - 0.5, max_number_of_epochs + 0.5)
d2l.plt.xticks(
    np.arange(min_number_of_epochs, max_number_of_epochs + 1),
    np.arange(min_number_of_epochs, max_number_of_epochs + 1)
)
d2l.plt.ylabel("validation error")
d2l.plt.xlabel("epochs")
```

最后，注意我们的
`SuccessiveHalvingScheduler` 实现中有一点轻微复杂性。假设一个工作进程空闲可以运行一个作业，并且
当当前层级几乎已经填满、但
另一个工作进程仍在忙于一次求值时调用了 `suggest`。由于我们缺少来自
这个工作进程的指标值，我们无法确定打开
下一个层级的前 $1 / \eta$ 比例。另一方面，我们想给我们的空闲工作进程分配一个作业，
以免它保持空闲。我们的解决方案是开始一轮新的逐次
减半，并把我们的工作进程分配给那里的第一次试验。然而，一旦某个层级在 `update` 中
完成，我们确保把新配置插入
队列开头，使它们优先于
下一轮的配置。

## 小结

在本节中，我们介绍了多保真度超参数
优化的概念，其中我们假定可以访问目标函数的廉价可评估近似，
例如把训练若干
轮之后的验证误差作为完整轮数之后验证误差的代理。
多保真度超参数优化允许减少 HPO 的总体
计算，而不仅仅是减少墙钟时间。

我们实现并评估了逐次减半，一种简单而高效的
多保真度 HPO 算法。

## 练习

1. 考虑一轮逐次减半，其中 $N = \eta^K$ 个配置且 $r_{\mathrm{max}} = r_{\mathrm{min}}\eta^K$，并且每次试验都从头训练，正如 `hpo_objective_lenet` 所做的那样。
    1. 证明每个层级总共训练 $r_{\mathrm{max}}$ 轮，从而一轮训练 $(K+1)r_{\mathrm{max}}$ 轮。用同样的轮数，随机搜索可以把多少个配置训练到 $r_{\mathrm{max}}$？
    2. 对本节的实验，算出 `SuccessiveHalvingScheduler` 的构造函数对 $r_{\mathrm{min}} = 2$、$\eta = 2$ 与 $r_{\mathrm{max}} = 10$ 计算出的 `rung_levels` 与 `K` 的值、每个层级的试验次数，以及一轮中的试验次数与轮数。`tuner.run(number_of_trials=30)` 完成多少轮，并且 `max_epochs=10` 的 30 次随机搜索试验会训练多少轮？
2. :numref:`sec_mf_hpo_sh` 的最后一段描述了当某个层级仍在等待一个结果时调用 `suggest` 会发生什么，并说明被提升的配置被插入 `self.queue` 的开头，从而使它们优先于下一轮的配置。取本节实验的设置，以及共享一个 `SuccessiveHalvingScheduler` 的两个工作进程。层级 $r_{\mathrm{min}}$ 上八个结果中的七个已经到达，第八次试验仍在运行，队列为空，空闲工作进程调用 `suggest`。
    1. 写下这次 `suggest` 调用之后、用第八个结果调用 `update` 之后，以及随后两次 `suggest` 调用各自之后 `self.queue` 的内容。随后两次调用返回哪些配置？
    2. 这与正文中的描述一致吗？如果不一致，改 `suggest` 或 `update` 的一行，使被提升的配置先被返回。通过用一个返回随机数而不是训练模型的目标，驱动两个模拟工作进程的调度器，来检查你的改动。
3. 当噪声使最佳配置在低层级上看起来比其他配置更差时，逐次减半可能丢弃最佳配置。把配置 $i$ 在层级 $r$ 的观测验证误差建模为 $f_i + \epsilon_i$，其中独立的 $\epsilon_i \sim \mathcal{N}(0, \sigma_r^2)$，并假定最佳配置在该层级上比其他 $n - 1$ 个配置中的每一个至少好 $\Delta > 0$。
    1. 令 $M$ 为观测误差小于最佳配置的其他配置数目。证明 $\mathbb{E}[M] \leq (n-1)\,\Phi(-\Delta/(\sqrt{2}\sigma_r))$，其中 $\Phi$ 是标准正态分布的累积分布函数。
    2. 最佳配置仅当 $M \geq n/\eta$ 时才被丢弃。用马尔可夫不等式（Markov's inequality）证明该事件的概率至多为 $\eta\,\Phi(-\Delta/(\sqrt{2}\sigma_r))$。这一论证遵循 :citet:`karnin-icml13` 对逐次减半的分析。
    3. 假定 $\sigma_r = \sigma/\sqrt{r}$。哪一个层级对一轮中丢失最佳配置的概率贡献最大？这对 $r_{\mathrm{min}}$ 的选择意味着什么？
4. 逐次减半需要选择 $r_{\mathrm{min}}$：小的值让我们尝试许多配置，但用不可靠的早期误差给它们排序；大的值可靠地给它们排序，但尝试得少。*Hyperband* :cite:`li-iclr17` 在若干括号中运行逐次减半。在 $r_{\mathrm{max}} = r_{\mathrm{min}}\eta^K$ 下，括号 $s \in \{K, K-1, \ldots, 0\}$ 以资源 $r_{\mathrm{max}}\eta^{-s}$ 启动 $\lceil (K+1)\eta^s/(s+1) \rceil$ 个配置。
    1. 证明：把 `r_min` 设为 $r_{\mathrm{max}}\eta^{-s}$、把 `prefact` 设为 $(K+1)/(s+1)$ 的 `SuccessiveHalvingScheduler`，在舍入意义下以这一数目的配置启动括号 $s$。
    2. 对 $\eta = 3$、$r_{\mathrm{min}} = 1$ 与 $r_{\mathrm{max}} = 27$，列出每个括号的起始资源、每个层级的配置数目，以及当每次试验从头开始时它训练的总轮数。你对这些总数观察到什么？
    3. 当一轮之后的排序已经预测 27 轮之后的排序时，你预期哪个括号返回最佳配置？当它并不预测时呢？
5. 在相等轮数下比较逐次减半与随机搜索。在 $\eta = 3$、$r_{\mathrm{min}} = 1$ 与 $r_{\mathrm{max}} = 9$ 下，一轮逐次减半评估 13 次试验并训练 27 轮，与 `max_epochs=9` 的三次随机搜索试验一样多。
    1. 运行一轮 `SuccessiveHalvingScheduler`，以及三次带 `BasicScheduler` 与目标 `functools.partial(d2l.hpo_objective_lenet, max_epochs=9)` 的随机搜索试验。用不同随机种子把二者各重复三次，并报告每种方法返回的配置在 9 轮之后的验证误差，对三次重复取平均。
    2. 逐次减半在一轮之后评估的配置中，有多大比例的误差高于 0.85，接近 0.9 的机会水平？用这一比例解释比较的结果。对这个模型你会选择怎样的 $r_{\mathrm{min}}$？


:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/12094)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/12094)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/12094)
:end_tab:

<!-- slides -->

::: {.slide title="多保真度 HPO（Multi-Fidelity HPO）"}
::: {.cols .vc}
::: {.col}
随机搜索把大部分计算浪费在糟糕配置上——
把每一个训练到收敛才发现。但你
常常*几轮之后就知道*一个配置没有希望：
训练损失曲线几乎不动。

**多保真度 HPO** 使用廉价、低保真度
求值（少轮、数据的小子集）来*修剪*
糟糕配置，把省下的计算花在
有希望的那些上。
:::

::: {.col .fig .big}
![随机配置的学习曲线：大多数迅速发散；少数升到顶部。](../img/samples_lc.svg)
:::
:::
:::

::: {.slide title="逐次减半（Successive Halving）"}
::: {.cols .vc}
::: {.col}
经典的多保真度算法是**逐次减半**。以小预算运行 $N$ 个
配置；保留前 $1/\eta$，再运行
$\eta\times$ 更久；重复。
:::

::: {.col .fig .big}
![逐次减半：在每个层级修剪糟糕配置，给幸存者加倍预算。](../img/sh.svg)
:::
:::
:::

::: {.slide title="准备（Setup）"}
@sh-intro-multi-fidelity-hyperparameter-optimization
:::

::: {.slide title="逐次减半——算法（Successive halving — algorithm）"}
把预算离散成层级 $r_1 < r_2 < \ldots$。在
层级 $i$：

1. 把所有幸存配置训练到预算 $r_i$ 轮。
2. 按验证误差排序。
3. 保留前 $1/\eta$。丢弃其余。

以 $\eta \times$ 的预算、$1/\eta$ 的配置数目继续到下一层级。每个层级的总计算大致
恒定。

如果 $n_i \approx n_0/\eta^i$ 且 $r_i=r_0\eta^i$，那么
$n_i r_i \approx n_0 r_0$：后面的层级把相同
预算花在更少、更好的配置上。
:::

::: {.slide title="实现：层级与簿记（Implementation: Rungs and Bookkeeping）"}
构造函数固定层级 $r_{\min}\eta^k$（上限为 $r_{\max}$）以及每个层级的记录：

@sh-intro-successive-halving-1
:::

::: {.slide title="实现：采样与排序（Implementation: Sampling and Ranking）"}
`suggest` 以 $r_{\min}$ 轮、$n_0$ 个配置开始新的一轮：

@sh-intro-successive-halving-2

. . .

一个辅助函数返回在某个层级观测到的 $n$ 个最佳配置：

@sh-intro-successive-halving-4
:::

::: {.slide title="实现：提升幸存者（Implementation: Promoting the Survivors）"}
`update` 记录每个结果；一旦某个层级完成，其前 $1/\eta$ 移到下一层级：

@sh-intro-successive-halving-3
:::

::: {.slide title="运行它（Running it）"}
@sh-intro-successive-halving-5

该运行在递增
预算上评估 30 次试验。授课时，保持代码可见但抑制
中间动画帧；下一张幻灯片展示
所得的当前最优轨迹。
:::

::: {.slide title="与随机搜索比较（Comparing to random search）"}
逐次减半使用与
随机搜索*相同的总计算*，但把其中多得多的部分分配给好
配置——在固定
墙钟预算之后有更好的迄今最佳分数：

::: {.cols .vc}
::: {.col}
@-sh-intro-successive-halving-7
:::

::: {.col .fig}
@!sh-intro-successive-halving-7[out=2]
:::
:::
:::

::: {.slide title="回顾（Recap）"}
- 逐次减半 = 基于
  部分训练分数的激进早停。
- 超参数 $\eta$（典型：3 或 4）控制
  减半有多激进。
- 每个层级的总预算保持恒定；幸存者得到
  指数级更多的计算。
- 异步变体（ASHA，下一套幻灯片）把
  这一点推广到并行工作进程且无空闲时间。
:::
