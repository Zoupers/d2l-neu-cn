```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('pytorch')
#required_libs("syne-tune[gpsearchers]==0.3.2")
```

# 异步逐次减半（Asynchronous Successive Halving）

:label:`sec_sh_async`

正如我们在 :numref:`sec_rs_async` 中所见，我们可以通过把超参数（hyperparameter）配置的求值分布到
多个实例，或单个实例上的多个 CPU / GPU，来加速 HPO。然而，
与随机搜索（random search）相比，在分布式设定中异步运行
逐次减半（successive halving, SH）并不直接。在我们能
决定下一步运行哪个配置之前，我们必须先收集当前层级上的全部
观测。这要求在每个层级上同步工作进程。例如，对最低层级
$r_{\mathrm{min}}$，我们必须先评估全部 $N = \eta^K$ 个配置，然后才能
把其中 $\frac{1}{\eta}$ 提升到下一个层级。

在任何分布式系统中，同步通常意味着工作进程的空闲时间。
首先，我们常常观察到超参数配置之间训练时间的高度差异。例如，假定每层的滤波器数目是一个
超参数，那么滤波器更少的网络比
滤波器更多的网络训练得更快，这意味着由于掉队者（straggler）而产生工作进程空闲时间。
此外，一个层级上的槽位数并不总是工作进程数目的倍数，
在这种情况下，一些工作进程甚至可能在一整批上闲置。

图 :numref:`synchronous_sh` 展示了 $\eta=2$ 的同步 SH 对四次不同试验、两个工作进程的调度。我们从评估 Trial-0 与
Trial-1 一轮开始，一旦它们结束就立即继续下两次试验。我们必须先等到 Trial-2 结束，它比其他试验花费
实质上更多的时间，然后我们才能把最好的两次
试验，即 Trial-0 与 Trial-3，提升到下一个层级。这导致
Worker-1 空闲。然后，我们继续 Rung 1。这里 Trial-3 也比 Trial-0 花费更久，
这导致 Worker-0 额外的空闲时间。一旦我们到达 Rung-2，只剩
最佳试验 Trial-0，它只占用一个工作进程。为避免
Worker-1 在这段时间空闲，SH 的大多数实现已经继续
下一轮，并在第一个层级上开始评估新试验（例如 Trial-4）。

![带两个工作进程的同步逐次减半。](../img/sync_sh.svg)
:label:`synchronous_sh`

异步逐次减半（asynchronous successive halving, ASHA） :cite:`li-arxiv18` 把 SH 适配到异步
并行场景。ASHA 的主要想法是，一旦我们在当前层级上收集到至少 $\eta$ 个观测，
就把配置提升到下一个层级。
这一决策规则可能导致次优的提升：配置可以被提升到
下一个层级，而事后看来它们与同一层级上的大多数其他配置相比并不有利。另一方面，我们以这种方式摆脱了所有同步点。在实践中，这种次优的初始提升对
性能只有适度影响，不仅因为超参数配置的排序在各层级之间常常
相当一致，而且因为层级随时间增长，并
越来越好地反映该水平上指标值的分布。如果一个
工作进程空闲，但没有配置可以被提升，我们就以 $r = r_{\mathrm{min}}$ 开始一个新配置，即第一个层级。

:numref:`asha` 展示了 ASHA 对相同配置的调度。一旦 Trial-1
结束，我们收集两次试验的结果（即 Trial-0 与 Trial-1），并
立即把其中较好的那个（Trial-0）提升到下一个层级。在 Trial-0
在层级 1 上结束后，那里的试验太少，不足以支持进一步
提升。因此，我们继续层级 0 并评估 Trial-3。一旦 Trial-3 结束，
Trial-2 仍在进行。此时我们在层级 0 上已评估 3 次试验，并且已经在层级 1 上评估了一次
试验。由于 Trial-3 在层级 0 上表现差于 Trial-0，
并且 $\eta=2$，我们还不能提升任何新试验，Worker-1 改为从头开始 Trial-4。然而，一旦 Trial-2 结束并且
得分差于 Trial-3，后者就被提升到层级 1。之后，我们
在层级 1 上收集了 2 次评估，这意味着我们现在可以把 Trial-0 提升到
层级 2。与此同时，Worker-1 继续在层级 0 上评估新试验（即
Trial-5）。


![带两个工作进程的异步逐次减半（ASHA）。](../img/asha.svg)
:label:`asha`

```{.python .input #sh-async-asynchronous-successive-halving}
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #sh-async-asynchronous-successive-halving-1}
import contextlib
import io
import logging
import matplotlib.pyplot as plt
```

```{.python .input #sh-async-asynchronous-successive-halving-2}
# Use INFO level so the periodic Syne Tune tuning-status table appears,
# but use a clean format that drops the "INFO:syne_tune.tuner:" prefix.
logging.basicConfig(level=logging.INFO, format="%(message)s", force=True)
# Silence Syne Tune's import-time chatter about optional AWS dependencies
# (sagemaker, s3fs) and Ray Tune. We use the local PythonBackend, so those
# are not needed. Suppress both print() and logging.info() during imports.
_root = logging.getLogger()
_prev_level = _root.level
_root.setLevel(logging.WARNING)
try:
    with contextlib.redirect_stdout(io.StringIO()):
        from syne_tune.config_space import loguniform, randint
        from syne_tune.backend.python_backend.python_backend import PythonBackend
        from syne_tune.optimizer.baselines import ASHA
        from syne_tune import Tuner, StoppingCriterion
        from syne_tune.experiments import load_experiment
finally:
    _root.setLevel(_prev_level)

# Silence the per-trial subprocess-command spam from local_backend and
# drop the per-trial scheduling / completion lines from the tuner logger.
# Keep the periodic "tuning status (last metric is reported)" updates so
# the reader can still see progress over time.
class _DropPerTrialNoise(logging.Filter):
    _DROP = (
        "results of trials will be saved",
        "scheduled ",
        "Trial trial_id ",
    )
    def filter(self, record):
        msg = record.getMessage()
        return not any(s in msg for s in self._DROP)

logging.getLogger("syne_tune.backend.local_backend").setLevel(logging.WARNING)
logging.getLogger("syne_tune.tuner").addFilter(_DropPerTrialNoise())
```

## 目标函数（Objective Function）

我们使用 *Syne Tune*，以及 :numref:`sec_rs_async` 的目标函数，
只在一处改动：每一轮之后它报告验证损失（validation loss）
以及验证误差（validation error），并且 ASHA 根据损失作决策。在每个层级，
Syne Tune 停止其指标超过迄今在那里记录的值的某个分位数（quantile）的试验（第一个层级上是中位数（median）），并让其他每一次
试验继续，包括指标等于该分位数的那一次。误差是
这一规则的糟糕依据，因为它会打平。两轮之后，学习率很小的 LeNet 常常尚未开始学习：它对每张图像预测同一
类别，并且由于每个类别占验证集的十分之一，其误差恰好是 0.9。当第一个层级上超过一半的试验
共享这一值时，中位数也是 0.9，并且它们中没有一个被停止。交叉熵损失是连续的并且不会打平，因此
该规则在每个层级停止预期比例的试验。

```{.python .input #sh-async-objective-function-1  n=54}
def hpo_objective_lenet_synetune(learning_rate, batch_size, max_epochs):
    from d2l import torch as d2l
    from syne_tune import Reporter

    model = d2l.LeNet(lr=learning_rate, num_classes=10)
    trainer = d2l.Trainer(max_epochs=1, num_gpus=1)
    data = d2l.FashionMNIST(batch_size=batch_size)
    model.apply_init([next(iter(data.get_dataloader(True)))[0]], d2l.init_cnn)
    report = Reporter()
    for epoch in range(1, max_epochs + 1):
        if epoch == 1:
            # Initialize the state of Trainer
            trainer.fit(model=model, data=data)
        else:
            trainer.fit_epoch()
        metrics = trainer.validate()
        report(epoch=epoch, validation_loss=metrics['loss'],
               validation_error=1 - metrics['acc'])
```

我们还将使用与先前相同的配置空间（configuration space）：

```{.python .input #sh-async-objective-function-2  n=55}
min_number_of_epochs = 2
max_number_of_epochs = 10
eta = 2

config_space = {
    "learning_rate": loguniform(1e-2, 1),
    "batch_size": randint(32, 256),
    "max_epochs": max_number_of_epochs,
}
initial_config = {
    "learning_rate": 0.1,
    "batch_size": 128,
}
```

## 异步调度器（Asynchronous Scheduler）

首先，我们定义并发评估试验的工作进程数目。我们
还需要指定想运行随机搜索多久，通过定义
总墙钟时间（wall-clock time）的上限。

```{.python .input #sh-async-asynchronous-scheduler-1  n=56}
# Each LeNet trial fits in well under 7 GB of GPU memory, so we can pack
# multiple trials per device. `PythonBackend(rotate_gpus=True)` (the
# default) round-robins trials across detected GPUs and falls back to
# sharing when `n_workers > num_gpus`. Allocate 7 GB per slot — this
# yields 3 slots on a 24 GB card and 4 slots on a 32 GB card after
# driver overhead, e.g. 4×24 GB → 12 slots; 2×32 GB → 8.
import torch
_GB = 1024 ** 3
n_workers = sum(
    torch.cuda.get_device_properties(i).total_memory // (7 * _GB)
    for i in range(torch.cuda.device_count())
) or 1
max_wallclock_time = 15 * 60  # 15 minutes
```

运行 ASHA 的代码是我们对异步
随机搜索所做工作的简单变体。

```{.python .input #sh-async-asynchronous-scheduler-2  n=56}
mode = "min"
metric = "validation_loss"
resource_attr = "epoch"

scheduler = ASHA(
    config_space,
    metric=metric,
    mode=mode,
    points_to_evaluate=[initial_config],
    max_resource_attr="max_epochs",
    resource_attr=resource_attr,
    grace_period=min_number_of_epochs,
    reduction_factor=eta,
)
```

这里，`metric` 与 `resource_attr` 指定与 `report`
回调一起使用的键名，并且 `max_resource_attr` 表示目标函数的哪个输入
对应于 $r_{\mathrm{max}}$。此外，`grace_period` 提供 $r_{\mathrm{min}}$，并且
`reduction_factor` 是 $\eta$。我们可以像先前那样运行 Syne Tune（这将
花费大约 15 分钟）：

```{.python .input #sh-async-asynchronous-scheduler-3  n=57}
trial_backend = PythonBackend(
    tune_function=hpo_objective_lenet_synetune,
    config_space=config_space,
)

stop_criterion = StoppingCriterion(max_wallclock_time=max_wallclock_time)
tuner = Tuner(
    trial_backend=trial_backend,
    scheduler=scheduler,
    stop_criterion=stop_criterion,
    n_workers=n_workers,
    print_update_interval=int(max_wallclock_time * 0.6),
)
tuner.run()
```

注意我们运行的是 ASHA 的一个变体，其中表现不佳的试验被
提前停止。这不同于我们在
:numref:`sec_mf_hpo_sh` 中的实现，那里每个训练作业都以固定的
`max_epochs` 启动。在后一种情况下，一次达到完整 10 轮的表现良好的试验，首先需要训练 1 轮，然后 2 轮，然后 4 轮，然后 8 轮，每次
都从头开始。这种暂停并恢复的调度可以通过在每一轮之后对训练状态做检查点（checkpoint）来高效实现，
但我们在这里避免这一额外复杂性。实验结束后，
我们可以取回结果，并绘制迄今找到的最佳验证损失
对墙钟时间。

```{.python .input #sh-async-asynchronous-scheduler-4  n=59}
d2l.set_figsize()
e = load_experiment(tuner.name)
e.plot()
```

## 可视化优化过程（Visualize the Optimization Process）

再一次，我们以验证误差可视化每次试验的学习曲线（图中每种颜色代表一次试验）。把这与
:numref:`sec_rs_async` 中的异步随机搜索比较。正如我们在
:numref:`sec_mf_hpo` 中对逐次减半所见，许多试验被提前停止，
在某个层级处或其后不久（$r_{\mathrm{min}}$，$\eta r_{\mathrm{min}}$，$\ldots$）。然而，试验并不在同一点停止，因为它们每一轮需要不同的时间量。如果
我们运行标准逐次减半而不是 ASHA，我们就需要同步
我们的工作进程，然后才能把配置提升到下一个层级。

```{.python .input #sh-async-visualize-the-optimization-process  n=60}
d2l.set_figsize([6, 2.5])
results = e.results
for trial_id in results.trial_id.unique():
    df = results[results["trial_id"] == trial_id]
    d2l.plt.plot(
        df["st_tuner_time"],
        df["validation_error"],
        marker="o"
    )
d2l.plt.xlabel("wall-clock time")
d2l.plt.ylabel("validation error")
```

## 小结

与随机搜索相比，逐次减半在异步分布式设定中运行并不那么平凡。为避免同步点，我们尽快把
配置提升到下一个层级，即便这意味着
提升一些错误的配置。在实践中，这通常伤害不大，并且异步相对同步调度的收益通常远高于
次优决策的损失。

## 练习

1. 一轮同步逐次减半，其中 $N = \eta^K$ 个配置且 $r_{\mathrm{max}} = r_{\mathrm{min}}\eta^K$，当每次被提升的试验都从头重新开始时，训练 $(K+1)r_{\mathrm{max}}$ 轮，如 :numref:`sec_mf_hpo_sh` 中那样。
    1. 证明：如果被提升的试验改为从检查点恢复，该轮训练 $r_{\mathrm{max}}(1 + K(1 - 1/\eta))$ 轮，并且重新开始至多多花费因子 $\eta/(\eta - 1)$。
    2. 在本节代码运行的停止变体中，每次试验都以等于 $r_{\mathrm{max}}$ 的 `max_epochs` 开始，并且在层级 $r_j$，Syne Tune 让试验中最好的比例 $r_j/r_{j+1}$ 继续，其中 $r_{j+1}$ 是下一个层级或 $r_{\mathrm{max}}$。假定恰好这些比例继续。证明全部试验中有比例 $r_{\mathrm{min}}/r_j$ 到达 $r_j$，并计算层级 2、4 与 8 以及 $r_{\mathrm{max}} = 10$ 下每次试验的期望轮数。
    3. 那么 ASHA 在 15 分钟内应当启动的试验次数，是 :numref:`sec_rs_async` 中异步随机搜索（它把每次试验训练 10 轮）的多少倍？与两次运行中的试验次数比较，并指出轮数计数所遗漏的一项代价。
2. 在本节开头描述的 ASHA 提升变体中，当一次试验处于某层级 $m$ 个结果中最好的 $\lfloor m/\eta \rfloor$ 个之中、并且此前尚未被提升时，它就被提升。令 $r_{\mathrm{max}} = r_{\mathrm{min}}\eta^K$。
    1. 证明：在任何试验到达 $r_{\mathrm{max}}$ 之前，至少必须有 $\eta^K$ 次试验在层级 $r_{\mathrm{min}}$ 结束，与同步逐次减半一样。
    2. 在代码运行的停止变体中，第一个到达某个层级的试验总是继续，因为单个记录值并不能确定一个截止。在第一次试验能够到达 $r_{\mathrm{max}}$ 之前，必须有多少次试验在 $r_{\mathrm{min}}$ 结束？
    3. 这两个答案对一次运行早期的当前最优轨迹意味着什么？
3. 异步决策基于迄今已经到达的结果。假定某层级上试验的指标值是从连续分布独立抽取的，正如验证损失那样，并且以随机次序到达。
    1. 在提升变体中，从一个层级的第一次提升会提升前 $\eta$ 个结果中最好的那个。证明：对一个大的层级，该试验属于该层级上全部试验最好比例 $1/\eta$ 的概率为 $1-(1-1/\eta)^\eta$。对 $\eta = 2, 3, 4$ 求值这一概率，并求它在 $\eta \to \infty$ 时的极限。
    2. 在停止变体中，第 $k$ 个到达层级 $r_j$ 的试验，如果其验证损失至多为 `np.quantile(values, q)`，就继续，其中 `values` 持有迄今在该层级记录的 $k$ 个损失，包括它自己的，并且 $q = r_j/r_{j+1}$。证明它以概率 $(\lfloor (k-1)q \rfloor + 1)/k$ 继续，并对 $q = 1/2$ 与 $k = 1, \ldots, 5$ 求值。一次运行中的哪些试验从中受益？
    3. 从 `e.results`，对层级 2、4 与 8 中的每一个，计算到达该层级并且没有在那里被停止的试验比例，排除时间限制到达时仍在运行的试验。如果一次试验最后报告的轮数位于 $r_j$ 与下一个层级之间，就把它计为在层级 $r_j$ 被停止，因为停止决策可能晚一轮到达。把这些比例与 $r_j/r_{j+1}$ 比较。
4. 正文论证 ASHA 的早期决策伤害不大，因为配置的排序在各层级之间常常一致。用 :numref:`sec_rs_async` 中异步随机搜索的学习曲线检验这一主张，那里每次试验都被训练 10 轮，并且每一轮之后报告其验证误差。用 `load_experiment` 以及那次调优运行的名称加载这些结果。
    1. 对完成了 10 轮的试验，计算 2 轮之后与 10 轮之后误差之间、以及 4 轮之后与 10 轮之后误差之间的 Spearman 秩相关（`scipy.stats.spearmanr`）。
    2. 按这些试验到达每个层级的次序，通过本节运行的停止规则重放它们，应用于验证误差——那次运行记录的唯一指标：层级 2、4 与 8，继续比例 $1/2$、$1/2$ 与 $4/5$，某层级上的第一次试验总是继续，并且误差等于截止的试验继续。忽略停止一次试验会改变后续试验的时机这一事实。10 轮之后误差落在最佳值 0.02 之内的试验中，有多少会被停止，并且在哪些层级？
    3. 以 `grace_period=4` 重复该重放，这给出层级 4 与 8，继续比例为 $1/2$ 与 $4/5$。报告每次重放训练的轮数，以及最佳试验是否幸存。
5. 在 :numref:`sec_api_hpo` 的 API 中实现 ASHA 的提升变体，作为 `d2l.HPOScheduler` 的子类 `ASHAScheduler`，带参数 `searcher`、`eta`、`r_min` 与 `r_max`，以及 `d2l.SuccessiveHalvingScheduler` 的层级。其 `update` 在对应层级记录每个结果。其 `suggest` 从高到低扫描各层级，并返回第一个处于其层级 $m$ 个结果中最好的 $\lfloor m/\eta \rfloor$ 个之中、并且尚未被提升的配置，把 `max_epochs` 设为下一个层级。如果没有这样的配置，它返回一个在 $r_{\mathrm{min}}$ 的新配置。
    1. 用 `d2l.HPOTuner`、`d2l.RandomSearcher` 以及 :numref:`sec_mf_hpo_sh` 的配置空间测试该调度器，在一个立即返回的合成目标上：误差依赖于 `learning_rate`，随 `max_epochs` 减小，并带一点噪声。
    2. 在该目标上把 `ASHAScheduler` 与 `d2l.SuccessiveHalvingScheduler` 各运行 60 次试验，其中 $r_{\mathrm{min}} = 2$、$\eta = 2$ 且 $r_{\mathrm{max}} = 10$。报告每个调度器在每个层级评估的试验次数、每个调度器首次在 $r_{\mathrm{max}}$ 评估一个配置的那次试验，以及每个调度器在 $r_{\mathrm{max}}$ 评估的最佳配置的无噪声误差。


:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/12101)
:end_tab:

<!-- slides -->

::: {.slide title="异步逐次减半（Asynchronous Successive Halving）"}
同步逐次减半有一个问题：在每个
层级，你等待*所有*幸存配置结束
然后才提升。有多个工作进程时，快的配置
先结束，并空闲等待掉队者。

![同步 SH：工作进程在层级边界等待慢试验时闲置。](../img/sync_sh.svg){width=72%}
:::

::: {.slide title="ASHA：无需等待即可提升（ASHA: Promote Without Waiting）"}
**ASHA**（异步逐次减半）修复这一点：
配置一旦合格就提升到下一个层级，
而不等待同批其余配置。工作进程
总有事情可做。

![ASHA：空闲工作进程、合格配置、立即提升。](../img/asha.svg){width=72%}

达到先进水平的 HPO 性能，并且一种
并行机制同时处理早停
与并行派发。
:::

::: {.slide title="ASHA 准备（ASHA Setup）"}
导入 Syne Tune 的 ASHA 调度器，并复用与随机搜索幻灯片相同的目标
家族。唯一的新想法是
`max_epochs` 成为资源预算：

@sh-async-asynchronous-successive-halving
:::

::: {.slide title="以轮数为预算的目标（Objective with Epochs as Budget）"}
目标在每一轮之后报告验证损失与误差，
因此调度器可以停止、继续或提升一次试验，而无需
等待完整训练。ASHA 按损失排序：未训练的
LeNet 预测一个类别（误差恰好 0.9），并且当大多数试验
在那里打平时，中位数截止一个也不停止。

@sh-async-objective-function-1
:::

::: {.slide title="ASHA 配置（ASHA Configuration）"}
层级预算按几何级数增长：

$$r_i = r_{\min}\eta^i,\quad r_i \le r_{\max}.$$

在 $\eta=2$ 下，每个层级大约一半试验前进，并且
幸存者得到两倍的训练预算：

@sh-async-objective-function-2
:::

::: {.slide title="ASHA 调度器（ASHA scheduler）"}
每个层级的“减半簿记”：每本簿记持有已经
完成到预算 $r_i$ 的配置。当一个工作进程
空闲时，查看所有层级，寻找任何
合格提升的配置（在其层级上的前 $1/\eta$）；如果
没有，就采样一个新配置：

提升规则：在层级 $i$ 观测到至少 $\eta$ 次试验之后，
仅当一个配置处于该层级最好的
$\lfloor n_i/\eta \rfloor$ 个分数之中时才提升它。

@sh-async-asynchronous-scheduler-1
:::

::: {.slide title="配置 ASHA 调度器（Configuring the ASHA scheduler）"}
Syne Tune 的 `ASHA` 按验证损失给试验排序，以 `grace_period` 轮启动每一次
试验，并提升前 $1/\eta$：

@sh-async-asynchronous-scheduler-2
:::

::: {.slide title="ASHA 调度器（续）（ASHA scheduler (cont.)）"}
调优器启动被有意从授课
幻灯片中省略：其控制台输出是后端簿记，而不是
概念步骤。相关结果是从已完成实验加载的当前最优曲线。

@sh-async-asynchronous-scheduler-4
:::

::: {.slide title="运行 ASHA（Running ASHA）" only="pytorch"}
@sh-async-visualize-the-optimization-process[out=2]
:::

::: {.slide title="运行 ASHA（Running ASHA）" except="pytorch"}
@sh-async-visualize-the-optimization-process
:::

::: {.slide title="回顾（Recap）"}
- ASHA = 没有层级边界等待的 SH——配置
  一旦合格就提升。
- 工作进程始终忙碌；吞吐量随工作进程数目的缩放
  更接近线性。
- 大规模 HPO 的实用默认选择。SyneTune /
  Ray Tune 都开箱即用地提供 ASHA。
:::
