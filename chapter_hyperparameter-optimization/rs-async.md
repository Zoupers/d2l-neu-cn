```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('pytorch')
#required_libs("syne-tune[gpsearchers]==0.3.2")
```

# 异步随机搜索（Asynchronous Random Search）
:label:`sec_rs_async`

正如我们在先前的 :numref:`sec_api_hpo` 中所见，由于超参数（hyperparameter）
配置的昂贵求值，我们可能要等待
数小时甚至数天，随机搜索（random search）才会返回一个好的超参数
配置。在实践中，我们常常能访问一池资源，例如
同一台机器上的多个 GPU，或多台各有一块 GPU 的机器。这就引出一个问题：*我们如何高效地分布随机搜索？*

一般而言，我们区分同步与异步并行
超参数优化（见 :numref:`distributed_scheduling`）。在
同步设定中，我们等待所有并发运行的试验结束，
然后才开始下一批。考虑包含
诸如深度神经网络（deep neural network）的滤波器数目或层数等超参数的配置空间。包含更多
层或滤波器的超参数配置自然需要更长时间才能结束，同一批中的所有其他试验
将不得不在同步点（:numref:`distributed_scheduling` 中的灰色区域）等待，然后我们才能继续优化
过程。

在异步设定中，一旦资源
变得可用，我们立即调度一次新试验。这将最优地利用我们的资源，因为我们可以避免任何
同步开销。对随机搜索，每个新的超参数配置
都独立于所有其他配置被选择，并且特别地不利用
任何先前求值的观测。这意味着我们可以轻易地异步并行化随机
搜索。对那些根据先前观测作决策的更复杂方法，这并不直接（见 :numref:`sec_sh_async`）。
虽然我们需要比顺序设定更多的资源，异步
随机搜索表现出线性加速：如果 $K$ 次试验可以并行运行，某一性能会快
$K$ 倍达到。


![以同步或异步方式分布超参数优化过程。与顺序设定相比，我们可以在保持总计算量不变的同时减少总体墙钟时间。在有掉队者的情况下，同步调度可能导致工作进程空闲。](../img/distributed_scheduling.svg)
:label:`distributed_scheduling`

在本节中，我们将考察异步随机搜索，其中试验在同一台机器上的多个 python 进程中
执行。分布式作业调度
与执行很难从头实现。我们将使用 *Syne Tune*
:cite:`salinas-automl22`，它为我们提供异步
HPO 的简单接口。Syne Tune 被设计为可与不同的执行后端一起运行，感兴趣的读者被邀请研究其简单 API，以便更多了解
分布式 HPO。

```{.python .input #rs-async-asynchronous-random-search}
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #rs-async-asynchronous-random-search-1}
import contextlib
import io
import logging
```

```{.python .input #rs-async-asynchronous-random-search-2}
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
        from syne_tune.optimizer.baselines import RandomSearch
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

首先，我们必须定义一个新的目标函数，使它现在通过 `report` 回调把
性能返回给 Syne Tune。

```{.python .input #rs-async-objective-function  n=34}
def hpo_objective_lenet_synetune(learning_rate, batch_size, max_epochs):
    from d2l import torch as d2l    
    from syne_tune import Reporter

    model = d2l.LeNet(lr=learning_rate, num_classes=10)
    trainer = d2l.HPOTrainer(max_epochs=1, num_gpus=1)
    data = d2l.FashionMNIST(batch_size=batch_size)
    model.apply_init([next(iter(data.get_dataloader(True)))[0]], d2l.init_cnn)
    report = Reporter() 
    for epoch in range(1, max_epochs + 1):
        if epoch == 1:
            # Initialize the state of Trainer
            trainer.fit(model=model, data=data) 
        else:
            trainer.fit_epoch()
        validation_error = trainer.validation_error()
        report(epoch=epoch, validation_error=validation_error)
```

注意，Syne Tune 的 `PythonBackend` 要求依赖在
函数定义内部导入。

## 异步调度器（Asynchronous Scheduler）

首先，我们定义并发评估试验的工作进程数目。我们
还需要指定想运行随机搜索多久，通过定义
总墙钟时间（wall-clock time）的上限。

```{.python .input #rs-async-asynchronous-scheduler-1  n=37}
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

接下来，我们说明想优化哪个指标，以及我们想最小化还是
最大化该指标。也就是说，`metric` 需要对应于传给
`report` 回调的参数名。

```{.python .input #rs-async-asynchronous-scheduler-2  n=38}
mode = "min"
metric = "validation_error"
```

我们使用先前例子中的配置空间。在 Syne Tune 中，这个
字典也可以用来把常量属性传给训练脚本。
我们利用这一特性来传递 `max_epochs`。此外，我们在 `initial_config` 中指定
第一个要评估的配置。

```{.python .input #rs-async-asynchronous-scheduler-3  n=39}
config_space = {
    "learning_rate": loguniform(1e-2, 1),
    "batch_size": randint(32, 256),
    "max_epochs": 10,
}
initial_config = {
    "learning_rate": 0.1,
    "batch_size": 128,
}
```

接下来，我们需要指定作业执行的后端。这里我们只考虑
本地机器上的分布，其中并行作业作为
子进程执行。然而，对大规模 HPO，我们也可以在集群
或云环境中运行它，其中每次试验消耗一个完整实例。

```{.python .input #rs-async-asynchronous-scheduler-4  n=40}
trial_backend = PythonBackend(
    tune_function=hpo_objective_lenet_synetune,
    config_space=config_space,
)
```

我们现在可以创建异步随机搜索的调度器，其行为类似于
:numref:`sec_api_hpo` 中的 `BasicScheduler`。

```{.python .input #rs-async-asynchronous-scheduler-5  n=41}
scheduler = RandomSearch(
    config_space,
    metric=metric,
    mode=mode,
    points_to_evaluate=[initial_config],
)
```

Syne Tune 也有一个 `Tuner`，其中主实验循环与
簿记被集中起来，调度器与后端之间的交互被
中介。

```{.python .input #rs-async-asynchronous-scheduler-6  n=42}
stop_criterion = StoppingCriterion(max_wallclock_time=max_wallclock_time)

tuner = Tuner(
    trial_backend=trial_backend,
    scheduler=scheduler, 
    stop_criterion=stop_criterion,
    n_workers=n_workers,
    print_update_interval=int(max_wallclock_time * 0.6),
)
```

让我们运行分布式 HPO 实验。根据我们的停止准则，
它将运行大约 15 分钟。

```{.python .input #rs-async-asynchronous-scheduler-7  n=43}
tuner.run()
```

所有已评估超参数配置的日志被存储以供进一步
分析。在调优作业期间的任何时刻，我们都可以轻松得到迄今
获得的结果，并绘制当前最优轨迹。

```{.python .input #rs-async-asynchronous-scheduler-8  n=46}
d2l.set_figsize()
tuning_experiment = load_experiment(tuner.name)
tuning_experiment.plot()
```

## 可视化异步优化过程（Visualize the Asynchronous Optimization Process）

下面我们可视化每次试验的学习曲线（图中每种颜色代表一次试验）如何在
异步优化过程中演化。在任何时刻，并发
运行的试验数目等于我们拥有的工作进程数目。一旦一次试验结束，我们立即
开始下一次试验，而不等待其他试验结束。异步调度把工作进程的空闲时间
降到最低。

```{.python .input #rs-async-visualize-the-asynchronous-optimization-process  n=45}
d2l.set_figsize([6, 2.5])
results = tuning_experiment.results

for trial_id in results.trial_id.unique():
    df = results[results["trial_id"] == trial_id]
    d2l.plt.plot(
        df["st_tuner_time"],
        df["validation_error"],
        marker="o"
    )
    
d2l.plt.xlabel("wall-clock time")
d2l.plt.ylabel("objective function")
```

## 小结

我们可以通过把
试验分布到并行资源上，大幅减少随机搜索的等待时间。一般而言，我们区分同步
调度与异步调度。同步调度意味着我们
在前一批结束后采样新一批超参数配置。如果我们有掉队者——比
其他试验需要更多时间才能结束的试验——我们的工作进程需要在同步点等待。异步
调度在资源
变得可用时立即评估新的超参数配置，因此确保所有工作进程在任何时刻都忙碌。虽然随机搜索易于异步分布，并且不
需要对实际算法作任何改动，其他方法则需要一些额外
修改。

## 练习

1. 假设 $K$ 个工作进程运行的试验，其持续时间独立于配置并且彼此独立。
    1. 同步调度一起启动 $K$ 次试验，并等待最慢的那一次。证明：如果持续时间服从均值为 $\mu$ 的指数分布，一批在期望上花费 $\mu H_K$，其中 $H_K = 1 + 1/2 + \cdots + 1/K$，从而工作进程忙碌的时间比例为 $1/H_K$。对 $K = 4$ 与 $K = 12$ 求值这一比例。
    2. 对在 $[T, 2T]$ 上均匀分布的持续时间重复该计算。为什么在第一种情况下同步调度的忙碌比例随 $K$ 增长趋于零，而在第二种情况下不然？
2. 用 `tuning_experiment.results` 度量本节的运行对其工作进程利用得有多好。
    1. 对每次试验，取最后报告的 `st_worker_time` 值，即自该试验创建其 `Reporter` 以来的秒数。把这些值之和除以 `n_workers * max_wallclock_time` 并报告结果。找出 `hpo_objective_lenet_synetune` 在创建 `Reporter` 之前所做的工作，并指出使该比例低于 1 的其他开销。
    2. 在 :numref:`sec_api_hpo` 的顺序 `HPOTuner` 下，测量一次批量大小为 128 的 10 轮试验的运行时间，并把它与本次运行中批量大小相近的试验的 `st_worker_time` 比较。`n_workers` 个工作进程相对顺序随机搜索达到了怎样的加速？当若干工作进程共享一块 GPU 时，为什么它小于 `n_workers`？
3. 从先前结果学习的搜索器，例如贝叶斯优化（Bayesian optimization），在异步调度下面临随机搜索所没有的问题：当一个工作进程空闲时，其他试验仍在运行。假设该搜索器把高斯过程回归（Gaussian process regression）模型（:numref:`chap_gp`）拟合到迄今观测到的验证误差，并提出使采集函数（acquisition function）最小的配置。
    1. 如果采集函数是后验均值 $\mu(\mathbf{x})$，解释为什么在任何新结果到达之前空闲的若干工作进程都会收到相同的配置。
    2. 一种常见补救把每个待定配置 $\mathbf{x}_p$ 当作已经以值 $\mu(\mathbf{x}_p)$ 被观测到。用一次额外观测的后验更新证明：这使后验均值处处不变，并降低 $\mathbf{x}_p$ 附近的后验方差。
    3. 该补救对最小化 $\mu(\mathbf{x})$ 的搜索器有帮助吗？对最小化 $\mu(\mathbf{x}) - \kappa \sigma(\mathbf{x})$（某个 $\kappa > 0$）的搜索器有帮助吗，其中 $\sigma(\mathbf{x})$ 是后验标准差？
4. 考虑 :numref:`sec_dropout` 中实现、并在 :numref:`sec_api_hpo` 练习 1 中使用的 `DropoutMLP` 模型。
    1. 实现一个与 Syne Tune 一起使用的目标函数 `hpo_objective_dropoutmlp_synetune`。确保你的函数在每一轮之后报告验证误差。
    2. 使用 :numref:`sec_api_hpo` 练习 1 的设置，比较随机搜索与贝叶斯优化。如果你使用 SageMaker，可以自由使用 Syne Tune 的基准测试设施以便并行运行实验。提示：贝叶斯优化以 `syne_tune.optimizer.baselines.BayesianOptimization` 提供。
    3. 对本练习，你需要在至少有 4 个 CPU 核的实例上运行。对上面使用的方法之一（随机搜索、贝叶斯优化），分别以 `n_workers=1`、`n_workers=2`、`n_workers=4` 运行实验，并比较结果（当前最优轨迹）。至少对随机搜索，你应当观察到相对工作进程数目的线性缩放。提示：为得到稳健结果，你可能需要对每次若干重复取平均。
5. *进阶*。本练习的目标是在 Syne Tune 中实现一个新的调度器。
    1. 创建一个同时包含 [d2lbook](https://github.com/d2l-ai/d2l-en/blob/master/INFO.md#installation-for-developers) 与 [syne-tune](https://syne-tune.readthedocs.io/en/latest/getting_started.html) 源码的虚拟环境。
    2. 把 :numref:`sec_api_hpo` 练习 2 中的 `LocalSearcher` 实现为 Syne Tune 中的一个新搜索器。提示：阅读[本教程](https://syne-tune.readthedocs.io/en/latest/tutorials/developer/README.html)。或者，你可以遵循这个[例子](https://syne-tune.readthedocs.io/en/latest/examples.html#launch-hpo-experiment-with-home-made-scheduler)。
    3. 在 `DropoutMLP` 基准上比较你的新 `LocalSearcher` 与 `RandomSearch`。


:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/12093)
:end_tab:

<!-- slides -->

::: {.slide title="异步随机搜索（Asynchronous Random Search）"}
随机搜索是*极易并行*（embarrassingly parallel）的——每次试验
独立。有 $K$ 台机器，你会希望得到 $K \times$
加速。但同步并行把时间浪费在
掉队者上：每一批 $K$ 次试验都等待
最慢的那一次。

**异步随机搜索**让每个工作进程保持忙碌：
当一个结束时，立即给它一个新配置。
总墙钟时间的缩放好得多。

![同步与异步并行 HPO：当试验在不同时间结束时，异步避免工作进程空闲。](../img/distributed_scheduling.svg){width=72%}

这套幻灯片围绕上一套幻灯片的 API
抽象接上一个异步调度器。
:::

::: {.slide title="准备（Setup）"}
@rs-async-asynchronous-random-search
:::

::: {.slide title="带模拟墙钟时间的目标（Objective with simulated wall time）"}
一个运行时间依赖于
超参数的玩具目标——清楚地暴露掉队者问题：

@rs-async-objective-function
:::

::: {.slide title="异步调度器（Async scheduler）"}
维护一个工作进程池；每个节拍把新试验
派给空闲工作进程；异步收集已完成的试验结果：

@rs-async-asynchronous-scheduler-1

. . .

@rs-async-asynchronous-scheduler-2
:::

::: {.slide title="调度器（续）（Scheduler (cont.)）"}
@rs-async-asynchronous-scheduler-3

. . .

@rs-async-asynchronous-scheduler-4
:::

::: {.slide title="接上循环（Wiring up the loop）"}
@rs-async-asynchronous-scheduler-5

. . .

@rs-async-asynchronous-scheduler-6
:::

::: {.slide title="循环（续）（Loop (cont.)）"}
运行调优器，然后加载实验结果。原始
Syne Tune 日志包含本地路径与后端命令，因此
幻灯片保留产生图的分析单元，而不是
控制台记录。

@rs-async-asynchronous-scheduler-8
:::

::: {.slide title="墙钟优势（Wall-clock advantage）" except="pytorch"}
所有试验相对墙钟时间的学习曲线。一个
空闲工作进程立刻开始下一次试验，因此没有工作进程
坐着等待掉队者：

@rs-async-visualize-the-asynchronous-optimization-process
:::

::: {.slide title="墙钟优势（Wall-clock advantage）" only="pytorch"}
所有试验相对墙钟时间的学习曲线。一个
空闲工作进程立刻开始下一次试验，因此没有工作进程
坐着等待掉队者：

::: {.cols .vc}
::: {.col}
@-rs-async-visualize-the-asynchronous-optimization-process
:::

::: {.col .fig}
@!rs-async-visualize-the-asynchronous-optimization-process[out=2]
:::
:::
:::

::: {.slide title="回顾（Recap）"}
- 异步随机搜索 ≈ 同步随机搜索（统计上），
  但墙钟上好得多。
- 骨架（工作进程池、按可用性派发）
  推广到*任何* HPO 算法——不只是随机
  搜索。
- 生产级 HPO 库（SyneTune、Ray Tune）把
  异步作为默认。
:::
