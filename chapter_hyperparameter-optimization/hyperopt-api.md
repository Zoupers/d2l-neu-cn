```{.python .input  n=1}
%load_ext d2lbook.tab
tab.interact_select('pytorch', 'tensorflow', 'jax')
```

# 超参数优化 API（Hyperparameter Optimization API）
:label:`sec_api_hpo`

在深入方法论之前，我们先讨论一种基本代码
结构，它使我们能够高效实现各种 HPO 算法。一般而言，这里考虑的所有 HPO 算法都需要实现两个决策
原语：*搜索*（searching）与*调度*（scheduling）。第一，它们需要采样新的
超参数（hyperparameter）配置，这常常涉及在
配置空间（configuration space）上的某种搜索。第二，对每个配置，HPO 算法需要
调度其求值，并决定为它分配多少资源。一旦
我们开始求值一个配置，我们就称它为一次*试验*（trial）。我们把
这些决策映射到两个类，`HPOSearcher` 与 `HPOScheduler`。在此之上，
我们还提供一个 `HPOTuner` 类来执行优化过程。

调度器与搜索器这一概念也在流行的 HPO
库中实现，例如 Syne Tune :cite:`salinas-automl22`、Ray Tune
:cite:`liaw-arxiv18` 或 Optuna :cite:`akiba-sigkdd19`。

```{.python .input #hyperopt-api-hyperparameter-optimization-api  n=2}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #hyperopt-api-hyperparameter-optimization-api  n=2}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #hyperopt-api-hyperparameter-optimization-api  n=2}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #hyperopt-api-hyperparameter-optimization-api-1}
%%tab pytorch, tensorflow, jax
import time
from scipy import stats
```

## 搜索器（Searcher）

下面我们定义搜索器的基类，它通过
`sample_configuration` 函数提供一个新的候选
配置。实现该函数的一种简单方式，是均匀随机地采样配置，
正如我们在 :numref:`sec_what_is_hpo` 中对随机搜索（random search）所做的那样。更复杂的
算法，例如贝叶斯优化（Bayesian optimization），将根据先前试验的性能作出这些
决策。因此，这些
算法能够随时间采样更有希望的候选。我们加入
`update` 函数，以便更新先前试验的历史，随后可以
利用它来改进我们的采样分布。

```{.python .input #hyperopt-api-searcher-1  n=3}
%%tab pytorch, tensorflow, jax
class HPOSearcher(d2l.HyperParameters):  #@save
    def sample_configuration(self) -> dict:
        raise NotImplementedError

    def update(self, config: dict, error: float, additional_info=None):
        pass
```

下面的代码展示如何在这一 API 中实现上一节的随机搜索优化器。作为一点扩展，我们允许用户
通过 `initial_config` 指定第一个要评估的配置，而
随后的配置则随机抽取。

```{.python .input #hyperopt-api-searcher-2  n=4}
%%tab pytorch, tensorflow, jax
class RandomSearcher(HPOSearcher):  #@save
    def __init__(self, config_space: dict, initial_config=None):
        self.save_hyperparameters()

    def sample_configuration(self) -> dict:
        if self.initial_config is not None:
            result = self.initial_config
            self.initial_config = None
        else:
            result = {
                name: domain.rvs()
                for name, domain in self.config_space.items()
            }
        return result
```

## 调度器（Scheduler）

除了为新试验采样配置之外，我们还需要决定何时以及
运行一次试验多久。在实践中，所有这些决策都由
`HPOScheduler` 作出，它把新配置的选择委托给
`HPOSearcher`。每当有训练资源
可用时，就会调用 `suggest` 方法。除了调用搜索器的 `sample_configuration` 之外，它
还可以决定诸如 `max_epochs` 这样的参数（即模型训练多久）。每当一次试验返回新的
观测时，就会调用 `update` 方法。

```{.python .input #hyperopt-api-scheduler-1  n=5}
%%tab pytorch, tensorflow, jax
class HPOScheduler(d2l.HyperParameters):  #@save
    def suggest(self) -> dict:
        raise NotImplementedError
    
    def update(self, config: dict, error: float, info=None):
        raise NotImplementedError
```

要实现随机搜索，以及其他 HPO 算法，我们只需要一个基本
调度器，它在每次有新资源
可用时调度一个新配置。

```{.python .input #hyperopt-api-scheduler-2  n=6}
%%tab pytorch, tensorflow, jax
class BasicScheduler(HPOScheduler):  #@save
    def __init__(self, searcher: HPOSearcher):
        self.save_hyperparameters()

    def suggest(self) -> dict:
        return self.searcher.sample_configuration()

    def update(self, config: dict, error: float, info=None):
        self.searcher.update(config, error, additional_info=info)
```

## 调优器（Tuner）

最后，我们需要一个组件来运行调度器/搜索器，并对
结果做一些簿记。下面的代码实现 HPO 试验的顺序
执行，一次评估一个训练作业，
并将作为一个基本例子。我们稍后将使用 *Syne Tune* 处理更可扩展的
分布式 HPO 情形。

```{.python .input #hyperopt-api-tuner  n=7}
%%tab pytorch
class HPOTuner(d2l.HyperParameters):  #@save
    def __init__(self, scheduler: HPOScheduler, objective: callable):
        self.save_hyperparameters()
        self.incumbent, self.incumbent_error = None, None  # Best so far
        self.incumbent_trajectory, self.records = [], []
        self.cumulative_runtime, self.current_runtime = [], 0

    def run(self, number_of_trials):
        for i in range(number_of_trials):
            start_time = time.time()
            config = self.scheduler.suggest()
            print(f"Trial {i}: " + ", ".join(  # Floats to 4 significant digits
                f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}"
                for k, v in config.items()))
            error = float(self.objective(**config))
            self.scheduler.update(config, error)
            runtime = time.time() - start_time
            self.bookkeeping(config, error, runtime)
            print(f"    error = {error:.4f}, runtime = {runtime:.1f} s")
```

```{.python .input #hyperopt-api-tuner  n=7}
%%tab tensorflow
class HPOTuner(d2l.HyperParameters):  #@save
    def __init__(self, scheduler: HPOScheduler, objective: callable):
        self.save_hyperparameters()
        self.incumbent, self.incumbent_error = None, None  # Best so far
        self.incumbent_trajectory, self.records = [], []
        self.cumulative_runtime, self.current_runtime = [], 0

    def run(self, number_of_trials):
        for i in range(number_of_trials):
            start_time = time.time()
            config = self.scheduler.suggest()
            print(f"Trial {i}: " + ", ".join(  # Floats to 4 significant digits
                f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}"
                for k, v in config.items()))
            error = float(self.objective(**config))
            self.scheduler.update(config, error)
            runtime = time.time() - start_time
            self.bookkeeping(config, error, runtime)
            print(f"    error = {error:.4f}, runtime = {runtime:.1f} s")
```

```{.python .input #hyperopt-api-tuner  n=7}
%%tab jax
class HPOTuner(d2l.HyperParameters):  #@save
    def __init__(self, scheduler: HPOScheduler, objective: callable):
        self.save_hyperparameters()
        self.incumbent, self.incumbent_error = None, None  # Best so far
        self.incumbent_trajectory, self.records = [], []
        self.cumulative_runtime, self.current_runtime = [], 0

    def run(self, number_of_trials):
        for i in range(number_of_trials):
            start_time = time.time()
            config = self.scheduler.suggest()
            print(f"Trial {i}: " + ", ".join(  # Floats to 4 significant digits
                f"{k} = {v:.4g}" if isinstance(v, float) else f"{k} = {v}"
                for k, v in config.items()))
            error = float(self.objective(**config))
            self.scheduler.update(config, error)
            runtime = time.time() - start_time
            self.bookkeeping(config, error, runtime)
            print(f"    error = {error:.4f}, runtime = {runtime:.1f} s")
```

## 对 HPO 算法性能做簿记（Bookkeeping the Performance of HPO Algorithms）

对任何 HPO 算法，我们最感兴趣的是给定
墙钟时间（wall-clock time）之后表现最好的
配置（称为*当前最优配置*（incumbent））及其验证误差。这就是为什么我们按迭代跟踪 `runtime`，它包括
运行一次求值的时间（调用 `objective`）以及
作出决策的时间（调用 `scheduler.suggest`）。随后，我们将绘制
`cumulative_runtime` 对 `incumbent_trajectory`，以可视化由 `scheduler`
（以及 `searcher`）定义的 HPO 算法的*任意时刻性能*（any-time performance）。这使我们不仅能量化优化器找到的配置
工作得有多好，还能量化优化器找到它有多快。

```{.python .input #hyperopt-api-bookkeeping-the-performance-of-hpo-algorithms  n=8}
%%tab pytorch, tensorflow, jax
@d2l.add_to_class(HPOTuner)  #@save
def bookkeeping(self, config: dict, error: float, runtime: float):
    self.records.append({"config": config, "error": error, "runtime": runtime})
    # Check if the last hyperparameter configuration performs better 
    # than the incumbent
    if self.incumbent is None or self.incumbent_error > error:
        self.incumbent = config
        self.incumbent_error = error
    # Add current best observed performance to the optimization trajectory
    self.incumbent_trajectory.append(self.incumbent_error)
    # Update runtime
    self.current_runtime += runtime
    self.cumulative_runtime.append(self.current_runtime)
```

## 例子：优化卷积神经网络的超参数（Example: Optimizing the Hyperparameters of a Convolutional Neural Network）

我们现在用新的随机搜索实现，来优化
:numref:`sec_lenet` 中 `LeNet` 卷积神经网络（convolutional neural network）的
*批量大小*（batch size）与*学习率*（learning rate）。我们先定义目标函数，它
将再次是验证误差。

```{.python .input #hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-1  n=9}
%%tab pytorch
def hpo_objective_lenet(learning_rate, batch_size, max_epochs=10):  #@save
    model = d2l.LeNet(lr=learning_rate, num_classes=10)
    trainer = d2l.HPOTrainer(max_epochs=max_epochs, num_gpus=1)
    data = d2l.FashionMNIST(batch_size=batch_size)
    model.apply_init([next(iter(data.get_dataloader(True)))[0]], d2l.init_cnn)
    trainer.fit(model=model, data=data)
    validation_error = trainer.validation_error()
    return validation_error
```

```{.python .input #hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-1  n=9}
%%tab tensorflow
def hpo_objective_lenet(learning_rate, batch_size, max_epochs=10):  #@save
    model = d2l.LeNet(lr=learning_rate, num_classes=10)
    trainer = d2l.HPOTrainer(max_epochs=max_epochs)
    data = d2l.FashionMNIST(batch_size=batch_size)
    trainer.fit(model=model, data=data)
    validation_error = trainer.validation_error()
    return float(validation_error)
```

```{.python .input #hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-1  n=9}
%%tab jax
def hpo_objective_lenet(learning_rate, batch_size, max_epochs=10):  #@save
    model = d2l.LeNet(lr=learning_rate, num_classes=10)
    trainer = d2l.HPOTrainer(max_epochs=max_epochs, num_gpus=1)
    data = d2l.FashionMNIST(batch_size=batch_size)
    trainer.fit(model=model, data=data)
    validation_error = trainer.validation_error()
    return validation_error
```

我们还需要定义配置空间。第一个要
评估的配置是 SGD 的一个常见默认值，学习率为 0.1，
小批量（minibatch）为 128。

```{.python .input #hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-2  n=10}
config_space = {
    "learning_rate": stats.loguniform(1e-2, 1),
    "batch_size": stats.randint(32, 256),
}
initial_config = {
    "learning_rate": 0.1,
    "batch_size": 128,
}
```

现在我们可以开始随机搜索：

```{.python .input #hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-3}
searcher = RandomSearcher(config_space, initial_config=initial_config)
scheduler = BasicScheduler(searcher=searcher)
tuner = HPOTuner(scheduler=scheduler, objective=hpo_objective_lenet)
tuner.run(number_of_trials=5)
```

下面我们绘制当前最优配置的优化轨迹，以得到随机搜索的任意时刻
性能：

```{.python .input #hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-4  n=11}
board = d2l.ProgressBoard(xlabel="time", ylabel="error")
for time_stamp, error in zip(
    tuner.cumulative_runtime, tuner.incumbent_trajectory
):
    board.draw(time_stamp, error, "random search")
board.show()
```

## 比较 HPO 算法（Comparing HPO Algorithms）

正如训练算法或模型架构一样，理解如何最好地比较不同 HPO 算法很重要。每次 HPO 运行依赖于
两个主要随机性来源：训练过程的随机效应，
例如随机权重初始化或小批量顺序，以及 HPO 算法本身的内在
随机性，例如随机
搜索的随机采样。因此，在比较不同算法时，关键是把每个
实验运行若干次，并报告统计量，例如基于随机数发生器不同种子（seed）的算法多次重复
总体上的均值或中位数。

为说明这一点，我们比较随机搜索（见 :numref:`sec_rs`）与贝叶斯
优化 :cite:`snoek-nips12`，用于调一个前馈
神经网络的超参数。每个算法用不同的随机种子
评估了
$50$ 次。实线表示这 $50$ 次重复上当前最优配置的平均
性能，虚线
表示标准差。我们可以看到，随机搜索与贝叶斯优化
在大约 1000 秒之前表现大致相同，但贝叶斯优化可以
利用过去的观测来识别更好的配置，因此
此后迅速超过随机搜索。


![用于比较两种算法 A 与 B 的示例任意时刻性能图。](../img/example_anytime_performance.svg)
:label:`fig_example_anytime_performance`

## 小结

本节给出了一个简单而灵活的接口，用于实现本章将考察的各种 HPO
算法。类似接口可以在
流行的开源 HPO 框架中找到。我们还考察了如何比较 HPO
算法，以及需要留意的潜在陷阱。

## 练习

1. 本练习的目标是为一个稍难的 HPO 问题实现目标函数，并运行更现实的实验。我们将使用 :numref:`sec_dropout` 中实现的两隐藏层 MLP `DropoutMLP`。
    1. 编写目标函数，它应当依赖于模型的全部超参数以及 `batch_size`。使用 `max_epochs=50`。GPU 在这里没有帮助，因此 `num_gpus=0`。提示：修改 `hpo_objective_lenet`。
    2. 选择一个合理的搜索空间，其中 `num_hiddens_1`、`num_hiddens_2` 是 $[8, 1024]$ 中的整数，暂退法取值落在 $[0, 0.95]$，而 `batch_size` 落在 $[16, 384]$。用 `scipy.stats` 中合理的分布提供 `config_space` 的代码。
    3. 在该例子上以 `number_of_trials=20` 运行随机搜索并绘制结果。务必先评估 :numref:`sec_dropout` 的默认配置，即 `initial_config = {'num_hiddens_1': 256, 'num_hiddens_2': 256, 'dropout_1': 0.5, 'dropout_2': 0.5, 'lr': 0.1, 'batch_size': 256}`。
2. 在本练习中，你将实现一个新的搜索器（`HPOSearcher` 的子类），它根据过去的数据作出决策。它依赖于参数 `probab_local`、`num_init_random`。其 `sample_configuration` 方法工作如下。对前 `num_init_random` 次调用，做与 `RandomSearcher.sample_configuration` 相同的事。否则，以概率 `1 - probab_local`，做与 `RandomSearcher.sample_configuration` 相同的事。否则，挑选迄今达到最小验证误差的配置，随机选择它的一个超参数，并像 `RandomSearcher.sample_configuration` 那样随机采样其值，但保持所有其他值不变。返回这个配置，它与迄今最佳配置相同，只在这一个超参数上不同。
    1. 编写这个新的 `LocalSearcher`。提示：你的搜索器在构造时需要 `config_space` 作为参数。你可以自由使用类型为 `RandomSearcher` 的成员。你还将必须实现 `update` 方法。
    2. 重跑上一练习的实验，但使用你的新搜索器而不是 `RandomSearcher`。试验 `probab_local`、`num_init_random` 的不同取值。然而请注意，不同 HPO 方法之间的恰当比较需要把实验重复若干次，并且理想情况下考虑若干基准任务。
3. `HPOTuner` 把一个配置传给 `objective`，并在训练结束后收到单个验证误差。考虑*中位数停止规则*（median stopping rule）：如果一次试验在第 $r$ 轮的验证误差大于更早试验在第 $r$ 轮误差的中位数，就在第 $r$ 轮之后停止该试验。
    1. 该规则中哪些决策属于搜索器，哪些属于调度器？
    2. 解释为什么该规则不能用现有写法的 `HPOTuner`、`HPOScheduler` 与 `hpo_objective_lenet` 实现。列出使它成为可能所需的接口改动：目标必须报告什么以及何时报告，调优器必须调用调度器的哪个方法以及何时调用，以及调优器如何得知一次试验将被停止。
    3. 被停止的试验从不在 `max_epochs` 报告误差。`bookkeeping` 是否应当允许这样的试验成为当前最优配置？画出两条使答案要紧的学习曲线。
4. `HPOTuner` 在 `tuner.records` 中记录每次试验的运行时间。以 `functools.partial(hpo_objective_lenet, max_epochs=3)` 作为目标，把 LeNet 例子运行 10 次试验。
    1. 绘制每次试验的运行时间对其批量大小 $B$，用最小二乘拟合 $\textrm{runtime} \approx a + b/B$，并报告 $a$ 与 $b$。这两项分别对应一次试验的哪些部分？为什么第一次试验可能是离群点？
    2. :numref:`fig_example_anytime_performance` 用墙钟时间而不是试验次数度量代价。假设两个搜索器找到质量相同的配置，但其中一个偏好小批量大小。它们的任意时刻曲线如何不同？何时墙钟时间是比较搜索器代价的更好度量，何时是试验次数？
5. 本节要求在比较 HPO 算法之前，用不同随机种子重复运行。为使运行保持简短，使用 `functools.partial(hpo_objective_lenet, max_epochs=3)` 作为目标。
    1. 用 `HPOTuner` 把随机搜索运行三次，每次 5 次试验，每次以不同方式为 NumPy 的全局随机数发生器设定种子，`scipy.stats` 用它来采样。三次运行在不同的 `cumulative_runtime` 值上记录其当前最优误差。写一个函数，把每条 `incumbent_trajectory` 作为阶跃函数在公共时间网格上求值，并返回跨运行的均值与标准差，并像 :numref:`fig_example_anytime_performance` 那样把二者都画出来。
    2. 跨运行的散布有两个来源：搜索器采样的配置，以及训练的随机性。用同一代码设计一个只度量第二个来源的实验，运行它，并报告这两个来源中哪一个主导最终当前最优误差的散布。
    3. 令 $\sigma$ 为你测得的最终当前最优误差的标准差。在两种算法的平均最终误差之差 0.005 达到该差的标准误的两倍之前，每种算法需要多少次运行？


:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/12092)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/12092)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/12092)
:end_tab:

<!-- slides -->

::: {.slide title="HPO API 模式（The HPO API Pattern）"}
HPO 算法有共同结构。接下来的两套幻灯片
将替换部件（并行调度、多保真度）。
这套幻灯片抽出共同骨架：

- **搜索器** — 提出下一个配置。随机、
  贝叶斯、进化，……
- **调度器** — 决定运行哪些试验、何时
  停止它们、如何分配计算。异步、Hyperband、
  ASHA，……
- **调优器** — 运行循环：询问搜索器，询问调度器，
  求值，记录。

每个现代 HPO 库都使用同样的形状（Optuna、
SyneTune、Vizier、Ray Tune）。

@hyperopt-api-hyperparameter-optimization-api
:::

::: {.slide title="搜索器基类与一个具体的 RandomSearcher（Searcher base class and a concrete RandomSearcher）"}
@hyperopt-api-searcher-1

. . .

@hyperopt-api-searcher-2
:::

::: {.slide title="调度器基类（Scheduler base class）"}
@hyperopt-api-scheduler-1

. . .

具体的顺序 / FIFO 调度器：

@hyperopt-api-scheduler-2
:::

::: {.slide title="调优器（Tuner）"}
把搜索器 + 调度器 + 目标组合成一个
循环：

@hyperopt-api-tuner
:::

::: {.slide title="簿记（Bookkeeping）"}
跟踪墙钟时间与迄今见过的最佳目标，以便我们稍后
绘制任意时刻性能：

@hyperopt-api-bookkeeping-the-performance-of-hpo-algorithms
:::

::: {.slide title="调一个 CNN（Tuning a CNN）"}
在真实模型上运行该抽象——Fashion-MNIST 上的一个小 CNN。搜索学习率与批量大小：

@hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-1

. . .

@hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-2
:::

::: {.slide title="运行：五次随机搜索试验（Run: five random-search trials）"}
把随机搜索器插入基本调度器，并让调优器
运行 LeNet 目标的五次试验：

@-hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-3

下一张幻灯片展示该运行打印的内容：每次试验采样的
配置、其验证误差及其运行时间。
:::

::: {.slide title="运行（续）：试验日志（Run (cont.): the trial log）"}
::: {.cols .vc}
::: {.col}
@!hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-3
:::

::: {.col .narrow}
- 图显示**最后一次**试验的训练曲线。
- 日志列出每次试验采样的配置、其验证误差及其运行时间。
:::
:::
:::

::: {.slide title="结果：当前最优曲线（Results: the incumbent curve）"}
当前最优曲线报告随着调优器花费更多墙钟时间，迄今找到的最佳验证误差。向下的台阶意味着一个新
配置击败了先前的最佳者；平坦区域意味着搜索
仍在求值，但尚未改进当前最优配置。

@hyperopt-api-example-optimizing-the-hyperparameters-of-a-convolutional-neural-network-4
:::

::: {.slide title="回顾（Recap）"}
- HPO 库骨架：搜索器 + 调度器 + 调优器。
- 接下来的幻灯片接入：
  - **异步随机搜索** — 并行工作进程无需
    等待。
  - **逐次减半 / ASHA** — 根据部分训练曲线
    早停糟糕试验。
- 在**任意时刻性能**图上比较算法：
  迄今最佳对墙钟时间，而不仅仅是最终准确率。
:::
