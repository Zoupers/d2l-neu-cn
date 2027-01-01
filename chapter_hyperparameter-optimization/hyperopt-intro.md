```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('pytorch', 'tensorflow', 'jax')
```

# 什么是超参数优化？（What Is Hyperparameter Optimization?）
:label:`sec_what_is_hpo`

正如我们在前面各章所见，深度神经网络（deep neural network）带有
大量在训练（training）期间学习的参数（parameter）或权重（weight）。在
这些之上，每个神经网络还有需要由用户配置的额外*超参数*（hyperparameter）。例如，为确保随机梯度下降（stochastic gradient descent）
收敛到训练损失（loss）的局部最优
（见 :numref:`chap_optimization`），我们必须调整学习率（learning rate）与批量大小（batch size）。为避免在训练数据集（dataset）上过拟合（overfitting），
我们可能必须设置正则化参数，例如权重衰减（weight decay）
（见 :numref:`sec_weight_decay`）或暂退法（dropout）（见 :numref:`sec_dropout`）。我们可以通过设置
层（layer）数以及每层的单元或滤波器数目（即有效
权重数目），来定义模型（model）的容量与归纳偏置（inductive bias）。

不幸的是，我们不能简单地通过最小化
训练损失来调整这些超参数，因为这会导致在训练数据上过拟合。例如，把暂退法或权重衰减
等正则化参数设为零，会得到很小的训练损失，但可能损害泛化（generalization）
性能。

![机器学习中的典型工作流，包括用不同超参数多次训练模型。](../img/ml_workflow.svg)
:label:`ml_workflow`

若没有另一种形式的自动化，超参数必须以试错方式手工设定，
这构成机器学习工作流中耗时且困难的
一部分。例如，考虑在 CIFAR-10 上训练
一个 ResNet（见 :numref:`sec_resnet`），这在一台 Amazon Elastic Cloud Compute (EC2) `g4dn.xlarge` 实例上需要超过 2 小时。即便只是
按顺序尝试十种超参数配置，也已经要花我们
大约一天。更糟的是，超参数通常不能直接
跨架构与数据集迁移
:cite:`feurer-arxiv22,wistuba-ml18,bardenet-icml13a`，并且需要对
每个新任务重新优化。此外，对大多数超参数，没有经验法则，
需要专家知识才能找到合理的值。

*超参数优化（hyperparameter optimization, HPO）*算法被设计来以有原则且自动化的方式处理这一问题 :cite:`feurer-automlbook18a`，
把它表述为一个全局优化问题。默认目标是
留出验证数据集（validation dataset）上的误差，但原则上也可以是任何其他业务
指标。它可以与次要目标结合或受其约束，例如
训练时间、推理（inference）时间或模型复杂度。

近来，超参数优化已被扩展到*神经架构
搜索（neural architecture search, NAS）* :cite:`elsken-arxiv18a,wistuba-arxiv19`，其目标是找到
全新的神经网络架构。与经典 HPO 相比，NAS 在计算上甚至
更昂贵，并且需要额外努力才能在实践中保持
可行。HPO 与 NAS 都可以看作
AutoML :cite:`hutter-book19a` 的子领域，后者旨在自动化整个机器学习流水线。

在本节中，我们将介绍 HPO，并展示如何自动找到
:numref:`sec_softmax_concise` 中引入的逻辑回归例子的最佳超参数。

## 优化问题（The Optimization Problem）
:label:`sec_definition_hpo`

我们将从一个简单的玩具问题开始：为
:numref:`sec_softmax_concise` 中的多类逻辑回归模型 `SoftmaxRegression` 搜索学习率，
以最小化 Fashion-MNIST 数据集上的验证误差。虽然批量大小或轮（epoch）数
等其他超参数也值得调，为简单起见我们只聚焦学习率。

```{.python .input #hyperopt-intro-the-optimization-problem}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #hyperopt-intro-the-optimization-problem}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #hyperopt-intro-the-optimization-problem}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #hyperopt-intro-the-optimization-problem-1}
%%tab pytorch, tensorflow, jax
from scipy import stats
```

在我们能运行 HPO 之前，首先需要定义两个成分：目标
函数（objective function）与配置空间（configuration space）。

### 目标函数（The Objective Function）

学习算法的性能可以看作一个函数
$f: \mathcal{X} \rightarrow \mathbb{R}$，它把超参数空间
$\mathbf{x} \in \mathcal{X}$ 映射到验证损失。对 $f(\mathbf{x})$ 的每一次求值，
我们都必须训练并验证我们的机器学习模型，这
在深度神经网络于
大数据集上训练时可能既耗时又耗算力。给定我们的准则 $f(\mathbf{x})$，我们的目标是找到
$\mathbf{x}_{\star} \in \mathrm{argmin}_{\mathbf{x} \in \mathcal{X}} f(\mathbf{x})$。

没有简单办法计算 $f$ 对 $\mathbf{x}$ 的梯度（gradient），
因为那需要把梯度传播过整个训练
过程。虽然有近期工作 :cite:`maclaurin-icml15,franceschi-icml17a`
用近似“超梯度”（hypergradient）驱动 HPO，现有方法都还
无法与当时最优方法竞争，我们在此不讨论它们。此外，求值 $f$ 的计算负担要求 HPO
算法用尽可能少的样本接近全局最优。

神经网络的训练是随机的（例如，权重被随机
初始化，小批量（minibatch）被随机采样），因此我们的观测将
带噪声：$y \sim f(\mathbf{x}) + \epsilon$，其中我们通常假定
$\epsilon \sim \mathcal{N}(0, \sigma^2)$ 的观测噪声服从高斯分布。

面对所有这些挑战，我们通常试图迅速识别一小撮
表现良好的超参数配置，而不是精确命中全局
最优。然而，由于大多数神经网络
模型的巨大计算需求，即便如此也可能需要数天或数周的计算。我们将在
:numref:`sec_mf_hpo` 中探讨如何通过
分布搜索，或使用目标函数更廉价可评估的近似，来加速优化过程。

我们从一种计算模型验证误差的方法开始。

```{.python .input #hyperopt-intro-the-objective-function-1  n=8}
%%tab pytorch, tensorflow, jax
class HPOTrainer(d2l.Trainer):  #@save
    def validation_error(self):
        return 1 - self.validate()['acc']
```

我们针对由 `learning_rate` 组成的超参数配置
`config` 优化验证误差。对每一次求值，我们把
模型训练 `max_epochs` 轮，然后计算并返回其验证误差：

```{.python .input #hyperopt-intro-the-objective-function-2  n=5}
%%tab pytorch
def hpo_objective_softmax_classification(config, max_epochs=8):
    learning_rate = config["learning_rate"]
    trainer = d2l.HPOTrainer(max_epochs=max_epochs)
    data = d2l.FashionMNIST(batch_size=256)
    model = d2l.SoftmaxRegression(num_outputs=10, lr=learning_rate)
    trainer.fit(model=model, data=data)
    return trainer.validation_error()
```

```{.python .input #hyperopt-intro-the-objective-function-2  n=5}
%%tab tensorflow
def hpo_objective_softmax_classification(config, max_epochs=8):
    learning_rate = config["learning_rate"]
    trainer = d2l.HPOTrainer(max_epochs=max_epochs)
    data = d2l.FashionMNIST(batch_size=16)
    model = d2l.SoftmaxRegression(num_outputs=10, lr=learning_rate)
    trainer.fit(model=model, data=data)
    return float(trainer.validation_error())
```

```{.python .input #hyperopt-intro-the-objective-function-2  n=5}
%%tab jax
def hpo_objective_softmax_classification(config, max_epochs=8):
    learning_rate = config["learning_rate"]
    trainer = d2l.HPOTrainer(max_epochs=max_epochs)
    data = d2l.FashionMNIST(batch_size=16)
    model = d2l.SoftmaxRegression(num_outputs=10, lr=learning_rate)
    trainer.fit(model=model, data=data)
    return float(trainer.validation_error())
```

### 配置空间（The Configuration Space）
:label:`sec_intro_config_spaces`

连同目标函数 $f(\mathbf{x})$，我们还需要定义
要优化的可行集 $\mathbf{x} \in \mathcal{X}$，称为
*配置空间*或*搜索空间*（search space）。对我们的逻辑回归例子，
我们将使用：

```{.python .input #hyperopt-intro-the-configuration-space  n=6}
config_space = {"learning_rate": stats.loguniform(1e-4, 1)}
```

这里我们使用 SciPy 的 `loguniform` 对象，它表示
在 $\log_{10}$ 空间中介于 -4 与 0 之间的均匀分布（因此取值
介于 $10^{-4}$ 与 $10^{0}=1$ 之间）。这个对象允许我们从该分布采样随机变量（random variable）。

每个超参数都有一个数据类型，例如 `learning_rate` 的 `float`，
以及一个闭有界范围（即下界与上界）。我们通常给
每个超参数指定一个先验分布（prior distribution）（例如均匀或对数均匀）以便
从中采样。一些正参数，例如 `learning_rate`，最好
在对数尺度上表示，因为最优值可以相差若干
数量级；而其他参数，例如动量（momentum），则带有线性尺度。

下面我们展示一个简单的配置空间例子，由多层感知机（multilayer perceptron）的典型
超参数组成，包括它们的类型与标准
范围。


: 多层感知机的示例配置空间。
:label:`tab_example_configspace`

| 名称                | 类型        |超参数范围           | 对数尺度 |
|:-----------:|:---------:|:---------------------:|:-------:|
| 学习率       | float       |      $[10^{-6},10^{-1}]$       |    是    |
| 批量大小          | integer     |           $[8,256]$            |    是    |
| 动量            | float       |           $[0,0.99]$           |    否     |
| 激活函数 | categorical | $\{\textrm{tanh}, \textrm{relu}\}$ |     -     |
| 单元数     | integer     |          $[32, 1024]$          |    是    |
| 层数    | integer     |            $[1, 6]$            |    否     |



一般而言，配置空间 $\mathcal{X}$ 的结构可以很复杂，
并且可以与 $\mathbb{R}^d$ 很不相同。在实践中，一些
超参数可能依赖于其他超参数的值。例如，假定我们试图
为多层感知机调层数，并为每一层
调单元数。第 $l\textrm{-th}$ 层的单元数
只有在网络至少有 $l+1$ 层时才相关。这些高级 HPO
问题超出本章范围。我们把感兴趣的读者指向
:cite:`hutter-lion11a,jenatton-icml17a,baptista-icml18a`。

配置空间对超参数优化扮演重要角色，
因为没有任何算法能找到配置
空间中未包含的东西。另一方面，如果范围太大，找到表现良好配置的计算预算
可能变得不可行。

## 随机搜索（Random Search）
:label:`sec_rs`

*随机搜索*（random search） :cite:`bergstra-jmlr12a` 是我们将考虑的第一个超参数优化算法。随机搜索的主要想法是从
配置空间独立采样，直到预定义的预算（例如最大
迭代次数）耗尽，并返回观测到的最佳
配置。所有求值都可以独立并行执行（见
:numref:`sec_rs_async`），但这里为简单起见我们使用顺序循环。

```{.python .input #hyperopt-intro-random-search-1  n=7}
errors, values = [], []
num_iterations = 5

for i in range(num_iterations):
    learning_rate = config_space["learning_rate"].rvs()
    print(f"Trial {i}: learning_rate = {learning_rate}")
    y = hpo_objective_softmax_classification({"learning_rate": learning_rate})
    print(f"    validation_error = {y}")
    values.append(learning_rate)
    errors.append(y)
```

最佳学习率于是就是验证误差最低的那个。

```{.python .input #hyperopt-intro-random-search-2  n=7}
best_idx = np.argmin(errors)
print(f"optimal learning rate = {values[best_idx]}")
```

由于其简单性与一般性，随机搜索是最常用的
HPO 算法之一。它不需要任何复杂实现，并且
只要我们能为每个超参数定义某种
概率分布（probability distribution），就可以应用到任何配置空间。

不幸的是，随机搜索也有一些缺点。第一，它
不会根据到目前为止收集的先前观测来调整采样分布。因此，它采样到表现差的
配置与采样到表现更好的配置同样可能。第二，所有配置都花费相同数量
的资源，即便有些可能表现出糟糕的
初始性能，并且不太可能超过先前见过的
配置。

在接下来的各节中，我们将考察更样本高效的超参数
优化算法，它们通过
用模型引导搜索来克服随机搜索的缺点。我们还将考察那些
自动停止表现差的配置的求值过程、
以加速优化过程的算法。

## 小结

在本节中，我们介绍了超参数优化（HPO），以及如何通过定义配置空间与
目标函数，把它表述为全局优化。我们还实现了第一个 HPO 算法——随机搜索，
并把它应用到一个简单的 softmax 分类问题上。

虽然随机搜索非常简单，它是比网格
搜索（grid search）更好的替代，后者只是求值一组固定的超参数。随机搜索
在一定程度上缓解了维数灾难 :cite:`bellman-science66`，并且
如果准则最强烈地
依赖于超参数的一个小子集，它可以比网格搜索高效得多 :cite:`bergstra-jmlr12a`。

## 练习

1. 在本章中，我们在不相交的训练集（training set）上训练之后，优化模型的验证误差。为简单起见，我们的代码使用 `Trainer.val_dataloader`，它映射到围绕 `FashionMNIST.val` 的加载器。
    1. （通过查看代码）说服自己，这意味着我们使用原始 FashionMNIST 训练集（60000 个样本）进行训练，并用原始*测试集*（test set）（10000 个样本）进行验证。
    2. 这种做法为何可能有问题？提示：重读 :numref:`sec_generalization_basics`，尤其是关于*模型选择*（model selection）的部分。
    3. 我们本应改为做什么？
2. 随机搜索从配置空间独立抽取 $n$ 个配置。令 $F$ 为单个随机配置的验证误差的累积分布函数（cumulative distribution function），并假定 $F$ 连续。
    1. 证明：以概率 $1-(1-q)^n$，$n$ 个配置中最好的那个误差低于 $F^{-1}(q)$，也就是说，按采样分布度量，它落在配置空间最好的比例 $q$ 之中。随机搜索需要多少次试验，才能以概率 0.95 找到落在最好 5% 中的配置？
    2. 令 $y_1, \ldots, y_n$ 为 $n$ 个验证误差。证明 $F(\min_i y_i)$ 的期望为 $1/(n+1)$。要使这一期望降到 0.01，需要多少次试验？
    3. 现在令求值带噪声，$y_i = f(\mathbf{x}_i) + \epsilon_i$，如 :numref:`sec_definition_hpo` 中那样，并假定全部 $n$ 个配置具有相同的值 $f(\mathbf{x}_i) = f_0$。证明对 $n \geq 2$ 有 $\mathbb{E}[\min_i y_i] < f_0$。这对随机搜索为其最佳配置报告的验证误差意味着什么？你将如何获得该配置误差的无偏估计？
3. 在九个学习率 `np.logspace(-4, 0, 9)` 上求值 `hpo_objective_softmax_classification`，并在对数轴上绘制验证误差对学习率（`d2l.plot` 接受参数 `xscale='log'`）。
    1. 在你网格的分辨率下，报告验证误差落在你观测到的最小误差的 0.01 之内的学习率范围。
    2. 计算从 `config_space["learning_rate"]` 抽取一次落入该范围的概率，以及在 $[10^{-4}, 1]$ 上均匀分布下的同一概率。对这两种分布中的每一种，随机搜索需要多少次试验，才能以概率 0.95 至少采样到一个落在该范围的学习率？
    3. 这两种分布中哪一种更适合这个问题？在看到图之前你会选择哪一种，为什么？
4. 我们在上面说过，用梯度下降做超参数优化非常难。考虑一个小问题，例如在 FashionMNIST 数据集（:numref:`sec_mlp-implementation`）上以批量大小 256 训练一个两层感知机。我们想调 SGD 的学习率，以最小化训练一轮之后的验证指标。
    1. 为什么我们不能为此使用验证*误差*？你会使用验证集上的什么指标？
    2. （粗略地）画出训练一轮之后验证指标的计算图（computational graph）。你可以假定初始权重与超参数（例如学习率）是该图的输入节点。提示：重读 :numref:`sec_backprop` 中关于计算图的内容。
    3. 粗略估计在该图上一次前向传播期间你需要存储的浮点值数目。提示：FashionMNIST 有 60000 个样本。假定所需内存由每层之后的激活主导，并在 :numref:`sec_mlp-implementation` 中查找层宽。
    4. 除了所需的巨大计算与存储量之外，基于梯度的超参数优化还会遇到哪些其他问题？提示：重读 :numref:`sec_numerical_stability` 中关于梯度消失与梯度爆炸的内容。
    5. *进阶*：阅读 :cite:`maclaurin-icml15`，了解一种优雅（但仍有些不实用）的基于梯度的 HPO 方法。
5. 网格搜索是另一种 HPO 基线（baseline），我们为每个超参数定义等间距网格，然后遍历（组合的）笛卡尔积以建议配置。
    1. 我们在上面说过，如果准则最强烈地依赖于超参数的一个小子集，随机搜索在相当数量的超参数上可以比网格搜索高效得多。为什么？提示：阅读 :citet:`bergstra-jmlr12a`。


:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/12090)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/12090)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/12090)
:end_tab:

<!-- slides -->

::: {.slide title="什么是 HPO？（What Is HPO?）"}
超参数是你在梯度
下降*之外*调的旋钮：学习率、批量大小、深度、暂退率。
通常有 5–20 个；验证损失非凸、
带噪声且昂贵——每种设置一次完整训练运行。

**超参数优化**（HPO）自动化
调参。最简单的变体：**随机搜索**——从先验采样
配置，求值，保留最好的。
:::

::: {.slide title="HPO 工作流（The HPO workflow）"}
![用不同超参数训练多个模型；挑选最好的。](../img/ml_workflow.svg){width=82%}

随机搜索胜过网格搜索与大多数手工调参。
更聪明的算法（贝叶斯优化、Hyperband）随后出现。
:::

::: {.slide title="形式化 HPO（Formalizing HPO）"}
找到 $\mathbf{x}^* = \arg\min_{\mathbf{x} \in \mathcal{X}} f(\mathbf{x})$
其中 $f$ 是用
超参数 $\mathbf{x}$ 训练之后的验证误差，而 $\mathcal{X}$ 是
**配置空间**——离散与连续范围的结构化乘积。

@hyperopt-intro-the-optimization-problem
:::

::: {.slide title="目标：训练 + 评估（Objective: train + evaluate）"}
我们正在优化的“函数”是“用
这个配置训练一个模型，返回验证误差”。把它包成一个
干净的可调用对象：

@hyperopt-intro-the-objective-function-1

. . .

@hyperopt-intro-the-objective-function-2
:::

::: {.slide title="配置空间（Configuration space）"}
一个结构化空间——学习率用对数均匀
（跨越数量级），层数用均匀整数，
激活用类别型：

@hyperopt-intro-the-configuration-space
:::

::: {.slide title="随机搜索（Random search）"}
迭代：抽取随机配置，求值，记录。保留迄今见过的最好者。极其简单，却出人意料地有效：

@-hyperopt-intro-random-search-1

. . .

循环之后，当前最优配置是验证误差最低的那次试验：

@hyperopt-intro-random-search-2
:::

::: {.slide title="随机搜索（续）：试验日志（Random search (cont.): the trial log）"}
::: {.cols .vc}
::: {.col}
@!hyperopt-intro-random-search-1
:::

::: {.col .narrow}
- 图显示**最后一次**试验的训练曲线。
- 日志列出每次试验的学习率与验证误差。
:::
:::
:::

::: {.slide title="回顾（Recap）"}
- HPO = 在结构化配置空间上优化一个带噪声、昂贵的黑盒函数。
- 在适度预算下，随机搜索 ≫ 网格搜索——Bergstra
  与 Bengio 2012 从经验上解决了这一点。
- 随机搜索也是每一个花哨
  HPO 算法都必须击败的自然基线。
- 接下来：API 抽象、异步并行
  搜索、多保真度（Hyperband、ASHA）。
:::
