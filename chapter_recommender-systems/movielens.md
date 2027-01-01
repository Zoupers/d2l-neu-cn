# MovieLens 数据集（The MovieLens Dataset）

有若干数据集可用于推荐研究。其中，[MovieLens](https://movielens.org/) 数据集大概是较流行的之一。MovieLens 是一个非商业的基于网络的电影推荐系统（recommender system）。它创建于 1997 年，由明尼苏达大学的研究实验室 GroupLens 运营，以便为研究目的收集电影评分数据。MovieLens 数据对包括个性化推荐与社会心理学在内的若干研究至关重要。


## 获取数据（Getting the Data）


MovieLens 100K 包含 $100{,}000$ 条一到五分的评分，由 943 位用户对 1,682 部电影给出 :cite:`Herlocker.Konstan.Borchers.ea.1999`。每位被纳入的用户至少给 20 部电影打过分，因此该数据集无法评估真正的新用户。档案还包含时间戳以及有限的人口统计与类型字段；本章使用 `u.data` 中的评分与时间戳。[GroupLens 文档](http://files.grouplens.org/datasets/movielens/ml-100k-README.txt)描述其余文件。

要开始，让我们导入运行本节实验所需的包。

```{.python .input #movielens-getting-the-data-1  n=1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #movielens-getting-the-data-1  n=1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #movielens-getting-the-data-3}
#@tab mxnet, pytorch
import os
import pandas as pd
import random
```

然后，我们下载 MovieLens 100k 数据集（dataset），并把交互加载为 `DataFrame`。

```{.python .input #movielens-getting-the-data-2  n=2}
#@tab mxnet
#@save
d2l.DATA_HUB['ml-100k'] = (
    'https://files.grouplens.org/datasets/movielens/ml-100k.zip',
    'cd4dcac4241c8a4ad7badc7ca635da8a69dddb83')

#@save
def read_data_ml100k():
    data_dir = d2l.download_extract('ml-100k')
    names = ['user_id', 'item_id', 'rating', 'timestamp']
    data = pd.read_csv(os.path.join(data_dir, 'u.data'), sep='\t',
                       names=names, engine='python')
    num_users = data.user_id.unique().shape[0]
    num_items = data.item_id.unique().shape[0]
    return data, num_users, num_items
```

```{.python .input #movielens-getting-the-data-2  n=2}
#@tab pytorch
#@save
d2l.DATA_HUB['ml-100k'] = (
    'https://files.grouplens.org/datasets/movielens/ml-100k.zip',
    'cd4dcac4241c8a4ad7badc7ca635da8a69dddb83')

#@save
def read_data_ml100k():
    data_dir = d2l.download_extract('ml-100k')
    names = ['user_id', 'item_id', 'rating', 'timestamp']
    data = pd.read_csv(os.path.join(data_dir, 'u.data'), sep='\t',
                       names=names, engine='python')
    num_users = data.user_id.unique().shape[0]
    num_items = data.item_id.unique().shape[0]
    return data, num_users, num_items
```

## 数据集的统计（Statistics of the Dataset）

检查几条记录，可以在下游索引把标识符变成数组位置之前，同时核对分隔符与列顺序。

```{.python .input #movielens-statistics-of-the-dataset-1  n=3}
#@tab mxnet
data, num_users, num_items = read_data_ml100k()
sparsity = 1 - len(data) / (num_users * num_items)
print(f'number of users: {num_users}, number of items: {num_items}')
print(f'matrix sparsity: {sparsity:f}')
print(data.head(5))
```

```{.python .input #movielens-statistics-of-the-dataset-1  n=3}
#@tab pytorch
data, num_users, num_items = read_data_ml100k()
sparsity = 1 - len(data) / (num_users * num_items)
print(f'number of users: {num_users}, number of items: {num_items}')
print(f'matrix sparsity: {sparsity:f}')
print(data.head(5))
```

每条记录包含用户标识符、物品（item）标识符、评分与时间戳。把已观测评分放入 $m\times n$ 的用户–物品矩阵后，大多数条目缺失：已观测比例为 $100{,}000/(943\cdot1{,}682)$，或大约 $6.3\%$。缺失不是数值零，也不意味着不喜欢。因此，每当矩阵被稠密表示时，都需要单独的观测掩码。

然后我们绘制不同评分计数的分布。正如预期，它看起来像正态分布（normal distribution），大多数评分集中在 3–4。

```{.python .input #movielens-statistics-of-the-dataset-2  n=4}
#@tab mxnet
d2l.plt.hist(data['rating'], bins=5, ec='black')
d2l.plt.xlabel('Rating')
d2l.plt.ylabel('Count')
d2l.plt.title('Distribution of Ratings in MovieLens 100K')
d2l.plt.show()
```

```{.python .input #movielens-statistics-of-the-dataset-2  n=4}
#@tab pytorch
d2l.plt.hist(data['rating'], bins=5, ec='black')
d2l.plt.xlabel('Rating')
d2l.plt.ylabel('Count')
d2l.plt.title('Distribution of Ratings in MovieLens 100K')
d2l.plt.show()
```

## 划分数据集（Splitting the dataset）

划分定义了预测问题。在 `random` 模式下，每次交互被
独立分配到训练或测试数据，默认 90% 用于训练。
因此，相同的用户与物品可以同时出现在两个集合中，并且更晚的
交互可能被用来预测更早的交互。这是一种暖启动（warm-start）
插值协议；它不应被解释为前瞻性的
推荐测试。

在 `seq-aware` 模式下，每位用户最近的一次交互被扣留，并且
更早的交互按时间排序用于训练。这一协议询问
历史是否预测更晚的事件，尽管它仍然排除冷启动（cold-start）
用户与物品。生产评估还应当保留一个验证集
用于模型选择，并把测试集留给最终报告。下面的紧凑
实验使用单次扣留，以使实现简短。因此它们
演示指标的机制，但并不在超参数（hyperparameter）选择之后提供干净的
估计。

```{.python .input #movielens-splitting-the-dataset  n=5}
#@tab mxnet
#@save
def split_data_ml100k(data, num_users, num_items,
                      split_mode='random', test_ratio=0.1):
    """Split the dataset in random mode or seq-aware mode."""
    if split_mode == 'seq-aware':
        train_items, test_items, train_list = {}, {}, []
        for line in data.itertuples():
            u, i, rating, time = line[1], line[2], line[3], line[4]
            train_items.setdefault(u, []).append((u, i, rating, time))
            if u not in test_items or test_items[u][-1] < time:
                test_items[u] = (i, rating, time)
        for u in range(1, num_users + 1):
            train_list.extend(sorted(train_items[u], key=lambda k: k[3]))
        test_data = [(key, *value) for key, value in test_items.items()]
        # O(N) set-membership filter instead of O(N^2) list-membership.
        test_set = set(test_data)
        train_data = [item for item in train_list if item not in test_set]
        train_data = pd.DataFrame(train_data)
        test_data = pd.DataFrame(test_data)
    else:
        # Seed for deterministic splits across frameworks. Use Python's
        # `random` module rather than `np.random.default_rng` because
        # mxnet.numpy.random doesn't expose the modern numpy RNG API.
        rng = random.Random(0)
        mask = [rng.random() < 1 - test_ratio for _ in range(len(data))]
        neg_mask = [not x for x in mask]
        train_data, test_data = data[mask], data[neg_mask]
    return train_data, test_data
```

```{.python .input #movielens-splitting-the-dataset  n=5}
#@tab pytorch
#@save
def split_data_ml100k(data, num_users, num_items,
                      split_mode='random', test_ratio=0.1):
    """Split the dataset in random mode or seq-aware mode."""
    if split_mode == 'seq-aware':
        train_items, test_items, train_list = {}, {}, []
        for line in data.itertuples():
            u, i, rating, time = line[1], line[2], line[3], line[4]
            train_items.setdefault(u, []).append((u, i, rating, time))
            if u not in test_items or test_items[u][-1] < time:
                test_items[u] = (i, rating, time)
        for u in range(1, num_users + 1):
            train_list.extend(sorted(train_items[u], key=lambda k: k[3]))
        test_data = [(key, *value) for key, value in test_items.items()]
        # O(N) set-membership filter instead of O(N^2) list-membership.
        test_set = set(test_data)
        train_data = [item for item in train_list if item not in test_set]
        train_data = pd.DataFrame(train_data)
        test_data = pd.DataFrame(test_data)
    else:
        # Seed for deterministic splits across frameworks; uses Python's
        # `random` for cross-framework portability (some frameworks' numpy
        # shim lacks `np.random.default_rng`).
        rng = random.Random(0)
        mask = [rng.random() < 1 - test_ratio for _ in range(len(data))]
        neg_mask = [not x for x in mask]
        train_data, test_data = data[mask], data[neg_mask]
    return train_data, test_data
```

返回的第二个划分被命名为 `test_data`，以便与本章
代码兼容。如果它的指标指导架构或超参数选择，它
就在充当验证数据，并且最终估计仍然需要
一个单独的、未被触碰的测试划分。

## 加载数据（Loading the data）

划分之后，`load_data_ml100k` 把从一开始的标识符映射到从零开始的数组下标，并返回对齐的用户、物品与评分列表。对显式反馈（explicit feedback），它还构造一个稠密评分矩阵；对隐式反馈（implicit feedback），它记录每位用户已观测的物品集合。这些表示保留上面选择的划分，并且在评估之前不得重新组合。

```{.python .input #movielens-loading-the-data-1  n=6}
#@tab mxnet
#@save
def load_data_ml100k(data, num_users, num_items, feedback='explicit'):
    users, items, scores = [], [], []
    inter = mnp.zeros((num_items, num_users)) if feedback == 'explicit' else {}
    for line in data.itertuples():
        user_index, item_index = int(line[1] - 1), int(line[2] - 1)
        score = int(line[3]) if feedback == 'explicit' else 1
        users.append(user_index)
        items.append(item_index)
        scores.append(score)
        if feedback == 'implicit':
            inter.setdefault(user_index, []).append(item_index)
        else:
            inter[item_index, user_index] = score
    return users, items, scores, inter
```

```{.python .input #movielens-loading-the-data-1  n=6}
#@tab pytorch
#@save
def load_data_ml100k(data, num_users, num_items, feedback='explicit'):
    users, items, scores = [], [], []
    inter = np.zeros((num_items, num_users)) if feedback == 'explicit' else {}
    for line in data.itertuples():
        user_index, item_index = int(line[1] - 1), int(line[2] - 1)
        score = int(line[3]) if feedback == 'explicit' else 1
        users.append(user_index)
        items.append(item_index)
        scores.append(score)
        if feedback == 'implicit':
            inter.setdefault(user_index, []).append(item_index)
        else:
            inter[item_index, user_index] = score
    return users, items, scores, inter
```

之后，我们把上述步骤组合起来，它将在下一节使用。结果用 `Dataset` 与 `DataLoader` 包装。我们保留不完整的最后一批，以免每一轮有训练样本被静默丢弃，并且顺序被打乱。

:begin_tab:`mxnet`
训练 `DataLoader` 以 `last_batch='keep'` 创建。
:end_tab:

:begin_tab:`pytorch`
训练 `DataLoader` 以 `drop_last=False` 创建。
:end_tab:

```{.python .input #movielens-loading-the-data-2  n=7}
#@tab mxnet
#@save
def split_and_load_ml100k(split_mode='seq-aware', feedback='explicit',
                          test_ratio=0.1, batch_size=256):
    data, num_users, num_items = read_data_ml100k()
    train_data, test_data = split_data_ml100k(
        data, num_users, num_items, split_mode, test_ratio)
    train_u, train_i, train_r, _ = load_data_ml100k(
        train_data, num_users, num_items, feedback)
    test_u, test_i, test_r, _ = load_data_ml100k(
        test_data, num_users, num_items, feedback)
    train_set = gluon.data.ArrayDataset(
        mnp.array(train_u), mnp.array(train_i), mnp.array(train_r))
    test_set = gluon.data.ArrayDataset(
        mnp.array(test_u), mnp.array(test_i), mnp.array(test_r))
    train_iter = gluon.data.DataLoader(
        train_set, shuffle=True, last_batch='keep',
        batch_size=batch_size)
    test_iter = gluon.data.DataLoader(
        test_set, batch_size=batch_size)
    return num_users, num_items, train_iter, test_iter
```

```{.python .input #movielens-loading-the-data-2  n=7}
#@tab pytorch
#@save
def split_and_load_ml100k(split_mode='seq-aware', feedback='explicit',
                          test_ratio=0.1, batch_size=256):
    data, num_users, num_items = read_data_ml100k()
    train_data, test_data = split_data_ml100k(
        data, num_users, num_items, split_mode, test_ratio)
    train_u, train_i, train_r, _ = load_data_ml100k(
        train_data, num_users, num_items, feedback)
    test_u, test_i, test_r, _ = load_data_ml100k(
        test_data, num_users, num_items, feedback)
    train_set = torch.utils.data.TensorDataset(
        torch.tensor(train_u), torch.tensor(train_i),
        torch.tensor(train_r).float())
    test_set = torch.utils.data.TensorDataset(
        torch.tensor(test_u), torch.tensor(test_i),
        torch.tensor(test_r).float())
    train_iter = torch.utils.data.DataLoader(
        train_set, shuffle=True, drop_last=False,
        batch_size=batch_size)
    test_iter = torch.utils.data.DataLoader(
        test_set, batch_size=batch_size)
    return num_users, num_items, train_iter, test_iter
```

## 小结

* MovieLens 数据集被广泛用于推荐研究。它们公开可用并且可以免费使用。
* 我们定义函数以下载并预处理 MovieLens 100k 数据集，供后面各节进一步使用。


## 练习

1. `load_data_ml100k` 把显式评分存储在一个稠密数组中，每个物品–用户对
   一个条目。对 MovieLens 100K，以及一个有 160,000 位用户、60,000 个物品与 25
   百万条评分、大致相当于 MovieLens 25M 规模的数据集，用 32 位浮点数计算其以兆字节计的大小。把每一个与
   只把已观测评分存储为 32 位数的（用户，物品，评分）三元组比较。在已观测条目的什么比例下，两种表示
   需要相同的内存？
1. 计算每位用户以及每个物品的评分数目。报告每一个的
   最小值、中位数与最大值，以及全部评分中流向
   评分最多的 10% 物品的比例。两种分布中哪一种更
   偏斜，并且这对一个仅从评分学习每个物品一个参数
   向量的模型意味着什么？
1. 用 `split_data_ml100k` 在 `random` 模式下以默认的
   `test_ratio=0.1` 划分数据。统计其物品在训练划分中没有评分的测试评分，
   以及这类物品的数目。对
   `seq-aware` 模式重复该计数，并解释为什么两种协议扣留不同类型的物品。
1. 对 `random` 划分的每一条测试评分，检查同一用户是否有
   一条时间戳更晚的训练评分。报告这一条件成立的测试
   评分比例，并验证该比例在
   `seq-aware` 模式下为零。在 `random` 模式下，模型能学到关于用户的什么，
   而这是它在测试评分时刻作出预测时所不可能知道的？
1. 在训练任何模型之前，在两种划分模式下计算三个预测器的测试 RMSE：训练评分的全局均值 $\mu$；每个物品的训练均值，
   对没有训练评分的物品用 $\mu$；以及
   加性基线 $\mu + b_u + b_i$，其中 $b_i$ 是该物品
   训练残差 $r_{ui}-\mu$ 的均值，$b_u$ 是该用户残差
   $r_{ui}-\mu-b_i$ 的均值。哪一种协议更难，难多少？这些值
   是一个学到的评分模型必须超越的参照。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/399)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/399)
:end_tab:

<!-- slides -->

::: {.slide title="MovieLens 数据集（MovieLens Dataset）"}
**MovieLens** —— 推荐系统的经典
基准。100k 版本：943 位用户、1682 部电影、10 万条
1–5 分的显式评分。稀疏：用户×物品矩阵中只有约 6%
被填满。

本套幻灯片加载 MovieLens-100k 并设置：

- **随机划分** —— 用于评分预测（矩阵
  分解风格）。
- **序列划分** —— 用于序列推荐
  （本章稍后）。

输出：`(user, item, rating)` 三元组的小批量。随后的
幻灯片在此之上构建矩阵分解、AutoRec 与
神经协同过滤。
:::

::: {.slide title="MovieLens 提供评分、标识符与时间（MovieLens supplies ratings, identifiers, and time）"}
@movielens-getting-the-data-1

. . .

@movielens-getting-the-data-2
:::

::: {.slide title="大多数用户–物品条目未被观测（Most user--item entries are unobserved）"}
稀疏度计算、评分分布直方图 ——
推荐数据集最有信息量的两项诊断：

@movielens-statistics-of-the-dataset-1
:::

::: {.slide title="大多数用户–物品条目未被观测（续）（Most user--item entries are unobserved (cont.)）"}
已观测条目的评分分布：

::: {.cols .vc}
::: {.col}
@-movielens-statistics-of-the-dataset-2
:::

::: {.col .fig .big}
@!movielens-statistics-of-the-dataset-2
:::
:::
:::

::: {.slide title="随机划分与按时间划分估计不同任务（Random and chronological splits estimate different tasks）"}
::: {.cols}
::: {.col .narrow}
两种划分以支持不同的评估协议：

- *随机* —— 均匀划分行。用于评分预测。
- *序列感知* —— 扣留每位用户的*最后一次*交互。
  更接近“预测他们接下来会给什么打分”。
:::

::: {.col}
@movielens-splitting-the-dataset
:::
:::
:::

::: {.slide title="显式与隐式任务需要不同的样本（Explicit and implicit tasks require different examples）"}
`load_data_ml100k` 把评分行变成显式分数或隐式交互：

@movielens-loading-the-data-1
:::

::: {.slide title="显式与隐式任务（续）（Explicit and implicit tasks (cont.)）"}
`split_and_load_ml100k` 划分数据，并把两部分都包装进加载器：

@movielens-loading-the-data-2
:::

::: {.slide title="评估协议是问题的一部分（The evaluation protocol is part of the problem）"}
- MovieLens-100k：小而理解充分的评分数据集
  —— 适合教学，对先进水平主张来说太小。
- 稀疏性（约 94% 缺失）是本章每一种方法的
  核心挑战。
- 输出格式：`(user, item, rating)` 小批量 +
  框架原生加载器。
:::
