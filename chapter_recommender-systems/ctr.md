# 特征丰富的推荐系统（Feature-Rich Recommender Systems）

在点击率（click-through rate, CTR）预测中，一个样本是一次曝光（impression）：一个物品（item）在特定上下文中被展示给一位用户。其输入 $\mathbf{x}$ 包含用户、物品与上下文特征，并且其标签 $y\in\{0,1\}$ 记录该曝光是否产生了点击。模型输出 logit $s(\mathbf{x})$ 或概率 $\hat p(\mathbf{x})=\sigma(s(\mathbf{x}))$，并且通常用二元对数损失（binary log loss）训练。与仅交互的协同过滤不同，这一表述可以使用物品属性、设备类型、时间以及其他特征，它们在用户–物品历史稀疏时可能支持预测 :cite:`McMahan.Holt.Sculley.ea.2013`。


对一组曝光，经验点击率是

$$ \textrm{CTR} = \frac{\#\textrm{Clicks}} {\#\textrm{Impressions}} \times 100 \% .$$

这一聚合比率本身并不是模型质量的度量：它也随总体、候选选择策略与展示位置变化。预测任务是估计每次曝光的条件概率。因此评估应当使用诸如扣留对数损失这样的恰当评分规则，并且任何训练/测试划分都应当尊重模型预期面对的时间或策略偏移。

```{.python .input #ctr-feature-rich-recommender-systems}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #ctr-feature-rich-recommender-systems}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #ctr-feature-rich-recommender-systems-1}
#@tab mxnet, pytorch
import os
from collections import defaultdict
```

## 在线广告数据集（An Online Advertising Dataset）

匿名广告数据集包含一个二元点击标签，随后是 34 个类别字段。未披露的字段可能编码诸如广告、站点、应用、设备、时间桶或用户组这样的量；由于它们的语义被隐藏，实验可以测试特征交互模型，但不能支持对单个系数的实质性解释。每个类别值被映射到其字段内的整数下标，并额外保留一个下标用于稀有或未见过的值。

下面的代码从我们的服务器下载数据集（dataset），并把它保存到本地数据文件夹。

```{.python .input #ctr-an-online-advertising-dataset  n=15}
#@tab mxnet
#@save
d2l.DATA_HUB['ctr'] = (d2l.DATA_URL + 'ctr.zip',
                       'e18327c48c8e8e5c23da714dd614e390d369843f')

data_dir = d2l.download_extract('ctr')
```

```{.python .input #ctr-an-online-advertising-dataset  n=15}
#@tab pytorch
#@save
d2l.DATA_HUB['ctr'] = (d2l.DATA_URL + 'ctr.zip',
                       'e18327c48c8e8e5c23da714dd614e390d369843f')

data_dir = d2l.download_extract('ctr')
```

有一个训练集与一个测试集，分别由 15000 与 3000 个样本/行组成。

## 数据集包装器（Dataset Wrapper）

为便于数据加载，我们实现一个 `CTRDataset`，它从 CSV 文件加载广告数据集，并且可以被标准数据加载器使用。

```{.python .input #ctr-dataset-wrapper-1  n=13}
#@tab mxnet
#@save
class CTRDataset(gluon.data.Dataset):
    def __init__(self, data_path, feat_mapper=None, defaults=None,
                 min_threshold=4, num_feat=34):
        self.NUM_FEATS, self.count, self.data = num_feat, 0, {}
        feat_cnts = defaultdict(lambda: defaultdict(int))
        self.feat_mapper, self.defaults = feat_mapper, defaults
        self.field_dims = mnp.zeros(self.NUM_FEATS, dtype=mnp.int64)
        with open(data_path) as f:
            for line in f:
                instance = {}
                values = line.rstrip('\n').split('\t')
                if len(values) != self.NUM_FEATS + 1:
                    continue
                instance['y'] = [float(values[0])]
                for i in range(1, self.NUM_FEATS + 1):
                    feat_cnts[i][values[i]] += 1
                    instance.setdefault('x', []).append(values[i])
                self.data[self.count] = instance
                self.count = self.count + 1
        if self.feat_mapper is None and self.defaults is None:
            feat_mapper = {i: {feat for feat, c in cnt.items() if c >=
                               min_threshold} for i, cnt in feat_cnts.items()}
            self.feat_mapper = {i: {feat_v: idx for idx, feat_v in enumerate(sorted(feat_values))}
                                for i, feat_values in feat_mapper.items()}
            self.defaults = {i: len(feat_values) for i, feat_values in feat_mapper.items()}
        for i, fm in self.feat_mapper.items():
            self.field_dims[i - 1] = len(fm) + 1
        self.offsets = mnp.array((0, *mnp.cumsum(self.field_dims).asnumpy()
                                 [:-1]))
        
    def __len__(self):
        return self.count
    
    def __getitem__(self, idx):
        feat = mnp.array([self.feat_mapper[i + 1].get(v, self.defaults[i + 1])
                         for i, v in enumerate(self.data[idx]['x'])])
        # Wrap label in mnp.array so DataLoader batching yields an ndarray
        # (not a list-of-lists), matching the pytorch tab's torch.tensor(...).
        return feat + self.offsets, mnp.array(self.data[idx]['y'])
```

```{.python .input #ctr-dataset-wrapper-1  n=13}
#@tab pytorch
#@save
class CTRDataset(torch.utils.data.Dataset):
    def __init__(self, data_path, feat_mapper=None, defaults=None,
                 min_threshold=4, num_feat=34):
        self.NUM_FEATS, self.count, self.data = num_feat, 0, {}
        feat_cnts = defaultdict(lambda: defaultdict(int))
        self.feat_mapper, self.defaults = feat_mapper, defaults
        self.field_dims = torch.zeros(self.NUM_FEATS, dtype=torch.long)
        with open(data_path) as f:
            for line in f:
                instance = {}
                values = line.rstrip('\n').split('\t')
                if len(values) != self.NUM_FEATS + 1:
                    continue
                instance['y'] = [float(values[0])]
                for i in range(1, self.NUM_FEATS + 1):
                    feat_cnts[i][values[i]] += 1
                    instance.setdefault('x', []).append(values[i])
                self.data[self.count] = instance
                self.count = self.count + 1
        if self.feat_mapper is None and self.defaults is None:
            feat_mapper = {i: {feat for feat, c in cnt.items() if c >=
                               min_threshold} for i, cnt in feat_cnts.items()}
            self.feat_mapper = {i: {feat_v: idx for idx, feat_v in enumerate(sorted(feat_values))}
                                for i, feat_values in feat_mapper.items()}
            self.defaults = {i: len(feat_values) for i, feat_values in feat_mapper.items()}
        for i, fm in self.feat_mapper.items():
            self.field_dims[i - 1] = len(fm) + 1
        self.offsets = torch.tensor(
            (0, *torch.cumsum(self.field_dims, dim=0).numpy()[:-1]))

    def __len__(self):
        return self.count

    def __getitem__(self, idx):
        feat = torch.tensor([self.feat_mapper[i + 1].get(v, self.defaults[i + 1])
                             for i, v in enumerate(self.data[idx]['x'])])
        return feat + self.offsets, torch.tensor(self.data[idx]['y'])
```

下面的例子加载训练数据并打印第一条记录。

```{.python .input #ctr-dataset-wrapper-2  n=16}
#@tab mxnet
train_data = CTRDataset(os.path.join(data_dir, 'train.csv'))
train_data[0]
```

```{.python .input #ctr-dataset-wrapper-2  n=16}
#@tab pytorch
train_data = CTRDataset(os.path.join(data_dir, 'train.csv'))
train_data[0]
```

编码后的样本对每个类别字段包含一个整数下标以及一个二元标签；它并不物化对应的高维独热（one-hot）向量。包装器可以适配到其他基于字段的数据集，但带连续变量的数据集需要单独的数值预处理路径，而不是类别词表查找。

## 小结
* CTR 预测是以已观测曝光及其用户、物品与上下文特征为条件的二元概率预测。
* 按字段的类别下标允许稀疏输入共享紧凑的嵌入（embedding）表；聚合 CTR 不应与模型评估度量混淆。

## 练习

1. 计算训练集与测试集的点击率。报告对每一次曝光都输出
   训练点击率的预测器在测试集上的
   准确率与对数损失。这些是在该数据上训练的
   CTR 模型必须超越的值。
1. 广告日志中的点击率通常是百分之几。假定该
   数据集来自点击率为 2% 的日志，通过保留每一次点击以及
   比例 $r$ 的非点击。从上一题的点击率求出 $r$。证明在子采样数据上校准的模型
   预测 $q=p/(p+r(1-p))$，其中 $p$ 是原始日志下的点击概率，并且恢复 $p$ 相当于把 $\ln r$ 加到
   模型的 logit 上。
1. 用等于 1、4（默认）与 16 的 `min_threshold` 构建词表。对每一个，报告嵌入行数 `sum(field_dims)`
   以及回退到其字段
   默认下标的测试特征值比例。阈值对哪些字段影响最大？
1. 模型可以不使用词表，而把每个（字段，值）对哈希到共享表的 $B$ 行之一。证明把 $n$ 个不同的对
   均匀哈希，在期望上占用 $B\big(1-(1-1/B)^n\big)$ 行，因此
   大约 $n-B(1-e^{-n/B})$ 个对落入另一个对已经
   占用的行。统计训练集的 $n$，并对 $B=2^{14}$ 与 $B=2^{18}$ 求值。对训练之后首次出现的特征值，
   哈希改变了什么？
1. 用连续字段的显式路径扩展 `CTRDataset`。你将如何
   拟合归一化或分箱边界，而不从
   测试集泄漏信息？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/405)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/405)
:end_tab:

<!-- slides -->

::: {.slide title="CTR 预测（CTR Prediction）"}
纯（用户，物品）协同过滤在冷
启动时失效 —— 新用户与新物品没有历史。真实
推荐器整合**侧特征**：物品属性、
用户画像、时间、设备、查询上下文，……

本套幻灯片设置**在线广告 CTR
预测**问题：从类别特征的
稀疏向量预测点击概率。最纯粹形式的特征丰富
推荐。接下来的两套幻灯片
（FM 与 DeepFM）在这一加载器上训练模型。

@ctr-feature-rich-recommender-systems
:::

::: {.slide title="每次曝光带有二元点击标签（Each impression carries a binary click label）"}
制表符分隔；每一行有许多独热类别
字段加上一个二元点击标签。稀疏性极端 ——
想想“每个字段 10000 中的 1 个”：

@ctr-an-online-advertising-dataset
:::

::: {.slide title="按字段词表避免稠密独热向量（Per-field vocabularies avoid dense one-hot vectors）"}
构建按字段词表，把每一行编码为稀疏
特征下标向量，产生（特征，标签）对：

@ctr-dataset-wrapper-1
:::

::: {.slide title="按字段词表（续）（Per-field vocabularies (cont.)）"}
一个训练样本：特征下标向量及其点击标签：

@ctr-dataset-wrapper-2
:::

::: {.slide title="CTR 以已观测曝光为条件（CTR conditions on an observed impression）"}
- CTR 预测 = 稀疏
  类别特征上的二分类。
- 侧特征处理冷启动；纯协同
  过滤做不到。
- 本套幻灯片的输出：FM / DeepFM 幻灯片所消费的
  已索引类别小批量。
- 真实世界系统用连续
  特征、多任务头，以及数十亿条目量级的
  嵌入表扩展这一点。
:::
