# 因子分解机（Factorization Machines）

线性模型给每一个特征分配单独的权重，但不能根据另一个特征改变一个特征的贡献。显式地给每一个特征对分配参数，对稀疏、高维输入通常不可行。二阶因子分解机（factorization machine, FM） :cite:`Rendle.2010` 给每个特征一个 $k$ 维向量，并用向量内积作为成对系数。这一低秩参数化在特征对之间共享统计强度，并且允许与活跃特征数目成线性的计算。


## 二路因子分解机（2-Way Factorization Machines）

对输入 $\mathbf{x}\in\mathbb{R}^d$，二阶 FM 的分数是

$$
\hat{y}(\mathbf{x}) = w_0 + \sum_{i=1}^d w_i x_i + \sum_{i=1}^d\sum_{j=i+1}^d \langle\mathbf{v}_i, \mathbf{v}_j\rangle x_i x_j.
$$

这里 $w_0\in\mathbb{R}$ 是截距，$\mathbf{w}\in\mathbb{R}^d$ 包含线性系数，并且 $\mathbf{V}\in\mathbb{R}^{d\times k}$ 的行 $\mathbf{v}_i\in\mathbb{R}^k$ 决定成对系数。$x_ix_j$ 的系数并不自由：它必须等于 $\langle\mathbf{v}_i,\mathbf{v}_j\rangle$。对独热（one-hot）用户与物品特征，这一成对项把矩阵分解（matrix factorization）分数作为特例包含在内。更高阶的 FM 需要额外的参数化；它们并不只是通过增大 $k$ 从二阶方程得出。


## 高效的优化准则（An Efficient Optimization Criterion）

直接对所有特征对求和，对稠密输入花费 $O(kd^2)$。对潜坐标 $l$，展开 $(\sum_i v_{i,l}x_i)^2$：其交叉项把每一个无序对计两次，而 $\sum_i v_{i,l}^2x_i^2$ 包含对角项。减去对角项并除以二得到

$$
\begin{aligned}
&\sum_{i=1}^d \sum_{j=i+1}^d \langle\mathbf{v}_i, \mathbf{v}_j\rangle x_i x_j \\
 &= \frac{1}{2} \sum_{i=1}^d \sum_{j=1}^d\langle\mathbf{v}_i, \mathbf{v}_j\rangle x_i x_j - \frac{1}{2}\sum_{i=1}^d \langle\mathbf{v}_i, \mathbf{v}_i\rangle x_i x_i \\
 &= \frac{1}{2} \big (\sum_{i=1}^d \sum_{j=1}^d \sum_{l=1}^k\mathbf{v}_{i, l} \mathbf{v}_{j, l} x_i x_j - \sum_{i=1}^d \sum_{l=1}^k \mathbf{v}_{i, l} \mathbf{v}_{i, l} x_i x_i \big)\\
 &=  \frac{1}{2} \sum_{l=1}^k \big ((\sum_{i=1}^d \mathbf{v}_{i, l} x_i) (\sum_{j=1}^d \mathbf{v}_{j, l}x_j) - \sum_{i=1}^d \mathbf{v}_{i, l}^2 x_i^2 \big ) \\
 &= \frac{1}{2} \sum_{l=1}^k \big ((\sum_{i=1}^d \mathbf{v}_{i, l} x_i)^2 - \sum_{i=1}^d \mathbf{v}_{i, l}^2 x_i^2 \big )
 \end{aligned}
$$

两个内层求和可以在一次遍历中累加。因此对稠密向量代价是 $O(kd)$，并且当只访问非零条目时是 $O(k\,\mathrm{nnz}(\mathbf{x}))$。

为学习 FM 模型，我们可以对回归任务使用 MSE 损失，对分类任务使用交叉熵（cross-entropy）损失，并对排序任务使用 BPR 损失。诸如随机梯度下降与 Adam 这样的标准优化器可用于优化。

```{.python .input #fm-an-efficient-optimization-criterion  n=2}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #fm-an-efficient-optimization-criterion  n=2}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #fm-an-efficient-optimization-criterion-1}
#@tab mxnet, pytorch
import os
```

## 模型实现（Model Implementation）
实现分别计算线性项与和平方恒等式。它返回 logit；把 sigmoid 与二元交叉熵（binary cross-entropy）结合起来的损失，避免显式地对接近零或一的概率取对数。

:begin_tab:`mxnet`
在 MXNet 中这一损失是 `SigmoidBinaryCrossEntropyLoss`。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 中这一损失是 `BCEWithLogitsLoss`。
:end_tab:

```{.python .input #fm-model-implementation  n=2}
#@tab mxnet
class FM(nn.Block):
    def __init__(self, field_dims, num_factors):
        super(FM, self).__init__()
        num_inputs = int(sum(field_dims))
        self.embedding = nn.Embedding(num_inputs, num_factors)
        self.fc = nn.Embedding(num_inputs, 1)
        self.linear_layer = nn.Dense(1, use_bias=True)

    def forward(self, x):
        square_of_sum = mnp.sum(self.embedding(x), axis=1) ** 2
        sum_of_square = mnp.sum(self.embedding(x) ** 2, axis=1)
        x = self.linear_layer(self.fc(x).sum(1)) \
            + 0.5 * (square_of_sum - sum_of_square).sum(1, keepdims=True)
        return x
```

```{.python .input #fm-model-implementation  n=2}
#@tab pytorch
class FM(nn.Module):
    def __init__(self, field_dims, num_factors):
        super().__init__()
        num_inputs = int(sum(field_dims))
        self.embedding = nn.Embedding(num_inputs, num_factors)
        self.fc = nn.Embedding(num_inputs, 1)
        self.linear_layer = nn.Linear(1, 1)

    def forward(self, x):
        square_of_sum = self.embedding(x).sum(dim=1) ** 2
        sum_of_square = (self.embedding(x) ** 2).sum(dim=1)
        x = self.linear_layer(self.fc(x).sum(dim=1)) \
            + 0.5 * (square_of_sum - sum_of_square).sum(dim=1, keepdim=True)
        return x
```

## 加载广告数据集（Load the Advertising Dataset）
我们使用上一节的 CTR 数据包装器来加载在线广告数据集（dataset）。

```{.python .input #fm-load-the-advertising-dataset  n=3}
#@tab mxnet
batch_size = 2048
data_dir = d2l.download_extract('ctr')
train_data = d2l.CTRDataset(os.path.join(data_dir, 'train.csv'))
test_data = d2l.CTRDataset(os.path.join(data_dir, 'test.csv'),
                           feat_mapper=train_data.feat_mapper,
                           defaults=train_data.defaults)
train_iter = gluon.data.DataLoader(
    train_data, shuffle=True, last_batch='rollover', batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
test_iter = gluon.data.DataLoader(
    test_data, shuffle=False, last_batch='rollover', batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
```

```{.python .input #fm-load-the-advertising-dataset  n=3}
#@tab pytorch
batch_size = 2048
data_dir = d2l.download_extract('ctr')
train_data = d2l.CTRDataset(os.path.join(data_dir, 'train.csv'))
test_data = d2l.CTRDataset(os.path.join(data_dir, 'test.csv'),
                           feat_mapper=train_data.feat_mapper,
                           defaults=train_data.defaults)
train_iter = torch.utils.data.DataLoader(
    train_data, shuffle=True, drop_last=True, batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
test_iter = torch.utils.data.DataLoader(
    test_data, shuffle=False, drop_last=True, batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
```

## 训练模型（Train the Model）
之后，我们训练模型。学习率默认设为 0.02，并且嵌入（embedding）大小默认设为 20。`Adam` 优化器以及把 sigmoid 与二元交叉熵结合起来的损失被用于模型训练。

```{.python .input #fm-train-the-model  n=5}
#@tab mxnet
devices = d2l.try_all_gpus()
net = FM(train_data.field_dims, num_factors=20)
net.initialize(init.Xavier(), device=devices)
lr, num_epochs, optimizer = 0.02, 30, 'adam'
trainer = gluon.Trainer(net.collect_params(), optimizer,
                        {'learning_rate': lr})
loss = gluon.loss.SigmoidBinaryCrossEntropyLoss()
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

```{.python .input #fm-train-the-model  n=5}
#@tab pytorch
devices = d2l.try_all_gpus()
net = FM(train_data.field_dims, num_factors=20)

def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.xavier_uniform_(m.weight)
    if type(m) == nn.Embedding:
        nn.init.xavier_uniform_(m.weight)

net.apply(init_weights)
lr, num_epochs = 0.02, 30
optimizer = torch.optim.Adam(net.parameters(), lr=lr)
loss = nn.BCEWithLogitsLoss(reduction='none')
d2l.train_ch13(net, train_iter, test_iter, loss, optimizer, num_epochs, devices)
```

## 小结

* 二阶 FM 把每一个对系数参数化为特征向量的内积，在稀疏特征对之间共享参数。
* 使用和平方恒等式，其成对分数花费 $O(k\,\mathrm{nnz}(\mathbf{x}))$。

## 练习

1. 对带有独热用户字段与独热物品字段的输入，证明
   FM 分数是 $w_0+w_u+w_i+\langle\mathbf v_u,\mathbf v_i\rangle$，即带偏置与全局偏移的矩阵
   分解。为当天的小时添加第三个独热字段，写出成对项，并统计
   字段大小为 943、1,682 与 24、$k=20$ 的 FM 的
   参数。与对来自
   不同字段的每一对特征都有自由权重的模型比较。
1. 证明成对项对 $v_{i,l}$ 的导数是
   $x_i\sum_j v_{j,l}x_j-v_{i,l}x_i^2$。解释前向传播中计算的求和如何在 $O(k\,\mathrm{nnz}(\mathbf x))$ 时间内给出全部 $k\,\mathrm{nnz}(\mathbf x)$ 个活跃
   嵌入坐标的梯度。
1. `train_ch13` 只报告准确率。在每一轮之后记录训练与测试对数损失，并找出测试对数损失最低的那一轮。
   然后用 $k\in\{2, 8, 20\}$ 以及一个没有成对项的模型训练，
   后者是同一特征上的 logistic 回归，并报告每一个的最低
   测试对数损失。在该数据集上，成对项相对 logistic
   回归改进了多少？
1. 把 MovieLens 100K 编码为两个字段，用户与物品，使用 `CTRDataset` 的偏移方案，在 `seq-aware` 划分上用平方损失训练 `FM`，
   并把它的测试 RMSE 与同一划分上 `MF` 的比较。用
   第一题解释为什么这两个值应当接近。从 MovieLens 数据导出的哪一个
   额外字段可能使它们不同？
1. 证明对任意 $k$，没有二阶 FM 能在全部八个
   输入上精确表示三个二元特征的三路
   交互 $x_1x_2x_3$。三阶项
   $\sum_{i<j<l}\sum_{f=1}^k v_{i,f}v_{j,f}v_{l,f}\,x_ix_jx_l$ 修复这一点。
   对数 $a_1,\ldots,a_d$ 的第三初等
   对称多项式使用恒等式 $e_3=(p_1^3-3p_1p_2+2p_3)/6$，其中
   $p_m=\sum_i a_i^m$，在 $O(k\,\mathrm{nnz}(\mathbf x))$
   时间内计算这一项。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/406)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/406)
:end_tab:

<!-- slides -->

::: {.slide title="因子分解机（Factorization Machines）"}
**因子分解机**（Rendle，2010）—— 把 MF
推广到*任意*特征对，而不仅仅是（用户，物品）。
从稀疏特征向量 $\mathbf{x}$ 预测：

$$\hat y(\mathbf{x}) = w_0 + \sum_i w_i x_i + \sum_{i<j} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j.$$

- 线性项 —— 像 logistic 回归。
- 成对项 —— 每一对特征贡献一个
  双线性交互，每个特征由
  一个 $k$ 维潜向量 $\mathbf{v}_i$ 表示（就像一个
  嵌入）。

关键技巧：成对求和可以在
$O(kn)$ 而不是 $O(n^2)$ 中计算，通过：

$$\sum_{i<j} \langle \mathbf{v}_i, \mathbf{v}_j \rangle x_i x_j = \tfrac{1}{2} \sum_f \big[ (\sum_i v_{i,f} x_i)^2 - \sum_i v_{i,f}^2 x_i^2 \big].$$

这一结构对稀疏独热广告
特征上的 **CTR 预测**有用。它推广 MF（两个特征 = 用户 +
物品），并把 logistic 回归作为特例恢复。
:::

::: {.slide title="平方展开去掉成对循环（A square expansion removes the pairwise loop）"}
@fm-an-efficient-optimization-criterion
:::

::: {.slide title="两个累加器计算每一个对系数（Two accumulators compute every pair coefficient）"}
@fm-model-implementation
:::

::: {.slide title="字段下标表示稀疏类别输入（Field indices represent sparse categorical inputs）"}
标准稀疏特征基准 —— 每一行许多独热
类别字段：

@fm-load-the-advertising-dataset
:::

::: {.slide title="二元对数损失训练点击 logit（Binary log loss trains the click logit）"}
二元交叉熵 + Adam：

@-fm-train-the-model
:::

::: {.slide title="二元对数损失训练点击 logit（续）（Binary log loss trains the click logit (cont.)）"}
训练各轮上的损失与准确率：

@!fm-train-the-model
:::

::: {.slide title="低秩系数在特征对之间共享信息（Low-rank coefficients share information across pairs）"}
- FM = 线性模型 + 双线性特征交互，所有
  特征对共享潜因子结构。
- 闭式 $O(kn)$ 成对计算
  使 FM 在具有数百万
  字段的稀疏特征上实用。
- 推广 MF；是 DeepFM（下一套幻灯片）以及
  许多生产 CTR 模型的基础。
:::
