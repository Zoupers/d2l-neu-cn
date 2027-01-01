# AutoRec：用自编码器进行评分预测（AutoRec: Rating Prediction with Autoencoders）

矩阵分解（matrix factorization）给每位用户与每个物品（item）分配一个向量，并用双线性函数给它们的
交互打分。AutoRec 用非线性重构映射替换该分数 :cite:`Sedhain.Menon.Sanner.ea.2015`。其输入是
评分矩阵的一行或一列部分观测，其输出预测
同一用户或物品的评分。观测掩码，而不是用于缺失条目的填充
值，决定哪些重构误差进入
损失。

像普通自编码器（autoencoder）一样，AutoRec 包含编码器、隐藏
表示与解码器。其独特之处是它所
重构的数据：一个稀疏的评分向量，而不是一个完全观测的样本。
隐藏表示与解码器从已观测输出坐标上的误差
联合学习；未观测坐标上的预测提供
推荐。

基于物品的 AutoRec 跨用户重构一个物品列。基于用户的
变体把同一构造应用到用户行。我们展开基于物品的
版本。


## 模型（Model）

令 $\mathbf R\in\mathbb R^{m\times n}$ 包含 $m$ 位用户对
$n$ 个物品的评分，并且当 $R_{ui}$ 被观测时令 $M_{ui}=1$，否则为 $0$。
对物品 $i$，网络输入是填充后的向量
$\mathbf x_i=\mathbf M_{*i}\odot\mathbf R_{*i}\in\mathbb R^m$。零只是
计算填充；$\mathbf M$ 决定哪些条目缺失。在
隐藏宽度 $h$ 下，基于物品的 AutoRec 计算

$$
h_\theta(\mathbf x_i)
=f\!\left(\mathbf Wg(\mathbf V\mathbf x_i+\boldsymbol\mu)+\mathbf b\right),
$$

其中 $\mathbf V\in\mathbb R^{h\times m}$、
$\boldsymbol\mu\in\mathbb R^h$、$\mathbf W\in\mathbb R^{m\times h}$ 与
$\mathbf b\in\mathbb R^m$。输出对每位用户包含一个重构评分。

观测掩码被应用到输出误差：

$$
\underset{\theta}{\operatorname{minimize}}\quad
\sum_{i=1}^n\sum_{u=1}^m
M_{ui}\big(R_{ui}-h_\theta(\mathbf x_i)_u\big)^2
+\lambda\big(\|\mathbf W\|_F^2+\|\mathbf V\|_F^2\big).
$$

掩码去掉未观测*输出*的损失项。它并不把
一次更新限制到参数的子集：每一个影响已观测重构的编码器或解码器参数
都可能收到梯度。

```{.python .input #autorec-model  n=3}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #autorec-model  n=3}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #autorec-model-1}
#@tab mxnet
import mxnet as mx
```

## 实现模型（Implementing the Model）

实现使用 sigmoid 编码器、线性解码器，以及对
隐藏表示的暂退法（dropout）。训练期间，把预测乘以
二元观测掩码，使平方损失等价于上面的逐元素
目标。评估期间，需要未掩码的输出，因为其
未观测坐标才是感兴趣的预测。这段代码假定所有
已记录评分都为正，因此 `sign(input)` 就是二元掩码。

```{.python .input #autorec-implementing-the-model  n=2}
#@tab mxnet
class AutoRec(nn.Block):
    def __init__(self, num_hidden, num_users, dropout=0.05):
        super(AutoRec, self).__init__()
        self.encoder = nn.Dense(num_hidden, activation='sigmoid',
                                use_bias=True)
        self.decoder = nn.Dense(num_users, use_bias=True)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input):
        hidden = self.dropout(self.encoder(input))
        pred = self.decoder(hidden)
        if autograd.is_training():  # Mask unobserved output errors
            return pred * mnp.sign(input)
        else:
            return pred
```

```{.python .input #autorec-implementing-the-model  n=2}
#@tab pytorch
class AutoRec(nn.Module):
    def __init__(self, num_hidden, num_users, dropout=0.05):
        super().__init__()
        self.encoder = nn.Linear(num_users, num_hidden)
        self.decoder = nn.Linear(num_hidden, num_users)
        self.dropout = nn.Dropout(dropout)

    def forward(self, input):
        hidden = self.dropout(torch.sigmoid(self.encoder(input)))
        pred = self.decoder(hidden)
        if self.training:  # Mask unobserved output errors
            return pred * torch.sign(input)
        else:
            return pred
```

## 重新实现评估器（Reimplementing the Evaluator）

由于输入与输出已经改变，我们需要重新实现评估函数，同时我们仍然使用 RMSE 作为准确率度量。

```{.python .input #autorec-reimplementing-the-evaluator  n=3}
#@tab mxnet
def evaluator(network, inter_matrix, test_data, devices):
    scores = []
    for values in inter_matrix:
        feat = gluon.utils.split_and_load(values, devices, even_split=False)
        scores.extend([network(i).asnumpy() for i in feat])
    recons = mnp.array([item for sublist in scores for item in sublist])
    # Calculate the test RMSE
    rmse = mnp.sqrt(mnp.sum(mnp.square(test_data - mnp.sign(test_data) * recons))
                   / mnp.sum(mnp.sign(test_data)))
    return float(rmse)
```

```{.python .input #autorec-reimplementing-the-evaluator  n=3}
#@tab pytorch
def evaluator(network, inter_matrix, test_data, devices):
    network.eval()
    scores = []
    with torch.no_grad():
        for values in inter_matrix:
            values = values.to(devices[0])
            scores.append(network(values).cpu().numpy())
    recons = np.concatenate(scores, axis=0)
    # Calculate the test RMSE
    rmse = np.sqrt(
        np.sum(np.square(test_data - np.sign(test_data) * recons))
        / np.sum(np.sign(test_data)))
    return float(rmse)
```

## 训练与评估模型（Training and Evaluating the Model）

我们在先前定义的 MovieLens 划分上训练 AutoRec，并报告扣留的已观测评分上的 RMSE。在这次运行中，其 RMSE 只能作为局部结果与矩阵分解运行比较：架构、调参预算与随机变化尚未被控制得足够好，从而不能把差异单独归因于非线性。

```{.python .input #autorec-training-and-evaluating-the-model  n=4}
#@tab mxnet
devices = d2l.try_all_gpus()
# Load the MovieLens 100K dataset
df, num_users, num_items = d2l.read_data_ml100k()
train_data, test_data = d2l.split_data_ml100k(df, num_users, num_items)
_, _, _, train_inter_mat = d2l.load_data_ml100k(train_data, num_users,
                                                num_items)
_, _, _, test_inter_mat = d2l.load_data_ml100k(test_data, num_users,
                                               num_items)
train_iter = gluon.data.DataLoader(train_inter_mat, shuffle=True,
                                   last_batch="rollover", batch_size=256,
                                   num_workers=d2l.get_dataloader_workers())
test_iter = gluon.data.DataLoader(mnp.array(train_inter_mat), shuffle=False,
                                  last_batch="keep", batch_size=1024,
                                  num_workers=d2l.get_dataloader_workers())
# Model initialization, training, and evaluation
net = AutoRec(500, num_users)
net.initialize(device=devices, force_reinit=True, init=mx.init.Normal(0.01))
lr, num_epochs, wd, optimizer = 0.002, 25, 1e-5, 'adam'
loss = gluon.loss.L2Loss()
trainer = gluon.Trainer(net.collect_params(), optimizer,
                        {"learning_rate": lr, 'wd': wd})
d2l.train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                        devices, evaluator, inter_mat=test_inter_mat)
```

```{.python .input #autorec-training-and-evaluating-the-model  n=4}
#@tab pytorch
devices = d2l.try_all_gpus()
# Load the MovieLens 100K dataset
df, num_users, num_items = d2l.read_data_ml100k()
train_data, test_data = d2l.split_data_ml100k(df, num_users, num_items)
_, _, _, train_inter_mat = d2l.load_data_ml100k(train_data, num_users,
                                                num_items)
_, _, _, test_inter_mat = d2l.load_data_ml100k(test_data, num_users,
                                               num_items)
train_inter_mat_t = torch.tensor(train_inter_mat, dtype=torch.float32)
test_inter_mat_np = np.array(test_inter_mat)
train_iter = torch.utils.data.DataLoader(train_inter_mat_t, shuffle=True,
                                         drop_last=True, batch_size=256,
                                         num_workers=d2l.get_dataloader_workers())
test_iter = torch.utils.data.DataLoader(train_inter_mat_t, shuffle=False,
                                        batch_size=1024,
                                        num_workers=d2l.get_dataloader_workers())
# Model initialization, training, and evaluation
net = AutoRec(500, num_users)
nn.init.normal_(net.encoder.weight, std=0.01)
nn.init.normal_(net.decoder.weight, std=0.01)
net = net.to(devices[0])
lr, num_epochs, wd = 0.002, 25, 1e-5
loss = nn.MSELoss(reduction='sum')
optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
timer = d2l.Timer()
animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 2],
                        legend=['train loss', 'test RMSE'])
for epoch in range(num_epochs):
    net.train()
    total_loss, n = 0., 0
    for i, values in enumerate(train_iter):
        timer.start()
        values = values.to(devices[0])
        optimizer.zero_grad()
        preds = net(values)
        # The model already zeros out predictions where the input rating is
        # 0 (unobserved). Comparing against `values` directly therefore
        # gives a loss that only penalizes observed entries, matching the
        # masked-loss formulation used in the MXNet branch.
        l = loss(preds, values)
        l.backward()
        optimizer.step()
        total_loss += l.item()
        n += values.shape[0]
        timer.stop()
    test_rmse = evaluator(net, test_iter, test_inter_mat_np, devices)
    train_l = total_loss / n
    animator.add(epoch + 1, (train_l, test_rmse))
print(f'train loss {total_loss / n:.3f}, test RMSE {test_rmse:.3f}')
```

## 小结

* AutoRec 学习从部分观测的评分向量到其
  重构的非线性映射；观测掩码把训练误差限制到已知
  评分。
* 在这里使用的 MovieLens 划分与超参数（hyperparameter）下，AutoRec 获得比矩阵分解运行更低的
  测试 RMSE。这一局部比较并不是
  两类模型的一般排序。



## 练习

1. 证明本节的基于物品的 AutoRec 对每一个没有训练
   评分的物品预测相同的向量
   $f(\mathbf W g(\boldsymbol\mu)+\mathbf b)$，因此每位用户给所有这类物品相同的分数。与
   `MF` 对训练中从未出现的物品的预测比较。一个模型需要怎样的输入
   才能给新物品不同的分数？
1. 评估器从每个物品的*训练*列重构它，并
   把重构与测试评分比较。预测如果把网络喂入 `test_inter_mat` 的列
   而不是训练列，测试 RMSE 会发生什么，然后用训练好的 `net` 计算它。为什么那个数字并不
   度量预测？
1. AutoRec 在 `split_data_ml100k` 上以其默认的
   `split_mode='random'` 训练，而矩阵分解实验使用
   `split_and_load_ml100k`，其默认是 `'seq-aware'`。在这里使用的
   随机划分上训练 `MF`，并在 `seq-aware` 划分上训练 AutoRec，并把
   四个测试 RMSE 制成表格。小结中的比较在共享
   划分上是否成立？
1. 用隐藏宽度 $h\in\{50, 200, 500, 1000\}$ 与暂退率 $0.05$ 和 $0.5$ 训练 AutoRec，并把测试 RMSE 制成表格。把每个宽度下的
   参数数目与训练评分数目比较。哪一种
   设置过拟合，并且更大的暂退率是否改变最佳宽度？
1. 通过转置评分矩阵实现基于用户的 AutoRec，使每个
   输入是长度为 $n$ 的用户行。把参数数目、每一轮的
   输入向量数目，以及每个输入向量的已观测条目平均数，与基于物品的模型比较，并报告它在同一划分上的测试
   RMSE。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/401)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/401)
:end_tab:

<!-- slides -->

::: {.slide title="AutoRec"}
**AutoRec**（Sedhain 等人，2015）—— 把协同
过滤重新表述为自编码器重构。

输入是一个物品的*部分观测*评分向量
（评分矩阵的 1 列，长度 = 用户数，未观测条目
为零）。自编码器重构
它。损失只在*已观测*位置计算 ——
未观测条目被忽略。

$$\mathcal{L} = \sum_{(u,i) \in \Omega} (r_{ui} - h(\mathbf{r}_{*i}; \theta)_u)^2 + \lambda \|\theta\|^2.$$

加入纯 MF 所缺少的非线性。两种变体：
**基于用户**（输入 = 用户给出的评分）与
**基于物品**（输入 = 物品收到的评分）。本套
幻灯片实现基于物品的版本。
:::

::: {.slide title="观测掩码把缺失与零分开（The observation mask separates missing from zero）"}
准备单元选择后端特定的 `d2l` 包与
张量库。模型本身在两个标签页中是同一想法：
用掩码损失重构一个物品评分向量。

@autorec-model
:::

::: {.slide title="AutoRec 重构稀疏评分向量（AutoRec reconstructs a sparse rating vector）"}
编码器：线性 -> 激活 -> 瓶颈。解码器：线性
-> 评分。训练期间，前向传播掩码未观测
条目，使梯度只来自已知评分：

@autorec-implementing-the-model
:::

::: {.slide title="带掩码的评估器（Evaluator with masking）"}
只在已观测位置上的 RMSE（掩掉零）：

@autorec-reimplementing-the-evaluator
:::

::: {.slide title="只有已观测评分贡献重构误差（Only observed ratings contribute to reconstruction error）"}
标准 SGD；掩码损失是把
自编码器损失变成推荐器的技巧：

@-autorec-training-and-evaluating-the-model
:::

::: {.slide title="只有已观测评分贡献（续）（Only observed ratings contribute (cont.)）"}
观察图中的两个信号：训练损失应当下降，并且
测试 RMSE 应当稳定而不是发散。当重构持续改进但扣留 RMSE 变差时，过拟合就会
出现。

@!autorec-training-and-evaluating-the-model
:::

::: {.slide title="AutoRec 用非线性重构替换双线性分数（AutoRec replaces a bilinear score with nonlinear reconstruction）"}
- AutoRec = 带掩码损失的评分向量自编码器。
- 矩阵分解与完整神经 CF 之间的一座非线性桥梁。
- 基于用户或基于物品；基于物品的版本在 MovieLens 上通常
  略好。
- 稠密神经 CF 模型（NeuMF，下一套幻灯片）在
  同一想法上构建，使用显式用户/物品嵌入而不是
  原始评分向量。
:::
