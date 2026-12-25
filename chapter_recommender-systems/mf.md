# 矩阵分解（Matrix Factorization）

矩阵分解（matrix factorization）用一个低维向量表示每位用户与每个物品（item），
并从它们的内积预测评分 :cite:`Koren.Bell.Volinsky.2009`。
该方法通过 Netflix Prize 变得突出，当时因子模型是
获胜集成的重要组成部分
:cite:`Toscher.Jahrer.Bell.2009`。其持久价值既是概念上的，也是
实践上的：稀疏交互矩阵可以通过两组紧凑的
嵌入（embedding）来建模，参数在所有已观测评分之间共享。


## 矩阵分解模型（The Matrix Factorization Model）

令 $\mathbf R\in\mathbb R^{m\times n}$ 包含 $m$ 位用户对 $n$ 个物品的显式评分。我们用
$\hat{\mathbf R}=\mathbf P\mathbf Q^\top$ 近似它，其中
$\mathbf P\in\mathbb R^{m\times k}$ 包含用户嵌入，并且
$\mathbf Q\in\mathbb R^{n\times k}$ 包含物品嵌入，且 $k\ll\min(m,n)$。

行 $\mathbf p_u$ 表示用户 $u$，并且 $\mathbf q_i$ 表示物品
$i$。当两个嵌入对齐时，它们的内积很大。单个
坐标通常不应被读作固定的语义属性：用同一个正交矩阵旋转
两个嵌入空间，会使每一个预测
保持不变。模型识别的是有用的相对几何，而不是每个潜坐标的唯一标签。预测矩阵是

$$\hat{\mathbf{R}} = \mathbf{PQ}^\top$$

普通内积省略了系统性偏移：一些用户给出比其他人更高的评分，
并且一些物品在用户之间获得更高评分。用户与物品
偏置（bias）对这些效应建模，

$$
\hat{\mathbf{R}}_{ui} = \mathbf{p}_u\mathbf{q}^\top_i + b_u + b_i
$$

我们只在已观测集合 $\mathcal K$ 上拟合模型，并对所有学到的参数做正则化：

$$
\underset{\mathbf P,\mathbf Q,\mathbf b^{(u)},\mathbf b^{(i)}}{\mathrm{argmin}}
\sum_{(u,i)\in\mathcal K}(R_{ui}-\hat R_{ui})^2
+\lambda\left(\|\mathbf P\|_F^2+\|\mathbf Q\|_F^2
+\|\mathbf b^{(u)}\|_2^2+\|\mathbf b^{(i)}\|_2^2\right).
$$

损失并不把缺失条目当作零评分。系数
$\lambda$ 惩罚嵌入与偏置的大小，并且参数可以用
随机梯度方法拟合。

![矩阵分解查找用户嵌入 $\mathbf p_u$ 与物品嵌入 $\mathbf q_i$。它们的内积，连同用户与物品偏置，预测 $R_{ui}$；参数在稀疏交互矩阵上共享信息。](../img/rec-mf.svg)

```{.python .input #mf-the-matrix-factorization-model  n=2}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #mf-the-matrix-factorization-model  n=2}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #mf-the-matrix-factorization-model-1}
#@tab mxnet
import mxnet as mx
```

## 模型实现（Model Implementation）

首先，我们实现上面描述的矩阵分解模型。用户与物品潜因子可以用 `nn.Embedding` 创建。嵌入的行数是物品/用户的数目，其宽度是潜因子的维度 $k$。我们也可以通过把宽度设为一，用 `nn.Embedding` 创建用户/物品偏置。在 `forward` 函数中，用户与物品 id 被用来查找嵌入。

:begin_tab:`mxnet`
在 Gluon 中，行数与宽度是 `input_dim` 与 `output_dim` 参数。
:end_tab:

:begin_tab:`pytorch`
在 PyTorch 中，行数与宽度是 `num_embeddings` 与 `embedding_dim` 参数。
:end_tab:

```{.python .input #mf-model-implementation  n=4}
#@tab mxnet
class MF(nn.Block):
    def __init__(self, num_factors, num_users, num_items):
        super().__init__()
        self.P = nn.Embedding(input_dim=num_users, output_dim=num_factors)
        self.Q = nn.Embedding(input_dim=num_items, output_dim=num_factors)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)

    def forward(self, user_id, item_id):
        P_u = self.P(user_id)
        Q_i = self.Q(item_id)
        b_u = self.user_bias(user_id)
        b_i = self.item_bias(item_id)
        outputs = (P_u * Q_i).sum(axis=1) + mnp.squeeze(b_u) + mnp.squeeze(b_i)
        return outputs.flatten()
```

```{.python .input #mf-model-implementation  n=4}
#@tab pytorch
class MF(nn.Module):
    def __init__(self, num_factors, num_users, num_items):
        super().__init__()
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)
        self.user_bias = nn.Embedding(num_users, 1)
        self.item_bias = nn.Embedding(num_items, 1)
        nn.init.normal_(self.P.weight, std=0.01)
        nn.init.normal_(self.Q.weight, std=0.01)
        nn.init.zeros_(self.user_bias.weight)
        nn.init.zeros_(self.item_bias.weight)

    def forward(self, user_id, item_id):
        P_u = self.P(user_id)
        Q_i = self.Q(item_id)
        b_u = self.user_bias(user_id)
        b_i = self.item_bias(item_id)
        outputs = (P_u * Q_i).sum(dim=1) + b_u.squeeze() + b_i.squeeze()
        return outputs.flatten()
```

## 评估度量（Evaluation Measures）

然后我们实现 RMSE（均方根误差，root-mean-square error）度量，它常被用来衡量模型预测的评分分数与实际观测评分（真值）之间的差异 :cite:`Gunawardana.Shani.2015`。RMSE 定义为：

$$
\textrm{RMSE} = \sqrt{\frac{1}{|\mathcal{T}|}\sum_{(u, i) \in \mathcal{T}}(\mathbf{R}_{ui} -\hat{\mathbf{R}}_{ui})^2}
$$

其中 $\mathcal{T}$ 是由你想评估的用户与物品对组成的集合。$|\mathcal{T}|$ 是该集合的大小。

:begin_tab:`mxnet`
我们可以使用 `mx.gluon.metric` 提供的 MXNet 的 RMSE 函数。
:end_tab:

:begin_tab:`pytorch`
我们在测试集上累加平方误差并取平方根。
:end_tab:

```{.python .input #mf-evaluation-measures  n=3}
#@tab mxnet
def evaluator(net, test_iter, devices):
    rmse = mx.gluon.metric.RMSE()  # Get the RMSE
    rmse_list = []
    for idx, (users, items, ratings) in enumerate(test_iter):
        u = gluon.utils.split_and_load(users, devices, even_split=False)
        i = gluon.utils.split_and_load(items, devices, even_split=False)
        r_ui = gluon.utils.split_and_load(ratings, devices, even_split=False)
        r_hat = [net(u, i) for u, i in zip(u, i)]
        rmse.update(labels=r_ui, preds=r_hat)
        rmse_list.append(rmse.get()[1])
    return float(mnp.mean(mnp.array(rmse_list)))
```

```{.python .input #mf-evaluation-measures  n=3}
#@tab pytorch
def evaluator(net, test_iter, devices):
    net.eval()
    sq_err_total, n = 0.0, 0
    with torch.no_grad():
        for users, items, ratings in test_iter:
            users, items, ratings = (users.to(devices[0]),
                                     items.to(devices[0]),
                                     ratings.to(devices[0]))
            preds = net(users, items)
            sq_err_total += ((preds - ratings) ** 2).sum().item()
            n += ratings.numel()
    return (sq_err_total / n) ** 0.5
```

## 训练与评估模型（Training and Evaluating the Model）


在训练函数中，我们采用带权重衰减（weight decay）的 $\ell_2$ 损失。权重衰减机制与 $\ell_2$ 正则化具有相同效果。

```{.python .input #mf-training-and-evaluating-the-model-1  n=4}
#@tab mxnet
#@save
def train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                        devices=d2l.try_all_gpus(), evaluator=None,
                        **kwargs):
    timer = d2l.Timer()
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 2],
                            legend=['train loss', 'test RMSE'])
    for epoch in range(num_epochs):
        metric, l = d2l.Accumulator(3), 0.
        for i, values in enumerate(train_iter):
            timer.start()
            input_data = []
            values = values if isinstance(values, list) else [values]
            for v in values:
                input_data.append(gluon.utils.split_and_load(v, devices))
            train_feat = input_data[:-1] if len(values) > 1 else input_data
            train_label = input_data[-1]
            with autograd.record():
                preds = [net(*t) for t in zip(*train_feat)]
                ls = [loss(p, s) for p, s in zip(preds, train_label)]
            [l.backward() for l in ls]
            # Sum of the per-example losses of this batch over all devices
            batch_l = sum(float(l.sum()) for l in ls)
            l += batch_l / values[0].shape[0]
            trainer.step(values[0].shape[0])
            metric.add(batch_l, values[0].shape[0], values[0].size)
            timer.stop()
        if len(kwargs) > 0:  # It will be used in section AutoRec
            test_rmse = evaluator(net, test_iter, kwargs['inter_mat'],
                                  devices)
        else:
            test_rmse = evaluator(net, test_iter, devices)
        train_l = l / (i + 1)
        animator.add(epoch + 1, (train_l, test_rmse))
    print(f'train loss {metric[0] / metric[1]:.3f}, '
          f'test RMSE {test_rmse:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(devices)}')
```

```{.python .input #mf-training-and-evaluating-the-model-1  n=4}
#@tab pytorch
#@save
def train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                        devices=d2l.try_all_gpus(), evaluator=None,
                        **kwargs):
    net = net.to(devices[0])
    timer = d2l.Timer()
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 2],
                            legend=['train loss', 'test RMSE'])
    for epoch in range(num_epochs):
        net.train()
        metric, l = d2l.Accumulator(3), 0.
        for i, values in enumerate(train_iter):
            timer.start()
            users, items, ratings = [v.to(devices[0]) for v in values]
            trainer.zero_grad()
            preds = net(users, items)
            ls = loss(preds, ratings)
            ls.backward()
            trainer.step()
            l += ls.item()
            metric.add(ls.item() * users.shape[0], users.shape[0],
                       users.shape[0])
            timer.stop()
        if len(kwargs) > 0:  # It will be used in section AutoRec
            test_rmse = evaluator(net, test_iter, kwargs['inter_mat'],
                                  devices)
        else:
            test_rmse = evaluator(net, test_iter, devices)
        train_l = l / (i + 1)
        animator.add(epoch + 1, (train_l, test_rmse))
    print(f'train loss {metric[0] / metric[1]:.3f}, '
          f'test RMSE {test_rmse:.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(devices)}')
```

最后，让我们把所有内容组合起来并训练模型。这里，我们把潜因子维度设为 30。

```{.python .input #mf-training-and-evaluating-the-model-2  n=5}
#@tab mxnet
devices = d2l.try_all_gpus()
num_users, num_items, train_iter, test_iter = d2l.split_and_load_ml100k(
    test_ratio=0.1, batch_size=512)
net = MF(30, num_users, num_items)
net.initialize(device=devices, force_reinit=True, init=mx.init.Normal(0.01))
lr, num_epochs, wd, optimizer = 0.002, 20, 1e-5, 'adam'
# `gluon.loss.L2Loss()` returns 0.5 * MSE, so with identical `lr` MX would
# train at half the effective gradient of PT's `nn.MSELoss()`. Scale by 2
# to match PyTorch's mean-MSE convention.
loss = gluon.loss.L2Loss(weight=2)
trainer = gluon.Trainer(net.collect_params(), optimizer,
                        {"learning_rate": lr, 'wd': wd})
train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs,
                    devices, evaluator)
```

```{.python .input #mf-training-and-evaluating-the-model-2  n=5}
#@tab pytorch
devices = d2l.try_all_gpus()
num_users, num_items, train_iter, test_iter = d2l.split_and_load_ml100k(
    test_ratio=0.1, batch_size=512)
net = MF(30, num_users, num_items)
loss = nn.MSELoss()
trainer = torch.optim.Adam(net.parameters(), lr=0.002, weight_decay=1e-5)
train_recsys_rating(net, train_iter, test_iter, loss, trainer, num_epochs=20,
                    devices=devices, evaluator=evaluator)
```

下面，我们用训练好的模型预测一位用户（ID 20）可能给一个物品（ID 30）的评分。

```{.python .input #mf-training-and-evaluating-the-model-3  n=6}
#@tab mxnet
scores = net(mnp.array([20], dtype='int', device=devices[0]),
             mnp.array([30], dtype='int', device=devices[0]))
scores
```

```{.python .input #mf-training-and-evaluating-the-model-3  n=6}
#@tab pytorch
scores = net(torch.tensor([20], device=devices[0]),
             torch.tensor([30], device=devices[0]))
scores
```

## 小结

* 矩阵分解模型被广泛用于推荐系统（recommender system）。它可以用来预测一位用户可能给一个物品的评分。
* 我们可以实现并训练用于推荐系统的矩阵分解。


## 练习

1. `split_and_load_ml100k` 默认 `split_mode='seq-aware'`，因此上面的测试
   集扣留每位用户最近的评分。用相同设置在 `split_mode='random'` 上训练 `MF`，并报告两个测试 RMSE。通过每个测试集要求模型预测什么，解释
   差异。
1. `MF` 没有全局偏移，因此其偏置表（初始化为零）必须
   吸收大约 3.5 的平均评分。添加一个学到的全局偏移 $\mu$，并
   写第二个只保留 $\mu + b_u + b_i$ 的变体。用上面的设置训练二者，并把它们的测试 RMSE 与 `MF` 的以及
   把 $\mu$ 设为训练均值的常数预测的 RMSE 比较。`MF` 相对常数的改进中，有多少
   来自偏置？
1. 在 `train_recsys_rating` 中，Adam 的权重衰减设置在每一步把
   $\lambda\boldsymbol\theta$ 加到每个参数的梯度上，
   包括未出现在小批量中的用户的嵌入行。许多 SGD 实现改为最小化
   $\sum_{(u,i)\in\mathcal K}\big[(R_{ui}-\hat R_{ui})^2
   +\lambda(\|\mathbf p_u\|^2+\|\mathbf q_i\|^2)\big]$。对一位有 $n_u$ 条
   训练评分的用户，按每一轮统计在每种方案下以及在正文目标下（它惩罚一次
   $\|\mathbf P\|_F^2$）$\mathbf p_u$ 被拉向零的次数。哪一种方案对频繁用户的正则化
   比对稀有用户更强？
1. 用 $k \in \{1, 5, 30, 100\}$ 与权重衰减
   $\in \{0, 10^{-5}, 10^{-3}\}$ 训练 `MF`，并把最终训练损失与
   测试 RMSE 制成表格。模型有 $(m+n)(k+1)$ 个参数：在哪个 $k$ 它
   的参数多于训练评分？测试 RMSE 是否对每一种权重衰减都在同一个 $k$ 开始
   上升？
1. 证明：对任意可逆的 $\mathbf A$，把 $\mathbf P$ 换成 $\mathbf P\mathbf A$ 并把 $\mathbf Q$ 换成
   $\mathbf Q\mathbf A^{-\top}$ 会使每一个预测保持不变，并且正则项
   $\|\mathbf P\|_F^2+\|\mathbf Q\|_F^2$ 仅对正交的
   $\mathbf A$ 保持不变。然后证明
   $\min\{\tfrac12(\|\mathbf P\|_F^2+\|\mathbf Q\|_F^2) :
   \mathbf P\mathbf Q^\top=\mathbf X\}=\|\mathbf X\|_*$，即 $\mathbf X$ 的
   奇异值之和（:numref:`sec_mdl-svd-low-rank`）。对
   上界，把奇异值均匀分到 SVD $\mathbf X=\mathbf U\boldsymbol\Sigma\mathbf V^\top$ 的因子之间。对下
   界，写出 $\|\mathbf X\|_*=\operatorname{tr}(\mathbf U^\top\mathbf X
   \mathbf V)$，并对
   $\langle\mathbf U^\top\mathbf P,\mathbf V^\top\mathbf Q\rangle_F$ 应用柯西–施瓦茨不等式（Cauchy–Schwarz inequality）。这对
   正则化目标偏好的矩阵的秩
   说明了什么？


:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/400)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/400)
:end_tab:

<!-- slides -->

::: {.slide title="矩阵分解（Matrix Factorization）"}
**矩阵分解** —— 其他一切都与之竞争的
推荐基线。把评分矩阵
$\mathbf{R} \in \mathbb{R}^{m \times n}$（用户 × 物品）
当作低秩乘积：

$$\mathbf{R} \approx \mathbf{P}\mathbf{Q}^\top,\quad \mathbf{P} \in \mathbb{R}^{m \times k},\; \mathbf{Q} \in \mathbb{R}^{n \times k}.$$

用户 $u$ 得到一个 $k$ 维潜向量 $\mathbf{p}_u$；
物品 $i$ 得到 $\mathbf{q}_i$。预测评分是点
积，加上偏置项：

$$\hat r_{ui} = \mathbf{p}_u^\top \mathbf{q}_i + b_u + b_i.$$

训练在已观测评分上最小化平方误差加上
正则化：

$$\mathcal{L} = \sum_{(u,i)\in\Omega}(r_{ui}-\hat r_{ui})^2
  + \lambda(\|\mathbf{P}\|_F^2+\|\mathbf{Q}\|_F^2
  + \|\mathbf{b}^{user}\|_2^2+\|\mathbf{b}^{item}\|_2^2).$$

曾在 Netflix Prize 时代著名地获胜（Koren 等人，2009）。
仍然是强基线；深度模型在其上增加容量。
:::

::: {.slide title="点积给用户–物品兼容性打分（Dot products score user--item compatibility）"}
两张嵌入表 + 每位用户 / 每个物品的偏置：

@mf-the-matrix-factorization-model

. . .

@mf-model-implementation
:::

::: {.slide title="RMSE 评估扣留的已观测评分（RMSE evaluates held-out observed ratings）"}
标准评分预测度量：

$$\text{RMSE} = \sqrt{\frac{1}{|\mathcal{T}|} \sum_{(u,i) \in \mathcal{T}} (r_{ui} - \hat r_{ui})^2}.$$

@mf-evaluation-measures
:::

::: {.slide title="只有已观测评分进入目标（Only observed ratings enter the objective）"}
在 MSE 损失上使用带 $\ell_2$ 权重衰减的 Adam（正则化嵌入大小，对未观测对很关键）：

@mf-training-and-evaluating-the-model-1
:::

::: {.slide title="拟合的子空间不必有命名坐标（A fitted subspace need not have named coordinates）"}
初始化嵌入表并运行评分预测训练：

@-mf-training-and-evaluating-the-model-2
:::

::: {.slide title="拟合的子空间不必有命名坐标（续）（A fitted subspace need not have named coordinates (cont.)）"}
@!mf-training-and-evaluating-the-model-2

. . .

最终 RMSE 是 1–5 评分尺度上的平均预测误差。训练好的模型给任何用户–物品对打分：

@mf-training-and-evaluating-the-model-3
:::

::: {.slide title="低秩在稀疏评分之间共享证据（Low rank shares evidence across sparse ratings）"}
- 矩阵分解 = 用户 × 物品评分矩阵的
  低秩近似。
- $\hat r_{ui} = \mathbf{p}_u^\top \mathbf{q}_i + b_u + b_i$，
  用 MSE + 权重衰减训练。
- 点积是*唯一*的非线性（双线性）；
  神经协同过滤用 MLP 替换它。
- 冷启动（新用户或物品）会使所有
  基于嵌入的方法失效 —— 特征丰富的 CTR 模型
  （本章稍后）处理这一点。
:::
