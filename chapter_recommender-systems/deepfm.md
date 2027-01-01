# 深度因子分解机（Deep Factorization Machines）

二阶因子分解机（factorization machine, FM）给每一个特征对分配一个结构化系数，但其分数不包含一次涉及三个或更多特征值的交互。应用到所有字段嵌入（embedding）的 MLP 可以表示这种联合依赖，尽管它并不保留 FM 的显式成对项。DeepFM :cite:`Guo.Tang.Ye.ea.2017` 结合这两种归纳偏置（inductive bias），并在它们之间共享嵌入表。

这一区分是架构上的，并不保证一个分支只学习“低阶”效应而另一个只学习“高阶”效应。它们学到的角色依赖于数据、正则化与优化。


## 模型架构（Model Architectures）

假定一个样本包含来自 $f$ 个字段中每一个的一个类别值。共享查找表把这些值映射到嵌入 $\mathbf{e}_1,\ldots,\mathbf{e}_f\in\mathbb{R}^k$。FM 分支在其成对内积中使用这些嵌入。并行地，深度分支拼接它们：

$$\mathbf{z}^{(0)}=[\mathbf{e}_1;\mathbf{e}_2;\cdots;\mathbf{e}_f]\in\mathbb{R}^{fk}.$$

$$
\mathbf{z}^{(\ell)}=\alpha_\ell\!\left(\mathbf{W}^{(\ell)}\mathbf{z}^{(\ell-1)}+\mathbf{b}^{(\ell)}\right), \qquad \ell=1,\ldots,L.
$$

令 $s_{\mathrm{FM}}$ 为 FM logit，并且 $s_{\mathrm{DNN}}=\mathbf{a}^\top\mathbf{z}^{(L)}+b$ 为深度分支 logit。它们的和决定点击概率：

$$
\hat p(y=1\mid\mathbf{x})=\sigma(s_{\mathrm{FM}}+s_{\mathrm{DNN}}).
$$

![DeepFM 在两个分支中使用一张字段嵌入表。FM 分支计算线性与成对项；MLP 分支变换拼接后的嵌入。在 sigmoid 之前把它们的 logit 相加产生点击概率。](../img/rec-deepfm.svg)

DeepFM 是把显式交互项与学到的非线性特征结合起来的若干方式之一；另一种把非线性层直接应用到交互特征 :cite:`He.Chua.2017`。

```{.python .input #deepfm-model-architectures  n=2}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #deepfm-model-architectures  n=2}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #deepfm-model-architectures-1}
#@tab mxnet, pytorch
import os
```

## DeepFM 的实现（Implementation of DeepFM）
DeepFM 的实现类似于 FM。我们保持 FM 部分不变，并使用以 `relu` 为激活函数的 MLP 块。暂退法（dropout）也被用来正则化模型。MLP 的神经元数目可以用 `mlp_dims` 超参数（hyperparameter）调整。

```{.python .input #deepfm-implementation-of-deepfm  n=2}
#@tab mxnet
class DeepFM(nn.Block):
    def __init__(self, field_dims, num_factors, mlp_dims, drop_rate=0.1):
        super(DeepFM, self).__init__()
        num_inputs = int(sum(field_dims))
        self.embedding = nn.Embedding(num_inputs, num_factors)
        self.fc = nn.Embedding(num_inputs, 1)
        self.linear_layer = nn.Dense(1, use_bias=True)
        input_dim = self.embed_output_dim = len(field_dims) * num_factors
        self.mlp = nn.Sequential()
        for dim in mlp_dims:
            self.mlp.add(nn.Dense(dim, 'relu', True, in_units=input_dim))
            self.mlp.add(nn.Dropout(rate=drop_rate))
            input_dim = dim
        self.mlp.add(nn.Dense(in_units=input_dim, units=1))

    def forward(self, x):
        embed_x = self.embedding(x)
        square_of_sum = mnp.sum(embed_x, axis=1) ** 2
        sum_of_square = mnp.sum(embed_x ** 2, axis=1)
        inputs = mnp.reshape(embed_x, (-1, self.embed_output_dim))
        x = self.linear_layer(self.fc(x).sum(1)) \
            + 0.5 * (square_of_sum - sum_of_square).sum(1, keepdims=True) \
            + self.mlp(inputs)
        return x
```

```{.python .input #deepfm-implementation-of-deepfm  n=2}
#@tab pytorch
class DeepFM(nn.Module):
    def __init__(self, field_dims, num_factors, mlp_dims, drop_rate=0.1):
        super().__init__()
        num_inputs = int(sum(field_dims))
        self.embedding = nn.Embedding(num_inputs, num_factors)
        self.fc = nn.Embedding(num_inputs, 1)
        self.linear_layer = nn.Linear(1, 1)
        input_dim = self.embed_output_dim = len(field_dims) * num_factors
        mlp_layers = []
        for dim in mlp_dims:
            mlp_layers.append(nn.Linear(input_dim, dim))
            mlp_layers.append(nn.ReLU())
            mlp_layers.append(nn.Dropout(p=drop_rate))
            input_dim = dim
        mlp_layers.append(nn.Linear(input_dim, 1))
        self.mlp = nn.Sequential(*mlp_layers)

    def forward(self, x):
        embed_x = self.embedding(x)
        square_of_sum = embed_x.sum(dim=1) ** 2
        sum_of_square = (embed_x ** 2).sum(dim=1)
        inputs = embed_x.reshape(-1, self.embed_output_dim)
        x = self.linear_layer(self.fc(x).sum(dim=1)) \
            + 0.5 * (square_of_sum - sum_of_square).sum(dim=1, keepdim=True) \
            + self.mlp(inputs)
        return x
```

## 训练与评估模型（Training and Evaluating the Model）
数据加载过程与 FM 相同。我们把 DeepFM 的 MLP 分量设为具有金字塔结构（30-20-10）的三层稠密网络。所有其他超参数保持与 FM 相同。

```{.python .input #deepfm-training-and-evaluating-the-model  n=4}
#@tab mxnet
batch_size = 2048
data_dir = d2l.download_extract('ctr')
train_data = d2l.CTRDataset(os.path.join(data_dir, 'train.csv'))
test_data = d2l.CTRDataset(os.path.join(data_dir, 'test.csv'),
                           feat_mapper=train_data.feat_mapper,
                           defaults=train_data.defaults)
field_dims = train_data.field_dims
train_iter = gluon.data.DataLoader(
    train_data, shuffle=True, last_batch='rollover', batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
test_iter = gluon.data.DataLoader(
    test_data, shuffle=False, last_batch='rollover', batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
devices = d2l.try_all_gpus()
net = DeepFM(field_dims, num_factors=10, mlp_dims=[30, 20, 10])
net.initialize(init.Xavier(), device=devices)
lr, num_epochs, optimizer = 0.01, 30, 'adam'
trainer = gluon.Trainer(net.collect_params(), optimizer,
                        {'learning_rate': lr})
loss = gluon.loss.SigmoidBinaryCrossEntropyLoss()
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

```{.python .input #deepfm-training-and-evaluating-the-model  n=4}
#@tab pytorch
batch_size = 2048
data_dir = d2l.download_extract('ctr')
train_data = d2l.CTRDataset(os.path.join(data_dir, 'train.csv'))
test_data = d2l.CTRDataset(os.path.join(data_dir, 'test.csv'),
                           feat_mapper=train_data.feat_mapper,
                           defaults=train_data.defaults)
field_dims = train_data.field_dims
train_iter = torch.utils.data.DataLoader(
    train_data, shuffle=True, drop_last=True, batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
test_iter = torch.utils.data.DataLoader(
    test_data, shuffle=False, drop_last=True, batch_size=batch_size,
    num_workers=d2l.get_dataloader_workers())
devices = d2l.try_all_gpus()
net = DeepFM(field_dims, num_factors=10, mlp_dims=[30, 20, 10])

def init_weights(m):
    if type(m) == nn.Linear:
        nn.init.xavier_uniform_(m.weight)
    if type(m) == nn.Embedding:
        nn.init.xavier_uniform_(m.weight)

net.apply(init_weights)
lr, num_epochs = 0.01, 30
optimizer = torch.optim.Adam(net.parameters(), lr=lr)
loss = nn.BCEWithLogitsLoss(reduction='none')
d2l.train_ch13(net, train_iter, test_iter, loss, optimizer, num_epochs, devices)
```

在这一特定划分与优化设置下，所绘制的 DeepFM 运行比 FM 运行更早达到更低的损失。这是说明性比较，而不是 DeepFM 在各数据集或匹配超参数搜索上支配 FM 的证据。

## 小结

* DeepFM 把共享字段嵌入的 FM 分支与 MLP 分支的 logit 相加。
* FM 提供显式成对项；MLP 允许所有已嵌入字段之间的联合非线性依赖。

## 练习

1. 把 FM 成对项
   $\sum_{a<b}\langle\mathbf e_a,\mathbf e_b\rangle$ 写成拼接
   嵌入中的二次型
   $\mathbf z^{(0)\top}\mathbf A\,\mathbf z^{(0)}$，并给出 $\mathbf A$。ReLU MLP 计算 $\mathbf z^{(0)}$ 的分段线性
   函数。证明任何这样的
   函数作为半径
   $\rho$ 的球上成对项的近似，其最大误差在 $\rho\to\infty$ 时至少与 $\rho^2$ 成比例增长。这对
   把显式 FM 项加到 MLP 上暗示了什么？
1. 上一节的 `FM` 运行使用 $k=20$ 与学习率
   0.02，而 DeepFM 运行使用 $k=10$ 与 0.01。用 $k=10$ 与
   学习率 0.01 重跑二者，并添加第三个模型，它保留线性项
   与 MLP 但去掉成对项。报告每一个在各轮上的最低测试对数损失。当设置匹配时，训练运行之后所述的比较是否成立？
1. DeepFM 把相同的嵌入馈给两个分支，而 NeuMF 给其
   两个分支分开的表。修改 `DeepFM`，使 MLP 有自己的
   嵌入表，并在上面的设置下报告两个版本的参数数目与最低测试
   对数损失。共享该
   表约束了什么？
1. 出现在 $n$ 次训练
   曝光中的特征值的嵌入行，只在包含其中之一的小批量中从数据收到梯度，而 MLP 的每一个权重在每一个
   小批量中都收到一个。在 15,000 次训练曝光、批量 2,048，并且
   不完整的最后一批被丢弃的情况下，计算每一轮更新 $n=4$（默认 `min_threshold`）的值的那一行的期望小批量数目。
   每个字段收集所有稀有值的默认行如何
   不同？两类参数中哪一类从 Adam 的
   逐坐标步长中受益更多？
1. 用设为 `[30, 20, 10]`、`[100, 100]` 与
   `[400, 400, 400]`（:cite:`Guo.Tang.Ye.ea.2017` 的设置）的 `mlp_dims` 训练 DeepFM。对每一个，
   报告 MLP 参数数目以及训练与最低测试对数
   损失。哪一种设置过拟合 15,000 次训练曝光，并且 0.5 的暂退率是否改变答案？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/407)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/407)
:end_tab:

<!-- slides -->

::: {.slide title="DeepFM"}
**DeepFM**（Guo 等人，2017）—— 把因子分解
机与深度 MLP 结合起来，共享嵌入表。

- **FM 分支** —— 线性 + 成对双线性交互
  （与上一套幻灯片相同）。
- **深度分支** —— 拼接所有字段嵌入，馈入
  MLP。捕获双线性 FM 所错过的*高阶*非线性交互。

最终预测：$\sigma(\hat y_{FM} + \hat y_{Deep})$。
端到端训练。这在 2017 年之后成为 CTR 模型广泛使用的模板：显式交互项加上
学到的非线性特征混合。
:::

::: {.slide title="共享嵌入馈入两条不同的分数分支（Shared embeddings feed two distinct score branches）"}
共享嵌入同时馈入 FM 头与深度 MLP
头：

![DeepFM 架构：共享字段嵌入同时馈入 FM 分支与深度 MLP 分支。](../img/rec-deepfm.svg)

$$\hat y = \sigma(\hat y^{(FM)} + \hat y^{(DNN)})$$
:::

::: {.slide title="实现在 sigmoid 之前把 logit 相加（The implementation adds logits before the sigmoid）"}
@deepfm-implementation-of-deepfm
:::

::: {.slide title="受控比较必须保持协议固定（A controlled comparison must hold the protocol fixed）"}
与 FM 幻灯片相同的 CTR 流水线 —— 只有模型
改变：

@-deepfm-training-and-evaluating-the-model
:::

::: {.slide title="受控比较（续）（A controlled comparison (cont.)）"}
训练各轮上的损失与准确率：

@!deepfm-training-and-evaluating-the-model
:::

::: {.slide title="显式对项与 MLP 编码不同的偏置（Explicit pair terms and an MLP encode different biases）"}
- DeepFM = FM（低阶）+ 深度 MLP（高阶），
  共享同一嵌入表。
- 与 FM 相同的输入格式；多一条分支。
- 宽/深交互模型家族的一员：
  显式低阶项加上非线性特征混合器
  与 sigmoid 头。
- 不同于对独立
  编码的用户与物品打分的检索架构，DeepFM 在给一个候选打分之前融合所有曝光
  特征。
:::
