# 用于个性化排序的神经协同过滤（Neural Collaborative Filtering for Personalized Ranking）

点击、购买与观看事件比显式评分更容易记录，但它们提出一个不同的统计问题。一次已观测事件是兴趣的证据；一次未观测事件则可能反映缺少曝光。因此我们寻求一个分数，为每位用户给合理物品（item）排序，并用采样的未观测物品训练它。神经矩阵分解（neural matrix factorization, NeuMF） :cite:`He.Liao.Zhang.ea.2017` 从两个互补的特征映射构造这一分数：一个逐元素交互，与矩阵分解（matrix factorization）密切相关，以及一个应用到用户与物品嵌入（embedding）的多层网络。

## NeuMF 模型（The NeuMF model）

广义矩阵分解（generalized matrix factorization, GMF）分支把用户 $u$ 与物品 $i$ 关联到向量 $\mathbf{p}_u,\mathbf{q}_i\in\mathbb{R}^k$，并形成

$$
\begin{aligned}
\mathbf{x}_{\mathrm{GMF}} = \mathbf{p}_u \odot \mathbf{q}_i,
\end{aligned}
$$

其中 $\odot$ 表示逐元素乘法。与点积 $\mathbf{p}_u^\top\mathbf{q}_i$ 不同，这一运算为最终预测层保留全部 $k$ 个坐标乘积。

多层感知机（multilayer perceptron, MLP）分支使用分开的嵌入 $\mathbf{U}_u$ 与 $\mathbf{V}_i$。从它们的拼接开始，它计算

$$
\begin{aligned}
\mathbf{z}^{(1)} &= [\mathbf{U}_u;\mathbf{V}_i], \\
\mathbf{z}^{(\ell)} &= \alpha_\ell\!\left(\mathbf{W}^{(\ell)}\mathbf{z}^{(\ell-1)}+\mathbf{b}^{(\ell)}\right), \qquad \ell=2,\ldots,L,
\end{aligned}
$$

其中 $[\cdot;\cdot]$ 表示拼接，并且 $\alpha_\ell$ 是第 $\ell$ 层的激活。分开的嵌入允许两个分支在适合各自计算的坐标系中表示用户与物品。

NeuMF 拼接两个特征向量，并应用一个学到的线性
读出。因为 BPR 只依赖于分数差，实现
返回原始分数
$$
s_{ui} = \mathbf{h}^\top[\mathbf{x}_{\mathrm{GMF}};\mathbf{z}^{(L)}].
$$
sigmoid 可以在一个单独校准的模型中把这一 logit 转换成逐点概率，但它不应被插入到 BPR 分数
差之前。

![NeuMF 把保留坐标乘积的 GMF 分支，与变换拼接后的用户与物品嵌入的 MLP 分支结合起来。线性读出把组合特征映射到隐式反馈分数。](../img/rec-neumf.svg)

```{.python .input #neumf-the-neumf-model  n=1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #neumf-the-neumf-model  n=1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #neumf-the-neumf-model-1}
#@tab mxnet
import mxnet as mx
import random
```

```{.python .input #neumf-the-neumf-model-1}
#@tab pytorch
import random
```

## 模型实现（Model Implementation）
下面的代码实现 NeuMF 模型。它由一个广义矩阵分解模型与一个带有不同用户与物品嵌入向量的 MLP 组成。MLP 的结构由参数 `nums_hiddens` 控制。ReLU 被用作默认激活函数。

```{.python .input #neumf-model-implementation  n=2}
#@tab mxnet
class NeuMF(nn.Block):
    def __init__(self, num_factors, num_users, num_items, nums_hiddens):
        super().__init__()
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)
        self.U = nn.Embedding(num_users, num_factors)
        self.V = nn.Embedding(num_items, num_factors)
        self.mlp = nn.Sequential()
        for num_hiddens in nums_hiddens:
            self.mlp.add(nn.Dense(num_hiddens, activation='relu',
                                  use_bias=True))
        # Output raw logits; BPRLoss applies sigmoid internally, so adding
        # a sigmoid here would compose with it and squash gradients.
        self.prediction_layer = nn.Dense(1, use_bias=False)

    def forward(self, user_id, item_id):
        p_mf = self.P(user_id)
        q_mf = self.Q(item_id)
        gmf = p_mf * q_mf
        p_mlp = self.U(user_id)
        q_mlp = self.V(item_id)
        mlp = self.mlp(mnp.concatenate([p_mlp, q_mlp], axis=1))
        con_res = mnp.concatenate([gmf, mlp], axis=1)
        return self.prediction_layer(con_res)
```

```{.python .input #neumf-model-implementation  n=2}
#@tab pytorch
class NeuMF(nn.Module):
    def __init__(self, num_factors, num_users, num_items, nums_hiddens):
        super().__init__()
        self.P = nn.Embedding(num_users, num_factors)
        self.Q = nn.Embedding(num_items, num_factors)
        self.U = nn.Embedding(num_users, num_factors)
        self.V = nn.Embedding(num_items, num_factors)
        mlp_layers = []
        input_size = num_factors * 2
        for num_hiddens in nums_hiddens:
            mlp_layers.append(nn.Linear(input_size, num_hiddens))
            mlp_layers.append(nn.ReLU())
            input_size = num_hiddens
        self.mlp = nn.Sequential(*mlp_layers)
        # Output raw logits; BPRLoss applies sigmoid internally, so adding
        # a sigmoid here would compose with it and squash gradients.
        self.prediction_layer = nn.Linear(num_factors + nums_hiddens[-1], 1,
                                          bias=False)

    def forward(self, user_id, item_id):
        p_mf = self.P(user_id)
        q_mf = self.Q(item_id)
        gmf = p_mf * q_mf
        p_mlp = self.U(user_id)
        q_mlp = self.V(item_id)
        mlp = self.mlp(torch.cat([p_mlp, q_mlp], dim=1))
        con_res = torch.cat([gmf, mlp], dim=1)
        return self.prediction_layer(con_res)
```

## 带负采样的定制数据集（Customized Dataset with Negative Sampling）

对成对排序，采样分布是目标的一部分。下面的
数据集从每位用户已观测训练物品的补集中均匀采样。样本在每次访问时重新抽取，因此重复的轮次把
一个已观测物品与不同的未观测物品比较。

这一紧凑实验还从采样
池中去掉扣留的正例。这避免给同一物品分配相反标签，但它在训练期间查阅
评估事件的标识。严格的最终测试会
改为在验证用户上调这一选择，或定义一个不使用
测试标签的提议，然后把测试标识保留到评估。

```{.python .input #neumf-customized-dataset-with-negative-sampling  n=3}
#@tab mxnet
class PRDataset(gluon.data.Dataset):
    def __init__(self, users, items, candidates, num_items, test_items=None):
        self.users = users
        self.items = items
        # Precompute each user's negative pool once: items the user has not
        # interacted with in train, excluding the known held-out positive.
        # This avoids a contradictory sampled label but uses evaluation identity;
        # see the protocol limitation in the surrounding text.
        all_items = set(range(num_items))
        test_items = test_items or {}
        self.neg_pool = {
            u: list(all_items - set(candidates.get(u, [])) - set(test_items.get(u, [])))
            for u in candidates}

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        neg_items = self.neg_pool[int(self.users[idx])]
        indices = random.randint(0, len(neg_items) - 1)
        return self.users[idx], self.items[idx], neg_items[indices]
```

```{.python .input #neumf-customized-dataset-with-negative-sampling  n=3}
#@tab pytorch
class PRDataset(torch.utils.data.Dataset):
    def __init__(self, users, items, candidates, num_items, test_items=None):
        self.users = users
        self.items = items
        # Precompute each user's negative pool once: items the user has not
        # interacted with in train, excluding the known held-out positive.
        # This avoids a contradictory sampled label but uses evaluation identity;
        # see the protocol limitation in the surrounding text.
        all_items = set(range(num_items))
        test_items = test_items or {}
        self.neg_pool = {
            u: list(all_items - set(candidates.get(u, [])) - set(test_items.get(u, [])))
            for u in candidates}

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        neg_items = self.neg_pool[int(self.users[idx])]
        indices = random.randint(0, len(neg_items) - 1)
        return self.users[idx], self.items[idx], neg_items[indices]
```

## 按时间扣留上的评估（Evaluation on a Chronological Holdout）

对每位用户 $u$，最后一次已观测物品 $g_u$ 被扣留，并在包含 $g_u$ 以及训练历史中未观测物品的评估候选集 $C_u$ 内排序。候选集是协议的一部分：对每一个物品排序与对一个采样子集排序一般会产生不同的值。截止 $\ell$ 处的命中率（hit rate）是

$$
\operatorname{Hit}@\ell = \frac{1}{|\mathcal{U}|}\sum_{u\in\mathcal{U}}\mathbf{1}\{\operatorname{rank}_u(g_u)\leq\ell\}.
$$

它记录扣留物品是否出现在前 $\ell$ 个候选之中，然后对用户取平均。对应的每位用户 AUC 是其他候选中得分低于扣留物品的比例：

$$
\operatorname{AUC}=\frac{1}{|\mathcal{U}|}\sum_{u\in\mathcal{U}}\frac{1}{|C_u|-1}\sum_{j\in C_u\setminus\{g_u\}}\mathbf{1}\{\hat y_{u g_u}>\hat y_{uj}\}.
$$

该公式不对打平给予信用；一个给予一半信用的协议必须明确说明。命中率与 AUC 回答不同的问题，并且二者都不校正扣留点击同时反映曝光与偏好这一事实。

下面的函数计算每位用户的命中计数与 AUC。

```{.python .input #neumf-evaluator-1  n=4}
#@tab mxnet
#@save
def hit_and_auc(rankedlist, test_matrix, k):
    hits_k = [(idx, val) for idx, val in enumerate(rankedlist[:k])
              if val in set(test_matrix)]
    hits_all = [(idx, val) for idx, val in enumerate(rankedlist)
                if val in set(test_matrix)]
    max = len(rankedlist) - 1
    auc = 1.0 * (max - hits_all[0][0]) / max if len(hits_all) > 0 else 0
    return len(hits_k), auc
```

```{.python .input #neumf-evaluator-1  n=4}
#@tab pytorch
#@save
def hit_and_auc(rankedlist, test_matrix, k):
    hits_k = [(idx, val) for idx, val in enumerate(rankedlist[:k])
              if val in set(test_matrix)]
    hits_all = [(idx, val) for idx, val in enumerate(rankedlist)
                if val in set(test_matrix)]
    max = len(rankedlist) - 1
    auc = 1.0 * (max - hits_all[0][0]) / max if len(hits_all) > 0 else 0
    return len(hits_k), auc
```

然后，总体命中率与 AUC 如下计算。注意 `evaluate_ranking` 为清晰起见，在每位用户的 Python 循环中重建并用 `sorted` 给每位用户的候选分数排序；高效形式会在一批中给所有用户打分，并用一次 top-k 调用选择排名靠前的物品。

```{.python .input #neumf-evaluator-2  n=5}
#@tab mxnet
#@save
def evaluate_ranking(net, test_input, seq, candidates, num_users, num_items,
                     devices):
    ranked_list, ranked_items, hit_rate, auc = {}, {}, [], []
    all_items = set([i for i in range(num_items)])
    for u in range(num_users):
        neg_items = list(all_items - set(candidates[int(u)]))
        user_ids, item_ids, x, scores = [], [], [], []
        [item_ids.append(i) for i in neg_items]
        [user_ids.append(u) for _ in neg_items]
        x.extend([mnp.array(user_ids)])
        if seq is not None:
            x.append(seq[user_ids, :])
        x.extend([mnp.array(item_ids)])
        test_data_iter = gluon.data.DataLoader(
            gluon.data.ArrayDataset(*x), shuffle=False, last_batch="keep",
            batch_size=1024)
        for index, values in enumerate(test_data_iter):
            x = [gluon.utils.split_and_load(v, devices, even_split=False)
                 for v in values]
            scores.extend([list(net(*t).asnumpy()) for t in zip(*x)])
        scores = [item for sublist in scores for item in sublist]
        item_scores = list(zip(item_ids, scores))
        ranked_list[u] = sorted(item_scores, key=lambda t: t[1], reverse=True)
        ranked_items[u] = [r[0] for r in ranked_list[u]]
        temp = hit_and_auc(ranked_items[u], test_input[u], 50)
        hit_rate.append(temp[0])
        auc.append(temp[1])
    return mnp.mean(mnp.array(hit_rate)), mnp.mean(mnp.array(auc))
```

```{.python .input #neumf-evaluator-2  n=5}
#@tab pytorch
#@save
def evaluate_ranking(net, test_input, seq, candidates, num_users, num_items,
                     devices):
    ranked_list, ranked_items, hit_rate, auc = {}, {}, [], []
    all_items = set([i for i in range(num_items)])
    for u in range(num_users):
        neg_items = list(all_items - set(candidates[int(u)]))
        user_ids, item_ids, scores = [], [], []
        [item_ids.append(i) for i in neg_items]
        [user_ids.append(u) for _ in neg_items]
        x = [torch.tensor(user_ids)]
        if seq is not None:
            x.append(seq[user_ids, :])
        x.extend([torch.tensor(item_ids)])
        test_data_iter = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(*x), shuffle=False,
            batch_size=1024)
        for values in test_data_iter:
            values = [v.to(devices[0]) for v in values]
            # `net` returns a 1-D tensor of logits per batch; ravel
            # ensures we always extend with scalars regardless of whether
            # the model emits shape (B,) or (B, 1).
            scores.extend(net(*values).detach().cpu().numpy().ravel().tolist())
        item_scores = list(zip(item_ids, scores))
        ranked_list[u] = sorted(item_scores, key=lambda t: t[1], reverse=True)
        ranked_items[u] = [r[0] for r in ranked_list[u]]
        temp = hit_and_auc(ranked_items[u], test_input[u], 50)
        hit_rate.append(temp[0])
        auc.append(temp[1])
    return sum(hit_rate) / len(hit_rate), sum(auc) / len(auc)
```

## 训练与评估模型（Training and Evaluating the Model）

训练函数定义如下。我们以成对方式训练模型。

```{.python .input #neumf-training-and-evaluating-the-model-1  n=6}
#@tab mxnet
#@save
def train_ranking(net, train_iter, test_iter, loss, trainer, test_seq_iter,
                  num_users, num_items, num_epochs, devices, evaluator,
                  candidates, eval_step=1):
    timer, hit_rate, auc = d2l.Timer(), 0, 0
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 1],
                            legend=['test hit rate', 'test AUC'])
    for epoch in range(num_epochs):
        metric = d2l.Accumulator(3)
        for i, values in enumerate(train_iter):
            input_data = []
            for v in values:
                input_data.append(gluon.utils.split_and_load(v, devices))
            with autograd.record():
                p_pos = [net(*t) for t in zip(*input_data[:-1])]
                p_neg = [net(*t) for t in zip(*input_data[:-2],
                                              input_data[-1])]
                ls = [loss(p, n) for p, n in zip(p_pos, p_neg)]
            [l.backward(retain_graph=False) for l in ls]
            # Per-batch loss only; accumulating across batches inside `l`
            # turned the printed train-loss into a quadratic sum.
            batch_loss = sum([l.asnumpy() for l in ls]).mean()
            trainer.step(values[0].shape[0])
            metric.add(batch_loss, values[0].shape[0], values[0].size)
            timer.stop()
        with autograd.predict_mode():
            if (epoch + 1) % eval_step == 0:
                hit_rate, auc = evaluator(net, test_iter, test_seq_iter,
                                          candidates, num_users, num_items,
                                          devices)
                animator.add(epoch + 1, (hit_rate, auc))
    print(f'train loss {metric[0] / metric[1]:.3f}, '
          f'test hit rate {float(hit_rate):.3f}, test AUC {float(auc):.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(devices)}')
```

```{.python .input #neumf-training-and-evaluating-the-model-1  n=6}
#@tab pytorch
#@save
def train_ranking(net, train_iter, test_iter, loss, optimizer, test_seq_iter,
                  num_users, num_items, num_epochs, devices, evaluator,
                  candidates, eval_step=1):
    timer, hit_rate, auc = d2l.Timer(), 0, 0
    animator = d2l.Animator(xlabel='epoch', xlim=[1, num_epochs], ylim=[0, 1],
                            legend=['test hit rate', 'test AUC'])
    for epoch in range(num_epochs):
        metric = d2l.Accumulator(3)
        for i, values in enumerate(train_iter):
            input_data = [v.to(devices[0]) for v in values]
            p_pos = net(*input_data[:-1])
            p_neg = net(*input_data[:-2], input_data[-1])
            ls = loss(p_pos, p_neg)
            optimizer.zero_grad()
            ls.backward()
            optimizer.step()
            # Per-batch loss only; accumulating across batches inside `l`
            # turned the printed train-loss into a quadratic sum.
            metric.add(ls.item(), values[0].shape[0], values[0].numel())
            timer.stop()
        with torch.no_grad():
            if (epoch + 1) % eval_step == 0:
                hit_rate, auc = evaluator(net, test_iter, test_seq_iter,
                                          candidates, num_users, num_items,
                                          devices)
                animator.add(epoch + 1, (hit_rate, auc))
    print(f'train loss {metric[0] / metric[1]:.3f}, '
          f'test hit rate {float(hit_rate):.3f}, test AUC {float(auc):.3f}')
    print(f'{metric[2] * num_epochs / timer.sum():.1f} examples/sec '
          f'on {str(devices)}')
```

现在，我们可以加载 MovieLens 100k 数据集（dataset）并训练模型。由于 MovieLens 数据集中只有评分，我们以一些准确率损失为代价，把这些评分二值化为零和一。如果一位用户给一个物品打过分，我们把隐式反馈（implicit feedback）视为一，否则视为零。给一个物品打分的行动可以被当作提供隐式反馈的一种形式。这里，我们以 `seq-aware` 模式划分数据集，其中用户最近交互的物品被留出用于测试。

```{.python .input #neumf-training-and-evaluating-the-model-2  n=11}
#@tab mxnet
batch_size = 1024
df, num_users, num_items = d2l.read_data_ml100k()
train_data, test_data = d2l.split_data_ml100k(df, num_users, num_items,
                                              'seq-aware')
users_train, items_train, ratings_train, candidates = d2l.load_data_ml100k(
    train_data, num_users, num_items, feedback="implicit")
users_test, items_test, ratings_test, test_iter = d2l.load_data_ml100k(
    test_data, num_users, num_items, feedback="implicit")
train_iter = gluon.data.DataLoader(
    PRDataset(users_train, items_train, candidates, num_items,
              test_items=test_iter), batch_size,
    True, last_batch="rollover", num_workers=d2l.get_dataloader_workers())
```

```{.python .input #neumf-training-and-evaluating-the-model-2  n=11}
#@tab pytorch
batch_size = 1024
df, num_users, num_items = d2l.read_data_ml100k()
train_data, test_data = d2l.split_data_ml100k(df, num_users, num_items,
                                              'seq-aware')
users_train, items_train, ratings_train, candidates = d2l.load_data_ml100k(
    train_data, num_users, num_items, feedback="implicit")
users_test, items_test, ratings_test, test_iter = d2l.load_data_ml100k(
    test_data, num_users, num_items, feedback="implicit")
train_iter = torch.utils.data.DataLoader(
    PRDataset(users_train, items_train, candidates, num_items,
              test_items=test_iter), batch_size,
    True, num_workers=d2l.get_dataloader_workers())
```

然后我们创建并初始化模型。我们使用隐藏大小恒为 10 的三层 MLP。

```{.python .input #neumf-training-and-evaluating-the-model-3  n=8}
#@tab mxnet
devices = d2l.try_all_gpus()
net = NeuMF(10, num_users, num_items, nums_hiddens=[10, 10, 10])
# Xavier gives the GMF and MLP branches comparable initial activation scales.
# The model returns raw scores; BPR applies a sigmoid to their difference.
net.initialize(device=devices, force_reinit=True, init=mx.init.Xavier())
```

```{.python .input #neumf-training-and-evaluating-the-model-3  n=8}
#@tab pytorch
devices = d2l.try_all_gpus()
net = NeuMF(10, num_users, num_items, nums_hiddens=[10, 10, 10])
def init_weights(m):
    if type(m) == nn.Linear or type(m) == nn.Embedding:
        nn.init.normal_(m.weight, std=0.01)
net.apply(init_weights)
net = net.to(devices[0])
```

下面的代码训练模型。

```{.python .input #neumf-training-and-evaluating-the-model-4  n=12}
#@tab mxnet
lr, num_epochs, wd, optimizer = 0.01, 10, 1e-5, 'adam'
loss = d2l.BPRLoss()
trainer = gluon.Trainer(net.collect_params(), optimizer,
                        {"learning_rate": lr, 'wd': wd})
train_ranking(net, train_iter, test_iter, loss, trainer, None, num_users,
              num_items, num_epochs, devices, evaluate_ranking, candidates,
              eval_step=5)
```

```{.python .input #neumf-training-and-evaluating-the-model-4  n=12}
#@tab pytorch
lr, num_epochs, wd = 0.01, 10, 1e-5
loss = d2l.BPRLoss()
optimizer = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
train_ranking(net, train_iter, test_iter, loss, optimizer, None, num_users,
              num_items, num_epochs, devices, evaluate_ranking, candidates)
```

## 小结

* NeuMF 把坐标潜因子交互与从拼接的用户与物品嵌入计算出的非线性特征结合起来。
* 两个分支使用分开的嵌入，并且只在预测层连接。

## 练习

1. 用每个候选物品的训练交互次数给它打分，对每位用户使用相同的分数，并通过把它包装进一个前向传播忽略
   用户的模块，用 `evaluate_ranking` 评估这一流行度排序。把它的命中率与 AUC 与 NeuMF 的一起报告。NeuMF 高于 0.5 的 AUC 中，有多少
   仅由流行度解释？
1. 证明单独的 GMF 分支，在读出 $\mathbf h$ 下，计算
   $\mathbf p_u^\top\operatorname{diag}(\mathbf h)\,\mathbf q_i$，因此
   恰好表示带 $k$ 个因子的点积模型的分数。
   然后证明如果 MLP 分支没有激活函数，它对分数的
   贡献具有形式 $f(u)+g(i)$，并且 $f(u)$
   从 BPR 使用的每一个分数差中消去。MLP
   分支需要什么才能对用户与物品之间的交互建模？
1. 用 `HingeLossbRec` 代替 `BPRLoss` 训练 NeuMF，保持其他
   设置，并报告命中率与 AUC。在训练结束时，测量
   铰链损失为零的训练三元组比例，并解释
   该比例对剩余轮次收到的梯度意味着什么。
1. 用 `num_factors=10` 与上面的优化器设置，分别训练单独的 GMF 分支、单独的 MLP 分支与 NeuMF，并报告每一个的命中率
   与 AUC。统计每个模型的参数。NeuMF 的哪一部分
   持有其大多数参数，并且消融是否表明 MLP
   分支增加准确率？
1. `evaluate_ranking` 把扣留物品对所有未观测物品排序。
   :cite:`He.Liao.Zhang.ea.2017` 的评估改为把它对
   100 个采样的未观测物品排序。实现采样协议，并在两种协议下报告 NeuMF 以及第一题流行度排序在截止 10 处的
   命中率。两个模型的次序是否改变？解释为什么在采样候选上计算的度量不必
   保持同一度量在完整候选集上的次序。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/403)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/403)
:end_tab:

<!-- slides -->

::: {.slide title="神经矩阵分解（Neural Matrix Factorization）"}
**NeuMF**（He 等人，2017）—— 带隐式反馈的神经协同
过滤。两条并行通路
馈入一次预测：

- **GMF**（广义矩阵分解）—— 用户与物品嵌入的逐元素
  乘积。“线性”通路。
- **MLP** —— 用户与物品嵌入的拼接，馈入
  全连接 MLP。“非线性”通路。

拼接两条通路的输出并投影到
标量分数。用 BPR 损失 + 采样负例训练。

$$\mathcal{L}_{BPR} = -\sum_{(u,i,j)}
\log \sigma(\hat y_{ui} - \hat y_{uj}), \quad j \notin I_u^+.$$

本套幻灯片汇集：NeuMF 模型 + 带负采样的定制数据集 + 留一排序评估器
（Hit@50、AUC）—— 推荐系统评估的经典。
:::

::: {.slide title="GMF 与 MLP 提供互补的特征映射（GMF and MLP provide complementary feature maps）"}
每一侧两张嵌入表（一张用于 GMF，一张用于 MLP）；
一侧逐元素乘积，另一侧拼接→MLP；
最终拼接 → 线性原始分数：

![NeuMF 架构：GMF 与 MLP 通路在给用户–物品对打分之前被融合。](../img/rec-neumf.svg)
:::

::: {.slide title="GMF 与 MLP 特征映射（续）（GMF and MLP feature maps (cont.)）"}
实现为每个分支与每一侧保留一张嵌入表：

@neumf-model-implementation
:::

::: {.slide title="未观测物品是采样比较，而不是不喜欢（Unobserved items are sampled comparisons, not dislikes）"}
每个训练实例：一个（用户，正物品）加上采样负例，由数据集即时抽取：

@neumf-customized-dataset-with-negative-sampling
:::

::: {.slide title="Hit@50 与 AUC（Hit@50 and AUC）"}
标准排序度量：

- **Hit@50** —— 扣留正例是否落入前
  50 个推荐？
- **AUC** —— 扣留正例是否排在
  未观测物品之上？这是成对排序视角，而不是
  校准评分度量。

$$\textrm{Hit@}K = \mathbf{1}\{\textrm{rank}(i^+) \le K\}.$$

@neumf-evaluator-1
:::

::: {.slide title="Hit@50 与 AUC（续）（Hit@50 and AUC (cont.)）"}
`evaluate_ranking` 给每位用户的候选物品排序，并对两个度量取平均：

@neumf-evaluator-2
:::

::: {.slide title="训练与评估使用不同的候选角色（Training and evaluation use different candidate roles）"}
BPR 损失 + Adam：每次更新把正物品的分数抬到采样负例之上：

@neumf-training-and-evaluating-the-model-1
:::

::: {.slide title="按时间扣留提出前瞻性问题（Chronological holdout asks a prospective question）"}
把 MovieLens 评分二值化为隐式反馈，然后扣留
每位用户最近的交互，用于留一排序：

@neumf-training-and-evaluating-the-model-2
:::

::: {.slide title="分开的分支嵌入独立专门化（Separate branch embeddings specialize independently）"}
模型使用分开的 GMF 与 MLP 嵌入。Xavier 初始化使
两个分支处于可比的初始尺度：

@neumf-training-and-evaluating-the-model-3
:::

::: {.slide title="度量依赖于评估候选集（Metrics depend on the evaluation candidate set）"}
::: {.cols .vc}
::: {.col}
最终打印应当被读作排序质量：更高的
Hit@50 与 AUC 意味着扣留物品被放在更多
未观测候选之上。它们不是评分预测度量：

@-neumf-training-and-evaluating-the-model-4
:::

::: {.col .fig}
@!neumf-training-and-evaluating-the-model-4
:::
:::
:::

::: {.slide title="NeuMF 从两个交互映射学习分数（NeuMF learns a score from two interaction maps）"}
- NeuMF = GMF（逐元素乘积）+ MLP（拼接）→
  融合分数。
- 用 BPR + 负采样进行隐式反馈训练。
- Hit@50 / AUC 匹配排序行为；当零大多意味着“未观测”、而不是显式不喜欢时，RMSE 是糟糕的目标。
- “如何组合 MF 与 MLP”的标准参照；
  在概念上把它与诸如
  DeepFM 与 AutoInt 这样的 CTR 架构分开，后者给特征丰富的曝光打分。
:::
