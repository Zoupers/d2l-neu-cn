# 推荐系统的个性化排序（Personalized Ranking for Recommender Systems）

显式评分模型只从带有已记录分数的用户–物品对学习。
隐式反馈（implicit feedback）数据提出一个不同的问题。一次已观测的点击或购买
是交互的证据，但一个未观测对可能表示不喜欢、缺少
曝光，或一次未来交互。因此，把这类对称为
*未观测物品*（unobserved item）比称为负例更安全。把它们采样为负例的训练过程
正在作出一个显式的建模假定。

排序目标在它们比较的单位上不同。**逐点**（pointwise）目标
一次拟合一个用户–物品分数或标签。**成对**（pairwise）目标要求，
对给定用户，一个已观测物品获得比一个采样的
未观测物品更高的分数。**列表**（listwise）目标在候选列表上操作，并且可能
近似诸如归一化折损累计增益（normalized discounted cumulative gain, NDCG）这样的排序度量。成对目标直接与局部排序约束对齐，并且
比大多数列表替代更便宜，但它们本身并不能
识别哪些未观测物品是真正的负例。本节展开
贝叶斯个性化排序（Bayesian personalized ranking, BPR）与铰链目标。

## 贝叶斯个性化排序损失及其实现（Bayesian Personalized Ranking Loss and its Implementation）

贝叶斯个性化排序（BPR）
:cite:`Rendle.Freudenthaler.Gantner.ea.2009` 从最大后验（maximum a posteriori）模型导出一个成对目标。训练三元组 $(u,i,j)$ 断言用户 $u$
偏好已观测物品 $i$ 胜过采样的未观测物品 $j$。

令 $D$ 表示这类三元组的集合。后验（posterior）分解为
成对似然与参数先验（prior），

$$
p(\Theta \mid >_u )  \propto  p(>_u \mid \Theta) p(\Theta)
$$

这里 $\Theta$ 包含推荐器参数，并且 $>_u$ 表示用户 $u$ 的潜
排序。对每一个已观测排序约束使用 logistic 似然，对数后验是

$$
\begin{aligned}
\textrm{BPR-OPT} : &= \ln p(\Theta \mid >_u) \\
         & \propto \ln p(>_u \mid \Theta) p(\Theta) \\
         &= \ln \prod_{(u, i, j) \in D} \sigma(\hat{y}_{ui} - \hat{y}_{uj}) p(\Theta) \\
         &= \sum_{(u, i, j) \in D} \ln \sigma(\hat{y}_{ui} - \hat{y}_{uj}) + \ln p(\Theta) \\
         &= \sum_{(u, i, j) \in D} \ln \sigma(\hat{y}_{ui} - \hat{y}_{uj}) - \lambda_\Theta \|\Theta \|^2
\end{aligned}
$$


这里 $I_u^+$ 是已观测正物品的集合，$I$ 是物品目录，
并且 $j$ 从 $I\setminus I_u^+$ 采样。分数 $\hat y_{ui}$ 与
$\hat y_{uj}$ 来自任何可微推荐器。我们使用均值为零、
各向同性的高斯先验（Gaussian prior），精度为 $2\lambda_\Theta$，等价于
$p(\Theta)\propto\exp(-\lambda_\Theta\|\Theta\|^2)$。如果
$\lambda_\Theta$ 改为表示先验方差，正则化
系数就会是它的倒数，相差因子 $1/2$。

![BPR 对同一用户 $u$ 比较已观测物品 $i$ 与采样的未观测物品 $j$。分数差 $\hat y_{ui}-\hat y_{uj}$ 进入 logistic 成对损失；该比较是一种采样假定，而不是对 $j$ 的已观测不喜欢。](../img/rec-ranking.svg)

:begin_tab:`mxnet`
我们将实现基类 `mxnet.gluon.loss.Loss` 并覆盖 `forward` 方法，以构造贝叶斯个性化排序损失。我们从导入 Loss 类与 np 模块开始。
:end_tab:

:begin_tab:`pytorch`
我们将子类化 `nn.Module`，并在其 `forward` 方法中实现 BPR 损失。
:end_tab:

```{.python .input #ranking-bayesian-personalized-ranking-loss-and-its-implementation-1  n=5}
#@tab mxnet
from mxnet import gluon, np, npx
npx.set_np()
```

```{.python .input #ranking-bayesian-personalized-ranking-loss-and-its-implementation-1  n=5}
#@tab pytorch
import torch
from torch import nn
```

BPR 损失的实现如下。

```{.python .input #ranking-bayesian-personalized-ranking-loss-and-its-implementation-2  n=2}
#@tab mxnet
#@save
class BPRLoss(gluon.loss.Loss):
    def __init__(self, weight=None, batch_axis=0, **kwargs):
        super(BPRLoss, self).__init__(weight=None, batch_axis=0, **kwargs)

    def forward(self, positive, negative):
        distances = positive - negative
        loss = - np.sum(np.log(npx.sigmoid(distances)), 0, keepdims=True)
        return loss
```

```{.python .input #ranking-bayesian-personalized-ranking-loss-and-its-implementation-2  n=2}
#@tab pytorch
#@save
class BPRLoss(nn.Module):
    def __init__(self):
        super(BPRLoss, self).__init__()

    def forward(self, positive, negative):
        distances = positive - negative
        loss = -torch.sum(torch.log(torch.sigmoid(distances)), dim=0,
                          keepdim=True)
        return loss
```

## 铰链损失及其实现（Hinge Loss and its Implementation）

用于排序的铰链损失（hinge loss）与分类器（例如 SVM）中常用的标准铰链损失形式不同。推荐系统（recommender system）中用于排序的损失具有如下形式。

$$
 \sum_{(u, i, j) \in D} \max( m - \hat{y}_{ui} + \hat{y}_{uj}, 0)
$$

其中 $m>0$ 是所需的分数间隔。对每一个采样三元组，一旦已观测物品的分数至少超过采样未观测物品的分数
$m$，损失就为零。与 BPR 一样，这是由采样
过程诱导的约束，而不是未观测物品被不喜欢的证据。

```{.python .input #ranking-hinge-loss-and-its-implementation  n=3}
#@tab mxnet
#@save
class HingeLossbRec(gluon.loss.Loss):
    def __init__(self, weight=None, batch_axis=0, **kwargs):
        super(HingeLossbRec, self).__init__(weight=None, batch_axis=0,
                                            **kwargs)

    def forward(self, positive, negative, margin=1):
        distances = positive - negative
        loss = np.sum(np.maximum(- distances + margin, 0))
        return loss
```

```{.python .input #ranking-hinge-loss-and-its-implementation  n=3}
#@tab pytorch
#@save
class HingeLossbRec(nn.Module):
    def __init__(self):
        super(HingeLossbRec, self).__init__()

    def forward(self, positive, negative, margin=1):
        distances = positive - negative
        loss = torch.sum(torch.clamp(-distances + margin, min=0))
        return loss
```

两种损失表达相同的排序目标，但它们有不同的梯度。
BPR 是光滑的，并且继续奖励更大的分数间隔；铰链损失有
固定间隔，并且一旦该间隔被满足，梯度就为零。

## 小结

- 逐点、成对与列表目标比较不同的单位：一个
  物品、一个有序对，或一个候选列表。
- BPR 与铰链损失用不同的梯度行为编码成对顺序约束。二者都不会把未观测物品变成已核实的负例。

## 练习

1. 对分数差
   $d=\hat y_{ui}-\hat y_{uj}$ 求 BPR 与铰链损失的导数。比较它们在 $d\to-\infty$、在
   $d=0$，以及在铰链间隔被满足之后的梯度。
2. `BPRLoss` 取 sigmoid 的对数。对
   $d\in\{-10, -50, -90, -100, -120\}$，用 32 位浮点数求值损失及其
   对 $d$ 的梯度，并找出每一个何时不再
   有限或正确。用恒等式
   $-\ln\sigma(d)=\ln(1+e^{-d})$ 重写损失，把它稳定地求值为 $-d$ 的 softplus，
   并检查两种版本在中等 $d$ 上一致。
3. 对一位用户，令 $I^+$ 为已观测物品，$I^-$ 为未观测
   物品，并把 AUC 定义为满足 $\hat y_{ui}>\hat y_{uj}$ 的对
   $(i,j)\in I^+\times I^-$ 的比例。证明对每一个 $d$ 有
   $\mathbf 1\{d\le 0\}\le-\log_2\sigma(d)$。由此得出：对所有这类对求和并除以 $|I^+|\,|I^-|\ln 2$ 的
   BPR 损失是 $1-\textrm{AUC}$ 的上界。对哪些分数差该
   界是紧的？
4. 假定未观测物品被均匀采样，或按物品
   流行度成比例采样。写出每种提议所优化的期望。哪一种提议
   更可能采样一个已曝光但被跳过的物品，并且哪一种需要
   重要性权重来估计均匀物品目标？
5. 构造一条用户历史，其中被扣留的正例被采样为
   训练负例。解释这一标签矛盾如何影响 BPR，以及
   严格的训练/验证/测试协议如何能避免在模型拟合期间查阅测试标识。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/402)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/402)
:end_tab:

<!-- slides -->

::: {.slide title="个性化排序（Personalized Ranking）"}
大多数真实世界的推荐数据是**隐式**的 ——
点击、观看、购买。没有显式评分，
并且未观测的（用户，物品）对是
“不喜欢”与“尚未看到”的*混合*。对 0/1
目标的 MSE 是错误的。

更好的表述：**个性化排序** —— 给定一个
已观测正例（用户，$i$），模型应当把 $i$
排在采样的未观测物品*之上*。把每一个未观测
对当作字面上的负目标，通常与
排序不对齐，因为曝光是非随机缺失的。

为此有两种成对损失：

- **BPR**（贝叶斯个性化排序，Rendle 等人，2009）——
  分数间隔的对数 sigmoid：
  对采样负例 $j$ 的 $-\log \sigma(\hat r_{ui} - \hat r_{uj})$。
- **铰链** —— 最大间隔变体：
  $\max(0, m - (\hat r_{ui} - \hat r_{uj}))$。

二者都把隐式反馈变成成对比较；
模型学会把正例放在负例之上。
:::

::: {.slide title="训练三元组（Training triples）"}
对每位用户 $u$，令 $I_u^+$ 为已观测正例
（点击、观看、购买），并从物品目录采样负例
$j \notin I_u^+$。训练样本是
三元组：

$$D = \{(u,i,j): i\in I_u^+,\, j\notin I_u^+\}.$$

模型从不需要绝对评分目标。它只需要
分数间隔

$$\Delta_{uij} = \hat r_{ui} - \hat r_{uj}.$$

大的正间隔意味着正物品排在采样
负例之上。采样负例是训练对照，而不是
用户会不喜欢该物品的证明。
:::

::: {.slide title="BPR 损失（BPR loss）"}
每个正例 $(u, i)$ 采样负例 $j$；损失是
分数间隔的对数 sigmoid：

@ranking-bayesian-personalized-ranking-loss-and-its-implementation-1

. . .

@ranking-bayesian-personalized-ranking-loss-and-its-implementation-2
:::

::: {.slide title="铰链损失（Hinge loss）"}
硬间隔替代 —— 等价于分数差上的最大间隔
分类器：

@ranking-hinge-loss-and-its-implementation
:::

::: {.slide title="BPR 与铰链（BPR vs hinge）"}
两种损失都奖励正间隔，但它们的梯度行为
不同：

$$\ell_\textrm{BPR}(\Delta) = -\log \sigma(\Delta), \qquad
  \ell_\textrm{hinge}(\Delta) = \max(0, m-\Delta).$$

- BPR 对每一个采样对保持光滑、非零的梯度。
- 铰链一旦间隔被满足就停止更新。
- 最重要的实现选择往往是负
  采样器，而不是损失的代数形式。
:::

::: {.slide title="成对目标编码不同的间隔行为（Pairwise objectives encode different margin behavior）"}
- 个性化排序把隐式反馈变成
  成对比较任务。
- BPR：（正 − 负）分数间隔的对数 sigmoid。柔软、可微，是最常用的选择。
- 铰链：硬间隔；在非常
  不平衡的数据上有时更好。
- 负采样是使任一种损失在大型物品目录上可处理的实现手段。
:::
