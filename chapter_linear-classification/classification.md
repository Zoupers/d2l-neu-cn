```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 衡量分类器（Measuring Classifiers）
:label:`sec_classification`

我们的 Fashion-MNIST softmax 回归（softmax regression）模型（model）把大约 $83\%$ 的验证（validation）图像正确分类（classification）。更高的准确率（accuracy）是否总意味着更好的分类器？只有当每个类别（class）都同等重要，并且每一种错误（error）的代价（cost）完全相同时，才是如此。在真实部署（deployment）中，三种日常情形会打破这种对称：

1. **类别不平衡（class imbalance）：**当所关心的正类（positive class）很稀少时（比方说 $1\%$ 的患者患有某种疾病，或 $0.1\%$ 的交易是欺诈），一个总是预测（prediction）多数类（majority class）的无用分类器，准确率可以达到 $99\%$ 或 $99.9\%$，却一个正例也抓不到。
2. **不对称的错误代价（asymmetric error costs）：**漏诊一种危及生命的疾病（假阴性（false negative）），代价远高于安排一次复查（假阳性（false positive））。
3. **由概率（probability）驱动的决策（decision）：**下游决策规则直接作用在数值形式的预测概率 $\hat{\mathbf{y}}$ 上；这些概率只有在分类器经过*校准*（calibration）时才可信。

在本节中，我们为这三种情形建立指标（metric）与诊断（diagnostic）：*精确率*（precision）与*召回率*（recall）、*代价敏感决策阈值*（cost-sensitive decision threshold）、*可靠性图*（reliability diagram）与*期望校准误差*（expected calibration error, ECE），以及事后（post-hoc）的*温度缩放*（temperature scaling）。

```{.python .input #classification-the-base-classification-model}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #classification-the-base-classification-model}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #classification-the-base-classification-model}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #classification-the-base-classification-model}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

## 准确率的局限（The Limits of Accuracy）
:label:`subsec_beyond-accuracy`


### 类别不平衡（Class Imbalance）

假设我们为 $100{,}000$ 人筛查一种流行率（prevalence）为 $1\%$ 的疾病（$1{,}000$ 名患者，$99{,}000$ 名健康人）。一条忽略一切检测结果、始终预测*健康*的平凡规则，准确率达到 $99\%$，却一个患者也发现不了。现在把它与一项真实的筛查检测相比较：该项检测能发现 $90\%$ 的患者，同时把 $5\%$ 的健康人误标为患病：

| | 患病（阳性） | 健康（阴性） |
|:--|--:|--:|
| **预测为患病** | $900$（TP） | $4{,}950$（FP） |
| **预测为健康** | $100$（FN） | $94{,}050$（TN） |

在这个 $2 \times 2$ 的二元混淆矩阵（binary confusion matrix）中，四个格子分别是*真阳性*（true positive, TP）（$\textrm{TP} = 900$）、*假阳性*（$\textrm{FP} = 4{,}950$）、*假阴性*（$\textrm{FN} = 100$）和*真阴性*（true negative, TN）（$\textrm{TN} = 94{,}050$）。把对角线加起来，得到 $94{,}950 / 100{,}000 = 95\%$ 的准确率，因此原始准确率把无用的“始终健康”规则（$99\%$）排在一项能救命的检测（$95\%$）之前。

为了专门评估正类上的表现，我们配上一对比率：*召回率*（或称灵敏度（sensitivity）/ 真阳性率（true-positive rate, TPR））是被捕获的真阳性所占的比例，*精确率*（或称阳性预测值（positive predictive value, PPV））是阳性标记中真正为阳性的比例：

$$\textrm{recall} = \frac{\textrm{TP}}{\textrm{TP} + \textrm{FN}}, \qquad \textrm{precision} = \frac{\textrm{TP}}{\textrm{TP} + \textrm{FP}}.$$

沿第一列往下读，得到 $\textrm{recall} = 900 / 1{,}000 = 0.90$（“始终健康”则为 $0$）。沿第一行读过去，得到 $\textrm{precision} = 900 / 5{,}850 \approx 0.15$：被标记的人里只有 $15\%$ 真正患病，因为庞大的健康多数里 $5\%$ 的假警报（$4{,}950$）在数量上超过了 $900$ 个真阳性（这正是 :numref:`subsec_probability_hiv_app` 中的贝叶斯定理（Bayes' theorem）效应）。在两阶段临床筛查中，$90\%$ 的召回率配上 $15\%$ 的精确率是理想的：廉价的初检几乎抓住每一位患者，并且只把 $5{,}850$ 名被标记者送去做确诊性复查。

让我们把这项检测固有的召回率（$0.90$）和误报率（false-alarm rate）（$0.05$）固定，同时把疾病流行率扫过 $\{0.1\%, 1\%, 10\%, 50\%\}$：

```{.python .input #classification-beyond-accuracy}
recall, false_alarms = 0.9, 0.05  # Properties of the test
for prevalence in [0.001, 0.01, 0.1, 0.5]:
    tp, fp = recall * prevalence, false_alarms * (1 - prevalence)
    accuracy = tp + (1 - false_alarms) * (1 - prevalence)
    print(f'{prevalence:5.1%} sick: accuracy {accuracy:.3f}, '
          f'recall {recall:.2f}, precision {tp / (tp + fp):.3f}')
```

注意什么在变、什么保持不变：召回率与误报率只是*分类器本身*的性质，而精确率强烈依赖于*总体流行率*。

### 不对称代价（Asymmetric Costs）

假设漏掉一名患者的代价是 $\kappa_{\textrm{FN}} = 100$，而一次假警报的代价是 $\kappa_{\textrm{FP}} = 1$（正确判断的代价为 $0$）。按这些惩罚加权，“始终健康”规则的期望代价为每人 $100 \times 1{,}000 / 100{,}000 = 1.00$，而我们的筛查检测为每人 $(100 \times 100 + 1 \times 4{,}950) / 100{,}000 \approx 0.15$，大约只有前者的七分之一。

更一般地，若分类器对一个人估计概率 $p = P(\textrm{sick} \mid \mathbf{x})$，则预测*健康*的期望代价是 $p\,\kappa_{\textrm{FN}}$，预测*患病*的期望代价是 $(1 - p)\,\kappa_{\textrm{FP}}$。只要下面的条件成立，预测*患病*就使期望代价最小：

$$p \, \kappa_\textrm{FN} > (1 - p)\, \kappa_\textrm{FP}, \quad \textrm{that is,} \quad p > \frac{\kappa_\textrm{FP}}{\kappa_\textrm{FP} + \kappa_\textrm{FN}}.$$
:eqlabel:`eq_cost-threshold`

代价相等（$\kappa_{\textrm{FN}} = \kappa_{\textrm{FP}}$）时，就恢复熟悉的 $1/2$ 阈值（argmax 分类（argmax classification））。然而当 $\kappa_{\textrm{FN}} = 100$ 且 $\kappa_{\textrm{FP}} = 1$ 时，最优阈值降到 $1/101 \approx 0.01$：即便预测风险只有 $2\%$，也应当把该患者标记出来。降低阈值会提高召回率，同时牺牲精确率（当代价并未指明时，实践者常用精确率与召回率的调和平均（harmonic mean），即 *F1 分数*（F1 score）$= 2\,\textrm{precision}\cdot\textrm{recall}/(\textrm{precision} + \textrm{recall})$，来概括这一权衡，或者用受试者工作特征（receiver operating characteristic, ROC）曲线与精确率–召回率曲线（precision–recall curve）扫过全部阈值；见练习 :exref:`ex_classification-roc-curves` 与 :exref:`ex_classification-auc-ranking-probability`）。

## 校准（Calibration）

### 可靠性图（Reliability Diagrams）

像 :eqref:`eq_cost-threshold` 这样的代价敏感决策规则直接作用在 $p$ 的数值上，因此它们依赖分类器是*已校准*的：在分类器所预测的置信度（confidence）满足 $\hat{p} \approx 0.80$ 的全部样本（example）中，大约 $80\%$ 应当确实正确。

在 $q$ 个类别的问题中，我们检查最高类校准（top-class calibration）：记录每个验证预测的*置信度* $\hat{p}^{(i)} = \max_j \hat{y}^{(i)}_j$ 与正确性指示（correctness indicator）$c^{(i)} = \mathbf{1}(\operatorname{argmax}_j \hat{y}^{(i)}_j = y^{(i)})$，把样本划入置信度分箱（bin）$[0, 0.1), [0.1, 0.2), \ldots, [0.9, 1.0]$，再把每个分箱的平均置信度 $\bar{p}_b$ 与其经验准确率（empirical accuracy）$a_b$ 相比较。把 $a_b$ 对 $\bar{p}_b$ 作图，就得到*可靠性图*（完美校准的模型落在对角线 $a_b = \bar{p}_b$ 上），二者按样本加权的平均差距定义了*期望校准误差*：

$$\textrm{ECE} = \sum_b \frac{n_b}{n} \left| a_b - \bar{p}_b \right|.$$

让我们在 Fashion-MNIST 上训练（training）简洁实现中的 `SoftmaxRegression` 模型，收集它的验证 logit `O` 与标签（label）`y`，并计算逐分箱的可靠性统计、ECE 与可靠性图：

```{.python .input #classification-calibration-1}
data = d2l.FashionMNIST(batch_size=256)
model = d2l.SoftmaxRegression(num_outputs=10, lr=0.1)
trainer = d2l.Trainer(max_epochs=10)
trainer.board.display = False
trainer.fit(model, data)
O, y = [], []
for X, Y in data.val_dataloader():
    O.append(d2l.numpy(model(X)))
    y.append(d2l.numpy(Y))
O, y = np.concatenate(O), np.concatenate(y)
print(f'validation accuracy {(O.argmax(axis=1) == y).mean():.3f}')
```

为了计算每个预测的置信度，我们在 NumPy 中对 logit 施加数值上做过平移的
softmax（:numref:`sec_softmax_scratch`），并取每一行的最大概率。

```{.python .input #classification-calibration-2}
def softmax(O):
    """Row-wise softmax of a NumPy array of logits."""
    E = np.exp(O - O.max(axis=1, keepdims=True))
    return E / E.sum(axis=1, keepdims=True)

conf = softmax(O).max(axis=1)  # Confidence of each prediction
correct = (O.argmax(axis=1) == y).astype(float)
```

接下来，`reliability(conf, correct, num_bins=10)` 借助 `np.bincount`，把验证预测分成十个等宽的置信度分箱，返回各分箱的样本数 `n`、平均置信度 `mean_conf`、经验准确率 `acc`，以及按样本加权的 `ece`：

```{.python .input #softmax-regression-concise-calibration-2}
def reliability(conf, correct, num_bins=10):
    """Count, mean confidence, and accuracy per confidence bin; the ECE."""
    bins = np.minimum((conf * num_bins).astype(int), num_bins - 1)
    n = np.bincount(bins, minlength=num_bins)
    mean_conf = np.bincount(bins, conf, num_bins) / np.maximum(n, 1)
    acc = np.bincount(bins, correct, num_bins) / np.maximum(n, 1)
    return n, mean_conf, acc, np.sum(n * np.abs(acc - mean_conf)) / len(conf)

n, mean_conf, acc, ece = reliability(conf, correct)
for b in np.flatnonzero(n):
    print(f'confidence {b / 10:.1f} to {(b + 1) / 10:.1f}: {n[b]:4d} '
          f'predictions, mean {mean_conf[b]:.3f}, accuracy {acc[b]:.3f}')
print(f'ECE: {ece:.3f}')
```

只保留至少有 $100$ 个预测、因而样本充足的分箱（`used = n >= 100`），以免噪声很大的小样本比率扭曲曲线，然后把 `acc[used]` 对 `mean_conf[used]` 作图，并附上理想的 $y = x$ 对角线：

```{.python .input #softmax-regression-concise-calibration-3}
used = n >= 100  # Fewer predictions give too noisy an accuracy
d2l.plot([mean_conf[used], [0, 1]], [acc[used], [0, 1]], 'mean confidence',
         'accuracy', legend=['softmax regression', 'calibrated'],
         fmts=('o-', 'k:'), figsize=(3.5, 3.5))
```

在所有样本充足的分箱（$n_b \geq 100$）上，经验准确率与平均置信度的差距都在八个百分点以内，并且略*高于*对角线（平均置信度 $\sim 81\%$，准确率 $\sim 83\%$，ECE 低于 $0.03$）。深层的过度参数化（overparameterized）网络（network）常常变得严重过度自信（overconfident）；与此不同，Fashion-MNIST 上的浅层 softmax 回归已经校准得很好（略微自信不足（underconfident））。

### 温度缩放（Temperature Scaling）

当可靠性图揭示出校准不良（miscalibration）时，温度缩放 :cite:`Guo.Pleiss.Sun.Weinberger.2017` 提供一个单参数（parameter）的事后修正：保持已经训练好的权重（weight）不变，把 logit 除以标量（scalar）温度 $T > 0$（:numref:`sec_softmax`），并拟合 $T$，使留出（held-out）验证划分上的交叉熵（cross-entropy）最小。因为除以 $T > 0$ 不改变 logit 的次序，温度缩放从不改动任何一个类别预测，也不改变准确率；它只重新标定置信度（$T > 1$ 抑制过度自信；$T < 1$ 则让自信不足的预测变得更尖锐）。让我们在 Fashion-MNIST 验证集的前一半上拟合 $T$，并在后一半上检查 ECE：

```{.python .input #classification-temperature-scaling}
def nll(O, y, T):
    """Mean cross-entropy of softmax(O / T), computed from the logits."""
    Z = O / T
    m = Z.max(axis=1)
    lse = m + np.log(np.exp(Z - m[:, None]).sum(axis=1))
    return np.mean(lse - Z[np.arange(len(y)), y])

half = len(y) // 2
Ts = np.linspace(0.5, 2, 151)
T = Ts[np.argmin([nll(O[:half], y[:half], t) for t in Ts])]
ece = lambda Z: reliability(softmax(Z).max(axis=1), correct[half:])[3]
print(f'T = {T:.2f}; ECE on the second half: {ece(O[half:]):.3f} before, '
      f'{ece(O[half:] / T):.3f} after scaling')
```

与那条略微自信不足的可靠性曲线一致，拟合得到的温度略低于 $1$（$T \approx 0.9$），使本已极小的 ECE 基本上保持不变。

## 小结

原始准确率只有在类别平衡、且所有错误的代价都相同时，才是够用的评价指标。当正例稀少时，真阴性主导了总体准确率，因此我们把阳性检出拆成*召回率*（$\textrm{TP}/(\textrm{TP}+\textrm{FN})$，分类器的固有性质）与*精确率*（$\textrm{TP}/(\textrm{TP}+\textrm{FP})$，它经由贝叶斯定理随总体流行率缩放）。当假阴性与假阳性承担不相等的代价 $\kappa_{\textrm{FN}}$ 与 $\kappa_{\textrm{FP}}$ 时，只要 $p > \kappa_{\textrm{FP}}/(\kappa_{\textrm{FP}} + \kappa_{\textrm{FN}})$ 就预测为阳性，期望代价达到最小；这条规则依赖预测概率是已校准的。可靠性图与期望校准误差用来审核这种一致性，而在留出数据上拟合单个事后温度 $T > 0$，可以在不改变准确率的前提下重新标定置信度。

## 练习

1. **最优决策与拒绝（rejection）。** 在一个多类别（multiclass）问题中，设
   $\kappa_{ij}$ 为预测类别 $i$、而真实类别是
   $j$ 时的代价，并设 $p(j \mid x)$ 为类别
   $j$ 在给定输入（input）$x$ 时的概率。
    1. 写出预测 $i$ 的期望代价，用这些代价与
       $p(j \mid x)$ 表示，并陈述选出最优 $i$ 的规则。
       核验它在两个类别时退化为 :eqref:`eq_cost-threshold`。
    1. 设猜对的代价为 $0$，猜错的代价为 $\lambda_s$，
       并允许分类器不以猜测，而以固定代价 $\lambda_r < \lambda_s$ *弃权*（abstain）。
       推导最高类概率上的阈值：超过该阈值时，猜测优于弃权。
    1. 在医学诊断中，相对于误诊，转诊专科医生是便宜的，
       例如 $\lambda_r/\lambda_s = 0.05$。计算该
       阈值，并说明分类器面对置信度为 $0.9$ 的预测时应当怎么做。然后描述一种情形：向医生报告完整
       分布（distribution）$p(y \mid x)$，比猜测或弃权都更有帮助。

    *改编自 Kevin Murphy，
    [Probabilistic Machine Learning: An Introduction](https://probml.github.io/pml-book/book1.html)，
    练习 5.1。*

1. **类别加权损失（class-weighted loss）。** 在
   :numref:`subsec_beyond-accuracy` 的筛查例子里，漏掉一名患者的代价远
   高于一次假警报。给每个类别 $j$ 一个权重 $w_j > 0$，并在类别加权的平均损失上训练
   $f$：

   $$\frac{1}{n} \sum_{i=1}^n w_{y^{(i)}}\, l\big(f(\mathbf{x}^{(i)}), y^{(i)}\big),$$

   其中 $l$ 是交叉熵损失，$y^{(i)}$ 是
   样本 $i$ 的类别，因此类别 $j$ 的每一个样本都按 $w_j$ 次计数。
    1. 设训练样本按类别先验（class prior）$p(y)$ 与
       类条件密度（class-conditional density）$p(\mathbf{x} \mid y)$ 抽取。证明：期望的类别加权损失正比于如下分布下的期望
       未加权损失：类条件与原来相同，类别先验正比于 $w_y\, p(y)$。
       指出应当对训练数据、而不是对损失做何种改变，才能得到同样的效果。
    1. 固定一个输入 $\mathbf{x}$，其类别概率为
       $p(j \mid \mathbf{x})$，并假设模型可以输出任意
       分布 $\hat{\mathbf{y}}$。证明期望的加权损失
       $$-\sum_j w_j\, p(j \mid \mathbf{x}) \log \hat{y}_j$$
       在 $\hat{y}_j \propto w_j\, p(j \mid \mathbf{x})$ 时达到最小。
    1. 对健康与患病这两个类别，求
       $p(\textrm{sick} \mid \mathbf{x})$ 上的阈值，使得超过它时，这个
       $\arg\max$ 作用在 $\hat{\mathbf{y}}$ 上的结果为患病，并选择权重，使该
       阈值等于 :eqref:`eq_cost-threshold` 的阈值。解释为什么
       选择 $w_\textrm{sick} > w_\textrm{healthy}$ 会提高召回率，以及
       它会使假阳性的数量如何变化。
1. **校准与有用性。** 一个十类别问题中，每个类别的
   样本数都相同。
    1. 一个分类器忽略输入，对
       每个类别都输出概率 $0.1$，并列（tie）时随机打破。证明它是已校准的，
       并计算它的准确率。
    1. 另一个分类器在 95% 的样本上是对的，并且总是
       报告置信度 $1$。画出它的可靠性图，并计算它的
       期望校准误差。
    1. 解释为什么校准与准确率度量的是不同的东西，以及
       当一项决策使用阈值 :eqref:`eq_cost-threshold` 时，为什么二者都不能替代对方。
1. [code] **ROC 曲线。** 一个对正类输出得分（score）
   $s \in (0, 1)$ 的二元分类器，可以在任意
   $\tau \in [0, 1]$ 上取阈值，而不只是 $\frac{1}{2}$：只要
   $s > \tau$ 就预测为正。*受试者工作特征*（ROC）曲线把
   真阳性率（即召回率）对假阳性率（false-positive rate）
   $\textrm{FP}/(\textrm{FP}+\textrm{TN})$ 作图，此时 $\tau$ 从 $1$ 向下
   扫到 $0$。模拟 $1000$ 个正例与 $1000$ 个负例，其得分为 $s = \sigma(z)$，其中 $\sigma(z) = 1/(1 + \exp(-z))$ 是
   sigmoid，正例的 $z \sim \mathcal{N}(\mu, 1)$，负例的
   $z \sim \mathcal{N}(0, 1)$。
    1. 对 $\mu \in \{0, 1, 2\}$ 计算并画出 ROC 曲线，并说明
       端点 $\tau = 1$ 与 $\tau = 0$
       分别对应图上的哪些点。
    1. 证明：若一个分类器的得分与标签相互独立，
       则它在期望意义下画出对角线。
    1. 对 $\mu = 2$，画出*精确率–召回率曲线*：随着 $\tau$ 扫过，以精确率对
       召回率作图。做两次，一次正例与负例数量相等，一次正例只占样本的 1%
       （保留 1000 个负例并抽取 10 个正例，或者重新加权）。解释为什么
       ROC 曲线不随流行率改变，而精确率–召回率曲线会下降，以及二者中哪一条更好地描述
       本节的筛查检测。
   :exlabel:`ex_classification-roc-curves`
1. [code] **曲线下面积（area under the curve, AUC）作为排序（ranking）概率。** ● 本题使用练习 :exref:`ex_classification-roc-curves` 的 ROC
   曲线与模拟得分。
    1. 证明：当没有两个得分并列时，ROC 曲线下的面积
       等于随机抽取的一个正例
       得分高于随机抽取的一个负例的概率，因此它是对排序质量的、与阈值无关的概括。
    1. 对上述模拟得分，以闭式（closed form）计算这个概率，
       并与每条曲线下的梯形（trapezoidal）面积相比较。
    1. 把 ROC 曲线与 AUC 用到已经训练好的 softmax 回归上，
       对象是两个类别 $a$ 与 $b$ 的验证图像，以 $a$ 为
       正类，得分取 $s = \sigma(o_a - o_b)$，即两个 logit 之差的 sigmoid：运动鞋（sneaker）对凉鞋（sandal），以及衬衫（shirt）
       对 T 恤（T-shirt）。把两个 AUC 的次序与
       :numref:`sec_softmax_scratch` 中同一对类别的混淆矩阵 $\mathbf{C}$ 的
       相应条目相比较，并解释为什么
       这两种诊断不必一致。
   :exlabel:`ex_classification-auc-ranking-probability`

1. [code] **温度缩放。** 正文在验证图像的前一半上拟合 $T$。
    1. 画出后一半在缩放之前与之后的可靠性图，并说明准确率并不改变。
    1. 改为在训练图像上拟合 $T$，并与正文中的 $T$
       相比较。解释为什么拟合应当使用模型训练时没有用过的数据。
    1. 用 5 个、10 个和 20 个分箱，计算未缩放模型的期望校准误差。这个数对分箱方式的依赖有多强？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/6808)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/6809)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/6810)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17981)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §3.4]{.kicker}

衡量分类器：精确率、召回率、代价与校准<br>**类别不平衡 · 召回率与精确率 · 贝叶斯流行率效应 · 代价敏感阈值 · 可靠性图 · ECE · 温度缩放**
:::
:::

::: {.slide title="准确率更高，分类器却可能更差"}
[原始准确率的局限]{.kicker}

::: {.cols .vc}
::: {.col}
我们的 Fashion-MNIST 分类器达到 $\sim 83\%$ 的准确率，这是在 $10$ 个平衡类别上，且每一次错误的代价都相同。三种情形会打破这种对称：

- **严重的类别不平衡：**疾病流行率低于 $1\%$ 时，始终预测*健康*的准确率高达 $99\%$，同时检测到的阳性病例为**零**。
- **不对称的错误代价：**漏掉疾病（$\mathrm{FN}$）的代价远高于安排一次确认性检测（$\mathrm{FP}$）。
- **由概率驱动的决策：**阈值规则直接作用在 $\hat{p} = P(y \mid \mathbf{x})$ 上，要求预测置信度与经验准确率相符（*校准*）。
:::

::: {.col .fig .big}
@fig:ch03-cls-accuracy-limits
:::
:::
:::

::: {.slide title="类别不平衡下的二元混淆矩阵"}
[流行率为 1% 的疾病基准]{.kicker}

::: {.cols .vc}
::: {.col}
筛查 $100{,}000$ 人，流行率为 $1\%$（$1{,}000$ 名患者，$99{,}000$ 名健康人）。检测发现 $90\%$ 的患者（$\mathrm{TP}=900, \mathrm{FN}=100$），并把 $5\%$ 的健康人误标出来（$\mathrm{FP}=4{,}950, \mathrm{TN}=94{,}050$）：

- **准确率悖论（accuracy paradox）：**对角线相加得到 $(900 + 94{,}050) / 100{,}000 = 94.95\%$ 的准确率，因此原始准确率把无用的*“始终健康”*规则（$99.0\%$）排在一项能抓住 $90\%$ 患者的检测之前。
- **准确率为何失效：**真阴性（$\mathrm{TN} = 94{,}050$）淹没了分母，而 $1{,}000$ 名患者的贡献至多只有 $1\%$。
:::

::: {.col .fig .big}
@fig:ch03-cls-imbalance-matrix
:::
:::
:::

::: {.slide title="把阳性检出分离出来：召回率与精确率"}
[列比率与行比率]{.kicker}

::: {.cols .vc}
::: {.col}
为了在不被 $\mathrm{TN}$ 淹没的情况下评估阳性检出，我们配上一对互补的比率：

$$\mathrm{recall} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FN}}, \qquad \mathrm{precision} = \frac{\mathrm{TP}}{\mathrm{TP} + \mathrm{FP}}$$

- **召回率（$900/1{,}000 = 0.90$）：**真正患病者中被抓住的比例（*“始终健康”*则为 $0.00$）。
- **精确率（$900/5{,}850 \approx 0.154$）：**阳性标记中确实患病的比例——只把总体的 $5.85\%$ 送去确认性检测。
:::

::: {.col .fig}
@fig:ch03-cls-recall-vs-precision
:::
:::
:::

::: {.slide title="精确率如何随总体流行率缩放"}
[分类器评估中的贝叶斯定理]{.kicker}

把固有召回率（$0.90$）和误报率（$\mathrm{FPR} = 0.05$）固定，同时扫过疾病流行率 $\pi = P(\text{sick})$：

@classification-beyond-accuracy
:::

::: {.slide title="精确率经由贝叶斯法则（Bayes' rule）随流行率变化"}
[分类器评估中的贝叶斯定理]{.kicker}

::: {.cols .vc}
::: {.col}
- **固有性质与依赖于流行率的性质：**召回率与 $\mathrm{FPR}$ 只属于*分类器本身*，而精确率
  $$P(\text{sick} \mid \text{flagged}) = \frac{\text{recall}\cdot\pi}{\text{recall}\cdot\pi + \mathrm{FPR}\cdot(1-\pi)}$$
  经由贝叶斯法则随总体流行率 $\pi$ 缩放。
:::

::: {.col .fig}
@fig:ch03-cls-prevalence-bayes
:::
:::
:::

::: {.slide title="不对称的错误代价与期望风险"}
[代价敏感评估]{.kicker}

::: {.cols .vc}
::: {.col}
当假阴性与假阳性承担不相等的惩罚 $\kappa_{\mathrm{FN}}$ 与 $\kappa_{\mathrm{FP}}$ 时，我们用**每人的期望代价**来评估分类器：

$$\text{Expected Cost} = \frac{\kappa_{\mathrm{FN}}\cdot\mathrm{FN} + \kappa_{\mathrm{FP}}\cdot\mathrm{FP}}{n}$$

- **数值比较（$\kappa_{\mathrm{FN}} = 100,\; \kappa_{\mathrm{FP}} = 1$）：**
  - *“始终健康”*（$\mathrm{FN} = 1{,}000,\; \mathrm{FP} = 0$）：每人代价 $1.00$。
  - *筛查检测*（$\mathrm{FN} = 100,\; \mathrm{FP} = 4{,}950$）：每人代价 $0.1495$，代价**低 $6.7\times$**，尽管准确率低了 $4$ 个百分点。
:::

::: {.col .fig}
@fig:ch03-cls-asymmetric-cost
:::
:::
:::

::: {.slide title="导出贝叶斯最优（Bayes-optimal）决策阈值"}
[从概率到最优行动]{.kicker}

::: {.cols .vc}
::: {.col}
给定已校准的概率 $p = P(\text{sick} \mid \mathbf{x})$，预测*健康*的期望代价是 $p\,\kappa_{\mathrm{FN}}$，预测*患病*的期望代价是 $(1 - p)\,\kappa_{\mathrm{FP}}$：

$$p\,\kappa_{\mathrm{FN}} > (1 - p)\,\kappa_{\mathrm{FP}} \quad \Longleftrightarrow \quad p > \tau^* = \frac{\kappa_{\mathrm{FP}}}{\kappa_{\mathrm{FP}} + \kappa_{\mathrm{FN}}}$$

- **代价相等（$\kappa_{\mathrm{FN}} = \kappa_{\mathrm{FP}}$）：**恢复标准的 $\tau^* = 1/2$（$\operatorname{argmax}$）。
- **100:1 的代价比：**阈值降到 $\tau^* = 1/101 \approx 0.01$，因此即便预测风险只有 $2\%$，也应当标记。
:::

::: {.col .fig}
@fig:ch03-cls-cost-threshold
:::
:::
:::

::: {.slide title="阈值上的权衡：精确率、召回率、F1 与 ROC"}
[扫过决策阈值]{.kicker}

::: {.cols .vc}
::: {.col}
让决策阈值 $\tau \in [0, 1]$ 变化，就是让召回率与精确率、假警报直接交换：

- **降低 $\tau$（$\tau \downarrow$）：**单调地**提高召回率**（$\mathrm{TP} \uparrow$），同时**降低精确率**（$\mathrm{FP} \uparrow$）。
- **F1 分数：**调和平均 $\mathrm{F1} = \frac{2\,\mathrm{precision}\cdot\mathrm{recall}}{\mathrm{precision} + \mathrm{recall}}$，只要精确率或召回率其中之一很小，它就很小。
- **与阈值无关的曲线：** **ROC**（$\mathrm{TPR}$ 对 $\mathrm{FPR}$，不随流行率变化的 $\mathrm{AUC}$）以及**精确率–召回率**曲线（在 $1\%$ 的不平衡下信息量大得多）。
:::

::: {.col .fig .big}
@fig:ch03-cls-threshold-sweep
:::
:::
:::

::: {.slide title="分类器经过校准意味着什么？"}
[可信的概率估计]{.kicker}

::: {.cols .vc}
::: {.col}
对一个 $q$ 类别分类器，定义每个预测的**置信度**与**正确性**：

$$\hat{p}^{(i)} = \max_{j} \hat{y}^{(i)}_j, \qquad c^{(i)} = \mathbf{1}\!\Big(\operatorname*{argmax}_j \hat{y}^{(i)}_j = y^{(i)}\Big)$$

- **最高类校准：**在模型报告的置信度满足 $\hat{p} \approx \alpha$ 的样本中，经验准确率满足 $P(c = 1 \mid \hat{p} = \alpha) = \alpha$。
- **与准确率正交（orthogonal）：**预测均匀的 $(0.1, \ldots, 0.1)$，在 $10$ 个平衡类别上是完美校准的（准确率为 $10\%$，置信度为 $0.10$），却不提供信息。
:::

::: {.col .fig}
@fig:ch03-cls-calibration-meaning
:::
:::
:::

::: {.slide title="可靠性分箱与期望校准误差（ECE）"}
[量化校准不良]{.kicker}

::: {.cols .vc}
::: {.col}
把 $[0, 1]$ 划分成 $B = 10$ 个置信度分箱 $I_b = [\frac{b-1}{B}, \frac{b}{B})$，并把每个分箱的平均置信度 $\bar{p}_b$ 与经验准确率 $a_b$ 相比较：

$$\mathrm{ECE} = \sum_{b=1}^B \frac{n_b}{n}\,\big|a_b - \bar{p}_b\big|$$

- **空的低分箱：**由鸽巢原理（pigeonhole principle），$\max_j \hat{y}_j \ge 1/10$，因此分箱 $[0, 0.1)$ 始终满足 $n_1 = 0$。
:::

::: {.col .fig}
@fig:ch03-cls-ece-bins
:::
:::
:::

::: {.slide title="计算可靠性分箱与 ECE"}
[量化校准不良]{.kicker}

@-classification-calibration-1

@classification-calibration-2
:::

::: {.slide title="审核 softmax 回归的校准"}
[Fashion-MNIST 上的逐箱可靠性表]{.kicker}

在 $10{,}000$ 个 Fashion-MNIST 验证预测上计算 `reliability(conf, correct)`：

@-softmax-regression-concise-calibration-2
:::

::: {.slide title="阅读逐箱可靠性表"}
[Fashion-MNIST 上的逐箱可靠性表]{.kicker}

@!softmax-regression-concise-calibration-2

- **解读分箱计数：**在分箱 $[0.4, 0.5)$ 到 $[0.9, 1.0]$ 上（大约 $97\%$ 的预测），经验准确率与平均置信度相差约 $6$ 个百分点，总体 $\mathrm{ECE} < 0.03$。
:::

::: {.slide title="把可靠性图画出来"}
[过度自信与自信不足]{.kicker}

::: {.cols .vc}
::: {.col}
- **可靠性图：**把 $a_b$ 对 $\bar{p}_b$ 作图，对象是所有满足 $n_b \ge 100$ 的分箱。
- **对角线参照（$a_b = \bar{p}_b$）：**完美校准的分类器落在虚线对角线上。
- **对角线之上与之下：**点落在对角线*上方*，表示模型**自信不足**（$a_b > \bar{p}_b$）；落在*下方*，表示模型**过度自信**（$a_b < \bar{p}_b$）。
- **浅层网络与深层网络：**我们的线性（linear）模型略高于对角线（置信度 $\approx 81\%$，准确率 $\approx 83\%$）；深层网络通常远远落到它的下方（需要 $T > 1$）。
:::

::: {.col .fig}
@!softmax-regression-concise-calibration-3
:::
:::
:::

::: {.slide title="用温度缩放做事后再校准"}
[单参数的凸（convex）校准修正]{.kicker}

::: {.cols .vc}
::: {.col}
**温度缩放**（Guo et al., 2017）冻结已经训练好的权重，并在留出的验证划分上拟合单个标量 $T > 0$，以最小化 $\mathrm{softmax}(\mathbf{o} / T)$ 的验证负对数似然（negative log-likelihood, NLL）。

- **为何用留出数据，且准确率毫无损失：**在验证数据上拟合 $T$ 反映的是泛化（generalization）裕量；并且因为 $T > 0$ 保持 logit 的排序，每一个类别预测与总体准确率都**100% 保持不变**。
:::

::: {.col .fig}
@fig:ch03-cls-temp-recalibration
:::
:::
:::

::: {.slide title="在留出数据上拟合温度"}
[单参数的凸校准修正]{.kicker}

@classification-temperature-scaling
:::

::: {.slide title="概念检查：筛查精确率、拒绝选项与 ECE"}
[概念检查]{.kicker}

试着完成下面三个诊断与决策问题：

1. **更干净的筛查检测：**在我们这个流行率为 $1\%$ 的疾病例子里（$1{,}000$ 名患者，$99{,}000$ 名健康人），假设升级后的检测保持 $90\%$ 的召回率（$\mathrm{TP} = 900$），同时把健康人中的假警报从 $5\%$ 降到 $1\%$。它的新准确率与精确率是多少？它的准确率能超过*“始终健康”*（$99.0\%$）吗？
2. **弃权 / 转诊专科医生（练习 1）：**假设正确诊断的代价是 $0$，误诊的代价是 $\lambda_s = 100$，把不确定的病例转给人类专科医生的代价是 $\lambda_r = 5$。自动分类器应当在最高类置信度 $\hat{p}$ 高于多少时做出诊断，而不是弃权？
3. **温度偏移：**如果把我们这个略微自信不足的 Fashion-MNIST 模型的全部 logit 除以 $T = 2$，它的验证准确率与 ECE 会怎样？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** $\mathrm{FP} = 0.01 \times 99{,}000 = 990$，且 $\mathrm{TN} = 98{,}010$，于是准确率为 $(900 + 98{,}010)/100{,}000 = 98.91\%$（仍低于 $99.0\%$），而精确率从 $15.4\%$ 升到 $900 / (900 + 990) \approx 47.6\%$。 **(2)** 猜测的期望错误代价是 $(1 - \hat{p})\lambda_s$；当 $(1 - \hat{p})\lambda_s < \lambda_r$ $\iff$ $\hat{p} > 1 - \lambda_r/\lambda_s = 1 - 5/100 = 0.95$ 时，猜测优于弃权。 **(3)** 准确率不变（logit 的次序得以保留），而 $T = 2$ 会把置信度压得更低、朝 $0.10$ 靠拢，从而加重自信不足并增大 ECE。
:::
:::

::: {.slide title="小结：指标、决策与校准"}
[本节小结]{.kicker}

| 诊断 / 工具 | 数学定义 | 它解决什么 |
|:--|:--|:--|
| **召回率（灵敏度 / TPR）** | $\mathrm{TP} / (\mathrm{TP} + \mathrm{FN}) = P(\hat{y}=1 \mid y=1)$ | 被捕获的真阳性所占的比例；不随类别流行率变化 |
| **精确率（PPV）** | $\mathrm{TP} / (\mathrm{TP} + \mathrm{FP}) = P(y=1 \mid \hat{y}=1)$ | 阳性标记中为真的比例；经由贝叶斯法则随流行率缩放 |
| **贝叶斯代价阈值** | 当且仅当 $p > \frac{\kappa_{\mathrm{FP}}}{\kappa_{\mathrm{FP}} + \kappa_{\mathrm{FN}}}$ 时预测为正 | 最小化期望的不对称代价（$\kappa_{\mathrm{FN}}=100, \kappa_{\mathrm{FP}}=1$ $\implies$ $\tau^* = 1/101$） |
| **可靠性图与 ECE** | $\mathrm{ECE} = \sum_{b=1}^B \frac{n_b}{n}\big|a_b - \bar{p}_b\big|$ | 审核预测置信度 $\bar{p}_b$ 是否与分箱经验准确率 $a_b$ 相符 |
| **温度缩放** | $\hat{\mathbf{y}}(T) = \mathrm{softmax}(\mathbf{o}/T),\; T^* = \operatorname{argmin}_T \mathrm{NLL}_{\mathrm{val}}(T)$ | 在留出数据上做一维凸的事后再校准；从不改变准确率 |
:::
