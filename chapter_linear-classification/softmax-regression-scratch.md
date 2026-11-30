```{.python .input  n=1}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# Softmax 回归的实现（Softmax Regression Implementation）
:label:`sec_softmax_scratch`

既然我们在 :numref:`chap_regression` 里已经既从零开始、又简洁地实现了线性回归（linear regression），现在就在 Fashion-MNIST 上用同样的两种方式搭建 softmax 回归。我们从原始张量（tensor）出发：实现逐行（rowwise）的 softmax、向量化（vectorized）的交叉熵损失（cross-entropy loss），以及 `SoftmaxRegressionScratch` 的参数（parameter）（$\mathbf{W} \in \mathbb{R}^{784 \times 10}, \mathbf{b} \in \mathbb{R}^{10}$），并配上可复用的基类（base class）`Classifier(d2l.Module)`；经训练（training）达到大约 $83\%$ 的验证（validation）准确率（accuracy），再通过 $10 \times 10$ 的混淆矩阵（confusion matrix）和 $28 \times 28$ 的权重（weight）模板（template），查看这个线性模型（linear model）学到了什么。到了 :numref:`sec_softmax_concise`，我们再用内置的线性层（linear layer），以及直接由原始 logit 算出、做过平移的*对数求和指数*（log-sum-exp）交叉熵损失，换掉手工的张量和概率（probability）钳制（clamp），把浮点（floating-point）上溢（overflow）和下溢（underflow）一并消除。

```{.python .input #softmax-regression-scratch-softmax-regression-implementation-from-scratch}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #softmax-regression-scratch-softmax-regression-implementation-from-scratch}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #softmax-regression-scratch-softmax-regression-implementation-from-scratch}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #softmax-regression-scratch-softmax-regression-implementation-from-scratch}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```


## Softmax（The Softmax）

### 逐行归一化（Normalizing Each Row）

对于含 $n$ 个样例（example）的小批量（minibatch），logit 排成一个 $n \times q$ 的矩阵（matrix）$\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$（:numref:`subsec_softmax_vectorization`）。Softmax 对每一行独立地做归一化（normalization）：

$$\mathrm{softmax}(\mathbf{O})_{ij} = \frac{\exp(O_{ij})}{\sum_{k=1}^q \exp(O_{ik})}.$$

在代码里，我们对 `O` 取指数，沿列（`axis=1`）求和，并设 `keepdims=True`，使行和保持形状 `(n, 1)`，再靠广播（broadcasting）做除法：

```{.python .input #softmax-regression-scratch-the-softmax-2}
def softmax(O):
    O_exp = d2l.exp(O)
    return O_exp / d2l.reduce_sum(O_exp, 1, keepdims=True)  # Broadcast
```

我们在两行 logit 上对 `softmax` 做健全性检查（sanity check）：一行是 :numref:`sec_softmax` 里猫、鸡、狗的 $(1.0, 2.2, 0.3)$，另一行是三个相同的零。

```{.python .input #softmax-regression-scratch-the-softmax-3}
O = d2l.tensor([[1.0, 2.2, 0.3], [0.0, 0.0, 0.0]])
Y_hat = softmax(O)
Y_hat, d2l.reduce_sum(Y_hat, 1)
```


### 上溢（Overflow）

为什么绝不能把这个三行的 `softmax` 公式部署到生产环境？因为在 32 位浮点（`float32`）里，数的上限大约是 $3.4 \times 10^{38}$，所以一旦 $o > 88.7$，$\exp(o)$ 就上溢成 `inf`。把 logit $(1000, 0, 0)$ 送进 `softmax`，$\infty / \infty$ 会算出 `NaN`，尽管真实的概率分布（probability distribution）在机器精度（machine precision）下是 $(1, 0, 0)$。

正如 :numref:`sec_softmax` 中已经证明的，把一行里的每个 logit 同加一个常数，softmax 保持不变（invariant）。取指数之前减去该行的最大值 $o_{\max} = \max_k o_k$，就能保证每个指数 $o_j - o_{\max}$ 都 $\leq 0$（最大的那个是 $0$），上溢因此不可能发生。每个框架（framework）内置的 softmax 都会在内部做这一平移：

```{.python .input #softmax-regression-scratch-the-softmax-overflow}
%%tab pytorch
O = d2l.tensor([[1000.0, 0.0, 0.0]])
O_max = O.amax(dim=1, keepdim=True)
softmax(O), softmax(O - O_max), torch.softmax(O, dim=1)
```

```{.python .input #softmax-regression-scratch-the-softmax-overflow}
%%tab mxnet
O = d2l.tensor([[1000.0, 0.0, 0.0]])
O_max = O.max(axis=1, keepdims=True)
softmax(O), softmax(O - O_max), npx.softmax(O, axis=1)
```

```{.python .input #softmax-regression-scratch-the-softmax-overflow}
%%tab tensorflow
O = d2l.tensor([[1000.0, 0.0, 0.0]])
O_max = tf.reduce_max(O, axis=1, keepdims=True)
softmax(O), softmax(O - O_max), tf.nn.softmax(O, axis=1)
```

```{.python .input #softmax-regression-scratch-the-softmax-overflow}
%%tab jax
O = d2l.tensor([[1000.0, 0.0, 0.0]])
O_max = O.max(axis=1, keepdims=True)
softmax(O), softmax(O - O_max), jax.nn.softmax(O, axis=1)
```


在下面这次 Fashion-MNIST 的从零开始运行里，像素（pixel）值落在 $[0, 1]$ 里，权重也保持很小，所以 `softmax` 在训练中不会上溢；可是只做平移，非常负的 logit 仍然会*下溢*（float32 里 $\exp(-200) = 0.0$，于是 $\log 0$ 变成 $-\infty$）。在下面的 :numref:`sec_softmax_concise` 里，我们在对数空间中把 softmax 与对数融合（fuse）起来，把这两种隐患一次性地永久消除。

## 损失与准确率（Loss and Accuracy）

### Logit 的两种用途（Two Uses of the Logits）

梯度下降（gradient descent）优化的是光滑的交叉熵损失，而人评判分类器（classifier）看的是*准确率*——得分最高的类别（class）与真实标签（label）$y^{(i)}$ 相符的样例所占的比例：

$$\textrm{accuracy} = \frac{1}{n} \sum_{i=1}^n \mathbf{1}\!\Big(\mathop{\mathrm{argmax}}_j o^{(i)}_j = y^{(i)}\Big).$$
:eqlabel:`eq_accuracy`

两项指标都来自完全同一个 logit 向量（vector）（:numref:`fig_mdl-clf-loss-accuracy`），验证时两者都要追踪：如果模型在少数错误上变得过度自信（overconfident），验证交叉熵损失仍可能上升，验证准确率却还在爬升。

![训练（上）把 logit 经 softmax 映到光滑的交叉熵损失；下方的评估（evaluation）把 $\operatorname{argmax}_j o_j$ 与标签 $y$ 比较，用来计算离散（discrete）的准确率。](../img/mdl-clf-loss-accuracy.svg)
:label:`fig_mdl-clf-loss-accuracy`

### `Classifier` 类（The `Classifier` Class）
:label:`subsec_classifier-class`

我们把这种双指标的验证行为装进 `Classifier(d2l.Module)`，它是本书每一个分类（classification）模型的基类。首先，`validation_step` 在每个验证小批量上同时返回 `'loss'` 和 `'acc'`：

```{.python .input #classification-the-classifier-class-1}
%%tab pytorch, mxnet, jax
class Classifier(d2l.Module):  #@save
    """The base class of classification models."""
    def validation_step(self, batch):
        Y_hat = self(*batch[:-1])
        return {'loss': self.loss(Y_hat, batch[-1]),
                'acc': self.accuracy(Y_hat, batch[-1])}
```

```{.python .input #classification-the-classifier-class-1}
%%tab tensorflow
class Classifier(d2l.Module):  #@save
    """The base class of classification models."""
    def validation_step(self, batch):
        Y_hat = self(*batch[:-1], training=False)
        return {'loss': self.loss(Y_hat, batch[-1]),
                'acc': self.accuracy(Y_hat, batch[-1])}
```

接下来，把 `accuracy(self, Y_hat, Y, averaged=True)` 挂到 `Classifier` 上：它把 `Y_hat` 展平（flatten）成每个样例一行的类别得分，沿 `axis=1` 用 `argmax` 找出预测类别的下标，转换成 `Y.dtype`，再返回均值，或者逐样例的 float32 相等掩码（mask）`preds == Y`：

```{.python .input #classification-accuracy-1  n=9}
@d2l.add_to_class(Classifier)  #@save
def accuracy(self, Y_hat, Y, averaged=True):
    """Compute the fraction of correct predictions."""
    Y_hat = d2l.reshape(Y_hat, (-1, Y_hat.shape[-1]))
    preds = d2l.astype(d2l.argmax(Y_hat, axis=1), Y.dtype)
    compare = d2l.astype(preds == d2l.reshape(Y, (-1,)), d2l.float32)
    return d2l.reduce_mean(compare) if averaged else compare
```

最后，把学习率（learning rate）为 `self.lr` 的普通小批量随机梯度下降（stochastic gradient descent, SGD）装成 `d2l.Module` 上默认的 `configure_optimizers` 方法，使每个分类器都能直接继承一个可用的优化器（optimizer）：

```{.python .input #classification-the-classifier-class-2}
%%tab mxnet
@d2l.add_to_class(d2l.Module)  #@save
def configure_optimizers(self):
    return gluon.Trainer(self.collect_params(), 'sgd',
                         {'learning_rate': self.lr})
```

```{.python .input #classification-the-classifier-class-2}
%%tab pytorch
@d2l.add_to_class(d2l.Module)  #@save
def configure_optimizers(self):
    return torch.optim.SGD(self.parameters(), lr=self.lr)
```

```{.python .input #classification-the-classifier-class-2}
%%tab tensorflow
@d2l.add_to_class(d2l.Module)  #@save
def configure_optimizers(self):
    return tf.keras.optimizers.SGD(float(self.lr))
```

```{.python .input #classification-the-classifier-class-2}
%%tab jax
@d2l.add_to_class(d2l.Module)  #@save
def configure_optimizers(self):
    return optax.sgd(self.lr)
```


## 模型与损失（The Model and the Loss）

### 参数与前向传播（The Parameters and Forward Pass）

把每张 $28 \times 28$ 的 Fashion-MNIST 图像展平，得到 $q = 10$ 个类别的 $d = 784$ 个输入特征（feature）。于是 `SoftmaxRegressionScratch` 分配 $\mathbf{W} \in \mathbb{R}^{784 \times 10}$（从 $\mathcal{N}(0, 0.01^2)$ 初始化（initialization））和 $\mathbf{b} \in \mathbb{R}^{10}$（初始化为 $0$），一共 $7{,}850$ 个参数。注意一个快速的健全性检查：接近零的初始权重给出接近零的 logit，未经训练的模型因此从接近均匀的预测出发（$\hat{y}_j \approx 0.1$），初始交叉熵损失接近 $-\log(0.1) = \log 10 \approx 2.30$：

```{.python .input #softmax-regression-scratch-the-model-1}
%%tab pytorch
class SoftmaxRegressionScratch(Classifier):
    """Softmax regression implemented from scratch."""
    def __init__(self, num_inputs, num_outputs, lr, std=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.W = nn.Parameter(d2l.normal(0, std, (num_inputs, num_outputs)))
        self.b = nn.Parameter(d2l.zeros(num_outputs))
```

```{.python .input #softmax-regression-scratch-the-model-1}
%%tab mxnet
class SoftmaxRegressionScratch(Classifier):
    """Softmax regression implemented from scratch."""
    def __init__(self, num_inputs, num_outputs, lr, std=0.01):
        super().__init__()
        self.save_hyperparameters()
        self.W = gluon.Parameter('W', shape=(num_inputs, num_outputs),
                                 init=init.Normal(std))
        self.b = gluon.Parameter('b', shape=(num_outputs,), init=init.Zero())
        self.initialize()
```

```{.python .input #softmax-regression-scratch-the-model-1}
%%tab tensorflow
class SoftmaxRegressionScratch(Classifier):
    """Softmax regression implemented from scratch."""
    def __init__(self, num_inputs, num_outputs, lr, std=0.01):
        super().__init__()
        self.save_hyperparameters()
        normal = tf.keras.initializers.RandomNormal(mean=0, stddev=std)
        self.W = self.add_weight(name='W', shape=(num_inputs, num_outputs),
                                 initializer=normal)
        self.b = self.add_weight(name='b', shape=(num_outputs,),
                                 initializer='zeros')
```

```{.python .input #softmax-regression-scratch-the-model-1}
%%tab jax
class SoftmaxRegressionScratch(Classifier):
    """Softmax regression implemented from scratch."""
    def __init__(self, num_inputs, num_outputs, lr, std=0.01, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.W = nnx.Param(
            rngs.params.normal((num_inputs, num_outputs)) * std)
        self.b = nnx.Param(jnp.zeros(num_outputs))
```

在 `forward(self, X)` 里，我们用 `d2l.reshape(X, (-1, self.num_inputs))` 把小批量中的每张图像展平成长度为 `self.num_inputs`（$784$）的行向量，再把仿射（affine）logit $\mathbf{X}\mathbf{W} + \mathbf{b}$ 送进 `softmax`：

```{.python .input #softmax-regression-scratch-the-model-2}
%%tab pytorch, tensorflow, jax
@d2l.add_to_class(SoftmaxRegressionScratch)
def forward(self, X):
    X = d2l.reshape(X, (-1, self.num_inputs))  # One flattened image per row
    return softmax(d2l.matmul(X, self.W) + self.b)
```

```{.python .input #softmax-regression-scratch-the-model-2}
%%tab mxnet
@d2l.add_to_class(SoftmaxRegressionScratch)
def forward(self, X):
    X = d2l.reshape(X, (-1, self.num_inputs))  # One flattened image per row
    return softmax(d2l.matmul(X, self.W.data()) + self.b.data())
```

### 交叉熵损失（The Cross-Entropy Loss）

回顾 :numref:`subsec_softmax-regression-loss-func`，$l(\mathbf{y}, \hat{\mathbf{y}}) = -\log \hat{y}_y$。我们不去物化独热（one-hot）矩阵再做内积（inner product），而是用一步向量化索引（indexing），抽出每一行 $i$ 上真实类别的概率 $\hat{y}^{(i)}_{y^{(i)}}$：

:begin_tab:`tensorflow`
TensorFlow 用 `tf.gather(y_hat, y, batch_dims=1)` 收集它们。
:end_tab:

```{.python .input #softmax-regression-scratch-the-cross-entropy-loss-1}
%%tab mxnet, pytorch, jax
y = d2l.tensor([0, 2])
y_hat = d2l.tensor([[0.1, 0.3, 0.6], [0.3, 0.2, 0.5]])
y_hat[[0, 1], y]
```

```{.python .input #softmax-regression-scratch-the-cross-entropy-loss-1}
%%tab tensorflow
y_hat = tf.constant([[0.1, 0.3, 0.6], [0.3, 0.2, 0.5]])
y = tf.constant([0, 2])
tf.gather(y_hat, y, batch_dims=1)
```

这抽出第一个样例的 0.1 和第二个样例的 0.5。把它包进 `cross_entropy`，再对小批量上的负对数取平均。注意取对数之前有一处防御性的钳制，下界是 $10^{-12}$：它防止下溢成零的概率变成 $-\infty$，把每个样例的损失封顶在 $27.6$；不过一旦钳制触发，梯度（gradient）也会被清零。本节后面（:numref:`sec_softmax_concise`）会用直接由 logit 计算的融合损失换掉这个权宜之计。

```{.python .input #softmax-regression-scratch-the-cross-entropy-loss-2}
%%tab pytorch
def cross_entropy(y_hat, y):  #@save
    # Tiny clip to keep log finite when softmax outputs underflow to 0.
    p = y_hat[list(range(len(y_hat))), y].clamp(min=1e-12)
    return -d2l.reduce_mean(d2l.log(p))

cross_entropy(y_hat, y)
```

```{.python .input #softmax-regression-scratch-the-cross-entropy-loss-2}
%%tab mxnet
def cross_entropy(y_hat, y):  #@save
    # Tiny clip to keep log finite when softmax outputs underflow to 0.
    p = y_hat[list(range(len(y_hat))), y].clip(min=1e-12)
    return -d2l.reduce_mean(d2l.log(p))

cross_entropy(y_hat, y)
```

```{.python .input #softmax-regression-scratch-the-cross-entropy-loss-2}
%%tab jax
def cross_entropy(y_hat, y):  #@save
    # Tiny clip to keep log finite when softmax outputs underflow to 0.
    p = jnp.clip(y_hat[jnp.arange(len(y_hat)), y], min=1e-12)
    return -d2l.reduce_mean(d2l.log(p))

cross_entropy(y_hat, y)
```

```{.python .input #softmax-regression-scratch-the-cross-entropy-loss-2}
%%tab tensorflow
def cross_entropy(y_hat, y):  #@save
    p = tf.gather(y_hat, y, batch_dims=1)
    # Tiny clip to keep log finite when softmax outputs underflow to 0.
    return -tf.reduce_mean(tf.math.log(tf.maximum(p, 1e-12)))

cross_entropy(y_hat, y)
```

于是得到 $-\log 0.1 \approx 2.30$ 与 $-\log 0.5 \approx 0.69$ 的平均，大约是 1.50。我们把它装成模型的 `loss` 方法：

```{.python .input #softmax-regression-scratch-the-cross-entropy-loss-3}
@d2l.add_to_class(SoftmaxRegressionScratch)
def loss(self, y_hat, y):
    return cross_entropy(y_hat, y)
```


## 训练与评估（Training and Evaluation）

### 训练运行（The Training Run）

我们在 Fashion-MNIST 上训练 `SoftmaxRegressionScratch`，共 $10$ 轮（epoch），小批量大小为 $256$，学习率为 $\eta = 0.1$：

```{.python .input #softmax-regression-scratch-training}
data = d2l.FashionMNIST(batch_size=256)
model = SoftmaxRegressionScratch(num_inputs=784, num_outputs=10, lr=0.1)
trainer = d2l.Trainer(max_epochs=10)
trainer.fit(model, data)
```

为了随时都能在一整份数据集（dataset）划分（split）上给训练好的模型打分，我们给 `d2l.Trainer` 挂上辅助方法 `evaluate(self, model, data, train=False)`：它把 `self.val_dataloader` 绑定到验证加载器或训练加载器，然后运行 `self.validate()`：

```{.python .input #softmax-regression-scratch-the-training-run-1}
@d2l.add_to_class(d2l.Trainer)  #@save
def evaluate(self, model, data, train=False):
    """Metrics of `model` on the validation data of `data` (on its training
    data if `train`), averaged over examples."""
    self.train_dataloader = None
    self.val_dataloader = (data.train_dataloader() if train
                           else data.val_dataloader())
    self.prepare_model(model)
    return self.validate()
```

在全部 10,000 张验证图像上取平均之后，这些指标与 `trainer.history['val_loss'][-1]` 和 `trainer.history['val_acc'][-1]` 里记下的终点一致。

```{.python .input #softmax-regression-scratch-prediction-accuracy}
trainer.evaluate(model, data)
```

我们的分类器大约判对 $83\%$ 的验证图像；传入 `train=True`，就用完全相同的权重，在全部 $60{,}000$ 张训练图像上评估：

```{.python .input #softmax-regression-scratch-the-training-run-2}
trainer.evaluate(model, data, train=True)
```

10 轮之后，验证准确率稳定在 $83\%$ 附近（随随机种子（random seed）有 $\pm 1\%$ 的起伏），训练准确率则在 $84\%$ 附近。那一点 $1\%$ 的泛化（generalization）差距，反映了线性分类器（linear classifier）有限的容量（capacity）：$7{,}850$ 个参数记不住 $60{,}000$ 张图像（:numref:`chap_classification_generalization`）。

### 误分类图像（Misclassified Images）

为了看清模型*怎样*出错，我们取出第一个含 $256$ 张图像的验证小批量，并数一数其中的错误：

```{.python .input #softmax-regression-scratch-prediction-1}
X, y = next(iter(data.val_dataloader()))
preds = d2l.astype(d2l.argmax(model(X), axis=1), y.dtype)
wrong = preds != y
print(f'{int(d2l.reduce_sum(d2l.astype(wrong, d2l.int32)))} of {len(y)} wrong')
```

我们展示前八张误分类图像，在模型的预测之上标出真实标签（`true → pred`）：

```{.python .input #softmax-regression-scratch-prediction-2}
labels = [f'{true}\n→ {pred}' for true, pred in zip(
    data.text_labels(y[wrong]), data.text_labels(preds[wrong]))]
data.visualize([X[wrong], y[wrong]], labels=labels)
```


### 混淆矩阵（The Confusion Matrix）

为了概括全部 $10{,}000$ 张验证图像上的错误模式，我们累计这个 $10 \times 10$ 的*混淆矩阵* $\mathbf{N} \in \mathbb{R}^{q \times q}$：行是预测类别 $\hat{c}^{(m)} = \operatorname{argmax}_j o^{(m)}_j$，列是真实类别 $y^{(m)}$：

$$N_{ij} = \sum_{m=1}^n \mathbf{1}\big(\hat{c}^{(m)} = i\big)\, \mathbf{1}\big(y^{(m)} = j\big).$$
:eqlabel:`eq_confusion-matrix`

（把真实类别放在列、预测类别放在行，按列归一化之后的条件概率（conditional probability）在 :numref:`sec_environment-and-distribution-shift` 讨论标签偏移（label shift）时，就可以干净地相乘为 $\boldsymbol{\mu} = \mathbf{C}\mathbf{p}$。）用独热矩阵 $\mathbf{P}, \mathbf{Y} \in \{0, 1\}^{n \times q}$ 表示一个小批量的预测类别和真实类别，乘积 $\mathbf{P}^\top\mathbf{Y}$ 就在每个小批量的一次矩阵乘法里累计全部 $100$ 个计数：

```{.python .input #softmax-regression-scratch-the-confusion-matrix-1}
def one_hot(y, q):
    """Rows of the q x q identity matrix, one per class index in y."""
    return d2l.astype(d2l.reshape(y, (-1, 1)) == d2l.arange(q, dtype=y.dtype),
                      d2l.float32)

N = d2l.zeros((10, 10))
for X, y in data.val_dataloader():
    P = one_hot(d2l.argmax(model(X), axis=1), 10)
    N += d2l.matmul(d2l.transpose(P), one_hot(y, 10))
int(d2l.reduce_sum(N))
```

全部 10,000 张验证图像都已计入。原始计数依赖于类别出现的频次，所以我们用各自的和去除 $\mathbf{N}$ 的每一列，得到 $C_{ij} = N_{ij} / \sum_{i'} N_{i'j}$，也就是条件概率 $P(\hat{c} = i \mid y = j)$ 的经验估计。每一列显示真实类别 $j$ 的样例落在何处，对角线则是各类别的识别率（recognition rate）。我们用 `d2l.show_heatmaps` 把 $\mathbf{C}$ 画成热图（heatmap）。

```{.python .input #softmax-regression-scratch-prediction-confusion}
C = N / d2l.reduce_sum(N, 0, keepdims=True)  # Each column sums to 1
names = data.text_labels(range(10))
d2l.show_heatmaps(d2l.reshape(C, (1, 1, 10, 10)), xlabel='true class',
                  ylabel='predicted class', figsize=(4, 4), cmap='Blues',
                  xticklabels=names, yticklabels=names)
```

我们也打印五个最大的非对角（off-diagonal）元素，用来指出最常见的混淆：

```{.python .input #softmax-regression-scratch-the-confusion-matrix-2}
mistakes = d2l.numpy(N) * (1 - np.eye(10))  # Zero the diagonal
for k in np.argsort(mistakes, axis=None)[::-1][:5]:
    i, j = divmod(int(k), 10)
    print(f'{names[j]} taken for {names[i]}: {int(mistakes[i, j])}')
```


混淆矩阵证实了 :numref:`sec_fashion_mnist` 里目视检查所预言的现象：裤子、包和鞋类被认出的比例达到 $\sim 90\%$ 或更高，而五个最大的非对角混淆全都发生在四件长相接近的上身衣物之间（T 恤、套头衫、外套和衬衫）——衬衫被认出的比例只有大约一半或更低，因为它的轮廓（silhouette）正好落在另外三件的中间。

### 学到的模板（The Learned Templates）

每个 logit $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ 都是展平图像 $\mathbf{x}$ 与 $\mathbf{W}$ 第 $j$ 列的内积，把每个含 784 个元素的列 $\mathbf{w}_j$ 重塑回 $28 \times 28$，整个分类器就成了十张视觉*模板*（红色 = 正权重，蓝色 = 负权重）：

```{.python .input #softmax-regression-scratch-what-the-model-learned}
%%tab pytorch, tensorflow
W = d2l.numpy(model.W)
templates = W.T.reshape(10, 28, 28)  # Column j of W as an image
v = np.abs(templates).max()
d2l.show_images(templates, 2, 5, titles=names, cmap='RdBu_r', vmin=-v, vmax=v);
```

```{.python .input #softmax-regression-scratch-what-the-model-learned}
%%tab mxnet
W = d2l.numpy(model.W.data())
templates = W.T.reshape(10, 28, 28)  # Column j of W as an image
v = np.abs(templates).max()
d2l.show_images(templates, 2, 5, titles=names, cmap='RdBu_r', vmin=-v, vmax=v);
```

```{.python .input #softmax-regression-scratch-what-the-model-learned}
%%tab jax
W = d2l.numpy(model.W[...])
templates = W.T.reshape(10, 28, 28)  # Column j of W as an image
v = np.abs(templates).max()
d2l.show_images(templates, 2, 5, titles=names, cmap='RdBu_r', vmin=-v, vmax=v);
```


每张模板都是那件服装依稀可辨的轮廓——注意裤腿之间那条惩罚连衣裙的蓝色负通道（channel），以及四件上身衣物相似的躯干形状，差别主要在领口和袖子附近。线性层对每个类别只能做一次固定的全局点积（dot-product），领口或纽扣这类细微的局部特征压不过整体轮廓的重叠；要突破 $\sim 83\%$，就需要非线性（nonlinear）的隐藏层（hidden layer）（:numref:`chap_perceptrons`）和空间卷积（convolution）（:numref:`chap_cnn`）。

## 简洁实现（Concise Implementation）
:label:`sec_softmax_concise`

现在来看深度学习（deep learning）框架如何简化 softmax 回归，并永久治好朴素 `softmax` 和带钳制的 `cross_entropy` 的上溢与下溢。

### 定义模型（Defining the Model）

在 `SoftmaxRegression(d2l.Classifier)` 里，一步展平加上单个有 $10$ 个输出的内置全连接层（fully connected layer），算出 logit $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b}$（权重从 $\mathcal{N}(0, 0.01^2)$ 初始化，偏置（bias）为零，以便和从零开始的基线（baseline）一致）。关键在于，**`forward` 直接返回原始 logit $\mathbf{O}$，而不施加 softmax**：

```{.python .input #softmax-regression-concise-defining-the-model}
%%tab pytorch
class SoftmaxRegression(d2l.Classifier):  #@save
    """The softmax regression model."""
    def __init__(self, num_outputs, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(nn.Flatten(),
                                 nn.LazyLinear(num_outputs))

    def weight_init(self, module):
        # The Trainer calls this after the lazy layer has learned its shape
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, std=0.01)
            nn.init.zeros_(module.bias)

    def forward(self, X):
        return self.net(X)
```

```{.python .input #softmax-regression-concise-defining-the-model}
%%tab mxnet
class SoftmaxRegression(d2l.Classifier):  #@save
    """The softmax regression model."""
    def __init__(self, num_outputs, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Dense(num_outputs)
        self.net.initialize(init.Normal(sigma=0.01))

    def forward(self, X):
        return self.net(X)
```

```{.python .input #softmax-regression-concise-defining-the-model}
%%tab tensorflow
class SoftmaxRegression(d2l.Classifier):  #@save
    """The softmax regression model."""
    def __init__(self, num_outputs, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = tf.keras.models.Sequential()
        self.net.add(tf.keras.layers.Flatten())
        self.net.add(tf.keras.layers.Dense(
            num_outputs,
            kernel_initializer=tf.initializers.RandomNormal(stddev=0.01)))

    def forward(self, X):
        return self.net(X)
```

```{.python .input #softmax-regression-concise-defining-the-model}
%%tab jax
class SoftmaxRegression(d2l.Classifier):  #@save
    """The softmax regression model."""
    def __init__(self, num_outputs, lr, num_inputs=784, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        self.net = nnx.Linear(num_inputs, num_outputs,
                              kernel_init=nnx.initializers.normal(0.01),
                              rngs=rngs)

    def forward(self, X):
        X = X.reshape((X.shape[0], -1))  # Flatten
        return self.net(X)
```


### 稳定的交叉熵损失（A Stable Cross-Entropy Loss）
:label:`subsec_softmax-implementation-revisited`

为什么 `SoftmaxRegression.forward` 停在 logit，而不返回概率？回顾在 `float32` 里先算 $\hat{\mathbf{y}} = \mathrm{softmax}(\mathbf{o})$、再算 $-\log \hat{y}_y$ 的那一对浮点隐患：

1. **上溢：**当 $o > 88.7$ 时，$\exp(o)$ 上溢成 `inf`。从每个 logit 减去 $o_{\max} = \max_k o_k$ 可以消除上溢，因为每个平移后的指数 $o_k - o_{\max}$ 都 $\leq 0$。
2. **下溢：**即便减去了 $o_{\max}$，任何 logit 比 $o_{\max}$ 低出 $104$ 以上的类别（例如 $\mathbf{o} = (0, -200, 0)$ 里的第二个类别，代码中的标签 1）在 float32 里都会让 $\exp(o_y - o_{\max})$ 下溢成精确的 `0.0`。再取 $\log(0.0)$ 就会得到 `-inf`（若用从零开始实现里的 `1e-12` 钳制，则把损失封顶在 $27.6$，并且**把梯度清零**，模型便无法从一次自信的失误里学习）。

我们*根本不物化中间概率*，从而同时避开上溢和下溢。借*对数求和指数技巧*，把对数与平移后的 softmax 在代数上合并，除法就变成减法：

$$l(y, \mathbf{o}) = \log \sum_{k=1}^q \exp(o_k) - o_y = o_{\max} + \log \sum_{k=1}^q \exp(o_k - o_{\max}) - o_y.$$
:eqlabel:`eq_softmax-concise-lse-loss`

因为每个平移后的指数 $o_k - o_{\max}$ 都 $\leq 0$，而且至少有一个等于 $0$，对数里面的和落在 $[1, q]$ 里，它的对数落在 $[0, \log q]$ 里。上溢和 $\log 0$ 都不可能发生，自动微分（automatic differentiation）给出的梯度 $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$ 也是有限的。

每个框架都提供这种融合的对数求和指数交叉熵。我们把它一次性装到 `d2l.Classifier.loss` 上，本书后面的每个分类器就都继承了它：

```{.python .input #softmax-regression-concise-softmax-revisited}
%%tab pytorch
@d2l.add_to_class(d2l.Classifier)  #@save
def loss(self, Y_hat, Y, averaged=True):
    Y_hat = d2l.reshape(Y_hat, (-1, Y_hat.shape[-1]))
    Y = d2l.reshape(Y, (-1,))
    return F.cross_entropy(
        Y_hat, Y, reduction='mean' if averaged else 'none')
```

```{.python .input #softmax-regression-concise-softmax-revisited}
%%tab mxnet
@d2l.add_to_class(d2l.Classifier)  #@save
def loss(self, Y_hat, Y, averaged=True):
    Y_hat = d2l.reshape(Y_hat, (-1, Y_hat.shape[-1]))
    Y = d2l.reshape(Y, (-1,))
    fn = gluon.loss.SoftmaxCrossEntropyLoss()
    l = fn(Y_hat, Y)
    return l.mean() if averaged else l
```

```{.python .input #softmax-regression-concise-softmax-revisited}
%%tab tensorflow
@d2l.add_to_class(d2l.Classifier)  #@save
def loss(self, Y_hat, Y, averaged=True):
    Y_hat = d2l.reshape(Y_hat, (-1, Y_hat.shape[-1]))
    Y = d2l.reshape(Y, (-1,))
    reduction = (tf.keras.losses.Reduction.SUM_OVER_BATCH_SIZE
                 if averaged else tf.keras.losses.Reduction.NONE)
    fn = tf.keras.losses.SparseCategoricalCrossentropy(
        from_logits=True, reduction=reduction)
    return fn(Y, Y_hat)
```

```{.python .input #softmax-regression-concise-softmax-revisited}
%%tab jax
@d2l.add_to_class(d2l.Classifier)  #@save
def loss(self, Y_hat, Y, averaged=True):
    Y_hat = d2l.reshape(Y_hat, (-1, Y_hat.shape[-1]))
    Y = d2l.reshape(Y, (-1,))
    fn = optax.softmax_cross_entropy_with_integer_labels
    return fn(Y_hat, Y).mean() if averaged else fn(Y_hat, Y)
```

在极端 logit `O = [[1000.0, 0.0, 0.0], [1000.0, 0.0, 0.0]]` 和真实标签 `y = [0, 1]` 上测试 `SoftmaxRegression.loss`，可以确认融合的对数求和指数实现返回精确的逐样例损失 `[0., 1000.]`，既不上溢，也不下溢：

```{.python .input #softmax-regression-concise-the-framework-loss}
O = d2l.tensor([[1000.0, 0.0, 0.0], [1000.0, 0.0, 0.0]])
y = d2l.tensor([0, 1])
SoftmaxRegression(num_outputs=3, lr=0.1).loss(O, y, averaged=False)
```


（要当心一个经典的陷阱：`Classifier.loss` 期望的是原始 logit，并在内部施加对数 softmax（log-softmax）。若在 `forward` 末尾不小心放上 softmax，softmax 就会被用*两次*，训练损失被困在一个正的下界之上；见下面的练习 :exref:`ex_softmax-double-softmax`。）

### 训练（Training）

用 `d2l.Trainer` 训练 `SoftmaxRegression` 只要四行，并以非常稳固的数值稳定性（numerical stability）复现大约 $\sim 83\%$ 的验证准确率：

```{.python .input #softmax-regression-concise-training}
data = d2l.FashionMNIST(batch_size=256)
model = SoftmaxRegression(num_outputs=10, lr=0.1)
trainer = d2l.Trainer(max_epochs=10)
trainer.fit(model, data)
```


## 小结

从零开始实现 softmax 回归，引入了可复用的基类 `Classifier`：训练时优化光滑的交叉熵，验证时计算离散的 $\operatorname{argmax}$ 准确率，十轮之内在 Fashion-MNIST 上达到大约 $83\%$ 的验证准确率。累加独热乘积 $\mathbf{P}^\top\mathbf{Y}$，就得到 $10 \times 10$ 的混淆矩阵，并看出线性误差集中在四件上身服装上，它们学到的 $28 \times 28$ 权重模板强烈重叠。把 `softmax` 和 `log` 分开计算，很大的正 logit 会上溢，很大的负 logit 会下溢到 $\log 0$；简洁实现因此让 `forward` 返回原始 logit，并计算平移后的对数求和指数交叉熵 $o_{\max} + \log\sum_k \exp(o_k - o_{\max}) - o_y$，从而在任何 logit 量级上都保证取值有限、梯度完好。

## 练习

1. [code] **由独热标签得到的交叉熵。** 本节的 `cross_entropy` 靠索引选出正确类别的概率。请实现另一种做法，严格照定义 $-\sum_j y_j \log \hat{y}_j$ 来写：把 `y` 转成独热矩阵，再取逐行内积。
    1. 把它用作 `SoftmaxRegressionScratch` 的 `loss`，并确认训练没有变化。
    1. 在 $256$ 行、$q \in \{10, 10^3, 10^5\}$ 列的随机概率矩阵上为两个版本计时，并说明每个版本分配的内存（memory）如何随 $q$ 增长。
    1. 描述一种内积形式适用、而索引形式不适用的情形。

1. **大词表。** 假设 softmax 回归从维度 $d = 1024$ 的特征向量预测下一个词。词表（vocabulary）有 $V = 10^6$ 个词，每个小批量有 $n = 256$ 个样例。列出 `forward` 和 `cross_entropy` 里代价随 $V$ 增长的运算。计算矩阵乘积的乘加（multiply-add）次数、`W` 的 float32 内存，以及 $n \times V$ 概率矩阵的 float32 内存，并把每个数字与本节的 Fashion-MNIST 模型比较。


1. [code] **模板与类别均值。** 模板是小批量随机梯度下降用它见过的像素做成的。
    1. 用 `std=0` 再训练一次 `SoftmaxRegressionScratch`，使每个权重都从 0 开始，每个类别的初始 logit 都相同。解释为什么训练照样可行，并把准确率和模板与正文中的相比较。
    1. 证明：从零权重出发，走一步随机梯度下降之后，$\mathbf{W}$ 的第 $j$ 列正比于第一个小批量上的
       $\sum_i \big(y^{(i)}_j - \tfrac{1}{10}\big)\, \mathbf{x}^{(i)}$：
       类别 $j$ 的图像之和，减去全部图像之和的十分之一。
    1. 计算训练集上每个类别的均值图像，并与该类别训练好的模板比较，既用眼睛看，也看它们像素的相关（correlation）。它们在何处一致，模板又在何处偏离均值？解释为什么一张只是照抄类别均值的模板，会把上身衣物混淆得更厉害。


1. [code] **双重 softmax。** 本节的 `loss` 期望的是 logit。假设模型的 `forward` 错误地以 softmax 结尾。损失收到的就是概率向量 $\mathbf{p}$，而不是 logit，并计算 $-\log \mathrm{softmax}(\mathbf{p})_y$。
    1. 对一切概率向量 $\mathbf{p}$ 和标签 $y$，求出这个损失所能取到的最小值，写成类别数 $q$ 的函数。对 $q = 10$ 算出它的值。
    1. 使用本节前面定义的、不属于 `d2l` 包的那个从零开始的 `softmax`。子类化 `SoftmaxRegression`，使 `forward` 对 logit 施加这个 `softmax`。用 `lr=0.1`、`d2l.FashionMNIST(batch_size=256)` 和 `d2l.Trainer(max_epochs=10)` 训练它。把它的训练损失和验证准确率与 `SoftmaxRegression` 比较，并把最终的训练损失与上一步的值联系起来。
   :exlabel:`ex_softmax-double-softmax`


1. [code] **稳定的 softplus。** 对 logit 为 $(x, 0)$ 的两个类别，损失的第一项是 $\log(1 + e^x)$，也就是 $x$ 的 *softplus*。
    1. 在 $[-5, 5]$ 上画出 $\log(1 + e^x)$ 和 $\max(x, 0)$。说明前者超出后者至多 $\log 2$，并且在 $x = 0$ 处达到；用一句话解释，为什么对数求和指数被称为光滑最大值（smooth maximum）。
    1. 证明 $\log(1 + e^x) = \max(x, 0) + \log(1 + e^{-|x|})$。
    1. 在单精度（single precision）下，对 $x \in \{-100, -20, -5, 0, 5, 20, 100\}$ 计算朴素表达式 `log(1 + exp(x))`、改写后的表达式，以及用 `log1p` 代替 `log(1 + ...)` 的改写表达式。把每个值与双精度（double precision）参考值比较，并报告每个版本在何处上溢、在何处失去全部相对精度（relative accuracy）。
    1. 用自动微分计算朴素表达式在 $x = -20$ 处的导数（derivative）。解释为什么表达式的值并不准确，导数却是准确的，以及这对训练、对报告被自信分类的样例的损失意味着什么。


1. [code] **梯度还在。** 对 logit $(0, -200, 0)$、真实标签为 1 的情形，类别 1 的平移 softmax 概率在 float32 里下溢为 $0$，因此带钳制的从零开始损失 `cross_entropy(softmax(O - O_max), y)` 碰到它的 `1e-12` 下界，对 logit 的梯度为零。把同样的 logit 和标签传给 `SoftmaxRegression` 的融合 `loss`，并用自动微分计算关于 logit 的梯度。把它与 :numref:`sec_softmax` 中的 $\hat{\mathbf{y}} - \mathbf{y}$ 比较，并解释为什么融合损失会移动类别 1 的 logit，而带钳制的从零开始损失不会。

1. **数的格式。** 半精度（half precision）格式用 16 位存放一个数：FP16 有 5 个指数位（exponent bit）和 10 个尾数位（mantissa bit），BFLOAT16 是 8 个和 7 个，FP32 是 8 个和 23 个。对每种格式，确定 $\exp(o)$ 不上溢的最大 logit $o$。然后解释，为什么 logit 达到 20 的网络可以在 BFLOAT16 里训练，却不能在 FP16 里训练，除非它的 softmax 在 FP32 里计算。最后考虑 :eqref:`eq_softmax-concise-lse-loss` 里 $q = 10^5$ 个类别的平移求和，每一项至多为 1，并在 FP16 里累加：运行中的和一旦超过 2,048 会出什么问题，10 位尾数又与此有什么关系？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/52)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/53)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/260)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17983)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §3.3]{.kicker}

Softmax 回归的实现：从零开始到对数求和指数<br>**逐行 softmax · float32 上溢与下溢 · `Classifier` 基类 · 混淆矩阵 · 模板 · 融合的对数求和指数损失**
:::
:::

::: {.slide title="为何朴素 Softmax 与交叉熵在 Float32 中失效"}
[数值与系统上的动机]{.kicker}

::: {.cols .vc}
::: {.col}
在 Fashion-MNIST 上搭建 softmax 回归（$d = 784$、$q = 10$、$7{,}850$ 个参数），眼前就要解决两个问题：

- **Float32 的上溢与下溢：**`float32` 在 $\exp(88.7) \approx 3.4 \times 10^{38}$ 以上上溢成 `inf`（$\infty / \infty = \texttt{NaN}$），在 $\exp(-104)$ 以下下溢成 $0.0$（$-\log 0 = +\infty$）。
- **双指标的模型抽象：**每个分类器在反向传播（backpropagation）中优化光滑的交叉熵，同时在大小不一的验证小批量上记录离散的 $\operatorname{argmax}$ 准确率。
:::

::: {.col .fig .big}
@fig:ch03-cls-fp32-hazards
:::
:::
:::

::: {.slide title="靠广播实现的逐行 Softmax"}
[从零开始的 Softmax]{.kicker}

::: {.cols .vc}
::: {.col}
给定小批量 logit $\mathbf{O} = \mathbf{X}\mathbf{W} + \mathbf{b} \in \mathbb{R}^{n \times q}$，softmax 对每一行独立归一化：

$$\mathrm{softmax}(\mathbf{O})_{ij} = \frac{\exp(O_{ij})}{\sum_{k=1}^q \exp(O_{ik})}$$

@softmax-regression-scratch-the-softmax-2

- **保留被归约的轴（`keepdims=True`）：**保持形状 `(n, 1)`，除法就把每个行和广播到全部 $q$ 列上。
:::

::: {.col .fig}
@fig:ch03-cls-rowwise-broadcast
:::
:::
:::

::: {.slide title="在测试 Logit 上核对逐行 Softmax"}
[健全性检查]{.kicker}

在来自 §{sec_softmax} 的猫、鸡、狗 logit $(1.0, 2.2, 0.3)$ 以及三个相同的零组成的一行上测试 `softmax`，可以确认行的归一化：

@softmax-regression-scratch-the-softmax-3

- **期望的输出：**第一行复现 $(0.21, 0.69, 0.10)$，第二行给出均匀分布 $(1/3, 1/3, 1/3)$，而且每一行的和都等于 $1.0$。
:::

::: {.slide title="减去行最大值以防上溢"}
[上溢防护]{.kicker}

::: {.cols .vc}
::: {.col}
减去行最大值 $o_{\max} = \max_k o_k$，保证每个平移后的 logit $o_j - o_{\max} \le 0$（最大的那个是 $0$）：

@softmax-regression-scratch-the-softmax-overflow

- **为何只做平移对损失还不够：**减去 $o_{\max}$ 治好了 `exp` 的上溢，但如果 $o_y - o_{\max} < -104$，$\exp(o_y - o_{\max})$ 仍然下溢成 $0.0$，于是 $-\log \hat{y}_y = +\infty$。
:::

::: {.col .fig}
@fig:ch03-cls-max-shift-range
:::
:::
:::

::: {.slide title="同一个 Logit 向量的两条分支：损失与准确率"}
[训练指标与评估指标]{.kicker}

训练和评估消费的是完全同一个 logit 矩阵 $\mathbf{O} \in \mathbb{R}^{n \times q}$，走的却是不同的分支：

::: {.cols .vc}
::: {.col}
- **训练分支（上）：**把 logit 送进 softmax，计算光滑、可微的交叉熵损失 $l(\mathbf{y}, \hat{\mathbf{y}})$。
- **评估分支（下）：**直接取 $\operatorname{argmax}_j o_j$，计算离散的**准确率**：
  $$\mathrm{accuracy} = \frac{1}{n}\sum_{i=1}^n \mathbf{1}\!\Big(\operatorname*{argmax}_j o^{(i)}_j = y^{(i)}\Big)$$
- **为何两者都要追踪？**如果模型在少数困难的验证样例上变得过度自信，验证损失仍可能上升，验证准确率却还在改善。
:::

::: {.col .fig}
![](../img/mdl-clf-loss-accuracy.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="分类器基类与向量化准确率"}
[可复用的面向对象（object-oriented）抽象]{.kicker}

::: {.cols .vc}
::: {.col}
我们把双指标验证装进 `Classifier(d2l.Module)`，它是本书每一个分类网络的基类：

@classification-the-classifier-class-1

@classification-accuracy-1

- **类型安全的比较：**`accuracy` 把批量（batch）轴展平成 `(-1, q)`，把 `argmax(axis=1)` 转换成 `Y.dtype`，再对指示（indicator）张量取平均。
:::

::: {.col .fig}
@fig:ch03-cls-classifier-arch
:::
:::
:::

::: {.slide title="Module 上默认的小批量随机梯度下降优化器"}
[优化器的配置]{.kicker}

几乎每个基线模型都用学习率为 `self.lr` 的小批量随机梯度下降来训练，因此我们把默认的 `configure_optimizers` 方法直接挂到 `d2l.Module` 上：

@classification-the-classifier-class-2

- **自动发现参数：**框架的优化器自动收集模型全部已注册的可学习参数。
:::

::: {.slide title="注册从零开始的参数与前向传播"}
[7,850 个可学习参数]{.kicker}

把一张 $28 \times 28$ 的 Fashion-MNIST 图像展平，得到 $q = 10$ 个服装类别的 $d = 784$ 个特征（$\mathbf{W} \in \mathbb{R}^{784 \times 10}$ 来自 $\mathcal{N}(0, 0.01^2)$，$\mathbf{b} = \mathbf{0} \in \mathbb{R}^{10}$）：

@softmax-regression-scratch-the-model-1

@softmax-regression-scratch-the-model-2
:::

::: {.slide title="参数形状与初始损失核对"}
[7,850 个可学习参数]{.kicker}

::: {.cols .vc}
::: {.col}
- **参数个数：**$784 \times 10$ 个权重加上 $10$ 个偏置，一共 $7{,}850$ 个可学习参数。
- **初始损失的健全性检查：**当 $\mathbf{W} \approx \mathbf{0}$ 时，$\hat{y}_j \approx 0.1$，初始交叉熵接近 $-\log(0.1) = \log 10 \approx 2.30\text{ nats}$。
:::

::: {.col .fig}
@fig:ch03-cls-scratch-params
:::
:::
:::

::: {.slide title="用整数索引做向量化交叉熵"}
[O(n) 索引与 O(nq) 独热乘积]{.kicker}

不必使用 $n \times q$ 的独热矩阵，一次 $O(n)$ 的整数索引收集就能抽出每一行的 $\hat{Y}_{i, y_i}$：

@softmax-regression-scratch-the-cross-entropy-loss-1

@softmax-regression-scratch-the-cross-entropy-loss-2
:::

::: {.slide title="收集与独热，以及钳制的盲区"}
[O(n) 索引与 O(nq) 独热乘积]{.kicker}

::: {.cols .vc}
::: {.col}
- **线性代价：**收集只触及 $n$ 个元素，独热乘积却要乘上全部 $nq$ 个元素，其中几乎全是零。
- **为何 `1e-12` 钳制只是权宜之计：**凡是 $\max(\hat{y}_y, 10^{-12})$ 触发之处，导数都是**零**，最严重的那些错误上的梯度就被杀掉。
:::

::: {.col .fig}
@fig:ch03-cls-gather-vs-onehot
:::
:::
:::

::: {.slide title="从零开始训练 Softmax 回归"}
[小批量随机梯度下降的 10 轮]{.kicker}

我们在 Fashion-MNIST 上训练 `SoftmaxRegressionScratch`，共 $10$ 轮，小批量大小 $n = 256$，学习率 $\eta = 0.1$：

::: {.cols .vc}
::: {.col}
- **收敛（convergence）很快：**验证准确率在第一轮就爬过 $75\%$，到第 $10$ 轮稳定在 $83\%$ 附近；验证交叉熵损失从 $\approx 2.30$ 降到 $\approx 0.50$（训练损失降到 $\approx 0.46$）。
- **在完整划分上评估：**在全部 $10{,}000$ 张验证图像和 $60{,}000$ 张训练图像上评估，泛化差距只有大约 $\sim 1\%$：

@!softmax-regression-scratch-prediction-accuracy

@!softmax-regression-scratch-the-training-run-2
:::

::: {.col .fig}
@!softmax-regression-scratch-training
:::
:::
:::

::: {.slide title="查看一张张被误分类的服装"}
[定性的错误分析]{.kicker}

在第一个含 $256$ 张图像的验证小批量里，大约有 $35$ 到 $40$ 件服装被误分类。画出前八个错误（`true → predicted`），能看到清楚的视觉模式：

@!softmax-regression-scratch-prediction-1

@!softmax-regression-scratch-prediction-2

- **轮廓上的混淆：**几乎每个错误都是两件上身衣物（衬衫、套头衫、外套、T 恤）对调，或者两件全局像素轮廓相近的鞋类对调。
:::

::: {.slide title="累计 10 × 10 的混淆矩阵"}
[定量的错误分解]{.kicker}

::: {.cols .vc}
::: {.col}
独热矩阵 $\mathbf{P}, \mathbf{Y} \in \{0, 1\}^{n \times 10}$ 经由 $\mathbf{N} \mathrel{+}= \mathbf{P}^\top\mathbf{Y}$ 累计全部预测：

@-softmax-regression-scratch-the-confusion-matrix-1

@!softmax-regression-scratch-the-confusion-matrix-2

- **列 = 真实类别：**对列做归一化，得到 $C_{ij} = P(\hat{c} = i \mid y = j)$。
:::

::: {.col .fig}
@fig:ch03-cls-confusion-accum
:::
:::
:::

::: {.slide title="可视化按列归一化的混淆矩阵"}
[线性模型吃力的地方]{.kicker}

把 $C_{ij} = N_{ij} / \sum_{i'} N_{i'j}$ 画成 $10 \times 10$ 的热图，正好显示每个真实服装类别落在何处：

::: {.cols .vc}
::: {.col}
- **高准确率的类别（$\ge 90\%$）：**裤子（`1`）、包（`8`）、凉鞋（`5`）、运动鞋（`7`）和短靴（`9`）轮廓鲜明，对角单元格很亮。
- **上身的瓶颈：**五个最大的非对角混淆全都发生在 **T 恤（`0`）、套头衫（`2`）、外套（`4`）和衬衫（`6`）** 之间。
- **衬衫被认出的比例只有大约一半或更低：**它们方正的躯干与另外三件对手上身衣物全都重叠。
:::

::: {.col .fig}
@!softmax-regression-scratch-prediction-confusion
:::
:::
:::

::: {.slide title="把学到的 W 列看成模板"}
[线性分类器学到了什么]{.kicker}

因为 $o_j = \mathbf{w}_j^\top\mathbf{x} + b_j$ 是图像 $\mathbf{x}$ 与 $\mathbf{W}$ 第 $j$ 列的内积，把每个含 784 个元素的列 $\mathbf{w}_j$ 重塑成 $28 \times 28$，就得到十张空间上的**模板**（红色 $> 0$，蓝色 $< 0$）：

@!softmax-regression-scratch-what-the-model-learned

::: {.d2l-note}
**全局的模板匹配：**注意裤腿之间惩罚连衣裙的负的蓝色通道，以及四件上身衣物几乎一样的红色躯干团块。线性层对每个类别只做*一次全局点积*，局部的领口或纽扣细节压不过整体轮廓的重叠。
:::
:::

::: {.slide title="简洁模型：返回原始 Logit"}
[框架里的简洁实现]{.kicker}

在 `SoftmaxRegression(d2l.Classifier)` 里，一个展平层和单个内置线性层取代了手工管理参数：

@softmax-regression-concise-defining-the-model
:::

::: {.slide title="为何 forward 停在 Logit"}
[框架里的简洁实现]{.kicker}

::: {.cols .vc}
::: {.col}
- **关键的不变量：`forward` 返回原始 logit $\mathbf{O}$。** `Classifier.accuracy`（$\operatorname{argmax}_j O_{ij}$）和融合交叉熵直接消费未归一化的 logit。把 softmax 放进 `forward`，softmax 就会被用**两次**。
:::

::: {.col .fig}
@fig:ch03-cls-raw-logits-contract
:::
:::
:::

::: {.slide title="对数求和指数技巧：把 Softmax 与对数融合"}
[上溢与下溢一并消除]{.kicker}

::: {.cols .vc}
::: {.col}
在对数空间里把 $\mathrm{softmax}(\mathbf{o})_y$ 与 $-\log(\cdot)$ 代数上融合，并减去 $o_{\max} = \max_k o_k$：

$$l(y, \mathbf{o}) = o_{\max} + \log \sum_{k=1}^q \exp(o_k - o_{\max}) - o_y$$

- **上溢不可能：**每个 $o_k - o_{\max} \le 0$，因此 $\exp(o_k - o_{\max}) \in (0, 1]$。
- **下溢成 $\log(0)$ 不可能：**在 $k = \operatorname{argmax} o_k$ 处，$\exp(0) = 1$，把和困在 $[1, q]$ 里，把它的对数困在 $[0, \log q]$ 里，并给出精确梯度 $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$。
:::

::: {.col .fig}
@fig:ch03-cls-logsumexp-fusion
:::
:::
:::

::: {.slide title="把融合交叉熵装到 Classifier 上"}
[框架的 Logit 损失]{.kicker}

我们把框架的融合对数求和指数交叉熵装到 `d2l.Classifier.loss` 上，并在极端 logit $(1000, 0, 0)$ 上测试：

@softmax-regression-concise-softmax-revisited

@softmax-regression-concise-the-framework-loss
:::

::: {.slide title="Fashion-MNIST 上的简洁训练"}
[端到端（end-to-end）核对]{.kicker}

用 `d2l.Trainer` 训练 `SoftmaxRegression` 只要四行代码，并在任何 logit 量级上都以完整的数值稳定性复现 $\sim 83\%$ 的验证准确率：

::: {.cols .vc}
::: {.col}
- **相同的数学轨迹：**权重从 $\mathcal{N}(0, 0.01^2)$ 出发，偏置为 $0$，简洁模型因此与 `SoftmaxRegressionScratch` 走上完全相同的优化轨迹。
- **第 §{num:chap_perceptrons}–§{num:chap_rnn} 章的基础：**把 `self.net` 里的单个线性层换成多层感知机（multilayer perceptron）或卷积神经网络（convolutional neural network），`Classifier`、`loss` 和 `Trainer` 都不用改。
:::

::: {.col .fig}
@!softmax-regression-concise-training
:::
:::
:::

::: {.slide title="概念检查：下溢、双重 Softmax 与缩放"}
[概念检查]{.kicker}

检验你对数值稳定性和实现陷阱的理解：

1. **极端的负 logit：**我们未做平移的从零开始 `softmax`，在 `float32` 里对 $\mathbf{o} = (-1000, -1000, -1000)$ 返回什么？平移之后的公式又返回什么？
2. **双重 softmax 的错误：**假设有人在 `forward` 末尾不小心放上 `softmax`，再把输出交给框架的交叉熵损失。对 $q = 10$ 个类别，即便模型预测一个确定的独热向量 $\mathbf{p} = (1, 0, \ldots, 0)$，它所能达到的最低损失是多少？
3. **词表的缩放（scaling）：**在隐藏大小 $d = 1024$、批量大小 $n = 256$、词表有 $q = 10^6$ 个词元（token）的语言模型（language model）里，输出权重矩阵 $\mathbf{W} \in \mathbb{R}^{d \times q}$ 和 logit 矩阵 $\mathbf{O} \in \mathbb{R}^{n \times q}$ 各占多少 `float32` 内存？

::: {.d2l-note .fragment .fade-up}
**答案：** **(1)** 未平移：三个位置都是 $\exp(-1000) = 0.0$，得到 $0.0 / 0.0 = \texttt{NaN}$；平移 $o_{\max} = -1000$ 之后：$\mathrm{softmax}(0, 0, 0) = (1/3, 1/3, 1/3)$。**(2)** 把 $\mathbf{p} = (1, 0, \ldots, 0)$ 送进 $-\log\mathrm{softmax}(\mathbf{p})_1$，得到 $-\log(e^1 / (e^1 + 9e^0)) = \log(e + 9) - 1 \approx 1.46\text{ nats}$，训练损失被困在 $1.46$ 之上。**(3)** $\mathbf{W}$ 占 $1024 \times 10^6 \times 4\text{ B} \approx 4.10\text{ GB}$，单个批量的 logit $\mathbf{O}$ 占 $256 \times 10^6 \times 4\text{ B} \approx 1.02\text{ GB}$。
:::
:::

::: {.slide title="小结：从零开始与简洁的 Softmax 回归"}
[本节小结]{.kicker}

| 组件 | 从零开始的实现 | 框架里的简洁实现 |
|:--|:--|:--|
| **参数** | 手工的 $\mathbf{W} \in \mathbb{R}^{784\times 10},\; \mathbf{b} \in \mathbb{R}^{10}$（$7{,}850$ 个参数） | 有 $10$ 个输出的内置线性层 |
| **前向输出** | 概率矩阵 $\hat{\mathbf{Y}} = \mathrm{softmax}(\mathbf{X}\mathbf{W}+\mathbf{b})$ | 原始 logit 矩阵 $\mathbf{O} = \mathbf{X}\mathbf{W}+\mathbf{b}$（不加 softmax） |
| **交叉熵损失** | $-\log \max(\hat{Y}_{i, y_i}, 10^{-12})$（带钳制的索引） | 融合的对数求和指数：$o_{\max} + \log\sum_k \exp(o_k - o_{\max}) - o_y$ |
| **数值稳定性** | $o > 88.7$ 时上溢；下溢时钳制把梯度清零 | 对上溢和下溢免疫；精确梯度 $\mathrm{softmax}(\mathbf{o}) - \mathbf{y}$ |
| **`Classifier` 基类** | 记录验证的 `'loss'` 与 `'acc'`；默认的随机梯度下降优化器 | 全书所有分类器原样继承 |
| **诊断（$83\%$ 的验证）** | $10\times 10$ 的混淆矩阵 $\mathbf{N} = \sum \mathbf{P}^\top\mathbf{Y}$ 与 $28\times 28$ 的模板 | 混淆集中在 $4$ 件重叠的上身衣物上 |
:::
