```{.python .input  n=1}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 在 Kaggle 上预测房价（Predicting House Prices on Kaggle）
:label:`sec_kaggle_house`

像 Fashion-MNIST 这样干净的图像基准（benchmark），到来时像素（pixel）排成 $[0, 1]$ 上的均匀网格，而且一个缺失值（missing value）也没有。真实世界的表格数据（tabular data）很少这么整齐。在本章的综合实战（capstone）一节里，我们来做 Kaggle 的[《房价：高级回归技术》（House Prices: Advanced Regression Techniques）](https://www.kaggle.com/c/house-prices-advanced-regression-techniques)竞赛。它由 :citet:`De-Cock.2011` 根据艾奥瓦州埃姆斯（Ames, Iowa）2006–2010 年的房产成交汇编而成：$1{,}460$ 栋带标签（label）的训练（training）房屋，以及 $1{,}459$ 栋没有标签的测试（test）房屋。每栋房屋由 $79$ 个异构（heterogeneous）的数值（numerical）与类别（categorical）属性（attribute）描述，尺度跨越五个数量级，并且有 $19$ 列存在缺失条目。

走完这条端到端（end-to-end）的表格流水线（pipeline），就把 :numref:`chap_preliminaries` 到 :numref:`chap_perceptrons` 的工具汇到一处：用 `pandas` 做不发生数据泄漏（data leakage）的数据预处理（data preprocessing），对目标做对数变换（logarithmic transformation），在共享的折（fold）上做 $K$ 折交叉验证（$K$-fold cross-validation），建立线性回归（linear regression）基线（baseline），以及采用 He 初始化（He initialization）、并用权重衰减（weight decay）加以正则化（regularization）的多层感知机（multilayer perceptron, MLP）。

```{.python .input #kaggle-house-price-predicting-house-prices-on-kaggle}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #kaggle-house-price-predicting-house-prices-on-kaggle}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #kaggle-house-price-predicting-house-prices-on-kaggle}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #kaggle-house-price-predicting-house-prices-on-kaggle}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #kaggle-house-price-predicting-house-prices-on-kaggle-1}
import pandas as pd
```


## 数据集与对数均方根误差指标（The Dataset and the Log-RMSE Metric）

我们用 `d2l.download` 下载并缓存训练集（training set）与测试集（test set）的 CSV 文件，再把它们载入 `pandas` 的 DataFrame（:numref:`sec_pandas`）：

```{.python .input #kaggle-house-price-accessing-and-reading-the-dataset-1  n=30}
def read_house_prices(root='../data'):
    """Download and read the training and test tables of the competition."""
    train = pd.read_csv(d2l.download(
        d2l.DATA_URL + 'kaggle_house_pred_train.csv', root,
        sha1_hash='585e9cc93e70b39160e7921475f9bcd7d31219ce'))
    test = pd.read_csv(d2l.download(
        d2l.DATA_URL + 'kaggle_house_pred_test.csv', root,
        sha1_hash='fa19780a7b011d9b009e8bff8e99922a8ee2eb90'))
    return train, test
```

调用 `read_house_prices()` 把两张表载入 `raw_train` 与 `raw_test`。它们的形状确认了这一点：$1{,}460$ 栋训练房屋、共 $81$ 列（含 `SalePrice`），以及 $1{,}459$ 栋测试房屋、共 $80$ 列：

```{.python .input #kaggle-house-price-accessing-and-reading-the-dataset-2  n=31}
raw_train, raw_test = read_house_prices()
print(raw_train.shape, raw_test.shape)
```

查看 `raw_train` 前四行里靠前和靠后的若干列，可以看到有代表性的混合：整数编码（`Id`、`MSSubClass`）、字符串类别（`MSZoning`、`SaleType`、`SaleCondition`）、连续的测量值（`LotFrontage`），以及以美元计的目标（target）`SalePrice`：

```{.python .input #kaggle-house-price-data-preprocessing-1  n=10}
print(raw_train.iloc[:4, [0, 1, 2, 3, -3, -2, -1]])
```

在这 $79$ 个用于预测的属性里（去掉没有信息的行索引 `Id` 之后），$36$ 个存成数字，$43$ 个存成字符串。缺失值常常表示某项特征（feature）并不存在（例如没有游泳池的房屋写成 `PoolQC = NaN`）。

房价从 $\$34{,}900$ 一直到 $\$755{,}000$，因此 $\$50{,}000$ 的误差对一套起步住房是灾难，对一座豪宅却不算大。所以 Kaggle 按*相对*精度给预测打分，用的是价格*对数*的均方根误差（root-mean-squared error），记作对数均方根误差（log-RMSE）：

$$\textrm{log-RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^n\left(\log y_i - \log \hat{y}_i\right)^2}.$$

当 $\delta = |\log \hat{y} - \log y|$ 很小时，$\hat{y}/y = e^{\pm \delta} \approx 1 \pm \delta$，因此对数均方根误差 $0.135$ 大致对应 $13.5\%$ 的典型百分比误差。让模型（model）在平方误差损失（squared error loss）下去预测 $\log y$，就是在直接优化这个竞赛指标的平方。

## 无泄漏的预处理（Leakage-Free Preprocessing）

把原始 DataFrame 变成 float32 特征矩阵，需要四个小心的步骤，实现于下面的 `preprocess(train, *others)`：

1. **把数值形式的类别编码改写成字符串：** `MSSubClass` 用数字（$20, 60, 90, \ldots$）来命名住宅样式（一层、二层、双拼）；把它转成 `str`，模型才不会把编码 $90$ 看成编码 $20$ 的某个线性倍数。
2. **只用*训练集*的统计量来标准化（standardize）数值特征：** 均值（mean）$\mu$ 和标准差（standard deviation）$s$ 只在 `train` 上计算，再把 $(x - \mu)/s$ 用到训练表以及验证（validation）表、测试表上。这样全部数值特征都落到单位尺度上，便于随机梯度下降（stochastic gradient descent, SGD）和权重衰减，同时也避免验证行或测试行带来*数据泄漏*。
3. **用 $0$（也就是训练均值）填补（impute）缺失的数值：** 把标准化之后的 `NaN` 填成 `0`，就是用训练集均值替换缺失的数值测量（练习 :exref:`ex_kaggle-house-mean-imputation`）。
4. **对类别列做独热（one-hot）编码（`pd.get_dummies(..., dummy_na=True)`）：** 把每一个类别列展开成二元指示（indicator），其中包含 `NaN` 的显式指示，并经由 `reindex(..., fill_value=0)` 把验证列和测试列对齐到训练集的那一套列名：

```{.python .input #kaggle-house-price-data-preprocessing-2  n=32}
def preprocess(train, *others):
    """Fit the feature preprocessing on train; apply it to all tables."""
    frames = [df.drop(columns=['Id', 'SalePrice'], errors='ignore')
                .astype({'MSSubClass': str})  # A code, not a quantity
              for df in (train, *others)]
    numeric = frames[0].select_dtypes(include='number').columns
    mean, std = frames[0][numeric].mean(), frames[0][numeric].std()
    for df in frames:
        df[numeric] = ((df[numeric] - mean) / std).fillna(0)
    frames = [pd.get_dummies(df, dummy_na=True) for df in frames]
    return [df.reindex(columns=frames[0].columns, fill_value=0)
              .to_numpy(dtype=np.float32) for df in frames]
```

在完整的竞赛表上运行 `preprocess(raw_train, raw_test)`，会把 $79$ 个原始属性展开成对齐的 float32 设计矩阵（design matrix）`X_train` 与 `X_test`，每栋房屋 $345$ 个特征：

```{.python .input #kaggle-house-price-data-preprocessing-3  n=33}
X_train, X_test = preprocess(raw_train, raw_test)
X_train.shape, X_test.shape
```

最后，`KaggleHouse(d2l.DataModule)` 把 `preprocess` 与对数目标的中心化配在一起：从 $\log(\textrm{SalePrice})$ 中减去该训练划分的平均对数价格 `self.offset`（$\approx 12.02$），使网络从第 1 步起就站在合适的基线上（练习 :exref:`ex_kaggle-house-scaling`）：

```{.python .input #kaggle-house-price-error-measure  n=60}
class KaggleHouse(d2l.DataModule):
    """Features and centered log prices, fitted on the training rows."""
    def __init__(self, raw_train, raw_val, batch_size=64):
        super().__init__()
        self.save_hyperparameters(ignore=['raw_train', 'raw_val'])
        self.X_train, self.X_val = preprocess(raw_train, raw_val)
        self.num_inputs = self.X_train.shape[1]
        log_price = lambda df: np.log(
            df['SalePrice'].to_numpy(np.float32)).reshape(-1, 1)
        self.offset = log_price(raw_train).mean()  # Mean log price
        self.y_train = log_price(raw_train) - self.offset
        self.y_val = (log_price(raw_val) - self.offset
                      if 'SalePrice' in raw_val else None)

    def get_dataloader(self, train):
        X, y = ((self.X_train, self.y_train) if train
                else (self.X_val, self.y_val))
        if y is None:  # No prices to validate against
            return None
        return self.get_tensorloader((d2l.tensor(X), d2l.tensor(y)), train)
```

## 经由 $K$ 折交叉验证的模型选择（Model Selection via $K$-Fold Cross-Validation）

### 共享的 5 折划分与线性基线（Shared 5-Fold Splits and the Linear Baseline）

带标签的房屋只有 $1{,}460$ 栋。单独切出 $20\%$ 做验证划分（$292$ 栋），对数均方根误差的折间标准误（standard error）就有数个百分之一。辅助函数 `k_fold_data(raw, k)` 把 `raw` 划分成 $K$ 个随机折，并为每一轮单独建一个 `KaggleHouse` 数据模块，使验证折不会泄漏进训练特征的统计量：

```{.python .input #kaggle-house-price-k-fold-cross-validation-1}
def k_fold_data(raw, k):
    """Split the table raw into k random folds; one data module per round."""
    folds = np.array_split(np.random.default_rng().permutation(len(raw)), k)
    return [KaggleHouse(raw.drop(index=raw.index[f]), raw.iloc[f])
            for f in folds]
```

给定预先建好的折列表 `folds` 和模型工厂 `make_model`，`k_fold` 在每一折上训练一个新模型，共 `max_epochs` 轮（epoch）。它先对最后五轮的平方损失取平均，再开平方，以压低单轮的抖动，并打印全部折上训练与验证对数均方根误差的均值：

```{.python .input #kaggle-house-price-k-fold-cross-validation-2}
def k_fold(folds, make_model, max_epochs=100):
    """Train a fresh model in each round; return the RMSEs of every fold."""
    rmse = []
    for fold in folds:
        trainer = d2l.Trainer(max_epochs=max_epochs)
        trainer.board.display = False
        trainer.fit(make_model(fold.num_inputs), fold)
        rmse.append([np.mean(trainer.history[f'{split}_loss'][-5:]) ** 0.5
                     for split in ('train', 'val')])  # Last five epochs
    train, val = np.array(rmse).T
    print(f'training RMSE {train.mean():.3f}, validation RMSE '
          f'{val.mean():.3f} (folds {val.min():.3f} to {val.max():.3f})')
    return train, val
```

我们只生成一次共享的 5 折划分 `folds`，这样下面每一个候选模型都在完全相同的五组训练划分与验证划分上接受评估：

```{.python .input #kaggle-house-price-k-fold-cross-validation-3}
folds = k_fold_data(raw_train, 5)
```

先定义线性基线所用的 `make_linear`，它调用 `d2l.LinearRegression`（$100$ 轮，批量（batch）大小 $64$，学习率（learning rate）$\eta = 0.02$）：

```{.python .input #kaggle-house-price-model-selection-linear}
%%tab mxnet, pytorch, tensorflow
make_linear = lambda num_inputs: d2l.LinearRegression(lr=0.02)
```

```{.python .input #kaggle-house-price-model-selection-linear}
%%tab jax
make_linear = lambda num_inputs: d2l.LinearRegression(num_inputs, lr=0.02)
```

运行 `k_fold(folds, make_linear)`，就会在全部五折上训练这个未经正则化的线性基线，并把训练与验证的对数均方根误差向量记到 `linear` 里：

```{.python .input #kaggle-house-price-a-linear-baseline-1}
linear = k_fold(folds, make_linear)
```

线性基线的 5 折验证对数均方根误差为 $\sim 0.15$（典型价格误差 $\sim 15\%$），训练对数均方根误差为 $\sim 0.11$。

### 带权重衰减的多层感知机（An MLP with Weight Decay）

现在来构建 `HouseMLP`：一个只有单个隐藏层（hidden layer）、含 $64$ 个修正线性单元（rectified linear unit, ReLU）的多层感知机（$\sim 22{,}000$ 个参数（parameter），即一折里每栋训练房屋 $\sim 19$ 个参数）。权重采用 He 初始化，$\ell_2$ 权重衰减 `wd` 只加在权重矩阵上（不含偏置（bias））：

```{.python .input #kaggle-house-price-mlp-model}
%%tab mxnet
class HouseMLP(d2l.Module):
    """An MLP with one hidden layer, squared loss, and weight decay."""
    loss = d2l.LinearRegression.loss

    def __init__(self, num_hiddens, wd, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential()
        self.net.add(nn.Dense(num_hiddens, activation='relu'), nn.Dense(1))
        self.net.initialize(init.Xavier(rnd_type='gaussian', factor_type='in',
                                        magnitude=2))

    def configure_optimizers(self):
        for p in self.collect_params('.*bias').values():
            p.wd_mult = 0
        return gluon.Trainer(self.collect_params(), 'sgd',
                             {'learning_rate': self.lr, 'wd': self.wd})

make_mlp = lambda num_inputs, wd: HouseMLP(num_hiddens=64, wd=wd, lr=0.02)
```

```{.python .input #kaggle-house-price-mlp-model}
%%tab pytorch
class HouseMLP(d2l.Module):
    """An MLP with one hidden layer, squared loss, and weight decay."""
    loss = d2l.LinearRegression.loss

    def __init__(self, num_hiddens, wd, lr):
        super().__init__()
        self.save_hyperparameters()
        self.net = nn.Sequential(nn.LazyLinear(num_hiddens), nn.ReLU(),
                                 nn.LazyLinear(1))

    def weight_init(self, module):
        if isinstance(module, nn.Linear):
            nn.init.kaiming_normal_(module.weight, nonlinearity='relu')
            nn.init.zeros_(module.bias)

    def configure_optimizers(self):
        weights = [p for p in self.parameters() if p.dim() > 1]
        biases = [p for p in self.parameters() if p.dim() == 1]
        return torch.optim.SGD([{'params': weights, 'weight_decay': self.wd},
                                {'params': biases}], lr=self.lr)

make_mlp = lambda num_inputs, wd: HouseMLP(num_hiddens=64, wd=wd, lr=0.02)
```

```{.python .input #kaggle-house-price-mlp-model}
%%tab tensorflow
class HouseMLP(d2l.Module):
    """An MLP with one hidden layer, squared loss, and weight decay."""
    loss = d2l.LinearRegression.loss

    def __init__(self, num_hiddens, wd, lr):
        super().__init__()
        self.save_hyperparameters()
        # One initializer per layer: an instance repeats its random values
        he = lambda: tf.keras.initializers.VarianceScaling(
            2.0, 'fan_in', 'untruncated_normal')
        self.net = tf.keras.models.Sequential([
            tf.keras.layers.Dense(num_hiddens, activation='relu',
                                  kernel_initializer=he()),
            tf.keras.layers.Dense(1, kernel_initializer=he())])

    def configure_optimizers(self):
        optimizer = tf.keras.optimizers.SGD(self.lr, weight_decay=self.wd)
        optimizer.exclude_from_weight_decay(var_names=['bias'])
        return optimizer

make_mlp = lambda num_inputs, wd: HouseMLP(num_hiddens=64, wd=wd, lr=0.02)
```

```{.python .input #kaggle-house-price-mlp-model}
%%tab jax
def is_matrix(params):
    """Mask that selects the parameters with more than one dimension."""
    return jax.tree.map(lambda p: p.ndim > 1, params)

class HouseMLP(d2l.Module):
    """An MLP with one hidden layer, squared loss, and weight decay."""
    loss = d2l.LinearRegression.loss

    def __init__(self, num_inputs, num_hiddens, wd, lr, rngs=None):
        super().__init__()
        self.save_hyperparameters(ignore=['rngs'])
        rngs = nnx.Rngs(d2l.get_key()) if rngs is None else rngs
        he = nnx.initializers.variance_scaling(2.0, 'fan_in', 'normal')
        self.net = nnx.Sequential(
            nnx.Linear(num_inputs, num_hiddens, kernel_init=he, rngs=rngs),
            nnx.relu,
            nnx.Linear(num_hiddens, 1, kernel_init=he, rngs=rngs))

    def configure_optimizers(self):
        return optax.chain(
            optax.masked(optax.add_decayed_weights(self.wd), is_matrix),
            optax.sgd(self.lr))

make_mlp = lambda num_inputs, wd: HouseMLP(num_inputs, num_hiddens=64,
                                           wd=wd, lr=0.02)
```

现在在共享的 5 折划分 `folds` 上，让 `wd` 取遍 `wds = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]`，并把平均的训练均方根误差和验证均方根误差相对线性基线画出来：

```{.python .input #kaggle-house-price-mlp-select}
wds = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3]
mlp = {}
for wd in wds:
    print(f'weight decay {wd}: ', end='')
    mlp[wd] = k_fold(folds, lambda num_inputs: make_mlp(num_inputs, wd))
d2l.plot(wds, [[mlp[wd][0].mean() for wd in wds],
               [mlp[wd][1].mean() for wd in wds], [linear[1].mean()] * 6],
         'weight decay', 'RMSE', xscale='log', fmts=('C0-o', 'C1-o', 'k:'),
         legend=['MLP, training', 'MLP, validation', 'linear, validation'],
         legend_loc='outside', figsize=(4.5, 3))
```

按 5 折平均验证均方根误差最低的标准选出权重衰减 `best` 之后，还可以查看逐折的配对差 `mlp[best][1] - linear[1]`，折抽样的噪声会在这个差里抵消：

```{.python .input #kaggle-house-price-mlp-paired}
best = min(wds, key=lambda wd: mlp[wd][1].mean())
print(f'weight decay {best}: MLP minus linear, per fold',
      np.round(mlp[best][1] - linear[1], 3))
```

这条交叉验证曲线是教科书式的 U 形：权重衰减太弱（`wd = 0.001`）会过拟合（overfitting）训练折（训练均方根误差 $\sim 0.09$，验证均方根误差 $\sim 0.15$–$0.18$，比线性回归更差）；中等的权重衰减（`wd = 0.03` 或 `0.1`）落在最合适的位置，验证均方根误差为 $\sim 0.13$–$0.14$（在大多数折上胜过线性基线）；衰减过强（`wd = 0.3`）则会欠拟合（underfitting）。

## 提交预测（Submitting Predictions）
:label:`subsec_kaggle_submission`

一旦 5 折交叉验证选出获胜的权重衰减 `best`，我们就在全部 $1{,}460$ 栋带标签的房屋上重新训练 `HouseMLP`（也可以把 5 个折模型做成集成（ensemble）；见练习 :exref:`ex_kaggle-house-fold-ensemble`），把训练集的平均对数价格 `data.offset` 加回去，取指数换成以美元计的预测，并保存 `submission.csv`：

```{.python .input #kaggle-house-price-submitting-predictions-on-kaggle}
data = KaggleHouse(raw_train, raw_test)
model = make_mlp(data.num_inputs, wd=best)
trainer = d2l.Trainer(max_epochs=100)
trainer.board.display = False
trainer.fit(model, data)
log_price = d2l.numpy(model(d2l.tensor(data.X_val))).reshape(-1) + data.offset
submission = pd.DataFrame({'Id': raw_test['Id'],
                           'SalePrice': np.exp(log_price)})
submission.to_csv('submission.csv', index=False)
submission.head()
```

## 小结

真实世界里的表格回归，取决于有纪律、且不泄漏的预处理：丢掉任意的行标识，把数值形式的类别编码改写成字符串，先用训练划分的均值和标准差把数值列标准化，再把缺失条目填成零，对类别特征做独热编码并带上显式的缺失指示，以及把对数变换后的目标相对训练均值做中心化。在同一组 $K = 5$ 的交叉验证折上评估全部候选模型——每一折都在自己的四折训练集上重新拟合预处理器——就能在模型正面比较时抵消折抽样的噪声。在埃姆斯房价数据上，调节 $\ell_2$ 权重衰减，能把一个有 22,000 个参数的 ReLU 多层感知机从过拟合（对数均方根误差 $\sim 0.15$–$0.18$）推进到越过线性基线（$\sim 0.15$），达到 $\sim 0.13$–$0.14$ 的对数均方根误差。不过在异构的表格特征上，梯度提升决策树（gradient-boosted decision tree）仍然是很强的竞争者（练习 :exref:`ex_kaggle-house-trees`）。

## 练习

1. [code] **均值填补（Mean imputation）。** `preprocess` 把每一个缺失的数值都换成该列在训练集上的均值。它以 `dummy_na=True` 调用 `pd.get_dummies`，还会为每一个类别特征增加一列缺失值指示。
    1. 在这份数据集里找出一个数值特征，其缺失相对于售价并不是随机的。
    1. 说明只做均值填补会给这个特征带来什么偏差，以及它会把受影响房屋的预测往哪个方向推移。然后判断：`preprocess` 已经生成的那些指示列，能否让线性模型消除这一偏差。
    1. 把均值填补换成中位数填补（median imputation），并另行给每个被填补的特征加一列二元的缺失指示。比较这三种做法的交叉验证误差。

    *改编自 Kaggle Learn 的
    [中级机器学习（Intermediate Machine Learning）](https://www.kaggle.com/learn/intermediate-machine-learning)
    练习 2。*
   :exlabel:`ex_kaggle-house-mean-imputation`

1. [code] **特征与目标的缩放（Scaling the features and the target）。** 从 `preprocess` 里去掉标准化。因为 `fillna(0)` 只对已经标准化的列填入列均值，所以改为显式地用训练集的列均值来填补缺失的数值。
    1. 用本节的学习率 $0.02$ 重新做线性模型的交叉验证，并描述训练损失。
    1. 在十倍的范围内，找出未标准化的线性模型能够训练而不发散（divergence）的最大学习率。把它在 $100$ 轮之后的交叉验证误差与标准化流水线的结果相比较，并解释这两项观察。
    1. 恢复标准化，但在对数价格上训练时不要减去它们的均值。把 $100$ 轮之后的交叉验证误差与中心化目标的结果相比较，并解释差别。
    1. 沿用本节的流水线，在每一轮之后记录线性模型的验证均方根误差，以及它在验证折上残差（residual）的均值。在均方根误差跃升的那些轮里，移动了的是什么？每栋房屋恰好有 44 个取值为 1 的独热特征（若把偏置也算上，则有 45 个取值为 1 的输入）。解释为什么随机梯度下降走出一步时，平均预测的变化比任何一个单独权重的变化都大，并检验把学习率减半能否去掉这些跃升。
   :exlabel:`ex_kaggle-house-scaling`
1. [code] **梯度提升树（Gradient-boosted trees）。** 在这样的表格数据上，决策树（decision tree）的集成往往比神经网络（neural network）预测得更好 :cite:`Grinsztajn.Oyallon.Varoquaux.2022,Shwartz-Ziv.Armon.2022`。把一个梯度提升树模型（例如 scikit-learn 的 `GradientBoostingRegressor`，若已安装也可以用 XGBoost 或 LightGBM）拟合到 `folds` 里每一折训练行的中心化对数价格上，并计算它在每一折上的验证均方根误差。把平均值与本节各个模型的结果相比较。数据的哪些性质更利于树？
   :exlabel:`ex_kaggle-house-trees`
1. [code] **目标泄漏（Target leakage）。** 一个特征若只在被预测的事件之后才被记录，或正是因为该事件才被记录，就会抬高验证分数，却帮不上已经部署（deployment）的模型。
    1. 在这份数据集的原始特征里，至少找出一个有理由认为只能在房屋售出之后才填写的特征，并解释为什么交叉验证发现不了这个问题。
    1. 用实验核验这个机制：加入一个等于对数售价再加上微小高斯（Gaussian）噪声（noise）的合成（synthetic）特征，重新做交叉验证，并报告验证均方根误差的变化。

    *改编自 Kaggle Learn 的
    [中级机器学习](https://www.kaggle.com/learn/intermediate-machine-learning)
    练习 7。*
1. [code] **折集成与重新训练（Fold ensembling versus retraining）。**
   :numref:`subsec_kaggle_submission` 在全部房屋上重新训练选出的多层感知机。另一种做法是：交叉验证期间训练的五个模型，各自用自己那一轮的预处理去预测测试房屋，再把它们的对数价格预测加以平均。
    1. 实现这种按折的集成，并把集成的预测与重新训练所得模型的预测都提交上去。把两个排行榜（leaderboard）分数相互比较，再与交叉验证的均方根误差比较。
    1. 集成里的每个模型只在五分之四的房屋上训练。为什么集成仍然可能比在全部房屋上重新训练的模型预测得更好？
    1. 解释为什么重新训练所得模型的训练误差（training error）不能代替交叉验证的估计。
   :exlabel:`ex_kaggle-house-fold-ensemble`
1. [code] **目标编码（Target encoding）。** ● *目标编码*把类别列的每一个类别替换为该类别中训练行的平均对数售价，于是这个特征只占一列，而不是像 `preprocess` 那样每个类别占一列。
    1. 对类别数超过十的每一个类别列改做目标编码，而不做独热编码；类别均值由每一折的训练行算出。给那些在这些行里没有出现的类别赋上全体训练行的均值，并像数值特征那样把编码后的列标准化。把交叉验证误差与独热编码的结果相比较。
    1. 上面的编码在计算每个训练行的取值时，所用的均值包含了该行自己的标签。改为把训练行放到折外去编码：把每一折的训练行分成五份，每一份用其余四份算出的类别均值来编码。把交叉验证误差与样本内（in-sample）编码的结果相比较，并解释类别的大小如何影响两种编码之间的差别。

1. **几何平均（Geometric averaging）。** ● $K$ 个模型组成的集成若预测一栋房屋的对数价格 $z_1, \ldots, z_K$，可以在取指数之前先把它们平均，这在价格空间里相当于几何平均。
    1. 比较 $\exp\bigl(\frac{1}{K}\sum_{k=1}^K z_k\bigr)$ 与价格空间中的平均 $\frac{1}{K}\sum_{k=1}^K e^{z_k}$。说明二者之中哪一个永远不超过另一个，并指出它们何时相等。
    1. 设 $\log y$ 是这栋房屋的真实对数价格。证明对数空间中的平均满足

       $$\Bigl(\log y - \frac{1}{K}\sum_{k=1}^K z_k\Bigr)^2 \leq \frac{1}{K}\sum_{k=1}^K \left(\log y - z_k\right)^2.$$

       判断价格空间平均的对数，是否对所有预测 $z_1, \ldots, z_K$ 都满足同一个界。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/106)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/107)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/237)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17988)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §4.7]{.kicker}

在 Kaggle 上预测房价：端到端的表格机器学习<br>**对数均方根误差指标 · 无泄漏的预处理 · 共享的 5 折交叉验证 · 带权重衰减的多层感知机 · 提交**
:::
:::

::: {.slide title="从干净的图像网格到杂乱的表格数据"}
[综合实战的挑战]{.kicker}

::: {.cols .vc}
::: {.col}
- **稀缺而异构的数据：** 带标签的埃姆斯房屋只有 $1{,}460$ 栋（另有 $+1{,}459$ 栋测试房屋），落在 $79$ 个混杂的列上（把 `MSSubClass` 改写之后，$35$ 个数值列跨越 $10^0$–$10^5$，$44$ 个类别列，且 $19$ 列含有 `NaN`）。
- **相对的评价指标：** 售价跨越 $\$34.9\textrm{k}$–$\$755\textrm{k}$（范围为 $22\times$），并用**对数均方根误差**打分。
- **过拟合风险（每栋房屋 $\sim 19$ 个参数）：** 独热展开后有 $345$ 个特征，无泄漏的预处理、5 折交叉验证和 $\ell_2$ 权重衰减都必不可少。
:::

::: {.col .fig .big}
@fig:ch04-mlp-images-vs-tabular
:::
:::
:::

::: {.slide title="查看原始的埃姆斯房价表"}
[原始数据的结构]{.kicker}

经由 `read_house_prices()` 载入 CSV 表，可以看到 $1{,}460 \times 81$ 的训练行（`Id`、$79$ 个特征、`SalePrice`）和 $1{,}459 \times 80$ 的测试行：

@!kaggle-house-price-data-preprocessing-1

- **数值，以及伪装成数值的类别编码：** `LotFrontage` 是以英尺计的实际长度（有 $259$ 行 `NaN`），而 `MSSubClass` 用整数（$20, 60, 90, \ldots$）编码住宅样式（一层、二层、双拼），必须转换成 `str`。
- **有信息的缺失：** 在许多类别属性（例如 `PoolQC` 或 `Alley`）里，`NaN` 不是记录错误；它表示物理上没有游泳池或巷道。
- **行标识的陷阱：** 列 `Id`（$1, 2, \ldots, 1460$）不携带任何预测信号，必须在训练前丢掉，这样模型才无法记住行的下标。
:::

::: {.slide title="为什么 Kaggle 用对数均方根误差而不是美元均方根误差打分"}
[竞赛指标]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{log-RMSE} = \sqrt{\frac{1}{n}\sum_{i=1}^n \bigl(\log y_i - \log \hat{y}_i\bigr)^2}$$

- **百分比误差的读法：** 因为 $\log(\hat{y}/y) \approx (\hat{y} - y)/y$，对数均方根误差 $0.135$ 意味着预测通常落在真实价格的 $e^{\pm 0.135} \approx \pm 14\%$ 之内，而且各个价位都是如此。
- **与损失直接对齐：** 在均方误差（mean squared error）下预测 $z_i = \log y_i$，优化的正是竞赛指标的平方。
:::

::: {.col .fig}
@fig:ch04-mlp-log-rmse-metric
:::
:::
:::

::: {.slide title="第 1、2 步：标准化与均值填补"}
[无泄漏的预处理]{.kicker}

::: {.cols .vc}
::: {.col}
$$x_{ij} \leftarrow \frac{x_{ij} - \hat{\mu}_j}{\hat{s}_j}, \qquad \hat{\mu}_j, \hat{s}_j \textrm{ from train ONLY}$$

- **单位方差缩放：** 把每一个数值特征标准化到零均值、单位方差，就使全部权重 $w_j$ 在 $\frac{\lambda}{2}\|\mathbf{W}\|_{\textrm{F}}^2$ 下处于同等地位。
- **填零等于填均值：** 用 $\hat{\mu}_j, \hat{s}_j$ 标准化之后，把缺失条目替换成 `fillna(0)`，填入的正是训练集均值，而且没有泄漏。
:::

::: {.col .fig}
@fig:ch04-mlp-leakage-free-std
:::
:::
:::

::: {.slide title="第 3、4 步：带缺失列的独热编码"}
[无泄漏的预处理]{.kicker}

::: {.cols .vc}
::: {.col}
- **保留有信息的 `NaN`：** `pd.get_dummies(df, dummy_na=True)` 为每一个出现过的类别建立二元指示列，并另加一列显式的 `_nan`（例如没有游泳池的房屋 `PoolQC_nan = 1`）。
- **列名对齐（`reindex`）：** 测试集里从未在 `train` 中出现的类别会被丢掉，而 `train` 中有、`test` 中没有的类别则填成 $0$（`reindex(columns=train_cols, fill_value=0)`）。
:::

::: {.col .fig .big}
@fig:ch04-mlp-onehot-nan
:::
:::
:::

::: {.slide title="完整的无泄漏预处理流水线"}
[预处理代码]{.kicker}

四个步骤全部只在 `train` 上拟合，并以同样的方式变换 `*others`（`val` 或 `test`），把 $79$ 个原始属性展开成 $345$ 个 `float32` 特征：

@kaggle-house-price-data-preprocessing-2

@!kaggle-house-price-data-preprocessing-3
:::

::: {.slide title="KaggleHouse 中的目标中心化"}
[目标归一化（normalization）]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么要把 $\log y \approx 12.02$ 中心化？** 初始化之后的网络，输出一开始靠近 $0$。若目标停在 $12.02$ 附近，初始的均方误差就是 $12^2 = 144$，早先的若干轮都耗在挪动输出偏置上。
- **零均值目标（$y_i - \bar{y}_{\textrm{train}}$）：** 减去 `self.offset` 之后，第 0 步的均方根误差从 $\approx 0.40$ 开始；预测时，在 `np.exp(pred + data.offset)` 之前把 `self.offset` 加回去。
:::

::: {.col .fig .big}
@fig:ch04-mlp-target-centering
:::
:::
:::

::: {.slide title="无泄漏的共享 5 折交叉验证"}
[模型选择的规程]{.kicker}

带标签的房屋只有 $1{,}460$ 栋。单独一份 $20\%$ 的验证划分（$292$ 栋），对数均方根误差的折间标准误就有数个百分之一，比相互竞争的模型之间的差距还大。

::: {.cols .vc}
::: {.col}
- **5 折划分（`k_fold_data`）：** 把 `raw_train` 打乱一次，分成 $K = 5$ 折，每折 $292$ 栋房屋。
- **折内的预处理：** 每一折实例化自己的 `KaggleHouse(train_4_folds, val_1_fold)`，只在它的 $1{,}168$ 栋训练房屋上重新拟合 $\hat{\mu}, \hat{s}$、哑变量（dummy）列和 `offset`。
- **用共享折做配对比较：** 在*完全相同的 5 折*上评估每一个候选模型，成对作差时就会抵消折抽样的噪声。
:::

::: {.col .fig .big}
![](../img/mdl-mlp-kfold.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="为线性回归基线做基准测试"}
[基线模型]{.kicker}

在调节多层感知机之前，我们先在 $5$ 折上为 `d2l.LinearRegression` 做基准测试（$100$ 轮，批量大小 $64$，学习率 $\eta = 0.02$，对最后 $5$ 轮取平均，以平滑单轮随机梯度下降的噪声）：

@!kaggle-house-price-a-linear-baseline-1

- **基线的表现：** 训练对数均方根误差为 $\sim 0.11$，**验证对数均方根误差为 $\sim 0.15$**（典型价格误差 $\sim 15\%$），各折从 $\sim 0.12$ 到 $\sim 0.19$ 不等（因为某一折里有几栋离群（outlier）的豪宅）。
:::

::: {.slide title="构建 HouseMLP：64 个 ReLU 单元与权重衰减"}
[正则化的多层感知机架构]{.kicker}

`HouseMLP`（$345 \to 64 \to 1$，$\sim 22{,}200$ 个参数）：He 初始化，权重衰减只加在权重上：

@kaggle-house-price-mlp-model
:::

::: {.slide title="交叉验证权重衰减：U 形曲线"}
[超参数（hyperparameter）扫描]{.kicker}

::: {.cols .vc}
::: {.col}
- 在我们的 $5$ 个共享折上，把 `wd` 扫过 $\{0.001, \ldots, 0.3\}$，会画出一条教科书式的 U 形曲线：
- **正则化不足（`wd = 0.001`）：** 在 $1{,}168$ 栋训练房屋上过拟合（训练均方根误差 $\sim 0.09$），把验证均方根误差推到 $\sim 0.15$–$0.18$，并不比线性回归更好。
- **最合适的位置（`wd = 0.03` 或 `0.1`）：** 约束权重的范数（norm），使验证均方根误差降到 **$\sim 0.13$–$0.15$**，胜过线性基线。
- **正则化过强（`wd = 0.3`）：** 把权重收得太猛，训练划分和验证划分都欠拟合（$\sim 0.17$）。
:::

::: {.col .fig}
@!kaggle-house-price-mlp-select[out=2]
:::
:::
:::

::: {.slide title="交叉验证权重衰减（续）"}
[打印出的扫描]{.kicker}

对每一个权重衰减：在 $5$ 折上的训练与验证均方根误差均值，以及逐折验证均方根误差的范围：

@!kaggle-house-price-mlp-select[out=1]
:::

::: {.slide title="相对线性基线的逐折配对比较"}
[统计核对]{.kicker}

因为两个模型是在完全相同的 $5$ 折上评估的，我们可以查看每一折上的配对差 $\textrm{RMSE}_{\textrm{MLP}} - \textrm{RMSE}_{\textrm{linear}}$：

@!kaggle-house-price-mlp-paired

- **用配对来降低方差（variance）：** 尽管折与折之间的验证均方根误差会随划分相差 $\pm 0.04$（取决于哪一折留出了不寻常的豪宅成交），配对差几乎在每一折上都偏向正则化的多层感知机，把平均验证均方根误差降低 $\sim 0.006$–$0.014$。
- **表格数据上的现实核对：** 我们这个正则化的 64 单元多层感知机，平均只比线性回归好 $\sim 0.01$ 的对数均方根误差；在异构的表格数据上，梯度提升决策树（XGBoost / LightGBM）仍然是强劲的竞争者（见练习）。
:::

::: {.slide title="在全部 1,460 栋房屋上重新训练并写出 submission.csv"}
[最终的提交流水线]{.kicker}

一旦 5 折交叉验证选出最佳的权重衰减 `best`，我们就拟合一个新的 `KaggleHouse(raw_train, raw_test)` 预处理器，并在**全部 $1{,}460$ 栋带标签的房屋**上把 `HouseMLP` 重新训练 $100$ 轮：

@!kaggle-house-price-submitting-predictions-on-kaggle

- **还原中心化并取指数：** 把 `data.offset` 加回预测出的中心化对数价格，再施加 `np.exp(...)`，就把对数预测换回美元，写入 `submission.csv`。
:::

::: {.slide title="概念检查：泄漏、对数均方根误差与选择偏差"}
[检查]{.kicker}

检验你对端到端表格建模的掌握：

1. **对数均方根误差的相对性：** 房屋 A 以 $\$100{,}000$ 成交，预测为 $\$125{,}000$；房屋 B 以 $\$400{,}000$ 成交，预测为 $\$500{,}000$。比较它们的美元平方误差，以及对数价格的平方误差。
2. **隐蔽的数据泄漏：** 假设有人在拆成 $5$ 个交叉验证折*之前*，先对全部 $1{,}460$ 行运行一次 `preprocess(raw_train)`。有哪两个统计量从验证折泄漏进了训练？
3. **模型选择中的赢家诅咒（winner's curse）：** 当我们在 5 折上、从 $M$ 个超参数候选里挑出最低的验证均方根误差时，这个获胜分数是测试集均方根误差的无偏估计（unbiased estimate）吗？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **对数误差相等：** 美元平方误差相差 $16\times$（$\$25\textrm{k}^2$ 对 $\$100\textrm{k}^2$），但两者的比值都是 $\hat{y}/y = 1.25$，对数平方误差完全相同，都是 $(\log 1.25)^2 \approx 0.223^2 \approx 0.050$。
2. **泄漏的统计量：** 验证折的特征均值和标准差（用于缩放和均值填补的 $\hat{\mu}_j, \hat{s}_j$），以及类别集合，都会泄漏进每一个训练折。
3. **向下的选择偏差（selection bias）：** 不是。$\mathbb{E}[\min_{m=1\dots M} \hat{R}_m] \le \min_m \mathbb{E}[\hat{R}_m]$。$M = 6$ 个候选、只有 $5$ 折时，这种乐观偏差很小；但若超参数试验多达数百次，就需要单独留出（held-out）一份测试划分。
:::
:::

::: {.slide title="小结：Kaggle 上的端到端表格流水线"}
[要点]{.kicker}

| 流水线阶段 | 实现选择 | 数学 / 统计依据 | 所避免的陷阱 |
|:--|:--|:--|:--|
| **指标与目标** | 在均方误差下预测 $z_i = \log y_i - \bar{z}_{\textrm{train}}$ | $\sqrt{\textrm{MSE}(\log y, \log \hat{y})} = \textrm{log-RMSE}$（$\approx \%$ 误差） | 美元均方误差过度看重豪宅；未中心化的 $\log y \approx 12$ 会拖慢第 1 轮 |
| **类型规范** | 丢掉 `Id`；把 `MSSubClass` 转成 `str` | 行标识是任意的；数值编码是名义类别（nominal category） | 避免记住行的次序，或把双拼编码当成 $90 = 4.5 \times 20$ |
| **数值缩放** | $x_{ij} \leftarrow (x_{ij} - \hat{\mu}_{\textrm{train}}) / \hat{s}_{\textrm{train}}$，然后 `fillna(0)` | 为随机梯度下降与 $\ell_2$ 惩罚（penalty）拉平特征尺度；$0 =$ 训练均值 | 在全表上计算 $\hat{\mu}, \hat{s}$ 会泄漏验证集与测试集的分布（distribution） |
| **类别特征** | `get_dummies(dummy_na=True)` + `reindex` | 每个类别一个二元指示，外加显式的 `_nan` 列（$345$ 列） | 保留有信息的缺失（例如 `PoolQC = NaN` 表示没有游泳池） |
| **模型选择** | 在共享折上做 5 折交叉验证（`k_fold`） | 对 $5$ 份验证划分取平均（每份 $292$ 栋）；使用配对差 | 单独一份 $292$ 栋房屋的划分会波动数个百分之一；未经正则化的多层感知机会过拟合（$0.16$） |
| **提交** | 以 `wd = best` 在全部 $1{,}460$ 栋房屋上重新训练 | $\hat{y} = \exp(\hat{z} + \bar{z}_{\textrm{train}})$ 恢复美元尺度 | 重新训练所得模型的训练误差并不是有效的泛化（generalization）估计 |
:::
