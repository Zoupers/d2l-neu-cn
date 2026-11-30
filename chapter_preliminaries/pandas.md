```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

# 数据预处理（Data Preprocessing）
:label:`sec_pandas`

到目前为止，我们处理的都是合成数据，它们按照我们要求的任何形状和数据类型，作为现成的张量（tensor）到来。然而，要把深度学习（deep learning）用到实际应用中，我们必须从任意文件格式里抽出杂乱的数据，并把它预处理成干净的数值张量。把一张原始记录表变成模型（model）可用的张量，所需要的统计判断远多于*预处理*这个朴素的词所暗示的。

本节的运行示例是一张十套住宅销售的小表，记录房间数（`NumRooms`）、屋顶材料（`RoofType`）、以平方英尺计的建筑面积（`Area`），以及以美元计的售价（`Price`）。它虽然小，却展示了阻碍我们把原始表格数据直接送入神经网络（neural network）的三道障碍：

1. **缺失值（missing value）：** 十套住宅中有三套缺少房间数，四套缺少屋顶类型。
2. **类别（categorical）文本字段：** 屋顶类型被记成一个词（`Slate` 或 `Tile`），而神经网络只对数字做计算。
3. **不可公度的尺度：** 以平方英尺计的建筑面积在数值上大约是房间数的 $500$ 倍。

每一道障碍都要求做一个统计上的选择：丢弃不完整的行会扔掉表的大部分；把无序的屋顶类型编码成 `0, 1, 2` 会捏造出一种虚假的顺序；而不对面积做缩放，会让它主导距离和梯度（gradient）。[pandas](https://pandas.pydata.org/) 库 :cite:`McKinney.2010` 是 Python 处理表格数据的标准工具；下面我们按 :numref:`fig_pandas_pipeline` 中的预处理流水线（pipeline）逐步说明，把一份原始的逗号分隔值（comma-separated values, CSV）文件变成 `float32` 的特征（feature）张量与目标（target）张量。

![从文件到张量。`read_csv` 把文本文件载入一个带有空缺和文本列的数据框（DataFrame）；插补（imputation）、编码（encoding）和缩放（scaling）使每个条目都成为数字；`to_numpy` 把结果作为张量 `X` 和 `y` 交给框架（framework）。](../img/pandas-pipeline.svg)
:label:`fig_pandas_pipeline`

我们首先以惯用别名 `pd` 导入 `pandas`，导入 Python 的 `os` 模块以处理文件路径，并导入深度学习框架（最后一步把清洗后的表转换成张量时会用到它）。

:begin_tab:`mxnet`
与上一节一样，MXNet 的数组模块被导入为 `mnp`，这样 `np` 仍然表示标准 NumPy。
:end_tab:

```{.python .input #pandas-data-preprocessing}
%%tab mxnet
import os
import pandas as pd
from mxnet import np as mnp, npx
npx.set_np()
```

```{.python .input #pandas-data-preprocessing}
%%tab pytorch
import os
import pandas as pd
import torch
```

```{.python .input #pandas-data-preprocessing}
%%tab tensorflow
import os
import pandas as pd
import tensorflow as tf
```

```{.python .input #pandas-data-preprocessing}
%%tab jax
import os
import pandas as pd
from jax import numpy as jnp
```

## 加载与检视（Loading and Inspecting）

### CSV 文件（CSV Files）

CSV 文件以纯文本存储表格数据，第一行是列标题，此后每一行是一条用逗号分隔的记录。我们把十套住宅的数据集（dataset）写到 `../data/house_tiny.csv`，其中连续逗号之间的空字段（例如 `,Tile,2100,290000`）表示未记录的值：

```{.python .input #pandas-reading-the-dataset-1}
os.makedirs(os.path.join('..', 'data'), exist_ok=True)
data_file = os.path.join('..', 'data', 'house_tiny.csv')
with open(data_file, 'w') as f:
    f.write('''NumRooms,RoofType,Area,Price
3,Slate,1500,210000
,Tile,2100,290000
2,,850,127500
4,Slate,1940,258000
,,1200,168000
3,Tile,1650,225000
5,Slate,2600,375000
2,,900,142000
,Tile,1750,240000
4,,2050,295000''')
```

调用 `pd.read_csv` 会把文件解析为 pandas 的*数据框*，一张由具名且带类型的列组成的二维表，左侧空白处是从 $0$ 到 $9$ 的行索引：

```{.python .input #pandas-reading-the-dataset-2}
data = pd.read_csv(data_file)
data
```

请注意，`pandas` 会自动把每个空字段（以及 `NA` 这类标准记号）替换为 `NaN`（*非数*，not a number），作为*缺失值*的哨兵（sentinel）。

### 数据类型与汇总（Data Types and Summaries）

在修改新载入的数据集之前，用 `data.info()` 查看它的行数与列数、非缺失条目以及推断出的类型：

```{.python .input #pandas-knowing-your-data-1}
data.info()
```

在 $10$ 行中，`Area` 和 `Price` 是完整的（`int64`），`NumRooms` 有 $7$ 个观测条目（`float64`），`RoofType` 有 $6$ 个（`str`，或较旧 pandas 版本中的 `object`）。注意，`NumRooms` 统计的是整间的房间数，却被提升为 `float64`：在 IEEE 754 下，`NaN` 是一种浮点位模式，因此标准整数数组无法表示缺失条目。

对于数值列，`data.describe()` 报告观测条目上的计数、均值（mean）、样本标准差（sample standard deviation，即 `std`）、最小值、四分位数（quartile）和最大值：

```{.python .input #pandas-knowing-your-data-2}
data.describe()
```

`NumRooms` 的范围是 $2$ 到 $5$（均值 $3.29$），而 `Area` 的范围是 $850$ 到 $2{,}600$ 平方英尺（均值 $1{,}654$），`Price` 从 $\$127{,}500$ 到 $\$375{,}000$。

### 分开输入与目标（Separating Inputs and Targets）

在监督学习（supervised learning）中，我们根据其余的*输入*（*特征*）列（`NumRooms`、`RoofType`、`Area`）预测一个指定的*目标*（或*标签*（label））列，这里是 `Price`。事先把特征与目标分开，可以防止随后的特征变换触碰目标，或把目标泄漏进特征。通过 `.iloc` 做基于 $0$ 的位置切片，`data.iloc[:, :3]` 选取前三列，`data.iloc[:, 3]` 选取第四列：

```{.python .input #pandas-separating-inputs-and-targets-1}
inputs, targets = data.iloc[:, :3], data.iloc[:, 3]
list(inputs.columns), targets.name
```

位置切片很紧凑，但在生产流水线中，插入或重排一列 CSV 会让 `data.iloc[:, 3]` 悄悄抓到错误的目标；按名称选取（`targets = data['Price']` 与 `inputs = data.drop(columns='Price')`）可以避免这一风险（练习 1）。

## 清洗与编码（Cleaning and Encoding）

### 缺失值（Missing Values）

缺失值经常在传感器掉线、受访者跳过问题或历史记录未曾被记下时出现。把 `.isna()` 与 `.sum()` 链式调用，可以数出每一列中的缺失条目（`True` 计为 $1$）：

```{.python .input #pandas-handling-missing-values-1}
inputs.isna().sum()
```

有三种标准策略，各自带有不同的统计权衡（:numref:`fig_pandas_missing`）：

* **删除（deletion）**丢掉每一个含有缺失值的行（或列）。它实现起来毫不费力，但会牺牲数据，并且当值并非完全随机缺失（missing completely at random）时，会使幸存样本产生选择偏差（selection bias），例如单间公寓不成比例地省略房间数。
* **插补**用列均值或中位数（median）之类的估计替换每个 `NaN`，保留每一行，代价是代入近似值，从而缩小该列表面上的离散程度。
* **缺失指示（missingness indicator）**把插补与一个额外的二元（$0/1$）列配对，该列记录每个条目*当初是否*缺失，使模型能够利用有信息量的缺失性（例如，未报告的房间数主要出现在豪华地产上），代价是每个被插补的列多一个特征。

![缺失房间数的三种处理，针对 `NumRooms` 的前四行。删除丢掉该行。插补填入七个观测计数的均值 $23/7 \approx 3.29$。缺失指示填入同一个均值，并增加一列，记录空缺所在的位置。](../img/pandas-missing.svg)
:label:`fig_pandas_missing`

在我们这张十套住宅的表上，删除行（`inputs.dropna()`）会留下极少的数据：

```{.python .input #pandas-handling-missing-values-2}
len(inputs.dropna()), len(inputs)
```

丢掉不完整的行会丢弃 $10$ 套住宅中的 $6$ 套（数据集的 $60\%$），因此我们改为插补。调用 `inputs.fillna(inputs.mean(numeric_only=True))` 会把每个数值 `NaN` 替换为该列观测条目的均值（当异常值（outlier）拉偏均值时，中位数更可取），同时把文本列 `RoofType` 留给下一步的类别处理：

```{.python .input #pandas-handling-missing-values-3}
inputs = inputs.fillna(inputs.mean(numeric_only=True))
inputs
```

行 $1$、$4$ 和 $8$ 现在的值是 $23/7 \approx 3.285714$，即七个观测房间数的平均。没有哪套真实的房子有 $3.29$ 间房；插补均值充当一个中性的统计占位符。

### 类别特征（Categorical Features）

把缺失条目算作一个单独的状态，`RoofType` 落入三个无序类别：`Slate`、`Tile` 或 `NaN`。赋予单一整数编码，例如 $\textrm{Slate} = 0$、$\textrm{Tile} = 1$ 和 $\textrm{missing} = 2$，会迫使特征的任何线性组合把 `Tile` 看成介于 `Slate` 与未记录屋顶之间的中点，从而强加一种人为的度量与顺序。

*独热编码*（one-hot encoding），又称*虚拟变量编码*（dummy variable encoding），避开这个陷阱：把一个有 $k$ 个类别的列替换为 $k$ 个二元（$0/1$）指示列，把活跃类别的条目设为 $1.0$，其余 $k - 1$ 个条目设为 $0.0$。在 `pandas` 中，`pd.get_dummies` 编码所有字符串列与类别列，同时保持数值列不变；`dummy_na=True` 增加一个显式的 `RoofType_nan` 缺失指示，`dtype=float` 存储的是 $0.0/1.0$ 浮点数，而不是布尔值：

```{.python .input #pandas-encoding-categorical-features-1}
inputs = pd.get_dummies(inputs, dummy_na=True, dtype=float)
inputs
```

在每一行中，`RoofType_Slate`、`RoofType_Tile` 与 `RoofType_nan` 之和为 $1.0$（因此与截距偏置（bias）并置时有一列是冗余的；同样，没有缺失值的二状态列只需要一个 $0/1$ 指示）。独热编码适合类别数不多的情形，而拥有数万个类别的列（例如邮政编码、用户 ID 或词表（vocabulary）中的词）则改为映射到紧凑的可学习*嵌入*（embedding）（:numref:`sec_rnn`）。

## 缩放与转换（Scaling and Converting）

### 标准化（Standardization）

尽管 `inputs` 的每一列现在都是数值，`NumRooms` 和 `Area` 却处在互不兼容的测量尺度上：在原始单位下，相差 $2$ 间房在数值上比 $3$ 平方英尺更小。未缩放的面积会主导欧氏距离和权重（weight）惩罚；而且正如我们将在 :numref:`sec_linear_scratch` 与 :numref:`chap_optimization` 中看到的，跨数量级的尺度差距会把损失（loss）曲面拉成狭窄的山谷，从而拖慢梯度下降（gradient descent）。

*标准化*（*z 分数归一化*，z-score normalization）把连续特征放到共同尺度上，将每个条目 $x$ 映射为

$$\frac{x - \mu}{\sigma},$$

其中 $\mu$ 是该列的样本均值，$\sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \mu)^2}$ 是它的样本标准差（贝塞尔（Bessel）的 $n - 1$ 分母在 :numref:`sec_prob` 中推导）。每一个标准化后的列都具有均值 $0$ 和标准差 $1$，以无量纲的标准差来度量观测，无论面积当初是用平方英尺还是平方米记录的。因为我们的独热指示已经落在 $\{0, 1\}$ 中，我们只标准化 `['NumRooms', 'Area']`：

```{.python .input #pandas-numerical-features-1}
numerical = ['NumRooms', 'Area']
mu, sigma = inputs[numerical].mean(), inputs[numerical].std()
inputs[numerical] = (inputs[numerical] - mu) / sigma
inputs
```

行 $6$（$5$ 间房，$2{,}600$ 平方英尺）现在读作 $(1.89, 1.70)$，在两个维度上都大约高于平均 $1.7$ 到 $1.9$ 个标准差，而行 $1$、$4$ 和 $8$ 中三个均值插补的房间数则位于 $0.0$。注意 :numref:`fig_pandas_imputation_spread` 所示的副作用：把三行插补值放在 $\mu$ 上，对 $\sigma$ 的分子贡献为零，同时把 $n$ 从 $7$ 提高到 $10$，使房间数的标准差从 $1.11$ 缩到 $0.91$，并抬高了观测到的 $z$ 分数（行 $6$ 上从 $1.54$ 到 $1.89$）。

![均值插补前后的房间数。三个插补计数（橙色）全都落在七个观测值的均值 $\mu$ 上，因此这一列比它的来源数据更不分散：标准差从 $1.11$ 降到 $0.91$。](../img/pandas-imputation-spread.svg)
:label:`fig_pandas_imputation_spread`

每当数据集被分成*训练集*（training set）和*测试集*（test set）时，有一条方法论规则至关重要：**所有预处理统计量，包括插补均值或中位数、类别词表，以及标准化所用的 $(\mu, \sigma)$，都必须只在训练集上拟合**，再原样应用到测试集（:numref:`fig_pandas_leakage`）。在合并后的数据集上拟合统计量，会把留出的测试划分中的信息泄漏进训练（*数据泄漏*，data leakage），并抬高测试得分；我们在 :numref:`sec_kaggle_house` 的一个完整房地产基准（benchmark）上执行这条规则（另见练习 4）。

![拟合与划分的顺序。（a）在全部行上拟合的统计量已经见过测试集，因此测试得分会过于乐观。（b）只在训练划分上拟合的统计量被原样应用到两个划分，测试集保持未被见过。](../img/pandas-leakage-split.svg)
:label:`fig_pandas_leakage`

### 转换为张量（Conversion to Tensors）

最后，`.to_numpy(dtype='float32')` 把清洗后的列提取为连续的 32 位浮点 NumPy 数组（从 pandas 默认的 `float64` 向下转换），供我们框架的张量构造器使用（:numref:`sec_ndarray`）：

```{.python .input #pandas-conversion-to-tensor-format}
%%tab mxnet
X = mnp.array(inputs.to_numpy(dtype='float32'))
y = mnp.array(targets.to_numpy(dtype='float32'))
X.shape, X.dtype, y.shape, y.dtype
```

```{.python .input #pandas-conversion-to-tensor-format}
%%tab pytorch
X = torch.tensor(inputs.to_numpy(dtype='float32'))
y = torch.tensor(targets.to_numpy(dtype='float32'))
X.shape, X.dtype, y.shape, y.dtype
```

```{.python .input #pandas-conversion-to-tensor-format}
%%tab tensorflow
X = tf.constant(inputs.to_numpy(dtype='float32'))
y = tf.constant(targets.to_numpy(dtype='float32'))
X.shape, X.dtype, y.shape, y.dtype
```

```{.python .input #pandas-conversion-to-tensor-format}
%%tab jax
X = jnp.array(inputs.to_numpy(dtype='float32'))
y = jnp.array(targets.to_numpy(dtype='float32'))
X.shape, X.dtype, y.shape, y.dtype
```

特征矩阵 `X` 的形状是 `(10, 5)`（$10$ 套住宅，由 $2$ 个标准化数值特征加上 $3$ 个屋顶类型指示组成），目标向量（vector）`y` 的形状是 `(10,)`，二者都是 `float32`。生产流水线常常会连接多张关系表，并在到达这一步之前筛查损坏的记录或哨兵编码（例如用 `-9999` 表示未知坐标）；一旦组装成设计矩阵（design matrix）$\mathbf{X}$，数据就流入下一节的线性代数运算。

## 小结

真实世界的表格数据集几乎总是带着缺失值、类别文本字段，以及测量尺度相差极大的数值列到来，而神经网络需要干净的 `float32` 张量。使用 `pandas`，我们用 `read_csv` 把 CSV 文件载入数据框，用 `info()` 和 `describe()` 检视列类型、缺失值计数和取值分布，并在一开始就把目标列与输入特征分开。缺失值可以通过删除、插补（例如用训练集的均值或中位数填补数值空缺）或缺失指示列来处理。无序的类别列经由独热编码（`get_dummies`）转换成二元（$0/1$）指示列，以避免编造出数值顺序，连续数值列则用只在训练划分上计算的统计量标准化为零均值和单位方差（$x \mapsto (x - \mu)/\sigma$）。最后，`.to_numpy(dtype='float32')` 把清洗后的数据框直接接到深度学习框架的张量。

## 练习

1. [code] **按名称选取列与按位置选取列。** 在本节中，我们用整数位置 `data.iloc[:, :3]` 和 `data.iloc[:, 3]` 把 `data` 分成特征和目标。假设 `house_tiny.csv` 的更新版本在 `Area` 和 `Price` 之间插入了一个新列 `YearBuilt`。
    1. 位置划分 `data.iloc[:, :3]` 和 `data.iloc[:, 3]` 会在更新后的文件里把什么放进 `inputs` 和 `targets`？本节其后的任何一行代码会抛出异常，还是流水线会悄悄训练一个预测错误目标的模型？
    1. 用列名重写特征/目标划分（例如经由 `data['Price']` 和 `data.drop(...)`），使得无论列的顺序如何、也无论是否新增了特征，`targets` 总是抽出 `Price`，`inputs` 保留所有其他列。细节请查阅 pandas 用户指南中的[索引与选取数据](https://pandas.pydata.org/docs/user_guide/indexing.html)。

1. [code] **比较插补策略。** 在三种不同方案下插补 `NumRooms` 中的缺失条目：（i）均值插补，（ii）中位数插补，（iii）均值插补再加一个二元的 `NumRooms_isna` 指示列。
    1. 对均值插补和中位数插补，分别计算填补后 `NumRooms` 列的样本均值和样本标准差，把它们与原来 $7$ 个观测值的均值和标准差比较，并解释标准差为什么沿它所呈现的方向变化。
    1. 假设在一个更大的房地产数据集中，`NumRooms` 主要在豪华宅邸上未被报告。仅在均值插补下，模型对这些宅邸看到的房间数是多少？解释线性模型（它把价格预测为输入列的加权和再加上一个偏置）如何利用额外的 `NumRooms_isna` 指示列来补偿这种系统性的低估。
    1. 清楚地陈述三种处理（删除、单独的均值插补、带指示的插补）各自对导致值缺失的机制做了什么统计假设。

    *改编自 Kaggle Learn 的[中级机器学习](https://www.kaggle.com/learn/intermediate-machine-learning)练习 2。*

1. **高基数（high-cardinality）类别特征。** 独热编码把一个有 $k$ 个不同类别的类别列扩展为 $k$ 个二元列（若 `dummy_na=True` 则为 $k + 1$ 个）。
    1. 假设一张有 $n = 10^6$ 套住宅的表含有一个 `ZipCode` 列，其中有 $k = 10^4$ 个不同的邮政编码，且没有缺失值。若所得的独热编码矩阵以 64 位浮点（`float64`）稠密（dense）存储，计算它占用多少吉字节，并说明其中非零条目占多大比例。
    1. 假设该表还包含一个 `ListingID` 列，每一行都有一个唯一的标识字符串。比较处理 `ListingID` 的三种可能方式：（i）独热编码，（ii）把每个 ID 映射到一个可学习的嵌入向量，（iii）完全丢掉该列。在每种处理下，模型能从 `ListingID` 学到什么，并且这些东西能泛化（generalization）到一套新上市的、其 `ListingID` 从未在训练集中出现过的房子？你应当选择哪种处理？

    *改编自 Kaggle Learn 的[中级机器学习](https://www.kaggle.com/learn/intermediate-machine-learning)练习 3。*

1. [code] **量化数据泄漏。** 在正文中，我们插补了缺失的 `NumRooms` 条目，并用在全部 $10$ 行上计算的样本均值和标准差标准化了 `NumRooms` 和 `Area`。现在把 `data` 划分为由前 $8$ 行组成的训练集（`data.iloc[:8]`）和由最后 $2$ 行组成的测试集（`data.iloc[8:]`）。
    1. 重新运行预处理流水线，使插补均值和标准化参数（$\mu$ 与 $\sigma$）*只在这 $8$ 个训练行上*计算，然后用这些训练参数原封不动地插补并标准化训练划分和测试划分。把所得的标准化测试行，与 $\mu$ 和 $\sigma$ 由全部 $10$ 行算出时得到的值相比较。
    1. 请精确说明，整表做法把留出测试住宅的哪些信息泄漏进了训练特征。
    1. 假设某个类别或数值特征在所有训练行上恰好取同一个常数值（因此它的训练标准差为 $\sigma = 0$），但在测试行上有变化。只在训练集上使用的标准化公式 $(x - \mu)/\sigma$ 在训练划分和测试划分上会产生什么？一个稳健的预处理流水线又该如何处理零方差特征？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/28)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/29)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/195)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/17967)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §1.2]{.kicker}

从原始表格数据到干净张量<br>**模式（schema）检视 · 缺失数据机制 · 独热编码 · z 分数标准化 · 数据泄漏**
:::
:::

::: {.slide title="原始表格数据为何不能直接进入神经网络（Why Raw Tabular Data Cannot Go Straight into a Neural Network）"}
[预处理流水线]{.kicker}

@fig:pandas-pipeline

::: {.cols}
::: {.col}
- **异构类型与空缺：** 真实世界的 CSV 日志混有数值列（`int64`、`float64`）、自由文本的类别字符串（`"Slate"`、`"Tile"`），以及未记录的 `NaN` 条目——而张量计算核（kernel）要求稠密、同质的浮点缓冲区。
- **不可公度的尺度：** 在我们的房价数据集中，`Area`（$\sim 10^3\text{ sq ft}$）大约比 `NumRooms`（$\sim 10^0$）大 $500\times$，若不缩放就会扭曲距离和梯度。
:::

::: {.col}
- **是统计判断，而不是样板代码：** 每一个预处理选择——丢掉还是插补 `NaN`、整数编码还是独热编码、整表缩放还是只在训练划分上缩放——都对下游模型能够学到什么施加一条显式的统计假设。
:::
:::
:::

::: {.slide title="把原始 CSV 记录载入数据框（Ingesting Raw CSV Records into a DataFrame）" layout="tall-output"}
[载入表格数据]{.kicker}

::: {.cols .vc}
::: {.col}
- **纯文本的表格存储：** CSV 文件以逗号分隔的字段每行存储一条记录；连续逗号之间的空字段（例如 `,Tile,2100,290000`）表示未记录的测量。
- **自动的哨兵解析：** `pd.read_csv` 把文本文件解析为带有具名且带类型的列的二维 `DataFrame`，并把空白条目替换为 `NaN`（*非数*）。
- **运行数据集（`house_tiny.csv`）：** 10 套住宅销售，记录 `NumRooms`、`RoofType`、建筑面积 `Area`（平方英尺）和售价 `Price`（美元）。
:::

::: {.col}
@pandas-reading-the-dataset-2
:::
:::
:::

::: {.slide title="审计模式类型与汇总统计（Auditing Schema Types and Summary Statistics）"}
[探索性检视]{.kicker}

::: {.cols}
::: {.col}
- **`data.info()` 揭示一个 IEEE 754 效应：** 尽管房间数是整数，`NumRooms` 仍被提升为 `float64`，因为标准整数数组无法表示浮点 `NaN` 位模式。

@-pandas-knowing-your-data-1

| 列 | 非空 | 数据类型 | 预处理角色 |
| :--- | :---: | :---: | :--- |
| `NumRooms` | 7 / 10 | `float64` | 连续特征（3 个 `NaN`） |
| `RoofType` | 6 / 10 | `str` | 类别特征（4 个 `NaN`） |
| `Area` | 10 / 10 | `int64` | 连续特征（完整） |
| `Price` | 10 / 10 | `int64` | 监督学习的目标标签 $y$ |
:::

::: {.col}
- **`data.describe()` 暴露观测条目之间的尺度差异**（$\bar{x}_{\text{Area}} = 1{,}654\text{ sq ft}$ 对 $\bar{x}_{\text{Rooms}} = 3.29$）：

@pandas-knowing-your-data-2
:::
:::
:::

::: {.slide title="先把输入特征（X）与目标标签（y）分开（Separating Input Features (X) from Target Labels (y) First）"}
[流水线规范]{.kicker}

::: {.cols .vc}
::: {.col}
- **在变换 $X$ 之前隔离 $y$：** 在插补或缩放*之前*把特征与目标 `Price` 分开，使目标的统计量永远不会泄漏进 $\mathbf{X}$。
- **按列名而不是按位置选取：** `data.drop(columns='Price')` 经得起那些会破坏 `.iloc[:, :3]` 的上游模式变更。

@pandas-separating-inputs-and-targets-1
:::

::: {.col .fig}
@fig:pandas-xy-split
:::
:::
:::

::: {.slide title="诊断缺失值：为何删除行很危险（Diagnosing Missing Values: Why Row Deletion Is Dangerous）"}
[缺失数据]{.kicker}

::: {.cols .vc}
::: {.col}
- **清点空缺（`isna().sum()`）：** 按列对布尔缺失掩码（mask）求和（`NumRooms`：缺失 3，`RoofType`：缺失 4）。
- **为何 `dropna()` 在实践中失败：**
  1. **样本损毁：** 丢掉不完整的行（`inputs.dropna()`）只保留 **10 套住宅中的 4 套**，丢弃我们数据集的 $60\%$。
  2. **选择偏差：** 只要值*并非*完全随机缺失（例如单间公寓或豪华地产不成比例地省略房间数），删除行就会使幸存样本产生偏差。

@pandas-handling-missing-values-1
:::

::: {.col .fig}
@fig:pandas-missing

@pandas-handling-missing-values-2
:::
:::
:::

::: {.slide title="数值插补与缺失指示特征（Numerical Imputation and Missingness Indicator Features）" layout="tall-output"}
[插补策略]{.kicker}

::: {.cols .vc}
::: {.col}
- **均值 / 中位数插补：** 用 $\mu_{\text{Rooms}} \approx 3.29$ 填补数值 `NaN`，但把插补行堆在 $\mu$ 上会缩小样本离散度 $\sigma$（$1.11 \to 0.91$）。
- **缺失指示（`is_na`）：** 增加一个二元 $0/1$ 标志，让线性权重在未记录的值携带信号时移动预测（例如豪华地产）。

@pandas-handling-missing-values-3
:::

::: {.col .fig}
@fig:pandas-imputation-shrinkage
:::
:::
:::

::: {.slide title="把类别特征编码为正交的独热向量（Encoding Categorical Features as Orthogonal One-Hot Vectors）"}
[类别表示]{.kicker}

::: {.cols .vc}
::: {.col}
- **为何整数 ID 在无序类别上失败：** 赋予 $\textrm{Slate}=0, \textrm{Tile}=1, \textrm{missing}=2$ 会迫使任何线性层（layer）$\mathbf{x}^\top \mathbf{w}$ 把 `Tile` 看成介于 `Slate` 与未记录屋顶之间的中点，从而发明一种虚假的顺序和度量距离。
- **$\mathbb{R}^K$ 中的独热基向量：** `pd.get_dummies(..., dummy_na=True, dtype=float)` 把 $K$ 个类别扩展为 $K$ 个正交的 $0/1$ 列（包括作为专用缺失通道（channel）的 `RoofType_nan`），使每个类别处于相等的欧氏距离 $\sqrt{2}$。
:::

::: {.col .fig .big}
@fig:pandas-onehot
:::
:::
:::

::: {.slide title="展开后的独热表与高基数极限（The Expanded One-Hot Table and High-Cardinality Limits）"}
[类别表示]{.kicker}

::: {.cols .vc}
::: {.col}
- **行和不变性：** 在每一行中，`Slate + Tile + nan = 1.0`，把类别放在 $\mathbb{R}^K$ 的正交角落上。
- **高基数极限：** 对于 $K = 50{,}000$ 个邮政编码或词元（token），独热向量有 $99.99\%$ 是零；改用学到的**嵌入** $\mathbf{E} \in \mathbb{R}^{K \times d}$（$d \ll K$）。
:::

::: {.col .fig}
@fig:pandas-categorical-pitfalls
:::
:::
:::

::: {.slide title="展开后的独热表（续）（The Expanded One-Hot Table (cont.)）"}
[代码中的独热编码]{.kicker}

`pd.get_dummies` 在 `dummy_na=True` 时，给每个 `RoofType` 类别（包括 `NaN`）各自一列 $0/1$：

@pandas-encoding-categorical-features-1
:::

::: {.slide title="特征缩放：未缩放的单位为何扭曲优化（Feature Scaling: Why Unscaled Units Distort Optimization）"}
[标准化]{.kicker}

::: {.cols .vc}
::: {.col}
- **单位不匹配：** 在原始单位下，$\Delta\text{Area} = 3\text{ sq ft}$ 在数值上压过 $\Delta\text{NumRooms} = 2\text{ rooms}$，从而扭曲欧氏距离、$L_2$ 权重衰减（weight decay）和梯度。
- **病态（ill-conditioned）山谷：** $500\times$ 的尺度差距拉长损失的黑塞矩阵（Hessian）$\nabla^2 \mathcal{L}$，迫使梯度下降以极小的学习率（learning rate）之字形前进。
- **z 分数标准化**把每个连续列中心化为**均值 $0$** 和**单位方差（$1$）**：
  $$z_i = \frac{x_i - \mu}{\sigma}, \qquad \sigma = \sqrt{\frac{1}{n-1}\sum_{i=1}^n (x_i - \mu)^2}$$
:::

::: {.col .fig .big}
@fig:pandas-scale
:::
:::
:::

::: {.slide title="标准化连续特征并保留二元指示（Standardizing Continuous Features While Preserving Binary Indicators）"}
[代码中的标准化]{.kicker}

::: {.cols .vc}
::: {.col}
- **只缩放连续特征：** 我们标准化 `['NumRooms', 'Area']`，同时让独热列 `RoofType_*` 保持在 $\{0.0, 1.0\}$ 上不动，使二元的有/无语义保持完整。
- **解读 $z$ 分数：** 第 6 行（5 间房，$2{,}600\text{ sq ft}$）映射为 $(+1.89, +1.70)$，表明该住宅在两个维度上都高于平均 $\approx 1.7\text{--}1.9\sigma$。
- **插补条目映射为 $0$：** 第 1、4、8 行用 $\mu_{\text{Rooms}}$ 填补，因此它们标准化后的房间数恒为 $0.0$。
:::

::: {.col}
@-pandas-numerical-features-1
:::
:::
:::

::: {.slide title="标准化连续特征（续）（Standardizing Continuous Features (cont.)）"}
[标准化后的表]{.kicker}

`NumRooms` 和 `Area` 现在存放的是 $z$ 分数；`RoofType_*` 指示保持它们的 $0/1$ 值：

@!pandas-numerical-features-1
:::

::: {.slide title="预处理的黄金法则：在训练集上拟合，再应用到测试集（The Golden Rule of Preprocessing: Fit on Train, Apply to Test）"}
[方法论不变量]{.kicker}

::: {.cols .vc}
::: {.col}
- **泄漏如何发生：** 在划分之前，于整张表上计算插补均值、类别模式或 $(\mu, \sigma)$，会把测试分布的统计量泄漏进训练特征。
- **只在 $\mathcal{D}_{\text{train}}$ 上拟合：** 冻结 $(\mu_{\text{train}}, \sigma_{\text{train}})$，并原样应用到 $\mathcal{D}_{\text{val}}$ 和 $\mathcal{D}_{\text{test}}$。
- **零方差防护：** 若 $\sigma_{\text{train}} = 0$，则钳制 $\sigma \leftarrow \max(\sigma, \epsilon)$，以避免除以零。
:::

::: {.col .fig .big}
@fig:pandas-leakage-split
:::
:::
:::

::: {.slide title="概念检查：找出数据泄漏与编码错误（Concept Check: Spotting Data Leakage and Encoding Bugs）"}
[检查你的理解]{.kicker}

找出每段预处理片段中的统计或系统错误：

1. **片段 A：** 先把整个数据框标准化，`df[num] = (df[num] - df[num].mean()) / df[num].std()`，然后再划分 `train, test = df.iloc[:800], df.iloc[800:]`。
2. **片段 B：** 把 `Neighborhood`（`"Downtown"`、`"Suburb"`、`"Rural"`）编码为整数 `0, 1, 2`，再送入线性回归模型 $\hat{y} = \mathbf{x}^\top \mathbf{w} + b$。
3. **片段 C：** 当 `"Slate"` 出现在 `train_df` 中、却从未出现在 `test_df` 中时，分别独立调用 `pd.get_dummies(train_df)` 和 `pd.get_dummies(test_df)`。

::: {.d2l-note .fragment .fade-up}
**解答：**

1. **数据泄漏：** 测试行 $800\ldots N$ 影响了 $\mu$ 和 $\sigma$。只在 `train` 上计算 `mu, sigma`，再用这些训练参数变换 `train` 和 `test`。
2. **虚假的度量顺序：** 单一权重 $w_{\text{neigh}}$ 迫使 $\hat{y}(\text{Suburb}) - \hat{y}(\text{Downtown}) = \hat{y}(\text{Rural}) - \hat{y}(\text{Suburb})$。改用独热编码。
3. **特征维度不匹配：** `test_df` 会缺少 `RoofType_Slate` 列，在做矩阵乘法时造成形状不匹配（或权重错位）。把 `test_df` 的列对齐到 `train_df`。
:::
:::

::: {.slide title="把干净的数据框接到连续的 float32 张量（Bridging Clean DataFrames to Contiguous float32 Tensors）"}
[张量转换]{.kicker}

::: {.cols .vc}
::: {.col}
- **把 `float64` 向下转换 $\to$ `float32`：** Pandas 默认使用 64 位浮点（8 字节），或混合的 `bool` / `object` 列；`.to_numpy(dtype='float32')` 把内存减半（4 字节），并与 GPU 层的权重相匹配。

@pandas-conversion-to-tensor-format
:::

::: {.col .fig}
@fig:pandas-dtype-cast
:::
:::
:::

::: {.slide title="小结：从杂乱的表到模型可用的设计矩阵（Summary: From Messy Tables to Model-Ready Design Matrices）"}
[要点]{.kicker}

| 预处理阶段 | pandas / 框架原语 | 统计目的 | 生产与泄漏不变量 |
| :--- | :--- | :--- | :--- |
| **模式与尺度审计** | `df.info()`, `df.describe()` | 检测 `NaN` 引起的浮点提升、文本列、尺度差距 | 建模之前检视分布与哨兵编码 |
| **目标隔离** | `df.drop(columns='Price')`, `df['Price']` | 把设计矩阵 $\mathbf{X}$ 与目标标签 $\mathbf{y}$ 分开 | 按列名选取，绝不用脆弱的 `.iloc` 位置 |
| **缺失的数值** | `fillna(train_mean)` + `isna()` 标志 | 保留行且不引入选择偏差；捕捉缺失性信号 | 插补均值/中位数**只在 $\mathcal{D}_{\text{train}}$ 上**拟合 |
| **无序类别** | `pd.get_dummies(..., dummy_na=True)` | 把 $K$ 个类别映射为 $\mathbb{R}^K$ 中的正交基向量 | 在 **$\mathcal{D}_{\text{train}}$** 上锁定类别模式；若 $K \gg 10^2$ 则用嵌入 |
| **连续缩放** | $(x - \mu_{\text{train}}) / \sigma_{\text{train}}$ | 拉齐特征单位（$\mu=0, \sigma=1$）；改善损失曲率的条件 | **只在 $\mathcal{D}_{\text{train}}$ 上**拟合 $(\mu, \sigma)$；不要缩放 $0/1$ 独热列 |
| **张量构造** | `tensor(df.to_numpy(dtype='float32'))` | 把异构列装入连续的 `float32` 缓冲区 | 核对 `(N, D)` 特征形状与 `(N,)` 目标形状 |
:::
