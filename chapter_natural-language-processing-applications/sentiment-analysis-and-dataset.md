# 情感分析与数据集（Sentiment Analysis and the Dataset）
:label:`sec_sentiment`

随着在线社交媒体和评论平台激增，大量带观点的数据（opinionated data）被记录下来，为支持决策过程提供了很大的潜力。*情感分析*研究人们在自己所写文本中的情感，例如产品评论、博客留言和论坛讨论。它的应用领域差别很大，包括政治（例如分析公众对政策的情感）、金融（例如分析市场的情感）和市场营销（例如产品研究与品牌管理）。

情感可以分成离散的极性（polarity）或等级（scale）（例如正面（positive）和负面（negative）），因此可以把情感分析看成一个文本分类（text classification）任务：它把一条变长的文本序列（sequence）变换成一个定长的文本类别（category）。本章将使用斯坦福（Stanford）的[大型电影评论数据集](https://ai.stanford.edu/%7Eamaas/data/sentiment/)做情感分析。它由一个训练集（training set）和一个测试集（testing set）组成，各含 25,000 条从 IMDb 下载的电影评论。两个数据集里，"positive" 和 "negative" 标签（label）的数量相等，表示不同的情感极性。

```{.python .input #sentiment-analysis-and-dataset-sentiment-analysis-and-the-dataset}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #sentiment-analysis-and-dataset-sentiment-analysis-and-the-dataset}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #sentiment-analysis-and-dataset-sentiment-analysis-and-the-dataset}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #sentiment-analysis-and-dataset-sentiment-analysis-and-the-dataset}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #sentiment-analysis-and-dataset-sentiment-analysis-and-the-dataset-1}
import os
```

## 读取数据集（Reading the Dataset）

首先，把这个 IMDb 评论数据集下载并解压到路径 `../data/aclImdb`。

```{.python .input #sentiment-analysis-and-dataset-reading-the-dataset-1}
#@save
d2l.DATA_HUB['aclImdb'] = (d2l.DATA_URL + 'aclImdb_v1.tar.gz', 
                          '01ada507287d82875905620988597833ad4e0903')

data_dir = d2l.download_extract('aclImdb', 'aclImdb')
```

接下来读取训练数据集和测试数据集。每个样本是一条评论及其标签：1 表示 "positive"，0 表示 "negative"。

```{.python .input #sentiment-analysis-and-dataset-reading-the-dataset-2}
#@save
def read_imdb(data_dir, is_train):
    """Read the IMDb review dataset text sequences and labels."""
    data, labels = [], []
    for label in ('pos', 'neg'):
        folder_name = os.path.join(data_dir, 'train' if is_train else 'test',
                                   label)
        for file in os.listdir(folder_name):
            with open(os.path.join(folder_name, file), 'rb') as f:
                review = f.read().decode('utf-8').replace('\n', '')
                data.append(review)
                labels.append(1 if label == 'pos' else 0)
    return data, labels

train_data = read_imdb(data_dir, is_train=True)
print('# training examples:', len(train_data[0]))
for x, y in zip(train_data[0][:3], train_data[1][:3]):
    print('label:', y, 'review:', x[:60])
```

## 预处理数据集（Preprocessing the Dataset）

把每个词当作一个词元（token），并滤掉出现次数少于 5 次的词，我们从训练数据集建立词表（vocabulary）。

```{.python .input #sentiment-analysis-and-dataset-preprocessing-the-dataset-1}
train_tokens = d2l.tokenize(train_data[0], token='word')
vocab = d2l.Vocab(train_tokens, min_freq=5, reserved_tokens=['<pad>'])
```

分词（tokenization）之后，我们来画评论长度（以词元计）的直方图（histogram）。

```{.python .input #sentiment-analysis-and-dataset-preprocessing-the-dataset-2}
d2l.set_figsize()
d2l.plt.xlabel('# tokens per review')
d2l.plt.ylabel('count')
d2l.plt.hist([len(line) for line in train_tokens], bins=range(0, 1000, 50));
```

正如所料，这些评论长短不一。为了每次处理这样一个小批量（minibatch），我们用截断（truncation）和填充（padding）把每条评论的长度设为 500，这与 :numref:`sec_seq2seq` 里机器翻译（machine translation）数据集的预处理（preprocessing）步骤相似。

```{.python .input #sentiment-analysis-and-dataset-preprocessing-the-dataset-3}
num_steps = 500  # sequence length
train_features = d2l.tensor([d2l.truncate_pad(
    vocab[line], num_steps, vocab['<pad>']) for line in train_tokens])
print(train_features.shape)
```

## 创建数据迭代器（Creating Data Iterators）

现在可以创建数据迭代器（data iterator）。每次迭代返回一个小批量样本。

```{.python .input #sentiment-analysis-and-dataset-creating-data-iterators}
#@tab mxnet
train_iter = d2l.load_array((train_features, train_data[1]), 64)

for X, y in train_iter:
    print('X:', X.shape, ', y:', y.shape)
    break
print('# batches:', len(train_iter))
```

```{.python .input #sentiment-analysis-and-dataset-creating-data-iterators}
#@tab pytorch
train_iter = d2l.load_array((train_features, torch.tensor(train_data[1])), 64)

for X, y in train_iter:
    print('X:', X.shape, ', y:', y.shape)
    break
print('# batches:', len(train_iter))
```

```{.python .input #sentiment-analysis-and-dataset-creating-data-iterators}
#@tab jax
train_iter = d2l.load_array((train_features, jnp.array(train_data[1])), 64)

for X, y in train_iter:
    print('X:', X.shape, ', y:', y.shape)
    break
print('# batches:', len(train_iter))
```

```{.python .input #sentiment-analysis-and-dataset-creating-data-iterators}
#@tab tensorflow
train_iter = d2l.load_array((train_features, tf.constant(train_data[1])), 64)

for X, y in train_iter:
    print('X:', X.shape, ', y:', y.shape)
    break
print('# batches:', len(train_iter))
```

## 整合起来（Putting It All Together）

最后，把上面这些步骤收进 `load_data_imdb` 函数。它返回 IMDb 评论数据集的训练与测试数据迭代器，以及词表。

```{.python .input #sentiment-analysis-and-dataset-putting-it-all-together}
#@tab mxnet
#@save
def load_data_imdb(batch_size, num_steps=500):
    """Return data iterators and the vocabulary of the IMDb review dataset."""
    data_dir = d2l.download_extract('aclImdb', 'aclImdb')
    train_data = read_imdb(data_dir, True)
    test_data = read_imdb(data_dir, False)
    train_tokens = d2l.tokenize(train_data[0], token='word')
    test_tokens = d2l.tokenize(test_data[0], token='word')
    vocab = d2l.Vocab(train_tokens, min_freq=5)
    train_features = mnp.array([d2l.truncate_pad(
        vocab[line], num_steps, vocab['<pad>']) for line in train_tokens])
    test_features = mnp.array([d2l.truncate_pad(
        vocab[line], num_steps, vocab['<pad>']) for line in test_tokens])
    train_iter = d2l.load_array((train_features, train_data[1]), batch_size)
    test_iter = d2l.load_array((test_features, test_data[1]), batch_size,
                               is_train=False)
    return train_iter, test_iter, vocab
```

```{.python .input #sentiment-analysis-and-dataset-putting-it-all-together}
#@tab pytorch
#@save
def load_data_imdb(batch_size, num_steps=500):
    """Return data iterators and the vocabulary of the IMDb review dataset."""
    data_dir = d2l.download_extract('aclImdb', 'aclImdb')
    train_data = read_imdb(data_dir, True)
    test_data = read_imdb(data_dir, False)
    train_tokens = d2l.tokenize(train_data[0], token='word')
    test_tokens = d2l.tokenize(test_data[0], token='word')
    vocab = d2l.Vocab(train_tokens, min_freq=5)
    train_features = torch.tensor([d2l.truncate_pad(
        vocab[line], num_steps, vocab['<pad>']) for line in train_tokens])
    test_features = torch.tensor([d2l.truncate_pad(
        vocab[line], num_steps, vocab['<pad>']) for line in test_tokens])
    train_iter = d2l.load_array((train_features, torch.tensor(train_data[1])),
                                batch_size)
    test_iter = d2l.load_array((test_features, torch.tensor(test_data[1])),
                               batch_size,
                               is_train=False)
    return train_iter, test_iter, vocab
```

```{.python .input #sentiment-analysis-and-dataset-putting-it-all-together}
#@tab jax
#@save
def load_data_imdb(batch_size, num_steps=500):
    """Return data iterators and the vocabulary of the IMDb review dataset."""
    data_dir = d2l.download_extract('aclImdb', 'aclImdb')
    train_data = read_imdb(data_dir, True)
    test_data = read_imdb(data_dir, False)
    train_tokens = d2l.tokenize(train_data[0], token='word')
    test_tokens = d2l.tokenize(test_data[0], token='word')
    vocab = d2l.Vocab(train_tokens, min_freq=5)
    train_features = np.asarray([d2l.truncate_pad(
        vocab[line], num_steps, vocab['<pad>']) for line in train_tokens],
                                dtype=np.int32)
    test_features = np.asarray([d2l.truncate_pad(
        vocab[line], num_steps, vocab['<pad>']) for line in test_tokens],
                               dtype=np.int32)
    train_iter = d2l.load_array((train_features, np.asarray(train_data[1])),
                                batch_size)
    test_iter = d2l.load_array((test_features, np.asarray(test_data[1])),
                               batch_size,
                               is_train=False)
    return train_iter, test_iter, vocab
```

```{.python .input #sentiment-analysis-and-dataset-putting-it-all-together}
#@tab tensorflow
#@save
def load_data_imdb(batch_size, num_steps=500):
    """Return data iterators and the vocabulary of the IMDb review dataset."""
    data_dir = d2l.download_extract('aclImdb', 'aclImdb')
    train_data = read_imdb(data_dir, True)
    test_data = read_imdb(data_dir, False)
    train_tokens = d2l.tokenize(train_data[0], token='word')
    test_tokens = d2l.tokenize(test_data[0], token='word')
    vocab = d2l.Vocab(train_tokens, min_freq=5)
    train_features = np.array([d2l.truncate_pad(
        vocab[line], num_steps, vocab['<pad>']) for line in train_tokens])
    test_features = np.array([d2l.truncate_pad(
        vocab[line], num_steps, vocab['<pad>']) for line in test_tokens])
    train_iter = d2l.load_array((train_features, np.array(train_data[1])),
                                batch_size)
    test_iter = d2l.load_array((test_features, np.array(test_data[1])),
                               batch_size,
                               is_train=False)
    return train_iter, test_iter, vocab
```

## 小结

* 情感分析研究人们在自己所写文本中的情感，可以看成一个文本分类问题：它把一条变长的文本序列变换成一个定长的文本类别。
* 预处理之后，可以把斯坦福的大型电影评论数据集（IMDb 评论数据集）装进带词表的数据迭代器。


## 练习

1. 本节有哪些超参数（hyperparameter）可以修改，以加速情感分析模型（model）的训练（training）？
1. 预处理那个单元里建立的词表保留了词元 `<pad>`，但 `load_data_imdb` 内部建立的词表没有。找出 `load_data_imdb` 用来填充的下标，以及共用这个下标的另一个词元。分别就填充、以及出现次数少于 5 次的词，报告 `load_data_imdb` 所建训练特征（feature）里持有该下标的位置所占的比例。解释为什么在这些特征上训练的模型无法把一条短评论的结尾和生僻词区分开，并修改 `load_data_imdb`，使二者得到不同的下标。
1. 取 `num_steps = 500`，计算 `train_features` 里填充位置所占的比例，以及被截断的评论所占的比例。循环神经网络（recurrent neural network, RNN）或卷积神经网络（convolutional neural network, CNN）会处理每一个位置，因此一个填充位置和词一样费计算。把每个含 64 条评论的小批量只填充到该小批量里最长评论的长度（至多 500 个词元），并报告两次填充比例：打乱之后抽出的小批量，以及按长度排序后的小批量。解释这两个数为什么不同，并说明怎样按长度把评论分组，同时仍然以随机顺序给出小批量。
1. 你能实现一个函数，把[亚马逊评论](https://snap.stanford.edu/data/web-Amazon.html)的数据集装进用于情感分析的数据迭代器和标签吗？
1. 建立一个词袋（bag-of-words）基线（baseline）：一个线性分类器（linear classifier），它给词表中的每个词元分配一个学到的、含两个得分（score）的向量（vector），并在评论的非填充位置上，用平均得分较大的那个类别（class）做预测。这就是在评论的相对词频（relative word frequency）上做 softmax 回归（softmax regression）（:numref:`sec_softmax`）。在 `load_data_imdb` 返回的迭代器上训练它，并报告测试准确率（accuracy）。然后在训练集里至少出现 100 次的词元中，列出正面得分与负面得分之差最大的 10 个词元，以及最小的 10 个词元。


:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/391)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1387)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1387)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1387)
:end_tab:

<!-- slides -->

::: {.slide title="情感分析数据（Sentiment Analysis Data）"}
**情感分析**：根据一条电影评论预测正面或负面。这是经典的文本分类基准（benchmark），也是把深度学习（deep learning）用到自然语言处理（natural language processing, NLP）上的入门例子。

本章使用 **IMDb**：25,000 条正面加 25,000 条负面的电影评论，两类数量平衡。接下来的两套幻灯片在这条流水线上分别搭建一个循环神经网络分类器和一个卷积神经网络分类器；再往后的一套则在其上微调（fine-tuning）BERT。

这一套只讲数据管道。

@sentiment-analysis-and-dataset-sentiment-analysis-and-the-dataset
:::

::: {.slide title="读取 IMDb（Reading IMDb）"}
每条评论是一个单独的文本文件。遍历目录，每个标签一个文件夹：

@sentiment-analysis-and-dataset-reading-the-dataset-1

. . .

@sentiment-analysis-and-dataset-reading-the-dataset-2
:::

::: {.slide title="预处理（Preprocessing）"}
把词分成词元，按词频下限（frequency cutoff）建立词表，再把每条评论截断或填充到固定长度：

@sentiment-analysis-and-dataset-preprocessing-the-dataset-1

. . .

@sentiment-analysis-and-dataset-preprocessing-the-dataset-2

. . .

@sentiment-analysis-and-dataset-preprocessing-the-dataset-3
:::

::: {.slide title="数据加载器（Data Loaders）"}
@sentiment-analysis-and-dataset-creating-data-iterators

. . .

@sentiment-analysis-and-dataset-putting-it-all-together
:::

::: {.slide title="回顾（Recap）"}
- IMDb：25,000 加 25,000 条电影评论，二分类情感。
- 标准预处理：分词、建立词表、截断或填充、再按批量（batch）装好。
- 输出是 `(token_ids, label)` 小批量，供接下来几套幻灯片里的循环神经网络、卷积神经网络和 BERT 分类器（classifier）使用。
:::
