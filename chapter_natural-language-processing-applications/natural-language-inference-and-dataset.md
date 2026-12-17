# 自然语言推断与数据集（Natural Language Inference and the Dataset）
:label:`sec_natural-language-inference-and-dataset`

在 :numref:`sec_sentiment` 中，我们讨论了情感分析（sentiment analysis）。这个任务要把单条文本序列（text sequence）分到预先定义的类别中，例如一组情感极性（sentiment polarity）。可是，若要判断一个句子能否从另一个句子推断出来，或者通过识别语义等价（semantically equivalent）的句子来消除冗余（redundancy），只会给一条文本序列分类就不够了。我们需要能够对成对的文本序列做推断。

## 自然语言推断（Natural Language Inference）

*自然语言推断*（natural language inference）研究一条*假设*（hypothesis）能否从一条*前提*（premise）推断出来，两者都是文本序列。换句话说，自然语言推断判定一对文本序列之间的逻辑关系。这类关系通常分为三种：

* *蕴涵*（entailment）：假设可以从前提推断出来。
* *矛盾*（contradiction）：假设的否定可以从前提推断出来。
* *中性*（neutral）：其余所有情形。

自然语言推断也称为识别文本蕴涵（recognizing textual entailment）任务。例如，下面这一对会被标成*蕴涵*，因为假设中的 “showing affection” 可以从前提中的 “hugging one another” 推断出来。

> 前提：Two women are hugging each other.

> 假设：Two women are showing affection.

下面是*矛盾*的例子，因为 “running the coding example” 表明的是 “not sleeping”，而不是 “sleeping”。

> 前提：A man is running the coding example from Dive into Deep Learning.

> 假设：The man is sleeping.

第三个例子是*中性*关系，因为从 “are performing for us” 这一事实，既推断不出 “famous”，也推断不出 “not famous”。

> 前提：The musicians are performing for us.

> 假设：The musicians are famous.

自然语言推断一直是理解自然语言的核心问题。它的应用很广，从信息检索（information retrieval）到开放域问答（open-domain question answering）都有。为了研究这个问题，我们先考察一个常用的自然语言推断基准数据集（benchmark dataset）。

## 斯坦福自然语言推断数据集（The Stanford Natural Language Inference (SNLI) Dataset）

斯坦福自然语言推断（Stanford Natural Language Inference, SNLI）语料库收集了超过 500000 条带标签的英文句对（sentence pair） :cite:`Bowman.Angeli.Potts.ea.2015`。我们下载 SNLI 数据集，并把解压后的文件存放在路径 `../data/snli_1.0`。

```{.python .input #natural-language-inference-and-dataset-the-stanford-natural-language-inference-snli-dataset}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #natural-language-inference-and-dataset-the-stanford-natural-language-inference-snli-dataset}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #natural-language-inference-and-dataset-the-stanford-natural-language-inference-snli-dataset}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #natural-language-inference-and-dataset-the-stanford-natural-language-inference-snli-dataset}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #natural-language-inference-and-dataset-the-stanford-natural-language-inference-snli-dataset-1}
import os
import re
```

```{.python .input #natural-language-inference-and-dataset-the-stanford-natural-language-inference-snli-dataset-2}
#@save
d2l.DATA_HUB['SNLI'] = (
    'https://nlp.stanford.edu/projects/snli/snli_1.0.zip',
    '9fcde07509c7e87ec61c640c1b2753d9041758e4')

data_dir = d2l.download_extract('SNLI')
```

### 读取数据集（Reading the Dataset）

原始的 SNLI 数据集所含的信息，比实验里真正用到的丰富得多。因此我们定义函数 `read_snli`，只抽取其中一部分，然后返回前提、假设及其标签（label）的列表。

```{.python .input #natural-language-inference-and-dataset-reading-the-dataset-1}
#@save
def read_snli(data_dir, is_train):
    """Read the SNLI dataset into premises, hypotheses, and labels."""
    def extract_text(s):
        # Remove information that will not be used by us
        s = re.sub('\\(', '', s) 
        s = re.sub('\\)', '', s)
        # Substitute two or more consecutive whitespace with space
        s = re.sub('\\s{2,}', ' ', s)
        return s.strip()
    label_set = {'entailment': 0, 'contradiction': 1, 'neutral': 2}
    file_name = os.path.join(data_dir, 'snli_1.0_train.txt'
                             if is_train else 'snli_1.0_test.txt')
    with open(file_name, 'r') as f:
        rows = [row.split('\t') for row in f.readlines()[1:]]
    premises = [extract_text(row[1]) for row in rows if row[0] in label_set]
    hypotheses = [extract_text(row[2]) for row in rows if row[0] in label_set]
    labels = [label_set[row[0]] for row in rows if row[0] in label_set]
    return premises, hypotheses, labels
```

现在打印前 3 对前提和假设，以及它们的标签（“0”、“1” 和 “2” 分别对应数据中的 “entailment”、“contradiction” 和 “neutral”，也就是蕴涵、矛盾和中性）。

```{.python .input #natural-language-inference-and-dataset-reading-the-dataset-2}
train_data = read_snli(data_dir, is_train=True)
for x0, x1, y in zip(train_data[0][:3], train_data[1][:3], train_data[2][:3]):
    print('premise:', x0)
    print('hypothesis:', x1)
    print('label:', y)
```

训练集（training set）大约有 550000 对，测试集（test set）大约有 10000 对。下面的输出表明，三个标签在训练集和测试集中都是均衡的。

```{.python .input #natural-language-inference-and-dataset-reading-the-dataset-3}
test_data = read_snli(data_dir, is_train=False)
for data in [train_data, test_data]:
    print([[row for row in data[2]].count(i) for i in range(3)])
```

### 定义加载数据集的类（Defining a Class for Loading the Dataset）

下面定义一个类来加载 SNLI 数据集。MXNet 这一版继承 Gluon 中的 `Dataset`。构造函数的参数 `num_steps` 指定文本序列的长度，使每个小批量（minibatch）中的序列形状相同。也就是说，较长序列里位于前 `num_steps` 个词元（token）之后的部分会被截掉，较短的序列则补上特殊词元（special token）“&lt;pad&gt;”，直到长度变为 `num_steps`。实现 `__getitem__` 之后，可以用下标 `idx` 任意访问前提、假设和标签。

```{.python .input #natural-language-inference-and-dataset-defining-a-class-for-loading-the-dataset}
#@tab mxnet
#@save
class SNLIDataset(gluon.data.Dataset):
    """A customized dataset to load the SNLI dataset."""
    def __init__(self, dataset, num_steps, vocab=None):
        self.num_steps = num_steps
        all_premise_tokens = d2l.tokenize(dataset[0])
        all_hypothesis_tokens = d2l.tokenize(dataset[1])
        if vocab is None:
            self.vocab = d2l.Vocab(all_premise_tokens + all_hypothesis_tokens,
                                   min_freq=5, reserved_tokens=['<pad>'])
        else:
            self.vocab = vocab
        self.premises = self._pad(all_premise_tokens)
        self.hypotheses = self._pad(all_hypothesis_tokens)
        self.labels = mnp.array(dataset[2])
        print('read ' + str(len(self.premises)) + ' examples')

    def _pad(self, lines):
        return mnp.array([d2l.truncate_pad(
            self.vocab[line], self.num_steps, self.vocab['<pad>'])
                         for line in lines])

    def __getitem__(self, idx):
        return (self.premises[idx], self.hypotheses[idx]), self.labels[idx]

    def __len__(self):
        return len(self.premises)
```

```{.python .input #natural-language-inference-and-dataset-defining-a-class-for-loading-the-dataset}
#@tab pytorch
#@save
class SNLIDataset(torch.utils.data.Dataset):
    """A customized dataset to load the SNLI dataset."""
    def __init__(self, dataset, num_steps, vocab=None):
        self.num_steps = num_steps
        all_premise_tokens = d2l.tokenize(dataset[0])
        all_hypothesis_tokens = d2l.tokenize(dataset[1])
        if vocab is None:
            self.vocab = d2l.Vocab(all_premise_tokens + all_hypothesis_tokens,
                                   min_freq=5, reserved_tokens=['<pad>'])
        else:
            self.vocab = vocab
        self.premises = self._pad(all_premise_tokens)
        self.hypotheses = self._pad(all_hypothesis_tokens)
        self.labels = torch.tensor(dataset[2])
        print('read ' + str(len(self.premises)) + ' examples')

    def _pad(self, lines):
        return torch.tensor([d2l.truncate_pad(
            self.vocab[line], self.num_steps, self.vocab['<pad>'])
                         for line in lines])

    def __getitem__(self, idx):
        return (self.premises[idx], self.hypotheses[idx]), self.labels[idx]

    def __len__(self):
        return len(self.premises)
```

```{.python .input #natural-language-inference-and-dataset-defining-a-class-for-loading-the-dataset}
#@tab jax
#@save
class SNLIDataset:
    """A customized dataset to load the SNLI dataset."""
    def __init__(self, dataset, num_steps, vocab=None):
        self.num_steps = num_steps
        all_premise_tokens = d2l.tokenize(dataset[0])
        all_hypothesis_tokens = d2l.tokenize(dataset[1])
        if vocab is None:
            self.vocab = d2l.Vocab(all_premise_tokens + all_hypothesis_tokens,
                                   min_freq=5, reserved_tokens=['<pad>'])
        else:
            self.vocab = vocab
        self.premises = self._pad(all_premise_tokens)
        self.hypotheses = self._pad(all_hypothesis_tokens)
        self.labels = np.asarray(dataset[2], dtype=np.int32)
        print('read ' + str(len(self.premises)) + ' examples')

    def _pad(self, lines):
        return np.asarray([d2l.truncate_pad(
            self.vocab[line], self.num_steps, self.vocab['<pad>'])
                         for line in lines], dtype=np.int32)

    def __getitem__(self, idx):
        return (self.premises[idx], self.hypotheses[idx]), self.labels[idx]

    def __len__(self):
        return len(self.premises)
```

```{.python .input #natural-language-inference-and-dataset-defining-a-class-for-loading-the-dataset}
#@tab tensorflow
#@save
class SNLIDataset:
    """A customized dataset to load the SNLI dataset."""
    def __init__(self, dataset, num_steps, vocab=None):
        self.num_steps = num_steps
        all_premise_tokens = d2l.tokenize(dataset[0])
        all_hypothesis_tokens = d2l.tokenize(dataset[1])
        if vocab is None:
            self.vocab = d2l.Vocab(all_premise_tokens + all_hypothesis_tokens,
                                   min_freq=5, reserved_tokens=['<pad>'])
        else:
            self.vocab = vocab
        self.premises = self._pad(all_premise_tokens)
        self.hypotheses = self._pad(all_hypothesis_tokens)
        self.labels = np.array(dataset[2])
        print('read ' + str(len(self.premises)) + ' examples')

    def _pad(self, lines):
        return np.array([d2l.truncate_pad(
            self.vocab[line], self.num_steps, self.vocab['<pad>'])
                         for line in lines])

    def __getitem__(self, idx):
        return (self.premises[idx], self.hypotheses[idx]), self.labels[idx]

    def __len__(self):
        return len(self.premises)
```

### 整合（Putting It All Together）

现在可以调用 `read_snli` 函数和 `SNLIDataset` 类来下载 SNLI 数据集，并返回训练集与测试集的数据加载器（data loader），以及训练集的词表（vocabulary）。要注意，测试集必须使用由训练集构造出来的词表。因此，测试集中的任何新词元，对在训练集上训练出来的模型都是未知的。

```{.python .input #natural-language-inference-and-dataset-putting-it-all-together-1}
#@tab mxnet
#@save
def load_data_snli(batch_size, num_steps=50):
    """Download the SNLI dataset and return data iterators and vocabulary."""
    num_workers = d2l.get_dataloader_workers()
    data_dir = d2l.download_extract('SNLI')
    train_data = read_snli(data_dir, True)
    test_data = read_snli(data_dir, False)
    train_set = SNLIDataset(train_data, num_steps)
    test_set = SNLIDataset(test_data, num_steps, train_set.vocab)
    train_iter = gluon.data.DataLoader(train_set, batch_size, shuffle=True,
                                       num_workers=num_workers)
    test_iter = gluon.data.DataLoader(test_set, batch_size, shuffle=False,
                                      num_workers=num_workers)
    return train_iter, test_iter, train_set.vocab
```

```{.python .input #natural-language-inference-and-dataset-putting-it-all-together-1}
#@tab pytorch
#@save
def load_data_snli(batch_size, num_steps=50):
    """Download the SNLI dataset and return data iterators and vocabulary."""
    num_workers = d2l.get_dataloader_workers()
    data_dir = d2l.download_extract('SNLI')
    train_data = read_snli(data_dir, True)
    test_data = read_snli(data_dir, False)
    train_set = SNLIDataset(train_data, num_steps)
    test_set = SNLIDataset(test_data, num_steps, train_set.vocab)
    train_iter = torch.utils.data.DataLoader(train_set, batch_size,
                                             shuffle=True,
                                             num_workers=num_workers)
    test_iter = torch.utils.data.DataLoader(test_set, batch_size,
                                            shuffle=False,
                                            num_workers=num_workers)
    return train_iter, test_iter, train_set.vocab
```

```{.python .input #natural-language-inference-and-dataset-putting-it-all-together-1}
#@tab jax
#@save
def load_data_snli(batch_size, num_steps=50):
    """Download the SNLI dataset and return data iterators and vocabulary."""
    data_dir = d2l.download_extract('SNLI')
    train_data = read_snli(data_dir, True)
    test_data = read_snli(data_dir, False)
    train_set = SNLIDataset(train_data, num_steps)
    test_set = SNLIDataset(test_data, num_steps, train_set.vocab)
    train_iter = d2l.load_array(
        (train_set.premises, train_set.hypotheses, train_set.labels),
        batch_size, is_train=True)
    test_iter = d2l.load_array(
        (test_set.premises, test_set.hypotheses, test_set.labels),
        batch_size, is_train=False)
    return train_iter, test_iter, train_set.vocab
```

```{.python .input #natural-language-inference-and-dataset-putting-it-all-together-1}
#@tab tensorflow
#@save
def load_data_snli(batch_size, num_steps=50):
    """Download the SNLI dataset and return data iterators and vocabulary."""
    data_dir = d2l.download_extract('SNLI')
    train_data = read_snli(data_dir, True)
    test_data = read_snli(data_dir, False)
    train_set = SNLIDataset(train_data, num_steps)
    test_set = SNLIDataset(test_data, num_steps, train_set.vocab)
    AUTOTUNE = tf.data.AUTOTUNE
    train_iter = tf.data.Dataset.from_tensor_slices(
        (train_set.premises, train_set.hypotheses, train_set.labels)
    ).shuffle(buffer_size=len(train_set.labels)).batch(batch_size).prefetch(AUTOTUNE)
    test_iter = tf.data.Dataset.from_tensor_slices(
        (test_set.premises, test_set.hypotheses, test_set.labels)
    ).batch(batch_size).prefetch(AUTOTUNE)
    return train_iter, test_iter, train_set.vocab
```

这里把批量大小（batch size）设为 128，序列长度设为 50，调用 `load_data_snli` 取得数据迭代器（data iterator）和词表，然后打印词表大小。

```{.python .input #natural-language-inference-and-dataset-putting-it-all-together-2}
train_iter, test_iter, vocab = load_data_snli(128, 50)
len(vocab)
```

现在打印第一个小批量的形状。与情感分析不同，这里有两个输入 `X[0]` 和 `X[1]`，表示成对的前提和假设。

```{.python .input #natural-language-inference-and-dataset-putting-it-all-together-3}
#@tab mxnet, pytorch
for X, Y in train_iter:
    print(X[0].shape)
    print(X[1].shape)
    print(Y.shape)
    break
```

```{.python .input #natural-language-inference-and-dataset-putting-it-all-together-3}
#@tab jax
for batch in train_iter:
    print(batch[0].shape)
    print(batch[1].shape)
    print(batch[2].shape)
    break
```

```{.python .input #natural-language-inference-and-dataset-putting-it-all-together-3}
#@tab tensorflow
for premises, hypotheses, labels in train_iter:
    print(premises.shape)
    print(hypotheses.shape)
    print(labels.shape)
    break
```

## 小结

* 自然语言推断研究一条假设能否从一条前提推断出来，两者都是文本序列。
* 在自然语言推断中，前提与假设之间的关系包括蕴涵、矛盾和中性。
* 斯坦福自然语言推断（SNLI）语料库是常用的自然语言推断基准数据集。

## 练习

1. 机器翻译（machine translation）长期依靠输出译文与标准译文（ground-truth translation）之间表面的 $n$ 元语法（$n$-gram）匹配来评价。能否设计一种利用自然语言推断来评价机器翻译结果的指标？
1. 怎样修改超参数（hyperparameter）来缩小词表？
1. 把一对句子的前提和假设对调。说明按本节给出的定义，矛盾在对调之后仍是矛盾，并各举一个蕴涵对和一个中性对，使它们的标签在对调之后改变。然后从 SNLI 训练集中随机打印 20 个对调了两个句子的矛盾对，报告其中有多少个你仍会标成矛盾，并解释那些不再保持为矛盾的句子对。
1. SNLI 的收集方式，是向众包标注员（crowdworker）展示一条前提，并请他们各写一条一定为真、一条可能为真、一条一定为假的假设 :cite:`Bowman.Angeli.Potts.ea.2015`。对每一个至少出现在 500 条训练假设中的词（忽略大小写），计算假设含有该词的那些句子对上的标签分布。列出分布最偏斜（skewed）的 10 个词及其分布，并逐个解释标注说明为什么会让标注员（annotator）把这个词用在某一个标签上。再解释，为什么这些词能让一个从不阅读前提的分类器（classifier），胜过均匀猜测（uniform guessing）那三分之一的准确率（accuracy）。
1. SNLI 文件把至多五名标注员的标签存在列 `label1` 到 `label5` 中，`read_snli` 把它们丢掉了。扩展 `read_snli`，让它为测试集返回这些标签，并报告：因金标准标签（gold label）为 `-`（标注员之间没有多数）而被 `read_snli` 丢弃的测试对有多少；其余句子对中，五名标注员完全一致的比例是多少；一名标注员的标签与另外四名的多数标签（majority label）相符的频率是多少（跳过平局）。解释为什么单个标注员的这种一致率，并不是模型对照金标准标签来评价时测试准确率的上界。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/394)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1388)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1388)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1388)
:end_tab:

<!-- slides -->

::: {.slide title="自然语言推断的数据（NLI Data）"}
**自然语言推断**：给定一个*前提*句和一个*假设*句，判断假设是

- 被前提**蕴涵**，
- 与前提**矛盾**，还是
- **中性**（彼此独立）。

这是一个三分类的句对分类基准。BERT 出现之前，自然语言推断是一项困难的任务，推动了大量基于注意力（attention）的研究；BERT 随后在这项任务上取得了压倒性的结果，并使自然语言推断成为标准的微调探针（fine-tuning probe）。

本幻灯片加载 **SNLI**（斯坦福自然语言推断），共 57 万条带标签的句对。输出是 `(premise_ids, hypothesis_ids, label)` 这样的小批量。
:::

::: {.slide title="准备代码（Setup）"}
@natural-language-inference-and-dataset-the-stanford-natural-language-inference-snli-dataset
@natural-language-inference-and-dataset-the-stanford-natural-language-inference-snli-dataset-2
:::

::: {.slide title="读取 SNLI（Reading SNLI）"}
TSV 格式：`gold_label \t premise \t hypothesis \t ...`。跳过标签为 `-`（没有共识（consensus））的行：

@natural-language-inference-and-dataset-reading-the-dataset-1

. . .

@natural-language-inference-and-dataset-reading-the-dataset-2

. . .

@natural-language-inference-and-dataset-reading-the-dataset-3
:::

::: {.slide title="自定义数据集（Custom Dataset）"}
两条并行的序列输入，每一对一个标签：

@natural-language-inference-and-dataset-defining-a-class-for-loading-the-dataset
:::

::: {.slide title="加载器工厂（Loader Factory）"}
@natural-language-inference-and-dataset-putting-it-all-together-1

. . .

@natural-language-inference-and-dataset-putting-it-all-together-2

. . .

@natural-language-inference-and-dataset-putting-it-all-together-3
:::

::: {.slide title="回顾（Recap）"}
- 自然语言推断是前提与假设的三分类（蕴涵、矛盾、中性）。
- SNLI 是标准语料库，有超过 55 万条带标签的句对。
- 输出是对齐好的前提与假设词元编号对，再加上标签，可以直接送给注意力模型（下一组幻灯片）和 BERT 微调（再下一组）。
:::
