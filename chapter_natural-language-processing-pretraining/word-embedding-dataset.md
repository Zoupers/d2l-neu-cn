# 预训练词嵌入的数据集（The Dataset for Pretraining Word Embeddings）
:label:`sec_word2vec_data`

word2vec 模型的技术细节和近似训练（approximate training）方法都已经清楚，下面来看它们的实现。具体地说，以 :numref:`sec_word2vec` 中的跳元模型（skip-gram）和 :numref:`sec_approx_train` 中的负采样（negative sampling）为例。本节从预训练词嵌入（word embedding）模型所用的数据集讲起：数据的原始格式会被转换成训练（training）时可以反复迭代的小批量（minibatch）。

```{.python .input #word-embedding-dataset-the-dataset-for-pretraining-word-embeddings}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #word-embedding-dataset-the-dataset-for-pretraining-word-embeddings}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #word-embedding-dataset-the-dataset-for-pretraining-word-embeddings}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #word-embedding-dataset-the-dataset-for-pretraining-word-embeddings}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #word-embedding-dataset-the-dataset-for-pretraining-word-embeddings-1}
import collections
import os
import random
```

## 读取数据集（Reading the Dataset）

这里使用的数据集是 [Penn Tree Bank (PTB)]( https://catalog.ldc.upenn.edu/LDC99T42)。这份语料库（corpus）抽样自《华尔街日报》（*Wall Street Journal*）的文章，并划分成训练集（training set）、验证集（validation set）和测试集（test set）。原始格式里，文本文件的每一行是一个句子，词与词之间用空格分开。这里把每个词当作一个词元（token）。

```{.python .input #word-embedding-dataset-reading-the-dataset-1}
#@save
d2l.DATA_HUB['ptb'] = (d2l.DATA_URL + 'ptb.zip',
                       '319d85e578af0cdc590547f26231e4e31cdf1e42')

#@save
def read_ptb():
    """Load the PTB dataset into a list of text lines."""
    data_dir = d2l.download_extract('ptb')
    # Read the training set
    with open(os.path.join(data_dir, 'ptb.train.txt')) as f:
        raw_text = f.read()
    return [line.split() for line in raw_text.split('\n')]

sentences = read_ptb()
f'# sentences: {len(sentences)}'
```

读入训练集之后，为语料库建立词表（vocabulary）。出现次数少于 10 次的任何词，都换成 “&lt;unk&gt;” 词元。原始数据集里本来也有 “&lt;unk&gt;” 词元，表示罕见的未知词。

```{.python .input #word-embedding-dataset-reading-the-dataset-2}
vocab = d2l.Vocab(sentences, min_freq=10)
f'vocab size: {len(vocab)}'
```

## 下采样（Subsampling）

文本数据里通常有 “the”、“a” 和 “in” 这样的高频词。在非常大的语料库里，它们甚至会出现几十亿次。可是这些词常常在上下文窗口（context window）里与许多不同的词共现，能提供的有用信号很少。例如，考虑上下文窗口中的 “chip”：直观上，它与低频词 “intel” 的共现对训练更有用，与高频词 “a” 的共现则用处不大。此外，拿海量高频词来训练也很慢。因此，训练词嵌入模型时，可以对高频词做*下采样* :cite:`Mikolov.Sutskever.Chen.ea.2013`。具体地说，数据集里每个带索引的词 $w_i$ 会以如下概率被丢弃：

$$ P(w_i) = \max\left(1 - \sqrt{\frac{t}{f(w_i)}}, 0\right),$$

其中 $f(w_i)$ 是词 $w_i$ 的个数占数据集中全部词数的比例，常数 $t$ 是超参数（hyperparameter）（实验中取 $10^{-4}$）。可以看出，只有相对频率 $f(w_i) > t$ 时，高频词 $w_i$ 才可能被丢弃，而且词的相对频率越高，被丢弃的概率越大。

```{.python .input #word-embedding-dataset-subsampling-1}
#@save
def subsample(sentences, vocab):
    """Subsample high-frequency words."""
    # Exclude unknown tokens ('<unk>')
    sentences = [[token for token in line if vocab[token] != vocab.unk]
                 for line in sentences]
    counter = collections.Counter([
        token for line in sentences for token in line])
    num_tokens = sum(counter.values())

    # Return True if `token` is kept during subsampling
    def keep(token):
        return(random.uniform(0, 1) <
               math.sqrt(1e-4 / counter[token] * num_tokens))

    return ([[token for token in line if keep(token)] for line in sentences],
            counter)

subsampled, counter = subsample(sentences, vocab)
```

下面的代码画出下采样前后、每个句子所含词元个数的直方图。正如预期，下采样丢掉高频词，句子因此明显变短，训练也会加快。

```{.python .input #word-embedding-dataset-subsampling-2}
d2l.show_list_len_pair_hist(['origin', 'subsampled'], '# tokens per sentence',
                            'count', sentences, subsampled);
```

就单个词元而言，高频词 “the” 被保留下来的比例不到 1/20。

```{.python .input #word-embedding-dataset-subsampling-3}
def compare_counts(token):
    return (f'# of "{token}": '
            f'before={sum([l.count(token) for l in sentences])}, '
            f'after={sum([l.count(token) for l in subsampled])}')

compare_counts('the')
```

相反，低频词 “join” 会被完整保留。

```{.python .input #word-embedding-dataset-subsampling-4}
compare_counts('join')
```

下采样之后，把语料库中的词元映射到它们的索引。

```{.python .input #word-embedding-dataset-subsampling-5}
corpus = [vocab[line] for line in subsampled]
corpus[:3]
```

## 提取中心词与上下文词（Extracting Center Words and Context Words）

函数 `get_centers_and_contexts` 从 `corpus` 中提取全部中心词（center word）及其上下文词（context word）。它在 1 和 `max_window_size` 之间均匀随机抽取一个整数，作为上下文窗口的大小。对任意中心词，距离不超过所抽到的窗口大小的那些词，就是它的上下文词。

```{.python .input #word-embedding-dataset-extracting-center-words-and-context-words-1}
#@save
def get_centers_and_contexts(corpus, max_window_size):
    """Return center words and context words in skip-gram."""
    centers, contexts = [], []
    for line in corpus:
        # To form a "center word--context word" pair, each sentence needs to
        # have at least 2 words
        if len(line) < 2:
            continue
        centers += line
        for i in range(len(line)):  # Context window centered at `i`
            window_size = random.randint(1, max_window_size)
            indices = list(range(max(0, i - window_size),
                                 min(len(line), i + 1 + window_size)))
            # Exclude the center word from the context words
            indices.remove(i)
            contexts.append([line[idx] for idx in indices])
    return centers, contexts
```

接下来构造一个人工数据集，含两个句子，分别有 7 个词和 3 个词。把最大上下文窗口设为 2，并打印全部中心词及其上下文词。

```{.python .input #word-embedding-dataset-extracting-center-words-and-context-words-2}
tiny_dataset = [list(range(7)), list(range(7, 10))]
print('dataset', tiny_dataset)
for center, context in zip(*get_centers_and_contexts(tiny_dataset, 2)):
    print('center', center, 'has contexts', context)
```

在 PTB 数据集上训练时，最大上下文窗口设为 5。下面提取数据集中的全部中心词及其上下文词。

```{.python .input #word-embedding-dataset-extracting-center-words-and-context-words-3}
all_centers, all_contexts = get_centers_and_contexts(corpus, 5)
f'# center-context pairs: {sum([len(contexts) for contexts in all_contexts])}'
```

## 负采样（Negative Sampling）

近似训练使用负采样。为了按预先定义的分布采样噪声词（noise word），下面定义 `RandomGenerator` 类。参数 `sampling_weights` 传入的是采样分布，它可能尚未归一化（unnormalized）。

```{.python .input #word-embedding-dataset-negative-sampling-1}
#@save
class RandomGenerator:
    """Randomly draw among {1, ..., n} according to n sampling weights."""
    def __init__(self, sampling_weights):
        # Exclude 
        self.population = list(range(1, len(sampling_weights) + 1))
        self.sampling_weights = sampling_weights
        self.candidates = []
        self.i = 0

    def draw(self):
        if self.i == len(self.candidates):
            # Cache `k` random sampling results
            self.candidates = random.choices(
                self.population, self.sampling_weights, k=10000)
            self.i = 0
        self.i += 1
        return self.candidates[self.i - 1]
```

例如，可以按采样概率 $P(X=1)=2/9, P(X=2)=3/9$ 和 $P(X=3)=4/9$，在索引 1、2 和 3 中抽取 10 个随机变量 $X$，如下所示。

```{.python .input #word-embedding-dataset-negative-sampling-2}
#@tab mxnet
generator = RandomGenerator([2, 3, 4])
[generator.draw() for _ in range(10)]
```

```{.python .input #word-embedding-dataset-negative-sampling-2}
#@tab pytorch
generator = RandomGenerator([2, 3, 4])
[generator.draw() for _ in range(10)]
```

```{.python .input #word-embedding-dataset-negative-sampling-2}
#@tab jax
generator = RandomGenerator([2, 3, 4])
[generator.draw() for _ in range(10)]
```

```{.python .input #word-embedding-dataset-negative-sampling-2}
#@tab tensorflow
generator = RandomGenerator([2, 3, 4])
[generator.draw() for _ in range(10)]
```

对每一对中心词和上下文词，随机采样 `K` 个噪声词（实验中为 5）。按照 word2vec 论文的建议，噪声词 $w$ 的采样概率 $P(w)$ 设成它在词表中的相对频率的 0.75 次方 :cite:`Mikolov.Sutskever.Chen.ea.2013`。

```{.python .input #word-embedding-dataset-negative-sampling-3}
#@save
def get_negatives(all_contexts, vocab, counter, K):
    """Return noise words in negative sampling."""
    # Sampling weights for words with indices 1, 2, ... (index 0 is the
    # excluded unknown token) in the vocabulary
    sampling_weights = [counter[vocab.to_tokens(i)]**0.75
                        for i in range(1, len(vocab))]
    all_negatives, generator = [], RandomGenerator(sampling_weights)
    for contexts in all_contexts:
        negatives = []
        while len(negatives) < len(contexts) * K:
            neg = generator.draw()
            # Noise words cannot be context words
            if neg not in contexts:
                negatives.append(neg)
        all_negatives.append(negatives)
    return all_negatives

all_negatives = get_negatives(all_contexts, vocab, counter, 5)
```

## 以小批量加载训练样本（Loading Training Examples in Minibatches）
:label:`subsec_word2vec-minibatch-loading`

全部中心词，连同它们的上下文词和采样得到的噪声词，提取出来之后，会被转换成训练时可以反复加载的小批量样本。

在一个小批量里，第 $i^\textrm{th}$ 个样本包含一个中心词、它的 $n_i$ 个上下文词和 $m_i$ 个噪声词。上下文窗口大小不同，不同的 $i$ 上 $n_i+m_i$ 也不相同。因此，对每个样本，把它的上下文词和噪声词拼接进变量 `contexts_negatives`，并用 0 填充（padding），直到拼接长度达到 $\max_i n_i+m_i$（即 `max_len`）。为了在计算损失（loss）时排除填充，定义掩码（mask）变量 `masks`。`masks` 中的元素与 `contexts_negatives` 中的元素一一对应：`masks` 里的 0（其余为 1）对应 `contexts_negatives` 中的填充。

为了区分正例（positive example）和负例（negative example），用变量 `labels` 把 `contexts_negatives` 里的上下文词和噪声词分开。与 `masks` 类似，`labels` 中的元素也与 `contexts_negatives` 中的元素一一对应：`labels` 里的 1（其余为 0）对应 `contexts_negatives` 中的上下文词，也就是正例。

上面的想法实现在函数 `batchify` 里。它的输入 `data` 是一个列表，长度等于批量大小（batch size），每个元素是一个样本，由中心词 `center`、它的上下文词 `context` 和它的噪声词 `negative` 组成。函数返回一个可供训练计算加载的小批量，其中就包括掩码变量。

```{.python .input #word-embedding-dataset-loading-training-examples-in-minibatches-1}
#@save
def batchify(data):
    """Return a minibatch of examples for skip-gram with negative sampling."""
    max_len = max(len(c) + len(n) for _, c, n in data)
    centers, contexts_negatives, masks, labels = [], [], [], []
    for center, context, negative in data:
        cur_len = len(context) + len(negative)
        centers += [center]
        contexts_negatives += [context + negative + [0] * (max_len - cur_len)]
        masks += [[1] * cur_len + [0] * (max_len - cur_len)]
        labels += [[1] * len(context) + [0] * (max_len - len(context))]
    return (d2l.reshape(d2l.tensor(centers), (-1, 1)), d2l.tensor(
        contexts_negatives), d2l.tensor(masks), d2l.tensor(labels))
```

用一个含两个样本的小批量来测试这个函数。

```{.python .input #word-embedding-dataset-loading-training-examples-in-minibatches-2}
x_1 = (1, [2, 2], [3, 3, 3, 3])
x_2 = (1, [2, 2, 2], [3, 3])
batch = batchify((x_1, x_2))

names = ['centers', 'contexts_negatives', 'masks', 'labels']
for name, data in zip(names, batch):
    print(name, '=', data)
```

## 合在一起（Putting It All Together）

`batchify` 把单个小批量上的填充和掩码写得很明白。可是每个训练步都调用一次的话，这份开销就会盖过这个很小的跳元步骤。一个简单的优化，是加载时对整个数据集*只做一次*同样的事：把每个样本都填充到 `len(context) + len(negative)` 的*全局*最大值，并把结果存成稠密（dense）的 NumPy 数组。此后每一轮（epoch）的打乱，以及每个批量内的切片，对每个批量都是 $O(1)$。下面的辅助函数 `_pad_ptb` 做这一次性的填充，`load_data_ptb` 实际调用的就是它。

```{.python .input #word-embedding-dataset-putting-it-all-together-1}
#@save
def _pad_ptb(all_centers, all_contexts, all_negatives):
    """Pre-pad all skip-gram examples to the global max length.

    Returns four NumPy arrays: centers (N,), contexts_negatives (N, L),
    masks (N, L), labels (N, L), where L = max(len(c) + len(n))."""
    import numpy as _np
    n = len(all_centers)
    max_len = max(len(c) + len(neg)
                  for c, neg in zip(all_contexts, all_negatives))
    centers = _np.asarray(all_centers, dtype=_np.int64)
    contexts_negatives = _np.zeros((n, max_len), dtype=_np.int64)
    masks = _np.zeros((n, max_len), dtype=_np.float32)
    labels = _np.zeros((n, max_len), dtype=_np.float32)
    for i, (c, neg) in enumerate(zip(all_contexts, all_negatives)):
        cur_len = len(c) + len(neg)
        contexts_negatives[i, :cur_len] = c + neg
        masks[i, :cur_len] = 1.
        labels[i, :len(c)] = 1.
    return centers, contexts_negatives, masks, labels
```

最后，`load_data_ptb` 把各步接起来：读取 PTB 数据集，建立词表，提取中心词、上下文词和噪声词，填充一次，并返回由这些数组支撑的、框架（framework）原生的数据迭代器（data iterator）。

```{.python .input #word-embedding-dataset-putting-it-all-together-2}
#@tab mxnet
#@save
def load_data_ptb(batch_size, max_window_size, num_noise_words):
    """Download the PTB dataset and then load it into memory."""
    sentences = read_ptb()
    vocab = d2l.Vocab(sentences, min_freq=10)
    subsampled, counter = subsample(sentences, vocab)
    corpus = [vocab[line] for line in subsampled]
    all_centers, all_contexts = get_centers_and_contexts(
        corpus, max_window_size)
    all_negatives = get_negatives(
        all_contexts, vocab, counter, num_noise_words)
    centers, cn, masks, labels = _pad_ptb(
        all_centers, all_contexts, all_negatives)
    # reshape(-1, 1) for centers matches the shape batchify used to produce
    dataset = gluon.data.ArrayDataset(
        centers.reshape(-1, 1), cn, masks, labels)
    data_iter = gluon.data.DataLoader(
        dataset, batch_size, shuffle=True,
        num_workers=d2l.get_dataloader_workers())
    return data_iter, vocab
```

```{.python .input #word-embedding-dataset-putting-it-all-together-2}
#@tab pytorch
#@save
def load_data_ptb(batch_size, max_window_size, num_noise_words):
    """Download the PTB dataset and then load it into memory."""
    num_workers = d2l.get_dataloader_workers()
    sentences = read_ptb()
    vocab = d2l.Vocab(sentences, min_freq=10)
    subsampled, counter = subsample(sentences, vocab)
    corpus = [vocab[line] for line in subsampled]
    all_centers, all_contexts = get_centers_and_contexts(
        corpus, max_window_size)
    all_negatives = get_negatives(
        all_contexts, vocab, counter, num_noise_words)
    centers, cn, masks, labels = _pad_ptb(
        all_centers, all_contexts, all_negatives)
    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(centers).unsqueeze(1),
        torch.from_numpy(cn), torch.from_numpy(masks),
        torch.from_numpy(labels))
    data_iter = torch.utils.data.DataLoader(
        dataset, batch_size, shuffle=True, num_workers=num_workers)
    return data_iter, vocab
```

```{.python .input #word-embedding-dataset-putting-it-all-together-2}
#@tab jax
#@save
def load_data_ptb(batch_size, max_window_size, num_noise_words):
    """Download the PTB dataset and then load it into memory."""
    sentences = read_ptb()
    vocab = d2l.Vocab(sentences, min_freq=10)
    subsampled, counter = subsample(sentences, vocab)
    corpus = [vocab[line] for line in subsampled]
    all_centers, all_contexts = get_centers_and_contexts(
        corpus, max_window_size)
    all_negatives = get_negatives(
        all_contexts, vocab, counter, num_noise_words)
    centers, cn, masks, labels = _pad_ptb(
        all_centers, all_contexts, all_negatives)
    centers = centers.reshape(-1, 1)
    n = len(centers)

    class PTBDataIter:
        def __len__(self):
            return math.ceil(n / batch_size)
        def __iter__(self):
            import numpy as _np
            idx = _np.random.permutation(n)
            for i in range(0, n, batch_size):
                b = idx[i:i + batch_size]
                yield (jnp.asarray(centers[b]), jnp.asarray(cn[b]),
                       jnp.asarray(masks[b]), jnp.asarray(labels[b]))

    return PTBDataIter(), vocab
```

```{.python .input #word-embedding-dataset-putting-it-all-together-2}
#@tab tensorflow
#@save
def load_data_ptb(batch_size, max_window_size, num_noise_words):
    """Download the PTB dataset and then load it into memory."""
    sentences = read_ptb()
    vocab = d2l.Vocab(sentences, min_freq=10)
    subsampled, counter = subsample(sentences, vocab)
    corpus = [vocab[line] for line in subsampled]
    all_centers, all_contexts = get_centers_and_contexts(
        corpus, max_window_size)
    all_negatives = get_negatives(
        all_contexts, vocab, counter, num_noise_words)
    centers, cn, masks, labels = _pad_ptb(
        all_centers, all_contexts, all_negatives)
    # centers shape: (N,) -> (N, 1) to match batchify convention
    centers_t = tf.constant(centers[:, None], dtype=tf.int64)
    cn_t = tf.constant(cn, dtype=tf.int64)
    masks_t = tf.constant(masks, dtype=tf.float32)
    labels_t = tf.constant(labels, dtype=tf.float32)
    dataset = tf.data.Dataset.from_tensor_slices(
        (centers_t, cn_t, masks_t, labels_t))
    dataset = dataset.shuffle(buffer_size=len(centers)).batch(
        batch_size).prefetch(tf.data.AUTOTUNE)
    return dataset, vocab
```

打印数据迭代器的第一个小批量。

```{.python .input #word-embedding-dataset-putting-it-all-together-3}
data_iter, vocab = load_data_ptb(512, 5, 5)
for batch in data_iter:
    for name, data in zip(names, batch):
        print(name, 'shape:', data.shape)
    break
```

## 小结

* 高频词对训练未必那么有用。可以对它们下采样，从而加快训练。
* 为了计算上的效率，样本按小批量加载。可以另外定义变量，把填充和非填充分开，也把正例和负例分开。

## 练习

1. 如果不用下采样，本节代码的运行时间会怎样变化？
1. `RandomGenerator` 类会缓存 `k` 次随机采样的结果。把 `k` 改成别的值，看看数据加载速度如何变化。
1. 本节代码里还有哪些超参数可能影响数据加载速度？
1. 令 $c(w)$ 为词 $w$ 的出现次数，$N$ 为词元总数。两者都在去掉未知词元之后计数，正如 `subsample` 里的 `counter` 和 `num_tokens`。
    1. 证明：`subsample` 保留下来的 $w$ 的出现次数，其期望是 $\min\left(c(w), \sqrt{t N c(w)}\right)$，因此高频词被保留的次数只随着它自身计数的平方根增长。
    1. 由 `counter` 预测 “the” 被保留的次数，并与 `compare_counts('the')` 的输出比较。
    1. 由 `counter` 预测 `subsampled` 中的词元总数，并与实际个数比较。
1. `get_centers_and_contexts` 把每个中心词的上下文窗口大小从 $\{1, \ldots, W\}$ 中均匀抽取，其中 $W$ 就是 `max_window_size`。
    1. 忽略句子边界。证明：与中心词距离为 $d \leq W$ 的词，成为它的上下文词的概率是 $(W - d + 1)/W$，并且一个中心词平均有 $W + 1$ 个上下文词。
    1. 对 $W = 5$ 的 PTB 语料库，由 `all_centers` 和 `all_contexts` 计算每个中心词的平均上下文词个数。解释为什么它小于 $W + 1$。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/383)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1330)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1330)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1330)
:end_tab:

<!-- slides -->

::: {.slide title="word2vec 的数据（word2vec Data）"}
word2vec 的数据流水线（data pipeline）。三个经典技巧使跳元模型在大规模语料库上变得可行：

- **下采样：** 按随词频升高的概率丢掉高频词（“the”、“a”）。
- **中心词与上下文窗口：** 每个词元贡献若干个（中心词，上下文）对。
- **负采样：** 对每个正例，用 $K$ 个随机负例训练一个二元分类器（binary classifier）；$O(|V|) \to O(K)$。

输出是形如 `(center, context+, context-)` 的小批量，供下一组幻灯片里的跳元模型使用。
:::

::: {.slide title="准备（Setup）"}
@word-embedding-dataset-the-dataset-for-pretraining-word-embeddings
:::

::: {.slide title="PTB 语料库（PTB Corpus）"}
标准的小语料自然语言处理（natural language processing）基准（benchmark）。按句子的列表来读，每个句子是词元的列表：

@word-embedding-dataset-reading-the-dataset-1

. . .

@word-embedding-dataset-reading-the-dataset-2
:::

::: {.slide title="对高频词下采样（Subsampling Frequent Words）"}
以概率 $1 - \sqrt{t / f(w)}$ 丢掉词 $w$，其中 $f(w)$ 是它在语料库中的频率。常见词被大量丢掉，罕见词几乎从不丢掉：

@word-embedding-dataset-subsampling-1

. . .

@word-embedding-dataset-subsampling-2
:::

::: {.slide title="下采样的效果（Subsampling Effect）"}
比较前后的计数：高频词变少，低频词大多留下来。要的不是一个更小的语料库本身，而是让实义词（content word）的训练信号少受高频词支配：

@word-embedding-dataset-subsampling-3

. . .

@word-embedding-dataset-subsampling-4

. . .

@word-embedding-dataset-subsampling-5
:::

::: {.slide title="中心词与上下文窗口（Center and Context Windows）"}
对每个中心词元，采样一个不超过 `max_window_size` 的窗口大小，把周围的词元当作上下文：

@word-embedding-dataset-extracting-center-words-and-context-words-1

. . .

@word-embedding-dataset-extracting-center-words-and-context-words-2

. . .

@word-embedding-dataset-extracting-center-words-and-context-words-3
:::

::: {.slide title="负采样（Negative Sampling）"}
对每个正例对，从 $P(w) \propto f(w)^{0.75}$ 中采样 $K$ 个负的上下文词。这是用一个指数把经验频率压低之后的分布，也是 word2vec 最初的选择：

@word-embedding-dataset-negative-sampling-1

. . .

@word-embedding-dataset-negative-sampling-2

. . .

@word-embedding-dataset-negative-sampling-3
:::

::: {.slide title="填充成小批量（Padding into Minibatches）"}
不同的中心词，上下文词元加上负样本词元的个数并不相同。填充到该批量的最大长度，并保存一份掩码，使损失只计算真实位置：

@word-embedding-dataset-loading-training-examples-in-minibatches-1

. . .

@word-embedding-dataset-loading-training-examples-in-minibatches-2
:::

::: {.slide title="可复用的加载器（Reusable Loader）"}
最终这个工厂函数返回跳元损失所要的那几样：中心词、上下文词与负样本、掩码，以及标签（label）。

@word-embedding-dataset-putting-it-all-together-1

. . .

@word-embedding-dataset-putting-it-all-together-2

. . .

@word-embedding-dataset-putting-it-all-together-3
:::

::: {.slide title="回顾（Recap）"}
- 对高频词下采样，采样大小可变的上下文窗口，每一对抽取 $K$ 个负例。
- 用二元掩码填充到该批量的最大长度。变长序列组成批量时，用的是同一个办法。
- 这个加载器喂给下一组幻灯片里的跳元模型；fastText 和 GloVe 式的预训练仍在用同一套做法。
:::
