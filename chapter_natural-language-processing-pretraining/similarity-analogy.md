# 词的相似度与类比（Word Similarity and Analogy）
:label:`sec_synonyms`

在 :numref:`sec_word2vec_pretraining` 里，我们在一个小数据集（dataset）上训练了 word2vec 模型，并用它为一个输入词寻找语义（semantics）上相似的词。实践中，在大型语料库（corpus）上预训练（pretraining）得到的词向量（word vector），可以用到下游（downstream）的自然语言处理（natural language processing）任务上，:numref:`chap_nlp_app` 会讲到这些任务。为了直截了当地展示大型语料库上预训练词向量的语义，下面把它们用到词的相似度与类比任务上。

```{.python .input #similarity-analogy-word-similarity-and-analogy}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #similarity-analogy-word-similarity-and-analogy}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #similarity-analogy-word-similarity-and-analogy}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #similarity-analogy-word-similarity-and-analogy}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #similarity-analogy-word-similarity-and-analogy-1}
import os
```

## 加载预训练的词向量（Loading Pretrained Word Vectors）

下面列出维度（dimension）为 50、100 和 300 的预训练 GloVe 嵌入（embedding），可以从 [GloVe 网站](https://nlp.stanford.edu/projects/glove/) 下载。预训练的 fastText 嵌入提供多种语言的版本。这里采用一个英语版本（300 维的 "wiki.en"），可以从 [fastText 网站](https://fasttext.cc/) 下载。

```{.python .input #similarity-analogy-loading-pretrained-word-vectors-1}
#@save
d2l.DATA_HUB['glove.6b.50d'] = (d2l.DATA_URL + 'glove.6B.50d.zip',
                                '0b8703943ccdb6eb788e6f091b8946e82231bc4d')

#@save
d2l.DATA_HUB['glove.6b.100d'] = (d2l.DATA_URL + 'glove.6B.100d.zip',
                                 'cd43bfb07e44e6f27cbcc7bc9ae3d80284fdaf5a')

#@save
d2l.DATA_HUB['glove.42b.300d'] = (d2l.DATA_URL + 'glove.42B.300d.zip',
                                  'b5116e234e9eb9076672cfeabf5469f3eec904fa')

#@save
d2l.DATA_HUB['wiki.en'] = (d2l.DATA_URL + 'wiki.en.zip',
                           'c1816da3821ae9f43899be655002f6c723e91b88')
```

为了加载这些预训练的 GloVe 和 fastText 嵌入，我们定义下面的 `TokenEmbedding` 类。

```{.python .input #similarity-analogy-loading-pretrained-word-vectors-2}
#@tab pytorch, mxnet, jax
#@save
class TokenEmbedding:
    """Token Embedding."""
    def __init__(self, embedding_name):
        self.idx_to_token, self.idx_to_vec = self._load_embedding(
            embedding_name)
        self.unknown_idx = 0
        self.token_to_idx = {token: idx for idx, token in
                             enumerate(self.idx_to_token)}

    def _load_embedding(self, embedding_name):
        idx_to_token, idx_to_vec = ['<unk>'], []
        data_dir = d2l.download_extract(embedding_name)
        # GloVe website: https://nlp.stanford.edu/projects/glove/
        # fastText website: https://fasttext.cc/
        with open(os.path.join(data_dir, 'vec.txt'), 'r') as f:
            for line in f:
                elems = line.rstrip().split(' ')
                token, elems = elems[0], [float(elem) for elem in elems[1:]]
                # Skip header information, such as the top row in fastText
                if len(elems) > 1:
                    idx_to_token.append(token)
                    idx_to_vec.append(elems)
        idx_to_vec = [[0] * len(idx_to_vec[0])] + idx_to_vec
        return idx_to_token, d2l.tensor(idx_to_vec)

    def __getitem__(self, tokens):
        indices = [self.token_to_idx.get(token, self.unknown_idx)
                   for token in tokens]
        vecs = self.idx_to_vec[d2l.tensor(indices)]
        return vecs

    def __len__(self):
        return len(self.idx_to_token)
```

```{.python .input #similarity-analogy-loading-pretrained-word-vectors-2}
#@tab tensorflow
#@save
class TokenEmbedding:
    """Token Embedding."""
    def __init__(self, embedding_name):
        self.idx_to_token, self.idx_to_vec = self._load_embedding(
            embedding_name)
        self.unknown_idx = 0
        self.token_to_idx = {token: idx for idx, token in
                             enumerate(self.idx_to_token)}

    def _load_embedding(self, embedding_name):
        idx_to_token, idx_to_vec = ['<unk>'], []
        data_dir = d2l.download_extract(embedding_name)
        with open(os.path.join(data_dir, 'vec.txt'), 'r') as f:
            for line in f:
                elems = line.rstrip().split(' ')
                token, elems = elems[0], [float(elem) for elem in elems[1:]]
                if len(elems) > 1:
                    idx_to_token.append(token)
                    idx_to_vec.append(elems)
        idx_to_vec = [[0] * len(idx_to_vec[0])] + idx_to_vec
        return idx_to_token, tf.constant(idx_to_vec, dtype=tf.float32)

    def __getitem__(self, tokens):
        indices = [self.token_to_idx.get(token, self.unknown_idx)
                   for token in tokens]
        return tf.gather(self.idx_to_vec, indices)

    def __len__(self):
        return len(self.idx_to_token)
```

下面加载 50 维的 GloVe 嵌入（在维基百科（Wikipedia）的一个子集上预训练）。创建 `TokenEmbedding` 实例时，若指定的嵌入文件还没有下载，就会去下载。

```{.python .input #similarity-analogy-loading-pretrained-word-vectors-3}
glove_6b50d = TokenEmbedding('glove.6b.50d')
```

输出词表（vocabulary）大小。词表包含 400000 个词，也就是词元（token），以及一个特殊的未知词元。

```{.python .input #similarity-analogy-loading-pretrained-word-vectors-4}
len(glove_6b50d)
```

可以取得一个词在词表中的索引，也可以由索引取回词。

```{.python .input #similarity-analogy-loading-pretrained-word-vectors-5}
glove_6b50d.token_to_idx['beautiful'], glove_6b50d.idx_to_token[3367]
```

## 应用预训练的词向量（Applying Pretrained Word Vectors）

利用已经加载的 GloVe 向量，我们把它们用到下面的词相似度任务和词类比任务上，以此来展示它们的语义。

### 词的相似度（Word Similarity）

与 :numref:`subsec_apply-word-embed` 类似，要根据词向量之间的余弦相似度（cosine similarity），给一个输入词找出语义上相似的词，我们实现下面的 `knn` 函数，也就是 $k$ 近邻（$k$-nearest neighbors）。

```{.python .input #similarity-analogy-word-similarity-1}
#@tab mxnet
def knn(W, x, k):
    # Add 1e-9 for numerical stability
    cos = mnp.dot(W, x.reshape(-1,)) / (
        mnp.sqrt(mnp.sum(W * W, axis=1) + 1e-9) * mnp.sqrt((x * x).sum()))
    topk = npx.topk(cos, k=k, ret_typ='indices')
    return topk, [cos[int(i)] for i in topk]
```

```{.python .input #similarity-analogy-word-similarity-1}
#@tab pytorch
def knn(W, x, k):
    # Add 1e-9 for numerical stability
    cos = torch.mv(W, x.reshape(-1,)) / (
        torch.sqrt(torch.sum(W * W, axis=1) + 1e-9) *
        torch.sqrt((x * x).sum()))
    vals, topk = torch.topk(cos, k=k)
    return topk, vals
```

```{.python .input #similarity-analogy-word-similarity-1}
#@tab jax
def knn(W, x, k):
    # Add 1e-9 for numerical stability
    cos = jnp.dot(W, x.reshape(-1,)) / (
        jnp.sqrt(jnp.sum(W * W, axis=1) + 1e-9) *
        jnp.sqrt((x * x).sum()))
    topk = jnp.argsort(-cos)[:k]
    return topk, [cos[int(i)] for i in topk]
```

```{.python .input #similarity-analogy-word-similarity-1}
#@tab tensorflow
def knn(W, x, k):
    # Add 1e-9 for numerical stability
    cos = tf.linalg.matvec(W, tf.reshape(x, (-1,))) / (
        tf.sqrt(tf.reduce_sum(W * W, axis=1) + 1e-9) *
        tf.sqrt(tf.reduce_sum(x * x)))
    topk = tf.argsort(-cos)[:k]
    return topk, [cos[int(i)] for i in topk]
```

然后，用 `TokenEmbedding` 实例 `embed` 中的预训练词向量来搜索相似词。

```{.python .input #similarity-analogy-word-similarity-2}
def get_similar_tokens(query_token, k, embed):
    topk, cos = knn(embed.idx_to_vec, embed[[query_token]], k + 1)
    for i, c in zip(topk[1:], cos[1:]):  # Exclude the input word
        print(f'cosine sim={float(c):.3f}: {embed.idx_to_token[int(i)]}')
```

`glove_6b50d` 中预训练词向量的词表包含 400000 个词和一个特殊的未知词元。排除输入词和未知词元之后，我们在这个词表里找出与词 "chip" 在语义上最相似的三个词。

```{.python .input #similarity-analogy-word-similarity-3}
get_similar_tokens('chip', 3, glove_6b50d)
```

下面输出与 "baby" 和 "beautiful" 相似的词。

```{.python .input #similarity-analogy-word-similarity-4}
get_similar_tokens('baby', 3, glove_6b50d)
```

```{.python .input #similarity-analogy-word-similarity-5}
get_similar_tokens('beautiful', 3, glove_6b50d)
```

### 词的类比（Word Analogy）

除了寻找相似词，还可以把词向量用到词的类比任务上。例如，“man”:“woman”::“son”:“daughter” 就是词类比的形式：“man” 之于 “woman”，如同 “son” 之于 “daughter”。具体地说，词类比的补全任务可以定义为：对于词类比 $a : b :: c : d$，给定前三个词 $a$、$b$ 和 $c$，找出 $d$。用 $\textrm{vec}(w)$ 表示词 $w$ 的向量。为了完成类比，要找的那个词，其向量与 $\textrm{vec}(c)+\textrm{vec}(b)-\textrm{vec}(a)$ 的结果最相似。

```{.python .input #similarity-analogy-word-analogy-1}
def get_analogy(token_a, token_b, token_c, embed):
    vecs = embed[[token_a, token_b, token_c]]
    x = vecs[1] - vecs[0] + vecs[2]
    topk, cos = knn(embed.idx_to_vec, x, 1)
    return embed.idx_to_token[int(topk[0])]  # Remove unknown words
```

用加载好的词向量核验“男性–女性”（"male-female"）类比。

```{.python .input #similarity-analogy-word-analogy-2}
get_analogy('man', 'woman', 'son', glove_6b50d)
```

下面完成一个“首都–国家”（“capital-country”）类比：“beijing”:“china”::“tokyo”:“japan”。这说明预训练的词向量里带有语义。

```{.python .input #similarity-analogy-word-analogy-3}
get_analogy('beijing', 'china', 'tokyo', glove_6b50d)
```

对于“形容词–最高级形容词”（“adjective-superlative adjective”）这类类比，例如 “bad”:“worst”::“big”:“biggest”，可以看到预训练的词向量可能抓住了句法（syntactic）信息。

```{.python .input #similarity-analogy-word-analogy-4}
get_analogy('bad', 'worst', 'big', glove_6b50d)
```

为了展示预训练词向量所抓住的过去时（past tense）概念，可以用“现在时–过去时”（"present tense-past tense"）类比来检验句法：“do”:“did”::“go”:“went”。

```{.python .input #similarity-analogy-word-analogy-5}
get_analogy('do', 'did', 'go', glove_6b50d)
```

## 小结

实践中，在大型语料库上预训练的词向量可以用于下游的自然语言处理任务。预训练的词向量可以用于词的相似度和类比任务。

## 练习

1. 用 `TokenEmbedding('wiki.en')` 测试 fastText 的结果。
1. 写一个 `knn` 的变体，按点积（dot-product）$\mathbf{W} \mathbf{x}$ 而不是余弦相似度给词排序。对 "chip"、"baby" 和 "beautiful"，用两种得分分别运行 `get_similar_tokens`，报告每个词的五个最近词，以及这些向量的范数（norm）。解释为什么点积更偏向它额外放进列表的那些词。
1. `get_analogy` 返回的词，其向量在全部词（包括 $a$、$b$ 和 $c$）当中最接近
   $\mathbf{x} = \textrm{vec}(b) - \textrm{vec}(a) + \textrm{vec}(c)$。
    1. 用 `get_analogy` 和 `glove_6b50d` 完成类比 "man":"king"::"woman":? 与 "good":"better"::"bad":?，并报告答案。
    1. 证明：按 $\textrm{vec}(d)$ 与 $\mathbf{x}$ 的余弦相似度对词 $d$ 排序，等同于按
       $\|\textrm{vec}(b)\| \cos(d, b) - \|\textrm{vec}(a)\| \cos(d, a) + \|\textrm{vec}(c)\| \cos(d, c)$
       排序，其中 $\cos(d, b)$ 是 $\textrm{vec}(d)$ 与 $\textrm{vec}(b)$ 的余弦相似度。用这一点解释上一问的答案。
    1. 修改 `get_analogy`，把 $a$、$b$、$c$ 和未知词元排除出候选。报告它对上面两个类比，以及本节四个类比的答案。
1. 词向量会复现训练语料里已有的关联（association）。使用把查询词排除出候选的那个 `get_analogy`，报告 "man":"doctor"::"woman":? 和 "woman":"nurse"::"man":? 的五个最佳候选。再在 `glove_6b50d` 里找一个同样复现了社会刻板印象（social stereotype）的类比，例如关于职业或国籍的。解释 :numref:`sec_glove` 里的共现（co-occurrence）计数 $x_{ij}$ 怎样产生这样的关联，并描述一种它们会伤害下游系统的方式：该系统把这些向量用作输入特征（feature）。

   *改编自 Stanford CS224N，
   [Assignment 1](https://web.stanford.edu/class/cs224n/assignments/a1_preview/exploring_word_vectors.html)，
   第 2.7–2.9 题。*
1. 词表极大时，怎样才能更快地找出相似词，或完成一个词类比？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/387)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1336)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1336)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1336)
:end_tab:

<!-- slides -->

::: {.slide title="相似度与类比（Similarity and Analogy）"}
训练好的词嵌入实际抓住了什么？有两种经典的探测（probe）：

- **相似度**：词向量之间的余弦距离（cosine distance）。用在相似上下文（context）里的词应当彼此接近。
- **类比**：向量算术（vector arithmetic），$\mathbf{v}_\text{king} - \mathbf{v}_\text{man} + \mathbf{v}_\text{woman}$ 应当落在 $\mathbf{v}_\text{queen}$ 附近。这是 word2vec 那个著名的结果。

这一组幻灯片加载预训练的 GloVe 向量（50 维，在一份 60 亿词元的维基百科语料上训练），并检验这两种性质。
:::

::: {.slide title="准备（Setup）"}
@similarity-analogy-word-similarity-and-analogy
:::

::: {.slide title="加载 GloVe（Loading GloVe）"}
GloVe 以文本发布，每行是 `<word> <50 floats>`。把它解析成一个词表，外加一个由向量组成的张量（tensor）：

@similarity-analogy-loading-pretrained-word-vectors-1

. . .

@similarity-analogy-loading-pretrained-word-vectors-2

. . .

@similarity-analogy-loading-pretrained-word-vectors-3
:::

::: {.slide title="加载 GloVe（续）（Loading GloVe (cont.)）"}
@similarity-analogy-loading-pretrained-word-vectors-4

. . .

@similarity-analogy-loading-pretrained-word-vectors-5
:::

::: {.slide title="词的相似度（Word similarity）"}
按余弦距离取 $k$ 个最近邻。可以试一些种子词（seed word）：同义词（synonym）、相关概念、命名实体（named entity）。得到的是分布相似度（distributional similarity），它不同于词典中的同义关系（dictionary synonymy）：

@similarity-analogy-word-similarity-1

. . .

@similarity-analogy-word-similarity-2

. . .

@similarity-analogy-word-similarity-3
:::

::: {.slide title="词的相似度（续）（Word similarity (more)）"}
既会看到话题上的近邻，也会看到真正的同义词。静态向量把一个词的全部义项（sense）塌到一个点上，因此多义词（polysemous word）的邻域可能混在一起。

@similarity-analogy-word-similarity-4

. . .

@similarity-analogy-word-similarity-5
:::

::: {.slide title="词的类比（Word analogy）"}
$\mathbf{v}_b - \mathbf{v}_a + \mathbf{v}_c \approx \mathbf{v}_d$，这是经典的 A:B :: C:D 类比。查找查询向量的最近邻，就能读出 $D$。

@similarity-analogy-word-analogy-1

. . .

@similarity-analogy-word-analogy-2
:::

::: {.slide title="更多类比（More analogies）"}
类比结果好，说明训练语料编码了一种相当线性的关系（linear relation）。结果差也同样有用：它们显示出一词一向量这种嵌入的限度。

@similarity-analogy-word-analogy-3

. . .

@similarity-analogy-word-analogy-4

. . .

@similarity-analogy-word-analogy-5
:::

::: {.slide title="回顾（Recap）"}
- 训练得到的词向量即使没有显式监督（supervision），也能抓住有意义的结构：相似度、句法（syntax）、语义。
- 用于类比的向量算术只*部分*奏效：容易的情形可以，更难的情形常常挑中一个拼写错误（typo），或一个差一点的词。
- 静态嵌入（static embedding）（一词一个向量）是 2018 年之前的范式（paradigm）；上下文嵌入（contextual embedding）（下一组幻灯片里的 BERT）在现代自然语言处理中取而代之。
:::
