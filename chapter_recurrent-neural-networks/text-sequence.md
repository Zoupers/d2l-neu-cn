# 从文本到词元（From Text to Tokens）
:label:`sec_text-sequence`

本章要建模的序列（sequence）大多是文本。这带来 :numref:`sec_sequence` 里那些合成数值序列所没有的一个困难：神经网络（neural network）处理的是数值向量（vector），文本到来时却是一串原始的字符（character）。在训练（training）任何语言模型（language model）之前，我们必须决定如何把字符串切成*词元*（token）——被当作观测（observation） $x_t$ 的原子单位——以及如何把每个词元映射到一个数值索引（index）。这个看似平凡的预处理（preprocessing）选择影响深远：它决定模型（model）嵌入（embedding）层（layer）和输出层的大小、模型读到的每一篇文档的序列长度，甚至算术这样的任务会有多难。把 *The Time Machine*（《时间机器》）切成单个字符，会迫使模型走过大约 170,000 个时间步（time step）；把它切成完整的词（word），则要为大约 4,600 个不同的词各准备一个输出类别（class），却仍然无法表示训练时没有见过的词。因此，每一个现代语言模型都自带专门的分词器（tokenizer），最好把分词器看成模型本身不可分割的一部分。

我们先比较字符级（character-level）与词级（word-level）的分词（tokenization），二者处在词表（vocabulary）大小和序列长度这一权衡（trade-off）的两端。接着下降到原始字节（byte），把它当作一套通用的基础字母表（alphabet），并用*字节对编码*（byte pair encoding, BPE）直接从数据中学习一套子词（subword）词表。这一方案正是 GPT 系列模型的基础 :cite:`Sennrich.Haddow.Birch.2015,Radford.Wu.Child.ea.2019`。我们从零开始（from scratch）的实现只有几十行 Python，却能逐词元复现 GPT-2 的生产分词器。

## 读取数据集（Reading the Dataset）

贯穿本章，我们使用的语料（corpus）是 H. G. Wells 的 [The Time Machine](http://www.gutenberg.org/ebooks/35)，一部刚过 30,000 词的中篇小说（novella）。尽管真实世界的预训练（pretraining）语料大到数万亿词元，这个数据集（dataset）仍丰富得足以呈现自然语言（natural language）的统计性质，同时又小到可以在几秒内完成分词。下面的 `_download` 方法取回这本书，并把原始文本读成单独一个字符串。

```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

```{.python .input #text-sequence-converting-raw-text-into-sequence-data}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #text-sequence-converting-raw-text-into-sequence-data}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #text-sequence-converting-raw-text-into-sequence-data}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #text-sequence-converting-raw-text-into-sequence-data}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #text-sequence-reading-the-dataset-3}
import collections
import re
import tiktoken
```

```{.python .input #text-sequence-reading-the-dataset-1}
class TimeMachine(d2l.DataModule): #@save
    """The Time Machine dataset."""
    def _download(self):
        fname = d2l.download(d2l.DATA_URL + 'timemachine.txt', self.root,
                             '090b5e7e70c295757f55df93cb0a180b9691891a')
        with open(fname) as f:
            return f.read()

data = TimeMachine()
raw_text = data._download()
raw_text[:60]
```

经典的自然语言处理（natural language processing, NLP）流水线（pipeline）会激进地规范化（normalization）原始文本：剥掉标点，把全部字母折成小写，然后才把清理过的字符串切成词元。这里保留一个简单的规范化步骤，供下面的字符级与词级比较使用，也供后文仍在使用这些流水线的各节使用。尽管如此，这种预处理无疑很粗糙：它丢掉了有信息的信号（大小写分得开 "Bill" 和 "bill"），并把哪些字符重要这种脆弱的假设写死在流程里。相比之下，本节后面构造的字节级（byte-level）分词器完全不需要规范化。

```{.python .input #text-sequence-reading-the-dataset-2}
@d2l.add_to_class(TimeMachine)  #@save
def _preprocess(self, text):
    return re.sub('[^A-Za-z]+', ' ', text).lower()

text = data._preprocess(raw_text)
text[:60]
```

## 字符、词与字节（Characters, Words, and Bytes）

### 字符与词（Characters and Words）

序列模型（sequence model）每个时间步处理一个词元，因此最自然的两种选择就是单个字符和整个词。两种都看，先从字符开始。

```{.python .input #text-sequence-tokenization}
@d2l.add_to_class(TimeMachine)  #@save
def _tokenize(self, text):
    return list(text)

tokens = data._tokenize(text)
','.join(tokens[:30])
```

按空白切开，得到的则是以词为单位的词元。对每种方案，既统计*不同*词元类型（type）的数目（它决定词表大小），也统计语料中的词元总数（它决定序列长度）。

```{.python .input #text-sequence-two-ends-of-a-spectrum-1}
words = text.split()
print(f'characters: {len(set(tokens)):>6} distinct, '
      f'{len(tokens):>7} tokens in the corpus')
print(f'words:      {len(set(words)):>6} distinct, '
      f'{len(words):>7} tokens in the corpus')
```

在规范化后的文本上，字符级分词只需要 27 个符号，也永远不会遇到未知字母，但它把这部中篇小说拉成超过 170,000 个时间步。任何长程依赖（long-range dependency），例如主谓一致（subject–verb agreement），都不得不跨越几十个时间步。词级分词把同一段文本压到大约五分之一的词元数，每个词元携带的语义却多得多。可是即便在这么短的中篇小说上，按词切开也已经产生数千个不同的类型，而且词表随语料不断增长：每一个专名（proper name）、排印错误（typographical error）和屈折变化（inflection），例如 "traveller"、"travellers"、"travelled"，都要占一个条目，其中大多数只出现一两次（:numref:`sec_language-model`）。更糟的是，训练集（training set）里没有的任何词，在测试时都是*词表外*（out of vocabulary, OOV）的。:numref:`fig_granularity_spectrum` 说明了这一根本权衡：词表越大，得到的序列越短，设计上的核心问题是沿这条谱选在哪一点工作。子词分词器让我们可以灵活选择这个工作点，本节余下的大部分就用来构造一个这样的分词器。

![分词粒度（granularity）落在同一条权衡曲线上：更大的词表用更少的词元编码同一段文本。字节永远不会掉出词表；固定的词表会。字节对编码在两个极端之间插值（interpolation）。](../img/mdl-rnn-granularity-spectrum.svg)
:label:`fig_granularity_spectrum`

### 从词元到索引（From Tokens to Indices）

转向子词之前，先把经典流水线补完。本书后面好几节仍在使用它。神经网络处理的是整数索引而不是字符串，因此字符流水线和词流水线都依赖一个*词表*对象：它按出现频率从高到低，给每个不同的词元分配索引，并把未见过的词元映射到保留条目 `<unk>`（未知词元）。出现次数少于 `min_freq` 的稀有词元也可以剪掉，以保持词表紧凑，它们同样退回 `<unk>`。

```{.python .input #text-sequence-vocabulary-1}
class Vocab:  #@save
    """Vocabulary for text."""
    def __init__(self, tokens=(), min_freq=0, reserved_tokens=()):
        # Flatten a 2D list if needed
        if tokens and isinstance(tokens[0], list):
            tokens = [token for line in tokens for token in line]
        # Count token frequencies
        counter = collections.Counter(tokens)
        self.token_freqs = sorted(counter.items(), key=lambda x: x[1],
                                  reverse=True)
        # The list of unique tokens, ordered by descending frequency.
        # Reserve <unk> at index 0 so vocab[0] is the unknown token.
        self.idx_to_token = ['<unk>'] + list(reserved_tokens) + [
            token for token, freq in self.token_freqs
            if freq >= min_freq and token not in reserved_tokens]
        self.token_to_idx = {token: idx
                             for idx, token in enumerate(self.idx_to_token)}

    def __len__(self):
        return len(self.idx_to_token)

    def __getitem__(self, tokens):
        if not isinstance(tokens, (list, tuple)):
            return self.token_to_idx.get(tokens, self.unk)
        return [self.__getitem__(token) for token in tokens]

    def to_tokens(self, indices):
        if isinstance(indices, (list, tuple)) or getattr(indices, 'ndim', 0):
            return [self.idx_to_token[int(index)] for index in indices]
        return self.idx_to_token[int(indices)]

    @property
    def unk(self):  # Index for the unknown token
        return self.token_to_idx['<unk>']
```

为了测试 `Vocab`，我们在字符 `tokens` 上建立一个词表，把前十个字符映射成整数 `indices`，再用 `vocab.to_tokens` 映回去。

```{.python .input #text-sequence-vocabulary-2}
vocab = Vocab(tokens)
indices = vocab[tokens[:10]]
print('indices:', indices)
print('tokens:', vocab.to_tokens(indices))
```

便利方法 `build` 把整条经典流水线（预处理、分词和建立索引）打包成一次调用，返回整数索引组成的语料，连同它的词表。

```{.python .input #text-sequence-putting-it-all-together}
@d2l.add_to_class(TimeMachine)  #@save
def build(self, raw_text, vocab=None):
    tokens = self._tokenize(self._preprocess(raw_text))
    if vocab is None: vocab = Vocab(tokens)
    corpus = [vocab[token] for token in tokens]
    return corpus, vocab

corpus, vocab = data.build(raw_text)
len(corpus), len(vocab)
```

### 把文本看成字节（Text as Bytes）

要在字符和词之间平滑插值，首先需要一套能够表示任何字符串的基础字母表。字符本身出人意料地不适合这个角色：Unicode 在各种文字（script）、变音符号（diacritic）、数学符号和表情符号（emoji）里定义了大约 150,000 个字符，因此一旦走出纯英文，字符级词表就不再小。现代分词器再降一层。计算机上存储的每一个字符串，最终都在某种字符编码（character encoding）下表示成一串*字节*，几乎一律是 UTF-8。单个字节只取 $2^8 = 256$ 个值之一，所以字节级基础词表只有 256 个符号，而且*永远*不会遇到词表外的输入：任何字符串、任何语言，连同标点、代码或错字，都能干净地分解成字节。

UTF-8 靠变长编码（variable-length encoding）实现这种通用性：标准 ASCII 字符用一个字节，较不常见的文字和符号最多用四个字节。

```{.python .input #text-sequence-text-as-bytes}
s = 'Hello, naïve café: 你好 🚀'
print(len(s), 'characters,', len(s.encode('utf-8')), 'bytes')
for ch in 'a é 你 🚀'.split():
    print(repr(ch), '->', list(ch.encode('utf-8')))
n_bytes = len(raw_text.encode('utf-8'))
print(f'The novella: {n_bytes} bytes, {n_bytes / len(words):.1f} per word')
```

这套通用字母表的代价是序列长度。中篇小说膨胀到将近 180,000 个字节（每个词超过五个词元）；像 "é" 这样的带重音字母需要两个字节，汉字需要三个，表情符号需要四个，原始字节序列就把非英文文本拉得更长。后面的一切都保留字节的通用性，同时把序列再压缩回能够处理的长度。

## 字节对编码（Byte Pair Encoding）

### 合并规则（The Merge Rule）

字节对编码起初是一种压缩（compression）方案：把最频繁的相邻字节对换成一个新符号，然后重复 :cite:`Gage.1994`。:citet:`Sennrich.Haddow.Birch.2015` 把同一条规则用到词内部的字符上，为机器翻译（machine translation）得到子词单元，GPT-2 则把它放回原始字节 :cite:`Radford.Wu.Child.ea.2019`。我们构造的就是这个字节级变体。它从 256 个单字节符号开始，贪心（greedy）地扩大词表：每一轮统计训练语料中每一对相邻词元，把最频繁的一对合并（merge）成单个新词元，如此重复，直到词表达到目标大小。每一次合并把语料缩短的长度恰好等于它所替换的出现次数，因此字节对编码是一种贪心压缩算法，学到的词表就是语料中最常反复出现的那些片段的词典。

把算法用手走一遍，它的行为就清楚了。考虑一个玩具语料，五个不同的词合计出现八次：

```
hug pug pun bun hugs hug hug pug
```

原始语料长 32 个字节。最频繁的相邻对是（`u`, `g`），出现六次（在 "hug"、"pug" 和 "hugs" 里），因此第一次合并引入新词元 `ug`。把 `ug` 处处替换之后，最频繁的相邻对变成（`h`, `ug`），过程继续：

| 步骤 | 最频繁的对 | 次数 | 新词元 | 语料长度 |
|:----:|:------------------:|:-----:|:---------:|:-------------:|
| 0    | （从字节开始） |       |           | 32            |
| 1    | `u`, `g`           | 6     | `ug`      | 26            |
| 2    | `h`, `ug`          | 4（并列） | `hug`   | 22            |
| 3    | `hug`, `' '`       | 3（并列） | `'hug '` | 19           |

注意第 2 步和第 3 步都有并列：第 2 步（`ug`, `' '`）也出现四次，第 3 步（`' '`, `p`）和（`' '`, `hug`）也出现三次。按通行约定，并列时取语料中出现得更早的那一对。

从这个走查里直接得出两个重要性质。第一，合并是分层复合的：因为 `hug` 由 `h` 和 `ug` 组成，学到的词表在字节字母表上定义了一棵*合并树*（merge tree）（:numref:`fig_merge_tree`），任何未见文本都可以通过重放学到的合并来切分。例如 "hugs" 干净地拆成 `hug` 和 `s`，而罕见词 "bun" 仍是三个原始字节——任何未被学到的合并碰到的子串，都直接退回单个字节。第二，注意第 3 步把一个词和它的*尾随空格*（trailing space）熔在一起。尾随空格本身无害，但没有什么能阻止后续合并把下一个词的开头也粘上来。在真实语料上，不加约束的字节对编码很容易造出多词词元，这个缺陷我们马上补上。

![玩具语料上学到的前三次合并，在字节字母表上形成一棵树。新文本复用这棵树："hugs" 变成两个词元，未见过的片段则退回字节。](../img/mdl-rnn-merge-tree.svg)
:label:`fig_merge_tree`

### 实现（Implementation）

字节对编码用三段简短的代码实现。首先，`BPETokenizer` 类保存分词器的状态：编号（id）0 到 255 表示原始字节，每一次学到的合并取得下一个可用的整数编号，因此编号同时充当合并*秩*（rank）（编号更小，表示合并更早）。字典 `merges` 把每一对被合并的编号映射到新编号，`vocab` 把每个编号映射到对应的字节串。参数 `pattern` 和 `specials`，以及 `byte_ids`，要到本节后面才用到，此刻可以先忽略。我们还导入 `regex` 包，它是 Python 标准模块 `re` 的扩展，支持预分词（pre-tokenization）所需的 Unicode 字符类（例如 `\p{L}` 表示任意字母）。

```{.python .input #text-sequence-implementation-1}
#@save
import regex

class BPETokenizer:  #@save
    """Byte-level BPE tokenizer trained by iterated most-frequent-pair
    merges.

    Token ids 0..255 are raw bytes; learned merges get ids
    256..vocab_size-1; special tokens sit above those and are never
    produced by BPE itself. `pattern` is an optional pre-tokenization
    regex: text is split into chunks and merges never cross chunk
    boundaries.
    """

    GPT2_PATTERN = (r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+"
                    r"| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+")

    def __init__(self, vocab_size=1024, pattern=None,
                 specials=('<pad>', '<bos>', '<eos>')):
        self.vocab_size, self.pattern = vocab_size, pattern
        self.merges = {}                                  # (id, id) -> new id
        self.vocab = {i: bytes([i]) for i in range(256)}  # id -> bytes
        self.byte_ids = list(range(256))                  # byte value -> id
        self.specials = {s: vocab_size + i for i, s in enumerate(specials)}

    def __len__(self):
        return self.vocab_size + len(self.specials)

    @property
    def pad(self):
        return self.specials['<pad>']

    @property
    def bos(self):
        return self.specials['<bos>']

    @property
    def eos(self):
        return self.specials['<eos>']

    def _chunks(self, text):
        return [text] if self.pattern is None else regex.findall(
            self.pattern, text)
```

训练和编码都依赖同一个核心操作：把目标相邻编号对的每一次出现，替换成它们合并后词元的编号。辅助函数 `_merge` 从左向右扫描，每当 `pair` 匹配就写入 `new_id` 并前进两步，否则复制一个编号。因此在字符串 `aaa` 上，对（`a`, `a`）只在左侧替换一次，而不是重叠地替换。

```{.python .input #text-sequence-implementation-3}
@d2l.add_to_class(BPETokenizer)  #@save
def _merge(self, ids, pair, new_id):
    """Replace every occurrence of pair in ids by new_id."""
    out, i = [], 0
    while i < len(ids):
        if i + 1 < len(ids) and (ids[i], ids[i + 1]) == pair:
            out.append(new_id)  # Merge the pair and skip past it
            i += 2
        else:
            out.append(ids[i])
            i += 1
    return out
```

训练重复刚才用手走过的同一个循环：统计全部相邻对，把最频繁的一对处处合并，并记下得到的规则。和走查里一样，并列判给先被看到的那一对，这正是 Python 的 `max` 的行为。一个实用的优化是，相同的文本块（chunk）只存一份，它们的对计数按该块在语料中的频率加权。预分词之前，整个语料是权重为 1 的单独一块；一旦预分词把文本拆成词，一个常见词就只处理一次，而不是成千上万次。生产用的字节对编码训练器更进一步，在每次合并的附近增量更新对计数；这里我们每一步之后直接重数，宁愿慢一点，也要把过程写清楚。

```{.python .input #text-sequence-implementation-4}
@d2l.add_to_class(BPETokenizer)  #@save
def train(self, text):
    """Learn vocab_size - 256 merges, most frequent pair first."""
    chunk_freq = collections.Counter(self._chunks(text))
    seqs = [list(chunk.encode('utf-8')) for chunk in chunk_freq]
    for new_id in range(256, self.vocab_size):
        pairs = collections.Counter()
        for seq, w in zip(seqs, chunk_freq.values()):
            for pair in zip(seq, seq[1:]):
                pairs[pair] += w  # A chunk that occurs w times counts w times
        if not pairs:
            break  # nothing left to merge
        pair = max(pairs, key=pairs.get)
        self.merges[pair] = new_id
        self.vocab[new_id] = self.vocab[pair[0]] + self.vocab[pair[1]]
        seqs = [self._merge(seq, pair, new_id) for seq in seqs]
```

在玩具语料上把 `BPETokenizer` 训练三次合并（`vocab_size=256 + 3`），再查看 `toy_tok.merges`，就复现了上面手工走查的三步合并：

```{.python .input #text-sequence-implementation-2}
toy_tok = BPETokenizer(vocab_size=256 + 3)
toy_tok.train('hug pug pun bun hugs hug hug pug')
for (a, b), new_id in toy_tok.merges.items():
    print(f'{toy_tok.vocab[a]} + {toy_tok.vocab[b]} -> '
          f'{toy_tok.vocab[new_id]}')
```

### 编码与解码（Encoding and Decoding）

训练产生一张合并表。要*编码*一段新文本，我们从它的原始 UTF-8 字节出发，反复合并秩最低的相邻对，直到没有相邻对还出现在表中。注意，编码只查阅合并秩，从不查阅语料计数，因此它是这张学到的表的纯函数（pure function）：**分词器完全由它的合并秩定义**。先应用秩最低的合并，是在忠实地重走训练，因为每一次训练合并都是在所有更早的合并已经施加过的文本上学到的（这一性质在练习里被形式化）。*解码*还更简单：每个词元编号直接映射到一段字节序列，于是我们拼接这些字节并按 UTF-8 解码，使用 `errors='replace'`，使生成模型（generative model）吐出的任何残缺或畸形字节序列体面地退化，而不是抛出异常。

```{.python .input #text-sequence-encoding-and-decoding-1}
@d2l.add_to_class(BPETokenizer)  #@save
def _encode_chunk(self, text_bytes):
    ids = [self.byte_ids[b] for b in text_bytes]
    while len(ids) > 1:
        # The lowest-rank merge applicable anywhere in this chunk
        pair = min(zip(ids, ids[1:]),
                   key=lambda p: self.merges.get(p, float('inf')))
        if pair not in self.merges:
            break
        ids = self._merge(ids, pair, self.merges[pair])
    return ids

@d2l.add_to_class(BPETokenizer)  #@save
def encode(self, text, allow_special=False):
    if allow_special and self.specials:
        pat = '(' + '|'.join(regex.escape(s) for s in self.specials) + ')'
        ids = []
        for part in regex.split(pat, text):
            if part in self.specials:
                ids.append(self.specials[part])
            elif part:
                ids.extend(self.encode(part))
        return ids
    return [i for chunk in self._chunks(text)
            for i in self._encode_chunk(chunk.encode('utf-8'))]

@d2l.add_to_class(BPETokenizer)  #@save
def decode(self, ids):
    specials = {i: s.encode('utf-8') for s, i in self.specials.items()}
    data = b''.join(self.vocab[i] if i in self.vocab else specials[i]
                    for i in ids)
    return data.decode('utf-8', errors='replace')
```

在这个玩具分词器上，编码与手工走查一致，解码则把原来的字符串干净地恢复出来。

```{.python .input #text-sequence-encoding-and-decoding-2}
print([toy_tok.vocab[i] for i in toy_tok.encode('hugs')])
print([toy_tok.vocab[i] for i in toy_tok.encode('bun')])
toy_tok.decode(toy_tok.encode('hug pug hugs'))
```

### 在 The Time Machine 上训练（Training on The Time Machine）

为了看字节对编码从真实散文里学到什么，我们在 *The Time Machine* 上训练它。词元列表和生成的段落常常超出印刷页的宽度，因此先定义一个小的打印辅助函数，把长行整齐地折行，供这里和本书其余部分使用。

```{.python .input #text-sequence-training-on-the-time-machine-3}
#@save
import textwrap

def print_wrapped(*args, width=76):  #@save
    """Print like `print`, folding each line to the width of a page."""
    for line in ' '.join(str(a) for a in args).split('\n'):
        print(textwrap.fill(line, width, subsequent_indent='    '))
```

现在直接在这部中篇小说未经规范化的原始文本上，训练一个 1,024 词元的词表。最早的合并抓住常见的字母对，最后的合并则从 Wells 的散文里组装出整个词。不过要注意，下面编码样本里有一个词元是双词复合 `"Time Traveller "`，空格也包括在内。这个产物我们接下来考察。

```{.python .input #text-sequence-training-on-the-time-machine-1}
tok = BPETokenizer(vocab_size=1024)
tok.train(raw_text)
merged_ids = list(tok.merges.values())
print('first:', [tok.vocab[i] for i in merged_ids[:8]])
print('last: ', [tok.vocab[i] for i in merged_ids[-8:]])
ids = tok.encode('The Time Traveller smiled. Are you sure?')
print_wrapped(len(ids), 'tokens:', [tok.vocab[i] for i in ids])
```

词表变大时，序列会短多少？因为合并恰好按学习顺序编号，在同一语料上训练得到的任何较小的字节对编码词表，都是较大词表的一个*前缀*（prefix）：只保留编号严格小于 $|\mathcal{V}|$ 的合并，复现的就是把训练停在大小 $|\mathcal{V}|$ 时所得到的那个分词器。因此一次训练就能把词表大小从 256 扫到 4,096。下面在中篇小说的前 10,000 个字符上，用每个词元的字节数来度量压缩。练习 :exref:`ex_text-sequence-pretok-ablation` 评估的则是留出（held-out）文本。

```{.python .input #text-sequence-training-on-the-time-machine-2}
big = BPETokenizer(vocab_size=4096)
big.train(raw_text)
excerpt = raw_text[:10000]
sizes = [256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096]
ratios = []
for v in sizes:
    sub = BPETokenizer(vocab_size=v)  # the first v - 256 merges of big
    sub.merges = {p: i for p, i in big.merges.items() if i < v}
    sub.vocab = {i: b for i, b in big.vocab.items() if i < v}
    ratios.append(len(excerpt.encode('utf-8')) / len(sub.encode(excerpt)))
d2l.plot(sizes, [ratios], 'vocabulary size', 'bytes per token',
         xscale='log')
```

词表每增大一倍，压缩大约获得一份恒定的收益，因此每个词元的字节数随词表大小近似按对数（logarithm）增长。这种缩放（scaling）直接来自贪心合并规则：`"e "`、`"th"` 和 `"d "` 这样的早期合并各自塌掉数千次出现，而第 4,000 次合并只塌掉寥寥几次。不过应当小心，不要把这条曲线盲目外推到 50,000 到 200,000 词元的生产词表。图的上端被抬高了，因为评估用的就是训练分词器的同一段文本，那里 4,096 词元的词表记住了 *The Time Machine* 特有的词和短语。在一般的英文散文上，生产词表通常达到每个词元四到五个字节，大约每个词一个词元，下面我们会加以验证。它们把多出来的容量用在更罕见的词、源代码，以及 `o200k_base` 这类多语言（multilingual）词表中的其他语言上。

### 预分词（Pre-Tokenization）

复合词元 `"Time Traveller "` 远非孤例。真正的词片段之外，不加约束的分词器还积累了几十个跨过词边界（boundary）的词元：

```{.python .input #text-sequence-pre-tokenization-telling-bpe-where-words-end-1}
crossers = [v.decode('utf-8', 'replace') for i, v in tok.vocab.items()
            if i >= 256 and b' ' in v.strip(b' ')]
print_wrapped(len(crossers), 'tokens cross a word boundary, e.g.',
              crossers[:8])
```

尽管 `"of the "` 这样的多词合并有助于压缩训练文本，它们是脆弱的复合体：词表槽位被固定短语占去，组成词的统计证据却被拆散（因为 `"of"` 现在散落在许多不同的词元里）。因此每一个生产用的字节对编码分词器都在合并之前插入一个*预分词*阶段。正则表达式（regular expression）先把输入字符串切成块，字节对编码严格*在*每个块内部训练和施加，使合并永不跨越块的边界。GPT-2 的模式 :cite:`Radford.Wu.Child.ea.2019` 存在 `BPETokenizer.GPT2_PATTERN` 里，由五个分支组成：

```
's|'t|'re|'ve|'m|'ll|'d        common English contractions, split off
| ?\p{L}+                      a run of letters, with its leading space
| ?\p{N}+                      a run of digits, with its leading space
| ?[^\s\p{L}\p{N}]+            a run of punctuation or other symbols
|\s+(?!\S)|\s+                 remaining whitespace
```

这个模式写下了三条刻意的约定：每个词保留它的*前导空格*（leading space）（是 `" the"` 而不是 `"the "`），使空白随词本身走；字母、数字和标点被分成不同的块，使数字和符号永不熔到词上；常见的英语缩约词（contraction）被拆成独立的块。

```{.python .input #text-sequence-pre-tokenization-telling-bpe-where-words-end-2}
regex.findall(BPETokenizer.GPT2_PATTERN,
              "The traveller's clock struck 12,345 times.")
```

启用预分词只需要把 `pattern` 传给 `BPETokenizer`。:numref:`fig_pretok_pipeline` 画出从原始文本到词元编号的整条流水线。与不加约束的那次运行相比，每一个跨边界的复合体都消失了，腾出的词表槽位留给带前导空格的完整词。最早的合并现在把常见字母接到前导空格上（`" t"`、`" a"`），或接上常见的字母对（`"he"`、`"in"`）。

```{.python .input #text-sequence-pre-tokenization-telling-bpe-where-words-end-3}
bpe = BPETokenizer(vocab_size=1024, pattern=BPETokenizer.GPT2_PATTERN)
bpe.train(raw_text)
crossers = [v for i, v in bpe.vocab.items()
            if i >= 256 and b' ' in v.strip(b' ')]
print('boundary-crossing tokens now:', len(crossers))
gained = sorted(set(bpe.vocab.values()) - set(tok.vocab.values()),
                key=lambda v: (-len(v), v))
print_wrapped('longest tokens gained instead:',
              [v.decode('utf-8', 'replace') for v in gained[:6]])
print('first merges:', [bpe.vocab[i] for i in list(bpe.merges.values())[:6]])
```

![预分词作用在一个真实的句子上。正则表达式先把文本切成块：带前导空格的词、数字串，以及标点。字节对编码的合并随后在每个块内部进行，并且永远不能跨越块的边界。](../img/mdl-rnn-pretokenization-pipeline.svg)
:label:`fig_pretok_pipeline`

## 特殊词元（Special Tokens）
:label:`subsec_special-tokens`

训练和线上服务的流水线还需要一小集控制词元，它们的含义属于*基础设施*（infrastructure），而不是文本本身：`<pad>` 把较短的序列填充到统一的批量（batch）长度，`<bos>` 标记序列的开始，`<eos>` 让模型发出生成已经结束的信号，:numref:`sec_decoding` 的解码器（decoder）把它当作停止提示来监视。我们的 `BPETokenizer` 把这些特殊词元（special token）的编号放在字节对编码范围*之上*——一条刻意的安全不变量（invariant），保证普通文本永远不会意外地编码成特殊词元。否则，任何包含字面字符 `"<eos>"` 的文档或用户消息，都可能把控制信号直接注入模型的输入流。这是*提示注入*（prompt injection）的一条经典途径：不受信任的用户文本被解释成系统指令。因此，除非调用者显式传入 `allow_special=True`，我们的 `encode` 方法都把特殊词元字符串当作普通字节，与 `tiktoken` 的 `allowed_special` 防护一致（后者默认会报错）。

```{.python .input #text-sequence-special-tokens}
print('as plain text:  ', bpe.encode('<bos>the time machine'))
print('as control code:', bpe.encode('<bos>the time machine',
                                     allow_special=True))
print('pad/bos/eos ids:', bpe.pad, bpe.bos, bpe.eos, '| len:', len(bpe))
```

## 实际中的分词器（Tokenizers in the Wild）

### 生产分词器的秩表（The Rank Table of a Production Tokenizer）

大多数已经广泛部署的语言模型，包括 GPT 系列以及从第 3 版起的 Llama，依靠的都是沿着这些线索构造的字节级字节对编码分词器，只不过是在大得多的语料上训练的。GPT-2 的分词器 :cite:`Radford.Wu.Child.ea.2019` 被紧凑地存成一张查找表（lookup table），把每个词元的字节序列映射到它的合并秩，并配上预分词的正则表达式和特殊词元登记表；里面没有神经网络。（其他子词家族，例如 WordPiece 或 Unigram，还会额外存储文本规范化规则，或用于在相互竞争的切分之间做选择的词元概率。）OpenAI 的 `tiktoken` 库直接带有 GPT-2 的秩表。下面我们查看刚好跨在单字节与学到的合并之间的那些条目——注意 `_mergeable_ranks` 前面的下划线表示这是一个内部属性，名字可能随库的版本而改变。

```{.python .input #text-sequence-what-a-production-tokenizer-stores}
enc = tiktoken.get_encoding('gpt2')
print(list(enc._mergeable_ranks.items())[254:260])
print(enc._special_tokens)
```

秩 0 到 255 对应按一种置换（permutation）排列的单个字节（GPT-2 把可打印的 ASCII 字符放在前面），从秩 256 起则是按训练顺序排列的学到的合并——布局与我们的 `BPETokenizer` 完全相同。值得注意的是，GPT-2 从 40 GB 网页文本里学到的前四次合并（`" t"`、`" a"`、`"he"` 和 `"in"`），与 `bpe` 从一部十九世纪的中篇小说里学到的前四次合并相同，这反映出最频繁的英语字符模式是稳定的。

### 验证我们的实现（Verifying Our Implementation）

因为字节对编码分词器完全由它的秩表规定，我们可以把 GPT-2 公布的秩直接装进自己的 `BPETokenizer` 编码器（encoder）。每个秩成为一个词元编号，256 个单字节条目定义字节的置换。由于公布的表只记录每个词元的最终字节，而不是形成它的那对父词元，我们通过在该词元的字节上重放所有更低秩的合并、直到恰好剩下两段，来重建每一个合并对。下面的重建细节可以略读；要点是紧随其后的验证单元格。

```{.python .input #text-sequence-verifying-our-implementation-1}
@d2l.add_to_class(BPETokenizer)  #@save
@classmethod
def from_tiktoken(cls, name):
    """Load a published bytes->rank table (e.g. 'gpt2') into our encoder."""
    import tiktoken  # lazy: d2l itself does not require tiktoken
    enc = tiktoken.get_encoding(name)
    ranks = enc._mergeable_ranks
    tok = cls(vocab_size=len(ranks), pattern=enc._pat_str, specials=())
    tok.specials = dict(enc._special_tokens)
    tok.vocab = {rank: b for b, rank in ranks.items()}
    tok.byte_ids = [ranks[bytes([b])] for b in range(256)]
    for token, rank in ranks.items():
        if len(token) > 1:  # recover which pair merged into this token
            parts = [bytes([b]) for b in token]
            while len(parts) > 2:
                a, b = min(zip(parts, parts[1:]),
                           key=lambda p: ranks.get(p[0] + p[1],
                                                   float('inf')))
                i = list(zip(parts, parts[1:])).index((a, b))
                parts[i:i + 2] = [a + b]
            tok.merges[ranks[parts[0]], ranks[parts[1]]] = rank
    return tok
```

在一段混合了散文、数字、带重音字符、货币符号和表情符号的测试段落上，我们的编码器与 `tiktoken` 逐词元一致——本书每次构建时都会自动检查这个断言。

```{.python .input #text-sequence-verifying-our-implementation-2}
ours = BPETokenizer.from_tiktoken('gpt2')
para = ('The Time Traveller (for so it will be convenient to speak of '
        'him) was expounding a recondite matter to us; his pale grey '
        'eyes shone and twinkled. Prices rose 3.5% in 1895, and naïve '
        'café patrons paid £12,345 more! 🚀')
assert ours.encode(para) == enc.encode(para)
print(len(ours.encode(para)), 'tokens, identical to tiktoken')
print([ours.vocab[i].decode('utf-8', 'replace')
       for i in ours.encode(para)[:8]])
```

大型生产词表把 *The Time Machine* 压缩得怎么样？下面把我们的 1,024 词元分词器，与 GPT-2 的 50,257 词元词表，以及 GPT-4o 使用的大约 200,000 词元的词表 `o200k_base` 做比较。

```{.python .input #text-sequence-verifying-our-implementation-3}
rows = [('ours (1k, in-domain)', len(bpe.encode(raw_text)))]
for name in ('gpt2', 'o200k_base'):
    e = tiktoken.get_encoding(name)
    rows.append((f'{name} ({len(e._mergeable_ranks) // 1000}k)',
                 len(e.encode(raw_text))))
for name, n in rows:
    print(f'{name:>22}: {n:>6} tokens, {n_bytes / n:.2f} bytes/token')
```

尽管我们的词表小了 50 到 200 倍，它达到的压缩比（compression ratio）仍大约是它们的三分之二，因为它是专门在这部中篇小说上训练的。像任何统计模型（statistical model）一样，分词器是其训练分布（training distribution）的一个压缩模型，在与构建它的语料相似的文本上表现最好。

### 生育率、数字与异常词元（Fertility, Digits, and Glitch Tokens）
:label:`subsec_fertility-digits-glitch`

分词器在给定语言里平均为每个词花费的词元数，称为它的*生育率*（fertility）。因为 GPT-2 的分词器主要在英文网页文本上训练，把完全同一句话译成三种语言，得到的词元数会截然不同：

```{.python .input #text-sequence-fertility-digits-and-glitch-tokens-1}
sentences = {
    'English': 'The time traveller returned after many years.',
    'German': 'Der Zeitreisende kehrte nach vielen Jahren zurück.',
    'Greek': 'Ο ταξιδιώτης του χρόνου επέστρεψε μετά από πολλά χρόνια.'}
for lang, s in sentences.items():
    gpt2, o200k = [len(tiktoken.get_encoding(e).encode(s)) / len(s.split())
                   for e in ('gpt2', 'o200k_base')]
    print(f'{lang:>8}: {gpt2:.2f} (gpt2), {o200k:.2f} (o200k_base) '
          'tokens per word')
```

在 GPT-2 的分词器下，一个希腊语词大约消耗七个词元（每个希腊字母占两个 UTF-8 字节，而且学到的希腊语合并极少），英文则大约每个词一个词元。因此，一个 1,024 词元的上下文（context）窗口大约能放下 900 个英文词，却只有大约 140 个希腊语词，使非英语用户的推理（inference）既更慢也更贵。相比之下，多语言的 `o200k_base` 词表把希腊语生育率降到大约每个词两个词元。

数字揭示了分词的细微细节如何重塑模型必须学习的东西。GPT-2 在字节对编码碰巧发现频繁片段的地方切开数字序列，而较新的分词器在预分词时把数字块的上限设为三个字符，使切分更加均匀：

```{.python .input #text-sequence-fertility-digits-and-glitch-tokens-2}
for name in ('gpt2', 'o200k_base'):
    e = tiktoken.get_encoding(name)
    print(f'{name}: 12345678 ->',
          [e.decode([t]) for t in e.encode('12345678')])
```

即便如此，两种切分都对不齐位值（place value）算术的竖式。位值算术把数字从右向左分成个位、十位和百位。在从左向右的三位上限下，`"12345678"` 被拆成 `"123"`、`"456"` 和 `"78"`，迫使语言模型跨越错位的边界做进位。这种错配是语言模型算术错误的一个众所周知的原因，也有助于解释为什么插入标准的千位分隔符（`"12,345,678"`）能使数值任务更容易。

最后，词表条目是否可靠，只取决于训练期间模型对它的接触有多少。早期 GPT-2 和 GPT-3 的词表包含 `" SolidGoldMagikarp"` 这样的词元——一个 Reddit 用户名，在*分词器*的训练语料里出现得足够频繁，因而赢得了一次专门的合并，在*语言模型*的预训练数据里却基本缺席。这样一个*异常词元*（glitch token）仍然可以从用户提示中产生，尽管它的嵌入向量几乎没有收到梯度（gradient）更新；若被提示去重复它，早期模型常常以回避或无关的词作答。

```{.python .input #text-sequence-fertility-digits-and-glitch-tokens-3}
enc.encode(' SolidGoldMagikarp')  # one token for an 18-character string
```

## 小结

分词器把原始文本和神经网络所消费的整数序列连接起来。它的词表大小支配着序列长度与输出层大小之间的核心权衡，而固定的词级词表还会在未见的词上断开。字节级字节对编码从 256 个单字节符号开始，从而完全消除词表外输入，并贪心地合并最频繁的相邻词元对，直到达到目标词表大小。因为编码严格按秩顺序重放学到的合并，单是合并表就定义了分词器。实践中，预分词的正则表达式阻止合并跨越词的边界，特殊控制词元则被分配字节对编码范围之上的编号，使普通文本不能把它们合成出来。GPT-2 的生产分词器在更大规模上遵循这套完全相同的构造，我们的实现逐词元复现了它；它在各语言上不同的生育率、切分数字时的怪癖，以及它的异常词元，都是训练数据与合并规则的直接后果。下一节我们转向对分词器所产生的词元序列建模。

## 练习

1. **按秩编码。** 设一个 `vocab_size=258` 的 `BPETokenizer` 恰好学到两次合并：（`b`, `c`）的编号是 256，然后（`a`, `b`）的编号是 257。`_encode_chunk` 的*秩规则*总是施加当前可用、秩最低的那一次合并。*最左规则*总是选取合并表中位置最靠左的那对相邻词元来合并。
    1. 在两条规则下分别切分字符串 "abc"。
    1. 给出训练结束时，训练语料中每一次 "abc" 的切分，并说明哪一条规则与它一致。

1. [code] **特殊词元的往返。** :numref:`subsec_special-tokens` 把特殊词元放在字节对编码的编号范围之上，使普通文本永远不能产生它们。构造一个 `BPETokenizer`，其 `specials` 在三个默认值之外再加一个文档分隔符 `<sep>`，并在 `raw_text` 上训练它。设 `x` 是用 `<sep>` 连起来的两篇短文档。
    1. 把 `x` 编码一次带 `allow_special=True`、一次不带，并检查两段编号序列都能解码成 `x`。
    1. 把解码得到的文本再编码一次带 `allow_special=True`、一次不带。每一次再编码复现的是上一小问里的哪一段编号序列？说明这对一条流水线意味着什么：它先解码模型的输出，稍后又把这段文本作为输入送回去。
    1. 当特殊字符串出现在不允许包含它的文本里时，`tiktoken` 会报错，而 `encode` 把该字符串当作普通字节。请为两种策略各举一种更可取的情形。

    *改编自 Andrej Karpathy,
    [minbpe](https://github.com/karpathy/minbpe/blob/master/exercise.md),
    第 4 步。*

1. [code] **数字分块。** 用 `tiktoken` 的 `gpt2` 和 `o200k_base` 编码，对加法提示 "1234+5678="、"1234+567=" 和 "567+678=" 以及它们的和 "6912"、"1801" 和 "1245" 做分词，写出每个数的词元边界。
    1. 在 `o200k_base` 的三位上限下，给每个数字词元标上它所覆盖的位值（个位、十位、百位、千位）。对每个提示，说明两个加数与和在对应位置上的词元是否覆盖相同的位值。解释当它们不相同时，一个逐词元做加法的模型会出什么问题。
    1. 提出一条使词元与位值对齐的预分词规则，并说明你这条规则的一个缺点。

1. **异常词元。** :numref:`subsec_fertility-digits-glitch` 把异常词元归因于这样一个字符串：它在分词器的训练语料里频繁，在语言模型的训练语料里罕见。
    1. 为什么 `BPETokenizer.train` 的合并规则把这样一个字符串变成单个词元，而不是若干片段？预分词在确定该词元的范围时起什么作用？
    1. 给定训练好的嵌入表和模型的训练语料，提出一个标出异常词元的检验，并说明这两份输入各自贡献什么。

1. [code] **预分词消融（ablation）。** ● 把 `raw_text` 分成前 90% 和后 10%。在前一部分上训练两个 4,096 词元的分词器，二者只在模式上不同：一个没有模式，训练方式与 `big` 相同；一个使用 `BPETokenizer.GPT2_PATTERN`。
    1. 列出每个分词器学到的 20 个最长词元，并标出那些跨越不止一个词的。
    1. 度量哪一个把前一部分压缩得更好，并用合并规则解释这一结果。
    1. 在后 10% 上度量两个分词器的每个词元字节数。哪一个分词器在这段留出文本上损失的压缩比例更大，哪一个把它压缩得更好？把两个答案都与你列出的词元联系起来。
   :exlabel:`ex_text-sequence-pretok-ablation`

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/115)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/3857)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/3858)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/18011)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §8.2]{.kicker}

从文本到词元<br>**字符与词 · UTF-8 字节 · 字节对编码 · 合并树 · 正则预分词 · 特殊词元 · 生产分词器**
:::
:::

::: {.slide title="为什么分词是模型不可分割的一部分（Why Tokenization Is an Integral Part of the Model）"}
[动机与核心图景]{.kicker}

::: {.cols .vc}
::: {.col}
- **嵌入与输出的参数占用：** $\mathcal{V}$ 中的每一个词元都在 $\mathbf{E} \in \mathbb{R}^{|\mathcal{V}| \times d}$ 里占一行，并在 $\mathbf{W}_{\textrm{hq}} \in \mathbb{R}^{h \times |\mathcal{V}|}$ 里占一列，占我们 §{sec_rnn} 的循环神经网络（recurrent neural network, RNN）参数（parameter）的 $89\%$。
- **有效上下文跨度（$T$）：** 把 *The Time Machine* 切成字符，得到 $173{,}428$ 个时间步，主谓一致不得不跨越几十次循环更新。
- **开放词表下的稳健性：** 切成 $32{,}775$ 个完整的词（$4{,}579$ 个类型）会在测试时的任何未见词上断开（词表外）；子词字节对编码在两端之间插值，词表外为零。
:::

::: {.col .fig .big}
@fig:ch08-rnn-tokenizer-impact
:::
:::
:::

::: {.slide title="读入并规范化 The Time Machine（Ingesting and Normalizing The Time Machine）"}
[语料流水线]{.kicker}

我们使用的语料是 H. G. Wells 的 *The Time Machine*（约 30,000 词，178,979 个 UTF-8 字节）。经典的字符与词流水线激进地规范化文本，我们的字节级字节对编码分词器则无损地处理 `raw_text`：

@text-sequence-reading-the-dataset-1
:::

::: {.slide title="读入并规范化 The Time Machine（续）（Ingesting and Normalizing The Time Machine (cont.)）"}
[语料流水线]{.kicker}

@text-sequence-reading-the-dataset-2

::: {.d2l-note .warn}
**为什么激进的规范化是脆弱的：** 去掉非 ASCII 字符并折叠大小写（`re.sub('[^A-Za-z]+', ' ', text).lower()`）会抹掉标点、数字、代码语法，以及专名之间的区别（*"Bill"* 与 *"bill"*）。
:::
:::

::: {.slide title="粒度权衡：字符与词（The Granularity Trade-Off: Characters vs. Words）"}
[谱的两端]{.kicker}

字符级与词级分词处在词表大小 $|\mathcal{V}|$ 和语料序列长度 $T$ 这条权衡曲线的两端：

::: {.cols .vc}
::: {.col}
@!text-sequence-two-ends-of-a-spectrum-1

- **字符（$|\mathcal{V}| = 27$，$T = 173{,}428$）：** 输出层很小，也没有未知的 ASCII 字母，但序列长出 $5.3\times$，单个词元几乎不带语义。
- **词（$|\mathcal{V}| = 4{,}579$，$T = 32{,}775$）：** 序列紧凑，词元语义丰富，但屈折形式（*"traveller"*、*"travellers"*、*"travelled"*）拆散了计数，未见的测试词会掉出词表。
:::

::: {.col .fig}
![](../img/mdl-rnn-granularity-spectrum.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="经典索引：Vocab 与 `<unk>` 回退（Classical Indexing: Vocab and the `<unk>` Fallback）"}
[经典的词级词表与字符词表]{.kicker}

::: {.cols .vc}
::: {.col}
@text-sequence-vocabulary-2

@text-sequence-putting-it-all-together
:::

::: {.col .fig}
@fig:ch08-rnn-vocab-unk

- **`<unk>` 塌缩：** 把每一个稀有（`< min_freq`）或未见的词映射到索引 `0 (<unk>)`，会抹掉词法词干（morphological stem），并在评估（evaluation）时招致明确的按字符拼写的惩罚（§{sec_language-model}）。
:::
:::
:::

::: {.slide title="UTF-8 字节：一套通用的 256 符号基础字母表（UTF-8 Bytes: A Universal 256-Symbol Base Alphabet）"}
[把文本看成字节]{.kicker}

::: {.cols .vc}
::: {.col}
@text-sequence-text-as-bytes

- **零词表外的保证：** 因为一个字节取 $2^8 = 256$ 个值，任何文字、代码或表情符号中的任何字符串都能无损地分解成编号 `0..255`。
- **变长的字节宽度：** UTF-8 在 ASCII 上花 1 个字节，在拉丁变音符号和希腊文上花 2 个，在中日韩文字（CJK）上花 3 个，在表情符号上花 4 个（整部中篇小说共 $178{,}979$ 个字节）。
:::

::: {.col .fig .narrow}
@fig:ch08-rnn-utf8-bytes
:::
:::
:::

::: {.slide title="字节对编码（BPE）：贪心的对合并（Byte Pair Encoding (BPE): Greedy Pair Merging）"}
[字节对编码算法]{.kicker}

::: {.cols .vc}
::: {.col}
- **迭代的贪心压缩（Sennrich 等人，2016）：** 从 256 个单字节词元（`0..255`）开始。每一步统计全部相邻词元对，把最频繁的一对合并成一个新的词元编号（`256, 257, ...`），重复直到达到 $|\mathcal{V}|$。
- **语料长度的缩短：** 把计数为 $c$ 的一对处处替换，训练序列就缩短 $c$ 个词元（像 `'aaa'` 这样的连续串还要扣掉自身重叠）。
- **词元编号即合并秩：** 因为编号按顺序分配（`256, 257, ...`），一个词元的整数编号记录了它的合并被学到时的精确秩顺序。
:::

::: {.col .fig .big}
@fig:ch08-rnn-bpe-greedy-loop
:::
:::
:::

::: {.slide title="分层的合并树与字节回退（Hierarchical Merge Trees and Byte Fallback）"}
[子词上的泛化]{.kicker}

因为较晚的合并会把较早的合并所创建的词元组合起来（`'h'` + `'ug'` $\to$ `'hug'`），训练好的字节对编码词表定义了一组以 256 个原始字节为根的二叉**合并树**：

::: {.cols .vc}
::: {.col}
@text-sequence-implementation-2

- **词法上的复合：** 在未见过或有屈折的文本上，`"hugs"` 重放合并 1（`u`+`g` $\to$ `ug`）和合并 2（`h`+`ug` $\to$ `hug`），干净地切成词干加后缀 `[b'hug', b's']`。
- **体面的字节回退：** 罕见词 `"bun"` 不共享任何学到的合并，因此仍是三个单独的字节词元 `[b'b', b'u', b'n']`，而不是塌缩成 `<unk>`。
:::

::: {.col .fig}
![](../img/mdl-rnn-merge-tree.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="实现从左到右的对合并（Implementing the Left-to-Right Pair Merge Step）"}
[从零实现]{.kicker}

字节对编码的训练和编码共用一个基本操作 `_merge(ids, pair, new_id)`：

@text-sequence-implementation-3

- **从左到右、互不重叠：** 每当 `(ids[i], ids[i + 1]) == pair`，就追加 `new_id` 并令 `i += 2`；因此在 `[a, a, a]` 上合并 `(a, a)` 得到 `[aa, a]`，而不是重叠的对。
- **`BPETokenizer` 里的状态布局：** `self.vocab` 把每个编号 `0..vocab_size-1` 映射到它的原始 `bytes` 序列（`vocab[new_id] = vocab[pair[0]] + vocab[pair[1]]`），而 `self.merges` 把 `(id_a, id_b)` 映射到 `new_id`。
:::

::: {.slide title="用按频率加权的块来训练字节对编码（Training BPE with Frequency-Weighted Chunks）"}
[从零实现]{.kicker}

要训练 `vocab_size - 256` 次合并，我们用 `collections.Counter` 把预分词后各不相同的块各计一次，并把块内每个相邻对按该块的语料频率 `w` 加权：

@text-sequence-implementation-4

::: {.d2l-note}
**为什么要把块去重？** 正则预分词一旦把语料拆成词块，`" the"` 这样的常见词会出现数千次；用块频率 `w` 给对计数加权，每一轮就只处理一次 `" the"`，而不是数千次。
:::
:::

::: {.slide title="严格按合并秩的顺序编码新文本（Encoding New Text Strictly by Merge Rank Order）"}
[编码与解码的机制]{.kicker}

@-text-sequence-encoding-and-decoding-1
:::

::: {.slide title="严格按合并秩的顺序编码新文本（续）（Encoding New Text Strictly by Merge Rank Order (cont.)）"}
[编码与解码的机制]{.kicker}

要编码任意一个字节块，`_encode_chunk` 反复把**合并秩最低**（`new_id` 最小）的相邻对合并掉，直到没有相邻对还出现在 `self.merges` 中：

@!text-sequence-encoding-and-decoding-2

- **合并表就是分词器：** 编码从不查阅语料计数，只查阅合并秩。
- **为什么秩顺序是必须的：** 训练期间，合并 $r$ 是在所有 $< r$ 的合并都*已经*用尽的序列上学到的；先施加秩最低的那一对，就是在忠实地重走训练。
:::

::: {.slide title="不加约束的字节对编码在 Wells 的中篇小说上学到什么（What Unconstrained BPE Learns on Wells' Novella）"}
[散文上的经验表现]{.kicker}

直接在 *The Time Machine* 的原始文本上训练一个 1,024 词元的字节对编码词表（$1024 - 256 = 768$ 次合并），可以看到从频繁二元组（bigram）到领域特有词的一条清晰进程：

@!text-sequence-training-on-the-time-machine-1

- **最早的合并（`256..263`）：** 常见的英语字母对，以及以尾随空格结尾的片段（`b'e '`、`b'th'`、`b't '`、`b'in'`、`b'd '`、`b'er'`）。
- **最后的合并（`1016..1023`）：** 词干，以及带尾随空格的整个词（`b'ering '`、`b'door'`、`b'after '`）。
- **注意这个缺陷：** 词元 `[b'Time Traveller ']` 把两个分开的词和一个尾随空格熔成了单独一个词表条目。
:::

::: {.slide title="压缩随词表大小按对数缩放（Logarithmic Compression Scaling with Vocabulary Size）"}
[压缩与词表容量]{.kicker}

因为字节对编码按训练顺序依次分配编号，从一次 4,096 词元的运行里只保留编号 $< |\mathcal{V}|$ 的合并，得到的就是大小恰好为 $|\mathcal{V}|$ 的分词器：

::: {.cols .vc}
::: {.col}
- **每增大一倍的对数增益：** 把每个词元的 UTF-8 字节数对 $\log |\mathcal{V}|$ 作图，从 $256 \to 4{,}096$ 几乎是一条直线：$|\mathcal{V}|$ 每增大一倍，大约增加 $0.7$–$1$ 字节/词元。
- **边际计数递减：** 第 256 次合并塌掉 `b'e '` 的数千次出现，而第 4,095 次合并只塌掉寥寥几次出现。
- **领域内（in-domain）过拟合（overfitting）的提醒：** 在训练文本上评估会抬高大的 $|\mathcal{V}|$，因为 4,096 次合并记住了这部中篇小说特有的短语。
:::

::: {.col .fig}
@!text-sequence-training-on-the-time-machine-2
:::
:::
:::

::: {.slide title="为什么不加约束的字节对编码会漏过词边界（Why Unconstrained BPE Leaks Across Word Boundaries）"}
[预分词的动机]{.kicker}

没有边界约束时，我们这个 1,024 词元词表里学到的 768 次合并中，有 78 次跨过内部空格、横跨多个词：

@!text-sequence-pre-tokenization-telling-bpe-where-words-end-1

- **为什么多词词元损害泛化（generalization）：** 花在 `'of the '`、`'in the '` 和 `'to the '` 上的槽位表示不了实词，而词 `"of"` 会依它后面是什么，被拆进几十个互不相容的词元编号。
:::

::: {.slide title="为什么不加约束的字节对编码会漏过词边界（续）（Why Unconstrained BPE Leaks Across Word Boundaries (cont.)）"}
[预分词的动机]{.kicker}

@text-sequence-pre-tokenization-telling-bpe-where-words-end-2

- **GPT-2 的 5 支正则（`GPT2_PATTERN`）：** 拆开缩约词（`'s`、`'ve`、`'ll`），把每个**前导空格**接到其后的字母串（` ?\p{L}+`）或数字串（` ?\p{N}+`）上，把标点隔离开（` ?[^\s\p{L}\p{N}]+`），并把字节对编码的合并严格限制在每个块*内部*。
:::

::: {.slide title="生产字节对编码中的正则预分词流水线（Regex Pre-Tokenization Pipeline in Production BPE）"}
[预分词后的字节对编码结果]{.kicker}

传入 `pattern=BPETokenizer.GPT2_PATTERN` 会消除每一个跨边界的复合体，并把那些词表槽位重新分给带前导空格的完整词：

::: {.cols .vc}
::: {.col}
@!text-sequence-pre-tokenization-telling-bpe-where-words-end-3

- **跨边界者为零：** `len(crossers)` 从 $78 \to 0$，换成干净的整词词元，例如 `' Traveller'`、`' Machine'` 和 `' Morlocks'`。
- **前导空格的约定：** 最早的合并变成 `b' t'`、`b' a'`、`b'he'`、`b'in'`——把前面的空格接到词的开头，解码时就不再需要凭启发式插入空格。
:::

::: {.col .fig}
![](../img/mdl-rnn-pretokenization-pipeline.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="特殊控制词元与提示注入的安全（Special Control Tokens and Prompt-Injection Safety）"}
[基础设施与安全不变量]{.kicker}

::: {.cols .vc}
::: {.col}
@text-sequence-special-tokens

- **编号隔离在字节对编码的合并之上：** 特殊词元（`<pad>`、`<bos>`、`<eos>`）位于编号 `1024..1026`，因此普通的字节合并永远不能合成一个控制编号。
- **显式的 `allow_special` 防护：** 默认（`allow_special=False`）时，`"<bos>"` 编码成 5 个字面 ASCII 字节 `[60, 98, 111, 115, 62]`，从而阻止把控制词元注入提示。
:::

::: {.col .fig}
@fig:ch08-rnn-special-token-safety
:::
:::
:::

::: {.slide title="GPT-2 生产秩表的内部（tiktoken）（Inside GPT-2's Production Rank Table (tiktoken)）"}
[生产环境中的验证]{.kicker}

生产用的字节级字节对编码分词器（GPT-2/3/4、Llama 3）不存储神经网络的权重（weight），只存储字节串到秩的字典、预分词的正则表达式，以及特殊词元映射：

@!text-sequence-what-a-production-tokenizer-stores

@!text-sequence-verifying-our-implementation-2

- **英语中普遍的统计：** GPT-2 在 40 GB 的 WebText 上训练得到的前四次合并（秩 `256..259` 的 `b' t'`、`b' a'`、`b'he'`、`b'in'`）与我们的分词器在一部 1895 年的中篇小说上学到的前四次合并**完全相同**。
- **精确一致：** 把 GPT-2 的 50,257 个秩装进 `BPETokenizer.from_tiktoken('gpt2')`，在散文、小数、变音符号、货币符号和表情符号上与 `tiktoken` 逐词元一致。
:::

::: {.slide title="领域内压缩与一般生产压缩比（In-Domain vs. General Production Compression Ratios）"}
[跨分词器与跨语言的生育率]{.kicker}

把我们 1,024 词元的中篇小说分词器，与 OpenAI 的 50k `gpt2` 和 200k `o200k_base`（GPT-4o）词表对照，可以看出领域内的压缩，以及跨语言的**生育率**（每个词的词元数）：

@!text-sequence-verifying-our-implementation-3

@!text-sequence-fertility-digits-and-glitch-tokens-1

- **领域适配（domain adaptation）：** 我们领域内的 1k 字节对编码达到 $2.72$ 字节/词元，大约是大 $50\times$ 和 $200\times$ 的词表（$4.06$ 和 $4.20$ 字节/词元）的压缩量的三分之二。
- **多语言的生育率代价：** 在以英语为中心的 `gpt2` 下，希腊语需要 **$7.33$ 词元/词**，英语则是 $1.14$（固定上下文窗口里能放下的文本少 $6.4\times$，推理代价高 $6.4\times$）；多语言的 `o200k_base` 把希腊语生育率降到 $1.89$。
:::

::: {.slide title="陷阱：位值错位与异常词元（Pitfalls: Place-Value Misalignment & Glitch Tokens）"}
[实际系统中的陷阱]{.kicker}

子词分词上的选择，直接解释了现代大语言模型（large language model）的两个著名行为怪癖：

@text-sequence-fertility-digits-and-glitch-tokens-2

@text-sequence-fertility-digits-and-glitch-tokens-3

- **算术与从左到右的数字分块：** `o200k_base` 把数字串从左到右截到至多 3 个字符，把 `"12345678"` 拆成 `['123', '456', '78']`，与从右到左的位值（`12,345,678`）错开，迫使进位跨在不一致的词元边界上。
- **异常词元（`' SolidGoldMagikarp'`）：** 当一个字符串（例如一个出现量很大的 Reddit 用户名）在*分词器*的训练抓取里频繁，却被从*语言模型*的预训练语料里滤掉时，它独占一个词元编号（`43453`），其嵌入行 $\mathbf{E}_{43453}$ 在测试时仍是随机初始化（initialization）的。
:::

::: {.slide title="概念检查：字节对编码的秩顺序、正则与生育率（Concept Check: BPE Rank Order, Regex & Fertility）"}
[检查你的理解]{.kicker}

检验你对字节对编码的编码机制，以及生产用预分词的理解：

1. **秩顺序与最左的对：** 设一个字节对编码分词器按顺序学到两次合并：`('b', 'c') -> 256`（秩 256），然后 `('a', 'b') -> 257`（秩 257）。字符串 `"abc"` 在 (a) 正确的最低秩规则下，与 (b) 朴素的最左可用对规则下，分别如何切分？哪一种与训练结束时一致？
2. **GPT-2 预分词走查：** 在字节对编码的合并运行之前，`BPETokenizer.GPT2_PATTERN` 把句子 `"I've got 1234 cats!"` 切成哪些精确的块？
3. **上下文窗口的容量：** 若一个大语言模型有 1,024 词元的上下文窗口，并使用 `gpt2` 分词器（英语生育率 $1.14$ 词元/词，希腊语生育率 $7.33$ 词元/词），一个上下文窗口大约能放下多少英文词、多少希腊语词？

::: {.d2l-note .fragment .fade-up}
**答案：**

1. **(a) 最低秩规则：** 先合并 `('b', 'c')`（秩 256 < 257），得到 `['a', 'bc']`（`[97, 256]`），与训练一致（那时每一个 `'bc'` 都已经合并完，然后才会去计数 `('a', 'b')`）。**(b) 最左规则：** 错误地先合并 `('a', 'b')`，得到 `['ab', 'c']`。
2. **六个块：** `['I', "'ve", ' got', ' 1234', ' cats', '!']`（缩约词被拆出，前导空格接到每个词和数字串上，末尾标点被隔离）。
3. **约 898 个英文词，对约 140 个希腊语词：** $1024 / 1.14 \approx 898$ 个英文词，相比 $1024 / 7.33 \approx 140$ 个希腊语词，有效上下文长度缩短 $6.4\times$。
:::
:::

::: {.slide title="小结：分词方案的比较（Summary: Tokenization Schemes Compared）"}
[本节要点]{.kicker}

| 分词方案 | 基础字母表 | 词表大小 $|\mathcal{V}|$（*Time Machine*） | 序列长度 $T$ | 词表外行为 | 主要的架构权衡 |
|---|---|---|---|---|---|
| **字符级** | 规范化后的 ASCII / Unicode 字符 | $27$（规范化后）到 $\sim 150\textrm{k}$（Unicode） | $173{,}428$ | ASCII 上没有；遇到未见的 Unicode 文字就断开 | softmax 层很小，但序列长 $5\times$，语义很弱 |
| **词级** | 按空白切开的词类型 | $4{,}579 + \texttt{<unk>}$（随语料无界增长） | $32{,}775$ | 未见的词塌进 `<unk>` | 序列短，但 softmax 层巨大，词表外与屈折造成严重稀疏 |
| **原始 UTF-8 字节** | 单字节 `0..255` | $256$（固定、通用） | $178{,}979$ | 任何语言的任何字符串都是**零词表外** | 覆盖是通用的，但序列长 $5.5\times$（非 ASCII 还要再长 $2\text{--}4\times$） |
:::

::: {.slide title="小结：分词方案的比较（续）（Summary: Tokenization Schemes Compared (cont.)）"}
[本节要点]{.kicker}

| 分词方案 | 基础字母表 | 词表大小 $|\mathcal{V}|$（*Time Machine*） | 序列长度 $T$ | 词表外行为 | 主要的架构权衡 |
|---|---|---|---|---|---|
| **不加约束的字节对编码** | UTF-8 字节 + 贪心的对合并 | 选定的超参数（hyperparameter）（例如 $1{,}024$） | $\sim 62{,}000$ | **零词表外**（未见的词干退回字节） | 跨过空格过度合并（`'of the '`），把单词的统计拆碎 |
| **预分词的字节对编码（GPT-2 / Llama 3）** | 正则块 + 字节级字节对编码 + 高编号的特殊词元 | $1{,}024 + 3$（我们的）或 $50\textrm{k}\text{--}200\textrm{k}$（生产） | $65{,}741$（$2.72$ 字节/词元） | **零词表外**，外加对提示注入安全的特殊词元 | 行业标准，在序列压缩、softmax 代价和开放词表之间取得平衡 |
:::

