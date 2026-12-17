# 子词嵌入（Subword Embedding）
:label:`sec_fasttext`

```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

在英语里，"helps"、"helped" 和 "helping" 这些词，都是同一个词 "help" 的屈折形式（inflected form）。"dog" 与 "dogs" 之间的关系，和 "cat" 与 "cats" 之间的关系相同；"boy" 与 "boyfriend" 之间的关系，和 "girl" 与 "girlfriend" 之间的关系相同。在法语、西班牙语等其他语言里，许多动词有 40 多种屈折形式；在芬兰语里，一个名词最多可以有 15 个格（case）。语言学里，形态学（morphology）研究的是构词，以及词与词之间的关系。然而，word2vec 和 GloVe 都没有考察词的内部结构。

## fastText 模型（The fastText Model）

回想 word2vec 怎样表示词。在跳元模型（skip-gram）和连续词袋（continuous bag of words, CBOW）模型里，同一个词的不同屈折形式直接由不同的向量表示，参数（parameter）并不共享。为了利用形态信息，*fastText* 模型提出了*子词嵌入*的做法，其中子词（subword）是字符 $n$ 元语法（character $n$-gram） :cite:`Bojanowski.Grave.Joulin.ea.2017`。fastText 不去学习词级（word-level）的向量表示，它可以看成子词级（subword-level）的跳元模型：每个*中心词*（center word）由其子词向量之和来表示。

下面用词 "where" 说明，fastText 怎样取得每个中心词的子词。首先，在词的开头和结尾加上特殊字符 “&lt;” 和 “&gt;”，以便把前缀（prefix）和后缀（suffix）同其他子词区分开。然后，从词里抽出字符 $n$ 元语法。例如当 $n=3$ 时，得到全部长度为 3 的子词："&lt;wh"、"whe"、"her"、"ere"、"re&gt;"，以及特殊子词 "&lt;where&gt;"。

在 fastText 里，对任意词 $w$，用 $\mathcal{G}_w$ 表示它长度在 3 到 6 之间的全部子词与特殊子词的并集。词表（vocabulary）是所有词的子词的并集。令 $\mathbf{z}_g$ 为字典（dictionary）中子词 $g$ 的向量，则在跳元模型里，词 $w$ 作为中心词的向量 $\mathbf{v}_w$ 是它的子词向量之和：

$$\mathbf{v}_w = \sum_{g\in\mathcal{G}_w} \mathbf{z}_g.$$

fastText 的其余部分与跳元模型相同。与跳元模型相比，fastText 的词表更大，模型参数也就更多。此外，计算一个词的表示时，必须把它的全部子词向量加起来，计算复杂度（computational complexity）因此更高。不过，结构相近的词共享子词参数，罕见词乃至词表外（out of vocabulary, OOV）的词，在 fastText 里都可能得到更好的向量表示。

## 字节对编码（Byte Pair Encoding）
:label:`subsec_Byte_Pair_Encoding`

在 fastText 里，抽出的每个子词都必须是指定的长度，例如 $3$ 到 $6$，因此词表大小无法预先给定。若要在固定大小的词表里容纳变长的子词，可以应用一种称为*字节对编码*（byte pair encoding, BPE）的压缩（compression）算法来抽取子词 :cite:`Sennrich.Haddow.Birch.2015`。

字节对编码对训练数据集（training dataset）做统计分析，发现一个词内部的常见符号（symbol），例如任意长度的连续字符。从长度为 1 的符号出发，字节对编码迭代地把最频繁的一对连续符号合并（merge），产生新的、更长的符号。注意，为了效率，跨越词边界的符号对不予考虑。最后，可以用这些符号作为子词来切分词。字节对编码及其变体已被用于一些流行的自然语言处理（natural language processing）预训练（pretraining）模型的输入表示，例如 GPT-2 :cite:`Radford.Wu.Child.ea.2019` 和 RoBERTa :cite:`Liu.Ott.Goyal.ea.2019`。下面说明字节对编码怎样工作。

首先，把符号词表初始化为全部英文小写字符、一个特殊的词尾符号（end-of-word symbol）`'_'`，以及一个特殊的未知符号 `'[UNK]'`。

```{.python .input #subword-embedding-byte-pair-encoding-1}
import collections
from pprint import pprint

symbols = ['a', 'b', 'c', 'd', 'e', 'f', 'g', 'h', 'i', 'j', 'k', 'l', 'm',
           'n', 'o', 'p', 'q', 'r', 's', 't', 'u', 'v', 'w', 'x', 'y', 'z',
           '_', '[UNK]']
```

既然不考虑跨越词边界的符号对，就只需要字典 `raw_token_freqs`，把词映射到它在数据集（dataset）里的频率（frequency），也就是出现次数。注意，特殊符号 `'_'` 接在每个词的末尾，这样就能从输出符号的序列（例如 "a_ tall er_ man"）方便地恢复词的序列（sequence）（例如 "a taller man"）。合并从只含单字符和特殊符号的词表开始，因此在每个词内部、每一对连续字符之间插入空格（字典 `token_freqs` 的键）。换句话说，空格是一个词内部各符号之间的分隔符（delimiter）。

```{.python .input #subword-embedding-byte-pair-encoding-2}
raw_token_freqs = {'fast_': 4, 'faster_': 3, 'tall_': 5, 'taller_': 4}
token_freqs = {}
for token, freq in raw_token_freqs.items():
    token_freqs[' '.join(list(token))] = raw_token_freqs[token]
token_freqs
```

下面定义函数 `get_max_freq_pair`，它返回一个词内部最频繁的连续符号对。这些词来自输入字典 `token_freqs` 的键。

```{.python .input #subword-embedding-byte-pair-encoding-3}
def get_max_freq_pair(token_freqs):
    pairs = collections.defaultdict(int)
    for token, freq in token_freqs.items():
        symbols = token.split()
        for i in range(len(symbols) - 1):
            # Key of `pairs` is a tuple of two consecutive symbols
            pairs[symbols[i], symbols[i + 1]] += freq
    return max(pairs, key=pairs.get)  # Key of `pairs` with the max value
```

作为一种按连续符号的频率来做的贪心（greedy）方法，字节对编码用下面的函数 `merge_symbols`，把最频繁的连续符号对合并，产生新符号。

```{.python .input #subword-embedding-byte-pair-encoding-4}
def merge_symbols(max_freq_pair, token_freqs, symbols):
    symbols.append(''.join(max_freq_pair))
    new_token_freqs = dict()
    for token, freq in token_freqs.items():
        new_token = token.replace(' '.join(max_freq_pair),
                                  ''.join(max_freq_pair))
        new_token_freqs[new_token] = token_freqs[token]
    return new_token_freqs
```

现在对字典 `token_freqs` 的键迭代地执行字节对编码算法。第一次迭代里，最频繁的连续符号对是 `'t'` 和 `'a'`，于是字节对编码把它们合并，产生新符号 `'ta'`。第二次迭代里，字节对编码继续合并 `'ta'` 和 `'l'`，得到另一个新符号 `'tal'`。

```{.python .input #subword-embedding-byte-pair-encoding-5}
num_merges = 10
for i in range(num_merges):
    max_freq_pair = get_max_freq_pair(token_freqs)
    token_freqs = merge_symbols(max_freq_pair, token_freqs, symbols)
    print(f'merge #{i + 1}:', max_freq_pair)
```

经过 10 次字节对编码迭代之后，可以看到列表 `symbols` 又多了 10 个符号，它们是由其他符号迭代合并而来的。

```{.python .input #subword-embedding-byte-pair-encoding-6}
pprint(symbols, compact=True)
```

对于字典 `raw_token_freqs` 的键所指定的同一数据集，字节对编码算法现在把其中每个词切成子词 "fast_"、"fast"、"er_"、"tall_" 和 "tall"。例如，词 "faster_" 和 "taller_" 分别被切成 "fast er_" 和 "tall er_"。

```{.python .input #subword-embedding-byte-pair-encoding-7}
print(list(token_freqs.keys()))
```

注意，字节对编码的结果取决于所用的数据集。也可以用从一个数据集学到的子词，去切分另一个数据集里的词。作为一种贪心方法，下面的函数 `segment_BPE` 试着把词拆成输入参数 `symbols` 中尽可能长的子词。

```{.python .input #subword-embedding-byte-pair-encoding-8}
def segment_BPE(tokens, symbols):
    outputs = []
    for token in tokens:
        start, end = 0, len(token)
        cur_output = []
        # Segment token with the longest possible subwords from symbols
        while start < len(token) and start < end:
            if token[start: end] in symbols:
                cur_output.append(token[start: end])
                start = end
                end = len(token)
            else:
                end -= 1
        if start < len(token):
            cur_output.append('[UNK]')
        outputs.append(' '.join(cur_output))
    return outputs
```

下面用列表 `symbols` 中的子词来切分 `tokens`。这些子词从前面那个数据集学得，`tokens` 则代表另一个数据集。

```{.python .input #subword-embedding-byte-pair-encoding-9}
tokens = ['tallest_', 'fatter_']
print(segment_BPE(tokens, symbols))
```

## 小结

fastText 模型提出了子词嵌入的做法。它基于 word2vec 里的跳元模型，把中心词表示成其子词向量之和。字节对编码对训练数据集做统计分析，发现一个词内部的常见符号。作为一种贪心方法，字节对编码迭代地合并最频繁的连续符号对。子词嵌入有可能改善罕见词和词表外词的表示质量。

## 练习

1. 举个例子，英语里大约有 $3\times 10^8$ 个可能的 $6$ 元语法。子词太多会带来什么问题？怎样处理？提示：见 fastText 论文 :cite:`Bojanowski.Grave.Joulin.ea.2017` 第 3.2 节的末尾。
1. 怎样基于连续词袋模型设计一个子词嵌入模型？
1. 初始符号词表的大小为 $n$ 时，要得到大小为 $m$ 的词表，需要多少次合并？
1. `segment_BPE` 贪心地切分一个词，在当前位置取能够匹配上的最长符号。它并不重放训练中学到的那些合并。
    1. 在训练循环的每一次迭代里记下 `max_freq_pair`，并写一个函数：把词拆成字符，再按学到的顺序施加这些记录下来的合并，从而把词切开。
    1. 用这两个函数分别切分 "tallest_"、"fatter_" 和 "fastall_"，并报告结果。
    1. 解释为什么两个函数在其中一个词上结果不同，并说明重放这些合并能够复现 `token_freqs` 里每一个词的切分。
1. 怎样把字节对编码的想法推广，用来抽取短语（phrase）？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/386)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/4587)
:end_tab:

:begin_tab:`tensorflow,jax`
[讨论](https://d2l.discourse.group/t/4587)
:end_tab:

<!-- slides -->

::: {.slide title="子词嵌入（Subword Embeddings）"}
词级嵌入有一个问题：形态上相关的词（"happy"、"happily"、"happiness"）得到的是彼此*独立*的向量。罕见词和词表外的词则什么也得不到。

两种应对：

- **fastText**（Bojanowski et al., 2017）：把每个词表示成 $n$ 元语法嵌入之和。靠共享的子词向量，可以推广到没见过的词。
- **字节对编码**：从训练数据里学习一套变长的子词单元词表。高频词成为单个词元（token）；罕见词被拆成语素（morpheme）般的片段。这是现代 Transformer 的默认做法（GPT、BERT 的 WordPiece、T5）。

这一组幻灯片用纯 Python 实现 BPE。
:::

::: {.slide title="BPE：贪心合并（BPE: greedy merging）"}
从字符级（character-level）词表出发。反复进行：统计相邻的符号对，把最常见的一对合并成一个新词元。做完 $k$ 次合并后停止（由此确定最终的词表大小）。

@subword-embedding-byte-pair-encoding-1

. . .

@subword-embedding-byte-pair-encoding-2

. . .

@subword-embedding-byte-pair-encoding-3
:::

::: {.slide title="建立合并表（Building the merge list）"}
@subword-embedding-byte-pair-encoding-4

. . .

@subword-embedding-byte-pair-encoding-5

. . .

@subword-embedding-byte-pair-encoding-6
:::

::: {.slide title="为新文本分词（Tokenizing new text）"}
学完之后，按顺序贪心地施加合并规则，把一个新词切开。词表外的词仍然可以处理：它们被拆成词表内（in-vocabulary）的子词。

@subword-embedding-byte-pair-encoding-7

. . .

@subword-embedding-byte-pair-encoding-8

. . .

@subword-embedding-byte-pair-encoding-9
:::

::: {.slide title="回顾（Recap）"}
- 子词分词（subword tokenization）介于字符级和词级之间：字符级什么文本都能表示，但序列很长；词级紧凑，但容易碰到词表外的词。
- BPE 在每一次迭代里贪心地合并最频繁的符号对。
- 现代的变体：WordPiece（BERT）用的是似然（likelihood），而不是频率；SentencePiece（T5、LLaMA）与语言无关（language-agnostic），把空白（whitespace）当作普通符号。
- 每一种现代语言模型（language model）的分词器（tokenizer），都是某种子词分词器。
:::
