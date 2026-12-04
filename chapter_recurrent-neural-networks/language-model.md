# 语言模型（Language Models）
:label:`sec_language-model`

智能手机的键盘会建议下一个词，语音识别器（speech recognizer）要判断说话人说的是 “to recognize speech” 还是 “to wreck a nice beach”。两者依赖同一种能力：给一段文本打一个数值分数，反映这段文本有多合理。这两句话听起来几乎一样，单靠声学（acoustics）无法分开；能消除歧义的，是知道前一句是地道的英语，后一句则荒诞不经。*语言模型*做的就是这个判断：给定一条由词元（token）组成的序列（sequence）$x_1, \ldots, x_T$，这些词元取自词表（vocabulary）$\mathcal{V}$，例如 :numref:`sec_text-sequence` 里构造的字节对编码（byte pair encoding, BPE）词元，它估计联合概率（joint probability）$P(x_1, \ldots, x_T)$。

乍看之下，要给每一种可能的序列都分配概率，毫无希望：即便词表只有不算大的 1,024 个词元，长度为十的序列也已经有 $1024^{10} \approx 10^{30}$ 条。所幸，概率的链式法则（chain rule）（:numref:`sec_sequence`）把这个难以处理的联合分布（joint distribution），不作任何近似，化成下一个词元的条件概率（conditional probability）之积，每一项都以前面的前缀（prefix）$x_{<t} = x_1, \ldots, x_{t-1}$ 为条件：

$$P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t}).$$
:eqlabel:`eq_lm_factorization`

因此，语言模型从根本上说就是下一个词元的预测器。同一组条件分布既让我们能为已有的序列*打分*（把它们相乘，或把它们的对数相加），也让我们能*生成*新的文本：先采样（sampling）$x_1$，再在给定 $x_1$ 的条件下采样 $x_2$，如此逐步进行。值得注意的是，相当多的任务可以直接写成文本的续写。把提示（prompt）“The novella The Time Machine was written by”补全，就回答了一个事实问题，即《时间机器》（*The Time Machine*）的作者是谁。这正是现代大语言模型（large language model）背后的范式（paradigm）（:numref:`sec_gpt`）。

我们从这些条件概率最简单的估计器（estimator）讲起，也就是在语料库（corpus）里计数，并考察它为什么会失效。为了客观地评价改进，我们引入困惑度（perplexity），比较两种经典的平滑（smoothing）方法，再定义每字节比特（bits per byte），使分词器（tokenizer）不同的模型（model）可以公平比较。最后，我们搭建小批量（minibatch）数据加载器（data loader），把分词（tokenization）之后的序列送进后面各节的神经语言模型（neural language model）。

```{.python .input}
%load_ext d2lbook.tab
tab.interact_select('mxnet', 'pytorch', 'tensorflow', 'jax')
```

```{.python .input #language-model-language-models}
%%tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #language-model-language-models}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #language-model-language-models}
%%tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #language-model-language-models}
%%tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #language-model-language-models-1}
import collections
import random
import re
```

## $n$ 元语法（$n$-gram Language Models）
:label:`subsec_markov-models-and-n-grams`

### 马尔可夫模型与计数（Markov Models and Counting）

:eqref:`eq_lm_factorization` 里的每一项都以整个前缀 $x_{<t}$ 为条件，因此随着 $t$ 增大，不同上下文（context）的个数没有上界。调用马尔可夫条件（Markov condition）（:numref:`subsec_markov-models`），把上下文截断为最近的 $n-1$ 个词元：

$$P(x_t \mid x_{<t}) \approx P(x_t \mid x_{t-n+1}, \ldots, x_{t-1}).$$

这个假设无疑很粗糙（一个句子几乎不会在两个词之后就忘掉自己的主语），但它把可能的上下文收成有限个。没有上下文的模型（$n=1$）称为*一元语法*（unigram）模型，以前一个词元为条件的（$n=2$）称为*二元语法*（bigram）模型，以前两个词元为条件的（$n=3$）称为*三元语法*（trigram）模型。在最大似然估计（maximum likelihood estimation）下，每个条件概率不过是语料计数之比。用 $N(\cdot)$ 表示一个词元元组在训练（training）语料里出现的次数，就得到

$$\hat{P}(x_t \mid x_{t-n+1}, \ldots, x_{t-1}) = \frac{N(x_{t-n+1}, \ldots, x_{t})}{N(x_{t-n+1}, \ldots, x_{t-1})},$$
:eqlabel:`eq_ngram_mle`

也就是上下文 $(x_{t-n+1}, \ldots, x_{t-1})$ 后面跟着 $x_t$ 的经验比例。一个 $n$ 元语法语言模型，不过是这些条件相对频率（relative frequency）的一张查找表（lookup table）。

让我们在《时间机器》上估计一元语法、二元语法和三元语法的表。本章后面的神经语言模型用的是 BPE 词元，这里我们把这部中篇小说切成词，这样生成的段落用眼睛就检查得了。沿用 :numref:`sec_text-sequence` 里简单的小写字母规范化（normalization），我们按空白切分，并留出文本最后的 10% 用于评价（evaluation）。词表由训练划分里出现过的全部词组成；留出（held-out）文本里任何没在训练中出现的词，都映射到未知词元 `<unk>`。

```{.python .input #language-model-markov-models-and-counting-1}
fname = d2l.download(d2l.DATA_URL + 'timemachine.txt',
                     sha1_hash='090b5e7e70c295757f55df93cb0a180b9691891a')
raw_text = open(fname).read()
text = re.sub('[^A-Za-z]+', ' ', raw_text).lower()
split = text.rindex(' ', 0, int(0.9 * len(text)))
words_train = text[:split].split()
known = set(words_train)  # A held-out word never seen in training is <unk>
words_val = [w if w in known else '<unk>' for w in text[split:].split()]
len(words_train), len(words_val)
```

下面的 `NGramLM` 类为每个观察到的 $(n-1)$ 词元上下文保存一个计数器，记下训练中跟在它后面的词元。计算 :eqref:`eq_ngram_mle` 所需要的一切都在这里（属性 `alpha` 马上会在引入平滑时用到）。它的 `sample` 方法把给定的前缀延长：反复按最近 $n-1$ 个词元所给的计数比例，抽取下一个词元。

```{.python .input #language-model-markov-models-and-counting-2}
class NGramLM:
    """An n-gram language model estimated from counts."""
    def __init__(self, tokens, n, vocab_size, alpha=0.01):
        self.n, self.vocab_size, self.alpha = n, vocab_size, alpha
        cont = collections.defaultdict(collections.Counter)
        for gram in zip(*(tokens[i:] for i in range(n))):
            cont[gram[:-1]][gram[-1]] += 1
        self.cont = dict(cont)
        self.total = {ctx: sum(c.values()) for ctx, c in self.cont.items()}

    def sample(self, prefix, num_tokens, rng):
        """Extend prefix by sampling from the unsmoothed count model."""
        out = list(prefix)
        for _ in range(num_tokens):
            ctx = tuple(out[len(out) - self.n + 1:])
            counts = self.cont[ctx]
            out.append(rng.choices(list(counts), counts.values())[0])
        return out

vocab_size = len(known) + 1  # The training words and <unk>
models = {n: NGramLM(words_train, n, vocab_size) for n in (1, 2, 3)}
```

为了看看这些表实际上抓住了什么，我们在三元语法模型上查询上下文 `"the time"`。在一部关于时间旅行的中篇小说里，它频繁出现。

```{.python .input #language-model-markov-models-and-counting-3}
trigram = models[3]
total = trigram.total[('the', 'time')]
for word, count in trigram.cont[('the', 'time')].most_common(3):
    print(f'P({word} | the time) = {count}/{total} = {count / total:.2f}')
single = sum(len(c) == 1 for c in trigram.cont.values()) / len(trigram.cont)
print(f'word pairs followed by a single word in training: {single:.0%}')
```

在训练划分里，`"the time"` 出现 87 次，后面大约有一半是 `"traveller"`，大约三分之一是 `"machine"`。可见这张表很容易抓住小说里的核心短语。然而这样的高频上下文是少见的例外：观察到的词对里，超过五分之四在训练表中只记下了唯一一个延续。

### 从 $n$ 元语法模型采样（Sampling from $n$-gram Models）

直接生成文本，就是在用 :eqref:`eq_lm_factorization`：按截至目前的前缀所给的条件分布抽取下一个词元，把它接上，再重复。看起来流畅的输出很容易把逐字记忆掩盖掉，因此我们给样本配上一个诊断函数 `longest_copy`，度量生成的词里、同时也逐字出现在训练集中的最长连续片段。

```{.python .input #language-model-sampling-from-n-gram-models-1}
def longest_copy(words, train_words):
    """Length of the longest run of words that also occurs in train_words."""
    corpus, best = ' ' + ' '.join(train_words) + ' ', 0
    for i in range(len(words)):
        while (i + best < len(words) and
               ' ' + ' '.join(words[i:i + best + 1]) + ' ' in corpus):
            best += 1
    return best
```

每个模型都从 `"the time"` 这个前缀出发，生成 25 个词。随机数生成器不设定随机种子（seed），这样每次运行都会得到新的样本。

```{.python .input #language-model-sampling-from-n-gram-models}
rng = random.Random()
for n, model in models.items():
    sample = model.sample(['the', 'time'], 25, rng)
    copied = longest_copy(sample, words_train)
    d2l.print_wrapped(f'{n}-gram (longest copied run: {copied} words): '
                      + ' '.join(sample))
```

一元语法模型按语料里的频率吐词，没有语法上的连贯；二元语法模型把局部说得通的词对串起来，却漫无目的，因为每个词只依赖紧挨着的前一个词；三元语法的样本听起来已经很像威尔斯（H. G. Wells）。

不过在一份 30,000 词的语料上，三元语法之所以像威尔斯，很大程度上是因为其中很大一部分*就是*威尔斯。最长的逐字抄录立刻把这种行为暴露出来：一元语法是两个或三个词，二元语法是寥寥几个词，三元语法则通常是连续的七到十二个词。一旦采样落到训练中只有一个后继的词对上，它就被迫走上唯一一条确定的轨道，把小说里的整个分句逐字重放出来。模型并不是在泛化（generalization），而是在把记住的片段拼接起来。（若在数十亿词上估计，$n$ 元语法表确实能抓住丰富的局部英语句法（syntax），这也是它们主导语音识别（speech recognition）和统计机器翻译（statistical machine translation）达数十年的原因。）

### 计数稀疏（Count Sparsity）

这种记忆，是更深一层统计瓶颈露在外面的症状。*可能*的 $n$ 元语法个数是 $|\mathcal{V}|^n$，随 $n$ 指数增长，而语料里真正出现的 $n$ 元语法个数只随语料长度线性增长。留出的 $n$ 元语法里有多大比例在训练中一次都没出现，直接就能量出由此而来的稀疏性（sparsity）。

```{.python .input #language-model-the-sparsity-wall}
for n in (1, 2, 3):
    seen = set(zip(*(words_train[i:] for i in range(n))))
    grams = list(zip(*(words_val[i:] for i in range(n))))
    rate = sum(gram not in seen for gram in grams) / len(grams)
    print(f'unseen held-out {n}-grams: {rate:.1%} '
          f'({len(seen)} distinct in training)')
```

大约十二个留出词里有一个从未在训练中出现，留出的词对有一半没见过，词三元组里将近十分之九的计数为零。在最大似然估计 :eqref:`eq_ngram_mle` 下，每个未见的 $n$ 元语法得到的概率都是零；而 :eqref:`eq_lm_factorization` 里只要有一个因子为零，整段合法的英语就会得到概率零。

### 词频与 Zipf 定律（Word Frequency and Zipf's Law）
:label:`subsec_natural-lang-stat`

计数表为什么这么快就变稀疏？根本原因是自然语言里词频强烈偏斜。用 :numref:`sec_text-sequence` 的 `Vocab` 类把词元按频率从高到低排列，我们来看《时间机器》里最常见的十个词。

```{.python .input #language-model-word-frequency-and-zipf-s-law-1}
words = text.split()
vocab = d2l.Vocab(words)
vocab.token_freqs[:10]
```

这十个最高频的词说明不了时间旅行：它们是冠词、代词和介词（常称为*停用词*（stop word）），几乎任何一部维多利亚时代的小说都会给出一份几乎相同的清单。引人注目的是频率跌落得有多陡：第十常见的词，频率已经不到第一名的五分之一。画在双对数坐标上，频率对位次（rank）在最靠前的几个位次之后紧贴着一条直线，这正是幂律（power law）的标志。具体地说，第 $i^\textrm{th}$ 常见的词，其频率 $n_i$ 服从 *Zipf 定律*：

$$n_i \propto \frac{1}{i^s}, \quad \textrm{equivalently} \quad \log n_i = -s \log i + c,$$
:eqlabel:`eq_zipf_law`

其中 $s$ 是指数，$c$ 是常数。下面的辅助函数 `zipf_fit` 在双对数空间里、对位次 10 到 1,000 拟合一条直线，从而估计 $s$ 和 $c$。

```{.python .input #language-model-word-frequency-and-zipf-s-law-4}
def zipf_fit(freqs, lo=10, hi=1000):
    """Fit log n_i = -s log i + c over ranks lo..hi; return (s, c)."""
    ranks = np.arange(lo, hi + 1)
    slope, c = np.polyfit(np.log(ranks), np.log(freqs[lo - 1:hi]), 1)
    return -slope, c
```

把 `zipf_fit` 用到 `vocab.token_freqs` 给出的词频 `freqs` 上，我们打印拟合得到的指数 $s$，并把这条幂律直线叠在经验计数上。

```{.python .input #language-model-word-frequency-and-zipf-s-law-2}
freqs = [freq for token, freq in vocab.token_freqs]
s, c = zipf_fit(freqs)
print(f'Zipf exponent s = {s:.2f}')
ranks = np.arange(1, len(freqs) + 1)
d2l.plot(ranks, [freqs, np.exp(c) * ranks ** -s], xlabel='rank $i$',
         ylabel='frequency $n_i$', xscale='log', yscale='log',
         legend=['words', 'Zipf fit'])
```

拟合得到的指数接近 1，与 Zipf 对各自然语言的经典观察相符。幂律分布是重尾（heavy-tailed）的：虽然每一个稀有词都很少出现，不同的稀有词却多到合在一起占了任何一段文本的相当大一份。为了看二元语法和三元语法是不是也这样，我们计算它们的频率曲线，拟合它们的 Zipf 指数，度量不同的 $n$ 元语法里只出现一次的比例，并把三条曲线画在一起。

```{.python .input #language-model-word-frequency-and-zipf-s-law-3}
counts = [sorted(collections.Counter(zip(*(words[i:] for i in range(n))))
                 .values(), reverse=True) for n in (1, 2, 3)]
for n, f in zip((1, 2, 3), counts):
    print(f'{n}-grams: s = {zipf_fit(f)[0]:.2f}, '
          f'{np.mean(np.array(f) == 1):.0%} of distinct {n}-grams occur once')
d2l.plot([np.arange(1, len(f) + 1) for f in counts], counts,
         xlabel='rank $i$', ylabel='frequency $n_i$', xscale='log',
         yscale='log', legend=['unigram', 'bigram', 'trigram'])
```

词对和词三元组也服从幂律，尽管指数更小（大约 0.7 和 0.5）。对基于计数的模型来说，要紧的是随着 $n$ 增大，尾部急剧变重：不同的词里有一半只出现一次，而不同的三元语法里超过十分之九是单例（singleton），它们的概率估计只靠单独一次观察。正是这条重尾，在留出文本上造成了未见三元语法的洪流：任何把每个上下文单独拿来估计的模型，上下文一变长，需要的数据就呈指数增加。

## 困惑度与平滑（Perplexity and Smoothing）
:label:`subsec_perplexity`

### 困惑度（Perplexity）

检查计数表，能看到严重的稀疏，而采样生成把它掩盖了。动手修补这些表之前，需要一个有原则的定量指标，才能判断一次改动是不是真的改善了泛化。评价留出文本的联合概率是个显然的起点，但原始的序列概率随文档长度指数缩小：不论模型好坏，任何一个模型分给托尔斯泰（Tolstoy）的《战争与和平》（*War and Peace*）的概率，都远远小于分给圣埃克苏佩里（Saint-Exupéry）的《小王子》（*The Little Prince*）的概率。我们需要的是按词元取平均。

信息论给的正是这个量。在 :numref:`subsec_info_theory_basics` 里我们看到，概率分类器的交叉熵损失（cross-entropy loss）等于真实标签（label）的*惊异度*（surprisal），也就是分给该标签的概率的负对数。语言模型在每个位置上都是下一个词元的分类器（classifier），因此我们用它在序列全部 $T$ 个词元上的平均惊异度来评价：

$$\frac{1}{T} \sum_{t=1}^T -\log P(x_t \mid x_{<t}),$$
:eqlabel:`eq_avg_ce_for_lm`

其中 $P$ 是模型的预测分布，$x_t$ 是第 $t$ 步真正出现的词元。这个平均按长度归一，不同长度的文档就可以比较。在自然语言处理（natural language processing, NLP）里，习惯上报告 :eqref:`eq_avg_ce_for_lm` 的指数，称为*困惑度* :cite:`Jelinek.Mercer.Bahl.ea.1977`：

$$\textrm{PPL} = \exp\left(-\frac{1}{T} \sum_{t=1}^T \log P(x_t \mid x_{<t})\right).$$

等价地，困惑度是分给每个观测词元的概率取倒数之后的几何平均（geometric mean）。若一个模型把每个目标词元的概率都定成 $1/4$，困惑度就是 4，相当于在四个等可能的候选里做一次均匀选择时的不确定程度。因此困惑度自然地读成模型在每个词元上的*有效分支因子*（effective branching factor）。三个极限情形给这把尺子定了锚：

* 总能以概率 1 预测出真实词元的模型，达到可能的最小困惑度 1。
* 哪怕只给一个观测到的词元分配概率 0，困惑度就是无穷。
* 在整个词表上预测均匀分布（uniform distribution）的基线（baseline）模型，困惑度是 $|\mathcal{V}|$。这是一个上界，任何有用的模型都必须优于它。

未经平滑的最大似然 $n$ 元语法立刻掉进第二种情形：它们给每个未见的 $n$ 元语法分配零概率，留出文本里单独一个没见过的三元语法就会把困惑度送到无穷。要有意义地评价和比较计数模型，必须先*平滑*这些计数，把零消去。

### 拉普拉斯平滑（Laplace Smoothing）

经典的补救办法是*拉普拉斯平滑*，也称加 $\alpha$ 平滑（add-$\alpha$ smoothing）。它给每个计数加上正常数 $\alpha > 0$，给分母加上 $\alpha |\mathcal{V}|$，使得到的分布仍然归一：

$$\hat{P}(x_t \mid x_{t-n+1}, \ldots, x_{t-1}) = \frac{N(x_{t-n+1}, \ldots, x_{t}) + \alpha}{N(x_{t-n+1}, \ldots, x_{t-1}) + \alpha |\mathcal{V}|}.$$
:eqlabel:`eq_laplace_smoothing`

每个未见的 $n$ 元语法现在都得到一个小的正概率；完全没见过的上下文则退化为均匀分布 $1/|\mathcal{V}|$。这个想法比语言建模早了两个世纪：拉普拉斯以 $\alpha = 1$ 引入它，用来估计太阳明天还会升起的概率，条件是它到今天为止每天都升起了。

先给 `NGramLM` 加上一个做了拉普拉斯平滑的 `prob` 方法，用模型里存好的平滑常数 `alpha` 实现 :eqref:`eq_laplace_smoothing`。

```{.python .input #language-model-laplace-smoothing-1}
@d2l.add_to_class(NGramLM)
def prob(self, context, token):
    """Laplace-smoothed P(token | last n-1 tokens of context)."""
    ctx = tuple(context[len(context) - self.n + 1:])
    num = self.cont.get(ctx, {}).get(token, 0) + self.alpha
    return num / (self.total.get(ctx, 0) + self.alpha * self.vocab_size)
```

有了 `prob`，`eval_nll` 把一条词元序列上的负对数似然（negative log-likelihood）全部加起来，这样就能对每一阶 $n$ 元语法计算 `words_val` 上的留出困惑度。

```{.python .input #language-model-perplexity}
def eval_nll(model, tokens):
    """Total negative log-likelihood of tokens, in nats."""
    return -sum(math.log(model.prob(tokens[max(0, t - model.n + 1):t],
                                    tokens[t]))
                for t in range(len(tokens)))

for n, model in models.items():
    ppl = math.exp(eval_nll(model, words_val) / len(words_val))
    print(f'{n}-gram held-out perplexity, Laplace smoothing: {ppl:7.1f}')
```

在拉普拉斯平滑下，生成样本看起来最可信的三元语法模型，留出困惑度其实*最差*，而且差距很大；二元语法只是勉强胜过一元语法。计数的稀疏解释了这两个结果：留出的三元语法有 87% 没见过，于是绝大多数三元语法预测都塌缩成近乎均匀的平滑猜测。调节 $\alpha$ 也救不了它：即便取习题 :exref:`ex_language-model-smoothing-constant` 里的最优 $\alpha$，三元语法的困惑度仍高于 2,400。流畅的样本，原来会把泛化带偏。

这些数字露出拉普拉斯平滑的两个核心缺陷。第一，它把概率质量（probability mass）平均分给所有未见的后继，完全不管每个词总体上有多合理。第二，它不会回退（backoff）到更短的上下文：一个未见的三元语法得到同样平坦的估计，不论最后两个词是一个常见的二元语法，还是一对说不通的搭配。

### Kneser--Ney 平滑（Kneser--Ney Smoothing）
:label:`subsec_kneser-ney`

Kneser--Ney 平滑 :cite:`Kneser.Ney.1995` 采用 :citet:`Chen.Goodman.1999` 的插值（interpolation）形式，把这两个缺陷都补上了，并且作为最强的基于计数的语言模型统治了二十年。用 $u$ 表示长为 $n-1$ 个词元的上下文，用 $w$ 表示下一个词元，用 $u'$ 表示丢掉 $u$ 里最旧的那个词元之后得到的更短上下文。这个方法把三个环环相扣的想法合在一起。

第一个是*绝对折扣*（absolute discounting）。经验计数会系统性地高估稀有事件的真实频率：一个在训练里只观察到一次的 $n$ 元语法，由于庞大的稀有 $n$ 元语法池中存在选择偏差（selection bias），在同样大小的一份新样本里平均出现不到一次。从每个非零计数里减去固定折扣 $0 < D < 1$，就能校正这种向上的偏差；计数越小，失真越大，校正也越强。这样做还在上下文 $u$ 里释放出总量为 $D\,S(u)/N(u)$ 的概率质量，其中 $S(u)$ 是训练中紧接在 $u$ 之后出现过的不同词元类型的个数。

第二个想法是*插值*：不把折扣出来的质量均匀铺开，而是分给低一阶的估计 $P_\textrm{KN}(w \mid u')$。这个估计用完全相同的方式递归定义，一直降到均匀的下限 $1/|\mathcal{V}|$：

$$P_\textrm{KN}(w \mid u) = \frac{\max(N(u, w) - D, 0)}{N(u)} + \frac{D\,S(u)}{N(u)}\, P_\textrm{KN}(w \mid u').$$
:eqlabel:`eq_kneser_ney`

在这层递归下，经常见到的上下文主要依靠自己的经验计数；后继种类很多的上下文，则把更多权重移向更短的上下文。这符合一种直觉：过去的延续已经很多的上下文，也更可能接纳新的延续。如果上下文 $u$ 在训练里根本没出现过，全部概率质量就直接往下传：$P_\textrm{KN}(w \mid u) = P_\textrm{KN}(w \mid u')$。

第三个想法改的是低阶*在数什么*。低阶分布主要用来给那些没在更长上下文里出现过的词打分，因此它该度量的是一个词有多容易进入*新*的上下文，而不是它在语料里的原始频率。在我们的训练文本里，`"traveller"` 出现 49 次，却只跟在两个不同的词后面（`"time"` 48 次，`"real"` 1 次）；`"said"` 则出现 76 次，前面有 48 个不同的前驱。若只看原始的一元频率，在陌生的上下文里会把 `"traveller"` 预测得几乎和 `"said"` 一样踊跃；数一数不同的前驱就会发现，`"traveller"` 很少在没有 `"time"` 的时候出现。（自然语言处理里的经典例子是 `"Francisco"`：它在新闻文本里很常见，前面却几乎总是 `"San"`。）因此 Kneser--Ney 平滑把最高阶以下每一阶的 $N(u, w)$ 换成*延续计数*（continuation count），也就是训练中出现在 $(u, w)$ 之前的不同词元个数；$N(u)$ 和 $S(u)$ 也用这些延续计数按同样的办法算出来。

更好的是，折扣参数（parameter）$D$ 有一个干净的闭式（closed form）估计，由 :citet:`Ney.Essen.Kneser.1994` 导出。每一阶取 $D = c_1 / (c_1 + 2 c_2)$，其中 $c_1$ 和 $c_2$ 分别是该阶恰好出现一次和恰好出现两次的不同 $n$ 元语法的个数（最高阶以下用的是延续计数）。

下面的函数 `kneser_ney` 完整实现了 :eqref:`eq_kneser_ney`：它清点最高阶的 $n$ 元语法，再从高一阶的那些不同元组，为每一个更低的阶导出延续计数，算出 $N(u)$、$S(u)$ 和 $D$，然后沿一条词元序列做这个递归，返回每个词元在其可用前缀条件下的对数概率，单位是奈特（nat）。

```{.python .input #language-model-kneser-ney-smoothing}
def kneser_ney(train, tokens, vocab_size, n=3):  #@save
    """Interpolated Kneser-Ney log-probabilities (nats) of each of tokens."""
    counts = {n: collections.Counter(zip(*(train[i:] for i in range(n))))}
    for k in range(n - 1, 0, -1):  # Lower orders: continuation counts
        counts[k] = collections.Counter(g[1:] for g in counts[k + 1])
    stats = {}
    for k, c in counts.items():
        c1, c2 = (sum(x == r for x in c.values()) for r in (1, 2))
        N, S = collections.Counter(), collections.Counter()
        for g, x in c.items():
            N[g[:-1]] += x
            S[g[:-1]] += 1
        stats[k] = c, N, S, c1 / max(c1 + 2 * c2, 1)
    logp = []
    for i in range(len(tokens)):
        p = 1 / vocab_size  # Below the unigram: uniform
        for k in range(1, min(n, i + 1) + 1):
            c, N, S, D = stats[k]
            g = tuple(tokens[i - k + 1:i + 1])
            if N[g[:-1]]:  # An unseen context passes p down unchanged
                p = (max(c[g] - D, 0) + D * S[g[:-1]] * p) / N[g[:-1]]
        logp.append(math.log(p))
    return logp
```

给整个验证（validation）划分打分之前，先看 Kneser--Ney 平滑在熟悉的上下文 `"the time"` 上怎么做。下面打印三元语法的折扣 $D$，并比较 Kneser--Ney 平滑和拉普拉斯平滑分给三个候选延续的概率：`"traveller"` 在 `"the time"` 的 87 次训练出现里跟上了 47 次；`"was"` 和 `"filby"` 在训练里则从未跟在它后面。

```{.python .input #language-model-kneser-ney-smoothing-1}
c3 = collections.Counter(zip(words_train, words_train[1:], words_train[2:]))
c1, c2 = (sum(x == r for x in c3.values()) for r in (1, 2))
print(f'trigram discount D = {c1 / (c1 + 2 * c2):.2f}')
for w in ('traveller', 'was', 'filby'):
    lp = kneser_ney(words_train, ['the', 'time', w], vocab_size)[-1]
    print(f'P({w} | the time): Kneser-Ney {math.exp(lp):.2g}, '
          f'Laplace {models[3].prob(["the", "time"], w):.2g}')
```

三元语法的折扣大约是 $0.9$，几乎从每一个观察到的三元语法里减掉整整一次计数。这鲜明地说明，只出现一次的观察有多么嘈杂。对计数为 47 的常见三元语法，减去 $0.9$ 几乎不动分毫，`"traveller"` 仍接近它的经验频率 $47/87$；拉普拉斯平滑却把这份概率质量的将近三分之一挥霍到整个词表上。未见延续上的对比更尖锐：拉普拉斯平滑把 `"was"` 和 `"filby"` 一视同仁，Kneser--Ney 平滑则看出 `"was"` 跟在多种多样的上下文后面，而 `"filby"` 只出现在很少的上下文里，两者的概率相差超过一个数量级。下面度量这件事在留出文本上赚了多少。

```{.python .input #language-model-kneser-ney-smoothing-2}
for n in (1, 2, 3):
    kn = kneser_ney(words_train, words_val, vocab_size, n)
    print(f'{n}-gram held-out perplexity, Kneser-Ney: '
          f'{math.exp(-sum(kn) / len(kn)):7.1f}')
```

Kneser--Ney 平滑把排名完全倒了过来。哪怕它的一元语法也胜过拉普拉斯平滑，它的二元语法把困惑度大约砍掉一半，它的三元语法则优于其余所有计数模型：未见的三元语法会平滑地回退到校准（calibration）良好的二元语法和一元语法延续估计，而不是塌成一个均匀的猜测。不过要注意，三元语法相对二元语法只是略有改进。大多数留出的三元语法仍然没见过，因此三元语法模型在多数位置上退回二元语法。在*未见*的文本上取得低困惑度，是语言模型的决定性检验；后面的神经模型，也以困惑度为主要基准（benchmark）。

尽管如此，Kneser--Ney 平滑和每一种基于计数的方法都有同一个根本限制。平滑可以把概率质量从零上挪走，却推不出哪些未见的组合在语义上说得通。计数表把每个词元当成彼此无关的原子符号，因此无从知道 `"cat"` 与 `"feline"` 承担着同样的句法和语义角色，也不知道 `"I want to eat, grandma"`（我想吃饭，奶奶）无伤大雅，而 `"I want to eat grandma"`（我想吃掉奶奶）则令人警觉。要在相关的词与上下文之间共享统计强度（statistical strength），就得有学出来的连续表示（continuous representation）。这正是 :numref:`sec_rnn` 要转向神经网络（neural network）的原因。

### 每字节比特（Bits per Byte）
:label:`subsec_bits-per-byte`

困惑度有一个要紧的限制：它绑在分词的选择上。字符模型每一步在 27 个符号里挑，词模型却在数千个词里挑，两边的原始困惑度根本不在同一把尺子上，不能直接比较。可是分词只是内部的设计选择（:numref:`sec_text-sequence`），公平的评价指标必须不随它改变。补救其实简单：把分母换掉。总惊异度不再除以词元个数，而除以被评文本的*字节*（byte）数，这个量只由文本本身决定。若用比特（bit，以 2 为底的对数）来度量惊异度，得到的就是*每字节比特*（bpb）：

$$\textrm{bpb} = \frac{1}{B} \sum_{t=1}^T -\log_2 P(x_t \mid x_{<t}),$$
:eqlabel:`eq_bpb`

其中 $B$ 是被评文本的 UTF-8 字节长度。每字节比特立刻可以当成一种无损压缩率（lossless compression rate）来用：配上算术编码器（arithmetic coder），达到 $\textrm{bpb}$ 每字节比特的模型，会把文本压到原来字节大小的 $\textrm{bpb}/8$。

要把困惑度和每字节比特直接放在一起比，我们在同一份规范化过的训练文本上拟合三元语法模型，先用拉普拉斯平滑，再用 Kneser--Ney 平滑，分词则取三种：字符、词，以及 1,024 个词元的 BPE 词表（用 :numref:`sec_text-sequence` 的分词器，在规范化后的训练划分上训练而成）。比较要做得诚实，还有一处微妙的地方：词模型一旦预测出 `<unk>`，并没有说明出现的到底是*哪一个*词表外（out-of-vocabulary, OOV）词。要把留出文本无损地编码出来，词模型仍得把每个未知词逐字母拼完，因此每个字母加上 $\log_2 27$ 比特，再加末尾那个空格。这是从 27 个规范化符号里均匀编码每一个字符的代价。

```{.python .input #language-model-bits-per-byte}
bpe = d2l.BPETokenizer(vocab_size=1024, pattern=d2l.BPETokenizer.GPT2_PATTERN)
bpe.train(text[:split])
streams = {'character': (list(text[:split]), list(text[split:]),
                         len(set(text))),
           'BPE (1,024)': (bpe.encode(text[:split]), bpe.encode(text[split:]),
                           bpe.vocab_size),
           'word': (words_train, words_val, vocab_size)}
n_bytes = len(text[split:].encode('utf-8'))
spell = sum((len(w) + 1) * math.log(27)  # Nats to spell out the <unk> words
            for w in text[split:].split() if w not in known)
print(f'{"tokenization":>12} {"|V|":>5} {"tokens":>7} {"ppl":>7} '
      f'{"bpb":>5} {"KN bpb":>6}')
for name, (train, val, m) in streams.items():
    nll = eval_nll(NGramLM(train, 3, m), val)
    nll_kn = -sum(kneser_ney(train, val, m))
    extra = spell if name == 'word' else 0
    print(f'{name:>12} {m:>5} {len(val):>7} {math.exp(nll / len(val)):>7.1f} '
          f'{(nll + extra) / math.log(2) / n_bytes:>5.2f} '
          f'{(nll_kn + extra) / math.log(2) / n_bytes:>6.2f}')
```

拿原始困惑度来量，三个拉普拉斯平滑模型看起来相差超过两个数量级；拿每字节比特来量，它们彼此相距不到三分之一个比特，困惑度上看似遥遥领先的字符模型也不再胜出。马尔可夫阶 $n$ 固定时，更粗的词元覆盖更长的一段文本：两个词的上下文大约能回溯到十个字符，两个字符则几乎盖不住一个音节。若不是受了词表外词的惩罚，词模型本会领先；拼写的代价大约每字节加上 $0.6$ 比特，使它在拉普拉斯平滑下落到最后。字节级 BPE 完全没有词表外惩罚，压缩得最强，这也是现代语言模型改用子词分词（subword tokenization）的又一个理由。

最后一列里，Kneser--Ney 平滑从 BPE 三元语法和词三元语法上各削掉每字节超过半个比特，字符三元语法则几乎不动。符号只有 27 个，未见的字符三元语法极少，平滑几乎无事可做。大约每字节 $1.9$ 比特的 Kneser--Ney BPE 三元语法，是我们最强的基于计数的基线。

因此，比较建立在不同词表上的现代语言模型时，例如一个 50,000 词元的模型对一个 200,000 词元的模型，每字节比特是标准指标。三个基准可以帮助给这把尺子标定刻度：香农（Shannon）的经典人类预测实验把印刷英语的熵（entropy）估计为大约每字符 1 比特 :cite:`Shannon.1951`；现代的神经语言模型把各式各样的网页文本压到远低于每字节 1 比特；本节这些基于计数的模型，大约落在每字节 $1.9$ 到 $2.8$ 比特之间。

## 序列划分（Partitioning Sequences）
:label:`subsec_partitioning-seqs`

后面各节的神经语言模型，接收的是固定长度的 BPE 词元子序列，由 :numref:`sec_text-sequence` 的分词器做成小批量。现在就把这条数据流水线（pipeline）装起来。

把分词之后的语料想成一条连续不断的词元 id 流 $x_1, x_2, x_3, \ldots$。从下标 $t$ 开始、长度为 $T$ 的输入窗口含有 $x_t, \ldots, x_{t+T-1}$，与它配对的目标是同一窗口向右移一个词元，即 $x_{t+1}, \ldots, x_{t+T}$。模型沿着输入窗口一步步往前走，在每个位置上预测下一个词元，因此每个窗口给出 $T$ 个有监督（supervised）的下一个词元目标。除了最后的 $T$ 个词元，语料里每一个起始偏移（offset）都定义一个合法的窗口，相邻窗口除了一个词元之外全部重叠（:numref:`fig_lang_model_data`）。训练时我们随机抽取这些窗口，组成小批量，以此提供随机梯度下降（stochastic gradient descent, SGD）所需要的打乱。

![《时间机器》开头的 BPE 词元上，长度为 $T = 5$ 的前两个输入窗口（␣ 表示前导空格）。每个目标都是对应输入向前移一个词元，相邻窗口除一个词元外全部重叠；一个小批量收集的是随机抽到的窗口。](../img/mdl-rnn-partitioning.svg)
:label:`fig_lang_model_data`

下面的 `TimeMachine` 构造函数把这条流水线接起来：下载这部中篇小说，训练 :numref:`sec_text-sequence` 里的 BPE 分词器，把文本编码成整数 id，再把长度为 `num_steps` 的全部重叠窗口堆成对齐的输入数组（`X`）和目标数组（`Y`）。训练好的分词器同时放在 `data.tokenizer` 和 `data.vocab` 上，于是我们既能把 id 解码回文本，也能在不同的分词方式下用同一种写法查询 `len(data.vocab)`。

```{.python .input #language-model-partitioning-sequences-1}
%%tab mxnet
@d2l.add_to_class(d2l.TimeMachine)  #@save
def __init__(self, batch_size, num_steps, num_train=50000, num_val=5000,
             tokenization='bpe', vocab_size=1024):
    super(d2l.TimeMachine, self).__init__()
    self.save_hyperparameters()
    raw_text = self._download()
    if tokenization == 'bpe':
        self.tokenizer = d2l.BPETokenizer(
            vocab_size, pattern=d2l.BPETokenizer.GPT2_PATTERN)
        self.tokenizer.train(raw_text)
        corpus, self.vocab = self.tokenizer.encode(raw_text), self.tokenizer
    else:  # tokenization='char': characters, via TimeMachine.build
        corpus, self.vocab = self.build(raw_text)
    windows = [corpus[i:i+num_steps+1] for i in range(len(corpus)-num_steps)]
    # Drop the windows that straddle the split, so that no validation token
    # is a training target
    windows = windows[:num_train] + windows[num_train+num_steps:]
    array = d2l.tensor(windows, dtype=d2l.int32)  # Integer ids, not float32
    self.X, self.Y = array[:,:-1], array[:,1:]
```

```{.python .input #language-model-partitioning-sequences-1}
%%tab pytorch, tensorflow, jax
@d2l.add_to_class(d2l.TimeMachine)  #@save
def __init__(self, batch_size, num_steps, num_train=50000, num_val=5000,
             tokenization='bpe', vocab_size=1024):
    super(d2l.TimeMachine, self).__init__()
    self.save_hyperparameters()
    raw_text = self._download()
    if tokenization == 'bpe':
        self.tokenizer = d2l.BPETokenizer(
            vocab_size, pattern=d2l.BPETokenizer.GPT2_PATTERN)
        self.tokenizer.train(raw_text)
        corpus, self.vocab = self.tokenizer.encode(raw_text), self.tokenizer
    else:  # tokenization='char': characters, via TimeMachine.build
        corpus, self.vocab = self.build(raw_text)
    windows = [corpus[i:i+num_steps+1] for i in range(len(corpus)-num_steps)]
    # Drop the windows that straddle the split, so that no validation token
    # is a training target
    windows = windows[:num_train] + windows[num_train+num_steps:]
    array = d2l.tensor(windows)
    self.X, self.Y = array[:,:-1], array[:,1:]
```

:begin_tab:`mxnet`
MXNet 的数组除非另外指定，存的都是 float32 数，因此 MXNet 的构造函数会显式要求整数形式的词元 id。
:end_tab:

前 `num_train` 个窗口留给训练，紧接着的 `num_val` 个窗口留给验证。相邻窗口重叠得很厉害，训练划分刚结束之后的那些窗口，会含有已经当作训练目标出现过的词元；把 `num_steps` 个边界窗口当成缓冲区（buffer）丢掉，训练和验证之间就不会有数据泄漏（data leakage）。验证的时候，小批量按顺序走，不再打乱。

```{.python .input #language-model-partitioning-sequences-2}
@d2l.add_to_class(d2l.TimeMachine)  #@save
def get_dataloader(self, train):
    idx = slice(0, self.num_train) if train else slice(
        self.num_train, self.num_train + self.num_val)
    return self.get_tensorloader([self.X, self.Y], train, idx)
```

每个小批量是两个整数张量（tensor），形状都是（`batch_size`，`num_steps`）。把其中一行解码出来，可以确认 `X` 里是威尔斯的散文，而 `Y` 恰好向前移了一个词元。

```{.python .input #language-model-partitioning-sequences-3}
data = d2l.TimeMachine(batch_size=2, num_steps=10)
for X, Y in data.train_dataloader():
    print('X:', X, '\nY:', Y)
    break
print('X[0]:', repr(data.tokenizer.decode([int(i) for i in X[0]])))
print('Y[0]:', repr(data.tokenizer.decode([int(i) for i in Y[0]])))
```

一个 BPE 词元窗口所提供的上下文，远多于任何一张计数表用得上的。按词建立的计数表，在历史只有两个词的时候就已经把数据耗尽了。下一节里，查找表换成神经网络，把任意长的前缀压进一个学到的隐藏状态（hidden state）。

## 小结

语言模型给词元序列分配概率，概率的链式法则把这件事收成对下一个词元的预测，于是同一个模型既能打分，也能生成文本。在马尔可夫假设之下，$n$ 元语法模型直接用语料计数来估计下一个词元的概率。它们做起来简单，也能采样出局部流畅的文本，可是上下文空间指数增长，再加上 Zipf 式的重尾，观察到的 $n$ 元语法大多成了单例，模型于是去死记，而不是去泛化。困惑度是每个词元上平均交叉熵的指数，度量的是模型的有效分支因子，也说明了拉普拉斯平滑的三元语法为什么在留出文本上那么差。插值形式的 Kneser--Ney 平滑先对观察到的计数打折扣，再把释放出来的质量分给低阶的延续计数，因此成为最强的基于计数的模型；它仍然不能跨过语义相关的词元去做泛化。困惑度依赖于词表切得有多细，也就是粒度（granularity），每字节比特则给出一个不随分词改变的压缩率，模型之间可以公平比较。最后，为了喂给后面各节的神经语言模型，我们把 BPE 分词的语料切成重叠的、固定长度的输入–目标窗口，并留出一道干净的空隙，免得泄漏进验证划分。

## 练习

1. **稠密（dense）存储对稀疏（sparse）存储。** 考虑一个 5 元语法模型，词表里有 $|\mathcal{V}| = 50{,}000$ 个词级词元。
    1. 条件概率 :eqref:`eq_ngram_mle` 的一张稠密表含有多少个条目？
    1. 反过来，假定只存储一万亿词元的语料里实际观察到的那些 5 元语法，每条占 16 字节。最多需要多少内存？全部可能的 5 元语法里，覆盖了多大比例？
    1. :numref:`subsec_markov-models-and-n-grams` 的词级词表有 $|\mathcal{V}| = 4{,}316$ 个条目，那里的代码会打印训练文本中不同词三元语法的个数。全部可能的三元语法里，有多大比例出现在训练中？留出的三元语法里，又有多大比例出现过？因此，(b) 里算出的覆盖率，能不能很好地估计：到新文本上去查的时候，有多经常能在表里找到对应的 5 元语法？

1. [code] **平滑常数。** 对一元、二元和三元的词模型，把 :eqref:`eq_laplace_smoothing` 中的 $\alpha$ 在 19 个取值 $\alpha = 10^{k/4}$（$k = -16, -15, \ldots, 2$）上扫一遍，并把留出困惑度对 $\alpha$ 画在对数坐标轴上。
    1. 最优的 $\alpha$ 怎样随 $n$ 变化？为什么？
    1. 三个模型各自取自己最优的 $\alpha$，按留出困惑度排出名次。这个名次，和 :numref:`subsec_perplexity` 里用 `NGramLM` 的默认值 $\alpha = 0.01$ 打印出来的名次，有什么不同？
   :exlabel:`ex_language-model-smoothing-constant`

1. **偏斜分布下的困惑度。** 一份训练语料只用十个符号：其中一个符号占 91% 的时间，其余九个各占 1%。
    1. 计算由这份语料估计出的一元语法模型，在从同一分布中抽出的一段很长的测试文本上的困惑度。它和大小为十的词表相比如何？
    1. :numref:`subsec_perplexity` 的词级一元语法模型，要在数千种词里做选择。把它的留出困惑度读成“等可能的选择一共有多少个”，再用 Zipf 定律 :eqref:`eq_zipf_law` 解释，为什么这个数远低于 $|\mathcal{V}|$。

    *改编自 Daniel Jurafsky and James H. Martin,
    [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/),
    第 3 版草稿，习题 3.12。*

1. **重叠的窗口。** 语料里每一个可能的起点，`d2l.TimeMachine` 都做成一行，含有 `num_steps + 1` 个连续词元。一行里前 `num_steps` 个词元是 `X` 的一行，后 `num_steps` 个词元是对应的 `Y` 的一行。前 `num_train` 行用于训练，接着的 `num_steps` 行丢掉，再往后的 `num_val` 行用于验证（:numref:`subsec_partitioning-seqs`）。取 `num_steps=32`、`num_train=10000`、`num_val=5000`。
    1. 把输入词元和目标词元合在一起数：训练行碰到语料的哪些位置，验证行碰到哪些位置？如果一行都不丢，有多少个位置会被两边都碰到？为什么那会把验证分数抬高？
    1. 落在训练区间内部的一个词元，每一轮（epoch）里有多少次充当目标？
    1. 把大约 66,000 个词元的整份语料，划分成互不重叠的、每个 32 个词元的窗口，能得到多少个窗口？拿这种划分去和 10,000 行重叠的训练数据比：比窗口的个数，也比覆盖到的、彼此不同的语料位置的个数。

1. [code] **不同长度上的归一。** ● `NGramLM` 没有序列结束词元（end-of-sequence token）。在只有三个符号的词表上取一个短字符串，训练一个 $\alpha = 1$、`vocab_size=3` 的二元语法 `NGramLM`。用 `prob` 和链式法则 :eqref:`eq_lm_factorization`，把所有长度为 2 的序列的概率加起来，再单独把所有长度为 3 的序列的概率加起来。
    1. 两个和各等于多少？若把这个模型看成长度并不事先固定的那些序列上的一个分布，这两个和说明了什么？
    1. 给词表加上一个序列结束词元，使 `vocab_size=4`，并把它接在训练字符串的末尾。序列一旦发出这个词元，就算完整。证明：所有完整序列的概率之和现在恰好是 1。模型的哪一条性质，把概率质量从那些永远不结束的序列上排除掉了？

    *改编自 Daniel Jurafsky and James H. Martin,
    [Speech and Language Processing](https://web.stanford.edu/~jurafsky/slp3/),
    第 3 版草稿，习题 3.5。*

1. [code] **已见与未见的三元语法。** ● 从第三个词开始，看以该位置结尾的词三元语法在训练里是否出现过，据此把留出位置分成两组。二元语法和三元语法两个词模型，各自取习题 :exref:`ex_language-model-smoothing-constant` 那次扫描里最优的 $\alpha$，计算每个模型在每一组上的平均负对数似然。在哪一组上，三元语法是更好的模型？:eqref:`eq_kneser_ney` 的 Kneser--Ney 平滑又是怎样利用这一点的？

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/117)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/118)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1049)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/18012)
:end_tab:

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §8.3]{.kicker}

语言模型、困惑度与每字节比特<br>**链式法则分解 · n 元语法最大似然 · Zipf 定律 · 困惑度 · 拉普拉斯平滑对 Kneser–Ney 平滑 · 每字节比特 · 滑动窗口**
:::
:::

::: {.slide title="统计语言建模的核心问题（The Core Problem of Statistical Language Modeling）"}
[动机与链式法则]{.kicker}

::: {.cols .vc}
::: {.col}
$$P(x_1, \ldots, x_T) = \prod_{t=1}^T P(x_t \mid x_{<t})$$

- **化解 $10^{30}$ 条序列的爆炸：** 在 1,024 个词元的词表上，长度为 10 的序列有 $1024^{10} \approx 10^{30}$ 条，链式法则却把联合密度（joint density）的估计收成每一步 $t$ 上的下一个词元分类。
- **一个分布，两种操作：** 条件概率 $P(x_t \mid x_{<t})$ 既能给候选文本**打分**（例如在自动语音识别（automatic speech recognition, ASR）里分辨声学上的同音词（homophone）），也能靠从左到右的祖先采样（ancestral sampling）**生成**新文本。
:::

::: {.col .fig}
@fig:ch08-rnn-lm-scoring-generation
:::
:::
:::

::: {.slide title="马尔可夫截断与 $n$ 元语法最大似然（Markov Truncation and n-Gram Maximum Likelihood）"}
[基于计数的语言模型]{.kicker}

完整前缀 $x_{<t}$ 会无限变长，因此 **$n$ 元语法语言模型**采用 $(n - 1)^\textrm{th}$ 阶马尔可夫近似，并用训练语料计数 $N(\cdot)$ 的经验比值来估计每个条件概率：

$$\hat{P}(x_t \mid x_{<t}) \approx \hat{P}(x_t \mid x_{t-n+1}, \ldots, x_{t-1}) = \frac{N(x_{t-n+1}, \ldots, x_t)}{N(x_{t-n+1}, \ldots, x_{t-1})}$$

@!language-model-markov-models-and-counting-3

- **阶 $n = 1, 2, 3$：** 一元语法（$n = 1$，没有上下文）、二元语法（$n = 2$，前面一个词元）、三元语法（$n = 3$，前面两个词元）。
- **局部短语抓得住，可是也会因此变得完全确定：** `"the time"` 之后（$N = 87$），词的三元语法把 $0.54$ 分给 `"traveller"`、把 $0.31$ 分给 `"machine"`；然而**训练里观察到的全部词对中，有 $84\%$ 后面只跟过唯一一个延续**。
:::

::: {.slide title="构建并采样基于计数的 $n$ 元语法模型（Building and Sampling Count-Based n-Gram Models）"}
[从零实现]{.kicker}

`NGramLM` 把每一个观察到的 $(n - 1)$ 词元上下文，映射到其后继词元的一个 `Counter`：

@-language-model-markov-models-and-counting-2
:::

::: {.slide title="高阶 $n$ 元语法里的记忆假象（The Memorization Illusion in Higher-Order n-Grams）"}
[定性采样与真正的泛化]{.kicker}

看起来流畅的样本，究竟是泛化，还是逐字照抄？`longest_copy` 度量生成词里直接从训练文本抄来的最长连续片段：

@!language-model-sampling-from-n-gram-models

::: {.d2l-note .warn}
**为什么只看样本会误导：** 一元语法吐出的是互不连贯的词语堆砌；二元语法串起局部说得通的词对；三元语法听起来已经很像威尔斯——**因为采样一旦落到那 $84\%$ 只有唯一一个训练延续的词对上，它就会逐字抄下连续 7 到 12 个词**。
:::
:::

::: {.slide title="稀疏之墙：上下文的指数增长（The Sparsity Wall: Exponential Context Growth）"}
[计数表的统计瓶颈]{.kicker}

高阶 $n$ 元语法为什么在训练文本上塌成记忆，到了留出文本上又失败？*可能*的 $n$ 元语法个数按 $|\mathcal{V}|^n$ 指数增长，语料大小却只线性增长：

@!language-model-the-sparsity-wall

- **留出文本上成片的零计数：** 在《时间机器》最后的 $10\%$ 里，一元语法的 $8.4\%$（被映射成 `<unk>`）、词二元语法的 $51.5\%$，以及**词三元语法的 $87.0\%$**，在训练划分里从未出现。
- **存储复杂度：** 不必分配一块稠密的 $|\mathcal{V}|^n$ 数组（$4316^3 \approx 8 \times 10^{10}$ 个格子）。嵌套的哈希表（hash map）`self.cont[ctx][token]` 只存放训练中计数不为零、真正出现过的那些 $n$ 元语法。
- **零概率塌缩：** 在最大似然估计（$\hat{P} = N(\text{trigram}) / N(\text{bigram})$）下，任何未见的 $n$ 元语法概率都是 $0$。单独一个没见过的词三元组，就会让整段验证文本得到 $\prod_{t=1}^T \hat{P}(x_t \mid x_{<t}) = 0$。
:::

::: {.slide title="自然语言词频里的 Zipf 幂律（Zipf's Power Law in Natural Language Frequencies）"}
[自然语言统计]{.kicker}

计数表这么快就变稀疏，是因为自然语言的词频极度偏斜，沿位次 $i = 1, 2, \ldots, |\mathcal{V}|$ 遵循 **Zipf 幂律**：

::: {.cols .vc}
::: {.col}
@!language-model-word-frequency-and-zipf-s-law-1

- **停用词占主导：** 前 10 个词（*the, I, and, of, a, to, was, in, that, my*）都是功能词（function word）。位次 10（`'my'`，$440$）已经比位次 1（`'the'`，$2{,}261$）稀少 $5\times$。
- **双对数坐标上的直线斜率：** 在位次 $10\text{--}1000$ 上拟合，Zipf 指数为 $s = 1.04 \approx 1$。
:::

::: {.col .fig .narrow}
$$n_i \propto \frac{1}{i^s} \iff \log n_i = -s \log i + c$$

@!language-model-word-frequency-and-zipf-s-law-2
:::
:::
:::

::: {.slide title="从一元语法到三元语法，单例把尾巴越拖越重（Heavy Singleton Tails Across Unigrams to Trigrams）"}
[Zipf 稀疏性随阶数加重]{.kicker}

::: {.cols .vc}
::: {.col}
把词的一元语法、二元语法和三元语法的位次–频率曲线画在同一套双对数坐标上，就能看到幂律的尾巴如何随着 $n$ 变平，并被单例（$N = 1$）占满：

- **Zipf 指数变平：** 幂律斜率从 $s = 1.04$（一元语法）降到 $s = 0.69$（二元语法）和 $s = 0.47$（三元语法）。
- **单例暴增：** 在《时间机器》里，**不同的词有 $52\%$**、**不同的二元语法有 $82\%$**、**不同的三元语法有 $95\%$**，在整部语料中只出现*一次*。
- **含义：** 每个上下文元组若分开估计，上下文每多一个词元，需要的语料就呈指数变大。
:::

::: {.col .fig .narrow}
@!language-model-word-frequency-and-zipf-s-law-3
:::
:::
:::

::: {.slide title="困惑度：每个词元的有效分支因子（Perplexity: Effective Branching Factor per Token）"}
[定量评价指标]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{PPL} = \exp\left(-\frac{1}{T}\sum_{t=1}^T \log P(x_t \mid x_{<t})\right)$$

- **有效分支因子：** 若每个目标词元的概率都是 $1/k$，则 $\textrm{PPL} = k$，相当于每一步掷一枚公平的 $k$ 面骰子。
- **这把尺子的刻度：** 从 $\textrm{PPL} = 1$（确定性的神谕（oracle））一直到 $|\mathcal{V}|$（均匀猜测）；只要有任何一个测试词元得到概率 $0$，困惑度就是 $\infty$。
:::

::: {.col .fig}
@fig:ch08-rnn-perplexity-scale
:::
:::
:::

::: {.slide title="拉普拉斯（加 α）平滑及其失效方式（Laplace (Add-α) Smoothing and Its Failure Modes）"}
[经典的计数平滑]{.kicker}

**拉普拉斯（加 $\alpha$）平滑**给每个 $n$ 元语法的分子加上伪计数（pseudocount）$\alpha > 0$，给上下文的分母加上 $\alpha|\mathcal{V}|$，从而消去零概率：

$$\hat{P}_\alpha(x_t \mid x_{t-n+1}, \ldots, x_{t-1}) = \frac{N(x_{t-n+1}, \ldots, x_t) + \alpha}{N(x_{t-n+1}, \ldots, x_{t-1}) + \alpha |\mathcal{V}|}$$

@!language-model-perplexity

- **流畅和困惑度拧着来：** 拉普拉斯平滑取 $\alpha = 0.01$ 时，生成样本最像威尔斯的三元语法，留出困惑度却**最差（$2{,}481.4$，二元语法是 $753.6$）**。
- **为什么 $n = 3$ 时拉普拉斯平滑会失败：** 验证三元语法有 $87\%$ 没见过，于是大多数测试位置上，拉普拉斯平滑给出的是近乎均匀的猜测（两词上下文本身也没见过时，恰好是 $1/|\mathcal{V}|$，这样的位置大约占一半）。它既不顾一个词总体上有多常见，也不顾已经观察到的二元上下文 $(x_{t-1})$。
:::

::: {.slide title="插值 Kneser–Ney：折扣与回退（Interpolated Kneser–Ney: Discounting & Backoff）"}
[最强的计数平滑]{.kicker}

::: {.cols .vc}
::: {.col}
$$P_{\textrm{KN}}(w \mid u) = \frac{\max(N(u, w) - D,\, 0)}{N(u)} + \frac{D\,S(u)}{N(u)}\,P_{\textrm{KN}}(w \mid u')$$

- **绝对折扣（$D \approx 0.93$）：** 从每个非零计数里减去 $D = c_1 / (c_1 + 2c_2)$，以校正单例的选择偏差，并释放质量 $D\,S(u)/N(u)$。
- **递归插值：** 把释放出来的质量分给回退之后的后缀上下文 $u' = u_{2:}$，一直降到均匀下限 $1/|\mathcal{V}|$。
- **低阶用延续计数：** 低阶数的是有多少个*不同的前驱*出现在 $w$ 前面（奖励能搭配多种上下文的 `"said"`，而不是绑在特定上下文上的 `"traveller"`）。
:::

::: {.col .fig}
@fig:ch08-rnn-kneser-ney-flow
:::
:::
:::

::: {.slide title="用 Python 实现插值 Kneser–Ney（Implementing Interpolated Kneser–Ney in Python）"}
[从零实现]{.kicker}

`kneser_ney` 导出延续计数，估计 $D_k = c_1 / (c_1 + 2c_2)$，并计算上面的递归：

@-language-model-kneser-ney-smoothing
:::

::: {.slide title="已见词与未见词上，Kneser–Ney 对拉普拉斯（Kneser–Ney vs. Laplace on Seen and Unseen Words）"}
[平滑的实证比较]{.kicker}

在上下文 `"the time"`（$N = 87$）之后，以及在整个验证划分上，把 Kneser–Ney 平滑和拉普拉斯平滑（$\alpha = 0.01$）比一比，就能看到 Kneser–Ney 平滑为什么主导了统计自然语言处理整整二十年：

@!language-model-kneser-ney-smoothing-1

@!language-model-kneser-ney-smoothing-2

- **高频 $n$ 元语法留得住：** 对已经见过的 `"traveller"`（$N = 47$），减去 $D \approx 0.93$ 之后仍有 $P_{\textrm{KN}} = 0.53 \approx 47/87$；拉普拉斯平滑却把三分之一的质量浪费在 $4{,}316 \times 0.01 = 43.16$ 个虚设计数上（$\hat{P}_\alpha = 0.36$）。
- **未见的延续分得开：** 拉普拉斯平滑给没见过的 `"was"` 和 `"filby"` 完全相同的概率（$7.7 \times 10^{-5}$）；Kneser–Ney 平滑给搭配面很广的 `"was"` 的分数，比绑在上下文上的 `"filby"` **高出 $16\times$**，并把留出三元语法的困惑度降低 $8\times$（$2{,}481.4 \to 300.1$）。
:::

::: {.slide title="为什么困惑度不能比较不同的分词器（Why Perplexity Cannot Compare Different Tokenizers）"}
[与分词无关的评价]{.kicker}

::: {.cols .vc}
::: {.col}
$$\textrm{bpb} = \frac{1}{B}\sum_{t=1}^T -\log_2 P(x_t \mid x_{<t}) = \frac{T}{B}\log_2 \textrm{PPL}$$

- **尺度对不上：** 困惑度除以的是词元个数 $T$，因此字符模型（$\textrm{PPL} \approx 6.4$）、BPE-1024 模型（$\textrm{PPL} \approx 63$）和词模型（$\textrm{PPL} \approx 300$）不在能互相比较的尺度上。
- **每字节比特（$\textrm{bpb}$）：** 用不变的 UTF-8 字节长度 $B$，去归一化以 2 为底的总惊异度，量出来的就是无损压缩率（$\textrm{bpb}/8$）。
:::

::: {.col .fig}
@fig:ch08-rnn-ppl-vs-bpb
:::
:::
:::

::: {.slide title="用每字节比特比较字符、BPE 与词（Comparing Characters, BPE, and Words in Bits/Byte）"}
[跨粒度的基准]{.kicker}

在完全同一段留出文本上评价字符、BPE-1024 和词这三种分词的三元语法（词模型里，每个 `<unk>` 按每个字母 $\log_2 27$ 比特把未知词拼出来），三者就落在同一把尺子上：

@!language-model-bits-per-byte

- **困惑度相差 $400\times$，每字节比特只差 $0.2$：** 拉普拉斯平滑的困惑度从 $6.4$ 一直跨到 $2{,}481.4$，每字节比特却落在 $2.58\text{--}2.81$ 之内。
- **为什么 BPE-1024 胜出（Kneser–Ney 平滑为 $1.90$ 每字节比特）：** 两个 BPE 词元跨过 $\sim 6$ 个字符（字符三元语法只跨过 2 个字符），同时又**完全没有 `<unk>` 的拼写惩罚**（词的三元语法因此损失 $\approx 0.6$ 每字节比特）。
:::

::: {.slide title="神经训练用的滑动输入–目标窗口（Sliding Input–Target Windows for Neural Training）"}
[序列数据的划分]{.kicker}

要用小批量随机梯度下降训练 §{sec_rnn}–§{sec_decoding} 的神经语言模型，就把 BPE 编码的语料 $x_1, x_2, \ldots$ 切成长度为 $T = \texttt{num\_steps}$ 的重叠窗口：

::: {.cols .vc}
::: {.col}
- **对齐的输入，以及右移一步的目标：** 从下标 $i$ 开始的窗口，输入行是 $\mathbf{X}_{i,:} = (x_i, \ldots, x_{i+T-1})$，目标行是 $\mathbf{Y}_{i,:} = (x_{i+1}, \ldots, x_{i+T})$。
- **稠密的监督（每行 $T$ 个目标）：** 窗口里的每一步 $t \in \{1, \ldots, T\}$，都根据前缀 $(x_i, \ldots, x_{i+t-1})$ 预测下一个词元 $x_{i+t}$。
- **小批量随机抽取：** 把窗口的起点打乱，装进形状为 `(batch_size, num_steps)` 的小批量，使随机梯度下降各次更新上的梯度（gradient）不再彼此相关。
:::

::: {.col .fig .big}
![](../img/mdl-rnn-partitioning.svg){.nostretch width=100%}
:::
:::
:::

::: {.slide title="挡住窗口之间的训练–验证泄漏（Preventing Train–Validation Leakage Across Windows）"}
[数据流水线的实现与防泄漏]{.kicker}

@-language-model-partitioning-sequences-1
:::

::: {.slide title="挡住窗口之间的训练–验证泄漏（续）（Preventing Train–Validation Leakage Across Windows (cont.)）"}
[数据流水线的实现与防泄漏]{.kicker}

::: {.cols .vc}
::: {.col}
- **为什么要丢掉 `num_steps` 个边界窗口：** 相邻的、长度为 $T$ 的窗口有 $T - 1$ 个词元是重叠的；跳过 `windows[num_train : num_train + num_steps]`，就能保证没有任何一个验证词元曾经作为训练目标出现过。
:::

::: {.col .fig}
@fig:ch08-rnn-window-leakage-guard
:::
:::
:::

::: {.slide title="查看 TimeMachine 加载器给出的小批量（Inspecting Minibatches from TimeMachine Loader）"}
[核验张量形状与对齐]{.kicker}

`data.train_dataloader()` 给出的每个小批量，是两个整数 id 张量 `(X, Y)`，形状为 `(batch_size, num_steps)`，其中 `Y` 的每一项都是 `X` 向左移了一列：

@language-model-partitioning-sequences-3
:::

::: {.slide title="概念检查：平滑、困惑度与泄漏（Concept Check: Smoothing, Perplexity & Leakage）"}
[检查你的理解]{.kicker}

把下面三个关于平滑、每字节比特和窗口划分的定量问题做一遍：

1. **拉普拉斯伪计数被稀释：** 在《时间机器》里，`"the time"` 出现 $N(u) = 87$ 次，后面跟着 `"traveller"` 的次数是 $N(u, w) = 47$（$|\mathcal{V}| = 4{,}316$）。分别计算 $\alpha = 0.01$ 和 $\alpha = 1.0$ 时的拉普拉斯平滑概率 $\hat{P}_\alpha(\textrm{traveller} \mid \textrm{the time})$。为什么 $\alpha = 1.0$ 会塌掉？
2. **从困惑度换算到每字节比特：** 一个神经 BPE 语言模型的验证困惑度是 $\textrm{PPL} = 64.0$，每个 BPE 词元平均占 $2.80$ 个 UTF-8 字节。它的每字节比特（$\textrm{bpb}$）是多少？配上算术编码器，文本能被压到原始 UTF-8 字节大小的百分之多少？
3. **Kneser–Ney 里的延续计数：** `"Francisco"` 在新闻语料里的原始频率很高，却几乎只出现在 `"San"` 后面。比较它的一元语法最大似然概率，以及在一个没见过的二元上下文（例如 `"ate ___"`）之后，它的 Kneser–Ney 一元延续概率。

:::

::: {.slide title="概念检查：平滑、困惑度与泄漏（答案）（Concept Check: Smoothing, Perplexity & Leakage (Answers)）"}
[检查你的理解]{.kicker}

::: {.d2l-note}
**答案：**

1. **$\alpha = 0.01$：** $(47 + 0.01) / (87 + 43.16) = 47.01 / 130.16 \approx 0.361$。**$\alpha = 1.0$：** $(47 + 1) / (87 + 4316) = 48 / 4403 \approx 0.0109$。$4{,}316$ 个均匀的伪计数把 $87$ 次真实观察淹没了 $50\times$。
2. **$\textrm{bpb} = \log_2(64.0) / 2.80 = 6.00 / 2.80 \approx 2.14\text{ bits/byte}$**，对应的无损压缩比是原始字节大小的 $2.14 / 8 \approx 26.8\%$。
3. **一元最大似然对延续计数：** 原始的一元最大似然按总出现次数把 `"Francisco"` 打得很高；Kneser–Ney 的延续计数看的是有多少个*不同的前驱*出现在 `"Francisco"` 前面（$\approx 1$，也就是 `"San"`），因此在 `"ate"` 之后，它的概率接近零。
:::
:::

::: {.slide title="小结：语言建模与评价指标（Summary: Language Modeling & Evaluation Metrics）"}
[本节要点]{.kicker}

| 模型 / 指标 | 数学定义 | 核心长处 | 根本限制 |
|---|---|---|---|
| **$n$ 元语法最大似然** | $\hat{P}(x_t \mid u) = \frac{N(u, x_t)}{N(u)}$，其中 $\|u\| = n - 1$ | 单遍计数，很快；能抓住高频的局部短语 | 留出的词三元语法有 $87\%$ 满足 $N = 0 \implies \textrm{PPL} = \infty$ |
| **拉普拉斯（加 $\alpha$）平滑** | $\hat{P}_\alpha(x_t \mid u) = \frac{N(u, x_t) + \alpha}{N(u) + \alpha \lvert\mathcal{V}\rvert}$ | 保证处处 $\hat{P}_\alpha > 0$ | 把已见的计数稀释掉；在未见的上下文上回退到平坦的均匀分布 $1/\lvert\mathcal{V}\rvert$ |
| **插值 Kneser–Ney** | $\frac{\max(N(u,w)-D, 0)}{N(u)} + \frac{D\,S(u)}{N(u)} P_{\textrm{KN}}(w \mid u')$ | 给单例打折扣（$D \approx 0.9$）；回退到延续计数 | 把词元当成离散的正交符号（`"cat"` $\perp$ `"feline"`） |
| **困惑度（$\textrm{PPL}$）** | $\exp\bigl(-\frac{1}{T}\sum_{t=1}^T \log P(x_t \mid x_{<t})\bigr)$ | 按长度归一之后，每个词元的有效分支因子 | 尺度取决于分词器的词表大小 $\lvert\mathcal{V}\rvert$ 和粒度 |
| **每字节比特（$\textrm{bpb}$）** | $\frac{1}{B}\sum_{t=1}^T -\log_2 P(x_t \mid x_{<t}) = \frac{T}{B}\log_2 \textrm{PPL}$ | 不随分词改变的无损压缩率（$\textrm{bpb}/8$） | 若分词器含有 `<unk>`，就必须另加词表外字符的拼写惩罚 |
:::
