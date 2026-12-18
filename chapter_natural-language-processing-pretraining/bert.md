# 来自 Transformer 的双向编码器表示（Bidirectional Encoder Representations from Transformers (BERT)）
:label:`sec_bert`

我们已经介绍了几种用于自然语言理解（natural language understanding）的词嵌入（word embedding）模型。预训练（pretraining）之后，输出可以看成一个矩阵（matrix），每一行是一个向量（vector），表示预定义词表（vocabulary）中的一个词。事实上，这些词嵌入模型都是*与上下文无关*（context-independent）的。下面先说明这一性质。

## 从与上下文无关到对上下文敏感（From Context-Independent to Context-Sensitive）

回想 :numref:`sec_word2vec_pretraining` 和 :numref:`sec_synonyms` 里的实验。例如，无论一个词处在什么上下文（context）里（如果有上下文的话），word2vec 和 GloVe 都给同一个词分配同一个预训练向量。形式地说，任意词元（token）$x$ 的与上下文无关的表示，是一个只以 $x$ 为输入的函数 $f(x)$。自然语言里一词多义（polysemy）和复杂的语义（semantics）比比皆是，与上下文无关的表示因此有明显的局限。例如，"crane" 在上下文 "a crane is flying" 和 "a crane driver came" 里意思完全不同；于是同一个词可以随上下文得到不同的表示。

这推动了*对上下文敏感*（context-sensitive）的词表示，也就是词的表示依赖于它的上下文。因此，词元 $x$ 的对上下文敏感的表示是函数 $f(x, c(x))$，同时依赖于 $x$ 和它的上下文 $c(x)$。常见的对上下文敏感的表示包括 TagLM（用语言模型增强的序列标注器，language-model-augmented sequence tagger） :cite:`Peters.Ammar.Bhagavatula.ea.2017`、CoVe（上下文向量，Context Vectors） :cite:`McCann.Bradbury.Xiong.ea.2017`，以及 ELMo（来自语言模型的嵌入，Embeddings from Language Models） :cite:`Peters.Neumann.Iyyer.ea.2018`。

例如，ELMo 把整条序列（sequence）当作输入，为输入序列中的每个词分配一个表示。具体地说，ELMo 把预训练的双向长短期记忆（bidirectional long short-term memory, LSTM）各中间层的表示合起来，作为输出表示。然后，ELMo 表示会作为额外的特征（feature），加到下游（downstream）任务已有的监督（supervised）模型上，例如把 ELMo 表示与已有模型中词元的原始表示（例如 GloVe）拼接起来。一方面，加上 ELMo 表示之后，预训练双向 LSTM 里的全部权重（weight）都被冻结（frozen）。另一方面，已有的监督模型是为给定任务专门定制的。当时的做法是，不同任务选用各自最好的模型；加上 ELMo 之后，六项自然语言处理（natural language processing）任务上的当时的最优结果（state of the art）都得到了提高：情感分析（sentiment analysis）、自然语言推断（natural language inference, NLI）、语义角色标注（semantic role labeling）、共指消解（coreference resolution）、命名实体识别（named entity recognition）和问答（question answering）。

## 从针对任务到与任务无关（From Task-Specific to Task-Agnostic）

尽管 ELMo 显著改进了多种多样的自然语言处理任务的解法，每个解法仍然依赖一种*针对任务*（task-specific）的架构（architecture）。为每一个自然语言处理任务都设计专门的架构，实际上并不容易。GPT（生成式预训练，Generative Pre-Training）模型是一次尝试：设计一个通用的、*与任务无关*（task-agnostic）的模型，用来做对上下文敏感的表示 :cite:`Radford.Narasimhan.Salimans.ea.2018`。GPT 建立在 Transformer 解码器（decoder）之上，预训练一个用来表示文本序列的语言模型（language model）。把 GPT 用到下游任务时，语言模型的输出会送进一个另加的线性输出层，去预测该任务的标签（label）。ELMo 冻结预训练模型的参数（parameter），GPT 则在下游任务的监督学习（supervised learning）中，微调（fine-tuning）预训练 Transformer 解码器的*全部*参数。GPT 在自然语言推断、问答、句子相似度（sentence similarity）和分类（classification）这十二项任务上做了评估，其中九项只对模型架构做了最小的改动，就提高了当时的最优结果。

然而，由于语言模型的自回归（autoregressive）性质，GPT 只向前看，也就是从左到右。在上下文 "i went to the bank to deposit cash" 和 "i went to the bank to sit down" 里，"bank" 对它左边的上下文敏感，因此 GPT 会给 "bank" 返回同一个表示，尽管意思并不相同。

## 两全其美的 BERT（BERT: Combining the Best of Both Worlds）

前面看到，ELMo 双向地编码上下文，但使用针对任务的架构；GPT 与任务无关，但从左到右编码上下文。BERT（来自 Transformer 的双向编码器表示，Bidirectional Encoder Representations from Transformers）把两边的长处合在一起：它双向编码上下文，并且对广泛的自然语言处理任务只需要最小的架构改动 :cite:`Devlin.Chang.Lee.ea.2018`。借助预训练的 Transformer 编码器（encoder），BERT 能够根据双向上下文表示任意词元。在下游任务的监督学习中，BERT 在两个方面与 GPT 相似。第一，BERT 的表示会送进一个另加的输出层，模型架构只按任务的性质做最小改动，例如对每个词元做预测，或对整条序列做预测。第二，预训练 Transformer 编码器的全部参数都要微调，另加的输出层则从头（from scratch）训练。:numref:`fig_elmo-gpt-bert` 画出了 ELMo、GPT 和 BERT 之间的差别。

![ELMo、GPT 与 BERT 的比较。](../img/elmo-gpt-bert.svg)
:label:`fig_elmo-gpt-bert`

BERT 又在十一项自然语言处理任务上提高了当时的最优结果。这些任务大致分成：(i) 单文本分类（single text classification，例如情感分析），(ii) 文本对分类（text pair classification，例如自然语言推断），(iii) 问答，(iv) 文本标注（text tagging，例如命名实体识别）。它们都在 2018 年提出。从对上下文敏感的 ELMo，到与任务无关的 GPT 和 BERT，为自然语言预训练深度表示这件事在概念上简单，经验上却很有力，改变了各种自然语言处理任务的解法。

本章余下的部分深入 BERT 的预训练。:numref:`chap_nlp_app` 讲解自然语言处理的应用时，我们会说明怎样为下游应用微调 BERT。

```{.python .input #bert-bert-combining-the-best-of-both-worlds}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #bert-bert-combining-the-best-of-both-worlds}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #bert-bert-combining-the-best-of-both-worlds}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #bert-bert-combining-the-best-of-both-worlds}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #bert-bert-combining-the-best-of-both-worlds-1}
#@tab tensorflow
from tensorflow import keras
```

## 输入表示（Input Representation）
:label:`subsec_bert_input_rep`

在自然语言处理里，有些任务（例如情感分析）以单段文本为输入，另一些任务（例如自然语言推断）的输入是一对文本序列。BERT 输入序列（BERT input sequence）能够无歧义地同时表示单段文本和文本对。对前者，BERT 输入序列由特殊的分类词元 “&lt;cls&gt;”、一段文本序列的词元，以及特殊的分隔词元 “&lt;sep&gt;” 拼接而成。对后者，BERT 输入序列由 “&lt;cls&gt;”、第一段文本序列的词元、“&lt;sep&gt;”、第二段文本序列的词元，以及 “&lt;sep&gt;” 拼接而成。我们始终把术语“BERT 输入序列”同其他类型的“序列”区分开。例如，一条 *BERT 输入序列* 里可以包含一条*文本序列*（text sequence），也可以包含两条*文本序列*。

为了区分文本对，学到的片段嵌入（segment embedding）$\mathbf{e}_A$ 和 $\mathbf{e}_B$ 分别加到第一段序列和第二段序列的词元嵌入（token embedding）上。单段文本的输入只用 $\mathbf{e}_A$。

下面的 `get_tokens_and_segments` 以一个句子或两个句子为输入，返回 BERT 输入序列的词元，以及对应的片段编号。

```{.python .input #bert-input-representation-1}
#@save
def get_tokens_and_segments(tokens_a, tokens_b=None):
    """Get tokens of the BERT input sequence and their segment IDs."""
    tokens = ['<cls>'] + tokens_a + ['<sep>']
    # 0 and 1 are marking segment A and B, respectively
    segments = [0] * (len(tokens_a) + 2)
    if tokens_b is not None:
        tokens += tokens_b + ['<sep>']
        segments += [1] * (len(tokens_b) + 1)
    return tokens, segments
```

BERT 选择 Transformer 编码器作为它的双向架构。与 Transformer 编码器里的通常做法一样，位置嵌入（positional embedding）加在 BERT 输入序列的每一个位置上。不过，与原来的 Transformer 编码器不同，BERT 使用*可学习*（learnable）的位置嵌入。总起来说，:numref:`fig_bert-input` 表明，BERT 输入序列的嵌入是词元嵌入、片段嵌入和位置嵌入三者之和。

![BERT 输入序列的嵌入是词元嵌入、片段嵌入与位置嵌入之和。](../img/bert-input.svg)
:label:`fig_bert-input`

下面的 `BERTEncoder` 类与 :numref:`sec_transformer` 里实现的 `TransformerEncoder` 类相似。与 `TransformerEncoder` 不同，`BERTEncoder` 使用片段嵌入和可学习的位置嵌入。

```{.python .input #bert-input-representation-2}
#@tab mxnet
#@save
class BERTEncoder(nn.Block):
    """BERT encoder."""
    def __init__(self, vocab_size, num_hiddens, ffn_num_hiddens, num_heads,
                 num_blks, dropout, max_len=1000):
        super().__init__()
        self.token_embedding = nn.Embedding(vocab_size, num_hiddens)
        self.segment_embedding = nn.Embedding(2, num_hiddens)
        self.blks = nn.Sequential()
        for _ in range(num_blks):
            self.blks.add(d2l.TransformerEncoderBlock(
                num_hiddens, ffn_num_hiddens, num_heads, dropout, True))
        # In BERT, positional embeddings are learnable, thus we create a
        # parameter of positional embeddings that are long enough
        self.pos_embedding = gluon.Parameter('pos_embedding',
                                             shape=(1, max_len, num_hiddens))

    def forward(self, tokens, segments, valid_lens):
        # Shape of `X` remains unchanged in the following code snippet:
        # (batch size, max sequence length, `num_hiddens`)
        X = self.token_embedding(tokens) + self.segment_embedding(segments)
        X = X + self.pos_embedding.data(device=X.device)[:, :X.shape[1], :]
        for blk in self.blks:
            X = blk(X, valid_lens)
        return X
```

```{.python .input #bert-input-representation-2}
#@tab pytorch
#@save
class BERTEncoder(nn.Module):
    """BERT encoder."""
    def __init__(self, vocab_size, num_hiddens, ffn_num_hiddens, num_heads,
                 num_blks, dropout, max_len=1000, **kwargs):
        super(BERTEncoder, self).__init__(**kwargs)
        self.token_embedding = nn.Embedding(vocab_size, num_hiddens)
        self.segment_embedding = nn.Embedding(2, num_hiddens)
        self.blks = nn.Sequential()
        for i in range(num_blks):
            self.blks.add_module(f"{i}", d2l.TransformerEncoderBlock(
                num_hiddens, ffn_num_hiddens, num_heads, dropout, True))
        # In BERT, positional embeddings are learnable, thus we create a
        # parameter of positional embeddings that are long enough
        self.pos_embedding = nn.Parameter(torch.randn(1, max_len,
                                                      num_hiddens))

    def forward(self, tokens, segments, valid_lens):
        # Shape of `X` remains unchanged in the following code snippet:
        # (batch size, max sequence length, `num_hiddens`)
        X = self.token_embedding(tokens) + self.segment_embedding(segments)
        X = X + self.pos_embedding[:, :X.shape[1], :]
        for blk in self.blks:
            X = blk(X, valid_lens)
        return X
```

```{.python .input #bert-input-representation-2}
#@tab jax
#@save
class BERTEncoder(nnx.Module):
    """BERT encoder."""
    def __init__(self, vocab_size, num_hiddens, ffn_num_hiddens, num_heads,
                 num_blks, dropout, max_len=1000, rngs=None):
        rngs = nnx.Rngs(params=0, dropout=1) if rngs is None else rngs
        self.token_embedding = nnx.Embed(vocab_size, num_hiddens, rngs=rngs)
        self.segment_embedding = d2l.Embed(2, num_hiddens, rngs=rngs)
        self.blks = nnx.List([d2l.TransformerEncoderBlock(
            num_hiddens, ffn_num_hiddens, num_heads, dropout, True, rngs=rngs)
            for _ in range(num_blks)])
        # In BERT, positional embeddings are learnable, thus we create a
        # parameter of positional embeddings that are long enough
        self.pos_embedding = nnx.Param(
            jax.random.normal(rngs.params(), (1, max_len, num_hiddens)) * 0.02)

    def __call__(self, tokens, segments, valid_lens):
        # Shape of `X` remains unchanged in the following code snippet:
        # (batch size, max sequence length, `num_hiddens`)
        X = self.token_embedding(tokens) + self.segment_embedding(segments)
        X = X + self.pos_embedding[:, :X.shape[1], :]
        for blk in self.blks:
            X, _ = blk(X, valid_lens)
        return X
```

```{.python .input #bert-input-representation-2}
#@tab tensorflow
#@save
class BERTEncoder(keras.layers.Layer):
    """BERT encoder."""
    def __init__(self, vocab_size, num_hiddens, ffn_num_hiddens, num_heads,
                 num_blks, dropout, max_len=1000, **kwargs):
        super(BERTEncoder, self).__init__(**kwargs)
        self.token_embedding = keras.layers.Embedding(vocab_size, num_hiddens)
        self.segment_embedding = keras.layers.Embedding(2, num_hiddens)
        # In BERT, positional embeddings are learnable, thus we create a
        # trainable variable of positional embeddings that are long enough
        self.pos_embedding = self.add_weight(
            name='pos_embedding', shape=(1, max_len, num_hiddens),
            initializer='random_normal', trainable=True)
        # BERT's attention sublayers use biased projections; the default for
        # `TransformerEncoderBlock` is `bias=False`, so override here.
        self.blks = [d2l.TransformerEncoderBlock(
            num_hiddens, ffn_num_hiddens, num_heads, dropout, bias=True)
            for _ in range(num_blks)]

    def call(self, tokens, segments, valid_lens, training=False, **kwargs):
        # Shape of `X` remains unchanged in the following code snippet:
        # (batch size, max sequence length, `num_hiddens`)
        X = self.token_embedding(tokens) + self.segment_embedding(segments)
        X = X + self.pos_embedding[:, :tf.shape(X)[1], :]
        for blk in self.blks:
            X = blk(X, valid_lens, training=training)
        return X
```

假设词表大小为 10000。为了演示 `BERTEncoder` 的前向推理（forward inference），我们创建它的一个实例，并初始化它的参数。

```{.python .input #bert-input-representation-3}
#@tab mxnet
vocab_size, num_hiddens, ffn_num_hiddens, num_heads = 10000, 768, 1024, 4
num_blks, dropout = 2, 0.2
encoder = BERTEncoder(vocab_size, num_hiddens, ffn_num_hiddens, num_heads,
                      num_blks, dropout)
encoder.initialize()
```

```{.python .input #bert-input-representation-3}
#@tab pytorch
vocab_size, num_hiddens, ffn_num_hiddens, num_heads = 10000, 768, 1024, 4
ffn_num_input, num_blks, dropout = 768, 2, 0.2
encoder = BERTEncoder(vocab_size, num_hiddens, ffn_num_hiddens, num_heads,
                      num_blks, dropout)
```

```{.python .input #bert-input-representation-3}
#@tab jax
vocab_size, num_hiddens, ffn_num_hiddens, num_heads = 10000, 768, 1024, 4
ffn_num_input, num_blks, dropout = 768, 2, 0.2
encoder = BERTEncoder(vocab_size, num_hiddens, ffn_num_hiddens, num_heads,
                      num_blks, dropout)
tokens = jnp.ones((2, 8), dtype=jnp.int32)
segments = jnp.array([[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1, 1, 1]])
```

```{.python .input #bert-input-representation-3}
#@tab tensorflow
vocab_size, num_hiddens, ffn_num_hiddens, num_heads = 10000, 768, 1024, 4
num_blks, dropout = 2, 0.2
encoder = BERTEncoder(vocab_size, num_hiddens, ffn_num_hiddens, num_heads,
                      num_blks, dropout)
```

我们把 `tokens` 定义为两条长度为 8 的 BERT 输入序列，其中每个词元都是词表里的一个索引。以 `tokens` 为输入，`BERTEncoder` 的前向推理返回编码结果：每个词元由一个向量表示，向量长度由超参数（hyperparameter）`num_hiddens` 预先给定。这个超参数通常称为 Transformer 编码器的*隐藏层大小*（hidden size），也就是隐藏单元（hidden unit）的个数。

```{.python .input #bert-input-representation-4}
#@tab mxnet
tokens = mnp.random.randint(0, vocab_size, (2, 8))
segments = mnp.array([[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1, 1, 1]])
encoded_X = encoder(tokens, segments, None)
encoded_X.shape
```

```{.python .input #bert-input-representation-4}
#@tab pytorch
tokens = torch.randint(0, vocab_size, (2, 8))
segments = torch.tensor([[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1, 1, 1]])
encoded_X = encoder(tokens, segments, None)
encoded_X.shape
```

```{.python .input #bert-input-representation-4}
#@tab jax
tokens = jax.random.randint(jax.random.PRNGKey(0), (2, 8), 0, vocab_size)
segments = jnp.array([[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1, 1, 1]])
encoded_X = nnx.view(encoder, deterministic=True)(tokens, segments, None)
encoded_X.shape
```

```{.python .input #bert-input-representation-4}
#@tab tensorflow
tokens = tf.random.uniform(shape=(2, 8), minval=0, maxval=vocab_size,
                           dtype=tf.int32)
segments = tf.constant([[0, 0, 0, 0, 1, 1, 1, 1], [0, 0, 0, 1, 1, 1, 1, 1]])
encoded_X = encoder(tokens, segments, None, training=False)
encoded_X.shape
```

## 预训练任务（Pretraining Tasks）
:label:`subsec_bert_pretraining_tasks`

`BERTEncoder` 的前向推理给出输入文本里每个词元的 BERT 表示，也给出插入的特殊词元 “&lt;cls&gt;” 和 “&lt;sep&gt;” 的表示。接下来用这些表示计算预训练 BERT 的损失函数（loss function）。预训练由下面两项任务组成：掩码语言建模（masked language modeling, MLM）和下一句预测（next sentence prediction, NSP）。

### 掩码语言建模（Masked Language Modeling）
:label:`subsec_mlm`

如 :numref:`sec_language-model` 所示，语言模型用左侧的上下文预测一个词元。为了在表示每个词元时双向地编码上下文，BERT 随机掩盖词元，并用来自双向上下文的词元，以自监督（self-supervised）的方式预测被掩盖的词元。这项任务称为*掩码语言模型*。

在这项预训练任务里，15% 的词元会被随机选出来，作为要预测的掩码词元。要预测一个被掩盖的词元，又不靠标签作弊，一个直接的办法是在 BERT 输入序列里始终把它换成特殊词元 “&lt;mask&gt;”。然而，这个人造的特殊词元 “&lt;mask&gt;” 在微调时永远不会出现。为了避免预训练和微调之间的这种不一致，若一个词元被掩盖以供预测（例如在 "this movie is great" 里选中 "great" 来掩盖并预测），它在输入里会被换成下面三种之一：

* 80% 的时间换成特殊词元 “&lt;mask&gt;”（例如 "this movie is great" 变成 "this movie is &lt;mask&gt;"）；
* 10% 的时间换成一个随机词元（例如 "this movie is great" 变成 "this movie is drink"）；
* 10% 的时间保持标签词元不变（例如 "this movie is great" 变成 "this movie is great"）。

注意，在那 15% 的情形里，又有 10% 会插入一个随机词元。这种偶尔出现的噪声（noise）促使 BERT 在编码双向上下文时，少偏向那个被掩盖的词元，标签词元保持不变时尤其如此。

我们实现下面的 `MaskLM` 类，在 BERT 预训练的掩码语言模型任务里预测被掩盖的词元。预测使用一个单隐藏层的多层感知机（multilayer perceptron）`self.mlp`。前向推理接受两个输入：`BERTEncoder` 的编码结果，以及要预测的词元位置。输出是这些位置上的预测结果。

```{.python .input #bert-masked-language-modeling-1}
#@tab mxnet
#@save
class MaskLM(nn.Block):
    """The masked language model task of BERT."""
    def __init__(self, vocab_size, num_hiddens):
        super().__init__()
        self.mlp = nn.Sequential()
        self.mlp.add(
            nn.Dense(num_hiddens, flatten=False, activation='relu'))
        self.mlp.add(nn.LayerNorm())
        self.mlp.add(nn.Dense(vocab_size, flatten=False))

    def forward(self, X, pred_positions):
        num_pred_positions = pred_positions.shape[1]
        pred_positions = pred_positions.reshape(-1)
        batch_size = X.shape[0]
        batch_idx = mnp.arange(0, batch_size)
        # Suppose that `batch_size` = 2, `num_pred_positions` = 3, then
        # `batch_idx` is `mnp.array([0, 0, 0, 1, 1, 1])`
        batch_idx = mnp.repeat(batch_idx, num_pred_positions)
        masked_X = X[batch_idx, pred_positions]
        masked_X = masked_X.reshape((batch_size, num_pred_positions, -1))
        mlm_Y_hat = self.mlp(masked_X)
        return mlm_Y_hat
```

```{.python .input #bert-masked-language-modeling-1}
#@tab pytorch
#@save
class MaskLM(nn.Module):
    """The masked language model task of BERT."""
    def __init__(self, vocab_size, num_hiddens, **kwargs):
        super(MaskLM, self).__init__(**kwargs)
        self.mlp = nn.Sequential(nn.LazyLinear(num_hiddens),
                                 nn.ReLU(),
                                 nn.LayerNorm(num_hiddens),
                                 nn.LazyLinear(vocab_size))

    def forward(self, X, pred_positions):
        num_pred_positions = pred_positions.shape[1]
        pred_positions = pred_positions.reshape(-1)
        batch_size = X.shape[0]
        batch_idx = torch.arange(0, batch_size)
        # Suppose that `batch_size` = 2, `num_pred_positions` = 3, then
        # `batch_idx` is `torch.tensor([0, 0, 0, 1, 1, 1])`
        batch_idx = torch.repeat_interleave(batch_idx, num_pred_positions)
        masked_X = X[batch_idx, pred_positions]
        masked_X = masked_X.reshape((batch_size, num_pred_positions, -1))
        mlm_Y_hat = self.mlp(masked_X)
        return mlm_Y_hat
```

```{.python .input #bert-masked-language-modeling-1}
#@tab jax
#@save
class MaskLM(nnx.Module):
    """The masked language model task of BERT."""
    def __init__(self, vocab_size, num_hiddens, rngs=None):
        rngs = nnx.Rngs(0) if rngs is None else rngs
        self.dense1 = nnx.Linear(num_hiddens, num_hiddens, rngs=rngs)
        self.layer_norm = nnx.LayerNorm(num_hiddens, rngs=rngs)
        self.dense2 = nnx.Linear(num_hiddens, vocab_size, rngs=rngs)

    def __call__(self, X, pred_positions):
        num_pred_positions = pred_positions.shape[1]
        pred_positions = pred_positions.reshape(-1)
        batch_size = X.shape[0]
        batch_idx = jnp.arange(0, batch_size)
        # Suppose that `batch_size` = 2, `num_pred_positions` = 3, then
        # `batch_idx` is `jnp.array([0, 0, 0, 1, 1, 1])`
        batch_idx = jnp.repeat(batch_idx, num_pred_positions)
        masked_X = X[batch_idx, pred_positions]
        masked_X = masked_X.reshape((batch_size, num_pred_positions, -1))
        mlm_Y_hat = self.dense1(masked_X)
        mlm_Y_hat = nnx.relu(mlm_Y_hat)
        mlm_Y_hat = self.layer_norm(mlm_Y_hat)
        mlm_Y_hat = self.dense2(mlm_Y_hat)
        return mlm_Y_hat
```

```{.python .input #bert-masked-language-modeling-1}
#@tab tensorflow
#@save
class MaskLM(keras.layers.Layer):
    """The masked language model task of BERT."""
    def __init__(self, vocab_size, num_hiddens, **kwargs):
        super(MaskLM, self).__init__(**kwargs)
        self.mlp = keras.Sequential([
            keras.layers.Dense(num_hiddens, activation='relu'),
            keras.layers.LayerNormalization(),
            keras.layers.Dense(vocab_size),
        ])

    def call(self, X, pred_positions, **kwargs):
        num_pred_positions = pred_positions.shape[1]
        pred_positions_flat = tf.reshape(pred_positions, [-1])
        batch_size = tf.shape(X)[0]
        batch_idx = tf.repeat(tf.range(batch_size), num_pred_positions)
        # Suppose that `batch_size` = 2, `num_pred_positions` = 3, then
        # `batch_idx` is `tf.tensor([0, 0, 0, 1, 1, 1])`
        indices = tf.stack([batch_idx, pred_positions_flat], axis=1)
        masked_X = tf.gather_nd(X, indices)
        masked_X = tf.reshape(masked_X, [batch_size, num_pred_positions, -1])
        mlm_Y_hat = self.mlp(masked_X)
        return mlm_Y_hat
```

为了演示 `MaskLM` 的前向推理，我们创建它的实例 `mlm` 并做初始化。回想一下，`BERTEncoder` 前向推理得到的 `encoded_X` 表示两条 BERT 输入序列。我们把 `mlm_positions` 定义为在 `encoded_X` 的每条 BERT 输入序列里要预测的 3 个索引。`mlm` 的前向推理在 `encoded_X` 的全部掩码位置 `mlm_positions` 上返回预测结果 `mlm_Y_hat`。每一次预测的结果，大小都等于词表大小。

```{.python .input #bert-masked-language-modeling-2}
#@tab mxnet
mlm = MaskLM(vocab_size, num_hiddens)
mlm.initialize()
mlm_positions = mnp.array([[1, 5, 2], [6, 1, 5]])
mlm_Y_hat = mlm(encoded_X, mlm_positions)
mlm_Y_hat.shape
```

```{.python .input #bert-masked-language-modeling-2}
#@tab pytorch
mlm = MaskLM(vocab_size, num_hiddens)
mlm_positions = torch.tensor([[1, 5, 2], [6, 1, 5]])
mlm_Y_hat = mlm(encoded_X, mlm_positions)
mlm_Y_hat.shape
```

```{.python .input #bert-masked-language-modeling-2}
#@tab jax
mlm = MaskLM(vocab_size, num_hiddens)
mlm_positions = jnp.array([[1, 5, 2], [6, 1, 5]])
mlm_Y_hat = mlm(encoded_X, mlm_positions)
mlm_Y_hat.shape
```

```{.python .input #bert-masked-language-modeling-2}
#@tab tensorflow
mlm = MaskLM(vocab_size, num_hiddens)
mlm_positions = tf.constant([[1, 5, 2], [6, 1, 5]])
mlm_Y_hat = mlm(encoded_X, mlm_positions)
mlm_Y_hat.shape
```

有了掩码之下被预测词元 `mlm_Y_hat` 的真实标签（ground truth）`mlm_Y`，就可以计算 BERT 预训练中掩码语言模型任务的交叉熵（cross-entropy）损失（loss）。

```{.python .input #bert-masked-language-modeling-3}
#@tab mxnet
mlm_Y = mnp.array([[7, 8, 9], [10, 20, 30]])
loss = gluon.loss.SoftmaxCrossEntropyLoss()
mlm_l = loss(mlm_Y_hat.reshape((-1, vocab_size)), mlm_Y.reshape(-1))
mlm_l.shape
```

```{.python .input #bert-masked-language-modeling-3}
#@tab pytorch
mlm_Y = torch.tensor([[7, 8, 9], [10, 20, 30]])
loss = nn.CrossEntropyLoss(reduction='none')
mlm_l = loss(mlm_Y_hat.reshape((-1, vocab_size)), mlm_Y.reshape(-1))
mlm_l.shape
```

```{.python .input #bert-masked-language-modeling-3}
#@tab jax
mlm_Y = jnp.array([[7, 8, 9], [10, 20, 30]])
mlm_l = optax.softmax_cross_entropy_with_integer_labels(
    mlm_Y_hat.reshape((-1, vocab_size)), mlm_Y.reshape(-1))
mlm_l.shape
```

```{.python .input #bert-masked-language-modeling-3}
#@tab tensorflow
mlm_Y = tf.constant([[7, 8, 9], [10, 20, 30]])
loss = keras.losses.SparseCategoricalCrossentropy(
    from_logits=True, reduction='none')
mlm_l = loss(tf.reshape(mlm_Y, [-1]),
             tf.reshape(mlm_Y_hat, [-1, vocab_size]))
mlm_l.shape
```

### 下一句预测（Next Sentence Prediction）
:label:`subsec_nsp`

掩码语言建模能够为了表示词而双向编码上下文，但它并不显式地建模文本对之间的逻辑关系。为了帮助理解两条文本序列之间的关系，BERT 在预训练里加入一项二分类（binary classification）任务：*下一句预测*。生成预训练用的句对（sentence pair）时，有一半时间它们确实是前后相接的句子，标签为 "True"；另一半时间，第二句从语料库（corpus）里随机抽取，标签为 "False"。

下面的 `NextSentencePred` 类用一个单隐藏层的多层感知机，预测 BERT 输入序列里的第二句是不是第一句的下一句。由于 Transformer 编码器里的自注意力（self-attention），特殊词元 “&lt;cls&gt;” 的 BERT 表示把输入中的两个句子都编码了进去。因此，这个多层感知机分类器的输出层（`self.output`）以 `X` 为输入，其中 `X` 是多层感知机隐藏层的输出，而该隐藏层的输入是编码后的 “&lt;cls&gt;” 词元。

```{.python .input #bert-next-sentence-prediction-1}
#@tab mxnet
#@save
class NextSentencePred(nn.Block):
    """The next sentence prediction task of BERT."""
    def __init__(self):
        super().__init__()
        self.output = nn.Dense(2)

    def forward(self, X):
        # `X` shape: (batch size, `num_hiddens`)
        return self.output(X)
```

```{.python .input #bert-next-sentence-prediction-1}
#@tab pytorch
#@save
class NextSentencePred(nn.Module):
    """The next sentence prediction task of BERT."""
    def __init__(self, **kwargs):
        super(NextSentencePred, self).__init__(**kwargs)
        self.output = nn.LazyLinear(2)

    def forward(self, X):
        # `X` shape: (batch size, `num_hiddens`)
        return self.output(X)
```

```{.python .input #bert-next-sentence-prediction-1}
#@tab jax
#@save
class NextSentencePred(nnx.Module):
    """The next sentence prediction task of BERT."""
    def __init__(self, num_hiddens, rngs=None):
        rngs = nnx.Rngs(0) if rngs is None else rngs
        self.output = nnx.Linear(num_hiddens, 2, rngs=rngs)

    def __call__(self, X):
        # `X` shape: (batch size, `num_hiddens`)
        return self.output(X)
```

```{.python .input #bert-next-sentence-prediction-1}
#@tab tensorflow
#@save
class NextSentencePred(keras.layers.Layer):
    """The next sentence prediction task of BERT."""
    def __init__(self, **kwargs):
        super(NextSentencePred, self).__init__(**kwargs)
        # `output` is reserved on Keras Layer (a read-only property), so use
        # `dense` for the head.
        self.dense = keras.layers.Dense(2)

    def call(self, X, **kwargs):
        # `X` shape: (batch size, `num_hiddens`)
        return self.dense(X)
```

可以看到，一个 `NextSentencePred` 实例的前向推理，为每条 BERT 输入序列返回一个二分类预测。

```{.python .input #bert-next-sentence-prediction-2}
#@tab mxnet
# Use the `<cls>` token (index 0) as input to NSP
nsp = NextSentencePred()
nsp.initialize()
nsp_Y_hat = nsp(encoded_X[:, 0, :])
nsp_Y_hat.shape
```

```{.python .input #bert-next-sentence-prediction-2}
#@tab pytorch
# Use the `<cls>` token (index 0) as input to NSP
# input_shape for NSP: (batch size, `num_hiddens`)
nsp = NextSentencePred()
nsp_Y_hat = nsp(encoded_X[:, 0, :])
nsp_Y_hat.shape
```

```{.python .input #bert-next-sentence-prediction-2}
#@tab jax
# Use the `<cls>` token (index 0) as input to NSP
# input_shape for NSP: (batch size, `num_hiddens`)
cls_X = encoded_X[:, 0, :]
nsp = NextSentencePred(num_hiddens)
nsp_Y_hat = nsp(cls_X)
nsp_Y_hat.shape
```

```{.python .input #bert-next-sentence-prediction-2}
#@tab tensorflow
# Use the `<cls>` token (index 0) as input to NSP
# input_shape for NSP: (batch size, `num_hiddens`)
nsp = NextSentencePred()
nsp_Y_hat = nsp(encoded_X[:, 0, :])
nsp_Y_hat.shape
```

这 2 个二分类的交叉熵损失同样可以计算。

```{.python .input #bert-next-sentence-prediction-3}
#@tab mxnet
nsp_y = mnp.array([0, 1])
nsp_l = loss(nsp_Y_hat, nsp_y)
nsp_l.shape
```

```{.python .input #bert-next-sentence-prediction-3}
#@tab pytorch
nsp_y = torch.tensor([0, 1])
nsp_l = loss(nsp_Y_hat, nsp_y)
nsp_l.shape
```

```{.python .input #bert-next-sentence-prediction-3}
#@tab jax
nsp_y = jnp.array([0, 1])
nsp_l = optax.softmax_cross_entropy_with_integer_labels(nsp_Y_hat, nsp_y)
nsp_l.shape
```

```{.python .input #bert-next-sentence-prediction-3}
#@tab tensorflow
nsp_y = tf.constant([0, 1])
nsp_l = loss(nsp_y, nsp_Y_hat)
nsp_l.shape
```

值得注意的是，上述两项预训练任务里的全部标签，都可以从预训练语料里直接得到，不需要人工标注。原始的 BERT 在 BookCorpus :cite:`Zhu.Kiros.Zemel.ea.2015` 与英文维基百科（Wikipedia）的拼接语料上做了预训练。这两份文本语料都很大：分别有 8 亿个词和 25 亿个词。

## 合在一起（Putting It All Together）

预训练 BERT 时，最终的损失函数是掩码语言建模与下一句预测这两项损失函数的线性组合（linear combination）。现在可以实例化 `BERTEncoder`、`MaskLM` 和 `NextSentencePred` 这三个类，从而定义 `BERTModel` 类。前向推理返回编码后的 BERT 表示 `encoded_X`、掩码语言建模的预测 `mlm_Y_hat`，以及下一句预测 `nsp_Y_hat`。

```{.python .input #bert-putting-it-all-together}
#@tab mxnet
#@save
class BERTModel(nn.Block):
    """The BERT model."""
    def __init__(self, vocab_size, num_hiddens, ffn_num_hiddens, num_heads,
                 num_blks, dropout, max_len=1000):
        super(BERTModel, self).__init__()
        self.encoder = BERTEncoder(vocab_size, num_hiddens, ffn_num_hiddens,
                                   num_heads, num_blks, dropout, max_len)
        self.hidden = nn.Dense(num_hiddens, activation='tanh')
        self.mlm = MaskLM(vocab_size, num_hiddens)
        self.nsp = NextSentencePred()

    def forward(self, tokens, segments, valid_lens=None, pred_positions=None):
        encoded_X = self.encoder(tokens, segments, valid_lens)
        if pred_positions is not None:
            mlm_Y_hat = self.mlm(encoded_X, pred_positions)
        else:
            mlm_Y_hat = None
        # The hidden layer of the MLP classifier for next sentence prediction.
        # 0 is the index of the '<cls>' token
        nsp_Y_hat = self.nsp(self.hidden(encoded_X[:, 0, :]))
        return encoded_X, mlm_Y_hat, nsp_Y_hat
```

```{.python .input #bert-putting-it-all-together}
#@tab pytorch
#@save
class BERTModel(nn.Module):
    """The BERT model."""
    def __init__(self, vocab_size, num_hiddens, ffn_num_hiddens, 
                 num_heads, num_blks, dropout, max_len=1000):
        super(BERTModel, self).__init__()
        self.encoder = BERTEncoder(vocab_size, num_hiddens, ffn_num_hiddens,
                                   num_heads, num_blks, dropout,
                                   max_len=max_len)
        self.hidden = nn.Sequential(nn.LazyLinear(num_hiddens),
                                    nn.Tanh())
        self.mlm = MaskLM(vocab_size, num_hiddens)
        self.nsp = NextSentencePred()

    def forward(self, tokens, segments, valid_lens=None, pred_positions=None):
        encoded_X = self.encoder(tokens, segments, valid_lens)
        if pred_positions is not None:
            mlm_Y_hat = self.mlm(encoded_X, pred_positions)
        else:
            mlm_Y_hat = None
        # The hidden layer of the MLP classifier for next sentence prediction.
        # 0 is the index of the '<cls>' token
        nsp_Y_hat = self.nsp(self.hidden(encoded_X[:, 0, :]))
        return encoded_X, mlm_Y_hat, nsp_Y_hat
```

```{.python .input #bert-putting-it-all-together}
#@tab jax
#@save
class BERTModel(nnx.Module):
    """The BERT model."""
    def __init__(self, vocab_size, num_hiddens, ffn_num_hiddens,
                 num_heads, num_blks, dropout, max_len=1000, rngs=None):
        rngs = nnx.Rngs(params=0, dropout=1) if rngs is None else rngs
        self.encoder = BERTEncoder(
            vocab_size, num_hiddens, ffn_num_hiddens, num_heads, num_blks,
            dropout, max_len=max_len, rngs=rngs)
        self.hidden = nnx.Linear(num_hiddens, num_hiddens, rngs=rngs)
        self.mlm = MaskLM(vocab_size, num_hiddens, rngs=rngs)
        self.nsp = NextSentencePred(num_hiddens, rngs=rngs)

    def __call__(self, tokens, segments, valid_lens=None, pred_positions=None,
                 training=None):
        encoded_X = self.encoder(tokens, segments, valid_lens)
        if pred_positions is not None:
            mlm_Y_hat = self.mlm(encoded_X, pred_positions)
        else:
            mlm_Y_hat = None
        # The hidden layer of the MLP classifier for next sentence prediction.
        # 0 is the index of the '<cls>' token
        nsp_Y_hat = self.nsp(
            jnp.tanh(self.hidden(encoded_X[:, 0, :])))
        return encoded_X, mlm_Y_hat, nsp_Y_hat
```

```{.python .input #bert-putting-it-all-together}
#@tab tensorflow
#@save
class BERTModel(keras.Model):
    """The BERT model."""
    def __init__(self, vocab_size, num_hiddens, ffn_num_hiddens,
                 num_heads, num_blks, dropout, max_len=1000):
        super(BERTModel, self).__init__()
        self.encoder = BERTEncoder(vocab_size, num_hiddens, ffn_num_hiddens,
                                   num_heads, num_blks, dropout,
                                   max_len=max_len)
        self.hidden = keras.layers.Dense(num_hiddens, activation='tanh')
        self.mlm = MaskLM(vocab_size, num_hiddens)
        self.nsp = NextSentencePred()

    def call(self, tokens, segments, valid_lens=None, pred_positions=None,
             training=False, **kwargs):
        encoded_X = self.encoder(tokens, segments, valid_lens,
                                 training=training)
        if pred_positions is not None:
            mlm_Y_hat = self.mlm(encoded_X, pred_positions)
        else:
            mlm_Y_hat = None
        # The hidden layer of the MLP classifier for next sentence prediction.
        # 0 is the index of the '<cls>' token
        nsp_Y_hat = self.nsp(self.hidden(encoded_X[:, 0, :]))
        return encoded_X, mlm_Y_hat, nsp_Y_hat
```

## 小结

word2vec 和 GloVe 这类词嵌入模型与上下文无关。无论一个词处在什么上下文里（如果有上下文的话），它们都给同一个词分配同一个预训练向量。它们很难处理好自然语言里的一词多义或复杂语义。对 ELMo 和 GPT 这类对上下文敏感的词表示来说，词的表示依赖于它的上下文。ELMo 双向编码上下文，但使用针对任务的架构；为每一个自然语言处理任务都设计专门的架构，实际上并不容易。GPT 与任务无关，但从左到右编码上下文。BERT 把两边的长处合在一起：它双向编码上下文，并且对广泛的自然语言处理任务只需要最小的架构改动。BERT 输入序列的嵌入是词元嵌入、片段嵌入和位置嵌入三者之和。BERT 的预训练由两项任务组成：掩码语言建模和下一句预测。前者能够为了表示词而双向编码上下文，后者则显式地建模文本对之间的逻辑关系。

## 练习

1. 其他条件相同的时候，掩码语言模型达到收敛（convergence）所需的预训练步数，会比从左到右的语言模型更多，还是更少？为什么？
1. 在 BERT 的原始实现里，`BERTEncoder` 里的逐位置前馈网络（positionwise feed-forward network，经由 `d2l.TransformerEncoderBlock`）和 `MaskLM` 里的全连接层（fully connected layer），都用 GELU（Gaussian error linear unit）作为激活函数（activation function） :cite:`Hendrycks.Gimpel.2016`。查一查 GELU 和 ReLU 的差别。
1. `MaskLM` 只在 `pred_positions` 中的位置上应用它的多层感知机。就本节的实例 `encoder` 和 `mlm` 而言，不计注意力得分（score）和归一化（normalization）层，数一数一个 `d2l.TransformerEncoderBlock` 在每个词元上的乘加（multiply-add）次数，以及 `MaskLM` 的多层感知机在每个词元上的乘加次数。若要预测的位置占 15%，与在每一个位置上都应用多层感知机相比，只收集这些位置能省下编码器与 `MaskLM` 合在一起的前向计算中的多大比例？
1. 正文说，GPT 在 "i went to the bank to deposit cash" 和 "i went to the bank to sit down" 里给 "bank" 同一个表示。当 `BERTEncoder` 收到的 `valid_lens` 形状对应批量大小（batch size）与序列长度，且各行是 $1, 2, \ldots, T$ 时，代码不用任何改动就会变成因果（causal）的。于是位置 $t$ 只注意到不超过 $t$ 的那些位置，如同 :numref:`sec_transformer` 里的解码器。
    1. 用你自己的一个小词表，把两个句子里的词映射成索引，用 `get_tokens_and_segments` 构造输入，并用未经训练的 `encoder`、关掉暂退法（dropout），把两者各编码一次：一次把 `valid_lens` 设为 `None`，一次使用因果的 `valid_lens`。
    1. 在每种情况下，报告 "bank" 的两种编码之间的最大绝对差，以及最后一个词的两种编码之间的最大绝对差。
    1. 解释为什么这个结果不依赖于参数取值，因此不需要训练就能核验正文里的说法。
1. 假设我们不去破坏输入，而是训练 `BERTEncoder`，让它根据位置 $t$ 的编码预测每一个输入词元 $x_t$，并阻止每个查询（query）注意到它自己的键（key），使得位置 $t$ 不能通过注意力读到 $x_t$。
    1. 证明：在单独一个 `d2l.TransformerEncoderBlock` 之内，$x_t$ 仍然会到达位置 $t$ 的编码。是哪个部件把它带过去的？
    1. 把那个部件也去掉。证明：有两个块的时候，$x_t$ 会再次到达位置 $t$ 的编码，并给出这条路径。
    1. 解释为什么在输入里用 `<mask>` 替换 $x_t$ 会堵住每一条这样的路径，以及为什么当位置 $t$ 去预测 $x_{t+1}$ 时，GPT 的因果掩码（causal mask）也会把这些路径堵住。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/388)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1490)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1490)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1490)
:end_tab:

<!-- slides -->

::: {.slide title="BERT"}
**BERT**（Devlin et al., 2018）是在巨型语料上预训练的双向 Transformer 编码器，再微调到任意的下游自然语言处理任务。它开启了自然语言处理里“预训练加微调”的时代。
:::

::: {.slide title="谱系（Lineage）"}
- **ELMo**：用的是 LSTM，表示随上下文变化，但架构针对任务。
- **GPT**：用的是 Transformer，单向（unidirectional），只有左侧上下文。
- **BERT**：用的是 Transformer，借助掩码语言模型做到*双向*，并且与任务无关。

![ELMo、GPT 与 BERT。](../img/elmo-gpt-bert.svg){width=82%}
:::

::: {.slide title="准备（Setup）"}
@bert-bert-combining-the-best-of-both-worlds
:::

::: {.slide title="输入表示（Input representation）"}
一条 BERT 输入序列里装了不少东西：

- `<cls>`，加上片段 A 的词元，加上 `<sep>`，加上片段 B 的词元，再加上 `<sep>`。
- 三种相加的嵌入：词元、片段（A 与 B），以及位置。

![词元嵌入、片段嵌入与位置嵌入全部相加。](../img/bert-input.svg){width=72%}

@bert-input-representation-1
:::

::: {.slide title="BERTEncoder"}
在相加之后的嵌入上，叠一个标准的 Transformer 编码器。预训练模型为每个输入位置给出一个隐藏向量：

@bert-input-representation-2
:::

::: {.slide title="编码器的形状检查（Encoder shape check）"}
编码器为每个输入词元发出一个随上下文变化的向量，外加一个经过池化（pooling）的 `<cls>` 向量。两个形状都应当与 `num_hiddens` 一致；对不上，通常是片段嵌入或位置嵌入没有正确地加进去。

@bert-input-representation-3

. . .

@bert-input-representation-4
:::

::: {.slide title="预训练任务一：掩码语言建模（Pretraining task 1: Masked LM）"}
随机掩盖 15% 的输入词元：80% 的时间换成 `<mask>`，10% 换成一个随机词元，10% 保持不变。训练编码器去预测原来的词元。这迫使模型*同时*使用左侧和右侧的上下文。

@bert-masked-language-modeling-1
:::

::: {.slide title="MaskLM 的前向计算（MaskLM forward）"}
收集被掩盖位置上的隐藏状态，经一个多层感知机头投影到词表上的 logit。损失只在这些被选中的位置上计算，而不是在每一个词元上：

@bert-masked-language-modeling-2

. . .

@bert-masked-language-modeling-3
:::

::: {.slide title="预训练任务二：下一句预测（Pretraining task 2: Next Sentence Prediction）"}
这是一项辅助的二分类任务：给定两个片段，它们在语料里是否前后相接？它训练 `<cls>` 词元的表示，使这个表示抓住句对之间的关系（对问答和自然语言推断有用）：

@bert-next-sentence-prediction-1
:::

::: {.slide title="NSP 头（NSP head）"}
在 `<cls>` 的表示上做一个二路分类器：

@bert-next-sentence-prediction-2

. . .

@bert-next-sentence-prediction-3
:::

::: {.slide title="合在一起（Putting it together）"}
编码器、MaskLM 头和 NSP 头共享同一个主干（backbone）。在（被掩盖的词元，NSP 标签）这样的元组上做端到端（end-to-end）的预训练；下游微调时换掉这些头：

@bert-putting-it-all-together
:::

::: {.slide title="回顾（Recap）"}
- BERT 是双向的 Transformer 编码器，用掩码语言建模和下一句预测来预训练。
- 三种相加的嵌入（词元、片段、位置），这就是 BERT 输入的做法。
- 在巨型语料上预训练一次，再在任何分类、标注或问答任务上微调那个头。
- 后继的模型有：RoBERTa（去掉 NSP，并用更多数据）、ELECTRA（被替换词元检测，replaced-token detection）、DeBERTa（解耦注意力，disentangled attention）。它们都是同一套模板上的变体。
:::
