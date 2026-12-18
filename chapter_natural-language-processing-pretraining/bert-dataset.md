# 预训练 BERT 的数据集（The Dataset for Pretraining BERT）
:label:`sec_bert-dataset`

要预训练 :numref:`sec_bert` 里实现的 BERT 模型，需要生成格式合适的数据集（dataset），以便进行两项预训练（pretraining）任务：掩码语言建模（masked language modeling, MLM）和下一句预测（next sentence prediction, NSP）。一方面，原始的 BERT 模型是在 BookCorpus 和英文维基百科（Wikipedia）这两份巨大语料库（corpus）的拼接上预训练的（见 :numref:`subsec_bert_pretraining_tasks`），本书的大多数读者都很难跑起来。另一方面，现成的预训练 BERT 模型未必适合医学这类特定领域（domain）的应用。因此，在定制的数据集上预训练 BERT 渐渐流行起来。为了便于演示 BERT 的预训练，我们使用较小的语料库 WikiText-2 :cite:`Merity.Xiong.Bradbury.ea.2016`。

与 :numref:`sec_word2vec_data` 里用来预训练 word2vec 的 PTB 数据集相比，WikiText-2 (i) 保留了原来的标点（punctuation），因此适合下一句预测；(ii) 保留了原来的大小写（case）和数字；(iii) 规模在两倍以上。

```{.python .input #bert-dataset-the-dataset-for-pretraining-bert-1}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #bert-dataset-the-dataset-for-pretraining-bert-1}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #bert-dataset-the-dataset-for-pretraining-bert-1}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #bert-dataset-the-dataset-for-pretraining-bert-1}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #bert-dataset-the-dataset-for-pretraining-bert-3}
import os
import random
```

在 WikiText-2 数据集里，每一行代表一个段落，任何标点与它前面的词元（token）之间都插入了空格。至少含有两个句子的段落会被保留。为简单起见，切分句子时只用句号作为分隔符（delimiter）。更复杂的句子切分技术，放到本节末尾的练习里讨论。

```{.python .input #bert-dataset-the-dataset-for-pretraining-bert-2}
#@save
WIKITEXT_2_URL = ('https://huggingface.co/datasets/Salesforce/wikitext/'
                  'resolve/main/wikitext-2-v1/train-00000-of-00001.parquet')
WIKITEXT_2_SHA1 = '98ee727e59fcc34fddaadae93e15b1f8ed5561a4'

#@save
def _read_wiki(data_dir=None):
    import contextlib
    import io
    import pandas as pd
    with contextlib.redirect_stdout(io.StringIO()):
        fname = d2l.download(WIKITEXT_2_URL, folder='../data',
                              sha1_hash=WIKITEXT_2_SHA1)
    lines = pd.read_parquet(fname)['text'].tolist()
    # Uppercase letters are converted to lowercase ones
    paragraphs = [line.strip().lower().split(' . ')
                  for line in lines if len(line.split(' . ')) >= 2]
    random.shuffle(paragraphs)
    return paragraphs
```

## 为预训练任务定义辅助函数（Defining Helper Functions for Pretraining Tasks）

下面先实现 BERT 两项预训练任务的辅助函数：下一句预测和掩码语言建模。后面把原始文本语料变换成预训练 BERT 所需的格式时，会调用这些辅助函数。

### 生成下一句预测任务（Generating the Next Sentence Prediction Task）

按照 :numref:`subsec_nsp` 的描述，函数 `_get_next_sentence` 为这项二分类（binary classification）任务生成一个训练样本。

```{.python .input #bert-dataset-generating-the-next-sentence-prediction-task-1}
#@save
def _get_next_sentence(sentence, next_sentence, paragraphs):
    if random.random() < 0.5:
        is_next = True
    else:
        # `paragraphs` is a list of lists of lists
        next_sentence = random.choice(random.choice(paragraphs))
        is_next = False
    return sentence, next_sentence, is_next
```

下面的函数调用 `_get_next_sentence`，从输入的 `paragraph` 生成下一句预测的训练样本。这里 `paragraph` 是句子的列表，每个句子又是词元的列表。参数 `max_len` 指定预训练期间一条 BERT 输入序列（BERT input sequence）的最大长度。

```{.python .input #bert-dataset-generating-the-next-sentence-prediction-task-2}
#@save
def _get_nsp_data_from_paragraph(paragraph, paragraphs, vocab, max_len):
    nsp_data_from_paragraph = []
    for i in range(len(paragraph) - 1):
        tokens_a, tokens_b, is_next = _get_next_sentence(
            paragraph[i], paragraph[i + 1], paragraphs)
        # Consider 1 '<cls>' token and 2 '<sep>' tokens
        if len(tokens_a) + len(tokens_b) + 3 > max_len:
            continue
        tokens, segments = d2l.get_tokens_and_segments(tokens_a, tokens_b)
        nsp_data_from_paragraph.append((tokens, segments, is_next))
    return nsp_data_from_paragraph
```

### 生成掩码语言建模任务（Generating the Masked Language Modeling Task）
:label:`subsec_prepare_mlm_data`

为了从一条 BERT 输入序列生成掩码语言建模任务的训练样本，我们定义下面的函数 `_replace_mlm_tokens`。在它的输入里，`tokens` 是表示一条 BERT 输入序列的词元列表，`candidate_pred_positions` 是这条 BERT 输入序列中的词元索引列表，其中排除了特殊词元（掩码语言建模任务不预测特殊词元），`num_mlm_preds` 表示预测的个数（回想一下，要随机选取 15% 的词元来预测）。按照 :numref:`subsec_mlm` 中掩码语言建模任务的定义，在每个预测位置上，输入可以换成特殊词元 “&lt;mask&gt;”，也可以换成一个随机词元，或者保持不变。最后，函数返回可能经过替换的输入词元、发生预测的词元索引，以及这些预测的标签（label）。

```{.python .input #bert-dataset-generating-the-masked-language-modeling-task-1}
#@save
def _replace_mlm_tokens(tokens, candidate_pred_positions, num_mlm_preds,
                        vocab):
    # For the input of a masked language model, make a new copy of tokens and
    # replace some of them by '<mask>' or random tokens
    mlm_input_tokens = [token for token in tokens]
    pred_positions_and_labels = []
    # Shuffle for getting 15% random tokens for prediction in the masked
    # language modeling task
    random.shuffle(candidate_pred_positions)
    for mlm_pred_position in candidate_pred_positions:
        if len(pred_positions_and_labels) >= num_mlm_preds:
            break
        masked_token = None
        # 80% of the time: replace the word with the '<mask>' token
        if random.random() < 0.8:
            masked_token = '<mask>'
        else:
            # 10% of the time: keep the word unchanged
            if random.random() < 0.5:
                masked_token = tokens[mlm_pred_position]
            # 10% of the time: replace the word with a random word
            else:
                masked_token = random.choice(vocab.idx_to_token)
        mlm_input_tokens[mlm_pred_position] = masked_token
        pred_positions_and_labels.append(
            (mlm_pred_position, tokens[mlm_pred_position]))
    return mlm_input_tokens, pred_positions_and_labels
```

调用上面的函数 `_replace_mlm_tokens`，下面的函数以一条 BERT 输入序列（`tokens`）为输入，返回输入词元的索引（可能经过 :numref:`subsec_mlm` 所说的词元替换）、发生预测的词元索引，以及这些预测的标签索引。

```{.python .input #bert-dataset-generating-the-masked-language-modeling-task-2}
#@save
def _get_mlm_data_from_tokens(tokens, vocab):
    candidate_pred_positions = []
    # `tokens` is a list of strings
    for i, token in enumerate(tokens):
        # Special tokens are not predicted in the masked language modeling
        # task
        if token in ['<cls>', '<sep>']:
            continue
        candidate_pred_positions.append(i)
    # 15% of random tokens are predicted in the masked language modeling task
    num_mlm_preds = max(1, round(len(tokens) * 0.15))
    mlm_input_tokens, pred_positions_and_labels = _replace_mlm_tokens(
        tokens, candidate_pred_positions, num_mlm_preds, vocab)
    pred_positions_and_labels = sorted(pred_positions_and_labels,
                                       key=lambda x: x[0])
    pred_positions = [v[0] for v in pred_positions_and_labels]
    mlm_pred_labels = [v[1] for v in pred_positions_and_labels]
    return vocab[mlm_input_tokens], pred_positions, vocab[mlm_pred_labels]
```

## 把文本变换成预训练数据集（Transforming Text into the Pretraining Dataset）

现在差不多可以为预训练 BERT 定制一个 `Dataset` 类了。在此之前，还需要定义辅助函数 `_pad_bert_inputs`，把特殊词元 “&lt;pad&gt;” 接到输入的末尾。它的参数 `examples` 包含辅助函数 `_get_nsp_data_from_paragraph` 和 `_get_mlm_data_from_tokens` 为两项预训练任务给出的输出。

```{.python .input #bert-dataset-transforming-text-into-the-pretraining-dataset-1}
#@tab mxnet
#@save
def _pad_bert_inputs(examples, max_len, vocab):
    max_num_mlm_preds = round(max_len * 0.15)
    all_token_ids, all_segments, valid_lens,  = [], [], []
    all_pred_positions, all_mlm_weights, all_mlm_labels = [], [], []
    nsp_labels = []
    for (token_ids, pred_positions, mlm_pred_label_ids, segments,
         is_next) in examples:
        all_token_ids.append(mnp.array(token_ids + [vocab['<pad>']] * (
            max_len - len(token_ids)), dtype='int32'))
        all_segments.append(mnp.array(segments + [0] * (
            max_len - len(segments)), dtype='int32'))
        # `valid_lens` excludes count of '<pad>' tokens
        valid_lens.append(mnp.array(len(token_ids), dtype='float32'))
        all_pred_positions.append(mnp.array(pred_positions + [0] * (
            max_num_mlm_preds - len(pred_positions)), dtype='int32'))
        # Predictions of padded tokens will be filtered out in the loss via
        # multiplication of 0 weights
        all_mlm_weights.append(
            mnp.array([1.0] * len(mlm_pred_label_ids) + [0.0] * (
                max_num_mlm_preds - len(pred_positions)), dtype='float32'))
        all_mlm_labels.append(mnp.array(mlm_pred_label_ids + [0] * (
            max_num_mlm_preds - len(mlm_pred_label_ids)), dtype='int32'))
        nsp_labels.append(mnp.array(is_next))
    return (all_token_ids, all_segments, valid_lens, all_pred_positions,
            all_mlm_weights, all_mlm_labels, nsp_labels)
```

```{.python .input #bert-dataset-transforming-text-into-the-pretraining-dataset-1}
#@tab pytorch
#@save
def _pad_bert_inputs(examples, max_len, vocab):
    max_num_mlm_preds = round(max_len * 0.15)
    all_token_ids, all_segments, valid_lens,  = [], [], []
    all_pred_positions, all_mlm_weights, all_mlm_labels = [], [], []
    nsp_labels = []
    for (token_ids, pred_positions, mlm_pred_label_ids, segments,
         is_next) in examples:
        all_token_ids.append(torch.tensor(token_ids + [vocab['<pad>']] * (
            max_len - len(token_ids)), dtype=torch.long))
        all_segments.append(torch.tensor(segments + [0] * (
            max_len - len(segments)), dtype=torch.long))
        # `valid_lens` excludes count of '<pad>' tokens
        valid_lens.append(torch.tensor(len(token_ids), dtype=torch.float32))
        all_pred_positions.append(torch.tensor(pred_positions + [0] * (
            max_num_mlm_preds - len(pred_positions)), dtype=torch.long))
        # Predictions of padded tokens will be filtered out in the loss via
        # multiplication of 0 weights
        all_mlm_weights.append(
            torch.tensor([1.0] * len(mlm_pred_label_ids) + [0.0] * (
                max_num_mlm_preds - len(pred_positions)),
                dtype=torch.float32))
        all_mlm_labels.append(torch.tensor(mlm_pred_label_ids + [0] * (
            max_num_mlm_preds - len(mlm_pred_label_ids)), dtype=torch.long))
        nsp_labels.append(torch.tensor(is_next, dtype=torch.long))
    return (all_token_ids, all_segments, valid_lens, all_pred_positions,
            all_mlm_weights, all_mlm_labels, nsp_labels)
```

```{.python .input #bert-dataset-transforming-text-into-the-pretraining-dataset-1}
#@tab jax
#@save
def _pad_bert_inputs(examples, max_len, vocab):
    max_num_mlm_preds = round(max_len * 0.15)
    all_token_ids, all_segments, valid_lens,  = [], [], []
    all_pred_positions, all_mlm_weights, all_mlm_labels = [], [], []
    nsp_labels = []
    for (token_ids, pred_positions, mlm_pred_label_ids, segments,
         is_next) in examples:
        all_token_ids.append(np.array(token_ids + [vocab['<pad>']] * (
            max_len - len(token_ids)), dtype=np.int32))
        all_segments.append(np.array(segments + [0] * (
            max_len - len(segments)), dtype=np.int32))
        # `valid_lens` excludes count of '<pad>' tokens
        valid_lens.append(np.array(len(token_ids), dtype=np.float32))
        all_pred_positions.append(np.array(pred_positions + [0] * (
            max_num_mlm_preds - len(pred_positions)), dtype=np.int32))
        # Predictions of padded tokens will be filtered out in the loss via
        # multiplication of 0 weights
        all_mlm_weights.append(
            np.array([1.0] * len(mlm_pred_label_ids) + [0.0] * (
                max_num_mlm_preds - len(pred_positions)),
                dtype=np.float32))
        all_mlm_labels.append(np.array(mlm_pred_label_ids + [0] * (
            max_num_mlm_preds - len(mlm_pred_label_ids)), dtype=np.int32))
        nsp_labels.append(np.array(is_next, dtype=np.int32))
    return (all_token_ids, all_segments, valid_lens, all_pred_positions,
            all_mlm_weights, all_mlm_labels, nsp_labels)
```

```{.python .input #bert-dataset-transforming-text-into-the-pretraining-dataset-1}
#@tab tensorflow
#@save
def _pad_bert_inputs(examples, max_len, vocab):
    max_num_mlm_preds = round(max_len * 0.15)
    all_token_ids, all_segments, valid_lens,  = [], [], []
    all_pred_positions, all_mlm_weights, all_mlm_labels = [], [], []
    nsp_labels = []
    for (token_ids, pred_positions, mlm_pred_label_ids, segments,
         is_next) in examples:
        all_token_ids.append(token_ids + [vocab['<pad>']] * (
            max_len - len(token_ids)))
        all_segments.append(segments + [0] * (max_len - len(segments)))
        # `valid_lens` excludes count of '<pad>' tokens
        valid_lens.append(float(len(token_ids)))
        all_pred_positions.append(pred_positions + [0] * (
            max_num_mlm_preds - len(pred_positions)))
        # Predictions of padded tokens will be filtered out in the loss via
        # multiplication of 0 weights
        all_mlm_weights.append(
            [1.0] * len(mlm_pred_label_ids) + [0.0] * (
                max_num_mlm_preds - len(pred_positions)))
        all_mlm_labels.append(mlm_pred_label_ids + [0] * (
            max_num_mlm_preds - len(mlm_pred_label_ids)))
        nsp_labels.append(int(is_next))
    return (all_token_ids, all_segments, valid_lens, all_pred_positions,
            all_mlm_weights, all_mlm_labels, nsp_labels)
```

把生成两项预训练任务的训练样本的辅助函数，和填充（padding）输入的辅助函数合在一起，我们定制下面的 `_WikiTextDataset` 类，作为预训练 BERT 用的 WikiText-2 数据集。实现 `__getitem__` 函数之后，就可以任意访问由 WikiText-2 语料里的一对句子生成的预训练样本，包括掩码语言建模和下一句预测。

原始的 BERT 模型使用 WordPiece 嵌入（embedding），词表（vocabulary）大小为 30000 :cite:`Wu.Schuster.Chen.ea.2016`。WordPiece 的分词（tokenization）方法，是对 :numref:`subsec_Byte_Pair_Encoding` 里原始字节对编码（byte pair encoding, BPE）算法的一点修改。为简单起见，我们用函数 `d2l.tokenize` 来分词。出现少于五次的低频词元会被滤掉。

```{.python .input #bert-dataset-transforming-text-into-the-pretraining-dataset-2}
#@tab mxnet
#@save
class _WikiTextDataset(gluon.data.Dataset):
    def __init__(self, paragraphs, max_len):
        # Input `paragraphs[i]` is a list of sentence strings representing a
        # paragraph; while output `paragraphs[i]` is a list of sentences
        # representing a paragraph, where each sentence is a list of tokens
        paragraphs = [d2l.tokenize(
            paragraph, token='word') for paragraph in paragraphs]
        sentences = [sentence for paragraph in paragraphs
                     for sentence in paragraph]
        self.vocab = d2l.Vocab(sentences, min_freq=5, reserved_tokens=[
            '<pad>', '<mask>', '<cls>', '<sep>'])
        # Get data for the next sentence prediction task
        examples = []
        for paragraph in paragraphs:
            examples.extend(_get_nsp_data_from_paragraph(
                paragraph, paragraphs, self.vocab, max_len))
        # Get data for the masked language model task
        examples = [(_get_mlm_data_from_tokens(tokens, self.vocab)
                      + (segments, is_next))
                     for tokens, segments, is_next in examples]
        # Pad inputs
        (self.all_token_ids, self.all_segments, self.valid_lens,
         self.all_pred_positions, self.all_mlm_weights,
         self.all_mlm_labels, self.nsp_labels) = _pad_bert_inputs(
            examples, max_len, self.vocab)

    def __getitem__(self, idx):
        return (self.all_token_ids[idx], self.all_segments[idx],
                self.valid_lens[idx], self.all_pred_positions[idx],
                self.all_mlm_weights[idx], self.all_mlm_labels[idx],
                self.nsp_labels[idx])

    def __len__(self):
        return len(self.all_token_ids)
```

```{.python .input #bert-dataset-transforming-text-into-the-pretraining-dataset-2}
#@tab pytorch
#@save
class _WikiTextDataset(torch.utils.data.Dataset):
    def __init__(self, paragraphs, max_len):
        # Input `paragraphs[i]` is a list of sentence strings representing a
        # paragraph; while output `paragraphs[i]` is a list of sentences
        # representing a paragraph, where each sentence is a list of tokens
        paragraphs = [d2l.tokenize(
            paragraph, token='word') for paragraph in paragraphs]
        sentences = [sentence for paragraph in paragraphs
                     for sentence in paragraph]
        self.vocab = d2l.Vocab(sentences, min_freq=5, reserved_tokens=[
            '<pad>', '<mask>', '<cls>', '<sep>'])
        # Get data for the next sentence prediction task
        examples = []
        for paragraph in paragraphs:
            examples.extend(_get_nsp_data_from_paragraph(
                paragraph, paragraphs, self.vocab, max_len))
        # Get data for the masked language model task
        examples = [(_get_mlm_data_from_tokens(tokens, self.vocab)
                      + (segments, is_next))
                     for tokens, segments, is_next in examples]
        # Pad inputs
        (self.all_token_ids, self.all_segments, self.valid_lens,
         self.all_pred_positions, self.all_mlm_weights,
         self.all_mlm_labels, self.nsp_labels) = _pad_bert_inputs(
            examples, max_len, self.vocab)

    def __getitem__(self, idx):
        return (self.all_token_ids[idx], self.all_segments[idx],
                self.valid_lens[idx], self.all_pred_positions[idx],
                self.all_mlm_weights[idx], self.all_mlm_labels[idx],
                self.nsp_labels[idx])

    def __len__(self):
        return len(self.all_token_ids)
```

```{.python .input #bert-dataset-transforming-text-into-the-pretraining-dataset-2}
#@tab jax
#@save
class _WikiTextDataset:
    def __init__(self, paragraphs, max_len):
        # Input `paragraphs[i]` is a list of sentence strings representing a
        # paragraph; while output `paragraphs[i]` is a list of sentences
        # representing a paragraph, where each sentence is a list of tokens
        paragraphs = [d2l.tokenize(
            paragraph, token='word') for paragraph in paragraphs]
        sentences = [sentence for paragraph in paragraphs
                     for sentence in paragraph]
        self.vocab = d2l.Vocab(sentences, min_freq=5, reserved_tokens=[
            '<pad>', '<mask>', '<cls>', '<sep>'])
        # Get data for the next sentence prediction task
        examples = []
        for paragraph in paragraphs:
            examples.extend(_get_nsp_data_from_paragraph(
                paragraph, paragraphs, self.vocab, max_len))
        # Get data for the masked language model task
        examples = [(_get_mlm_data_from_tokens(tokens, self.vocab)
                      + (segments, is_next))
                     for tokens, segments, is_next in examples]
        # Pad inputs
        (self.all_token_ids, self.all_segments, self.valid_lens,
         self.all_pred_positions, self.all_mlm_weights,
         self.all_mlm_labels, self.nsp_labels) = _pad_bert_inputs(
            examples, max_len, self.vocab)

    def __getitem__(self, idx):
        return (self.all_token_ids[idx], self.all_segments[idx],
                self.valid_lens[idx], self.all_pred_positions[idx],
                self.all_mlm_weights[idx], self.all_mlm_labels[idx],
                self.nsp_labels[idx])

    def __len__(self):
        return len(self.all_token_ids)
```

```{.python .input #bert-dataset-transforming-text-into-the-pretraining-dataset-2}
#@tab tensorflow
#@save
class _WikiTextDataset:
    def __init__(self, paragraphs, max_len):
        # Input `paragraphs[i]` is a list of sentence strings representing a
        # paragraph; while output `paragraphs[i]` is a list of sentences
        # representing a paragraph, where each sentence is a list of tokens
        paragraphs = [d2l.tokenize(
            paragraph, token='word') for paragraph in paragraphs]
        sentences = [sentence for paragraph in paragraphs
                     for sentence in paragraph]
        self.vocab = d2l.Vocab(sentences, min_freq=5, reserved_tokens=[
            '<pad>', '<mask>', '<cls>', '<sep>'])
        # Get data for the next sentence prediction task
        examples = []
        for paragraph in paragraphs:
            examples.extend(_get_nsp_data_from_paragraph(
                paragraph, paragraphs, self.vocab, max_len))
        # Get data for the masked language model task
        examples = [(_get_mlm_data_from_tokens(tokens, self.vocab)
                      + (segments, is_next))
                     for tokens, segments, is_next in examples]
        # Pad inputs
        (self.all_token_ids, self.all_segments, self.valid_lens,
         self.all_pred_positions, self.all_mlm_weights,
         self.all_mlm_labels, self.nsp_labels) = _pad_bert_inputs(
            examples, max_len, self.vocab)

    def __len__(self):
        return len(self.all_token_ids)
```

借助函数 `_read_wiki` 和类 `_WikiTextDataset`，我们定义下面的 `load_data_wiki`，用来下载 WikiText-2 数据集，并从中生成预训练样本。

```{.python .input #bert-dataset-transforming-text-into-the-pretraining-dataset-3}
#@tab mxnet
#@save
def load_data_wiki(batch_size, max_len):
    """Load the WikiText-2 dataset."""
    num_workers = d2l.get_dataloader_workers()
    paragraphs = _read_wiki()
    train_set = _WikiTextDataset(paragraphs, max_len)
    train_iter = gluon.data.DataLoader(train_set, batch_size, shuffle=True,
                                       num_workers=num_workers)
    return train_iter, train_set.vocab
```

```{.python .input #bert-dataset-transforming-text-into-the-pretraining-dataset-3}
#@tab pytorch
#@save
def load_data_wiki(batch_size, max_len):
    """Load the WikiText-2 dataset."""
    num_workers = d2l.get_dataloader_workers()
    paragraphs = _read_wiki()
    train_set = _WikiTextDataset(paragraphs, max_len)
    train_iter = torch.utils.data.DataLoader(train_set, batch_size,
                                        shuffle=True, num_workers=num_workers)
    return train_iter, train_set.vocab
```

```{.python .input #bert-dataset-transforming-text-into-the-pretraining-dataset-3}
#@tab jax
#@save
def load_data_wiki(batch_size, max_len):
    """Load the WikiText-2 dataset."""
    paragraphs = _read_wiki()
    train_set = _WikiTextDataset(paragraphs, max_len)
    # Create an index array and shuffle it
    indices = list(range(len(train_set)))
    random.shuffle(indices)

    # Return a callable so each call yields a fresh iterator (one-shot
    # generators can't be re-entered for multi-epoch training).
    def data_iter():
        for i in range(0, len(indices), batch_size):
            batch_indices = indices[i:i + batch_size]
            if len(batch_indices) < batch_size:
                continue
            batch = [train_set[idx] for idx in batch_indices]
            # Stack on the host, then copy each field to the device once
            yield tuple(jnp.asarray(np.stack([b[k] for b in batch]))
                        for k in range(7))
    return data_iter, train_set.vocab
```

```{.python .input #bert-dataset-transforming-text-into-the-pretraining-dataset-3}
#@tab tensorflow
#@save
def load_data_wiki(batch_size, max_len):
    """Load the WikiText-2 dataset."""
    paragraphs = _read_wiki()
    train_set = _WikiTextDataset(paragraphs, max_len)
    AUTOTUNE = tf.data.AUTOTUNE
    train_iter = tf.data.Dataset.from_tensor_slices((
        tf.constant(train_set.all_token_ids, dtype=tf.int32),
        tf.constant(train_set.all_segments, dtype=tf.int32),
        tf.constant(train_set.valid_lens, dtype=tf.float32),
        tf.constant(train_set.all_pred_positions, dtype=tf.int32),
        tf.constant(train_set.all_mlm_weights, dtype=tf.float32),
        tf.constant(train_set.all_mlm_labels, dtype=tf.int32),
        tf.constant(train_set.nsp_labels, dtype=tf.int32),
    )).shuffle(buffer_size=10000).batch(batch_size).prefetch(AUTOTUNE)
    return train_iter, train_set.vocab
```

把批量大小（batch size）设为 512，把一条 BERT 输入序列的最大长度设为 64，我们打印出一个小批量（minibatch）BERT 预训练样本的形状。注意，在每条 BERT 输入序列里，有 $10$（即 $64 \times 0.15$）个位置用于掩码语言建模任务的预测。

```{.python .input #bert-dataset-transforming-text-into-the-pretraining-dataset-4}
#@tab mxnet, pytorch, tensorflow
batch_size, max_len = 512, 64
train_iter, vocab = load_data_wiki(batch_size, max_len)

for (tokens_X, segments_X, valid_lens_x, pred_positions_X, mlm_weights_X,
     mlm_Y, nsp_y) in train_iter:
    print(tokens_X.shape, segments_X.shape, valid_lens_x.shape)
    print(pred_positions_X.shape, mlm_weights_X.shape, mlm_Y.shape,
          nsp_y.shape)
    break
```

```{.python .input #bert-dataset-transforming-text-into-the-pretraining-dataset-4}
#@tab jax
batch_size, max_len = 512, 64
# train_iter is a callable returning a fresh iterator on each call.
train_iter, vocab = load_data_wiki(batch_size, max_len)

for (tokens_X, segments_X, valid_lens_x, pred_positions_X, mlm_weights_X,
     mlm_Y, nsp_y) in train_iter():
    print(tokens_X.shape, segments_X.shape, valid_lens_x.shape)
    print(pred_positions_X.shape, mlm_weights_X.shape, mlm_Y.shape,
          nsp_y.shape)
    break
```

最后看一看词表大小。即使滤掉了低频词元，它仍然是 PTB 数据集词表的两倍以上。

```{.python .input #bert-dataset-transforming-text-into-the-pretraining-dataset-5}
len(vocab)
```

## 小结

与 PTB 数据集相比，WikiText-2 数据集保留了原来的标点、大小写和数字，规模也在两倍以上。由 WikiText-2 语料里的一对句子生成的预训练样本，包括掩码语言建模和下一句预测，都可以任意访问。

## 练习

1. 为简单起见，切分句子时只用句号作为唯一的分隔符。试一试其他的句子切分技术，例如 spaCy 和 NLTK。以 NLTK 为例，需要先安装 NLTK：`pip install nltk`。在代码里先 `import nltk`。然后下载 Punkt 句子分词器（sentence tokenizer）：`nltk.download('punkt')`。要切分 `sentences = 'This is great ! Why not ?'` 这样的句子，调用 `nltk.tokenize.sent_tokenize(sentences)` 会返回含有两个句子字符串的列表：`['This is great !', 'Why not ?']`。
1. 若完全不滤掉低频词元，词表有多大？
1. 当一个句对的 BERT 输入序列会长过 `max_len` 个词元时，`_get_nsp_data_from_paragraph` 丢掉这个句对，而不是把它截断。
    1. 对 `max_len` = 64，计算被丢掉的候选句对所占的比例，以及这些被丢掉的句对含有全部词元中的多大比例。再对 `max_len` = 128 重复一次。
    1. 哪些句子在得到的预训练数据里代表性不足（underrepresented）？修改这个函数，从较长的那个句子的末尾删掉词元，直到这个句对装得下，并报告 `max_len` = 64 时的样本个数。
1. 每条 BERT 输入序列都被填充到 `max_len` = 64 个词元，每个样本都备有 10 个掩码语言建模预测。
    1. 由 `_WikiTextDataset` 的列表 `valid_lens` 和 `all_mlm_weights`，计算由 `<pad>` 占据的词元位置所占比例，以及权重为零的预测槽位所占比例。
    1. 在 $n$ 个位置上的自注意力（self-attention）要计算 $n^2$ 个注意力得分（score）。估计其中涉及填充位置的注意力得分所占比例。
    1. 按长度把样本排序，分成大小为 512 的小批量，每个小批量只填充到其中最长的那条序列。计算在这种方案里，涉及填充位置的注意力得分所占比例。
1. `_get_next_sentence` 抽取负样本的第二句时，先均匀随机地选择一个段落，再在该段落里均匀随机地选择一个句子。
    1. 语料里有 $P$ 个段落时，抽到某个含 $n$ 个句子的段落里一个给定句子的概率是多少？与在语料的全部句子里均匀抽取相比，结果如何？
    1. 由 `paragraphs` 计算：正样本和负样本的第二句所来自的那个段落，平均各有多少个句子。
    1. 负样本的两个句子几乎总是来自不同的文章（article）。解释分类器（classifier）这时可以怎样不去检查第二句是否紧跟第一句，就把下一句预测做出来，并提出能够去掉这条捷径（shortcut）的负样本。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/389)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1496)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1496)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1496)
:end_tab:

<!-- slides -->

::: {.slide title="BERT 的预训练数据（BERT Pretraining Data）"}
上一组幻灯片规定了 BERT 的*模型*。这一组规定*数据*：怎样把原始文本变成预训练循环所期望的元组（tuple），也就是被掩盖的词元、NSP 标签、片段编号和有效长度（valid length）。

我们使用 **WikiText-2**，一份小而可读的维基百科子集。真正的 BERT 在 BookCorpus 加英文维基百科上预训练（大约 33 亿个词元）；做法相同，只是规模更大。
:::

::: {.slide title="读取 WikiText-2（Read WikiText-2）"}
WikiText-2 保留标点、大小写和数字。加载器把段落作为句子列表返回，于是下一句预测可以抽取相邻的句对（sentence pair），也可以抽取随机的句对：

@bert-dataset-the-dataset-for-pretraining-bert-1

. . .

@bert-dataset-the-dataset-for-pretraining-bert-2
:::

::: {.slide title="生成 NSP 样本（Generating NSP examples）"}
对每个句子，以概率 0.5 把它和*下一*句配对（`is_next=1`）；否则和一句*随机*的句子配对（`is_next=0`）：

@bert-dataset-generating-the-next-sentence-prediction-task-1

. . .

@bert-dataset-generating-the-next-sentence-prediction-task-2
:::

::: {.slide title="生成掩码语言建模的标签（Generating Masked LM labels）"}
选出 15% 的词元位置。对这些位置：

- 80%：换成 `<mask>`。
- 10%：换成一个随机词元。
- 10%：保留原来的词元，于是模型无法分辨哪个位置被选来做预测。

@bert-dataset-generating-the-masked-language-modeling-task-1

. . .

@bert-dataset-generating-the-masked-language-modeling-task-2
:::

::: {.slide title="填充（Padding）"}
填充到该批量的最大长度；用 `valid_lens` 做跟踪，以便施加注意力掩码（mask）；掩码语言建模的标签用零来填充，使损失（loss）忽略它们：

@bert-dataset-transforming-text-into-the-pretraining-dataset-1
:::

::: {.slide title="定制的 Dataset 类（Custom Dataset class）"}
把逐个样本的生成器包进 `__getitem__` 接口。这是 PyTorch 以及各个框架（framework）里的标准写法：

@bert-dataset-transforming-text-into-the-pretraining-dataset-2
:::

::: {.slide title="加载器工厂（Loader factory）"}
下载语料，然后分词，再生成下一句预测与掩码语言建模的句对，最后做成数据加载器（data loader）：

@bert-dataset-transforming-text-into-the-pretraining-dataset-3
:::

::: {.slide title="查看一个小批量（Inspect a minibatch）"}
核对这些张量（tensor）的形状：`tokens`、`segments`、`valid_lens`、`pred_positions`、`mlm_weights`、`mlm_labels`、`nsp_labels`。`mlm_weights` 标出哪些被填充的预测槽位应当计入掩码语言建模的损失：

@bert-dataset-transforming-text-into-the-pretraining-dataset-4

. . .

@bert-dataset-transforming-text-into-the-pretraining-dataset-5
:::

::: {.slide title="回顾（Recap）"}
- 一个 BERT 小批量带有七个张量：词元、片段、`valid_lens`、被掩盖的位置、掩码语言建模的权重、掩码语言建模的标签，以及 NSP 标签。
- 掩盖 15% 的词元，再按 80/10/10 划分，这是原始的做法。现代的变体（RoBERTa）去掉下一句预测，提高掩码比例，并且每一轮（epoch）都做动态掩码。
- 真正地预训练 BERT 需要 16 个以上的 TPU 日或 GPU 日；WikiText-2 上的演示小到可以拿来试手。
:::
