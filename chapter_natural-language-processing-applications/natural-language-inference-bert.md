# 自然语言推断：微调 BERT（Natural Language Inference: Fine-Tuning BERT）
:label:`sec_natural-language-inference-bert`

在本章前面几节里，我们为自然语言推断（natural language inference）设计了一个基于注意力（attention）的架构（:numref:`sec_natural-language-inference-attention`），任务数据是 :numref:`sec_natural-language-inference-and-dataset` 里的斯坦福自然语言推断（Stanford Natural Language Inference, SNLI）数据集。现在我们改用微调 BERT 来重新做这个任务。如 :numref:`sec_finetuning-bert` 所讨论的，自然语言推断是序列级（sequence-level）的文本对分类（text pair classification）问题，微调 BERT 只需要再加一个基于多层感知机（multilayer perceptron, MLP）的架构，如 :numref:`fig_nlp-map-nli-bert` 所示。

![本节把预训练的 BERT 送进基于多层感知机的架构，用于自然语言推断。](../img/nlp-map-nli-bert.svg)
:label:`fig_nlp-map-nli-bert`

本节将下载一个预训练（pretrained）的小型 BERT，再在 SNLI 数据集上把它微调到自然语言推断。

```{.python .input #natural-language-inference-bert-natural-language-inference-fine-tuning-bert}
#@tab mxnet
import math
import numpy as np
from mxnet import autograd, gluon, init, np as mnp, npx
from mxnet.gluon import nn
from d2l import mxnet as d2l
npx.set_np()
```

```{.python .input #natural-language-inference-bert-natural-language-inference-fine-tuning-bert}
#@tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #natural-language-inference-bert-natural-language-inference-fine-tuning-bert}
#@tab jax
import math
import numpy as np
import jax
from jax import numpy as jnp
from flax import nnx
import optax
from d2l import jax as d2l
```

```{.python .input #natural-language-inference-bert-natural-language-inference-fine-tuning-bert}
#@tab tensorflow
import math
import numpy as np
import tensorflow as tf
from d2l import tensorflow as d2l
```

```{.python .input #natural-language-inference-bert-natural-language-inference-fine-tuning-bert-1}
#@tab mxnet, pytorch
import json
import multiprocessing
import os
```

```{.python .input #natural-language-inference-bert-natural-language-inference-fine-tuning-bert-1}
#@tab jax
import json
import os
```

```{.python .input #natural-language-inference-bert-natural-language-inference-fine-tuning-bert-1}
#@tab tensorflow
import json
import keras
import multiprocessing
import os
```

## 加载预训练的 BERT（Loading Pretrained BERT）

我们在 :numref:`sec_bert-dataset` 和 :numref:`sec_bert-pretraining` 中说明了如何在 WikiText-2 数据集上预训练 BERT（请注意，原始的 BERT 模型是在大得多的语料库（corpus）上预训练的）。如 :numref:`sec_bert-pretraining` 所讨论的，原始 BERT 模型有数亿个参数（parameter）。下面提供两个预训练好的 BERT：“bert.base” 与原始的 BERT base 大小大致相当，微调它需要大量计算资源；“bert.small” 则是便于演示的小版本。

```{.python .input #natural-language-inference-bert-loading-pretrained-bert-1}
#@tab mxnet
d2l.DATA_HUB['bert.base'] = (d2l.DATA_URL + 'bert.base.zip',
                             '7b3820b35da691042e5d34c0971ac3edbd80d3f4')
d2l.DATA_HUB['bert.small'] = (d2l.DATA_URL + 'bert.small.zip',
                              'a4e718a47137ccd1809c9107ab4f5edd317bae2c')
```

```{.python .input #natural-language-inference-bert-loading-pretrained-bert-1}
#@tab pytorch
d2l.DATA_HUB['bert.base'] = (d2l.DATA_URL + 'bert.base.torch.zip',
                             '225d66f04cae318b841a13d32af3acc165f253ac')
d2l.DATA_HUB['bert.small'] = (d2l.DATA_URL + 'bert.small.torch.zip',
                              'c72329e68a732bef0452e4b96a1c341c8910f81f')
```

```{.python .input #natural-language-inference-bert-loading-pretrained-bert-1}
#@tab jax, tensorflow
d2l.DATA_HUB['bert.base'] = (d2l.DATA_URL + 'bert.base.torch.zip',
                             '225d66f04cae318b841a13d32af3acc165f253ac')
d2l.DATA_HUB['bert.small'] = (d2l.DATA_URL + 'bert.small.torch.zip',
                              'c72329e68a732bef0452e4b96a1c341c8910f81f')

def _load_torch_state_dict(path):
    """Load a PyTorch state-dict file as {str: numpy.ndarray} without torch.

    Works for files saved with ``torch.save(model.state_dict(), path)``
    using pickle protocol 2 (the default for PyTorch <= 2.x CPU tensors).
    """
    import pickle, struct, io
    from collections import OrderedDict

    dtype_info = {
        'FloatStorage': (np.float32, 4), 'HalfStorage': (np.float16, 2),
        'LongStorage': (np.int64, 8),    'IntStorage': (np.int32, 4),
        'DoubleStorage': (np.float64, 8),
    }

    class _StorageRef:
        __slots__ = ('dtype_name', 'key', 'location', 'size')
        def __init__(self, dtype_name, key, location, size):
            self.dtype_name = dtype_name; self.key = key
            self.location = location; self.size = size

    class _TensorRef:
        __slots__ = ('storage', 'offset', 'size', 'stride')
        def __init__(self, storage, offset, size, stride):
            self.storage = storage; self.offset = offset
            self.size = tuple(size); self.stride = tuple(stride)

    class _StorageType:
        __slots__ = ('name',)
        def __init__(self, name): self.name = name
        def __call__(self, _): return self

    class _Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if module == 'collections' and name == 'OrderedDict':
                return OrderedDict
            if module == 'torch._utils' and name == '_rebuild_tensor_v2':
                return (lambda s, o, sz, st, *a, **k:
                        _TensorRef(s, o, sz, st))
            if module == 'torch' and name in dtype_info:
                return _StorageType(name)
            return super().find_class(module, name)
        def persistent_load(self, saved_id):
            if isinstance(saved_id, tuple) and saved_id[0] == 'storage':
                st = saved_id[1]
                return _StorageRef(
                    st.name if isinstance(st, _StorageType) else 'FloatStorage',
                    saved_id[2], saved_id[3], saved_id[4])
            raise RuntimeError(f'Unknown persistent id: {saved_id}')

    with open(path, 'rb') as f:
        content = f.read()

    buf = io.BytesIO(content)
    for _ in range(3):                     # skip magic, proto, sysinfo
        _Unpickler(buf).load()
    data = _Unpickler(buf).load()          # OrderedDict of _TensorRef
    storage_keys = _Unpickler(buf).load()  # list of storage keys
    pos = buf.tell()

    key_dtype = {}
    for tref in data.values():
        if isinstance(tref, _TensorRef):
            key_dtype[tref.storage.key] = tref.storage.dtype_name

    storages = {}
    for key in storage_keys:
        dname = key_dtype.get(key, 'FloatStorage')
        np_dt, esz = dtype_info[dname]
        n = struct.unpack('<Q', content[pos:pos+8])[0]; pos += 8
        storages[key] = np.frombuffer(content, np_dt, count=n, offset=pos)
        pos += n * esz

    result = OrderedDict()
    for name, tref in data.items():
        if isinstance(tref, _TensorRef):
            s = storages[tref.storage.key]
            ne = 1
            for d in tref.size:
                ne *= d
            result[name] = s[tref.offset:tref.offset+ne].reshape(
                tref.size).copy()
    return result
```

两个预训练好的 BERT 都包含一个 “vocab.json” 文件，用来定义词表（vocabulary），以及一个存放预训练参数的 “pretrained.params” 文件。我们实现下面的 `load_pretrained_model` 函数，用来加载预训练的 BERT 参数。

```{.python .input #natural-language-inference-bert-loading-pretrained-bert-2}
#@tab mxnet
def load_pretrained_model(pretrained_model, num_hiddens, ffn_num_hiddens,
                          num_heads, num_blks, dropout, max_len, devices):
    data_dir = d2l.download_extract(pretrained_model)
    # Define an empty vocabulary to load the predefined vocabulary
    vocab = d2l.Vocab()
    vocab.idx_to_token = json.load(open(os.path.join(data_dir, 'vocab.json')))
    vocab.token_to_idx = {token: idx for idx, token in enumerate(
        vocab.idx_to_token)}
    bert = d2l.BERTModel(len(vocab), num_hiddens, ffn_num_hiddens, num_heads, 
                         num_blks, dropout, max_len)
    # Load pretrained BERT parameters
    bert.load_parameters(os.path.join(data_dir, 'pretrained.params'),
                         device=devices)
    return bert, vocab
```

```{.python .input #natural-language-inference-bert-loading-pretrained-bert-2}
#@tab pytorch
def load_pretrained_model(pretrained_model, num_hiddens, ffn_num_hiddens,
                          num_heads, num_blks, dropout, max_len, devices):
    data_dir = d2l.download_extract(pretrained_model)
    # Define an empty vocabulary to load the predefined vocabulary
    vocab = d2l.Vocab()
    vocab.idx_to_token = json.load(open(os.path.join(data_dir, 'vocab.json')))
    vocab.token_to_idx = {token: idx for idx, token in enumerate(
        vocab.idx_to_token)}
    bert = d2l.BERTModel(
        len(vocab), num_hiddens, ffn_num_hiddens=ffn_num_hiddens,
        num_heads=num_heads, num_blks=num_blks, dropout=dropout,
        max_len=max_len)
    # Load pretrained BERT parameters
    bert.load_state_dict(torch.load(os.path.join(data_dir,
                                                 'pretrained.params')))
    return bert, vocab
```

```{.python .input #natural-language-inference-bert-loading-pretrained-bert-2}
#@tab jax
def load_pretrained_model(pretrained_model, num_hiddens, ffn_num_hiddens,
                          num_heads, num_blks, dropout, max_len, devices):
    data_dir = d2l.download_extract(pretrained_model)
    # Define an empty vocabulary to load the predefined vocabulary
    vocab = d2l.Vocab()
    vocab.idx_to_token = json.load(open(os.path.join(data_dir, 'vocab.json')))
    vocab.token_to_idx = {token: idx for idx, token in enumerate(
        vocab.idx_to_token)}
    bert = d2l.BERTModel(
        len(vocab), num_hiddens, ffn_num_hiddens=ffn_num_hiddens,
        num_heads=num_heads, num_blks=num_blks, dropout=dropout,
        max_len=max_len)
    # Load pretrained PyTorch BERT parameters (as NumPy) into the NNX graph.
    pt_state_dict = _load_torch_state_dict(
        os.path.join(data_dir, 'pretrained.params'))
    _load_torch_into_nnx_bert(bert, pt_state_dict)
    return bert, vocab

def _load_torch_into_nnx_bert(bert, pt_state_dict):
    """Load a PyTorch BERT state dict into an NNX model."""
    p = pt_state_dict
    # Encoder: token, segment, position embeddings
    enc = bert.encoder
    enc.token_embedding.embedding[...] = jnp.array(
        p['encoder.token_embedding.weight'])
    enc.segment_embedding.embedding[...] = jnp.array(
        p['encoder.segment_embedding.weight'])
    enc.pos_embedding[...] = jnp.array(p['encoder.pos_embedding'])
    # Transformer encoder blocks
    for i, blk in enumerate(enc.blks):
        prefix = f'encoder.blks.{i}'
        # Multi-head attention
        attn = blk.attention
        for name in ['W_q', 'W_k', 'W_v', 'W_o']:
            linear = getattr(attn, name)
            linear.kernel[...] = jnp.array(
                p[f'{prefix}.attention.{name}.weight'].T)
            linear.bias[...] = jnp.array(
                p[f'{prefix}.attention.{name}.bias'])
        # Addnorm layers (LayerNorm)
        for ln_name in ['addnorm1', 'addnorm2']:
            ln = getattr(blk, ln_name).ln
            ln.scale[...] = jnp.array(p[f'{prefix}.{ln_name}.ln.weight'])
            ln.bias[...] = jnp.array(p[f'{prefix}.{ln_name}.ln.bias'])
        # FFN
        ffn = blk.ffn
        ffn.dense1.kernel[...] = jnp.array(
            p[f'{prefix}.ffn.dense1.weight'].T)
        ffn.dense1.bias[...] = jnp.array(p[f'{prefix}.ffn.dense1.bias'])
        ffn.dense2.kernel[...] = jnp.array(
            p[f'{prefix}.ffn.dense2.weight'].T)
        ffn.dense2.bias[...] = jnp.array(p[f'{prefix}.ffn.dense2.bias'])
    # Hidden (tanh) layer
    bert.hidden.kernel[...] = jnp.array(p['hidden.0.weight'].T)
    bert.hidden.bias[...] = jnp.array(p['hidden.0.bias'])
```

```{.python .input #natural-language-inference-bert-loading-pretrained-bert-2}
#@tab tensorflow
def load_pretrained_model(pretrained_model, num_hiddens, ffn_num_hiddens,
                          num_heads, num_blks, dropout, max_len, devices):
    data_dir = d2l.download_extract(pretrained_model)
    # Define an empty vocabulary to load the predefined vocabulary
    vocab = d2l.Vocab()
    vocab.idx_to_token = json.load(open(os.path.join(data_dir, 'vocab.json')))
    vocab.token_to_idx = {token: idx for idx, token in enumerate(
        vocab.idx_to_token)}
    bert = d2l.BERTModel(
        len(vocab), num_hiddens, ffn_num_hiddens=ffn_num_hiddens,
        num_heads=num_heads, num_blks=num_blks, dropout=dropout,
        max_len=max_len)
    # Warm up model weights with a dummy forward pass
    dummy_tokens = tf.ones((2, max_len), dtype=tf.int32)
    dummy_segments = tf.zeros((2, max_len), dtype=tf.int32)
    dummy_valid_lens = tf.cast(
        tf.fill((2,), max_len), dtype=tf.float32)
    bert(dummy_tokens, dummy_segments, dummy_valid_lens, training=False)
    # Load pretrained PyTorch parameters as numpy arrays via the shared
    # checkpoint reader defined in the previous cell.
    pt = _load_torch_state_dict(
        os.path.join(data_dir, 'pretrained.params'))
    # Assign pretrained weights to the Keras BERTModel
    enc = bert.encoder
    enc.token_embedding.embeddings.assign(pt['encoder.token_embedding.weight'])
    enc.segment_embedding.embeddings.assign(
        pt['encoder.segment_embedding.weight'])
    enc.pos_embedding.assign(pt['encoder.pos_embedding'])
    for i in range(num_blks):
        blk = enc.blks[i]
        prefix = f'encoder.blks.{i}'
        for attr, name in [('W_q', 'W_q'), ('W_k', 'W_k'),
                           ('W_v', 'W_v'), ('W_o', 'W_o')]:
            w = getattr(blk.attention, attr)
            w.kernel.assign(pt[f'{prefix}.attention.{name}.weight'].T)
            w.bias.assign(pt[f'{prefix}.attention.{name}.bias'])
        blk.addnorm1.ln.gamma.assign(pt[f'{prefix}.addnorm1.ln.weight'])
        blk.addnorm1.ln.beta.assign(pt[f'{prefix}.addnorm1.ln.bias'])
        blk.addnorm2.ln.gamma.assign(pt[f'{prefix}.addnorm2.ln.weight'])
        blk.addnorm2.ln.beta.assign(pt[f'{prefix}.addnorm2.ln.bias'])
        blk.ffn.dense1.kernel.assign(pt[f'{prefix}.ffn.dense1.weight'].T)
        blk.ffn.dense1.bias.assign(pt[f'{prefix}.ffn.dense1.bias'])
        blk.ffn.dense2.kernel.assign(pt[f'{prefix}.ffn.dense2.weight'].T)
        blk.ffn.dense2.bias.assign(pt[f'{prefix}.ffn.dense2.bias'])
    bert.hidden.kernel.assign(pt['hidden.0.weight'].T)
    bert.hidden.bias.assign(pt['hidden.0.bias'])
    return bert, vocab
```

为了便于在大多数机器上演示，本节加载并微调预训练 BERT 的小版本（“bert.small”）。练习中会说明怎样微调大得多的 “bert.base”，从而把测试准确率（accuracy）明显提高。

```{.python .input #natural-language-inference-bert-loading-pretrained-bert-3}
#@tab mxnet, pytorch
devices = d2l.try_all_gpus()
bert, vocab = load_pretrained_model(
    'bert.small', num_hiddens=256, ffn_num_hiddens=512, num_heads=4,
    num_blks=2, dropout=0.1, max_len=512, devices=devices)
```

```{.python .input #natural-language-inference-bert-loading-pretrained-bert-3}
#@tab jax
devices = d2l.try_all_gpus()
bert, vocab = load_pretrained_model(
    'bert.small', num_hiddens=256, ffn_num_hiddens=512, num_heads=4,
    num_blks=2, dropout=0.1, max_len=512, devices=devices)
```

```{.python .input #natural-language-inference-bert-loading-pretrained-bert-3}
#@tab tensorflow
devices = d2l.try_all_gpus()
bert, vocab = load_pretrained_model(
    'bert.small', num_hiddens=256, ffn_num_hiddens=512, num_heads=4,
    num_blks=2, dropout=0.1, max_len=512, devices=devices)
```

## 微调 BERT 所用的数据集（The Dataset for Fine-Tuning BERT）

针对在 SNLI 上做自然语言推断这一下游（downstream）任务，我们定义数据集类 `SNLIBERTDataset`。每个样本里，前提（premise）和假设（hypothesis）组成一对文本序列（text sequence），并按 :numref:`fig_bert-two-seqs` 打包成一条 BERT 输入序列。回忆 :numref:`subsec_bert_input_rep`：片段编号（segment ID）用来在一条 BERT 输入序列里区分前提和假设。BERT 输入序列有预先定好的最大长度 `max_len`。输入的文本对里，较长的那一条会不断删去最后一个词元（token），直到两条文本再加上 “&lt;cls&gt;” 和两个 “&lt;sep&gt;” 仍不超过 `max_len`。为了加快生成供 BERT 微调使用的 SNLI 样本，MXNet、PyTorch 和 TensorFlow 用 4 个工作进程并行生成训练或测试样本。JAX 里的这段词元处理足够轻，改为列表推导，省去多进程的启动和序列化。

```{.python .input #natural-language-inference-bert-the-dataset-for-fine-tuning-bert-1}
#@tab mxnet
class SNLIBERTDataset(gluon.data.Dataset):
    def __init__(self, dataset, max_len, vocab=None):
        all_premise_hypothesis_tokens = [[
            p_tokens, h_tokens] for p_tokens, h_tokens in zip(
            *[d2l.tokenize([s.lower() for s in sentences])
              for sentences in dataset[:2]])]
        
        self.labels = mnp.array(dataset[2])
        self.vocab = vocab
        self.max_len = max_len
        (self.all_token_ids, self.all_segments,
         self.valid_lens) = self._preprocess(all_premise_hypothesis_tokens)
        print('read ' + str(len(self.all_token_ids)) + ' examples')

    def _preprocess(self, all_premise_hypothesis_tokens):
        with multiprocessing.Pool(4) as pool:  # Use 4 worker processes
            out = pool.map(self._mp_worker, all_premise_hypothesis_tokens)
        all_token_ids = [
            token_ids for token_ids, segments, valid_len in out]
        all_segments = [segments for token_ids, segments, valid_len in out]
        valid_lens = [valid_len for token_ids, segments, valid_len in out]
        return (mnp.array(all_token_ids, dtype='int32'),
                mnp.array(all_segments, dtype='int32'), 
                mnp.array(valid_lens))

    def _mp_worker(self, premise_hypothesis_tokens):
        p_tokens, h_tokens = premise_hypothesis_tokens
        self._truncate_pair_of_tokens(p_tokens, h_tokens)
        tokens, segments = d2l.get_tokens_and_segments(p_tokens, h_tokens)
        token_ids = self.vocab[tokens] + [self.vocab['<pad>']] \
                             * (self.max_len - len(tokens))
        segments = segments + [0] * (self.max_len - len(segments))
        valid_len = len(tokens)
        return token_ids, segments, valid_len

    def _truncate_pair_of_tokens(self, p_tokens, h_tokens):
        # Reserve slots for '<cls>', '<sep>', and '<sep>' tokens for the BERT
        # input
        while len(p_tokens) + len(h_tokens) > self.max_len - 3:
            if len(p_tokens) > len(h_tokens):
                p_tokens.pop()
            else:
                h_tokens.pop()

    def __getitem__(self, idx):
        return (self.all_token_ids[idx], self.all_segments[idx],
                self.valid_lens[idx]), self.labels[idx]

    def __len__(self):
        return len(self.all_token_ids)
```

```{.python .input #natural-language-inference-bert-the-dataset-for-fine-tuning-bert-1}
#@tab pytorch
class SNLIBERTDataset(torch.utils.data.Dataset):
    def __init__(self, dataset, max_len, vocab=None):
        all_premise_hypothesis_tokens = [[
            p_tokens, h_tokens] for p_tokens, h_tokens in zip(
            *[d2l.tokenize([s.lower() for s in sentences])
              for sentences in dataset[:2]])]
        
        self.labels = torch.tensor(dataset[2])
        self.vocab = vocab
        self.max_len = max_len
        (self.all_token_ids, self.all_segments,
         self.valid_lens) = self._preprocess(all_premise_hypothesis_tokens)
        print('read ' + str(len(self.all_token_ids)) + ' examples')

    def _preprocess(self, all_premise_hypothesis_tokens):
        with multiprocessing.Pool(4) as pool:  # Use 4 worker processes
            out = pool.map(self._mp_worker, all_premise_hypothesis_tokens)
        all_token_ids = [
            token_ids for token_ids, segments, valid_len in out]
        all_segments = [segments for token_ids, segments, valid_len in out]
        valid_lens = [valid_len for token_ids, segments, valid_len in out]
        return (torch.tensor(all_token_ids, dtype=torch.long),
                torch.tensor(all_segments, dtype=torch.long), 
                torch.tensor(valid_lens))

    def _mp_worker(self, premise_hypothesis_tokens):
        p_tokens, h_tokens = premise_hypothesis_tokens
        self._truncate_pair_of_tokens(p_tokens, h_tokens)
        tokens, segments = d2l.get_tokens_and_segments(p_tokens, h_tokens)
        token_ids = self.vocab[tokens] + [self.vocab['<pad>']] \
                             * (self.max_len - len(tokens))
        segments = segments + [0] * (self.max_len - len(segments))
        valid_len = len(tokens)
        return token_ids, segments, valid_len

    def _truncate_pair_of_tokens(self, p_tokens, h_tokens):
        # Reserve slots for '<cls>', '<sep>', and '<sep>' tokens for the BERT
        # input
        while len(p_tokens) + len(h_tokens) > self.max_len - 3:
            if len(p_tokens) > len(h_tokens):
                p_tokens.pop()
            else:
                h_tokens.pop()

    def __getitem__(self, idx):
        return (self.all_token_ids[idx], self.all_segments[idx],
                self.valid_lens[idx]), self.labels[idx]

    def __len__(self):
        return len(self.all_token_ids)
```

```{.python .input #natural-language-inference-bert-the-dataset-for-fine-tuning-bert-1}
#@tab jax
class SNLIBERTDataset:
    def __init__(self, dataset, max_len, vocab=None):
        all_premise_hypothesis_tokens = [[
            p_tokens, h_tokens] for p_tokens, h_tokens in zip(
            *[d2l.tokenize([s.lower() for s in sentences])
              for sentences in dataset[:2]])]
        
        self.labels = np.asarray(dataset[2], dtype=np.int32)
        self.vocab = vocab
        self.max_len = max_len
        (self.all_token_ids, self.all_segments,
         self.valid_lens) = self._preprocess(all_premise_hypothesis_tokens)
        print('read ' + str(len(self.all_token_ids)) + ' examples')

    def _preprocess(self, all_premise_hypothesis_tokens):
        # This Python token/list processing is inexpensive enough here that a
        # list comprehension avoids multiprocessing setup and serialization.
        out = [self._preprocess_pair(tokens)
               for tokens in all_premise_hypothesis_tokens]
        all_token_ids = [
            token_ids for token_ids, segments, valid_len in out]
        all_segments = [segments for token_ids, segments, valid_len in out]
        valid_lens = [valid_len for token_ids, segments, valid_len in out]
        return (np.asarray(all_token_ids, dtype=np.int32),
                np.asarray(all_segments, dtype=np.int32),
                np.asarray(valid_lens, dtype=np.float32))

    def _preprocess_pair(self, premise_hypothesis_tokens):
        p_tokens, h_tokens = premise_hypothesis_tokens
        self._truncate_pair_of_tokens(p_tokens, h_tokens)
        tokens, segments = d2l.get_tokens_and_segments(p_tokens, h_tokens)
        token_ids = self.vocab[tokens] + [self.vocab['<pad>']] \
                             * (self.max_len - len(tokens))
        segments = segments + [0] * (self.max_len - len(segments))
        valid_len = len(tokens)
        return token_ids, segments, valid_len

    def _truncate_pair_of_tokens(self, p_tokens, h_tokens):
        # Reserve slots for '<cls>', '<sep>', and '<sep>' tokens for the BERT
        # input
        while len(p_tokens) + len(h_tokens) > self.max_len - 3:
            if len(p_tokens) > len(h_tokens):
                p_tokens.pop()
            else:
                h_tokens.pop()

    def __getitem__(self, idx):
        return (self.all_token_ids[idx], self.all_segments[idx],
                self.valid_lens[idx]), self.labels[idx]

    def __len__(self):
        return len(self.all_token_ids)
```

```{.python .input #natural-language-inference-bert-the-dataset-for-fine-tuning-bert-1}
#@tab tensorflow
class SNLIBERTDataset:
    def __init__(self, dataset, max_len, vocab=None):
        all_premise_hypothesis_tokens = [[
            p_tokens, h_tokens] for p_tokens, h_tokens in zip(
            *[d2l.tokenize([s.lower() for s in sentences])
              for sentences in dataset[:2]])]

        self.labels = np.array(dataset[2])
        self.vocab = vocab
        self.max_len = max_len
        (self.all_token_ids, self.all_segments,
         self.valid_lens) = self._preprocess(all_premise_hypothesis_tokens)
        print('read ' + str(len(self.all_token_ids)) + ' examples')

    def _preprocess(self, all_premise_hypothesis_tokens):
        with multiprocessing.Pool(4) as pool:  # Use 4 worker processes
            out = pool.map(self._mp_worker, all_premise_hypothesis_tokens)
        all_token_ids = [
            token_ids for token_ids, segments, valid_len in out]
        all_segments = [segments for token_ids, segments, valid_len in out]
        valid_lens = [valid_len for token_ids, segments, valid_len in out]
        return (np.array(all_token_ids, dtype='int32'),
                np.array(all_segments, dtype='int32'),
                np.array(valid_lens))

    def _mp_worker(self, premise_hypothesis_tokens):
        p_tokens, h_tokens = premise_hypothesis_tokens
        self._truncate_pair_of_tokens(p_tokens, h_tokens)
        tokens, segments = d2l.get_tokens_and_segments(p_tokens, h_tokens)
        token_ids = self.vocab[tokens] + [self.vocab['<pad>']] \
                             * (self.max_len - len(tokens))
        segments = segments + [0] * (self.max_len - len(segments))
        valid_len = len(tokens)
        return token_ids, segments, valid_len

    def _truncate_pair_of_tokens(self, p_tokens, h_tokens):
        # Reserve slots for '<cls>', '<sep>', and '<sep>' tokens for the BERT
        # input
        while len(p_tokens) + len(h_tokens) > self.max_len - 3:
            if len(p_tokens) > len(h_tokens):
                p_tokens.pop()
            else:
                h_tokens.pop()

    def __getitem__(self, idx):
        return (self.all_token_ids[idx], self.all_segments[idx],
                self.valid_lens[idx]), self.labels[idx]

    def __len__(self):
        return len(self.all_token_ids)
```

下载 SNLI 数据集之后，实例化 `SNLIBERTDataset` 来生成训练样本和测试样本。训练和测试自然语言推断时，这些样本按小批量（minibatch）读入。

```{.python .input #natural-language-inference-bert-the-dataset-for-fine-tuning-bert-2}
#@tab mxnet
# Reduce `batch_size` if there is an out of memory error. In the original BERT
# model, `max_len` = 512
batch_size, max_len, num_workers = 512, 128, d2l.get_dataloader_workers()
data_dir = d2l.download_extract('SNLI')
train_set = SNLIBERTDataset(d2l.read_snli(data_dir, True), max_len, vocab)
test_set = SNLIBERTDataset(d2l.read_snli(data_dir, False), max_len, vocab)
train_iter = gluon.data.DataLoader(train_set, batch_size, shuffle=True,
                                   num_workers=num_workers)
test_iter = gluon.data.DataLoader(test_set, batch_size,
                                  num_workers=num_workers)
```

```{.python .input #natural-language-inference-bert-the-dataset-for-fine-tuning-bert-2}
#@tab pytorch
# Reduce `batch_size` if there is an out of memory error. In the original BERT
# model, `max_len` = 512
batch_size, max_len, num_workers = 512, 128, d2l.get_dataloader_workers()
data_dir = d2l.download_extract('SNLI')
train_set = SNLIBERTDataset(d2l.read_snli(data_dir, True), max_len, vocab)
test_set = SNLIBERTDataset(d2l.read_snli(data_dir, False), max_len, vocab)
train_iter = torch.utils.data.DataLoader(train_set, batch_size, shuffle=True,
                                   num_workers=num_workers)
test_iter = torch.utils.data.DataLoader(test_set, batch_size,
                                  num_workers=num_workers)
```

```{.python .input #natural-language-inference-bert-the-dataset-for-fine-tuning-bert-2}
#@tab jax
# Reduce `batch_size` if there is an out of memory error. In the original BERT
# model, `max_len` = 512
batch_size, max_len = 512, 128
data_dir = d2l.download_extract('SNLI')
train_set = SNLIBERTDataset(d2l.read_snli(data_dir, True), max_len, vocab)
test_set = SNLIBERTDataset(d2l.read_snli(data_dir, False), max_len, vocab)
train_iter = d2l.load_array(
    (train_set.all_token_ids, train_set.all_segments,
     train_set.valid_lens, train_set.labels), batch_size, is_train=True)
test_iter = d2l.load_array(
    (test_set.all_token_ids, test_set.all_segments,
     test_set.valid_lens, test_set.labels), batch_size, is_train=False)
```

```{.python .input #natural-language-inference-bert-the-dataset-for-fine-tuning-bert-2}
#@tab tensorflow
# Reduce `batch_size` if there is an out of memory error. In the original BERT
# model, `max_len` = 512
batch_size, max_len = 512, 128
data_dir = d2l.download_extract('SNLI')
train_set = SNLIBERTDataset(d2l.read_snli(data_dir, True), max_len, vocab)
test_set = SNLIBERTDataset(d2l.read_snli(data_dir, False), max_len, vocab)
AUTOTUNE = tf.data.AUTOTUNE
train_iter = tf.data.Dataset.from_tensor_slices(
    (train_set.all_token_ids, train_set.all_segments,
     train_set.valid_lens, train_set.labels)
).shuffle(buffer_size=len(train_set.labels)).batch(batch_size).prefetch(AUTOTUNE)
test_iter = tf.data.Dataset.from_tensor_slices(
    (test_set.all_token_ids, test_set.all_segments,
     test_set.valid_lens, test_set.labels)
).batch(batch_size).prefetch(AUTOTUNE)
```

## 微调 BERT（Fine-Tuning BERT）

如 :numref:`fig_bert-two-seqs` 所示，为自然语言推断微调 BERT，只需要再加一个由两个全连接层（fully connected layer）组成的多层感知机（见下面 `BERTClassifier` 类里的 `self.hidden` 和 `self.output`；TensorFlow 标签页为了避开 Keras 所保留的 `output` 属性，把后者命名为 `self.output_layer`）。这个多层感知机把特殊词元（special token）“&lt;cls&gt;” 的 BERT 表示变换成自然语言推断的三个输出：蕴涵（entailment）、矛盾（contradiction）和中性（neutral）。这个表示同时编码了前提和假设的信息。

```{.python .input #natural-language-inference-bert-fine-tuning-bert-1}
#@tab mxnet
class BERTClassifier(nn.Block):
    def __init__(self, bert):
        super(BERTClassifier, self).__init__()
        self.encoder = bert.encoder
        self.hidden = bert.hidden
        self.output = nn.Dense(3)

    def forward(self, inputs):
        tokens_X, segments_X, valid_lens_x = inputs
        encoded_X = self.encoder(tokens_X, segments_X, valid_lens_x)
        return self.output(self.hidden(encoded_X[:, 0, :]))
```

```{.python .input #natural-language-inference-bert-fine-tuning-bert-1}
#@tab pytorch
class BERTClassifier(nn.Module):
    def __init__(self, bert):
        super(BERTClassifier, self).__init__()
        self.encoder = bert.encoder
        self.hidden = bert.hidden
        self.output = nn.LazyLinear(3)

    def forward(self, inputs):
        tokens_X, segments_X, valid_lens_x = inputs
        encoded_X = self.encoder(tokens_X, segments_X, valid_lens_x)
        return self.output(self.hidden(encoded_X[:, 0, :]))
```

```{.python .input #natural-language-inference-bert-fine-tuning-bert-1}
#@tab jax
class BERTClassifier(nnx.Module):
    def __init__(self, bert, rngs=None):
        self.bert = bert
        rngs = nnx.Rngs(0) if rngs is None else rngs
        self.output = nnx.Linear(bert.hidden.out_features, 3, rngs=rngs)

    def __call__(self, tokens_X, segments_X, valid_lens_x):
        encoded_X = self.bert.encoder(tokens_X, segments_X, valid_lens_x)
        return self.output(jnp.tanh(self.bert.hidden(encoded_X[:, 0, :])))
```

```{.python .input #natural-language-inference-bert-fine-tuning-bert-1}
#@tab tensorflow
class BERTClassifier(keras.Model):
    def __init__(self, bert):
        super(BERTClassifier, self).__init__()
        self.encoder = bert.encoder
        self.hidden = bert.hidden
        self.output_layer = keras.layers.Dense(3)

    def call(self, inputs, training=False):
        tokens_X, segments_X, valid_lens_x = inputs
        encoded_X = self.encoder(tokens_X, segments_X, valid_lens_x,
                                 training=training)
        return self.output_layer(self.hidden(encoded_X[:, 0, :]))
```

接下来，预训练的 BERT 模型 `bert` 被送进 `BERTClassifier` 的实例 `net`，供这个下游应用使用。在 BERT 微调的常见实现里，只有额外多层感知机的输出层（`net.output`，TensorFlow 标签页中是 `net.output_layer`）的参数从头学习。预训练 BERT 编码器（encoder）的全部参数（`net.encoder`），以及额外多层感知机中隐藏层的参数（`net.hidden`），都会参与微调。

```{.python .input #natural-language-inference-bert-fine-tuning-bert-2}
#@tab mxnet
net = BERTClassifier(bert)
net.output.initialize(device=devices)
```

```{.python .input #natural-language-inference-bert-fine-tuning-bert-2}
#@tab pytorch
net = BERTClassifier(bert)
```

```{.python .input #natural-language-inference-bert-fine-tuning-bert-2}
#@tab jax
net = BERTClassifier(bert)
```

```{.python .input #natural-language-inference-bert-fine-tuning-bert-2}
#@tab tensorflow
net = BERTClassifier(bert)
# Warm up the classifier with a dummy forward pass
dummy_tokens = tf.ones((2, max_len), dtype=tf.int32)
dummy_segments = tf.zeros((2, max_len), dtype=tf.int32)
dummy_valid_lens = tf.cast(tf.fill((2,), max_len), dtype=tf.float32)
net((dummy_tokens, dummy_segments, dummy_valid_lens), training=False)
```

回忆 :numref:`sec_bert`：`MaskLM` 类和 `NextSentencePred` 类在各自所用的多层感知机里都带有参数。这些参数属于预训练的 BERT 模型 `bert`，因此也属于 `net` 的参数。然而它们只在预训练时用来计算掩码语言建模（masked language modeling）的损失（loss），以及下一句预测（next sentence prediction, NSP）的损失。这两个损失函数与下游应用的微调无关，所以微调 BERT 时，`MaskLM` 和 `NextSentencePred` 里这些多层感知机的参数不会更新，它们的梯度也就成了过期梯度（stale gradient）。

为了容许这些梯度已经过期的参数，`d2l.train_batch_ch13` 的 `step` 函数把标志 `ignore_stale_grad=True` 设上。我们用这个函数，在 SNLI 的训练集（`train_iter`）和测试集（`test_iter`）上训练并评估模型 `net`。计算资源有限，训练准确率和测试准确率都还可以再提高，相关讨论留到练习。

```{.python .input #natural-language-inference-bert-fine-tuning-bert-3}
#@tab mxnet
lr, num_epochs = 1e-4, 5
trainer = gluon.Trainer(net.collect_params(), 'adam', {'learning_rate': lr})
loss = gluon.loss.SoftmaxCrossEntropyLoss()
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices,
               d2l.split_batch_multi_inputs)
```

```{.python .input #natural-language-inference-bert-fine-tuning-bert-3}
#@tab pytorch
lr, num_epochs = 1e-4, 5
trainer = torch.optim.Adam(net.parameters(), lr=lr)
loss = nn.CrossEntropyLoss(reduction='none')
net(next(iter(train_iter))[0])
d2l.train_ch13(net, train_iter, test_iter, loss, trainer, num_epochs, devices)
```

```{.python .input #natural-language-inference-bert-fine-tuning-bert-3}
#@tab jax
lr, num_epochs = 1e-4, 5
optimizer = nnx.Optimizer(net, optax.adam(lr), wrt=nnx.Param)

@nnx.jit
def train_step(net, optimizer, tokens_X, segments_X, valid_lens_x, labels):
    def loss_fn(model):
        logits = model(tokens_X, segments_X, valid_lens_x)
        return optax.softmax_cross_entropy_with_integer_labels(
            logits, labels).mean()
    loss, grads = nnx.value_and_grad(loss_fn)(net)
    optimizer.update(net, grads)
    return loss

@nnx.jit
def eval_step(net, tokens_X, segments_X, valid_lens_x, labels):
    logits = nnx.view(net, deterministic=True)(
        tokens_X, segments_X, valid_lens_x)
    return (logits.argmax(axis=-1) == labels).sum()

for epoch in range(num_epochs):
    train_loss, n_train = jnp.array(0.0), 0
    for batch in train_iter:
        tokens_X, segments_X, valid_lens_x, labels = (
            batch[0], batch[1], batch[2], batch[3])
        loss = train_step(net, optimizer, tokens_X, segments_X,
                          valid_lens_x, labels)
        train_loss += loss * len(labels)
        n_train += len(labels)
    # Evaluate on test set
    n_correct, n_test = jnp.array(0), 0
    for batch in test_iter:
        tokens_X, segments_X, valid_lens_x, labels = (
            batch[0], batch[1], batch[2], batch[3])
        n_correct += eval_step(
            net, tokens_X, segments_X, valid_lens_x, labels)
        n_test += len(labels)
    train_loss, n_correct = float(train_loss), int(n_correct)
    print(f'epoch {epoch + 1}, loss {train_loss / n_train:.4f}, '
          f'test acc {n_correct / n_test:.4f}')
```

```{.python .input #natural-language-inference-bert-fine-tuning-bert-3}
#@tab tensorflow
lr, num_epochs = 1e-4, 5
# Wrap tf.data batches for Keras: each batch is
# (tokens_X, segments_X, valid_lens_x, labels)
def reformat(tokens_X, segments_X, valid_lens_x, labels):
    return (tokens_X, segments_X, valid_lens_x), labels

train_iter_tf = train_iter.map(reformat)
test_iter_tf = test_iter.map(reformat)
net.compile(
    optimizer=keras.optimizers.Adam(lr),
    loss=keras.losses.SparseCategoricalCrossentropy(from_logits=True),
    metrics=['accuracy'])
net.fit(train_iter_tf, validation_data=test_iter_tf, epochs=num_epochs,
        verbose=2)
```

## 小结

* 可以把预训练的 BERT 模型微调到下游应用，例如在 SNLI 数据集上做自然语言推断。
* 微调时，BERT 模型成为下游应用所用模型的一部分。只与预训练损失有关的参数，在微调期间不会更新。

## 练习

1. 把 BERT 编码器 `bert.encoder` 的参数个数，写成词表大小 $V$、隐藏大小 $h$、前馈网络（feed-forward network）的宽度 $f$、块数 $L$ 和最大长度 $T$（`max_len`）的函数。计入词元嵌入、片段嵌入（segment embedding）和位置嵌入（position embedding）；在每一个块里，计入四个注意力投影及其偏置（bias）、两个层归一化（layer normalization），以及前馈网络。对 `bert.small` 代入这个公式，其中 $V$ 等于 `len(vocab)`，再与编码器各参数的尺寸之和比较。对 `bert.small`，以及词表相同、$h = 768$、$f = 3072$、$L = 12$ 的模型，词元嵌入各占编码器参数的多大比例？
1. 若计算资源允许，微调一个大得多的预训练 BERT，其大小与原始的 BERT base 大致相当。把 `load_pretrained_model` 的实参改成：用 “bert.base” 替换 “bert.small”，并把 `num_hiddens=256`、`ffn_num_hiddens=512`、`num_heads=4`、`num_blks=2` 分别增大到 768、3072、12 和 12。增加微调的轮数（epoch），并在需要时再调节其他超参数（hyperparameter），测试准确率能高于 0.86 吗？
1. 怎样按照两条序列的长度之比来截断它们？把这种成对截断与 `SNLIBERTDataset` 类所用的方法作比较。两者各有什么优点和缺点？
1. 计算 `train_set` 里 `valid_lens` 的分布。报告 `max_len = 128` 时，一个小批量中属于填充（padding）的词元位置占多大比例，以及 `max_len = 64` 会截断多少个训练对。把注意力得分与加权求和的代价看作随长度呈二次增长，把投影和前馈网络的代价看作随长度呈线性增长，据此预测把 `max_len` 减半后，一个编码器块能加速多少，再在两种设置下测量每秒处理的样本数。解释为什么：只要某一对没有被截断，把 `max_len` 减半就不会改变对它的预测。
1. 在只含假设的输入上微调 `BERTClassifier`。修改 `SNLIBERTDataset`，使每条输入由 “&lt;cls&gt;”、假设的词元和 “&lt;sep&gt;” 组成，并保持本节的超参数。把测试准确率与均匀猜测（uniform guessing）的三分之一准确率、以及同时阅读两个句子的那个模型的准确率并列报告。说明这个结果对如下解读有什么含义：把完整模型的准确率，看成它在两个句子之间做推断的能力的度量。

:begin_tab:`mxnet`
[讨论](https://d2l.discourse.group/t/397)
:end_tab:

:begin_tab:`pytorch`
[讨论](https://d2l.discourse.group/t/1526)
:end_tab:

:begin_tab:`jax`
[讨论](https://d2l.discourse.group/t/1526)
:end_tab:

:begin_tab:`tensorflow`
[讨论](https://d2l.discourse.group/t/1526)
:end_tab:

<!-- slides -->

::: {.slide title="用于自然语言推断的 BERT（BERT for NLI）"}
预训练的 BERT 几乎不用改架构，就能把自然语言推断做到接近当时的最优结果（state of the art）。关键的一步是：送入 `<cls> premise <sep> hypothesis <sep>`，再在 `<cls>` 词元上接一个三分类器。

BERT 的重要性就在这里：任意的句对分类，都归结为在一个预训练编码器上的几行微调。
:::

::: {.slide title="流程（Pipeline）"}
![BERT 编码器，外加接在 `<cls>` 上的小型多层感知机头。](../img/nlp-map-nli-bert.svg){width=82%}
:::

::: {.slide title="准备代码（Setup）"}
@natural-language-inference-bert-natural-language-inference-fine-tuning-bert
:::

::: {.slide title="加载预训练的 BERT（Loading Pretrained BERT）"}
我们使用一个小型的预训练 BERT（前一章里自己训练的那个，或者一份下载的检查点（checkpoint））。把检查点转换到各个框架的辅助函数是实现细节，因此这张幻灯片只列出要教的约定：

- 登记检查点的 URL 和校验和；
- 加载词表；
- 实例化同一个 BERT 架构；
- 把预训练的权重复制进编码器。
:::

::: {.slide title="实例化预训练的 BERT（Instantiate Pretrained BERT）"}
加载后的编码器返回每个词元的上下文表示，以及 `<cls>` 的表示。微调复用这个骨干（backbone），只加上一个很小的任务头（task head）。

@!natural-language-inference-bert-loading-pretrained-bert-3
:::

::: {.slide title="为句对编码（Encoding Sentence Pairs）"}
把每一个（前提，假设）对分词成 BERT 的输入格式：`<cls> + premise + <sep> + hypothesis + <sep>`，并用片段编号区分前后两半：

@natural-language-inference-bert-the-dataset-for-fine-tuning-bert-1

. . .

@natural-language-inference-bert-the-dataset-for-fine-tuning-bert-2
:::

::: {.slide title="分类头（Classifier Head）"}
接在 `<cls>` 表示上的小型多层感知机有 3 个输出（蕴涵、矛盾、中性）。编码器的权重端到端（end-to-end）地微调：

@natural-language-inference-bert-fine-tuning-bert-1

. . .

@natural-language-inference-bert-fine-tuning-bert-2
:::

::: {.slide title="微调（Fine-Tuning）"}
用标准的交叉熵（cross-entropy），加上学习率（learning rate）很低的 Adam，这里是 $10^{-4}$。不多的几轮就够了：模型已经掌握了语言，我们只是在教它这一项具体任务。验证准确率才是主要的信号。分类器一旦对 SNLI 里的那些表面线索发生过拟合（overfitting），训练损失仍可能继续下降：

@natural-language-inference-bert-fine-tuning-bert-3
:::

::: {.slide title="回顾（Recap）"}
- 句对分类，就是编码 `<cls> A <sep> B <sep>`，再对 `<cls>` 的表示做分类。
- 同一套做法适用于自然语言推断、释义（paraphrase）、语义相似度（semantic similarity），以及更多的任务。
- 微调的超参数：批量大小（batch size）为 32，学习率约为 $2\times 10^{-5}$，训练 2 到 4 轮。时间短，花费少，而且可以复现。
- 这是 2018 年之前自然语言推断架构之争的终点：BERT 让按任务单独设计模型这件事，在很大程度上成为过去。
:::
