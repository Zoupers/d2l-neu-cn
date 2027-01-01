# 预训练编码器（Pretrained Encoders）
:label:`sec_lm_bert`

上一章通过对解码器（decoder）写提示（prompt）来给新闻标题打标签
（:numref:`sec_lm_prompting`）。提示里放几个已解出的例子，
解码器就胜过用同样例子拟合的分类器（classifier），但它对每一条标题都把那些
例子再读一遍。现在假定任务并不在
两百条标题之后停下。一个支持团队每小时按主题分拣一万条消息，几个月下来，带标签（label）的消息会堆到数千条。
我们应当继续写提示，还是可以让一个模型从标签里学一次，然后
廉价地给这条数据流打标签？

:numref:`sec_transformer` 的双向（bidirectional）编码器（encoder）指向一个答案。
它学会从两侧预测被隐藏的字节，为此它在每个位置算出一个描述周围文本的向量。BERT
:cite:`Devlin.Chang.Lee.ea.2018` 在子词（subword）词元（token）和数十亿个词上训练了同类模型。然后它为每项任务加上一小层，即该任务的*头*（head），并在该任务的带标签例子上把全部权重短暂训练一遍，这一步称为*微调*（fine-tuning）。每项任务一个头，它在一整套语言任务上胜过当时的专用模型。这类编码器，参数大约一亿，仍在过滤器、标注器和搜索引擎里承担大量日常文本标注。本节我们加载一个已发布的编码器，为三项任务微调它，并在同一批项目上测量它何时胜过带提示的解码器，以及代价是什么。

应当测量哪些任务？我们取一项解码器实际上已经见过的，以及一项它必须从例子里捡起规则的。
情感在解码器预训练所用的文本里到处都是：SST-2
:cite:`Socher.Perelygin.Wu.ea.2013` 持有电影评论里的句子，
标为正面或负面。*自然语言推断*（natural language inference）则不是。在 MNLI
:cite:`Williams.Nangia.Bowman.2018` 里，每一项把一个*前提*（premise）与一个
*假设*（hypothesis）配对：若前提蕴涵假设则标为*蕴涵*（entailment），
若前提排除假设则标为*矛盾*（contradiction），否则标为*中性*（neutral）。
一个标签在哪里结束、下一个在哪里开始，是该数据集标注员（annotator）的约定。按主题分拣消息介于二者之间。第三项任务，
CoNLL-2003 :cite:`TjongKimSang.DeMeulder.2003`，给一组新闻句子里的每个名字标上类型。它需要每个词一个标签，而提示只能靠把带标记的句子再写出来才能产生。

```{.python .input #bert-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #bert-extras}
%%tab pytorch
import copy
import json
import pandas as pd
import time
import transformers
import zipfile
from safetensors.torch import load as load_safetensors
from safetensors.torch import save as save_safetensors
from seqeval.metrics import f1_score as seqeval_f1
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
```

编码器是 ModernBERT-base :cite:`Warner.Chaffin.Clavie.ea.2024`，
2024 年发布；解码器是 Qwen3-1.7B，即
:numref:`sec_lm_prompting` 的指令模型。接下来四个单元是准备，可以略读。与上一章一样，昂贵的结果只计算一次并存储，这里在一块 RTX 4090 上大约一小时。笔记本的一次运行读取它们，并重算每一项的一小块作为核对。环境变量 `D2L_RERUN` 点名要完整重算的结果。

```{.python .input #bert-config}
%%tab pytorch
ENC, DEC = 'answerdotai/ModernBERT-base', 'Qwen/Qwen3-1.7B'
GPU = torch.cuda.is_available()
SMALL = not GPU  # the CPU path: stored results, shorter live checks
ARTIFACTS = {  # name: (registered key, the file a regeneration writes)
    'bert-sweep': ('lm-enc-bert-sweep-v2', 'lm-enc-bert-sweep.json'),
    'bert-ckpt': ('lm-enc-modernbert-mnli-v1', 'lm-enc-modernbert-mnli.zip'),
    'bert-tagging': ('lm-enc-bert-tagging-v2', 'lm-enc-bert-tagging.json'),
    'bert-decoder': ('lm-enc-bert-decoder-v1', 'lm-enc-bert-decoder.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)  # D2L_RERUN: the results to regenerate
assert 'bert-ckpt' not in RERUN or 'bert-sweep' in RERUN, \
    'the sweep run writes the checkpoint: D2L_RERUN=bert-sweep'
RERUN |= {'bert-ckpt'} if 'bert-sweep' in RERUN else set()
assert GPU or not RERUN, 'regenerating the results needs a GPU'
N_MNLI, N_SST = (250, 1000, 4000, 16000), (100, 500, 2000, 8000)
SEEDS, SHOTS, LRS = (0, 1, 2), (0, 4, 8), (2e-5, 5e-5, 8e-5, 1.5e-4)
MAXLEN = {'mnli': 128, 'sst2': 64}
N_EVAL = {'mnli': 2000, 'sst2': 872}  # validation items every model scores
N_CARVE, N_HYP, EPOCHS, BATCH = 2000, 5000, 2, 32
MIN_STEPS = 300  # optimizer steps of the smallest runs (more epochs)
SIZES = {'mnli': N_MNLI, 'sst2': N_SST}
LABELS = {'mnli': ('entailment', 'neutral', 'contradiction'),
          'sst2': ('negative', 'positive')}
LIVE = (dict(n=250, items=200, dec_items=8, tag_train=1000, tag_items=500)
        if SMALL else dict(n=1000, items=2000, dec_items=2000,
                           tag_train=None, tag_items=None))  # None: all
CONTEXT = 256  # tokens of a tagging window: a sentence and its neighbours
VERBAL = {'mnli': ('yes', 'maybe', 'no'), 'sst2': ('negative', 'positive')}
FMT = {'mnli': '{x}\nAnswer: {y}', 'sst2': 'Review: {x}\nSentiment: {y}'}
DRAWS = {0: 1, 4: 1, 8: 3}  # demonstration sets per shot count
N_POOL, MIN_WORDS = 1000, {'mnli': 1, 'sst2': 8}  # demonstrations: the pool
CONFIG = {  # what each result is made with; reading one checks it
    'bert-sweep': dict(model=ENC, revision=d2l.HF_ENCODER_REVISIONS[ENC],
                       sizes=SIZES, seeds=SEEDS, lrs=LRS, maxlen=MAXLEN,
                       epochs=EPOCHS, min_steps=MIN_STEPS, batch=BATCH,
                       n_carve=N_CARVE,
                       n_hyp=N_HYP, head='pretrained dense and norm'),
    'bert-tagging': dict(model=ENC, revision=d2l.HF_ENCODER_REVISIONS[ENC],
                         context=CONTEXT, lrs=LRS, seeds=SEEDS,
                         n_carve=N_CARVE, epochs=EPOCHS, batch=BATCH,
                         lr='best mean span F1 of the seeds on the carve, '
                         'with neighbours; then trained on all'),
    'bert-decoder': dict(model=DEC, revision=d2l.HF_REVISIONS[DEC],
                         shots=SHOTS, draws=DRAWS, fmt=FMT, verbal=VERBAL,
                         norm='token', n_pool=N_POOL, min_words=MIN_WORDS,
                         demos='label round-robin, one slice per draw')}

def result_path(name):
    """The file this run regenerates for name, else the stored one."""
    key, file = ARTIFACTS[name]
    return d2l.lm_artifact(key, file if name in RERUN else None)

def read_result(name):
    """The results of name, checked against this notebook's settings."""
    with open(result_path(name)) as f:
        result = json.load(f)
    assert result['config'] == json.loads(json.dumps(CONFIG[name])), \
        f'{name} was made with other settings: D2L_RERUN={name}'
    return result

print(pd.DataFrame({'model': [ENC, DEC], 'revision': [
    d2l.HF_ENCODER_REVISIONS[ENC][:12], d2l.HF_REVISIONS[DEC][:12]]},
                   index=['encoder', 'decoder']))
print(f'GPU: {GPU}; regenerating: {", ".join(sorted(RERUN)) or "none"}')
```

`HF_ENCODER_REVISIONS` 把编码器钉到一次提交，正如
:numref:`sec_lm_hf_models` 钉住了解码器。

```{.python .input #bert-revisions}
%%tab pytorch
#@save
HF_ENCODER_REVISIONS = {
    'answerdotai/ModernBERT-base': '8949b909ec900327062f0ebf497f51aef5e6f0c8'}
```

数据集也被钉住，旁边是四份存下的结果。

```{.python .input #bert-data-hub}
%%tab pytorch
#@save
# Several of these files share a name: fetch them with d2l.download_keyed
d2l.DATA_HUB['glue-mnli-train'] = (
    'https://huggingface.co/datasets/nyu-mll/glue/resolve/'
    'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/mnli/'
    'train-00000-of-00001.parquet',
    '29c714bf5419e6a351ba0fc979f000dcc1ccf671')
d2l.DATA_HUB['glue-mnli-validation-matched'] = (
    'https://huggingface.co/datasets/nyu-mll/glue/resolve/'
    'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/mnli/'
    'validation_matched-00000-of-00001.parquet',
    '190b5f94bc4126d3747a817da7c0da9df619dfbc')
d2l.DATA_HUB['glue-sst2-train'] = (
    'https://huggingface.co/datasets/nyu-mll/glue/resolve/'
    'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/'
    'train-00000-of-00001.parquet',
    '12cd5d3347611f133d19fd975afe391fa457553f')
d2l.DATA_HUB['glue-sst2-validation'] = (
    'https://huggingface.co/datasets/nyu-mll/glue/resolve/'
    'bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/sst2/'
    'validation-00000-of-00001.parquet',
    'bc4155c5b85fcdda2784ea3154a9cfd00bf2009a')
d2l.DATA_HUB['conll2003-train'] = (
    'https://huggingface.co/datasets/tner/conll2003/resolve/'
    'b18612dee0007b1f7129731dbf2f5f2ed4039ad3/dataset/train.json',
    '09a4703c703992a75087ece5b5eab2e0621b0590')
d2l.DATA_HUB['conll2003-valid'] = (
    'https://huggingface.co/datasets/tner/conll2003/resolve/'
    'b18612dee0007b1f7129731dbf2f5f2ed4039ad3/dataset/valid.json',
    '3f9256142388f6da88b2269541fab5b8dbfe49f0')
d2l.DATA_HUB['conll2003-labels'] = (
    'https://huggingface.co/datasets/tner/conll2003/resolve/'
    'b18612dee0007b1f7129731dbf2f5f2ed4039ad3/dataset/label.json',
    'd4fd1344c9af2613a3094dd2c84ff594e5215af0')
d2l.DATA_HUB['lm-enc-bert-sweep-v1'] = (  # D2L_RERUN=bert-sweep, RTX 4090
    d2l.LM_DATA_URL + 'lm-enc-bert-sweep-v1.json',
    '06440f0e5acbd7b91deb6b66f8402f8bea8d6155')
d2l.DATA_HUB['lm-enc-bert-sweep-v2'] = (  # at least 300 steps per run
    d2l.LM_DATA_URL + 'lm-enc-bert-sweep-v2.json',
    'e1ceabe56f1d40d2a71e3ef6a4ccb9dbc6d2d220')
d2l.DATA_HUB['lm-enc-modernbert-mnli-v1'] = (  # its MNLI checkpoint, bf16
    d2l.LM_DATA_URL + 'lm-enc-modernbert-mnli-v1.zip',
    '36365804df9df70b812f52595ee6d092639285c1')
d2l.DATA_HUB['lm-enc-bert-tagging-v1'] = (  # sentences alone, lr 5e-5
    d2l.LM_DATA_URL + 'lm-enc-bert-tagging-v1.json',
    'f0f0f41d18ed997462891d0c6dece556ad57b680')
d2l.DATA_HUB['lm-enc-bert-tagging-v2'] = (  # D2L_RERUN=bert-tagging
    d2l.LM_DATA_URL + 'lm-enc-bert-tagging-v2.json',
    'f527097b8650ace236226a4cda001fd99b5fce79')
d2l.DATA_HUB['lm-enc-bert-decoder-v1'] = (  # D2L_RERUN=bert-decoder
    d2l.LM_DATA_URL + 'lm-enc-bert-decoder-v1.json',
    '22b140629d3aa486a601068dce61b8a0f0301beb')
```

`load_encoder` 加载一个钉住的编码器，裸的或带一个头，并报告
哪些权重未被使用、哪些从随机开始。

```{.python .input #bert-load-encoder}
%%tab pytorch
#@save
def load_encoder(model_id, revision=None, *, head=None, num_labels=None,
                 dtype=torch.bfloat16, device=None, attn_implementation='sdpa',
                 padding_side=None):
    """A pinned encoder from the Hugging Face Hub and its tokenizer, in eval
    mode: the bare model (head=None), or with a masked-token head ('mlm'), a
    sequence classifier ('seq_cls') or a token classifier ('token_cls');
    the pin comes from HF_ENCODER_REVISIONS, then HF_REVISIONS."""
    import logging
    import transformers
    revision = revision or d2l.HF_ENCODER_REVISIONS.get(
        model_id, d2l.HF_REVISIONS.get(model_id))
    if revision is None:
        raise KeyError(f'{model_id} is not pinned: pass revision=')
    auto = {None: transformers.AutoModel,
            'mlm': transformers.AutoModelForMaskedLM,
            'seq_cls': transformers.AutoModelForSequenceClassification,
            'token_cls': transformers.AutoModelForTokenClassification}[head]
    device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
    extra = {} if num_labels is None else {'num_labels': num_labels}
    report = logging.getLogger('transformers.modeling_utils')
    quiet = lambda record: 'LOAD REPORT' not in record.getMessage()
    report.addFilter(quiet)  # its key table; the summary below replaces it
    try:
        model, info = auto.from_pretrained(
            model_id, revision=revision, dtype=dtype, use_safetensors=True,
            attn_implementation=attn_implementation, output_loading_info=True,
            **extra)
    finally:
        report.removeFilter(quiet)
    model = model.to(device)
    tokenizer = transformers.AutoTokenizer.from_pretrained(
        model_id, revision=revision)
    if padding_side is not None:
        tokenizer.padding_side = padding_side
    model.revision = revision
    print(f'{model_id}@{revision[:12]}: {type(model).__name__}\n    '
          f'{dtype}, {device}, attention '
          f'{model.config._attn_implementation}')
    for what, keys in (('not used', info['unexpected_keys']),
                       ('new, at random', info['missing_keys'])):
        if keys:
            print(f'    {what}: {", ".join(sorted(keys))}')
    return model.eval(), tokenizer
```

先看答案，在 MNLI 上。编码器在 16,000
个带标签的对上微调，与用 8 个已解出的对写提示的 Qwen3-1.7B，在同样的
2,000 个验证对上相遇。准确率（accuracy）是三个训练随机种子（seed）以及三组已解出例子上的均值。

```{.python .input #bert-opening}
%%tab pytorch
if RERUN & {'bert-sweep', 'bert-decoder'}:
    print('regenerating: the table reads the stored results')
else:
    sweep, decoder = read_result('bert-sweep'), read_result('bert-decoder')
    y = np.array(sweep['eval']['mnli']['label'])
    mnli_runs = [r for r in sweep['runs'] if r['task'] == 'mnli']
    n = max(r['n'] for r in mnli_runs)
    enc = np.mean([np.mean(np.array(r['pred']) == y) for r in mnli_runs
                   if r['n'] == n])  # the mean over seeds
    dec = np.mean([np.mean(np.array(p) == y)  # over demonstration draws
                   for p in decoder['pred']['mnli']['8']])
    print(pd.DataFrame({
        'labeled examples': [n, 8], 'accuracy': [enc, dec],
        'ms per 1,000 examples': [sweep['timing']['mnli'],
                                  decoder['timing']['mnli']['8']]},
        index=[f'{ENC.split("/")[1]}, fine-tuned ({len(SEEDS)} seeds)',
               f'{DEC.split("/")[1]}, 8 shots ({DRAWS[8]} draws)']).round(
        {'accuracy': 3, 'ms per 1,000 examples': 0}).to_string())
```

编码器正确标注 0.84 的对，解码器 0.63，而
编码器大约只花百分之一的时间。按这些数字，选择
看起来很容易。然而这一比较并不公平：编码器从
16,000 个带标签的对里学习，解码器从 8 个里学习。本节其余部分
先建出这张表里编码器的那一行，再问这张表留下了什么
未决。编码器需要多少标签，才能超过解码器？

## 一个已发布的掩码词元编码器（A Released Masked-Token Encoder）
:label:`subsec_lm_bert_encoder`

### 词元向量（Token Vectors）

ModernBERT 是 :numref:`sec_transformer` 的编码器的放大版：一叠
没有因果掩码（causal mask）的 Transformer 块，子词词元代替
字节，22 个块代替 4 个，以及两万亿个词元的预训练文本。
我们从最小的实验开始，给它一个前提和
一个假设，不加任何头。

```{.python .input #bert-raw}
%%tab pytorch
encoder, tok = d2l.load_encoder(ENC, dtype=torch.float32)  # fp32: trained
dev = next(encoder.parameters()).device
pair = tok('A man plays a guitar on stage.', 'Someone is making music.',
           return_tensors='pt').to(dev)
d2l.print_wrapped(tok.convert_ids_to_tokens(pair['input_ids'][0].tolist()),
                  width=96)
print('fields:', list(pair))  # no token_type_ids
with torch.inference_mode():
    H = encoder(**pair).last_hidden_state
print('hidden states:', tuple(H.shape))  # (batch, tokens, width)
print('embedding modules:', [n for n, _ in encoder.embeddings.named_children()])
c = encoder.config
print(pd.Series({
    'layers': c.num_hidden_layers, 'width': c.hidden_size,
    'heads': c.num_attention_heads, 'positions': c.max_position_embeddings,
    'global attention every': c.global_attn_every_n_layers,
    'local window': c.local_attention, 'vocabulary': c.vocab_size,
    'classifier pooling': c.classifier_pooling,
    'parameters': f'{sum(p.numel() for p in encoder.parameters()):,}'}
                ).to_string())
BANK = {'river': 'The boat drifted to the bank of the river.',
        'shore': 'We sat on the grassy bank and watched the water.',
        'check': 'She paid the check in at the bank.',
        'rate': 'The bank raised its interest rate.'}
V = {}  # a word's vector after the embedding layer and after the last
for w, text in BANK.items():
    x = tok(text, return_tensors='pt').to(dev)
    ids = x['input_ids'][0].tolist()
    with torch.inference_mode():
        h = encoder(**x, output_hidden_states=True).hidden_states
    for word in ('bank', 'the') if w == 'river' else ('bank',):
        i = ids.index(tok.convert_tokens_to_ids('Ġ' + word))
        V[w, word] = (h[0][0, i], h[-1][0, i])
for a, b in ((('river', 'bank'), ('shore', 'bank')),  # same sense
             (('check', 'bank'), ('rate', 'bank')),
             (('river', 'bank'), ('check', 'bank')),  # other senses
             (('river', 'bank'), ('rate', 'bank')),
             (('shore', 'bank'), ('check', 'bank')),
             (('river', 'bank'), ('river', 'the'))):  # an unrelated word
    print(f'cos({a[1]}, {a[0]} / {b[1]}, {b[0]}): ' + ', '.join(
        f'{name} {F.cosine_similarity(V[a][j], V[b][j], dim=0):.2f}'
        for j, name in enumerate(('embedding layer', 'last layer'))))
```

分词器（tokenizer）把这对写成 `[CLS] premise [SEP] hypothesis [SEP]`，与
BERT 一样（`Ġ` 标记一个以空格开头的词元）。`[SEP]` 是
关闭每段文本的分隔符，`[CLS]` 是开头的特殊词元（special token）。BERT 还用学到的*片段嵌入*（segment embedding）（`token_type_ids`）把每个词元标成第一段或第二段文本的一部分。ModernBERT 没有：
它的分词器只返回词元编号和注意力掩码（attention mask），因此只有分隔符
标出假设从哪里开始。

进去十六个词元，出来十六个 768 个数的向量。与
:numref:`sec_lm_word_embeddings` 的词向量不同，这些依赖于
整个输入。输出的最后几行对 *bank* 展示了这一点，那一节正是在这个词上结束的，放在四个句子里：两个把 bank 放在水边，
两个让它掌管钱。嵌入层之后，它的向量在四个句子里都相同（余弦 1.00），因为表里每个词元只有一行。
最后一层之后，四个向量已经分开，并且是按义项（sense）分开的。水边的两个 bank 余弦为 0.81，两个
做钱的 bank 为 0.85，而跨义项的每一对都落在
0.65 与 0.72 之间。

在这个空间里余弦能低到多少？最后一行给出一条地板：河的句子里 *bank*
对 *the*，一个除了同句之外与它毫无共同之处的词，是 0.32。因此在最后一层，尺度大约从 0.3
跑到 1。义项在这条尺度上并不相距很远，但它们被干净地分开：
每一对同义项都高于每一对跨义项。编码器不必在这个词的义项之间做选择。句子告诉了它
指的是哪一个。

这对也作为一个输入进入。因此在每一层，假设的每个词元都可以注意前提的每个词元，于是两段
文本在任何池化（pooling）之前就被逐词比较。把一对文本一起读的编码器称为*交叉编码器*（cross-encoder）。
另一种做法，把每段文本单独编码再比较两个向量，在一段文本必须与许多段比较时快得多，后面几节会建造它。

### 掩码词元预测（Masked-Token Prediction）

检查点（checkpoint）带着它的预训练头，也就是上面加载报告列为未使用的那些权重：一个稠密层、一个 GELU、一个归一化，以及
到词表（vocabulary）上的投影。用它我们在三个句子里各掩掉一个词元，并打印五个最可能的填充。

```{.python .input #bert-mlm-fill}
%%tab pytorch
mlm, _ = d2l.load_encoder(ENC, head='mlm', dtype=torch.float32)
texts = ['The capital of France is [MASK].',
         'He drank a cup of [MASK] before work.',
         'The encoder reads the words on [MASK] sides of the gap.']
X = tok(texts, padding=True, return_tensors='pt').to(dev)
with torch.inference_mode():  # one masked position per text, in order
    P = mlm(**X).logits[X['input_ids'] == tok.mask_token_id].softmax(-1)
for text, p, i in zip(texts, *P.topk(5)):
    print(text + '\n   ', ', '.join(
        f'{tok.decode(j, clean_up_tokenization_spaces=False).strip()} {q:.2f}'
        for q, j in zip(p.tolist(), i.tolist())))
MLM_HEAD = {k: v.detach().clone()  # dense and norm: the sentence head's start
            for k, v in mlm.head.state_dict().items()}
del mlm
d2l.lm_free()
```

模型给 “Paris” 0.92，把杯子分给咖啡（0.61）和茶
（0.21），并用 “both” 以 0.94 填上第三个空，这个词只有空后面的词元才能钉住。一个从左往右读的解码器本会
不得不猜它。这个头预测的是词。它对蕴涵或
情感一无所知，因此下面每项任务都得到一个新头，建在预训练的稠密
层和归一化之上。

### 80/10/10 破坏（The 80/10/10 Corruption）

在 :numref:`sec_transformer` 里，每个被选中的字节都变成掩码符号。
BERT 也为预测选出 15% 的词元，但它只把其中 80%
换成 `[MASK]`，把 10% 换成随机词元，并留下 10%
不变。损失（loss）在所有被选中的位置上计算。为什么不把它们全部掩掉？BERT 给了两个理由。第一，`[MASK]` 从不出现在编码器后来微调所用的文本里。第二，如果只有 `[MASK]` 位置被打分，损失里就没有任何东西要求其他任何位置的向量去描述它自己的词元，然而那些正是微调所读的向量。
当任何一个看起来普通的词元都可能被问到时，模型必须在各处都保持对真实词元的一个好猜测。`mlm_corrupt` 实现这一规则，并且从不选中特殊词元。

```{.python .input #bert-mlm-corrupt}
%%tab pytorch
#@save
def mlm_corrupt(ids, mask_id, vocab_size, special_ids, p=0.15,
                probs=(0.8, 0.1, 0.1), generator=None):
    """BERT's masked-token corruption of ids: each token that is not in
    special_ids is selected with probability p; a selected token becomes
    mask_id with probability probs[0], a uniformly random token with
    probs[1], and stays with probs[2]. Returns the corrupted ids and the
    labels: the original id where selected, -100 (not scored) elsewhere."""
    special = torch.isin(ids, torch.as_tensor(special_ids, device=ids.device))
    u, v = (torch.rand(ids.shape, generator=generator, device=ids.device)
            for _ in range(2))
    selected = (u < p) & ~special
    noise = torch.randint(vocab_size, ids.shape, generator=generator,
                          device=ids.device)
    out = torch.where(selected & (v < probs[0]), mask_id, ids)
    out = torch.where(selected & (v >= probs[0]) & (v < probs[0] + probs[1]),
                      noise, out)
    return out, torch.where(selected, ids, -100)
```

我们把一百万个词元编号送过这一破坏并计数。

```{.python .input #bert-mlm-stats}
%%tab pytorch
g = torch.Generator().manual_seed(0)
ids = torch.randint(50_000, (10_000, 100), generator=g)  # ordinary tokens
ids[:, 0], ids[:, -1] = tok.cls_token_id, tok.sep_token_id
X, labels = d2l.mlm_corrupt(ids, tok.mask_token_id, len(tok),
                            tok.all_special_ids, generator=g)
special = torch.isin(ids, torch.tensor(tok.all_special_ids))
sel = labels != -100
masked, kept = X[sel] == tok.mask_token_id, X[sel] == ids[sel]
shares = {'selected, of ordinary tokens': sel[~special].float().mean(),
          '[MASK], of selected': masked.float().mean(),
          'random, of selected': (~masked & ~kept).float().mean(),
          'kept, of selected': kept.float().mean()}
shares = {k: v.item() for k, v in shares.items()}
print(pd.Series(shares).round(4).to_string())
print('special tokens selected:', (sel & special).sum().item())
assert not (sel & special).any() and all(abs(shares[k] - v) < 2e-3 for k, v
                                         in zip(shares, (0.15, 0.8, 0.1, 0.1)))
```

计数与规则相符到百分之一的一小部分。因此全部词元的 12% 显示 `[MASK]`，只有 1.5% 是模型必须认出为错的随机词元。这些比例是 BERT 的，并非神圣：
ModernBERT 预训练时选出 30% 的词元。这两个理由也不像听起来那么重。在 BERT 自己的消融（ablation）里，微调
对这一混合“出人意料地稳健”；把每个被选中的词元都掩掉，主要在词元向量不经微调、作为固定
特征用于标注名字时才有害 :cite:`Devlin.Chang.Lee.ea.2018`。

### BERT 的后继（Successors of BERT）

BERT 还有第二项预训练目标，*下一句预测*（next-sentence prediction），从 `[CLS]` 的最终向量读出：第二段文本在来源里是否跟在第一段之后？它的后继丢掉了它。RoBERTa
:cite:`Liu.Ott.Goyal.ea.2019` 还在每次读一条序列时抽出新的掩码（正如每个批量调用一次 `mlm_corrupt` 所做的），并在远更多的文本上训练更久。RoBERTa 表明 BERT 是训练不足，而不是设计错误。另外两个改了目标。在 ELECTRA
:cite:`clark2019electra` 里，编码器在每个词元上判断一个小
生成器（generator）是否替换了它，因此每个位置都提供训练信号，而不是
15%。T5 :cite:`raffel2020exploring` 让解码器写出被掩掉的片段，并把每项任务都变成文本进、文本出，这是朝上一章解码器迈出的一步。

ModernBERT 站在 RoBERTa 这一线上。它保留 BERT 的双向
注意力、特殊词元和掩码词元目标，没有下一句
预测，并按近期解码器的路子重建了块。那个块的细节（门控前馈层 GeGLU、:numref:`subsec_pos-rope` 的旋转位置、没有偏置项）可以在这里忘掉。与词元向量一起打印的配置里有两行要紧。分类头按均值池化，我们自己的
头将不得不尊重这一点。并且一个输入可以有 8,192 个词元，是 BERT 的 512 的十六倍。ModernBERT 安排注意力的方式使这样的长
输入更便宜，便宜多少很容易数。

### 交替注意力（Alternating Attention）

ModernBERT 从第一层起，每隔两层有一层是*全局*（global）的：每个
词元注意所有其他词元。其余层是*局部*（local）的：每个词元
只注意窗口 $w = 128$ 个位置之内的词元，两侧各 64 个，与 :numref:`sec_attention-at-scale` 的滑动窗口一样。

窗口省下多少？这个问题在下一节变得实际，
那一节编码数百个词元的段落。全局层给长度为 $T$ 个词元的输入的全部 $T^2$ 对位置打分，局部
层大约 $Tw$ 对。有 $n_g$ 个全局层和 $n_l$ 个局部层时，被打分的对，作为仅全局层会打分的份额，是

$$
s(T) = \frac{n_g T^2 + n_l T w}{(n_g + n_l) T^2} = \frac{n_g T + n_l w}{(n_g + n_l) T}.
$$
:eqlabel:`eq_lm_bert_attention_share`

对长输入，局部项消失，$s(T)$ 趋近
$n_g / (n_g + n_l)$，因此全局层决定代价。取
ModernBERT 的 $n_g = 8$、$n_l = 14$ 和 $w = 128$，份额不能落到
8/22 以下，略高于三分之一，公式在 $T = 8{,}192$ 时给出 0.37。
该单元从布尔窗口掩码计数这些对。

```{.python .input #bert-attention-cost}
%%tab pytorch
glob = [i for i, t in enumerate(c.layer_types) if t == 'full_attention']
n_g, n_l = len(glob), c.num_hidden_layers - len(glob)
w, half = c.local_attention, c.local_attention // 2  # |i - j| <= 64
print('global layers:', glob)
rows = {}
for T in (512, 8192):
    band = torch.ones(T, T, dtype=torch.bool).triu(-half).tril(half)
    pairs = n_g * T * T + n_l * band.sum().item()  # summed over layers
    rows[T] = {'pairs, global layer': T * T, 'pairs, local layer':
               band.sum().item(), 'share of full, counted':
               pairs / (c.num_hidden_layers * T * T), 'share, formula':
               (n_g * T + n_l * w) / ((n_g + n_l) * T)}
print(pd.DataFrame.from_dict(rows, orient='index').round(3).to_string())
```

计数在 8,192 个词元处与公式一致。在 512 个词元处，窗口
已经把对数减半。（那里的计数略低于
公式，因为窗口在输入两端被截断。）在短
输入上什么也省不下。当 $T$ 至多为 65 时，两侧各 64 个词元的窗口覆盖整个输入，而本节的句对
大约有 40 个词元。本节其余部分，交替注意力是
闲置的。

## 句子与句对分类（Sentence and Pair Classification）
:label:`subsec_lm_bert_heads`

### 池化头（The Pooled Head）

分类器需要每个输入一个向量，而编码器每个词元返回一个。BERT 使用 `[CLS]` 的最终向量，它的下一句
目标训练过它。ModernBERT 对词元上的最终向量取平均，去掉填充（padding）。它的配置记录了这一选择
（`classifier_pooling: mean`），Transformers 的序列分类器遵循
该字段，因此去读它，而不要假定 `[CLS]`。哪一种池化更好
不能靠论证了结。开始我们的头的稠密层和归一化
来自掩码词元头，那个头是在一次一个词元的向量上训练的。对词元取均值对它们来说，与 `[CLS]` 的向量一样新，那个头从未给后者打过分，因此两种池化开始时都没有
优势，只有实验能决定（练习
:exref:`ex_lm_bert-pooling`）。

令 $\mathbf{h}_1, \ldots, \mathbf{h}_T$ 为 $T$ 个非填充词元的最终向量。头把它们的均值映到每个类别一个 logit：

$$
\bar{\mathbf{h}} = \frac{1}{T} \sum_{t=1}^{T} \mathbf{h}_t, \qquad
\mathbf{z} = \mathbf{W}_\textrm{c}\, \textrm{LN}\big(\textrm{GELU}(\mathbf{W}_\textrm{d} \bar{\mathbf{h}})\big) + \mathbf{b}_\textrm{c}.
$$

那是一次均值、一个大小为
$768 \times 768$ 的稠密层 $\mathbf{W}_\textrm{d}$、一个 GELU、一次层归一化（layer norm），以及带偏置
$\mathbf{b}_\textrm{c}$ 到 logit 的线性映射。（最后映射之前的暂退法（dropout）层是闲置的：这里它的比率为零，ModernBERT 的全部暂退法
比率也都是零。）`PooledClassifier` 计算这一点，并把首词元池化作为
需要右侧填充的选项。它的子模块带着
Transformers 的 `ModernBertForSequenceClassification` 的名字，因此把那个模型的
权重装进我们的，只是改名的事。

```{.python .input #bert-pooled-classifier}
%%tab pytorch
#@save
class PooledClassifier(nn.Module):
    """A sentence or sentence-pair classifier on an encoder: the final
    hidden states pooled (the mean over the attention mask, or the first
    token), then dense, GELU, layer norm, dropout and a linear map to
    num_labels logits. Biases and the norm follow the encoder's
    configuration, as in Transformers' ModernBERT head."""
    def __init__(self, encoder, num_labels, pooling='mean', dropout=0.0):
        super().__init__()
        if pooling not in ('mean', 'cls'):
            raise ValueError(f'unknown pooling: {pooling!r}')
        c = encoder.config
        bias, d = getattr(c, 'classifier_bias', True), c.hidden_size
        self.encoder, self.pooling = encoder, pooling
        self.head = nn.Module()
        self.head.dense = nn.Linear(d, d, bias=bias)
        self.head.norm = nn.LayerNorm(d, eps=getattr(c, 'norm_eps', 1e-5),
                                      bias=getattr(c, 'norm_bias', True))
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(d, num_labels)
        p = next(encoder.parameters())  # the head lives where the encoder is
        self.head.to(p.device, p.dtype)
        self.classifier.to(p.device, p.dtype)

    def forward(self, input_ids, attention_mask):
        H = self.encoder(input_ids=input_ids,
                         attention_mask=attention_mask).last_hidden_state
        if self.pooling == 'cls':
            if not attention_mask[:, 0].all():
                raise ValueError('cls pooling needs right padding')
            h = H[:, 0]
        else:  # padding positions do not count
            m = attention_mask.unsqueeze(-1).to(H.dtype)
            h = (H * m).sum(1) / m.sum(1)
        h = self.head.norm(F.gelu(self.head.dense(h)))
        return self.classifier(self.drop(h))
```

同一个编码器服务本节的三项任务。只有输入和
头改变（:numref:`tab_lm_bert_heads` 和
:numref:`fig_lm_encoder_heads`）。

:一个编码器，三个头。每个头都以预训练掩码词元头的稠密层、GELU 和归一化开始。
:label:`tab_lm_bert_heads`

| 任务 | 输入 | 读取的向量 | 输出 |
|---|---|---|---|
| 句子（SST-2） | `[CLS] sentence [SEP]` | 词元上的均值 | 2 个 logit |
| 句对（MNLI） | `[CLS] premise [SEP] hypothesis [SEP]` | 词元上的均值 | 3 个 logit |
| 标注（CoNLL-2003） | `[CLS]` 句子及其邻居 `[SEP]` | 每个词的第一个词元 | 每个词 9 个 logit |

![一个预训练编码器和三个头，各自在自己的任务上微调。一个句子（上）和一个句对（中）在其词元上取平均，再经过稠密、GELU、归一化和线性层，得到两个或三个 logit。句对被联合读取，只有分隔符标出第二段文本从哪里开始。标注头（下）在每个词元上施加同样的层；每个词的标签坐在它的第一个词元上，带 $-100$ 的词元不被打分。Ġ 标记一个以空格开头的词元。](../img/mdl-lm-encoders-encoder-heads.svg)
:label:`fig_lm_encoder_heads`

我们将微调自己的 `PooledClassifier`，因此先核对它
算出的与库算出的一致。我们把 Transformers
序列分类器的权重，连同一个新的三路头，按改名后的键复制进一个 `PooledClassifier`。加载是严格的，因此若有任何名字对不上就会失败。然后我们在八个填充过的 MNLI
对上，以 fp32 和 bf16 比较两个模型的 logit。

```{.python .input #bert-head-check}
%%tab pytorch
mnli_val = pd.read_parquet(d2l.download_keyed('glue-mnli-validation-matched'))
torch.manual_seed(0)  # the head is new: any initialization serves
ref, _ = d2l.load_encoder(ENC, head='seq_cls', num_labels=3,
                          dtype=torch.float32)
clf = d2l.PooledClassifier(copy.deepcopy(encoder), 3,
                           pooling=ref.config.classifier_pooling)
clf.load_state_dict({k.replace('model.', 'encoder.', 1): v
                     for k, v in ref.state_dict().items()})
same = all(torch.equal(ref.head.state_dict()[k], v)
           for k, v in MLM_HEAD.items())
print('dense and norm as in the masked-token head:', same)
X = tok(list(mnli_val.premise[:8]), list(mnli_val.hypothesis[:8]),
        padding=True, truncation='only_first', max_length=MAXLEN['mnli'],
        return_tensors='pt').to(dev)
diff = {}
with torch.inference_mode():
    for dtype in (torch.float32, torch.bfloat16):
        ref, clf = ref.to(dtype), clf.to(dtype)
        diff[str(dtype)] = (ref(**X).logits - clf(**X)).abs().max().item()
print('max |logit difference|:', diff)
assert same and diff['torch.float32'] <= 1e-4 and diff['torch.bfloat16'] <= 2e-2
del ref, clf
d2l.lm_free()
```

两个差都是 0.0，比我们要求的更多。两个模型
在同一批量上按同样次序跑同样的运算，因此即便 bf16
也逐位一致。第一行输出还补充说，库的分类器
也从掩码词元头取它的稠密层和归一化，因此只有它的
最终映射是新的。

### 微调（Fine-Tuning）
:label:`subsec_lm_bert_finetune`

微调在带标签的例子上，用交叉熵（cross-entropy）损失训练编码器和头的每一个权重，短暂且步子小。配方里没有什么是深的，但全部都值得照抄。`finetune_classifier`
使用 AdamW :cite:`Loshchilov.Hutter.2019`，在权重矩阵上权重衰减（weight decay）0.01，学习率（learning rate）在前 10% 的步上线性上升，然后线性降到零，梯度（gradient）按范数 1 裁剪。
预热（warmup）和裁剪保护预训练权重，免受从随机开始的新层的大梯度。

我们以批量 32 训练两轮（epoch），或再多训到在小训练集上达到 300 个优化器步。对 100 个句子，那是
数据上的 75 遍。地板为何要紧，下面会测量。学习率在 $2 \times 10^{-5}$、$5 \times 10^{-5}$、
$8 \times 10^{-5}$ 和 $1.5 \times 10^{-4}$ 之中，于 2,000 个留出的训练
对上选择，从不在验证项目上选择。矩阵乘在
bf16 里跑，权重留在 fp32。每个批量填充到它自己
最长的例子，而不是填充到 128 个词元的上限，那样会把大部分
算术花在填充上。

fp32 权重、它们的梯度以及 AdamW 的两个矩估计，每个参数占 16
字节，对 1.49 亿个参数大约 2.4 GB。激活（activation）
还要另加，并随批量和长度增长（练习
:exref:`ex_lm_bert-memory`）。

```{.python .input #bert-finetune}
%%tab pytorch
#@save
def finetune_classifier(model, train, eval, lr, epochs, batch_size, seed,
                        warmup=0.1, device=None):
    """Fine-tune model on train, a list of (input_ids, label) or, for token
    tagging, (input_ids, labels) with a label per token (-100: not scored),
    then predict eval. model(input_ids=, attention_mask=) returns logits or
    an output with .logits. AdamW (weight decay 0.01 on matrices), linear
    warmup over the share warmup of the steps then linear decay, gradients
    clipped to norm 1, bf16 autocast on a GPU; each batch is padded to its
    longest sequence (with id 0: the attention mask hides it, so any id
    serves); seed fixes the data order (and dropout, if the model has
    any). Returns the training losses, the eval accuracy and predictions
    (a label per example, or per scored token), the training seconds and
    the peak GPU memory in GiB."""
    device = torch.device(device or ('cuda' if torch.cuda.is_available()
                                     else 'cpu'))
    cuda = device.type == 'cuda'

    def batches(data, order):
        for i in range(0, len(order), batch_size):
            rows = [data[j] for j in order[i:i + batch_size]]
            T = max(len(x) for x, _ in rows)
            X = torch.tensor([x + [0] * (T - len(x)) for x, _ in rows])
            M = torch.tensor([[1] * len(x) + [0] * (T - len(x))
                              for x, _ in rows])
            y = torch.tensor([y if isinstance(y, int) else
                              y + [-100] * (T - len(y)) for _, y in rows])
            yield X.to(device), M.to(device), y.to(device)

    def logits(X, M):
        with torch.autocast(device.type, torch.bfloat16, enabled=cuda):
            out = model(input_ids=X, attention_mask=M)
        return getattr(out, 'logits', out).float()

    model.to(device).train()
    torch.manual_seed(seed)  # dropout, if the model has any
    order = torch.Generator().manual_seed(seed)
    steps = epochs * math.ceil(len(train) / batch_size)
    n_warm = max(1, round(warmup * steps))
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {'params': [p for p in params if p.ndim >= 2], 'weight_decay': 0.01},
        {'params': [p for p in params if p.ndim < 2], 'weight_decay': 0.0}],
        lr=lr)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (
        (s + 1) / n_warm if s < n_warm else
        max(0.0, (steps - s) / max(1, steps - n_warm))))
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    t0, losses = time.perf_counter(), []
    for _ in range(epochs):
        perm = torch.randperm(len(train), generator=order).tolist()
        for X, M, y in batches(train, perm):
            loss = F.cross_entropy(logits(X, M).flatten(0, -2), y.flatten(),
                                   ignore_index=-100)
            loss.backward()
            nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            losses.append(loss.detach())
    if cuda:
        torch.cuda.synchronize(device)
    seconds = time.perf_counter() - t0
    model.eval()
    with torch.inference_mode():
        out = [(logits(X, M).argmax(-1), y)
               for X, M, y in batches(eval, range(len(eval)))]
    hits = sum(((p == y) & (y != -100)).sum().item() for p, y in out)
    total = sum((y != -100).sum().item() for _, y in out)
    preds = [v for p, y in out for v in (p.tolist() if y.ndim == 1 else [
        r[y_r != -100].tolist() for r, y_r in zip(p, y)])]
    return dict(loss=torch.stack(losses).tolist(),
                eval_acc=hits / total if total else float('nan'),
                eval_pred=preds, seconds=seconds,
                peak_gib=(torch.cuda.max_memory_allocated(device) / 2**30
                          if cuda else float('nan')))
```

### 数据与句对（Data and Sentence Pairs）

MNLI 句对输入有两个细节要紧，错了也不会报错。分隔符是边界的唯一标记，因此丢掉它或对调两段文本的流水线，会给模型一个它并未
微调过的输入。并且超过 128 个词元的
对从前提出发的末端切开
（`truncation='only_first'`）。若从这对的末端切开，它可能丢掉
决定标签的那个 “not”。

不同大小的训练集是同一置换的嵌套前缀，
每个模型都在同一批项目上打分：2,000 个 MNLI 验证对，以及
全部 872 个 SST-2 验证句子。MNLI 的标注员为每个前提的每个标签写了一个假设，因此共享前提的对并不
独立。因此我们的区间重采样整个前提
（:numref:`sec_lm_eval_suites`）。

```{.python .input #bert-data}
%%tab pytorch
def read(key):
    return pd.read_parquet(d2l.download_keyed(key))

def encode(task, df, hypothesis_only=False):
    """(input_ids, label) per row: a pair cut from the premise's end, a
    sentence (or a hypothesis alone) cut at MAXLEN."""
    if task == 'sst2' or hypothesis_only:
        text = df['hypothesis' if hypothesis_only else 'sentence'].str.strip()
        ids = tok(list(text), truncation=True, max_length=MAXLEN[task])
    else:
        ids = tok(list(df.premise.str.strip()), list(df.hypothesis.str.strip()),
                  truncation='only_first', max_length=MAXLEN[task])
    return list(zip(ids['input_ids'], df.label.tolist()))

def demonstrations(task, pool, draw, k=max(SHOTS)):
    """Demonstration set draw: k rows of pool, labels in round-robin order
    (rotated by draw), each label's rows from a slice no other draw uses;
    the first j rows are the j-shot set."""
    C = len(LABELS[task])
    per = -(-k // C)  # rows of each label a draw uses at most
    return pd.DataFrame([pool[pool.label == (draw + i) % C].iloc[
        draw * per + i // C] for i in range(k)])

train = {'mnli': read('glue-mnli-train'), 'sst2': read('glue-sst2-train')}
val = {'mnli': mnli_val.iloc[np.random.default_rng(0).permutation(
    len(mnli_val))], 'sst2': read('glue-sst2-validation')}
DATA = {}
for task, sizes in SIZES.items():
    perm = np.random.default_rng(0).permutation(len(train[task]))
    rows = train[task].iloc[perm[:max(sizes) + N_CARVE]]
    ev = val[task].iloc[:N_EVAL[task]]
    assert max(sizes) + N_CARVE + N_POOL <= len(perm)  # all disjoint
    pool = train[task].iloc[perm[-N_POOL:]]  # the permutation's end
    pool = pool[pool[{'mnli': 'premise', 'sst2': 'sentence'}[task]]
                .str.split().str.len() >= MIN_WORDS[task]]
    DATA[task] = {'perm': perm, 'train_df': rows.iloc[:max(sizes)],
                  'eval_df': ev, 'train': encode(task, rows.iloc[:max(sizes)]),
                  'carve': encode(task, rows.iloc[max(sizes):]),
                  'eval': encode(task, ev), 'eval_idx': ev.idx.tolist(),
                  'cluster': pd.factorize(ev.premise)[0] if task == 'mnli'
                  else None,  # MNLI: items that share a premise
                  'shots': [demonstrations(task, pool, d)
                            for d in range(max(DRAWS.values()))]}
assert all(x[0] == tok.cls_token_id and x[-1] == tok.sep_token_id and
           x.count(tok.sep_token_id) == 2 for part in ('train', 'carve', 'eval')
           for x, _ in DATA['mnli'][part])  # [CLS] a [SEP] b [SEP]
DATA['mnli']['hyp_train'] = encode('mnli', train['mnli'].iloc[
    DATA['mnli']['perm'][:N_HYP]], hypothesis_only=True)
DATA['mnli']['hyp_eval'] = encode('mnli', DATA['mnli']['eval_df'],
                                  hypothesis_only=True)
print(pd.DataFrame({task: {k: str(v) for k, v in {  # a column per task
    'largest subset': len(D['train']), 'carved (learning rate)':
    len(D['carve']), 'validation items': len(D['eval']),
    'cut at MAXLEN': sum(len(x) == MAXLEN[task] for x, _ in D['train']),
    'majority rate (validation)': D['eval_df'].label.value_counts(
        normalize=True).max().round(3), 'premises (validation)': 'n/a'
    if D['cluster'] is None else len(set(D['cluster']))}.items()}
    for task, D in DATA.items()}).to_string())
```

16,000 个训练对里只有 51 个丢掉前提的末端，没有
SST-2 句子被切开。一个忽略输入的分类器得到
*多数率*（majority rate），即最频繁标签的份额：MNLI 上 0.36，SST-2 上 0.51。下面每个准确率都应当对照这两条地板来读。

下一个单元的辅助函数里，只有 `finetune` 带着一个想法：每次运行
都从预训练的稠密层和归一化、以及从其种子初始化的新最终层开始。

```{.python .input #bert-run-defs}
%%tab pytorch
def pad(seqs):
    """Token-id lists padded to the longest, and the mask, on dev."""
    T = max(map(len, seqs))
    X = torch.tensor([s + [tok.pad_token_id] * (T - len(s)) for s in seqs])
    M = torch.tensor([[1] * len(s) + [0] * (T - len(s)) for s in seqs])
    return X.to(dev), M.to(dev)

def n_epochs(n):
    """EPOCHS passes over n examples, or more for at least MIN_STEPS
    optimizer steps."""
    return max(EPOCHS, math.ceil(MIN_STEPS / math.ceil(n / BATCH)))

def finetune(task, train, ev, lr, seed):
    """A fresh copy of the encoder under the pretrained dense and norm
    and a new final layer, initialized as in Transformers from seed, trained
    for n_epochs(len(train)) epochs."""
    c = encoder.config
    model = d2l.PooledClassifier(copy.deepcopy(encoder), len(LABELS[task]),
                                 pooling=c.classifier_pooling)
    model.head.load_state_dict(MLM_HEAD)
    torch.manual_seed(seed)  # the new final layer
    std, cut = c.hidden_size ** -0.5, c.initializer_cutoff_factor
    nn.init.trunc_normal_(model.classifier.weight, std=std, a=-cut * std,
                          b=cut * std)
    nn.init.zeros_(model.classifier.bias)
    return model, d2l.finetune_classifier(model, train, ev, lr,
                                          n_epochs(len(train)), BATCH, seed)

def predict(model, data, batch_size=64):
    with torch.inference_mode():
        return torch.cat([model(*pad([x for x, _ in data[i:i + batch_size]]))
                          .argmax(-1) for i in range(0, len(data),
                                                     batch_size)]).tolist()

def ms_per_1k(f, n, warmup=3, repeats=10):
    with torch.inference_mode():
        return 1e6 * d2l.Benchmark(f, warmup, repeats).time / n

def write_json(obj):
    def write(path):
        with open(path, 'w') as f:
            json.dump(obj, f)
    return write

def save_ckpt(model, task):
    """A writer for the classifier as a zip: bf16 weights (safetensors),
    the encoder's configuration and the head's settings."""
    head = dict(num_labels=len(LABELS[task]), pooling=model.pooling,
                labels=LABELS[task], base=ENC, revision=encoder.revision)
    members = {'model.safetensors': save_safetensors({
        k: v.to(torch.bfloat16).contiguous().cpu()
        for k, v in model.state_dict().items()}),
               'config.json': model.encoder.config.to_json_string().encode(),
               'head.json': json.dumps(head).encode()}
    return lambda path: d2l.lm_write_zip(path, members)

def load_ckpt(path, dtype):
    with zipfile.ZipFile(path) as z:
        config = transformers.AutoConfig.for_model(**json.loads(
            z.read('config.json')))
        head, state = (json.loads(z.read('head.json')),
                       load_safetensors(z.read('model.safetensors')))
    model = d2l.PooledClassifier(transformers.AutoModel.from_config(
        config, attn_implementation='sdpa'), head['num_labels'],
                                 head['pooling'])
    model.load_state_dict(state)
    return model.to(dev, dtype).eval()
```

### 随机种子与样本量（Seeds and Sample Size）

编码器需要多少带标签的对？扫描在每项任务的四个大小上微调一个新的
编码器，每个三个种子。种子固定新
层的初始权重和批量的次序，此外别无其他，
因为 ModernBERT 不用暂退法。在这张网格旁边，该单元打印第二张，读自同一代码更早一次存下的运行，那次在每个大小上都训练两轮，这是固定轮数的常见默认。以
批量 32，250 个对的两轮是 16 个优化器步。一个带新随机层的模型，在 16 步里能学到什么？

```{.python .input #bert-sweep}
%%tab pytorch
if 'bert-sweep' in RERUN:
    t0 = time.perf_counter()
    out = {'config': CONFIG['bert-sweep'],
           'eval': {t: {'idx': D['eval_idx'], 'label': [y for _, y in D[
               'eval']]} for t, D in DATA.items()},
           'lr': {}, 'runs': [], 'hyp_only': [], 'timing': {}}
    for task, D in DATA.items():  # learning rate on the carved items
        nc, carved, best = len(D['carve']), {}, None
        y_carve = np.array([y for _, y in D['carve']])
        for lr in LRS:  # the validation items ride along (not used here)
            model, r = finetune(task, D['train'], D['carve'] + D['eval'],
                                lr, 0)
            carved[lr] = float(np.mean(np.array(r['eval_pred'][:nc]) ==
                                       y_carve))
            if best is None or carved[lr] > carved[best[0]]:
                best = (lr, model, r)
            del model
            d2l.lm_free()
        lr = best[0]
        out['lr'][task] = {'chosen': lr, 'carved_acc': list(carved.values())}
        for n in SIZES[task]:
            for seed in SEEDS:
                if (n, seed) == (max(SIZES[task]), 0):  # the chosen run
                    _, model, r = best
                    best, r['eval_pred'] = None, r['eval_pred'][nc:]
                    r['eval_acc'] = float(np.mean(np.array(r['eval_pred']) ==
                                                  out['eval'][task]['label']))
                else:
                    model, r = finetune(task, D['train'][:n], D['eval'], lr,
                                        seed)
                out['runs'].append(dict(
                    task=task, n=n, seed=seed, lr=lr, acc=r['eval_acc'],
                    pred=r['eval_pred'], seconds=r['seconds'],
                    peak_gib=r['peak_gib']))
                if (n, seed) == (max(SIZES[task]), 0):  # timed in bf16
                    model = model.to(torch.bfloat16)
                    X = pad([x for x, _ in D['eval'][:BATCH]])
                    out['timing'][task] = ms_per_1k(lambda: model(*X), BATCH)
                    if task == 'mnli':  # what the saved weights predict
                        out['ckpt_pred'] = predict(model, D['eval'])
                        d2l.lm_save_rerun(ARTIFACTS['bert-ckpt'][1],
                                          save_ckpt(model, task))
                del model
                d2l.lm_free()
    for seed in SEEDS:  # MNLI from the hypothesis alone
        model, r = finetune('mnli', DATA['mnli']['hyp_train'], DATA['mnli'][
            'hyp_eval'], out['lr']['mnli']['chosen'], seed)
        out['hyp_only'].append(dict(seed=seed, acc=r['eval_acc'],
                                    pred=r['eval_pred']))
        del model
        d2l.lm_free()
    out['minutes'] = (time.perf_counter() - t0) / 60
    d2l.lm_save_rerun(ARTIFACTS['bert-sweep'][1], write_json(out))
    print(f'regenerated in {out["minutes"]:.1f} min; {d2l.lm_peak()}')
SWEEP = read_result('bert-sweep')
assert all(SWEEP['eval'][t]['idx'] == D['eval_idx'] for t, D in DATA.items())
runs = pd.DataFrame(SWEEP['runs'])
grid = runs.groupby(['task', 'n']).acc.agg(['mean', 'min', 'max'])
grid['range'] = grid['max'] - grid['min']
print('learning rates:', {t: v['chosen'] for t, v in SWEEP['lr'].items()})
with open(d2l.lm_registered('lm-enc-bert-sweep-v1')) as f:  # the common
    old = pd.DataFrame(json.load(f)['runs'])  # default: 2 epochs at every size
old = old.groupby(['task', 'n']).acc.agg(['mean', 'min', 'max'])
grid['steps'] = [n_epochs(n) * math.ceil(n / BATCH) for _, n in grid.index]
grid['2 epochs: steps'] = [EPOCHS * math.ceil(n / BATCH) for _, n in grid.index]
grid['mean '], grid['range '] = old['mean'], old['max'] - old['min']
print(grid[['steps', 'mean', 'range', '2 epochs: steps', 'mean ', 'range ']]
      .to_string(float_format='{:.3f}'.format))
for task in SIZES:  # the seed range at the smallest size against size steps
    g, gain = grid.loc[task], np.diff(grid.loc[task, 'mean'])
    print(f'{task}: seed range at n = {g.index[0]}: {g["range"].iloc[0]:.3f}'
          '\n  gain from each size to the next: '
          + ', '.join(f'{x:.3f}' for x in gain)
          + f' (median {np.median(gain):.3f})')
```

两项任务都选了 $8 \times 10^{-5}$，网格之内的一个值。至少
300 步时（左列），准确率随数据稳步上升。SST-2
从 100 个句子的 0.67 爬到 8,000 个的 0.93，MNLI 从 250
个对的 0.44，经过 0.63 和 0.76，到 16,000 个的 0.84。情感从
数百个例子里学会，推断从数千个里学会。

右列展示 16 步能做什么，几乎什么也做不了。250 个对的两轮达到 0.38，几乎不高于多数率。1,000
个对、64 步时，均值是 0.47，三个种子相距 0.16，
因为有些运行已经开始学会任务，另一些还没有。给到 300
步，同样的 1,000 个对达到 0.63，种子一致到 0.02 以内。
看起来像种子噪声的大部分，其实是一次短到学不完的运行。

这个错误很容易犯。固定轮数在数据少时变成寥寥几步，而且没有任何东西警告我们。
:citet:`Mosbach.Andriushchenko.Klakow.2021` 把 BERT 在小数据集上微调那出名的
不稳定性，大部分追溯到优化，并发现
训练更多步去掉了大多数失败的运行。

在标签最少的地方，种子仍然要紧。在 MNLI 上，种子从未相距
超过大约 0.03，而从一个大小到下一个的中位增益是 0.13。然而在 100 个 SST-2 句子上，它们相距 0.10。那比
从 500 到 2,000 个句子的增益更大，尽管只有从
100 到 500 的增益的大约一半。这一范围里有多少是种子本身，有多少
来自对一百个句子的 75 遍，扫描分不开。
:citet:`Dodge.Ilharco.Schwartz.ea.2020` 在四项标准任务上为 BERT 发现了这样的散布：仅种子就把验证得分移动得与
更新方法声称获得的差不多。两种微调方法在几百个
例子上各用一个种子比较，可能只是种子不同，或
训练了多久不同。

小范围也并不令人安心。两轮时，250 个 MNLI
对上的种子一致到 0.05 以内，但只是因为三个都坐在
多数率附近。种子之间的一致表明结果可复现。它
并不表明结果是好的。

仍有一项选择偏向大的大小：学习率每项任务选一次，在最大的大小上。不幸的是，为每个大小选择它
需要留出的标签，而只有 250 个带标签对的任务几乎没有可匀的
（练习 :exref:`ex_lm_bert-schedule`）。

存下的结果是不是这段代码算出的？两项现场核对说是。第一项重训网格的一项，1,000 个 MNLI 对、种子 0。

```{.python .input #bert-sweep-live}
%%tab pytorch
n, k = LIVE['n'], LIVE['items']
y = np.array(SWEEP['eval']['mnli']['label'][:k])
model, r = finetune('mnli', DATA['mnli']['train'][:n], DATA['mnli']['eval'][
    :k], SWEEP['lr']['mnli']['chosen'], 0)
reg = np.array(runs.query('task == "mnli" and n == @n and seed == 0')
               .pred.iloc[0][:k])
live = np.array(r['eval_pred'])
gap, bound = abs(np.mean(live == y) - np.mean(reg == y)), max(
    0.02, grid.loc[('mnli', n), 'range'])  # the stored seeds' spread
print(f'n = {n}, seed 0, {k} items: accuracy {np.mean(live == y):.3f} live, '
      f'{np.mean(reg == y):.3f} stored\n  (bound on the difference '
      f'{bound:.3f}); same prediction on {np.mean(live == reg):.3f}; '
      f'{r["seconds"]:.0f} s')
assert SMALL or gap <= bound
del model
d2l.lm_free()
```

现场运行逐项重复存下的那次。第二项核对加载
存下的分类器，以 bf16 保存，我们为下面的计时保留它。

```{.python .input #bert-ckpt-live}
%%tab pytorch
clf16 = load_ckpt(result_path('bert-ckpt'),
                  torch.bfloat16 if GPU else torch.float32)
k = LIVE['items']
y = np.array(SWEEP['eval']['mnli']['label'][:k])
trained = np.array(runs.query('task == "mnli" and seed == 0').sort_values(
    'n').pred.iloc[-1][:k])  # the fp32 weights at the end of training
pred = np.array(predict(clf16, DATA['mnli']['eval'][:k]))
agree = np.mean(pred == np.array(SWEEP['ckpt_pred'][:k]))
print(f'stored checkpoint, {k} items: accuracy {np.mean(pred == y):.3f}; '
      f'same prediction\n  as when it was saved on {agree:.3f}, as its fp32 '
      f'training run on {np.mean(pred == trained):.3f}\n  {d2l.lm_peak()}')
assert SMALL or agree >= 0.99
```

存下的分类器得 0.84，并重复它保存时所做的预测。对照训练结束时它的 fp32 权重，bf16 舍入
在一千个对里改变少数几个的答案。

### 仅假设探针（The Hypothesis-Only Probe）
:label:`subsec_lm_bert_hypothesis_only`

MNLI 上的 0.84 是阅读理解（reading comprehension）吗？一个简单测试去掉前提。一个
只看见假设的模型，无法知道它是否从它从未读过的前提推出，因此它应当得到多数率 0.36。
:citet:`Gururangan.Swayamdipta.Levy.ea.2018` 在当时的推断
数据集上跑了这一测试，发现得分远高于偶然。被要求写
矛盾的标注员常常写一个否定，如 “nobody” 或 “never”，而被要求写中性假设的常常加上前提
没有提到的细节。我们在 5,000 个仅假设上微调编码器，三个种子。

```{.python .input #bert-hypothesis-only}
%%tab pytorch
y = np.array(SWEEP['eval']['mnli']['label'])
majority = np.bincount(y).max() / len(y)
rows = {}
for r in SWEEP['hyp_only']:
    b = d2l.bootstrap_ci(np.array(r['pred']) == y,
                         cluster=DATA['mnli']['cluster'])
    rows[f'seed {r["seed"]}'] = {'accuracy': b.mean, 'CI low': b.ci[0],
                                 'CI high': b.ci[1]}
print(f'majority-class rate: {majority:.3f}')
print(pd.DataFrame(rows).T.round(3).to_string())
```

我们得到的并不是多数率。三个种子都达到大约 0.53，高出它大约
0.17，每个区间都从 0.50 或以上开始。模型在从未读过前提的情况下，把一半以上的对做对。因此完整
模型的 0.84 可以混合两种技能：比较两段文本，以及
认出标注员如何措辞每个标签，而单凭准确率无法
把它们分开。在本节的结果里，读基准（benchmark）时要记住的就是这一条。一个没有仅假设基线（baseline）就报告的推断得分，并不说明其中有多少是阅读。

## 词元标注（Token Tagging）
:label:`subsec_lm_bert_tagging`

### 词与子词词元（Words and Sub-Word Tokens）

池化头把词元向量平均掉。词元头给它们每一个分类，这正是每个词一个标签所需要的。CoNLL-2003 把它的新闻句子里的每个名字标为人（PER）、地点（LOC）、组织
（ORG）或其他（MISC）。我们加载的副本使用 *IOB2* 方案：名字的第一个词得到 `B-` 及其类型，名字的其他词得到
`I-` 和类型，所有其他词得到 `O`，一共九个标记。

有一个复杂之处。标签属于词，而分词器可能
把一个词拆成几个词元。通常的规则，也是我们的，把词的
标签给它的第一个词元，把 $-100$ 给其余的，因此损失跳过它们，
一个词的预测在它的第一个词元上读取。

```{.python .input #bert-align}
%%tab pytorch
#@save
def align_token_labels(word_ids, word_labels, scheme='first'):
    """Token labels from word labels; word_ids gives each token's word
    (None for a special token). scheme='first' labels the first sub-token
    of each word and gives the others -100 (not scored); 'all' gives every
    sub-token its word's label."""
    if scheme not in ('first', 'all'):
        raise ValueError(f'unknown scheme: {scheme!r}')
    labels, prev = [], None
    for w in word_ids:
        first = w is not None and w != prev
        labels.append(word_labels[w] if first or (
            w is not None and scheme == 'all') else -100)
        prev = w
    return labels
```

CoNLL-2003 以带标记的词列表到来。我们用空格把词连起来，对文本分词，并通过每个词元覆盖的字符把它映到它的词。分词器自己对词的观念不行：它
在标点处切开，因此 “U.S.” 会被算成四个词。

```{.python .input #bert-conll-data}
%%tab pytorch
conll = {s: d2l.read_jsonl(d2l.download_keyed(f'conll2003-{s}'))
         for s in ('train', 'valid')}
with open(d2l.download_keyed('conll2003-labels')) as f:
    id2label = {i: name for name, i in json.load(f).items()}

def encode_words(words, tags):
    """Token ids of the words joined by spaces, each token's word (through
    its character offsets), and the aligned token labels."""
    word_of_char = np.repeat(np.arange(len(words)), [len(w) + 1 for w in words])
    enc = tok(' '.join(words), return_offsets_mapping=True)
    word_ids = [None if s == e else int(word_of_char[e - 1])
                for s, e in enc['offset_mapping']]
    return enc['input_ids'], word_ids, d2l.align_token_labels(word_ids, tags)

TAGGED = {s: [encode_words(w, t) for w, t in zip(df.tokens, df.tags)]
          for s, df in conll.items()}
assert all(sum(l != -100 for l in labels) == len(t) for s, df in conll.items()
           for (_, _, labels), t in zip(TAGGED[s], df.tags))  # a label per word
print({s: len(v) for s, v in TAGGED.items()}, 'sentences')
i = next(i for i, (x, w, _) in enumerate(TAGGED['train'])  # a word split up
         if len(x) < 14 and len(set(w)) < len(w) - 1)
x, w, labels = TAGGED['train'][i]
print(pd.DataFrame({'token': tok.convert_ids_to_tokens(x),
                    'word': ['-' if v is None else v for v in w],
                    'label': [id2label.get(l, '-') for l in labels]}
                   ).T.to_string(header=False))
```

训练集有 14,041 个句子，验证集 3,250 个。在
例子里，“Blackburn” 变成 `ĠBlack`，它带着 `I-PER`，以及 `burn`，
后者不被打分。

### 片段 F1（Span F1）

按词的准确率会是糟糕的度量。大多数词落在任何名字之外，
一个处处回答 `O` 的标注器看起来会很好。共享任务
改为给整个名字打分：一个预测的名字只有在其
类型和两端都与标注里的名字匹配时才算正确，那个名字是*金标准*（gold）名字。
*精确率*（precision）是预测名字中正确的份额，*召回率*（recall）是
金标准名字中被找到的份额，*片段 F1*（span F1）是它们的调和平均。有一条
约定需要小心。`O` 之后的 `I-` 标记，或另一
类型的标记之后的 `I-`，开始一个新名字，官方打分器和库 `seqeval`
就是这样计数的。

```{.python .input #bert-span-f1}
%%tab pytorch
#@save
def span_f1(pred_tags, gold_tags, id2label):
    """Entity-level precision, recall and F1 of IOB2 tag sequences (a list
    of label ids per sentence), counted as conlleval and seqeval count
    them: an entity starts at a B- tag, or at an I- tag after O or after
    another type, and a predicted entity is correct if its type and both
    ends match; per_type holds the three numbers per entity type."""
    def entities(seqs):
        found = set()
        for s, seq in enumerate(seqs):
            start, kind = None, None
            for i, t in enumerate([id2label[t] for t in seq] + ['O']):
                bio, _, typ = t.partition('-')
                if start is not None and (bio != 'I' or typ != kind):
                    found.add((kind, s, start, i))
                    start = None
                if bio == 'B' or (bio == 'I' and start is None):
                    start, kind = i, typ
        return found

    def prf(pred, gold):
        tp = len(pred & gold)
        p = tp / len(pred) if pred else 0.0
        r = tp / len(gold) if gold else 0.0
        return dict(precision=p, recall=r, f1=2 * p * r / (p + r) if tp
                    else 0.0)
    pred, gold = entities(pred_tags), entities(gold_tags)
    kinds = sorted({e[0] for e in pred | gold})
    return dict(**prf(pred, gold), per_type={k: prf(
        {e for e in pred if e[0] == k}, {e for e in gold if e[0] == k})
        for k in kinds})
```

### 词元头（The Token Head）

Transformers 的词元分类器在每个位置施加句子头的稠密层、GELU
和归一化，然后线性映射到九个标记。然而，单独一个句子并不是 BERT 的标注器所读的全部。它的作者把每个
句子与同一篇新闻文章里周围的文本一起送入，即
“最大文档上下文”（maximal document context）:cite:`Devlin.Chang.Lee.ea.2018`，使得一个
名字可以借用文章先前对它所说的内容。我们的
CoNLL-2003 副本并不标记一篇文章在哪里结束，因此我们把每个句子放在文件里它的邻居中间，轮流在前加一个、在后加一个，
直到窗口持有 256 个词元。只有中间的句子带着
标签；它的邻居得到 $-100$，被读但不被打分。

```{.python .input #bert-conll-context}
%%tab pytorch
def with_neighbours(df, budget=CONTEXT):
    """Each sentence of df among its neighbours, added alternately before
    and after while the window stays within budget tokens; only the
    sentence itself is labeled, its neighbours get -100."""
    sents, tags = df.tokens.tolist(), df.tags.tolist()
    n_tok = [len(tok(' '.join(w), add_special_tokens=False)['input_ids'])
             for w in sents]
    windows = []
    for i in range(len(sents)):
        lo, hi, total = i, i + 1, n_tok[i] + 2  # with [CLS] and [SEP]
        grown = True
        while grown:
            grown = False
            if lo > 0 and total + n_tok[lo - 1] <= budget:
                lo, total, grown = lo - 1, total + n_tok[lo - 1], True
            if hi < len(sents) and total + n_tok[hi] <= budget:
                hi, total, grown = hi + 1, total + n_tok[hi], True
        words = [w for k in range(lo, hi) for w in sents[k]]
        labels = [t if k == i else -100 for k in range(lo, hi)
                  for t in tags[k]]
        windows.append((*encode_words(words, labels), (lo, hi)))
    return windows

INPUTS = {'sentence': TAGGED, 'context': {
    s: with_neighbours(df) for s, df in conll.items()}}
assert all(sum(l != -100 for l in w[2]) == len(t) for s, df in conll.items()
           for w, t in zip(INPUTS['context'][s], df.tags))  # labels: middle
print('tokens per input, training set: ' + ', '.join(
    f'{k} {np.mean([len(w[0]) for w in v["train"]]):.0f}'
    for k, v in INPUTS.items()))
words = conll['valid'].tokens.tolist()
i = next(i for i, w in enumerate(words) if w[:5] == [
    'Texas', "'s", 'lead', 'over', 'Seattle'])
x, _, _, (lo, hi) = INPUTS['context']['valid'][i]
print(f'validation sentence {i}: a window of {len(x)} tokens, sentences '
      f'{lo} to {hi - 1}')
for k in range(i - 2, i + 2):
    d2l.print_wrapped(('>> ' if k == i else '   ') + ' '.join(words[k]),
                      width=96)
```

一个窗口持有大约 250 个词元，而单独一个句子是 22 个，因此在
每一轮里，一个句子大约被读十一次：一次作为它自己窗口里带标签的
中间，其余时候作为邻居的上下文。打印出的窗口展示邻居提供了什么。单独读时，“Texas 's lead
over Seattle in the West increased to six” 可能是关于两座城市。再往前
一句，Cleveland 在美国联盟中区领先 White Sox，而 Seattle 是一支棒球队。

我们用同一函数微调两轮。学习率
与句子任务一样选择，在同样四个比率之中，于从训练集划出的 2,000 个
句子上，从不在验证项目上。
选择它的那些运行在另外 12,041 个句子上训练。上面的扫描每个比率用一个种子决定；这里每个比率由三个种子的平均片段 F1
打分。在选定的比率上，标注器随后在全部 14,041 个
句子上训练。该单元现场训练种子 0，并把它的片段 F1 与
三个存下的种子以及与 `seqeval` 比较。

```{.python .input #bert-tagging}
%%tab pytorch
def train_tagger(seed, train, valid, lr):
    torch.manual_seed(seed)  # the new token head
    tagger, _ = d2l.load_encoder(ENC, head='token_cls', num_labels=len(
        id2label), dtype=torch.float32)
    r = d2l.finetune_classifier(tagger, [(w[0], w[2]) for w in train],
                                [(w[0], w[2]) for w in valid], lr, EPOCHS,
                                BATCH, seed)
    del tagger
    d2l.lm_free()
    return r

gold = conll['valid'].tags.tolist()
if 'bert-tagging' in RERUN:
    t0, out = time.perf_counter(), {'config': CONFIG['bert-tagging'],
                                    'carve': [], 'runs': []}
    carve = conll['train'].tags.tolist()[:N_CARVE]
    def run(inp, lr, seed, n_carve):  # the validation items ride along
        D = INPUTS[inp]
        r = train_tagger(seed, D['train'][n_carve:], D['train'][:n_carve] +
                         D['valid'], lr)
        p = r['eval_pred'][n_carve:]
        return dict(input=inp, lr=lr, seed=seed, seconds=r['seconds'],
                    peak_gib=r['peak_gib'], carve_f1=d2l.span_f1(
                        r['eval_pred'][:n_carve], carve, id2label)['f1']
                    if n_carve else None, **d2l.span_f1(p, gold, id2label),
                    pred=p)
    for lr in LRS:  # the rate, trained on all but the carve
        for seed in SEEDS:
            out['carve'].append(run('context', lr, seed, N_CARVE))
            del out['carve'][-1]['pred']
    out['lr'] = float(pd.DataFrame(out['carve']).groupby('lr').carve_f1
                      .mean().idxmax())  # the mean over the seeds
    for inp in ('context', 'sentence'):  # at that rate, all 14,041
        for seed in SEEDS:
            out['runs'].append(run(inp, out['lr'], seed, 0))
    out['minutes'] = (time.perf_counter() - t0) / 60
    d2l.lm_save_rerun(ARTIFACTS['bert-tagging'][1], write_json(out))
TAGGING = read_result('bert-tagging')
LR_TAG = TAGGING['lr']
if 'bert-tagging' in RERUN:  # seed 0 was just trained: its predictions
    r = {'eval_pred': next(x['pred'] for x in TAGGING['runs'] if (
        x['input'], x['seed']) == ('context', 0))}
else:
    r = train_tagger(0, INPUTS['context']['train'][:LIVE['tag_train']],
                     INPUTS['context']['valid'][:LIVE['tag_items']], LR_TAG)
gold = gold[:LIVE['tag_items']]
f1 = d2l.span_f1(r['eval_pred'], gold, id2label)
def names(seqs):
    return [[id2label[t] for t in s] for s in seqs]

oracle = seqeval_f1(names(gold), names(r['eval_pred']))
print(f'live, seed 0, {len(gold)} sentences: precision {f1["precision"]:.3f}, '
      f'recall {f1["recall"]:.3f}, F1 {f1["f1"]:.4f}; seqeval F1 {oracle:.4f}')
print(pd.DataFrame(f1['per_type']).round(3).to_string())

def names_of(tags):
    """(start, end, type) of each name in one sentence, as span_f1 counts."""
    out, start, kind = [], None, None
    for i, t in enumerate([id2label[t] for t in tags] + ['O']):
        bio, _, typ = t.partition('-')
        if start is not None and (bio != 'I' or typ != kind):
            out.append((start, i, kind))
            start = None
        if bio == 'B' or (bio == 'I' and start is None):
            start, kind = i, typ
    return out

words, found, other = conll['valid'].tokens.tolist(), [], []
for s, (g, p) in enumerate(zip(gold, r['eval_pred'])):
    pred = {(a, b): k for a, b, k in names_of(p)}
    for a, b, k in names_of(g):
        if k == 'ORG':  # each gold organization: what the tagger made of it
            found.append(pred.get((a, b), 'boundaries missed'))
            if found[-1] not in ('ORG', 'boundaries missed'):
                other.append((' '.join(words[s][a:b]), found[-1], s))
print(f'the {len(found)} gold ORG names, as tagged: ' + ', '.join(
    f'{k} {n}' for k, n in pd.Series(found).value_counts().items()))
for name, k, s in other[:3]:  # the first three tagged as another type
    d2l.print_wrapped(f'  {name} as {k}: {" ".join(words[s])}', width=96)
seeds_f1 = {x['seed']: x['f1'] for x in TAGGING['runs']
            if (x['input'], x['lr']) == ('context', LR_TAG)}
bound = max(0.01, np.ptp(list(seeds_f1.values())))  # the seeds' spread
print(f'stored, {len(seeds_f1)} seeds, with neighbours, learning rate '
      f'{LR_TAG:g}: F1 {min(seeds_f1.values()):.4f} '
      f'to {max(seeds_f1.values()):.4f},\n  seed 0 {seeds_f1[0]:.4f} (bound on '
      f'the live difference {bound:.3f})\n  {d2l.lm_peak()}')
assert abs(f1['f1'] - oracle) < 1e-9
assert SMALL or abs(f1['f1'] - seeds_f1[0]) <= bound
```

规则选了比率 $8 \times 10^{-5}$（我们下面再谈这一选择）。标注器找到大约 96% 的名字，它预测的名字中 95%
是对的，它大约 0.96 的片段 F1 等于 `seqeval` 的。三个存下的种子一致到第三位小数。人和地点几乎
解决，大约 0.98。组织仍略低于 0.95，而
国籍、事件和头衔的兜底 MISC 大约 0.9。这一切
来自每个词元一个向量上的一个小头，与编码器一起微调。没有人写过关于大写字母的规则，或一份城市名单。

组织出了什么问题？该单元跟随验证集的 1,341 个金标准
组织中的每一个。标注器找到其中大约 1,280 个。
它漏掉的六十来个里，大约一半没有两端相同的预测名字：名字被切得太短或太长，或根本没有被标注。其余被给了另一种类型，打印出的例子说明为什么。
三个都来自一篇关于一名美式橄榄球运动员退役的报道。
标注员把联盟标为组织，标注器称
它为其他名字；“the wonderful fans of Philadelphia” 对标注员是
球队的球迷，对标注器是城市的。一个仔细的
读者两种叫法都可以。

### 上下文与学习率（Context and the Learning Rate）

BERT 的论文报告其基础模型在这一
验证集上的片段 F1 为 96.4 :cite:`Devlin.Chang.Lee.ea.2018`。邻居和
学习率的选择对我们的贡献是什么？存下的运行回答
这两个问题，无需训练任何新东西。

```{.python .input #bert-tagging-ablation}
%%tab pytorch
tag_runs = pd.DataFrame(TAGGING['runs'])
by_lr = pd.DataFrame(TAGGING['carve']).groupby('lr')[['carve_f1', 'f1']]
print(f'with neighbours, trained on {len(conll["train"]) - N_CARVE:,} '
      f'sentences, {len(SEEDS)} seeds per rate:\n  span F1 on the {N_CARVE:,} '
      'carved sentences and on the validation set')
print(by_lr.agg(['mean', 'min', 'max']).to_string(
    float_format='{:.3f}'.format))
with open(d2l.lm_registered('lm-enc-bert-tagging-v1')) as f:  # first runs:
    v1 = json.load(f)  # sentences alone, a fixed rate
at = tag_runs[tag_runs.lr == LR_TAG].groupby('input').f1.agg(
    ['mean', 'min', 'max'])
at.index = [f'{k}, rate {LR_TAG:g}' for k in at.index]
at.loc[f'sentence, rate {v1["config"]["lr"]:g} (first runs)'] = \
    pd.Series([x['f1'] for x in v1['runs']]).agg(['mean', 'min', 'max'])
print(f'\ntrained on all {len(conll["train"]):,} sentences: validation '
      f'span F1 over {len(SEEDS)} seeds')
print(at.to_string(float_format='{:.3f}'.format))

def typed(pred):
    """Each gold name of the validation set as (its type, the type of a
    predicted name with the same two ends or None, sentence, start, end)."""
    return [(k, {(a, b): t for a, b, t in names_of(p)}.get((a, b)), s, a, b)
            for s, (g, p) in enumerate(zip(conll['valid'].tags, pred))
            for a, b, k in names_of(g)]

hit, typ = {}, {}
for inp, g in tag_runs[tag_runs.lr == LR_TAG].groupby('input'):
    typ[inp] = [typed(p) for p in g.pred]
    hit[inp] = np.array([[k == t for k, t, *_ in run] for run in typ[inp]])
    other = [sum(k == 'ORG' and t not in (None, 'ORG') for k, t, *_ in run)
             for run in typ[inp]]
    print(f'{inp}: gold ORG names given another type, {min(other)} to '
          f'{max(other)}')
fixed = hit['context'].all(0) & ~hit['sentence'].any(0)
lost = hit['sentence'].all(0) & ~hit['context'].any(0)
print(f'gold names right in every run with neighbours and in no run on '
      f'sentences alone: {fixed.sum()}; the reverse: {lost.sum()}')
for j in np.flatnonzero(fixed)[:5]:
    k, t, s, a, b = typ['sentence'][0][j]
    d2l.print_wrapped(f'  {" ".join(words[s][a:b])} is {k}, alone '
                      f'{t or "missed"}: '
                      f'{" ".join(words[s])}', width=96)
```

上表是比率的选择。在划出的句子上，两个
较高比率持平，0.941 和 0.940，在验证集上它们也
持平。最低比率 $2 \times 10^{-5}$ 落后两个多点，而 $5 \times 10^{-5}$，BERT 的常见默认，在验证集上大约半个
点。三个种子上的均值挑了
$8 \times 10^{-5}$，也就是扫描为两项句子任务所选的比率。由于
两个较高比率持平，这段代码的另一次运行可能挑另一个，验证集看不见任何代价。

下表分开两项改动；三行都在全部
14,041 个句子上训练。更好的比率单独把片段 F1 从 0.945 到 0.951
移到大约 0.952。把每个句子放在邻居中间再读，再加大约 0.6
个点，到 0.958，三个种子一致。组织获益最多：
有邻居时大约 35 个得到另一种类型，没有时大约 50 个。三十个
名字在每次有邻居的运行里都对、在没有邻居的运行里都不对，七个反过来。打印出的名字是单独句子
留下未决的那些。ATALANTA，在一条关于转会的标题里，可能是一个
地方；再往后两句，文章称它为意甲俱乐部。
Jamaica，在一份短跑成绩名单里，可能是一支队伍或一个国家。

因此我们最初的运行落后于 BERT，有两个原因。它们读每个
句子时没有周围的文章，而 BERT 的标注器有，
并且它们在事先固定的比率上训练，而不是选择。缺失的
上下文在两者中代价更大。这给 BERT 的
96.4 留下大约 0.6 个点，本节并不解释。我们的窗口可以跨过
一篇文章的末端，因为这份副本并不标记它；二者是不同的
模型，在不同文本上预训练；并且一个报告的数字也
带着它自己那些运行的运气。

## 编码器还是带提示的解码器（Encoder or Prompted Decoder）
:label:`subsec_lm_encoder_vs_decoder`

### 带提示的解码器（The Prompted Decoder）

现在我们可以回到开头的问题，让解码器上场。它
从提示里的 $k$ = 0、4 或 8 个已解出例子给验证项目打标签。与 :numref:`sec_lm_scoring` 一样，每个标签词（MNLI 的 `yes`、`maybe` 或
`no`，SST-2 的 `negative` 或 `positive`）轮流接到提示后面，每个词元对数概率最高的那个词胜出。
例子的选择移动少样本（few-shot）准确率，很像种子移动微调，
因此 8 次射击用三组互不相交的例子打分。

```{.python .input #bert-decoder}
%%tab pytorch
TIE = 0.5  # nats per token: margins bf16 moves when the batches differ

def query(task, row):
    if task == 'mnli':
        return (f'{row.premise.strip()}\nQuestion: {row.hypothesis.strip()} '
                'Yes, no, or maybe?')
    return row.sentence.strip()

def classify(task, k, rows, draw=0):
    """Scores (items, labels): each label word's log-probability per token
    after a prompt with k demonstrations of set draw."""
    demos = [(query(task, r), VERBAL[task][r.label])
             for r in DATA[task]['shots'][draw].iloc[:k].itertuples()]
    prompts = [d2l.fewshot_prompt(demos, query(task, r), fmt=FMT[task])
               for r in rows.itertuples()]
    return d2l.score_choices(dec, dtok, prompts, [' ' + v for v in VERBAL[
        task]], norm='token', batch_size=16).numpy()

dec, dtok = d2l.load_hf(DEC, dtype=torch.bfloat16 if GPU else torch.float32)
if 'bert-decoder' in RERUN:
    out = {'config': CONFIG['bert-decoder'],
           'eval': {t: D['eval_idx'] for t, D in DATA.items()},
           'pred': {}, 'timing': {}}
    for task, D in DATA.items():
        scores = {k: [classify(task, k, D['eval_df'], d)
                      for d in range(DRAWS[k])] for k in SHOTS}
        out['pred'][task] = {k: [s.argmax(-1).tolist() for s in v]
                             for k, v in scores.items()}
        if task == 'mnli':  # for the live check
            out['scores'] = np.round(scores[8][0], 4).tolist()
        out['timing'][task] = {k: ms_per_1k(lambda: classify(
            task, k, D['eval_df'].iloc[:BATCH]), BATCH, 1, 3) for k in SHOTS}
    d2l.lm_save_rerun(ARTIFACTS['bert-decoder'][1], write_json(out))
DECODER = read_result('bert-decoder')
assert all(DECODER['eval'][t] == D['eval_idx'] for t, D in DATA.items())
rows = {}
for task in DATA:
    for k in SHOTS:
        for d, pred in enumerate(DECODER['pred'][task][str(k)]):
            b = d2l.bootstrap_ci(np.array(pred) == np.array(SWEEP['eval'][
                task]['label']), cluster=DATA[task]['cluster'])
            rows[task, k, d] = {'accuracy': b.mean, 'CI low': b.ci[0],
                                'CI high': b.ci[1]}
print(pd.DataFrame(rows).T.rename_axis(['task', 'shots', 'draw']).round(3)
      .to_string())
print('MNLI, 8 shots, the three draws together: gold (rows) and predicted')
gold = np.tile(SWEEP['eval']['mnli']['label'], DRAWS[8])
print(pd.crosstab(pd.Categorical(gold, range(3)).rename_categories(
    LABELS['mnli']), pd.Categorical(np.concatenate(DECODER['pred']['mnli'][
        '8']), range(3)).rename_categories(LABELS['mnli']),
                  dropna=False).rename_axis(index=None, columns=None))
m = LIVE['dec_items']
live = classify('mnli', 8, DATA['mnli']['eval_df'].iloc[:m])
reg = np.array(DECODER['scores'][:m])
top2 = np.sort(reg, -1)[:, -2:]
clear = top2[:, 1] - top2[:, 0] > TIE  # not a near tie
agree = np.mean(live.argmax(-1)[clear] == reg.argmax(-1)[clear])
print(f'live, 8 shots, {m} MNLI items: largest score change '
      f'{np.abs(live - reg).max():.4f} nats per token\n  {np.sum(~clear)} '
      f'near ties (margin <= {TIE}); same prediction on {agree:.3f} of the '
      f'others\n  {d2l.lm_peak()}')
assert SMALL or agree == 1.0
```

在 SST-2 上，解码器没有例子时从 0.71 起步，四个或八个时达到大约 0.94。它在整个预训练里都遇见过这项任务，几个
例子就足以告诉它指的是哪项任务。在 MNLI 上，它没有例子时达到 0.40，
略高于多数率，四个或八个时达到 0.62 到 0.65，其中八个并不比四个更好。MNLI 把哪些对称为
蕴涵、中性或矛盾，是其标注员的约定，而
八个例子只传达了其中一部分。混淆计数展示是哪一部分。
在三组例子上，解码器把大约 850 个蕴涵对
和大约 450 个矛盾称为中性，并把大约 300 个中性对
称为蕴涵、大约 400 个称为矛盾。它把蕴涵当成
矛盾，或反过来，少于 200 次：它几乎全部
错误都关于 “maybe” 从哪里开始。

最后几行通过再次现场给 8 次射击的 MNLI 项目打分，核对存下的得分。在 bf16 里，一个得分轻微依赖于批量里的其他项目
（:numref:`sec_lm_scoring`），因此核对把*近乎平局*（near tie）放到一边：两个最佳标签相差至多每个词元 0.5 奈特（nat）的项目，并要求
其他每个预测都重复。在 GPU 上，现场批量就是存下的
那些，没有得分移动超过每个词元 0.0001 奈特，即存下
值的舍入。124 个近乎平局之外的每个预测都重复。

### 词计数上的基线（Baselines on Word Counts）

预训练究竟是否必要？经典地板是词
计数上的朴素贝叶斯（naive Bayes）（:numref:`sec_mdl-naive_bayes`），它在类别已知之后把一段文本的词当作
独立，因此训练就是计数，预测就是相乘。一个对变成两个词袋（bag-of-words），前提
词和假设词用前缀分开。

```{.python .input #bert-naive-bayes}
%%tab pytorch
words = CountVectorizer().build_analyzer()  # lowercase words

def bag(task, df):
    if task == 'sst2':
        return [words(s) for s in df.sentence]
    return [['p:' + w for w in words(p)] + ['h:' + w for w in words(h)]
            for p, h in zip(df.premise, df.hypothesis)]

NB = {}
for task, D in DATA.items():
    for n in SIZES[task]:
        vec = CountVectorizer(analyzer=lambda ws: ws)
        X = vec.fit_transform(bag(task, D['train_df'].iloc[:n]))
        nb = MultinomialNB().fit(X, D['train_df'].label.iloc[:n])
        NB[task, n] = nb.score(vec.transform(bag(task, D['eval_df'])),
                               D['eval_df'].label)
print(pd.Series(NB).unstack(0).round(3).to_string())
```

随着数据增长，朴素贝叶斯在 SST-2 上从 0.53 爬到 0.78，但在 MNLI 上只
从 0.38 到 0.42，几乎不高于多数率。词计数携带
情感。它们几乎不携带蕴涵，蕴涵取决于假设的词如何与前提的词相关，而两个词袋无法
表示这一点。

### 每个例子的代价（Cost per Example）

编码器每个 MNLI 对大约读 40 个词元。解码器对每一项都把八个
已解出例子再读一遍，并且读三遍，因为
`score_choices` 对每个标签词各跑一次提示。那是多少
算术？每个权重矩阵都乘每个词元的向量，每个权重对每个词元贡献一次乘和一次加。一个有 $N$ 个参数、其中 $N_\textrm{emb}$ 个在嵌入表里的模型，
因此在长度为 $T$ 个词元的例子上大约花费

$$
C = 2\, (N - N_\textrm{emb})\, T
$$
:eqlabel:`eq_lm_bert_flops`

次浮点运算。嵌入查找不是乘积。解码器的输出层与嵌入表共享，
只在被打分的少数位置上施加。注意力的 $T^2$
项在几百个词元时很小。因此代价随每个词元穿过的权重以及所读词元的个数增长。
`cost_per_example` 计算 :eqref:`eq_lm_bert_flops`。

```{.python .input #bert-cost}
%%tab pytorch
#@save
def cost_per_example(n_params, n_tokens, n_embed=0):
    """Forward FLOPs per example, 2 (n_params - n_embed) n_tokens: a
    multiply and an add per weight and token, embedding lookups excluded."""
    return 2 * (n_params - n_embed) * n_tokens
```

下一个单元在 bf16 下对 32 个 MNLI 项目给两个模型计时，并把
测得的比与估计比较。

```{.python .input #bert-timing}
%%tab pytorch
B = BATCH if GPU else 4  # decoder items timed
warm, reps = (3, 10) if GPU else (0, 1)
X = pad([x for x, _ in DATA['mnli']['eval'][:BATCH]])
items = DATA['mnli']['eval_df'].iloc[:B]
ms = {'encoder': ms_per_1k(lambda: clf16(*X), BATCH, warm, reps),
      'decoder': ms_per_1k(lambda: classify('mnli', 8, items), B,
                           min(warm, 1), max(1, reps // 3))}
demos = [(query('mnli', r), VERBAL['mnli'][r.label])
         for r in DATA['mnli']['shots'][0].iloc[:8].itertuples()]
tokens = {'encoder': X[1].sum(1).float().mean().item(),  # without padding
          'decoder': np.mean([sum(len(dtok(
    d2l.fewshot_prompt(demos, query('mnli', r), fmt=FMT['mnli']) + ' ' + v)
    ['input_ids']) for v in VERBAL['mnli']) for r in items.itertuples()])}
flops = {'encoder': d2l.cost_per_example(
    sum(p.numel() for p in clf16.parameters()), tokens['encoder'],
    clf16.encoder.get_input_embeddings().weight.numel()),
         'decoder': d2l.cost_per_example(
    sum(p.numel() for p in dec.parameters()), tokens['decoder'],
    dec.get_input_embeddings().weight.numel())}
print(pd.DataFrame({'tokens per example': tokens, 'GFLOPs per example':
                    {m: f / 1e9 for m, f in flops.items()},
                    'ms per 1,000, live': ms, 'ms per 1,000, stored': {
                        'encoder': SWEEP['timing']['mnli'],
                        'decoder': DECODER['timing']['mnli']['8']}}
                   ).round(1).to_string())
print(f'decoder / encoder: measured {ms["decoder"] / ms["encoder"]:.0f}x, '
      f'FLOPs {flops["decoder"] / flops["encoder"]:.0f}x; '
      f'{torch.cuda.get_device_name() if GPU else "CPU"}, attention '
      f'{clf16.encoder.config._attn_implementation}')
n_pad = X[0].shape[1]  # the encoder computes every padded position
q_only = np.mean([len(dtok(d2l.fewshot_prompt([], query('mnli', r),
                                                fmt=FMT['mnli']) + ' '
                           + VERBAL['mnli'][r.label])['input_ids'])
                  for r in items.itertuples()])  # 0 shots, one label word
print(f'encoder: the batch is padded to {n_pad} tokens, '
      f'{n_pad / tokens["encoder"]:.1f}x the tokens counted per pair')
q_flops = d2l.cost_per_example(sum(p.numel() for p in dec.parameters()),
                               q_only,
                               dec.get_input_embeddings().weight.numel())
print(f'decoder, the query alone with one label word: {q_only:.0f} tokens, '
      f'FLOPs {q_flops / flops["encoder"]:.0f}x the encoder')
for task in DATA:  # the stored timings of both tasks, 8 shots
    e, d = SWEEP['timing'][task], DECODER['timing'][task]['8']
    print(f'stored, {task}: encoder {e:,.0f}, decoder {d:,.0f} ms per 1,000; '
          f'decoder / encoder {d / e:.0f}x')
del dec, clf16
d2l.lm_free()
```

估计是两个因子的乘积。解码器每项读 1,543 个词元，
编码器读 40 个，大约 38 倍，并且每个词元穿过
大约 13 倍的权重（每个词元 2.8 对 0.22 GFLOPs）。
合起来接近编码器每个例子运算的 500 倍。
时钟只显示大约 100 倍，每千项不到半秒对大约 48
秒。每秒解码器算出的是编码器的四到五
倍。填充，词元计数把它漏掉了，
解释大约两倍的因子。编码器的批量填充到 87
个词元，即它最长的对，是每个对所计 40 个词元的 2.2 倍，而
编码器计算每个填充位置。其余来自短对的小矩阵
乘，它们让 GPU 部分闲置，而
解码器的长提示把它填满。

100 这个因子里有多少属于解码器，有多少属于我们
跑这一个的方式？有两部分是我们的。三个标签词是单个词元，
因此对提示跑一遍就可以给三个都打分。并且一个把共享已解出例子的键和值只算一次的服务器，只读它们
一次（练习 :exref:`ex_lm_bert-prefix`）。剩下的是查询：前提和假设周围加一个问题，再加上一个标签词。
输出把它计为 49 个词元，对编码器那一对的 40 个，每个
穿过 13 倍的权重，合起来是编码器运算的 16 倍。我们测得的因子大约是 100；缓存去不掉的因子是 16。在 SST-2 上，提示更短、标签词两个，
存下的计时把解码器放在大约编码器的 30 倍。微调过的解码器也会每个词元跑 13 倍的权重，并且它
会放弃使提示吸引人的东西：任务改变时没有训练运行。

### 学习曲线与交叉点（Learning Curves and Crossing Points）

图展示准确率对带标签例子（左）以及对每千个例子的秒数（右），两者都是对数尺度，MNLI 在上。标签花费
标注员的时间，八个已解出例子并不花费，这就是为什么左
面板对照带标签例子测量两个模型。带跨越
编码器的种子和解码器的三组 8 个已解出例子；在 0 和
4 次射击时，它们是一组的区间。虚线是多数
率。在左边，寻找编码器曲线升过 8 次射击带的那个大小。在右边，每个解码器点标着
它的射击次数，编码器的点是最大训练集上的那次运行。

```{.python .input #bert-curve}
%%tab pytorch
def correct(pred, task):
    return np.array(pred) == np.array(SWEEP['eval'][task]['label'])

def decoder_band(task, k):
    """Accuracy at k shots: mean, low, high over the demonstration sets, or
    the bootstrap interval of a single set."""
    preds = DECODER['pred'][task][str(k)]
    if len(preds) > 1:
        accs = [correct(p, task).mean() for p in preds]
        return np.mean(accs), min(accs), max(accs)
    b = d2l.bootstrap_ci(correct(preds[0], task), cluster=DATA[task]['cluster'])
    return b.mean, *b.ci

fig, axes = d2l.plt.subplots(2, 2, figsize=(8, 7))
for ax, task in zip(axes, ('mnli', 'sst2')):
    ylabel = {'mnli': 'MNLI', 'sst2': 'SST-2'}[task] + ' accuracy'
    acc = runs.query('task == @task').groupby('n').acc
    sizes, big = acc.mean().index.to_numpy(), acc.get_group(acc.mean().index[-1])
    dec_acc = {k: decoder_band(task, k) for k in SHOTS}
    series = {'encoder (seed range)': (acc.mean(), acc.min(), acc.max())}
    series |= {f'decoder, {k} shots' + (f' ({DRAWS[k]} sets)' if DRAWS[k] > 1
                                        else ''): tuple([v] * len(sizes) for v
                                                        in b)
               for k, b in dec_acc.items()}
    series['naive Bayes'] = ([NB[task, n] for n in sizes],) * 3
    majority = np.bincount(SWEEP['eval'][task]['label']).max() / len(
        SWEEP['eval'][task]['label'])
    d2l.plot_intervals(sizes, series, 'labeled examples', ylabel,
                       kind='band', xscale='log', reference=majority,
                       axes=ax[0])
    sec = [SWEEP['timing'][task] / 1e3] + [DECODER['timing'][task][str(
        k)] / 1e3 for k in SHOTS]  # x: one cost per model
    none = [np.nan] * len(SHOTS)
    d2l.plot_intervals(sec, {
        'encoder, largest training set': ([big.mean(), *none],
                                       [big.min(), *none], [big.max(), *none]),
        'decoder, 0, 4, 8 shots': tuple([np.nan] + [b[i] for b in
                                                    dec_acc.values()]
                                        for i in range(3))},
        'seconds per 1,000 examples', ylabel, xscale='log',
        reference=majority, axes=ax[1])
    for x, k, (y, _, _) in zip(sec[1:], SHOTS, dec_acc.values()):
        left = k == SHOTS[1]  # the middle point's label clears the last
        ax[1].annotate(f'{k} shots', (x, y), xytext=(-7 if left else 7, -4),
                       textcoords='offset points', fontsize='small',
                       ha='right' if left else 'left')
    ax[1].set_xlim(right=3 * max(sec))  # room for the last label
    ax[1].set_xscale('log')  # standard log ticks, not one per cost
for top, bottom in zip(*axes):  # the top row's legends serve both rows
    top.legend(fontsize='small')
    bottom.get_legend().remove()
axes[0][0].get_legend().remove()  # the curves' legend goes below the plots
fig.legend(*axes[0][0].get_legend_handles_labels(), loc='lower center',
           ncol=3, fontsize='small')
fig.subplots_adjust(bottom=0.16)
```

在右边的面板里，编码器远远坐在 8 次射击
解码器的左边，MNLI 上差两个数量级，SST-2 上超过一个，准确率相等或
更高。左边的面板需要更多小心。

编码器在哪里超过解码器？从图上读出的交叉
很容易就是我们希望的那个交叉，因此我们用一条严格规则，而不是
眼睛。规则把三个种子中的每一个与三组
例子中的每一组配对。对每一对，该单元计算准确率之差的成对
自助法（bootstrap）区间，它在同一批重采样项目上给两个模型打分（MNLI 上按前提），使得它们共有的难度
抵消。一个大小被*超过*，当

- 九个区间全部在编码器一侧排除零，并且
- 种子范围和各组上的范围都窄于平均
  差距。

*交叉点*（crossing point）是从它起每个更大的大小都被超过的最小大小。

```{.python .input #bert-crossing}
%%tab pytorch
def crossing(task):
    """Per size: the encoder against 8 shots for every (seed, demonstration
    set) pair; the crossing is the smallest size from which on every size
    is 'encoder ahead'."""
    cl, rows = DATA[task]['cluster'], {}
    decs = [correct(p, task) for p in DECODER['pred'][task]['8']]
    dec_range = np.ptp([d.mean() for d in decs])
    for n, group in runs.query('task == @task').groupby('n'):
        diffs = [d2l.paired_bootstrap(correct(p, task), d8, cluster=cl)
                 for p in group.pred for d8 in decs]
        accs, gap = group.acc.to_numpy(), np.mean([d.mean for d in diffs])
        signs = {int(np.sign(d.ci[0])) if d.ci[0] * d.ci[1] > 0 else 0
                 for d in diffs}
        clear = len(signs) == 1 and max(np.ptp(accs), dec_range) < abs(gap)
        rows[n] = {'seeds': len(accs), 'encoder': accs.mean(),
                   'seed range': np.ptp(accs), 'gap to 8 shots': gap,
                   'CIs from': min(d.ci[0] for d in diffs),
                   'CIs to': max(d.ci[1] for d in diffs), 'verdict': (
                       {1: 'encoder ahead', -1: 'decoder ahead'}[signs.pop()]
                       if clear and 0 not in signs else 'within noise')}
    table = pd.DataFrame(rows).T.infer_objects()
    ahead = (table.verdict == 'encoder ahead').to_numpy()
    on = np.logical_and.accumulate(ahead[::-1])[::-1]  # and every larger n
    return table, dec_range, table.index[on][0] if on.any() else None

for task in ('mnli', 'sst2'):
    table, dec_range, n = crossing(task)
    print(f'{task}: the encoder passes 8 shots from n = '
          f'{n or "none measured"} on\n  range over the {DRAWS[8]} '
          f'demonstration sets {dec_range:.3f}')
    print(table.to_string(float_format=lambda v: f'{v:.3f}'))
```

在 MNLI 上，解码器在 250 个对时明显领先。在 1,000 时二者持平：
平均差距到两位小数为零，九个区间向两侧各伸到 0.05。从 4,000 个对起，编码器在每一对里都领先，
先是 0.13，然后在 16,000 时是 0.21，因此交叉点是 4,000。在 SST-2 上
没有。解码器一直领先到 2,000 个句子，而在 8,000 时
剩下的 0.01 差距在噪声之内。编码器在情感上追上，
但没有超过。

这就是我们一开始那个问题的答案，它有两个
版本。在八个例子无法传达其约定的任务上，编码器需要大约一千个标签才能持平，几千个才能
领先。在解码器看见例子之前就已经大体知道的任务上，八
千个标签只把编码器带到持平。这条线跑在哪里，取决于
解码器已经知道这项任务的多少。代价则不然：在每个
大小上，编码器给一个 MNLI 对打标签大约只花我们
解码器所用时间的百分之一，并且即便对一个缓存其例子的解码器，也大约只花十六分之一的运算。

### 按情形选择（Choice by Situation）

:numref:`tab_lm_bert_when` 把这些测量变成建议。

:按情形，微调编码器或带提示的解码器。
:label:`tab_lm_bert_when`

| 情形 | 优先 | 因为 |
|---|---|---|
| 没有标签，或只有几百个 | 带提示的解码器 | 在 250 个 MNLI 对以及 100 到 2,000 个 SST-2 句子上，解码器领先 |
| 固定任务的数千个标签 | 微调编码器 | 在 MNLI 上，它在 1,000 个对时与 8 次射击持平，从 4,000 起领先；在 SST-2 上它在 8,000 时追上 |
| 许多项目、高吞吐 | 微调编码器 | 每个 MNLI 对大约是我们解码器时间的百分之一；即便缓存例子，也大约是运算的十六分之一 |
| 标签集经常改变 | 带提示的解码器 | 一个新标签是一条新提示，不是一次新训练运行 |
| 每个词一个标签 | 微调编码器 | 每个词元一个向量，由一个小头读取 |
| 必须写出或解释的答案 | 解码器 | 编码器的头输出固定标签集中的一个 |

开头的支持团队，对一组固定主题有数千条带标签消息，并且每小时有一万条新的，属于第二
和第三行。如果它的主题每月都变，它会属于
第四行。

本节每项任务都得到自己的模型，在自己的标签上训练。
搜索需要别的东西。一个问题必须与数百万个
段落比较，多到无法与每一个都在交叉编码器里配对，并且没有
标签集描述它将被问到的问题。它需要每段文本一个向量，计算一次，服务每一个问题。这个编码器
能否提供这样的向量，是 :numref:`sec_lm_text_embeddings` 的主题。

## 小结

一个从提示给文本打标签的解码器，对每一项都把已解出例子再读一遍，一旦任务固定、标签积累起来，这就浪费。
掩码词元编码器从两侧的文本为每个词元算出一个向量，一个小头与编码器的全部权重一起微调，把
这些向量变成每个句子、每个对或每个词一个标签。对照
带 8 个已解出例子的 Qwen3-1.7B，ModernBERT-base 在推断上大约 1,000 个带标签对时持平，从 4,000 起领先。按我们跑解码器的方式，它每个对大约只花百分之一的
时间，并且即便解码器缓存其例子，也大约只花十六分之一的运算。在
情感上，解码器大体已经知道，它只是追上。这样的数字带着两条
告诫：在很少例子上的一次微调运行，需要
足够的优化器步，种子才有意义；而一个从不读前提的模型，在 MNLI 上正确标注一半以上。
词元头以大约 0.96 的片段 F1 标注名字，比它在固定比率下单独读句子所达到的高出将近一个点；增益来自
把每个句子放在邻居中间读，正如 BERT 的作者所做的，以及来自
选择学习率。
提示适合标签少、任务在变的情形，微调编码器适合
标签数千、项目很多的固定任务。

## 练习

1. [code] **峰值内存与批量大小。** 在 4,000 个对上微调 MNLI 分类器
   一轮，批量大小 8、16、32 和 64。把每个
   批量填充到 128 个词元，使长度不变，并记录
   `finetune_classifier` 的 `peak_gib`。
    1. 把峰值拟合为批量大小的线性函数。把
       截距与权重、梯度和
       AdamW 矩的每个参数 16 字节比较，并把斜率与每条序列保留的激活估计比较：斜率对应每个词元、每一层多少个宽 768 或 1,152（ModernBERT 门控前馈层的宽度）的向量？
    1. 预测能装进 24 GB 卡的最大批量，并核对它。
    1. 在 autocast 下，大多数保存的激活是 bf16（层归一化以 fp32 运行并
       保存）。若全部以 fp32 保留，斜率会有多大，
       那时哪个批量能装下？
   :exlabel:`ex_lm_bert-memory`

1. **80/10/10 下的掩码词元损失。** 令 $p = 0.15$ 为被选中词元的份额，$V$ 为词表大小，$\mathcal{S}$ 为被选中的
   位置；损失是 $-\sum_{t \in \mathcal{S}} \log q_t(x_t)$，其中
   $q_t$ 是给定被破坏输入时模型在位置 $t$ 的分布。
    1. 证明损失关于未选中位置上 logit 的梯度为零。那么，这样一个
       位置上的向量究竟如何收到任何梯度？
    1. 一个位置显示普通词元 $v$，它在数据中的频率是
       $f$。作为 $f$、$p$ 和 $V$ 的函数，计算该位置被打分的概率，以及给定它被打分时其目标是 $v$ 的概率。对 $V = 50{,}368$ 各算一次，一次
       $f = 1/V$（词元均匀抽出，与计数份额的那个单元一样），一次 $f = 10^{-3}$。
    1. 用这一结果解释，为什么这样训练的模型在大多数位置以高概率预测它看见的
       词元，以及为什么这对微调有用。若每个被选中的词元都被换成
       `[MASK]`，损失会在显示 $v$ 的位置上教模型什么？

1. [code] **假设泄露了什么。** 只用 MNLI 假设词的词袋拟合朴素贝叶斯，使用朴素贝叶斯单元的向量化器
   以及仅假设编码器的 5,000 个训练假设。
    1. 把它每个类别的准确率与 :numref:`subsec_lm_bert_hypothesis_only` 的仅假设
       编码器比较。各自哪个类别预测得最好？
    1. 对每个类别列出比率
       $p(\textrm{word} \mid \textrm{class}) / p(\textrm{word})$ 最大的十个词。它们关于假设是如何写成的说明了什么？
    1. 在完整编码器做对的验证对上，仅假设编码器有多经常也做对？这对 0.84 中需要前提的那一份暗示什么？

1. [code] **首词元还是均值。** 用
   `pooling='cls'` 在 4,000 个 MNLI 对上微调 `PooledClassifier`，三个种子，并用同一批项目上的成对自助法与存下的均值池化运行比较。
   运行之前，写下哪一种结果会改变你关于
   从配置读取 `classifier_pooling` 的想法，哪一种不会。然后用新初始化的
   稠密层和归一化，把两种池化再各微调一次。预训练的那一对对任一池化有帮助吗？
   :exlabel:`ex_lm_bert-pooling`

1. **前缀缓存与盈亏平衡。** 本节的 8 次射击解码器
   读提示的三份副本，其第一部分，即已解出例子，对每一项都相同。
    1. 共享前缀被缓存、三个单词元标签词
       从一遍里打分时，每一项仍花费它的查询和一个标签
       词，49 个词元以及编码器运算的 16 倍。测量
       前缀的长度，并核对前缀、查询
       和标签词的三份副本给出每项所计的 1,543 个词元。然后也计入
       编码器的填充，其批量 32 里每个对 87 个词元：
       :eqref:`eq_lm_bert_flops` 的比变成什么，编码器的对可以怎样组批，把它带回 16 附近？
    1. Qwen3-1.7B 在 28 层的每一层里，为宽 128 的 8 个头存储键和值，每个词元 $2 \cdot 28 \cdot 8 \cdot 128$ 个两字节的数
       （:numref:`subsec_lm_icl_vs_probe`）。缓存的前缀占多少内存，它与一批 32 个查询的缓存相比如何？
    1. 微调每个例子、数据上的每一遍大约花费三次前向传播，因为反向传播为前向传播的每一次各计算两个乘积。用 :eqref:`eq_lm_bert_flops`，在 4,000 个对上微调再加上编码器推理，在多少次查询之后，运算上比缓存的 8 次射击提示更便宜？若你计入 4,000 个标签的标注员时间，答案是否不同？
   :exlabel:`ex_lm_bert-prefix`

1. [code] **每个大小一个学习率。** 配方每项任务选一次
   学习率，在最大的大小上，并至少训练 300
   步。
    1. 在 250 和 1,000 个 MNLI 对上，从该大小的网格选择学习率：一次在 2,000 个留出的对上，一次在从训练集本身划出的 50 个对上，在其余上训练。
    1. 对两种选择，用 8 次射击解码器重算交叉点。编码器在 1,000 个对时是否超过解码器？
    1. 把 1,000 个对训练 1,000 步而不是 320 步。准确率
       或种子范围是否改变，这对 300 步的地板说明什么？
    1. 只有 250 个标签的团队能做两种学习率选择中的哪一种？另一种在标签上让他们付出什么？
   :exlabel:`ex_lm_bert-schedule`

1. [code] **抽取式问答。** 在一对 `[CLS] question [SEP] context [SEP]` 的每个上下文词元上放一个起点 logit 和一个终点
   logit，并在 SQuAD v1.1 的 10,000 个问题上微调一轮，其
   答案是上下文的片段。预测起点与终点 logit 之和最高、且终点不先于起点的片段，并在其验证集上报告
   精确匹配和词元级 F1。然后对答案是名字的那些问题的上下文，跑 :numref:`subsec_lm_bert_tagging` 的标注器。失败的问题是否更经常是标注器漏掉其
   答案的那些，那会对两个头从同一批词元向量里读到什么暗示什么？

1. [code] **词元头上的 CRF。** 词元头单独预测每个词的
   标记，因此它可能在 `B-PER` 之后输出 `I-ORG`。在首词元的 logit 之上加一个线性链
   条件随机场（conditional random field），通过最大化金标准标记序列的对数似然（log-likelihood）联合训练它，并用
   Viterbi 算法解码。在三个种子上测量相对带邻居的标注器存下种子的片段 F1 变化，并
   计数有 CRF 与没有 CRF 时的非法标记转移。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §19.2]{.kicker}

预训练编码器（Pretrained Encoders）<br>**掩码词元 · ModernBERT · 三个头 · 随机种子 · 编码器还是提示**
:::
:::

::: {.slide title="微调编码器给 MNLI 打标签优于提示，并且快得多（A Fine-Tuned Encoder Labels MNLI Better Than a Prompt, and Far Faster）"}
[问题]{.kicker}

MNLI：前提是蕴涵、矛盾，还是对假设开放？两个模型用同样的 2,000 个验证对，一块 RTX 4090。

| 模型 | 带标签例子 | 准确率 | 每 1,000 对的秒数 |
|---|---|---|---|
| ModernBERT-base，微调（3 个种子的均值） | 16,000 | 0.84 | 0.4 |
| Qwen3-1.7B，8 个已解出例子（3 组的均值） | 8 | 0.63 | 48 |

::: {.d2l-note .warn}
不是公平比较：编码器从 16,000 个标签学习，解码器
从 8 个学习。编码器需要多少标签，才能超过提示？
:::
:::

::: {.slide title="学完这套幻灯片，你能够（By the End of This Deck You Can）"}
[目标]{.kicker}

- 说出掩码词元编码器计算什么，以及 BERT 为何只掩掉它所打分词元的 80%；
- 计算交替注意力在给定输入长度上省下什么；
- 微调一个句子头、一个句对头和一个词元头；
- 把种子噪声与一次过短的运行区分开，并要求仅假设基线；
- 从标签和代价，在微调编码器与带提示的解码器之间选择。

**贯穿例子：** ModernBERT-base（1.49 亿参数）对照
Qwen3-1.7B，在 MNLI（句对）、SST-2（情感）和 CoNLL-2003（名字）上。
:::

::: {.slide title="有数千个标签和一条项目流时，微调编码器接手（With Thousands of Labels and a Stream of Items, a Fine-Tuned Encoder Takes Over）"}
[本节位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 步骤 | 节 |
|---|---|
| 向量 | 词嵌入 |
| | **预训练编码器** |
| | 文本嵌入 |
| 查找 | 稀疏、稠密与近似检索 |
| 使用找到的内容 | 检索增强生成 |
| | RAG 中的失败与修复 |
:::

::: {.col .narrow}
- **用到：** 在掩码字节上训练的双向编码器；按标签对数概率读取的少样本提示。
- **略过：** 预训练一个编码器；只调一部分权重。
:::
:::
:::

::: {.slide title="一对进去，十六个向量出来，每一个都来自整个输入（One Pair In, Sixteen Vectors Out, Each from the Whole Input）"}
[一个已发布的编码器]{.kicker}

`[CLS] A Ġman Ġplays Ġa Ġguitar Ġon Ġstage . [SEP] Someone Ġis Ġmaking Ġmusic . [SEP]`

- `[CLS]` 打开，`[SEP]` 关闭每段文本，没有片段编号；Ġ：前导空格。
- 输出 (1, 16, 768)：两段文本一起读，一个**交叉编码器**。

| 两个向量之间的余弦，四个句子 | 嵌入层 | 最后一层 |
|---|---|---|
| “bank”，同义项（两个在水边；两个关于钱） | 1.00 | 0.81, 0.85 |
| “bank”，其他义项（三对） | 1.00 | 0.65 到 0.72 |
| 同一句里的 “bank” 和 “the”：地板 | 0.01 | 0.32 |

::: {.d2l-note}
词向量表给 “bank” 一个点。编码器给它每个
句子一个，并且每一对同义项都高于每一对跨义项。
:::
:::

::: {.slide title="掩码词元编码器从两侧填一个空（A Masked-Token Encoder Fills a Gap from Both Sides）"}
没有因果掩码：每个词元注意每个词元。预训练隐藏
词元并预测它们，$\max \sum_{t \in \mathcal{M}} \log p(x_t \mid \mathbf{x}_{\setminus \mathcal{M}})$，
$\mathcal{M}$ 为被隐藏的位置。

| 文本 | 五个最可能的填充 |
|---|---|
| The capital of France is `[MASK]`. | Paris 0.92, Lyon 0.04, Nancy 0.02, Nice 0.01, Orleans 0.00 |
| He drank a cup of `[MASK]` before work. | coffee 0.61, tea 0.21, water 0.08, milk 0.04, wine 0.01 |
| The encoder reads the words on `[MASK]` sides of the gap. | both 0.94, the 0.03, opposite 0.01, two 0.01, all 0.01 |

::: {.d2l-note}
“both” 需要空后面的那个词。这个头预测的是词，不是标签：
每项任务得到一个新头。
:::
:::

::: {.slide title="BERT 给 15% 的词元打分，其中只有 80% 显示 [MASK]（BERT Scores 15% of Tokens, and Only 80% of Those Show [MASK]）"}
| 被选中的 15% 中 | 变成 | 为什么 |
|---|---|---|
| 80% | `[MASK]` | 这个头为之而建的填空 |
| 10% | 一个随机词元 | 看得见的词元可能是错的 |
| 10% | 它自己 | 看得见的词元可能被打分 |

在一百万个词元编号上计数：15% 被选中；其中 80% `[MASK]`，10%
随机，10% 保留；特殊词元从不。因此全部词元的 12% 显示 `[MASK]`。

::: {.d2l-note}
`[MASK]` 从不出现在微调文本里，并且任何位置都可能被问到
它自己的词元。然而在 BERT 的消融里，微调对这一混合“出人意料地
稳健”。
:::
:::

::: {.slide title="BERT 的后继训练更久或改变了目标（BERT's Successors Trained Longer or Changed the Objective）"}
- **下一句预测：** BERT 的第二项目标，在 `[CLS]`
  向量上：文本 B 是否跟在文本 A 之后？后继丢掉了它。
- **RoBERTa：** 每次读一段文本都抽新掩码；在远更多文本上训练更久。BERT 是训练不足，不是设计错误。
- **ELECTRA：** 一个小生成器替换词元；编码器对
  **每一个**词元说它是否被替换，每个位置都有训练信号，而不是 15%。
- **T5：** 被掩掉的片段由解码器写出；每项任务都是文本到文本，朝用写文本做一切的解码器迈出一步。
:::

::: {.slide title="ModernBERT 保留 BERT 的目标并重建块（ModernBERT Keeps BERT's Objective and Rebuilds the Block）"}
::: {.cols .vc}
::: {.col}
| 字段 | ModernBERT-base |
|---|---|
| 层数、宽度、头数 | 22, 768, 12 |
| 参数 | 1.49 亿 |
| 目标 | 掩码词元；没有下一句预测 |
| 最长输入 | 8,192 个词元（BERT：512） |
| 注意力 | 每隔两层全局（全部词元），其余局部（窗口 128，两侧各 64） |
| 其头中的池化 | 均值 |
:::

::: {.col .narrow}
- 后面有两行要紧：**均值池化**（头必须遵循它）和
  **交替注意力**（长输入的代价）。
- 门控前馈层、旋转位置、块中没有偏置：
  块的细节。
:::
:::
:::

::: {.slide title="交替注意力在 8,192 个词元处给 37% 的对打分（Alternating Attention Scores 37% of the Pairs at 8,192 Tokens）"}
$$s(T) = \frac{n_g T^2 + n_l T w}{(n_g + n_l) T^2} = \frac{n_g T + n_l w}{(n_g + n_l) T}$$

$s$：被打分的位置对，作为全全局注意力的份额。$T$：
输入的词元数。$n_g = 8$ 个全局层和 $n_l = 14$ 个局部层，窗口
$w = 128$。从布尔掩码计数的对：

| $T$ | 每个全局层 | 每个局部层 | 份额，计数 | 份额，公式 |
|---|---|---|---|---|
| 512 | 262,144 | 61,888 | 0.51 | 0.52 |
| 8,192 | 67,108,864 | 1,052,608 | 0.37 | 0.37 |

::: {.d2l-note}
对长输入 $s \to n_g / (n_g + n_l) = 8/22$：全局层决定
代价。
:::
:::

::: {.slide title="核对：窗口何时什么也省不下？（Check: When Does the Window Save Nothing?）"}
[核对]{.kicker}

局部层让词元 $i$ 在 $|i - j| \le 64$ 时注意 $j$。一个 MNLI
对大约有 40 个词元。交替注意力在它上面省下什么？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 什么也没有。对 $T \le 65$，每个窗口覆盖整个输入，
每个局部层都像全局层一样动作。节省只出现在长
文本上：512 个词元时对数减半。
:::
:::
:::

::: {.slide title="一个编码器服务三项任务；只有输入和头改变（One Encoder Serves Three Tasks; Only the Input and the Head Change）"}
[句子与句对分类]{.kicker}

| 任务 | 输入 | 读取的向量 | 输出 |
|---|---|---|---|
| 句子（SST-2） | `[CLS] sentence [SEP]` | 词元上的均值 | 2 个 logit |
| 句对（MNLI） | `[CLS] premise [SEP] hypothesis [SEP]` | 词元上的均值 | 3 个 logit |
| 标注（CoNLL-2003） | `[CLS]` 句子及其邻居 `[SEP]` | 每个词的第一个词元 | 每个词 9 个 logit |

::: {.d2l-note}
每个头：从预训练掩码词元头取来的稠密、GELU 和归一化，然后一个新的线性映射。微调训练全部权重。
:::
:::

::: {.slide title="我们的池化头再现库的 logit（Our Pooled Head Reproduces the Library's Logits）"}
$$\bar{\mathbf{h}} = \frac{1}{T}\sum_{t=1}^{T} \mathbf{h}_t, \qquad \mathbf{z} = \mathbf{W}_\textrm{c}\, \textrm{LN}\big(\textrm{GELU}(\mathbf{W}_\textrm{d}\bar{\mathbf{h}})\big) + \mathbf{b}_\textrm{c}$$

$\mathbf{h}_t$：$T$ 个词元中词元 $t$ 的最终向量，去掉填充。
$\mathbf{W}_\textrm{d}$：$768 \times 768$。$\mathbf{W}_\textrm{c}$、
$\mathbf{b}_\textrm{c}$：每个类别一行。LN：层归一化。

- 库的权重通过改名严格加载。
- 八个填充过的 MNLI 对：fp32 和 bf16 下最大 logit 差 0.0，
  同样的运算、同样的次序。

::: {.d2l-note .rule}
从配置读取 `classifier_pooling`：这个检查点按
均值池化，而不是按 `[CLS]`。
:::
:::

::: {.slide title="微调训练每一个权重，步子小，至少 300 步（Fine-Tuning Trains Every Weight, in Small Steps, for at Least 300 of Them）"}
- AdamW，矩阵上权重衰减 0.01，梯度按范数 1 裁剪。
- 学习率：在 10% 的步上预热，然后线性衰减；从
  $\{2, 5, 8, 15\} \times 10^{-5}$ 在留出的训练对上选择
  （$8 \times 10^{-5}$）。
- 批量 32；两轮，或更多以达到 300 步。
- 种子固定新层的初始化和批量次序，此外
  别无其他。

::: {.d2l-note}
权重、梯度和两个矩每个参数 16 字节：1.49 亿个约 2.4 GB，再加上激活。
:::
:::

::: {.slide title="优化器步太少看起来像种子噪声（Too Few Optimizer Steps Look Like Seed Noise）"}
[随机种子与样本量]{.kicker}

MNLI 准确率，三个种子的均值，括号里是种子上的范围。多数率：0.36。

| 带标签的对 | 250 | 1,000 | 4,000 | 16,000 |
|---|---|---|---|---|
| 两轮：步数 | 16 | 64 | 250 | 1,000 |
| 准确率 | 0.38 (0.05) | 0.47 (0.16) | 0.75 (0.10) | 0.84 (0.00) |
| 至少 300 步 | 304 | 320 | 375 | 1,000 |
| 准确率 | 0.44 (0.02) | 0.63 (0.02) | 0.76 (0.03) | 0.84 (0.00) |

- 1,000 个对：同样的数据，五倍的步数，种子一致。
- 250 个对、两轮：范围小，因为每个种子都坐在
  多数率附近。

::: {.d2l-note}
种子之间的一致表明结果可复现，并不表明它是
好的。
:::
:::

::: {.slide title="没有前提，编码器在 MNLI 上仍得 0.53（Without the Premise, the Encoder Still Scores 0.53 on MNLI）"}
在 5,000 个仅假设上训练；区间重采样前提。

@!bert-hypothesis-only

- 标注员的措辞预测标签：矛盾用否定，
  中性对加上细节。
- 读了每一对的一半之后，一半以上的对做对。

::: {.d2l-note .rule}
把推断得分与仅假设基线一起报告。
:::
:::

::: {.slide title="词元向量上的小头以片段 F1 0.96 标注名字（A Small Head on Token Vectors Tags Names at a Span F1 of 0.96）"}
[词元标注]{.kicker}

| 词元 | `[CLS]` | `Peter` | `ĠBlack` | `burn` | `[SEP]` |
|---|---|---|---|---|---|
| 标签 | 不打分 | `B-PER` | `I-PER` | 不打分 | 不打分 |

- IOB2：`B-` 名字的第一个词，`I-` 后面的词，`O` 不是名字；四种
  类型（PER、LOC、ORG、MISC），9 个标记。
- 一个词的标记给它的第一个词元。一个名字只有在其类型和
  两端都匹配时才算。
- 每个句子放在邻居中间读（256 个词元）；只有它被打分。
- 精确率 0.95，召回率 0.96，片段 F1 大约 0.96，等于 `seqeval` 的。
- 按类型：PER 和 LOC 大约 0.98，ORG 略低于 0.95，MISC 大约 0.9。
- 漏掉的组织：大约一半两端不对，其余另一种
  类型（NFL 当作 MISC）。

::: {.d2l-note}
没有人写过关于大写字母的规则，或一份城市名单。
:::
:::

::: {.slide title="邻居句子和选定的比率合上了到 BERT 差距的一半以上（Neighbouring Sentences and a Chosen Rate Close More than Half the Gap to BERT）"}
[词元标注]{.kicker}

| 在 14,041 个句子上训练，三个种子 | 片段 F1 |
|---|---|
| 单独句子，比率 $5 \times 10^{-5}$ | 0.945 到 0.951 |
| 单独句子，比率 $8 \times 10^{-5}$ | 0.952 |
| 有邻居，比率 $8 \times 10^{-5}$ | 0.958 |
| BERT-base，如所报告 | 0.964 |

- 比率在 2,000 个留出的训练句子上选择（三个种子的均值）。
- 有邻居时大约 35 个组织得到另一种类型，没有时大约 50 个。
- 30 个名字在每次有邻居的运行里都对、在没有的运行里都不对；7 个
  反过来。

::: {.d2l-note}
像 BERT 的作者那样，把句子连同周围的文章一起标注，并
选择比率而不是固定它。
:::
:::

::: {.slide title="八个例子传达情感，只传达推断的一部分（Eight Examples Convey Sentiment and Only Part of Inference）"}
[编码器还是带提示的解码器]{.kicker}

Qwen3-1.7B，按提示里已解出例子的个数的准确率：

| 任务（多数率） | 0 | 4 | 8（三组） | 朴素贝叶斯，8,000 / 16,000 个标签 |
|---|---|---|---|---|
| SST-2 (0.51) | 0.71 | 0.93 | 0.93 到 0.95 | 0.78 |
| MNLI (0.36) | 0.40 | 0.65 | 0.62 到 0.65 | 0.42 |

- 三组上的 MNLI 错误：蕴涵被称作中性大约 850 次，
  矛盾被称作中性大约 450 次，中性被称作蕴涵大约
  300 次、称作矛盾大约 400 次；蕴涵与矛盾混淆
  少于 200 次。
- 词计数携带情感，几乎不携带蕴涵。

::: {.d2l-note}
解码器的 MNLI 错误几乎全部关于 “maybe” 从哪里开始。
:::
:::

::: {.slide title="核对：8 次射击解码器每个对读多少个词元？（Check: How Many Tokens Does the 8-Shot Decoder Read per Pair?）"}
[核对]{.kicker}

提示持有 8 个已解出的 MNLI 对和查询，大约 500 个词元。
答案通过把三个标签词 `yes`、`maybe`、
`no` 各自接上并打分来读取。编码器每个对大约读 40 个词元。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 提示的三份副本：测得 1,543 个词元，大约是编码器 40 个的 38
倍。其中大多数是同样的已解出例子，对每一项再读一遍。标签词是单个词元：例子被
缓存、每项一遍时，只剩下查询，连同其
标签词 49 个词元。
:::
:::
:::

::: {.slide title="运算预测 500 倍的代价；时钟显示 100（Operations Predict 500 Times the Cost; the Clock Shows 100）"}
[每个例子的代价]{.kicker}

$C = 2\,(N - N_\textrm{emb})\,T$：每个非嵌入
权重和词元一次乘和一次加。

| 每个 MNLI 对 | 编码器 | 8 次射击解码器 | 比 |
|---|---|---|---|
| 词元 | 40 | 1,543 | 38 |
| 每个词元的 GFLOPs | 0.22 | 2.8 | 13 |
| GFLOPs | 8.9 | 4,350 | 接近 500 |
| 每 1,000 的秒数，测得 | 大约 0.4 | 大约 48 | 大约 100 |

- 时钟差距：编码器的批量填充到 87 个词元，是所计
  40 个的 2.2 倍；批量 32 里的短对让 GPU 部分闲置。
- 例子被缓存时，剩下查询和一个标签词：49 个词元，
  每个词元 13 倍的权重，编码器运算的 16 倍。

::: {.d2l-note}
按这里的跑法是百分之一；缓存去不掉的是 16 倍运算。SST-2：时钟上大约 30 倍。
:::
:::

::: {.slide title="编码器在 1,000 个标签时与 8 次射击在 MNLI 上持平，从 4,000 起领先（The Encoder Draws Level with 8 Shots on MNLI at 1,000 Labels and Leads from 4,000）"}
::: {.cols .vc}
::: {.col .fig}
@!bert-curve
:::

::: {.col}
- 领先 = 每个种子 × 每组例子都一致，并且差距超过
  两种散布。
- MNLI，相对 8 次射击的差距：250 时 $-0.20$；1,000 时为零；4,000 时 $+0.13$；
  16,000 时 $+0.21$。
- SST-2：只在 8,000 时持平。

::: {.d2l-note}
这条线跑在哪里，取决于解码器已经知道这项任务的多少。
:::
:::
:::
:::

::: {.slide title="核对：提示还是微调？（Check: Prompt or Fine-Tune?）"}
[核对]{.kicker}

情形 A：50 条带标签的支持消息，并且每月有新主题。情形 B：
固定任务的 20,000 个带标签对，并且每天一百万个新项目。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** A：给解码器写提示。标签只有几百个或更少时，
解码器领先，并且一个新主题是一条新提示。B：微调一个
编码器。从 4,000 个 MNLI 对起，它领先 8 次射击提示，按这里的跑法每个对大约百分之一的时间，并且即便提示被缓存，也大约十六分之一的运算。
:::
:::
:::

::: {.slide title="收束（Wrap-up）"}
- 掩码词元编码器从两侧给每个词元一个向量；微调的头把它们变成每个句子、对或词一个标签。
- ModernBERT-base：MNLI 上 0.84（16,000 个对），SST-2 上 0.93（8,000），CoNLL-2003 上片段
  F1 大约 0.96（句子放在邻居中间读）。
- 步数太少看起来像种子噪声：1,000 个 MNLI 对时，64 步种子范围 0.16，320 步 0.02。
- 仅假设：MNLI 上 0.53；多数率 0.36。
- 对照 8 次射击的 Qwen3-1.7B：MNLI 上 1,000 个标签时持平，从
  4,000 起领先；SST-2 上只在 8,000 时持平。
- 每个 MNLI 对的代价：按这里的跑法大约百分之一的时间；即便例子被缓存，也大约十六分之一的运算。

**下一节：** 每段文本一个向量，用于没有标签的搜索。
:::
