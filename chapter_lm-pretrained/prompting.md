# 提示与上下文学习（Prompting and In-Context Learning）
:label:`sec_lm_prompting`

凡是用过聊天助手的人都熟悉这套流程：我们键入一个问题，再读答案。我们在 :numref:`sec_lm_hf_models` 加载、并在 :numref:`sec_lm_d2l_checkpoint` 重建的那种模型（model）提供的更少。它接收词元（token），并返回下一个词元的概率。假定我们要它说出一条新闻标题的主题。当我们提问时，模型看见什么，它的答案有多少由我们放在问题周围的文本决定？

```{.python .input #prompting-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #prompting-imports-extra}
%%tab pytorch
import gc
import hashlib
import itertools
import json
import os
import re
import string
import textwrap
import time
import pandas as pd
import transformers
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from transformers import AutoTokenizer
```

我们使用同一架构的两个检查点（checkpoint）。Qwen3-1.7B-Base 是一个*基座*（base）模型，只被训练来预测下一个词元。Qwen3-1.7B 是它的*后训练*（post-trained）兄弟，被进一步训练来进行对话并遵循指令，我们称它为*指令*（instruct）模型。任务来自 AG News :cite:`Zhang.Zhao.LeCun.2015`，四类新闻条目：World、Sports、Business 和 Sci/Tech。该数据集仅以非商业用途发布，因此本节印出的每一条标题都是虚构的。设置单元格里的名称中，现在只有四个要紧：一条标题 `QUERY`、四条已解答的标题 `DEMOS`、它们的格式 `FMT`，以及一个朴素问题 `ASK`。

```{.python .input #prompting-setup}
%%tab pytorch
SMALL = not torch.cuda.is_available()  # no GPU: the 0.6B pair in fp32
RERUN = os.environ.get('D2L_RERUN', '0') == '1' and not SMALL
BASE, INST = (('Qwen/Qwen3-0.6B-Base', 'Qwen/Qwen3-0.6B') if SMALL
              else ('Qwen/Qwen3-1.7B-Base', 'Qwen/Qwen3-1.7B'))
NATURAL = ['World', 'Sports', 'Business', 'Tech']  # AG News's 4 classes
ABSTRACT = ['foo', 'bar', 'baz', 'zip']
FMT = 'Headline: {x}\nTopic: {y}'
ASK = 'What is the topic of this news headline?\n{x}\n'
INSTRUCTION = 'Name the topic of each news headline: {}, {}, {} or {}.'
SYSTEM = INSTRUCTION.format(*NATURAL)  # World, Sports, Business or Tech
SYSTEMS = [None, SYSTEM, INSTRUCTION.format(*NATURAL[::-1])]  # by 'instr'
QUERY = 'Local team wins cup final'  # invented, as are all examples below
DEMOS = [('Leaders meet to settle a border dispute', 'World'),
         ('Striker signs a new three-year contract', 'Sports'),
         ('Chip maker shares climb after strong earnings', 'Business'),
         ('New phone battery lasts a whole week', 'Tech')]
HEADLINES = [QUERY, 'Parliament votes on a new trade treaty',
             'Oil prices fall as supply grows',
             'Researchers build a faster quantum chip']
transformers.logging.set_verbosity_error()  # no notices or progress bars
transformers.logging.disable_progress_bar()

def print_table(rows, digits=3):  # a list of dicts, or a DataFrame
    print(pd.DataFrame(rows).to_string(
        index=False, na_rep='', float_format=f'{{:.{digits}f}}'.format))
```

`d2l.load_hf`（:numref:`sec_lm_hf_models`）在其钉扎的修订（revision）处加载每个模型。

```{.python .input #prompting-load-models}
%%tab pytorch
dtype = torch.float32 if SMALL else torch.bfloat16
base, tok = d2l.load_hf(BASE, dtype=dtype)
inst, tok_i = d2l.load_hf(INST, dtype=dtype)
for name, model in ((BASE, base), (INST, inst)):
    print(f'{name}: {model.num_parameters():,} parameters in {model.dtype}')
if SMALL:
    print('No GPU: the 0.6B pair in fp32 stands in for the 1.7B models,\n'
          'so the outputs below differ from those quoted in the text.')
```

两个模型都有 17.2 亿个参数。我们用 :numref:`sec_lm_d2l_checkpoint` 的贪心 `d2l.generate` 向基座模型问两次：一次用人们会键入的问题，一次在我们的标题前面放上四条已解答的标题，由 `d2l.fewshot_prompt` 排列（:numref:`subsec_lm_formats`）。

```{.python .input #prompting-opening-generate}
%%tab pytorch
for prompt in (ASK.format(x=QUERY),
               d2l.fewshot_prompt(DEMOS, QUERY, fmt=FMT)):
    reply = d2l.generate(base, tok, [prompt], max_new_tokens=12)[0]
    print(f'{prompt}<continuation>{reply.text!r}\n')
```

被朴素地提问时，基座模型并不回答。它续写文本，用一句重述标题的话。前面放上四个已解答例子时，它的续写以单词 Sports 开始，然后，由于没有理由停下，它写出另一条自己的标题和下一个 `Topic:`。模型两次做的是同一件事：它续写了一种词元模式。已解答的例子改变了那种模式。

这一观察成为使用语言模型的一种新方式。:citet:`brown2020language` 用 GPT-3 表明，在足够多文本上预训练的模型，当几个已解答例子——称为*演示*（demonstration）——位于查询（query）之前时，会完成一项它从未被训练过的任务。没有任何权重改变。从上下文获得一项任务，称为*上下文学习*（in-context learning, ICL）。带 $k$ 个演示的提示（prompt）是 *$k$ 样本*（$k$-shot）提示，一个也没有的是*零样本*（zero-shot）。

本部分其余各处的每一个分数都经由一条提示来测量，因此模型卡上的 5 样本准确率属于一个模型和一条提示合在一起。若一行指令把它移动几个百分点，两个模型的比较就必须把提示固定，否则它比较的是提示。本节测量提示决定了多少。它比人们愿意接受的更多。

本节很长，因为一项实验必须回答许多问题。其中六个值得记住。模型接收什么，我们如何从它读出一个标签（label）？演示首先教会什么？一行指令、或提示末尾的四个词元，能对一个分数做什么？演示的顺序和标签要紧吗？当例子与标签词的含义不一致时，哪一方获胜？以及何时一条提示胜过一个在同样带标签例子上拟合的分类器？构建实验的单元格是参考材料，我们会说明它们可以在何处略读。

## 作为词元序列的提示（Prompts as Token Sequences）

### 聊天模板（Chat Templates）
:label:`subsec_lm_templates`

基座模型续写给它的任何文本。一个助手必须知道更多：谁说了什么，以及它自己的回复从哪里开始。因此指令模型是在对话上训练的，对话是消息的列表，每条消息有一段文本和一个*角色*（role）：用于框定指令的 `system`、`user` 或 `assistant`。然而模型仍然读取一条词元序列。翻译由*聊天模板*（chat template）完成，它是随附在分词器（tokenizer）文件里的一段 Jinja 模板语言短程序（:numref:`sec_lm_hf_models`），把消息列表变成一个字符串。我们渲染一段带一条指令、一条已解答标题和我们查询的对话，并再次逐词元打印该字符串。括号里的词元是*附加词元*（added token）：分词器保持完整的字符串，各自有自己的编号，并标记结构。

```{.python .input #prompting-chat-template}
%%tab pytorch
conversation = [
    {'role': 'system', 'content': 'Name the topic of the headline.'},
    {'role': 'user', 'content': 'Headline: ' + DEMOS[1][0]},
    {'role': 'assistant', 'content': DEMOS[1][1]},
    {'role': 'user', 'content': 'Headline: ' + QUERY}]
chat_text = tok_i.apply_chat_template(
    conversation, tokenize=False, add_generation_prompt=True,
    enable_thinking=False)
print(chat_text)
start = tok_i.convert_tokens_to_ids('<|im_start|>')
special = set(tok_i.added_tokens_decoder)  # <|im_start|>, <think>, ...
line = []
for i in tok_i(chat_text, add_special_tokens=False)['input_ids']:
    if i == start and line:  # one paragraph per message
        print(textwrap.fill(' '.join(line), 79))
        line = []
    t = tok_i.decode([i]).replace('\n', '\\n')
    line.append(f'[{i}:{t}]' if i in special else f'{i}:{t}')
print(textwrap.fill(' '.join(line), 79))
```

每条消息被包在 `<|im_start|>` 和 `<|im_end|>` 里，其角色用普通词元拼写：`system` 是词元 8948，`user` 是 872，`assistant` 是 77091。编号可以忘掉。应当留下的是：角色是标记之后的一个普通单词，并且字符串并不以最后一条消息结束。

参数 `add_generation_prompt=True` 追加 `<|im_start|>assistant` 和一个换行，即*生成前缀*（generation prefix）：为模型写好的回复开头，使它的下一个词元开始一个答案。Qwen3 的后训练模型可以在答案之前加上用 `<think>` 和 `</think>` 围起的推理，称为*思考*（thinking）。参数 `enable_thinking=False` 在前缀之后追加一个该类的空块，又四个词元，告诉模型它的思考已经结束（:numref:`fig_lm_chat_template`）。这里打印的附加词元中，只有消息的两个标记是 `skip_special_tokens=True` 意义上的*特殊词元*（special token）。思考词元留在解码后的回复里。

![模型所看见的一条提示。附加词元为紫色：包裹每条消息的两个特殊词元，以及界定思考块的两个。每个角色用普通词元拼写（黑色）。生成前缀用三个词元打开回复，`enable_thinking=False` 再加上一个四个词元的空思考块。答案从下一个位置开始，那是我们将读取标签的地方。在渲染后的对话里，它跟在思考块之后的换行后面（上）。在纯文本里，它跟在冒号后面（下），同一个单词是另一个词元。](../img/mdl-lm-pretrained-chat-template.svg)
:label:`fig_lm_chat_template`

当未给出 `enable_thinking` 时，由模板决定。下一个单元格用我们两个检查点以及 Qwen3.5 家族两个模型的模板渲染一条用户消息，并打印 `<|im_start|>assistant` 及其换行之后的内容。

```{.python .input #prompting-template-tails}
%%tab pytorch
PREFIX = '<|im_start|>assistant\n'  # every template's tail starts so
rows = []
for name in ('Qwen/Qwen3-1.7B', 'Qwen/Qwen3-1.7B-Base', 'Qwen/Qwen3.5-2B',
             'Qwen/Qwen3.5-4B'):
    t = AutoTokenizer.from_pretrained(name, revision=d2l.HF_REVISIONS[name])
    render = lambda **kw: t.apply_chat_template(
        [{'role': 'user', 'content': QUERY}], tokenize=False, **kw)
    body = render(add_generation_prompt=False)
    unset, off = (render(add_generation_prompt=True, **kw)[len(body):]
                  for kw in ({}, {'enable_thinking': False}))
    assert unset.startswith(PREFIX) and off.startswith(PREFIX)
    rows.append({'model': name, 'unset': repr(unset[len(PREFIX):]),
                 'enable_thinking=False': repr(off[len(PREFIX):]),
                 'thinks by default': 'no' if '</think>' in unset else 'yes'})
print(f'tail after the user turn: {PREFIX!r}, then')
print_table(rows)
```

参数未设置时，Qwen3-1.7B 的模板在换行之后停下，把打开思考块留给模型。Qwen3.5-4B 的模板打开该块，Qwen3.5-2B 的模板关闭它，因此那个模型立刻回答。同一家族的两个模型在默认值上不同，这就是 :numref:`sec_lm_hf_models` 把显式传入 `enable_thinking` 定为规则的原因。

注意第二行。Qwen3-1.7B-Base 随附其兄弟后训练模板的一个版本，带同样的思考开关，因此为基座模型渲染一段对话不会报错，最后一列说它默认思考。那一列描述的是文件，不是模型。基座模型从未被教过思考，我们将在 :numref:`subsec_lm_template_match` 测量一个思考块对它做什么。

### 从下一个词元读取标签（Reading a Label from the Next Token）
:label:`subsec_lm_label_reader`

对一项分类任务，我们不需要模型写出任何东西。它的前向传播已经给每一个可能的下一个词元分配了概率，我们可以问那个概率如何在标签词之间划分。一次前向传播于是为每个标签给出一个数，而一条生成的回复给出一个词，并且也许不是我们的词之一。设 $x$ 是要分类的输入，即放在某条提示里的一条标题，并设 $t_y$ 是标签 $y$ 的词在那条提示之后会出现的第一个词元。以 $z_t$ 为提示之后那个位置上词元 $t$ 的 logit，我们定义

$$
p(y \mid x) = \frac{\exp(z_{t_y})}{\sum_{y'} \exp(z_{t_{y'}})},
$$
:eqlabel:`eq_lm_label_reader`

其中求和只跑遍标签。这是 :numref:`sec_softmax` 的 softmax，限制在与标签一样多的词元上，预测标签是它最大的那一项。我们称 $p(\cdot \mid x)$ 为该提示的*读出*（read-out）。语言模型已经变成一个分类器，其输出层由它自己的四行构成。

有一个读出我们不必计算就知道。对开篇的 4 样本提示，贪心解码写出了 Sports，因此 Sports 的词元在整个词表里有最大的 logit，从而也是四个之中最大的。

`d2l.label_logprobs` 为一批提示计算 $\log p(y \mid x)$。它的三行装着想法：每条提示的最后一个隐藏状态 `h`、输出层中属于标签词元的行 `W.weight[lab]`，以及它们乘积的 `log_softmax`。其余是组批，提示在左侧填充，使每一行在其提示结束之处结束。哪个词元代表一个标签，由 `d2l.label_token_ids` 决定，我们下面会讲到。注意该函数自己计算标签 logit，在 fp32 里，而它本可以向模型索取它们。单元格之后的检验表明原因。

```{.python .input #prompting-label-logprobs}
%%tab pytorch
#@save
def label_logprobs(model, tokenizer, prompts, label_words, *, batch_size=8,
                   chat=False, enable_thinking=False, sep=None):
    """Log-probabilities (len(prompts), len(label_words)), float32 on the
    CPU, of each label word's first token as the next token, normalized
    over the label tokens only. A word follows its prompt after sep, by
    default a space, but none after whitespace or next to Chinese text.
    With chat=True a prompt is a message list (a string is one user
    message), rendered with the generation prefix. The label logits are
    computed in float32 from the last hidden state and the label words'
    rows of the output layer (bf16 logits of size 20 to 40 are 1/8 to 1/4
    apart and tie)."""
    if chat:
        opts = {} if enable_thinking is None else {
            'enable_thinking': enable_thinking}
        prompts = [tokenizer.apply_chat_template(
            [{'role': 'user', 'content': m}] if isinstance(m, str) else m,
            tokenize=False, add_generation_prompt=True, **opts)
                   for m in prompts]
    ids, labels = d2l.label_token_ids(tokenizer, prompts, label_words, sep)
    if not chat:  # as d2l.generate: a plain prompt gets the BOS, if any
        ids = [d2l._lm_bos_ids(tokenizer) + r for r in ids]
    if not all(ids):
        raise ValueError('an empty prompt has no position to predict from')
    W = d2l._label_output_layer(model)
    if W is None:  # a d2l GPT, or a soft-capped output layer
        return d2l._label_logprobs_logits(model, tokenizer, ids, labels,
                                          batch_size)
    decoder = d2l._lm_unwrap(model).get_decoder()
    pad = getattr(tokenizer, 'pad_token_id', None) or 0
    device = next(model.parameters()).device
    out = torch.empty(len(ids), len(label_words))
    for j in range(0, len(ids), batch_size):  # left-padded, in input order
        rows, lab = ids[j:j + batch_size], labels[j:j + batch_size]
        T = max(len(r) for r in rows)
        X = torch.tensor([[pad] * (T - len(r)) + r for r in rows],
                         device=device)
        mask = torch.tensor([[0] * (T - len(r)) + [1] * len(r)
                             for r in rows], device=device)
        pos = (mask.cumsum(-1) - 1).masked_fill(mask == 0, 1)
        with torch.inference_mode():
            h = decoder(input_ids=X, attention_mask=mask, position_ids=pos,
                        use_cache=False).last_hidden_state[:, -1]
            lab = torch.tensor(lab, device=device)  # (batch, labels)
            z = torch.einsum('bd,bld->bl', h.float(), W.weight[lab].float())
            if W.bias is not None:
                z = z + W.bias[lab].float()
            lp = z.log_softmax(-1).cpu()
        out[j:j + batch_size] = lp  # out is an ordinary tensor
    return out
```

后面每一个数都经过这个函数，因此我们在四条 4 样本提示上检验它。单元格把它与整个词表上的完整 softmax 相比较，后者从同一隐藏状态以 fp32 计算并在标签上重新归一化，然后与来自模型自己 bf16 logit 的同一量相比较。它接着比较一个填充批量与一次一条提示地打分，并以打印我们刚刚预测的读出结束。

```{.python .input #prompting-reader-check}
%%tab pytorch
def renorm(z, ids):  # the full softmax, renormalized over the labels
    lp = z.float().log_softmax(-1)[ids]
    return (lp - lp.logsumexp(-1)).cpu()

prompts = [d2l.fewshot_prompt(DEMOS, h, fmt=FMT) for h in HEADLINES]
_, label_ids = d2l.label_token_ids(tok, prompts, NATURAL)
one = d2l.label_logprobs(base, tok, prompts, NATURAL, batch_size=1)
W = base.lm_head.weight.float()  # the whole output layer, in fp32
for prompt, ids, lp in zip(prompts, label_ids, one):
    x = tok(prompt, return_tensors='pt').input_ids.to(base.device)
    with torch.inference_mode():  # every logit at the last position
        h = base.model(input_ids=x, use_cache=False).last_hidden_state[0, -1]
        ref = renorm(h.float() @ W.T, ids)
        ref16 = renorm(base.lm_head(h), ids)  # the model's own logits
    err, err16 = ((lp - r).abs().max().item() for r in (ref, ref16))
    print(f'read-out vs full softmax: {err:.1e} nats (from its own logits: '
          f'{err16:.1e})')
    assert err <= 1e-4
del W
batched = d2l.label_logprobs(base, tok, prompts, NATURAL, batch_size=4)
tol = 1e-4 if SMALL else 0.25  # a mask or position bug costs whole nats
for e in (batched - one).abs().max(-1).values.tolist():
    print(f'batched vs one at a time: {e:.1e} nats (tolerance {tol:.1e})')
    assert e <= tol
assert torch.equal(batched.argmax(-1), one.argmax(-1))  # same predictions
print(f'4-shot read-out for {QUERY!r}:\n  ' + ', '.join(
    f'{w} {p:.3f}' for w, p in zip(NATURAL, one[0].exp().tolist())))
```

第一项比较一致到 $10^{-5}$ 奈特以内。纸面上二者是同一次计算，因此这只确认函数在正确位置挑出了正确的行。第二项比较才是有趣的。模型自己的 logit 大约偏离十分之一奈特。它们是带八位有效位的 bf16 数，因此 16 到 64 之间的 logit 落在间距为 1/8 到 1/4 的网格上。在这样的网格上，两个接近的标签并列，而并列归于我们碰巧先列出的那个标签。fp32 里的四个乘积去掉了网格。

组批把结果移动同样多，这里最多 0.14 奈特，并且不改变任何预测。那一部分我们去不掉：隐藏状态本身以 bf16 计算，而批量的形状改变矩阵乘积如何舍入，正如 :numref:`sec_lm_d2l_checkpoint` 所发现的。它也是较小的恶，因为这种噪声不偏向任何标签，而网格上的每一次并列都归于先列出的标签。十分之一奈特是本节每一个对数概率的噪声底（noise floor）。

最后一行没有意外，而这正是它的要点。在四条已解答标题之后，读出把除千分之一以外的全部概率给了 Sports。

定义 :eqref:`eq_lm_label_reader` 藏起了一个量。完整 softmax 把四个标签词元合在一起的某一份额概率给它们，我们称那一份额为*标签质量*（label mass）。读出除以它，因此不再显示它。若标签质量是 0.9，读出接近模型会写出的东西。若它是 0.001，模型即将写出别的东西，读出只告诉我们它在四个词里更偏好哪一个胜过另外三个。这样一种偏好可以很有根据，我们会遇到一个三次里对两次的。它仍然不是答案。重新归一化的分布无论起初概率多么小都加起来为 1，因此标签质量应当放在每一个其含义依赖于它的读出旁边。我们在这里为单条提示打印它，:numref:`subsec_lm_label_mass` 为准确率表收集它。

```{.python .input #prompting-label-mass-fn}
%%tab pytorch
def label_mass(model, tokenizer, texts, ids):
    """Full-softmax probability of the label tokens ids[i] as the next
    token after texts[i], one text at a time."""
    mass = []
    for text, i in zip(texts, ids):
        x = tokenizer(text, return_tensors='pt').input_ids.to(model.device)
        with torch.inference_mode():
            z = model(input_ids=x, use_cache=False,
                      logits_to_keep=1).logits[0, -1]
        mass.append(z.float().softmax(-1)[i].sum().item())
    return np.array(mass)
```

哪个词元是 $t_y$？这个词表的词元带着它们的前导空格：在 `Topic: Sports` 里，那个词是一个词元，空格是它的一部分。换行是它自己的一个词元，它后面的词没有空格。因此答案依赖于标签前面是什么，而这就是 :numref:`fig_lm_chat_template` 两半之间的差别。`d2l.label_token_ids` 把每个标签词追加到提示上，在一个空格之后，或者若提示已经以空白结束则直接追加，并返回第一个新词元。在一次静默的分数会出错之处，它报错：当提示的最后一个词元与标签合并时，当两个标签共用第一个词元时，以及当一个标签有多个词元时。

```{.python .input #prompting-label-tokens}
%%tab pytorch
_, (after_colon,) = d2l.label_token_ids(tok, ['Topic:'], NATURAL)
_, (after_newline,) = d2l.label_token_ids(tok_i, [chat_text], NATURAL)
d2l.label_token_ids(tok, ['Topic:'], ABSTRACT)  # raises unless 1 token
print(pd.DataFrame({
    'word': NATURAL,
    'after "Topic:"': [f'{i} {tok.decode([i])!r}' for i in after_colon],
    'after a newline': [f'{i} {tok.decode([i])!r}' for i in after_newline]
    }).to_string(index=False))
assert not set(after_colon) & set(after_newline)
spaced = [p + ' ' for p in prompts]  # the space typed into the prompt
mass = [label_mass(base, tok, texts, [ids] * len(texts))
        for texts, ids in ((prompts, after_colon), (spaced, after_newline))]
print('label mass after "Topic:", per prompt: '
      + ', '.join(f'{m:.3f}' for m in mass[0])
      + f'; mean {mass[0].mean():.3f}')
print(f'after "Topic: ", read at the bare words: mean {mass[1].mean():.3f}')
for texts, words in ((spaced, NATURAL),
                     (prompts, ['World', 'Sports', 'Business', 'Sci/Tech'])):
    try:
        d2l.label_logprobs(base, tok, texts, words)
    except ValueError as e:
        print(textwrap.fill(f'ValueError: {e}', 79))
```

冒号之后，标签是带空格的 Sports 词元（13180），而在结束渲染对话的换行之后，它是不带空格的词元（40979）。没有编号被共用，因此为一种提示查出的标签词元对另一种是错的。若我们自己键入空格并在裸词处读取呢？标签于是得到质量 0.000，因为在普通文本里那个空格是下一个词的词元的一部分，模型并不预期它后面是一个裸词。提示末尾一个多余的空格在屏幕上看不见，却使标签完全没有概率，这就是 `d2l.label_logprobs` 拒绝这样一条提示的原因。它也拒绝数据集自己的类名 `Sci/Tech`，那是三个词元，这就是我们的第四个标签词是 `Tech` 的原因。

在这四条 4 样本提示上平均，标签在 `Topic:` 之后大约持有三分之一的概率。这个平均并不描述其中任何一条。对杯赛决赛，标签持有 0.89，对贸易条约、油价和量子芯片则在 0.11 到 0.16 之间。没有任何东西迫使模型使用我们给主题的词：一条贸易条约既可以归入 Politics，也可以归入 World。练习 :exref:`ex_lm_prompting-mass` 问其余概率由哪些词元持有。

何时一个读出是模型的答案？我们刚刚看见一个行得通的情形。在四个演示之后，杯赛决赛的读出是 Sports，标签持有 0.89 的概率，并且 Sports 正是模型在开篇写出的。:numref:`subsec_lm_num_demos` 在 200 条标题上测量这样的提示。我们现在故意取一个难例：一条零样本提示，我们的杯赛决赛标题跟在点名四个标签的一行之后。下一个单元格打印这条提示的读出及其标签质量，针对模型和提示的四种配对。指令模型经由其聊天模板以及作为纯文本接收提示，基座模型经由带空思考块的模板以及模板的默认结尾。在代码里，`chat_multi` 是 :numref:`subsec_lm_formats` 把一条提示做成聊天消息的布局。

```{.python .input #prompting-template-mismatch}
%%tab pytorch
chat = d2l.fewshot_prompt([], QUERY, 'chat_multi', system=SYSTEM)
plain = d2l.fewshot_prompt([], QUERY, fmt=FMT, system=SYSTEM)
render = lambda t, **kw: t.apply_chat_template(  # thinking off: empty block
    chat, tokenize=False, add_generation_prompt=True, **kw)
runs = {'instruct, chat template': (inst, tok_i, render(
            tok_i, enable_thinking=False)),
        'instruct, plain text': (inst, tok_i, plain),
        'base, chat template': (base, tok, render(tok, enable_thinking=False)),
        'base, chat template, no think block': (base, tok, render(tok))}
rows = {}
for name, (m, t, text) in runs.items():  # text: the rendered prompt
    _, ids = d2l.label_token_ids(t, [text], NATURAL)
    p = d2l.label_logprobs(m, t, [text], NATURAL)[0].exp()
    rows[name] = [*p.tolist(), label_mass(m, t, [text], ids)[0]]
table = pd.DataFrame(rows, index=NATURAL + ['label mass']).T
print(table.to_string(float_format='{:.3f}'.format))
```

四种配对对一条标题给出四个分布，没有一个偏向 Sports。它们因两个不同原因失败。基座模型的行建立在标签质量 0.000 和大约 0.02 之上，因此它们至多显示模型不会写出的词之间的一种偏好。指令模型才是意外。它的标签质量带模板大约是 0.4，在纯文本里几乎是 1，它被告知了四个标签，却对一条关于杯赛决赛的标题给 World 几乎为 1 的概率。凡是用过聊天模型的人都会不信任这个数。它是模型的答案，还是我们读出的一个缺陷？我们让模型写，带和不带指令行。

```{.python .input #prompting-instruct-replies}
%%tab pytorch
for system in (SYSTEM, None):
    chats = [d2l.fewshot_prompt([], h, 'chat_multi', system=system)
             for h in HEADLINES]
    replies = d2l.generate(inst, tok_i, chats, max_new_tokens=6, chat=True,
                           enable_thinking=False)
    print('SYSTEM line' if system else 'no instruction line')
    for h, r in zip(HEADLINES, replies):
        print(f'  {h:40} -> {r.text!r}')
```

读出忠实地报告了模型。带指令行时，回复对四条标题中的三条点名 World，对杯赛决赛和油价都是错的。对量子芯片，回复点名了正确主题，但它以 markdown 开始，标签词的读出看不见这一点。没有那一行时，模型用句子回复，并不点名任何标签。因此凡是标签持有可观份额概率之处，读出点名模型写出的那个标签，无论周围有没有装饰，而这里它是错的。

我们在 :numref:`subsec_lm_label_mass` 回到这个顽固的 World，那里它原来是我们自己那句话的作品。眼下我们把两个问题分开。一个读出是否是模型的答案，标签质量告诉我们。答案是否正确，只有真实标签能告诉我们。

## 少样本提示（Few-Shot Prompting）

### 演示与布局（Demonstrations and Layouts）
:label:`subsec_lm_formats`

一条少样本提示必须把演示和查询放在某处。`d2l.fewshot_prompt` 把演示取作输入和标签的对 $(x, y)$，以及一条查询，并把它们排成四种*布局*（layout）之一。两种布局返回一个字符串，两种返回供聊天模板渲染的消息。（布局的参数叫做 `template`。在正文里我们把那个词留给模型的聊天模板。）

```{.python .input #prompting-fewshot-prompt}
%%tab pytorch
#@save
def fewshot_prompt(demos, query, template='plain', *, fmt=None,
                   label_map=None, system=None):
    """Demonstrations demos, a list of (x, y), and a query x as a prompt.
    'plain' (fmt, default 'Input: {x}\\nOutput: {y}') and 'qa'
    ('Q: {x}\\nA: {y}') give a string whose blocks are separated by a blank
    line and which ends after the query's label field, without a space;
    'chat_single' gives the same text as one user message, 'chat_multi'
    one user and one assistant message per demonstration. label_map maps
    each y to its label word."""
    if template not in ('plain', 'qa', 'chat_single', 'chat_multi'):
        raise ValueError(f'unknown template: {template!r}')
    if fmt is not None:
        import string
        if template not in ('plain', 'chat_single'):
            raise ValueError(f'template {template!r} takes no fmt')
        parts = list(string.Formatter().parse(fmt))
        fields = [f for _, f, _, _ in parts if f is not None]
        tail = parts[-1][0] if parts and parts[-1][1] is None else ''
        if (set(fields) != {'x', 'y'} or fields.count('y') > 1 or
                fields[-1] != 'y' or tail.strip()):
            raise ValueError('fmt needs the fields {x} and {y}, with {y} '
                             f'once and last: {fmt!r}')

    def word(y):
        if label_map is not None:
            if y not in label_map:
                raise KeyError(f'label {y!r} is not in label_map')
            y = label_map[y]
        if not isinstance(y, str):
            raise TypeError(f'label {y!r} is not a string: pass label_map')
        return y
    demos = [(x, word(y)) for x, y in demos]
    head = [] if system is None else [{'role': 'system', 'content': system}]
    if template == 'chat_multi':
        return head + [{'role': r, 'content': c} for x, y in demos
                       for r, c in (('user', x), ('assistant', y))] + [
                           {'role': 'user', 'content': query}]
    fmt = 'Q: {x}\nA: {y}' if template == 'qa' else (
        fmt or 'Input: {x}\nOutput: {y}')
    text = '\n\n'.join([fmt.format(x=x, y=y) for x, y in demos] +
                       [fmt.format(x=query, y='').rstrip()])
    if template == 'chat_single':
        return head + [{'role': 'user', 'content': text}]
    return text if system is None else system + '\n\n' + text
```

下面是两个演示和我们的查询在四种布局里，聊天的那些按指令模型的模板渲染。

```{.python .input #prompting-formats}
%%tab pytorch
layouts = {
    'plain': d2l.fewshot_prompt(DEMOS[:2], QUERY, fmt=FMT),
    'qa': d2l.fewshot_prompt(DEMOS[:2], QUERY, 'qa'),
    'chat_multi': d2l.fewshot_prompt(DEMOS[:2], QUERY, 'chat_multi',
                                     system=SYSTEM),
    'chat_single': d2l.fewshot_prompt(DEMOS[:2], QUERY, 'chat_single',
                                      fmt=FMT)}
for name, prompt in layouts.items():
    if not isinstance(prompt, str):  # a message list
        prompt = tok_i.apply_chat_template(
            prompt, tokenize=False, add_generation_prompt=True,
            enable_thinking=False)
    print(f'--- {name}\n{prompt}')
```

`plain` 布局重复一个*格式字符串*（format string），这里是 `Headline: {x}\nTopic: {y}`，并在查询的标签字段之后结束，没有尾随空格。`qa` 布局用 `Q:` 和 `A:` 做同样的事。两种聊天布局中，`chat_multi` 把每个演示做成一个用户回合后接一个助手回合，`chat_single` 把纯文本放进一条用户消息。可选的 `system` 行携带一条指令，如第三条提示。

四条提示持有同样的例子，却在它们周围几乎每一个词元上都不同。在这个单元格里 `chat_multi` 也没有字段名。它还在另一处容易忽略的方面不同：演示的答案直接跟在 `assistant` 和一个换行之后，而查询的答案将跟在空思考块之后。这类细节要紧。:citet:`Sclar.Choi.Tsvetkov.ea.2024` 发现分隔符、间距和大小写——没有人会辩护为有意义的选择——把少样本准确率移动许多个百分点。从这里起，*plain* 布局是上面的格式字符串，*chat* 布局是思考关闭的 `chat_multi`。另外两种布局是练习 :exref:`ex_lm_prompting-layout` 的原材料。

### 成对条件的网格（A Grid of Paired Conditions）
:label:`subsec_lm_grid`

要弄清提示里什么要紧，我们需要许多一次只在一个方面不同的提示，全部在同样的测试条目上打分。我们构建一次这样的集合，即*网格*（grid），并从它读取后面每一个结果。一个*条件*（condition）是 :numref:`tab_lm_prompt_grid` 中各因子的一种设置。参考条件，对任一模型，在 plain 布局里有八个正确标注的演示，并且没有指令行。

:网格的因子，每一个都从参考条件对两个模型变化。聊天布局携带指令行 `SYSTEM`，除非那一行本身是因子。
:label:`tab_lm_prompt_grid`

| 因子 | 取值 | 在何处变化 |
|:--|:--|:--|
| 演示数 $k$ | 0、1、2、4、8、16；基座模型还有 32 和 64 | plain 布局；指令模型的 chat 布局 |
| 布局 | plain、chat、没有思考块的 chat（基座模型） | $k = 8$ |
| 指令行 | 无；`SYSTEM`：“Name the topic of each news headline: World, Sports, Business or Tech.”；标签顺序颠倒的同一句 | plain 布局在 $k = 0$；指令模型的 chat 布局在 $k = 0, 1, 4, 8$ |
| 演示的顺序 | 同样八个的四种顺序 | $k = 8$ |
| 演示的标签 | 其中份额 $\rho$ 错误；全部被一致地重新标注 | $k = 8$ |
| 标签词 | 自然；抽象（`foo`、`bar`、`baz`、`zip`） | 标签的每一种设置 |

有两项设计决定对后面每一张表都要紧。第一项是*抽取*（draw）。一条提示包含哪些演示是偶然的事，因此每一个带演示的条件被构建五次，来自我们称为抽取的五次演示随机选择。第二项是每一个条件都在同样的 200 个测试条目上打分，每类 50 条标题。

为什么是同样的条目？有 200 个条目时，接近一半的准确率有大约 $\pm 7$ 个百分点的 95% 区间，因为 $1.96 \sqrt{0.25/200} \approx 0.07$，这比我们要找的大多数效应更宽。共享条目的两个条件可以逐条比较，只有它们不同的那些条目贡献噪声（:numref:`subsec_mdl-paired-comparisons`）。凡是两个条件在大多数条目上一致之处，这是很大的增益：16 个演示与八个的比较将带有 $\pm 2$ 个百分点的区间。凡是许多条目改变之处，例如从没有演示到四个，区间仍大约是 $\pm 5$ 个百分点。

那么一个差别必须多大，我们才相信它？对每一次比较，我们计算每条的平均差以及一个 95% 自助法（bootstrap）区间，通过对条目重采样得到（:numref:`subsec_mdl-bootstrap`），并数出五次抽取中有多少次差别具有均值的符号。仅当其区间排除零并且至少四次抽取一致时，我们才把一个差别读作效应。这条规则必要但不充分。它的区间重采样条目并保持五次抽取，因此它说的是其他测试条目在这些演示下会给出什么。关于其他演示它什么也不说，而五次抽取很少。二十个百分点及以上的效应不容置疑。一个五或十个百分点、通过该规则的效应，仍可能属于我们的五次抽取，我们会遇到一个通过却不支持任何结论的。

#### 网格的构建（Construction of the Grid）

从这里到本小节末尾的单元格构建、打分并存储网格。它们是参考材料，第一次阅读可以略读。结果从 :numref:`subsec_lm_num_demos` 开始。第一个单元格注册数据集和已存储的网格。

```{.python .input #prompting-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['ag-news-train'] = (
    'https://huggingface.co/datasets/sh0416/ag_news/resolve/'
    '70e3fa1915be9a8daebec5e840f20df9a8e18793/train.jsonl',
    '4b8aa80c8d0e1bea19ec0924b720317a6a61b040')
d2l.DATA_HUB['ag-news-test'] = (
    'https://huggingface.co/datasets/sh0416/ag_news/resolve/'
    '70e3fa1915be9a8daebec5e840f20df9a8e18793/test.jsonl',
    '6c874e265fe5ff35861f27eaf3e681dda147ba12')
d2l.DATA_HUB['lm-fewshot-grid-v2'] = (
    d2l.LM_DATA_URL + 'lm-fewshot-grid-v2.csv',
    '0c2a1c87635bbfcdca9cedb479723901b3d5cbd5')
```

我们只用每条新闻的标题。标题带着残留的转义码，`d2l.clean_ag_news` 把它们解析掉。第二个缺陷更要紧：有些训练标题重复一条测试标题，直到大小写、标点、间距或诸如 `(AP)` 的尾随来源标记。一条重复测试条目的演示把答案交给模型，因此我们用一个忽略全部四者的键来比较标题。

```{.python .input #prompting-data-clean}
%%tab pytorch
def read_jsonl(key):
    path = d2l.download(key, os.path.join('..', 'data', 'lm', key))
    with open(path, encoding='utf-8') as f:
        return pd.DataFrame([json.loads(line) for line in f])

def dedup_key(title):  # no source tag such as '(AP)', no punctuation
    title = re.sub(r'\s*\([^()]*\)\s*$', '', title).lower()
    title = title.translate(str.maketrans('', '', string.punctuation))
    return ' '.join(title.split())
```

测试条目是每类的前 50 条测试标题。演示来自其键不匹配任何测试标题的训练标题。单元格还计数每条清理规则改变了的标题。

```{.python .input #prompting-data}
%%tab pytorch
N_PER_CLASS = 50
train, test = read_jsonl('ag-news-train'), read_jsonl('ag-news-test')
TRAIN_TITLES, changed_train = d2l.clean_ag_news(list(train.title))
TEST_TITLES, changed_test = d2l.clean_ag_news(list(test.title))
TRAIN_Y, TEST_Y = train.label.to_numpy() - 1, test.label.to_numpy() - 1
ITEMS = np.sort(test.groupby('label').head(N_PER_CLASS).index.to_numpy())
GOLD = TEST_Y[ITEMS]
assert np.bincount(GOLD).tolist() == [N_PER_CLASS] * 4
test_keys = {dedup_key(t) for t in TEST_TITLES}
in_pool = np.array([dedup_key(t) not in test_keys for t in TRAIN_TITLES])
POOL = [np.flatnonzero(in_pool & (TRAIN_Y == c)) for c in range(4)]
print(f'{len(ITEMS)} test items, the first {N_PER_CLASS} of each class in '
      'file order')
print(f'demonstration pool per class: {[len(p) for p in POOL]}')
print(f'{(~in_pool).sum()} train titles removed as duplicates of test '
      'titles; titles changed by each cleanup rule:')
print(pd.DataFrame({'train': changed_train, 'test': changed_test}).T
      .to_string())
```

120,000 条训练标题中大约 1,900 条重复一条测试标题并离开池。五次抽取中的每一次是 64 个块的列表，每类一条标题、顺序随机，$k$ 样本提示使用前 $k$ 条标题。因此一次抽取的提示是嵌套的，并且当 $k$ 是四的倍数时它们是平衡的：每一类出现同样多次。单元格还为 :numref:`subsec_lm_order` 和 :numref:`subsec_lm_label_correctness` 固定重排和错误标签。每一次随机选择都来自写在单元格里的种子，没有种子是在看过结果之后挑选的。

```{.python .input #prompting-draws}
%%tab pytorch
DRAWS = range(5)
DRAW = {}  # train rows of each draw: blocks of one title per class
for s in DRAWS:
    rng = np.random.default_rng(s)
    picks = [rng.choice(POOL[c], 64, replace=False) for c in range(4)]
    DRAW[s] = np.array([picks[c][b] for b in range(64)
                        for c in rng.permutation(4)])
ORDERS = {s: [np.arange(8)] + [np.random.default_rng(100 + 10 * s + o)
                               .permutation(8) for o in (1, 2, 3)]
          for s in DRAWS}
NOISE = {}  # per draw: a wrong label per position, and the order of use
for s in DRAWS:
    rng = np.random.default_rng(1000 + s)
    wrong = (TRAIN_Y[DRAW[s][:8]] + rng.integers(1, 4, size=8)) % 4
    NOISE[s] = wrong, rng.permutation(8)
DERANGEMENTS = [p for p in itertools.permutations(range(4))
                if all(i != j for i, j in enumerate(p))]
SIGMA = {s: np.array(DERANGEMENTS[np.random.default_rng(2000 + s)
                                  .integers(len(DERANGEMENTS))])
         for s in DRAWS}
```

函数 `conditions` 把 :numref:`tab_lm_prompt_grid` 写成一份字典列表，覆盖参考 `COND` 的字段。字段 `rho` 和 `derange` 是改变标签的两种方式，`chat_default` 是没有思考块的 chat 布局，`instr` 给指令行编号。

```{.python .input #prompting-grid-def}
%%tab pytorch
MODELS, WORDS = ['base', 'instruct'], ['natural', 'abstract']
K_BASE, K_INST = [0, 1, 2, 4, 8, 16, 32, 64], [0, 1, 2, 4, 8, 16]
COND = dict(model='base', layout='plain', k=8, words='natural', rho=0.0,
            derange=False, order=0, instr=0)  # the reference condition
INSTR = {0: 'none', 1: 'SYSTEM', 2: 'SYSTEM, labels reversed'}  # SYSTEMS
CONTENT_FREE = ['N/A', '', '[MASK]']  # in place of a headline

def conditions():
    """Every (condition, draw) of the grid; without demonstrations a
    condition has the single draw -1."""
    out = []
    def add(**kw):
        for s in ([-1] if kw.get('k', 8) == 0 else DRAWS):
            out.append(dict(COND, **kw, seed=s))
    for model, ks in zip(MODELS, (K_BASE, K_INST)):
        for k in ks:
            add(model=model, k=k)
        for instr in (1, 2):  # an instruction names the labels
            add(model=model, k=0, instr=instr)
        for k in ks if model == 'instruct' else [8]:  # the chat layout
            add(model=model, layout='chat', k=k, instr=1)
        if model == 'instruct':  # no instruction, or its labels reversed
            for instr, k in itertools.product((0, 2), (0, 1, 4, 8)):
                add(model=model, layout='chat', k=k, instr=instr)
        if model == 'base':  # the template's default end: no think block
            add(model=model, layout='chat_default', instr=1)
        for order in (1, 2, 3):
            add(model=model, order=order)
        for words, rhos in (('natural', (0.25, 0.5, 0.75, 1.0)),
                            ('abstract', (0.0, 0.25, 0.5, 0.75, 1.0))):
            for rho in rhos:
                add(model=model, words=words, rho=rho)
            add(model=model, words=words, derange=True)
    return out
```

函数 `demos` 返回一个条件的演示，`build_prompts` 返回它的提示。

```{.python .input #prompting-grid-prompts}
%%tab pytorch
def demos(cond):
    """The (title, label index) demonstrations of one condition."""
    s, k = cond['seed'], cond['k']
    if k == 0:
        return []
    rows = DRAW[s][:k][ORDERS[s][cond['order']]] if k == 8 else DRAW[s][:k]
    y = TRAIN_Y[rows].copy()
    wrong, positions = NOISE[s]
    hit = positions[:round(8 * cond['rho'])]  # nested in rho
    assert not len(hit) or (k == 8 and cond['order'] == 0)
    y[hit] = wrong[hit]
    return list(zip(TRAIN_TITLES[rows],
                    SIGMA[s][y] if cond['derange'] else y))

def build_prompts(cond, titles):
    """One condition's prompts for the titles: strings, or message lists
    in the chat layout."""
    words = dict(enumerate(NATURAL if cond['words'] == 'natural'
                           else ABSTRACT))
    if cond['layout'] == 'ask':
        return [ASK.format(x=x) for x in titles]
    ds, system = demos(cond), SYSTEMS[cond['instr']]
    if cond['layout'].startswith('chat'):
        chats = [d2l.fewshot_prompt(ds, x, 'chat_multi', label_map=words,
                                    system=system) for x in titles]
        if cond['layout'] == 'chat':  # rendered by the reader, no thinking
            return chats
        return [tok.apply_chat_template(  # base only: the default end
            m, tokenize=False, add_generation_prompt=True) for m in chats]
    return [d2l.fewshot_prompt(ds, x, fmt=FMT, label_map=words,
                               system=system) for x in titles]
```

除了 200 条测试标题，每一个条件还在三个没有内容的输入上打分，`N/A`、空字符串和 `[MASK]`，:numref:`subsec_lm_calibration` 将需要它们。

```{.python .input #prompting-grid-size}
%%tab pytorch
def n_tokens(tokenizer, prompts):  # per prompt, as the reader sees it
    texts = [p if isinstance(p, str) else tokenizer.apply_chat_template(
        p, tokenize=False, add_generation_prompt=True, enable_thinking=False)
             for p in prompts]
    return [len(i) for i in
            tokenizer(texts, add_special_tokens=False)['input_ids']]

GRID, TITLES = conditions(), list(TEST_TITLES[ITEMS]) + CONTENT_FREE
TOKENS = {}
for model, tokenizer in zip(MODELS, (tok, tok_i)):
    conds = [c for c in GRID if c['model'] == model]
    TOKENS[model] = sum(sum(n_tokens(tokenizer, build_prompts(c, TITLES)))
                        for c in conds)
    print(f'{model}: {len(conds)} (condition, draw) pairs, '
          f'{len(conds) * len(TITLES):,} prompts, {TOKENS[model]:,} tokens')
assert [sum(c['model'] == m for c in GRID) for m in MODELS] == [118, 156]
```

网格有 274 对条件和抽取，以及大约一千万个提示词元。给一个条件打分对每个条目产生一行，带四个标签对数概率和预测。

```{.python .input #prompting-grid-score}
%%tab pytorch
COLS = ['model', 'exp', 'layout', 'k', 'words', 'rho', 'perm', 'order',
        'instr', 'seed', 'item', 'lp0', 'lp1', 'lp2', 'lp3', 'pred', 'valid']
IDS = list(ITEMS) + [-1, -2, -3]  # test rows, then the content-free inputs

def head(cond, exp='icl'):  # the condition columns of a grid row
    perm = ''.join(map(str, SIGMA[cond['seed']])) if cond['derange'] else ''
    return [cond['model'], exp, cond['layout'], cond['k'], cond['words'],
            cond['rho'], perm, cond['order'], cond['instr'], cond['seed']]

def score(cond):
    """Grid rows of one condition: its test items and content-free inputs,
    in fixed batches (bf16 results depend on the batch)."""
    model, tokenizer = (base, tok) if cond['model'] == 'base' else (
        inst, tok_i)
    words = NATURAL if cond['words'] == 'natural' else ABSTRACT
    lp = d2l.label_logprobs(
        model, tokenizer, build_prompts(cond, TITLES), words,
        batch_size=32 if cond['k'] <= 16 else 8, chat=cond['layout'] == 'chat')
    return [head(cond) + [i, *r.tolist(), int(r.argmax()), 1]
            for i, r in zip(IDS, lp)]

def read_grid(path):
    return pd.read_csv(path, dtype={'perm': str}).fillna({'perm': ''})

def matched(new, old, exp):  # rows of both files, keyed by condition, item
    return new[new.exp == exp].merge(old[old.exp == exp], on=COLS[:11],
                                     suffixes=('', '_old'))
```

对基座模型的三个条件，我们还让模型写：开篇的朴素问题，以及没有演示和带四个演示的 plain 布局。一条八个词元的贪心回复，若其第一个非空行在去掉周围空白和标点并忽略大小写之后比较，是四个标签词之一，就算作一个标签。我们在看见任何回复之前固定了这条规则。

```{.python .input #prompting-grid-gen}
%%tab pytorch
GEN = [dict(COND, k=0, layout='ask', seed=-1), dict(COND, k=0, seed=-1)] + [
    dict(COND, k=4, seed=s) for s in DRAWS]  # free generation, base model

def answer(text):
    """A free generation's label index by the declared rule, else -1."""
    line = next((s for s in text.split('\n') if s.strip()), '')
    word = line.strip(string.whitespace + string.punctuation).lower()
    return next((j for j, w in enumerate(NATURAL) if w.lower() == word), -1)

def generations(cond):  # greedy, 8 tokens, the test items only
    out = d2l.generate(base, tok, build_prompts(cond, TITLES[:len(ITEMS)]),
                       max_new_tokens=8, batch_size=32)
    return [head(cond, 'gen') + [i, None, None, None, None, p, int(p >= 0)]
            for i, p in zip(ITEMS, (answer(g.text) for g in out))]
```

给一千万个词元打分在一块 GPU 上要几分钟。因此笔记本的一次正常运行下载已存储的网格，并通过再次给一个条件打分，对照活模型检查它。环境变量 `D2L_RERUN=1` 时，单元格重新计算全部。

```{.python .input #prompting-grid-run}
%%tab pytorch
RERUN_PATH = os.path.join('..', 'data', 'lm', 'rerun', 'lm-fewshot-grid.csv')
GRID_KEY = 'lm-fewshot-grid-v2'
registered = read_grid(d2l.download(GRID_KEY,
                                    os.path.join('..', 'data', 'lm')))
if RERUN:  # regenerate the grid (probe rows: prompting-probe)
    torch.cuda.reset_peak_memory_stats()
    tic = time.time()
    rows = [r for c in GRID for r in score(c)]
    scored = time.time() - tic  # the label read-out alone
    rows += [r for c in GEN for r in generations(c)]
    wall = time.time() - tic
    os.makedirs(os.path.dirname(RERUN_PATH), exist_ok=True)
    pd.DataFrame(rows, columns=COLS).to_csv(RERUN_PATH, index=False,
                                            float_format='%.6g')
    grid = read_grid(RERUN_PATH)
    tokens = sum(TOKENS.values())
    print(f'{len(grid):,} rows in {wall / 60:.1f} min; {tokens:,} prompt '
          f'tokens scored in {scored / 60:.1f} min ({tokens / scored:,.0f} '
          f'tokens/s); peak {torch.cuda.max_memory_allocated() / 2**30:.1f}'
          ' GiB')
    for exp in ('icl', 'gen'):
        m = matched(grid, registered, exp)
        print(f'{exp}: {(m.pred == m.pred_old).sum():,} of {len(m):,} '
              'predictions as registered')
else:
    grid = registered
    print(f'{GRID_KEY}: {len(grid):,} rows')
    if not SMALL:  # one declared condition, re-scored live
        m = matched(pd.DataFrame(score(dict(COND, seed=0)), columns=COLS),
                    registered, 'icl')
        m = m[m.item >= 0]
        print(f'base, plain, k = 8, draw 0, re-scored: '
              f'{(m.pred == m.pred_old).sum()} of {len(m)} predictions as '
              'registered')
        margin = lambda cols: np.diff(np.sort(m[cols].to_numpy(float), 1)[
            :, -2:], axis=1)[:, 0]  # top label minus the runner-up
        lp = ['lp0', 'lp1', 'lp2', 'lp3']
        for i, a, b, same in zip(m.item, margin(lp),
                                 margin([c + '_old' for c in lp]),
                                 m.pred == m.pred_old):
            if not same:
                print(f'  item {i}: margin {a:.3f} live, {b:.3f} registered')
```

被重新打分的条件的全部 200 个预测都等于已存储的，因此打分可以重复。三个辅助函数把一个条件读回成一个数组，每次抽取一行，每个条目一列。

```{.python .input #prompting-grid-select}
%%tab pytorch
def grid_values(cols, items=ITEMS, **cond):
    """Columns cols of one condition, (draws, items, cols); a condition
    without demonstrations has one draw, repeated for every draw."""
    c = {**COND, 'exp': 'icl', **cond}
    keep = (grid.perm != '') == c.pop('derange')
    for key, v in c.items():
        keep &= grid[key] == v
    r = grid[keep].set_index(['seed', 'item'])
    seeds = sorted(r.index.unique('seed'))
    v = r.loc[pd.MultiIndex.from_product([seeds, list(items)]), cols]
    v = v.to_numpy(float).reshape(len(seeds), len(items), len(cols))
    return v.repeat(len(DRAWS), 0) if seeds == [-1] else v

def pred(**cond):  # predicted label indices, (draws, items)
    return grid_values(['pred'], **cond)[..., 0].astype(int)

def correct(**cond):  # 1.0 where the prediction is the gold label
    return (pred(**cond) == GOLD).astype(float)
```

最后一个单元格实现读取差别的规则。函数 `paired_ci` 计算每条的平均差及其自助法区间，即条目 2,000 次重采样均值的中央 95%。它是 `d2l.paired_bootstrap` 的替身，后者由 :numref:`sec_lm_eval_suites` 正经展开。函数 `compare` 加上差别具有均值符号的抽取次数，`order_null` 属于关于顺序的实验。

```{.python .input #prompting-paired-ci}
%%tab pytorch
def paired_ci(a, b=0, n_boot=2000, seed=0):
    """Mean of a - b over items, with its 95% bootstrap interval."""
    d = np.asarray(a, dtype=float) - b
    idx = np.random.default_rng(seed).integers(0, len(d), (n_boot, len(d)))
    lo, hi = np.percentile(d[idx].mean(1), [2.5, 97.5])
    return d.mean(), lo, hi

def order_null(correct, n_perm=2000, seed=0):
    """SD of accuracy over orders (correct: draws x orders x items), mean
    over draws, and its p-value when each item's order labels are
    permuted within a draw."""
    stat = lambda c: c.mean(-1).std(-1, ddof=1).mean()
    rng = np.random.default_rng(seed)
    null = np.array([stat(rng.permuted(correct, axis=1))
                     for _ in range(n_perm)])
    return stat(correct), (1 + (null >= stat(correct)).sum()) / (1 + n_perm)

def compare(a, b):
    """a - b for (draws, items) arrays: the difference with its paired
    interval over items, and in how many draws it has the same sign
    ('n/a' when neither array varies over draws: no demonstrations)."""
    diff, lo, hi = paired_ci(a.mean(0), b.mean(0))
    same = (np.sign(a.mean(1) - b.mean(1)) == np.sign(diff)).sum()
    fixed = all((v == v[0]).all() for v in (a, b))
    return {'diff': diff, 'lo': lo, 'hi': hi,
            'draws': 'n/a' if fixed else f'{same}/{len(a)}'}

def show(r):  # a difference with its interval, as one string
    s = f"{r['diff']:+.3f} [{r['lo']:+.3f}, {r['hi']:+.3f}]"
    return s if r['draws'] == 'n/a' else f"{s} in {r['draws']} draws"
```

### 演示的数目（Number of Demonstrations）
:label:`subsec_lm_num_demos`

演示帮助多少，需要多少个？第一张表给出准确率对照 $k$，三条曲线：plain 布局里的基座模型、带 `SYSTEM` 行的 chat 布局里的指令模型，以及 plain 布局里的指令模型。本节最后一张图画出它们。在这张表和后面所有表里，`diff` 是相对该行参考的准确率差，这里是同一条曲线的 $k = 0$。列 `lo` 和 `hi` 是其区间的两端，`draws` 计数与其符号一致的抽取。超过八个演示时，最后一列也与 $k = 8$ 比较。表下单元格逐次抽取打印一行，plain 布局里 $k = 4$ 的指令模型，原因随后会清楚。第二张表读取基座模型的自由生成，那里若回复的第一行是四个标签词之一，就算作一个标签。

表很长，我们在每张之前说明先读哪些行：这里是每条曲线在 $k = 4$ 和 $k = 8$ 的那些。正文里我们按表打印的方式引用准确率，差别及其区间以百分点计，即准确率的百分之一，预测的份额以百分比计。

```{.python .input #prompting-k-table}
%%tab pytorch
curves = {'base, plain': dict(model='base'),
          'instruct, chat': dict(model='instruct', layout='chat', instr=1),
          'instruct, plain': dict(model='instruct')}
rows = []
for name, c in curves.items():
    zero, eight = correct(**dict(c, k=0)), correct(**dict(c, k=8))
    for k in K_BASE if name == 'base, plain' else K_INST:
        acc = correct(**dict(c, k=k))
        rows.append({'curve': name, 'k': k, 'accuracy': acc.mean(),
                     **(compare(acc, zero) if k else {}),
                     **({'vs k = 8': show(compare(acc, eight))} if k > 8
                        else {})})
print_table(rows)
p4 = pred(model='instruct', k=4)  # instruct, plain, k = 4: (draws, items)
acc4 = (p4 == GOLD).mean(1)
print('instruct, plain, k = 4, accuracy per draw: '
      + ', '.join(f'{a:.3f}' for a in acc4))
worst = int(acc4.argmin())
print(f'  predicted labels in draw {worst}: ' + ', '.join(
    f'{w} {c}' for w, c in zip(NATURAL, np.bincount(p4[worst], minlength=4))))
gain = lambda m: correct(model=m, k=4) - correct(model=m, k=0)
print('gain from k = 0 to 4, plain, instruct minus base:',
      show(compare(gain('instruct'), gain('base'))))
gen = {'question': pred(exp='gen', layout='ask', k=0),
       'plain, k = 0': pred(exp='gen', k=0),
       'plain, k = 4': pred(exp='gen', k=4)}
rows = []
for what, f in (('valid label', lambda p: (p >= 0) * 1.0),
                ('exact match', lambda p: (p == GOLD) * 1.0)):
    for name, p in gen.items():
        rows.append({'prompt': name, 'rate of': what, 'rate': f(p).mean(),
                     'vs question': '' if name == 'question' else show(
                         compare(f(p), f(gen['question'])))})
print_table(rows)
```

对基座模型，四个演示把准确率从 0.65 提到 0.76。大约十个百分点的增益有从 6 到 15 的区间，并在全部五次抽取里出现。单个演示没有帮助。从四个到 32 个演示，曲线移动小于其区间的宽度。在 64 时它比八个时的值高 4.5 个百分点，区间从 1 到 8，五次抽取中有四次，因此我们不能称曲线已经饱和。

十个百分点对开篇所示的那种改变是不大的增益，第二张表解释原因。在自由生成里，零样本基座模型在 200 条回复中至多 1 条写出一个标签词。有四个演示时，它 83% 的回复是一个标签词，精确匹配准确率——回复是正确标签的份额——从无升到 0.655，区间从 0.60 到 0.71。读出问模型在四个词里偏好哪一个，而零样本模型已经在三次里有两次偏好正确的那个。这就是我们宣布过的有根据的偏好：后面一张表将显示，四个词合在一起持有零样本模型不到 2% 的概率。生成问模型是否根本点名一个标签。演示首先教会的是答案的形式。

指令模型不那么整齐。在 plain 布局里它大约从基座模型所在之处开始，它在 $k = 4$ 的行值得再看一眼，因为均值没有移动。表下的两行说明原因。五次抽取中有四次得分在 0.73 和 0.765 之间，比没有演示的 0.68 高出五个百分点及以上。抽取 0 得分 0.39。带着它的四个演示，模型把 123 条标题叫做 World、77 条叫做 Tech，没有一条 Sports 或 Business，而一条只预测四个标签中两个的提示不可能得分超过一半。五次抽取上的均值可以是其中一次的作品。同一次抽取提供了指令模型的增益比基座模型少的那 11 个百分点中的大部分，在第二张表之前的最后一行。在另外四次抽取里，短缺大约是五个百分点。在八个演示时，增益是 9 个百分点，区间从 3 到 15，在全部五次抽取里。练习 :exref:`ex_lm_prompting-draws` 从一次演示到十六次跟随那次不幸的抽取。

在 chat 布局里，指令模型从 0.275 开始，那是 :numref:`subsec_lm_label_reader` 的 World 答案在测试集尺度上的样子。一个演示把它抬到 0.67，曲线随后停留在 0.66 和 0.71 之间。这条曲线同时在两个方面与另外两条不同：它的提示经过聊天模板，并且它们携带指令行。我们接下来把二者拆开。

### 模板与指令（Templates and Instructions）
:label:`subsec_lm_template_match`

下一张表把每一行与同样 $k$、没有指令的 plain 布局相比较。对基座模型，它包括带模板默认结尾、没有思考块的 chat 布局。先读基座模型的两行 chat。

```{.python .input #prompting-format-table}
%%tab pytorch
rows = []
for model in MODELS:
    pairs = {'chat, k = 8': (dict(layout='chat', instr=1), {}),
             'plain + instruction, k = 0': (dict(k=0, instr=1), dict(k=0))}
    if model == 'base':  # the same template without the empty think block
        pairs['chat, no think block, k = 8'] = (
            dict(layout='chat_default', instr=1), {})
    if model == 'instruct':
        pairs['chat, k = 0'] = (dict(layout='chat', k=0, instr=1), dict(k=0))
    for name, (c, ref) in pairs.items():
        a, b = correct(model=model, **c), correct(model=model, **ref)
        rows.append({'model': model, 'prompt': name, 'accuracy': a.mean(),
                     'plain, same k': b.mean(), **compare(a, b)})
print_table(rows)
```

聊天模板伤害基座模型吗？按我们渲染它的方式，带空思考块，它确实伤害。基座模型在八个演示下得分 0.26，即猜测的准确率。标签质量已经警告过我们：在 :numref:`subsec_lm_label_reader` 里，同样的结尾使标签持有 0.000 的概率。没有思考块时，基座模型得分 0.77。那与纯文本持平，因为 3 个百分点的差别有从 $-1$ 到 6 的区间。这一行同时改变两件事，模板以及 chat 提示所携带的指令行，合在一起它们没有造成伤害。

因此基座模型能处理 chat 布局。它处理不了的是四个词元 `<think>\n\n</think>\n\n`。对它的后训练兄弟，它们说思考已经结束。对一个从未被教过思考的模型，它们什么也不说，并且它们直接站在答案之前。一条远超一百个词元的提示末尾的四个词元，把基座模型从 0.77 带到机会水平。

注意这四个词元从哪里来：我们遵循了 :numref:`sec_lm_hf_models` 的规则，总是传入 `enable_thinking`，那是为后训练模型制定的。基座模型最好用纯文本提示，一个模板并不因为渲染不报错就值得信任。

一行点名标签的话有帮助吗？plain 布局里 $k = 0$ 的两行给出相反的答案。对基座模型，那一行在没有任何演示时值 10.5 个百分点，区间从 5 到 16。它把模型带到大约 0.75，与八个演示一样多。对指令模型，同一行把准确率从 0.68 带到 0.31，在 chat 布局里模型得分 0.275。

chat 布局伤害指令模型吗？它在 $k = 8$ 的行比纯文本低十个百分点，在全部五次抽取里，并且区间排除零，因此差别通过我们的规则。这就是我们宣布过的情形：该行不支持关于布局的任何结论。它同时改变两件事，第二件受到怀疑，因为 chat 提示携带刚刚误导这个模型的那一行。下一张表将显示，即使在八个演示之后，World 仍拿走其预测的 42%。五次抽取也不能了结其余。在四个演示时差别具有另一个符号，因为那一条崩溃的 plain 提示，我们的区间和对五次抽取的重采样都不能知道下一次抽取多么经常崩溃（练习 :exref:`ex_lm_prompting-draws`）。一个结论需要更多抽取，以及一次只改变一件事的比较。

那一行里标签的顺序要紧吗？零样本行对一条特定的行成立，因此我们改变它，起初只改一点：没有行、`SYSTEM`，以及标签颠倒的 `SYSTEM`。第一张表跟随 chat 布局里的指令模型随 $k$ 变化，并加上最常被预测的标签及其在预测中的份额，对一个没有偏好的预测器那是 0.25。第二张把三行施加到 plain 布局、$k = 0$ 的两个模型上。先读 $k = 0$ 的行，暂时把没有行的那一块放在一边。

```{.python .input #prompting-instruction-lines}
%%tab pytorch
def top(p):  # the most-predicted label and its share, over draws and items
    counts = np.bincount(p.ravel(), minlength=4)
    return NATURAL[counts.argmax()], counts.max() / counts.sum()

rows = []
for instr, line in INSTR.items():
    c = dict(model='instruct', layout='chat', instr=instr)
    for k in (0, 1, 4, 8):
        label, top_share = top(pred(**c, k=k))
        rows.append({'instruction': line, 'k': k,
                     'accuracy': correct(**c, k=k).mean(), 'top label': label,
                     'top share': top_share, **(compare(
                         correct(**c, k=k), correct(**c, k=0)) if k else {})})
print('instruct, chat layout; each k against k = 0 with the same line')
print_table(rows)
rows = []  # each line against none
for model, (instr, line) in itertools.product(MODELS, INSTR.items()):
    label, top_share = top(pred(model=model, k=0, instr=instr))
    acc = correct(model=model, k=0, instr=instr)
    rows.append({'model': model, 'plain, k = 0, instruction': line,
                 'accuracy': acc.mean(), 'top label': label,
                 'top share': top_share, **(compare(acc, correct(
                     model=model, k=0)) if instr else {})})
print('\nplain layout, k = 0; each line against none')
print_table(pd.DataFrame(rows).drop(columns='draws'))
```

颠倒四个词的列表改变零样本指令模型所做的事。World 在一行里拿走其预测的 97.5%，在另一行里拿走 73%，在后一行里它被最后点名，准确率是 0.275 和 0.37。四个演示带来的增益相应地在一行里是 44 个百分点，在另一行里是 27。诸如“四个演示增加 40 个百分点”的陈述，若不带上测量它时所用的那一行，就什么也不意味。演示削弱那一行的拉力，并不去掉它：有八个演示时，World 仍拿走预测的 42% 和 47%，而条目中有四分之一是 World。

在 plain 布局里，基座模型带 `SYSTEM` 增益 10.5 个百分点，而带颠倒列表的 5 个百分点增益未被确立，因为区间从 0 到 10。指令模型失去 37 和 19.5 个百分点。同一句话帮助一个检查点，伤害它的兄弟。

### 答案与偏好（Answers and Preferences）
:label:`subsec_lm_label_mass`

我们引用过的准确率中，哪些是模型的答案？零样本读出一直充当基线，最后一张表有一块一直没有评论，即没有任何行的 chat 布局，其准确率看起来体面。下一张表对我们用过的读出，在 200 个测试条目上计算标签质量。对带演示的提示，它只用抽取 0，并在单独一列 `accuracy (draw 0)` 打印它们的准确率，因此那些条目与上面五次抽取的均值不同。先读没有指令、没有演示的三行。

```{.python .input #prompting-label-mass}
%%tab pytorch
MASS = [('base', 'plain', 0, 0), ('base', 'plain', 0, 1),
        ('base', 'plain', 4, 0), ('instruct', 'plain', 0, 0),
        ('instruct', 'plain', 0, 1), ('instruct', 'chat', 0, 0),
        ('instruct', 'chat', 0, 1), ('instruct', 'chat', 0, 2),
        ('instruct', 'chat', 4, 0), ('instruct', 'chat', 4, 1),
        ('instruct', 'chat', 8, 0)]
rows = []
for model, layout, k, instr in MASS:  # (model, layout, k, line)
    cond = dict(model=model, layout=layout, k=k, instr=instr,
                seed=0 if k else -1)  # k > 0: draw 0 only
    m, t = (base, tok) if model == 'base' else (inst, tok_i)
    texts = build_prompts(dict(COND, **cond), TEST_TITLES[ITEMS])
    if layout == 'chat':  # rendered as the reader renders it
        texts = [t.apply_chat_template(x, tokenize=False,
                                       add_generation_prompt=True,
                                       enable_thinking=False) for x in texts]
    _, ids = d2l.label_token_ids(t, texts, NATURAL)
    mass = label_mass(m, t, texts, ids)
    row = {'model': model, 'layout': layout, 'k': k,
           'instruction': INSTR[instr], 'mean mass': mass.mean(),
           'median mass': np.median(mass)}
    if not SMALL:  # the grid's accuracy for the same condition
        row['accuracy (draw 0)' if k else 'accuracy'] = correct(**cond).mean()
    rows.append(row)
print_table(rows)
```

没有指令行、没有演示时，四个标签持有模型概率的 0 到 2%。因此充当基线的 0.65 和 0.68 零样本准确率，是模型本来不会写出的词之间的偏好。它们是对一种偏好的可靠测量，相对它们的增益是读出的增益。它们不得被当作一个作答模型的准确率。

没有任何行的 chat 布局里的指令模型是极端情形。即使有八个演示，它的标签质量仍低于 1%，因此那条曲线的每一个点都是一种偏好。这样一条曲线显示偏好如何随演示的加入而移动。它关于模型会回答什么什么也不说，这就是我们没有读它的原因。

对基座模型，两种信息来源中的任一种都把质量移到标签上：仅有那一行时 0.84，仅有四个演示时 0.64。（:numref:`subsec_lm_label_reader` 的三分之一是四条虚构标题上的平均，这里是 200 个测试条目上的平均。）

教得最多的行是指令模型在 $k = 0$ 带一行的那些。它们的质量在 0.55 和 0.7 之间，因此这些读出多半是模型会写出的。在 0.275 到 0.37，它们远不如同一模型在没有那一行的纯文本里显示的 0.68 偏好准确。这里答案比偏好更差。标签质量说一个读出是否是模型的答案。它并不说答案是好的。二者都必须测量：每一个读出旁边的质量，以及一旦一行或演示抬高质量之后再次测量的准确率。

为什么是 World？我们可以说出原因不是什么。不是我们的读出，因为模型生成时写出 World。不是那个词在列表里的位置，因为 World 在被最后点名时仍保持大部分预测。不是聊天模板，因为 plain 布局显示同样的偏好。剩下两件事，并且二者都是我们选的：那句话本身，以及使模型在回答之前不能思考的开关。

下一个单元格在 chat 布局、没有演示的指令模型上尝试二者。它用另外三种方式措辞那一行：作为问题，作为把标题分类到四个主题之一的请求，以及作为该请求后接 “Answer with the topic only.”。每个版本以同样顺序点名四个标签，标签仍从下一个词元读取。三个新句子是我们试过的仅有的句子，表显示其中每一个。然后单元格回到失败的那一行，打开思考，并让模型最多写 1,024 个词元。标签从思考块之后的内容取出，按 :numref:`subsec_lm_grid` 对生成回复的规则：第一行必须是四个标签词之一。每一行与思考关闭的 `SYSTEM` 在同样的 200 个条目上比较。

```{.python .input #prompting-world-wordings}
%%tab pytorch
WORDINGS = {  # the instruction line in other words, all naming four labels
    'SYSTEM': SYSTEM,
    'which topic': 'Which topic does this news headline belong to: World, '
                   'Sports, Business or Tech?',
    'classify': 'Classify the news headline into one of four topics: '
                'World, Sports, Business or Tech.',
    'classify, topic only': 'Classify the news headline into one of four '
                            'topics: World, Sports, Business or Tech. '
                            'Answer with the topic only.'}
sel = np.arange(len(ITEMS)) if not SMALL else np.arange(0, len(ITEMS), 25)
titles, gold = list(TEST_TITLES[ITEMS][sel]), GOLD[sel]
chats = {name: [d2l.fewshot_prompt([], x, 'chat_multi', system=line)
                for x in titles] for name, line in WORDINGS.items()}
preds = {(name, 'off, read-out'): d2l.label_logprobs(
             inst, tok_i, c, NATURAL, batch_size=32, chat=True
         ).argmax(-1).numpy() for name, c in chats.items()}
replies = d2l.generate(inst, tok_i, chats['SYSTEM'], max_new_tokens=1024,
                       chat=True, enable_thinking=True, batch_size=50)
preds['SYSTEM', 'on, generated'] = np.array(  # the answer after </think>
    [answer(g.text.split('</think>')[-1]) for g in replies])
ref = (preds['SYSTEM', 'off, read-out'] == gold) * 1.0
rows = []
for (name, thinking), p in preds.items():
    acc = (p == gold) * 1.0
    label, top_share = top(p[p >= 0])
    rows.append({'instruction': name, 'thinking': thinking,
                 'accuracy': acc.mean(), 'top label': label,
                 'top share': top_share, **(compare(acc[None], ref[None])
                 if name != 'SYSTEM' or thinking[:2] == 'on' else {})})
print(f'instruct, chat layout, k = 0, {len(sel)} items; '
      'each row against SYSTEM with thinking off')
print_table(pd.DataFrame(rows).drop(columns='draws'))
p = preds['SYSTEM', 'on, generated']
cut = sum(g.finish_reason == 'length' for g in replies)
length = np.median([len(g.token_ids) for g in replies])
print(f'thinking on: {(p < 0).sum()} replies name no label by the rule, '
      f'{cut} reach 1,024 tokens,\n  median length {length:.0f} tokens')
del inst, replies  # not needed below
gc.collect()
torch.cuda.empty_cache()
```

崩溃需要二者：这句话，以及一个不被允许思考的模型。作为问题提出时，那一行并不更好。它得分 0.31，World 占预测的 85.5%，3.5 个百分点的差别有一个包含零的区间。被告知去分类时，同一模型得分 0.605，并且当它还被要求只给主题时得分 0.635。这些比我们的行高 33 和 36 个百分点，两个区间都不伸到 25 以下。最大的改变根本不需要新句子。打开思考时，失败的那一行得分 0.70，大约多 42 个百分点，并且不再有标签被偏好：最频繁的那个在点名标签的回复里只拿走略多于四分之一。0.70 是一个下界，因为大约六条回复里有一条按我们的规则不点名标签，并算作错误。

因此告诉聊天模型其标签的做法站得住。当那一行把任务陈述为分类时它有效，当模型可以在回答之前推理时它也有效。失败的是一句话，被一个必须用下一个词元作出承诺的模型读到。为什么 “Name the topic” 和 “Which topic” 把这个检查点送到 World，而 “Classify” 不这样，四句话不能告诉我们。

修补并不完整，并且并不免费。在两句说 “Classify” 的行下，World 仍拿走预测的 44.5%，几乎是其条目份额的两倍。而 0.6 到 0.64 的准确率落在这个模型在没有任何行时显示的偏好范围内，chat 布局 0.575，纯文本 0.68。思考对每条标题花费中位数接近 300 个生成词元，而读出不生成任何词元。还要注意单元格不为新的行打印标签质量，因此按我们自己的规则，我们还不知道它们的读出是否是模型的答案（练习 :exref:`ex_lm_prompting-wording`）。

在我们任何人都可能写出的四句话里，两句失败了。凡是写系统行的人，都应当测量它做什么。

## 对演示的敏感性（Sensitivity to the Demonstrations）

关于顺序和关于标签的实验回到两个模型的参考条件：plain 布局里八个演示，没有指令行，那里基座模型得分 0.75，指令模型 0.77。

### 顺序（Order）
:label:`subsec_lm_order`

一条提示的八个演示必须以某种顺序到来，而任务关于哪一种什么也不说。对每一次抽取，我们给同样的八个以四种顺序打分。单元格报告每种顺序的准确率、*翻转率*（flip rate）——预测标签在两种顺序之间不同的测试条目份额——以及准确率在四种顺序上的标准差。

那个标准差比偶然更多吗？把同样的提示打分两次不改变任何预测，因此所说的偶然是另一种。顺序可能改变单个预测，有的变好有的变坏，而没有任何一种顺序比另一种更好，一次抽取的四个准确率于是仍会略有不同。函数 `order_null` 模拟这个零假设。它把每个条目的四个结果在顺序之间打乱，这保持条目的难度并去掉顺序之间任何系统差别。$p$ 值是 2,000 次打乱中标准差至少为所观察值的份额。先读每个模型的 `pooled` 行。

```{.python .input #prompting-order}
%%tab pytorch
ORDER_ACC = {}
p_text = lambda p: '<0.001' if p < 0.001 else f'{p:.3f}'  # p >= 1/2001
for model in MODELS:
    C = np.stack([correct(model=model, order=o) for o in range(4)], 1)
    P = np.stack([pred(model=model, order=o) for o in range(4)], 1)
    acc = ORDER_ACC[model] = C.mean(-1)  # (draws, orders)
    table = pd.DataFrame(acc, columns=[f'order {o}' for o in range(4)])
    table['SD over orders'] = acc.std(1, ddof=1)
    table['flip rate'] = np.mean([(P[:, a] != P[:, b]).mean(-1) for a, b in
                                  itertools.combinations(range(4), 2)], 0)
    p_draws = [order_null(C[s:s + 1])[1] for s in range(len(C))]
    sd, p = order_null(C)  # pooled over draws
    table.loc['pooled'] = [*acc.mean(0), sd, table['flip rate'].mean()]
    table['p (null)'] = [p_text(v) for v in p_draws + [p]]
    print(f"{model}:\n{table.to_string(float_format='{:.3f}'.format)}")
    print(f'  SD over orders, mean over draws: {acc.std(1, ddof=1).mean():.3f}'
          f'; SD over draws, order 0: {acc[:, 0].std(ddof=1):.3f}')
```

顺序大约改变八个预测中的一个，基座模型 13%，指令模型 12%。准确率移动更少，因为两个方向的翻转抵消：它在顺序上的标准差是 3.3 和 2.3 个百分点。那比在抽取上汇总时打乱所产生的更多（$p < 0.001$ 和 $p = 0.004$），因此在一次抽取之内，有些顺序比另一些更好。不过抽取之间差别很大。在抽取 3 里，基座模型在同样八个例子的四种顺序上从 0.655 到 0.78，而在抽取 2 里它的顺序无法区分。

每一块以一种固定顺序下抽取上的标准差结束，基座模型 5.6 个百分点，指令模型 2.2。这是我们表的区间所漏掉的散布。五次抽取太少，不足以说顺序还是演示的选择更要紧，练习 :exref:`ex_lm_prompting-order-draws` 用各二十次来了结它。

:citet:`Lu.Bartolo.Moore.ea.2022` 记录了这种敏感性，:citet:`Zhao.Wallace.Feng.ea.2021` 把它的一部分追溯到*近因*（recency）：最后几个演示的标签把预测拉向它们自己（练习 :exref:`ex_lm_prompting-recency`）。图显示全部四十个准确率。

```{.python .input #prompting-order-plot}
%%tab pytorch
x = [i + np.repeat(np.linspace(-0.3, 0.3, len(DRAWS)), 4) for i in (0, 1)]
d2l.plot(x, [ORDER_ACC[m].ravel() for m in MODELS], 'draws of each model',
         'accuracy at k = 8', legend=MODELS, fmts=('o', 'o'), figsize=(4, 3))
ax = d2l.plt.gca()
ax.set_xticks([0, 1], MODELS)
for i, m in enumerate(MODELS):  # draw means, then the model's mean
    ax.hlines(ORDER_ACC[m].mean(1), x[i][::4] - 0.05, x[i][::4] + 0.05,
              color=f'C{i}')
    ax.axhline(ORDER_ACC[m].mean(), color=f'C{i}', linestyle='--', lw=0.8)
```

每一列点是一次抽取的四种顺序，均值处有一条横杠，虚线是两个模型的均值。一列之内的散布只由于顺序。一个没有进一步细节就被引用的少样本准确率，是这些点中的一个。

### 标签正确性与标签词（Label Correctness and Label Words）
:label:`subsec_lm_label_correctness`

演示是否教会模型哪个标签配哪个输入？若是，错误标签应当造成损害。:citet:`Min.Lyu.Holtzman.ea.2022` 报告随机标签几乎不伤害，并得出结论：演示主要传达格式、标签集合和输入的种类。:citet:`Wei.Wei.Tay.ea.2023` 发现这依赖于模型的大小：大模型跟随与标签词含义矛盾的标签，小模型不跟随。我们在 $k = 8$ 运行两项检验。

在第一项里，八个标签中份额 $\rho$ 被换成错误的；在 $\rho = 0.75$ 时四个标签里有一个正确，正如随机标签。在第二项里，每个标签 $y$ 被换成 $\sigma(y)$，其中 $\sigma$ 是四个类的一个置换，不把任何一个留在原处。演示于是完全一致，并且它们一致地与词矛盾：每一条体育标题都被叫做，比如说，Business。我们对照真实标签 $y$ 以及对照演示的映射 $\sigma(y)$ 给预测打分。

两项检验都用自然标签词和抽象词 `foo`、`bar`、`baz`、`zip` 运行。用抽象词时，模型只能从输入和标签的配对学习，一致的重新标注只是给类改名。对照 $\sigma(y)$ 的准确率于是应当等于 $\rho = 0$ 时的准确率，这给我们一个对照。

单元格打印准确率，并在其下打印带区间的差别，我们只引用其中一些。两条说明有助于读输出。它把一致的重新标注叫做 `deranged`，取自一个不把任何东西留在原处的置换的名称，即错排（derangement）。并且在下表每个模型的前两行里，列 `diff` 持有一个带区间的准确率。

```{.python .input #prompting-labels}
%%tab pytorch
RHOS = [0.0, 0.25, 0.5, 0.75, 1.0]
SIGMA_Y = np.stack([SIGMA[s][GOLD] for s in DRAWS])  # demonstrated labels
LABEL_ACC, rows, effects = {}, [], []
for model in MODELS:
    for words in WORDS:
        c = dict(model=model, words=words)
        sigma = (pred(**c, derange=True) == SIGMA_Y) * 1.0
        LABEL_ACC[model, words] = [correct(**c, rho=r).mean() for r in RHOS]
        LABEL_ACC[model, words, 'sigma'] = sigma.mean()
        rows.append({'model': model, 'words': words,
                     **dict(zip(map(str, RHOS), LABEL_ACC[model, words])),
                     'deranged vs y': correct(**c, derange=True).mean(),
                     'deranged vs sigma(y)': sigma.mean()})
        if words == 'natural':  # accuracies, each with its interval
            for name, v in (('y', correct(**c, derange=True)),
                            ('sigma(y)', sigma)):
                d, lo, hi = paired_ci(v.mean(0))
                effects.append({'model': model, 'effect': 'natural, '
                                f'deranged: accuracy against {name}',
                                'diff': d, 'lo': lo, 'hi': hi})
        else:  # the control: renaming abstract classes changes nothing
            effects.append({'model': model, 'effect': 'abstract: sigma(y) '
                            'deranged minus rho = 0', **compare(
                                sigma, correct(**c, rho=0.0))})
    drop = lambda w: (correct(model=model, words=w, rho=0.0) -
                      correct(model=model, words=w, rho=1.0))
    effects += [{'model': model, 'effect': f'drop rho 0 to 1, {w}',
                 **compare(drop(w), np.zeros_like(drop(w)))} for w in WORDS]
    effects += [
        {'model': model, 'effect': 'drop rho 0 to 1, abstract minus natural',
         **compare(drop('abstract'), drop('natural'))},
        {'model': model, 'effect': 'natural: rho = 0.75 minus k = 0',
         **compare(correct(model=model, rho=0.75),
                   correct(model=model, k=0))}]
print_table(rows)
print()
print_table(effects)
```

用自然词时，准确率随标签被损坏而下降。基座模型从正确标签的 0.75 到 $\rho = 0.75$ 的 0.63，再到每个标签都错时的 0.45，总共下降 30 个百分点。指令模型下降 22。因此标签被读了。

这如何与 Min 等人相符？我们的数字支持他们说法的一半。标签集合确实携带大部分好处：一行点名标签的话，在没有单个演示时，给了基座模型八个正确演示所给的那十个百分点（:numref:`subsec_lm_template_match`）。但错误标签在这里并非无害。四个标签里三个错，正如随机标签，八个演示并不比没有更好：对照 $k = 0$，差别对基座模型是 $-2$ 个百分点，对指令模型是 $-4.5$，区间包含零。这样的演示仍然展示标签词和答案的形式。若那种展示值那一行所给的十个百分点，错误标签大约付出同样多，二者抵消。

用抽象词时，模型几乎什么也学不到。八个正确演示给出 0.31 和 0.335，比猜测的 0.25 高几个百分点。这是本节关于这些模型仅从输入和标签的配对学到多少的最直接证据：从八个例子，几乎什么也没有。对照一致，尽管离猜测如此近，它几乎没有余地做别的：对照 $\sigma(y)$ 给重新标注的提示打分，把准确率改变 1 个百分点和 0，区间从 $-3$ 到 5 以及从 $-5$ 到 5.5。

用自然词的一致重新标注给出本节最清楚的结果之一。当八个演示一致认为体育被叫做 Business 时，模型仍对大约一半条目给出真实标签（0.51 和 0.52），并对大约 15% 跟随演示的映射，比随机猜测更少。在 17 亿个参数下，一个标签词的含义大多压过八个一致的相反例子，正如 Wei 等人对小模型所发现的。图中，空心标记显示对照 $\sigma(y)$ 打分的重新标注提示。

```{.python .input #prompting-labels-plot}
%%tab pytorch
keys = [(m, w) for m in MODELS for w in WORDS]
names = [f'{m}, {w}' for m, w in keys]
d2l.plot(RHOS, [LABEL_ACC[key] for key in keys], 'fraction of wrong labels',
         'accuracy', legend=names, xlim=(-0.05, 1.12), ylim=(0, 1),
         fmts=('C0-o', 'C0--s', 'C1-o', 'C1--s'), figsize=(4.5, 3))
ax = d2l.plt.gca()
ax.legend(names, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=2)
ax.axhline(0.25, color='gray', linestyle=':')  # chance
for i, (m, w) in enumerate(keys):  # derangement, scored against sigma(y)
    ax.plot([1.06], [LABEL_ACC[m, w, 'sigma']], 'os'[i % 2], mfc='none',
            color=f'C{i // 2}', markersize=8)
```

圆是自然词，方是抽象词，点线是猜测的准确率。空心圆落在它下面。说这些模型从演示学会了任务，会言过其实。它们被告知了那是哪一项任务。

### 上下文校准（Contextual Calibration）
:label:`subsec_lm_calibration`

一条提示可以在查询被读之前就偏向一个标签。单个演示显示一个标签而不显示别的，晚到的演示比早到的更重，有些标签词只是更频繁。:citet:`Zhao.Wallace.Feng.ea.2021` 提出测量这种偏好并去掉它。

想法用三行。假定读出表现得像一个后验，把来自标题 $x$ 的证据与提示其余部分所诱导的先验 $\pi(y)$ 结合起来，

$$\log p(y \mid x) = \log q(x \mid y) + \log \pi(y) - \log Z(x),$$

其中 $q(x \mid y)$ 测量标题与标签 $y$ 吻合得多好，$Z(x)$ 归一化。现在用一个没有内容的输入 $x_0$ 替换标题，例如 `N/A`。若这样一个输入与每个标签吻合得同样好，$q(x_0 \mid y) = c$，读出返回先验，$\log p(y \mid x_0) = \log \pi(y) + \textrm{const}$。这是论证的大胆一步，我们将检验它。从第一个方程减去先验留下

$$
\log p_\textrm{cal}(y \mid x) = \log p(y \mid x) - \log p(y \mid x_0) + \textrm{const},
$$
:eqlabel:`eq_lm_ctx_calibration`

这是均匀先验下的后验。取两个标签，$p(\cdot \mid x) = (0.6, 0.4)$ 且 $p(\cdot \mid x_0) = (0.8, 0.2)$。比率是 $(0.75, 2)$，归一化到 $(0.27, 0.73)$。提示如此强烈地偏向第一个标签，以至于它的概率 0.6 是对第二个的证据，预测翻转。

除以先验是 :numref:`subsec_label-shift-correction` 对标签偏移的校正，这里施加到一次预测上，以提示的先验为来源、均匀分布为目标。这个名称不应与 :numref:`sec_classification` 的校准（calibration）混淆，后者问分类器的置信是否匹配其准确率。`d2l.calibrate_labels` 实现 :eqref:`eq_lm_ctx_calibration`。它平均若干无内容输入的对数概率，我们称所得的标签上分布为*无内容先验*（content-free prior）。

```{.python .input #prompting-calibrate}
%%tab pytorch
#@save
def calibrate_labels(logprobs, content_free_logprobs):
    """Contextual calibration: subtract the mean log-probabilities (M, L)
    of content-free inputs from logprobs (N, L) and renormalize over the
    L labels; one content-free input may be given as an (L,) row. The
    mean is taken in log space; Zhao et al. (2021) average the
    probabilities instead."""
    logprobs = torch.as_tensor(logprobs)
    cf = torch.as_tensor(content_free_logprobs)
    if cf.ndim not in (1, 2) or cf.shape[-1] != logprobs.shape[-1]:
        raise ValueError(f'content-free log-probabilities {tuple(cf.shape)}'
                         f' are not (M, {logprobs.shape[-1]}) or '
                         f'({logprobs.shape[-1]},)')
    return torch.log_softmax(logprobs - cf.reshape(-1, cf.shape[-1]).mean(0),
                             dim=-1)
```

我们把它施加到 plain 布局、$k = 0$、1 和 4 的两个模型上，用 `N/A`、空字符串和 `[MASK]` 代替标题。第一张表给出前后的准确率，第二张给出最常被预测标签的份额，对平衡的预测那是 0.25。

```{.python .input #prompting-calibrate-grid}
%%tab pytorch
LP, n = ['lp0', 'lp1', 'lp2', 'lp3'], len(ITEMS)
item_boot = np.random.default_rng(0).integers(0, n, (2000, n))
draw_top_share = lambda p: (p[..., None] == np.arange(4)).mean(-2).max(-1)
CAL, acc_rows, share_rows = {}, [], []  # CAL: (before, after) predictions
for model, k in itertools.product(MODELS, (0, 1, 4)):
    v = torch.tensor(grid_values(LP, IDS, model=model, k=k))
    before = v[:, :n].argmax(-1).numpy()  # (draws, items)
    after = torch.stack([d2l.calibrate_labels(d[:n], d[n:])
                         for d in v]).argmax(-1).numpy()
    CAL[model, k] = before, after
    acc_rows.append({'model': model, 'k': k,
                     'before': (before == GOLD).mean(),
                     'after': (after == GOLD).mean(),
                     **compare((after == GOLD) * 1.0, (before == GOLD) * 1.0)})
    change = draw_top_share(after) - draw_top_share(before)  # per draw
    lo, hi = np.percentile((draw_top_share(after[:, item_boot]) -
                            draw_top_share(before[:, item_boot])).mean(0),
                           [2.5, 97.5])
    same = (np.sign(change) == np.sign(change.mean())).sum()
    share_rows.append({'model': model, 'k': k,
                       'before': draw_top_share(before).mean(),
                       'after': draw_top_share(after).mean(),
                       'change': show({'diff': change.mean(), 'lo': lo,
                                       'hi': hi, 'draws': 'n/a' if k == 0
                                       else f'{same}/{len(change)}'})})
print('accuracy, before and after calibration')
print_table(acc_rows)
print('\nshare of the most-predicted label, before and after calibration')
print_table(share_rows)
```

单个演示使预测一边倒。一个标签拿走基座模型预测的 52% 和指令模型的 44%，校准把二者都带到大约三分之一，在我们五次抽取的每一次里。没有演示时，没有可比较的不平衡可去掉。在 $k = 4$，校准对指令模型做相反的事：其最爱标签的份额从 36% 升到 42%，变化的区间从 2 到 9 个百分点，五次抽取中有四次。一次校正既可以加上一种偏好，也可以去掉一种。

平衡不是准确率。第一张表只有一行通过我们的规则，指令模型在 $k = 1$，增益 3 个百分点，区间从 0.5 到 6，五次抽取中有四次一致。基座模型更大的平均增益只在两次抽取里有同样符号。下一张表逐次抽取看 $k = 1$：单个演示的标签、无内容先验给它的概率，以及校准前后落到它上面的预测份额。

```{.python .input #prompting-calibrate-draws}
%%tab pytorch
rows = []
for model in MODELS:
    v = torch.tensor(grid_values(LP, IDS, model=model, k=1))
    before, after = CAL[model, 1]
    for s in DRAWS:
        y = TRAIN_Y[DRAW[s][0]]  # the one demonstrated label
        prior = v[s, n:].mean(0).softmax(-1)  # as calibrate_labels uses it
        rows.append({'model': model, 'draw': s, 'demo': NATURAL[y],
                     'prior of demo': prior[y].item(),
                     'acc. before': (before[s] == GOLD).mean(),
                     'acc. after': (after[s] == GOLD).mean(),
                     'share before': (before[s] == y).mean(),
                     'share after': (after[s] == y).mean()})
print('k = 1, by draw; share: of the predictions, the demonstrated label')
print_table(rows)
```

校准之前，被演示的标签吸引 41% 到 65% 的预测。无内容先验在十行中的九行给那个标签 0.74 到 0.98 的概率，减去它会过度校正。对基座模型，被演示的标签在每一次抽取里以预测的 7% 到 17% 结束，少于它公平的四分之一。这里大胆的一步失败了：无内容输入并不中立。一个没有东西可读的模型，比一条真实标题站在它前面时更乐意复制它见过的那一个标签。因此 $q(x_0 \mid y)$ 偏向被演示的标签，我们减去的先验太强，练习 :exref:`ex_lm_prompting-calibration` 算出随之而来的结果。

因此上下文校准是对一条明显一边倒的提示的校正，要用前后预测标签的份额来检查。平衡的演示去掉原因，那更好。

## 上下文学习与权重更新（In-Context Learning and Weight Updates）

### 上下文中的复制（Copying in Context）
:label:`subsec_lm_icl_copying`

模型使用其上下文时做什么？有一种机制是熟悉的。在 :numref:`sec_what-attention-computes` 里，一个两块模型完成了它从未见过的随机模式。它的*归纳头*（induction head）注意当前词元上一次出现之后的那个词元并复制它（:numref:`subsec_unseen-patterns`），这样的头也在大型语言模型里形成（:numref:`subsec_induction-larger-models`）。我们用那里所用的检验，在已发布模型里寻找它们的签名：一条被重复一次的随机词元序列。

我们知道该预期什么。无论模型预测什么，它对从 $V$ 个词元均匀抽出的目标的期望交叉熵至少是目标的熵 $\log V$。用这个词表的 $V = 151{,}643$ 个普通词元，没有模型能在第一份副本上平均低于 11.93 奈特，预期文本的模型会在那之上。在第二份副本上，会复制的模型应当接近零。

```{.python .input #prompting-induction}
%%tab pytorch
V = tok.vocab_size  # ordinary tokens; the ids above are special or padding
assert V == min(tok.added_tokens_decoder)
seq = torch.randint(0, V, (32, 64), generator=torch.Generator().manual_seed(0))
X = torch.cat([seq, seq], 1)[:8 if SMALL else 32]
losses = []
for chunk in X.split(8):  # the full logits of 8 sequences at a time
    chunk = chunk.to(base.device)
    with torch.inference_mode():
        logits = base(input_ids=chunk, use_cache=False).logits[:, :-1]
        losses.append(F.cross_entropy(logits.float().transpose(1, 2),
                                      chunk[:, 1:], reduction='none').cpu())
loss = torch.cat(losses)  # loss[:, j]: predicting token j + 1
first, second = loss[:, :63].mean(1), loss[:, 64:].mean(1)  # without 64
print(f'{len(X)} sequences of 2 x 64 tokens; bound ln {V:,} = '
      f'{math.log(V):.2f} nats')
for name, v in (('first copy', first), ('second copy', second)):
    print(f'{name}: {v.mean():.2f} nats per token (SD over sequences '
          f'{v.std():.2f})')
```

第一份副本每个词元花费 14.25 奈特，如预期在界之上，第二份 0.33 奈特，正确词元在 151,643 个里的几何平均概率大约 0.7。除了上下文，没有什么能告诉模型接下来是什么。

在 :numref:`tab_induction-evidence` 的证据层次中，这是最弱的，行为证据：它显示模型复制，并不点名做复制的部件。:numref:`sec_lm_interpretability` 的练习 :exref:`ex_lm_interp_induction` 寻找那些头。我们已经在一项任务内部看见同样的行为，当单个演示的标签拿走预测的 41% 到 65% 时。

给一条新标题分类要求的比复制更多，因为正确标签必须在上下文里的那些之中被选出。预训练语言模型是否通过某种类似在演示上做一步梯度下降来做到这一点——单个线性注意力（linear attention）头可以计算它（:numref:`sec_what-attention-computes` 的练习 :exref:`ex_what-attention-computes-in-context-regression`）——是有争议的 :cite:`Oswald.Niklasson.Randazzo.ea.2023,Shen.Mishra.Khashabi.2024`。我们把机制留作开放，改去比较程序：同样的带标签例子交给上下文学习和一次显式权重更新，我们看哪一个预测得更好。

### 冻结特征上的探针（A Probe on Frozen Features）
:label:`subsec_lm_icl_vs_probe`

使用预训练模型的最简单权重更新让模型不动。*探针*（probe）是拟合到冻结模型所计算特征上的线性分类器。我们的故意朴素。其特征是基座模型对一条周围没有提示的标题的最后隐藏状态，在词元上平均并标准化。在这些特征上它拟合带 L2 惩罚的逻辑回归。层和惩罚都不调。

```{.python .input #prompting-probe-def}
%%tab pytorch
def features(model, tokenizer, titles, batch_size=64):
    """Mean-pooled last hidden states of the titles alone, (n, d) fp32."""
    out = []
    for i in range(0, len(titles), batch_size):
        enc = tokenizer(list(titles[i:i + batch_size]), padding=True,
                        return_tensors='pt').to(model.device)
        pos = (enc.attention_mask.cumsum(-1) - 1).clamp(min=0)
        with torch.inference_mode():
            h = model.model(**enc, position_ids=pos,
                            use_cache=False).last_hidden_state.float()
        m = enc.attention_mask.unsqueeze(-1).float()
        out.append(((h * m).sum(1) / m.sum(1)).cpu())
    return torch.cat(out).numpy()

def probe_accuracy(X_train, y_train, X_test, y_test):
    """Accuracy and log-probabilities of a logistic-regression probe on
    standardized features (L2, C = 1) fit to the labeled examples."""
    scale = StandardScaler().fit(X_train)
    probe = LogisticRegression(C=1.0, max_iter=2000).fit(
        scale.transform(X_train), y_train)
    logp = probe.predict_log_proba(scale.transform(X_test))
    assert logp.shape[1] == 4, 'every class needs a labeled example'
    return (logp.argmax(1) == y_test).mean(), logp
```

已存储的网格持有探针在 4 到 64 个例子、以及 256 个例子上每一次抽取的预测，那些例子就是充当演示的同样标题。一次拟合被现场重复。

```{.python .input #prompting-probe}
%%tab pytorch
K_PROBE = [4, 8, 16, 32, 64, 256]
if RERUN:  # every draw and size; completes the regenerated grid
    test_x, rows = features(base, tok, TEST_TITLES[ITEMS]), []
    for s in DRAWS:
        train_x = features(base, tok, TRAIN_TITLES[DRAW[s]])
        for k in K_PROBE:
            _, logp = probe_accuracy(train_x[:k], TRAIN_Y[DRAW[s][:k]],
                                     test_x, GOLD)
            cond = dict(COND, layout='none', k=k, seed=s)
            rows += [head(cond, 'probe') + [i, *r, int(r.argmax()), 1]
                     for i, r in zip(ITEMS, logp)]
    pd.concat([grid, pd.DataFrame(rows, columns=COLS)]).to_csv(
        RERUN_PATH, index=False, float_format='%.6g')
    grid = read_grid(RERUN_PATH)
    with open(RERUN_PATH, 'rb') as f:
        sha1 = hashlib.sha1(f.read()).hexdigest()
    print(f'{RERUN_PATH}: {len(grid):,} rows, sha1 {sha1}')
    m = matched(grid, registered, 'probe')
    print(f'probe: {(m.pred == m.pred_old).sum():,} of {len(m):,} '
          'predictions as registered')
elif not SMALL:  # one fit, live: the 16 demonstrations of draw 0
    train_x = features(base, tok, TRAIN_TITLES[DRAW[0]])  # batched as above
    acc, logp = probe_accuracy(train_x[:16], TRAIN_Y[DRAW[0][:16]],
                               features(base, tok, TEST_TITLES[ITEMS]), GOLD)
    same = (logp.argmax(1) == pred(exp='probe', layout='none', k=16)[0]).sum()
    print(f'probe, draw 0, 16 examples: accuracy {acc:.3f}; {same} of '
          f'{len(ITEMS)} predictions as registered')
else:
    print('probe, draw 0, 16 examples: accuracy '
          f'{correct(exp="probe", layout="none", k=16)[0].mean():.3f}\n'
          '(the registered 1.7B run; without a GPU the probe is not fit)')
```

用抽取 0 的 16 个演示，探针达到 0.565 并复现其已存储的预测。图把探针放在三条上下文曲线旁边，其后的表在相等数目的带标签例子上比较基座模型的上下文准确率与探针。

```{.python .input #prompting-icl-vs-probe-plot}
%%tab pytorch
series = {'base, ICL (plain)': (K_BASE, dict(model='base')),
          'instruct, ICL (chat)': (K_INST, dict(model='instruct',
                                                layout='chat', instr=1)),
          'instruct, ICL (plain)': (K_INST, dict(model='instruct')),
          'base, probe': (K_PROBE, dict(exp='probe', layout='none'))}
acc = [np.array([correct(**c, k=k).mean(1) for k in ks])  # (k, draws)
       for ks, c in series.values()]
at = lambda ks: np.log2(np.maximum(ks, 0.5))  # a log2 axis, 0 at the left
d2l.plot([at(ks) for ks, _ in series.values()], [a.mean(1) for a in acc],
         'labeled examples', 'accuracy', legend=list(series),
         ylim=(0.25, 0.85), fmts=[f'C{i}-o' for i in range(4)],
         figsize=(5, 3.2))
ticks = sorted(set(K_BASE + K_PROBE))
ax = d2l.plt.gca()
for i in (0, 3):  # the range over draws: base ICL and the probe
    ks = list(series.values())[i][0]
    ax.fill_between(at(ks), acc[i].min(1), acc[i].max(1), color=f'C{i}',
                    alpha=0.15, lw=0)
ax.set_xticks(at(ticks), [str(k) for k in ticks])
ax.legend(list(series), loc='lower center', bbox_to_anchor=(0.5, 1.0),
          ncol=2);  # above the axes, clear of the curves
```

```{.python .input #prompting-icl-vs-probe-table}
%%tab pytorch
rows = [{'examples': k, **compare(correct(k=k), correct(
    exp='probe', layout='none', k=k))} for k in K_PROBE[:-1]]
print('ICL (base, plain) minus probe, at equal labeled data')
print_table(rows)
print(f'probe at 256: '
      f'{correct(exp="probe", layout="none", k=256).mean():.3f}')
```

线是五次抽取上的均值，带显示基座模型的上下文曲线和探针在抽取上的范围。指令模型 chat 曲线最左的点是依赖于指令行的零样本读出。在我们能比较的每一种大小上，上下文学习都领先这个探针，在全部五次抽取里。它的领先在四个例子时是 36.5 个百分点，在 16 时是 17。在 32 和 64 时仍是 7 个百分点，区间大约从 2 到 11。差距收窄，并不合拢。有 256 个例子时，探针到达 0.76，即提示在四到八个时已有的准确率。更好特征上调过的探针大概会更近，我们没有试过。

差距的原因不难看见。提示从模型关于单词 Sports 所知的东西出发。探针从无出发，必须从一把点在大约两千维里找到四个方向。在另一端，长上下文模型在数百或数千个演示上继续改进 :cite:`Agarwal.Singh.Zhang.ea.2024`，我们的 64 只碰到那种体制。

比较是在相等的带标签数据上，代价远不相等。一个演示随每一次查询被再次处理，而探针的例子在拟合时被处理一次。最后一个单元格计数每次查询的提示词元，以及它们在 :numref:`sec_kv-cache` 的键值缓存（key–value cache, KV cache）里所占的内存，该缓存为 28 层中每一层的 8 个键值头各存每个词元的一个键和一个值。

```{.python .input #prompting-cost}
%%tab pytorch
cfg = base.config  # K and V of every layer, per token, in bf16 as served
kv_bytes = (cfg.num_hidden_layers * 2 * cfg.num_key_value_heads *
            cfg.head_dim * torch.bfloat16.itemsize)
probe_tokens = np.mean(n_tokens(tok, list(TEST_TITLES[ITEMS])))  # headline
rows = []
for k in K_BASE:
    cond = dict(COND, k=k, seed=-1 if k == 0 else 0)
    t = np.mean(n_tokens(tok, build_prompts(cond, TEST_TITLES[ITEMS])))
    rows.append({'k': k, 'tokens per query': t, 'vs probe': t / probe_tokens,
                 'KV cache (MB)': t * kv_bytes / 1e6})
table = pd.DataFrame(rows)
table.insert(2, 'vs k = 0', table['tokens per query'] / table.iloc[0, 1])
print(f'probe: {probe_tokens:.1f} tokens per query; KV cache {kv_bytes:,} '
      'bytes per token in bf16')
print_table(table, digits=1)
```

一条标题有 10 个词元，那就是探针的前向传播所读的全部。一条 16 样本提示有大约 290 个词元，是 30 倍，并占用 34 MB 缓存；在 64 样本时它有一千多个词元和 133 MB。这是在一台从头计算每一条提示的服务器上的代价。演示是所有查询共享的前缀，因此服务器可以计算一次它们的键和值，此后一次查询大约只花费它自己的词元（练习 :exref:`ex_lm_prompting-prefix-cache`）。

以演示为条件不改变任何权重，并随每一次查询重复。探针改变一个小分类器的权重，让模型保持原样。微调改变模型本身。对一把带标签例子和几次查询，提示是正确的工具，而且差距很大。对一项有数百个带标签例子和许多查询的固定任务，拟合的分类器达到 8 样本提示的准确率，并且运行便宜得多。

### 少样本分数的范围（The Scope of a Few-Shot Score）

那么，一个少样本分数测量什么？出来的数属于进去的一切：检查点、模板及其思考开关、指令行、演示、它们的数目和顺序、标签词，以及读取答案的方式。一份报告应当陈述全部这些，在抽取和顺序上平均，并且只在同样的提示下比较模型。除了最后一项，我们改变了全部这些。除了与生成回复的两次比较，本节每一个数都来自一个下一个词元，限制在我们事先知道的四个词上，模型的思考关闭。大多数任务没有那种答案：它们的选项是整句，或者答案被生成，或者模型被指望在回复之前推理。我们让模型推理的那一次，它的准确率从 0.275 升到 0.70。读取答案的方式如何改变一个分数，是 :numref:`sec_lm_scoring` 的问题。

## 小结

一条提示作为词元编号到达模型，对聊天模型，模板选择它们，直到关掉思考的那四个词元。可以通过把 softmax 限制在标签词上来从下一个词元读取标签，标签质量说那个读出是模型的答案，还是只是它在本来不会写出的词之间的偏好。在两个 17 亿参数的检查点上，空思考块的四个词元把基座模型从 0.77 带到机会水平，一行指令对一个检查点值八个演示，并误导它的兄弟。兄弟一旦那一行说 “Classify”，或一旦被允许思考，就恢复了。演示首先教会答案的形式，仅凭顺序就改变八个预测中的一个，并且大多未能推翻标签词的含义。在相等的带标签数据上，上下文学习在最多 64 个例子上胜过一个朴素线性探针，代价是每次查询多许多倍的词元。

## 练习

1. **成对差别的样本量。** 两个条件在同样的 $n$ 个条目上打分。它们的预测在 15% 的条目上正确性不同，它们的准确率相差 3 个百分点。
    1. 证明成对差别的标准误（standard error）接近 $\sqrt{0.15/n}$，并求出 95% 半宽 $1.96 \sqrt{0.15/n}$ 等于 3 个百分点差别时的 $n$。
    1. 若两个条件在不同条目上打分，每个准确率接近一半，同样的半宽对每个条件需要多少条目？
    1. 计算本节 200 个条目的成对半宽，并与表中的区间相比较。顺序或布局的效应必须多大，200 个条目才能确立它？

1. **上下文校准，加以检视。** 假定
   $\log p(y \mid x) = \log q(x \mid y) + \log \pi(y) - \log Z(x)$。
    1. 把 :eqref:`eq_lm_ctx_calibration` 中的常数写成对标签的求和。它依赖于 $x$ 吗，它能改变一次预测吗？
    1. 假定无内容输入携带证据，$q(x_0 \mid y) = c(y)$。证明校准后的分布保留偏置 $-\log c(y)$。:numref:`subsec_lm_calibration` 逐次抽取表的哪些行看起来像这样一种偏置？
    1. 校准给 logit 加上每类一个常数。证明它不能校正一个证据项 $q(x \mid y)$ 本身把错误标签排在第一的条目。
    1. `d2l.calibrate_labels` 在无内容输入上平均对数概率，而 :citet:`Zhao.Wallace.Feng.ea.2021` 平均概率。构造两个标签上的两个无内容分布，使两种平均对 $p(\cdot \mid x) = (0.6, 0.4)$ 导致不同的预测。哪一种平均被一个自信的无内容输入主导？
   :exlabel:`ex_lm_prompting-calibration`

1. [code] **逐次抽取。** 本节的表在五次抽取上平均。全部部分在已存储的网格上运行，不需要 GPU。
    1. 在 :numref:`subsec_lm_num_demos` 里，指令模型的抽取 0 在 $k = 4$ 预测了四个标签中的两个。一次抽取的提示是嵌套的，因此在 plain 布局里从 $k = 1$ 到 $k = 16$ 跟随这次抽取，并列出它的准确率和它预测的标签。在哪个 $k$ 第一个标签消失，在哪个 $k$ 提示已经恢复？基座模型读同样的演示。它在同样的 $k$ 绊倒吗？
    1. 对 plain 布局里的两个模型，分别对每次抽取计算从 $k = 0$ 到 $k = 4$ 的增益。在没有抽取 0 的情况下，重新计算两个增益的差及其成对区间。$-0.11$ 的平均差有多少是这一次抽取的作品？
    1. `compare` 的区间重采样条目并保持五次抽取固定。写一个自助法，先有放回地重采样抽取，再重采样条目。把它施加到指令模型在 $k = 8$ 时 chat 布局与 plain 布局的比较（:numref:`subsec_lm_template_match`），以及 $k = 4$ 时的同一比较，那里一条 plain 提示崩溃了。现在区间在哪个 $k$ 跨过零？在 $k = 8$ 它仍排除零。为什么那并不表明纯文本对这个模型是更好的布局？
   :exlabel:`ex_lm_prompting-draws`

1. [code] **质量去了哪里。** 标签质量说标签持有多少概率。它并不说其余由什么持有。
    1. 对 :numref:`subsec_lm_label_reader` 的四条 4 样本提示，标签在杯赛决赛之后持有 0.89 的概率，在另外三条标题之后至多 0.16。对每条提示，打印基座模型在 `Topic:` 之后十个最可能的下一个词元。哪些词元持有四个标签所缺的概率？其他标签词会收集到更多吗？
    1. 对 chat 布局里的指令模型，为没有演示的四条标题打印同样的列表，带 `SYSTEM` 行和不带。不以标签开始的回复如何开始？
    1. 把四个演示作为助手回合加上，并去掉那一行。在 :numref:`subsec_lm_label_mass` 里，这样的提示的标签质量低于 1%。模型开始写什么？从提示末尾去掉空思考块并比较。
   :exlabel:`ex_lm_prompting-mass`

1. [code] **那一行的措辞。** ● :numref:`subsec_lm_label_mass` 里改写指令行的单元格留下三个未决问题。它做完时删除指令模型，因此在那一点之前工作。
    1. 对四种措辞中的每一种，在 200 个测试条目上计算标签质量，正如标签质量表对 `SYSTEM` 所做的。哪些读出是模型的答案？
    1. 颠倒说 “Classify” 的那一行里标签的顺序。用 `SYSTEM` 时，颠倒它们把 World 的份额从 97.5% 带到 73%。它 44.5% 的份额以及准确率发生什么？给出成对区间。
    1. 打开思考时，大约六条回复里有一条按规则不点名标签。读这些回复。它们用什么代替标签词，一条更宽松的规则会把多少算作正确？为什么这样一条规则必须在读回复之前固定？
   :exlabel:`ex_lm_prompting-wording`

1. [code] **逐位置的复制。** :numref:`subsec_lm_icl_copying` 的实验在每份副本上平均损失，并漏掉第二份副本的第一个词元。
    1. 为什么没有模型能预测那个词元？
    1. 对全部 127 个被预测词元，画出平均损失对照位置。进入第二份副本多少个词元之后损失落到 1 奈特以下，为什么不是立刻？
    1. 追加第三份副本。它比第二份更便宜吗？用长度为 8 和 256 个词元的序列重复，并描述第二份副本的代价如何依赖于模式的长度。

1. [code] **前缀缓存。** ● 少样本提示的演示是所有查询共享的前缀。
    1. 对抽取 0 的 16 样本 plain 提示，检查每一条提示的词元编号都以共享前缀的词元编号开始。前缀必须在哪个字符结束，这一点才成立？
    1. 用 `use_cache=True` 让基座模型在前缀上运行一次，保留返回的 `past_key_values`，把它们扩展到批量大小，并从缓存的前缀计算 200 个测试条目的标签对数概率。检查预测等于 `d2l.label_logprobs` 的那些，并且对数概率相差不超过 :numref:`subsec_lm_label_reader` 的检验里组批所造成的。
    1. 用 `d2l.Benchmark` 给两条路径计时，并把加速与本节最后一张表里 $k = 16$ 和 $k = 0$ 的提示词元之比相比较。什么限制了加速？
   :exlabel:`ex_lm_prompting-prefix-cache`

1. [code] **近因。** ● 对每一次抽取和每一类 $c$，重排八个演示使类 $c$ 的两个排在最后，并用 plain 布局里的基座模型给 200 个测试条目和三个无内容输入打分。
    1. 当类 $c$ 的两个演示排在最后时，对类 $c$ 的预测份额比它们排在最前时超出多少？给出成对区间。
    1. 施加 `d2l.calibrate_labels`。超出消失了吗，准确率改变了吗？近因是 :eqref:`eq_lm_ctx_calibration` 意义上的先验吗？
   :exlabel:`ex_lm_prompting-recency`

1. [code] **顺序对照抽取。** ●● 一个被报告的 8 样本准确率是一次抽取的一种顺序。对 plain 布局里的基座模型，给 20 次八个演示的抽取打分，每一次以 20 种随机顺序，在 200 个测试条目上。
    1. 估计抽取之间准确率的方差，以及一次抽取的顺序之间的方差，各自带一个在抽取和顺序上的自助法区间，在减去仅条目抽样对各自贡献的那一部分之后。
    1. 二者哪一个更大？一份报告应当在多少次抽取和顺序上平均，使它的平均准确率来自这两个来源的标准误低于一个百分点？
    1. 对 20 次抽取中的每一次重复 :numref:`subsec_lm_order` 的置换检验。在多大份额的抽取里 $p$ 低于 0.05？
   :exlabel:`ex_lm_prompting-order-draws`

1. [extended] **基座模型的一条更好提示。** ●● 基座模型在 plain 布局里用八个演示得分 0.75。设计一条以新鲜抽取确认的幅度胜过它的提示。你可以改变布局（:numref:`subsec_lm_formats` 的 `qa` 和 `chat_single` 是可以开始的地方）、格式字符串、指令行、标签词和顺序，但不能改变演示。在抽取 0 到 4 上开发提示，并在你事先没有看过的五次抽取上报告它，并说明为什么需要那种分离。报告带成对区间的准确率、标签质量，以及每条提示每次查询的提示词元。
   :exlabel:`ex_lm_prompting-layout`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §18.3]{.kicker}

提示与上下文学习<br>**聊天模板 · 读取标签 · 演示 · 顺序与标签 · 校准 · 探针**
:::
:::

::: {.slide title="四个已解答例子改变基座模型写出什么（Four Solved Examples Change What a Base Model Writes）"}
[问题]{.kicker}

Qwen3-1.7B-Base 是一个**基座模型**：只被训练来预测下一个词元。

| 提示 | 基座模型续写为 |
|---|---|
| `What is the topic of this news headline?` `Local team wins cup final` | `The topic of this news headline is a local team winning a` |
| 四条已解答标题，然后 `Headline: Local team wins cup final` `Topic:` | `Sports`，然后另一条它自己的标题 |

- 提示里的已解答例子是**演示**。从它们获得一项任务、没有任何权重改变，是**上下文学习（ICL）**。
- 在 200 条测试标题上，没有演示时 1 条回复是标签词。有四个时，83% 是，65.5% 正确。

::: {.d2l-note .warn}
模型续写一种词元模式。一个分数有多少由那种模式决定？
:::
:::

::: {.slide title="学完这套幻灯片，你将能够（By the End of This Deck You Can）"}
[目标]{.kicker}

- 把聊天模板读作模型接收的词元编号；
- 从一个下一个词元读取标签，并检查它背后的标签质量；
- 设计一项成对的少样本实验并读取其区间；
- 说出演示的数目、顺序和标签以及一行指令对准确率做什么；
- 校正一条提示的标签先验，并在相等的带标签数据上把提示与探针相比较。

**贯穿例子：**标题 “Local team wins cup final”、四个主题（World、Sports、Business、Tech）、200 条 AG News 标题，以及两个 17.2 亿参数的检查点。Qwen3-1.7B-Base（**基座**）只被训练来预测下一个词元。Qwen3-1.7B（**指令**）在对话和指令上被进一步训练。
:::

::: {.slide title="提示是分数首先依赖的东西（The Prompt Is the First Thing a Score Depends On）"}
[本节位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 乐章 | 节 |
|---|---|
| 打开一个检查点 | 用 Hugging Face 使用预训练模型 |
| | 用本书自己的代码运行已发布检查点 |
| 测量它 | **提示与上下文学习** |
| | 给语言模型打分 |
| | 评测套件、评判者与误差条 |
| 内部与外部 | 可解释性 |
| | API 之后的模型 |
:::

::: {.col .narrow}
- **用到：**已发布检查点的钉扎加载器和贪心生成器。
- **略去：**多个词元的答案、回答之前的推理、微调。
:::
:::
:::

::: {.slide title="聊天模型读取词元编号，模板选择它们（A Chat Model Reads Token Ids, and the Template Chooses Them）"}
[作为词元序列的提示]{.kicker}

![](../img/mdl-lm-pretrained-chat-template.svg){width=100%}

**聊天模板**是随分词器附带的一段程序，把带角色的消息变成词元，并用**生成前缀** `<|im_start|>assistant\n` 打开回复。**思考**是答案之前思考块里的推理；`enable_thinking=False` 写出一个空的。
:::

::: {.slide title="默认思考状态属于每个模板文件（The Default Thinking State Belongs to Each Template File）"}
当未给出 `enable_thinking` 时，`<|im_start|>assistant\n` 之后是什么，对我们的两个检查点以及 Qwen3.5 家族的两个模型：

| 模板属于 | 续写为 | 默认思考 |
|---|---|---|
| Qwen3-1.7B | 无 | 是 |
| Qwen3-1.7B-Base | 无 | 是 |
| Qwen3.5-2B | `<think>\n\n</think>\n\n` | 否 |
| Qwen3.5-4B | `<think>\n` | 是 |

用 `enable_thinking=False` 时，四个都以空块结束。

::: {.d2l-note .rule}
显式传入 `enable_thinking`。基座模型随附其兄弟模板的一个版本：那一列描述文件，而不是一个从未被教过思考的模型。
:::
:::

::: {.slide title="语言模型通过读取一个下一个词元变成分类器（A Language Model Becomes a Classifier by Reading One Next Token）"}
[读取标签]{.kicker}

$$p(y \mid x) = \frac{\exp(z_{t_y})}{\sum_{y'} \exp(z_{t_{y'}})}$$

- $x$：提示里的标题。$t_y$：标签 $y$ 的词的第一个词元。$z_t$：下一个位置上词元 $t$ 的 logit。求和跑遍标签。这就是**读出**。
- **标签质量：**完整 softmax 给标签词元合在一起的概率。公式把它除掉。
- 四条已解答标题，然后杯赛决赛：Sports 0.999，标签质量 0.89。

::: {.d2l-note}
重新归一化的分布无论起初概率多么小都加起来为 1。
:::
:::

::: {.slide title="一个标签词是两个不同的词元（One Label Word Is Two Different Tokens）"}
| 词 | `Topic:` 之后的编号 | 换行之后的编号 |
|---|---|---|
| World | 4337 | 10134 |
| Sports | 13180 | 40979 |
| Business | 8025 | 22727 |
| Tech | 17374 | 34097 |

- 词元带着它的前导空格：两种提示之间没有编号被共用。
- 提示以 `Topic:` 结束：杯赛决赛的标签质量 0.89，另外三条标题 0.11 到 0.16。我们自己键入空格：0.000。
- 数据集的类名 `Sci/Tech` 是三个词元，因此标签词是 `Tech`。
:::

::: {.slide title="检查：这些读出中哪一个是模型的答案？（Check: Which of These Read-Outs Is the Model's Answer?）"}
[检查]{.kicker}

一条没有演示的提示：一行点名四个标签，然后 “Local team wins cup final”。

@!prompting-template-mismatch

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。**只有指令模型的行。基座行建立在标签质量 0.000 和 0.02 之上：模型不会写出的词之间的一种偏好。指令模型的贪心回复点名 `World`：答案是它自己的，并且是错的。
:::
:::
:::

::: {.slide title="一组演示有四种布局（One Set of Demonstrations Has Four Layouts）"}
[少样本提示]{.kicker}

| 布局 | 一个演示 | 提示以什么结束 |
|---|---|---|
| `plain` | `Headline: …` `Topic: Sports` | `Topic:` |
| `qa` | `Q: …` `A: Sports` | `A:` |
| `chat_multi` | 一个用户回合，然后一个助手回合 `Sports` | 生成前缀和思考块 |
| `chat_single` | 纯文本，在一条用户消息里 | 生成前缀和思考块 |

- $k$ 个演示做成一条 $k$ 样本提示。一个也没有时是零样本。
- 在 `chat_multi` 里，查询的答案跟在空思考块之后，演示的答案并不。
- 分隔符、间距和大小写把准确率移动许多个百分点（Sclar 等人，2024）。
- 下面，**plain** 是 `plain`，**chat** 是 `chat_multi`，思考关闭。
:::

::: {.slide title="每一次比较都是成对的：同样的 200 个条目，五次抽取（Every Comparison Is Paired: Same 200 Items, Five Draws）"}
[实验]{.kicker}

::: {.cols .vc}
::: {.col}
| 因子 | 取值 |
|---|---|
| 模型 | 基座、指令 |
| 布局 | plain、chat、没有思考块的 chat |
| 演示 $k$ | 0、1、2、4、8、16、32、64 |
| 指令行 | 无、点名标签、标签颠倒 |
| 顺序 | 同样 8 个的 4 种顺序 |
| 标签 | 错误份额；重新标注；自然或抽象词 |
:::

::: {.col .narrow}
- 200 条 AG News 测试标题，每类 50 条。
- 一次**抽取**：演示的一次随机选择。5 次抽取。
- 200 个条目上的非成对区间：$\pm 7$ 个百分点。成对时，只有两条提示不同的那些条目增加噪声。
:::
:::

::: {.d2l-note .rule}
一个效应：成对差别的 95% 自助法区间排除 0，并且 5 次抽取中有 4 次符号一致。区间重采样条目，不重采样抽取。
:::
:::

::: {.slide title="演示首先教会答案的形式（Demonstrations Teach the Form of the Answer First）"}
[演示的数目]{.kicker}

| 基座模型，plain 布局 | $k = 0$ | $k = 4$ | $k = 8$ | $k = 64$ |
|---|---|---|---|---|
| 四个标签上的读出，准确率 | 0.65 | 0.76 | 0.75 | 0.79 |
| 生成，回复是标签词 | 0.005 | 0.83 | | |
| 生成，精确匹配 | 0.005 | 0.655 | | |

- 读出，0 到 4：+0.11，区间 0.06 到 0.15。64 相对 8：+0.045，区间 0.01 到 0.08。
- 读出问模型偏好哪个标签。生成问它是否根本点名一个标签。
- 在 $k = 0$，四个标签持有不到 2% 的概率。

::: {.d2l-note}
四个演示：读出大约 10 个百分点，并且从几乎没有标签词到大约三条回复里两条正确。
:::
:::

::: {.slide title="空思考块的四个词元把基座模型降到机会水平（Four Tokens of an Empty Think Block Drop the Base Model to Chance）"}
[模板]{.kicker}

基座模型，8 个演示：

| 提示 | 准确率 |
|---|---|
| 纯文本 | 0.75 |
| 聊天模板，空思考块 | 0.26 |
| 聊天模板，默认结尾 | 0.77 |

- 0.26 是在四个标签中猜测。
- 没有该块时，模板不花费什么：对照纯文本 +0.03，区间 $-0.01$ 到 0.06。
- 基座模型读 chat 布局。它从未被教过 `<think>\n\n</think>\n\n` 意味什么：用纯文本提示它。
:::

::: {.slide title="一行指令帮助基座模型并误导它的兄弟（One Instruction Line Helps the Base Model and Misleads Its Sibling）"}
[指令]{.kicker}

没有演示，plain 布局，读出的准确率：

| 指令行 | 基座 | 指令 |
|---|---|---|
| 无 | 0.65 | 0.68 |
| "Name the topic of each news headline: World, Sports, Business or Tech." | 0.755 | 0.31 |
| 同一句，标签颠倒 | 0.70 | 0.485 |

- 基座：仅那一行等于 8 个演示（0.747）。
- 指令，chat 布局：按标签顺序 0.275 或 0.37。`World` 是其预测的 97.5% 或 73%。
- 为什么是 `World`？不是读出（模型写出它），不是列表里的位置，不是模板。剩下那句话，以及思考。
:::

::: {.slide title="改写或被允许思考后，指令模型再次分类（Reworded or Allowed to Think, the Instruct Model Classifies Again）"}
指令模型，chat 布局，没有演示；“…” 代表 “World, Sports, Business or Tech”。

| 指令行 | 思考 | 准确率 | 最常预测 |
|-----------------------------------------------|-------|-------|------------|
| "Name the topic of each news headline: …" | 关 | 0.275 | World, 97.5% |
| "Which topic does this news headline belong to: …?" | 关 | 0.31 | World, 85.5% |
| "Classify the news headline into one of four topics: …" | 关 | 0.605 | World, 44.5% |
| 同一句，然后 "Answer with the topic only." | 关 | 0.635 | World, 44.5% |
| "Name the topic of each news headline: …" | 开 | 0.70 | Business, 27% |

- 关：标签是下一个词元。开：思考块之后回复的第一行。
- “Classify”：+33 和 +36 个百分点。思考：+42，中位数接近 300 个生成词元。

::: {.d2l-note .rule}
告诉聊天模型其标签有效。一句话把它弄坏了：测量系统行做什么。
:::
:::

::: {.slide title="标签质量说读出是谁的答案，不说它是否正确（Label Mass Says Whose Answer a Read-Out Is, Not Whether It Is Right）"}
没有演示，plain 布局：200 条标题上的平均标签质量，以及读出的准确率。

| 指令行 | 基座：质量 | 准确率 | 指令：质量 | 准确率 |
|---|---|---|---|---|
| 无 | 0.016 | 0.65 | 0.008 | 0.68 |
| 点名标签 | 0.84 | 0.755 | 0.685 | 0.31 |

- 低质量：模型不会写出的词之间的一种偏好。它可以很有根据。
- 高质量：模型的答案。对指令模型，它是二者中更差的。
- 指令，chat 布局，没有行：即使有 8 个演示，质量也低于 0.01。带那一行和 4 个演示：0.99（各一次抽取）。

::: {.d2l-note .rule}
在读出旁边打印标签质量。抬高它之后，再次测量准确率。
:::
:::

::: {.slide title="检查：半宽 3 个百分点需要多少条目？（Check: How Many Items for a Half-Width of 3 Points?）"}
[检查]{.kicker}

两条提示在 15% 的条目上正确性不同，准确率相差 3 个百分点。当两条提示在同样条目上打分时，多少条目给出 3 个百分点的 95% 半宽？在不同条目上呢？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。**成对：$1.96\sqrt{0.15/n} = 0.03$ 给出 $n \approx 640$。非成对，准确率接近一半：$1.96\sqrt{0.5/n} = 0.03$ 对每条提示给出 $n \approx 2{,}100$。有 200 个成对条目时，半宽是 5 个百分点。
:::
:::
:::

::: {.slide title="仅顺序就改变八个预测中的一个（Order Alone Changes One Prediction in Eight）"}
[对演示的敏感性]{.kicker}

::: {.cols .vc}
::: {.col}
- 同样的 8 个演示以 4 种顺序，5 次抽取（点的列）。
- 在两种顺序之间翻转的预测：13%（基座），12%（指令）。把同样的提示打分两次，一个也不翻转。
- 准确率在顺序上的标准差：0.033 和 0.023，比没有任何顺序更好时更多（结果在顺序之间打乱，$p \le 0.004$）。
- 基座模型的一次抽取：0.655 到 0.78。
:::

::: {.col .fig}
@!prompting-order-plot
:::
:::
:::

::: {.slide title="错误标签付出准确率，但词义胜过八个例子（Wrong Labels Cost Accuracy, but Word Meaning Beats Eight Examples）"}
::: {.cols .vc}
::: {.col .fig .big}
@!prompting-labels-plot
:::

::: {.col}
- 自然词，每个标签都错：$-0.30$（基座），$-0.22$（指令）。
- 四个标签里三个错：8 个演示的增益消失了。Min 等人（2022）发现随机标签几乎不伤害。
- 诸如 `foo` 的抽象词：最好 0.31 和 0.335。猜测：0.25。
- 每个标签换成一个固定的另一个（空心圆）：一半条目是真实标签，演示标签在 0.16（基座）、0.14（指令）。
:::
:::
:::

::: {.slide title="上下文校准除掉提示的标签先验（Contextual Calibration Divides Out the Label Prior of the Prompt）"}
[校准]{.kicker}

读出作为来自标题 $x$ 的证据 $q$ 乘以提示其余部分所诱导的先验 $\pi$，带归一化因子 $Z$：

$$\log p(y \mid x) = \log q(x \mid y) + \log \pi(y) - \log Z(x)$$

假定诸如 `N/A` 的无内容输入 $x_0$ 返回先验（下一张幻灯片检验这一点）。减去它：

$$\log p_\textrm{cal}(y \mid x) = \log p(y \mid x) - \log p(y \mid x_0) + \textrm{const}$$

::: {.d2l-note}
$p(\cdot \mid x) = (0.6, 0.4)$ 且 $p(\cdot \mid x_0) = (0.8, 0.2)$ 给出比率 $(0.75, 2)$ 和校准后的 $(0.27, 0.73)$。预测翻转（Zhao 等人，2021）。
:::
:::

::: {.slide title="校准平衡一条单样本提示；准确率未必跟随（Calibration Balances a One-Shot Prompt; Accuracy May Not Follow）"}
一个演示，plain 布局：

| | 基座 | 指令 |
|---|---|---|
| 最常预测标签的份额，之前 | 0.52 | 0.44 |
| 校准之后 | 0.35 | 0.33 |
| 准确率，之前 | 0.64 | 0.70 |
| 校准之后 | 0.71 | 0.73 |
| 准确率上升的抽取 | 5 中的 2 | 5 中的 4 |

- 在 10 次抽取中的 9 次，无内容先验给被演示的标签 0.74 到 0.98：多于它对真实标题的拉力。
- 校准过度校正：那个标签落到基座模型预测的 7% 到 17%。

::: {.d2l-note .rule}
平衡的演示去掉原因。
:::
:::

::: {.slide title="已发布模型复制一条被重复的随机序列（A Released Model Copies a Repeated Random Sequence）"}
[上下文学习]{.kicker}

32 条 64 个均匀随机词元的序列，每条重复一次，穿过基座模型：

@!prompting-induction

- 第一份副本：对 $V = 151{,}643$ 个等可能词元，没有模型能平均低于 $\log V = 11.93$ 奈特。
- 第二份副本：0.33 奈特，正确词元的几何平均概率大约 0.7。
- 任务里的同样行为：一个演示的标签拿走预测的 41% 到 65%。

::: {.d2l-note}
行为证据：模型从其上下文复制。没有部件被识别。
:::
:::

::: {.slide title="提示在最多 64 个例子的每一种大小上都胜过朴素探针（The Prompt Beats a Plain Probe at Every Size up to 64 Examples）"}
[提示或探针]{.kicker}

::: {.cols .vc}
::: {.col .fig}
@!prompting-icl-vs-probe-plot
:::

::: {.col}
- **探针**：冻结基座模型对单独标题的平均隐藏状态上的线性分类器。
- 线：5 次抽取的均值。带：它们的范围。
- 提示（蓝）减去探针（红）：4 个例子时 0.365，16 时 0.17，64 时 0.07（区间 0.03 到 0.11）。
- 在 256 个例子时探针达到 0.76，正如 8 样本提示。
:::
:::

::: {.d2l-note}
提示从模型关于单词 Sports 所知的东西出发。探针从无出发。
:::
:::

::: {.slide title="一条 16 样本提示花费探针 30 倍的词元（A 16-Shot Prompt Costs 30 Times the Tokens of a Probe）"}
探针只读标题，10 个词元。提示随每一次查询再次读取它的 $k$ 个演示。

| $k$ 条带标签标题 | 每次查询的提示词元 | 对照探针的 10 | 键值缓存 |
|---|---|---|---|
| 0 | 15 | 1.5 | 1.8 MB |
| 4 | 90 | 9 | 10 MB |
| 16 | 293 | 29 | 34 MB |
| 64 | 1,163 | 117 | 133 MB |

- 每个词元的缓存：28 层中 8 个宽度 128 的头的键和值，$2 \cdot 28 \cdot 8 \cdot 128$ 个 2 字节的数。
- 演示是所有查询共享的前缀。缓存一次之后，一次查询大约只花费它自己的词元。
:::

::: {.slide title="检查：提示还是探针？（Check: Prompt or Probe?）"}
[检查]{.kicker}

情形 A：12 条带标签标题和 50 次查询。情形 B：2,000 条带标签标题和每天一百万次查询。每一种用哪种方法？

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。**A：提示。在 16 个例子时探针落后 17 个百分点，50 次查询使更长的提示便宜。B：拟合的分类器。有 256 个例子时探针已经匹配 8 样本提示，并且它每次查询读 10 个词元，而不是数百个。
:::
:::
:::

::: {.slide title="收束（Wrap-up）"}
- 一条提示是词元编号。模板选择它们，空思考块的四个词元把基座模型从 0.77 带到 0.26。
- 从一个下一个词元读取的标签需要正确的标签词元和标签质量。质量很少时，它是偏好，不是答案。
- 四个演示：读出 +10 个百分点，生成里精确匹配从 0 到 0.655。一行指令：基座模型 +10 个百分点，指令模型 $-37$，直到那一行说 “Classify” 或模型可以思考。
- 顺序翻转八个预测中的一个。词义胜过八个一致的例子。校准平衡一条单样本提示。
- 提示在最多 64 个带标签例子上胜过朴素探针，16 样本时词元是 30 倍。

**下一节：**同样的模型，在读取答案的不同方式下。
:::
