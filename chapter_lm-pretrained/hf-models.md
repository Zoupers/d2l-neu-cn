# 用 Hugging Face 使用预训练模型（Pretrained Models with Hugging Face）
:label:`sec_lm_hf_models`

上一次我们运行别人训练好的权重（weight）时，是自己写加载器的：对我们的 `GPT` 类做一次构造调用，再手写一张从 GPT-2 发布版的张量（tensor）名称到我们名称的映射（:numref:`subsec_gpt-loading`）。向那个模型（model）提一个问题，它会做自己被训练去做的事：把这一页续写下去。今天发布的模型会回答问题，也不再有人为每一个模型写加载器。Transformers 库的几行代码就能下载一个当前的开放模型并运行它。

这类便利回答不了本书教我们提出的任何一个问题。那几行代码下载了什么？模型处理一条长提示（prompt），或同时处理许多提示，需要多少内存？它能写多快？同样这几行代码下个月还会加载同一个模型吗？

自 2019 年起，Transformers 库 :cite:`Wolf.Debut.Sanh.ea.2020` 把许多架构（architecture）放在同一个加载接口之后。它的同伴 Hugging Face Hub 把每个模型存成一个 git 仓库，里面有配置（configuration）文件、分词器（tokenizer）和张量。运行模型的代码属于这个库，配置则告诉库该运行哪段代码、用哪些形状。因此配置就是模型的蓝图：每一个形状都由它决定。

本部分后面的章节会一次又一次加载这样的*检查点*（checkpoint）——人们这样称呼一套已发布的权重——而最先提出的问题总是：它能否装进 GPU，以及它跑得多快。在下载任何一个张量之前，配置已经能在很大程度上回答这两点。它精确给出权重和缓存的字节数，让我们估计其余内存，并给出每个词元（token）时间的下界。

我们阅读两个当前模型的仓库：阿里巴巴的 Qwen3.5-2B 和 Google 的 Gemma 4 E2B。二者都小到能在一块消费级 GPU 上运行，而且都不是普通的 Transformer，这正是两个都要读的原因。我们一直读到它们配置的每一个字段，都指向本书前面搭过的某个东西，以及一个字节数。然后我们把模型放到一块 GPU 上——一块有 24 GB 显存的 RTX 4090——并测量这些数字对内存和速度的预测有多准。本节很长。前半读，后半测。

有一行必须放在导入之前，那是 PyTorch 内存分配器的一个选项。

```{.python .input #hf-models-setup}
%%tab pytorch
import os
# The allocator reads this setting when CUDA starts, so it comes first:
# expandable segments grow in place instead of being fixed in size, so a
# large tensor need not find one free block that fits it
os.environ['PYTORCH_ALLOC_CONF'] = 'expandable_segments:True'
```

```{.python .input #hf-models-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #hf-models-imports-extra}
%%tab pytorch
import accelerate
import collections
import functools
import gc
import huggingface_hub
import itertools
import json
import pandas as pd
import re
import transformers
from huggingface_hub import HfApi, file_exists
from safetensors import safe_open
from transformers import (AutoConfig, AutoModelForCausalLM, AutoTokenizer,
                          GenerationConfig)
```

## 第一次加载（A First Load）

下一个单元格点名两个模型、第三个我们要拿来比较分词器的模型，以及我们要问的问题。没有 GPU 时，它用 fp32 下的最小兄弟模型替换 Qwen3.5-2B，并跳过后半的测量。一行设置 `d2l.bind_hf_kernels()` 选择运行模型的 GPU 代码，这是后半的事。单元格打印库的版本，它们属于任何结果的记录：建模代码住在库里，因此另一个版本可能沿不同路径运行同样的张量。

```{.python .input #hf-models-settings}
%%tab pytorch
QWEN, GEMMA = 'Qwen/Qwen3.5-2B', 'google/gemma-4-E2B-it'
QWEN3 = 'Qwen/Qwen3-0.6B'  # its tokenizer only
NAMES = {QWEN3: 'Qwen3-0.6B', QWEN: 'Qwen3.5-2B', GEMMA: 'Gemma 4 E2B'}
GPU = torch.cuda.is_available()
# On a GPU the studied model runs in bf16; without one, its smallest sibling
# runs in fp32 and the measurements of the last part are skipped
RUN_MODEL, RUN_REV, RUN_DTYPE = (
    (QWEN, '15852e8c16360a2fea060d615a32b45270f8a8fc', torch.bfloat16) if GPU
    else ('Qwen/Qwen3.5-0.8B', '2fc06364715b967f1860aea9cf38778875588b17',
          torch.float32))
QUESTION = ('Why does a language model keep a key-value cache when it '
            'generates text?')
d2l.bind_hf_kernels()  # fused kernels for CUDA bf16, reference code otherwise
transformers.logging.set_verbosity_error()  # no notices or progress bars
transformers.logging.disable_progress_bar()
huggingface_hub.utils.disable_progress_bars()
huggingface_hub.utils.logging.set_verbosity_error()
for module in (torch, transformers, huggingface_hub, accelerate):
    print(f'{module.__name__} {module.__version__}')
```

先看我们已经有的模型。GPT-2 以网页可能使用的形式拿到这个问题，并贪心（greedy）地写出 32 个词元。

```{.python .input #hf-models-gpt2-question}
%%tab pytorch
gpt2, enc = d2l.load_gpt2().to(d2l.try_gpu()), d2l.gpt2_tokenizer()
out = gpt2.generate(enc.encode(f'Q: {QUESTION}\nA:'), 32, top_k=1)
d2l.print_wrapped(enc.decode(out))
del gpt2
```

GPT-2 写出关于它所知道的最近话题——数据库——的流畅文本，并开始重复自己。现在看一个当前模型。三个函数做了工作，单元格其余部分是格式化。`from_pretrained` 加载分词器和模型，各自按仓库名和一个 `revision`，后者固定文件的版本。它的参数 `dtype` 要求 bf16，即 :numref:`sec_memory_precision` 的 16 位格式，字节数是 fp32 的一半；`device_map` 说明权重放到哪里。`apply_chat_template` 把问题包进模型被训练来回答的格式，并且在 `add_generation_prompt` 下，提示结束于模型回复开始之处。然后 `generate` 贪心地写出 64 个词元。

```{.python .input #hf-models-three-lines}
%%tab pytorch
tokenizer = AutoTokenizer.from_pretrained(RUN_MODEL, revision=RUN_REV)
model = AutoModelForCausalLM.from_pretrained(
    RUN_MODEL, revision=RUN_REV, dtype=RUN_DTYPE, device_map=d2l.try_gpu())
prompt = tokenizer.apply_chat_template(
    [{'role': 'user', 'content': QUESTION}], add_generation_prompt=True,
    enable_thinking=False, return_dict=True,
    return_tensors='pt').to(model.device)
reply = model.generate(**prompt, max_new_tokens=64, do_sample=False)
n_prompt = prompt['input_ids'].shape[1]
d2l.print_wrapped(tokenizer.decode(reply[0, n_prompt:],
                                   skip_special_tokens=True))
print(f'{type(model).__name__}: {model.num_parameters():,} parameters')
```

这条回复具有答案的形式。它针对问题，并在 64 个词元用完之前开始列出理由。内容是否正确是另一回事（键值缓存（key–value cache）并不是“常被称为上下文窗口”），判断内容要用后面各节的工具。这里我们关心的是加载了什么，最后一行给了我们一个起点数字：名叫 Qwen3.5-2B 的模型有 18.8 亿个参数（parameter）。

## Hub 上的检查点（Checkpoints on the Hub）
:label:`subsec_lm_hf_hub`

要说出我们加载了什么，必须打开模型编号 `Qwen/Qwen3.5-2B` 背后的仓库。它的文件可以在同一名称下改变，因此我们先固定它的内容。然后我们看它包含什么，以及一次加载从中取走什么。

### 修订与许可证（Revisions and Licenses）

一个模型编号命名一个仓库，而仓库的文件会变：作者改正聊天模板（chat template）、替换分词器文件，或在旧名称下上传新权重。其中最难察觉的是被改正的模板。张量保持不变，模型读到不同的提示，上个月的分数就无法复现。一个*修订*（revision）用 40 位哈希命名一次提交，而一次提交永不改变（:numref:`sec_software_ecosystem`）。上面的加载把同一个修订传给模型和分词器，后者的文件包括聊天模板。`HF_REVISIONS` 把本章每个模型钉到它撰写时所对照的提交，时间为 2026 年 11 月。后面各节会加上自己的条目。

```{.python .input #hf-models-revisions}
%%tab pytorch
#@save
HF_REVISIONS = {
    'Qwen/Qwen3-0.6B': 'c1899de289a04d12100db370d81485cdf75e47ca',
    'Qwen/Qwen3-0.6B-Base': 'da87bfb608c14b7cf20ba1ce41287e8de496c0cd',
    'Qwen/Qwen3-1.7B': '70d244cc86ccca08cf5af4e1e306ecf908b1ad5e',
    'Qwen/Qwen3-1.7B-Base': 'ea980cb0a6c2ae4b936e82123acc929f1cec04c1',
    'Qwen/Qwen3-4B': '1cfa9a7208912126459214e8b04321603b3df60c',
    'Qwen/Qwen3-8B': 'b968826d9c46dd6066d109eabc6255188de91218',
    'Qwen/Qwen3.5-0.8B': '2fc06364715b967f1860aea9cf38778875588b17',
    'Qwen/Qwen3.5-0.8B-Base': 'dc7cdfe2ee4154fa7e30f5b51ca41bfa40174e68',
    'Qwen/Qwen3.5-2B': '15852e8c16360a2fea060d615a32b45270f8a8fc',
    'Qwen/Qwen3.5-4B': '851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a',
    'google/gemma-4-E2B-it': '4adf15748de9e1a0097b6274cee9c15836c41c37'}
```

对每一个钉扎，Hub 报告该提交处的许可证以及权重文件的大小。

```{.python .input #hf-models-pins}
%%tab pytorch
for m, rev in HF_REVISIONS.items():  # licence and weights at each pin
    card = HfApi().model_info(m, revision=rev, files_metadata=True)
    size = sum(f.size for f in card.siblings
               if f.rfilename.endswith('.safetensors'))
    print(f'{m:24} {rev[:12]}  {card.card_data.license:12} '
          f'{size / 1e9:5.2f} GB')
```

十一个仓库在其钉扎处都带有 Apache 2.0 许可证，允许使用和再分发，包括商业使用。仓库可以从一个修订到下一个修订改变许可证，因此许可证应与提交一起记入记录。十一个都不是*门控*（gated）的：门控仓库只向已接受其条款的账户提供文件。

名称以 `-Base` 结尾的是*基座*（base）模型，只被训练来续写文本。其余的由作者做了*后训练*（post-trained），以遵循指令并维持对话。

最后一列藏着一个谜。我们对 Qwen3.5-2B 的加载报告了 18.8 亿个参数，按每个两字节是 3.76 GB，而权重文件占 4.55 GB。Gemma 4 E2B 的名字里带着同样的 “2B”，它的文件却占 10.25 GB。我们会把二者一直核算到最后一个张量。

本书自己的数据文件也以同样方式钉扎：它们以带版本的名称发布在 `LM_DATA_URL`，`DATA_HUB` 记录每一个的 SHA-1 哈希。第一条保存本节最后一张图的数据，以便没有 GPU 的读者仍能画出它。

```{.python .input #hf-models-lm-data-url}
%%tab pytorch
#@save
LM_DATA_URL = 'https://d2l-data.smola.org/lm/'
```

```{.python .input #hf-models-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-hf-memory-speed-v2'] = (  # fused kernels (fla, flex_sdpa)
    d2l.LM_DATA_URL + 'lm-hf-memory-speed-v2.json',
    'e1a6407448d04a3aef8cc6fff5ed39cfea549f0b')
```

### 仓库解剖（Repository Anatomy）

让我们看进 Qwen3.5-2B 被钉扎的那次提交。

```{.python .input #hf-models-repo-files}
%%tab pytorch
info = HfApi().model_info(QWEN, revision=d2l.HF_REVISIONS[QWEN],
                          files_metadata=True)
for file in info.siblings:
    print(f'{file.size / 1e6:10,.2f} MB  {file.rfilename}')
print(f'safetensors: {info.safetensors.total:,} elements')
```

十三个文件里有一个占仓库的 99% 以上。`config.json` 保存形状。`README.md` 是*模型卡*（model card），即作者对模型、其预期用途及其基准（benchmark）结果的描述。`tokenizer.json` 和 `tokenizer_config.json` 定义分词器（`vocab.json` 和 `merges.txt` 以 GPT-2 的较旧格式重复它），`chat_template.jinja` 包装了我们的问题，两个预处理器文件描述图像和视频输入：这个模型也读图片。权重在单个*分片*（shard）里，一个 safetensors 文件，旁边有把张量名映射到分片的索引。更大的模型有多个分片。有一个文件缺席：许多仓库带有含默认采样设置的 `generation_config.json`，而这一个没有。:numref:`fig_lm_hub_repo` 显示库的哪一部分读取哪个文件。

![Qwen3.5-2B 的仓库在一次提交处装着什么，以及哪个加载器读取每个文件。虚线文件是可选的，这里缺席。建模代码属于库，而不属于仓库。读取一个分片的头部需要两次小的范围请求，不需要张量数据。](../img/mdl-lm-pretrained-hub-repo.svg)
:label:`fig_lm_hub_repo`

输出的最后一行数出 2,274,069,824 个元素。每个两字节，它们占 4,548 MB，即分片的大小，因此文件装着 16 位数，几乎没有别的。它们组成哪些张量？答案不需要那个文件，这对我们尚未下载的模型是受欢迎的。一个 safetensors 文件以一个 8 字节整数开始，即一份 JSON 头部的长度，头部列出每个张量的名称、数据类型（dtype）、形状和字节范围（:numref:`sec_read_write`）。一次 HTTP *范围请求*（range request）向服务器要文件的一段字节，因此每个分片两次这样的请求就返回每一个形状，而不返回张量数据。`safetensors_header` 对一个钉扎仓库做这件事。格式全在它的最后一个循环里：八个字节给出头部长度，随后是那么多字节的 JSON。循环之前的那些行处理对分片仓库和门控仓库的访问，而 `huggingface_hub.get_safetensors_metadata` 在生产代码里做同样的工作。

```{.python .input #hf-models-safetensors-header}
%%tab pytorch
#@save
def safetensors_header(model_id, revision=None, timeout=30):
    """Shape and dtype of every tensor of a Hub checkpoint, read by HTTP
    range requests without fetching tensor data (in production:
    `huggingface_hub.get_safetensors_metadata`)."""
    import urllib.error
    import urllib.request
    import huggingface_hub
    revision = revision or d2l.HF_REVISIONS.get(model_id)
    if revision is None:
        revision = huggingface_hub.HfApi().model_info(model_id).sha
        print(f'unpinned: {model_id}@{revision}')
    token = huggingface_hub.get_token()  # for gated repositories

    class HubRedirect(urllib.request.HTTPRedirectHandler):
        """Keep the token on redirects within the Hub, not to the CDN."""
        def redirect_request(self, request, *args):
            new = super().redirect_request(request, *args)
            auth = request.unredirected_hdrs.get('Authorization')
            if new and auth and new.host == request.host:
                new.add_unredirected_header('Authorization', auth)
            return new

    opener = urllib.request.build_opener(HubRedirect)

    def fetch(filename, start=None, stop=None):  # bytes start, ..., stop - 1
        request = urllib.request.Request(huggingface_hub.hf_hub_url(
            model_id, filename, revision=revision))
        if start is not None:
            request.add_header('Range', f'bytes={start}-{stop - 1}')
        if token:  # unredirected: dropped when a redirect leaves the Hub
            request.add_unredirected_header('Authorization', f'Bearer {token}')
        with opener.open(request, timeout=timeout) as response:
            if start is None or response.status == 206:
                return response.read()
            return response.read(stop)[start:]  # the server ignored the range

    try:  # a sharded checkpoint lists its shards in an index
        index = json.loads(fetch('model.safetensors.index.json'))
        shards = sorted(set(index['weight_map'].values()))
    except urllib.error.HTTPError as e:
        if e.code != 404:
            raise
        shards = ['model.safetensors']
    tensors = {}
    for shard in shards:
        n = int.from_bytes(fetch(shard, 0, 8), 'little')  # header length
        header = json.loads(fetch(shard, 8, 8 + n))
        header.pop('__metadata__', None)
        tensors.update({name: (tuple(t['shape']), t['dtype'])
                        for name, t in header.items()})
    return tensors
```

我们读取 Qwen3.5-2B 的头部，按名称的第一部分给张量分组，并数出每组的元素。

```{.python .input #hf-models-header-read}
%%tab pytorch
def top_prefix(name):  # model.language_model, model.visual or mtp
    return '.'.join(name.split('.')[:2 if name.startswith('model.') else 1])

header = safetensors_header(QWEN)
elements = collections.Counter()
for name, (shape, dtype) in header.items():
    elements[top_prefix(name)] += math.prod(shape)
dtypes = collections.Counter(dtype for _, dtype in header.values())
print(f'{len(header)} tensors {dict(dtypes)}, '
      f'{sum(elements.values()):,} elements')
for prefix, n in elements.items():
    print(f'{n:15,}  {prefix}')
assert sum(elements.values()) == info.safetensors.total
```

文件装着三样东西。语言模型（language model）有第一次加载报告为参数的那 1,881,825,088 个元素。一个*视觉塔*（vision tower）——人们这样称呼接到语言模型上的图像编码器（encoder）——有 3.31 亿个参数。一个 6100 万的头（`mtp`）服务于多词元预测（multi-token prediction），即对下一个词元之外的词元的预测 :cite:`Gloeckle.Idrissi.Roziere.ea.2024`。服务引擎——同时为许多用户运行模型的程序——可以用它在一步里起草若干词元，而 `generate` 忽略它。除 36 个小张量外，全部以 bf16 存储。因此名称里的 “2B” 既不数文件所装的 22.7 亿个元素，也不数文本模型所加载的。模型卡会四舍五入。头部不会。

### 钉扎加载与文本模型（Pinned Loading and the Text Model）

我们只要语言模型，而加载检查点的一部分可能静默失败。找不到某个模块（module）的张量的加载器会发出警告，并把该模块留在随机初始化上，参数计数看起来仍然正确。一个*多模态*（multimodal）文件——还装着图像或声音模型的文件——会招来这种事故。让我们看看怎么发生。

Transformers 中名称以 `Auto` 开头的类，根据配置的字段 `model_type` 挑选要构建的类。被要求因果（causal）语言模型时，它们为 Qwen3.5 构建文本模型，这就是第一次加载打印出 `Qwen3_5ForCausalLM` 的原因。对 Gemma 4，它们构建整个多模态模型，塔也包括在内。要只得到它的文本模型，我们必须把语言模型自己的配置交给它们（`get_text_config`）。现在名称不再匹配。在文件里，语言模型的张量带着前缀 `model.language_model`，而文本模型并不期望它。对 Qwen3.5，库自己翻译这些名称。对 Gemma 4 它不翻译，文本模型会找不到它的任何一个张量。

函数 `load_hf` 为本部分其余部分包装加载调用，它的第一项工作就是排除这种事故。它传入语言模型的配置，使塔留在磁盘上，并在文件需要时传入名称翻译（`key_mapping`）。然后，若模型的任何一个张量仍然缺失，它就报错。若这个函数有一行值得记住，就是那一行。

其他防护很快说完。`load_hf` 把 `HF_REVISIONS` 中的修订传给配置、模型和分词器。它拒绝自带 Python 的仓库（`trust_remote_code=False`）以及 pickle 格式的权重，后者在加载时可能执行代码（`use_safetensors=True`，:numref:`sec_software_ecosystem`）。在只有一块 GPU 的机器上，它把每个模块都放在那里，因为一个摊在 GPU 和 CPU 上的模型会无错误地运行，而且非常慢。它还补全 `generate` 停止时所依据的词元列表，原因由 :numref:`subsec_lm_hf_generate` 给出。

函数以一份三项的*加载报告*（load report）结束：所构建的类及其停止词元、文件中被模型忽略的张量，以及模型所运行的 GPU 程序，称为*计算核*（kernel）。我们在这里定义这个函数，紧挨它所防止的事故，并在加载需要它的模型 Gemma 4 E2B 时读它的第一份报告。

```{.python .input #hf-models-load-hf}
%%tab pytorch
#@save
def load_hf(model_id, revision=None, dtype=torch.bfloat16, device_map='auto',
            *, attn_implementation=None):
    """A pinned causal language model from the Hugging Face Hub, text part
    only, in eval mode, and its tokenizer; prints a load report and the
    kernels it runs. The tokenizer's end token joins the stop tokens of
    `generate`; the attention defaults to `d2l.hf_attention`'s choice."""
    import collections
    import warnings
    import transformers
    if revision is None:
        revision = d2l.HF_REVISIONS.get(model_id)
    if revision is None:
        import huggingface_hub
        revision = huggingface_hub.HfApi().model_info(model_id).sha
        print(f'unpinned: {model_id}@{revision}')
    if device_map == 'auto':  # one GPU: everything on it; none: the CPU
        n_gpus = torch.cuda.device_count()
        device_map = ('cpu' if n_gpus == 0 else {'': 0} if n_gpus == 1
                      else 'auto')
    pin = dict(revision=revision, trust_remote_code=False)
    config = transformers.AutoConfig.from_pretrained(model_id, **pin)
    text = config.get_text_config()  # the language model's configuration
    renames = {}
    if text is not config and text.model_type in d2l._TEXT_KEY_MAPPING:
        renames['key_mapping'] = d2l._TEXT_KEY_MAPPING[text.model_type]
    d2l.bind_hf_kernels()  # routes fused kernels, registers flex_sdpa
    if attn_implementation is None:  # the device of the first module
        device = (next(iter(device_map.values()))
                  if isinstance(device_map, dict) else device_map)
        attn_implementation = d2l.hf_attention(
            text, 0 if device == 'auto' else device)
    model, info = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, config=text, dtype=dtype, device_map=device_map,
        attn_implementation=attn_implementation, use_safetensors=True,
        output_loading_info=True, **pin, **renames)
    if info['missing_keys']:  # these modules would stay randomly initialized
        del model  # a kept traceback would otherwise hold its memory
        raise RuntimeError(f'no weights for {sorted(info["missing_keys"])}')
    model.revision = revision
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, **pin)
    # Without generation_config.json, `generate` stops only at the
    # configuration's end token, which need not be the one ending a chat turn
    stop = model.generation_config.eos_token_id
    stop = ([] if stop is None else [stop] if isinstance(stop, int)
            else list(stop))
    if tokenizer.eos_token_id not in [*stop, None]:
        stop.append(tokenizer.eos_token_id)
        model.generation_config.eos_token_id = stop
    unexpected = collections.Counter(  # keys in the file the model ignores
        '.'.join(key.split('.')[:2]) for key in info['unexpected_keys'])
    print(f'{model_id}@{revision[:12]}: {type(model).__name__}, '
          f'stop tokens {stop}')
    print('0 missing keys; unexpected keys:',
          '(not loaded)' if unexpected else 'none')
    if unexpected:  # by count, then name
        d2l.print_wrapped('    ' + ', '.join(f'{k} {n:,}' for k, n in sorted(
            unexpected.items(), key=lambda kv: (-kv[1], kv[0]))), width=96)
    print('kernels:', ', '.join(f'{k} {v}'
                                for k, v in d2l.hf_kernels(model).items()))
    devices = set(getattr(model, 'hf_device_map', {}).values())
    if len(devices) > 1:
        warnings.warn(f'{model_id} is spread over {sorted(map(str, devices))}')
    return model.eval(), tokenizer
```

Qwen3.5-2B 已经在内存里，由我们第一次加载的普通调用装入，我们不再第二次加载它。我们改用两个问题，对照钉扎来检查那次加载。GPU 上的模型是否装着钉扎文件的张量？模型的每一个张量是否都在那个文件里有对应物？第一个是抽查。它比较我们写下哈希的两处，以及 GPU 上的一个张量与文件中的副本。第二个就是刚才描述的事故。

```{.python .input #hf-models-pinned-check}
%%tab pytorch
assert RUN_REV == HF_REVISIONS[RUN_MODEL]
# A pinned load reads its files from a cache folder named after the commit;
# the loaded model holds the tensors of that folder's weights file
key = 'model.language_model.norm.weight'
index = huggingface_hub.hf_hub_download(
    RUN_MODEL, 'model.safetensors.index.json', revision=RUN_REV)
with open(index) as f:
    path = huggingface_hub.hf_hub_download(
        RUN_MODEL, json.load(f)['weight_map'][key], revision=RUN_REV)
with safe_open(path, 'pt') as f:
    pinned = f.get_tensor(key)
assert torch.equal(pinned.to(model.dtype), model.model.norm.weight.cpu())
run_header = safetensors_header(RUN_MODEL)
in_file = sum(math.prod(shape) for shape, _ in run_header.values())
loaded = model.num_parameters()
# Every tensor of the model has its counterpart in the file, where the text
# model's names start with model.language_model; the output layer shares
# the embedding's tensor
tied = {'lm_head.weight'} if model.config.tie_word_embeddings else set()
names = {re.sub(r'^model\.', 'model.language_model.', name)
         for name in model.state_dict().keys() - tied}
assert names <= run_header.keys()
print(os.path.relpath(os.path.dirname(path),
                      huggingface_hub.constants.HF_HUB_CACHE))
print(f'{key} from that file = the loaded tensor, on '
      f'{sorted({str(p.device) for p in model.parameters()})}')
print(f'{loaded:,} parameters loaded, {in_file:,} elements in the file, '
      f'{in_file - loaded:,} left on disk')
```

两个都是肯定的。从钉扎提交的缓存文件夹读出的张量等于 GPU 上的那个，模型的每一个张量都在文件里以前缀 `model.language_model` 有对应物，输出层除外，它与嵌入（embedding）矩阵共享。留在磁盘上的是视觉塔和多词元预测的头，共 3.92 亿个元素。每个两字节，它们就是把文件与模型隔开的那 0.8 GB。

## 分词器与生成（Tokenizers and Generation）
:label:`subsec_lm_hf_generate`

在我们键入的文本与我们加载的张量之间，还站着仓库的另外两个文件：分词器和聊天模板。在 logit 与模型写出的文本之间，站着 `generate` 的参数。

### 分词器与聊天模板（Tokenizers and Chat Templates）

同一段文本在每个词表（vocabulary）里花费不同数量的词元。我们比较四个分词器：GPT-2 的、我们两个模型的，以及 Qwen3-0.6B 的——来自 Qwen3.5 之前的家族，后面各节会用到。四个都把文本切成子词（subword）词元，就像 :numref:`sec_text-sequence` 的字节对编码（byte-pair encoding）。对每一个，我们数词表大小，以及它在《时间机器》（*The Time Machine*）开头、本书库的前 20,000 个字符，以及一段关于键值缓存的中文段落上，每个字符花费的词元。

```{.python .input #hf-models-tokenizers}
%%tab pytorch
CHINESE = ('语言模型每次只生成一个词元。为了预测下一个词元，它要用到前面所有词元的'
           '信息。键值缓存把每一层已经算好的键和值保存下来，生成新词元时只需计算这'
           '一个位置，而不必从头处理整段文本。上下文越长，缓存占用的显存就越多，所以'
           '长文本推理常常受限于内存，而不是算力。')
fname = d2l.download(d2l.DATA_URL + 'timemachine.txt', '../data',
                     '090b5e7e70c295757f55df93cb0a180b9691891a')
with open(fname, encoding='utf-8') as f:
    book = f.read()
with open(d2l.__file__, encoding='utf-8') as f:
    library = f.read()
texts = {'The Time Machine': book[:20000], 'd2l/torch.py': library[:20000],
         'Chinese': CHINESE}

def per_char(encode, texts):  # tokens per character of each text
    return {name: len(encode(text)) / len(text)
            for name, text in texts.items()}

table = {'GPT-2': {'vocabulary': enc.n_vocab, 'embedding rows': enc.n_vocab,
                   **per_char(enc.encode_ordinary, texts)}}
tokenizers = {}
for m in (QWEN3, QWEN, GEMMA):
    tokenizers[m] = AutoTokenizer.from_pretrained(m, revision=HF_REVISIONS[m])
    rows = AutoConfig.from_pretrained(
        m, revision=HF_REVISIONS[m]).get_text_config().vocab_size
    encode = functools.partial(tokenizers[m].encode, add_special_tokens=False)
    table[NAMES[m]] = {'vocabulary': len(tokenizers[m]),
                       'embedding rows': rows, **per_char(encode, texts)}
table = pd.DataFrame(table).T.astype({'vocabulary': int,
                                     'embedding rows': int})
print(table.round(2).to_string())
```

在英文散文上四个一致：大约每个字符四分之一个词元。在其他文本上它们分开。GPT-2 在 Python 代码上花费的词元是较新分词器的一倍半到两倍，并且平均每个汉字超过两个词元，而其他的大约需要三分之二个。词表那一列说明了原因。GPT-2 从英文网页文本构建了它的 50,257 个词元。它对缩进的每一个空格都花费一个词元，而一个汉字在 UTF-8 中是三个字节，会碎成几块。较新的词表大三到五倍，带有用于连续空格和许多语言字符的词元。这个比率重要，因为它把本节每一个按词元计的量——缓存字节或解码（decode）毫秒——换算成按文本字符计的量。

表中有一个细节进入下面的计数。Qwen 模型的嵌入矩阵比它们的分词器多几百行，这些备用行没有任何词元映射到它们。行数 `vocab_size` 才是参数计数所需要的。

当我们向 Qwen3.5-2B 提出问题时，它读到了什么？不只是问题本身：`apply_chat_template` 用 `chat_template.jinja` 里的模板渲染对话。我们打印结果及其最后九个词元的编号。

```{.python .input #hf-models-chat-template}
%%tab pytorch
def chat(tok, content):  # one user turn, rendered for generation
    return tok.apply_chat_template(
        [{'role': 'user', 'content': content}], add_generation_prompt=True,
        enable_thinking=False, return_dict=True, return_tensors='pt')

chat_ids = chat(tokenizers[QWEN], QUESTION)['input_ids'][0]
print(tokenizers[QWEN].decode(chat_ids))
tail = chat_ids[-9:].tolist()
print(tail)
print(tokenizers[QWEN].convert_ids_to_tokens(tail))
```

标记 `<|im_start|>` 和 `<|im_end|>` 打开和关闭一轮，各自作为一个词元（`Ċ` 显示换行）。提示结束在助手那一轮之内，这就是模型回答问题而不是续写它的原因。更确切地说，它结束在一个空的 `<think>` 块之后。Qwen 模型可以在回答之前写出推理，而开关这件事的是模板，不是权重：在 `enable_thinking=False` 时，模板自己关闭这个块。默认值在检查点之间不同，即使在同一家族之内，因此本部分每一个辅助函数都显式传入 `enable_thinking`。模板、角色，以及基座与后训练检查点的差别，是 :numref:`sec_lm_prompting` 的主题。

### 生成参数与默认值（Generation Arguments and Defaults）

`generate` 就是 :numref:`sec_decoding` 的循环：计算下一个词元的 logit，选择一个词元，追加它，并在*停止词元*（stop token）处停下，停止词元是模型自带列表上的任何一个词元。它的参数是我们的 `sample_next` 在其他名称下的设置（:numref:`tab_lm_hf_sampling_map`）。

:Transformers 中 `generate` 的采样参数，以及它们在 :numref:`sec_decoding` 采样器中的对应物。
:label:`tab_lm_hf_sampling_map`

| `generate` | `sample_next` | 效果 |
|---|---|---|
| `do_sample=False` | `temperature=0` | 贪心：取最可能的词元 |
| `temperature` | `temperature` | 在 softmax 之前除 logit |
| `top_k` | `k` | 保留 $k$ 个最可能的词元 |
| `top_p` | `p` | 保留总概率达到 $p$ 的最小最可能词元集合 |
| `min_p` | `min_p` | 保留至少达到最高概率这一比例的词元 |

两个采样器在截断组合之处不同。Transformers 把每一次截断施加到上一次留下的重新归一化分布上，而 `sample_next` 在完整分布上计算每一个截断，因此 Transformers 可能保留更少的词元。

`generate` 是我们认为的那个循环吗？我们把 `generate` 的 32 个贪心词元，与对模型前向传播做四行 argmax 循环相比较，二者都不用缓存。（在循环里，`logits_to_keep=1` 只向前向传播要最后一个位置的 logit。）然后我们在《时间机器》的 1,024 个和 8,192 个词元之后，为 32 个新词元计时，一次用那个循环——它在每一步重新读取整个前缀——一次用带缓存的 `generate`。

```{.python .input #hf-models-greedy-check}
%%tab pytorch
def argmax_loop(model, ids, steps):  # greedy decoding by hand, no cache
    for _ in range(steps):
        logits = model(ids, logits_to_keep=1, use_cache=False).logits
        ids = torch.cat([ids, logits[:, -1].argmax(-1, keepdim=True)], 1)
    return ids

with torch.inference_mode():
    ref = model.generate(**prompt, max_new_tokens=32, do_sample=False,
                         use_cache=False)
    ours = argmax_loop(model, prompt['input_ids'], ref.shape[1] - n_prompt)
    print('identical:', torch.equal(ours, ref))
    assert torch.equal(ours, ref)
    # Without a cache every step reads the whole prefix again, so what the
    # cache saves grows with the prompt
    book_ids = tokenizer(book, return_tensors='pt').input_ids.to(model.device)
    for n in (1024, 8192) if GPU else (64, 128):
        long = book_ids[:, :n]
        for name, f in (
                ('argmax loop without a cache',
                 lambda: argmax_loop(model, long, 32)),
                ('generate with a cache', lambda: model.generate(
                    long, attention_mask=torch.ones_like(long),
                    min_new_tokens=32, max_new_tokens=32, do_sample=False))):
            print(f'{name}: {d2l.Benchmark(f, 0, 1).time:.2f} s for 32 '
                  f'tokens after {n:,} prompt tokens')
```

词元完全相同。带缓存时，`generate` 在任一提示之后写出 32 个词元大约用一秒。没有缓存的循环在 1,024 个词元之后大约慢 1.5 倍，在 8,192 个之后大约慢 8 倍。节省随提示增长，正如它必须如此（:numref:`sec_kv-cache`）。但这些数字里有两个可疑。没有缓存时，每一步处理 1,024 个词元，而带缓存的一步只处理一个，然而它只再慢一半。并且带缓存的时间大约是每个词元 30 ms。模型有 3.8 GB 权重，一块在内存与算术单元之间大约每秒移动 1 TB 的 GPU，大约 4 ms 就能读完它们。其余时间去了哪里？我们将在 :numref:`subsec_lm_hf_decode` 找到它。

当我们不传任何设置时，`generate` 用哪些？若仓库有 `generation_config.json`，它从那里取；否则从库的默认值取。我们打印两个模型会得到什么。

```{.python .input #hf-models-generation-defaults}
%%tab pytorch
for m in (QWEN, GEMMA):
    rev = HF_REVISIONS[m]
    if file_exists(m, 'generation_config.json', revision=rev):
        source = 'generation_config.json'
        gen = GenerationConfig.from_pretrained(m, revision=rev)
    else:  # Transformers derives one from the model configuration
        source = 'config.json, library defaults'
        gen = GenerationConfig.from_model_config(
            AutoConfig.from_pretrained(m, revision=rev).get_text_config())
    mode = 'sampling' if gen.do_sample else 'greedy'  # unset (None): greedy
    print(f'{NAMES[m]} ({source}): {mode}')
    print(f'    do_sample={gen.do_sample}, temperature={gen.temperature}, '
          f'top_k={gen.top_k}, top_p={gen.top_p}, '
          f'stop tokens {gen.eos_token_id}')
```

Qwen3.5-2B 不附带这样的文件，因此它的默认值是贪心的，它唯一的停止词元是 248044，即配置的*文本结束*（end-of-text）词元，用来关闭一份文档。一轮聊天用另一个词元关闭，`<|im_end|>`，在上面的模板里是 248046，因此一次普通的 `generate` 调用不会在助手那一轮结束时停下。我们的第一次加载做了这样一次调用。它没有出事，因为它的 64 个词元在那一轮结束之前就用完了。若让它继续跑，Qwen3.5-2B 碰巧在自己那一轮之后接一个换行和文本结束词元，并晚两个词元停下。不这样做的模型会一直写到词元上限。这就是 `load_hf` 补全的那份列表：它把分词器称为其结束词元的那个词元——这里是 `<|im_end|>`——加进停止词元。

Gemma 4 E2B 附带该文件，并要求在温度（temperature）1、top-$k$ 为 64、top-$p$ 为 0.95 下采样，因此用同一提示的两次调用通常返回两条不同回复。这些默认值组合了两次截断，正是两个采样器不同的情形，一道练习测量它们有多经常不同。一次把默认值留在原处的比较，是在拿贪心模型对照采样模型。在本书中，每一次生成文本的调用都显式传入其采样参数，本节后面有一次调用除外，它展示 Gemma 的默认值在起作用。

## 阅读一份配置（Reading a Configuration）
:label:`subsec_lm_hf_config`

我们现在并排阅读两个模型自己的 `config.json`。不应再有字段是谜：每一个都应指向我们搭过的一层（layer），以及一个参数数目。

### 字段与层模式（Fields and Layer Patterns）

让我们打印两个语言模型的字段、它们层类型的重复模式，以及它们旋转位置编码（rotary position embedding, RoPE）的设置。

```{.python .input #hf-models-config-fields}
%%tab pytorch
configs = {m: AutoConfig.from_pretrained(m, revision=HF_REVISIONS[m])
           for m in (QWEN, GEMMA)}
text_configs = {m: c.get_text_config().to_dict() for m, c in configs.items()}
FIELDS = (
    'hidden_size', 'num_hidden_layers', 'sliding_window',
    'num_attention_heads', 'num_key_value_heads', 'head_dim',
    'attn_output_gate',
    'linear_num_key_heads', 'linear_num_value_heads', 'linear_key_head_dim',
    'linear_value_head_dim', 'linear_conv_kernel_dim', 'mamba_ssm_dtype',
    'num_kv_shared_layers', 'use_double_wide_mlp',
    'hidden_size_per_layer_input', 'intermediate_size', 'hidden_act',
    'hidden_activation', 'vocab_size', 'tie_word_embeddings',
    'final_logit_softcapping', 'mtp_num_hidden_layers',
    'max_position_embeddings')
print(pd.DataFrame({NAMES[m]: {f: t.get(f, '–') for f in FIELDS}
                    for m, t in text_configs.items()}).to_string())

def layer_pattern(types):  # the shortest run-length pattern that repeats
    runs = [(kind, len(list(group)))
            for kind, group in itertools.groupby(types)]
    k = next(k for k in range(1, len(runs) + 1)
             if runs == runs[:k] * (len(runs) // k))
    return runs[:k], len(runs) // k

for m, t in text_configs.items():
    pattern, repeats = layer_pattern(t['layer_types'])
    L = t['num_hidden_layers']
    own = L - (t.get('num_kv_shared_layers') or 0)
    print(f'{NAMES[m]}: {pattern} x {repeats}')
    print(f'    {own} of {L} layers keep a cache or state of their own')
    rope = t['rope_parameters']  # one dict, or one per layer kind
    per_kind = all(isinstance(p, dict) for p in rope.values())
    for kind, p in rope.items() if per_kind else [('all layers', rope)]:
        d2l.print_wrapped(f'    rope ({kind}): ' + ', '.join(
            f'{k} {v}' for k, v in p.items()))
```

表很长，其中有四样值得先读：宽度 `hidden_size`、层数、头字段，以及表下那些行里的层类型模式。:numref:`fig_lm_hf_layer_layout` 画出这两种模式，接下来两段对照它来读。

![Qwen3.5-2B 与 Gemma 4 E2B 的层，以及每条序列（sequence）各自保存的内存。Qwen3.5-2B 在 24 层中的 6 层保存随上下文（context）增长的缓存，在其余层保存固定大小的状态（state）。Gemma 4 E2B 在 35 层中的 15 层保存缓存，滑动层以窗口为上限，它的最后 20 层复用第 13 层和第 14 层的键和值。](../img/mdl-lm-pretrained-layer-layout.svg)
:label:`fig_lm_hf_layer_layout`

Qwen3.5-2B 有 24 层、宽度 2,048，模式是三个 `linear_attention` 层加一个 `full_attention` 层，重复六次。线性注意力（linear attention）是配置对运行 :numref:`sec_deltanet` 的 Gated DeltaNet 的层所用的名称。这样的层是循环的，从这里起我们称它为*循环层*（recurrent layer）。它的每个头保存一个固定大小的矩阵，把键映射到值。对每个词元，头用一个衰减缩小矩阵，擦除存储在该词元的键下的一部分，并在那里写入该词元的值的同一比例。这次更新就是 *delta 规则*（delta rule），那个比例是它的写入强度。矩阵是头的*状态*。还有一部分对内存重要：该层先让查询（query）、键和值通过一个短的因果卷积，因此它也保存最后几个输入。这些都不随文本增长。因此该模型是 :numref:`sec_hybrids` 意义上的*混合*（hybrid），循环层与注意力层的混合，只有它的六个全注意力层保存会增长的缓存。头部以 fp32 列出的那 36 个张量属于 18 个循环层，每层两个小的。

Gemma 4 E2B 有 35 层、宽度 1,536，四个 `sliding_attention` 层后接一个 `full_attention` 层，重复七次。滑动层只注意最后 512 个位置（:numref:`sec_windowed-linear-attention`）。最后 20 层做了我们尚未遇见的事。它们不计算键和值，而去注意更早一层的键和值。于是留下 15 层带有自己的缓存，3 个全注意力和 12 个滑动，这两个数字进入下面 Gemma 内存的每一次计数。

每一个打印出的字段都有其含义，以及下面公式所用的符号，见 :numref:`tab_lm_hf_config`。这是一张用来查阅的表，我们尚未讨论的行可以等到某个公式需要它们。

:上面打印的配置字段、它们在本节中的符号，以及本书在何处构建它们所描述的东西。
:label:`tab_lm_hf_config`

| 字段 | 符号 | 含义 |
|---|---|---|
| `hidden_size` | $d$ | 残差流（residual stream）的宽度（:numref:`sec_transformer-block`） |
| `num_hidden_layers` | $L$ | 层数；`layer_types` 给出每一层的种类 |
| `num_attention_heads`, `num_key_value_heads`, `head_dim` | $H$, $H_\textrm{kv}$, $d_h$ | 分组查询注意力（grouped-query attention, GQA）的查询头、键值头和头宽度（:numref:`sec_kv-cache-reduction`） |
| `attn_output_gate` | | 每个头输出上的 sigmoid 门，即 :numref:`subsec_kv-cache-sinks` 对注意力汇聚（attention sink）的补救 |
| `sliding_window` | $w$ | 滑动层所注意的位置 |
| `linear_num_key_heads`, `linear_key_head_dim` | $H_k$, $d_k$ | 循环层的键头及其宽度 |
| `linear_num_value_heads`, `linear_value_head_dim` | $H_v$, $d_v$ | 值头及其宽度；每个头保存一个 $d_k \times d_v$ 的状态 |
| `linear_conv_kernel_dim` | $k_c$ | 循环层在查询、键和值上的因果卷积宽度 |
| `mamba_ssm_dtype` | | 循环状态的数据类型 |
| `num_kv_shared_layers` | | 最后若干层，复用更早的键和值 |
| `use_double_wide_mlp` | | 那些层上两倍的 MLP 宽度 |
| `hidden_size_per_layer_input` | | 第二个嵌入的宽度，每个词元每层一个向量（vector） |
| `intermediate_size` | $f$ | 门控 MLP 的宽度（:numref:`sec_transformer-block`）；`hidden_act` 命名其激活（activation） |
| `vocab_size`, `tie_word_embeddings` | $V$ | 嵌入矩阵的行数，输出层与之共享 |
| `final_logit_softcapping` | | logit $z$ 被压到 $30 \tanh(z / 30)$ |
| `mtp_num_hidden_layers` | | 多词元预测头的块数 |
| `max_position_embeddings` | | 模型被构建时所针对的最长上下文 |

两个模型都使用分组查询注意力，8 个查询头和 2 个或 1 个键值头。关于旋转位置编码的那些行（:numref:`sec_positional-information`）可以很快读过。Qwen3.5 旋转每个头四分之一的维度，它的 `mrope` 条目涉及图像内部的位置。Gemma 4 按层的种类选择基和比例。旋转没有权重，因此这些都不进入下面的计数。

`HF_REVISIONS` 中钉扎的其他 Qwen3.5 模型带着同样的字段，以及同样的三个循环层对一个全注意力层的模式，只是宽度、深度和头数不同，因此我们在这里读到的，也是为这个家族读到的。

### Qwen3.5-2B 的参数（Parameters of Qwen3.5-2B）

我们能否从这些字段预测 Qwen3.5-2B 的 1,881,825,088 个参数？取 $V$ 行宽度为 $d$ 的嵌入，输出层绑定，$L_f$ 个全注意力层和 $L_l$ 个循环层。每一层有一部分在位置之间移动信息，一种是注意力，另一种是 Gated DeltaNet，分别有 $A_f$ 或 $A_l$ 个参数。它还有一个由三个矩阵组成、宽度在 $d$ 与 $f$ 之间的门控 MLP，以及两个各有 $d$ 个权重的归一化（normalization）。再加上最终归一化，模型有

$$
P = Vd + L_f\,(A_f + 3df + 2d) + L_l\,(A_l + 3df + 2d) + d
$$
:eqlabel:`eq_lm_hf_params`

个参数。:numref:`tab_lm_hf_mixer` 逐部分数出 $A_f$ 和 $A_l$，使每一行都能用手核对。其中有两个宽度是新的。循环层把输入投影到 $H_k$ 个宽度为 $d_k$ 的头的查询和键，以及 $H_v$ 个宽度为 $d_v$ 的头的值，合起来宽度为 $C = 2 H_k d_k + H_v d_v = 6{,}144$。它还把输入投影到与值一样宽的输出门，$U = H_v d_v = 2{,}048$。

:全注意力层的注意力部分与循环层的 Gated DeltaNet 部分的参数，用 :numref:`tab_lm_hf_config` 的符号，以及 Qwen3.5-2B 的数字。
:label:`tab_lm_hf_mixer`

| 部分 | 参数 | Qwen3.5-2B |
|---|---|---|
| 查询投影，带输出门 | $2\,d H d_h$ | 8,388,608 |
| 键和值投影 | $2\,d H_\textrm{kv} d_h$ | 2,097,152 |
| 输出投影 | $H d_h d$ | 4,194,304 |
| 查询与键的归一化 | $2 d_h$ | 512 |
| **注意力，$A_f$** | | **14,680,576** |
| 到查询、键和值的投影 | $d C$ | 12,582,912 |
| 到输出门的投影 | $d U$ | 4,194,304 |
| 查询、键和值上的短卷积 | $C k_c$ | 24,576 |
| 每个值头的衰减与写入强度 | $2\,d H_v$ | 65,536 |
| 输出投影 | $U d$ | 4,194,304 |
| 每个头两个常数，一个归一化 | $2 H_v + d_v$ | 160 |
| **Gated DeltaNet，$A_l$** | | **21,061,792** |

有一项需要说明。全注意力层的查询投影比通常宽一倍，因为它还产生输出门。即便如此，这个模型的循环层仍比全注意力层有更多参数。不过两部分都不是其所在层最大的。MLP 有 $3 \cdot 2048 \cdot 6144 = 37{,}748{,}736$ 个参数，占全注意力层 52,433,408 的 72%。Transformer 的大部分权重在它的 MLP 里。

`config_params` 就是代码形式的 :eqref:`eq_lm_hf_params`。方程就是对 `_hf_layers` 的循环：内部函数 `attention` 返回 $A_f$，`linear_attention` 分支加上 $A_l$。其余一切把计数扩展到 Gemma 4 的字段、多词元预测的头和视觉塔，第一次阅读可以跳过。函数拒绝它不认识布局的配置，例如混合专家（mixture of experts, MoE），因为一个看起来合理的错误计数比一个错误更糟。

```{.python .input #hf-models-config-params}
%%tab pytorch
#@save
def _hf_text_config(config):
    """A configuration and its text part, as plain dicts."""
    c = config.to_dict() if hasattr(config, 'to_dict') else dict(config)
    return c, c.get('text_config') or c

#@save
def _hf_layers(t):
    """Kind, head dimension, KV heads and KV sharing of every layer."""
    L, H = t['num_hidden_layers'], t['num_attention_heads']
    first_shared = L - (t.get('num_kv_shared_layers') or 0)
    overrides = {int(i): o
                 for i, o in (t.get('per_layer_config') or {}).items()}
    layers = []
    for i, kind in enumerate(t.get('layer_types') or ['full_attention'] * L):
        d_h = t.get('head_dim') or t['hidden_size'] // H
        H_kv = t.get('num_key_value_heads') or H
        if kind == 'full_attention':  # Gemma 4's global layers are wider
            d_h = t.get('global_head_dim') or d_h
            if t.get('attention_k_eq_v'):
                H_kv = t.get('num_global_key_value_heads') or H_kv
        o = overrides.get(i, {})
        layers.append((kind, o.get('head_dim', d_h),
                       o.get('num_key_value_heads', H_kv), i >= first_shared))
    return layers

#@save
def config_params(config, include_vision=False, include_mtp=False,
                  by_group=False):
    """Parameters of a dense or hybrid model (Qwen3, Qwen3.5, Gemma 4),
    counted from its configuration; other layouts raise."""
    c, t = _hf_text_config(config)
    if (t.get('num_experts') or t.get('n_routed_experts')
            or t.get('enable_moe_block')):
        raise NotImplementedError(
            'mixture-of-experts layouts are not counted here')
    known = ('qwen3', 'qwen3_5_text', 'gemma4_text')  # QK norms, no biases
    if (t['model_type'] not in known or t.get('attention_bias')
            or t.get('mlp_bias')):
        raise NotImplementedError(f'{t["model_type"]} layout, not one of '
                                  f'{known} without biases')
    d, f, H, V = (t['hidden_size'], t['intermediate_size'],
                  t['num_attention_heads'], t['vocab_size'])
    gemma = t['model_type'] == 'gemma4_text'
    gate = 2 if (t.get('attn_output_gate')  # gated attention output
                 or t['model_type'] == 'qwen3_5_text') else 1
    g = dict.fromkeys(['embed', 'per_layer_embed', 'attention',
                       'linear_attention', 'mlp', 'per_layer_proj', 'norm',
                       'lm_head', 'vision', 'mtp'], 0)
    g['embed'] = V * d
    g['lm_head'] = 0 if t.get('tie_word_embeddings', True) else V * d

    def attention(kind, d_h, H_kv, shared):  # Q (+ gate), K, V, O, QK norms
        n_kv = (0 if shared else
                1 if t.get('attention_k_eq_v') and kind == 'full_attention'
                else 2)
        norms = d_h * (1 if shared else 2)
        return gate * d * H * d_h + n_kv * d * H_kv * d_h + H * d_h * d + norms

    for kind, d_h, H_kv, shared in _hf_layers(t):
        if kind == 'linear_attention':  # Gated DeltaNet
            H_v, d_v = t['linear_num_value_heads'], t['linear_value_head_dim']
            K = t['linear_num_key_heads'] * t['linear_key_head_dim']
            U, C = H_v * d_v, 2 * K + H_v * d_v  # C: convolution channels
            g['linear_attention'] += (d * C + 2 * d * U + 2 * d * H_v + 2 * H_v
                                      + C * t['linear_conv_kernel_dim'] + d_v)
        else:
            g['attention'] += attention(kind, d_h, H_kv, shared)
        wide = 2 if shared and t.get('use_double_wide_mlp') else 1
        g['mlp'] += 3 * d * f * wide
        g['norm'] += (4 if gemma else 2) * d
    g['norm'] += d  # final norm
    p, L = t.get('hidden_size_per_layer_input') or 0, t['num_hidden_layers']
    if p:  # Gemma 4: per-layer embeddings, their projections and norms
        g['per_layer_embed'] = t['vocab_size_per_layer_input'] * L * p
        g['per_layer_proj'] = d * L * p + L * 2 * d * p
        g['norm'] += p + L * d
    if include_mtp and t.get('mtp_num_hidden_layers'):  # Qwen3.5
        block = attention('full_attention', t.get('head_dim') or d // H,
                          t['num_key_value_heads'], False) + 3 * d * f + 2 * d
        g['mtp'] = t['mtp_num_hidden_layers'] * block + 2 * d * d + 3 * d
    v = c.get('vision_config')
    if include_vision and v:
        if (v['model_type'] not in ('qwen3_5', 'qwen3_5_vision')
                or v.get('deepstack_visual_indexes')):
            raise NotImplementedError(f'vision tower of {v["model_type"]}')
        D, I, m = v['hidden_size'], v['intermediate_size'], (
            v['spatial_merge_size'] ** 2)
        patch = (v['in_channels'] * v['temporal_patch_size']
                 * v['patch_size'] ** 2)
        block = 4 * D * D + 2 * D * I + 9 * D + I  # with biases, LayerNorms
        g['vision'] = ((patch + 1 + v['num_position_embeddings']) * D
                       + v['depth'] * block + 2 * D
                       + (D * m + 1) * (D * m + v['out_hidden_size']))
    return g if by_group else sum(g.values())
```

现在做检验。我们把计数与头部的三组相比较，并打印 :eqref:`eq_lm_hf_params` 的各项。

```{.python .input #hf-models-reconcile}
%%tab pytorch
groups = config_params(configs[QWEN], include_vision=True, include_mtp=True,
                       by_group=True)
derived = {'model.language_model': sum(n for g, n in groups.items()
                                       if g not in ('vision', 'mtp')),
           'model.visual': groups['vision'], 'mtp': groups['mtp']}
buckets = pd.DataFrame({'from config': derived, 'from header': elements})
buckets.loc['total'] = buckets.sum()
print(buckets.map('{:,}'.format).to_string())
assert derived == dict(elements)
print(f'{RUN_MODEL} as loaded: {model.num_parameters():,} parameters, from '
      f'its configuration {config_params(model.config):,}')
assert model.num_parameters() == config_params(model.config)

def one_layer(kind):  # a stack of one such layer minus an empty stack
    t = text_configs[QWEN] | {'num_hidden_layers': 1, 'layer_types': [kind]}
    return config_params(t) - config_params(
        t | {'num_hidden_layers': 0, 'layer_types': []})

print(f'embedding {groups["embed"]:,}; one layer: full attention '
      f'{one_layer("full_attention"):,}, linear attention '
      f'{one_layer("linear_attention"):,}')
```

结果是配置把文件复现到每一组的最后一个元素。打印出的各项让我们用手核对语言模型：$508{,}559{,}360 + 6 \cdot 52{,}433{,}408 + 18 \cdot 58{,}814{,}624 + 2{,}048 = 1{,}881{,}825{,}088$。一次精确匹配所说的比表面更多。任何用手计过参数的人都预期会差一个偏置（bias）向量或两个。但若计数差一个归一化向量，就意味着我们在某处误读了架构。十位数字全部一致的计数，意味着文件里的每一个形状都得到了核算。

### Gemma 4 E2B 的参数（Parameters of Gemma 4 E2B）

同样的推导用不同字段计数 Gemma 4 E2B。我们按种类和头宽度数它的层，打印参数分组，并把它们的和与文件的文本张量相比较。

```{.python .input #hf-models-gemma-config}
%%tab pytorch
gemma_text = text_configs[GEMMA]
overrides = {int(i): o for i, o in gemma_text['per_layer_config'].items()}
head_dims = collections.Counter(  # global layers override the head width
    (kind, overrides.get(i, {}).get('head_dim', gemma_text['head_dim']))
    for i, kind in enumerate(gemma_text['layer_types']))
print('layers by kind and head width:', dict(head_dims))
print(f'per-layer embeddings: {gemma_text["vocab_size_per_layer_input"]:,} x '
      f'{gemma_text["num_hidden_layers"]} x '
      f'{gemma_text["hidden_size_per_layer_input"]}')
gemma_groups = config_params(configs[GEMMA], by_group=True)
for g, n in gemma_groups.items():
    if n:
        print(f'{n:15,}  {g}')
gemma_header, first_shared = safetensors_header(GEMMA), (
    gemma_text['num_hidden_layers'] - gemma_text['num_kv_shared_layers'])

def unused(name):  # K/V of the KV-sharing layers: stored, never built
    m = re.match(r'model\.language_model\.layers\.(\d+)\.self_attn\.'
                 r'(k_proj|v_proj|k_norm)\.', name)
    return m is not None and int(m.group(1)) >= first_shared

def numel(keep):  # elements of the header's tensors whose name passes keep
    return sum(math.prod(shape) for name, (shape, _) in gemma_header.items()
               if keep(name))

text_total = numel(lambda name: name.startswith('model.language_model.'))
residual = text_total - sum(gemma_groups.values())
scalars = numel(lambda name: name.endswith('.layer_scalar'))  # buffers
print(f'text tensors in the file {text_total:,}, from the configuration '
      f'{sum(gemma_groups.values()):,}')
print(f'difference {residual:,} = {numel(unused):,} unused K/V '
      f'+ {scalars} layer scalars')
assert residual == numel(unused) + scalars
print(f'parameters read per token: '
      f'{sum(gemma_groups.values()) - gemma_groups["per_layer_embed"]:,}')
```

这里有三样在我们搭过的模型里没有对应物。第一是分组 `per_layer_embed`，第二张嵌入表，对每个词元、对 35 层中的每一层，保存一个宽度 256 的向量。模型把该词元普通嵌入的一个投影加到这个向量上。每一层用一个门乘这个和，门由第二个投影从残差流算出，第三个投影把乘积加回流。这三个投影的矩阵组成分组 `per_layer_proj`。该表有 $262{,}144 \times 35 \times 256 = 2{,}348{,}810{,}240$ 个参数。令人惊讶的是，那是文本模型的一半。它被查找，而不被相乘：一次前向传播每个词元读它的一行。模型卡给出动机：在手机上，一张只被查找的表增加容量而不增加算术。

第二是键和值的共享。在最后 20 层里，滑动层注意第 13 层的键和值——最后一个自己计算它们的滑动层——全注意力层注意第 14 层的。这 20 层各自有一个两倍宽的 MLP。文件仍然为这些层存储投影，共 18,880,512 个元素，库从不构建它们。连同 35 个标量——每层一个，库不把它们计为参数——它们核算了文件与我们计数之间的全部差额。跨层共享是缩小缓存的一种方式，:numref:`sec_kv-cache-reduction` 没有列出。它减少保存缓存的层数，这里从 35 减到 15。

第三是头宽度：七个全注意力层用宽度 512 的头覆盖 `head_dim`。因此带着单个键值头，Gemma 4 的一个全注意力层每个词元存储 $2 \cdot 512$ 个键和值的数，与 Qwen3.5-2B 带着两个宽度 256 的头的全注意力层一样多。

于是，在 Gemma 的 4,628,569,344 个参数里，一次前向传播相乘 2,279,759,104 个，除每层表之外的全部。这就是模型名称里那个 E 所指的“有效”大小。每个两字节，全部参数合起来占文件 10.25 GB 中的 9.3 GB，最后那 1 GB 会在我们加载模型时出现。模型占用内存像一个 46 亿参数的模型，我们会看到它计算起来像一个 23 亿参数的模型。

## 内存与速度（Memory and Speed）
:label:`subsec_lm_hf_memory`

参数计数给出权重的字节。一个正在运行的模型还需要三样东西的内存：它对每条序列记住的内容、一次前向传播的激活，以及 logit。它们全都由同样的字段得出。我们推导它们，并在 Qwen3.5-2B 上检验推导。然后我们把 GPU 上的模型换成 Gemma 4 E2B，使每个模型在独占 GPU 时被测量。两个模型的速度放在最后。

若读者在第二个晚上从这里开始，需要从前半拿走一把数字。Qwen3.5-2B 有 18.8 亿个参数，在 6 个全注意力层里保存随上下文增长的缓存，在 18 个循环层里保存固定大小的状态。Gemma 4 E2B 有 46.3 亿个参数，其中一次前向传播相乘 22.8 亿。在它的 35 层里，15 层保存缓存：3 个全注意力和 12 个滑动，滑动层注意 512 个位置的窗口。两个模型都以 bf16 运行，每个数两字节。

### 权重、缓存与状态（Weights, Caches and State）

每个注意力层为每个词元缓存一个键向量和一个值向量，共 $H_\textrm{kv} d_h$ 个数（:numref:`sec_kv-cache`）。最小的情形是 Qwen3.5-2B 的一个全注意力层：2 个宽度 256 的键值头，每个数 $b = 2$ 字节，每个词元缓存 $2 \cdot 2 \cdot 256 \cdot 2 = 2{,}048$ 字节。滑动层按同一规则缓存，但只对窗口内的位置。循环层不为每个词元缓存任何东西。它保存 $H_v d_k d_v$ 个数的状态，以及其卷积的最后几个输入。对 $B$ 条长度为 $n$ 个词元的序列，模型于是需要

$$
\begin{aligned}
M(n, B) = bP &+ B \Big[ \sum_{\textrm{full}} 2 H_\textrm{kv} d_h\, b\, n
+ \sum_{\textrm{sliding}} 2 H_\textrm{kv} d_h\, b \min(n, w_c)
+ L_l\,(H_v d_k d_v\, s + C k_c\, b) \Big] \\
&+ \textrm{Act}(n, B) + B\, n_\textrm{out} V b
\end{aligned}
$$
:eqlabel:`eq_lm_hf_memory`

字节。公式很长，它的每一项都简单。第一项是权重，$P$ 个参数，每个 $b$ 字节。括号是一条序列的内存，有三部分。前两部分是保存缓存的全注意力层和滑动层的缓存。第三部分是 $L_l$ 个循环层各自记住的：它的状态，每个数 $s$ 字节，以及其卷积的最后 $k_c$ 个输入，每个宽度为查询、键和值合起来的 $C$。$\textrm{Act}$ 代表一次前向传播的激活，最后一项代表所保留的 $n_\textrm{out}$ 个位置在词表 $V$ 个条目上的 logit。两个常数跟随库，一旦写进公式就可以忘掉。宽度 $w = 512$ 的窗口覆盖当前词元和前面 511 个，因此缓存 $w_c = w - 1$ 个位置。并且尽管宽度 4 的因果卷积只需要三个更早的输入，全部 $k_c = 4$ 个都被保留。

`config_memory` 逐项返回这些项，括号被拆成缓存和状态。它对 `_hf_layers` 的循环就是 :eqref:`eq_lm_hf_memory` 的括号：第一个分支加上循环层的状态，最后几行加上保存缓存的注意力层的缓存。量 `mixer` 属于激活项，它在处理提示时计数残差流和最宽一层的张量。对 Qwen3.5-2B，最宽的一层是循环层，计数大约是每个词元 38,000 个数。在所有项里，这一项最不值得信任。它是由计算核所分配的张量拼起来的估计，必须被检验。

```{.python .input #hf-models-config-memory}
%%tab pytorch
#@save
def config_memory(config, seq_len, batch_size, dtype_bytes=2, *,
                  state_bytes=4, conv_bytes=None, conv_taps=None,
                  window_cached=None, include_vision=False, include_mtp=False,
                  logits_to_keep=1):
    """Bytes to run a model on `batch_size` sequences of `seq_len` tokens.

    The defaults store what Transformers 5.22.2 stores: a sliding layer keeps
    `sliding_window - 1` positions, a linear-attention layer all
    `linear_conv_kernel_dim` convolution inputs; a prefill holds every
    position until it ends: `window_cached=seq_len`. `activations` counts
    what a prefill holds at its peak with the kernels `load_hf` binds: the
    residual stream and the largest layer's tensors, rotary tables (under
    3%) aside. `logits_to_keep` of None or 0 keeps every position's logits."""
    import warnings
    c, t = _hf_text_config(config)
    n, B, b = seq_len, batch_size, dtype_bytes
    if n > t.get('max_position_embeddings', n):
        warnings.warn(f'seq_len {n} exceeds max_position_embeddings '
                      f'{t["max_position_embeddings"]}')
    if window_cached is None and t.get('sliding_window'):
        window_cached = t['sliding_window'] - 1
    conv_bytes = b if conv_bytes is None else conv_bytes
    if conv_taps is None:
        conv_taps = t.get('linear_conv_kernel_dim')
    d, H = t['hidden_size'], t['num_attention_heads']
    gate = 2 if (t.get('attn_output_gate')  # gated attention output
                 or t['model_type'] == 'qwen3_5_text') else 1
    kv = state = mixer = 0  # mixer: entries per token of the widest layer
    for kind, d_h, H_kv, shared in _hf_layers(t):
        if kind == 'linear_attention':  # fixed matrix state + conv inputs
            H_v, d_k = t['linear_num_value_heads'], t['linear_key_head_dim']
            d_v, K = t['linear_value_head_dim'], (
                t['linear_num_key_heads'] * d_k)
            V, C = H_v * d_v, 2 * K + H_v * d_v
            state += H_v * d_k * d_v * state_bytes + C * conv_taps * conv_bytes
            # Chunked kernel (64 tokens): the convolved q, k, v and their
            # copy, normalized q, k, w, u, new values, output, output gate,
            # one d_k x d_v state per chunk and a 64 x 64 block per chunk;
            # with more value heads than key heads, q and k are first
            # repeated to the value heads, two more tensors of H_v d_k
            repeat = 2 * H_v * d_k if H_v > t['linear_num_key_heads'] else 0
            mixer = max(mixer, 2 * C + 3 * K + 4 * V + repeat
                        + H_v * (d_k * d_v // 64 + 64))
            continue
        # Q (and gate), K, V, normalized and rotated Q and K, output (gated)
        mixer = max(mixer, (3 + 4 * (gate - 1)) * H * d_h + 4 * H_kv * d_h)
        if not shared:  # a KV-sharing layer reads an earlier layer's cache
            kept = min(n, window_cached) if kind == 'sliding_attention' else n
            kv += 2 * H_kv * d_h * b * kept
    f = t['intermediate_size'] * (2 if t.get('use_double_wide_mlp')
                                  and t.get('num_kv_shared_layers') else 1)
    # The embeddings, the layer input and its normalized copy live across a
    # layer; the MLP adds the attention's residual and its three f-wide
    # products. Gemma 4 keeps its per-layer inputs for the whole pass.
    per_layer = t['num_hidden_layers'] * (
        t.get('hidden_size_per_layer_input') or 0)
    params = config_params(config, include_vision, include_mtp)
    n_out = min(logits_to_keep, n) if logits_to_keep else n
    memory = {'params': params, 'weights': params * b,
              'kv_cache': B * kv, 'recurrent_state': B * state,
              'activations': B * n * b * (max(3 * d + mixer, 4 * d + 3 * f)
                                          + per_layer),
              'logits': B * n_out * t['vocab_size'] * b}
    memory['total'] = sum(memory.values()) - params
    return memory
```

这样长的公式最好用数字来面对。下一个单元格把它的各项列成表，针对一条序列，直到每个模型的最大上下文。先说单位。分配器交出的内存按 GiB 和 MiB 计，即 $2^{30}$ 和 $2^{20}$ 字节，正如 PyTorch 所报告的。文件大小和每秒移动的字节按 GB 和 MB 计，即 $10^9$ 和 $10^6$ 字节，正如 Hub 和数据手册所报告的。1 GiB 比 1 GB 多 7%，因此 Qwen 权重的 3.8 GB 在表中显示为 3.505 GiB。

表的最后一列是一个想象模型的缓存：形状相同，但每一层在每个位置都保存自己的键和值。对 Qwen3.5-2B，我们可以预测真实模型在何处落到它下面。六个全注意力层每个词元缓存 $6 \cdot 2{,}048 = 12{,}288$ 字节。18 个循环层各自保存 16 个 $128 \times 128$ 的状态，每个数 $s = 4$ 字节，因为字段 `mamba_ssm_dtype` 要求 fp32 的状态，以及四个 6,144 个数的卷积输入，以 bf16。合起来它们在任何上下文下都保存 $18\,(16 \cdot 128 \cdot 128 \cdot 4 + 6{,}144 \cdot 4 \cdot 2) = 19{,}759{,}104$ 字节。而 24 个全注意力层会每个词元缓存 49,152 字节。二者在 $12{,}288\,n + 19{,}759{,}104 = 49{,}152\,n$ 时相等，即 $n = 536$。

```{.python .input #hf-models-memory-table}
%%tab pytorch
GiB = 2**30
TERMS = ('weights', 'kv_cache', 'recurrent_state', 'activations', 'logits',
         'total')

def all_attention(config):
    """The text configuration with every layer keeping its own keys and
    values; with window_cached=n, sliding layers keep every position too."""
    t = config.get_text_config().to_dict()
    t['layer_types'] = ['full_attention' if kind == 'linear_attention'
                        else kind for kind in t['layer_types']]
    t['num_kv_shared_layers'] = 0
    return t

def crossover(config):
    """The smallest context at which the cache and state take fewer bytes
    than the all-attention counterfactual's cache, by bisection."""
    def smaller(n):
        mem = config_memory(config, n, 1)
        return mem['kv_cache'] + mem['recurrent_state'] < config_memory(
            all_attention(config), n, 1, window_cached=n)['kv_cache']

    hi = 1
    while not smaller(hi):
        hi *= 2
    lo = hi // 2  # smaller(lo) fails, smaller(hi) holds
    while hi - lo > 1:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if smaller(mid) else (mid, hi)
    return hi

rows = []
for m, c in configs.items():
    for n in (1024, 4096, 16384, 65536,
              c.get_text_config().max_position_embeddings):
        mem = config_memory(c, n, 1)
        kv_all = config_memory(all_attention(c), n, 1, window_cached=n)
        rows.append({'model': NAMES[m], 'n': n,
                     **{k: mem[k] / GiB for k in TERMS},
                     'all-attn kv': kv_all['kv_cache'] / GiB})
print(pd.DataFrame(rows).rename(columns={'recurrent_state': 'state'})
      .round(3).to_string(index=False))
for m, c in configs.items():
    mem, mem_next = config_memory(c, 4096, 1), config_memory(c, 4097, 1)
    slope = mem_next['kv_cache'] - mem['kv_cache']  # B/token beyond windows
    fixed = mem['kv_cache'] + mem['recurrent_state'] - 4096 * slope
    slope_all = config_memory(all_attention(c), 1, 1,
                              window_cached=1)['kv_cache']
    n_star = crossover(c)
    print(f'{NAMES[m]}: {slope:,} B/token + {fixed:,} B; all attention '
          f'{slope_all:,} B/token')
    print('    smaller ' + ('at every context' if n_star == 1 else
                            f'beyond {n_star - 1:,} tokens')
          + f', {(slope * 16384 + fixed) / (slope_all * 16384):.2f} of it '
          f'at 16,384')
logits = config_memory(configs[QWEN], 16384, 1, logits_to_keep=None)
print(f'logits of all 16,384 positions: {logits["logits"] / 1e9:.1f} GB')
```

先横着读一行，Qwen3.5-2B 在 4,096 个词元处：权重占 3.5 GiB，其余一切占 0.36 GiB。对一个短提示的单个用户，权重几乎就是全部。然后向下读 `kv_cache` 和 `activations` 两列，它们与上下文成比例增长。

表下的那些行说，混合模型每条序列的内存是一个斜率加一个常数（:numref:`fig_hy-cache`）。在 536 个词元以下，Qwen3.5-2B 每条序列占用的内存多于其形状的 Transformer。在 16,384 个词元处它占用后者的 0.27，走向其全注意力层份额所预测的四分之一。Gemma 4 E2B 有同样的形式：来自三个保存缓存的全注意力层的斜率，以及来自十二个滑动层的常数，二者都由一道练习推导。在 16,384 个词元处它占用其全注意力对应物的 0.15。

有两项比缓存更大，第一项可能让学会盯着缓存的读者吃惊。一次处理提示的一遍，对 Qwen3.5-2B 每个词元大约保存 76,000 字节的激活，即估计的 38,000 个数、每个两字节。那是它每个词元缓存的六倍，因此一条长提示可能无法一遍装下，尽管它的缓存可以。在最大上下文 262,144 个词元处，缓存占 3 GiB，激活占 18.5 GiB。第二项是 logit。它们的列显示为零，只因为表像 `generate` 一样只保留一个位置的 logit。一次前向传播除非被告知否则会返回每个位置的 logit，而 16,384 个位置在 248,320 个词表条目上的那些占 8.1 GB，或 7.6 GiB，超过权重的两倍。生成只需要最后一个位置，这正是 `logits_to_keep=1` 所计算的。

### 测得的内存（Measured Memory）
:label:`subsec_lm_hf_measured`

我们现在在 GPU 上检验公式。就本节而言，两个数字描述那块 GPU。一个是它的内存，24 GB。另一个是它的内存带宽（bandwidth）$\beta$，它在内存与算术单元之间移动字节的速率（:numref:`sec_hardware`）。我们现在测量第二个，因为与内存一起计时的*解码步*——每一步从缓存产生一个词元——将对照它来评判。为了测量它，我们把一个大约 1 GB 的数组加倍，这会把数组读一次并写出同样大小的一个，再用移动的字节除以时间。

```{.python .input #hf-models-bandwidth}
%%tab pytorch
BETA_DATASHEET = 1.0e12  # bytes/s, RTX 4090
if GPU:
    x = torch.randn(256 * 1024 * 1024, device=d2l.try_gpu())  # 1 GiB fp32
    beta = 2 * x.nbytes / d2l.Benchmark(lambda: x * 2.0).time
    del x
    print(f'measured {beta / 1e12:.2f} TB/s '
          f'(datasheet {BETA_DATASHEET / 1e12:.1f} TB/s)')
```

这块 GPU 大约移动 0.9 TB/s，略低于其数据手册的 1.0 TB/s（:numref:`tab_gpu_specs`）。

```{.python .input #hf-models-cache-bytes}
%%tab pytorch
#@save
def cache_bytes(cache):
    """Bytes of the floating-point tensors reachable from a cache object,
    by dtype: logical (every distinct view) and resident (every underlying
    storage once). Integer tensors are bookkeeping, not cache."""
    import collections
    logical, resident = collections.Counter(), collections.Counter()
    views, storages, visited, todo = set(), set(), set(), [cache]
    while todo:
        obj = todo.pop()
        if isinstance(obj, torch.Tensor) and obj.is_floating_point():
            if (obj.data_ptr(), obj.shape) not in views:
                views.add((obj.data_ptr(), obj.shape))
                logical[obj.dtype] += obj.nbytes
            storage = obj.untyped_storage()
            if storage.data_ptr() not in storages:
                storages.add(storage.data_ptr())
                resident[obj.dtype] += storage.nbytes()
        elif id(obj) not in visited:
            visited.add(id(obj))
            if isinstance(obj, dict):
                todo.extend(obj.values())
            elif isinstance(obj, (list, tuple)):
                todo.extend(obj)
            elif type(obj).__module__.startswith('transformers.'):
                todo.extend(vars(obj).values())  # cache and layer objects
    return logical, resident
```

现在看内存。我们一遍处理提示并测量三样东西，每一样都能抓住另外两样会漏掉的错误。

第一是缓存本身。`cache_bytes` 走遍能从缓存对象到达的每一个张量，按数据类型把字节加起来，我们把和与 :eqref:`eq_lm_hf_memory` 的括号相比较。只有这个计数看见每个张量的数据类型。第二是分配器从这一遍之前到之后的增长，与括号加上所保留的 logit 相比较。只有分配器看见这一遍留下、却没有从缓存对象得到引用的内存。第三是这一遍期间分配器的峰值，与整个公式相比较。只有峰值检验激活估计。

`cache_bytes` 返回两个计数。它的*逻辑*（logical）字节把每个不同的张量计一次，它的*驻留*（resident）字节把每一块底层内存计一次。当一个小视图让一块大内存活着时，二者不同。下面的表在列 `held` 中报告它们的比率，只占用自己所用之物的缓存，其 `held` 为 1。

```{.python .input #hf-models-run-qwen}
%%tab pytorch
MiB, BUDGET = 2**20, 15 * GiB  # a 15 GiB slot of a 24 GB card

def close(measured, derived, rel=0.05):  # allocator rounding: 2 MiB
    return abs(measured - derived) <= max(rel * derived, 2 * MiB)

if GPU:
    qwen_rows = d2l.hf_measure(model, configs[QWEN], book_ids, beta)
    print(d2l.hf_memory_table(qwen_rows).to_string(index=False))
    for row in qwen_rows:  # right after the prefill; the prefill's peak
        assert close(row['growth'], row['growth_derived'])
        assert close(row['peak'], row['peak_formula'], 0.1)
```

一遍处理提示并保留其缓存，称为*预填充*（prefill）（:numref:`sec_kv-cache`）。辅助函数 `d2l.hf_measure` 预填充《时间机器》的前 256、1,024、4,096 和 16,384 个词元，做这三项测量，为解码步计时，并断言 `cache_bytes` 找到的字节等于公式的。它是本节调用却不展示其代码的大约十个测量辅助函数之一：计时器、剖析器和批量（batch）大小搜索，源码在本书库中。`d2l.hf_memory_table` 用这些列打印各行：

- `walker MiB`、`formula MiB`：`cache_bytes` 找到的缓存，以及 :eqref:`eq_lm_hf_memory` 的括号给出的缓存；
- `growth`、`after step`：分配器在预填充上的增长，以及再一步解码之后的增长，各自除以其推导值；
- `peak`：预填充期间分配器的峰值，除以公式的峰值；
- `held`：驻留字节除以逻辑字节。

前两列之后的每一列都是一个应当读作 1 的比率。在 256 个词元处，我们预期 $12{,}288 \cdot 256 + 19{,}759{,}104$ 字节的缓存和状态，即 21.84 MiB。

```{.python .input #hf-models-qwen-capacity}
%%tab pytorch
def capacity(model, config, ids):
    """The largest batch at 4,096 tokens and the longest context that fit
    BUDGET: measured against the formula."""
    (b, n), (b_formula, n_formula), overhead = d2l.hf_capacity(
        model, config, ids, BUDGET)
    print(f'within 15 GiB, measured: batch {b} at 4,096 tokens, {n:,} '
          f'tokens at batch 1')
    print(f'by the formula: batch {b_formula}, {n_formula:,} tokens; '
          f'allocator overhead {overhead / MiB:.0f} MiB')
    assert abs(b - b_formula) <= max(1, 0.1 * b_formula)
    assert n == n_formula

if GPU:
    out, _, growth, _ = d2l.hf_prefill(model, book_ids, 4096, keep=0)
    del out  # it kept every position's logits
    mem = config_memory(configs[QWEN], 4096, 1, logits_to_keep=0)
    extra = growth - mem['kv_cache'] - mem['recurrent_state']
    print(f'logits of all 4,096 positions: growth beyond the cache '
          f'{extra:,} B, derived {mem["logits"]:,} B')
    assert abs(extra - mem['logits']) <= 0.05 * mem['logits']
    capacity(model, configs[QWEN], book_ids)
```

`cache_bytes` 在每一个上下文都找到公式的字节，精确到字节。输出的前两行确认了字段 `mamba_ssm_dtype` 所宣布的：模型以 bf16 运行，并以 fp32 保存其循环状态，即公式的 $s = 4$。分配器按公式所推导的增长，即缓存加上一个位置的 logit，在预填充之后以及再一步解码之后都是如此，并且缓存不让它不用的任何块活着（`held` 为 1）。峰值是估计的 0.98。这项一致是三者中最不令人印象深刻的。我们从这些计算核所分配的张量拼出了激活项，因此它确认列表是完整的，而不是确认我们本可以预测它。

还有两项检查。一次保留全部 4,096 个位置的 logit 的预填充，应当在缓存之外再增长 $4{,}096 \cdot 248{,}320 \cdot 2 = 2{,}034{,}237{,}440$ 字节。并且公式应当告诉我们，什么能装进 15 GiB 的预算，那是我们 24 GB 中的一个槽，大约是一块 16 GB GPU 所提供的。我们搜索 4,096 词元提示的最大批量，并以 2 的幂搜索一次预填充能撑过的最长单条提示。各项的表预测二者。它在 4,096 个词元处的合计是 3.860 GiB，其中权重是 3.505 GiB，因此每条序列增加 0.355 GiB。于是 $(15 - 3.505) / 0.355 = 32.4$，应当能装下 32 条序列。对单条提示，合计在 65,536 个词元处是 8.9 GiB。缓存和激活随长度加倍，这在 131,072 个词元处给出大约 14.3 GiB，刚好在预算之内。

```{.python .input #hf-models-kernel-compare}
%%tab pytorch
if GPU:  # the opening's model, routed by d2l.bind_hf_kernels
    print('kernels:', ', '.join(f'{k} {v}'
                                for k, v in d2l.hf_kernels(model).items()))
    qwen_compare = d2l.hf_compare_kernels(model, configs[QWEN], book_ids,
                                          (4096, 16384, 65536))
    print(qwen_compare.to_string(index=False, na_rep=''))
```

logit 项是精确的，搜索找到批量为 32 和上下文为 131,072 个词元，正如所预测的。一旦对所用计算核知道了激活项，一份配置文件和一页算术就能告诉我们这个模型能服务什么。参数计数和缓存计数可以带到它的兄弟模型。激活估计是否也能，是另一个问题，一道练习把它交给 Qwen3.5-4B，一个没有参与构建它的模型。

这项一致归功于本节第一个单元格里的分配器设置。公式计数张量所请求的字节，而分配器可以持有多得多。PyTorch 的分配器以大段获取内存，并在其中复用已释放的块（:numref:`fig_bg_allocator`）。不幸的是，比每一个空闲块都大的张量于是需要新的一段，因此批量可能在还有若干 GB 碎片空闲时耗尽内存。有了 `expandable_segments`，一段就地增长，分配器只在张量所请求之外多持有 167 MiB，搜索到达公式所到之处。

### 融合计算核（Fused Kernels）
:label:`subsec_lm_hf_kernels`

到目前为止，我们把运行模型的代码当作给定。但同样的张量可以由不同的 GPU 程序运行，选择会改变一条提示需要多少内存以及要花多长时间。

GPU 张量上的每一次 PyTorch 运算都会启动一个计算核，一段编译好的 GPU 程序，从 GPU 内存读取输入并把结果写回。每次启动花费*主机*（host）——运行我们 Python 的 CPU——5 到 15 µs（:numref:`subsec_comp-overhead`），两个计算核之间的每一个中间结果都占用内存，并被再写一次、再读一次。一个*融合*（fused）计算核在一次启动里执行一串运算，并把中间值留在寄存器里（:numref:`subsec_comp-fusion`）。Transformers 的建模代码被写成供人阅读，作为一串 PyTorch 运算。我们称它为*参考*（reference）代码。对我们模型的两项运算，存在融合计算核。设置行 `d2l.bind_hf_kernels()` 和 `load_hf` 在它们能运行的地方选择它们，因此上面每一次测量都运行了它们。两项运算中的第一项是 delta 规则。

Qwen3.5 的循环层在读取提示时并不逐词元施加 delta 规则。它们一次取 64 个词元，每个分块一次三角求解代替那 64 次更新（:numref:`sec_deltanet`）。参考代码在这里对内存很慷慨。它把输入复制成 fp32，在 GPU 内存里一次为所有分块构建每一个中间矩阵，然后在 Python 循环里访问这些分块，每个分块每层若干次启动。包 `flash-linear-attention`（`fla`）用每层少数几个融合计算核替换这一切。它们读取 bf16 输入，并把 fp32 中间值留在计算核内部。它们向 GPU 内存写入的几乎只有解：每个分块一个状态以及输出。这些计算核需要 GPU，`load_hf` 只对 16 位输入使用它们。

为了看见融合计算核节省了什么，我们用两种方式预填充三种提示长度。`d2l.reference_kernels` 在一个 `with` 块内把模型切换到参考代码。各列给出权重之上的峰值，以 GiB 计，既有 :eqref:`eq_lm_hf_memory` 的估计，也有测得值，以及预填充和解码步的时间。

```{.python .input #hf-models-load-gemma}
%%tab pytorch
if GPU:
    del model, prompt, reply, ref, ours
    gc.collect()
    torch.cuda.empty_cache()
    left = torch.cuda.memory_allocated()  # a stray reference keeps 3.5 GiB
    print(f'allocated after freeing Qwen: {left / MiB:.0f} MiB')
    assert left < GiB
    gemma, gemma_tok = load_hf(GEMMA)
    assert gemma.num_parameters() == config_params(configs[GEMMA])
    print(f'{gemma.num_parameters():,} parameters, as config_params says')
    sea = chat(gemma_tok, 'Write one sentence about the sea.').to(
        gemma.device)
    torch.manual_seed(0)
    n_sea = sea['input_ids'].shape[1]
    replies = [gemma_tok.decode(  # the repository's sampling defaults
        gemma.generate(**sea, max_new_tokens=32)[0, n_sea:],
        skip_special_tokens=True) for _ in range(2)]
    for r in replies:
        d2l.print_wrapped(r)
    print('the two replies differ:', replies[0] != replies[1])
    question = chat(gemma_tok, QUESTION).to(gemma.device)
    greedy = gemma.generate(**question, max_new_tokens=64, do_sample=False,
                            top_k=None, top_p=None)
    d2l.print_wrapped(gemma_tok.decode(
        greedy[0, question['input_ids'].shape[1]:], skip_special_tokens=True))
```

第一行点名模型所运行的：PyTorch 的融合注意力（`sdpa`，即 :numref:`sec_attention-at-scale` 的 FlashAttention）、用于 delta 规则的 `fla`，以及用于短卷积的普通 PyTorch。融合预填充在每一个长度上都大约需要参考代码内存的三分之二、时间的一半。一条 65,536 词元的提示在权重之上占 5.3 GiB，而参考代码占 8.2 GiB。解码步获益更少，大约 26 ms 对大约 30 ms。

列 `formula` 显示 :eqref:`eq_lm_hf_memory` 的一个限度。它对一个长度的两行只持有一个估计，而参考代码还要再多一半。激活项描述它所拼自的那些计算核，而不描述别的。

二者计算的是同一个函数吗？不是逐位相同，因为它们以不同顺序相加同样的 bf16 数。最后两列比较每条提示最后 64 个位置的 logit，最可能的下一个词元在其中 97% 到 100% 处一致。97% 是好还是坏？行 `ref., batch 2` 给出尺度。它把参考代码与自身在批量大小 2 而不是 1 时相比较，那项一致是 98%。在 4,096 个词元处，切换计算核移动 logit 的幅度，大约与改变批量大小相同。在 bf16 里，接近的并列会翻转，每当模型的两次运行对一个词元意见不一时，这一点值得记住。（列 `max |diff|`，那些位置上两个 logit 之间的最大差，在两行里大小相同。）

### Gemma 4 E2B 的加载与内存（Load and Memory of Gemma 4 E2B）

Gemma 4 E2B 自从配置被阅读以来一直在等待，三项未决事项也一起等待。我们还没有见过 `load_hf` 的加载报告。我们还没有运行 Gemma 仓库的采样默认值。并且内存公式只在一种架构上被检验过。我们先释放 Qwen3.5-2B，并检查它的内存已被归还。然后 `load_hf` 加载文本模型，单元格生成三次：两次用仓库的默认值，一次对我们的问题做贪心。

```{.python .input #hf-models-run-gemma}
%%tab pytorch
if GPU:
    gemma_ids = gemma_tok(book, return_tensors='pt').input_ids.to(
        gemma.device)
    gemma_rows = d2l.hf_measure(gemma, configs[GEMMA], gemma_ids, beta)
    print(d2l.hf_memory_table(gemma_rows).to_string(index=False))
    for row in gemma_rows:  # after the first decode step; the prefill's peak
        assert close(row['growth_after_step'],
                     row['growth_after_step_derived'])
        assert close(row['peak'], row['peak_formula'], 0.1)
    capacity(gemma, configs[GEMMA], gemma_ids)
```

加载报告读起来应当如此。类是文本模型 `Gemma4ForCausalLM`，没有张量缺失。这就是 :numref:`subsec_lm_hf_hub` 的事故被避免：没有名称翻译，这个模型的每一个张量都会缺失。停止词元是仓库自己的，因此 `load_hf` 没有东西可加。对 Qwen3.5-2B，它会加上 248046。

被忽略的 1,400 个张量属于一个音频塔和一个视觉塔及其嵌入层。它们就是文件 10.25 GB 里仍然缺失的那 1 GB，紧挨文本模型的 9.3 GB，并合上两个大小的谜。模型有其配置所预测的 4,628,569,344 个参数。报告的最后一行点名一个计算核 `flex_sdpa`，下一小节解释它。

用仓库的默认值，同一提示给出两句关于海的不同句子，因为那些默认值在采样。对我们问题的贪心回复在 64 个词元用完之前到达正确理由：文本一次生成一个词元，每个词元都从它之前的全部词元预测。

这就留下第三项，内存公式。我们在这种架构上重复测量。

```{.python .input #hf-models-gemma-compare}
%%tab pytorch
if GPU:
    gemma_compare = d2l.hf_compare_kernels(
        gemma, configs[GEMMA], gemma_ids, (4096, 16384, 32768, 65536))
    print(gemma_compare.to_string(index=False, na_rep=''))
    peaks = gemma_compare.pivot(index='n', columns='kernels', values='peak')
    fits = peaks.reference.map(lambda v: not isinstance(v, str))
    excess = (peaks.reference[fits] - peaks.fused[fits]) * GiB  # bytes
    print('reference peak minus fused peak, in units of n^2 bytes:\n  '
          + ', '.join(f'{v / n**2:.2f} at {n:,}' for n, v in excess.items()))
```

缓存再次与公式一致到字节，分配器的增长和预填充的峰值在 3% 以内一致。要盯的列是 `held`。Transformers 通过保留每个滑动层键和值的最后 511 个位置的视图来实现窗口，而在预填充之后，这个视图让整条提示的那些活着。在 16,384 个词元处，缓存占用它所使用字节的 2.8 倍。第一个解码步复制窗口并释放其余。两个增长列据此计数。预填充刚结束时，分配器持有每个位置的键和值，`growth` 对照那个计数测量。一步解码之后它持有窗口，`after step` 对照公式测量。二者都读作 1。

容量计划必须用同样方式计数。从各项的表，一条 4,096 词元的序列给 Gemma 的权重增加 $9.048 - 8.621 = 0.427$ GiB，而 $(15 - 8.621) / 0.427 = 14.9$ 会许诺 14 条序列。但在预填充期间，十二个滑动层各自持有全部 4,096 个位置而不是 511 个，每个位置 1,024 字节，用于其一个宽度 256 的头的键和值。那又是 0.04 GiB，使每条序列成为 0.467 GiB。于是 $(15 - 8.621) / 0.467 = 13.7$，搜索找到 13 条序列，或一条 32,768 词元的。因此缓存更小的模型服务的序列比 Qwen3.5-2B 更少。有两个原因：它的权重占预算的 8.6 GiB 对 3.5，并且它的每条序列在预填充期间需要 0.47 GiB 对 0.36。

### 滑动窗口与 Flex 注意力（Sliding Windows and Flex Attention）

带有融合计算核的第二项运算是滑动窗口下的注意力，Qwen3.5 没有而 Gemma 4 有。在滑动层里，一个位置注意自己以及它之前的 511 个位置。PyTorch 的融合注意力对普通因果规则有一个开关，但像这样的规则它只作为*掩码*（mask）接受，一个标记允许的位置对的张量。参考代码构建那个张量：每一对一个字节，即 $n^2$ 字节，在 16,384 个词元处是 0.25 GiB，在 65,536 处是 4 GiB。融合注意力曾经去掉的二次内存（:numref:`subsec_attn-counting-memory`）经由掩码回来了。

*Flex 注意力*（Flex attention），PyTorch 的一个较新接口，把掩码当作函数，并把它编译进计算核，带有一张小表，把得分（score）矩阵的每一块标为空、满或混合。空块被跳过，因此滑动层的工作量与 $n$ 乘窗口成比例。对一个解码词元，没有什么可以跳过，普通计算核更快。加载报告里的 `flex_sdpa` 是我们对这一组合的名称：提示上用 flex 注意力，单个词元上用 `sdpa`。

若掩码是全部代价，参考代码会比融合计算核多需要 $n^2$ 字节。我们用两种方式预填充四种提示长度，单元格最后把两个峰值之差除以 $n^2$ 字节。比率为 1 就是掩码，没有别的。

```{.python .input #hf-models-bytes-read}
%%tab pytorch
#@save
def bytes_read(config, n, b=2):
    """Bytes a decode step reads at context n: the weights except the
    gathered per-layer table, every cache a layer attends to (a KV-sharing
    layer re-reads its source's), and the state, read and written."""
    t = config.get_text_config().to_dict()
    t['num_kv_shared_layers'] = 0
    mem = config_memory(t, n, 1, b)
    groups = config_params(config, by_group=True)
    return (b * (sum(groups.values()) - groups['per_layer_embed'])
            + mem['kv_cache'] + 2 * mem['recurrent_state'])
```

直到 16,384 个词元，预测成立。比率在 4,096 个词元处是 0.96，那里掩码只有 16 MiB，短缺不到 1 MiB；在 16,384 处是 1.00，那里掩码是 0.25 GiB。在 32,768 个词元处它是 1.15：参考代码比掩码多需要 15%。在 65,536 个词元处，融合预填充在权重之上峰值为 7.7 GiB，而参考代码在这块 GPU 的 24 GB 上耗尽内存。掩码本身解释不了那次失败，因为 4 GiB 的掩码挨着 7.7 GiB 的预填充和 8.6 GiB 的权重，仍然装得下。

其余在于计算核如何使用掩码。每一次调用，PyTorch 的融合注意力都把布尔掩码变成查询数据类型下的加性掩码，在 bf16 里每一对再多两个字节。掩码在整遍期间被持有，而这份副本只在滑动层注意时存在。这一遍在别处达到峰值，在两倍宽的 MLP 里，在较短长度上这份副本仍低于那个峰值，因此超出部分只是掩码。在 32,768 个词元处，每一对三个字节合计 3 GiB，注意力已经成为这一遍的峰值，超出部分升到掩码之上。在 65,536 个词元处它们合计 12 GiB，再也无法挨着权重和该层自己的张量装下。

融合预填充也更快，提示越长越是如此：在 4,096 个词元处 1.3 倍，在 16,384 处大约 2 倍，在 32,768 处 2.5 倍。解码步无论哪种方式都花同样时间，相差几个百分点，因为它们运行同一个计算核。最可能的下一个词元在最后 64 个位置的 95% 到 100% 处一致。

在实践中，在信任关于一个模型的数字之前，先弄清它运行哪些计算核。加载报告打印它们，`d2l.hf_kernels(model)` 返回它们。在 CPU 上两个模型都运行参考代码。循环层在 fp32 下也是如此，滑动窗口在早于 A100 和 RTX 30 系列的 GPU 上也是如此，例如 T4。那时这些比较的数字就不适用。当模型卡引用长提示的内存或速度时，计算核是主张的一部分。

### 解码吞吐（Decode Throughput）
:label:`subsec_lm_hf_decode`

剩下的是书写的速度。一个解码步产生一个词元，:numref:`sec_hardware` 从下面界定了它的时间。这一步把每个权重读一次，并对每个字节做很少的算术，大约一次浮点运算（floating-point operation），因此算术单元在等内存。这一步不可能比带宽 $\beta$ 交付其字节更快完成。我们模型的一步读取

$$
R(n) = b\,(P - P_g) + \textrm{KV}_\textrm{read}(n) + 2S
$$
:eqlabel:`eq_lm_hf_decode_bytes`

字节，并且至少花费 $R(n) / \beta$。这里 $P_g$ 计数被收集的参数，即被查找而不被相乘的那些，也就是 Gemma 的每层表。（普通嵌入也被查找，但它作为输出层被完整读取。）$\textrm{KV}_\textrm{read}$ 是各层所注意的缓存。对 Gemma，它包括 20 个共享层，它们再次读取第 13 层和第 14 层的缓存。$S$ 是以字节计的循环状态，每一步读一次、写一次。`bytes_read` 求值这个公式。

```{.python .input #hf-models-profile-compare}
%%tab pytorch
if GPU:  # profiling comes after every timed decode step
    gemma_kernels = d2l.hf_profile_steps(gemma, gemma_ids, gemma_rows)
    del gemma
    gc.collect()
    torch.cuda.empty_cache()
    model = AutoModelForCausalLM.from_pretrained(
        RUN_MODEL, revision=RUN_REV, dtype=RUN_DTYPE, device_map=d2l.try_gpu())
    qwen_kernels = d2l.hf_profile_steps(model, book_ids, qwen_rows)
    for m, rows, kernels in ((QWEN, qwen_rows, qwen_kernels),
                             (GEMMA, gemma_rows, gemma_kernels)):
        print(f'{NAMES[m]}, ms per decode step:')
        print(d2l.hf_time_table(rows, BETA_DATASHEET).to_string(index=False))
        for n in (1024, 16384):
            if n in kernels:
                print(f'kernels with the most device time at {n:,} tokens:')
                d2l.show_kernels(kernels[n])
```

模型离这个界有多近？`d2l.hf_measure` 已经为解码步计时，每个上下文 64 个贪心步，重复十次。`d2l.hf_profile_steps` 现在剖析两个模型的单步，并记录 GPU 在每个计算核里花费的时间。单元格为此再次加载 Qwen3.5-2B。它为每个模型打印一张表，以每个解码步的 ms 计，带有这些列：

- `wall`、`q1`、`q3`：一步在时钟上的中位时间，及其四分位数；
- `busy`：GPU 在工作的时间（剖析器把 GPU 称为*设备*（device），打印出的行跟随它们）；
- `matmul`：`busy` 中花在矩阵乘积上的部分；
- `launches`：一步中计算核启动的次数；
- `R/beta`：界 $R(n) / \beta$，分别针对数据手册带宽和测得带宽。

```{.python .input #hf-models-ratios}
%%tab pytorch
if GPU:
    at = {r['model']: r for r in qwen_rows + gemma_rows if r['n'] == 1024}
    for m, rows in ((QWEN, qwen_rows), (GEMMA, gemma_rows)):
        # The host launches one kernel after another and the device works
        # in between, so the wall time is the launches' time
        share = [r['busy_ms'] / r['wall_ms_median'] for r in rows]
        us_per_launch = [1e3 * r['wall_ms_median'] / r['launches']
                         for r in rows]
        print(f'{NAMES[m]}: device busy {min(share):.0%}-{max(share):.0%} '
              f'of the step, {min(us_per_launch):.1f}-'
              f'{max(us_per_launch):.1f} us of wall time per launch')
        assert max(share) < 0.5
        by_n = {r['n']: r for r in rows}
        if 256 in by_n and 16384 in by_n:  # within 25% is nearly flat
            grow = {k: by_n[16384][k] / by_n[256][k] for k in (
                'wall_ms_median', 'busy_ms', 'bytes_read')}
            print('    16,384 / 256 tokens: wall {:.2f}, busy {:.2f}, bytes '
                  'read {:.2f}'.format(*grow.values()))
            assert grow['wall_ms_median'] <= 1.25
    held = config_params(configs[GEMMA]) / config_params(configs[QWEN])
    read = (bytes_read(configs[GEMMA], 1024)
            / bytes_read(configs[QWEN], 1024))
    ratio = at[GEMMA]['matmul_ms'] / at[QWEN]['matmul_ms']
    print(f'matrix products Gemma/Qwen: {ratio:.2f} (bytes read {read:.2f}, '
          f'bytes held {held:.2f})')
    assert ratio < math.sqrt(read * held)  # closer to bytes read
    for m, c in configs.items():
        groups = config_params(c, by_group=True)
        weights_ms = 2e3 * (sum(groups.values()) - groups['per_layer_embed']
                            ) / beta
        print(f'{NAMES[m]}: matrix products {at[m]["matmul_ms"]:.2f} ms, '
              f'weights read at measured bandwidth {weights_ms:.2f} ms')
        assert at[m]['matmul_ms'] <= 2 * weights_ms
```

先读两张表的最后一列。Qwen3.5-2B 的一步读取 3.8 GB，在测得带宽下略多于 4 ms，Gemma 4 E2B 的一步读取 4.6 GB，或 5 ms。若由界决定，模型会大约每秒写出 240 和 200 个词元。墙钟时间（wall-clock time）离它很远：Qwen3.5-2B 大约 26 ms，是其界的六倍；Gemma 4 E2B 为 44 到 49 ms，大约是其界的九倍。四分位数落在中位数两毫秒以内，因此这个差距不是计时的偶然。列 `busy` 说明时间不在哪里。GPU 在 Qwen 的 26 ms 里工作大约 6 ms，在 Gemma 的 44 到 49 ms 里工作 10 到 20 ms，其余时间在等待。

表下的列表带着编译器给计算核的名称。这里只有两个要紧：`gemvx` 把矩阵乘以向量，`fmha` 是注意力。下一个单元格把各列变成三项发现背后的比率，并断言每一项。

*主机决定节奏。* GPU 在一步的五分之一到四分之一里忙碌，在 16,384 个词元处 Gemma 最多大约 40%。在这一步的其余时间里，一块能抽取 450 瓦的 GPU 在等一个 CPU 核穿过 Python。一步为 Qwen3.5-2B 启动大约 1,500 个计算核，为 Gemma 4 E2B 启动大约 3,200 个，墙钟时间除以启动次数对二者都大约是 15 µs（14 到 18）。那是从 Python 发出一次运算的代价（:numref:`subsec_comp-overhead`），周围还有库自己的 Python。Gemma 的步骤更长，因为它们启动两倍多的计算核，模型的大小与此关系不大。

这也解释了带缓存的 `generate` 那个看起来可疑的每个词元 30 ms。缓存去掉了 GPU 的大部分工作，而 GPU 的工作并不是我们在等的。出于同样原因，没有缓存的循环在 1,024 个词元处损失很少。这些份额属于这台主机，以及一个*即时*（eager）循环——Python 在运算到来时逐个发出：更快的 CPU 会缩短墙钟时间，而把 GPU 时间留在原处。于是 Transformers 是这些模型的参考实现，而不是快速路径。每一步花在主机上的 20 ms 及以上，正是编译后的解码循环和服务引擎所去掉的，办法是把 Python 拿出循环，正如 :numref:`subsec_comp-overhead` 的 CUDA 图所做的。

*矩阵乘积以内存的速度运行。* 在批量大小 1 时，每个线性层把一个矩阵乘以一个向量，并把矩阵读一次。这些计算核对 Qwen3.5-2B 大约花费 4.3 ms，对照在测得带宽下读取其权重的 4.1 ms；对 Gemma 4 E2B 是 5.5 ms 对 5.0 ms：在界的大约 10% 以内。Gemma 的矩阵乘积大约是 Qwen 的 1.3 倍长。这接近两个模型所读字节的比率 1.2，而远离它们所持有字节的比率 2.5。Gemma 的一半参数花费内存而不花费时间。Gemma 剖析的一行显示界在单独一组矩阵上起作用。第二个 `gemvx` 条目运行把 20 个共享层的两倍宽 MLP 映回模型宽度的那些矩阵：$20 \times 12{,}288 \times 1{,}536$ 个 bf16 数，或 755 MB。它花费 0.9 ms，在测得带宽下把那些矩阵读一次花费 0.8 ms。

*上下文几乎无关，有一个例外。* 从 256 到 16,384 个词元，两个模型所读字节都增长 5%，墙钟时间几乎平坦，相差几个百分点。Qwen 的 GPU 时间增长 10%，主要在计算核 `CatArrayBatchedCopy`，它在每一步复制每个全注意力层的整个缓存，以便追加一个词元。例外是 Gemma 4 E2B，它的 GPU 时间加倍。它的七个全注意力层在 16,384 个词元处读取大约 0.2 GB 缓存，在这个带宽下是四分之一毫秒。然而 PyTorch 针对这种情形的注意力计算核——单个查询对照宽头的长缓存——花费 10 ms。这是计算核的缺陷，不是模型的性质，墙钟时间把它藏起来了，因为主机还更慢。

最后一张图收集两个模型的测量。它前面的单元格存储测得的行，没有 GPU 时图读取已发布的副本。

```{.python .input #hf-models-save-table}
%%tab pytorch
if GPU:  # the candidate file; a download never writes to this path
    measured = {'rows': qwen_rows + gemma_rows, 'beta_measured': beta,
                'transformers': transformers.__version__}
    path = os.path.join('..', 'data', 'lm', 'rerun',
                        'lm-hf-memory-speed.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w') as f:
        json.dump(measured, f, indent=1)
```

```{.python .input #hf-models-plot}
%%tab pytorch
if not GPU:  # the rows of the run behind the published figure
    with open(d2l.download('lm-hf-memory-speed-v2',
                           os.path.join('..', 'data', 'lm'))) as f:
        measured = json.load(f)
curves = {'mem': {}, 'time': {}}  # (panel, model, style): (x, y)
for m, c in configs.items():
    rows = [r for r in measured['rows'] if r['model'] == m]
    n_run = [r['n'] for r in rows]
    ns = [2**k for k in range(
        8, c.get_text_config().max_position_embeddings.bit_length())]
    mem = [config_memory(c, n, 1) for n in ns]
    curves['mem'] |= {
        (m, '-'): (ns, [(f['kv_cache'] + f['recurrent_state']) / MiB
                        for f in mem]),
        (m, '--'): (ns, [config_memory(all_attention(c), n, 1,
                                       window_cached=n)['kv_cache'] / MiB
                         for n in ns]),
        (m, 'o'): (n_run, [r['walker_logical'] / MiB for r in rows])}
    curves['time'] |= {(m, style): (n_run, [r[k] for r in rows])
                       for k, style in (('wall_ms_median', '-'),
                                        ('busy_ms', '--'),
                                        ('r_over_beta_measured_ms', ':'))}
# The solid curves of both models, then the first model's other curves: a
# legend of four names the models by colour and the rest by line style
_, axes = d2l.plt.subplots(1, 2, figsize=(6.2, 3.2), layout='constrained')
color = {QWEN: 'C0', GEMMA: 'C1'}
for ax, panel, ylabel, xlim, ylim, solid, styles in (  # both axes log
        (axes[0], 'mem', 'cache + state (MiB)', None, (2, 2e5), 'formula',
         {'--': 'all attention', 'o': 'measured'}),
        (axes[1], 'time', 'ms per decode step', (128, 32768), (3, 800),
         'wall', {'--': 'device busy', ':': 'bytes read / β'})):
    keys = ([(QWEN, '-'), (GEMMA, '-')] + [(QWEN, s) for s in styles]
            + [(GEMMA, s) for s in styles])
    X, Y = zip(*(curves[panel][k] for k in keys))
    with d2l.plt.rc_context({'legend.fontsize': 'small'}):
        d2l.plot(list(X), list(Y), 'context (tokens)', ylabel,
                 [f'{NAMES[QWEN]} {solid}', f'{NAMES[GEMMA]} {solid}',
                  *styles.values()], xlim=xlim, ylim=ylim, xscale='log',
                 yscale='log', fmts=[color[m] + s for m, s in keys],
                 axes=ax, legend_loc='upper left')
```

两个面板都有对数轴，因此其上相等的距离是相等的比率。左边，测得点落在由配置推导的线上。混合模型几乎平坦地开始，刚好在其 18.8 MiB 状态之上，并在 536 个词元处穿过落到其虚线全注意力线之下。右边，每个模型的三条曲线在每个上下文保持一种顺序：点线界 $R(n) / \beta$ 位于虚线 GPU 时间之下，GPU 时间位于实线墙钟时间之下。对 Qwen3.5-2B，三条都是平的，大约 4、6 和 26 ms，最宽的差距是 GPU 与时钟之间的那一条。面板里只有一条曲线弯曲。Gemma 的 GPU 时间朝 16,384 个词元加倍，其上的墙钟时间没有察觉。

本节的一切都运行在我们没有写、也没有读过的建模代码上。Qwen3，Qwen3.5 之前的家族，每一层都有注意力，并在一份短清单的地方不同于本书的 Transformer 块（Transformer block）。这邀请一次检验：它已发布的张量能否在本书自己的代码里运行，并与 Transformers 逐层一致（:numref:`sec_lm_d2l_checkpoint`）？

## 小结

一个已发布模型是仓库的一次提交：一份配置、一个带聊天模板的分词器，以及张量，由住在库里的代码运行。因此一次可以重复的加载钉扎提交、检查加载了哪些张量，并显式传入其采样参数。配置固定每一个形状，我们从其字段在任何下载之前数出了参数、每条序列的内存——每个词元一个斜率加一个常数——以及一个解码步必须读取的字节。预填充的激活，长提示的最大项，我们只能估计，并且只对所用计算核。有了融合计算核和不产生碎片的分配器，GPU 把内存确认到几个百分点以内。对书写速度，配置只给出一个界，这里是每个词元 4 到 5 ms。Transformers 的即时循环对 Qwen3.5-2B 花费 26 ms，对 Gemma 4 E2B 花费 44 到 49 ms，因为主机在数千次计算核启动的每一次上花费大约 15 µs。

## 练习

1. [code] **同一架构的两个文件。** 后训练的 Qwen3-0.6B 与其基座模型有相同架构，然而 :numref:`subsec_lm_hf_hub` 列出的权重文件大小相差四分之一。
    1. 用 `d2l.safetensors_header` 读取两个头部，找出核算差额的那个张量。
    1. 预测在 `d2l.load_hf` 之后，`model.num_parameters()` 和 `len(model.state_dict())` 对两个模型各自返回什么，然后核对。二者中哪一个把绑定张量计了两次？

1. [code] **一轮的结束。** 用 `d2l.load_hf` 加载 Qwen3.5-2B，并向它提一个有短答案的问题（:numref:`subsec_lm_hf_generate`）。
    1. 用 `add_generation_prompt=False` 渲染这个问题。从这条提示的最后几个词元预测模型会先写什么，然后生成并核对。
    1. 正文说，没有 `d2l.load_hf` 所加的停止词元，这个模型会在其轮次之后再停两个词元。从 `model.generation_config.eos_token_id` 去掉词元 248046，以 200 个新词元为限贪心生成，并用 `skip_special_tokens=False` 解码回复。然后在温度 1 下采样二十条回复，在温度 1.5 下再采样二十条。在到达 `<|im_end|>` 的回复里，是否每一条都晚两个词元停下？其余的发生了什么？

1. [code] **组合截断的两条规则。** Transformers 先施加 top-$k$，再对重新归一化的分布施加 top-$p$。:numref:`sec_decoding` 的 `sample_next` 函数在完整分布上计算两个截断，并保留较小的计数。
    1. 对概率 $(0.4, 0.3, 0.2, 0.1)$、top-$k$ 为 3、top-$p$ 为 0.75，每条规则保留多少个词元？证明顺序规则从不比另一条保留更多词元。对哪些分布二者保留同一集合？
    1. 收集 Qwen3.5-2B 在《时间机器》1,000 个位置上的下一个词元分布。用 Gemma 的默认值，top-$k$ 为 64 再接 top-$p$ 为 0.95，两条规则在多少个位置保留不同集合（Transformers 的 `TopKLogitsWarper` 和 `TopPLogitsWarper` 实现顺序那一条）？顺序规则在那些位置丢掉多少概率？

1. **Gemma 4 E2B 的缓存。** 使用 :numref:`subsec_lm_hf_config` 打印的配置字段。
    1. 推导 Gemma 4 E2B 在 bf16 下、上下文超出其窗口时每个词元的缓存字节，以及其滑动层所加的常数。对照 :numref:`subsec_lm_hf_memory` 中内存表单元格为这个模型打印的那一行，核对二者。
    1. 在哪个上下文，一条序列的缓存会等于每层嵌入表的字节？把答案与模型的最大上下文相比较。
    1. 在最大上下文处，需要多少条序列，它们的缓存才会压过那张表？当这个模型服务一个用户时，哪一项主导其内存；服务许多用户时又是哪一项？

1. **交叉上下文。** ● Qwen3.5-2B 的缓存和状态在 536 个词元之外落到全注意力模型的缓存之下。
    1. 对一个每 $r$ 层中有一层是全注意力的混合模型，用 :numref:`tab_lm_hf_config` 的符号表示交叉上下文 $n^*$。哪些字段移动 $n^*$，朝哪个方向？
    1. 用 `d2l.config_memory` 从 Qwen3.5-4B 的配置计算 $n^*$。
    1. 循环状态在每一个解码步都被读和写，而缓存只需被读。对一块 GPU 上的许多长请求，混合模型先碰到哪一个限度，GPU 的内存，还是它每一步能移动的字节？（下面关于批量解码的练习测量后者。）

1. [code] **下载之前的预测。** Qwen3.5-4B 没有参与本节的公式。直到最后一部分再加载它。
    1. 用 :eqref:`eq_lm_hf_params` 和 :numref:`tab_lm_hf_mixer`，从其配置用手计数它的参数，并与 `d2l.config_params` 相比较。仔细读头字段：它们并不重复 Qwen3.5-2B 的模式。
    1. 用 `d2l.config_memory` 预测 1 到 4 条 32,768 词元序列的预填充内存。多少条能装进 15 GiB 的预算，多少条能装进一块 24 GB 的 GPU？
    1. 用 `d2l.load_hf` 加载模型，并在一块 24 GB 的 GPU 上预填充你的预测所允许的最大条数。把参数、缓存以及权重之上的峰值——按 :numref:`subsec_lm_hf_measured` 测量——与你的预测相比较。若最大批量耗尽内存，尽管公式的合计仍低于设备报告的内存，找出是什么持有差额：卡上哪些内存不属于模型的任何张量，预测应当为它留下多少余地？

1. [code] **混合模型的批量解码。** $B$ 条序列的一个解码步把权重读一次，并把每条序列的缓存和状态都读一次（:numref:`subsec_kv-cache-batching`）。
    1. 从 :eqref:`eq_lm_hf_decode_bytes` 推导批量大小 $B^*(n)$，在该处批量的缓存和状态在所读字节上等于权重，分别对 Qwen3.5-2B 及其全注意力对应物。在 $n = 1{,}024$ 和 $n = 16{,}384$ 处求二者。
    1. 测量 Qwen3.5-2B 在上下文 1,024 个词元、批量大小从 1 到 32 时一个解码步的时间。每步时间从何处开始增长？用 GPU 忙碌的那一步份额以及 :numref:`subsec_lm_hf_decode` 的启动次数解释结果，并与 $B^*$ 相比较。

1. [code] **主机上的一张表。** ● Gemma 4 E2B 的每层嵌入表被查找，从不被相乘。
    1. 预测把表留在主机内存所节省的 GPU 内存，以及那时在每一个解码步、以及对一条 4,096 词元的提示，从主机跨到 GPU 的字节。
    1. 把模块 `gemma.get_per_layer_input_embeddings()` 移到 CPU。给它一个把词元编号移到 CPU 的前向预钩子，以及一个把它返回的行移到 GPU 的前向钩子。测量一次预填充和一个解码步的内存与时间。时间是否在你预测的地方丢失？

1. [code] **掩码的代价。** 正文主张，$n^2$ 字节的布尔掩码在 PyTorch 的融合注意力使用它时花费 $3n^2$ 字节。
    1. 对随机 bf16 查询、键和值调用 `F.scaled_dot_product_attention`，8 个头、宽度 256，位置 $n = 4{,}096$、$8{,}192$ 和 $16{,}384$，一次用 `is_causal=True`，一次用形状为 $(n, n)$ 的布尔掩码表示因果规则。测量每次调用的峰值内存，并把差额拟合到 $c_2 n^2 + c_1 n$ 字节。$c_2$ 是否就是正文所说的每一对两个字节？
    1. 对 Gemma 4 E2B 的一次预填充，正文中的比较把参考峰值减去融合峰值，在 16,384 个词元处打印为 1.00 $n^2$ 字节，在 32,768 处打印为 1.15 $n^2$。正文用峰值的位置解释这一步：较短长度上是两倍宽的 MLP，较长长度上是滑动层的注意力。在 `d2l.reference_kernels` 内部用前向钩子核对这一点，记录每个注意力模块和每个 MLP 内的峰值内存，在 16,384、24,576 和 32,768 个词元处。24,576 落在这一步的哪一侧？
    1. 预测参考代码在一块 24 GB 的 GPU 上能预填充的最长提示，然后以 4,096 个词元为步长搜索找到它。

1. [extended] **模型护照。** ●● 写一个函数，接受一个模型编号，并仅从 `config.json` 和 safetensors 头部打印：按组的参数、你所选工作负载的权重、缓存和状态的字节、许可证以及仓库是否门控，以及你的函数不理解的配置的每一个字段。在五个不同家族的近期模型上运行它。哪些字段使它失败，其中哪些改变内存？

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §18.1]{.kicker}

用 Hugging Face 使用预训练模型<br>
**仓库与钉扎 · 模板与采样默认值 · 配置 · 内存 · 融合计算核 · 解码速度**
:::
:::

::: {.slide title="名称写着 2B，文件装着 2.27B，模型加载 1.88B（The Name Says 2B, the File Holds 2.27B, the Model Loads 1.88B）"}
[问题]{.kicker}

几次库调用下载 Qwen3.5-2B，它回答一个问题。

- 权重文件在 4.55 GB 里装着 2,274,069,824 个数。加载后的模型有 1,881,825,088 个参数。
- 一条 16,384 词元的提示能否挨着它装下？同时多少条提示？
- 在一块移动 1 TB/s 的 GPU 上，它能写多快？

::: {.d2l-note}
一个已发布模型是**一份配置文件加上张量**。它的内存以及解码时间的下界，在任何下载之前就由配置得出。
:::
:::

::: {.slide title="学完这套幻灯片，你将能够（By the End of This Deck You Can）"}
[目标]{.kicker}

- 不下载权重，从仓库读出每个张量的形状；
- 钉扎一次加载，使它下个月返回同一个模型；
- 从配置计数模型的参数，直到最后一个；
- 推导每条序列的内存，以及预算之内的最大批量；
- 界定一个解码步的时间，并找出即时步骤把时间花在哪里。

**贯穿例子：**一块 RTX 4090 上的 16 位浮点 Qwen3.5-2B（24 GB 内存，以 1.0 TB/s 读取）：24 层、宽度 2,048。第二个模型：Gemma 4 E2B。
:::

::: {.slide title="先打开一个检查点，再测量它（First Open a Checkpoint, Then Measure It）"}
[本节位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 乐章 | 节 |
|---|---|
| 打开一个检查点 | **用 Hugging Face 使用预训练模型** |
| | 用本书自己的代码运行已发布检查点 |
| 测量它 | 提示与上下文学习 |
| | 给语言模型打分 |
| | 评测套件、评判者与误差条 |
| 内部与外部 | 可解释性 |
| | API 之后的模型 |
:::

::: {.col .narrow}
- **用到：**带 GPT-2 权重的 `d2l.GPT`、键值缓存、混合模型、解码的带宽界。
- **略去：**微调、服务引擎、许可证的深入讨论（工具附录）。
:::
:::
:::

::: {.slide title="GPT-2 续写问题；当前模型回答它（GPT-2 Continues the Question; a Current Model Answers It）"}
GPT-2（2019），32 个贪心词元：

@!hf-models-gpt2-question

Qwen3.5-2B，在 `apply_chat_template` 之后 64 个贪心词元：

@!hf-models-three-lines

同一个问题，包进这个模型被训练来回答的聊天格式。
:::

::: {.slide title="一个仓库是配置、分词器与张量的一次提交（A Repository Is One Commit of Configuration, Tokenizer and Tensors）"}
::: {.cols .vc}
::: {.col}
- `config.json`：每一个形状。
- 分词器文件和 `chat_template.jinja`：文本到词元编号。
- 一个 safetensors *分片*：4,571 MB 中的 4,548 MB。
- `generation_config.json`：可选，这里缺席。
- 建模代码**在库里**，由 `model_type` 选择。
:::

::: {.col .fig .big}
![](../img/mdl-lm-pretrained-hub-repo.svg)
:::
:::
:::

::: {.slide title="两次范围请求读出每个张量的形状（Two Range Requests Read Every Tensor's Shape）"}
| safetensors 文件的字节 | 内容 |
|---|---|
| 0 到 7 | 头部长度 $m$，一个整数 |
| 8 到 $7 + m$ | JSON：每个张量的名称、数据类型、形状和字节范围 |
| 其余 | 张量数据，4.5 GB |

@!hf-models-header-read

文件装着一个语言模型、一个视觉塔和一个多词元预测的头（`mtp`）。文本模型只加载第一样。
:::

::: {.slide title="检查：文件存储了什么？（Check: What Does the File Store?）"}
[检查]{.kicker}

Qwen3.5-2B 的权重文件占 4,548 MB，装着 2,274,069,824 个数。那是哪种数据类型？文本模型加载其中 1,881,825,088 个：多少 GiB（$2^{30}$ 字节）的 GPU 内存？

::: {.fragment .fade-up}
- $4{,}548 \cdot 10^6 / 2{,}274{,}069{,}824 = 2$ 字节每个数：**16 位浮点（bf16）。**
- $1{,}881{,}825{,}088 \cdot 2$ 字节 $= 3.76$ GB $=$ **3.5 GiB** 权重。
- 另外 3.92 亿个数，0.8 GB，留在磁盘上。
:::
:::

::: {.slide title="钉扎固定文件；对缺失张量报错检查加载（A Pin Fixes the Files; an Error on Missing Tensors Checks the Load）"}
| 风险 | `d2l.load_hf` 中的防护 |
|---|---|
| 仓库改变 | `revision=` 一个提交哈希，对模型**和**分词器 |
| 仓库里的代码 | `trust_remote_code=False`，`use_safetensors=True` |
| 模块找不到张量并保持随机 | 对任何缺失张量报错 |
| 文件还装着图像和音频模型 | 只构建文本模型；列出留在磁盘上的张量 |

::: {.d2l-note .warn}
找不到某个模块的张量的加载器**只发出警告**：模型有正确的参数计数和随机权重。
:::
:::

::: {.slide title="GPT-2 在中文上花费三倍词元（GPT-2 Spends Three Times as Many Tokens on Chinese）"}
三种文本每个字符的词元，四个分词器：

@!hf-models-tokenizers

- 英文：四个都大约每个词元 4 个字符。
- GPT-2（来自英文网页文本的 50,257 个词元）对每一个缩进空格花费一个词元，并把一个汉字拆成几块。

::: {.d2l-note}
这个比率把每一项**按词元**的代价（缓存字节、每步 ms）变成按文本**每个字符**的代价。
:::
:::

::: {.slide title="模型读的是渲染后的模板，不是问题（The Model Reads the Rendered Template, Not the Question）"}
@!hf-models-chat-template

- 打开和关闭一轮的标记各自是一个词元（248045 和 248046）。
- 提示结束在助手那一轮之内，因此模型回答。
- Qwen 可以先在 `<think>` 块里推理。`enable_thinking=False`：**模板**关闭这个块。默认值因检查点而异：传入它。
:::

::: {.slide title="带缓存的一步大约 30 ms；读取权重花费 4 ms（A Cached Step Takes About 30 ms; Reading the Weights Takes 4 ms）"}
`generate` 循环：下一个词元的 logit，选择，追加，在停止词元处停下。

@!hf-models-greedy-check

- 没有缓存的四行 argmax 循环写出同样的 32 个词元，在 1,024 个词元之后大约慢 1.5 倍，在 8,192 之后大约慢 8 倍。
- 带缓存：32 个词元大约 1 s，每个大约 30 ms。以 1 TB/s 读取 3.8 GB 权重花费 4 ms。**其余在哪里？**
:::

::: {.slide title="采样默认值藏在仓库里（Sampling Defaults Hide in the Repository）"}
@!hf-models-generation-defaults

- 没有 `generation_config.json`：贪心，并且唯一的停止词元不是结束一轮聊天的那个。
- 有一个：Gemma 采样，因此两次调用通常给出两条不同回复。

::: {.d2l-note .rule}
显式传入每一个采样参数。否则一次比较是在拿贪心模型对照采样模型。
:::
:::

::: {.slide title="检查：Top-k 与 Top-p 一起（Check: Top-k and Top-p Together）"}
[检查]{.kicker}

下一个词元概率 $(0.4, 0.3, 0.2, 0.1)$。Top-$k$ = 3 保留 3 个最可能的词元；top-$p$ = 0.75 保留达到概率 0.75 的最小集合。若 (a) 每个截断在完整分布上计算并且较小计数获胜，(b) top-$p$ 施加到重新归一化的 top-$k$ 分布上，可以采样多少个词元？

::: {.fragment .fade-up}
- 规则 (a)：top-$k$ 保留 3；top-$p$ 需要 3，因为两个词元只持有 0.7。**三个词元。**
- 规则 (b)，如 Transformers 中：丢掉第四个，重新归一化为 $(0.44, 0.33, 0.22)$；两个词元持有 0.78。**两个词元。**
:::
:::

::: {.slide title="少数层保存会增长的缓存：24 层中的 6 层，35 层中的 3 层（Few Layers Keep a Growing Cache: 6 of 24, and 3 of 35）"}
![](../img/mdl-lm-pretrained-layer-layout.svg){width=92%}

- Qwen3.5-2B，一个*混合*模型：（3 个*循环*层，1 个全注意力层）× 6。循环（`linear_attention`）：一个头保存固定大小的*状态*，*delta 规则*按词元衰减并部分覆写它。
- Gemma 4 E2B：（4 个*滑动*层，窗口 512，1 个全注意力层）× 7。最后 20 层复用第 13 层和第 14 层的键和值，因此 15 层保存缓存：3 个全注意力，12 个滑动。
:::

::: {.slide title="配置把参数计数到最后一个（The Configuration Counts the Parameters to the Last One）"}
$$P = Vd + L_f\,(A_f + 3df + 2d) + L_l\,(A_l + 3df + 2d) + d$$

$V$ 词表行，$d$ 宽度，$f$ MLP 宽度；$L_f$ 个全注意力层，各有 $A_f$ 个注意力参数，$L_l$ 个循环层，各有 $A_l$ 个。

@!hf-models-reconcile

$508{,}559{,}360 + 6 \cdot 52{,}433{,}408 + 18 \cdot 58{,}814{,}624 +
2{,}048 = 1{,}881{,}825{,}088$。MLP，$3df$，占全注意力层的 72%。
:::

::: {.slide title="Gemma 4 E2B 的一半是一张每个词元读一行的表（Half of Gemma 4 E2B Is a Table Read One Row per Token）"}
| 分组 | 参数 |
|---|---|
| 每层嵌入，$262{,}144 \times 35 \times 256$ | 2,348,810,240 |
| 嵌入，与输出层共享 | 402,653,184 |
| 35 层的注意力、MLP、投影和范数 | 1,877,105,920 |
| **加载的文本模型** | **4,628,569,344** |
| 一次前向传播中相乘 | 2,279,759,104 |

- 表被查找：它占用内存，不占用时间。
- 文件还存储 18,880,512 个数：20 个共享层的键和值投影，库从不构建它们。
:::

::: {.slide title="混合模型每条序列的内存是斜率加常数（A Hybrid's Memory per Sequence Is a Slope Plus a Constant）"}
上下文 $n$ 处每条序列的字节，bf16，fp32 状态：

| | 每个词元 | 常数 |
|---|---|---|
| Qwen3.5-2B：6 个全注意力层，18 个状态 | $6 \cdot 2{,}048 = 12{,}288$ | 19,759,104 |
| 同样形状，24 个全注意力层 | 49,152 | 0 |
| Gemma 4 E2B：3 个全注意力，12 个滑动层 | 6,144 | 至多 6,279,168 |
| 同样形状，35 个缓存，无窗口 | 43,008 | 0 |

- 一个全注意力层：2（键、值）× 2 个头 × 256 × 2 字节 = 每个词元 2,048 字节。

::: {.d2l-note}
$12{,}288\,n + 19{,}759{,}104 = 49{,}152\,n$ 在 $n = 536$。超出它，混合模型持有更少：在 16,384 个词元处是全注意力缓存的 **0.27**。
:::
:::

::: {.slide title="活动缓存与斜率和常数一致到字节（The Live Cache Matches the Slope and the Constant to the Byte）"}
@!hf-models-run-qwen

- *预填充*：对提示的一遍，保留其缓存。`walker`：缓存中张量的字节。后面各列：测得值除以推导值。
- 一次 4,096 词元的预填充：权重 3.505 GiB，缓存 0.047，状态 0.018，**激活 0.289**，即这一遍自身的张量。缓存的六倍。
- 16,384 个位置的全部 logit 会再加 8.1 GB，权重的两倍：只保留一个位置。
:::

::: {.slide title="检查：15 GiB 能装下多少条提示？（Check: How Many Prompts Fit in 15 GiB?）"}
[检查]{.kicker}

Qwen3.5-2B：权重 3.505 GiB。一次 4,096 词元的预填充每条序列需要 0.355 GiB（缓存、状态、激活）。多少条序列能装进 15 GiB 的预算？Gemma 4 E2B 呢，8.621 GiB 和 0.467 GiB？

::: {.fragment .fade-up}
- $(15 - 3.505) / 0.355 = 32.4$：**32 条序列。** 测得：32。
- Gemma：$(15 - 8.621) / 0.467 = 13.7$：**13。** 测得：13。预填充持有滑动层的每一个位置，而不是窗口。
- 只有用不产生碎片的分配器（`expandable_segments:True`）；那时它的开销是 167 MiB。
:::
:::

::: {.slide title="融合计算核占用三分之二的内存和一半的时间（A Fused Kernel Takes Two Thirds of the Memory and Half the Time）"}
@!hf-models-kernel-compare

- *计算核*：一段编译好的 GPU 程序。一次启动花费 CPU（*主机*）5 到 15 µs，计算核之间的结果经过内存。
- *参考*代码：每次运算一个计算核，fp32 副本，一个 Python 循环。*融合*（`fla`，用于循环层）：每层少数几个计算核。
- 97% 到 100% 的位置上最高词元相同；批量 2 对 1：98%。
:::

::: {.slide title="窗口掩码占用 n² 字节；Flex 注意力把它编译掉（A Window Mask Takes n² Bytes; Flex Attention Compiles It Away）"}
Gemma 4 E2B，预填充在权重之上的峰值内存，以 GiB 计：

| 提示词元 $n$ | 融合 | 参考 | 差额 / $n^2$ 字节 | 融合快多少 |
|---|---|---|---|---|
| 4,096 | 0.48 | 0.49 | 0.96 | 1.3× |
| 16,384 | 1.9 | 2.2 | 1.00 | 1.9× |
| 32,768 | 3.8 | 5.0 | 1.15 | 2.5× |
| 65,536 | 7.7 | 内存耗尽 | | |

- 参考：一个掩码张量，每一对位置一个字节。直到 16,384 个词元，差额只是掩码。
- 每次调用，注意力计算核再加一份每一对 2 字节的副本：$3n^2$ 字节，在 65,536 个词元处 12 GiB。在 24 GB 上内存耗尽。
- Flex 注意力：掩码是计算核内部的函数；空块被跳过。
:::

::: {.slide title="一个解码步把权重读一次：至少 4 ms（A Decode Step Reads the Weights Once: at Least 4 ms）"}
$$R(n) = b\,(P - P_g) + \textrm{KV}_\textrm{read}(n) + 2S, \qquad
t_\textrm{step} \ge R(n) / \beta$$

$b$ 每个数的字节，$P$ 参数，其中 $P_g$ 被查找而不被相乘；缓存被读；状态 $S$ 被读和写；$\beta$ 带宽。

| | 持有字节 | 每步读取字节 | 0.92 TB/s 下的 $R / \beta$ |
|---|---|---|---|
| Qwen3.5-2B | 3.8 GB | 3.8 GB | 4.1 ms |
| Gemma 4 E2B | 9.3 GB | 4.6 GB | 5.0 ms |
| 比率 | 2.46 | 1.20 | |
:::

::: {.slide title="一个即时解码步把四分之三的时间花在主机上（An Eager Decode Step Spends Three Quarters of Its Time on the Host）"}
::: {.cols .vc}
::: {.col .fig .big}
@!hf-models-plot
:::

::: {.col}
- 左：测得点落在推导线上。
- 右，对数尺度：墙钟时间（实线）、GPU（*设备*）忙碌（虚线）、所读字节 / $\beta$（点线）。Qwen3.5-2B：大约 26、6 和 4 ms。
- *即时*：主机上的 Python 发出每一次运算，每步大约 1,500 和 3,200 次启动，每次大约 15 µs。
:::
:::
:::

::: {.slide title="矩阵乘积跟随所读字节：1.3 倍，不是 2.5（Matrix Products Follow Bytes Read: 1.3 Times, Not 2.5）"}
@!hf-models-ratios

- 矩阵乘积在带宽界的大约 10% 以内运行。
- Gemma 4 E2B 持有 2.5 倍字节，读取 1.2 倍：它的一半参数占用内存而不占用时间。
- 在界之外：Gemma 针对一个查询的注意力计算核在 16,384 个词元处花费 10 ms。
:::

::: {.slide title="检查：界与时钟（Check: The Bound and the Clock）"}
[检查]{.kicker}

Qwen3.5-2B 在批量 1 时每个解码步以 0.92 TB/s 读取 3.8 GB，一步启动大约 1,500 个计算核，每次大约 17 µs 墙钟时间。界允许什么，时钟显示什么？

::: {.fragment .fade-up}
- 界：$3.8 / 0.92 \approx 4.1$ ms，大约每秒 240 个词元。
- 时钟：$1{,}500 \times 17$ µs $\approx$ 26 ms，大约每秒 40 个词元。
- 编译后的解码循环去掉启动，不去掉那 4 ms。
:::
:::

::: {.slide title="收束（Wrap-up）"}
[收束]{.kicker}

- 一个检查点是一次钉扎的提交：配置、分词器、模板、张量。代码在库里。
- Qwen3.5-2B 的配置精确给出它的 1,881,825,088 个参数，以及它每条序列的内存：每个词元 12,288 字节加上 18.8 MiB。
- 在 15 GiB 之内：32 条 4,096 词元的提示，正如所推导的。
- 融合计算核：三分之二的内存，一半的预填充时间。
- 解码：界 4 ms，矩阵乘积在其 10% 以内，墙钟时间 26 ms。

**下一节：**同样一类张量在本书自己的代码里，逐层核对。
:::
