# API 之后的模型（Models behind an API）
:label:`sec_lm_api`

<!-- execution: locked; requires: openrouter -->

到目前为止，本章的每一个模型（model）都在我们自己的 GPU 上运行。我们读过它的文件，在本书的代码里运行过它的张量（tensor），给它写过提示（prompt），给它打过分，也把它打开过。这些模型没有一个超过几十亿个参数（parameter）。

人们用得最多的开放模型要大得多。DeepSeek-V4.1-Flash 的权重（weight）任何人都可以下载，它大约有七千五百亿个参数，即使每个权重只用四位，也超过一台配有八块 40 GB GPU 的服务器所能容纳的。然而，任何有账户的人都可以给它发一道小学文字题，一两秒后读到答案，花费不到百分之一美分。这时模型成了别人的服务，经由*应用程序编程接口*（application programming interface, API）到达：我们通过网络发送请求，并收到文本。对于一个我们拿不到的模型，我们还能测量什么，又如何让这些测量像先前那些一样可信？

托管模型（hosted model）向其客户端（client）展示三样东西：协议（protocol）、价格和限度。协议是*聊天补全*（chat-completions）请求，OpenAI 在 2023 年随其聊天模型引入，此后几乎每一家托管模型的公司、以及每一个本地服务器都采用了它。价格按词元（token）收取，既对我们发送的内容收费，也对返回的内容收费。限度有两类：服务会拒绝到达过快的请求，并且它无法返回我们从自己的模型中读到的大部分内容。

服务很少谈论自己，因此我们关于它的任何了解，都必须从外部计时和计数。客户端成为测量仪器（measuring instrument）。它的第一个问题——一次该发送多少请求——比计算机更古老：电话工程师发展出排队论（queueing theory），以决定一台交换机需要多少条线路。并且由于服务会不经通知就改变，也无法再次运行，它的每一个数字都需要一个日期、提供服务的公司名称、一项成本，以及一份存储下来的响应副本。

我们阅读协议，构建客户端，并运行三个编号实验。实验 1 问一台服务器一次能有用地容纳多少请求，实验 2 问该用哪个模型、以什么价格，实验 3 问同一请求是否返回同一回复。它们复用 :numref:`sec_lm_prompting` 的提示构建器、:numref:`sec_lm_scoring` 的答案提取器与 GSM8K 题目，以及 :numref:`sec_lm_eval_suites` 的配对比较。最后我们问：本章的哪些测量仍能通过 API 完成。

```{.python .input #api-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #api-imports-extra}
%%tab pytorch
import asyncio
import collections
import contextlib
import datetime
import gc
import hashlib
import heapq
import json
import os
import pandas as pd
import random
import re
import sys
import time
from scipy import stats
from transformers.cli.serving.chat_completion import (
    UNUSED_CHAT_COMPLETION_FIELDS)
```

## 聊天补全协议（The Chat-Completions Protocol）
:label:`subsec_lm_chat_protocol`

### 托管模型及其提供商（Hosted Models and Their Providers）

开放权重同时由许多公司托管，每一家都按词元出售访问。我们称这样的公司为*提供商*（provider）。*路由器*（router）是一种服务，它把一个地址和一个账户放在许多提供商之前，并把每个请求转发给其中一家。我们使用路由器 OpenRouter。提供商在价格上、以及在服务同一套权重时所采用的精度（precision）上各不相同，因此对每个模型我们*钉扎*（pin）一家提供商：对该模型的每一个请求都由同一家公司服务。

调用服务要花钱，而且服务不必两次都以同样方式作答。因此本页的输出是一次录制（recording）。我们在 2026 年 11 月 13 日把每个请求发送了一次并存储了响应，下面的单元格在不接触网络的情况下回放（replay）它们（:numref:`subsec_lm_api_client` 展示如何做到）。有了你自己的密钥，你可以做自己的录制。下一个单元格的大部分在配置那套机制，现在只有它的四个模型名称要紧。DeepSeek-V4.1-Flash 是代码和表格称为*旗舰*（flagship）的模型。Qwen3.8-27B 是一个小得多的开放权重模型。第三个 gpt-5-nano 是*闭源*（closed）模型：其权重未发布，并且它只出现在一项测试中。Qwen3-4B 是将在我们自己的 GPU 上、在一台服务器后面运行的模型。

```{.python .input #api-config}
%%tab pytorch
API_MODE = os.environ.get('D2L_API_MODE', 'replay')  # or record, live
assert API_MODE in ('replay', 'record', 'live'), API_MODE
if API_MODE != 'replay' and not os.environ.get('OPENROUTER_API_KEY'):
    print(f'D2L_API_MODE={API_MODE} needs OPENROUTER_API_KEY: replaying')
    API_MODE = 'replay'
COST_CAP_USD = 5.0  # for all paid calls of one recording
RECORD_DIR = os.path.join('..', 'data', 'lm-api', 'record')
D2L_API_LOG_DIR = os.environ.get(  # logs outside the repository
    'D2L_API_LOG_DIR', os.path.expanduser('~/.local/share/d2l/lm-api'))
FLAGSHIP = 'deepseek/deepseek-v4.1-flash-1017'  # a dated snapshot id
SECOND = 'qwen/qwen3.8-27b'
CLOSED = 'openai/gpt-5-nano'  # probe only; its outputs are never committed
PROVIDERS = {FLAGSHIP: 'novita', SECOND: 'parasail', CLOSED: 'openai'}
LISTED = [FLAGSHIP, SECOND, CLOSED]  # the router models of the listing
LOCAL = 'Qwen/Qwen3-4B'  # behind transformers serve on our GPU
LOCAL_MODEL = f'{LOCAL}@{d2l.HF_REVISIONS[LOCAL]}'  # requests name id@rev
LOCAL_LIVE = API_MODE != 'replay' and torch.cuda.is_available()
LOCAL_MODE = API_MODE if LOCAL_LIVE else 'replay'
API_SHA1 = {  # the committed caches (zips), recorded 2026-11-13
    'lm-api-listing-v1': '4916ce668be31ed37947dac80bc094a70ee75efc',
    'lm-api-fields-v2': '9a12dce5a344f3e746de0c915fa3d2f505ee0f71',
    'lm-api-probe-v2': 'e9aea3523b8ced2383500d3772bfb82893733354',
    'lm-api-sweep-v1': '63250dccbf90eae6143b5affe74ae25972f514b1',
    'lm-api-gsm8k-v1': '1fbb38c4cf5f65fb69da5ba3719cd850ba768dc6',
    'lm-api-determinism-v1': '448e39446d960dac298a5db3a4e6c0b95051683b',
    'lm-api-effort-v1': '7480d44c1bc2b6f8d2ac90aadf9f50689b569b9b'}
for key, sha1 in API_SHA1.items():
    if sha1 is not None:
        d2l.DATA_HUB[key] = (d2l.LM_DATA_URL + key + '.zip', sha1)
rec = d2l.APIRecording(API_MODE, RECORD_DIR, COST_CAP_USD, PROVIDERS)

def usd(api, r):  # cost of one response: the provider's, else the listing's
    cost = r.usage.get('cost')
    return d2l.api_cost(r.usage, api.price) if cost is None else cost

print(f'mode {API_MODE}, cost cap {COST_CAP_USD} USD, local server '
      f'{"live" if LOCAL_LIVE else "replayed"}')
```

该单元格报告它在回放。第一个请求之前有两张表，其中第一张回答一个问题：路由器对其提供商知道什么？它发布一份*清单*（listing），一张对一个模型的每一家提供商各有一行的表。一行给出上下文（context）长度、价格，以及提供商声称支持的请求字段，大多数行还给出所服务权重的精度。下一个单元格从录制期间取得的一份快照中，打印我们三家钉扎提供商的行。

```{.python .input #api-listing}
%%tab pytorch
WEIGHTS = {  # the open weights behind each model, at a pinned commit
    FLAGSHIP: ('deepseek-ai/DeepSeek-V4.1-Flash-1017',
               '1bae0e1088993b9b82de08f59de5be5a34e42170'),
    SECOND: ('Qwen/Qwen3.8-27B', '37561816e66b5b9153b1b64c10968c18c1e6f4a0'),
    LOCAL: (LOCAL, d2l.HF_REVISIONS[LOCAL])}
LISTING = rec.snapshot_listing(LISTED, WEIGHTS)  # taken when recording
rows = []
for m in LISTED:
    e = d2l.listing_endpoint(LISTING, m, PROVIDERS[m])
    price = d2l.price_from_listing(LISTING, m, PROVIDERS[m])
    rows.append({'model': m.split('/')[1], 'provider': e['tag'],
                 'context': e['context_length'], 'in': price.input,
                 'out': price.output, 'cached': price.cached_input,
                 **{f: f in e['supported_parameters'] for f in (
                     'seed', 'logprobs', 'reasoning')},
                 'json': 'structured_outputs' in e['supported_parameters']})
print(f'listing retrieved {LISTING["retrieved"]}; prices in USD per million '
      f'tokens')
print(pd.DataFrame(rows).to_string(index=False))
```

价格以每百万词元的美元计，一个生成词元的成本是一个提示词元的四到九倍。这个比率有一个我们从解码（decoding）中知道的原因：整个提示在一次并行步中通过模型，而每一个生成词元都需要它自己的一步。列 `cached` 是对请求开头那些重复先前请求开头的提示词元的低得多的价格。提供商保留了该前缀的键（key）和值（value），又是键值缓存（key–value cache），不必第二次计算它们。最后四列是主张，我们将检验它们。所有这些数字都带日期，因为清单会不经通知就改变。

提供商列中的后缀 `fp8` 说明两家钉扎提供商都以 8 位权重服务。对 Qwen3.8-27B，那是发布版精度的一半，发布版是 bf16。旗舰一开始就以低精度发布，其权重的一部分是 8 位，更大的一部分是 4 位。

为什么不像以前那样下载这些模型？下一个单元格把每个参数计数分别乘以 2 字节（bf16）、1 字节（fp8）和半字节（4 位），仿佛一个模型的全部权重都是同一种精度。它报告三者中能装进一块 24 GB 卡、以及装进配有八块 40 GB 或 80 GB GPU 的服务器的最高精度。

```{.python .input #api-weights-arith}
%%tab pytorch
PRECISIONS = (('bf16', 2), ('fp8', 1), ('4 bits', 0.5))  # bytes/weight

def best_fit(n, gb):  # the highest precision whose weights fit in gb
    return next((p for p, b in PRECISIONS if n * b <= gb * 1e9), 'none')

rows = []
for m in (FLAGSHIP, SECOND, LOCAL):
    n = LISTING['hf'][m]['params']
    rows.append({'weights': LISTING['hf'][m]['repo'].split('/')[1],
                 'params (B)': n / 1e9,
                 **{f'{p} (GB)': n * b / 1e9 for p, b in PRECISIONS},
                 '24GB card': best_fit(n, 24), '8x40GB': best_fit(n, 8 * 40),
                 '8x80GB': best_fit(n, 8 * 80)})
print(pd.DataFrame(rows).round(1).to_string(index=False))
```

在每个权重四位时，旗舰仍需要 382 GB，而其发布版——部分权重为八位——需要更多。只有配有八块 80 GB 卡的服务器能容纳它，而这还是在为键值缓存花掉一个字节之前。Qwen3.8-27B 则是另一回事。在四位时它会装进我们的 24 GB 卡，我们确实本可以自己运行它。我们仍然通过提供商调用它，因为实验 2 需要第二个托管模型、在第二家公司，以比较价格。Qwen3-4B 以 bf16 装进这块卡，这使它成为我们的本地模型。

### 请求与响应（Requests and Responses）

聊天补全请求是通过 HTTP `POST` 发送的一个 JSON 对象。本节的第一个请求读起来如下，除了两个只有路由器理解、我们稍后会谈到的字段。

```json
{"model": "deepseek/deepseek-v4.1-flash-1017",
 "messages": [{"role": "user",
               "content": "Carmen has $100, Samantha has $25 more ..."}],
 "temperature": 0,
 "seed": 0,
 "max_tokens": 512}
```

字段 `messages` 把对话保存为角色与内容的列表，也就是我们在 :numref:`sec_lm_prompting` 中传给聊天模板（chat template）的那种结构。这里由服务器应用模板，因此客户端永远看不到模型所读的词元。其余大多数数字段设定 :numref:`sec_decoding` 的采样器（sampler）。字段 `temperature` 和 `top_p` 塑造从中抽取一个词元的分布，`max_tokens` 限定回复的长度，`stop` 列出回复在何处结束的字符串，`seed` 请求一次可以重复的抽取。较新的服务器也以名称 `max_completion_tokens` 接受长度上限。

少数几个字段请求额外内容。`logprobs` 请求生成词元的对数概率（log-probabilities），`response_format` 请求遵循 JSON 模式的输出，`n` 请求对一个请求的若干条备选回复，`stream` 请求在生成过程中以称为块（chunk）的片段返回回复。

这个请求中的问题是我们 GSM8K 测试题的第一道，也就是我们在 :numref:`sec_lm_scoring` 中打过分的、答案为数字的小学文字题。下一个单元格创建的客户端可以花费录制费用上限的份额 `share`，并且它关闭一项称为推理（reasoning）的功能，我们马上会谈到。

```{.python .input #api-first-call}
%%tab pytorch
gsm_train = pd.read_parquet(d2l.download_keyed('gsm8k-train'))
gsm_test = pd.read_parquet(d2l.download_keyed('gsm8k-test'))
samples = pd.read_json(d2l.download_keyed('lm-gsm8k-samples-v1'),
                       lines=True)
# the 100 test problems of the scoring section, by its seeded rule
GSM_IDS = [int(i) for i in dict.fromkeys(samples.problem_id)]
assert GSM_IDS == list(np.random.default_rng(0).permutation(
    len(gsm_test))[:100])
flagship = rec.hosted(FLAGSHIP, rec.cache('lm-api-probe-v2', 'flagship'),
                      share=0.05, reasoning={'enabled': False})
question = [{'role': 'user', 'content': gsm_test.question[GSM_IDS[0]]}]
r = flagship.chat(question, temperature=0, seed=0, max_tokens=512)
print(r.text)
u = r.usage
print(f'finish {r.finish_reason}; {u["prompt_tokens"]} prompt and '
      f'{u["completion_tokens"]} completion tokens ({u["reasoning_tokens"]} '
      f'reasoning, {u["cached_tokens"]} cached)')
print(f'{r.t_total:.2f} s; served {r.model} by {r.provider}; '
      f'system_fingerprint {r.system_fingerprint}')
print(f'{u["cost"]:.6f} USD billed, {d2l.api_cost(u, flagship.price):.6f} '
      f'USD from the listing')
```

该单元格打印回复的文本，以及来自响应的几个数字，响应又是一个 JSON 对象。缩到我们所使用的字段，它读作

```json
{"model": "deepseek/deepseek-v4.1-flash-1017",
 "provider": "Novita",
 "choices": [{"finish_reason": "stop",
              "message": {"role": "assistant",
                          "content": "Let's break it down ..."}}],
 "usage": {"prompt_tokens": 36, "completion_tokens": 118,
           "cost": 0.000084}}
```

回复位于名为 `choices` 的列表中，除非请求用 `n` 要求更多，否则该列表只有一项。最重要的部分是 `usage` 块：36 个提示词元、118 个补全词元（completion tokens），以及——这是该路由器的一项添加——以美元计的成本。客户端无法自己核对这些计数。它永远看不到渲染后的提示，对闭源模型它也没有分词器（tokenizer）。有了开放模型已发布的分词器，我们可以数自己的词，但我们仍然不知道服务器在它们周围写了什么。因此 `usage` 块是所处理内容的唯一记录，也是账单的依据，这里不到百分之一美分。

其他字段很快就能说完。字段 `finish_reason` 说明生成为何结束：在序列结束词元处为 `stop`，在 `max_tokens` 处为 `length`。字段 `model` 点名服务该请求的模型，路由器则加上提供商。字段 `system_fingerprint` 本意是标识服务配置，而在我们录制的每一个响应里它都返回为空。答案 400 是正确的。

在 :numref:`sec_lm_scoring` 中，我们让 Qwen3 在回答之前思考，写在一个我们可以阅读和计数的思考块里。许多托管模型以同样方式*推理*（reason），而服务把那段文本当作输出：它按补全词元计费，并把它计入 `max_tokens`。这设下了一个陷阱。Qwen3.8-27B 除非被告知不要推理，否则就会推理。在我们的 100 道测试题中，我们给它发送参考解答最长的那一道，预算为 64 个词元，然后再发一次，关闭推理并把预算设为 1,024。

```{.python .input #api-reasoning-trap}
%%tab pytorch
second = rec.hosted(SECOND, rec.cache('lm-api-probe-v2', 'second'),
                    share=0.05)
LONGEST = sorted(GSM_IDS, key=lambda i: -len(gsm_test.answer[i]))
hard = [{'role': 'user', 'content': gsm_test.question[LONGEST[0]]}]
trap = second.chat(hard, temperature=0, seed=0, max_tokens=64)  # thinks
u = trap.usage
print(f'content {trap.text!r}, finish {trap.finish_reason}, '
      f'{len(trap.reasoning or "")} characters of reasoning')
print(f'usage: {u["prompt_tokens"]} prompt, {u["completion_tokens"]} '
      f'completion, {u["reasoning_tokens"]} reasoning tokens')
assert trap.text == '' and trap.finish_reason == 'length'
assert u['reasoning_tokens'] == u['completion_tokens'] == 64
answer = second.chat(hard, temperature=0, seed=0, max_tokens=1024,
                     extra_body={'reasoning': {'enabled': False}})
u, last = answer.usage, answer.text.strip().splitlines()[-1]
print(f'thinking off: last line {last!r} (reference '
      f'{d2l.extract_answer(gsm_test.answer[LONGEST[0]])}), '
      f'{u["completion_tokens"]} completion tokens, finish '
      f'{answer.finish_reason}')
assert not u['reasoning_tokens']
assert answer.finish_reason == 'stop', 'thinking off did not finish either'
```

第一条回复是空的。全部 64 个补全词元都是推理词元，预算在答案开始之前就用完了。响应确实返回了推理，在它自己的字段里有 258 个字符，但没有答案。一条以 `length` 结束、且推理词元数等于补全词元数的空回复，就是这种失败的特征。关闭推理后，模型写出 871 个词元，并以正确答案结束。

该单元格打印那条回复的最后一行，而不是提取出的答案，原因值得知道。回复用 `####` 作为其 Markdown 标题，而 :numref:`sec_lm_scoring` 的提取器取最后一个 `####` 之后的第一个数字，会返回 96,000，即最后一个这类标题下的一个数。提取器期望一种格式，而这个请求没有向模型展示任何格式。

本节的三个编号实验全部在关闭推理的情况下运行，以便每一实验臂（arm）都以同一模式作答，并且我们为之付费的每一个词元都是我们能读到的。每一个实验都断言没有响应包含推理。

会推理的服务通常还提供一个旋钮，在 OpenRouter 上是字段 `reasoning`，其 `effort` 为 `low`、`medium` 或 `high`。我们在旗舰上试它，用我们 100 道题中参考解答最长的五道。十五个请求通过 `d2l.chat_batch` 一起发出，这是 :numref:`subsec_lm_api_client` 展示的辅助函数，它前面的词 `await` 等到它们全部返回。

```{.python .input #api-effort}
%%tab pytorch
effort_api = rec.hosted(FLAGSHIP, rec.cache('lm-api-effort-v1', 'flagship'),
                        share=0.2)
EFFORTS = ('low', 'medium', 'high')
batch = [{'messages': [{'role': 'user', 'content': gsm_test.question[i]}],
          'temperature': 0, 'seed': 0, 'max_tokens': 16384,
          'extra_body': {'reasoning': {'effort': e}}}
         for e in EFFORTS for i in LONGEST[:5]]
results = await d2l.chat_batch(effort_api, batch, concurrency=15)
assert not any(isinstance(r, Exception) for r in results), results
effort = pd.DataFrame({
    'effort': [e for e in EFFORTS for _ in range(5)],
    'reasoning tokens': [r.usage['reasoning_tokens'] for r in results],
    'completion tokens': [r.usage['completion_tokens'] for r in results],
    'seconds': [r.t_total for r in results],
    'USD': [usd(effort_api, r) for r in results]})
medians = effort.groupby('effort', sort=False).median()
print('an anecdote: n = 5 problems per effort; medians')
print(medians.round({'reasoning tokens': 0, 'completion tokens': 0,
                     'seconds': 2, 'USD': 6}))
paired = effort['reasoning tokens'].to_numpy().reshape(3, 5)  # by problem
for e, t in zip(EFFORTS, paired):
    print(f'{e:6s} reasoning tokens per problem: {t.tolist()}')
for i, j in ((0, 1), (1, 2), (0, 2)):  # paired, problem by problem
    print(f'{EFFORTS[j]} above {EFFORTS[i]} on '
          f'{(paired[j] > paired[i]).sum()} of 5 problems')
```

旋钮是一项请求，模型决定如何对待它。在 `high` 时，旗舰在五道题的每一道上花费的推理词元都多于另外两种设置：中位数大约是一点五倍，成本比 `low` 高出近 40%。设置 `low` 与 `medium` 无法区分。它们的中位数相差几个词元，并且在五道题中的三道上 `low` 花费多于 `medium`。响应在每一种设置下都有相同的字段，只有 `usage` 中的词元计数显示旋钮做了什么。五道题当然只构成一则轶事，该单元格对准确率（accuracy）什么也没说。

### 端点及其字段（Endpoints and Their Fields）

提供商、路由器和本地服务器都接受该协议。服务器接受它的地址称为*端点*（endpoint）。路由器的端点是 `https://openrouter.ai/api/v1`，即其*基址*（base URL），客户端在其后追加路径：请求用 `/chat/completions`，端点所提供的模型列表用 `/models`。因此一个客户端类就能到达本节的每一个模型，要从一个端点转到另一个，它只改两个字符串：基址和模型名称。

我们的本地端点是 `transformers serve`，随 Transformers 库附带的服务器。我们以*连续批量*（continuous batching）启动它：服务器不等一个批量（batch）结束，而是在两个解码步之间把新请求接纳进正在运行的批量。它服务 Qwen3-4B，而不是先前各节所用的较新 Qwen3.5 家族的模型。Transformers 的连续批量没有缓存，用于 Qwen3.5 与其注意力（attention）层混合的循环层（:numref:`sec_lm_hf_models`），服务器会一次只运行这样一个模型的一个请求。服务模型的程序称为服务引擎（serving engine），:numref:`chap_lm_serving` 专门讨论它们。这里服务器只是一个待测量的对象。

有一个标志现在值得注意：`--cb-max-memory-percent 0.2` 把服务器的键值缓存至多给到这块卡空闲内存的五分之一。若放任不管，服务器会占用那块内存的大部分。五分之一给这块卡留下余地，并且它有一个我们还会再遇到的后果。服务器一次能解码的序列数，只能多到其缓存有空间容纳的程度，因此这项预算限定了实验 1 将测量的容量。

```{.python .input #api-local-start}
%%tab pytorch
NO_THINK_LOCAL = {'extra_body': {'chat_template_kwargs': {
    'enable_thinking': False}}}
STORY_LOCAL = [{'role': 'user', 'content': 'Write a long story.'}]
LOCAL_HTTP = None  # the local endpoint's HTTP client (None: real HTTP)
if LOCAL_LIVE:
    server = d2l.LocalChatServer([
        os.path.join(os.path.dirname(sys.executable), 'transformers'),
        'serve', LOCAL_MODEL, '--continuous-batching', '--dtype', 'bfloat16',
        '--model-timeout', '-1', '--cb-max-memory-percent', '0.2',
        '--host', '127.0.0.1', '--port', '{port}'])
    LOCAL_URL = server.start()
    warm = d2l.ChatAPI(LOCAL_URL, LOCAL_MODEL, mode='live',
                       default_params=NO_THINK_LOCAL)
    tic = time.monotonic()
    warm.chat([{'role': 'user', 'content': 'Hello'}], max_tokens=8)
    print(f'{LOCAL_URL}: ready after {server.load_time:.0f} s, warm-up '
          f'request {time.monotonic() - tic:.1f} s')
    r = warm.chat(STORY_LOCAL, max_tokens=256)  # one request alone
    print(f'{r.usage["completion_tokens"]} tokens in {r.t_total:.1f} s: '
          f'{r.usage["completion_tokens"] / r.t_total:.1f} tokens/s')
else:  # the request hash keeps the host only, so any port replays
    server, LOCAL_URL = None, 'http://127.0.0.1/v1'
    print(f'{LOCAL_URL}: replayed from the committed caches')

def local(cache, mode=LOCAL_MODE):
    """A client of the local server, thinking switched off."""
    return rec.add(d2l.ChatAPI(LOCAL_URL, LOCAL_MODEL, cache=cache, mode=mode,
                               http_client=LOCAL_HTTP,
                               default_params=NO_THINK_LOCAL))
```

在本页上服务器并不启动：它的响应像所有其他响应一样被录制了。

每个端点都接受请求，并不意味着每个端点都对它做同样的事。我们让路由器拒绝它能拒绝的：我们禁止回退到其他提供商，并设置 `require_parameters`，使得除非钉扎提供商列出请求中的每一个字段，否则请求失败。这仍然留下那种列出某个字段却忽略它的提供商。唯一的防御是按效果检验每一个字段。

下一个单元格写出两条这样的*检测规则*（detection rules）。若两个带随机种子（seed）7 的请求返回同一文本，而第三个带随机种子 8 的请求返回不同文本，则字段 `seed` 被遵守。这三个请求在端点接受温度（temperature）之处都以温度 1 采样，因为在温度 0 时什么也不抽取，随机种子没有可固定的东西。若一个从 1 数到 10 的请求返回 4 而不返回 5，则字段 `stop=['5']` 被遵守。库中的规则遵循同一模式。

```{.python .input #api-probe}
%%tab pytorch
STORY = [{'role': 'user', 'content':
          'Write a short paragraph about a lighthouse keeper.'}]
COUNT = [{'role': 'user', 'content':
          'Count from 1 to 10, separated by commas.'}]

def seed_honoured(a, b, c):  # STORY with seed 7 twice (replicas), then 8
    return a.text == b.text != c.text

def stop_honoured(a):  # COUNT with stop=['5']
    return '4' in a.text and '5' not in a.text

FIELDS_FILE = os.path.join(rec.folder('lm-api-fields-v2'),
                           'lm-api-fields.csv')
LOCAL_NAME = 'Qwen3-4B (local server)'
if API_MODE != 'replay':  # replay reads the committed table
    off, on = ({'reasoning': {'enabled': s}} for s in (False, True))
    local_off, local_on = ({'chat_template_kwargs': {'enable_thinking': s}}
                           for s in (False, True))
    closed = rec.hosted(CLOSED, os.path.join(D2L_API_LOG_DIR, 'scratch',
                                             'closed-probe.jsonl'),
                        share=0.05)
    endpoints = {  # client, body of every test, thinking on and off,
        # output budget, the id /v1/models should list
        'DeepSeek-V4.1-Flash (Novita)': (flagship, off, on, off, 64,
                                         FLAGSHIP),
        'Qwen3.8-27B (Parasail)': (second, off, on, off, 64, SECOND),
        'gpt-5-nano (OpenAI)': (closed, None, on, off, 2048,
                                CLOSED)}  # a closed model thinks by default
    if LOCAL_LIVE:
        endpoints[LOCAL_NAME] = (local(rec.cache('lm-api-probe-v2', 'local')),
                                 local_off, local_on, local_off, 64, LOCAL)
    await d2l.record_field_probe(
        FIELDS_FILE, endpoints, local_name=LOCAL_NAME, listing=LISTING,
        providers=PROVIDERS, story=STORY, count=COUNT,
        rules={'seed': seed_honoured, 'stop': stop_honoured})
```

裁决表每个端点一列，以模型命名：`flagship` 是 Novita 上的 DeepSeek-V4.1-Flash，`Qwen3.8-27B` 由 Parasail 服务，`gpt-5-nano` 由 OpenAI 服务，`local` 是我们自己的服务器。三种裁决填满大多数单元格。*已拒绝*（rejected）表示错误状态，*已忽略*（ignored）表示请求成功而规则失败，*已遵守*（honoured）表示规则成立。另外两种标记半答案：*部分*（partial），端点做了该字段所要求的一部分；以及*不一致*（inconsistent），响应自相矛盾。大多数行以它们发送的字段命名，其余的我们在遇到时再解释。

```{.python .input #api-probe-table}
%%tab pytorch
SHORT = {'DeepSeek-V4.1-Flash (Novita)': 'flagship',
         'Qwen3.8-27B (Parasail)': 'Qwen3.8-27B',
         'gpt-5-nano (OpenAI)': 'gpt-5-nano', LOCAL_NAME: 'local'}
SENT = {'seed': ['seed'], 'n=2': ['n'],  # the OpenAI fields each test sends
        'logprobs, top 5': ['logprobs', 'top_logprobs'], "stop=['5']":
        ['stop'], 'response_format': ['response_format'],
        'max_completion_tokens=16': ['max_completion_tokens'],
        'stream usage': ['stream_options']}
fields = pd.read_csv(FIELDS_FILE).replace({'endpoint': SHORT})
table = fields.pivot(index='field', columns='endpoint', values='status')
table = table.loc[fields.field.unique(), fields.endpoint.unique()]
table['serve declares unused'] = [
    ('yes' if set(SENT[f]) <= UNUSED_CHAT_COMPLETION_FIELDS else 'no')
    if f in SENT else '' for f in table.index]
print(table.to_string())
batching = fields[(fields.endpoint == 'local') &
                  (fields.field == '4 concurrent requests')].iloc[0]
LOCAL_BATCHES = batching.status != 'serialized'
print(f'local server: {batching.status} ({batching.evidence})')
```

先读 `seed` 行。三个托管端点都列出 `seed`，三者都没有对同一随机种子返回同一文本。该规则无法分辨提供商是丢掉了随机种子，还是把它施加到了一次请求到下一次请求会不同的 logit 上，而实验 3 将表明它们确实不同。对客户端来说，二者归结为同一件事。

旗舰的提供商列出对数概率，却只为回复的一部分返回了它们。没有端点为 `n=2` 返回两个选择。行 `prompt log-probabilities` 发送两个不在协议中、而某些服务器会添加的字段，没有端点用一条提示的对数概率回答它们。

现在沿列 `local` 往下读。我们自己的服务器是四者中最不配合的：它遵守随机种子和思考开关，却忽略 `stop`、`logprobs`、`response_format`、`n=2` 和词元上限。只要我们通过别人写的服务器与它们对话，权重在我们自己的卡上并无帮助。一个字段做什么，由作答的程序决定。

其余各行需要较少注意。行 `thinking switch` 打开和关闭推理，`stream usage` 要求流式回复以其 `usage` 块结束。行 `/v1/models` 要求端点列出其模型。它对本地服务器读作*已忽略*，该服务器从其 Hugging Face 缓存中的分支构建列表，而像我们这样在钉扎提交处下载的模型没有分支。服务器服务一个它并不列出的模型。最后一行一次发送四个请求。若其中最慢的一个所用时间不到单个请求的两倍，它读作*已组批*（batched）；若端点以状态 429、“请求过多”作答，它读作*已限流*（rate-limited）。三个端点把四个请求组了批。Qwen3.8-27B 的提供商以 429 作答，客户端重试直到每个请求都成功。

有两列装着第一次阅读可以跳过的细节。闭源模型那一列中的三次拒绝全部来自路由器。它拒绝 `logprobs` 和 `stop`，因为该模型的清单缺少这两个字段，而我们设置了 `require_parameters`；它拒绝关闭推理的开关，因为它把推理标记为对该模型是强制的。同一列中的*不一致*更奇怪。在 16 个补全词元的上限下，`usage` 块报告的推理词元多于补全词元。因此我们关于推理词元计入补全词元之内的陈述，仅限于我们实验的那些端点。

最后一列把本地服务器与它自己的源码相比较，源码保存一份服务器接受却不据以行动的请求字段列表。除两行外，服务器与该列表一致。它忽略 `stop`，而 `stop` 不在列表上；它遵守 `stream usage`，尽管 `stream_options` 在列表上，因为它把 `usage` 随每一条流的最后一块发出，无论是否被要求。源码中的声明是一项主张，就像清单中的一行。

像这样一张表是单独一天的快照，并且它很便宜。两个开放权重列合起来花费不到一美分。在任何依赖某个字段的实验之前，先做一张。

## 测量客户端（A Measuring Client）
:label:`subsec_lm_api_client`

### 记录、回放与成本（Records, Replays and Cost）

到目前为止的每一次调用都经过一个类 `d2l.ChatAPI`。它的管线在库里，承载想法的方法在这里展示。第一个想法是记录。来自服务的响应无法重新计算，因此客户端把每一个追加到文件，并在发送任何东西之前先到那里查找。查找键是请求的哈希，设计在于什么进入这个哈希。

每一个能改变响应的字段都必须在哈希里：主机、模型、消息、采样与格式字段，以及路由字段，因为不同的提供商就是不同的服务。若缺了一个，缓存就会对一个已改变的问题静默返回过期答案。任何秘密都不得进入哈希，这就排除了带 API 密钥的头部。密钥还有第二个理由留在外面：有了它，持有另一把密钥、或根本没有密钥的读者会错过每一个条目。哈希也不保存任何使响应保持不变的东西，例如是否流式传输的选择。

```{.python .input #api-request-hash}
%%tab pytorch
#@save
def request_hash(base_url, model, messages, params, replica=0):
    """sha256 of the canonical JSON (sorted keys, no whitespace, UTF-8) of
    what can change a response: the endpoint's hostname, the model, the
    messages, the merged parameters (None values dropped) without the
    transport fields stream, stream_options, timeout and extra_headers, and
    the client-side replica number."""
    from urllib.parse import urlsplit  # not in the d2l library preamble
    transport = ('stream', 'stream_options', 'timeout', 'extra_headers')
    params = d2l._chat_merge(params, {})  # drops None values at every level
    params = {k: v for k, v in params.items() if k not in transport}
    key = {'host': urlsplit(base_url).hostname, 'model': model,
           'messages': messages, 'params': params, 'replica': replica}
    blob = json.dumps(key, sort_keys=True, separators=(',', ':'),
                      ensure_ascii=False)
    return hashlib.sha256(blob.encode('utf-8')).hexdigest()
```

键的一部分只存在于客户端，即数字 `replica`。没有它，两个相同的请求会共享一个缓存条目，而我们很快就会想要一个问题的二十个答案。下一个单元格中的五种变化，哪些应当改变哈希？

```{.python .input #api-hash-demo}
%%tab pytorch
url = 'https://openrouter.ai/api/v1'
model = 'deepseek/deepseek-v4.1-flash-1017'
messages = [{'role': 'user', 'content': 'What is 17 * 23?'}]
pin = {'only': ['novita'], 'allow_fallbacks': False,
       'require_parameters': True}
params = {'temperature': 0, 'seed': 0, 'max_tokens': 64,
          'extra_body': {'provider': pin}}
variants = {
    'request': (url, params, 0),
    'stream=True': (url, {**params, 'stream': True}, 0),
    'another API key': (url, {**params, 'extra_headers': {
        'Authorization': 'Bearer another-key'}}, 0),
    'replica=1': (url, params, 1),
    'seed=1': (url, {**params, 'seed': 1}, 0),
    'provider parasail': (url, {**params, 'extra_body': {
        'provider': {**pin, 'only': ['parasail']}}}, 0)}
for name, (u, p, replica) in variants.items():
    print(f'{name:18s}', request_hash(u, model, messages, p, replica)[:12])
```

流式传输和另一把 API 密钥使哈希保持不变。副本编号、随机种子和提供商各自改变它。

客户端以三种模式之一使用缓存。在模式 `replay` 中，未命中会引发错误，因此回放的页面永远无法到达网络。模式 `record` 只发送缺失的内容，模式 `live` 总是发送。一次回放返回从服务录下的一次抽取。它使本页可复现，并且它并不使服务变成确定性的，我们将会看到。

第二个想法是成本是对 `usage` 的算术。提供商按词元以至多三种费率收费，单位是每百万词元的美元：提示词元为 $r_\textrm{in}$，补全词元为 $r_\textrm{out}$，以及对仍留在其来自先前请求的*提示缓存*（prompt cache）中的前缀提示词元的较低费率 $r_\textrm{cache}$。一个有 $n_\textrm{in}$ 个提示词元、其中 $n_\textrm{cache}$ 个被缓存、以及 $n_\textrm{out}$ 个补全词元的响应，花费

$$
\frac{(n_\textrm{in} - n_\textrm{cache})\, r_\textrm{in}
+ n_\textrm{cache}\, r_\textrm{cache}
+ n_\textrm{out}\, r_\textrm{out}}{10^6}
$$
:eqlabel:`eq_lm_api_cost`

美元。推理词元不需要自己的项，因为它们是 $n_\textrm{out}$ 的一部分。对本节的第一个响应，36 个提示词元、其中没有被缓存的、以及 118 个补全词元，Novita 每百万词元 0.165 和 0.66 美元的费率给出 0.000084 美元，即路由器所计的金额。

```{.python .input #api-price}
%%tab pytorch
#@save
PricePoint = collections.namedtuple(  # USD per `per` tokens
    'PricePoint', ['input', 'output', 'cached_input', 'per'],
    defaults=(None, 1_000_000))

#@save
def api_cost(usage, price):
    """Cost in USD of one response, ((p - c) input + c cached_input +
    o output) / per, with p prompt, c cached and o completion tokens from
    usage (reasoning tokens are inside o). cached_input None means no
    discount; missing cached tokens count as 0; missing prompt or
    completion tokens raise ValueError."""
    p, o = usage.get('prompt_tokens'), usage.get('completion_tokens')
    if p is None or o is None:
        raise ValueError(f'usage lacks prompt or completion tokens: {usage}')
    c = usage.get('cached_tokens') or 0
    cached = price.input if price.cached_input is None else price.cached_input
    return ((p - c) * price.input + c * cached + o * price.output) / price.per
```

整数更容易用手核对。在同样的费率下，一个有 1,000 个提示词元和 300 个补全词元的响应应当花费 $0.000165 + 0.000198 = 0.000363$ 美元。下一个单元格核对此事。然后它询问清单：第二家提供商，即 DeepSeek 自己，在某个星期四 UTC 的 02:00 和 12:00 对同一模型收取多少。

```{.python .input #api-cost-example}
%%tab pytorch
novita = d2l.price_from_listing(LISTING, FLAGSHIP, 'novita')
print(f'Novita, USD per million tokens: {novita.input} in, {novita.output} '
      f'out, {novita.cached_input} cached in')
usage = {'prompt_tokens': 1000, 'completion_tokens': 300}
cost = d2l.api_cost(usage, novita)
assert abs(cost - (1000 * novita.input + 300 * novita.output) / 1e6) < 1e-15
print(f'1,000 prompt and 300 completion tokens: {cost:.6f} USD')
assert f'{cost:.6f}' == '0.000363', 'the text quotes 0.000363 USD: update it'
for hour in (2, 12):  # a Thursday, inside and outside a peak window
    when = datetime.datetime(2026, 11, 12, hour, tzinfo=datetime.timezone.utc)
    price = d2l.price_from_listing(LISTING, FLAGSHIP, 'deepseek', when=when)
    print(f'DeepSeek at {when:%a %H:%M} UTC: {price.input:.3f} in, '
          f'{price.output:.3f} out')
```

在 UTC 凌晨两点，DeepSeek 自己的端点列出其正午价格的两倍。那个时刻是北京时间上午十点，清单为中国工作日的工作时段把价格加倍。因此一项成本既需要请求的日期，也需要请求的时刻。

由于请求的成本可以在发送之前被界定，客户端还强制执行预算。在每一次实时调用之前，它预留最坏情形：请求的每个字节一个提示词元，加上 `max_tokens` 个补全词元；当预留会越过上限时，它拒绝发送。

### 重试与全抖动退避（Retries and Full-Jitter Backoff）

服务会以本地模型不会的方式失败。连接断开，请求超时，繁忙的提供商以状态 429 作答，有时还带一个说明要等多久的头部 `Retry-After`。客户端应当重试这些失败，但不应当重试格式错误的请求或坏密钥（状态 400 和 401），它们会永远失败。它应当等多久？

标准答案是*指数退避*（exponential backoff）：在从 0 计数的失败尝试 $a$ 之后，等待时间 $d_a = \min(d_{\max}, b\,2^a)$，其中有基数 $b$ 和上限 $d_{\max}$。每一次失败都使等待加倍。但考虑许多在同一时刻失败的客户端。若它们每一个都等待 $d_a$，它们会一起返回并再次一起失败。*全抖动*（full jitter）:cite:`Brooker.2015` 打破这种同步：每个客户端睡眠一段从 $[0, d_a]$ 均匀抽取的时间。

```{.python .input #api-backoff}
%%tab pytorch
#@save
def backoff_delay(attempt, base=1.0, cap=60.0, rng=None, retry_after=None):
    """Full-jitter sleep after failed attempt `attempt` (0, 1, ...): uniform
    on [0, min(cap, base 2^attempt)], and at least the server's
    Retry-After."""
    rng = rng or random
    return max(retry_after or 0, rng.uniform(0, min(cap, base * 2**attempt)))
```

从 $[0, d_a]$ 的均匀抽取均值为 $d_a/2$。假定每次尝试以概率 $p$ 独立失败。这是计算的大胆假设，因为刚刚拒绝过一个请求的提供商很可能也会拒绝下一个，我们很快会丢掉它。客户端仅当尝试 $0, \ldots, a$ 全部失败时才在尝试 $a$ 之后睡眠，其概率为 $p^{a+1}$。在至多 $K$ 次重试下，期望总睡眠因此是

$$
\mathbb{E}[S] = \sum_{a=0}^{K-1} p^{a+1}\, \frac{d_a}{2}.
$$
:eqlabel:`eq_lm_backoff_wait`

取 $b = 1$ s 和 $d_{\max} = 60$ s。连续失败六次的客户端平均睡眠 $(1 + 2 + 4 + 8 + 16 + 32)/2 = 31.5$ s，而无抖动时为 63 s。在 $p = 0.3$ 和 $K = 6$ 时，各项是 $0.15, 0.09, 0.054, \ldots$，每一项是前一项的 0.6 倍，它们的和为 0.3575 s。用话说：即使十次尝试中有三次失败，重试平均也只让一个请求花费大约三分之一秒。只要失败是例外，退避就很便宜。

方法 `achat` 把各部分按顺序放好：缓存查找、成本预留，然后是重试循环。它是一个 `async` 函数，本书中的第一个。Python 在每一个 `await` 处挂起这样的函数，这里是在它睡眠或等待网络时，并在此期间运行其他待处理的调用，全部在一个线程里。这就是单个笔记本（notebook）单元格如何让几十个请求保持在途。调用者在调用前写 `await` 以等待其结果，笔记本单元格可以直接这样做。

```{.python .input #api-achat}
%%tab pytorch
@d2l.add_to_class(d2l.ChatAPI)  #@save
async def achat(self, messages, *, replica=0, stream=False, **params):
    """One chat completion as a d2l.ChatResult. The cache answers first when
    the mode allows; a live call reserves its worst-case cost, retries
    connection errors, timeouts, 408, 429 and 5xx responses and error
    events inside a stream with full-jitter backoff (Retry-After as a
    floor), and raises at once on any other status."""
    import asyncio  # not in the d2l library preamble
    params = d2l._chat_merge(self.default_params, params)
    h = d2l.request_hash(self.base_url, self.model, messages, params, replica)
    self._stats['calls'] += 1
    hit = self._lookup(h, messages)  # raises ReplayMiss in replay mode
    if hit is not None:
        return hit
    reserved = self._reserve(messages, params)  # raises CostCapExceeded
    t_send, n_retries, n_429 = time.monotonic(), 0, 0
    created = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    try:
        for attempt in range(self.max_retries + 1):
            try:
                out = await self._send(messages, params, stream, h, replica,
                                       attempt)
                break
            except Exception as e:
                retry, status, retry_after = self._retry_info(e)
                n_429 += status == 429
                if not retry or attempt == self.max_retries:
                    e.n_retries, e.n_429 = n_retries, n_429
                    raise
                n_retries += 1
                await asyncio.sleep(d2l.backoff_delay(
                    attempt, self.backoff_base, self.backoff_cap, self.rng,
                    retry_after))
    except BaseException:
        self._settle(reserved, 0.0)
        raise
    return self._record(h, messages, params, replica, out, t_send, created,
                        n_retries, n_429, reserved)
```

该循环把 `Retry-After` 头部当作抖动睡眠之下的下限，并且它自己计数每一个 429。这需要一项预防。客户端通过 OpenAI Python 包发送其请求，该包默认会自行重试两次，从而把那些失败藏起来不让我们看见，因此它的重试被关掉。

函数 `chat_batch` 发送一份请求列表，并限定有多少在途，它按请求的顺序返回结果。它的几行是全部三个实验的机制。信号量持有 `concurrency` 个许可。请求在发送前取走一个，并在其响应到达时归还，就在那一刻下一个请求开始。对 `asyncio.gather` 的调用启动全部请求，并等到最后一个返回。

```{.python .input #api-chat-batch}
%%tab pytorch
#@save
async def chat_batch(api, requests, *, concurrency=8):
    """Send requests (dicts with 'messages', optionally 'replica' and request
    parameters) through api with at most `concurrency` in flight; results
    come in input order, a failed request as its exception. A replay miss
    or a capped call is not a result: once every request has finished (the
    paid ones are cached), the first d2l.ReplayMiss or d2l.CostCapExceeded
    is raised, with the whole list as its `results` attribute."""
    import asyncio  # not in the d2l library preamble
    semaphore = asyncio.Semaphore(concurrency)
    async def one(request):
        async with semaphore:
            try:
                request = dict(request)
                return await api.achat(request.pop('messages'), **request)
            except Exception as e:
                return e
    results = await asyncio.gather(*(one(r) for r in requests))
    for r in results:
        if isinstance(r, (d2l.ReplayMiss, d2l.CostCapExceeded)):
            r.results = results
            raise r
    return results
```

我们在 `d2l.FakeChatServer` 上检验重试循环，它是笔记本进程内部的替身，在固定的服务时间之后作答，一次服务给定数量的请求。这里它被写成先两次回答 429 再成功，然后回答 401。

```{.python .input #api-retry-mock}
%%tab pytorch
hello = [{'role': 'user', 'content': 'Hello'}]
fake = d2l.FakeChatServer(0.01, 1, script=[429, 429, 200])
api = d2l.ChatAPI('http://fake.local/v1', 'fake-model', mode='live',
                  http_client=fake.transport())
r = api.chat(hello, max_tokens=8)
print(f'attempts {fake.n_requests}, 429s {r.n_429}, retries {r.n_retries}')
assert (fake.n_requests, r.n_429, r.n_retries) == (3, 2, 2)
fake = d2l.FakeChatServer(0.01, 1, script=[401])
api = d2l.ChatAPI('http://fake.local/v1', 'fake-model', mode='live',
                  http_client=fake.transport())
try:
    api.chat(hello, max_tokens=8)
except Exception as e:
    error = e
else:
    raise AssertionError('the 401 was not raised')
print(f'{type(error).__name__} after {fake.n_requests} attempt')
assert getattr(error, 'status_code', None) == 401 and fake.n_requests == 1
```

第一个请求需要三次尝试，客户端计数了两个 429。第二个在一次尝试之后引发其错误。接下来我们用 200,000 个模拟客户端核对 :eqref:`eq_lm_backoff_wait`。

```{.python .input #api-backoff-check}
%%tab pytorch
p, K, rng = 0.3, 6, random.Random(0)
def total_sleep():
    sleep = 0.0
    for a in range(K):
        if rng.random() >= p:
            break
        sleep += d2l.backoff_delay(a, 1.0, 60.0, rng)
    return sleep
draws = np.array([total_sleep() for _ in range(200_000)])
formula = sum(p**(a + 1) * min(60, 2**a) / 2 for a in range(K))
print(f'E[S] = {formula:.4f} s; simulated {draws.mean():.4f} '
      f'+- {3 * draws.std() / np.sqrt(len(draws)):.4f} s (3 sigma)')
```

模拟与公式一致。抖动把平均睡眠减半，这是受欢迎的，但这不是它存在的原因。原因只在许多客户端一起失败时才显现。那时它们的失败绝非独立，因此我们离开公式并做模拟。在最后一次模拟中，64 个客户端在同一瞬间向一台服务器发送，该服务器在任意一秒窗口内接纳十个请求并拒绝其余，一次用固定等待 $d_a$，一次用全抖动。

```{.python .input #api-retry-storm}
%%tab pytorch
def retry_storm(n=64, rate=10, jitter=True, seed=0):
    """Simulated time: n clients send at t = 0 to a server that admits at
    most `rate` requests in any one-second window and rejects the rest; a
    rejected client sleeps and retries. Returns attempts and finish time."""
    rng, admitted = random.Random(seed), collections.deque()
    events, attempts, t_done = [(0.0, i, 0) for i in range(n)], 0, 0.0
    while events:
        t, i, a = heapq.heappop(events)
        attempts += 1
        while admitted and admitted[0] <= t - 1:
            admitted.popleft()
        if len(admitted) < rate:
            admitted.append(t)
            t_done = max(t_done, t)
        else:
            d = d2l.backoff_delay(a, rng=rng) if jitter else min(60, 2**a)
            heapq.heappush(events, (t + d, i, a + 1))
    return attempts, t_done

storms = {jitter: np.array([retry_storm(jitter=jitter, seed=k)
                            for k in range(200)]) for jitter in (False, True)}
print('over 200 seeds: median (min to max)')
for jitter, name in ((False, 'no jitter:  '), (True, 'full jitter:')):
    (a_lo, t_lo), (a_mid, t_mid), (a_hi, t_hi) = np.percentile(
        storms[jitter], [0, 50, 100], axis=0)
    print(f'{name} all done at {t_mid:.1f} s ({t_lo:.1f} to {t_hi:.1f}), '
          f'{a_mid:.0f} attempts ({a_lo:.0f} to {a_hi:.0f})')
fewer = (storms[True][:, 0] < storms[False][:, 0]).sum()
print(f'full jitter makes fewer attempts on {fewer} of 200 seeds')
```

没有抖动时，客户端齐步返回。每一波让其中十个通过，最后四个在 63 s 之后完成，即上面六次等待之和。有全抖动时，在中位运行中全部客户端大约 15 s 后完成，在 200 次中最慢的一次大约半分钟后完成。尝试次数几乎没有差别：抖动大约节省 238 次中的十次，几乎在每一个随机种子上都如此。抖动改变的是重试何时到达：它们散布在区间上，找到同步客户端留下的空窗口。

## 并发与吞吐（Concurrency and Throughput）
:label:`subsec_lm_api_concurrency`

### 闭环的 Little 定律（Little's Law for a Closed Loop）

客户端应当保持多少请求在途？一次一个会浪费一台会组批的服务器，一次一千个则会得到一串 429。答案建立在 1961 年的一项结果上。*Little 定律*（Little's law）:cite:`Little.1961` 把任何处于稳态的系统的三个平均量联系起来：内部的请求数 $L$、请求通过的速率 $X$，以及一个请求在内部花费的时间 $W$。它说

$$L = X W.$$

一家每分钟服务两位顾客、每位停留五分钟的商店，平均容纳十位顾客。该定律对请求如何到达、或每一个花费多久，不作任何假定。

我们的客户端运行一个*闭环*（closed loop）：它保持 $c$ 个请求在途，并在一个返回的瞬间发送一个新的，这正是 `chat_batch` 在 `concurrency=c` 时所做的。于是 $L = c$ 不是被测量而是被设定，该定律把我们确实测量的两个量连在一起：以每秒请求计的吞吐（throughput）$X$，以及以秒计的延迟（latency）$W$：$XW = c$。服务器有两种状态。负载轻时，它以空载延迟 $W_0$ 回答每个请求，因此 $X = c/W_0$ 与 $c$ 成比例增长。但服务器也有容量 $X_{\max}$，一旦吞吐达到它，该定律就不给延迟留下选择：$W = c/X_{\max}$。合起来，

$$
X(c) = \min\left(\frac{c}{W_0},\, X_{\max}\right), \qquad
W(c) = \max\left(W_0,\, \frac{c}{X_{\max}}\right).
$$
:eqlabel:`eq_lm_littles_law`

两种状态在*拐点*（knee）$c^* = X_{\max} W_0$ 相遇。在拐点之下，更多并发（concurrency）在相同延迟下给出更多吞吐。超出它，更多并发只给出更多延迟。在 $W_0 = 2$ s 和 $X_{\max} = 8$ 每秒请求时，拐点位于 $c^* = 16$。保持 32 个请求在途的客户端收到同样的每秒 8 个答案，并为每一个等待 4 s。

为测量 $X$ 和 $W$，我们避开一次运行的两端：全部 $c$ 个请求一起开始之处，以及循环排空之处。函数 `closed_loop_stats` 只用*稳态窗口*（steady window），从 $N$ 次完成中的第 $c$ 次到第 $(N - c)$ 次。对流式回复，它还报告*首词元时间*（time to first token），即发送请求与收到其回复第一个词元之间的延迟。

另外两个数字检验的是测量而不是服务器。第一次阅读可以信任它们，因为在我们全部运行中二者都接近 1。第一个 `little` 是比率 $XW/c$。我们设定 $L = c$，该定律总是成立，因此只有我们的测量方式能使这个比率离开 1。窗口可能太短而不处于稳态。或者延迟变化如此之大，以至于完全落在窗口内的请求——$W$ 所平均的唯一那些——是短的那些，比率落到 1 以下。第二个数字 `sustained` 是在途请求的平均数除以 $c$。当循环的槽位空着时它落到 1 以下，因为某个请求失败了，或客户端发送下一个时太慢。先检查二者都接近 1，然后再读 $X$ 和 $W$。

```{.python .input #api-closed-loop}
%%tab pytorch
#@save
def closed_loop_stats(results, c):
    """Throughput and latency of a closed loop that kept c requests in
    flight; exceptions count as n_failed. The steady window runs from the
    c-th to the (N - c)-th of the N completions. X is the completions per
    second inside it (X_tokens their completion tokens), W the mean latency
    and ttft_mean the mean time to first token of the requests wholly inside
    it, and Lbar the mean number in flight; little = X W / c, sustained =
    Lbar / c. ttft_p50 and ttft_p90 are over all N."""
    d2l.check_closed_loop(results, c)  # one loop of c, from one run
    ok = [r for r in results if not isinstance(r, BaseException)]
    N = len(ok)
    if N <= 2 * c:
        raise ValueError(f'{N} results at c = {c}; need more than 2c')
    s = np.array([r.t_send for r in ok])
    f = s + np.array([r.t_total for r in ok])
    t_a, t_b = np.sort(f)[[c - 1, N - c - 1]]
    window = t_b - t_a
    if window <= 0:
        raise ValueError('the steady window is empty')
    done = (f > t_a) & (f <= t_b)  # completions inside the window
    inside = (s >= t_a) & (f <= t_b)  # requests wholly inside it
    tokens = [r.usage.get('completion_tokens') for r, d in zip(ok, done) if d]
    X = done.sum() / window
    W = (f - s)[inside].mean() if inside.any() else float('nan')
    Lbar = np.clip(np.minimum(f, t_b) - np.maximum(s, t_a), 0, None).sum()
    # the first token: the first content when the reasoning is only
    # whitespace (the empty think block of a server with thinking off)
    firsts = [r.t_first if (r.reasoning or '').strip() or (
        r.t_first_content is None) else r.t_first_content for r in ok]
    ttft = [None if t is None else t - r.t_send for r, t in zip(ok, firsts)]
    known = [t for t in ttft if t is not None]
    p50, p90 = (map(float, np.percentile(known, [50, 90])) if known
                else (None, None))
    steady = [t for t, i in zip(ttft, inside) if i and t is not None]
    X_tokens = None if None in tokens else float(sum(tokens) / window)
    return {'X': float(X), 'X_tokens': X_tokens,
            'W': float(W), 'Lbar': float(Lbar / window),
            'little': float(X * W / c), 'sustained': float(Lbar / window / c),
            'ttft_p50': p50, 'ttft_p90': p90,
            'ttft_mean': float(np.mean(steady)) if steady else None,
            'n_429': sum(getattr(r, 'n_429', 0) or 0 for r in results),
            'n_retries': sum(getattr(r, 'n_retries', 0) or 0 for r in results),
            'n_failed': len(results) - N, 'window': float(window),
            'n_window': int(done.sum())}
```

我们先把仪器对准一台我们知道答案的服务器。假服务器每个请求花费 0.1 s，一次服务 8 个，因此 $X_{\max} = 80$ 每秒请求，且 $c^* = 8$。在至多 8 个请求在途时，吞吐应当大约是每秒 $10c$。在 16 和 32 时它应当停在 80，而延迟加倍到 0.2 s，再加倍到 0.4 s。

```{.python .input #api-littles-fake}
%%tab pytorch
service_time, capacity = 0.1, 8  # X_max = 80 requests per second
api = d2l.ChatAPI('http://fake.local/v1', 'fake-model', mode='live',
                  http_client=d2l.FakeChatServer(service_time,
                                                 capacity).transport())
rows = []
gc.collect()
gc.freeze()  # no collector pauses inside the timed requests
for c in (1, 2, 4, 8, 16, 32):
    batch = [{'messages': [{'role': 'user', 'content': f'question {i}'}],
              'max_tokens': 16} for i in range(8 * c)]
    stats_c = closed_loop_stats(await chat_batch(api, batch,
                                                 concurrency=c), c)
    rows.append({'c': c, 'X': stats_c['X'], 'W': stats_c['W'],
                 'little': stats_c['little'],
                 'sustained': stats_c['sustained']})
table = pd.DataFrame(rows)
W_0 = table['W'][0]  # as the client sees it: service time plus its own work
table['formula X'] = np.minimum(table['c'] / W_0, capacity / service_time)
gc.unfreeze()
assert (abs(table['X'] / table['formula X'] - 1) < 0.05).all(), table
assert (abs(table[['little', 'sustained']] - 1) < 0.02).all().all(), table
table.round(3)
```

测得的吞吐在每一个水平上跟随 :eqref:`eq_lm_littles_law`，两个比率都保持在 1 的 2% 以内，正如该单元格所断言。仪器有效。

### 本地服务器的拐点（The Knee of a Local Server）

实验 1 对我们自己服务器上的 Qwen3-4B 运行闭环，那里拐点必须存在，并且请求不花钱。每个请求问一道 GSM8K 训练题，流式返回回复，并在 64 个词元后停止。我们以 2 的幂把 $c$ 从 1 扫到 128，每个水平 $8c$ 个请求，做两次并以打乱的顺序，使得服务器的漂移不能冒充 $c$ 的效应。一个辅助单元格定义循环的一个水平以及打印出的表。

```{.python .input #api-sweep-helpers}
%%tab pytorch
async def closed_loop(api, c, first, **params):
    """One level of a closed loop: 8c distinct GSM8K train questions from
    index `first` on, c in flight; closed_loop_stats of the results."""
    batch = [{'messages': [{'role': 'user', 'content': q}], **params}
             for q in gsm_train.question.iloc[first:first + 8 * c]]
    results = await chat_batch(api, batch, concurrency=c)
    failed = [r for r in results if isinstance(r, Exception)]
    assert not failed, (  # a failure is not cached: replay would miss it
        f'c = {c}: {len(failed)} failed, first {failed[0]!r:.100}; delete '
        f'{api.cache_path} and record the arm again')
    assert not any(d2l.chat_thinks(r) for r in results), f'c = {c}: thinking'
    return {'c': c, **closed_loop_stats(results, c)}

def check_little(table, little, sustained):
    for _, row in table.iterrows():
        assert abs(row.little - 1) < little and abs(row.sustained - 1) < (
            sustained), (f'c = {row.c}: little {row.little:.3f}, sustained '
                         f'{row.sustained:.3f}, {row.n_retries} retries, '
                         f'{row.n_window} completions in the window')

def show(table):
    """Print a sweep: X in requests/s, X_tokens in tokens/s, times in s, and
    'in decode' = X (W - ttft_mean), Little's law for the decode stage."""
    table = table.assign(decode=table.X * (table.W - table.ttft_mean))
    columns = [k for k in ('pass', 'c', 'X', 'X_tokens', 'W', 'ttft_p50',
                           'ttft_p90', 'decode', 'little', 'sustained')
               if k in table]
    counts = ['n_429', 'n_retries', 'n_failed']
    if table[counts].to_numpy().any():
        columns += counts
    print(table[columns].rename(columns={'decode': 'in decode'}).to_string(
        index=False, formatters={'X': '{:.2f}'.format,
                                 'X_tokens': '{:.0f}'.format,
                                 'in decode': '{:.1f}'.format},
        float_format='{:.3f}'.format))
    if not table[counts].to_numpy().any():
        print('no 429s, retries or failed requests at any level')
```

除 $X$ 和 $W$ 外，该表还给出以每秒补全词元计的吞吐（`X_tokens`），以及首词元时间的中位数和第 90 百分位数。列 `in decode` 第二次应用 Little 定律，针对服务器的一部分。请求先等待其第一个词元，然后解码。请求以速率 $X$ 进入解码阶段，并在其中停留 $W$ 减去首词元时间，因此二者的乘积是同时在解码的请求的平均数。表很大。一次读一遍：先沿各水平往下跟随 `X_tokens`，然后 `W`，然后三列 `ttft_p50`、`ttft_p90` 和 `in decode`。

```{.python .input #api-sweep-local}
%%tab pytorch
# 64 tokens keep the recording near its 30-minute target
SWEEP = {'max_tokens': 64, 'temperature': 0, 'stream': True}
LEVELS = [1, 2, 4, 8, 16, 32, 64, 128] if LOCAL_BATCHES else [1, 2, 4, 8]
sweep_api = local(rec.cache('lm-api-sweep-v1', 'local'))
rng, order = random.Random(0), []
for p in (1, 2):
    levels = list(LEVELS)
    rng.shuffle(levels)
    order += [(p, c) for c in levels]
first, rows = 4, []  # train items 4, 5, ... in execution order
for p, c in order:
    rows.append({'pass': p, **await closed_loop(sweep_api, c, first,
                                                 **SWEEP)})
    first += 8 * c
sweep = pd.DataFrame(rows).sort_values(['pass', 'c'], ignore_index=True)
check_little(sweep, 0.05, 0.03)
show(sweep)
```

单独一个请求为其 64 个词元大约花费 2.7 s，即每秒 24 个词元。在至多 16 个请求在途时，吞吐几乎随 $c$ 的每一次加倍而加倍，而延迟缓慢升到大约 3.1 s。在 32 与 64 之间曲线弯曲。在 128 时服务器交付的并不多于 64 时，大约每秒 12 个请求或 750 到 800 个词元，延迟则是两倍。两遍紧密一致，两个检验比率都保持在 1 的几个百分点以内。比率 `little` 在 $c = 128$ 时落到 1 以下最远，那里完全装进窗口的请求是较快的那些。

列 `ttft_p50`、`ttft_p90` 和 `in decode` 显示服务器内部发生了什么。在 $c = 32$ 时大约 28 个请求同时在解码，十个里有九个在大约半秒内收到第一个词元：服务器在每个请求到达时就接纳它。在 64 时大约 46 个在解码，最慢的十分之一请求等待超过 3.5 s 才得到第一个词元。在 128 时在解码的并不多于 64 时，而现在中位请求在其回复开始之前几乎等待 8 s。服务器大约把 45 条序列接纳进其批量，并把其余的排队。

这是接纳的限度，它属于我们启动时的那台服务器，而不属于 GPU。按 Transformers 源码中的定尺规则，我们这块卡空闲内存的五分之一相当于少于 50 个 256 词元的块的缓存，而我们的每个短请求占用一个块。GPU 本身本可以接纳更多。用 `in decode` 除以 $X$ 得到一条序列在解码上花费的时间：在 64 个请求在途时，它大约在 3.7 s 内收到其 64 个词元，而单独时为 2.6 s。46 的批量使每条序列变慢不到一半，因此在缓存满时组批尚未停止带来帮助。

剩下的是拟合 :eqref:`eq_lm_littles_law` 的两个参数。对每一遍，我们取 $W_0$ 为 $c = 1$ 时的延迟，取 $X_{\max}$ 为观察到的最大吞吐。作为一项不依赖该模型的检验，我们还计算*效率*（efficiency）$E(c) = X W_0 / c$，即水平 $c$ 所达到的线性加速的份额。我们说一个水平已过拐点，若从该水平起 $E$ 保持低于 0.7，并且仅当两遍把它放在同一水平时我们才声称有拐点。阈值是一种约定。在 :eqref:`eq_lm_littles_law` 的模型中，效率是 $\min(1, c^*/c)$，因此低于 0.7 的值意味着一个超过拐点 1.4 倍的水平。

```{.python .input #api-sweep-fit}
%%tab pytorch
def fit(table):
    """W_0, X_max, c* and the knee: the smallest level from which on the
    efficiency X W_0 / c stays below 0.7."""
    table = table.sort_values('c')
    W_0, X_max = table.W[table.c == 1].median(), table.X.max()
    E = (table.X * W_0 / table.c).to_numpy()
    knee = next((c for i, c in enumerate(table.c) if (E[i:] < 0.7).all()),
                None)
    return W_0, X_max, X_max * W_0, knee

knees = []
for p, table in sweep.groupby('pass'):
    W_0, X_max, c_star, knee = fit(table)
    knees.append(knee)
    print(f'pass {p}: W_0 {W_0:.2f} s, X_max {X_max:.1f} requests/s, '
          f'c* {c_star:.1f}, efficiency below 0.7 from c = {knee}')
both = knees[0] is not None and knees[0] == knees[1]
print('knee in both passes:', 'yes' if both else 'no')
assert both, "no knee common to both passes: set the server's batch cap"
W_0, X_max, _, _ = fit(sweep)  # pooled, for the fitted curves
tokens = (sweep.X_tokens / sweep.X).mean()  # completion tokens per request
grid = np.geomspace(1, max(LEVELS), 100)
passes = [sweep[sweep['pass'] == p] for p in (1, 2)]
fig, axes = d2l.plt.subplots(1, 2, figsize=(7.4, 2.6),
                             gridspec_kw={'wspace': 0.4})
d2l.plot([t.c.to_numpy() for t in passes] + [grid],
         [t.X_tokens.to_numpy() for t in passes] +
         [np.minimum(grid / W_0, X_max) * tokens], 'requests in flight c',
         'completion tokens/s', legend=['pass 1', 'pass 2', 'fit'],
         xscale='log', fmts=('o', 's', '-'), axes=axes[0])
d2l.plot([t.c.to_numpy() for t in passes] + [grid],
         [t.W.to_numpy() for t in passes] + [np.maximum(W_0, grid / X_max)],
         'requests in flight c', 'mean latency W (s)',
         legend=['pass 1', 'pass 2', 'fit'], xscale='log',
         fmts=('o', 's', '-'), axes=axes[1])
```

两遍都给出 $W_0 \approx 2.7$ s 和 $X_{\max} \approx 12.4$ 每秒请求，因此 :eqref:`eq_lm_littles_law` 的两条直线在 $c^* \approx 33$ 相遇。效率规则点名 $c = 64$，再次在两遍中都如此。两种陈述一致：拐角刚好在 32 之上，而 64 是我们网格上第一个明显越过它的水平。

但服务器不是同时解码了 45 条序列吗？它确实如此，而 33 和 45 是同一个容量，用两个不同的时间算出。该模型假定满批量中的请求与单独的请求一样快。它并不是：满批量中的一条序列解码大约 3.7 s，每秒 12.4 个请求乘以 3.7 s 给出表中的 46 条序列，而 12.4 乘以空载的 2.7 s 给出 33。延迟在缓存满之前很久就开始增长。

图显示两遍以及拟合曲线，左边是以每秒词元计的吞吐，右边是平均延迟。拟合在两端都好，在中间则太尖锐：在 $c = 32$ 时服务器大约交付每秒 550 个词元，而模型许诺超过 750。真实服务器会把拐角磨圆。

这台服务器的客户端应当做什么？把 $c$ 从 32 升到 64 仍使吞吐增加超过 40%，而平均延迟从大约 3.6 s 增长到 5.2 s。超过 64 之后，除了等待什么也得不到。想要吞吐的客户端大约保持 64 个请求在途，想要短等待的则停在 32 附近。

托管提供商也有拐点吗？当然有，但一个客户端找不到它。我们对旗舰运行同一循环的三个水平。

```{.python .input #api-sweep-hosted}
%%tab pytorch
contrast = rec.hosted(FLAGSHIP, rec.cache('lm-api-sweep-v1', 'flagship'),
                      share=0.1, reasoning={'enabled': False})
first, rows = 4084, []  # train items after the local sweep's
for c in (1, 8, 32):
    rows.append(await closed_loop(contrast, c, first, **SWEEP))
    first += 8 * c
hosted_sweep = pd.DataFrame(rows)
check_little(hosted_sweep, 0.10, 0.05)
X_c = hosted_sweep.set_index('c').X
print(f'X(32) / X(1) = {X_c[32] / X_c[1]:.1f}')
show(hosted_sweep)
```

在 32 个请求在途时的吞吐大约是 1 时的 30 倍，延迟停在大约 1.4 s，并且没有任何水平引出 429。检验比率 `little` 在两个较高水平上降到大约 0.95。托管延迟比本地延迟变化更大，因此完全落在窗口内的请求是较短的那些，也就是我们描述过的效应。我们远低于这家提供商的拐点，因此每秒 21 个请求是其容量的下界，仅此而已。1.4 s 的大部分是等待第一个词元，大约 1 s，这就是为什么首词元时间应当与整个响应的延迟分开报告。对任何给流计时的人还有一项告诫：块不是词元。提供商可能把若干词元装进一个块，因此词元速率必须来自 `usage`。

## 准确率、成本与可复现性（Accuracy, Cost and Reproducibility）
:label:`subsec_lm_api_repro`

### GSM8K 上的托管模型与本地模型（Hosted and Local Models on GSM8K）

实验 2 提出这些服务的用户所面对的问题：哪个模型，以什么价格？我们取 :numref:`sec_lm_scoring` 的 100 道 GSM8K 测试题，并向每个模型发送同一请求。它以四个已解示例作为交替的用户轮与助手轮开始，由 :numref:`sec_lm_prompting` 的 `d2l.fewshot_prompt` 构建，随后是问题。我们在温度 0、随机种子 0、至多 512 个词元、关闭推理的情况下解码。

每个示例以形如 `#### answer` 的一行结束，这是 `d2l.extract_answer` 首先寻找的格式。若回复没有这样一行，提取器退回到其中的最后一个数字。一个模型、把 100 个请求发送一次，是实验的一个*实验臂*（arm）。提示、解码设置和提取器对每个实验臂都相同。不同的是模型，这包括它在多大程度上遵循其示例的格式。

```{.python .input #api-gsm8k-setup}
%%tab pytorch
GSM_DEMOS = [(q, re.sub(r'<<[^>]*>>', '', a))  # calculator notes removed
             for q, a in zip(gsm_train.question[:4], gsm_train.answer[:4])]
GSM_MESSAGES = [d2l.fewshot_prompt(GSM_DEMOS, gsm_test.question[i],
                                   template='chat_multi') for i in GSM_IDS]
GSM_GOLD = [d2l.extract_answer(gsm_test.answer[i]) for i in GSM_IDS]
GSM_PARAMS = {'temperature': 0, 'seed': 0, 'max_tokens': 512}
for m in GSM_MESSAGES[0]:
    print(f'{m["role"]:9s} {m["content"][:64]!r}')
print('parameters:', GSM_PARAMS)
print('thinking off: reasoning.enabled=False (router), '
      'enable_thinking=False (local)')
```

有四个实验臂。旗舰运行两次，作为相同请求的副本 0 和 1。第二次运行花费很少，并给出任何单次运行都给不出的东西：一个模型与自身的分歧，即任何模型之间的差异若低于它就毫无意义的底。Qwen3.8-27B 和本地 Qwen3-4B 补全这一组，每个实验臂有八个请求在途。

```{.python .input #api-gsm8k-run}
%%tab pytorch
gsm_flagship = rec.hosted(FLAGSHIP, rec.cache('lm-api-gsm8k-v1', 'flagship'),
                          share=0.2, reasoning={'enabled': False})
gsm_second = rec.hosted(SECOND, rec.cache('lm-api-gsm8k-v1', 'second'),
                        share=0.2, reasoning={'enabled': False})
gsm_local = local(rec.cache('lm-api-gsm8k-v1', 'local'))
ARMS = {'flagship r0': (gsm_flagship, 0, 8),
        'flagship r1': (gsm_flagship, 1, 8),
        'Qwen3.8-27B': (gsm_second, 0, 8),
        'Qwen3-4B local': (gsm_local, 0, 8 if LOCAL_BATCHES else 1)}
outs = await asyncio.gather(*(chat_batch(api, [
    {'messages': m, 'replica': k, **GSM_PARAMS} for m in GSM_MESSAGES],
    concurrency=c) for api, k, c in ARMS.values()))
RESULTS, CORRECT, rows = dict(zip(ARMS, outs)), {}, []
for arm, results in RESULTS.items():
    assert not any(isinstance(r, Exception) for r in results), arm
    assert not any(d2l.chat_thinks(r) for r in results), f'{arm}: thinking'
    correct = np.array([d2l.extract_answer(r.text) == g
                        for r, g in zip(results, GSM_GOLD)], dtype=float)
    CORRECT[arm], ci = correct, d2l.bootstrap_ci(correct)
    p50, p90 = np.percentile([r.t_total for r in results], [50, 90])
    rows.append({'arm': arm, 'concurrency': ARMS[arm][2],
                 'accuracy': ci.mean, 'lo': ci.ci[0], 'hi': ci.ci[1],
                 'prompt tokens': np.mean([r.usage['prompt_tokens']
                                           for r in results]),
                 'completion tokens': np.mean([r.usage['completion_tokens']
                                               for r in results]),
                 'p50 s': p50, 'p90 s': p90})
gsm = pd.DataFrame(rows).set_index('arm')
print(gsm.to_string(formatters={
    'prompt tokens': '{:.0f}'.format, 'completion tokens': '{:.0f}'.format,
    'p50 s': '{:.1f}'.format, 'p90 s': '{:.1f}'.format},
    float_format='{:.2f}'.format))
```

旗舰在两次副本中都解出 100 道题中的 97 道，Qwen3.8-27B 解出 94 道，本地 Qwen3-4B 解出 83 道，每一个都带有宽若干个百分点的自助法（bootstrap）区间。旗舰也是最快的，中位数大约每题一秒半。

推理陷阱教会我们：在把一条回复计为错误之前，先问它如何结束。表没有说明，因此我们查看了录制的响应。三条托管回复撞上 512 个词元的上限并计为错误：旗舰第一次运行中的一条，在一道其第二次运行大约用 100 个词元解出的题上，以及 Qwen3.8-27B 的两条，其中包括这个模型先前在本节以 1,024 的预算解出的那道。这些回复用完了预算，这与算错不是一回事。它们只有三条，太少，不足以改变下面的任何裁决。

并非每条回复都复制了其示例的格式。许多以框起来的或加粗的数字结束，本地模型的最常如此，对这些回复，提取器的退路找到了答案。

注意词元列。同样的消息对一个模型是 462 个提示词元，对另一个是 566 个，因为每个都有自己的分词器和模板，并且一个模型的回复几乎是另一个的两倍长。词元不能跨模型比较，每个词元的价格也不能。要比较的量是正确答案的价格：一个实验臂的成本除以它解出的题数。对本地实验臂，货币是 GPU 时间。

```{.python .input #api-gsm8k-cost}
%%tab pytorch
rows = []
for arm, (api, _, _) in ARMS.items():
    results, n_correct = RESULTS[arm], max(CORRECT[arm].sum(), 1)
    if api.price is not None:  # hosted: dollars, billed and at list price
        cost = sum(usd(api, r) for r in results)
        listed = sum(d2l.api_cost({**r.usage, 'cached_tokens': 0}, api.price)
                     for r in results)  # as if no prompt token were cached
        cached = sum(r.usage.get('cached_tokens') or 0 for r in results)
        rows.append({'arm': arm, 'cached share': cached / sum(
                         r.usage['prompt_tokens'] for r in results),
                     'USD per 100': 100 * cost / len(results),
                     'USD per 1,000 correct': 1000 * cost / n_correct,
                     'at list price': 1000 * listed / n_correct})
    else:  # local: the arm's wall-clock span on one GPU
        span = (max(r.t_send + r.t_total for r in results) -
                min(r.t_send for r in results))
        rows.append({'arm': arm, 'GPU-s per correct': span / n_correct})
cost = pd.DataFrame(rows).set_index('arm')
ratio = cost.loc['Qwen3.8-27B'] / cost.loc['flagship r0']
print(f'Qwen3.8-27B / flagship: accuracy x '
      f'{gsm.accuracy["Qwen3.8-27B"] / gsm.accuracy["flagship r0"]:.2f}; '
      f'USD per correct x {ratio["USD per 1,000 correct"]:.2f} billed, '
      f'x {ratio["at list price"]:.2f} at list price')
print(cost.to_string(na_rep='-', formatters={
    'cached share': '{:.2f}'.format, 'USD per 100': '{:.4f}'.format,
    'USD per 1,000 correct': '{:.3f}'.format,
    'at list price': '{:.3f}'.format, 'GPU-s per correct': '{:.2f}'.format}))
```

一百道题在旗舰上花费不到一美分，在 Qwen3.8-27B 上大约五美分。按正确答案计，较小的模型按账单大约贵六倍，按标价仍几乎贵四倍，而准确率相差三个百分点。差距的一部分是价目表：Parasail 对输出词元的价格是 Novita 的三倍多。一部分是模型，因为 Qwen3.8-27B 写出更长的回复。其余是折扣。Novita 把旗舰大约四分之三的提示词元——打开每个请求的那四个示例——按其缓存费率计费。清单中 Parasail 的那一行也显示缓存价格，而在我们的运行中它什么也没有缓存。

模型的大小对其价格是糟糕的指南。这里参数大约多 27 倍的模型，按正确答案计反而是更便宜的那个。一个原因是它的架构（architecture）。旗舰是稀疏*混合专家*（mixture of experts）：在每一层它持有几百个专家子网络，并把每个词元送过其中一小把，因此它的大多数参数对任何一个给定词元都不做功。参数计数告诉提供商要持有多少内存，而对一个词元所花费的计算则告诉得少得多。

本地模型的价格来自 GPU。在八个请求在途时，它每个正确答案大约需要 1.3 GPU 秒，即 1,000 个正确答案需要 0.37 GPU 小时。2026 年 11 月，一块 RTX 4090——我们所用的 24 GB 卡——租金为每小时 0.30 到 0.50 美元（:numref:`tab_cloud_prices`），因此那 1,000 个答案花费 10 到 20 美分。这多于旗舰的 9 美分，并且它是三个模型中准确率最低者的价格。我们自己卡上的小模型并不自动是便宜的选项。

它的价格取决于我们把这块卡保持得多忙。在八个请求在途时，实验 1 的服务器交付的每秒词元不到它在 64 时所达到的四分之一。若这个实验能像那个实验一样把服务器填满，同样的 1,000 个答案会花费 2 到 4 美分，不到旗舰价格的一半。这是估计而不是测量：我们没有运行那个实验臂，并且这个实验更长的提示每个请求占用更多缓存。无论哪种，一个本地答案花费多少，由我们把服务器保持得多满决定，而在这里那使价格从远低于旗舰的价格变到两倍之多。练习 :exref:`ex_lm_api_break_even` 推导比较发生转折的租金价格。

这些差异在 100 道题上是真实的吗？三件工具来自 :numref:`sec_lm_eval_suites`。所有实验臂回答了同样的题，因此我们逐题比较两个实验臂，准确率之差得到一个配对自助法区间。*不一致*（discordant）的题是一个实验臂解出而另一个没有解出的那些。表在列 `b`（只有第一个实验臂解出该题）和列 `c`（只有第二个；这个 `c` 不是并发）中计数它们。最小可检测效应（minimum detectable effect, `MDE`）是这种大小的样本以 80% 功效（power）会检测到的最小真实差异。

两件工具是新的，并且二者都需要，因为样本很小。在只有一小把不一致的题时，任何正态近似都不能信任，因此我们使用精确的 *McNemar 检验*（McNemar test）。若两个实验臂同样准确，每一道不一致的题会以二分之一的概率落到任一侧，该检验计算一次至少与所观察到的同样不均匀的分裂的二项概率。此外，在同样的 100 道题上做三次比较，给了偶然三次机会。*Holm 方法*（Holm's method）为此做调整：它把三个 $p$ 值中最小的乘以三，把下一个乘以二。

一个差异仅当其调整后的 $p$ 值低于 0.05 且其区间排除零时才算已分辨。我们要求二者，因为检验和自助法区间是两种不同的近似，在如此少的不一致题上可能不一致，并且我们只在二者都不反对时才相信一个差异。第四行是噪声底（noise floor），副本 0 对照副本 1。先读 `difference`、区间以及计数 `b` 和 `c`，最后读裁决。

```{.python .input #api-gsm8k-compare}
%%tab pytorch
def holm(p):  # Holm's step-down adjustment of p-values
    adjusted, running = np.empty(len(p)), 0.0
    for rank, i in enumerate(np.argsort(p)):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted

PAIRS = {'flagship - 27B': ('flagship r0', 'Qwen3.8-27B'),
         'flagship - local': ('flagship r0', 'Qwen3-4B local'),
         '27B - local': ('Qwen3.8-27B', 'Qwen3-4B local'),
         'r0 - r1': ('flagship r0', 'flagship r1')}  # the noise floor
rows = []
for name, (a, b) in PAIRS.items():
    x, y = CORRECT[a], CORRECT[b]
    res = d2l.paired_bootstrap(x, y, n_boot=10000, seed=0)
    n_ab, n_ba = int((x > y).sum()), int((x < y).sum())  # discordant
    p = (stats.binomtest(min(n_ab, n_ba), n_ab + n_ba, 0.5).pvalue
         if n_ab + n_ba else 1.0)
    rows.append({'comparison': name, 'difference': res.mean,
                 'lo': res.ci[0], 'hi': res.ci[1], 'b': n_ab, 'c': n_ba,
                 'McNemar p': p, 'MDE': d2l.min_detectable_effect(
                     np.std(x - y, ddof=1), len(x))})
compare = pd.DataFrame(rows)
compare['Holm p'] = list(holm(compare['McNemar p'][:3].to_numpy())) + [None]
floor = compare.iloc[3]
if floor.lo > 0 or floor.hi < 0:
    print('replicas disagree systematically: no verdicts')
else:
    compare['verdict'] = [
        'resolved' if h < 0.05 and (lo > 0 or hi < 0)
        else 'unresolved at n = 100' for h, lo, hi in zip(
            compare['Holm p'][:3], compare.lo[:3], compare.hi[:3])] + [
        'noise floor']
print(compare.to_string(index=False, na_rep='', formatters={
    'difference': '{:.2f}'.format, 'lo': '{:.2f}'.format,
    'hi': '{:.2f}'.format, 'McNemar p': '{:.4f}'.format,
    'MDE': '{:.2f}'.format, 'Holm p': '{:.4f}'.format}))
```

旗舰的两次副本在两道题上不同，各朝一个方向：温度 0 下的相同请求没有给出相同结果。两道中的一道是第一次运行中被 512 个词元上限截断的那条回复。对照这个底——差异为 0.00、区间为 $[-0.03, 0.03]$——旗舰与 Qwen3.8-27B 之间的三个百分点未分辨。五道不一致的题以四比一分裂，区间 $[-0.01, 0.08]$ 包含零，最小可检测效应大约是六个点。事实上，五道题的任何分裂都不可能通过该检验，因为即使五比零的 $p$ 值也是 $2/32 \approx 0.06$。我们无法从这个实验说出两个模型中哪一个更准确，比较于是落在正确答案的价格上。

对本地模型的两个差异都已分辨，14 个点 $[0.07, 0.22]$ 和 11 个点 $[0.05, 0.18]$。一项告诫从 :numref:`subsec_lm_eval_contamination` 延续过来。GSM8K 已经公开多年，可能在这些模型中每一个的训练数据里，因此分数在这 100 道题上给模型排序，对它们的算术什么绝对的话也不说。

### 确定性与模型身份（Determinism and Model Identity）

两次副本提出一个实验 3 直接询问的问题。我们把同一请求发送许多次，在温度 0 并带固定随机种子，并计数不同的回复。字段测试发现旗舰的提供商对一个随机种子不给出可重复的抽取。在温度 0 这本不应要紧，因为什么也不抽取：模型发出 logit 最大的那个词元。实验所问的是最大 logit 本身是否稳定。

请求是三道题的 4 样本提示，即我们 100 道中参考解答最长的那些。长解答做出长回复，而回复的每一个词元都是两个候选可以几乎并列的又一处。旗舰对每个请求收到 20 次。本地服务器对每一个按顺序收到五次、没有别的在运行，再在另外八个客户端使它忙碌时收到五次。

```{.python .input #api-determinism}
%%tab pytorch
DET_IDS = LONGEST[:3]  # the longest reference solutions
DET_MESSAGES = [GSM_MESSAGES[GSM_IDS.index(i)] for i in DET_IDS]

def replicas(first, n):  # n replicas of each of the three requests
    return [{'messages': m, 'replica': k, **GSM_PARAMS}
            for m in DET_MESSAGES for k in range(first, first + n)]

N_LOCAL = 5  # 30 local replies of 13-18 s stay inside the 30-min target
det_flagship = rec.hosted(FLAGSHIP, rec.cache('lm-api-determinism-v1',
                                              'flagship'),
                          share=0.1, reasoning={'enabled': False})
det_local = local(rec.cache('lm-api-determinism-v1', 'local'))
on_flagship, alone = await asyncio.gather(
    chat_batch(det_flagship, replicas(0, 20), concurrency=4),
    chat_batch(det_local, replicas(0, N_LOCAL), concurrency=1))
BACKGROUND = [i for i in range(len(gsm_test)) if i not in GSM_IDS][:64]
LANES = 8 if LOCAL_BATCHES else 1  # more would queue at a serial server
print(f'under load: {LANES} background lane(s); the local server '
      f'{"batches" if LOCAL_BATCHES else "runs one request at a time"}')

def background(j):  # request j of the load: 64 other problems, cycled
    return {'messages': d2l.fewshot_prompt(GSM_DEMOS, gsm_test.question[
        BACKGROUND[j % 64]], template='chat_multi'), 'replica': j // 64,
            **GSM_PARAMS}

load = (d2l.BackgroundLoad(local(rec.cache('lm-api-determinism-v1',
                                           'background'), mode='live'),
                           background, LANES)
        if LOCAL_LIVE else contextlib.nullcontext())
async with load:  # the load's responses are logged, never replayed
    under_load = await chat_batch(det_local, replicas(100, N_LOCAL),
                                  concurrency=1)
if LOCAL_LIVE:
    print(f'background: {len(load.failures)} failed requests')
```

对每道题和每种条件，下一个单元格计数不同的回复、一条回复首次偏离最常见那条的字符位置，以及不同的最终答案。

```{.python .input #api-determinism-table}
%%tab pytorch
rows = []
for condition, results in (('flagship', on_flagship), ('local alone', alone),
                           ('local under load', under_load)):
    assert not any(isinstance(r, Exception) or d2l.chat_thinks(r)
                   for r in results)
    n = len(results) // len(DET_IDS)  # replicas per problem
    for k, i in enumerate(DET_IDS):
        texts = [r.text for r in results[n * k:n * k + n]]
        modal = collections.Counter(texts).most_common(1)[0][0]
        firsts = [len(os.path.commonprefix([t, modal]))  # in characters
                  for t in texts if t != modal]
        rows.append({'condition': condition, 'problem': i, 'replicas': n,
                     'distinct': len(set(texts)),
                     'diverges at (min)': min(firsts, default=None),
                     '(median)': np.median(firsts) if firsts else None,
                     'answers': len({d2l.extract_answer(t) for t in texts})})
print(pd.DataFrame(rows).to_string(index=False, na_rep='-', formatters={
    'diverges at (min)': '{:.0f}'.format, '(median)': '{:g}'.format}))
```

对旗舰的二十个相同请求返回五到七条不同文本。它们在前一百个字符内分道，在一道题上就在第一个字符，并且全部到达同一最终答案。

一个什么也不抽取的模型怎么会给出不同的回复？机制就是在 :numref:`subsec_lm_nondeterminism` 中随批量大小移动我们自己分数的那个。浮点加法不满足结合律，因此以不同顺序取的同一个和在其最后几位上不同。服务引擎把碰巧在途的任何请求组批，其计算核（kernel）按批量的形状选择其归约的顺序。因此我们请求的 logit 取决于还有谁正在被服务 :cite:`He.2025`。最小的变化会翻转两个词元之间的接近并列，从那个词元起文本就发散。随机种子与此无关。

令人惊讶的是本地服务器，那里我们选择了随机种子并且没有别的在运行：在三道题中的两道上，五条回复也并不全部相等。这里没有其他客户端改变批量。改变求和顺序的是缓存。连续批量在请求之间共享公共提示前缀的已存储键和值。第一个请求计算提示，后来的请求复用其缓存块，这是另一串运算，带有其他的最后几位。我们核对了这个原因。Transformers 的 `ContinuousBatchingConfig` 有一个字段，`transformers serve` 并不暴露它，它关闭前缀共享，然后五条回复一致。

在负载下每一条回复都不同，而现在答案也不同：一道题上两个不同答案，另一道上三个。一道题是否算作解出，于是取决于服务器当时还在做什么。这回溯到实验 2，其本地实验臂以八个请求在途运行。它的分数 83 是一次抽取。对托管模型的 11 和 14 个点的差距远高于我们看到的任何底，但我们只为旗舰测量了那个底。

随机种子只对由我们控制的采样器和计算核许诺可复现性，而在 API 之后我们二者都不控制。:numref:`sec_lm_deterministic_inference` 展示要使推理（inference）可重复需要什么。也请注意什么不会构成证据。若全部 60 条托管回复都相同，那也不会表明确定性，只表明碰巧没有接近的并列被翻转。

第二种漂移更慢。我们作为 `model` 发送的字符串命名的是清单中的一个条目，而不是一套权重。我们使用了带日期的标识符，因为不带日期的别名随时可能被指向更新的发布版。一套权重由许多提供商以从 4 到 16 位的精度服务，并且默认情况下路由器按价格和负载把请求分散到它们上面。因此不钉扎其提供商的实验，可能把一个模型与它自己的一份量化不同的副本相比较。

提供商是否服务它所命名的权重，是客户端可以提出的一个统计问题。:citet:`Gao.Liang.Guestrin.2025` 用双样本检验比较了来自 31 个商业端点的样本与来自已发布权重的样本，其中 11 个的两个分布不同。:citet:`Cai.Shi.Zhao.ea.2025` 表明，面对想要隐藏替换的提供商，这样的检验很难做得可靠。我们的客户端做能做的最少的事，并随每一个响应记录所服务的模型和提供商。

实验到此结束，本地服务器被停止。

```{.python .input #api-local-stop}
%%tab pytorch
if server is not None:
    print('server exit code', server.stop())
else:
    print('no local server in replay')
```

最后一个单元格把所有客户端的日志加总：每个缓存的实时调用、重试、429 和美元，每个实验臂所服务的模型和提供商，以及对账单的核对。

```{.python .input #api-manifest}
%%tab pytorch
rows, ids = [], set()
for api in {api.calls_path: api for api in rec.clients}.values():
    t = d2l.api_recorded(api)  # totals of every session of the recording
    key = next((k for k in API_SHA1 if k in api.cache_path), 'scratch')
    arm = os.path.splitext(os.path.basename(api.cache_path))[0]
    rows.append({'cache': key.replace('lm-api-', '') + '/' + arm,
                 **{k: t.get(k, 0) for k in (
                     'live calls', 'retries', '429s', 'failed', 'USD',
                     'usage cost', 'listing cost')}})
    if api.price is not None:  # one provider and one served id per arm
        assert len(t['served']) <= 1 and len(t['providers']) <= 1, t
    ids.update((re.sub(r'@([0-9a-f]{8})[0-9a-f]+', r'@\1', s),
                'local' if p == 'None' else p)
               for s, p in zip(t['served'], t['providers']))
manifest = pd.DataFrame(rows)
spent = sum(api.spent_usd for api in rec.clients)  # this run's live calls
total = manifest.USD.sum()  # every session of the recording
assert spent <= COST_CAP_USD and total <= COST_CAP_USD, (spent, total)
reported = manifest['usage cost'].sum()  # where the provider sent a cost
if reported:
    print('cost from the listing / cost the provider reported: '
          f'{manifest["listing cost"].sum() / reported:.4f}')
if API_MODE != 'replay':  # sessions accumulate in each artifact's manifest
    d2l.write_api_manifests(rec.clients, RECORD_DIR)
if os.environ.get('OPENROUTER_API_KEY'):  # in no cache, log or manifest
    n = d2l.assert_key_absent([RECORD_DIR, os.path.join(
        D2L_API_LOG_DIR, 'scratch')], os.environ['OPENROUTER_API_KEY'])
    print(f'key material: none in {n} files')
print(f'clients of this notebook: {manifest["live calls"].sum()} live '
      f'calls, {total:.4f} USD of {COST_CAP_USD}; this run {spent:.4f} USD')
committed = d2l.api_committed([rec.folder(k) for k in API_SHA1])
print(f'committed caches: {committed["live calls"]} live calls, '
      f'{committed["USD"]:.4f} USD, openai SDK {", ".join(committed["sdk"])}')
print('(the background lanes and the local probe included, the '
      'closed-model probe not)')
for s, p in sorted(ids):
    print(f'served id {s} by {p}')
print(manifest.drop(columns=['usage cost', 'listing cost']).to_string(
    index=False, formatters={'USD': '{:.6f}'.format}))
```

已提交的录制约 740 个付费请求，花费大约十美分。从清单算出的成本等于路由器报告的成本，到四位数字。于是路由器按其清单计费，而 `d2l.api_cost` 像路由器那样计算 :eqref:`eq_lm_api_cost`。提供商自己的发票不在这项核对之内。每个实验臂由一家提供商、在一个模型标识符下服务，正如钉扎所要求的。

其余数字是给审计录制的读者的。本页的客户端做了 4,950 次实时调用，其中大多数对我们自己的服务器。已提交的录制持有 5,184 次，因为它还包含实验 3 的背景负载以及本地服务器的字段测试。它略去了闭源模型的测试。七个 429 全部来自 Parasail。列 `failed` 计数失败的尝试而不是失败的请求：客户端对七个中的每一个都重试了，没有请求丢失。

## 托管模型的限度（Limits of a Hosted Model）
:label:`subsec_lm_api_lost`

三个实验所测量的一切都经由协议而来。还剩下两类限度：我们可以对回复做什么，以及任何回复都不包含什么。

### 许可证与服务条款（Licenses and Terms of Service）

第一类限度不是技术性的。发送给服务的提示离开我们的机器，回复则在某人的条款下回来。两份文件管辖每一次调用：权重的许可证，以及运行它们的一方的服务条款。:numref:`tab_lm_api_terms` 记录这些文件对我们随本书数据存储的响应说了什么。

:已录制响应背后的许可证与服务条款。我们在 2026 年 11 月 14 日阅读许可证，在 2026 年 11 月 18 日阅读服务条款。条款会变；表中的日期是文件上印出的那些。
:label:`tab_lm_api_terms`

| 文件 | 它说了什么 | 此处的后果 |
|---|---|---|
| DeepSeek-V4.1-Flash 权重的 MIT 许可证 | 允许使用、复制和再分发，须附通知 | 响应在注明出处后存储 |
| Qwen3.8-27B 与 Qwen3-4B 权重的 Apache-2.0 许可证 | 允许使用和再分发，须附通知 | 响应在注明出处后存储 |
| OpenRouter 服务条款（2026 年 8 月 31 日更新） | 除非账户选择加入提示日志，否则不存储输入；用户同意适用于每个模型的条款，输出中的权利跟随那些条款 | 路由器不增加自己的权利，因此我们阅读每个模型的许可证及其提供商的条款 |
| Novita 服务条款（2026 年 8 月 5 日更新） | 默认情况下，客户内容不用于训练 Novita 的模型，并且在输出交付后不再保留；我们没有找到关于用输出训练或关于发布测量的条款 | 响应为回放而存储 |
| Parasail 服务条款（日期为 2025 年 11 月 10 日） | 客户内容不用于训练 Parasail 的模型；客户拥有输入和输出；通过平台可获得的内容不得用于训练或开发机器学习模型；关于平台的性能信息不得公开披露 | 响应仅为回放而存储，从不作为训练数据使用 |

表中没有闭源模型的行，其回复根本不在本书的数据里：我们只保留了字段测试的裁决。

两家提供商的行不同，这就是要读它们的原因。Parasail 那一行表明，即使第一份文件是宽松的，第二份文件为何仍然要紧。Apache-2.0 会允许我们在 Qwen3.8-27B 的输出上训练。产生它们的服务是否允许同样的事是另一个问题，表中的条款暗示它不允许。

那一行的最后一条条款容易被忽略，并且它涉及像我们这样的测量：客户不得“向任何第三方公开披露与本平台有关的任何性能信息或分析”。一家具名提供商的延迟和速率限制是性能信息，而本节为 Parasail 打印了二者。我们只在录制完成之后才读到该条款，这是错误的顺序。我们的请求通过路由器的账户而不是我们自己的账户到达 Parasail，该条款如何适用于这样的请求，要由提供商来说。凡计划发布这类数字的人，应当在第一个请求之前寻找这样的条款，并询问。

后面各章让托管模型写出问题和训练示例。在它们中任何一个这样做之前，我们阅读两份文件，并把答案与数据一起记录。并且无论条款说什么，提示在被发送的那一刻就向提供商披露了，因此我们只发送公开数据，这里是 GSM8K 的问题。

### 协议扣下的量（Quantities the Protocol Withholds）

其他限度是技术性的。让我们回到本章，逐个方法地问：客户端还能得到什么。:numref:`fig_lm_api_lost` 对四类端点这样做，从在本书自己的代码中运行的权重，到路由器后面的闭源模型。

![每类端点给客户端什么。各行是本章方法所依赖的量和控制。实心圆标记可用的，半圆标记取决于提供商或服务器的，空心圆标记客户端得不到的。](../img/mdl-lm-pretrained-api-lost.svg)
:label:`fig_lm_api_lost`

从对数概率开始。聊天补全协议没有用于提示对数概率的字段。我们测试的四个端点都没有返回它们，尽管某些服务器会添加它们自己的这样一个字段。给答案选项打分、完形打分（cloze scoring）和每字节比特（bits per byte）（:numref:`sec_lm_scoring`）都需要这些对数概率，因此在 API 之后，评测退回到生成文本并提取答案，如实验 2 那样。生成词元的对数概率只在提供商返回它们之处才有，而我们的字段测试发现有一家提供商只为回复的一部分返回了它们。

权重和激活（activation）没有了，随之而去的是 :numref:`sec_lm_interpretability` 的一切：无法读取的激活就不能打补丁。提示在服务器上渲染，采样器则是提供商所遵守的那些字段的任何子集。关于随机种子和组批的那一行需要一句说明。协议确实有 `seed` 字段，而图对托管模型仍显示空心圆，因为没有托管端点为它返回可重复的抽取。对批量则根本没有字段。它是提供商的事，这就是实验 3 结果如此的原因。

留下来的是文本、`usage` 块、在提供商强制执行模式之处的结构化输出，以及人们愿意为之付费的尽可能多样本，通过重复请求抽取，因为没有端点遵守 `n=2`。这对带误差条（error bar）的准确率、成本、延迟和吞吐——本节的测量——已经足够。它不足以逐层检查一次移植，不足以给一条给定续写打分，也不足以检验关于一种机制的主张。

对那些我们需要权重，因此本部分其余部分使用我们持有的模型。我们将向它们询问的第一件事，是任何聊天端点都根本不返回的东西：每段文本一个向量（vector），这是检索文档的系统所需要的。那是 :numref:`chap_lm_encoders` 的主题。

## 小结

托管模型是客户端可以测量的服务。聊天补全协议返回文本和一个 `usage` 块，而把每一个响应存储在能改变它的一切的哈希之下的客户端，使其测量可以回放。Little 定律，闭环中的 $XW = c$，把每个请求的两个时间戳变成吞吐、延迟，以及超出之后更多并发只增加等待的拐点。从 `usage` 和带日期的价格得出一个响应的成本和一个正确答案的价格，后者分开了两个托管模型，而 100 道题上的准确率做不到。服务本身不是确定性的：温度 0 下的相同请求从托管端点和从我们自己的服务器返回了不同文本。协议没有放置提示对数概率、激活或权重的位置，因此按似然打分、逐层检查和干预都不能通过它完成。

## 练习

1. **你自己的检测规则。** 字段测试只在一条规则看见其效果之后才信任一个请求字段。
    1. 按 `seed_honoured` 的风格为 `max_tokens` 写一条检测规则。它发送哪个请求，它比较响应的哪些部分？
    1. 描述两条粗心的规则会错误地称为已遵守的响应：一条来自本身就短的回复，一条像字段测试中闭源模型的那条，其 `usage` 在上限下报告的推理词元多于补全词元。改你的规则，使它排除二者。
    1. 为 `top_p` 写一条规则。为什么它需要一个对照请求，正如 `seed` 的规则需要带随机种子 8 的那个请求？

1. [code] **请求哈希的内容。** 正文中的演示解决了对请求的五种改变。再考虑三种：其参数中键的顺序、`max_tokens`，以及基址的端口。
    1. 对每一种改变，决定哈希是否必须改变，并用一句话给出理由。用 `d2l.request_hash` 核实你的答案。
    1. 哈希包含主机名而不包含端口。描述这一选择使之成为可能的一个实验，以及它会返回错误缓存条目的一种情形。

1. [code] **均等抖动。** 均等抖动（equal jitter）睡眠 $d_a/2 + U$，其中 $U$ 在 $[0, d_a/2]$ 上均匀。
    1. 推导这次睡眠的均值和方差，并把它们与全抖动的相比较。哪一种日程把一起失败的客户端散布得更开？
    1. 把均等抖动加到 `retry_storm`，并在 200 个随机种子上比较三种日程的完成时间和尝试次数。从第一个子问题解释完成时间的顺序。

1. **拐点之外的闭环。** 考虑 :eqref:`eq_lm_littles_law` 中闭环的模型。
    1. 证明效率 $E(c) = X W_0 / c$ 等于 $\min(1, c^*/c)$。它在哪个 $c$ 穿过 0.7？在水平为 2 的幂且 $c^* = 33$ 时，效率低于 0.7 的第一个水平是哪个？
    1. 从打印出的表计算实验 1 两遍的 $E(32)$。模型预测一个接近 1 的值。它的两个假定中哪一个在拐点之下失败，哪一列显示它？
    1. 我们的客户端把在途请求数保持固定。在*开环*（open loop）中，请求以不依赖于服务器的速率 $\lambda$ 到达。当 $\lambda < X_{\max}$ 时，Little 定律对服务器内部的请求数说什么？当 $\lambda > X_{\max}$ 时会发生什么，为什么闭环永远无法显示它？

1. [code] **块与词元。** 实验 1 的缓存（对实验臂 `'local'` 和 `'flagship'` 为 `rec.cache('lm-api-sweep-v1', arm)`）每行持有一个 JSON 对象。其字段 `n_chunks` 是流的块数，其字段 `result` 持有 `usage`、`t_send`、`t_first_content`、`t_total` 以及连续块之间的间隔 `itl`。
    1. 对每个实验臂，计算块与补全词元的比率。在每个端点上，一个块装着什么？
    1. 比较每个词元时间的两种估计：第一个内容词元之后的时间除以补全词元，以及块之间间隔的中位数。从间隔的分布解释托管端点上的差异。

1. **本地正确答案的价格。** 实验 2 报告两个托管模型每 1,000 个正确答案的美元，以及本地模型每个正确答案的 GPU 秒。
    1. 对每个托管模型，推导使本地模型每个正确答案花费更少的每 GPU 小时租金价格。正文中的 0.30 到 0.50 美元落在这两个价格的哪一侧？
    1. 本地数字是在八个请求在途时测量的，正文估计满服务器时每 1,000 个正确答案 2 到 4 美分。从实验 1 的表推导这一估计，并陈述它关于提示和回复长度所做的假定。两个盈亏平衡价格如何改变？
    1. 点名比较所略去的两件事，一件有利于托管模型，一件有利于本地模型。
   :exlabel:`ex_lm_api_break_even`

1. **用手做精确 McNemar 检验。** 若两个实验臂同样准确，每一道不一致的题以二分之一的概率落到任一侧。
    1. 在五道不一致的题时，计算每一种可能分裂的双侧 $p$ 值。哪些分裂达到 $p < 0.05$？
    1. 实验必须收集多少道不一致的题，全部落在一侧的分裂才达到 $p < 0.05$？多少道之后该分裂才能经受 Holm 的因子三？
    1. 旗舰与 Qwen3.8-27B 在 100 道题中的 5 道上意见不一。从前两部分解释，为什么两个模型几乎都能解出的基准在这种大小下无法把它们分开，并说出你会改变什么：题的数量，还是题本身。

1. [code] **看见非确定性所需的副本。** 使用实验 3 中旗舰每题的 20 条回复（`rec.cache('lm-api-determinism-v1', 'flagship')`）。
    1. 对每道题以及 $k = 2, 3, 5, 10$，估计从 20 条中无放回抽取的 $k$ 条回复全部相同的概率。
    1. 假定服务的每条回复以概率 $q$ 独立地等于其最常见回复，并且所有其他回复彼此不同。你必须观察到多少条连续相同的回复，才能在 5% 水平上拒绝 $q \leq 0.9$？这对建立在五次重复上的确定性主张说明什么？

1. [code] **提示缓存，实测。** 本练习做大约花费一美分的实时调用。构建五个请求共享的大约 2,000 个词元的前缀，并给每个请求它自己的短问题。把五个请求发送给列出缓存价格的提供商。立刻用新的副本编号再发送一次，五分钟后再发送第三次。延迟检验提供商把前缀保留多久。
    1. 从 `usage` 报告每一轮中被缓存的提示词元份额。
    1. 用 `d2l.api_cost` 计算节省，并与实验 2 中旗舰的缓存份额相比较。哪些请求按全价计费，为什么？

1. [code] **一套权重、两种精度。** ● 本练习做大约花费五美分的实时调用。清单点名以 4 位格式服务旗舰权重的提供商，以及其他以 8 位格式服务它们的提供商。发布版已经把权重的较大部分存成 4 位，因此这两个标签描述的差异小于它们所暗示的。
    1. 通过每一种各一家提供商，对旗舰运行实验 2，各带两次副本，并用精确 McNemar 检验测试准确率之差。把它与每家提供商的副本噪声底相比较。
    1. 100 道题上的准确率对这个问题是一件钝器。跟随 :citet:`Gao.Liang.Guestrin.2025`，描述一项针对生成文本本身的检验，它能够表明两个端点服务不同的分布，并说出它需要什么作为参考。

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §18.7]{.kicker}

API 之后的模型<br>
**协议与用量 · 回放客户端 · 成本 · 重试 · Little 定律 · 正确答案的价格 · 服务扣下什么**
:::
:::

::: {.slide title="DeepSeek-V4.1-Flash 在四位时需要 382 GB；一块卡只有 24 GB（DeepSeek-V4.1-Flash Needs 382 GB at Four Bits; One Card Has 24 GB）"}
[问题]{.kicker}

| 权重 | 参数 | bf16 | fp8 | 4 位 | 能否装下 |
|---|---|---|---|---|---|
| DeepSeek-V4.1-Flash | 763 B | 1,526 GB | 763 GB | 382 GB | 仅 8 × 80 GB |
| Qwen3.8-27B | 27.8 B | 56 GB | 28 GB | 14 GB | 一块 24 GB 卡，4 位 |
| Qwen3-4B | 4.0 B | 8 GB | 4 GB | 2 GB | 一块 24 GB 卡，bf16 |

::: {.d2l-note}
然而对旗舰的一次请求大约 1.5 s 返回，花费不到 0.01 美分。
模型是一项服务。**客户端能测量什么，什么被扣下？**
:::

[仅权重，全程一种精度：没有键值缓存，没有激活。旗舰的发布版混合 8 位和 4 位。]{.small}
:::

::: {.slide title="学完这套幻灯片，你将能够（By the End of This Deck You Can）"}
[目标]{.kicker}

- 阅读聊天补全请求和响应，从其用量块计算一个响应的成本，并说出协议扣下什么；
- 给回放缓存设定键，使一次已录制的测量可以重复；
- 选择重试日程并计算其期望等待；
- 用 Little 定律找出服务器的容量和拐点；
- 决定准确率差距是否已分辨，并给正确答案定价。

**想法：**托管模型是带有协议、价格和限度的服务，客户端是测量仪器。**贯穿例子：**
经路由器的 DeepSeek-V4.1-Flash 与 Qwen3.8-27B，一块 RTX 4090 上的 Qwen3-4B，100 道 GSM8K 题。
:::

::: {.slide title="本章的最后一件仪器从外部观察模型（The Last Instrument of the Chapter Looks at Models from Outside）"}
[本节位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 乐章 | 节 |
|---|---|
| 打开一个检查点 | 文件与配置；本书代码中的同样张量 |
| 测量它 | 提示；打分约定；误差条与评判者 |
| 内部与外部 | 对激活的干预；**API 之后的模型** |
:::

::: {.col .narrow}
- **用到：**少样本提示构建器、GSM8K 题目与提取器、配对检验。
- **略去：**工具调用、开环流量、服务引擎。
:::
:::
:::

::: {.slide title="一个模型，许多提供商：钉扎一家并使用带日期的编号（One Model, Many Providers: Pin One and Use a Dated Id）"}
- **提供商：**托管权重并按词元出售访问的公司。
- **路由器：**许多提供商之前的一个地址和一个账户。其
  **清单**每家提供商一行：价格、支持的字段、精度。
- **钉扎：**点名一家提供商并禁止回退。

| 模型，按带日期的编号 | 钉扎的提供商 | 输入 | 输出 | 缓存输入 |
|---|---|---|---|---|
| DeepSeek-V4.1-Flash-1017，**旗舰** | Novita，fp8 | 0.165 | 0.66 | 0.0033 |
| Qwen3.8-27B | Parasail，fp8 | 0.24 | 2.20 | 0.05 |
| gpt-5-nano，闭源 | OpenAI | 0.05 | 0.40 | 0.005 |

[每百万词元的美元，2026 年 11 月 13 日的清单。同一套权重以 4 到 16 位服务，不带日期的别名可以被重新指向。]{.small}
:::

::: {.slide title="请求携带消息与采样器的参数（A Request Carries the Messages and the Sampler's Parameters）"}
| 字段 | 含义 |
|---|---|
| `messages` | 对话：角色与内容的列表 |
| `temperature`、`top_p` | 缩放 logit；保留最可能的词元 |
| `max_tokens`、`stop` | 限定回复；结束它的字符串 |
| `seed` | 请求一次可复现的抽取 |
| `logprobs`、`top_logprobs` | 生成词元的对数概率 |
| `response_format` | 遵循 JSON 模式的输出 |
| `stream` | 按生成过程以块返回的回复 |

::: {.d2l-note}
**字段是一项请求。**提供商可能遵守它、忽略它或拒绝
它，只有测试显示是哪一种。
:::
:::

::: {.slide title="响应是文本加上所服务的模型、提供商和用量块（A Response Is Text plus a Served Model, a Provider and a Usage Block）"}
一道 GSM8K 文字题发给旗舰，只有问题：

| 响应中 | 值 |
|---|---|
| 文本 | 一份已解解答，以正确答案结束 |
| `finish_reason` | `stop`：模型结束了。`length`：它到达了 `max_tokens` |
| `usage` | 36 个提示词元，118 个补全词元 |
| 所服务的模型、提供商 | `deepseek/deepseek-v4.1-flash-1017`，Novita |
| 延迟、成本 | 大约 1.5 s，0.000084 美元 |

::: {.d2l-note}
服务器应用聊天模板，因此客户端永远看不到词元：
**`usage` 是所处理内容的唯一记录。**
:::
:::

::: {.slide title="隐藏的推理花掉输出预算（Hidden Reasoning Spends the Output Budget）"}
**推理：**模型在回复之前为自己生成的文本。
Qwen3.8-27B 默认推理。一道难题，发送两次：

| | 内容 | 结束 | 补全词元 | 推理词元 |
|---|---|---|---|---|
| 推理开，`max_tokens=64` | 空 | `length` | 64 | 64 |
| 推理关，`max_tokens=1024` | 正确答案 | `stop` | 871 | 0 |

::: {.d2l-note .warn}
推理词元按补全词元计费，并计入
`max_tokens`。**空内容 + `length` + 推理 = 补全** 是
特征。
:::
:::

::: {.slide title="列出的字段是一项主张；检测规则检验它（A Listed Field Is a Claim; a Detection Rule Tests It）"}
`seed` 的规则：三个采样请求，随机种子 7、7、8。若前两条文本一致且第三条不同则为**已遵守**，否则为
**已忽略**，错误状态为**已拒绝**，只做了一部分则为**部分**。

| 字段 | 旗舰 | Qwen3.8-27B | 闭源模型 | 本地服务器 |
|---|---|---|---|---|
| `seed` | 已忽略 | 已忽略 | 已忽略 | 已遵守 |
| `logprobs`，前 5 | 部分 | 已遵守 | 已拒绝 | 已忽略 |
| `stop` | 已遵守 | 已遵守 | 已拒绝 | 已忽略 |
| `n=2` | 已忽略 | 已忽略 | 已忽略 | 已忽略 |
| 提示对数概率 | 已忽略 | 已忽略 | 已忽略 | 已拒绝 |

三个托管端点都列出 `seed`；没有一个返回可重复的抽取。
我们自己的服务器忽略的字段比任何提供商都多。

[2026 年 11 月 13 日录制；每次测试一个请求字段。路由器拒绝了闭源模型的 `logprobs` 和 `stop`，其清单缺少它们。]{.small}
:::

::: {.slide title="检查：空回复（Check: An Empty Reply）"}
[检查]{.kicker}

带 `max_tokens=64` 的请求返回空内容和 `finish_reason`
`length`。其用量：125 个提示、64 个补全、64 个推理词元。价格：
输入 0.24、输出 2.20，以每百万词元的美元计。发生了什么，它
花费了多少？

::: {.fragment .fade-up}
- 整个输出预算都给了推理；答案从未开始。
- 成本：$(125 \times 0.24 + 64 \times 2.20)/10^6 \approx 0.00017$ 美元，
  其中输出是 0.00014。
:::
:::

::: {.slide title="回放缓存以改变响应的东西为键，不含任何秘密（A Replay Cache Keys on What Changes the Response, Nothing Secret）"}
@!api-hash-demo

第 1 到 3 行一致：`stream` 和 API 密钥在哈希之外。第 4
到 6 行各自不同。

- 在哈希中：主机、模型、消息、采样与路由字段，以及
  `replica`，一个区分相同请求的客户端侧数字。
- 模式：`replay`（未命中是错误）、`record`（发送缺失的）、
  `live`。
:::

::: {.slide title="成本是对用量和带日期价格的算术（Cost Is Arithmetic on Usage and a Dated Price）"}
$$\textrm{cost} = \frac{(n_\textrm{in} - n_\textrm{cache})\, r_\textrm{in} + n_\textrm{cache}\, r_\textrm{cache} + n_\textrm{out}\, r_\textrm{out}}{10^6}$$

$n$：来自 `usage` 的提示、缓存和补全词元。$r$：每
百万词元的美元。推理词元在 $n_\textrm{out}$ 之内。

@!api-cost-example

同一模型、同一工作日：UTC 02:00 列出价格的两倍，北京的
上午中段。**成本需要时刻。**

[整次录制：5,184 次调用，大约 0.10 美元；清单成本 / 计费成本 = 1.0000]{.small}
:::

::: {.slide title="全抖动睡眠一段直到指数上限的均匀时间（Full Jitter Sleeps a Uniform Time up to the Exponential Bound）"}
重试超时、429（请求过多）和 5xx（服务器错误）。永不
重试 400（格式错误的请求）或 401（坏密钥）：它们永远失败。

@-api-backoff

失败尝试 $a$ 之后的上限：$d_a = \min(\textrm{cap}, \textrm{base}
\cdot 2^a)$；平均睡眠 $d_a/2$。在失败概率 $p$ 和至多
$K$ 次重试下，期望总睡眠是
$\mathbb{E}[S] = \sum_{a=0}^{K-1} p^{a+1} d_a/2$。

::: {.d2l-note}
基数 1 s，$p = 0.3$，$K = 6$：每个请求 0.36 s。**只要
失败是例外，退避就很便宜。**
:::
:::

::: {.slide title="抖动使重试风暴在大约 15 s 而不是 63 s 结束（Jitter Ends a Retry Storm in about 15 s instead of 63 s）"}
64 个客户端一起失败；服务器每秒接纳 10 个请求。

@!api-retry-storm

- 固定等待：客户端齐步返回，每一波十个通过。
- 抖动只节省 238 次尝试中的大约十次。它改变的是重试
  何时到达。
:::

::: {.slide title="在闭环中，吞吐随并发增长直到容量（In a Closed Loop, Throughput Grows with Concurrency up to Capacity）"}
- Little 定律：内部请求 $L$ = 吞吐 $X$ × 内部时间 $W$。
- 有 $c$ 个请求在途的闭环：$L = c$，因此 $XW = c$。
- 轻负载：$W = W_0$，因此 $X = c/W_0$。在容量处：$X = X_{\max}$，因此
  $W = c/X_{\max}$。二者在**拐点** $c^*$ 相遇。

$$X(c) = \min\left(\frac{c}{W_0}, X_{\max}\right), \qquad c^* = X_{\max} W_0$$

::: {.d2l-note .rule}
$W_0 = 2$ s，$X_{\max} = 8$/s：拐点在 16。在 $c = 32$：仍是 8/s，每个
请求 4 s。
:::
:::

::: {.slide title="XW / c 检验客户端；X(c) 与 W(c) 显示服务器（XW / c Checks the Client; X(c) and W(c) Show the Server）"}
假服务器：每个请求 0.1 s，一次 8 个，因此 $X_{\max} = 80$/s 且
$c^* = 8$。

@!api-littles-fake

稳态窗口：从 $N$ 次完成中的第 $c$ 次到第 $(N-c)$ 次。
`little` = $XW/c$ 在窗口不处于稳态时离开 1；`sustained` =
平均在途 / $c$ 在循环的槽位空着时下降。
:::

::: {.slide title="检查：拐点在哪里？（Check: Where Is the Knee?）"}
[检查]{.kicker}

一台服务器在 2.7 s 内回答一个请求，并且至多每秒 12 个请求。
它的拐点在哪里？客户端在 128 个请求在途时应预期什么延迟？

::: {.fragment .fade-up}
- $c^* = X_{\max} W_0 = 12 \times 2.7 \approx 32$ 个请求在途。
- $W(128) = 128/12 \approx 10.7$ s，仍是同样的每秒 12 个请求。
:::
:::

::: {.slide title="直线在刚好超过 32 个在途时相遇；吞吐升到 64（The Lines Meet just above 32 in Flight; Throughput Rises until 64）"}
@!api-sweep-fit

Qwen3-4B，一块 RTX 4090，每条回复 64 个词元，两遍打乱。拐点
规则：效率 $E(c) = X W_0 / c$ 从该水平起低于 0.7。在
$c = 32$ 时拟合太尖锐：每秒 550 个词元，对照许诺的 750。
:::

::: {.slide title="服务器同时解码大约 45 条序列；其余等待（The Server Decodes about 45 Sequences at Once; the Rest Wait）"}
| 在途请求 $c$ | 16 | 32 | 64 | 128 |
|---|---|---|---|---|
| 同时解码，$X(W - \textrm{TTFT})$ | 15 | 28 | 46 | 42 |
| 首词元时间中位数（TTFT） | 0.15 s | 0.36 s | 0.45 s | 7.8 s |
| 平均延迟 $W$ | 3.1 s | 3.6 s | 5.2 s | 10.4 s |
| 每秒词元 | 330 | 550 | 800 | 750 |

::: {.d2l-note}
32 → 64 在途：吞吐增加超过 40%。64 → 128：没有，只有等待。
这是我们启动时那台服务器的接纳限度，缓存很小，**不是
GPU 的容量**。
:::

拟合的 $c^* \approx 33$ 假定空载的 2.7 s。满批量中的一条序列
解码 3.7 s：$12.4/\textrm{s} \times 3.7$ s $= 46$。

托管旗舰：$X(32)/X(1) \approx 30$，延迟平坦在 1.4 s。一个客户端
找不到大型提供商的拐点。
:::

::: {.slide title="三个准确率百分点在 100 道题上未分辨（Three Points of Accuracy Are Unresolved at 100 Problems）"}
100 道 GSM8K 测试题，提示中四个已解示例，温度 0，
关闭推理，8 个请求在途。

| 实验臂 | 准确率 | 95% 区间 |
|---|---|---|
| 旗舰，运行两次（副本 0 和 1） | 0.97 | 0.93 到 1.00 |
| Qwen3.8-27B | 0.94 | 0.89 到 0.98 |
| Qwen3-4B，本地 | 0.83 | 0.75 到 0.90 |

- **噪声底：**旗舰的两次副本在 2 道题上不同。
- 旗舰 − Qwen3.8-27B：0.03，配对区间 −0.01 到 0.08。
  **不一致**的题，只有一个实验臂解出的，以 4 比 1 分裂。
- 100 道题、80% 功效下的**最小可检测效应**：0.06。
- 两个托管模型 − 本地：已分辨（14 和 11 个点）。

[三条托管回复在 512 个词元的上限处被截断，并计为错误。]{.small}
:::

::: {.slide title="正确答案的价格相差四到六倍（The Price of a Correct Answer Differs Four- to Sixfold）"}
| 实验臂 | 每 1,000 个正确的美元 | 按标价 | 每个正确的 GPU 秒 |
|---|---|---|---|
| 旗舰（763 B 参数） | 0.09 | 0.15 | |
| Qwen3.8-27B | 0.55 | 0.55 | |
| Qwen3-4B，本地 | | | 1.3 |

- 为何：输出 0.66 对照每百万词元 2.20 美元；更短的
  回复；旗舰大约四分之三的提示词元按**缓存
  费率**，对提供商已保留的提示前缀的折扣。
- 参数多 27 倍的模型是更便宜的那个：稀疏
  混合专家，其大多数参数对任何一个词元都闲置。
- 本地：每 1,000 个正确 0.37 GPU 小时，在每小时 0.30 到 0.50
  美元时为 10 到 20 美分。在满服务器上大约 2 到 4 美分（一项估计）。
:::

::: {.slide title="温度 0 和随机种子并不使服务成为确定性的（Temperature 0 and a Seed Do Not Make a Service Deterministic）"}
三条提示，每条以相同设置发送许多次：

| 条件 | 每条提示的回复 | 不同文本 | 不同答案 |
|---|---|---|---|
| 旗舰，托管 | 20 | 5 到 7 | 1 |
| 本地服务器，没有别的在运行 | 5 | 1 到 2 | 1 |
| 本地服务器，8 个其他客户端 | 5 | 5 | 1 到 3 |

- 浮点加法不满足结合律，计算核按批量的形状选择其求和顺序。两个词元之间的接近并列会翻转。
- 本地、单独：后来的请求复用第一个的已缓存提示。其他
  运算，其他的最后几位。

::: {.d2l-note}
批量就是还有谁正在被服务。**随机种子固定采样器，而不固定
算术。**
:::
:::

::: {.slide title="API 扣下本章测量所需要的东西（An API Withholds What This Chapter's Measurements Need）"}
![](../img/mdl-lm-pretrained-api-lost.svg){height=390px}

提示离开机器，两份文件管辖回复：权重的
许可证和提供商的服务条款。一家提供商的条款
禁止发布性能数字：测量之前两份都要读。
:::

::: {.slide title="检查：闭源 API 之后哪些测量还在？（Check: Which Measurements Survive behind a Closed API?）"}
[检查]{.kicker}

四项测量：一段留出文本的每字节比特（其在模型下的负
对数似然）、带配对区间的准确率、激活
补丁（覆写一个激活并观察输出）、正确答案的
价格。

::: {.fragment .fade-up}
- 每字节比特：否。它需要给定文本的对数概率。
- 配对准确率：是。生成、提取、对配对结果做检验。
- 激活补丁：否。它需要激活。
- 正确答案的价格：是。用量乘以带日期的价格，再除以
  正确答案数。
:::
:::

::: {.slide title="收束（Wrap-up）"}
[收束]{.kicker}

- 响应是文本加上 `usage`；成本是用量乘以带日期的价格。
- 以改变响应的一切为键的缓存回放一次录制；
  服务仍是非确定性的（20 条中 5 到 7 条不同回复）。
- $XW = c$：本地服务器同时解码大约 45 条序列，并在 64 个在途时
  峰值接近每秒 800 个词元。
- 0.97 对照 0.94 未分辨；正确答案的价格相差
  四到六倍。
- 协议没有用于提示对数概率、激活或
  权重的字段。

**下一节：**编码器，它们为每段文本返回一个向量，这是任何聊天
端点都不做的。
:::
