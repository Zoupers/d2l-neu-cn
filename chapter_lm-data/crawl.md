# 从网页爬取中抽取文档（Document Extraction from Web Crawls）
:label:`sec_lm_crawl`

在浏览器里打开一篇新闻，你看到的是那篇文章。服务器送来的页面里还有更多东西：导航菜单、Cookie 横幅、一栏相关链接、页脚里的法律声明，文章内部或许还有一张表或一块代码。:numref:`chap_lm_pretrained` 的模型（model）大多是在这样的页面上训练的，而网页并不是以文本的形式到来。必须有什么来决定每一页的哪一部分才是文档（document）。

那个东西就是*抽取器*（extractor），一个把页面的 HTML 变成纯文本的程序，而且它的决定是终局的。它丢掉的一段，无论我们训练多久，模型都再也看不到。它留下的一份菜单，会被学成仿佛有人把它写成了散文。抽取（extraction）决定模型究竟能学到什么，发生在任何过滤器（filter）、去重（deduplication）或分词器（tokenizer）开口之前。

本节跟随 Common Crawl 的一份归档（archive）文件——几乎每一份开放预训练（pretraining）语料（corpus）背后的公开网页爬取（web crawl）——从原始字节走到带有清单（manifest）的文档，这份清单让任何人都能重建它们。沿途我们把三个抽取器与 Common Crawl 随归档一并发布的文本相比较，并对每一份留下的文档识别语言、归一化（normalization）字符（character），再去掉电子邮件地址。我们的参照是 FineWeb :cite:`Penedo.Kydlicek.BenAllal.ea.2024`，一份从同一归档文件建成的已发布语料，因此我们留下的每一条记录（record）旁边，都有一条生产流水线（pipeline）的文本。

```{.python .input #crawl-imports}
%%tab pytorch
import math
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from d2l import torch as d2l
```

```{.python .input #crawl-extras}
%%tab pytorch
import collections
import concurrent.futures
import gzip
import hashlib
import importlib.metadata
import io
import itertools
import json
import multiprocessing
import os
import pathlib
import re
import textwrap
import unicodedata
import warnings
import pandas as pd
from warcio.archiveiterator import ArchiveIterator
```

下面的一切都在 CPU 上几分钟内跑完；第一次运行还会下载归档的 256 MiB 及其 102 MB 的文本文件。给定钉扎（pin）的字节和软件包版本，每一步都是确定性的，最后一个单元把每一个数字对照已登记的副本核验。设置 `D2L_RERUN` 会让一次运行改为写出所列结果文件的新副本。

```{.python .input #crawl-config}
%%tab pytorch
CRAWL_MIB = 256  # bytes of the pinned WARC range read (multiple of 16)
LID_MIN = 0.65   # FineWeb's English threshold on the fastText score
N_WORKERS = min(8, os.cpu_count())
OFFLINE = os.environ.get('D2L_OFFLINE') == '1'  # only verified local bytes
ARTIFACTS = {  # name: (registered key, file a regeneration writes)
    'pin': ('lm-cc-warc-256m-v1', 'lm-cc-warc-256m-v1.pin.json'),
    'c0': ('lm-c0-docs-v1', 'lm-c0-docs-v1.jsonl.gz'),
    'crawl-results': ('lm-data-crawl-results-v1',
                      'lm-data-crawl-results-v1.json')}
RERUN = d2l.lm_rerun(ARTIFACTS)
print(f'CRAWL_MIB={CRAWL_MIB}, LID_MIN={LID_MIN}, N_WORKERS={N_WORKERS}, '
      f'OFFLINE={OFFLINE}, writing: {", ".join(sorted(RERUN)) or "none"}')
```

注册表里没有 Common Crawl 的字节。条目 `lm-cc-warc-256m-v1` 是一个*钉扎*：归档的 URL、我们读取的字节范围，以及它每一个 16 MiB 块的 SHA-256 哈希（hash）。字节来自 Common Crawl 的服务器，并留在本地缓存（cache）里：Common Crawl 并不为它归档的页面授予许可。本书只发布我们范围内那些记录的 FineWeb 文本（按 FineWeb 的 ODC-By 许可），以及计数、偏移（offset）与哈希的文件。第二个单元按修订（revision）钉扎整章的数据集（dataset）与模型。

```{.python .input #crawl-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-cc-warc-256m-v1'] = (  # pin only: URLs, sizes, SHA-256s
    d2l.LM_DATA_URL + 'lm-cc-warc-256m-v1.pin.json',
    '9444225da3dd569d00b801ad9ae1455431dc1b01')
d2l.DATA_HUB['lid.176.ftz'] = (  # fastText, 176 languages, CC BY-SA 3.0
    'https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz',
    '86d1b630ba55a5040231eda9fe24a7befdc411f2')
d2l.DATA_HUB['lm-data-fineweb-ref-v1'] = (  # FineWeb rows of the range, ODC-By
    d2l.LM_DATA_URL + 'lm-data-fineweb-ref-v1.parquet',
    '45d4bbfee8c77d9f7d8955de9d03933254c77aaf')
d2l.DATA_HUB['lm-c0-docs-v1'] = (  # c0 rows: ids, offsets, hashes; no text
    d2l.LM_DATA_URL + 'lm-c0-docs-v1.jsonl.gz',
    '90120ce99b35b51e0e77da6f2c94f2a5f3e5f24c')
d2l.DATA_HUB['lm-data-crawl-results-v1'] = (  # the section's measured values
    d2l.LM_DATA_URL + 'lm-data-crawl-results-v1.json',
    '92c91643a63f00e8e1cd666cad58e22c18eeb43c')
```

```{.python .input #crawl-sources}
%%tab pytorch
#@save
LM_DATA_SOURCES = {  # name: (kind, Hub repository, revision, licence)
    'fineweb': ('dataset', 'HuggingFaceFW/fineweb',
                '9bb295ddab0e05d785b879661af7260fed5140fc', 'odc-by'),
    'fineweb-edu': ('dataset', 'HuggingFaceFW/fineweb-edu',
                    '87f09149ef4734204d70ed1d046ddc9ca3f2b8f9', 'odc-by'),
    'fineweb-2': ('dataset', 'HuggingFaceFW/fineweb-2',
                  'af9c13333eb981300149d5ca60a8e9d659b276b9', 'odc-by'),
    'edu-annotations': ('dataset', 'HuggingFaceFW/fineweb-edu-llama3-annotations',
                        '72df4c92fb1b48beceb16016e8f695ec40a6c3a5', 'odc-by'),
    'finemath': ('dataset', 'HuggingFaceTB/finemath',
                 'e92b25a616738fe95dc186b64dfb19f9c8525594', 'odc-by'),
    'codeparrot-clean': ('dataset', 'codeparrot/codeparrot-clean',
                         '35a59fb025bc0a102f7d96eac09d145b896d487b', 'per-file'),
    'belebele': ('dataset', 'facebook/belebele',
                 '7899cdfa4e1e0d733fd77c848e2c273cb1d32be2', 'cc-by-sa-4.0'),
    'cosmopedia': ('dataset', 'HuggingFaceTB/cosmopedia',
                   '0ae6ec63f91742bd2d1eaef4f02232c55d719385', 'apache-2.0'),
    'mmlu': ('dataset', 'cais/mmlu',
             'c30699e8356da336a370243923dbaf21066bb9fe', 'mit'),
    'fineweb-edu-classifier': ('model', 'HuggingFaceFW/fineweb-edu-classifier',
                               '284663cbb2dabf9bda30d8f8cc49601251ee1631',
                               'apache-2.0')}
```

## 爬取归档（Crawl Archives）
:label:`subsec_lm_crawl_warc`

自 2008 年起，Common Crawl 一次又一次地爬取网页，近来每一两个月一次，每次几十亿页。它把每一次爬取发布成数以万计的 WARC 格式归档文件（Web ARChive，网页归档社区的一项标准）。一份 WARC 文件是一串*记录*，每一次抓取留下其中三条。一条 `request` 记录保存爬虫发出的 HTTP 请求（request），一条 `response` 记录保存服务器的整份回复，包括头部与正文，一条 `metadata` 记录保存爬虫关于这次抓取记下的内容。开头的一条 `warcinfo` 记录描述这次爬取本身。每条记录以一个头部开始，其中有唯一的记录编号、URL、日期以及随后内容的长度。

从每一份 WARC 文件，Common Crawl 再派生出两份。一份 WAT 文件以 JSON 保存每一页的元数据（metadata）与链接，一份 WET 文件则在 `conversion` 记录里保存纯文本，每一条都通过 `WARC-Refers-To` 头部指回它的响应（response）。一份 WET 文件大约是其 WARC 文件大小的十分之一，也是从一次爬取里取出文本最便宜的办法。若干早期语料用过它。我们会看到它留下了什么。

一项设计决定使这种格式易于抽样。每条记录作为自己的 gzip 成员被压缩，而一份 gzip 文件可以是成员的拼接，因此解压可以从任何一个成员边界开始。一个用 HTTP `Range` 请求向服务器要前 $n$ 个字节的客户端，得到的是一串完整记录，后面跟着一个被切口切开的成员。那最后一个成员必须被计数并丢掉，绝不能解析成半条记录。`iter_warc` 做的就是这件事。它逐个成员解压，解析每条记录的 WARC 头部，对响应再解析 HTTP 状态行与头部，并在 `stats` 里计数每一种记录类型。

```{.python .input #crawl-warc-def}
%%tab pytorch
#@save
WarcRecord = collections.namedtuple(
    'WarcRecord', 'id type url date status mime offset length headers body')

#@save
def iter_warc(source, n_bytes=None, types=('response',), *, stats=None):
    """Yield the WARC records of the given types (None: all) from a local
    path or a URL, reading only the first n_bytes (a Range request for a
    URL). Each gzip member is decompressed on its own; offset and length
    are the member's compressed byte range. A member cut off by the end of
    the input is not yielded: it is counted in stats['truncated'], beside
    one count per record type (stats is a dict the caller passes)."""
    for offset, length, raw in d2l._gzip_members(
            d2l._warc_chunks(source, n_bytes)):
        if raw is None:
            if stats is not None:
                stats['truncated'] = stats.get('truncated', 0) + 1
            continue
        rec = d2l._warc_parse(raw, offset, length)
        if stats is not None:
            stats[rec.type] = stats.get(rec.type, 0) + 1
        if types is None or rec.type in types:
            yield rec
```

`fetch_warc_range` 读取钉扎，按块请求字节，并在把每一块写入缓存之前，用它的哈希核验每一个 16 MiB 块。因此更短的前缀可以单独核验，中断的下载从第一个缺失的块接着进行。在 `D2L_OFFLINE=1` 时，该函数只使用已核验的本地副本，否则停下并给出获取一份副本的说明。

```{.python .input #crawl-fetch-def}
%%tab pytorch
#@save
def fetch_warc_range(pin='lm-cc-warc-256m-v1', n_bytes=None, cache_dir=None,
                     *, which='warc'):
    """Local path of the pinned Common Crawl bytes: which='warc' gives the
    first n_bytes of the pinned range (a multiple of the 16 MiB block; None
    for the whole range), fetched with Range requests and checked block by
    block against the pin's SHA-256s; which='wet' gives the whole WET file
    of the same segment, checked as one file. With D2L_OFFLINE=1 only a
    verified local copy is used. The bytes stay in cache_dir (default
    ../data/lm/cc); they are never committed or uploaded."""
    import pathlib
    with open(d2l.download_keyed(pin)) as f:
        spec = json.load(f)
    cache = pathlib.Path(cache_dir or os.path.join('..', 'data', 'lm', 'cc'))
    cache.mkdir(parents=True, exist_ok=True)
    offline = os.environ.get('D2L_OFFLINE') == '1'
    if which == 'wet':
        if n_bytes is not None:
            raise ValueError('the WET file is fetched and checked whole')
        return d2l._fetch_whole(spec['wet'], cache, offline)
    if which != 'warc':
        raise ValueError(f"which is 'warc' or 'wet', not {which!r}")
    warc, block = spec['warc'], spec['warc']['block_bytes']
    n_bytes = warc['n_bytes'] if n_bytes is None else n_bytes
    if n_bytes % block or not 0 < n_bytes <= warc['n_bytes']:
        raise ValueError(f'n_bytes must be a multiple of {block} up to '
                         f'{warc["n_bytes"]}')
    path = cache / f'{pin}.warc.gz'
    have = d2l._verified_blocks(path, warc['block_sha256'], block,
                                n_bytes // block)
    if have * block < n_bytes:
        if offline:
            raise RuntimeError(
                f'D2L_OFFLINE=1 and {path} holds {have} verified blocks of '
                f'{n_bytes // block}: run once with network access, or fetch '
                f'bytes 0-{n_bytes - 1} of {warc["url"]} into {path}')
        d2l._fetch_blocks(warc, path, have, n_bytes // block)
    return path
```

我们从一条记录开始。下一个单元解析该范围的前 4 MiB，并按它打印出的规则，选出第一条成功的 HTML 响应：它含有一张表或一块预格式化文本，并且被 FineWeb 留下。它用三种方式展示这条记录：把 HTML 画成其前 25 个元素的骨架，每一段文本换成其长度；把 WET 文本换成计数；以及 FineWeb 从同一条记录抽取的文本。我们不打印自己从爬取中得到的任何文本，只打印 FineWeb 的文本，其许可允许我们展示它。

```{.python .input #crawl-opening}
%%tab pytorch
path = d2l.fetch_warc_range(n_bytes=16 * 2**20)  # block 0, SHA-256 checked
head_stats = {}
head = list(d2l.iter_warc(path, n_bytes=4 * 2**20, types=None,
                          stats=head_stats))
print('records in the first 4 MiB:',
      ', '.join(f'{k} {v}' for k, v in head_stats.items()))
fineweb = pd.read_parquet(d2l.download_keyed('lm-data-fineweb-ref-v1')
                          ).set_index('id')

def pick(records):
    """First HTTP-200 HTML response with a <pre> or <table> element, at
    least 2,000 characters of trafilatura text and a FineWeb row."""
    for r in records:
        if (r.type, r.status, r.mime) != ('response', 200, 'text/html') or \
                r.id not in fineweb.index:
            continue
        page = d2l.decode_body(r.body, r.headers)[0]
        text = (d2l.extract_text(page, url=r.url)
                if re.search(r'<(pre|table)\b', page, re.I) else None)
        if text and len(text) >= 2000:
            return r, page, text

found, where = pick(head), 'the first 4 MiB'
if found is None:
    found, where = (pick(d2l.iter_warc(path, n_bytes=16 * 2**20)),
                    'the first 16 MiB block')
record, page, ours_text = found
print(f'rule: first HTTP-200 text/html response with <pre> or <table>,\n'
      f'  >= 2,000 characters of trafilatura text and a FineWeb row; found in '
      f'{where}')
print(f'record {record.id}\n  {record.url}\n')
print(f'(1) HTML: {len(record.body):,} bytes; first 25 elements of <body>:')
print('\n'.join(d2l.html_skeleton(page, 25)))
wet_record = next(r for r in d2l.iter_warc(d2l.fetch_warc_range(which='wet'),
                                    types=('conversion',))
           if r.headers.get('WARC-Refers-To') == record.id)
lines = wet_record.body.decode('utf-8').splitlines()
short = [len(l.strip()) < 30 for l in lines]
run = max(len(list(g)) for k, g in itertools.groupby(short) if k) \
    if any(short) else 0
print(f'\n(2) WET text: {sum(map(len, lines)):,} characters in {len(lines)} '
      f'lines, {np.mean(short):.0%} of them under 30 characters;\n'
      f'  longest run of short lines (a menu signature): {run}')
fw = fineweb.loc[record.id, 'text']
mask = lambda t: re.sub(r'\S+@\S+|\b(?:\d{1,3}\.){3}\d{1,3}\b', '<PII>',
                        t or '')  # FineWeb replaced emails and IPv4s too
f1 = d2l.char_ngram_f1(mask(ours_text), mask(fw))[2]
print(f'\n(3) FineWeb text: {len(fw):,} characters; our trafilatura text: '
      f'{len(ours_text):,} characters;\n  character-5-gram F1 against FineWeb '
      f'{f1:.2f}')
print('first 300 characters of FineWeb\'s text:')
print(textwrap.fill(repr(fw[:300]), 96, initial_indent='  ',
                    subsequent_indent='  '))
print('(text: FineWeb, HuggingFaceFW/fineweb CC-MAIN-2025-05, ODC-By 1.0)')
```

在读那三种视图之前，先看记录计数。前 4 MiB 里有 285 条响应，以及 572 条根本不是文档的记录：请求、元数据以及这次爬取的描述。一条按记录计数的流水线，会把自己的语料夸大三倍。

这条记录是 Apache HTTP Server 手册中关于安全的一页。它的 URL 含有 `zh-cn`，文本却是英语，FineWeb 也把它当作英语留下：URL 并不能指示一页的语言。骨架把模板文本（boilerplate）变得可见。正文以五个短链接开头（手册的菜单栏），接着是一行 30 个字符、一个标志，以及另外五个链接组成的路径（面包屑），然后才是第一个标题。WET 文本显示出那种模板文本的签名。它 127 行里有三分之一短于 30 个字符，并有连续六行如此，这正是布局消失之后菜单的样子。FineWeb 的文本从那行 30 个字符的 “Apache HTTP Server Version 2.4” 开始，然后接着文章。菜单、面包屑，以及说来奇怪的标题 “Security Tips” 都不见了。我们自己的 trafilatura 文本与 FineWeb 的文本一致到字符 5 元语法（character-5-gram）F1 为 0.96，即两份文本各自五字符子串在对方中被找到的份额的调和平均（harmonic mean）。WET 文本比 FineWeb 的文本大约长 3,000 个字符。

我们的读取器短到可以读完，又新到不能轻信。网页归档所用的库 `warcio` 充当对照：在同样的 4 MiB 上，两者必须给出相同的记录，具有相同的编号、类型、偏移、长度与正文哈希。

```{.python .input #crawl-warcio-oracle}
%%tab pytorch
with open(path, 'rb') as f:
    it = ArchiveIterator(io.BytesIO(f.read(4 * 2**20)))
    theirs = []
    try:
        for r in it:
            body = hashlib.sha256(r.raw_stream.read()).hexdigest()
            offset = it.get_record_offset()
            it.read_to_end(r)
            theirs.append((r.rec_headers.get_header('WARC-Record-ID'),
                           r.rec_type, offset, it.get_record_length(), body))
    except Exception:  # warcio may raise inside the cut-off member
        pass
mine = [(r.id, r.type, r.offset, r.length, hashlib.sha256(r.body).hexdigest())
        for r in head]
same = sum(a == b for a, b in zip(mine, theirs))
print(f'{same}/{len(mine)} records identical (id, type, offset, length, '
      f'body SHA-256);\nwarcio also yields {len(theirs) - len(mine)} partial '
      f'record(s) from the cut-off member,\n  which iter_warc counts as '
      f'truncated ({head_stats.get("truncated", 0)})')
assert same == len(mine) and len(theirs) - len(mine) == head_stats.get(
    'truncated', 0)
```

全部 857 条完整记录一致。唯一的差别是被切口切开的那个成员：warcio 把它作为一条被截短的记录交给调用者，一条信任它的流水线会存下半页。`iter_warc` 则把它计为截断（truncated）。

现在看整个范围，256 MiB，略少于该文件的四分之一。

```{.python .input #crawl-scan}
%%tab pytorch
path = d2l.fetch_warc_range(n_bytes=CRAWL_MIB * 2**20)
stats, index = {}, []
for r in d2l.iter_warc(path, n_bytes=CRAWL_MIB * 2**20, types=None,
                       stats=stats):
    index.append((r.id, r.type, r.url, r.date, r.status, r.mime, r.offset,
                  r.length, len(r.body)))
index = pd.DataFrame(index, columns=['id', 'type', 'url', 'date', 'status',
                                     'mime', 'offset', 'length', 'n_body'])
print(f'{CRAWL_MIB} MiB: {len(index):,} complete records, '
      f'{stats.get("truncated", 0)} truncated member at the cut')
print(index.type.value_counts().to_string(), '\n')
resp = index[index.type == 'response']
by_mime = resp.groupby(resp.mime.fillna('(none)')).agg(
    responses=('id', 'size'), status_200=('status', lambda s: (s == 200).sum()),
    median_body_bytes=('n_body', 'median'))
print(by_mime.sort_values('responses', ascending=False).head(6).to_string())
per_mib = len(resp) / CRAWL_MIB
print(f'\n{per_mib:.1f} responses per MiB; extrapolated to the whole '
      f'1,141,586,184-byte file:\n  about {per_mib * 1141586184 / 2**20:,.0f} '
      f'responses (assumes the prefix is representative)')
print('\nfirst 12 records (type, offset, compressed length):')
print(index[['type', 'offset', 'length']].head(12).to_string(index=False))
```

该范围有 29,195 条完整记录，其中 9,731 条是响应，而且每一条响应的状态都是 200：Common Crawl 把重定向（redirect）和错误放在单独的文件里。几乎全部，9,591 条，是 HTML 页面，正文中位数（median）大约 71 KB。前十二条记录显示出该文件的模式：一条 `warcinfo` 记录，然后每次抓取各有一条请求、一条响应和一条元数据记录，每一条都是从几百字节到几十千字节的单独成员。

最后一行算术值得怀疑。按每 MiB 38 条响应，整个文件大约会有 41,000 条响应，但这只在该范围能代表该文件时成立。前 4 MiB 已经说明这是一个真实的假定：它们有 285 条响应，大约每 MiB 71 条，若从它们外推，会预测该范围里大约有 18,000 条响应，几乎是它实际持有数目的两倍。

一次爬取也不是整个网页。它按爬虫自己的优先级抽样 URL，它漏掉登录、付费墙和 `robots.txt` 排除之后的页面，它只看见服务器送来的 HTML，而看不见 JavaScript 后来在浏览器里加上的内容。用 :numref:`sec_environment-and-distribution-shift` 的话说，由它建成的语料，是人们所写内容的一份偏移样本。

### 字符集与解码（Charsets and Decoding）
:label:`subsec_lm_crawl_charset`

响应正文是字节，而抽取器要的是字符。把每一份正文都按 UTF-8 解码，是显而易见的选择，也是一个无声的错误。以 Windows-1251 或 Shift-JIS 提供、却按 UTF-8 解码的页面，会变成替换字符（replacement character）（U+FFFD）；而以 Latin-1 解码的 UTF-8 页面，会变成错误的字母，却完全不报错。浏览器用一条证据链来解决这个问题，`d2l.decode_body` 也一样。它依次尝试 HTTP `Content-Type` 头部里写明的字符集（charset）、页面开头 4 KiB 里的 `<meta charset>` 声明，以及 `charset_normalizer` 软件包的统计检测器；只有到那时，它才回退到带替换的 UTF-8。若声明的字符集解码正文时每千个字符至多出现一个替换字符，就接受它，因为服务器有时会声明页面并未使用的字符集。该函数返回证据链的哪一环做出了决定，每一份文档的日志都记下它。在我们的范围上（下面的抽取单元打印这些计数），头部为 9,591 个 HTML 页面中的 8,606 个做出决定，meta 标签为 850 个，检测器为 125 个；10 个页面落到回退。

## 主体内容抽取（Main-Content Extraction）
:label:`subsec_lm_crawl_extract`

一页的大部分文本并不是它的内容。菜单、面包屑、Cookie 通知、分享按钮、相关文章列表和页脚构成*模板文本*，在一个站点的每一页上重复出现，而在它上面训练的模型会学会写菜单。主体内容抽取器试图留下文章、丢掉其余部分，它唯一的证据是页面的结构：哪些块很长，哪些主要由链接组成，哪些标签和类名包围着它们。我们对每一个 HTML 页面比较四种文本来源。

- **WET**，Common Crawl 自己的转换，留下全部可见文本，每个块一行。它完全没有主体内容检测。
- **trafilatura**（Barbaresi，2021）遍历文档树，按元素的文本长度、链接密度（link density）以及标签与类名为它们打分，当自己的结果看起来太短时，回退到更早的算法。RefinedWeb :cite:`penedo2023refinedweb` 与 FineWeb 用它抽取了文本。
- **Resiliparse**，来自 ChatNoir 网页搜索项目，为速度用 C++ 写成。DCLM（Li 及其同事，2024）通过在每一种文本上训练模型，把它与 trafilatura 和 WET 文本相比较。两个库给出的模型都比 WET 文本更好，幅度相近，而 DCLM 选择 Resiliparse，因为它快得多。
- **naive** 是我们自己的，它用四十行展示机制。它在块级标签处把页面切成块，计数每个块的字符以及其链接内部的字符，并留下至少有 40 个字符、其中至多三分之一是链接文本的块。一个至少有 15 个字符、通过同样链接检验的更短块，若位于某个留下的块的两个块之内，也会被留下，这样两段之间的短行就能存活。这条规则沿用 jusText 等较早模板文本去除器的链接密度启发式（heuristic），其阈值（threshold）是在任何测量之前选定的整数，并未调过。

```{.python .input #crawl-extract-def}
%%tab pytorch
#@save
NAIVE_BLOCK_TAGS = {'p', 'div', 'li', 'td', 'th', 'tr', 'pre', 'h1', 'h2',
                    'h3', 'h4', 'h5', 'h6', 'section', 'article', 'main',
                    'blockquote', 'ul', 'ol', 'table', 'header', 'footer',
                    'nav', 'aside', 'form'}

#@save
def naive_blocks(page):
    """The text blocks of a page, split at block-level tags, as (text,
    characters of link text) pairs; a <pre> block keeps its lines.
    Comments, <head>, scripts and styles are removed first."""
    import html
    page = re.sub(r'<!--.*?-->|<(head|script|style|noscript|template)\b'
                  r'.*?</\1\s*>', ' ', page, flags=re.S | re.I)
    blocks, parts, in_a, pre = [], [], 0, 0  # parts: (string, in a link)

    def flush():
        raw = ''.join(s for s, _ in parts)
        text = ('\n'.join(l.rstrip() for l in raw.strip('\n').splitlines())
                if pre else ' '.join(raw.split()))
        links = sum(len(s.strip()) for s, link in parts if link)
        if text:
            blocks.append((text, min(links, len(text))))
        parts.clear()

    for m in re.finditer(r'<(/?)([A-Za-z][\w:-]*)[^>]*>|(<|[^<]+)', page):
        close, tag, data = m.group(1), (m.group(2) or '').lower(), m.group(3)
        if data is not None:
            parts.append((html.unescape(data), in_a > 0))
        elif tag in d2l.NAIVE_BLOCK_TAGS:
            flush()  # a block tag, opening or closing, ends a block
            pre = max(0, pre + (tag == 'pre') * (-1 if close else 1))
        elif tag == 'a':
            in_a = max(0, in_a + (-1 if close else 1))
        elif tag == 'br':
            parts.append(('\n', False))
    flush()
    return blocks

#@save
def extract_text(html, method='trafilatura', url=None):
    """The main text of a page, or None. 'naive': blocks with at least 40
    characters of which at most a third is link text, plus their
    neighbours within two blocks that have at least 15 characters and pass
    the same link-density test; 'trafilatura' and 'resiliparse': the two
    libraries' main-content extraction."""
    import logging
    if method == 'naive':
        blocks = d2l.naive_blocks(html)
        dense = [len(t) >= 15 and l <= 0.33 * len(t) for t, l in blocks]
        core = [i for i, (t, l) in enumerate(blocks)
                if len(t) >= 40 and dense[i]]
        keep = sorted({j for i in core for j in range(i - 2, i + 3)
                       if 0 <= j < len(blocks) and dense[j]})
        text = '\n'.join(blocks[j][0] for j in keep)
    elif method == 'trafilatura':
        import trafilatura
        logging.getLogger('trafilatura').setLevel(logging.CRITICAL)
        text = trafilatura.extract(html, url=url, include_tables=True,
                                   favor_precision=False)
    elif method == 'resiliparse':
        from resiliparse.extract.html2text import extract_plain_text
        text = extract_plain_text(html, main_content=True)
    else:
        raise ValueError(f'unknown method {method!r}')
    return text if text and text.strip() else None
```

五个手工构造的页面作为固定样例（fixture），钉住朴素抽取器留下什么：一篇带菜单和侧栏的文章、一条论坛帖、一张表、一块代码，以及一个空页。那张表故意记录一次失败。它的单元格太短，不能成为块，因此抽取器留下表上方的句子，却丢掉了表。

```{.python .input #crawl-naive-fixtures}
%%tab pytorch
#@save
NAIVE_FIXTURES = {  # name: (HTML, the naive extractor's expected output)
    'article with sidebar': (
        '<html><body><nav><a href="/">Home</a> <a href="/news">News</a> '
        '<a href="/about">About us</a></nav><article><h1>Rain returns to '
        'the valley</h1><p>After eleven dry months the first storm of the '
        'season reached the valley on Tuesday night.</p><p>Farmers said '
        'the rain came too late for the barley but in time for the '
        'vines.</p></article><aside><ul><li><a href="/a">Most read: the '
        'new bridge opens</a></li><li><a href="/b">Weather for the '
        'weekend ahead</a></li></ul></aside></body></html>',
        'Rain returns to the valley\nAfter eleven dry months the first '
        'storm of the season reached the valley on Tuesday night.\nFarmers '
        'said the rain came too late for the barley but in time for the '
        'vines.'),
    'forum': (
        '<html><body><div class="post"><div class="user"><a href="/u/7">'
        'mira_k</a></div><div class="msg">Has anyone managed to compile '
        'the driver on the new kernel? It fails at the linking step for '
        'me.</div></div><div class="post"><div class="user"><a href="/u/9">'
        'ole</a></div><div class="msg">Yes, you need the headers package '
        'for your exact kernel version, then rebuild.</div></div>'
        '</body></html>',
        'Has anyone managed to compile the driver on the new kernel? It '
        'fails at the linking step for me.\nYes, you need the headers '
        'package for your exact kernel version, then rebuild.'),
    'table': (
        '<html><body><p>Monthly rainfall at the station, in millimetres, '
        'for the first quarter:</p><table><tr><th>Month</th><th>Rain</th>'
        '</tr><tr><td>January</td><td>82</td></tr><tr><td>February</td>'
        '<td>61</td></tr></table></body></html>',
        'Monthly rainfall at the station, in millimetres, for the first '
        'quarter:'),  # the cells are too short: the table is lost
    'pre': (
        '<html><body><p>The loop below sums the first hundred integers '
        'and prints the result:</p><pre>total = 0\nfor i in range(100):\n'
        '    total += i\nprint(total)</pre></body></html>',
        'The loop below sums the first hundred integers and prints the '
        'result:\ntotal = 0\nfor i in range(100):\n    total += i\n'
        'print(total)'),
    'empty': ('<html><head><title>x</title></head><body></body></html>',
              None)}

for name, (page, want) in d2l.NAIVE_FIXTURES.items():
    got = d2l.extract_text(page, method='naive')
    print(f'{name:22s} {"as expected" if got == want else "DIFFERS"}')
    assert got == want, (name, got)
```

现在看真实页面。下一个单元在八个工作进程（worker process）里，对该范围的每一条 HTML 响应运行三个抽取器，并按 `WARC-Refers-To` 接上 WET 文本。它还按 HTML 里的标记把每一页分到类别里。若一页有至少三行的 `<pre>` 或 `<code>` 块，它就是*代码*（code）；若一张表至少有四个单元格，它就是*表*（table）。若它在 MathML 注释、MathJax 脚本或图像的替代文本里持有 TeX，它就是*数学*（math）；若它没有这些，并且至少有 200 个字符的段落文本，它就是*散文*（prose）。一页可以属于多个类别。

```{.python .input #crawl-extract}
%%tab pytorch
html_rows = index[(index.type == 'response') & (index.status == 200) &
                  (index.mime == 'text/html')]
jobs = [(str(path), int(o), int(l))
        for o, l in zip(html_rows.offset, html_rows.length)]
d2l.download_keyed('lid.176.ftz')  # once, before the workers start
with concurrent.futures.ProcessPoolExecutor(
        N_WORKERS, mp_context=multiprocessing.get_context('spawn')) as ex:
    pages = list(ex.map(d2l.extract_page, jobs, chunksize=200))
wet, cld2 = {}, {}  # WET text and Common Crawl's CLD2 label by record id
ids = {p['id'] for p in pages}
for r in d2l.iter_warc(d2l.fetch_warc_range(which='wet'),
                       types=('conversion',)):
    rid = r.headers.get('WARC-Refers-To')
    if rid in ids:
        wet[rid] = r.body.decode('utf-8')
        cld2[rid] = r.headers.get('WARC-Identified-Content-Language', '')
for p in pages:
    p['texts']['wet'] = wet.get(p['id'])
EXTRACTORS = ['wet', 'naive', 'trafilatura', 'resiliparse']
CLASSES = ['prose', 'code', 'table', 'math']
sources = collections.Counter(p['charset_source'] for p in pages)
print(f'{len(pages):,} HTTP-200 HTML responses; charset from: '
      + ', '.join(f'{k} {v:,}' for k, v in sources.most_common()))
print('pages per class (a page may be in several):',
      {c: sum(c in p['struct']['classes'] for p in pages) for c in CLASSES})
print(pd.DataFrame({
    'empty output': [np.mean([not p['texts'][m] for p in pages])
                     for m in EXTRACTORS],
    'documents/s per core': [None] + [len(pages) / sum(
        p['secs'][m] for p in pages) for m in EXTRACTORS[1:]]},
    index=EXTRACTORS).round(3).to_string())
print(f'(WET has no conversion record for {len(pages) - len(wet):,} pages)')
```

其中两个计数值得再看一眼。WET 对其中 151 页没有转换记录，因此它不只是同一批页面的更粗糙文本，而是另一组页面；任何比较都必须按记录编号连接，并计数缺失的那些。数学很少见：9,591 页里有 12 页，代码也不多见，只有 79 页。相比之下，表出现在六页中的一页。速度相差一个数量级以上：Resiliparse 比 trafilatura 快十倍以上，朴素抽取器则快数倍。

### 代码、表与数学（Code, Tables and Mathematics）
:label:`subsec_lm_crawl_structure`

没有正确答案，我们怎样给抽取器打分？手工标注数千页的主体内容做不到，而把某一个抽取器当作参照，会按定义把它封为冠军。因此我们对照只从 HTML 读出的字符串测量召回率（recall），不涉及任何抽取器（`d2l.structure_recall`）：

- *代码召回率*：页面代码块的行出现在输出中的份额；
- *表召回率*：在输出中找到的表单元格（3 到 200 个字符）的份额；
- *数学召回率*：在输出中找到的页面 TeX 字符串的份额；
- *散文召回率*：在输出中找到的页面段落五字符子串的份额（导航、页眉、页脚、旁注和表单元素之外、至少 100 个字符的 `<p>` 元素）。

单靠召回率会奖励留下一切，因此我们加上一个*精确率代理*（precision proxy）：输出字符中，落在页面内容元素所出现行上的份额（段落、代码、表、标题，以及并非主要由链接组成的列表项，全部位于导航及其同类之外）。这是一个宽松的代理。一行只要出现在内容文本的任何地方，就算作内容，因此像 “Home” 这样的短菜单项可能偶然匹配。这种偏差有利于 WET 和朴素抽取器，它们留下最多这类行，因此只会抬高它们的得分（score）。

有一个弱点应当直说。上面的定义——100 个字符的段落、200 个字符的散文页，以及精确率代理背后的内容元素——是在看着同一样本的页面时定下的。它们没有被留出（held out），另一个样本或许会提示别的阈值。

```{.python .input #crawl-metrics-def}
%%tab pytorch
#@save
def structure_recall(html, text):
    """Recall of a page's structural content in an extracted text: the
    share of code lines, table cells and mathematics strings found in it,
    the character-5-gram recall of the <p> text ('prose'), and a precision
    proxy, the share of the text's characters on lines found in the page's
    content elements. html is a page or its html_structure; a class absent
    from the page gives None, and an empty text recalls nothing."""
    s = html if isinstance(html, dict) else d2l.html_structure(html)
    text = text or ''
    flat, nows = d2l._ws(text), d2l._nows(text)
    out = {}
    out['code'] = (np.mean([l in flat for l in s['code']])
                   if s['code'] else None)
    for c in ('table', 'math'):
        out[c] = np.mean([x in nows for x in s[c]]) if s[c] else None
    grams = lambda t: {t[i:i + 5] for i in range(len(t) - 4)}
    P = grams(s['prose'].replace('\n', ''))
    out['prose'] = len(P & grams(nows)) / len(P) if P else None
    lines = [d2l._nows(l) for l in text.splitlines()]
    total = sum(map(len, lines))
    out['precision'] = (sum(len(l) for l in lines if l in s['content'])
                        / total if total else None)
    return {k: (None if v is None else float(v)) for k, v in out.items()}
```

评估页面的选择不咨询任何抽取器。我们在从 HTML 读出的内容文本上运行 :numref:`subsec_lm_crawl_lid` 中用于语言识别（language identification）的识别器，并留下得分为至少 0.65 的英语页面。若像语料稍后会做的那样，按 trafilatura 输出的语言来选，就会恰好丢掉 trafilatura 什么也不返回的那些页。缺失或空的输出在每一项度量上都得 0 分。许多页面来自同一个站点并共享其模板，因此区间来自 :numref:`sec_lm_eval_suites` 的聚类自助法（clustered bootstrap），以注册域（registered domain）为聚类：一个站点的一百个套用模板的页面算作一次抽取，而不是一百次。少于 30 页或 30 个域的类别没有区间。由于抽取器是确定性的，对页面和域的自助法就是关于噪声的全部陈述。

```{.python .input #crawl-recall}
%%tab pytorch
ev = [p for p in pages if p['html_lang'][0] == 'en'  # language of the HTML,
      and p['html_lang'][1] >= LID_MIN]             # not of any extractor
rows = []
for p in ev:
    dom = d2l.registered_domain(p['url'])
    for m in EXTRACTORS:  # a missing or empty output recalls nothing
        rows.append(dict(id=p['id'], domain=dom, extractor=m,
                         classes=p['struct']['classes'],
                         **d2l.structure_recall(p['struct'], p['texts'][m])))
rec = pd.DataFrame(rows)
in_c0 = sum(p['c0']['drop'] is None for p in ev)
print(f'{len(ev):,} pages English by their HTML ({in_c0:,} of them in c0);\n'
      'missing or empty output, scored 0: ' + ', '.join(
          f'{m} {sum(not p["texts"][m] for p in ev)}' for m in EXTRACTORS))

def interval(values, cluster, paired=None):
    """Mean with a 95% domain-clustered interval, or None (n too small)."""
    if len(values) < 30 or len(set(cluster)) < 30:
        return None
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        if paired is None:
            return d2l.bootstrap_ci(values, cluster=cluster)
        return d2l.paired_bootstrap(values, paired, cluster=cluster)

recall, deltas = [], []
for c in CLASSES:
    sub = rec[rec.classes.map(lambda cl: c in cl)]
    wide = sub.pivot(index='id', columns='extractor', values=c)
    doms = sub.drop_duplicates('id').set_index('id').domain
    for m in EXTRACTORS:
        v = wide[m].dropna()
        ci = interval(v.to_numpy(), doms[v.index].to_numpy())
        recall.append(dict(cls=c, extractor=m, n=len(v),
                           domains=doms[v.index].nunique(), mean=v.mean(),
                           lo=ci.ci[0] if ci else np.nan,
                           hi=ci.ci[1] if ci else np.nan))
    for a, b in [('trafilatura', 'resiliparse'), ('naive', 'trafilatura')]:
        both = wide[[a, b]].dropna()
        d = interval(both[a].to_numpy(), doms[both.index].to_numpy(),
                     paired=both[b].to_numpy())
        deltas.append(dict(cls=c, pair=f'{a} - {b}', n=len(both),
                           diff=both[a].mean() - both[b].mean(),
                           lo=d.ci[0] if d else np.nan,
                           hi=d.ci[1] if d else np.nan,
                           p=d.p_two_sided if d else np.nan))
recall, deltas = pd.DataFrame(recall), pd.DataFrame(deltas)
full = {p['id'] for p in ev  # pages where every extractor returned text
        if all(p['texts'][m] and p['texts'][m].strip() for m in EXTRACTORS)}
prec = []
for m in EXTRACTORS:
    v = rec[(rec.extractor == m) & rec.id.isin(full)].dropna(
        subset=['precision'])
    ci = interval(v.precision.to_numpy(), v.domain.to_numpy())
    prec.append(dict(extractor=m, n=len(v), mean=ci.mean, lo=ci.ci[0],
                     hi=ci.ci[1]))
prec = pd.DataFrame(prec)

fig, axes = d2l.plt.subplots(1, 2, figsize=(9, 3.4),
                             gridspec_kw=dict(width_ratios=[2, 1]))
shown = recall.assign(lo=recall.lo.fillna(recall['mean']),  # n too small:
                      hi=recall.hi.fillna(recall['mean']))  # no interval
ticks = []
for c in CLASSES:
    r = recall[(recall.cls == c) & (recall.extractor == 'trafilatura')]
    ticks.append(f'{c} (n={r.n.iloc[0]}'
                 + (', too small)' if r.lo.isna().iloc[0] else ')'))
d2l.plot_intervals(ticks, {m: tuple(
    shown[shown.extractor == m].set_index('cls').loc[CLASSES, k].to_numpy()
    for k in ('mean', 'lo', 'hi')) for m in EXTRACTORS},
    'page class', 'recall', axes=axes[0])
d2l.plot_intervals(EXTRACTORS, {'precision proxy': (prec['mean'], prec.lo,
                                                    prec.hi)},
                   'extractor', 'precision proxy', axes=axes[1])
fig.tight_layout()
print(deltas.round(3).to_string(index=False))
```

左图按页面类别显示召回率，抽取器在表上差别最大。Resiliparse 找到大约 0.73 的表单元格，trafilatura 大约 0.61，成对差值为 $-0.12$，区间从 $-0.18$ 到 $-0.06$。朴素抽取器只找到 0.24，因为单元格太短，不能成为块，正如固定样例所预言。在散文上，两个库没有差别：各自找回略低于 0.9 的段落文本，成对区间包含 0。在代码上，44 个英语页面太少，无法把它们分开。数学是我们想测却测不成的：来自 2 个域的 4 个英语页面。一般爬取不是研究数学抽取的地方；FineMath 这类语料从为此选出的页面出发。

WET 几乎召回一切，因为它留下一切，右图显示它还留下了什么。它的精确率代理是 0.44，而三个抽取器是 0.60 到 0.64，因此 WET 一半以上的字符落在内容元素之外的行上。朴素抽取器是意外。它留下的段落文本比任何一个库都多，大约多 0.1，因为它没有 “这篇文章” 的概念，留下每一个稠密段落，无论它是否属于文章。它丢掉表，其精确率代理是三个抽取器中最低的。在两个库之间，对这个样本的判断是清楚的：凡是我们能把它们分开的地方，Resiliparse 至少与 trafilatura 一样好，并且快十倍以上。trafilatura 在代码上的领先（0.92 对 0.82）落在 44 页的噪声之内。

同一批记录的 FineWeb 文本提供第二种看法，而且必须仔细读。它不是真实（ground truth）。FineWeb 用 trafilatura 抽取它，因此与它一致，度量的是与 FineWeb 流水线的接近程度，一个照抄 trafilatura 错误的抽取器会得到满分。即便我们的 trafilatura 文本也不是 FineWeb 的。FineWeb 通过 datatrove 库运行 trafilatura，其默认值偏向精确率（precision）、去掉重复行并丢掉注释，而我们以 `favor_precision=False` 及其自身默认值调用 trafilatura，这些默认值会留下注释。FineWeb 还把电子邮件地址和公共 IP 地址换成固定占位符，因此我们在比较之前对两边都掩码地址；否则每一个被擦除的地址都会算作丢失的一行。我们按记录编号连接，从不按 URL，因为同一 URL 会在后来的爬取中再次被抓取，内容不同。

```{.python .input #crawl-fineweb-agree}
%%tab pytorch
by_id = {p['id']: p for p in pages}
in_range = fineweb[fineweb.url.isin(set(resp.url))]  # rows of the scanned part
ref, how = in_range.text[in_range.index.isin(list(by_id))], 'record id'
if len(ref) < 0.99 * len(in_range):  # fallback, a weaker match
    key = {(p['url'], p['c0']['row']['date']): p['id'] for p in pages}
    ref = pd.Series({key[(u, d)]: t for u, d, t in zip(
        in_range.url, in_range.date, in_range.text) if (u, d) in key})
    how = 'URL and date (weaker)'
joined = sorted(ref.index)  # our record ids of the pages FineWeb kept
print(f'{len(joined):,} of {len(in_range):,} FineWeb rows of this range '
      f'joined by {how}')
agree, masked = [], {}
for i in joined:
    p = by_id[i]
    cls = p['struct']['classes'] or ['none']
    for m in EXTRACTORS:  # a missing output (no WET record) is empty
        masked[i, m] = mask(p['texts'][m])
        prec_, rec_, f1 = d2l.char_ngram_f1(masked[i, m], mask(ref[i]))
        agree.append(dict(id=i, domain=d2l.registered_domain(p['url']),
                          extractor=m, cls=cls, f1=f1,
                          fineweb_only=1 - rec_, ours_only=1 - prec_))
agree = pd.DataFrame(agree)
summary = []
for m in EXTRACTORS:
    v = agree[agree.extractor == m]
    ci = interval(v.f1.to_numpy(), v.domain.to_numpy())
    summary.append(dict(extractor=m, n=len(v), f1=ci.mean, lo=ci.ci[0],
                        hi=ci.ci[1]))
summary = pd.DataFrame(summary)
print(summary.round(3).to_string(index=False))
split = (agree.explode('cls').groupby(['extractor', 'cls'])
         [['fineweb_only', 'ours_only']].mean().unstack('cls'))
print('\nshare of 5-grams only in FineWeb / only in ours, by page class:')
print(split.reindex(EXTRACTORS).round(2).to_string())
print('\nlines FineWeb kept and an extractor lost (FineWeb\'s text, ODC-By; '
      'addresses masked on both sides):')
for m in ['naive', 'resiliparse', 'trafilatura']:
    for i in joined:
        if not {'code', 'table'} & set(by_id[i]['struct']['classes']):
            continue
        out = d2l._ws(masked[i, m])
        lost = [l for l in mask(ref[i]).splitlines()
                if len(l) >= 40 and d2l._ws(l) not in out]
        if lost:
            print(textwrap.fill(f'{m}: {lost[0][:160]!r}', 96,
                                initial_indent='  ',
                                subsequent_indent='    '))
            break
print('(text: FineWeb, HuggingFaceFW/fineweb CC-MAIN-2025-05, ODC-By 1.0)')
```

该范围的全部 1,002 条 FineWeb 行都按记录编号接上。它们是 FineWeb 在全部过滤器之后留下的页面，大约十个 HTML 页面中的一个。trafilatura 与它们一致得最好，F1 为 0.92；朴素抽取器和 Resiliparse 达到 0.76 到 0.78，WET 为 0.63。按类别拆开，说明分歧在哪里：视类别而定，WET 的五字符子串有三分之一到五分之三在 FineWeb 的文本里无处出现，而 trafilatura 在散文页上是 0.08。末尾打印的那些行，是 FineWeb 留下而某个抽取器丢掉的行：一张应用规格表的一行，被朴素抽取器和 Resiliparse 都丢掉了；以及一条活动列表的一行，被我们自己的 trafilatura 运行丢掉了。这就是绝不能把一致读成准确率（accuracy）的原因。Resiliparse 比 trafilatura 召回了更多表文本，却与 FineWeb 更不一致，因为 FineWeb 的文本就是 trafilatura 的文本。

## 语言识别与归一化（Language Identification and Normalization）
:label:`subsec_lm_crawl_lid`

预训练语料在做任何别的事之前先按语言切开，因为此后的每一条规则，从质量过滤器（quality filter）到分词器，都按语言调过。标准工具是 fastText 的语言识别器（Joulin 及其同事，2017），它以一个不到 1 MB、覆盖 176 种语言的模型出现。它几乎是分类器（classifier）所能有的最简单形式。文本被切成词及其字符 $n$ 元语法（character $n$-gram），每一个被映射到一个嵌入（embedding）（$n$ 元语法经过一张固定大小的哈希表（hash table）），嵌入被平均，一个带 softmax 的线性层（linear layer）给出每种语言一个得分。超出 $n$ 元语法的词序被忽略，这就是它快到能在数十亿页上运行的原因。

得分是 softmax 的输出，人们很容易把它读成一页是英语的概率。它不是。它是模型对英语相对于另外 175 个标签（label）的偏好，而一页若一半是导航、一半是 Python 或一半是西班牙语，在这 176 个标签里就没有正确标签。FineWeb 在最高标签是英语且得分至少为 0.65 时留下一页，我们也一样。`detect_lang` 先把换行换成空格，因为 fastText 读取单行。

```{.python .input #crawl-lid-def}
%%tab pytorch
#@save
_LID_MODEL = []  # the fastText model, loaded once per process

#@save
def detect_lang(text, k=1):
    """The top k (language, score) pairs of fastText's 176-language
    identifier (lid.176.ftz) for a text; newlines become spaces first, as
    fastText reads one line."""
    if not d2l._LID_MODEL:
        import fasttext
        fasttext.FastText.eprint = lambda *args, **kwargs: None  # quiet load
        d2l._LID_MODEL.append(fasttext.load_model(
            str(d2l.download_keyed('lid.176.ftz'))))
    labels, scores = d2l._LID_MODEL[0].predict(text.replace('\n', ' '), k=k)
    return [(l.removeprefix('__label__'), min(float(s), 1.0))
            for l, s in zip(labels, scores)]
```

Common Crawl 用 CLD2——Chrome 浏览器的紧凑语言检测器——找到的语言给每一条 WET 记录打标签，因此我们可以用一个识别器核验另一个。下一个单元把八种最常见语言的两个标签交叉起来。然后它把英语阈值从 0.5 扫到 0.9，并在每一个值上计数我们留下的英语文档，以及其中有多少被 FineWeb 留下。末尾三个短字符串探查一个得分不是什么。

```{.python .input #crawl-lid}
%%tab pytorch
lid = {p['id']: d2l.detect_lang(p['texts']['trafilatura'])[0]
       for p in pages if p['texts']['trafilatura']}
assert all(lid[p['id']][0] == p['c0']['row']['lang'] and abs(
    lid[p['id']][1] - p['c0']['row']['lang_score']) < 1e-4
           for p in pages if p['id'] in lid)  # the workers agree
cld = {i: d2l._ISO639_3TO1.get(cld2[i].split(',')[0], cld2[i].split(',')[0]
                               or 'none') for i in lid if i in cld2}
top = [l for l, _ in collections.Counter(cld.values()).most_common(8)]
conf = pd.crosstab(pd.Series([cld[i] for i in cld], name='CLD2 (WET)'),
                   pd.Series([lid[i][0] if lid[i][0] in top else 'other'
                              for i in cld], name='fastText'))
print(conf.reindex(index=top, columns=top + ['other'], fill_value=0
                   ).to_string(), '\n')
en_scores = pd.Series({i: s for i, (l, s) in lid.items() if l == 'en'})
thresholds = np.round(np.arange(0.50, 0.91, 0.05), 2)
kept_en = [(en_scores >= t).sum() for t in thresholds]
in_fw = [en_scores[en_scores >= t].index.isin(joined).sum()
         for t in thresholds]
d2l.plot(thresholds, [kept_en, in_fw], 'fastText threshold on "en"',
         'English documents', legend=['kept', 'kept and in FineWeb'],
         legend_loc='upper right')
d2l.plt.axvline(LID_MIN, color='black', linestyle='--', linewidth=0.8)
k = list(thresholds).index(LID_MIN)
print(f'at {LID_MIN}: {kept_en[k]:,} English documents, {in_fw[k]:,} '
      f'({in_fw[k] / kept_en[k]:.0%}) of them in FineWeb')
for name, s in [
        ('sentence', 'The weather was cold so we stayed inside all day.'),
        ('code comment', 'x = load(path)  # The weather was cold so we '
                         'stayed inside all day\ny = x.sum()'),
        ('code-switched', 'The weather was cold, así que nos quedamos en '
                          'casa todo el día.')]:
    print(f'{name:14s}', [(l, round(sc, 2)) for l, sc in d2l.detect_lang(
        s, k=2)])
```

两个识别器大体一致：每一种语言都以对角线为主。最大的分歧很能说明问题。在 40 页上，CLD2 说是日语而 fastText 说是汉语，这两种语言共享许多字符；在 25 页上，CLD2 说是汉语而 fastText 说是英语。在 CLD2 称为英语的 82 页上，fastText 的最高标签是八种之外的一种语言。

在阈值 0.65 上，我们留下 3,288 份英语文档，FineWeb 留下了其中 997 份，大约 30%。其余的落到 FineWeb 后来的阶段：关于一份好文档长什么样的规则，以及对照爬取其余部分的去重，也就是 :numref:`sec_lm_quality_filtering` 与 :numref:`sec_lm_dedup` 的主题。曲线本身也有一个意外。把阈值从 0.5 升到 0.8，去掉我们 857 份英语文档，但 FineWeb 留下的那些里只有 14 份。低语言得分往往标出后来的过滤器反正会去掉的页面。只有在 0.8 以上，阈值才开始切掉完整流水线想要的页面。

三个字符串显示一个得分不是什么。一句普通的英语句子得 1.00。同一句话作为两行代码里的注释，英语仍得 0.98：识别器看见英语词并忽略代码，过滤器会把这段代码称为英语散文。一句从英语中途换成西班牙语的句子得到一个标签，西班牙语，得分为 0.90。得分度量的是对最高标签的置信度（confidence），而不是文本用该语言写成的份额。

### Unicode 归一化（Unicode Normalization）
:label:`subsec_lm_crawl_unicode`

同一段可见文本可以是不同的码点（code point）序列。字母 é 可以是一个码点 U+00E9，也可以是两个：`e` 后面跟着组合用锐音符 U+0301，一页可以用其中任何一种。Unicode 定义了*归一化形式*（normalization form），把这样的等价序列映射到一个代表（Unicode 标准附录 15）。NFC 把规范等价的序列组合起来：é 变成一个码点，韩文谚文字母变成音节，屏幕上什么也不变。NFKC 走得更远，还把*兼容*（compatibility）字符映射成普通字符：连字（ligature）ﬁ 变成 `fi`，x² 的上标变成 `2`，数学斜体 𝑥 变成 `x`，全角字母变成 ASCII。它读起来像一次清理，而这正是它的危险。一旦 x² 变成了 x2，一个公式或一个变量名就另有所指。

为什么还要归一化？回想 :numref:`sec_text-sequence`：字节级分词器（byte-level tokenizer）看见的是文本的 UTF-8 字节，而不是它的字符。组合后的 é 是两个字节 `C3 A9`，分解后的是三个字节 `65 CC 81`，因此两份看起来相同的文档会给出不同的词元（token）序列。每字节比特（bits per byte）是本章用来比较数据混合与分词器的度量，那时就会对同一文本按不同的字节计数来计算。本书遵循的规则很短：在任何分词器看见之前，对每一份文档应用一次 NFC，并在其后计数字节。下一个单元测量 NFC 与 NFKC 会在我们范围的英语文档里改变什么。

```{.python .input #crawl-unicode}
%%tab pytorch
en = [p for p in pages if p['c0']['drop'] is None]  # the c0 documents
docs_en = [p['texts']['trafilatura'] for p in en]
loss, changed = {}, {}
for form in ('NFC', 'NFKC'):
    changed[form] = [s for s in docs_en
                     if not unicodedata.is_normalized(form, s)]
    loss[form] = dict(  # code points: those the form maps on their own
        documents_changed=len(changed[form]),
        share=len(changed[form]) / len(docs_en),
        code_points_rewritten=sum(unicodedata.normalize(form, c) != c
                                  for s in changed[form] for c in s),
        length_change=sum(len(unicodedata.normalize(form, s)) - len(s)
                          for s in changed[form]))
print(pd.DataFrame(loss).T.round(3).to_string(), '\n')
nfkc = collections.Counter(c for s in changed['NFKC'] for c in s
                           if unicodedata.normalize('NFKC', c) != c)
print(pd.DataFrame([dict(
    code_point=f'U+{ord(c):04X} {unicodedata.name(c, "?")}',
    nfkc=repr(unicodedata.normalize('NFKC', c)), count=n,
    category=unicodedata.category(c)) for c, n in nfkc.most_common(10)]
    ).to_string(index=False), '\n')
nfc = lambda s: unicodedata.normalize('NFC', s)
assert all(nfc(nfc(s)) == nfc(s) for s in docs_en)  # NFC is idempotent
for name, ch in [('U+FFFD replacement', '�'), ('U+00A0 NBSP', '\xa0'),
                 ('U+200B zero-width space', '​'),
                 ('U+200D zero-width joiner', '‍'),
                 ('U+FEFF byte-order mark', '﻿')]:
    print(f'{name:26s} in {sum(ch in s for s in docs_en):5,} documents, '
          f'{sum(s.count(ch) for s in docs_en):7,} times')
```

NFC 不改变 3,288 份文档中的任何一份（断言核验了应用两次也不改变任何东西）：这个范围的英语文本已经是组合形式。NFKC 改变其中 619 份，即 19%，改写了 7,911 个码点。大多数改写是无害的。不换行空格变成空格，省略号变成三个点。再往下列表里，它们就不是了。英寸和弧秒的双撇变成两个撇，™ 变成字母 TM，汉语文本里的全角冒号和逗号变成 ASCII 标点。½ 和 ¼ 变成夹着分数斜线的数字，数学粗体字母变成普通字母，抹掉了或许是向量唯一标记的东西。不换行空格出现在 292 份文档里，还有 6 份文档仍带着 U+FFFD，那是字符集证据链没有抓住的解码失败。这个样本没有零宽连接符，但多语言语料有，而且在那里它们要紧：在天城文里，连接符选出辅音的半形，在表情符号里，它把一家人连成一个符号。一条剥掉 “不可见” 字符的规则会改变那些文本。NFC，并且只有 NFC，是本章的归一化。

## 个人数据、权利与清单（Personal Data, Rights and the Manifest）
:label:`subsec_lm_crawl_rights`

一次爬取持有人们放到公开页面上的任何东西：他们的电子邮件地址、电话号码和家庭住址，以及在论坛帖里，他们的健康状况。语料会重复它，而语言模型（language model）可以记住并再现它见过若干次的文本。其中一部分可以用规则去掉。电子邮件地址有固定形状，IP 地址也有，后者可以标识一个家庭。FineWeb 把两者都换成占位符，`scrub_pii` 也一样：它解析每一个候选 IP 地址，并留下私有、回环、文档与组播地址（192.168.1.1 不标识任何人）。姓名、街道地址，以及关于某人诊断的一句话，没有固定形状。没有正则表达式（regular expression）能找到它们，基于模型的检测器能找到其中一些，同时带来许多误报（false positive）。我们实现规则能做的事，而这是容易的那一部分。

```{.python .input #crawl-pii-def}
%%tab pytorch
#@save
PII_PATTERNS = {
    'email': re.compile(r'\b[A-Za-z0-9._%+-]+@(?:[A-Za-z0-9-]+\.)+'
                        r'[A-Za-z]{2,}\b'),
    'ip': re.compile(r'(?<![\w.:])(?:(?:\d{1,3}\.){3}\d{1,3}|'
                     r'(?:[0-9A-Fa-f]{1,4}:){7}[0-9A-Fa-f]{1,4}|'
                     r'(?:[0-9A-Fa-f]{1,4}:){1,6}:'
                     r'(?:[0-9A-Fa-f]{1,4}:){0,5}[0-9A-Fa-f]{1,4})'
                     r'(?![\w:]|\.\d)')}  # a sentence may end in a dot

#@save
def scrub_pii(text):
    """Replace email addresses by <EMAIL> and public IPv4 and IPv6
    addresses by <IP> (an address must parse; private, loopback,
    documentation and multicast ranges are kept); returns the text and
    the counts."""
    import ipaddress
    counts = {'email': 0, 'ip': 0}

    def email(m):
        counts['email'] += 1
        return '<EMAIL>'

    def ip(m):
        try:
            a = ipaddress.ip_address(m.group())
            public = a.is_global and not a.is_multicast
        except ValueError:
            return m.group()
        counts['ip'] += public
        return '<IP>' if public else m.group()

    text = d2l.PII_PATTERNS['email'].sub(email, text)
    return d2l.PII_PATTERNS['ip'].sub(ip, text), counts
```

两个正则表达式有多好？下面的固定样例持有 60 个带地址的字符串和 60 个不带地址的字符串，后者许多是故意选得看起来像地址。我们把它与规则一起写（句末地址的情形就来自它），因此它是规则匹配什么、漏掉什么的规格，而不是它们在网页文本上准确率的估计。它的召回率 1.0 由构造保证成立。

```{.python .input #crawl-pii}
%%tab pytorch
#@save
PII_FIXTURE = [  # (string, kind it holds: 'email', 'ip' or None)
    ('write to anna.berg@example.org for the slides', 'email'),
    ('Contact: j.smith+news@mail.example.co.uk', 'email'),
    ('send it to OPS@EXAMPLE.COM today', 'email'),
    ('reach me at li_wei99@uni-example.edu.cn', 'email'),
    ('Fragen an info@beispiel.de bitte', 'email'),
    ('(maria.garcia@correo.example.es)', 'email'),
    ('mailto:help-desk@example.net', 'email'),
    ('cc: bob@sub.domain.example.io, alice@example.ai', 'email'),
    ('Author: k.tanaka@example.jp', 'email'),
    ('reply to noreply@notifications.example.com', 'email'),
    ('email: first.last@company-example.com.', 'email'),
    ('<a href="mailto:press@example.org">press</a>', 'email'),
    ('orders: sales@shop.example.store', 'email'),
    ('my address is pat_2001@example.travel', 'email'),
    ('Ping x@example.dev if the build breaks', 'email'),
    ('Webmaster - webmaster@example.museum', 'email'),
    ('send CVs to jobs@example.careers', 'email'),
    ('Report abuse: abuse@isp.example.net', 'email'),
    ('questions -> q.and.a@forum.example.org', 'email'),
    ('Kontakt: m.mueller@firma-beispiel.at', 'email'),
    ('his email (tom.o@example.ie) was on the poster', 'email'),
    ('chair: prof.chen@cs.example.edu', 'email'),
    ('Email:support@example.com', 'email'),
    ('a.b.c.d@example.co', 'email'),
    ('Subscribe: list-request@lists.example.org', 'email'),
    ('billing@example.biz handles refunds', 'email'),
    ('user%host@example.com is an old relay form', 'email'),
    ('Send photos to editor@news.example.com.au', 'email'),
    ('Tel. 555-0100, mail: office@example.fr', 'email'),
    ('Questions? Ask ivan.petrov@example.ru', 'email'),
    ('server at 8.8.8.8 answered', 'ip'),
    ('Client IP: 203.0.114.7', 'ip'),
    ('ssh root@93.184.216.34', 'ip'),
    ('blocked 45.33.32.156 after 5 tries', 'ip'),
    ('origin=151.101.1.69;', 'ip'),
    ('ping 1.1.1.1 -c 4', 'ip'),
    ('from host 81.2.69.160 port 443', 'ip'),
    ('X-Forwarded-For: 66.249.66.1', 'ip'),
    ('the attack came from 185.220.101.4.', 'ip'),
    ('[23.45.67.89]', 'ip'),
    ('IP 104.16.132.229 resolved', 'ip'),
    ('nameserver 9.9.9.9', 'ip'),
    ('allowlist: 52.95.110.1', 'ip'),
    ('log line 17.253.144.10 - - [26/Jan/2025]', 'ip'),
    ('192.30.255.112 is listed', 'ip'),
    ('visit http://200.147.67.142/index', 'ip'),
    ('my VPS is 139.59.21.43', 'ip'),
    ('peer: 77.88.55.60', 'ip'),
    ('gateway (31.13.71.36)', 'ip'),
    ('upstream 140.82.112.3', 'ip'),
    ('AAAA 2a00:1450:4001:82a::200e', 'ip'),
    ('v6: 2606:4700:4700::1111', 'ip'),
    ('host 2620:fe::fe answers', 'ip'),
    ('2a03:2880:f12f:83:face:b00c:0:25de', 'ip'),
    ('from 2001:4860:4860::8888', 'ip'),
    ('addr 2a01:4f8:c17:1234::1', 'ip'),
    ('[2400:cb00:2048:1::c629:d7a2]', 'ip'),
    ('client 2a02:6b8::2:242 connected', 'ip'),
    ('route via 2600:1f18:6a3:4b00::12', 'ip'),
    ('ns 2001:500:2f::f', 'ip'),
    ('our router is at 192.168.1.1', None),
    ('the cluster uses 10.0.0.0/8 internally', None),
    ('localhost is 127.0.0.1', None),
    ('documentation range 192.0.2.15', None),
    ('link-local fe80::1ff:fe23:4567:890a', None),
    ('test net 198.51.100.7', None),
    ('private 172.16.254.3', None),
    ('loopback ::1 only', None),
    ('unique local fd12:3456:789a:1::1', None),
    ('example 2001:db8::ff00:42:8329', None),
    ('Upgrade to version 4.2.1.0 now', None),
    ('Changelog for 1.2.3.4 (stable)', None),
    ('build 5.15.0.91 of the kernel', None),
    ('SNMP OID 1.3.6.1.4.1.2021', None),
    ('section 3.4.1.2 of the standard', None),
    ('ISBN 978-0-306-40615-7', None),
    ('ISBN 0-306-40615-2 (paperback)', None),
    ('phone +1 555 0100 222', None),
    ('the score was 3.14.15.92 in the puzzle', None),
    ('logo@2x.png in the assets folder', None),
    ('icon@3x.webp for retina screens', None),
    ('follow @d2l_ai for updates', None),
    ('write to anna dot berg at example dot org', None),
    ('the domain example.com hosts it', None),
    ('price 1.299,00 EUR', None),
    ('coordinates 52.5200, 13.4050', None),
    ('date 2025.01.26', None),
    ('time 13:54:02', None),
    ('MAC 00:1A:2B:3C:4D:5E', None),
    ('C++ uses std::vector<int>', None),
    ('the ratio 16:9 screen', None),
    ('PEP 8 says @decorator first', None),
    ('the user name is root', None),
    ('256.300.1.2 is not an address', None),
    ('999.1.1.1 overflows', None),
    ('vector 1:2:3 notation', None),
    ('npm i pkg@1.2.3', None),
    ('git@github.com:org/repo.git', None),
    ('the hash a3f2:9c1e', None),
    ('Bible verse John 3:16', None),
    ('temperature 21.5 C', None),
    ('a.b@c', None),
    ('foo@bar', None),
    ('10.10.10.10 on the lab switch', None),
    ('the meeting is at 10.30', None),
    ('patent US 7,654,321 B2', None),
    ('IPv4 has 4.3 billion addresses', None),
    ('the CIDR 0.0.0.0/0 means everything', None),
    ('multicast 224.0.0.251 for mDNS', None),
    ('broadcast 255.255.255.255', None),
    ('shared address space 100.64.0.1', None),
    ('benchmark range 198.18.0.1', None),
    ('version v2.0.0.1-beta', None),
    ('model 7.1.2.3 of the router firmware', None),
    ('ISSN 0317-8471', None),
    ('the regex \\d+@\\w+', None),
    ('emoji :smile: in chat', None),
    ('call 0800 123 4567 for help', None),
    ('IBAN DE89 3704 0044 0532 0130 00', None),
    ('ISBN-13 978.3.16.148410.0', None)]

kinds = ['email', 'ip']
pred = [d2l.scrub_pii(s)[1] for s, _ in d2l.PII_FIXTURE]
table = []
for k in kinds:
    tp = sum(p[k] > 0 and t == k for p, (_, t) in zip(pred, d2l.PII_FIXTURE))
    fp = sum(p[k] > 0 and t != k for p, (_, t) in zip(pred, d2l.PII_FIXTURE))
    pos = sum(t == k for _, t in d2l.PII_FIXTURE)
    table.append(dict(pattern=k, positives=pos, recall=tp / pos,
                      precision=tp / max(tp + fp, 1), false_positives=fp))
print(f'{len(d2l.PII_FIXTURE)} fixture strings, '
      f'{sum(t is not None for _, t in d2l.PII_FIXTURE)} with personal data')
print(pd.DataFrame(table).round(3).to_string(index=False))
print('false positives:')
for hits, (fixture, kind) in zip(pred, d2l.PII_FIXTURE):
    if kind is None and any(hits.values()):
        print(f'  {fixture!r}')
scrub = [d2l.scrub_pii(unicodedata.normalize('NFC', p['texts']['trafilatura']))
         for p in en]
assert all(c == p['c0']['pii'] for (_, c), p in zip(scrub, en))
n_email = sum(c['email'] > 0 for _, c in scrub)
n_ip = sum(c['ip'] > 0 for _, c in scrub)
delta = sum(len(t.encode()) - len(unicodedata.normalize(
    'NFC', p['texts']['trafilatura']).encode())
            for (t, _), p in zip(scrub, en))
print(f'c0 ({len(en):,} English documents), rule matches (not checked by '
      f'hand):\n  emails in {n_email} documents, public IP addresses in '
      f'{n_ip};\n  {sum(c["email"] for _, c in scrub)} and '
      f'{sum(c["ip"] for _, c in scrub)} replaced; UTF-8 bytes changed by '
      f'{delta:+,}')
```

误报（false positive）才是有意思的输出。四个小于 256 的数用点连起来会被解析成地址，而这类地址大多是公共的，因此版本号、一次内核构建、一份标准的节号以及一个谜题得分都会被替换。网页设计者为高分辨率屏幕给图像起的名字 `logo@2x.png` 和 `icon@3x.webp` 看起来像电子邮件地址，git 地址 `git@github.com:org/repo.git` 也一样。它们每一个都是代码或文档，恰恰是模型应当逐字符学会的文本。在 3,288 份文档上，规则在 173 份文档里匹配到电子邮件（421 次替换），在 8 份里匹配到公共 IP 地址（27 次替换）；这些是规则匹配，没有经过手工核验。这些替换使语料缩短 6,625 个 UTF-8 字节，这是在计数字节之前先擦除的又一个理由。

个人数据是附着在一页上的一种权利；版权（copyright）和站点条款是另外的权利。Common Crawl 是一份归档。它在爬取时遵守 `robots.txt`，但并不为它存储的内容授予许可，一页公开并不使它的文本可以自由复制。站点所有者已经注意到了。*Consent in Crisis*（Longpre 及其同事，2024）审计了广泛使用的语料背后的 `robots.txt` 文件与服务条款。针对人工智能爬虫的限制在一年之内扩散开来，尤其是在提供大量有用文本、仍在积极维护的站点上。

因此权利作为工程输入进入流水线，就像任何其他字段一样。我们的每一份文档都记录它从哪里来：WARC 文件、其记录的字节偏移与长度、URL 以及抓取日期。一个许可字段、构建时核验的选择退出（opt-out）名单，以及一份删除日志，使一项请求可以执行。The Stack v2（Lozhkov 及其同事，2024）是一份源代码语料，它记录每一个文件的许可，并在每次发布前去掉选择退出的开发者的仓库。每一行都有字节偏移时，一次下架（takedown）请求就是删除一行，下一次重建就不再包含该页。本书对自己也适用同一规则：它不发布从爬取中抽取的文本，只发布钉扎、编号、偏移与哈希，笔记本（notebook）从 Common Crawl 的服务器重建文本。它打印的爬取文本是 FineWeb 的，由其作者按 ODC-By 发布。这些都不是法律意见；法律因国家而异，并且正在变化。

本节的一切都是英语，而这是一种选择，并不是必然。FineWeb-2（Penedo 及其同事，2025）对一千多种语言在 Common Crawl 上运行形状相同的流水线，并发现为英语调过的规则在别处会失败。它的语言识别器覆盖的语言远多于 fastText 的 176 种，其阈值按语言从得分分布来设定，其过滤器与去重也按语言调整。它的按语言页面会在 :numref:`sec_lm_tokenizers` 再次出现，那里一个分词器遇见十种语言。

### 清单（The Manifest）
:label:`subsec_lm_crawl_manifest`

本节的每一个数字都来自一个决定：哪些字节、哪种字符集、哪个版本的哪个抽取器、哪个阈值。一份不记录其决定的语料，无法重建、无法审计，也无法在下架之后更正。我们在两个层次上记录它们。每一份文档是一个 `d2l.Doc`，持有其文本、编号、URL、日期、语言与得分、其来源（`src`：WARC 文件、偏移与长度），以及一份对它做过什么的日志。语料整体由一份*清单*描述，一份模式（schema）为 `d2l-corpus/1` 的 JSON 文件（:numref:`tab_lm_crawl_manifest_schema`），本章其余部分会扩展它：:numref:`sec_lm_quality_filtering` 的过滤器，:numref:`sec_lm_dedup` 的去重，以及 :numref:`sec_lm_tokenizers` 的分词器、分片（shard）格式与划分（split）。

:语料清单，模式 `d2l-corpus/1`。本节填写来源与四个阶段；后面各节加入阶段以及最后三个字段。
:label:`tab_lm_crawl_manifest_schema`

| 字段 | 持有 | 本节中的例子 |
|:--|:--|:--|
| `schema`、`name` | 模式版本与语料名称 | `d2l-corpus/1`、`c0` |
| `sources[]` | `id`、`uri`、`revision`（内容哈希或提交）、`license`、`n_docs`、`bytes` | WARC 文件、其 SHA-256、9,731 条响应、268,435,456 字节 |
| `stages[]` | `name`、`impl`、`version`、`params`、`n_in`、`n_out`、`drops`（原因：计数）、`in_hash`、`out_hash`、`tokens_out` | 用 trafilatura 2.1.0 的 `extract`；`min_score` 为 0.65 的 `lang_id` |
| `tokenizer` | 文件、SHA-256、词表（vocabulary）大小、特殊词元（special token） | 直到 :numref:`sec_lm_tokenizers` 之前为空 |
| `format` | 词元数据类型（dtype）、文档结束编号、字节序 | 直到 :numref:`sec_lm_tokenizers` 之前为空 |
| `splits` | 每个划分：文档、词元以及带哈希的分片文件 | 直到 :numref:`sec_lm_tokenizers` 之前为空 |

文档被写成 gzip 压缩的 JSON 行，键已排序，gzip 头部没有时间戳，因此相等的文档给出相等的字节。

```{.python .input #crawl-doc-def}
%%tab pytorch
#@save
Doc = collections.namedtuple(
    'Doc', 'id url date text lang lang_score src log flags')

#@save
def write_docs(path, docs):
    """Write documents (Doc or dicts with Doc's fields) as gzip-compressed
    JSON lines, keys sorted and no time stamp in the gzip header, so equal
    documents give equal bytes."""
    with open(path, 'wb') as raw, gzip.GzipFile(
            filename='', mode='wb', fileobj=raw, mtime=0) as f:
        for d in docs:
            row = d._asdict() if hasattr(d, '_asdict') else dict(d)
            f.write((json.dumps(row, ensure_ascii=False, sort_keys=True)
                     + '\n').encode('utf-8'))

#@save
def read_docs(path):
    """The documents of a file written by write_docs, as a list of Doc
    (fields missing from a row are None)."""
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    return [d2l.Doc(**{k: r.get(k) for k in d2l.Doc._fields}) for r in rows]

#@save
def docs_hash(docs):
    """SHA-256 over the sorted (id, SHA-256 of the text) pairs: the content
    of a document set, independent of its order. Takes Doc-like objects,
    dicts or (id, text) pairs."""
    def pair(d):
        if isinstance(d, dict):
            return d['id'], d['text']
        if hasattr(d, 'text'):
            return d.id, d.text
        return d[0], d[1]
    keys = sorted((str(i), hashlib.sha256((t or '').encode('utf-8'))
                   .hexdigest()) for i, t in map(pair, docs))
    h = hashlib.sha256()
    for i, t in keys:
        h.update(f'{i}\t{t}\n'.encode('utf-8'))
    return h.hexdigest()
```

两条规则使清单可以核验。第一，每一个阶段都要平衡：进入的每一份文档要么离开，要么被记到恰好一个丢掉它的原因上，

$$n_\textrm{in} = n_\textrm{out} + \sum_r \textrm{drops}_r,$$

而若干条规则都会丢掉的文档，被记到该阶段顺序中的第一条上。因此顺序是该阶段的一个参数（parameter），因为它改变计数。第二，清单有一种规范字节形式：键已排序、没有空格、浮点数四舍五入到四位小数、没有时间戳、没有绝对路径。于是它的 SHA-256 命名这份语料，做出相同决定的两次构建在任何机器上都产生相同的哈希。时间戳，或像 `/home/user/data` 这样的路径，会使每一次构建都独一无二，哈希也就没用了，这就是 `canonical_json` 拒绝绝对路径的原因。一组文档的内容有自己的哈希，`docs_hash`：对文档编号与文本哈希的有序对做 SHA-256。它忽略文档的顺序，并随任何文本的任何一个字节而改变。

```{.python .input #crawl-manifest-def}
%%tab pytorch
#@save
class CorpusManifest:
    """The provenance of a corpus (schema d2l-corpus/1): its sources, the
    stages that turned them into documents, and, once tokenized, the
    tokenizer, the shard format and the splits. Each stage satisfies
    n_in == n_out + sum(drops), a document being charged to the first rule
    that drops it. The canonical JSON has sorted keys, no spaces, floats
    rounded to 4 decimals and no absolute paths; sha256() hashes it."""
    SCHEMA = 'd2l-corpus/1'

    def __init__(self, name, sources=None, stages=None, tokenizer=None,
                 format=None, splits=None):
        self.name, self.tokenizer, self.format = name, tokenizer, format
        self.sources, self.stages = list(sources or []), list(stages or [])
        self.splits = splits

    def add_source(self, id, uri, revision=None, license=None, n_docs=None,
                   bytes=None, **extra):
        self.sources.append(dict(id=id, uri=uri, revision=revision,
                                 license=license, n_docs=n_docs,
                                 bytes=bytes, **extra))
        return self

    def add_stage(self, name, params, n_in, n_out, drops, in_hash, out_hash,
                  *, impl=None, version=None, tokens_out=None):
        drops = {str(k): int(v) for k, v in (drops or {}).items()}
        if n_in != n_out + sum(drops.values()):
            raise ValueError(f'stage {name}: n_in {n_in} != n_out {n_out} '
                             f'+ drops {sum(drops.values())}')
        self.stages.append(dict(
            name=name, impl=impl, version=version, params=params,
            n_in=int(n_in), n_out=int(n_out), tokens_out=tokens_out,
            drops=drops, in_hash=in_hash, out_hash=out_hash))
        return self

    def to_dict(self):
        return dict(schema=self.SCHEMA, name=self.name, sources=self.sources,
                    stages=self.stages, tokenizer=self.tokenizer,
                    format=self.format, splits=self.splits)

    def canonical_json(self):
        def clean(x, where):
            if isinstance(x, float):
                if x != x or x in (float('inf'), float('-inf')):
                    raise ValueError(f'{where}: {x} has no JSON form')
                return round(x, 4)
            if isinstance(x, (np.integer, np.floating, np.bool_)):
                return clean(x.item(), where)
            if isinstance(x, str) and (x.startswith('/') or
                                       re.match(r'[A-Za-z]:\\', x)):
                raise ValueError(f'{where}: absolute path {x!r}')
            if isinstance(x, dict):
                return {str(k): clean(v, f'{where}.{k}')
                        for k, v in x.items()}
            if isinstance(x, (list, tuple)):
                return [clean(v, f'{where}[{i}]') for i, v in enumerate(x)]
            return x
        return json.dumps(clean(self.to_dict(), 'manifest'), sort_keys=True,
                          separators=(',', ':'), ensure_ascii=False)

    def sha256(self):
        return hashlib.sha256(self.canonical_json().encode('utf-8')
                              ).hexdigest()

    def save(self, path):
        """Write the canonical JSON, so the file's SHA-256 is sha256()."""
        with open(path, 'wb') as f:
            f.write(self.canonical_json().encode('utf-8'))
        return path

    @classmethod
    def load(cls, path):
        with open(path, encoding='utf-8') as f:
            d = json.load(f)
        if d.get('schema') != cls.SCHEMA:
            raise ValueError(f'{path}: schema {d.get("schema")!r}, '
                             f'expected {cls.SCHEMA}')
        return cls(d['name'], d.get('sources'), d.get('stages'),
                   d.get('tokenizer'), d.get('format'), d.get('splits'))

    def to_card(self):
        """A Markdown dataset card generated from the manifest alone."""
        lines = [f'# Dataset card: {self.name}', '',
                 f'Schema `{self.SCHEMA}`, manifest SHA-256 '
                 f'`{self.sha256()[:16]}…`.', '', '## Sources', '',
                 '| id | uri | revision | license | documents | bytes |',
                 '|---|---|---|---|---|---|']
        for s in self.sources:
            lines.append('| ' + ' | '.join(str(s.get(k, '')) for k in (
                'id', 'uri', 'revision', 'license', 'n_docs', 'bytes')) + ' |')
        lines += ['', '## Processing stages', '',
                  '| stage | implementation | in | out | dropped (reason: count) |',
                  '|---|---|---|---|---|']
        for s in self.stages:
            impl = ' '.join(str(v) for v in (s.get('impl'), s.get('version'))
                            if v)
            drops = ', '.join(f'{k}: {v}' for k, v in s['drops'].items()
                              ) or '—'
            lines.append(f'| {s["name"]} | {impl or "—"} | {s["n_in"]} | '
                         f'{s["n_out"]} | {drops} |')
        if self.tokenizer:
            lines += ['', '## Tokenizer', '', '```',
                      json.dumps(self.tokenizer, sort_keys=True), '```']
        if self.format:
            lines += ['', '## Format', '', '```',
                      json.dumps(self.format, sort_keys=True), '```']
        if self.splits:
            lines += ['', '## Splits', '', '| split | documents | tokens | shards |',
                      '|---|---|---|---|']
            for k, v in sorted(self.splits.items()):
                lines.append(f'| {k} | {v.get("n_docs")} | {v.get("n_tokens")}'
                             f' | {len(v.get("shards", []))} |')
        return '\n'.join(lines) + '\n'
```

我们现在写出 *c0* 的清单，本章的第一份语料：该范围在用 trafilatura（FineWeb 的抽取器）抽取、按 FineWeb 的阈值做语言识别、NFC 以及擦除地址之后的英语文档。然后该单元检验哈希。清单必须经得起一次保存与一次加载，文档哈希必须经得起文档的一次排列（permutation），并在某一份文档的一个字符改变时改变。

```{.python .input #crawl-c0}
%%tab pytorch
with open(d2l.download_keyed('lm-cc-warc-256m-v1')) as f:
    pin = json.load(f)
resp = index[index.type == 'response']
c0 = {p['id']: p['c0'] for p in pages}
empty = [i for i, o in c0.items() if o['drop'] == 'empty']
nonempty = [p for p in pages if c0[p['id']]['drop'] != 'empty']
kept = [p for p in nonempty if c0[p['id']]['drop'] is None]
raw = lambda ps: [(p['id'], p['texts']['trafilatura']) for p in ps]
nfc_docs = [(p['id'], unicodedata.normalize('NFC', p['texts']['trafilatura']))
            for p in kept]
docs = [d2l.Doc(o['row']['id'], o['row']['url'], o['row']['date'], o['text'],
                o['row']['lang'], o['row']['lang_score'], o['row']['src'],
                o['row']['log'], None) for o in (c0[p['id']] for p in kept)]
m = d2l.CorpusManifest('c0')
m.add_source('cc-main-2025-05-00000', pin['warc']['url'],
             revision=pin['warc']['sha256'], n_docs=len(resp),
             bytes=CRAWL_MIB * 2**20, license='none granted (Common Crawl '
             'terms of use); text not redistributed')
m.add_stage('extract', dict(rules=['not_200', 'not_html', 'empty'],
                            charset_chain=['header', 'meta', 'detector',
                                           'fallback'],
                            include_tables=True, favor_precision=False,
                            versions={k: importlib.metadata.version(k) for k in
                                      ('lxml', 'justext', 'charset-normalizer')}),
            len(resp), len(nonempty), dict(
                not_200=int((resp.status != 200).sum()),
                not_html=int(((resp.status == 200) &
                              (resp.mime != 'text/html')).sum()),
                empty=len(empty)), pin['warc']['sha256'],
            d2l.docs_hash(raw(nonempty)), impl='trafilatura',
            version=importlib.metadata.version('trafilatura'))
m.add_stage('lang_id', dict(rules=['not_en', 'low_score'], label='en',
                            min_score=LID_MIN, model='lid.176.ftz',
                            model_sha1=d2l.DATA_HUB['lid.176.ftz'][1]),
            len(nonempty), len(kept), collections.Counter(
                c0[p['id']]['drop'] for p in nonempty if c0[p['id']]['drop']),
            d2l.docs_hash(raw(nonempty)), d2l.docs_hash(raw(kept)),
            impl='fasttext',
            version=importlib.metadata.version('fasttext-numpy2-wheel'))
m.add_stage('nfc', dict(form='NFC'), len(kept), len(kept), {},
            d2l.docs_hash(raw(kept)), d2l.docs_hash(nfc_docs),
            impl='unicodedata', version=unicodedata.unidata_version)
m.add_stage('pii', dict(patterns=sorted(d2l.PII_PATTERNS),
                        replace=dict(email='<EMAIL>', ip='<IP>')),
            len(kept), len(docs), {}, d2l.docs_hash(nfc_docs),
            d2l.docs_hash(docs), impl='d2l.scrub_pii')
print(pd.DataFrame([dict(stage=s['name'], n_in=s['n_in'], n_out=s['n_out'],
                         dropped=', '.join(f'{k} {v:,}' for k, v in
                                           s['drops'].items()) or '-')
                    for s in m.stages]).to_string(index=False))

cache = os.path.join('..', 'data', 'lm', 'c0')
os.makedirs(cache, exist_ok=True)
m.save(os.path.join(cache, 'c0-manifest.json'))
again = d2l.CorpusManifest.load(os.path.join(cache, 'c0-manifest.json'))
order = np.random.default_rng(0).permutation(len(docs))
last = docs[1].text[-1]
edited = docs[:1] + [docs[1]._replace(  # one character changed
    text=docs[1].text[:-1] + ('#' if last != '#' else '%'))] + docs[2:]
print(f'manifest {m.sha256()[:16]}…, after save and load '
      f'{again.sha256()[:16]}…;\ndocs_hash {d2l.docs_hash(docs)[:16]}…, '
      f'permuted {d2l.docs_hash([docs[i] for i in order])[:16]}…, '
      f'one byte edited {d2l.docs_hash(edited)[:16]}…')
assert again.sha256() == m.sha256()
assert d2l.docs_hash([docs[i] for i in order]) == d2l.docs_hash(docs)
assert d2l.docs_hash(edited) != d2l.docs_hash(docs)

rows = [c0[p['id']]['row'] for p in kept]  # WARC order, no text
C0_KEY, C0_FILE = ARTIFACTS['c0']
if 'c0' in RERUN:
    d2l.lm_save_rerun(C0_FILE, lambda f: d2l.write_docs(f, rows))
else:
    with gzip.open(d2l.lm_artifact(C0_KEY), 'rt', encoding='utf-8') as f:
        reg = [json.loads(line) for line in f]
    same = [(r['id'], r['text_sha256']) for r in reg] == [
        (r['id'], r['text_sha256']) for r in rows]
    print(f'against {C0_KEY}: {len(reg):,} registered rows, {len(rows):,} '
          f'now; ids and text hashes {"identical" if same else "DIFFER"}')
    assert same
```

漏斗很陡。9,731 条响应中，9,286 条产出文本（140 条不是 HTML，305 条给出空输出），其中 3,288 条是得分至少 0.65 的英语：5,448 条有另一种最高语言，550 条得分太低。有文本的页面里，将近五分之三是另一种语言。NFC 与擦除器什么也不丢掉；它们只改写。注意 c0 并不是我们比较抽取器的那组页面。c0 遵循 FineWeb 的规则，即 trafilatura 文本的语言，而比较则按页面 HTML 的语言来选；2,810 页同时属于两者。

已登记的产物 `lm-c0-docs-v1` 为每一份 c0 文档持有一行，包含除文本以外的一切：编号、URL、日期、来源偏移、字符集、语言与得分、抽取器与版本、字符计数、文本哈希与日志。`rebuild_c0` 把这些行变回文档。它按偏移与长度从已核验的范围读取每一条记录，再次运行已记录的阶段，并且只在文本哈希到已记录的值时才留下一份文档。哈希不同的文档——比如说，因为更新的 trafilatura 多抽出一行——进入 `.mismatches` 并被报告，从不留下。

```{.python .input #crawl-rebuild-def}
%%tab pytorch
#@save
def rebuild_c0(manifest='lm-c0-docs-v1', warc_path=None, *, cache_dir=None,
               workers=None):
    """Rebuild the c0 documents from their manifest rows (a DATA_HUB key or
    a path): each record is read from the verified WARC range by offset
    and length and passed through the recorded stages again. A document is
    kept only if its text hashes to the recorded text_sha256; the others
    are listed in .mismatches (extractor drift), never kept. The texts are
    written to cache_dir (default ../data/lm/c0), never uploaded."""
    import concurrent.futures
    import multiprocessing
    import pathlib
    path = (d2l.download_keyed(manifest) if manifest in d2l.DATA_HUB
            else manifest)
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        rows = [json.loads(line) for line in f]
    warc_path = str(warc_path or d2l.fetch_warc_range())
    d2l.download_keyed('lid.176.ftz')  # once, before the workers
    with concurrent.futures.ProcessPoolExecutor(
            workers or min(8, os.cpu_count()),
            mp_context=multiprocessing.get_context('spawn')) as ex:
        outs = list(ex.map(d2l._c0_rebuild_one,
                           [(warc_path, r) for r in rows], chunksize=200))
    docs = d2l.DocList()
    docs.mismatches = []
    for row, out in zip(rows, outs):
        got = out['row']
        if out['drop'] or got['text_sha256'] != row['text_sha256']:
            docs.mismatches.append(dict(
                id=row['id'], drop=out['drop'], recorded=row['text_sha256'],
                rebuilt=got['text_sha256'],
                versions=(row['extractor_version'],
                          got['extractor_version'])))
        else:
            docs.append(d2l.Doc(row['id'], row['url'], row['date'],
                                out['text'], row['lang'], row['lang_score'],
                                row['src'], row['log'], None))
    cache = pathlib.Path(cache_dir or os.path.join('..', 'data', 'lm', 'c0'))
    cache.mkdir(parents=True, exist_ok=True)
    d2l.write_docs(cache / 'c0-docs.jsonl.gz', docs)
    return docs
```

```{.python .input #crawl-rebuild}
%%tab pytorch
rebuilt = d2l.rebuild_c0(d2l.lm_artifact(
    C0_KEY, C0_FILE if 'c0' in RERUN else None), path, workers=N_WORKERS)
print(f'{len(rebuilt):,} documents rebuilt from the rows and the pinned '
      f'range, {len(rebuilt.mismatches)} mismatches;\ndocs_hash '
      f'{d2l.docs_hash(rebuilt)[:16]}… (manifest out_hash '
      f'{m.stages[-1]["out_hash"][:16]}…)')
for x in rebuilt.mismatches[:5]:
    print('  mismatch:', x)
assert not rebuilt.mismatches
assert d2l.docs_hash(rebuilt) == m.stages[-1]['out_hash']
```

全部 3,288 份文档都回来了，没有不匹配，并且得到清单的输出哈希。从清单里删掉一行，就会从此后每一次构建中去掉该页，这就是全部的下架手续。

*Datasheets for Datasets* :cite:`Gebru.Morgenstern.Vecchione.ea.2021` 要求每一份数据集回答关于其动机、构成、收集、预处理、用途、分发与维护的问题。其中一些答案已经在清单里，`to_card` 把它们写成 Hugging Face Hub 格式的 Markdown 数据集卡片（dataset card）。

```{.python .input #crawl-card}
%%tab pytorch
print(m.to_card())
```

卡片陈述来源、其许可状态、每一个阶段及其实现与版本，以及每一个丢掉计数。它不能说明语料为何存在、里面是谁的文字、它不该用于什么，或谁来回答一次下架请求。清单记录做过什么，而不记录为何或为谁，数据说明书（datasheet）的那些部分必须由人来写。对已发布语料的审计，例如 Dodge 及其同事对 C4 的研究（2021），表明其中有多少只有阅读文档才能揭示。

最后一个单元收集本节报告的每一个值，并与已登记的副本 `lm-data-crawl-results-v1` 相比较。给定钉扎，每一步都是确定性的，因此比较期望相等，一次改变单个计数的软件包更新会在这里失败。

```{.python .input #crawl-results}
%%tab pytorch
def rounded(x):
    """Floats to 4 decimals, numpy scalars to Python, NaN to None."""
    if isinstance(x, dict):
        return {str(k): rounded(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [rounded(v) for v in x]
    if isinstance(x, (np.integer, np.floating)):
        x = x.item()
    if isinstance(x, float):
        return None if x != x else round(x, 4)
    return x

results = rounded(dict(
    crawl_mib=CRAWL_MIB, lid_min=LID_MIN, records=stats,
    c0_manifest=m.to_dict(), recall=recall.to_dict('records'),
    paired=deltas.to_dict('records'), precision=prec.to_dict('records'),
    evaluation=dict(pages=len(ev), in_c0=in_c0, precision_pages=len(full)),
    fineweb=dict(joined=len(joined), rows=len(in_range), how=how,
                 f1=summary.to_dict('records')),
    lid=dict(thresholds=thresholds.tolist(), kept=kept_en, in_fineweb=in_fw,
             confusion=conf.reindex(index=top, columns=top + ['other'],
                                    fill_value=0).to_dict()),
    unicode=loss, pii=table))
blob = json.dumps(results, sort_keys=True, indent=1).encode('utf-8')
R_KEY, R_FILE = ARTIFACTS['crawl-results']
if 'crawl-results' in RERUN:
    d2l.lm_save_rerun(R_FILE, lambda f: pathlib.Path(f).write_bytes(blob))
else:
    with open(d2l.lm_artifact(R_KEY)) as f:
        reg = json.load(f)
    a = d2l.json_agreement(results, reg)
    same = reg['c0_manifest'] == results['c0_manifest']
    print(f'against {R_KEY}: {a["equal"]}/{a["values"]} values equal,\n'
          f'  largest numeric difference {a["max_diff"]:.2g}; manifest '
          f'{"identical" if same else "DIFFERS"}')
    assert same and a['equal'] == a['values']  # deterministic given the pins
P_KEY, P_FILE = ARTIFACTS['pin']
if 'pin' in RERUN:  # a consistency check, not a new pin: fetch_warc_range
    # verifies the bytes against the registered pin's block hashes, so this
    # reproduces that pin or fails; a pin for another range starts from
    # d2l._cc_pin on a download that nothing has verified yet
    new_pin = d2l._cc_pin_bytes(d2l._cc_pin(
        d2l.fetch_warc_range(), d2l.fetch_warc_range(which='wet')))
    d2l.lm_save_rerun(P_FILE, lambda f: pathlib.Path(f).write_bytes(new_pin))
    with open(d2l.download_keyed(P_KEY), 'rb') as f:
        same = f.read() == new_pin
    print(f'pin {"identical to" if same else "DIFFERS from"} {P_KEY}')
```

全部数值一致。c0 的 3,288 份文档是英语的、已解码、已归一化、已擦除并已记录的，其中十分之七不在 FineWeb 里，而 FineWeb 从同一文件出发，用了同一抽取器和同一阈值。它后来的阶段通过判断什么是一份好文档，把它们去掉了。文本已经干净之后，“好”应当意味着什么，又由谁来检查这样一种判断丢掉了什么？:numref:`sec_lm_quality_filtering` 接手质量。

## 小结

一页网页大多不是它的内容，而把其 HTML 变成文本的抽取器，决定在它上面训练的模型究竟能学到什么。因为 Common Crawl 把每一条 WARC 记录单独压缩，一个字节范围就是有效样本，语料可以发布为钉扎与哈希，而不是文本。在一份归档文件的 256 MiB 上，抽取器在表上差别最大：Resiliparse 找到大约 0.73 的单元格，trafilatura 大约 0.61，我们的链接密度抽取器 0.24。与 FineWeb 一致，度量的是与其 trafilatura 流水线的接近程度，而不是准确率。语言得分是 176 个标签之间的偏好，而不是一段文本是英语的概率。NFC 是唯一安全的归一化，去掉电子邮件和 IP 地址的规则也会去掉版本号。阶段平衡、规范形式带有哈希的清单，使 c0 的 3,288 份文档可以重建、可以审计，并可以逐行删除。

## 练习

1. **归档的前缀。**
    1. 说明为什么一份 WARC 文件的前缀可以在没有文件其余部分的情况下逐条记录解析，为什么 `Range` 请求的最后一条记录必须丢掉，以及为什么这两点对一份 `.tar.gz` 文件的前缀都不成立。
    1. [code] 该范围的前 4 MiB 大约每 MiB 有 71 条响应，整个范围是 38。计数 `index` 表每一个 16 MiB 块里的响应。第一块之后密度是否稳定？你的答案对整个文件 41,000 条响应的估计意味着什么，你又如何在不下载该文件的情况下检验它？
   :exlabel:`ex_lm_crawl-prefix`

1. **归一化改变什么。** 对 `ﬁ`（U+FB01）、`x²`、写成 `e` 后跟 U+0301 的 `é`、`𝑥`（U+1D465），以及 `क्‍ष` 里的零宽连接符，分别说明 NFC、NFKC、两者还是两者都不改变它，并用 `unicodedata` 核验你的答案。对每一个只由 NFKC 做出的改变，给出一段它改变含义的文本。
   :exlabel:`ex_lm_crawl-normalize`

1. **规则的顺序。** 一个阶段按有序规则 $R_1, \ldots, R_m$ 丢掉文档，一份文档被记到第一条触发的规则上。规则 $R_j$ 以概率 $p_j$ 在一份文档上触发，与其他规则独立，求值代价为 $c_j$；求值在第一条触发的规则处停止。
    1. 证明记到 $R_j$ 上的期望份额是 $p_j \prod_{i<j}(1 - p_i)$，因此清单的丢掉计数依赖于顺序，而 $n_\textrm{out}$ 不依赖。
    1. 证明当规则按递增的 $c_j / p_j$ 排序时，每份文档的期望代价最小。（提示：交换两条相邻规则。）
    1. [code] `lang_id` 阶段先记 `not_en`（最高标签不是英语），再记 `low_score`（最高标签的得分低于 0.65，无论标签是什么）。用漏斗的 5,448 与 550，以及漏斗没有给出的一个数，写出另一种顺序的两个计数。说出那个数，并从 `pages` 的 c0 行计算它，那些行记录了每一页的最高标签与得分。
   :exlabel:`ex_lm_crawl-rule-order`

1. **纯度的阈值。** ● 一份语料在每一种语言 $\ell$ 里持有 $N_\ell$ 份文档。识别器以概率 $a$ 给一份英语文档标签 `en`，并以概率 $F_1(t)$ 给出至少为 $t$ 的得分，$F_1$ 随 $t$ 递减；语言 $\ell \neq$ 英语的文档以概率 $e_\ell$ 被标为 `en`，然后以概率 $F_\ell(t)$ 得分至少为 $t$。
    1. 写出在阈值 $t$ 留下的英语与非英语文档的期望数目，以及留下集合的纯度。
    1. 求出在纯度至少为 $1 - \epsilon$ 的约束下留下最多英语文档的阈值，并证明当纯度随 $t$ 增加时，它是纯度约束成立的最小 $t$。
    1. 取 $N_\textrm{en} = 3{,}800$ 以及 5,500 份其他文档，$a = 0.97$，对所有其他语言 $e_\ell = 0.01$，$F_1(t) = 1 - t^4$ 且 $F_\ell(t) = 1 - t$。计算 $\epsilon = 0.01$ 时的最佳阈值，并与 0.65 比较。
   :exlabel:`ex_lm_crawl-lid-threshold`

1. **文档哈希检测什么。** `docs_hash` 对编号与文本哈希的有序对做哈希。
    1. 证明它不依赖于文档的顺序，并且当某一文本的一个字节改变时它会改变，并在 c0 上核验这两点。
    1. 当两份文档共享一个编号，或一份文档被复制时，会发生什么？逐文档哈希的异或也与顺序无关，它会检测出一份被复制的文档吗？
    1. 构造一处对语料的改动，使 `docs_hash` 不变，却改变分词器读到的内容。清单除了哈希还必须记录什么，才能排除它？
   :exlabel:`ex_lm_crawl-docs-hash`

1. [code] **FineWeb 的设置。** 我们的 trafilatura 文本与 FineWeb 的一致到 F1 为 0.92，正文把差距归咎于设置。预测 F1、表召回率与精确率代理如何变化，然后用 datatrove 的设置（`favor_precision=True`、`deduplicate=True`、`include_comments=False`）在 1,002 个已连接的页面上重新运行 trafilatura，并用按域聚类的区间测量它们。差距的哪一部分仍然留下，什么可能解释它？
   :exlabel:`ex_lm_crawl-fineweb-settings`

1. [code] **手工测量一个类别上的损失。** 选一个页面类别（表、代码，或你自己的类别，例如食谱或论坛帖），从该范围随机抽取其中 20 页。对每一页，手工标出渲染后页面的哪些部分是内容，并对照你的标签测量每个抽取器的召回率与精确率。你的标签是否与本节的自动度量一致？在它们不一致的地方，哪一种度量是错的？
   :exlabel:`ex_lm_crawl-hand-labels`

1. [extended] **只从清单写出的卡片。** 按 *Datasheets for Datasets* 的顺序，只用清单和 c0 的行，为 c0 写一份完整的数据集卡片。列出你无法回答的每一个数据说明书问题，并对每一个说明必须向清单加入什么，或必须有人阅读哪些文档，才能回答它。
   :exlabel:`ex_lm_crawl-card`

<!-- slides -->

::: {.slide}
::: {.cover}
[Dive into Deep Learning · §20.1]{.kicker}

从网页爬取中抽取文档（Document Extraction from Web Crawls）<br>**WARC 记录 · 字符集 · 主体内容抽取 · 语言识别 · Unicode 归一化 · 个人数据 · 清单**
:::
:::

::: {.slide title="一页，三种文本：WET 比 FineWeb 多留下 3,000 个字符（One Page, Three Texts: WET Keeps 3,000 More Characters Than FineWeb）"}
[问题]{.kicker}

Apache HTTP Server 手册的一页，于 2025 年 1 月爬取：

| 同一条记录的视图 | 大小 |
|---|---|
| HTML | 27,385 字节；标题前有 5 个链接的菜单栏和 5 节的面包屑路径 |
| WET，Common Crawl 的文本 | 14,217 个字符；其 127 行中有 34% 短于 30 个字符 |
| FineWeb 的文本 | 11,159 个字符；菜单和面包屑已去掉 |
| 我们的 trafilatura 文本 | 12,658 个字符；对照 FineWeb 的字符 5 元语法 F1 为 0.96 |

::: {.d2l-note .warn}
抽取器丢掉的，模型永远看不见；它留下的，模型会学会。
:::
:::

::: {.slide title="学完本幻灯片你将能够（By the End of This Deck You Can）"}
[目标]{.kicker}

- 从一个字节范围逐条记录读取 WARC 文件，并核验读取器；
- 按一条有日志的字符集证据链解码一页；
- 在没有参照抽取器的情况下，测量抽取器在散文、代码和表上丢掉了什么；
- 设定语言阈值，并说明其得分不是什么；
- 选择一种 Unicode 归一化和一条个人身份信息（PII）规则，并说出它们的失败；
- 写出一份哈希命名语料的清单。

**贯穿示例：** 2025 年 1 月一份 Common Crawl 归档文件的前 256 MiB，以及同一批记录的 FineWeb 文本。
:::

::: {.slide title="从一条爬取记录到磁盘上一个词元的六步（Six Steps From a Crawl Record to a Token on Disk）"}
[本节位置]{.kicker}

::: {.cols .vc}
::: {.col}
| 步骤 | 节 |
|---|---|
| 取得文本 | **从网页爬取中抽取文档** |
| 选择文本 | 质量过滤 |
| | 去重与去污染 |
| 混合文本 | 数据混合 |
| | 合成与改写数据 |
| 切成词元 | 大规模分词器 |
:::

::: {.col .narrow}
- **此处：** 字节 → 记录 → 字符 → 文本 → 英语 → NFC → 已擦除，每一步都在一份清单里。
- **跳过：** 质量、重复、分词（tokenization）。
:::
:::
:::

::: {.slide title="每条记录是自己的 Gzip 成员，因此任何字节前缀都是有效样本（Each Record Is Its Own Gzip Member, So Any Byte Prefix Is a Valid Sample）"}
[WARC]{.kicker}

| 类型 | 偏移 | 压缩字节 |
|---|---|---|
| warcinfo | 0 | 471 |
| request | 471 | 432 |
| response | 903 | 1,903 |
| metadata | 2,806 | 424 |
| request, response, metadata, … | 3,230 | … |

- 对字节 $0..n-1$ 的 HTTP `Range` 请求返回完整成员，外加一个被切口切开的成员：计数它，丢掉它。
- 在 4 MiB 上 `iter_warc` 对照 `warcio`：857 条中 857 条记录相同。

::: {.d2l-note .warn}
`warcio` 把被切开的成员作为一条被截短的记录交出。
:::
:::

::: {.slide title="三条记录里有两条不是文档（Two Records in Three Are Not Documents）"}
[该范围]{.kicker}

| 一份 1.14 GB 文件的 256 MiB | 记录 |
|---|---|
| request | 9,732 |
| response，全部 HTTP 200 | 9,731 |
| metadata | 9,731 |
| warcinfo | 1 |
| 切口处截断的成员 | 1 |

响应：9,591 条 HTML（正文中位数 71 KB），67 条 PDF。
WET，同一文件的 Common Crawl 文本：102 MB，每个 HTML 页面一条 `conversion` 记录，但我们的页面中有 151 页没有。
:::

::: {.slide title="检查：前 4 MiB 有 285 条响应。256 MiB 里有多少？（Check: 285 Responses in the First 4 MiB. How Many in 256 MiB?）"}
[检查]{.kicker}

同一文件，同一爬取，64 倍的字节。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 按比例是 $285 \times 64 = 18{,}240$。测得：9,731。
前 4 MiB 每 MiB 有 71 条响应，该范围是 38。前缀是记录的有效样本，却不是有代表性的样本；整个文件的 41,000 是同一类外推。
:::
:::
:::

::: {.slide title="按证据解码，而不是假定 UTF-8（Decode by Evidence, Not by Assuming UTF-8）"}
[字符集]{.kicker}

| 证据链的一环 | 做出决定的 HTML 页面 |
|---|---|
| `Content-Type` 头部 | 8,606 |
| 开头 4 KiB 里的 `<meta charset>` | 850 |
| 统计检测器（`charset_normalizer`） | 125 |
| 带替换的 UTF-8 | 10 |

- 声明的字符集只有在解码时每 1,000 个字符至多出现 1 个 U+FFFD 时才算数。
- 把 UTF-8 读成 Latin-1：字母错误，没有报错。

::: {.d2l-note}
每一份文档的日志记录哪一环做出了决定。
:::
:::

::: {.slide title="每页四种文本：一种留下一切，三种猜测文章（Four Texts per Page: One Keeps Everything, Three Guess the Article）"}
[抽取器]{.kicker}

| 来源 | 机制 | 速度 |
|---|---|---|
| WET | 全部可见文本，每个块一行 | 预先算好 |
| trafilatura | 给文档树打分；FineWeb 的抽取器 | 1× |
| Resiliparse | C++，主体内容规则；DCLM 的抽取器 | 十倍以上 |
| naive，我们的 | 链接很少的稠密块 | 数倍 |

朴素规则，有 $t$ 个字符、其中 $l$ 个在链接里的块：若 $t \ge 40$ 且 $l \le t/3$ 则留下；若 $t \ge 15$ 且 $l \le t/3$，则留下 2 个块之内的邻居。

*DCLM：两个库训练出的模型都比 WET 文本更好。*
:::

::: {.slide title="对照从 HTML 读出的字符串给抽取器打分，而不是对照另一个抽取器（Score Extractors Against Strings Read From the HTML, Not Against Another Extractor）"}
[度量]{.kicker}

| 度量 | 在输出中找到的份额 |
|---|---|
| 代码召回率 | 至少 3 行的 `<pre>`/`<code>` 块的行 |
| 表召回率 | 3 到 200 个字符的单元格 |
| 数学召回率 | TeX 字符串 |
| 散文召回率 | 菜单之外、至少 100 个字符的 `<p>` 文本的 5 元语法 |
| 精确率代理 | 落在内容元素行上的输出字符 |

- 页面：按其 HTML 为英语，得分 $\ge 0.65$；没有抽取器选择它们。
- 区间：对注册域做自助法（一个站点只计一次）。

::: {.d2l-note .warn}
阈值是在看着这个样本时定下的：没有留出。
:::
:::

::: {.slide title="抽取器在表上差别最大；在散文上两个库一致（Extractors Differ Most on Tables; on Prose the Two Libraries Agree）"}
[按页面类别的召回率]{.kicker}

| 类别（页面） | WET | naive | trafilatura | Resiliparse |
|---|---|---|---|---|
| 散文（1,434） | 0.99 | 0.96 | 0.87 | 0.86 |
| 代码（44） | 0.99 | 0.95 | 0.92 | 0.82 |
| 表（391） | 1.00 | 0.24 | 0.61 | 0.73 |
| 数学（4） | 太少 | | | |
| 精确率代理 | **0.44** | 0.60 | 0.64 | 0.63 |

成对，trafilatura − Resiliparse：表 −0.12 [−0.18, −0.06]；散文 +0.01，区间包含 0；代码页面太少，无法分开。

::: {.d2l-note}
WET 召回一切并留下菜单：它一半以上的字符落在内容元素之外。
:::
:::

::: {.slide title="与 FineWeb 一致是与其流水线接近，而不是准确率（Agreement With FineWeb Is Closeness to Its Pipeline, Not Accuracy）"}
[第二种看法]{.kicker}

该范围的 1,002 条 FineWeb 行，按**记录编号**连接，从不按 URL。

| 抽取器 | 对照 FineWeb 的字符 5 元语法 F1 |
|---|---|
| WET | 0.63 |
| naive | 0.78 |
| trafilatura | **0.92** |
| Resiliparse | 0.76 |

- FineWeb 的文本是 trafilatura 的，设置不同（精确率优先、无注释）并且地址已被替换：比较之前对两边都做掩码。

::: {.d2l-note .warn}
Resiliparse 找到更多表单元格，却更不一致：参照是 trafilatura。
:::
:::

::: {.slide title="fastText 的得分是 176 个标签之间的偏好，而不是 P(英语)（fastText's Score Is a Preference Among 176 Labels, Not P(English)）"}
[语言识别]{.kicker}

词与字符 $n$ 元语法 → 嵌入（$n$ 元语法经哈希）→ 平均 → 线性层 → 对 176 种语言的 softmax。FineWeb 留下 `en` $\ge 0.65$。

| 文本 | 最高标签 |
|---|---|
| 一句英语句子 | en 1.00 |
| 同一句话作为代码注释 | en 0.98 |
| 一半英语，一半西班牙语 | es 0.90 |

对照 Common Crawl 的 CLD2 标签：大体在对角线上；40 页日语 → 汉语。
:::

::: {.slide title="检查：你的过滤器留下 en ≥ 0.65。一个 Python 文件会怎样？（Check: Your Filter Keeps en ≥ 0.65. What Happens to a Python File?）"}
[检查]{.kicker}

两行带英语注释的代码。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 它被当作英语留下，得分为 0.98。识别器看见英语词并忽略代码；得分说明它对最高标签有多确定，而不是文本有多少是用该语言写的。
:::
:::
:::

::: {.slide title="把阈值升到 0.8 去掉 857 份文档，其中 14 份被 FineWeb 留下（Raising the Threshold to 0.8 Removes 857 Documents, 14 of Which FineWeb Kept）"}
[阈值]{.kicker}

| `en` 上的阈值 | 0.50 | 0.65 | 0.80 | 0.90 |
|---|---|---|---|---|
| 留下的英语文档 | 3,546 | 3,288 | 2,689 | 1,941 |
| 其中在 FineWeb 里 | 999 | 997 | 985 | 866 |

- 在 0.65：我们英语文档的 30% 在 FineWeb 里；质量过滤器与去重去掉了其余部分。
- 低得分往往标出后来的过滤器反正会丢掉的页面。
:::

::: {.slide title="NFC 不改变任何文档；NFKC 改写五分之一（NFC Changes No Document; NFKC Rewrites One in Five）"}
[Unicode]{.kicker}

| 在 3,288 份英语文档上 | NFC | NFKC |
|---|---|---|
| 改变的文档 | 0 | 619（19%） |
| 改写的码点 | 0 | 7,911 |

| NFKC 改写 | 变成 | 计数 |
|---|---|---|
| 不换行空格、省略号 | 空格、`...` | 6,245、949 |
| ″（双撇）、™ | ′′、`TM` | 200、103 |
| ½、数学粗体 𝐚 | 1⁄2、`a` | 15、11 |

::: {.d2l-note .warn}
x² → x2：NFKC 改变公式和代码。
:::
:::

::: {.slide title="在任何分词器之前用 NFC 归一化一次；在其后计数字节（Normalize Once, With NFC, Before Any Tokenizer; Count Bytes After It）"}
[规则]{.kicker}

| é 写成 | 码点 | UTF-8 字节 |
|---|---|---|
| U+00E9 | 1 | `C3 A9` |
| `e` + U+0301 | 2 | `65 CC 81` |

- 字节级分词器看见字节：两份看起来相同的文档给出不同的词元。
- 每字节比特除以字节计数，因此它必须是归一化文本的计数，对每一个被比较的分词器都相同。
- 留下零宽连接符：在天城文里它选出半形。
:::

::: {.slide title="两个正则表达式去掉地址，也去掉版本号（Two Regular Expressions Remove Addresses, and Also Version Numbers）"}
[个人数据]{.kicker}

| 模式，120 个字符串的固定样例 | 精确率 | 误报 |
|---|---|---|
| 电子邮件 | 0.91 | `logo@2x.png`、`icon@3x.webp`、`git@github.com:…` |
| 公共 IP 地址 | 0.83 | `4.2.1.0`、内核构建 `5.15.0.91`、节号 `3.4.1.2` |

- 召回率 1.0 由构造保证：固定样例是与规则一起写的。
- 在 c0 上，未经核验的规则匹配：173 份文档里有电子邮件，8 份里有 IP。
- 没有规则能在散文里找到姓名、街道地址或诊断。
:::

::: {.slide title="Common Crawl 是一份归档，不是一份许可（Common Crawl Is an Archive, Not a Licence）"}
[权利]{.kicker}

- 公开并不等于获准：版权与站点条款仍然适用。
- *Consent in Crisis*（2024）：针对人工智能爬虫的限制在一年内扩散，尤其是在积极维护的站点上。
- The Stack v2：每个文件一份许可，选择退出的仓库在每次发布前去掉。
- 本书发布一份钉扎（URL、范围、每 16 MiB 的 SHA-256）、编号、偏移与哈希；文本从 Common Crawl 重建。

::: {.d2l-note}
每一行都有字节偏移时，一次下架就是删除一行。
:::
:::

::: {.slide title="每个阶段都平衡：9,731 条响应变成 3,288 份文档（Every Stage Balances: 9,731 Responses Become 3,288 Documents）"}
[清单]{.kicker}

$$n_\textrm{in} = n_\textrm{out} + \sum_r \textrm{drops}_r \quad\text{（第一条触发的规则被记账）}$$

| 阶段 | 入 | 出 | 丢掉 |
|---|---|---|---|
| extract（trafilatura 2.1.0） | 9,731 | 9,286 | 不是 HTML 140，空 305 |
| lang_id（`en` $\ge 0.65$） | 9,286 | 3,288 | 其他语言 5,448，低得分 550 |
| nfc | 3,288 | 3,288 | — |
| pii | 3,288 | 3,288 | — |

规范 JSON：键已排序、浮点数到 4 位小数、没有时间戳、没有绝对路径。
:::

::: {.slide title="哈希命名语料：相同决定，相同哈希，在任何机器上（A Hash Names the Corpus: Same Decisions, Same Hash, on Any Machine）"}
[往返]{.kicker}

`docs_hash`：对有序对（编号，文本的 SHA-256）做 SHA-256。

| 检验 | 结果 |
|---|---|
| 清单保存并加载 | 哈希不变 |
| 文档被排列 | `docs_hash` 不变 |
| 改了一个字符 | `docs_hash` 改变 |
| 从没有文本的行重建 3,288 份文档 | 0 处不匹配，同一哈希 |

::: {.d2l-note}
从清单生成的数据集卡片陈述来源、阶段与计数；它不能说明语料为何存在，或里面是谁的文字。
:::
:::

::: {.slide title="检查：交换两条丢掉规则的顺序。什么会改变？（Check: Swap the Order of Two Drop Rules. What Changes?）"}
[检查]{.kicker}

一个过滤阶段先按 `too_short`、再按 `low_quality` 丢掉；100 份文档触发两条规则。交换顺序。

::: {.fragment .fade-up}
::: {.d2l-note}
**答案。** 留下的文档、$n_\textrm{out}$ 与 `out_hash` 保持不变；100 次丢掉从 `too_short` 移到 `low_quality`，清单的哈希改变。顺序是该阶段参数的一部分。
:::
:::
:::

::: {.slide title="回顾（Recap）"}
[回顾]{.kicker}

- 256 MiB：29,195 条记录，9,731 条响应；`iter_warc` 在 857 条中的 857 条上与 `warcio` 一致。
- 表把抽取器分开（Resiliparse 0.73，trafilatura 0.61，naive 0.24）；散文不能；WET 的精确率代理 0.44。
- 与 FineWeb 一致：trafilatura 0.92，其余 0.63 到 0.78，是与一条流水线接近，而不是准确率。
- 在 `en` $\ge 0.65$：3,288 份文档，其中 30% 在 FineWeb 里。
- NFC 不改变任何一份，NFKC 改变 19%；个人身份信息规则也会打中版本号。
- 清单使每个阶段平衡，并以 0 处不匹配重建 c0。

**下一步：** 3,288 份文档中哪些值得用来训练，以及谁来检查质量过滤器去掉了什么。
:::
