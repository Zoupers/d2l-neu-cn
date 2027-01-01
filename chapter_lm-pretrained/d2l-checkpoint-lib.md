# 已发布检查点：Hub 文件与采样器脚手架（仅构建，不列入目录）（A Released Checkpoint: Hub Files and Sampler Plumbing (build-only, unlisted)）

<!--
本文件没有列入 `_quarto.yml`/`CHAPTER_NUMBERING`，也从不作为
笔记本（notebook）来渲染或执行。`make lib`（`tools/build_lib.py`）
只扫描它里面的 `#@save` 代码块，`gen_notebooks.py` 则经由
`LIB_ONLY_FILES` 把它排除在外（追加在编号章节之后，而不是更早：
导入时没有任何东西用到这些符号）。它保存
:numref:`sec_lm_d2l_checkpoint` 使用、但并不展示的库代码：

- `_qwen3_files`，`load_qwen3` 背后的 Hub 下载（配置、
  生成配置、单个文件或索引中的分片）；
- `generate` 的参数脚手架：`_lm_stopping`（`max_new_tokens`、
  结束词元（token）与停止字符串的默认值）、`_lm_prompt_ids`
  （聊天模板或 BOS，然后是词元编号）、`_lm_generators`（每次调用或每个提示（prompt）
  一条随机流）、`_lm_bos_ids` 与 `_lm_unwrap`（位于
  `torch.compile` 或 PEFT 包装器内部的模型（model）；也被
  :numref:`sec_lm_scoring` 与 :numref:`sec_lm_eval_suites` 使用）；
- 作业 A1 的 fp64 logit 参考的注册表条目
  （`lm-qwen3-0p6b-logit-ref-v1`），本书没有任何笔记本读取它。

每个代码块都标有 `%%tab pytorch`，并在函数内部导入第三方模块
（`huggingface_hub`）。
-->

<!-- 不渲染；它设置文档字符串的 “Defined in” 后缀。 -->
:label:`sec_lm_d2l_checkpoint`

```{.python .input #d2l-checkpoint-lib-data-hub}
%%tab pytorch
#@save
d2l.DATA_HUB['lm-qwen3-0p6b-logit-ref-v1'] = (
    d2l.LM_DATA_URL + 'lm-qwen3-0p6b-logit-ref-v1.pt',
    '2fa5449638a8a8924bc6b35384dc996c23513cb6')
```

```{.python .input #d2l-checkpoint-lib-files}
%%tab pytorch
#@save
def _qwen3_files(model_id, revision):
    """Local paths of config.json, generation_config.json (None if the
    repository has none) and the safetensors files of a Hub checkpoint at a
    revision, downloaded into the Hugging Face cache."""
    import huggingface_hub
    # the Hub answered that the file is absent; LocalEntryNotFoundError
    # (offline, not cached) is a sibling subclass and must propagate
    from huggingface_hub.errors import RemoteEntryNotFoundError

    def get(filename, optional=False):
        try:
            return huggingface_hub.hf_hub_download(model_id, filename,
                                                   revision=revision)
        except RemoteEntryNotFoundError:
            if optional:
                return None
            raise

    index = get('model.safetensors.index.json', optional=True)
    if index is None:
        weights = [get('model.safetensors')]
    else:  # a sharded checkpoint lists its shards in the index
        with open(index) as fh:
            shards = sorted(set(json.load(fh)['weight_map'].values()))
        weights = [get(shard) for shard in shards]
    return (get('config.json'), get('generation_config.json', optional=True),
            weights)
```

```{.python .input #d2l-checkpoint-lib-generate}
%%tab pytorch
#@save
def _lm_unwrap(model):
    """The model inside a torch.compile or PEFT wrapper (which pass every
    keyword argument through to it), or model itself."""
    while True:
        inner = getattr(model, '_orig_mod', None)
        if inner is None and hasattr(model, 'get_base_model'):
            inner = model.get_base_model()
        if inner is None or inner is model:
            return model
        model = inner

#@save
def _lm_bos_ids(tokenizer):
    """The special tokens the tokenizer puts before a text (a BOS, or
    none). Those it appends after a text, such as an EOS, are left out:
    a prompt continues where its text ends."""
    with_sp, plain = (tokenizer(['a'], add_special_tokens=s)['input_ids'][0]
                      for s in (True, False))
    return next((with_sp[:k] for k in range(len(with_sp) - len(plain) + 1)
                 if with_sp[k:k + len(plain)] == plain), [])

#@save
def _lm_stopping(model, tokenizer, max_new_tokens=None, eos_token_ids=None,
                 stop=None):
    """generate's stopping arguments with their defaults: max_new_tokens
    from the model's generation_config (else 256); the end tokens, by
    default the tokenizer's and the generation_config's, as a set of ids
    (one id may be given bare); stop strings as a list (one string is one
    stop string, not its characters)."""
    config = getattr(model, 'generation_config', None)
    if max_new_tokens is None:
        max_new_tokens = getattr(config, 'max_new_tokens', None) or 256
    if eos_token_ids is None:
        eos = getattr(config, 'eos_token_id', None)
        eos_token_ids = [tokenizer.eos_token_id,
                         *(eos if isinstance(eos, list) else [eos])]
    if isinstance(eos_token_ids, (int, np.integer)):
        eos_token_ids = [eos_token_ids]
    eos_ids = {int(i) for i in eos_token_ids if i is not None}
    if isinstance(stop, str):
        stop = [stop]
    return max_new_tokens, eos_ids, stop

#@save
def _lm_prompt_ids(tokenizer, prompts, chat=False, enable_thinking=None):
    """Token ids of each prompt of generate. With chat=True a prompt is
    rendered by the chat template (a string is one user message; the
    template adds no BOS); otherwise the tokenizer's BOS, if it has one,
    goes before the text, and never an EOS after it."""
    if chat:
        opts = {} if enable_thinking is None else {
            'enable_thinking': enable_thinking}
        prompts = [tokenizer.apply_chat_template(
            [{'role': 'user', 'content': x}] if isinstance(x, str) else x,
            tokenize=False, add_generation_prompt=True, **opts)
                   for x in prompts]
    head = [] if chat else _lm_bos_ids(tokenizer)
    ids = [head + tokenizer(x, add_special_tokens=False)['input_ids']
           for x in prompts]
    if not all(ids):  # Qwen3's tokenizer adds no BOS to predict from
        raise ValueError('an empty prompt has no position to predict from')
    return ids

#@save
def _lm_generators(seed, num_prompts):
    """generate's random streams, as a function rows -> the generator
    argument of sample_logits for those prompts. seed is an int or a
    torch.Generator (one stream for the whole call) or one int per prompt
    (one stream each, so that a prompt's draws do not depend on the
    others)."""
    if isinstance(seed, torch.Generator):
        return lambda rows: seed
    if isinstance(seed, (int, np.integer)):
        shared = torch.Generator().manual_seed(int(seed))
        return lambda rows: shared
    assert len(seed) == num_prompts, 'one seed per prompt'
    streams = [torch.Generator().manual_seed(int(s)) for s in seed]
    return lambda rows: [streams[i] for i in rows]
```
