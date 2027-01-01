# 预训练：导入时的库代码（仅构建，不列入目录）（Pretraining: Import-Time Library Code (build-only, unlisted)）

<!--
This file is not listed in `_quarto.yml`/`CHAPTER_NUMBERING` and is never
rendered or executed as a notebook: `make lib` (`tools/build_lib.py`) only
scans it for `#@save` blocks, and `gen_notebooks.py` excludes it via
`LIB_ONLY_FILES`. It is in `LIB_ONLY_EARLY_FILES`, so its blocks are emitted
before the numbered chapters: `d2l.PretrainConfig`
(:numref:`sec_lm_reference_model`) is a `dataclasses.dataclass`, so the
library must import `dataclasses` before that class is defined. The page
imports the module in its own imports cell, without `#@save`: a saved
import that defines no name would land in the `_preamble` freshness shard,
which every notebook of the book depends on, and stale all of them.
-->

<!-- Not rendered; it sets the "Defined in" suffix of the docstrings. -->
:label:`sec_lm_data_path`

## 普通 JSON 值（Plain JSON Values）

`_jsonable` 把一份配置（一个 dataclass 或 namedtuple，里面可以有元组）变成普通的 JSON 值；本章用这种方式存放每一份结果的配置，并在加载时比较它。

```{.python .input #early-lib-plain-json-values}
%%tab pytorch
import dataclasses  #@save

def _jsonable(x):
    """x as plain JSON values (tuples become lists, namedtuples dicts)."""
    if hasattr(x, '_asdict'):
        x = x._asdict()
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        x = {f.name: getattr(x, f.name) for f in dataclasses.fields(x)}
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.integer, np.floating, np.bool_)):
        return x.item()
    return x
```
