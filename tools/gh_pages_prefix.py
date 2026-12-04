#!/usr/bin/env python3
"""Point a GitHub Pages project site at this fork, and missing downloads at d2l.ai.

With ``QUARTO_PROFILE=gh-pages``, Quarto already emits chapter links, icons
and the language home relative to ``site-path``. PDF, notebook-zip and slide
links are the same kind of relative URL, but this publish does not build
those files. Rewrite each of them to the same path on https://d2l.ai when
the file is not in the rendered book, and leave it alone when it is.

The navbar GitHub button is a hardcoded link to the upstream repository.
Rewrite that repository-home link (and any other link whose target is exactly
that home) to ``repo-url`` in ``_quarto-gh-pages.yml``. Deeper upstream URLs
stay where they are.

The project path comes from ``site-url`` in ``_quarto-gh-pages.yml``.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

CANONICAL = 'https://d2l.ai'
PROFILE = Path('_quarto-gh-pages.yml')
UPSTREAM_REPO = 'smolix/d2l-neu'
# MXNet is not a hosted-notebook target; leave those links on the upstream.
HOSTED_NOTEBOOK_FRAMEWORKS = ('pytorch', 'tensorflow', 'jax', 'numpy')


def project_repo(profile: Path = PROFILE) -> str:
    """owner/repo from the profile's repo-url, or '' when it is absent."""
    text = profile.read_text(encoding='utf-8')
    match = re.search(
        r'^\s*repo-url:\s*https://github\.com/([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)/?\s*$',
        text, re.M)
    return match.group(1) if match else ''


def retarget_repo_home(text: str, repo: str) -> str:
    """Point repository-home links at this fork.

    The navbar GitHub button, and any other link whose target is exactly the
    upstream repository, is rewritten. Deeper upstream URLs (license files,
    commits, notebook blobs, ``.git`` clone commands) stay on the upstream.
    """
    if not repo or repo == UPSTREAM_REPO:
        return text
    return re.sub(
        r'https://github\.com/' + re.escape(UPSTREAM_REPO) + r'/?(?=["\'])',
        f'https://github.com/{repo}',
        text,
    )


def retarget_hosted_notebooks(text: str, repo: str) -> str:
    """Point Colab / GitHub notebook links at this fork's notebooks branch.

    Landing-page captions are written against the upstream repository. The
    HTML manifest is already this repo when D2L_HOSTED_REPOSITORY is set;
    replacing the upstream URLs is then a no-op.
    """
    if not repo or repo == UPSTREAM_REPO:
        return text
    encoded_repo = repo.replace('/', '%2F')
    for framework in HOSTED_NOTEBOOK_FRAMEWORKS:
        text = text.replace(
            f'https://colab.research.google.com/github/{UPSTREAM_REPO}/blob/notebooks/{framework}/',
            f'https://colab.research.google.com/github/{repo}/blob/notebooks/{framework}/',
        )
        text = text.replace(
            f'https://github.com/{UPSTREAM_REPO}/blob/notebooks/{framework}/',
            f'https://github.com/{repo}/blob/notebooks/{framework}/',
        )
        text = text.replace(
            f'https://raw.githubusercontent.com/{UPSTREAM_REPO}/notebooks/{framework}/',
            f'https://raw.githubusercontent.com/{repo}/notebooks/{framework}/',
        )
        text = text.replace(
            f'raw.githubusercontent.com%2Fsmolix%2Fd2l-neu%2Fnotebooks%2F{framework}%2F',
            f'raw.githubusercontent.com%2F{encoded_repo}%2Fnotebooks%2F{framework}%2F',
        )
    text = text.replace(
        f'https://raw.githubusercontent.com/{UPSTREAM_REPO}/notebooks/img/',
        f'https://raw.githubusercontent.com/{repo}/notebooks/img/',
    )
    return text


def project_prefix(profile: Path = PROFILE) -> str:
    text = profile.read_text(encoding='utf-8')
    m = re.search(r'^\s*site-url:\s*(\S+)\s*$', text, re.M)
    if not m:
        raise SystemExit(f'{profile}: no site-url')
    url = m.group(1).strip('"\'')
    path = re.sub(r'^https?://[^/]+', '', url)
    if not path.endswith('/'):
        path += '/'
    if path == '/':
        raise SystemExit(f'{profile}: site-url {url} has no project path')
    return path


def _asset_href(book: Path, prefix: str, kind: str, rel: str, original: str) -> str:
    """Keep a link that was staged into the book; otherwise send it to d2l.ai.

    ``original`` is the relative form Quarto emitted (``../pdf/a.pdf``). A
    root-absolute input is rewritten to the project prefix when the file exists.
    """
    if (book / kind / rel).is_file():
        if original.startswith('/'):
            return f'{prefix}{kind}/{rel}'
        return original
    return f'{CANONICAL}/{kind}/{rel}'


def _split_asset(original: str):
    """``../pdf/a.pdf`` / ``./pdf/a.pdf`` / ``pdf/a.pdf`` / ``/pdf/a.pdf``."""
    body = original[1:] if original.startswith('/') else original
    body = re.sub(r'^(?:\./|\.\./)+', '', body)
    kind, sep, rel = body.partition('/')
    if sep != '/' or kind not in ('pdf', 'notebooks', 'slides') or not rel:
        return None
    return kind, rel


def _rewrite(text: str, book: Path, prefix: str, repo: str = '') -> str:
    def rel_or_root(m: re.Match) -> str:
        original = m.group(1)
        parsed = _split_asset(original)
        if parsed is None:
            return m.group(0)
        kind, rel = parsed
        return f'href="{_asset_href(book, prefix, kind, rel, original)}"'

    # Quarto turns a root-absolute navbar href into a depth-relative one
    # ("./pdf/…", "../pdf/…") when site-path is set. The landing page also
    # writes bare "pdf/…". Cover both, and a leftover "/pdf/…".
    text = re.sub(
        r'href="((?:/(?:pdf|notebooks|slides)/|(?:\./|\.\./)*(?:pdf|notebooks|slides)/)[^"]*)"',
        rel_or_root,
        text,
    )
    text = text.replace('href="/static/', f'href="{prefix}static/')
    text = text.replace('src="/static/', f'src="{prefix}static/')
    # English home in the language menu, only when it is still domain-root.
    # Quarto usually rewrites this to "./" or "../" under site-path.
    text = re.sub(r'href="/"', f'href="{prefix}"', text)
    text = retarget_hosted_notebooks(text, repo)
    return retarget_repo_home(text, repo)


def rewrite_tree(book: Path, prefix: str, repo: str = '') -> int:
    n = 0
    for path in book.rglob('*.html'):
        if not path.is_file():
            continue
        old = path.read_text(encoding='utf-8', errors='surrogateescape')
        new = _rewrite(old, book, prefix, repo)
        if new != old:
            path.write_text(new, encoding='utf-8', errors='surrogateescape')
            n += 1
    return n


def _self_test() -> None:
    prefix = '/d2l-neu-cn/'
    book = Path('/tmp/does-not-exist-gh-pages')
    src = (
        '<a href="/pdf/Dive-into-Deep-Learning-pytorch.pdf">PDF</a>'
        '<a href="/notebooks/d2l-pytorch.zip">zip</a>'
        '<link href="/static/apple-touch-icon.png">'
        '<a href="/">en</a>'
        '<a href="slides/index.html">slides</a>'
        '<a href="../slides/index.html">slides2</a>'
        '<a href="../pdf/Dive-into-Deep-Learning-pytorch.pdf">rel</a>'
        '<a href="./notebooks/d2l-pytorch.zip">relzip</a>'
        '<a href="pdf/parts/Dive-into-Deep-Learning-basics-pytorch.pdf">bare</a>'
        '<a class="nav-link" href="https://github.com/smolix/d2l-neu">GitHub</a>'
        '<a href="https://github.com/smolix/d2l-neu/">home</a>'
        '<a href="https://github.com/smolix/d2l-neu/blob/main/LICENSE">LICENSE</a>'
        '<code>git clone https://github.com/smolix/d2l-neu.git</code>'
        '<a href="https://colab.research.google.com/github/smolix/d2l-neu/blob/notebooks/pytorch/chapter_linear-classification/softmax-regression-scratch.ipynb">colab</a>'
        '<a href="https://colab.research.google.com/github/smolix/d2l-neu/blob/notebooks/mxnet/chapter_linear-classification/softmax-regression-scratch.ipynb">mxnet</a>'
        '<a href="https://cs231n.github.io/assignments2026/assignment1/">ext</a>'
        '<a href="https://d2l.ai/">canon</a>'
        '<a href="/d2l-neu-cn/">already</a>'
    )
    out = _rewrite(src, book, prefix, 'Zoupers/d2l-neu-cn')
    assert 'href="https://d2l.ai/pdf/Dive-into-Deep-Learning-pytorch.pdf"' in out
    assert 'href="https://d2l.ai/notebooks/d2l-pytorch.zip"' in out
    assert 'href="/d2l-neu-cn/static/apple-touch-icon.png"' in out
    assert 'href="/d2l-neu-cn/"' in out
    assert out.count('href="https://d2l.ai/pdf/Dive-into-Deep-Learning-pytorch.pdf"') == 2
    assert 'href="https://d2l.ai/notebooks/d2l-pytorch.zip"' in out
    assert 'href="https://d2l.ai/pdf/parts/Dive-into-Deep-Learning-basics-pytorch.pdf"' in out
    assert out.count('href="https://d2l.ai/slides/index.html"') == 2
    assert 'class="nav-link" href="https://github.com/Zoupers/d2l-neu-cn"' in out
    assert 'href="https://github.com/Zoupers/d2l-neu-cn">home</a>' in out
    assert 'href="https://github.com/smolix/d2l-neu/blob/main/LICENSE"' in out
    assert 'git clone https://github.com/smolix/d2l-neu.git' in out
    assert 'href="https://colab.research.google.com/github/Zoupers/d2l-neu-cn/blob/notebooks/pytorch/chapter_linear-classification/softmax-regression-scratch.ipynb"' in out
    assert 'href="https://colab.research.google.com/github/smolix/d2l-neu/blob/notebooks/mxnet/' in out
    kept = _rewrite(src, book, prefix, UPSTREAM_REPO)
    assert 'class="nav-link" href="https://github.com/smolix/d2l-neu"' in kept
    assert 'href="https://cs231n.github.io/assignments2026/assignment1/"' in out
    assert 'href="https://d2l.ai/">' in out
    again = _rewrite(out, book, prefix)
    assert again == out, again
    # A staged PDF stays on the project site.
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        pdf = root / 'pdf' / 'Dive-into-Deep-Learning-pytorch.pdf'
        pdf.parent.mkdir()
        pdf.write_text('x', encoding='utf-8')
        (root / 'slides').mkdir()
        (root / 'slides' / 'index.html').write_text('s', encoding='utf-8')
        staged = _rewrite(src, root, prefix)
        assert 'href="/d2l-neu-cn/pdf/Dive-into-Deep-Learning-pytorch.pdf"' in staged
        assert 'href="../pdf/Dive-into-Deep-Learning-pytorch.pdf"' in staged
        assert 'href="slides/index.html"' in staged
        assert 'href="../slides/index.html"' in staged
    print('gh_pages_prefix self-test ok')


def main(argv: list[str]) -> int:
    if argv[1:2] == ['--self-test']:
        _self_test()
        return 0
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('book', type=Path, help='rendered book directory (_book)')
    p.add_argument('--profile', type=Path, default=PROFILE)
    args = p.parse_args(argv[1:])
    if not (args.book / 'index.html').is_file():
        raise SystemExit(f'{args.book}/index.html not found; run make html first')
    prefix = project_prefix(args.profile)
    n = rewrite_tree(args.book, prefix, project_repo(args.profile))
    print(f'gh-pages: prefixed {n} html files with {prefix}')
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
