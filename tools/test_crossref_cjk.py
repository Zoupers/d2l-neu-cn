"""A Chinese word may follow a cross-reference with no space.

Pandoc would otherwise swallow the word into the citation key, and Quarto
warns ``Unable to resolve crossref``.
"""
import importlib.util
import pathlib
import sys
import unittest

TOOLS = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(TOOLS))


def _load():
    spec = importlib.util.spec_from_file_location(
        'd2l_preprocess', TOOLS / 'd2l_preprocess.py')
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


TR = _load().translate_directives


class CrossrefCjk(unittest.TestCase):
    def test_numref_and_eqref_stop_before_chinese(self):
        src = (
            ':numref:`fig_cnn-rnn-self-attention`和'
            ':numref:`tab_cnn-rnn-attn`把一维卷积'
            ':eqref:`eq_multihead-flops`的主导'
        )
        out = TR(src)
        self.assertEqual(
            out,
            '@fig-cnn-rnn-self-attention{}和'
            '\u200b@tbl-cnn-rnn-attn{}把一维卷积'
            '\u200b@eq-multihead-flops{}的主导')

    def test_ref_and_citet_stop_before_chinese(self):
        src = (
            ':ref:`sec_positional-information`的主题 '
            ':citet:`Vaswani.Shazeer.Parmar.ea.2017`提出'
        )
        out = TR(src)
        self.assertIn('@sec-positional-information{}的主题', out)
        self.assertIn('@Vaswani.Shazeer.Parmar.ea.2017{}提出', out)

    def test_ascii_punctuation_is_unchanged(self):
        src = (
            'See :numref:`sec_linear-regression` for details. '
            ':eqref:`eq_linear`. '
            '(:numref:`sec_foo`), :numref:`sec_bar`.'
        )
        out = TR(src)
        self.assertEqual(
            out,
            'See @sec-linear-regression for details. '
            '@eq-linear. '
            '(@sec-foo), @sec-bar.')

    def test_chinese_before_and_after(self):
        src = '在:numref:`sec_attention-scoring-functions`的例子'
        self.assertEqual(
            TR(src),
            '在\u200b@sec-attention-scoring-functions{}的例子')
        src = '被:eqref:`eq_multihead-flops`漏掉了'
        self.assertEqual(TR(src), '被\u200b@eq-multihead-flops{}漏掉了')
        src = '见:citet:`Vaswani.Shazeer.Parmar.ea.2017`提出'
        self.assertEqual(
            TR(src),
            '见\u200b@Vaswani.Shazeer.Parmar.ea.2017{}提出')

    def test_double_backticks(self):
        src = ':numref:``fig_window-receptive-field``给出'
        self.assertEqual(
            TR(src), '@fig-window-receptive-field{}给出')


if __name__ == '__main__':
    unittest.main()
