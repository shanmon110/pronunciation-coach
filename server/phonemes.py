"""把英文句子转成音素序列（espeak IPA，与听音模型的词表一致）。

同时给出美式和英式两种读法；比对时取与录音更接近的一种，
这样用户说哪种口音都不会被当成错误。
"""
import re
from functools import lru_cache

from phonemizer.backend import EspeakBackend
from phonemizer.separator import Separator

ACCENTS = ("en-us", "en-gb")
_SEP = Separator(phone=" ", word=" | ", syllable="")
_WORD_RE = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?")


@lru_cache(maxsize=None)
def _backend(accent):
    return EspeakBackend(accent, preserve_punctuation=False, with_stress=False)


def split_words(text: str) -> list[str]:
    return _WORD_RE.findall(text.replace("’", "'"))


def _phonemize(accent, chunks):
    out = _backend(accent).phonemize(chunks, separator=_SEP, strip=True)
    return [[g.split() for g in line.split("|") if g.strip()] for line in out]


def g2p(text: str, accent: str, vocab: dict) -> list[tuple[str, list[str]]]:
    """返回 [(单词, [音素...]), ...]。词表里没有的符号会被丢弃。"""
    words = split_words(text)
    if not words:
        return []
    groups = _phonemize(accent, [" ".join(words)])[0]
    if len(groups) != len(words):
        # espeak 有时把两个词并成一组（如 "in the"）；这时逐词转换，保证词和音素一一对应
        groups = [sum(g, []) for g in _phonemize(accent, words)]
    return [(w, [p for p in g if p in vocab]) for w, g in zip(words, groups)]
