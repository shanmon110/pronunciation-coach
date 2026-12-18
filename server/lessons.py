"""课程内容：每个最小对立的两句候选句，以及它们的音素序列。

音素符号必须是听音模型词表（espeak IPA）里的符号。
每句可以有多种读法（英式/美式元音、弱读、词尾 t 不除阻等），
打分时取最匹配的一种，这样口音差异不会影响 /n/ 与 /l/ 的比较。
"""
from itertools import product


def _variants(*slots):
    """slots 的每一项是若干可选片段；返回所有组合。"""
    return [sum((list(part) for part in combo), []) for combo in product(*slots)]


def _risk(onset):
    return _variants(
        [["ð", "ɛ", "ɹ", "z"], ["ð", "eə", "z"], ["ð", "ɛ", "z"]],   # There's
        [[onset]],
        [["oʊ"], ["əʊ"]],                                            # no / low
        [["ɹ", "ɪ", "s", "k"]],                                      # risk
    )


def _mode(onset):
    return _variants(
        [["s", "w", "ɪ", "tʃ"]],                                     # Switch
        [["t", "ə"], ["t", "uː"], ["t", "ʊ"]],                       # to
        [[onset]],
        [["aɪ", "t"], ["aɪ"]],                                       # night / light
        [["m", "oʊ", "d"], ["m", "əʊ", "d"]],                        # mode
    )


PAIRS = {
    "no-low": {
        "no": {"text": "There's no risk.", "phonemes": _risk("n")},
        "low": {"text": "There's low risk.", "phonemes": _risk("l")},
    },
    "night-light": {
        "night": {"text": "Switch to night mode.", "phonemes": _mode("n")},
        "light": {"text": "Switch to light mode.", "phonemes": _mode("l")},
    },
}
