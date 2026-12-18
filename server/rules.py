"""把"应有的音 → 听到的音"的偏差分类：要纠正、可忽略（口音），还是次要。

原则：优先处理容易让听者误解的问题；香港英语和英美口音之间的正常差异不纠正。
这张表是按文献中的优先级写的初版，尚未用真人录音校准。
"""
from __future__ import annotations


VOWEL_CHARS = set("aeiouyæɑɒɔəɚɛɜɪʊʌᵻɐ")
SCHWA_LIKE = {"ə", "ɐ", "ᵻ", "ɚ", "ɪ", "ʌ", "ʊ"}
DIPHTHONGS = {"eɪ", "oʊ", "əʊ", "aɪ", "aʊ", "ɔɪ"}
FUNCTION_WORDS = {
    "a", "an", "the", "to", "of", "for", "and", "or", "but", "at", "from", "as", "than", "that",
    "are", "is", "am", "was", "were", "be", "been", "can", "could", "would", "should", "will", "shall",
    "do", "does", "have", "has", "had", "you", "your", "he", "she", "we", "me", "him", "her", "them",
    "us", "it", "there", "some", "must", "not", "in", "on", "by", "with", "i'm", "you're", "there's",
}
# 英美口音之间、或模型标注习惯造成的差异：不算问题
ACCENT_PAIRS = {frozenset(p) for p in [
    ("ɑː", "æ"), ("ɑː", "ɑ"), ("ɑː", "a"), ("a", "æ"), ("ɒ", "ɑː"), ("ɒ", "ɑ"), ("ɔː", "ɔ"), ("ɔː", "ɒ"), ("ɔ", "ɒ"),
    ("ɑːɹ", "ɑː"), ("oːɹ", "ɔː"), ("ɔːɹ", "ɔː"), ("oːɹ", "ɔːɹ"), ("ɚ", "ə"), ("ɜː", "ɚ"), ("ɜː", "ɜ"),
    ("uː", "ʊ"), ("uː", "u"), ("əʊ", "oʊ"), ("ɐ", "ʌ"), ("ɐ", "ə"), ("ᵻ", "ɪ"), ("ᵻ", "ə"), ("i", "iː"), ("i", "ɪ"),
    ("ɛɹ", "eə"), ("ɪɹ", "ɪə"), ("ʊɹ", "ʊə"), ("ɛ", "e"), ("ɔː", "oː"), ("ɑː", "ɔ"), ("ɔ", "ɑ"), ("ɔː", "ɑː"),
    ("t", "ɾ"), ("d", "ɾ"), ("t", "ʔ"), ("ŋ", "n"), ("l", "ɫ"), ("ɹ", "ɾ"), ("ɹ", "r"),
]}
# 文献列为低优先级的替换：视为口音
LOW_PRIORITY = {("θ", "f"), ("θ", "t"), ("θ", "s"), ("ð", "d"), ("ð", "z"), ("ð", "v"), ("ð", "t")}
FINAL_DEVOICING = {("z", "s"), ("d", "t"), ("v", "f"), ("b", "p"), ("ɡ", "k"), ("g", "k"), ("dʒ", "tʃ"), ("ʒ", "ʃ")}

# 以 s 结尾但不是复数或第三人称词尾的常见词：漏掉这个 s 不算"词尾 -s"问题
NOT_INFLECTED_S = {"this", "us", "yes", "bus", "gas", "plus", "thus", "as", "is", "was", "his", "has", "does", "always",
                   "perhaps", "news", "its", "ours", "yours", "hers", "sales", "series", "there's", "it's", "that's", "let's"}


def inflected_s(w: str) -> bool:
    return w.endswith("s") and not w.endswith("ss") and w not in NOT_INFLECTED_S


HIGH, NORMAL = 2.0, 1.0
THRESHOLD = {HIGH: 2.0, NORMAL: 4.5}   # 判为偏差所需的最小证据（对数似然差，nat）；未校准
# 个别类别容易误报，需要更强的证据。"双元音读成单元音"在合成的母语者语音上出现过误报。
CATEGORY_MIN = {"diphthong": 6.5}

TIPS = {
    ("n_l", "n"): "舌尖頂住上齒齦，把口腔完全封住，讓聲音從鼻子出來。",
    ("n_l", "l"): "舌尖頂住上齒齦，但舌頭兩邊留空，讓氣流從口腔出來，不要走鼻子。",
    ("r_l", "ɹ"): "舌尖向後捲起，不要碰到上顎，嘴唇稍微收圓。",
    ("r_l", "l"): "舌尖要實在地頂住上齒齦，不要捲起來。",
    ("r_w", "ɹ"): "除了收圓嘴唇，舌尖還要向後捲起。",
    ("v_w", "v"): "上齒輕咬下唇，讓氣流摩擦出聲，不要把嘴唇收圓。",
    ("v_w", "w"): "嘴唇收圓，牙齒不要碰到下唇。",
    ("v_f", "v"): "口型和 /f/ 一樣，但聲帶要震動，可以把手放在喉嚨感受。",
    ("z_s", "z"): "舌頭位置和 /s/ 一樣，但聲帶要震動。",
    ("ee_i", "iː"): "試把舌頭抬高一點、往前一點，嘴角稍微拉開。",
    ("ee_i", "ɪ"): "試把舌頭稍微放低、放鬆，嘴角不用拉開。",
    ("e_ae", "æ"): "嘴巴張大一點，下巴往下拉。",
    ("e_ae", "ɛ"): "嘴巴不用張那麼大。",
    ("diphthong", None): "這個音要有滑動：由第一個口型滑到第二個口型，不要只停在一個位置。",
    ("cluster", None): "開頭的兩個輔音都要讀出來，中間不要漏掉。",
    ("final_s", None): "詞尾的 s 要輕輕帶出來，不要漏掉。",
    ("final_ed", None): "詞尾的 -ed 要輕輕帶出來，不要漏掉。",
}


def is_vowel(p: str) -> bool:
    return any(c in VOWEL_CHARS for c in p) and p not in ("j", "w")


def classify(expected: str, heard: str | None, *, word: str, index: int, phones: list[str]):
    """返回 (类别, 权重)；返回 None 表示忽略。heard 为 None 表示这个音没有被听到。"""
    w = word.lower()
    last = index == len(phones) - 1
    first = index == 0
    # 词首辅音丛的范围
    onset = 0
    while onset < len(phones) and not is_vowel(phones[onset]):
        onset += 1

    if heard is None:  # ---- 漏读 ----
        if is_vowel(expected):
            return None if expected in SCHWA_LIKE else ("vowel_missing", NORMAL)
        if expected == "ɹ" and index > 0 and is_vowel(phones[index - 1]) and (last or not is_vowel(phones[index + 1])):
            return None                                   # 元音后的 r 不读：英式读法
        if onset >= 2 and index < onset:
            return ("cluster", HIGH)                      # please → peas
        if last and len(phones) > 1:
            if expected in ("s", "z") and inflected_s(w):
                return ("final_s", HIGH)                  # tasks → task
            if expected in ("t", "d") and w.endswith("ed"):
                return ("final_ed", HIGH)                 # walked → walk
            if expected in ("p", "t", "k", "b", "d", "ɡ", "g", "l"):
                return None                               # 词尾塞音不除阻、dark l：口音
        return ("consonant_missing", NORMAL)

    pair = (expected, heard)
    if frozenset(pair) in ACCENT_PAIRS or pair in LOW_PRIORITY:
        return None
    ev, hv = is_vowel(expected), is_vowel(heard)

    if ev and hv:  # ---- 元音 ----
        if heard in SCHWA_LIKE and w in FUNCTION_WORDS:
            return None                                   # 虚词弱读（a、the、to、are…）是正常的连贯语流
        if w in FUNCTION_WORDS and ({expected, heard} <= {"iː", "ɪ", "i"} or {expected, heard} <= {"ɛ", "æ", "e"}):
            return None                                   # 虚词里的元音本来就会弱化（and、been、he…），不当作混淆
        if {expected, heard} <= {"iː", "ɪ", "i"}:
            return ("ee_i", HIGH)
        if {expected, heard} <= {"ɛ", "æ", "e"}:
            return ("e_ae", HIGH)
        if expected in DIPHTHONGS and heard not in DIPHTHONGS:
            return ("diphthong", HIGH)
        if heard in SCHWA_LIKE and (w in FUNCTION_WORDS or expected in SCHWA_LIKE):
            return None                                   # 虚词弱读是正常的连贯语流
        return ("vowel_other", NORMAL)

    if not ev and not hv:  # ---- 辅音 ----
        if {expected, heard} == {"n", "l"}:
            return ("n_l", HIGH)
        if {expected, heard} == {"ɹ", "l"}:
            return ("r_l", HIGH)
        if pair == ("ɹ", "w"):
            return ("r_w", HIGH)
        if {expected, heard} == {"v", "w"}:
            return ("v_w", HIGH)
        if last and pair in FINAL_DEVOICING:
            return None                                   # 词尾清化：口音
        if pair == ("v", "f"):
            return ("v_f", HIGH)
        if pair == ("z", "s") and first:
            return ("z_s", HIGH)
        return ("consonant_other", NORMAL)

    if expected == "l" and last:
        return None                                       # dark l 元音化：口音
    return ("other", NORMAL)


def tip_for(category: str, expected: str) -> str | None:
    return TIPS.get((category, expected)) or TIPS.get((category, None))


# ---------- 练习目标：把检测类别归到目标，并统计每句话里各目标有多少次"机会" ----------
FEATURE_OF = {"n_l": "n_l", "r_l": "r", "r_w": "r", "v_w": "v", "v_f": "v", "z_s": "z_s", "cluster": "cluster",
              "final_s": "final_s", "final_ed": "final_ed", "ee_i": "ee_i", "e_ae": "e_ae", "diphthong": "diphthong"}


def opportunities(words: list[tuple[str, list[str]]]) -> dict:
    """words: [(单词, [音素…])]。返回 {目标: 机会次数}，用来把"出现几次问题"换算成比例。"""
    n = {}

    def add(k):
        n[k] = n.get(k, 0) + 1

    for word, phones in words:
        w = word.lower()
        onset = 0
        while onset < len(phones) and not is_vowel(phones[onset]):
            onset += 1
        if onset >= 2:
            add("cluster")
        for i, p in enumerate(phones):
            last = i == len(phones) - 1
            if p == "n" or (p == "l" and not last):
                add("n_l")
            elif p == "ɹ" and (i == 0 or last or is_vowel(phones[i + 1]) or not is_vowel(phones[i - 1])):
                add("r")
            elif p == "v":
                add("v")
            elif p == "z" and i == 0:
                add("z_s")
            elif p in ("iː", "ɪ", "i"):
                add("ee_i")
            elif p in ("ɛ", "æ", "e"):
                add("e_ae")
            elif p in DIPHTHONGS:
                add("diphthong")
            if last and len(phones) > 1:
                if p in ("s", "z") and inflected_s(w):
                    add("final_s")
                if p in ("t", "d") and w.endswith("ed"):
                    add("final_ed")
    return n


def accent_label(expected: str, heard: str | None, *, index: int, phones: list[str]) -> str | None:
    """被有意放过的差异里，哪些值得告诉用户"这是口音，不用改"。其余（英美差异等）不显示。"""
    last = index == len(phones) - 1
    if heard is None:
        if last and expected in ("p", "t", "k", "b", "d", "ɡ", "g"):
            return "詞尾的 p、t、k 等不送氣或不爆破"
        if last and expected == "l":
            return "詞尾的 l 讀得像元音"
        return None
    if (expected, heard) in LOW_PRIORITY:
        return "th 音讀成 f、d 等"
    if last and (expected, heard) in FINAL_DEVOICING:
        return "詞尾濁音讀得像清音"
    if expected == "l" and last:
        return "詞尾的 l 讀得像元音"
    if {expected, heard} == {"uː", "ʊ"}:
        return "長短 u 不分"
    return None
