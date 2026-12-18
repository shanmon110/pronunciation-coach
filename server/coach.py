"""发音教练：把一段录音变成一轮对话。

分工：
  - 听音模型（diagnose.py）决定"哪里有问题"——这是唯一的判断来源；
  - 教练说的话由固定句式生成；文字大模型只做轻度改写，改写结果必须保留关键信息，否则退回固定句式；
  - 练习句子来自人工编写的题库（items.py），大模型不出题。
"""
from __future__ import annotations

import secrets

import numpy as np
import difflib
import re
import time
from dataclasses import dataclass, field

import items
import rules
from listener import _edit_distance
from models import has_cjk
from phonemes import split_words

try:
    from opencc import OpenCC
    _to_hk = OpenCC("s2hk").convert
except Exception:  # 没装 opencc 也能运行，只是不保证繁体
    _to_hk = lambda s: s  # noqa: E731

MAX_WORDS = 14
SAME_SENTENCE = 0.5        # 识别结果与当前句子的相似度达到这个值，就当作在练当前句子
NORMAL_MIN_EVIDENCE = 6.0  # 非高优先级的问题，证据要更强才会被提出来
MAX_UNSURE = 2             # 同一个词连续这么多次"听成另一个词但证据不足"，就不再要求重读
MAX_FAILS = 3              # 同一个问题连续这么多次没过，就建议先换一句
MAX_JOIN_ADVICE = 2        # 同一句话里，连读建议最多提这么多次

GREETING = "你好！你讀畫面上的句子，我會聽你的發音、指出最影響理解的一個問題，再陪你反覆練。"
GREETING_FREE = "你好！輸入或直接讀一句你想練的英文句子，我會聽你的發音、指出問題，再陪你反覆練。"

REPHRASE_SYSTEM = """你是英語發音教練，對象是香港的英語學習者。
把用戶給的這段回饋改寫得更自然，像面對面指導時說的話，用繁體中文書面語。
不可增加或刪去任何資訊，不可加入稱讚、評價或其他建議；英文單詞和斜線內的音標必須原樣保留。
只輸出改寫後的那段話，不超過 90 字。"""

NEXT_RE = re.compile(r"換|轉|下一|另一|新的|next|another|^\s*(好|好的|可以|行|ok)[，。！!. ]*$", re.I)

# 朗读时把音标换成读得出来的说法
SPOKEN = {"ɹ": "r", "æ": "a", "iː": "長音 e", "ɪ": "短音 i", "ɛ": "e", "θ": "th", "ð": "th", "ʃ": "sh", "ʒ": "zh",
          "tʃ": "ch", "dʒ": "j", "eɪ": "a", "oʊ": "o", "əʊ": "o", "aɪ": "i", "aʊ": "ow", "ɔɪ": "oy", "uː": "oo",
          "ŋ": "ng", "ə": "弱音", "ɑː": "ah", "ɔː": "aw", "ʊ": "短音 u", "ʌ": "u", "j": "y"}


@dataclass
class Session:
    uid: str | None = None
    feature: str | None = None          # 正在练的目标；None 表示自由练习
    target: str | None = None
    used: list = field(default_factory=list)
    attempts: int = 0
    fails: int = 0                      # 同一个问题连续没过的次数
    join_advice: int = 0
    unsure: int = 0                     # 连续"证据不足"的次数
    last_focus: dict | None = None
    last_coach: str = ""
    drill: str | None = None            # 预设短练习的编号（例如 ship）；自由输入和题库句子是 None
    kind: str = "practice"              # 记入档案时的类别：practice | transfer（由"試試新詞"进入）
    recordings: int = 0                 # 这一句收到过几段录音（同一段重试分析不重复计）
    valid: int = 0                      # 其中有几段得出了明确的分析结果（听不清、证据不足不算）
    replies: dict = field(default_factory=dict)   # 最近一段录音的编号 → 当时的回应；重试时原样返回
    tid: str = ""                       # 当前目标句的记号；换句就换。录音带着它来，对不上就是给上一句的，不处理
    updated: float = field(default_factory=time.time)


def _trim_variants(wav, rate: int = 16000):
    """裁掉首尾静音后的两种版本：紧贴语音的，和前后各补一小段静音的。录音不是数组（测试里的占位）或没有明显声音时不给。"""
    if not isinstance(wav, np.ndarray) or len(wav) < rate // 5:
        return
    hop = rate // 50
    frames = wav[:len(wav) // hop * hop].reshape(-1, hop)
    level = np.sqrt((frames.astype(np.float64) ** 2).mean(axis=1))
    loud = np.flatnonzero(level > max(0.008, 0.1 * float(level.max())))
    if not len(loud):
        return
    margin = int(0.12 * rate)
    cut = wav[max(0, loud[0] * hop - margin): min(len(wav), (loud[-1] + 1) * hop + margin)]
    pad = np.zeros(int(0.3 * rate), dtype=wav.dtype)
    if len(cut) < len(wav) - hop:
        yield cut
    yield np.concatenate([pad, cut, pad])


def _similarity(a: str, b: str) -> float:
    wa, wb = [w.lower() for w in split_words(a)], [w.lower() for w in split_words(b)]
    if not wa or not wb:
        return 0.0
    return 1 - _edit_distance(wa, wb) / max(len(wa), len(wb))


def word_hints(target: str, heard: str) -> dict:
    """语音识别结果里，哪些词和目标句不一样：{目标句里的序号: 识别成的词}。只取一对一替换的词。"""
    tw, hw = split_words(target), split_words(heard)
    sm = difflib.SequenceMatcher(None, [w.lower() for w in tw], [w.lower() for w in hw], autojunk=False)
    out = {}
    for op, a1, a2, b1, b2 in sm.get_opcodes():
        if op == "replace" and a2 - a1 == b2 - b1:
            out.update({a1 + k: hw[b1 + k] for k in range(a2 - a1)})
    return out


def _clean_sentence(text: str) -> str:
    return " ".join(split_words(text))


def _strip_praise(text: str) -> str:
    """大模型偶尔会加上检测结果里没有的称赞，这里按分句删掉。"""
    clauses = re.findall(r"[^，。！？!?]+[，。！？!?]?", text)
    kept = [c for c in clauses if not re.search(r"不錯|很棒|完美|地道|沒問題|很好|真好|太好", c)]
    return "".join(kept).strip() or text


def speech_text(text: str) -> str:
    return re.sub(r"/([^/\s]{1,4})/", lambda m: " " + SPOKEN.get(m.group(1), m.group(1) if m.group(1).isascii() else "這個音") + " ", text)


def feature_counts(d: dict) -> tuple[dict, dict]:
    """从一次诊断结果算出 {目标: [机会, 问题]} 和 {目标: [出问题的词]}。"""
    counts = {k: [n, 0] for k, n in rules.opportunities([(w["word"], [p["p"] for p in w["phones"]]) for w in d["words"]]).items()}
    words = {}
    for i in d["issues"]:
        k = rules.FEATURE_OF.get(i["category"])
        if k and i["priority"] == "high":
            c = counts.setdefault(k, [1, 0])
            c[1] = min(c[1] + 1, max(c[0], 1))
            words.setdefault(k, []).append(i["word"])
    if d["links"]:
        bad = [l for l in d["links"] if not l["linked"]]
        counts["linking"] = [len(d["links"]), len(bad)]
        words["linking"] = [f"{l['after']} {l['before']}" for l in bad]
    return counts, words


class Coach:
    def __init__(self, diagnoser, transcriber, chat, store=None):
        self.diag, self.asr, self.chat, self.store = diagnoser, transcriber, chat, store
        # "其他元音/辅音"这类不属于练习目标的提示，只在听音模型和 espeak 标音习惯一致（wav2vec2）时才提；
        # POWSM 的标音习惯不同（例如 was、lunch 的元音），在读对的句子上也会给出很强的"证据"，所以不提。
        self.other_remarks = getattr(getattr(diagnoser, "L", None), "single_token", True)
        self.sessions: dict[str, Session] = {}

    def session(self, sid: str) -> Session:
        now = time.time()
        if len(self.sessions) > 500:
            for k in [k for k, s in self.sessions.items() if now - s.updated > 3600]:
                del self.sessions[k]
        s = self.sessions.setdefault(sid, Session())
        s.updated = now
        return s

    # ---------- 入口 ----------
    def start(self, sid: str, uid: str | None = None, feature: str | None = None) -> dict:
        feature = feature if feature in items.FEATURES else None
        s = self.sessions[sid] = Session(uid=uid, feature=feature)
        if not feature:
            s.last_coach = GREETING_FREE
            return self._reply(s, "chat", GREETING_FREE)
        out = self._next(s, GREETING + f"今天練{items.FEATURES[feature]['name']}。")
        s.last_coach = out["coach_text"]
        return out

    def next(self, sid: str) -> dict:
        s = self.session(sid)
        return self._next(s, "好，換一句。")

    def set_drill(self, sid: str, uid: str | None, drill: str, transfer: bool = False) -> dict | None:
        """短练习：换成一题预设的词和例句。新的一题从零开始计数，不带上一题的任何记录。"""
        d = items.DRILLS.get(drill)
        if not d:
            return None
        s = self.sessions[sid] = Session(uid=uid, feature=d["feature"], drill=drill, kind="transfer" if transfer else "practice")
        self._set_target(s, _clean_sentence(d["sentence"]))
        s.last_coach = "先聽示範，準備好後再錄音。"
        return self._reply(s, "chat", s.last_coach, demo={"sentence": s.target})

    def set_sentence(self, sid: str, text: str) -> dict:
        s = self.session(sid)
        sentence = _clean_sentence(text)
        if not sentence or len(split_words(sentence)) > MAX_WORDS:
            return self._reply(s, "chat", f"請給我一句不超過 {MAX_WORDS} 個詞的英文句子。")
        self._set_target(s, sentence)
        s.drill, s.kind = None, "practice"
        return self._reply(s, "chat", "好，練這一句。", demo={"sentence": sentence})

    def turn(self, sid: str, wav, rid: str | None = None, fixed: bool = False, tid: str | None = None) -> dict:
        """rid：这段录音的编号。同一段录音再次送来（断网后重试分析）时原样返回上次的结果，不重复计数、不重复入档。
        fixed：用户是对着画面上的句子主动录音的，这段录音只当作这一句来分析，不当作对话或新句子。"""
        s = self.session(sid)
        if rid and rid in s.replies:
            return {**s.replies[rid], "replayed": True}
        if tid and tid != s.tid:
            # 这段录音是给上一句的（换句之后才送到）：不分析、不计数
            return {"kind": "stale", "coach_text": "", "target": s.target, "tid": s.tid}
        s.recordings += 1
        out = self._turn(s, wav, fixed)
        out.update(recording_no=s.recordings, valid_no=s.valid)
        s.last_coach = out["coach_text"]
        if rid:
            s.replies = {rid: out}
        return out

    def _set_target(self, s: Session, sentence: str):
        s.target, s.attempts, s.fails, s.join_advice, s.unsure, s.last_focus = sentence, 0, 0, 0, 0, None
        s.recordings, s.valid, s.replies = 0, 0, {}
        s.tid = secrets.token_hex(4)

    def _next(self, s: Session, text: str) -> dict:
        """换一句：有目标时从题库里取含同一个目标的新句子（迁移练习）。"""
        if not s.feature:
            return self._reply(s, "chat", "請輸入或直接讀一句你想練的英文句子。")
        sentence = items.pick(s.feature, s.used)
        s.used.append(sentence)
        self._set_target(s, _clean_sentence(sentence))
        return self._reply(s, "chat", text, demo={"sentence": s.target})

    def _hear(self, wav, target: str | None) -> str:
        """语音识别。识别结果为空、或和目标句对不上时，把首尾的静音裁掉再识别（最多再试两种裁法）：
        同一段话，开头的静音长一点或短一点，识别模型偶尔会什么都不输出。裁法与内容无关，只看音量。"""
        heard = self.asr.transcribe(wav)
        ok = lambda h: bool(h) and (not target or _similarity(h, target) >= SAME_SENTENCE)
        if ok(heard):
            return heard
        for variant in _trim_variants(wav):
            again = self.asr.transcribe(variant)
            if ok(again):
                return again
            heard = heard or again
        return heard

    def _turn(self, s: Session, wav, fixed: bool = False) -> dict:
        heard = self._hear(wav, s.target if fixed else None)      # 对话模式下说别的话是正常的，只在识别为空时重试
        if fixed and s.target:
            # 对着目标句录的音：只当作这一句来分析，不当作对话，也不换成新句子。
            # 但"确实有人在读这一句"仍然要有语音识别的旁证：声学分析只在目标句的音里挑，噪音也可能被硬对上去。
            if not heard:
                return self._reply(s, "unclear", "我沒有聽到清楚的說話聲，暫時無法判斷。請靠近咪高峰，再錄一次。",
                                   demo={"sentence": s.target}, verdict="rejected", reason="no_speech")
            if _similarity(heard, s.target) < SAME_SENTENCE:
                return self._reply(s, "unclear", "我聽到的和目標句不一樣，暫時無法判斷。準備好後，再錄一次這一句。",
                                   heard=heard, demo={"sentence": s.target}, verdict="rejected", reason="mismatch")
            return self._practice(s, wav, heard)
        # 1. 先看是不是在练当前句子（容忍识别错几个词）
        if s.target and _similarity(heard, s.target) >= SAME_SENTENCE:
            return self._practice(s, wav, heard)
        # 2. 否则：中文 → 对话；英文 → 新的练习句子（只在自由练习时）
        if not heard:
            return self._reply(s, "unclear", "我沒有聽清楚，請再說一次。")
        if has_cjk(heard):
            return self._chat(s, heard)
        sentence = _clean_sentence(heard)
        n = len(split_words(sentence))
        if n == 0:
            return self._reply(s, "unclear", "我沒有聽清楚，請再說一次。", heard=heard)
        if s.feature and s.target:
            return self._reply(s, "unclear", "我聽到的和畫面上的句子不一樣。準備好後，再錄一次這一句。", heard=heard, demo={"sentence": s.target})
        if n > MAX_WORDS:
            return self._reply(s, "chat", f"這句有點長，請選一句不超過 {MAX_WORDS} 個詞的句子。", heard=heard)
        self._set_target(s, sentence)
        return self._practice(s, wav, heard, new=True)

    # ---------- 练习 ----------
    def _practice(self, s: Session, wav, heard: str, new: bool = False) -> dict:
        d = self.diag.diagnose(wav, s.target, word_hints(s.target, heard))
        if d["status"] != "ok":
            msg = {"no_speech": "我沒有聽到清楚的聲音，暫時無法判斷。請靠近咪高峰，再錄一次。",
                   "mismatch": "這段錄音和目標句對不上，暫時無法判斷。請在安靜一點的地方，靠近咪高峰，再錄一次這一句。"
                   }.get(d["status"], "這一句我處理不了，請換一句短一點的。")
            return self._reply(s, "unclear", msg, heard=heard, demo={"sentence": s.target}, verdict="rejected", reason=d["status"])
        s.attempts += 1

        issues = d["issues"]
        on_target = lambda i: bool(s.feature) and rules.FEATURE_OF.get(i["category"]) == s.feature
        focus = next((i for i in issues if i["priority"] == "high" and on_target(i)), None) \
            or next((i for i in issues if i["priority"] == "high"), None) \
            or next((i for i in issues if i["evidence"] >= NORMAL_MIN_EVIDENCE and (self.other_remarks or i["category"] in rules.FEATURE_OF)), None)
        # 语音识别听成了另一个词，但声音上的证据不够：既不放行，也不说读错
        unsure = None if focus else next(iter(d.get("unsure") or []), None)
        second = None
        if unsure and hasattr(self.chat, "listen"):
            second = self._second_listen(wav, s.target, unsure)
            if second["result"] == "confirmed":
                focus = {"category": unsure.get("category"), "priority": "high", "word": unsure["word"],
                         "word_index": unsure["word_index"], "expected": unsure["expected"], "heard": unsure["heard"],
                         "evidence": unsure["evidence"], "transcript_word": unsure["heard_word"],
                         "tip": rules.tip_for(unsure.get("category"), unsure["expected"]), "source": "second_listen"}
                unsure = None
            elif second["result"] == "cleared":
                unsure = None
        s.unsure = s.unsure + 1 if unsure else 0
        # 证据不足的这一段不算成功、不算错误，也不记入档案；有明确结果的才算"有效分析"
        if not unsure:
            s.valid += 1
            if self.store and s.uid:
                counts = feature_counts(d)[0]
                k = rules.FEATURE_OF.get(focus["category"]) if focus and focus.get("source") == "second_listen" else None
                if k:                                   # 复核确认的问题不在声学分析的问题列表里，这里补记
                    c = counts.setdefault(k, [1, 0])
                    c[1] = min(c[1] + 1, max(c[0], 1))
                self.store.record(s.uid, s.kind, counts, recs=1, source=s.drill)
        # 连读建议：先看"辅音 + 元音"之间有没有断开，再看其他明显的停顿
        join = None
        if not focus and not unsure and s.join_advice < MAX_JOIN_ADVICE:
            link = next((l for l in d["links"] if not l["linked"]), None)
            if link:
                join = {"link": True, "after": link["after"], "before": link["before"], "consonant": link["consonant"]}
            elif d["pauses"]:
                join = {"link": False, "after": d["pauses"][0]["after"], "before": d["pauses"][0]["before"]}

        prev, improved = s.last_focus, None
        if prev:
            if prev.get("join"):
                improved = not any((x["after"], x["before"]) == (prev["after"], prev["before"])
                                   for x in d["pauses"] + [l for l in d["links"] if not l["linked"]])
            else:
                # 只有这次对同一个音有明确的"没问题"证据，才说改好了；证据不足不算
                improved = not any(i["word_index"] == prev["word_index"] and i["expected"] == prev["expected"]
                                   for i in issues + (d.get("unsure") or []))

        same = bool(focus and prev and not prev.get("join")
                    and (prev["word_index"], prev["expected"]) == (focus["word_index"], focus["expected"]))
        s.fails = s.fails + 1 if same else (1 if focus else 0)
        stuck = s.fails >= MAX_FAILS

        parts, must = [], []
        if improved:
            parts.append(f"上次指出的 {prev['summary']}，這次沒有再出現。")
        if focus and stuck:
            parts.append(f"{focus['word']} 的 /{focus['expected']}/ 連續幾次都還沒過，不用勉強。可以先聽示範，或者換一句練另一句。")
            must = [focus["word"], f"/{focus['expected']}/", "換一句"]
        elif focus and focus.get("transcript_word"):
            parts.append(f"你讀的 {focus['word']} 聽起來像 {focus['transcript_word']}：/{focus['expected']}/ 讀成了 /{focus['heard']}/。"
                         f"{focus['tip'] or ''}可以先聽兩個示範，再錄一次。")
            must = [focus["word"], focus["transcript_word"], f"/{focus['expected']}/"]
        elif focus:
            what = f"聽起來像 /{focus['heard']}/" if focus["heard"] else "沒有讀出來"
            parts.append(f"{focus['word']} 的 /{focus['expected']}/ {what}。{focus['tip'] or '留意這個音，可以先聽示範。'}準備好後再錄一次。")
            must = [focus["word"], f"/{focus['expected']}/"]
        elif unsure and s.unsure > MAX_UNSURE:
            parts.append(f"{unsure['word']} 這個詞，機器幾次都聽成 {unsure['heard_word']}，但證據不夠，不能確定是讀錯。可以繼續練，或者換一句。")
            must = [unsure["word"], unsure["heard_word"]]
        elif unsure:
            parts.append(f"我聽到的詞似乎是 {unsure['heard_word']}，但不太確定。可以先聽兩個示範，再錄一次，留意 {unsure['word']}。")
            must = [unsure["word"], unsure["heard_word"], "不太確定"]
        elif join and join["link"]:
            parts.append(f"建議把 {join['after']} 和 {join['before']} 連起來讀：{join['after']} 詞尾的 /{join['consonant']}/ 直接接到 {join['before']}，中間不要斷開。再錄一次時試試看。")
            must = [join["after"], join["before"]]
        elif join:
            parts.append(f"{join['after']} 和 {join['before']} 之間停了一下，試著連起來讀。再錄一次時試試看。")
            must = [join["after"], join["before"]]
        else:
            parts.append("這次機器沒有聽到明顯問題。" +
                         ("可以試試新詞，看看換一個詞是否一樣穩。" if s.drill else
                          "可以換一句，試試另一句有同樣重點的句子。" if s.feature else "可以換一句再練。"))
            must = ["沒有聽到明顯問題"]
        text = self._say("".join(parts), must)

        if focus:
            s.last_focus = {"word_index": focus["word_index"], "expected": focus["expected"],
                            "summary": f"{focus['word']} 的 /{focus['expected']}/"}
            demo = {"word": focus["word"], "contrast": focus.get("transcript_word"), "sentence": s.target}
        elif unsure:
            demo = {"word": unsure["word"], "contrast": unsure["heard_word"], "sentence": s.target}
        elif join:
            s.join_advice += 1
            s.last_focus = {"join": True, "after": join["after"], "before": join["before"],
                            "summary": f"{join['after']} 和 {join['before']} 之間的斷開"}
            demo = {"sentence": s.target}
        else:
            s.last_focus, demo = None, None
        return self._reply(s, "feedback", text, heard=heard, demo=demo, diagnosis=d, attempt=s.attempts, focus=focus,
                           join=join, improved=improved, new_sentence=new, stuck=stuck, unsure=unsure, second_listen=second,
                           clean=not focus and not join and not unsure,
                           verdict="unsure" if unsure else "linking" if join and not focus else "clean" if not focus
                           else "issue" if not s.feature else "target_issue" if on_target(focus) else "side_issue")

    # ---------- 对话 ----------
    def _chat(self, s: Session, heard: str) -> dict:
        if s.feature and NEXT_RE.search(_to_hk(heard).replace(" ", "")):
            return {**self._next(s, "好，換一句。"), "heard": heard}
        # 其他中文：固定回应，不让大模型自由发挥
        reply = "你可以讀出畫面上的句子，或說「換一句」。" if s.feature else "你可以輸入或直接讀一句想練的英文句子。"
        return self._reply(s, "chat", reply, heard=heard)

    # ---------- 工具 ----------
    def _second_listen(self, wav, target: str, unsure: dict) -> dict:
        """证据不足时，请能听录音的措辞模型做一次二选一复核：目标词，还是语音识别听成的那个词。
        两个选项正反各问一次，两次答案一致才算数；否则维持"不确定"。它只在这种情况下参与，不做主判断。"""
        n = -1

        def blank(m):
            nonlocal n
            n += 1
            return "___" if n == unsure["word_index"] else m.group(0)

        carrier = re.sub(r"[A-Za-z][A-Za-z']*", blank, target.replace("’", "'"))
        a, b = unsure["word"].lower(), unsure["heard_word"].lower()
        ask = lambda x, y: self.chat.listen(
            wav, f'The speaker reads the sentence "{carrier}". Which word do they say in place of the blank: "{x}" or "{y}"? '
                 "Listen to that word carefully. Answer with only that one word.").strip().strip('"\'.。 ').lower()
        try:
            answers = [ask(a, b), ask(b, a)]
        except Exception:
            return {"result": "failed", "answers": []}
        result = "confirmed" if answers == [b, b] else "cleared" if answers == [a, a] else "undecided"
        return {"result": result, "answers": answers}

    def _say(self, template: str, must: list[str]) -> str:
        """让大模型把固定句式改写得自然一点；关键信息缺失或变长太多，就用回固定句式。"""
        try:
            text = _strip_praise(_to_hk(self.chat.generate(REPHRASE_SYSTEM, template, max_new_tokens=160, temperature=0.4)).replace("\n", ""))
            same_ipa = sorted(re.findall(r"/[^/\s]{1,6}/", text)) == sorted(re.findall(r"/[^/\s]{1,6}/", template))
            same_en = {w.lower() for w in split_words(text)} == {w.lower() for w in split_words(template)}
            if (has_cjk(text) and same_ipa and same_en and len(text) <= max(len(template) * 1.4, len(template) + 15)
                    and all(m.lower() in text.lower() for m in must)):
                return text
        except Exception:
            pass
        return template

    def _reply(self, s: Session, kind: str, text: str, **extra) -> dict:
        out = {"kind": kind, "coach_text": text, "speech_text": speech_text(text), "target": s.target,
               "feature": s.feature, "drill": s.drill, "tid": s.tid, "recording_no": s.recordings, "valid_no": s.valid, **extra}
        if s.target:
            # 句子里有可靠的对立词时，界面会多给一个示范（聽 sit / 聽 seat）
            out["contrast"] = items.contrast_for(split_words(s.target), s.feature)
        nxt = items.DRILLS.get(s.drill, {}).get("next")
        if nxt:
            out["transfer"] = {"drill": nxt, "word": items.DRILLS[nxt]["word"], "sentence": items.DRILLS[nxt]["sentence"]}
        return out
