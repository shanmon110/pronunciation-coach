"""不需要模型的逻辑测试：教练的对话分支、题库汇总、档案存储。用替身代替听音、识别和文字模型。
用法：python3 tests/test_logic.py
"""
import os, re, sys, tempfile, types
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))


def ed(a, b):
    d = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        p, d[0] = d[0], i
        for j, y in enumerate(b, 1):
            p, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, p + (x != y))
    return d[-1]


for name, attrs in {"listener": {"_edit_distance": ed}, "models": {"has_cjk": lambda t: bool(re.search(r"[㐀-鿿]", t))},
                    "phonemes": {"split_words": lambda t: re.findall(r"[A-Za-z]+(?:'[A-Za-z]+)?", t)}}.items():
    m = types.ModuleType(name); m.__dict__.update(attrs); sys.modules[name] = m
import coach, items, rules, store  # noqa: E402


class Queue:
    def __init__(self): self.q = []
    def diagnose(self, wav, text, heard_words=None): self.hints = heard_words; return self.q.pop(0)
    def transcribe(self, wav): return self.q.pop(0)


class Chat:
    mode = "echo"
    def generate(self, system, user, **k):
        return "你讀得很好！繼續努力。" if self.mode == "bad" else user.replace("準備好後再錄一次", "麻煩你準備好後再錄一次")


def D(issue=False, unlinked=False, pause=False):
    words = [{"word": w, "phones": [{"p": p, "status": "ok", "t": 0, "e": 0} for p in ps]}
             for w, ps in [("pick", ["p", "ɪ", "k"]), ("it", ["ɪ", "t"]), ("now", ["n", "aʊ"])]]
    iss = [{"category": "n_l", "priority": "high", "word": "now", "word_index": 2, "expected": "n", "heard": "l",
            "evidence": 5.0, "score": 10, "tip": "舌尖頂住上齒齦。"}] if issue else []
    return {"status": "ok", "words": words, "issues": iss, "accents": [],
            "pauses": [{"after": "it", "before": "now", "seconds": .3}] if pause else [],
            "links": [{"after": "pick", "before": "it", "word_index": 0, "consonant": "k", "linked": not unlinked, "gap": .2 if unlinked else 0}]}


opp = rules.opportunities([("Please", ["p", "l", "iː", "z"]), ("tasks", ["t", "æ", "s", "k", "s"]), ("walked", ["w", "ɔː", "k", "t"]),
                           ("zoo", ["z", "uː"]), ("night", ["n", "aɪ", "t"]), ("very", ["v", "ɛ", "ɹ", "i"])])
assert opp == {"cluster": 1, "n_l": 2, "ee_i": 2, "e_ae": 2, "final_s": 1, "final_ed": 1, "z_s": 1, "diphthong": 1, "v": 1, "r": 1}, opp
assert rules.accent_label("θ", "f", index=0, phones=["θ", "ɪ"]) and rules.accent_label("t", None, index=2, phones=["n", "aɪ", "t"])
assert rules.accent_label("n", "l", index=0, phones=["n", "oʊ"]) is None

db = store.Store(os.path.join(tempfile.mkdtemp(), "t.db"))
diag, asr, chat = Queue(), Queue(), Chat()
c = coach.Coach(diag, asr, chat, db)
r = c.start("s1", "u1", "n_l")
assert r["target"] and r["feature"] == "n_l" and r["demo"]
c.sessions["s1"].target = "pick it now"


def turn(d, heard="pick it now"):
    if d: diag.q.append(d)
    asr.q.append(heard)
    return c.turn("s1", b"")


r = turn(D(issue=True)); assert "now" in r["coach_text"] and "/n/" in r["coach_text"] and "麻煩" in r["coach_text"] and not r["stuck"], r
r = turn(D(issue=True)); assert not r["stuck"]
r = turn(D(issue=True)); assert r["stuck"] and "換一句" in r["coach_text"], r
r = turn(D(unlinked=True)); assert r["improved"] and r["join"]["link"] and "pick" in r["coach_text"] and "沒有再出現" in r["coach_text"], r
r = turn(D(unlinked=True)); assert r["join"] and r["improved"] is False
r = turn(D(unlinked=True)); assert r["clean"] and r["join"] is None, r            # 连读建议最多提两次
chat.mode = "bad"
r = turn(D(issue=True)); assert r["coach_text"].startswith("now 的 /n/ 聽起來像 /l/"), r   # 大模型乱改写 → 用回固定句式
r = turn(None, "好，換一句。"); assert r["target"] != "pick it now" and r["demo"], r
r = turn(None, "這個怎麼用"); assert r["kind"] == "chat" and "換一句" in r["coach_text"], r
r = turn(None, "Something completely different today"); assert r["kind"] == "unclear", r
h = db.profile("u1")["history"]
assert h["n_l"][0]["opportunities"] == 7 and h["n_l"][0]["problems"] == 4 and h["linking"][0]["problems"] == 3, h

s = items.summarise({"n_l": [14, 4], "final_s": [6, 2], "linking": [10, 6], "ee_i": [9, 0]}, {"n_l": ["night"]})
assert [e["feature"] for e in s["priorities"]] == ["n_l", "final_s"] and [e["feature"] for e in s["later"]] == ["linking"]
s = items.summarise({"n_l": [14, 1], "linking": [10, 6]}, {})
assert [e["feature"] for e in s["priorities"]] == ["n_l", "linking"]
db.save_assessment("u1", s); assert db.profile("u1")["assessment"]["priorities"][0]["feature"] == "n_l"
db.delete("u1"); assert db.profile("u1") == {"assessment": None, "history": {}, "last_practice": None}
assert set(items.BANK) == set(items.FEATURES) and all(s in sum(items.BANK.values(), []) for s in items.ASSESS)
print("all logic tests passed")

# ---- 语音识别听成另一个词：旁证、证据不足、成对示范 ----
assert coach.word_hints("I saw a sheep", "I saw a ship.") == {3: "ship"}
assert coach.word_hints("Please say sit", "Please say sit") == {} and coach.word_hints("I saw a sheep", "I saw sheep") == {}
c2 = coach.Coach(diag, asr, chat, None)
c2.start("f", None, None); c2.sessions["f"].target = "I saw a sheep"
def turn2(d, heard):
    diag.q.append(d); asr.q.append(heard); return c2.turn("f", b"")
U = {**D(), "unsure": [{"word": "sheep", "word_index": 3, "heard_word": "ship", "expected": "iː", "heard": "ɪ", "evidence": 0.2}]}
r = turn2(U, "I saw a ship"); assert diag.hints == {3: "ship"}
assert r["verdict"] == "unsure" and not r["clean"] and "不太確定" in r["coach_text"] and r["demo"]["contrast"] == "ship", r
r = turn2(U, "I saw a ship"); r = turn2(U, "I saw a ship"); assert "不能確定是讀錯" in r["coach_text"] and not r["clean"], r
I = {**D(), "issues": [{"category": "ee_i", "priority": "high", "word": "sheep", "word_index": 3, "expected": "iː", "heard": "ɪ",
                        "evidence": 1.4, "score": 2.8, "tip": rules.tip_for("ee_i", "iː"), "transcript_word": "ship"}]}
r = turn2(I, "I saw a ship"); assert r["verdict"] == "issue" and r["coach_text"].startswith("你讀的 sheep 聽起來像 ship") and "舌頭" in r["coach_text"], r
r = turn2(U, "I saw a ship"); assert r["improved"] is False, r                     # 证据不足不算改好
r = turn2(D(), "I saw a sheep"); assert r["clean"] and r["verdict"] == "clean", r
print("contrast tests passed")

# ---- 措辞模型能听录音时：证据不足的情况由它做二选一复核 ----
class Ears(Chat):
    def __init__(self, answers): self.answers, self.asked = list(answers), []
    def listen(self, wav, question, max_new_tokens=12):
        self.asked.append(question); return self.answers.pop(0)
def turn3(answers, d=None):
    ears = Ears(answers); c3 = coach.Coach(diag, asr, ears, None)
    c3.start("g", None, None); c3.sessions["g"].target = "I saw a sheep"
    diag.q.append(d or {**U, "unsure": [{**U["unsure"][0], "category": "ee_i"}]}); asr.q.append("I saw a ship")
    return c3.turn("g", b""), ears
r, e = turn3(["ship", "Ship."])
assert r["verdict"] == "issue" and r["focus"]["source"] == "second_listen" and r["coach_text"].startswith("你讀的 sheep 聽起來像 ship"), r
assert "舌頭" in r["coach_text"] and r["demo"]["contrast"] == "ship" and r["second_listen"]["result"] == "confirmed", r
assert '"I saw a ___"' in e.asked[0] and e.asked[0].index('"sheep"') < e.asked[0].index('"ship"') < e.asked[1].index('"sheep"') + 999
assert e.asked[1].index('"ship"') < e.asked[1].index('"sheep"'), e.asked                    # 两次选项顺序相反
r, e = turn3(["sheep", "sheep"]); assert r["verdict"] == "clean" and r["second_listen"]["result"] == "cleared", r
r, e = turn3(["sheep", "ship"]); assert r["verdict"] == "unsure" and r["second_listen"]["result"] == "undecided", r   # 受选项顺序影响 → 不算数
r, e = turn3([]); assert r["verdict"] == "unsure" and r["second_listen"]["result"] == "failed", r                     # 模型出错 → 维持不确定
r = turn2(U, "I saw a ship"); assert r["verdict"] == "unsure" and r["second_listen"] is None, r                       # 措辞模型不会听 → 不复核
print("second-listen tests passed")

# ---- 第二版：短练习、同一段录音重试、两种计数、证据不足不入档、档案新字段 ----
assert items.contrast_for(["Please", "say", "sit"]) == {"word": "sit", "word_index": 2, "partner": "seat", "sound": "ɪ", "partner_sound": "iː", "feature": "ee_i"}
assert items.contrast_for(["Sit", "on", "this", "seat"]) is None and items.contrast_for(["Good", "morning"]) is None   # 两个词都在句子里 / 没有对立词
assert items.contrast_for(["Turn", "right"])["partner"] == "light" and items.contrast_for(["the", "lead"], "r")["partner"] == "read"
assert all(d["next"] in items.DRILLS and d["word"].lower() in d["sentence"].lower() for d in items.DRILLS.values())

db2 = store.Store(os.path.join(tempfile.mkdtemp(), "t2.db"))
c4 = coach.Coach(diag, asr, Chat(), db2)
r = c4.set_sentence("h", "Please say sit")
assert "請讀" not in r["coach_text"] and r["contrast"]["partner"] == "seat" and r["recording_no"] == 0, r    # 选句只确定目标，不说"请读"
assert c4.set_drill("h", "u9", "nope") is None
r = c4.set_drill("h", "u9", "ship")
assert r["target"] == "I saw a ship" and r["drill"] == "ship" and r["contrast"]["partner"] == "sheep" and r["transfer"]["drill"] == "sit" and "請讀" not in r["coach_text"], r
def turn4(d, heard, **k):
    diag.q.append(d); asr.q.append(heard); return c4.turn("h", b"", **k)
SHIP = lambda **k: {**D(), "words": [{"word": w, "phones": [{"p": p, "status": "ok", "t": 0, "e": 0} for p in ps]} for w, ps in
                                     [("I", ["aɪ"]), ("saw", ["s", "ɔː"]), ("a", ["ə"]), ("ship", ["ʃ", "ɪ", "p"])]], **k}
# 听不清：算一段录音，不算有效分析，不入档
r = turn4({"status": "mismatch"}, "I saw a ship", rid="r0000001", fixed=True)
assert r["verdict"] == "rejected" and r["reason"] == "mismatch" and (r["recording_no"], r["valid_no"]) == (1, 0) and "暫時無法判斷" in r["coach_text"], r
assert db2.profile("u9")["history"] == {}
# 对着目标句录音：识别不出文字、或识别出的是另一句话，都不做声学分析（噪音可能被硬对上目标句），算录音、不算有效
asr.q.append(""); r = c4.turn("h", b"", rid="r000000a", fixed=True)
assert r["verdict"] == "rejected" and r["reason"] == "no_speech" and (r["recording_no"], r["valid_no"]) == (2, 0), r
asr.q.append("something else entirely"); r = c4.turn("h", b"", rid="r000000b", fixed=True)
assert r["verdict"] == "rejected" and r["reason"] == "mismatch" and (r["recording_no"], r["valid_no"]) == (3, 0) and c4.session("h").target == "I saw a ship", r
assert db2.profile("u9")["history"] == {}
c4.set_drill("h", "u9", "ship"); asr.q.append(""); c4.turn("h", b"", rid="r0000001", fixed=True)     # 重新开始这一题，录音数回到 1
# 识别成只差一个词的句子（ship 听成 sheep）：照常做声学分析
r = turn4(SHIP(), "I saw a sheep", rid="r0000002", fixed=True)
assert r["verdict"] == "clean" and (r["recording_no"], r["valid_no"]) == (2, 1) and "試試新詞" in r["coach_text"], r
# 同一段录音重试：原样返回，不再调用模型（队列是空的），不重复计数、不重复入档
r2 = c4.turn("h", b"", rid="r0000002", fixed=True)
assert r2["replayed"] and (r2["recording_no"], r2["valid_no"]) == (2, 1) and r2["coach_text"] == r["coach_text"]
h = db2.profile("u9")["history"]["ee_i"]
assert len(h) == 1 and h[0]["recordings"] == 1 and h[0]["opportunities"] == 1 and h[0]["sources"] == ["ship"] and h[0]["kind"] == "practice", h
# 证据不足：算一段录音，不算有效分析，不入档，也不说改善
UN = SHIP(unsure=[{"word": "ship", "word_index": 3, "heard_word": "sheep", "expected": "ɪ", "heard": "iː", "evidence": 0.2, "category": "ee_i"}])
r = turn4(UN, "I saw a sheep", rid="r0000003", fixed=True)
assert r["verdict"] == "unsure" and (r["recording_no"], r["valid_no"]) == (3, 1) and not r["improved"], r
assert db2.profile("u9")["history"]["ee_i"][0]["recordings"] == 1
# 试试新词：新的一题从零开始，记作迁移，来源词分开
r = c4.set_drill("h", "u9", "sit", transfer=True)
assert r["target"] == "Please sit here" and (r["recording_no"], r["valid_no"]) == (0, 0) and r["contrast"]["word"] == "sit", r
SIT = {**D(), "words": [{"word": w, "phones": [{"p": p, "status": "ok", "t": 0, "e": 0} for p in ps]} for w, ps in
                        [("Please", ["p", "l", "iː", "z"]), ("sit", ["s", "ɪ", "t"]), ("here", ["h", "ɪə"])]]}
r = turn4(SIT, "Please sit here", rid="r0000004", fixed=True); assert (r["recording_no"], r["valid_no"]) == (1, 1) and not r.get("improved"), r
p9 = db2.profile("u9")
kinds = {(h["kind"], tuple(h["sources"])) for h in p9["history"]["ee_i"]}
assert kinds == {("practice", ("ship",)), ("transfer", ("sit",))} and p9["last"]["source"] == "sit" and p9["last"]["kind"] == "transfer", p9
# 旧数据库（没有新字段）：能打开，旧记录的录音数是"没有记录"
import sqlite3
old = os.path.join(tempfile.mkdtemp(), "old.db"); con = sqlite3.connect(old)
con.execute("CREATE TABLE attempts (uid TEXT, ts REAL, kind TEXT, feature TEXT, opp INTEGER, err INTEGER)")
con.execute("CREATE TABLE assessments (uid TEXT, ts REAL, result TEXT)")
con.execute("INSERT INTO attempts VALUES ('old1', 1797000000, 'practice', 'ee_i', 2, 0)"); con.commit(); con.close()
db3 = store.Store(old); h = db3.profile("old1")["history"]["ee_i"][0]
assert h["recordings"] is None and h["opportunities"] == 2 and h["sources"] == [], h
db3.record("old1", "practice", {"ee_i": [1, 0]}, recs=1); db3.record_lesson("old1", "listen", "n_l", 8, 4)
p3 = db3.profile("old1"); assert p3["lessons"][0] == {"day": p3["lessons"][0]["day"], "kind": "listen", "pairs": "n_l", "total": 8, "correct": 4}
db3.delete("old1"); assert db3.profile("old1") == {"assessment": None, "history": {}, "last_practice": None}
print("round-2 tests passed")

# 换句之后才送到的旧录音：不分析（队列是空的，一分析就会报错）、不计数
r = c4.set_drill("h", "u9", "ship"); old_tid = r["tid"]
r = c4.set_drill("h", "u9", "seat"); assert r["tid"] != old_tid
r = c4.turn("h", b"", rid="r0000009", fixed=True, tid=old_tid)
assert r["kind"] == "stale" and c4.session("h").recordings == 0, r
print("stale-recording test passed")

# 语音识别第一次什么都没给：裁掉首尾静音后再识别；仍然为空才当作没有说话
import numpy as np
tone = np.concatenate([np.zeros(8000, np.float32), (np.sin(np.arange(16000) / 8) * 0.3).astype(np.float32), np.zeros(16000, np.float32)])
vs = list(coach._trim_variants(tone))
assert len(vs) == 2 and 16000 <= len(vs[0]) <= 16000 + 2 * 1920 + 640 and len(vs[1]) == len(vs[0]) + 2 * 4800, [len(v) for v in vs]
assert list(coach._trim_variants(np.zeros(16000, np.float32))) == [] and list(coach._trim_variants(b"")) == []
c4.set_drill("h", "u9", "ship")
asr.q += ["", "I saw a ship"]; diag.q.append(SHIP()); r = c4.turn("h", tone, rid="r00000aa", fixed=True)
assert r["verdict"] == "clean" and r["heard"] == "I saw a ship" and not asr.q, r
asr.q += ["", "", ""]; r = c4.turn("h", tone, rid="r00000ab", fixed=True)
assert r["reason"] == "no_speech" and not asr.q, r
print("retry-recognition tests passed")
