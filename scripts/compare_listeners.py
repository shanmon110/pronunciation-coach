"""用同一批回归录音比较不同的听音模型。判定逻辑（diagnose.py、rules.py）完全相同，只换"耳朵"。

用法：python scripts/compare_listeners.py <wav2vec2|xeus|zipa|powsm> <模型目录> <topk|all> <输出.json>
数据：data/vowels（44 条 ship/sheep、sit/seat，含转写）、data/v2_clips（12 句诊断的正确读法 a*、
      带已知错误的读法 b*、连读与不连读各两条）。全部是合成语音，只能做回归对比。
"""
import os
import difflib, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
import items                                              # noqa: E402
from diagnose import Diagnoser                            # noqa: E402
from listener import read_wav                             # noqa: E402
from listeners_alt import load                            # noqa: E402
from phonemes import split_words                          # noqa: E402

kind, model_dir, cand, out_path = sys.argv[1:5]
DATA = Path(os.environ.get("PRON_HOME", Path(__file__).resolve().parent.parent / "runtime")) / "data"   # 测试录音放在这里
NORMAL_MIN = 6.0
# b 开头的录音里故意读错的词（生成这些录音时设定的）
KNOWN = {"b00": {"night"}, "b01": {"right", "road"}, "b05": {"tasks"}, "b06": {"walked", "watched"}, "b10": None, "b11": None}

diag = Diagnoser(load(kind, model_dir), candidates=cand)


def hints(target, heard):
    tw, hw = split_words(target), split_words(heard or "")
    sm = difflib.SequenceMatcher(None, [w.lower() for w in tw], [w.lower() for w in hw], autojunk=False)
    out = {}
    for op, a1, a2, b1, b2 in sm.get_opcodes():
        if op == "replace" and a2 - a1 == b2 - b1:
            out.update({a1 + k: hw[b1 + k] for k in range(a2 - a1)})
    return out


def focus_of(d):
    iss = d.get("issues", [])
    return next((i for i in iss if i["priority"] == "high"), None) or next((i for i in iss if i["evidence"] >= NORMAL_MIN), None)


res, t0, n = {"model": kind, "candidates": cand, "vowels": {}, "evidence": {}, "assess_ok": {}, "assess_err": {}, "linking": {}}, time.time(), 0
for f in sorted((DATA / "vowels").glob("*.json")):
    voice, target, spoken = f.stem.split("-")
    base = json.loads(f.read_text())
    d = diag.diagnose(read_wav((DATA / "vowels" / f"{voice}-{spoken}.wav").read_bytes()), base["target"], hints(base["target"], base.get("heard")))
    n += 1
    if d["status"] != "ok":
        res["vowels"][f.stem] = "拒判"; res["evidence"][f.stem] = None; continue
    fo, last, wrong = focus_of(d), len(split_words(base["target"])) - 1, target != spoken
    # 不依赖阈值的分值：目标元音位置上，"读成了对立的那个元音"比"读对了"更贴近录音多少
    ev = 0.0
    for t in d["trace"]:
        if t["word_index"] == last and t["expected"] in ("iː", "ɪ", "i"):
            other = {"ɪ"} if t["expected"] in ("iː", "i") else {"iː", "i"}
            ev = max([ev] + [c["gain"] for c in t["candidates"] if c["heard"] in other])
    res["evidence"][f.stem] = ev
    on = bool(fo and fo["word_index"] == last and fo["expected"] in ("iː", "ɪ", "i"))
    res["vowels"][f.stem] = ("命中" if on else "偏題" if fo else "證據不足" if d["unsure"] else "漏判") if wrong else \
                            ("元音誤報" if on else "旁項誤報" if fo else "證據不足" if d["unsure"] else "放行")

clips = DATA / "v2_clips"
for i, sentence in enumerate(items.ASSESS):
    for tag, bucket in (("a", "assess_ok"), ("b", "assess_err")):
        p = clips / f"{tag}{i:02d}.wav"
        if not p.exists():
            continue
        d = diag.diagnose(read_wav(p.read_bytes()), sentence); n += 1
        res[bucket][p.stem] = {"status": d["status"], "per": d.get("phoneme_error_rate"),
                               "high": [(x["word"], x["expected"], x["heard"], x["evidence"]) for x in d.get("issues", []) if x["priority"] == "high"]}
for name, text in [("link", "Pick it up and put it on"), ("nolink", "Pick it up and put it on"), ("turn", "Turn off the light in an hour")]:
    for v in ("Daniel", "Karen"):
        d = diag.diagnose(read_wav((clips / f"{name}_{v}.wav").read_bytes()), text); n += 1
        res["linking"][f"{name}_{v}"] = {"status": d["status"], "unlinked": sum(not l["linked"] for l in d.get("links", [])), "links": len(d.get("links", [])),
                                        "high": [(x["word"], x["expected"], x["heard"], x["evidence"]) for x in d.get("issues", []) if x["priority"] == "high"]}
res["seconds_per_clip"] = round((time.time() - t0) / n, 2)

# ---- 汇总 ----
V = res["vowels"]; main = {k: v for k, v in V.items() if not k.startswith("DanielPad")}
wrong = {k: v for k, v in main.items() if k.split("-")[1] != k.split("-")[2]}
right = {k: v for k, v in main.items() if k not in wrong}
count = lambda d, x: sum(v == x for v in d.values())
ok_fa = sum(len(v["high"]) for v in res["assess_ok"].values())
found, missed, extra = 0, 0, 0
for k, v in res["assess_err"].items():
    words = {w.lower() for w, *_ in v["high"]}
    if KNOWN.get(k) is None:
        continue
    found += len(words & KNOWN[k]); missed += len(KNOWN[k] - words); extra += len(words - KNOWN[k])
pos = [v for k, v in res["evidence"].items() if k in wrong and v is not None]
neg = [v for k, v in res["evidence"].items() if k in right and v is not None]
auc = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg) / max(1, len(pos) * len(neg))
res["summary"] = {
    "元音區分度 AUC（不依賴閾值，1 最好，0.5 等於亂猜）": round(auc, 3),
    "讀錯樣本證據中位數 / 對照樣本證據中位數": f"{sorted(pos)[len(pos) // 2] if pos else None} / {sorted(neg)[len(neg) // 2] if neg else None}",
    "元音讀錯 20 條：命中": count(wrong, "命中"), "證據不足": count(wrong, "證據不足"), "漏判": count(wrong, "漏判"), "偏題": count(wrong, "偏題"), "拒判": count(wrong, "拒判"),
    "元音對照 20 條：放行": count(right, "放行"), "誤報": count(right, "元音誤報") + count(right, "旁項誤報"), "對照拒判或不足": count(right, "拒判") + count(right, "證據不足"),
    "加靜音後結果一致（4 條）": sum(V.get(k) == V.get(k.replace("DanielPad", "Daniel")) for k in V if k.startswith("DanielPad")),
    "12 句正確讀法：高優先級誤報數": ok_fa, "12 句正確讀法：拒判": sum(v["status"] != "ok" for v in res["assess_ok"].values()),
    "已知錯誤 6 個詞：找到": found, "漏掉": missed, "同句其他高優先級提示": extra,
    "連讀：自然讀法誤判斷開": sum(v["unlinked"] for k, v in res["linking"].items() if not k.startswith("nolink")),
    "連讀：故意斷開被發現（共 8 處）": sum(v["unlinked"] for k, v in res["linking"].items() if k.startswith("nolink")),
    "每條用時（秒）": res["seconds_per_clip"],
}
Path(out_path).write_text(json.dumps(res, ensure_ascii=False, indent=2))
print(json.dumps(res["summary"], ensure_ascii=False, indent=1))
