"""元音对立回归测试（直接上传 WAV 这条路径）。

把 data/vowels 里的合成录音（ship / sheep / sit / seat，5 把声音）逐条当作两种目标句来读：
读的词和目标词相同 → 应该"没有明显问题"；不同 → 应该指出目标词的元音。
40 条成对样本和 4 条加了静音的样本分开统计。全部是合成语音，结果不能外推到真人或香港口音。

用法：python scripts/regression_vowels.py [录音目录] [输出 JSON]      （服务要先在本机 6006 端口运行）
"""
import glob, io, json, os, sys, time, urllib.request, wave

BASE = os.environ.get("PRON_URL", "http://127.0.0.1:6006/")
SRC = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.environ.get("PRON_HOME", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runtime")), "data", "vowels")
OUT = sys.argv[2] if len(sys.argv) > 2 else None
SENT = {"ship": "I saw a ship", "sheep": "I saw a sheep", "sit": "Please say sit", "seat": "Please say seat"}
PARTNER = {"ship": "sheep", "sheep": "ship", "sit": "seat", "seat": "sit"}
WATCH = ["Moira-sit-seat", "Rishi-ship-ship", "Daniel-sheep-ship", "Samantha-seat-sit", "Karen-ship-sheep"]   # 命名：声音-目标词-实际读的词（与 data/vowels 里的 JSON 同名）


def call(path, data=b"", ctype="audio/wav"):
    r = urllib.request.Request(BASE + path, data=data, method="POST", headers={"Content-Type": ctype})
    return json.load(urllib.request.urlopen(r, timeout=180))


rows, n = [], 0
for f in sorted(glob.glob(os.path.join(SRC, "*.wav"))):
    voice, said = os.path.basename(f)[:-4].split("-")
    audio = open(f, "rb").read()
    for target in (said, PARTNER[said]):
        sid = "%024x" % (0xbeef00000000 + n); n += 1
        call("api/coach/sentence?sid=" + sid, json.dumps({"text": SENT[target]}).encode(), "application/json")
        t0 = time.time()
        r = call("api/coach/turn?sid=%s&fixed=1" % sid, audio)
        f_ = r.get("focus") or {}
        flagged = r.get("verdict") in ("issue", "target_issue", "side_issue") and f_.get("word", "").lower() == target
        expect_issue = said != target
        rows.append({"case": "%s-%s-%s" % (voice, target, said), "padded": voice.endswith("Pad"), "expect": "issue" if expect_issue else "clean",
                     "verdict": r.get("verdict"), "reason": r.get("reason"), "heard": r.get("heard"), "focus": f_ and "%s %s>%s" % (f_.get("word"), f_.get("expected"), f_.get("heard")),
                     "second_listen": (r.get("second_listen") or {}).get("result"), "ok": flagged if expect_issue else r.get("verdict") == "clean",
                     "seconds": round(time.time() - t0, 2)})

for name, sel in (("40 条成对样本", [r for r in rows if not r["padded"]]), ("4 条加静音样本", [r for r in rows if r["padded"]])):
    wrong, right = [r for r in sel if r["expect"] == "issue"], [r for r in sel if r["expect"] == "clean"]
    print("%s：读错的 %d/%d 被指出；读对的 %d/%d 判为没有明显问题；平均 %.2f 秒" % (
        name, sum(r["ok"] for r in wrong), len(wrong), sum(r["ok"] for r in right), len(right), sum(r["seconds"] for r in sel) / max(len(sel), 1)))
print("不符合预期的：", [(r["case"], r["verdict"], r["reason"], r["heard"]) for r in rows if not r["ok"]] or "无")
print("重点观察：")
for r in rows:
    if r["case"] in WATCH:
        print("  %-20s 预期 %-5s 实际 %-12s 听到 %r %s" % (r["case"], r["expect"], r["verdict"], r["heard"], "✓" if r["ok"] else "✗"))
if OUT:
    json.dump(rows, open(OUT, "w"), ensure_ascii=False, indent=1)
