"""检查 Qwen3-Omni 直接听录音时，能不能分清只差一个音的两个词（二选一），以及它自己转写的结果。
用法：python scripts/omni_eval.py <输出.json>   （需要 scripts/run_omni.sh 已在运行）
"""
import os
import json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
from listener import read_wav                              # noqa: E402
from models import OmniChat                                # noqa: E402

DATA = Path(os.environ.get("PRON_HOME", Path(__file__).resolve().parent.parent / "runtime")) / "data"   # 测试录音放在这里
omni = OmniChat()
PAIR = {"ship": "sheep", "sheep": "ship", "sit": "seat", "seat": "sit"}
CARRIER = {"ship": "I saw a ___", "sheep": "I saw a ___", "sit": "Please say ___", "seat": "Please say ___"}


def choice(wav, carrier, a, b):
    ans = omni.listen(wav, f'The speaker reads the sentence "{carrier}". Which word do they say in place of the blank: "{a}" or "{b}"? '
                           f"Listen to the vowel carefully. Answer with only that one word.").strip().strip('".。').lower()
    return ans


rows, t0, n = [], time.time(), 0
clips = [(p.stem, p, p.stem.split("-")[1]) for p in sorted((DATA / "vowels").glob("*.wav")) if not p.stem.startswith("DanielPad")]
for name, path, word in clips:
    wav = read_wav(path.read_bytes())
    other = PAIR[word]
    a1 = choice(wav, CARRIER[word], word, other)           # 正确答案放在前面
    a2 = choice(wav, CARRIER[word], other, word)           # 正确答案放在后面
    tr = omni.listen(wav, "Transcribe exactly what the speaker says in English. Output only the sentence.", 24)
    n += 3
    rows.append({"clip": name, "truth": word, "choice_truth_first": a1, "choice_truth_last": a2, "transcript": tr})
    print(name, word, "|", a1, "|", a2, "|", tr, flush=True)
both = sum(r["choice_truth_first"] == r["truth"] and r["choice_truth_last"] == r["truth"] for r in rows)
res = {
    "clips": len(rows),
    "二选一：正确答案在前时答对": sum(r["choice_truth_first"] == r["truth"] for r in rows),
    "二选一：正确答案在后时答对": sum(r["choice_truth_last"] == r["truth"] for r in rows),
    "两种顺序都答对": both,
    "两种顺序答案不一致（受选项顺序影响）": sum(r["choice_truth_first"] != r["choice_truth_last"] for r in rows),
    "自己转写时末词正确": sum(r["transcript"].strip().strip(".").lower().endswith(r["truth"]) for r in rows),
    "每次调用用时（秒）": round((time.time() - t0) / n, 2),
    "rows": rows,
}
Path(sys.argv[1]).write_text(json.dumps(res, ensure_ascii=False, indent=2))
print(json.dumps({k: v for k, v in res.items() if k != "rows"}, ensure_ascii=False, indent=1))
