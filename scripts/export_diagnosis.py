"""把一批录音的机器诊断导出成表格，用来和专家标注逐音比对。

用法（在服务器上）：
  runtime/venv/bin/python scripts/export_diagnosis.py <录音目录> <输出.csv>

录音目录里每段录音配一个同名文本文件：abc.wav（16-bit 单声道 WAV）+ abc.txt（这段录音读的英文句子）。
输出每行是一个音：文件、词、应有的音、机器判定（ok / issue / minor）、听起来像什么、证据强度、类别；
连读另起行（kind=link），记录"辅音 + 元音"的词界有没有连起来。
"""
import csv
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from diagnose import Diagnoser          # noqa: E402
from listener import Listener, read_wav  # noqa: E402

MODELS = Path(os.environ.get("PRON_HOME", str(Path(__file__).resolve().parent.parent / "runtime"))) / "models"


def main(src: str, out: str):
    diag = Diagnoser(Listener(str(MODELS / "wav2vec2-lv-60-espeak-cv-ft")))
    with open(out, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["file", "kind", "status", "word_index", "word", "phone_index", "expected", "machine", "heard", "evidence", "category", "start_sec"])
        for wav in sorted(Path(src).glob("*.wav")):
            txt = wav.with_suffix(".txt")
            if not txt.exists():
                w.writerow([wav.name, "file", "no_text"]); continue
            d = diag.diagnose(read_wav(wav.read_bytes()), txt.read_text(encoding="utf-8").strip())
            if d["status"] != "ok":
                w.writerow([wav.name, "file", d["status"]]); continue
            found = {(i["word_index"], i["expected"]): i for i in d["issues"]}
            for wi, word in enumerate(d["words"]):
                for pi, p in enumerate(word["phones"]):
                    i = found.get((wi, p["p"])) if p["status"] != "ok" else None
                    w.writerow([wav.name, "phone", d["accent"], wi, word["word"], pi, p["p"], p["status"],
                                (i["heard"] or "(deleted)") if i else "", i["evidence"] if i else "", i["category"] if i else "", p["t"]])
            for l in d["links"]:
                w.writerow([wav.name, "link", d["accent"], l["word_index"], f"{l['after']} {l['before']}", "", l["consonant"],
                            "linked" if l["linked"] else "not_linked", "", l["gap"], "linking", ""])
    print("written", out)


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
