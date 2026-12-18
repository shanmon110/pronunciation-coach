"""对 make_diag_clips.py 生成的录音跑逐音比对，看是否找到预期的问题。
用法：python tests/eval_diagnose.py <录音目录>
"""
import json, os, sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "server"))
from diagnose import Diagnoser  # noqa: E402
from listener import Listener, read_wav  # noqa: E402

PRON_HOME = Path(os.environ.get("PRON_HOME", str(Path(__file__).resolve().parent.parent / "runtime")))
d = Diagnoser(Listener(str(PRON_HOME / "models" / "wav2vec2-lv-60-espeak-cv-ft")))
clip_dir = Path(sys.argv[1]); tally = Counter()
for m in json.loads((clip_dir / "manifest.json").read_text()):
    r = d.diagnose(read_wav((clip_dir / m["file"]).read_bytes()), m["target"])
    high = [i for i in r.get("issues", []) if i["priority"] == "high"]
    cats = [i["category"] for i in high]
    if r["status"] != "ok":
        outcome = r["status"]
    elif m["expect"] is None:
        outcome = "clean-ok" if not high else "FALSE-ALARM"
    else:
        outcome = "found" if cats[:1] == [m["expect"]] else ("found-not-top" if m["expect"] in cats else "MISSED")
    tally[outcome] += 1
    desc = "; ".join(f"{i['word']}:{i['expected']}→{i['heard'] or '∅'}[{i['category']} {i['evidence']}{'' if i['priority']=='high' else ' minor'}]" for i in r.get("issues", []))
    print(f"{outcome:13s} {m['voice']:9s} said「{m['spoken']}」 target「{m['target']}」 {r.get('accent','')} | {desc} | ignored={r.get('accent_differences_ignored')} pauses={r.get('pauses')}")
print("\n合计:", dict(tally))
