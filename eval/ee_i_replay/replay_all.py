"""用同一批 WAV 和全新会话，走完整接口复跑，结果另存。"""
import json, secrets, sys
from pathlib import Path
from urllib.request import Request, urlopen
D, OUT, BASE = Path(sys.argv[1]), Path(sys.argv[2]), "http://127.0.0.1:6006"
OUT.mkdir(parents=True, exist_ok=True)
def post(sid, endpoint, payload=b"", ctype="application/json", query=""):
    with urlopen(Request(f"{BASE}/api/coach/{endpoint}?sid={sid}{query}", data=payload, headers={"Content-Type": ctype}), timeout=120) as r:
        return json.load(r)
for f in sorted(D.glob("*.json")):
    voice, target, spoken = f.stem.split("-")
    sid = secrets.token_hex(12)
    post(sid, "start", query="&uid=" + secrets.token_hex(16))
    post(sid, "sentence", json.dumps({"text": json.loads(f.read_text())["target"]}).encode())
    r = post(sid, "turn", (D / f"{voice}-{spoken}.wav").read_bytes(), "audio/wav")
    (OUT / f.name).write_text(json.dumps(r, ensure_ascii=False, indent=2))
    print(f.stem, r.get("verdict"), r.get("heard"), "|", r["coach_text"])
