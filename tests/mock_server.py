"""本地模拟服务：不加载任何模型，用固定的假结果回应，只用来在电脑上检查界面流程。
用法：python3 tests/mock_server.py [端口]
"""
import json
import sys
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "server"))
import items  # noqa: E402

DB = {"assessment": None, "history": {}, "last": None}
SESS = {}


def diag(sentence, bad):
    words = [{"word": w, "phones": [{"p": c, "status": "ok", "t": 0.1} for c in w.lower() if c.isalpha()]} for w in sentence.split()]
    if bad:
        words[1]["phones"][0]["status"] = "issue"
    return {"status": "ok", "accent": "en-gb", "words": words}


class H(SimpleHTTPRequestHandler):
    def __init__(self, *a, **k):
        super().__init__(*a, directory=str(ROOT / "web"), **k)

    def send(self, obj, code=200):
        body = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(body)))
        self.end_headers(); self.wfile.write(body)

    def handle_api(self, method):
        u = urlparse(self.path); q = {k: v[0] for k, v in parse_qs(u.query).items()}
        n = int(self.headers.get("Content-Length") or 0); body = self.rfile.read(n) if n else b""
        p = u.path[5:]
        if p == "profile" and method == "DELETE":
            DB.update(assessment=None, history={}, last=None); return self.send({"deleted": True})
        if p == "profile":
            return self.send({"assessment": DB["assessment"], "history": DB["history"], "last_practice": DB["last"], "features": items.FEATURES})
        if p == "assess/items":
            return self.send({"items": items.ASSESS, "features": items.FEATURES, "min_ok": items.ASSESS_MIN_OK})
        if p == "assess/item":
            return self.send({"status": "mismatch" if len(body) < 20000 else "ok"})
        if p == "assess/finish":
            r = items.summarise({"n_l": [14, 4], "final_s": [6, 2], "r": [9, 1], "v": [5, 1], "ee_i": [20, 0], "linking": [10, 6]},
                                {"n_l": ["night", "light"], "final_s": ["tasks"], "r": ["road"], "v": ["very"], "linking": ["pick it"]})
            r["accents"] = [{"label": "th 音讀成 f、d 等", "words": ["the"]}]; r["sentences"] = 12
            DB["assessment"] = {"ts": time.time(), **r}
            DB["history"] = {"n_l": [{"day": "2026-12-17", "kind": "assess", "opportunities": 14, "problems": 4}]}
            return self.send(r)
        s = SESS.setdefault(q.get("sid"), {"feature": None, "target": None, "n": 0, "used": []})
        def reply(text, **x):
            return self.send({"kind": "chat", "coach_text": text, "speech_text": text, "target": s["target"], "feature": s["feature"], **x})
        if p == "coach/start":
            s.update(feature=q.get("feature"), target=None, n=0)
            if not s["feature"]:
                return reply("你好！輸入或直接讀一句你想練的英文句子。")
            s["target"] = items.pick(s["feature"], s["used"]).rstrip(".?"); s["used"].append(s["target"])
            return reply("你好！今天練" + items.FEATURES[s["feature"]]["name"] + "。請讀這一句。", demo={"sentence": s["target"]})
        if p == "coach/next":
            s["target"] = items.pick(s["feature"] or "n_l", s["used"]).rstrip(".?"); s["n"] = 0
            return reply("好，換一句。請讀這一句。", demo={"sentence": s["target"]})
        if p == "coach/sentence":
            s["target"] = json.loads(body)["text"]; s["n"] = 0
            return reply("好，請讀這一句。", demo={"sentence": s["target"]})
        if p == "coach/turn":
            if not s["target"]:
                s["target"] = "This is a mock sentence"
            s["n"] += 1; bad = s["n"] == 1; w = s["target"].split()[1]
            DB["last"] = time.time()
            text = f"{w} 的 /n/ 聽起來像 /l/。請再讀一次。" if bad else f"這一句讀了 {s['n']} 次，這次機器沒有聽到明顯問題。說「換一句」。"
            return reply(text, kind="feedback", heard=s["target"], attempt=s["n"], diagnosis=diag(s["target"], bad),
                         focus={"word_index": 1, "word": w} if bad else None, join=None, demo={"word": w, "sentence": s["target"]} if bad else None)
        self.send({"error": "not found"}, 404)

    def do_GET(self):
        return self.handle_api("GET") if self.path.startswith("/api/") else super().do_GET()

    def do_POST(self):
        self.handle_api("POST")

    def do_DELETE(self):
        self.handle_api("DELETE")


if __name__ == "__main__":
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8765
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
