"""发音练习服务：提供网页、语音教练接口，以及旧版一课的机器盲听接口。

录音只在内存中处理，用完即丢弃，不写入磁盘。
"""
import asyncio
import os
import sys
import re
import time
from collections import deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import items
from coach import Coach, feature_counts
from diagnose import Diagnoser
from lessons import PAIRS
from listener import AudioError, Listener, UNCERTAIN_MARGIN, read_wav
from models import Chat, OmniChat, TemplateChat, Transcriber
from store import Store

ROOT = Path(__file__).resolve().parent.parent
PRON_HOME = Path(os.environ.get("PRON_HOME", str(ROOT / "runtime")))      # 环境、模型、数据库所在目录（scripts/setup.sh 准备）
MODELS = PRON_HOME / "models"
MAX_BODY = 1_000_000  # 12 秒 16 kHz 16-bit 单声道约 384 KB
# 服务对公网开放且没有登录，这里给全站设一个总上限，防止被人刷满 GPU
MAX_REQUESTS_PER_MINUTE = int(os.environ.get("PRON_MAX_REQUESTS_PER_MINUTE", "120"))
SID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")

state = {}
recent = deque()


def _ear(fallback):
    """朗读诊断用的听音模型：默认 espnet/powsm_ctc（CC BY 4.0）；载入失败或 PRON_LISTENER=wav2vec2 时用 wav2vec2。"""
    if os.environ.get("PRON_LISTENER", "powsm") == "powsm":
        try:
            # espnet 和它的小依赖装在单独的目录里，排在搜索路径最后，不影响已有的包
            # 没有和当前 PyTorch 配套的 torchaudio 时，用 third_party 里的占位模块让 espnet 能 import（排在最后，装了真的就用真的）
            for d in (PRON_HOME / "powsm_pkgs", PRON_HOME / "eval_pkgs", PRON_HOME / "xeus_pkgs", ROOT / "third_party" / "torchaudio_stub"):
                if d.is_dir() and str(d) not in sys.path:
                    sys.path.append(str(d))
            from listeners_alt import PowsmListener
            d = MODELS / "powsm_ctc"
            if not d.is_dir():
                d = PRON_HOME / "models_eval" / "powsm_ctc"          # 旧版安装的位置
            ear = PowsmListener(str(d), fallback.device)
            print("诊断听音模型：POWSM-CTC", flush=True)
            return ear
        except Exception as e:
            print(f"POWSM-CTC 不可用（{e!r}），改用 wav2vec2", flush=True)
    return fallback


def _chat(device):
    """措辞模型，按顺序尝试：本机 llama-server 里的 Qwen3-Omni（能听录音）→ Qwen3.5-9B（只看文字，装了才用）→ 不用大模型。
    不用大模型时，教练说的话全部是固定句式，发音判断不受影响，只是少了"证据不足时再听一次"的复核。
    PRON_CHAT=qwen35 跳过 Omni；PRON_CHAT=none 不用大模型。"""
    mode = os.environ.get("PRON_CHAT", "omni")
    if mode == "omni":
        try:
            chat = OmniChat(os.environ.get("OMNI_URL", "http://127.0.0.1:8081"))
            print("措辞模型：Qwen3-Omni", flush=True)
            return chat
        except Exception as e:
            print(f"Qwen3-Omni 不可用（{e!r}）", flush=True)
    if mode != "none" and (MODELS / "Qwen3.5-9B").is_dir():
        print("措辞模型：Qwen3.5-9B", flush=True)
        return Chat(str(MODELS / "Qwen3.5-9B"), device)
    print("措辞模型：无（使用固定句式）", flush=True)
    return TemplateChat()


@asynccontextmanager
async def lifespan(app):
    listener = Listener(str(MODELS / "wav2vec2-lv-60-espeak-cv-ft"))   # 听辨课的二选一判断仍用它
    state["listener"] = listener
    state["diag"] = Diagnoser(_ear(listener))
    state["store"] = Store(str(PRON_HOME / "data" / "profiles.db"))
    state["assess"] = {}                           # 匿名编号 → 进行中的起步诊断（只在内存里）
    state["coach"] = Coach(
        state["diag"],
        Transcriber(str(MODELS / "MOSS-Transcribe-Diarize"), listener.device),
        _chat(listener.device),
        state["store"],
    )
    state["lock"] = asyncio.Lock()
    yield


app = FastAPI(lifespan=lifespan)


def _throttle():
    now = time.monotonic()
    while recent and now - recent[0] > 60:
        recent.popleft()
    if len(recent) >= MAX_REQUESTS_PER_MINUTE:
        raise HTTPException(429, "请求太多，请稍后再试")
    recent.append(now)


async def _wav(request: Request):
    declared = request.headers.get("content-length")
    if declared and declared.isdigit() and int(declared) > MAX_BODY:
        raise HTTPException(413, "录音太大")
    body = await request.body()
    if len(body) > MAX_BODY:
        raise HTTPException(413, "录音太大")
    try:
        return read_wav(body)
    except AudioError as e:
        raise HTTPException(400, str(e))


async def _run(fn, *args):
    async with state["lock"]:                      # GPU 上一次只处理一个请求
        return await asyncio.to_thread(fn, *args)


def _sid(sid: str) -> str:
    if not SID_RE.match(sid):
        raise HTTPException(400, "无效的会话编号")
    return sid


@app.get("/api/health")
def health():
    L = state["listener"]
    return {
        "ok": True, "device": L.device, "coach": True,
        "models": {"listening": getattr(state["diag"].L, "model_name", L.model_name), "lesson_listening": L.model_name, "recognition": "MOSS-Transcribe-Diarize", "wording": getattr(state["coach"].chat, "model_name", None)},
        "pairs": {pid: list(p.keys()) for pid, p in PAIRS.items()},
        "uncertain_margin": UNCERTAIN_MARGIN, "validated_on_hk_accent": False,
    }


# ---------- 语音教练 ----------
@app.post("/api/coach/start")
async def coach_start(sid: str, uid: str | None = None, feature: str | None = None):
    return await _run(state["coach"].start, _sid(sid), uid and _sid(uid), feature)


@app.post("/api/coach/drill")
async def coach_drill(sid: str, id: str, uid: str | None = None, transfer: int = 0):
    """短练习：选定一题预设的词和例句。只确定目标，不涉及录音。"""
    out = state["coach"].set_drill(_sid(sid), uid and _sid(uid), id, bool(transfer))
    if out is None:
        raise HTTPException(404, "没有这一题")
    return out


@app.post("/api/coach/next")
async def coach_next(sid: str):
    return state["coach"].next(_sid(sid))


@app.post("/api/coach/turn")
async def coach_turn(request: Request, sid: str, rid: str | None = None, fixed: int = 0, tid: str | None = None):
    """请求体是 16-bit PCM WAV：用户刚说完的一段话。
    rid 是浏览器给这段录音起的编号：同一段录音重试时带同一个编号，服务器只算一次。
    fixed=1 表示用户是对着画面上的句子主动录音的。"""
    _throttle()
    wav = await _wav(request)
    t0 = time.monotonic()
    out = await _run(state["coach"].turn, _sid(sid), wav, rid and _sid(rid), bool(fixed), tid and _sid(tid))
    # 只返回与录音长短有关的数字，方便比较"直接上传"和"浏览器自动断句"两条路径；不记日志
    return {**out, "server_seconds": round(time.monotonic() - t0, 2), "audio_seconds": round(len(wav) / 16000, 2),
            "audio_quiet_ratio": round(float((abs(wav) < 0.01).mean()), 2) if len(wav) else None}


class SentenceBody(BaseModel):
    text: str


@app.post("/api/coach/sentence")
async def coach_sentence(body: SentenceBody, sid: str):
    return state["coach"].set_sentence(_sid(sid), body.text[:300])


# ---------- 起步诊断 ----------
@app.get("/api/assess/items")
def assess_items():
    return {"items": items.ASSESS, "features": items.FEATURES, "min_ok": items.ASSESS_MIN_OK}


@app.post("/api/assess/item")
async def assess_item(request: Request, uid: str, i: int):
    """读完一句就分析一句，但不把结果告诉用户；全部读完再一起给出。"""
    _throttle()
    if not 0 <= i < len(items.ASSESS):
        raise HTTPException(400, "没有这一句")
    wav = await _wav(request)
    d = await _run(state["diag"].diagnose, wav, items.ASSESS[i])
    if d["status"] == "ok":
        _assess_gc()
        a = state["assess"].setdefault(_sid(uid), {"t": time.time(), "done": {}})
        a["t"] = time.time()
        a["done"][i] = d
    return {"status": d["status"], "done": sorted(_assess_done(uid))}


ASSESS_KEEP_SECONDS = 2 * 3600      # 读到一半离开：这段时间内回来可以接着读（只在内存里，服务重启后失效）


def _assess_gc():
    now = time.time()
    for k in [k for k, a in state["assess"].items() if now - a["t"] > ASSESS_KEEP_SECONDS]:
        del state["assess"][k]
    if len(state["assess"]) > 500:
        state["assess"].clear()


def _assess_done(uid: str) -> dict:
    _assess_gc()
    return state["assess"].get(uid, {}).get("done", {})


@app.get("/api/assess/progress")
def assess_progress(uid: str):
    """已经成功分析的句子序号，用来接着读。"""
    return {"done": sorted(_assess_done(_sid(uid))), "total": len(items.ASSESS), "min_ok": items.ASSESS_MIN_OK,
            "keep_minutes": ASSESS_KEEP_SECONDS // 60}


@app.delete("/api/assess/progress")
def assess_restart(uid: str):
    state["assess"].pop(_sid(uid), None)
    return {"done": []}


@app.post("/api/assess/finish")
async def assess_finish(uid: str):
    done = _assess_done(_sid(uid))
    if len(done) < items.ASSESS_MIN_OK:
        raise HTTPException(400, "完成的句子不够")
    counts, words, accents, recs = {}, {}, {}, {}
    for d in done.values():
        c, w = feature_counts(d)
        for k, (o, e) in c.items():
            t = counts.setdefault(k, [0, 0]); t[0] += o; t[1] += e
            recs[k] = recs.get(k, 0) + (1 if o > 0 else 0)
        for k, ws in w.items():
            words.setdefault(k, []).extend(ws)
        for a in d["accents"]:
            accents.setdefault(a["label"], set()).add(a["word"])
    result = items.summarise(counts, words)
    result["accents"] = [{"label": k, "words": sorted(v)[:4]} for k, v in accents.items()]
    result["sentences"] = len(done)
    state["store"].record(uid, "assess", counts, recs=recs)
    state["store"].save_assessment(uid, result)
    state["assess"].pop(uid, None)
    return result


# ---------- 个人档案 ----------
@app.get("/api/profile")
def profile(uid: str):
    p = state["store"].profile(_sid(uid))
    # 下一步：上次练的是预设短练习 → 它的迁移题；否则 → 诊断得出的第一个目标；都没有 → 第一题短练习
    last, a = p.get("last"), p.get("assessment")
    if last and last.get("source") in items.DRILLS:
        nxt = {"type": "drill", "drill": items.DRILLS[last["source"]]["next"]}
    elif a and a["priorities"]:
        nxt = {"type": "feature", "feature": a["priorities"][0]["feature"]}
    else:
        nxt = {"type": "drill", "drill": items.FIRST_DRILL}
    return {**p, "features": items.FEATURES, "drills": items.DRILLS, "first_drill": items.FIRST_DRILL, "next": nxt,
            "assess_in_progress": len(_assess_done(uid))}


class LessonBody(BaseModel):
    kind: str            # listen（听辨）| shadow（跟读后盲听自己的录音）
    pairs: str           # 课程编号，例如 n_l、ee_i
    total: int
    correct: int


@app.post("/api/lesson/result")
def lesson_result(body: LessonBody, uid: str):
    """听辨课的结果：只有题数和答对数，和朗读的发音统计分开存。"""
    if body.kind not in ("listen", "shadow") or not re.fullmatch(r"[a-z_]{1,16}", body.pairs) or not 0 <= body.correct <= body.total <= 100:
        raise HTTPException(400, "无效的结果")
    state["store"].record_lesson(_sid(uid), body.kind, body.pairs, body.total, body.correct)
    return {"saved": True}


@app.delete("/api/profile")
def profile_delete(uid: str):
    state["store"].delete(_sid(uid))
    state["assess"].pop(uid, None)
    return {"deleted": True}


# ---------- 旧版一课：机器盲听 ----------
@app.post("/api/judge")
async def judge(request: Request, pair: str):
    """只接收"是哪一对"，不接收"原本想说哪一句"。"""
    _throttle()
    wav = await _wav(request)
    try:
        return await _run(state["listener"].judge, wav, pair)
    except AudioError as e:
        raise HTTPException(400, str(e))


app.mount("/", StaticFiles(directory=ROOT / "web", html=True), name="web")
