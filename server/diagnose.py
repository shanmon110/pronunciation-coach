"""逐音比对：给定录音和句子，找出哪些音和应有的读法不一致。

步骤：
  1. 句子 → 应有的音素序列（美式、英式各一份，取更贴近录音的）。
  2. 强制对齐：找出每个音素落在录音的哪几帧。
  3. 对每个音素，看那几帧上模型觉得最像的其他音，以及"这个音没读"的可能；
     分别把句子改成那种读法，重新计算整句的可能性。
     如果改了之后明显更像录音，就说明用户读成了那样。
  4. 用 rules.py 把偏差分为要纠正的、次要的、属于口音可忽略的。
  5. 另外用音量检测词与词之间的停顿，作为"连不连贯"的可测量指标。
"""
import numpy as np
import torch
import torch.nn.functional as F

import rules
from listener import ENGLISH_PHONEMES, SAMPLE_RATE, SILENCE_RMS, Listener, _edit_distance
from phonemes import ACCENTS, g2p

FRAME_SEC = 0.02
TOP_K = 3
MISMATCH_PER = 0.75      # 录音和句子差太远 → 不做逐音比对
PAUSE_SEC = 0.25         # 句中静音超过这个长度算一次停顿
EDGE_PAD_SEC = 0.2       # 分析前把首尾静音统一成这个长度，避免结果随录音前后的空白变化
HINT_THRESHOLD = 0.5     # 语音识别也听成了另一个词时，声学证据只需超过这个值就确认（两个来源互相印证）
ACCEPTED_MARGIN = 0.0    # 有问题的读法必须不比任何"可接受的读法"（口音、英美差异）差，才算问题
# 高优先级对立：无论模型有没有把它排进前几名，都要拿来比一比
PARTNERS = {"iː": ["ɪ"], "i": ["ɪ"], "ɪ": ["iː"], "ɛ": ["æ"], "æ": ["ɛ"], "n": ["l"], "l": ["n", "ɹ"],
            "ɹ": ["l", "w"], "v": ["w", "f"], "w": ["v"], "z": ["s"]}
LINK_GAP_SEC = 0.12      # "辅音结尾 + 元音开头"的两个词之间，静音超过这个长度算没有连读（未校准）
MAX_WORDS = 14


def _ctc_align(lp: torch.Tensor, ids: list[int], blank: int) -> list[list[int]]:
    """Viterbi 强制对齐。返回每个音素对应的帧号列表。"""
    T, L = lp.shape[0], len(ids)
    ext = [blank] * (2 * L + 1)
    ext[1::2] = ids
    S = len(ext)
    em = lp[:, ext]
    NEG = -1e9
    skip = torch.tensor([s >= 2 and ext[s] != blank and ext[s] != ext[s - 2] for s in range(S)])
    dp = torch.full((S,), NEG)
    dp[0], dp[1] = em[0, 0], em[0, 1]
    back = torch.zeros((T, S), dtype=torch.long)
    for t in range(1, T):
        a = dp
        b = torch.cat([torch.tensor([NEG]), dp[:-1]])
        c = torch.cat([torch.tensor([NEG, NEG]), dp[:-2]])
        c = torch.where(skip, c, torch.full_like(c, NEG))
        best, arg = torch.stack([a, b, c]).max(dim=0)
        dp, back[t] = best + em[t], arg
    s = S - 1 if dp[S - 1] >= dp[S - 2] else S - 2
    frames = [[] for _ in range(L)]
    for t in range(T - 1, -1, -1):
        if s % 2 == 1:
            frames[s // 2].append(t)
        s -= int(back[t, s])
    return [sorted(f) for f in frames]


class Diagnoser:
    def __init__(self, listener: Listener, candidates: str = "topk"):
        """candidates: "topk" 只比模型觉得最像的几个音（线上用）；"all" 把同类的英语音素都比一遍（换模型对比时用，对各模型一视同仁）。"""
        self.L = listener
        self.candidates = candidates if listener.single_token else "all"
        v = listener.vocab
        self.special = [i for t, i in v.items() if t.startswith("<")]

    def _batch_ll(self, lp: torch.Tensor, seqs: list[list[int]]) -> torch.Tensor:
        T, n = lp.shape[0], len(seqs)
        lens = torch.tensor([len(s) for s in seqs])
        tgt = torch.zeros((n, int(lens.max())), dtype=torch.long)
        for i, s in enumerate(seqs):
            tgt[i, : len(s)] = torch.tensor(s)
        loss = F.ctc_loss(lp[:, None, :].expand(T, n, -1), tgt.to(lp.device), torch.full((n,), T), lens,
                          blank=self.L.blank, reduction="none", zero_infinity=False)
        return -loss      # 不可能的读法得到 -inf

    @staticmethod
    def _speech_mask(wav: np.ndarray) -> np.ndarray:
        """每 20 毫秒一格：这一格有没有声音。"""
        hop = int(SAMPLE_RATE * FRAME_SEC)
        n = len(wav) // hop
        rms = np.sqrt((wav[: n * hop].reshape(n, hop) ** 2).mean(axis=1))
        return rms > max(SILENCE_RMS, 0.08 * np.percentile(rms, 95))

    @staticmethod
    def _pauses(speech: np.ndarray) -> list[tuple[float, float]]:
        idx = np.flatnonzero(speech)
        out, start = [], None
        for i in range(idx[0], idx[-1] + 1) if len(idx) else []:
            if not speech[i]:
                start = i if start is None else start
            elif start is not None:
                if (i - start) * FRAME_SEC >= PAUSE_SEC:
                    out.append((start * FRAME_SEC, i * FRAME_SEC))
                start = None
        return out

    def _normalise(self, wav: np.ndarray):
        """把首尾静音裁齐、补齐到固定长度。返回 (处理后的录音, 开头是否被截断, 结尾是否被截断)。"""
        idx = np.flatnonzero(self._speech_mask(wav))
        if not len(idx):
            return wav, False, False
        hop, pad = int(SAMPLE_RATE * FRAME_SEC), int(SAMPLE_RATE * EDGE_PAD_SEC)
        a, b = int(idx[0]) * hop, min(len(wav), (int(idx[-1]) + 1) * hop)
        lo, hi = max(0, a - pad), min(len(wav), b + pad)
        out = np.concatenate([np.zeros(pad - (a - lo), dtype=wav.dtype), wav[lo:hi], np.zeros(pad - (hi - b), dtype=wav.dtype)])
        return out, a < hop, len(wav) - b < hop

    def word_contrast(self, target: list[str], word: str, heard_word: str, accent: str):
        """语音识别把这个词听成了另一个词：两个词如果只差一个音、而且是高优先级的对立，返回 (位置, 听成的音或 None)。"""
        other = g2p(heard_word, accent, self.L.phones)
        if len(other) != 1:
            return None
        h = other[0][1]
        if len(h) == len(target):
            diff = [k for k in range(len(h)) if h[k] != target[k]]
            if len(diff) != 1:
                return None
            k, q = diff[0], h[diff[0]]
        elif len(h) == len(target) - 1:
            k = next((k for k in range(len(h)) if h[k] != target[k]), len(h))
            if target[:k] + target[k + 1:] != h:
                return None
            q = None
        else:
            return None
        cls = rules.classify(target[k], q, word=word, index=k, phones=target)
        return (k, q) if cls and cls[1] == rules.HIGH else None

    def diagnose(self, wav: np.ndarray, text: str, heard_words: dict | None = None, _raw: bool = False) -> dict:
        """heard_words: {词的序号: 语音识别听成的另一个词}，作为旁证，不替代声学判断。"""
        L = self.L
        enc = L.enc
        refs = {a: g2p(text, a, L.phones) for a in ACCENTS}
        if not refs[ACCENTS[0]] or sum(len(p) for _, p in refs[ACCENTS[0]]) < 2:
            return {"status": "no_text", "text": text}
        if len(refs[ACCENTS[0]]) > MAX_WORDS:
            return {"status": "too_long", "text": text, "max_words": MAX_WORDS}
        if len(wav) / SAMPLE_RATE < 0.3 or float(np.sqrt(np.mean(wav ** 2))) < SILENCE_RMS:
            return {"status": "no_speech", "text": text}

        original = wav
        wav, cut_start, cut_end = (wav, False, False) if _raw else self._normalise(wav)
        L.allow([p for r in refs.values() for _, ps in r for p in ps] + [q for qs in PARTNERS.values() for q in qs])
        lp = L._log_probs(wav)
        flat = {a: [t for _, ps in r for p in ps for t in enc(p)] for a, r in refs.items()}
        ll = self._batch_ll(lp, [flat[a] for a in ACCENTS])
        accent = ACCENTS[int(ll.argmax())]
        ref, ids, base = refs[accent], flat[accent], float(ll.max())

        decoded = L._greedy(lp)
        per = _edit_distance(decoded, [L.id2tok[i] for i in ids]) / len(ids)
        if (per > MISMATCH_PER or not np.isfinite(base)) and not _raw:
            return self.diagnose(original, text, heard_words, _raw=True)      # 裁齐后的录音认不出来，退回用原始录音再试一次
        if per > MISMATCH_PER or not np.isfinite(base):
            return {"status": "mismatch", "text": text, "decoded": " ".join(decoded), "phoneme_error_rate": round(per, 2)}

        plist = [p for _, ps in ref for p in ps]
        ptoks = [enc(p) for p in plist]
        tok_frames, frames, k0 = _ctc_align(lp.cpu(), ids, L.blank), [], 0
        for t in ptoks:                                   # 一个音素可能对应几个符号，把它们的帧合起来
            frames.append(sorted(f for fs in tok_frames[k0:k0 + len(t)] for f in fs)); k0 += len(t)
        frame_sec = (len(wav) / SAMPLE_RATE) / lp.shape[0]
        probs = lp.exp().cpu()

        # 语音识别的旁证：{音素位置: 听成的音}
        hints, hint_words, pos = {}, {}, 0
        for wi, (word, phones) in enumerate(ref):
            if heard_words and wi in heard_words and phones:
                c = self.word_contrast(phones, word, heard_words[wi], accent)
                if c:
                    hints[pos + c[0]] = c[1]
                    hint_words[pos + c[0]] = heard_words[wi]
            pos += len(phones)

        # 为每个位置准备候选：模型觉得最像的 TOP_K 个其他音、高优先级的对立音、语音识别听成的音，以及"漏读"
        variants, meta = [], []
        for i, f in enumerate(frames):
            p = plist[i]
            if self.candidates == "topk":
                post = probs[f].mean(dim=0).clone() if f else torch.zeros(probs.shape[1])
                post[[L.blank, ptoks[i][0], *self.special]] = 0
                top = torch.topk(post, TOP_K)
                cands = [L.id2tok[q] for prob, q in zip(top.values.tolist(), top.indices.tolist()) if prob > 0.02]
            else:
                cands = [q for q in ENGLISH_PHONEMES if q in L.phones and rules.is_vowel(q) == rules.is_vowel(p)]
            cands += [q for q in PARTNERS.get(p, []) if q in L.phones]
            if hints.get(i) is not None:
                cands.append(hints[i])
            before, after = [t for x in ptoks[:i] for t in x], [t for x in ptoks[i + 1:] for t in x]
            for q in dict.fromkeys(cands):
                if q != p and enc(q) != ptoks[i]:
                    variants.append(before + enc(q) + after); meta.append((i, q))
            if len(plist) > 2:
                variants.append(before + after); meta.append((i, None))
        gains = torch.nan_to_num(self._batch_ll(lp, variants) - base, nan=-1e9, neginf=-1e9).tolist() if variants else []
        by_pos = {}
        for (i, q), g in zip(meta, gains):
            by_pos.setdefault(i, []).append((q, g))

        words, issues, accents, unsure, trace, ignored, pos = [], [], [], [], [], 0, 0
        last_pos = len(plist) - 1
        for wi, (word, phones) in enumerate(ref):
            entry = {"word": word, "phones": []}
            for k, p in enumerate(phones):
                status, rows, passing, accepted = "ok", [], [], -1e9
                edge = (pos == 0 and cut_start) or (pos == last_pos and cut_end)      # 录音在这里被截断，证据不可靠
                for q, gain in by_pos.get(pos, []):
                    heard = q
                    hinted = pos in hints and hints[pos] == q
                    cls = rules.classify(p, heard, word=word, index=k, phones=phones)
                    if cls is None:
                        need, decision = None, "accepted"
                        accepted = max(accepted, gain)
                    else:
                        need = max(rules.THRESHOLD[cls[1]], rules.CATEGORY_MIN.get(cls[0], 0))
                        if hinted:
                            need = min(need, HINT_THRESHOLD)
                        decision = "edge" if edge else "pass" if gain >= need else "weak"
                    if gain > 0 or hinted:
                        rows.append({"heard": heard or "(漏讀)", "gain": round(gain, 1), "category": cls[0] if cls else None,
                                     "need": need, "hinted": hinted, "decision": decision})
                    if decision == "pass":
                        passing.append((cls[1], gain, heard, cls, hinted))
                # 可接受的读法（口音、英美差异）如果明显更贴近录音，就不算问题
                passing = [x for x in passing if x[1] >= accepted - ACCEPTED_MARGIN or x[4]]
                for r in rows:
                    if r["decision"] == "pass" and not any(r["heard"] == (x[2] or "(漏讀)") for x in passing):
                        r["decision"] = "outranked"
                if passing:
                    weight, gain, heard, cls, hinted = max(passing, key=lambda x: (x[4], x[0], x[1]))
                    status = "issue" if weight == rules.HIGH else "minor"
                    issues.append({
                        "category": cls[0], "priority": "high" if weight == rules.HIGH else "normal",
                        "word": word, "word_index": wi, "expected": p, "heard": heard,
                        "evidence": round(gain, 1), "score": round(gain * weight, 1), "tip": rules.tip_for(cls[0], p),
                        "transcript_word": hint_words.get(pos) if hinted else None,
                    })
                elif accepted >= rules.THRESHOLD[rules.HIGH]:
                    ignored += 1
                    q = max((x for x in by_pos[pos] if rules.classify(p, x[0], word=word, index=k, phones=phones) is None), key=lambda x: x[1])[0]
                    label = rules.accent_label(p, q, index=k, phones=phones)
                    if label:
                        accents.append({"word": word, "label": label})
                if pos in hints and not (passing and issues[-1]["transcript_word"]):
                    # 识别成了另一个词，但声学证据不够：不放行，也不定性为读错
                    g = next((g for q, g in by_pos.get(pos, []) if q == hints[pos]), -1e9)
                    unsure.append({"word": word, "word_index": wi, "heard_word": hint_words[pos], "expected": p,
                                   "heard": hints[pos], "evidence": round(g, 1),
                                   "category": (rules.classify(p, hints[pos], word=word, index=k, phones=phones) or [None])[0]})
                if rows:
                    trace.append({"word": word, "word_index": wi, "expected": p, "candidates": sorted(rows, key=lambda r: -r["gain"])})
                entry["phones"].append({"p": p, "status": status, "t": round(frames[pos][0] * frame_sec, 2) if frames[pos] else None,
                                        "e": round((frames[pos][-1] + 1) * frame_sec, 2) if frames[pos] else None})
                pos += 1
            words.append(entry)
        issues.sort(key=lambda x: -x["score"])

        # 停顿落在哪两个词之间
        pauses = []
        speech = self._speech_mask(wav)
        for a, b in self._pauses(speech):
            mid = (a + b) / 2
            for wi in range(len(words) - 1):
                end = words[wi]["phones"][-1]["t"] if words[wi]["phones"] else None
                nxt = words[wi + 1]["phones"][0]["t"] if words[wi + 1]["phones"] else None
                if end is not None and nxt is not None and end <= mid <= nxt + 0.1:
                    pauses.append({"after": words[wi]["word"], "before": words[wi + 1]["word"], "seconds": round(b - a, 2)})
                    break

        # 连读：前一个词以辅音结尾、后一个词以元音开头时，两个音之间有没有断开
        links = []
        for wi in range(len(words) - 1):
            a, b = words[wi]["phones"], words[wi + 1]["phones"]
            if not a or not b or rules.is_vowel(a[-1]["p"]) or not rules.is_vowel(b[0]["p"]):
                continue
            if a[-1]["e"] is None or b[0]["t"] is None:
                continue
            i0, i1 = int(round(a[-1]["e"] / FRAME_SEC)), int(round(b[0]["t"] / FRAME_SEC))
            gap = float((~speech[i0:i1]).sum()) * FRAME_SEC if i1 > i0 else 0.0
            links.append({"after": words[wi]["word"], "before": words[wi + 1]["word"], "word_index": wi,
                          "consonant": a[-1]["p"], "linked": gap < LINK_GAP_SEC, "gap": round(gap, 2)})

        return {
            "status": "ok", "text": text, "accent": accent, "words": words, "issues": issues,
            "pauses": pauses, "links": links, "accents": accents, "unsure": unsure, "trace": trace,
            "clipped": {"start": bool(cut_start), "end": bool(cut_end)}, "accent_differences_ignored": int(ignored),
            "seconds": round(len(wav) / SAMPLE_RATE, 2), "decoded": " ".join(decoded),
            "phoneme_error_rate": round(per, 2),
        }
