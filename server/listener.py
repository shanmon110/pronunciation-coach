"""机器盲听：给定一段录音和一个最小对立，判断更像哪一句。

做法（二选一强制选择，和真人听者做的任务相同）：
  1. 音素识别模型（wav2vec2 CTC）给出每一帧的音素概率；
  2. 对两句候选句各算一次 CTC 对数似然 —— 即"这段声音是这句话"的可能性；
  3. 两者之差（margin）就是判断依据；差得太小判为"不确定"。
两句只差一个音，所以差值主要反映那个音像 /n/ 还是 /l/。

调用方不需要、也不应该告诉这里"用户原本想说哪一句"。
"""
import io
import json
import os
import wave

import numpy as np
import torch
import torch.nn.functional as F

from lessons import PAIRS

SAMPLE_RATE = 16000
MIN_SECONDS, MAX_SECONDS = 0.4, 12.0
SILENCE_RMS = 0.003

# 以下两个阈值是初始猜测，尚未用香港口音录音校准。
UNCERTAIN_MARGIN = float(os.environ.get("PRON_UNCERTAIN_MARGIN", "2.0"))   # |margin| 小于此值 → 不确定（单位：nat）
# 只用来挡掉"说的根本不是这句话"。设得宽松，是因为口音会让其他音素对不上，那不应算作听不清。
UNCLEAR_PER = float(os.environ.get("PRON_UNCLEAR_PER", "0.75"))            # 与最像的候选句相差太远 → 听不清/不是这句


# 英语（英式、美式）会用到的音素，另加几个单元音，用来发现"双元音被读成单元音"。
ENGLISH_PHONEMES = """
p b t d k ɡ f v θ ð s z ʃ ʒ h m n ŋ l ɹ j w tʃ dʒ ɾ ʔ
iː ɪ ɛ æ ɑː ɒ ɔː ʊ uː ʌ ə ɐ ɚ ɜː ᵻ i a eɪ aɪ ɔɪ aʊ oʊ əʊ ɪə eə ʊə
ɑːɹ oːɹ ɔːɹ ɛɹ ɪɹ ʊɹ aɪɚ aɪə aʊə iə əl
o oː e ɔ ɑ u ɜ
""".split()
# 这张表是手写的，可能不全；Listener.allow() 会把句子里实际出现的音素补进来。


class AudioError(ValueError):
    pass


def read_wav(data: bytes) -> np.ndarray:
    """读取 16-bit PCM WAV，返回 16 kHz 单声道 float32。"""
    try:
        with wave.open(io.BytesIO(data)) as w:
            if w.getsampwidth() != 2:
                raise AudioError("只支持 16-bit PCM WAV")
            sr, ch = w.getframerate(), w.getnchannels()
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2").astype(np.float32) / 32768.0
    except (wave.Error, EOFError) as e:
        raise AudioError(f"不是有效的 WAV：{e}") from e
    if ch > 1:
        pcm = pcm.reshape(-1, ch).mean(axis=1)
    if sr != SAMPLE_RATE:  # 网页端已转成 16 kHz；这里只是兜底
        n = int(round(len(pcm) * SAMPLE_RATE / sr))
        pcm = np.interp(np.linspace(0, len(pcm) - 1, n), np.arange(len(pcm)), pcm).astype(np.float32)
    return pcm


def _edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


class Listener:
    def __init__(self, model_dir: str, device: str | None = None):
        from transformers import Wav2Vec2ForCTC

        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model_name = os.path.basename(os.path.normpath(model_dir))
        self.model = Wav2Vec2ForCTC.from_pretrained(model_dir).to(self.device).eval()
        with open(os.path.join(model_dir, "vocab.json"), encoding="utf-8") as f:
            self.vocab = json.load(f)
        self.id2tok = {i: t for t, i in self.vocab.items()}
        self.blank = self.model.config.pad_token_id
        # 模型是多语言的，短句有时会被听成别的语言的音节。这里只保留英语会用到的音素。
        allowed = torch.zeros(len(self.vocab), dtype=torch.bool)
        allowed[[self.blank] + [self.vocab[p] for p in ENGLISH_PHONEMES if p in self.vocab]] = True
        self.disallowed = (~allowed).to(self.device)
        # 启动时就检查课程里的音素都在词表中，避免运行时才出错
        for pair in PAIRS.values():
            for cand in pair.values():
                for seq in cand["phonemes"]:
                    missing = [p for p in seq if p not in self.vocab]
                    if missing:
                        raise ValueError(f"词表中没有这些音素：{missing}")

    # ---- 听音模型的统一接口（换别的模型时实现同样这几项，见 listeners_alt.py）----
    single_token = True                 # 一个音素对应词表里的一个符号

    @property
    def phones(self):
        """这个模型能表示的音素（支持 `p in phones`）。"""
        return self.vocab

    def enc(self, phone: str) -> list[int]:
        """音素 → 词表里的符号编号（可能不止一个）。"""
        return [self.vocab[phone]]

    def allow(self, phonemes):
        """确保这些音素不会被屏蔽（转换工具给出了表里没有的符号时用）。"""
        for p in phonemes:
            if p in self.vocab:
                self.disallowed[self.vocab[p]] = False

    @torch.inference_mode()
    def _log_probs(self, wav: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(wav).to(self.device)
        x = (x - x.mean()) / (x.std() + 1e-7)
        logits = self.model(x[None]).logits[0].float()
        logits[:, self.disallowed] = float("-inf")
        return F.log_softmax(logits, dim=-1)                  # (帧数, 词表大小)

    def _sequence_ll(self, lp: torch.Tensor, phonemes: list[str]) -> float:
        ids = torch.tensor([[self.vocab[p] for p in phonemes]], device=lp.device)
        loss = F.ctc_loss(
            lp[:, None, :], ids,
            input_lengths=torch.tensor([lp.shape[0]]), target_lengths=torch.tensor([ids.shape[1]]),
            blank=self.blank, reduction="sum", zero_infinity=False,
        )
        return -float(loss)

    def _greedy(self, lp: torch.Tensor) -> list[str]:
        out, prev = [], None
        for i in lp.argmax(dim=-1).tolist():
            if i != prev and i != self.blank:
                out.append(self.id2tok[i])
            prev = i
        return [t for t in out if not t.startswith("<")]

    def judge(self, wav: np.ndarray, pair_id: str) -> dict:
        if pair_id not in PAIRS:
            raise AudioError(f"未知的对立：{pair_id}")
        seconds = len(wav) / SAMPLE_RATE
        if seconds < MIN_SECONDS or seconds > MAX_SECONDS:
            return {"status": "no_speech", "heard": None, "reason": f"录音长度 {seconds:.1f} 秒，超出可判断范围"}
        if float(np.sqrt(np.mean(wav ** 2))) < SILENCE_RMS:
            return {"status": "no_speech", "heard": None, "reason": "录音几乎没有声音"}

        lp = self._log_probs(wav)
        scores, best_seq = {}, {}
        for key, cand in PAIRS[pair_id].items():
            lls = [(self._sequence_ll(lp, seq), seq) for seq in cand["phonemes"]]
            scores[key], best_seq[key] = max(lls, key=lambda t: t[0])

        (a, sa), (b, sb) = scores.items()
        margin = sa - sb
        heard = a if margin > 0 else b
        decoded = self._greedy(lp)
        per = _edit_distance(decoded, best_seq[heard]) / max(1, len(best_seq[heard]))

        if not np.isfinite(margin) or per > UNCLEAR_PER:
            status = "unclear"       # 不像两句中的任何一句
        elif abs(margin) < UNCERTAIN_MARGIN:
            status = "uncertain"     # 两句都像，分不出来
        else:
            status = "ok"
        return {
            "status": status,
            "heard": heard if status == "ok" else None,
            "leaning": heard,                       # 即使不确定，也给出偏向，便于日后分析
            "margin": round(abs(margin), 2) if np.isfinite(margin) else None,
            "scores": {k: round(v, 2) for k, v in scores.items()},
            "decoded": " ".join(decoded),
            "phoneme_error_rate": round(per, 2),
        }
