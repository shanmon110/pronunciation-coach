"""其他听音模型的适配层：让 diagnose.py 可以不改判定逻辑就换一个"耳朵"来对比。

线上的朗读诊断用 POWSM-CTC（见 app.py 的 _ear），听辨课用 listener.Listener（wav2vec2）。另外两个只在对比脚本里用：
  - PhoneticXeus（CC BY-NC-SA 4.0，非商业）
  - ZIPA large CR-CTC（CC BY-NC-SA 4.0，非商业）
  - POWSM-CTC（CC BY 4.0）
它们的词表和 espeak 的音素写法不一样（例如没有双元音符号、长音符号单独成符），
所以一个音素可能对应几个符号，由 enc() 负责转换。
"""
from __future__ import annotations

import json
import os

import numpy as np
import torch
import torch.nn.functional as F

from listener import ENGLISH_PHONEMES, SAMPLE_RATE

# espeak 的写法 → 可以尝试的其他写法（按顺序试，第一个能用词表表示的生效）
ALTS = {
    "tʃ": ["tʃ", "t͡ʃ"], "dʒ": ["dʒ", "d͡ʒ"], "ɡ": ["ɡ", "g"], "ɚ": ["ə˞", "ɚ", "əɹ"], "ᵻ": ["ᵻ", "ɪ"],
    "ɜː": ["ɜ˞", "ɜː", "ɜ"], "əl": ["əl", "l̩"], "aɪɚ": ["aɪə˞", "aɪɚ", "aɪəɹ"], "ɐ": ["ə"], "oːɹ": ["ɔɹ"],
}
# 这三个模型的训练标注里，英语不标长音（sheep 是 ʃ i p，不是 ʃ iː p），所以先试去掉长音符号的写法。


class AltListener:
    single_token = False
    name = "alt"

    def _setup(self, vocab: dict, blank: int, device: str, size: int | None = None):
        self.vocab, self.blank, self.device = vocab, blank, device
        self.id2tok = {i: t for t, i in vocab.items()}
        self._by_len = sorted((t for t in vocab if not t.startswith("<") and t not in ("▁", "")), key=len, reverse=True)
        self._cache = {}
        self.phones = _Phones(self)
        allowed = torch.zeros(size or max(self.id2tok) + 1, dtype=torch.bool)
        allowed[blank] = True
        for p in ENGLISH_PHONEMES:
            for t in self.enc(p) or []:
                allowed[t] = True
        self.disallowed = (~allowed).to(device)

    def _segment(self, s: str):
        out, i = [], 0
        while i < len(s):
            tok = next((t for t in self._by_len if s.startswith(t, i)), None)
            if tok is None:
                return None
            out.append(self.vocab[tok]); i += len(tok)
        return out

    def enc(self, phone: str):
        if phone not in self._cache:
            forms = [x for s in ALTS.get(phone, [phone]) for x in dict.fromkeys([s.replace("ː", ""), s]) if x]
            self._cache[phone] = next((ids for s in forms if (ids := self._segment(s))), None)
        return self._cache[phone]

    def allow(self, phonemes):
        pass                                             # 英语音素在初始化时已全部放行

    def _finish(self, logits: torch.Tensor) -> torch.Tensor:
        logits = logits.float().clone()
        logits[:, self.disallowed[: logits.shape[1]]] = float("-inf")
        return F.log_softmax(logits, dim=-1)

    def _greedy(self, lp: torch.Tensor) -> list[str]:
        out, prev = [], None
        for i in lp.argmax(dim=-1).tolist():
            if i != prev and i != self.blank:
                out.append(self.id2tok.get(i, f"<{i}>"))
            prev = i
        return out


class _Phones:
    def __init__(self, listener):
        self.l = listener

    def __contains__(self, phone):
        return self.l.enc(phone) is not None


class XeusListener(AltListener):
    name = "PhoneticXeus"

    def __init__(self, model_dir: str, device: str | None = None):
        # 不经 transformers 的 AutoModel（它的包装和当前 transformers 版本不兼容），直接用模型仓库自带的代码搭模型、装权重
        import importlib
        import sys

        from safetensors.torch import load_file

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model_dir = os.path.abspath(model_dir)
        if model_dir not in sys.path:
            sys.path.insert(0, model_dir)
        with open(os.path.join(model_dir, "config.json"), encoding="utf-8") as f:
            cfg = json.load(f)
        builders = importlib.import_module("pxeus.model.xeusphoneme.builders")
        model = builders.build_xeus_pr_from_hf(
            work_dir=model_dir, hf_repo=None, config_file=os.path.join(model_dir, cfg["config_yaml"]),
            vocab_file=os.path.join(model_dir, cfg["vocab_file"]), load_ckpt=False,
            interctc_layer_idx=cfg["interctc_layer_idx"], interctc_use_conditioning=cfg["interctc_use_conditioning"])
        state = {k[len("model."):]: v for k, v in load_file(os.path.join(model_dir, "model.safetensors")).items() if k.startswith("model.")}
        missing, unexpected = model.load_state_dict(state, strict=False)
        if missing or unexpected:
            raise RuntimeError(f"权重没有完全对上：缺 {len(missing)} 项，多 {len(unexpected)} 项，例如 {list(missing)[:3]} {list(unexpected)[:3]}")
        self.model = model.to(device).eval()
        with open(os.path.join(model_dir, "ipa_vocab.json"), encoding="utf-8") as f:
            vocab = json.load(f)
        self._setup(vocab, vocab["<blank>"], device)

    @torch.inference_mode()
    def _log_probs(self, wav: np.ndarray) -> torch.Tensor:
        x = torch.from_numpy(wav.astype(np.float32)).to(self.device)[None]
        enc, _ = self.model.encode(x, torch.tensor([x.shape[1]], device=self.device))
        if isinstance(enc, tuple):
            enc = enc[0]
        return self._finish(self.model.ctc.ctc_lo(enc)[0])


class ZipaListener(AltListener):
    name = "ZIPA-large"

    def __init__(self, model_dir: str, device: str | None = None):
        import onnxruntime as ort
        from lhotse.features.kaldi.extractors import Fbank, FbankConfig

        self.fbank = Fbank(FbankConfig(num_filters=80, dither=0.0, snip_edges=False))
        providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
        try:
            self.session = ort.InferenceSession(os.path.join(model_dir, "model.onnx"), providers=providers)
        except Exception:
            self.session = ort.InferenceSession(os.path.join(model_dir, "model.onnx"), providers=["CPUExecutionProvider"])
        vocab = {}
        with open(os.path.join(model_dir, "tokens.txt"), encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split()
                if len(parts) == 2:
                    vocab[parts[0]] = int(parts[1])
        self.raw_vocab = dict(vocab)
        self._setup(vocab, 0, "cpu")

    @torch.inference_mode()
    def _log_probs(self, wav: np.ndarray) -> torch.Tensor:
        feats = self.fbank.extract_batch([torch.from_numpy(wav.astype(np.float32))[None]], sampling_rate=SAMPLE_RATE)
        x = feats[0][None].numpy()
        out = self.session.run(None, {"x": x, "x_lens": np.array([x.shape[1]], dtype=np.int64)})[0][0]
        out = torch.from_numpy(out).float().clone()
        if "▁" in self.raw_vocab:                         # 词界符号当作"没有音"处理，并入空白
            w = self.raw_vocab["▁"]
            out[:, self.blank] = torch.logaddexp(out[:, self.blank], out[:, w]); out[:, w] = float("-inf")
        return self._finish(out)


class PowsmListener(AltListener):
    """POWSM-CTC：音素符号在词表里写成 /x/；模型按固定 20 秒的输入训练，所以先补到 20 秒，再只取有声音的那段。"""
    name = model_name = "powsm_ctc"
    LANG = "<eng>"

    def __init__(self, model_dir: str, device: str | None = None):
        from espnet2.bin.s2t_inference import Speech2Text

        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        model_dir = os.path.abspath(model_dir)
        exp = os.path.join(model_dir, "exp", "s2t_train_conv2d_size768_e9_d9_mel80_raw_bpe40000")
        cwd = os.getcwd()
        os.chdir(model_dir)                               # 配置里的路径是相对模型目录写的
        try:
            self.s2t = Speech2Text(s2t_train_config=os.path.join(exp, "config.yaml"),
                                   s2t_model_file=os.path.join(exp, "valid.total_count.ave_5best.till70epoch.pth"),
                                   device=device, lang_sym=self.LANG, task_sym="<pr>")
            if getattr(self.s2t, "tokenizer", None) is not None:
                self.s2t.tokenizer._build_sentence_piece_processor()      # 分词模型也是相对路径，趁现在载入
        finally:
            os.chdir(cwd)
        self.model = self.s2t.s2t_model
        tokens = self.model.token_list
        vocab = {t[1:-1]: i for i, t in enumerate(tokens) if len(t) > 2 and t.startswith("/") and t.endswith("/")}
        self._setup(vocab, self.model.blank_id, device, size=len(tokens))

    @torch.inference_mode()
    def _log_probs(self, wav: np.ndarray) -> torch.Tensor:
        n, full = len(wav), SAMPLE_RATE * 20
        x = torch.zeros(full)
        x[: min(n, full)] = torch.from_numpy(wav.astype(np.float32))[:full]
        enc, _ = self.s2t._encode(x[None], "<na>", self.LANG, "<pr>", audio_frames=True)
        logits = self.model.ctc.ctc_lo(enc[0])
        keep = max(1, int(round(logits.shape[0] * min(n, full) / full)))
        logits = logits[:keep]
        lead = 0                                          # 开头输出语言、任务符号的那几帧不是声音
        while lead < min(4, keep - 1) and int(logits[lead].argmax()) not in self.id2tok and int(logits[lead].argmax()) != self.blank:
            lead += 1
        return self._finish(logits[lead:])


def load(kind: str, model_dir: str):
    if kind == "wav2vec2":
        from listener import Listener
        return Listener(model_dir)
    return {"xeus": XeusListener, "zipa": ZipaListener, "powsm": PowsmListener}[kind](model_dir)
