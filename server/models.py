"""语音识别（MOSS）和文字大模型（Qwen3.5）的薄封装。两者都是开源模型，在本机 GPU 上运行。"""
import re

import numpy as np
import torch


class Transcriber:
    """OpenMOSS-Team/MOSS-Transcribe-Diarize 0.9B（Apache-2.0 许可，支持 50 多种语言）。
    只用来知道用户说了什么、说的是中文还是英文，不用来判断发音。

    模型带有自定义代码（trust_remote_code），代码来自 OpenMOSS 官方仓库，随模型一起下载到本地。
    """

    PROMPT = "转录为文本，使用 [S01] [S02] [S03]等说话人标签。"

    def __init__(self, model_dir: str, device: str):
        from transformers import AutoModelForCausalLM, AutoProcessor

        self.device = device
        self.dtype = torch.bfloat16 if device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(model_dir, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_dir, trust_remote_code=True, dtype="auto", attn_implementation="sdpa",
        ).to(dtype=self.dtype).to(device).eval()

    @torch.inference_mode()
    def transcribe(self, wav: np.ndarray) -> str:
        messages = [{"role": "user", "content": [{"type": "audio", "audio": "audio"}, {"type": "text", "text": self.PROMPT}]}]
        text = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.processor(text=text, audio=[wav.astype(np.float32)], max_length=131072, audio_kwargs={}, return_tensors="pt")
        inputs = {k: (v.to(self.device, self.dtype) if torch.is_floating_point(v) else v.to(self.device))
                  for k, v in inputs.items() if hasattr(v, "to")}
        out = self.model.generate(**inputs, max_new_tokens=128, do_sample=False)
        raw = self.processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return clean_transcript(raw)


def clean_transcript(raw: str) -> str:
    """去掉说话人标签、时间戳和声音事件标注，只留下说的话。"""
    text = re.sub(r"\[[^\]]*\]|<[^>]*>|（[^）]*）|\([^)]*\)", " ", raw)
    return re.sub(r"\s+", " ", text).strip()


class Chat:
    """Qwen/Qwen3.5-9B（Apache-2.0 许可）。只负责把检测结果说成人话，以及日常对话。
    这个模型也能看图，这里只用它的文字能力；思考模式关闭，以便尽快回应。
    """

    model_name = "Qwen3.5-9B"

    def __init__(self, model_dir: str, device: str):
        from transformers import AutoModelForImageTextToText, AutoTokenizer

        self.device = device
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        self.model = AutoModelForImageTextToText.from_pretrained(
            model_dir, dtype=torch.bfloat16 if device == "cuda" else torch.float32).to(device).eval()

    @torch.inference_mode()
    def generate(self, system: str, user: str, max_new_tokens: int = 160, temperature: float = 0.5) -> str:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self.tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        inputs = self.tok(prompt, return_tensors="pt").to(self.device)
        out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=True,
                                  temperature=temperature, top_p=0.8, top_k=20)
        text = self.tok.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


class TemplateChat:
    """没有措辞模型时的占位：一律报错，教练就直接用固定句式（见 Coach._say）。"""
    model_name = "templates"

    def generate(self, *args, **kwargs) -> str:
        raise RuntimeError("没有措辞模型")


class OmniChat:
    """Qwen/Qwen3-Omni-30B-A3B-Instruct（Apache-2.0 许可）的 4-bit GGUF 版，由本机的 llama-server 运行（见 scripts/run_omni.sh）。
    和 Chat 一样负责措辞；另外它能直接听录音，用来在证据不足时做一次"二选一"的复核。它不做主判断。
    """

    model_name = "Qwen3-Omni-30B-A3B"

    def __init__(self, url: str = "http://127.0.0.1:8081", timeout: float = 30.0):
        self.url, self.timeout = url.rstrip("/"), timeout
        self.generate("只回答：好", "好", max_new_tokens=4)          # 启动时确认服务可用

    def _post(self, messages: list, max_tokens: int, temperature: float) -> str:
        import json
        from urllib.request import Request, urlopen

        body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": temperature,
                           "top_p": 0.8, "top_k": 20}).encode()
        with urlopen(Request(self.url + "/v1/chat/completions", data=body, headers={"Content-Type": "application/json"}),
                     timeout=self.timeout) as r:
            text = json.load(r)["choices"][0]["message"]["content"]
        return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()

    def generate(self, system: str, user: str, max_new_tokens: int = 160, temperature: float = 0.5) -> str:
        return self._post([{"role": "system", "content": system}, {"role": "user", "content": user}], max_new_tokens, temperature)

    def listen(self, wav: np.ndarray, question: str, max_new_tokens: int = 12) -> str:
        """把录音和一个问题一起交给模型，返回它的文字回答。"""
        import base64, io, wave

        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(16000)
            w.writeframes((np.clip(wav, -1, 1) * 32767).astype("<i2").tobytes())
        audio = {"type": "input_audio", "input_audio": {"data": base64.b64encode(buf.getvalue()).decode(), "format": "wav"}}
        return self._post([{"role": "user", "content": [audio, {"type": "text", "text": question}]}], max_new_tokens, 0.0)


def has_cjk(text: str) -> bool:
    return bool(re.search(r"[㐀-鿿]", text))
