"""占位：当前 PyTorch 没有对应的 torchaudio 发行包。这里只让 `import torchaudio...` 不报错；
真正调用里面的功能会明确报错。对比脚本自己读音频、自己做对齐，不需要它。"""
import sys, types


class _Missing:
    def __init__(self, name): self._n = name
    def __getattr__(self, k):
        if k.startswith("__"): raise AttributeError(k)
        return _Missing(f"{self._n}.{k}")
    def __call__(self, *a, **k): raise RuntimeError(f"torchaudio 占位模块：{self._n} 不可用")
    def __mro_entries__(self, bases): return (object,)


def _mod(name):
    m = types.ModuleType(name); m.__path__ = []; m.__file__ = __file__
    def ga(k, n=name):
        if k.startswith("__"): raise AttributeError(k)
        return _Missing(f"{n}.{k}")
    m.__getattr__ = ga
    sys.modules[name] = m; return m


__version__ = "0.0.stub"
for _n in ["functional", "transforms", "compliance", "compliance.kaldi", "sox_effects", "backend", "models", "pipelines", "utils", "io"]:
    _m = _mod(f"torchaudio.{_n}")
    globals()[_n.split(".")[0]] = sys.modules[f"torchaudio.{_n.split('.')[0]}"]
def __getattr__(k):
    if k.startswith("__"): raise AttributeError(k)
    return _Missing(f"torchaudio.{k}")
