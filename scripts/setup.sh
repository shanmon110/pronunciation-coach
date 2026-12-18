#!/usr/bin/env bash
# 一次性准备运行环境：系统依赖、Python 虚拟环境、模型。已经准备好的部分会跳过，可以重复运行，中断后重跑会接着下载。
#
# 全部东西都放在 $PRON_HOME（默认是仓库里的 runtime/ 目录），删掉这个目录就能完全卸载。
#
# 可选环境变量：
#   PRON_PROFILE=full    （默认）完整版：额外下载 Qwen3-Omni（约 20 GB）和 llama.cpp，教练措辞更自然，并能在证据不足时复核。显存约 24 GB 以上。
#   PRON_PROFILE=basic   精简版：不装大语言模型，教练说话用固定句式，发音判断不变。显存约 8 GB。
#   PRON_MIRROR=auto     （默认）能连上 Hugging Face 就用它，否则用国内镜像（ModelScope、阿里云 PyPI、清华 conda-forge）
#   PRON_MIRROR=hf | cn  强制指定
#   PYTHON=python3.12    指定用哪个 Python（需要 3.10 或更新）。它已经装有能用显卡的 PyTorch 时会直接沿用。
set -euo pipefail

APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export PRON_HOME="${PRON_HOME:-$APP_DIR/runtime}"
PROFILE="${PRON_PROFILE:-full}"
MIRROR="${PRON_MIRROR:-auto}"
PYTHON="${PYTHON:-python3}"
MODELS="$PRON_HOME/models"
VENV="$PRON_HOME/venv"

say()  { printf '\n\033[1m==> %s\033[0m\n' "$*"; }
warn() { printf '\033[33m[注意] %s\033[0m\n' "$*"; }
die()  { printf '\033[31m[错误] %s\033[0m\n' "$*" >&2; exit 1; }

# ---------- 0. 检查 ----------
[ "$(uname -s)" = "Linux" ] || die "目前只支持 Linux（推荐 Ubuntu 22.04 / 24.04）。"
case "$PROFILE" in full|basic) ;; *) die "PRON_PROFILE 只能是 full 或 basic" ;; esac
command -v "$PYTHON" >/dev/null || die "找不到 $PYTHON。请先安装 Python 3.10 或更新版本，或用 PYTHON=... 指定。"
"$PYTHON" -c 'import sys; sys.exit(sys.version_info < (3, 10))' || die "$PYTHON 版本太旧，需要 3.10 或更新。"
"$PYTHON" -c 'import venv, ensurepip' 2>/dev/null || die "$PYTHON 缺少 venv 模块。Ubuntu 上可运行：sudo apt-get install python3-venv"
if command -v nvidia-smi >/dev/null && nvidia-smi >/dev/null 2>&1; then
  VRAM=$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits | head -1)
  echo "显卡：$(nvidia-smi --query-gpu=name --format=csv,noheader | head -1)，显存 ${VRAM} MiB"
  if [ "$PROFILE" = full ] && [ "${VRAM:-0}" -lt 24000 ]; then
    warn "完整版需要约 24 GB 显存，这张卡可能不够。可以改用精简版：PRON_PROFILE=basic bash start.sh"
  fi
else
  warn "没有检测到 NVIDIA 显卡。程序可以在 CPU 上运行，但每次分析会慢很多；完整版的 Qwen3-Omni 在 CPU 上基本不可用，已改为精简版。"
  PROFILE=basic
fi

if [ "$MIRROR" = auto ]; then
  if curl -s -m 8 -o /dev/null https://huggingface.co; then MIRROR=hf; else MIRROR=cn; fi
fi
echo "下载来源：$([ "$MIRROR" = hf ] && echo 'Hugging Face / PyPI / conda-forge' || echo '国内镜像：ModelScope / 阿里云 PyPI / 清华 conda-forge')"
echo "安装位置：$PRON_HOME     版本：$PROFILE"
mkdir -p "$MODELS" "$PRON_HOME/data"

PIP_INDEX=()
[ "$MIRROR" = cn ] && PIP_INDEX=(-i https://mirrors.aliyun.com/pypi/simple)

# ---------- 1. espeak-ng：把英文句子转成音素（GPL-3.0，作为独立程序调用） ----------
if ! command -v espeak-ng >/dev/null; then
  say "安装 espeak-ng"
  if [ "$(id -u)" = 0 ]; then apt-get update -qq && apt-get install -y -qq espeak-ng
  elif command -v sudo >/dev/null; then sudo apt-get update -qq && sudo apt-get install -y -qq espeak-ng
  else die "需要 espeak-ng。请让管理员安装：apt-get install espeak-ng"; fi
fi

# ---------- 2. Python 环境 ----------
if [ ! -x "$VENV/bin/python" ]; then
  say "创建 Python 虚拟环境"
  # 这个 Python 已经装好能用显卡的 PyTorch（云 GPU 镜像一般都有）：直接沿用，省去下载几个 GB
  if "$PYTHON" -c 'import torch, sys; sys.exit(not torch.cuda.is_available())' 2>/dev/null; then
    echo "沿用已安装的 PyTorch $("$PYTHON" -c 'import torch; print(torch.__version__)')"
    "$PYTHON" -m venv --system-site-packages "$VENV"
  else
    "$PYTHON" -m venv "$VENV"
  fi
fi
if [ ! -f "$VENV/.deps-ok" ] || [ "$APP_DIR/requirements.txt" -nt "$VENV/.deps-ok" ]; then
  say "安装 Python 依赖（PyTorch 较大，第一次需要几分钟）"
  "$VENV/bin/pip" install -q -U pip "${PIP_INDEX[@]}"
  "$VENV/bin/pip" install -q -r "$APP_DIR/requirements.txt" "${PIP_INDEX[@]}"
  touch "$VENV/.deps-ok"
fi

# POWSM 需要的 espnet：装在单独目录、不装它的全部依赖，避免改动上面的环境（服务启动时才加进搜索路径）
if [ ! -d "$PRON_HOME/powsm_pkgs/espnet2" ]; then
  say "安装 espnet（POWSM 听音模型需要）"
  "$VENV/bin/pip" install -q "${PIP_INDEX[@]}" --target "$PRON_HOME/powsm_pkgs" --no-deps \
    "espnet==202612.post1" typeguard humanfriendly sentencepiece torch_complex configargparse kaldiio einops omniio \
    librosa lazy_loader numba llvmlite soxr pooch msgpack scikit-learn joblib threadpoolctl decorator audioread scipy soundfile
fi

# ---------- 3. 模型 ----------
# fetch <Hugging Face 名> <ModelScope 名> <本地目录> [只下载这些文件...]
fetch() {
  local hf="$1" ms="$2" name="$3" dir="$MODELS/$3"; shift 3
  if [ -f "$dir/.complete" ]; then return; fi
  say "下载模型 $name"
  mkdir -p "$dir"
  if [ "$MIRROR" = hf ]; then
    "$VENV/bin/python" - "$hf" "$dir" "$@" <<'PY'
import sys
from huggingface_hub import snapshot_download
repo, dest, files = sys.argv[1], sys.argv[2], sys.argv[3:]
snapshot_download(repo, local_dir=dest, allow_patterns=files or None)
PY
  else
    # 国内直连 ModelScope 更快；设了代理反而可能卡住，所以下载时去掉代理
    env -u http_proxy -u https_proxy -u HTTP_PROXY -u HTTPS_PROXY "$VENV/bin/modelscope" download "$ms" "$@" --local-dir "$dir"
  fi
  touch "$dir/.complete"
}

fetch facebook/wav2vec2-lv-60-espeak-cv-ft facebook/wav2vec2-lv-60-espeak-cv-ft wav2vec2-lv-60-espeak-cv-ft  # 听辨课 / 后备听音，约 1.3 GB，Apache-2.0
fetch espnet/powsm_ctc espnet/powsm_ctc powsm_ctc                                                         # 朗读诊断听音，CC BY 4.0
fetch OpenMOSS-Team/MOSS-Transcribe-Diarize openmoss/MOSS-Transcribe-Diarize MOSS-Transcribe-Diarize      # 语音识别，约 2 GB，Apache-2.0

if [ "$PROFILE" = full ]; then
  # Qwen3-Omni 的 4-bit GGUF（约 20 GB，Apache-2.0），由 llama.cpp 运行
  fetch ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF ggml-org/Qwen3-Omni-30B-A3B-Instruct-GGUF Qwen3-Omni-30B-A3B-Instruct-GGUF \
    Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf mmproj-Qwen3-Omni-30B-A3B-Instruct-Q8_0.gguf

  if [ ! -x "$PRON_HOME/llama_env/bin/llama-server" ]; then
    say "安装 llama.cpp（conda-forge 的 CUDA 预编译版）"
    CHANNEL=conda-forge
    [ "$MIRROR" = cn ] && CHANNEL=https://mirrors.tuna.tsinghua.edu.cn/anaconda/cloud/conda-forge
    CONDA=""
    for c in micromamba mamba conda; do command -v $c >/dev/null && { CONDA=$c; break; }; done
    if [ -z "$CONDA" ]; then
      # 没有 conda 时，下载 micromamba（conda 的单文件版本，官方发布）放进 $PRON_HOME/bin
      mkdir -p "$PRON_HOME/bin"
      curl -fsSL https://micro.mamba.pm/api/micromamba/linux-64/latest | tar -xj -C "$PRON_HOME" bin/micromamba
      CONDA="$PRON_HOME/bin/micromamba"
    fi
    export MAMBA_ROOT_PREFIX="$PRON_HOME/mamba"
    if ! "$CONDA" create -y -p "$PRON_HOME/llama_env" --override-channels -c "$CHANNEL" "llama.cpp=*=cuda*"; then
      warn "llama.cpp 安装失败。服务仍可启动，但会以精简版运行（不用大语言模型）。"
    fi
  fi
fi

say "准备完成"
echo "启动：bash $APP_DIR/start.sh"
