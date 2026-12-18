#!/usr/bin/env bash
# 启动 Qwen3-Omni（4-bit GGUF）的本机推理服务，只监听 127.0.0.1:8081，供发音教练的后端调用。
# llama.cpp 用 conda-forge 的预编译版（带 CUDA），装在 $PRON_HOME/llama_env。
set -euo pipefail
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export PRON_HOME="${PRON_HOME:-$APP_DIR/runtime}"
M="$PRON_HOME/models/Qwen3-Omni-30B-A3B-Instruct-GGUF"
export LD_LIBRARY_PATH="$PRON_HOME/llama_env/lib:${LD_LIBRARY_PATH:-}"
exec "$PRON_HOME/llama_env/bin/llama-server" \
  -m "$M/Qwen3-Omni-30B-A3B-Instruct-Q4_K_M.gguf" --mmproj "$M/mmproj-Qwen3-Omni-30B-A3B-Instruct-Q8_0.gguf" \
  --host 127.0.0.1 --port "${OMNI_PORT:-8081}" -ngl "${OMNI_GPU_LAYERS:-99}" -c 4096 --jinja --parallel 1
