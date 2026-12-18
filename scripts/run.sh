#!/usr/bin/env bash
# 启动服务（先运行过 scripts/setup.sh）。
#
#   默认只在本机监听 127.0.0.1:6006，用本机浏览器打开 http://localhost:6006/ 。
#   HOST=0.0.0.0 让局域网或公网访问。注意：服务没有登录，拿到网址的人都能用；
#   而且浏览器只在 HTTPS 或 localhost 下允许使用麦克风，所以远程访问时要放在 HTTPS 后面（或用 SSH 隧道）。
#   PORT=xxxx 换端口。
set -euo pipefail
APP_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export PRON_HOME="${PRON_HOME:-$APP_DIR/runtime}"
[ -x "$PRON_HOME/venv/bin/uvicorn" ] || { echo "还没有安装。请先运行：bash $APP_DIR/start.sh" >&2; exit 1; }

# 措辞模型 Qwen3-Omni 由单独的 llama-server 进程运行；装了但没在运行，就先启动它并等它就绪（约一分钟）。
# PRON_CHAT=none 不用大模型；PRON_CHAT=qwen35 用 Qwen3.5-9B（需另行下载到 runtime/models/Qwen3.5-9B）。
OMNI_PORT="${OMNI_PORT:-8081}"
export OMNI_URL="${OMNI_URL:-http://127.0.0.1:$OMNI_PORT}"
if [ "${PRON_CHAT:-omni}" = omni ] && [ -x "$PRON_HOME/llama_env/bin/llama-server" ] \
   && [ -f "$PRON_HOME/models/Qwen3-Omni-30B-A3B-Instruct-GGUF/.complete" ] \
   && ! curl -s -m 2 "127.0.0.1:$OMNI_PORT/health" >/dev/null; then
  echo "启动 Qwen3-Omni（日志：$PRON_HOME/omni.log）……"
  nohup bash "$APP_DIR/scripts/run_omni.sh" > "$PRON_HOME/omni.log" 2>&1 < /dev/null &
  for _ in $(seq 1 120); do sleep 2; curl -s -m 2 "127.0.0.1:$OMNI_PORT/health" | grep -q ok && break; done
fi

HOST="${HOST:-127.0.0.1}"; PORT="${PORT:-6006}"
echo "载入模型中，就绪后打开：http://$([ "$HOST" = 0.0.0.0 ] && echo localhost || echo "$HOST"):$PORT/"
cd "$APP_DIR/server"
exec "$PRON_HOME/venv/bin/uvicorn" app:app --host "$HOST" --port "$PORT"
