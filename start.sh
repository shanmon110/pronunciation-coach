#!/usr/bin/env bash
# 一键安装并启动发音教练。第一次运行会下载模型（完整版约 25 GB，精简版约 5 GB），之后再运行只是启动。
#
#   bash start.sh                          完整版，只在本机访问：http://localhost:6006/
#   PRON_PROFILE=basic bash start.sh       精简版（显存约 8 GB，不用大语言模型）
#   HOST=0.0.0.0 bash start.sh             允许其他电脑访问（没有登录，见 README 的"给别人用"）
#
# 更多选项见 scripts/setup.sh 和 scripts/run.sh 开头的说明。
set -euo pipefail
cd "$(dirname "$0")"
bash scripts/setup.sh
[ "${PRON_PROFILE:-full}" = basic ] && export PRON_CHAT="${PRON_CHAT:-none}"
exec bash scripts/run.sh
