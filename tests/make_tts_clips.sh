#!/usr/bin/env bash
# 在 Mac 上用系统合成语音生成测试录音（16 kHz 单声道 WAV）。
# 这些是合成的母语者语音，只能检验判断逻辑，不能代表香港口音的准确率。
set -euo pipefail
OUT="${1:-/tmp/tts_clips}"; mkdir -p "$OUT"
VOICES=("Daniel" "Samantha" "Karen" "Moira" "Tessa" "Rishi" "Fred" "Kathy")
say_one() { # key text
  for v in "${VOICES[@]}"; do
    say -v "$v" -o "$OUT/tmp.aiff" "$2" 2>/dev/null || { echo "跳过语音 $v"; continue; }
    afconvert -f WAVE -d LEI16@16000 -c 1 "$OUT/tmp.aiff" "$OUT/$1__$v.wav"
  done
}
say_one no "There's no risk."
say_one low "There's low risk."
say_one night "Switch to night mode."
say_one light "Switch to light mode."
rm -f "$OUT/tmp.aiff"; ls "$OUT" | wc -l
