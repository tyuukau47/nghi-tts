#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
uv run nghi-tts-synth \
  --text "Xin chào, tôi cần kiểm tra trạng thái đơn hàng." \
  --output outputs/smoke.wav
