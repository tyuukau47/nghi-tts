.PHONY: sync serve smoke test lock

sync:
	uv sync

serve:
	uv run nghi-tts-serve

smoke:
	uv run nghi-tts-synth --text "Xin chào, tôi cần kiểm tra trạng thái đơn hàng." --output outputs/smoke.wav

test:
	uv run python -m compileall src

lock:
	uv lock
