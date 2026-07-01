# Nghi TTS NgocNgan Server

Production-oriented FastAPI service for the local Nghi TTS NgocNgan Piper ONNX voice.

The service keeps the ONNX model warm, applies `vietnormalizer` by default, returns WAV audio, and exposes health/readiness endpoints for deployment.

## Quick Start

```bash
cd /home/tyuukau/work/tts/nghi-tts
uv sync
uv run nghi-tts-synth --text "Xin chào, tôi cần kiểm tra trạng thái đơn hàng." --output outputs/sample.wav
uv run nghi-tts-synth --text "Xin chào." --output outputs/slow.wav --length-scale 1.2
uv run nghi-tts-serve
```

Equivalent Make targets:

```bash
make sync
make smoke
make serve
```

OpenAPI docs are available at:

```text
http://localhost:8000/docs
```

## API

Health:

```bash
curl http://localhost:8000/healthz
curl http://localhost:8000/readyz
```

Return WAV bytes:

```bash
curl -X POST http://localhost:8000/v1/tts \
  -H 'Content-Type: application/json' \
  -d '{"text":"Xin chào, tôi cần kiểm tra trạng thái đơn hàng.","length_scale":1.2}' \
  --output sample.wav
```

Return JSON with base64 WAV and metadata:

```bash
curl -X POST http://localhost:8000/v1/tts:json \
  -H 'Content-Type: application/json' \
  -d '{"text":"Xin chào, tôi cần kiểm tra trạng thái đơn hàng.","length_scale":1.2}'
```

Batch JSON:

```bash
curl -X POST http://localhost:8000/v1/tts:batch \
  -H 'Content-Type: application/json' \
  -d '{"items":[{"id":"a","text":"Xin chào.","length_scale":1.2},{"id":"b","text":"Tôi cần kiểm tra đơn hàng.","length_scale":1.2}]}'
```

## Configuration

Set environment variables with the `NGHI_TTS_` prefix:

```bash
NGHI_TTS_HOST=0.0.0.0
NGHI_TTS_PORT=8000
NGHI_TTS_MODEL_DIR=/home/tyuukau/work/tts/nghi-tts/models
NGHI_TTS_MODEL_NAME=ngocngan_epoch3999
NGHI_TTS_USE_CUDA=false
NGHI_TTS_MAX_TEXT_CHARS=1200
NGHI_TTS_MAX_BATCH_ITEMS=16
NGHI_TTS_NORMALIZE=true
NGHI_TTS_ENABLE_PREPROCESSING=true
NGHI_TTS_ENABLE_TRANSLITERATION=true
```

You can also copy the template:

```bash
cp .env.example .env
```

## Packaging

This directory is a standalone `uv` package:

```bash
uv lock
uv sync
uv run nghi-tts-synth --text "Xin chào." --output outputs/sample.wav
uv run nghi-tts-serve
```

The package exposes two console scripts:

- `nghi-tts-serve`: start the FastAPI service.
- `nghi-tts-synth`: synthesize one WAV from the same warm-service engine.

## Notes

- The default model is `models/ngocngan_epoch3999.onnx`.
- Inference is serialized with a process-local lock. Run multiple worker processes if you need higher throughput.
- WAV output is mono PCM16 at the model sample rate, currently 22050 Hz.
- `vietnormalizer` is enabled by default because it materially improves clean Vietnamese prompts.
- `length_scale` is optional on CLI and API. Values greater than `1.0` slow the voice down.
