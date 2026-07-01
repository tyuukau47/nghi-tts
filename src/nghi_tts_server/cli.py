from __future__ import annotations

import argparse
from pathlib import Path

from .config import get_settings
from .service import TTSService


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Synthesize one WAV with the local Nghi TTS service engine.")
    parser.add_argument("--text", required=True)
    parser.add_argument("--output", type=Path, default=Path("outputs/sample.wav"))
    parser.add_argument("--no-normalize", action="store_true")
    parser.add_argument("--disable-preprocessing", action="store_true")
    parser.add_argument("--disable-transliteration", action="store_true")
    parser.add_argument("--length-scale", type=float)
    return parser.parse_args()


def synth() -> None:
    args = parse_args()
    settings = get_settings()
    service = TTSService(settings)
    result = service.synthesize(
        args.text,
        normalize=not args.no_normalize,
        enable_preprocessing=not args.disable_preprocessing,
        enable_transliteration=not args.disable_transliteration,
        length_scale=args.length_scale,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(result.audio_wav)
    print(f"wrote={args.output}")
    print(f"sample_rate={result.sample_rate}")
    print(f"audio_duration_sec={result.audio_duration_sec:.3f}")
    print(f"synthesis_time_sec={result.synthesis_time_sec:.3f}")
    print(f"rtf={result.rtf:.4f}" if result.rtf is not None else "rtf=n/a")
    print(f"length_scale={result.length_scale:.3f}")
    print(f"normalized_text={result.normalized_text}")


if __name__ == "__main__":
    synth()
