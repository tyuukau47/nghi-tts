from __future__ import annotations

import io
import json
import threading
import time
import wave
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from piper.config import SynthesisConfig
from piper.voice import PiperVoice
from vietnormalizer import VietnameseNormalizer

from .config import Settings


@dataclass(frozen=True)
class SynthesisResult:
    audio_wav: bytes
    normalized_text: str
    sample_rate: int
    audio_duration_sec: float
    synthesis_time_sec: float
    preprocessing_enabled: bool
    transliteration_enabled: bool
    length_scale: float

    @property
    def rtf(self) -> float | None:
        if self.audio_duration_sec <= 0:
            return None
        return self.synthesis_time_sec / self.audio_duration_sec


class TextTooLongError(ValueError):
    pass


class TTSService:
    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.model_path, self.config_path = self._validate_model_paths(
            settings.model_path,
            settings.config_path,
        )
        self.sample_rate = self._load_sample_rate(self.config_path)
        self.normalizer = VietnameseNormalizer(enable_transliteration=settings.enable_transliteration)
        self.voice = self._load_voice()
        self._lock = threading.Lock()

    def voice_info(self) -> dict[str, object]:
        return {
            "name": self.settings.model_name,
            "sample_rate": self.sample_rate,
            "model_path": str(self.model_path),
            "normalization_default": self.settings.normalize,
            "preprocessing_default": self.settings.enable_preprocessing,
            "transliteration_default": self.settings.enable_transliteration,
        }

    def synthesize(
        self,
        text: str,
        *,
        normalize: bool | None = None,
        enable_preprocessing: bool | None = None,
        enable_transliteration: bool | None = None,
        length_scale: float | None = None,
    ) -> SynthesisResult:
        text = self._clean_input_text(text)
        normalize_enabled = self.settings.normalize if normalize is None else normalize
        preprocessing_enabled = (
            self.settings.enable_preprocessing if enable_preprocessing is None else enable_preprocessing
        )
        transliteration_enabled = (
            self.settings.enable_transliteration if enable_transliteration is None else enable_transliteration
        )

        normalized_text = self._normalize_text(
            text,
            enabled=normalize_enabled,
            enable_preprocessing=preprocessing_enabled,
            enable_transliteration=transliteration_enabled,
        )

        started = time.perf_counter()
        effective_length_scale = self._resolve_length_scale(length_scale)
        with self._lock:
            audio = self._synthesize_float32(normalized_text, length_scale=effective_length_scale)
        synthesis_time_sec = time.perf_counter() - started
        audio_duration_sec = len(audio) / self.sample_rate if self.sample_rate else 0.0

        return SynthesisResult(
            audio_wav=self._wav_bytes(audio),
            normalized_text=normalized_text,
            sample_rate=self.sample_rate,
            audio_duration_sec=audio_duration_sec,
            synthesis_time_sec=synthesis_time_sec,
            preprocessing_enabled=preprocessing_enabled if normalize_enabled else False,
            transliteration_enabled=transliteration_enabled if normalize_enabled else False,
            length_scale=effective_length_scale,
        )

    def _load_voice(self) -> PiperVoice:
        load_kwargs = {
            "model_path": str(self.model_path),
            "config_path": str(self.config_path),
            "use_cuda": self.settings.use_cuda,
        }
        espeak_data_dir = self.settings.model_dir / "espeak-ng-data"
        if espeak_data_dir.exists():
            load_kwargs["espeak_data_dir"] = espeak_data_dir
        return PiperVoice.load(**load_kwargs)

    def _synthesize_float32(self, text: str, *, length_scale: float) -> np.ndarray:
        syn_config = SynthesisConfig(
            length_scale=length_scale,
            noise_scale=self.voice.config.noise_scale,
            noise_w_scale=self.voice.config.noise_w_scale,
        )
        chunks = [chunk.audio_float_array for chunk in self.voice.synthesize(text, syn_config=syn_config)]
        if not chunks:
            return np.zeros(0, dtype=np.float32)
        return np.concatenate(chunks).astype(np.float32, copy=False)

    def _normalize_text(
        self,
        text: str,
        *,
        enabled: bool,
        enable_preprocessing: bool,
        enable_transliteration: bool,
    ) -> str:
        if not enabled:
            return text

        if enable_transliteration == self.settings.enable_transliteration:
            normalizer = self.normalizer
        else:
            normalizer = VietnameseNormalizer(enable_transliteration=enable_transliteration)

        try:
            normalized = normalizer.normalize(text, enable_preprocessing=enable_preprocessing)
        except TypeError:
            normalized = normalizer.normalize(text)

        if not isinstance(normalized, str):
            raise RuntimeError(f"Unexpected normalization result type: {type(normalized).__name__}")
        return normalized

    def _clean_input_text(self, text: str) -> str:
        cleaned = " ".join(text.split())
        if not cleaned:
            raise ValueError("Text must not be empty.")
        if len(cleaned) > self.settings.max_text_chars:
            raise TextTooLongError(
                f"Text has {len(cleaned)} characters, limit is {self.settings.max_text_chars}."
            )
        return cleaned

    def _wav_bytes(self, audio: np.ndarray) -> bytes:
        pcm16 = np.clip(audio * 32767.0, -32767.0, 32767.0).astype(np.int16)
        buffer = io.BytesIO()
        with wave.open(buffer, "wb") as wav_file:
            wav_file.setnchannels(1)
            wav_file.setsampwidth(2)
            wav_file.setframerate(self.sample_rate)
            wav_file.writeframes(pcm16.tobytes())
        return buffer.getvalue()

    @staticmethod
    def _validate_model_paths(model_path: Path, config_path: Path) -> tuple[Path, Path]:
        if not model_path.is_file():
            raise FileNotFoundError(f"Missing ONNX model: {model_path}")
        if not config_path.is_file():
            raise FileNotFoundError(f"Missing Piper config JSON: {config_path}")
        return model_path, config_path

    @staticmethod
    def _load_sample_rate(config_path: Path) -> int:
        config = json.loads(config_path.read_text(encoding="utf-8"))
        sample_rate = config.get("audio", {}).get("sample_rate")
        if not isinstance(sample_rate, int):
            raise ValueError(f"Missing integer audio.sample_rate in {config_path}")
        return sample_rate

    def _resolve_length_scale(self, length_scale: float | None) -> float:
        if length_scale is None:
            return float(self.voice.config.length_scale)
        if length_scale <= 0:
            raise ValueError("length_scale must be greater than 0.")
        return float(length_scale)
