from __future__ import annotations

from pydantic import BaseModel, Field


class SynthesisOptions(BaseModel):
    normalize: bool | None = Field(default=None, description="Apply vietnormalizer before synthesis.")
    enable_preprocessing: bool | None = Field(default=None, description="Enable number/date/unit preprocessing.")
    enable_transliteration: bool | None = Field(default=None, description="Transliterate unknown foreign words.")
    length_scale: float | None = Field(default=None, gt=0, description="Override Piper speaking pace. >1.0 is slower.")


class SynthesisRequest(SynthesisOptions):
    text: str = Field(min_length=1, description="Vietnamese text to synthesize.")


class BatchSynthesisItem(SynthesisOptions):
    id: str = Field(min_length=1)
    text: str = Field(min_length=1)


class BatchSynthesisRequest(BaseModel):
    items: list[BatchSynthesisItem] = Field(min_length=1)


class VoiceInfo(BaseModel):
    name: str
    sample_rate: int
    model_path: str
    normalization_default: bool
    preprocessing_default: bool
    transliteration_default: bool


class HealthResponse(BaseModel):
    status: str


class ReadyResponse(BaseModel):
    status: str
    voice: VoiceInfo


class SynthesisMetadata(BaseModel):
    normalized_text: str
    sample_rate: int
    audio_duration_sec: float
    synthesis_time_sec: float
    rtf: float | None
    preprocessing_enabled: bool
    transliteration_enabled: bool
    length_scale: float


class JsonSynthesisResponse(BaseModel):
    audio_base64: str
    audio_format: str = "wav"
    metadata: SynthesisMetadata


class BatchSynthesisResult(BaseModel):
    id: str
    audio_base64: str
    audio_format: str = "wav"
    metadata: SynthesisMetadata


class BatchSynthesisResponse(BaseModel):
    results: list[BatchSynthesisResult]
