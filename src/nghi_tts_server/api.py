from __future__ import annotations

import base64
import time
from contextlib import asynccontextmanager
from typing import AsyncIterator

import anyio
from fastapi import FastAPI, HTTPException, Request, Response
from fastapi.responses import JSONResponse

from .config import get_settings
from .schemas import (
    BatchSynthesisRequest,
    BatchSynthesisResponse,
    BatchSynthesisResult,
    HealthResponse,
    JsonSynthesisResponse,
    ReadyResponse,
    SynthesisMetadata,
    SynthesisRequest,
    VoiceInfo,
)
from .service import SynthesisResult, TTSService, TextTooLongError


def result_metadata(result: SynthesisResult) -> SynthesisMetadata:
    return SynthesisMetadata(
        normalized_text=result.normalized_text,
        sample_rate=result.sample_rate,
        audio_duration_sec=result.audio_duration_sec,
        synthesis_time_sec=result.synthesis_time_sec,
        rtf=result.rtf,
        preprocessing_enabled=result.preprocessing_enabled,
        transliteration_enabled=result.transliteration_enabled,
        length_scale=result.length_scale,
    )


def wav_response(result: SynthesisResult) -> Response:
    return Response(
        content=result.audio_wav,
        media_type="audio/wav",
        headers={
            "X-Audio-Duration-Sec": f"{result.audio_duration_sec:.6f}",
            "X-Synthesis-Time-Sec": f"{result.synthesis_time_sec:.6f}",
            "X-RTF": "" if result.rtf is None else f"{result.rtf:.6f}",
        },
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    app.state.started_at = time.time()
    app.state.tts = await anyio.to_thread.run_sync(TTSService, settings)
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Nghi TTS NgocNgan",
        version="0.1.0",
        description="Production serving API for the Nghi TTS NgocNgan Piper voice.",
        lifespan=lifespan,
    )

    @app.exception_handler(TextTooLongError)
    async def text_too_long_handler(_: Request, exc: TextTooLongError) -> JSONResponse:
        return JSONResponse(status_code=413, content={"detail": str(exc)})

    @app.get("/healthz", response_model=HealthResponse)
    async def healthz() -> HealthResponse:
        return HealthResponse(status="ok")

    @app.get("/readyz", response_model=ReadyResponse)
    async def readyz(request: Request) -> ReadyResponse:
        service: TTSService = request.app.state.tts
        return ReadyResponse(status="ready", voice=VoiceInfo(**service.voice_info()))

    @app.get("/v1/voices", response_model=list[VoiceInfo])
    async def voices(request: Request) -> list[VoiceInfo]:
        service: TTSService = request.app.state.tts
        return [VoiceInfo(**service.voice_info())]

    @app.post("/v1/tts", response_class=Response)
    async def synthesize_wav(payload: SynthesisRequest, request: Request) -> Response:
        service: TTSService = request.app.state.tts
        result = await anyio.to_thread.run_sync(
            lambda: service.synthesize(
                payload.text,
                normalize=payload.normalize,
                enable_preprocessing=payload.enable_preprocessing,
                enable_transliteration=payload.enable_transliteration,
                length_scale=payload.length_scale,
            )
        )
        return wav_response(result)

    @app.post("/v1/tts:json", response_model=JsonSynthesisResponse)
    async def synthesize_json(payload: SynthesisRequest, request: Request) -> JsonSynthesisResponse:
        service: TTSService = request.app.state.tts
        result = await anyio.to_thread.run_sync(
            lambda: service.synthesize(
                payload.text,
                normalize=payload.normalize,
                enable_preprocessing=payload.enable_preprocessing,
                enable_transliteration=payload.enable_transliteration,
                length_scale=payload.length_scale,
            )
        )
        return JsonSynthesisResponse(
            audio_base64=base64.b64encode(result.audio_wav).decode("ascii"),
            metadata=result_metadata(result),
        )

    @app.post("/v1/tts:batch", response_model=BatchSynthesisResponse)
    async def synthesize_batch(payload: BatchSynthesisRequest, request: Request) -> BatchSynthesisResponse:
        service: TTSService = request.app.state.tts
        settings = get_settings()
        if len(payload.items) > settings.max_batch_items:
            raise HTTPException(
                status_code=413,
                detail=f"Batch has {len(payload.items)} items, limit is {settings.max_batch_items}.",
            )

        results: list[BatchSynthesisResult] = []
        for item in payload.items:
            result = await anyio.to_thread.run_sync(
                lambda item=item: service.synthesize(
                    item.text,
                    normalize=item.normalize,
                    enable_preprocessing=item.enable_preprocessing,
                    enable_transliteration=item.enable_transliteration,
                    length_scale=item.length_scale,
                )
            )
            results.append(
                BatchSynthesisResult(
                    id=item.id,
                    audio_base64=base64.b64encode(result.audio_wav).decode("ascii"),
                    metadata=result_metadata(result),
                )
            )
        return BatchSynthesisResponse(results=results)

    return app


app = create_app()
