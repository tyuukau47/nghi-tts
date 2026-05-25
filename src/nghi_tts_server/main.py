from __future__ import annotations

import uvicorn

from .config import get_settings


def serve() -> None:
    settings = get_settings()
    uvicorn.run(
        "nghi_tts_server.api:app",
        host=settings.host,
        port=settings.port,
        log_level=settings.log_level,
        factory=False,
    )


if __name__ == "__main__":
    serve()
