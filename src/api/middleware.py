"""API middleware: CORS and request logging."""

from __future__ import annotations

import time
from typing import Awaitable, Callable

from fastapi import FastAPI, Request, Response
from fastapi.middleware.cors import CORSMiddleware
from loguru import logger

from src.settings import settings


def add_middleware(app: FastAPI) -> None:
    """Attach CORS and request-timing/logging middleware to the app.

    Which other websites may call the API is ``PPB_CORS_ORIGINS``: any, for
    development, and none on a deployed server (deploy/.env.example).
    """
    origins = [origin.strip() for origin in settings.ppb_cors_origins.split(",") if origin.strip()]
    if origins:
        app.add_middleware(
            CORSMiddleware,
            allow_origins=origins,
            allow_credentials=False,
            allow_methods=["*"],
            allow_headers=["*"],
        )

    @app.middleware("http")
    async def log_requests(
        request: Request,
        call_next: Callable[[Request], Awaitable[Response]],
    ) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        logger.info(
            f"{request.method} {request.url.path} → {response.status_code} "
            f"({elapsed_ms:.1f} ms)"
        )
        return response
