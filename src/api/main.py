"""FastAPI application entry point for the PPB Vision service.

Run directly::

    uv run uvicorn src.api.main:app --host 0.0.0.0 --port 8000

or via the CLI (recommended — supports model/device selection)::

    uv run python cli.py serve --model yolo11l --port 8000
"""

from __future__ import annotations

import asyncio
import contextlib
import os
from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI
from loguru import logger
from sqlalchemy.exc import OperationalError

from src.api.admin_routes import router as admin_router
from src.api.auth_routes import router as auth_router
from src.api.dashboard import MOUNT_PATH, NOT_BUILT, DashboardFiles
from src.api.deps import init_detector, init_person_finder
from src.api.errors import ApiError, api_error_handler
from src.api.middleware import add_middleware
from src.api.routes import router
from src.auth.errors import database_unavailable_handler
from src.checks import retention
from src.inference.compliance import MatrixUnavailableError, load_job_matrix, matrix_source
from src.settings import settings

# Read by the lifespan hook; set by cli.py serve before uvicorn starts.
MODEL_ENV_VAR = "PPB_SERVE_MODEL"
DEVICE_ENV_VAR = "PPB_SERVE_DEVICE"

dashboard_files = DashboardFiles(settings.ppb_admin_dist)


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    """Load the model once at startup; release on shutdown."""
    model_name = os.environ.get(MODEL_ENV_VAR) or None
    device = os.environ.get(DEVICE_ENV_VAR) or None
    detector = init_detector(model_name=model_name, device=device)
    init_person_finder(device=device)

    # Fail at startup, with the fix in the message, rather than answer every
    # check with a 503 because the database was never migrated or seeded.
    try:
        jobs = load_job_matrix()
    except MatrixUnavailableError as exc:
        raise RuntimeError(
            f"{exc}. DATABASE_URL is set, so the job matrix must come from the "
            "database: run `uv run python cli.py db migrate` and then "
            "`uv run python cli.py db seed`. To use configs/job_matrix.yaml "
            "instead, remove DATABASE_URL from .env."
        ) from exc
    logger.info(f"Job matrix: {len(jobs)} jobs, read from {matrix_source()}")

    if dashboard_files.is_built:
        logger.info(f"Dashboard: serving {dashboard_files.directory} at {MOUNT_PATH}/")
    else:
        logger.warning(f"{NOT_BUILT.strip()}\n(Looked in {dashboard_files.directory}.)")

    if settings.ppb_debug_dump_uploads:
        logger.warning(
            "PPB_DEBUG_DUMP_UPLOADS is ON — every uploaded photo is being "
            f"written to {settings.ppb_debug_dump_dir}. This stores personal "
            "data on disk; turn it off when you are done diagnosing."
        )

    # docs/checks-api.md §6: photos past their period are deleted once a day.
    purging = asyncio.create_task(retention.run_daily()) if settings.database_url else None
    if purging:
        logger.info("Photo retention: photos past their period are deleted once a day.")

    logger.success(f"PPB API ready — serving {detector.model_name} on {detector.device}")
    yield
    if purging:
        purging.cancel()
        with contextlib.suppress(asyncio.CancelledError):
            await purging
    logger.info("PPB API shutting down.")


app = FastAPI(
    title="PPB Vision — PPE Compliance API",
    description="AI detection & verification pipeline for PPE compliance checks.",
    version="0.1.0",
    lifespan=lifespan,
)
add_middleware(app)
app.include_router(router)
app.include_router(auth_router)
app.include_router(admin_router)
app.mount(MOUNT_PATH, dashboard_files, name="dashboard")
app.add_exception_handler(ApiError, api_error_handler)  # AuthError included
app.add_exception_handler(OperationalError, database_unavailable_handler)
