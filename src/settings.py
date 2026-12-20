"""Shared settings for the PPB Vision Module.

Loads all configuration from environment variables / .env file via
pydantic-settings. Import ``settings`` from here everywhere.
"""

from pathlib import Path
from typing import Literal

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from src.paths import PROJECT_ROOT, from_project_root


class Settings(BaseSettings):
    """Application-wide settings loaded from the project's .env.

    The file is the project's own, not one in the folder a command was started
    from, and every path setting that is relative counts from the project root.
    """

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # API keys. A deployed server has no use for the Roboflow key, and without a
    # Google key it uses the fallback explanation and asks for no second opinion.
    roboflow_api_key: str = Field("", alias="ROBOFLOW_API_KEY")
    google_api_key: str = Field("", alias="GOOGLE_API_KEY")

    # Kaggle credentials (required only when downloading Kaggle datasets).
    # Two auth schemes exist; the client prefers the token and falls back to
    # the legacy username+key pair:
    #   - kaggle_api_token: current scheme, a single "KGAT_..." bearer token
    #     from kaggle.com Settings -> API. The username is introspected from
    #     the token, so kaggle_username/kaggle_key are not needed alongside it.
    #   - kaggle_username + kaggle_key: legacy scheme, from kaggle.json.
    kaggle_api_token: str = Field("", alias="KAGGLE_API_TOKEN")
    kaggle_username: str = Field("", alias="KAGGLE_USERNAME")
    kaggle_key: str = Field("", alias="KAGGLE_KEY")
    # Kaggle PPE dataset identifier: "owner/dataset-name" from kaggle.com/datasets/...
    # Defaults to the Safety Helmet & Reflective Jacket set, which labels helmets
    # and vests on the SAME images — the co-occurrence the Roboflow sources lack.
    # Override in .env only to point at a different dataset.
    kaggle_ppe_dataset: str = Field(
        "niravnaik/safety-helmet-and-reflective-jacket",
        alias="KAGGLE_PPE_DATASET",
    )

    # Model
    ppb_model_name: str = Field("yolo26l", alias="PPB_MODEL_NAME")
    ppb_confidence_threshold: float = Field(0.45, alias="PPB_CONFIDENCE_THRESHOLD")
    ppb_iou_threshold: float = Field(0.50, alias="PPB_IOU_THRESHOLD")
    ppb_device: str = Field("cpu", alias="PPB_DEVICE")
    ppb_img_size: int = Field(640, alias="PPB_IMG_SIZE")

    # Gemini second opinion — when the detector cannot find a required item,
    # Gemini looks at the photo itself and decides worn / not worn / uncertain.
    # Accuracy over cost: every NEEDS_REVIEW costs one vision call and 2-5 s.
    # NOTE: this sends the worker's photo to Google. Turn it off where that is
    # not acceptable; the verdict then simply stays NEEDS_REVIEW.
    ppb_gemini_verify: bool = Field(True, alias="PPB_GEMINI_VERIFY")
    # Gemini findings below this confidence are treated as "uncertain", so a
    # hesitant answer can neither clear a worker nor accuse one.
    ppb_gemini_verify_min_confidence: float = Field(
        0.75, alias="PPB_GEMINI_VERIFY_MIN_CONFIDENCE"
    )
    ppb_gemini_timeout_s: float = Field(20.0, alias="PPB_GEMINI_TIMEOUT_S")

    # Whether a hard hat counts only when it sits at the top of the person, so
    # one held in a hand isn't taken as worn (INSTRUCTIONS.md §3.1). "on": a
    # hard hat elsewhere counts as not found, and Gemini decides. "shadow": the
    # position is logged and the verdict doesn't change. "off": any hard hat in
    # the photo counts. People are found by a stock COCO model in models/.
    ppb_hardhat_position: Literal["off", "shadow", "on"] = Field(
        "on", alias="PPB_HARDHAT_POSITION"
    )
    ppb_person_model: str = Field("yolo11n.pt", alias="PPB_PERSON_MODEL")

    # Tracking
    mlflow_tracking_uri: str = Field(
        "sqlite:///runs/mlflow.db", alias="MLFLOW_TRACKING_URI"
    )

    # Logging
    log_level: str = Field("INFO", alias="LOG_LEVEL")

    # Debug — capture raw uploads for offline diagnosis with `cli.py probe`.
    # Writes the exact bytes the API received, before any decoding, so there is
    # no ambiguity about what the client sent. Off by default: uploads are
    # worker photos, so this stores personal data on disk. Never enable in
    # production.
    ppb_debug_dump_uploads: bool = Field(False, alias="PPB_DEBUG_DUMP_UPLOADS")
    ppb_debug_dump_dir: Path = Field(
        Path("runs/uploads"), alias="PPB_DEBUG_DUMP_DIR"
    )

    # Paths (relative to project root)
    data_raw_dir: Path = Path("data/raw")
    data_processed_dir: Path = Path("data/processed")
    data_splits_dir: Path = Path("data/splits")
    configs_dir: Path = Path("configs")

    # PostgreSQL for the admin system — written by `cli.py db setup`.
    database_url: str = Field("", alias="DATABASE_URL")
    test_database_url: str = Field("", alias="TEST_DATABASE_URL")
    # How long a server keeps the job matrix before re-reading the database.
    ppb_matrix_cache_s: float = Field(30.0, alias="PPB_MATRIX_CACHE_S")

    # Login (docs/auth-api.md). "optional": a check without a token still
    # works, as before the app had a login screen. "required": it gets 401.
    ppb_worker_auth: Literal["optional", "required"] = Field(
        "optional", alias="PPB_WORKER_AUTH"
    )
    # Only turn off for development over plain http:// on a LAN address.
    ppb_cookie_secure: bool = Field(True, alias="PPB_COOKIE_SECURE")
    # Other websites whose pages may call the API, separated by commas; "*" is
    # any, and empty is none. The mobile app and the dashboard need none.
    ppb_cors_origins: str = Field("*", alias="PPB_CORS_ORIGINS")
    ppb_user_session_hours: float = Field(12.0, alias="PPB_USER_SESSION_HOURS")
    ppb_user_idle_minutes: float = Field(120.0, alias="PPB_USER_IDLE_MINUTES")
    ppb_worker_session_hours: float = Field(12.0, alias="PPB_WORKER_SESSION_HOURS")

    # Where `npm run build` writes the admin dashboard, served at /admin. A
    # relative path is from the project root, wherever the server was started.
    ppb_admin_dist: Path = Field(Path("admin/dist"), alias="PPB_ADMIN_DIST")

    # Checks and their photos (docs/checks-api.md). Photos are kept only for
    # signed-in workers who have seen the notice; this switches that off.
    ppb_store_photos: bool = Field(True, alias="PPB_STORE_PHOTOS")
    # Where kept photos live: outside anything served, never in git.
    ppb_photo_dir: Path = Field(Path("data/photos"), alias="PPB_PHOTO_DIR")
    # How long a photo is kept (docs/checks-api.md §6): for review, and when the
    # worker agreed to training. Training is never the shorter of the two.
    ppb_photo_review_days: int = Field(90, ge=7, le=3650, alias="PPB_PHOTO_REVIEW_DAYS")
    ppb_photo_training_days: int = Field(730, ge=30, le=3650, alias="PPB_PHOTO_TRAINING_DAYS")

    @model_validator(mode="after")
    def _training_not_shorter_than_review(self) -> "Settings":
        if self.ppb_photo_training_days < self.ppb_photo_review_days:
            raise ValueError(
                "PPB_PHOTO_TRAINING_DAYS can't be shorter than PPB_PHOTO_REVIEW_DAYS: saying yes "
                "to training can't mean a photo is kept for less time."
            )
        return self

    @model_validator(mode="after")
    def _paths_from_project_root(self) -> "Settings":
        """Every path setting, present or future, counts from the project root."""
        for name in type(self).model_fields:
            value = getattr(self, name)
            if isinstance(value, Path):
                setattr(self, name, from_project_root(value))
        return self


settings = Settings()
