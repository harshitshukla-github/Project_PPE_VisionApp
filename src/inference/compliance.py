"""PPE compliance verification against the Job PPE Matrix.

Takes raw detections from :class:`~src.inference.detector.PPEDetector` and
a job category, returns a verdict with the reasoning fields the API needs.

Verdict logic — three states, in priority order:

1. **FAIL** — an explicit violation class (``no_hardhat``, ``no_vest``) was
   detected for an item this job requires. This holds even if the positive
   class was also detected: the violation box means at least one visible
   person lacks the item.
2. **NEEDS_REVIEW** — no violation was detected, but a required class was
   not found either. The model cannot confirm compliance *or* non-compliance,
   so a human decides.
3. **PASS** — every required class detected, no violations.

Classes in the job's ``pending`` list are never scored (the model has no
training data for them); they surface as ``unverifiable_equipment``.

Why NEEDS_REVIEW exists:
    Absence of a detection is not evidence of absence. ``safety_vest`` scores
    AP50 0.861, so roughly one vest in seven is missed — and before this
    state existed every one of those misses produced a confident ``FAIL``,
    telling a compliant worker they were in violation and logging it against
    them. ``FAIL`` now requires the model to have positively seen something
    wrong.

Second opinion:
    ``NEEDS_REVIEW`` from the detector is not the end. The API shows the photo
    to Gemini (:mod:`src.inference.gemini_verifier`), and
    :func:`apply_verification` turns its per-item findings into the final
    verdict: ``FAIL`` if any item is seen to be not worn, ``PASS`` if every
    undetected item is seen to be worn, and ``NEEDS_REVIEW`` only for what
    neither model could judge. Detector ``PASS`` and ``FAIL`` are never
    reopened.

Hard hat position:
    A hard hat held in a hand is still a hard hat to the detector, so on its
    own it would pass. :func:`hardhat_position` compares the hard hat with
    the person found by :class:`~src.inference.detector.PersonFinder`; one
    that isn't on top of the person counts as not found, so the check goes
    to Gemini like any other miss (setting ``hardhat_position``). With no
    person found, a hard hat counts as before.

Where the matrix comes from:
    With ``DATABASE_URL`` set, the matrix is read from PostgreSQL (seeded
    from ``configs/job_matrix.yaml`` by ``cli.py db seed``, then edited by
    the admin dashboard). It is cached for ``PPB_MATRIX_CACHE_S`` seconds.
    If the database stops answering, the last matrix read keeps being used;
    if none was ever read, :class:`MatrixUnavailableError` is raised and
    the API answers 503 rather than guess. Without ``DATABASE_URL`` the YAML
    file is used directly.

Usage::

    from src.inference.compliance import apply_verification, check_compliance

    result = check_compliance(detections, job_category="welder")
    result = apply_verification(result, verification)   # verification may be None
"""

from __future__ import annotations

import threading
import time
from functools import lru_cache
from pathlib import Path
from typing import Literal

import yaml
from loguru import logger
from pydantic import BaseModel, Field

from src.inference.schemas import Detection, GeminiVerification, ItemStatus, Verdict
from src.settings import settings

# Maps a violation class to the positive class it contradicts.
VIOLATION_TO_ITEM: dict[str, str] = {
    "no_hardhat": "hardhat",
    "no_vest": "safety_vest",
}

#: How far down the person's box the top of a worn hard hat may be, as a share
#: of the person's height. Measured on the test split (2026-12-20): hard hats
#: held at the waist or under an arm start 0.27–0.64 down, so 0.30 would
#: already let one through.
HARDHAT_TOP_SHARE = 0.25
#: How far beside the person's box a hard hat's centre may be, as a share of
#: the box's width.
HARDHAT_SIDE_SHARE = 0.10


class JobRequirements(BaseModel):
    """PPE requirements for one job category."""

    required: list[str] = Field(description="Classes that must be detected to PASS.")
    pending: list[str] = Field(
        default_factory=list,
        description="Required by the job but not yet detectable by the model.",
    )


class ComplianceResult(BaseModel):
    """Outcome of a compliance check, before API envelope fields are added."""

    verdict: Verdict
    missing_equipment: list[str]
    violations_detected: list[str]
    unverifiable_equipment: list[str]
    confidence_avg: float
    verdict_source: str = "detector"


class MatrixUnavailableError(RuntimeError):
    """The database is configured but no matrix could be read from it."""


def load_job_matrix(path: Path | None = None) -> dict[str, JobRequirements]:
    """Return the Job PPE Matrix from the database, or from YAML.

    Args:
        path: Read this YAML file instead of the configured source.

    Returns:
        Mapping of job category → :class:`JobRequirements`, in display order.

    Raises:
        FileNotFoundError: If the YAML source is used and the file is missing.
        MatrixUnavailableError: If ``DATABASE_URL`` is set and no matrix has
            ever been read from it (unreachable, not migrated, or not seeded).
    """
    if path is not None:
        return _load_yaml_matrix(path)
    if settings.database_url:
        return _database_matrix()
    return _load_yaml_matrix(settings.configs_dir / "job_matrix.yaml")


def matrix_source() -> str:
    """Name the source :func:`load_job_matrix` reads: ``database`` or ``yaml``."""
    return "database" if settings.database_url else "yaml"


@lru_cache(maxsize=4)
def _load_yaml_matrix(path: Path) -> dict[str, JobRequirements]:
    if not path.exists():
        raise FileNotFoundError(f"Job PPE Matrix not found: {path}")
    from src.db.matrix import item_rank  # noqa: PLC0415 — src.db.matrix imports this module

    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    matrix: dict[str, JobRequirements] = {}
    for job, req in raw.get("jobs", {}).items():
        parsed = JobRequirements(**req)
        # Head to toe, as the database keeps them (docs/admin-api.md §5).
        parsed.required = sorted(parsed.required, key=item_rank)
        parsed.pending = sorted(parsed.pending, key=item_rank)
        matrix[job] = parsed
    logger.debug(f"Job PPE Matrix loaded from {path}: {sorted(matrix)}")
    return matrix


# Last matrix read from the database, and when (time.monotonic()).
_db_cache: dict[str, JobRequirements] | None = None
_db_cache_at = 0.0
_db_lock = threading.Lock()


def invalidate_job_matrix_cache() -> None:
    """Forget the cached database matrix, so the next read goes to the database.

    The admin API calls this after an edit. Other server processes pick the
    change up when their cache expires (``PPB_MATRIX_CACHE_S``).
    """
    global _db_cache, _db_cache_at
    with _db_lock:
        _db_cache, _db_cache_at = None, 0.0


def _database_matrix() -> dict[str, JobRequirements]:
    global _db_cache, _db_cache_at
    ttl = settings.ppb_matrix_cache_s
    if _db_cache is not None and time.monotonic() - _db_cache_at < ttl:
        return _db_cache

    with _db_lock:
        now = time.monotonic()
        if _db_cache is not None and now - _db_cache_at < ttl:
            return _db_cache  # another thread refreshed it while we waited

        from sqlalchemy.exc import SQLAlchemyError  # noqa: PLC0415 — only when a DB is used

        from src.db.engine import get_engine  # noqa: PLC0415
        from src.db.matrix import read_matrix  # noqa: PLC0415

        try:
            raw = read_matrix(get_engine())
            if not raw:
                raise MatrixUnavailableError(
                    "the database has no active jobs — run `cli.py db seed`"
                )
        except (SQLAlchemyError, MatrixUnavailableError) as exc:
            reason = str(exc).strip().splitlines()[0] if str(exc).strip() else type(exc).__name__
            if _db_cache is None:
                raise MatrixUnavailableError(
                    f"Job PPE Matrix unavailable from the database: {reason}"
                ) from exc
            # Keep serving the last good matrix, and wait a full cache period
            # before trying again so a down database doesn't slow every check.
            logger.warning(f"Job matrix refresh failed ({reason}); using the last good copy.")
            _db_cache_at = now
            return _db_cache

        _db_cache = {job: JobRequirements(**req) for job, req in raw.items()}
        _db_cache_at = now
        logger.debug(f"Job PPE Matrix loaded from the database: {sorted(_db_cache)}")
        return _db_cache


def hardhat_position(
    detections: list[Detection],
    people: list[list[float]],
) -> Literal["on_head", "off_head"] | None:
    """Say whether a hard hat found sits on top of the person in the photo.

    The person is the largest one found: the app asks for a full-body photo
    of one worker. A hard hat is on their head when its centre is within
    their box (plus :data:`HARDHAT_SIDE_SHARE` each side) and its top edge is
    no lower than :data:`HARDHAT_TOP_SHARE` of the way down. The top edge,
    not the centre, because in a close-up the hard hat's box covers the whole
    head. A hard hat above the person's box counts as on the head: the box
    often starts at the brow.

    Args:
        detections: Output of :meth:`PPEDetector.detect`.
        people: Output of :meth:`PersonFinder.find`.

    Returns:
        ``"on_head"`` if any hard hat is on the person's head, ``"off_head"``
        if none is (held in a hand, say, or worn by someone else), and None
        when it can't tell: no hard hat or no person found.
    """
    hats = [d.bbox for d in detections if d.class_name == "hardhat"]
    if not hats or not people:
        return None
    x1, y1, x2, y2 = max(people, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    width, height = x2 - x1, max(y2 - y1, 1.0)
    for hx1, hy1, hx2, _ in hats:
        centre = (hx1 + hx2) / 2
        beside = HARDHAT_SIDE_SHARE * width
        if x1 - beside <= centre <= x2 + beside and hy1 <= y1 + HARDHAT_TOP_SHARE * height:
            return "on_head"
    return "off_head"


def check_compliance(
    detections: list[Detection],
    job_category: str,
    *,
    hardhat_off_head: bool = False,
) -> ComplianceResult:
    """Verify detections against a job's PPE requirements.

    Args:
        detections: Output of :meth:`PPEDetector.detect`.
        job_category: Key into the Job PPE Matrix (e.g. ``"welder"``).
        hardhat_off_head: The hard hat found isn't on the person's head
            (:func:`hardhat_position`), so it counts as not found. That isn't
            proof it isn't worn, so the verdict is at most ``NEEDS_REVIEW``
            and Gemini decides.

    Returns:
        Populated :class:`ComplianceResult`.

    Raises:
        KeyError: If ``job_category`` is not in the matrix.
    """
    matrix = load_job_matrix()
    if job_category not in matrix:
        raise KeyError(
            f"Unknown job category '{job_category}'. Known: {sorted(matrix)}"
        )
    requirements = matrix[job_category]

    detected_classes = {d.class_name for d in detections}
    if hardhat_off_head:
        detected_classes.discard("hardhat")

    missing = [item for item in requirements.required if item not in detected_classes]
    violations = [
        v for v in VIOLATION_TO_ITEM
        if v in detected_classes and VIOLATION_TO_ITEM[v] in requirements.required
    ]

    # A violation class is affirmative evidence: the model positively located a
    # bare head or an uncovered torso. Absence of a required item is not — the
    # detector simply may not have found it. Those two cases used to collapse
    # into FAIL, which is how a worker wearing a vest got told they were
    # non-compliant. They are now distinct outcomes.
    if violations:
        verdict = Verdict.FAIL
    elif missing:
        verdict = Verdict.NEEDS_REVIEW
    else:
        verdict = Verdict.PASS

    confidence_avg = (
        round(sum(d.confidence for d in detections) / len(detections), 4)
        if detections else 0.0
    )

    result = ComplianceResult(
        verdict=verdict,
        missing_equipment=missing,
        violations_detected=violations,
        unverifiable_equipment=list(requirements.pending),
        confidence_avg=confidence_avg,
    )
    logger.info(
        f"Compliance [{job_category}]: {verdict.value} "
        f"(missing={missing or 'none'}, violations={violations or 'none'}"
        f"{', hard hat not on the head' if hardhat_off_head else ''})"
    )
    return result


def apply_verification(
    result: ComplianceResult,
    verification: GeminiVerification | None,
    min_confidence: float | None = None,
) -> ComplianceResult:
    """Resolve a ``NEEDS_REVIEW`` result using Gemini's look at the photo.

    Only ``NEEDS_REVIEW`` is ever changed. ``PASS`` and ``FAIL`` came from the
    detector positively seeing something, and are returned untouched.

    Each item the detector missed is sorted by Gemini's finding:

    * ``not_worn`` → affirmative evidence of a breach. One is enough for
      ``FAIL``. Items Gemini could not judge move to
      ``unverifiable_equipment`` so the worker is only told about what was
      actually seen to be missing.
    * ``worn`` → confirmed present; dropped from ``missing_equipment``.
    * ``uncertain``, absent from the reply, or below ``min_confidence`` →
      still unknown. If any remain and nothing was ``not_worn``, the verdict
      stays ``NEEDS_REVIEW`` with only those items listed.

    All missing items confirmed ``worn`` → ``PASS``.

    Args:
        result: Detector-only compliance result.
        verification: Gemini's findings, or None if the check did not run.
        min_confidence: Findings below this are treated as uncertain.
            Defaults to the live ``gemini_min_confidence`` setting.

    Returns:
        The resolved result (a copy), or ``result`` itself if nothing applies.
    """
    if verification is None or result.verdict is not Verdict.NEEDS_REVIEW:
        return result

    if min_confidence is None:
        from src.admin import runtime  # noqa: PLC0415 — avoids a circular import

        min_confidence = float(runtime.get("gemini_min_confidence"))
    threshold = min_confidence
    findings = {f.item: f for f in verification.items}

    not_worn: list[str] = []
    unknown: list[str] = []
    for item in result.missing_equipment:
        finding = findings.get(item)
        if (
            finding is None
            or finding.status is ItemStatus.UNCERTAIN
            or finding.confidence < threshold
        ):
            unknown.append(item)
        elif finding.status is ItemStatus.NOT_WORN:
            not_worn.append(item)
        # ItemStatus.WORN at or above the threshold: confirmed, nothing to list.

    if not_worn:
        verdict = Verdict.FAIL
        missing = not_worn
        unverifiable = [*result.unverifiable_equipment, *unknown]
    elif unknown:
        verdict = Verdict.NEEDS_REVIEW
        missing = unknown
        unverifiable = list(result.unverifiable_equipment)
    else:
        verdict = Verdict.PASS
        missing = []
        unverifiable = list(result.unverifiable_equipment)

    changed = verdict is not result.verdict or missing != result.missing_equipment
    resolved = result.model_copy(update={
        "verdict": verdict,
        "missing_equipment": missing,
        "unverifiable_equipment": unverifiable,
        "verdict_source": "detector+gemini" if changed else result.verdict_source,
    })
    logger.info(
        f"Gemini verification: {result.verdict.value} → {verdict.value} "
        f"(not_worn={not_worn or 'none'}, still_unknown={unknown or 'none'})"
    )
    return resolved
