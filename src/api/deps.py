"""Dependency injection for the PPB API.

The detector is expensive to construct (model load onto GPU), so a single
instance is created at startup and shared across requests via FastAPI's
dependency system.
"""

from __future__ import annotations

from loguru import logger

from src.inference.detector import PersonFinder, PPEDetector

_detector: PPEDetector | None = None
_person_finder: PersonFinder | None = None


def init_detector(model_name: str | None = None, device: str | None = None) -> PPEDetector:
    """Create the process-wide detector instance. Called once at startup.

    Args:
        model_name: Variant to serve. Defaults to ``PPB_MODEL_NAME``.
        device: Inference device. Defaults to ``PPB_DEVICE``.

    Returns:
        The initialized detector.
    """
    global _detector
    _detector = PPEDetector(model_name=model_name, device=device)
    return _detector


def get_detector() -> PPEDetector:
    """FastAPI dependency returning the shared detector.

    Raises:
        RuntimeError: If called before :func:`init_detector` (startup hook).
    """
    if _detector is None:
        logger.error("get_detector() called before init_detector()")
        raise RuntimeError("Detector not initialized — server startup incomplete.")
    return _detector


def init_person_finder(device: str | None = None) -> PersonFinder | None:
    """Load the person model for the hard hat position rule. Called once at startup.

    It is loaded whatever the ``hardhat_position`` setting, so switching the
    rule on later needs no restart. Without its file the server still starts,
    and every hard hat found counts, as before the rule.

    Args:
        device: Inference device. Defaults to ``PPB_DEVICE``.

    Returns:
        The person finder, or None if its model file isn't there.
    """
    global _person_finder
    try:
        _person_finder = PersonFinder(device=device)
    except FileNotFoundError as exc:
        logger.warning(f"{exc} Until then, a hard hat counts wherever it is in the photo.")
        _person_finder = None
    return _person_finder


def get_person_finder() -> PersonFinder | None:
    """FastAPI dependency returning the person finder, or None without its model."""
    return _person_finder
