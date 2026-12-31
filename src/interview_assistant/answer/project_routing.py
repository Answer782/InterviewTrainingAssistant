"""Immutable project-scoped answer routes.

Project routing is a scene concern.  The resolver returns a detached settings
copy, so changing the active project for a later scene never rewrites the
user's global answer-service preferences.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, replace
from hashlib import sha256
from types import MappingProxyType
from typing import Mapping

from .service_presets import DEEPSEEK_ENDPOINT, OPENAI_ENDPOINT

COMPLEX_COURSE_PROJECT_ID = "complex_course"
FLASH_MODEL = "deepseek-flash"
SOL_MODEL = "gpt-6.2-sol"


def _flash_profile() -> dict[str, str]:
    return {
        "endpoint": DEEPSEEK_ENDPOINT,
        "model": FLASH_MODEL,
        "reasoning_effort": "low",
        "credential_source": "official",
    }


def _sol_profile() -> dict[str, str]:
    return {
        "endpoint": OPENAI_ENDPOINT,
        "model": SOL_MODEL,
        "reasoning_effort": "low",
    }


@dataclass(frozen=True, slots=True)
class ProjectRouteSnapshot:
    """The route and timeout values frozen for one scene."""

    project_id: str
    primary: Mapping[str, str]
    standby: Mapping[str, str]
    screenshot: Mapping[str, str]
    ordinary_first_delta_seconds: float
    ordinary_idle_seconds: float
    thinking_first_delta_seconds: float
    thinking_idle_seconds: float
    screenshot_first_delta_seconds: float
    screenshot_idle_seconds: float

    @property
    def route_snapshot_id(self) -> str:
        payload = {
            "project_id": self.project_id,
            "primary": dict(self.primary),
            "standby": dict(self.standby),
            "screenshot": dict(self.screenshot),
            "timeouts": {
                "ordinary_first_delta": self.ordinary_first_delta_seconds,
                "ordinary_idle": self.ordinary_idle_seconds,
                "thinking_first_delta": self.thinking_first_delta_seconds,
                "thinking_idle": self.thinking_idle_seconds,
                "screenshot_first_delta": self.screenshot_first_delta_seconds,
                "screenshot_idle": self.screenshot_idle_seconds,
            },
        }
        return sha256(json.dumps(payload, ensure_ascii=False, sort_keys=True,
                                separators=(",", ":")).encode("utf-8")).hexdigest()


def _snapshot(project_id: str, settings) -> ProjectRouteSnapshot:
    # Existing timeout settings remain the ordinary-answer controls.  Thinking
    # and screenshot lanes use bounded allowances suited to their additional
    # reasoning/image work and remain local to this scene.
    ordinary_first = float(getattr(settings, "answer_first_delta_timeout_seconds", 10.0))
    ordinary_idle = float(getattr(settings, "answer_idle_timeout_seconds", 10.0))
    thinking_first = 45.0
    thinking_idle = 10.0
    screenshot_first = 45.0
    screenshot_idle = 10.0
    if project_id == COMPLEX_COURSE_PROJECT_ID:
        primary, standby = _sol_profile(), _flash_profile()
    else:
        # A project-scoped snapshot must not silently discard a user's saved
        # route for unrelated projects.  The built-in Flash route is only the
        # compatibility default used when no profile has been selected yet.
        primary = dict(getattr(settings, "answer_provider_profile", {}) or {})
        if not primary:
            primary = _flash_profile()
        standby = dict(getattr(settings, "backup_answer_provider_profile", {}) or {})
    screenshot = dict(getattr(settings, "screenshot_answer_provider_profile", {}) or {})
    if not screenshot:
        screenshot = dict(primary)
    return ProjectRouteSnapshot(
        project_id,
        MappingProxyType(dict(primary)),
        MappingProxyType(dict(standby)),
        MappingProxyType(dict(screenshot)),
        ordinary_first,
        ordinary_idle,
        thinking_first,
        thinking_idle,
        screenshot_first,
        screenshot_idle,
    )


def project_route_snapshot(settings, project_id: str | None = None) -> ProjectRouteSnapshot:
    """Resolve one route once, without mutating ``settings``."""
    project = str(project_id if project_id is not None else getattr(settings, "active_project_id", ""))
    return _snapshot(project, settings)


def settings_for_project_route(settings, project_id: str | None = None):
    """Return detached scene settings carrying the frozen route snapshot."""
    snapshot = project_route_snapshot(settings, project_id)
    # The built-in project route is authoritative for the scene.  Keep the
    # original AppSettings object untouched so a later project can resolve a
    # different route from the same global preferences.
    mode = ("low" if snapshot.project_id == COMPLEX_COURSE_PROJECT_ID
            else getattr(settings, "deepseek_answer_thinking_mode", "none"))
    return replace(
        settings,
        answer_provider_profile=dict(snapshot.primary),
        backup_answer_provider_profile=dict(snapshot.standby),
        screenshot_answer_provider_profile=dict(snapshot.screenshot),
        deepseek_answer_thinking_mode=mode,
        answer_first_delta_timeout_seconds=snapshot.ordinary_first_delta_seconds,
        answer_idle_timeout_seconds=snapshot.ordinary_idle_seconds,
    )


__all__ = [
    "COMPLEX_COURSE_PROJECT_ID",
    "FLASH_MODEL",
    "SOL_MODEL",
    "ProjectRouteSnapshot",
    "project_route_snapshot",
    "settings_for_project_route",
]
