"""Test isolation used in the public source export."""

from pathlib import Path
from uuid import uuid4

import pytest

from interview_assistant.paths import RUNTIME_ROOT_ENV
from maintenance.light_test_context import light_context_from_environment


def pytest_configure(config):
    context = light_context_from_environment()
    if context is None:
        raise pytest.UsageError("Run the offline checks with python -B -m maintenance.public_checks")
    base = Path(config.option.basetemp or context.temp_root / "pytest").resolve()
    if not base.is_relative_to(context.temp_root.resolve()):
        raise pytest.UsageError("pytest basetemp must belong to the isolated offline run")
    config.option.basetemp = str(base)
    config._public_runtime_parent = context.runtime_parent


def pytest_sessionstart(session):
    import interview_assistant

    expected = Path(__file__).resolve().parents[1] / "src/interview_assistant"
    if Path(interview_assistant.__file__).resolve().parent != expected:
        raise pytest.UsageError("Loaded production source from outside the public checkout")


@pytest.fixture(autouse=True)
def isolated_runtime(monkeypatch, request):
    root = request.config._public_runtime_parent / uuid4().hex
    root.mkdir()
    monkeypatch.setenv(RUNTIME_ROOT_ENV, str(root))
