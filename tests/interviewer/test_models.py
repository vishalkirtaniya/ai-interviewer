import dataclasses  # settings copies

import pytest  # test framework

pytest.importorskip("langchain_openai")  # skip these tests if the package is not installed

from ai_interviewer import models  # code under test
from ai_interviewer.config import settings  # real settings, copied per test


def test_role_model_comes_from_the_environment(monkeypatch):  # per-role models
    monkeypatch.setenv("MODEL_PROFILER", "vendor/special:free")  # a role-specific model
    assert models.model_name_for("profiler") == "vendor/special:free"  # used for that role
    assert models.model_name_for("evaluator") == settings.DEFAULT_MODEL  # other roles fall back


def test_chat_model_points_at_openrouter(monkeypatch):  # construction only, no network call
    monkeypatch.setattr(
        models, "settings", dataclasses.replace(settings, OPENROUTER_API_KEY="test-key")
    )  # a fake key
    m = models.get_chat_model("profiler")  # build it
    assert (
        "openrouter.ai" in str(m.openai_api_base) and m.temperature == 0.0
    )  # right server, deterministic


def test_missing_key_gives_a_clear_error(monkeypatch):  # no key, no model
    monkeypatch.setattr(
        models, "settings", dataclasses.replace(settings, OPENROUTER_API_KEY="")
    )  # key removed
    with pytest.raises(RuntimeError, match="OPENROUTER_API_KEY"):  # clear message
        models.get_chat_model("profiler")  # should fail before any network call
