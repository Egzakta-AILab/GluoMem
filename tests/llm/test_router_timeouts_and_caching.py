"""LMRouter timeout propagation, per-task caching, cache reconfig, and bounded Refine tests."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Any

import dspy
import pytest
from dspy.utils.dummies import DummyLM
from pydantic import ValidationError

from gluomem.config.app_config import AppConfig, DspyConfig, DspyTaskConfig, load_config
from gluomem.llm import router as router_module
from gluomem.llm.modules import DspyExtractors, _refine_wrap, build_module
from gluomem.llm.router import LMRouter


def test_dspy_timeout_config_defaults_validation_and_json_roundtrip() -> None:
    cfg = load_config()
    assert cfg.dspy.timeout_seconds == 120.0
    assert all(task.timeout_seconds is None for task in cfg.dspy.tasks.values())

    # JSON dump -> model_validate round-trip (IsolatedConfig compatibility).
    dumped = cfg.model_dump(mode="json")
    restored = AppConfig.model_validate(dumped)
    assert restored.dspy.timeout_seconds == 120.0
    assert restored.dspy.tasks["fact_extraction"].timeout_seconds is None

    # Int coercion (strict=False) and None (disable timeout).
    cfg_int = cfg.with_overrides(
        {"dspy.timeout_seconds": 45, "dspy.tasks.fact_extraction.timeout_seconds": 15}
    )
    assert cfg_int.dspy.timeout_seconds == 45.0
    assert cfg_int.dspy.tasks["fact_extraction"].timeout_seconds == 15.0

    cfg_none = cfg.with_overrides({"dspy.timeout_seconds": None})
    assert cfg_none.dspy.timeout_seconds is None

    for bad in (0, -1, -0.5, float("nan"), float("inf"), float("-inf")):
        with pytest.raises(ValidationError):
            DspyConfig(model="mock", timeout_seconds=bad)
        with pytest.raises(ValidationError):
            DspyTaskConfig(module="predict", timeout_seconds=bad)


def test_lm_router_passes_timeout_and_caches_per_task_lm() -> None:
    cfg = load_config().with_overrides(
        {
            "dspy.timeout_seconds": 90.0,
            "dspy.tasks.fact_extraction.timeout_seconds": 25.0,
        }
    )
    router = LMRouter(cfg)

    fact_lm = router.lm_for("fact_extraction")
    fact_lm_again = router.lm_for("fact_extraction")
    contradiction_lm = router.lm_for("contradiction")

    assert fact_lm is fact_lm_again
    assert fact_lm is not contradiction_lm
    assert fact_lm.kwargs["timeout"] == 25.0
    assert contradiction_lm.kwargs["timeout"] == 90.0

    # When both global and task timeouts are None, timeout is omitted.
    no_timeout_router = LMRouter(load_config().with_overrides({"dspy.timeout_seconds": None}))
    assert "timeout" not in no_timeout_router.lm_for("contradiction").kwargs

    # ModelEntry.extra["timeout"] is preserved when task timeout is None (RackRouter pattern).
    extra_router = LMRouter(
        load_config().with_overrides({"models.deepseek-flash.extra": {"timeout": 600}})
    )
    assert extra_router.lm_for("contradiction").kwargs["timeout"] == 600
    assert (
        LMRouter(
            load_config().with_overrides(
                {
                    "models.deepseek-flash.extra": {"timeout": 600},
                    "dspy.tasks.contradiction.timeout_seconds": 30.0,
                }
            )
        )
        .lm_for("contradiction")
        .kwargs["timeout"]
        == 30.0
    )


def test_rack_router_subclass_pattern_compatible_with_cached_lm() -> None:
    class _RackLikeRouter(LMRouter):
        def lm_for(self, task: str) -> Any:
            original = super().lm_for(task)
            options = dict(original.kwargs)
            options.pop("num_retries", None)
            options.pop("temperature", None)
            return original, options

    router = _RackLikeRouter(load_config())
    lm1, opts1 = router.lm_for("fact_extraction")
    lm2, opts2 = router.lm_for("fact_extraction")
    assert lm1 is lm2
    assert "temperature" not in opts1
    assert lm1.kwargs["temperature"] == 0.0
    assert lm1.num_retries == 0
    assert opts2["timeout"] == 120.0


def test_ensure_cache_reconfigures_only_when_effective_settings_change(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[bool, bool, str | None]] = []

    def spy_configure_cache(
        *,
        enable_disk_cache: bool,
        enable_memory_cache: bool,
        disk_cache_dir: str | None = None,
    ) -> None:
        calls.append((enable_disk_cache, enable_memory_cache, disk_cache_dir))

    monkeypatch.setattr(dspy, "configure_cache", spy_configure_cache)
    monkeypatch.setattr(router_module, "_cache_configured", False)
    monkeypatch.setattr(router_module, "_last_cache_config", None)

    dir_a = str(tmp_path / "cache-a")
    dir_b = str(tmp_path / "cache-b")

    cfg_on = load_config().with_overrides({"dspy.cache.disk": True, "dspy.cache.dir": dir_a})
    LMRouter(cfg_on)
    LMRouter(cfg_on)  # identical settings -> no redundant call
    assert calls == [(True, False, dir_a)]

    cfg_off = load_config().with_overrides({"dspy.cache.disk": False, "dspy.cache.dir": dir_a})
    LMRouter(cfg_off)
    assert calls == [(True, False, dir_a), (False, False, dir_a)]

    cfg_dir_b = load_config().with_overrides({"dspy.cache.disk": False, "dspy.cache.dir": dir_b})
    LMRouter(cfg_dir_b)
    assert calls == [(True, False, dir_a), (False, False, dir_a), (False, False, dir_b)]


def test_refine_wrap_bounds_temperature_on_first_attempt_and_retries() -> None:
    recorded_temperatures: list[float | None] = []

    class _RecordingDummyLM(DummyLM):
        def copy(self, **kwargs: Any):
            recorded_temperatures.append(kwargs.get("temperature"))
            return super().copy(**kwargs)

        def __deepcopy__(self, memo: Any):  # noqa: ARG002
            return self

    cfg = load_config().with_overrides(
        {
            "dspy.tasks.event_extraction.temperature": 0.0,
            "dspy.tasks.event_extraction.refine": {"enabled": True, "N": 2},
        }
    )
    base = build_module("event_extraction", cfg)
    wrapped = _refine_wrap(base, cfg.dspy.tasks["event_extraction"])
    assert isinstance(wrapped, dspy.Refine)

    bad = {"events": "not-a-list"}
    good = {"events": [{"text": "released v2", "event_date": None, "confidence": 1.0}]}
    # Attempt 0 consumes two responses (ChatAdapter + JSONAdapter fallback); attempt 1 gets good.
    lm = _RecordingDummyLM([bad, bad, good])

    class _FixedRouter(LMRouter):
        def assert_api_key(self, model_name: str) -> None:  # noqa: ARG002
            return

        def lm_for(self, task: str) -> Any:  # noqa: ARG002
            return lm

    extractors = DspyExtractors(cfg, router=_FixedRouter(cfg))
    events = extractors.extract_events("Released v2 today.", datetime(2026, 3, 1))
    assert len(events) == 1 and events[0].text == "released v2"
    assert recorded_temperatures == [0.0, 0.3]
