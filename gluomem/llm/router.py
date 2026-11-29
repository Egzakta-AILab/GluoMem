"""LMRouter: config- and registry-driven ``dspy.LM`` construction."""

from __future__ import annotations

import os
import threading
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import dspy

from gluomem.config.registry import ModelRegistry
from gluomem.llm.structured_adapter import make_adapter as _make_adapter

if TYPE_CHECKING:
    from collections.abc import Iterator

    from gluomem.config.app_config import AppConfig, DspyTaskConfig, ModelEntry

_cache_lock = threading.Lock()
_cache_configured = False
_last_cache_config: tuple[bool, bool, str | None] | None = None


def _ensure_cache(cfg: AppConfig) -> None:
    """Configure the dspy cache whenever the effective cache settings change."""
    global _cache_configured, _last_cache_config
    cache_dir = str(Path(cfg.dspy.cache.dir).expanduser())
    desired: tuple[bool, bool, str | None] = (cfg.dspy.cache.disk, False, cache_dir)
    with _cache_lock:
        if _cache_configured and _last_cache_config == desired:
            return
        dspy.configure_cache(
            enable_disk_cache=desired[0],
            enable_memory_cache=desired[1],
            disk_cache_dir=desired[2],
        )
        _last_cache_config = desired
        _cache_configured = True


class LMRouter:
    """Per-task LM resolution and context binding."""

    def __init__(self, cfg: AppConfig, registry: ModelRegistry | None = None) -> None:
        self._cfg = cfg
        self._registry = registry if registry is not None else ModelRegistry(cfg)
        self._adapter = _make_adapter(
            cfg.dspy.adapter,
            canonicalize=cfg.dspy.canonicalize,
            schema_mode=cfg.dspy.schema_mode,
            schema_strict=cfg.dspy.schema_strict,
            validation_retries=cfg.dspy.validation_retries,
        )
        self._task_lms: dict[str, dspy.LM] = {}
        self._task_lm_lock = threading.Lock()
        _ensure_cache(cfg)

    def _task_cfg(self, task: str) -> DspyTaskConfig:
        try:
            return self._cfg.dspy.tasks[task]
        except KeyError as exc:
            known = ", ".join(sorted(self._cfg.dspy.tasks)) or "(none)"
            raise KeyError(f"unknown dspy task '{task}'; configured tasks: {known}") from exc

    def _build_lm(
        self,
        entry: ModelEntry,
        *,
        temperature: float | None,
        max_tokens: int | None,
        timeout: float | None = None,
    ) -> dspy.LM:
        kwargs: dict[str, Any] = dict(entry.extra)
        # The extraction policy owns retries, including when a model has legacy overrides.
        kwargs["num_retries"] = 0
        kwargs["extra_body"] = self._reasoning_extra_body(entry)
        if not kwargs["extra_body"]:
            del kwargs["extra_body"]
        if entry.api_base is not None:
            kwargs["api_base"] = entry.api_base
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if timeout is not None:
            kwargs["timeout"] = timeout
        elif "timeout" not in kwargs and self._cfg.dspy.timeout_seconds is not None:
            kwargs["timeout"] = self._cfg.dspy.timeout_seconds
        api_key = os.environ.get(entry.api_key_env or "", "")
        try:
            return dspy.LM(
                entry.provider_model,
                api_key=api_key,
                cache=self._cfg.dspy.cache.disk,
                **kwargs,
            )
        except dspy.utils.exceptions.LMConfigurationError:
            reasoning = (kwargs.get("extra_body") or {}).get("reasoning") or {}
            if reasoning.get("enabled") is not False:
                raise
            clean_kwargs = {
                k: v for k, v in kwargs.items() if k not in ("temperature", "max_tokens")
            }
            lm = dspy.LM(
                entry.provider_model,
                api_key=api_key,
                cache=self._cfg.dspy.cache.disk,
                **clean_kwargs,
            )
            if temperature is not None:
                lm.kwargs["temperature"] = temperature
            if max_tokens is not None:
                lm.kwargs["max_tokens"] = max_tokens
            return lm

    def _reasoning_extra_body(self, entry: ModelEntry) -> dict[str, Any]:
        extra_body: dict[str, Any] = dict(entry.extra.get("extra_body") or {})
        policy = self._cfg.dspy.reasoning_enabled
        if entry.provider == "openrouter" and policy is not None and "reasoning" not in extra_body:
            extra_body["reasoning"] = {"enabled": policy}
        return extra_body

    def lm_for(self, task: str) -> dspy.LM:
        """Return the cached ``dspy.LM`` for a configured task."""
        tc = self._task_cfg(task)
        with self._task_lm_lock:
            cached = self._task_lms.get(task)
            if cached is not None:
                return cached
            entry = self._registry.resolve(tc.model or self._cfg.dspy.model)
            lm = self._build_lm(
                entry,
                temperature=tc.temperature,
                max_tokens=tc.max_tokens,
                timeout=tc.timeout_seconds,
            )
            self._task_lms[task] = lm
            return lm

    def lm_for_model(
        self,
        name: str,
        *,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: float | None = None,
    ) -> dspy.LM:
        """Return a ``dspy.LM`` for a registry model name."""
        entry = self._registry.resolve(name)
        return self._build_lm(
            entry,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
        )

    def assert_api_key(self, model_name: str) -> None:
        """Fail loudly when the model's ``api_key_env`` is missing or empty."""
        entry = self._registry.resolve(model_name)
        env = entry.api_key_env
        if env and not os.environ.get(env):
            raise RuntimeError(
                f"model '{model_name}' ({entry.provider_model}) needs the "
                f"{env} environment variable (missing or empty); export it "
                f"to run live"
            )

    @contextmanager
    def bind(self, task: str) -> Iterator[None]:
        """Bind the task's LM, adapter, and usage tracking for the duration."""
        self.assert_api_key(self._task_cfg(task).model or self._cfg.dspy.model)
        with dspy.context(
            lm=self.lm_for(task),
            adapter=self._adapter,
            track_usage=self._cfg.dspy.track_usage,
        ):
            yield
