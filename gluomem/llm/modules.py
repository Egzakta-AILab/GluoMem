"""gluomem.llm.modules — config→module mapping + the dspy-backed ``Extractors``.

THE ONLY package whose import pulls dspy transitively is this module tree
(router/signatures/modules/judge/bootstrap/optimize). Never import it at
module top level outside ``gluomem/llm/``; go through
``gluomem.llm.make_extractors`` instead.

Module mapping (config ``dspy.tasks.<task>.module``): ``predict`` →
``dspy.Predict``, ``cot`` → ``dspy.ChainOfThought``; a task with
``refine: {enabled: true, N: k}`` is wrapped in ``dspy.Refine`` for
output-validity retries.

Refine notes (dspy 3.x behaviour):

- the reward fn runs only AFTER the adapter successfully parsed the typed
  output — returning 1.0 with ``threshold=1.0`` therefore means "first valid
  parse wins" and the OfferFeedback LLM path never triggers;
- upstream ``dspy.Refine.forward`` unconditionally copies the active LM at
  ``temperature=1.0`` on every attempt; ``_BoundedRefine`` subclasses
  ``dspy.Refine`` to keep attempt 0 at the configured task temperature and cap
  retry temperatures to a bounded value (default ``0.3``) without breaking the
  DSPy 3.x ``dspy.Refine`` API;
- ``Refine`` MUTATES ``self.fail_count`` across calls and returns ``None``
  when every attempt failed — so the wrapper is constructed per invocation
  and a ``None`` prediction becomes ``ExtractionError``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import dspy

from gluomem.llm import make_extractors
from gluomem.llm.bootstrap import load_or_build
from gluomem.llm.outputs import (
    CognifyResult,
    ConsolidationDecision,
    ContradictionVerdict,
    ExtractedClaimSpec,
    ExtractedEvent,
    ExtractedFact,
    ExtractionError,
    ExtractionLengthError,
    StoredCandidate,
)
from gluomem.llm.retry import run_with_retry
from gluomem.llm.router import LMRouter
from gluomem.llm.signatures import TASK_SIGNATURES

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    from gluomem.config.app_config import AppConfig, DspyTaskConfig


def _parse_validity_reward(args: dict, pred: dspy.Prediction) -> float:  # noqa: ARG001
    """Reaching this fn means the adapter parsed the typed output — valid."""
    return 1.0


def build_module(task: str, cfg: AppConfig) -> dspy.Module:
    """Build the (unwrapped) dspy module for ``task`` from config."""
    try:
        signature = TASK_SIGNATURES[task]
    except KeyError as exc:
        known = ", ".join(sorted(TASK_SIGNATURES))
        raise KeyError(f"unknown dspy task '{task}'; known: {known}") from exc
    if task == "cognify" and cfg.kg.entity_type_prompt_enum:
        from gluomem.llm.signatures import make_cognify_signature

        signature = make_cognify_signature(cfg.kg.entity_type_allowlist)
    tc = cfg.dspy.tasks[task]
    if tc.module == "predict":
        return dspy.Predict(signature)
    if tc.module == "cot":
        return dspy.ChainOfThought(signature)
    raise ValueError(f"dspy.tasks.{task}.module '{tc.module}' invalid; expected 'predict' or 'cot'")


_DEFAULT_REFINE_MAX_TEMPERATURE = 0.3


class _TempGuardedLM:
    """Per-invocation LM proxy that bounds temperatures passed to ``LM.copy``."""

    def __init__(
        self,
        lm: Any,
        *,
        base_temperature: float | None,
        max_temperature: float,
    ) -> None:
        self._lm = lm
        self._base_temperature = base_temperature
        self._max_temperature = max_temperature
        self._attempt = 0

    def __getattr__(self, name: str) -> Any:
        return getattr(self._lm, name)

    def copy(self, **copy_kwargs: Any) -> Any:
        if "temperature" in copy_kwargs:
            if self._attempt == 0 and self._base_temperature is not None:
                copy_kwargs["temperature"] = self._base_temperature
            else:
                cap = (
                    max(self._base_temperature, self._max_temperature)
                    if self._base_temperature is not None
                    else self._max_temperature
                )
                copy_kwargs["temperature"] = min(float(copy_kwargs["temperature"]), cap)
        self._attempt += 1
        return self._lm.copy(**copy_kwargs)


class _BoundedRefine(dspy.Refine):
    """``dspy.Refine`` subclass that preserves deterministic/low-temperature safety."""

    def __init__(
        self,
        *,
        module: dspy.Module,
        N: int,
        reward_fn: Any,
        threshold: float,
        fail_count: int | None = None,
        base_temperature: float | None = None,
        max_temperature: float = _DEFAULT_REFINE_MAX_TEMPERATURE,
    ) -> None:
        super().__init__(
            module=module,
            N=N,
            reward_fn=reward_fn,
            threshold=threshold,
            fail_count=fail_count,
        )
        self._base_temperature = base_temperature
        self._max_temperature = max_temperature

    def forward(self, **kwargs: Any) -> Any:
        module_lm = self.module.get_lm()
        lm = module_lm or dspy.settings.lm
        if lm is None:
            return super().forward(**kwargs)
        base_temp = (
            self._base_temperature
            if self._base_temperature is not None
            else (lm.kwargs.get("temperature") if hasattr(lm, "kwargs") else None)
        )
        guarded = _TempGuardedLM(
            lm,
            base_temperature=base_temp,
            max_temperature=self._max_temperature,
        )
        original_module = self.module
        if module_lm is not None:
            cloned = original_module.deepcopy()
            cloned.set_lm(None)
            self.module = cloned
        try:
            with dspy.context(lm=guarded):
                return super().forward(**kwargs)
        finally:
            self.module = original_module


def _refine_wrap(module: dspy.Module, tc: DspyTaskConfig) -> dspy.Module:
    """Per-invocation Refine wrapper (Refine mutates fail_count across calls)."""
    refine = tc.refine or {}
    if not refine.get("enabled", False):
        return module
    n = int(refine.get("N", 1))
    max_temp = float(refine.get("max_temperature", _DEFAULT_REFINE_MAX_TEMPERATURE))
    return _BoundedRefine(
        module=module,
        N=n,
        reward_fn=_parse_validity_reward,
        threshold=1.0,
        fail_count=n,
        base_temperature=tc.temperature,
        max_temperature=max_temp,
    )


class DspyExtractors:
    """dspy-backed ``Extractors`` (fact/event/profile/cognify/contradiction).

    Profile extraction deliberately reuses the ``fact_extraction`` task over
    per-speaker text (the canonical config surface has four tasks; profile is
    a lane, not a separate signature).
    """

    def __init__(self, cfg: AppConfig, *, router: LMRouter | None = None) -> None:
        from gluomem.llm.concurrency import ConcurrencyGate
        from gluomem.llm.usage import UsageAccumulator

        self._cfg = cfg.model_copy(deep=True)
        self._router = router if router is not None else LMRouter(self._cfg)
        self._modules: dict[str, dspy.Module] = {}
        for task in self._cfg.dspy.output_field_limits:
            if task not in TASK_SIGNATURES or task not in self._cfg.dspy.tasks:
                raise ValueError("unknown output_field_limits task")
            self._modules[task] = load_or_build(task, self._cfg)
        # Token accounting across every extraction call (thread-safe; the
        # write path fans out). Consumers read .usage.snapshot().
        self.usage = UsageAccumulator()
        # Process-wide throttle: however many threads the batch/session pools
        # spawn, at most max_concurrent_llm extraction calls hit the API at once.
        self._llm_gate = ConcurrencyGate(cfg.write.max_concurrent_llm)

    def _module(self, task: str) -> dspy.Module:
        if task not in self._modules:
            self._modules[task] = load_or_build(task, self._cfg)
        return _refine_wrap(self._modules[task], self._cfg.dspy.tasks[task])

    def _run(self, task: str, **inputs: Any) -> dspy.Prediction:
        if self._cfg.dspy.retry.max_attempts > 1 and dspy.settings.send_stream is not None:
            raise ExtractionError("transient retries require non-streaming extraction")
        module = self._module(task)

        def execute() -> dspy.Prediction:
            with self._llm_gate, self._router.bind(task):
                pred = module(**inputs)
            if pred is None:
                raise ExtractionError("extraction produced no valid output")
            return pred

        try:
            pred = run_with_retry(execute, task=task, policy=self._cfg.dspy.retry)
        except ExtractionLengthError as exc:
            if self._cfg.dspy.track_usage:
                self.usage.add(exc.usage)
            raise
        except Exception as exc:
            raise ExtractionError("structured extraction failed") from exc
        if self._cfg.dspy.track_usage:
            self.usage.add(pred.get_lm_usage())
        return pred

    # --- Extractors protocol -------------------------------------------------

    def extract_facts(self, text: str) -> list[ExtractedFact]:
        pred = self._run("fact_extraction", text=text)
        return list(pred.facts)

    def extract_events(self, source_text: str, reference_date: datetime) -> list[ExtractedEvent]:
        pred = self._run(
            "event_extraction",
            source_text=source_text,
            reference_date=reference_date,
        )
        return list(pred.events)

    def extract_profile(self, text: str, *, speaker: str) -> list[ExtractedFact]:
        pred = self._run(
            "fact_extraction",
            text=f"Speaker {speaker} said:\n{text}",
        )
        return list(pred.facts)

    def cognify(self, text: str) -> CognifyResult:
        pred = self._run("cognify", text=text)
        return CognifyResult(entities=list(pred.entities), relations=list(pred.relations))

    def check_contradiction(
        self, new_statement: str, stored_statement: str
    ) -> ContradictionVerdict:
        pred = self._run(
            "contradiction",
            new_statement=new_statement,
            stored_statement=stored_statement,
        )
        return pred.verdict

    def extract_event_claims(
        self, source_text: str, *, reference_date: datetime | None = None
    ) -> list[ExtractedClaimSpec]:
        pred = self._run(
            "event_claims",
            source_text=source_text,
            reference_date=reference_date.isoformat() if reference_date is not None else "",
        )
        return list(pred.claims)

    def consolidate_claim(
        self, new_claim: str, candidates: Sequence[StoredCandidate]
    ) -> ConsolidationDecision:
        if not candidates:
            return ConsolidationDecision(action="ADD")
        pred = self._run(
            "consolidate",
            new_claim=new_claim,
            candidates=list(candidates),
        )
        return pred.decision


__all__ = ["DspyExtractors", "build_module", "make_extractors"]
