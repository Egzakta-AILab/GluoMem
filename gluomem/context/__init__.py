"""Phase 2 context architecture: L0/L1/L2 compiler, working memory, procedures, and DREAM_AUDIT."""

from __future__ import annotations

from gluomem.context.compiler import (
    CompiledContext,
    ExpandedSourceResult,
    compile_session_context,
    estimate_tokens,
    expand_memory_source,
)
from gluomem.context.dream_audit import (
    DreamAuditReport,
    run_dream_audit,
    verify_fact_recovery,
)
from gluomem.context.procedures import (
    ExecutionReceipt,
    ProcedureRecord,
    VerificationStatus,
    get_procedure,
    list_procedures,
    record_procedure,
    record_procedure_execution,
)
from gluomem.context.working_memory import (
    ArchiveWorkingStateResult,
    WorkingMemoryState,
    WorkingStatus,
    archive_working_state,
    build_post_compact_reinjection,
    get_working_state,
    record_pre_compact,
    upsert_working_state,
)

__all__ = [
    "ArchiveWorkingStateResult",
    "CompiledContext",
    "DreamAuditReport",
    "ExecutionReceipt",
    "ExpandedSourceResult",
    "ProcedureRecord",
    "VerificationStatus",
    "WorkingMemoryState",
    "WorkingStatus",
    "archive_working_state",
    "build_post_compact_reinjection",
    "compile_session_context",
    "estimate_tokens",
    "expand_memory_source",
    "get_procedure",
    "get_working_state",
    "list_procedures",
    "record_pre_compact",
    "record_procedure",
    "record_procedure_execution",
    "run_dream_audit",
    "upsert_working_state",
    "verify_fact_recovery",
]
