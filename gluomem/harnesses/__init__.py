"""Universal Agentic Harness Layer (MemoryToolPack and Hook adapters)."""

from gluomem.harnesses.hooks import (
    handle_capture_hook,
    handle_post_compact_hook,
    handle_pre_compact_hook,
    handle_recall_hook,
    handle_session_start_hook,
    run_hook_cli,
)
from gluomem.harnesses.tools import MemoryClientProtocol, MemoryToolPack

__all__ = [
    "MemoryClientProtocol",
    "MemoryToolPack",
    "handle_capture_hook",
    "handle_post_compact_hook",
    "handle_pre_compact_hook",
    "handle_recall_hook",
    "handle_session_start_hook",
    "run_hook_cli",
]
