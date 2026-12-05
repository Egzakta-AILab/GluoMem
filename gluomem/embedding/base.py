"""Structural-typing protocol for text embedders."""

from __future__ import annotations

from typing import Protocol, runtime_checkable

import numpy as np

from gluomem.storage.backend import assert_dim

__all__ = ["Embedder", "FrameTokenEncoder", "QueryTokenEncoder", "assert_dim", "embed_query_text"]


@runtime_checkable
class Embedder(Protocol):
    """Turn text into a fixed-dimension ``float32`` vector."""

    @property
    def dim(self) -> int: ...

    def embed(self, text: str) -> np.ndarray: ...

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]: ...


@runtime_checkable
class FrameTokenEncoder(Protocol):
    def encode_for_frame(self, text: str) -> tuple[np.ndarray, bytes | None]: ...


@runtime_checkable
class QueryTokenEncoder(Protocol):
    def encode_for_search(self, text: str) -> tuple[np.ndarray, np.ndarray]: ...


def embed_query_text(embedder: Embedder, text: str) -> np.ndarray:
    """Embed a search query using ``embedder.embed_query`` when available."""
    fn = getattr(embedder, "embed_query", None)
    if callable(fn):
        return fn(text)  # type: ignore[no-any-return]
    return embedder.embed(text)
