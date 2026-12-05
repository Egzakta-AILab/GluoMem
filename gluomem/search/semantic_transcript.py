"""Verified, local semantic and lexical ranking of admitted transcript passages."""

from __future__ import annotations

import hashlib
from collections import Counter, OrderedDict, defaultdict
from pathlib import Path
from threading import RLock
from typing import TYPE_CHECKING, Any

import numpy as np

from gluomem.embedding.providers import MockEmbedder
from gluomem.search.sources import load_transcript_sources
from gluomem.search.transcript import (
    _STOP,
    _TURN,
    _WORDS,
    _bm25,
    _projection_segments,
    _validate_request,
)
from gluomem.search.transcript_index import _read_snapshot
from gluomem.storage.scope import MemoryScope
from gluomem.timeutil import now_utc_iso

if TYPE_CHECKING:
    from gluomem.storage.backend import DatabaseBackend

_ADJACENT_WEIGHT = 0.4
MAX_SEMANTIC_UNITS = 4096


class LocalTranscriptEncoder:
    """Load a text-embedding transformer from an existing local snapshot only."""

    def __init__(
        self,
        snapshot: Path | str,
        *,
        query_prefix: str,
        document_prefix: str,
        device: str = "cpu",
        dtype: str = "float32",
        batch_size: int = 16,
        max_length: int = 1024,
        allow_remote_code: bool = False,
        truncate: bool = False,
    ) -> None:
        self._snapshot = Path(snapshot).expanduser().resolve()
        if not (self._snapshot / "config.json").is_file():
            raise ValueError(
                "A local text-embedding model snapshot containing config.json is required"
            )
        if dtype not in {"float32", "bfloat16"} or not 1 <= batch_size <= 128 or max_length < 1:
            raise ValueError("Unsupported transcript embedding precision or batch limit")
        self._query_prefix = query_prefix
        self._document_prefix = document_prefix
        self._device = device
        self._dtype = dtype
        self._batch_size = batch_size
        self._max_length = max_length
        self._allow_remote_code = bool(allow_remote_code)
        self._truncate = bool(truncate)
        self._model: Any = None
        self._tokenizer: Any = None
        self._lock = RLock()

    def load(self) -> None:
        """Load the configured model and tokenizer without remote access."""
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import AutoConfig, AutoModel, AutoTokenizer

            options = {"local_files_only": True, "trust_remote_code": self._allow_remote_code}
            config = AutoConfig.from_pretrained(self._snapshot, **options)
            # Some text encoders advertise optional audio and vision towers.
            for name in ("vision_config", "audio_config"):
                if hasattr(config, name):
                    setattr(config, name, None)
            tokenizer = AutoTokenizer.from_pretrained(self._snapshot, **options)
            model = AutoModel.from_pretrained(
                self._snapshot, config=config, dtype=getattr(torch, self._dtype), **options
            )
            self._model, self._tokenizer = model.eval().to(self._device), tokenizer

    def embed(self, text: str) -> np.ndarray:
        return self.embed_batch([text])[0]

    def embed_query(self, text: str) -> np.ndarray:
        return self._encode([text], self._query_prefix)[0]

    def embed_batch(self, texts: list[str]) -> list[np.ndarray]:
        return self._encode(texts, self._document_prefix)

    def _encode(self, texts: list[str], prefix: str) -> list[np.ndarray]:
        if not texts:
            return []
        self.load()
        import torch

        order = sorted(range(len(texts)), key=lambda index: len(texts[index]))
        output: dict[int, np.ndarray] = {}
        with self._lock, torch.inference_mode():
            for offset in range(0, len(order), self._batch_size):
                indices = order[offset : offset + self._batch_size]
                batch = self._tokenizer(
                    [prefix + texts[i] for i in indices],
                    padding=True,
                    truncation=self._truncate,
                    max_length=self._max_length if self._truncate else None,
                    return_tensors="pt",
                )
                if not self._truncate and batch["input_ids"].shape[1] > self._max_length:
                    raise ValueError("Transcript encoder input exceeds its token limit")
                batch = batch.to(self._device)
                mask = batch["attention_mask"]
                states = self._model(**batch).last_hidden_state.float()
                pooled = (states * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=1, keepdim=True)
                matrix = torch.nn.functional.normalize(pooled).cpu().numpy()
                output.update(zip(indices, matrix, strict=True))
        return [output[index] for index in range(len(texts))]


def _unit_vectors(vectors: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(vectors, axis=-1, keepdims=True)
    if not np.isfinite(norms).all():
        raise ValueError("Non-finite values in transcript embedding")
    if np.allclose(norms, 1, rtol=0, atol=1e-4):
        return vectors
    return vectors / np.where(norms > 0, norms, 1)


def _digest_units(units: list[str]) -> bytes:
    digest = hashlib.sha256()
    for unit in units:
        encoded = unit.encode()
        digest.update(len(encoded).to_bytes(4, "little"))
        digest.update(encoded)
    return digest.digest()


def _lexical(query: str, units: list[str]) -> np.ndarray:
    words = set(_WORDS.findall(query.casefold()))
    terms = words - _STOP or words
    postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
    lengths = []
    for index, unit in enumerate(units):
        counts = Counter(_WORDS.findall(unit.casefold()))
        lengths.append(counts.total())
        for term in terms & counts.keys():
            postings[term].append((index, counts[term]))
    lex = np.zeros(len(units), dtype=np.float64)
    for index, score in _bm25(lengths, postings).items():
        lex[index] = score
    maximum = float(lex.max())
    return lex / maximum if maximum else lex


def _units_and_neighbors(segments: tuple[tuple[str, ...], ...]) -> tuple[list[str], np.ndarray]:
    units, session_keys = [], []
    for index, segment in enumerate(segments):
        date = None
        for unit in segment:
            if _TURN.match(unit):
                date = unit[1:11]
            units.append(unit)
            session_keys.append((index, date))
    neighbors = np.array(
        [left == right for left, right in zip(session_keys[:-1], session_keys[1:], strict=True)],
        dtype=bool,
    )
    return units, neighbors


def _packet(
    units: list[str], neighbors: np.ndarray, lexical: np.ndarray, dense: np.ndarray, max_bytes: int
) -> str:
    weight = 0.9 if max_bytes <= 2048 else 0.65
    scores = weight * np.maximum(0, dense) + (1 - weight) * lexical
    adjusted = scores.copy()
    adjusted[1:] += _ADJACENT_WEIGHT * scores[:-1] * neighbors
    adjusted[:-1] += _ADJACENT_WEIGHT * scores[1:] * neighbors
    selected = []
    for raw_index in np.argsort(-adjusted, kind="stable"):
        index = int(raw_index)
        if adjusted[index] <= 0:
            break
        size = len(units[index].encode()) + 1
        if size <= max_bytes:
            selected.append(index)
            max_bytes -= size
    return "".join(f"{units[i]}\n" for i in sorted(selected))


class SemanticTranscriptSearch:
    """Reuse document embeddings only after verified source projection is loaded."""

    def __init__(self, encoder: LocalTranscriptEncoder | MockEmbedder, *, cache_size: int = 2):
        if not isinstance(encoder, (LocalTranscriptEncoder, MockEmbedder)):
            raise TypeError("Semantic transcript search requires an explicitly local encoder")
        if type(cache_size) is not int or not 1 <= cache_size <= 8:
            raise ValueError("Cache size must be between 1 and 8 projections")
        self._encoder = encoder
        self._cache_size = cache_size
        self._cache: OrderedDict[tuple, tuple[bytes, np.ndarray]] = OrderedDict()
        self._hits = self._builds = 0
        self._lock = RLock()

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def cache_info(self) -> dict[str, int]:
        with self._lock:
            return {"hits": self._hits, "builds": self._builds, "projections": len(self._cache)}

    def _documents(self, key: tuple, units: list[str]) -> np.ndarray:
        digest = _digest_units(units)
        with self._lock:
            previous = self._cache.pop(key, None)
            if previous is not None and previous[0] == digest:
                vectors = previous[1]
                self._hits += 1
            else:
                vectors = _unit_vectors(
                    np.asarray(self._encoder.embed_batch(units), dtype=np.float32)
                )
                if vectors.ndim != 2 or vectors.shape[0] != len(units):
                    raise ValueError("Invalid document embeddings for transcript projection")
                self._builds += 1
            self._cache[key] = digest, vectors
            if len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
            return vectors

    def recall(
        self,
        backend: DatabaseBackend,
        query: str,
        event_rows: tuple[int, ...],
        *,
        scope: MemoryScope,
        join_pages: bool,
        max_bytes: int,
    ) -> str:
        _validate_request(event_rows, max_bytes)
        if backend.dialect != "sqlite" or not isinstance(scope, MemoryScope):
            raise ValueError(
                "Semantic transcript recall requires embedded SQLite and a MemoryScope"
            )
        if not max_bytes or not event_rows or not query.strip():
            return ""
        cache_key = (id(backend), scope, event_rows, join_pages)
        with _read_snapshot(backend):
            evidence = load_transcript_sources(
                backend, event_rows, scope=scope, now_key=now_utc_iso(), complete=join_pages
            )
            segments = tuple(_projection_segments(event_rows, evidence, join_pages=join_pages))
        units, neighbors = _units_and_neighbors(segments)
        if not units:
            with self._lock:
                self._cache.pop(cache_key, None)
            return ""
        if len(units) > MAX_SEMANTIC_UNITS:
            raise ValueError(f"Semantic transcript projection exceeds {MAX_SEMANTIC_UNITS:,} units")
        docs = self._documents(cache_key, units)
        vector = _unit_vectors(np.asarray(self._encoder.embed_query(query), dtype=np.float32))
        if vector.shape != (docs.shape[1],):
            raise ValueError("Query and document transcript embeddings have different dimensions")
        return _packet(units, neighbors, _lexical(query, units), docs @ vector, max_bytes)
