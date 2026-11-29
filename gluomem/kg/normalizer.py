"""Config-driven alias and predicate-family normalizers for the knowledge graph."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache

from gluomem.config.app_config import KgConfig

__all__ = [
    "alias_map",
    "expand_aliases",
    "is_functional_predicate",
    "normalize",
    "predicate_family",
]


def alias_map(kg_cfg: KgConfig) -> dict[str, str]:
    """Build the lowercased ``alias -> canonical`` map from ``KgConfig.alias_groups``."""
    return _alias_map(tuple(tuple(g) for g in kg_cfg.alias_groups))


@lru_cache(maxsize=128)
def _alias_map(groups: tuple[tuple[str, ...], ...]) -> dict[str, str]:
    mapping: dict[str, str] = {}
    for group in groups:
        if not group:
            continue
        canonical = group[0].lower()
        for member in group:
            mapping[member.lower()] = canonical
    return mapping


def normalize(token: str, kg_cfg: KgConfig) -> str:
    """Lowercase ``token`` and map alias-group members to their canonical form."""
    lowered = token.lower()
    return alias_map(kg_cfg).get(lowered, lowered)


def expand_aliases(targets: Iterable[str], kg_cfg: KgConfig) -> list[str]:
    """Return ``targets`` together with any alias surface forms that normalize to them."""
    canon_set = {normalize(t, kg_cfg) for t in targets}
    if not canon_set:
        return []
    forms = set(canon_set)
    for group in kg_cfg.alias_groups:
        if not group:
            continue
        canonical = group[0].lower()
        if canonical in canon_set:
            for member in group:
                forms.add(member.lower())
    return sorted(forms)


def predicate_family(relation_type: str, kg_cfg: KgConfig) -> tuple[str, ...]:
    """Return all relation types in ``relation_type``'s predicate family (including itself)."""
    families = _family_map(tuple(tuple(g) for g in kg_cfg.predicate_families))
    return families.get(relation_type.strip().upper(), (relation_type,))


@lru_cache(maxsize=128)
def _family_map(
    groups: tuple[tuple[str, ...], ...],
) -> dict[str, tuple[str, ...]]:
    mapping: dict[str, tuple[str, ...]] = {}
    for group in groups:
        for member in group:
            mapping[member.strip().upper()] = group
    return mapping


def _norm_predicate(predicate: str) -> str:
    return "_".join(predicate.strip().lower().replace("-", "_").split())


def is_functional_predicate(relation_type: str, kg_cfg: KgConfig | None) -> bool:
    """Return True when ``relation_type`` is single-valued (functional) under ``kg_cfg``.

    When ``kg_cfg`` is ``None``, preserves legacy all-functional behavior.
    Explicit ``multi_valued_predicates`` always take precedence; otherwise any
    predicate whose normalized name (or any member of its ``predicate_families``
    group) appears in ``functional_predicates`` is treated as functional.
    """
    if kg_cfg is None:
        return True
    key = _norm_predicate(relation_type)
    if not key:
        return False
    multi_set = {_norm_predicate(p) for p in kg_cfg.multi_valued_predicates}
    if key in multi_set:
        return False
    func_set = {_norm_predicate(p) for p in kg_cfg.functional_predicates}
    family_keys = {_norm_predicate(member) for member in predicate_family(relation_type, kg_cfg)}
    return bool(family_keys & func_set)
