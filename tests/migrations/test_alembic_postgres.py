"""Offline migration and CLI contracts."""

from __future__ import annotations

import importlib
import io
import sys

import pytest

from gluomem.cli import main
from gluomem.migrations import (
    get_heads,
    get_revisions,
    make_alembic_config,
    normalize_sqlalchemy_url,
    render_migration_sql,
)


@pytest.mark.parametrize("command", ["heads", "upgrade", "downgrade"])
def test_migration_cli(command: str, capsys: pytest.CaptureFixture[str]) -> None:
    assert get_heads() == ["0007_frame_tokens"]
    assert get_revisions()[0]["down_revision"] is None
    args = ["migrate", command]
    if command != "heads":
        args += [
            "head" if command == "upgrade" else "0007_frame_tokens:base",
            "--sql",
            "--schema",
            "tenant_schema",
            "--vector-dim",
            "512",
        ]
    assert main(args) == 0
    output = capsys.readouterr().out
    if command == "heads":
        assert output.strip() == "0007_frame_tokens"
    else:
        assert output.index("CREATE SCHEMA IF NOT EXISTS tenant_schema") < output.index(
            "tenant_schema.alembic_version"
        )
        assert "SET LOCAL search_path TO tenant_schema, public" in output
        if command == "upgrade":
            assert "CREATE EXTENSION IF NOT EXISTS vector SCHEMA public" in output
            assert "VECTOR(512)" in output
            assert "idx_frames_vec_hnsw" in output
            assert "CREATE TABLE source_retractions" in output
            assert "ADD COLUMN payload_hash" in output
            assert "idx_memory_jobs_one_leased_per_scope" in output
            assert "ADD COLUMN conflicts_with" in output
            assert "ADD COLUMN message_role" in output
            assert "ADD COLUMN observed_at" in output
            assert "ADD COLUMN span_verified" in output
            assert "CREATE TABLE source_event_turns" in output
            assert "idx_event_turns_fts_gin" in output
            assert "CREATE TABLE working_memory_states" in output
            assert "idx_working_memory_scope_status" in output
            assert "CREATE TABLE procedure_metadata" in output
            assert "procedure_revision" in output
            assert "ADD COLUMN valid_from" in output
            assert "ADD COLUMN valid_to" in output
            assert "CREATE TABLE transcript_units" in output
            assert "CREATE TABLE transcript_unit_vec" in output
            assert "CREATE TABLE frame_token_vectors" in output
            assert "CREATE TABLE chunk_token_vectors" in output
            assert "idx_transcript_units_dated_fts" in output
            assert "USING gin" in output
            assert "multivec_blob BYTEA NOT NULL" in output
            assert "CREATE TABLE distilled_observations" in output
            assert "CREATE TABLE scope_profiles" in output
            assert "definition_hash" in output
            assert "idx_procedure_meta_scope_status" in output
        else:
            assert (
                "LOCK TABLE working_memory_states, procedure_metadata IN ACCESS EXCLUSIVE MODE"
                in output
            )
            assert (
                "Cannot downgrade while working memory states or procedure metadata exist" in output
            )
            assert "DROP TABLE procedure_metadata;" in output
            assert "DROP INDEX" in output and "idx_transcript_units_dated_fts" in output
            assert "DROP TABLE chunk_token_vectors;" in output
            assert "DROP TABLE frame_token_vectors;" in output
            assert "DROP TABLE working_memory_states;" in output
            assert "LOCK TABLE source_event_turns IN ACCESS EXCLUSIVE MODE" in output
            assert "Cannot downgrade while episodic outbox turns exist" in output
            assert "DROP TABLE source_event_turns;" in output
            assert "DROP TABLE memory_frames;" in output
            assert "DROP TABLE sessions;" in output


def test_v3_offline_downgrade_to_v2_is_fail_closed() -> None:
    sql = render_migration_sql(
        direction="downgrade",
        revision="0003_p0p1:7e2b094eb309",
        schema="tenant_schema",
    )
    assert "LOCK TABLE source_event_turns IN ACCESS EXCLUSIVE MODE" in sql
    assert "Cannot downgrade while episodic outbox turns exist" in sql
    assert "DROP INDEX idx_event_turns_fts_gin;" in sql
    assert "DROP TABLE source_event_turns;" in sql
    assert "DROP INDEX idx_memory_jobs_one_leased_per_scope;" in sql
    assert "DROP COLUMN payload_hash;" in sql
    assert "DROP COLUMN conflicts_with;" in sql
    assert "DROP COLUMN span_verified;" in sql


def test_v4_offline_downgrade_to_v3_is_fail_closed() -> None:
    sql = render_migration_sql(
        direction="downgrade",
        revision="0004_p2:0003_p0p1",
        schema="tenant_schema",
    )
    assert "LOCK TABLE working_memory_states, procedure_metadata IN ACCESS EXCLUSIVE MODE" in sql
    assert "Cannot downgrade while working memory states or procedure metadata exist" in sql
    assert "DROP INDEX idx_procedure_meta_scope_status;" in sql
    assert "DROP TABLE procedure_metadata;" in sql
    assert "DROP INDEX idx_working_memory_scope_status;" in sql
    assert "DROP TABLE working_memory_states;" in sql


@pytest.mark.parametrize("prefix", ["postgres", "postgresql"])
def test_normalize_sqlalchemy_url(prefix: str) -> None:
    assert normalize_sqlalchemy_url(f"{prefix}://u:p@localhost:5432/db") == (
        "postgresql+psycopg://u:p@localhost:5432/db"
    )
    with pytest.raises(ValueError, match="must not be empty"):
        normalize_sqlalchemy_url("   ")


def test_migration_config_uses_current_output_stream(monkeypatch: pytest.MonkeyPatch) -> None:
    importlib.import_module("alembic.config")
    stream = io.StringIO()
    monkeypatch.setattr(sys, "stdout", stream)
    make_alembic_config().print_stdout("Metadata checked")
    assert stream.getvalue() == "Metadata checked\n"
