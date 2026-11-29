"""Phase 0 / Phase 1 hardening: job payload_hash, conflicts_with, provenance metadata, episodic outbox."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision = "0003_p0p1"
down_revision = "7e2b094eb309"
branch_labels = None
depends_on = None

_NOW = sa.text("to_char(now() AT TIME ZONE 'UTC', 'YYYY-MM-DD\"T\"HH24:MI:SS')")


def upgrade() -> None:
    """Apply Phase 0 and Phase 1 schema hardening."""
    op.add_column(
        "memory_jobs",
        sa.Column("payload_hash", sa.Text(), server_default="", nullable=False),
    )
    op.create_index(
        "idx_memory_jobs_one_leased_per_scope",
        "memory_jobs",
        ["tenant_id", "principal_id", "namespace"],
        unique=True,
        postgresql_where=sa.text("status = 'leased'"),
    )
    op.add_column(
        "memory_frames",
        sa.Column("conflicts_with", sa.BigInteger(), nullable=True),
    )
    op.create_foreign_key(
        "fk_memory_frames_conflicts_with",
        "memory_frames",
        "memory_frames",
        ["conflicts_with"],
        ["id"],
        ondelete="SET NULL",
    )
    op.add_column(
        "memory_provenance",
        sa.Column("message_role", sa.Text(), nullable=True),
    )
    op.add_column(
        "memory_provenance",
        sa.Column("observed_at", sa.Text(), nullable=True),
    )
    op.add_column(
        "memory_provenance",
        sa.Column("span_verified", sa.Integer(), server_default="0", nullable=False),
    )
    op.create_table(
        "source_event_turns",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("tenant_id", sa.Text(), server_default="local", nullable=False),
        sa.Column("principal_id", sa.Text(), server_default="default", nullable=False),
        sa.Column("namespace", sa.Text(), server_default="personal", nullable=False),
        sa.Column("source_event_id", sa.BigInteger(), nullable=False),
        sa.Column("event_id", sa.Text(), nullable=False),
        sa.Column("revision", sa.Integer(), server_default="1", nullable=False),
        sa.Column("source_ref", sa.Text(), nullable=False),
        sa.Column("turn_index", sa.Integer(), server_default="0", nullable=False),
        sa.Column("message_id", sa.Text(), nullable=True),
        sa.Column("role", sa.Text(), server_default="user", nullable=False),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("folded_content", sa.Text(), server_default="", nullable=False),
        sa.Column("observed_at", sa.Text(), nullable=True),
        sa.Column("consolidated", sa.Integer(), server_default="0", nullable=False),
        sa.Column("created_at", sa.Text(), server_default=_NOW, nullable=False),
        sa.Column(
            "tsv",
            postgresql.TSVECTOR(),
            sa.Computed(
                "to_tsvector('simple', coalesce(folded_content, '')) "
                "|| to_tsvector('english', coalesce(content, ''))",
                persisted=True,
            ),
            nullable=True,
        ),
        sa.ForeignKeyConstraint(["source_event_id"], ["source_events.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("source_event_id", "turn_index"),
    )
    op.create_index(
        "idx_event_turns_scope_status",
        "source_event_turns",
        ["tenant_id", "principal_id", "namespace", "consolidated"],
        unique=False,
    )
    op.create_index(
        "idx_event_turns_scope_ref",
        "source_event_turns",
        ["tenant_id", "principal_id", "namespace", "source_ref"],
        unique=False,
    )
    op.create_index(
        "idx_event_turns_fts_gin",
        "source_event_turns",
        ["tsv"],
        unique=False,
        postgresql_using="gin",
    )


def downgrade() -> None:
    """Fail closed if episodic outbox turns exist, then revert v3 hardening."""
    op.execute("LOCK TABLE source_event_turns IN ACCESS EXCLUSIVE MODE")
    op.execute(
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM source_event_turns) THEN "
        "RAISE EXCEPTION 'Cannot downgrade while episodic outbox turns exist'; "
        "END IF; END $$"
    )
    op.drop_index(
        "idx_event_turns_fts_gin", table_name="source_event_turns", postgresql_using="gin"
    )
    op.drop_index("idx_event_turns_scope_ref", table_name="source_event_turns")
    op.drop_index("idx_event_turns_scope_status", table_name="source_event_turns")
    op.drop_table("source_event_turns")
    op.drop_column("memory_provenance", "span_verified")
    op.drop_column("memory_provenance", "observed_at")
    op.drop_column("memory_provenance", "message_role")
    op.drop_constraint("fk_memory_frames_conflicts_with", "memory_frames", type_="foreignkey")
    op.drop_column("memory_frames", "conflicts_with")
    op.drop_index("idx_memory_jobs_one_leased_per_scope", table_name="memory_jobs")
    op.drop_column("memory_jobs", "payload_hash")
