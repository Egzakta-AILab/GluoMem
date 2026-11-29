"""Phase 2: scoped working memory states and verified procedural metadata."""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

revision = "0004_p2"
down_revision = "0003_p0p1"
branch_labels = None
depends_on = None

_NOW = sa.text("to_char(now() AT TIME ZONE 'UTC', 'YYYY-MM-DD\"T\"HH24:MI:SS')")


def upgrade() -> None:
    """Create working_memory_states and procedure_metadata tables."""
    op.create_table(
        "working_memory_states",
        sa.Column("id", sa.BigInteger(), nullable=False),
        sa.Column("tenant_id", sa.Text(), server_default="local", nullable=False),
        sa.Column("principal_id", sa.Text(), server_default="default", nullable=False),
        sa.Column("namespace", sa.Text(), server_default="personal", nullable=False),
        sa.Column("session_key", sa.Text(), server_default="default", nullable=False),
        sa.Column("project_id", sa.Text(), nullable=True),
        sa.Column("status", sa.Text(), server_default="active", nullable=False),
        sa.Column("goal", sa.Text(), server_default="", nullable=False),
        sa.Column("plan_markdown", sa.Text(), server_default="", nullable=False),
        sa.Column("constraints_json", sa.Text(), server_default="[]", nullable=False),
        sa.Column("todos_json", sa.Text(), server_default="[]", nullable=False),
        sa.Column("blockers_json", sa.Text(), server_default="[]", nullable=False),
        sa.Column("handoff_notes", sa.Text(), server_default="", nullable=False),
        sa.Column("compaction_count", sa.Integer(), server_default="0", nullable=False),
        sa.Column("created_at", sa.Text(), server_default=_NOW, nullable=False),
        sa.Column("updated_at", sa.Text(), server_default=_NOW, nullable=False),
        sa.CheckConstraint("status IN ('active','archived')"),
        sa.PrimaryKeyConstraint("id"),
        sa.UniqueConstraint("tenant_id", "principal_id", "namespace", "session_key"),
    )
    op.create_index(
        "idx_working_memory_scope_status",
        "working_memory_states",
        ["tenant_id", "principal_id", "namespace", "status"],
        unique=False,
    )
    op.create_table(
        "procedure_metadata",
        sa.Column("frame_id", sa.BigInteger(), autoincrement=False, nullable=False),
        sa.Column("tenant_id", sa.Text(), server_default="local", nullable=False),
        sa.Column("principal_id", sa.Text(), server_default="default", nullable=False),
        sa.Column("namespace", sa.Text(), server_default="personal", nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("trigger_condition", sa.Text(), server_default="", nullable=False),
        sa.Column("environment_json", sa.Text(), server_default="{}", nullable=False),
        sa.Column("steps_json", sa.Text(), server_default="[]", nullable=False),
        sa.Column("pitfalls_json", sa.Text(), server_default="[]", nullable=False),
        sa.Column("verification_status", sa.Text(), server_default="hypothesis", nullable=False),
        sa.Column("receipts_json", sa.Text(), server_default="[]", nullable=False),
        sa.Column("procedure_revision", sa.Integer(), server_default="1", nullable=False),
        sa.Column("definition_hash", sa.Text(), server_default="", nullable=False),
        sa.Column("updated_at", sa.Text(), server_default=_NOW, nullable=False),
        sa.CheckConstraint("verification_status IN ('hypothesis','supported','tested','refuted')"),
        sa.ForeignKeyConstraint(["frame_id"], ["memory_frames.id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("frame_id"),
    )
    op.create_index(
        "idx_procedure_meta_scope_status",
        "procedure_metadata",
        ["tenant_id", "principal_id", "namespace", "verification_status"],
        unique=False,
    )


def downgrade() -> None:
    """Fail closed if working memory states or procedure metadata exist, then drop v4 tables."""
    op.execute("LOCK TABLE working_memory_states, procedure_metadata IN ACCESS EXCLUSIVE MODE")
    op.execute(
        "DO $$ BEGIN "
        "IF EXISTS (SELECT 1 FROM working_memory_states) "
        "OR EXISTS (SELECT 1 FROM procedure_metadata) THEN "
        "RAISE EXCEPTION 'Cannot downgrade while working memory states or procedure metadata exist'; "
        "END IF; END $$"
    )
    op.drop_index("idx_procedure_meta_scope_status", table_name="procedure_metadata")
    op.drop_table("procedure_metadata")
    op.drop_index("idx_working_memory_scope_status", table_name="working_memory_states")
    op.drop_table("working_memory_states")
