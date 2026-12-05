"""Schema v6: temporal frame validity, incremental transcript units/multivecs, sleep-time distillation."""

import sqlalchemy as sa
from alembic import op

revision = "0006_v6"
down_revision = "0005_offsets"
branch_labels = None
depends_on = None

_NOW = sa.text("""to_char(now() AT TIME ZONE 'UTC', 'YYYY-MM-DD"T"HH24:MI:SS')""")


def upgrade() -> None:
    op.add_column("memory_frames", sa.Column("valid_from", sa.Text(), nullable=True))
    op.add_column("memory_frames", sa.Column("valid_to", sa.Text(), nullable=True))

    op.create_table(
        "transcript_units",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("tenant_id", sa.Text(), nullable=False, server_default="local"),
        sa.Column("principal_id", sa.Text(), nullable=False, server_default="default"),
        sa.Column("namespace", sa.Text(), nullable=False, server_default="personal"),
        sa.Column(
            "source_event_id",
            sa.BigInteger(),
            sa.ForeignKey("source_events.id", ondelete="CASCADE"),
            nullable=False,
        ),
        sa.Column("unit_ordinal", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("session_key", sa.Text(), nullable=True),
        sa.Column("speaker", sa.Text(), nullable=True),
        sa.Column("event_date", sa.Text(), nullable=True),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("dated_content", sa.Text(), nullable=False, server_default=""),
        sa.Column("entities_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("is_user", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("bytes", sa.Integer(), nullable=False, server_default="0"),
        sa.Column("status", sa.Text(), nullable=False, server_default="active"),
        sa.Column("created_at", sa.Text(), nullable=False, server_default=_NOW),
        sa.UniqueConstraint("source_event_id", "unit_ordinal"),
        sa.CheckConstraint("status IN ('active','superseded','retracted')"),
    )
    op.create_index(
        "idx_transcript_units_scope_status",
        "transcript_units",
        ["tenant_id", "principal_id", "namespace", "status", "event_date"],
    )
    op.create_index("idx_transcript_units_event", "transcript_units", ["source_event_id"])

    op.create_table(
        "transcript_unit_vec",
        sa.Column(
            "unit_id",
            sa.BigInteger(),
            sa.ForeignKey("transcript_units.id", ondelete="CASCADE"),
            primary_key=True,
            autoincrement=False,
        ),
        sa.Column("dim", sa.Integer(), nullable=False),
        sa.Column("mean_vec_blob", sa.LargeBinary(), nullable=True),
        sa.Column("multivec_blob", sa.LargeBinary(), nullable=False),
    )

    op.create_table(
        "distilled_observations",
        sa.Column("id", sa.BigInteger(), primary_key=True),
        sa.Column("tenant_id", sa.Text(), nullable=False, server_default="local"),
        sa.Column("principal_id", sa.Text(), nullable=False, server_default="default"),
        sa.Column("namespace", sa.Text(), nullable=False, server_default="personal"),
        sa.Column("session_key", sa.Text(), nullable=False),
        sa.Column("fact", sa.Text(), nullable=False),
        sa.Column("event_date", sa.Text(), nullable=True),
        sa.Column("session_date", sa.Text(), nullable=True),
        sa.Column("kind", sa.Text(), nullable=False, server_default="fact"),
        sa.Column("entities_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("source_event_ids_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("source_turn_ids_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("multivec_blob", sa.LargeBinary(), nullable=True),
        sa.Column("status", sa.Text(), nullable=False, server_default="active"),
        sa.Column("created_at", sa.Text(), nullable=False, server_default=_NOW),
        sa.CheckConstraint("status IN ('active','superseded','retracted')"),
    )
    op.create_index(
        "idx_distilled_obs_scope_status",
        "distilled_observations",
        ["tenant_id", "principal_id", "namespace", "status", "session_key"],
    )

    op.create_table(
        "scope_profiles",
        sa.Column("tenant_id", sa.Text(), primary_key=True),
        sa.Column("principal_id", sa.Text(), primary_key=True),
        sa.Column("namespace", sa.Text(), primary_key=True),
        sa.Column("profile_key", sa.Text(), primary_key=True),
        sa.Column("content", sa.Text(), nullable=False),
        sa.Column("source_event_ids_json", sa.Text(), nullable=False, server_default="[]"),
        sa.Column("updated_at", sa.Text(), nullable=False, server_default=_NOW),
    )


def downgrade() -> None:
    op.drop_table("scope_profiles")
    op.drop_index("idx_distilled_obs_scope_status", table_name="distilled_observations")
    op.drop_table("distilled_observations")
    op.drop_table("transcript_unit_vec")
    op.drop_index("idx_transcript_units_event", table_name="transcript_units")
    op.drop_index("idx_transcript_units_scope_status", table_name="transcript_units")
    op.drop_table("transcript_units")
    op.drop_column("memory_frames", "valid_to")
    op.drop_column("memory_frames", "valid_from")
