"""Optional frame/chunk token embeddings and transcript FTS GIN index."""

import sqlalchemy as sa
from alembic import op

revision = "0007_frame_tokens"
down_revision = "0006_v6"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "frame_token_vectors",
        sa.Column(
            "frame_id",
            sa.BigInteger(),
            sa.ForeignKey("memory_frames.id", ondelete="CASCADE"),
            primary_key=True,
            autoincrement=False,
        ),
        sa.Column("multivec_blob", sa.LargeBinary(), nullable=False),
    )
    op.create_table(
        "chunk_token_vectors",
        sa.Column(
            "chunk_id",
            sa.BigInteger(),
            sa.ForeignKey("memory_frame_chunks.id", ondelete="CASCADE"),
            primary_key=True,
            autoincrement=False,
        ),
        sa.Column("multivec_blob", sa.LargeBinary(), nullable=False),
    )
    op.create_index(
        "idx_transcript_units_dated_fts",
        "transcript_units",
        [sa.text("to_tsvector('simple', dated_content)")],
        postgresql_using="gin",
    )


def downgrade() -> None:
    op.drop_index("idx_transcript_units_dated_fts", table_name="transcript_units")
    op.drop_table("chunk_token_vectors")
    op.drop_table("frame_token_vectors")
