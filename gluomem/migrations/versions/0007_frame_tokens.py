"""Optional frame token embeddings for focused evidence recall."""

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


def downgrade() -> None:
    op.drop_table("frame_token_vectors")
