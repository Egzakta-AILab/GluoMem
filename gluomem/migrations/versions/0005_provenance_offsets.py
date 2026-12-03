"""Track verified quote coordinates in original message or document text."""

import sqlalchemy as sa
from alembic import op

revision = "0005_offsets"
down_revision = "0004_p2"
branch_labels = None
depends_on = None


def upgrade() -> None:
    for name in ("span_start", "span_end"):
        op.add_column("memory_provenance", sa.Column(name, sa.Integer(), nullable=True))


def downgrade() -> None:
    for name in ("span_end", "span_start"):
        op.drop_column("memory_provenance", name)
