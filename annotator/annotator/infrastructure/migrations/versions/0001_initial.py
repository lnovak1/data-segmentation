"""The initial migration: every table of the annotator, and the secret that signs the sessions.

Revision ID: 0001_initial
Revises: nothing (it is the first, and the only one)

This is the instruction that builds the real database. It is written by hand, table by table, in
the order that lets each table point only at tables that already exist (a table is made before
the ones that refer to it). ``infrastructure/orm.py`` describes the same tables as Python classes;
that file explains what each table is for and how they are tied together, and a test checks that
the two agree.

A few points about reading it:

* ``sa.Identity()`` is a column the database numbers by itself (1, 2, 3, ...).
* ``sa.ForeignKeyConstraint`` with two columns is a key that has to match a *pair* of columns in
  the other table. That is how a row is kept inside its own project.
* The constraints that carry a name (``ck_...`` for a check, ``uq_...`` for a unique constraint)
  have it written out, so the error PostgreSQL gives for a broken rule names the rule.
* The migration does not import anything from the program, only from SQLAlchemy and Alembic: it
  has to build the same tables whatever the program looks like later.

The last step seeds ``app_secrets`` with the key that signs the session cookies: 32 random bytes,
created here, once. (``secrets`` below is the standard library's module, not
``annotator.infrastructure.secrets``.)
"""

import secrets

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

# Identifiers used by Alembic.
revision = "0001_initial"
down_revision = None
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.create_table(
        "projects",
        sa.Column("project_id", sa.Integer(), sa.Identity(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("name_key", sa.Text(), nullable=False),
        sa.Column("images_dir", sa.Text(), nullable=False),
        sa.Column("boxes_file", sa.Text(), nullable=True),
        sa.Column("queue_file", sa.Text(), nullable=True),
        sa.Column("queue_order", postgresql.JSONB(), server_default=sa.text("'[]'::jsonb"), nullable=False),
        sa.Column("queue_groups", postgresql.JSONB(), server_default=sa.text("'{}'::jsonb"), nullable=False),
        sa.Column("archived", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("project_id"),
        sa.UniqueConstraint("name_key", name="uq_projects_name_key"),
    )

    op.create_table(
        "label_catalogs",
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("labels_created", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.CheckConstraint("labels_created BETWEEN 0 AND 254", name="ck_label_catalogs_labels_created"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.project_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("project_id"),
    )

    op.create_table(
        "labels",
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("label_id", sa.Integer(), nullable=False),
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("norm_name", sa.Text(), nullable=False),
        sa.Column("color", sa.Text(), nullable=False),
        sa.Column("created_by", sa.Text(), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("renamed_from", postgresql.JSONB(), server_default=sa.text("'[]'::jsonb"), nullable=False),
        sa.CheckConstraint("label_id BETWEEN 1 AND 254", name="ck_labels_label_id"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.project_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("project_id", "label_id"),
        sa.UniqueConstraint("project_id", "norm_name", name="uq_labels_project_norm_name"),
    )

    op.create_table(
        "images",
        sa.Column("image_id", sa.Integer(), sa.Identity(), nullable=False),
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("image_key", sa.Text(), nullable=False),
        sa.Column("file_name", sa.Text(), nullable=False),
        sa.Column("width", sa.Integer(), nullable=False),
        sa.Column("height", sa.Integer(), nullable=False),
        sa.Column("queue_group", sa.Text(), nullable=False),
        sa.Column("queue_rank", sa.Integer(), nullable=False),
        sa.Column("status", sa.Text(), server_default="todo", nullable=False),
        sa.Column("annotator", sa.Text(), nullable=True),
        sa.Column("opened_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("done_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("skipped_at", sa.DateTime(timezone=True), nullable=True),
        sa.Column("active_seconds", sa.Double(), server_default=sa.text("0"), nullable=False),
        sa.Column("file_missing", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.CheckConstraint("status IN ('todo', 'in_progress', 'done', 'skipped')", name="ck_images_status"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.project_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("image_id"),
        sa.UniqueConstraint("project_id", "image_key", name="uq_images_project_image_key"),
        sa.UniqueConstraint("project_id", "image_id", name="uq_images_project_image_id"),
    )

    op.create_table(
        "reference_boxes",
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("box_id", sa.Text(), nullable=False),
        sa.Column("image_id", sa.Integer(), nullable=False),
        sa.Column("x0", sa.Integer(), nullable=False),
        sa.Column("y0", sa.Integer(), nullable=False),
        sa.Column("x1", sa.Integer(), nullable=False),
        sa.Column("y1", sa.Integer(), nullable=False),
        sa.Column("position", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["project_id", "image_id"], ["images.project_id", "images.image_id"]),
        sa.ForeignKeyConstraint(["project_id"], ["projects.project_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("project_id", "box_id"),
    )

    op.create_table(
        "box_decisions",
        sa.Column("decision_id", sa.Integer(), sa.Identity(), nullable=False),
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("box_id", sa.Text(), nullable=False),
        sa.Column("image_id", sa.Integer(), nullable=False),
        sa.Column("annotator", sa.Text(), nullable=True),
        sa.Column("decision", sa.Text(), nullable=False),
        sa.Column("reason", sa.Text(), nullable=True),
        sa.Column("decided_at", sa.DateTime(timezone=True), nullable=False),
        sa.CheckConstraint("decision IN ('wrong_box', 'cleared')", name="ck_box_decisions_decision"),
        sa.ForeignKeyConstraint(["project_id", "box_id"], ["reference_boxes.project_id", "reference_boxes.box_id"]),
        sa.ForeignKeyConstraint(["project_id", "image_id"], ["images.project_id", "images.image_id"]),
        sa.ForeignKeyConstraint(["project_id"], ["projects.project_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("decision_id"),
    )

    op.create_table(
        "masks",
        sa.Column("mask_id", sa.Integer(), sa.Identity(), nullable=False),
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("png", sa.LargeBinary(), nullable=False),
        sa.Column("x0", sa.Integer(), nullable=False),
        sa.Column("y0", sa.Integer(), nullable=False),
        sa.Column("x1", sa.Integer(), nullable=False),
        sa.Column("y1", sa.Integer(), nullable=False),
        sa.Column("area", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["project_id"], ["projects.project_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("mask_id"),
    )

    op.create_table(
        "annotations",
        sa.Column("annotation_id", sa.Integer(), sa.Identity(), nullable=False),
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("image_id", sa.Integer(), nullable=False),
        sa.Column("label_id", sa.Integer(), nullable=False),
        sa.Column("client_uuid", sa.Text(), nullable=False),
        sa.Column("annotator", sa.Text(), nullable=True),
        sa.Column("source", sa.Text(), nullable=True),
        sa.Column("unsure", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("deleted", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("links_manual", sa.Boolean(), server_default=sa.false(), nullable=False),
        sa.Column("mask_id", sa.Integer(), nullable=False),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("active_seconds", sa.Double(), server_default=sa.text("0"), nullable=False),
        sa.Column("stroke_count", sa.Integer(), server_default=sa.text("0"), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.CheckConstraint("source IN ('box', 'expert_added')", name="ck_annotations_source"),
        sa.CheckConstraint("version >= 1", name="ck_annotations_version"),
        sa.ForeignKeyConstraint(["mask_id"], ["masks.mask_id"]),
        sa.ForeignKeyConstraint(["project_id", "image_id"], ["images.project_id", "images.image_id"]),
        sa.ForeignKeyConstraint(
            ["project_id", "label_id"], ["labels.project_id", "labels.label_id"], ondelete="RESTRICT"),
        sa.ForeignKeyConstraint(["project_id"], ["projects.project_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("annotation_id"),
        sa.UniqueConstraint("project_id", "client_uuid", name="uq_annotations_project_client_uuid"),
    )

    op.create_table(
        "annotation_versions",
        sa.Column("annotation_id", sa.Integer(), nullable=False),
        sa.Column("version", sa.Integer(), nullable=False),
        sa.Column("label_id", sa.Integer(), nullable=False),
        sa.Column("unsure", sa.Boolean(), nullable=False),
        sa.Column("deleted", sa.Boolean(), nullable=False),
        sa.Column("mask_id", sa.Integer(), nullable=False),
        sa.Column("linked_boxes", postgresql.JSONB(), nullable=False),
        sa.Column("annotator", sa.Text(), nullable=True),
        sa.Column("saved_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("active_seconds", sa.Double(), nullable=False),
        sa.Column("stroke_count", sa.Integer(), nullable=False),
        sa.ForeignKeyConstraint(["annotation_id"], ["annotations.annotation_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["mask_id"], ["masks.mask_id"]),
        sa.PrimaryKeyConstraint("annotation_id", "version"),
    )

    op.create_table(
        "box_links",
        sa.Column("annotation_id", sa.Integer(), nullable=False),
        sa.Column("project_id", sa.Integer(), nullable=False),
        sa.Column("box_id", sa.Text(), nullable=False),
        sa.ForeignKeyConstraint(["annotation_id"], ["annotations.annotation_id"], ondelete="CASCADE"),
        sa.ForeignKeyConstraint(["project_id", "box_id"], ["reference_boxes.project_id", "reference_boxes.box_id"]),
        sa.ForeignKeyConstraint(["project_id"], ["projects.project_id"], ondelete="CASCADE"),
        sa.PrimaryKeyConstraint("annotation_id", "box_id"),
    )

    app_secrets = op.create_table(
        "app_secrets",
        sa.Column("name", sa.Text(), nullable=False),
        sa.Column("value", sa.LargeBinary(), nullable=False),
        sa.PrimaryKeyConstraint("name"),
    )

    # The key that signs the session cookies. It is made here, once, when the database is built;
    # running `upgrade` again finds the migration done and does not make another.
    op.bulk_insert(app_secrets, [{"name": "session", "value": secrets.token_bytes(32)}])


def downgrade() -> None:
    # The reverse of upgrade(): each table goes before the ones it points to.
    op.drop_table("app_secrets")
    op.drop_table("box_links")
    op.drop_table("annotation_versions")
    op.drop_table("annotations")
    op.drop_table("masks")
    op.drop_table("box_decisions")
    op.drop_table("reference_boxes")
    op.drop_table("images")
    op.drop_table("labels")
    op.drop_table("label_catalogs")
    op.drop_table("projects")
