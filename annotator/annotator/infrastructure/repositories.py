"""Repositories: the aggregates, kept in PostgreSQL.

A repository is the one door between an aggregate and its tables. A use case asks it for a whole
``Project``, ``LabelCatalog`` or ``ImageTask``, changes it through its methods, and hands it back
whole; the use case never sees a table. Each repository here answers its port of
``application/ports.py`` with SQL, through SQLAlchemy::

    SqlProjectRepository        projects; also the label_catalogs row that a new project needs, and
                                the places of its images in the queue (the queue is the project's)
    SqlLabelCatalogRepository   label_catalogs and labels
    SqlImageTaskRepository      images, reference_boxes, box_decisions, masks, annotations,
                                annotation_versions and box_links

They work inside a unit of work (``unit_of_work.py``). Each is given the unit's ``Session``,
SQLAlchemy's holder of one connection and its transaction, and none of them ever commits: that is
the unit of work's call, so that everything a use case writes is kept, or undone, together.

How they read and write
-----------------------

* **Reads** select rows and turn each one into a domain object at once, with the mappers
  (``mappers.py``); no row object is kept after that. Every read also asks for fresh rows
  (``_fresh``), so that what it maps is what the database holds now, never an older copy of a row
  that has changed since: a project that another request archived between a first read and the
  lock, say.
* **Writes** are plain SQL statements (``insert``, ``update``, ``delete``) made from the values that
  the mappers give. Nothing is written behind the program's back: no object is "dirty", and nothing
  is flushed at a moment of the ORM's choosing.
* **Bulk writes** (thousands of images and boxes when a project is created, the whole queue when its
  order changes) are one statement with a list of rows, which the driver sends in one go
  (``executemany``): not one round trip to the server per row.
* **Every lookup names its project.** The numbers are given by the database and are unique across
  projects, so a number alone could reach into another project. Every statement also filters by
  ``project_id``, and a number of another project is simply unknown.

How an ``ImageTask`` is saved
-----------------------------

The aggregate leaves notes of what changed (``domain/images.py``): ``pending_versions`` on each
annotation and ``pending_decisions`` on the task. ``save`` writes the image's status, times and time
spent, and then, for each annotation that has notes, takes its pending versions in order:

1. a version that drew (``new_mask`` is set) gets a new ``masks`` row, which becomes the current
   mask; a version that did not draw keeps the mask that is current at its place in the line;
2. the annotation's row is inserted (a new annotation gets its number here) or updated;
3. each version gets its ``annotation_versions`` row, pointing at its mask;
4. the annotation's links to the boxes are replaced by the current ones.

Last, the pending verdicts are added to ``box_decisions``. The numbers the database gave are put
into the domain objects and the notes are cleared, so the task can go on being used. A ``masks`` row
is written once and never changed: a change of label points the new version at the same row.

Loading reads the current state only: the image, its boxes in the order of the boxes file, the
latest verdict on each box, and its annotations with the box and area of their masks and their
links. The history is never read back; the domain has no need of it.
"""

from collections.abc import Collection, Mapping, Sequence

from sqlalchemy import Text, and_, any_, bindparam, delete, func, insert, literal, or_, select, update
from sqlalchemy.dialects.postgresql import ARRAY, distinct_on
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from annotator.application.ports import NewBox, NewImage, RegisteredImage
from annotator.domain.errors import (
    ProjectExists,
    UnknownAnnotation,
    UnknownBox,
    UnknownImage,
    UnknownProject,
)
from annotator.domain.geometry import BBox
from annotator.domain.images import Annotation, ImageTask
from annotator.domain.labels import LabelCatalog
from annotator.domain.projects import Project
from annotator.domain.queue import QueuePosition
from annotator.infrastructure import mappers
from annotator.infrastructure.orm import (
    AnnotationRow,
    AnnotationVersionRow,
    BoxDecisionRow,
    BoxLinkRow,
    ImageRow,
    LabelCatalogRow,
    LabelRow,
    MaskRow,
    ProjectRow,
    ReferenceBoxRow,
)

# The unique constraint that makes project names unique ignoring case (see orm.ProjectRow).
PROJECT_NAME_KEY = "uq_projects_name_key"

# An annotation, or a box, joined to the image it is on. The key is two columns wide, the project
# and the image, like the foreign key that ties them (orm.py).
_ANNOTATION_ON_ITS_IMAGE = and_(AnnotationRow.project_id == ImageRow.project_id,
                                AnnotationRow.image_id == ImageRow.image_id)
_BOX_ON_ITS_IMAGE = and_(ReferenceBoxRow.project_id == ImageRow.project_id,
                         ReferenceBoxRow.image_id == ImageRow.image_id)


def _fresh(statement):
    """The SELECT ``statement``, told to refresh the row objects that the session already has.

    A ``Session`` keeps one object per row it has loaded (its *identity map*) for as long as
    something still holds that object, and by default a later SELECT that finds the same row hands
    back that object as it was, even if the row has changed since. The repositories drop each row
    object as soon as it is mapped, so a later SELECT normally builds a new one anyway; but that
    would rest on when Python happens to free an object. ``populate_existing`` makes it certain:
    the SELECT writes what it found into any object it reuses.
    """
    return statement.execution_options(populate_existing=True)


def _broken_constraint(error: IntegrityError) -> str | None:
    """The name of the constraint that PostgreSQL said the statement broke, if it said."""
    return getattr(getattr(error.orig, "diag", None), "constraint_name", None)


# --------------------------------------------------------------------------- projects


class SqlProjectRepository:
    """The projects, in the ``projects`` table (port: ``ProjectRepository``)."""

    def __init__(self, session: Session):
        self._session = session

    def add(self, project: Project) -> Project:
        """Insert the project and its empty label catalogue; set and return its number.

        Raises ``ProjectExists`` when the name is taken ignoring case.
        """
        try:
            # A savepoint around the insert. A statement that PostgreSQL refuses spoils the whole
            # transaction (every later statement would be refused too), unless it ran inside a
            # savepoint: then only the savepoint is rolled back, and the unit of work goes on.
            with self._session.begin_nested():
                project_id = self._session.execute(
                    insert(ProjectRow).values(mappers.project_values(project))
                    .returning(ProjectRow.project_id)).scalar_one()
        except IntegrityError as error:
            if _broken_constraint(error) == PROJECT_NAME_KEY:
                raise ProjectExists(project.name) from error
            raise
        self._session.execute(insert(LabelCatalogRow).values(project_id=project_id, labels_created=0))
        project.project_id = project_id
        return project

    def get(self, name: str) -> Project:
        """The project with exactly this name; ``UnknownProject`` if there is none."""
        return self._one(select(ProjectRow).where(ProjectRow.name == name), name)

    def lock(self, name: str) -> Project:
        """The project, read with ``SELECT ... FOR UPDATE``, which locks its row.

        The lock is held until the transaction ends. If another transaction holds it, this waits
        until that one ends, and then reads the row as it was left.
        """
        return self._one(select(ProjectRow).where(ProjectRow.name == name).with_for_update(), name)

    def save(self, project: Project) -> None:
        """Write every field of the project to its row; ``UnknownProject`` if the row has gone."""
        result = self._session.execute(
            update(ProjectRow).where(ProjectRow.project_id == project.project_id)
            .values(mappers.project_values(project)))
        if result.rowcount == 0:
            raise UnknownProject(project.name)

    def delete(self, project: Project) -> None:
        """Delete the project's row; the database deletes what the project owns (``ON DELETE CASCADE``)."""
        result = self._session.execute(
            delete(ProjectRow).where(ProjectRow.project_id == project.project_id))
        if result.rowcount == 0:
            raise UnknownProject(project.name)

    def save_queue_positions(self, project_id: int, positions: Mapping[str, QueuePosition]) -> None:
        """One UPDATE, sent with a list of parameters: each image found by its key gets its place.

        ``dml_strategy="core_only"`` asks SQLAlchemy to send the statement as it is, once per row of
        parameters, in one ``executemany``. Without it, an UPDATE of an ORM class with a list of rows
        is taken as "update these objects by their primary key", which needs the ``image_id`` of
        every image; the key is what the caller has.
        """
        if not positions:
            return
        self._session.execute(
            update(ImageRow)
            .where(ImageRow.project_id == project_id, ImageRow.image_key == bindparam("key"))
            .values(queue_group=bindparam("group"), queue_rank=bindparam("rank"))
            .execution_options(dml_strategy="core_only"),
            [{"key": key, "group": position.group, "rank": position.rank}
             for key, position in positions.items()])

    # Last, because inside the class body the name "list" means this method from here on.
    def list(self, *, include_archived: bool) -> list[Project]:
        """Every project, the archived ones only if asked, sorted by name.

        ``COLLATE "C"`` compares the names by the codes of their characters, as Python's ``sorted``
        does, and not by the rules of the database's language, which depend on how the server
        was set up.
        """
        statement = select(ProjectRow).order_by(ProjectRow.name.collate("C"))
        if not include_archived:
            statement = statement.where(ProjectRow.archived.is_(False))
        return [mappers.project_from_row(row) for row in self._session.scalars(_fresh(statement))]

    def _one(self, statement, name: str) -> Project:
        """The one project ``statement`` finds, mapped; ``UnknownProject(name)`` if it finds none."""
        row = self._session.scalars(_fresh(statement)).one_or_none()
        if row is None:
            raise UnknownProject(name)
        return mappers.project_from_row(row)


# --------------------------------------------------------------------------- label catalogues


class SqlLabelCatalogRepository:
    """The label catalogues, in ``label_catalogs`` and ``labels`` (port: ``LabelCatalogRepository``)."""

    def __init__(self, session: Session):
        self._session = session

    def get(self, project_id: int) -> LabelCatalog:
        """The project's labels, by number, and its count of labels ever created."""
        labels_created = self._session.scalar(
            select(LabelCatalogRow.labels_created).where(LabelCatalogRow.project_id == project_id))
        if labels_created is None:
            raise LookupError(f"there is no label catalogue for the project number {project_id}")
        rows = self._session.scalars(_fresh(
            select(LabelRow).where(LabelRow.project_id == project_id).order_by(LabelRow.label_id)))
        return mappers.catalog_from_rows(project_id, labels_created, rows)

    def save(self, catalog: LabelCatalog) -> None:
        """Make the stored labels the catalogue's: remove, change and add rows, then the counter.

        The labels stored now are compared with the catalogue's, so that only what differs is
        written (a project has at most 254 labels, so reading them all is cheap). Removed labels go
        first and new ones last, so that a name freed by a deletion or a rename can be taken by a
        new label in the same save without breaking the unique rule on names.
        """
        project_id = catalog.project_id
        stored = {row.label_id: mappers.label_from_row(row) for row in self._session.scalars(_fresh(
            select(LabelRow).where(LabelRow.project_id == project_id)))}
        kept = {label.label_id for label in catalog.labels}

        gone = sorted(set(stored) - kept)
        if gone:
            self._session.execute(delete(LabelRow).where(
                LabelRow.project_id == project_id, LabelRow.label_id.in_(gone)))
        for label in catalog.labels:
            if label.label_id in stored and stored[label.label_id] != label:
                self._session.execute(
                    update(LabelRow)
                    .where(LabelRow.project_id == project_id, LabelRow.label_id == label.label_id)
                    .values(mappers.label_values(label)))
        new = [{"project_id": project_id, "label_id": label.label_id, **mappers.label_values(label)}
               for label in catalog.labels if label.label_id not in stored]
        if new:
            self._session.execute(insert(LabelRow), new)

        result = self._session.execute(
            update(LabelCatalogRow).where(LabelCatalogRow.project_id == project_id)
            .values(labels_created=catalog.labels_created))
        if result.rowcount == 0:
            raise LookupError(f"there is no label catalogue for the project number {project_id}")


# --------------------------------------------------------------------------- image tasks


class SqlImageTaskRepository:
    """The images and the work on them, in seven tables (port: ``ImageTaskRepository``)."""

    def __init__(self, session: Session):
        self._session = session

    # ----------------------------------------------------------------------- registering

    def add_images(self, project_id: int, images: Sequence[NewImage]) -> None:
        """Insert the images' rows in one statement with a list of rows (``executemany``)."""
        if images:
            self._session.execute(insert(ImageRow), [mappers.new_image_values(project_id, image)
                                                     for image in images])

    def add_boxes(self, project_id: int, boxes: Sequence[NewBox]) -> None:
        """Insert the boxes' rows in one statement, after one SELECT that finds their images' numbers.

        ``UnknownImage`` for a box whose image is not registered; nothing is inserted then.
        """
        if not boxes:
            return
        image_ids = dict(self._session.execute(
            select(ImageRow.image_key, ImageRow.image_id).where(ImageRow.project_id == project_id)).all())
        for box in boxes:
            if box.image_key not in image_ids:
                raise UnknownImage(box.image_key)
        self._session.execute(insert(ReferenceBoxRow), [
            mappers.new_box_values(project_id, image_ids[box.image_key], box) for box in boxes])

    def registered(self, project_id: int) -> dict[str, RegisteredImage]:
        """The project's images by key, in the order of the queue (the ties by key)."""
        rows = self._session.execute(
            select(ImageRow.image_key, ImageRow.file_name, ImageRow.queue_group, ImageRow.queue_rank,
                   ImageRow.file_missing)
            .where(ImageRow.project_id == project_id)
            .order_by(ImageRow.queue_rank, ImageRow.image_key.collate("C")))
        return {row.image_key: mappers.registered_image_from_row(row) for row in rows}

    def set_file_missing(self, project_id: int, missing: Collection[str]) -> None:
        """One UPDATE: the flag becomes "the key is in ``missing``", on the rows where that changes it.

        The keys travel as one value, a PostgreSQL array (``image_key = ANY(:keys)``), and not as
        ``IN (:k1, :k2, ...)``, which needs one parameter per key: a statement can carry at most
        65,535 of them, and a refresh after the images folder has gone names every image of the
        project. An empty array matches nothing, so ``missing=[]`` clears every flag.
        """
        flag = ImageRow.image_key == any_(literal(list(missing), ARRAY(Text)))
        self._session.execute(
            update(ImageRow).where(ImageRow.project_id == project_id, ImageRow.file_missing != flag)
            .values(file_missing=flag))

    # ----------------------------------------------------------------------- the aggregate

    def get(self, project_id: int, key: str, *, has_boxes: bool) -> ImageTask:
        """Load the image's task: its row, its boxes, their latest verdicts, and its annotations.

        Five small SELECTs; the history is not read.
        """
        image = self._session.scalars(_fresh(
            select(ImageRow).where(ImageRow.project_id == project_id, ImageRow.image_key == key)
        )).one_or_none()
        if image is None:
            raise UnknownImage(key)
        boxes = self._session.scalars(_fresh(
            select(ReferenceBoxRow)
            .where(ReferenceBoxRow.project_id == project_id, ReferenceBoxRow.image_id == image.image_id)
            .order_by(ReferenceBoxRow.position))).all()
        # The latest verdict on each box: DISTINCT ON keeps the first row of each box_id, in the
        # order given, and decision_id DESC puts the latest first. (Verdicts are only ever added, so
        # the highest number is the latest; their times could tie.)
        latest_decisions = self._session.scalars(_fresh(
            select(BoxDecisionRow).ext(distinct_on(BoxDecisionRow.box_id))
            .where(BoxDecisionRow.project_id == project_id, BoxDecisionRow.image_id == image.image_id)
            .order_by(BoxDecisionRow.box_id, BoxDecisionRow.decision_id.desc()))).all()
        return mappers.image_task_from_rows(
            image, has_boxes=has_boxes, boxes=boxes, latest_decisions=latest_decisions,
            annotations=self._annotations(project_id, image.image_id))

    def _annotations(self, project_id: int, image_id: int) -> list[Annotation]:
        """The image's annotations, deleted ones included, oldest first, with their masks' box and area.

        The masks' PNGs are not read: a box and an area are all the aggregate needs of them.
        """
        links: dict[int, list[str]] = {}
        for annotation_id, box_id in self._session.execute(
                select(BoxLinkRow.annotation_id, BoxLinkRow.box_id)
                .join(AnnotationRow, AnnotationRow.annotation_id == BoxLinkRow.annotation_id)
                .where(AnnotationRow.project_id == project_id, AnnotationRow.image_id == image_id)):
            links.setdefault(annotation_id, []).append(box_id)
        rows = self._session.execute(_fresh(
            select(AnnotationRow, MaskRow.x0, MaskRow.y0, MaskRow.x1, MaskRow.y1, MaskRow.area)
            .join(MaskRow, and_(MaskRow.mask_id == AnnotationRow.mask_id,
                                MaskRow.project_id == AnnotationRow.project_id))
            .where(AnnotationRow.project_id == project_id, AnnotationRow.image_id == image_id)
            .order_by(AnnotationRow.annotation_id)))
        return [mappers.annotation_from_row(row, BBox(x0, y0, x1, y1), area,
                                            links.get(row.annotation_id, ()))
                for row, x0, y0, x1, y1, area in rows]

    def save(self, task: ImageTask) -> None:
        """Write what changed in the task (see the module docstring), and clear its notes.

        The image's row is found by its number, which is unique; the project it belongs to comes
        back from that UPDATE, and every row written after it is placed in that project.
        """
        project_id = self._session.execute(
            update(ImageRow).where(ImageRow.image_id == task.image_id)
            .values(mappers.image_status_values(task))
            .returning(ImageRow.project_id)).scalar_one_or_none()
        if project_id is None:
            raise UnknownImage(task.key)

        changed = [annotation for annotation in task.annotations if annotation.pending_versions]
        stored_masks = self._stored_mask_ids(
            project_id, task.image_id, [a.annotation_id for a in changed if a.annotation_id is not None])
        for annotation in changed:
            if annotation.annotation_id is not None and annotation.annotation_id not in stored_masks:
                raise UnknownAnnotation(annotation.annotation_id)
            self._save_annotation(project_id, task.image_id, annotation,
                                  stored_masks.get(annotation.annotation_id))

        if task.pending_decisions:
            self._session.execute(insert(BoxDecisionRow), [
                mappers.box_decision_values(project_id, task.image_id, decision)
                for decision in task.pending_decisions])
            task.pending_decisions.clear()

    def _stored_mask_ids(self, project_id: int, image_id: int, annotation_ids: list[int]) -> dict[int, int]:
        """``{annotation_id: mask_id}`` as stored now, for those of the image's annotations given.

        This is the mask a version that does not draw points at, until a later version draws. The
        annotation in memory cannot say it: a pending version that redrew has already set its
        ``mask_id`` to ``None``.
        """
        if not annotation_ids:
            return {}
        return dict(self._session.execute(
            select(AnnotationRow.annotation_id, AnnotationRow.mask_id)
            .where(AnnotationRow.project_id == project_id, AnnotationRow.image_id == image_id,
                   AnnotationRow.annotation_id.in_(annotation_ids))).all())

    def _save_annotation(self, project_id: int, image_id: int, annotation: Annotation,
                         stored_mask_id: int | None) -> None:
        """Steps 1 to 4 of the module docstring for one annotation that has pending versions."""
        mask_id = stored_mask_id                 # None for a new annotation: its first version draws
        versions = []
        for version in annotation.pending_versions:
            if version.new_mask is not None:
                mask_id = self._session.execute(
                    insert(MaskRow).values(project_id=project_id,
                                           **mappers.mask_values(version.new_mask, version.saved_at))
                    .returning(MaskRow.mask_id)).scalar_one()
            if mask_id is None:
                raise ValueError(f"version {version.version} of the annotation "
                                 f"{annotation.client_uuid!r} has no drawing to point at: the "
                                 f"first version of an annotation draws one")
            versions.append((version, mask_id))
        annotation.mask_id = mask_id

        if annotation.annotation_id is None:
            annotation.annotation_id = self._session.execute(
                insert(AnnotationRow)
                .values(project_id=project_id, image_id=image_id, **mappers.annotation_values(annotation))
                .returning(AnnotationRow.annotation_id)).scalar_one()
        else:
            self._session.execute(
                update(AnnotationRow)
                .where(AnnotationRow.project_id == project_id, AnnotationRow.image_id == image_id,
                       AnnotationRow.annotation_id == annotation.annotation_id)
                .values(mappers.annotation_values(annotation)))

        self._session.execute(insert(AnnotationVersionRow), [
            mappers.annotation_version_values(annotation.annotation_id, version, version_mask)
            for version, version_mask in versions])
        self._session.execute(
            delete(BoxLinkRow).where(BoxLinkRow.project_id == project_id,
                                     BoxLinkRow.annotation_id == annotation.annotation_id))
        if annotation.linked_boxes:
            self._session.execute(insert(BoxLinkRow), [
                {"annotation_id": annotation.annotation_id, "project_id": project_id, "box_id": box_id}
                for box_id in annotation.linked_boxes])
        annotation.pending_versions.clear()

    # ----------------------------------------------------------------------- lookups

    def image_of_annotation(self, project_id: int, annotation_id: int) -> str:
        """The key of the annotation's image; ``UnknownAnnotation`` if the project has none such."""
        key = self._session.scalar(
            select(ImageRow.image_key).join(AnnotationRow, _ANNOTATION_ON_ITS_IMAGE)
            .where(AnnotationRow.project_id == project_id, AnnotationRow.annotation_id == annotation_id))
        if key is None:
            raise UnknownAnnotation(annotation_id)
        return key

    def image_of_box(self, project_id: int, box_id: str) -> str:
        """The key of the box's image; ``UnknownBox`` if the project has no such box."""
        key = self._session.scalar(
            select(ImageRow.image_key).join(ReferenceBoxRow, _BOX_ON_ITS_IMAGE)
            .where(ReferenceBoxRow.project_id == project_id, ReferenceBoxRow.box_id == box_id))
        if key is None:
            raise UnknownBox(box_id)
        return key

    def find_by_client_uuid(self, project_id: int, client_uuid: str) -> tuple[str, int] | None:
        """``(image key, annotation_id)`` of the project's annotation with this uuid, or ``None``."""
        row = self._session.execute(
            select(ImageRow.image_key, AnnotationRow.annotation_id)
            .join(AnnotationRow, _ANNOTATION_ON_ITS_IMAGE)
            .where(AnnotationRow.project_id == project_id, AnnotationRow.client_uuid == client_uuid)
        ).one_or_none()
        return None if row is None else (row.image_key, row.annotation_id)

    def count_label_uses(self, project_id: int, label_id: int) -> int:
        """How many of the project's annotation rows have this label, the deleted ones included."""
        return self._session.scalar(
            select(func.count()).select_from(AnnotationRow)
            .where(AnnotationRow.project_id == project_id, AnnotationRow.label_id == label_id))

    def project_has_work(self, project_id: int) -> bool:
        """Whether an annotation row (deleted or not) or a verdict of the project exists."""
        return self._session.scalar(select(or_(
            select(AnnotationRow.annotation_id).where(AnnotationRow.project_id == project_id).exists(),
            select(BoxDecisionRow.decision_id).where(BoxDecisionRow.project_id == project_id).exists())))
