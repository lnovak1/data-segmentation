"""Labels: the use cases of the label screen and of the label picker.

Every annotation carries a label ("Cárie", "Restauração", ...) that the expert picks from the project's own
list. ``LabelService`` is what the iPad uses to keep that list: it lists the labels, and creates, renames and
deletes them::

    labels.list("CariesXrays")
    [{"label_id": 2, "name": "Restauração", "color": "#3cb44b", "n_uses": 5},
     {"label_id": 1, "name": "Cárie",       "color": "#e6194b", "n_uses": 31}]

    labels.create("CariesXrays", "Cárie oclusal", "pai")        # a new label, as a view, with n_uses 0
    labels.rename("CariesXrays", 1, "Cárie proximal")           # the same label, the new name, its uses
    labels.delete("CariesXrays", 2)                             # the label as it was; refused while it is used

What a use case adds to the rules
---------------------------------

The rules of the labels (a name has 1 to 40 characters; two names that differ only in case, accents or spacing
are the same name; a name that is only *close* to another needs the expert to insist; the numbers 1 to 254 are
never reused; the colour follows the number) belong to the domain's ``LabelCatalog``, and this module does not
repeat them. It does what the catalogue cannot:

* **It finds and locks the project** (``expert.py``), so that two requests to create "Cárie" at the same time
  are told apart: the second waits, then sees the first one's label and is told that the name is taken.
* **It counts the uses of a label.** Annotations are another aggregate, so the catalogue cannot know whether a
  label is used. The use case asks the image repository (``count_label_uses``, deleted annotations included:
  they stay in the database with their history) *under the lock*, where the answer cannot change before the
  change is made. The count goes into ``LabelCatalog.delete``, which refuses a label in use; and into every view of
  a label (``n_uses``), where ``0`` means "this label can be deleted".
* **It shows labels as views.** The domain's ``LabelExists`` and ``LabelNearMatch`` carry ``Label`` objects.
  The application's answer is made of what the screen shows, so they leave this module as ``LabelTaken`` and
  ``LabelTooSimilar``, which carry label views (``{label_id, name, color, n_uses}``), the very shape the list
  has: the screen can offer "use this one" with what it receives.
* **It keeps the change or nothing.** A change is committed last. A refusal leaves the ``with`` block as an
  error, and nothing is saved.

Every other error of the domain reaches the caller as it was raised: ``InvalidLabelName``, ``LabelLimit``,
``LabelInUse``, ``UnknownLabel``, ``UnknownProject``; and ``ProjectBroken`` when the project's folder cannot be read.
"""

from collections.abc import Callable

from annotator.application.errors import LabelTaken, LabelTooSimilar
from annotator.application.expert import find_project
from annotator.application.ports import Clock, DataFolder, Queries, UnitOfWork
from annotator.application.views import label_view
from annotator.domain.errors import LabelExists, LabelNearMatch
from annotator.domain.labels import Label


class LabelService:
    """The use cases of the labels. Make one with the unit of work, the queries, the data folder and the clock.

    ``uow`` is a function that makes a new unit of work each time it is called, so that every use case is one
    transaction of its own (``infrastructure.unit_of_work.unit_of_work_factory``).
    """

    def __init__(self, uow: Callable[[], UnitOfWork], queries: Queries, data: DataFolder, clock: Clock):
        self._uow = uow
        self._queries = queries
        self._data = data
        self._clock = clock

    def create(self, project: str, name: str, annotator: str, *, force: bool = False) -> dict:
        """Make a label and return its view; the label is new, so ``n_uses`` is 0.

        ``annotator`` is who made it. Raises ``LabelTaken`` if a label has the same name (``force`` does not get
        past this: two labels with one name would be one too many) and ``LabelTooSimilar`` if a label has a
        close name, unless ``force`` is true (the screen asks "did you mean ...?" and, if the expert insists,
        asks again with ``force``); ``InvalidLabelName`` for an empty or too long name, and ``LabelLimit`` once
        the project has used all 254 numbers. Nothing is saved when an error is raised.
        """
        with self._uow() as work:
            found = find_project(work, self._data, project, lock=True)
            catalog = work.labels.get(found.project_id)
            try:
                label = catalog.create(name, annotator, self._clock.now(), force=force)
            except LabelExists as taken:
                raise LabelTaken(self._shown(work, found.project_id, taken.label)) from taken
            except LabelNearMatch as similar:
                raise LabelTooSimilar([self._shown(work, found.project_id, candidate)
                                       for candidate in similar.candidates]) from similar
            work.labels.save(catalog)
            work.commit()
        return label_view(label, 0)

    def rename(self, project: str, label_id: int, name: str) -> dict:
        """Give a label a new name and return its view.

        The number and the colour stay, the old name goes to the label's history, and every annotation that
        uses the label shows the new name (they point to the number). A name that differs from the old one only
        in case, accents or spacing is fine (fixing a badly written name is what renaming is for) and the same
        name changes nothing. A close name is not questioned: there is no way to insist. Raises ``LabelTaken``
        (with the view of the *other* label) if another label has the name, ``InvalidLabelName`` and
        ``UnknownLabel``.
        """
        with self._uow() as work:
            found = find_project(work, self._data, project, lock=True)
            catalog = work.labels.get(found.project_id)
            try:
                label = catalog.rename(label_id, name)
            except LabelExists as taken:
                raise LabelTaken(self._shown(work, found.project_id, taken.label)) from taken
            answer = self._shown(work, found.project_id, label)       # counted now, while the lock is held
            work.labels.save(catalog)
            work.commit()
        return answer

    def delete(self, project: str, label_id: int) -> dict:
        """Delete a label that no annotation uses, and return its view as it was.

        An annotation that was deleted still uses its label (it stays in the database with its history), so a
        label is free to go only when ``n_uses`` is 0. Raises ``LabelInUse`` otherwise and ``UnknownLabel`` for a
        number the project does not have. The number is not given to a later label.
        """
        with self._uow() as work:
            found = find_project(work, self._data, project, lock=True)
            catalog = work.labels.get(found.project_id)
            uses = work.images.count_label_uses(found.project_id, label_id)     # under the lock, before the rule
            label = catalog.delete(label_id, uses)
            work.labels.save(catalog)
            work.commit()
        return label_view(label, uses)

    # Last, because inside the class body the name "list" means this method from here on.
    def list(self, project: str) -> list[dict]:
        """The project's labels as views, in the order of the picker.

        The labels used most recently come first and the unused ones last, the newer label first when two are
        level (``Queries.label_listing``). A new project has none.
        """
        with self._uow() as work:
            found = find_project(work, self._data, project)
        return self._queries.label_listing(found.project_id)

    @staticmethod
    def _shown(work: UnitOfWork, project_id: int, label: Label) -> dict:
        """The view of a label, with its uses counted now, in the unit of work that is holding the lock."""
        return label_view(label, work.images.count_label_uses(project_id, label.label_id))
