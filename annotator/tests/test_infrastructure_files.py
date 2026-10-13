"""Tests for annotator.infrastructure.files: writing a file so that it appears whole, under a name nobody had.

Two features of the program make files that other people read while the server runs: the COCO export
(``FileExportStore``) and the database backup (``PgBackupRunner``). Both have the same two promises, so they share the
one helper that keeps them (``write_then_publish``), and this is where the helper is tested:

* **It appears whole.** The bytes are written under a hidden temporary name in the same folder, and the finished file
  is then given its real name in one step. A person who lists the folder while another writes never sees half a file.
* **It never overwrites.** The real name is the first of the names offered that is free, and the claim is atomic, so two
  writers at the same moment cannot both take one.

There are two ways to give the name. A *hard link* (``os.link``) adds the name to a file that is already complete, and
fails if the name exists: it is the way that is whole at birth. Some file systems (a folder shared with a virtual
machine, a USB stick) refuse hard links; there the name is *claimed* by creating it empty (``O_EXCL``) and the finished
file is renamed over it, which is atomic too but leaves the name empty for the length of one rename. Both are tested
here, with the same tests: a test that needs the second way makes ``os.link`` fail, as such a file system does.

The tests use a folder in ``tmp_path`` only, no database. (The export store, which uses the helper, is tested in
``test_infrastructure_coco.py``, and the backup runner in ``test_infrastructure_pg_backup.py``.)
"""

import errno
import os
import stat
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import islice
from pathlib import Path

import pytest

from annotator.infrastructure.files import numbered_names, write_then_publish


def write_bytes(payload: bytes):
    """A writer for ``write_then_publish``: puts ``payload`` into the temporary file."""
    return lambda temporary: temporary.write_bytes(payload)


def refuse_hard_links(monkeypatch, code: int = errno.EPERM) -> None:
    """Make ``os.link`` fail as it does on a file system without hard links."""
    def refused(*arguments, **keywords):
        raise OSError(code, os.strerror(code))

    monkeypatch.setattr(os, "link", refused)


@pytest.fixture(params=["hard links", "no hard links"])
def way(request, monkeypatch) -> str:
    """Run the test twice: where ``os.link`` works, and where it is refused (the name is claimed instead)."""
    if request.param == "no hard links":
        refuse_hard_links(monkeypatch)
    return request.param


def names_in(folder: Path) -> list[str]:
    """Everything in the folder, hidden files included, sorted."""
    return sorted(path.name for path in folder.iterdir())


# --------------------------------------------------------------------------- the names


def test_numbered_names_are_the_plain_name_then_2_3_and_so_on():
    assert list(islice(numbered_names("manual-20261012-181500Z", ".dump"), 4)) == [
        "manual-20261012-181500Z.dump", "manual-20261012-181500Z-2.dump",
        "manual-20261012-181500Z-3.dump", "manual-20261012-181500Z-4.dump"]


# --------------------------------------------------------------------------- appearing whole


def test_the_file_appears_under_its_name_with_every_byte_and_nothing_else_is_left(tmp_path, way):
    final = write_then_publish(tmp_path, ["a.bin"], write_bytes(b"every byte"))

    assert final == tmp_path / "a.bin"
    assert final.read_bytes() == b"every byte"
    assert names_in(tmp_path) == ["a.bin"]                       # the temporary name is gone


def test_the_name_is_given_by_a_hard_link_to_a_file_that_is_already_complete(tmp_path, monkeypatch):
    # "Complete at birth": nobody who lists the folder can see the name before the last byte is written. So at the
    # moment the name is made, the file it names must hold everything already and the name must be free.
    payload = b"x" * 4096
    seen = []
    real_link = os.link

    def watched_link(source, destination, *arguments, **keywords):
        seen.append((Path(source).read_bytes() == payload, not os.path.lexists(destination)))
        return real_link(source, destination, *arguments, **keywords)

    monkeypatch.setattr(os, "link", watched_link)

    write_then_publish(tmp_path, ["a.bin"], write_bytes(payload))

    assert seen == [(True, True)]


def test_where_hard_links_are_refused_the_name_is_claimed_and_the_finished_file_put_over_it(tmp_path, monkeypatch):
    refuse_hard_links(monkeypatch)
    events = []
    real_open, real_replace = os.open, os.replace

    def watched_open(path, flags, *arguments, **keywords):
        if Path(path).name == "a.bin":
            events.append(("claim", bool(flags & os.O_EXCL)))             # the claim must fail if the name exists
        return real_open(path, flags, *arguments, **keywords)

    def watched_replace(source, destination, *arguments, **keywords):
        events.append(("replace", Path(destination).name))
        return real_replace(source, destination, *arguments, **keywords)

    monkeypatch.setattr(os, "open", watched_open)
    monkeypatch.setattr(os, "replace", watched_replace)

    final = write_then_publish(tmp_path, ["a.bin"], write_bytes(b"whole"))

    assert events == [("claim", True), ("replace", "a.bin")]
    assert final.read_bytes() == b"whole" and names_in(tmp_path) == ["a.bin"]


@pytest.mark.parametrize("code", [errno.EPERM, errno.EXDEV, errno.ENOTSUP, errno.EOPNOTSUPP])
def test_every_way_a_file_system_says_no_to_hard_links_falls_back_to_the_claim(tmp_path, monkeypatch, code):
    refuse_hard_links(monkeypatch, code)

    final = write_then_publish(tmp_path, ["a.bin"], write_bytes(b"whole"))

    assert final.read_bytes() == b"whole" and names_in(tmp_path) == ["a.bin"]


@pytest.mark.parametrize("code", [errno.EACCES, errno.ENOSPC, errno.EIO])
def test_any_other_failure_of_the_link_is_a_failure_not_a_reason_to_try_the_claim(tmp_path, monkeypatch, code):
    # "Permission denied" for the folder, "no space", a failing disk: the claim would fail the same way, and trying it
    # would only hide what the link said.
    refuse_hard_links(monkeypatch, code)

    with pytest.raises(OSError) as caught:
        write_then_publish(tmp_path, ["a.bin"], write_bytes(b"whole"))

    assert caught.value.errno == code
    assert names_in(tmp_path) == []


# --------------------------------------------------------------------------- never overwriting


def test_a_name_that_is_taken_is_never_overwritten(tmp_path, way):
    (tmp_path / "a.bin").write_bytes(b"an earlier file")

    with pytest.raises(FileExistsError):
        write_then_publish(tmp_path, ["a.bin"], write_bytes(b"new"))

    assert (tmp_path / "a.bin").read_bytes() == b"an earlier file"
    assert names_in(tmp_path) == ["a.bin"]                         # and no temporary file or held name is left


def test_the_first_free_name_of_those_offered_is_taken(tmp_path, way):
    (tmp_path / "a.bin").write_bytes(b"first")
    (tmp_path / "a-2.bin").write_bytes(b"second")

    final = write_then_publish(tmp_path, numbered_names("a", ".bin"), write_bytes(b"third"))

    assert final.name == "a-3.bin"
    assert [(tmp_path / name).read_bytes() for name in ("a.bin", "a-2.bin", "a-3.bin")] == [
        b"first", b"second", b"third"]


def test_the_writer_runs_once_however_many_names_are_taken(tmp_path, way):
    # A backup takes seconds to write: a name that is taken must cost a link that fails, not another backup.
    for name in ("a.bin", "a-2.bin", "a-3.bin"):
        (tmp_path / name).write_bytes(b"earlier")
    runs = []

    def writer(temporary: Path) -> None:
        runs.append(temporary)
        temporary.write_bytes(b"new")

    write_then_publish(tmp_path, numbered_names("a", ".bin"), writer)

    assert len(runs) == 1


def test_a_symbolic_link_that_has_the_name_counts_as_taken(tmp_path, way):
    (tmp_path / "a.bin").symlink_to(tmp_path / "nowhere")          # a link whose target is not there

    final = write_then_publish(tmp_path, numbered_names("a", ".bin"), write_bytes(b"x"))

    assert final.name == "a-2.bin"
    assert os.path.islink(tmp_path / "a.bin")


def test_several_writers_at_the_same_moment_get_a_file_each_and_every_file_is_whole(tmp_path, way):
    # The export button and the command, or two clicks: the name is claimed atomically, never looked at and then used.
    start = threading.Barrier(8)

    def publish(number: int) -> str:
        start.wait()
        return write_then_publish(tmp_path, numbered_names("x", ".bin"), write_bytes(bytes([number]) * 1000)).name

    with ThreadPoolExecutor(max_workers=8) as pool:
        names = list(pool.map(publish, range(8)))

    assert len(set(names)) == 8 and sorted(names) == sorted(names_in(tmp_path))
    assert sorted((tmp_path / name).read_bytes()[0] for name in names) == list(range(8))
    assert all(len((tmp_path / name).read_bytes()) == 1000 for name in names)


# --------------------------------------------------------------------------- the temporary file


def test_the_temporary_file_is_hidden_in_the_same_folder_and_exists_before_the_writer_runs(tmp_path):
    # Same folder: the final step must stay on one file system (a link or a rename cannot cross two). Hidden: a
    # listing of the folder (the admin's list of backups) does not show it. Made before the writer runs: a folder
    # that cannot be written is found out here, in the system's words, and not in the words of a program the writer
    # runs (pg_dump).
    seen = {}

    def writer(temporary: Path) -> None:
        seen.update(parent=temporary.parent, name=temporary.name, size=temporary.stat().st_size)
        temporary.write_bytes(b"x")

    write_then_publish(tmp_path, ["a.bin"], writer)

    assert seen["parent"] == tmp_path
    assert seen["name"].startswith(".") and seen["name"].endswith(".tmp")
    assert seen["size"] == 0


def test_the_file_can_be_read_by_the_group_and_by_others_as_by_the_owner(tmp_path, way):
    # The server runs as one user and the person who reads the files as another (the host's): a private temporary
    # file (mode 600) must not give its mode to the export or the backup. What the umask of this process takes away is
    # seen on a file made with every right: the file is 644 less the same.
    probe = tmp_path / "probe"
    os.close(os.open(probe, os.O_CREAT | os.O_WRONLY, 0o666))
    folder = tmp_path / "files"

    final = write_then_publish(folder, ["a.bin"], write_bytes(b"x"))

    assert stat.S_IMODE(final.stat().st_mode) == stat.S_IMODE(probe.stat().st_mode) & 0o644


# --------------------------------------------------------------------------- a writer that died

LEFTOVER = ".manual-20261012-181500Z.dump.0123456789abcdef0123456789abcdef.tmp"          # the shape of a temporary name


def age(path: Path, seconds: float) -> None:
    """Make the file look as if it was last written ``seconds`` ago."""
    then = time.time() - seconds
    os.utime(path, (then, then))


def test_the_leftover_of_a_writer_that_died_is_removed_when_the_next_file_is_written(tmp_path, way):
    # `docker compose stop` sends SIGTERM and, ten seconds later, SIGKILL: a backup that is being written then leaves
    # its hidden temporary file, as big as the database, and nothing would ever remove it.
    leftover = tmp_path / LEFTOVER
    leftover.write_bytes(b"half a dump")
    age(leftover, 2 * 3600)

    write_then_publish(tmp_path, ["a.bin"], write_bytes(b"x"))

    assert names_in(tmp_path) == ["a.bin"]


def test_only_old_temporary_files_are_taken_for_leftovers(tmp_path):
    # Another writer may be at work at this moment (the button and the command): its file is young. And only files of
    # the shape of our temporary names go: a hidden file somebody else left there is none of our business.
    young = tmp_path / ".auto-20261012-181500Z.dump.fedcba9876543210fedcba9876543210.tmp"
    young.write_bytes(b"being written now")
    age(young, 60)
    old_but_not_ours = [tmp_path / ".DS_Store", tmp_path / "notes.tmp", tmp_path / ".x.tmp",
                        tmp_path / ".manual-x.dump.not-a-random-name.tmp"]
    for path in old_but_not_ours:
        path.write_bytes(b"x")
        age(path, 10 * 3600)
    a_folder = tmp_path / LEFTOVER.replace("0123", "4567")
    a_folder.mkdir()
    age(a_folder, 10 * 3600)

    write_then_publish(tmp_path, ["a.bin"], write_bytes(b"x"))

    assert names_in(tmp_path) == sorted([young.name, "a.bin", a_folder.name, *(path.name for path in old_but_not_ours)])


def test_a_folder_that_cannot_be_read_is_left_to_the_write_that_follows(tmp_path, unreadable):
    # The sweep is a courtesy: a folder it cannot look into is the write's to report (as a PermissionError), not the sweep's.
    folder = tmp_path / "files"
    folder.mkdir()
    unreadable(folder)

    with pytest.raises(PermissionError):
        write_then_publish(folder, ["a.bin"], write_bytes(b"x"))


# --------------------------------------------------------------------------- when something goes wrong


def test_a_writer_that_fails_leaves_nothing_and_its_error_goes_up(tmp_path, way):
    def writer(temporary: Path) -> None:
        temporary.write_bytes(b"half")
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    with pytest.raises(OSError, match="No space left"):
        write_then_publish(tmp_path, ["a.bin"], writer)

    assert names_in(tmp_path) == []


def test_a_writer_that_is_interrupted_leaves_nothing_either(tmp_path):
    # Ctrl+C in the middle of a backup is not an OSError, and it must not leave a half file in the folder.
    def writer(temporary: Path) -> None:
        temporary.write_bytes(b"half")
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        write_then_publish(tmp_path, ["a.bin"], writer)

    assert names_in(tmp_path) == []


def test_when_the_file_cannot_be_put_in_place_after_the_name_was_claimed_the_claim_is_given_back(
        tmp_path, monkeypatch):
    refuse_hard_links(monkeypatch)

    def full_disk(*arguments, **keywords):
        raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))

    monkeypatch.setattr(os, "replace", full_disk)

    with pytest.raises(OSError, match="No space left"):
        write_then_publish(tmp_path, ["a.bin"], write_bytes(b"whole"))

    assert names_in(tmp_path) == []                       # neither the temporary file nor an empty file with the name


def test_when_the_name_cannot_be_claimed_after_the_file_was_written_nothing_is_left(tmp_path, monkeypatch):
    # The temporary file was made and written; only claiming the name fails. (os.open is made to fail for the final
    # name only: failing the open of the temporary file as well would test another path.)
    refuse_hard_links(monkeypatch)
    real_open = os.open

    def claim_fails(path, flags, *arguments, **keywords):
        if not str(path).endswith(".tmp"):
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return real_open(path, flags, *arguments, **keywords)

    monkeypatch.setattr(os, "open", claim_fails)
    written = []

    with pytest.raises(OSError, match="No space left"):
        write_then_publish(tmp_path, ["a.bin"], lambda temporary: (temporary.write_bytes(b"whole"), written.append(1)))

    assert written == [1]                                  # the file was written; it is the claim that failed
    assert names_in(tmp_path) == []


def test_a_folder_that_cannot_be_written_is_a_permission_error_and_leaves_nothing(tmp_path, unwritable):
    folder = tmp_path / "files"
    folder.mkdir()
    unwritable(folder)
    ran = []

    with pytest.raises(PermissionError):
        write_then_publish(folder, ["a.bin"], lambda temporary: ran.append(temporary))

    assert ran == []                                       # the writer was never asked to write into a folder that refuses
    assert names_in(folder) == []


def test_a_folder_that_is_not_there_is_made_but_not_when_it_cannot_be(tmp_path, unwritable):
    final = write_then_publish(tmp_path / "a" / "b", ["x.bin"], write_bytes(b"x"))
    assert final == tmp_path / "a" / "b" / "x.bin" and final.read_bytes() == b"x"

    closed = tmp_path / "closed"
    closed.mkdir()
    unwritable(closed)
    with pytest.raises(PermissionError):
        write_then_publish(closed / "inside", ["x.bin"], write_bytes(b"x"))
    assert names_in(closed) == []                          # not even the folder


def test_no_name_at_all_is_a_mistake_of_the_caller(tmp_path):
    with pytest.raises(ValueError, match="name"):
        write_then_publish(tmp_path, [], write_bytes(b"x"))
    assert names_in(tmp_path) == []
