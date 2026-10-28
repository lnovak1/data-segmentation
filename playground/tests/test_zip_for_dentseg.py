import zipfile

from tools.zip_for_dentseg import make_zips


def test_entries_use_forward_slashes_and_six_digit_ids(tmp_path):
    (tmp_path / "ds/JPEGImages").mkdir(parents=True)
    for name in ("000415.jpg", "notes.txt"):
        (tmp_path / "ds/JPEGImages" / name).write_bytes(b"x")
    (tmp_path / "ds/Annotations").mkdir()
    (tmp_path / "ds/Annotations/000415.xml").write_text("<a/>")
    counts = make_zips(tmp_path / "ds", tmp_path / "out")
    with zipfile.ZipFile(tmp_path / "out/JPEGImages.zip") as z:
        assert z.namelist() == ["JPEGImages/000415.jpg"] and z.infolist()[0].compress_type == zipfile.ZIP_STORED
    assert counts == {"JPEGImages.zip": 1, "Annotations.zip": 1}
