import hashlib

from segstudy.hashing import ids_sha256, sha256_file, sha256_text


def test_sha256_file_matches_hashlib(tmp_path):
    path = tmp_path / "blob.bin"
    path.write_bytes(b"caries" * 1000)
    assert sha256_file(path) == hashlib.sha256(b"caries" * 1000).hexdigest()


def test_sha256_text_is_utf8():
    assert sha256_text("ção") == hashlib.sha256("ção".encode()).hexdigest()


def test_ids_sha256_ignores_order_but_not_content():
    assert ids_sha256(["b", "a", "c"]) == ids_sha256(["c", "b", "a"]) == sha256_text("a\nb\nc")
    assert ids_sha256(["a", "b"]) != ids_sha256(["a", "b", "c"])
