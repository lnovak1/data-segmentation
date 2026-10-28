import csv
import json

from tools.set_aside_similar import review_page_pairs, similar_groups, split_sizes, write_set_aside

ROWS = [  # candidates.csv rows, ranked by inliers like dentseg's
    {"a": "000001", "b": "000002", "cosine": "0.99", "phash_distance": "20", "inliers": "900"},
    {"a": "000002", "b": "000003", "cosine": "0.98", "phash_distance": "20", "inliers": "60"},
    {"a": "000004", "b": "000005", "cosine": "0.97", "phash_distance": "20", "inliers": "15"},
    {"a": "000006", "b": "000007", "cosine": "0.90", "phash_distance": "13", "inliers": "14"},  # neither rule
    {"a": "000008", "b": "000009", "cosine": "0.90", "phash_distance": "12", "inliers": "3"},  # hash rule
]


def test_review_page_pairs_follow_dentseg_sheet_rule_and_cap():
    assert [(r["a"], r["b"]) for r in review_page_pairs(ROWS)] == [
        ("000001", "000002"), ("000002", "000003"), ("000004", "000005"), ("000008", "000009")]
    assert len(review_page_pairs(ROWS, max_pairs=2)) == 2


def test_similar_groups_are_connected_components():
    assert similar_groups(review_page_pairs(ROWS, max_pairs=3)) == [["000001", "000002", "000003"], ["000004", "000005"]]


def test_split_sizes_keep_the_paper_ratios():
    assert split_sizes(4204) == (841, 420) and split_sizes(6000) == (1200, 600)


def test_write_set_aside_lists_images_and_groups_only_the_rest(tmp_path):
    ids = [f"00000{i}" for i in range(1, 10)]
    (tmp_path / "boxes.json").write_text(json.dumps({i: [] for i in ids}))
    rule = {"name": "review page", "max_pairs": 3}
    summary = write_set_aside(tmp_path, review_page_pairs(ROWS, max_pairs=3), rule)
    aside = json.loads((tmp_path / "set_aside.json").read_text())
    assert aside["rule"] == rule and aside["images"] == ["000001", "000002", "000003", "000004", "000005"]
    assert [p["inliers"] for p in aside["pairs"]] == [900, 60, 15] and len(aside["groups"]) == 2
    groups = json.loads((tmp_path / "groups.json").read_text())
    assert sorted(groups) == ["000006", "000007", "000008", "000009"] and all(groups[i] == i for i in groups)
    assert summary == {"images": 9, "set_aside": 5, "remaining": 4}


def test_reads_candidates_csv(tmp_path):
    from tools.set_aside_similar import read_candidates
    (tmp_path / "grouping").mkdir()
    with (tmp_path / "grouping/candidates.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(ROWS[0]))
        w.writeheader()
        w.writerows(ROWS)
    assert read_candidates(tmp_path) == ROWS
