"""Tests for Pascal VOC parsing and safe archive iteration (dentseg.data.voc)."""
from dentseg.data.voc import IMAGE_MEMBER, Box, clip_box, iter_archive_members, parse_voc_xml


def test_iter_members_ignores_unsafe_names(synthetic_archives):
    ids = sorted(i for i, _ in iter_archive_members(synthetic_archives / "JPEGImages.zip", IMAGE_MEMBER))
    assert ids == ["000001", "000002", "000003", "000004", "000005", "000006"]


def test_parse_voc_reads_boxes_in_order():
    xml = (b"<annotation><size><width>260</width><height>100</height></size>"
           b"<object><name>Decay</name><bndbox><xmin>10</xmin><ymin>20</ymin><xmax>30.4</xmax><ymax>40</ymax></bndbox></object>"
           b"<object><name>Decay</name><bndbox><xmin>50</xmin><ymin>5</ymin><xmax>60</xmax><ymax>15</ymax></bndbox></object></annotation>")
    rec = parse_voc_xml(xml, "000002")
    assert (rec.xml_width, rec.xml_height) == (260, 100)
    assert rec.boxes == (Box("000002_b00", 10, 20, 30, 40), Box("000002_b01", 50, 5, 60, 15))


def test_clip_box_cases():
    assert clip_box(Box("x_b00", 190, 10, 230, 20), 200, 100) == Box("x_b00", 190, 10, 200, 20)
    assert clip_box(Box("x_b01", 50, 10, 50, 20), 200, 100) is None
    assert clip_box(Box("x_b02", -5, -5, 10, 10), 200, 100) == Box("x_b02", 0, 0, 10, 10)
