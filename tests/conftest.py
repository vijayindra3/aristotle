from pathlib import Path

import pytest

ANNOTATION = """<annotation>
  <filename>{name}.jpg</filename>
  <size><width>{w}</width><height>{h}</height><depth>3</depth></size>
  {objects}
</annotation>
"""

OBJECT = """<object>
    <name>{cls}</name><difficult>{difficult}</difficult>
    <bndbox><xmin>{x1}</xmin><ymin>{y1}</ymin><xmax>{x2}</xmax><ymax>{y2}</ymax></bndbox>
  </object>"""


def make_object(cls, x1, y1, x2, y2, difficult=0):
    return OBJECT.format(cls=cls, x1=x1, y1=y1, x2=x2, y2=y2, difficult=difficult)


@pytest.fixture
def voc_root(tmp_path: Path) -> Path:
    """A two-image fake VOC2007 tree."""
    base = tmp_path / "VOC2007"
    (base / "Annotations").mkdir(parents=True)
    (base / "ImageSets" / "Main").mkdir(parents=True)

    first = ANNOTATION.format(
        name="000001", w=500, h=375,
        objects="\n".join([
            make_object("dog", 49, 12, 250, 300),
            make_object("person", 10, 20, 110, 220, difficult=1),
            make_object("unicorn", 1, 1, 5, 5),  # not a VOC class: must be ignored
        ]),
    )
    second = ANNOTATION.format(name="000002", w=640, h=480, objects=make_object("cat", 100, 100, 400, 400))
    (base / "Annotations" / "000001.xml").write_text(first)
    (base / "Annotations" / "000002.xml").write_text(second)
    (base / "ImageSets" / "Main" / "test.txt").write_text("000001\n000002\n")
    return tmp_path
