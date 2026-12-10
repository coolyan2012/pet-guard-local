"""Polygon hits and the anchor used for zone membership."""

from pet_guard.events import Detection
from pet_guard.geometry import Zone, anchor_xy, point_in_polygon, zones_containing

SQUARE = ((0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0))
# Rectangle with a bite taken out of the right side between y=1 and y=2.
NOTCH = (
    (0.0, 0.0),
    (3.0, 0.0),
    (3.0, 1.0),
    (1.0, 1.0),
    (1.0, 2.0),
    (3.0, 2.0),
    (3.0, 3.0),
    (0.0, 3.0),
)


def test_square_inside_and_outside():
    assert point_in_polygon(0.5, 0.5, SQUARE)
    assert not point_in_polygon(1.5, 0.5, SQUARE)
    assert not point_in_polygon(-0.1, 0.5, SQUARE)
    assert not point_in_polygon(0.5, 1.2, SQUARE)


def test_concave_notch():
    assert point_in_polygon(0.5, 1.5, NOTCH)
    assert point_in_polygon(2.0, 0.5, NOTCH)
    assert point_in_polygon(2.0, 2.5, NOTCH)
    assert not point_in_polygon(2.0, 1.5, NOTCH)
    assert not point_in_polygon(4.0, 1.0, NOTCH)


def test_short_polygon_is_never_inside():
    assert not point_in_polygon(0.0, 0.0, ((0.0, 0.0), (1.0, 1.0)))


def test_bottom_center_and_center_disagree_on_a_low_zone():
    box = (0.0, 0.0, 20.0, 40.0)
    assert anchor_xy(box, 100, 100, "bottom_center") == (0.1, 0.4)
    assert anchor_xy(box, 100, 100, "center") == (0.1, 0.2)
    zone = Zone(
        "rug",
        "bowl",
        ((0.0, 0.3), (0.3, 0.3), (0.3, 0.5), (0.0, 0.5)),
    )
    detection = Detection("cat", 0.9, box)
    feet = zones_containing(detection.xyxy, [zone], 100, 100, "bottom_center")
    middle = zones_containing(detection.xyxy, [zone], 100, 100, "center")
    assert [item.name for item in feet] == ["rug"]
    assert middle == []


def test_pixel_polygon_is_scaled_by_the_frame():
    zone = Zone(
        "mat",
        "bowl",
        ((40.0, 40.0), (80.0, 40.0), (80.0, 90.0), (40.0, 90.0)),
    )
    inside = Detection("dog", 0.8, (50.0, 50.0, 60.0, 70.0))
    outside = Detection("dog", 0.8, (10.0, 10.0, 20.0, 20.0))
    assert zones_containing(inside.xyxy, [zone], 100, 100, "center")[0].name == "mat"
    assert zones_containing(outside.xyxy, [zone], 100, 100, "center") == []


def test_one_box_can_fall_in_overlapping_zones():
    left = Zone("left", "bowl", ((0.0, 0.0), (0.7, 0.0), (0.7, 1.0), (0.0, 1.0)))
    right = Zone("right", "no_go", ((0.3, 0.0), (1.0, 0.0), (1.0, 1.0), (0.3, 1.0)))
    box = Detection("cat", 0.5, (40.0, 40.0, 60.0, 60.0))
    names = [zone.name for zone in zones_containing(box.xyxy, [left, right], 100, 100, "center")]
    assert names == ["left", "right"]
