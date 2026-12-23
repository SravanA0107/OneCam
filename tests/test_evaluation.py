"""The evaluation maths on small hand-checked cases. No server needed."""
import pytest

from evaluation import box_stability as st
from evaluation import evaluate as ev

A, B, FAR = [0, 0, .4, .4], [.5, .5, .9, .9], [.0, .6, .2, .9]


def pred(name, confidence, box):
    return {"class": name, "confidence": confidence, "box": box}


def test_a_second_box_on_the_same_object_is_false():
    assert ev.match([pred("person", .9, A), pred("person", .8, A)], [A]) == [(.9, True), (.8, False)]


def test_average_precision():
    assert ev.average_precision([(.9, True), (.8, True)], 2) == 1.0
    assert ev.average_precision([(.9, True), (.8, False), (.7, True)], 2) == pytest.approx((1 + 2 / 3) / 2)
    assert ev.average_precision([], 3) == 0 and ev.average_precision([(.9, False)], 0) is None


def test_class_scores_use_the_operating_confidence():
    images = [([pred("person", .9, A), pred("person", .4, B), pred("person", .6, FAR)], {"person": [A, B]})]
    s = ev.class_scores(images, "person", .5)
    assert (s["objects"], s["found"], s["false_boxes"]) == (2, 1, 1)


def test_a_weak_dirty_box_decides_the_hand():
    truth = {"dirty_hand": [A], "clean_hand": [B]}
    images = [([pred("clean_hand", .6, A), pred("dirty_hand", .35, A), pred("dirty_hand", .2, B)], truth)]
    assert ev.hand_decisions(images, .5, .6, False) == {
        "hands_found": [1, 2], "dirty_hands_called_dirty": [1, 1], "clean_hands_called_dirty": [0, 1]}
    assert ev.hand_decisions(images, .5, 1.0, False)["dirty_hands_called_dirty"] == [0, 1]


def test_a_hand_that_never_reaches_the_confidence_is_not_counted():
    images = [([pred("clean_hand", .4, A), pred("dirty_hand", .45, A)], {"dirty_hand": [A], "clean_hand": []})]
    assert ev.hand_decisions(images, .5, .6, False)["dirty_hands_called_dirty"] == [0, 1]


def test_a_dirt_mark_inside_a_clean_hand_box_counts_only_for_the_operator_rule():
    images = [([pred("clean_hand", .9, A), pred("dirt_mark", .6, [.1, .1, .2, .2])], {"dirty_hand": [A], "clean_hand": []})]
    assert ev.hand_decisions(images, .5, .6, False)["dirty_hands_called_dirty"] == [0, 1]
    assert ev.hand_decisions(images, .5, .6, True)["dirty_hands_called_dirty"] == [1, 1]


def frame(*boxes, zone="CLEAR"):
    return {"boxes": [{"cls": c, "conf": 0.9, "id": 1, "xyxy": b} for c, b in boxes], "zone": zone}


def test_metrics_count_dropout_flip_and_ghost():
    a, clip = [100, 100, 200, 200], {"group": "hand", "frames": ["p"] * 5 + [None] * 3}
    res = [frame(("clean_hand", a)), frame(), frame(("clean_hand", a)), frame(("dirty_hand", a)),
           frame(("clean_hand", a)), frame(("clean_hand", a)), frame(("clean_hand", a)), frame()]
    m = st.clip_metrics(clip, res)
    assert (m["events"], m["flips"], m["ghost_frames"]) == (2, 2, 2)


def test_switch_latency_counts_from_first_dirty_frame():
    a, clip = [0, 0, 50, 50], {"group": "hand", "switch": 2, "frames": ["a"] * 2 + ["b"] * 4}
    res = [frame(("clean_hand", a))] * 4 + [frame(("dirty_hand", a))] * 2
    assert st.clip_metrics(clip, res)["switch_frames"] == 3
