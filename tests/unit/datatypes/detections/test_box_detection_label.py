"""How the label class that a log names is found."""

import pytest

from py123d.datatypes.detections.box_detection_label import resolve_box_detection_label_class


def test_a_label_class_of_a_package_that_is_not_installed_is_found_by_its_name():
    from py123d.parser.registry import KesaiBoxDetectionLabel

    # label logs of kesai-labs/autolabeler name the labeler's own copy of the class list
    assert resolve_box_detection_label_class("not_installed.labels.KesaiBoxDetectionLabel") is KesaiBoxDetectionLabel


def test_a_label_class_nobody_knows_is_an_error():
    with pytest.raises(ValueError, match="not_installed.labels.UnknownLabel"):
        resolve_box_detection_label_class("not_installed.labels.UnknownLabel")
