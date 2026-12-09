from py123d.datatypes.detections.box_detection_label import (
    BoxDetectionLabel,
    DefaultBoxDetectionLabel,
    register_box_detection_label,
)


@register_box_detection_label
class ROADWork4DBoxDetectionLabel(BoxDetectionLabel):
    """Source category IDs in the ROADWork4D release manifest."""

    VEHICLE = 0
    PEDESTRIAN = 1
    CONE = 2
    DRUM = 3
    BARRICADE = 4
    BARRIER = 5
    VERTICAL_PANEL = 6
    TUBULAR_MARKER = 7
    ARROW_BOARD = 8
    TEMPORARY_TRAFFIC_CONTROL_SIGN = 9
    TEMPORARY_TRAFFIC_CONTROL_MESSAGE_BOARD = 10

    def to_default(self) -> DefaultBoxDetectionLabel:
        mapping = {
            self.VEHICLE: DefaultBoxDetectionLabel.VEHICLE,
            self.PEDESTRIAN: DefaultBoxDetectionLabel.PERSON,
            self.CONE: DefaultBoxDetectionLabel.TRAFFIC_CONE,
            self.DRUM: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            self.BARRICADE: DefaultBoxDetectionLabel.BARRIER,
            self.BARRIER: DefaultBoxDetectionLabel.BARRIER,
            self.VERTICAL_PANEL: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            self.TUBULAR_MARKER: DefaultBoxDetectionLabel.GENERIC_OBJECT,
            self.ARROW_BOARD: DefaultBoxDetectionLabel.TRAFFIC_SIGN,
            self.TEMPORARY_TRAFFIC_CONTROL_SIGN: DefaultBoxDetectionLabel.TRAFFIC_SIGN,
            self.TEMPORARY_TRAFFIC_CONTROL_MESSAGE_BOARD: DefaultBoxDetectionLabel.TRAFFIC_SIGN,
        }
        return mapping[self]
