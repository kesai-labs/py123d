import importlib
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from py123d.common.utils.dependencies import check_dependencies
from py123d.datatypes import CameraID, LidarFeature
from py123d.parser.wod.utils.wod_constants import WOD_PERCEPTION_CAMERA_IDS, WOD_PERCEPTION_LIDAR_IDS

check_dependencies(modules=["tensorflow"], optional_name="waymo")
import tensorflow as tf

# The Waymo protos must be loaded in the order of their dependencies before dataset_pb2 (as the parser does), so that
# this module can also be imported first, e.g. when a log stored as paths is read in a new process.
for _proto in ("vector_pb2", "keypoint_pb2", "label_pb2", "map_pb2"):
    importlib.import_module(f"py123d.parser.wod.waymo_open_dataset.protos.{_proto}")
from py123d.parser.wod.waymo_open_dataset.protos import dataset_pb2
from py123d.parser.wod.waymo_open_dataset.utils import frame_utils
from py123d.parser.wod.waymo_open_dataset.utils.frame_utils import parse_range_image_and_camera_projection


def _get_frame_at_iteration(filepath: Path, iteration: int) -> Optional[dataset_pb2.Frame]:
    """Helper function to load a Waymo Frame at a specific iteration from a TFRecord file."""
    dataset = tf.data.TFRecordDataset(str(filepath), compression_type="")

    frame: Optional[dataset_pb2.Frame] = None
    for i, data in enumerate(dataset):
        if i == iteration:
            frame = dataset_pb2.Frame()
            frame.ParseFromString(data.numpy())
            break
    return frame


def load_jpeg_binary_from_tf_record_file(
    tf_record_path: Path,
    iteration: int,
    pinhole_camera_type: CameraID,
) -> Optional[bytes]:
    """Loads the JPEG binary of a specific pinhole camera from a Waymo TFRecord file at a given iteration."""
    frame = _get_frame_at_iteration(tf_record_path, iteration)
    assert frame is not None, f"Frame at iteration {iteration} not found in Waymo file: {tf_record_path}"

    jpeg_binary: Optional[bytes] = None
    for image_proto in frame.images:
        camera_type = WOD_PERCEPTION_CAMERA_IDS[image_proto.name]
        if camera_type == pinhole_camera_type:
            jpeg_binary = image_proto.image
            break
    return jpeg_binary


def _extract_wod_perception_point_segmentation(
    frame: dataset_pb2.Frame,
    range_images: Dict,
    seg_labels: Dict,
    ri_index: int = 0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Extracts per-point semantic and instance labels aligned with ``convert_range_image_to_point_cloud``.

    The point ordering produced by :func:`frame_utils.convert_range_image_to_point_cloud` iterates the
    laser calibrations sorted by name and keeps points where ``range_image[..., 0] > 0``. This mirrors
    that exact masking and ordering so the returned per-point arrays align 1:1 with the point cloud.

    Waymo only annotates the TOP lidar; lasers without segmentation labels (and the WOD
    ``TYPE_UNDEFINED`` class) get a sentinel value of 0. Per the Waymo spec, each segmentation range
    image has two channels, ``[instance_id, semantic_class]``.

    :return: ``(semantic, instance)`` as ``(N,)`` uint8 / uint16 arrays.
    """
    semantic_arrays: list = []
    instance_arrays: list = []
    for calibration in sorted(frame.context.laser_calibrations, key=lambda c: c.name):
        range_image = range_images[calibration.name][ri_index]
        range_image_tensor = tf.reshape(tf.convert_to_tensor(value=range_image.data), range_image.shape.dims)
        range_image_mask = range_image_tensor[..., 0] > 0
        num_points = int(tf.reduce_sum(tf.cast(range_image_mask, tf.int32)).numpy())

        if calibration.name in seg_labels:
            seg_label = seg_labels[calibration.name][ri_index]
            seg_label_tensor = tf.reshape(tf.convert_to_tensor(value=seg_label.data), seg_label.shape.dims)
            point_labels = tf.gather_nd(seg_label_tensor, tf.compat.v1.where(range_image_mask)).numpy()
            instance_arrays.append(point_labels[:, 0].astype(np.uint16))
            semantic_arrays.append(point_labels[:, 1].astype(np.uint8))
        else:
            instance_arrays.append(np.zeros(num_points, dtype=np.uint16))
            semantic_arrays.append(np.zeros(num_points, dtype=np.uint8))

    return np.concatenate(semantic_arrays, axis=0), np.concatenate(instance_arrays, axis=0)


def load_wod_perception_camera_panoptic_labels(
    camera_segmentation_label,
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Decodes a WOD-Perception 2D camera panoptic label into pixel-aligned semantic + instance maps.

    Waymo stores a single panoptic PNG where ``panoptic_label = semantic * panoptic_label_divisor +
    instance`` (uint16). 123D splits it into the two pixel-aligned segmentation streams it stores as
    sibling cameras:

    - **semantic** ``(H, W)`` uint8 — ``panoptic_label // divisor``, the per-pixel class ids matching
      :class:`~py123d.parser.camera_segmentation_registry.WODPerceptionCameraSegmentationLabel`.
    - **instance** ``(H, W)`` uint16 — the raw ``panoptic_label`` kept verbatim, i.e. the packed
      ``semantic * divisor + instance`` value. Storing the packed value (as KITTI-360 does for its
      ``semanticId * 1000 + instanceId`` maps) keeps the stream self-consistent with the semantic
      sibling (``instance // divisor == semantic``), guarantees distinct objects never share an id,
      and renders ``0`` (undefined/background) as black. These are Waymo *per-image local* instance
      ids; recovering the dataset's global cross-camera/temporal identity requires
      ``instance_id_to_global_id_mapping``, which is not captured here (see
      ``WOD_PERCEPTION_MODALITY_SURVEY.md``).

    :return: ``(semantic_label, instance_label)``, or ``(None, None)`` if the frame is unannotated.
    """
    semantic_label: Optional[np.ndarray] = None
    instance_label: Optional[np.ndarray] = None
    if len(camera_segmentation_label.panoptic_label) > 0:
        divisor = int(camera_segmentation_label.panoptic_label_divisor)
        panoptic_label = tf.image.decode_png(
            camera_segmentation_label.panoptic_label, channels=1, dtype=tf.uint16
        ).numpy()[..., 0]
        semantic_label = (panoptic_label.astype(np.int64) // divisor).astype(np.uint8)
        instance_label = panoptic_label.astype(np.uint16)
    return semantic_label, instance_label


def _range_image_pixels_of_points(
    frame: dataset_pb2.Frame,
    range_images: Dict,
    ri_index: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The lidar, row and column of the range image pixel of every point of
    :func:`frame_utils.convert_range_image_to_point_cloud`.

    That function iterates the laser calibrations sorted by name and keeps the pixels with ``range > 0`` in row-major
    order (``tf.where``), which ``np.nonzero`` reproduces.

    :return: ``(lidar_ids, rows, columns)`` as ``(N,)`` uint8 / uint8 / uint16 arrays.
    """
    lidar_ids, rows, columns = [], [], []
    for calibration in sorted(frame.context.laser_calibrations, key=lambda c: c.name):
        range_image = range_images[calibration.name][ri_index]
        values = np.asarray(range_image.data, dtype=np.float32).reshape(range_image.shape.dims)
        row, column = np.nonzero(values[..., 0] > 0)
        lidar_ids.append(np.full(len(row), int(WOD_PERCEPTION_LIDAR_IDS[calibration.name]), dtype=np.uint8))
        rows.append(row.astype(np.uint8))
        columns.append(column.astype(np.uint16))
    return np.concatenate(lidar_ids), np.concatenate(rows), np.concatenate(columns)


def load_wod_perception_point_cloud_data_from_frame(
    frame: dataset_pb2.Frame,
    keep_polar_features: bool = True,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Loads Waymo Open Dataset (WOD) - Perception Lidar point clouds from a Waymo Frame object.

    The points are those of the first return of every lidar. The points of the top lidar are corrected with the pose
    of every pixel (``range_image_top_pose``), so they are in the vehicle frame at the time of the frame, as in the
    Waymo devkit. The short-range lidars have no pixel poses. Every point keeps the row (as
    :attr:`~py123d.datatypes.LidarFeature.CHANNEL`, row 0 is the highest beam) and the column
    (:attr:`~py123d.datatypes.LidarFeature.COLUMN`) of its range image pixel.
    """

    (range_images, camera_projections, seg_labels, range_image_top_pose) = parse_range_image_and_camera_projection(
        frame
    )
    points, _ = frame_utils.convert_range_image_to_point_cloud(
        frame=frame,
        range_images=range_images,
        camera_projections=camera_projections,
        range_image_top_pose=range_image_top_pose,
        keep_polar_features=keep_polar_features,
    )
    # NOTE: @DanielDauner
    # keep_polar_features=True: points have shape (N, 6) with features in order [RANGE, INTENSITY, ELONGATION, X, Y, Z]
    # keep_polar_features=False: points have shape (N, 3) with features in order [X, Y, Z]

    # Concat all lidar points.
    all_lidar_data = np.concatenate(points, axis=0)

    # The points of every lidar are the pixels of its first-return range image with a range > 0, in row-major order,
    # for the lidars sorted by name (see ``convert_range_image_to_point_cloud``). Keep the lidar, the row (the laser,
    # row 0 is the highest beam) and the column of every point.
    lidar_ids, rows, columns = _range_image_pixels_of_points(frame, range_images)
    assert len(lidar_ids) == all_lidar_data.shape[0], "Range image pixels are misaligned with the point cloud."

    # Load point cloud and other features based on whether to keep polar features or not.
    if keep_polar_features:
        point_cloud_3d = all_lidar_data[:, 3:6]  # Extract XYZ from the concatenated Lidar data.
        point_cloud_features = {
            LidarFeature.RANGE.serialize(): all_lidar_data[:, 0].astype(np.float32),
            # Waymo's intensity is mostly in [0, 1], but 0.2 to 1.2% of the points are above 1 (up to about 3.7e4,
            # retroreflectors). They are clipped to 255, as a plain cast to uint8 would wrap them around.
            LidarFeature.INTENSITY.serialize(): np.clip(all_lidar_data[:, 1] * 255, 0, 255).astype(np.uint8),
            LidarFeature.ELONGATION.serialize(): all_lidar_data[:, 2].astype(np.float32),
            LidarFeature.IDS.serialize(): lidar_ids,
        }
    else:
        point_cloud_3d = all_lidar_data[:, :3]  # Extract XYZ from the concatenated Lidar data.
        point_cloud_features = {
            LidarFeature.IDS.serialize(): lidar_ids,
        }
    point_cloud_features[LidarFeature.CHANNEL.serialize()] = rows
    point_cloud_features[LidarFeature.COLUMN.serialize()] = columns

    # Per-point 3D semantic segmentation, only on frames Waymo annotated (sparse). The TOP-only seg
    # labels are placed at their points; all other points keep the sentinel class 0 (TYPE_UNDEFINED).
    if seg_labels:
        semantic, instance = _extract_wod_perception_point_segmentation(frame, range_images, seg_labels)
        assert semantic.shape[0] == point_cloud_3d.shape[0], (
            "Per-point segmentation labels are misaligned with the point cloud."
        )
        point_cloud_features[LidarFeature.SEMANTIC.serialize()] = semantic
        point_cloud_features[LidarFeature.INSTANCE.serialize()] = instance

    return point_cloud_3d, point_cloud_features


def load_wod_perception_point_cloud_data_from_path(
    tf_record_path: Path,
    index: int,
    keep_polar_features: bool = True,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """Loads Waymo Open Dataset (WOD) - Perception Lidar point clouds from a TFRecord file at a given iteration."""

    frame = _get_frame_at_iteration(tf_record_path, index)
    assert frame is not None, f"Frame at iteration {index} not found in Waymo file: {tf_record_path}"
    return load_wod_perception_point_cloud_data_from_frame(frame, keep_polar_features=keep_polar_features)
