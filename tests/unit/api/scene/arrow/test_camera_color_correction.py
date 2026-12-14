"""Tests for the optional color correction when cameras are loaded."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyarrow as pa
import pytest

from py123d.api.scene.arrow.arrow_scene_api import ArrowSceneAPI
from py123d.api.scene.arrow.modalities.arrow_camera import ArrowCameraReader, ArrowCameraWriter
from py123d.common.io.camera.color_correction import ColorCorrection, apply_color_correction
from py123d.datatypes import Timestamp
from py123d.datatypes.metadata import SceneMetadata
from py123d.datatypes.sensors.base_camera import Camera, CameraID
from py123d.datatypes.sensors.ftheta_camera import FThetaCameraMetadata, FThetaIntrinsics
from py123d.geometry.pose import PoseSE3
from py123d.visualization.matplotlib.helper import undistort_camera

from ..conftest import make_ego_metadata, make_log_metadata, write_ego_arrow, write_sync_arrow

HEIGHT, WIDTH, NUM_ROWS, TIMESTEP_US = 48, 64, 3, 100_000
IMAGES = np.random.default_rng(0).integers(0, 256, (NUM_ROWS, HEIGHT, WIDTH, 3), np.uint8)
CORRECTION = ColorCorrection.from_matrix(
    [[1.6, -0.4, -0.2], [-0.3, 1.5, -0.2], [-0.1, -0.5, 1.6]], white_balance=(2.0, 1.0, 1.8)
)
CORRECTIONS = {CameraID.FTCAM_F0: CORRECTION}


def _metadata(isp={"linearization_gamma": 3.0}) -> FThetaCameraMetadata:
    return FThetaCameraMetadata(
        camera_name="front",
        camera_id=CameraID.FTCAM_F0,
        intrinsics=FThetaIntrinsics(
            cx=WIDTH / 2,
            cy=HEIGHT / 2,
            fw_poly=np.array([0.0, 40.0, 0.0, 0.0, 0.0, 0.0]),
            bw_poly=np.array([0.0, 1 / 40.0, 0.0, 0.0, 0.0, 0.0]),
        ),
        width=WIDTH,
        height=HEIGHT,
        camera_to_imu_se3=PoseSE3.identity(),
        isp=isp,
    )


def _camera(row: int, **kwargs) -> Camera:
    timestamp = Timestamp.from_us(row * TIMESTEP_US)
    return Camera(_metadata(), IMAGES[row], PoseSE3.identity(), timestamp, **kwargs)


@pytest.fixture
def log_dir(tmp_path: Path) -> Path:
    """A log with one camera, stored as PNG so that the pixels are exact."""
    log_dir = tmp_path / "test-dataset_train" / "log_001"
    log_dir.mkdir(parents=True)
    writer = ArrowCameraWriter(log_dir, _metadata(), camera_codec="png_binary")
    for row in range(NUM_ROWS):
        writer.write_modality(_camera(row))
    writer.close()
    ego_metadata = make_ego_metadata()
    write_ego_arrow(log_dir, NUM_ROWS, TIMESTEP_US, ego_metadata)
    rows = list(range(NUM_ROWS))
    columns = {ego_metadata.modality_key: rows, _metadata().modality_key: rows}
    write_sync_arrow(log_dir, NUM_ROWS, TIMESTEP_US, make_log_metadata(), columns)
    return log_dir


def _read(log_dir: Path, metadata: FThetaCameraMetadata = _metadata(), **kwargs) -> Camera:
    table = pa.ipc.open_file(str(log_dir / f"{metadata.modality_key}.arrow")).read_all()
    camera = ArrowCameraReader.read_at_index(1, table, metadata, "test-dataset", log_dir=log_dir, **kwargs)
    assert camera is not None
    return camera


class TestReader:
    """Test the correction in the camera reader."""

    def test_default_is_unchanged(self, log_dir):
        camera = _read(log_dir)
        np.testing.assert_array_equal(camera.image, IMAGES[1])
        assert camera.color_corrected is False

    @pytest.mark.parametrize("scale", [None, 2])
    def test_corrected_after_downscale(self, log_dir, scale):
        camera = _read(log_dir, scale=scale, color_correction=CORRECTIONS)
        expected = apply_color_correction(_read(log_dir, scale=scale).image, CORRECTION)
        np.testing.assert_array_equal(camera.image, expected)
        assert camera.color_corrected is True

    def test_camera_without_entry_is_an_error(self, log_dir):
        with pytest.raises(ValueError, match="ftcam_f0"):
            _read(log_dir, color_correction={CameraID.FTCAM_B0: CORRECTION})

    @pytest.mark.parametrize("isp", [None, {"storage_gamma": 2.2}, {"linearization_gamma": 2.2}])
    def test_images_not_stored_as_cube_roots_are_an_error(self, log_dir, isp):
        with pytest.raises(ValueError, match="linearization_gamma"):
            _read(log_dir, _metadata(isp), color_correction=CORRECTIONS)


class TestScene:
    """Test that the scene passes the correction on."""

    @pytest.fixture
    def scene(self, log_dir) -> ArrowSceneAPI:
        metadata = SceneMetadata(
            dataset="test-dataset",
            split="test-dataset_train",
            initial_uuid="00000000-0000-0000-0000-000000000001",
            initial_idx=0,
            num_future_iterations=NUM_ROWS - 1,
            num_history_iterations=0,
            future_duration_s=0.2,
            history_duration_s=0.0,
            iteration_duration_s=0.1,
            target_iteration_stride=1,
        )
        return ArrowSceneAPI(log_dir, metadata)

    def test_at_iteration(self, scene):
        camera = scene.get_camera_at_iteration(2, "ftcam_f0", color_correction=CORRECTIONS)
        np.testing.assert_array_equal(camera.image, apply_color_correction(IMAGES[2], CORRECTION))
        # The stored image is not changed by a corrected read.
        np.testing.assert_array_equal(scene.get_camera_at_iteration(2, "ftcam_f0").image, IMAGES[2])

    def test_at_timestamp(self, scene):
        camera = scene.get_camera_at_timestamp(TIMESTEP_US, "ftcam_f0", color_correction=CORRECTIONS)
        np.testing.assert_array_equal(camera.image, apply_color_correction(IMAGES[1], CORRECTION))


def test_corrected_camera_is_not_written(tmp_path):
    writer = ArrowCameraWriter(tmp_path, _metadata(), camera_codec="png_binary")
    with pytest.raises(ValueError, match="color_corrected"):
        writer.write_modality(_camera(0, color_corrected=True))
    writer.close()


@pytest.mark.parametrize("color_corrected", [False, True])
def test_undistorted_camera_stays_marked(color_corrected):
    assert undistort_camera(_camera(0, color_corrected=color_corrected)).color_corrected is color_corrected
