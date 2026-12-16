"""The exporter applies a colour correction file to the images it writes (KE:SAI stores cube roots of linear light)."""

import json
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("ncore", reason="the NCore exporter needs the 'ncore' extra")

from ncore.data.v4 import SequenceComponentGroupsReader, SequenceLoaderV4  # noqa: E402
from upath import UPath  # noqa: E402

from py123d.api.scene.arrow.modalities.arrow_camera import ArrowCameraWriter  # noqa: E402
from py123d.common.io.camera.color_correction import apply_color_correction, load_color_corrections  # noqa: E402
from py123d.datatypes import Timestamp  # noqa: E402
from py123d.datatypes.sensors.base_camera import Camera, CameraID  # noqa: E402
from py123d.exporter.ncore.ncore_exporter import NCoreExportConfig, export_log_to_ncore  # noqa: E402
from py123d.geometry.pose import PoseSE3  # noqa: E402

from ...api.scene.arrow.test_camera_color_correction import HEIGHT, WIDTH, _metadata  # noqa: E402
from ...api.scene.conftest import make_ego_metadata, make_log_metadata, write_ego_arrow, write_sync_arrow  # noqa: E402

NUM_ROWS, TIMESTEP_US = 3, 100_000
# Smooth images, so that the JPEG of the export is close to its source.
_RAMP = np.linspace(40, 215, WIDTH, dtype=np.float32)
IMAGES = np.stack(
    [np.stack([_RAMP, _RAMP[::-1], np.full(WIDTH, 90.0 + 20 * row)], -1)[None].repeat(HEIGHT, 0) for row in range(3)]
).astype(np.uint8)
CORRECTION_FILE = {
    "ftcam_f0": {"matrix": [[1.6, -0.4, -0.2], [-0.3, 1.5, -0.2], [-0.1, -0.5, 1.6]], "white_balance": [2.0, 1.0, 1.8]}
}


@pytest.fixture
def log_dir(tmp_path: Path) -> Path:
    log_dir = tmp_path / "test-dataset_train" / "log_001"
    log_dir.mkdir(parents=True)
    writer = ArrowCameraWriter(log_dir, _metadata(), camera_codec="png_binary")
    for row in range(NUM_ROWS):
        writer.write_modality(
            Camera(_metadata(), IMAGES[row], PoseSE3.identity(), Timestamp.from_us(row * TIMESTEP_US))
        )
    writer.close()
    ego_metadata = make_ego_metadata()
    write_ego_arrow(log_dir, NUM_ROWS, TIMESTEP_US, ego_metadata)
    rows = list(range(NUM_ROWS))
    write_sync_arrow(
        log_dir,
        NUM_ROWS,
        TIMESTEP_US,
        make_log_metadata(),
        {ego_metadata.modality_key: rows, _metadata().modality_key: rows},
    )
    return log_dir


def _exported_frames(sequence_json: Path) -> np.ndarray:
    paths = [UPath(p) for p in sorted(sequence_json.parent.glob("*.zarr.itar"))]
    camera = SequenceLoaderV4(SequenceComponentGroupsReader(paths)).get_camera_sensor("ftcam_f0")
    return np.stack([camera.get_frame_image_array(i) for i in range(NUM_ROWS)]).astype(np.float32)


def test_export_applies_the_color_correction_file(log_dir: Path, tmp_path: Path):
    correction_file = tmp_path / "colors.json"
    correction_file.write_text(json.dumps(CORRECTION_FILE))
    config = dict(cameras=["ftcam_f0"], lidars=[], image_scale=1.0, rolling_shutter_us=0)

    plain = _exported_frames(export_log_to_ncore(log_dir, tmp_path / "plain", NCoreExportConfig(**config)))
    corrected = _exported_frames(
        export_log_to_ncore(
            log_dir, tmp_path / "corrected", NCoreExportConfig(**config, color_correction=correction_file)
        )
    )

    correction = load_color_corrections(correction_file)[CameraID.FTCAM_F0]
    expected = np.stack([apply_color_correction(image, correction) for image in IMAGES]).astype(np.float32)
    assert np.abs(plain - IMAGES).mean() < 1.5  # the JPEG of a smooth image is close to its source
    assert np.abs(corrected - expected).mean() < 1.5
    assert np.abs(plain - expected).mean() > 10  # the correction changes the images by far more than the JPEG
