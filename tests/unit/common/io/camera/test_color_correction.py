"""Tests for the color correction of cube-root camera images."""

import json

import numpy as np
import pytest

from py123d.common.io.camera.color_correction import ColorCorrection, apply_color_correction, load_color_corrections
from py123d.datatypes.sensors.base_camera import CameraID

# An invented white-balanced color matrix (rows sum to 1) and invented white balance gains.
MATRIX = [[1.6, -0.4, -0.2], [-0.3, 1.5, -0.2], [-0.1, -0.5, 1.6]]
WHITE_BALANCE = (2.0, 1.0, 1.8)


def _stored(linear: np.ndarray) -> np.ndarray:
    """The 8-bit value that is stored for linear light before white balance."""
    return np.clip(np.rint(255 * np.cbrt(linear)), 0, 255).astype(np.uint8)


class TestColorCorrection:
    """Test how a correction is built from a matrix."""

    def test_white_balance_is_taken_out_of_a_combined_matrix(self):
        correction = ColorCorrection.from_matrix(0.4 * np.array(MATRIX) * np.array(WHITE_BALANCE))
        np.testing.assert_allclose(correction.white_balance, WHITE_BALANCE, rtol=1e-9)
        np.testing.assert_allclose(correction.ccm, MATRIX, rtol=1e-9)

    # Fitted matrices do not keep gray exactly: their rows sum to values that differ by some percent.
    @pytest.mark.parametrize("row_scale", [(1.0, 1.0, 1.0), (1.07, 0.93, 1.0)])
    def test_color_only_matrix_needs_white_balance(self, row_scale):
        matrix = np.array(MATRIX) * np.array(row_scale)[:, None]
        with pytest.raises(ValueError, match="contains no white balance"):
            ColorCorrection.from_matrix(matrix)
        assert ColorCorrection.from_matrix(matrix, WHITE_BALANCE).white_balance == WHITE_BALANCE
        # Saying explicitly that no gains are needed is allowed.
        assert ColorCorrection.from_matrix(matrix, (1.0, 1.0, 1.0)).white_balance == (1.0, 1.0, 1.0)

    def test_white_balance_is_not_applied_twice(self):
        with pytest.raises(ValueError, match="already contains the white balance"):
            ColorCorrection.from_matrix(np.array(MATRIX) * np.array(WHITE_BALANCE), WHITE_BALANCE)

    @pytest.mark.parametrize("matrix", [np.eye(2), np.full((3, 3), np.nan), np.ones((3, 3)), -np.eye(3)])
    def test_bad_matrix_is_rejected(self, matrix):
        with pytest.raises(ValueError):
            ColorCorrection.from_matrix(matrix)

    @pytest.mark.parametrize("white_balance", [(1.0, 1.0), (1.6, 0.0, 1.5), (np.nan, 1.0, 1.5)])
    def test_bad_white_balance_is_rejected(self, white_balance):
        with pytest.raises(ValueError, match="white balance"):
            ColorCorrection.from_matrix(MATRIX, white_balance)


class TestApplyColorCorrection:
    """Test the correction of images."""

    correction = ColorCorrection.from_matrix(MATRIX, WHITE_BALANCE, brightness=1.5, black_offset=0.002)

    def test_defaults_only_change_the_gamma(self):
        # Without calibration values, gray below the soft shoulder is its own light in sRGB, down to black.
        gray = np.arange(0, 210)
        corrected = apply_color_correction(
            np.repeat(gray[:, None], 3, axis=1).astype(np.uint8)[None],
            ColorCorrection.from_matrix(np.eye(3), (1.0, 1.0, 1.0)),
        )
        linear = (gray / 255) ** 3
        srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - 0.055)
        np.testing.assert_allclose(corrected[0], np.repeat(255 * srgb[:, None], 3, axis=1), atol=1)

    def test_gray_surfaces_become_gray(self):
        gray = np.geomspace(0.02, 0.3, 200)[:, None]
        image = _stored((gray + self.correction.black_offset) / np.array(WHITE_BALANCE))[None]
        assert np.ptp(image[0].astype(int), axis=1).min() > 5  # stored with a color cast
        corrected = apply_color_correction(image, self.correction)[0].astype(int)
        # One stored value is rounded to 8 bits, which the matrix amplifies to a few values; on average nothing is left.
        assert np.ptp(corrected, axis=1).max() <= 6
        np.testing.assert_allclose(corrected.mean(axis=0) - corrected.mean(), 0.0, atol=0.5)
        # Below the soft shoulder the result is the sRGB value of the light times the brightness.
        expected = 255 * (1.055 * (gray * self.correction.brightness) ** (1 / 2.4) - 0.055)
        np.testing.assert_allclose(corrected, np.repeat(expected, 3, axis=1), atol=6)

    def test_clipped_highlight_is_neutral(self):
        corrected = apply_color_correction(np.full((2, 2, 3), 255, np.uint8), self.correction)
        assert np.ptp(corrected[0, 0].astype(int)) <= 1
        assert corrected.min() > 240

    def test_black_stays_black(self):
        assert apply_color_correction(np.zeros((2, 2, 3), np.uint8), self.correction).max() == 0

    def test_input_is_not_changed_and_rows_do_not_depend_on_each_other(self):
        image = np.random.default_rng(0).integers(0, 256, (101, 7, 3), np.uint8)
        before = image.copy()
        corrected = apply_color_correction(image, self.correction)
        np.testing.assert_array_equal(image, before)
        by_row = np.vstack([apply_color_correction(row[None], self.correction) for row in image])
        np.testing.assert_array_equal(corrected, by_row)

    @pytest.mark.parametrize("image", [np.zeros((4, 4), np.uint8), np.zeros((4, 4, 3), np.float32)])
    def test_other_images_are_rejected(self, image):
        with pytest.raises(ValueError, match="uint8"):
            apply_color_correction(image, self.correction)


class TestLoadColorCorrections:
    """Test reading the corrections of several cameras from a file."""

    def _load(self, tmp_path, content):
        path = tmp_path / "color_corrections.json"
        path.write_text(json.dumps(content))
        return load_color_corrections(path)

    def test_load(self, tmp_path):
        combined = (np.array(MATRIX) * np.array(WHITE_BALANCE)).tolist()
        corrections = self._load(
            tmp_path,
            {
                "ftcam_f0": {"matrix": MATRIX, "white_balance": WHITE_BALANCE},
                "ftcam_b0": {"matrix": combined, "brightness": 1.25, "black_offset": 0.002},
            },
        )
        assert corrections == {
            CameraID.FTCAM_F0: ColorCorrection.from_matrix(MATRIX, WHITE_BALANCE),
            CameraID.FTCAM_B0: ColorCorrection.from_matrix(combined, brightness=1.25, black_offset=0.002),
        }

    @pytest.mark.parametrize(
        ("content", "message"),
        [
            ({"front": {"matrix": MATRIX}}, "front"),
            ({"ftcam_f0": {"matrix": MATRIX}}, "ftcam_f0.*white balance"),
            ({"ftcam_f0": {"white_balance": WHITE_BALANCE}}, "ftcam_f0.*matrix"),
            ({"ftcam_f0": {"matrix": MATRIX, "white_balance": WHITE_BALANCE, "brightness": 0}}, "ftcam_f0.*brightness"),
            (
                {"ftcam_f0": {"matrix": MATRIX, "white_balance": WHITE_BALANCE, "black_offset": -0.1}},
                "ftcam_f0.*black offset",
            ),
            ({"ftcam_f0": {"matrix": MATRIX, "whitebalance": WHITE_BALANCE}}, "ftcam_f0.*whitebalance"),
        ],
    )
    def test_bad_entry_names_the_camera_and_the_problem(self, tmp_path, content, message):
        with pytest.raises(ValueError, match=message):
            self._load(tmp_path, content)
