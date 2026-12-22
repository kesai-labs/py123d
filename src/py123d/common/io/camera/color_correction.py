"""Color correction of camera images that are stored as cube roots of linear light.

Some recordings (e.g. KE:SAI) store ``255 * linear ** (1 / 3)`` per channel, without white balance or color matrix, so
that the correction can be chosen when the images are loaded. The steps are:

1. Undo the storage gamma.
2. Subtract the sensor's black offset, which the recording leaves in.
3. White balance: one gain per channel.
4. Color matrix: from white-balanced camera RGB to linear sRGB.
5. Fade to gray where the stored value is close to clipping; the channel ratios are no longer those of the scene there.
6. Brightness, with a soft shoulder instead of hard clipping.
7. sRGB gamma, 8 bit.

White balance and matrix need linear light, so the correction cannot be applied to the stored values directly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple, Union

import cv2
import numpy as np
import numpy.typing as npt

from py123d.datatypes.sensors.base_camera import CameraID

# Relative luminance of linear sRGB (Rec. 709).
_LUMINANCE = np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)

# Stored values between which a pixel fades to gray (step 5).
_CLIP_FADE_START, _CLIP_FADE_END = 232, 252

# Linear value above which the soft shoulder starts (step 6).
_SHOULDER_START = 0.6

# Entries of the output table; they are spaced by square root, so that shadows get enough of them.
_OUTPUT_TABLE_SIZE = 4096

# Images are processed in strips of this many rows, which stay in the CPU cache; several times faster.
_STRIP_ROWS = 32

# The rows of a color matrix sum to what it makes of gray. Sums that differ by less than this share of their mean: the
# matrix keeps gray, up to the errors of a fit (some percent), so it contains no white balance. With the white balance
# of a camera in it, they differ by far more.
_COLOR_ONLY_TOLERANCE = 0.3

_FILE_KEYS = ("matrix", "white_balance", "brightness", "black_offset")


@dataclass(frozen=True)
class ColorCorrection:
    """The color correction of one camera; see :meth:`from_matrix` to create it from a calibration.

    The defaults are neutral: the values of a camera belong in the file for :func:`load_color_corrections`.
    """

    ccm: Tuple[Tuple[float, float, float], ...]
    """3x3 matrix from white-balanced camera RGB to linear sRGB; its rows sum to 1 on average."""

    white_balance: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    """Gains of red, green and blue; green is 1."""

    brightness: float = 1.0
    """Factor on linear light after the matrix."""

    storage_gamma: float = 3.0
    """Exponent from stored values to linear light."""

    black_offset: float = 0.0
    """Black offset of the sensor in white-balanced linear light."""

    @classmethod
    def from_matrix(
        cls,
        matrix: Union[Sequence[Sequence[float]], npt.NDArray],
        white_balance: Optional[Sequence[float]] = None,
        **kwargs: float,
    ) -> ColorCorrection:
        """Create a correction from a 3x3 matrix that maps linear camera RGB to linear sRGB.

        The scale of the matrix and of the gains does not matter: the overall brightness is set by ``brightness`` alone.

        :param matrix: The 3x3 matrix.
        :param white_balance: Gains of red, green and blue that are applied before the matrix. If None, the matrix must
            contain them, and they are taken out of it: the gains that turn the camera's gray into equal values. Must be
            None if the matrix contains them, as they would be applied twice.
        :param kwargs: Other fields of :class:`ColorCorrection`.
        :raises ValueError: If the matrix or the gains are unusable, or if the white balance is given not at all or twice.
        :return: The color correction.
        """
        ccm = np.asarray(matrix, dtype=np.float64)
        if ccm.shape != (3, 3) or not np.isfinite(ccm).all():
            raise ValueError(f"The color matrix must be 3x3 finite numbers, got {matrix}.")
        row_sums = ccm.sum(axis=1)
        color_only = np.ptp(row_sums) < _COLOR_ONLY_TOLERANCE * abs(row_sums.mean())
        if white_balance is None:
            if color_only:
                raise ValueError(
                    f"The rows of the color matrix sum to similar values ({np.round(row_sums, 4).tolist()}), so it "
                    "contains no white balance: give the white balance separately ([1, 1, 1] if none is needed)."
                )
            if abs(np.linalg.det(ccm)) < 1e-9:
                raise ValueError("The color matrix is singular, so no white balance can be taken out of it.")
            camera_gray = np.linalg.solve(ccm, np.ones(3))
            if (camera_gray <= 0).any():
                raise ValueError("No positive white balance can be taken out of the color matrix: give it separately.")
            gains = camera_gray[1] / camera_gray
            ccm = ccm / gains
        else:
            if not color_only:
                raise ValueError(
                    f"The rows of the color matrix sum to different values ({np.round(row_sums, 4).tolist()}), so it "
                    "already contains the white balance: do not give it separately, it would be applied twice."
                )
            gains = np.asarray(white_balance, dtype=np.float64)
            if gains.shape != (3,) or not np.isfinite(gains).all() or (gains <= 0).any():
                raise ValueError(f"The white balance must be three positive numbers, got {white_balance}.")
            gains = gains / gains[1]
        scale = ccm.sum(axis=1).mean()
        if scale <= 0:
            raise ValueError("The rows of the color matrix must sum to a positive number on average.")
        correction = cls(
            ccm=tuple(tuple(row) for row in (ccm / scale).tolist()), white_balance=tuple(gains.tolist()), **kwargs
        )
        if not (np.isfinite(correction.brightness) and correction.brightness > 0):
            raise ValueError(f"The brightness must be a positive number, got {correction.brightness}.")
        if not 0 <= correction.black_offset < 1:
            raise ValueError(f"The black offset must be at least 0 and less than 1, got {correction.black_offset}.")
        return correction


def load_color_corrections(path: Union[str, Path]) -> Dict[CameraID, ColorCorrection]:
    """Load the color corrections of several cameras from a JSON file.

    The keys are camera IDs in lowercase. ``white_balance`` is needed if the matrix does not contain it, and must be
    left out if it does. ``brightness`` and ``black_offset`` are those of :class:`ColorCorrection`; without them, the
    image is neither brightened nor is an offset subtracted::

        {
            "ftcam_f0": {
                "matrix": [[...], [...], [...]],
                "white_balance": [2.0, 1.0, 1.8],
                "brightness": 1.5,
                "black_offset": 0.002
            }
        }

    :param path: The JSON file.
    :raises ValueError: If an entry is not usable; the message names the camera.
    :return: The color correction of each camera in the file.
    """
    corrections: Dict[CameraID, ColorCorrection] = {}
    for name, entry in json.loads(Path(path).read_text()).items():
        try:
            camera_id = CameraID.from_arbitrary(name)
        except KeyError:
            raise ValueError(f"Unknown camera '{name}' in {path}.") from None
        unknown_keys = sorted(set(entry) - set(_FILE_KEYS))
        if unknown_keys or "matrix" not in entry:
            raise ValueError(
                f"Camera '{name}' in {path} needs 'matrix' and may have {_FILE_KEYS[1:]}; got {list(entry)}."
            )
        try:
            corrections[camera_id] = ColorCorrection.from_matrix(**entry)
        except ValueError as error:
            raise ValueError(f"Camera '{name}' in {path}: {error}") from error
    return corrections


def apply_color_correction(image: npt.NDArray[np.uint8], correction: ColorCorrection) -> npt.NDArray[np.uint8]:
    """Correct the colors of a stored image.

    :param image: The (H, W, 3) uint8 RGB image as stored; it is not changed.
    :param correction: The color correction of the camera that took the image.
    :return: The corrected (H, W, 3) uint8 sRGB image.
    """
    if image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError(f"Expected an (H, W, 3) uint8 image, got {image.shape} {image.dtype}.")
    input_table = _input_table(correction)
    output_table, table_end = _output_table(correction)
    ccm = np.asarray(correction.ccm, dtype=np.float32)

    corrected = np.empty(image.shape, dtype=np.uint8)
    for start in range(0, image.shape[0], _STRIP_ROWS):
        rows = np.ascontiguousarray(image[start : start + _STRIP_ROWS])
        linear = cv2.transform(cv2.LUT(rows, input_table), ccm)
        np.maximum(linear, 0.0, out=linear)

        # Not rows.max(axis=2), which is several times slower.
        peak = np.maximum(np.maximum(rows[..., 0], rows[..., 1]), rows[..., 2])
        clipping = peak > _CLIP_FADE_START
        if clipping.any():
            fade = (peak[clipping].astype(np.float32) - _CLIP_FADE_START) / (_CLIP_FADE_END - _CLIP_FADE_START)
            fade = np.minimum(fade, 1.0)[:, None]
            linear[clipping] = linear[clipping] * (1.0 - fade) + (linear[clipping] @ _LUMINANCE)[:, None] * fade

        position = np.sqrt(linear * np.float32(1.0 / table_end)) * np.float32(_OUTPUT_TABLE_SIZE - 1)
        index = np.minimum(position + np.float32(0.5), _OUTPUT_TABLE_SIZE - 1).astype(np.uint16)
        np.take(output_table, index, out=corrected[start : start + _STRIP_ROWS], mode="clip")
    return corrected


def _input_table(correction: ColorCorrection) -> npt.NDArray[np.float32]:
    """White-balanced linear light (steps 1 to 3) of every stored value and channel, as (1, 256, 3) for ``cv2.LUT``."""
    gains = np.asarray(correction.white_balance)
    linear = (np.arange(256)[:, None] / 255.0) ** correction.storage_gamma
    balanced = np.maximum(linear * gains - correction.black_offset, 0.0)
    # A clipped green has no gain to rise further; cut the other channels at the same light.
    return np.minimum(balanced, 1.0 - correction.black_offset).astype(np.float32)[None]


def _output_table(correction: ColorCorrection) -> Tuple[npt.NDArray[np.uint8], float]:
    """8-bit sRGB (steps 6 and 7) for the linear values ``end * (i / (size - 1)) ** 2``, and ``end``."""
    end = 8.0 / correction.brightness  # the shoulder is flat long before this
    linear = end * (np.arange(_OUTPUT_TABLE_SIZE) / (_OUTPUT_TABLE_SIZE - 1)) ** 2 * correction.brightness
    room = 1.0 - _SHOULDER_START
    shoulder = _SHOULDER_START + room * (1.0 - np.exp(-(linear - _SHOULDER_START) / room))
    linear = np.clip(np.where(linear <= _SHOULDER_START, linear, shoulder), 0.0, 1.0)
    srgb = np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * np.power(linear, 1 / 2.4) - 0.055)
    return (srgb * 255.0 + 0.5).astype(np.uint8), end
