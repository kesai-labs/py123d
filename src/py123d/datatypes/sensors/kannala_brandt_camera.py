from __future__ import annotations

from enum import IntEnum
from typing import Any, Dict, Optional, Tuple

import numpy as np
import numpy.typing as npt

from py123d.common.utils.mixin import ArrayMixin, indexed_array_repr
from py123d.datatypes.sensors.base_camera import BaseCameraMetadata, CameraID, CameraModel, register_camera_metadata
from py123d.datatypes.sensors.pinhole_camera import PinholeIntrinsics
from py123d.geometry import PoseSE3


class KannalaBrandtDistortionIndex(IntEnum):
    """Indexing for the Kannala-Brandt distortion coefficients."""

    K1 = 0
    """Coefficient of theta^3."""

    K2 = 1
    """Coefficient of theta^5."""

    K3 = 2
    """Coefficient of theta^7."""

    K4 = 3
    """Coefficient of theta^9."""


class KannalaBrandtDistortion(ArrayMixin):
    """Distortion coefficients of the Kannala-Brandt model, as in OpenCV's fisheye module."""

    __slots__ = ("_array",)
    _array: npt.NDArray[np.float64]

    def __init__(self, k1: float, k2: float, k3: float, k4: float) -> None:
        """Initialize the Kannala-Brandt distortion coefficients.

        :param k1: Coefficient of theta^3.
        :param k2: Coefficient of theta^5.
        :param k3: Coefficient of theta^7.
        :param k4: Coefficient of theta^9.
        """
        array = np.zeros(len(KannalaBrandtDistortionIndex), dtype=np.float64)
        array[KannalaBrandtDistortionIndex.K1] = k1
        array[KannalaBrandtDistortionIndex.K2] = k2
        array[KannalaBrandtDistortionIndex.K3] = k3
        array[KannalaBrandtDistortionIndex.K4] = k4
        object.__setattr__(self, "_array", array)

    @classmethod
    def from_array(cls, array: npt.NDArray[np.float64], copy: bool = True) -> KannalaBrandtDistortion:
        """Creates a :class:`KannalaBrandtDistortion` from a NumPy array, indexed by
        :class:`KannalaBrandtDistortionIndex`.

        :param array: Input array containing the four coefficients.
        :param copy: Whether to copy the array data, defaults to True.
        :return: A new instance of :class:`KannalaBrandtDistortion`.
        """
        assert array.ndim == 1
        assert array.shape[-1] == len(KannalaBrandtDistortionIndex)
        instance = object.__new__(cls)
        instance._array = array.copy() if copy else array
        return instance

    @property
    def array(self) -> npt.NDArray[np.float64]:
        """Underlying NumPy array of the coefficients, indexed by :class:`KannalaBrandtDistortionIndex`."""
        return self._array

    @property
    def k1(self) -> float:
        """Coefficient of theta^3."""
        return self._array[KannalaBrandtDistortionIndex.K1]

    @property
    def k2(self) -> float:
        """Coefficient of theta^5."""
        return self._array[KannalaBrandtDistortionIndex.K2]

    @property
    def k3(self) -> float:
        """Coefficient of theta^7."""
        return self._array[KannalaBrandtDistortionIndex.K3]

    @property
    def k4(self) -> float:
        """Coefficient of theta^9."""
        return self._array[KannalaBrandtDistortionIndex.K4]

    def __repr__(self) -> str:
        """String representation of :class:`KannalaBrandtDistortion`."""
        return indexed_array_repr(self, KannalaBrandtDistortionIndex)


@register_camera_metadata(CameraModel.KANNALA_BRANDT)
class KannalaBrandtCameraMetadata(BaseCameraMetadata):
    """Metadata for a camera with the Kannala-Brandt (equidistant fisheye) model, as OpenCV's ``cv2.fisheye``.

    A point ``(X, Y, Z)`` in the camera frame (x right, y down, z forward) at the angle
    ``theta = atan2(sqrt(X^2 + Y^2), Z)`` from the optical axis is imaged at the distance
    ``theta_d = theta * (1 + k1 theta^2 + k2 theta^4 + k3 theta^6 + k4 theta^8)`` (in focal lengths) from the
    principal point, in the direction of ``(X, Y)``: ``u = fx * theta_d * X / r + cx``, ``v = fy * theta_d * Y / r + cy``
    with ``r = sqrt(X^2 + Y^2)``. Unlike a pinhole camera, the model covers points at or behind 90 degrees; where
    ``theta_d`` stops rising before 90 degrees, :meth:`project_to_image` marks the points beyond as outside the field
    of view.

    References: J. Kannala and S. S. Brandt, "A generic camera model and calibration method for conventional,
    wide-angle, and fish-eye lenses", TPAMI 2006; https://docs.opencv.org/4.x/db/d58/group__calib3d__fisheye.html
    """

    __slots__ = (
        "_camera_name",
        "_camera_id",
        "_intrinsics",
        "_distortion",
        "_width",
        "_height",
        "_camera_to_imu_se3",
        "_has_arrival_time",
    )

    def __init__(
        self,
        camera_name: str,
        camera_id: CameraID,
        intrinsics: Optional[PinholeIntrinsics],
        distortion: Optional[KannalaBrandtDistortion],
        width: int,
        height: int,
        camera_to_imu_se3: PoseSE3,
        has_arrival_time: bool = False,
    ) -> None:
        """Initialize the Kannala-Brandt camera metadata.

        :param camera_name: Name of the camera, according to the dataset naming convention.
        :param camera_id: ID of the camera.
        :param intrinsics: Focal lengths and principal point (the skew is not used).
        :param distortion: The :class:`KannalaBrandtDistortion` coefficients; None means all zero (equidistant).
        :param width: Width of the camera image in pixels.
        :param height: Height of the camera image in pixels.
        :param camera_to_imu_se3: Static extrinsic pose of the camera relative to the IMU frame.
        :param has_arrival_time: Whether the log stores the time each measurement was received
            (see :attr:`~py123d.datatypes.BaseModality.arrival_timestamp`) in the column
            ``<modality_key>.arrival_us``.
        """
        self._camera_name = camera_name
        self._camera_id = camera_id
        self._intrinsics = intrinsics
        self._distortion = distortion
        self._width = width
        self._height = height
        self._camera_to_imu_se3 = camera_to_imu_se3
        self._has_arrival_time = has_arrival_time

    @classmethod
    def from_dict(cls, data_dict: Dict[str, Any]) -> KannalaBrandtCameraMetadata:
        """Create a :class:`KannalaBrandtCameraMetadata` instance from a dictionary.

        :param data_dict: Dictionary containing camera metadata.
        :return: A new instance of :class:`KannalaBrandtCameraMetadata`.
        """
        intrinsics = data_dict["intrinsics"]
        distortion = data_dict["distortion"]
        return KannalaBrandtCameraMetadata(
            camera_name=data_dict["camera_name"],
            camera_id=CameraID(data_dict["camera_id"]),
            intrinsics=PinholeIntrinsics.from_list(intrinsics) if intrinsics is not None else None,
            distortion=KannalaBrandtDistortion.from_list(distortion) if distortion is not None else None,
            width=data_dict["width"],
            height=data_dict["height"],
            camera_to_imu_se3=PoseSE3.from_list(data_dict["camera_to_imu_se3"]),
            has_arrival_time=data_dict.get("has_arrival_time", False),
        )

    def to_dict(self) -> Dict[str, Any]:
        """Converts the :class:`KannalaBrandtCameraMetadata` instance to a Python dictionary.

        :return: A dictionary representation of the camera metadata.
        """
        data_dict: Dict[str, Any] = {
            "camera_model": self.camera_model.serialize(),
            "camera_name": self._camera_name,
            "camera_id": int(self._camera_id),
            "intrinsics": self._intrinsics.array.tolist() if self._intrinsics is not None else None,
            "distortion": self._distortion.array.tolist() if self._distortion is not None else None,
            "width": self._width,
            "height": self._height,
            "camera_to_imu_se3": self._camera_to_imu_se3.to_list(),
        }
        # Only written when set, so the metadata of a log without arrival times is unchanged.
        if self._has_arrival_time:
            data_dict["has_arrival_time"] = True
        return data_dict

    @property
    def camera_model(self) -> CameraModel:
        """The projection model of this camera."""
        return CameraModel.KANNALA_BRANDT

    @property
    def camera_name(self) -> str:
        """The name of the camera, according to the dataset naming convention."""
        return self._camera_name

    @property
    def camera_id(self) -> CameraID:
        """The ID of the camera."""
        return self._camera_id

    @property
    def intrinsics(self) -> Optional[PinholeIntrinsics]:
        """Focal lengths and principal point of the camera, if available."""
        return self._intrinsics

    @property
    def distortion(self) -> Optional[KannalaBrandtDistortion]:
        """The Kannala-Brandt distortion coefficients, if available."""
        return self._distortion

    @property
    def width(self) -> int:
        """The width of the camera image in pixels."""
        return self._width

    @property
    def height(self) -> int:
        """The height of the camera image in pixels."""
        return self._height

    @property
    def camera_to_imu_se3(self) -> PoseSE3:
        """The static extrinsic pose of the camera relative to the IMU frame."""
        return self._camera_to_imu_se3

    @property
    def has_arrival_time(self) -> bool:
        """Whether the log stores the time each measurement was received."""
        return self._has_arrival_time

    @property
    def _coefficients(self) -> npt.NDArray[np.float64]:
        return self._distortion.array if self._distortion is not None else np.zeros(4, dtype=np.float64)

    def project_to_image(
        self,
        points_cam: npt.NDArray[np.float64],
    ) -> Tuple[npt.NDArray[np.float64], npt.NDArray[np.bool_], npt.NDArray[np.float64]]:
        """Project 3D points in the camera frame to pixel coordinates with the Kannala-Brandt model.

        :param points_cam: (N, 3) array of 3D points in the camera coordinate frame.
        :return: A tuple of (pixel_coords (N,2), in_fov_mask (N,), depth (N,)). The depth is the z coordinate; points
            behind the camera (z <= 0), and points beyond the angle where ``theta_d`` stops rising (see
            :meth:`_max_theta`), are outside the field of view.
        :raises ValueError: If the intrinsics are not set.
        """
        if self._intrinsics is None:
            raise ValueError("Cannot project: Kannala-Brandt intrinsics not set.")

        k1, k2, k3, k4 = self._coefficients
        x, y, z = points_cam[:, 0], points_cam[:, 1], points_cam[:, 2]
        r_xy = np.sqrt(x * x + y * y)
        theta = np.arctan2(r_xy, z)
        theta2 = theta * theta
        theta_d = theta * (1.0 + theta2 * (k1 + theta2 * (k2 + theta2 * (k3 + theta2 * k4))))
        # theta_d / r tends to 1 / z on the optical axis.
        with np.errstate(divide="ignore", invalid="ignore"):
            scale = np.where(r_xy > 1e-12, theta_d / r_xy, 1.0 / np.where(np.abs(z) > 1e-12, z, 1.0))
        u = self._intrinsics.fx * x * scale + self._intrinsics.cx
        v = self._intrinsics.fy * y * scale + self._intrinsics.cy
        pixel_coords = np.column_stack([u, v])
        depth = z.copy()
        in_fov_mask = self._compute_in_fov_mask(pixel_coords, depth) & (theta <= self._max_theta())
        return pixel_coords, in_fov_mask, depth

    def _max_theta(self) -> float:
        """The largest angle from the optical axis at which ``theta_d`` still rises, at most pi / 2. Beyond it the
        polynomial falls again, and a point would be imaged on top of points nearer the axis (some ZOD calibrations
        peak at 81 degrees and image points 88 to 90 degrees off the axis in the corners of the image)."""
        k1, k2, k3, k4 = self._coefficients
        # d theta_d / d theta = 1 + 3 k1 t + 5 k2 t^2 + 7 k3 t^3 + 9 k4 t^4, with t = theta^2.
        roots = np.roots([9.0 * k4, 7.0 * k3, 5.0 * k2, 3.0 * k1, 1.0])
        t = roots.real[(np.abs(roots.imag) <= 1e-9 * np.abs(roots)) & (roots.real > 0)]
        return float(min(np.sqrt(t.min()), np.pi / 2)) if len(t) else np.pi / 2

    def _undistort_angle(self, theta_d: float, iterations: int = 20) -> float:
        """The angle from the optical axis whose distorted angle is ``theta_d`` (pixel distance over focal length), by
        Newton's method as ``cv2.fisheye.undistortPoints``."""
        k1, k2, k3, k4 = self._coefficients
        theta = theta_d
        for _ in range(iterations):
            theta2 = theta * theta
            value = theta * (1.0 + theta2 * (k1 + theta2 * (k2 + theta2 * (k3 + theta2 * k4)))) - theta_d
            derivative = 1.0 + theta2 * (3.0 * k1 + theta2 * (5.0 * k2 + theta2 * (7.0 * k3 + theta2 * 9.0 * k4)))
            theta = theta - value / derivative
        return float(theta)

    @property
    def fov_x(self) -> Optional[float]:
        """The horizontal field of view in radians (from the left to the right image edge through the principal point),
        if the intrinsics are available."""
        if self._intrinsics is None:
            return None
        cx, fx = self._intrinsics.cx, self._intrinsics.fx
        return self._undistort_angle(cx / fx) + self._undistort_angle((self._width - 1 - cx) / fx)

    @property
    def fov_y(self) -> Optional[float]:
        """The vertical field of view in radians (from the top to the bottom image edge through the principal point),
        if the intrinsics are available."""
        if self._intrinsics is None:
            return None
        cy, fy = self._intrinsics.cy, self._intrinsics.fy
        return self._undistort_angle(cy / fy) + self._undistort_angle((self._height - 1 - cy) / fy)
