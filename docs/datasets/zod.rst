.. _zod:

ZOD
---

The Zenseact Open Dataset (ZOD) is a multi-modal dataset recorded over two years in 14 European countries with an
8 MP front camera (Kannala-Brandt fisheye model), one Velodyne VLS-128 and two VLP-16 lidars, a front radar, an
OxTS GNSS/IMU and the vehicle's own signals. It has three subsets, all converted by the same parser, one 123D log per
entry:

- **Frames**: 100k annotated keyframes, each with about two seconds of lidar around it.
- **Sequences**: 1473 sequences of about 20 s with all sensors and the annotations of one keyframe (objects, lane
  markings, ego road, traffic signs).
- **Drives**: 29 drives of a few minutes with all sensors and no annotations (read by the devkit as long sequences).


.. dropdown:: Overview
  :open:

  .. list-table::
    :header-rows: 0
    :widths: 20 60

    * -
      -
    * - :octicon:`file` Paper
      - `Zenseact Open Dataset: A large-scale and diverse multimodal dataset for autonomous driving <https://arxiv.org/abs/2305.02008>`_
    * - :octicon:`download` Download
      - `zod.zenseact.com <https://zod.zenseact.com/>`_ (``zod download`` of the ZOD devkit)
    * - :octicon:`mark-github` Code
      - `github.com/zenseact/zod <https://github.com/zenseact/zod>`_
    * - :octicon:`law` License
      - `CC BY-SA 4.0 <https://creativecommons.org/licenses/by-sa/4.0/>`_
    * - :octicon:`database` Available splits
      - Frames ``zod_train``, ``zod_val``; Sequences ``zod-sequences_train``, ``zod-sequences_val``; Drives
        ``zod-drives_train``, ``zod-drives_val``; from ``trainval-<subset>-<version>.json`` (version ``full`` or
        ``mini``), blacklisted entries skipped


Sensors and Time
~~~~~~~~~~~~~~~~

The log of an entry has one synchronized row per lidar scan (about 9 Hz): Frames from the first scan up to the
keyframe scan (the scan nearest to ``keyframe_time``), Sequences and Drives every scan.

- Every scan holds the points of all three Velodynes in the VLS-128 frame, each point at its own time and not motion
  compensated. The points are compensated point by point with the ego poses of ``ego_motion.json`` (as the devkit's
  ``motion_compensate_pointwise``) into the reference frame (ISO 8855, origin at the center of the rear axle) at one
  time: ``keyframe_time`` for the keyframe scan, and the file-name time plus the same offset (about 28 ms, when the
  VLS-128 faces forward) for the others.
- The ego pose of a row is interpolated at that time (SLERP), its velocity, acceleration and angular velocity are
  central differences of the ego poses.
- The front camera (10.1 Hz), the radar (about 17 Hz), the OxTS (100 Hz) and the vehicle signals (50 and 100 Hz,
  satellite 1 to 12 Hz) have their own times; ``ego_motion.json`` has a pose at every lidar scan and camera image.
  The OxTS and vehicle files cover more than the entry (the OxTS from 5 s before to 25 s after, the vehicle signals
  about an hour around it); only the samples within the ego poses are kept.
  A synchronized conversion puts into each row the sample of every stream nearest to its time (within half the
  stream's period, each sample in at most one row); ``async_conversion=true`` keeps every sample.
- At the keyframe: the 3D boxes, the annotation label map and the annotation record (below).

``dataset.parser.include_scans_after_keyframe=true`` also converts the Frames scans after the keyframe, where present
(mini version only).


Available Modalities
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 30 5 70

   * - **Name**
     - **Available**
     - **Description**
   * - Ego Vehicle
     - ✓
     - The poses of ``ego_motion.json`` (ZOD's reference frame in a local frame per entry), see
       :class:`~py123d.datatypes.EgoStateSE3`. ZOD publishes no vehicle dimensions; the parameters are those of a
       large SUV (an approximation).
   * - Map
     - X
     - n/a
   * - Bounding Boxes
     - ✓
     - At the keyframe, with the :class:`~py123d.parser.registry.ZodBoxDetectionLabel` (class and type of ZOD) and the
       annotation uuid as track token. Objects with a 2D box only are kept in the annotation record.
   * - Traffic Lights
     - X
     - n/a (traffic signals are boxes)
   * - Cameras
     - ✓
     - 1x :class:`~py123d.datatypes.KannalaBrandtCameraMetadata`: :class:`~py123d.datatypes.CameraID.KBCAM_F0`, the
       front camera (3848x2168, about 120 x 67 degrees), anonymized by blurring (``camera_front_blur``, default) or
       ``dnat`` (``dataset.parser.camera_anonymization=dnat``). A missing folder means no camera (the full Frames
       download has no images).
   * - Camera Semantic
     - ✓
     - The ego road (``ego_road.json``) and the lane markings, shaded areas and road paintings (``lane_markings.json``)
       of the keyframe as a label map of the front camera, see
       :class:`~py123d.parser.camera_segmentation_registry.ZodCameraSegmentationLabel`. Written also without images.
   * - Lidars
     - ✓
     -
      One merged lidar with a lidar id per point:

      - :class:`~py123d.datatypes.LidarID.LIDAR_TOP`: VLS-128 (diode index 1-128)
      - :class:`~py123d.datatypes.LidarID.LIDAR_SIDE_RIGHT`: VLP-16 (diode index 129-144)
      - :class:`~py123d.datatypes.LidarID.LIDAR_SIDE_LEFT`: VLP-16 (diode index 145-160)

      Features: intensity, channel (diode index within its lidar) and the point times. ZOD publishes no extrinsics of
      the VLP-16, so all three carry the VLS-128 extrinsic. The returns from the ego vehicle are removed as in the
      devkit (``dataset.parser.remove_ego_returns=false`` keeps them).
   * - Radar
     - ✓
     - Sequences and Drives: :class:`~py123d.datatypes.RadarID.RADAR_FRONT`, one scan per ``scan_index`` of the
       radar file, from spherical coordinates into the reference frame (``FC.radar_extrinsics``). Features: point
       times, radial velocity (``range_rate``), received signal strength (``amplitude``), confidence (``quality``) and
       quality-valid flag (``validity``).
   * - IMU and GNSS
     - ✓
     - Where ``oxts.hdf5`` is present: the OxTS gyroscope and accelerometer (:class:`~py123d.datatypes.Imu`
       ``imu.oxts``, in the OxTS frame: x forward, y right, z down, with the extrinsic rotation into the reference
       frame) and position fixes (``gnss.oxts``: position standard deviations, satellites, NED velocity, the origin of
       the ego poses as datum). Sequences and Drives: the vehicle's satellite positioning (``gnss.satellite``).
   * - Custom
     - ✓
     -
      - ``zod_annotations`` at the keyframe: the 2D boxes of all objects, the traffic signs (2D boxes, 156 classes,
        properties), the ego road and lane-marking polygons and polylines, the road condition and ``metadata.json``.
      - ``zod_vehicle_controls`` and ``zod_vehicle_state`` (Sequences and Drives): the signals of
        ``vehicle_data.hdf5`` (pedals, steering wheel, turn indicator; roll and pitch rate, velocities,
        accelerations, body height and pitch).


.. dropdown:: Dataset Specific

  .. autoclass:: py123d.parser.registry.ZodBoxDetectionLabel
    :members:
    :no-index:
    :no-inherited-members:

  .. autoclass:: py123d.parser.camera_segmentation_registry.ZodCameraSegmentationLabel
    :members:
    :no-index:
    :no-inherited-members:


Download
~~~~~~~~

ZOD is downloaded with the `ZOD devkit <https://github.com/zenseact/zod>`_ (``pip install zod``, ``zod download``).
The OxTS and vehicle data are read with h5py: ``pip install py123d[zod]``. The 123D conversion expects the devkit's
layout:

.. code-block:: text

  $ZOD_DATA_ROOT/
  ├── trainval-frames-full.json
  ├── trainval-frames-mini.json
  ├── trainval-sequences-mini.json
  ├── trainval-drives-mini.json
  ├── single_frames/
  │   └── 000000/
  │       ├── annotations/          (object_detection.json, lane_markings.json, ego_road.json, ...)
  │       ├── calibration.json
  │       ├── ego_motion.json
  │       ├── metadata.json
  │       ├── camera_front_blur/    (optional)
  │       └── lidar_velodyne/
  ├── sequences/
  │   └── 000000/                   (as a frame, plus radar_front/, oxts.hdf5 and vehicle_data.hdf5)
  └── drives/

Entries without calibration, ego motion or lidar scans are skipped with a warning.


Conversion
~~~~~~~~~~

.. code-block:: bash

  export ZOD_DATA_ROOT=/path/to/zod
  py123d-conversion dataset=zod-mini                       # Frames mini
  py123d-conversion dataset=zod codec=kedec                # Frames full, kedec lidar (and AV1 camera)
  py123d-conversion dataset=zod-sequences-mini codec=kedec
  py123d-conversion dataset=zod-drives-mini async_conversion=true

.. note::
  Without a codec, the logs store the relative paths of the lidar scans (compensated when read, ``$ZOD_DATA_ROOT``
  must be set) and the original JPEG images. The annotation label maps are created in memory and need a camera store
  option other than ``"path"`` (or ``dataset.parser.camera_annotation_maps=false``). With ``codec=kedec`` the images
  are AV1 video (NVENC); ``gpus_per_task=null`` keeps Ray from reserving GPUs for a conversion without images
  (the full Frames download).


Dataset Issues
~~~~~~~~~~~~~~

* The ego poses of some frames have a heading far from the direction of travel (frame 062592 of the mini version:
  about 50 degrees off, from a poor OxTS solution). Their sweeps do not line up; the parser warns about each such entry.
* Some scans are incomplete (frame 062592: 4 of its 21 scans hold about 35k instead of 225k points).
* A few 3D boxes have broken values (e.g. a pole 1.4e16 m away); boxes farther than 500 m are skipped.
* The altitude reference of the OxTS ``posAlt`` (WGS-84 ellipsoid or geoid; the files also give the ``undulation``,
  35 to 40 m) is not documented; it is stored as given.
* The mini Sequences and Drives list radar files that are not in their archives.
* Not converted: the radar ``mode`` field, the camera's ``undistortion`` coefficients (the model is inverted
  numerically), the OxTS orientation, velocities and ECEF positions, and the tire steering angle (ZOD gives the
  steering wheel angle without the steering ratio).


Citation
~~~~~~~~

.. code-block:: bibtex

  @inproceedings{alibeigi2023zenseact,
    title={Zenseact Open Dataset: A large-scale and diverse multimodal dataset for autonomous driving},
    author={Alibeigi, Mina and Ljungbergh, William and Tonderski, Adam and Hess, Georg and Lilja, Adam and Lindstr{\"o}m, Carl and Motorniuk, Daria and Fu, Junsheng and Widahl, Jenny and Petersson, Christoffer},
    booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
    year={2023}
  }
