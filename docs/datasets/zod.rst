.. _zod:

ZOD
---

The Zenseact Open Dataset (ZOD) is a multi-modal dataset recorded over two years in 14 European countries with an
8 MP front camera, one Velodyne VLS-128 and two VLP-16 lidars, an OxTS GNSS/IMU and the vehicle's own signals. It
has three subsets, each converted with one 123D log
per entry: Frames (100k annotated keyframes with about two seconds of lidar), Sequences (1473 sequences of about 20 s,
annotated at one keyframe) and Drives (29 drives of a few minutes, not annotated).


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
      - `zod.zenseact.com <https://zod.zenseact.com/>`_
    * - :octicon:`mark-github` Code
      - `github.com/zenseact/zod <https://github.com/zenseact/zod>`_
    * - :octicon:`law` License
      - `CC BY-SA 4.0 <https://creativecommons.org/licenses/by-sa/4.0/>`_
    * - :octicon:`database` Available splits
      - ``zod_train``, ``zod_val`` (Frames), ``zod-sequences_train``, ``zod-sequences_val``, ``zod-drives_train``,
        ``zod-drives_val``, and the mini versions ``zod-mini_*``, ``zod-sequences-mini_*``, ``zod-drives-mini_*``


Sensor Overview
~~~~~~~~~~~~~~~

The log of an entry has one row per lidar scan (about 9 Hz): every scan in the entry's folder (a frame has 21, the
keyframe scan and the ten before and after it). Each scan holds the points of all three Velodynes, each point measured at
its own time. ZOD compensates the scans of Sequences and Drives to the file-name time, not those of Frames (the
``is_compensated`` flag of each scan in the info); a compensated scan is moved rigidly with the ego poses of
``ego_motion.json``, each point of a scan that is not with the ego pose at its own time, into the reference frame
(ISO 8855, origin at the center of the rear axle) at one time per scan: ``keyframe_time`` for the keyframe scan
(the scan nearest to it), the file-name time plus the same offset for the others. The camera (10.1 Hz), the radar
(about 16 Hz), the OxTS (100 Hz) and the vehicle signals keep their own times: a row holds of each the sample nearest
to it within 50 ms (``async_conversion=true`` stores every sample). The 3D boxes belong to the keyframe row.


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
       :class:`~py123d.datatypes.EgoStateSE3`. ZOD publishes no vehicle dimensions; the parameters approximate a large
       SUV.
   * - Map
     - X
     - n/a
   * - Bounding Boxes
     - ✓
     - At the keyframe of Frames and Sequences, with the :class:`~py123d.parser.registry.ZodBoxDetectionLabel` and the
       annotation uuid as track token, see :class:`~py123d.datatypes.BoxDetectionsSE3`.
   * - 2D Bounding Boxes
     - ✓
     - At the keyframe image of Frames and Sequences (``box_detections_2d.kbcam_f0``), see
       :class:`~py123d.datatypes.BoxDetections2D`: every object of ``object_detection.json`` (also those without a
       3D box) with the labels of the 3D boxes, and every traffic sign of ``traffic_signs.json`` with a
       ``TRAFFIC_SIGN_*`` label (156 classes); the origin names the annotation project, the track token is the
       annotation uuid (a sign shares it with its object).
   * - Traffic Lights
     - X
     - n/a
   * - Cameras
     - ✓
     - 1x :class:`~py123d.datatypes.KannalaBrandtCameraMetadata`: :class:`~py123d.datatypes.CameraID.KBCAM_F0`, the
       blurred front camera (3848x2168): the keyframe image of a frame, 10.1 Hz in Sequences and Drives.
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

      ZOD gives the points of all three in the VLS-128 frame and publishes no extrinsics of the VLP-16, so all three
      carry the VLS-128 extrinsic. The returns from the ego vehicle are removed as in the devkit.
   * - Radars
     - ✓
     - The front radar of the Sequences and Drives (``radar_front``: one file per sequence or drive, about 16 Hz,
       ±50° azimuth, up to 250 m) as :class:`~py123d.datatypes.RadarID.RADAR_FRONT`, with ``FC.radar_extrinsics``
       (the same for all cars: 3.85 m ahead of the rear axle, at the height of the reference frame, not rotated). Per
       detection: ``radial_velocity`` (``range_rate``, m/s, negative when approaching), ``snr`` (``amplitude``, 9 to
       41; ZOD publishes no unit) and ``confidence`` (``quality``: 0, 1 or 2). Not converted: ``validity`` (1 for every
       detection) and ``mode`` (the range mode of a scan, up to 102 m, 178.5 m or 250 m, which follows the speed).
   * - IMU and GNSS
     - ✓
     - Where ``oxts.hdf5`` is present: the OxTS gyroscope and accelerometer (:class:`~py123d.datatypes.Imu`
       ``imu.oxts``, in the OxTS frame: x forward, y right, z down, with the extrinsic rotation into the reference
       frame) and position fixes (``gnss.oxts``: position standard deviations, satellites, NED velocity, the origin of
       the ego poses as datum). Where ``vehicle_data.hdf5`` is present (Sequences and Drives): the vehicle's satellite
       positioning (``gnss.satellite``).
   * - Custom
     - ✓
     -
      - ``zod_scene`` at the keyframe. Metadata ``scene_tags``: ``metadata.json`` (e.g. ``country_code``,
        ``scraped_weather``, ``road_type``, ``time_of_day``, ``collection_car``) and ``road_condition.json``
        (``wetness``, ``snow_coverage``). Data: ``ego_road`` (ego-road polygons, road-edge and barrier polylines) and
        ``lane_markings`` (polygons with ``InstanceID``), the GeoJSON features as given, in pixels of the keyframe
        image; None where not annotated.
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

ZOD is downloaded with the `ZOD devkit <https://github.com/zenseact/zod>`_ (``pip install "zod[cli]"``,
``zod download``). The 123D conversion expects the devkit's layout:

.. code-block:: text

  $ZOD_DATA_ROOT/
  ├── trainval-frames-full.json
  ├── trainval-frames-mini.json
  ├── trainval-sequences-full.json
  ├── trainval-sequences-mini.json
  ├── trainval-drives-full.json
  ├── trainval-drives-mini.json
  ├── single_frames/
  │   └── 000000/
  │       ├── annotations/
  │       │   └── object_detection.json
  │       ├── calibration.json
  │       ├── ego_motion.json
  │       ├── camera_front_blur/
  │       └── lidar_velodyne/
  ├── sequences/
  │   └── 000000/
  └── drives/
      └── 000000/


Installation
~~~~~~~~~~~~

The OxTS and vehicle data files are read with h5py, in the ``zod`` extras group:

.. code-block:: bash

  pip install py123d[zod]


Conversion
~~~~~~~~~~

.. code-block:: bash

  export ZOD_DATA_ROOT=/path/to/zod
  py123d-conversion dataset=zod                  # Frames
  py123d-conversion dataset=zod-sequences-mini   # also zod-mini, zod-sequences, zod-drives, zod-drives-mini

.. note::
  The conversion of ZOD by default stores the lidar scans as relative file paths (motion compensated when they are
  read) and the camera images as JPEG in the logs: the label map of the keyframe is made in memory, which the
  ``path`` camera store option cannot hold.


Dataset Issues
~~~~~~~~~~~~~~

* The ego poses of some frames have a heading far from the direction of travel (frame 062592 of the mini version:
  about 50 degrees off, from a poor OxTS solution); their scans do not line up.
* A few 3D boxes have broken values (e.g. a pole 1.4e16 m away); boxes farther than 500 m are skipped.
* In the recordings of 2022 (all Sequences and 14 Drives) the radar time stamps lie about 50 to 80 ms after the
  measurement: static radar detections line up best with the LiDAR, and the ego speed seen by the radar with the ego
  poses, when the radar is placed that much earlier. The Drives of 2023-03-02 (000002 to 000017) show no such lag, but
  about one in seven of their radar scans is missing (gaps of about 120 ms). The conversion keeps the time stamps as
  given.
* The radar elevation is never negative (0 to 10.2 degrees in steps of 0.11 degrees): the heights of the radar
  detections are coarse.
* In 11 sequences (e.g. 000028 and 000029) the ego poses move backwards over a part of the sequence while the radar
  sees the vehicle drive forward.


Citation
~~~~~~~~

.. code-block:: bibtex

  @inproceedings{alibeigi2023zenseact,
    title={Zenseact Open Dataset: A large-scale and diverse multimodal dataset for autonomous driving},
    author={Alibeigi, Mina and Ljungbergh, William and Tonderski, Adam and Hess, Georg and Lilja, Adam and Lindstr{\"o}m, Carl and Motorniuk, Daria and Fu, Junsheng and Widahl, Jenny and Petersson, Christoffer},
    booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
    year={2023}
  }
