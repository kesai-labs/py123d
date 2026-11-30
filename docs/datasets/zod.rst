.. _zod:

ZOD Frames
----------

The Zenseact Open Dataset (ZOD) is a multi-modal dataset recorded over two years in 14 European countries. 123D converts
ZOD *Frames*: 100k annotated keyframes, each with an 8 MP front camera image, about two seconds of lidar around it
(one Velodyne VLS-128 and two VLP-16) and high-precision ego poses. Each frame becomes one 123D log. ZOD Sequences and
Drives are not supported.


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
      - ``zod_train`` and ``zod_val`` from ``trainval-frames-<version>.json`` (version ``full`` or ``mini``); blacklisted frames are skipped


Sensor Overview
~~~~~~~~~~~~~~~

A ZOD frame folder holds lidar scans at about 9 Hz around the keyframe (the camera image): 21 scans in the mini version,
the keyframe scan and the scans 2, 4, 6 and 8 before it in the full download. Every scan holds the points of all three
Velodynes in the VLS-128 frame, each point at its own time and not motion compensated. The log of a frame has one
synchronized row per scan, from the first scan up to the keyframe scan (the scan nearest to ``keyframe_time``):

- The points of a scan are motion compensated point by point with the ego poses of ``ego_motion.json`` (as the
  devkit's ``motion_compensate_pointwise``) into the reference frame at one time: ``keyframe_time`` for the keyframe
  scan, and the file-name time plus the same offset (about 28 ms, when the VLS-128 faces forward) for the others.
- The ego pose of the row is interpolated at that time (SLERP), its velocity, acceleration and angular velocity are
  central differences of the ego poses.
- The 3D boxes are given in the lidar frame at the keyframe and are attached to the keyframe row only.

``dataset.parser.include_scans_after_keyframe=true`` also converts the scans after the keyframe, where present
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
     - The poses of ``ego_motion.json``: ZOD's reference frame (ISO 8855, origin at the center of the rear axle) in a
       local frame per frame, see :class:`~py123d.datatypes.EgoStateSE3`. ZOD publishes no vehicle dimensions; the
       parameters are those of a large SUV (an approximation).
   * - Map
     - X
     - n/a
   * - Bounding Boxes
     - ✓
     - At the keyframe, with the :class:`~py123d.parser.registry.ZodBoxDetectionLabel` (class and type of ZOD) and the
       annotation uuid as track token. Objects with a 2D box only are skipped. For more information, see
       :class:`~py123d.datatypes.BoxDetectionsSE3`.
   * - Traffic Lights
     - X
     - n/a
   * - Cameras
     - X
     - Not converted (the full lidar download has no images).
   * - Lidars
     - ✓
     -
      ZOD has 3x :class:`~py123d.datatypes.Lidar`, stored as one merged lidar with a lidar id per point:

      - :class:`~py123d.datatypes.LidarID.LIDAR_TOP`: VLS-128 (diode index 1-128)
      - :class:`~py123d.datatypes.LidarID.LIDAR_SIDE_RIGHT`: VLP-16 (diode index 129-144)
      - :class:`~py123d.datatypes.LidarID.LIDAR_SIDE_LEFT`: VLP-16 (diode index 145-160)

      Features: intensity, channel (diode index within its lidar) and the point times. ZOD publishes no extrinsics of
      the VLP-16, so all three carry the VLS-128 extrinsic. The returns from the ego vehicle are removed as in the devkit
      (``dataset.parser.remove_ego_returns=false`` keeps them).


.. dropdown:: Dataset Specific

  .. autoclass:: py123d.parser.registry.ZodBoxDetectionLabel
    :members:
    :no-index:
    :no-inherited-members:


Download
~~~~~~~~

ZOD is downloaded with the `ZOD devkit <https://github.com/zenseact/zod>`_ (``pip install zod``, ``zod download``). The
conversion needs the frame infos (``trainval-frames-<version>.json``, calibration, ego motion), the annotations and
the lidar, not the images. The 123D conversion expects the following directory structure:

.. code-block:: text

  $ZOD_DATA_ROOT/
  ├── trainval-frames-full.json
  ├── trainval-frames-mini.json
  └── single_frames/
      ├── 000000/
      │   ├── annotations/
      │   │   └── object_detection.json
      │   ├── calibration.json
      │   ├── ego_motion.json
      │   └── lidar_velodyne/
      │       ├── 000000_<vehicle>_<UTC time>.npy
      │       └── ...
      └── ...

Frames without calibration, ego motion or lidar scans are skipped with a warning.


Conversion
~~~~~~~~~~

.. code-block:: bash

  export ZOD_DATA_ROOT=/path/to/zod
  py123d-conversion dataset=zod-mini                 # the mini version
  py123d-conversion dataset=zod codec=kedec          # the full version, sweeps stored with the kedec lidar codec

.. note::
  Without a codec, the logs store only the relative paths of the scans, and the points are motion compensated when
  they are read (``$ZOD_DATA_ROOT`` must be set). With ``codec=kedec``, the compensated sweeps are stored in the logs.
  ZOD Frames has no cameras, so ``gpus_per_task=null`` keeps Ray from reserving GPUs for the AV1 camera encoder.


Dataset Issues
~~~~~~~~~~~~~~

* The ego poses of some frames have a heading far from the direction of travel (frame 062592 of the mini version:
  about 50 degrees off, from a poor OxTS solution). Their sweeps do not line up; the parser warns about each such frame.
* Some scans are incomplete (frame 062592: 4 of its 21 scans hold about 35k instead of 225k points).
* A few 3D boxes have broken values (e.g. a pole 1.4e16 m away); boxes farther than 500 m are skipped.


Citation
~~~~~~~~

.. code-block:: bibtex

  @inproceedings{alibeigi2023zenseact,
    title={Zenseact Open Dataset: A large-scale and diverse multimodal dataset for autonomous driving},
    author={Alibeigi, Mina and Ljungbergh, William and Tonderski, Adam and Hess, Georg and Lilja, Adam and Lindstr{\"o}m, Carl and Motorniuk, Daria and Fu, Junsheng and Widahl, Jenny and Petersson, Christoffer},
    booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision},
    year={2023}
  }
