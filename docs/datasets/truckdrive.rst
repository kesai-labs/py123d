.. _truckdrive:

TruckDrive
----------

.. warning::

  **Experimental Dataset Support**

  TruckDrive support is currently experimental and may still change.
  If you run into issues, please open a bug report on
  `GitHub Issues <https://github.com/kesai-labs/py123d/issues>`_.

TruckDrive is a long-range autonomous highway driving dataset designed for heavy-truck safety,
perception, prediction, and planning research. It targets high-speed highway operation, where reliable
scene understanding hundreds of meters ahead is required for anticipatory planning and safe braking.

The py123d integration supports multi-camera and multi-lidar scene conversion, per-frame ego states,
3D bounding boxes (where available), and per-log lane-map objects.

For extensive details about the dataset contents, sensor setup, and companion tools,
refer to the official TruckDrive repository:
`torc-ai/TruckDrive <https://github.com/torc-ai/TruckDrive>`_.


.. dropdown:: Overview
  :open:

  .. list-table::
    :header-rows: 0
    :widths: 20 60

    * -
      -
    * - :octicon:`download` Download
      - `Hugging Face <https://huggingface.co/datasets/Torc-Robotics/TruckDrive>`_ (gated)
    * - :octicon:`globe` Website
      - `torc-ai.github.io/TruckDrive <https://torc-ai.github.io/TruckDrive/>`_
    * - :octicon:`mark-github` Code
      - `torc-ai/TruckDrive <https://github.com/torc-ai/TruckDrive>`_
    * - :octicon:`law` License
      - Please refer to the dataset's official license terms.
    * - :octicon:`database` Available splits
      - ``truckdrive_train``, ``truckdrive_val``, ``truckdrive_test``


Sensor Overview
~~~~~~~~~~~~~~~

The following timeplot illustrates the temporal alignment and recording frequency of the available sensors
(``scene_21_1``, 15-camera rig):

.. figure:: /_static/timeplots/sensor_overview_truckdrive.svg
   :width: 100%
   :align: center

   Sensor recording timeline.


Available Modalities
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1
   :widths: 20 5 70

   * - **Name**
     - **Available**
     - **Description**
   * - Ego Vehicle
     - ✓
     - Vehicle pose and inferred dynamics from trajectory and calibration data. See :class:`~py123d.datatypes.EgoStateSE3`.
   * - Map
     - ✓
     - Per-log map objects parsed from lane-line and lane-segment annotations (including lane topology). See :class:`~py123d.datatypes.Lane` and :class:`~py123d.datatypes.RoadLine`.
   * - Bounding Boxes
     - ✓
     - 3D box detections with TruckDrive label mapping for train/val scenes. See :class:`~py123d.parser.registry.TruckDriveBoxDetectionLabel` and :class:`~py123d.datatypes.BoxDetectionsSE3`.
   * - Traffic Lights
     - X
     - Not currently exposed as a dedicated detection modality.
   * - Cameras
     - ✓
     -
      Includes up to 15 undistorted Leopard pinhole cameras (8, 11, or 15 depending on the scene) at 5-10 Hz (5 Hz on the 15-camera rig, 10 Hz on the 11-camera rig), see :class:`~py123d.datatypes.Camera`:

      - :class:`~py123d.datatypes.CameraID.PCAM_F0` (forward center, medium)
      - :class:`~py123d.datatypes.CameraID.PCAM_L0` (forward left, medium)
      - :class:`~py123d.datatypes.CameraID.FTCAM_TELE_F0` (forward left, narrow)
      - :class:`~py123d.datatypes.CameraID.PCAM_L1` (forward left, wide)
      - :class:`~py123d.datatypes.CameraID.PCAM_R0` (forward right, medium)
      - :class:`~py123d.datatypes.CameraID.FTCAM_TELE_B0` (forward right, narrow)
      - :class:`~py123d.datatypes.CameraID.PCAM_R2` (forward right, wide)
      - :class:`~py123d.datatypes.CameraID.PCAM_L2` (rearward left bottom, medium)
      - :class:`~py123d.datatypes.CameraID.FTCAM_L0` (rearward left top, medium)
      - :class:`~py123d.datatypes.CameraID.PCAM_B0` (rearward right bottom, medium)
      - :class:`~py123d.datatypes.CameraID.FTCAM_R0` (rearward right top, medium)
      - :class:`~py123d.datatypes.CameraID.FTCAM_L1` (sideward left front, wide)
      - :class:`~py123d.datatypes.CameraID.FTCAM_L2` (sideward left back, wide)
      - :class:`~py123d.datatypes.CameraID.FTCAM_R1` (sideward right front, wide)
      - :class:`~py123d.datatypes.CameraID.FTCAM_R2` (sideward right back, wide)

   * - Lidars
     - ✓
     -
      Includes 10 lidars stored as 4 streams at 10 Hz, see :class:`~py123d.datatypes.Lidar`:

      - :class:`~py123d.datatypes.LidarID.LIDAR_AEVAS_JOINED` (7 AEVA FMCW lidars, provided by the dataset as one joint point cloud)
      - :class:`~py123d.datatypes.LidarID.LIDAR_FRONT` (Ouster, forward center)
      - :class:`~py123d.datatypes.LidarID.LIDAR_SIDE_LEFT` (Ouster, sideward left)
      - :class:`~py123d.datatypes.LidarID.LIDAR_SIDE_RIGHT` (Ouster, sideward right)

      Per-point time is in microseconds on the scene clock (file time plus the offset of every point).
      The Aeva stream keeps the intensity (column 4 of the files, in dB, mapped to uint8 in steps of 0.308 dB),
      the radial velocity in m/s (column 3), the reflectivity (column 5, float) and the sensor 1 to 7 (column 7).
      The pose of every Aeva sensor is in ``LidarMetadata.sensors_to_imu_se3``. The velocity vector of the files
      (columns 8 to 10) is not kept: it is the radial velocity times the unit ray from the sensor.
      The devkit README swaps columns 3 and 4; the order above is the one of the data.
      The Ouster streams keep the reflectivity (column 5, 0 to 255) as intensity and the ring (column 6) as channel.
      The Ouster signal (column 3) is not kept.
      Lidar models: Aeva Aeries II (raster scan), Ouster OS1-128 (forward center) and OS0-128 (sideward).


.. dropdown:: Dataset Specific

  .. autoclass:: py123d.parser.registry.TruckDriveBoxDetectionLabel
    :members:
    :no-index:
    :no-inherited-members:


Download
~~~~~~~~

TruckDrive is distributed as a gated Hugging Face dataset.
After requesting access, export a token and download selected scenes with:

.. code-block:: bash

  pip install py123d[hf]
  export HF_TOKEN=hf_...

  py123d-download dataset=truckdrive \
      'dataset.downloader.scenes=[scene_28_1]'

By default, the downloader fetches camera, lidar, poses, calibrations, and annotation archives
and extracts them into the expected on-disk layout.


Installation
~~~~~~~~~~~~

The parser itself is included in ``py123d``. Install the ``hf`` extra if you want to use
the built-in Hugging Face downloader:

.. code-block:: bash

  pip install py123d[hf]


Conversion
~~~~~~~~~~

**Local mode** (already downloaded scenes):

.. code-block:: bash

  export TRUCKDRIVE_DATA_ROOT=/path/to/TruckDrive
  py123d-conversion dataset=truckdrive

  # Convert a custom scene list:
  py123d-conversion dataset=truckdrive \
      'dataset.parser.scene_names=[scene_28_1,scene_35_1]'


**Streaming mode** (download + convert in one run):

.. code-block:: bash

  export HF_TOKEN=hf_...
  py123d-conversion dataset=truckdrive-stream \
      'dataset.parser.scene_names=[scene_28_1]'

In streaming mode, scenes are downloaded to ``$PY123D_DATA_ROOT/.download/truckdrive``,
converted, then deleted.


Dataset Issues
~~~~~~~~~~~~~~

- ``truckdrive_test`` scenes currently lack the ground-truth trajectory/annotations
  needed for full log conversion, so the current parser skips test logs in
  ``get_log_parsers()``.
- Sensor frequencies and annotation completeness can vary by scene; verify assumptions for downstream training/evaluation.


Citation
~~~~~~~~

If you use this dataset in your research, please cite:

.. code-block:: bibtex

  @inproceedings{ghilotti2026truckdrive,
    author    = {Ghilotti, Filippo and Palladin, Edoardo and Brucker, Samuel and Sigal, Adam and Bijelic, Mario and Heide, Felix},
    title     = {TruckDrive: Long-Range Autonomous Highway Driving Dataset},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    year      = {2026},
  }
