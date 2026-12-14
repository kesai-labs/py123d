.. _physical_ai_av:

Physical AI AV
--------------

The Physical AI AV dataset provides autonomous driving sensor data collected using the NVIDIA Hyperion 8 platform.
It includes 7 f-theta (fisheye) cameras at ~30 fps, a 360-degree LiDAR at ~10 Hz, auto-labeled 3D bounding box detections,
and high-rate egomotion data (67-100 Hz). The dataset features Draco-compressed LiDAR point clouds with per-point
timestamps and dual egomotion sources (real-time and offline-smoothed).


.. dropdown:: Overview
  :open:

  .. list-table::
    :header-rows: 0
    :widths: 20 60

    * -
      -
    * - :octicon:`download` Download
      - `Hugging Face <https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles>`_
    * - :octicon:`mark-github` Code
      - `NVlabs/physical_ai_av <https://github.com/NVlabs/physical_ai_av>`_
    * - :octicon:`law` License
      - Please refer to the dataset's official license terms.
    * - :octicon:`database` Available splits
      - ``physical-ai-av_train``, ``physical-ai-av_val``, ``physical-ai-av_test``


Sensor Overview
~~~~~~~~~~~~~~~

The following timeplot illustrates the temporal alignment and recording frequency of the available sensors:

.. figure:: /_static/timeplots/sensor_overview_physical-ai-av.svg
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
     - State of the ego vehicle including poses, velocity, and acceleration at 67-100 Hz. Two egomotion sources are available: real-time and offline-smoothed. See :class:`~py123d.datatypes.EgoStateSE3`.
   * - Map
     - X
     - Not available for this dataset.
   * - Bounding Boxes
     - ✓
     - Auto-labeled 3D bounding box detections with 10 semantic classes and track tokens. See :class:`~py123d.parser.registry.PhysicalAIAVBoxDetectionLabel` and :class:`~py123d.datatypes.BoxDetectionsSE3`.
   * - Traffic Lights
     - X
     - Not available for this dataset.
   * - Cameras
     - ✓
     -
      Includes 7 f-theta (fisheye) cameras at ~30 fps, see :class:`~py123d.datatypes.Camera`:

      - :class:`~py123d.datatypes.CameraID.FTCAM_F0` (front wide, 120 fov)
      - :class:`~py123d.datatypes.CameraID.FTCAM_TELE_F0` (front tele, 30 fov)
      - :class:`~py123d.datatypes.CameraID.FTCAM_R0` (cross right, 120 fov)
      - :class:`~py123d.datatypes.CameraID.FTCAM_L0` (cross left, 120 fov)
      - :class:`~py123d.datatypes.CameraID.FTCAM_R1` (rear right, 70 fov)
      - :class:`~py123d.datatypes.CameraID.FTCAM_L1` (rear left, 70 fov)
      - :class:`~py123d.datatypes.CameraID.FTCAM_TELE_B0` (rear tele, 30 fov)

   * - Lidars
     - ✓
     -
      Includes 1 top-mounted 360-degree LiDAR, see :class:`~py123d.datatypes.Lidar`:

      - :class:`~py123d.datatypes.LidarID.LIDAR_TOP` (top 360 fov)

      The lidar model holds the elevation of every one of the 128 rows from ``calibration/lidar_intrinsics.offline`` (the folder name of the release; a folder ``lidar_intrinsics`` is read too).


.. dropdown:: Dataset Specific

  .. autoclass:: py123d.parser.registry.PhysicalAIAVBoxDetectionLabel
    :members:
    :no-index:
    :no-inherited-members:


Download
~~~~~~~~

The dataset can be downloaded from `Hugging Face <https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles>`_.
For additional tools and documentation, see the `Physical AI AV devkit <https://github.com/NVlabs/physical_ai_av>`_.

The release ships the per-clip files in chunk archives (``{feature}.chunk_XXXX.zip``); extract their members into
the following structure. Older revisions store the split in ``clip_index.parquet`` instead of ``splits/default.parquet``.

.. code-block:: none

  $PHYSICAL_AI_AV_DATA_ROOT
  ├── clip_index.parquet
  ├── splits/
  │   └── default.parquet
  ├── calibration/
  │   ├── camera_intrinsics/
  │   │   └── camera_intrinsics.chunk_XXXX.parquet
  │   ├── sensor_extrinsics/
  │   │   └── sensor_extrinsics.chunk_XXXX.parquet
  │   └── vehicle_dimensions/
  │       └── vehicle_dimensions.chunk_XXXX.parquet
  ├── labels/
  │   ├── egomotion/
  │   │   └── {clip_id}.egomotion.parquet
  │   ├── egomotion.offline/
  │   │   └── {clip_id}.egomotion.offline.parquet
  │   └── obstacle.offline/
  │       └── {clip_id}.obstacle.offline.parquet
  ├── lidar/
  │   └── lidar_top_360fov/
  │       └── {clip_id}.lidar_top_360fov.parquet
  └── camera/
      ├── camera_front_wide_120fov/
      ├── camera_front_tele_30fov/
      ├── camera_cross_left_120fov/
      ├── camera_cross_right_120fov/
      ├── camera_rear_left_70fov/
      ├── camera_rear_right_70fov/
      └── camera_rear_tele_30fov/
          ├── {clip_id}.{cam_name}.mp4
          └── {clip_id}.{cam_name}.timestamps.parquet


Installation
~~~~~~~~~~~~

No additional installation steps are required beyond the standard ``py123d`` installation.


Conversion
~~~~~~~~~~

To run the conversion, you need to set the environment variable ``$PHYSICAL_AI_AV_DATA_ROOT``.
You can also override the file path directly:

.. code-block:: bash

  py123d-conversion datasets=["physical-ai-av"] \
  dataset_paths.physical_ai_av_data_root=$PHYSICAL_AI_AV_DATA_ROOT # optional if env variable is set


.. note::
  By default, the conversion stores camera data as JPEG binary and LiDAR data as IPC with LZ4 compression.
  You can adjust these options in the ``physical-ai-av.yaml`` converter configuration.


Dataset Issues
~~~~~~~~~~~~~~

- **Auto-labeled detections:** Bounding box labels are auto-generated and may be noisier than manually annotated datasets.
- **No map data:** This dataset does not include HD-Map information.


Citation
~~~~~~~~

n/a
