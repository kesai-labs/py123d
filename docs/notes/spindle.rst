Spindle Lidar Codec
===================

`Spindle <https://github.com/nightrome/spindle-lidar>`_ (Holger Caesar) is a lidar codec for spinning lidars. It
places every point of a sweep in the grid of firings and lasers, predicts its direction from the cell (the elevation
of the laser, the azimuth of the firing) and stores a range and two small corrections, so that every point lies within
a bound of its original position (2 cm by default). The intensity keeps its ranks, not its values. Solid-state lidars
and clouds merged from several sweeps are not supported.

Spindle is an optional extra and no dataset uses it by default:

.. code-block:: bash

  pip install "py123d[spindle]"  # Python 3.10 or newer

The codec and its adapter to 123D live in the package ``spindle-lidar``; py123d registers it as the lidar codec
``"spindle"`` and imports the package on the first encoded or decoded sweep. Reading a log written with Spindle needs
the package as well.


Lidars
------

Spindle needs to know the lidar. By default it takes it from the ``LidarModel`` in the metadata of every lidar
(``LidarMetadata.lidar_model``): a spinning lidar with the elevation of every laser. A dataset needs no Spindle
configuration of its own; its parser states the lidar model once:

.. code-block:: python

  LidarMetadata(
      lidar_name="LIDAR_TOP",
      lidar_id=LidarID.LIDAR_TOP,
      lidar_to_imu_se3=lidar_to_imu_se3,
      lidar_model=LidarModel(
          model_name="Velodyne HDL-32E",
          scan_pattern=LidarScanPattern.SPINNING,
          laser_elevations=np.deg2rad(np.linspace(-30.67, 10.67, 32)),  # by the value of LidarFeature.CHANNEL
      ),
  )

The points need the feature ``channel`` (the laser). nuScenes and Argoverse 2 have a lidar model so far; a lidar
without one, or one that does not spin, raises an error that names it.

What the codec does with a sweep:

- Every lidar is coded on its own, in its sensor frame. The decoded points come lidar by lidar in the order of
  Spindle's grid, so the order of the input is not kept (as with kedec). All points and features are kept.
- The time of every point (feature ``timestamps``) is exact.
- Points within 1 m of the sensor (the car itself, missing returns that a dataset stores at the sensor) are stored on a
  plain grid of the bound, since the direction of a laser does not predict them. Points that are not finite or beyond
  400 m are stored as they are.

Alternatively, ``spindle_config`` names a configuration that is shipped with ``spindle-lidar`` and was fitted to one
dataset: ``nuscenes_hdl32e``, ``kitti360_hdl64e`` or ``av2_vlp32c``. These keep the order of the file (Argoverse 2: up
to equal times, the times within 1 microsecond), and KITTI-360 recovers the laser of every point from that order.
Waymo is not supported: the adapter of ``spindle-lidar`` reads the TFRecord file, which the writer does not pass to
the codec.

Measured with the default bound of 2 cm, bits per point of the lidar blobs:

.. list-table::
   :header-rows: 1

   * - Data
     - ``LidarModel``
     - ``spindle_config``
     - kedec
   * - nuScenes-mini, 41 keyframes
     - 5.5
     - 4.7 (``nuscenes_hdl32e``)
     - 12.5
   * - Argoverse 2, 24 sweeps of 3 validation logs
     - 9.6
     - 9.7 (``av2_vlp32c``)
     - 18.0

No point was further than 2 cm from its original in either column. The nuScenes configuration is smaller because it
uses a property of the nuScenes files (missing returns stored at the position of the sensor at their firing). As a
whole file, the lidar of the Argoverse 2 validation log ``02678d04-cc9f-3148-9f95-1ba66347dff9`` takes 18.8 MB with the
lidar model (10.5 bits per point), 18.6 MB with ``av2_vlp32c`` and 102.9 MB with ``ipc_zstd``. Encoding takes about
0.3 s per Argoverse 2 sweep (two lidars) and 0.05 s per nuScenes sweep; the first sweep of a new installation compiles
Spindle's Numba functions (about 30 s, cached on disk).


Converting and transcoding
--------------------------

.. code-block:: yaml

  log_writer_config:
    lidar_store_option: "binary"
    lidar_codec: "spindle"
    lidar_codec_config:
      spindle_bound_m: 0.02  # largest position error of every point, in meters
      spindle_config: ""     # empty: from the LidarModel; or a configuration of spindle-lidar, e.g. "av2_vlp32c"

From the command line:

.. code-block:: bash

  py123d-conversion dataset=av2-sensor dataset.log_writer_config.lidar_store_option=binary \
    dataset.log_writer_config.lidar_codec=spindle

  py123d-transcode source_logs_root=/data/123D/logs target_logs_root=/data/123D_spindle/logs splits=[av2-sensor_val] \
    log_writer_config.lidar_codec=spindle

Logs that were converted before the lidar model existed have none in their metadata; transcoding them needs
``+log_writer_config.lidar_codec_config.spindle_config=av2_vlp32c`` (or a new conversion).

``py123d-transcode`` writes the cameras with its own default (AV1, see :doc:`kedec`). The lidar's Arrow file carries
the schema-metadata key ``codec`` with the codec, the versions of py123d and spindle-lidar, and the ``spindle_*``
settings.
