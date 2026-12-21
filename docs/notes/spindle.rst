Spindle Lidar Codec
===================

`Spindle <https://github.com/nightrome/spindle-lidar>`_ (Holger Caesar) is a lidar codec for spinning lidars. It
places every point of a sweep in the grid of firings and lasers, predicts its direction from the cell and stores a
range and two small corrections. Every point stays within a bound of its original position (2 cm by default). The
order of the points is kept, except for AV2 (points of the same time come back sorted) and NCore and PhysicalAI-AV
(sorted by lidar, time and laser, as the order of their original data carries no information). Every feature is kept:
the time within 1 microsecond, the intensity with a rank correlation of at least 0.98 per sweep (not its values), the
others exactly.

Spindle is an optional extra and no dataset uses it by default:

.. code-block:: bash

  pip install "py123d[spindle]"  # Python 3.10 or newer

The codec lives in the package ``spindle-lidar``. py123d registers it as the lidar codec ``"spindle"`` and imports the
package on the first sweep that is encoded or decoded. Reading a log written with Spindle needs the package as well.


Which lidars use Spindle
------------------------

Spindle is made for lidars that spin. 123D picks the codec of every lidar from the log writer configuration. The
configuration ``codec=spindle`` sets:

.. code-block:: yaml

  log_writer_config:
    lidar_store_option: "binary"
    lidar_codec: "kedec"                 # every lidar, unless one of the next settings picks another codec
    lidar_codec_spinning: "spindle"      # the lidars whose lidar model says SPINNING
    lidar_codec_nonspinning: "smallest"  # the other lidars: the smaller blob of kedec and Spindle, sweep by sweep
    lidar_codecs: {}                     # codec by lidar, e.g. {LIDAR_TOP: spindle}; it comes first

The codec of a lidar is, in this order:

1. the codec in ``lidar_codecs`` under the name of its ``LidarID`` (e.g. ``LIDAR_TOP``) or its lidar name,
2. ``lidar_codec_spinning`` if its ``LidarMetadata.lidar_model`` has the scan pattern ``SPINNING``,
3. ``lidar_codec_nonspinning`` for a lidar without a lidar model or one that does not spin (``RASTER``, e.g. a
   solid-state lidar),
4. ``lidar_codec``.

``smallest`` codes every sweep of such a lidar with ``lidar_codec`` and with ``lidar_codec_spinning`` and keeps the
smaller blob. Spindle stores a lidar whose lidar model does not spin on its grid of the bound at once (or with a
configuration shipped for it), without fitting a configuration, which would take seconds per sweep and lose to the
grid. A lidar without a lidar model may spin: Spindle tries its configurations on it. A lidar model with the scan
pattern ``UNKNOWN`` counts as one that does not spin (e.g. the pseudo lidar of ROADWork4D). The parser of a dataset
states the lidar model once:

.. code-block:: python

  LidarMetadata(
      lidar_name="lidar_top",
      lidar_id=LidarID.LIDAR_TOP,
      lidar_to_imu_se3=lidar_to_imu_se3,
      lidar_model=LidarModel(model_name="Velodyne HDL-32E", scan_pattern=LidarScanPattern.SPINNING),
  )

Of the lidar model, Spindle only uses the scan pattern, to skip the fit on a lidar that does not spin.

A lidar file of one lidar stores the blobs of the codec of that lidar (with ``smallest``, of the codec that won the
sweep). A merged lidar file (several lidars in one sweep, told apart by the feature ``ids``) whose lidars use different
codecs stores a per-lidar blob per sweep: the points of every codec are coded with that codec (every lidar of
``smallest`` on its own), and the blob records which rows went where. The reader puts every row back at its place.
The rows of a codec that keeps the order (LAZ, Draco, IPC, Spindle for most datasets) come back in the order of the
input, the rows of kedec, or of Spindle where it reorders, in the order that codec gives. All features are kept. Logs
written before, with one codec for all lidars, read as before.


How Spindle codes a lidar
-------------------------

Every lidar of a sweep is coded on its own, in the frame of the lidar:

- With the Spindle configuration that ``spindle-lidar`` ships for the dataset and the lidar, where there is one.
- Else with a configuration that is fitted on the first sweep of the lidar (a few seconds to minutes) and then reused.
  The blob carries it (2 to 4 KB).
- Else, or where Spindle would be larger, on a plain grid within the bound.

The time of every point is kept within 1 microsecond (exact where the configuration says so), the laser and every
other feature are exact. Encoding takes about 0.05 to 0.3 s per sweep. The first sweep of a new installation compiles
Spindle's Numba functions (about 30 s, cached on disk).


Bits per point
--------------

Measured on held-out logs of every dataset of 123D with ``codec=spindle`` (Dec. 13, 2026), every Spindle point within
2 cm. "123D" is the lidar codec of the dataset configuration (LAZ where a dataset keeps its lidar in the original
files). The mean is weighted by points.

.. list-table::
   :header-rows: 1

   * - Dataset
     - 123D (codec)
     - kedec
     - ``codec=spindle``
   * - Argoverse 2
     - 56.1 (ipc_zstd)
     - 17.6
     - **14.2**
   * - CARLA (LEAD)
     - 15.1 (LAZ)
     - 18.4
     - **7.7**
   * - Griffin
     - 34.8 (LAZ)
     - 33.0
     - **12.1**
   * - KITScenes (7 lidars)
     - 101.8 (ipc_lz4)
     - 28.8
     - **15.3**
   * - KITTI-360
     - 17.3 (LAZ)
     - 15.9
     - **6.8**
   * - NCore
     - 41.2 (LAZ)
     - 8.2
     - **4.8**
   * - nuPlan
     - 35.2 (LAZ)
     - 25.5
     - **9.1**
   * - nuReasoning
     - 46.5 (LAZ)
     - 34.8
     - **22.9**
   * - nuScenes
     - 29.3 (LAZ)
     - 13.7
     - **5.5**
   * - ONCE
     - 29.2 (LAZ)
     - 6.8
     - **5.2**
   * - PandaSet (2 lidars)
     - 40.1 (LAZ)
     - 20.3
     - **18.1**
   * - PhysicalAI-AV
     - 43.2 (LAZ)
     - 8.3
     - **4.9**
   * - TruckDrive, Ouster lidars
     - 26.1 to 28.8 (LAZ)
     - 11.3 to 13.0
     - **5.1**
   * - Waymo (5 lidars)
     - 47.6 (LAZ)
     - 40.9
     - **10.6**
   * - ZOD (3 lidars)
     - 50.0 (LAZ)
     - 16.9
     - **13.1**

The lidars that do not spin keep the smaller of kedec and Spindle's grid. In PandaSet, kedec won every sweep of the
PandarGT (24.4). In KITScenes, Spindle's grid won every sweep of the four raster lidars (21.8 to 26.3, kedec 42.6 to
44.5). The Aeva lidars of TruckDrive stay with kedec.

Keeping the smaller blob costs encoding time, since a sweep of a lidar that does not spin is coded twice. On the grid
this takes 0.3 to 0.7 s per sweep, against 0.1 to 0.3 s for kedec. Over these logs, ``codec=spindle`` encoded the lidars
in 3.5 to 4.4 times the time of kedec.


Converting and transcoding
--------------------------

The codec configuration ``spindle`` takes the kedec codecs (:doc:`kedec`) and adds Spindle for the spinning lidars:

.. code-block:: bash

  py123d-conversion dataset=av2-sensor codec=spindle

Or set it on its own:

.. code-block:: bash

  py123d-conversion dataset=pandaset dataset.log_writer_config.lidar_store_option=binary \
    dataset.log_writer_config.lidar_codec=kedec +dataset.log_writer_config.lidar_codec_spinning=spindle

Logs that were converted without lidar models name their spinning lidars in ``lidar_codecs``:

.. code-block:: bash

  py123d-transcode source_logs_root=/data/123D/logs target_logs_root=/data/123D_spindle/logs splits=[pandaset_train] \
    'log_writer_config.lidar_codecs={LIDAR_TOP: spindle}'

``py123d-transcode`` writes the cameras with its own default (AV1, see :doc:`kedec`). The settings of Spindle are
``spindle_bound_m`` (the largest error of every point in meters, 0.02) and ``spindle_dataset`` (the dataset whose
configurations are used; empty means the dataset of the log). A lidar Arrow file carries the schema-metadata key
``codec``: the codec, the versions of py123d and spindle-lidar and the ``spindle_*`` settings. A merged file whose
lidars use different codecs has the codec ``per_lidar``, the codec of every lidar (``lidar_codecs``) and the
description of every codec (``codecs``).
