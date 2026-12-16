Export to NCore (NuRec, AlpaSim)
================================

``py123d-export-ncore`` writes a 123D log, or a time window of it, as an NCore V4 sequence: the input of NuRec's
reconstruction and, through it, of AlpaSim. It is the inverse of the NCore parser (:mod:`py123d.parser.ncore`) and
needs the ``ncore`` extra (``pip install py123d[ncore]``).

.. code-block:: bash

   py123d-export-ncore log_dir=/data/123D/logs/kesai_train/20260716_143503_01 output_dir=/data/ncore \
       config.start_s=425 config.duration_s=30 \
       config.cameras=[ftcam_f0,ftcam_l0,ftcam_r0,ftcam_l1,ftcam_r1,ftcam_l2,ftcam_r2,ftcam_b0] \
       config.lidars=[lidar_top,lidar_front,lidar_back,lidar_side_left,lidar_side_right]

The sequence is written to ``<output_dir>/<sequence id>/``; ``<sequence id>.json`` in it is the dataset path NuRec
takes. The 123D log is only read. The options and their defaults are in
``script/config/export_ncore/default_export_ncore.yaml`` (:class:`~py123d.exporter.ncore.ncore_exporter.NCoreExportConfig`).

What is written
---------------

.. list-table::
   :header-rows: 1
   :widths: 20 80

   * - NCore component
     - From the 123D log
   * - Poses
     - ``rig -> world`` from ``ego_state_se3`` at its own rate. ``world`` is the first exported rig pose with its yaw
       only (z up, trajectory starting at the origin); ``world -> world_global`` links back to the global frame of
       the log. Static ``<sensor> -> rig`` poses from the sensor extrinsics.
   * - Intrinsics
     - F-theta cameras only, scaled with ``image_scale``. No lidar intrinsics (model-free lidar in NuRec).
   * - Cameras
     - Every frame whose readout ``[time stamp, time stamp + rolling_shutter_us]`` lies in the window, as JPEG.
       123D stamps the start of the top-to-bottom readout and has no field for its duration, so
       ``rolling_shutter_us`` is an option (default 0, a global shutter).
   * - Lidars
     - Every sweep in the window as rays (direction and distance in the sensor frame) with the time stamp of each
       point, so NCore compensates the motion. Returns inside the padded ego box and beyond ``max_range_m`` are
       dropped. A lidar whose boresight is horizontal gets a sensor frame with x along the boresight and z up.
   * - Cuboids
     - If the log has ``box_detections_se3``: one observation per box and box frame in the component
       ``cuboid_instance`` (train NuRec with ``dataset.cuboids_component_group=<cuboid_instance>``), anchored in
       ``world`` with ``LabelSource.AUTOLABEL``. The class is the lower-case name of the box label, renamed through
       ``cuboid_class_names`` into the names of NuRec's layers (``car`` -> ``automobile``, ``truck`` ->
       ``heavy_truck``, ...): NuRec drops a moving track whose class name matches none of its layers. Two-wheelers
       that never move more than ``parked_two_wheeler_m`` in the window are left out, as NuRec treats every
       two-wheeler as moving.

Label logs
----------

Labels made after the conversion (for example by the autolabeler: refined ego poses and boxes with tracks) live in a
123D log of their own that links to the sensor files of the source log. Exporting that log gives a sequence with the
refined poses and the boxes as cuboids; nothing else has to be passed. All boxes of the log are exported but
parked two-wheelers, so boxes the labeler is not sure of have to be left out when the label log is written.

Checks
------

Exported from the KE:SAI sample log, the sequence equals the one the first converter (a stand-alone script) wrote:
rig poses within 1e-6 m, identical intrinsics, extrinsics, images, lidar rays and point time stamps
(13 Nov 2026, log ``20260716_143503_01``, 425-428 s, two cameras and two lidars).
