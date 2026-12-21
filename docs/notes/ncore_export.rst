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
     - ``rig -> world`` from ``ego_state_se3`` at its own rate. The rig is where NCore and AlpaSim put it, on the
       ground under the centre of the rear axle: the 123D rear axle frame (``rear_axle_to_imu_se3``) moved down to
       the bottom of the ego box. For a log whose IMU is at the rear axle and whose box centre lies half the box
       height above it (KE:SAI) the rig is the IMU frame. ``world`` is the first exported rig pose with its yaw
       only (z up, trajectory starting at the origin); ``world -> world_global`` links back to the global frame of
       the log. Static ``<sensor> -> rig`` poses from the sensor extrinsics; the ``vehicle-bbox`` of the sequence is
       the ego box in the rig frame.
   * - Intrinsics
     - F-theta cameras only, scaled with ``image_scale``. No lidar intrinsics (model-free lidar in NuRec).
   * - Cameras
     - Every frame whose readout ``[time stamp, time stamp + rolling_shutter_us]`` lies in the window, as JPEG.
       123D stamps the start of the top-to-bottom readout and has no field for its duration, so
       ``rolling_shutter_us`` is an option (default 0, a global shutter).
   * - Lidars
     - Every sweep in the window as rays (direction and distance in the sensor frame) with the time stamp of each
       point, so NCore compensates the motion. NCore needs the rays as measured: points that 123D stores motion
       compensated into the IMU frame at one time are moved back to where the sensor measured them, with the ego
       poses of the log, and a sweep without per-point time stamps is written with every point at that time. The
       time is ``lidar_compensated_to`` (``start`` or ``end`` of the sweep), or else the ``target_timestamp_us`` of
       the sweep's load kwargs, which parsers that compensate on load write (ZOD); without either the points are
       taken as measured, each at its own time stamp, and a log without per-point time stamps is an error that names
       the option. A merged lidar table (``lidar.lidar_merged.arrow``) is read once a sweep and split per sensor by
       the point ids. Returns inside the padded ego box and beyond ``max_range_m`` are dropped. A lidar whose
       boresight is horizontal gets a sensor frame with x along the boresight and z up.
   * - Cuboids
     - If the log has ``box_detections_se3``: one observation per box and box frame in the component
       ``cuboid_instance`` (train NuRec with ``dataset.cuboids_component_group=<cuboid_instance>``), anchored in
       ``world`` with ``LabelSource.AUTOLABEL``. The class is the lower-case name of the box label, renamed through
       ``cuboid_class_names`` into the names of NuRec's layers (``car`` -> ``automobile``, ``truck`` ->
       ``heavy_truck``, ...): NuRec drops a moving track whose class name matches none of its layers. A name that
       already is one of those layer names is kept (PAI's ``heavy_truck``); any other label gets the layer name of
       its default class (vehicle -> ``automobile``, train -> ``train_or_tram_car``, two-wheeler -> ``bicycle``,
       person -> ``pedestrian``), so the labels of nuScenes, nuPlan, WOD, AV2, ZOD and PAI reach NuRec's layers; the
       rest keep their lower-case name. A label that is mapped to itself keeps its name, which matches no layer, so
       NuRec does not move it: a label for parked two-wheelers needs such an entry
       (``+config.cuboid_class_names.parked_two_wheeler=parked_two_wheeler``), or it is exported as ``bicycle``.
       Two-wheelers whose boxes span at least ``parked_two_wheeler_min_s`` and that never move more than
       ``parked_two_wheeler_m`` in the window are left out, as NuRec treats every two-wheeler as moving; one seen for
       less is exported.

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
(13 Nov 2026, log ``20260716_143503_01``, 425-428 s, two cameras and two lidars). The changes of 21 Dec 2026 (rig on
the ground under the rear axle, merged and compensated lidars, class names) leave that sequence byte for byte the
same (log ``20260716_143503_01``, 425-428 s, ``ftcam_f0``, ``lidar_top`` and ``lidar_front``, 2597 cuboids).
``tests/unit/exporter/ncore/test_ncore_export_log.py`` exports synthetic logs (merged and per-sensor lidar tables,
points as measured and compensated to the start or the end of the sweep) and checks that every exported ray, placed
with the rig pose at its time stamp, lands on the static point it measured.

The NCore parser reads NCore's rig as the 123D rear axle, so a sequence exported from a log whose rear axle is not
on the ground comes back with its rear axle on the ground.
