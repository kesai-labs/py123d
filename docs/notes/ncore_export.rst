Export to NCore (NuRec, AlpaSim)
================================

``py123d-export-ncore`` writes a 123D log, or a time window of it, as an NCore V4 sequence: the input of NuRec's
reconstruction and, through it, of AlpaSim. It is the inverse of the NCore parser (:mod:`py123d.parser.ncore`) and
needs the ``ncore`` extra (``pip install py123d[ncore]``).

.. code-block:: bash

   py123d-export-ncore log_dir=/data/123D/logs/physical-ai-av_val/00622e45-2222-4e42-8eea-133319c9bd38 \
       output_dir=/data/ncore config.start_s=5 config.duration_s=10 \
       config.cameras=[ftcam_f0,ftcam_l0,ftcam_r0,ftcam_l1,ftcam_r1] config.lidars=[lidar_top] \
       config.lidar_compensated_to=point_time

The sequence is written to ``<output_dir>/<sequence id>/``; ``<sequence id>.json`` in it is the dataset path NuRec
takes. The 123D log is only read. The options and their defaults are in
``script/config/export_ncore/default_export_ncore.yaml``
(:class:`~py123d.exporter.ncore.ncore_exporter.NCoreExportConfig`).

The window (``start_s``, ``duration_s``) has to hold at least two ego states with different time stamps, as NCore
interpolates the trajectory between its poses; otherwise the command stops with an error before it writes anything.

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
       the bottom of the ego box. ``world`` is the first exported rig pose with its yaw only (z up, trajectory
       starting at the origin); ``world -> world_global`` links back to the global frame of the log. Static
       ``<sensor> -> rig`` poses from the sensor extrinsics; the ``vehicle-bbox`` of the sequence is the ego box in
       the rig frame.
   * - Intrinsics
     - F-theta cameras only, scaled with ``image_scale``. No lidar intrinsics (model-free lidar in NuRec).
   * - Cameras
     - Every frame whose readout lies in the window, as JPEG. 123D holds one time stamp per frame and no field for
       the duration of its top-to-bottom readout, nor for the instant of the readout that the stamp marks, so both
       are options: ``rolling_shutter_us`` (default 0, a global shutter) and ``camera_timestamp_at``. With ``start``
       (the default) a frame spans ``[time stamp, time stamp + rolling_shutter_us]``, with ``end``
       ``[time stamp - rolling_shutter_us, time stamp]``. The instant differs by parser: the NCore parser stamps a
       frame with NCore's end-of-frame time, so a log converted from NCore needs ``end``.
   * - Lidars
     - Every sweep in the window as rays (direction and distance in the sensor frame) with the time stamp of each
       point, so NCore compensates the motion. NCore needs the rays as measured: points that 123D stores motion
       compensated into the IMU frame at one time are moved back to where the sensor measured them, with the ego
       poses of the log, and a sweep without per-point time stamps is written with every point at that time. The
       time is ``lidar_compensated_to``: ``start`` or ``end`` of the sweep, or ``ego_state``, the time stamp of the
       ego state on the sweep's sync row (ZOD, whose parser compensates into that pose); ``point_time`` states that
       the points are not compensated. Left unset, the time is the ``target_timestamp_us`` of the sweep's load
       kwargs, which parsers that compensate on load write (ZOD). Only a lidar table that links to the source files
       has load kwargs: one that stores the points themselves (converted with a binary lidar codec, or passed through
       ``py123d-transcode``) has lost that time, so such a log of compensated points **needs the option**. Without
       either the points are taken as measured, each at its own time stamp, with a warning, as the log does not say
       whether they are compensated; NCore would compensate compensated points a second time. A log without
       per-point time stamps is then an error that names the option. A merged lidar table
       (``lidar.lidar_merged.arrow``) is read once a sweep and split per sensor by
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
       If the map of the log has traffic lights, the housing of each light within ``max_range_m`` of the drive is a
       box too, whether the log has ``box_detections_se3`` or not: of class ``traffic_light_class`` and track
       ``traffic_light_<object id>``, at the first and the last time stamp of the sequence, so that its track stays
       in place. ``config.traffic_light_class=null`` exports no light. The lights of a map without elevation
       (``map_has_z`` false) are left out with a warning, as their height is not a height in the global frame. The
       default class is also the class of a box that a dataset labels as a traffic light, so both reach the same
       NuRec layer.

       What NuRec needs to use these boxes: a layer whose ``tracks.label_classes`` lists the class and that keeps
       the poses of tracks that do not move (``keep_all_track_poses: true``, as in NuRec's traffic-light layer); a
       layer for moving objects does not take them. A track needs both of its observations: training on a part of
       the sequence (``seek_offset_sec``, ``duration_sec``) loses the one outside that part and with it the light,
       so export the part instead; and NuRec discards an observation closer to the rig than its minimum distance
       (3 m by default), so a light that the car stands under at the first or the last time stamp is lost as well.

Label logs
----------

Labels made after the conversion (for example by an auto labeling tool: refined ego poses and boxes with tracks) live
in a 123D log of their own that links to the sensor files of the source log. Exporting that log gives a sequence with
the refined poses and the boxes as cuboids; nothing else has to be passed. All boxes of the log are exported but
parked two-wheelers, so boxes the labeler is not sure of have to be left out when the label log is written.
