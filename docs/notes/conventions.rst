Conventions
===========

This page documents the coordinate systems, data representations, and naming
conventions used throughout 123D. All source datasets are converted to these
unified conventions during the conversion step so that downstream code can
work with a single, consistent representation.


Coordinate System
-----------------

123D uses a **right-handed coordinate system** following the
`ISO 8855 <https://www.iso.org/standard/51180.html>`_ ground vehicle standard:

.. code-block:: text

         Z (up)
         |
         |
         |________ Y (left)
        /
       /
      X (forward)

.. list-table::
   :header-rows: 1
   :widths: 15 85

   * - Axis
     - Direction
   * - **X**
     - Forward (longitudinal)
   * - **Y**
     - Left (lateral)
   * - **Z**
     - Up (vertical)

This convention applies to coordinates of the ego vehicle, and other agents or objects.


Rotation Conventions
--------------------

Quaternions
^^^^^^^^^^^

We use quaternions to store or regularly express rotations. Quaternions use the **scalar-first** convention:

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Component
     - Index
     - Description
   * - :math:`q_w`
     - ``QuaternionIndex.QW`` (0)
     - Scalar (real) part
   * - :math:`q_x`
     - ``QuaternionIndex.QX`` (1)
     - Imaginary i component
   * - :math:`q_y`
     - ``QuaternionIndex.QY`` (2)
     - Imaginary j component
   * - :math:`q_z`
     - ``QuaternionIndex.QZ`` (3)
     - Imaginary k component

Quaternions are always **unit quaternions** (normalized to length 1). The
identity rotation is represented as :math:`(1, 0, 0, 0)`.

Euler Angles
^^^^^^^^^^^^

We have some utilities for working with Euler angles. Please be careful of rotations orders. We follow the **Tait-Bryan ZYX intrinsic** convention
(yaw |rarr| pitch |rarr| roll):

.. |rarr| unicode:: U+2192 .. right arrow

.. list-table::
   :header-rows: 1
   :widths: 20 40 40

   * - Component
     - Index
     - Description
   * - Roll
     - ``EulerAnglesIndex.ROLL`` (0)
     - Rotation around the X axis
   * - Pitch
     - ``EulerAnglesIndex.PITCH`` (1)
     - Rotation around the Y axis
   * - Yaw
     - ``EulerAnglesIndex.YAW`` (2)
     - Rotation around the Z axis

The combined rotation matrix is computed as :math:`R = R_z(\text{yaw}) \cdot R_y(\text{pitch}) \cdot R_x(\text{roll})`.

Angles are **always in radians** and normalized to :math:`[-\pi, \pi]` where applicable.



Poses: SE(2) and SE(3)
-----------------------

SE(2): 2D Pose
^^^^^^^^^^^^^^^^

A pose on the 2D plane, stored as a flat array of length 3:

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Component
     - Index
     - Description
   * - x
     - ``PoseSE2Index.X`` (0)
     - Position along the forward axis
   * - y
     - ``PoseSE2Index.Y`` (1)
     - Position along the left axis
   * - yaw
     - ``PoseSE2Index.YAW`` (2)
     - Heading angle (rotation around Z)

The corresponding homogeneous matrix is a :math:`3 \times 3` transformation matrix:

.. math::

   T_{SE(2)} = \begin{bmatrix} \cos\theta & -\sin\theta & t_x \\ \sin\theta & \cos\theta & t_y \\ 0 & 0 & 1 \end{bmatrix}

SE(3): 3D Pose
^^^^^^^^^^^^^^^^

A rigid-body pose in 3D, stored as a flat array of length 7:

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Component
     - Index
     - Description
   * - x
     - ``PoseSE3Index.X`` (0)
     - Position along the forward axis
   * - y
     - ``PoseSE3Index.Y`` (1)
     - Position along the left axis
   * - z
     - ``PoseSE3Index.Z`` (2)
     - Position along the up axis
   * - :math:`q_w`
     - ``PoseSE3Index.QW`` (3)
     - Quaternion scalar part
   * - :math:`q_x`
     - ``PoseSE3Index.QX`` (4)
     - Quaternion i component
   * - :math:`q_y`
     - ``PoseSE3Index.QY`` (5)
     - Quaternion j component
   * - :math:`q_z`
     - ``PoseSE3Index.QZ`` (6)
     - Quaternion k component

The corresponding homogeneous matrix is a :math:`4 \times 4` transformation matrix:

.. math::

   T_{SE(3)} = \begin{bmatrix} R_{3 \times 3} & \mathbf{t} \\ \mathbf{0}^T & 1 \end{bmatrix}


Bounding Boxes
--------------

SE(2) Bounding Box
^^^^^^^^^^^^^^^^^^

A 2D oriented bounding box, stored as a flat array of length 5:

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Component
     - Index
     - Description
   * - x
     - ``BoundingBoxSE2Index.X`` (0)
     - Center x position
   * - y
     - ``BoundingBoxSE2Index.Y`` (1)
     - Center y position
   * - yaw
     - ``BoundingBoxSE2Index.YAW`` (2)
     - Heading angle
   * - length
     - ``BoundingBoxSE2Index.LENGTH`` (3)
     - Extent along X (forward)
   * - width
     - ``BoundingBoxSE2Index.WIDTH`` (4)
     - Extent along Y (left)

SE(3) Bounding Box
^^^^^^^^^^^^^^^^^^

A 3D oriented bounding box, stored as a flat array of length 10:

.. list-table::
   :header-rows: 1
   :widths: 20 30 50

   * - Component
     - Index
     - Description
   * - x, y, z
     - ``BoundingBoxSE3Index.X`` -- ``Z`` (0--2)
     - Center position
   * - :math:`q_w, q_x, q_y, q_z`
     - ``BoundingBoxSE3Index.QW`` -- ``QZ`` (3--6)
     - Orientation quaternion
   * - length
     - ``BoundingBoxSE3Index.LENGTH`` (7)
     - Extent along X (forward)
   * - width
     - ``BoundingBoxSE3Index.WIDTH`` (8)
     - Extent along Y (left)
   * - height
     - ``BoundingBoxSE3Index.HEIGHT`` (9)
     - Extent along Z (up)


.. _lidar-sweeps:

Lidar Sweeps
------------

A spinning lidar takes 50 to 100 ms for a sweep, and the ego vehicle moves meanwhile. The points of a sweep therefore
belong to an ego pose at some moment, and that moment differs by dataset.

:meth:`SceneAPI.get_lidar_at_iteration() <py123d.api.SceneAPI.get_lidar_at_iteration>` returns the points **as the log
stores them**, in the IMU frame. It does not motion compensate them, and the pose that places them in the world is not
always the ego state of the same iteration. For a single sweep at low speed the difference is small. It matters when
sweeps are stacked, placed in the world or compared with boxes at speed.

:func:`~py123d.api.scene.arrow.lidar_sweeps.read_lidar_sweep` takes care of both. It returns the points in the IMU frame
at the end of the sweep, together with the ego pose at that time:

.. code-block:: python

   from py123d.api.scene.arrow.lidar_sweeps import read_lidar_sweep

   sweep = read_lidar_sweep(log_dir, index)  # row `index` of the merged lidar table
   pose = sweep.imu_to_global_at_end         # [4, 4], IMU-to-global at the end of the sweep
   world_xyz = sweep.xyz @ pose[:3, :3].T + pose[:3, 3]

The moment is stated in the log, as ``LidarMetadata.points_posed_at``
(:class:`~py123d.datatypes.LidarPointsPosedAt`). Logs converted before this field existed do not need to be converted
again: the reader then goes by the name of the dataset.

.. list-table::
   :header-rows: 1
   :widths: 22 22 18 38

   * - Dataset
     - ``points_posed_at``
     - Motion compensated
     - Placing the points with the ego state of the same iteration
   * - AV2 (sensor)
     - ``SWEEP_START``
     - Yes
     - Right, except for logs converted with ``async_conversion=true``, where the iteration can hold the ego state of
       another time.
   * - nuScenes
     - ``SWEEP_END``
     - Yes
     - Right, except for logs converted with ``async_conversion=true`` before the log stated ``points_posed_at``, where
       the iteration can hold the next sweep.
   * - nuPlan
     - ``SWEEP_END``
     - Yes
     - Off by up to 5.5 ms of ego motion (about 5 cm at 10 m/s), which ``read_lidar_sweep`` corrects. See also
       :ref:`nuplan-sweep-times`.
   * - WOD-Perception
     - ``SYNC_EGO_STATE``
     - Yes
     - Right.
   * - PandaSet
     - ``SYNC_EGO_STATE``
     - Yes
     - Right.
   * - ZOD
     - ``SYNC_EGO_STATE``
     - Yes, when the points are loaded
     - Right.
   * - KITTI-360
     - ``SYNC_EGO_STATE``
     - **No**
     - Right straight ahead. Behind the vehicle the points are off by up to 50 ms of ego motion (about 0.5 m at 10 m/s).
       The sweeps have no time per point, and ``read_lidar_sweep`` **does not correct this**.
   * - Physical AI AV, NCore
     - ``POINT_TIME``
     - No, but each point has its capture time
     - Off by up to a whole sweep (100 ms) of ego motion (about 1 m at 10 m/s). ``read_lidar_sweep`` corrects this.

For the other datasets the moment is not stated yet. ``read_lidar_sweep`` raises an error for them rather than guess.

Where the points are in the pose of the ego state on the sweep's sync row (``SYNC_EGO_STATE``), ``read_lidar_sweep``
reads only sweeps that share a sync row with an ego state, and raises an error for the others. In logs converted with
the default settings every sweep does; a log converted with ``async_conversion=true`` and a thinned sync table
(``target_iteration_stride`` or ``target_iteration_duration_s`` in its ``SyncConfig``) holds only every n-th sweep
there.

A synchronous conversion puts each sweep on the sync row of its own frame's ego state. An asynchronous one builds the
sync table from time stamps, and gives each such sweep its own ego state only with the sweep's start
(``lidar.<name>.timestamp_us``) as the reference column and the ego state's direction ``forward``, as the configurations
of these four datasets set it; under other settings the conversion stops with an error. Logs converted before
``points_posed_at`` existed may hold sweeps with the ego state of the frame before or after their own, and the reader
cannot tell.

.. _lidar-sweeps-by-time:

Sweeps by Time
^^^^^^^^^^^^^^

``SceneAPI.get_lidar_at_timestamp``, ``get_all_lidar_timestamps`` and ``get_modality_between_timestamps`` go by one
time per sweep: its start (``Lidar.timestamp``). Where the log states ``SWEEP_END`` they go by its end
(``Lidar.timestamp_end``) instead. That is the time of the sweep's boxes and ego state, and where every sweep is kept
the next sweep starts about then, so a lookup by start at the time of the boxes would return the sweep after theirs.
The sync table of a log converted asynchronously pairs such sweeps by their end as well, unless the Lidar is the
reference modality, whose column the ``SyncConfig`` names.

Logs converted before ``points_posed_at`` existed state nothing, and their sweeps are listed and found by their start
as before. For nuScenes the start is 50 ms before the sample's time stamp, so a lookup at one time returns different
sweeps in logs converted before and after the field existed. nuPlan's sweeps are found by their time stamp in both.

.. _nuplan-sweep-times:

nuPlan Sweep Times
^^^^^^^^^^^^^^^^^^

The time stamp of a nuPlan sweep is its **end**, as in nuScenes. Logs converted before ``points_posed_at`` existed hold
it as the start of the sweep (``Lidar.timestamp``), and an end 50 ms after it. ``read_lidar_sweep`` corrects the times
of these logs, so they do not need to be converted again. ``SceneAPI.get_lidar_at_iteration`` returns the times as the
log stores them, and ``SceneAPI.get_lidar_at_timestamp`` finds a sweep by its time stamp in both (see
:ref:`lidar-sweeps-by-time`).

Measured on converted logs, nuPlan's sweeps and images also lie later than its ego poses say: the orientation of the
lidar by 20 ms, its position by 40 to 55 ms. The likely cause is that the ego poses are stamped late. 123D **does not
correct this**. nuPlan's bounding boxes are placed with the same poses as the points, so points and boxes agree; both
are off against the map by a few tens of centimetres at 10 m/s.
