Scene API
=========

.. autoclass:: py123d.api.SceneAPI
   :autoclasstoc:


Lidar Sweeps
------------

Reads the sweeps of a converted log, placed with the ego pose their points are stored in. See :ref:`lidar-sweeps` for
what each dataset stores.

.. autofunction:: py123d.api.scene.arrow.lidar_sweeps.read_lidar_sweep

.. autoclass:: py123d.api.scene.arrow.lidar_sweeps.LidarSweep
   :no-inherited-members:
   :exclude-members: __init__, __new__

.. autofunction:: py123d.api.scene.arrow.lidar_sweeps.box_detection_sweeps

.. autofunction:: py123d.api.scene.arrow.lidar_sweeps.ego_box

.. autofunction:: py123d.api.scene.arrow.lidar_sweeps.sweep_period_us

.. autofunction:: py123d.api.scene.arrow.lidar_sweeps.lidar_extrinsic_is_known
