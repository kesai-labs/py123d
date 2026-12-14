.. _carla:

CARLA
-----

CARLA is an open-source simulator for autonomous driving research.
As such CARLA data is synthetic and can be generated with varying sensor and environmental conditions.
The following documentation is largely incomplete and merely describes the provided demo data.

.. note::
  Data from the CARLA simulator can be collected using the `LEAD framework <https://github.com/kesai-labs/lead>`_, which provides a state-of-the-art expert driver in CARLA.

.. dropdown:: Quick Links
  :open:

  .. list-table::
    :header-rows: 0
    :widths: 40 60

    * -
      -
    * - :octicon:`file` Paper
      - `CARLA: An Open Urban Driving Simulator <https://arxiv.org/abs/1711.03938>`_
    * - :octicon:`globe` Website
      - `carla.org/ <https://carla.org/>`_
    * - :octicon:`mark-github` Code
      - `github.com/carla-simulator/carla <https://github.com/carla-simulator/carla>`_
    * - :octicon:`law` License
      - MIT License
    * - :octicon:`database` Available splits
      - n/a


Sensor Overview
~~~~~~~~~~~~~~~

The following timeplot illustrates the temporal alignment and recording frequency of the available sensors:

.. figure:: /_static/timeplots/sensor_overview_carla.svg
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
     - Depending on the collected dataset. For further information, see :class:`~py123d.datatypes.EgoStateSE3`.
   * - Map
     - ✓
     - We included a conversion method of OpenDRIVE maps. For further information, see :class:`~py123d.api.MapAPI`.
   * - Bounding Boxes
     - ✓
     - Depending on the collected dataset. For further information, see :class:`~py123d.datatypes.BoxDetectionsSE3`.
   * - Traffic Lights
     - (✓)
     - The maps provide the traffic lights of the CARLA towns as :class:`~py123d.datatypes.TrafficLight` objects, placed at the signal post of the OpenDRIVE ``<signal>`` with the lanes, stop zone and junction they control. Light states are only available for pre-converted logs (lead123d).
   * - Cameras
     - ✓
     - Depending on the collected dataset. For further information, see :class:`~py123d.datatypes.Camera`.
   * - Lidars
     - ✓
     - Depending on the collected dataset. For further information, see :class:`~py123d.datatypes.Lidar`.


Download
~~~~~~~~

n/a

Installation
~~~~~~~~~~~~

n/a

Dataset Specific
~~~~~~~~~~~~~~~~

.. dropdown:: Box Detection Labels

  .. autoclass:: py123d.parser.registry.DefaultBoxDetectionLabel
    :members:
    :no-index:
    :no-inherited-members:


Dataset Issues
~~~~~~~~~~~~~~

The lidar of the pre-converted logs (lead123d) has these issues:

- The lidar metadata gives the CARLA mounting position (0, 0, 2.5) as ``lidar_to_imu_se3``, but LEAD moves the points
  into the rear axle frame. The points come from (1.649, 0, 2.114). The downloader corrects the pose, the name and the
  sensor model of the lidar (``fix_lidar_metadata``, see :mod:`py123d.parser.lead123d.lead123d_fixes`). It only
  changes logs whose metadata has the pose (0, 0, 2.5). Logs of other LEAD versions are left as they are.
- A sweep holds two simulator frames: the half turns of LEAD's two lidars (64 lasers each, +10 to -30 degrees) of the
  current frame, then those of the frame before, moved into the current ego frame. The points of the frame before
  come from where the lidar was 50 ms earlier (up to 1.1 m behind), so a sweep covers every direction twice. No
  feature tells the two frames apart, and the first sweep of a log has only the current frame.
- The filter in LEAD that removes the points of the ego car, ``(|x| > 2.45) & (|y| > 1.06)``, also removes every point
  within 1.06 m of the x axis (straight ahead and behind) and within 2.45 m of the y axis, at every distance. Only
  ``~((|x| < 2.45) & (|y| < 1.06))`` would remove just the car.

Citation
~~~~~~~~

If you use CARLA in your research, please cite:

.. code-block:: bibtex

  @article{Dosovitskiy2017CORL,
    title = {{CARLA}: {An} Open Urban Driving Simulator},
    author = {Alexey Dosovitskiy and German Ros and Felipe Codevilla and Antonio Lopez and Vladlen Koltun},
    booktitle = {Proceedings of the 1st Annual Conference on Robot Learning},
    year = {2017}
  }
