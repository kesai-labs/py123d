.. _roadwork4d:

ROADWork4D
----------

ROADWork4D reconstructs dashcam drives through US work zones. The converter
writes one 5 Hz log per snippet, with timestamps relative to its first frame.

.. dropdown:: Overview
   :open:

   * **Paper:** `Dash2Sim <https://arxiv.org/abs/2606.07366>`_
   * **Download:** `ROADWork4D release <https://huggingface.co/datasets/anuragxel/roadwork4d-dataset>`_
   * **License:** `Open Data Commons Attribution License v1.0 <https://opendatacommons.org/licenses/by/1-0/>`_
   * **Splits:** 3,732 train and 512 test snippets. The official
     ``roadwork4d_clean_500.yaml`` defines the held-out set.

Available Modalities
~~~~~~~~~~~~~~~~~~~~

.. list-table::
   :header-rows: 1

   * - Modality
     - Conversion
   * - Ego poses and 3D boxes
     - A single rigid ECEF-to-ENU transform, anchored at the first pose,
       preserves camera-relative geometry on slopes. Boxes retain all 11
       source categories and snippet-scoped track IDs.
   * - Front camera
     - Raw JPEGs with the released radial distortion, embedded by default.
   * - Front pseudo-lidar
     - Metric depth back-projected into camera-centred forward, left, up axes.
       Points use the release continuity mask. The default stores references
       to the depth HDF5 and requires ``ROADWORK4D_DATA_ROOT`` at read time.
   * - Per-log map
     - 2D lane centerlines with boundaries inferred from the nominal lane width.

Installation
~~~~~~~~~~~~

From the py123d checkout, install the release reader and conversion extra
together using Python 3.10 or newer. Install FFmpeg for conversion from video.

.. code-block:: bash

   git clone https://github.com/anuragxel/roadwork4d-dataset.git
   export ROADWORK4D_DATA_ROOT="$PWD/roadwork4d-dataset"
   python -m pip install -e "$ROADWORK4D_DATA_ROOT" -e '.[roadwork4d]'
   export PY123D_DATA_ROOT=/path/to/converted-data

Place or symlink the release's ``core/``, ``video/``, and ``depth/`` directories
under ``ROADWORK4D_DATA_ROOT``. If using a separate data root, set
``dataset.parser.scenario_filters_root`` to the reader's ``scenario_filters/`` directory.

Conversion
~~~~~~~~~~

.. code-block:: bash

   py123d-conversion dataset=roadwork4d 'dataset.parser.splits=[roadwork4d_test]'
   py123d-viser scene_filter=roadwork4d

To select individual mounted snippets, set ``dataset.parser.snippet_names=[...]``.
Use ``dataset.parser.scenario_filter`` for a named release filter. Each of
``include_camera``, ``include_depth``, and ``include_map`` can be disabled under
``dataset.parser``. Path-only camera storage requires complete, pre-extracted
JPEGs under ``images/<snippet>/``.

Citation
~~~~~~~~

See the `release citations <https://github.com/anuragxel/roadwork4d-dataset#citation>`_
for ROADWork and Dash2Sim.
