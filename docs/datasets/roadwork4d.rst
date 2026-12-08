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
   * **Splits:** End-to-end (E2E) uses 3,732 training snippets. Closed-loop
     (CL) uses 1,689 of those for training. Both share the same 512 evaluation
     snippets in ``roadwork4d_clean_500.yaml``.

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

   py123d-conversion dataset=roadwork4d 'dataset.parser.splits=[roadwork4d_eval]'
   py123d-viser scene_filter=roadwork4d_eval

Use the same selection names for conversion (``dataset.parser.splits``) and
viewing (``scene_filter``):

==============================  =====  ==============================================
Selection                       Clips  Snippets included
==============================  =====  ==============================================
``roadwork4d_e2e``              4,244  All released snippets (default conversion)
``roadwork4d_e2e_train``        3,732  All E2E training snippets
``roadwork4d_e2e_only_train``   2,043  E2E training snippets outside CL
``roadwork4d_cl``               2,201  CL training and shared evaluation
``roadwork4d_cl_train``         1,689  CL training snippets
``roadwork4d_eval``               512  Shared held-out evaluation
==============================  =====  ==============================================

Each converted log belongs to one of three directories: ``roadwork4d_cl_train``,
``roadwork4d_e2e_only_train``, or ``roadwork4d_eval``. Broader selections combine
those directories. Overlapping conversion selections write each snippet once.

By default the converter writes source frames from 5 s (inclusive) to 20 s
(exclusive). A complete rollout contains 75 frames at 5 Hz, with source
timestamps from 5.0 to 19.8 s. Shorter snippets end at their last available
frame. The scene API and viewer use the stored rollout. For full snippets, set
``dataset.parser.start_time_s=0 dataset.parser.end_time_s=null`` during conversion.

To select individual mounted snippets, set ``dataset.parser.snippet_names=[...]``.
Use ``dataset.parser.scenario_filter`` to further narrow a selection to a
named release filter, such as ``roadwork4d_train_3city``.

Each of ``include_camera``, ``include_depth``, and ``include_map`` can be disabled under
``dataset.parser``. Path-only camera storage requires complete, pre-extracted
JPEGs under ``images/<snippet>/``.

Citation
~~~~~~~~

See the `release citations <https://github.com/anuragxel/roadwork4d-dataset#citation>`_
for ROADWork and Dash2Sim.
