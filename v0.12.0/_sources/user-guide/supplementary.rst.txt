=====================
Supplementary scripts
=====================

The ``scripts/`` directory contains utilities for modifying existing ctapipe HDF5
files:

``select_subarray_events.py``
    Select subarray-level DL2 predictions for events reconstructed with
    different telescope combinations. For each reconstruction task and event
    ``(obs_id, event_id)`` pair, the script selects a valid prediction with
    the most telescopes; if none is valid, it retains an invalid prediction.
    It writes the selected tables to a new HDF5 file, using the input with
    the largest subarray as the base.

    Provide files as positional arguments or select them from a directory.
    There must be exactly one input with the largest telescope count, and
    telescope combinations must be unique. Input files must contain the
    configured subarray prediction tables. The script checks that the output
    has the same number of rows as the largest-subarray input for each task.

    .. code-block:: console

       python scripts/select_subarray_events.py --input-dir predictions --pattern '*.dl2.h5' --output selected.dl2.h5

    By default, the script selects ``particle_type``, ``energy`` and
    ``geometry`` using the ``CTLearnClassifier``, ``CTLearnRegressor`` and
    ``CTLearnSkyReconstructor`` tables, respectively. Use ``--reco-tasks``
    and the ``SelectSubarrayEvents.table_names`` configuration to change
    these. The default output is ``output.dl2.h5``; use ``--overwrite`` to
    replace an existing output. R0 and R1 waveforms, DL1 images and true images
    are excluded by default; their corresponding flags enable them. Run
    ``python scripts/select_subarray_events.py --help-all`` for all options.

    The script is also available for
    :download:`download <../../../scripts/select_subarray_events.py>`.

``append_subarray_table.py``
    Build subarray-level DL2 predictions from the telescope-level predictions in
    an input file. For each configured reconstruction task (classification,
    energy, and geometry by default), the script combines the telescope tables
    with a ctapipe stereo combiner and writes the result back to the same file
    under ``/dl2/event/subarray/<task>/<prefix>``. The default prefix is
    ``CTLearn``.

    Set the input file with the ctapipe tool option:

    .. code-block:: console

       python scripts/append_subarray_table.py --AppendSubarrayTable.input_url=predictions.dl2.h5

    The script is also available for
    :download:`download <../../../scripts/append_subarray_table.py>`.

``overwrite_metadata.py``
    Migrate an HDF5 file's product metadata to the current CTAO data model.
    The script reads metadata through ctapipe's migration-aware reader and
    writes the migrated metadata back to the same file, removing legacy
    metadata attributes without intentionally changing metadata values.

    .. code-block:: console

       python scripts/overwrite_metadata.py --file_path predictions.dl2.h5

    The script is also available for
    :download:`download <../../../scripts/overwrite_metadata.py>`.

``overwrite_table.py``
    Replace one table in a ctapipe HDF5 file with the corresponding table from
    another file, leaving the rest of the destination file unchanged. Specify
    the destination with ``--to_be_overwritten``, the source with
    ``--overwrite_from``, and the HDF5 table path with ``--table_path``. The
    default table path is
    ``/dl2/event/telescope/geometry/CTLearn/tel_001``.

    The script is also available for
    :download:`download <../../../scripts/overwrite_table.py>`.
