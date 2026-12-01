.. _workflows:

*************
CWL Workflows
*************

These higher-level CWL workflows combine CTLearn command-line tools into
processing pipelines.

For the individual CWL command-line tools and their input and output
interfaces, see :ref:`cwl-tools`.

DL0 to DL2
==========

This workflow processes one input file with ``ctapipe-process`` and passes
the resulting DL1 images to the CTLearn prediction tool. The processing and
prediction configurations must be compatible with the input data and trained
models. The corresponding ctapipe event-source plugin must be installed.

.. cwl_workflow_graph:: ../../../src/ctlearn/workflows/workflow_dl0_to_dl2.cwl

.. cwl_workflow:: workflows/workflow_dl0_to_dl2.cwl
   :package: ctlearn

To run the installed workflow from Python, materialize the entire workflows
directory so that its relative step references remain available:

.. code-block:: python

   import subprocess
   from importlib.resources import as_file, files

   workflows = files("ctlearn").joinpath("workflows")
   with as_file(workflows) as directory:
       subprocess.run(
           ["cwltool", str(directory / "workflow_dl0_to_dl2.cwl"), "job.yaml"],
           check=True,
       )

R1 waveforms
============

The DL0-to-DL2, process-and-train and process-train-and-predict workflows
below also support CTLearn's waveform reader. Set the ``waveforms`` input to
``true`` to write R1 waveforms in addition to the DL1 images during processing, and
select the reader in the training and prediction configurations, e.g.
``dl1dh_reader_type: DLWaveformReader``. Waveforms are only supported in mono
mode; the workflows fail before processing any data if ``waveforms`` is combined
with stereo mode. The processed and merged files keep the ``.dl1.h5`` suffix and
contain the R1 waveforms, the DL1 images and the DL1 parameters.

Process and train
=================

This workflow processes separate signal and background training input lists,
merges each class separately, and trains classification, energy and direction
models, without running prediction. Mono uses camera direction; stereo uses
sky direction. Configure all training steps consistently with the selected
mode and dataset.

By default, all processed files of each class are merged into one file. Set
``max_files_per_merge`` to a positive integer to limit the number of input
files per merged output. ``merge_strategy`` defaults to
``events-multiple-obs``; choose ``events-single-ob`` for consecutive chunks
of one observation block. Inputs within each batch must satisfy the selected
ctapipe merge strategy and have compatible subarray and data schemas. An
optional ``merge_config`` configures ctapipe-merge; preserve the DL1 images
and other information required for training. The merged files and their
provenance logs are available as workflow outputs.

The workflow uses CWL JavaScript expressions. With cwltool, Node.js must be
available on ``PATH`` (or cwltool must be able to run its Node.js container).
The input format also requires a suitable ctapipe event-source plugin.

.. cwl_workflow_graph:: ../../../src/ctlearn/workflows/workflow_dl0_to_models.cwl

.. cwl_workflow:: workflows/workflow_dl0_to_models.cwl
   :package: ctlearn

The per-dataset processing and merging is available as its own workflow, which
this workflow runs once for signal and once for background:

.. cwl_workflow_graph:: ../../../src/ctlearn/workflows/workflow_process_and_merge.cwl

.. cwl_workflow:: workflows/workflow_process_and_merge.cwl
   :package: ctlearn

Process, train and predict
==========================

This workflow runs the process-and-train workflow above, then processes each
separately supplied test input to DL2 with the trained models. Supply
independent training and test datasets: the workflow does not split data or
detect overlapping events. Configure all training and prediction steps
consistently with the selected mode and dataset. The training merge options
and outputs are those of the process-and-train workflow.

The same Node.js and event-source plugin requirements apply.
.. cwl_workflow_graph:: ../../../src/ctlearn/workflows/workflow_train_and_predict.cwl

.. cwl_workflow:: workflows/workflow_train_and_predict.cwl
   :package: ctlearn
