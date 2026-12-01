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

Process, train and predict
==========================

This workflow processes separate signal and background training input lists,
merges each class separately with ``ctapipe-merge``, trains classification,
energy and direction models, and processes each test
input to DL2 with those models. Mono uses camera direction; stereo uses sky
direction. Supply independent training and test datasets: the workflow does
not split data or detect overlapping events. Configure all training and
prediction steps consistently with the selected mode and dataset.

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

.. cwl_workflow_graph:: ../../../src/ctlearn/workflows/workflow_train_and_predict.cwl

.. cwl_workflow:: workflows/workflow_train_and_predict.cwl
   :package: ctlearn
