:html_theme.sidebar_secondary.remove: true

.. _workflows:

*************
CWL Workflows
*************

These higher-level CWL workflows combine CTLearn command-line tools into
processing pipelines.

For the individual CWL command-line tools and their input and output
interfaces, see :ref:`cwl-tools`.

The workflows build on each other. Select a tab to see the workflows:
low-level processing, training, predicting, or the complete workflow
that processes and trains on the training data and then processes
and predicts the test data.

The examples below require CTLearn (see :ref:`user-guide` for installation instructions). Download the
:download:`CWL workflows, example jobs and configurations <ctlearn-cwl-workflow-examples.zip>`,
then extract the ZIP and download the test data:

.. code-block:: shell

   $ unzip ctlearn-cwl-workflow-examples.zip -d ctlearn-cwl-workflow-examples
   $ cd ctlearn-cwl-workflow-examples
   $ mkdir -p test-data
   $ DATA_URL=https://minio-cta.zeuthen.desy.de/dpps-testdata-public/data/ctapipe-test-data/v1.1.0
   $ curl -fL "$DATA_URL/gamma_test_large.simtel.gz" -o test-data/signal-train.simtel.gz
   $ curl -fL "$DATA_URL/proton_20deg_0deg_run4___cta-prod5-paranal_desert-2147m-Paranal-dark-100evts.simtel.zst" -o test-data/background-train.simtel.zst
   $ cp test-data/signal-train.simtel.gz test-data/testing.simtel.gz

The jobs and configurations are based on the CI tests, not the dynamically
generated test jobs themselves. They are small mono-mode examples using the
same simulated data files as CI and one training epoch, not production
configurations. File paths in the jobs are relative to the job file; keep the
``test-data`` and ``settings`` directories alongside them. Adapt the
processing, telescope and reader settings when using other data or models.

The prediction example also needs trained models. To produce the expected
PyTorch model files, run the training job first:

.. code-block:: shell

   $ cwltool --outdir models workflows/workflow_dl0_to_models.cwl train.yaml

Alternatively, edit the model paths in ``predict.yaml`` to point to compatible
models. The complete workflow trains its own models.

.. warning::

   ``testing.simtel.gz`` is a copy of ``signal-train.simtel.gz``: despite the
   different filenames, it contains the same events. This reuse tests workflow
   wiring, as in CI, but does not provide an independent performance evaluation.
   For a meaningful evaluation, replace the test input in ``predict.yaml`` or
   ``train-and-predict.yaml`` with an independent dataset.

Run the Python and shell examples below from the extracted
``ctlearn-cwl-workflow-examples`` directory. Keep the included ``workflows``
directory intact so relative step references remain available.

For integration into higher-level packages such as DPPS or Datapipe, the
Python examples also show how to locate the workflows in the installed
``ctlearn`` package. They use the downloaded job files here; a pipeline can
provide its own compatible job file instead. Keep the ``as_file`` context
open while the workflow runs so its relative step references remain available.

.. tab-set::

   .. tab-item:: Low-level processing

      This workflow processes one dataset (a list of input files) with
      ``ctapipe-process`` and merges the processed DL1 files. It is the building
      block that the training workflows run once for signal and once for
      background.

      .. cwl_workflow_graph:: ../../../src/ctlearn/workflows/workflow_process_and_merge.cwl

      .. cwl_workflow:: workflows/workflow_process_and_merge.cwl
         :package: ctlearn

      Run the downloaded workflow from the shell:

      .. code-block:: shell

         $ cwltool workflows/workflow_process_and_merge.cwl process-and-merge.yaml

      Or run the downloaded workflow from Python:

      .. code-block:: python

         import subprocess

         subprocess.run(
             ["cwltool", "workflows/workflow_process_and_merge.cwl",
              "process-and-merge.yaml"],
             check=True,
         )

      Or locate the installed workflow from Python:

      .. code-block:: python

         import subprocess
         from importlib.resources import as_file, files

         workflows = files("ctlearn").joinpath("workflows")
         with as_file(workflows) as directory:
             subprocess.run(
                 ["cwltool", str(directory / "workflow_process_and_merge.cwl"),
                  "process-and-merge.yaml"],
                 check=True,
             )

      .. note::

         Set ``waveform_flag`` to ``true`` to write R1 waveforms alongside the DL1
         images. CTLearn's waveform reader supports only mono mode. The
         processed and merged files retain the ``.dl1.h5`` suffix and contain
         the waveforms, DL1 images and DL1 parameters.

   .. tab-item:: Training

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

      Run the downloaded workflow from the shell:

      .. code-block:: shell

         $ cwltool workflows/workflow_dl0_to_models.cwl train.yaml

      Or run the downloaded workflow from Python:

      .. code-block:: python

         import subprocess

         subprocess.run(
             ["cwltool", "workflows/workflow_dl0_to_models.cwl", "train.yaml"],
             check=True,
         )

      Or locate the installed workflow from Python:

      .. code-block:: python

         import subprocess
         from importlib.resources import as_file, files

         workflows = files("ctlearn").joinpath("workflows")
         with as_file(workflows) as directory:
             subprocess.run(
                 ["cwltool", str(directory / "workflow_dl0_to_models.cwl"),
                  "train.yaml"],
                 check=True,
             )

      .. note::

         Set ``waveform_flag`` to ``true`` to write R1 waveforms alongside the DL1
         images, and select ``dl1dh_reader_type: DLWaveformReader`` in the
         training configuration. Waveforms are supported only in mono mode;
         combining ``waveform_flag`` with stereo mode fails before processing.
         Processed and merged files retain the ``.dl1.h5`` suffix and contain
         the waveforms, DL1 images and DL1 parameters.

   .. tab-item:: Prediction

      This workflow processes one input file with ``ctapipe-process`` and passes
      the resulting DL1 images to the CTLearn prediction tool. The processing and
      prediction configurations must be compatible with the input data and trained
      models. The corresponding ctapipe event-source plugin must be installed.

      .. cwl_workflow_graph:: ../../../src/ctlearn/workflows/workflow_dl0_to_dl2.cwl

      .. cwl_workflow:: workflows/workflow_dl0_to_dl2.cwl
         :package: ctlearn

      Run the downloaded workflow from the shell:

      .. code-block:: shell

         $ cwltool workflows/workflow_dl0_to_dl2.cwl predict.yaml

      Or run the downloaded workflow from Python:

      .. code-block:: python

         import subprocess

         subprocess.run(
             ["cwltool", "workflows/workflow_dl0_to_dl2.cwl", "predict.yaml"],
             check=True,
         )

      Or locate the installed workflow from Python:

      .. code-block:: python

         import subprocess
         from importlib.resources import as_file, files

         workflows = files("ctlearn").joinpath("workflows")
         with as_file(workflows) as directory:
             subprocess.run(
                 ["cwltool", str(directory / "workflow_dl0_to_dl2.cwl"),
                  "predict.yaml"],
                 check=True,
             )

      .. note::

         Set ``waveform_flag`` to ``true`` to write R1 waveforms alongside the DL1
         images, and select ``dl1dh_reader_type: DLWaveformReader`` in the
         prediction configuration. Waveforms are supported only in mono mode;
         combining ``waveform_flag`` with stereo mode fails before processing.

   .. tab-item:: Complete workflow

      This workflow runs the process, merge and train workflow, then processes each
      separately supplied test input to DL2 with the trained models. Supply
      independent training and test datasets: the workflow does not split data or
      detect overlapping events. Configure all training and prediction steps
      consistently with the selected mode and dataset. The training merge options
      and outputs are those of the process, merge and train workflow.

      The same Node.js and event-source plugin requirements apply.

      .. cwl_workflow_graph:: ../../../src/ctlearn/workflows/workflow_train_and_predict.cwl

      .. cwl_workflow:: workflows/workflow_train_and_predict.cwl
         :package: ctlearn

      Run the downloaded workflow from the shell:

      .. code-block:: shell

         $ cwltool workflows/workflow_train_and_predict.cwl train-and-predict.yaml

      Or run the downloaded workflow from Python:

      .. code-block:: python

         import subprocess

         subprocess.run(
             ["cwltool", "workflows/workflow_train_and_predict.cwl",
              "train-and-predict.yaml"],
             check=True,
         )

      Or locate the installed workflow from Python:

      .. code-block:: python

         import subprocess
         from importlib.resources import as_file, files

         workflows = files("ctlearn").joinpath("workflows")
         with as_file(workflows) as directory:
             subprocess.run(
                 ["cwltool", str(directory / "workflow_train_and_predict.cwl"),
                  "train-and-predict.yaml"],
                 check=True,
             )

      .. note::

         Set ``waveform_flag`` to ``true`` to write R1 waveforms alongside the DL1
         images, and select ``dl1dh_reader_type: DLWaveformReader`` in both the
         training and prediction configurations. Waveforms are supported only
         in mono mode; combining ``waveform_flag`` with stereo mode fails before
         processing. Processed and merged files retain the ``.dl1.h5`` suffix
         and contain the waveforms, DL1 images and DL1 parameters.
