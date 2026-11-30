%YAML 1.1
---
cwlVersion: v1.2
class: Workflow
label: Process, train and predict with CTLearn
doc: |
  Process signal and background training data from DL0 to DL1, train
  classification, energy and direction models, and apply them to separately
  supplied test data processed from DL0 to DL2. Mono uses camera direction;
  stereo uses sky direction. Supply independent training and test data and
  compatible processing, training and prediction configurations.
requirements:
  ScatterFeatureRequirement: {}
  SubworkflowFeatureRequirement: {}
  StepInputExpressionRequirement: {}
  InlineJavascriptRequirement: {}
inputs:
  signal_training_dl0:
    type: File[]
    doc: Non-empty list of signal training input files.
  background_training_dl0:
    type: File[]
    doc: Non-empty list of background training input files.
  test_dl0:
    type: File[]
    doc: Non-empty list of independent test input files.
  processing_config:
    type: File?
    doc: ctapipe-process configuration used for training and test inputs.
  framework:
    type:
      type: enum
      symbols: [keras, pytorch]
    doc: Training framework, keras or pytorch.
  mode:
    type:
      type: enum
      symbols: [mono, stereo]
    doc: Prediction mode, mono or stereo; the configurations must match.
  type_training_config:
    type: File[]
    doc: Classification training configuration files.
  energy_training_config:
    type: File[]
    doc: Energy training configuration files.
  direction_training_config:
    type: File[]
    doc: Direction training configuration files.
  prediction_config_files:
    type: File[]
    default: []
    doc: CTLearn prediction configuration files.
outputs:
  signal_dl1:
    type: File[]
    outputSource: process_signal/dl1
    doc: Processed signal training files.
  background_dl1:
    type: File[]
    outputSource: process_background/dl1
    doc: Processed background training files.
  signal_processing_provenance:
    type: File[]
    outputSource: process_signal/provenance_log
  background_processing_provenance:
    type: File[]
    outputSource: process_background/provenance_log
  type_model:
    type: File?
    outputSource: train_type/trained_model
  energy_model:
    type: File?
    outputSource: train_energy/trained_model
  direction_model:
    type: File?
    outputSource: train_direction/trained_model
  type_training:
    type: Directory
    outputSource: train_type/model_directory
  energy_training:
    type: Directory
    outputSource: train_energy/model_directory
  direction_training:
    type: Directory
    outputSource: train_direction/model_directory
  type_training_provenance:
    type: File?
    outputSource: train_type/provenance_log
  energy_training_provenance:
    type: File?
    outputSource: train_energy/provenance_log
  direction_training_provenance:
    type: File?
    outputSource: train_direction/provenance_log
  test_dl1:
    type: File[]
    outputSource: predict/dl1
  test_dl2:
    type: File[]
    outputSource: predict/dl2
  test_processing_provenance:
    type: File[]
    outputSource: predict/processing_provenance_log
  test_prediction_provenance:
    type:
      type: array
      items: ["null", File]
    outputSource: predict/prediction_provenance_log
steps:
  signal_names:
    run: dataset_output_names.cwl
    in:
      input_files: signal_training_dl0
      prefix:
        default: signal
    out: [dl1_names]
  background_names:
    run: dataset_output_names.cwl
    in:
      input_files: background_training_dl0
      prefix:
        default: background
    out: [dl1_names]
  process_signal:
    run: process_dl0_dl1.cwl
    scatter: [dl0, dl1_filename]
    scatterMethod: dotproduct
    in:
      dl0: signal_training_dl0
      dl1_filename: signal_names/dl1_names
      processing_config: processing_config
    out: [dl1, provenance_log]
  process_background:
    run: process_dl0_dl1.cwl
    scatter: [dl0, dl1_filename]
    scatterMethod: dotproduct
    in:
      dl0: background_training_dl0
      dl1_filename: background_names/dl1_names
      processing_config: processing_config
    out: [dl1, provenance_log]
  training_data:
    run: prepare_training_data.cwl
    in:
      signal: process_signal/dl1
      background: process_background/dl1
    out: [signal_directory, background_directory]
  train_type:
    run: train_ctlearn_models.cwl
    in:
      framework: framework
      signal_input: training_data/signal_directory
      background_input: training_data/background_directory
      pattern_signal:
        default: ["*.dl1.h5"]
      pattern_background:
        default: ["*.dl1.h5"]
      config_files: type_training_config
      reconstruction_task:
        default: type
      output_directory:
        default: type_training
      model_path:
        source: framework
        valueFrom: '$("type_model." + (self === "keras" ? "keras" : "pth"))'
      provenance_log_filename:
        default: type_training.provenance.log
    out: [trained_model, model_directory, provenance_log]
  train_energy:
    run: train_ctlearn_models.cwl
    in:
      framework: framework
      signal_input: training_data/signal_directory
      pattern_signal:
        default: ["*.dl1.h5"]
      config_files: energy_training_config
      reconstruction_task:
        default: energy
      output_directory:
        default: energy_training
      model_path:
        source: framework
        valueFrom: '$("energy_model." + (self === "keras" ? "keras" : "pth"))'
      provenance_log_filename:
        default: energy_training.provenance.log
    out: [trained_model, model_directory, provenance_log]
  train_direction:
    run: train_ctlearn_models.cwl
    in:
      framework: framework
      signal_input: training_data/signal_directory
      pattern_signal:
        default: ["*.dl1.h5"]
      config_files: direction_training_config
      reconstruction_task:
        source: mode
        valueFrom: '$(self === "mono" ? "cameradirection" : "skydirection")'
      output_directory:
        default: direction_training
      model_path:
        source: framework
        valueFrom: '$("direction_model." + (self === "keras" ? "keras" : "pth"))'
      provenance_log_filename:
        default: direction_training.provenance.log
    out: [trained_model, model_directory, provenance_log]
  test_names:
    run: dataset_output_names.cwl
    in:
      input_files: test_dl0
    out: [dl1_names, dl2_names]
  predict:
    run: workflow_dl0_to_dl2.cwl
    scatter: [dl0, dl1_filename, dl2_filename]
    scatterMethod: dotproduct
    in:
      dl0: test_dl0
      dl1_filename: test_names/dl1_names
      dl2_filename: test_names/dl2_names
      processing_config: processing_config
      mode: mode
      prediction_config_files: prediction_config_files
      type_model: train_type/trained_model
      energy_model: train_energy/trained_model
      cameradirection_model:
        source: train_direction/trained_model
        valueFrom: '$(inputs.mode === "mono" ? self : null)'
      skydirection_model:
        source: train_direction/trained_model
        valueFrom: '$(inputs.mode === "stereo" ? self : null)'
    out: [dl1, dl2, processing_provenance_log, prediction_provenance_log]
