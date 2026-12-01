%YAML 1.1
---
cwlVersion: v1.2
class: Workflow
label: Process, train and predict with CTLearn
doc: |
  Process and merge signal and background training data from DL0 to DL1, train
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
  waveforms:
    type: boolean
    default: false
    doc: Also use R1 waveforms; DL1 images are always written. Mono mode only.
  merge_config:
    type: File?
    doc: Optional ctapipe-merge configuration for training inputs.
  merge_strategy:
    type:
      type: enum
      symbols: [events-multiple-obs, events-single-ob]
    default: events-multiple-obs
    doc: Merge strategy for compatible training event files.
  max_files_per_merge:
    type: int?
    doc: Maximum inputs per merged file; omit to merge all files of each class.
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
    outputSource: training/signal_dl1
    doc: Processed signal training files.
  background_dl1:
    type: File[]
    outputSource: training/background_dl1
    doc: Processed background training files.
  merged_signal_dl1:
    type: File[]
    outputSource: training/merged_signal_dl1
    doc: Merged signal files used for training.
  merged_background_dl1:
    type: File[]
    outputSource: training/merged_background_dl1
    doc: Merged background files used for training.
  signal_merge_provenance:
    type: File[]
    outputSource: training/signal_merge_provenance
  background_merge_provenance:
    type: File[]
    outputSource: training/background_merge_provenance
  signal_processing_provenance:
    type: File[]
    outputSource: training/signal_processing_provenance
  background_processing_provenance:
    type: File[]
    outputSource: training/background_processing_provenance
  type_model:
    type: File?
    outputSource: training/type_model
  energy_model:
    type: File?
    outputSource: training/energy_model
  direction_model:
    type: File?
    outputSource: training/direction_model
  type_training:
    type: Directory
    outputSource: training/type_training
  energy_training:
    type: Directory
    outputSource: training/energy_training
  direction_training:
    type: Directory
    outputSource: training/direction_training
  type_training_provenance:
    type: File?
    outputSource: training/type_training_provenance
  energy_training_provenance:
    type: File?
    outputSource: training/energy_training_provenance
  direction_training_provenance:
    type: File?
    outputSource: training/direction_training_provenance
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
  training:
    run: workflow_dl0_to_models.cwl
    in:
      signal_training_dl0: signal_training_dl0
      background_training_dl0: background_training_dl0
      processing_config: processing_config
      waveforms: waveforms
      merge_config: merge_config
      merge_strategy: merge_strategy
      max_files_per_merge: max_files_per_merge
      framework: framework
      mode: mode
      type_training_config: type_training_config
      energy_training_config: energy_training_config
      direction_training_config: direction_training_config
    out:
      - signal_dl1
      - background_dl1
      - merged_signal_dl1
      - merged_background_dl1
      - signal_processing_provenance
      - background_processing_provenance
      - signal_merge_provenance
      - background_merge_provenance
      - type_model
      - energy_model
      - direction_model
      - type_training
      - energy_training
      - direction_training
      - type_training_provenance
      - energy_training_provenance
      - direction_training_provenance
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
      waveforms: waveforms
      mode: mode
      prediction_config_files: prediction_config_files
      type_model: training/type_model
      energy_model: training/energy_model
      cameradirection_model:
        source: training/direction_model
        valueFrom: '$(inputs.mode === "mono" ? self : null)'
      skydirection_model:
        source: training/direction_model
        valueFrom: '$(inputs.mode === "stereo" ? self : null)'
    out: [dl1, dl2, processing_provenance_log, prediction_provenance_log]
