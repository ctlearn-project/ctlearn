%YAML 1.1
---
cwlVersion: v1.2
class: Workflow
label: Process, merge and train with CTLearn
doc: |
  Process signal and background training data from DL0 to DL1, merge each class
  separately, and train classification, energy and direction models. Mono uses
  camera direction; stereo uses sky direction. Signal is used for all three
  models; background is used for classification only. Set ``waveform_flag`` to
  also process R1 waveforms (the DL1 images are always written); this requires
  mono mode and the waveform reader in the training configurations.
requirements:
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
  processing_config:
    type: File?
    doc: ctapipe-process configuration.
  waveform_flag:
    type: boolean
    default: false
    doc: Also store R1 waveforms and train on them; DL1 images are always written. Mono mode only.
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
    doc: Reconstruction mode, mono or stereo; the configurations must match.
  type_training_config:
    type: File[]
    doc: Classification training configuration files.
  energy_training_config:
    type: File[]
    doc: Energy training configuration files.
  direction_training_config:
    type: File[]
    doc: Direction training configuration files.
outputs:
  signal_dl1:
    type: File[]
    outputSource: signal/dl1
    doc: Processed signal training files.
  background_dl1:
    type: File[]
    outputSource: background/dl1
    doc: Processed background training files.
  merged_signal_dl1:
    type: File[]
    outputSource: signal/merged_dl1
    doc: Merged signal files used for training.
  merged_background_dl1:
    type: File[]
    outputSource: background/merged_dl1
    doc: Merged background files used for training.
  signal_processing_provenance:
    type: File[]
    outputSource: signal/processing_provenance
    doc: ctapipe-process provenance logs for signal training files.
  background_processing_provenance:
    type: File[]
    outputSource: background/processing_provenance
    doc: ctapipe-process provenance logs for background training files.
  signal_merge_provenance:
    type: File[]
    outputSource: signal/merge_provenance
    doc: ctapipe-merge provenance logs for merged signal files.
  background_merge_provenance:
    type: File[]
    outputSource: background/merge_provenance
    doc: ctapipe-merge provenance logs for merged background files.
  type_model:
    type: File?
    outputSource: train_type/trained_model
    doc: Trained particle classification model file, if produced.
  energy_model:
    type: File?
    outputSource: train_energy/trained_model
    doc: Trained energy regression model file, if produced.
  direction_model:
    type: File?
    outputSource: train_direction/trained_model
    doc: Trained camera- or sky-direction regression model file, if produced.
  type_training:
    type: Directory
    outputSource: train_type/model_directory
    doc: Classification training output directory, including model and logs.
  energy_training:
    type: Directory
    outputSource: train_energy/model_directory
    doc: Energy training output directory, including model and logs.
  direction_training:
    type: Directory
    outputSource: train_direction/model_directory
    doc: Direction training output directory, including model and logs.
  type_training_provenance:
    type: File?
    outputSource: train_type/provenance_log
    doc: Classification training provenance log, if produced.
  energy_training_provenance:
    type: File?
    outputSource: train_energy/provenance_log
    doc: Energy training provenance log, if produced.
  direction_training_provenance:
    type: File?
    outputSource: train_direction/provenance_log
    doc: Direction training provenance log, if produced.
steps:
  check:
    run: validate_data_mode.cwl
    in:
      mode: mode
      waveform_flag: waveform_flag
    out: [validated_mode, validated_waveform_flag]
  signal:
    run: workflow_process_and_merge.cwl
    in:
      dl0_files: signal_training_dl0
      prefix:
        default: signal
      processing_config: processing_config
      waveform_flag: check/validated_waveform_flag
      merge_config: merge_config
      merge_strategy: merge_strategy
      max_files_per_merge: max_files_per_merge
    out: [dl1, processing_provenance, merged_dl1, merge_provenance]
  background:
    run: workflow_process_and_merge.cwl
    in:
      dl0_files: background_training_dl0
      prefix:
        default: background
      processing_config: processing_config
      waveform_flag: check/validated_waveform_flag
      merge_config: merge_config
      merge_strategy: merge_strategy
      max_files_per_merge: max_files_per_merge
    out: [dl1, processing_provenance, merged_dl1, merge_provenance]
  training_data:
    run: prepare_training_data.cwl
    in:
      signal: signal/merged_dl1
      background: background/merged_dl1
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
        source: check/validated_mode
        valueFrom: '$(self === "mono" ? "cameradirection" : "skydirection")'
      output_directory:
        default: direction_training
      model_path:
        source: framework
        valueFrom: '$("direction_model." + (self === "keras" ? "keras" : "pth"))'
      provenance_log_filename:
        default: direction_training.provenance.log
    out: [trained_model, model_directory, provenance_log]
