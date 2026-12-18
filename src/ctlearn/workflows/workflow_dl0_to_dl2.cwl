%YAML 1.1
---
cwlVersion: v1.2
class: Workflow
label: Process DL0 to DL2 with CTLearn
doc: |
  Process a single input file to DL1 using ctapipe-process, then predict DL2
  using trained CTLearn models. The DL1 and DL2 files and both provenance
  logs are returned. The prediction configuration must match the models and
  the data produced by the processing configuration. Set ``waveform_flag`` to
  also process R1 waveforms (the DL1 images are always written); this requires
  mono mode and a waveform reader in the prediction configuration.
requirements:
  StepInputExpressionRequirement: {}
  InlineJavascriptRequirement: {}
inputs:
  dl0:
    type: File
    doc: Input data file supported by an installed ctapipe event source.
  processing_config:
    type: File?
    doc: Configuration for ctapipe-process.
  waveform_flag:
    type: boolean
    default: false
    doc: Also store and use R1 waveforms; DL1 images are always written. Mono mode only.
  mode:
    type:
      type: enum
      symbols: [mono, stereo]
    doc: Select monoscopic or stereoscopic prediction.
  prediction_config_files:
    type: File[]
    default: []
    doc: CTLearn prediction and data reader configuration files.
  type_model:
    type: File?
    doc: Trained particle classification model.
  energy_model:
    type: File?
    doc: Trained energy regression model.
  cameradirection_model:
    type: File?
    doc: Trained camera-coordinate direction model.
  skydirection_model:
    type: File?
    doc: Trained sky-coordinate direction model.
  dl1_filename:
    type: string
    default: intermediate.dl1.h5
    doc: Filename for the generated DL1 file.
  dl2_filename:
    type: string
    default: output.dl2.h5
    doc: Filename for the generated DL2 file.
outputs:
  dl1:
    type: File
    doc: Generated DL1 HDF5 data.
    outputSource: dl0_to_dl1/dl1
  dl2:
    type: File
    doc: Generated DL2 HDF5 predictions.
    outputSource: dl1_to_dl2/dl2_file
  processing_provenance_log:
    type: File
    doc: ctapipe-process provenance log.
    outputSource: dl0_to_dl1/provenance_log
  prediction_provenance_log:
    type: File?
    doc: CTLearn prediction provenance log.
    outputSource: dl1_to_dl2/provenance_log
steps:
  check:
    run: validate_data_mode.cwl
    in:
      mode: mode
      waveform_flag: waveform_flag
    out: [validated_mode, validated_waveform_flag]
  dl0_to_dl1:
    run: process_dl0_dl1.cwl
    in:
      dl0: dl0
      processing_config: processing_config
      write_r1_waveforms: check/validated_waveform_flag
      dl1_filename: dl1_filename
    out: [dl1, provenance_log]
  dl1_to_dl2:
    run: predict_ctlearn_models.cwl
    in:
      input_file: dl0_to_dl1/dl1
      mode: check/validated_mode
      config_files: prediction_config_files
      type_model: type_model
      energy_model: energy_model
      cameradirection_model: cameradirection_model
      skydirection_model: skydirection_model
      output_filename: dl2_filename
    out: [dl2_file, provenance_log]
