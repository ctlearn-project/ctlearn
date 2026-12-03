%YAML 1.1
---
cwlVersion: v1.2
class: CommandLineTool
baseCommand: []
label: Predict with CTLearn Deep Learning Models
doc: |
  Predict DL2 data from R1 waveforms or DL1 images using trained CTLearn
  models. Select the mono or stereo prediction tool and configure the reader
  and prediction settings with CTLearn configuration files. All supplied models
  must use the same framework.

inputs:
  mode:
    type:
      type: enum
      symbols: [mono, stereo]
    doc: Select monoscopic or stereoscopic prediction.
    inputBinding:
      position: -1
      valueFrom: ctlearn-predict-$(self)-model

  input_file:
    type: File
    doc: Input ctapipe HDF5 file containing R1 waveforms or DL1 images.
    inputBinding:
      prefix: --input_url

  type_model:
    type: File?
    doc: Trained Keras or PyTorch particle classification model.
    inputBinding:
      prefix: --type_model

  energy_model:
    type: File?
    doc: Trained Keras or PyTorch energy regression model.
    inputBinding:
      prefix: --energy_model

  cameradirection_model:
    type: File?
    doc: Trained Keras or PyTorch camera-coordinate direction model.
    inputBinding:
      prefix: --cameradirection_model

  skydirection_model:
    type: File?
    doc: Trained Keras or PyTorch sky-coordinate direction model.
    inputBinding:
      prefix: --skydirection_model

  config_files:
    type: File[]
    default: []
    doc: CTLearn configuration files for prediction and data reading.
    inputBinding:
      prefix: --config

  output_filename:
    type: string
    default: output.dl2.h5
    doc: Output DL2 filename relative to the CWL working directory.
    inputBinding:
      prefix: --output

  overwrite:
    type: boolean
    default: false
    doc: Overwrite the output DL2 file if it already exists.
    inputBinding:
      prefix: --overwrite

  provenance_log_filename:
    type: string?
    default: ctlearn-predict-model.provenance.log
    doc: Provenance log filename relative to the CWL working directory.
    inputBinding:
      prefix: --provenance-log

outputs:
  dl2_file:
    type: File
    doc: DL2 HDF5 file containing the prediction results.
    outputBinding:
      glob: $(inputs.output_filename)

  provenance_log:
    type: File?
    doc: ctapipe-format provenance log for this step.
    outputBinding:
      glob: $(inputs.provenance_log_filename)
