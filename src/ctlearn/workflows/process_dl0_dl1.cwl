%YAML 1.1
---
cwlVersion: v1.2
class: CommandLineTool
label: Process DL0 to DL1
doc: |
  Process a single input file with ctapipe-process, writing the DL1 parameters
  and, by default, the DL1 images needed for CTLearn image-based prediction.
  Set ``write_r1_waveforms`` to additionally store R1 waveforms for CTLearn's
  waveform reader; the image output stays enabled unless it is disabled
  explicitly.
baseCommand:
  - ctapipe-process
  - --DataWriter.write_dl2=False
  - --DataWriter.write_dl1_parameters=True
requirements:
  InlineJavascriptRequirement: {}
inputs:
  dl0:
    type: File
    doc: Input data file supported by an installed ctapipe event source.
    inputBinding:
      prefix: --input
  processing_config:
    type: File?
    doc: Configuration for ctapipe-process and its event source.
    inputBinding:
      prefix: --config
  write_dl1_images:
    type: boolean
    default: true
    doc: Store DL1 images, as required by CTLearn's image-based readers.
    inputBinding:
      prefix: --DataWriter.write_dl1_images=
      separate: false
      valueFrom: '$(self ? "True" : "False")'
  write_r1_waveforms:
    type: boolean
    default: false
    doc: Store R1 waveforms, as required by CTLearn's waveform reader.
    inputBinding:
      prefix: --DataWriter.write_r1_waveforms=
      separate: false
      valueFrom: '$(self ? "True" : "False")'
  dl1_filename:
    type: string
    default: intermediate.dl1.h5
    doc: DL1 output filename relative to the CWL working directory.
    inputBinding:
      prefix: --output
  provenance_log_filename:
    type: string
    default: ctapipe-process.provenance.log
    doc: ctapipe-process provenance filename relative to the CWL working directory.
    inputBinding:
      prefix: --provenance-log
outputs:
  dl1:
    type: File
    doc: DL1 HDF5 output containing images and parameters.
    outputBinding:
      glob: $(inputs.dl1_filename)
  provenance_log:
    type: File
    doc: ctapipe-process provenance log.
    outputBinding:
      glob: $(inputs.provenance_log_filename)
