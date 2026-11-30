%YAML 1.1
---
cwlVersion: v1.2
class: CommandLineTool
label: Process DL0 to DL1
doc: |
  Process a single input file with ctapipe-process, writing the DL1 images
  and parameters needed for CTLearn prediction.
baseCommand:
  - ctapipe-process
  - --DataWriter.write_dl2=False
  - --DataWriter.write_dl1_images=True
  - --DataWriter.write_dl1_parameters=True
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
