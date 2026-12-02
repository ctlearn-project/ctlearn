%YAML 1.1
---
cwlVersion: v1.2
class: CommandLineTool
label: Merge DL1 event files
doc: Merge compatible ctapipe event files for CTLearn training.
baseCommand: [ctapipe-merge, --log-level=INFO]
inputs:
  input_files:
    type: File[]
    doc: Non-empty list of compatible ctapipe event files.
    inputBinding:
      position: 2
  output_filename:
    type: string
    doc: Output filename relative to the CWL working directory.
    inputBinding:
      position: 1
      prefix: --output
  config:
    type: File?
    doc: Optional ctapipe-merge configuration.
    inputBinding:
      prefix: --config
  strategy:
    type:
      type: enum
      symbols: [events-multiple-obs, events-single-ob]
    default: events-multiple-obs
    doc: Merge events from different observation blocks or chunks of one block.
    inputBinding:
      prefix: --merge-strategy
  provenance_log_filename:
    type: string
    default: ctapipe-merge.provenance.log
    doc: Provenance filename relative to the CWL working directory.
    inputBinding:
      prefix: --provenance-log
outputs:
  merged_output:
    type: File
    doc: Merged ctapipe event file.
    outputBinding:
      glob: $(inputs.output_filename)
  provenance_log:
    type: File
    doc: ctapipe-merge provenance log.
    outputBinding:
      glob: $(inputs.provenance_log_filename)
