%YAML 1.1
---
cwlVersion: v1.2
class: Workflow
label: Process and merge a dataset
doc: |
  Process a non-empty list of input files from DL0 to DL1 with
  ``ctapipe-process`` and merge the results with ``ctapipe-merge``. By default
  all processed files are merged into one file; set ``max_files_per_merge`` to
  create several merged files. Use this workflow once per dataset (for example
  signal and background) so that classes stay separate. Set ``waveform_flag`` to
  also store R1 waveforms; the DL1 images are always written.
requirements:
  ScatterFeatureRequirement: {}
  StepInputExpressionRequirement: {}
  InlineJavascriptRequirement: {}
inputs:
  dl0_files:
    type: File[]
    doc: Non-empty list of input files supported by an installed ctapipe event source.
  prefix:
    type: string
    doc: Prefix of the processed and merged output filenames.
  processing_config:
    type: File?
    doc: ctapipe-process configuration.
  waveform_flag:
    type: boolean
    default: false
    doc: Also store R1 waveforms; DL1 images are always written.
  merge_config:
    type: File?
    doc: Optional ctapipe-merge configuration.
  merge_strategy:
    type:
      type: enum
      symbols: [events-multiple-obs, events-single-ob]
    default: events-multiple-obs
    doc: Merge strategy for compatible event files.
  max_files_per_merge:
    type: int?
    doc: Maximum inputs per merged file; omit to merge all files.
outputs:
  dl1:
    type: File[]
    outputSource: process/dl1
    doc: Processed files before merging.
  processing_provenance:
    type: File[]
    outputSource: process/provenance_log
    doc: ctapipe-process provenance logs, one per input file.
  merged_dl1:
    type: File[]
    outputSource: merge/merged_output
    doc: Merged files.
  merge_provenance:
    type: File[]
    outputSource: merge/provenance_log
    doc: ctapipe-merge provenance logs, one per merged file.
steps:
  names:
    run: dataset_output_names.cwl
    in:
      input_files: dl0_files
      prefix: prefix
    out: [dl1_names]
  process:
    run: process_dl0_dl1.cwl
    scatter: [dl0, dl1_filename]
    scatterMethod: dotproduct
    in:
      dl0: dl0_files
      dl1_filename: names/dl1_names
      processing_config: processing_config
      write_r1_waveforms: waveform_flag
    out: [dl1, provenance_log]
  batches:
    run: batch_training_data.cwl
    in:
      input_files: process/dl1
      max_files_per_merge: max_files_per_merge
      prefix: prefix
    out: [batches, output_names, provenance_names]
  merge:
    run: merge_dl1.cwl
    scatter: [input_files, output_filename, provenance_log_filename]
    scatterMethod: dotproduct
    in:
      input_files: batches/batches
      output_filename: batches/output_names
      provenance_log_filename: batches/provenance_names
      config: merge_config
      strategy: merge_strategy
    out: [merged_output, provenance_log]
