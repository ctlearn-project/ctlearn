%YAML 1.1
---
cwlVersion: v1.2
class: ExpressionTool
label: Batch training files for merging
requirements:
  InlineJavascriptRequirement: {}
inputs:
  input_files: File[]
  max_files_per_merge: int?
  prefix: string
outputs:
  batches:
    type:
      type: array
      items:
        type: array
        items: File
  output_names: string[]
  provenance_names: string[]
expression: |
  ${
    if (inputs.input_files.length === 0) {
      throw new Error("Training dataset must not be empty");
    }
    if (inputs.max_files_per_merge !== null && inputs.max_files_per_merge < 1) {
      throw new Error("max_files_per_merge must be at least 1");
    }
    var size = inputs.max_files_per_merge === null ? inputs.input_files.length : inputs.max_files_per_merge;
    var batches = [];
    var output_names = [];
    var provenance_names = [];
    for (var i = 0; i < inputs.input_files.length; i += size) {
      var index = batches.length;
      batches.push(inputs.input_files.slice(i, i + size));
      output_names.push(inputs.prefix + "-merged-" + index + ".dl1.h5");
      provenance_names.push(inputs.prefix + "-merge-" + index + ".provenance.log");
    }
    return {batches: batches, output_names: output_names, provenance_names: provenance_names};
  }
