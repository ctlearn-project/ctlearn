%YAML 1.1
---
cwlVersion: v1.2
class: ExpressionTool
label: Name dataset outputs
doc: Generate distinct output names for the input datasets.
requirements:
  InlineJavascriptRequirement: {}
inputs:
  input_files: File[]
  prefix:
    type: string
    default: test
outputs:
  dl1_names: string[]
  dl2_names: string[]
expression: |
  ${
    if (inputs.input_files.length === 0) {
      throw new Error("Input dataset must not be empty");
    }
    return {
      dl1_names: inputs.input_files.map(function(_, i) { return inputs.prefix + "-" + i + ".dl1.h5"; }),
      dl2_names: inputs.input_files.map(function(_, i) { return inputs.prefix + "-" + i + ".dl2.h5"; })
    };
  }
