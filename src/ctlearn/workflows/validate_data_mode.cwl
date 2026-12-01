%YAML 1.1
---
cwlVersion: v1.2
class: ExpressionTool
label: Validate data type and mode
doc: |
  Check that the selected reconstruction mode supports the input data type.
  R1 waveforms are only supported in mono mode. The validated values are
  returned so that downstream steps run only after the check has passed.
requirements:
  InlineJavascriptRequirement: {}
inputs:
  mode:
    type:
      type: enum
      symbols: [mono, stereo]
  waveforms:
    type: boolean
    default: false
outputs:
  mode:
    type:
      type: enum
      symbols: [mono, stereo]
  waveforms: boolean
  write_dl1_images: boolean
expression: |
  ${
    if (inputs.waveforms && inputs.mode !== "mono") {
      throw new Error("R1 waveforms are only supported in mono mode");
    }
    return {
      mode: inputs.mode,
      waveforms: inputs.waveforms,
      write_dl1_images: !inputs.waveforms
    };
  }
