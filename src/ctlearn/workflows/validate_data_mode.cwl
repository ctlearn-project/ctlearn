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
    doc: Reconstruction mode to validate.
  waveform_flag:
    type: boolean
    default: false
    doc: Whether to use R1 waveforms.
outputs:
  validated_mode:
    type:
      type: enum
      symbols: [mono, stereo]
    doc: Validated reconstruction mode.
  validated_waveform_flag:
    type: boolean
    doc: Validated waveform selection.
expression: |
  ${
    if (inputs.waveform_flag && inputs.mode !== "mono") {
      throw new Error("R1 waveforms are only supported in mono mode");
    }
    return {
      validated_mode: inputs.mode,
      validated_waveform_flag: inputs.waveform_flag
    };
  }
