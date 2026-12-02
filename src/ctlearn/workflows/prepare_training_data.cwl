%YAML 1.1
---
cwlVersion: v1.2
class: ExpressionTool
label: Prepare training data
doc: |
  Collect processed signal and background files in separate directories for
  the CTLearn training tool. Each file receives a unique name.
requirements:
  InlineJavascriptRequirement: {}
inputs:
  signal:
    type: File[]
    doc: Non-empty list of merged signal files.
  background:
    type: File[]
    doc: Non-empty list of merged background files.
outputs:
  signal_directory:
    type: Directory
    doc: Directory containing the uniquely named signal files.
  background_directory:
    type: Directory
    doc: Directory containing the uniquely named background files.
expression: |
  ${
    if (inputs.signal.length === 0 || inputs.background.length === 0) {
      throw new Error("Signal and background training datasets must not be empty");
    }
    var locations = inputs.signal.concat(inputs.background).map(function(file) {
      return file.location;
    });
    if (locations.some(function(location, index) {
      return locations.indexOf(location) !== index;
    })) {
      throw new Error("Each training file must have a distinct location");
    }
    function directory(name, files) {
      return {
        class: "Directory",
        basename: name,
        listing: files.map(function(file, index) {
          var renamed = Object.assign({}, file);
          renamed.basename = index + ".dl1.h5";
          return renamed;
        })
      };
    }
    return {
      signal_directory: directory("signal", inputs.signal),
      background_directory: directory("background", inputs.background)
    };
  }
