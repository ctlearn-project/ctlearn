"""
This module defines the ``CTLearnModel`` classes, which holds the basic functionality for creating a Keras model to be used in CTLearn.
"""

__all__ = [
    "ChannelSliceLayer",
    "ActivityMaskConcatLayer",
    "KerasResidualScaleLayer",
    "KerasPointingConditioner",
    "build_fully_connect_keras_head",
    "KerasConvBackend",
    "KerasSingleCNN",
    "KerasResNet",
    "KerasDualBackboneResNet",
    "KerasLoadedModel",
]

import math
from functools import partial

import keras
import keras_hexagdly as hgly

from ctlearn.core.keras.attention import (
    channel_squeeze_excite_block,
    dual_squeeze_excite_block,
    spatial_squeeze_excite_block,
)
from ctlearn.core.model import (
    ConvBackend,
    DualBackboneResNet,
    LoadedModel,
    ResNet,
    SingleCNN,
)


def build_fully_connect_keras_head(inputs, layers, activation_function, tasks):
    """
    Build the fully connected head for the Keras-based CTLearn model.

    Function to build the fully connected head of the Keras-based CTLearn model using the specified parameters.

    Parameters
    ----------
    inputs : keras.layers.Layer
        Keras layer of the model.
    layers : dict
        Dictionary containing the number of neurons (as value) in the fully connected head for each task (as key).
    activation_function : dict
        Dictionary containing the activation function (as value) for the fully connected head for each task (as key).
    tasks : list
        List of tasks to build the head for.

    Returns
    -------
    logits : dict
        Dictionary containing the logits for each task.
    """
    logits = {}
    for task in tasks:
        x = inputs
        for i, units in enumerate(layers[task]):
            if i != len(layers[task]) - 1:
                x = keras.layers.Dense(
                    units=units,
                    activation=activation_function[task],
                    name=f"fc_{task}_{i + 1}",
                )(x)
            else:
                x = keras.layers.Dense(units=units, name=task)(x)
        logits[task] = keras.layers.Softmax()(x) if task == "type" else x
    # Temp fix till keras support class weights for multiple outputs or I wrote custom loss
    # https://github.com/keras-team/keras/issues/11735
    if len(tasks) == 1 and tasks[0] == "type":
        logits = logits[tasks[0]]
    return logits


# The hexagonal layers read ``kernel_size`` as a square-kernel width, like the
# square layers do, instead of counting hexagonal rings (their default): 3 is
# the 7-cell hexagon and 1 a plain 1x1. The same configuration then describes
# comparable models on both grids.
_HexConv2d = partial(hgly.Conv2d, kernel_size_unit="pixels")
_HexMaxPool2d = partial(hgly.MaxPool2d, kernel_size_unit="pixels")
_HexAvgPool2d = partial(hgly.AvgPool2d, kernel_size_unit="pixels")


class KerasConvBackend(ConvBackend):
    """Select Keras layers for square or hexagonal model backbones.

    The ``conv_backend`` trait selects native Keras layers for square-mapped
    inputs or ``keras_hexagdly`` layers for hex-addressed inputs.
    """

    @property
    def _conv_layer(self):
        """Convolution layer class for ``conv_backend``.

        Both are built with the same keyword arguments, and ``kernel_size`` has
        the same meaning for both: a square-kernel width. The hex grid is
        always padded (``"same"``), including where the square call leaves
        Keras' default ``"valid"``.
        """
        return _HexConv2d if self.conv_backend == "hexagdly" else keras.layers.Conv2D

    @property
    def _pool_layer(self):
        """Max-pooling layer class for ``conv_backend``."""
        return (
            _HexMaxPool2d if self.conv_backend == "hexagdly" else keras.layers.MaxPool2D
        )

    @property
    def _avg_pool_layer(self):
        """Average-pooling layer class for ``conv_backend``."""
        return (
            _HexAvgPool2d
            if self.conv_backend == "hexagdly"
            else keras.layers.AveragePooling2D
        )


class KerasSingleCNN(SingleCNN, KerasConvBackend):
    """
    ``SingleCNN`` is a simple convolutional neural network model.

    This class extends the functionality of ``CTLearnModel`` by implementing
    methods to build a simple convolutional neural network model.
    """

    def __init__(
        self,
        input_shape,
        tasks,
        config=None,
        parent=None,
        **kwargs,
    ):
        """
        Initialize the KerasSingleCNN model component.

        Parameters
        ----------
        input_shape : tuple
            Input image tensor dimensions (height, width, channels).
        tasks : list of str
            List of target prediction tasks.
        config : traitlets.config.Config, optional
            Configuration specified by config file or cmdline arguments.
        parent : ctapipe.core.Component or ctapipe.core.Tool, optional
            Parent component in hierarchy.
        **kwargs : dict, optional
            Additional keyword arguments.
        """
        super().__init__(
            tasks=tasks,
            config=config,
            parent=parent,
            **kwargs,
        )

        # Build the ResNet model backbone
        self.backbone_model, self.input_layer = self._build_backbone(input_shape)
        backbone_output = self.backbone_model(self.input_layer)
        # Build the fully connected head depending on the tasks
        self.logits = build_fully_connect_keras_head(
            backbone_output, self.head_layers, self.head_activation_function, tasks
        )
        # Build the full pipeline model∫
        self.model = keras.Model(self.input_layer, self.logits, name="CTLearn_model")

    def _build_backbone(self, input_shape):
        """
        Build the SingleCNN model backbone.

        Function to build the backbone of the SingleCNN model using the specified parameters.

        Parameters
        ----------
        input_shape : tuple
            Shape of the input data (batch_size, height, width, channels).

        Returns
        -------
        backbone_model : keras.Model
            Keras model object representing the backbone of the SingleCNN model.
        network_input : keras.Input
            Keras input layer object for the backbone model.
        """

        # Define the input layer from the input shape
        network_input = keras.Input(shape=input_shape)
        # Get model arcihtecture parameters for the backbone
        filters_list = [layer["filters"] for layer in self.architecture]
        kernel_sizes = [layer["kernel_size"] for layer in self.architecture]
        numbers_list = [layer["number"] for layer in self.architecture]

        x = network_input
        if self.batchnorm:
            x = keras.layers.BatchNormalization(momentum=0.99)(x)

        for i, (filters, kernel_size, number) in enumerate(
            zip(filters_list, kernel_sizes, numbers_list)
        ):
            for nr in range(number):
                x = self._conv_layer(
                    filters=filters,
                    kernel_size=kernel_size,
                    padding="same",
                    activation="relu",
                    name=f"{self.backbone_name}_conv_{i + 1}_{nr + 1}",
                )(x)
            if self.pooling_type is not None:
                if self.pooling_type == "max":
                    x = self._pool_layer(
                        pool_size=self.pooling_parameters["size"],
                        strides=self.pooling_parameters["strides"],
                        name=f"{self.backbone_name}_pool_{i + 1}",
                    )(x)
                elif self.pooling_type == "average":
                    x = self._avg_pool_layer(
                        pool_size=self.pooling_parameters["size"],
                        strides=self.pooling_parameters["strides"],
                        name=f"{self.backbone_name}_pool_{i + 1}",
                    )(x)
            if self.batchnorm:
                x = keras.layers.BatchNormalization(momentum=0.99)(x)

        # bottleneck layer -- a 1x1 conv is a pure per-cell channel projection
        # with no spatial mixing. It is built with the backend's conv class like
        # every other conv: kernel_size=1 is a plain 1x1 for both backends.
        if self.bottleneck_filters is not None:
            x = self._conv_layer(
                filters=self.bottleneck_filters,
                kernel_size=1,
                padding="same",
                activation="relu",
                name=f"{self.backbone_name}_bottleneck",
            )(x)
            if self.batchnorm:
                x = keras.layers.BatchNormalization(momentum=0.99)(x)

        # Attention mechanism
        if self.attention is not None:
            if self.attention["mechanism"] == "Dual-SE":
                x = dual_squeeze_excite_block(
                    x,
                    self.attention["reduction_ratio"],
                    name=f"{self.backbone_name}_dse",
                )
            elif self.attention["mechanism"] == "Channel-SE":
                x = channel_squeeze_excite_block(
                    x,
                    self.attention["reduction_ratio"],
                    name=f"{self.backbone_name}_cse",
                )
            elif self.attention["mechanism"] == "Spatial-SE":
                x = spatial_squeeze_excite_block(x, name=f"{self.backbone_name}_sse")

        # Apply global average pooling as the final layer of the backbone
        network_output = keras.layers.GlobalAveragePooling2D(
            name=self.backbone_name + "_global_avgpool"
        )(x)
        # Create the backbone model
        backbone_model = keras.Model(
            network_input, network_output, name=self.backbone_name
        )
        return backbone_model, network_input


class KerasResNet(ResNet, KerasConvBackend):
    """
    ``ResNet`` is a residual neural network model.

    This class extends the functionality of ``CTLearnModel`` by implementing
    methods to build a residual neural network model.
    """

    def __init__(
        self,
        input_shape,
        tasks,
        config=None,
        parent=None,
        **kwargs,
    ):
        """
        Initialize the KerasResNet model component.

        Parameters
        ----------
        input_shape : tuple
            Input image tensor dimensions (height, width, channels).
        tasks : list of str
            List of target prediction tasks.
        config : traitlets.config.Config, optional
            Configuration specified by config file or cmdline arguments.
        parent : ctapipe.core.Component or ctapipe.core.Tool, optional
            Parent component in hierarchy.
        **kwargs : dict, optional
            Additional keyword arguments.
        """
        super().__init__(
            tasks=tasks,
            config=config,
            parent=parent,
            **kwargs,
        )
        # Build the ResNet model backbone
        self.backbone_model, self.input_layer = self._build_backbone(input_shape)
        backbone_output = self.backbone_model(self.input_layer)
        # Build the fully connected head depending on the tasks
        self.logits = build_fully_connect_keras_head(
            backbone_output, self.head_layers, self.head_activation_function, tasks
        )

        self.model = keras.Model(self.input_layer, self.logits, name="CTLearn_model")

    def _build_backbone(self, input_shape):
        """
        Build the ResNet model backbone.

        Function to build the backbone of the ResNet model using the specified parameters.

        Parameters
        ----------
        input_shape : tuple
            Shape of the input data (batch_size, height, width, channels).

        Returns
        -------
        backbone_model : keras.Model
            Keras model object representing the ResNet backbone.
        network_input : keras.Input
            Keras input layer object for the backbone model.
        """
        # Define the input layer from the input shape
        network_input = keras.Input(shape=input_shape)
        x = network_input
        # Apply initial padding if specified
        if self.init_padding > 0:
            x = keras.layers.ZeroPadding2D(
                padding=self.init_padding,
                name=self.backbone_name + "_padding",
            )(x)
        # Apply initial convolutional layer if specified
        if self.init_layer is not None:
            x = self._conv_layer(
                filters=self.init_layer["filters"],
                kernel_size=self.init_layer["kernel_size"],
                strides=self.init_layer["strides"],
                name=self.backbone_name + "_conv1_conv",
            )(x)
        # Apply max pooling if specified
        if self.init_max_pool is not None:
            x = self._pool_layer(
                pool_size=self.init_max_pool["size"],
                strides=self.init_max_pool["strides"],
                name=self.backbone_name + "_pool1_pool",
            )(x)
        # Build the residual blocks
        engine_output = self._stacked_res_blocks(
            x,
            architecture=self.architecture,
            residual_block_type=self.residual_block_type,
            attention=self.attention,
            name=self.backbone_name,
        )
        # Apply global average pooling as the final layer of the backbone
        network_output = keras.layers.GlobalAveragePooling2D(
            name=self.backbone_name + "_global_avgpool"
        )(engine_output)
        # Create the backbone model
        backbone_model = keras.Model(
            network_input, network_output, name=self.backbone_name
        )
        return backbone_model, network_input

    def _stacked_res_blocks(
        self, inputs, architecture, residual_block_type, attention, name=None
    ):
        """
        Build a stack of residual blocks for the CTLearn model.

        This function constructs a stack of residual blocks, which are used to build the backbone of the CTLearn model.
        Each residual block consists of a series of convolutional layers with skip connections.

        Parameters
        ----------
        inputs : keras.layers.Layer
            Input Keras layer to the residual blocks.
        architecture : list of dict
            List of dictionaries containing the architecture of the ResNet model, which includes:
            - Number of filters for the convolutional layers in the residual blocks.
            - Number of residual blocks to stack.
        residual_block_type : str
            Type of residual block to use. Options are 'basic' or 'bottleneck'.
        attention : dict
            Dictionary containing the configuration parameters for the attention mechanism.
        name : str, optional
            Label for the model.

        Returns
        -------
        x : keras.layers.Layer
            Output Keras layer after passing through the stack of residual blocks.
        """

        # Get hyperparameters for the model architecture
        filters_list = [layer["filters"] for layer in architecture]
        blocks_list = [layer["blocks"] for layer in architecture]
        # Build the ResNet model
        x = self._stack_fn(
            inputs,
            filters_list[0],
            blocks_list[0],
            residual_block_type,
            stride=1,
            attention=attention,
            name=name + "_conv2",
        )
        for i, (filters, blocks) in enumerate(zip(filters_list[1:], blocks_list[1:])):
            x = self._stack_fn(
                x,
                filters,
                blocks,
                residual_block_type,
                attention=attention,
                name=name + "_conv" + str(i + 3),
            )
        return x

    def _stack_fn(
        self,
        inputs,
        filters,
        blocks,
        residual_block_type,
        stride=2,
        attention=None,
        name=None,
    ):
        """
        Stack residual blocks for the CTLearn model.

        This function constructs a stack of residual blocks, which are used to build the backbone of the CTLearn model.
        Each residual block can be of different types (e.g., basic or bottleneck) and can include attention mechanisms.

        Parameters
        ----------
        inputs : keras.layers.Layer
            Input tensor to the residual blocks.
        filters : int
            Number of filters for the bottleneck layer in a block.
        blocks : int
            Number of residual blocks to stack.
        residual_block_type : str
            Type of residual block ('basic' or 'bottleneck').
        stride : int, optional
            Stride for the first layer in the first block. Default is 2.
        attention : dict, optional
            Configuration parameters for the attention mechanism. Default is None.
        name : str, optional
            Label for the stack. Default is None.

        Returns
        -------
        keras.layers.Layer
            Output tensor for the stacked blocks.
        """

        res_blocks = {
            "basic": self._basic_residual_block,
            "bottleneck": self._bottleneck_residual_block,
        }

        x = res_blocks[residual_block_type](
            inputs,
            filters,
            stride=stride,
            attention=attention,
            name=name + "_block1",
        )
        for i in range(2, blocks + 1):
            x = res_blocks[residual_block_type](
                x,
                filters,
                conv_shortcut=False,
                attention=attention,
                name=name + "_block" + str(i),
            )

        return x

    def _basic_residual_block(
        self,
        inputs,
        filters,
        kernel_size=3,
        stride=1,
        conv_shortcut=True,
        attention=None,
        name=None,
    ):
        """
        Build a basic residual block for the CTLearn model.

        This function constructs a basic residual block, which is a fundamental building block
        of ResNet architectures. The block consists of two convolutional layers with an optional
        convolutional shortcut, and can include attention mechanisms.

        Parameters
        ----------
        inputs : keras.layers.Layer
            Input tensor to the residual block.
        filters : int
            Number of filters for the convolutional layers.
        kernel_size : int, optional
            Size of the convolutional kernel. Default is 3.
        stride : int, optional
            Stride for the convolutional layers. Default is 1.
        conv_shortcut : bool, optional
            Whether to use a convolutional layer for the shortcut connection. Default is True.
        attention : dict, optional
            Configuration parameters for the attention mechanism. Default is None.
        name : str, optional
            Name for the residual block. Default is None.

        Returns
        -------
        keras.layers.Layer
            Output tensor after applying the residual block.
        """

        if conv_shortcut:
            shortcut = self._conv_layer(
                filters=filters, kernel_size=1, strides=stride, name=name + "_0_conv"
            )(inputs)
        else:
            shortcut = inputs

        x = self._conv_layer(
            filters=filters,
            kernel_size=kernel_size,
            strides=stride,
            padding="same",
            activation="relu",
            name=name + "_1_conv",
        )(inputs)
        x = self._conv_layer(
            filters=filters,
            kernel_size=kernel_size,
            padding="same",
            activation="relu",
            name=name + "_2_conv",
        )(x)

        # Attention mechanism
        if attention is not None:
            if attention["mechanism"] == "Dual-SE":
                x = dual_squeeze_excite_block(
                    x, attention["reduction_ratio"], name=name + "_dse"
                )
            elif attention["mechanism"] == "Channel-SE":
                x = channel_squeeze_excite_block(
                    x, attention["reduction_ratio"], name=name + "_cse"
                )
            elif attention["mechanism"] == "Spatial-SE":
                x = spatial_squeeze_excite_block(x, name=name + "_sse")

        x = keras.layers.Add(name=name + "_add")([x, shortcut])
        x = keras.layers.ReLU(name=name + "_out")(x)

        return x

    def _bottleneck_residual_block(
        self,
        inputs,
        filters,
        kernel_size=3,
        stride=1,
        conv_shortcut=True,
        attention=None,
        name=None,
    ):
        """
        Build a bottleneck residual block for the CTLearn model.

        This function constructs a bottleneck residual block, which is a fundamental building block of
        ResNet architectures. The block consists of three convolutional layers: a 1x1 convolution to reduce
        dimensionality, a 3x3 convolution for main computation, and another 1x1 convolution to restore dimensionality.
        It also includes an optional shortcut connection and can include attention mechanisms.

        Parameters
        ----------
        inputs : keras.layers.Layer
            Input tensor to the residual block.
        filters : int
            Number of filters for the convolutional layers.
        kernel_size : int, optional
            Size of the convolutional kernel. Default is 3.
        stride : int, optional
            Stride for the convolutional layers. Default is 1.
        conv_shortcut : bool, optional
            Whether to use a convolutional layer for the shortcut connection. Default is True.
        attention : dict, optional
            Configuration parameters for the attention mechanism. Default is None.
        name : str, optional
            Name for the residual block. Default is None.

        Returns
        -------
        output : keras.layers.Layer
            Output layer of the residual block.
        """

        if conv_shortcut:
            shortcut = self._conv_layer(
                filters=4 * filters,
                kernel_size=1,
                strides=stride,
                name=name + "_0_conv",
            )(inputs)
        else:
            shortcut = inputs

        x = self._conv_layer(
            filters=filters,
            kernel_size=1,
            strides=stride,
            activation="relu",
            name=name + "_1_conv",
        )(inputs)
        x = self._conv_layer(
            filters=filters,
            kernel_size=kernel_size,
            padding="same",
            activation="relu",
            name=name + "_2_conv",
        )(x)
        x = self._conv_layer(filters=4 * filters, kernel_size=1, name=name + "_3_conv")(
            x
        )

        # Attention mechanism
        if attention is not None:
            if attention["mechanism"] == "Dual-SE":
                x = dual_squeeze_excite_block(
                    x, attention["reduction_ratio"], name=name + "_dse"
                )
            elif attention["mechanism"] == "Channel-SE":
                x = channel_squeeze_excite_block(
                    x, attention["reduction_ratio"], name=name + "_cse"
                )
            elif attention["mechanism"] == "Spatial-SE":
                x = spatial_squeeze_excite_block(x, name=name + "_sse")

        x = keras.layers.Add(name=name + "_add")([x, shortcut])
        x = keras.layers.ReLU(name=name + "_out")(x)

        return x


@keras.saving.register_keras_serializable(package="ctlearn")
class ChannelSliceLayer(keras.layers.Layer):
    """Select an explicit list of channels along axis=-1 without Lambda layers."""

    def __init__(self, indices, **kwargs):
        super().__init__(**kwargs)
        self.indices = [int(i) for i in indices]

    def call(self, inputs):
        return keras.ops.take(inputs, self.indices, axis=-1)

    def get_config(self):
        config = super().get_config()
        config["indices"] = list(self.indices)
        return config


@keras.saving.register_keras_serializable(package="ctlearn")
class ActivityMaskConcatLayer(keras.layers.Layer):
    """Concatenate a charge-derived activity mask to the timing stream along axis=-1."""

    def __init__(
        self, threshold: float = 1e-5, same_channel_count: bool = True, **kwargs
    ):
        super().__init__(**kwargs)
        self.threshold = float(threshold)
        self.same_channel_count = bool(same_channel_count)

    def call(self, inputs):
        x_timing, x_charge = inputs
        active = keras.ops.cast(x_charge > self.threshold, dtype=x_timing.dtype)
        if not self.same_channel_count:
            active = keras.ops.max(active, axis=-1, keepdims=True)
        return keras.ops.concatenate([x_timing, active], axis=-1)

    def get_config(self):
        config = super().get_config()
        config["threshold"] = self.threshold
        config["same_channel_count"] = self.same_channel_count
        return config


@keras.saving.register_keras_serializable(package="ctlearn")
class KerasResidualScaleLayer(keras.layers.Layer):
    """Bounded residual scale transform (1 + tanh or 2 * sigmoid) for cross/fusion gates."""

    def __init__(self, mode: str = "one_plus_tanh", **kwargs):
        super().__init__(**kwargs)
        if mode not in ("one_plus_tanh", "two_sigmoid"):
            raise ValueError(f"Unsupported KerasResidualScaleLayer mode: {mode!r}")
        self.mode = mode

    def call(self, inputs):
        if self.mode == "one_plus_tanh":
            return 1.0 + keras.ops.tanh(inputs)
        return 2.0 * keras.ops.sigmoid(inputs)

    def get_config(self):
        config = super().get_config()
        config["mode"] = self.mode
        return config


@keras.saving.register_keras_serializable(package="ctlearn")
class KerasPointingConditioner(keras.layers.Layer):
    """Condition pooled backbone features on telescope pointing via zero-init FiLM + residual."""

    def __init__(self, feat_dim: int = 512, **kwargs):
        super().__init__(**kwargs)
        self.feat_dim = int(feat_dim)
        self.mlp1 = keras.layers.Dense(64, activation="silu")
        self.mlp2 = keras.layers.Dense(64, activation="silu")
        self.film = keras.layers.Dense(
            2 * self.feat_dim,
            kernel_initializer="zeros",
            bias_initializer="zeros",
        )
        self.res = keras.layers.Dense(
            self.feat_dim,
            kernel_initializer="zeros",
            bias_initializer="zeros",
        )

    def build(self, input_shape):
        _, pointing_shape = input_shape
        self.mlp1.build(pointing_shape)
        hidden_shape = (pointing_shape[0], 64)
        self.mlp2.build(hidden_shape)
        self.film.build(hidden_shape)
        self.res.build(hidden_shape)
        super().build(input_shape)

    def call(self, inputs):
        features, pointing = inputs
        emb = self.mlp2(self.mlp1(keras.ops.cast(pointing, features.dtype)))
        film_out = self.film(emb)
        gamma = film_out[..., : self.feat_dim]
        beta = film_out[..., self.feat_dim :]
        return features * (1.0 + gamma) + beta + self.res(emb)

    def get_config(self):
        config = super().get_config()
        config["feat_dim"] = self.feat_dim
        return config


def _make_keras_norm(norm_type, num_channels: int, name: str):
    """Build an optional Keras normalization layer ('batchnorm' or 'groupnorm')."""
    if norm_type is None:
        return None
    kind = norm_type.lower()
    if kind == "batchnorm":
        return keras.layers.BatchNormalization(name=name)
    if kind == "groupnorm":
        return keras.layers.GroupNormalization(
            groups=math.gcd(32, num_channels), name=name
        )
    raise ValueError(f"Unsupported norm_type: {norm_type!r}")


class KerasDualBackboneResNet(DualBackboneResNet, KerasConvBackend):
    """
    ``KerasDualBackboneResNet`` implements the improved twin-stream ResNet in Keras 3.
    """

    def __init__(
        self,
        input_shape,
        tasks,
        config=None,
        parent=None,
        **kwargs,
    ):
        super().__init__(
            tasks=tasks,
            config=config,
            parent=parent,
            **kwargs,
        )
        self.backbone_model, image_input = self._build_backbone(input_shape)
        backbone_output = self.backbone_model(image_input)

        if self.use_pointing:
            pointing_input = keras.Input(
                shape=(self.pointing_dim,), name=self.backbone_name + "_pointing_input"
            )
            self.pointing_conditioner = KerasPointingConditioner(
                feat_dim=int(backbone_output.shape[-1]),
                name=self.backbone_name + "_pointing_conditioner",
            )
            conditioned = self.pointing_conditioner([backbone_output, pointing_input])
            self.input_layer = [image_input, pointing_input]
        else:
            self.pointing_conditioner = None
            conditioned = backbone_output
            self.input_layer = image_input

        self.logits = build_fully_connect_keras_head(
            conditioned, self.head_layers, self.head_activation_function, tasks
        )
        self.model = keras.Model(self.input_layer, self.logits, name="CTLearn_model")

    def _build_branch_stem(self, inputs, branch_name: str):
        """Construct symmetric initial stem for one modality branch."""
        x = inputs
        use_bias = self.norm_type is None
        if self.init_padding > 0:
            x = keras.layers.ZeroPadding2D(
                padding=self.init_padding,
                name=f"{branch_name}_padding",
            )(x)
        if self.init_layer is not None:
            filters = self.init_layer["filters"]
            stem_padding = (
                "same"
                if (self.conv_backend == "hexagdly" or self.init_padding == 0)
                else "valid"
            )
            x = self._conv_layer(
                filters=filters,
                kernel_size=self.init_layer["kernel_size"],
                strides=self.init_layer["strides"],
                padding=stem_padding,
                use_bias=use_bias,
                name=f"{branch_name}_conv1_conv",
            )(x)
            norm = _make_keras_norm(
                self.norm_type, filters, name=f"{branch_name}_conv1_norm"
            )
            if norm is not None:
                x = norm(x)
            x = keras.layers.ReLU(name=f"{branch_name}_conv1_relu")(x)
        if self.init_max_pool is not None:
            x = self._pool_layer(
                pool_size=self.init_max_pool["size"],
                strides=self.init_max_pool["strides"],
                name=f"{branch_name}_pool1_pool",
            )(x)
        return x

    def _res_block_with_norm(
        self,
        inputs,
        filters: int,
        residual_block_type: str,
        stride: int = 1,
        conv_shortcut: bool = True,
        attention=None,
        name: str = "",
    ):
        """Build a basic or bottleneck residual block with optional norm_type."""
        use_bias = self.norm_type is None
        multiplier = 4 if residual_block_type == "bottleneck" else 1
        out_filters = filters * multiplier

        if conv_shortcut:
            shortcut = self._conv_layer(
                filters=out_filters,
                kernel_size=1,
                strides=stride,
                padding="same",
                use_bias=use_bias,
                name=f"{name}_0_conv",
            )(inputs)
            norm_sc = _make_keras_norm(
                self.norm_type, out_filters, name=f"{name}_0_norm"
            )
            if norm_sc is not None:
                shortcut = norm_sc(shortcut)
        else:
            shortcut = inputs

        if residual_block_type == "basic":
            x = self._conv_layer(
                filters=filters,
                kernel_size=3,
                strides=stride,
                padding="same",
                use_bias=use_bias,
                name=f"{name}_1_conv",
            )(inputs)
            norm1 = _make_keras_norm(self.norm_type, filters, name=f"{name}_1_norm")
            if norm1 is not None:
                x = norm1(x)
            x = keras.layers.ReLU(name=f"{name}_1_relu")(x)
            x = self._conv_layer(
                filters=filters,
                kernel_size=3,
                strides=1,
                padding="same",
                use_bias=use_bias,
                name=f"{name}_2_conv",
            )(x)
            norm2 = _make_keras_norm(self.norm_type, filters, name=f"{name}_2_norm")
            if norm2 is not None:
                x = norm2(x)
        else:
            x = self._conv_layer(
                filters=filters,
                kernel_size=1,
                strides=stride,
                padding="same",
                use_bias=False,
                name=f"{name}_1_conv",
            )(inputs)
            norm1 = _make_keras_norm(self.norm_type, filters, name=f"{name}_1_norm")
            if norm1 is not None:
                x = norm1(x)
            x = keras.layers.ReLU(name=f"{name}_1_relu")(x)
            x = self._conv_layer(
                filters=filters,
                kernel_size=3,
                strides=1,
                padding="same",
                use_bias=False,
                name=f"{name}_2_conv",
            )(x)
            norm2 = _make_keras_norm(self.norm_type, filters, name=f"{name}_2_norm")
            if norm2 is not None:
                x = norm2(x)
            x = keras.layers.ReLU(name=f"{name}_2_relu")(x)
            x = self._conv_layer(
                filters=out_filters,
                kernel_size=1,
                strides=1,
                padding="same",
                use_bias=False,
                name=f"{name}_3_conv",
            )(x)
            norm3 = _make_keras_norm(self.norm_type, out_filters, name=f"{name}_3_norm")
            if norm3 is not None:
                x = norm3(x)

        if attention is not None:
            if attention["mechanism"] == "Dual-SE":
                x = dual_squeeze_excite_block(
                    x, attention["reduction_ratio"], name=f"{name}_dse"
                )
            elif attention["mechanism"] == "Channel-SE":
                x = channel_squeeze_excite_block(
                    x, attention["reduction_ratio"], name=f"{name}_cse"
                )
            elif attention["mechanism"] == "Spatial-SE":
                x = spatial_squeeze_excite_block(x, name=f"{name}_sse")

        x = keras.layers.Add(name=f"{name}_add")([x, shortcut])
        return keras.layers.ReLU(name=f"{name}_out")(x)

    def _build_stage(self, x, stage_cfg: dict, first_stride: int, name: str):
        """Build one residual stage of ``stage_cfg['blocks']`` blocks."""
        x = self._res_block_with_norm(
            x,
            filters=stage_cfg["filters"],
            residual_block_type=self.residual_block_type,
            stride=first_stride,
            conv_shortcut=True,
            attention=self.attention,
            name=f"{name}_block1",
        )
        for blk_idx in range(2, stage_cfg["blocks"] + 1):
            x = self._res_block_with_norm(
                x,
                filters=stage_cfg["filters"],
                residual_block_type=self.residual_block_type,
                stride=1,
                conv_shortcut=False,
                attention=self.attention,
                name=f"{name}_block{blk_idx}",
            )
        return x

    def _cross_branch_gate(self, a, b, stage_idx: int, reduction: int = 8):
        """Bidirectional residual channel cross-gating between streams a and b."""
        channels = int(a.shape[-1])
        hidden = max(1, (2 * channels) // reduction)
        name_prefix = f"{self.backbone_name}_cross_gate_{stage_idx}"
        ga = keras.layers.GlobalAveragePooling2D(
            keepdims=True, name=f"{name_prefix}_gap_a"
        )(a)
        gb = keras.layers.GlobalAveragePooling2D(
            keepdims=True, name=f"{name_prefix}_gap_b"
        )(b)
        joint = keras.layers.Concatenate(axis=-1, name=f"{name_prefix}_cat")([ga, gb])
        h = keras.layers.Dense(
            units=hidden, activation="silu", name=f"{name_prefix}_fc1"
        )(joint)
        deltas = keras.layers.Dense(
            units=2 * channels,
            kernel_initializer="zeros",
            bias_initializer="zeros",
            name=f"{name_prefix}_fc2",
        )(h)
        da = ChannelSliceLayer(list(range(channels)), name=f"{name_prefix}_slice_a")(
            deltas
        )
        db = ChannelSliceLayer(
            list(range(channels, 2 * channels)), name=f"{name_prefix}_slice_b"
        )(deltas)
        scale_a = KerasResidualScaleLayer(
            mode="one_plus_tanh", name=f"{name_prefix}_scale_a"
        )(da)
        scale_b = KerasResidualScaleLayer(
            mode="one_plus_tanh", name=f"{name_prefix}_scale_b"
        )(db)
        return (
            keras.layers.Multiply(name=f"{name_prefix}_mul_a")([a, scale_a]),
            keras.layers.Multiply(name=f"{name_prefix}_mul_b")([b, scale_b]),
        )

    def _fuse_branches(self, a, b, out_channels: int, reduction: int = 8):
        """Fuse pre-fusion stream feature maps via gated_concat, concat, or add."""
        name_prefix = f"{self.backbone_name}_fusion"
        use_bias = self.norm_type is None
        in_a = int(a.shape[-1])
        in_b = int(b.shape[-1])

        if self.fusion_type == "gated_concat":
            total_in = in_a + in_b
            hidden = max(1, total_in // reduction)
            joint = keras.layers.Concatenate(axis=-1, name=f"{name_prefix}_cat")([a, b])
            pooled = keras.layers.GlobalAveragePooling2D(
                keepdims=True, name=f"{name_prefix}_gap"
            )(joint)
            h = keras.layers.Dense(
                units=hidden, activation="silu", name=f"{name_prefix}_fc1"
            )(pooled)
            logits = keras.layers.Dense(
                units=total_in,
                kernel_initializer="zeros",
                bias_initializer="zeros",
                name=f"{name_prefix}_fc2",
            )(h)
            gates = KerasResidualScaleLayer(
                mode="two_sigmoid", name=f"{name_prefix}_gate_scale"
            )(logits)
            gated = keras.layers.Multiply(name=f"{name_prefix}_mul")([joint, gates])
            out = self._conv_layer(
                filters=out_channels,
                kernel_size=1,
                padding="same",
                use_bias=use_bias,
                name=f"{name_prefix}_proj",
            )(gated)
        elif self.fusion_type == "concat":
            joint = keras.layers.Concatenate(axis=-1, name=f"{name_prefix}_cat")([a, b])
            out = self._conv_layer(
                filters=out_channels,
                kernel_size=1,
                padding="same",
                use_bias=use_bias,
                name=f"{name_prefix}_proj",
            )(joint)
        else:
            pa = (
                self._conv_layer(
                    filters=out_channels,
                    kernel_size=1,
                    padding="same",
                    use_bias=use_bias,
                    name=f"{name_prefix}_proj_a",
                )(a)
                if in_a != out_channels
                else a
            )
            pb = (
                self._conv_layer(
                    filters=out_channels,
                    kernel_size=1,
                    padding="same",
                    use_bias=use_bias,
                    name=f"{name_prefix}_proj_b",
                )(b)
                if in_b != out_channels
                else b
            )
            summed = keras.layers.Add(name=f"{name_prefix}_add")([pa, pb])
            out = self._conv_layer(
                filters=out_channels,
                kernel_size=1,
                padding="same",
                use_bias=use_bias,
                name=f"{name_prefix}_proj",
            )(summed)

        norm = _make_keras_norm(
            self.norm_type, out_channels, name=f"{name_prefix}_norm"
        )
        if norm is not None:
            out = norm(out)
        return keras.layers.ReLU(name=f"{name_prefix}_relu")(out)

    def _build_backbone(self, input_shape):
        """Construct the twin-stream Keras backbone and return ``(backbone_model, network_input)``."""
        charge_channels, timing_channels = self._resolve_channel_splits(input_shape[-1])
        network_input = keras.Input(shape=input_shape)

        x_charge = ChannelSliceLayer(
            charge_channels, name=f"{self.backbone_name}_slice_charge"
        )(network_input)
        x_timing = ChannelSliceLayer(
            timing_channels, name=f"{self.backbone_name}_slice_timing"
        )(network_input)
        if self.append_activity_mask:
            x_timing = ActivityMaskConcatLayer(
                threshold=1e-5,
                same_channel_count=len(charge_channels) == len(timing_channels),
                name=f"{self.backbone_name}_activity_mask",
            )([x_timing, x_charge])

        a = self._build_branch_stem(x_charge, f"{self.backbone_name}_charge_stem")
        b = self._build_branch_stem(x_timing, f"{self.backbone_name}_timing_stem")

        for i, stage_cfg in enumerate(self.branch_architecture):
            first_stride = 1 if i == 0 else 2
            a = self._build_stage(
                a,
                stage_cfg,
                first_stride=first_stride,
                name=f"{self.backbone_name}_charge_stage{i + 1}",
            )
            b = self._build_stage(
                b,
                stage_cfg,
                first_stride=first_stride,
                name=f"{self.backbone_name}_timing_stage{i + 1}",
            )
            if self.cross_gating:
                a, b = self._cross_branch_gate(a, b, stage_idx=i + 1)

        branch_out_c = int(a.shape[-1])
        fusion_out_c = (
            self.fusion_filters if self.fusion_filters is not None else branch_out_c
        )
        out = self._fuse_branches(a, b, out_channels=fusion_out_c)

        for i, stage_cfg in enumerate(self.architecture):
            out = self._build_stage(
                out,
                stage_cfg,
                first_stride=2,
                name=f"{self.backbone_name}_shared_stage{i + 1}",
            )

        network_output = keras.layers.GlobalAveragePooling2D(
            name=self.backbone_name + "_global_avgpool"
        )(out)
        backbone_model = keras.Model(
            network_input, network_output, name=self.backbone_name
        )
        return backbone_model, network_input


class KerasLoadedModel(LoadedModel):
    """
    ``LoadedModel`` is a pre-trained Keras model.

    This class extends the functionality of ``CTLearnModel`` by implementing
    methods to load a pre-trained Keras model. The model can be used as a backbone
    for the CTLearn model.
    """

    def __init__(
        self,
        input_shape,
        tasks,
        config=None,
        parent=None,
        **kwargs,
    ):
        """
        Initialize the KerasLoadedModel component.

        Parameters
        ----------
        input_shape : tuple
            Input image tensor dimensions (height, width, channels).
        tasks : list of str
            List of target prediction tasks.
        config : traitlets.config.Config, optional
            Configuration specified by config file or cmdline arguments.
        parent : ctapipe.core.Component or ctapipe.core.Tool, optional
            Parent component in hierarchy.
        **kwargs : dict, optional
            Additional keyword arguments.
        """
        super().__init__(
            tasks=tasks,
            config=config,
            parent=parent,
            **kwargs,
        )

        # Load the model from the specified path
        self.model = keras.saving.load_model(self.load_model_from)
        # Build the ResNet model backbone
        self.backbone_model, self.input_layer = self._build_backbone(input_shape)
        # Load the fully connected head from the loaded model or build a new one
        if self.overwrite_head:
            backbone_output = self.backbone_model(self.input_layer)
            # Build the fully connected head depending on the tasks
            self.logits = build_fully_connect_keras_head(
                backbone_output, self.head_layers, self.head_activation_function, tasks
            )
            self.model = keras.Model(
                self.input_layer, self.logits, name="CTLearn_model"
            )

    def _build_backbone(self, input_shape):
        """
        Build the LoadedModel backbone.

        Function to build the backbone of the LoadedModel using the specified parameters.

        Parameters
        ----------
        input_shape : tuple
            Shape of the input data (batch_size, height, width, channels).

        Returns
        -------
        backbone_model : keras.Model
            Keras model object representing the LoadedModel backbone.
        network_input : keras.Input
            Keras input layer object for the backbone model.
        """

        # Define the input layer from the input shape
        network_input = keras.Input(shape=input_shape)
        # Set the backbone model to be trainable or not
        for layer in self.model.layers:
            if layer.name.endswith("_block"):
                backbone_layer = self.model.get_layer(layer.name)
                self.backbone_name = backbone_layer.name
                backbone_layer.trainable = self.trainable_backbone
        network_output = backbone_layer(network_input)
        # Create the backbone model
        backbone_model = keras.Model(
            network_input, network_output, name=self.backbone_name
        )
        return backbone_model, network_input
