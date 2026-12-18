"""
This module defines the ``CTLearnModel`` classes, which holds the basic functionality for creating a PyTorch model to be used in CTLearn.
"""

__all__ = [
    "BasicBlock",
    "BottleneckBlock",
    "PointingConditioner",
    "CrossBranchGate2d",
    "GatedBimodalFusion2d",
    "DualBackboneResNetBackbone",
    "MultiFullyConnectedHead",
    "build_fully_connect_pytorch_head",
    "FullModelPipeline",
    "PyTorchConvBackend",
    "PyTorchSingleCNN",
    "PyTorchResNet",
    "PyTorchDualBackboneResNet",
    "PyTorchLoadedModel",
]

import math
from functools import partial

import pytorch_hexagdly as phgly
import torch
import torch.nn as nn
import torch.nn.functional as F

# Assuming these custom attention blocks are updated to return torch.nn.Module or used dynamically
from ctlearn.core.model import (
    ConvBackend,
    DualBackboneResNet,
    LoadedModel,
    ResNet,
    SingleCNN,
)
from ctlearn.core.pytorch.attention import (
    ChannelSqueezeExciteBlock,
    DualSqueezeExciteBlock,
    SpatialSqueezeExciteBlock,
)


class MultiFullyConnectedHead(nn.Module):
    """
    A PyTorch container module to hold the multi-task fully connected heads.
    """

    def __init__(self, heads_dict, single_output_task=None):
        """
        Initialize the MultiFullyConnectedHead.

        Parameters
        ----------
        heads_dict : dict of torch.nn.Module
            Dictionary mapping task names to their respective fully connected head modules.
        single_output_task : str, optional
            Task name if only a single task output should be returned directly (default: None).
        """
        super().__init__()
        # Save the dict with tasks info in an attribute
        self.heads_dict = heads_dict
        # Sanitize keys because 'type' conflicts with nn.Module.type() method
        self._task_mapping = {
            task: f"head_{task}" if hasattr(nn.Module, task) else task
            for task in self.heads_dict.keys()
        }
        sanitized_heads = {
            self._task_mapping[task]: module for task, module in heads_dict.items()
        }
        self.heads = nn.ModuleDict(sanitized_heads)
        self.single_output_task = single_output_task

    def forward(self, x):
        """
        Perform the forward pass of the neural network.

        Parameters
        ----------
        x : torch.Tensor
            The input tensor.

        Returns
        -------
        torch.Tensor
            The output tensor after processing.
        """
        # Flatten backbone output if spatially aggregated (B, C, 1, 1) -> (B, C)
        if x.dim() > 2:
            x = torch.flatten(x, start_dim=1)

        outputs = {}

        for original_task, internal_key in self._task_mapping.items():
            head = self.heads[internal_key]
            out = head(x)

            # Return raw logits for all tasks, including 'type',
            # because CrossEntropyLoss expects logits during training.
            outputs[original_task] = out

        # If only a single task is present, return a single output tensor or dictionary
        if self.single_output_task:
            return outputs[self.single_output_task]

        return outputs


def build_fully_connect_pytorch_head(in_features, layers, activation_function, tasks):
    """
    Build the fully connected head for the PyTorch-based CTLearn model.

    Parameters
    ----------
    in_features : int
        Number of input features entering the fully connected head.
    layers : dict of list of int
        Dictionary specifying the hidden unit sizes for each task head.
    activation_function : dict of str
        Dictionary specifying the activation function for each task head.
    tasks : list of str
        List of active prediction tasks (e.g., ['type'], ['energy']).

    Returns
    -------
    head : MultiFullyConnectedHead
        Constructed PyTorch multi-task head module.
    """
    heads = {}

    # Activation mapping from Keras string to PyTorch Module
    act_map = {"relu": nn.ReLU, "tanh": nn.Tanh, "sigmoid": nn.Sigmoid}

    for task in tasks:
        task_layers = []
        current_features = in_features

        for i, units in enumerate(layers[task]):
            task_layers.append(nn.Linear(current_features, units))
            if i != len(layers[task]) - 1:
                act_cls = act_map.get(activation_function[task].lower(), nn.ReLU)
                task_layers.append(act_cls())
            current_features = units

        heads[task] = nn.Sequential(*task_layers)

    single_output_task = tasks[0] if (len(tasks) == 1 and tasks[0] == "type") else None
    return MultiFullyConnectedHead(heads, single_output_task=single_output_task)


def _make_norm(norm_type, num_channels):
    """Build an optional 2D normalization layer for PyTorch ResNet blocks."""
    if norm_type is None:
        return None
    kind = norm_type.lower()
    if kind == "batchnorm":
        return nn.BatchNorm2d(num_channels)
    if kind == "groupnorm":
        return nn.GroupNorm(math.gcd(32, num_channels), num_channels)
    raise ValueError(f"Unsupported norm_type: {norm_type!r}")


class PointingConditioner(nn.Module):
    """Condition pooled backbone features on telescope pointing via zero-init FiLM + residual."""

    def __init__(self, pointing_dim: int = 4, feat_dim: int = 512):
        super().__init__()
        self.pointing_dim = int(pointing_dim)
        self.feat_dim = int(feat_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.pointing_dim, 64),
            nn.SiLU(),
            nn.Linear(64, 64),
            nn.SiLU(),
        )
        self.film = nn.Linear(64, 2 * self.feat_dim)
        self.res = nn.Linear(64, self.feat_dim)
        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        nn.init.zeros_(self.res.weight)
        nn.init.zeros_(self.res.bias)

    def forward(self, features: torch.Tensor, pointing: torch.Tensor) -> torch.Tensor:
        if features.dim() > 2:
            features = torch.flatten(features, start_dim=1)
        emb = self.mlp(pointing.to(dtype=features.dtype, device=features.device))
        gamma, beta = self.film(emb).chunk(2, dim=-1)
        return features * (1.0 + gamma) + beta + self.res(emb)


class FullModelPipeline(nn.Module):
    """
    Combines the backbone, optional pointing conditioner, and multi-task heads into a unified executable nn.Module pipeline.
    """

    def __init__(self, backbone, head, pointing_mlp=None):
        """
        Initialize the FullModelPipeline.

        Parameters
        ----------
        backbone : torch.nn.Module
            Feature extractor backbone module.
        head : MultiFullyConnectedHead
            Multi-task output head module.
        pointing_mlp : torch.nn.Module or None, optional
            Optional module conditioning pooled features on telescope pointing.
        """
        super().__init__()
        self.backbone = backbone
        self.head = head
        self.pointing_mlp = pointing_mlp
        self.use_pointing = pointing_mlp is not None

    def forward(self, x, pointing=None):
        """
        Perform the forward pass of the neural network.

        Parameters
        ----------
        x : torch.Tensor
            The input tensor.
        pointing : torch.Tensor or None, optional
            Optional telescope pointing tensor of shape ``(B, pointing_dim)``.

        Returns
        -------
        tuple
            Model predictions and (optionally conditioned) feature vector tensor.
        """
        features = self.backbone(x)
        pointing_mlp = getattr(self, "pointing_mlp", None)
        if pointing_mlp is not None and pointing is not None:
            features = pointing_mlp(features, pointing)
        return self.head(features), features


# The hexagonal layers read ``kernel_size`` as a square-kernel width, like the
# square layers do, instead of counting hexagonal rings (their default): 3 is
# the 7-cell hexagon and 1 a plain 1x1. The same configuration then describes
# comparable models on both grids.
_HexConv2d = partial(phgly.Conv2d, kernel_size_unit="pixels")
_HexMaxPool2d = partial(phgly.MaxPool2d, kernel_size_unit="pixels")
_HexAvgPool2d = partial(phgly.AvgPool2d, kernel_size_unit="pixels")


class PyTorchConvBackend(ConvBackend):
    """Select PyTorch layers for square or hexagonal model backbones.

    The ``conv_backend`` trait selects native PyTorch layers for square-mapped
    inputs or ``pytorch_hexagdly`` layers for hex-addressed inputs.
    """

    @property
    def _conv_layer(self):
        """Convolution layer class for ``conv_backend``.

        Both are built with the same arguments, and ``kernel_size`` has the same
        meaning for both: a square-kernel width. The hex grid is always padded
        so every cell is a window centre, whatever ``padding`` says.
        """
        return _HexConv2d if self.conv_backend == "hexagdly" else nn.Conv2d

    @property
    def _pool_layer(self):
        """Max-pooling layer class for ``conv_backend``."""
        return _HexMaxPool2d if self.conv_backend == "hexagdly" else nn.MaxPool2d

    @property
    def _avg_pool_layer(self):
        """Average-pooling layer class for ``conv_backend``."""
        return _HexAvgPool2d if self.conv_backend == "hexagdly" else nn.AvgPool2d


class PyTorchSingleCNN(SingleCNN, PyTorchConvBackend):
    """
    ``SingleCNN`` is a simple convolutional neural network model implemented in PyTorch.
    """

    def __init__(self, input_shape, tasks, config=None, parent=None, **kwargs):
        """
        Initialize the PyTorchSingleCNN model component.

        Parameters
        ----------
        input_shape : tuple
            Input image tensor dimensions (channels, height, width).
        tasks : list of str
            List of target prediction tasks.
        config : traitlets.config.Config, optional
            Configuration specified by config file or cmdline arguments.
        parent : ctapipe.core.Component or ctapipe.core.Tool, optional
            Parent component in hierarchy.
        **kwargs : dict, optional
            Additional keyword arguments.
        """
        super().__init__(tasks=tasks, config=config, parent=parent, **kwargs)

        # Build modules
        self.backbone_model, out_features = self._build_backbone(input_shape)
        self.logits_head = build_fully_connect_pytorch_head(
            out_features, self.head_layers, self.head_activation_function, tasks
        )
        # Final native PyTorch module pipeline saved into self.model
        self.model = FullModelPipeline(self.backbone_model, self.logits_head)

    def _build_backbone(self, input_shape):
        """
        Construct the feature extraction backbone of the network.

        Parameters
        ----------
        input_shape : tuple
            The shape of the input image tensor (channels, height, width).

        Returns
        -------
        tuple
            A tuple containing the constructed nn.Module backbone and the number of output channels.
        """
        # input_shape format: (channels, height, width)
        in_channels = input_shape[0]
        modules = []

        if self.batchnorm:
            modules.append(
                nn.BatchNorm2d(in_channels, momentum=0.01, eps=1e-3)
            )  # PyTorch momentum = 1 - Keras momentum

        for i, layer in enumerate(self.architecture):
            filters = layer["filters"]
            kernel_size = layer["kernel_size"]
            number = layer["number"]

            for nr in range(number):
                # padding="same" calculates padding dynamically in PyTorch based on kernel size
                padding = kernel_size // 2
                modules.append(
                    self._conv_layer(
                        in_channels, filters, kernel_size=kernel_size, padding=padding
                    )
                )
                modules.append(nn.ReLU())
                in_channels = filters

            if self.pooling_type is not None:
                p_size = self.pooling_parameters["size"]
                p_stride = self.pooling_parameters["strides"]
                if self.pooling_type == "max":
                    modules.append(
                        self._pool_layer(kernel_size=p_size, stride=p_stride)
                    )
                elif self.pooling_type == "average":
                    modules.append(
                        self._avg_pool_layer(kernel_size=p_size, stride=p_stride)
                    )

            if self.batchnorm:
                modules.append(nn.BatchNorm2d(in_channels, momentum=0.01, eps=1e-3))

        if self.bottleneck_filters is not None:
            modules.append(
                self._conv_layer(in_channels, self.bottleneck_filters, kernel_size=1)
            )
            modules.append(nn.ReLU())
            in_channels = self.bottleneck_filters
            if self.batchnorm:
                modules.append(nn.BatchNorm2d(in_channels, momentum=0.01, eps=1e-3))

        if self.attention is not None:
            mech = self.attention.get("mechanism")
            ratio = self.attention.get("reduction_ratio", 16)
            if mech == "Dual-SE":
                attention_layer = DualSqueezeExciteBlock(
                    in_channels=in_channels, ratio=ratio
                )
            elif mech == "Channel-SE":
                attention_layer = ChannelSqueezeExciteBlock(
                    in_channels=in_channels, ratio=ratio
                )
            elif mech == "Spatial-SE":
                attention_layer = SpatialSqueezeExciteBlock(in_channels=in_channels)
            modules.append(attention_layer)

        # Perform global 2D average pooling
        modules.append(nn.AdaptiveAvgPool2d((1, 1)))
        modules.append(nn.Flatten(start_dim=1))

        return nn.Sequential(*modules), in_channels


class BasicBlock(nn.Module):
    """
    Basic block for ResNet architectures.
    """

    def __init__(
        self,
        in_channels,
        out_channels,
        stride=1,
        conv_shortcut=True,
        attention=None,
        conv_layer=nn.Conv2d,
        norm_type=None,
    ):
        """
        Initialize the BasicBlock module.

        Parameters
        ----------
        in_channels : int
            Number of input feature channels.
        out_channels : int
            Number of output feature channels.
        stride : int, optional
            Stride size for convolution and shortcut (default: 1).
        conv_shortcut : bool, optional
            Whether to use a 1x1 convolution in the shortcut connection (default: True).
        attention : dict or None, optional
            Configuration dictionary for attention mechanism (default: None).
        conv_layer : callable, optional
            Convolution layer class to use (default: nn.Conv2d).
        norm_type : str or None, optional
            Optional normalization layer ('batchnorm' or 'groupnorm', default: None).
        """
        super().__init__()
        self.conv_shortcut = conv_shortcut
        self.attention_config = attention
        use_bias = norm_type is None
        # Projection Shortcut Branch
        if conv_shortcut:
            self.shortcut = conv_layer(
                in_channels, out_channels, kernel_size=1, stride=stride, bias=use_bias
            )
            self.norm_shortcut = _make_norm(norm_type, out_channels)
        else:
            self.shortcut = None
            self.norm_shortcut = None
        # Main Branch Convolutions (Matching Keras _1_conv and _2_conv)
        self.conv1 = conv_layer(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            bias=use_bias,
        )
        self.norm1 = _make_norm(norm_type, out_channels)
        self.conv2 = conv_layer(
            out_channels,
            out_channels,
            kernel_size=3,
            stride=1,
            padding=1,
            bias=use_bias,
        )
        self.norm2 = _make_norm(norm_type, out_channels)
        # Setup the attention mechanism
        self.setup_attention(out_channels)

    def setup_attention(self, channels):
        """
        Initialize and configure the attention mechanism for the block.

        Parameters
        ----------
        channels : int
            The number of feature channels to apply attention on.
        """
        self.attn_layer = None
        if self.attention_config:
            mech = self.attention_config.get("mechanism")
            ratio = self.attention_config.get("reduction_ratio", 16)
            if mech == "Dual-SE":
                self.attn_layer = DualSqueezeExciteBlock(
                    in_channels=channels, ratio=ratio
                )
            elif mech == "Channel-SE":
                self.attn_layer = ChannelSqueezeExciteBlock(
                    in_channels=channels, ratio=ratio
                )
            elif mech == "Spatial-SE":
                self.attn_layer = SpatialSqueezeExciteBlock(in_channels=channels)

    def forward(self, x):
        """
        Perform the forward pass of the neural network.

        Parameters
        ----------
        x : torch.Tensor
            The input tensor.

        Returns
        -------
        torch.Tensor
            The output tensor after processing.
        """
        # Shortcut path
        if self.conv_shortcut and self.shortcut is not None:
            identity = self.shortcut(x)
            norm_shortcut = getattr(self, "norm_shortcut", None)
            if norm_shortcut is not None:
                identity = norm_shortcut(identity)
        else:
            identity = x

        # Main path (Matches Keras activation order: conv1 -> norm1 -> relu -> conv2 -> norm2)
        out = self.conv1(x)
        norm1 = getattr(self, "norm1", None)
        if norm1 is not None:
            out = norm1(out)
        out = F.relu(out)
        out = self.conv2(out)
        norm2 = getattr(self, "norm2", None)
        if norm2 is not None:
            out = norm2(out)

        if self.attn_layer is not None:
            out = self.attn_layer(out)

        out = out + identity
        return F.relu(out)


class BottleneckBlock(nn.Module):
    """
    Bottleneck block for deeper ResNet architectures.
    """

    def __init__(
        self,
        in_channels,
        base_filters,
        stride=1,
        conv_shortcut=True,
        attention=None,
        conv_layer=nn.Conv2d,
        norm_type=None,
    ):
        """
        Initialize the BottleneckBlock module.

        Parameters
        ----------
        in_channels : int
            Number of input feature channels.
        base_filters : int
            Base number of filters (expanded to 4x at output).
        stride : int, optional
            Stride size for downsampling convolution (default: 1).
        conv_shortcut : bool, optional
            Whether to use a projection 1x1 convolution in the shortcut connection (default: True).
        attention : dict or None, optional
            Configuration dictionary for attention mechanism (default: None).
        conv_layer : callable, optional
            Convolution layer class to use (default: nn.Conv2d).
        norm_type : str or None, optional
            Optional normalization layer ('batchnorm' or 'groupnorm', default: None).
        """
        super().__init__()
        self.conv_shortcut = conv_shortcut
        self.attention_config = attention

        # Shortcut connection
        if conv_shortcut:
            self.shortcut = conv_layer(
                in_channels, 4 * base_filters, kernel_size=1, stride=stride, bias=False
            )
            self.norm_shortcut = _make_norm(norm_type, 4 * base_filters)
        else:
            self.shortcut = nn.Identity()
            self.norm_shortcut = None
        # Main branch convolutions matching Keras layout:
        self.conv1 = conv_layer(
            in_channels, base_filters, kernel_size=1, stride=stride, bias=False
        )
        self.norm1 = _make_norm(norm_type, base_filters)
        # Keras _2_conv is 3x3 spatial convolution with stride=1 (since stride is handled in _1_conv)
        self.conv2 = conv_layer(
            base_filters, base_filters, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.norm2 = _make_norm(norm_type, base_filters)
        # Keras _3_conv restores channels back to 4 * base_filters
        self.conv3 = conv_layer(
            base_filters, 4 * base_filters, kernel_size=1, bias=False
        )
        self.norm3 = _make_norm(norm_type, 4 * base_filters)
        # Setup the attention mechanism
        self.setup_attention(4 * base_filters)

    def setup_attention(self, channels):
        """
        Initialize and configure the attention mechanism for the block.

        Parameters
        ----------
        channels : int
            The number of feature channels to apply attention on.
        """
        self.attn_layer = None
        if self.attention_config:
            mech = self.attention_config["mechanism"]
            ratio = self.attention_config.get("reduction_ratio", 16)
            if mech == "Dual-SE":
                self.attn_layer = DualSqueezeExciteBlock(
                    in_channels=channels, ratio=ratio
                )
            elif mech == "Channel-SE":
                self.attn_layer = ChannelSqueezeExciteBlock(
                    in_channels=channels, ratio=ratio
                )
            elif mech == "Spatial-SE":
                self.attn_layer = SpatialSqueezeExciteBlock(in_channels=channels)

    def forward(self, x):
        """
        Perform the forward pass of the neural network.

        Parameters
        ----------
        x : torch.Tensor
            The input tensor.

        Returns
        -------
        torch.Tensor
            The output tensor after processing.
        """
        identity = self.shortcut(x)
        norm_shortcut = getattr(self, "norm_shortcut", None)
        if norm_shortcut is not None:
            identity = norm_shortcut(identity)

        # Matches Keras sequence: conv1 (with stride) -> norm1 -> relu -> conv2 -> norm2 -> relu -> conv3 -> norm3
        out = self.conv1(x)
        norm1 = getattr(self, "norm1", None)
        if norm1 is not None:
            out = norm1(out)
        out = F.relu(out)
        out = self.conv2(out)
        norm2 = getattr(self, "norm2", None)
        if norm2 is not None:
            out = norm2(out)
        out = F.relu(out)
        out = self.conv3(out)
        norm3 = getattr(self, "norm3", None)
        if norm3 is not None:
            out = norm3(out)

        if self.attn_layer:
            out = self.attn_layer(out)

        out = out + identity
        return F.relu(out)


class PyTorchResNet(ResNet, PyTorchConvBackend):
    """
    ``PyTorchResNet`` is a residual neural network model implemented in PyTorch.
    """

    def __init__(self, input_shape, tasks, config=None, parent=None, **kwargs):
        """
        Initialize the PyTorchResNet model component.

        Parameters
        ----------
        input_shape : tuple
            Input image tensor dimensions (channels, height, width).
        tasks : list of str
            List of target prediction tasks.
        config : traitlets.config.Config, optional
            Configuration specified by config file or cmdline arguments.
        parent : ctapipe.core.Component or ctapipe.core.Tool, optional
            Parent component in hierarchy.
        **kwargs : dict, optional
            Additional keyword arguments.
        """
        super().__init__(tasks=tasks, config=config, parent=parent, **kwargs)

        # Build PyTorch backbone and track final out_features channel size
        self.backbone_model, out_features = self._build_backbone(input_shape)
        # Build the fully connected head
        self.logits_head = build_fully_connect_pytorch_head(
            out_features, self.head_layers, self.head_activation_function, tasks
        )
        # Unify into our structural pipeline wrapper module
        self.model = FullModelPipeline(self.backbone_model, self.logits_head)

    def _build_backbone(self, input_shape):
        """
        Construct the feature extraction backbone of the network.

        Parameters
        ----------
        input_shape : tuple
            The shape of the input image tensor (channels, height, width).

        Returns
        -------
        tuple
            A tuple containing the constructed nn.Module backbone and the number of output channels.
        """
        in_channels = input_shape[0]
        modules = []

        # Initial Zero Padding
        if getattr(self, "init_padding", 0) > 0:
            modules.append(nn.ZeroPad2d(self.init_padding))

        # Initial Conv Layer
        if getattr(self, "init_layer", None) is not None:
            out_ch = self.init_layer["filters"]
            k_size = self.init_layer["kernel_size"]
            stride = self.init_layer["strides"]
            padding = k_size // 2

            modules.append(
                self._conv_layer(
                    in_channels,
                    out_ch,
                    kernel_size=k_size,
                    stride=stride,
                    padding=padding,
                    bias=True,  # Match Keras default bias if applicable
                )
            )
            modules.append(nn.ReLU())
            in_channels = out_ch

        # Initial Max Pooling
        if getattr(self, "init_max_pool", None) is not None:
            p_size = self.init_max_pool["size"]
            p_stride = self.init_max_pool["strides"]
            modules.append(
                self._pool_layer(kernel_size=p_size, stride=p_stride, padding=0)
            )

        # Assemble Stacked Residual Architecture blocks
        res_blocks, final_channels = self._stacked_res_blocks(
            in_channels,
            architecture=self.architecture,
            residual_block_type=self.residual_block_type,
            attention=self.attention,
        )
        modules.extend(res_blocks)

        # Perform global 2D average pooling
        modules.append(nn.AdaptiveAvgPool2d((1, 1)))
        modules.append(nn.Flatten(start_dim=1))

        return nn.Sequential(*modules), final_channels

    def _stacked_res_blocks(
        self, in_channels, architecture, residual_block_type, attention
    ):
        """
        Assemble the full sequence of residual blocks for the ResNet architecture.

        This method iterates over the network architecture configuration, grouping
        blocks by their output filter sizes and downsampling strides. It uses
        `_stack_fn` to create each stack of blocks and maintains the current channel count.

        Parameters
        ----------
        in_channels : int
            Number of input channels to the first block.
        architecture : list of dict
            A list specifying the configuration (filters, blocks) for each layer block stack.
        residual_block_type : str
            The type of residual block to use ('basic' or 'bottleneck').
        attention : dict or None
            Configuration dictionary for the attention mechanism, if any.

        Returns
        -------
        list of nn.Module
            The list of instantiated residual blocks.
        int
            The final number of output channels after all blocks.
        """
        blocks_list = []
        current_channels = in_channels

        filters_list = [layer["filters"] for layer in architecture]
        blocks_count = [layer["blocks"] for layer in architecture]

        # First layer block sequence (stride=1)
        blocks_list.extend(
            self._stack_fn(
                current_channels,
                filters_list[0],
                blocks_count[0],
                residual_block_type,
                stride=1,
                attention=attention,
            )
        )

        multiplier = 4 if residual_block_type == "bottleneck" else 1
        current_channels = filters_list[0] * multiplier

        # Subsequent downsampling levels (stride=2)
        for filters, blocks in zip(filters_list[1:], blocks_count[1:]):
            blocks_list.extend(
                self._stack_fn(
                    current_channels,
                    filters,
                    blocks,
                    residual_block_type,
                    stride=2,
                    attention=attention,
                )
            )
            current_channels = filters * multiplier

        return blocks_list, current_channels

    def _stack_fn(
        self,
        in_channels,
        filters,
        blocks,
        residual_block_type,
        stride=2,
        attention=None,
        norm_type=None,
    ):
        """
        Create a stack of identical residual blocks for a specific layer in the ResNet.

        The first block in the stack is responsible for adapting the channel dimensions
        and spatial resolution (via stride). The subsequent blocks maintain the same
        dimensions and stride (stride=1).

        Parameters
        ----------
        in_channels : int
            Number of input channels to the stack.
        filters : int
            Base number of filters for the blocks (bottleneck blocks expand this by 4x).
        blocks : int
            The number of blocks to instantiate in this stack.
        residual_block_type : str
            The type of residual block ('basic' or 'bottleneck').
        stride : int, default=2
            The stride used in the first block for downsampling.
        attention : dict or None
            Configuration dictionary for the attention mechanism.
        norm_type : str or None, optional
            Optional normalization layer ('batchnorm' or 'groupnorm', default: None).

        Returns
        -------
        list of nn.Module
            A list containing the constructed residual blocks for this stack.
        """
        stack = []
        # Bottleneck blocks expand channels by 4x; Basic blocks do not expand.
        multiplier = 4 if residual_block_type == "bottleneck" else 1
        out_channels = filters * multiplier

        def build_block(in_c, s):
            """
            Construct a single residual block configured for this level of the ResNet.
            """
            # Only use a conv shortcut if channels change or if downsampling (stride > 1)
            needs_shortcut = (in_c != out_channels) or (s != 1)
            if residual_block_type == "basic":
                return BasicBlock(
                    in_channels=in_c,
                    out_channels=filters,
                    stride=s,
                    conv_shortcut=needs_shortcut,
                    attention=attention,
                    conv_layer=self._conv_layer,
                    norm_type=norm_type,
                )
            else:
                return BottleneckBlock(
                    in_channels=in_c,
                    base_filters=filters,
                    stride=s,
                    conv_shortcut=needs_shortcut,
                    attention=attention,
                    conv_layer=self._conv_layer,
                    norm_type=norm_type,
                )

        # First block transition
        stack.append(build_block(in_channels, s=stride))

        # Remaining blocks in the layer
        for _ in range(1, blocks):
            stack.append(build_block(out_channels, s=1))

        return stack


class CrossBranchGate2d(nn.Module):
    """Bidirectional residual channel cross-gating between charge and timing streams."""

    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        self.channels = int(channels)
        hidden = max(1, (2 * self.channels) // reduction)
        self.gate_mlp = nn.Sequential(
            nn.Linear(2 * self.channels, hidden),
            nn.SiLU(),
            nn.Linear(hidden, 2 * self.channels),
        )
        # Initialize output projection to zero so cross-gating starts at identity.
        nn.init.zeros_(self.gate_mlp[-1].weight)
        nn.init.zeros_(self.gate_mlp[-1].bias)

    def forward(
        self, a: torch.Tensor, b: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Modulate feature maps ``a`` and ``b`` with coupled residual channel gates."""
        ga = F.adaptive_avg_pool2d(a, (1, 1)).flatten(1)
        gb = F.adaptive_avg_pool2d(b, (1, 1)).flatten(1)
        da, db = self.gate_mlp(torch.cat([ga, gb], dim=1)).chunk(2, dim=1)
        scale_a = (1.0 + torch.tanh(da)).unsqueeze(-1).unsqueeze(-1)
        scale_b = (1.0 + torch.tanh(db)).unsqueeze(-1).unsqueeze(-1)
        return a * scale_a, b * scale_b


class GatedBimodalFusion2d(nn.Module):
    """Fuse charge and timing 2D feature maps via gated_concat, concat, or add."""

    def __init__(
        self,
        in_channels_a: int,
        in_channels_b: int,
        out_channels: int,
        fusion_type: str = "gated_concat",
        norm_type: str | None = "batchnorm",
        reduction: int = 8,
        conv_layer=nn.Conv2d,
    ):
        super().__init__()
        self.fusion_type = fusion_type
        self.in_channels_a = int(in_channels_a)
        self.in_channels_b = int(in_channels_b)
        self.out_channels = int(out_channels)
        use_bias = norm_type is None

        if fusion_type == "gated_concat":
            total_in = self.in_channels_a + self.in_channels_b
            hidden = max(1, total_in // reduction)
            self.gate_mlp = nn.Sequential(
                nn.Linear(total_in, hidden),
                nn.SiLU(),
                nn.Linear(hidden, total_in),
            )
            # Zero-init so 2 * sigmoid(0) == 1.0 preserves balanced branches at epoch 0.
            nn.init.zeros_(self.gate_mlp[-1].weight)
            nn.init.zeros_(self.gate_mlp[-1].bias)
            self.proj = conv_layer(
                total_in, self.out_channels, kernel_size=1, bias=use_bias
            )
        elif fusion_type == "concat":
            self.gate_mlp = None
            self.proj = conv_layer(
                self.in_channels_a + self.in_channels_b,
                self.out_channels,
                kernel_size=1,
                bias=use_bias,
            )
        elif fusion_type == "add":
            self.gate_mlp = None
            self.proj_a = (
                conv_layer(
                    self.in_channels_a, self.out_channels, kernel_size=1, bias=use_bias
                )
                if self.in_channels_a != self.out_channels
                else None
            )
            self.proj_b = (
                conv_layer(
                    self.in_channels_b, self.out_channels, kernel_size=1, bias=use_bias
                )
                if self.in_channels_b != self.out_channels
                else None
            )
            self.proj = conv_layer(
                self.out_channels, self.out_channels, kernel_size=1, bias=use_bias
            )
        else:
            raise ValueError(f"Unsupported fusion_type: {fusion_type!r}")

        self.norm = _make_norm(norm_type, self.out_channels)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        """Fuse branch feature maps ``a`` and ``b`` into ``out_channels`` channels."""
        if self.fusion_type == "gated_concat":
            joint = torch.cat([a, b], dim=1)
            pooled = F.adaptive_avg_pool2d(joint, (1, 1)).flatten(1)
            gates = (
                (2.0 * torch.sigmoid(self.gate_mlp(pooled))).unsqueeze(-1).unsqueeze(-1)
            )
            out = self.proj(joint * gates)
        elif self.fusion_type == "concat":
            out = self.proj(torch.cat([a, b], dim=1))
        else:
            pa = self.proj_a(a) if self.proj_a is not None else a
            pb = self.proj_b(b) if self.proj_b is not None else b
            out = self.proj(pa + pb)

        if self.norm is not None:
            out = self.norm(out)
        return F.relu(out)


class DualBackboneResNetBackbone(nn.Module):
    """Twin-stream ResNet backbone for charge and timing + activity-mask processing."""

    def __init__(
        self,
        charge_channels: list[int],
        timing_channels: list[int],
        charge_stem: nn.Module,
        timing_stem: nn.Module,
        charge_stages: nn.ModuleList,
        timing_stages: nn.ModuleList,
        cross_gates: nn.ModuleList | None,
        fusion: GatedBimodalFusion2d,
        shared_stages: nn.ModuleList,
        append_activity_mask: bool = True,
        activity_threshold: float = 1e-5,
    ):
        super().__init__()
        self.register_buffer(
            "charge_idx", torch.tensor(charge_channels, dtype=torch.long)
        )
        self.register_buffer(
            "timing_idx", torch.tensor(timing_channels, dtype=torch.long)
        )
        self.charge_stem = charge_stem
        self.timing_stem = timing_stem
        self.charge_stages = charge_stages
        self.timing_stages = timing_stages
        self.cross_gates = cross_gates
        self.fusion = fusion
        self.shared_stages = shared_stages
        self.append_activity_mask = bool(append_activity_mask)
        self.activity_threshold = float(activity_threshold)
        self.same_channel_count = len(charge_channels) == len(timing_channels)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.flatten = nn.Flatten(start_dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Split ``x`` into charge/timing branches, fuse, pool, and flatten."""
        x_charge = torch.index_select(x, 1, self.charge_idx)
        x_timing = torch.index_select(x, 1, self.timing_idx)
        if self.append_activity_mask:
            active = x_charge > self.activity_threshold
            if not self.same_channel_count:
                active = active.any(dim=1, keepdim=True)
            x_timing = torch.cat([x_timing, active.to(dtype=x.dtype)], dim=1)

        a = self.charge_stem(x_charge)
        b = self.timing_stem(x_timing)

        for idx, (stage_a, stage_b) in enumerate(
            zip(self.charge_stages, self.timing_stages)
        ):
            a = stage_a(a)
            b = stage_b(b)
            if self.cross_gates is not None:
                a, b = self.cross_gates[idx](a, b)

        out = self.fusion(a, b)
        for stage in self.shared_stages:
            out = stage(out)
        return self.flatten(self.pool(out))


class PyTorchDualBackboneResNet(DualBackboneResNet, PyTorchConvBackend):
    """
    ``PyTorchDualBackboneResNet`` implements the improved twin-stream ResNet in PyTorch.
    """

    def __init__(self, input_shape, tasks, config=None, parent=None, **kwargs):
        super().__init__(
            tasks=tasks,
            config=config,
            parent=parent,
            **kwargs,
        )
        self.backbone_model, out_features = self._build_backbone(input_shape)
        self.logits_head = build_fully_connect_pytorch_head(
            out_features, self.head_layers, self.head_activation_function, tasks
        )
        pointing_mlp = (
            PointingConditioner(self.pointing_dim, out_features)
            if self.use_pointing
            else None
        )
        self.model = FullModelPipeline(
            self.backbone_model, self.logits_head, pointing_mlp=pointing_mlp
        )

    def _build_branch_stem(self, branch_in_channels: int) -> tuple[nn.Module, int]:
        """Build symmetric stem (padding + initial conv + norm/relu + optional pool)."""
        modules = []
        in_c = branch_in_channels
        if self.init_padding > 0:
            modules.append(nn.ZeroPad2d(self.init_padding))
        if self.init_layer is not None:
            out_ch = self.init_layer["filters"]
            k_size = self.init_layer["kernel_size"]
            stride = self.init_layer["strides"]
            use_bias = self.norm_type is None
            conv_kwargs = dict(
                kernel_size=k_size,
                stride=stride,
                bias=use_bias,
            )
            if self.conv_backend != "hexagdly":
                conv_kwargs["padding"] = 0 if self.init_padding > 0 else k_size // 2
            modules.append(self._conv_layer(in_c, out_ch, **conv_kwargs))
            stem_norm = _make_norm(self.norm_type, out_ch)
            if stem_norm is not None:
                modules.append(stem_norm)
            modules.append(nn.ReLU(inplace=True))
            in_c = out_ch
        if self.init_max_pool is not None:
            modules.append(
                self._pool_layer(
                    kernel_size=self.init_max_pool["size"],
                    stride=self.init_max_pool["strides"],
                    padding=0,
                )
            )
        return nn.Sequential(*modules), in_c

    def _build_stage_list(
        self,
        in_channels: int,
        stages_cfg: list[dict],
        first_stride: int,
    ) -> tuple[nn.ModuleList, int]:
        """Build a list of residual stages from ``stages_cfg``."""
        stages = nn.ModuleList()
        current_c = in_channels
        multiplier = 4 if self.residual_block_type == "bottleneck" else 1
        for i, stage_cfg in enumerate(stages_cfg):
            stride = first_stride if i == 0 else 2
            stack = PyTorchResNet._stack_fn(
                self,
                current_c,
                stage_cfg["filters"],
                stage_cfg["blocks"],
                self.residual_block_type,
                stride=stride,
                attention=self.attention,
                norm_type=self.norm_type,
            )
            stages.append(nn.Sequential(*stack))
            current_c = stage_cfg["filters"] * multiplier
        return stages, current_c

    def _build_backbone(self, input_shape):
        """Construct the twin-stream PyTorch backbone and return ``(backbone, out_features)``."""
        charge_channels, timing_channels = self._resolve_channel_splits(input_shape[0])
        charge_in_c = len(charge_channels)
        mask_extra = (
            (charge_in_c if charge_in_c == len(timing_channels) else 1)
            if self.append_activity_mask
            else 0
        )
        timing_in_c = len(timing_channels) + mask_extra

        charge_stem, c_a = self._build_branch_stem(charge_in_c)
        timing_stem, c_b = self._build_branch_stem(timing_in_c)

        charge_stages, branch_out_c = self._build_stage_list(
            c_a, self.branch_architecture, first_stride=1
        )
        timing_stages, _ = self._build_stage_list(
            c_b, self.branch_architecture, first_stride=1
        )

        multiplier = 4 if self.residual_block_type == "bottleneck" else 1
        cross_gates = (
            nn.ModuleList(
                [
                    CrossBranchGate2d(stage_cfg["filters"] * multiplier)
                    for stage_cfg in self.branch_architecture
                ]
            )
            if self.cross_gating
            else None
        )

        fusion_out_c = (
            self.fusion_filters if self.fusion_filters is not None else branch_out_c
        )
        fusion = GatedBimodalFusion2d(
            in_channels_a=branch_out_c,
            in_channels_b=branch_out_c,
            out_channels=fusion_out_c,
            fusion_type=self.fusion_type,
            norm_type=self.norm_type,
            conv_layer=self._conv_layer,
        )

        shared_stages, final_out_c = self._build_stage_list(
            fusion_out_c, self.architecture, first_stride=2
        )

        backbone = DualBackboneResNetBackbone(
            charge_channels=charge_channels,
            timing_channels=timing_channels,
            charge_stem=charge_stem,
            timing_stem=timing_stem,
            charge_stages=charge_stages,
            timing_stages=timing_stages,
            cross_gates=cross_gates,
            fusion=fusion,
            shared_stages=shared_stages,
            append_activity_mask=self.append_activity_mask,
        )
        return backbone, final_out_c


class PyTorchLoadedModel(LoadedModel):
    """
    ``PyTorchLoadedModel`` is a pre-trained PyTorch model wrapper.

    This class loads a pre-trained PyTorch ``nn.Module`` object directly from disk
    and uses its backbone and feature representation.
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
        Initialize the PyTorchLoadedModel component.

        Parameters
        ----------
        input_shape : tuple
            Input image tensor dimensions (channels, height, width).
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

        # 1. Load object directly from disk
        loaded_object = torch.load(
            self.load_model_from, map_location="cpu", weights_only=False
        )

        # Extract model and check config if it's a checkpoint dictionary
        if isinstance(loaded_object, dict) and "model" in loaded_object:
            saved_config = loaded_object.get("ctlearn_config", {})
            current_config = dict(self.config) if self.config else {}

            if "DLDataReader" in saved_config and "DLDataReader" in current_config:
                for key, saved_val in saved_config["DLDataReader"].items():
                    current_val = current_config["DLDataReader"].get(key)
                    if current_val is not None and current_val != saved_val:
                        raise ValueError(
                            f"Configuration mismatch: The model was trained with DLDataReader.{key}={saved_val}, "
                            f"but you are trying to load it with {key}={current_val}. "
                            "Adjust the configuration to match."
                        )
            loaded_object = loaded_object["model"]

        # 2. Strict validation: ensure the loaded object is an nn.Module
        if not isinstance(loaded_object, nn.Module):
            raise TypeError(
                f"Expected a PyTorch 'nn.Module' object at '{self.load_model_from}', "
                f"but got '{type(loaded_object).__name__}'. "
                "Ensure the model was saved via 'torch.save(model, path)' rather than 'torch.save(model.state_dict(), path)'."
            )

        self.loaded_model = loaded_object

        # 3. Extract backbone and feature depth
        self.backbone_model, out_features = self._build_backbone(input_shape)

        # 4. Construct output pipeline
        if self.overwrite_head:
            self.logits_head = build_fully_connect_pytorch_head(
                out_features, self.head_layers, self.head_activation_function, tasks
            )
            self.model = FullModelPipeline(self.backbone_model, self.logits_head)
        else:
            self.model = self.loaded_model

    def _build_backbone(self, input_shape):
        """
        Extract the backbone from the loaded nn.Module and set parameter trainability.

        Parameters
        ----------
        input_shape : tuple
            Shape of the input data (channels, height, width).

        Returns
        -------
        backbone_model : nn.Module
            PyTorch module representing the backbone.
        out_features : int
            Number of output feature channels from the backbone.
        """
        # Extract backbone attribute if present, otherwise use full model
        if hasattr(self.loaded_model, "backbone"):
            backbone_model = self.loaded_model.backbone
        else:
            backbone_model = self.loaded_model

        # Configure parameter trainability
        for param in backbone_model.parameters():
            param.requires_grad = self.trainable_backbone

        # Extract output dimensions for head construction
        if hasattr(self.loaded_model, "head") and hasattr(
            self.loaded_model.head, "heads"
        ):
            first_head = next(iter(self.loaded_model.head.heads.values()))
            out_features = first_head[0].in_features
        else:
            out_features = self.head_layers[self.tasks[0]][0]

        return backbone_model, out_features
