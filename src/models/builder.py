"""
Model construction utilities for Transformer Engine modules.

Builds nn.Sequential models from stacked TE layers (TransformerLayer,
MultiheadAttention, LayerNormMLP, etc.) with support for deferred
initialization on the meta device.
"""

import logging
from typing import Callable, Dict, Tuple, Any

import torch
from torch import nn
import transformer_engine.pytorch as te

from src.utils.config import Config

logger = logging.getLogger(__name__)

# Mapping from string names to TE module classes
TE_LAYER_MAP: Dict[str, type] = {
    "linear": te.Linear,
    "layernorm": te.LayerNorm,
    "rmsnorm": te.RMSNorm,
    "layernormlinear": te.LayerNormLinear,
    "layernormmlp": te.LayerNormMLP,
    "multiheadattention": te.MultiheadAttention,
    "transformerlayer": te.TransformerLayer,
}


def resolve_layer_type(name: str) -> type:
    """Resolve a string layer name to a TE module class.

    Args:
        name: Layer type name (case-insensitive).

    Returns:
        The corresponding TE module class.

    Raises:
        ValueError: If the layer name is not recognized.
    """
    key = name.lower()
    if key not in TE_LAYER_MAP:
        raise ValueError(
            f"Unknown layer type '{name}'. Options: {list(TE_LAYER_MAP.keys())}"
        )
    return TE_LAYER_MAP[key]


def get_layer_args(
    cfg: Config,
    layer_cls: type,
    rng_tracker_fn: Callable,
) -> Tuple[tuple, dict]:
    """Compute positional and keyword arguments for constructing a TE layer.

    Args:
        cfg: Full training configuration.
        layer_cls: The TE module class to instantiate.
        rng_tracker_fn: Callable returning a CudaRNGStatesTracker.

    Returns:
        A (args, kwargs) tuple for the layer constructor.
    """
    hidden_size = cfg.model.hidden_size
    device = "cuda" if not cfg.fsdp.defer_init else "meta"

    layer_args: tuple = (hidden_size,)
    layer_kwargs: Dict[str, Any] = {
        "params_dtype": cfg.training.torch_dtype,
        "device": device,
        "get_rng_state_tracker": rng_tracker_fn,
    }

    if layer_cls in (te.Linear, te.LayerNormLinear, te.LayerNormMLP):
        ffn_hidden_size = (
            3 * hidden_size if cfg.model.num_layers == 1 else hidden_size
        )
        layer_args += (ffn_hidden_size,)
        layer_kwargs["bias"] = True
        if layer_cls == te.LayerNormMLP:
            layer_kwargs["seq_length"] = cfg.training.seq_length
    elif layer_cls == te.MultiheadAttention:
        layer_args += (cfg.model.num_heads,)
        layer_kwargs["fuse_qkv_params"] = True
        layer_kwargs["input_layernorm"] = True
    elif layer_cls == te.TransformerLayer:
        layer_args += (3 * hidden_size, cfg.model.num_heads)
        layer_kwargs["fuse_qkv_params"] = True
        layer_kwargs["seq_length"] = cfg.training.seq_length

    return layer_args, layer_kwargs


def build_model(
    cfg: Config,
    rng_tracker_fn: Callable,
) -> nn.Module:
    """Build a model from stacked TE layers.

    Constructs an nn.Sequential of TE modules according to the config.
    Supports deferred initialization (meta device) when cfg.fsdp.defer_init
    is True, meaning no GPU memory is allocated until FSDP shards the model.

    Args:
        cfg: Full training configuration.
        rng_tracker_fn: Callable returning a CudaRNGStatesTracker.

    Returns:
        An nn.Module (nn.Sequential for multi-layer, single module otherwise).
    """
    layer_cls = resolve_layer_type(cfg.model.layer_type)
    layer_args, layer_kwargs = get_layer_args(cfg, layer_cls, rng_tracker_fn)

    device_desc = "meta (deferred)" if cfg.fsdp.defer_init else "cuda"
    logger.info(
        "Building model: %d x %s (hidden_size=%d, device=%s)",
        cfg.model.num_layers,
        layer_cls.__name__,
        cfg.model.hidden_size,
        device_desc,
    )

    if cfg.model.num_layers > 1:
        layers = []
        for i in range(cfg.model.num_layers):
            kw = dict(layer_kwargs)
            if layer_cls in (te.MultiheadAttention, te.TransformerLayer):
                kw["layer_number"] = i + 1
            layers.append(layer_cls(*layer_args, **kw))
        model = nn.Sequential(*layers)
    else:
        model = layer_cls(*layer_args, **layer_kwargs)

    return model
