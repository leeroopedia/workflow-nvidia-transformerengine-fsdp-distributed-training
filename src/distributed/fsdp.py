"""
FSDP wrapping and activation checkpointing for TE modules.

Handles wrapping TE models with PyTorch's FullyShardedDataParallel,
including the TE-specific preparation step and activation checkpointing
integration.
"""

import logging
from functools import partial
from typing import Optional

import torch
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel, MixedPrecision
from torch.distributed.fsdp.wrap import always_wrap_policy, transformer_auto_wrap_policy
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
    apply_activation_checkpointing,
    checkpoint_wrapper,
)

import transformer_engine.pytorch as te
from transformer_engine.pytorch.distributed import prepare_te_modules_for_fsdp

from src.utils.config import Config
from src.distributed.setup import get_cuda_rng_tracker
from src.models.builder import resolve_layer_type

logger = logging.getLogger(__name__)


def wrap_with_fsdp(
    model: torch.nn.Module,
    cfg: Config,
    process_group: dist.ProcessGroup,
) -> FullyShardedDataParallel:
    """Wrap a TE model with FSDP.

    Applies the correct auto-wrap policy based on the layer type,
    configures mixed precision, and calls prepare_te_modules_for_fsdp
    when TE-FSDP integration is enabled.

    Args:
        model: The TE model (nn.Sequential or single module).
        cfg: Full training configuration.
        process_group: The NCCL process group for FSDP.

    Returns:
        The FSDP-wrapped model.
    """
    layer_cls = resolve_layer_type(cfg.model.layer_type)

    # Choose wrapping policy
    if layer_cls == te.TransformerLayer:
        # TransformerLayer requires wrapping at layer boundaries
        wrap_policy = partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls={te.TransformerLayer},
        )
    else:
        wrap_policy = always_wrap_policy

    # Configure mixed precision
    mixed_precision = None
    if cfg.fsdp.mixed_precision:
        mixed_precision = MixedPrecision(
            param_dtype=cfg.training.torch_dtype,
            reduce_dtype=torch.float32,
        )

    logger.info("Wrapping model with FSDP (mixed_precision=%s)", mixed_precision is not None)

    fsdp_model = FullyShardedDataParallel(
        model,
        process_group=process_group,
        use_orig_params=True,
        mixed_precision=mixed_precision,
        auto_wrap_policy=wrap_policy,
    )

    # Apply activation checkpointing or TE-FSDP buffer sharding
    if cfg.checkpointing.enabled:
        checkpoint_cls = resolve_layer_type(cfg.checkpointing.layer_type)
        apply_fsdp_checkpointing(fsdp_model, blocks=checkpoint_cls)
        logger.info("Activation checkpointing enabled for %s", checkpoint_cls.__name__)
    elif cfg.fsdp.te_fsdp:
        prepare_te_modules_for_fsdp(fsdp_model)
        logger.info("TE-FSDP buffer sharding enabled")

    return fsdp_model


def apply_fsdp_checkpointing(
    model: FullyShardedDataParallel,
    blocks: type,
) -> None:
    """Apply activation checkpointing to specific layers in an FSDP model.

    Uses TE's distributed checkpoint function to ensure correct RNG state
    handling during activation recomputation.

    Args:
        model: The FSDP-wrapped model.
        blocks: The TE module class to apply checkpointing to.
    """
    wrapper = lambda m: checkpoint_wrapper(
        m,
        checkpoint_fn=te.distributed.checkpoint,
        use_reentrant=False,
        get_rng_state_tracker=get_cuda_rng_tracker,
    )
    check_fn = lambda submodule: isinstance(submodule, blocks)
    apply_activation_checkpointing(
        model, checkpoint_wrapper_fn=wrapper, check_fn=check_fn
    )
