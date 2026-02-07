"""
Distributed environment initialization.

Sets up torch.distributed with NCCL backend and creates a
CudaRNGStatesTracker for deterministic dropout during activation
checkpointing recomputation.
"""

import os
import logging

import torch
import torch.distributed as dist
import transformer_engine.pytorch as te

logger = logging.getLogger(__name__)

# Module-level RNG tracker, initialized once per process
_CUDA_RNG_STATES_TRACKER: te.distributed.CudaRNGStatesTracker = None


def get_cuda_rng_tracker() -> te.distributed.CudaRNGStatesTracker:
    """Return the global CudaRNGStatesTracker instance.

    This is passed to TE modules and activation checkpointing so that
    dropout masks are correctly regenerated during backward recomputation.

    Returns:
        The initialized CudaRNGStatesTracker.

    Raises:
        RuntimeError: If called before init_distributed().
    """
    if _CUDA_RNG_STATES_TRACKER is None:
        raise RuntimeError(
            "CudaRNGStatesTracker not initialized. Call init_distributed() first."
        )
    return _CUDA_RNG_STATES_TRACKER


def init_distributed(seed: int = 1234) -> int:
    """Initialize the distributed environment and RNG tracker.

    Sets up the NCCL process group, assigns the local GPU, and creates
    a CudaRNGStatesTracker with a 'model-parallel-rng' state.

    Args:
        seed: Random seed for PyTorch and CUDA RNG.

    Returns:
        The local rank of this process.
    """
    global _CUDA_RNG_STATES_TRACKER

    local_rank = int(os.getenv("LOCAL_RANK", "0"))
    world_size = int(os.getenv("WORLD_SIZE", "1"))

    # Set seeds for reproducibility
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)

    # Initialize process group
    dist.init_process_group(backend="nccl")
    torch.cuda.set_device(local_rank)

    # Create RNG state tracker for activation checkpointing
    _CUDA_RNG_STATES_TRACKER = te.distributed.CudaRNGStatesTracker()
    _CUDA_RNG_STATES_TRACKER.add("model-parallel-rng", seed)

    logger.info(
        "Distributed initialized: rank=%d, world_size=%d", local_rank, world_size
    )
    return local_rank
