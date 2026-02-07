#!/usr/bin/env python3
"""
FSDP Distributed Training with NVIDIA Transformer Engine

Launches multi-GPU training of TE Transformer layers using PyTorch FSDP
with optional FP8 precision and activation checkpointing.

Usage:
    # Run on all GPUs with default config:
    torchrun --standalone --nnodes=1 --nproc-per-node=$(nvidia-smi -L | wc -l) \\
        scripts/train.py --config config/default.yaml

    # Run with deferred init disabled and FP8 off (for non-FP8 GPUs):
    torchrun --standalone --nnodes=1 --nproc-per-node=2 \\
        scripts/train.py --config config/default.yaml --no-fp8 --no-defer-init

    # Run with activation checkpointing:
    torchrun --standalone --nnodes=1 --nproc-per-node=4 \\
        scripts/train.py --config config/default.yaml --checkpoint
"""

import argparse
import logging
import sys
import os

# Ensure the project root is on the path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

import torch
import torch.distributed as dist

from src.utils.config import load_config
from src.utils.logging import dist_print
from src.distributed.setup import init_distributed, get_cuda_rng_tracker
from src.models.builder import build_model
from src.distributed.fsdp import wrap_with_fsdp
from src.training.trainer import Trainer

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to YAML configuration file. Uses defaults if not specified.",
    )
    # CLI overrides for common parameters
    parser.add_argument(
        "--batch-size", type=int, default=None, help="Override batch size."
    )
    parser.add_argument(
        "--seq-length", type=int, default=None, help="Override sequence length."
    )
    parser.add_argument(
        "--num-heads", type=int, default=None, help="Override number of attention heads."
    )
    parser.add_argument(
        "--head-dim", type=int, default=None, help="Override attention head dimension."
    )
    parser.add_argument(
        "--num-layers", type=int, default=None, help="Override number of layers."
    )
    parser.add_argument(
        "--num-iters", type=int, default=None, help="Override number of training iterations."
    )
    parser.add_argument(
        "--no-fp8",
        action="store_true",
        default=False,
        help="Disable FP8 precision (for GPUs without FP8 support, e.g. A100).",
    )
    parser.add_argument(
        "--no-defer-init",
        action="store_true",
        default=False,
        help="Disable deferred initialization (allocate full model before FSDP).",
    )
    parser.add_argument(
        "--checkpoint",
        action="store_true",
        default=False,
        help="Enable activation checkpointing for TransformerLayer.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        default=False,
        help="Print from all GPU ranks.",
    )
    return parser.parse_args()


def apply_cli_overrides(cfg, args: argparse.Namespace) -> None:
    """Apply command-line overrides to the loaded config."""
    if args.batch_size is not None:
        cfg.training.batch_size = args.batch_size
    if args.seq_length is not None:
        cfg.training.seq_length = args.seq_length
    if args.num_heads is not None:
        cfg.model.num_heads = args.num_heads
    if args.head_dim is not None:
        cfg.model.head_dim = args.head_dim
    if args.num_layers is not None:
        cfg.model.num_layers = args.num_layers
    if args.num_iters is not None:
        cfg.training.num_iters = args.num_iters
    if args.no_fp8:
        cfg.fp8.enabled = False
    if args.no_defer_init:
        cfg.fsdp.defer_init = False
    if args.checkpoint:
        cfg.checkpointing.enabled = True
    if args.verbose:
        cfg.logging.verbose = True


def main() -> None:
    args = parse_args()

    # Step 0: Load configuration
    cfg = load_config(args.config)
    apply_cli_overrides(cfg, args)

    # Step 1: Initialize distributed environment
    local_rank = init_distributed(seed=cfg.training.seed)
    world_size = int(os.getenv("WORLD_SIZE", "1"))
    dist_print(f"WORLD_SIZE = {world_size}")

    # Step 2: Build model from TE modules
    model = build_model(cfg, rng_tracker_fn=get_cuda_rng_tracker)

    pre_mem = torch.cuda.memory_allocated(device=f"cuda:{local_rank}") * 1e-6
    dist_print(f"Pre-FSDP memory use = {pre_mem:.1f}MiB")

    # Step 3 & 4: Wrap with FSDP (includes activation checkpointing if enabled)
    all_gpus = dist.new_group(backend="nccl")
    fsdp_model = wrap_with_fsdp(model, cfg, process_group=all_gpus)

    post_mem = torch.cuda.memory_allocated(device=f"cuda:{local_rank}") * 1e-6
    dist_print(f"Post-FSDP memory use = {post_mem:.1f}MiB")

    # Step 5: Run FP8 training loop
    trainer = Trainer(fsdp_model, cfg, process_group=all_gpus)
    trainer.train()

    # Cleanup
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
