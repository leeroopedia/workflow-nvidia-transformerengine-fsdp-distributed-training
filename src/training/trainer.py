"""
FP8 training loop with FSDP.

Implements the training loop that runs the forward pass inside
te.autocast for FP8 precision, with standard PyTorch backward
and optimizer steps.
"""

import logging
from typing import Optional

import torch
import torch.distributed as dist
import transformer_engine.pytorch as te
from transformer_engine.common.recipe import Format, DelayedScaling

from src.utils.config import Config
from src.utils.logging import dist_print

logger = logging.getLogger(__name__)


class Trainer:
    """Runs the FP8 training loop on an FSDP-wrapped TE model.

    Args:
        model: FSDP-wrapped model.
        cfg: Full training configuration.
        process_group: NCCL process group for FP8 amax reductions.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        cfg: Config,
        process_group: dist.ProcessGroup,
    ) -> None:
        self.model = model
        self.cfg = cfg
        self.process_group = process_group

        # FP8 recipe
        format_map = {"hybrid": Format.HYBRID}
        fp8_format = format_map.get(cfg.fp8.format.lower(), Format.HYBRID)
        self.fp8_recipe = DelayedScaling(
            fp8_format=fp8_format,
            amax_history_len=cfg.fp8.amax_history_len,
            amax_compute_algo=cfg.fp8.amax_compute_algo,
        )
        self.fp8_enabled = cfg.fp8.enabled

        # Optimizer (must be created after FSDP wrapping)
        self.optimizer = torch.optim.Adam(
            model.parameters(), lr=cfg.training.learning_rate
        )

    def train(self) -> None:
        """Run the full training loop.

        Generates random input batches, runs forward/backward with FP8
        autocast, and updates parameters. Reports timing and memory stats.
        """
        cfg = self.cfg
        hidden_size = cfg.model.hidden_size
        verbose = cfg.logging.verbose

        # Memory profiling setup
        if cfg.profiling.memory:
            torch.cuda.memory._record_memory_history(max_entries=100000)
        else:
            torch.cuda.reset_peak_memory_stats()
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            start_event.record()

        dist_print(f"Starting training: {cfg.training.num_iters} iterations", verbose)

        for i in range(cfg.training.num_iters):
            # Generate random input: [seq_length, batch_size, hidden_size]
            x = torch.rand(
                cfg.training.seq_length,
                cfg.training.batch_size,
                hidden_size,
                dtype=cfg.training.torch_dtype,
                device="cuda",
            )

            # Forward pass with FP8 autocast
            with te.autocast(
                enabled=self.fp8_enabled,
                recipe=self.fp8_recipe,
                amax_reduction_group=self.process_group,
            ):
                y = self.model(x)
                loss = y.sum()

            # Backward pass and optimizer step (outside autocast)
            loss.backward()
            self.optimizer.step()
            self.optimizer.zero_grad(set_to_none=True)
            del x

        # Report stats
        if cfg.profiling.memory:
            local_rank = int(torch.cuda.current_device())
            output_file = cfg.profiling.output_file or f"gpu{local_rank}_memory_profile"
            torch.cuda.memory._dump_snapshot(f"{output_file}.pickle")
            torch.cuda.memory._record_memory_history(enabled=None)
            dist_print(f"Memory profile saved to {output_file}.pickle", verbose)
        else:
            end_event.record()
            torch.cuda.synchronize()
            peak_mem = torch.cuda.max_memory_allocated()
            train_time = start_event.elapsed_time(end_event) / 1000.0
            dist_print(f"Training Time: {train_time:.3f}s")
            dist_print(f"Avg. Iter. Time: {train_time / cfg.training.num_iters:.3f}s")
            dist_print(f"Peak Memory Use: {peak_mem * 1e-6:.1f}MBs")

        dist_print("Training complete.")
