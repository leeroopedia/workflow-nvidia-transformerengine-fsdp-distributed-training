"""
Distributed-aware logging utilities.

Provides rank-aware printing so that by default only rank 0 outputs
messages, with an option to print from all ranks.
"""

import os
import logging

logger = logging.getLogger(__name__)


def get_local_rank() -> int:
    """Get the local rank from the environment."""
    return int(os.getenv("LOCAL_RANK", "0"))


def dist_print(text: str, all_ranks: bool = False) -> None:
    """Print a message with GPU rank prefix.

    Args:
        text: Message to print.
        all_ranks: If True, print from all ranks. Otherwise only rank 0.
    """
    local_rank = get_local_rank()
    if local_rank == 0 or all_ranks:
        print(f"[GPU-{local_rank}] {text}")
