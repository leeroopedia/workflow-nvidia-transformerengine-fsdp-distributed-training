# NVIDIA Transformer Engine: FSDP Distributed Training

> Train large Transformer models across multiple GPUs using PyTorch FSDP with FP8 precision via NVIDIA Transformer Engine.

## Overview

### What is this?

This workflow demonstrates how to combine NVIDIA Transformer Engine (TE) with PyTorch's Fully Sharded Data Parallel (FSDP) strategy for distributed training. It takes a stack of TE Transformer layers and distributes them across GPUs so that model parameters, gradients, and optimizer states are sharded — reducing per-GPU memory consumption while enabling FP8 mixed-precision training.

### Why use this?

Training large Transformer models on a single GPU is often impossible due to memory constraints. FSDP shards the entire model state across data-parallel workers, but combining it with FP8 precision requires careful integration between the sharding strategy and the quantization context. This workflow handles that integration, including:

- Deferred initialization on a "meta" device so the full model never materializes on a single GPU
- TE-specific FSDP buffer sharding via `prepare_te_modules_for_fsdp`
- Correct RNG state tracking for activation checkpointing with FP8

### When to use this?

Use this workflow when:

- Your model or its optimizer states exceed single-GPU memory
- You want to maximize training throughput across a multi-GPU node
- You want FP8 precision (Hopper/Ada/Blackwell GPUs) combined with data parallelism

**Example use cases:**
- Pre-training a multi-billion parameter Transformer on a single 8-GPU node
- Fine-tuning a large language model with FSDP sharding for memory efficiency
- Benchmarking FP8 vs BF16 training throughput on NVIDIA Hopper GPUs

---

## Quick Start

### Prerequisites

- Python 3.10+
- PyTorch 2.1+
- NVIDIA GPU with CUDA 12.0+ (FP8 requires Hopper/Ada/Blackwell; use `--no-fp8` for older GPUs)
- NVIDIA Transformer Engine (`pip install transformer_engine[pytorch]`)
- NCCL (included with PyTorch CUDA builds)

### Installation

```bash
git clone https://github.com/leeroopedia/workflow-nvidia-transformerengine-fsdp-distributed-training.git
cd workflow-nvidia-transformerengine-fsdp-distributed-training
pip install -r requirements.txt
```

### Basic Usage

```bash
# Run on all available GPUs with default config
torchrun --standalone --nnodes=1 \
    --nproc-per-node=$(nvidia-smi -L | wc -l) \
    scripts/train.py --config config/default.yaml

# Run without FP8 (for GPUs without FP8 support, e.g. A100)
torchrun --standalone --nnodes=1 --nproc-per-node=4 \
    scripts/train.py --config config/default.yaml --no-fp8
```

---

## Project Structure

```
workflow-nvidia-transformerengine-fsdp-distributed-training/
├── README.md
├── requirements.txt
├── .gitignore
├── config/
│   └── default.yaml            # Default hyperparameters and settings
├── src/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   └── builder.py          # TE model construction (TransformerLayer stacking)
│   ├── distributed/
│   │   ├── __init__.py
│   │   ├── setup.py            # Process group init + CudaRNGStatesTracker
│   │   └── fsdp.py             # FSDP wrapping + activation checkpointing
│   ├── training/
│   │   ├── __init__.py
│   │   └── trainer.py          # FP8 training loop with autocast
│   └── utils/
│       ├── __init__.py
│       ├── config.py           # YAML config loading and validation
│       └── logging.py          # Rank-aware print utilities
└── scripts/
    └── train.py                # Main entry point (launched via torchrun)
```

**Why this structure?** The code is organized by responsibility: model construction, distributed setup, and the training loop are separated so each can be understood and modified independently. The `config/` directory externalizes hyperparameters from code, and `scripts/` provides the user-facing entry point.

---

## Configuration

All parameters are set in `config/default.yaml` and can be overridden via CLI flags.

### Key Parameters

| Parameter | Description | Default |
|-----------|-------------|---------|
| `model.num_heads` | Number of attention heads | `16` |
| `model.head_dim` | Dimension per head (hidden_size = num_heads * head_dim) | `128` |
| `model.num_layers` | Number of stacked TransformerLayer blocks | `3` |
| `training.batch_size` | Per-GPU batch size | `32` |
| `training.seq_length` | Input sequence length | `1048` |
| `training.num_iters` | Number of training iterations | `5` |
| `training.dtype` | Parameter data type (`bf16`, `fp16`, `fp32`) | `bf16` |
| `fp8.enabled` | Enable FP8 via `te.autocast` | `true` |
| `fp8.amax_history_len` | Delayed scaling history window | `32` |
| `fsdp.defer_init` | Use meta device for deferred init | `true` |
| `fsdp.te_fsdp` | Enable TE-specific FSDP buffer sharding | `true` |
| `checkpointing.enabled` | Enable activation checkpointing | `false` |

---

## Detailed Usage

### Step-by-Step Guide

The training workflow follows five steps:

1. **Initialize Distributed Environment** — Sets up the NCCL process group and a `CudaRNGStatesTracker` for deterministic dropout during activation checkpointing recomputation.

2. **Build Model** — Constructs `nn.Sequential` of `te.TransformerLayer` blocks. With deferred init (`device="meta"`), no GPU memory is allocated yet.

3. **Apply Activation Checkpointing** (optional) — Wraps layers with `te.distributed.checkpoint` to discard activations during forward and recompute them during backward.

4. **Wrap with FSDP** — Applies `FullyShardedDataParallel` with a `transformer_auto_wrap_policy`. Calls `prepare_te_modules_for_fsdp` for TE-specific buffer sharding.

5. **FP8 Training Loop** — Runs forward inside `te.autocast(recipe=DelayedScaling(...))`, then backward and optimizer step outside the autocast context.

### Advanced Options

```bash
# Deferred init disabled (full model allocated per GPU before FSDP shards)
torchrun --standalone --nnodes=1 --nproc-per-node=4 \
    scripts/train.py --config config/default.yaml --no-defer-init

# Enable activation checkpointing to reduce memory
torchrun --standalone --nnodes=1 --nproc-per-node=4 \
    scripts/train.py --config config/default.yaml --checkpoint

# Override model size from CLI
torchrun --standalone --nnodes=1 --nproc-per-node=8 \
    scripts/train.py --config config/default.yaml \
    --num-heads 32 --head-dim 128 --num-layers 12

# Print output from all ranks
torchrun --standalone --nnodes=1 --nproc-per-node=4 \
    scripts/train.py --config config/default.yaml --verbose
```

### Environment Variables

| Variable | Set By | Description |
|----------|--------|-------------|
| `LOCAL_RANK` | `torchrun` | GPU index for this process |
| `WORLD_SIZE` | `torchrun` | Total number of processes |
| `MASTER_ADDR` | `torchrun` | Address of the rank-0 node |
| `MASTER_PORT` | `torchrun` | Port for rank-0 rendezvous |

---

## References

- [NVIDIA Transformer Engine](https://github.com/NVIDIA/TransformerEngine) — Source library
- [TE FSDP Example](https://github.com/NVIDIA/TransformerEngine/tree/main/examples/pytorch/fsdp) — Original example this workflow is based on
- [PyTorch FSDP Documentation](https://pytorch.org/docs/stable/fsdp.html) — PyTorch FSDP API
- [FP8 Training with Transformer Engine](https://docs.nvidia.com/deeplearning/transformer-engine/user-guide/index.html) — TE User Guide

---

## License

This project is provided for educational and reference purposes. See the [NVIDIA Transformer Engine License](https://github.com/NVIDIA/TransformerEngine/blob/main/LICENSE) for the original source code license.
