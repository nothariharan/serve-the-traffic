"""The virtual clock: what each engine step would cost on a real GPU.

The stand-in model does the math so every token is real and checkable, but it is far too small
to have interesting timing. So the clock charges every step what it would cost to run the
*production model*, Qwen3-0.6B in fp16, on an NVIDIA T4. The cost model is the roofline from
the handbook, chapter 2:

    time = max(FLOPs / compute rate, bytes moved / memory bandwidth) + fixed step overhead

Read it. Tuning your server against it is the point. It is a model, though, not a T4: the
stretch task asks you to compare it with your own A2 measurements.

Sources: Qwen3-0.6B config.json on Hugging Face (28 layers, hidden 1024, 16 query heads, 8 KV
heads, head_dim 128, MLP 3072, vocab 151936, tied embeddings). T4 datasheet: 65 TFLOP/s fp16
tensor cores, 320 GB/s GDDR6, PCIe Gen3 x16. The "effective" fractions below are our modelling
assumptions, not measurements.
"""
from __future__ import annotations

from dataclasses import dataclass

# ---- the production model (Qwen3-0.6B, fp16) -------------------------------------------------
LAYERS, HIDDEN, Q_HEADS, KV_HEADS, HEAD_DIM, MLP, VOCAB = 28, 1024, 16, 8, 128, 3072, 151_936
BYTES = 2                                                      # fp16
PARAMS_PER_LAYER = (HIDDEN * Q_HEADS * HEAD_DIM                # W_q
                    + 2 * HIDDEN * KV_HEADS * HEAD_DIM         # W_k, W_v
                    + Q_HEADS * HEAD_DIM * HIDDEN              # W_o
                    + 3 * HIDDEN * MLP)                        # gate, up, down
BODY_PARAMS = LAYERS * PARAMS_PER_LAYER                        # ~440 M
EMBED_PARAMS = VOCAB * HIDDEN                                  # ~156 M, shared with the LM head
WEIGHT_BYTES = (BODY_PARAMS + EMBED_PARAMS) * BYTES            # ~1.19 GB, read once per step
KV_BYTES_PER_TOKEN = 2 * LAYERS * KV_HEADS * HEAD_DIM * BYTES  # 114,688 B = 112 KiB

# ---- the GPU (T4) ----------------------------------------------------------------------------
PEAK_FLOPS, PEAK_BW, PCIE = 65e12, 320e9, 16e9
EFF_FLOPS = 0.40 * PEAK_FLOPS        # assumption: big fp16 GEMMs reach ~40% of tensor-core peak
EFF_BW = 0.78 * PEAK_BW              # assumption: ~250 GB/s achieved
EFF_PCIE = 0.75 * PCIE               # assumption: ~12 GB/s host <-> device
STEP_OVERHEAD = 3e-3                 # assumption: scheduling + kernel launches, per step


@dataclass
class Cost:
    flops: float
    bytes: float
    seconds: float
    bound: str                       # "compute" or "memory"


def step_cost(seqs) -> Cost:
    """seqs: list of (start_pos, n_new_tokens) for every row in the step."""
    new = sum(n for _, n in seqs)
    flops = 2 * BODY_PARAMS * new                              # every new token goes through every layer
    flops += 2 * EMBED_PARAMS * len(seqs)                      # logits only for the last token of each row
    attn_pairs = sum(n * s + n * (n + 1) // 2 for s, n in seqs)   # (new token, earlier position) pairs
    flops += 4 * LAYERS * Q_HEADS * HEAD_DIM * attn_pairs      # QK^T and AV
    kv_read = sum(s + n for s, n in seqs) * KV_BYTES_PER_TOKEN
    kv_write = new * KV_BYTES_PER_TOKEN
    nbytes = WEIGHT_BYTES + kv_read + kv_write
    t_c, t_m = flops / EFF_FLOPS, nbytes / EFF_BW
    return Cost(flops, nbytes, max(t_c, t_m) + STEP_OVERHEAD, "compute" if t_c > t_m else "memory")


def copy_cost(n_blocks: int, block_size: int) -> float:
    """Copy blocks inside GPU memory (read + write)."""
    return 2 * n_blocks * block_size * KV_BYTES_PER_TOKEN / EFF_BW


def swap_cost(n_blocks: int, block_size: int) -> float:
    """Move blocks between GPU and host memory over PCIe (either direction)."""
    return n_blocks * block_size * KV_BYTES_PER_TOKEN / EFF_PCIE
