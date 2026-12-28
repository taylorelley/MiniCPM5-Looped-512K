#!/usr/bin/env python3
"""
`.loopbin` v3 container for LoopV3 (Dory2.0-style per-request dynamic loops).

Same container as v1/v2 (see adapter_format.py): MAGIC "MCPMLOOP", u32 version, u32 meta_len,
JSON meta {config, tensors[]}, zero pad to 64 B, then raw little-endian FP32 tensor blobs.
Only the version (3), the config schema and the tensor names differ. v1/v2 loaders reject
version 3 ("Unsupported version"), and this loader rejects v1/v2.

Tensor naming (= LoopV3Model.adapter_state() keys; ℓ = absolute layer index; linear weights are
PyTorch [out, in]; every "up"/output head is zero-initialised so the adapter starts at identity):
  cond.pe_inv_freq                     [d_cond/4]          sinusoidal frequencies for φ(τ), φ(κ)
  cond.mlp.{0,2}.{weight,bias}         [d_cond, d_cond]    c = MLP([φ(i/k), φ(k/K)])
  entry.alpha.{weight,bias}            [H, d_cond]         input re-injection weight α(c)      (zero)
  entry.gate_down.weight               [r_g, H]            token/channel update gate G(s̃)
  entry.gate_up.{weight,bias}          [H, r_g]                                                  (zero)
  entry.exit.{weight,bias}             [H, d_cond]         loop exit gate, β̂ = σ(G)⊙tanh(e(c))  (zero)
  layer.{ℓ}.heads_down.weight          [r_c, d_cond]
  layer.{ℓ}.heads_up.{weight,bias}     [n·H, r_c]          FiLM γ/δ (attn, ffn), ζ, [LoRA gate] (zero)
  layer.{ℓ}.lora_A.weight              [r, H]              gated low-rank correction (recurrent block)
  layer.{ℓ}.lora_B.weight              [H, r]                                                    (zero)
  layer.{ℓ}.router.{weight,bias}       [n_expert, d_cond]  router LOGIT bias (pre-sigmoid)       (zero)
  base_lora.{ℓ}.t.{t}.A.weight         [r, in]             LoRA on frozen base projection t       (random)
  base_lora.{ℓ}.t.{t}.B.weight         [out, r]            t ∈ q_gate,k,v,o,mlp_gate,mlp_up,mlp_down (zero)
                                                           mlp_* = shared expert (MoE layers) or dense MLP
"""

from __future__ import annotations

import json
import struct
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Dict

import numpy as np

MAGIC = b"MCPMLOOP"
VERSION_V3 = 3


@dataclass
class LoopV3Config:
    hidden_size: int = 2048
    model_layers: int = 28
    n_expert: int = 160
    loop_start: int = 12          # recurrent block = layers [loop_start, loop_end)
    loop_end: int = 18
    k_max: int = 4                # K: largest supported loop count (κ = k / K)
    d_cond: int = 256             # loop-conditioning vector size
    rank_cond: int = 32           # bottleneck of the per-layer conditioning heads
    rank_lora: int = 32           # rank of the gated low-rank correction (0 = off)
    rank_gate: int = 32           # rank of the token/channel update gate G
    norm_groups: int = 16         # per-head grouped RMS (head_dim = H / norm_groups)
    cond_output_block: bool = True    # condition layers [loop_end, model_layers) on c_k
    output_block_lora: bool = False   # gated LoRA also on output-block layers
    router_cond: bool = True          # c-conditioned router *logit* bias (differentiable)
    kv_mode_trained: str = "per_loop" # "per_loop" | "last_loop_chunked"
    base_lora_rank: int = 0           # LoRA on frozen base weights (attention + shared/dense MLP); 0 = off
    base_lora_layers: str = "recurrent"   # "recurrent" | "all"  (which layers get base LoRA)
    loop_enabled: bool = True         # False: no-loop control artifact (base LoRA only; loop tensors unused)
    rms_eps: float = 1e-6
    notes: str = ""

    @property
    def core_len(self) -> int:
        return self.loop_end - self.loop_start

    def conditioned_layers(self) -> list[int]:
        ls = list(range(self.loop_start, self.loop_end))
        if self.cond_output_block:
            ls += list(range(self.loop_end, self.model_layers))
        return ls

    def validate(self) -> None:
        assert 0 < self.loop_start < self.loop_end <= self.model_layers
        assert self.k_max >= 1
        assert self.d_cond % 4 == 0, "d_cond must be divisible by 4 (two sinusoidal embeddings)"
        assert self.hidden_size % self.norm_groups == 0
        assert self.kv_mode_trained in ("per_loop", "last_loop_chunked", "first_loop")
        assert self.base_lora_layers in ("recurrent", "all")
        assert self.base_lora_rank >= 0


def save_loopv3(path: str | Path, cfg: LoopV3Config, tensors: Dict[str, np.ndarray]) -> Path:
    cfg.validate()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    directory, blobs, offset = [], [], 0
    for name in sorted(tensors):
        a = np.ascontiguousarray(tensors[name], dtype=np.float32)
        raw = a.tobytes()
        directory.append({"name": name, "shape": list(a.shape), "offset": offset, "nbytes": len(raw)})
        blobs.append(raw)
        offset += len(raw)
    meta: Dict[str, Any] = {"config": asdict(cfg), "tensors": directory}
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    pad = (64 - ((16 + len(meta_bytes)) % 64)) % 64
    with open(path, "wb") as f:
        f.write(MAGIC)
        f.write(struct.pack("<II", VERSION_V3, len(meta_bytes)))
        f.write(meta_bytes)
        f.write(b"\x00" * pad)
        for b in blobs:
            f.write(b)
    return path


def load_loopv3(path: str | Path) -> tuple[LoopV3Config, Dict[str, np.ndarray]]:
    with open(path, "rb") as f:
        if f.read(8) != MAGIC:
            raise ValueError(f"{path}: bad magic")
        ver, meta_len = struct.unpack("<II", f.read(8))
        if ver != VERSION_V3:
            raise ValueError(f"{path}: version {ver} is not a LoopV3 adapter (use adapter_format.py for v1/v2)")
        meta = json.loads(f.read(meta_len).decode("utf-8"))
        pad = (64 - ((16 + meta_len) % 64)) % 64
        f.seek(pad, 1)
        payload = f.read()
    valid = {fl.name for fl in fields(LoopV3Config)}
    cfg = LoopV3Config(**{k: v for k, v in meta["config"].items() if k in valid})
    cfg.validate()
    tensors: Dict[str, np.ndarray] = {}
    for e in meta["tensors"]:
        s = e["offset"]
        tensors[e["name"]] = np.frombuffer(payload[s:s + e["nbytes"]], dtype=np.float32).reshape(e["shape"]).copy()
    return cfg, tensors


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Inspect a .loopbin v3 adapter")
    ap.add_argument("path")
    a = ap.parse_args()
    c, t = load_loopv3(a.path)
    print(json.dumps(asdict(c), indent=2))
    n = 0
    for k, v in t.items():
        n += v.size
        print(f"  {k:34s} {str(list(v.shape)):18s} l2={np.linalg.norm(v):.5f}")
    print(f"params={n:,}  fp32={n * 4 / 2**20:.2f} MiB  fp16={n * 2 / 2**20:.2f} MiB")
