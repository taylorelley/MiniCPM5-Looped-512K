"""
Load the shipped MiniCPM5 Q4_K_M GGUF as a PyTorch *student* base for LoopV3 training.

Why: the edge build runs Q4_K_M + sidecar, and the primary teacher is stock BF16 (plan D6). A BF16 student
would be identical to the teacher at init (identity adapter), so the distillation loss and its gradient
would be exactly zero. Training on the dequantised Q4_K_M weights gives a non-zero signal from step one
(the quantisation gap) and fits the adapter to the weights it will run on.

Memory (2x RTX 5090 plan, D9): routed experts (~13.6B params) stay packed in GGML Q4_K/Q6_K blocks on the GPU
(~8 GB) and are dequantised one layer at a time inside the forward; everything else (~1.3B params) is
dequantised once to BF16 (~2.6 GB).

Tensor layout (from the fork's conversion/minicpm.py):
  blk.N.attn_q / attn_gate   per-head split of HF q_proj (= q_gate_proj): rows [q_h(d), g_h(d)] per head
  blk.N.ffn_{gate,up,down}_exps   [E, out, in] stacks of HF experts.N.{gate,up,down}_proj
  no RoPE permutation (NeoX layout kept).
"""
from __future__ import annotations

import json
import os
from typing import Dict, Optional

import numpy as np
import torch
import torch.nn as nn

QK = 256
Q4_K_BYTES = 144   # d f16, dmin f16, scales[12], qs[128]
Q6_K_BYTES = 210   # ql[128], qh[64], scales[16] int8, d f16


# --------------------------------------------------------------------------------------------------
# dequantisation (torch, any device). blocks: uint8 [N, bytes] -> float32 [N, 256]
# --------------------------------------------------------------------------------------------------
def _f16(b: torch.Tensor) -> torch.Tensor:
    return b.contiguous().view(torch.float16).float()


def dequant_q4_k(blocks: torch.Tensor) -> torch.Tensor:
    b = blocks.reshape(-1, Q4_K_BYTES)
    d = _f16(b[:, 0:2])                                   # [N,1]
    dmin = _f16(b[:, 2:4])
    q = b[:, 4:16].to(torch.int32)                        # scales[12]
    sc = torch.empty(b.shape[0], 8, dtype=torch.int32, device=b.device)
    mn = torch.empty_like(sc)
    sc[:, :4] = q[:, 0:4] & 63
    mn[:, :4] = q[:, 4:8] & 63
    sc[:, 4:] = (q[:, 8:12] & 0xF) | ((q[:, 0:4] >> 6) << 4)
    mn[:, 4:] = (q[:, 8:12] >> 4) | ((q[:, 4:8] >> 6) << 4)
    qs = b[:, 16:144].to(torch.int32).view(-1, 4, 32)     # 4 groups of 32 bytes
    lo, hi = qs & 0xF, qs >> 4                            # [N,4,32] each
    vals = torch.stack([lo, hi], dim=2).reshape(-1, 8, 32).float()   # sub-blocks 0..7 of 32
    scale = d * sc.float()                                # [N,8]
    off = dmin * mn.float()
    return (vals * scale[:, :, None] - off[:, :, None]).reshape(-1, QK)


def dequant_q6_k(blocks: torch.Tensor) -> torch.Tensor:
    b = blocks.reshape(-1, Q6_K_BYTES)
    ql = b[:, 0:128].to(torch.int32).view(-1, 2, 64)      # two halves of 128 outputs
    qh = b[:, 128:192].to(torch.int32).view(-1, 2, 32)
    sc = b[:, 192:208].contiguous().view(torch.int8).float().view(-1, 2, 8)
    d = _f16(b[:, 208:210])                               # [N,1]
    l0, l1 = ql[:, :, :32], ql[:, :, 32:]
    q1 = ((l0 & 0xF) | (((qh >> 0) & 3) << 4)) - 32
    q2 = ((l1 & 0xF) | (((qh >> 2) & 3) << 4)) - 32
    q3 = ((l0 >> 4) | (((qh >> 4) & 3) << 4)) - 32
    q4 = ((l1 >> 4) | (((qh >> 6) & 3) << 4)) - 32
    q = torch.stack([q1, q2, q3, q4], dim=2).float()      # [N,2,4,32] (outputs l, l+32, l+64, l+96)
    # scale index for output j in a half: is = (j % 32) // 16 + 2 * (j // 32)
    s = sc.view(-1, 2, 4, 2)                              # [N,2,4(group),2(l//16)]
    s = s.repeat_interleave(16, dim=3)                    # [N,2,4,32]
    return (d[:, :, None, None] * s * q).reshape(-1, QK)


DEQUANT = {"Q4_K": (dequant_q4_k, Q4_K_BYTES), "Q6_K": (dequant_q6_k, Q6_K_BYTES)}


def dequant(packed: torch.Tensor, qtype: str, shape, dtype=torch.bfloat16) -> torch.Tensor:
    """packed: uint8 [..., rows, row_bytes]; shape: logical [..., rows, cols]."""
    fn, _ = DEQUANT[qtype]
    return fn(packed).to(dtype).reshape(shape)


# --------------------------------------------------------------------------------------------------
# packed routed experts
# --------------------------------------------------------------------------------------------------
class PackedExperts(nn.Module):
    """Holds Q4_K/Q6_K expert stacks and exposes HF-layout `gate_up_proj` / `down_proj` on access,
    so the stock transformers experts forward (grouped_mm etc.) runs unchanged."""

    def __init__(self, hf_experts: nn.Module, gate, up, down, dtype: torch.dtype = torch.bfloat16):
        super().__init__()
        # copy the non-parameter attributes the experts implementation reads
        internal = set(vars(nn.Module()).keys())
        for k, v in hf_experts.__dict__.items():
            if k not in internal:
                object.__setattr__(self, k, v)
        self._impl = type(hf_experts).forward
        self.act_fn = hf_experts.act_fn
        for k in ("_apply_gate", "_apply_post_expert_norm"):
            if hasattr(hf_experts, k):
                object.__setattr__(self, k, getattr(hf_experts, k).__func__.__get__(self))
        self.meta = {}
        for name, (arr, qtype, shape) in (("gate", gate), ("up", up), ("down", down)):
            self.register_buffer(f"{name}_q", arr, persistent=False)
            self.meta[name] = (qtype, tuple(shape))
        self.dtype = dtype              # must match the model's activation dtype

    def _w(self, name):
        qtype, shape = self.meta[name]
        return dequant(getattr(self, f"{name}_q"), qtype, shape, self.dtype)

    @property
    def gate_up_proj(self):
        return torch.cat([self._w("gate"), self._w("up")], dim=1)          # [E, 2I, H]

    @property
    def down_proj(self):
        return self._w("down")                                            # [E, H, I]

    def forward(self, hidden_states, top_k_index, top_k_weights):
        return self._impl(self, hidden_states, top_k_index, top_k_weights)


# --------------------------------------------------------------------------------------------------
# GGUF -> HF mapping
# --------------------------------------------------------------------------------------------------
def _tensor_bytes(t) -> torch.Tensor:
    a = np.asarray(t.data)
    return torch.from_numpy(np.ascontiguousarray(a).view(np.uint8))


def _logical_shape(t):
    return tuple(int(x) for x in reversed([int(s) for s in t.shape]))  # GGUF ne is reversed


def read_tensor(t, dtype=torch.bfloat16) -> torch.Tensor:
    """Dequantise one GGUF tensor fully to `dtype` in HF (row-major [out, in]) layout."""
    q = t.tensor_type.name
    shape = _logical_shape(t)
    if q in ("F32", "F16", "BF16"):
        return torch.from_numpy(np.array(t.data)).to(dtype).reshape(shape)
    return dequant(_tensor_bytes(t), q, shape, dtype)


def gguf_hf_names(li: int, dense: bool) -> Dict[str, str]:
    p, h = f"blk.{li}.", f"model.layers.{li}."
    m = {p + "attn_norm.weight": h + "input_layernorm.weight",
         p + "ffn_norm.weight": h + "post_attention_layernorm.weight",
         p + "attn_k.weight": h + "self_attn.k_proj.weight",
         p + "attn_v.weight": h + "self_attn.v_proj.weight",
         p + "attn_output.weight": h + "self_attn.o_proj.weight"}
    if dense:
        for g, n in (("ffn_gate", "gate_proj"), ("ffn_up", "up_proj"), ("ffn_down", "down_proj")):
            m[p + g + ".weight"] = h + f"mlp.{n}.weight"
    else:
        m[p + "ffn_gate_inp.weight"] = h + "mlp.gate.weight"
        m[p + "exp_probs_b.bias"] = h + "mlp.gate.e_score_correction_bias"
        for g, n in (("ffn_gate_shexp", "gate_proj"), ("ffn_up_shexp", "up_proj"), ("ffn_down_shexp", "down_proj")):
            m[p + g + ".weight"] = h + f"mlp.shared_experts.{n}.weight"
    return m


def merge_q_gate(q: torch.Tensor, g: torch.Tensor, n_head: int) -> torch.Tensor:
    """Inverse of the converter's split: HF q_gate_proj rows are [q_h(d), g_h(d)] per head."""
    d = q.shape[0] // n_head
    return torch.cat([q.view(n_head, d, -1), g.view(n_head, d, -1)], dim=1).reshape(2 * n_head * d, -1)


def load_student_from_gguf(gguf_path: str, config_path: str, device="cpu", dtype=torch.bfloat16,
                           layers: Optional[range] = None, experts_implementation: Optional[str] = None):
    """Build a MiniCPM5MoeForCausalLM whose weights come from the GGUF.
    config_path: directory or config.json of openbmb/MiniCPM5-15B-A2.5B (only the config is read).
    layers: restrict to the first N layers (tests); default all.
    Routed experts stay packed; call .to(device) is NOT supported afterwards (buffers are placed here)."""
    from gguf import GGUFReader
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(config_path if os.path.isdir(config_path) else os.path.dirname(config_path))
    if layers is not None:
        cfg.num_hidden_layers = len(layers)
    if experts_implementation:
        cfg._experts_implementation = experts_implementation
    with torch.device("meta"):
        model = AutoModelForCausalLM.from_config(cfg, dtype=dtype)
    r = GGUFReader(gguf_path)
    T = {t.name: t for t in r.tensors}
    n_head = cfg.num_attention_heads
    sd = {"model.embed_tokens.weight": read_tensor(T["token_embd.weight"], dtype),
          "model.norm.weight": read_tensor(T["output_norm.weight"], dtype),
          "lm_head.weight": read_tensor(T["output.weight"], dtype)}
    for li in range(cfg.num_hidden_layers):
        mlp = model.model.layers[li].mlp
        dense = not hasattr(mlp, "gate")
        for gn, hn in gguf_hf_names(li, dense).items():
            sd[hn] = read_tensor(T[gn], torch.float32 if hn.endswith("e_score_correction_bias") else dtype)
        sd[f"model.layers.{li}.self_attn.q_gate_proj.weight"] = merge_q_gate(
            read_tensor(T[f"blk.{li}.attn_q.weight"], dtype), read_tensor(T[f"blk.{li}.attn_gate.weight"], dtype), n_head)
    model.load_state_dict({k: v.to(device) for k, v in sd.items()}, strict=False, assign=True)
    for li in range(cfg.num_hidden_layers):
        mlp = model.model.layers[li].mlp
        if not hasattr(mlp, "gate"):
            continue
        parts = []
        for g in ("gate", "up", "down"):
            t = T[f"blk.{li}.ffn_{g}_exps.weight"]
            parts.append((_tensor_bytes(t).to(device), t.tensor_type.name, _logical_shape(t)))
        mlp.experts = PackedExperts(mlp.experts, *parts, dtype=dtype)
    # remaining meta tensors = non-persistent buffers (rotary inv_freq): rebuild on device
    with torch.device(device):
        model.model.rotary_emb = type(model.model.rotary_emb)(config=cfg)
    leftovers = [n for n, p in list(model.named_parameters()) + list(model.named_buffers()) if p.is_meta]
    if leftovers:
        raise RuntimeError(f"unfilled tensors: {leftovers[:8]}")
    for p in model.parameters():
        p.requires_grad_(False)
    return model.eval()
