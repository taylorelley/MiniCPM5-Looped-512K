#!/usr/bin/env python3
"""
LoopV3 reference implementation: Dory2.0-style per-request dynamic loops on a frozen MiniCPM5-MoE.

Spec: docs/DYNAMIC_LOOP_PLAN.md §1. Summary (H = hidden size, K = k_max):

    h_in = Input(x)                                  layers [0, a), unconditioned
    c_i  = MLP([φ(i/k), φ(k/K)])
    s_0  = h_in
    loop i = 1..k:
        s̃_i = s_0                                    (i == 1, exact identity)
        s̃_i = rms_match(s_{i-1}, h_in) + α(c_i)⊙h_in (i >= 2)
        r_i = Recurrent(s̃_i; c_i)                   layers [a, b) with FiLM, gated LoRA, router logit bias
        s_i = r_i                                    (i == 1)
        s_i = s_{i-1} + β̂_i⊙(r_i − s_{i-1}),  β̂_i = σ(G(grms(s̃_i)))⊙tanh(e(c_i))   (i >= 2)
    logits = LMHead(Norm(Output(s_k; c_k)))          layers [b, L), FiLM on c_k

Every adapter output head is zero-initialised, so at step 0 every k reproduces the stock model
exactly in `per_loop` mode (unit test U1).

KV semantics (docs/DYNAMIC_LOOP_PLAN.md D1/D2). Attention is computed explicitly over a KV store,
and the sequence is processed in chunks:
  * per_loop  : each recurrent layer keeps a separate cache per loop index.
  * last_loop : one cache per layer. Inside a chunk, loop i attends to [earlier chunks' FINAL-loop
                K/V] + [this chunk's loop-i K/V]; when the chunk finishes, its final-loop K/V are
                committed. With chunk_size = n_ubatch for the prompt and chunk_size = 1 for decode,
                this mirrors the llama.cpp runtime (minicpm5-moe.cpp). With one chunk covering the
                whole sequence, last_loop == per_loop.
  * first_loop: (proposed third mode) loops i >= 2 only compute queries and attend to the loop-1
                K/V of every token, so one cache per layer, chunking-invariant, trainable exactly in
                parallel, identical to stock at init, and the committed cache equals the k=1 cache.
Rows of a batch may request different k (tensor `k`); rows with i > k_row keep their state
(β̂ = 0) and, in last_loop, commit the K/V of loop k_row.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from loopv3_format import LoopV3Config, load_loopv3, save_loopv3

try:  # transformers >= 5.x ships MiniCPM5-MoE natively
    from transformers.models.minicpm5_moe.modeling_minicpm5_moe import apply_rotary_pos_emb
except Exception:  # pragma: no cover
    def _rotate_half(x):
        x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
        return torch.cat((-x2, x1), dim=-1)

    def apply_rotary_pos_emb(q, k, cos, sin, unsqueeze_dim=1):
        cos, sin = cos.unsqueeze(unsqueeze_dim), sin.unsqueeze(unsqueeze_dim)
        return q * cos + _rotate_half(q) * sin, k * cos + _rotate_half(k) * sin


# --------------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------------
def _rot_half(x: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2:]
    return torch.cat((-x2, x1), dim=-1)


def grouped_rms(x: torch.Tensor, groups: int, eps: float) -> torch.Tensor:
    """Per-group RMS, shape [..., groups, 1]."""
    xg = x.float().reshape(*x.shape[:-1], groups, x.shape[-1] // groups)
    return torch.sqrt(xg.pow(2).mean(-1, keepdim=True) + eps)


def grouped_rms_norm(x: torch.Tensor, groups: int, eps: float) -> torch.Tensor:
    xg = x.float().reshape(*x.shape[:-1], groups, x.shape[-1] // groups)
    return (xg / grouped_rms(x, groups, eps)).reshape(x.shape)


def grouped_rms_match(x: torch.Tensor, ref: torch.Tensor, groups: int, eps: float) -> torch.Tensor:
    """Rescale x so each head-group has the RMS of the same group in ref."""
    xg = x.float().reshape(*x.shape[:-1], groups, x.shape[-1] // groups)
    scale = grouped_rms(ref, groups, eps) / grouped_rms(x, groups, eps)
    return (xg * scale).reshape(x.shape)


def _zeros_(lin: nn.Linear) -> nn.Linear:
    nn.init.zeros_(lin.weight)
    if lin.bias is not None:
        nn.init.zeros_(lin.bias)
    return lin


# --------------------------------------------------------------------------------------------------
# adapter modules
# --------------------------------------------------------------------------------------------------
class LoopConditioner(nn.Module):
    """c = MLP([φ(τ), φ(κ)]),  τ = i/k (progress),  κ = k/K (budget),  φ = sinusoidal."""

    def __init__(self, d_cond: int, k_max: int):
        super().__init__()
        n = d_cond // 4
        self.k_max = k_max
        self.register_buffer("pe_inv_freq", torch.exp(torch.linspace(0.0, math.log(1000.0), n)), persistent=True)
        self.mlp = nn.Sequential(nn.Linear(d_cond, d_cond), nn.SiLU(), nn.Linear(d_cond, d_cond))

    def phi(self, x: torch.Tensor) -> torch.Tensor:
        a = x.float()[:, None] * self.pe_inv_freq[None, :]
        return torch.cat([a.sin(), a.cos()], dim=-1)

    def forward(self, i: int, k: torch.Tensor) -> torch.Tensor:
        """i: loop index (1-based, scalar); k: [B] requested loop counts. Returns [B, d_cond]."""
        k = k.float()
        tau = torch.full_like(k, float(i)) / k
        kappa = k / float(self.k_max)
        return self.mlp(torch.cat([self.phi(tau), self.phi(kappa)], dim=-1))


class LayerCond(nn.Module):
    """Per-layer conditioning: FiLM on both pre-norms, output scale, gated LoRA, router logit bias."""

    N_FILM = 5  # γ_attn, δ_attn, γ_ffn, δ_ffn, ζ

    def __init__(self, cfg: LoopV3Config, lora: bool, router: bool):
        super().__init__()
        H = cfg.hidden_size
        self.H = H
        self.has_lora = lora and cfg.rank_lora > 0
        n_out = (self.N_FILM + (1 if self.has_lora else 0)) * H
        self.heads_down = nn.Linear(cfg.d_cond, cfg.rank_cond, bias=False)
        nn.init.normal_(self.heads_down.weight, std=1.0 / math.sqrt(cfg.d_cond))
        self.heads_up = _zeros_(nn.Linear(cfg.rank_cond, n_out, bias=True))
        if self.has_lora:
            self.lora_A = nn.Linear(H, cfg.rank_lora, bias=False)
            nn.init.normal_(self.lora_A.weight, std=1.0 / math.sqrt(H))
            self.lora_B = _zeros_(nn.Linear(cfg.rank_lora, H, bias=False))
        self.router = _zeros_(nn.Linear(cfg.d_cond, cfg.n_expert, bias=True)) if router else None

    def heads(self, c: torch.Tensor) -> Dict[str, torch.Tensor]:
        """c: [B, d_cond] -> dict of [B, 1, H] tensors."""
        out = self.heads_up(self.heads_down(c))[:, None, :]
        parts = out.split(self.H, dim=-1)
        d = {"ga": parts[0], "da": parts[1], "gf": parts[2], "df": parts[3], "zeta": parts[4]}
        if self.has_lora:
            d["lg"] = parts[5]
        if self.router is not None:
            d["router"] = self.router(c)[:, None, :]
        return d


class LowRank(nn.Module):
    """ΔW x = B(A x), A random, B zero (identity at init)."""

    def __init__(self, d_in: int, d_out: int, r: int):
        super().__init__()
        self.A = nn.Linear(d_in, r, bias=False)
        nn.init.normal_(self.A.weight, std=1.0 / math.sqrt(d_in))
        self.B = _zeros_(nn.Linear(r, d_out, bias=False))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.B(self.A(x.to(self.A.weight.dtype))).to(x.dtype)


class BaseLoRA(nn.Module):
    """LoRA on one frozen base layer: attention projections + shared-expert (or dense) MLP."""

    def __init__(self, base_layer: nn.Module, r: int):
        super().__init__()
        at = base_layer.self_attn
        t = {}
        for name, lin in (("q_gate", at.q_gate_proj), ("k", at.k_proj), ("v", at.v_proj), ("o", at.o_proj)):
            t[name] = LowRank(lin.in_features, lin.out_features, r)
        mlp = base_layer.mlp
        dense = mlp.shared_experts if hasattr(mlp, "gate") else mlp
        for name, lin in (("mlp_gate", dense.gate_proj), ("mlp_up", dense.up_proj), ("mlp_down", dense.down_proj)):
            t[name] = LowRank(lin.in_features, lin.out_features, r)
        self.t = nn.ModuleDict(t)


class EntryUpdate(nn.Module):
    """Input re-injection weight α(c), token/channel gate G(s̃), loop exit gate e(c)."""

    def __init__(self, cfg: LoopV3Config):
        super().__init__()
        H = cfg.hidden_size
        self.alpha = _zeros_(nn.Linear(cfg.d_cond, H))
        self.gate_down = nn.Linear(H, cfg.rank_gate, bias=False)
        nn.init.normal_(self.gate_down.weight, std=1.0 / math.sqrt(H))
        self.gate_up = _zeros_(nn.Linear(cfg.rank_gate, H))
        self.exit = _zeros_(nn.Linear(cfg.d_cond, H))


# --------------------------------------------------------------------------------------------------
# KV store
# --------------------------------------------------------------------------------------------------
@dataclass
class KVStore:
    """Committed K/V per key, each [B, n_kv_heads, S, head_dim]."""
    kv: Dict[tuple, Tuple[torch.Tensor, torch.Tensor]] = field(default_factory=dict)
    n_past: int = 0

    def get(self, key):
        return self.kv.get(key)

    def append(self, key, k: torch.Tensor, v: torch.Tensor):
        old = self.kv.get(key)
        if old is None:
            self.kv[key] = (k, v)
        else:
            self.kv[key] = (torch.cat([old[0], k], dim=2), torch.cat([old[1], v], dim=2))


@dataclass
class LoopStats:
    beta_mean: List[float] = field(default_factory=list)       # per loop i >= 2
    step_rel: List[float] = field(default_factory=list)        # ‖s_i − s_{i−1}‖ / ‖s_{i−1}‖ per loop i >= 2
    router_entropy: List[float] = field(default_factory=list)  # mean normalised expert-load entropy per loop


# --------------------------------------------------------------------------------------------------
# main wrapper
# --------------------------------------------------------------------------------------------------
class LoopV3Model(nn.Module):
    def __init__(self, base: nn.Module, cfg: LoopV3Config, freeze_base: bool = True):
        super().__init__()
        cfg.validate()
        bc = base.config
        assert cfg.hidden_size == bc.hidden_size and cfg.model_layers == bc.num_hidden_layers
        assert cfg.n_expert == bc.n_routed_experts
        self.cfg = cfg
        self.base = base
        if freeze_base:
            for p in self.base.parameters():
                p.requires_grad_(False)
        self.cond = LoopConditioner(cfg.d_cond, cfg.k_max)
        self.entry = EntryUpdate(cfg)
        layer = {}
        for li in range(cfg.loop_start, cfg.loop_end):
            sparse = hasattr(base.model.layers[li].mlp, "gate")
            layer[str(li)] = LayerCond(cfg, lora=True, router=cfg.router_cond and sparse)
        if cfg.cond_output_block:
            for li in range(cfg.loop_end, cfg.model_layers):
                layer[str(li)] = LayerCond(cfg, lora=cfg.output_block_lora, router=False)
        self.layer = nn.ModuleDict(layer)
        bl = {}
        if cfg.base_lora_rank > 0:
            lis = range(cfg.loop_start, cfg.loop_end) if cfg.base_lora_layers == "recurrent" else range(cfg.model_layers)
            for li in lis:
                bl[str(li)] = BaseLoRA(base.model.layers[li], cfg.base_lora_rank)
        self.base_lora = nn.ModuleDict(bl)
        self.gradient_checkpointing = False
        self._lora_on = True
        self.place()

    # ---------------------------------------------------------------- device placement
    def _dev(self, li: int) -> torch.device:
        return self.base.model.layers[li].input_layernorm.weight.device

    def place(self) -> "LoopV3Model":
        """Put each adapter part on the device of the base layer it modifies (multi-GPU layer split).
        Call again after moving the base model."""
        for name, mod in self.layer.items():
            mod.to(self._dev(int(name)))
        for name, mod in self.base_lora.items():
            mod.to(self._dev(int(name)))
        self.cond.to(self._dev(self.cfg.loop_start))
        self.entry.to(self._dev(self.cfg.loop_start))
        return self

    def loop_parameters(self):
        """v3 loop adapter only (conditioning, entry/update, per-layer heads)."""
        return [p for n, p in self.named_parameters() if n.startswith(("cond.", "entry.", "layer."))]

    def base_lora_parameters(self):
        return [p for n, p in self.named_parameters() if n.startswith("base_lora.")]

    def _bl(self, li: int, name: str, x: torch.Tensor):
        """LoRA delta for base projection `name` of layer li, or None."""
        if not self._lora_on:
            return None
        mod = self.base_lora[str(li)] if str(li) in self.base_lora else None
        return mod.t[name](x) if mod is not None else None

    def _proj(self, li: int, name: str, lin: nn.Linear, x: torch.Tensor) -> torch.Tensor:
        y = lin(x)
        d = self._bl(li, name, x)
        return y if d is None else y + d

    # ---------------------------------------------------------------- adapter (de)serialisation
    @property
    def loop_enabled(self) -> bool:
        """False: base LoRA only, no loop/conditioning (no-loop control run). Persisted in the .loopbin config."""
        return self.cfg.loop_enabled

    @loop_enabled.setter
    def loop_enabled(self, v: bool) -> None:
        self.cfg.loop_enabled = bool(v)

    def adapter_state(self) -> Dict[str, torch.Tensor]:
        return {k: v for k, v in self.state_dict().items() if not k.startswith("base.")}

    def save_adapter(self, path) -> None:
        save_loopv3(path, self.cfg, {k: v.detach().float().cpu().numpy() for k, v in self.adapter_state().items()})

    def load_adapter(self, path) -> None:
        cfg, tensors = load_loopv3(path)
        assert cfg == self.cfg or _same_shape_cfg(cfg, self.cfg), "adapter config mismatch"
        sd = {k: torch.from_numpy(np.asarray(v)) for k, v in tensors.items()}
        want = self.adapter_state()
        missing, unexpected = sorted(set(want) - set(sd)), sorted(set(sd) - set(want))
        bad = [k for k in set(sd) & set(want) if tuple(sd[k].shape) != tuple(want[k].shape)]
        if missing or unexpected or bad:                 # checked before anything is copied: model left unchanged
            raise ValueError(f"adapter mismatch: missing={missing} unexpected={unexpected} shape={sorted(bad)}")
        self.load_state_dict(sd, strict=False)
        self.loop_enabled = cfg.loop_enabled

    def adapter_parameters(self):
        return [p for n, p in self.named_parameters() if not n.startswith("base.")]

    # ---------------------------------------------------------------- base-layer primitives
    def _attn(self, li: int, x: torch.Tensor, cos, sin, prefix, pos0: int, cur_kv=None):
        """Explicit gated attention of layer li. Returns (out, k_new, v_new).
        cur_kv: reuse these K/V for the current chunk instead of projecting x (first_loop mode)."""
        attn = self.base.model.layers[li].self_attn
        B, T, _ = x.shape
        d = attn.head_dim
        q, g = self._proj(li, "q_gate", attn.q_gate_proj, x).view(B, T, -1, 2 * d).chunk(2, dim=-1)
        q = q.transpose(1, 2)
        g = g.reshape(B, T, -1)
        if cur_kv is None:
            k = self._proj(li, "k", attn.k_proj, x).view(B, T, -1, d).transpose(1, 2)
            v = self._proj(li, "v", attn.v_proj, x).view(B, T, -1, d).transpose(1, 2)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
        else:
            k, v = cur_kv
            q = q * cos.unsqueeze(1) + _rot_half(q) * sin.unsqueeze(1)
        if prefix is not None:
            K, V = torch.cat([prefix[0], k], dim=2), torch.cat([prefix[1], v], dim=2)
        else:
            K, V = k, v
        S = K.shape[2]
        qpos = torch.arange(pos0, pos0 + T, device=x.device)[:, None]
        kpos = torch.arange(S, device=x.device)[None, :] + (pos0 + T - S)
        mask = kpos <= qpos
        n_rep = q.shape[1] // K.shape[1]
        Kr = K.repeat_interleave(n_rep, dim=1) if n_rep > 1 else K
        Vr = V.repeat_interleave(n_rep, dim=1) if n_rep > 1 else V
        o = F.scaled_dot_product_attention(q, Kr, Vr, attn_mask=mask, scale=attn.scaling)
        o = o.transpose(1, 2).reshape(B, T, -1) * torch.sigmoid(g)
        return self._proj(li, "o", attn.o_proj, o), k, v

    def _moe(self, li: int, x: torch.Tensor, logit_bias: Optional[torch.Tensor], stats_out: Optional[list]):
        mlp = self.base.model.layers[li].mlp
        if not hasattr(mlp, "gate"):
            return self._dense(li, mlp, x)
        gate = mlp.gate
        B, T, H = x.shape
        h = x.reshape(-1, H)
        logits = F.linear(h.float(), gate.weight.float())
        if logit_bias is not None:
            logits = logits + logit_bias.expand(B, T, -1).reshape(-1, logits.shape[-1]).float()
        scores = logits.sigmoid()
        choice = scores + gate.e_score_correction_bias
        E = gate.num_experts
        if gate.num_group > 1:
            gs = choice.view(-1, gate.num_group, E // gate.num_group).topk(2, dim=-1)[0].sum(-1)
            gidx = torch.topk(gs, k=gate.topk_group, dim=-1, sorted=False)[1]
            gmask = torch.zeros_like(gs).scatter_(1, gidx, 1)
            smask = gmask.unsqueeze(-1).expand(-1, gate.num_group, E // gate.num_group).reshape(-1, E)
            choice = choice.masked_fill(~smask.bool(), float("-inf"))
        idx = torch.topk(choice, k=gate.top_k, dim=-1, sorted=False)[1]
        w = scores.gather(1, idx)
        if gate.norm_topk_prob:
            w = w / (w.sum(-1, keepdim=True) + 1e-20)
        w = w * gate.routed_scaling_factor
        if stats_out is not None:
            with torch.no_grad():
                load = torch.bincount(idx.flatten(), minlength=E).float()
                p = load / load.sum()
                ent = -(p[p > 0] * p[p > 0].log()).sum() / math.log(E)
                stats_out.append(float(ent))
        out = mlp.experts(h, idx, w).view(B, T, H)
        return out + self._dense(li, mlp.shared_experts, x)

    def _dense(self, li: int, mlp: nn.Module, x: torch.Tensor) -> torch.Tensor:
        """SwiGLU MLP (shared expert or dense layer) with optional base LoRA."""
        if str(li) not in self.base_lora or not self._lora_on:
            return mlp(x)
        g = self._proj(li, "mlp_gate", mlp.gate_proj, x)
        u = self._proj(li, "mlp_up", mlp.up_proj, x)
        return self._proj(li, "mlp_down", mlp.down_proj, mlp.act_fn(g) * u)

    def _layer(self, li, x, cos, sin, prefix, pos0, hd: Optional[Dict[str, torch.Tensor]], lc: Optional[LayerCond],
               stats_out: Optional[list], cur_kv=None):
        L = self.base.model.layers[li]
        dev = L.input_layernorm.weight.device
        x, cos, sin = x.to(dev), cos.to(dev), sin.to(dev)          # no-ops when already there
        if hd is not None and next(iter(hd.values())).device != dev:
            hd = {kk: vv.to(dev) for kk, vv in hd.items()}
        n = L.input_layernorm(x)
        if hd is not None:
            n = n * (1.0 + hd["ga"].to(n.dtype)) + hd["da"].to(n.dtype)
        a, k, v = self._attn(li, n, cos, sin, prefix, pos0, cur_kv)
        h = x + a
        n2 = L.post_attention_layernorm(h)
        if hd is not None:
            n2 = n2 * (1.0 + hd["gf"].to(n2.dtype)) + hd["df"].to(n2.dtype)
        m = self._moe(li, n2, hd.get("router") if hd is not None else None, stats_out)
        if lc is not None and lc.has_lora:
            m = m + (torch.sigmoid(hd["lg"]) * lc.lora_B(lc.lora_A(n2.float()))).to(m.dtype)
        if hd is not None:
            sz = 1.0 + hd["zeta"].to(x.dtype)   # (x + sz·a) + sz·m: same op order as HF, so bit-exact at ζ=0
            out = (x + sz * a) + sz * m
        else:
            out = h + m
        return out, k, v

    def _run_layer(self, *args):
        if self.gradient_checkpointing and self.training:
            return checkpoint(self._layer, *args, use_reentrant=False)
        return self._layer(*args)

    # ---------------------------------------------------------------- forward
    def forward(self, input_ids: torch.Tensor, k, kv_mode: str = "per_loop", chunk_size: Optional[int] = None,
                store: Optional[KVStore] = None, stats: Optional[LoopStats] = None, use_adapter: bool = True,
                return_hidden: bool = False):
        """
        input_ids: [B, T]. k: int or LongTensor[B] (1..k_max). Returns logits [B, T, V].
        kv_mode: "per_loop" | "last_loop". chunk_size: None = one chunk (parallel training path).
        store: pass a KVStore to continue a sequence (decode); it is updated in place.
        use_adapter=False runs the plain stock forward through the same code path (k ignored).
        return_hidden=True returns the final-norm hidden states [B, T, H] instead of logits (chunked losses).
        """
        assert kv_mode in ("per_loop", "last_loop", "first_loop")
        B, T = input_ids.shape
        if isinstance(k, int):
            k = torch.full((B,), k, dtype=torch.long, device=input_ids.device)
        assert int(k.min()) >= 1 and int(k.max()) <= self.cfg.k_max
        store = store if store is not None else KVStore()
        C = chunk_size or T
        outs = []
        prev, self._lora_on = self._lora_on, use_adapter
        self._ret_hidden = return_hidden
        try:
            for c0 in range(0, T, C):
                outs.append(self._forward_chunk(input_ids[:, c0:c0 + C], k, kv_mode, store, stats,
                                                use_adapter and self.loop_enabled))
        finally:
            self._lora_on = prev
        return torch.cat([o.to(outs[0].device) for o in outs], dim=1)

    def _forward_chunk(self, ids, k, kv_mode, store: KVStore, stats: Optional[LoopStats], use_adapter: bool):
        cfg = self.cfg
        m = self.base.model
        B, T = ids.shape
        pos0 = store.n_past
        ids = ids.to(m.embed_tokens.weight.device)
        x = m.embed_tokens(ids)
        pos = torch.arange(pos0, pos0 + T, device=ids.device)[None, :].expand(B, -1)
        cos, sin = m.rotary_emb(x, pos)

        def plain(li, x):
            y, kk, vv = self._run_layer(li, x, cos, sin, store.get(("L", li)), pos0, None, None, None)
            store.append(("L", li), kk, vv)
            return y

        if not use_adapter:
            for li in range(cfg.model_layers):
                x = plain(li, x)
            store.n_past += T
            return self._head(x)

        # input block
        for li in range(cfg.loop_start):
            x = plain(li, x)
        dl = self._dev(cfg.loop_start)
        k = k.to(dl)
        h_in = x.to(dl)
        s = h_in
        K = int(k.max())
        final_kv: Dict[int, List[Tuple[torch.Tensor, torch.Tensor]]] = {li: [] for li in range(cfg.loop_start, cfg.loop_end)}
        eps = cfg.rms_eps
        for i in range(1, K + 1):
            c = self.cond(i, k)                                     # [B, d_cond]
            active = (k >= i).to(x.dtype)[:, None, None]            # [B,1,1]
            if i == 1:
                xi = s
            else:
                xi = (grouped_rms_match(s, h_in, cfg.norm_groups, eps)
                      + self.entry.alpha(c)[:, None, :] * h_in.float()).to(x.dtype)
            r = xi
            ent = [] if stats is not None else None
            for li in range(cfg.loop_start, cfg.loop_end):
                lc = self.layer[str(li)]
                hd = lc.heads(c.to(self._dev(li)))
                key = ("L", li, i) if kv_mode == "per_loop" else ("L", li)
                reuse = final_kv[li][0] if (kv_mode == "first_loop" and i > 1) else None
                r, kk, vv = self._run_layer(li, r, cos, sin, store.get(key), pos0, hd, lc, ent, reuse)
                if kv_mode == "per_loop":
                    store.append(key, kk, vv)
                elif reuse is None:
                    final_kv[li].append((kk, vv))
            r = r.to(dl)
            if i == 1:
                s_new = r
            else:
                g = torch.sigmoid(self.entry.gate_up(self.entry.gate_down(grouped_rms_norm(xi, cfg.norm_groups, eps))))
                beta = g * torch.tanh(self.entry.exit(c))[:, None, :] * active
                s_new = (s.float() + beta * (r.float() - s.float())).to(x.dtype)
                if stats is not None:
                    with torch.no_grad():
                        stats.beta_mean.append(float(beta.mean()))
                        stats.step_rel.append(float((s_new - s).float().norm() / (s.float().norm() + 1e-12)))
            if stats is not None and ent:
                stats.router_entropy.append(float(np.mean(ent)))
            s = s_new
        if kv_mode == "last_loop":
            # commit, per row, the K/V of that row's last executed loop (index k_row - 1)
            for li, lst in final_kv.items():
                kk = torch.stack([t[0] for t in lst], 0)            # [K, B, h, T, d]
                vv = torch.stack([t[1] for t in lst], 0)
                sel = (k - 1).to(kk.device).view(B, 1, 1, 1)
                idx = sel.unsqueeze(0).expand(1, *kk.shape[1:])
                store.append(("L", li), kk.gather(0, idx)[0], vv.gather(0, idx)[0])
        elif kv_mode == "first_loop":
            for li, lst in final_kv.items():
                store.append(("L", li), *lst[0])

        # output block, conditioned on c_k
        x = s
        ck = self._cond_k(k) if cfg.cond_output_block else None
        for li in range(cfg.loop_end, cfg.model_layers):
            lc = self.layer[str(li)] if cfg.cond_output_block else None
            hd = lc.heads(ck.to(self._dev(li))) if lc is not None else None
            y, kk, vv = self._run_layer(li, x, cos, sin, store.get(("L", li)), pos0, hd, lc, None)
            store.append(("L", li), kk, vv)
            x = y
        store.n_past += T
        return self._head(x)

    def _head(self, x: torch.Tensor) -> torch.Tensor:
        m = self.base.model
        x = m.norm(x.to(m.norm.weight.device))
        if getattr(self, "_ret_hidden", False):
            return x
        return self.base.lm_head(x.to(self.base.lm_head.weight.device))

    def _cond_k(self, k: torch.Tensor) -> torch.Tensor:
        """c_k per row: conditioning at i = k_row (progress τ = 1)."""
        k = k.to(self._dev(self.cfg.loop_start))
        out = torch.empty(k.shape[0], self.cfg.d_cond, device=k.device)
        for kv in k.unique().tolist():
            rows = k == kv
            out[rows] = self.cond(int(kv), k[rows])
        return out


def _same_shape_cfg(a: LoopV3Config, b: LoopV3Config) -> bool:
    from dataclasses import asdict
    da, db = asdict(a), asdict(b)
    for k in ("notes", "loop_enabled"):           # loop_enabled is a mode, not a shape
        da.pop(k, None), db.pop(k, None)
    return da == db


# --------------------------------------------------------------------------------------------------
# real-model loading (multi-GPU layer split)
# --------------------------------------------------------------------------------------------------
def split_device_map(n_layers: int, split_at: int, devices=("cuda:0", "cuda:1")) -> Dict[str, str]:
    """HF device_map: layers [0, split_at) on devices[0], [split_at, n) plus norm/head on devices[1].
    Default use: split_at = loop_start, so the whole recurrent block (and its k-fold activations) sits on
    one card. For MiniCPM5 (28 x ~1.06 GB BF16 layers): GPU0 ≈ 13 GB, GPU1 ≈ 17 GB before activations."""
    d0, d1 = devices
    dm = {"model.embed_tokens": d0, "model.rotary_emb": d0, "model.norm": d1, "lm_head": d1}
    for i in range(n_layers):
        dm[f"model.layers.{i}"] = d0 if i < split_at else d1
    return dm


def load_base(path: str, split_at: int = 12, devices=("cuda:0", "cuda:1"), dtype=torch.bfloat16,
              experts_impl: Optional[str] = "grouped_mm"):
    """Load MiniCPM5-15B-A2.5B (HF format) split across two GPUs. Use the openbmb/MiniCPM5-15B-A2.5B repo."""
    from transformers import AutoConfig, AutoModelForCausalLM

    cfg = AutoConfig.from_pretrained(path)
    kw = dict(dtype=dtype, device_map=split_device_map(cfg.num_hidden_layers, split_at, devices))
    if experts_impl:
        kw["experts_implementation"] = experts_impl
    try:
        model = AutoModelForCausalLM.from_pretrained(path, **kw)
    except (TypeError, ValueError):  # older transformers: no experts_implementation kwarg
        kw.pop("experts_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(path, **kw)
    return model.eval()


# --------------------------------------------------------------------------------------------------
# tiny model for CPU tests
# --------------------------------------------------------------------------------------------------
def tiny_minicpm5(seed: int = 0, layers: int = 8, hidden: int = 64, experts: int = 16):
    """A randomly initialised MiniCPM5-MoE with the real architecture and tiny sizes."""
    from transformers import MiniCPM5MoeConfig, MiniCPM5MoeForCausalLM

    torch.manual_seed(seed)
    cfg = MiniCPM5MoeConfig(
        vocab_size=256, hidden_size=hidden, intermediate_size=128, moe_intermediate_size=32,
        num_hidden_layers=layers, num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        n_routed_experts=experts, num_local_experts=experts, n_shared_experts=1, num_experts_per_tok=4,
        routed_scaling_factor=3.66, max_position_embeddings=512, rope_theta=5_000_000.0,
        mlp_layer_types=["dense"] + ["sparse"] * (layers - 1), use_gated_attention=True,
        attn_implementation="eager",
    )
    model = MiniCPM5MoeForCausalLM(cfg).float().eval()
    with torch.no_grad():  # HF init leaves router weights at zero: randomise so routing is non-trivial
        for layer in model.model.layers:
            if hasattr(layer.mlp, "gate"):
                layer.mlp.gate.weight.normal_(0, 0.5)
                layer.mlp.gate.e_score_correction_bias.normal_(0, 0.05)
    return model
