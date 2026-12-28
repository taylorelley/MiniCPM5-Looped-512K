"""LoopV3 reference unit tests (docs/DYNAMIC_LOOP_PLAN.md Phase 1.5). CPU, tiny random MiniCPM5-MoE.

Run:  cd looped && python3 -m pytest -q tests/test_loopv3.py
"""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from loopv3_module import KVStore, LoopStats, LoopV3Config, LoopV3Model, tiny_minicpm5  # noqa: E402
import adapter_format  # noqa: E402
import loopv3_format  # noqa: E402

TOL = 1e-5
MODES = ["per_loop", "last_loop", "first_loop"]


def make(seed=0, perturb=False):
    base = tiny_minicpm5(seed)
    cfg = LoopV3Config(hidden_size=64, model_layers=8, n_expert=16, loop_start=3, loop_end=6, k_max=4,
                       d_cond=32, rank_cond=8, rank_lora=8, rank_gate=8, norm_groups=4)
    m = LoopV3Model(base, cfg).eval()
    if perturb:
        g = torch.Generator().manual_seed(seed + 1)
        with torch.no_grad():
            for p in m.adapter_parameters():
                p.add_(torch.randn(p.shape, generator=g) * 0.2)
    return m


@pytest.fixture(scope="module")
def ids():
    torch.manual_seed(123)
    return torch.randint(0, 256, (3, 17))


def maxdiff(a, b):
    return (a - b).abs().max().item()


@torch.no_grad()
def test_u0_reimplementation_matches_hf(ids):
    m = make()
    assert maxdiff(m(ids, 1, use_adapter=False), m.base(ids).logits) < TOL


@torch.no_grad()
@pytest.mark.parametrize("mode", ["per_loop", "first_loop"])
@pytest.mark.parametrize("chunk", [None, 1, 5])
def test_u1_identity_at_init_every_k(ids, mode, chunk):
    m = make()
    ref = m.base(ids).logits
    for k in range(1, 5):
        assert maxdiff(m(ids, k, kv_mode=mode, chunk_size=chunk), ref) < TOL, (mode, chunk, k)


@torch.no_grad()
def test_u1b_last_loop_breaks_identity_when_chunked(ids):
    """Documents D2: in last_loop, loops >= 2 overwrite K/V even with β = 0, so chunked prefill
    differs from stock at init for k >= 2 (one chunk is still exact)."""
    m = make()
    ref = m.base(ids).logits
    assert maxdiff(m(ids, 1, kv_mode="last_loop", chunk_size=4), ref) < TOL
    assert maxdiff(m(ids, 3, kv_mode="last_loop"), ref) < TOL
    assert maxdiff(m(ids, 3, kv_mode="last_loop", chunk_size=4), ref) > 1e-3


def test_u2_gradients_reach_every_adapter_tensor(ids):
    m = make(perturb=True).train()
    for p in m.base.parameters():
        assert not p.requires_grad
    k = torch.tensor([1, 3, 4])
    m(ids, k).float().logsumexp(-1).mean().backward()
    dead = [n for n, p in m.named_parameters() if p.requires_grad and (p.grad is None or p.grad.abs().sum() == 0)]
    assert not dead, dead


def test_u2b_zero_init_can_start_training(ids):
    """At exact init the exit gate e(c) and the k=1 / output-block heads must receive gradient."""
    m = make().train()
    m(ids, 4).float().logsumexp(-1).mean().backward()
    must = ["entry.exit.weight", "layer.3.heads_up.weight", "layer.7.heads_up.weight", "layer.4.router.weight"]
    names = dict(m.named_parameters())
    for n in must:
        assert names[n].grad is not None and names[n].grad.abs().sum() > 0, n


@torch.no_grad()
def test_u3_loopbin_v3_roundtrip(ids, tmp_path):
    m = make(perturb=True)
    out = m(ids, 3)
    path = tmp_path / "a.loopbin"
    m.save_adapter(path)
    m2 = make()
    m2.load_adapter(path)
    assert maxdiff(m2(ids, 3), out) == 0.0
    with pytest.raises(ValueError):
        adapter_format.load_loop_adapter(path)  # v1/v2 loader must reject v3


def test_u3b_v3_loader_rejects_v2(tmp_path):
    cfg = adapter_format.LoopAdapterConfig(rank_gate_entry=4, norm_groups=16)
    cfg, t = adapter_format.create_identity_adapter(cfg)
    p = adapter_format.save_loop_adapter(tmp_path / "v2.loopbin", cfg, t)
    with pytest.raises(ValueError):
        loopv3_format.load_loopv3(p)


@torch.no_grad()
@pytest.mark.parametrize("mode", MODES)
def test_u4_mixed_k_batch_equals_single_k(ids, mode):
    m = make(perturb=True)
    k = torch.tensor([1, 4, 2])
    mixed = m(ids, k, kv_mode=mode, chunk_size=6)
    for row, kr in enumerate(k.tolist()):
        single = m(ids[row:row + 1], kr, kv_mode=mode, chunk_size=6)
        assert maxdiff(mixed[row:row + 1], single) < TOL, (mode, row, kr)


@torch.no_grad()
@pytest.mark.parametrize("mode", ["per_loop", "first_loop"])
def test_u5_chunk_invariance(ids, mode):
    """per_loop and first_loop give the same logits for any chunking (prefill/decode consistent)."""
    m = make(perturb=True)
    full = m(ids, 3, kv_mode=mode)
    for c in (1, 4, 9):
        assert maxdiff(m(ids, 3, kv_mode=mode, chunk_size=c), full) < 1e-4, (mode, c)


@torch.no_grad()
def test_u6_last_loop_single_chunk_equals_per_loop(ids):
    m = make(perturb=True)
    assert maxdiff(m(ids, 4, kv_mode="last_loop"), m(ids, 4, kv_mode="per_loop")) < TOL


@torch.no_grad()
def test_u6b_last_loop_depends_on_chunking_after_training(ids):
    m = make(perturb=True)
    a = m(ids, 3, kv_mode="last_loop", chunk_size=1)
    b = m(ids, 3, kv_mode="last_loop", chunk_size=8)
    assert maxdiff(a, b) > 1e-3


@torch.no_grad()
@pytest.mark.parametrize("mode", MODES)
def test_u7_incremental_decode_matches_chunk1(ids, mode):
    """Prefill with one chunk, then decode token by token through a persistent KVStore."""
    m = make(perturb=True)
    st = KVStore()
    pre = m(ids[:, :10], 2, kv_mode=mode, store=st)
    outs = [pre] + [m(ids[:, t:t + 1], 2, kv_mode=mode, store=st) for t in range(10, ids.shape[1])]
    inc = torch.cat(outs, 1)
    # reference: same semantics = one chunk of 10, then chunks of 1
    st2 = KVStore()
    ref = torch.cat([m(ids[:, :10], 2, kv_mode=mode, store=st2),
                     m(ids[:, 10:], 2, kv_mode=mode, store=st2, chunk_size=1)], 1)
    assert maxdiff(inc, ref) < TOL


@torch.no_grad()
def test_stats_collected(ids):
    m = make(perturb=True)
    st = LoopStats()
    m(ids, 4, stats=st)
    assert len(st.beta_mean) == 3 and len(st.step_rel) == 3 and len(st.router_entropy) == 4


# ---------------------------------------------------------------- base LoRA (D7)
def make_lora(seed=0, perturb=False, layers="recurrent"):
    base = tiny_minicpm5(seed)
    cfg = LoopV3Config(hidden_size=64, model_layers=8, n_expert=16, loop_start=3, loop_end=6, k_max=4,
                       d_cond=32, rank_cond=8, rank_lora=8, rank_gate=8, norm_groups=4,
                       base_lora_rank=4, base_lora_layers=layers)
    m = LoopV3Model(base, cfg).eval()
    if perturb:
        g = torch.Generator().manual_seed(seed + 7)
        with torch.no_grad():
            for p in m.adapter_parameters():
                p.add_(torch.randn(p.shape, generator=g) * 0.2)
    return m


@torch.no_grad()
@pytest.mark.parametrize("layers", ["recurrent", "all"])
def test_u8_base_lora_identity_and_stock_path(ids, layers):
    m = make_lora(layers=layers)
    ref = m.base(ids).logits
    for k in (1, 3):
        assert maxdiff(m(ids, k), ref) < TOL
    m2 = make_lora(perturb=True, layers=layers)
    assert maxdiff(m2(ids, 1), m2.base(ids).logits) > 1e-3            # LoRA active in the adapted path
    assert maxdiff(m2(ids, 1, use_adapter=False), m2.base(ids).logits) < TOL  # teacher path = pure stock


def test_u9_base_lora_gradients_and_control_run(ids):
    m = make_lora(perturb=True).train()
    m(ids, torch.tensor([1, 2, 4])).float().logsumexp(-1).mean().backward()
    dead = [n for n, p in m.named_parameters() if n.startswith("base_lora.") and p.grad.abs().sum() == 0]
    assert not dead, dead
    # no-loop control: only base LoRA trainable, k = 1
    m = make_lora().train()
    for p in m.loop_parameters():
        p.requires_grad_(False)
    m(ids, 1).float().logsumexp(-1).mean().backward()
    assert all(p.grad is None for p in m.loop_parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in m.base_lora_parameters())


@torch.no_grad()
def test_u10_base_lora_roundtrip(ids, tmp_path):
    m = make_lora(perturb=True)
    out = m(ids, 2)
    m.save_adapter(tmp_path / "b.loopbin")
    m2 = make_lora()
    m2.load_adapter(tmp_path / "b.loopbin")
    assert maxdiff(m2(ids, 2), out) == 0.0


def test_split_device_map():
    from loopv3_module import split_device_map
    dm = split_device_map(28, 12)
    assert dm["model.layers.11"] == "cuda:0" and dm["model.layers.12"] == "cuda:1" and dm["lm_head"] == "cuda:1"
