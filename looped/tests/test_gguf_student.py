"""Q4_K_M GGUF student loader checks. Need the real GGUF (~9 GB) and the HF config dir:
  LOOPV3_GGUF=/path/MiniCPM5-15B-A2.5B-Q4_K_M.gguf LOOPV3_HFCFG=/path/to/config_dir pytest tests/test_gguf_student.py
Optional: LOOPV3_BF16_SLICE=tensors.pt (BF16 layer-0/12 tensors) for the mapping check."""
import os
import sys

import numpy as np
import pytest
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
GGUF = os.environ.get("LOOPV3_GGUF", "")
HFCFG = os.environ.get("LOOPV3_HFCFG", "")
SLICE = os.environ.get("LOOPV3_BF16_SLICE", "")
need = pytest.mark.skipif(not (os.path.exists(GGUF) and os.path.isdir(HFCFG)), reason="real GGUF/config not available")


@pytest.fixture(scope="module")
def tensors():
    from gguf import GGUFReader
    return {t.name: t for t in GGUFReader(GGUF).tensors}


@need
@pytest.mark.parametrize("name", ["blk.12.attn_q.weight", "blk.0.ffn_down.weight", "blk.1.attn_v.weight"])
def test_dequant_bit_exact(tensors, name):
    from gguf.quants import dequantize
    from gguf_student import _logical_shape, _tensor_bytes, dequant
    t = tensors[name]
    ref = dequantize(np.asarray(t.data), t.tensor_type)
    mine = dequant(_tensor_bytes(t), t.tensor_type.name, _logical_shape(t), torch.float32).numpy()
    assert np.array_equal(ref, mine)


@need
@pytest.mark.skipif(not os.path.exists(SLICE), reason="BF16 slice not available")
def test_mapping_against_bf16(tensors):
    from gguf_student import _logical_shape, _tensor_bytes, dequant, gguf_hf_names, merge_q_gate, read_tensor
    bf = torch.load(SLICE)
    cos = lambda a, b: float(torch.nn.functional.cosine_similarity(a.float().flatten(), b.float().flatten(), dim=0))
    for li, dense in ((0, True), (12, False)):
        for g, h in gguf_hf_names(li, dense).items():
            assert cos(read_tensor(tensors[g], torch.float32), bf[h]) > 0.99, h
        qg = merge_q_gate(read_tensor(tensors[f"blk.{li}.attn_q.weight"], torch.float32),
                          read_tensor(tensors[f"blk.{li}.attn_gate.weight"], torch.float32), 32)
        assert cos(qg, bf[f"model.layers.{li}.self_attn.q_proj.weight"]) > 0.99
    for w in ("gate", "up", "down"):
        t = tensors[f"blk.12.ffn_{w}_exps.weight"]
        full = dequant(_tensor_bytes(t), t.tensor_type.name, _logical_shape(t), torch.float32)
        for e in (0, 77, 159):
            assert cos(full[e], bf[f"model.layers.12.mlp.experts.{e}.{w}_proj.weight"]) > 0.99


@need
@torch.no_grad()
def test_packed_experts_and_loop_wrapper():
    from gguf_student import load_student_from_gguf
    from loopv3_format import LoopV3Config
    from loopv3_module import LoopV3Model
    from transformers.models.minicpm5_moe.modeling_minicpm5_moe import MiniCPM5MoeExperts
    m = load_student_from_gguf(GGUF, HFCFG, layers=range(3))
    ids = torch.tensor([[1, 2253, 418, 7, 9921, 33, 512, 88]])
    stock = m(ids).logits
    cfg = LoopV3Config(model_layers=3, loop_start=1, loop_end=2, base_lora_rank=4)
    lm = LoopV3Model(m, cfg).eval()
    for k in (1, 3):
        assert torch.equal(lm(ids, k), stock)                       # bit-exact identity at init, in bf16
    ex = m.model.layers[1].mlp.experts
    ref = MiniCPM5MoeExperts(m.config).to(torch.bfloat16)
    ref.gate_up_proj.data, ref.down_proj.data = ex.gate_up_proj, ex.down_proj
    m.model.layers[1].mlp.experts = ref
    assert torch.equal(m(ids).logits, stock)
