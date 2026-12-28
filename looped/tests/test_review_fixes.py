"""Regression tests for the PR #2 review findings."""
import json
import os
import sys
import time

import pytest
import torch

HERE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "data"))
from build_phase2_data import apportion, prompt_text  # noqa: E402
from decontam import _BLOCK, build_index  # noqa: E402
from sources import stream_jsonl  # noqa: E402
from verify import score  # noqa: E402
from train_loopv3 import BudgetRule, BudgetState, build_tiny, reverse_kl_chunked, main as train_main  # noqa: E402
from tests.test_loopv3 import make, maxdiff  # noqa: E402

T = lambda s: "<think>\nreasoning\n</think>\n\n" + s


def rec(vtype, answer=None, q="Q?", **v):
    return {"messages": [{"role": "user", "content": q}], "answer": answer, "verifier": {"type": vtype, **v}}


# ---------------------------------------------------------------- verifiers
def test_malformed_math_does_not_raise():
    assert score(rec("math", "2"), T("\\boxed{\\frac{1}{0}}")) == 0.0
    assert score(rec("math", "\\frac{1}{0}"), T("\\boxed{2}")) == 0.0


def test_mcq_option_text_for_letter_gold():
    q = "Capital?\nA: Paris\nB: Rome"
    assert score(rec("mcq", "A", q), T("\\boxed{Paris}")) == 1.0
    assert score(rec("mcq", "A", q), T("\\boxed{Rome}")) == 0.0


def test_containment_needs_whole_tokens():
    assert score(rec("short_answer", "50"), T("150")) == 0.0
    assert score(rec("short_answer", "50"), T("The answer is 50.")) == 1.0
    assert score(rec("short_answer", "US"), T("Russia")) == 0.0
    assert score(rec("short_answer", "US"), T("It is the US")) == 1.0
    assert score(rec("abstention", "50"), T("150")) == 0.0


def test_unfinished_thinking_from_prompt_scores_zero():
    r = rec("math", "2")
    assert score(r, "thinking through \\boxed{2}", in_think=True) == 0.0
    assert score(r, "thinking</think>\\boxed{2}", in_think=True) == 1.0
    assert score(r, "\\boxed{2}") == 1.0                       # plain gold answers still work


CODE = lambda body: T("```python\n" + body + "\n```")


def test_code_bad_utf8_output_is_a_fail():
    r = rec("code_io", tests=[{"input": "", "output": "x"}])
    assert score(r, CODE('import os\nos.write(1, b"\\xff")')) == 0.0


def test_code_output_is_bounded():
    r = rec("code_io", tests=[{"input": "", "output": "x"}])
    t0 = time.time()
    assert score(r, CODE('while True: print("y" * 1000)')) == 0.0
    assert time.time() - t0 < 6


def test_code_descendants_are_killed(tmp_path):
    flag = tmp_path / "flag"
    body = (f"import os, time\nif os.fork() == 0:\n    time.sleep(1.5)\n    open({str(flag)!r}, 'w').write('x')\n"
            "    os._exit(0)\nprint('x')")
    assert score(rec("code_io", tests=[{"input": "", "output": "x"}]), CODE(body)) == 1.0
    time.sleep(2.5)
    assert not flag.exists()


# ---------------------------------------------------------------- budget rule
def test_chat_boundary_resets_budget_state():
    r = BudgetRule(budget=6, ramp=3, im_end=2)
    st = BudgetState.from_prompt([5, 8, 3], r)
    for _ in range(6):
        st.observe(7, r)
    assert st.bias(r) == {9: 50.0}
    st.observe(r.im_start, r)
    assert st.bias(r) == {} and not st.in_think


# ---------------------------------------------------------------- loss
def test_fused_kl_matches_plain_gradients():
    torch.manual_seed(0)
    head = torch.nn.Linear(16, 50, bias=False)
    w = torch.randn(11, 16, requires_grad=True)
    ht = torch.randn(11, 16)
    rows = [{3: 5.0}] * 11
    tgt = torch.randint(0, 50, (11,))
    nll = []
    ref = reverse_kl_chunked(w * 2, head, ht, head, rows, chunk=4, targets=tgt, nll_out=nll)
    ((ref + 0.3 * sum(nll)) * 0.5).backward()
    g_ref, w.grad = w.grad.clone(), None
    out = reverse_kl_chunked(w * 2, head, ht, head, rows, chunk=4, targets=tgt, nll_out=[],
                             backward_scale=0.5, ce_weight=0.3)
    assert torch.allclose(out, ref.detach())
    assert torch.allclose(w.grad, g_ref, atol=1e-6)


# ---------------------------------------------------------------- adapters
def test_control_artifact_stays_loop_disabled(tmp_path):
    ids = torch.randint(0, 256, (1, 9))
    m = make(perturb=True)
    m.loop_enabled = False
    with torch.no_grad():
        ref = m(ids, 1)
    m.save_adapter(tmp_path / "c.loopbin")
    m2 = make()
    m2.load_adapter(tmp_path / "c.loopbin")
    assert m2.loop_enabled is False
    with torch.no_grad():
        assert maxdiff(m2(ids, 1), ref) == 0.0


def test_rejected_adapter_leaves_model_unchanged(tmp_path):
    m = make(perturb=True)
    m.save_adapter(tmp_path / "a.loopbin")
    from loopv3_format import load_loopv3, save_loopv3
    cfg, t = load_loopv3(tmp_path / "a.loopbin")
    t["base_lora.99.t.x.A.weight"] = t[next(iter(t))]
    save_loopv3(tmp_path / "b.loopbin", cfg, t)
    m2 = make()
    before = {k: v.clone() for k, v in m2.adapter_state().items()}
    with pytest.raises(ValueError):
        m2.load_adapter(tmp_path / "b.loopbin")
    assert all(torch.equal(before[k], v) for k, v in m2.adapter_state().items())


# ---------------------------------------------------------------- data pipeline
def test_apportion_is_exact():
    assert sum(apportion(1, {"a": 1, "b": 1}, {"a": 5, "b": 5}).values()) == 1
    q = apportion(10, {"a": 3, "b": 3, "c": 3}, {"a": 5, "b": 1, "c": 5})
    assert sum(q.values()) == 10 and q["b"] <= 1


def test_prompt_text_covers_whole_conversation():
    r = {"messages": [{"role": "user", "content": "hi"},
                      {"role": "assistant", "content": "EARLIER", "tool_calls": [{"function": {"arguments": "ARGS"}}]},
                      {"role": "tool", "content": "TOOLOUT"}, {"role": "user", "content": "next"}],
         "tools": [{"name": "TOOLDEF"}]}
    t = prompt_text(r)
    assert all(x in t for x in ("EARLIER", "ARGS", "TOOLOUT", "TOOLDEF"))


def test_math_trap_spacing():
    for s in ("Compute 2^100+3^100 mod 13.", "2^100 + 3^100 mod13", "7^2026 mod 11", "7^{2026}\\pmod{11}"):
        assert _BLOCK.search(s), s


def test_stream_jsonl_keeps_last_row_and_honours_offline(tmp_path, monkeypatch):
    src = tmp_path / "src.jsonl"
    src.write_bytes(b'{"i":0}\n{"i":1}')
    rows = list(stream_jsonl(src.as_uri(), str(tmp_path / "c" / "x.jsonl")))
    assert [r["i"] for r in rows] == [0, 1]
    with pytest.raises(FileNotFoundError):
        list(stream_jsonl(src.as_uri(), str(tmp_path / "c" / "y.jsonl"), offline=True))


def test_offline_without_blind_vault_cache_fails(tmp_path):
    with pytest.raises(RuntimeError):
        build_index(str(tmp_path), offline=True)
    (tmp_path / "blind_vault.json").write_text(json.dumps({"x:y": ["a"]}))
    with pytest.raises(RuntimeError):
        build_index(str(tmp_path), offline=True)


# ---------------------------------------------------------------- run directories
def test_trainer_refuses_non_empty_run_dir(tmp_path):
    d = tmp_path / "run"
    d.mkdir()
    (d / "step00050.loopbin").write_bytes(b"x")
    with pytest.raises(SystemExit):
        train_main(["--tiny", "--out", str(d), "--steps", "1"])


def test_extra_eval_messages_indexed_per_message(tmp_path):
    f = tmp_path / "extra.jsonl"
    f.write_text(json.dumps({"messages": [{"role": "user", "content": "What is the capital city of France today?"},
                                          {"role": "user", "content": "Continue."}]}) + "\n")
    import decontam
    cache = tmp_path / "c"
    cache.mkdir()
    (cache / "blind_vault.json").write_text(json.dumps({f"{d}:{c}": ["placeholder text"] for d, c, _, _ in decontam.BLIND_VAULT}))
    idx, _ = build_index(str(cache), [str(f)], offline=True)
    assert idx.hit("What is the capital city of France today?")


def test_blind_vault_rows_without_text_fail(tmp_path, monkeypatch):
    import decontam
    monkeypatch.setattr(decontam, "fetch_viewer_rows", lambda *a: [{"unrelated": "x"}])
    with pytest.raises(RuntimeError):
        build_index(str(tmp_path))


def test_numeric_containment_is_exact():
    assert score(rec("short_answer", "50"), T("50.0000005")) == 0.0
    assert score(rec("short_answer", "50"), T("about 50")) == 1.0


def test_output_cap_stops_child_that_ignores_efbig():
    r = rec("code_io", tests=[{"input": "", "output": "x"}])
    body = ("import os\nwhile True:\n    try:\n        os.write(1, b'y' * 65536)\n    except OSError:\n        pass")
    t0 = time.time()
    assert score(r, CODE(body)) == 0.0
    assert time.time() - t0 < 2.0


def test_prompt_text_keeps_multiline_tool_text_matchable():
    s = "amber birch\ncedar dahlia\nelm fir\nginkgo hazel"
    r = {"messages": [{"role": "assistant", "tool_calls": [{"function": {"arguments": json.dumps({"q": s})}}]}],
         "tools": [{"description": s}]}
    t = prompt_text(r)
    assert "cedar dahlia" in t and "\\n" not in t


def test_stderr_cap_fails_even_on_clean_exit():
    r = rec("code_io", tests=[{"input": "", "output": "x"}])
    body = "import os, sys\ntry:\n    os.write(2, b'e' * (2 << 20))\nexcept OSError:\n    pass\nprint('x')"
    assert score(r, CODE(body)) == 0.0
