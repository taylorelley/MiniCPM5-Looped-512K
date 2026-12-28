"""CPU tests for the Phase 2 trainer (tiny random models)."""
import copy
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from train_loopv3 import (BudgetRule, BudgetState, TrainCfg, Trainer, budget_bias_rows, build_tiny, generate,  # noqa
                          reverse_kl_chunked, teacher_hidden)

CLOSE, OPEN = 9, 8


def test_budget_rule_matches_engine():
    r = BudgetRule(budget=10, ramp=4, im_end=2)
    st = BudgetState.from_prompt([5, OPEN, 3], r)
    seen = []
    for _ in range(12):
        seen.append(st.bias(r).get(CLOSE, 0.0))
        st.observe(7, r)
    # engine: count >= budget-ramp -> 10*frac^2 with frac=(count-(budget-ramp))/ramp; count >= budget -> +50
    assert seen[:6] == [0.0] * 6
    assert seen[6:10] == [10 * (i / 4) ** 2 for i in range(4)]
    assert seen[10:] == [50.0, 50.0]
    st.observe(CLOSE, r)
    assert st.bias(r) == {2: -30.0}                 # anti-empty right after </think>
    st.observe(7, r); st.observe(7, r)
    assert st.bias(r) == {}


def test_rows_align_with_generation_and_force_close():
    student, teacher, prompts = build_tiny(0, lora_rank=4)
    r = BudgetRule(budget=6, ramp=3, im_end=2)
    out = generate(student, prompts[0], torch.tensor([1, 3]), 20, r, temperature=0.0, eos=(2,))
    for comp in out:
        assert CLOSE in comp[:7], comp                 # +50 at the budget forces </think>
        rows = budget_bias_rows(prompts[0] + comp, len(prompts[0]), r)
        assert len(rows) == len(comp)


def test_teacher_hidden_is_final_norm():
    _, teacher, prompts = build_tiny(0, lora_rank=4)
    ids = torch.tensor([prompts[0]])
    assert torch.allclose(teacher.lm_head(teacher_hidden(teacher, ids)), teacher(ids).logits, atol=1e-5)


@torch.no_grad()
def test_kl_zero_when_student_base_equals_teacher():
    """Plan D10: a BF16 (= teacher) student with the identity adapter gives exactly zero loss."""
    _, teacher, prompts = build_tiny(0, lora_rank=4)
    from loopv3_module import LoopV3Model
    student, _, _ = build_tiny(0, lora_rank=4)
    same = LoopV3Model(copy.deepcopy(teacher), student.cfg)
    ids = torch.tensor([prompts[0] + [7, 11, 13, CLOSE, 17]])
    L = len(prompts[0])
    for k in (1, 4):
        hs = same(ids, k, return_hidden=True)[0, L - 1:-1]
        ht = teacher_hidden(teacher, ids)[0, L - 1:-1]
        rows = budget_bias_rows(ids[0].tolist(), L, BudgetRule(budget=3, ramp=2, im_end=2))
        assert float(reverse_kl_chunked(hs, same.base.lm_head, ht, teacher.lm_head, rows, chunk=2)) < 1e-6
        noisy = student(ids, k, return_hidden=True)[0, L - 1:-1]
        assert float(reverse_kl_chunked(noisy, student.base.lm_head, ht, teacher.lm_head, rows)) > 1e-4


def test_fixed_rollout_kl_decreases():
    student, teacher, prompts = build_tiny(0, lora_rank=4)
    ids = torch.tensor([prompts[0] + list(range(20, 44))])
    L = len(prompts[0])
    rows = budget_bias_rows(ids[0].tolist(), L, BudgetRule())
    ht = teacher_hidden(teacher, ids)[0, L - 1:-1]
    opt = torch.optim.Adam(student.adapter_parameters(), lr=3e-4)
    kls = []
    for _ in range(40):
        opt.zero_grad()
        kl = reverse_kl_chunked(student(ids, 3, return_hidden=True)[0, L - 1:-1], student.base.lm_head, ht,
                                teacher.lm_head, rows)
        kl.backward()
        opt.step()
        kls.append(float(kl))
    assert kls[-1] < 0.5 * kls[0], kls[::5]


def test_trainer_steps_and_control_run(tmp_path):
    for no_loop in (False, True):
        student, teacher, prompts = build_tiny(1, lora_rank=4)
        cfg = TrainCfg(steps=2, prompts_per_step=2, group=2, max_new=12, budgets=[6], ramp=3, eos_id=2,
                       no_loop=no_loop, out=str(tmp_path / f"r{int(no_loop)}"), save_every=1, lr=1e-2, lr_lora=1e-2)
        loop0 = [p.detach().clone() for p in student.loop_parameters()]
        lora0 = [p.detach().clone() for p in student.base_lora_parameters()]
        tr = Trainer(student, teacher, prompts, cfg)
        recs = [tr.step() for _ in range(2)]
        assert all(torch.isfinite(torch.tensor(r["kl"])) for r in recs)
        loop_changed = any(not torch.equal(a, b) for a, b in zip(loop0, student.loop_parameters()))
        lora_changed = any(not torch.equal(a, b) for a, b in zip(lora0, student.base_lora_parameters()))
        assert lora_changed
        assert loop_changed != no_loop
        if no_loop:
            assert set(recs[0]["kl_by_k"]) == {"1"}
        assert os.path.exists(tmp_path / f"r{int(no_loop)}" / "step00002.loopbin")


def test_rewards_and_ce_term(tmp_path):
    student, teacher, prompts = build_tiny(2, lora_rank=4)
    rec_ok = {"messages": [{"role": "user", "content": "q"}], "answer": "1", "verifier": {"type": "math"}}
    pairs = [(p, rec_ok) for p in prompts]
    decode = lambda ids: "<think>\nx\n</think>\n\\boxed{1}"           # every rollout verified correct
    for ce in (0.0, 0.5):
        torch.manual_seed(0)
        s2 = copy.deepcopy(student)
        cfg = TrainCfg(steps=1, prompts_per_step=2, group=2, max_new=10, budgets=[6], ramp=3, eos_id=2, ce_weight=ce,
                       out=str(tmp_path / f"ce{ce}"), save_every=100, lr=1e-2, lr_lora=1e-2, seed=5)
        r = Trainer(s2, teacher, pairs, cfg, decode=decode).step()
        assert r["reward"] == 1.0 and r["reward_by_k"]
        if ce == 0.0:
            g0 = r["grad_norm"]
        else:
            assert r["grad_norm"] != g0            # the NLL term changes the update


@torch.no_grad()
def test_no_loop_control_bypasses_restored_loop_weights(tmp_path):
    student, teacher, prompts = build_tiny(3, lora_rank=4)
    g = torch.Generator().manual_seed(1)
    for p in student.adapter_parameters():
        p.add_(torch.randn(p.shape, generator=g) * 0.2)     # as if --init-adapter loaded a trained checkpoint
    ids = torch.tensor([prompts[0]])
    looped = student(ids, 1)
    cfg = TrainCfg(steps=1, no_loop=True, out=str(tmp_path / "c"))
    Trainer(student, teacher, prompts, cfg)
    ctrl = student(ids, 3)
    # control = frozen base + base LoRA only: same as running the plain layers with LoRA on
    student.loop_enabled = True
    for p in student.loop_parameters():
        p.zero_()
    plain_lora = student(ids, 1, use_adapter=True)
    assert not torch.allclose(ctrl, looped)
    assert torch.allclose(ctrl, plain_lora, atol=1e-5)
