#!/usr/bin/env python3
"""
Phase 2 trainer for the LoopV3 sidecar (docs/DYNAMIC_LOOP_PLAN.md §2, D6–D10).

  student = shipped Q4_K_M weights (frozen, dequantised from the GGUF) + LoopV3 adapter + base LoRA
  teacher = stock MiniCPM5 BF16 (frozen, forward only), under the SAME thinking-budget rule
  loss    = full-vocabulary reverse KL( p_student^k || p_teacher ) on the student's own rollouts,
            averaged over completion tokens. k is sampled per rollout (uniform 1..K, 10% pinned to 1).

`--no-loop` is the required control run: same data, objective and base LoRA, k = 1, loop adapter frozen.

The thinking-budget rule is the engine's (`engines/patches/minicpm5-loop.h: apply_think_budget`):
inside <think>, the </think> logit gets +10·frac² over the last `ramp` tokens before the budget and +50 at
the budget; right after </think>, <|im_end|> gets −30 until two answer tokens exist. The same additive bias is
applied to student and teacher logits, so the KL compares the two models *under the cap*.

Real run (2× RTX 5090, see plan D9):
  python looped/train_loopv3.py --student-gguf MiniCPM5-15B-A2.5B-Q4_K_M.gguf \
      --teacher-dir openbmb/MiniCPM5-15B-A2.5B --prompts data/phase2_prompts.jsonl --out runs/p2a
CPU smoke test on random tiny models:  python looped/train_loopv3.py --tiny --steps 3 --out /tmp/p2tiny
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from loopv3_format import LoopV3Config  # noqa: E402
from loopv3_module import KVStore, LoopStats, LoopV3Model  # noqa: E402

THINK_OPEN, THINK_CLOSE, IM_END = 8, 9, 130073


# --------------------------------------------------------------------------------------------------
# thinking budget (engine-identical)
# --------------------------------------------------------------------------------------------------
@dataclass
class BudgetRule:
    budget: int = 0            # 0 = off
    ramp: int = 48
    anti_empty: bool = True
    think_close: int = THINK_CLOSE
    think_open: int = THINK_OPEN
    im_end: int = IM_END
    im_start: int = 130072


@dataclass
class BudgetState:
    in_think: bool = False
    think_count: int = 0
    just_closed: bool = False
    ans_count: int = 0

    @staticmethod
    def from_prompt(prompt_ids: Sequence[int], rule: BudgetRule) -> "BudgetState":
        st = BudgetState()
        for t in prompt_ids[-6:]:            # chat template ends with "<think>\n"
            st.observe(t, rule, count=False)
        return st

    def observe(self, tok: int, rule: BudgetRule, count: bool = True) -> None:
        if tok == rule.think_open:
            self.in_think, self.think_count, self.just_closed = True, 0, False
        elif tok == rule.think_close:
            self.in_think, self.just_closed, self.ans_count = False, True, 0
        elif tok in (rule.im_start, rule.im_end):       # chat boundary: engine clears all budget state
            self.in_think, self.think_count, self.just_closed, self.ans_count = False, 0, False, 0
        elif self.in_think:
            self.think_count += int(count)
        elif self.just_closed:
            self.ans_count += int(count)

    def bias(self, rule: BudgetRule) -> Dict[int, float]:
        b: Dict[int, float] = {}
        if rule.anti_empty and not self.in_think and self.just_closed and self.ans_count <= 1:
            b[rule.im_end] = -30.0
        if rule.budget <= 0 or not self.in_think:
            return b
        if self.think_count >= rule.budget:
            b[rule.think_close] = 50.0
        elif self.think_count >= rule.budget - rule.ramp:
            frac = (self.think_count - (rule.budget - rule.ramp)) / max(1, rule.ramp)
            b[rule.think_close] = 10.0 * frac * frac
        return b


def budget_bias_rows(ids: Sequence[int], prompt_len: int, rule: BudgetRule) -> List[Dict[int, float]]:
    """Bias for each prediction position p = prompt_len-1 .. len(ids)-2 (logits at p predict ids[p+1])."""
    st = BudgetState.from_prompt(ids[:prompt_len], rule)
    rows = []
    for p in range(prompt_len - 1, len(ids) - 1):
        rows.append(st.bias(rule))
        st.observe(ids[p + 1], rule)
    return rows


def _apply_bias(logits: torch.Tensor, rows: Sequence[Dict[int, float]]) -> torch.Tensor:
    if not any(rows):
        return logits
    logits = logits.clone()
    for i, b in enumerate(rows):
        for t, v in b.items():
            logits[i, t] += v
    return logits


# --------------------------------------------------------------------------------------------------
# rollouts (G samples of one prompt per batch: equal prompt lengths, no padding needed)
# --------------------------------------------------------------------------------------------------
@torch.no_grad()
def generate(model: LoopV3Model, prompt_ids: List[int], k: torch.Tensor, max_new: int, rule: BudgetRule,
             temperature: float = 0.7, top_p: float = 0.95, eos: Sequence[int] = (IM_END,), kv_mode: str = "per_loop",
             prefill_chunk: Optional[int] = None, gen: Optional[torch.Generator] = None) -> List[List[int]]:
    G = k.shape[0]
    dev = model.base.model.embed_tokens.weight.device
    store = KVStore()
    ids = torch.tensor([prompt_ids] * G, device=dev)
    logits = model(ids, k, kv_mode=kv_mode, chunk_size=prefill_chunk, store=store)[:, -1].float()
    states = [BudgetState.from_prompt(prompt_ids, rule) for _ in range(G)]
    out: List[List[int]] = [[] for _ in range(G)]
    done = [False] * G
    for _ in range(max_new):
        for g in range(G):
            for t, v in states[g].bias(rule).items():
                logits[g, t] += v
        if temperature <= 0:
            nxt = logits.argmax(-1)
        else:
            probs = torch.softmax(logits / temperature, -1)
            if top_p < 1.0:
                sp, si = probs.sort(-1, descending=True)
                keep = sp.cumsum(-1) - sp < top_p
                sp = sp * keep
                probs = torch.zeros_like(probs).scatter_(-1, si, sp)
            nxt = torch.multinomial(probs / probs.sum(-1, keepdim=True), 1, generator=gen)[:, 0]
        for g in range(G):
            if done[g]:
                continue
            t = int(nxt[g])
            out[g].append(t)
            states[g].observe(t, rule)
            done[g] = t in eos
        if all(done):
            break
        nxt = torch.tensor([o[-1] if o else eos[0] for o in out], device=dev)[:, None]
        logits = model(nxt, k, kv_mode=kv_mode, store=store)[:, -1].float()
    return out


# --------------------------------------------------------------------------------------------------
# loss
# --------------------------------------------------------------------------------------------------
def reverse_kl_chunked(h_s: torch.Tensor, head_s: Callable, h_t: torch.Tensor, head_t: Callable,
                       bias_rows: Sequence[Dict[int, float]], chunk: int = 256, clamp: float = 10.0,
                       targets: Optional[torch.Tensor] = None, nll_out: Optional[list] = None,
                       backward_scale: Optional[float] = None, ce_weight: float = 0.0) -> torch.Tensor:
    """Sum over positions of KL(p_s || p_t), full vocabulary, never materialising [T, V] at once.
    h_s: student final-norm hidden [N, H] (requires grad); h_t: teacher's, detached, same device.

    backward_scale=None: returns a differentiable total (each chunk's vocabulary-sized intermediates stay alive
    until the caller's backward). backward_scale=s: backpropagates s * (KL + ce_weight * NLL) chunk by chunk into a
    detached copy of h_s, so only one chunk's [chunk, V] intermediates exist at a time, then pushes the accumulated
    gradient through h_s once. Returns detached totals in that mode."""
    fused = backward_scale is not None and h_s.requires_grad
    h = h_s.detach().requires_grad_(True) if fused else h_s
    total = h_s.new_zeros((), dtype=torch.float32)
    for c in range(0, h.shape[0], chunk):
        rows = bias_rows[c:c + chunk]
        ls = F.log_softmax(_apply_bias(head_s(h[c:c + chunk]).float(), rows), -1)
        with torch.no_grad():
            lt = F.log_softmax(_apply_bias(head_t(h_t[c:c + chunk]).float(), rows), -1)
        kl = (ls.exp() * (ls - lt).clamp(-clamp, clamp)).sum()
        nll = None
        if targets is not None:                 # student NLL of its own (verified-correct) tokens, same chunk
            nll = -ls.gather(1, targets[c:c + chunk, None].to(ls.device)).sum()
            if nll_out is not None:
                nll_out.append(nll.detach() if fused else nll)
        if fused:
            ((kl + (ce_weight * nll if nll is not None else 0.0)) * backward_scale).backward()
            kl = kl.detach()
        total = total + kl
    if fused and h.grad is not None:
        h_s.backward(h.grad)
    return total


def teacher_hidden(teacher, ids: torch.Tensor) -> torch.Tensor:
    dev = teacher.model.embed_tokens.weight.device
    with torch.no_grad():
        return teacher.model(input_ids=ids.to(dev)).last_hidden_state


# --------------------------------------------------------------------------------------------------
# trainer
# --------------------------------------------------------------------------------------------------
@dataclass
class TrainCfg:
    steps: int = 200
    prompts_per_step: int = 4
    group: int = 4                       # rollouts per prompt
    k_max: int = 4
    p_k1: float = 0.10                   # extra probability mass pinned to k = 1
    no_loop: bool = False                # control run
    lr: float = 1e-4
    lr_lora: float = 5e-5
    warmup: int = 10
    wd: float = 0.0
    max_new: int = 1024
    budgets: Sequence[int] = (700,)
    ramp: int = 48
    temperature: float = 0.7
    top_p: float = 0.95
    kv_mode: str = "per_loop"
    kl_chunk: int = 256
    grad_clip: float = 1.0
    save_every: int = 50
    seed: int = 0
    eos_id: int = IM_END
    out: str = "runs/p2"
    log_stats: bool = True
    ce_weight: float = 0.1               # NLL on the student's own rollouts that the verifier scores 1.0 (D7 anchor)


def sample_k(cfg: TrainCfg, rng: random.Random) -> int:
    if cfg.no_loop:
        return 1
    return 1 if rng.random() < cfg.p_k1 else rng.randint(1, cfg.k_max)


def rep_rate(toks: List[int], n: int = 4) -> float:
    if len(toks) < 2 * n:
        return 0.0
    grams = [tuple(toks[i:i + n]) for i in range(len(toks) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


class Trainer:
    def __init__(self, student: LoopV3Model, teacher, prompts: List, cfg: TrainCfg,
                 decode: Optional[Callable[[List[int]], str]] = None):
        """prompts: token-id lists, or (ids, record) pairs whose record has a verifier (looped/data/verify.py)."""
        self.s, self.t, self.cfg, self.decode = student, teacher, cfg, decode
        self.prompts = [p if isinstance(p, tuple) else (p, None) for p in prompts]
        self.rng = random.Random(cfg.seed)
        self.gen = torch.Generator(device=student.base.model.embed_tokens.weight.device).manual_seed(cfg.seed)
        loop_p, lora_p = student.loop_parameters(), student.base_lora_parameters()
        if cfg.no_loop:
            student.loop_enabled = False       # bypass the loop path even if --init-adapter restored loop weights
            for p in loop_p:
                p.requires_grad_(False)
            groups = [{"params": lora_p, "lr": cfg.lr_lora}]
        else:
            groups = [{"params": loop_p, "lr": cfg.lr}] + ([{"params": lora_p, "lr": cfg.lr_lora}] if lora_p else [])
        self.opt = torch.optim.AdamW(groups, weight_decay=cfg.wd, betas=(0.9, 0.99))
        for g in self.opt.param_groups:
            g["base_lr"] = g["lr"]
        self.step_i = 0
        os.makedirs(cfg.out, exist_ok=True)
        self.log = open(os.path.join(cfg.out, "train_log.jsonl"), "a")

    def _lr(self):
        c = self.cfg
        w = min(1.0, (self.step_i + 1) / max(1, c.warmup))
        cos = 0.5 * (1 + math.cos(math.pi * min(1.0, self.step_i / max(1, c.steps))))
        for g in self.opt.param_groups:
            g["lr"] = g["base_lr"] * w * (0.1 + 0.9 * cos)

    def step(self) -> Dict[str, float]:
        c, s = self.cfg, self.s
        t0 = time.time()
        sdev = s._dev(s.cfg.loop_start)
        rollouts = []
        s.eval()
        for _ in range(c.prompts_per_step):
            p, rec = self.prompts[self.rng.randrange(len(self.prompts))]
            ks = torch.tensor([sample_k(c, self.rng) for _ in range(c.group)])
            rule = BudgetRule(budget=self.rng.choice(list(c.budgets)), ramp=c.ramp, im_end=c.eos_id)
            comps = generate(s, p, ks, c.max_new, rule, c.temperature, c.top_p, eos=(c.eos_id,), kv_mode=c.kv_mode,
                             gen=self.gen)
            in_think = BudgetState.from_prompt(p, rule).in_think     # prompt ends inside <think>
            for comp, k in zip(comps, ks):
                rw = None
                if rec is not None and self.decode is not None:
                    from data.verify import score
                    rw = score(rec, self.decode(comp), in_think=in_think)
                rollouts.append((p, comp, int(k), rule, rw))
        t_gen = time.time() - t0
        s.train()
        self._lr()
        self.opt.zero_grad(set_to_none=True)
        n_tok = sum(len(r[1]) for r in rollouts)
        per_k: Dict[int, List[float]] = {}
        stats = LoopStats() if c.log_stats else None
        rew_k: Dict[int, List[float]] = {}
        for p, comp, k, rule, rw in rollouts:
            if rw is not None:
                rew_k.setdefault(k, []).append(rw)
            if not comp:
                continue
            ids = torch.tensor([p + comp], device=sdev)
            hs = s(ids, k, kv_mode=c.kv_mode, return_hidden=True, stats=stats)
            ht = teacher_hidden(self.t, ids)
            L = len(p)
            hs_c = hs[0, L - 1:-1]
            ht_c = ht[0, L - 1:-1].to(hs_c.device)
            rows = budget_bias_rows(p + comp, L, rule)
            ce = c.ce_weight > 0 and rw is not None and rw >= 1.0
            nll: list = []
            tgt = torch.tensor(comp, device=hs_c.device) if ce else None
            kl = reverse_kl_chunked(hs_c, s.base.lm_head, ht_c, self.t.lm_head, rows, c.kl_chunk, targets=tgt,
                                    nll_out=nll, backward_scale=1.0 / max(1, n_tok), ce_weight=c.ce_weight)
            per_k.setdefault(k, []).append(float(kl.detach()) / len(comp))
        gn = torch.nn.utils.clip_grad_norm_([p for g in self.opt.param_groups for p in g["params"]], c.grad_clip)
        self.opt.step()
        self.step_i += 1
        rec = {"step": self.step_i, "kl": sum(sum(v) for v in per_k.values()) / max(1, sum(len(v) for v in per_k.values())),
               "kl_by_k": {str(k): sum(v) / len(v) for k, v in sorted(per_k.items())},
               "grad_norm": float(gn), "tokens": n_tok, "gen_s": round(t_gen, 2), "step_s": round(time.time() - t0, 2),
               "rep4": sum(rep_rate(r[1]) for r in rollouts) / len(rollouts),
               "reward_by_k": {str(k): sum(v) / len(v) for k, v in sorted(rew_k.items())},
               "reward": (sum(sum(v) for v in rew_k.values()) / sum(len(v) for v in rew_k.values())) if rew_k else None,
               "closed_think": sum(THINK_CLOSE in r[1] for r in rollouts) / len(rollouts),
               "lr": self.opt.param_groups[0]["lr"]}
        if stats is not None and stats.beta_mean:
            rec.update(beta=sum(stats.beta_mean) / len(stats.beta_mean), step_rel=sum(stats.step_rel) / len(stats.step_rel))
        if stats is not None and stats.router_entropy:
            rec["router_entropy"] = sum(stats.router_entropy) / len(stats.router_entropy)
        self.log.write(json.dumps(rec) + "\n")
        self.log.flush()
        if self.step_i % c.save_every == 0 or self.step_i == c.steps:
            self.save()
        return rec

    def save(self):
        path = os.path.join(self.cfg.out, f"step{self.step_i:05d}.loopbin")
        self.s.save_adapter(path)
        # Kept for inspection; there is no exact resume (--init-adapter is a weights-only warm start).
        torch.save({"opt": self.opt.state_dict(), "step": self.step_i, "rng": self.rng.getstate(),
                    "gen": self.gen.get_state()}, os.path.join(self.cfg.out, "trainer_state.pt"))
        return path

    def run(self):
        while self.step_i < self.cfg.steps:
            print(json.dumps(self.step()), flush=True)


# --------------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------------
def load_prompts(path: str, tok, max_prompt: int) -> List:
    """JSONL from looped/data/build_phase2_data.py (or {"prompt": ...}) -> [(ids, record)]."""
    out = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            msgs = r.get("messages") or [{"role": "user", "content": r["prompt"]}]
            s = tok.apply_chat_template(msgs, tools=r.get("tools"), tokenize=False, add_generation_prompt=True)
            ids = tok.encode(s, add_special_tokens=False)
            if len(ids) <= max_prompt:
                out.append((ids, r if "verifier" in r else None))
    return out


def build_tiny(seed: int, lora_rank: int):
    """Random tiny teacher, and a student = teacher with weight noise standing in for the Q4 gap."""
    import copy
    from loopv3_module import tiny_minicpm5
    teacher = tiny_minicpm5(seed)
    base = copy.deepcopy(teacher)
    g = torch.Generator().manual_seed(seed + 1)
    with torch.no_grad():
        for n, p in base.named_parameters():
            if p.dim() >= 2 and "embed" not in n:
                p.add_(torch.randn(p.shape, generator=g) * p.std() * 0.05)
    cfg = LoopV3Config(hidden_size=64, model_layers=8, n_expert=16, loop_start=3, loop_end=6, k_max=4,
                       d_cond=32, rank_cond=8, rank_lora=8, rank_gate=8, norm_groups=4, base_lora_rank=lora_rank)
    student = LoopV3Model(base, cfg)
    prompts = [[1] + [random.Random(seed + i).randrange(10, 250) for _ in range(12)] + [THINK_OPEN, 3] for i in range(8)]
    return student, teacher.eval(), prompts


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--student-gguf")
    ap.add_argument("--teacher-dir", help="HF dir/repo of stock BF16 MiniCPM5-15B-A2.5B (also gives config/tokenizer)")
    ap.add_argument("--prompts", help="JSONL with 'prompt' or 'messages'")
    ap.add_argument("--init-adapter", help="warm start from a .loopbin v3: weights only (fresh optimizer, step 0, "
                    "new RNG); not an exact resume")
    ap.add_argument("--out", help="run directory (default runs/p2-loop or runs/p2-noloop); must be new or empty")
    ap.add_argument("--overwrite", action="store_true", help="allow writing into a run directory that has artifacts")
    ap.add_argument("--tiny", action="store_true", help="CPU smoke test on random tiny models")
    ap.add_argument("--no-loop", action="store_true", help="control run: base LoRA only, k = 1")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--prompts-per-step", type=int, default=4)
    ap.add_argument("--group", type=int, default=4)
    ap.add_argument("--k-max", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr-lora", type=float, default=5e-5)
    ap.add_argument("--lora-rank", type=int, default=32)
    ap.add_argument("--loop-start", type=int, default=12)
    ap.add_argument("--loop-end", type=int, default=18)
    ap.add_argument("--max-new", type=int, default=1024)
    ap.add_argument("--max-prompt", type=int, default=1024)
    ap.add_argument("--budgets", default="700", help="comma list of think budgets sampled per prompt (0 = none)")
    ap.add_argument("--kv-mode", default="per_loop", choices=["per_loop", "first_loop"])
    ap.add_argument("--teacher-split", type=int, default=24, help="teacher layers [0,N) on cuda:0, rest on cuda:1")
    ap.add_argument("--grad-ckpt", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--save-every", type=int, default=50)
    ap.add_argument("--ce-weight", type=float, default=0.1,
                    help="NLL weight on verified-correct own rollouts (plan D7 anchor; 0 = KL only)")
    a = ap.parse_args(argv)
    a.out = a.out or ("runs/p2-noloop" if a.no_loop else "runs/p2-loop")
    if os.path.isdir(a.out) and os.listdir(a.out) and not a.overwrite:
        ap.error(f"{a.out} already holds artifacts; pick a new --out (the looped and control runs must not share "
                 "one) or pass --overwrite")
    cfg = TrainCfg(steps=a.steps, prompts_per_step=a.prompts_per_step, group=a.group, k_max=a.k_max, no_loop=a.no_loop,
                   lr=a.lr, lr_lora=a.lr_lora, max_new=a.max_new, budgets=[int(x) for x in a.budgets.split(",")],
                   kv_mode=a.kv_mode, seed=a.seed, out=a.out, save_every=a.save_every, ce_weight=a.ce_weight)
    torch.manual_seed(a.seed)
    if a.tiny:
        student, teacher, prompts = build_tiny(a.seed, lora_rank=4)
        cfg.max_new = min(cfg.max_new, 24)
        cfg.budgets = [16]
        cfg.ramp = 8
        cfg.eos_id = 2
    else:
        from transformers import AutoTokenizer
        from gguf_student import load_student_from_gguf
        from loopv3_module import load_base
        tok = AutoTokenizer.from_pretrained(a.teacher_dir)
        teacher = load_base(a.teacher_dir, split_at=a.teacher_split)
        for p in teacher.parameters():
            p.requires_grad_(False)
        base = load_student_from_gguf(a.student_gguf, a.teacher_dir, device="cuda:1")
        vcfg = LoopV3Config(loop_start=a.loop_start, loop_end=a.loop_end, k_max=a.k_max, base_lora_rank=a.lora_rank,
                            kv_mode_trained=a.kv_mode)
        student = LoopV3Model(base, vcfg)
        prompts = load_prompts(a.prompts, tok, a.max_prompt)
        print(f"{len(prompts)} prompts", flush=True)
    if a.init_adapter:
        student.load_adapter(a.init_adapter)
    student.gradient_checkpointing = a.grad_ckpt
    os.makedirs(cfg.out, exist_ok=True)
    with open(os.path.join(cfg.out, "run_config.json"), "w") as f:
        json.dump({**vars(a), "loopv3": student.cfg.__dict__}, f, indent=1, default=str)
    decode = None if a.tiny else (lambda ids: tok.decode(ids, skip_special_tokens=False))
    Trainer(student, teacher, prompts, cfg, decode=decode).run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
