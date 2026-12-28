#!/usr/bin/env python3
"""
Build the Phase 2 prompt set (docs/DYNAMIC_LOOP_PLAN.md D8): fetch → normalise → filter → dedupe → decontaminate
→ mix → split. Writes train.jsonl, val.jsonl and manifest.json (counts, drops by reason, licenses, settings).

  python looped/data/build_phase2_data.py --out data/phase2 --tokenizer openbmb/MiniCPM5-15B-A2.5B

Mixture weights are shares of the *output* prompts; a source that runs short gives its share to the others.
Reasoning-gym prompts are balanced across task types (at most `--rg-per-task` each).
UltraData-RL's card forbids reposting it unchanged: keep the output for training, do not publish it.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import random
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from decontam import build_index, norm_words  # noqa: E402
from sources import SOURCES, load_source  # noqa: E402
from verify import gold_ok  # noqa: E402

DEFAULT_MIX = {
    "ultradata_rl_math": 0.35,
    "nemotron_rl_reasoning_gym": 0.20,
    "ultradata_rl_knowledge": 0.10,
    "nemotron_rl_qa_abstention": 0.10,
    "ultradata_sft_agent": 0.10,
    "ultradata_rl_long_context": 0.10,
    "ultradata_rl_code": 0.05,
}


def prompt_text(rec) -> str:
    return "\n".join(m.get("content") or "" for m in rec["messages"] if m.get("role") in ("user", "system"))


def allocate(avail: dict, mix: dict, total: int) -> dict:
    """Shares of `total`, capped by availability, redistributing the shortfall."""
    want = {k: 0 for k in mix}
    left, active = total, {k for k in mix if avail.get(k, 0) > 0}
    while left > 0 and active:
        wsum = sum(mix[k] for k in active)
        give = {k: max(1, int(left * mix[k] / wsum)) for k in active}
        moved = 0
        for k in sorted(active):
            g = min(give[k], avail[k] - want[k], left - moved)
            want[k] += g
            moved += g
        left -= moved
        active = {k for k in active if want[k] < avail[k]}
        if moved == 0:
            break
    return want


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/phase2")
    ap.add_argument("--cache", default="data/cache")
    ap.add_argument("--total", type=int, default=20000)
    ap.add_argument("--val", type=int, default=500)
    ap.add_argument("--mix", default=None, help='JSON dict overriding DEFAULT_MIX, e.g. {"ultradata_rl_code":0}')
    ap.add_argument("--sources", default=",".join(SOURCES))
    ap.add_argument("--max-prompt-chars", type=int, default=6000)
    ap.add_argument("--max-prompt-tokens", type=int, default=1024)
    ap.add_argument("--lc-max-prompt-chars", type=int, default=32000, help="long-context source only")
    ap.add_argument("--lc-max-prompt-tokens", type=int, default=8192, help="long-context source only")
    ap.add_argument("--tokenizer", default=None, help="HF tokenizer for the token-length filter (chat template applied)")
    ap.add_argument("--rg-per-task", type=int, default=60)
    ap.add_argument("--extra-eval-jsonl", action="append", default=[], help="more eval prompts to decontaminate against")
    ap.add_argument("--offline", action="store_true", help="use cached files only")
    ap.add_argument("--seed", type=int, default=20261228)
    a = ap.parse_args(argv)
    t0 = time.time()
    rng = random.Random(a.seed)
    mix = dict(DEFAULT_MIX, **(json.loads(a.mix) if a.mix else {}))
    srcs = [s for s in a.sources.split(",") if mix.get(s, 0) > 0]

    index, eval_report = build_index(os.path.join(a.cache, "eval"), a.extra_eval_jsonl, offline=a.offline)
    print(f"eval index: {len(index)} items", flush=True)
    tok = None
    if a.tokenizer:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(a.tokenizer)

    drops = collections.defaultdict(collections.Counter)
    contam_examples = collections.defaultdict(list)
    pools, seen = {}, set()
    for s in srcs:
        pool = []
        lc = s == "ultradata_rl_long_context"
        max_chars = a.lc_max_prompt_chars if lc else a.max_prompt_chars
        for rec in load_source(s, a.cache, a.max_prompt_chars, seed=a.seed, lc_max_chars=a.lc_max_prompt_chars):
            if rec is None:
                drops[s]["unusable"] += 1
                continue
            if not gold_ok(rec):
                drops[s]["gold_unverifiable"] += 1
                continue
            text = prompt_text(rec)
            if len(text) > max_chars:
                drops[s]["too_long_chars"] += 1
                continue
            h = hashlib.sha1(" ".join(norm_words(text)).encode()).hexdigest()
            if h in seen:
                drops[s]["duplicate"] += 1
                continue
            reason = index.hit(text)
            if reason:
                drops[s]["contaminated"] += 1
                if len(contam_examples[s]) < 10:
                    contam_examples[s].append({"id": rec["id"], "reason": reason, "prompt": text[:200]})
                continue
            seen.add(h)
            pool.append(rec)
        if s == "nemotron_rl_reasoning_gym":
            by_task = collections.defaultdict(list)
            for r in pool:
                by_task[r["verifier"]["task"]].append(r)
            pool = []
            for t, rs in sorted(by_task.items()):
                rng.shuffle(rs)
                pool += rs[:a.rg_per_task]
                drops[s]["task_cap"] += max(0, len(rs) - a.rg_per_task)
        rng.shuffle(pool)
        pools[s] = pool
        print(f"{s}: {len(pool)} usable  drops={dict(drops[s])}", flush=True)

    # token-length filter only on what could be selected (the tokenizer is slow on long contexts)
    if tok is not None:
        for s, pool in pools.items():
            keep = []
            need = int(a.total * mix[s] * 1.5) + a.val + 50
            for rec in pool:
                if len(keep) >= need:
                    break
                ids = tok.apply_chat_template(rec["messages"], tools=rec.get("tools"), tokenize=True,
                                              add_generation_prompt=True)
                n = len(ids["input_ids"] if hasattr(ids, "keys") else ids)
                if n > (a.lc_max_prompt_tokens if s == "ultradata_rl_long_context" else a.max_prompt_tokens):
                    drops[s]["too_long_tokens"] += 1
                    continue
                rec["prompt_tokens"] = n
                keep.append(rec)
            pools[s] = keep

    want = allocate({s: len(p) for s, p in pools.items()}, {s: mix[s] for s in pools}, a.total + a.val)
    chosen = []
    for s, n in want.items():
        chosen += pools[s][:n]
    rng.shuffle(chosen)
    # val: stratified by source, disjoint from train
    val, train = [], []
    vq = {s: round(a.val * n / max(1, sum(want.values()))) for s, n in want.items()}
    for r in chosen:
        if vq.get(r["source"], 0) > 0:
            val.append(r)
            vq[r["source"]] -= 1
        else:
            train.append(r)
    os.makedirs(a.out, exist_ok=True)
    for name, rows in (("train", train), ("val", val)):
        with open(os.path.join(a.out, f"{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    man = {
        "built": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "seconds": round(time.time() - t0, 1),
        "args": vars(a), "mix": mix, "eval_index": eval_report,
        "counts": {"train": collections.Counter(r["source"] for r in train),
                   "val": collections.Counter(r["source"] for r in val)},
        "verifiers": collections.Counter(r["verifier"]["type"] for r in train),
        "licenses": collections.Counter(r["license"] for r in train + val),
        "drops": {s: dict(c) for s, c in drops.items()},
        "contamination_examples": contam_examples,
        "note": "UltraData-RL-2609 terms: do not redistribute unchanged. CC BY-SA rows (abstention) carry share-alike.",
    }
    json.dump(man, open(os.path.join(a.out, "manifest.json"), "w"), indent=1, default=dict)
    print(json.dumps({"train": len(train), "val": len(val), "by_source": man["counts"]["train"]}, default=dict))
    return 0


if __name__ == "__main__":
    sys.exit(main())
