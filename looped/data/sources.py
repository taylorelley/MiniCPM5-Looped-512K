"""
Training-prompt sources for Phase 2+ (plan D8): fetch raw rows (cached) and normalise them to one schema:

  {"id", "source", "license", "domain", "messages": [{"role", "content"}...], "tools": list|None,
   "answer": str|None, "verifier": {"type", ...}}

Large shards (UltraData code, long-context, agent) are read only up to `max_bytes` by HTTP streaming, and lines
longer than `max_line_bytes` are skipped without buffering them.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import re
import urllib.request
from typing import Callable, Dict, Iterator, List, Optional

UA = {"User-Agent": "loopv3-data/1.0"}
HF = "https://huggingface.co/datasets/{repo}/resolve/main/{path}"

BOXED = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."
CODE_SUFFIX = ("\n\nWrite a complete Python 3 program that reads from standard input and writes to standard output. "
               "Put the whole program in one ```python code block.")


def stream_jsonl(url: str, cache_path: str, max_bytes: Optional[int] = None, max_line_bytes: int = 4 << 20,
                 shrink: Optional[Callable[[dict], Optional[dict]]] = None, offline: bool = False) -> Iterator[dict]:
    """Yield JSON rows; the rows read are cached (after `shrink`, if given) for reproducible rebuilds."""
    if os.path.exists(cache_path):
        with open(cache_path, "rb") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)
        return
    if offline:
        raise FileNotFoundError(f"--offline and no cached copy at {cache_path} (source {url})")
    os.makedirs(os.path.dirname(cache_path), exist_ok=True)
    tmp = cache_path + ".part"
    read, capped = 0, False

    def emit(line: bytes) -> None:
        if line.strip() and len(line) <= max_line_bytes:
            if shrink is not None:
                row = shrink(json.loads(line))
                if row is None:
                    return
                line = json.dumps(row, ensure_ascii=False).encode()
            out.write(line + b"\n")

    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r, open(tmp, "wb") as out:
        buf, skipping = b"", False
        while True:
            if max_bytes is not None and read >= max_bytes:
                capped = True                   # stopped mid-file: the buffered tail is a partial row
                break
            chunk = r.read(1 << 20)
            if not chunk:
                break
            read += len(chunk)
            buf += chunk
            while True:
                nl = buf.find(b"\n")
                if nl < 0:
                    if len(buf) > max_line_bytes:
                        buf, skipping = b"", True
                    break
                line, buf = buf[:nl], buf[nl + 1:]
                if skipping:
                    skipping = False
                    continue
                emit(line)
        if not capped and not skipping and buf.strip():   # natural EOF: last row had no trailing newline
            emit(buf)
    os.replace(tmp, cache_path)
    yield from stream_jsonl(url, cache_path)


def _id(*parts) -> str:
    return hashlib.sha1("|".join(map(str, parts)).encode()).hexdigest()[:16]


def _user(text: str) -> List[dict]:
    return [{"role": "user", "content": text}]


# --------------------------------------------------------------------------------------------------
# normalisers: raw row -> record or None
# --------------------------------------------------------------------------------------------------
def norm_ultra_math(r: dict) -> Optional[dict]:
    gt = str(r.get("ground_truth") or "").strip()
    if not gt or len(gt) > 40:
        return None
    q = r["query"] if "\\boxed" in r["query"] else r["query"] + BOXED
    return {"id": r["uuid"], "source": "ultradata_rl_math", "license": "apache-2.0+upstream", "domain": "math",
            "messages": _user(q), "tools": None, "answer": gt, "verifier": {"type": "math"}}


_OPT = re.compile(r"^\s*\(?[a-jA-J][\):.]\s+\S", re.M)


def norm_ultra_knowledge(r: dict) -> Optional[dict]:
    gt = str(r.get("ground_truth") or "").strip()
    if not gt or len(gt) > 64:
        return None              # long free-text answers can't be checked automatically
    mcq = len(_OPT.findall(r["query"])) >= 2 or bool(re.fullmatch(r"[A-Ja-j]", gt))
    q = r["query"] if "\\boxed" in r["query"] else r["query"] + BOXED
    return {"id": r["uuid"], "source": "ultradata_rl_knowledge", "license": "apache-2.0+upstream", "domain": "knowledge",
            "messages": _user(q), "tools": None, "answer": gt, "verifier": {"type": "mcq" if mcq else "short_answer"}}


def norm_ultra_long_context(r: dict, max_chars: int) -> Optional[dict]:
    gt = str(r.get("ground_truth") or "").strip()
    if not gt or len(gt) > 64 or len(r["query"]) > max_chars:
        return None
    q = r["query"] + "\n\nAnswer concisely and put your final answer within \\boxed{}."
    return {"id": r["uuid"], "source": "ultradata_rl_long_context", "license": "apache-2.0+upstream",
            "domain": "long_context", "messages": _user(q), "tools": None, "answer": gt,
            "verifier": {"type": "short_answer"}}


def shrink_code_row(r: dict, max_tests: int = 12, max_io: int = 20000) -> Optional[dict]:
    """Cut a code row to its first usable tests before caching (rows are megabytes of test data)."""
    gt = r.get("ground_truth") or {}
    if isinstance(gt, str):
        gt = json.loads(gt)
    if gt.get("call_type") != "std":
        return None
    keep = [(i, o) for i, o in zip(gt.get("inputs", []), gt.get("outputs", [])) if len(i) <= max_io and len(o) <= max_io]
    r["ground_truth"] = {**gt, "inputs": [i for i, _ in keep[:max_tests]], "outputs": [o for _, o in keep[:max_tests]]}
    return r


def norm_ultra_code(r: dict, max_tests: int = 12, max_io: int = 20000) -> Optional[dict]:
    gt = r.get("ground_truth") or {}
    if isinstance(gt, str):
        gt = json.loads(gt)
    if gt.get("call_type") != "std":
        return None
    tests = [{"input": i, "output": o} for i, o in zip(gt.get("inputs", []), gt.get("outputs", []))
             if len(i) <= max_io and len(o) <= max_io][:max_tests]
    if len(tests) < 3:
        return None
    return {"id": r["uuid"], "source": "ultradata_rl_code", "license": "apache-2.0+upstream", "domain": "code",
            "messages": _user(r["query"] + CODE_SUFFIX), "tools": None, "answer": None,
            "verifier": {"type": "code_io", "tests": tests}}


def norm_abstention(r: dict) -> Optional[dict]:
    q, a = (r.get("question") or "").strip(), (r.get("answer") or "").strip()
    if not q or not a:
        return None
    # No system prompt: the eval suite asks bare questions and detects natural-language abstention, so the
    # dataset's "\boxed{[IDK]}" instruction is dropped; the verifier accepts both forms (score 0.3).
    return {"id": r.get("id") or _id(q), "source": "nemotron_rl_qa_abstention",
            "license": (r.get("license") or "cc-by-4.0").lower(), "domain": "abstention",
            "messages": _user(q), "tools": None, "answer": a, "verifier": {"type": "abstention"}}


def norm_reasoning_gym(r: dict, task_ok: Optional[Callable[[str], bool]] = None) -> Optional[dict]:
    md = r.get("metadata") or {}
    task = md.get("source_dataset")
    q = r.get("question") or ""
    if not task or not q or r.get("answer") is None:
        return None
    if task_ok is not None and not task_ok(task):
        return None
    return {"id": r.get("uuid") or _id(task, q), "source": "nemotron_rl_reasoning_gym", "license": "cc-by-4.0",
            "domain": f"reasoning_gym/{task}", "messages": _user(q), "tools": None, "answer": str(r["answer"]),
            "verifier": {"type": "reasoning_gym", "task": task, "metadata": md}}


def norm_agent(r: dict, rng: random.Random, max_chars: int) -> Optional[dict]:
    """Prompt = conversation up to (not including) one assistant turn; KL-only format anchor."""
    msgs = r.get("messages") or []
    if isinstance(msgs, str):
        msgs = json.loads(msgs)
    cut = [i for i, m in enumerate(msgs) if m.get("role") == "assistant" and i > 0]
    if not cut:
        return None
    for i in rng.sample(cut, len(cut)):
        prefix = [{k: v for k, v in m.items() if k != "reasoning_content"} for m in msgs[:i]]
        if len(json.dumps(prefix, ensure_ascii=False)) + len(json.dumps(r.get("tools") or [])) <= max_chars:
            return {"id": f"{r['uuid']}@{i}", "source": "ultradata_sft_agent", "license": "apache-2.0",
                    "domain": f"agent/{r.get('domain', '')}", "messages": prefix, "tools": r.get("tools") or None,
                    "answer": None, "verifier": {"type": "none"}}
    return None


# --------------------------------------------------------------------------------------------------
# source registry
# --------------------------------------------------------------------------------------------------
def _rg_scoreable():
    try:
        import reasoning_gym as rg
    except ImportError:
        return lambda t: False

    def ok(t):
        try:
            rg.get_score_answer_fn(t)
            return True
        except Exception:
            return False
    return ok


def load_source(name: str, cache: str, max_chars: int, seed: int = 0, max_bytes: Optional[int] = None,
                lc_max_chars: int = 32000, offline: bool = False) -> Iterator[dict]:
    import functools
    stream_jsonl_ = functools.partial(stream_jsonl, offline=offline)
    U = "openbmb/UltraData-RL-2609"
    rng = random.Random(seed)
    c = lambda *p: os.path.join(cache, *p)
    if name == "ultradata_rl_math":
        for i in range(1, 5):
            for r in stream_jsonl_(HF.format(repo=U, path=f"data/Math/Math_part-{i}-of-4.jsonl"), c("ultra", f"math{i}.jsonl")):
                yield norm_ultra_math(r)
    elif name == "ultradata_rl_knowledge":
        for i in (1, 2):
            for r in stream_jsonl_(HF.format(repo=U, path=f"data/Knowledge/Knowledge_part-{i}-of-2.jsonl"), c("ultra", f"know{i}.jsonl")):
                yield norm_ultra_knowledge(r)
    elif name == "ultradata_rl_long_context":
        for r in stream_jsonl_(HF.format(repo=U, path="data/Long_Context/Long_Context_part-1-of-2.jsonl"),
                              c("ultra", "lc1_head.jsonl"), max_bytes=max_bytes or (200 << 20)):
            yield norm_ultra_long_context(r, lc_max_chars)
    elif name == "ultradata_rl_code":
        for r in stream_jsonl_(HF.format(repo=U, path="data/Code/Code_part-01-of-12.jsonl"), c("ultra", "code1_head_v2.jsonl"),
                              max_bytes=max_bytes or (3 << 30), max_line_bytes=128 << 20, shrink=shrink_code_row):
            yield norm_ultra_code(r)
    elif name == "nemotron_rl_qa_abstention":
        for r in stream_jsonl_(HF.format(repo="nvidia/Nemotron-RL-QA-Abstention-v1", path="data/train.jsonl"), c("nemo", "abst.jsonl")):
            yield norm_abstention(r)
    elif name == "nemotron_rl_reasoning_gym":
        ok = _rg_scoreable()
        for r in stream_jsonl_(HF.format(repo="nvidia/Nemotron-RL-ReasoningGym-v1", path="data/train.jsonl"), c("nemo", "rg.jsonl")):
            yield norm_reasoning_gym(r, ok)
    elif name == "ultradata_sft_agent":
        A = "openbmb/UltraData-SFT-Agent-2609"
        for part in ("Tool_Use/Tool_Use_part-5-of-9", "General_Agent/General_Agent_part-16-of-32"):
            for r in stream_jsonl_(HF.format(repo=A, path=f"data/{part}.jsonl"), c("agent", part.split("/")[1] + "_head.jsonl"),
                                  max_bytes=max_bytes or (60 << 20)):
                yield norm_agent(r, rng, max_chars)
    else:
        raise KeyError(name)


SOURCES = ["ultradata_rl_math", "nemotron_rl_reasoning_gym", "ultradata_rl_knowledge", "nemotron_rl_qa_abstention",
           "ultradata_sft_agent", "ultradata_rl_long_context", "ultradata_rl_code"]
