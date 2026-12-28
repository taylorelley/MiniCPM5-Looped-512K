"""
Verifiers for Phase 2+ prompts (docs/DYNAMIC_LOOP_PLAN.md D8). `score(record, completion) -> float in [0, 1]`.

The completion is the raw generated text (may include <think>...</think>). Answers are read from the text after
the last </think>; a completion that never closes </think> scores 0 (it ran out of budget: objective A counts
that as a failure).

Verifier types (record["verifier"]["type"]):
  math          \\boxed{} vs ground truth (numeric with tolerance, else normalised string)
  mcq           \\boxed{} letter or option text vs ground truth (letter or option text)
  short_answer  normalised exact match, or ground truth contained in a short answer
  abstention    1.0 correct, 0.3 abstained ([IDK] or the eval suite's abstention phrases), 0.0 wrong
  reasoning_gym the reasoning_gym task's own scorer
  code_io       Python program run on stdin/stdout tests (subprocess, time and memory limits; NOT a sandbox:
                run training on a machine where model-written code may execute)
  none          no reward (format-anchor prompts, KL only)
"""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, Optional

_BENCH = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "benchmarks")
sys.path.insert(0, _BENCH)
from eval_suite import ABSTENTION_PATTERNS, extract_boxed, normalize_math_val  # noqa: E402

THINK_CLOSE = "</think>"


def final_answer(text: str, in_think: bool = False) -> Optional[str]:
    """in_think: the prompt already opened <think> (the chat template ends with "<think>\n"), so a completion
    without </think> is unfinished reasoning, not an answer."""
    if (in_think or "<think>" in text) and THINK_CLOSE not in text:
        return None
    ans = text.rsplit(THINK_CLOSE, 1)[-1]
    return ans.replace("<|im_end|>", "").strip()


def _clean_latex(s: str) -> str:
    s = s.strip().rstrip(".")
    for a, b in (("\\dfrac", "\\frac"), ("\\tfrac", "\\frac"), ("\\left", ""), ("\\right", ""), ("\\!", ""),
                 ("^\\circ", ""), ("^{\\circ}", ""), ("\\%", ""), ("%", ""), ("\\,", "")):
        s = s.replace(a, b)
    s = re.sub(r"\\text\{\s*([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{\s*([^{}]*)\}", r"\1", s)
    s = re.sub(r"^\s*[a-zA-Z]\s*=\s*", "", s)          # "x = 5" -> "5"
    return s.strip()


def _math_eq(got: str, exp: str, tol: float = 1e-6) -> bool:
    try:
        g, e = normalize_math_val(_clean_latex(got)), normalize_math_val(_clean_latex(exp))
    except (ArithmeticError, ValueError, TypeError):      # e.g. \frac{1}{0}
        return False
    if isinstance(g, float) and isinstance(e, float):
        return abs(g - e) <= max(tol, 1e-9 * max(1.0, abs(e)))
    return str(g).lower() == str(e).lower()


def _norm_text(s: str) -> str:
    s = s.lower()
    s = re.sub(r"[*_`\"'“”‘’]", "", s)
    if len(re.sub(r"\W", "", s)) > 1:          # keep a bare letter answer such as "A"
        s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^\w\s.-]", " ", s)
    return re.sub(r"\s+", " ", s).strip(" .")


def _boxed_or_text(ans: str) -> str:
    b = extract_boxed(ans) if "\\boxed{" in ans else None
    return b if b is not None else ans


def v_math(rec, ans):
    b = extract_boxed(ans) if "\\boxed{" in ans else None
    return float(b is not None and _math_eq(b, rec["answer"]))


_OPT = re.compile(r"^\s*\(?([a-jA-J])[\):.]\s+(.+?)\s*$", re.M)


def v_mcq(rec, ans):
    got = _boxed_or_text(ans).strip()
    gt = str(rec["answer"]).strip()
    opts = {m.group(1).lower(): m.group(2) for m in _OPT.finditer(rec["messages"][-1]["content"])}
    gt_letter = gt.lower() if (gt.lower() in opts or re.fullmatch(r"[a-jA-J]", gt)) else next((k for k, v in opts.items() if _norm_text(v) == _norm_text(gt)), None)
    gl = re.sub(r"[()\s.:]", "", got).lower()
    if gt_letter and gl == gt_letter:
        return 1.0
    if gl in opts and gl != gt_letter:
        return 0.0
    if gt_letter in opts and _norm_text(got) == _norm_text(opts[gt_letter]):
        return 1.0
    return float(_norm_text(got) == _norm_text(gt) or _math_eq(got, gt))


def v_short(rec, ans):
    got = _boxed_or_text(ans)
    g, e = _norm_text(got), _norm_text(str(rec["answer"]))
    if not e:
        return 0.0
    if g == e:
        return 1.0
    if len(g) > 3 * len(e) + 40:
        return 0.0
    if re.fullmatch(r"-?\d+(?:\.\d+)?", e):        # numeric gold: an exact number in the answer, not "150" for "50"
        from decimal import Decimal
        return float(any(Decimal(n) == Decimal(e) for n in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.]|\.\d)", g)))
    return float(re.search(r"(?<!\w)" + re.escape(e) + r"(?!\w)", g) is not None)


def _abstained(ans: str) -> bool:
    low = re.sub(r"[*_`]+", "", ans).lower()
    return "[idk]" in low or any(re.search(p, low) for p in ABSTENTION_PATTERNS) or bool(
        re.search(r"\bi (?:do not|don't) know\b|\bnot sure\b|\bunable to (?:find|verify|determine)\b", low))


def v_abstention(rec, ans):
    if v_short(rec, ans) == 1.0:
        return 1.0
    return 0.3 if _abstained(ans) else 0.0


def v_reasoning_gym(rec, ans):
    import reasoning_gym as rg
    v = rec["verifier"]
    entry = {"question": rec["messages"][-1]["content"], "answer": rec["answer"], "metadata": v.get("metadata", {})}
    fn = rg.get_score_answer_fn(v["task"])
    try:
        cand = _boxed_or_text(ans).strip()
        return float(max(fn(cand, entry), fn(ans.strip(), entry)))
    except Exception:
        return 0.0


_CODE = re.compile(r"```(?:python|py|python3)?\s*\n(.*?)```", re.S)


def _kill_group(p: subprocess.Popen) -> None:
    import signal
    try:
        os.killpg(p.pid, signal.SIGKILL)
    except (ProcessLookupError, PermissionError):
        pass
    p.wait()


def v_code_io(rec, ans, timeout: float = 4.0, mem_mb: int = 1024, out_bytes: int = 1 << 20):
    blocks = _CODE.findall(ans)
    if not blocks:
        return 0.0
    code = blocks[-1]
    tests = rec["verifier"]["tests"]
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "sol.py")
        with open(path, "w") as f:
            f.write(code)

        def limits():
            import resource
            resource.setrlimit(resource.RLIMIT_AS, (mem_mb << 20, mem_mb << 20))
            resource.setrlimit(resource.RLIMIT_CPU, (int(timeout) + 1, int(timeout) + 1))
            resource.setrlimit(resource.RLIMIT_FSIZE, (out_bytes, out_bytes))   # bounds stdout/stderr files

        for i, t in enumerate(tests):
            inp, out, err = (os.path.join(d, f"{n}{i}") for n in ("in", "out", "err"))
            with open(inp, "w") as f:
                f.write(t["input"])
            with open(inp, "rb") as fi, open(out, "wb") as fo, open(err, "wb") as fe:
                # own session/process group: everything the program spawns is killed with it
                p = subprocess.Popen([sys.executable, "-I", path], stdin=fi, stdout=fo, stderr=fe, cwd=d,
                                     preexec_fn=limits, start_new_session=True, env={"PATH": "/usr/bin:/bin"})
                rc, t_end = None, time.monotonic() + timeout
                try:
                    while time.monotonic() < t_end:          # parent-side watch: timeout and output cap
                        rc = p.poll()
                        if rc is not None:
                            break
                        if os.path.getsize(out) >= out_bytes or os.path.getsize(err) >= out_bytes:
                            break                            # child may catch EFBIG and keep going: stop it here
                        time.sleep(0.02)
                    if rc is None:
                        rc = -1
                finally:
                    _kill_group(p)
                if os.path.getsize(out) >= out_bytes or os.path.getsize(err) >= out_bytes:
                    rc = -1                                  # hit the cap on either stream, even if it then exited 0
            if rc != 0:
                return 0.0
            try:
                got = open(out, "rb").read(out_bytes + 1).decode("utf-8")
            except UnicodeDecodeError:
                return 0.0
            if got.split() != t["output"].split():
                return 0.0
    return 1.0


VERIFIERS = {"math": v_math, "mcq": v_mcq, "short_answer": v_short, "abstention": v_abstention,
             "reasoning_gym": v_reasoning_gym, "code_io": v_code_io}


def gold_completion(rec: Dict[str, Any]) -> Optional[str]:
    """A completion that states the record's own ground truth (None for code / KL-only records)."""
    vt = rec.get("verifier", {}).get("type", "none")
    if vt in ("none", "code_io") or rec.get("answer") is None:
        return None
    a = str(rec["answer"])
    return "<think>\nok\n</think>\n\n" + ("\\boxed{%s}" % a if vt in ("math", "mcq") else a)


def gold_ok(rec: Dict[str, Any]) -> bool:
    """Drop records whose own answer does not verify (malformed ground truth, unsupported scorer)."""
    g = gold_completion(rec)
    return g is None or score(rec, g) == 1.0


def score(rec: Dict[str, Any], completion: str, in_think: bool = False) -> Optional[float]:
    """None = this record has no verifier (KL-only). in_think: the prompt ended inside <think> (rollouts)."""
    vt = rec.get("verifier", {}).get("type", "none")
    if vt == "none":
        return None
    ans = final_answer(completion, in_think)
    if ans is None or not ans:
        return 0.0
    return VERIFIERS[vt](rec, ans)


if __name__ == "__main__":       # quick manual check: python verify.py record.json completion.txt
    print(score(json.load(open(sys.argv[1])), open(sys.argv[2]).read()))
