"""
Decontamination against every eval this project reports (docs/HF_RL_DATASETS_SPEC.md §5, extended per plan D8):
  - the 42 gatekeeper tasks (benchmarks/tasks/*.json)
  - the 12 Blind Vault benchmarks (README §3B), fetched from the Hugging Face dataset viewer
  - the spec's coding and trap-puzzle blocklists
  - optional extra eval JSONL files (e.g. the dev gates' val.jsonl)

A training prompt is dropped if, for any eval item,
  (a) ≥ 25 % of the eval item's informative word n-grams (n = 8, or its length if shorter, min 5; at least two
      real words per n-gram) occur in the prompt, or
  (b) its normalised text equals the eval item's, or
  (c) it matches a blocklist pattern.
(a) is measured relative to the eval item, so an eval question embedded inside a long document is caught.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.parse
import urllib.request
from collections import defaultdict
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

UA = {"User-Agent": "loopv3-data/1.0"}
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BLIND_VAULT: List[Tuple[str, str, str, Sequence[str]]] = [
    ("MathArena/aime_2025", "default", "train", ["problem"]),
    ("MathArena/aime_2026", "default", "train", ["problem"]),
    ("MathArena/hmmt_feb_2025", "default", "train", ["problem"]),
    ("MathArena/hmmt_feb_2026", "default", "train", ["problem"]),
    ("HuggingFaceH4/MATH-500", "default", "test", ["problem"]),
    ("evalplus/humanevalplus", "default", "test", ["prompt"]),
    ("evalplus/mbppplus", "default", "test", ["prompt"]),
    ("google/IFEval", "default", "train", ["prompt"]),
    ("facebook/Multi-IF", "default", "train", ["turn_1_prompt", "turn_2_prompt", "turn_3_prompt"]),
    ("allenai/coconot", "original", "test", ["prompt"]),
    ("allenai/coconot", "contrast", "test", ["prompt"]),
    ("google/simpleqa-verified", "simpleqa_verified", "eval", ["problem"]),
]

BLOCKLIST = [  # spec §5 items 3–4
    r"merge[_ ]intervals", r"\blrucache\b|\blru cache\b", r"lexicographical(?:ly)? (?:smallest )?topological|lex_topo_sort",
    r"wildcard (?:pattern )?match|\bis_match\b", r"decode_string|3\[a2\[c\]\]", r"max_sliding_window|sliding window maximum",
    r"\bquery_path\b", r"\btokenbucket\b|token bucket", r"spiral_order|spiral order",
    r"snail\b.{0,120}\b(?:climb|crawl)\w*\b.{0,120}\b(?:pole|well|wall)\b", r"three light switches|3 light switches|three (?:light )?bulbs",
    r"25 countries.{0,120}alphabetical", r"1/a\s*\+\s*1/b\s*=\s*1/12|\\frac\{1\}\{a\}\s*\+\s*\\frac\{1\}\{b\}\s*=\s*\\frac\{1\}\{12\}",
    r"at least one of us is a knave", r"mutilated chessboard", r"banana.{0,120}no (?:two )?adjacent a",
    r"7\s*\^\s*\{?2026\}?\s*(?:mod|\\bmod|\\pmod|\\mod)", r"2\s*\^\s*\{?100\}?\s*\+\s*3\s*\^\s*\{?100\}?",
]
_BLOCK = re.compile("|".join(f"(?:{p})" for p in BLOCKLIST), re.I | re.S)


def norm_words(s: str) -> List[str]:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).split()


def informative(g: Tuple[str, ...]) -> bool:
    """At least two real words: n-grams of bare numbers/symbols ("1 2 3 4 5 6 7 8") match everywhere."""
    return sum(len(t) >= 3 and t.isalpha() for t in g) >= 2


class EvalIndex:
    def __init__(self, min_words: int = 5, n: int = 8, threshold: float = 0.25):
        self.n, self.min_words, self.threshold = n, min_words, threshold
        self.items: List[Tuple[str, int]] = []                  # (eval id, n-gram count)
        self.grams: Dict[int, Dict[Tuple[str, ...], List[int]]] = defaultdict(lambda: defaultdict(list))
        self.exact: Dict[str, int] = {}

    def add(self, eid: str, text: str) -> None:
        w = norm_words(text)
        if len(w) < self.min_words:
            return
        n = min(self.n, len(w))
        gs = {g for g in (tuple(w[i:i + n]) for i in range(len(w) - n + 1)) if informative(g)}
        if not gs:
            return
        idx = len(self.items)
        self.items.append((eid, len(gs)))
        for g in gs:
            self.grams[n][g].append(idx)
        self.exact[" ".join(w)] = idx

    def __len__(self):
        return len(self.items)

    def hit(self, text: str) -> Optional[str]:
        """Return the reason the text is contaminated, or None."""
        m = _BLOCK.search(text)
        if m:
            return f"blocklist:{m.group(0)[:40]}"
        w = norm_words(text)
        if " ".join(w) in self.exact:
            return f"exact:{self.items[self.exact[' '.join(w)]][0]}"
        counts: Dict[int, int] = defaultdict(int)
        for n, table in self.grams.items():
            seen = set()
            for i in range(len(w) - n + 1):
                g = tuple(w[i:i + n])
                if g in seen:
                    continue
                seen.add(g)
                for idx in table.get(g, ()):
                    counts[idx] += 1
        for idx, c in counts.items():
            eid, tot = self.items[idx]
            if c / tot >= self.threshold:
                return f"ngram:{eid}:{c}/{tot}"
        return None


def _get_json(url: str, tries: int = 4):
    for t in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=60) as r:
                return json.load(r)
        except Exception:
            if t == tries - 1:
                raise
            time.sleep(2 ** t)


def fetch_viewer_rows(dataset: str, config: str, split: str) -> List[dict]:
    q = urllib.parse.urlencode
    rows, off = [], 0
    while True:
        d = _get_json("https://datasets-server.huggingface.co/rows?" + q(
            {"dataset": dataset, "config": config, "split": split, "offset": off, "length": 100}))
        batch = [r["row"] for r in d.get("rows", [])]
        rows += batch
        off += len(batch)
        if not batch or off >= d.get("num_rows_total", 0):
            return rows


def build_index(cache_dir: str, extra_jsonl: Iterable[str] = (), offline: bool = False) -> Tuple[EvalIndex, dict]:
    """Build the index; Blind Vault texts are cached in cache_dir/blind_vault.json."""
    idx, report = EvalIndex(), {}
    for f in sorted(os.listdir(os.path.join(ROOT, "benchmarks", "tasks"))):
        if f.endswith(".json"):
            items = json.load(open(os.path.join(ROOT, "benchmarks", "tasks", f)))
            for it in items:
                idx.add(f"gate:{it['id']}", it["prompt"])
            report[f"gate/{f}"] = len(items)
    cache = os.path.join(cache_dir, "blind_vault.json")
    required = {f"{ds}:{cfg}" for ds, cfg, _, _ in BLIND_VAULT}
    bv = json.load(open(cache)) if os.path.exists(cache) else None
    if bv is not None and (required - set(bv) or not all(bv[k] for k in required)):
        if offline:
            raise RuntimeError(f"{cache} is incomplete (missing or empty: {sorted(k for k in required if not bv.get(k))}); "
                               "rerun without --offline to refetch the Blind Vault")
        bv = None                                   # refetch: decontamination must cover all 12 benchmarks
    if bv is None and offline:
        raise RuntimeError(f"--offline but no Blind Vault cache at {cache}; run once online (or copy the cache) first")
    if bv is None:
        bv = {}
        for ds, cfg, split, fields in BLIND_VAULT:
            rows = fetch_viewer_rows(ds, cfg, split)
            if not rows:
                raise RuntimeError(f"Blind Vault {ds}:{cfg}/{split} returned no rows; refusing to build without it")
            texts = []
            for r in rows:
                for fld in fields:
                    v = r.get(fld)
                    if isinstance(v, (dict, list)):
                        v = json.dumps(v, ensure_ascii=False)
                    if v:
                        texts.append(v)
            if not texts:
                raise RuntimeError(f"Blind Vault {ds}:{cfg}/{split}: no rows have any of the fields {fields}")
            bv[f"{ds}:{cfg}"] = texts
        os.makedirs(cache_dir, exist_ok=True)
        json.dump(bv, open(cache, "w"))
    for key, texts in bv.items():
        for i, t in enumerate(texts):
            idx.add(f"bv:{key}:{i}", t)
        report[f"blind_vault/{key}"] = len(texts)
    for p in extra_jsonl:
        n = 0
        for line in open(p):
            r = json.loads(line)
            t = r.get("prompt") or r.get("question")
            texts = [t] if t else [str(m.get("content") or "") for m in (r.get("messages") or [])]
            for j, tx in enumerate(texts):                  # each message on its own: a short question must not
                if tx.strip():                              # be diluted by a follow-up such as "Continue."
                    idx.add(f"extra:{os.path.basename(p)}:{n}:{j}", tx)
            n += 1
        report[f"extra/{os.path.basename(p)}"] = n
    report["indexed_items"] = len(idx)
    return idx, report
