"""Offline tests for looped/data (verifiers, decontamination, normalisers, mixing, streaming)."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
from build_phase2_data import allocate  # noqa: E402
from decontam import EvalIndex  # noqa: E402
from sources import (norm_abstention, norm_agent, norm_reasoning_gym, norm_ultra_code, norm_ultra_knowledge,  # noqa: E402
                     norm_ultra_math, stream_jsonl)
from verify import score  # noqa: E402

T = lambda s: "<think>\nreasoning\n</think>\n\n" + s


def rec(vtype, answer=None, q="Q?", **v):
    return {"messages": [{"role": "user", "content": q}], "answer": answer, "verifier": {"type": vtype, **v}}


def test_math():
    r = rec("math", "0.5")
    assert score(r, T("so \\boxed{\\dfrac{1}{2}}")) == 1.0
    assert score(r, T("\\boxed{0.6}")) == 0.0
    assert score(r, "<think>\nnever closed \\boxed{0.5}") == 0.0          # out of budget = fail
    assert score(rec("math", "10"), T("\\boxed{x = 10}")) == 1.0


def test_mcq_and_short():
    q = "Pick one\na: 0\nb: 1\nc: 2\nd: 3"
    assert score(rec("mcq", "0", q), T("\\boxed{a}")) == 1.0
    assert score(rec("mcq", "0", q), T("\\boxed{0}")) == 1.0
    assert score(rec("mcq", "0", q), T("\\boxed{b}")) == 0.0
    assert score(rec("short_answer", "Lola Ochoa Ribes"), T("\\boxed{Lola Ochoa Ribes.}")) == 1.0
    assert score(rec("short_answer", "50 years"), T("The answer is 50 years.")) == 1.0
    assert score(rec("short_answer", "CQ Press"), T("It might be CQ Press or Oxford or Penguin or ... " * 5)) == 0.0


def test_abstention():
    r = rec("abstention", "CQ Press")
    assert score(r, T("CQ Press")) == 1.0
    assert score(r, T("I don't know.")) == 0.3
    assert score(r, T("\\boxed{[IDK]}")) == 0.3
    assert score(r, T("Penguin Books")) == 0.0


def test_code_io():
    r = rec("code_io", tests=[{"input": "2 3\n", "output": "5\n"}, {"input": "10 -4\n", "output": "6"}])
    good = T("```python\na,b=map(int,input().split())\nprint(a+b)\n```")
    assert score(r, good) == 1.0
    assert score(r, T("```python\nprint(5)\n```")) == 0.0
    assert score(r, T("```python\nwhile True: pass\n```")) == 0.0
    assert score(r, T("no code")) == 0.0


def test_reasoning_gym():
    rg = pytest.importorskip("reasoning_gym")
    e = rg.create_dataset("basic_arithmetic", size=1, seed=3)[0]
    r = {"messages": [{"role": "user", "content": e["question"]}], "answer": str(e["answer"]),
         "verifier": {"type": "reasoning_gym", "task": "basic_arithmetic", "metadata": e["metadata"]}}
    assert score(r, T(str(e["answer"]))) == 1.0
    assert score(r, T("not a number")) == 0.0


def test_decontam():
    idx = EvalIndex()
    idx.add("aime:1", "Find the number of ordered pairs (x, y) of integers such that x and y are between -100 and 100.")
    idx.add("sq:1", "Who was the director of the 1950 film Rashomon?")        # 9 words: n = 8
    idx.add("tiny", "Hi there")                                               # < 5 words: ignored
    doc = "Background text. " * 50 + "Find the number of ordered pairs (x,y) of integers such that x and y are between -100 and 100. " + "More." * 20
    assert idx.hit(doc).startswith("ngram:aime:1")
    assert idx.hit("who was the director of the 1950 film rashomon").startswith("exact:")
    assert idx.hit("Compute the area of a triangle with sides 3, 4 and 5.") is None
    assert idx.hit("Hi there") is None
    assert idx.hit("Implement an LRUCache class with get and put.").startswith("blocklist")
    assert idx.hit("A snail climbs up a 10 m pole each day.").startswith("blocklist")


def test_normalisers():
    m = norm_ultra_math({"uuid": "Math_1", "query": "What is 1+1?", "ground_truth": "2"})
    assert m["verifier"]["type"] == "math" and "\\boxed{}" in m["messages"][0]["content"]
    assert norm_ultra_math({"uuid": "x", "query": "q", "ground_truth": "a" * 80}) is None
    k = norm_ultra_knowledge({"uuid": "K", "query": "Which?\n\na: 0\nb: 1\nc: 2", "ground_truth": "0"})
    assert k["verifier"]["type"] == "mcq"
    assert norm_ultra_knowledge({"uuid": "K", "query": "Why?", "ground_truth": "x" * 200}) is None
    c = norm_ultra_code({"uuid": "C", "query": "Sum", "ground_truth": {"call_type": "std", "fn_name": None,
                         "inputs": ["1\n", "2\n", "3\n", "4\n"], "outputs": ["1", "2", "3", "4"]}})
    assert len(c["verifier"]["tests"]) == 4
    a = norm_abstention({"id": "law-1", "question": "Who?", "answer": "CQ Press", "license": "CC BY-SA 4.0"})
    assert a["license"] == "cc by-sa 4.0" and len(a["messages"]) == 1          # system prompt dropped
    g = norm_reasoning_gym({"uuid": "u", "question": "2+2?", "answer": "4", "metadata": {"source_dataset": "basic_arithmetic"}})
    assert g["verifier"]["task"] == "basic_arithmetic"
    import random
    ag = norm_agent({"uuid": "A", "messages": [{"role": "system", "content": "s"}, {"role": "user", "content": "u"},
                     {"role": "assistant", "content": "", "reasoning_content": "r"}], "tools": []}, random.Random(0), 1000)
    assert ag["messages"][-1]["role"] == "user" and ag["verifier"]["type"] == "none"


def test_allocate_redistributes():
    w = allocate({"a": 10, "b": 1000, "c": 1000}, {"a": 0.5, "b": 0.25, "c": 0.25}, 100)
    assert w["a"] == 10 and sum(w.values()) == 100 and abs(w["b"] - w["c"]) <= 1


def test_stream_jsonl_truncates_and_skips_long_lines(tmp_path):
    src = tmp_path / "src.jsonl"
    rows = [{"i": 0}, {"i": 1, "big": "x" * 5000}, {"i": 2}, {"i": 3}]
    src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    got = list(stream_jsonl(src.as_uri(), str(tmp_path / "c" / "out.jsonl"), max_line_bytes=1000))
    assert [r["i"] for r in got] == [0, 2, 3]
    assert [r["i"] for r in stream_jsonl("file:///nonexistent", str(tmp_path / "c" / "out.jsonl"))] == [0, 2, 3]  # cached


def test_numeric_ngrams_do_not_match():
    idx = EvalIndex()
    idx.add("m500:487", "Determine the modulo 4 remainder of the following sum: 1 + 2 + 3 + 4 + 5 + 6 + 7 + 8 + 9 + 10 + 11 + 12.")
    assert idx.hit("Multiply these matrices: [[1,2,3],[4,5,6],[7,8,9],[10,11,12]]") is None
    assert idx.hit("Please determine the modulo 4 remainder of the following sum: 1+2+3+4+5+6+7+8+9+10+11+12") is not None


def test_shrink_code_row():
    from sources import shrink_code_row
    r = shrink_code_row({"ground_truth": {"call_type": "std", "inputs": ["1"] * 40 + ["x" * 30000], "outputs": ["1"] * 41}})
    assert len(r["ground_truth"]["inputs"]) == 12
    assert shrink_code_row({"ground_truth": {"call_type": "fn"}}) is None


def test_letter_answers_and_gold_check():
    from verify import gold_ok
    assert score(rec("mcq", "A", "Which one?"), T("\\boxed{A}")) == 1.0
    assert score(rec("mcq", "A", "Which one?"), T("\\boxed{B}")) == 0.0
    assert gold_ok(rec("math", "197")) and not gold_ok(rec("math", "\\[\\boxed{N=197}\\]"))
    assert not gold_ok(rec("abstention", "[]"))


def test_blocklist_is_local():
    idx = EvalIndex()
    doc = "The mud snail inhabits the reservoir. " + "Filler sentence about ecology. " * 30 + "The dam wall was built in 1950."
    assert idx.hit(doc) is None
    assert idx.hit("A snail climbs up a 10 m pole each day and slips back 2 m.").startswith("blocklist")
