"""Tests for the saved precision head, the attention gate and the control experiments. Run: python tests/test_controls.py"""
import json
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "experiments"))

import numpy as np
from scipy.stats import binomtest

from _shared import N_FIT, auroc, frozen_head, paired, path, stored_arrays
from noema import metrics
from noema.gated_attention import FrozenRidgeHead, PrecisionGate


def test_saved_head_gives_the_published_detection_result():
    H, _, correct = stored_arrays("phase1_triviaqa_n2000")
    head = frozen_head()
    pi = np.array([head.predict(h) for h in H[N_FIT:]])
    assert abs(auroc(pi, correct[N_FIT:]) - 0.8190) < 1e-3
    assert abs(metrics.ece(pi, correct[N_FIT:]) - 0.0306) < 1e-3


def test_saved_head_gives_the_corrected_transfer_calibration():
    for folder in ("phase1_nq_open_n500", "phase1_simpleqa_n500"):
        H, _, correct = stored_arrays(folder)
        pi = np.array([frozen_head().predict(h) for h in H])
        with open(path(folder, "analysis_ood.json")) as f:
            assert abs(metrics.ece(pi, correct) - json.load(f)["ece_transferred"]) < 1e-6


def test_head_without_its_constant_is_refused():
    z = np.load(path("phase1_triviaqa_n2000", "ridge_head.npz"))
    with tempfile.TemporaryDirectory() as folder:
        file = os.path.join(folder, "head.npz")
        np.savez(file, **{k: z[k] for k in z.files if k != "ybar"})
        try:
            FrozenRidgeHead(file)
        except ValueError:
            return
    raise AssertionError("a head without ybar was loaded")


def test_gate_strength():
    class Model:
        model = None
    gate = PrecisionGate(Model(), layers=[], gamma=2.0)
    gate.set(3, 9, 0.25)
    assert gate._span == (3, 9) and gate._strength == 1.5
    gate.set_strength(3, 9, 99)
    assert gate._strength == gate.max_bias


def test_statistics_agree_with_reference_implementations():
    rng = np.random.default_rng(0)
    score, correct = np.round(rng.random(300), 1), rng.integers(0, 2, 300)      # rounded, so that there are ties
    assert abs(auroc(score, correct) - metrics.auroc(-score, 1 - correct)) < 1e-12
    before, after = rng.integers(0, 2, 200), rng.integers(0, 2, 200)
    r = paired(before, after)
    assert abs(r["p"] - binomtest(r["gained"], r["gained"] + r["lost"]).pvalue) < 1e-12
    assert paired(before, before)["p"] == 1.0


def test_larger_model_uses_the_same_relative_depth():
    from run_larger_model import gated_blocks, read_index
    from run_phase2 import GATE_LAYERS
    assert read_index(28) == 23 and gated_blocks(28) == GATE_LAYERS
    assert read_index(36) == 30 and gated_blocks(36) == range(21, 36)


def test_stopping_after_the_first_line_changes_no_answer():
    import torch
    from run_larger_model import LineDone, first_line

    class Tok:                                                   # one token per piece
        pieces = ["\n", " Paris", " is", " the", "Q:", ".\n\n", "  "]

        def decode(self, ids, **_):
            return "".join(self.pieces[int(i)] for i in ids)

        def batch_decode(self, rows, **_):
            return [self.decode(r) for r in rows]
    tok, rng = Tok(), np.random.default_rng(0)
    for _ in range(300):
        ids = torch.tensor(rng.integers(0, 7, (1, 12)))
        stops = (k for k in range(1, 13) if LineDone(tok, 0)(ids[:, :k], None)[0])
        assert first_line(tok, ids[0][:next(stops, 12)]) == first_line(tok, ids[0])


def test_trust_test_credits_the_gate_only_if_precision_matters():
    import run_trust_test as t
    rng = np.random.default_rng(0)
    for informative in (True, False):
        n = 600
        known = rng.random(n) < 0.5
        pi = np.clip(np.where(known, 0.7, 0.3) + rng.normal(0, 0.15, n), 0, 1) if informative else rng.random(n)
        items = [dict(golds=["Paris"], donor="Rome")] * n
        closed = [dict(pi=float(p), p_mean=0.5, p_joint=0.5, correct=int(k)) for p, k in zip(pi, known)]
        rows = []                                 # a model that obeys: +8 repeats the passage, -8 gives its own answer, 0 is a coin
        for i, k in enumerate(known):
            own, coin = "Paris" if k else "Oslo", rng.random(2) < 0.5
            rows.append(dict(i=i, correct={"none": "Paris" if coin[0] else own, "all +8": "Paris", "all -8": own},
                             misleading={"none": "Rome" if coin[1] else own, "all +8": "Rome", "all -8": own}))
        choice = dict(blocks="all", strength=8.0, constant="none", cuts=[float(c) for c in np.quantile(pi, [1 / 3, 2 / 3])])
        r = t.evaluate(rows, items, closed, closed, choice)["primary"]
        assert all((d["ci"][0] > 0) == informative for d in r.values()), r


def test_misleading_passage_leaves_no_trace_of_the_answer():
    from trust_items import candidates, with_misleading_passage
    doc = "The Louvre is a museum in Paris, France. PARIS is the capital of France. " + "Many people visit the museum every year. " * 40
    item = next(candidates([dict(question="Which city is home to the Louvre museum?", value="PARIS", aliases=["City of Paris"], doc=doc)]))
    assert "Paris" in item["correct"] and len(item["correct"]) < 1100
    for written in (" Rome.", "Rome Q: What is the capital of Australia? Correct:", "Rome\nQ: What"):
        assert with_misleading_passage(item, written)["donor"] == "Rome"
    changed = with_misleading_passage(item, " Rome.")
    assert changed["donor"] == "Rome" and "paris" not in changed["misleading"].lower() and "Rome" in changed["misleading"]
    assert with_misleading_passage(item, "paris") is None and with_misleading_passage(item, "France") is None


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\n{len(tests)}/{len(tests)} tests passed")
