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


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"\n{len(tests)}/{len(tests)} tests passed")
