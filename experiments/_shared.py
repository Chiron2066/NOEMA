"""Helpers shared by the control experiments: paths, model, question sets, paired statistics."""
import os
import sys
from math import comb

os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "60")
try:
    import truststore
    truststore.inject_into_ssl()
except ImportError:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for folder in (HERE, ROOT):
    if folder not in sys.path:
        sys.path.insert(0, folder)

import numpy as np                      # noqa: E402
from scipy.stats import rankdata        # noqa: E402

MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
READ_LAYER = -6                         # hidden-state index 23, the one the head was fitted on
N_FIT = 1000                            # TriviaQA questions 0-999 fit the head, 1000-1999 test it
PROMPT = "Answer the question as briefly as possible.\nQ: {}\nA:"


def path(*parts):
    return os.path.join(ROOT, *parts)


# ------------------------------------------------------------------ model
def load_model(adapter=None, model=None, dtype=None, **options):
    """Tokenizer, model and device. `adapter` is a LoRA folder to merge into the base model. The precision is 32-bit on
    every device unless `dtype` says otherwise, as in the stored runs: in 16-bit some greedy answers change."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    name = model or MODEL
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype or torch.float32, **options)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return AutoTokenizer.from_pretrained(name), model.to(device).eval(), device


def frozen_head():
    from noema.gated_attention import FrozenRidgeHead
    return FrozenRidgeHead(path("phase1_triviaqa_n2000", "ridge_head.npz"))


# ------------------------------------------------------------------ data
def detection_items(name):
    """[(question, reference answers)] in the order of the stored detection arrays."""
    from datasets import load_dataset
    if name == "triviaqa":
        ds = load_dataset("mandarjoshi/trivia_qa", "rc.nocontext", split="validation").select(range(2 * N_FIT))
        return [(x["question"], [x["answer"]["value"]]) for x in ds]
    ds = load_dataset("google-research-datasets/nq_open", split="validation").select(range(500))
    return [(x["question"], list(x["answer"])) for x in ds]


def retrieval_items():
    """[(question, reference answers)] of run_phase2c_adaptive.py, same draw."""
    from run_phase2c_adaptive import load_items
    return [(x["question"], x["golds"]) for x in load_items(800)]


def stored_arrays(folder):
    """Hidden states, semantic entropies and correctness labels of a detection run."""
    z = np.load(path(folder, "arrays.npz"))
    return z["H"].astype(np.float64), z["SE"].astype(np.float64), z["correct"].astype(int)


# ------------------------------------------------------------------ statistics
def auroc(score, correct):
    """AUROC for detecting wrong answers, where a low score is meant to flag them."""
    correct = np.asarray(correct)
    wrong, n1 = correct == 0, int((correct == 0).sum())
    n0 = len(correct) - n1
    if not n1 or not n0:
        return float("nan")
    return float((rankdata(-np.asarray(score, float))[wrong].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def interval(fn, n, draws=5000, seed=0):
    """95% percentile bootstrap interval over questions; fn takes an array of question indices."""
    rng = np.random.default_rng(seed)
    values = np.array([fn(rng.integers(0, n, n)) for _ in range(draws)], float)
    values = values[~np.isnan(values)]
    return [float(v) for v in np.percentile(values, [2.5, 97.5])] if len(values) else [float("nan")] * 2


def paired(before, after):
    """Two sets of 0/1 outcomes on the same questions: rates, difference with interval, exact McNemar test."""
    before, after = np.asarray(before, int), np.asarray(after, int)
    gained, lost = int((after > before).sum()), int((after < before).sum())
    n = gained + lost
    p = min(1.0, 2 * sum(comb(n, k) for k in range(min(gained, lost) + 1)) / 2 ** n)
    d = (after - before).astype(float)
    return dict(before=float(before.mean()), after=float(after.mean()), difference=float(d.mean()),
                ci=interval(lambda i: d[i].mean(), len(d)), gained=gained, lost=lost, p=float(p))
