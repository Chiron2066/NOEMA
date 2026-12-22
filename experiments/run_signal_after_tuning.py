"""Does the precision head still work after preference tuning, and is it better than the answer's own probability?

Three arms: the base model and the two main tuned models, i.e. the adapters saved by run_phase3.py --strong. Each arm
answers the 1,000 TriviaQA test questions and the 500 NQ-Open questions, scored as in the detection experiments. Stored
for every question:
  H         the hidden state that the precision head reads, taken before the answer starts
  pi        the frozen precision head applied to H
  p_mean    probability of the answer per token (geometric mean over the tokens of its first line)
  p_joint   probability of the whole answer (product over the same tokens)
  p_tuning  the confidence that run_phase3.py used for ECE: first 24 tokens, after the repetition penalty; its ECE uses the
            labels of that script too (matched_24: string match on the first 24 tokens)
The first 1,000 TriviaQA questions are read but not answered; they serve to refit the head on each tuned model. The base
model also answers the 800 retrieval questions, to compare routing by the head with routing by answer probability.

    python experiments/run_signal_after_tuning.py --limit 20       # trial: 20 questions per set, separate folder
    caffeinate -i python experiments/run_signal_after_tuning.py    # 5,300 answers; resumable
    python experiments/run_signal_after_tuning.py --arms base      # without the tuned models

Writes control_tuning/results.json. EXPERIMENT_PLAN.md says how each outcome will be read.
"""
import argparse
import json
import os
import sys
import time

from _shared import (N_FIT, PROMPT, READ_LAYER, auroc, detection_items, frozen_head, interval, load_model, path,
                     retrieval_items, stored_arrays)

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import rankdata

from noema.metrics import ece
from noema.precision_head import RidgePrecisionHead
from noema.semantic_entropy import HFEntailment, NormalizedMatch

ADAPTERS = dict(base=None, standard=path("phase3_standard_strong_s0", "lora"),
                annealed=path("phase3_annealed_strong_s0", "lora"))
STORED = dict(triviaqa="phase1_triviaqa_n2000", nq_open="phase1_nq_open_n500")
MAX_NEW, TUNING_TOKENS, SAVE_EVERY = 32, 24, 50
SIGNALS = ("pi", "p_mean", "p_joint", "both")          # both = mean rank of pi and p_mean


def first_line(tok, ids):
    return tok.decode(ids, skip_special_tokens=True).strip().split("\n")[0].strip()


def token_logp(steps, ids):
    return torch.stack([F.log_softmax(s[0].float(), -1)[t] for s, t in zip(steps, ids)]).cpu().numpy()


@torch.no_grad()
def read_state(model, enc):
    return model(**enc, output_hidden_states=True).hidden_states[READ_LAYER][0, -1].float().cpu().numpy()


@torch.no_grad()
def answer(model, tok, enc):
    out = model.generate(**enc, max_new_tokens=MAX_NEW, do_sample=False, pad_token_id=tok.eos_token_id,
                         return_dict_in_generate=True, output_logits=True, output_scores=True)
    ids = out.sequences[0, enc.input_ids.shape[1]:]
    text = first_line(tok, ids)
    n = next(k for k in range(len(ids) + 1) if first_line(tok, ids[:k]) == text)      # tokens that make up the first line
    raw = token_logp(out.logits, ids)[:n]                                             # before the repetition penalty
    end = ids.tolist().index(tok.eos_token_id) if tok.eos_token_id in ids else len(ids)
    penalized = token_logp(out.scores, ids)[:min(end, TUNING_TOKENS)]
    return dict(answer=text, answer_24=first_line(tok, ids[:TUNING_TOKENS]), p_mean=float(np.exp(raw.mean())) if n else 0.0,
                p_joint=float(np.exp(raw.sum())) if n else 0.0, p_tuning=float(np.exp(penalized.mean())) if len(penalized) else 0.0)


def load_rows(file):
    if not os.path.exists(file):
        return []
    with np.load(file) as z:
        columns = {k: z[k] for k in z.files}
    return [dict(zip(columns, values)) for values in zip(*columns.values())]


def save_rows(file, rows):
    np.savez(file + ".tmp.npz", **{k: np.array([r[k] for r in rows]) for k in rows[0]})
    os.replace(file + ".tmp.npz", file)


def collect(arm, sets, out, check):
    todo = [(name, items, load_rows(os.path.join(out, f"{arm}_{name}.npz"))) for name, items in sets.items()]
    if all(len(rows) >= len(items) for _, items, rows in todo):
        return
    print(f"\n{arm}: loading the model", flush=True)
    tok, model, device = load_model(ADAPTERS[arm])
    judge, match, head = HFEntailment(device=device), NormalizedMatch(), frozen_head()
    for name, items, rows in todo:
        started, first = time.time(), len(rows)
        for i in range(first, len(items)):
            question, golds = items[i]
            enc = tok(PROMPT.format(question), return_tensors="pt").to(device)
            h = read_state(model, enc)
            row = dict(H=h.astype(np.float16), pi=head.predict(h))
            if name != "fit":
                row |= answer(model, tok, enc)
                row["matched"] = int(any(match(row["answer"], g) for g in golds))
                row["matched_24"] = int(any(match(row["answer_24"], g) for g in golds))
                # The detection labels also accept an answer that means the same as the first reference
                row["correct"] = int(row["matched"] or (name != "retrieval" and judge(row["answer"], golds[0], question=question)))
            rows.append(row)
            if len(rows) % SAVE_EVERY == 0 or len(rows) == len(items):
                save_rows(os.path.join(out, f"{arm}_{name}.npz"), rows)
                pace = (time.time() - started) / (len(rows) - first)
                print(f"  {arm:8s} {name:9s} {len(rows):4d}/{len(items)}   {pace:.1f} s per question, "
                      f"{pace * (len(items) - len(rows)) / 60:.0f} min left in this set", flush=True)
                if check and arm == "base" and name in STORED and len(rows) == min(SAVE_EVERY, len(items)):
                    reproduces(name, rows)
    del model, judge


def reproduces(name, rows):
    """Stops the run early if the base model does not behave as it did in the stored detection run."""
    H, _, correct = stored_arrays(STORED[name])
    start = N_FIT if name == "triviaqa" else 0
    pi = np.array([frozen_head().predict(h) for h in H[start:start + len(rows)]])
    gap = np.abs(pi - [r["pi"] for r in rows]).mean()
    same = np.mean(correct[start:start + len(rows)] == [r["correct"] for r in rows])
    print(f"  check against the stored run: precision differs by {gap:.4f} on average, {same:.0%} of the labels agree", flush=True)
    if gap > 0.02 or same < 0.9:
        sys.exit("The stored run is not reproduced, so the arms would not be comparable with the paper. Check the versions of "
                 "torch and transformers, or pass --no-check to continue anyway.")


def routed(signal, closed, opened):
    """Accuracy when evidence is retrieved for the half of the questions with the lowest signal."""
    use = np.zeros(len(signal), bool)
    use[np.argsort(signal, kind="stable")[:len(signal) // 2]] = True
    return float(np.where(use, opened, closed).mean())


def column(rows, key):
    return np.array([r[key] for r in rows])


def analyze(out):
    data = {}
    for arm in ADAPTERS:
        for name in ("fit", "triviaqa", "nq_open", "retrieval"):
            rows = load_rows(os.path.join(out, f"{arm}_{name}.npz"))
            if rows:
                data[arm, name] = rows
            if rows and name != "fit":
                for r, rank in zip(rows, rankdata(column(rows, "pi")) + rankdata(column(rows, "p_mean"))):
                    r["both"] = rank
    result = {}
    _, SE, _ = stored_arrays(STORED["triviaqa"])
    refit = {}
    for arm in ADAPTERS:
        if (arm, "fit") in data:                      # same recipe and entropy targets, hidden states of this arm
            H = column(data[arm, "fit"], "H")
            refit[arm] = RidgePrecisionHead(1e4).fit(H, SE[:len(H)])
    for (arm, name), rows in data.items():
        if name in STORED:
            y = column(rows, "correct")
            r = dict(n=len(y), accuracy=float(y.mean()), auroc={k: auroc(column(rows, k), y) for k in SIGNALS},
                     ece=dict(pi=ece(column(rows, "pi"), y), p_mean=ece(column(rows, "p_mean"), y),
                              p_tuning=ece(column(rows, "p_tuning"), column(rows, "matched_24"))))
            if arm in refit:
                r["auroc"]["pi_refitted"] = auroc(refit[arm].predict(column(rows, "H")), y)
            result.setdefault(name, {})[arm] = r

    def gain(name, a, b):
        """AUROC of (arm, signal) a minus that of b, on the same questions."""
        (arm_a, key_a), (arm_b, key_b) = a, b
        n = min(len(data[arm_a, name]), len(data[arm_b, name]))
        x, u = (column(data[arm_a, name][:n], k) for k in (key_a, "correct"))
        z, v = (column(data[arm_b, name][:n], k) for k in (key_b, "correct"))
        return dict(difference=auroc(x, u) - auroc(z, v), ci=interval(lambda i: auroc(x[i], u[i]) - auroc(z[i], v[i]), n))

    for name in STORED:
        if ("base", name) not in data:
            continue
        c = result[name]["comparisons"] = {}
        c["head minus answer probability, base model"] = gain(name, ("base", "pi"), ("base", "p_mean"))
        c["both signals minus answer probability alone, base model"] = gain(name, ("base", "both"), ("base", "p_mean"))
        for arm in ("standard", "annealed"):
            if (arm, name) in data:
                c[f"head after {arm} tuning minus before"] = gain(name, (arm, "pi"), ("base", "pi"))
                c[f"head minus answer probability after {arm} tuning"] = gain(name, (arm, "pi"), (arm, "p_mean"))
    if ("base", "retrieval") in data:
        rows = data["base", "retrieval"]
        with open(path("phase2c_adaptive_n800", "items.jsonl")) as f:
            stored = [json.loads(line) for line in f][:len(rows)]
        closed, opened = column(stored, "closed_correct"), column(stored, "open_correct")
        pi, p = column(rows, "pi"), column(rows, "p_mean")
        result["retrieval"] = dict(
            n=len(rows), labels_as_stored=float((column(rows, "matched") == closed).mean()),
            accuracy_at_half_budget=dict(pi=routed(pi, closed, opened), p_mean=routed(p, closed, opened),
                                         random=float((closed.mean() + opened.mean()) / 2)),
            head_minus_answer_probability=dict(difference=routed(pi, closed, opened) - routed(p, closed, opened), ci=interval(
                lambda i: routed(pi[i], closed[i], opened[i]) - routed(p[i], closed[i], opened[i]), len(pi))))
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(result, f, indent=2)
    for name in STORED:
        if name in result:
            print(f"\n{name}\n{'arm':10s}{'accuracy':>9s}{'AUROC: head':>13s}{'refitted':>10s}{'p(answer)':>11s}{'both':>7s}{'ECE: head':>11s}{'p(answer)':>11s}{'as in tuning':>14s}")
            for arm in ADAPTERS:
                if arm in result[name]:
                    r = result[name][arm]
                    print(f"{arm:10s}{r['accuracy']:9.3f}{r['auroc']['pi']:13.3f}{r['auroc'].get('pi_refitted', float('nan')):10.3f}"
                          f"{r['auroc']['p_mean']:11.3f}{r['auroc']['both']:7.3f}{r['ece']['pi']:11.3f}{r['ece']['p_mean']:11.3f}{r['ece']['p_tuning']:14.3f}")
            for label, d in result[name].get("comparisons", {}).items():
                print(f"  {label}: {d['difference']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]")
    if "retrieval" in result:
        print("\nretrieval, half of the questions:", json.dumps(result["retrieval"]["accuracy_at_half_budget"]))
    print(f"\nsaved {os.path.relpath(os.path.join(out, 'results.json'))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--arms", nargs="+", choices=list(ADAPTERS), default=list(ADAPTERS))
    ap.add_argument("--limit", type=int, help="trial run on this many questions per set, saved in control_tuning_trial")
    ap.add_argument("--no-check", action="store_true", help="skip the comparison with the stored detection run")
    args = ap.parse_args()

    missing = [ADAPTERS[a] for a in args.arms if ADAPTERS[a] and not any(
        os.path.exists(os.path.join(ADAPTERS[a], f"adapter_model.{ext}")) for ext in ("safetensors", "bin"))]
    if missing:
        sys.exit("No adapter weights (adapter_model.safetensors) in:\n  " + "\n  ".join(missing) + "\nThey are not on GitHub. Copy them "
                 "from the machine that ran run_phase3.py, or start with the base model alone: --arms base")

    out = path("control_tuning_trial" if args.limit else "control_tuning")
    os.makedirs(out, exist_ok=True)
    trivia = detection_items("triviaqa")
    sets = dict(triviaqa=trivia[N_FIT:], nq_open=detection_items("nq_open"), fit=[(q, None) for q, _ in trivia[:N_FIT]])
    for arm in args.arms:
        mine = dict(sets, retrieval=retrieval_items()) if arm == "base" else sets
        collect(arm, {k: v[:args.limit] for k, v in mine.items()}, out, check=not args.no_check)
    analyze(out)


if __name__ == "__main__":
    main()
