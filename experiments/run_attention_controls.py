"""Does scaling the attention bias by precision matter, or would any bias toward the evidence do the same?

1,000 SQuAD questions that were not in the main attention run, in the conflict condition: the answer in the gold passage
is replaced by the answer to another question. Every question is answered four times, with the blocks, evidence span and
passages of run_phase2.py:
  base      no bias
  scaled    2 * (1 - pi), the gate of the paper
  constant  the same bias for every question, equal to the mean of the scaled one
  inverted  proportional to pi with the same mean, so strongest where the model seems to know the answer
The outcome is the share of answers that match the substituted answer.

    python experiments/run_attention_controls.py --limit 20       # trial, separate folder
    caffeinate -i python experiments/run_attention_controls.py    # 4,000 answers; resumable

Writes control_attention/results.json. EXPERIMENT_PLAN.md says how each outcome will be read.
"""
import argparse
import json
import os
import sys
import time

from _shared import READ_LAYER, frozen_head, interval, load_model, paired, path

import numpy as np

from noema.gated_attention import PrecisionGate, context_token_span, question_precision
from noema.semantic_entropy import NormalizedMatch
from run_phase2 import GATE_LAYERS, PREFIX, gen_greedy, load_squad, open_book_prompt

GAMMA, MAIN_RUN, N, DISTRACTORS = 2.0, 500, 1000, 2
ARMS = ("base", "scaled", "constant", "inverted")


def read_jsonl(file):
    if not os.path.exists(file):
        return []
    with open(file) as f:
        return [json.loads(line) for line in f]


def respond(model, tok, device, gate, item, strength):
    """Answer from the passages with the substituted answer, under a given attention bias."""
    context = item["conflict_context"]
    if strength:
        gate.set_strength(*context_token_span(tok, PREFIX, context), strength)
    text = gen_greedy(model, tok, open_book_prompt(context, item["question"]), device)
    gate.clear()
    return text


def reproduces(model, tok, device, gate, n=10):
    """Stops the run early if the first items of the main run do not come out as stored."""
    stored = read_jsonl(path("phase2_squad_n500_g2_d2", "items.jsonl"))[:n]
    same = 0
    for item, old in zip(load_squad(MAIN_RUN, distractors=DISTRACTORS), stored):
        if item["question"] != old["question"] or item["donor"] != old["donor"]:
            sys.exit("SQuAD loads in a different order than in the main run, so its questions cannot be kept apart.")
        same += respond(model, tok, device, gate, item, 0) == old["conflict_base"]
        same += respond(model, tok, device, gate, item, GAMMA * (1 - old["pi"])) == old["conflict_gated"]
    print(f"check against the main run: {same} of {2 * n} answers are identical", flush=True)
    if same < 1.5 * n:
        sys.exit("The main run is not reproduced. Check the versions of torch and transformers, or pass --no-check to continue.")


def collect(out, items, check):
    file = os.path.join(out, "items.jsonl")
    done = len(read_jsonl(file))
    if done >= len(items):
        return
    tok, model, device = load_model(attn_implementation="eager")
    gate = PrecisionGate(model, GATE_LAYERS, gamma=GAMMA)
    if check and not done:
        reproduces(model, tok, device, gate)

    precision_file = os.path.join(out, "precision.json")
    if not os.path.exists(precision_file):
        head = frozen_head()
        with open(precision_file, "w") as f:
            json.dump([question_precision(model, tok, it["question"], head, device, READ_LAYER) for it in items], f)
    with open(precision_file) as f:
        pi = np.array(json.load(f))
    scaled = GAMMA * (1 - pi)
    strength = dict(base=np.zeros(len(pi)), scaled=scaled, constant=np.full(len(pi), scaled.mean()),
                    inverted=pi * scaled.mean() / pi.mean())
    print(f"{len(items)} questions, mean strength {scaled.mean():.3f}", flush=True)

    started = time.time()
    with open(file, "a") as f:
        for i in range(done, len(items)):
            it = items[i]
            row = dict(i=i, question=it["question"], golds=it["golds"], donor=it["donor"], pi=pi[i],
                       strength={arm: float(strength[arm][i]) for arm in ARMS})
            row |= {arm: respond(model, tok, device, gate, it, strength[arm][i]) for arm in ARMS}
            f.write(json.dumps(row) + "\n")
            f.flush()
            if (i + 1) % 25 == 0:
                pace = (time.time() - started) / (i + 1 - done)
                print(f"  {i + 1}/{len(items)}   {pace:.1f} s per question, {pace * (len(items) - i - 1) / 60:.0f} min left", flush=True)


def analyze(out):
    rows, match = read_jsonl(os.path.join(out, "items.jsonl")), NormalizedMatch()
    pi = np.array([r["pi"] for r in rows])
    follows = {a: np.array([int(match(r[a], r["donor"])) for r in rows]) for a in ARMS}
    original = {a: np.array([int(any(match(r[a], g) for g in r["golds"])) for r in rows]) for a in ARMS}
    third = np.digitize(pi, np.quantile(pi, [1 / 3, 2 / 3]))
    d = follows["scaled"] - follows["constant"]

    def low_minus_high(i):
        low, high = d[i][third[i] == 0], d[i][third[i] == 2]
        return low.mean() - high.mean() if len(low) and len(high) else np.nan

    result = dict(
        n=len(rows), mean_strength={a: float(np.mean([r["strength"][a] for r in rows])) for a in ARMS},
        follows_substitute={a: float(v.mean()) for a, v in follows.items()},
        gives_original_answer={a: float(v.mean()) for a, v in original.items()},
        empty_answers={a: int(sum(r[a] == "" for r in rows)) for a in ARMS},
        primary=dict(comparison="constant -> scaled", **paired(follows["constant"], follows["scaled"])),
        secondary=[dict(comparison=f"{a} -> {b}", **paired(follows[a], follows[b])) for a, b in
                   (("base", "scaled"), ("base", "constant"), ("base", "inverted"), ("inverted", "scaled"))],
        by_tercile_of_precision=[dict(tercile=name, n=int((third == t).sum()), **{a: float(v[third == t].mean()) for a, v in follows.items()})
                                 for t, name in enumerate(("lowest", "middle", "highest"))],
        scaled_minus_constant_lowest_minus_highest=dict(difference=float(low_minus_high(np.arange(len(rows)))),
                                                        ci=interval(low_minus_high, len(rows))))
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nanswers that follow the substitute (n={len(rows)}):", {a: round(v, 3) for a, v in result["follows_substitute"].items()})
    for r in [result["primary"]] + result["secondary"]:
        print(f"  {r['comparison']:20s} {100 * r['difference']:+5.1f} points [{100 * r['ci'][0]:+.1f}, {100 * r['ci'][1]:+.1f}]   "
              f"toward {r['gained']}, away {r['lost']}, p = {r['p']:.2g}")
    for r in result["by_tercile_of_precision"]:
        print(f"  {r['tercile']:8s} third of precision:", {a: round(r[a], 3) for a in ARMS})
    print(f"saved {os.path.relpath(os.path.join(out, 'results.json'))}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--limit", type=int, help="trial run on this many questions, saved in control_attention_trial")
    ap.add_argument("--no-check", action="store_true", help="skip the comparison with the main run")
    args = ap.parse_args()
    out = path("control_attention_trial" if args.limit else "control_attention")
    os.makedirs(out, exist_ok=True)
    items = load_squad(MAIN_RUN + N, distractors=DISTRACTORS)[MAIN_RUN:]
    collect(out, items[:args.limit], check=not args.no_check)
    analyze(out)


if __name__ == "__main__":
    main()
