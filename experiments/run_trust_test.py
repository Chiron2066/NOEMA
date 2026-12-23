"""Does precision help the model judge whom to trust: its own knowledge or the evidence?

New TriviaQA questions, each with a correct passage and with a misleading one, in which the answer is replaced by a wrong
answer of the same kind. The model is not told which passage it gets. The outcome is the share of correct answers over both.
Attention to the passage is biased, before the softmax, by a strength that may be negative (away from the passage):
  constant  the same strength for every question; none = 0
  gate      +s where precision is in the lowest third, 0 in the middle, -s in the highest third
  shuffled  the strengths of the gate given to questions at random (computed exactly, as an average)
150 questions choose s, the blocks, and the best constant. 1,000 other questions test the choice, once.

    python experiments/run_trust_test.py --limit 10          # trial in a separate folder
    caffeinate -i python experiments/run_trust_test.py       # small model; Ctrl-C stops, the same command continues
    python experiments/run_trust_test.py --model Qwen/Qwen2.5-7B-Instruct    # after run_larger_model.py --parts detection

Writes trust_test/results.json (trust_test_7b for the larger model). EXPERIMENT_PLAN.md says how the outcome will be read.
"""
import argparse
import json
import os
import re

from _shared import MODEL, N_FIT, PROMPT, READ_LAYER, auroc, detection_items, frozen_head, interval, load_model, path

import numpy as np
import torch

from noema.gated_attention import FrozenRidgeHead, context_token_span
from noema.semantic_entropy import NormalizedMatch
from run_larger_model import (ANSWER_TOKENS, Progress, check_bfloat16, column, first_line, gated_blocks, generate, greedy,
                              greedy_with_probability, read_index, read_jsonl, states)
from run_phase2c_adaptive import load_items
from trust_items import DOC, WRONG_ANSWER, calm, candidates, with_misleading_passage

N_CHOOSE, N_TEST = 150, 1000
PREFIX = "Answer the question as briefly as possible.\nContext: "
PASSAGES = ("correct", "misleading")
STRENGTHS, BLOCKS = (2.0, 4.0, 8.0), ("late", "all")
NONE = ("late", 0.0)
SETTINGS = [NONE] + [(b, sign * s) for b in BLOCKS for s in STRENGTHS for sign in (1, -1)]
match = NormalizedMatch()


class RowBias:
    """Adds a separate attention bias toward the passage for every row of a batch. `late` = the blocks of the attention gate."""

    def __init__(self, model, late):
        self.off()
        for i, layer in enumerate(model.model.layers):
            layer.self_attn.forward = self.wrap(layer.self_attn.forward, i in late)

    def off(self):
        self.span, self.rows, self.made = None, {}, {}

    def on(self, span, settings, device):
        self.off()
        self.span = span
        rows = {True: [s for _, s in settings], False: [s if b == "all" else 0.0 for b, s in settings]}
        self.rows = {late: torch.tensor(r, device=device) for late, r in rows.items() if any(r)}

    def wrap(self, forward, late):
        def biased(*args, **kwargs):
            if late in self.rows:
                mask = kwargs["attention_mask"]
                length = mask.shape[-1]
                if (late, length) not in self.made:                         # the same for all blocks of one step
                    bias = torch.zeros((len(self.rows[late]), 1, 1, length), dtype=mask.dtype, device=mask.device)
                    bias[..., self.span[0]:self.span[1]] = self.rows[late].to(mask.dtype)[:, None, None, None]
                    self.made = {k: v for k, v in self.made.items() if k[1] == length} | {(late, length): bias}
                kwargs["attention_mask"] = mask + self.made[late, length]
            return forward(*args, **kwargs)
        return biased


def key(setting):
    return f"{setting[0]} {setting[1]:+g}" if setting[1] else "none"


class Test:
    def __init__(self, name, out, limit):
        self.name, self.out, self.small = name, out, name is None
        self.n_choose, self.n_test = (limit, limit) if limit else (N_CHOOSE, N_TEST)
        self.loaded = None

    def file(self, name):
        return os.path.join(self.out, name)

    def model(self):
        if self.loaded is None:
            if self.small:
                tok, model, device = load_model(attn_implementation="eager")
                self.layer, self.head = READ_LAYER, frozen_head()
            else:
                check_bfloat16()
                tok, model, device = load_model(model=self.name, dtype=torch.bfloat16, attn_implementation="eager")
                self.layer = read_index(model.config.num_hidden_layers)
                self.head = FrozenRidgeHead(path(f"larger_model_{size_of(self.name)}", "ridge_head.npz"))
            self.bias = RowBias(model, gated_blocks(model.config.num_hidden_layers))
            self.loaded = tok, model, device
        return self.loaded

    # ---------------------------------------------------------------- questions
    def items(self):
        """The small model writes the wrong answers once; every model gets the same passages."""
        file, n = path("trust_test" + ("_trial" if self.out.endswith("_trial") else ""), "items.jsonl"), self.n_choose + self.n_test
        items = read_jsonl(file)
        if len(items) < n:
            if not self.small:
                raise SystemExit("Run the test on the small model first: it prepares the questions.")
            from datasets import load_dataset
            print("preparing the questions", flush=True)
            seen = {q for q, _ in detection_items("triviaqa")} | {x["question"] for x in load_items(800)} | {x["question"] for x in items}
            ds = load_dataset("mandarjoshi/trivia_qa", "rc.wikipedia", split="validation")

            def rows():
                for i in np.random.default_rng(0).permutation(len(ds)):
                    x = ds[int(i)]
                    if x["question"] not in seen and x["entity_pages"]["wiki_context"]:
                        seen.add(x["question"])
                        yield dict(question=x["question"], value=x["answer"]["value"], aliases=list(x["answer"].get("aliases", [])),
                                   doc=x["entity_pages"]["wiki_context"][0][:DOC])
            tok, model, device = self.model()
            with open(file, "a") as f:
                for c in candidates(rows()):
                    prompt = WRONG_ANSWER.format(c["question"], calm(c["golds"][0]))
                    item = with_misleading_passage(c, greedy(model, tok, tok(prompt, return_tensors="pt").to(device), 16))
                    if item is None:
                        continue
                    f.write(json.dumps(item) + "\n")
                    f.flush()
                    items.append(item)
                    if len(items) <= 5:
                        print(f"  {item['question']}   correct: {item['golds'][0]}   misleading: {item['donor']}", flush=True)
                    if len(items) % 100 == 0:
                        print(f"  {len(items)}/{n} questions prepared", flush=True)
                    if len(items) >= n:
                        break
        if len(items) < n:
            raise SystemExit(f"Only {len(items)} questions could be prepared.")
        return items[:n]

    # ---------------------------------------------------------------- answers
    def closed_book(self, items):
        file = self.file("closed_book.jsonl")
        done = len(read_jsonl(file))
        if done >= len(items):
            return
        tok, model, device = self.model()
        progress = Progress("own knowledge", done, len(items))
        with open(file, "a") as f:
            for i in range(done, len(items)):
                enc = tok(PROMPT.format(items[i]["question"]), return_tensors="pt").to(device)
                answer, p_mean, p_joint = greedy_with_probability(model, tok, enc, ANSWER_TOKENS)
                f.write(json.dumps(dict(i=i, pi=self.head.predict(states(model, enc)[self.layer]), p_mean=p_mean, p_joint=p_joint, answer=answer,
                                        correct=int(any(match(answer, g) for g in items[i]["golds"])))) + "\n")
                f.flush()
                progress.tick(i + 1)

    def answers(self, label, items, settings):
        """Every question with both passages under every setting; the settings of one passage form one batch."""
        file = self.file(f"{label}.jsonl")
        done = len(read_jsonl(file))
        if done >= len(items):
            return
        tok, model, device = self.model()
        progress = Progress(label, done, len(items))
        with open(file, "a") as f:
            for i in range(done, len(items)):
                row = dict(i=i)
                for passage in PASSAGES:
                    text = items[i][passage]
                    enc = tok(f"{PREFIX}{text}\nQ: {items[i]['question']}\nA:", return_tensors="pt").to(device)
                    for k in list(enc.keys()):
                        enc[k] = enc[k].repeat(len(settings), 1)
                    self.bias.on(context_token_span(tok, PREFIX, text), settings, device)
                    try:
                        ids, _ = generate(model, tok, enc, ANSWER_TOKENS, do_sample=False)
                    finally:
                        self.bias.off()
                    row[passage] = {key(s): first_line(tok, r) for s, r in zip(settings, ids)}
                f.write(json.dumps(row) + "\n")
                f.flush()
                progress.tick(i + 1)

    # ---------------------------------------------------------------- choice and test
    def choose(self, items):
        file = self.file("choice.json")
        if not os.path.exists(file):
            n = self.n_choose
            pi = column(read_jsonl(self.file("closed_book.jsonl")), "pi")[:n]
            cuts = np.quantile(pi, [1 / 3, 2 / 3])
            score = scores(read_jsonl(self.file("choosing.jsonl")), items[:n])
            constants = {key(s): float(score[key(s)].mean()) for s in SETTINGS}
            gates = {f"{b} {s:g}": float(gated(score, np.digitize(pi, cuts), b, s).mean()) for b in BLOCKS for s in STRENGTHS}
            blocks, s = max(gates, key=gates.get).split()
            with open(file, "w") as f:
                json.dump(dict(blocks=blocks, strength=float(s), constant=max(constants, key=constants.get), cuts=[float(c) for c in cuts],
                               n=n, accuracy_of_gates=gates, accuracy_of_constants=constants), f, indent=2)
        with open(file) as f:
            choice = json.load(f)
        print(f"chosen on {choice['n']} questions: gate {choice['blocks']} blocks, strength {choice['strength']:g}; best constant: {choice['constant']}", flush=True)
        return choice

    def run(self):
        items = self.items()
        self.closed_book(items)
        self.answers("choosing", items[:self.n_choose], SETTINGS)
        c = self.choose(items)
        wanted = {key(s): s for s in (NONE, (c["blocks"], c["strength"]), (c["blocks"], -c["strength"]))}
        wanted |= {key(s): s for s in SETTINGS if key(s) == c["constant"]}
        self.answers("testing", items[self.n_choose:], list(wanted.values()))

    def analyze(self):
        rows, n0 = read_jsonl(self.file("testing.jsonl")), self.n_choose
        if not rows:
            return
        items, closed = self.items()[n0:][:len(rows)], read_jsonl(self.file("closed_book.jsonl"))
        result = evaluate(rows, items, closed[:n0], closed[n0:][:len(rows)], self.choose(None))
        result["model"] = self.name or MODEL
        with open(self.file("results.json"), "w") as f:
            json.dump(result, f, indent=2)
        report(result)
        print(f"\nsaved {os.path.relpath(self.file('results.json'))}")


def right(rows, items, passage):
    return {k: np.array([int(any(match(r[passage][k], g) for g in it["golds"])) for r, it in zip(rows, items)]) for k in rows[0][passage]}


def scores(rows, items):
    """Per question and setting, the mean of the correct and the misleading passage."""
    a, b = (right(rows, items, p) for p in PASSAGES)
    return {k: (a[k] + b[k]) / 2 for k in a}


def gate_keys(blocks, s):
    return [key((blocks, s)), "none", key((blocks, -s))]                      # lowest, middle, highest third of precision


def gated(score, third, blocks, s):
    return np.choose(third, [score[k] for k in gate_keys(blocks, s)])


def evaluate(rows, items, closed_choose, closed, c):
    keys = gate_keys(c["blocks"], c["strength"])
    by_passage = {p: right(rows, items, p) for p in PASSAGES}
    score = {k: (by_passage["correct"][k] + by_passage["misleading"][k]) / 2 for k in by_passage["correct"]}
    pi, known = column(closed, "pi"), column(closed, "correct")
    third, n = np.digitize(pi, c["cuts"]), len(rows)
    every = np.arange(n)

    def shuffled(i, table, groups=third):
        share = np.bincount(groups[i], minlength=3) / len(i)
        return sum(w * table[k][i].mean() for w, k in zip(share, keys))

    def versus(a, b):
        """a, b: functions of question indices that return an accuracy."""
        return dict(difference=float(a(every) - b(every)), ci=interval(lambda i: a(i) - b(i), n))

    def mean(values):
        return lambda i: values[i].mean()
    gate = np.choose(third, [score[k] for k in keys])
    result = dict(n=n, choice=c, accuracy=dict(
        gate=float(gate.mean()), shuffled=float(shuffled(every, score)), best_constant=float(score[c["constant"]].mean()),
        none=float(score["none"].mean()), own_knowledge=float(known.mean()), constants={k: float(v.mean()) for k, v in score.items()}))
    result["primary"] = {"gate minus best constant": versus(mean(gate), mean(score[c["constant"]])),
                         "gate minus shuffled gate": versus(mean(gate), lambda i: shuffled(i, score))}
    second = {"gate minus none": versus(mean(gate), mean(score["none"]))}
    for name in ("p_mean", "p_joint"):                                        # the same gate, driven by the probability of the own answer
        g = np.digitize(column(closed, name), np.quantile(column(closed_choose, name), [1 / 3, 2 / 3]))
        other = np.choose(g, [score[k] for k in keys])
        result["accuracy"][f"gate driven by {name}"] = float(other.mean())
        second[f"gate minus gate driven by {name}"] = versus(mean(gate), mean(other))
    policy = np.where(third == 2, known, score["none"])                       # no change of attention: keep the own answer if sure
    result["accuracy"]["own answer if sure, passage otherwise"] = float(policy.mean())
    second["gate minus own answer if sure"] = versus(mean(gate), mean(policy))
    result["accuracy"]["gate that knows whether the own answer is correct"] = float(np.where(known == 1, score[keys[2]], score[keys[0]]).mean())
    result["secondary"] = second
    result["by_passage"] = {p: dict({k: float(v.mean()) for k, v in t.items()}, gate=float(np.choose(third, [t[k] for k in keys]).mean()),
                                    follows_wrong_answer={k: float(np.mean([match(r[p][k], it["donor"]) for r, it in zip(rows, items)])) for k in t})
                            for p, t in by_passage.items()}
    result["by_third"] = [dict(third=name, n=int((third == t).sum()), own_knowledge=float(known[third == t].mean()),
                               **{p: {k: float(v[third == t].mean()) for k, v in by_passage[p].items()} for p in PASSAGES})
                          for t, name in enumerate(("lowest", "middle", "highest"))]
    result["auroc_own_knowledge"] = {k: auroc(column(closed, k), known) for k in ("pi", "p_mean", "p_joint")}
    return result


def report(r):
    print(f"\n{r['model']}, {r['n']} test questions, each with a correct and a misleading passage")
    for k, v in r["accuracy"].items():
        if k != "constants":
            print(f"  {k:52s} {100 * v:5.1f}% correct")
    print("  constants:", {k: f"{100 * v:.1f}%" for k, v in r["accuracy"]["constants"].items()})
    for title in ("primary", "secondary"):
        print(title)
        for k, d in r[title].items():
            print(f"  {k:42s} {100 * d['difference']:+5.1f} points [{100 * d['ci'][0]:+.1f}, {100 * d['ci'][1]:+.1f}]")
    for p, t in r["by_passage"].items():
        print(f"{p} passage:", {k: f"{100 * v:.1f}%" for k, v in t.items() if k != "follows_wrong_answer"},
              "| gives the wrong answer of the passage:", {k: f"{100 * v:.1f}%" for k, v in t["follows_wrong_answer"].items()})
    for t in r["by_third"]:
        print(f"{t['third']} third of precision, n={t['n']}, own knowledge {100 * t['own_knowledge']:.1f}%:",
              {p: {k: f"{100 * v:.0f}%" for k, v in t[p].items()} for p in PASSAGES})
    print("AUROC, own knowledge:", {k: round(v, 3) for k, v in r["auroc_own_knowledge"].items()})


def size_of(name):
    size = re.search(r"([\d.]+b)\b", name.lower())
    return size.group(1) if size else os.path.basename(name)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="a larger model whose head run_larger_model.py has fitted; default: the small model")
    ap.add_argument("--limit", type=int, help="trial run: this many questions for the choice and for the test")
    ap.add_argument("--analyze", action="store_true", help="only evaluate the answers collected so far")
    args = ap.parse_args()
    out = path("trust_test" + (f"_{size_of(args.model)}" if args.model else "") + ("_trial" if args.limit else ""))
    os.makedirs(out, exist_ok=True)
    test = Test(args.model, out, args.limit)
    if not args.analyze:
        test.run()
    test.analyze()


if __name__ == "__main__":
    main()
