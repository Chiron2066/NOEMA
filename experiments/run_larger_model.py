"""Do the main results hold in a larger model?

Repeats detection, adaptive retrieval and the attention gate on a larger Qwen2.5 model, with the questions, prompts and
scoring of the main experiments. Positions in the network are scaled to its depth. In order:
  detection   2,000 TriviaQA and 500 NQ-Open questions: hidden states, one greedy answer with its probability, ten sampled
              answers. The precision head is fitted on this model's first 1,000 TriviaQA questions.
  retrieval   800 TriviaQA questions, answered without and with a Wikipedia passage
  attention   1,000 SQuAD questions with correct evidence, 500 of them also with a substituted answer, each under no bias,
              the bias scaled by 1 - precision, and a constant bias of the same mean strength

    python experiments/run_larger_model.py --limit 20       # trial: 20 questions per part, then the time a full run needs
    caffeinate -i python experiments/run_larger_model.py    # full run; stop with Ctrl-C, the same command continues it

The model is Qwen2.5-7B-Instruct on machines with at least 32 GB of memory and Qwen2.5-3B-Instruct from 16 GB on. It runs in
16-bit precision (bfloat16), the format its weights are published in. Writes larger_model_<size>/results.json.
EXPERIMENT_PLAN.md says how each outcome will be read.
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time

from _shared import N_FIT, PROMPT, auroc, detection_items, interval, load_model, paired, path

import numpy as np
import torch
import torch.nn.functional as F
from transformers import StoppingCriteria, StoppingCriteriaList

from noema.gated_attention import FrozenRidgeHead, PrecisionGate, context_token_span
from noema.metrics import ece
from noema.precision_head import RidgePrecisionHead
from noema.semantic_entropy import HFEntailment, NormalizedMatch, cluster_by_meaning, semantic_entropy
from run_phase2 import PREFIX, load_squad, open_book_prompt
from run_phase2c_adaptive import load_items

K, GAMMA, PENALTIES = 10, 2.0, (1e2, 1e3, 1e4, 1e5, 1e6)
ANSWER_TOKENS, SQUAD_TOKENS = 32, 24
SQUAD_SKIP, SQUAD_GOLD, SQUAD_CONFLICT = 500, 1000, 500      # the questions of run_attention_controls.py
ARMS = ("base", "scaled", "constant")
PARTS = ("detection", "retrieval", "attention")


# ------------------------------------------------------------------ model
def memory_gb():
    if sys.platform == "darwin":
        return int(subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout) / 2 ** 30
    return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2 ** 30


def choose_model():
    size = round(memory_gb())
    name = "Qwen/Qwen2.5-7B-Instruct" if size >= 31 else "Qwen/Qwen2.5-3B-Instruct" if size >= 15 else None
    if name is None:
        sys.exit(f"This machine has {size} GB of memory. The smallest model of this experiment needs 16 GB.")
    print(f"{size} GB of memory: using {name}", flush=True)
    return name


def read_index(blocks):
    """Hidden-state index at the relative depth of index 23 of 28."""
    return round(23 / 28 * blocks)


def gated_blocks(blocks):
    """Blocks at the relative depth of blocks 16 to 27 of 28."""
    return range(round(16 / 28 * blocks), blocks)


def check_bfloat16():
    """Before anything is downloaded."""
    device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
    try:
        x = torch.ones(2, 2, dtype=torch.bfloat16, device=device)
        assert float((x @ x).sum()) == 8
    except Exception as e:
        sys.exit(f"16-bit arithmetic (bfloat16) does not work on this machine ({e}). On a Mac it needs macOS 14 or later.")


# ------------------------------------------------------------------ answers
def first_line(tok, ids):
    return tok.decode(ids, skip_special_tokens=True).strip().split("\n")[0].strip()


class LineDone(StoppingCriteria):
    """Ends an answer after its first line. Only the first line is ever used, so this saves time and changes nothing."""

    def __init__(self, tok, start):
        self.tok, self.start = tok, start

    def __call__(self, input_ids, scores, **kwargs):
        texts = self.tok.batch_decode(input_ids[:, self.start:], skip_special_tokens=True)
        return torch.tensor(["\n" in t.lstrip() for t in texts], device=input_ids.device)


@torch.no_grad()
def generate(model, tok, enc, tokens, **options):
    start = enc.input_ids.shape[1]
    out = model.generate(**enc, max_new_tokens=tokens, pad_token_id=tok.eos_token_id, return_dict_in_generate=True,
                         stopping_criteria=StoppingCriteriaList([LineDone(tok, start)]), **options)
    return out.sequences[:, start:], out


def greedy(model, tok, enc, tokens):
    ids, _ = generate(model, tok, enc, tokens, do_sample=False)
    return first_line(tok, ids[0])


def greedy_with_probability(model, tok, enc, tokens):
    ids, out = generate(model, tok, enc, tokens, do_sample=False, output_logits=True)
    ids = ids[0]
    text = first_line(tok, ids)
    n = next(k for k in range(len(ids) + 1) if first_line(tok, ids[:k]) == text)      # tokens that make up the first line
    logp = np.array([float(F.log_softmax(s[0].float(), -1)[t]) for s, t in zip(out.logits[:n], ids[:n])])
    if not np.isfinite(logp).all():
        sys.exit("The model returned invalid probabilities, so its answers cannot be trusted. Please report this output.")
    return text, float(np.exp(logp.mean())) if n else 0.0, float(np.exp(logp.sum())) if n else 0.0


def sampled(model, tok, enc, tokens):
    ids, _ = generate(model, tok, enc, tokens, do_sample=True, temperature=1.0, top_p=0.95, num_return_sequences=K)
    return [first_line(tok, row) for row in ids]


@torch.no_grad()
def states(model, enc):
    """Hidden state of the last prompt token at every index, 0 = input embedding."""
    out = model(**enc, output_hidden_states=True, use_cache=False).hidden_states
    return torch.stack([h[0, -1] for h in out]).float().clamp(-65504, 65504).cpu().numpy()       # stored in 16 bits


# ------------------------------------------------------------------ files
def read_jsonl(file):
    if not os.path.exists(file):
        return []
    with open(file) as f:
        return [json.loads(line) for line in f]


def column(rows, key):
    return np.array([r[key] for r in rows])


class Progress:
    """Prints the pace of a part and remembers it, for the time estimate after a trial."""
    pace = {}

    def __init__(self, label, done, total):
        self.label, self.first, self.total, self.start = label, done, total, None

    def tick(self, done):
        if self.start is None:                        # the first question also pays for the warm-up
            self.start, self.first = time.time(), done
            return
        pace = self.pace[self.label] = (time.time() - self.start) / (done - self.first)
        if done % 25 == 0 or done == self.total:
            print(f"  {self.label:20s} {done:4d}/{self.total}   {pace:.1f} s per question, "
                  f"{pace * (self.total - done) / 3600:.1f} h left in this part", flush=True)


# ------------------------------------------------------------------ the three parts
class Lab:
    def __init__(self, name, out, limit):
        self.name, self.out, self.limit = name, out, limit
        self.loaded = None

    def file(self, name):
        return os.path.join(self.out, name)

    def model(self):
        if self.loaded is None:
            check_bfloat16()
            print(f"loading {self.name} (the first time it is downloaded)", flush=True)
            tok, model, device = load_model(model=self.name, dtype=torch.bfloat16, attn_implementation="eager")
            blocks = model.config.num_hidden_layers
            self.gate = PrecisionGate(model, gated_blocks(blocks), gamma=GAMMA)
            self.layer = read_index(blocks)
            self.loaded = tok, model, device
            g = model.generation_config
            with open(self.file("settings.json"), "w") as f:
                json.dump(dict(model=self.name, precision="bfloat16", device=device, blocks=blocks, read_index=self.layer,
                               gated_blocks=[gated_blocks(blocks)[0], blocks - 1], gamma=GAMMA, samples=K,
                               repetition_penalty=g.repetition_penalty, top_k=g.top_k, torch=torch.__version__), f, indent=2)
        return self.loaded

    def encode(self, prompt):
        tok, _, device = self.loaded
        return tok(prompt, return_tensors="pt").to(device)

    # -------------------------------- detection
    def detection(self):
        n_fit = self.limit or N_FIT
        trivia = detection_items("triviaqa")
        self.detect("triviaqa", trivia[:n_fit] + trivia[N_FIT:][:n_fit])
        self.fit_head()
        self.detect("nq_open", detection_items("nq_open")[:self.limit])

    def detect(self, name, items):
        rows = read_jsonl(self.file(f"{name}.jsonl"))
        if len(rows) < len(items):
            tok, model, device = self.model()
            judge, match = HFEntailment(device=device), NormalizedMatch()
            shape = (len(items), model.config.num_hidden_layers + 1, model.config.hidden_size)
            file = self.file(f"states_{name}.npy")
            if rows and not os.path.exists(file):
                sys.exit(f"{file} is missing, so the run cannot be continued. Move {self.file(name + '.jsonl')} away to start over.")
            H = (np.load(file, mmap_mode="r+") if rows else np.lib.format.open_memmap(file, "w+", np.float16, shape))
            progress = Progress(name, len(rows), len(items))
            with open(self.file(f"{name}.jsonl"), "a") as f:
                for i in range(len(rows), len(items)):
                    question, golds = items[i]
                    enc = self.encode(PROMPT.format(question))
                    H[i] = states(model, enc)
                    answer, p_mean, p_joint = greedy_with_probability(model, tok, enc, ANSWER_TOKENS)
                    samples = sampled(model, tok, enc, ANSWER_TOKENS)
                    clusters = cluster_by_meaning(samples, lambda a, b: judge(a, b, question=question))
                    correct = int(any(match(answer, g) for g in golds) or judge(answer, golds[0], question=question))
                    row = dict(i=i, question=question, answer=answer, correct=correct, SE=semantic_entropy(clusters),
                               p_mean=p_mean, p_joint=p_joint, samples=samples)
                    H.flush()
                    f.write(json.dumps(row) + "\n")
                    f.flush()
                    rows.append(row)
                    if name == "triviaqa" and i < 3:
                        print(f"  example: {question}  ->  {answer}   ({'correct' if correct else 'wrong'})", flush=True)
                    progress.tick(i + 1)
            del judge
        if not os.path.exists(self.file(f"arrays_{name}.npz")):       # the state that the head reads, for the repository
            with open(self.file("settings.json")) as f:
                layer = json.load(f)["read_index"]
            H = np.load(self.file(f"states_{name}.npy"), mmap_mode="r")
            np.savez(self.file(f"arrays_{name}.npz"), H=np.array(H[:, layer]), SE=column(rows, "SE"), correct=column(rows, "correct"))

    def arrays(self, name):
        with np.load(self.file(f"arrays_{name}.npz")) as z:
            return z["H"].astype(np.float64), z["SE"], z["correct"]

    def fit_head(self):
        """The recipe of run_phase1.py: ridge regression on exp(-SE), penalty by five-fold AUROC, Platt scaling."""
        if os.path.exists(self.file("ridge_head.npz")):
            return
        H, SE, correct = self.arrays("triviaqa")
        n = len(H) // 2
        H, SE, correct = H[:n], SE[:n], correct[:n]
        scores = {}
        for lam in PENALTIES:
            held_out = []
            for fold in np.array_split(np.arange(n), 5):
                rest = np.setdiff1d(np.arange(n), fold)
                held_out.append(auroc(RidgePrecisionHead(lam).fit(H[rest], SE[rest]).predict(H[fold]), correct[fold]))
            held_out = [a for a in held_out if not np.isnan(a)]
            scores[lam] = float(np.mean(held_out)) if held_out else 0.0
        lam = max(scores, key=scores.get)
        head = RidgePrecisionHead(lam).fit(H, SE, correct=correct)
        np.savez(self.file("ridge_head.npz"), w=head.w, mu=head.mu, sd=head.sd, platt_a=head.a, platt_b=head.b, ybar=head.ybar,
                 lam=lam, cv_penalties=np.array(PENALTIES), cv_auroc=np.array([scores[x] for x in PENALTIES]))
        print("head fitted, cross-validated AUROC by penalty:", {f"{k:g}": round(v, 3) for k, v in scores.items()}, flush=True)

    def head(self):
        if not os.path.exists(self.file("ridge_head.npz")):
            sys.exit("The precision head does not exist yet. Run the detection part first.")
        return FrozenRidgeHead(self.file("ridge_head.npz"))

    def precision(self, question, head):
        return head.predict(states(self.loaded[1], self.encode(PROMPT.format(question)))[self.layer])

    # -------------------------------- retrieval
    def retrieval(self):
        items, file = load_items(800)[:self.limit], self.file("retrieval.jsonl")
        done = len(read_jsonl(file))
        if done >= len(items):
            return
        head, match = self.head(), NormalizedMatch()
        tok, model, _ = self.model()
        progress = Progress("retrieval", done, len(items))
        with open(file, "a") as f:
            for i in range(done, len(items)):
                it = items[i]
                question, golds = it["question"], it["golds"]
                closed, p_mean, p_joint = greedy_with_probability(model, tok, self.encode(PROMPT.format(question)), ANSWER_TOKENS)
                opened = greedy(model, tok, self.encode(open_book_prompt(it["evidence"], question)), ANSWER_TOKENS)
                f.write(json.dumps(dict(i=i, question=question, pi=self.precision(question, head), p_mean=p_mean, p_joint=p_joint,
                                        closed=closed, opened=opened, closed_correct=int(any(match(closed, g) for g in golds)),
                                        open_correct=int(any(match(opened, g) for g in golds)))) + "\n")
                f.flush()
                progress.tick(i + 1)

    # -------------------------------- attention
    def attention(self):
        items = load_squad(SQUAD_SKIP + SQUAD_GOLD, distractors=2)[SQUAD_SKIP:][:self.limit]
        n_conflict = self.limit // 2 if self.limit else SQUAD_CONFLICT
        file, precision_file = self.file("attention.jsonl"), self.file("attention_precision.json")
        done = len(read_jsonl(file))
        if done >= len(items):
            return
        head = self.head()
        self.model()
        if not os.path.exists(precision_file):
            values = [self.precision(it["question"], head) for it in items]
            with open(precision_file, "w") as f:
                json.dump(values, f)
        with open(precision_file) as f:
            pi = np.array(json.load(f))
        scaled = GAMMA * (1 - pi)
        strength = dict(base=np.zeros(len(pi)), scaled=scaled, constant=np.full(len(pi), scaled.mean()))
        print(f"attention: {len(items)} questions, mean strength {scaled.mean():.3f}", flush=True)
        # The questions with a substituted answer come first and take twice as long
        progress = Progress("attention, both", done, n_conflict) if done < n_conflict else Progress("attention, correct", done, len(items))
        with open(file, "a") as f:
            for i in range(done, len(items)):
                if i == n_conflict:
                    progress = Progress("attention, correct", i, len(items))
                it = items[i]
                row = dict(i=i, question=it["question"], golds=it["golds"], donor=it["donor"], pi=float(pi[i]),
                           strength={a: float(strength[a][i]) for a in ARMS})
                for kind, context in (("gold", it["context"]), ("conflict", it["conflict_context"])):
                    if kind == "gold" or i < n_conflict:
                        row[kind] = {a: self.respond(context, it["question"], strength[a][i]) for a in ARMS}
                f.write(json.dumps(row) + "\n")
                f.flush()
                progress.tick(i + 1)

    def respond(self, context, question, strength):
        tok, model, _ = self.loaded
        if strength:
            self.gate.set_strength(*context_token_span(tok, PREFIX, context), strength)
        text = greedy(model, tok, self.encode(open_book_prompt(context, question)), SQUAD_TOKENS)
        self.gate.clear()
        return text

    # -------------------------------- analysis
    def analyze(self):
        with open(self.file("settings.json")) as f:
            result = dict(settings=json.load(f))
        head = self.head()
        for name in ("triviaqa", "nq_open"):
            if os.path.exists(self.file(f"arrays_{name}.npz")):
                result[name] = self.detection_result(name, head)
        rows = read_jsonl(self.file("retrieval.jsonl"))
        if rows:
            result["retrieval"] = retrieval_result(rows)
        rows = read_jsonl(self.file("attention.jsonl"))
        if rows:
            result["attention"] = attention_result(rows)
        with open(self.file("results.json"), "w") as f:
            json.dump(result, f, indent=2)
        report(result)
        print(f"\nsaved {os.path.relpath(self.file('results.json'))}")

    def detection_result(self, name, head):
        H, SE, correct = self.arrays(name)
        rows = read_jsonl(self.file(f"{name}.jsonl"))
        start = len(H) // 2 if name == "triviaqa" else 0
        y = correct[start:]
        pi = np.array([head.predict(h) for h in H[start:]])
        signals = dict(pi=pi, SE=-SE[start:], p_mean=column(rows, "p_mean")[start:], p_joint=column(rows, "p_joint")[start:])
        r = dict(n=len(y), accuracy=float(y.mean()), auroc={k: auroc(v, y) for k, v in signals.items()}, ece=ece(pi, y),
                 mean_precision=float(pi.mean()))
        r["auroc_ci"] = {k: interval(lambda i: auroc(v[i], y[i]), len(y)) for k, v in signals.items()}
        r["head_minus"] = {k: dict(difference=r["auroc"]["pi"] - r["auroc"][k],
                                   ci=interval(lambda i: auroc(pi[i], y[i]) - auroc(v[i], y[i]), len(y)))
                           for k, v in signals.items() if k != "pi"}
        states_file = self.file(f"states_{name}.npy")
        if name == "triviaqa" and os.path.exists(states_file):
            r["auroc_by_hidden_state"] = layer_profile(np.load(states_file, mmap_mode="r"), SE, correct, start,
                                                       float(np.load(self.file("ridge_head.npz"))["lam"]))
        return r


def layer_profile(H, SE, correct, n, lam):
    """Test AUROC of the same readout at every hidden state, with the penalty of the head."""
    y, result = np.exp(-SE[:n]), []
    for layer in range(H.shape[1]):
        X = np.array(H[:, layer], np.float64)
        X = (X - X[:n].mean(0)) / (X[:n].std(0) + 1e-8)
        weights = np.linalg.solve(X[:n] @ X[:n].T + lam * np.eye(n), y - y.mean())     # dual form of ridge regression
        result.append(auroc(X[n:] @ (X[:n].T @ weights), correct[n:]))
    return result


def routed(signal, closed, opened):
    use = np.zeros(len(signal), bool)
    use[np.argsort(signal, kind="stable")[:len(signal) // 2]] = True
    return float(np.where(use, opened, closed).mean())


def retrieval_result(rows):
    closed, opened = column(rows, "closed_correct"), column(rows, "open_correct")
    signals = {k: column(rows, k) for k in ("pi", "p_mean", "p_joint")}

    def gain(i, key="pi"):
        c, o = closed[i], opened[i]
        return routed(signals[key][i], c, o) - (c.mean() + o.mean()) / 2
    every = np.arange(len(rows))
    return dict(n=len(rows), never=float(closed.mean()), always=float(opened.mean()), random_half=float((closed.mean() + opened.mean()) / 2),
                half={k: routed(v, closed, opened) for k, v in signals.items()},
                head_minus_random=dict(difference=float(gain(every)), ci=interval(gain, len(rows))),
                head_minus_probability={k: dict(difference=float(gain(every) - gain(every, k)), ci=interval(
                    lambda i: gain(i) - gain(i, k), len(rows))) for k in ("p_mean", "p_joint")})


def attention_result(rows):
    match = NormalizedMatch()
    both = [r for r in rows if "conflict" in r]
    right = {a: np.array([int(any(match(r["gold"][a], g) for g in r["golds"])) for r in rows]) for a in ARMS}
    follows = {a: np.array([int(match(r["conflict"][a], r["donor"])) for r in both]) for a in ARMS}
    pairs = (("base", "scaled"), ("base", "constant"), ("constant", "scaled"))
    return dict(mean_strength={a: float(np.mean([r["strength"][a] for r in rows])) for a in ARMS},
                empty_answers={a: sum(r["gold"][a] == "" for r in rows) for a in ARMS},
                correct_evidence=dict(n=len(rows), accuracy={a: float(v.mean()) for a, v in right.items()},
                                      comparisons={f"{a} -> {b}": paired(right[a], right[b]) for a, b in pairs}),
                substituted_answer=dict(n=len(both), follows={a: float(v.mean()) for a, v in follows.items()},
                                        comparisons={f"{a} -> {b}": paired(follows[a], follows[b]) for a, b in pairs}))


def report(result):
    s = result["settings"]
    print(f"\n{s['model']}, {s['precision']}, head reads hidden state {s['read_index']} of {s['blocks']}")
    for name in ("triviaqa", "nq_open"):
        if name in result:
            r = result[name]
            print(f"\n{name}, n={r['n']}: accuracy {r['accuracy']:.3f}, ECE of the head {r['ece']:.3f}")
            for k, label in (("pi", "precision head"), ("SE", "semantic entropy"), ("p_mean", "probability per token"), ("p_joint", "joint probability")):
                line = f"  AUROC {label:22s} {r['auroc'][k]:.3f} [{r['auroc_ci'][k][0]:.3f}, {r['auroc_ci'][k][1]:.3f}]"
                if k != "pi":
                    d = r["head_minus"][k]
                    line += f"   head minus this {d['difference']:+.3f} [{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}]"
                print(line)
            if "auroc_by_hidden_state" in r:
                print("  AUROC by hidden state:", " ".join(f"{a:.2f}" for a in r["auroc_by_hidden_state"]))
    if "retrieval" in result:
        r = result["retrieval"]
        d = r["head_minus_random"]
        print(f"\nretrieval, n={r['n']}: never {r['never']:.3f}, always {r['always']:.3f}; for half of the questions: random "
              f"{r['random_half']:.3f}, head {r['half']['pi']:.3f}, per token {r['half']['p_mean']:.3f}, joint {r['half']['p_joint']:.3f}\n"
              f"  head minus random {100 * d['difference']:+.1f} points [{100 * d['ci'][0]:+.1f}, {100 * d['ci'][1]:+.1f}]")
    if "attention" in result:
        for key, what, label in (("correct_evidence", "accuracy", "attention, accuracy with correct evidence"),
                                 ("substituted_answer", "follows", "attention, answers that follow the substitute")):
            r = result["attention"][key]
            print(f"\n{label}, n={r['n']}:", {a: round(v, 3) for a, v in r[what].items()})
            for name, c in r["comparisons"].items():
                print(f"  {name:20s} {100 * c['difference']:+5.1f} points [{100 * c['ci'][0]:+.1f}, {100 * c['ci'][1]:+.1f}]   "
                      f"+{c['gained']} -{c['lost']}, p = {c['p']:.2g}")


def estimate():
    """Hours of a full run at the pace of the trial."""
    full = {"triviaqa": 2 * N_FIT, "nq_open": 500, "retrieval": 800, "attention, both": SQUAD_CONFLICT,
            "attention, correct": SQUAD_GOLD - SQUAD_CONFLICT}
    hours = {k: Progress.pace[k] * n / 3600 for k, n in full.items() if k in Progress.pace}
    if hours:
        print("\nTRIAL FINISHED. At this pace the full run takes about", f"{sum(hours.values()):.1f} hours:",
              ", ".join(f"{k} {v:.1f}" for k, v in hours.items()))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="default: by memory, see above")
    ap.add_argument("--parts", nargs="+", choices=PARTS, default=list(PARTS))
    ap.add_argument("--limit", type=int, help="trial run on this many questions per part, in a separate folder")
    ap.add_argument("--analyze", action="store_true", help="only evaluate the answers collected so far")
    args = ap.parse_args()
    name = args.model or choose_model()
    size = re.search(r"([\d.]+b)\b", name.lower())
    out = path(f"larger_model_{size.group(1) if size else os.path.basename(name)}" + ("_trial" if args.limit else ""))
    os.makedirs(out, exist_ok=True)
    torch.manual_seed(0)
    lab = Lab(name, out, args.limit)
    for part in PARTS:
        if part in args.parts and not args.analyze:
            getattr(lab, part)()
    lab.analyze()
    if args.limit:
        estimate()


if __name__ == "__main__":
    main()
