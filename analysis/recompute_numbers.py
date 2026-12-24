"""Recompute the values reported in the paper from the released result files.

Run from the root of the NOEMA repository (needs only numpy):

    python analysis/recompute_numbers.py            # or: python recompute_numbers.py /path/to/NOEMA

It reads the .npz / .jsonl / .json files and prints the numbers in the paper, by section. No model is loaded.
"""
import json
import os
import re
import sys
from math import comb

import numpy as np

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
sys.path.insert(0, ROOT)
from noema.metrics import auroc, ece                      # noqa: E402
from noema.precision_head import NumpyPrecisionProbe, RidgePrecisionHead  # noqa: E402


def arrays(folder):
    z = np.load(os.path.join(ROOT, folder, "arrays.npz"))
    return z["H"].astype(float), z["SE"].astype(float), z["correct"].astype(int)


def rows(path):
    with open(os.path.join(ROOT, path)) as f:
        return [json.loads(line) for line in f]


def col(recs, key):
    return np.array([r[key] for r in recs])


if int(np.__version__.split(".")[0]) >= 2:
    np.set_printoptions(legacy="1.25")                    # print 0.5, not np.float64(0.5)


def boot(fn, n, b=5000):
    """Percentile bootstrap over items; fn takes an index array."""
    rng = np.random.default_rng(0)                         # fresh stream, so results do not depend on call order
    vals = [fn(rng.integers(0, n, n)) for _ in range(b)]
    vals = [v for v in vals if not np.isnan(v)]
    return [round(float(v), 3) for v in np.percentile(vals, [2.5, 97.5])]


def mcnemar(before, after):
    gained = int(((before == 0) & (after == 1)).sum())
    lost = int(((before == 1) & (after == 0)).sum())
    n = gained + lost
    p = 1.0 if n == 0 else min(1.0, 2 * sum(comb(n, k) for k in range(min(gained, lost) + 1)) / 2 ** n)
    return f"{before.mean():.3f} -> {after.mean():.3f}  (+{gained}/-{lost}, exact McNemar p={p:.2g})"


def head_line(text):
    print("\n" + text + "\n" + "-" * len(text))


# ---------------------------------------------------------------- the frozen head
H, SE, C = arrays("phase1_triviaqa_n2000")
N = 1000                                                   # first half trains, second half tests
head = RidgePrecisionHead(1e4).fit(H[:N], SE[:N], correct=C[:N])
pi_tr, pi_te = head.predict(H[:N]), head.predict(H[N:])
se_te, c_te = SE[N:], C[N:]

head_line("5.1  Detection on the TriviaQA test half (n=1000)")
print(f"accuracy {c_te.mean():.3f}")
print(f"AUROC sampled SE {auroc(se_te, 1 - c_te):.4f}   head {auroc(-pi_te, 1 - c_te):.4f}   ECE {ece(pi_te, c_te):.4f}")
x_tr = (H[:N] - head.mu) / head.sd @ head.w + head.ybar
x_te = (H[N:] - head.mu) / head.sd @ head.w + head.ybar
A = np.stack([x_tr, np.ones(N)], 1)
theta = np.zeros(2)
for _ in range(50):                                        # Newton steps: the Platt fit run to convergence
    p = 1 / (1 + np.exp(-A @ theta))
    theta -= np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A, A.T @ (p - C[:N]))
print(f"ECE if the Platt fit is run to convergence: {ece(1 / (1 + np.exp(-(theta[0] * x_te + theta[1]))), c_te):.4f} "
      f"(a={theta[0]:.2f}, b={theta[1]:.2f}; released head a={head.a:.2f}, b={head.b:.2f})")
print("paired difference head - SE:", round(auroc(-pi_te, 1 - c_te) - auroc(se_te, 1 - c_te), 4), "95% CI",
      boot(lambda i: auroc(-pi_te[i], 1 - c_te[i]) - auroc(se_te[i], 1 - c_te[i]), N))

mu, sd = H[:N].mean(0), H[:N].std(0) + 1e-8
X, T = (H[:N] - mu) / sd, (H[N:] - mu) / sd
G = X @ X.T
hard = (SE < np.median(SE[:N])).astype(float)


def ridge_auroc(target, lam):
    a = np.linalg.solve(G + lam * np.eye(N), target[:N] - target[:N].mean())
    return auroc(-(T @ (X.T @ a)), 1 - c_te)


print("ridge penalty -> test AUROC   soft target exp(-SE) | median-split target")
for lam in (1e2, 1e3, 1e4, 1e5):
    print(f"   lambda={lam:.0e}:  {ridge_auroc(np.exp(-SE), lam):.3f} | {ridge_auroc(hard, lam):.3f}")
print(f"ridge trained on correctness instead of SE, lambda=1e4: {ridge_auroc(C.astype(float), 1e4):.3f}")
lp = NumpyPrecisionProbe(H.shape[1]).fit(H[:N], hard[:N])
print(f"logistic probe, median-split labels, L2=1e-3: train {auroc(-lp.predict(H[:N]), 1 - C[:N]):.3f} "
      f"test {auroc(-lp.predict(H[N:]), 1 - c_te):.3f}")

head_line("5.2  Transfer of the frozen head")
for name, folder in (("NQ-Open", "phase1_nq_open_n500"), ("SimpleQA", "phase1_simpleqa_n500")):
    h, s, c = arrays(folder)
    q = head.predict(h)
    m = q >= 0.55
    print(f"{name}: accuracy {c.mean():.3f}  SE AUROC {auroc(s, 1 - c):.4f}  head AUROC {auroc(-q, 1 - c):.4f}  "
          f"diff CI {boot(lambda i: auroc(-q[i], 1 - c[i]) - auroc(s[i], 1 - c[i]), len(c))}")
    print(f"   mean pi {q.mean():.3f}   ECE {ece(q, c):.4f}   pi>=0.55: {m.sum()} answered, {c[m].sum()} correct")
    print(f"   mean SE: correct {s[c == 1].mean():.2f}, incorrect {s[c == 0].mean():.2f}")
    # Earlier versions of analysis_ood.json gave the ECE that results when the constant ybar is left out of the score.
    raw = (h - head.mu) / head.sd @ head.w
    no_ybar = 1 / (1 + np.exp(-(head.a * raw + head.b)))
    filed = json.load(open(os.path.join(ROOT, folder, "analysis_ood.json")))
    print(f"   analysis_ood.json: ECE {filed['ece_transferred']:.4f}   before the fix {filed.get('ece_transferred_before_fix', filed['ece_transferred']):.6f}"
          f" = ECE without ybar {ece(no_ybar, c):.6f}")

h, s, c = arrays("phase1_nq_open_n500")
score = (h - head.mu) / head.sd @ head.w + head.ybar


def platt(x, y, steps=2000, lr=0.5):
    m_, s_ = x.mean(), x.std()
    t, a, b = (x - m_) / s_, 0.0, 0.0
    for _ in range(steps):
        p = 1 / (1 + np.exp(-(a * t + b)))
        a -= lr * ((p - y) * t).mean()
        b -= lr * (p - y).mean()
    return lambda v: 1 / (1 + np.exp(-(a * (v - m_) / s_ + b)))


w_c = np.linalg.solve(X.T @ X + 1e4 * np.eye(X.shape[1]), X.T @ (C[:N] - C[:N].mean()))   # ridge fitted on correctness
direct = (h - mu) / sd @ w_c
print(f"ridge trained on correctness, applied to NQ-Open: {auroc(-direct, 1 - c):.3f}; SE-trained minus correctness-trained, "
      f"NQ-Open CI {boot(lambda i: auroc(-score[i], 1 - c[i]) - auroc(-direct[i], 1 - c[i]), len(c))}, "
      f"TriviaQA CI {boot(lambda i: auroc(-x_te[i], 1 - c_te[i]) - auroc(-(T @ w_c)[i], 1 - c_te[i]), N)}")
refit, rng = [], np.random.default_rng(0)
for _ in range(200):
    i = rng.permutation(500)
    f = platt(score[i[:100]], c[i[:100]])
    refit.append(ece(f(score[i[100:]]), c[i[100:]]))
print(f"NQ-Open, Platt refitted on 100 labels, ECE on the other 400: mean {np.mean(refit):.3f}, "
      f"5th-95th percentile {np.percentile(refit, 5):.3f}-{np.percentile(refit, 95):.3f}")

head_line("5.3  Layer sweep")
sweep = json.load(open(os.path.join(ROOT, "layer_sweep/layer_sweep.json")))["per_layer"]
print({k: round(v["auroc"], 3) for k, v in sweep.items() if k in ("0", "1", "16", "21", "22", "23", "24", "25", "26", "27", "28")})
print("index 0 confidence interval:", sweep["0"]["ci"], "(zero width: the input is the same token for every question)")

wording = os.path.join(ROOT, "control_wording/results.json")
if os.path.exists(wording):
    print("baselines that see only the wording of the question: AUROC on TriviaQA | NQ-Open | retrieval questions, and advantage of the head")
    for x in json.load(open(wording))["baselines"]:
        gap = "   ".join("{:+.3f} [{:.3f}, {:.3f}]".format(d["difference"], *d["ci"]) for d in x["head_advantage"].values())
        print(f"   {x['features'] + ', ' + x['target']:32s} CV {x['cv_auroc']:.3f}: {x['triviaqa']:.3f} | {x['nq_open']:.3f} | {x['retrieval']:.3f}   {gap}")

head_line("5.4  Abstention (TriviaQA test half)")


def threshold(pi, correct, risk):
    o = np.argsort(-pi)
    cum = np.cumsum(1 - correct[o]) / np.arange(1, len(o) + 1)
    return pi[o][np.where(cum <= risk)[0][-1]]


for label, t in (("tau = 0.55", 0.55), ("5% risk, tau chosen on test half", threshold(pi_te, c_te, 0.05)),
                 ("5% risk, tau chosen on training half", threshold(pi_tr, C[:N], 0.05))):
    m = pi_te >= t
    wrong = 1 - c_te
    print(f"{label:38s} tau={t:.3f} answered {m.sum():4d}  errors {wrong[m].sum():3d}  risk {wrong[m].mean():.3f}  "
          f"errors withheld {1 - wrong[m].sum() / wrong.sum():.3f}  correct answers kept {c_te[m].sum() / c_te.sum():.3f}")


def aurc(conf, correct, draws=200):
    """Area under risk-coverage; ties in the score are broken at random and averaged."""
    out, rng = [], np.random.default_rng(0)
    for _ in range(draws):
        o = np.lexsort((rng.random(len(conf)), -conf))
        out.append(np.trapezoid(np.cumsum(1 - correct[o]) / np.arange(1, len(o) + 1), np.arange(1, len(o) + 1) / len(o)))
    return np.mean(out)


print(f"AURC head {aurc(pi_te, c_te, 1):.3f}   SE {aurc(-se_te, c_te):.3f}")

head_line("5.4  Adaptive retrieval (TriviaQA with Wikipedia evidence, n=800)")
r = rows("phase2c_adaptive_n800/items.jsonl")
pi, closed, opened = col(r, "pi"), col(r, "closed_correct"), col(r, "open_correct")
# Same question -> same prompt -> same hidden state -> bit-identical pi. The scores in items.jsonl were computed with
# the weights saved in ridge_head.npz, so the comparison has to use those weights and not a refit.
sv = np.load(os.path.join(ROOT, "phase1_triviaqa_n2000/ridge_head.npz"))
all_pi = 1 / (1 + np.exp(-(float(sv["platt_a"]) * ((H - sv["mu"]) / sv["sd"] @ sv["w"] + np.exp(-SE[:N]).mean()) + float(sv["platt_b"]))))
gap = np.abs(pi[:, None] - all_pi[None, :])
match, dup = gap.argmin(1), gap.min(1) < 1e-12
in_train = dup & (match < N)
print(f"questions also in the 2,000 detection questions: {dup.sum()}  (training half {in_train.sum()}, test half {(dup & (match >= N)).sum()})")


def routed(p, a, b, budget):
    k = int(round(budget * len(p)))
    use = np.zeros(len(p), bool)
    use[np.argsort(p, kind="stable")[:k]] = True
    return np.where(use, b, a).mean()


for label, keep in (("all 800", np.ones(len(pi), bool)), ("without training-half overlap", ~in_train)):
    p, a, b = pi[keep], closed[keep], opened[keep]
    print(f"{label}: n={keep.sum()} closed {a.mean():.4f} always {b.mean():.4f} oracle {np.maximum(a, b).mean():.4f} "
          f"head AUROC {auroc(-p, 1 - a):.4f} {boot(lambda i: auroc(-p[i], 1 - a[i]), len(p))} ECE {ece(p, a):.3f}")
    for bud in (0.3, 0.5):
        rnd = (1 - bud) * a.mean() + bud * b.mean()
        acc = routed(p, a, b, bud)
        ci = boot(lambda i: routed(p[i], a[i], b[i], bud) - ((1 - bud) * a[i].mean() + bud * b[i].mean()), len(p))
        print(f"   budget {bud:.0%}: routed {acc:.4f} random {rnd:.4f} diff {100 * (acc - rnd):+.1f} pts CI {ci}  "
              f"share of always-retrieve {acc / b.mean():.3f}  share of gain {(acc - a.mean()) / (b.mean() - a.mean()):.3f}")
print("smallest advantage over random at budgets 10%..90% (pts):",
      round(min(100 * (routed(pi, closed, opened, b / 10) - ((1 - b / 10) * closed.mean() + b / 10 * opened.mean())) for b in range(1, 10)), 1))

head_line("5.5  Attention gating")
RUNS = [("pilot, gamma=4, 1 passage", "phase2_squad_n25"), ("sweep, gamma=1", "phase2_squad_n50_g1_d2"),
        ("sweep, gamma=2", "phase2_squad_n50_g2_d2"), ("sweep, gamma=4", "phase2_squad_n50_g4_d2"),
        ("main, gamma=2", "phase2_squad_n500_g2_d2"), ("pi<0.3, gamma=2", "phase2_squad_n1500_g2_d3_pi0.3")]
sweep_q = {x["question"] for x in rows("phase2_squad_n50_g2_d2/items.jsonl")}
for label, folder in RUNS:
    raw_rows = rows(folder + "/items.jsonl")
    r = [x for x in raw_rows if not x.get("skipped")]
    print(f"\n{label}: screened {len(raw_rows)}, kept {len(r)}")
    print("   correct evidence, accuracy:      ", mcnemar(col(r, "clean_base_correct"), col(r, "clean_gated_correct")))
    print("   conflict, follows substituted:   ", mcnemar(col(r, "conflict_base_follows"), col(r, "conflict_gated_follows")))
    if len(r) > 100:
        for arm in ("base", "gated"):
            f, g = col(r, f"conflict_{arm}_follows"), col(r, f"conflict_{arm}_parametric")
            print(f"   conflict, {arm:5s}: substituted {f.mean():.3f} original {g.mean():.3f} neither {((f == 0) & (g == 0)).mean():.3f}")
        p = col(r, "pi")
        t = np.digitize(p, np.quantile(p, [1 / 3, 2 / 3]))
        for k, nm in enumerate(("low", "mid", "high")):
            m = t == k
            print(f"   {nm:4s} pi tercile (n={m.sum()}) accuracy  ", mcnemar(col(r, "clean_base_correct")[m], col(r, "clean_gated_correct")[m]))
            print(f"   {'':4s}                    substituted", mcnemar(col(r, "conflict_base_follows")[m], col(r, "conflict_gated_follows")[m]))
    if folder.endswith("n500_g2_d2"):
        k = [x for x in r if x["question"] not in sweep_q]
        print(f"   without the {len(r) - len(k)} sweep items, substituted:", mcnemar(col(k, "conflict_base_follows"), col(k, "conflict_gated_follows")))
        print(f"   without the {len(r) - len(k)} sweep items, accuracy:   ", mcnemar(col(k, "clean_base_correct"), col(k, "clean_gated_correct")))
r = rows("phase2b_lostmiddle_n200_g2/items.jsonl")
print(f"\nlong context, n={len(r)}")
for pos in ("first", "middle", "last"):
    print(f"   gold passage {pos:6s}:", mcnemar(col(r, pos + "_base"), col(r, pos + "_gated")))
r = rows("phase2d_evidence_n400_g2/items.jsonl")
print(f"\nevidence-targeted, n={len(r)}; scorer top-1 {col(r, 'scorer_hit').mean():.2f}; answers found only in a distractor {col(r, 'base_from_distractor').sum()}")
print("   whole block :", mcnemar(col(r, "base_correct"), col(r, "block_correct")))
print("   top passage :", mcnemar(col(r, "base_correct"), col(r, "evid_correct")))

head_line("5.7  Preference tuning")
for folder in ("phase3_standard", "phase3_annealed", "phase3_standard_strong_s0", "phase3_annealed_strong_s0"):
    h = json.load(open(os.path.join(ROOT, folder, "history.json")))["history"]
    step, e, rw, sd_, d2 = (np.array([x[k] for x in h]) for k in ("step", "ece", "reward", "sem_div", "distinct2"))
    print(f"{folder}: ECE {e[0]:.3f} -> {e[-1]:.3f}; reward {rw[-1]:.2f}; semantic diversity {sd_[0]:.3f} -> {sd_[-1]:.3f}; "
          f"distinct-2 {d2[0]:.3f} -> {d2[-1]:.3f}; last phase logged: {h[-1]['phase']}")
    if step[-1] > 600:
        m = step >= 500
        print(f"   steps >= 500: ECE {e[m].min():.3f}-{e[m].max():.3f} (mean {e[m].mean():.3f}); reward from step 100 on {rw[1:].min():.2f}-{rw[1:].max():.2f}")
        i = list(step).index(2000)
        print(f"   step 500: ECE {e[list(step).index(500)]:.3f}   step 2000: ECE {e[i]:.3f}, semantic diversity {sd_[i]:.3f}, distinct-2 {d2[i]:.3f}")
        pl = [j for j, x in enumerate(h) if x["phase"] == "plasticity"]
        if pl:
            print("   plasticity evaluations: ECE", [round(float(e[j]), 3) for j in pl], " change from previous", [round(float(e[j] - e[j - 1]), 3) for j in pl])

# ---------------------------------------------------------------- control experiments (EXPERIMENT_PLAN.md)
if os.path.exists(os.path.join(ROOT, "control_tuning/base_triviaqa.npz")):
    sys.path.insert(0, os.path.join(ROOT, "experiments"))
    from _shared import auroc as area, interval, paired
    from scipy.stats import rankdata

    T = {}
    for arm in ("base", "standard", "annealed"):
        for name in ("triviaqa", "nq_open", "fit") + (("retrieval",) if arm == "base" else ()):
            with np.load(os.path.join(ROOT, f"control_tuning/{arm}_{name}.npz")) as z:
                T[arm, name] = {k: z[k] for k in z.files}
        for name in ("triviaqa", "nq_open") + (("retrieval",) if arm == "base" else ()):
            T[arm, name]["both"] = rankdata(T[arm, name]["pi"]) + rankdata(T[arm, name]["p_mean"])

    def show(d, ci):
        return f"{d:+.3f} [{ci[0]:+.3f}, {ci[1]:+.3f}]"

    def gain(name, arm_a, key_a, arm_b, key_b):
        x, u = T[arm_a, name][key_a], T[arm_a, name]["correct"]
        z, v = T[arm_b, name][key_b], T[arm_b, name]["correct"]
        return show(area(x, u) - area(z, v), interval(lambda i: area(x[i], u[i]) - area(z[i], v[i]), len(u)))

    head_line("5.3  Probability of the answer as a baseline (base model)")
    for name in ("triviaqa", "nq_open"):
        d = T["base", name]
        print(name, "AUROC", {k: round(area(d[k], d["correct"]), 3) for k in ("pi", "p_mean", "p_joint", "both")},
              "| head minus p_mean", gain(name, "base", "pi", "base", "p_mean"), "| head minus p_joint",
              gain(name, "base", "pi", "base", "p_joint"), "| both minus head", gain(name, "base", "both", "base", "pi"))
    d = T["base", "retrieval"]
    for bud in (0.3, 0.5, 0.7):
        print(f"retrieval, budget {bud:.0%}:", {k: round(float(100 * routed(d[k], closed, opened, bud)), 2) for k in ("pi", "p_mean", "p_joint")})
    for k in ("p_mean", "p_joint"):
        print(f"   budget 50%, head minus {k}", show(routed(d["pi"], closed, opened, .5) - routed(d[k], closed, opened, .5), interval(
            lambda i: routed(d["pi"][i], closed[i], opened[i], .5) - routed(d[k][i], closed[i], opened[i], .5), len(closed))))

    head_line("5.7  Precision head and answer probabilities after preference tuning")
    for name in ("triviaqa", "nq_open"):
        b = T["base", name]
        for arm in ("base", "standard", "annealed"):
            d = T[arm, name]
            refit = RidgePrecisionHead(1e4).fit(T[arm, "fit"]["H"].astype(float), SE[:N])
            print(f"{name:9s}{arm:9s} accuracy {d['correct'].mean():.3f}  AUROC head {area(d['pi'], d['correct']):.3f}  refitted "
                  f"{area(refit.predict(d['H'].astype(float)), d['correct']):.3f}  p_mean {area(d['p_mean'], d['correct']):.3f}  p_joint "
                  f"{area(d['p_joint'], d['correct']):.3f}  ECE head {ece(d['pi'], d['correct']):.3f}  p as in tuning {ece(d['p_tuning'], d['matched_24']):.3f}"
                  f"  mean pi {d['pi'].mean():.3f}")
        for arm in ("standard", "annealed"):
            d, idx = T[arm, name], np.arange(len(b["pi"]))

            def did(i):
                return (area(d["pi"][i], d["correct"][i]) - area(b["pi"][i], b["correct"][i])
                        - area(d["p_mean"][i], d["correct"][i]) + area(b["p_mean"][i], b["correct"][i]))

            def shift(i, key, label):
                return ece(d[key][i], d[label][i]) - ece(b[key][i], b[label][i])
            acc = paired(b["correct"], d["correct"])
            print(f"   {arm} minus base: head", gain(name, arm, "pi", "base", "pi"), "| p_mean", gain(name, arm, "p_mean", "base", "p_mean"),
                  "| p_joint", gain(name, arm, "p_joint", "base", "p_joint"), "\n      change of head minus change of p_mean",
                  show(did(idx), interval(did, len(idx))), "| head minus p_mean", gain(name, arm, "pi", arm, "p_mean"),
                  "| head minus p_joint", gain(name, arm, "pi", arm, "p_joint"))
            for key, label in (("p_tuning", "matched_24"), ("pi", "correct")):
                print(f"      change of ECE, {key}", show(shift(idx, key, label), interval(lambda i: shift(i, key, label), len(idx), draws=2000)))
            print(f"      labels: gained {acc['gained']} lost {acc['lost']} p={acc['p']:.2g}")
        st, an, idx = T["standard", name], T["annealed", name], np.arange(len(b["pi"]))

        def between(i):
            return ece(an["p_tuning"][i], an["matched_24"][i]) - ece(st["p_tuning"][i], st["matched_24"][i])
        print("   ECE of p as in tuning, cyclic minus standard", show(between(idx), interval(between, len(idx), draws=2000)))

if os.path.exists(os.path.join(ROOT, "analysis/confident_errors.csv")):
    import csv
    from collections import Counter

    head_line("5.4  Which errors pass the gate, and AUROC by kind of question (TriviaQA test half)")
    table = {name: list(csv.DictReader(open(os.path.join(ROOT, "analysis", name), encoding="utf-8"))) for name in ("confident_errors.csv", "question_kinds.csv")}
    confident = np.where((pi_te >= 0.55) & (C[N:] == 0))[0] + N
    assert sorted(int(r["question_index"]) for r in table["confident_errors.csv"]) == confident.tolist()
    print(len(confident), "errors at 0.55 or above:", dict(Counter(r["label"] for r in table["confident_errors.csv"])))
    kind = np.array([r["kind"] for r in table["question_kinds.csv"]])
    for k in ("person", "place", "number or date", "other"):
        m = kind == k
        print(f"{k:15s} n={m.sum():3d}  accuracy {C[N:][m].mean():.3f}  AUROC {auroc(-pi_te[m], 1 - C[N:][m]):.3f}", boot(lambda i: auroc(-pi_te[m][i], 1 - C[N:][m][i]), m.sum()))

if os.path.exists(os.path.join(ROOT, "control_attention/items.jsonl")):
    from noema.semantic_entropy import NormalizedMatch

    head_line("5.5  Constant and inverted attention bias (1,000 new SQuAD questions, conflict condition)")
    hit, r = NormalizedMatch(), rows("control_attention/items.jsonl")
    arms = ("base", "scaled", "constant", "inverted")
    follows = {a: np.array([int(hit(x[a], x["donor"])) for x in r]) for a in arms}
    pi, strength = col(r, "pi"), {a: np.array([x["strength"][a] for x in r]) for a in arms}
    third = np.digitize(pi, np.quantile(pi, [1 / 3, 2 / 3]))
    for a in arms:
        print(f"{a:9s} mean strength {strength[a].mean():.3f}  follows {100 * follows[a].mean():.1f}%  by third of pi",
              [round(float(100 * follows[a][third == t].mean()), 1) for t in range(3)], "strength",
              [round(float(strength[a][third == t].mean()), 2) for t in range(3)])
    seen = {x["question"] for x in rows("phase2_squad_n1500_g2_d3_pi0.3/items.jsonl") if not x.get("skipped")}
    fresh = np.array([x["question"] not in seen for x in r])
    print("questions shared with the main run:", len({x["question"] for x in r} & {x["question"] for x in rows("phase2_squad_n500_g2_d2/items.jsonl")}),
          "| with the low-precision run:", int((~fresh).sum()))
    print("   without the latter:", {a: round(float(100 * follows[a][fresh].mean()), 1) for a in arms})
    for label, keep in (("all", fresh | True), ("without shared", fresh), ("lowest third", third == 0), ("middle third", third == 1), ("highest third", third == 2)):
        for a, b in (("constant", "scaled"), ("base", "scaled"), ("base", "constant"), ("scaled", "inverted")):
            c = paired(follows[a][keep], follows[b][keep])
            print(f"   {label:15s} n={keep.sum():4d} {a + ' -> ' + b:20s} {100 * c['difference']:+5.1f} [{100 * c['ci'][0]:+.1f}, {100 * c['ci'][1]:+.1f}] "
                  f"toward {c['gained']} away {c['lost']} p={c['p']:.2g}")
    more = follows["constant"] - follows["base"]

    def tilt(i):
        return more[i][third[i] == 2].mean() - more[i][third[i] == 0].mean()
    print("   gain from the constant bias, highest minus lowest third", show(tilt(np.arange(len(r))), interval(tilt, len(r))))

for folder in ("larger_model_7b", "larger_model_3b"):
    if not os.path.exists(os.path.join(ROOT, folder, "arrays_triviaqa.npz")):
        continue
    with open(os.path.join(ROOT, folder, "settings.json")) as f:
        setting = json.load(f)
    head_line(f"5.8  Larger model: {setting['model']}, hidden state {setting['read_index']} of {setting['blocks']}")
    saved = np.load(os.path.join(ROOT, folder, "ridge_head.npz"))
    for name in ("triviaqa", "nq_open"):
        if not os.path.exists(os.path.join(ROOT, folder, f"arrays_{name}.npz")):
            continue
        z, records = np.load(os.path.join(ROOT, folder, f"arrays_{name}.npz")), rows(f"{folder}/{name}.jsonl")
        first = len(z["H"]) // 2 if name == "triviaqa" else 0
        states, right = z["H"].astype(float), z["correct"].astype(int)
        if name == "triviaqa":                                                      # refit the head from the stored states
            refit = RidgePrecisionHead(float(saved["lam"])).fit(states[:first], z["SE"][:first], correct=right[:first])
            assert np.allclose(refit.w, saved["w"], rtol=1e-6, atol=1e-9), "the stored head does not follow from the stored states"
            print("penalty", float(saved["lam"]), "cross-validated AUROC", dict(zip(saved["cv_penalties"].tolist(), saved["cv_auroc"].round(3).tolist())))
        raw = (states[first:] - saved["mu"]) / saved["sd"] @ saved["w"] + float(saved["ybar"])
        estimate = 1 / (1 + np.exp(-(float(saved["platt_a"]) * raw + float(saved["platt_b"]))))
        y, m = right[first:], len(right) - first
        signal = {"head": estimate, "semantic entropy": -z["SE"][first:], "per token": col(records, "p_mean")[first:], "joint": col(records, "p_joint")[first:]}
        print(f"{name}: n = {m}, accuracy {y.mean():.3f}, ECE of the head {ece(estimate, y):.3f}, mean estimate {estimate.mean():.3f}")
        area = lambda v, i: auroc(-v[i], 1 - y[i])
        whole = np.arange(m)
        for k, v in signal.items():
            print(f"  AUROC {k:17s} {area(v, whole):.3f}", boot(lambda i: area(v, i), m), "" if k == "head" else
                  f"head minus this {area(estimate, whole) - area(v, whole):+.3f} {boot(lambda i: area(estimate, i) - area(v, i), m)}")
        print(f"  head relative to semantic entropy {area(estimate, whole) / area(signal['semantic entropy'], whole):.3f}")
        if name == "triviaqa":
            keep = estimate >= 0.55
            print(f"  answered at 0.55 or above: {keep.sum()}, correct {y[keep].mean():.3f}")
    if os.path.exists(os.path.join(ROOT, folder, "retrieval.jsonl")):
        records = rows(f"{folder}/retrieval.jsonl")
        m, shut, opened = len(records), col(records, "closed_correct"), col(records, "open_correct")

        def half(v, i):
            use = np.zeros(len(i), bool)
            use[np.argsort(v[i], kind="stable")[:len(i) // 2]] = True
            return np.where(use, opened[i], shut[i]).mean()
        whole, estimate = np.arange(m), col(records, "pi")
        by_chance = lambda i: (shut[i].mean() + opened[i].mean()) / 2
        print(f"retrieval: n = {m}, never {shut.mean():.3f}, always {opened.mean():.3f}, random half {by_chance(whole):.3f}, half chosen by the head {half(estimate, whole):.3f}")
        print(f"  head minus random half {half(estimate, whole) - by_chance(whole):+.3f}", boot(lambda i: half(estimate, i) - by_chance(i), m),
              f"head minus never {half(estimate, whole) - shut.mean():+.3f}", boot(lambda i: half(estimate, i) - shut[i].mean(), m))
        lacks = re.compile(r"(\bnot\b|n't|\bno\b) (explicitly |directly |specifically |clearly )*(mention|provide|state|specif|contain|inform|given|include|indicate)|context (provided )?does", re.I)
        refuses, lost = np.array([bool(lacks.search(r["opened"])) for r in records]), (shut == 1) & (opened == 0)
        print(f"  right without evidence and wrong with it {lost.sum()}, the reverse {((shut == 0) & (opened == 1)).sum()}; of the former, answers that say the context lacks the information {(lost & refuses).sum()}")
        for k in ("p_mean", "p_joint"):
            v = col(records, k)
            print(f"  chosen by {k} {half(v, whole):.3f}, head minus this {half(estimate, whole) - half(v, whole):+.3f}", boot(lambda i: half(estimate, i) - half(v, i), m),
                  f"this minus never {half(v, whole) - shut.mean():+.3f}", boot(lambda i: half(v, i) - shut[i].mean(), m))

if os.path.exists(os.path.join(ROOT, "control_wording", "results_larger.json")):
    with open(os.path.join(ROOT, "control_wording", "results_larger.json")) as f:
        table = json.load(f)
    print("wording baselines on the answers of the larger model (from the stored result file)")
    for r in table["baselines"]:
        print(f"  {r['features'] + ', ' + r['target']:32s} TriviaQA {r['triviaqa']:.3f}  NQ-Open {r['nq_open']:.3f}  head minus this",
              "; ".join("{:.3f} [{:.3f}, {:.3f}]".format(d["difference"], *d["ci"]) for d in r["head_advantage"].values()))

from noema.semantic_entropy import NormalizedMatch  # noqa: E402

for name, folder in (("small model", "trust_test"), ("larger model", "trust_test_7b")):
    if not os.path.exists(os.path.join(ROOT, folder, "testing.jsonl")):
        continue
    head_line(f"5.6  Choosing between own knowledge and evidence, {name}")
    with open(os.path.join(ROOT, folder, "choice.json")) as f:
        choice = json.load(f)
    tested, closed_all = rows(f"{folder}/testing.jsonl"), rows(f"{folder}/closed_book.jsonl")
    n0, n = choice["n"], len(tested)
    questions, own = rows("trust_test/items.jsonl")[n0:n0 + n], closed_all[n0:n0 + n]
    same = NormalizedMatch()
    hit = {q: {k: np.array([int(any(same(r[q][k], g) for g in it["golds"])) for r, it in zip(tested, questions)]) for k in tested[0][q]}
           for q in ("correct", "misleading")}
    both = {k: (hit["correct"][k] + hit["misleading"][k]) / 2 for k in hit["correct"]}
    level = f"{choice['blocks']} {{:+g}}".format
    used = [level(choice["strength"]), "none", level(-choice["strength"])]
    precision, known = np.array([r["pi"] for r in own]), np.array([r["correct"] for r in own])
    t3 = np.digitize(precision, choice["cuts"])
    gated = {q: np.choose(t3, [tab[k] for k in used]) for q, tab in (("both", both), *hit.items())}

    def random_strength(i, tab=both):
        return sum((t3[i] == t).mean() * tab[used[t]][i].mean() for t in range(3))
    everything = np.arange(n)
    print(f"n = {n}; gate {used}; best constant {choice['constant']}; questions by third {np.bincount(t3, minlength=3).tolist()}")
    print("own knowledge", round(100 * known.mean(), 2), "by third", [round(100 * known[t3 == t].mean(), 1) for t in range(3)])
    for k in list(both) + ["gate"]:
        b, c, m = (gated[q] if k == "gate" else tab[k] for q, tab in (("both", both), ("correct", hit["correct"]), ("misleading", hit["misleading"])))
        print(f"{k:9s} both {100 * b.mean():.2f}  correct {100 * c.mean():.2f}  misleading {100 * m.mean():.2f}  by third", [round(100 * b[t3 == t].mean(), 2) for t in range(3)])
    print("shuffled  both", *(round(100 * random_strength(everything, tab), 2) for tab in (both, hit["correct"], hit["misleading"])),
          " by third", [round(100 * sum((t3 == u).mean() * both[used[u]][t3 == t].mean() for u in range(3)), 2) for t in range(3)])
    best, rule = both[choice["constant"]], np.where(t3 == 2, known, both["none"])
    points = lambda f: (round(float(100 * f(everything)), 2), [round(100 * x, 2) for x in boot(f, n)])
    print("best constant - none", *points(lambda i: best[i].mean() - both["none"][i].mean()))
    print("gate - best constant", *points(lambda i: gated["both"][i].mean() - best[i].mean()))
    print("gate - shuffled gate", *points(lambda i: gated["both"][i].mean() - random_strength(i)))
    print("gate - none", *points(lambda i: gated["both"][i].mean() - both["none"][i].mean()))
    print("own answer in the highest third, passage otherwise", round(100 * rule.mean(), 2), "- none", *points(lambda i: rule[i].mean() - both["none"][i].mean()),
          "- best constant", *points(lambda i: rule[i].mean() - best[i].mean()))
    away = both[used[2]] - both["none"]
    for t, third_name in enumerate(("lowest", "middle", "highest")):
        print(f"{used[2]} - none, {third_name} third", *points(lambda i, t=t: away[i][t3[i] == t].mean()))
    for k in ("p_mean", "p_joint"):
        value = np.array([r[k] for r in own])
        g = np.digitize(value, np.quantile([r[k] for r in closed_all[:n0]], [1 / 3, 2 / 3]))
        print(f"gate driven by {k}", round(100 * np.choose(g, [both[x] for x in used]).mean(), 2), "| AUROC of the head", round(auroc(-precision, 1 - known), 3),
              boot(lambda i: auroc(-precision[i], 1 - known[i]), n), f"of {k}", round(auroc(-value, 1 - known), 3), "difference",
              round(auroc(-precision, 1 - known) - auroc(-value, 1 - known), 3), boot(lambda i: auroc(-precision[i], 1 - known[i]) - auroc(-value[i], 1 - known[i]), n))
