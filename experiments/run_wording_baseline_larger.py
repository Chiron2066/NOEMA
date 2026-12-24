"""The baselines of run_wording_baseline.py for the answers of the larger model (added after its results were known).

Predicts the wrong answers of the larger model from the question text alone, with the same features (the input embeddings
are those of the small model), the same questions and the same fitting procedure.

    python experiments/run_wording_baseline_larger.py            # a few minutes, no GPU

Writes control_wording/results_larger.json.
"""
import json
import os

from _shared import N_FIT, auroc, interval, path
from run_wording_baseline import choose_penalty, mean_input_embeddings, ridge

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer


def main():
    folder = next(f for f in ("larger_model_7b", "larger_model_3b") if os.path.exists(path(f, "ridge_head.npz")))
    questions, z = {}, np.load(path(folder, "ridge_head.npz"))
    states, right = {}, {}
    for name in ("triviaqa", "nq_open"):
        with open(path(folder, name + ".jsonl"), encoding="utf-8") as f:
            questions[name] = [json.loads(line)["question"] for line in f]
        with np.load(path(folder, f"arrays_{name}.npz")) as a:
            states[name], right[name] = a["H"].astype(np.float64), a["correct"].astype(int)
            if name == "triviaqa":
                SE = a["SE"].astype(np.float64)
    text = dict(fit=questions["triviaqa"][:N_FIT], triviaqa=questions["triviaqa"][N_FIT:], nq_open=questions["nq_open"])
    label = dict(fit=right["triviaqa"][:N_FIT], triviaqa=right["triviaqa"][N_FIT:], nq_open=right["nq_open"])
    head = {k: (h - z["mu"]) / z["sd"] @ z["w"] for k, h in (("triviaqa", states["triviaqa"][N_FIT:]), ("nq_open", states["nq_open"]))}

    words = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(text["fit"])
    chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True).fit(text["fit"])
    ngrams = {k: hstack([words.transform(qs), chars.transform(qs)]).tocsr() for k, qs in text.items()}
    embeddings = mean_input_embeddings(text)
    mu, sd = embeddings["fit"].mean(0), embeddings["fit"].std(0) + 1e-8
    embeddings = {k: (e - mu) / sd for k, e in embeddings.items()}
    K_ngram = {k: (x @ ngrams["fit"].T).toarray() for k, x in ngrams.items()}
    K_embed = {k: x @ embeddings["fit"].T for k, x in embeddings.items()}
    a, b = np.trace(K_ngram["fit"]) / N_FIT, np.trace(K_embed["fit"]) / N_FIT
    grid = [.03, .1, .3, 1, 3, 10, 30, 100, 300, 1000]
    features = {"n-grams": (K_ngram, grid), "input embeddings": (K_embed, [1e2, 1e3, 1e4, 1e5]),
                "both": ({k: K_ngram[k] / a + K_embed[k] / b for k in text}, grid[:-1])}
    targets = {"exp(-SE)": np.exp(-SE[:N_FIT]), "correctness": label["fit"].astype(float)}
    result = dict(model=folder, precision_head={k: auroc(s, label[k]) for k, s in head.items()}, baselines=[])
    for name, (K, penalties) in features.items():
        for target, y in targets.items():
            cv, lam = choose_penalty(K["fit"], y, label["fit"], penalties)
            alpha = ridge(K["fit"], y, lam)
            s = {k: K[k] @ alpha for k in head}
            row = dict(features=name, target=target, penalty=lam, cv_auroc=cv, **{k: auroc(s[k], label[k]) for k in head})
            row["head_advantage"] = {k: dict(difference=auroc(head[k], label[k]) - auroc(s[k], label[k]), ci=interval(
                lambda i, k=k: auroc(head[k][i], label[k][i]) - auroc(s[k][i], label[k][i]), len(label[k]))) for k in head}
            result["baselines"].append(row)
    with open(path("control_wording", "results_larger.json"), "w") as f:
        json.dump(result, f, indent=2)
    print("AUROC of the precision head:", {k: round(v, 3) for k, v in result["precision_head"].items()})
    for r in result["baselines"]:
        gap = "; ".join("{:+.3f} [{:.3f}, {:.3f}]".format(d["difference"], *d["ci"]) for d in r["head_advantage"].values())
        print(f"{r['features'] + ', ' + r['target']:32s} penalty {r['penalty']:<8g} CV {r['cv_auroc']:.3f}  TriviaQA {r['triviaqa']:.3f}  NQ-Open {r['nq_open']:.3f}   {gap}")


if __name__ == "__main__":
    main()
