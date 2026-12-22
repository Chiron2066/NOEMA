"""Does the precision head read more than the wording of the question?

Predicts wrong answers from the question text alone: word and character n-grams, the mean of the question's input
embeddings, or both. Fitting follows the precision head (ridge regression on the first 1,000 TriviaQA questions, penalty
chosen by 5-fold cross-validated AUROC). Evaluation uses the other 1,000 TriviaQA questions, NQ-Open, and the 800
retrieval questions, against the stored labels.

    python experiments/run_wording_baseline.py            # a few minutes, no GPU

Writes control_wording/results.json.
"""
import json
import os

from _shared import MODEL, N_FIT, auroc, detection_items, interval, path, retrieval_items, stored_arrays

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer


def mean_input_embeddings(question_sets):
    """Mean input embedding of each question's tokens, read directly from the weights file."""
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(hf_hub_download(MODEL, "tokenizer.json"))
    weights = hf_hub_download(MODEL, "model.safetensors")
    with open(weights, "rb") as f:
        size = int.from_bytes(f.read(8), "little")
        info = json.loads(f.read(size))["model.embed_tokens.weight"]
    assert info["dtype"] == "BF16", info
    table = np.memmap(weights, "<u2", "r", offset=8 + size + info["data_offsets"][0], shape=tuple(info["shape"]))

    def mean(question):
        rows = table[tok.encode(" " + question, add_special_tokens=False).ids]
        return (rows.astype("<u4") << 16).view("<f4").mean(0)       # bfloat16 is the upper half of a float32
    return {name: np.array([mean(q) for q in qs], np.float64) for name, qs in question_sets.items()}


def ridge(K, y, lam):
    return np.linalg.solve(K + lam * np.eye(len(y)), y - y.mean())


def choose_penalty(K, y, correct, penalties):
    folds, best = np.array_split(np.arange(len(y)), 5), (-1.0, None)
    for lam in penalties:
        scores = []
        for f in folds:
            keep = np.setdiff1d(np.arange(len(y)), f)
            scores.append(auroc(K[np.ix_(f, keep)] @ ridge(K[np.ix_(keep, keep)], y[keep], lam), correct[f]))
        best = max(best, (float(np.mean(scores)), lam))
    return best


def main():
    H, SE, correct = stored_arrays("phase1_triviaqa_n2000")
    H_nq, _, correct_nq = stored_arrays("phase1_nq_open_n500")
    with open(path("phase2c_adaptive_n800", "items.jsonl")) as f:
        items = [json.loads(line) for line in f]
    trivia = [q for q, _ in detection_items("triviaqa")]
    text = dict(fit=trivia[:N_FIT], triviaqa=trivia[N_FIT:], nq_open=[q for q, _ in detection_items("nq_open")],
                retrieval=[q for q, _ in retrieval_items()])
    label = dict(fit=correct[:N_FIT], triviaqa=correct[N_FIT:], nq_open=correct_nq,
                 retrieval=np.array([r["closed_correct"] for r in items]))
    unseen = np.array([q not in set(text["fit"]) for q in text["retrieval"]])
    print(f"{(~unseen).sum()} of the {len(unseen)} retrieval questions were also used to fit the head")

    z = np.load(path("phase1_triviaqa_n2000", "ridge_head.npz"))
    head = dict(triviaqa=(H[N_FIT:] - z["mu"]) / z["sd"] @ z["w"], nq_open=(H_nq - z["mu"]) / z["sd"] @ z["w"],
                retrieval=np.array([r["pi"] for r in items]))

    # Each kind of feature as a matrix of similarities to the 1,000 fitting questions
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
    targets = {"exp(-SE)": np.exp(-SE[:N_FIT]), "correctness": correct[:N_FIT].astype(float)}

    result = dict(precision_head={k: auroc(s, label[k]) for k, s in head.items()}, baselines=[])
    result["precision_head"]["retrieval_unseen"] = auroc(head["retrieval"][unseen], label["retrieval"][unseen])
    for name, (K, penalties) in features.items():
        for target, y in targets.items():
            cv, lam = choose_penalty(K["fit"], y, label["fit"], penalties)
            alpha = ridge(K["fit"], y, lam)
            s = {k: K[k] @ alpha for k in head}
            row = dict(features=name, target=target, penalty=lam, cv_auroc=cv, **{k: auroc(s[k], label[k]) for k in head})
            row["retrieval_unseen"] = auroc(s["retrieval"][unseen], label["retrieval"][unseen])
            row["head_advantage"] = {k: dict(difference=auroc(head[k], label[k]) - auroc(s[k], label[k]), ci=interval(
                lambda i: auroc(head[k][i], label[k][i]) - auroc(s[k][i], label[k][i]), len(label[k])))
                for k in ("triviaqa", "nq_open")}
            result["baselines"].append(row)
    os.makedirs(path("control_wording"), exist_ok=True)
    with open(path("control_wording", "results.json"), "w") as f:
        json.dump(result, f, indent=2)

    print("AUROC of the precision head:", {k: round(v, 3) for k, v in result["precision_head"].items()})
    print(f"{'wording baseline':32s}{'CV':>7s}{'TriviaQA':>10s}{'NQ-Open':>9s}{'retrieval':>11s}   head minus baseline (TriviaQA; NQ-Open)")
    for r in result["baselines"]:
        gap = "; ".join("{:+.3f} [{:.3f}, {:.3f}]".format(d["difference"], *d["ci"]) for d in r["head_advantage"].values())
        print(f"{r['features'] + ', ' + r['target']:32s}{r['cv_auroc']:7.3f}{r['triviaqa']:10.3f}{r['nq_open']:9.3f}{r['retrieval']:11.3f}   {gap}")


if __name__ == "__main__":
    main()
