"""Draw the paper's three figures from the released result files.

    python analysis/make_figures.py            # or: python make_figures.py /path/to/NOEMA

Writes figures/*.pdf next to this script.
"""
import json
import os
import subprocess
import sys

import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager

ROOT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else ".")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "figures")
sys.path.insert(0, ROOT)
from noema.precision_head import RidgePrecisionHead  # noqa: E402


def paper_font():
    """Latin Modern Sans, the heading font of the TMLR template, if a TeX installation provides it."""
    try:
        for name in ("lmsans8-regular.otf", "lmsans8-oblique.otf"):
            path = subprocess.run(["kpsewhich", name], capture_output=True, text=True).stdout.strip()
            font_manager.fontManager.addfont(path)
        return font_manager.FontProperties(fname=path).get_name()
    except (OSError, ValueError, RuntimeError):
        return "DejaVu Sans"


FONT = paper_font()
BLUE, ORANGE = "#257de0", "#f47230"
INK, MUTED, GRID, BAND = "#191919", "#666666", "#e3e3e3", "#eeeeee"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": [FONT, "DejaVu Sans"], "axes.unicode_minus": False,
    "mathtext.fontset": "custom", "mathtext.rm": FONT, "mathtext.it": FONT + ":italic",
    "font.size": 8.5, "axes.labelsize": 8.5, "axes.titlesize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.edgecolor": "#b5b5b5", "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "lines.linewidth": 1.4, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
    "legend.frameon": False, "legend.fontsize": 8, "pdf.fonttype": 3,
})
REF = dict(color=MUTED, lw=1.0, ls=(0, (5, 3)))


def rows(path):
    with open(os.path.join(ROOT, path)) as f:
        return [json.loads(line) for line in f]


def layer_profile():
    d = json.load(open(os.path.join(ROOT, "layer_sweep/layer_sweep.json")))["per_layer"]
    x = np.arange(len(d))
    y = np.array([d[str(i)]["auroc"] for i in x])
    lo, hi = np.array([d[str(i)]["ci"] for i in x]).T
    wording = max(r["triviaqa"] for r in json.load(open(os.path.join(ROOT, "control_wording/results.json")))["baselines"])
    fig, ax = plt.subplots(figsize=(5.6, 2.45))
    ax.axhline(0.820, **REF)
    ax.text(0.2, 0.826, "semantic entropy, 10 samples (0.820)", color=MUTED, fontsize=8, va="bottom")
    ax.axhline(wording, color=MUTED, lw=1.0, ls=(0, (1, 2)))
    ax.text(3.0, wording - 0.013, f"wording of the question only, best of six baselines ({wording:.3f})", color=MUTED, fontsize=8, va="top")
    ax.fill_between(x[1:], lo[1:], hi[1:], color=BLUE, alpha=0.13, lw=0)
    ax.plot(x, y, color=BLUE, marker="o", ms=3.6, mec="white", mew=0.6)
    ax.annotate("input embedding of the last\nprompt token: identical for\nevery question", (0, 0.5), (1.7, 0.545),
                color=MUTED, fontsize=8, va="center", arrowprops=dict(arrowstyle="-", color="#b5b5b5", lw=0.6, shrinkB=4))
    ax.annotate("index 23, used in all\nother experiments (0.819)", (23, y[23]), (20.6, 0.632), color=MUTED, fontsize=8, va="center",
                arrowprops=dict(arrowstyle="-", color="#b5b5b5", lw=0.6, shrinkB=4))
    ax.set(xlabel="hidden-state index (0 = input embedding, 28 = output of the last block)", ylabel="AUROC, test half",
           xlim=(-0.6, 28.6), ylim=(0.46, 0.88))
    ax.set_xticks(range(0, 29, 4))
    ax.grid(axis="x", visible=False)
    fig.tight_layout(pad=0.6)
    fig.savefig(os.path.join(OUT, "layer_profile.pdf"))


def actions():
    z = np.load(os.path.join(ROOT, "phase1_triviaqa_n2000/arrays.npz"))
    H, SE, C = z["H"].astype(float), z["SE"].astype(float), z["correct"].astype(int)
    pi = RidgePrecisionHead(1e4).fit(H[:1000], SE[:1000], correct=C[:1000]).predict(H[1000:])
    se, c = SE[1000:], C[1000:]
    cov = np.arange(1, 1001) / 1000

    def risk(conf):
        rng, out = np.random.default_rng(0), []
        for _ in range(200):                               # ties in the score are broken at random and averaged
            o = np.lexsort((rng.random(1000), -conf))
            out.append(np.cumsum(1 - c[o]) / np.arange(1, 1001))
        return np.mean(out, 0)

    fig, (a, b) = plt.subplots(1, 2, figsize=(6.5, 2.5))
    k = 19                                                 # below 20 answered questions the ratio is mostly noise
    r = risk(pi)
    a.axhline(0.591, **REF)
    a.text(0.0, 0.602, "answering every question (0.591)", color=MUTED, fontsize=8, va="bottom")
    a.plot(cov[k:], risk(-se)[k:], color=ORANGE, label="semantic entropy, 10 samples")
    a.plot(cov[k:], r[k:], color=BLUE, label="precision head, 1 pass")
    n = int((pi >= 0.55).sum())
    a.plot(cov[n - 1], r[n - 1], "o", ms=5.5, color=BLUE, mec="white", mew=1)
    a.annotate(r"$\hat\pi \geq 0.55$: 31% answered," + "\n25% of those wrong", (cov[n - 1], r[n - 1]), (0.46, 0.225), color=MUTED, fontsize=8,
               va="center", arrowprops=dict(arrowstyle="-", color="#b5b5b5", lw=0.6, shrinkB=4))
    a.set(xlabel="coverage (share of questions answered)", ylabel="selective risk (error rate)", xlim=(-0.02, 1.02), ylim=(0, 0.72))
    a.set_title("(a) Abstention", loc="left")
    a.legend(loc="lower right", bbox_to_anchor=(1.02, -0.03), handlelength=1.4, borderaxespad=0.2)

    d = rows("phase2c_adaptive_n800/items.jsonl")
    p, cb, ob = (np.array([x[key] for x in d]) for key in ("pi", "closed_correct", "open_correct"))
    o = np.argsort(p, kind="stable")
    acc = np.concatenate([[cb.mean()], [(ob[o[:m]].sum() + cb[o[m:]].sum()) / len(p) for m in range(1, len(p) + 1)]])
    x = np.arange(len(p) + 1) / len(p)
    b.axhline(0.744, **REF)
    b.text(0.0, 0.748, "best of the two answers per question (0.744)", color=MUTED, fontsize=8, va="bottom")
    b.plot([0, 1], [cb.mean(), ob.mean()], color=ORANGE, label="random questions (expected)")
    b.plot(x, acc, color=BLUE, label=r"questions with the lowest $\hat\pi$")
    b.plot(0.5, acc[400], "o", ms=5.5, color=BLUE, mec="white", mew=1)
    b.plot(0.5, (cb.mean() + ob.mean()) / 2, "o", ms=5.5, color=ORANGE, mec="white", mew=1)
    b.annotate("0.649", (0.5, acc[400]), (0.5, acc[400] + 0.014), ha="center", va="bottom", fontsize=8)
    b.annotate("0.578", (0.5, 0.578), (0.525, 0.566), ha="left", va="top", fontsize=8)
    b.set(xlabel="retrieval budget (share of questions with retrieval)", ylabel="accuracy", xlim=(-0.02, 1.02), ylim=(0.45, 0.785))
    b.set_title("(b) Adaptive retrieval", loc="left")
    b.legend(loc="lower right", bbox_to_anchor=(1.02, -0.03), handlelength=1.4, borderaxespad=0.2, title="retrieve for", title_fontsize=8, alignment="left")
    for ax in (a, b):
        ax.grid(axis="x", visible=False)
    fig.tight_layout(pad=0.6, w_pad=1.8)
    fig.savefig(os.path.join(OUT, "actions.pdf"))


def preference_tuning():
    arms = [("standard DPO", "phase3_standard_strong_s0", BLUE, "o"), ("strong cyclic schedule", "phase3_annealed_strong_s0", ORANGE, "s")]
    panels = [("ece", "(a) ECE of answer probabilities"), ("reward", "(b) Implicit reward accuracy"),
              ("sem_div", "(c) Semantic diversity"), ("distinct2", "(d) Distinct-2")]
    fig, axes = plt.subplots(2, 2, figsize=(6.5, 3.7), sharex=True)
    for ax, (key, title) in zip(axes.ravel(), panels):
        for s in range(0, 2400, 400):
            ax.axvspan(s, s + 120, color=BAND, lw=0, zorder=0)
        for label, folder, color, mk in arms:
            h = json.load(open(os.path.join(ROOT, folder, "history.json")))["history"]
            h = [r for r in h if not (key == "reward" and r["step"] == 0)]     # undefined before training
            ax.plot([r["step"] for r in h], [r[key] for r in h], color=color, marker=mk, ms=3.2, mec="white", mew=0.5, label=label)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
        ax.set_xlim(-40, 2440)
    axes[0, 0].set_ylim(0.3, 0.66)
    axes[0, 1].set_ylim(0.5, 0.7)
    axes[1, 0].set_ylim(0.4, 0.86)
    axes[1, 1].set_ylim(0.28, 0.82)
    for ax in axes[1]:
        ax.set_xlabel("training step")
        ax.set_xticks(range(0, 2401, 400))
    handles, labels = axes[0, 0].get_legend_handles_labels()
    handles.append(plt.Rectangle((0, 0), 1, 1, color=BAND, lw=0))
    labels.append("plasticity phase (cyclic schedule only)")
    fig.legend(handles, labels, loc="upper center", ncol=3, handlelength=1.6, columnspacing=1.6, bbox_to_anchor=(0.52, 1.0))
    fig.tight_layout(pad=0.6, h_pad=1.0, w_pad=1.6, rect=(0, 0, 1, 0.93))
    fig.savefig(os.path.join(OUT, "preference_tuning.pdf"))


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    layer_profile()
    actions()
    preference_tuning()
