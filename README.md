# NOEMA: testing precision-weighting in small language models

Code, results and analysis for the paper *The Knowing Signal: Testing Precision-Weighting for Hallucination Control in
Small Language Models*. The main experiments use Qwen2.5-1.5B-Instruct. Three of them are repeated with Qwen2.5-7B-Instruct.

The question is whether the model holds a usable estimate of the reliability of its own knowledge. A **precision head**, a
ridge regression on one hidden state, predicts from a single forward pass whether the model will answer a question
correctly. It is trained on semantic entropy (Farquhar et al., 2024). We then use it to decide when to abstain and when to
retrieve evidence, use it to bias attention toward evidence, and test whether it survives preference tuning.

| Hypothesis | Result | Paper |
|---|---|---|
| **H2** One forward pass can replace ten sampled answers | Supported on TriviaQA (AUROC 0.819, semantic entropy 0.820) and, without retraining, on NQ-Open (0.762, 0.762). Calibration does not transfer. The head is better than the wording of the question and the mean token probability of the answer, and at least as good as its joint probability. In the 7B model the head reaches 98% of the AUROC of semantic entropy (0.839, 0.853). | 5.1 to 5.3, 5.8 |
| **H1** Using the estimate reduces confident errors | Supported for abstention and retrieval. Attention gating changes which source the model follows, but a constant bias does the same, and accuracy does not significantly improve. When passages can be misleading, the estimate predicts for which questions it pays to turn away from them, but a gate based on it is no better than the best constant bias. In the 7B model retrieval by the estimate still beats a random choice, but the probability of the answer is the better guide, and the attention gate is worse than the best constant bias. | 5.4 to 5.6, 5.8 |
| **H3** A cyclic training schedule preserves calibration during DPO | Not supported at either strength tested. After standard DPO the precision head shows no clear loss (0.819 to 0.806), while the answer probabilities get worse (0.765 to 0.650). | 5.7 |

[`RESULTS.md`](RESULTS.md) lists every run with its folder and numbers. [`EXPERIMENT_PLAN.md`](EXPERIMENT_PLAN.md) is the
plan of the control experiments, fixed before all but the first were run, with their outcomes added.

## Reproduce the numbers and figures

No model or GPU is needed: the hidden states, answers and labels are in this repository.

```bash
pip install numpy scipy scikit-learn matplotlib
python analysis/recompute_numbers.py        # the numbers in the paper, by section
python analysis/make_figures.py             # the figures, into analysis/figures/
```

## Run the experiments

```bash
pip install -r requirements.txt
```

| Experiment | Command | Output |
|---|---|---|
| Detection (H2) | `python experiments/run_phase1.py --dataset triviaqa --n 2000 --out phase1_triviaqa_n2000` | `arrays.npz`, `ridge_head.npz` |
| Detection on NQ-Open, SimpleQA | same with `--dataset nq_open` or `simpleqa`, `--n 500` | `phase1_nq_open_n500`, `phase1_simpleqa_n500` |
| Layer profile | `python experiments/run_layer_sweep.py` | `layer_sweep/` |
| Adaptive retrieval (H1) | `python experiments/run_phase2c_adaptive.py --n 800` | `phase2c_adaptive_n800/` |
| Attention gate (H1) | `python experiments/run_phase2.py --n 500 --gamma 2 --distractors 2` | `phase2_squad_n500_g2_d2/` |
| Long context; evidence-targeted gate | `run_phase2b_lostmiddle.py --n 200`; `run_phase2d_evidence.py --n 400` | `phase2b_…`, `phase2d_…` |
| Preference tuning (H3) | `python experiments/run_phase3.py --arm standard --strong --steps 2400 --cycle 400`, then `--arm annealed` | `phase3_*_strong_s0/` |
| Control: question wording | `python experiments/run_wording_baseline.py` | `control_wording/` |
| The same for the answers of the larger model | `python experiments/run_wording_baseline_larger.py` | `control_wording/results_larger.json` |
| Control: head after tuning, answer probability | `python experiments/run_signal_after_tuning.py` | `control_tuning/` |
| Control: constant attention bias | `python experiments/run_attention_controls.py` | `control_attention/` |
| Whom to trust: precision against constant biases | `python experiments/run_trust_test.py`, then with `--model Qwen/Qwen2.5-7B-Instruct` | `trust_test/`, `trust_test_7b/` |
| Larger model (3B or 7B, by memory) | `python experiments/run_larger_model.py` | `larger_model_7b/` or `larger_model_3b/` |

The scripts resume where they stopped. The stored runs used 32-bit precision on Apple silicon (MPS), except those of the
larger model (bfloat16). In 16-bit some greedy answers change. The models' own generation settings (top-k 20, repetition
penalty 1.1, or 1.05 for the larger model) stay in force everywhere. The two
adapters that `run_signal_after_tuning.py` reads are not in the repository because of their size.

## Layout

```
noema/         semantic entropy, precision head, policy gate, attention gate, annealing schedule, metrics
experiments/   one script per experiment
analysis/      recompute the paper's numbers, draw its figures, build the anonymous supplement
tests/         python tests/test_pipeline.py && python tests/test_controls.py
```

## License

MIT, see `LICENSE`.
