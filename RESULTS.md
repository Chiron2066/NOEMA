# Results by run

All runs except those in the section on the larger model use Qwen2.5-1.5B-Instruct. The precision head is the ridge readout saved in
`phase1_triviaqa_n2000/ridge_head.npz` unless stated otherwise. Brackets are 95% bootstrap intervals, and *p* is from an
exact McNemar test. `python analysis/recompute_numbers.py` recomputes the values from the stored files.

## Detection (H2)

| Run | Folder | n | Semantic entropy, AUROC | Precision head, AUROC | Head, ECE |
|---|---|---|---|---|---|
| TriviaQA, test half | `phase1_triviaqa_n2000` | 1,000 | 0.820 [0.794, 0.847] | 0.819 [0.793, 0.844] | 0.031 |
| NQ-Open, head not refitted | `phase1_nq_open_n500` | 500 | 0.762 [0.710, 0.813] | 0.762 [0.713, 0.807] | 0.167 |
| SimpleQA, head not refitted | `phase1_simpleqa_n500` | 500 | 0.714 [0.551, 0.861] | 0.587 [0.433, 0.764] | 0.241 |
| Pilot, MLP head | `phase1_triviaqa_n100` | 50 | 0.811 | 0.745 | 0.219 |

SimpleQA is inconclusive: the model answers 15 of 500 questions correctly. The `results.json` files in the four folders
belong to an earlier MLP head (AUROC 0.722 on TriviaQA). The ridge head is in `analysis_ridge.json` and `analysis_ood.json`.

Layer profile (`layer_sweep`): the test AUROC is 0.686 after the first block, 0.809 at hidden-state index 16, and 0.814 to
0.822 at indices 21 to 25. Index 0 gives 0.500 by construction, because the last prompt token is the same for every
question.

Question wording (`control_wording`): six baselines that see only the question text reach 0.671 to 0.708 on TriviaQA and
0.559 to 0.578 on NQ-Open. The head is better than each of them on both sets.

Probability of the answer (`control_tuning/base`): on TriviaQA the geometric mean of the token probabilities reaches 0.765
and the joint probability 0.790. The head is better than the first by 0.054 [0.019, 0.089]. Its advantage over the second,
0.029 [−0.004, 0.061], is not significant. On NQ-Open both probabilities reach 0.742, and the head is not significantly
better than either. Averaging the ranks of the head and the mean token probability gives 0.843 and 0.812, better than the
head alone. Unlike the probabilities, the head needs no generated answer.

## Actions (H1)

| Run | Folder | Result |
|---|---|---|
| Abstention, answer if the estimate is at least 0.55 | `phase1_triviaqa_n2000` | 309 of 1,000 questions answered, 75% correct (41% when all are answered) |
| Abstention, 5% target risk set on the test half | same | 55 answered, 2 wrong; 87% of the correct answers are withheld too |
| Adaptive retrieval, half of the questions | `phase2c_adaptive_n800` | 64.9% correct, against 57.8% for a random half: +7.1 points [5.2, 8.9]; +6.5 [4.5, 8.3] without the 75 questions used to fit the head |
| The same, questions chosen by answer probability | `control_tuning/base/retrieval.jsonl` | 62.3% (mean token probability) and 62.9% (joint). The head is better by 2.6 [0.2, 5.1] and 2.0 [−0.5, 4.1] points at this budget, but not at 70% (65.1, 65.5 and 66.1%) |

## Attention gate (H1)

| Run | Folder | n | Accuracy with correct evidence | Answers that follow a substituted answer |
|---|---|---|---|---|
| Pilot, γ = 4, one passage | `phase2_squad_n25` | 25 | 92.0 → 84.0% (*p* = 0.63) | 36.0 → 48.0% (*p* = 0.25) |
| Sweep, γ = 1 | `phase2_squad_n50_g1_d2` | 50 | 88.0 → 90.0% (*p* = 1) | 34.0 → 36.0% (*p* = 1) |
| Sweep, γ = 2 | `phase2_squad_n50_g2_d2` | 50 | 88.0 → 90.0% (*p* = 1) | 34.0 → 44.0% (*p* = 0.06) |
| Sweep, γ = 4 | `phase2_squad_n50_g4_d2` | 50 | 88.0 → 84.0% (*p* = 0.63) | 34.0 → 46.0% (*p* = 0.11) |
| **Main, γ = 2** | `phase2_squad_n500_g2_d2` | 500 | 82.0 → 83.6% (*p* = 0.24) | **30.2 → 36.4% (*p* < 0.0001)** |
| Low precision only | `phase2_squad_n1500_g2_d3_pi0.3` | 340 | 82.6 → 82.9% (*p* = 1) | 32.6 → 35.9% (*p* = 0.12) |
| Eight passages, gold in the middle | `phase2b_lostmiddle_n200_g2` | 43 | 81.4 → 74.4% (*p* = 0.25) | |
| Bias on the best passage only | `phase2d_evidence_n400_g2` | 400 | 80.8 → 82.3% (*p* = 0.39) | |

The low-precision run was stopped after screening 1,063 of 1,500 questions, the eight-passage run after 43 of 200.

Is it the precision, or any bias toward the evidence? (`control_attention`, 1,000 new questions, conflict condition, biases
of the same mean strength, 1.19)

| Bias | Answers that follow the substituted answer | Lowest, middle and highest third of the estimate |
|---|---|---|
| None | 29.1% | 31.8, 27.0, 28.4% |
| Scaled by 1 − estimate (the gate) | 35.4% | 34.2, 33.9, 38.0% |
| Constant | 35.4% | 33.3, 33.6, 39.2% |
| Inverted | 37.0% | 33.0, 34.2, 43.7% |

The effect of the gate replicates: +6.3 points [4.3, 8.4], *p* < 0.0001. The constant bias does as well: scaled minus
constant 0.0 points [−1.1, 1.2], 18 questions each way, *p* = 1. The attention effect is therefore not evidence for
precision-weighting.

## Own knowledge or evidence? (H1)

`trust_test`: 1,000 new TriviaQA questions, each asked once with a correct and once with a misleading passage. The bias may turn
attention away from the passage. The gate adds +2 in the lowest third of the estimate, 0 in the middle third and −2 in the
highest; strength, blocks, the best constant and the limits of the thirds were chosen on 150 other questions.

| Bias | Correct, both passages | Correct passage | Misleading passage | Lowest, middle and highest third |
|---|---|---|---|---|
| None | 52.4% | 80.7% | 24.1% | 40.5, 46.8, 68.3% |
| Constant, +2 | 49.9% | 81.3% | 18.5% | 40.8, 43.7, 63.7% |
| Constant, −2 (the best) | 55.2% | 75.2% | 35.1% | 37.8, 50.3, 75.4% |
| Gate | 55.1% | 80.5% | 29.6% | 40.8, 46.8, 75.4% |
| Shuffled gate | 52.6% | 78.9% | 26.2% | |

Gate minus best constant: −0.1 points [−1.5, 1.3]. Gate minus shuffled gate: 2.5 points [1.5, 3.5]. The estimate carries
useful information for the choice, but the gate has no practical advantage. Turning away from the passage (−2 against none)
changes accuracy by −2.7 [−5.2, −0.4], +3.6 [0.5, 6.5] and +7.1 points [4.3, 10.2] from the lowest to the highest third.
Keeping the model's own answer in the highest third, without any bias, gives 55.9%.

On these questions the AUROC of the head for the model's own answers is 0.822 [0.796, 0.846], against 0.774 for the mean token
probability and 0.766 for the joint probability (differences 0.048 [0.017, 0.080] and 0.056 [0.028, 0.084], not planned).

Confident errors (`analysis/confident_errors.csv`): of the 77 errors at an estimate of 0.55 or more on the TriviaQA test half, 47
name a wrong member of the right category, 12 mean the same as the reference, 6 are less specific, and 12 are of another kind.

## Preference tuning (H3)

| Run | Folder | Steps | ECE of answer probabilities | Reward accuracy |
|---|---|---|---|---|
| Pilot, standard DPO | `phase3_standard` | 600 | 0.333 → 0.388 | 0.62 |
| Pilot, mild cyclic schedule | `phase3_annealed` | 600 | 0.333 → 0.390 | 0.63 |
| Main, standard DPO | `phase3_standard_strong_s0` | 2,400 | 0.333 → 0.426 | 0.62 |
| Main, strong cyclic schedule | `phase3_annealed_strong_s0` | 2,400 | 0.333 → 0.523 | 0.56 |

One seed per arm; 100 questions and 100 preference pairs per evaluation. These runs measure the probability of the answers,
not the precision head.

The two main models after training, on the full question sets (`control_tuning`). "Frozen" is the head fitted to the base
model, "refitted" the same recipe on the tuned model.

| Questions | Model | Accuracy | Head, frozen / refitted, AUROC | Answer probability, mean / joint, AUROC | ECE of the head | ECE of the answer probability |
|---|---|---|---|---|---|---|
| TriviaQA, 1,000 | Base | 40.9% | 0.819 / 0.819 | 0.765 / 0.790 | 0.031 | 0.296 |
| | Standard DPO | 39.9% | 0.806 / 0.813 | 0.650 / 0.742 | 0.033 | 0.397 |
| | Strong cyclic schedule | 34.6% | 0.802 / 0.811 | 0.670 / 0.705 | 0.156 | 0.499 |
| NQ-Open, 500 | Base | 22.4% | 0.762 / 0.762 | 0.742 / 0.742 | 0.167 | 0.442 |
| | Standard DPO | 20.8% | 0.748 / 0.747 | 0.667 / 0.682 | 0.148 | 0.569 |
| | Strong cyclic schedule | 19.2% | 0.750 / 0.754 | 0.676 / 0.653 | 0.270 | 0.646 |

On TriviaQA the frozen head shows no clear loss: −0.013 [−0.030, 0.004] after standard DPO and −0.017 [−0.043, 0.008] after
the cyclic schedule. The mean token probability loses 0.115 [0.074, 0.156] and 0.095 [0.055, 0.135]. The ECE of the answer
probability is higher after the cyclic schedule than after standard DPO by 0.102 [0.078, 0.126].

## Larger model, Qwen2.5-7B-Instruct (H1, H2)

Its own head, fitted in the same way on its own states and entropies for the first 1,000 TriviaQA questions
(`larger_model_7b/ridge_head.npz`, hidden state 23 of 28). bfloat16. The hidden states of all layers are not in the repository
because of their size.

| Questions | n | Accuracy | Semantic entropy, AUROC | Precision head, AUROC | Answer probability, mean / joint, AUROC | Head, ECE |
|---|---|---|---|---|---|---|
| TriviaQA, test half | 1,000 | 58.0% | 0.853 [0.828, 0.876] | 0.839 [0.814, 0.862] | 0.821 / 0.820 | 0.030 |
| NQ-Open, head not refitted | 500 | 31.0% | 0.747 [0.701, 0.792] | 0.734 [0.688, 0.779] | 0.667 / 0.725 | 0.127 |

The head reaches 98% of the AUROC of semantic entropy on both sets (differences −0.014 [−0.041, 0.012] and −0.013
[−0.058, 0.032]). At an estimate of 0.55 or more, 584 of the 1,000 questions are answered, 79% of them correctly. Six baselines
that see only the wording (`control_wording/results_larger.json`, not planned) reach 0.634 to 0.686 and 0.509 to 0.554.

Retrieval (`larger_model_7b/retrieval.jsonl`, 800 questions): 65.4% correct without evidence, 61.6% with evidence for every
question. Evidence for half of the questions: 63.5% for a random half, 66.5% when the head chooses (+3.0 points [0.9, 5.1]), 70.9%
and 71.6% when the mean token probability or the joint probability of a first answer chooses. The head is worse than these two
by 4.4 [1.9, 6.5] and 5.1 [2.9, 7.5] points, and not significantly better than never retrieving (+1.1 [−2.0, 4.3]). Evidence turns
147 right answers into wrong ones and 117 wrong ones into right ones. In 94 of the 147, the model says that the context lacks
the answer.

Own knowledge or evidence (`trust_test_7b`): the time set in advance ended after 191 of the 1,000 test questions. Chosen on 150
questions: gate ±4 in blocks 16 to 27, best constant −4 in all blocks.

| Bias | Correct, both passages | Correct passage | Misleading passage | Lowest, middle and highest third |
|---|---|---|---|---|
| None | 53.9% | 82.7% | 25.1% | 46.0, 48.6, 70.0% |
| Constant, +4 | 50.3% | 80.1% | 20.4% | 40.5, 47.9, 64.5% |
| Constant, −4 | 56.5% | 72.8% | 40.3% | 44.4, 52.7, 75.5% |
| Constant, −4 in all blocks (the best) | 63.4% | 74.9% | 51.8% | 45.2, 65.1, 81.8% |
| Gate | 53.7% | 79.1% | 28.3% | 40.5, 48.6, 75.5% |
| Shuffled gate | 53.5% | 79.0% | 28.0% | 43.7, 49.6, 69.8% |

Gate minus best constant: −9.7 points [−14.7, −4.7]. Gate minus shuffled gate: 0.2 points [−2.4, 2.7]. The gate does not help.
Keeping the model's own answer in the highest third, without any bias, gives 58.4% (+4.5 [2.1, 7.1] against no bias). Without any
passage the model answers 58.6% correctly.

## Corrections

Earlier versions of this repository contained statements that the stored files do not support.

- The transferred ECE was given as 0.189 for NQ-Open and 0.016 for SimpleQA. Both were computed without the constant `ybar`
  of the head. The correct values are 0.167 and 0.241, so the head is overconfident on SimpleQA. `ridge_head.npz` now
  contains the constant, and loading a head without it raises an error.
- The chance result at the embedding layer does not show that the wording of a question is uninformative. The wording
  baseline now tests that directly.
- The 800 retrieval questions are not independent of the detection data: 149 of them occur in both, 75 in the half that was
  used to fit the head.
- The low-precision run holds 340 questions (not 218) and the eight-passage run 43 (not 42).
- The strong cyclic run did not end during a plasticity phase. Its last 280 steps were consolidation.
