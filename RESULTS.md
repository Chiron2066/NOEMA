# Results by run

All runs use Qwen2.5-1.5B-Instruct. The precision head is the ridge readout saved in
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

## Actions (H1)

| Run | Folder | Result |
|---|---|---|
| Abstention, answer if the estimate is at least 0.55 | `phase1_triviaqa_n2000` | 309 of 1,000 questions answered, 75% correct (41% when all are answered) |
| Abstention, 5% target risk set on the test half | same | 55 answered, 2 wrong; 87% of the correct answers are withheld too |
| Adaptive retrieval, half of the questions | `phase2c_adaptive_n800` | 64.9% correct, against 57.8% for a random half: +7.1 points [5.2, 8.9]; +6.5 [4.5, 8.3] without the 75 questions used to fit the head |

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

## Preference tuning (H3)

| Run | Folder | Steps | ECE of answer probabilities | Reward accuracy |
|---|---|---|---|---|
| Pilot, standard DPO | `phase3_standard` | 600 | 0.333 → 0.388 | 0.62 |
| Pilot, mild cyclic schedule | `phase3_annealed` | 600 | 0.333 → 0.390 | 0.63 |
| Main, standard DPO | `phase3_standard_strong_s0` | 2,400 | 0.333 → 0.426 | 0.62 |
| Main, strong cyclic schedule | `phase3_annealed_strong_s0` | 2,400 | 0.333 → 0.523 | 0.56 |

One seed per arm; 100 questions and 100 preference pairs per evaluation. These runs measure the probability of the answers,
not the precision head.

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
