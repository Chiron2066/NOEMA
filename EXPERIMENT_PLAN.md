# Plan for the control experiments

Written on 2026-12-22, before experiments 2 and 3 were run. Commit this file before starting them, so that the history
shows the order.

The paper asks whether a model's estimate of its own reliability can be read (H2), used (H1), and preserved during
training (H3). These experiments add no new hypothesis. Each supplies a control that an existing claim needs. The
questions, the primary comparisons and the tests below stay fixed once the results are in. Anything added later will be
reported as exploratory.

## 1. Does the head read more than the wording of the question? (done)

`python experiments/run_wording_baseline.py`

Run on 2026-12-22, before this plan was written. Six baselines see only the question text (n-grams, input embeddings, or
both; two training targets). The penalty grid for the n-grams was widened once because the best value lay at its edge,
which did not change the conclusion.

Result: the baselines reach an AUROC of 0.671 to 0.708 on the TriviaQA test half and 0.559 to 0.578 on NQ-Open. The head
reaches 0.819 and 0.762. It is better than every baseline on both sets, and no 95% interval of a difference includes zero.

## 2. Does the head survive preference tuning, and does it beat the answer's own probability?

`python experiments/run_signal_after_tuning.py`: 1,000 TriviaQA test questions and 500 NQ-Open questions, answered by the
base model and by the two main tuned models.

Primary comparisons: AUROC for detecting wrong answers on the TriviaQA test half, 95% paired bootstrap interval.

**(a) Head minus answer probability, base model.** Answer probability is the geometric mean of the token probabilities of
the answer.

| 95% interval of the difference | What the paper will say |
|---|---|
| above 0 | The state before the answer says more about correctness than the probability of the answer does. |
| includes 0 | No clear difference. The advantage of the head is timing: it is available before an answer is generated. |
| below 0 | The answer's probability is the better detector, and the head is useful only before generation. The abstract and the conclusion will say so. |

**(b) Head after tuning minus head before**, for standard DPO and for the cyclic schedule.

| 95% interval of the difference | What the paper will say |
|---|---|
| below 0 | Preference tuning weakens the signal itself, by the measured amount. |
| includes 0 | No clear loss, and losses beyond the lower bound are unlikely, although the answer probabilities lose calibration. |
| above 0 | The signal becomes easier to read after tuning. |

Secondary: the same comparisons on NQ-Open; a head refitted on each tuned model, which separates "lost" from "moved";
ECE of the head and of the answer probabilities, now on 1,000 questions per model instead of 100; both signals combined;
retrieval for half of the questions chosen by answer probability instead of by the head.

## 3. Is it the precision, or any bias toward the evidence?

`python experiments/run_attention_controls.py`: 1,000 SQuAD questions that were not in the main attention run, conflict
condition, four attention biases with the same average strength (none, scaled by 1 - precision, constant, inverted). Of
these questions, 176 also occur, with other passages, in the run restricted to low precision.

Primary comparison: share of answers that follow the substituted answer, scaled against constant bias, exact McNemar test,
two-sided 5% level. If scaling adds 3 points, 1,000 questions detect it with a probability of 0.83 to 0.97, depending on
how many answers change (0.52 to 0.74 with 500 questions).

| Result | What the paper will say |
|---|---|
| scaled higher, p < 0.05 | Scaling by precision adds to the effect of the bias on which source the model follows. |
| no significant difference | A constant bias does as well, so the attention result is not evidence for precision-weighting. The abstract will say so. |
| constant higher, p < 0.05 | As above, and scaling by precision makes the bias less effective. |

Secondary: scaled against no bias, which repeats the main result of the paper on new questions; the inverted bias; all
arms by third of precision.

## 4. A larger model (only after 2 and 3)

`python experiments/run_phase1.py --model Qwen/Qwen2.5-7B-Instruct ...` repeats the detection experiment. The attention
experiments follow if detection holds. This tests the headroom hypothesis, which predicts that attention gating starts to
improve accuracy where a model misjudges its sources more often. No further runs of the cyclic schedule are planned.

## Outcomes (added on 2026-12-23, after the runs; nothing above was changed)

**2 (a) Head minus answer probability, base model:** +0.054 [0.019, 0.089] (0.819 against 0.765). The interval is above 0.
Exploratory: against the joint probability of the answer (0.790), which the plan did not name, the difference is +0.029
[−0.004, 0.061]. The paper therefore claims less than the table above would allow: the main advantage of the head in the base
model is that it is available before an answer is generated.

**2 (b) Head after tuning minus head before:** −0.013 [−0.030, 0.004] after standard DPO and −0.017 [−0.043, 0.008] after the
cyclic schedule. Both intervals include 0: no clear loss. The answer probabilities lose calibration and discrimination.

**3 Scaled against constant bias:** 35.4% against 35.4%, difference 0.0 points [−1.1, 1.2], 18 questions each way, p = 1. A
constant bias does as well, so the attention result is not evidence for precision-weighting. The abstract says so.

The secondary results are in `RESULTS.md`. Experiment 4 has not been run.
