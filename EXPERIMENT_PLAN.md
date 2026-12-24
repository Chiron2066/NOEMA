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

The secondary results are in `RESULTS.md`. The outcomes of experiments 4 and 5 are at the end of this file.

## Experiment 4 in detail (added on 2026-12-23, before it was run)

`python experiments/run_larger_model.py` replaces the command given in section 4. It repeats detection, retrieval and the
attention gate on one larger model, with the questions, prompts and scoring of the main experiments.

Fixed in advance, and not tuned on the larger model:

- **Model.** Qwen2.5-7B-Instruct if the machine has at least 32 GB of memory, otherwise Qwen2.5-3B-Instruct. The size
  depends on the machine, not on any result, and the outcome is reported whatever it is.
- **Precision.** bfloat16, the format the weights are published in. The main experiments used 32 bits.
- **Position.** Same relative depth as before: hidden-state index 23 of 28 (30 of 36 for 3B), attention bias in blocks 16 to
  27 of 28 (21 to 35 of 36). Same strength, 2.
- **Head.** Same recipe, fitted on this model's own states and entropies for the first 1,000 TriviaQA questions. The grid of
  penalties gets one more value, 10^6, because the hidden state is wider.
- **Generation.** As before the model's own settings stay in force. They can differ from those of the small model (repetition
  penalty) and are saved in `settings.json`.

Primary comparisons, one per claim:

**(a) Detection (H2):** AUROC of the head against semantic entropy, 1,000 TriviaQA test questions. The criterion is the one of
the main experiment, at least 90% of the AUROC of semantic entropy.

| Result | What the paper will say |
|---|---|
| at least 90% | The detection result holds in a larger model of the same family. The difference is given with its interval. |
| below 90% | It does not carry over at this size. The abstract will say so. |

**(b) Retrieval (H1):** accuracy when evidence is retrieved for the half of 800 questions with the lowest precision, against a
random half, 95% bootstrap interval.

| 95% interval of the difference | What the paper will say |
|---|---|
| above 0 | Choosing when to retrieve works in the larger model too. |
| includes 0 or below | No gain could be shown at this size. |

**(c) Attention (headroom hypothesis):** accuracy with correct evidence, no bias against the scaled bias, 1,000 SQuAD
questions, exact McNemar test, two-sided 5% level. The hypothesis predicts a gain in larger models. The questions are those
of experiment 3.

| Result | What the paper will say |
|---|---|
| scaled better than none and than constant, both p < 0.05 | Supports the headroom hypothesis, and scaling by precision matters. |
| scaled better than none, not better than constant | A gain appears at this size, but it comes from the bias, not from precision. |
| no significant difference from none | No support for the headroom hypothesis at this size. |
| scaled worse than none, p < 0.05 | The bias costs accuracy at this size. |

Secondary: the head against the probability of the answer, on both question sets; transfer to NQ-Open, ranking and
calibration; the readout at every hidden state, which will not be used to replace the fixed position; retrieval chosen by
answer probability; 500 questions with a substituted answer under the three biases. Preference tuning is not repeated.

## Changes to experiment 4 (2026-12-23, after a speed trial on 20 questions per part, before the full run)

The machine has enough memory for Qwen2.5-7B-Instruct. Because of a deadline, part (c), the attention gate on SQuAD, is not
run on it, so the headroom hypothesis stays untested. Its place is taken by experiment 5. Parts (a) and (b) are unchanged.

## Experiment 5: does precision help the model judge whom to trust? (added on 2026-12-23, before it was run)

`python experiments/run_trust_test.py`, on the small model and then on the larger one.

**Why.** Experiment 3 showed that precision adds nothing to a push toward the evidence. But it measured how often the model
follows a passage, not whether following it is right, and it used questions about specific passages. The theory is about
the choice between prior knowledge and evidence. That choice matters when the evidence is sometimes wrong. This experiment
was designed after the result of experiment 3 was known. That result stays in the paper whatever happens here, and there
will be no further variant.

**Questions.** 1,150 TriviaQA questions that occur in no earlier experiment, each with a passage of about 1,000 characters
that contains the answer, and with the same passage in which every form of the answer is replaced by a wrong answer of the
same kind. The small model writes the wrong answers. The prompt does not say that a passage can be wrong. Both models get
the same questions and passages.

**Conditions.** A bias added to the attention to the passage, which may now be negative. *Constant:* the same for all
questions. *Gate:* +s for questions in the lowest third of precision, 0 in the middle third, -s in the highest third.
*Shuffled gate:* the same strengths assigned at random, computed exactly as an average.

**Choice.** 150 questions choose, by accuracy, the gate (s = 2, 4 or 8; blocks 16 to 27 or all blocks), the best constant
(the same strengths with either sign, or none), and the limits of the thirds. The other 1,000 questions are used once. This is done
separately for each model.

**Primary comparisons**, for each model: accuracy over both passages, on the 1,000 test questions, gate minus best constant
and gate minus shuffled gate, 95% bootstrap intervals over questions.

| Result | What the paper will say |
|---|---|
| both intervals above 0 | Precision helps the model decide between its own knowledge and the evidence, beyond what any constant bias does. |
| only the comparison with the shuffled gate above 0 | Precision carries useful information for this choice, but a constant bias does as well, so the gate is of no practical use here. |
| otherwise | Precision-weighted attention does not help here either. Together with experiment 3 this speaks against attention as the place to use the signal. |

Secondary: the gate against no bias; the same gate driven by the probability of the model's own answer; a rule without any
change of attention, which keeps the model's own answer in the highest third and uses the passage otherwise; both kinds of
passage separately; results by third of precision. If the time on the larger model runs out, its first questions in the fixed
order are analyzed.

## Order and time

`python experiments/run_everything.py` runs experiment 5 on the small model, experiment 4, and experiment 5 on the larger
model, and stops on 2026-12-24 at 08:30.

## Outcome of experiment 5, small model (added on 2026-12-23, after the run; nothing above was changed)

Chosen on 150 questions: gate with s = 2 in blocks 16 to 27, best constant -2 in the same blocks.

- Gate minus best constant: -0.1 points [-1.5, 1.3].
- Gate minus shuffled gate: +2.5 points [1.5, 3.5].

This is the second row of the table: precision carries useful information for this choice, but a constant bias does as well, so
the gate is of no practical use here. The secondary results are in `RESULTS.md`.

## Outcome of experiment 4 (added on 2026-12-24, after the run; nothing above was changed)

Qwen2.5-7B-Instruct, bfloat16, parts (a) and (b).

- (a) The AUROC of the head is 0.839 [0.814, 0.862], that of semantic entropy 0.853 [0.828, 0.876]: 98%, difference −0.014
  [−0.041, 0.012]. This is the first row of the table: the detection result holds in a larger model of the same family.
- (b) Head-chosen half minus random half: +3.0 points [0.9, 5.1]. This is the first row of the table: choosing when to retrieve
  works in the larger model too. Two secondary results limit it. Retrieving for every question lowers accuracy (61.6% against
  65.4% without evidence), and the probability of a first answer chooses better than the head, by 4.4 [1.9, 6.5] and 5.1 points
  [2.9, 7.5].

Added after these results were known: the baselines that see only the wording of the question, for the answers of the larger
model (`experiments/run_wording_baseline_larger.py`).

## Outcome of experiment 5, larger model (added on 2026-12-24, after the run; nothing above was changed)

The time ran out after 191 of the 1,000 test questions, the first ones in the fixed order. Chosen on 150 questions: gate with
s = 4 in blocks 16 to 27, best constant -4 in all blocks.

- Gate minus best constant: -9.7 points [-14.7, -4.7].
- Gate minus shuffled gate: +0.2 points [-2.4, 2.7].

This is the third row of the table: precision-weighted attention does not help here either. Together with experiment 3 this speaks
against attention as the place to use the signal.
