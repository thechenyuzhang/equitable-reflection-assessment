# Whose reflection scores are furthest from human judgment?

**[AAAI 2026 · Artificial Intelligence for Social Impact](https://arxiv.org/abs/2511.11772)** · Chenyu Zhang and Xiaohang Luo

A student writes, “I understood the concept once I tried it at work.” The sentence is clear. It leaves the reader guessing which decision changed. How can an instructor give each learner a useful follow-up when a course has more reflections than time to review them?

We studied role-based feedback in a **12-session AI literacy program for adults**. The public scoring tables cover sessions **1, 6 and 12**. In session 12 the system had the smallest average error, yet its error for the three lower-scoring reflections averaged **0.92 points** against **0.36** for the other 25. That small group is where I would start a human review.

![Class 12 mean absolute error is 0.9167 for three lower-band observations and 0.3600 for 25 higher-band observations.](docs/project-overview.png)

**My role** · I am the [first and corresponding author](https://arxiv.org/pdf/2511.11772) of this work with Xiaohang Luo. I published the [feedback pipeline and evaluation scripts](https://github.com/thechenyuzhang/equitable-reflection-assessment/tree/096e7d54b97963816e56fc69c5ce4f6c66903a5a) so a reader can trace a score back to the rubric and check how our review process treats a draft.

## What the average hides

<details>
<summary>Compare three sessions, error bands and weighted agreement</summary>

The [aggregate check](analysis/check_metrics.py) lines up the same classes across two measures. Mean absolute error (MAE) tells us how far a score moved on a 0–3 rubric dimension. Quadratic weighted kappa (κ) accounts for chance agreement and gives greater weight to larger disagreements.

| Session | Overall MAE ↓ | Weighted κ ↑ | Lower band MAE (n) | Higher band MAE (n) |
|---|---:|---:|---:|---:|
| 1 | 0.4375 | 0.4635 | 0.6250 (2) | 0.4231 (26) |
| 6 | 0.5446 | 0.4631 | 0.9643 (7) | 0.4048 (21) |
| 12 | 0.4196 | 0.4494 | 0.9167 (3) | 0.3600 (25) |

[Absolute errors](analysis/mae_results.csv) · [Weighted agreement](analysis/qwk_results.csv) · [Errors by score band](analysis/fairness_disparity_results.csv)

The [band analysis](analysis/calculate_fairness_disparity.py) splits on the mean human rubric score at 1.5, placing scores at or below that value in the lower band. For session 12, weighting the two errors by 3 and 25 recovers the overall MAE of about 0.42. The same session has the **lowest κ**. The size of the mistakes and agreement relative to chance answer different questions.

</details>

Session 12 has the lowest overall mean absolute error and also the lowest agreement relative to chance. Across the three sessions, the lower-scoring groups consistently show larger errors. They contain only two to seven observations each, and the reference score also determines the band. This is a reason to inspect cases and quantify uncertainty before generalizing. The grouping says nothing by itself about demographic fairness.

## What a learner would receive

Our [feedback system](hybrid_feedback_system.py) separates judgment from coaching. In the invented example above, a useful reply might be “What decision did the concept help you make, and what happened next?”

| Role | Question it addresses |
|---|---|
| Evaluator | How much evidence is there for understanding, application, reflection and clarity? |
| Equity monitor | Does the draft make assumptions about the learner or their circumstances? |
| Metacognitive coach | What question would help the learner explain the reasoning behind a decision? |
| Aggregator | How can the observations fit in a short, supportive paragraph? |
| Optional Reflexion reviewer | Is the draft ready, or should a reviewer consider specific changes? |

In the current implementation, `generate_feedback_with_reflexion` returns the draft with a confidence flag and suggestions. It does **not** automatically apply the suggested changes. A parsing failure can also default to `CONFIDENT`. Inspect the reason before treating that field as evidence of review.

## How to evaluate the feedback itself

The [corrected usefulness summary](analysis/feedback_usefulness_results_corrected.csv) contains **252 ratings of 84 samples by three graders**. Ratings describe how reviewers perceived the feedback. To find out whether the prompt actually helped, I would collect each learner's next draft and have independent reviewers score the added evidence of application. Session 6 is a useful place to start. Its application MAE was 0.7857, twice the 0.3929 for clarity.

<details>
<summary>Check the three public summaries and trace the scoring method</summary>

Run from the repository root with Python 3. This reads only the two aggregate score files, verifies the class sets agree and prints the overall metrics. The band columns come from the separate disparity table.

```sh
python3 analysis/check_metrics.py
```

[Grading helpers](analysis/grading_helpers.py) combine the human scores by rubric dimension. The [MAE calculation](analysis/calculate_mae.py) pools absolute differences and the [kappa calculation](analysis/calculate_qwk.py) compares ordered categories. The reference is a combined human judgment. Comparing model performance with individual graders requires a matched human agreement baseline.

The [usefulness calculation](analysis/calculate_feedback_usefulness.py) evaluates feedback separately. Preserve the evaluation configuration when interpreting the tables. For example, the current aggregator prompt requests under 220 words, so a stricter research protocol needs a separate length check. Keep individual reflections and student identifiers private.

[Original scoring workflow (archive)](https://github.com/thechenyuzhang/equitable-reflection-assessment/blob/096e7d54b97963816e56fc69c5ce4f6c66903a5a/README.md)

</details>

## Citation

Chenyu Zhang and Xiaohang Luo. 2026. [Scaling Equitable Reflection Assessment in Education via Large Language Models and Role-Based Feedback Agents](https://ojs.aaai.org/index.php/AAAI/article/download/41311/45272). AAAI Conference on Artificial Intelligence.

[Chenyu Zhang](https://www.chenyuzhang.com/) · [More projects](https://www.chenyuzhang.com/#home)
