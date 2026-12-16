# How well does automated feedback match human assessments of student reflections?

A student writes, “I understood the concept once I tried it at work.” The sentence is clear, yet it gives little evidence about what the student actually did. A useful reviewer can acknowledge the clarity and ask for an example without treating these as the same skill.

This project studies feedback generation and rubric scoring across three classes. Its [feedback pipeline](hybrid_feedback_system.py) separates a first assessment from critical review and revision. The saved class summaries let a reader examine how closely the scores match human assessments.

**[Paper](https://arxiv.org/abs/2511.11772)** · Chenyu Zhang and Xiaohang Luo · AAAI 2026, Artificial Intelligence for Social Impact track

## Why separate the roles?

In a large course, the students who need another round of feedback may have the fewest opportunities to get it. The design distributes review across five roles, each with a different responsibility.

| Role | What it adds |
|---|---|
| Evaluator | Scores the response against a common rubric |
| Equity monitor | Flags language that might introduce bias or exclusion |
| Metacognitive coach | Proposes a question about the learner's reasoning |
| Aggregator | Combines the observations into a short learner-facing draft |
| Reflexion reviewer | Reconsiders the combined draft and revises it |

The code exposes both `generate_feedback` and `generate_feedback_with_reflexion`. When comparing results, record which path ran and whether revision changed the final comment. The paper describes the research design. Each file in the archive should be interpreted according to the specific procedure that produced it.

## What revision is meant to change

Here is an illustrative exchange, written for this guide rather than taken from a student record.

| Stage | Example |
|---|---|
| First assessment | “You connected the idea to work.” |
| Critique | “The response never identifies the decision or its outcome.” |
| Revision | “What decision did the concept help you make, and what happened next?” |

A score measures one part of that process. Whether the revised question prompts a more specific reflection would require observing the learner's next response.

## Read error and agreement together

| Class | Overall MAE | Overall quadratic weighted κ |
|---|---:|---:|
| class1 | 0.4375 | 0.4635 |
| class6 | 0.5446 | 0.4631 |
| class12 | 0.4196 | 0.4494 |

[Mean absolute error](analysis/mae_results.csv) describes the size of deviations in score units. [Weighted kappa](analysis/qwk_results.csv) accounts for chance agreement and the distance between ordered categories. The smallest overall error occurs in class12, where overall kappa is also the lowest. Picking a single metric would obscure that pattern.

The aggregate can hide variation within a class. In class6, real-world application has MAE 0.7857 while clarity and communication has MAE 0.3929. A useful follow-up would inspect how the rubric defines evidence of application before revising the entire feedback pipeline.

## Inspect the evidence

```sh
python3 analysis/check_metrics.py
```

The [check](analysis/check_metrics.py) confirms that both summaries cover the same three class identifiers. It reads aggregate tables only. The original [MAE](analysis/calculate_mae.py) and [kappa](analysis/calculate_qwk.py) scripts explain the calculations.

The [disparity analysis](analysis/calculate_fairness_disparity.py) addresses a separate question. Claims about equity require a defined comparison, group counts, uncertainty and a defensible reference. Three class averages alone cannot establish fairness or improvement in learning. Keep student writing private and use invented examples for documentation.

## Citation

Chenyu Zhang and Xiaohang Luo. 2026. [Scaling Equitable Reflection Assessment in Education via Large Language Models and Role-Based Feedback Agents](https://ojs.aaai.org/index.php/AAAI/article/download/41311/45272). AAAI Conference on Artificial Intelligence.

[Original scoring workflow (archive)](https://github.com/thechenyuzhang/equitable-reflection-assessment/blob/096e7d54b97963816e56fc69c5ce4f6c66903a5a/README.md)

[Chenyu Zhang](https://www.chenyuzhang.com/) · [More projects](https://www.chenyuzhang.com/#home)
