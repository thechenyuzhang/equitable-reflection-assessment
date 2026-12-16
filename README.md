# Evaluating feedback on student reflections

An evaluator drafts feedback, critics review it and a rewriting stage revises it. The core research question is how the resulting scores and feedback compare with human assessments across classes.

## Follow the analysis

Follow [the feedback pipeline](hybrid_feedback_system.py), then compare [mean absolute error](analysis/calculate_mae.py) and [quadratic weighted kappa](analysis/calculate_qwk.py). The [fairness analysis](analysis/calculate_fairness_disparity.py) addresses a separate question.

Look at the [MAE table](analysis/mae_results.csv) and [kappa table](analysis/qwk_results.csv) together. In class6, the overall values are 0.5446 and 0.4631 respectively. Agreement, absolute error and equity capture distinct properties.

## Offline check

```sh
python3 analysis/check_metrics.py
```

## Results and limits

Both summaries contain the same three class identifiers. Overall MAE ranges from 0.4196 to 0.5446 and kappa from 0.4494 to 0.4635. The check reads aggregate tables only and leaves individual reflections untouched.

[Original scoring workflow at the original revision](https://github.com/thechenyuzhang/equitable-reflection-assessment/blob/096e7d54b97963816e56fc69c5ce4f6c66903a5a/README.md)
