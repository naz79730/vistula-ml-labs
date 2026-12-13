# Lab 4: Data pipeline and quality

## Goal
Predict if income is above 50K with a reproducible pipeline without leakage. Inputs are the 14 features, metrics are F1 and accuracy. Constraints: everything is fitted on train only and one command runs it all.

## Method
UCI Adult (OpenML 1590), 48842 rows. Split 70/30 before cleaning. Duplicates removed from train only, mode/median imputation and 1st/99th percentile clipping fitted on train. Derived features: capital_net and hours_per_age. Run with `python lab04/src/pipeline.py` from the repo root.

## Results
Validation:
```
rows 48842, columns 15
age: type int64 ok=True missing=0
workclass: type category ok=True missing=2799
fnlwgt: type int64 ok=True missing=0
education: type category ok=True missing=0
education-num: type int64 ok=True missing=0
marital-status: type category ok=True missing=0
occupation: type category ok=True missing=2809
relationship: type category ok=True missing=0
race: type category ok=True missing=0
sex: type category ok=True missing=0
capital-gain: type int64 ok=True missing=0
capital-loss: type int64 ok=True missing=0
hours-per-week: type int64 ok=True missing=0
native-country: type category ok=True missing=857
class: type category ok=True missing=0
range age [17,90]: 0 violations
range hours-per-week [1,99]: 0 violations
range capital-gain [0,99999]: 0 violations
range capital-loss [0,4356]: 0 violations
exact duplicate rows: 52
duplicate feature groups with conflicting labels: 5
50 random rows, impossible values: 0
```

| features | accuracy | f1 |
|---|---|---|
| original | 0.854 | 0.6601 |
| with_derived | 0.8578 | 0.6696 |

Config and SHA256 hash: results/config.yaml

## Conclusions
1. Missing values are only in workclass, occupation and native-country, and there were no range violations.
2. The two new features helped a little (F1 0.660 to 0.670).
3. There are duplicate rows and 5 groups with the same features but different labels, so a perfect score is not possible.
