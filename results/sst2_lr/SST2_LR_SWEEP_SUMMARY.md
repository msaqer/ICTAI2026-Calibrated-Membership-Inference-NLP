# SST-2 Logistic Regression Sweep Summary

Generated: 2026-07-14T18:44:11.680971+00:00

## Experimental Status

All 31 final validation checks passed.

The experiment used the corrected SST-2 split bundle:

`6029ce64156fa13a010c3461db5db8e5affc5b2ea9380a4bfda34ee8163796a9`

## Headline Results

- Best model-validation macro F1: `0.882425` at `C=10`.
- Best final utility-test macro F1: `0.787928` at `C=1`.
- Strongest held-out attack: `Class-conditional loss` at `C=10`, with ROC-AUC `0.530903`.
- Lowest maximum observed leakage occurred at `C=0.1`, with strongest-attack AUC `0.510642`.
- TPR at 1% FPR ranged from `0.007400` to `0.013400` across all model-attack combinations.

## Publication-Oriented Summary

| c_value | validation_macro_f1 | final_test_macro_f1 | highest_leakage_attack_display_name | maximum_observed_test_auc | maximum_auc_ci_lower | maximum_auc_ci_upper | train_validation_accuracy_gap | validation_train_loss_gap | test_tpr_at_1pct_fpr |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0.1 | 0.811032 | 0.747104 | Class-conditional loss | 0.510642 | 0.498925 | 0.521356 | 0.025202 | 0.010487 | 0.0112 |
| 0.3 | 0.850477 | 0.779087 | Class-conditional loss | 0.515502 | 0.504047 | 0.526451 | 0.033477 | 0.023332 | 0.0098 |
| 1.0 | 0.868217 | 0.787928 | Class-conditional loss | 0.521199 | 0.511032 | 0.531818 | 0.040316 | 0.043488 | 0.0092 |
| 10.0 | 0.882425 | 0.786659 | Class-conditional loss | 0.530903 | 0.519393 | 0.542824 | 0.052848 | 0.097812 | 0.0074 |

## Main Finding

Weaker Logistic Regression regularization improved validation utility while increasing generalization gaps and held-out loss-based membership leakage. The leakage was statistically detectable for several configurations but remained operationally weak at conservative false-positive rates.

## Reproducibility Status

The fitted TF-IDF vectorizer, four serialized classifiers, record-level calibration and test scores, bootstrap results, threshold-transfer results, ROC points, integrated trade-off tables, and figures were preserved as experiment artifacts.
