"""
Reusable membership-inference evaluation functions.

The corrected protocol separates:

1. Attack calibration
   - select the attack threshold

2. Held-out attack testing
   - evaluate the selected threshold once
   - calculate threshold-free test ROC-AUC
   - evaluate low-FPR behavior
   - calculate top-risk precision

All scores must follow this convention:

    Higher score = stronger evidence of membership.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def _as_binary_membership_labels(
    labels: ArrayLike,
    label_name: str,
) -> NDArray[np.int64]:
    """
    Convert and validate binary membership labels.
    """
    label_array = np.asarray(labels)

    if label_array.ndim != 1:
        raise ValueError(
            f"{label_name} must be one-dimensional."
        )

    if len(label_array) == 0:
        raise ValueError(
            f"{label_name} must not be empty."
        )

    numeric_labels = label_array.astype(
        np.float64
    )

    if not np.isfinite(
        numeric_labels
    ).all():
        raise ValueError(
            f"{label_name} contains non-finite values."
        )

    rounded_labels = np.rint(
        numeric_labels
    )

    if not np.allclose(
        numeric_labels,
        rounded_labels,
        atol=0.0,
        rtol=0.0,
    ):
        raise ValueError(
            f"{label_name} must contain integer values."
        )

    integer_labels = rounded_labels.astype(
        np.int64
    )

    if set(
        np.unique(integer_labels)
    ) != {0, 1}:
        raise ValueError(
            f"{label_name} must contain both membership "
            "classes 0 and 1."
        )

    return integer_labels


def _as_score_vector(
    scores: ArrayLike,
    expected_length: int,
    score_name: str,
) -> NDArray[np.float64]:
    """
    Convert and validate an attack-score vector.
    """
    score_array = np.asarray(
        scores,
        dtype=np.float64,
    )

    if score_array.ndim != 1:
        raise ValueError(
            f"{score_name} must be one-dimensional."
        )

    if len(score_array) != expected_length:
        raise ValueError(
            f"{score_name} contains {len(score_array)} "
            f"values, but {expected_length} were expected."
        )

    if not np.isfinite(
        score_array
    ).all():
        raise ValueError(
            f"{score_name} contains non-finite values."
        )

    return score_array


def _percentage_key(
    fraction: float,
) -> str:
    """
    Convert 0.01 to '1pct' and 0.001 to '0_1pct'.
    """
    percentage = 100.0 * fraction

    percentage_text = (
        f"{percentage:g}"
        .replace(".", "_")
    )

    return f"{percentage_text}pct"


def select_threshold_by_max_advantage(
    membership_labels: ArrayLike,
    attack_scores: ArrayLike,
) -> dict[str, float]:
    """
    Select the calibration threshold maximizing:

        attack advantage = TPR - FPR

    Ties are resolved conservatively by selecting the point
    with the lowest FPR. Remaining ties use the highest
    finite threshold.
    """
    labels = _as_binary_membership_labels(
        membership_labels,
        label_name="membership_labels",
    )

    scores = _as_score_vector(
        attack_scores,
        expected_length=len(labels),
        score_name="attack_scores",
    )

    fpr, tpr, thresholds = roc_curve(
        labels,
        scores,
        drop_intermediate=False,
    )

    advantages = tpr - fpr

    maximum_advantage = float(
        np.max(advantages)
    )

    candidate_indices = np.flatnonzero(
        np.isclose(
            advantages,
            maximum_advantage,
            atol=1e-15,
            rtol=0.0,
        )
    )

    finite_candidates = candidate_indices[
        np.isfinite(
            thresholds[candidate_indices]
        )
    ]

    if len(finite_candidates) > 0:
        candidate_indices = finite_candidates

    minimum_candidate_fpr = float(
        np.min(fpr[candidate_indices])
    )

    candidate_indices = candidate_indices[
        np.isclose(
            fpr[candidate_indices],
            minimum_candidate_fpr,
            atol=1e-15,
            rtol=0.0,
        )
    ]

    selected_index = int(
        candidate_indices[
            np.argmax(
                thresholds[
                    candidate_indices
                ]
            )
        ]
    )

    return {
        "threshold": float(
            thresholds[selected_index]
        ),
        "maximum_advantage": float(
            advantages[selected_index]
        ),
        "tpr": float(
            tpr[selected_index]
        ),
        "fpr": float(
            fpr[selected_index]
        ),
        "roc_auc": float(
            roc_auc_score(
                labels,
                scores,
            )
        ),
    }


def evaluate_fixed_threshold(
    membership_labels: ArrayLike,
    attack_scores: ArrayLike,
    threshold: float,
) -> dict[str, float | int]:
    """
    Evaluate one fixed membership threshold.
    """
    labels = _as_binary_membership_labels(
        membership_labels,
        label_name="membership_labels",
    )

    scores = _as_score_vector(
        attack_scores,
        expected_length=len(labels),
        score_name="attack_scores",
    )

    if not np.isfinite(threshold):
        raise ValueError(
            "threshold must be finite."
        )

    predictions = (
        scores >= threshold
    ).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    nonmember_count = int(
        tn + fp
    )

    member_count = int(
        tp + fn
    )

    true_positive_rate = (
        tp / member_count
    )

    false_positive_rate = (
        fp / nonmember_count
    )

    return {
        "threshold": float(threshold),
        "row_count": int(len(labels)),
        "member_count": member_count,
        "nonmember_count": nonmember_count,
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
        "accuracy": float(
            accuracy_score(
                labels,
                predictions,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                labels,
                predictions,
            )
        ),
        "precision": float(
            precision_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                labels,
                predictions,
                zero_division=0,
            )
        ),
        "tpr": float(
            true_positive_rate
        ),
        "fpr": float(
            false_positive_rate
        ),
        "specificity": float(
            1.0 - false_positive_rate
        ),
        "advantage": float(
            true_positive_rate
            - false_positive_rate
        ),
    }


def calculate_tpr_at_fpr(
    membership_labels: ArrayLike,
    attack_scores: ArrayLike,
    target_fpr: float,
) -> dict[str, float | int | bool]:
    """
    Calculate the highest empirical TPR at or below a
    requested FPR target.
    """
    if not 0.0 <= target_fpr <= 1.0:
        raise ValueError(
            "target_fpr must be between 0 and 1."
        )

    labels = _as_binary_membership_labels(
        membership_labels,
        label_name="membership_labels",
    )

    scores = _as_score_vector(
        attack_scores,
        expected_length=len(labels),
        score_name="attack_scores",
    )

    fpr, tpr, thresholds = roc_curve(
        labels,
        scores,
        drop_intermediate=False,
    )

    valid_indices = np.flatnonzero(
        fpr <= target_fpr + 1e-15
    )

    maximum_valid_tpr = float(
        np.max(tpr[valid_indices])
    )

    tied_indices = valid_indices[
        np.isclose(
            tpr[valid_indices],
            maximum_valid_tpr,
            atol=1e-15,
            rtol=0.0,
        )
    ]

    minimum_tied_fpr = float(
        np.min(fpr[tied_indices])
    )

    tied_indices = tied_indices[
        np.isclose(
            fpr[tied_indices],
            minimum_tied_fpr,
            atol=1e-15,
            rtol=0.0,
        )
    ]

    finite_indices = tied_indices[
        np.isfinite(
            thresholds[tied_indices]
        )
    ]

    if len(finite_indices) > 0:
        tied_indices = finite_indices

    selected_index = int(
        tied_indices[
            np.argmax(
                thresholds[tied_indices]
            )
        ]
    )

    selected_threshold = float(
        thresholds[selected_index]
    )

    predictions = (
        scores >= selected_threshold
    ).astype(np.int64)

    tn, fp, fn, tp = confusion_matrix(
        labels,
        predictions,
        labels=[0, 1],
    ).ravel()

    nonmember_count = int(
        tn + fp
    )

    member_count = int(
        tp + fn
    )

    minimum_nonzero_fpr = (
        1.0 / nonmember_count
    )

    maximum_allowed_false_positives = int(
        np.floor(
            target_fpr
            * nonmember_count
        )
    )

    return {
        "target_fpr": float(target_fpr),
        "threshold": selected_threshold,
        "realized_fpr": float(
            fp / nonmember_count
        ),
        "realized_tpr": float(
            tp / member_count
        ),
        "false_positives": int(fp),
        "true_positives": int(tp),
        "false_negatives": int(fn),
        "true_negatives": int(tn),
        "nonmember_count": nonmember_count,
        "member_count": member_count,
        "minimum_nonzero_fpr": float(
            minimum_nonzero_fpr
        ),
        "maximum_allowed_false_positives": (
            maximum_allowed_false_positives
        ),
        "supports_nonzero_resolution": bool(
            maximum_allowed_false_positives
            >= 1
        ),
    }


def calculate_precision_at_top_fraction(
    membership_labels: ArrayLike,
    attack_scores: ArrayLike,
    fraction: float,
) -> dict[str, float | int]:
    """
    Calculate member precision among the highest-scoring
    fraction of records.
    """
    if not 0.0 < fraction <= 1.0:
        raise ValueError(
            "fraction must be greater than 0 and at most 1."
        )

    labels = _as_binary_membership_labels(
        membership_labels,
        label_name="membership_labels",
    )

    scores = _as_score_vector(
        attack_scores,
        expected_length=len(labels),
        score_name="attack_scores",
    )

    selected_count = max(
        1,
        int(
            np.ceil(
                len(labels) * fraction
            )
        ),
    )

    ranked_indices = np.argsort(
        -scores,
        kind="mergesort",
    )

    selected_indices = ranked_indices[
        :selected_count
    ]

    selected_member_count = int(
        labels[selected_indices].sum()
    )

    return {
        "fraction": float(fraction),
        "selected_count": selected_count,
        "selected_member_count": (
            selected_member_count
        ),
        "precision": float(
            selected_member_count
            / selected_count
        ),
    }


def evaluate_attack_protocol(
    calibration_membership_labels: ArrayLike,
    calibration_attack_scores: ArrayLike,
    test_membership_labels: ArrayLike,
    test_attack_scores: ArrayLike,
    fpr_targets: tuple[float, ...] = (
        0.01,
        0.001,
    ),
    top_fractions: tuple[float, ...] = (
        0.01,
        0.05,
    ),
) -> dict[str, float | int | bool]:
    """
    Run the complete corrected attack protocol.

    The membership threshold is selected only on calibration
    records and then evaluated once on held-out test records.
    """
    calibration_labels = (
        _as_binary_membership_labels(
            calibration_membership_labels,
            label_name=(
                "calibration_membership_labels"
            ),
        )
    )

    calibration_scores = _as_score_vector(
        calibration_attack_scores,
        expected_length=len(
            calibration_labels
        ),
        score_name=(
            "calibration_attack_scores"
        ),
    )

    test_labels = (
        _as_binary_membership_labels(
            test_membership_labels,
            label_name=(
                "test_membership_labels"
            ),
        )
    )

    test_scores = _as_score_vector(
        test_attack_scores,
        expected_length=len(
            test_labels
        ),
        score_name="test_attack_scores",
    )

    threshold_selection = (
        select_threshold_by_max_advantage(
            membership_labels=(
                calibration_labels
            ),
            attack_scores=(
                calibration_scores
            ),
        )
    )

    selected_threshold = float(
        threshold_selection["threshold"]
    )

    calibration_threshold_metrics = (
        evaluate_fixed_threshold(
            membership_labels=(
                calibration_labels
            ),
            attack_scores=(
                calibration_scores
            ),
            threshold=selected_threshold,
        )
    )

    test_threshold_metrics = (
        evaluate_fixed_threshold(
            membership_labels=test_labels,
            attack_scores=test_scores,
            threshold=selected_threshold,
        )
    )

    result = {
        "calibration_row_count": int(
            len(calibration_labels)
        ),
        "calibration_member_count": int(
            calibration_labels.sum()
        ),
        "calibration_nonmember_count": int(
            (
                calibration_labels
                == 0
            ).sum()
        ),
        "calibration_auc": float(
            threshold_selection["roc_auc"]
        ),
        "calibration_max_advantage": float(
            threshold_selection[
                "maximum_advantage"
            ]
        ),
        "calibration_selected_threshold": (
            selected_threshold
        ),
        "calibration_tpr_at_selected_threshold": (
            float(
                calibration_threshold_metrics[
                    "tpr"
                ]
            )
        ),
        "calibration_fpr_at_selected_threshold": (
            float(
                calibration_threshold_metrics[
                    "fpr"
                ]
            )
        ),
        "calibration_accuracy_at_selected_threshold": (
            float(
                calibration_threshold_metrics[
                    "accuracy"
                ]
            )
        ),

        "test_row_count": int(
            len(test_labels)
        ),
        "test_member_count": int(
            test_labels.sum()
        ),
        "test_nonmember_count": int(
            (test_labels == 0).sum()
        ),
        "test_auc": float(
            roc_auc_score(
                test_labels,
                test_scores,
            )
        ),
        "test_accuracy_at_calibrated_threshold": (
            float(
                test_threshold_metrics[
                    "accuracy"
                ]
            )
        ),
        "test_balanced_accuracy_at_calibrated_threshold": (
            float(
                test_threshold_metrics[
                    "balanced_accuracy"
                ]
            )
        ),
        "test_precision_at_calibrated_threshold": (
            float(
                test_threshold_metrics[
                    "precision"
                ]
            )
        ),
        "test_recall_at_calibrated_threshold": (
            float(
                test_threshold_metrics[
                    "recall"
                ]
            )
        ),
        "test_f1_at_calibrated_threshold": (
            float(
                test_threshold_metrics[
                    "f1"
                ]
            )
        ),
        "test_tpr_at_calibrated_threshold": (
            float(
                test_threshold_metrics[
                    "tpr"
                ]
            )
        ),
        "test_fpr_at_calibrated_threshold": (
            float(
                test_threshold_metrics[
                    "fpr"
                ]
            )
        ),
        "test_advantage_at_calibrated_threshold": (
            float(
                test_threshold_metrics[
                    "advantage"
                ]
            )
        ),
        "test_true_negatives_at_calibrated_threshold": (
            int(
                test_threshold_metrics[
                    "true_negatives"
                ]
            )
        ),
        "test_false_positives_at_calibrated_threshold": (
            int(
                test_threshold_metrics[
                    "false_positives"
                ]
            )
        ),
        "test_false_negatives_at_calibrated_threshold": (
            int(
                test_threshold_metrics[
                    "false_negatives"
                ]
            )
        ),
        "test_true_positives_at_calibrated_threshold": (
            int(
                test_threshold_metrics[
                    "true_positives"
                ]
            )
        ),
        "test_mean_member_score": float(
            np.mean(
                test_scores[
                    test_labels == 1
                ]
            )
        ),
        "test_mean_nonmember_score": float(
            np.mean(
                test_scores[
                    test_labels == 0
                ]
            )
        ),
    }

    for target_fpr in fpr_targets:
        suffix = _percentage_key(
            target_fpr
        )

        low_fpr_result = (
            calculate_tpr_at_fpr(
                membership_labels=(
                    test_labels
                ),
                attack_scores=test_scores,
                target_fpr=target_fpr,
            )
        )

        result[
            f"test_tpr_at_{suffix}_fpr"
        ] = float(
            low_fpr_result[
                "realized_tpr"
            ]
        )

        result[
            f"test_realized_fpr_at_{suffix}_target"
        ] = float(
            low_fpr_result[
                "realized_fpr"
            ]
        )

        result[
            f"test_false_positives_at_{suffix}_fpr"
        ] = int(
            low_fpr_result[
                "false_positives"
            ]
        )

        result[
            f"test_threshold_at_{suffix}_fpr"
        ] = float(
            low_fpr_result[
                "threshold"
            ]
        )

        result[
            f"test_maximum_allowed_false_positives_at_{suffix}_fpr"
        ] = int(
            low_fpr_result[
                "maximum_allowed_false_positives"
            ]
        )

        result[
            f"test_supports_nonzero_{suffix}_resolution"
        ] = bool(
            low_fpr_result[
                "supports_nonzero_resolution"
            ]
        )

    for fraction in top_fractions:
        suffix = _percentage_key(
            fraction
        )

        top_result = (
            calculate_precision_at_top_fraction(
                membership_labels=(
                    test_labels
                ),
                attack_scores=test_scores,
                fraction=fraction,
            )
        )

        result[
            f"test_precision_at_top_{suffix}"
        ] = float(
            top_result["precision"]
        )

        result[
            f"test_selected_count_at_top_{suffix}"
        ] = int(
            top_result[
                "selected_count"
            ]
        )

        result[
            f"test_member_count_at_top_{suffix}"
        ] = int(
            top_result[
                "selected_member_count"
            ]
        )

    return result


def bootstrap_auc_confidence_interval(
    membership_labels: ArrayLike,
    attack_scores: ArrayLike,
    bootstrap_iterations: int = 1_000,
    confidence_level: float = 0.95,
    random_seed: int = 42,
) -> dict[str, float | int]:
    """
    Calculate a stratified bootstrap confidence interval
    for attack ROC-AUC.
    """
    if bootstrap_iterations < 2:
        raise ValueError(
            "bootstrap_iterations must be at least 2."
        )

    if not 0.0 < confidence_level < 1.0:
        raise ValueError(
            "confidence_level must be between 0 and 1."
        )

    labels = _as_binary_membership_labels(
        membership_labels,
        label_name="membership_labels",
    )

    scores = _as_score_vector(
        attack_scores,
        expected_length=len(labels),
        score_name="attack_scores",
    )

    nonmember_indices = np.flatnonzero(
        labels == 0
    )

    member_indices = np.flatnonzero(
        labels == 1
    )

    random_generator = np.random.default_rng(
        random_seed
    )

    bootstrap_auc_values = np.empty(
        bootstrap_iterations,
        dtype=np.float64,
    )

    for iteration in range(
        bootstrap_iterations
    ):
        sampled_nonmember_indices = (
            random_generator.choice(
                nonmember_indices,
                size=len(nonmember_indices),
                replace=True,
            )
        )

        sampled_member_indices = (
            random_generator.choice(
                member_indices,
                size=len(member_indices),
                replace=True,
            )
        )

        sampled_indices = np.concatenate(
            [
                sampled_nonmember_indices,
                sampled_member_indices,
            ]
        )

        bootstrap_auc_values[
            iteration
        ] = roc_auc_score(
            labels[sampled_indices],
            scores[sampled_indices],
        )

    tail_probability = (
        1.0 - confidence_level
    ) / 2.0

    lower_bound = float(
        np.quantile(
            bootstrap_auc_values,
            tail_probability,
        )
    )

    upper_bound = float(
        np.quantile(
            bootstrap_auc_values,
            1.0 - tail_probability,
        )
    )

    return {
        "bootstrap_iterations": int(
            bootstrap_iterations
        ),
        "bootstrap_seed": int(
            random_seed
        ),
        "confidence_level": float(
            confidence_level
        ),
        "observed_auc": float(
            roc_auc_score(
                labels,
                scores,
            )
        ),
        "bootstrap_auc_mean": float(
            np.mean(
                bootstrap_auc_values
            )
        ),
        "bootstrap_auc_standard_deviation": float(
            np.std(
                bootstrap_auc_values,
                ddof=1,
            )
        ),
        "bootstrap_auc_lower": lower_bound,
        "bootstrap_auc_upper": upper_bound,
    }