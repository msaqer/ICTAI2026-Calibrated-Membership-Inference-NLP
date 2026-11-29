"""
Reusable membership-inference attack-score functions.

All attack scores follow one convention:

    Higher score = stronger evidence that a record is a member.

The module supports:

1. True-label classification loss
2. Negative-loss membership score
3. Maximum-confidence membership score
4. Prediction entropy and negative-entropy score
5. Class-conditional standardized loss based on the
   calibration nonmember distribution
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike, NDArray


DEFAULT_EPSILON: Final[float] = 1e-12
DEFAULT_PROBABILITY_TOLERANCE: Final[float] = 1e-6
DEFAULT_MINIMUM_SCALE: Final[float] = 1e-8


def _as_probability_matrix(
    probabilities: ArrayLike,
) -> NDArray[np.float64]:
    """
    Convert and validate predicted class probabilities.

    Parameters
    ----------
    probabilities:
        Two-dimensional array with shape
        (number_of_records, number_of_classes).

    Returns
    -------
    numpy.ndarray
        Validated float64 probability matrix.
    """
    probability_matrix = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    if probability_matrix.ndim != 2:
        raise ValueError(
            "probabilities must be a two-dimensional array."
        )

    if probability_matrix.shape[0] == 0:
        raise ValueError(
            "probabilities must contain at least one record."
        )

    if probability_matrix.shape[1] < 2:
        raise ValueError(
            "probabilities must contain at least two classes."
        )

    if not np.isfinite(probability_matrix).all():
        raise ValueError(
            "probabilities contain non-finite values."
        )

    tolerance = DEFAULT_PROBABILITY_TOLERANCE

    if (
        (probability_matrix < -tolerance).any()
        or (probability_matrix > 1.0 + tolerance).any()
    ):
        raise ValueError(
            "probabilities must remain between 0 and 1."
        )

    row_sums = probability_matrix.sum(axis=1)

    if not np.allclose(
        row_sums,
        1.0,
        atol=tolerance,
        rtol=0.0,
    ):
        raise ValueError(
            "Every probability row must sum to approximately 1."
        )

    return np.clip(
        probability_matrix,
        0.0,
        1.0,
    )


def _as_integer_labels(
    labels: ArrayLike,
    expected_length: int,
    number_of_classes: int,
    label_name: str = "labels",
) -> NDArray[np.int64]:
    """
    Convert and validate integer class labels.
    """
    label_array = np.asarray(labels)

    if label_array.ndim != 1:
        raise ValueError(
            f"{label_name} must be one-dimensional."
        )

    if len(label_array) != expected_length:
        raise ValueError(
            f"{label_name} contains {len(label_array)} values, "
            f"but {expected_length} were expected."
        )

    if not np.isfinite(
        label_array.astype(np.float64)
    ).all():
        raise ValueError(
            f"{label_name} contains non-finite values."
        )

    rounded_labels = np.rint(
        label_array.astype(np.float64)
    )

    if not np.allclose(
        label_array.astype(np.float64),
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

    if (
        (integer_labels < 0).any()
        or (
            integer_labels
            >= number_of_classes
        ).any()
    ):
        raise ValueError(
            f"{label_name} contains a class outside the "
            f"valid range 0 to {number_of_classes - 1}."
        )

    return integer_labels


def _as_loss_vector(
    losses: ArrayLike,
    expected_length: int | None = None,
) -> NDArray[np.float64]:
    """
    Convert and validate a one-dimensional loss vector.
    """
    loss_array = np.asarray(
        losses,
        dtype=np.float64,
    )

    if loss_array.ndim != 1:
        raise ValueError(
            "losses must be one-dimensional."
        )

    if expected_length is not None:
        if len(loss_array) != expected_length:
            raise ValueError(
                "losses and labels must have equal lengths."
            )

    if not np.isfinite(loss_array).all():
        raise ValueError(
            "losses contain non-finite values."
        )

    if (loss_array < 0.0).any():
        raise ValueError(
            "classification losses must be nonnegative."
        )

    return loss_array


def predicted_labels(
    probabilities: ArrayLike,
) -> NDArray[np.int64]:
    """
    Return the class with maximum probability.
    """
    probability_matrix = _as_probability_matrix(
        probabilities
    )

    return np.argmax(
        probability_matrix,
        axis=1,
    ).astype(np.int64)


def true_label_probabilities(
    probabilities: ArrayLike,
    true_labels: ArrayLike,
) -> NDArray[np.float64]:
    """
    Return the predicted probability assigned to each
    record's true target class.
    """
    probability_matrix = _as_probability_matrix(
        probabilities
    )

    labels = _as_integer_labels(
        labels=true_labels,
        expected_length=len(probability_matrix),
        number_of_classes=(
            probability_matrix.shape[1]
        ),
        label_name="true_labels",
    )

    row_indices = np.arange(
        len(probability_matrix)
    )

    return probability_matrix[
        row_indices,
        labels,
    ]


def true_label_losses(
    probabilities: ArrayLike,
    true_labels: ArrayLike,
    epsilon: float = DEFAULT_EPSILON,
) -> NDArray[np.float64]:
    """
    Calculate per-example cross-entropy loss.

    For a true label y and predicted probability p(y|x):

        loss = -log(p(y|x))
    """
    if epsilon <= 0.0:
        raise ValueError(
            "epsilon must be greater than zero."
        )

    true_probabilities = true_label_probabilities(
        probabilities=probabilities,
        true_labels=true_labels,
    )

    clipped_probabilities = np.clip(
        true_probabilities,
        epsilon,
        1.0,
    )

    return -np.log(
        clipped_probabilities
    )


def loss_membership_scores(
    probabilities: ArrayLike,
    true_labels: ArrayLike,
    epsilon: float = DEFAULT_EPSILON,
) -> NDArray[np.float64]:
    """
    Calculate the global loss-based membership score.

    Lower classification loss indicates stronger membership
    evidence, so the score is the negative loss.
    """
    return -true_label_losses(
        probabilities=probabilities,
        true_labels=true_labels,
        epsilon=epsilon,
    )


def maximum_confidence_scores(
    probabilities: ArrayLike,
) -> NDArray[np.float64]:
    """
    Return the maximum predicted class probability.

    Higher confidence is treated as stronger membership
    evidence.
    """
    probability_matrix = _as_probability_matrix(
        probabilities
    )

    return np.max(
        probability_matrix,
        axis=1,
    )


def prediction_entropies(
    probabilities: ArrayLike,
    epsilon: float = DEFAULT_EPSILON,
) -> NDArray[np.float64]:
    """
    Calculate prediction entropy for each record.
    """
    if epsilon <= 0.0:
        raise ValueError(
            "epsilon must be greater than zero."
        )

    probability_matrix = _as_probability_matrix(
        probabilities
    )

    clipped_probabilities = np.clip(
        probability_matrix,
        epsilon,
        1.0,
    )

    return -np.sum(
        clipped_probabilities
        * np.log(clipped_probabilities),
        axis=1,
    )


def negative_entropy_scores(
    probabilities: ArrayLike,
    epsilon: float = DEFAULT_EPSILON,
) -> NDArray[np.float64]:
    """
    Return negative prediction entropy.

    Lower entropy indicates greater certainty, so negative
    entropy follows the higher-is-more-member-like convention.
    """
    return -prediction_entropies(
        probabilities=probabilities,
        epsilon=epsilon,
    )


def build_base_attack_score_frame(
    probabilities: ArrayLike,
    true_labels: ArrayLike,
    epsilon: float = DEFAULT_EPSILON,
) -> pd.DataFrame:
    """
    Create a record-level dataframe containing model
    predictions, losses, and the base attack scores.
    """
    probability_matrix = _as_probability_matrix(
        probabilities
    )

    labels = _as_integer_labels(
        labels=true_labels,
        expected_length=len(probability_matrix),
        number_of_classes=(
            probability_matrix.shape[1]
        ),
        label_name="true_labels",
    )

    predicted = predicted_labels(
        probability_matrix
    )

    true_probabilities = (
        true_label_probabilities(
            probabilities=probability_matrix,
            true_labels=labels,
        )
    )

    losses = true_label_losses(
        probabilities=probability_matrix,
        true_labels=labels,
        epsilon=epsilon,
    )

    maximum_confidence = (
        maximum_confidence_scores(
            probability_matrix
        )
    )

    entropy = prediction_entropies(
        probabilities=probability_matrix,
        epsilon=epsilon,
    )

    score_frame = pd.DataFrame(
        {
            "true_label": labels,
            "predicted_label": predicted,
            "correct_prediction": (
                predicted == labels
            ),
            "true_label_probability": (
                true_probabilities
            ),
            "per_example_loss": losses,
            "score_loss": -losses,
            "score_max_confidence": (
                maximum_confidence
            ),
            "prediction_entropy": entropy,
            "score_negative_entropy": -entropy,
        }
    )

    for class_index in range(
        probability_matrix.shape[1]
    ):
        score_frame[
            f"prob_class_{class_index}"
        ] = probability_matrix[
            :,
            class_index,
        ]

    return score_frame


def fit_class_conditional_loss_reference(
    losses: ArrayLike,
    true_labels: ArrayLike,
    membership_labels: ArrayLike,
    reference_membership_label: int = 0,
    minimum_scale: float = DEFAULT_MINIMUM_SCALE,
) -> pd.DataFrame:
    """
    Fit class-specific loss reference distributions.

    The reference should normally be fitted on the
    calibration nonmembers. For each target class, this
    function records the mean and standard deviation of
    reference losses.

    The resulting statistics must then be reused unchanged
    when scoring the held-out attack-test records.
    """
    loss_array = _as_loss_vector(losses)

    labels = np.asarray(true_labels)

    if labels.ndim != 1 or len(labels) != len(
        loss_array
    ):
        raise ValueError(
            "true_labels must be one-dimensional and match "
            "the loss-vector length."
        )

    labels = np.rint(
        labels.astype(np.float64)
    ).astype(np.int64)

    membership = np.asarray(
        membership_labels
    )

    if (
        membership.ndim != 1
        or len(membership) != len(
            loss_array
        )
    ):
        raise ValueError(
            "membership_labels must be one-dimensional and "
            "match the loss-vector length."
        )

    membership = np.rint(
        membership.astype(np.float64)
    ).astype(np.int64)

    if not set(
        np.unique(membership)
    ).issubset({0, 1}):
        raise ValueError(
            "membership_labels must contain only 0 and 1."
        )

    if reference_membership_label not in {
        0,
        1,
    }:
        raise ValueError(
            "reference_membership_label must be 0 or 1."
        )

    if minimum_scale <= 0.0:
        raise ValueError(
            "minimum_scale must be greater than zero."
        )

    reference_records = []

    for class_label in sorted(
        np.unique(labels)
    ):
        reference_mask = (
            (labels == class_label)
            & (
                membership
                == reference_membership_label
            )
        )

        class_reference_losses = (
            loss_array[reference_mask]
        )

        if len(class_reference_losses) < 2:
            raise ValueError(
                f"Class {class_label} has fewer than two "
                "reference records."
            )

        reference_mean = float(
            np.mean(class_reference_losses)
        )

        reference_standard_deviation = float(
            np.std(
                class_reference_losses,
                ddof=0,
            )
        )

        applied_scale = max(
            reference_standard_deviation,
            minimum_scale,
        )

        reference_records.append(
            {
                "class_label": int(class_label),
                "reference_membership_label": int(
                    reference_membership_label
                ),
                "reference_count": int(
                    len(class_reference_losses)
                ),
                "reference_loss_mean": (
                    reference_mean
                ),
                "reference_loss_standard_deviation": (
                    reference_standard_deviation
                ),
                "applied_loss_scale": (
                    applied_scale
                ),
            }
        )

    return pd.DataFrame(
        reference_records
    )


def class_conditional_loss_scores(
    losses: ArrayLike,
    true_labels: ArrayLike,
    reference_table: pd.DataFrame,
) -> NDArray[np.float64]:
    """
    Calculate class-conditional standardized loss scores.

    For each record:

        score = (class reference mean loss - record loss)
                / class reference loss scale

    A record with loss lower than the class-matched
    nonmember reference receives a larger, more
    member-like score.
    """
    loss_array = _as_loss_vector(losses)

    labels = np.asarray(true_labels)

    if labels.ndim != 1 or len(labels) != len(
        loss_array
    ):
        raise ValueError(
            "true_labels must be one-dimensional and match "
            "the loss-vector length."
        )

    labels = np.rint(
        labels.astype(np.float64)
    ).astype(np.int64)

    required_reference_columns = {
        "class_label",
        "reference_loss_mean",
        "applied_loss_scale",
    }

    missing_columns = (
        required_reference_columns
        .difference(
            reference_table.columns
        )
    )

    if missing_columns:
        raise ValueError(
            "reference_table is missing columns: "
            f"{sorted(missing_columns)}"
        )

    if reference_table[
        "class_label"
    ].duplicated().any():
        raise ValueError(
            "reference_table contains duplicate class rows."
        )

    reference_by_class = (
        reference_table
        .set_index("class_label")
    )

    missing_classes = (
        set(np.unique(labels))
        .difference(
            set(reference_by_class.index)
        )
    )

    if missing_classes:
        raise ValueError(
            "No class-conditional reference exists for "
            f"classes: {sorted(missing_classes)}"
        )

    reference_means = np.asarray(
        [
            reference_by_class.loc[
                class_label,
                "reference_loss_mean",
            ]
            for class_label in labels
        ],
        dtype=np.float64,
    )

    reference_scales = np.asarray(
        [
            reference_by_class.loc[
                class_label,
                "applied_loss_scale",
            ]
            for class_label in labels
        ],
        dtype=np.float64,
    )

    if (
        ~np.isfinite(reference_scales)
    ).any() or (
        reference_scales <= 0.0
    ).any():
        raise ValueError(
            "Every class-conditional scale must be finite "
            "and greater than zero."
        )

    return (
        reference_means
        - loss_array
    ) / reference_scales