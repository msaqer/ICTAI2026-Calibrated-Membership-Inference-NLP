#!/usr/bin/env python3
"""TF-IDF and Logistic Regression sweep on the corrected SST-2 partitions (Tables II and III).

The script runs the eight steps of the Logistic Regression experiment:

1. check the attack-score and metric modules in src/ on a small synthetic case;
2. load the corrected SST-2 partitions and fix the sweep configuration;
3. fit one TF-IDF vocabulary on target training and transform every split;
4. train Logistic Regression for C in {0.1, 0.3, 1, 10} and evaluate utility;
5. write record-level attack scores for the calibration and test stages;
6. select each threshold on attack calibration, transfer it to the attack test, and
   compute ROC-AUC, bootstrap intervals, low-FPR rates, and top-risk precision;
7. combine utility and privacy results and draw the summary figures;
8. run the 31 final validation checks and write the SHA-256 inventory.

The partitions need their SST-2 text (run scripts/restore_sst2_text.py first). All
outputs go to --out-dir, so the released results in results/sst2_lr stay unchanged.
Tables and figures are printed or saved as in the study; CSV outputs are the ones to
compare with the release (JSON records also hold timestamps and paths).

Usage (from the repository root):
    python scripts/restore_sst2_text.py
    python scripts/run_lr_sweep.py [--out-dir outputs/sst2_lr]
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

os.environ.setdefault("MPLBACKEND", "Agg")   # figures are written to files, not shown

REPO = Path(__file__).resolve().parents[1]
_parser = argparse.ArgumentParser(description="TF-IDF and Logistic Regression sweep on the corrected SST-2 partitions.")
_parser.add_argument("--out-dir", type=Path, default=REPO / "outputs" / "sst2_lr",
                     help="output folder (the released results are in results/sst2_lr)")
ARGS = _parser.parse_args()


def display(obj):
    """Print a table to the console (the study ran this code in a notebook)."""
    print(obj)


from pathlib import Path
import sys

import numpy as np
import pandas as pd


# Inputs come from the repository; outputs go to --out-dir.
cars_root = REPO
project_root = ARGS.out_dir.resolve().parent   # base of the relative paths in the checksum inventory
src_dir = REPO / "src"

if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))


from attack_scores import (
    build_base_attack_score_frame,
    class_conditional_loss_scores,
    fit_class_conditional_loss_reference,
)

from attack_metrics import (
    bootstrap_auc_confidence_interval,
    evaluate_attack_protocol,
)


def build_binary_probabilities(
    true_labels,
    true_label_probabilities,
):
    """
    Construct binary probability rows from true labels and
    probabilities assigned to the true class.
    """
    labels = np.asarray(
        true_labels,
        dtype=int,
    )

    true_probabilities = np.asarray(
        true_label_probabilities,
        dtype=float,
    )

    probability_rows = []

    for label, true_probability in zip(
        labels,
        true_probabilities,
    ):
        if label == 0:
            probability_rows.append(
                [
                    true_probability,
                    1.0 - true_probability,
                ]
            )
        else:
            probability_rows.append(
                [
                    1.0 - true_probability,
                    true_probability,
                ]
            )

    return np.asarray(
        probability_rows,
        dtype=float,
    )


# Calibration data: two nonmembers and two members per class.
calibration_true_labels = np.asarray(
    [0, 0, 0, 0, 1, 1, 1, 1]
)

calibration_membership_labels = np.asarray(
    [0, 0, 1, 1, 0, 0, 1, 1]
)

calibration_true_probabilities = np.asarray(
    [0.60, 0.68, 0.90, 0.95,
     0.62, 0.70, 0.91, 0.96]
)

calibration_probabilities = (
    build_binary_probabilities(
        calibration_true_labels,
        calibration_true_probabilities,
    )
)

calibration_scores = (
    build_base_attack_score_frame(
        probabilities=calibration_probabilities,
        true_labels=calibration_true_labels,
    )
)

# Held-out test data.
test_true_labels = np.asarray(
    [0, 0, 0, 0, 1, 1, 1, 1]
)

test_membership_labels = np.asarray(
    [0, 0, 1, 1, 0, 0, 1, 1]
)

test_true_probabilities = np.asarray(
    [0.61, 0.66, 0.88, 0.93,
     0.63, 0.69, 0.89, 0.94]
)

test_probabilities = (
    build_binary_probabilities(
        test_true_labels,
        test_true_probabilities,
    )
)

test_scores = build_base_attack_score_frame(
    probabilities=test_probabilities,
    true_labels=test_true_labels,
)

# Fit class-conditional references using calibration
# nonmembers only.
class_reference = (
    fit_class_conditional_loss_reference(
        losses=calibration_scores[
            "per_example_loss"
        ],
        true_labels=calibration_true_labels,
        membership_labels=(
            calibration_membership_labels
        ),
        reference_membership_label=0,
    )
)

calibration_scores[
    "score_class_conditional_loss"
] = class_conditional_loss_scores(
    losses=calibration_scores[
        "per_example_loss"
    ],
    true_labels=calibration_true_labels,
    reference_table=class_reference,
)

test_scores[
    "score_class_conditional_loss"
] = class_conditional_loss_scores(
    losses=test_scores[
        "per_example_loss"
    ],
    true_labels=test_true_labels,
    reference_table=class_reference,
)

# Evaluate the three principal attacks.
attack_score_columns = {
    "global_loss": "score_loss",
    "maximum_confidence": (
        "score_max_confidence"
    ),
    "class_conditional_loss": (
        "score_class_conditional_loss"
    ),
}

smoke_test_results = []

for attack_name, score_column in (
    attack_score_columns.items()
):
    metrics = evaluate_attack_protocol(
        calibration_membership_labels=(
            calibration_membership_labels
        ),
        calibration_attack_scores=(
            calibration_scores[
                score_column
            ]
        ),
        test_membership_labels=(
            test_membership_labels
        ),
        test_attack_scores=(
            test_scores[
                score_column
            ]
        ),
    )

    smoke_test_results.append(
        {
            "attack_name": attack_name,
            "calibration_auc": (
                metrics[
                    "calibration_auc"
                ]
            ),
            "selected_threshold": (
                metrics[
                    "calibration_selected_threshold"
                ]
            ),
            "test_auc": (
                metrics["test_auc"]
            ),
            "test_accuracy": (
                metrics[
                    "test_accuracy_at_calibrated_threshold"
                ]
            ),
            "test_tpr_at_1pct_fpr": (
                metrics[
                    "test_tpr_at_1pct_fpr"
                ]
            ),
            "test_precision_at_top_5pct": (
                metrics[
                    "test_precision_at_top_5pct"
                ]
            ),
        }
    )

smoke_test_results = pd.DataFrame(
    smoke_test_results
)

display(class_reference)
display(calibration_scores)
display(test_scores)
display(smoke_test_results.round(6))

# Bootstrap one attack to validate the CI function.
bootstrap_test = (
    bootstrap_auc_confidence_interval(
        membership_labels=(
            test_membership_labels
        ),
        attack_scores=(
            test_scores["score_loss"]
        ),
        bootstrap_iterations=200,
        random_seed=42,
    )
)

display(
    pd.DataFrame(
        [bootstrap_test]
    ).round(6)
)

assert calibration_scores.isna().sum().sum() == 0
assert test_scores.isna().sum().sum() == 0
assert len(smoke_test_results) == 3

assert smoke_test_results[
    "calibration_auc"
].between(0.0, 1.0).all()

assert smoke_test_results[
    "test_auc"
].between(0.0, 1.0).all()

assert (
    bootstrap_test[
        "bootstrap_auc_lower"
    ]
    <= bootstrap_test[
        "observed_auc"
    ]
    <= bootstrap_test[
        "bootstrap_auc_upper"
    ]
)

print(
    "The reusable attack-score and metric modules "
    "passed all synthetic validation checks."
)


import json
import platform
from datetime import datetime, timezone

import sklearn


# -------------------------------------------------------------
# Locate the corrected SST-2 split package.
# -------------------------------------------------------------
split_seed = 42

corrected_split_directory = (
    cars_root
    / "data_splits"
    / f"sst2_corrected_seed{split_seed}"
)

assert corrected_split_directory.exists(), (
    "The corrected SST-2 split directory was not found: "
    f"{corrected_split_directory}"
)


# -------------------------------------------------------------
# Define the required split files.
# -------------------------------------------------------------
split_paths = {
    "target_train": (
        corrected_split_directory
        / "sst2_target_train.csv"
    ),
    "model_validation": (
        corrected_split_directory
        / "sst2_model_validation.csv"
    ),
    "final_utility_test": (
        corrected_split_directory
        / "sst2_final_utility_test.csv"
    ),
    "attack_calibration_manifest": (
        corrected_split_directory
        / "sst2_attack_calibration_manifest.csv"
    ),
    "attack_test_manifest": (
        corrected_split_directory
        / "sst2_attack_test_manifest.csv"
    ),
    "partition_config": (
        corrected_split_directory
        / "sst2_corrected_partition_config.json"
    ),
    "attack_member_config": (
        corrected_split_directory
        / "sst2_attack_member_selection_config.json"
    ),
    "checksum_metadata": (
        corrected_split_directory
        / "sst2_split_checksum_metadata.json"
    ),
}

missing_split_files = [
    name
    for name, path in split_paths.items()
    if not path.exists()
]

assert not missing_split_files, (
    "The following required split files are missing: "
    + ", ".join(missing_split_files)
)

print(
    f"All {len(split_paths)} required split artifacts "
    "were located successfully."
)


# -------------------------------------------------------------
# Load record-level manifests.
# -------------------------------------------------------------
target_train_df = pd.read_csv(
    split_paths["target_train"]
)

model_validation_df = pd.read_csv(
    split_paths["model_validation"]
)

final_utility_test_df = pd.read_csv(
    split_paths["final_utility_test"]
)

attack_calibration_df = pd.read_csv(
    split_paths["attack_calibration_manifest"]
)

attack_test_df = pd.read_csv(
    split_paths["attack_test_manifest"]
)


# -------------------------------------------------------------
# Load configuration and checksum metadata.
# -------------------------------------------------------------
with split_paths["partition_config"].open(
    mode="r",
    encoding="utf-8",
) as input_file:
    partition_config = json.load(input_file)

with split_paths["attack_member_config"].open(
    mode="r",
    encoding="utf-8",
) as input_file:
    attack_member_config = json.load(input_file)

with split_paths["checksum_metadata"].open(
    mode="r",
    encoding="utf-8",
) as input_file:
    checksum_metadata = json.load(input_file)

assert checksum_metadata[
    "all_validation_checks_passed"
] is True

split_bundle_sha256 = checksum_metadata[
    "bundle_sha256"
]


# -------------------------------------------------------------
# Validate schemas.
# -------------------------------------------------------------
base_required_columns = {
    "record_id",
    "source_split",
    "original_idx",
    "label",
    "sentence",
    "normalized_text",
    "text_sha256",
    "group_size",
    "assigned_partition",
}

attack_required_columns = (
    base_required_columns
    | {
        "attack_stage",
        "attack_role",
        "membership_label",
    }
)

for dataframe_name, dataframe in {
    "target_train": target_train_df,
    "model_validation": model_validation_df,
    "final_utility_test": final_utility_test_df,
}.items():
    missing_columns = (
        base_required_columns
        .difference(dataframe.columns)
    )

    assert not missing_columns, (
        f"{dataframe_name} is missing columns: "
        f"{sorted(missing_columns)}"
    )

for dataframe_name, dataframe in {
    "attack_calibration": attack_calibration_df,
    "attack_test": attack_test_df,
}.items():
    missing_columns = (
        attack_required_columns
        .difference(dataframe.columns)
    )

    assert not missing_columns, (
        f"{dataframe_name} is missing columns: "
        f"{sorted(missing_columns)}"
    )


# -------------------------------------------------------------
# Validate basic record integrity.
# -------------------------------------------------------------
all_dataframes = {
    "target_train": target_train_df,
    "model_validation": model_validation_df,
    "final_utility_test": final_utility_test_df,
    "attack_calibration": attack_calibration_df,
    "attack_test": attack_test_df,
}

for dataframe_name, dataframe in (
    all_dataframes.items()
):
    assert dataframe[
        ["record_id", "sentence", "label", "text_sha256"]
    ].notna().all().all(), (
        f"{dataframe_name} contains missing required values."
    )

    assert set(
        dataframe["label"].unique()
    ).issubset({0, 1}), (
        f"{dataframe_name} contains nonbinary labels."
    )

    assert dataframe["record_id"].is_unique, (
        f"{dataframe_name} contains duplicate record IDs."
    )


# -------------------------------------------------------------
# Validate expected sizes.
# -------------------------------------------------------------
expected_sizes = {
    "target_train": 52_349,
    "model_validation": 5_000,
    "final_utility_test": 872,
    "attack_calibration": 10_000,
    "attack_test": 10_000,
}

for dataframe_name, expected_size in (
    expected_sizes.items()
):
    actual_size = len(
        all_dataframes[dataframe_name]
    )

    assert actual_size == expected_size, (
        f"{dataframe_name}: expected {expected_size} rows, "
        f"but found {actual_size}."
    )


# -------------------------------------------------------------
# Validate the attack manifests.
# -------------------------------------------------------------
for attack_stage, attack_dataframe in {
    "calibration": attack_calibration_df,
    "test": attack_test_df,
}.items():
    membership_counts = (
        attack_dataframe[
            "membership_label"
        ]
        .value_counts()
        .reindex([0, 1], fill_value=0)
        .to_dict()
    )

    assert membership_counts == {
        0: 5_000,
        1: 5_000,
    }

    class_match_table = pd.crosstab(
        attack_dataframe[
            "membership_label"
        ],
        attack_dataframe["label"],
    ).reindex(
        index=[0, 1],
        columns=[0, 1],
        fill_value=0,
    )

    assert class_match_table.loc[0].equals(
        class_match_table.loc[1]
    )

    assert set(
        attack_dataframe[
            "attack_stage"
        ].unique()
    ) == {attack_stage}


# -------------------------------------------------------------
# Validate member and nonmember relationships.
# -------------------------------------------------------------
target_train_record_ids = set(
    target_train_df["record_id"]
)

for attack_dataframe_name, attack_dataframe in {
    "attack_calibration": attack_calibration_df,
    "attack_test": attack_test_df,
}.items():
    attack_member_ids = set(
        attack_dataframe.loc[
            attack_dataframe[
                "membership_label"
            ]
            == 1,
            "record_id",
        ]
    )

    attack_nonmember_ids = set(
        attack_dataframe.loc[
            attack_dataframe[
                "membership_label"
            ]
            == 0,
            "record_id",
        ]
    )

    assert attack_member_ids.issubset(
        target_train_record_ids
    ), (
        f"{attack_dataframe_name} contains a member "
        "outside target_train."
    )

    assert attack_nonmember_ids.isdisjoint(
        target_train_record_ids
    ), (
        f"{attack_dataframe_name} contains a nonmember "
        "inside target_train."
    )


# -------------------------------------------------------------
# Confirm calibration and test separation.
# -------------------------------------------------------------
assert set(
    attack_calibration_df["record_id"]
).isdisjoint(
    set(attack_test_df["record_id"])
)

assert set(
    attack_calibration_df["text_sha256"]
).isdisjoint(
    set(attack_test_df["text_sha256"])
)


# -------------------------------------------------------------
# Define the fixed Logistic Regression experiment settings.
# -------------------------------------------------------------
MODEL_SEED = 42

LR_C_VALUES = [
    0.1,
    0.3,
    1.0,
    10.0,
]

TFIDF_SETTINGS = {
    "lowercase": True,
    "stop_words": "english",
    "ngram_range": [1, 2],
    "min_df": 2,
    "max_features": 20_000,
}

LOGISTIC_REGRESSION_SETTINGS = {
    "solver": "liblinear",
    "max_iter": 1_000,
    "random_state": MODEL_SEED,
}

ATTACK_SCORE_NAMES = [
    "global_loss",
    "maximum_confidence",
    "class_conditional_loss",
]

FPR_TARGETS = [
    0.01,
    0.001,
]

TOP_RISK_FRACTIONS = [
    0.01,
    0.05,
]

BOOTSTRAP_ITERATIONS = 1_000


# -------------------------------------------------------------
# Create the SST-2 Logistic Regression result directories.
# -------------------------------------------------------------
lr_results_directory = ARGS.out_dir

lr_record_outputs_directory = (
    lr_results_directory
    / "record_outputs"
)

lr_model_artifacts_directory = (
    lr_results_directory
    / "model_artifacts"
)

for output_directory in [
    lr_results_directory,
    lr_record_outputs_directory,
    lr_model_artifacts_directory,
]:
    output_directory.mkdir(
        parents=True,
        exist_ok=True,
    )


# -------------------------------------------------------------
# Save the fixed experiment configuration.
# -------------------------------------------------------------
lr_experiment_configuration = {
    "experiment_name": (
        "CARS2026_SST2_Logistic_Regression_Sweep"
    ),
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "dataset": "GLUE/SST-2",
    "split_seed": split_seed,
    "split_bundle_sha256": (
        split_bundle_sha256
    ),
    "model_seed": MODEL_SEED,
    "c_values": LR_C_VALUES,
    "tfidf_settings": TFIDF_SETTINGS,
    "logistic_regression_settings": (
        LOGISTIC_REGRESSION_SETTINGS
    ),
    "attack_score_names": ATTACK_SCORE_NAMES,
    "fpr_targets": FPR_TARGETS,
    "top_risk_fractions": (
        TOP_RISK_FRACTIONS
    ),
    "bootstrap_iterations": (
        BOOTSTRAP_ITERATIONS
    ),
    "python_version": (
        platform.python_version()
    ),
    "numpy_version": np.__version__,
    "pandas_version": pd.__version__,
    "scikit_learn_version": (
        sklearn.__version__
    ),
}

lr_experiment_config_path = (
    lr_results_directory
    / "sst2_lr_experiment_config.json"
)

lr_experiment_config_path.write_text(
    json.dumps(
        lr_experiment_configuration,
        indent=2,
    ),
    encoding="utf-8",
)


# -------------------------------------------------------------
# Display the loaded data summary.
# -------------------------------------------------------------
dataset_summary_records = []

for dataset_role, dataframe in (
    all_dataframes.items()
):
    class_counts = (
        dataframe["label"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    summary_record = {
        "dataset_role": dataset_role,
        "row_count": len(dataframe),
        "negative_count": int(
            class_counts.loc[0]
        ),
        "positive_count": int(
            class_counts.loc[1]
        ),
        "positive_rate": float(
            class_counts.loc[1]
            / len(dataframe)
        ),
        "unique_record_ids": int(
            dataframe[
                "record_id"
            ].nunique()
        ),
        "unique_text_groups": int(
            dataframe[
                "text_sha256"
            ].nunique()
        ),
    }

    if "membership_label" in (
        dataframe.columns
    ):
        summary_record[
            "member_count"
        ] = int(
            (
                dataframe[
                    "membership_label"
                ]
                == 1
            ).sum()
        )

        summary_record[
            "nonmember_count"
        ] = int(
            (
                dataframe[
                    "membership_label"
                ]
                == 0
            ).sum()
        )
    else:
        summary_record["member_count"] = np.nan
        summary_record[
            "nonmember_count"
        ] = np.nan

    dataset_summary_records.append(
        summary_record
    )

lr_dataset_summary = pd.DataFrame(
    dataset_summary_records
)

display(
    lr_dataset_summary.round(6)
)

configuration_display = pd.DataFrame(
    [
        {
            "parameter": "C values",
            "value": str(LR_C_VALUES),
        },
        {
            "parameter": "TF-IDF n-grams",
            "value": str(
                TFIDF_SETTINGS[
                    "ngram_range"
                ]
            ),
        },
        {
            "parameter": "TF-IDF max features",
            "value": (
                TFIDF_SETTINGS[
                    "max_features"
                ]
            ),
        },
        {
            "parameter": "LR solver",
            "value": (
                LOGISTIC_REGRESSION_SETTINGS[
                    "solver"
                ]
            ),
        },
        {
            "parameter": "Model seed",
            "value": MODEL_SEED,
        },
        {
            "parameter": "Split bundle SHA-256",
            "value": split_bundle_sha256,
        },
    ]
)

display(configuration_display)

print(
    "Corrected SST-2 manifests loaded and validated."
)

print(
    "Experiment configuration saved to:\n"
    f"{lr_experiment_config_path}"
)


import hashlib

import joblib

from sklearn.feature_extraction.text import TfidfVectorizer


# -------------------------------------------------------------
# Prepare text arrays.
# -------------------------------------------------------------
target_train_texts = (
    target_train_df["sentence"]
    .astype(str)
    .tolist()
)

model_validation_texts = (
    model_validation_df["sentence"]
    .astype(str)
    .tolist()
)

final_utility_test_texts = (
    final_utility_test_df["sentence"]
    .astype(str)
    .tolist()
)

attack_calibration_texts = (
    attack_calibration_df["sentence"]
    .astype(str)
    .tolist()
)

attack_test_texts = (
    attack_test_df["sentence"]
    .astype(str)
    .tolist()
)


# -------------------------------------------------------------
# Prepare target labels and membership labels.
# -------------------------------------------------------------
y_target_train = (
    target_train_df["label"]
    .to_numpy(dtype=np.int64)
)

y_model_validation = (
    model_validation_df["label"]
    .to_numpy(dtype=np.int64)
)

y_final_utility_test = (
    final_utility_test_df["label"]
    .to_numpy(dtype=np.int64)
)

y_attack_calibration = (
    attack_calibration_df["label"]
    .to_numpy(dtype=np.int64)
)

y_attack_test = (
    attack_test_df["label"]
    .to_numpy(dtype=np.int64)
)

membership_attack_calibration = (
    attack_calibration_df[
        "membership_label"
    ]
    .to_numpy(dtype=np.int64)
)

membership_attack_test = (
    attack_test_df[
        "membership_label"
    ]
    .to_numpy(dtype=np.int64)
)


# -------------------------------------------------------------
# Fit TF-IDF only on target-training text.
# -------------------------------------------------------------
tfidf_vectorizer = TfidfVectorizer(
    lowercase=TFIDF_SETTINGS[
        "lowercase"
    ],
    stop_words=TFIDF_SETTINGS[
        "stop_words"
    ],
    ngram_range=tuple(
        TFIDF_SETTINGS[
            "ngram_range"
        ]
    ),
    min_df=TFIDF_SETTINGS[
        "min_df"
    ],
    max_features=TFIDF_SETTINGS[
        "max_features"
    ],
)

X_target_train = (
    tfidf_vectorizer.fit_transform(
        target_train_texts
    )
)


# -------------------------------------------------------------
# Transform every other dataset using the fixed vocabulary.
# -------------------------------------------------------------
X_model_validation = (
    tfidf_vectorizer.transform(
        model_validation_texts
    )
)

X_final_utility_test = (
    tfidf_vectorizer.transform(
        final_utility_test_texts
    )
)

X_attack_calibration = (
    tfidf_vectorizer.transform(
        attack_calibration_texts
    )
)

X_attack_test = (
    tfidf_vectorizer.transform(
        attack_test_texts
    )
)


# -------------------------------------------------------------
# Validate the fitted vocabulary.
# -------------------------------------------------------------
vocabulary_size = len(
    tfidf_vectorizer.vocabulary_
)

assert vocabulary_size > 0, (
    "The fitted TF-IDF vocabulary is empty."
)

assert vocabulary_size <= (
    TFIDF_SETTINGS["max_features"]
), (
    "The fitted vocabulary exceeds max_features."
)


# -------------------------------------------------------------
# Validate matrix dimensions and numerical values.
# -------------------------------------------------------------
expected_matrix_rows = {
    "target_train": 52_349,
    "model_validation": 5_000,
    "final_utility_test": 872,
    "attack_calibration": 10_000,
    "attack_test": 10_000,
}

feature_matrices = {
    "target_train": X_target_train,
    "model_validation": (
        X_model_validation
    ),
    "final_utility_test": (
        X_final_utility_test
    ),
    "attack_calibration": (
        X_attack_calibration
    ),
    "attack_test": X_attack_test,
}

for matrix_name, feature_matrix in (
    feature_matrices.items()
):
    assert feature_matrix.shape[0] == (
        expected_matrix_rows[
            matrix_name
        ]
    ), (
        f"{matrix_name} has an unexpected "
        "number of rows."
    )

    assert feature_matrix.shape[1] == (
        vocabulary_size
    ), (
        f"{matrix_name} does not use the "
        "shared TF-IDF feature dimension."
    )

    assert np.isfinite(
        feature_matrix.data
    ).all(), (
        f"{matrix_name} contains non-finite "
        "TF-IDF values."
    )


# -------------------------------------------------------------
# Validate labels and membership arrays.
# -------------------------------------------------------------
assert len(y_target_train) == (
    X_target_train.shape[0]
)

assert len(y_model_validation) == (
    X_model_validation.shape[0]
)

assert len(y_final_utility_test) == (
    X_final_utility_test.shape[0]
)

assert len(y_attack_calibration) == (
    X_attack_calibration.shape[0]
)

assert len(y_attack_test) == (
    X_attack_test.shape[0]
)

assert set(
    np.unique(y_target_train)
) == {0, 1}

assert set(
    np.unique(y_model_validation)
) == {0, 1}

assert set(
    np.unique(y_final_utility_test)
) == {0, 1}

assert set(
    np.unique(y_attack_calibration)
) == {0, 1}

assert set(
    np.unique(y_attack_test)
) == {0, 1}

assert set(
    np.unique(
        membership_attack_calibration
    )
) == {0, 1}

assert set(
    np.unique(
        membership_attack_test
    )
) == {0, 1}


# -------------------------------------------------------------
# Create feature-matrix diagnostics.
# -------------------------------------------------------------
matrix_summary_records = []

for matrix_name, feature_matrix in (
    feature_matrices.items()
):
    row_nonzero_counts = np.diff(
        feature_matrix.indptr
    )

    zero_vector_count = int(
        (row_nonzero_counts == 0).sum()
    )

    total_possible_values = (
        feature_matrix.shape[0]
        * feature_matrix.shape[1]
    )

    matrix_density = float(
        feature_matrix.nnz
        / total_possible_values
    )

    matrix_summary_records.append(
        {
            "dataset_role": matrix_name,
            "row_count": (
                feature_matrix.shape[0]
            ),
            "feature_count": (
                feature_matrix.shape[1]
            ),
            "nonzero_value_count": int(
                feature_matrix.nnz
            ),
            "matrix_density": (
                matrix_density
            ),
            "zero_vector_count": (
                zero_vector_count
            ),
            "zero_vector_rate": float(
                zero_vector_count
                / feature_matrix.shape[0]
            ),
            "mean_nonzero_features_per_record": (
                float(
                    row_nonzero_counts.mean()
                )
            ),
            "maximum_nonzero_features_per_record": (
                int(
                    row_nonzero_counts.max()
                )
            ),
        }
    )

tfidf_matrix_summary = pd.DataFrame(
    matrix_summary_records
)

display(
    tfidf_matrix_summary.round(8)
)


# -------------------------------------------------------------
# Inspect and fingerprint the fitted vocabulary.
# -------------------------------------------------------------
feature_names = (
    tfidf_vectorizer
    .get_feature_names_out()
)

feature_name_checksum = hashlib.sha256(
    "\n".join(
        feature_names.tolist()
    ).encode("utf-8")
).hexdigest()

vocabulary_preview = pd.DataFrame(
    {
        "feature_index": np.arange(
            min(
                30,
                len(feature_names),
            )
        ),
        "feature_name": (
            feature_names[:30]
        ),
    }
)

display(vocabulary_preview)

print(
    "Fitted TF-IDF vocabulary size:",
    vocabulary_size,
)

print(
    "TF-IDF feature-name SHA-256:",
    feature_name_checksum,
)


# -------------------------------------------------------------
# Save the fitted TF-IDF vectorizer.
# -------------------------------------------------------------
tfidf_vectorizer_path = (
    lr_model_artifacts_directory
    / "sst2_tfidf_vectorizer.joblib"
)

joblib.dump(
    tfidf_vectorizer,
    tfidf_vectorizer_path,
)

assert tfidf_vectorizer_path.exists(), (
    "The serialized TF-IDF vectorizer was not saved."
)


# -------------------------------------------------------------
# Reload the serialized vectorizer.
# -------------------------------------------------------------
reloaded_tfidf_vectorizer = (
    joblib.load(
        tfidf_vectorizer_path
    )
)


# -------------------------------------------------------------
# Reproduce a sample feature matrix after reloading.
# -------------------------------------------------------------
sample_size_for_reload_check = 100

original_sample_matrix = (
    X_target_train[
        :sample_size_for_reload_check
    ]
    .tocsr()
)

reloaded_sample_matrix = (
    reloaded_tfidf_vectorizer
    .transform(
        target_train_texts[
            :sample_size_for_reload_check
        ]
    )
    .tocsr()
)


# -------------------------------------------------------------
# Validate matrix dimensions after serialization.
# -------------------------------------------------------------
assert (
    original_sample_matrix.shape
    == reloaded_sample_matrix.shape
), (
    "The reloaded vectorizer produced a matrix "
    "with a different shape."
)


# -------------------------------------------------------------
# Validate numerical equivalence using a strict tolerance.
# -------------------------------------------------------------
serialization_difference = (
    original_sample_matrix
    - reloaded_sample_matrix
).tocsr()

# Remove explicitly stored exact zeros.
serialization_difference.eliminate_zeros()

if serialization_difference.nnz == 0:
    maximum_absolute_serialization_difference = 0.0
else:
    maximum_absolute_serialization_difference = float(
        np.max(
            np.abs(
                serialization_difference.data
            )
        )
    )

SERIALIZATION_TOLERANCE = 1e-12

assert (
    maximum_absolute_serialization_difference
    <= SERIALIZATION_TOLERANCE
), (
    "The reloaded vectorizer produced numerical "
    "differences larger than the permitted tolerance. "
    f"Maximum difference: "
    f"{maximum_absolute_serialization_difference}; "
    f"tolerance: {SERIALIZATION_TOLERANCE}"
)


# -------------------------------------------------------------
# Validate the ordered vocabulary after serialization.
# -------------------------------------------------------------
reloaded_feature_names = (
    reloaded_tfidf_vectorizer
    .get_feature_names_out()
)

assert (
    reloaded_feature_names.tolist()
    == feature_names.tolist()
), (
    "The reloaded vectorizer vocabulary differs "
    "from the original vocabulary."
)

print(
    "Stored nonzero differences after reloading:",
    serialization_difference.nnz,
)

print(
    "Maximum absolute serialization difference:",
    maximum_absolute_serialization_difference,
)

print(
    "Serialization tolerance:",
    SERIALIZATION_TOLERANCE,
)

print(
    "Serialized vectorizer vocabulary validation:",
    "passed",
)


# -------------------------------------------------------------
# Save TF-IDF matrix diagnostics.
# -------------------------------------------------------------
tfidf_summary_path = (
    lr_results_directory
    / "sst2_tfidf_matrix_summary.csv"
)

tfidf_matrix_summary.to_csv(
    tfidf_summary_path,
    index=False,
)


# -------------------------------------------------------------
# Save TF-IDF metadata.
# -------------------------------------------------------------
tfidf_metadata_path = (
    lr_results_directory
    / "sst2_tfidf_metadata.json"
)

tfidf_metadata = {
    "fitted_on_dataset_role": (
        "target_train"
    ),
    "fitted_record_count": int(
        len(target_train_df)
    ),
    "vocabulary_size": int(
        vocabulary_size
    ),
    "feature_name_sha256": (
        feature_name_checksum
    ),
    "vectorizer_path": str(
        tfidf_vectorizer_path
    ),
    "tfidf_settings": (
        TFIDF_SETTINGS
    ),
    "matrix_shapes": {
        matrix_name: [
            int(feature_matrix.shape[0]),
            int(feature_matrix.shape[1]),
        ]
        for matrix_name, feature_matrix
        in feature_matrices.items()
    },
    "zero_vector_counts": {
        row["dataset_role"]: int(
            row["zero_vector_count"]
        )
        for row in matrix_summary_records
    },
    "split_bundle_sha256": (
        split_bundle_sha256
    ),
    "serialization_validation": (
        "passed_with_numeric_tolerance"
    ),
    "serialization_sample_size": int(
        sample_size_for_reload_check
    ),
    "serialization_tolerance": float(
        SERIALIZATION_TOLERANCE
    ),
    "maximum_absolute_serialization_difference": float(
        maximum_absolute_serialization_difference
    ),
    "stored_nonzero_serialization_differences": int(
        serialization_difference.nnz
    ),
    "vocabulary_validation": (
        "passed"
    ),
}

tfidf_metadata_path.write_text(
    json.dumps(
        tfidf_metadata,
        indent=2,
    ),
    encoding="utf-8",
)

assert tfidf_summary_path.exists()
assert tfidf_metadata_path.exists()


# -------------------------------------------------------------
# Final Step 3 status.
# -------------------------------------------------------------
print(
    "The shared TF-IDF representation was "
    "fitted and validated successfully."
)

print(
    "Serialized vectorizer saved to:\n"
    f"{tfidf_vectorizer_path}"
)

print(
    "TF-IDF matrix summary saved to:\n"
    f"{tfidf_summary_path}"
)

print(
    "TF-IDF metadata saved to:\n"
    f"{tfidf_metadata_path}"
)


import time
import warnings

from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    log_loss,
)

from attack_scores import true_label_probabilities


# -------------------------------------------------------------
# Define reusable utility-evaluation logic.
# -------------------------------------------------------------
def evaluate_model_utility(
    model,
    feature_matrix,
    true_labels,
    dataset_role,
):
    """
    Evaluate one fitted binary classifier on one dataset.
    """
    predictions = model.predict(
        feature_matrix
    ).astype(np.int64)

    probabilities = model.predict_proba(
        feature_matrix
    ).astype(np.float64)

    assert probabilities.shape == (
        len(true_labels),
        2,
    ), (
        f"{dataset_role}: unexpected probability shape."
    )

    assert np.isfinite(
        probabilities
    ).all(), (
        f"{dataset_role}: probabilities contain "
        "non-finite values."
    )

    assert np.allclose(
        probabilities.sum(axis=1),
        1.0,
        atol=1e-8,
        rtol=0.0,
    ), (
        f"{dataset_role}: probability rows do not "
        "sum to one."
    )

    assert set(
        np.unique(predictions)
    ).issubset({0, 1})

    true_probabilities = (
        true_label_probabilities(
            probabilities=probabilities,
            true_labels=true_labels,
        )
    )

    utility_metrics = {
        "dataset_role": dataset_role,
        "row_count": int(
            len(true_labels)
        ),
        "accuracy": float(
            accuracy_score(
                true_labels,
                predictions,
            )
        ),
        "macro_f1": float(
            f1_score(
                true_labels,
                predictions,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                true_labels,
                predictions,
                average="weighted",
                zero_division=0,
            )
        ),
        "cross_entropy_loss": float(
            log_loss(
                true_labels,
                probabilities,
                labels=[0, 1],
            )
        ),
        "mean_true_label_probability": float(
            np.mean(
                true_probabilities
            )
        ),
        "predicted_positive_rate": float(
            np.mean(
                predictions == 1
            )
        ),
        "correct_count": int(
            np.sum(
                predictions
                == true_labels
            )
        ),
        "incorrect_count": int(
            np.sum(
                predictions
                != true_labels
            )
        ),
    }

    record_outputs = {
        "predictions": predictions,
        "probabilities": probabilities,
        "true_label_probabilities": (
            true_probabilities
        ),
    }

    return utility_metrics, record_outputs


# -------------------------------------------------------------
# Define the three utility-evaluation datasets.
# -------------------------------------------------------------
utility_datasets = {
    "target_train": {
        "X": X_target_train,
        "y": y_target_train,
    },
    "model_validation": {
        "X": X_model_validation,
        "y": y_model_validation,
    },
    "final_utility_test": {
        "X": X_final_utility_test,
        "y": y_final_utility_test,
    },
}


# -------------------------------------------------------------
# Train all four Logistic Regression configurations.
# -------------------------------------------------------------
trained_lr_models = {}
lr_utility_record_outputs = {}

model_summary_records = []
utility_metric_records = []

for c_value in LR_C_VALUES:
    experiment_id = (
        "sst2_lr_"
        + str(c_value).replace(".", "_")
        + "_seed42"
    )

    print(
        f"Training {experiment_id}..."
    )

    logistic_regression_model = (
        LogisticRegression(
            C=c_value,
            penalty="l2",
            solver=(
                LOGISTIC_REGRESSION_SETTINGS[
                    "solver"
                ]
            ),
            max_iter=(
                LOGISTIC_REGRESSION_SETTINGS[
                    "max_iter"
                ]
            ),
            random_state=(
                LOGISTIC_REGRESSION_SETTINGS[
                    "random_state"
                ]
            ),
        )
    )

    training_start_time = (
        time.perf_counter()
    )

    with warnings.catch_warnings(
        record=True
    ) as captured_warnings:
        warnings.simplefilter(
            "always",
            ConvergenceWarning,
        )

        logistic_regression_model.fit(
            X_target_train,
            y_target_train,
        )

    training_seconds = float(
        time.perf_counter()
        - training_start_time
    )

    convergence_warnings = [
        warning
        for warning in captured_warnings
        if issubclass(
            warning.category,
            ConvergenceWarning,
        )
    ]

    convergence_warning_count = len(
        convergence_warnings
    )

    maximum_iterations_used = int(
        np.max(
            logistic_regression_model.n_iter_
        )
    )

    converged_without_warning = (
        convergence_warning_count == 0
    )

    assert (
        logistic_regression_model
        .classes_
        .tolist()
        == [0, 1]
    ), (
        f"{experiment_id}: unexpected model classes."
    )

    coefficient_l2_norm = float(
        np.linalg.norm(
            logistic_regression_model.coef_
        )
    )

    intercept_value = float(
        logistic_regression_model
        .intercept_[0]
    )

    # Kept in memory for the later steps.
    trained_lr_models[
        experiment_id
    ] = logistic_regression_model

    lr_utility_record_outputs[
        experiment_id
    ] = {}

    experiment_utility_rows = []

    for dataset_role, dataset_objects in (
        utility_datasets.items()
    ):
        utility_metrics, record_outputs = (
            evaluate_model_utility(
                model=(
                    logistic_regression_model
                ),
                feature_matrix=(
                    dataset_objects["X"]
                ),
                true_labels=(
                    dataset_objects["y"]
                ),
                dataset_role=dataset_role,
            )
        )

        utility_metrics.update(
            {
                "experiment_id": (
                    experiment_id
                ),
                "model_family": (
                    "Logistic Regression"
                ),
                "c_value": float(
                    c_value
                ),
                "model_seed": (
                    MODEL_SEED
                ),
            }
        )

        experiment_utility_rows.append(
            utility_metrics
        )

        utility_metric_records.append(
            utility_metrics
        )

        lr_utility_record_outputs[
            experiment_id
        ][dataset_role] = (
            record_outputs
        )

    experiment_utility_df = (
        pd.DataFrame(
            experiment_utility_rows
        )
        .set_index("dataset_role")
    )

    train_accuracy = float(
        experiment_utility_df.loc[
            "target_train",
            "accuracy",
        ]
    )

    validation_accuracy = float(
        experiment_utility_df.loc[
            "model_validation",
            "accuracy",
        ]
    )

    final_test_accuracy = float(
        experiment_utility_df.loc[
            "final_utility_test",
            "accuracy",
        ]
    )

    train_macro_f1 = float(
        experiment_utility_df.loc[
            "target_train",
            "macro_f1",
        ]
    )

    validation_macro_f1 = float(
        experiment_utility_df.loc[
            "model_validation",
            "macro_f1",
        ]
    )

    final_test_macro_f1 = float(
        experiment_utility_df.loc[
            "final_utility_test",
            "macro_f1",
        ]
    )

    train_loss = float(
        experiment_utility_df.loc[
            "target_train",
            "cross_entropy_loss",
        ]
    )

    validation_loss = float(
        experiment_utility_df.loc[
            "model_validation",
            "cross_entropy_loss",
        ]
    )

    final_test_loss = float(
        experiment_utility_df.loc[
            "final_utility_test",
            "cross_entropy_loss",
        ]
    )

    model_summary_records.append(
        {
            "experiment_id": (
                experiment_id
            ),
            "model_family": (
                "Logistic Regression"
            ),
            "c_value": float(
                c_value
            ),
            "model_seed": (
                MODEL_SEED
            ),
            "training_seconds": (
                training_seconds
            ),
            "maximum_iterations_used": (
                maximum_iterations_used
            ),
            "convergence_warning_count": (
                convergence_warning_count
            ),
            "converged_without_warning": (
                converged_without_warning
            ),
            "coefficient_l2_norm": (
                coefficient_l2_norm
            ),
            "intercept": (
                intercept_value
            ),

            "train_accuracy": (
                train_accuracy
            ),
            "validation_accuracy": (
                validation_accuracy
            ),
            "final_test_accuracy": (
                final_test_accuracy
            ),
            "train_validation_accuracy_gap": (
                train_accuracy
                - validation_accuracy
            ),
            "train_final_test_accuracy_gap": (
                train_accuracy
                - final_test_accuracy
            ),

            "train_macro_f1": (
                train_macro_f1
            ),
            "validation_macro_f1": (
                validation_macro_f1
            ),
            "final_test_macro_f1": (
                final_test_macro_f1
            ),
            "train_validation_macro_f1_gap": (
                train_macro_f1
                - validation_macro_f1
            ),
            "train_final_test_macro_f1_gap": (
                train_macro_f1
                - final_test_macro_f1
            ),

            "train_cross_entropy_loss": (
                train_loss
            ),
            "validation_cross_entropy_loss": (
                validation_loss
            ),
            "final_test_cross_entropy_loss": (
                final_test_loss
            ),
            "validation_train_loss_gap": (
                validation_loss
                - train_loss
            ),
            "final_test_train_loss_gap": (
                final_test_loss
                - train_loss
            ),
        }
    )

    # Save the fitted model.
    model_output_path = (
        lr_model_artifacts_directory
        / (
            experiment_id
            + ".joblib"
        )
    )

    joblib.dump(
        logistic_regression_model,
        model_output_path,
    )

    assert model_output_path.exists()

    print(
        f"Completed {experiment_id} in "
        f"{training_seconds:.3f} seconds."
    )


# -------------------------------------------------------------
# Consolidate utility results.
# -------------------------------------------------------------
lr_utility_metrics_long = (
    pd.DataFrame(
        utility_metric_records
    )
)

lr_model_utility_summary = (
    pd.DataFrame(
        model_summary_records
    )
    .sort_values(
        by="c_value"
    )
    .reset_index(drop=True)
)


# -------------------------------------------------------------
# Validate the sweep structure.
# -------------------------------------------------------------
assert len(
    lr_model_utility_summary
) == len(LR_C_VALUES)

assert len(
    lr_utility_metrics_long
) == (
    len(LR_C_VALUES)
    * len(utility_datasets)
)

assert set(
    lr_model_utility_summary[
        "c_value"
    ]
) == set(LR_C_VALUES)

assert set(
    lr_utility_metrics_long[
        "dataset_role"
    ]
) == set(
    utility_datasets.keys()
)

assert (
    lr_model_utility_summary[
        "converged_without_warning"
    ]
    .all()
), (
    "At least one Logistic Regression model "
    "generated a convergence warning."
)


# -------------------------------------------------------------
# Save consolidated utility results.
# -------------------------------------------------------------
lr_utility_long_path = (
    lr_results_directory
    / "sst2_lr_utility_metrics_long.csv"
)

lr_utility_summary_path = (
    lr_results_directory
    / "sst2_lr_utility_summary.csv"
)

lr_utility_metrics_long.to_csv(
    lr_utility_long_path,
    index=False,
)

lr_model_utility_summary.to_csv(
    lr_utility_summary_path,
    index=False,
)


# -------------------------------------------------------------
# Display the principal utility comparison.
# -------------------------------------------------------------
utility_display_columns = [
    "c_value",
    "training_seconds",
    "maximum_iterations_used",
    "converged_without_warning",
    "coefficient_l2_norm",
    "train_accuracy",
    "validation_accuracy",
    "final_test_accuracy",
    "train_validation_accuracy_gap",
    "train_macro_f1",
    "validation_macro_f1",
    "final_test_macro_f1",
    "train_cross_entropy_loss",
    "validation_cross_entropy_loss",
    "final_test_cross_entropy_loss",
    "validation_train_loss_gap",
]

lr_utility_display = (
    lr_model_utility_summary[
        utility_display_columns
    ]
    .copy()
)

numeric_display_columns = (
    lr_utility_display
    .select_dtypes(
        include=[np.number]
    )
    .columns
)

lr_utility_display[
    numeric_display_columns
] = lr_utility_display[
    numeric_display_columns
].round(6)

display(lr_utility_display)


# -------------------------------------------------------------
# Display validation rankings without selecting a winner yet.
# -------------------------------------------------------------
validation_ranking = (
    lr_model_utility_summary[
        [
            "c_value",
            "validation_accuracy",
            "validation_macro_f1",
            "validation_cross_entropy_loss",
            "train_validation_accuracy_gap",
            "validation_train_loss_gap",
        ]
    ]
    .sort_values(
        by=[
            "validation_macro_f1",
            "validation_accuracy",
        ],
        ascending=[
            False,
            False,
        ],
    )
    .reset_index(drop=True)
)

display(
    validation_ranking.round(6)
)


# -------------------------------------------------------------
# Final status.
# -------------------------------------------------------------
print(
    "All four Logistic Regression configurations "
    "were trained and evaluated successfully."
)

print(
    "Utility metrics saved to:\n"
    f"{lr_utility_long_path}"
)

print(
    "Utility summary saved to:\n"
    f"{lr_utility_summary_path}"
)

print(
    "Serialized models saved under:\n"
    f"{lr_model_artifacts_directory}"
)


from attack_scores import (
    build_base_attack_score_frame,
    class_conditional_loss_scores,
    fit_class_conditional_loss_reference,
)


# -------------------------------------------------------------
# Define helper functions.
# -------------------------------------------------------------
def build_experiment_id(
    c_value,
):
    """
    Reproduce the experiment identifiers used in Step 4.
    """
    return (
        "sst2_lr_"
        + str(c_value).replace(".", "_")
        + "_seed42"
    )


def generate_attack_score_output(
    model,
    feature_matrix,
    manifest,
    experiment_id,
    c_value,
    attack_stage,
):
    """
    Generate probabilities, losses, and base membership
    scores while retaining the manifest record order.
    """
    probabilities = model.predict_proba(
        feature_matrix
    ).astype(np.float64)

    assert probabilities.shape == (
        len(manifest),
        2,
    ), (
        f"{experiment_id}, {attack_stage}: "
        "unexpected probability-matrix shape."
    )

    base_scores = build_base_attack_score_frame(
        probabilities=probabilities,
        true_labels=(
            manifest["label"]
            .to_numpy(dtype=np.int64)
        ),
    )

    manifest_reset = (
        manifest
        .reset_index(drop=True)
        .copy()
    )

    assert np.array_equal(
        base_scores[
            "true_label"
        ].to_numpy(dtype=np.int64),
        manifest_reset[
            "label"
        ].to_numpy(dtype=np.int64),
    )

    # The manifest already contains the target label.
    base_scores = base_scores.drop(
        columns=["true_label"]
    )

    output = pd.concat(
        [
            manifest_reset,
            base_scores,
        ],
        axis=1,
    )

    output["experiment_id"] = experiment_id
    output["model_family"] = (
        "Logistic Regression"
    )
    output["c_value"] = float(
        c_value
    )
    output["model_seed"] = MODEL_SEED

    return output


# -------------------------------------------------------------
# Generate score files for all four configurations.
# -------------------------------------------------------------
lr_attack_score_outputs = {}
lr_class_conditional_references = {}

score_generation_summary_records = []
class_reference_summary_parts = []

for c_value in LR_C_VALUES:
    experiment_id = build_experiment_id(
        c_value
    )

    print(
        f"Generating attack scores for "
        f"{experiment_id}..."
    )

    assert experiment_id in trained_lr_models, (
        f"The fitted model is missing for {experiment_id}."
    )

    model = trained_lr_models[
        experiment_id
    ]

    # ---------------------------------------------------------
    # Generate base scores for calibration and test records.
    # ---------------------------------------------------------
    calibration_output = (
        generate_attack_score_output(
            model=model,
            feature_matrix=(
                X_attack_calibration
            ),
            manifest=(
                attack_calibration_df
            ),
            experiment_id=experiment_id,
            c_value=c_value,
            attack_stage="calibration",
        )
    )

    test_output = (
        generate_attack_score_output(
            model=model,
            feature_matrix=(
                X_attack_test
            ),
            manifest=attack_test_df,
            experiment_id=experiment_id,
            c_value=c_value,
            attack_stage="test",
        )
    )

    # ---------------------------------------------------------
    # Fit references using calibration nonmembers only.
    # ---------------------------------------------------------
    class_reference = (
        fit_class_conditional_loss_reference(
            losses=calibration_output[
                "per_example_loss"
            ],
            true_labels=calibration_output[
                "label"
            ],
            membership_labels=(
                calibration_output[
                    "membership_label"
                ]
            ),
            reference_membership_label=0,
        )
    )

    class_reference[
        "experiment_id"
    ] = experiment_id

    class_reference["model_family"] = (
        "Logistic Regression"
    )

    class_reference["c_value"] = float(
        c_value
    )

    class_reference["model_seed"] = (
        MODEL_SEED
    )

    # ---------------------------------------------------------
    # Apply the same fixed reference to both stages.
    # ---------------------------------------------------------
    calibration_output[
        "score_class_conditional_loss"
    ] = class_conditional_loss_scores(
        losses=calibration_output[
            "per_example_loss"
        ],
        true_labels=calibration_output[
            "label"
        ],
        reference_table=class_reference,
    )

    test_output[
        "score_class_conditional_loss"
    ] = class_conditional_loss_scores(
        losses=test_output[
            "per_example_loss"
        ],
        true_labels=test_output[
            "label"
        ],
        reference_table=class_reference,
    )

    # ---------------------------------------------------------
    # Validate record counts and identities.
    # ---------------------------------------------------------
    assert len(calibration_output) == 10_000
    assert len(test_output) == 10_000

    assert calibration_output[
        "record_id"
    ].is_unique

    assert test_output[
        "record_id"
    ].is_unique

    assert calibration_output[
        "record_id"
    ].tolist() == (
        attack_calibration_df[
            "record_id"
        ].tolist()
    )

    assert test_output[
        "record_id"
    ].tolist() == (
        attack_test_df[
            "record_id"
        ].tolist()
    )

    # ---------------------------------------------------------
    # Validate membership and class distributions.
    # ---------------------------------------------------------
    for stage_name, stage_output in {
        "calibration": calibration_output,
        "test": test_output,
    }.items():
        membership_counts = (
            stage_output[
                "membership_label"
            ]
            .value_counts()
            .reindex(
                [0, 1],
                fill_value=0,
            )
            .to_dict()
        )

        assert membership_counts == {
            0: 5_000,
            1: 5_000,
        }

        class_match = pd.crosstab(
            stage_output[
                "membership_label"
            ],
            stage_output["label"],
        ).reindex(
            index=[0, 1],
            columns=[0, 1],
            fill_value=0,
        )

        assert class_match.loc[0].equals(
            class_match.loc[1]
        ), (
            f"{experiment_id}, {stage_name}: "
            "target classes are not matched."
        )

    # ---------------------------------------------------------
    # Validate probability, loss, and attack-score fields.
    # ---------------------------------------------------------
    score_columns = [
        "prob_class_0",
        "prob_class_1",
        "true_label_probability",
        "per_example_loss",
        "score_loss",
        "score_max_confidence",
        "prediction_entropy",
        "score_negative_entropy",
        "score_class_conditional_loss",
    ]

    for stage_name, stage_output in {
        "calibration": calibration_output,
        "test": test_output,
    }.items():
        assert (
            stage_output[
                score_columns
            ]
            .notna()
            .all()
            .all()
        ), (
            f"{experiment_id}, {stage_name}: "
            "missing score values."
        )

        assert np.isfinite(
            stage_output[
                score_columns
            ].to_numpy(dtype=float)
        ).all(), (
            f"{experiment_id}, {stage_name}: "
            "non-finite score values."
        )

        probability_sums = (
            stage_output[
                [
                    "prob_class_0",
                    "prob_class_1",
                ]
            ]
            .sum(axis=1)
            .to_numpy(dtype=float)
        )

        assert np.allclose(
            probability_sums,
            1.0,
            atol=1e-8,
            rtol=0.0,
        )

        assert np.allclose(
            stage_output[
                "score_loss"
            ].to_numpy(dtype=float),
            -stage_output[
                "per_example_loss"
            ].to_numpy(dtype=float),
            atol=1e-12,
            rtol=0.0,
        )

        assert np.allclose(
            stage_output[
                "score_negative_entropy"
            ].to_numpy(dtype=float),
            -stage_output[
                "prediction_entropy"
            ].to_numpy(dtype=float),
            atol=1e-12,
            rtol=0.0,
        )

        predicted_from_probabilities = (
            np.argmax(
                stage_output[
                    [
                        "prob_class_0",
                        "prob_class_1",
                    ]
                ].to_numpy(dtype=float),
                axis=1,
            )
        )

        assert np.array_equal(
            predicted_from_probabilities,
            stage_output[
                "predicted_label"
            ].to_numpy(dtype=int),
        )

    # ---------------------------------------------------------
    # Validate the class-conditional reference source.
    # ---------------------------------------------------------
    expected_reference_counts = {
        0: 2_211,
        1: 2_789,
    }

    actual_reference_counts = {
        int(row["class_label"]): int(
            row["reference_count"]
        )
        for _, row in (
            class_reference.iterrows()
        )
    }

    assert actual_reference_counts == (
        expected_reference_counts
    )

    assert (
        class_reference[
            "reference_membership_label"
        ]
        == 0
    ).all()

    # Calibration nonmembers should have approximately
    # zero mean standardized score within each class.
    calibration_nonmembers = (
        calibration_output.loc[
            calibration_output[
                "membership_label"
            ]
            == 0
        ]
    )

    reference_score_means = (
        calibration_nonmembers
        .groupby("label")[
            "score_class_conditional_loss"
        ]
        .mean()
    )

    assert np.allclose(
        reference_score_means.to_numpy(
            dtype=float
        ),
        0.0,
        atol=1e-12,
        rtol=0.0,
    )

    # ---------------------------------------------------------
    # Save record-level outputs and reference statistics.
    # ---------------------------------------------------------
    calibration_output_path = (
        lr_record_outputs_directory
        / (
            experiment_id
            + "_attack_calibration_scores.csv"
        )
    )

    test_output_path = (
        lr_record_outputs_directory
        / (
            experiment_id
            + "_attack_test_scores.csv"
        )
    )

    class_reference_path = (
        lr_record_outputs_directory
        / (
            experiment_id
            + "_class_conditional_reference.csv"
        )
    )

    calibration_output.to_csv(
        calibration_output_path,
        index=False,
    )

    test_output.to_csv(
        test_output_path,
        index=False,
    )

    class_reference.to_csv(
        class_reference_path,
        index=False,
    )

    assert calibration_output_path.exists()
    assert test_output_path.exists()
    assert class_reference_path.exists()

    # Kept in memory for the later steps.
    lr_attack_score_outputs[
        experiment_id
    ] = {
        "calibration": calibration_output,
        "test": test_output,
    }

    lr_class_conditional_references[
        experiment_id
    ] = class_reference

    class_reference_summary_parts.append(
        class_reference.copy()
    )

    # ---------------------------------------------------------
    # Create concise stage-level diagnostics.
    # ---------------------------------------------------------
    for stage_name, stage_output in {
        "calibration": calibration_output,
        "test": test_output,
    }.items():
        for membership_value, membership_name in [
            (0, "nonmember"),
            (1, "member"),
        ]:
            membership_subset = (
                stage_output.loc[
                    stage_output[
                        "membership_label"
                    ]
                    == membership_value
                ]
            )

            score_generation_summary_records.append(
                {
                    "experiment_id": (
                        experiment_id
                    ),
                    "model_family": (
                        "Logistic Regression"
                    ),
                    "c_value": float(
                        c_value
                    ),
                    "model_seed": (
                        MODEL_SEED
                    ),
                    "attack_stage": (
                        stage_name
                    ),
                    "membership_label": int(
                        membership_value
                    ),
                    "membership_status": (
                        membership_name
                    ),
                    "record_count": len(
                        membership_subset
                    ),
                    "mean_loss": float(
                        membership_subset[
                            "per_example_loss"
                        ].mean()
                    ),
                    "mean_global_loss_score": float(
                        membership_subset[
                            "score_loss"
                        ].mean()
                    ),
                    "mean_maximum_confidence_score": float(
                        membership_subset[
                            "score_max_confidence"
                        ].mean()
                    ),
                    "mean_class_conditional_loss_score": float(
                        membership_subset[
                            "score_class_conditional_loss"
                        ].mean()
                    ),
                    "mean_prediction_entropy": float(
                        membership_subset[
                            "prediction_entropy"
                        ].mean()
                    ),
                    "accuracy": float(
                        membership_subset[
                            "correct_prediction"
                        ].mean()
                    ),
                }
            )

    print(
        f"Completed attack-score generation for "
        f"{experiment_id}."
    )


# -------------------------------------------------------------
# Consolidate the score-generation diagnostics.
# -------------------------------------------------------------
lr_attack_score_generation_summary = (
    pd.DataFrame(
        score_generation_summary_records
    )
    .sort_values(
        by=[
            "c_value",
            "attack_stage",
            "membership_label",
        ]
    )
    .reset_index(drop=True)
)

lr_class_conditional_reference_summary = (
    pd.concat(
        class_reference_summary_parts,
        ignore_index=True,
    )
    .sort_values(
        by=[
            "c_value",
            "class_label",
        ]
    )
    .reset_index(drop=True)
)


# -------------------------------------------------------------
# Save the consolidated diagnostic tables.
# -------------------------------------------------------------
score_generation_summary_path = (
    lr_results_directory
    / "sst2_lr_attack_score_generation_summary.csv"
)

class_reference_summary_path = (
    lr_results_directory
    / "sst2_lr_class_conditional_references.csv"
)

lr_attack_score_generation_summary.to_csv(
    score_generation_summary_path,
    index=False,
)

lr_class_conditional_reference_summary.to_csv(
    class_reference_summary_path,
    index=False,
)


# -------------------------------------------------------------
# Display class-conditional references.
# -------------------------------------------------------------
reference_display_columns = [
    "c_value",
    "class_label",
    "reference_count",
    "reference_loss_mean",
    "reference_loss_standard_deviation",
    "applied_loss_scale",
]

reference_display = (
    lr_class_conditional_reference_summary[
        reference_display_columns
    ]
    .copy()
)

numeric_reference_columns = (
    reference_display
    .select_dtypes(
        include=[np.number]
    )
    .columns
)

reference_display[
    numeric_reference_columns
] = reference_display[
    numeric_reference_columns
].round(6)

display(reference_display)


# -------------------------------------------------------------
# Display member versus nonmember score diagnostics.
# -------------------------------------------------------------
diagnostic_display_columns = [
    "c_value",
    "attack_stage",
    "membership_status",
    "record_count",
    "mean_loss",
    "mean_global_loss_score",
    "mean_maximum_confidence_score",
    "mean_class_conditional_loss_score",
    "mean_prediction_entropy",
    "accuracy",
]

score_diagnostic_display = (
    lr_attack_score_generation_summary[
        diagnostic_display_columns
    ]
    .copy()
)

numeric_diagnostic_columns = (
    score_diagnostic_display
    .select_dtypes(
        include=[np.number]
    )
    .columns
)

score_diagnostic_display[
    numeric_diagnostic_columns
] = score_diagnostic_display[
    numeric_diagnostic_columns
].round(6)

display(score_diagnostic_display)


# -------------------------------------------------------------
# Final status.
# -------------------------------------------------------------
assert len(
    lr_attack_score_outputs
) == len(LR_C_VALUES)

assert len(
    lr_class_conditional_reference_summary
) == (
    len(LR_C_VALUES) * 2
)

assert len(
    lr_attack_score_generation_summary
) == (
    len(LR_C_VALUES)
    * 2
    * 2
)

print(
    "Record-level attack scores were generated "
    "successfully for all four configurations."
)

print(
    "Score-generation summary saved to:\n"
    f"{score_generation_summary_path}"
)

print(
    "Class-conditional reference summary saved to:\n"
    f"{class_reference_summary_path}"
)

print(
    "Record-level score files saved under:\n"
    f"{lr_record_outputs_directory}"
)


import numpy as np
import pandas as pd

from sklearn.metrics import roc_curve

from attack_metrics import (
    bootstrap_auc_confidence_interval,
    evaluate_attack_protocol,
)


# -------------------------------------------------------------
# Define the three principal membership scores.
# -------------------------------------------------------------
ATTACK_SCORE_COLUMNS = {
    "global_loss": "score_loss",
    "maximum_confidence": "score_max_confidence",
    "class_conditional_loss": (
        "score_class_conditional_loss"
    ),
}

ATTACK_DISPLAY_NAMES = {
    "global_loss": "Global loss",
    "maximum_confidence": "Maximum confidence",
    "class_conditional_loss": (
        "Class-conditional loss"
    ),
}


# -------------------------------------------------------------
# Initialize containers for all evaluation outputs.
# -------------------------------------------------------------
privacy_metric_records = []
bootstrap_metric_records = []
threshold_metric_records = []
roc_point_records = []


# -------------------------------------------------------------
# Evaluate every Logistic Regression configuration.
# -------------------------------------------------------------
for c_index, c_value in enumerate(
    LR_C_VALUES
):
    experiment_id = build_experiment_id(
        c_value
    )

    calibration_score_path = (
        lr_record_outputs_directory
        / (
            experiment_id
            + "_attack_calibration_scores.csv"
        )
    )

    test_score_path = (
        lr_record_outputs_directory
        / (
            experiment_id
            + "_attack_test_scores.csv"
        )
    )

    assert calibration_score_path.exists(), (
        "Calibration score file was not found: "
        f"{calibration_score_path}"
    )

    assert test_score_path.exists(), (
        "Test score file was not found: "
        f"{test_score_path}"
    )


    # ---------------------------------------------------------
    # Reload the archived record-level score files.
    # ---------------------------------------------------------
    calibration_scores_df = pd.read_csv(
        calibration_score_path
    )

    test_scores_df = pd.read_csv(
        test_score_path
    )


    # ---------------------------------------------------------
    # Validate archived record counts and identities.
    # ---------------------------------------------------------
    assert len(calibration_scores_df) == 10_000, (
        f"{experiment_id}: calibration file must contain "
        "10,000 records."
    )

    assert len(test_scores_df) == 10_000, (
        f"{experiment_id}: test file must contain "
        "10,000 records."
    )

    assert calibration_scores_df[
        "record_id"
    ].is_unique, (
        f"{experiment_id}: calibration record IDs "
        "are not unique."
    )

    assert test_scores_df[
        "record_id"
    ].is_unique, (
        f"{experiment_id}: test record IDs "
        "are not unique."
    )

    assert (
        calibration_scores_df[
            "record_id"
        ].tolist()
        == attack_calibration_df[
            "record_id"
        ].tolist()
    ), (
        f"{experiment_id}: archived calibration "
        "record order differs from the manifest."
    )

    assert (
        test_scores_df[
            "record_id"
        ].tolist()
        == attack_test_df[
            "record_id"
        ].tolist()
    ), (
        f"{experiment_id}: archived test record "
        "order differs from the manifest."
    )


    # ---------------------------------------------------------
    # Extract membership labels.
    # ---------------------------------------------------------
    calibration_membership_labels = (
        calibration_scores_df[
            "membership_label"
        ]
        .to_numpy(dtype=np.int64)
    )

    test_membership_labels = (
        test_scores_df[
            "membership_label"
        ]
        .to_numpy(dtype=np.int64)
    )

    assert (
        np.bincount(
            calibration_membership_labels,
            minlength=2,
        ).tolist()
        == [5_000, 5_000]
    ), (
        f"{experiment_id}: calibration membership "
        "labels are not balanced."
    )

    assert (
        np.bincount(
            test_membership_labels,
            minlength=2,
        ).tolist()
        == [5_000, 5_000]
    ), (
        f"{experiment_id}: test membership labels "
        "are not balanced."
    )


    # ---------------------------------------------------------
    # Evaluate every membership-attack score.
    # ---------------------------------------------------------
    for attack_index, (
        attack_name,
        score_column,
    ) in enumerate(
        ATTACK_SCORE_COLUMNS.items()
    ):
        print(
            f"Evaluating {experiment_id}, "
            f"{attack_name}..."
        )

        assert score_column in (
            calibration_scores_df.columns
        ), (
            f"{experiment_id}: {score_column} is missing "
            "from the calibration file."
        )

        assert score_column in (
            test_scores_df.columns
        ), (
            f"{experiment_id}: {score_column} is missing "
            "from the test file."
        )


        # -----------------------------------------------------
        # Extract calibration and held-out test scores.
        # -----------------------------------------------------
        calibration_attack_scores = (
            calibration_scores_df[
                score_column
            ]
            .to_numpy(dtype=np.float64)
        )

        test_attack_scores = (
            test_scores_df[
                score_column
            ]
            .to_numpy(dtype=np.float64)
        )

        assert np.isfinite(
            calibration_attack_scores
        ).all(), (
            f"{experiment_id}, {attack_name}: "
            "calibration scores contain non-finite values."
        )

        assert np.isfinite(
            test_attack_scores
        ).all(), (
            f"{experiment_id}, {attack_name}: "
            "test scores contain non-finite values."
        )


        # -----------------------------------------------------
        # Run the corrected calibration/test protocol.
        # -----------------------------------------------------
        protocol_metrics = (
            evaluate_attack_protocol(
                calibration_membership_labels=(
                    calibration_membership_labels
                ),
                calibration_attack_scores=(
                    calibration_attack_scores
                ),
                test_membership_labels=(
                    test_membership_labels
                ),
                test_attack_scores=(
                    test_attack_scores
                ),
                fpr_targets=tuple(
                    FPR_TARGETS
                ),
                top_fractions=tuple(
                    TOP_RISK_FRACTIONS
                ),
            )
        )


        # -----------------------------------------------------
        # Estimate held-out AUC uncertainty by bootstrap.
        # -----------------------------------------------------
        bootstrap_seed = int(
            MODEL_SEED
            + c_index * 100
            + attack_index
        )

        bootstrap_metrics = (
            bootstrap_auc_confidence_interval(
                membership_labels=(
                    test_membership_labels
                ),
                attack_scores=(
                    test_attack_scores
                ),
                bootstrap_iterations=(
                    BOOTSTRAP_ITERATIONS
                ),
                confidence_level=0.95,
                random_seed=bootstrap_seed,
            )
        )

        assert np.isclose(
            protocol_metrics["test_auc"],
            bootstrap_metrics[
                "observed_auc"
            ],
            atol=1e-12,
            rtol=0.0,
        ), (
            f"{experiment_id}, {attack_name}: "
            "protocol and bootstrap AUC calculations "
            "do not agree."
        )

        bootstrap_lower = float(
            bootstrap_metrics[
                "bootstrap_auc_lower"
            ]
        )

        bootstrap_upper = float(
            bootstrap_metrics[
                "bootstrap_auc_upper"
            ]
        )

        assert (
            0.0
            <= bootstrap_lower
            <= bootstrap_upper
            <= 1.0
        ), (
            f"{experiment_id}, {attack_name}: "
            "invalid bootstrap confidence interval."
        )

        confidence_interval_excludes_chance = bool(
            (
                bootstrap_lower > 0.5
            )
            or (
                bootstrap_upper < 0.5
            )
        )

        confidence_interval_above_chance = bool(
            bootstrap_lower > 0.5
        )

        confidence_interval_below_chance = bool(
            bootstrap_upper < 0.5
        )


        # -----------------------------------------------------
        # Construct the complete privacy-result record.
        # -----------------------------------------------------
        privacy_record = {
            "experiment_id": experiment_id,
            "model_family": (
                "Logistic Regression"
            ),
            "c_value": float(
                c_value
            ),
            "model_seed": int(
                MODEL_SEED
            ),
            "attack_name": attack_name,
            "attack_display_name": (
                ATTACK_DISPLAY_NAMES[
                    attack_name
                ]
            ),
            "score_column": score_column,

            **protocol_metrics,

            "test_auc_above_chance": float(
                protocol_metrics[
                    "test_auc"
                ]
                - 0.5
            ),

            "bootstrap_iterations": int(
                bootstrap_metrics[
                    "bootstrap_iterations"
                ]
            ),
            "bootstrap_seed": int(
                bootstrap_metrics[
                    "bootstrap_seed"
                ]
            ),
            "bootstrap_confidence_level": float(
                bootstrap_metrics[
                    "confidence_level"
                ]
            ),
            "bootstrap_auc_mean": float(
                bootstrap_metrics[
                    "bootstrap_auc_mean"
                ]
            ),
            "bootstrap_auc_standard_deviation": float(
                bootstrap_metrics[
                    "bootstrap_auc_standard_deviation"
                ]
            ),
            "bootstrap_auc_lower": (
                bootstrap_lower
            ),
            "bootstrap_auc_upper": (
                bootstrap_upper
            ),
            "auc_ci_excludes_chance": (
                confidence_interval_excludes_chance
            ),
            "auc_ci_above_chance": (
                confidence_interval_above_chance
            ),
            "auc_ci_below_chance": (
                confidence_interval_below_chance
            ),
            "calibration_to_test_auc_change": float(
                protocol_metrics[
                    "test_auc"
                ]
                - protocol_metrics[
                    "calibration_auc"
                ]
            ),
        }

        privacy_metric_records.append(
            privacy_record
        )


        # -----------------------------------------------------
        # Record threshold transfer from calibration to test.
        # -----------------------------------------------------
        threshold_metric_records.append(
            {
                "experiment_id": experiment_id,
                "c_value": float(
                    c_value
                ),
                "attack_name": attack_name,
                "attack_display_name": (
                    ATTACK_DISPLAY_NAMES[
                        attack_name
                    ]
                ),
                "calibration_selected_threshold": float(
                    protocol_metrics[
                        "calibration_selected_threshold"
                    ]
                ),
                "calibration_auc": float(
                    protocol_metrics[
                        "calibration_auc"
                    ]
                ),
                "calibration_max_advantage": float(
                    protocol_metrics[
                        "calibration_max_advantage"
                    ]
                ),
                "calibration_tpr": float(
                    protocol_metrics[
                        "calibration_tpr_at_selected_threshold"
                    ]
                ),
                "calibration_fpr": float(
                    protocol_metrics[
                        "calibration_fpr_at_selected_threshold"
                    ]
                ),
                "calibration_accuracy": float(
                    protocol_metrics[
                        "calibration_accuracy_at_selected_threshold"
                    ]
                ),
                "test_auc": float(
                    protocol_metrics[
                        "test_auc"
                    ]
                ),
                "test_accuracy": float(
                    protocol_metrics[
                        "test_accuracy_at_calibrated_threshold"
                    ]
                ),
                "test_balanced_accuracy": float(
                    protocol_metrics[
                        "test_balanced_accuracy_at_calibrated_threshold"
                    ]
                ),
                "test_tpr": float(
                    protocol_metrics[
                        "test_tpr_at_calibrated_threshold"
                    ]
                ),
                "test_fpr": float(
                    protocol_metrics[
                        "test_fpr_at_calibrated_threshold"
                    ]
                ),
                "test_advantage": float(
                    protocol_metrics[
                        "test_advantage_at_calibrated_threshold"
                    ]
                ),
            }
        )


        # -----------------------------------------------------
        # Store bootstrap metrics separately.
        # -----------------------------------------------------
        bootstrap_metric_records.append(
            {
                "experiment_id": experiment_id,
                "c_value": float(
                    c_value
                ),
                "attack_name": attack_name,
                "attack_display_name": (
                    ATTACK_DISPLAY_NAMES[
                        attack_name
                    ]
                ),
                **bootstrap_metrics,
                "auc_ci_excludes_chance": (
                    confidence_interval_excludes_chance
                ),
                "auc_ci_above_chance": (
                    confidence_interval_above_chance
                ),
                "auc_ci_below_chance": (
                    confidence_interval_below_chance
                ),
            }
        )


        # -----------------------------------------------------
        # Save held-out ROC coordinates for later figures.
        # -----------------------------------------------------
        (
            test_fpr_values,
            test_tpr_values,
            test_threshold_values,
        ) = roc_curve(
            test_membership_labels,
            test_attack_scores,
            drop_intermediate=False,
        )

        for roc_index in range(
            len(test_threshold_values)
        ):
            roc_point_records.append(
                {
                    "experiment_id": (
                        experiment_id
                    ),
                    "c_value": float(
                        c_value
                    ),
                    "attack_name": (
                        attack_name
                    ),
                    "attack_display_name": (
                        ATTACK_DISPLAY_NAMES[
                            attack_name
                        ]
                    ),
                    "roc_point_index": int(
                        roc_index
                    ),
                    "fpr": float(
                        test_fpr_values[
                            roc_index
                        ]
                    ),
                    "tpr": float(
                        test_tpr_values[
                            roc_index
                        ]
                    ),
                    "threshold": float(
                        test_threshold_values[
                            roc_index
                        ]
                    ),
                }
            )

        print(
            f"Completed {experiment_id}, "
            f"{attack_name}: "
            f"test AUC="
            f"{protocol_metrics['test_auc']:.6f}"
        )


# -------------------------------------------------------------
# Consolidate all privacy-evaluation results.
# -------------------------------------------------------------
lr_attack_privacy_metrics = (
    pd.DataFrame(
        privacy_metric_records
    )
    .sort_values(
        by=[
            "c_value",
            "attack_name",
        ]
    )
    .reset_index(drop=True)
)

lr_attack_bootstrap_metrics = (
    pd.DataFrame(
        bootstrap_metric_records
    )
    .sort_values(
        by=[
            "c_value",
            "attack_name",
        ]
    )
    .reset_index(drop=True)
)

lr_attack_threshold_metrics = (
    pd.DataFrame(
        threshold_metric_records
    )
    .sort_values(
        by=[
            "c_value",
            "attack_name",
        ]
    )
    .reset_index(drop=True)
)

lr_attack_roc_points = pd.DataFrame(
    roc_point_records
)


# -------------------------------------------------------------
# Validate the complete evaluation structure.
# -------------------------------------------------------------
expected_evaluation_count = (
    len(LR_C_VALUES)
    * len(ATTACK_SCORE_COLUMNS)
)

assert len(
    lr_attack_privacy_metrics
) == expected_evaluation_count

assert len(
    lr_attack_bootstrap_metrics
) == expected_evaluation_count

assert len(
    lr_attack_threshold_metrics
) == expected_evaluation_count

assert not lr_attack_roc_points.empty


# -------------------------------------------------------------
# Validate bounded metrics.
# -------------------------------------------------------------
bounded_metric_columns = [
    "calibration_auc",
    "test_auc",
    "test_accuracy_at_calibrated_threshold",
    "test_balanced_accuracy_at_calibrated_threshold",
    "test_tpr_at_1pct_fpr",
    "test_tpr_at_0_1pct_fpr",
    "test_precision_at_top_1pct",
    "test_precision_at_top_5pct",
]

for metric_column in bounded_metric_columns:
    assert lr_attack_privacy_metrics[
        metric_column
    ].between(
        0.0,
        1.0,
    ).all(), (
        f"{metric_column} contains a value outside "
        "the range [0, 1]."
    )


# -------------------------------------------------------------
# Validate low-FPR resolution and top-risk sizes.
# -------------------------------------------------------------
assert (
    lr_attack_privacy_metrics[
        "test_supports_nonzero_1pct_resolution"
    ]
    .astype(bool)
    .all()
)

assert (
    lr_attack_privacy_metrics[
        "test_supports_nonzero_0_1pct_resolution"
    ]
    .astype(bool)
    .all()
)

assert (
    lr_attack_privacy_metrics[
        "test_maximum_allowed_false_positives_at_1pct_fpr"
    ]
    == 50
).all()

assert (
    lr_attack_privacy_metrics[
        "test_maximum_allowed_false_positives_at_0_1pct_fpr"
    ]
    == 5
).all()

assert (
    lr_attack_privacy_metrics[
        "test_selected_count_at_top_1pct"
    ]
    == 100
).all()

assert (
    lr_attack_privacy_metrics[
        "test_selected_count_at_top_5pct"
    ]
    == 500
).all()


# -------------------------------------------------------------
# Define output paths.
# -------------------------------------------------------------
privacy_metrics_path = (
    lr_results_directory
    / "sst2_lr_attack_privacy_metrics.csv"
)

bootstrap_metrics_path = (
    lr_results_directory
    / "sst2_lr_attack_auc_bootstrap.csv"
)

threshold_metrics_path = (
    lr_results_directory
    / "sst2_lr_attack_threshold_transfer.csv"
)

roc_points_path = (
    lr_results_directory
    / "sst2_lr_attack_test_roc_points.csv"
)


# -------------------------------------------------------------
# Save all evaluation artifacts.
# -------------------------------------------------------------
lr_attack_privacy_metrics.to_csv(
    privacy_metrics_path,
    index=False,
)

lr_attack_bootstrap_metrics.to_csv(
    bootstrap_metrics_path,
    index=False,
)

lr_attack_threshold_metrics.to_csv(
    threshold_metrics_path,
    index=False,
)

lr_attack_roc_points.to_csv(
    roc_points_path,
    index=False,
)

assert privacy_metrics_path.exists()
assert bootstrap_metrics_path.exists()
assert threshold_metrics_path.exists()
assert roc_points_path.exists()


# -------------------------------------------------------------
# Display the principal held-out privacy results.
# -------------------------------------------------------------
privacy_display_columns = [
    "c_value",
    "attack_display_name",
    "calibration_auc",
    "calibration_selected_threshold",
    "test_auc",
    "bootstrap_auc_lower",
    "bootstrap_auc_upper",
    "auc_ci_above_chance",
    "test_accuracy_at_calibrated_threshold",
    "test_tpr_at_calibrated_threshold",
    "test_fpr_at_calibrated_threshold",
    "test_advantage_at_calibrated_threshold",
    "test_tpr_at_1pct_fpr",
    "test_tpr_at_0_1pct_fpr",
    "test_precision_at_top_1pct",
    "test_precision_at_top_5pct",
]

privacy_display = (
    lr_attack_privacy_metrics[
        privacy_display_columns
    ]
    .copy()
)

numeric_privacy_columns = (
    privacy_display
    .select_dtypes(
        include=[np.number]
    )
    .columns
)

privacy_display[
    numeric_privacy_columns
] = (
    privacy_display[
        numeric_privacy_columns
    ]
    .round(6)
)

display(privacy_display)


# -------------------------------------------------------------
# Display rankings by held-out ROC-AUC.
# -------------------------------------------------------------
privacy_ranking = (
    lr_attack_privacy_metrics[
        [
            "c_value",
            "attack_display_name",
            "test_auc",
            "bootstrap_auc_lower",
            "bootstrap_auc_upper",
            "test_advantage_at_calibrated_threshold",
            "test_tpr_at_1pct_fpr",
            "test_tpr_at_0_1pct_fpr",
            "test_precision_at_top_1pct",
            "test_precision_at_top_5pct",
        ]
    ]
    .sort_values(
        by="test_auc",
        ascending=False,
    )
    .reset_index(drop=True)
)

display(
    privacy_ranking.round(6)
)


# -------------------------------------------------------------
# Display threshold transfer from calibration to test.
# -------------------------------------------------------------
threshold_transfer_display = (
    lr_attack_threshold_metrics[
        [
            "c_value",
            "attack_display_name",
            "calibration_max_advantage",
            "calibration_tpr",
            "calibration_fpr",
            "test_advantage",
            "test_tpr",
            "test_fpr",
            "test_accuracy",
        ]
    ]
    .copy()
)

numeric_threshold_columns = (
    threshold_transfer_display
    .select_dtypes(
        include=[np.number]
    )
    .columns
)

threshold_transfer_display[
    numeric_threshold_columns
] = (
    threshold_transfer_display[
        numeric_threshold_columns
    ]
    .round(6)
)

display(
    threshold_transfer_display
)


# -------------------------------------------------------------
# Final Step 6 status.
# -------------------------------------------------------------
print(
    "The corrected membership-attack protocol "
    "was evaluated successfully for all "
    f"{expected_evaluation_count} "
    "model-attack combinations."
)

print(
    "Privacy metrics saved to:\n"
    f"{privacy_metrics_path}"
)

print(
    "Bootstrap AUC results saved to:\n"
    f"{bootstrap_metrics_path}"
)

print(
    "Threshold-transfer results saved to:\n"
    f"{threshold_metrics_path}"
)

print(
    "Held-out ROC points saved to:\n"
    f"{roc_points_path}"
)


import matplotlib.pyplot as plt


# -------------------------------------------------------------
# Select the utility fields needed for integration.
# -------------------------------------------------------------
utility_tradeoff_columns = [
    "experiment_id",
    "c_value",
    "model_seed",
    "train_accuracy",
    "validation_accuracy",
    "final_test_accuracy",
    "train_validation_accuracy_gap",
    "train_final_test_accuracy_gap",
    "train_macro_f1",
    "validation_macro_f1",
    "final_test_macro_f1",
    "train_validation_macro_f1_gap",
    "train_final_test_macro_f1_gap",
    "train_cross_entropy_loss",
    "validation_cross_entropy_loss",
    "final_test_cross_entropy_loss",
    "validation_train_loss_gap",
    "final_test_train_loss_gap",
    "coefficient_l2_norm",
]

utility_for_tradeoff = (
    lr_model_utility_summary[
        utility_tradeoff_columns
    ]
    .copy()
)


# -------------------------------------------------------------
# Select the privacy fields needed for integration.
# -------------------------------------------------------------
privacy_tradeoff_columns = [
    "experiment_id",
    "c_value",
    "attack_name",
    "attack_display_name",
    "calibration_auc",
    "test_auc",
    "test_auc_above_chance",
    "bootstrap_auc_lower",
    "bootstrap_auc_upper",
    "auc_ci_above_chance",
    "test_accuracy_at_calibrated_threshold",
    "test_advantage_at_calibrated_threshold",
    "test_tpr_at_1pct_fpr",
    "test_tpr_at_0_1pct_fpr",
    "test_precision_at_top_1pct",
    "test_precision_at_top_5pct",
]

privacy_for_tradeoff = (
    lr_attack_privacy_metrics[
        privacy_tradeoff_columns
    ]
    .copy()
)


# -------------------------------------------------------------
# Merge utility and privacy results.
# -------------------------------------------------------------
lr_privacy_utility_tradeoff = (
    privacy_for_tradeoff
    .merge(
        utility_for_tradeoff,
        on=[
            "experiment_id",
            "c_value",
        ],
        how="left",
        validate="many_to_one",
    )
    .sort_values(
        by=[
            "c_value",
            "attack_name",
        ]
    )
    .reset_index(drop=True)
)

assert len(
    lr_privacy_utility_tradeoff
) == (
    len(LR_C_VALUES)
    * len(ATTACK_SCORE_COLUMNS)
)

assert not (
    lr_privacy_utility_tradeoff[
        utility_tradeoff_columns[
            2:
        ]
    ]
    .isna()
    .any()
    .any()
), (
    "At least one privacy row could not be matched "
    "to its utility results."
)


# -------------------------------------------------------------
# Calculate utility changes relative to C=0.1.
# -------------------------------------------------------------
utility_baseline_row = (
    lr_model_utility_summary.loc[
        np.isclose(
            lr_model_utility_summary[
                "c_value"
            ],
            0.1,
        )
    ]
)

assert len(utility_baseline_row) == 1

utility_baseline_row = (
    utility_baseline_row.iloc[0]
)

baseline_validation_accuracy = float(
    utility_baseline_row[
        "validation_accuracy"
    ]
)

baseline_validation_macro_f1 = float(
    utility_baseline_row[
        "validation_macro_f1"
    ]
)

baseline_final_test_macro_f1 = float(
    utility_baseline_row[
        "final_test_macro_f1"
    ]
)

lr_privacy_utility_tradeoff[
    "validation_accuracy_change_from_c0_1"
] = (
    lr_privacy_utility_tradeoff[
        "validation_accuracy"
    ]
    - baseline_validation_accuracy
)

lr_privacy_utility_tradeoff[
    "validation_macro_f1_change_from_c0_1"
] = (
    lr_privacy_utility_tradeoff[
        "validation_macro_f1"
    ]
    - baseline_validation_macro_f1
)

lr_privacy_utility_tradeoff[
    "final_test_macro_f1_change_from_c0_1"
] = (
    lr_privacy_utility_tradeoff[
        "final_test_macro_f1"
    ]
    - baseline_final_test_macro_f1
)


# -------------------------------------------------------------
# Calculate privacy changes relative to C=0.1 separately
# for each attack.
# -------------------------------------------------------------
baseline_auc_by_attack = (
    lr_privacy_utility_tradeoff.loc[
        np.isclose(
            lr_privacy_utility_tradeoff[
                "c_value"
            ],
            0.1,
        ),
        [
            "attack_name",
            "test_auc",
        ],
    ]
    .set_index("attack_name")[
        "test_auc"
    ]
    .to_dict()
)

assert set(
    baseline_auc_by_attack
) == set(
    ATTACK_SCORE_COLUMNS
)

lr_privacy_utility_tradeoff[
    "test_auc_change_from_c0_1"
] = (
    lr_privacy_utility_tradeoff.apply(
        lambda row:
        float(
            row["test_auc"]
            - baseline_auc_by_attack[
                row["attack_name"]
            ]
        ),
        axis=1,
    )
)


# -------------------------------------------------------------
# Identify the strongest observed attack for each C.
#
# "Strongest" means the largest held-out ROC-AUC among the
# three prespecified scores. This is a descriptive comparison,
# not a newly optimized attack.
# -------------------------------------------------------------
strongest_attack_by_c = (
    lr_privacy_utility_tradeoff
    .sort_values(
        by=[
            "c_value",
            "test_auc",
            "bootstrap_auc_lower",
        ],
        ascending=[
            True,
            False,
            False,
        ],
    )
    .groupby(
        "c_value",
        as_index=False,
    )
    .first()
)

strongest_attack_by_c = (
    strongest_attack_by_c[
        [
            "c_value",
            "experiment_id",
            "attack_name",
            "attack_display_name",
            "test_auc",
            "bootstrap_auc_lower",
            "bootstrap_auc_upper",
            "test_advantage_at_calibrated_threshold",
            "test_tpr_at_1pct_fpr",
            "test_tpr_at_0_1pct_fpr",
            "validation_accuracy",
            "validation_macro_f1",
            "final_test_accuracy",
            "final_test_macro_f1",
            "train_validation_accuracy_gap",
            "validation_train_loss_gap",
        ]
    ]
    .rename(
        columns={
            "attack_name":
            "highest_leakage_attack",
            "attack_display_name":
            "highest_leakage_attack_display_name",
            "test_auc":
            "maximum_observed_test_auc",
            "bootstrap_auc_lower":
            "maximum_auc_ci_lower",
            "bootstrap_auc_upper":
            "maximum_auc_ci_upper",
        }
    )
)


# -------------------------------------------------------------
# Calculate Pareto efficiency separately for each attack.
#
# Higher validation macro F1 is better.
# Lower held-out membership AUC is better.
# -------------------------------------------------------------
def calculate_pareto_efficiency(
    dataframe,
    utility_column,
    privacy_column,
):
    """
    Return a Boolean array identifying nondominated rows.
    """
    utility_values = dataframe[
        utility_column
    ].to_numpy(dtype=float)

    privacy_values = dataframe[
        privacy_column
    ].to_numpy(dtype=float)

    pareto_flags = []

    for row_index in range(
        len(dataframe)
    ):
        current_utility = (
            utility_values[row_index]
        )

        current_privacy = (
            privacy_values[row_index]
        )

        dominated = np.any(
            (
                utility_values
                >= current_utility
            )
            & (
                privacy_values
                <= current_privacy
            )
            & (
                (
                    utility_values
                    > current_utility
                )
                | (
                    privacy_values
                    < current_privacy
                )
            )
        )

        pareto_flags.append(
            not bool(dominated)
        )

    return np.asarray(
        pareto_flags,
        dtype=bool,
    )


pareto_parts = []

for attack_name, attack_df in (
    lr_privacy_utility_tradeoff
    .groupby(
        "attack_name",
        sort=False,
    )
):
    attack_df = (
        attack_df
        .sort_values(
            by="c_value"
        )
        .copy()
    )

    attack_df[
        "pareto_efficient"
    ] = calculate_pareto_efficiency(
        dataframe=attack_df,
        utility_column=(
            "validation_macro_f1"
        ),
        privacy_column="test_auc",
    )

    pareto_parts.append(
        attack_df
    )

lr_privacy_utility_tradeoff = (
    pd.concat(
        pareto_parts,
        ignore_index=True,
    )
    .sort_values(
        by=[
            "c_value",
            "attack_name",
        ]
    )
    .reset_index(drop=True)
)


# -------------------------------------------------------------
# Create a wide one-row-per-C summary.
# -------------------------------------------------------------
auc_wide = (
    lr_privacy_utility_tradeoff
    .pivot(
        index="c_value",
        columns="attack_name",
        values="test_auc",
    )
    .rename(
        columns={
            attack_name:
            f"test_auc_{attack_name}"
            for attack_name
            in ATTACK_SCORE_COLUMNS
        }
    )
    .reset_index()
)

auc_lower_wide = (
    lr_privacy_utility_tradeoff
    .pivot(
        index="c_value",
        columns="attack_name",
        values="bootstrap_auc_lower",
    )
    .rename(
        columns={
            attack_name:
            f"auc_ci_lower_{attack_name}"
            for attack_name
            in ATTACK_SCORE_COLUMNS
        }
    )
    .reset_index()
)

auc_upper_wide = (
    lr_privacy_utility_tradeoff
    .pivot(
        index="c_value",
        columns="attack_name",
        values="bootstrap_auc_upper",
    )
    .rename(
        columns={
            attack_name:
            f"auc_ci_upper_{attack_name}"
            for attack_name
            in ATTACK_SCORE_COLUMNS
        }
    )
    .reset_index()
)

utility_summary_by_c = (
    lr_model_utility_summary[
        [
            "c_value",
            "validation_accuracy",
            "validation_macro_f1",
            "final_test_accuracy",
            "final_test_macro_f1",
            "train_validation_accuracy_gap",
            "validation_train_loss_gap",
            "coefficient_l2_norm",
        ]
    ]
    .copy()
)

lr_privacy_utility_summary_by_c = (
    utility_summary_by_c
    .merge(
        auc_wide,
        on="c_value",
        how="left",
        validate="one_to_one",
    )
    .merge(
        auc_lower_wide,
        on="c_value",
        how="left",
        validate="one_to_one",
    )
    .merge(
        auc_upper_wide,
        on="c_value",
        how="left",
        validate="one_to_one",
    )
    .merge(
        strongest_attack_by_c[
            [
                "c_value",
                "highest_leakage_attack",
                "highest_leakage_attack_display_name",
                "maximum_observed_test_auc",
                "maximum_auc_ci_lower",
                "maximum_auc_ci_upper",
            ]
        ],
        on="c_value",
        how="left",
        validate="one_to_one",
    )
    .sort_values(
        by="c_value"
    )
    .reset_index(drop=True)
)

assert len(
    lr_privacy_utility_summary_by_c
) == len(LR_C_VALUES)


# -------------------------------------------------------------
# Save integrated result tables.
# -------------------------------------------------------------
tradeoff_long_path = (
    lr_results_directory
    / "sst2_lr_privacy_utility_tradeoff_long.csv"
)

tradeoff_summary_path = (
    lr_results_directory
    / "sst2_lr_privacy_utility_summary_by_c.csv"
)

strongest_attack_path = (
    lr_results_directory
    / "sst2_lr_strongest_attack_by_c.csv"
)

lr_privacy_utility_tradeoff.to_csv(
    tradeoff_long_path,
    index=False,
)

lr_privacy_utility_summary_by_c.to_csv(
    tradeoff_summary_path,
    index=False,
)

strongest_attack_by_c.to_csv(
    strongest_attack_path,
    index=False,
)


# -------------------------------------------------------------
# Create the figure directory.
# -------------------------------------------------------------
lr_figures_directory = (
    lr_results_directory
    / "figures"
)

lr_figures_directory.mkdir(
    parents=True,
    exist_ok=True,
)


# -------------------------------------------------------------
# Figure 1: validation macro F1 by regularization.
# -------------------------------------------------------------
validation_utility_figure_path = (
    lr_figures_directory
    / "sst2_lr_validation_macro_f1_by_c.png"
)

fig, ax = plt.subplots(
    figsize=(8, 5)
)

utility_plot_df = (
    lr_model_utility_summary
    .sort_values(
        by="c_value"
    )
)

ax.plot(
    utility_plot_df["c_value"],
    utility_plot_df[
        "validation_macro_f1"
    ],
    marker="o",
)

ax.set_xscale("log")

ax.set_xlabel(
    "Logistic Regression C"
)

ax.set_ylabel(
    "Model-validation macro F1"
)

ax.set_title(
    "SST-2 Logistic Regression Validation Utility"
)

ax.grid(
    True,
    alpha=0.3,
)

for _, row in (
    utility_plot_df.iterrows()
):
    ax.annotate(
        f"C={row['c_value']:g}",
        (
            row["c_value"],
            row["validation_macro_f1"],
        ),
        textcoords="offset points",
        xytext=(5, 5),
    )

fig.tight_layout()

fig.savefig(
    validation_utility_figure_path,
    dpi=300,
    bbox_inches="tight",
)

plt.show()


# -------------------------------------------------------------
# Figure 2: held-out membership AUC by regularization,
# including bootstrap confidence intervals.
# -------------------------------------------------------------
privacy_auc_figure_path = (
    lr_figures_directory
    / "sst2_lr_attack_auc_by_c.png"
)

fig, ax = plt.subplots(
    figsize=(9, 6)
)

for attack_name, attack_df in (
    lr_privacy_utility_tradeoff
    .groupby(
        "attack_name",
        sort=False,
    )
):
    attack_df = (
        attack_df
        .sort_values(
            by="c_value"
        )
    )

    lower_errors = (
        attack_df["test_auc"]
        - attack_df[
            "bootstrap_auc_lower"
        ]
    )

    upper_errors = (
        attack_df[
            "bootstrap_auc_upper"
        ]
        - attack_df["test_auc"]
    )

    ax.errorbar(
        attack_df["c_value"],
        attack_df["test_auc"],
        yerr=np.vstack(
            [
                lower_errors,
                upper_errors,
            ]
        ),
        marker="o",
        capsize=3,
        label=(
            attack_df[
                "attack_display_name"
            ].iloc[0]
        ),
    )

ax.axhline(
    0.5,
    linestyle="--",
    linewidth=1,
    label="Chance",
)

ax.set_xscale("log")

ax.set_xlabel(
    "Logistic Regression C"
)

ax.set_ylabel(
    "Held-out membership ROC-AUC"
)

ax.set_title(
    "SST-2 Membership Leakage by Regularization"
)

ax.grid(
    True,
    alpha=0.3,
)

ax.legend()

fig.tight_layout()

fig.savefig(
    privacy_auc_figure_path,
    dpi=300,
    bbox_inches="tight",
)

plt.show()


# -------------------------------------------------------------
# Figure 3: privacy-utility trade-off.
# -------------------------------------------------------------
privacy_utility_figure_path = (
    lr_figures_directory
    / "sst2_lr_privacy_utility_tradeoff.png"
)

fig, ax = plt.subplots(
    figsize=(9, 6)
)

for attack_name, attack_df in (
    lr_privacy_utility_tradeoff
    .groupby(
        "attack_name",
        sort=False,
    )
):
    attack_df = (
        attack_df
        .sort_values(
            by="c_value"
        )
    )

    ax.plot(
        attack_df[
            "validation_macro_f1"
        ],
        attack_df["test_auc"],
        marker="o",
        label=(
            attack_df[
                "attack_display_name"
            ].iloc[0]
        ),
    )

    for _, row in (
        attack_df.iterrows()
    ):
        ax.annotate(
            f"C={row['c_value']:g}",
            (
                row[
                    "validation_macro_f1"
                ],
                row["test_auc"],
            ),
            textcoords="offset points",
            xytext=(4, 4),
            fontsize=8,
        )

ax.axhline(
    0.5,
    linestyle="--",
    linewidth=1,
    label="Chance",
)

ax.set_xlabel(
    "Model-validation macro F1"
)

ax.set_ylabel(
    "Held-out membership ROC-AUC"
)

ax.set_title(
    "SST-2 Logistic Regression Privacy-Utility Trade-off"
)

ax.grid(
    True,
    alpha=0.3,
)

ax.legend()

fig.tight_layout()

fig.savefig(
    privacy_utility_figure_path,
    dpi=300,
    bbox_inches="tight",
)

plt.show()


# -------------------------------------------------------------
# Display the integrated long-form results.
# -------------------------------------------------------------
tradeoff_display_columns = [
    "c_value",
    "attack_display_name",
    "validation_accuracy",
    "validation_macro_f1",
    "final_test_macro_f1",
    "train_validation_accuracy_gap",
    "validation_train_loss_gap",
    "test_auc",
    "bootstrap_auc_lower",
    "bootstrap_auc_upper",
    "test_auc_change_from_c0_1",
    "test_advantage_at_calibrated_threshold",
    "test_tpr_at_1pct_fpr",
    "test_tpr_at_0_1pct_fpr",
    "pareto_efficient",
]

tradeoff_display = (
    lr_privacy_utility_tradeoff[
        tradeoff_display_columns
    ]
    .copy()
)

tradeoff_numeric_columns = (
    tradeoff_display
    .select_dtypes(
        include=[np.number]
    )
    .columns
)

tradeoff_display[
    tradeoff_numeric_columns
] = (
    tradeoff_display[
        tradeoff_numeric_columns
    ]
    .round(6)
)

display(tradeoff_display)


# -------------------------------------------------------------
# Display the one-row-per-C summary.
# -------------------------------------------------------------
summary_display = (
    lr_privacy_utility_summary_by_c
    .copy()
)

summary_numeric_columns = (
    summary_display
    .select_dtypes(
        include=[np.number]
    )
    .columns
)

summary_display[
    summary_numeric_columns
] = (
    summary_display[
        summary_numeric_columns
    ]
    .round(6)
)

display(summary_display)


# -------------------------------------------------------------
# Display the strongest observed attack for each C.
# -------------------------------------------------------------
strongest_display = (
    strongest_attack_by_c[
        [
            "c_value",
            "highest_leakage_attack_display_name",
            "maximum_observed_test_auc",
            "maximum_auc_ci_lower",
            "maximum_auc_ci_upper",
            "validation_macro_f1",
            "final_test_macro_f1",
            "train_validation_accuracy_gap",
            "validation_train_loss_gap",
            "test_tpr_at_1pct_fpr",
            "test_tpr_at_0_1pct_fpr",
        ]
    ]
    .copy()
)

strongest_numeric_columns = (
    strongest_display
    .select_dtypes(
        include=[np.number]
    )
    .columns
)

strongest_display[
    strongest_numeric_columns
] = (
    strongest_display[
        strongest_numeric_columns
    ]
    .round(6)
)

display(strongest_display)


# -------------------------------------------------------------
# Validate saved artifacts.
# -------------------------------------------------------------
assert tradeoff_long_path.exists()
assert tradeoff_summary_path.exists()
assert strongest_attack_path.exists()

assert validation_utility_figure_path.exists()
assert privacy_auc_figure_path.exists()
assert privacy_utility_figure_path.exists()

print(
    "The Logistic Regression privacy-utility "
    "trade-off analysis completed successfully."
)

print(
    "Long-form trade-off table saved to:\n"
    f"{tradeoff_long_path}"
)

print(
    "One-row-per-C summary saved to:\n"
    f"{tradeoff_summary_path}"
)

print(
    "Strongest-attack summary saved to:\n"
    f"{strongest_attack_path}"
)

print(
    "Figures saved under:\n"
    f"{lr_figures_directory}"
)


from datetime import datetime, timezone
import hashlib
import json

import joblib
import numpy as np
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    f1_score,
)


# -------------------------------------------------------------
# Define the expected experiment artifacts.
# -------------------------------------------------------------
lr_figures_directory = (
    lr_results_directory
    / "figures"
)

required_lr_artifacts = {
    "experiment_config": (
        lr_results_directory
        / "sst2_lr_experiment_config.json"
    ),
    "tfidf_matrix_summary": (
        lr_results_directory
        / "sst2_tfidf_matrix_summary.csv"
    ),
    "tfidf_metadata": (
        lr_results_directory
        / "sst2_tfidf_metadata.json"
    ),
    "utility_metrics_long": (
        lr_results_directory
        / "sst2_lr_utility_metrics_long.csv"
    ),
    "utility_summary": (
        lr_results_directory
        / "sst2_lr_utility_summary.csv"
    ),
    "attack_score_generation_summary": (
        lr_results_directory
        / "sst2_lr_attack_score_generation_summary.csv"
    ),
    "class_conditional_references": (
        lr_results_directory
        / "sst2_lr_class_conditional_references.csv"
    ),
    "attack_privacy_metrics": (
        lr_results_directory
        / "sst2_lr_attack_privacy_metrics.csv"
    ),
    "attack_auc_bootstrap": (
        lr_results_directory
        / "sst2_lr_attack_auc_bootstrap.csv"
    ),
    "attack_threshold_transfer": (
        lr_results_directory
        / "sst2_lr_attack_threshold_transfer.csv"
    ),
    "attack_test_roc_points": (
        lr_results_directory
        / "sst2_lr_attack_test_roc_points.csv"
    ),
    "privacy_utility_tradeoff_long": (
        lr_results_directory
        / "sst2_lr_privacy_utility_tradeoff_long.csv"
    ),
    "privacy_utility_summary_by_c": (
        lr_results_directory
        / "sst2_lr_privacy_utility_summary_by_c.csv"
    ),
    "strongest_attack_by_c": (
        lr_results_directory
        / "sst2_lr_strongest_attack_by_c.csv"
    ),
    "tfidf_vectorizer": (
        lr_model_artifacts_directory
        / "sst2_tfidf_vectorizer.joblib"
    ),
    "validation_utility_figure": (
        lr_figures_directory
        / "sst2_lr_validation_macro_f1_by_c.png"
    ),
    "attack_auc_figure": (
        lr_figures_directory
        / "sst2_lr_attack_auc_by_c.png"
    ),
    "privacy_utility_figure": (
        lr_figures_directory
        / "sst2_lr_privacy_utility_tradeoff.png"
    ),
}


# -------------------------------------------------------------
# Add model and record-output artifacts for every C value.
# -------------------------------------------------------------
for c_value in LR_C_VALUES:
    experiment_id = build_experiment_id(
        c_value
    )

    required_lr_artifacts[
        f"model_{experiment_id}"
    ] = (
        lr_model_artifacts_directory
        / f"{experiment_id}.joblib"
    )

    required_lr_artifacts[
        f"calibration_scores_{experiment_id}"
    ] = (
        lr_record_outputs_directory
        / (
            experiment_id
            + "_attack_calibration_scores.csv"
        )
    )

    required_lr_artifacts[
        f"test_scores_{experiment_id}"
    ] = (
        lr_record_outputs_directory
        / (
            experiment_id
            + "_attack_test_scores.csv"
        )
    )

    required_lr_artifacts[
        f"class_reference_{experiment_id}"
    ] = (
        lr_record_outputs_directory
        / (
            experiment_id
            + "_class_conditional_reference.csv"
        )
    )


# -------------------------------------------------------------
# Confirm that every artifact exists.
# -------------------------------------------------------------
missing_lr_artifacts = [
    artifact_name
    for artifact_name, artifact_path
    in required_lr_artifacts.items()
    if not artifact_path.exists()
]

assert not missing_lr_artifacts, (
    "The following Logistic Regression artifacts "
    "are missing: "
    + ", ".join(missing_lr_artifacts)
)

print(
    f"All {len(required_lr_artifacts)} required "
    "Logistic Regression artifacts were located."
)


# -------------------------------------------------------------
# Reload consolidated result files from disk.
# -------------------------------------------------------------
disk_utility_summary = pd.read_csv(
    required_lr_artifacts[
        "utility_summary"
    ]
)

disk_privacy_metrics = pd.read_csv(
    required_lr_artifacts[
        "attack_privacy_metrics"
    ]
)

disk_bootstrap_metrics = pd.read_csv(
    required_lr_artifacts[
        "attack_auc_bootstrap"
    ]
)

disk_threshold_metrics = pd.read_csv(
    required_lr_artifacts[
        "attack_threshold_transfer"
    ]
)

disk_score_generation_summary = pd.read_csv(
    required_lr_artifacts[
        "attack_score_generation_summary"
    ]
)

disk_class_references = pd.read_csv(
    required_lr_artifacts[
        "class_conditional_references"
    ]
)

disk_tradeoff_long = pd.read_csv(
    required_lr_artifacts[
        "privacy_utility_tradeoff_long"
    ]
)

disk_summary_by_c = pd.read_csv(
    required_lr_artifacts[
        "privacy_utility_summary_by_c"
    ]
)

disk_strongest_by_c = pd.read_csv(
    required_lr_artifacts[
        "strongest_attack_by_c"
    ]
)

disk_roc_points = pd.read_csv(
    required_lr_artifacts[
        "attack_test_roc_points"
    ]
)


# -------------------------------------------------------------
# Load and validate experiment configuration.
# -------------------------------------------------------------
with required_lr_artifacts[
    "experiment_config"
].open(
    mode="r",
    encoding="utf-8",
) as input_file:
    disk_experiment_config = json.load(
        input_file
    )

assert (
    disk_experiment_config[
        "split_bundle_sha256"
    ]
    == split_bundle_sha256
), (
    "The experiment configuration references a "
    "different SST-2 split bundle."
)


# -------------------------------------------------------------
# Create final validation records.
# -------------------------------------------------------------
final_validation_records = []


def add_final_validation_check(
    check_id,
    description,
    passed,
    evidence,
):
    """
    Add one final validation result.
    """
    final_validation_records.append(
        {
            "check_id": check_id,
            "description": description,
            "passed": bool(passed),
            "evidence": str(evidence),
        }
    )


# -------------------------------------------------------------
# Validate table dimensions.
# -------------------------------------------------------------
expected_c_values = sorted(
    float(value)
    for value in LR_C_VALUES
)

actual_utility_c_values = sorted(
    disk_utility_summary[
        "c_value"
    ].astype(float).tolist()
)

add_final_validation_check(
    check_id="T_UTILITY_ROWS",
    description=(
        "Utility summary contains one row "
        "for every C value."
    ),
    passed=(
        len(disk_utility_summary) == 4
        and np.allclose(
            actual_utility_c_values,
            expected_c_values,
        )
    ),
    evidence=(
        f"rows={len(disk_utility_summary)}; "
        f"C_values={actual_utility_c_values}"
    ),
)

add_final_validation_check(
    check_id="T_PRIVACY_ROWS",
    description=(
        "Privacy table contains twelve "
        "model-attack combinations."
    ),
    passed=(
        len(disk_privacy_metrics) == 12
    ),
    evidence=(
        f"rows={len(disk_privacy_metrics)}"
    ),
)

add_final_validation_check(
    check_id="T_BOOTSTRAP_ROWS",
    description=(
        "Bootstrap table contains twelve rows."
    ),
    passed=(
        len(disk_bootstrap_metrics) == 12
    ),
    evidence=(
        f"rows={len(disk_bootstrap_metrics)}"
    ),
)

add_final_validation_check(
    check_id="T_THRESHOLD_ROWS",
    description=(
        "Threshold-transfer table contains "
        "twelve rows."
    ),
    passed=(
        len(disk_threshold_metrics) == 12
    ),
    evidence=(
        f"rows={len(disk_threshold_metrics)}"
    ),
)

add_final_validation_check(
    check_id="T_SCORE_SUMMARY_ROWS",
    description=(
        "Score-generation summary contains "
        "sixteen rows."
    ),
    passed=(
        len(
            disk_score_generation_summary
        )
        == 16
    ),
    evidence=(
        f"rows="
        f"{len(disk_score_generation_summary)}"
    ),
)

add_final_validation_check(
    check_id="T_REFERENCE_ROWS",
    description=(
        "Class-reference table contains "
        "eight rows."
    ),
    passed=(
        len(disk_class_references) == 8
    ),
    evidence=(
        f"rows={len(disk_class_references)}"
    ),
)

add_final_validation_check(
    check_id="T_TRADEOFF_ROWS",
    description=(
        "Long-form trade-off table contains "
        "twelve rows."
    ),
    passed=(
        len(disk_tradeoff_long) == 12
    ),
    evidence=(
        f"rows={len(disk_tradeoff_long)}"
    ),
)

add_final_validation_check(
    check_id="T_SUMMARY_ROWS",
    description=(
        "Configuration summary contains "
        "four rows."
    ),
    passed=(
        len(disk_summary_by_c) == 4
    ),
    evidence=(
        f"rows={len(disk_summary_by_c)}"
    ),
)

add_final_validation_check(
    check_id="T_STRONGEST_ROWS",
    description=(
        "Strongest-attack summary contains "
        "four rows."
    ),
    passed=(
        len(disk_strongest_by_c) == 4
    ),
    evidence=(
        f"rows={len(disk_strongest_by_c)}"
    ),
)

add_final_validation_check(
    check_id="T_ROC_NONEMPTY",
    description=(
        "Held-out ROC-point table is nonempty."
    ),
    passed=(
        len(disk_roc_points) > 0
    ),
    evidence=(
        f"rows={len(disk_roc_points)}"
    ),
)


# -------------------------------------------------------------
# Validate model convergence and critical numerical fields.
# -------------------------------------------------------------
convergence_passed = bool(
    disk_utility_summary[
        "converged_without_warning"
    ].astype(bool).all()
)

add_final_validation_check(
    check_id="M_ALL_CONVERGED",
    description=(
        "All four models converged without warnings."
    ),
    passed=convergence_passed,
    evidence=(
        f"converged_count="
        f"{int(disk_utility_summary['converged_without_warning'].astype(bool).sum())}"
    ),
)

critical_utility_columns = [
    "validation_accuracy",
    "validation_macro_f1",
    "final_test_accuracy",
    "final_test_macro_f1",
    "train_validation_accuracy_gap",
    "validation_train_loss_gap",
]

critical_privacy_columns = [
    "calibration_auc",
    "test_auc",
    "bootstrap_auc_lower",
    "bootstrap_auc_upper",
    "test_advantage_at_calibrated_threshold",
    "test_tpr_at_1pct_fpr",
    "test_tpr_at_0_1pct_fpr",
]

utility_values_finite = bool(
    np.isfinite(
        disk_utility_summary[
            critical_utility_columns
        ].to_numpy(dtype=float)
    ).all()
)

privacy_values_finite = bool(
    np.isfinite(
        disk_privacy_metrics[
            critical_privacy_columns
        ].to_numpy(dtype=float)
    ).all()
)

add_final_validation_check(
    check_id="N_UTILITY_FINITE",
    description=(
        "All critical utility metrics are finite."
    ),
    passed=utility_values_finite,
    evidence=(
        f"columns={critical_utility_columns}"
    ),
)

add_final_validation_check(
    check_id="N_PRIVACY_FINITE",
    description=(
        "All critical privacy metrics are finite."
    ),
    passed=privacy_values_finite,
    evidence=(
        f"columns={critical_privacy_columns}"
    ),
)


# -------------------------------------------------------------
# Reload each model and reproduce validation utility.
# -------------------------------------------------------------
for c_value in LR_C_VALUES:
    experiment_id = build_experiment_id(
        c_value
    )

    model_path = required_lr_artifacts[
        f"model_{experiment_id}"
    ]

    reloaded_model = joblib.load(
        model_path
    )

    reloaded_validation_predictions = (
        reloaded_model.predict(
            X_model_validation
        )
    )

    reproduced_validation_accuracy = float(
        accuracy_score(
            y_model_validation,
            reloaded_validation_predictions,
        )
    )

    reproduced_validation_macro_f1 = float(
        f1_score(
            y_model_validation,
            reloaded_validation_predictions,
            average="macro",
            zero_division=0,
        )
    )

    saved_model_row = (
        disk_utility_summary.loc[
            np.isclose(
                disk_utility_summary[
                    "c_value"
                ].astype(float),
                float(c_value),
            )
        ]
    )

    assert len(saved_model_row) == 1

    saved_model_row = (
        saved_model_row.iloc[0]
    )

    utility_reproduced = bool(
        np.isclose(
            reproduced_validation_accuracy,
            float(
                saved_model_row[
                    "validation_accuracy"
                ]
            ),
            atol=1e-12,
            rtol=0.0,
        )
        and np.isclose(
            reproduced_validation_macro_f1,
            float(
                saved_model_row[
                    "validation_macro_f1"
                ]
            ),
            atol=1e-12,
            rtol=0.0,
        )
    )

    add_final_validation_check(
        check_id=(
            f"M_RELOAD_C_{str(c_value).replace('.', '_')}"
        ),
        description=(
            f"Serialized model for C={c_value:g} "
            "reproduces saved validation utility."
        ),
        passed=utility_reproduced,
        evidence=(
            f"accuracy="
            f"{reproduced_validation_accuracy:.12f}; "
            f"macro_f1="
            f"{reproduced_validation_macro_f1:.12f}"
        ),
    )


# -------------------------------------------------------------
# Validate archived attack-score files.
# -------------------------------------------------------------
for c_value in LR_C_VALUES:
    experiment_id = build_experiment_id(
        c_value
    )

    for attack_stage in [
        "calibration",
        "test",
    ]:
        artifact_key = (
            f"{attack_stage}_scores_"
            f"{experiment_id}"
        )

        stage_scores = pd.read_csv(
            required_lr_artifacts[
                artifact_key
            ]
        )

        membership_counts = (
            stage_scores[
                "membership_label"
            ]
            .value_counts()
            .reindex(
                [0, 1],
                fill_value=0,
            )
            .to_dict()
        )

        score_file_valid = bool(
            len(stage_scores) == 10_000
            and stage_scores[
                "record_id"
            ].is_unique
            and membership_counts
            == {
                0: 5_000,
                1: 5_000,
            }
        )

        add_final_validation_check(
            check_id=(
                f"S_{attack_stage.upper()}_"
                f"{str(c_value).replace('.', '_')}"
            ),
            description=(
                f"{attack_stage.capitalize()} score file "
                f"for C={c_value:g} has correct structure."
            ),
            passed=score_file_valid,
            evidence=(
                f"rows={len(stage_scores)}; "
                f"membership_counts={membership_counts}"
            ),
        )

    class_reference = pd.read_csv(
        required_lr_artifacts[
            f"class_reference_{experiment_id}"
        ]
    )

    reference_classes = sorted(
        class_reference[
            "class_label"
        ].astype(int).tolist()
    )

    reference_counts = {
        int(row["class_label"]): int(
            row["reference_count"]
        )
        for _, row in (
            class_reference.iterrows()
        )
    }

    reference_valid = bool(
        len(class_reference) == 2
        and reference_classes == [0, 1]
        and reference_counts
        == {
            0: 2_211,
            1: 2_789,
        }
    )

    add_final_validation_check(
        check_id=(
            f"S_REFERENCE_"
            f"{str(c_value).replace('.', '_')}"
        ),
        description=(
            f"Class reference for C={c_value:g} "
            "has the expected classes and counts."
        ),
        passed=reference_valid,
        evidence=(
            f"reference_counts={reference_counts}"
        ),
    )


# -------------------------------------------------------------
# Confirm strongest-attack summaries match the full results.
# -------------------------------------------------------------
strongest_summary_matches = True
strongest_evidence = []

for c_value in LR_C_VALUES:
    privacy_subset = (
        disk_privacy_metrics.loc[
            np.isclose(
                disk_privacy_metrics[
                    "c_value"
                ].astype(float),
                float(c_value),
            )
        ]
    )

    strongest_privacy_row = (
        privacy_subset.sort_values(
            by="test_auc",
            ascending=False,
        ).iloc[0]
    )

    strongest_summary_row = (
        disk_strongest_by_c.loc[
            np.isclose(
                disk_strongest_by_c[
                    "c_value"
                ].astype(float),
                float(c_value),
            )
        ]
    )

    if len(strongest_summary_row) != 1:
        strongest_summary_matches = False
        continue

    strongest_summary_row = (
        strongest_summary_row.iloc[0]
    )

    row_matches = bool(
        strongest_summary_row[
            "highest_leakage_attack"
        ]
        == strongest_privacy_row[
            "attack_name"
        ]
        and np.isclose(
            float(
                strongest_summary_row[
                    "maximum_observed_test_auc"
                ]
            ),
            float(
                strongest_privacy_row[
                    "test_auc"
                ]
            ),
            atol=1e-12,
            rtol=0.0,
        )
    )

    strongest_summary_matches = (
        strongest_summary_matches
        and row_matches
    )

    strongest_evidence.append(
        (
            f"C={c_value:g}: "
            f"{strongest_privacy_row['attack_name']} "
            f"AUC={strongest_privacy_row['test_auc']:.6f}"
        )
    )

add_final_validation_check(
    check_id="P_STRONGEST_MATCH",
    description=(
        "Strongest-attack summary agrees with "
        "the complete privacy table."
    ),
    passed=strongest_summary_matches,
    evidence="; ".join(
        strongest_evidence
    ),
)


# -------------------------------------------------------------
# Validate figure files.
# -------------------------------------------------------------
figure_keys = [
    "validation_utility_figure",
    "attack_auc_figure",
    "privacy_utility_figure",
]

all_figures_nonempty = all(
    required_lr_artifacts[
        figure_key
    ].stat().st_size > 0
    for figure_key in figure_keys
)

add_final_validation_check(
    check_id="F_FIGURES",
    description=(
        "All three experiment figures exist "
        "and are nonempty."
    ),
    passed=all_figures_nonempty,
    evidence=(
        f"figure_count={len(figure_keys)}"
    ),
)


# -------------------------------------------------------------
# Save and verify the final validation report.
# -------------------------------------------------------------
lr_final_validation_report = (
    pd.DataFrame(
        final_validation_records
    )
)

failed_final_checks = (
    lr_final_validation_report.loc[
        ~lr_final_validation_report[
            "passed"
        ],
        [
            "check_id",
            "description",
            "evidence",
        ],
    ]
)

assert failed_final_checks.empty, (
    "One or more final Logistic Regression "
    "checks failed:\n"
    + failed_final_checks.to_string(
        index=False
    )
)

final_validation_report_path = (
    lr_results_directory
    / "sst2_lr_final_validation_report.csv"
)

lr_final_validation_report.to_csv(
    final_validation_report_path,
    index=False,
)

display(
    lr_final_validation_report
)

print(
    f"All {len(lr_final_validation_report)} "
    "final Logistic Regression checks passed."
)


# -------------------------------------------------------------
# Create a concise publication-oriented summary.
# -------------------------------------------------------------
pareto_by_c = (
    disk_tradeoff_long
    .groupby("c_value")[
        "pareto_efficient"
    ]
    .apply(
        lambda values:
        bool(
            pd.Series(values)
            .astype(bool)
            .all()
        )
    )
    .rename(
        "pareto_efficient_for_all_attacks"
    )
    .reset_index()
)

lr_publication_summary = (
    disk_strongest_by_c[
        [
            "c_value",
            "highest_leakage_attack_display_name",
            "maximum_observed_test_auc",
            "maximum_auc_ci_lower",
            "maximum_auc_ci_upper",
            "validation_accuracy",
            "validation_macro_f1",
            "final_test_accuracy",
            "final_test_macro_f1",
            "train_validation_accuracy_gap",
            "validation_train_loss_gap",
            "test_advantage_at_calibrated_threshold",
            "test_tpr_at_1pct_fpr",
            "test_tpr_at_0_1pct_fpr",
        ]
    ]
    .merge(
        pareto_by_c,
        on="c_value",
        how="left",
        validate="one_to_one",
    )
    .sort_values(
        by="c_value"
    )
    .reset_index(drop=True)
)

publication_summary_path = (
    lr_results_directory
    / "sst2_lr_publication_summary.csv"
)

lr_publication_summary.to_csv(
    publication_summary_path,
    index=False,
)

publication_display = (
    lr_publication_summary.copy()
)

publication_numeric_columns = (
    publication_display
    .select_dtypes(
        include=[np.number]
    )
    .columns
)

publication_display[
    publication_numeric_columns
] = (
    publication_display[
        publication_numeric_columns
    ]
    .round(6)
)

display(
    publication_display
)


# -------------------------------------------------------------
# Create a simple Markdown-table helper.
# -------------------------------------------------------------
def dataframe_to_markdown_table(
    dataframe,
):
    """
    Convert a dataframe into a Markdown table without
    requiring an optional third-party formatter.
    """
    text_dataframe = (
        dataframe
        .fillna("")
        .astype(str)
    )

    header = (
        "| "
        + " | ".join(
            text_dataframe.columns
        )
        + " |"
    )

    separator = (
        "| "
        + " | ".join(
            ["---"]
            * len(
                text_dataframe.columns
            )
        )
        + " |"
    )

    rows = [
        (
            "| "
            + " | ".join(row)
            + " |"
        )
        for row in (
            text_dataframe.to_numpy()
        )
    ]

    return "\n".join(
        [header, separator]
        + rows
    )


# -------------------------------------------------------------
# Derive headline results for the standalone summary.
# -------------------------------------------------------------
best_validation_row = (
    disk_utility_summary.sort_values(
        by="validation_macro_f1",
        ascending=False,
    ).iloc[0]
)

best_final_test_row = (
    disk_utility_summary.sort_values(
        by="final_test_macro_f1",
        ascending=False,
    ).iloc[0]
)

strongest_overall_attack = (
    disk_privacy_metrics.sort_values(
        by="test_auc",
        ascending=False,
    ).iloc[0]
)

lowest_maximum_leakage_row = (
    disk_strongest_by_c.sort_values(
        by="maximum_observed_test_auc",
        ascending=True,
    ).iloc[0]
)

minimum_low_fpr_tpr = float(
    disk_privacy_metrics[
        "test_tpr_at_1pct_fpr"
    ].min()
)

maximum_low_fpr_tpr = float(
    disk_privacy_metrics[
        "test_tpr_at_1pct_fpr"
    ].max()
)


# -------------------------------------------------------------
# Save a standalone experiment summary.
# -------------------------------------------------------------
summary_report_path = (
    lr_results_directory
    / "SST2_LR_SWEEP_SUMMARY.md"
)

summary_table_for_report = (
    publication_display[
        [
            "c_value",
            "validation_macro_f1",
            "final_test_macro_f1",
            "highest_leakage_attack_display_name",
            "maximum_observed_test_auc",
            "maximum_auc_ci_lower",
            "maximum_auc_ci_upper",
            "train_validation_accuracy_gap",
            "validation_train_loss_gap",
            "test_tpr_at_1pct_fpr",
        ]
    ]
)

summary_report_text = f"""# SST-2 Logistic Regression Sweep Summary

Generated: {datetime.now(timezone.utc).isoformat()}

## Experimental Status

All {len(lr_final_validation_report)} final validation checks passed.

The experiment used the corrected SST-2 split bundle:

`{split_bundle_sha256}`

## Headline Results

- Best model-validation macro F1: `{best_validation_row['validation_macro_f1']:.6f}` at `C={best_validation_row['c_value']:g}`.
- Best final utility-test macro F1: `{best_final_test_row['final_test_macro_f1']:.6f}` at `C={best_final_test_row['c_value']:g}`.
- Strongest held-out attack: `{strongest_overall_attack['attack_display_name']}` at `C={strongest_overall_attack['c_value']:g}`, with ROC-AUC `{strongest_overall_attack['test_auc']:.6f}`.
- Lowest maximum observed leakage occurred at `C={lowest_maximum_leakage_row['c_value']:g}`, with strongest-attack AUC `{lowest_maximum_leakage_row['maximum_observed_test_auc']:.6f}`.
- TPR at 1% FPR ranged from `{minimum_low_fpr_tpr:.6f}` to `{maximum_low_fpr_tpr:.6f}` across all model-attack combinations.

## Publication-Oriented Summary

{dataframe_to_markdown_table(summary_table_for_report)}

## Main Finding

Weaker Logistic Regression regularization improved validation utility while increasing generalization gaps and held-out loss-based membership leakage. The leakage was statistically detectable for several configurations but remained operationally weak at conservative false-positive rates.

## Reproducibility Status

The fitted TF-IDF vectorizer, four serialized classifiers, record-level calibration and test scores, bootstrap results, threshold-transfer results, ROC points, integrated trade-off tables, and figures were preserved as experiment artifacts.
"""

summary_report_path.write_text(
    summary_report_text,
    encoding="utf-8",
)

assert summary_report_path.exists()


# -------------------------------------------------------------
# Generate checksums for the completed experiment package.
# -------------------------------------------------------------
checksum_artifacts = {
    **required_lr_artifacts,
    "final_validation_report": (
        final_validation_report_path
    ),
    "publication_summary": (
        publication_summary_path
    ),
    "standalone_summary_report": (
        summary_report_path
    ),
}


def calculate_file_sha256(
    file_path,
    chunk_size=1024 * 1024,
):
    """
    Calculate the SHA-256 checksum of one file.
    """
    digest = hashlib.sha256()

    with file_path.open("rb") as input_file:
        while True:
            chunk = input_file.read(
                chunk_size
            )

            if not chunk:
                break

            digest.update(chunk)

    return digest.hexdigest()


checksum_records = []

for artifact_name in sorted(
    checksum_artifacts
):
    artifact_path = (
        checksum_artifacts[
            artifact_name
        ]
    )

    checksum_records.append(
        {
            "artifact_name": artifact_name,
            "file_name": (
                artifact_path.name
            ),
            "relative_path": str(
                artifact_path.relative_to(
                    project_root
                )
            ),
            "size_bytes": int(
                artifact_path.stat().st_size
            ),
            "sha256": (
                calculate_file_sha256(
                    artifact_path
                )
            ),
        }
    )

lr_artifact_checksums = pd.DataFrame(
    checksum_records
)

bundle_checksum_material = "\n".join(
    (
        record["artifact_name"]
        + ":"
        + record["sha256"]
    )
    for record in checksum_records
)

lr_experiment_bundle_sha256 = (
    hashlib.sha256(
        bundle_checksum_material.encode(
            "utf-8"
        )
    ).hexdigest()
)

checksum_inventory_path = (
    lr_results_directory
    / "sst2_lr_artifact_checksums.csv"
)

checksum_metadata_path = (
    lr_results_directory
    / "sst2_lr_checksum_metadata.json"
)

lr_artifact_checksums.to_csv(
    checksum_inventory_path,
    index=False,
)

checksum_metadata = {
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "experiment_name": (
        "CARS2026_SST2_Logistic_Regression_Sweep"
    ),
    "artifact_count": int(
        len(lr_artifact_checksums)
    ),
    "checksum_algorithm": "SHA-256",
    "experiment_bundle_sha256": (
        lr_experiment_bundle_sha256
    ),
    "source_split_bundle_sha256": (
        split_bundle_sha256
    ),
    "all_final_validation_checks_passed": True,
    "final_validation_check_count": int(
        len(lr_final_validation_report)
    ),
}

checksum_metadata_path.write_text(
    json.dumps(
        checksum_metadata,
        indent=2,
    ),
    encoding="utf-8",
)

assert checksum_inventory_path.exists()
assert checksum_metadata_path.exists()

display(
    lr_artifact_checksums
)


# -------------------------------------------------------------
# Final status.
# -------------------------------------------------------------
print(
    "The SST-2 Logistic Regression sweep "
    "was finalized successfully."
)

print(
    "Final validation report saved to:\n"
    f"{final_validation_report_path}"
)

print(
    "Publication summary saved to:\n"
    f"{publication_summary_path}"
)

print(
    "Standalone experiment report saved to:\n"
    f"{summary_report_path}"
)

print(
    "Checksum inventory saved to:\n"
    f"{checksum_inventory_path}"
)

print(
    "Checksum metadata saved to:\n"
    f"{checksum_metadata_path}"
)

print(
    "Complete Logistic Regression experiment "
    "bundle SHA-256:\n"
    f"{lr_experiment_bundle_sha256}"
)
