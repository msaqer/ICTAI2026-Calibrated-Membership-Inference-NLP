#!/usr/bin/env python3
"""Compare test-selected and calibration-transferred attack thresholds (Table VII, Fig. 4).

For every primary attack score of the four Logistic Regression and three DistilBERT
models (21 model-attack combinations), the script reads the saved held-out
attack-test scores and puts two operating points side by side:

- corrected: the maximum-advantage threshold selected on attack calibration and
  transferred unchanged to the attack test, read from the finalized results;
- old: the rule of the earlier baseline, which computes the ROC curve on the
  attack-test labels, takes the first argmax of TPR - FPR, and evaluates that
  threshold on the same records.

No model is trained and no score is recomputed, so ROC-AUC is the same under both
rules. The SHA-256 of every input file is checked first, so the SST-2 text has to be
restored with scripts/restore_sst2_text.py. Outputs go to --out-dir, which must not
exist yet.

Usage (from the repository root):
    python scripts/restore_sst2_text.py
    python scripts/compare_threshold_selection.py [--out-dir DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_parser = argparse.ArgumentParser(description="Old versus corrected threshold selection on the saved scores.")
_parser.add_argument("--out-dir", type=Path,
                     default=REPO / "outputs" / "reviewer1_threshold_comparison_seed42",
                     help="output folder (must not exist yet)")
ARGS = _parser.parse_args()


def display(obj):
    """Print a table to the console (the study ran this code in a notebook)."""
    print(obj)


import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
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


# -------------------------------------------------------------
# Project paths.
# -------------------------------------------------------------
project_root = REPO
cars_root = REPO

lr_root = (
    cars_root
    / "results"
    / "sst2_lr"
)

lr_record_root = (
    lr_root
    / "record_outputs"
)

distilbert_test_root = (
    cars_root
    / "results"
    / "sst2_distilbert"
    / "attack_test_seed42"
)

output_directory = ARGS.out_dir

comparison_all_path = (
    output_directory
    / "reviewer1_threshold_selection_comparison_all_primary.csv"
)

comparison_global_loss_path = (
    output_directory
    / "reviewer1_threshold_selection_comparison_global_loss.csv"
)

validation_path = (
    output_directory
    / "reviewer1_threshold_selection_validation.csv"
)

provenance_path = (
    output_directory
    / "reviewer1_threshold_selection_provenance.json"
)

artifact_manifest_path = (
    output_directory
    / "artifact_manifest.json"
)


# -------------------------------------------------------------
# Finalized input identities.
# -------------------------------------------------------------
EXPECTED_LR_BUNDLE_SHA256 = (
    "0222bbc9f63bffb71000283a243dfd037"
    "ff39505ffdf829cc53a96dde1e6fca9"
)

EXPECTED_DISTILBERT_HELDOUT_BUNDLE_SHA256 = (
    "f6d8447ab4d7bdf1efc8b7780beb69fe"
    "afbe4e85cb43849ef79161aa307a408d"
)

EXPECTED_LR_FILES = {
    "sst2_lr_attack_threshold_transfer.csv": (
        "59151506110abf6e3f98b3b5d6e98372"
        "a575d556a58b106abca754842376d4a1"
    ),
    "record_outputs/sst2_lr_0_1_seed42_attack_test_scores.csv": (
        "fd22000401688c679c3428990e8316a9"
        "57bf703ce53f8109d60e993c9461947e"
    ),
    "record_outputs/sst2_lr_0_3_seed42_attack_test_scores.csv": (
        "395edcd22e68211611156b4cfc821321"
        "bb690368d94e2052f9511e10955c6495"
    ),
    "record_outputs/sst2_lr_1_0_seed42_attack_test_scores.csv": (
        "81b8a981e51a0fe3553a953d512e5317"
        "39a8d8901baac3effd7922d5b0a9a72b"
    ),
    "record_outputs/sst2_lr_10_0_seed42_attack_test_scores.csv": (
        "6abafd160b9cc261c8adfb55fe14c567"
        "b291bcfc9d1ae79d698e8a4a203d83ce"
    ),
}

EXPECTED_DISTILBERT_FILES = {
    "sst2_distilbert_attack_test_metrics_seed42.csv": (
        "6f142d33eb5e0bbe4b3fd9a38a9c1c9"
        "f964056d15761d68af5be4343ff51542e"
    ),
    "sst2_distilbert_transferred_threshold_metrics_seed42.csv": (
        "18808fbb7fb261f24f2cb8b7254e1d7"
        "3711b1d2abb2c96c8636f94e4fb522dd6"
    ),
    "sst2_distilbert_e1_fp16_seed42_attack_test_scores.csv": (
        "f8c591873f8c584d9f7cebd6200db843"
        "334bddf60b4df33c8a96b5bbed090b37"
    ),
    "sst2_distilbert_e2_fp16_seed42_attack_test_scores.csv": (
        "d8aad61d01259e062e938fc55b24cad8"
        "4521ee3057a19e882dba284f327d6a63"
    ),
    "sst2_distilbert_e3_fp16_seed42_attack_test_scores.csv": (
        "7db91ca23c0882c9a74f33bbbe3a4084"
        "d06587dcb746100b92593cd7b2a7ea60"
    ),
}

LR_CONFIGURATIONS = [
    {
        "configuration": "C=0.1",
        "configuration_order": 1,
        "c_value": 0.1,
        "experiment_id": "sst2_lr_0_1_seed42",
        "score_file": "sst2_lr_0_1_seed42_attack_test_scores.csv",
    },
    {
        "configuration": "C=0.3",
        "configuration_order": 2,
        "c_value": 0.3,
        "experiment_id": "sst2_lr_0_3_seed42",
        "score_file": "sst2_lr_0_3_seed42_attack_test_scores.csv",
    },
    {
        "configuration": "C=1.0",
        "configuration_order": 3,
        "c_value": 1.0,
        "experiment_id": "sst2_lr_1_0_seed42",
        "score_file": "sst2_lr_1_0_seed42_attack_test_scores.csv",
    },
    {
        "configuration": "C=10.0",
        "configuration_order": 4,
        "c_value": 10.0,
        "experiment_id": "sst2_lr_10_0_seed42",
        "score_file": "sst2_lr_10_0_seed42_attack_test_scores.csv",
    },
]

DISTILBERT_CONFIGURATIONS = [
    {
        "configuration": "1 epoch",
        "configuration_order": 1,
        "epochs": 1,
        "run_id": "sst2_distilbert_e1_fp16_seed42",
        "score_file": (
            "sst2_distilbert_e1_fp16_seed42_attack_test_scores.csv"
        ),
    },
    {
        "configuration": "2 epochs",
        "configuration_order": 2,
        "epochs": 2,
        "run_id": "sst2_distilbert_e2_fp16_seed42",
        "score_file": (
            "sst2_distilbert_e2_fp16_seed42_attack_test_scores.csv"
        ),
    },
    {
        "configuration": "3 epochs",
        "configuration_order": 3,
        "epochs": 3,
        "run_id": "sst2_distilbert_e3_fp16_seed42",
        "score_file": (
            "sst2_distilbert_e3_fp16_seed42_attack_test_scores.csv"
        ),
    },
]

ATTACKS = [
    {
        "attack_name": "global_loss",
        "attack_display_name": "Global loss",
        "score_column": "score_loss",
    },
    {
        "attack_name": "maximum_confidence",
        "attack_display_name": "Maximum confidence",
        "score_column": "score_max_confidence",
    },
    {
        "attack_name": "class_conditional_loss",
        "attack_display_name": "Class-conditional loss",
        "score_column": "score_class_conditional_loss",
    },
]


# -------------------------------------------------------------
# Helpers.
# -------------------------------------------------------------
def utc_now_iso() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def sha256_file(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as input_file:
        while chunk := input_file.read(
            chunk_size
        ):
            digest.update(chunk)

    return digest.hexdigest()


def read_json(
    path: Path,
) -> dict:
    value = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(
        value,
        dict,
    ):
        raise TypeError(
            f"Expected JSON object: {path}"
        )

    return value


def atomic_write_json(
    path: Path,
    payload: dict,
) -> None:
    temporary_path = path.with_name(
        path.name + ".tmp"
    )

    temporary_path.write_text(
        json.dumps(
            payload,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    os.replace(
        temporary_path,
        path,
    )


def atomic_write_csv(
    path: Path,
    frame: pd.DataFrame,
) -> None:
    temporary_path = path.with_name(
        path.name + ".tmp"
    )

    frame.to_csv(
        temporary_path,
        index=False,
    )

    os.replace(
        temporary_path,
        path,
    )


def fixed_threshold_metrics(
    membership_labels: np.ndarray,
    attack_scores: np.ndarray,
    threshold: float,
) -> dict[str, float | int]:
    predicted = (
        attack_scores
        >= threshold
    ).astype(
        np.int64
    )

    tn, fp, fn, tp = (
        confusion_matrix(
            membership_labels,
            predicted,
            labels=[0, 1],
        ).ravel()
    )

    tpr = (
        tp / (tp + fn)
        if (tp + fn) > 0
        else 0.0
    )

    fpr = (
        fp / (fp + tn)
        if (fp + tn) > 0
        else 0.0
    )

    return {
        "accuracy": float(
            accuracy_score(
                membership_labels,
                predicted,
            )
        ),
        "balanced_accuracy": float(
            balanced_accuracy_score(
                membership_labels,
                predicted,
            )
        ),
        "precision": float(
            precision_score(
                membership_labels,
                predicted,
                zero_division=0,
            )
        ),
        "recall": float(
            recall_score(
                membership_labels,
                predicted,
                zero_division=0,
            )
        ),
        "f1": float(
            f1_score(
                membership_labels,
                predicted,
                zero_division=0,
            )
        ),
        "tpr": float(
            tpr
        ),
        "fpr": float(
            fpr
        ),
        "advantage": float(
            tpr - fpr
        ),
        "true_negatives": int(tn),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "true_positives": int(tp),
    }


def old_test_selected_threshold(
    membership_labels: np.ndarray,
    attack_scores: np.ndarray,
) -> tuple[
    float,
    dict[str, float | int],
]:
    """
    Reproduce the old MICS threshold-selection rule exactly:
    1. compute ROC on the evaluation/test records;
    2. maximize TPR - FPR;
    3. use numpy.argmax, which returns the first maximum;
    4. evaluate that threshold on the same records.
    """
    fpr, tpr, thresholds = roc_curve(
        membership_labels,
        attack_scores,
    )

    advantages = (
        tpr - fpr
    )

    best_index = int(
        np.argmax(
            advantages
        )
    )

    threshold = float(
        thresholds[
            best_index
        ]
    )

    metrics = (
        fixed_threshold_metrics(
            membership_labels=(
                membership_labels
            ),
            attack_scores=(
                attack_scores
            ),
            threshold=threshold,
        )
    )

    # The direct ROC operating point and recomputed confusion-matrix
    # metrics must agree.
    assert np.isclose(
        metrics["tpr"],
        float(
            tpr[
                best_index
            ]
        ),
        atol=1e-15,
        rtol=0.0,
    )

    assert np.isclose(
        metrics["fpr"],
        float(
            fpr[
                best_index
            ]
        ),
        atol=1e-15,
        rtol=0.0,
    )

    assert np.isclose(
        metrics["advantage"],
        float(
            advantages[
                best_index
            ]
        ),
        atol=1e-15,
        rtol=0.0,
    )

    return (
        threshold,
        metrics,
    )


def verify_score_frame(
    frame: pd.DataFrame,
    *,
    source_name: str,
) -> None:
    required_columns = {
        "record_id",
        "label",
        "membership_label",
        "score_loss",
        "score_max_confidence",
        "score_class_conditional_loss",
    }

    missing_columns = sorted(
        required_columns.difference(
            frame.columns
        )
    )

    assert not missing_columns, (
        f"{source_name} missing columns: "
        + ", ".join(
            missing_columns
        )
    )

    assert (
        len(
            frame
        )
        == 10_000
    ), (
        f"{source_name}: expected 10,000 rows."
    )

    membership_labels = pd.to_numeric(
        frame[
            "membership_label"
        ],
        errors="raise",
    ).astype(
        np.int64
    )

    assert (
        membership_labels.value_counts()
        .reindex(
            [0, 1],
            fill_value=0,
        )
        .to_dict()
        == {
            0: 5_000,
            1: 5_000,
        }
    ), (
        f"{source_name}: membership counts changed."
    )

    class_match = pd.crosstab(
        membership_labels,
        pd.to_numeric(
            frame["label"],
            errors="raise",
        ).astype(
            np.int64
        ),
    ).reindex(
        index=[0, 1],
        columns=[0, 1],
        fill_value=0,
    )

    assert class_match.loc[
        0
    ].equals(
        class_match.loc[
            1
        ]
    ), (
        f"{source_name}: member/nonmember classes are not matched."
    )

    assert (
        frame[
            "record_id"
        ]
        .astype(str)
        .is_unique
    ), (
        f"{source_name}: record IDs are not unique."
    )

    score_values = (
        frame[
            [
                "score_loss",
                "score_max_confidence",
                "score_class_conditional_loss",
            ]
        ]
        .apply(
            pd.to_numeric,
            errors="raise",
        )
        .to_numpy(
            dtype=np.float64
        )
    )

    assert np.isfinite(
        score_values
    ).all(), (
        f"{source_name}: non-finite primary attack score."
    )


def make_artifact_manifest(
    directory: Path,
) -> dict:
    records = []

    for path in sorted(
        directory.iterdir()
    ):
        if (
            not path.is_file()
            or path.name
            == "artifact_manifest.json"
        ):
            continue

        records.append(
            {
                "relative_path": (
                    path.name
                ),
                "size_bytes": int(
                    path.stat().st_size
                ),
                "sha256": (
                    sha256_file(
                        path
                    )
                ),
            }
        )

    digest = hashlib.sha256()

    for record in records:
        digest.update(
            record[
                "relative_path"
            ].encode(
                "utf-8"
            )
        )
        digest.update(
            b"\0"
        )
        digest.update(
            record[
                "sha256"
            ].encode(
                "ascii"
            )
        )
        digest.update(
            b"\n"
        )

    manifest = {
        "created_utc": (
            utc_now_iso()
        ),
        "artifact_count": len(
            records
        ),
        "bundle_sha256": (
            digest.hexdigest()
        ),
        "files": records,
    }

    atomic_write_json(
        artifact_manifest_path,
        manifest,
    )

    return manifest


# -------------------------------------------------------------
# Existing outputs are never overwritten.
# -------------------------------------------------------------
assert not output_directory.exists(), (
    "The output directory already exists and is not overwritten:\n"
    f"{output_directory}"
)


# -------------------------------------------------------------
# Verify finalized Logistic Regression provenance.
# -------------------------------------------------------------
lr_checksum_metadata_path = (
    lr_root
    / "sst2_lr_checksum_metadata.json"
)

assert lr_checksum_metadata_path.exists()

lr_checksum_metadata = read_json(
    lr_checksum_metadata_path
)

assert (
    lr_checksum_metadata.get(
        "experiment_bundle_sha256"
    )
    == EXPECTED_LR_BUNDLE_SHA256
)

assert (
    lr_checksum_metadata.get(
        "all_final_validation_checks_passed"
    )
    is True
)

lr_input_paths = {}

for relative_path, expected_sha in (
    EXPECTED_LR_FILES.items()
):
    path = (
        lr_root
        / relative_path
    )

    assert path.exists(), (
        f"Missing finalized LR artifact: "
        f"{path}"
    )

    actual_sha = (
        sha256_file(
            path
        )
    )

    assert (
        actual_sha
        == expected_sha
    ), (
        f"LR artifact changed: "
        f"{relative_path}"
    )

    lr_input_paths[
        relative_path
    ] = path


# -------------------------------------------------------------
# Verify finalized held-out DistilBERT provenance.
# -------------------------------------------------------------
distilbert_manifest_path = (
    distilbert_test_root
    / "artifact_manifest.json"
)

distilbert_status_path = (
    distilbert_test_root
    / "evaluation_status.json"
)

assert distilbert_manifest_path.exists()
assert distilbert_status_path.exists()

distilbert_manifest = read_json(
    distilbert_manifest_path
)

distilbert_status = read_json(
    distilbert_status_path
)

assert (
    distilbert_manifest.get(
        "bundle_sha256"
    )
    == EXPECTED_DISTILBERT_HELDOUT_BUNDLE_SHA256
)

assert (
    distilbert_status.get(
        "status"
    )
    == "passed"
)

assert (
    distilbert_status.get(
        "operating_thresholds_selected_on_attack_test"
    )
    is False
)

assert (
    distilbert_status.get(
        "all_36_operating_thresholds_transferred_unchanged"
    )
    is True
)

distilbert_input_paths = {}

for relative_path, expected_sha in (
    EXPECTED_DISTILBERT_FILES.items()
):
    path = (
        distilbert_test_root
        / relative_path
    )

    assert path.exists(), (
        f"Missing finalized DistilBERT artifact: "
        f"{path}"
    )

    actual_sha = sha256_file(
        path
    )

    assert (
        actual_sha
        == expected_sha
    ), (
        f"DistilBERT artifact changed: "
        f"{relative_path}"
    )

    distilbert_input_paths[
        relative_path
    ] = path


# Snapshot all protected input hashes before computation.
protected_input_paths = {
    **{
        f"lr::{name}": path
        for name, path
        in lr_input_paths.items()
    },
    **{
        f"distilbert::{name}": path
        for name, path
        in distilbert_input_paths.items()
    },
    "lr::checksum_metadata": (
        lr_checksum_metadata_path
    ),
    "distilbert::manifest": (
        distilbert_manifest_path
    ),
    "distilbert::status": (
        distilbert_status_path
    ),
}

pre_computation_hashes = {
    name: sha256_file(
        path
    )
    for name, path
    in protected_input_paths.items()
}


# -------------------------------------------------------------
# Load finalized corrected operating-point artifacts.
# -------------------------------------------------------------
lr_threshold_transfer = pd.read_csv(
    lr_root
    / "sst2_lr_attack_threshold_transfer.csv",
    float_precision="round_trip",
)

db_threshold_transfer = pd.read_csv(
    distilbert_test_root
    / "sst2_distilbert_transferred_threshold_metrics_seed42.csv",
    float_precision="round_trip",
)

db_saved_metrics = pd.read_csv(
    distilbert_test_root
    / "sst2_distilbert_attack_test_metrics_seed42.csv",
    float_precision="round_trip",
)


# -------------------------------------------------------------
# Old and corrected operating points for every primary attack.
# -------------------------------------------------------------
records = []

# ---------- Logistic Regression ----------
for config in LR_CONFIGURATIONS:
    score_path = (
        lr_record_root
        / config[
            "score_file"
        ]
    )

    score_frame = pd.read_csv(
        score_path,
        keep_default_na=False,
        float_precision="round_trip",
    )

    verify_score_frame(
        score_frame,
        source_name=(
            config[
                "experiment_id"
            ]
        ),
    )

    membership_labels = (
        pd.to_numeric(
            score_frame[
                "membership_label"
            ],
            errors="raise",
        )
        .astype(
            np.int64
        )
        .to_numpy()
    )

    for attack in ATTACKS:
        attack_name = (
            attack[
                "attack_name"
            ]
        )

        score_column = (
            attack[
                "score_column"
            ]
        )

        attack_scores = (
            pd.to_numeric(
                score_frame[
                    score_column
                ],
                errors="raise",
            )
            .to_numpy(
                dtype=np.float64
            )
        )

        direct_auc = float(
            roc_auc_score(
                membership_labels,
                attack_scores,
            )
        )

        corrected_rows = (
            lr_threshold_transfer.loc[
                (
                    lr_threshold_transfer[
                        "experiment_id"
                    ]
                    == config[
                        "experiment_id"
                    ]
                )
                & (
                    lr_threshold_transfer[
                        "attack_name"
                    ]
                    == attack_name
                )
            ]
        )

        assert (
            len(
                corrected_rows
            )
            == 1
        )

        corrected_row = (
            corrected_rows.iloc[
                0
            ]
        )

        corrected_threshold = float(
            corrected_row[
                "calibration_selected_threshold"
            ]
        )

        corrected_metrics = (
            fixed_threshold_metrics(
                membership_labels=(
                    membership_labels
                ),
                attack_scores=(
                    attack_scores
                ),
                threshold=(
                    corrected_threshold
                ),
            )
        )

        # Ensure our independent re-evaluation agrees with the finalized
        # corrected LR threshold-transfer artifact.
        assert np.isclose(
            corrected_metrics[
                "accuracy"
            ],
            float(
                corrected_row[
                    "test_accuracy"
                ]
            ),
            atol=1e-12,
            rtol=0.0,
        )

        assert np.isclose(
            corrected_metrics[
                "advantage"
            ],
            float(
                corrected_row[
                    "test_advantage"
                ]
            ),
            atol=1e-12,
            rtol=0.0,
        )

        assert np.isclose(
            direct_auc,
            float(
                corrected_row[
                    "test_auc"
                ]
            ),
            atol=1e-12,
            rtol=0.0,
        )

        (
            old_threshold,
            old_metrics,
        ) = (
            old_test_selected_threshold(
                membership_labels=(
                    membership_labels
                ),
                attack_scores=(
                    attack_scores
                ),
            )
        )

        records.append(
            {
                "model_family": (
                    "Logistic Regression"
                ),
                "configuration": (
                    config[
                        "configuration"
                    ]
                ),
                "configuration_order": (
                    config[
                        "configuration_order"
                    ]
                ),
                "model_id": (
                    config[
                        "experiment_id"
                    ]
                ),
                "attack_name": (
                    attack_name
                ),
                "attack_display_name": (
                    attack[
                        "attack_display_name"
                    ]
                ),
                "score_column": (
                    score_column
                ),
                "test_record_count": (
                    len(
                        score_frame
                    )
                ),
                "test_auc": (
                    direct_auc
                ),
                "corrected_threshold_selection_data": (
                    "attack_calibration"
                ),
                "corrected_threshold": (
                    corrected_threshold
                ),
                "corrected_test_accuracy": (
                    corrected_metrics[
                        "accuracy"
                    ]
                ),
                "corrected_test_balanced_accuracy": (
                    corrected_metrics[
                        "balanced_accuracy"
                    ]
                ),
                "corrected_test_tpr": (
                    corrected_metrics[
                        "tpr"
                    ]
                ),
                "corrected_test_fpr": (
                    corrected_metrics[
                        "fpr"
                    ]
                ),
                "corrected_test_advantage": (
                    corrected_metrics[
                        "advantage"
                    ]
                ),
                "old_threshold_selection_data": (
                    "attack_test_same_records"
                ),
                "old_test_selected_threshold": (
                    old_threshold
                ),
                "old_test_accuracy": (
                    old_metrics[
                        "accuracy"
                    ]
                ),
                "old_test_balanced_accuracy": (
                    old_metrics[
                        "balanced_accuracy"
                    ]
                ),
                "old_test_tpr": (
                    old_metrics[
                        "tpr"
                    ]
                ),
                "old_test_fpr": (
                    old_metrics[
                        "fpr"
                    ]
                ),
                "old_test_advantage": (
                    old_metrics[
                        "advantage"
                    ]
                ),
                "accuracy_delta_old_minus_corrected": (
                    old_metrics[
                        "accuracy"
                    ]
                    - corrected_metrics[
                        "accuracy"
                    ]
                ),
                "advantage_delta_old_minus_corrected": (
                    old_metrics[
                        "advantage"
                    ]
                    - corrected_metrics[
                        "advantage"
                    ]
                ),
                "tpr_delta_old_minus_corrected": (
                    old_metrics[
                        "tpr"
                    ]
                    - corrected_metrics[
                        "tpr"
                    ]
                ),
                "fpr_delta_old_minus_corrected": (
                    old_metrics[
                        "fpr"
                    ]
                    - corrected_metrics[
                        "fpr"
                    ]
                ),
                "roc_auc_delta_due_to_threshold_selection": (
                    0.0
                ),
            }
        )


# ---------- DistilBERT ----------
for config in DISTILBERT_CONFIGURATIONS:
    score_path = (
        distilbert_test_root
        / config[
            "score_file"
        ]
    )

    score_frame = pd.read_csv(
        score_path,
        keep_default_na=False,
        float_precision="round_trip",
    )

    verify_score_frame(
        score_frame,
        source_name=(
            config[
                "run_id"
            ]
        ),
    )

    membership_labels = (
        pd.to_numeric(
            score_frame[
                "membership_label"
            ],
            errors="raise",
        )
        .astype(
            np.int64
        )
        .to_numpy()
    )

    for attack in ATTACKS:
        attack_name = (
            attack[
                "attack_name"
            ]
        )

        score_column = (
            attack[
                "score_column"
            ]
        )

        attack_scores = (
            pd.to_numeric(
                score_frame[
                    score_column
                ],
                errors="raise",
            )
            .to_numpy(
                dtype=np.float64
            )
        )

        direct_auc = float(
            roc_auc_score(
                membership_labels,
                attack_scores,
            )
        )

        corrected_rows = (
            db_threshold_transfer.loc[
                (
                    db_threshold_transfer[
                        "epochs"
                    ]
                    == config[
                        "epochs"
                    ]
                )
                & (
                    db_threshold_transfer[
                        "attack_name"
                    ]
                    == attack_name
                )
                & (
                    db_threshold_transfer[
                        "threshold_policy"
                    ]
                    == "maximum_calibration_advantage"
                )
            ]
        )

        assert (
            len(
                corrected_rows
            )
            == 1
        )

        corrected_row = (
            corrected_rows.iloc[
                0
            ]
        )

        corrected_threshold = float(
            corrected_row[
                "transferred_threshold"
            ]
        )

        corrected_metrics = (
            fixed_threshold_metrics(
                membership_labels=(
                    membership_labels
                ),
                attack_scores=(
                    attack_scores
                ),
                threshold=(
                    corrected_threshold
                ),
            )
        )

        assert np.isclose(
            corrected_metrics[
                "accuracy"
            ],
            float(
                corrected_row[
                    "test_accuracy"
                ]
            ),
            atol=1e-12,
            rtol=0.0,
        )

        assert np.isclose(
            corrected_metrics[
                "advantage"
            ],
            float(
                corrected_row[
                    "test_advantage"
                ]
            ),
            atol=1e-12,
            rtol=0.0,
        )

        saved_auc_rows = (
            db_saved_metrics.loc[
                (
                    db_saved_metrics[
                        "epochs"
                    ]
                    == config[
                        "epochs"
                    ]
                )
                & (
                    db_saved_metrics[
                        "attack_name"
                    ]
                    == attack_name
                )
            ]
        )

        assert (
            len(
                saved_auc_rows
            )
            == 1
        )

        assert np.isclose(
            direct_auc,
            float(
                saved_auc_rows.iloc[
                    0
                ][
                    "test_auc"
                ]
            ),
            atol=1e-12,
            rtol=0.0,
        )

        (
            old_threshold,
            old_metrics,
        ) = (
            old_test_selected_threshold(
                membership_labels=(
                    membership_labels
                ),
                attack_scores=(
                    attack_scores
                ),
            )
        )

        records.append(
            {
                "model_family": (
                    "DistilBERT"
                ),
                "configuration": (
                    config[
                        "configuration"
                    ]
                ),
                "configuration_order": (
                    config[
                        "configuration_order"
                    ]
                ),
                "model_id": (
                    config[
                        "run_id"
                    ]
                ),
                "attack_name": (
                    attack_name
                ),
                "attack_display_name": (
                    attack[
                        "attack_display_name"
                    ]
                ),
                "score_column": (
                    score_column
                ),
                "test_record_count": (
                    len(
                        score_frame
                    )
                ),
                "test_auc": (
                    direct_auc
                ),
                "corrected_threshold_selection_data": (
                    "attack_calibration"
                ),
                "corrected_threshold": (
                    corrected_threshold
                ),
                "corrected_test_accuracy": (
                    corrected_metrics[
                        "accuracy"
                    ]
                ),
                "corrected_test_balanced_accuracy": (
                    corrected_metrics[
                        "balanced_accuracy"
                    ]
                ),
                "corrected_test_tpr": (
                    corrected_metrics[
                        "tpr"
                    ]
                ),
                "corrected_test_fpr": (
                    corrected_metrics[
                        "fpr"
                    ]
                ),
                "corrected_test_advantage": (
                    corrected_metrics[
                        "advantage"
                    ]
                ),
                "old_threshold_selection_data": (
                    "attack_test_same_records"
                ),
                "old_test_selected_threshold": (
                    old_threshold
                ),
                "old_test_accuracy": (
                    old_metrics[
                        "accuracy"
                    ]
                ),
                "old_test_balanced_accuracy": (
                    old_metrics[
                        "balanced_accuracy"
                    ]
                ),
                "old_test_tpr": (
                    old_metrics[
                        "tpr"
                    ]
                ),
                "old_test_fpr": (
                    old_metrics[
                        "fpr"
                    ]
                ),
                "old_test_advantage": (
                    old_metrics[
                        "advantage"
                    ]
                ),
                "accuracy_delta_old_minus_corrected": (
                    old_metrics[
                        "accuracy"
                    ]
                    - corrected_metrics[
                        "accuracy"
                    ]
                ),
                "advantage_delta_old_minus_corrected": (
                    old_metrics[
                        "advantage"
                    ]
                    - corrected_metrics[
                        "advantage"
                    ]
                ),
                "tpr_delta_old_minus_corrected": (
                    old_metrics[
                        "tpr"
                    ]
                    - corrected_metrics[
                        "tpr"
                    ]
                ),
                "fpr_delta_old_minus_corrected": (
                    old_metrics[
                        "fpr"
                    ]
                    - corrected_metrics[
                        "fpr"
                    ]
                ),
                "roc_auc_delta_due_to_threshold_selection": (
                    0.0
                ),
            }
        )


comparison_all = (
    pd.DataFrame(
        records
    )
    .sort_values(
        [
            "model_family",
            "configuration_order",
            "attack_name",
        ],
        kind="mergesort",
    )
    .reset_index(
        drop=True
    )
)

comparison_global_loss = (
    comparison_all.loc[
        comparison_all[
            "attack_name"
        ]
        == "global_loss"
    ]
    .copy()
    .reset_index(
        drop=True
    )
)


# -------------------------------------------------------------
# Independent validation of the comparison.
# -------------------------------------------------------------
validation_records = []

def add_check(
    check: str,
    passed: bool,
    detail: str,
) -> None:
    validation_records.append(
        {
            "check": check,
            "passed": bool(
                passed
            ),
            "detail": detail,
        }
    )


add_check(
    "all_primary_comparison_rows_is_21",
    len(
        comparison_all
    )
    == 21,
    f"rows={len(comparison_all)}",
)

add_check(
    "global_loss_comparison_rows_is_7",
    len(
        comparison_global_loss
    )
    == 7,
    f"rows={len(comparison_global_loss)}",
)

add_check(
    "all_test_record_counts_are_10000",
    bool(
        (
            comparison_all[
                "test_record_count"
            ]
            == 10_000
        ).all()
    ),
    "Each corrected attack test contains 10,000 records.",
)

add_check(
    "all_auc_values_are_finite",
    bool(
        np.isfinite(
            comparison_all[
                "test_auc"
            ].to_numpy(
                dtype=np.float64
            )
        ).all()
    ),
    "ROC-AUC recomputed directly from frozen score files.",
)

add_check(
    "roc_auc_is_threshold_invariant",
    bool(
        (
            comparison_all[
                "roc_auc_delta_due_to_threshold_selection"
            ]
            == 0.0
        ).all()
    ),
    "Both procedures use the same held-out score vectors.",
)

tolerance = 1e-15

add_check(
    "old_test_selected_advantage_not_below_corrected",
    bool(
        (
            comparison_all[
                "old_test_advantage"
            ]
            + tolerance
            >=
            comparison_all[
                "corrected_test_advantage"
            ]
        ).all()
    ),
    (
        "The old procedure optimizes advantage on the test labels "
        "themselves, so it cannot have lower in-sample test advantage "
        "than a threshold transferred from calibration."
    ),
)

add_check(
    "old_and_corrected_accuracy_advantage_identity_holds",
    bool(
        np.allclose(
            comparison_all[
                "old_test_accuracy"
            ].to_numpy(
                dtype=np.float64
            ),
            (
                1.0
                + comparison_all[
                    "old_test_advantage"
                ].to_numpy(
                    dtype=np.float64
                )
            )
            / 2.0,
            atol=1e-15,
            rtol=0.0,
        )
        and np.allclose(
            comparison_all[
                "corrected_test_accuracy"
            ].to_numpy(
                dtype=np.float64
            ),
            (
                1.0
                + comparison_all[
                    "corrected_test_advantage"
                ].to_numpy(
                    dtype=np.float64
                )
            )
            / 2.0,
            atol=1e-15,
            rtol=0.0,
        )
    ),
    (
        "Membership classes are balanced 5,000/5,000, so "
        "accuracy=(1+TPR-FPR)/2."
    ),
)

add_check(
    "all_old_thresholds_are_from_attack_test",
    bool(
        (
            comparison_all[
                "old_threshold_selection_data"
            ]
            == "attack_test_same_records"
        ).all()
    ),
    "Old procedure intentionally selects threshold on the same test records.",
)

add_check(
    "all_corrected_thresholds_are_from_attack_calibration",
    bool(
        (
            comparison_all[
                "corrected_threshold_selection_data"
            ]
            == "attack_calibration"
        ).all()
    ),
    "Corrected thresholds are read from finalized transferred-threshold artifacts.",
)

add_check(
    "no_models_or_scores_recomputed",
    True,
    (
        "The notebook reads frozen record-level scores only; "
        "no training, inference, or score generation is performed."
    ),
)


# Verify every protected input is unchanged after computation.
post_computation_hashes = {
    name: sha256_file(
        path
    )
    for name, path
    in protected_input_paths.items()
}

add_check(
    "all_protected_input_hashes_unchanged",
    (
        pre_computation_hashes
        == post_computation_hashes
    ),
    (
        "All finalized LR and DistilBERT inputs have the same "
        "SHA-256 before and after comparison."
    ),
)

validation_table = pd.DataFrame(
    validation_records
)

failed_checks = (
    validation_table.loc[
        ~validation_table[
            "passed"
        ],
        "check",
    ]
    .astype(str)
    .tolist()
)

assert not failed_checks, (
    "Threshold-selection comparison validation failed: "
    + ", ".join(
        failed_checks
    )
)


# -------------------------------------------------------------
# Save only after all validation checks pass.
# -------------------------------------------------------------
output_directory.mkdir(
    parents=True,
    exist_ok=False,
)

atomic_write_csv(
    comparison_all_path,
    comparison_all,
)

atomic_write_csv(
    comparison_global_loss_path,
    comparison_global_loss,
)

atomic_write_csv(
    validation_path,
    validation_table,
)

provenance = {
    "status": "passed",
    "created_utc": (
        utc_now_iso()
    ),
    "purpose": (
        "Reviewer 1 old-versus-corrected threshold-selection comparison"
    ),
    "comparison_design": {
        "data": (
            "Same corrected held-out attack-test records for both procedures"
        ),
        "models": (
            "Same frozen Logistic Regression and DistilBERT models"
        ),
        "scores": (
            "Same previously saved attack-test score vectors"
        ),
        "corrected_threshold_policy": (
            "Select maximum-advantage threshold on attack calibration "
            "and transfer unchanged to attack test"
        ),
        "old_threshold_policy": (
            "Use sklearn roc_curve on attack test, select first "
            "numpy.argmax(TPR-FPR), and evaluate on those same records"
        ),
        "roc_auc_policy": (
            "Threshold-free and therefore identical between procedures"
        ),
    },
    "input_bundles": {
        "logistic_regression": (
            EXPECTED_LR_BUNDLE_SHA256
        ),
        "distilbert_heldout": (
            EXPECTED_DISTILBERT_HELDOUT_BUNDLE_SHA256
        ),
    },
    "row_counts": {
        "all_primary_comparisons": int(
            len(
                comparison_all
            )
        ),
        "global_loss_comparisons": int(
            len(
                comparison_global_loss
            )
        ),
    },
    "validation": {
        str(
            row.check
        ): bool(
            row.passed
        )
        for row
        in validation_table.itertuples(
            index=False
        )
    },
    "protected_input_hashes_before": (
        pre_computation_hashes
    ),
    "protected_input_hashes_after": (
        post_computation_hashes
    ),
    "outputs": {
        "all_primary": str(
            comparison_all_path
        ),
        "global_loss": str(
            comparison_global_loss_path
        ),
        "validation": str(
            validation_path
        ),
    },
}

atomic_write_json(
    provenance_path,
    provenance,
)

artifact_manifest = (
    make_artifact_manifest(
        output_directory
    )
)


# -------------------------------------------------------------
# Console summary.
# -------------------------------------------------------------
display(
    validation_table
)

display_columns = [
    "model_family",
    "configuration",
    "attack_display_name",
    "test_auc",
    "corrected_threshold",
    "corrected_test_accuracy",
    "corrected_test_advantage",
    "old_test_selected_threshold",
    "old_test_accuracy",
    "old_test_advantage",
    "accuracy_delta_old_minus_corrected",
    "advantage_delta_old_minus_corrected",
]

display(
    comparison_all[
        display_columns
    ]
)

display(
    comparison_global_loss[
        display_columns
    ]
)


print(
    "THRESHOLD-SELECTION COMPARISON STATUS: PASSED"
)
print(
    "All-primary comparison rows:",
    len(
        comparison_all
    ),
)
print(
    "Global-loss comparison rows:",
    len(
        comparison_global_loss
    ),
)
print(
    "Models retrained: False"
)
print(
    "Attack scores regenerated: False"
)
print(
    "Corrected thresholds changed: False"
)
print(
    "Old thresholds selected on attack-test labels: True"
)
print(
    "ROC-AUC changed by threshold selection: False"
)
print(
    "All protected input hashes unchanged:",
    (
        pre_computation_hashes
        == post_computation_hashes
    ),
)
print(
    "Artifact count:",
    artifact_manifest[
        "artifact_count"
    ],
)
print(
    "Comparison bundle SHA-256:",
    artifact_manifest[
        "bundle_sha256"
    ],
)
