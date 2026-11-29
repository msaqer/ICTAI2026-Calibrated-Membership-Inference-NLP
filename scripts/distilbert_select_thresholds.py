#!/usr/bin/env python3
"""Compute DistilBERT attack-calibration metrics and freeze the attack thresholds (Step 8).

Reads the attack-calibration scores of the three frozen DistilBERT models
(results/sst2_distilbert/attack_calibration_seed42, Step 7), computes calibration
metrics with src/attack_metrics.py, and selects and freezes the operating thresholds
using calibration records only: the maximum-advantage threshold and the thresholds at
calibration FPR of at most 1% and 0.1%, for every attack score. The attack-test records
and the final utility test are not read, and no GPU is used.

The SHA-256 of every Step 7 file is checked first, so the SST-2 text has to be restored
with scripts/restore_sst2_text.py. Outputs go to --out-dir, which must not exist yet.

Usage (from the repository root):
    python scripts/restore_sst2_text.py
    python scripts/distilbert_select_thresholds.py [--out-dir DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
_parser.add_argument("--out-dir", type=Path, default=REPO / "outputs" / "attack_calibration_analysis_seed42",
                     help="output folder; the released results are under results/sst2_distilbert/attack_calibration_analysis_seed42")
ARGS = _parser.parse_args()

cars_root = REPO
distilbert_results_directory = REPO / "results" / "sst2_distilbert"   # inputs


def display(obj):
    """Print a table to the console (the study ran this code in a notebook)."""
    print(obj)


import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_curve


# -------------------------------------------------------------
# Frozen protocol constants.
# -------------------------------------------------------------
EXPECTED_STEP7_BUNDLE_SHA256 = (
    "a611d5a9927a795d087d7f0c000f286a"
    "604c3538baa699c8dc5990f8e582e8e4"
)

EXPECTED_ATTACK_METRICS_MODULE_SHA256 = (
    "f7374156b0d56b57b3b153c99b6d581e"
    "66fd52bd7fbb187f57f92cf2b18da023"
)

EXPECTED_RECORD_COUNT = 10_000
EXPECTED_MEMBER_COUNT = 5_000
EXPECTED_NONMEMBER_COUNT = 5_000
EXPECTED_CLASS_COUNTS_PER_MEMBERSHIP = {
    0: 2_211,
    1: 2_789,
}

BOOTSTRAP_ITERATIONS = 2_000
BOOTSTRAP_CONFIDENCE_LEVEL = 0.95
BOOTSTRAP_SEED = 42

LOW_FPR_TARGETS = [
    0.01,
    0.001,
]

TOP_RISK_FRACTIONS = [
    0.01,
    0.05,
]

ATTACK_DEFINITIONS = [
    {
        "attack_name": "global_loss",
        "attack_display_name": "Global loss",
        "score_column": "score_loss",
        "analysis_role": "primary",
        "score_definition": "negative per-record cross-entropy loss",
    },
    {
        "attack_name": "maximum_confidence",
        "attack_display_name": "Maximum confidence",
        "score_column": "score_max_confidence",
        "analysis_role": "primary",
        "score_definition": "maximum predicted class probability",
    },
    {
        "attack_name": "class_conditional_loss",
        "attack_display_name": "Class-conditional loss",
        "score_column": "score_class_conditional_loss",
        "analysis_role": "primary",
        "score_definition": (
            "standardized loss relative to calibration nonmembers "
            "from the same true class"
        ),
    },
    {
        "attack_name": "negative_entropy",
        "attack_display_name": "Negative prediction entropy",
        "score_column": "score_negative_entropy",
        "analysis_role": "diagnostic",
        "score_definition": "negative prediction entropy",
    },
]

RUN_EPOCHS = [1, 2, 3]


# -------------------------------------------------------------
# Paths.
# -------------------------------------------------------------
step7_directory = (
    distilbert_results_directory
    / "attack_calibration_seed42"
)

step7_status_path = (
    step7_directory
    / "evaluation_status.json"
)

step7_record_path = (
    step7_directory
    / "sst2_distilbert_attack_calibration_evaluation_record.json"
)

step7_manifest_path = (
    step7_directory
    / "artifact_manifest.json"
)

attack_metrics_module_path = (
    cars_root
    / "src"
    / "attack_metrics.py"
)

output_directory = ARGS.out_dir

status_path = (
    output_directory
    / "evaluation_status.json"
)

metrics_path = (
    output_directory
    / "sst2_distilbert_attack_calibration_metrics_seed42.csv"
)

thresholds_path = (
    output_directory
    / "sst2_distilbert_selected_attack_thresholds_seed42.csv"
)

roc_points_path = (
    output_directory
    / "sst2_distilbert_attack_calibration_roc_points_seed42.csv"
)

protocol_path = (
    output_directory
    / "sst2_distilbert_attack_protocol_freeze_seed42.json"
)

artifact_manifest_path = (
    output_directory
    / "artifact_manifest.json"
)


# -------------------------------------------------------------
# Helpers.
# -------------------------------------------------------------
def utc_now_iso() -> str:
    from datetime import datetime, timezone

    return datetime.now(
        timezone.utc
    ).isoformat()


def read_json(
    path: Path,
) -> dict[str, Any]:
    value = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    assert isinstance(value, dict), (
        f"Expected a JSON object in {path}"
    )

    return value


def atomic_write_json(
    path: Path,
    payload: dict[str, Any],
) -> None:
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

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
    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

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


def percentage_key(
    fraction: float,
) -> str:
    percentage = 100.0 * fraction

    return (
        f"{percentage:g}"
        .replace(".", "_")
        + "pct"
    )


def make_finite_transfer_threshold(
    selected_threshold: float,
    calibration_scores: np.ndarray,
) -> tuple[float, bool]:
    """
    Replace an infinite all-negative ROC threshold with the
    smallest representable finite value above the maximum
    calibration score. The finite replacement preserves the
    same calibration decisions and can be transferred exactly.
    """
    if np.isfinite(selected_threshold):
        return float(selected_threshold), False

    maximum_score = float(
        np.max(calibration_scores)
    )

    finite_threshold = float(
        np.nextafter(
            maximum_score,
            np.inf,
        )
    )

    if not np.isfinite(finite_threshold):
        raise FloatingPointError(
            "Could not construct a finite transfer threshold."
        )

    return finite_threshold, True


def write_artifact_manifest(
    directory: Path,
) -> dict[str, Any]:
    files = []

    for path in sorted(
        directory.rglob("*")
    ):
        if (
            not path.is_file()
            or path.name.endswith(".tmp")
            or path.name == "artifact_manifest.json"
        ):
            continue

        files.append(
            {
                "relative_path": str(
                    path.relative_to(directory)
                ),
                "size_bytes": int(
                    path.stat().st_size
                ),
                "sha256": sha256_file(path),
            }
        )

    bundle_digest = hashlib.sha256()

    for record in files:
        bundle_digest.update(
            record["relative_path"].encode(
                "utf-8"
            )
        )
        bundle_digest.update(b"\0")
        bundle_digest.update(
            record["sha256"].encode(
                "ascii"
            )
        )
        bundle_digest.update(b"\n")

    manifest = {
        "created_utc": utc_now_iso(),
        "artifact_count": len(files),
        "bundle_sha256": (
            bundle_digest.hexdigest()
        ),
        "files": files,
    }

    atomic_write_json(
        directory
        / "artifact_manifest.json",
        manifest,
    )

    return manifest


# -------------------------------------------------------------
# Preflight validation.
# -------------------------------------------------------------
required_paths = [
    step7_status_path,
    step7_record_path,
    step7_manifest_path,
    attack_metrics_module_path,
]

missing_paths = [
    str(path)
    for path in required_paths
    if not path.exists()
]

assert not missing_paths, (
    "Required Step 8 inputs are missing:\n"
    + "\n".join(missing_paths)
)

assert not output_directory.exists(), (
    "The Step 8 output directory already exists and is not overwritten:\n"
    f"{output_directory}"
)

step7_status = read_json(
    step7_status_path
)

step7_record = read_json(
    step7_record_path
)

step7_manifest = read_json(
    step7_manifest_path
)

assert step7_status.get("status") == "passed"
assert step7_record.get("status") == "passed"
assert (
    step7_manifest["bundle_sha256"]
    == EXPECTED_STEP7_BUNDLE_SHA256
)
assert (
    step7_record[
        "threshold_policy"
    ][
        "thresholds_selected_in_step7"
    ]
    is False
)
assert (
    step7_record[
        "threshold_policy"
    ][
        "attack_test_records_used"
    ]
    is False
)
assert (
    step7_record[
        "protected_data_access_in_step7"
    ][
        "attack_test_manifest_accessed"
    ]
    is False
)

# Verify every Step 7 artifact hash before using the score files.
step7_hash_checks = {}

for file_record in step7_manifest["files"]:
    artifact_path = (
        step7_directory
        / file_record["relative_path"]
    )

    step7_hash_checks[
        file_record["relative_path"]
    ] = (
        artifact_path.exists()
        and sha256_file(artifact_path)
        == file_record["sha256"]
    )

assert all(step7_hash_checks.values()), (
    "One or more Step 7 artifact hashes do not match."
)

attack_metrics_module_sha256 = sha256_file(
    attack_metrics_module_path
)

assert (
    attack_metrics_module_sha256
    == EXPECTED_ATTACK_METRICS_MODULE_SHA256
), (
    "attack_metrics.py does not match the finalized corrected module.\n"
    f"Expected: {EXPECTED_ATTACK_METRICS_MODULE_SHA256}\n"
    f"Current:  {attack_metrics_module_sha256}"
)

# Load the finalized module directly from its path.
module_spec = importlib.util.spec_from_file_location(
    "cars2026_attack_metrics_step8",
    attack_metrics_module_path,
)

assert module_spec is not None
assert module_spec.loader is not None

attack_metrics = importlib.util.module_from_spec(
    module_spec
)

module_spec.loader.exec_module(
    attack_metrics
)

required_functions = [
    "select_threshold_by_max_advantage",
    "evaluate_fixed_threshold",
    "calculate_tpr_at_fpr",
    "calculate_precision_at_top_fraction",
    "bootstrap_auc_confidence_interval",
]

for function_name in required_functions:
    assert hasattr(
        attack_metrics,
        function_name,
    ), (
        f"Required function missing from attack_metrics.py: "
        f"{function_name}"
    )


# -------------------------------------------------------------
# Create the output directory only after preflight passes.
# -------------------------------------------------------------
output_directory.mkdir(
    parents=True,
    exist_ok=False,
)

initial_status = {
    "status": "running",
    "created_utc": utc_now_iso(),
    "evaluation": (
        "sst2_distilbert_attack_calibration_"
        "threshold_selection_and_metrics"
    ),
    "step7_bundle_sha256": (
        step7_manifest["bundle_sha256"]
    ),
    "attack_metrics_module_path": str(
        attack_metrics_module_path
    ),
    "attack_metrics_module_sha256": (
        attack_metrics_module_sha256
    ),
    "attack_calibration_records_accessed": True,
    "attack_test_manifest_accessed": False,
    "attack_test_records_accessed": False,
    "thresholds_selected": False,
}

atomic_write_json(
    status_path,
    initial_status,
)


# -------------------------------------------------------------
# Load, align, and validate all three score files.
# -------------------------------------------------------------
score_frames: dict[int, pd.DataFrame] = {}
input_checks: dict[str, bool] = {}

reference_record_ids = None
reference_text_hashes = None
reference_labels = None
reference_membership_labels = None
reference_attack_roles = None

required_score_columns = {
    "record_id",
    "text_sha256",
    "label",
    "membership_label",
    "attack_stage",
    "attack_role",
    "run_id",
    "epochs",
    "score_loss",
    "score_max_confidence",
    "score_class_conditional_loss",
    "score_negative_entropy",
}

for epochs in RUN_EPOCHS:
    run_id = (
        f"sst2_distilbert_e{epochs}_fp16_seed42"
    )

    score_path = (
        step7_directory
        / (
            f"{run_id}_"
            "attack_calibration_scores.csv"
        )
    )

    assert score_path.exists(), (
        f"Missing Step 7 score file: {score_path}"
    )

    frame = pd.read_csv(
        score_path,
        keep_default_na=False,
    )

    missing_columns = sorted(
        required_score_columns.difference(
            frame.columns
        )
    )

    assert not missing_columns, (
        f"Missing columns for {run_id}: "
        + ", ".join(missing_columns)
    )

    frame["record_id"] = (
        frame["record_id"].astype(str)
    )
    frame["text_sha256"] = (
        frame["text_sha256"].astype(str)
    )
    frame["label"] = pd.to_numeric(
        frame["label"],
        errors="raise",
    ).astype(np.int64)
    frame["membership_label"] = pd.to_numeric(
        frame["membership_label"],
        errors="raise",
    ).astype(np.int64)
    frame["epochs"] = pd.to_numeric(
        frame["epochs"],
        errors="raise",
    ).astype(np.int64)

    input_checks.update(
        {
            f"e{epochs}_record_count_10000": (
                len(frame)
                == EXPECTED_RECORD_COUNT
            ),
            f"e{epochs}_record_ids_unique": (
                frame["record_id"].is_unique
            ),
            f"e{epochs}_run_id_matches": (
                frame["run_id"].nunique()
                == 1
                and frame["run_id"].iloc[0]
                == run_id
            ),
            f"e{epochs}_epochs_match": (
                frame["epochs"].nunique()
                == 1
                and int(
                    frame["epochs"].iloc[0]
                )
                == epochs
            ),
            f"e{epochs}_stage_is_calibration": (
                set(frame["attack_stage"])
                == {"calibration"}
            ),
            f"e{epochs}_membership_counts_match": (
                int(
                    (frame["membership_label"] == 1).sum()
                )
                == EXPECTED_MEMBER_COUNT
                and int(
                    (frame["membership_label"] == 0).sum()
                )
                == EXPECTED_NONMEMBER_COUNT
            ),
            f"e{epochs}_attack_roles_match_membership": (
                (
                    frame.loc[
                        frame["membership_label"] == 1,
                        "attack_role",
                    ]
                    == "member"
                ).all()
                and (
                    frame.loc[
                        frame["membership_label"] == 0,
                        "attack_role",
                    ]
                    == "nonmember"
                ).all()
            ),
            f"e{epochs}_class_counts_match": all(
                int(
                    (
                        (frame["membership_label"] == membership)
                        & (frame["label"] == class_label)
                    ).sum()
                )
                == expected_count
                for membership in [0, 1]
                for class_label, expected_count
                in EXPECTED_CLASS_COUNTS_PER_MEMBERSHIP.items()
            ),
            f"e{epochs}_all_attack_scores_finite": all(
                np.isfinite(
                    pd.to_numeric(
                        frame[
                            attack_definition[
                                "score_column"
                            ]
                        ],
                        errors="coerce",
                    ).to_numpy(
                        dtype=np.float64
                    )
                ).all()
                for attack_definition
                in ATTACK_DEFINITIONS
            ),
        }
    )

    current_record_ids = (
        frame["record_id"].tolist()
    )
    current_text_hashes = (
        frame["text_sha256"].tolist()
    )
    current_labels = (
        frame["label"].tolist()
    )
    current_membership_labels = (
        frame["membership_label"].tolist()
    )
    current_attack_roles = (
        frame["attack_role"].tolist()
    )

    if reference_record_ids is None:
        reference_record_ids = current_record_ids
        reference_text_hashes = current_text_hashes
        reference_labels = current_labels
        reference_membership_labels = (
            current_membership_labels
        )
        reference_attack_roles = current_attack_roles

    else:
        input_checks.update(
            {
                f"e{epochs}_record_order_matches_e1": (
                    current_record_ids
                    == reference_record_ids
                ),
                f"e{epochs}_text_hashes_match_e1": (
                    current_text_hashes
                    == reference_text_hashes
                ),
                f"e{epochs}_labels_match_e1": (
                    current_labels
                    == reference_labels
                ),
                f"e{epochs}_membership_labels_match_e1": (
                    current_membership_labels
                    == reference_membership_labels
                ),
                f"e{epochs}_attack_roles_match_e1": (
                    current_attack_roles
                    == reference_attack_roles
                ),
            }
        )

    score_frames[epochs] = frame

input_check_table = pd.DataFrame(
    [
        {
            "check": check_name,
            "passed": bool(passed),
        }
        for check_name, passed
        in input_checks.items()
    ]
)

display(input_check_table)

failed_input_checks = [
    check_name
    for check_name, passed
    in input_checks.items()
    if not passed
]

assert not failed_input_checks, (
    "Step 8 input validation failed: "
    + ", ".join(failed_input_checks)
)


# -------------------------------------------------------------
# Compute calibration metrics and select all thresholds.
# -------------------------------------------------------------
metric_records: list[dict[str, Any]] = []
threshold_records: list[dict[str, Any]] = []
roc_point_records: list[dict[str, Any]] = []

for epochs in RUN_EPOCHS:
    frame = score_frames[epochs]

    run_id = (
        f"sst2_distilbert_e{epochs}_fp16_seed42"
    )

    labels = frame[
        "membership_label"
    ].to_numpy(
        dtype=np.int64
    )

    for attack_index, attack_definition in enumerate(
        ATTACK_DEFINITIONS
    ):
        attack_name = attack_definition[
            "attack_name"
        ]
        attack_display_name = attack_definition[
            "attack_display_name"
        ]
        score_column = attack_definition[
            "score_column"
        ]
        analysis_role = attack_definition[
            "analysis_role"
        ]

        scores = pd.to_numeric(
            frame[score_column],
            errors="raise",
        ).to_numpy(
            dtype=np.float64
        )

        # Threshold-free calibration metric and bootstrap CI.
        bootstrap_result = (
            attack_metrics.bootstrap_auc_confidence_interval(
                membership_labels=labels,
                attack_scores=scores,
                bootstrap_iterations=(
                    BOOTSTRAP_ITERATIONS
                ),
                confidence_level=(
                    BOOTSTRAP_CONFIDENCE_LEVEL
                ),
                random_seed=BOOTSTRAP_SEED,
            )
        )

        # Primary calibrated threshold: maximum attack advantage.
        max_advantage_selection = (
            attack_metrics.select_threshold_by_max_advantage(
                membership_labels=labels,
                attack_scores=scores,
            )
        )

        max_advantage_threshold = float(
            max_advantage_selection["threshold"]
        )

        assert np.isfinite(
            max_advantage_threshold
        )

        max_advantage_metrics = (
            attack_metrics.evaluate_fixed_threshold(
                membership_labels=labels,
                attack_scores=scores,
                threshold=max_advantage_threshold,
            )
        )

        threshold_records.append(
            {
                "epochs": epochs,
                "run_id": run_id,
                "attack_name": attack_name,
                "attack_display_name": (
                    attack_display_name
                ),
                "analysis_role": analysis_role,
                "score_column": score_column,
                "threshold_policy": (
                    "maximum_calibration_advantage"
                ),
                "target_fpr": np.nan,
                "selected_threshold": (
                    max_advantage_threshold
                ),
                "calibration_realized_tpr": (
                    max_advantage_metrics["tpr"]
                ),
                "calibration_realized_fpr": (
                    max_advantage_metrics["fpr"]
                ),
                "calibration_advantage": (
                    max_advantage_metrics[
                        "advantage"
                    ]
                ),
                "calibration_accuracy": (
                    max_advantage_metrics[
                        "accuracy"
                    ]
                ),
                "calibration_balanced_accuracy": (
                    max_advantage_metrics[
                        "balanced_accuracy"
                    ]
                ),
                "calibration_precision": (
                    max_advantage_metrics[
                        "precision"
                    ]
                ),
                "calibration_recall": (
                    max_advantage_metrics[
                        "recall"
                    ]
                ),
                "calibration_f1": (
                    max_advantage_metrics["f1"]
                ),
                "true_negatives": (
                    max_advantage_metrics[
                        "true_negatives"
                    ]
                ),
                "false_positives": (
                    max_advantage_metrics[
                        "false_positives"
                    ]
                ),
                "false_negatives": (
                    max_advantage_metrics[
                        "false_negatives"
                    ]
                ),
                "true_positives": (
                    max_advantage_metrics[
                        "true_positives"
                    ]
                ),
                "maximum_allowed_false_positives": (
                    np.nan
                ),
                "supports_nonzero_resolution": (
                    np.nan
                ),
                "threshold_selected_on": (
                    "attack_calibration_only"
                ),
                "threshold_was_finite_fallback": False,
                "threshold_locked_for_attack_test": True,
            }
        )

        low_fpr_results = {}

        for target_fpr in LOW_FPR_TARGETS:
            low_fpr_result = (
                attack_metrics.calculate_tpr_at_fpr(
                    membership_labels=labels,
                    attack_scores=scores,
                    target_fpr=target_fpr,
                )
            )

            selected_threshold, used_finite_fallback = (
                make_finite_transfer_threshold(
                    selected_threshold=float(
                        low_fpr_result["threshold"]
                    ),
                    calibration_scores=scores,
                )
            )

            fixed_metrics = (
                attack_metrics.evaluate_fixed_threshold(
                    membership_labels=labels,
                    attack_scores=scores,
                    threshold=selected_threshold,
                )
            )

            assert np.isclose(
                fixed_metrics["fpr"],
                low_fpr_result["realized_fpr"],
                atol=1e-15,
                rtol=0.0,
            )
            assert np.isclose(
                fixed_metrics["tpr"],
                low_fpr_result["realized_tpr"],
                atol=1e-15,
                rtol=0.0,
            )

            suffix = percentage_key(
                target_fpr
            )

            low_fpr_results[
                suffix
            ] = {
                **low_fpr_result,
                **{
                    "accuracy": fixed_metrics[
                        "accuracy"
                    ],
                    "balanced_accuracy": (
                        fixed_metrics[
                            "balanced_accuracy"
                        ]
                    ),
                    "precision": fixed_metrics[
                        "precision"
                    ],
                    "recall": fixed_metrics[
                        "recall"
                    ],
                    "f1": fixed_metrics["f1"],
                    "advantage": fixed_metrics[
                        "advantage"
                    ],
                    "used_finite_fallback": bool(
                        used_finite_fallback
                    ),
                },
            }

            threshold_records.append(
                {
                    "epochs": epochs,
                    "run_id": run_id,
                    "attack_name": attack_name,
                    "attack_display_name": (
                        attack_display_name
                    ),
                    "analysis_role": analysis_role,
                    "score_column": score_column,
                    "threshold_policy": (
                        f"calibration_fpr_at_most_{suffix}"
                    ),
                    "target_fpr": target_fpr,
                    "selected_threshold": (
                        selected_threshold
                    ),
                    "calibration_realized_tpr": (
                        fixed_metrics["tpr"]
                    ),
                    "calibration_realized_fpr": (
                        fixed_metrics["fpr"]
                    ),
                    "calibration_advantage": (
                        fixed_metrics["advantage"]
                    ),
                    "calibration_accuracy": (
                        fixed_metrics["accuracy"]
                    ),
                    "calibration_balanced_accuracy": (
                        fixed_metrics[
                            "balanced_accuracy"
                        ]
                    ),
                    "calibration_precision": (
                        fixed_metrics["precision"]
                    ),
                    "calibration_recall": (
                        fixed_metrics["recall"]
                    ),
                    "calibration_f1": (
                        fixed_metrics["f1"]
                    ),
                    "true_negatives": (
                        fixed_metrics[
                            "true_negatives"
                        ]
                    ),
                    "false_positives": (
                        fixed_metrics[
                            "false_positives"
                        ]
                    ),
                    "false_negatives": (
                        fixed_metrics[
                            "false_negatives"
                        ]
                    ),
                    "true_positives": (
                        fixed_metrics[
                            "true_positives"
                        ]
                    ),
                    "maximum_allowed_false_positives": (
                        low_fpr_result[
                            "maximum_allowed_false_positives"
                        ]
                    ),
                    "supports_nonzero_resolution": (
                        low_fpr_result[
                            "supports_nonzero_resolution"
                        ]
                    ),
                    "threshold_selected_on": (
                        "attack_calibration_only"
                    ),
                    "threshold_was_finite_fallback": bool(
                        used_finite_fallback
                    ),
                    "threshold_locked_for_attack_test": True,
                }
            )

        top_risk_results = {}

        for fraction in TOP_RISK_FRACTIONS:
            suffix = percentage_key(
                fraction
            )

            top_risk_results[
                suffix
            ] = (
                attack_metrics.calculate_precision_at_top_fraction(
                    membership_labels=labels,
                    attack_scores=scores,
                    fraction=fraction,
                )
            )

        member_scores = scores[
            labels == 1
        ]
        nonmember_scores = scores[
            labels == 0
        ]

        metric_record = {
            "epochs": epochs,
            "run_id": run_id,
            "attack_name": attack_name,
            "attack_display_name": (
                attack_display_name
            ),
            "analysis_role": analysis_role,
            "score_column": score_column,
            "score_direction": (
                "higher_is_more_member_like"
            ),
            "row_count": int(len(labels)),
            "member_count": int(
                labels.sum()
            ),
            "nonmember_count": int(
                (labels == 0).sum()
            ),
            "mean_member_score": float(
                np.mean(member_scores)
            ),
            "mean_nonmember_score": float(
                np.mean(nonmember_scores)
            ),
            "member_minus_nonmember_mean_score": float(
                np.mean(member_scores)
                - np.mean(nonmember_scores)
            ),
            "calibration_auc": float(
                bootstrap_result["observed_auc"]
            ),
            "calibration_auc_above_chance": float(
                bootstrap_result["observed_auc"]
                - 0.5
            ),
            "bootstrap_iterations": int(
                bootstrap_result[
                    "bootstrap_iterations"
                ]
            ),
            "bootstrap_seed": int(
                bootstrap_result[
                    "bootstrap_seed"
                ]
            ),
            "bootstrap_confidence_level": float(
                bootstrap_result[
                    "confidence_level"
                ]
            ),
            "bootstrap_auc_mean": float(
                bootstrap_result[
                    "bootstrap_auc_mean"
                ]
            ),
            "bootstrap_auc_standard_deviation": float(
                bootstrap_result[
                    "bootstrap_auc_standard_deviation"
                ]
            ),
            "bootstrap_auc_lower": float(
                bootstrap_result[
                    "bootstrap_auc_lower"
                ]
            ),
            "bootstrap_auc_upper": float(
                bootstrap_result[
                    "bootstrap_auc_upper"
                ]
            ),
            "auc_ci_excludes_chance": bool(
                bootstrap_result[
                    "bootstrap_auc_lower"
                ]
                > 0.5
                or bootstrap_result[
                    "bootstrap_auc_upper"
                ]
                < 0.5
            ),
            "auc_ci_above_chance": bool(
                bootstrap_result[
                    "bootstrap_auc_lower"
                ]
                > 0.5
            ),
            "max_advantage_threshold": (
                max_advantage_threshold
            ),
            "max_advantage": float(
                max_advantage_metrics[
                    "advantage"
                ]
            ),
            "tpr_at_max_advantage_threshold": float(
                max_advantage_metrics["tpr"]
            ),
            "fpr_at_max_advantage_threshold": float(
                max_advantage_metrics["fpr"]
            ),
            "accuracy_at_max_advantage_threshold": float(
                max_advantage_metrics[
                    "accuracy"
                ]
            ),
            "balanced_accuracy_at_max_advantage_threshold": float(
                max_advantage_metrics[
                    "balanced_accuracy"
                ]
            ),
            "precision_at_max_advantage_threshold": float(
                max_advantage_metrics[
                    "precision"
                ]
            ),
            "recall_at_max_advantage_threshold": float(
                max_advantage_metrics[
                    "recall"
                ]
            ),
            "f1_at_max_advantage_threshold": float(
                max_advantage_metrics["f1"]
            ),
        }

        for target_fpr in LOW_FPR_TARGETS:
            suffix = percentage_key(
                target_fpr
            )
            result = low_fpr_results[
                suffix
            ]

            metric_record.update(
                {
                    f"threshold_at_{suffix}_fpr": float(
                        result["threshold"]
                    ),
                    f"realized_fpr_at_{suffix}_target": float(
                        result["realized_fpr"]
                    ),
                    f"tpr_at_{suffix}_fpr": float(
                        result["realized_tpr"]
                    ),
                    f"precision_at_{suffix}_fpr": float(
                        result["precision"]
                    ),
                    f"false_positives_at_{suffix}_fpr": int(
                        result["false_positives"]
                    ),
                    f"true_positives_at_{suffix}_fpr": int(
                        result["true_positives"]
                    ),
                    f"maximum_allowed_false_positives_at_{suffix}_fpr": int(
                        result[
                            "maximum_allowed_false_positives"
                        ]
                    ),
                    f"supports_nonzero_{suffix}_resolution": bool(
                        result[
                            "supports_nonzero_resolution"
                        ]
                    ),
                    f"finite_threshold_fallback_at_{suffix}": bool(
                        result[
                            "used_finite_fallback"
                        ]
                    ),
                }
            )

        for fraction in TOP_RISK_FRACTIONS:
            suffix = percentage_key(
                fraction
            )
            result = top_risk_results[
                suffix
            ]

            metric_record.update(
                {
                    f"precision_at_top_{suffix}": float(
                        result["precision"]
                    ),
                    f"selected_count_at_top_{suffix}": int(
                        result["selected_count"]
                    ),
                    f"member_count_at_top_{suffix}": int(
                        result[
                            "selected_member_count"
                        ]
                    ),
                }
            )

        metric_records.append(
            metric_record
        )

        # Save complete empirical ROC points for later plotting.
        fpr_values, tpr_values, threshold_values = roc_curve(
            labels,
            scores,
            drop_intermediate=False,
        )

        for roc_index, (
            fpr_value,
            tpr_value,
            threshold_value,
        ) in enumerate(
            zip(
                fpr_values,
                tpr_values,
                threshold_values,
                strict=True,
            )
        ):
            roc_point_records.append(
                {
                    "epochs": epochs,
                    "run_id": run_id,
                    "attack_name": attack_name,
                    "attack_display_name": (
                        attack_display_name
                    ),
                    "analysis_role": analysis_role,
                    "score_column": score_column,
                    "roc_index": roc_index,
                    "threshold": float(
                        threshold_value
                    ),
                    "threshold_is_finite": bool(
                        np.isfinite(
                            threshold_value
                        )
                    ),
                    "fpr": float(fpr_value),
                    "tpr": float(tpr_value),
                    "advantage": float(
                        tpr_value - fpr_value
                    ),
                }
            )

        print(
            f"Completed calibration analysis: "
            f"epochs={epochs}, attack={attack_name}, "
            f"auc={bootstrap_result['observed_auc']:.6f}, "
            f"max_advantage={max_advantage_metrics['advantage']:.6f}",
            flush=True,
        )


# -------------------------------------------------------------
# Build deterministic output tables.
# -------------------------------------------------------------
metrics_table = pd.DataFrame(
    metric_records
).sort_values(
    [
        "epochs",
        "analysis_role",
        "attack_name",
    ]
).reset_index(
    drop=True
)

thresholds_table = pd.DataFrame(
    threshold_records
).sort_values(
    [
        "epochs",
        "analysis_role",
        "attack_name",
        "threshold_policy",
    ]
).reset_index(
    drop=True
)

roc_points_table = pd.DataFrame(
    roc_point_records
).sort_values(
    [
        "epochs",
        "analysis_role",
        "attack_name",
        "roc_index",
    ]
).reset_index(
    drop=True
)

assert len(metrics_table) == (
    len(RUN_EPOCHS)
    * len(ATTACK_DEFINITIONS)
)

assert len(thresholds_table) == (
    len(RUN_EPOCHS)
    * len(ATTACK_DEFINITIONS)
    * 3
)

assert thresholds_table[
    "selected_threshold"
].map(np.isfinite).all()

assert thresholds_table[
    "threshold_locked_for_attack_test"
].all()


# -------------------------------------------------------------
# Freeze attack definitions and every selected threshold.
# -------------------------------------------------------------
protocol_freeze = {
    "status": "frozen",
    "created_utc": utc_now_iso(),
    "evaluation": (
        "sst2_distilbert_attack_calibration_"
        "threshold_selection_and_metrics"
    ),
    "source_step7": {
        "directory": str(step7_directory),
        "manifest_path": str(
            step7_manifest_path
        ),
        "bundle_sha256": (
            step7_manifest["bundle_sha256"]
        ),
    },
    "attack_metrics_module": {
        "path": str(
            attack_metrics_module_path
        ),
        "sha256": (
            attack_metrics_module_sha256
        ),
    },
    "calibration_dataset": {
        "record_count": EXPECTED_RECORD_COUNT,
        "member_count": EXPECTED_MEMBER_COUNT,
        "nonmember_count": (
            EXPECTED_NONMEMBER_COUNT
        ),
        "class_counts_per_membership": {
            str(key): value
            for key, value
            in EXPECTED_CLASS_COUNTS_PER_MEMBERSHIP.items()
        },
    },
    "score_direction": (
        "higher_score_is_more_member_like"
    ),
    "attack_definitions": (
        ATTACK_DEFINITIONS
    ),
    "threshold_selection_policies": {
        "maximum_calibration_advantage": {
            "objective": "maximize TPR minus FPR",
            "tie_break_1": "lowest FPR",
            "tie_break_2": (
                "highest finite threshold"
            ),
        },
        "calibration_fpr_at_most_1pct": {
            "target_fpr": 0.01,
            "objective": (
                "highest empirical TPR at or below target FPR"
            ),
            "tie_break_1": "lowest realized FPR",
            "tie_break_2": (
                "highest finite threshold"
            ),
            "infinite_origin_threshold_policy": (
                "replace with the smallest representable finite "
                "value above the maximum calibration score; this "
                "preserves the all-negative calibration decision"
            ),
            "maximum_allowed_false_positives": 50,
        },
        "calibration_fpr_at_most_0_1pct": {
            "target_fpr": 0.001,
            "objective": (
                "highest empirical TPR at or below target FPR"
            ),
            "tie_break_1": "lowest realized FPR",
            "tie_break_2": (
                "highest finite threshold"
            ),
            "infinite_origin_threshold_policy": (
                "replace with the smallest representable finite "
                "value above the maximum calibration score; this "
                "preserves the all-negative calibration decision"
            ),
            "maximum_allowed_false_positives": 5,
        },
    },
    "auc_bootstrap": {
        "method": "stratified percentile bootstrap",
        "iterations": BOOTSTRAP_ITERATIONS,
        "confidence_level": (
            BOOTSTRAP_CONFIDENCE_LEVEL
        ),
        "random_seed": BOOTSTRAP_SEED,
    },
    "top_risk_precision_fractions": (
        TOP_RISK_FRACTIONS
    ),
    "selected_thresholds": (
        thresholds_table.to_dict(
            orient="records"
        )
    ),
    "future_attack_test_rules": {
        "attack_test_manifest_accessed_in_step8": False,
        "attack_test_records_accessed_in_step8": False,
        "threshold_selection_on_attack_test_prohibited": True,
        "all_selected_thresholds_transfer_unchanged": True,
        "all_attack_definitions_transfer_unchanged": True,
        "class_conditional_references_transfer_unchanged": True,
        "test_roc_auc_may_be_computed_threshold_free": True,
        "test_threshold_metrics_use_only_transferred_thresholds": True,
        "final_privacy_utility_selection_deferred": True,
    },
    "step8_outputs": {
        "metrics_path": str(metrics_path),
        "thresholds_path": str(
            thresholds_path
        ),
        "roc_points_path": str(
            roc_points_path
        ),
    },
    "protected_data_access_in_step8": {
        "final_utility_test_accessed": False,
        "attack_calibration_records_accessed": True,
        "attack_test_manifest_accessed": False,
        "attack_test_records_accessed": False,
    },
}


# -------------------------------------------------------------
# Save finalized Step 8 artifacts.
# -------------------------------------------------------------
atomic_write_csv(
    metrics_path,
    metrics_table,
)

atomic_write_csv(
    thresholds_path,
    thresholds_table,
)

atomic_write_csv(
    roc_points_path,
    roc_points_table,
)

atomic_write_json(
    protocol_path,
    protocol_freeze,
)

completed_status = {
    **initial_status,
    "status": "passed",
    "completed_utc": utc_now_iso(),
    "frozen_run_ids": [
        f"sst2_distilbert_e{epochs}_fp16_seed42"
        for epochs in RUN_EPOCHS
    ],
    "attack_count": len(
        ATTACK_DEFINITIONS
    ),
    "primary_attack_count": sum(
        definition["analysis_role"]
        == "primary"
        for definition in ATTACK_DEFINITIONS
    ),
    "diagnostic_attack_count": sum(
        definition["analysis_role"]
        == "diagnostic"
        for definition in ATTACK_DEFINITIONS
    ),
    "calibration_metric_rows": len(
        metrics_table
    ),
    "selected_threshold_rows": len(
        thresholds_table
    ),
    "roc_point_rows": len(
        roc_points_table
    ),
    "thresholds_selected": True,
    "attack_metrics_computed": True,
    "checks": {
        "all_three_models_analyzed": True,
        "all_attack_definitions_analyzed": True,
        "all_bootstrap_intervals_computed": True,
        "all_thresholds_selected_on_calibration_only": True,
        "all_thresholds_locked_for_attack_test": True,
        "one_percent_fpr_supported": True,
        "zero_point_one_percent_fpr_supported": True,
        "attack_test_manifest_not_accessed": True,
        "attack_test_records_not_accessed": True,
        "configurations_remain_frozen": True,
    },
}

# Finalize status before hashing the artifact bundle.
atomic_write_json(
    status_path,
    completed_status,
)

artifact_manifest = write_artifact_manifest(
    output_directory
)


# -------------------------------------------------------------
# Display completed outputs and independent checks.
# -------------------------------------------------------------
post_save_checks = {
    "evaluation_status_passed": (
        read_json(status_path)["status"]
        == "passed"
    ),
    "protocol_status_frozen": (
        read_json(protocol_path)["status"]
        == "frozen"
    ),
    "step7_bundle_matches": (
        step7_manifest["bundle_sha256"]
        == EXPECTED_STEP7_BUNDLE_SHA256
    ),
    "attack_metrics_module_matches": (
        attack_metrics_module_sha256
        == EXPECTED_ATTACK_METRICS_MODULE_SHA256
    ),
    "metrics_row_count_is_12": (
        len(metrics_table) == 12
    ),
    "threshold_row_count_is_36": (
        len(thresholds_table) == 36
    ),
    "all_thresholds_finite": (
        thresholds_table[
            "selected_threshold"
        ].map(np.isfinite).all()
    ),
    "all_thresholds_calibration_only": (
        set(
            thresholds_table[
                "threshold_selected_on"
            ]
        )
        == {"attack_calibration_only"}
    ),
    "all_thresholds_locked": (
        thresholds_table[
            "threshold_locked_for_attack_test"
        ].all()
    ),
    "one_percent_fpr_resolution_supported": (
        thresholds_table.loc[
            thresholds_table[
                "threshold_policy"
            ]
            == "calibration_fpr_at_most_1pct",
            "supports_nonzero_resolution",
        ].astype(bool).all()
    ),
    "zero_point_one_percent_resolution_supported": (
        thresholds_table.loc[
            thresholds_table[
                "threshold_policy"
            ]
            == "calibration_fpr_at_most_0_1pct",
            "supports_nonzero_resolution",
        ].astype(bool).all()
    ),
    "all_bootstrap_intervals_finite": (
        metrics_table[
            [
                "bootstrap_auc_lower",
                "bootstrap_auc_upper",
            ]
        ].map(np.isfinite).all().all()
    ),
    "all_bootstrap_intervals_ordered": (
        (
            metrics_table[
                "bootstrap_auc_lower"
            ]
            <= metrics_table[
                "calibration_auc"
            ]
        ).all()
        and (
            metrics_table[
                "calibration_auc"
            ]
            <= metrics_table[
                "bootstrap_auc_upper"
            ]
        ).all()
    ),
    "artifact_count_is_5": (
        artifact_manifest[
            "artifact_count"
        ]
        == 5
    ),
    "final_utility_test_not_accessed": True,
    "attack_test_manifest_not_accessed": True,
    "attack_test_records_not_accessed": True,
}

post_save_check_table = pd.DataFrame(
    [
        {
            "check": check_name,
            "passed": bool(passed),
        }
        for check_name, passed
        in post_save_checks.items()
    ]
)

display(post_save_check_table)

failed_post_save_checks = [
    check_name
    for check_name, passed
    in post_save_checks.items()
    if not passed
]

assert not failed_post_save_checks, (
    "Step 8 post-save validation failed: "
    + ", ".join(failed_post_save_checks)
)

# Compact calibration metric display.
display(
    metrics_table[
        [
            "epochs",
            "attack_name",
            "analysis_role",
            "calibration_auc",
            "bootstrap_auc_lower",
            "bootstrap_auc_upper",
            "max_advantage",
            "tpr_at_max_advantage_threshold",
            "fpr_at_max_advantage_threshold",
            "tpr_at_1pct_fpr",
            "realized_fpr_at_1pct_target",
            "tpr_at_0_1pct_fpr",
            "realized_fpr_at_0_1pct_target",
            "precision_at_top_1pct",
            "precision_at_top_5pct",
        ]
    ]
)

# Complete threshold transfer table.
display(
    thresholds_table[
        [
            "epochs",
            "attack_name",
            "analysis_role",
            "threshold_policy",
            "target_fpr",
            "selected_threshold",
            "calibration_realized_tpr",
            "calibration_realized_fpr",
            "calibration_advantage",
            "calibration_precision",
            "false_positives",
            "true_positives",
            "maximum_allowed_false_positives",
            "threshold_was_finite_fallback",
            "threshold_locked_for_attack_test",
        ]
    ]
)

# Primary attacks only for the concise comparison.
primary_metrics_table = metrics_table.loc[
    metrics_table[
        "analysis_role"
    ]
    == "primary"
].reset_index(
    drop=True
)

display(
    primary_metrics_table[
        [
            "epochs",
            "attack_name",
            "calibration_auc",
            "bootstrap_auc_lower",
            "bootstrap_auc_upper",
            "max_advantage",
            "tpr_at_1pct_fpr",
            "tpr_at_0_1pct_fpr",
            "precision_at_top_1pct",
            "precision_at_top_5pct",
        ]
    ]
)

print(
    "STEP 8 VALIDATION STATUS: PASSED"
)

print(
    "ATTACK-CALIBRATION METRICS STATUS: PASSED"
)

print(
    "ATTACK THRESHOLD FREEZE STATUS: PASSED"
)

print(
    "Calibration metric rows:",
    len(metrics_table),
)

print(
    "Selected threshold rows:",
    len(thresholds_table),
)

print(
    "Primary attacks:",
    [
        definition["attack_name"]
        for definition in ATTACK_DEFINITIONS
        if definition["analysis_role"]
        == "primary"
    ],
)

print(
    "Diagnostic attacks:",
    [
        definition["attack_name"]
        for definition in ATTACK_DEFINITIONS
        if definition["analysis_role"]
        == "diagnostic"
    ],
)

print(
    "Bootstrap iterations per model-attack pair:",
    BOOTSTRAP_ITERATIONS,
)

print(
    "Selected thresholds file:",
    thresholds_path,
)

print(
    "Calibration metrics file:",
    metrics_path,
)

print(
    "Calibration ROC points file:",
    roc_points_path,
)

print(
    "Frozen attack protocol:",
    protocol_path,
)

print(
    "Step 8 artifact count:",
    artifact_manifest["artifact_count"],
)

print(
    "Step 8 bundle SHA-256:",
    artifact_manifest["bundle_sha256"],
)

print(
    "Final utility test accessed in Step 8: False"
)

print(
    "Attack-calibration records accessed in Step 8: True"
)

print(
    "Attack-test manifest accessed: False"
)

print(
    "Attack-test records accessed: False"
)

print(
    "All selected thresholds locked for unchanged transfer: True"
)

print(
    "Configurations remain frozen: True"
)

print(
    "Final privacy-utility selection deferred: True"
)
