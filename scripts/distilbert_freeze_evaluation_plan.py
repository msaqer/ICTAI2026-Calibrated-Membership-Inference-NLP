#!/usr/bin/env python3
"""Compare the three DistilBERT runs on model validation and freeze the evaluation plan (Step 5).

Reads the saved model-validation artifacts of the 1-, 2-, and 3-epoch runs in
results/sst2_distilbert/runs/, recomputes validation accuracy, macro F1, and loss from
the record-level outputs, checks them against the run records, and writes the
comparison tables and the frozen evaluation plan. No GPU is used, no model is loaded,
and neither the final utility test nor the attack manifests are read.

Usage (from the repository root):
    python scripts/distilbert_freeze_evaluation_plan.py [--out-dir DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
_parser.add_argument("--out-dir", type=Path, default=REPO / "outputs" / "model_validation_comparison",
                     help="output folder; the released results are under results/sst2_distilbert/model_validation_comparison")
ARGS = _parser.parse_args()

cars_root = REPO
distilbert_results_directory = REPO / "results" / "sst2_distilbert"   # inputs


def display(obj):
    """Print a table to the console (the study ran this code in a notebook)."""
    print(obj)


import hashlib
import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score


# -------------------------------------------------------------
# Finalized experiment values.
# -------------------------------------------------------------
EXPECTED_MODEL_NAME = "distilbert-base-uncased"

EXPECTED_MODEL_REVISION = (
    "12040accade4e8a0f71eabdb258fecc2e7e948be"
)

EXPECTED_SPLIT_BUNDLE_SHA256 = (
    "6029ce64156fa13a010c3461db5db8e5affc5b2ea9380a4bfda34ee8163796a9"
)

EXPECTED_LR_BUNDLE_SHA256 = (
    "0222bbc9f63bffb71000283a243dfd037ff39505ffdf829cc53a96dde1e6fca9"
)

EXPECTED_RUN_BUNDLES = {
    1: (
        "85f7f207a14acdc4b09266f5aa434207"
        "80d4a7f5ed7f416407aebf293d0c79fb"
    ),
    2: (
        "3890f15e9aecd49d3c04ceb7b5eb1a16"
        "b62110911a2b54ebe12f42aee1adc67f"
    ),
    3: (
        "9bf8fa2806d9ad6c87625951c1d2e34a"
        "a68ad4ace7b6f148e00b6417ca841312"
    ),
}

EXPECTED_ARTIFACT_COUNTS = {
    1: 9,
    2: 10,
    3: 11,
}

EXPECTED_VALIDATION_RECORDS = 5_000
EXPECTED_TRAINING_RECORDS = 52_349
EXPECTED_STEPS_PER_EPOCH = 3_272

RUN_EPOCHS = [1, 2, 3]


# -------------------------------------------------------------
# Paths.
# -------------------------------------------------------------
runs_directory = (
    distilbert_results_directory
    / "runs"
)

comparison_directory = ARGS.out_dir

comparison_directory.mkdir(
    parents=True,
    exist_ok=True,
)

comparison_csv_path = (
    comparison_directory
    / "sst2_distilbert_validation_comparison_seed42.csv"
)

trajectory_csv_path = (
    comparison_directory
    / "sst2_distilbert_epoch_trajectories_seed42.csv"
)

disagreement_csv_path = (
    comparison_directory
    / "sst2_distilbert_validation_disagreement_seed42.csv"
)

frozen_plan_path = (
    comparison_directory
    / "sst2_distilbert_frozen_evaluation_plan_seed42.json"
)

step5_manifest_path = (
    comparison_directory
    / "sst2_distilbert_step5_manifest.json"
)


# -------------------------------------------------------------
# Helpers.
# -------------------------------------------------------------
def read_json(
    path: Path,
) -> dict:
    value = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    assert isinstance(value, dict), (
        f"Expected a JSON object in {path}"
    )

    return value


def sha256_file(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    digest = hashlib.sha256()

    with path.open("rb") as input_file:
        while chunk := input_file.read(
            chunk_size
        ):
            digest.update(
                chunk
            )

    return digest.hexdigest()


def write_or_verify_json(
    path: Path,
    payload: dict,
) -> None:
    if path.exists():
        existing = read_json(
            path
        )

        assert existing == payload, (
            "An existing JSON artifact differs from the "
            f"current deterministic result: {path}"
        )

        return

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

    temporary_path.replace(
        path
    )


def write_or_verify_csv(
    path: Path,
    frame: pd.DataFrame,
) -> None:
    if path.exists():
        existing = pd.read_csv(
            path
        )

        pd.testing.assert_frame_equal(
            existing,
            frame.reset_index(
                drop=True
            ),
            check_dtype=False,
            check_exact=False,
            atol=1e-12,
            rtol=1e-12,
        )

        return

    temporary_path = path.with_name(
        path.name + ".tmp"
    )

    frame.to_csv(
        temporary_path,
        index=False,
    )

    temporary_path.replace(
        path
    )


# -------------------------------------------------------------
# Locate and validate the recovery record.
# -------------------------------------------------------------
recovery_records_directory = (
    distilbert_results_directory
    / "recovery_records"
)

recovery_candidates = sorted(
    recovery_records_directory.glob(
        "sst2_distilbert_recovery_and_continuation_*.json"
    )
)

assert recovery_candidates, (
    "No recovery and continuation record was found."
)

recovery_record_path = recovery_candidates[-1]

recovery_record = read_json(
    recovery_record_path
)

assert recovery_record.get("status") == "passed", (
    "The latest recovery record is not marked as passed."
)

assert len(
    recovery_record.get(
        "archived_attempts",
        [],
    )
) >= 1, (
    "The recovery record does not preserve the "
    "interrupted 2-epoch attempt."
)


# -------------------------------------------------------------
# Load and independently validate all three completed runs.
# -------------------------------------------------------------
run_objects: dict[int, dict] = {}
validation_frames: dict[int, pd.DataFrame] = {}

summary_records: list[dict] = []
trajectory_records: list[dict] = []
individual_checks: dict[str, bool] = {}

reference_configuration = None
reference_record_ids = None
reference_labels = None
reference_text_hashes = None


for epochs in RUN_EPOCHS:
    run_id = (
        f"sst2_distilbert_e{epochs}_fp16_seed42"
    )

    run_directory = (
        runs_directory
        / run_id
    )

    run_status_path = (
        run_directory
        / "run_status.json"
    )

    history_path = (
        run_directory
        / "training_history.json"
    )

    manifest_path = (
        run_directory
        / "artifact_manifest.json"
    )

    validation_path = (
        run_directory
        / "model_validation_record_outputs.csv"
    )

    run_log_path = (
        run_directory
        / "run.log"
    )

    required_paths = [
        run_status_path,
        history_path,
        manifest_path,
        validation_path,
        run_log_path,
    ]

    individual_checks[
        f"e{epochs}_all_required_files_exist"
    ] = all(
        path.exists()
        for path in required_paths
    )

    assert individual_checks[
        f"e{epochs}_all_required_files_exist"
    ], (
        f"One or more required artifacts are missing for {run_id}."
    )

    run_status = read_json(
        run_status_path
    )

    history = read_json(
        history_path
    )

    manifest = read_json(
        manifest_path
    )

    validation_frame = pd.read_csv(
        validation_path
    )

    run_log_lines = [
        line
        for line in run_log_path.read_text(
            encoding="utf-8"
        ).splitlines()
        if line.strip()
    ]

    run_objects[epochs] = {
        "run_status": run_status,
        "history": history,
        "manifest": manifest,
        "run_log_lines": run_log_lines,
    }

    validation_frames[epochs] = (
        validation_frame
    )

    configuration = run_status[
        "configuration"
    ]

    epoch_records = history.get(
        "epochs",
        [],
    )

    final_epoch_record = (
        epoch_records[-1]
    )

    recorded_validation = (
        final_epoch_record[
            "validation"
        ]
    )

    labels = validation_frame[
        "label"
    ].to_numpy()

    predictions = validation_frame[
        "prediction"
    ].to_numpy()

    losses = pd.to_numeric(
        validation_frame[
            "loss"
        ],
        errors="coerce",
    ).to_numpy()

    recomputed_accuracy = float(
        accuracy_score(
            labels,
            predictions,
        )
    )

    recomputed_macro_f1 = float(
        f1_score(
            labels,
            predictions,
            labels=[0, 1],
            average="macro",
            zero_division=0,
        )
    )

    recomputed_validation_loss = float(
        np.mean(
            losses
        )
    )

    individual_checks.update(
        {
            f"e{epochs}_status_passed": (
                run_status.get("status")
                == "passed"
            ),
            f"e{epochs}_mode_is_train": (
                run_status.get("mode")
                == "train"
            ),
            f"e{epochs}_run_id_matches": (
                run_status.get("run_id")
                == run_id
            ),
            f"e{epochs}_epochs_match": (
                int(
                    run_status.get(
                        "epochs",
                        -1,
                    )
                )
                == epochs
            ),
            f"e{epochs}_model_name_matches": (
                configuration[
                    "model_name"
                ]
                == EXPECTED_MODEL_NAME
            ),
            f"e{epochs}_model_revision_matches": (
                configuration[
                    "model_revision"
                ]
                == EXPECTED_MODEL_REVISION
            ),
            f"e{epochs}_split_bundle_matches": (
                run_status[
                    "provenance"
                ][
                    "split_bundle_sha256"
                ]
                == EXPECTED_SPLIT_BUNDLE_SHA256
            ),
            f"e{epochs}_lr_bundle_matches": (
                run_status[
                    "provenance"
                ][
                    "lr_bundle_sha256"
                ]
                == EXPECTED_LR_BUNDLE_SHA256
            ),
            f"e{epochs}_history_length_matches": (
                len(epoch_records)
                == epochs
            ),
            f"e{epochs}_global_steps_match": (
                int(
                    run_status[
                        "training"
                    ][
                        "global_step"
                    ]
                )
                == (
                    EXPECTED_STEPS_PER_EPOCH
                    * epochs
                )
            ),
            f"e{epochs}_both_gpus_used": (
                set(
                    run_status[
                        "training"
                    ][
                        "all_training_device_markers"
                    ]
                )
                == {0, 1}
            ),
            f"e{epochs}_training_count_matches": (
                int(
                    run_status[
                        "data"
                    ][
                        "target_train_records"
                    ]
                )
                == EXPECTED_TRAINING_RECORDS
            ),
            f"e{epochs}_validation_count_matches": (
                len(validation_frame)
                == EXPECTED_VALIDATION_RECORDS
            ),
            f"e{epochs}_validation_ids_unique": (
                validation_frame[
                    "record_id"
                ].is_unique
            ),
            f"e{epochs}_losses_finite": (
                np.isfinite(
                    losses
                ).all()
            ),
            f"e{epochs}_accuracy_recomputed": (
                np.isclose(
                    recomputed_accuracy,
                    recorded_validation[
                        "accuracy"
                    ],
                    atol=1e-12,
                )
            ),
            f"e{epochs}_macro_f1_recomputed": (
                np.isclose(
                    recomputed_macro_f1,
                    recorded_validation[
                        "macro_f1"
                    ],
                    atol=1e-12,
                )
            ),
            f"e{epochs}_loss_recomputed": (
                np.isclose(
                    recomputed_validation_loss,
                    recorded_validation[
                        "cross_entropy_loss"
                    ],
                    atol=1e-12,
                )
            ),
            f"e{epochs}_manifest_count_matches": (
                int(
                    manifest[
                        "artifact_count"
                    ]
                )
                == EXPECTED_ARTIFACT_COUNTS[
                    epochs
                ]
            ),
            f"e{epochs}_bundle_sha256_matches": (
                manifest[
                    "bundle_sha256"
                ]
                == EXPECTED_RUN_BUNDLES[
                    epochs
                ]
            ),
            f"e{epochs}_run_log_passed": (
                bool(run_log_lines)
                and run_log_lines[-1].endswith(
                    "Run completed. status=PASSED."
                )
            ),
            f"e{epochs}_final_test_not_accessed": (
                run_status[
                    "data"
                ][
                    "final_utility_test_accessed"
                ]
                is False
            ),
            f"e{epochs}_attack_calibration_not_accessed": (
                run_status[
                    "data"
                ][
                    "attack_calibration_manifest_accessed"
                ]
                is False
            ),
            f"e{epochs}_attack_test_not_accessed": (
                run_status[
                    "data"
                ][
                    "attack_test_manifest_accessed"
                ]
                is False
            ),
        }
    )

    # Confirm all fixed settings are identical across runs.
    if reference_configuration is None:
        reference_configuration = (
            configuration
        )

    else:
        individual_checks[
            f"e{epochs}_fixed_configuration_matches_e1"
        ] = (
            configuration
            == reference_configuration
        )

    current_record_ids = (
        validation_frame[
            "record_id"
        ].astype(
            str
        ).tolist()
    )

    current_labels = (
        validation_frame[
            "label"
        ].astype(
            int
        ).tolist()
    )

    current_text_hashes = (
        validation_frame[
            "text_sha256"
        ].astype(
            str
        ).tolist()
    )

    if reference_record_ids is None:
        reference_record_ids = (
            current_record_ids
        )

        reference_labels = (
            current_labels
        )

        reference_text_hashes = (
            current_text_hashes
        )

    else:
        individual_checks[
            f"e{epochs}_validation_record_order_matches_e1"
        ] = (
            current_record_ids
            == reference_record_ids
        )

        individual_checks[
            f"e{epochs}_validation_labels_match_e1"
        ] = (
            current_labels
            == reference_labels
        )

        individual_checks[
            f"e{epochs}_validation_text_hashes_match_e1"
        ] = (
            current_text_hashes
            == reference_text_hashes
        )

    final_training_loss = float(
        final_epoch_record[
            "mean_training_loss"
        ]
    )

    validation_loss = float(
        recorded_validation[
            "cross_entropy_loss"
        ]
    )

    total_amp_retries = int(
        sum(
            int(
                epoch_record.get(
                    "amp_retry_count",
                    0,
                )
            )
            for epoch_record
            in epoch_records
        )
    )

    summary_records.append(
        {
            "epochs": epochs,
            "run_id": run_id,
            "final_training_loss": (
                final_training_loss
            ),
            "validation_loss": (
                validation_loss
            ),
            "validation_minus_training_loss": (
                validation_loss
                - final_training_loss
            ),
            "validation_accuracy": (
                recomputed_accuracy
            ),
            "validation_macro_f1": (
                recomputed_macro_f1
            ),
            "total_amp_retries": (
                total_amp_retries
            ),
            "elapsed_minutes": (
                float(
                    run_status[
                        "elapsed_seconds"
                    ]
                )
                / 60.0
            ),
            "artifact_count": (
                int(
                    manifest[
                        "artifact_count"
                    ]
                )
            ),
            "artifact_bundle_sha256": (
                manifest[
                    "bundle_sha256"
                ]
            ),
        }
    )

    for epoch_record in epoch_records:
        trajectory_records.append(
            {
                "run_id": run_id,
                "configured_epochs": epochs,
                "epoch": int(
                    epoch_record[
                        "epoch"
                    ]
                ),
                "global_step": int(
                    epoch_record[
                        "global_step"
                    ]
                ),
                "mean_training_loss": float(
                    epoch_record[
                        "mean_training_loss"
                    ]
                ),
                "validation_loss": float(
                    epoch_record[
                        "validation"
                    ][
                        "cross_entropy_loss"
                    ]
                ),
                "validation_accuracy": float(
                    epoch_record[
                        "validation"
                    ][
                        "accuracy"
                    ]
                ),
                "validation_macro_f1": float(
                    epoch_record[
                        "validation"
                    ][
                        "macro_f1"
                    ]
                ),
                "amp_retries": int(
                    epoch_record.get(
                        "amp_retry_count",
                        0,
                    )
                ),
                "minimum_successful_grad_scale": float(
                    epoch_record.get(
                        "minimum_successful_grad_scale"
                    )
                ),
                "elapsed_minutes": float(
                    epoch_record[
                        "elapsed_seconds"
                    ]
                    / 60.0
                ),
            }
        )


# -------------------------------------------------------------
# Cross-run validation checks.
# -------------------------------------------------------------
recovery_completed_runs = {
    int(record["epochs"]): record
    for record in recovery_record[
        "completed_runs"
    ]
}

individual_checks[
    "recovery_record_contains_all_three_runs"
] = (
    set(
        recovery_completed_runs
    )
    == {1, 2, 3}
)

individual_checks[
    "recovery_record_bundle_hashes_match"
] = all(
    recovery_completed_runs[
        epochs
    ][
        "artifact_bundle_sha256"
    ]
    == EXPECTED_RUN_BUNDLES[
        epochs
    ]
    for epochs in RUN_EPOCHS
)

individual_checks[
    "recovery_record_protected_data_untouched"
] = (
    recovery_record[
        "protected_data_access"
    ][
        "final_utility_test_accessed"
    ]
    is False
    and recovery_record[
        "protected_data_access"
    ][
        "attack_calibration_manifest_accessed"
    ]
    is False
    and recovery_record[
        "protected_data_access"
    ][
        "attack_test_manifest_accessed"
    ]
    is False
)


# -------------------------------------------------------------
# Create comparison tables.
# -------------------------------------------------------------
comparison_table = pd.DataFrame(
    summary_records
).sort_values(
    "epochs"
).reset_index(
    drop=True
)

trajectory_table = pd.DataFrame(
    trajectory_records
).sort_values(
    [
        "configured_epochs",
        "epoch",
    ]
).reset_index(
    drop=True
)

one_epoch_row = comparison_table.loc[
    comparison_table[
        "epochs"
    ]
    == 1
].iloc[0]

comparison_table[
    "accuracy_gain_vs_1_epoch"
] = (
    comparison_table[
        "validation_accuracy"
    ]
    - float(
        one_epoch_row[
            "validation_accuracy"
        ]
    )
)

comparison_table[
    "macro_f1_gain_vs_1_epoch"
] = (
    comparison_table[
        "validation_macro_f1"
    ]
    - float(
        one_epoch_row[
            "validation_macro_f1"
        ]
    )
)

comparison_table[
    "validation_loss_change_vs_1_epoch"
] = (
    comparison_table[
        "validation_loss"
    ]
    - float(
        one_epoch_row[
            "validation_loss"
        ]
    )
)


# -------------------------------------------------------------
# Mark configurations that are non-dominated when maximizing
# macro F1 and minimizing validation loss.
# -------------------------------------------------------------
pareto_flags = []

for _, candidate in comparison_table.iterrows():
    dominated = False

    for _, alternative in comparison_table.iterrows():
        if (
            alternative["epochs"]
            == candidate["epochs"]
        ):
            continue

        no_worse = (
            alternative[
                "validation_macro_f1"
            ]
            >= candidate[
                "validation_macro_f1"
            ]
            and alternative[
                "validation_loss"
            ]
            <= candidate[
                "validation_loss"
            ]
        )

        strictly_better = (
            alternative[
                "validation_macro_f1"
            ]
            > candidate[
                "validation_macro_f1"
            ]
            or alternative[
                "validation_loss"
            ]
            < candidate[
                "validation_loss"
            ]
        )

        if no_worse and strictly_better:
            dominated = True
            break

    pareto_flags.append(
        not dominated
    )

comparison_table[
    "validation_pareto_nondominated"
] = pareto_flags


# -------------------------------------------------------------
# Compute pairwise prediction disagreement rates.
# -------------------------------------------------------------
disagreement_records = []

for first_epochs, second_epochs in combinations(
    RUN_EPOCHS,
    2,
):
    first_predictions = (
        validation_frames[
            first_epochs
        ][
            "prediction"
        ].to_numpy()
    )

    second_predictions = (
        validation_frames[
            second_epochs
        ][
            "prediction"
        ].to_numpy()
    )

    disagreement_records.append(
        {
            "first_epochs": (
                first_epochs
            ),
            "second_epochs": (
                second_epochs
            ),
            "record_count": (
                EXPECTED_VALIDATION_RECORDS
            ),
            "prediction_disagreement_count": int(
                np.sum(
                    first_predictions
                    != second_predictions
                )
            ),
            "prediction_disagreement_rate": float(
                np.mean(
                    first_predictions
                    != second_predictions
                )
            ),
        }
    )

disagreement_table = pd.DataFrame(
    disagreement_records
)


# -------------------------------------------------------------
# Identify validation leaders without selecting the final
# privacy-utility configuration.
# -------------------------------------------------------------
accuracy_leader = comparison_table.loc[
    comparison_table[
        "validation_accuracy"
    ].idxmax()
]

macro_f1_leader = comparison_table.loc[
    comparison_table[
        "validation_macro_f1"
    ].idxmax()
]

lowest_loss_leader = comparison_table.loc[
    comparison_table[
        "validation_loss"
    ].idxmin()
]

assert int(
    accuracy_leader[
        "epochs"
    ]
) == 3

assert int(
    macro_f1_leader[
        "epochs"
    ]
) == 3

assert int(
    lowest_loss_leader[
        "epochs"
    ]
) == 1


# -------------------------------------------------------------
# Validation checks, printed before the frozen plan is saved.
# -------------------------------------------------------------
step5_check_table = pd.DataFrame(
    [
        {
            "check": check_name,
            "passed": bool(
                passed
            ),
        }
        for check_name, passed
        in individual_checks.items()
    ]
)

display(
    step5_check_table
)

failed_checks = [
    check_name
    for check_name, passed
    in individual_checks.items()
    if not passed
]

assert not failed_checks, (
    "Step 5 validation failed: "
    + ", ".join(
        failed_checks
    )
)


# -------------------------------------------------------------
# Freeze all three configurations for final utility and privacy
# evaluation. Final selection remains deferred.
# -------------------------------------------------------------
frozen_run_ids = (
    comparison_table[
        "run_id"
    ].tolist()
)

frozen_plan = {
    "status": "frozen",
    "decision_basis": (
        "model_validation_only"
    ),
    "frozen_run_ids": (
        frozen_run_ids
    ),
    "frozen_epoch_configurations": [
        1,
        2,
        3,
    ],
    "validation_leaders": {
        "highest_accuracy": {
            "epochs": int(
                accuracy_leader[
                    "epochs"
                ]
            ),
            "run_id": str(
                accuracy_leader[
                    "run_id"
                ]
            ),
            "value": float(
                accuracy_leader[
                    "validation_accuracy"
                ]
            ),
        },
        "highest_macro_f1": {
            "epochs": int(
                macro_f1_leader[
                    "epochs"
                ]
            ),
            "run_id": str(
                macro_f1_leader[
                    "run_id"
                ]
            ),
            "value": float(
                macro_f1_leader[
                    "validation_macro_f1"
                ]
            ),
        },
        "lowest_cross_entropy_loss": {
            "epochs": int(
                lowest_loss_leader[
                    "epochs"
                ]
            ),
            "run_id": str(
                lowest_loss_leader[
                    "run_id"
                ]
            ),
            "value": float(
                lowest_loss_leader[
                    "validation_loss"
                ]
            ),
        },
    },
    "evaluation_decision": {
        "all_three_proceed_to_final_utility": True,
        "all_three_proceed_to_privacy_evaluation": True,
        "reason": (
            "Epoch count is the predefined experimental variable, "
            "and no final privacy-utility selection can be made "
            "before privacy evaluation."
        ),
        "final_configuration_selection_deferred": True,
        "selection_must_not_use_attack_test_threshold_tuning": True,
    },
    "next_stage_permissions": {
        "final_utility_test_may_be_accessed_once_for_all_frozen_models": True,
        "configurations_must_not_change_after_final_utility_access": True,
        "attack_calibration_threshold_selection_allowed_later": True,
        "attack_test_threshold_selection_prohibited": True,
    },
    "step5_protected_data_access": {
        "final_utility_test_accessed": False,
        "attack_calibration_manifest_accessed": False,
        "attack_test_manifest_accessed": False,
    },
    "source_run_bundles": {
        str(
            epochs
        ): EXPECTED_RUN_BUNDLES[
            epochs
        ]
        for epochs in RUN_EPOCHS
    },
    "recovery_record": {
        "path": str(
            recovery_record_path
        ),
        "sha256": sha256_file(
            recovery_record_path
        ),
    },
}


# -------------------------------------------------------------
# Save or verify deterministic Step 5 artifacts.
# -------------------------------------------------------------
write_or_verify_csv(
    comparison_csv_path,
    comparison_table,
)

write_or_verify_csv(
    trajectory_csv_path,
    trajectory_table,
)

write_or_verify_csv(
    disagreement_csv_path,
    disagreement_table,
)

write_or_verify_json(
    frozen_plan_path,
    frozen_plan,
)

step5_manifest = {
    "status": "passed",
    "artifact_count": 4,
    "files": [
        {
            "relative_path": (
                comparison_csv_path.name
            ),
            "sha256": sha256_file(
                comparison_csv_path
            ),
        },
        {
            "relative_path": (
                trajectory_csv_path.name
            ),
            "sha256": sha256_file(
                trajectory_csv_path
            ),
        },
        {
            "relative_path": (
                disagreement_csv_path.name
            ),
            "sha256": sha256_file(
                disagreement_csv_path
            ),
        },
        {
            "relative_path": (
                frozen_plan_path.name
            ),
            "sha256": sha256_file(
                frozen_plan_path
            ),
        },
    ],
}

bundle_digest = hashlib.sha256()

for file_record in step5_manifest[
    "files"
]:
    bundle_digest.update(
        file_record[
            "relative_path"
        ].encode(
            "utf-8"
        )
    )

    bundle_digest.update(
        b"\0"
    )

    bundle_digest.update(
        file_record[
            "sha256"
        ].encode(
            "ascii"
        )
    )

    bundle_digest.update(
        b"\n"
    )

step5_manifest[
    "bundle_sha256"
] = (
    bundle_digest.hexdigest()
)

write_or_verify_json(
    step5_manifest_path,
    step5_manifest,
)


# -------------------------------------------------------------
# Display the completed comparison.
# -------------------------------------------------------------
display_columns = [
    "epochs",
    "run_id",
    "final_training_loss",
    "validation_loss",
    "validation_minus_training_loss",
    "validation_accuracy",
    "validation_macro_f1",
    "accuracy_gain_vs_1_epoch",
    "macro_f1_gain_vs_1_epoch",
    "validation_loss_change_vs_1_epoch",
    "total_amp_retries",
    "elapsed_minutes",
    "validation_pareto_nondominated",
]

display(
    comparison_table[
        display_columns
    ]
)

display(
    trajectory_table
)

display(
    disagreement_table
)


# -------------------------------------------------------------
# Final report.
# -------------------------------------------------------------
print(
    "STEP 5 VALIDATION STATUS: PASSED"
)

print(
    "FROZEN EVALUATION PLAN STATUS: PASSED"
)

print(
    "Frozen run IDs:",
    frozen_run_ids,
)

print(
    "Highest validation accuracy configuration:",
    f"{int(accuracy_leader['epochs'])} epochs",
)

print(
    "Highest validation macro F1 configuration:",
    f"{int(macro_f1_leader['epochs'])} epochs",
)

print(
    "Lowest validation loss configuration:",
    f"{int(lowest_loss_leader['epochs'])} epoch",
)

print(
    "All three configurations proceed to final utility:",
    True,
)

print(
    "All three configurations proceed to privacy evaluation:",
    True,
)

print(
    "Final configuration selection deferred:",
    True,
)

print(
    "Comparison CSV:",
    comparison_csv_path,
)

print(
    "Epoch trajectories CSV:",
    trajectory_csv_path,
)

print(
    "Prediction disagreement CSV:",
    disagreement_csv_path,
)

print(
    "Frozen evaluation plan:",
    frozen_plan_path,
)

print(
    "Step 5 artifact manifest:",
    step5_manifest_path,
)

print(
    "Step 5 bundle SHA-256:",
    step5_manifest[
        "bundle_sha256"
    ],
)

print(
    "Final utility test accessed: False"
)

print(
    "Attack-calibration manifest accessed: False"
)

print(
    "Attack-test manifest accessed: False"
)
