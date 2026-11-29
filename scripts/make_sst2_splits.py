#!/usr/bin/env python3
"""Build the corrected SST-2 partitions and attack pools (Table I, Section III-B).

Steps, as in the study:

1. fix the protocol: split seed 42, attack-member seed 142, three 5,000-record pools;
2. load SST-2 (GLUE), give every record a stable id and a normalized-text SHA-256,
   and save the source manifests;
3. keep each normalized-text group in one partition, force the five groups with
   conflicting labels into target training, and draw model validation and the two
   nonmember pools with a grouped, stratified split;
4. draw two disjoint, class-matched member pools of 5,000 from target training;
5. run the 39 cross-file checks and write the SHA-256 inventory and bundle hash.

SST-2 is read from the Hugging Face Hub at the revision the study used. With
--parquet-dir the two parquet files of that revision can be given locally instead.
Outputs go to --out-dir (sst2_source_manifests/ and sst2_corrected_seed42/), so the
released files in data_splits/ stay unchanged. CSV outputs are the ones to compare
with the release; JSON records also hold timestamps, paths, and dataset fingerprints.

Usage (from the repository root):
    python scripts/make_sst2_splits.py [--out-dir outputs/data_splits] [--parquet-dir DIR]
"""
from __future__ import annotations

import argparse
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_parser = argparse.ArgumentParser(description="Build the corrected SST-2 partitions and attack pools.")
_parser.add_argument("--out-dir", type=Path, default=REPO / "outputs" / "data_splits",
                     help="output folder (the released files are in data_splits/)")
_parser.add_argument("--parquet-dir", type=Path, default=None,
                     help="folder with sst2/train-00000-of-00001.parquet and sst2/validation-00000-of-00001.parquet")
ARGS = _parser.parse_args()

DATASET_REVISION = "bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c"   # nyu-mll/glue commit loaded by the study


def display(obj):
    """Print a table to the console (the study ran this code in a notebook)."""
    print(obj)


from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import platform
import sys
import unicodedata

import datasets
import numpy as np
import pandas as pd

from datasets import load_dataset
from sklearn.model_selection import StratifiedShuffleSplit


# -------------------------------------------------------------
# Locate the project directories.
# -------------------------------------------------------------
cars_root = REPO
src_dir = REPO / "src"
results_dir = REPO / "results"
data_splits_dir = ARGS.out_dir                   # outputs
data_splits_dir.mkdir(parents=True, exist_ok=True)
project_root = data_splits_dir.resolve().parent  # base of the relative paths in the checksum inventory

for required_directory in [
    project_root,
    cars_root,
    src_dir,
    data_splits_dir,
    results_dir,
]:
    assert required_directory.exists(), (
        f"Required directory was not found: "
        f"{required_directory}"
    )

if str(src_dir) not in sys.path:
    sys.path.insert(0, str(src_dir))


# -------------------------------------------------------------
# Define the corrected SST-2 protocol.
# -------------------------------------------------------------
DATASET_NAME = "glue"
DATASET_CONFIGURATION = "sst2"

SPLIT_SEED = 42
ATTACK_MEMBER_SEED = 142

MODEL_VALIDATION_SIZE = 5_000
ATTACK_CALIBRATION_NONMEMBER_SIZE = 5_000
ATTACK_TEST_NONMEMBER_SIZE = 5_000

EXPECTED_OFFICIAL_TRAIN_SIZE = 67_349
EXPECTED_OFFICIAL_VALIDATION_SIZE = 872

TOTAL_INTERNAL_HOLDOUT_SIZE = (
    MODEL_VALIDATION_SIZE
    + ATTACK_CALIBRATION_NONMEMBER_SIZE
    + ATTACK_TEST_NONMEMBER_SIZE
)

EXPECTED_TARGET_TRAIN_SIZE = (
    EXPECTED_OFFICIAL_TRAIN_SIZE
    - TOTAL_INTERNAL_HOLDOUT_SIZE
)

split_configuration = {
    "dataset_name": DATASET_NAME,
    "dataset_configuration": DATASET_CONFIGURATION,
    "split_seed": SPLIT_SEED,
    "attack_member_seed": ATTACK_MEMBER_SEED,
    "model_validation_size": MODEL_VALIDATION_SIZE,
    "attack_calibration_nonmember_size": (
        ATTACK_CALIBRATION_NONMEMBER_SIZE
    ),
    "attack_test_nonmember_size": (
        ATTACK_TEST_NONMEMBER_SIZE
    ),
    "expected_official_train_size": (
        EXPECTED_OFFICIAL_TRAIN_SIZE
    ),
    "expected_official_validation_size": (
        EXPECTED_OFFICIAL_VALIDATION_SIZE
    ),
    "expected_target_train_size": (
        EXPECTED_TARGET_TRAIN_SIZE
    ),
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "python_version": platform.python_version(),
    "datasets_version": datasets.__version__,
    "numpy_version": np.__version__,
    "pandas_version": pd.__version__,
}

display(
    pd.DataFrame(
        [
            {
                "parameter": key,
                "value": value,
            }
            for key, value
            in split_configuration.items()
        ]
    )
)

print("Project root:", project_root)
print("CARS root:", cars_root)
print("Data-splits directory:", data_splits_dir)
print(
    "Expected target-training size:",
    EXPECTED_TARGET_TRAIN_SIZE,
)


def normalize_text_for_audit(text):
    """
    Normalize text only for duplicate and overlap detection.
    The original sentence remains unchanged for modeling.
    """
    normalized = unicodedata.normalize(
        "NFKC",
        str(text),
    )

    normalized = " ".join(
        normalized.strip().lower().split()
    )

    return normalized


def sha256_text(text):
    """
    Produce a stable SHA-256 digest for normalized text.
    """
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


# -------------------------------------------------------------
# Load SST-2 from Hugging Face Datasets.
# -------------------------------------------------------------
if ARGS.parquet_dir is None:
    sst2_dataset = load_dataset(
        DATASET_NAME,
        DATASET_CONFIGURATION,
        revision=DATASET_REVISION,
    )
else:
    sst2_dataset = load_dataset(
        "parquet",
        data_files={
            split: str(ARGS.parquet_dir / "sst2" / f"{split}-00000-of-00001.parquet")
            for split in ("train", "validation")
        },
    )

assert "train" in sst2_dataset
assert "validation" in sst2_dataset

train_df = sst2_dataset[
    "train"
].to_pandas()

validation_df = sst2_dataset[
    "validation"
].to_pandas()


# -------------------------------------------------------------
# Validate the source schema.
# -------------------------------------------------------------
required_source_columns = {
    "sentence",
    "label",
    "idx",
}

for split_name, split_df in {
    "train": train_df,
    "validation": validation_df,
}.items():
    missing_columns = (
        required_source_columns
        .difference(split_df.columns)
    )

    assert not missing_columns, (
        f"{split_name} is missing columns: "
        f"{sorted(missing_columns)}"
    )

    assert split_df["idx"].is_unique, (
        f"{split_name} contains duplicate original indices."
    )

    assert set(
        split_df["label"].unique()
    ).issubset({0, 1}), (
        f"{split_name} contains nonbinary labels."
    )

assert len(train_df) == EXPECTED_OFFICIAL_TRAIN_SIZE
assert (
    len(validation_df)
    == EXPECTED_OFFICIAL_VALIDATION_SIZE
)


# -------------------------------------------------------------
# Add stable provenance fields.
# -------------------------------------------------------------
def prepare_source_dataframe(
    dataframe,
    source_split,
):
    prepared = dataframe[
        ["sentence", "label", "idx"]
    ].copy()

    prepared = prepared.rename(
        columns={
            "idx": "original_idx",
        }
    )

    prepared["source_split"] = source_split

    prepared["record_id"] = (
        "sst2_"
        + source_split
        + "_"
        + prepared["original_idx"]
        .astype(str)
        .str.zfill(6)
    )

    prepared["normalized_text"] = (
        prepared["sentence"]
        .map(normalize_text_for_audit)
    )

    prepared["text_sha256"] = (
        prepared["normalized_text"]
        .map(sha256_text)
    )

    return prepared


train_source = prepare_source_dataframe(
    train_df,
    source_split="train",
)

validation_source = prepare_source_dataframe(
    validation_df,
    source_split="validation",
)


# -------------------------------------------------------------
# Summarize source sizes and class distributions.
# -------------------------------------------------------------
source_summary_records = []

for split_name, split_df in {
    "train": train_source,
    "validation": validation_source,
}.items():
    label_counts = (
        split_df["label"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    source_summary_records.append(
        {
            "source_split": split_name,
            "row_count": len(split_df),
            "negative_count": int(
                label_counts.loc[0]
            ),
            "positive_count": int(
                label_counts.loc[1]
            ),
            "positive_rate": float(
                label_counts.loc[1]
                / len(split_df)
            ),
            "duplicate_record_id_count": int(
                split_df["record_id"]
                .duplicated()
                .sum()
            ),
            "duplicate_normalized_text_rows": int(
                split_df["normalized_text"]
                .duplicated(
                    keep=False
                )
                .sum()
            ),
            "unique_normalized_text_count": int(
                split_df["normalized_text"]
                .nunique()
            ),
        }
    )

source_summary = pd.DataFrame(
    source_summary_records
)

display(source_summary.round(6))


# -------------------------------------------------------------
# Examine exact normalized-text overlap across source splits.
# -------------------------------------------------------------
train_text_hashes = set(
    train_source["text_sha256"]
)

validation_text_hashes = set(
    validation_source["text_sha256"]
)

cross_split_hashes = (
    train_text_hashes
    .intersection(validation_text_hashes)
)

cross_split_overlap = (
    train_source.loc[
        train_source["text_sha256"]
        .isin(cross_split_hashes),
        [
            "record_id",
            "label",
            "sentence",
            "text_sha256",
        ],
    ]
    .merge(
        validation_source.loc[
            validation_source["text_sha256"]
            .isin(cross_split_hashes),
            [
                "record_id",
                "label",
                "sentence",
                "text_sha256",
            ],
        ],
        on="text_sha256",
        how="inner",
        suffixes=(
            "_train",
            "_validation",
        ),
    )
)

print(
    "Unique normalized texts shared between "
    "official train and validation:",
    len(cross_split_hashes),
)

print(
    "Cross-split overlapping record pairs:",
    len(cross_split_overlap),
)

if not cross_split_overlap.empty:
    display(
        cross_split_overlap.head(20)
    )


# -------------------------------------------------------------
# Save immutable source manifests and metadata.
# -------------------------------------------------------------
source_manifest_dir = (
    data_splits_dir
    / "sst2_source_manifests"
)

source_manifest_dir.mkdir(
    parents=True,
    exist_ok=True,
)

train_manifest_path = (
    source_manifest_dir
    / "sst2_official_train_manifest.csv"
)

validation_manifest_path = (
    source_manifest_dir
    / "sst2_official_validation_manifest.csv"
)

source_summary_path = (
    source_manifest_dir
    / "sst2_source_summary.csv"
)

source_metadata_path = (
    source_manifest_dir
    / "sst2_source_metadata.json"
)

train_source.to_csv(
    train_manifest_path,
    index=False,
)

validation_source.to_csv(
    validation_manifest_path,
    index=False,
)

source_summary.to_csv(
    source_summary_path,
    index=False,
)

source_metadata = {
    **split_configuration,
    "train_fingerprint": getattr(
        sst2_dataset["train"],
        "_fingerprint",
        None,
    ),
    "validation_fingerprint": getattr(
        sst2_dataset["validation"],
        "_fingerprint",
        None,
    ),
    "cross_split_unique_text_overlap_count": (
        len(cross_split_hashes)
    ),
    "cross_split_record_pair_count": (
        len(cross_split_overlap)
    ),
}

source_metadata_path.write_text(
    json.dumps(
        source_metadata,
        indent=2,
    ),
    encoding="utf-8",
)

print("Official train manifest:", train_manifest_path)
print(
    "Official validation manifest:",
    validation_manifest_path,
)
print("Source metadata:", source_metadata_path)


train_duplicate_groups = (
    train_source
    .groupby("text_sha256")
    .size()
)

duplicate_groups_only = train_duplicate_groups[
    train_duplicate_groups > 1
]

print(
    "Training normalized-text groups appearing more than once:",
    len(duplicate_groups_only),
)

print(
    "Training rows belonging to duplicate groups:",
    int(duplicate_groups_only.sum()),
)

print(
    "Largest training duplicate group:",
    int(train_duplicate_groups.max()),
)

print(
    "Validation duplicate groups:",
    int(
        (
            validation_source
            .groupby("text_sha256")
            .size()
            > 1
        ).sum()
    ),
)


# Summarize every normalized-text group and its labels.
training_group_diagnostics = (
    train_source
    .groupby(
        "text_sha256",
        as_index=False,
    )
    .agg(
        group_size=("record_id", "size"),
        label_nunique=("label", "nunique"),
        normalized_text=("normalized_text", "first"),
        labels=(
            "label",
            lambda values: ",".join(
                str(value)
                for value in sorted(values.unique())
            ),
        ),
    )
)

conflicting_group_summary = (
    training_group_diagnostics.loc[
        training_group_diagnostics[
            "label_nunique"
        ] > 1
    ]
    .copy()
    .reset_index(drop=True)
)

conflicting_hashes = set(
    conflicting_group_summary["text_sha256"]
)

conflicting_label_records = (
    train_source.loc[
        train_source["text_sha256"].isin(
            conflicting_hashes
        )
    ]
    .copy()
    .sort_values(
        by=[
            "text_sha256",
            "label",
            "record_id",
        ]
    )
    .reset_index(drop=True)
)

print(
    "Conflicting normalized-text groups:",
    len(conflicting_group_summary),
)

print(
    "Records belonging to conflicting groups:",
    len(conflicting_label_records),
)

print(
    "Largest conflicting group:",
    (
        int(
            conflicting_group_summary[
                "group_size"
            ].max()
        )
        if not conflicting_group_summary.empty
        else 0
    ),
)

if not conflicting_label_records.empty:
    display(
        conflicting_label_records[
            [
                "record_id",
                "original_idx",
                "label",
                "sentence",
                "text_sha256",
            ]
        ]
    )

# Save the conflicting-label audit artifacts.
source_manifest_dir = (
    data_splits_dir
    / "sst2_source_manifests"
)

source_manifest_dir.mkdir(
    parents=True,
    exist_ok=True,
)

conflicting_groups_path = (
    source_manifest_dir
    / "sst2_conflicting_label_groups.csv"
)

conflicting_records_path = (
    source_manifest_dir
    / "sst2_conflicting_label_records.csv"
)

conflicting_group_summary.to_csv(
    conflicting_groups_path,
    index=False,
)

conflicting_label_records.to_csv(
    conflicting_records_path,
    index=False,
)

print(
    "Conflicting-group summary saved to:\n"
    f"{conflicting_groups_path}"
)

print(
    "Conflicting records saved to:\n"
    f"{conflicting_records_path}"
)


# -------------------------------------------------------------
# Separate consistent-label and conflicting-label text groups.
# -------------------------------------------------------------
consistent_train_source = (
    train_source.loc[
        ~train_source["text_sha256"].isin(
            conflicting_hashes
        )
    ]
    .copy()
)

consistent_group_table = (
    consistent_train_source
    .groupby(
        "text_sha256",
        as_index=False,
    )
    .agg(
        group_size=("record_id", "size"),
        label_nunique=("label", "nunique"),
        label=("label", "first"),
        normalized_text=("normalized_text", "first"),
    )
)

assert (
    consistent_group_table[
        "label_nunique"
    ]
    == 1
).all(), (
    "A supposedly consistent group still has "
    "multiple labels."
)

assert (
    consistent_group_table["group_size"]
    .isin([1, 2])
    .all()
), (
    "Unexpected normalized-text group size."
)

assert (
    consistent_group_table["group_size"].sum()
    + len(conflicting_label_records)
    == len(train_source)
)

print(
    "Consistent-label groups available for splitting:",
    len(consistent_group_table),
)

print(
    "Conflicting-label groups forced into target_train:",
    len(conflicting_group_summary),
)


# -------------------------------------------------------------
# Calculate proportional class targets.
# -------------------------------------------------------------
def calculate_proportional_class_targets(
    labels,
    requested_size,
):
    """
    Allocate an exact requested row count proportionally
    across classes using the largest-remainder method.
    """
    class_counts = (
        pd.Series(labels)
        .value_counts()
        .sort_index()
    )

    raw_targets = (
        class_counts
        / class_counts.sum()
        * requested_size
    )

    integer_targets = (
        np.floor(raw_targets)
        .astype(int)
    )

    remaining_rows = int(
        requested_size
        - integer_targets.sum()
    )

    fractional_parts = (
        raw_targets
        - integer_targets
    ).sort_values(
        ascending=False,
        kind="mergesort",
    )

    for label_value in (
        fractional_parts.index[
            :remaining_rows
        ]
    ):
        integer_targets.loc[
            label_value
        ] += 1

    assert integer_targets.sum() == requested_size

    return {
        int(label_value): int(target_count)
        for label_value, target_count
        in integer_targets.items()
    }


holdout_class_targets = (
    calculate_proportional_class_targets(
        labels=train_source["label"],
        requested_size=MODEL_VALIDATION_SIZE,
    )
)

assert holdout_class_targets == {
    0: 2211,
    1: 2789,
}

print(
    "Class targets for every 5,000-record holdout:",
    holdout_class_targets,
)


# -------------------------------------------------------------
# Select complete groups totaling an exact row count.
# -------------------------------------------------------------
def select_grouped_rows_exactly(
    group_pool,
    target_rows,
    random_generator,
):
    """
    Select complete one-record and two-record groups while
    reaching an exact target number of records.
    """
    pool = group_pool.copy()

    singleton_pool = pool.loc[
        pool["group_size"] == 1
    ]

    duplicate_pool = pool.loc[
        pool["group_size"] == 2
    ]

    singleton_count = len(singleton_pool)
    duplicate_count = len(duplicate_pool)

    available_row_count = int(
        pool["group_size"].sum()
    )

    assert target_rows <= available_row_count

    minimum_duplicate_groups = max(
        0,
        int(
            np.ceil(
                (
                    target_rows
                    - singleton_count
                )
                / 2
            )
        ),
    )

    maximum_duplicate_groups = min(
        duplicate_count,
        target_rows // 2,
    )

    assert (
        minimum_duplicate_groups
        <= maximum_duplicate_groups
    ), (
        "The requested number of rows cannot be "
        "formed from the available groups."
    )

    expected_duplicate_groups = int(
        round(
            target_rows
            * duplicate_count
            / available_row_count
        )
    )

    selected_duplicate_count = int(
        np.clip(
            expected_duplicate_groups,
            minimum_duplicate_groups,
            maximum_duplicate_groups,
        )
    )

    selected_singleton_count = int(
        target_rows
        - 2 * selected_duplicate_count
    )

    assert (
        0
        <= selected_singleton_count
        <= singleton_count
    )

    if selected_singleton_count > 0:
        selected_singleton_indices = (
            random_generator.choice(
                singleton_pool.index.to_numpy(),
                size=selected_singleton_count,
                replace=False,
            )
        )

        selected_singletons = pool.loc[
            selected_singleton_indices
        ]
    else:
        selected_singletons = pool.iloc[0:0]

    if selected_duplicate_count > 0:
        selected_duplicate_indices = (
            random_generator.choice(
                duplicate_pool.index.to_numpy(),
                size=selected_duplicate_count,
                replace=False,
            )
        )

        selected_duplicates = pool.loc[
            selected_duplicate_indices
        ]
    else:
        selected_duplicates = pool.iloc[0:0]

    selected_groups = pd.concat(
        [
            selected_singletons,
            selected_duplicates,
        ],
        ignore_index=True,
    )

    assert (
        selected_groups["group_size"].sum()
        == target_rows
    )

    assert selected_groups[
        "text_sha256"
    ].is_unique

    return selected_groups


# -------------------------------------------------------------
# Assign consistent-label groups to the three holdouts.
# -------------------------------------------------------------
internal_holdout_partitions = [
    "model_validation",
    "attack_calibration_nonmember",
    "attack_test_nonmember",
]

random_generator = np.random.default_rng(
    SPLIT_SEED
)

remaining_consistent_groups = (
    consistent_group_table.copy()
)

group_assignment_parts = []

for partition_name in internal_holdout_partitions:

    for label_value in [0, 1]:

        label_group_pool = (
            remaining_consistent_groups.loc[
                remaining_consistent_groups[
                    "label"
                ]
                == label_value
            ]
        )

        requested_label_rows = (
            holdout_class_targets[
                label_value
            ]
        )

        selected_label_groups = (
            select_grouped_rows_exactly(
                group_pool=label_group_pool,
                target_rows=requested_label_rows,
                random_generator=random_generator,
            )
        )

        selected_label_groups = (
            selected_label_groups.copy()
        )

        selected_label_groups[
            "assigned_partition"
        ] = partition_name

        group_assignment_parts.append(
            selected_label_groups[
                [
                    "text_sha256",
                    "group_size",
                    "assigned_partition",
                ]
            ]
        )

        selected_hashes = set(
            selected_label_groups[
                "text_sha256"
            ]
        )

        remaining_consistent_groups = (
            remaining_consistent_groups.loc[
                ~remaining_consistent_groups[
                    "text_sha256"
                ].isin(selected_hashes)
            ]
            .copy()
        )


# -------------------------------------------------------------
# Assign all remaining consistent groups to target training.
# -------------------------------------------------------------
remaining_target_groups = (
    remaining_consistent_groups[
        [
            "text_sha256",
            "group_size",
        ]
    ]
    .copy()
)

remaining_target_groups[
    "assigned_partition"
] = "target_train"

group_assignment_parts.append(
    remaining_target_groups
)


# -------------------------------------------------------------
# Force conflicting-label groups into target training.
# -------------------------------------------------------------
conflicting_target_groups = (
    training_group_diagnostics.loc[
        training_group_diagnostics[
            "label_nunique"
        ]
        > 1,
        [
            "text_sha256",
            "group_size",
        ],
    ]
    .copy()
)

conflicting_target_groups[
    "assigned_partition"
] = "target_train"

group_assignment_parts.append(
    conflicting_target_groups
)


# -------------------------------------------------------------
# Combine and validate all group assignments.
# -------------------------------------------------------------
group_assignment = pd.concat(
    group_assignment_parts,
    ignore_index=True,
)

assert (
    len(group_assignment)
    == len(training_group_diagnostics)
)

assert group_assignment[
    "text_sha256"
].is_unique

internal_partition_manifest = (
    train_source
    .merge(
        group_assignment,
        on="text_sha256",
        how="left",
        validate="many_to_one",
    )
)

assert len(internal_partition_manifest) == len(
    train_source
)

assert internal_partition_manifest[
    "assigned_partition"
].notna().all()

assert internal_partition_manifest[
    "record_id"
].is_unique


# -------------------------------------------------------------
# Validate the conflicting-group policy.
# -------------------------------------------------------------
conflicting_assignments = (
    internal_partition_manifest.loc[
        internal_partition_manifest[
            "text_sha256"
        ].isin(conflicting_hashes),
        "assigned_partition",
    ]
    .unique()
)

assert set(conflicting_assignments) == {
    "target_train"
}, (
    "A conflicting-label text group was assigned "
    "outside target_train."
)


# -------------------------------------------------------------
# Prepare the untouched official validation split.
# -------------------------------------------------------------
final_utility_test_manifest = (
    validation_source.copy()
)

final_utility_test_manifest[
    "group_size"
] = 1

final_utility_test_manifest[
    "assigned_partition"
] = "final_utility_test"


# -------------------------------------------------------------
# Validate exact partition sizes.
# -------------------------------------------------------------
expected_partition_sizes = {
    "target_train": EXPECTED_TARGET_TRAIN_SIZE,
    "model_validation": MODEL_VALIDATION_SIZE,
    "attack_calibration_nonmember": (
        ATTACK_CALIBRATION_NONMEMBER_SIZE
    ),
    "attack_test_nonmember": (
        ATTACK_TEST_NONMEMBER_SIZE
    ),
}

actual_partition_sizes = (
    internal_partition_manifest[
        "assigned_partition"
    ]
    .value_counts()
    .to_dict()
)

assert actual_partition_sizes == (
    expected_partition_sizes
)


# -------------------------------------------------------------
# Validate held-out class distributions.
# -------------------------------------------------------------
for partition_name in internal_holdout_partitions:
    partition_df = (
        internal_partition_manifest.loc[
            internal_partition_manifest[
                "assigned_partition"
            ]
            == partition_name
        ]
    )

    partition_class_counts = (
        partition_df["label"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
        .to_dict()
    )

    assert partition_class_counts == (
        holdout_class_targets
    )


# -------------------------------------------------------------
# Confirm no normalized-text group crosses partitions.
# -------------------------------------------------------------
partition_count_per_hash = (
    internal_partition_manifest
    .groupby("text_sha256")[
        "assigned_partition"
    ]
    .nunique()
)

assert partition_count_per_hash.max() == 1

assert not set(
    internal_partition_manifest["text_sha256"]
).intersection(
    set(
        final_utility_test_manifest[
            "text_sha256"
        ]
    )
)


# -------------------------------------------------------------
# Build the summary table.
# -------------------------------------------------------------
all_partition_frames = {
    "target_train": (
        internal_partition_manifest.loc[
            internal_partition_manifest[
                "assigned_partition"
            ]
            == "target_train"
        ]
    ),
    "model_validation": (
        internal_partition_manifest.loc[
            internal_partition_manifest[
                "assigned_partition"
            ]
            == "model_validation"
        ]
    ),
    "attack_calibration_nonmember": (
        internal_partition_manifest.loc[
            internal_partition_manifest[
                "assigned_partition"
            ]
            == "attack_calibration_nonmember"
        ]
    ),
    "attack_test_nonmember": (
        internal_partition_manifest.loc[
            internal_partition_manifest[
                "assigned_partition"
            ]
            == "attack_test_nonmember"
        ]
    ),
    "final_utility_test": (
        final_utility_test_manifest
    ),
}

partition_summary_records = []

for partition_name, partition_df in (
    all_partition_frames.items()
):
    label_counts = (
        partition_df["label"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    group_sizes = (
        partition_df
        .groupby("text_sha256")
        .size()
    )

    partition_summary_records.append(
        {
            "partition": partition_name,
            "row_count": len(partition_df),
            "negative_count": int(
                label_counts.loc[0]
            ),
            "positive_count": int(
                label_counts.loc[1]
            ),
            "positive_rate": float(
                label_counts.loc[1]
                / len(partition_df)
            ),
            "unique_text_group_count": int(
                partition_df[
                    "text_sha256"
                ].nunique()
            ),
            "duplicate_group_count": int(
                (group_sizes > 1).sum()
            ),
            "rows_in_duplicate_groups": int(
                group_sizes.loc[
                    group_sizes > 1
                ].sum()
            ),
            "maximum_group_size": int(
                group_sizes.max()
            ),
            "conflicting_label_group_count": int(
                partition_df.loc[
                    partition_df[
                        "text_sha256"
                    ].isin(conflicting_hashes),
                    "text_sha256",
                ].nunique()
            ),
            "minimum_nonzero_fpr": (
                1.0 / len(partition_df)
                if "attack" in partition_name
                else np.nan
            ),
        }
    )

corrected_partition_summary = pd.DataFrame(
    partition_summary_records
)

display(
    corrected_partition_summary.round(6)
)


# -------------------------------------------------------------
# Save manifests and configuration.
# -------------------------------------------------------------
corrected_split_directory = (
    data_splits_dir
    / f"sst2_corrected_seed{SPLIT_SEED}"
)

corrected_split_directory.mkdir(
    parents=True,
    exist_ok=True,
)

partition_file_names = {
    "target_train": "sst2_target_train.csv",
    "model_validation": (
        "sst2_model_validation.csv"
    ),
    "attack_calibration_nonmember": (
        "sst2_attack_calibration_nonmembers.csv"
    ),
    "attack_test_nonmember": (
        "sst2_attack_test_nonmembers.csv"
    ),
    "final_utility_test": (
        "sst2_final_utility_test.csv"
    ),
}

manifest_column_order = [
    "record_id",
    "source_split",
    "original_idx",
    "label",
    "sentence",
    "normalized_text",
    "text_sha256",
    "group_size",
    "assigned_partition",
]

saved_partition_paths = {}

for partition_name, partition_df in (
    all_partition_frames.items()
):
    output_path = (
        corrected_split_directory
        / partition_file_names[
            partition_name
        ]
    )

    partition_df[
        manifest_column_order
    ].sort_values(
        by="record_id"
    ).to_csv(
        output_path,
        index=False,
    )

    saved_partition_paths[
        partition_name
    ] = str(output_path)

combined_manifest_path = (
    corrected_split_directory
    / "sst2_internal_partition_manifest.csv"
)

internal_partition_manifest[
    manifest_column_order
].sort_values(
    by=[
        "assigned_partition",
        "record_id",
    ]
).to_csv(
    combined_manifest_path,
    index=False,
)

partition_summary_path = (
    corrected_split_directory
    / "sst2_corrected_partition_summary.csv"
)

corrected_partition_summary.to_csv(
    partition_summary_path,
    index=False,
)

partition_configuration_path = (
    corrected_split_directory
    / "sst2_corrected_partition_config.json"
)

partition_configuration = {
    **split_configuration,
    "holdout_class_targets": (
        holdout_class_targets
    ),
    "actual_partition_sizes": (
        actual_partition_sizes
    ),
    "grouping_key": "text_sha256",
    "conflicting_label_group_count": (
        len(conflicting_group_summary)
    ),
    "conflicting_label_record_count": (
        len(conflicting_label_records)
    ),
    "conflicting_label_policy": (
        "All conflicting-label normalized-text groups "
        "are forced into target_train and excluded from "
        "later attack-member sampling."
    ),
    "saved_partition_paths": (
        saved_partition_paths
    ),
    "combined_manifest_path": str(
        combined_manifest_path
    ),
    "partition_summary_path": str(
        partition_summary_path
    ),
}

partition_configuration_path.write_text(
    json.dumps(
        partition_configuration,
        indent=2,
    ),
    encoding="utf-8",
)

print(
    "Corrected split directory:\n"
    f"{corrected_split_directory}"
)

print(
    "Combined internal manifest:\n"
    f"{combined_manifest_path}"
)

print(
    "Partition configuration:\n"
    f"{partition_configuration_path}"
)


# -------------------------------------------------------------
# Identify eligible target-training records.
# -------------------------------------------------------------
eligible_target_member_records = (
    internal_partition_manifest.loc[
        (
            internal_partition_manifest[
                "assigned_partition"
            ]
            == "target_train"
        )
        & (
            ~internal_partition_manifest[
                "text_sha256"
            ].isin(conflicting_hashes)
        )
    ]
    .copy()
)

assert not eligible_target_member_records[
    "text_sha256"
].isin(conflicting_hashes).any()

assert (
    eligible_target_member_records[
        "assigned_partition"
    ]
    == "target_train"
).all()


# -------------------------------------------------------------
# Build one row per eligible normalized-text group.
# -------------------------------------------------------------
eligible_target_member_groups = (
    eligible_target_member_records
    .groupby(
        "text_sha256",
        as_index=False,
    )
    .agg(
        group_size=("record_id", "size"),
        label_nunique=("label", "nunique"),
        label=("label", "first"),
        normalized_text=("normalized_text", "first"),
    )
)

assert (
    eligible_target_member_groups[
        "label_nunique"
    ]
    == 1
).all(), (
    "An eligible attack-member group contains "
    "conflicting labels."
)

assert (
    eligible_target_member_groups[
        "group_size"
    ]
    .isin([1, 2])
    .all()
), (
    "An unexpected normalized-text group size "
    "was found."
)

print(
    "Eligible target-training records:",
    len(eligible_target_member_records),
)

print(
    "Eligible target-training text groups:",
    len(eligible_target_member_groups),
)


# -------------------------------------------------------------
# Select two disjoint grouped member pools.
# -------------------------------------------------------------
attack_member_roles = [
    "attack_calibration_member",
    "attack_test_member",
]

member_random_generator = np.random.default_rng(
    ATTACK_MEMBER_SEED
)

remaining_member_groups = (
    eligible_target_member_groups.copy()
)

attack_member_group_parts = []

for member_role in attack_member_roles:

    for label_value in [0, 1]:

        available_label_groups = (
            remaining_member_groups.loc[
                remaining_member_groups[
                    "label"
                ]
                == label_value
            ]
        )

        requested_rows = (
            holdout_class_targets[
                label_value
            ]
        )

        selected_groups = (
            select_grouped_rows_exactly(
                group_pool=available_label_groups,
                target_rows=requested_rows,
                random_generator=(
                    member_random_generator
                ),
            )
        )

        selected_groups = selected_groups.copy()

        selected_groups[
            "attack_member_role"
        ] = member_role

        attack_member_group_parts.append(
            selected_groups[
                [
                    "text_sha256",
                    "label",
                    "group_size",
                    "attack_member_role",
                ]
            ]
        )

        selected_hashes = set(
            selected_groups[
                "text_sha256"
            ]
        )

        remaining_member_groups = (
            remaining_member_groups.loc[
                ~remaining_member_groups[
                    "text_sha256"
                ].isin(selected_hashes)
            ]
            .copy()
        )

attack_member_group_assignment = pd.concat(
    attack_member_group_parts,
    ignore_index=True,
)

assert attack_member_group_assignment[
    "text_sha256"
].is_unique


# -------------------------------------------------------------
# Recover all selected record-level member rows.
# -------------------------------------------------------------
selected_attack_member_records = (
    eligible_target_member_records
    .merge(
        attack_member_group_assignment[
            [
                "text_sha256",
                "attack_member_role",
            ]
        ],
        on="text_sha256",
        how="inner",
        validate="many_to_one",
    )
)

attack_calibration_members = (
    selected_attack_member_records.loc[
        selected_attack_member_records[
            "attack_member_role"
        ]
        == "attack_calibration_member"
    ]
    .copy()
    .reset_index(drop=True)
)

attack_test_members = (
    selected_attack_member_records.loc[
        selected_attack_member_records[
            "attack_member_role"
        ]
        == "attack_test_member"
    ]
    .copy()
    .reset_index(drop=True)
)


# -------------------------------------------------------------
# Recover the corresponding nonmember pools.
# -------------------------------------------------------------
attack_calibration_nonmembers = (
    internal_partition_manifest.loc[
        internal_partition_manifest[
            "assigned_partition"
        ]
        == "attack_calibration_nonmember"
    ]
    .copy()
    .reset_index(drop=True)
)

attack_test_nonmembers = (
    internal_partition_manifest.loc[
        internal_partition_manifest[
            "assigned_partition"
        ]
        == "attack_test_nonmember"
    ]
    .copy()
    .reset_index(drop=True)
)


# -------------------------------------------------------------
# Validate size and target-class matching.
# -------------------------------------------------------------
member_and_nonmember_pools = {
    "attack_calibration_member": (
        attack_calibration_members
    ),
    "attack_calibration_nonmember": (
        attack_calibration_nonmembers
    ),
    "attack_test_member": (
        attack_test_members
    ),
    "attack_test_nonmember": (
        attack_test_nonmembers
    ),
}

for pool_name, pool_df in (
    member_and_nonmember_pools.items()
):
    assert len(pool_df) == 5_000, (
        f"{pool_name} does not contain 5,000 records."
    )

    pool_class_counts = (
        pool_df["label"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
        .to_dict()
    )

    assert pool_class_counts == (
        holdout_class_targets
    ), (
        f"{pool_name} does not have the expected "
        "class distribution."
    )


# -------------------------------------------------------------
# Validate disjointness and group integrity.
# -------------------------------------------------------------
calibration_member_ids = set(
    attack_calibration_members["record_id"]
)

test_member_ids = set(
    attack_test_members["record_id"]
)

assert calibration_member_ids.isdisjoint(
    test_member_ids
), (
    "Calibration and test member records overlap."
)

calibration_member_hashes = set(
    attack_calibration_members[
        "text_sha256"
    ]
)

test_member_hashes = set(
    attack_test_members[
        "text_sha256"
    ]
)

assert calibration_member_hashes.isdisjoint(
    test_member_hashes
), (
    "Calibration and test member text groups overlap."
)

all_nonmember_hashes = set(
    pd.concat(
        [
            attack_calibration_nonmembers[
                "text_sha256"
            ],
            attack_test_nonmembers[
                "text_sha256"
            ],
            final_utility_test_manifest[
                "text_sha256"
            ],
        ],
        ignore_index=True,
    )
)

assert calibration_member_hashes.isdisjoint(
    all_nonmember_hashes
)

assert test_member_hashes.isdisjoint(
    all_nonmember_hashes
)

assert not calibration_member_hashes.intersection(
    conflicting_hashes
)

assert not test_member_hashes.intersection(
    conflicting_hashes
)

assert (
    attack_calibration_members[
        "assigned_partition"
    ]
    == "target_train"
).all()

assert (
    attack_test_members[
        "assigned_partition"
    ]
    == "target_train"
).all()


# -------------------------------------------------------------
# Create complete calibration and test attack manifests.
# -------------------------------------------------------------
def create_attack_evaluation_manifest(
    member_dataframe,
    nonmember_dataframe,
    attack_stage,
):
    members = member_dataframe.copy()
    nonmembers = nonmember_dataframe.copy()

    members["membership_label"] = 1
    nonmembers["membership_label"] = 0

    members["attack_stage"] = attack_stage
    nonmembers["attack_stage"] = attack_stage

    members["attack_role"] = "member"
    nonmembers["attack_role"] = "nonmember"

    combined = pd.concat(
        [
            members,
            nonmembers,
        ],
        ignore_index=True,
    )

    combined = combined.sort_values(
        by=[
            "membership_label",
            "label",
            "record_id",
        ]
    ).reset_index(drop=True)

    return combined


attack_calibration_manifest = (
    create_attack_evaluation_manifest(
        member_dataframe=(
            attack_calibration_members
        ),
        nonmember_dataframe=(
            attack_calibration_nonmembers
        ),
        attack_stage="calibration",
    )
)

attack_test_manifest = (
    create_attack_evaluation_manifest(
        member_dataframe=attack_test_members,
        nonmember_dataframe=(
            attack_test_nonmembers
        ),
        attack_stage="test",
    )
)

assert len(attack_calibration_manifest) == 10_000
assert len(attack_test_manifest) == 10_000

assert (
    attack_calibration_manifest[
        "membership_label"
    ]
    .value_counts()
    .to_dict()
    == {0: 5_000, 1: 5_000}
)

assert (
    attack_test_manifest[
        "membership_label"
    ]
    .value_counts()
    .to_dict()
    == {0: 5_000, 1: 5_000}
)


# -------------------------------------------------------------
# Create a concise pool summary.
# -------------------------------------------------------------
attack_pool_summary_records = []

for pool_name, pool_df in (
    member_and_nonmember_pools.items()
):
    label_counts = (
        pool_df["label"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    group_sizes = (
        pool_df
        .groupby("text_sha256")
        .size()
    )

    attack_pool_summary_records.append(
        {
            "pool": pool_name,
            "row_count": len(pool_df),
            "negative_count": int(
                label_counts.loc[0]
            ),
            "positive_count": int(
                label_counts.loc[1]
            ),
            "positive_rate": float(
                label_counts.loc[1]
                / len(pool_df)
            ),
            "unique_text_group_count": int(
                pool_df[
                    "text_sha256"
                ].nunique()
            ),
            "duplicate_group_count": int(
                (group_sizes > 1).sum()
            ),
            "rows_in_duplicate_groups": int(
                group_sizes.loc[
                    group_sizes > 1
                ].sum()
            ),
            "maximum_group_size": int(
                group_sizes.max()
            ),
            "conflicting_group_count": int(
                pool_df.loc[
                    pool_df[
                        "text_sha256"
                    ].isin(conflicting_hashes),
                    "text_sha256",
                ].nunique()
            ),
        }
    )

attack_pool_summary = pd.DataFrame(
    attack_pool_summary_records
)

display(
    attack_pool_summary.round(6)
)


# -------------------------------------------------------------
# Display paired class counts.
# -------------------------------------------------------------
calibration_class_match = pd.crosstab(
    attack_calibration_manifest[
        "membership_label"
    ],
    attack_calibration_manifest["label"],
).reindex(
    index=[0, 1],
    columns=[0, 1],
    fill_value=0,
)

test_class_match = pd.crosstab(
    attack_test_manifest[
        "membership_label"
    ],
    attack_test_manifest["label"],
).reindex(
    index=[0, 1],
    columns=[0, 1],
    fill_value=0,
)

print("Calibration class matching:")
display(calibration_class_match)

print("Test class matching:")
display(test_class_match)

assert calibration_class_match.loc[0].equals(
    calibration_class_match.loc[1]
)

assert test_class_match.loc[0].equals(
    test_class_match.loc[1]
)


# -------------------------------------------------------------
# Save member selections and attack manifests.
# -------------------------------------------------------------
attack_member_group_assignment_path = (
    corrected_split_directory
    / "sst2_attack_member_group_assignments.csv"
)

attack_calibration_members_path = (
    corrected_split_directory
    / "sst2_attack_calibration_members.csv"
)

attack_test_members_path = (
    corrected_split_directory
    / "sst2_attack_test_members.csv"
)

attack_calibration_manifest_path = (
    corrected_split_directory
    / "sst2_attack_calibration_manifest.csv"
)

attack_test_manifest_path = (
    corrected_split_directory
    / "sst2_attack_test_manifest.csv"
)

attack_pool_summary_path = (
    corrected_split_directory
    / "sst2_attack_pool_summary.csv"
)

attack_member_config_path = (
    corrected_split_directory
    / "sst2_attack_member_selection_config.json"
)

attack_member_group_assignment.to_csv(
    attack_member_group_assignment_path,
    index=False,
)

member_manifest_columns = (
    manifest_column_order
    + ["attack_member_role"]
)

attack_calibration_members[
    member_manifest_columns
].sort_values(
    by="record_id"
).to_csv(
    attack_calibration_members_path,
    index=False,
)

attack_test_members[
    member_manifest_columns
].sort_values(
    by="record_id"
).to_csv(
    attack_test_members_path,
    index=False,
)

attack_manifest_columns = (
    manifest_column_order
    + [
        "attack_stage",
        "attack_role",
        "membership_label",
    ]
)

attack_calibration_manifest[
    attack_manifest_columns
].to_csv(
    attack_calibration_manifest_path,
    index=False,
)

attack_test_manifest[
    attack_manifest_columns
].to_csv(
    attack_test_manifest_path,
    index=False,
)

attack_pool_summary.to_csv(
    attack_pool_summary_path,
    index=False,
)

attack_member_configuration = {
    "attack_member_seed": ATTACK_MEMBER_SEED,
    "calibration_member_count": (
        len(attack_calibration_members)
    ),
    "test_member_count": (
        len(attack_test_members)
    ),
    "class_targets_per_member_pool": (
        holdout_class_targets
    ),
    "conflicting_groups_excluded": (
        len(conflicting_group_summary)
    ),
    "member_selection_policy": (
        "Complete consistent-label normalized-text "
        "groups were selected from target_train. "
        "Calibration and test member groups are disjoint."
    ),
    "attack_calibration_manifest": str(
        attack_calibration_manifest_path
    ),
    "attack_test_manifest": str(
        attack_test_manifest_path
    ),
}

attack_member_config_path.write_text(
    json.dumps(
        attack_member_configuration,
        indent=2,
    ),
    encoding="utf-8",
)

print(
    "Attack-calibration members saved to:\n"
    f"{attack_calibration_members_path}"
)

print(
    "Attack-test members saved to:\n"
    f"{attack_test_members_path}"
)

print(
    "Complete calibration manifest saved to:\n"
    f"{attack_calibration_manifest_path}"
)

print(
    "Complete test manifest saved to:\n"
    f"{attack_test_manifest_path}"
)

print(
    "Attack-member configuration saved to:\n"
    f"{attack_member_config_path}"
)


# -------------------------------------------------------------
# Define all source and corrected-split artifacts.
# -------------------------------------------------------------
artifact_files = {
    # Original source manifests
    "official_train_manifest": (
        source_manifest_dir
        / "sst2_official_train_manifest.csv"
    ),
    "official_validation_manifest": (
        source_manifest_dir
        / "sst2_official_validation_manifest.csv"
    ),
    "source_summary": (
        source_manifest_dir
        / "sst2_source_summary.csv"
    ),
    "source_metadata": (
        source_manifest_dir
        / "sst2_source_metadata.json"
    ),
    "conflicting_label_groups": (
        source_manifest_dir
        / "sst2_conflicting_label_groups.csv"
    ),
    "conflicting_label_records": (
        source_manifest_dir
        / "sst2_conflicting_label_records.csv"
    ),

    # Corrected primary partitions
    "target_train": (
        corrected_split_directory
        / "sst2_target_train.csv"
    ),
    "model_validation": (
        corrected_split_directory
        / "sst2_model_validation.csv"
    ),
    "attack_calibration_nonmembers": (
        corrected_split_directory
        / "sst2_attack_calibration_nonmembers.csv"
    ),
    "attack_test_nonmembers": (
        corrected_split_directory
        / "sst2_attack_test_nonmembers.csv"
    ),
    "final_utility_test": (
        corrected_split_directory
        / "sst2_final_utility_test.csv"
    ),
    "internal_partition_manifest": (
        corrected_split_directory
        / "sst2_internal_partition_manifest.csv"
    ),
    "corrected_partition_summary": (
        corrected_split_directory
        / "sst2_corrected_partition_summary.csv"
    ),
    "corrected_partition_config": (
        corrected_split_directory
        / "sst2_corrected_partition_config.json"
    ),

    # Attack-member selections and manifests
    "attack_member_group_assignments": (
        corrected_split_directory
        / "sst2_attack_member_group_assignments.csv"
    ),
    "attack_calibration_members": (
        corrected_split_directory
        / "sst2_attack_calibration_members.csv"
    ),
    "attack_test_members": (
        corrected_split_directory
        / "sst2_attack_test_members.csv"
    ),
    "attack_calibration_manifest": (
        corrected_split_directory
        / "sst2_attack_calibration_manifest.csv"
    ),
    "attack_test_manifest": (
        corrected_split_directory
        / "sst2_attack_test_manifest.csv"
    ),
    "attack_pool_summary": (
        corrected_split_directory
        / "sst2_attack_pool_summary.csv"
    ),
    "attack_member_selection_config": (
        corrected_split_directory
        / "sst2_attack_member_selection_config.json"
    ),
}


# -------------------------------------------------------------
# Confirm that every expected artifact exists.
# -------------------------------------------------------------
missing_artifacts = [
    artifact_name
    for artifact_name, artifact_path
    in artifact_files.items()
    if not artifact_path.exists()
]

assert not missing_artifacts, (
    "The following required artifacts are missing: "
    + ", ".join(missing_artifacts)
)

print(
    f"All {len(artifact_files)} required SST-2 artifacts "
    "were located successfully."
)


# -------------------------------------------------------------
# Reload principal CSV files from disk.
# -------------------------------------------------------------
disk_target_train = pd.read_csv(
    artifact_files["target_train"]
)

disk_model_validation = pd.read_csv(
    artifact_files["model_validation"]
)

disk_calibration_nonmembers = pd.read_csv(
    artifact_files[
        "attack_calibration_nonmembers"
    ]
)

disk_test_nonmembers = pd.read_csv(
    artifact_files[
        "attack_test_nonmembers"
    ]
)

disk_final_utility_test = pd.read_csv(
    artifact_files["final_utility_test"]
)

disk_calibration_members = pd.read_csv(
    artifact_files[
        "attack_calibration_members"
    ]
)

disk_test_members = pd.read_csv(
    artifact_files["attack_test_members"]
)

disk_calibration_manifest = pd.read_csv(
    artifact_files[
        "attack_calibration_manifest"
    ]
)

disk_test_manifest = pd.read_csv(
    artifact_files["attack_test_manifest"]
)

disk_conflicting_groups = pd.read_csv(
    artifact_files[
        "conflicting_label_groups"
    ]
)


# -------------------------------------------------------------
# Define validation helpers.
# -------------------------------------------------------------
validation_records = []


def add_validation_check(
    check_id,
    description,
    passed,
    evidence,
):
    """
    Add one cross-file validation result.
    """
    validation_records.append(
        {
            "check_id": check_id,
            "description": description,
            "passed": bool(passed),
            "evidence": str(evidence),
        }
    )


def get_binary_class_counts(dataframe):
    """
    Return negative and positive row counts.
    """
    counts = (
        dataframe["label"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
    )

    return {
        0: int(counts.loc[0]),
        1: int(counts.loc[1]),
    }


def stored_group_sizes_are_correct(dataframe):
    """
    Verify that each stored group_size equals the actual
    number of rows sharing the corresponding text hash.
    """
    observed_sizes = (
        dataframe
        .groupby("text_sha256")
        .size()
        .sort_index()
    )

    stored_sizes = (
        dataframe
        .groupby("text_sha256")[
            "group_size"
        ]
        .first()
        .astype(int)
        .sort_index()
    )

    return observed_sizes.equals(stored_sizes)


# -------------------------------------------------------------
# Validate primary partition sizes and classes.
# -------------------------------------------------------------
primary_partition_frames = {
    "target_train": disk_target_train,
    "model_validation": disk_model_validation,
    "attack_calibration_nonmember": (
        disk_calibration_nonmembers
    ),
    "attack_test_nonmember": (
        disk_test_nonmembers
    ),
    "final_utility_test": (
        disk_final_utility_test
    ),
}

expected_rows_by_partition = {
    "target_train": 52_349,
    "model_validation": 5_000,
    "attack_calibration_nonmember": 5_000,
    "attack_test_nonmember": 5_000,
    "final_utility_test": 872,
}

expected_classes_by_partition = {
    "target_train": {
        0: 23_147,
        1: 29_202,
    },
    "model_validation": {
        0: 2_211,
        1: 2_789,
    },
    "attack_calibration_nonmember": {
        0: 2_211,
        1: 2_789,
    },
    "attack_test_nonmember": {
        0: 2_211,
        1: 2_789,
    },
    "final_utility_test": {
        0: 428,
        1: 444,
    },
}

for partition_name, partition_df in (
    primary_partition_frames.items()
):
    actual_rows = len(partition_df)

    add_validation_check(
        check_id=(
            f"P_SIZE_{partition_name}"
        ),
        description=(
            f"{partition_name} has the expected "
            "number of rows."
        ),
        passed=(
            actual_rows
            == expected_rows_by_partition[
                partition_name
            ]
        ),
        evidence=(
            f"actual={actual_rows}; "
            f"expected="
            f"{expected_rows_by_partition[partition_name]}"
        ),
    )

    actual_classes = get_binary_class_counts(
        partition_df
    )

    add_validation_check(
        check_id=(
            f"P_CLASS_{partition_name}"
        ),
        description=(
            f"{partition_name} has the expected "
            "class distribution."
        ),
        passed=(
            actual_classes
            == expected_classes_by_partition[
                partition_name
            ]
        ),
        evidence=(
            f"actual={actual_classes}; "
            f"expected="
            f"{expected_classes_by_partition[partition_name]}"
        ),
    )

    add_validation_check(
        check_id=(
            f"P_GROUP_{partition_name}"
        ),
        description=(
            f"{partition_name} has consistent "
            "stored group sizes."
        ),
        passed=stored_group_sizes_are_correct(
            partition_df
        ),
        evidence=(
            f"unique_text_groups="
            f"{partition_df['text_sha256'].nunique()}"
        ),
    )


# -------------------------------------------------------------
# Validate disjointness of the five primary partitions.
# -------------------------------------------------------------
combined_primary_partitions = pd.concat(
    [
        partition_df.assign(
            validation_partition=partition_name
        )
        for partition_name, partition_df
        in primary_partition_frames.items()
    ],
    ignore_index=True,
)

primary_duplicate_record_ids = int(
    combined_primary_partitions[
        "record_id"
    ]
    .duplicated()
    .sum()
)

add_validation_check(
    check_id="P_PRIMARY_RECORD_DISJOINT",
    description=(
        "Primary partitions are disjoint by record ID."
    ),
    passed=(
        primary_duplicate_record_ids == 0
    ),
    evidence=(
        f"duplicate_record_ids="
        f"{primary_duplicate_record_ids}"
    ),
)

partition_count_per_text_hash = (
    combined_primary_partitions
    .groupby("text_sha256")[
        "validation_partition"
    ]
    .nunique()
)

cross_partition_text_hash_count = int(
    (
        partition_count_per_text_hash
        > 1
    ).sum()
)

add_validation_check(
    check_id="P_PRIMARY_TEXT_DISJOINT",
    description=(
        "No normalized-text group crosses primary "
        "partitions."
    ),
    passed=(
        cross_partition_text_hash_count == 0
    ),
    evidence=(
        f"cross_partition_text_hashes="
        f"{cross_partition_text_hash_count}"
    ),
)


# -------------------------------------------------------------
# Validate member pools.
# -------------------------------------------------------------
target_train_ids = set(
    disk_target_train["record_id"]
)

target_train_hashes = set(
    disk_target_train["text_sha256"]
)

calibration_member_ids = set(
    disk_calibration_members["record_id"]
)

test_member_ids = set(
    disk_test_members["record_id"]
)

calibration_member_hashes = set(
    disk_calibration_members[
        "text_sha256"
    ]
)

test_member_hashes = set(
    disk_test_members["text_sha256"]
)

conflicting_hashes_from_disk = set(
    disk_conflicting_groups[
        "text_sha256"
    ]
)

add_validation_check(
    check_id="M_CALIBRATION_SUBSET",
    description=(
        "Calibration members are a subset of "
        "target_train."
    ),
    passed=(
        calibration_member_ids
        .issubset(target_train_ids)
    ),
    evidence=(
        f"calibration_members="
        f"{len(calibration_member_ids)}"
    ),
)

add_validation_check(
    check_id="M_TEST_SUBSET",
    description=(
        "Test members are a subset of target_train."
    ),
    passed=(
        test_member_ids
        .issubset(target_train_ids)
    ),
    evidence=(
        f"test_members="
        f"{len(test_member_ids)}"
    ),
)

add_validation_check(
    check_id="M_MEMBER_RECORD_DISJOINT",
    description=(
        "Calibration and test member records "
        "are disjoint."
    ),
    passed=(
        calibration_member_ids
        .isdisjoint(test_member_ids)
    ),
    evidence=(
        f"record_overlap="
        f"{len(calibration_member_ids.intersection(test_member_ids))}"
    ),
)

add_validation_check(
    check_id="M_MEMBER_TEXT_DISJOINT",
    description=(
        "Calibration and test member text groups "
        "are disjoint."
    ),
    passed=(
        calibration_member_hashes
        .isdisjoint(test_member_hashes)
    ),
    evidence=(
        f"text_hash_overlap="
        f"{len(calibration_member_hashes.intersection(test_member_hashes))}"
    ),
)

selected_member_hashes = (
    calibration_member_hashes
    .union(test_member_hashes)
)

add_validation_check(
    check_id="M_CONFLICTING_EXCLUDED",
    description=(
        "Conflicting-label groups are excluded "
        "from both attack-member pools."
    ),
    passed=(
        selected_member_hashes
        .isdisjoint(
            conflicting_hashes_from_disk
        )
    ),
    evidence=(
        f"conflicting_hash_overlap="
        f"{len(selected_member_hashes.intersection(conflicting_hashes_from_disk))}"
    ),
)

add_validation_check(
    check_id="M_MEMBER_GROUPS_IN_TARGET",
    description=(
        "Every selected member text group is "
        "contained in target_train."
    ),
    passed=(
        selected_member_hashes
        .issubset(target_train_hashes)
    ),
    evidence=(
        f"selected_member_groups="
        f"{len(selected_member_hashes)}"
    ),
)


# -------------------------------------------------------------
# Validate attack manifestations.
# -------------------------------------------------------------
def validate_attack_manifest(
    manifest,
    member_dataframe,
    nonmember_dataframe,
    expected_stage,
    prefix,
):
    expected_record_ids = set(
        member_dataframe["record_id"]
    ).union(
        set(
            nonmember_dataframe[
                "record_id"
            ]
        )
    )

    actual_record_ids = set(
        manifest["record_id"]
    )

    add_validation_check(
        check_id=f"{prefix}_SIZE",
        description=(
            f"{expected_stage} attack manifest "
            "contains 10,000 records."
        ),
        passed=(
            len(manifest) == 10_000
        ),
        evidence=(
            f"row_count={len(manifest)}"
        ),
    )

    add_validation_check(
        check_id=f"{prefix}_IDENTITIES",
        description=(
            f"{expected_stage} manifest contains "
            "exactly the expected member and "
            "nonmember records."
        ),
        passed=(
            actual_record_ids
            == expected_record_ids
        ),
        evidence=(
            f"actual_unique_ids="
            f"{len(actual_record_ids)}; "
            f"expected_unique_ids="
            f"{len(expected_record_ids)}"
        ),
    )

    membership_counts = (
        manifest["membership_label"]
        .value_counts()
        .reindex([0, 1], fill_value=0)
        .to_dict()
    )

    add_validation_check(
        check_id=f"{prefix}_MEMBERSHIP_BALANCE",
        description=(
            f"{expected_stage} manifest contains "
            "5,000 members and 5,000 nonmembers."
        ),
        passed=(
            membership_counts
            == {0: 5_000, 1: 5_000}
        ),
        evidence=(
            f"membership_counts="
            f"{membership_counts}"
        ),
    )

    class_table = pd.crosstab(
        manifest["membership_label"],
        manifest["label"],
    ).reindex(
        index=[0, 1],
        columns=[0, 1],
        fill_value=0,
    )

    class_matched = (
        class_table.loc[0]
        .equals(class_table.loc[1])
    )

    add_validation_check(
        check_id=f"{prefix}_CLASS_MATCH",
        description=(
            f"{expected_stage} members and "
            "nonmembers are exactly class-matched."
        ),
        passed=class_matched,
        evidence=(
            f"nonmembers={class_table.loc[0].to_dict()}; "
            f"members={class_table.loc[1].to_dict()}"
        ),
    )

    stage_values = set(
        manifest["attack_stage"].unique()
    )

    add_validation_check(
        check_id=f"{prefix}_STAGE",
        description=(
            f"{expected_stage} manifest has the "
            "correct attack-stage designation."
        ),
        passed=(
            stage_values == {expected_stage}
        ),
        evidence=(
            f"attack_stage_values="
            f"{stage_values}"
        ),
    )

    member_role_valid = (
        manifest.loc[
            manifest["membership_label"] == 1,
            "attack_role",
        ]
        == "member"
    ).all()

    nonmember_role_valid = (
        manifest.loc[
            manifest["membership_label"] == 0,
            "attack_role",
        ]
        == "nonmember"
    ).all()

    add_validation_check(
        check_id=f"{prefix}_ROLES",
        description=(
            f"{expected_stage} attack roles agree "
            "with membership labels."
        ),
        passed=(
            member_role_valid
            and nonmember_role_valid
        ),
        evidence=(
            f"member_roles_valid={member_role_valid}; "
            f"nonmember_roles_valid={nonmember_role_valid}"
        ),
    )

    member_hashes = set(
        manifest.loc[
            manifest["membership_label"] == 1,
            "text_sha256",
        ]
    )

    nonmember_hashes = set(
        manifest.loc[
            manifest["membership_label"] == 0,
            "text_sha256",
        ]
    )

    text_overlap_count = len(
        member_hashes.intersection(
            nonmember_hashes
        )
    )

    add_validation_check(
        check_id=f"{prefix}_TEXT_DISJOINT",
        description=(
            f"{expected_stage} member and "
            "nonmember normalized texts are disjoint."
        ),
        passed=(
            text_overlap_count == 0
        ),
        evidence=(
            f"member_nonmember_text_overlap="
            f"{text_overlap_count}"
        ),
    )


validate_attack_manifest(
    manifest=disk_calibration_manifest,
    member_dataframe=disk_calibration_members,
    nonmember_dataframe=(
        disk_calibration_nonmembers
    ),
    expected_stage="calibration",
    prefix="A_CALIBRATION",
)

validate_attack_manifest(
    manifest=disk_test_manifest,
    member_dataframe=disk_test_members,
    nonmember_dataframe=(
        disk_test_nonmembers
    ),
    expected_stage="test",
    prefix="A_TEST",
)


# -------------------------------------------------------------
# Confirm complete calibration/test separation.
# -------------------------------------------------------------
calibration_manifest_ids = set(
    disk_calibration_manifest["record_id"]
)

test_manifest_ids = set(
    disk_test_manifest["record_id"]
)

calibration_manifest_hashes = set(
    disk_calibration_manifest[
        "text_sha256"
    ]
)

test_manifest_hashes = set(
    disk_test_manifest[
        "text_sha256"
    ]
)

add_validation_check(
    check_id="A_STAGE_RECORD_DISJOINT",
    description=(
        "Calibration and test attack manifests "
        "are disjoint by record ID."
    ),
    passed=(
        calibration_manifest_ids
        .isdisjoint(test_manifest_ids)
    ),
    evidence=(
        f"record_overlap="
        f"{len(calibration_manifest_ids.intersection(test_manifest_ids))}"
    ),
)

add_validation_check(
    check_id="A_STAGE_TEXT_DISJOINT",
    description=(
        "Calibration and test attack manifests "
        "are disjoint by normalized-text group."
    ),
    passed=(
        calibration_manifest_hashes
        .isdisjoint(test_manifest_hashes)
    ),
    evidence=(
        f"text_hash_overlap="
        f"{len(calibration_manifest_hashes.intersection(test_manifest_hashes))}"
    ),
)


# -------------------------------------------------------------
# Create and save the validation report.
# -------------------------------------------------------------
split_validation_report = pd.DataFrame(
    validation_records
)

validation_report_path = (
    corrected_split_directory
    / "sst2_split_validation_report.csv"
)

split_validation_report.to_csv(
    validation_report_path,
    index=False,
)

display(split_validation_report)

failed_validation_checks = (
    split_validation_report.loc[
        ~split_validation_report["passed"],
        [
            "check_id",
            "description",
            "evidence",
        ],
    ]
)

assert failed_validation_checks.empty, (
    "One or more final SST-2 split checks failed:\n"
    + failed_validation_checks.to_string(
        index=False
    )
)

print(
    f"All {len(split_validation_report)} final "
    "SST-2 split checks passed."
)


# -------------------------------------------------------------
# Calculate SHA-256 file checksums.
# -------------------------------------------------------------
def calculate_file_sha256(
    file_path,
    chunk_size=1024 * 1024,
):
    """
    Calculate a SHA-256 checksum without loading the
    complete file into memory.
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
    artifact_files
):
    artifact_path = artifact_files[
        artifact_name
    ]

    checksum_records.append(
        {
            "artifact_name": artifact_name,
            "file_name": artifact_path.name,
            "relative_path": str(
                artifact_path.relative_to(
                    project_root
                )
            ),
            "size_bytes": (
                artifact_path.stat().st_size
            ),
            "sha256": (
                calculate_file_sha256(
                    artifact_path
                )
            ),
        }
    )

split_file_checksums = pd.DataFrame(
    checksum_records
)

# Create one checksum for the complete ordered artifact set.
bundle_checksum_material = "\n".join(
    (
        row["artifact_name"]
        + ":"
        + row["sha256"]
    )
    for row in checksum_records
)

split_bundle_sha256 = hashlib.sha256(
    bundle_checksum_material.encode(
        "utf-8"
    )
).hexdigest()

checksums_path = (
    corrected_split_directory
    / "sst2_split_file_checksums.csv"
)

checksum_metadata_path = (
    corrected_split_directory
    / "sst2_split_checksum_metadata.json"
)

split_file_checksums.to_csv(
    checksums_path,
    index=False,
)

checksum_metadata = {
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "artifact_count": len(
        split_file_checksums
    ),
    "bundle_sha256": (
        split_bundle_sha256
    ),
    "checksum_algorithm": "SHA-256",
    "validation_report": str(
        validation_report_path
    ),
    "all_validation_checks_passed": True,
}

checksum_metadata_path.write_text(
    json.dumps(
        checksum_metadata,
        indent=2,
    ),
    encoding="utf-8",
)

display(split_file_checksums)

print(
    "Split validation report saved to:\n"
    f"{validation_report_path}"
)

print(
    "File-checksum inventory saved to:\n"
    f"{checksums_path}"
)

print(
    "Checksum metadata saved to:\n"
    f"{checksum_metadata_path}"
)

print(
    "Complete SST-2 split-bundle SHA-256:\n"
    f"{split_bundle_sha256}"
)
