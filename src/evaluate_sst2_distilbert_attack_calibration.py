from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "42")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer

SCRIPT_PATH = Path(__file__).resolve()
SRC_DIRECTORY = SCRIPT_PATH.parent

if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from attack_scores import (
    build_base_attack_score_frame,
    class_conditional_loss_scores,
    fit_class_conditional_loss_reference,
)


EXPECTED_SPLIT_BUNDLE_SHA256 = (
    "6029ce64156fa13a010c3461db5db8e5"
    "affc5b2ea9380a4bfda34ee8163796a9"
)

EXPECTED_STEP5_BUNDLE_SHA256 = (
    "6457763e34bb3035070f0c80a2f3b024"
    "f7dce2b08fc47227afa13492ac111f10"
)

EXPECTED_STEP6_BUNDLE_SHA256 = (
    "fc0f67814b045bd8ee2d1d1772043df"
    "0032eef93f3d0e38dbd194f698c6cb04d"
)

EXPECTED_ATTACK_CALIBRATION_MANIFEST_SHA256 = (
    "e6e0f33694a5288e0e8f32091cfa23a"
    "452c707404d99ff4ec27d05e18c10e26c"
)

EXPECTED_MODEL_REVISION = (
    "12040accade4e8a0f71eabdb258fecc2e7e948be"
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

EXPECTED_CALIBRATION_RECORDS = 10_000
EXPECTED_MEMBERSHIP_COUNTS = {0: 5_000, 1: 5_000}
EXPECTED_CLASS_COUNTS_PER_MEMBERSHIP = {0: 2_211, 1: 2_789}
EXPECTED_BATCH_SIZE = 16
EXPECTED_MAX_LENGTH = 128
EXPECTED_SEED = 42
SELECTED_GPU_IDS = [0, 1]
PRIMARY_DEVICE = torch.device("cuda:0")


class EncodedDataset(Dataset):
    def __init__(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        record_ids: Sequence[str],
        text_hashes: Sequence[str],
    ) -> None:
        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels
        self.record_ids = list(record_ids)
        self.text_hashes = list(text_hashes)

        lengths = {
            len(self.input_ids),
            len(self.attention_mask),
            len(self.labels),
            len(self.record_ids),
            len(self.text_hashes),
        }

        if len(lengths) != 1:
            raise ValueError(
                "Encoded dataset fields have inconsistent lengths."
            )

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(
        self,
        index: int,
    ) -> dict[str, Any]:
        return {
            "input_ids": self.input_ids[index],
            "attention_mask": self.attention_mask[index],
            "labels": self.labels[index],
            "record_id": self.record_ids[index],
            "text_sha256": self.text_hashes[index],
        }


class ModelWithDeviceMarkers(nn.Module):
    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            return_dict=True,
        )

        device_index = input_ids.device.index

        if device_index is None:
            raise RuntimeError(
                "A DataParallel replica evaluated on a non-CUDA device."
            )

        markers = torch.full(
            (input_ids.shape[0],),
            int(device_index),
            dtype=torch.int64,
            device=input_ids.device,
        )

        return outputs.logits, markers


def utc_now_iso() -> str:
    return datetime.now(
        timezone.utc
    ).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(
        path.read_text(
            encoding="utf-8"
        )
    )

    if not isinstance(value, dict):
        raise TypeError(
            f"Expected a JSON object in {path}."
        )

    return value


def atomic_write_json(
    path: Path,
    payload: Mapping[str, Any],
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
            dict(payload),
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


def set_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def validate_cuda() -> dict[str, Any]:
    visible_devices = os.environ.get(
        "CUDA_VISIBLE_DEVICES",
        "",
    ).replace(" ", "")

    if visible_devices != "0,1":
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must be exactly 0,1."
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if torch.cuda.device_count() != 2:
        raise RuntimeError(
            "Exactly two visible logical CUDA devices are required."
        )

    torch.cuda.set_device(
        PRIMARY_DEVICE
    )

    devices = []

    for index in SELECTED_GPU_IDS:
        properties = torch.cuda.get_device_properties(
            index
        )

        devices.append(
            {
                "logical_device_index": index,
                "name": torch.cuda.get_device_name(
                    index
                ),
                "total_memory_bytes": int(
                    properties.total_memory
                ),
            }
        )

    return {
        "cuda_available": True,
        "cuda_runtime": torch.version.cuda,
        "cuda_visible_devices": visible_devices,
        "device_count": torch.cuda.device_count(),
        "devices": devices,
    }


def collate_batch(
    items: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    return {
        "input_ids": torch.stack(
            [
                item["input_ids"]
                for item in items
            ]
        ),
        "attention_mask": torch.stack(
            [
                item["attention_mask"]
                for item in items
            ]
        ),
        "labels": torch.stack(
            [
                item["labels"]
                for item in items
            ]
        ),
        "record_id": [
            str(item["record_id"])
            for item in items
        ],
        "text_sha256": [
            str(item["text_sha256"])
            for item in items
        ],
    }


def tokenize_frame(
    frame: pd.DataFrame,
    tokenizer: Any,
) -> EncodedDataset:
    encoded = tokenizer(
        frame["sentence"].astype(
            str
        ).tolist(),
        padding="max_length",
        truncation=True,
        max_length=EXPECTED_MAX_LENGTH,
        return_tensors="pt",
    )

    return EncodedDataset(
        input_ids=encoded[
            "input_ids"
        ].to(
            dtype=torch.long
        ),
        attention_mask=encoded[
            "attention_mask"
        ].to(
            dtype=torch.long
        ),
        labels=torch.tensor(
            frame["label"].to_numpy(
                dtype=np.int64
            ),
            dtype=torch.long,
        ),
        record_ids=frame[
            "record_id"
        ].astype(
            str
        ).tolist(),
        text_hashes=frame[
            "text_sha256"
        ].astype(
            str
        ).tolist(),
    )


def make_loader(
    dataset: Dataset,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=EXPECTED_BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_batch,
    )


@torch.inference_mode()
def infer_probabilities(
    model: nn.Module,
    loader: DataLoader,
) -> tuple[
    np.ndarray,
    np.ndarray,
    list[str],
    list[str],
    list[int],
    float,
]:
    model.eval()

    all_probabilities: list[list[float]] = []
    all_model_losses: list[float] = []
    all_record_ids: list[str] = []
    all_text_hashes: list[str] = []
    all_markers: list[int] = []

    started = time.perf_counter()

    for cpu_batch in loader:
        input_ids = cpu_batch[
            "input_ids"
        ].to(
            PRIMARY_DEVICE,
            non_blocking=True,
        )

        attention_mask = cpu_batch[
            "attention_mask"
        ].to(
            PRIMARY_DEVICE,
            non_blocking=True,
        )

        labels = cpu_batch[
            "labels"
        ].to(
            PRIMARY_DEVICE,
            non_blocking=True,
        )

        with torch.amp.autocast(
            device_type="cuda",
            dtype=torch.float16,
            enabled=True,
        ):
            logits, markers = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )

        model_losses = F.cross_entropy(
            logits.float(),
            labels,
            reduction="none",
        )

        probabilities = torch.softmax(
            logits.float(),
            dim=-1,
        )

        all_probabilities.extend(
            probabilities.detach().cpu().tolist()
        )

        all_model_losses.extend(
            model_losses.detach().cpu().tolist()
        )

        all_record_ids.extend(
            cpu_batch["record_id"]
        )

        all_text_hashes.extend(
            cpu_batch["text_sha256"]
        )

        all_markers.extend(
            markers.detach().cpu().tolist()
        )

    for device_index in SELECTED_GPU_IDS:
        torch.cuda.synchronize(
            device_index
        )

    elapsed_seconds = (
        time.perf_counter()
        - started
    )

    return (
        np.asarray(
            all_probabilities,
            dtype=np.float64,
        ),
        np.asarray(
            all_model_losses,
            dtype=np.float64,
        ),
        all_record_ids,
        all_text_hashes,
        all_markers,
        float(elapsed_seconds),
    )


def write_manifest(
    output_directory: Path,
) -> dict[str, Any]:
    files = []

    for path in sorted(
        output_directory.rglob("*")
    ):
        if (
            not path.is_file()
            or path.name.endswith(".tmp")
            or path.name
            == "artifact_manifest.json"
        ):
            continue

        files.append(
            {
                "relative_path": str(
                    path.relative_to(
                        output_directory
                    )
                ),
                "size_bytes": int(
                    path.stat().st_size
                ),
                "sha256": sha256_file(
                    path
                ),
            }
        )

    digest = hashlib.sha256()

    for record in files:
        digest.update(
            record[
                "relative_path"
            ].encode(
                "utf-8"
            )
        )

        digest.update(b"\0")

        digest.update(
            record[
                "sha256"
            ].encode(
                "ascii"
            )
        )

        digest.update(b"\n")

    manifest = {
        "created_utc": utc_now_iso(),
        "artifact_count": len(files),
        "bundle_sha256": digest.hexdigest(),
        "files": files,
    }

    atomic_write_json(
        output_directory
        / "artifact_manifest.json",
        manifest,
    )

    return manifest


def main() -> int:
    cars_root = SCRIPT_PATH.parents[1]

    results_root = (
        cars_root
        / "results"
        / "sst2_distilbert"
    )

    corrected_split_directory = (
        cars_root
        / "data_splits"
        / "sst2_corrected_seed42"
    )

    calibration_manifest_path = (
        corrected_split_directory
        / "sst2_attack_calibration_manifest.csv"
    )

    split_metadata_path = (
        corrected_split_directory
        / "sst2_split_checksum_metadata.json"
    )

    split_checksum_inventory_path = (
        corrected_split_directory
        / "sst2_split_file_checksums.csv"
    )

    comparison_directory = (
        results_root
        / "model_validation_comparison"
    )

    frozen_plan_path = (
        comparison_directory
        / "sst2_distilbert_frozen_evaluation_plan_seed42.json"
    )

    step5_manifest_path = (
        comparison_directory
        / "sst2_distilbert_step5_manifest.json"
    )

    step6_output_directory = (
        results_root
        / "final_utility_seed42"
    )

    step6_manifest_path = (
        step6_output_directory
        / "artifact_manifest.json"
    )

    step6_evaluation_record_path = (
        step6_output_directory
        / "sst2_distilbert_final_utility_evaluation_record.json"
    )

    runs_directory = (
        results_root
        / "runs"
    )

    output_directory = (
        results_root
        / "attack_calibration_seed42"
    )

    attack_scores_module_path = (
        SRC_DIRECTORY
        / "attack_scores.py"
    )

    if output_directory.exists():
        raise FileExistsError(
            f"Output already exists: {output_directory}"
        )

    output_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    status_path = (
        output_directory
        / "evaluation_status.json"
    )

    initial_status = {
        "status": "running",
        "created_utc": utc_now_iso(),
        "evaluation": (
            "sst2_distilbert_attack_calibration_score_generation"
        ),
        "evaluator_script_path": str(
            SCRIPT_PATH
        ),
        "evaluator_script_sha256": sha256_file(
            SCRIPT_PATH
        ),
        "attack_scores_module_path": str(
            attack_scores_module_path
        ),
        "attack_scores_module_sha256": sha256_file(
            attack_scores_module_path
        ),
        "final_utility_test_accessed_in_step7": False,
        "attack_calibration_manifest_accessed": True,
        "attack_test_manifest_accessed": False,
        "thresholds_selected": False,
    }

    atomic_write_json(
        status_path,
        initial_status,
    )

    try:
        frozen_plan = read_json(
            frozen_plan_path
        )

        step5_manifest = read_json(
            step5_manifest_path
        )

        step6_manifest = read_json(
            step6_manifest_path
        )

        step6_evaluation_record = read_json(
            step6_evaluation_record_path
        )

        split_metadata = read_json(
            split_metadata_path
        )

        split_checksum_inventory = pd.read_csv(
            split_checksum_inventory_path
        )

        if frozen_plan.get(
            "status"
        ) != "frozen":
            raise RuntimeError(
                "The evaluation plan is not frozen."
            )

        if frozen_plan[
            "evaluation_decision"
        ][
            "all_three_proceed_to_privacy_evaluation"
        ] is not True:
            raise RuntimeError(
                "All three models were not authorized for privacy evaluation."
            )

        if step5_manifest.get(
            "bundle_sha256"
        ) != EXPECTED_STEP5_BUNDLE_SHA256:
            raise RuntimeError(
                "The Step 5 bundle SHA-256 does not match."
            )

        if step6_manifest.get(
            "bundle_sha256"
        ) != EXPECTED_STEP6_BUNDLE_SHA256:
            raise RuntimeError(
                "The Step 6 bundle SHA-256 does not match."
            )

        if step6_evaluation_record[
            "post_evaluation_rule"
        ][
            "model_configurations_are_frozen"
        ] is not True:
            raise RuntimeError(
                "The model configurations are not frozen."
            )

        if split_metadata.get(
            "bundle_sha256"
        ) != EXPECTED_SPLIT_BUNDLE_SHA256:
            raise RuntimeError(
                "The corrected split bundle does not match."
            )

        calibration_inventory_rows = (
            split_checksum_inventory.loc[
                split_checksum_inventory[
                    "artifact_name"
                ]
                == "attack_calibration_manifest"
            ]
        )

        if len(calibration_inventory_rows) != 1:
            raise RuntimeError(
                "The split inventory does not contain exactly one "
                "attack-calibration manifest record."
            )

        inventory_calibration_sha256 = str(
            calibration_inventory_rows.iloc[0][
                "sha256"
            ]
        )

        actual_calibration_sha256 = sha256_file(
            calibration_manifest_path
        )

        if (
            inventory_calibration_sha256
            != EXPECTED_ATTACK_CALIBRATION_MANIFEST_SHA256
            or actual_calibration_sha256
            != EXPECTED_ATTACK_CALIBRATION_MANIFEST_SHA256
        ):
            raise RuntimeError(
                "The attack-calibration manifest SHA-256 does not match."
            )

        calibration_manifest = pd.read_csv(
            calibration_manifest_path,
            keep_default_na=False,
        )

        required_columns = [
            "record_id",
            "source_split",
            "original_idx",
            "label",
            "sentence",
            "normalized_text",
            "text_sha256",
            "group_size",
            "assigned_partition",
            "attack_stage",
            "attack_role",
            "membership_label",
        ]

        missing_columns = sorted(
            set(required_columns).difference(
                calibration_manifest.columns
            )
        )

        if missing_columns:
            raise ValueError(
                "The attack-calibration manifest is missing columns: "
                + ", ".join(missing_columns)
            )

        calibration_manifest = calibration_manifest.loc[
            :,
            required_columns,
        ].copy()

        calibration_manifest[
            "record_id"
        ] = calibration_manifest[
            "record_id"
        ].astype(str)

        calibration_manifest[
            "sentence"
        ] = calibration_manifest[
            "sentence"
        ].astype(str)

        calibration_manifest[
            "text_sha256"
        ] = calibration_manifest[
            "text_sha256"
        ].astype(str)

        calibration_manifest[
            "label"
        ] = pd.to_numeric(
            calibration_manifest[
                "label"
            ],
            errors="raise",
        ).astype(np.int64)

        calibration_manifest[
            "membership_label"
        ] = pd.to_numeric(
            calibration_manifest[
                "membership_label"
            ],
            errors="raise",
        ).astype(np.int64)

        if len(
            calibration_manifest
        ) != EXPECTED_CALIBRATION_RECORDS:
            raise RuntimeError(
                "Unexpected attack-calibration record count."
            )

        if not calibration_manifest[
            "record_id"
        ].is_unique:
            raise RuntimeError(
                "Attack-calibration record IDs are not unique."
            )

        membership_counts = (
            calibration_manifest[
                "membership_label"
            ]
            .value_counts()
            .reindex(
                [0, 1],
                fill_value=0,
            )
            .to_dict()
        )

        if membership_counts != EXPECTED_MEMBERSHIP_COUNTS:
            raise RuntimeError(
                "Attack-calibration membership counts do not match."
            )

        class_match = pd.crosstab(
            calibration_manifest[
                "membership_label"
            ],
            calibration_manifest[
                "label"
            ],
        ).reindex(
            index=[0, 1],
            columns=[0, 1],
            fill_value=0,
        )

        expected_class_row = pd.Series(
            EXPECTED_CLASS_COUNTS_PER_MEMBERSHIP,
            dtype=np.int64,
        )

        if not (
            class_match.loc[0].equals(
                expected_class_row
            )
            and class_match.loc[1].equals(
                expected_class_row
            )
        ):
            raise RuntimeError(
                "Attack-calibration classes are not matched as expected."
            )

        if set(
            calibration_manifest[
                "attack_stage"
            ].unique()
        ) != {"calibration"}:
            raise RuntimeError(
                "Unexpected attack-stage values."
            )

        role_by_membership = (
            calibration_manifest[
                [
                    "membership_label",
                    "attack_role",
                ]
            ]
            .drop_duplicates()
            .sort_values(
                "membership_label"
            )
        )

        expected_role_pairs = {
            (0, "nonmember"),
            (1, "member"),
        }

        actual_role_pairs = {
            (
                int(row.membership_label),
                str(row.attack_role),
            )
            for row in role_by_membership.itertuples(
                index=False
            )
        }

        if actual_role_pairs != expected_role_pairs:
            raise RuntimeError(
                "Attack roles do not match membership labels."
            )

        cuda_info = validate_cuda()

        set_reproducibility(
            EXPECTED_SEED
        )

        run_ids = frozen_plan[
            "frozen_run_ids"
        ]

        expected_run_ids = [
            "sst2_distilbert_e1_fp16_seed42",
            "sst2_distilbert_e2_fp16_seed42",
            "sst2_distilbert_e3_fp16_seed42",
        ]

        if run_ids != expected_run_ids:
            raise RuntimeError(
                "Unexpected frozen run IDs."
            )

        summary_rows = []
        reference_parts = []
        score_output_paths = {}
        reference_output_paths = {}

        for epochs, run_id in enumerate(
            run_ids,
            start=1,
        ):
            run_directory = (
                runs_directory
                / run_id
            )

            run_status_path = (
                run_directory
                / "run_status.json"
            )

            run_manifest_path = (
                run_directory
                / "artifact_manifest.json"
            )

            final_model_directory = (
                run_directory
                / "final_model"
            )

            model_file_path = (
                final_model_directory
                / "model.safetensors"
            )

            for required_path in [
                run_status_path,
                run_manifest_path,
                final_model_directory,
                model_file_path,
            ]:
                if not required_path.exists():
                    raise FileNotFoundError(
                        f"Missing source artifact: {required_path}"
                    )

            run_status = read_json(
                run_status_path
            )

            run_manifest = read_json(
                run_manifest_path
            )

            if run_status.get(
                "status"
            ) != "passed":
                raise RuntimeError(
                    f"Source run did not pass: {run_id}"
                )

            if int(
                run_status.get(
                    "epochs",
                    -1,
                )
            ) != epochs:
                raise RuntimeError(
                    f"Epoch mismatch for {run_id}"
                )

            if run_manifest.get(
                "bundle_sha256"
            ) != EXPECTED_RUN_BUNDLES[
                epochs
            ]:
                raise RuntimeError(
                    f"Source bundle mismatch for {run_id}"
                )

            if run_status[
                "model"
            ][
                "resolved_commit_hash"
            ] != EXPECTED_MODEL_REVISION:
                raise RuntimeError(
                    f"Model revision mismatch for {run_id}"
                )

            manifest_model_record = next(
                (
                    record
                    for record in run_manifest[
                        "files"
                    ]
                    if record[
                        "relative_path"
                    ].replace(
                        "/",
                        "\\",
                    )
                    == "final_model\\model.safetensors"
                ),
                None,
            )

            if manifest_model_record is None:
                raise RuntimeError(
                    f"Final-model hash is absent for {run_id}"
                )

            actual_model_sha256 = sha256_file(
                model_file_path
            )

            if actual_model_sha256 != (
                manifest_model_record[
                    "sha256"
                ]
            ):
                raise RuntimeError(
                    f"Final model changed for {run_id}"
                )

            print(
                f"Generating attack-calibration scores for {run_id} "
                f"on {len(calibration_manifest)} records.",
                flush=True,
            )

            tokenizer = AutoTokenizer.from_pretrained(
                final_model_directory,
                use_fast=True,
                local_files_only=True,
                trust_remote_code=False,
            )

            base_model = (
                AutoModelForSequenceClassification.from_pretrained(
                    final_model_directory,
                    local_files_only=True,
                    use_safetensors=True,
                    trust_remote_code=False,
                )
            )

            if int(
                base_model.config.num_labels
            ) != 2:
                raise RuntimeError(
                    f"Unexpected label count for {run_id}"
                )

            wrapped_model = ModelWithDeviceMarkers(
                base_model
            )

            wrapped_model.to(
                PRIMARY_DEVICE
            )

            model = nn.DataParallel(
                wrapped_model,
                device_ids=SELECTED_GPU_IDS,
                output_device=0,
                dim=0,
            )

            dataset = tokenize_frame(
                calibration_manifest,
                tokenizer,
            )

            loader = make_loader(
                dataset
            )

            (
                probabilities,
                model_losses,
                output_record_ids,
                output_text_hashes,
                markers,
                elapsed_seconds,
            ) = infer_probabilities(
                model=model,
                loader=loader,
            )

            if output_record_ids != calibration_manifest[
                "record_id"
            ].tolist():
                raise RuntimeError(
                    f"Record order changed for {run_id}"
                )

            if output_text_hashes != calibration_manifest[
                "text_sha256"
            ].tolist():
                raise RuntimeError(
                    f"Text hashes changed for {run_id}"
                )

            marker_counts = {
                str(index): int(
                    markers.count(index)
                )
                for index in SELECTED_GPU_IDS
            }

            if marker_counts != {
                "0": 5_000,
                "1": 5_000,
            }:
                raise RuntimeError(
                    f"Unexpected GPU marker counts for {run_id}: "
                    f"{marker_counts}"
                )

            base_scores = build_base_attack_score_frame(
                probabilities=probabilities,
                true_labels=calibration_manifest[
                    "label"
                ].to_numpy(
                    dtype=np.int64
                ),
            )

            helper_losses = base_scores[
                "per_example_loss"
            ].to_numpy(
                dtype=np.float64
            )

            if not np.allclose(
                helper_losses,
                model_losses,
                atol=1e-6,
                rtol=1e-6,
            ):
                maximum_difference = float(
                    np.max(
                        np.abs(
                            helper_losses
                            - model_losses
                        )
                    )
                )

                raise RuntimeError(
                    f"Loss implementations differ for {run_id}; "
                    f"max_abs_difference={maximum_difference}"
                )

            base_scores = base_scores.drop(
                columns=["true_label"]
            )

            output = pd.concat(
                [
                    calibration_manifest.reset_index(
                        drop=True
                    ),
                    base_scores.reset_index(
                        drop=True
                    ),
                ],
                axis=1,
            )

            output[
                "model_per_example_loss"
            ] = model_losses

            class_reference = (
                fit_class_conditional_loss_reference(
                    losses=output[
                        "per_example_loss"
                    ],
                    true_labels=output[
                        "label"
                    ],
                    membership_labels=output[
                        "membership_label"
                    ],
                    reference_membership_label=0,
                )
            )

            expected_reference_counts = {
                0: 2_211,
                1: 2_789,
            }

            actual_reference_counts = {
                int(row["class_label"]): int(
                    row["reference_count"]
                )
                for _, row in class_reference.iterrows()
            }

            if actual_reference_counts != expected_reference_counts:
                raise RuntimeError(
                    f"Unexpected reference counts for {run_id}"
                )

            output[
                "score_class_conditional_loss"
            ] = class_conditional_loss_scores(
                losses=output[
                    "per_example_loss"
                ],
                true_labels=output[
                    "label"
                ],
                reference_table=class_reference,
            )

            output["run_id"] = run_id
            output["epochs"] = epochs
            output["model_family"] = "DistilBERT"
            output["model_seed"] = EXPECTED_SEED
            output["evaluation_stage"] = "attack_calibration"

            class_reference["run_id"] = run_id
            class_reference["epochs"] = epochs
            class_reference["model_family"] = "DistilBERT"
            class_reference["model_seed"] = EXPECTED_SEED
            class_reference[
                "reference_source"
            ] = "attack_calibration_nonmembers_only"

            score_columns = [
                "prob_class_0",
                "prob_class_1",
                "true_label_probability",
                "per_example_loss",
                "model_per_example_loss",
                "score_loss",
                "score_max_confidence",
                "prediction_entropy",
                "score_negative_entropy",
                "score_class_conditional_loss",
            ]

            if not np.isfinite(
                output[
                    score_columns
                ].to_numpy(
                    dtype=np.float64
                )
            ).all():
                raise RuntimeError(
                    f"Non-finite scores for {run_id}"
                )

            probability_sums = output[
                [
                    "prob_class_0",
                    "prob_class_1",
                ]
            ].sum(
                axis=1
            ).to_numpy(
                dtype=np.float64
            )

            if not np.allclose(
                probability_sums,
                1.0,
                atol=1e-6,
                rtol=0.0,
            ):
                raise RuntimeError(
                    f"Probability rows do not sum to one for {run_id}"
                )

            if not np.allclose(
                output[
                    "score_loss"
                ].to_numpy(
                    dtype=np.float64
                ),
                -output[
                    "per_example_loss"
                ].to_numpy(
                    dtype=np.float64
                ),
                atol=1e-12,
                rtol=0.0,
            ):
                raise RuntimeError(
                    f"Negative-loss scores are invalid for {run_id}"
                )

            if not np.allclose(
                output[
                    "score_negative_entropy"
                ].to_numpy(
                    dtype=np.float64
                ),
                -output[
                    "prediction_entropy"
                ].to_numpy(
                    dtype=np.float64
                ),
                atol=1e-12,
                rtol=0.0,
            ):
                raise RuntimeError(
                    f"Negative-entropy scores are invalid for {run_id}"
                )

            predicted_from_probabilities = np.argmax(
                output[
                    [
                        "prob_class_0",
                        "prob_class_1",
                    ]
                ].to_numpy(
                    dtype=np.float64
                ),
                axis=1,
            )

            if not np.array_equal(
                predicted_from_probabilities,
                output[
                    "predicted_label"
                ].to_numpy(
                    dtype=np.int64
                ),
            ):
                raise RuntimeError(
                    f"Predicted labels are invalid for {run_id}"
                )

            score_output_path = (
                output_directory
                / f"{run_id}_attack_calibration_scores.csv"
            )

            reference_output_path = (
                output_directory
                / f"{run_id}_class_conditional_reference.csv"
            )

            atomic_write_csv(
                score_output_path,
                output,
            )

            atomic_write_csv(
                reference_output_path,
                class_reference,
            )

            labels = output[
                "label"
            ].to_numpy(
                dtype=np.int64
            )

            predictions = output[
                "predicted_label"
            ].to_numpy(
                dtype=np.int64
            )

            member_mask = output[
                "membership_label"
            ].to_numpy(
                dtype=np.int64
            ) == 1

            nonmember_mask = ~member_mask

            summary_rows.append(
                {
                    "run_id": run_id,
                    "epochs": epochs,
                    "record_count": len(output),
                    "member_count": int(
                        member_mask.sum()
                    ),
                    "nonmember_count": int(
                        nonmember_mask.sum()
                    ),
                    "calibration_accuracy": float(
                        accuracy_score(
                            labels,
                            predictions,
                        )
                    ),
                    "calibration_macro_f1": float(
                        f1_score(
                            labels,
                            predictions,
                            labels=[0, 1],
                            average="macro",
                            zero_division=0,
                        )
                    ),
                    "overall_mean_loss": float(
                        output[
                            "per_example_loss"
                        ].mean()
                    ),
                    "member_mean_loss": float(
                        output.loc[
                            member_mask,
                            "per_example_loss",
                        ].mean()
                    ),
                    "nonmember_mean_loss": float(
                        output.loc[
                            nonmember_mask,
                            "per_example_loss",
                        ].mean()
                    ),
                    "nonmember_minus_member_mean_loss": float(
                        output.loc[
                            nonmember_mask,
                            "per_example_loss",
                        ].mean()
                        - output.loc[
                            member_mask,
                            "per_example_loss",
                        ].mean()
                    ),
                    "device_marker_counts": marker_counts,
                    "both_gpus_used": set(
                        markers
                    ) == {0, 1},
                    "elapsed_seconds": elapsed_seconds,
                    "source_run_bundle_sha256": (
                        run_manifest[
                            "bundle_sha256"
                        ]
                    ),
                    "final_model_sha256": actual_model_sha256,
                    "score_output_path": str(
                        score_output_path
                    ),
                    "class_reference_path": str(
                        reference_output_path
                    ),
                }
            )

            reference_parts.append(
                class_reference
            )

            score_output_paths[
                run_id
            ] = str(
                score_output_path
            )

            reference_output_paths[
                run_id
            ] = str(
                reference_output_path
            )

            print(
                f"{run_id}: records={len(output)}, "
                f"accuracy={summary_rows[-1]['calibration_accuracy']:.6f}, "
                f"macro_f1={summary_rows[-1]['calibration_macro_f1']:.6f}, "
                f"member_mean_loss={summary_rows[-1]['member_mean_loss']:.6f}, "
                f"nonmember_mean_loss={summary_rows[-1]['nonmember_mean_loss']:.6f}, "
                f"markers={marker_counts}",
                flush=True,
            )

            del model
            del wrapped_model
            del base_model
            del tokenizer
            del dataset
            del loader

            torch.cuda.empty_cache()

        summary_frame = pd.DataFrame(
            summary_rows
        ).sort_values(
            "epochs"
        ).reset_index(
            drop=True
        )

        combined_reference_frame = pd.concat(
            reference_parts,
            ignore_index=True,
        ).sort_values(
            [
                "epochs",
                "class_label",
            ]
        ).reset_index(
            drop=True
        )

        summary_path = (
            output_directory
            / "sst2_distilbert_attack_calibration_summary_seed42.csv"
        )

        combined_reference_path = (
            output_directory
            / "sst2_distilbert_class_conditional_references_seed42.csv"
        )

        atomic_write_csv(
            summary_path,
            summary_frame,
        )

        atomic_write_csv(
            combined_reference_path,
            combined_reference_frame,
        )

        evaluation_record = {
            "status": "passed",
            "created_utc": utc_now_iso(),
            "evaluation": (
                "sst2_distilbert_attack_calibration_score_generation"
            ),
            "frozen_plan_path": str(
                frozen_plan_path
            ),
            "frozen_plan_sha256": sha256_file(
                frozen_plan_path
            ),
            "step5_manifest_path": str(
                step5_manifest_path
            ),
            "step5_bundle_sha256": (
                step5_manifest[
                    "bundle_sha256"
                ]
            ),
            "step6_manifest_path": str(
                step6_manifest_path
            ),
            "step6_bundle_sha256": (
                step6_manifest[
                    "bundle_sha256"
                ]
            ),
            "attack_calibration_manifest": {
                "path": str(
                    calibration_manifest_path
                ),
                "sha256": actual_calibration_sha256,
                "record_count": int(
                    len(calibration_manifest)
                ),
                "record_ids_unique": bool(
                    calibration_manifest[
                        "record_id"
                    ].is_unique
                ),
                "membership_counts": {
                    str(key): int(value)
                    for key, value
                    in membership_counts.items()
                },
                "class_counts_by_membership": {
                    str(membership_label): {
                        str(class_label): int(
                            class_match.loc[
                                membership_label,
                                class_label,
                            ]
                        )
                        for class_label in [0, 1]
                    }
                    for membership_label in [0, 1]
                },
            },
            "fixed_evaluation_configuration": {
                "precision": "fp16",
                "global_eval_batch_size": EXPECTED_BATCH_SIZE,
                "maximum_sequence_length": EXPECTED_MAX_LENGTH,
                "training_strategy": (
                    "Single-process two-GPU torch.nn.DataParallel"
                ),
                "selected_gpu_ids": SELECTED_GPU_IDS,
                "seed": EXPECTED_SEED,
            },
            "score_definitions": {
                "higher_score_is_more_member_like": True,
                "global_loss": "score_loss = -per_example_loss",
                "maximum_confidence": (
                    "score_max_confidence = max predicted class probability"
                ),
                "class_conditional_loss": (
                    "standardized loss relative to calibration "
                    "nonmembers from the same true class"
                ),
                "class_conditional_reference_membership_label": 0,
            },
            "threshold_policy": {
                "thresholds_selected_in_step7": False,
                "attack_metrics_computed_in_step7": False,
                "attack_test_records_used": False,
                "future_thresholds_must_be_selected_on_calibration_only": True,
                "future_thresholds_must_transfer_unchanged_to_attack_test": True,
            },
            "cuda": cuda_info,
            "runs": summary_rows,
            "score_output_paths": score_output_paths,
            "class_reference_output_paths": (
                reference_output_paths
            ),
            "summary_path": str(
                summary_path
            ),
            "combined_reference_path": str(
                combined_reference_path
            ),
            "attack_scores_module": {
                "path": str(
                    attack_scores_module_path
                ),
                "sha256": sha256_file(
                    attack_scores_module_path
                ),
            },
            "protected_data_access_in_step7": {
                "final_utility_test_accessed": False,
                "attack_calibration_manifest_accessed": True,
                "attack_test_manifest_accessed": False,
            },
            "post_step7_rule": {
                "model_configurations_are_frozen": True,
                "configuration_changes_prohibited": True,
                "attack_test_remains_untouched": True,
                "final_privacy_utility_selection_deferred": True,
            },
        }

        evaluation_record_path = (
            output_directory
            / "sst2_distilbert_attack_calibration_evaluation_record.json"
        )

        atomic_write_json(
            evaluation_record_path,
            evaluation_record,
        )

        completed_status = {
            **initial_status,
            "status": "passed",
            "completed_utc": utc_now_iso(),
            "frozen_run_ids": run_ids,
            "attack_calibration_record_count": int(
                len(calibration_manifest)
            ),
            "summary_path": str(
                summary_path
            ),
            "combined_reference_path": str(
                combined_reference_path
            ),
            "evaluation_record_path": str(
                evaluation_record_path
            ),
            "checks": {
                "all_three_models_evaluated": (
                    len(summary_rows) == 3
                ),
                "all_three_used_both_gpus": all(
                    bool(
                        row[
                            "both_gpus_used"
                        ]
                    )
                    for row in summary_rows
                ),
                "all_score_outputs_saved": all(
                    Path(path).exists()
                    for path in score_output_paths.values()
                ),
                "all_class_references_saved": all(
                    Path(path).exists()
                    for path in reference_output_paths.values()
                ),
                "thresholds_not_selected": True,
                "attack_test_manifest_not_accessed": True,
                "configurations_remain_frozen": True,
            },
        }

        atomic_write_json(
            status_path,
            completed_status,
        )

        manifest = write_manifest(
            output_directory
        )

        print(
            "ATTACK-CALIBRATION SCORE GENERATION STATUS: PASSED",
            flush=True,
        )

        print(
            "Artifact count:",
            manifest[
                "artifact_count"
            ],
            flush=True,
        )

        print(
            "Artifact bundle SHA-256:",
            manifest[
                "bundle_sha256"
            ],
            flush=True,
        )

        print(
            "Final utility test accessed in Step 7: False",
            flush=True,
        )

        print(
            "Attack-calibration manifest accessed: True",
            flush=True,
        )

        print(
            "Attack-test manifest accessed: False",
            flush=True,
        )

        print(
            "Attack thresholds selected: False",
            flush=True,
        )

        return 0

    except Exception as error:
        failure_status = {
            **initial_status,
            "status": "failed",
            "completed_utc": utc_now_iso(),
            "error_type": type(
                error
            ).__name__,
            "error_message": str(
                error
            ),
            "traceback": traceback.format_exc(),
        }

        atomic_write_json(
            status_path,
            failure_status,
        )

        raise


if __name__ == "__main__":
    raise SystemExit(
        main()
    )
