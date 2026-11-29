from __future__ import annotations

import hashlib
import json
import math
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
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


EXPECTED_STEP5_BUNDLE_SHA256 = (
    "6457763e34bb3035070f0c80a2f3b024"
    "f7dce2b08fc47227afa13492ac111f10"
)

EXPECTED_MODEL_REVISION = (
    "12040accade4e8a0f71eabdb258fecc2e7e948be"
)

EXPECTED_FINAL_UTILITY_RECORDS = 872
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
            raise ValueError("Encoded dataset fields have inconsistent lengths.")

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, index: int) -> dict[str, Any]:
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
def evaluate_model(
    model: nn.Module,
    loader: DataLoader,
    run_id: str,
    epochs: int,
) -> tuple[dict[str, Any], pd.DataFrame]:
    model.eval()

    all_record_ids: list[str] = []
    all_text_hashes: list[str] = []
    all_labels: list[int] = []
    all_predictions: list[int] = []
    all_probabilities: list[list[float]] = []
    all_losses: list[float] = []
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

        losses = F.cross_entropy(
            logits.float(),
            labels,
            reduction="none",
        )

        probabilities = torch.softmax(
            logits.float(),
            dim=-1,
        )

        predictions = probabilities.argmax(
            dim=-1
        )

        all_record_ids.extend(
            cpu_batch[
                "record_id"
            ]
        )

        all_text_hashes.extend(
            cpu_batch[
                "text_sha256"
            ]
        )

        all_labels.extend(
            labels.detach().cpu().tolist()
        )

        all_predictions.extend(
            predictions.detach().cpu().tolist()
        )

        all_probabilities.extend(
            probabilities.detach().cpu().tolist()
        )

        all_losses.extend(
            losses.detach().cpu().tolist()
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

    labels_array = np.asarray(
        all_labels,
        dtype=np.int64,
    )

    predictions_array = np.asarray(
        all_predictions,
        dtype=np.int64,
    )

    losses_array = np.asarray(
        all_losses,
        dtype=np.float64,
    )

    tn, fp, fn, tp = confusion_matrix(
        labels_array,
        predictions_array,
        labels=[0, 1],
    ).ravel()

    marker_counts = {
        str(index): int(
            all_markers.count(index)
        )
        for index in SELECTED_GPU_IDS
    }

    metrics = {
        "run_id": run_id,
        "epochs": epochs,
        "record_count": len(
            all_labels
        ),
        "accuracy": float(
            accuracy_score(
                labels_array,
                predictions_array,
            )
        ),
        "macro_f1": float(
            f1_score(
                labels_array,
                predictions_array,
                labels=[0, 1],
                average="macro",
                zero_division=0,
            )
        ),
        "cross_entropy_loss": float(
            np.mean(
                losses_array
            )
        ),
        "true_negative": int(tn),
        "false_positive": int(fp),
        "false_negative": int(fn),
        "true_positive": int(tp),
        "device_marker_counts": marker_counts,
        "both_gpus_used": (
            set(all_markers)
            == {0, 1}
        ),
        "elapsed_seconds": float(
            elapsed_seconds
        ),
    }

    record_frame = pd.DataFrame(
        {
            "run_id": run_id,
            "epochs": epochs,
            "record_id": all_record_ids,
            "text_sha256": all_text_hashes,
            "label": all_labels,
            "prediction": all_predictions,
            "probability_0": [
                row[0]
                for row in all_probabilities
            ],
            "probability_1": [
                row[1]
                for row in all_probabilities
            ],
            "loss": all_losses,
        }
    )

    return metrics, record_frame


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
    script_path = Path(
        __file__
    ).resolve()

    cars_root = script_path.parents[1]

    results_root = (
        cars_root
        / "results"
        / "sst2_distilbert"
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

    final_utility_path = (
        cars_root
        / "data_splits"
        / "sst2_corrected_seed42"
        / "sst2_final_utility_test.csv"
    )

    runs_directory = (
        results_root
        / "runs"
    )

    output_directory = (
        results_root
        / "final_utility_seed42"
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
        "evaluation": "sst2_distilbert_final_utility",
        "evaluator_script_path": str(
            script_path
        ),
        "evaluator_script_sha256": sha256_file(
            script_path
        ),
        "final_utility_test_accessed": True,
        "attack_calibration_manifest_accessed": False,
        "attack_test_manifest_accessed": False,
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

        if frozen_plan.get(
            "status"
        ) != "frozen":
            raise RuntimeError(
                "The evaluation plan is not frozen."
            )

        if step5_manifest.get(
            "bundle_sha256"
        ) != EXPECTED_STEP5_BUNDLE_SHA256:
            raise RuntimeError(
                "The Step 5 bundle SHA-256 does not match."
            )

        run_ids = frozen_plan[
            "frozen_run_ids"
        ]

        if run_ids != [
            "sst2_distilbert_e1_fp16_seed42",
            "sst2_distilbert_e2_fp16_seed42",
            "sst2_distilbert_e3_fp16_seed42",
        ]:
            raise RuntimeError(
                "Unexpected frozen run IDs."
            )

        final_utility = pd.read_csv(
            final_utility_path,
            keep_default_na=False,
        )

        required_columns = {
            "record_id",
            "sentence",
            "label",
            "text_sha256",
            "assigned_partition",
        }

        missing_columns = sorted(
            required_columns.difference(
                final_utility.columns
            )
        )

        if missing_columns:
            raise ValueError(
                "Final utility test is missing columns: "
                + ", ".join(
                    missing_columns
                )
            )

        final_utility = final_utility.loc[
            :,
            [
                "record_id",
                "sentence",
                "label",
                "text_sha256",
                "assigned_partition",
            ],
        ].copy()

        final_utility[
            "record_id"
        ] = final_utility[
            "record_id"
        ].astype(str)

        final_utility[
            "sentence"
        ] = final_utility[
            "sentence"
        ].astype(str)

        final_utility[
            "text_sha256"
        ] = final_utility[
            "text_sha256"
        ].astype(str)

        final_utility[
            "label"
        ] = pd.to_numeric(
            final_utility[
                "label"
            ],
            errors="raise",
        ).astype(
            np.int64
        )

        if (
            len(final_utility)
            != EXPECTED_FINAL_UTILITY_RECORDS
        ):
            raise RuntimeError(
                "Unexpected final utility record count."
            )

        if not final_utility[
            "record_id"
        ].is_unique:
            raise RuntimeError(
                "Final utility record IDs are not unique."
            )

        if not set(
            final_utility[
                "label"
            ].unique()
        ).issubset(
            {0, 1}
        ):
            raise RuntimeError(
                "Final utility labels are not binary."
            )

        partition_values = sorted(
            final_utility[
                "assigned_partition"
            ].astype(
                str
            ).unique().tolist()
        )

        if len(
            partition_values
        ) != 1:
            raise RuntimeError(
                "Final utility records contain multiple partition labels."
            )

        cuda_info = validate_cuda()

        set_reproducibility(
            EXPECTED_SEED
        )

        source_run_bundles = (
            frozen_plan[
                "source_run_bundles"
            ]
        )

        summary_rows = []
        output_files = {}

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
            ) != source_run_bundles[
                str(epochs)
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
                    == (
                        "final_model\\"
                        "model.safetensors"
                    )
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
                f"Evaluating {run_id} on "
                f"{len(final_utility)} final-utility records.",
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
                final_utility,
                tokenizer,
            )

            loader = make_loader(
                dataset
            )

            metrics, record_frame = evaluate_model(
                model=model,
                loader=loader,
                run_id=run_id,
                epochs=epochs,
            )

            if not metrics[
                "both_gpus_used"
            ]:
                raise RuntimeError(
                    f"Both GPUs were not used for {run_id}"
                )

            record_output_path = (
                output_directory
                / (
                    f"{run_id}_"
                    "final_utility_record_outputs.csv"
                )
            )

            atomic_write_csv(
                record_output_path,
                record_frame,
            )

            summary_rows.append(
                {
                    **metrics,
                    "source_run_bundle_sha256": (
                        run_manifest[
                            "bundle_sha256"
                        ]
                    ),
                    "final_model_sha256": (
                        actual_model_sha256
                    ),
                    "record_output_path": str(
                        record_output_path
                    ),
                }
            )

            output_files[
                run_id
            ] = str(
                record_output_path
            )

            print(
                f"{run_id}: "
                f"accuracy={metrics['accuracy']:.6f}, "
                f"macro_f1={metrics['macro_f1']:.6f}, "
                f"loss={metrics['cross_entropy_loss']:.6f}, "
                f"markers={metrics['device_marker_counts']}",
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

        summary_path = (
            output_directory
            / "sst2_distilbert_final_utility_summary_seed42.csv"
        )

        atomic_write_csv(
            summary_path,
            summary_frame,
        )

        evaluation_record = {
            "status": "passed",
            "created_utc": utc_now_iso(),
            "evaluation": "sst2_distilbert_final_utility",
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
            "final_utility_test": {
                "path": str(
                    final_utility_path
                ),
                "sha256": sha256_file(
                    final_utility_path
                ),
                "record_count": int(
                    len(final_utility)
                ),
                "record_ids_unique": bool(
                    final_utility[
                        "record_id"
                    ].is_unique
                ),
                "class_counts": {
                    str(key): int(value)
                    for key, value
                    in final_utility[
                        "label"
                    ].value_counts(
                        sort=False
                    ).sort_index().to_dict().items()
                },
                "assigned_partition_values": (
                    partition_values
                ),
            },
            "fixed_evaluation_configuration": {
                "precision": "fp16",
                "global_eval_batch_size": (
                    EXPECTED_BATCH_SIZE
                ),
                "maximum_sequence_length": (
                    EXPECTED_MAX_LENGTH
                ),
                "training_strategy": (
                    "Single-process two-GPU "
                    "torch.nn.DataParallel"
                ),
                "selected_gpu_ids": (
                    SELECTED_GPU_IDS
                ),
                "seed": EXPECTED_SEED,
            },
            "cuda": cuda_info,
            "runs": summary_rows,
            "output_files": output_files,
            "summary_path": str(
                summary_path
            ),
            "protected_data_access": {
                "final_utility_test_accessed": True,
                "attack_calibration_manifest_accessed": False,
                "attack_test_manifest_accessed": False,
            },
            "post_evaluation_rule": {
                "model_configurations_are_frozen": True,
                "configuration_changes_prohibited": True,
                "final_privacy_utility_selection_deferred": True,
            },
        }

        evaluation_record_path = (
            output_directory
            / "sst2_distilbert_final_utility_evaluation_record.json"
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
            "final_utility_record_count": int(
                len(final_utility)
            ),
            "summary_path": str(
                summary_path
            ),
            "evaluation_record_path": str(
                evaluation_record_path
            ),
            "checks": {
                "all_three_models_evaluated": (
                    len(summary_rows)
                    == 3
                ),
                "all_three_used_both_gpus": all(
                    bool(
                        row[
                            "both_gpus_used"
                        ]
                    )
                    for row in summary_rows
                ),
                "final_utility_outputs_saved": all(
                    Path(path).exists()
                    for path
                    in output_files.values()
                ),
                "attack_manifests_not_accessed": True,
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
            "FINAL UTILITY EVALUATION STATUS: PASSED",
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
            "Final utility test accessed: True",
            flush=True,
        )

        print(
            "Attack-calibration manifest accessed: False",
            flush=True,
        )

        print(
            "Attack-test manifest accessed: False",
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
