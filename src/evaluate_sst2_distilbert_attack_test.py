from __future__ import annotations

"""
Held-out SST-2 DistilBERT membership-inference evaluation.

This script is intentionally inference-only. It does not retrain a model,
change a frozen configuration, or select an operating threshold on attack-test
records.

Protocol:
1. Verify the finalized corrected split bundle, frozen model runs, Step 7
   calibration-score bundle, and Step 8 threshold-freeze bundle.
2. Access the held-out attack-test manifest for the first time.
3. Generate attack-test scores for the frozen 1-, 2-, and 3-epoch DistilBERT
   models.
4. Reuse the Step 7 class-conditional calibration-nonmember references unchanged.
5. Transfer all 36 Step 8 operating thresholds unchanged.
6. Report threshold-free test ROC-AUC with a 2,000-iteration stratified
   bootstrap confidence interval.
7. Report ROC low-FPR diagnostics, top-risk precision, and metrics at every
   transferred calibration-selected threshold.
8. Save record-level outputs, summaries, provenance, validation status, and a
   SHA-256 artifact manifest.

Important:
- Higher score always means stronger evidence of membership.
- No operating threshold is selected or changed using attack-test records.
- Test ROC low-FPR diagnostics are evaluation summaries only; they are not
  retained or used as operating thresholds.
"""

import hashlib
import importlib.util
import json
import os
import random
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

# Process-level settings must be established before importing PyTorch.
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "42")

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer


# ---------------------------------------------------------------------------
# Frozen provenance constants.
# ---------------------------------------------------------------------------
EXPECTED_SPLIT_BUNDLE_SHA256 = (
    "6029ce64156fa13a010c3461db5db8e5"
    "affc5b2ea9380a4bfda34ee8163796a9"
)

EXPECTED_STEP7_BUNDLE_SHA256 = (
    "a611d5a9927a795d087d7f0c000f286"
    "a604c3538baa699c8dc5990f8e582e8e4"
)

EXPECTED_STEP8_BUNDLE_SHA256 = (
    "6d8bc1fa555e4bc6718817ac3d606652"
    "0879a43c96c298e8d4858dd300289fef"
)

EXPECTED_ATTACK_SCORES_MODULE_SHA256 = (
    "80ac5f551b828a9c950724fb6d1c6626"
    "1d25c6dc41dedf484c270021d232c854"
)

EXPECTED_ATTACK_METRICS_MODULE_SHA256 = (
    "f7374156b0d56b57b3b153c99b6d581"
    "e66fd52bd7fbb187f57f92cf2b18da023"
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

EXPECTED_RECORDS = 10_000
EXPECTED_MEMBERSHIP_COUNTS = {0: 5_000, 1: 5_000}
EXPECTED_CLASS_COUNTS_PER_MEMBERSHIP = {0: 2_211, 1: 2_789}

EXPECTED_BATCH_SIZE = 16
EXPECTED_MAX_LENGTH = 128
EXPECTED_SEED = 42
SELECTED_GPU_IDS = [0, 1]
PRIMARY_DEVICE = torch.device("cuda:0")

PRIMARY_ATTACKS = [
    "global_loss",
    "maximum_confidence",
    "class_conditional_loss",
]
DIAGNOSTIC_ATTACKS = ["negative_entropy"]

BOOTSTRAP_ITERATIONS = 2_000
BOOTSTRAP_CONFIDENCE_LEVEL = 0.95
BOOTSTRAP_SEED = 42

FPR_TARGETS = (0.01, 0.001)
TOP_RISK_FRACTIONS = (0.01, 0.05)


# ---------------------------------------------------------------------------
# Dataset/model wrappers.
# ---------------------------------------------------------------------------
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


# ---------------------------------------------------------------------------
# Generic utilities.
# ---------------------------------------------------------------------------
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def read_json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}.")
    return value


def atomic_write_json(
    path: Path,
    payload: Mapping[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(
        json.dumps(dict(payload), indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary_path, path)


def atomic_write_csv(
    path: Path,
    frame: pd.DataFrame,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary_path, index=False)
    os.replace(temporary_path, path)


def sha256_file(
    path: Path,
    chunk_size: int = 1024 * 1024,
) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        while chunk := input_file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def verify_manifest_files(
    directory: Path,
    manifest: dict[str, Any],
) -> dict[str, bool]:
    checks: dict[str, bool] = {}
    for record in manifest["files"]:
        artifact_path = directory / record["relative_path"]
        checks[record["relative_path"]] = (
            artifact_path.exists()
            and sha256_file(artifact_path) == record["sha256"]
        )
    return checks


def write_artifact_manifest(
    directory: Path,
) -> dict[str, Any]:
    files: list[dict[str, Any]] = []

    for path in sorted(directory.rglob("*")):
        if (
            not path.is_file()
            or path.name.endswith(".tmp")
            or path.name == "artifact_manifest.json"
        ):
            continue

        files.append(
            {
                "relative_path": str(path.relative_to(directory)),
                "size_bytes": int(path.stat().st_size),
                "sha256": sha256_file(path),
            }
        )

    digest = hashlib.sha256()
    for record in files:
        digest.update(record["relative_path"].encode("utf-8"))
        digest.update(b"\0")
        digest.update(record["sha256"].encode("ascii"))
        digest.update(b"\n")

    manifest = {
        "created_utc": utc_now_iso(),
        "artifact_count": len(files),
        "bundle_sha256": digest.hexdigest(),
        "files": files,
    }

    atomic_write_json(
        directory / "artifact_manifest.json",
        manifest,
    )
    return manifest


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

    torch.cuda.set_device(PRIMARY_DEVICE)

    devices = []
    for index in SELECTED_GPU_IDS:
        properties = torch.cuda.get_device_properties(index)
        devices.append(
            {
                "logical_device_index": index,
                "name": torch.cuda.get_device_name(index),
                "total_memory_bytes": int(properties.total_memory),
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
            [item["input_ids"] for item in items]
        ),
        "attention_mask": torch.stack(
            [item["attention_mask"] for item in items]
        ),
        "labels": torch.stack(
            [item["labels"] for item in items]
        ),
        "record_id": [
            str(item["record_id"]) for item in items
        ],
        "text_sha256": [
            str(item["text_sha256"]) for item in items
        ],
    }


def tokenize_frame(
    frame: pd.DataFrame,
    tokenizer: Any,
) -> EncodedDataset:
    encoded = tokenizer(
        frame["sentence"].astype(str).tolist(),
        padding="max_length",
        truncation=True,
        max_length=EXPECTED_MAX_LENGTH,
        return_tensors="pt",
    )

    return EncodedDataset(
        input_ids=encoded["input_ids"].to(dtype=torch.long),
        attention_mask=encoded["attention_mask"].to(dtype=torch.long),
        labels=torch.tensor(
            frame["label"].to_numpy(dtype=np.int64),
            dtype=torch.long,
        ),
        record_ids=frame["record_id"].astype(str).tolist(),
        text_hashes=frame["text_sha256"].astype(str).tolist(),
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
        input_ids = cpu_batch["input_ids"].to(
            PRIMARY_DEVICE,
            non_blocking=True,
        )
        attention_mask = cpu_batch["attention_mask"].to(
            PRIMARY_DEVICE,
            non_blocking=True,
        )
        labels = cpu_batch["labels"].to(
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
        all_record_ids.extend(cpu_batch["record_id"])
        all_text_hashes.extend(cpu_batch["text_sha256"])
        all_markers.extend(
            markers.detach().cpu().tolist()
        )

    for device_index in SELECTED_GPU_IDS:
        torch.cuda.synchronize(device_index)

    elapsed_seconds = time.perf_counter() - started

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


def percentage_key(fraction: float) -> str:
    return (
        f"{100.0 * fraction:g}"
        .replace(".", "_")
        + "pct"
    )


# ---------------------------------------------------------------------------
# Main evaluation.
# ---------------------------------------------------------------------------
def main() -> int:
    script_path = Path(__file__).resolve()
    src_directory = script_path.parent
    cars_root = script_path.parents[1]

    results_root = (
        cars_root
        / "results"
        / "sst2_distilbert"
    )

    split_directory = (
        cars_root
        / "data_splits"
        / "sst2_corrected_seed42"
    )

    attack_test_manifest_path = (
        split_directory
        / "sst2_attack_test_manifest.csv"
    )

    split_metadata_path = (
        split_directory
        / "sst2_split_checksum_metadata.json"
    )

    split_inventory_path = (
        split_directory
        / "sst2_split_file_checksums.csv"
    )

    runs_directory = results_root / "runs"

    step7_directory = (
        results_root
        / "attack_calibration_seed42"
    )
    step7_manifest_path = (
        step7_directory
        / "artifact_manifest.json"
    )

    step8_directory = (
        results_root
        / "attack_calibration_analysis_seed42"
    )
    step8_status_path = (
        step8_directory
        / "evaluation_status.json"
    )
    step8_manifest_path = (
        step8_directory
        / "artifact_manifest.json"
    )
    step8_thresholds_path = (
        step8_directory
        / "sst2_distilbert_selected_attack_thresholds_seed42.csv"
    )
    step8_protocol_path = (
        step8_directory
        / "sst2_distilbert_attack_protocol_freeze_seed42.json"
    )

    attack_scores_path = (
        src_directory
        / "attack_scores.py"
    )
    attack_metrics_path = (
        src_directory
        / "attack_metrics.py"
    )

    output_directory = (
        results_root
        / "attack_test_seed42"
    )

    status_path = (
        output_directory
        / "evaluation_status.json"
    )
    metrics_path = (
        output_directory
        / "sst2_distilbert_attack_test_metrics_seed42.csv"
    )
    transferred_threshold_metrics_path = (
        output_directory
        / "sst2_distilbert_transferred_threshold_metrics_seed42.csv"
    )
    primary_summary_path = (
        output_directory
        / "sst2_distilbert_attack_test_primary_summary_seed42.csv"
    )
    evaluation_record_path = (
        output_directory
        / "sst2_distilbert_attack_test_evaluation_record.json"
    )

    required_paths = [
        attack_test_manifest_path,
        split_metadata_path,
        split_inventory_path,
        step7_manifest_path,
        step8_status_path,
        step8_manifest_path,
        step8_thresholds_path,
        step8_protocol_path,
        attack_scores_path,
        attack_metrics_path,
    ]

    missing_paths = [
        str(path)
        for path in required_paths
        if not path.exists()
    ]
    if missing_paths:
        raise FileNotFoundError(
            "Required held-out evaluation inputs are missing:\n"
            + "\n".join(missing_paths)
        )

    if output_directory.exists():
        raise FileExistsError(
            "The held-out attack-test output directory already exists:\n"
            f"{output_directory}\n\n"
            "Existing outputs are not overwritten."
        )

    # -----------------------------------------------------------------------
    # Preflight provenance validation before first attack-test access.
    # -----------------------------------------------------------------------
    split_metadata = read_json(split_metadata_path)
    if (
        split_metadata.get("bundle_sha256")
        != EXPECTED_SPLIT_BUNDLE_SHA256
    ):
        raise RuntimeError(
            "Corrected SST-2 split bundle SHA-256 does not match."
        )
    if split_metadata.get(
        "all_validation_checks_passed"
    ) is not True:
        raise RuntimeError(
            "Corrected SST-2 split validation did not pass."
        )

    split_inventory = pd.read_csv(
        split_inventory_path
    )

    test_inventory_rows = split_inventory.loc[
        split_inventory["artifact_name"]
        == "attack_test_manifest"
    ]

    if len(test_inventory_rows) != 1:
        raise RuntimeError(
            "Split checksum inventory must contain exactly one "
            "attack_test_manifest row."
        )

    expected_attack_test_sha256 = str(
        test_inventory_rows.iloc[0]["sha256"]
    )
    actual_attack_test_sha256 = sha256_file(
        attack_test_manifest_path
    )

    if (
        actual_attack_test_sha256
        != expected_attack_test_sha256
    ):
        raise RuntimeError(
            "The held-out attack-test manifest does not match the "
            "finalized split inventory."
        )

    step7_manifest = read_json(
        step7_manifest_path
    )
    if (
        step7_manifest.get("bundle_sha256")
        != EXPECTED_STEP7_BUNDLE_SHA256
    ):
        raise RuntimeError(
            "Step 7 calibration-score bundle SHA-256 does not match."
        )

    step7_hash_checks = verify_manifest_files(
        step7_directory,
        step7_manifest,
    )
    if not all(step7_hash_checks.values()):
        raise RuntimeError(
            "One or more Step 7 artifacts changed after finalization."
        )

    step8_status = read_json(
        step8_status_path
    )
    step8_manifest = read_json(
        step8_manifest_path
    )
    step8_protocol = read_json(
        step8_protocol_path
    )

    if step8_status.get("status") != "passed":
        raise RuntimeError(
            "Step 8 validation status is not passed."
        )

    if (
        step8_manifest.get("bundle_sha256")
        != EXPECTED_STEP8_BUNDLE_SHA256
    ):
        raise RuntimeError(
            "Step 8 threshold-freeze bundle SHA-256 does not match."
        )

    step8_hash_checks = verify_manifest_files(
        step8_directory,
        step8_manifest,
    )
    if not all(step8_hash_checks.values()):
        raise RuntimeError(
            "One or more Step 8 artifacts changed after finalization."
        )

    if step8_protocol.get("status") != "frozen":
        raise RuntimeError(
            "The Step 8 attack protocol is not frozen."
        )

    future_rules = step8_protocol.get(
        "future_attack_test_rules",
        {},
    )

    required_future_rules = {
        "threshold_selection_on_attack_test_prohibited": True,
        "all_selected_thresholds_transfer_unchanged": True,
        "all_attack_definitions_transfer_unchanged": True,
        "class_conditional_references_transfer_unchanged": True,
        "test_roc_auc_may_be_computed_threshold_free": True,
        "test_threshold_metrics_use_only_transferred_thresholds": True,
    }

    for key, expected_value in required_future_rules.items():
        if future_rules.get(key) is not expected_value:
            raise RuntimeError(
                f"Frozen Step 8 rule is not satisfied: {key}"
            )

    if (
        sha256_file(attack_scores_path)
        != EXPECTED_ATTACK_SCORES_MODULE_SHA256
    ):
        raise RuntimeError(
            "attack_scores.py does not match the finalized module."
        )

    if (
        sha256_file(attack_metrics_path)
        != EXPECTED_ATTACK_METRICS_MODULE_SHA256
    ):
        raise RuntimeError(
            "attack_metrics.py does not match the finalized module."
        )

    # Load finalized score/metric helpers directly from the exact source files.
    score_spec = importlib.util.spec_from_file_location(
        "cars2026_attack_scores_test",
        attack_scores_path,
    )
    if score_spec is None or score_spec.loader is None:
        raise RuntimeError(
            "Could not load attack_scores.py."
        )
    attack_scores = importlib.util.module_from_spec(
        score_spec
    )
    score_spec.loader.exec_module(
        attack_scores
    )

    metric_spec = importlib.util.spec_from_file_location(
        "cars2026_attack_metrics_test",
        attack_metrics_path,
    )
    if metric_spec is None or metric_spec.loader is None:
        raise RuntimeError(
            "Could not load attack_metrics.py."
        )
    attack_metrics = importlib.util.module_from_spec(
        metric_spec
    )
    metric_spec.loader.exec_module(
        attack_metrics
    )

    # Important invariant: no operating-threshold-selection helper is used
    # anywhere below. All operating thresholds come from the Step 8 CSV.
    required_score_functions = [
        "build_base_attack_score_frame",
        "class_conditional_loss_scores",
    ]
    required_metric_functions = [
        "evaluate_fixed_threshold",
        "bootstrap_auc_confidence_interval",
        "calculate_tpr_at_fpr",
        "calculate_precision_at_top_fraction",
    ]

    for function_name in required_score_functions:
        if not hasattr(
            attack_scores,
            function_name,
        ):
            raise RuntimeError(
                f"Missing attack-score helper: {function_name}"
            )

    for function_name in required_metric_functions:
        if not hasattr(
            attack_metrics,
            function_name,
        ):
            raise RuntimeError(
                f"Missing attack-metric helper: {function_name}"
            )

    thresholds = pd.read_csv(
        step8_thresholds_path,
        float_precision="round_trip",
    )

    required_threshold_columns = {
        "epochs",
        "run_id",
        "attack_name",
        "attack_display_name",
        "analysis_role",
        "score_column",
        "threshold_policy",
        "target_fpr",
        "selected_threshold",
    }

    missing_threshold_columns = sorted(
        required_threshold_columns.difference(
            thresholds.columns
        )
    )

    if missing_threshold_columns:
        raise RuntimeError(
            "Step 8 threshold file is missing columns: "
            + ", ".join(missing_threshold_columns)
        )

    if len(thresholds) != 36:
        raise RuntimeError(
            "Expected exactly 36 frozen threshold rows."
        )

    if not np.isfinite(
        thresholds["selected_threshold"].to_numpy(
            dtype=np.float64
        )
    ).all():
        raise RuntimeError(
            "A frozen Step 8 threshold is non-finite."
        )

    expected_threshold_policies = {
        "maximum_calibration_advantage",
        "calibration_fpr_at_most_1pct",
        "calibration_fpr_at_most_0_1pct",
    }

    if set(
        thresholds["threshold_policy"].astype(str)
    ) != expected_threshold_policies:
        raise RuntimeError(
            "Unexpected Step 8 threshold policies."
        )

    # Compare the CSV thresholds to the copy embedded in the frozen protocol.
    protocol_thresholds = pd.DataFrame(
        step8_protocol["selected_thresholds"]
    )

    threshold_identity_columns = [
        "epochs",
        "run_id",
        "attack_name",
        "analysis_role",
        "score_column",
        "threshold_policy",
        "selected_threshold",
    ]

    left = (
        thresholds[threshold_identity_columns]
        .sort_values(
            [
                "epochs",
                "attack_name",
                "threshold_policy",
            ]
        )
        .reset_index(drop=True)
    )
    right = (
        protocol_thresholds[threshold_identity_columns]
        .sort_values(
            [
                "epochs",
                "attack_name",
                "threshold_policy",
            ]
        )
        .reset_index(drop=True)
    )

    if not left.drop(
        columns=["selected_threshold"]
    ).equals(
        right.drop(
            columns=["selected_threshold"]
        )
    ):
        raise RuntimeError(
            "Step 8 threshold identities differ between CSV and "
            "protocol freeze JSON."
        )

    if not np.allclose(
        left["selected_threshold"].to_numpy(
            dtype=np.float64
        ),
        right["selected_threshold"].to_numpy(
            dtype=np.float64
        ),
        atol=0.0,
        rtol=0.0,
    ):
        raise RuntimeError(
            "Step 8 threshold values differ between CSV and "
            "protocol freeze JSON."
        )

    # -----------------------------------------------------------------------
    # Create output only after all preflight checks pass.
    # -----------------------------------------------------------------------
    output_directory.mkdir(
        parents=True,
        exist_ok=False,
    )

    initial_status = {
        "status": "running",
        "created_utc": utc_now_iso(),
        "evaluation": (
            "sst2_distilbert_held_out_attack_test"
        ),
        "script_path": str(script_path),
        "script_sha256": sha256_file(
            script_path
        ),
        "split_bundle_sha256": (
            EXPECTED_SPLIT_BUNDLE_SHA256
        ),
        "attack_test_manifest_sha256": (
            actual_attack_test_sha256
        ),
        "step7_bundle_sha256": (
            EXPECTED_STEP7_BUNDLE_SHA256
        ),
        "step8_bundle_sha256": (
            EXPECTED_STEP8_BUNDLE_SHA256
        ),
        "attack_test_manifest_accessed": False,
        "attack_test_records_accessed": False,
        "operating_thresholds_selected_on_attack_test": False,
        "all_operating_thresholds_source": (
            "frozen_step8_calibration_only"
        ),
    }

    atomic_write_json(
        status_path,
        initial_status,
    )

    try:
        # -------------------------------------------------------------------
        # First access to the held-out attack-test records.
        # -------------------------------------------------------------------
        attack_test = pd.read_csv(
            attack_test_manifest_path,
            keep_default_na=False,
        )

        required_test_columns = [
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

        missing_test_columns = sorted(
            set(required_test_columns).difference(
                attack_test.columns
            )
        )
        if missing_test_columns:
            raise RuntimeError(
                "Attack-test manifest is missing columns: "
                + ", ".join(missing_test_columns)
            )

        attack_test = attack_test.loc[
            :,
            required_test_columns,
        ].copy()

        attack_test["record_id"] = (
            attack_test["record_id"].astype(str)
        )
        attack_test["sentence"] = (
            attack_test["sentence"].astype(str)
        )
        attack_test["text_sha256"] = (
            attack_test["text_sha256"].astype(str)
        )
        attack_test["label"] = pd.to_numeric(
            attack_test["label"],
            errors="raise",
        ).astype(np.int64)
        attack_test["membership_label"] = pd.to_numeric(
            attack_test["membership_label"],
            errors="raise",
        ).astype(np.int64)

        if len(attack_test) != EXPECTED_RECORDS:
            raise RuntimeError(
                "Unexpected held-out attack-test record count."
            )

        if not attack_test["record_id"].is_unique:
            raise RuntimeError(
                "Held-out attack-test record IDs are not unique."
            )

        membership_counts = (
            attack_test["membership_label"]
            .value_counts()
            .reindex(
                [0, 1],
                fill_value=0,
            )
            .to_dict()
        )

        if membership_counts != EXPECTED_MEMBERSHIP_COUNTS:
            raise RuntimeError(
                "Held-out attack-test membership counts do not match."
            )

        class_match = pd.crosstab(
            attack_test["membership_label"],
            attack_test["label"],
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
                "Held-out attack-test classes are not matched as frozen."
            )

        if set(
            attack_test["attack_stage"].unique()
        ) != {"test"}:
            raise RuntimeError(
                "Unexpected attack-stage values in held-out manifest."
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
            for row in attack_test[
                [
                    "membership_label",
                    "attack_role",
                ]
            ].drop_duplicates().itertuples(
                index=False
            )
        }

        if actual_role_pairs != expected_role_pairs:
            raise RuntimeError(
                "Held-out attack roles do not match membership labels."
            )

        cuda_info = validate_cuda()
        set_reproducibility(
            EXPECTED_SEED
        )

        score_output_paths: dict[str, str] = {}
        metric_records: list[dict[str, Any]] = []
        transferred_threshold_records: list[
            dict[str, Any]
        ] = []

        attack_definitions = (
            step8_protocol["attack_definitions"]
        )

        if len(attack_definitions) != 4:
            raise RuntimeError(
                "Frozen Step 8 attack definition count changed."
            )

        for epochs in [1, 2, 3]:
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

            required_run_paths = [
                run_status_path,
                run_manifest_path,
                final_model_directory,
                model_file_path,
            ]

            missing_run_paths = [
                str(path)
                for path in required_run_paths
                if not path.exists()
            ]
            if missing_run_paths:
                raise FileNotFoundError(
                    "Missing frozen model artifacts:\n"
                    + "\n".join(missing_run_paths)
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
                    f"Frozen source run did not pass: {run_id}"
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

            if (
                run_manifest.get(
                    "bundle_sha256"
                )
                != EXPECTED_RUN_BUNDLES[epochs]
            ):
                raise RuntimeError(
                    f"Frozen source bundle mismatch for {run_id}"
                )

            if (
                run_status["model"][
                    "resolved_commit_hash"
                ]
                != EXPECTED_MODEL_REVISION
            ):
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
                    f"Final-model hash absent for {run_id}"
                )

            actual_model_sha256 = sha256_file(
                model_file_path
            )

            if (
                actual_model_sha256
                != manifest_model_record[
                    "sha256"
                ]
            ):
                raise RuntimeError(
                    f"Frozen final model changed for {run_id}"
                )

            reference_path = (
                step7_directory
                / (
                    f"{run_id}_"
                    "class_conditional_reference.csv"
                )
            )

            if not reference_path.exists():
                raise FileNotFoundError(
                    "Missing frozen Step 7 class-conditional reference: "
                    f"{reference_path}"
                )

            class_reference = pd.read_csv(
                reference_path
            )

            expected_reference_counts = {
                0: 2_211,
                1: 2_789,
            }

            actual_reference_counts = {
                int(row["class_label"]): int(
                    row["reference_count"]
                )
                for _, row
                in class_reference.iterrows()
            }

            if (
                actual_reference_counts
                != expected_reference_counts
            ):
                raise RuntimeError(
                    f"Frozen class-conditional reference changed for {run_id}"
                )

            print(
                f"Evaluating held-out attack-test records for {run_id} "
                f"({len(attack_test)} records).",
                flush=True,
            )

            tokenizer = (
                AutoTokenizer.from_pretrained(
                    final_model_directory,
                    use_fast=True,
                    local_files_only=True,
                    trust_remote_code=False,
                )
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

            wrapped_model = (
                ModelWithDeviceMarkers(
                    base_model
                )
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
                attack_test,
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

            if (
                output_record_ids
                != attack_test[
                    "record_id"
                ].tolist()
            ):
                raise RuntimeError(
                    f"Record order changed for {run_id}"
                )

            if (
                output_text_hashes
                != attack_test[
                    "text_sha256"
                ].tolist()
            ):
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

            base_scores = (
                attack_scores.build_base_attack_score_frame(
                    probabilities=probabilities,
                    true_labels=attack_test[
                        "label"
                    ].to_numpy(
                        dtype=np.int64
                    ),
                )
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
                raise RuntimeError(
                    f"Loss implementations differ for {run_id}"
                )

            base_scores = base_scores.drop(
                columns=["true_label"]
            )

            output = pd.concat(
                [
                    attack_test.reset_index(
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

            # Reuse the Step 7 calibration-nonmember reference unchanged.
            output[
                "score_class_conditional_loss"
            ] = (
                attack_scores.class_conditional_loss_scores(
                    losses=output[
                        "per_example_loss"
                    ],
                    true_labels=output[
                        "label"
                    ],
                    reference_table=(
                        class_reference
                    ),
                )
            )

            output["run_id"] = run_id
            output["epochs"] = epochs
            output[
                "model_family"
            ] = "DistilBERT"
            output["model_seed"] = (
                EXPECTED_SEED
            )
            output[
                "evaluation_stage"
            ] = "attack_test"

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
                    f"Non-finite held-out scores for {run_id}"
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

            score_output_path = (
                output_directory
                / (
                    f"{run_id}_"
                    "attack_test_scores.csv"
                )
            )

            atomic_write_csv(
                score_output_path,
                output,
            )

            score_output_paths[
                run_id
            ] = str(
                score_output_path
            )

            labels = output[
                "membership_label"
            ].to_numpy(
                dtype=np.int64
            )

            # ---------------------------------------------------------------
            # Threshold-free and ranking-based held-out metrics.
            # ---------------------------------------------------------------
            for attack_definition in attack_definitions:
                attack_name = str(
                    attack_definition[
                        "attack_name"
                    ]
                )
                attack_display_name = str(
                    attack_definition[
                        "attack_display_name"
                    ]
                )
                analysis_role = str(
                    attack_definition[
                        "analysis_role"
                    ]
                )
                score_column = str(
                    attack_definition[
                        "score_column"
                    ]
                )

                scores = pd.to_numeric(
                    output[score_column],
                    errors="raise",
                ).to_numpy(
                    dtype=np.float64
                )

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
                        random_seed=(
                            BOOTSTRAP_SEED
                        ),
                    )
                )

                member_mask = (
                    labels == 1
                )
                nonmember_mask = (
                    labels == 0
                )

                metric_record: dict[
                    str,
                    Any,
                ] = {
                    "epochs": epochs,
                    "run_id": run_id,
                    "attack_name": attack_name,
                    "attack_display_name": (
                        attack_display_name
                    ),
                    "analysis_role": (
                        analysis_role
                    ),
                    "score_column": (
                        score_column
                    ),
                    "test_auc": float(
                        bootstrap_result[
                            "observed_auc"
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
                    "mean_member_score": float(
                        np.mean(
                            scores[
                                member_mask
                            ]
                        )
                    ),
                    "mean_nonmember_score": float(
                        np.mean(
                            scores[
                                nonmember_mask
                            ]
                        )
                    ),
                }

                # Test-ROC low-FPR diagnostics. These characterize the
                # held-out score ranking only. The internally identified
                # threshold is deliberately not saved or used as an
                # operating threshold.
                for target_fpr in FPR_TARGETS:
                    low_fpr = (
                        attack_metrics.calculate_tpr_at_fpr(
                            membership_labels=labels,
                            attack_scores=scores,
                            target_fpr=(
                                target_fpr
                            ),
                        )
                    )

                    suffix = percentage_key(
                        target_fpr
                    )

                    metric_record[
                        f"test_roc_tpr_at_{suffix}_fpr"
                    ] = float(
                        low_fpr[
                            "realized_tpr"
                        ]
                    )
                    metric_record[
                        f"test_roc_realized_fpr_at_{suffix}_target"
                    ] = float(
                        low_fpr[
                            "realized_fpr"
                        ]
                    )
                    metric_record[
                        f"test_roc_false_positives_at_{suffix}_fpr"
                    ] = int(
                        low_fpr[
                            "false_positives"
                        ]
                    )

                for fraction in TOP_RISK_FRACTIONS:
                    top_result = (
                        attack_metrics.calculate_precision_at_top_fraction(
                            membership_labels=labels,
                            attack_scores=scores,
                            fraction=fraction,
                        )
                    )

                    suffix = percentage_key(
                        fraction
                    )

                    metric_record[
                        f"precision_at_top_{suffix}"
                    ] = float(
                        top_result[
                            "precision"
                        ]
                    )
                    metric_record[
                        f"selected_count_at_top_{suffix}"
                    ] = int(
                        top_result[
                            "selected_count"
                        ]
                    )
                    metric_record[
                        f"member_count_at_top_{suffix}"
                    ] = int(
                        top_result[
                            "selected_member_count"
                        ]
                    )

                metric_records.append(
                    metric_record
                )

                # -----------------------------------------------------------
                # Transfer all three calibration-selected thresholds
                # unchanged and evaluate each exactly once.
                # -----------------------------------------------------------
                pair_thresholds = (
                    thresholds.loc[
                        (
                            thresholds[
                                "epochs"
                            ]
                            == epochs
                        )
                        & (
                            thresholds[
                                "attack_name"
                            ]
                            == attack_name
                        )
                    ]
                    .copy()
                    .sort_values(
                        "threshold_policy"
                    )
                )

                if len(pair_thresholds) != 3:
                    raise RuntimeError(
                        f"Expected 3 frozen thresholds for "
                        f"epoch={epochs}, attack={attack_name}."
                    )

                for threshold_row in (
                    pair_thresholds.itertuples(
                        index=False
                    )
                ):
                    selected_threshold = float(
                        threshold_row.selected_threshold
                    )

                    fixed_metrics = (
                        attack_metrics.evaluate_fixed_threshold(
                            membership_labels=labels,
                            attack_scores=scores,
                            threshold=(
                                selected_threshold
                            ),
                        )
                    )

                    transferred_threshold_records.append(
                        {
                            "epochs": epochs,
                            "run_id": run_id,
                            "attack_name": attack_name,
                            "attack_display_name": (
                                attack_display_name
                            ),
                            "analysis_role": (
                                analysis_role
                            ),
                            "score_column": (
                                score_column
                            ),
                            "threshold_policy": str(
                                threshold_row.threshold_policy
                            ),
                            "target_fpr": (
                                float(
                                    threshold_row.target_fpr
                                )
                                if pd.notna(
                                    threshold_row.target_fpr
                                )
                                else np.nan
                            ),
                            "transferred_threshold": (
                                selected_threshold
                            ),
                            "threshold_source": (
                                "step8_attack_calibration_only"
                            ),
                            "threshold_changed_on_test": False,
                            "test_accuracy": float(
                                fixed_metrics[
                                    "accuracy"
                                ]
                            ),
                            "test_balanced_accuracy": float(
                                fixed_metrics[
                                    "balanced_accuracy"
                                ]
                            ),
                            "test_precision": float(
                                fixed_metrics[
                                    "precision"
                                ]
                            ),
                            "test_recall": float(
                                fixed_metrics[
                                    "recall"
                                ]
                            ),
                            "test_f1": float(
                                fixed_metrics[
                                    "f1"
                                ]
                            ),
                            "test_tpr": float(
                                fixed_metrics[
                                    "tpr"
                                ]
                            ),
                            "test_fpr": float(
                                fixed_metrics[
                                    "fpr"
                                ]
                            ),
                            "test_advantage": float(
                                fixed_metrics[
                                    "advantage"
                                ]
                            ),
                            "true_negatives": int(
                                fixed_metrics[
                                    "true_negatives"
                                ]
                            ),
                            "false_positives": int(
                                fixed_metrics[
                                    "false_positives"
                                ]
                            ),
                            "false_negatives": int(
                                fixed_metrics[
                                    "false_negatives"
                                ]
                            ),
                            "true_positives": int(
                                fixed_metrics[
                                    "true_positives"
                                ]
                            ),
                        }
                    )

            print(
                f"{run_id}: held-out score generation and "
                "evaluation complete; "
                f"elapsed_inference_seconds={elapsed_seconds:.3f}, "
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

        metrics_table = (
            pd.DataFrame(
                metric_records
            )
            .sort_values(
                [
                    "epochs",
                    "attack_name",
                ]
            )
            .reset_index(
                drop=True
            )
        )

        transferred_table = (
            pd.DataFrame(
                transferred_threshold_records
            )
            .sort_values(
                [
                    "epochs",
                    "attack_name",
                    "threshold_policy",
                ]
            )
            .reset_index(
                drop=True
            )
        )

        if len(metrics_table) != 12:
            raise RuntimeError(
                "Expected exactly 12 held-out metric rows."
            )

        if len(transferred_table) != 36:
            raise RuntimeError(
                "Expected exactly 36 transferred threshold rows."
            )

        if transferred_table[
            "threshold_changed_on_test"
        ].any():
            raise RuntimeError(
                "A transferred threshold was marked as changed."
            )

        # Exact equality check against all 36 Step 8 thresholds.
        frozen_threshold_lookup = (
            thresholds.set_index(
                [
                    "epochs",
                    "attack_name",
                    "threshold_policy",
                ]
            )[
                "selected_threshold"
            ]
        )

        for row in transferred_table.itertuples(
            index=False
        ):
            frozen_value = float(
                frozen_threshold_lookup.loc[
                    (
                        row.epochs,
                        row.attack_name,
                        row.threshold_policy,
                    )
                ]
            )

            if (
                float(
                    row.transferred_threshold
                )
                != frozen_value
            ):
                raise RuntimeError(
                    "A Step 8 threshold was not transferred exactly."
                )

        atomic_write_csv(
            metrics_path,
            metrics_table,
        )

        atomic_write_csv(
            transferred_threshold_metrics_path,
            transferred_table,
        )

        # -------------------------------------------------------------------
        # Compact summary of the three primary attacks.
        # -------------------------------------------------------------------
        summary_records: list[
            dict[str, Any]
        ] = []

        for metric_row in metrics_table.loc[
            metrics_table["analysis_role"]
            == "primary"
        ].itertuples(
            index=False
        ):
            epochs = int(
                metric_row.epochs
            )
            attack_name = str(
                metric_row.attack_name
            )

            pair_rows = (
                transferred_table.loc[
                    (
                        transferred_table[
                            "epochs"
                        ]
                        == epochs
                    )
                    & (
                        transferred_table[
                            "attack_name"
                        ]
                        == attack_name
                    )
                ]
                .set_index(
                    "threshold_policy"
                )
            )

            max_row = pair_rows.loc[
                "maximum_calibration_advantage"
            ]
            one_pct_row = pair_rows.loc[
                "calibration_fpr_at_most_1pct"
            ]
            point_one_pct_row = pair_rows.loc[
                "calibration_fpr_at_most_0_1pct"
            ]

            summary_records.append(
                {
                    "epochs": epochs,
                    "run_id": str(
                        metric_row.run_id
                    ),
                    "attack_name": (
                        attack_name
                    ),
                    "attack_display_name": str(
                        metric_row.attack_display_name
                    ),
                    "test_auc": float(
                        metric_row.test_auc
                    ),
                    "bootstrap_auc_lower": float(
                        metric_row.bootstrap_auc_lower
                    ),
                    "bootstrap_auc_upper": float(
                        metric_row.bootstrap_auc_upper
                    ),
                    "test_accuracy_at_calibrated_max_advantage_threshold": float(
                        max_row["test_accuracy"]
                    ),
                    "test_advantage_at_calibrated_max_advantage_threshold": float(
                        max_row["test_advantage"]
                    ),
                    "test_tpr_at_calibrated_max_advantage_threshold": float(
                        max_row["test_tpr"]
                    ),
                    "test_fpr_at_calibrated_max_advantage_threshold": float(
                        max_row["test_fpr"]
                    ),
                    "test_roc_tpr_at_1pct_fpr": float(
                        metric_row.test_roc_tpr_at_1pct_fpr
                    ),
                    "test_roc_realized_fpr_at_1pct_target": float(
                        metric_row.test_roc_realized_fpr_at_1pct_target
                    ),
                    "test_roc_tpr_at_0_1pct_fpr": float(
                        metric_row.test_roc_tpr_at_0_1pct_fpr
                    ),
                    "test_roc_realized_fpr_at_0_1pct_target": float(
                        metric_row.test_roc_realized_fpr_at_0_1pct_target
                    ),
                    "test_tpr_at_transferred_1pct_calibration_threshold": float(
                        one_pct_row["test_tpr"]
                    ),
                    "test_fpr_at_transferred_1pct_calibration_threshold": float(
                        one_pct_row["test_fpr"]
                    ),
                    "test_tpr_at_transferred_0_1pct_calibration_threshold": float(
                        point_one_pct_row["test_tpr"]
                    ),
                    "test_fpr_at_transferred_0_1pct_calibration_threshold": float(
                        point_one_pct_row["test_fpr"]
                    ),
                    "precision_at_top_1pct": float(
                        metric_row.precision_at_top_1pct
                    ),
                    "precision_at_top_5pct": float(
                        metric_row.precision_at_top_5pct
                    ),
                }
            )

        primary_summary = (
            pd.DataFrame(
                summary_records
            )
            .sort_values(
                [
                    "epochs",
                    "attack_name",
                ]
            )
            .reset_index(
                drop=True
            )
        )

        if len(primary_summary) != 9:
            raise RuntimeError(
                "Expected exactly 9 primary attack summary rows."
            )

        atomic_write_csv(
            primary_summary_path,
            primary_summary,
        )

        evaluation_record = {
            "status": "passed",
            "created_utc": utc_now_iso(),
            "evaluation": (
                "sst2_distilbert_held_out_attack_test"
            ),
            "script": {
                "path": str(
                    script_path
                ),
                "sha256": sha256_file(
                    script_path
                ),
            },
            "frozen_inputs": {
                "split_bundle_sha256": (
                    EXPECTED_SPLIT_BUNDLE_SHA256
                ),
                "attack_test_manifest_path": str(
                    attack_test_manifest_path
                ),
                "attack_test_manifest_sha256": (
                    actual_attack_test_sha256
                ),
                "step7_bundle_sha256": (
                    EXPECTED_STEP7_BUNDLE_SHA256
                ),
                "step8_bundle_sha256": (
                    EXPECTED_STEP8_BUNDLE_SHA256
                ),
                "attack_scores_module_sha256": (
                    EXPECTED_ATTACK_SCORES_MODULE_SHA256
                ),
                "attack_metrics_module_sha256": (
                    EXPECTED_ATTACK_METRICS_MODULE_SHA256
                ),
                "run_bundles": {
                    str(key): value
                    for key, value
                    in EXPECTED_RUN_BUNDLES.items()
                },
            },
            "held_out_attack_test": {
                "record_count": int(
                    len(attack_test)
                ),
                "member_count": int(
                    (
                        attack_test[
                            "membership_label"
                        ]
                        == 1
                    ).sum()
                ),
                "nonmember_count": int(
                    (
                        attack_test[
                            "membership_label"
                        ]
                        == 0
                    ).sum()
                ),
                "class_counts_per_membership": {
                    str(key): value
                    for key, value
                    in EXPECTED_CLASS_COUNTS_PER_MEMBERSHIP.items()
                },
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
            "threshold_policy": {
                "operating_thresholds_selected_on_attack_test": False,
                "all_36_operating_thresholds_transferred_unchanged": True,
                "operating_threshold_source": (
                    "Step 8 attack calibration only"
                ),
                "test_roc_auc_threshold_free": True,
                "test_roc_low_fpr_diagnostics_are_evaluation_only": True,
                "test_roc_low_fpr_thresholds_not_saved_or_used_as_operating_thresholds": True,
            },
            "bootstrap": {
                "method": (
                    "stratified percentile bootstrap"
                ),
                "iterations": (
                    BOOTSTRAP_ITERATIONS
                ),
                "confidence_level": (
                    BOOTSTRAP_CONFIDENCE_LEVEL
                ),
                "random_seed": (
                    BOOTSTRAP_SEED
                ),
            },
            "cuda": cuda_info,
            "outputs": {
                "score_files": (
                    score_output_paths
                ),
                "metrics_path": str(
                    metrics_path
                ),
                "transferred_threshold_metrics_path": str(
                    transferred_threshold_metrics_path
                ),
                "primary_summary_path": str(
                    primary_summary_path
                ),
            },
            "validation": {
                "all_three_frozen_models_evaluated": True,
                "score_metric_rows": int(
                    len(metrics_table)
                ),
                "transferred_threshold_rows": int(
                    len(transferred_table)
                ),
                "primary_summary_rows": int(
                    len(primary_summary)
                ),
                "all_record_outputs_saved": all(
                    Path(path).exists()
                    for path
                    in score_output_paths.values()
                ),
                "all_thresholds_unchanged": True,
                "class_conditional_references_reused_unchanged": True,
                "no_retraining": True,
                "model_configurations_remain_frozen": True,
            },
        }

        atomic_write_json(
            evaluation_record_path,
            evaluation_record,
        )

        completed_status = {
            **initial_status,
            "status": "passed",
            "completed_utc": utc_now_iso(),
            "attack_test_manifest_accessed": True,
            "attack_test_records_accessed": True,
            "operating_thresholds_selected_on_attack_test": False,
            "all_36_operating_thresholds_transferred_unchanged": True,
            "score_metric_rows": int(
                len(metrics_table)
            ),
            "transferred_threshold_rows": int(
                len(transferred_table)
            ),
            "primary_summary_rows": int(
                len(primary_summary)
            ),
            "checks": {
                "all_three_frozen_models_evaluated": True,
                "all_score_files_have_10000_records": all(
                    len(
                        pd.read_csv(
                            path,
                            usecols=["record_id"],
                        )
                    )
                    == EXPECTED_RECORDS
                    for path
                    in score_output_paths.values()
                ),
                "all_thresholds_from_step8_only": True,
                "all_thresholds_transferred_exactly": True,
                "class_conditional_references_from_step7_only": True,
                "attack_scores_module_frozen": True,
                "attack_metrics_module_frozen": True,
                "no_retraining": True,
                "configurations_remain_frozen": True,
            },
        }

        atomic_write_json(
            status_path,
            completed_status,
        )

        manifest = write_artifact_manifest(
            output_directory
        )

        print(
            "HELD-OUT DISTILBERT PRIVACY EVALUATION STATUS: PASSED",
            flush=True,
        )
        print(
            "Held-out attack-test records:",
            len(attack_test),
            flush=True,
        )
        print(
            "Metric rows:",
            len(metrics_table),
            flush=True,
        )
        print(
            "Transferred threshold rows:",
            len(transferred_table),
            flush=True,
        )
        print(
            "Primary summary rows:",
            len(primary_summary),
            flush=True,
        )
        print(
            "Operating thresholds selected on attack test: False",
            flush=True,
        )
        print(
            "All 36 Step 8 thresholds transferred unchanged: True",
            flush=True,
        )
        print(
            "Artifact count:",
            manifest["artifact_count"],
            flush=True,
        )
        print(
            "Artifact bundle SHA-256:",
            manifest["bundle_sha256"],
            flush=True,
        )

        return 0

    except Exception as error:
        failure_status = {
            **initial_status,
            "status": "failed",
            "completed_utc": utc_now_iso(),
            "error_type": type(error).__name__,
            "error_message": str(error),
            "traceback": traceback.format_exc(),
        }

        atomic_write_json(
            status_path,
            failure_status,
        )
        raise


if __name__ == "__main__":
    raise SystemExit(main())
