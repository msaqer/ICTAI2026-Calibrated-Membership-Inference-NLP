from __future__ import annotations

"""
Native-Windows SST-2 DistilBERT training entry point.

The script runs as one Python process with torch.nn.DataParallel across
logical CUDA devices 0 and 1. It is started directly with Python, not through
Accelerate, torchrun, or DDP.

Supported modes
---------------
probe
    Load the real DistilBERT model, execute one class-balanced batch across
    both GPUs, run forward/backward/optimizer/scheduler steps, and save a
    machine-readable diagnostic report.

tiny-train
    Exercise the real training and validation path on a very small number of
    batches. The study used it to check mixed precision and checkpointing
    before the full runs.

train
    Train one epoch configuration (1, 2, or 3 epochs) using the
    corrected SST-2 target-train and model-validation partitions.
"""

# ---------------------------------------------------------------------------
# Process-level settings must be established before importing PyTorch.
# ---------------------------------------------------------------------------
import os

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0,1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("PYTHONUNBUFFERED", "1")
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTHONHASHSEED", "42")

# ---------------------------------------------------------------------------
# Standard-library imports.
# ---------------------------------------------------------------------------
import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import math
import platform
import random
import shutil
import sys
import time
import traceback
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping, Sequence

# ---------------------------------------------------------------------------
# Third-party imports.
# ---------------------------------------------------------------------------
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import transformers
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer
from transformers.optimization import get_linear_schedule_with_warmup


EXPECTED_SPLIT_BUNDLE_SHA256 = (
    "6029ce64156fa13a010c3461db5db8e5affc5b2ea9380a4bfda34ee8163796a9"
)
EXPECTED_LR_BUNDLE_SHA256 = (
    "0222bbc9f63bffb71000283a243dfd037ff39505ffdf829cc53a96dde1e6fca9"
)
EXPECTED_MULTI_GPU_STRATEGY = (
    "Single-process two-GPU torch.nn.DataParallel"
)
APPROVED_EPOCHS = {1, 2, 3}
SELECTED_GPU_IDS = [0, 1]
PRIMARY_DEVICE = torch.device("cuda:0")


@dataclass(frozen=True)
class TrainingConfig:
    """Fixed training protocol for the corrected SST-2 DistilBERT sweep."""

    model_name: str = "distilbert-base-uncased"
    model_revision: str = "main"
    num_labels: int = 2
    max_length: int = 128
    global_train_batch_size: int = 16
    global_eval_batch_size: int = 16
    learning_rate: float = 2e-5
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    warmup_steps: int = 0
    gradient_accumulation_steps: int = 1
    max_gradient_norm: float = 1.0
    amp_max_retries_per_batch: int = 8
    amp_min_grad_scale: float = 1.0
    seed: int = 42
    num_workers: int = 0
    tokenizer_padding: str = "max_length"
    tokenizer_truncation: bool = True
    optimizer_name: str = "torch.optim.AdamW(fused=True)"
    scheduler_name: str = "linear"
    training_strategy: str = EXPECTED_MULTI_GPU_STRATEGY
    selected_gpu_ids: tuple[int, int] = (0, 1)
    output_device: str = "cuda:0"
    train_model_selection_policy: str = "final_epoch_model"


@dataclass(frozen=True)
class ProjectPaths:
    script_path: Path
    cars_root: Path
    project_root: Path
    corrected_split_directory: Path
    target_train_csv: Path
    model_validation_csv: Path
    final_utility_test_csv: Path
    attack_calibration_manifest_csv: Path
    attack_test_manifest_csv: Path
    split_checksum_metadata_json: Path
    lr_checksum_metadata_json: Path
    active_environment_json: Path
    results_root: Path
    probes_directory: Path
    tiny_runs_directory: Path
    runs_directory: Path
    checkpoints_directory: Path
    model_artifacts_directory: Path
    record_outputs_directory: Path
    logs_directory: Path


@dataclass(frozen=True)
class SplitSchema:
    record_id: str = "record_id"
    text: str = "sentence"
    label: str = "label"
    text_sha256: str = "text_sha256"
    assigned_partition: str = "assigned_partition"


class EncodedSST2Dataset(Dataset[dict[str, Any]]):
    """In-memory, fixed-length tokenized SST-2 dataset."""

    def __init__(
        self,
        *,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: torch.Tensor,
        record_ids: Sequence[str],
        text_hashes: Sequence[str],
    ) -> None:
        if not (
            len(input_ids)
            == len(attention_mask)
            == len(labels)
            == len(record_ids)
            == len(text_hashes)
        ):
            raise ValueError("Encoded dataset fields have inconsistent lengths.")

        self.input_ids = input_ids
        self.attention_mask = attention_mask
        self.labels = labels
        self.record_ids = list(record_ids)
        self.text_hashes = list(text_hashes)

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


class DistilBertWithDeviceMarkers(nn.Module):
    """Return logits plus the logical CUDA device used by each replica."""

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
            raise RuntimeError("A DataParallel replica executed on a non-CUDA device.")
        markers = torch.full(
            (input_ids.shape[0],),
            int(device_index),
            dtype=torch.int64,
            device=input_ids.device,
        )
        return outputs.logits, markers


# ---------------------------------------------------------------------------
# General utilities.
# ---------------------------------------------------------------------------
def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def distribution_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not installed"


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as input_file:
        value = json.load(input_file)
    if not isinstance(value, dict):
        raise TypeError(f"Expected a JSON object in {path}.")
    return value


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    with temporary_path.open("w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, indent=2, ensure_ascii=False)
        output_file.write("\n")
    os.replace(temporary_path, path)


def atomic_write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    temporary_path.write_text(text, encoding="utf-8")
    os.replace(temporary_path, path)


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as input_file:
        while chunk := input_file.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def json_safe(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, dict):
        return {str(key): json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [json_safe(item) for item in value]
    return value


def ensure_empty_or_authorized(path: Path, overwrite: bool) -> None:
    if not path.exists():
        return
    if not overwrite:
        raise FileExistsError(
            f"Output already exists and --overwrite was not supplied: {path}"
        )
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink()


def set_reproducibility(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)


def make_paths() -> ProjectPaths:
    script_path = Path(__file__).resolve()
    cars_root = script_path.parents[1]
    project_root = cars_root.parent
    corrected_split_directory = (
        cars_root / "data_splits" / "sst2_corrected_seed42"
    )
    results_root = cars_root / "results" / "sst2_distilbert"

    return ProjectPaths(
        script_path=script_path,
        cars_root=cars_root,
        project_root=project_root,
        corrected_split_directory=corrected_split_directory,
        target_train_csv=corrected_split_directory / "sst2_target_train.csv",
        model_validation_csv=(
            corrected_split_directory / "sst2_model_validation.csv"
        ),
        final_utility_test_csv=(
            corrected_split_directory / "sst2_final_utility_test.csv"
        ),
        attack_calibration_manifest_csv=(
            corrected_split_directory / "sst2_attack_calibration_manifest.csv"
        ),
        attack_test_manifest_csv=(
            corrected_split_directory / "sst2_attack_test_manifest.csv"
        ),
        split_checksum_metadata_json=(
            corrected_split_directory / "sst2_split_checksum_metadata.json"
        ),
        lr_checksum_metadata_json=(
            cars_root / "results" / "sst2_lr" / "sst2_lr_checksum_metadata.json"
        ),
        active_environment_json=(
            results_root / "sst2_distilbert_environment.json"
        ),
        results_root=results_root,
        probes_directory=results_root / "probes",
        tiny_runs_directory=results_root / "tiny_runs",
        runs_directory=results_root / "runs",
        checkpoints_directory=results_root / "checkpoints",
        model_artifacts_directory=results_root / "model_artifacts",
        record_outputs_directory=results_root / "record_outputs",
        logs_directory=results_root / "logs",
    )


def validate_cuda_environment() -> dict[str, Any]:
    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    normalized_visible_devices = visible_devices.replace(" ", "")
    if normalized_visible_devices != "0,1":
        raise RuntimeError(
            "CUDA_VISIBLE_DEVICES must resolve to exactly '0,1'. "
            f"Received: {visible_devices!r}"
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if torch.cuda.device_count() != 2:
        raise RuntimeError(
            "The script requires exactly two visible logical CUDA devices. "
            f"Detected: {torch.cuda.device_count()}"
        )

    devices: list[dict[str, Any]] = []
    for device_index in SELECTED_GPU_IDS:
        properties = torch.cuda.get_device_properties(device_index)
        devices.append(
            {
                "logical_device_index": device_index,
                "device_name": torch.cuda.get_device_name(device_index),
                "total_memory_bytes": int(properties.total_memory),
                "total_memory_gb": float(properties.total_memory / (1024**3)),
                "compute_capability": f"{properties.major}.{properties.minor}",
                "multiprocessor_count": int(properties.multi_processor_count),
            }
        )

    torch.cuda.set_device(PRIMARY_DEVICE)
    return {
        "cuda_available": True,
        "cuda_runtime": torch.version.cuda,
        "cuda_visible_devices": normalized_visible_devices,
        "cuda_device_count": torch.cuda.device_count(),
        "devices": devices,
    }


def validate_project_state(paths: ProjectPaths) -> dict[str, Any]:
    required_paths = [
        paths.target_train_csv,
        paths.model_validation_csv,
        paths.final_utility_test_csv,
        paths.attack_calibration_manifest_csv,
        paths.attack_test_manifest_csv,
        paths.split_checksum_metadata_json,
        paths.lr_checksum_metadata_json,
        paths.active_environment_json,
    ]
    missing = [str(path) for path in required_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Required project artifacts are missing:\n" + "\n".join(missing)
        )

    split_metadata = read_json(paths.split_checksum_metadata_json)
    lr_metadata = read_json(paths.lr_checksum_metadata_json)
    active_environment = read_json(paths.active_environment_json)

    if split_metadata.get("all_validation_checks_passed") is not True:
        raise RuntimeError("Corrected SST-2 split validation did not pass.")
    if lr_metadata.get("all_final_validation_checks_passed") is not True:
        raise RuntimeError("Final Logistic Regression validation did not pass.")

    split_sha = split_metadata.get("bundle_sha256")
    lr_sha = lr_metadata.get("experiment_bundle_sha256")
    if split_sha != EXPECTED_SPLIT_BUNDLE_SHA256:
        raise RuntimeError(
            "Corrected split-bundle SHA-256 does not match the finalized value. "
            f"Expected {EXPECTED_SPLIT_BUNDLE_SHA256}; received {split_sha}."
        )
    if lr_sha != EXPECTED_LR_BUNDLE_SHA256:
        raise RuntimeError(
            "Logistic Regression bundle SHA-256 does not match the finalized value. "
            f"Expected {EXPECTED_LR_BUNDLE_SHA256}; received {lr_sha}."
        )
    if lr_metadata.get("source_split_bundle_sha256") != split_sha:
        raise RuntimeError(
            "The Logistic Regression package references a different split bundle."
        )

    if active_environment.get("multi_gpu_strategy") != EXPECTED_MULTI_GPU_STRATEGY:
        raise RuntimeError("The active environment does not record DataParallel.")
    if active_environment.get("num_training_processes") != 1:
        raise RuntimeError("The active environment must record one training process.")
    if active_environment.get("selected_gpu_ids") != SELECTED_GPU_IDS:
        raise RuntimeError("The active environment must select GPU IDs [0, 1].")
    if active_environment.get("source_split_bundle_sha256") != split_sha:
        raise RuntimeError("The active environment references the wrong split bundle.")
    if active_environment.get("logistic_regression_bundle_sha256") != lr_sha:
        raise RuntimeError("The active environment references the wrong LR bundle.")

    smoke_test = active_environment.get("dataparallel_smoke_test")
    if not isinstance(smoke_test, dict) or smoke_test.get("status") != "passed":
        raise RuntimeError("The recorded DataParallel smoke test did not pass.")
    smoke_checks = smoke_test.get("checks")
    if not isinstance(smoke_checks, dict) or not all(smoke_checks.values()):
        raise RuntimeError("At least one recorded DataParallel smoke check failed.")
    if set(smoke_test.get("device_markers", [])) != {0, 1}:
        raise RuntimeError("Recorded smoke-test markers do not contain both GPUs.")

    for directory in [
        paths.results_root,
        paths.probes_directory,
        paths.tiny_runs_directory,
        paths.runs_directory,
        paths.checkpoints_directory,
        paths.model_artifacts_directory,
        paths.record_outputs_directory,
        paths.logs_directory,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    return {
        "split_bundle_sha256": split_sha,
        "lr_bundle_sha256": lr_sha,
        "split_metadata_path": str(paths.split_checksum_metadata_json),
        "lr_metadata_path": str(paths.lr_checksum_metadata_json),
        "active_environment_path": str(paths.active_environment_json),
        "active_environment_created_utc": active_environment.get("created_utc"),
        "recorded_dataparallel_smoke_test": smoke_test,
    }


def runtime_environment(cuda_info: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "created_utc": utc_now_iso(),
        "python": sys.version,
        "python_executable": sys.executable,
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_runtime": torch.version.cuda,
        "transformers": transformers.__version__,
        "datasets": distribution_version("datasets"),
        "tokenizers": distribution_version("tokenizers"),
        "safetensors": distribution_version("safetensors"),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": distribution_version("scikit-learn"),
        "cuda": json_safe(cuda_info),
        "cublas_workspace_config": os.environ.get("CUBLAS_WORKSPACE_CONFIG"),
        "python_hash_seed_environment": os.environ.get("PYTHONHASHSEED"),
        "tokenizers_parallelism": os.environ.get("TOKENIZERS_PARALLELISM"),
    }


# ---------------------------------------------------------------------------
# Data loading and tokenization.
# ---------------------------------------------------------------------------
def load_corrected_split(
    path: Path,
    *,
    expected_partition: str,
    schema: SplitSchema,
) -> pd.DataFrame:
    frame = pd.read_csv(path, keep_default_na=False)
    required_columns = {
        schema.record_id,
        schema.text,
        schema.label,
        schema.text_sha256,
        schema.assigned_partition,
    }
    missing_columns = sorted(required_columns.difference(frame.columns))
    if missing_columns:
        raise ValueError(
            f"{path.name} is missing columns: {', '.join(missing_columns)}"
        )

    output = frame.loc[
        :,
        [
            schema.record_id,
            schema.text,
            schema.label,
            schema.text_sha256,
            schema.assigned_partition,
        ],
    ].copy()
    output[schema.record_id] = output[schema.record_id].astype(str)
    output[schema.text] = output[schema.text].astype(str)
    output[schema.text_sha256] = output[schema.text_sha256].astype(str)
    output[schema.label] = pd.to_numeric(
        output[schema.label], errors="raise"
    ).astype(np.int64)

    if output[schema.record_id].duplicated().any():
        raise ValueError(f"Duplicate record IDs found in {path.name}.")
    if output[schema.text_sha256].duplicated().any():
        # Duplicate text groups are kept within one partition and may legitimately
        # contain multiple records. Their presence is therefore recorded, not rejected.
        pass
    if output[schema.text].str.len().eq(0).any():
        raise ValueError(f"Empty sentences found in {path.name}.")
    if not set(output[schema.label].unique()).issubset({0, 1}):
        raise ValueError(f"Non-binary labels found in {path.name}.")
    if set(output[schema.assigned_partition].unique()) != {expected_partition}:
        raise ValueError(
            f"Unexpected assigned_partition values in {path.name}: "
            f"{sorted(output[schema.assigned_partition].unique())}"
        )

    return output.reset_index(drop=True)


def make_probe_frame(
    target_train: pd.DataFrame,
    *,
    batch_size: int,
    seed: int,
    schema: SplitSchema,
) -> pd.DataFrame:
    if batch_size != 16:
        raise ValueError("The probe batch size must be 16.")

    per_class_per_gpu = batch_size // (2 * 2)
    generator = np.random.default_rng(seed)
    class_frames: dict[int, pd.DataFrame] = {}

    for label in (0, 1):
        candidates = target_train.loc[target_train[schema.label] == label]
        if len(candidates) < 2 * per_class_per_gpu:
            raise ValueError(f"Insufficient class-{label} records for probe sampling.")
        selected_indices = generator.choice(
            candidates.index.to_numpy(),
            size=2 * per_class_per_gpu,
            replace=False,
        )
        class_frames[label] = candidates.loc[selected_indices].reset_index(drop=True)

    first_gpu_chunk = pd.concat(
        [
            class_frames[0].iloc[:per_class_per_gpu],
            class_frames[1].iloc[:per_class_per_gpu],
        ],
        ignore_index=True,
    ).sample(frac=1.0, random_state=seed)

    second_gpu_chunk = pd.concat(
        [
            class_frames[0].iloc[per_class_per_gpu:],
            class_frames[1].iloc[per_class_per_gpu:],
        ],
        ignore_index=True,
    ).sample(frac=1.0, random_state=seed + 1)

    probe_frame = pd.concat(
        [first_gpu_chunk, second_gpu_chunk],
        ignore_index=True,
    )
    if probe_frame[schema.label].value_counts().to_dict() != {0: 8, 1: 8}:
        raise RuntimeError("Probe batch is not class balanced.")
    return probe_frame


def tokenize_frame(
    frame: pd.DataFrame,
    *,
    tokenizer: Any,
    config: TrainingConfig,
    schema: SplitSchema,
    chunk_size: int = 2048,
) -> EncodedSST2Dataset:
    input_id_chunks: list[torch.Tensor] = []
    attention_mask_chunks: list[torch.Tensor] = []

    texts = frame[schema.text].tolist()
    for start in range(0, len(texts), chunk_size):
        stop = min(start + chunk_size, len(texts))
        encoded = tokenizer(
            texts[start:stop],
            padding=config.tokenizer_padding,
            truncation=config.tokenizer_truncation,
            max_length=config.max_length,
            return_tensors="pt",
        )
        input_id_chunks.append(encoded["input_ids"].to(dtype=torch.long))
        attention_mask_chunks.append(
            encoded["attention_mask"].to(dtype=torch.long)
        )

    input_ids = torch.cat(input_id_chunks, dim=0)
    attention_mask = torch.cat(attention_mask_chunks, dim=0)
    labels = torch.tensor(
        frame[schema.label].to_numpy(dtype=np.int64),
        dtype=torch.long,
    )

    if input_ids.shape != (len(frame), config.max_length):
        raise RuntimeError(
            f"Unexpected tokenized shape {tuple(input_ids.shape)}; "
            f"expected {(len(frame), config.max_length)}."
        )

    return EncodedSST2Dataset(
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        record_ids=frame[schema.record_id].astype(str).tolist(),
        text_hashes=frame[schema.text_sha256].astype(str).tolist(),
    )


def collate_encoded_batch(items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    return {
        "input_ids": torch.stack([item["input_ids"] for item in items]),
        "attention_mask": torch.stack(
            [item["attention_mask"] for item in items]
        ),
        "labels": torch.stack([item["labels"] for item in items]),
        "record_id": [str(item["record_id"]) for item in items],
        "text_sha256": [str(item["text_sha256"]) for item in items],
    }


def make_loader(
    dataset: Dataset[dict[str, Any]],
    *,
    batch_size: int,
    shuffle: bool,
    seed: int,
    num_workers: int,
) -> DataLoader[dict[str, Any]]:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        generator=generator,
        collate_fn=collate_encoded_batch,
        persistent_workers=False,
    )


def move_batch_to_primary(batch: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "input_ids": batch["input_ids"].to(
            PRIMARY_DEVICE, non_blocking=True
        ),
        "attention_mask": batch["attention_mask"].to(
            PRIMARY_DEVICE, non_blocking=True
        ),
        "labels": batch["labels"].to(PRIMARY_DEVICE, non_blocking=True),
        "record_id": list(batch["record_id"]),
        "text_sha256": list(batch["text_sha256"]),
    }


# ---------------------------------------------------------------------------
# Model, optimizer, AMP, and checkpoint utilities.
# ---------------------------------------------------------------------------
def load_real_model_and_tokenizer(
    config: TrainingConfig,
    *,
    local_files_only: bool,
) -> tuple[Any, nn.DataParallel, dict[str, Any]]:
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        revision=config.model_revision,
        use_fast=True,
        local_files_only=local_files_only,
        trust_remote_code=False,
    )

    base_hf_model = AutoModelForSequenceClassification.from_pretrained(
        config.model_name,
        revision=config.model_revision,
        num_labels=config.num_labels,
        id2label={0: "negative", 1: "positive"},
        label2id={"negative": 0, "positive": 1},
        use_safetensors=True,
        local_files_only=local_files_only,
        trust_remote_code=False,
        attn_implementation="eager",
    )
    base_hf_model.train()

    resolved_commit = getattr(base_hf_model.config, "_commit_hash", None)
    if resolved_commit is None:
        resolved_commit = tokenizer.init_kwargs.get("_commit_hash")

    wrapped_module = DistilBertWithDeviceMarkers(base_hf_model)
    wrapped_module.to(PRIMARY_DEVICE)

    model = nn.DataParallel(
        wrapped_module,
        device_ids=SELECTED_GPU_IDS,
        output_device=0,
        dim=0,
    )

    metadata = {
        "model_name": config.model_name,
        "requested_revision": config.model_revision,
        "resolved_commit_hash": resolved_commit,
        "model_class": type(base_hf_model).__name__,
        "tokenizer_class": type(tokenizer).__name__,
        "fast_tokenizer": bool(getattr(tokenizer, "is_fast", False)),
        "num_parameters": int(
            sum(parameter.numel() for parameter in base_hf_model.parameters())
        ),
        "num_trainable_parameters": int(
            sum(
                parameter.numel()
                for parameter in base_hf_model.parameters()
                if parameter.requires_grad
            )
        ),
        "config": base_hf_model.config.to_dict(),
    }
    return tokenizer, model, metadata


def unwrap_hf_model(model: nn.Module) -> Any:
    module = model.module if isinstance(model, nn.DataParallel) else model
    if not isinstance(module, DistilBertWithDeviceMarkers):
        raise TypeError(f"Unexpected model wrapper: {type(module).__name__}")
    return module.model


def create_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.AdamW:
    decay_parameters: list[nn.Parameter] = []
    no_decay_parameters: list[nn.Parameter] = []

    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.endswith("bias") or "LayerNorm.weight" in name:
            no_decay_parameters.append(parameter)
        else:
            decay_parameters.append(parameter)

    parameter_groups = [
        {"params": decay_parameters, "weight_decay": config.weight_decay},
        {"params": no_decay_parameters, "weight_decay": 0.0},
    ]

    try:
        optimizer = torch.optim.AdamW(
            parameter_groups,
            lr=config.learning_rate,
            betas=(config.adam_beta1, config.adam_beta2),
            eps=config.adam_epsilon,
            fused=True,
        )
    except Exception as error:
        raise RuntimeError(
            "Fused AdamW could not be created. The script will not silently "
            "change optimizers."
        ) from error

    return optimizer


def make_grad_scaler(precision: str) -> torch.amp.GradScaler:
    return torch.amp.GradScaler("cuda", enabled=(precision == "fp16"))


def autocast_context(precision: str) -> contextlib.AbstractContextManager[Any]:
    return torch.amp.autocast(
        device_type="cuda",
        dtype=torch.float16,
        enabled=(precision == "fp16"),
    )


def gradients_are_finite(model: nn.Module) -> bool:
    found_gradient = False
    for parameter in model.parameters():
        if parameter.grad is None:
            continue
        found_gradient = True
        if not torch.isfinite(parameter.grad).all().item():
            return False
    return found_gradient


def classifier_parameter_snapshot(model: nn.Module) -> tuple[str, torch.Tensor]:
    hf_model = unwrap_hf_model(model)
    for name, parameter in hf_model.named_parameters():
        if name == "classifier.weight":
            return name, parameter.detach().float().cpu().clone()
    raise RuntimeError("DistilBERT classifier.weight was not found.")


def current_classifier_parameter(model: nn.Module) -> torch.Tensor:
    hf_model = unwrap_hf_model(model)
    return hf_model.classifier.weight.detach().float().cpu().clone()


def synchronize_selected_gpus() -> None:
    for device_index in SELECTED_GPU_IDS:
        torch.cuda.synchronize(device_index)


def reset_peak_memory() -> None:
    for device_index in SELECTED_GPU_IDS:
        torch.cuda.reset_peak_memory_stats(device_index)


def memory_report() -> dict[str, Any]:
    output: dict[str, Any] = {}
    for device_index in SELECTED_GPU_IDS:
        output[str(device_index)] = {
            "allocated_bytes": int(torch.cuda.memory_allocated(device_index)),
            "reserved_bytes": int(torch.cuda.memory_reserved(device_index)),
            "peak_allocated_bytes": int(
                torch.cuda.max_memory_allocated(device_index)
            ),
            "peak_reserved_bytes": int(
                torch.cuda.max_memory_reserved(device_index)
            ),
        }
    return output


def amp_backward_and_step(
    *,
    loss: torch.Tensor,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.amp.GradScaler,
    precision: str,
    max_gradient_norm: float,
) -> dict[str, Any]:
    optimizer.zero_grad(set_to_none=True)

    if precision == "fp16":
        scale_before = float(scaler.get_scale())
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
    else:
        scale_before = 1.0
        loss.backward()

    finite_before_clip = gradients_are_finite(model)
    gradient_norm_tensor = torch.nn.utils.clip_grad_norm_(
        model.parameters(),
        max_norm=max_gradient_norm,
    )
    gradient_norm = float(gradient_norm_tensor.detach().float().cpu())

    if not finite_before_clip or not math.isfinite(gradient_norm):
        raise FloatingPointError("Non-finite gradients were detected.")

    if precision == "fp16":
        scaler.step(optimizer)
        scaler.update()
        scale_after = float(scaler.get_scale())
        optimizer_step_was_skipped = scale_after < scale_before
    else:
        optimizer.step()
        scale_after = 1.0
        optimizer_step_was_skipped = False

    if optimizer_step_was_skipped:
        raise FloatingPointError(
            "GradScaler skipped the optimizer step because non-finite values were found."
        )

    scheduler.step()
    return {
        "gradient_norm_before_clip": gradient_norm,
        "gradients_finite": True,
        "optimizer_step_completed": True,
        "scheduler_step_completed": True,
        "grad_scale_before": scale_before,
        "grad_scale_after": scale_after,
        "optimizer_step_was_skipped": False,
    }


def capture_rng_state() -> dict[str, Any]:
    return {
        "python_random_state": random.getstate(),
        "numpy_random_state": np.random.get_state(),
        "torch_cpu_rng_state": torch.get_rng_state(),
        "torch_cuda_rng_state_all": torch.cuda.get_rng_state_all(),
    }


def restore_rng_state(state: Mapping[str, Any]) -> None:
    random.setstate(state["python_random_state"])
    np.random.set_state(state["numpy_random_state"])
    torch.set_rng_state(state["torch_cpu_rng_state"])
    torch.cuda.set_rng_state_all(state["torch_cuda_rng_state_all"])


def atomic_torch_save(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    torch.save(dict(payload), temporary_path)
    os.replace(temporary_path, path)


def save_checkpoint(
    *,
    path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.amp.GradScaler,
    epoch: int,
    global_step: int,
    config: TrainingConfig,
    mode: str,
    precision: str,
    run_id: str,
    provenance: Mapping[str, Any],
) -> None:
    hf_model = unwrap_hf_model(model)
    payload = {
        "checkpoint_version": 1,
        "created_utc": utc_now_iso(),
        "mode": mode,
        "precision": precision,
        "run_id": run_id,
        "epoch": epoch,
        "global_step": global_step,
        "config": asdict(config),
        "provenance": dict(provenance),
        "model_state_dict": hf_model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
        "rng_state": capture_rng_state(),
    }
    atomic_torch_save(payload, path)


def load_checkpoint(
    *,
    checkpoint_path: Path,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    scaler: torch.amp.GradScaler,
    config: TrainingConfig,
    precision: str,
) -> tuple[int, int]:
    checkpoint = torch.load(
        checkpoint_path,
        map_location=PRIMARY_DEVICE,
        weights_only=False,
    )
    if checkpoint.get("config") != asdict(config):
        raise RuntimeError("Checkpoint configuration does not match this run.")
    if checkpoint.get("precision") != precision:
        raise RuntimeError("Checkpoint precision does not match this run.")

    unwrap_hf_model(model).load_state_dict(checkpoint["model_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    scaler.load_state_dict(checkpoint["scaler_state_dict"])
    restore_rng_state(checkpoint["rng_state"])

    completed_epoch = int(checkpoint["epoch"])
    global_step = int(checkpoint["global_step"])
    return completed_epoch + 1, global_step


# ---------------------------------------------------------------------------
# Evaluation and reporting.
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate_model(
    *,
    model: nn.Module,
    loader: DataLoader[dict[str, Any]],
    precision: str,
    max_batches: int | None,
) -> tuple[dict[str, Any], pd.DataFrame, list[int]]:
    model.eval()

    all_labels: list[int] = []
    all_predictions: list[int] = []
    all_losses: list[float] = []
    all_probabilities: list[list[float]] = []
    all_record_ids: list[str] = []
    all_text_hashes: list[str] = []
    all_markers: list[int] = []

    for batch_index, cpu_batch in enumerate(loader):
        if max_batches is not None and batch_index >= max_batches:
            break

        batch = move_batch_to_primary(cpu_batch)
        with autocast_context(precision):
            logits, markers = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
            )
            per_record_losses = F.cross_entropy(
                logits.float(),
                batch["labels"],
                reduction="none",
            )

        probabilities = torch.softmax(logits.float(), dim=-1)
        predictions = probabilities.argmax(dim=-1)

        all_labels.extend(batch["labels"].detach().cpu().tolist())
        all_predictions.extend(predictions.detach().cpu().tolist())
        all_losses.extend(per_record_losses.detach().cpu().tolist())
        all_probabilities.extend(probabilities.detach().cpu().tolist())
        all_record_ids.extend(batch["record_id"])
        all_text_hashes.extend(batch["text_sha256"])
        all_markers.extend(markers.detach().cpu().tolist())

    if not all_labels:
        raise RuntimeError("Evaluation produced no records.")

    accuracy = float(accuracy_score(all_labels, all_predictions))
    macro_f1 = float(
        f1_score(
            all_labels,
            all_predictions,
            labels=[0, 1],
            average="macro",
            zero_division=0,
        )
    )
    mean_loss = float(np.mean(all_losses))

    record_frame = pd.DataFrame(
        {
            "record_id": all_record_ids,
            "text_sha256": all_text_hashes,
            "label": all_labels,
            "prediction": all_predictions,
            "probability_0": [row[0] for row in all_probabilities],
            "probability_1": [row[1] for row in all_probabilities],
            "loss": all_losses,
        }
    )

    metrics = {
        "record_count": len(all_labels),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "cross_entropy_loss": mean_loss,
    }
    model.train()
    return metrics, record_frame, all_markers


def save_dataframe_atomic(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = path.with_name(path.name + ".tmp")
    frame.to_csv(temporary_path, index=False)
    os.replace(temporary_path, path)


def write_run_manifest(run_directory: Path) -> dict[str, Any]:
    files: list[dict[str, Any]] = []
    for path in sorted(run_directory.rglob("*")):
        if not path.is_file() or path.name.endswith(".tmp"):
            continue
        files.append(
            {
                "relative_path": str(path.relative_to(run_directory)),
                "size_bytes": path.stat().st_size,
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
    atomic_write_json(run_directory / "artifact_manifest.json", manifest)
    return manifest


# ---------------------------------------------------------------------------
# Probe mode.
# ---------------------------------------------------------------------------
def run_probe(
    *,
    args: argparse.Namespace,
    config: TrainingConfig,
    paths: ProjectPaths,
    provenance: Mapping[str, Any],
    cuda_info: Mapping[str, Any],
) -> Path:
    report_path = (
        paths.probes_directory / "sst2_distilbert_dataparallel_probe.json"
    )
    ensure_empty_or_authorized(report_path, args.overwrite)

    started = time.perf_counter()
    schema = SplitSchema()
    base_report: dict[str, Any] = {
        "test": "sst2_real_distilbert_dataparallel_probe",
        "status": "running",
        "mode": "probe",
        "created_utc": utc_now_iso(),
        "precision": args.precision,
        "configuration": asdict(config),
        "environment": runtime_environment(cuda_info),
        "provenance": dict(provenance),
        "report_path": str(report_path),
    }

    try:
        target_train = load_corrected_split(
            paths.target_train_csv,
            expected_partition="target_train",
            schema=schema,
        )
        probe_frame = make_probe_frame(
            target_train,
            batch_size=config.global_train_batch_size,
            seed=config.seed,
            schema=schema,
        )

        tokenizer, model, model_metadata = load_real_model_and_tokenizer(
            config,
            local_files_only=args.local_files_only,
        )
        encoded_probe = tokenizer(
            probe_frame[schema.text].tolist(),
            padding=config.tokenizer_padding,
            truncation=config.tokenizer_truncation,
            max_length=config.max_length,
            return_tensors="pt",
        )
        input_ids = encoded_probe["input_ids"].to(PRIMARY_DEVICE)
        attention_mask = encoded_probe["attention_mask"].to(PRIMARY_DEVICE)
        labels = torch.tensor(
            probe_frame[schema.label].to_numpy(dtype=np.int64),
            dtype=torch.long,
            device=PRIMARY_DEVICE,
        )

        optimizer = create_optimizer(model, config)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=config.warmup_steps,
            num_training_steps=1,
        )
        scaler = make_grad_scaler(args.precision)

        parameter_name, parameter_before = classifier_parameter_snapshot(model)
        reset_peak_memory()
        model.train()

        with autocast_context(args.precision):
            logits, markers = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
            )
            loss = F.cross_entropy(logits.float(), labels)

        if not torch.isfinite(logits).all().item():
            raise FloatingPointError("Probe logits are non-finite.")
        if not torch.isfinite(loss).item():
            raise FloatingPointError("Probe loss is non-finite.")

        step_report = amp_backward_and_step(
            loss=loss,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            precision=args.precision,
            max_gradient_norm=config.max_gradient_norm,
        )
        synchronize_selected_gpus()

        parameter_after = current_classifier_parameter(model)
        parameter_change = float(
            torch.max(torch.abs(parameter_after - parameter_before)).item()
        )
        marker_values = [int(value) for value in markers.detach().cpu().tolist()]
        marker_counts = {
            str(device_index): marker_values.count(device_index)
            for device_index in SELECTED_GPU_IDS
        }

        checks = {
            "real_distilbert_loaded": (
                model_metadata["model_class"]
                == "DistilBertForSequenceClassification"
            ),
            "two_logical_cuda_devices_visible": (
                torch.cuda.device_count() == 2
            ),
            "both_gpus_executed_forward": set(marker_values) == {0, 1},
            "batch_split_evenly": marker_counts == {"0": 8, "1": 8},
            "logits_shape_correct": tuple(logits.shape) == (16, 2),
            "logits_finite": bool(torch.isfinite(logits).all().item()),
            "loss_finite": bool(torch.isfinite(loss).item()),
            "backward_completed": True,
            "gradients_finite": bool(step_report["gradients_finite"]),
            "optimizer_step_completed": bool(
                step_report["optimizer_step_completed"]
            ),
            "scheduler_step_completed": bool(
                step_report["scheduler_step_completed"]
            ),
            "parameters_changed": parameter_change > 0.0,
        }
        passed = all(checks.values())

        report = {
            **base_report,
            "status": "passed" if passed else "failed",
            "completed_utc": utc_now_iso(),
            "elapsed_seconds": time.perf_counter() - started,
            "model": model_metadata,
            "probe_batch": {
                "global_batch_size": 16,
                "class_counts": {
                    str(key): int(value)
                    for key, value in probe_frame[schema.label]
                    .value_counts()
                    .sort_index()
                    .to_dict()
                    .items()
                },
                "record_ids": probe_frame[schema.record_id].tolist(),
                "text_sha256": probe_frame[schema.text_sha256].tolist(),
                "labels": probe_frame[schema.label].astype(int).tolist(),
                "input_shape": list(input_ids.shape),
            },
            "forward": {
                "device_markers": marker_values,
                "samples_per_gpu": marker_counts,
                "logits_shape": list(logits.shape),
                "loss": float(loss.detach().float().cpu()),
            },
            "optimization": {
                **step_report,
                "tracked_parameter": parameter_name,
                "tracked_parameter_max_abs_change": parameter_change,
                "learning_rate_after_step": float(
                    optimizer.param_groups[0]["lr"]
                ),
            },
            "gpu_memory": memory_report(),
            "checks": checks,
        }
        atomic_write_json(report_path, json_safe(report))

        print(f"Probe status: {report['status'].upper()}")
        print(f"Device markers: {marker_values}")
        print(f"Samples per GPU: {marker_counts}")
        print(f"Loss: {report['forward']['loss']:.6f}")
        print(f"Tracked parameter max change: {parameter_change:.10f}")
        print(f"Report: {report_path}")

        if not passed:
            raise RuntimeError("One or more probe checks failed.")
        return report_path

    except Exception as error:
        failure_report = {
            **base_report,
            "status": "failed",
            "completed_utc": utc_now_iso(),
            "elapsed_seconds": time.perf_counter() - started,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "traceback": traceback.format_exc(),
        }
        atomic_write_json(report_path, json_safe(failure_report))
        raise


# ---------------------------------------------------------------------------
# Tiny-train and full-train modes.
# ---------------------------------------------------------------------------
def default_run_id(mode: str, precision: str, epochs: int, seed: int) -> str:
    if mode == "tiny-train":
        return f"tiny_train_{precision}_seed{seed}"
    return f"sst2_distilbert_e{epochs}_{precision}_seed{seed}"


def train_one_mode(
    *,
    args: argparse.Namespace,
    config: TrainingConfig,
    paths: ProjectPaths,
    provenance: Mapping[str, Any],
    cuda_info: Mapping[str, Any],
) -> Path:
    mode = str(args.mode)
    run_id = args.run_id or default_run_id(
        mode, args.precision, args.epochs, config.seed
    )
    run_root = (
        paths.tiny_runs_directory if mode == "tiny-train" else paths.runs_directory
    ) / run_id
    ensure_empty_or_authorized(run_root, args.overwrite)
    run_root.mkdir(parents=True, exist_ok=False)

    run_log_path = run_root / "run.log"
    status_path = run_root / "run_status.json"
    history_path = run_root / "training_history.json"
    validation_outputs_path = run_root / "model_validation_record_outputs.csv"
    final_model_directory = run_root / "final_model"
    checkpoint_directory = run_root / "checkpoints"
    checkpoint_directory.mkdir(parents=True, exist_ok=True)

    started = time.perf_counter()
    schema = SplitSchema()
    log_lines: list[str] = []

    def log(message: str) -> None:
        timestamped = f"[{utc_now_iso()}] {message}"
        print(timestamped, flush=True)
        log_lines.append(timestamped)
        atomic_write_text(run_log_path, "\n".join(log_lines) + "\n")

    initial_status = {
        "status": "running",
        "mode": mode,
        "run_id": run_id,
        "created_utc": utc_now_iso(),
        "precision": args.precision,
        "epochs": args.epochs,
        "configuration": asdict(config),
        "provenance": dict(provenance),
        "environment": runtime_environment(cuda_info),
    }
    atomic_write_json(status_path, json_safe(initial_status))

    try:
        target_train = load_corrected_split(
            paths.target_train_csv,
            expected_partition="target_train",
            schema=schema,
        )
        model_validation = load_corrected_split(
            paths.model_validation_csv,
            expected_partition="model_validation",
            schema=schema,
        )
        log(
            f"Loaded target_train={len(target_train)} and "
            f"model_validation={len(model_validation)} records."
        )

        tokenizer, model, model_metadata = load_real_model_and_tokenizer(
            config,
            local_files_only=args.local_files_only,
        )
        log(
            f"Loaded {model_metadata['model_class']} from {config.model_name}; "
            f"resolved commit={model_metadata['resolved_commit_hash']}."
        )

        train_dataset = tokenize_frame(
            target_train,
            tokenizer=tokenizer,
            config=config,
            schema=schema,
        )
        validation_dataset = tokenize_frame(
            model_validation,
            tokenizer=tokenizer,
            config=config,
            schema=schema,
        )
        log("Tokenization completed with fixed length 128.")

        train_loader = make_loader(
            train_dataset,
            batch_size=config.global_train_batch_size,
            shuffle=True,
            seed=config.seed,
            num_workers=config.num_workers,
        )
        validation_loader = make_loader(
            validation_dataset,
            batch_size=config.global_eval_batch_size,
            shuffle=False,
            seed=config.seed,
            num_workers=config.num_workers,
        )

        full_train_steps_per_epoch = math.ceil(
            len(train_dataset) / config.global_train_batch_size
        )
        if mode == "tiny-train":
            max_train_batches = (
                args.max_train_batches
                if args.max_train_batches is not None
                else 2
            )
            max_eval_batches = (
                args.max_eval_batches if args.max_eval_batches is not None else 1
            )
            train_steps_per_epoch = min(
                full_train_steps_per_epoch, max_train_batches
            )
        else:
            max_train_batches = args.max_train_batches
            max_eval_batches = args.max_eval_batches
            train_steps_per_epoch = (
                full_train_steps_per_epoch
                if max_train_batches is None
                else min(full_train_steps_per_epoch, max_train_batches)
            )

        total_training_steps = train_steps_per_epoch * args.epochs
        if total_training_steps <= 0:
            raise ValueError("The run has zero optimizer steps.")

        optimizer = create_optimizer(model, config)
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=config.warmup_steps,
            num_training_steps=total_training_steps,
        )
        scaler = make_grad_scaler(args.precision)

        start_epoch = 1
        global_step = 0
        if args.resume_from is not None:
            start_epoch, global_step = load_checkpoint(
                checkpoint_path=args.resume_from,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                config=config,
                precision=args.precision,
            )
            log(
                f"Resumed from {args.resume_from}; next epoch={start_epoch}, "
                f"global_step={global_step}."
            )

        history: list[dict[str, Any]] = []
        all_training_device_markers: set[int] = set()
        reset_peak_memory()

        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            epoch_started = time.perf_counter()
            epoch_losses: list[float] = []
            epoch_gradient_norms: list[float] = []
            epoch_amp_retry_count = 0
            epoch_min_successful_grad_scale = float(scaler.get_scale())
            epoch_marker_counts = {"0": 0, "1": 0}

            for batch_index, cpu_batch in enumerate(train_loader):
                if max_train_batches is not None and batch_index >= max_train_batches:
                    break

                batch = move_batch_to_primary(cpu_batch)

                # Preserve the random state so an FP16 overflow retry uses
                # the same batch and the same dropout pattern.
                batch_rng_state = capture_rng_state()
                amp_retry_count = 0

                while True:
                    if amp_retry_count > 0:
                        restore_rng_state(batch_rng_state)

                    with autocast_context(args.precision):
                        logits, markers = model(
                            input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                        )
                        loss = F.cross_entropy(
                            logits.float(),
                            batch["labels"],
                        )

                    if not torch.isfinite(loss).item():
                        raise FloatingPointError(
                            f"Non-finite loss at epoch {epoch}, "
                            f"batch {batch_index}."
                        )

                    try:
                        step_report = amp_backward_and_step(
                            loss=loss,
                            model=model,
                            optimizer=optimizer,
                            scheduler=scheduler,
                            scaler=scaler,
                            precision=args.precision,
                            max_gradient_norm=config.max_gradient_norm,
                        )
                        break

                    except FloatingPointError as error:
                        is_retryable_fp16_overflow = (
                                args.precision == "fp16"
                                and str(error)
                                == "Non-finite gradients were detected."
                        )

                        if not is_retryable_fp16_overflow:
                            raise

                        scale_before_retry = float(
                            scaler.get_scale()
                        )

                        optimizer.zero_grad(
                            set_to_none=True
                        )

                        next_scale = max(
                            scale_before_retry * 0.5,
                            config.amp_min_grad_scale,
                        )

                        # Reset GradScaler for a new attempt on the same batch.
                        scaler.update(
                            new_scale=next_scale
                        )

                        amp_retry_count += 1

                        log(
                            f"FP16 gradient overflow at epoch {epoch}, "
                            f"batch {batch_index}; "
                            f"retry={amp_retry_count}/"
                            f"{config.amp_max_retries_per_batch}, "
                            f"grad_scale={scale_before_retry:.1f}"
                            f"->{next_scale:.1f}."
                        )

                        del logits, markers, loss

                        if (
                                amp_retry_count
                                > config.amp_max_retries_per_batch
                        ):
                            raise FloatingPointError(
                                "FP16 gradients remained non-finite after "
                                f"{config.amp_max_retries_per_batch} "
                                "same-batch retries."
                            ) from error

                step_report["amp_retry_count"] = (
                    amp_retry_count
                )

                epoch_amp_retry_count += (
                    amp_retry_count
                )

                epoch_min_successful_grad_scale = min(
                    epoch_min_successful_grad_scale,
                    float(
                        step_report[
                            "grad_scale_before"
                        ]
                    ),
                )

                global_step += 1

                epoch_losses.append(
                    float(
                        loss.detach()
                        .float()
                        .cpu()
                    )
                )

                epoch_gradient_norms.append(
                    float(
                        step_report[
                            "gradient_norm_before_clip"
                        ]
                    )
                )

                marker_values = [
                    int(value) for value in markers.detach().cpu().tolist()
                ]
                all_training_device_markers.update(marker_values)
                for device_index in SELECTED_GPU_IDS:
                    epoch_marker_counts[str(device_index)] += marker_values.count(
                        device_index
                    )

            synchronize_selected_gpus()
            validation_metrics, validation_frame, validation_markers = evaluate_model(
                model=model,
                loader=validation_loader,
                precision=args.precision,
                max_batches=max_eval_batches,
            )
            validation_marker_set = set(int(value) for value in validation_markers)

            epoch_record = {
                "epoch": epoch,
                "global_step": global_step,
                "optimizer_steps_this_epoch": len(epoch_losses),
                "mean_training_loss": float(np.mean(epoch_losses)),
                "mean_gradient_norm_before_clip": float(
                    np.mean(epoch_gradient_norms)
                ),
                "amp_retry_count": int(
                    epoch_amp_retry_count
                ),
                "minimum_successful_grad_scale": float(
                    epoch_min_successful_grad_scale
                ),
                "learning_rate_after_epoch": float(
                    optimizer.param_groups[0]["lr"]
                ),
                "training_device_marker_counts": epoch_marker_counts,
                "validation_device_markers": sorted(validation_marker_set),
                "validation": validation_metrics,
                "elapsed_seconds": time.perf_counter() - epoch_started,
                "gpu_memory": memory_report(),
            }
            history.append(epoch_record)
            atomic_write_json(history_path, {"epochs": history})
            save_dataframe_atomic(validation_frame, validation_outputs_path)

            checkpoint_path = checkpoint_directory / f"epoch_{epoch}.pt"
            save_checkpoint(
                path=checkpoint_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                epoch=epoch,
                global_step=global_step,
                config=config,
                mode=mode,
                precision=args.precision,
                run_id=run_id,
                provenance=provenance,
            )

            log(
                f"Epoch {epoch}/{args.epochs}: "
                f"train_loss={epoch_record['mean_training_loss']:.6f}, "
                f"validation_loss={validation_metrics['cross_entropy_loss']:.6f}, "
                f"validation_accuracy={validation_metrics['accuracy']:.6f}, "
                f"validation_macro_f1={validation_metrics['macro_f1']:.6f}, "
                f"amp_retries={epoch_amp_retry_count}, "
                f"minimum_successful_grad_scale="
                f"{epoch_min_successful_grad_scale:.1f}, "
                f"training_markers={epoch_marker_counts}."
            )

        if all_training_device_markers != {0, 1}:
            raise RuntimeError(
                "Training did not produce device markers from both GPU 0 and GPU 1."
            )

        hf_model = unwrap_hf_model(model)
        final_model_directory.mkdir(parents=True, exist_ok=False)
        hf_model.save_pretrained(final_model_directory)
        tokenizer.save_pretrained(final_model_directory)

        final_model_files = sorted(
            str(path.relative_to(run_root))
            for path in final_model_directory.rglob("*")
            if path.is_file()
        )
        completed_status = {
            **initial_status,
            "status": "passed",
            "completed_utc": utc_now_iso(),
            "elapsed_seconds": time.perf_counter() - started,
            "model": model_metadata,
            "data": {
                "target_train_records": len(target_train),
                "model_validation_records": len(model_validation),
                "target_train_csv": str(paths.target_train_csv),
                "model_validation_csv": str(paths.model_validation_csv),
                "final_utility_test_accessed": False,
                "attack_calibration_manifest_accessed": False,
                "attack_test_manifest_accessed": False,
            },
            "training": {
                "epochs_completed": len(history),
                "global_step": global_step,
                "all_training_device_markers": sorted(
                    all_training_device_markers
                ),
                "history_path": str(history_path),
                "checkpoint_directory": str(checkpoint_directory),
                "validation_outputs_path": str(validation_outputs_path),
                "final_model_directory": str(final_model_directory),
                "final_model_files": final_model_files,
                "final_model_selection_policy": "final_epoch_model",
            },
            "checks": {
                "both_gpus_used_by_real_model": (
                    all_training_device_markers == {0, 1}
                ),
                "final_epoch_model_saved": final_model_directory.exists(),
                "validation_outputs_saved": validation_outputs_path.exists(),
                "history_saved": history_path.exists(),
                "protected_final_utility_test_not_loaded": True,
                "protected_attack_manifests_not_loaded": True,
            },
        }
        atomic_write_json(status_path, json_safe(completed_status))

        # Finalize run.log before calculating artifact hashes.
        log("Run completed. status=PASSED.")

        # The manifest now hashes the final versions of all run artifacts,
        # including the completed run.log.
        manifest = write_run_manifest(run_root)

        # Display the bundle hash without modifying any file inside run_root
        # after the manifest has been created.
        print(
            "Artifact manifest completed. "
            f"bundle_sha256={manifest['bundle_sha256']}",
            flush=True,
        )

        return status_path

    except Exception as error:
        failure_status = {
            **initial_status,
            "status": "failed",
            "completed_utc": utc_now_iso(),
            "elapsed_seconds": time.perf_counter() - started,
            "error_type": type(error).__name__,
            "error_message": str(error),
            "traceback": traceback.format_exc(),
        }
        atomic_write_json(status_path, json_safe(failure_status))
        log(f"Run failed: {type(error).__name__}: {error}")
        raise


# ---------------------------------------------------------------------------
# Command-line interface.
# ---------------------------------------------------------------------------
def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Train or validate SST-2 DistilBERT using one-process, two-GPU "
            "torch.nn.DataParallel on native Windows."
        )
    )
    parser.add_argument(
        "--mode",
        choices=("probe", "tiny-train", "train"),
        default="probe",
        help="Execution mode. Defaults to probe.",
    )
    parser.add_argument(
        "--precision",
        choices=("fp32", "fp16"),
        default="fp32",
        help="Training precision. The reported runs used fp16; the probe ran in fp32.",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=1,
        help="Number of epochs. Full train mode permits only 1, 2, or 3.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (42 in the reported runs).",
    )
    parser.add_argument(
        "--model-name",
        default="distilbert-base-uncased",
        help="Pretrained model name or local path.",
    )
    parser.add_argument(
        "--model-revision",
        default="main",
        help="Hugging Face branch, tag, or commit hash.",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional run identifier for tiny-train or train mode.",
    )
    parser.add_argument(
        "--max-train-batches",
        type=int,
        default=None,
        help=(
            "Optional training-batch cap. Tiny-train defaults to 2. "
            "Unset in the reported runs."
        ),
    )
    parser.add_argument(
        "--max-eval-batches",
        type=int,
        default=None,
        help=(
            "Optional validation-batch cap. Tiny-train defaults to 1. "
            "Unset in the reported runs."
        ),
    )
    parser.add_argument(
        "--resume-from",
        type=Path,
        default=None,
        help="Optional checkpoint path for tiny-train or train mode.",
    )
    parser.add_argument(
        "--local-files-only",
        action="store_true",
        help="Use only locally cached Hugging Face files.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Explicitly replace an existing probe or run output.",
    )
    return parser.parse_args(argv)


def validate_cli(args: argparse.Namespace) -> None:
    if args.epochs <= 0:
        raise ValueError("--epochs must be positive.")
    if args.mode == "train" and args.epochs not in APPROVED_EPOCHS:
        raise ValueError("Full train mode permits only 1, 2, or 3 epochs.")
    if args.mode == "probe" and args.resume_from is not None:
        raise ValueError("Probe mode does not support --resume-from.")
    if args.mode == "probe" and (
        args.max_train_batches is not None or args.max_eval_batches is not None
    ):
        raise ValueError("Probe mode does not use batch-limit arguments.")
    if args.mode == "train" and (
        args.max_train_batches is not None or args.max_eval_batches is not None
    ):
        raise ValueError(
            "Final train mode does not accept batch caps; tiny-train mode does."
        )
    if args.seed != 42:
        raise ValueError(
            "Only seed 42, the seed of the reported runs, is supported."
        )
    if args.model_name != "distilbert-base-uncased":
        raise ValueError(
            "The model must be distilbert-base-uncased."
        )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    validate_cli(args)

    config = TrainingConfig(
        model_name=args.model_name,
        model_revision=args.model_revision,
        seed=args.seed,
    )
    paths = make_paths()
    provenance = validate_project_state(paths)
    cuda_info = validate_cuda_environment()
    set_reproducibility(config.seed)

    print(f"Mode: {args.mode}")
    print(f"Precision: {args.precision}")
    print(f"Project root: {paths.project_root}")
    print(f"CARS root: {paths.cars_root}")
    print(f"Training strategy: {config.training_strategy}")
    print(f"Visible logical GPUs: {SELECTED_GPU_IDS}")
    for device in cuda_info["devices"]:
        print(
            f"GPU {device['logical_device_index']}: "
            f"{device['device_name']} ({device['total_memory_gb']:.2f} GB)"
        )

    if args.mode == "probe":
        output_path = run_probe(
            args=args,
            config=config,
            paths=paths,
            provenance=provenance,
            cuda_info=cuda_info,
        )
    else:
        output_path = train_one_mode(
            args=args,
            config=config,
            paths=paths,
            provenance=provenance,
            cuda_info=cuda_info,
        )

    print(f"Completed output: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
