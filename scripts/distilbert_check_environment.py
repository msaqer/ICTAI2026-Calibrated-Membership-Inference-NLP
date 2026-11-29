#!/usr/bin/env python3
"""Check the two-GPU environment and write the DistilBERT environment record (Step 1).

Records the package versions, checks that two CUDA devices are visible, runs
src/test_two_gpu_dataparallel.py in a separate process (one-process DataParallel on
devices 0 and 1, with a gradient check against a single-GPU reference), checks the
corrected split bundle and the final Logistic Regression bundle, and writes
results/sst2_distilbert/sst2_distilbert_environment.json, which
src/train_sst2_distilbert.py reads before training.

The released environment record describes the study machine (Windows 11, Python
3.13.9, two NVIDIA RTX A2000 12GB GPUs). Running this script on another machine
rewrites that record and writes results/two_gpu_dataparallel_smoke_test.json and a
log for the new machine. PyTorch is used only in subprocesses.

Usage (from the repository root, with the SST-2 text restored):
    python scripts/distilbert_check_environment.py
"""
from __future__ import annotations

from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def display(obj):
    """Print a table to the console (the study ran this code in a notebook)."""
    print(obj)


# Configure GPU visibility before any possible PyTorch import.
import os

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["PYTHONUNBUFFERED"] = "1"

# CPU-safe imports only. PyTorch stays inside subprocesses.
import importlib.metadata
import importlib.util
import json
import platform
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


# -------------------------------------------------------------
# PyTorch is not imported in this process; GPU work runs in subprocesses.
# -------------------------------------------------------------
assert "torch" not in sys.modules, (
    "PyTorch was imported before the environment check."
)


# -------------------------------------------------------------
# Locate the project.
# -------------------------------------------------------------
cars_root = REPO
project_root = REPO
src_directory = cars_root / "src"

if str(src_directory) not in sys.path:
    sys.path.insert(
        0,
        str(src_directory),
    )

print("Project root:", project_root)
print("CARS root:", cars_root)


# -------------------------------------------------------------
# Validate required packages without importing PyTorch.
#
# Accelerate is not required for the validated Windows
# DataParallel path. Its version is recorded only as optional
# environment information.
# -------------------------------------------------------------
required_packages = {
    "torch": "torch",
    "transformers": "transformers",
    "datasets": "datasets",
    "tokenizers": "tokenizers",
    "safetensors": "safetensors",
    "numpy": "numpy",
    "pandas": "pandas",
    "scikit-learn": "sklearn",
}

missing_packages = [
    distribution_name
    for distribution_name, import_name
    in required_packages.items()
    if importlib.util.find_spec(import_name) is None
]

assert not missing_packages, (
    "Missing required packages: "
    + ", ".join(missing_packages)
)


def distribution_version(
    distribution_name: str,
) -> str:
    """
    Return an installed package version.
    """
    try:
        return importlib.metadata.version(
            distribution_name
        )

    except importlib.metadata.PackageNotFoundError:
        return "not installed"


package_versions = {
    "python": platform.python_version(),
    "torch": distribution_version("torch"),
    "transformers": distribution_version(
        "transformers"
    ),
    "datasets": distribution_version("datasets"),
    "tokenizers": distribution_version(
        "tokenizers"
    ),
    "safetensors": distribution_version(
        "safetensors"
    ),
    "numpy": distribution_version("numpy"),
    "pandas": distribution_version("pandas"),
    "scikit_learn": distribution_version(
        "scikit-learn"
    ),
    "accelerate_optional_unused": (
        distribution_version("accelerate")
    ),
}

print(
    f"All {len(required_packages)} required "
    "packages were located."
)


# -------------------------------------------------------------
# Define the validated native-Windows multi-GPU plan.
# -------------------------------------------------------------
SELECTED_GPU_IDS = [0, 1]
NUM_SELECTED_GPUS = len(SELECTED_GPU_IDS)
NUM_TRAINING_PROCESSES = 1

MULTI_GPU_STRATEGY = (
    "Single-process two-GPU torch.nn.DataParallel"
)

PLANNED_MIXED_PRECISION_MODE = "fp16"
INITIALIZATION_SEED = 42

assert NUM_SELECTED_GPUS == 2
assert NUM_TRAINING_PROCESSES == 1


# -------------------------------------------------------------
# Initialize DistilBERT output directories.
# -------------------------------------------------------------
distilbert_results_directory = (
    cars_root
    / "results"
    / "sst2_distilbert"
)

distilbert_model_artifacts_directory = (
    distilbert_results_directory
    / "model_artifacts"
)

distilbert_checkpoint_directory = (
    distilbert_results_directory
    / "checkpoints"
)

distilbert_record_outputs_directory = (
    distilbert_results_directory
    / "record_outputs"
)

distilbert_logs_directory = (
    distilbert_results_directory
    / "logs"
)

distilbert_figures_directory = (
    distilbert_results_directory
    / "figures"
)

distilbert_directories = [
    distilbert_results_directory,
    distilbert_model_artifacts_directory,
    distilbert_checkpoint_directory,
    distilbert_record_outputs_directory,
    distilbert_logs_directory,
    distilbert_figures_directory,
]

for directory in distilbert_directories:
    directory.mkdir(
        parents=True,
        exist_ok=True,
    )

assert all(
    directory.exists()
    for directory in distilbert_directories
)


# -------------------------------------------------------------
# Probe CUDA in a separate process so that this process
# does not initialize CUDA.
# -------------------------------------------------------------
gpu_probe_code = r"""
import json
import torch

result = {
    "torch_version": torch.__version__,
    "cuda_runtime": torch.version.cuda,
    "cuda_available": bool(
        torch.cuda.is_available()
    ),
    "cuda_device_count": int(
        torch.cuda.device_count()
    ),
    "devices": [],
}

if result["cuda_available"]:
    for device_index in range(
        result["cuda_device_count"]
    ):
        properties = (
            torch.cuda.get_device_properties(
                device_index
            )
        )

        result["devices"].append(
            {
                "device_index": device_index,
                "device_name": (
                    torch.cuda.get_device_name(
                        device_index
                    )
                ),
                "total_memory_bytes": int(
                    properties.total_memory
                ),
                "compute_capability": (
                    f"{properties.major}."
                    f"{properties.minor}"
                ),
                "multiprocessor_count": int(
                    properties.multi_processor_count
                ),
            }
        )

print(
    "__GPU_PROBE_JSON__"
    + json.dumps(result)
)
"""

gpu_probe_process = subprocess.run(
    [
        sys.executable,
        "-c",
        gpu_probe_code,
    ],
    capture_output=True,
    text=True,
    check=False,
    env=os.environ.copy(),
)

if gpu_probe_process.returncode != 0:
    raise RuntimeError(
        "CUDA probe failed.\n\n"
        "STDOUT:\n"
        f"{gpu_probe_process.stdout}\n\n"
        "STDERR:\n"
        f"{gpu_probe_process.stderr}"
    )

probe_lines = [
    line
    for line in gpu_probe_process.stdout.splitlines()
    if line.startswith("__GPU_PROBE_JSON__")
]

assert len(probe_lines) == 1, (
    "The CUDA probe did not return exactly "
    "one JSON result."
)

gpu_probe = json.loads(
    probe_lines[0].replace(
        "__GPU_PROBE_JSON__",
        "",
        1,
    )
)

assert gpu_probe["cuda_available"] is True, (
    "CUDA is unavailable in the installed "
    "PyTorch environment."
)

assert gpu_probe["cuda_runtime"] is not None, (
    "The installed PyTorch package has no "
    "CUDA runtime."
)

assert gpu_probe["cuda_device_count"] >= 2, (
    "At least two CUDA GPUs are required. "
    f"Detected: {gpu_probe['cuda_device_count']}"
)

detected_gpu_ids = {
    int(record["device_index"])
    for record in gpu_probe["devices"]
}

assert set(SELECTED_GPU_IDS).issubset(
    detected_gpu_ids
), (
    "One or more selected GPU IDs were not "
    "detected."
)

hardware_summary = pd.DataFrame(
    [
        {
            "device_index": int(
                record["device_index"]
            ),
            "device_type": "cuda",
            "device_name": (
                record["device_name"]
            ),
            "total_memory_gb": (
                record["total_memory_bytes"]
                / (1024 ** 3)
            ),
            "compute_capability": (
                record["compute_capability"]
            ),
            "multiprocessor_count": (
                record["multiprocessor_count"]
            ),
            "selected_for_training": (
                int(record["device_index"])
                in SELECTED_GPU_IDS
            ),
        }
        for record in gpu_probe["devices"]
    ]
)

selected_hardware = hardware_summary.loc[
    hardware_summary[
        "selected_for_training"
    ]
]

assert len(selected_hardware) == 2

assert (
    selected_hardware["total_memory_gb"]
    >= 11.0
).all(), (
    "One or more selected GPUs have less "
    "memory than expected."
)


# -------------------------------------------------------------
# Run the validated two-GPU DataParallel smoke test in a
# fresh subprocess and require a fresh JSON report.
# -------------------------------------------------------------
smoke_test_script = (
    src_directory
    / "test_two_gpu_dataparallel.py"
)

smoke_report_path = (
    cars_root
    / "results"
    / "two_gpu_dataparallel_smoke_test.json"
)

smoke_log_path = (
    distilbert_logs_directory
    / "two_gpu_dataparallel_smoke_test.log"
)

assert smoke_test_script.exists(), (
    "DataParallel smoke-test script not found:\n"
    f"{smoke_test_script}"
)

if smoke_report_path.exists():
    smoke_report_path.unlink()

smoke_environment = os.environ.copy()

smoke_environment[
    "CUDA_VISIBLE_DEVICES"
] = ",".join(
    str(gpu_id)
    for gpu_id in SELECTED_GPU_IDS
)

smoke_environment[
    "PYTHONUNBUFFERED"
] = "1"

smoke_environment[
    "TOKENIZERS_PARALLELISM"
] = "false"

smoke_process = subprocess.run(
    [
        sys.executable,
        str(smoke_test_script),
    ],
    cwd=str(project_root),
    capture_output=True,
    text=True,
    check=False,
    env=smoke_environment,
)

smoke_log_path.write_text(
    (
        "COMMAND:\n"
        f"{sys.executable} "
        f"{smoke_test_script}\n\n"
        "STDOUT:\n"
        f"{smoke_process.stdout}\n\n"
        "STDERR:\n"
        f"{smoke_process.stderr}\n"
    ),
    encoding="utf-8",
)

if smoke_process.returncode != 0:
    raise RuntimeError(
        "Two-GPU DataParallel smoke test "
        "failed.\n\n"
        "STDOUT:\n"
        f"{smoke_process.stdout}\n\n"
        "STDERR:\n"
        f"{smoke_process.stderr}\n\n"
        "Saved log:\n"
        f"{smoke_log_path}"
    )

assert smoke_report_path.exists(), (
    "The smoke test did not create its "
    "expected JSON report:\n"
    f"{smoke_report_path}"
)

with smoke_report_path.open(
    mode="r",
    encoding="utf-8",
) as input_file:
    smoke_report = json.load(input_file)

required_smoke_checks = [
    "two_cuda_devices_available",
    "gpu_zero_executed_forward",
    "gpu_one_executed_forward",
    "both_gpus_received_samples",
    "forward_output_shape_correct",
    "backward_produced_gradients",
    (
        "parallel_gradient_matches_"
        "full_batch_reference"
    ),
    "optimizer_updated_parameters",
]

missing_checks = [
    check_name
    for check_name in required_smoke_checks
    if check_name
    not in smoke_report["checks"]
]

failed_checks = [
    check_name
    for check_name in required_smoke_checks
    if smoke_report[
        "checks"
    ].get(check_name) is not True
]

assert not missing_checks, (
    "Smoke report is missing checks: "
    + ", ".join(missing_checks)
)

assert smoke_report["status"] == "passed", (
    "Smoke report status is not 'passed'."
)

assert not failed_checks, (
    "Smoke checks failed: "
    + ", ".join(failed_checks)
)

device_markers = [
    int(value)
    for value in smoke_report[
        "device_markers"
    ]
]

assert set(device_markers) == {0, 1}, (
    "The smoke test did not execute on both "
    "logical GPUs."
)

smoke_test_environment = (
    smoke_report["environment"]
)

assert (
    smoke_test_environment["parallelism"]
    == "torch.nn.DataParallel"
)

assert (
    smoke_test_environment["torch"]
    == gpu_probe["torch_version"]
), (
    "CUDA probe and smoke test used "
    "different PyTorch versions."
)

assert (
    smoke_test_environment[
        "cuda_visible_devices"
    ]
    == "0,1"
), (
    "The smoke test did not use the expected "
    "CUDA_VISIBLE_DEVICES setting."
)

SMOKE_TEST_PRECISION = (
    smoke_test_environment.get(
        "precision",
        "unknown",
    )
)

print(smoke_process.stdout.strip())

if smoke_process.stderr.strip():
    print(
        "\nSmoke-test warnings saved to:\n"
        f"{smoke_log_path}"
    )


# -------------------------------------------------------------
# Load and validate finalized SST-2 artifact metadata.
# -------------------------------------------------------------
corrected_split_directory = (
    cars_root
    / "data_splits"
    / "sst2_corrected_seed42"
)

split_checksum_metadata_path = (
    corrected_split_directory
    / "sst2_split_checksum_metadata.json"
)

lr_checksum_metadata_path = (
    cars_root
    / "results"
    / "sst2_lr"
    / "sst2_lr_checksum_metadata.json"
)

assert split_checksum_metadata_path.exists(), (
    "Corrected SST-2 split checksum metadata "
    "was not found."
)

assert lr_checksum_metadata_path.exists(), (
    "Logistic Regression checksum metadata "
    "was not found."
)

with split_checksum_metadata_path.open(
    mode="r",
    encoding="utf-8",
) as input_file:
    split_checksum_metadata = json.load(
        input_file
    )

with lr_checksum_metadata_path.open(
    mode="r",
    encoding="utf-8",
) as input_file:
    lr_checksum_metadata = json.load(
        input_file
    )

assert split_checksum_metadata[
    "all_validation_checks_passed"
] is True

assert lr_checksum_metadata[
    "all_final_validation_checks_passed"
] is True

source_split_bundle_sha256 = (
    split_checksum_metadata[
        "bundle_sha256"
    ]
)

lr_experiment_bundle_sha256 = (
    lr_checksum_metadata[
        "experiment_bundle_sha256"
    ]
)

assert (
    lr_checksum_metadata[
        "source_split_bundle_sha256"
    ]
    == source_split_bundle_sha256
), (
    "The Logistic Regression experiment "
    "references a different SST-2 split bundle."
)

distilbert_split_paths = {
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
}

missing_split_artifacts = [
    artifact_name
    for artifact_name, artifact_path
    in distilbert_split_paths.items()
    if not artifact_path.exists()
]

assert not missing_split_artifacts, (
    "Missing required SST-2 manifests: "
    + ", ".join(missing_split_artifacts)
)

print(
    f"All {len(distilbert_split_paths)} "
    "required SST-2 manifests were located."
)


# -------------------------------------------------------------
# Parent-process reproducibility controls.
#
# PyTorch, CUDA, DataLoader, and model seeds belong inside
# train_sst2_distilbert.py.
# -------------------------------------------------------------
random.seed(INITIALIZATION_SEED)
np.random.seed(INITIALIZATION_SEED)


# -------------------------------------------------------------
# Build the revised single-process, two-GPU plan.
# -------------------------------------------------------------
multi_gpu_plan = pd.DataFrame(
    [
        {
            "parameter": "Visible GPU IDs",
            "value": ",".join(
                map(str, SELECTED_GPU_IDS)
            ),
        },
        {
            "parameter": "Training processes",
            "value": NUM_TRAINING_PROCESSES,
        },
        {
            "parameter": "Selected GPUs",
            "value": NUM_SELECTED_GPUS,
        },
        {
            "parameter": "Training strategy",
            "value": MULTI_GPU_STRATEGY,
        },
        {
            "parameter": "Batch semantics",
            "value": (
                "One global DataLoader batch "
                "split across GPU 0 and GPU 1 "
                "on dimension 0"
            ),
        },
        {
            "parameter": "Model placement",
            "value": (
                "Base model on cuda:0; "
                "DataParallel creates replicas"
            ),
        },
        {
            "parameter": "Gradient handling",
            "value": (
                "Replica gradients reduced into "
                "the base model on cuda:0"
            ),
        },
        {
            "parameter": "Smoke-test precision",
            "value": SMOKE_TEST_PRECISION,
        },
        {
            "parameter": (
                "Planned training precision"
            ),
            "value": (
                f"{PLANNED_MIXED_PRECISION_MODE}; "
                "checked with a tiny DistilBERT "
                "AMP run before the full sweep"
            ),
        },
        {
            "parameter": (
                "Parent-process CUDA initialization"
            ),
            "value": (
                "Avoided; validation and training "
                "use subprocesses"
            ),
        },
    ]
)


# -------------------------------------------------------------
# Save revised environment metadata.
# -------------------------------------------------------------
distilbert_environment = {
    "experiment_name": (
        "CARS2026_SST2_DistilBERT_Sweep"
    ),
    "created_utc": datetime.now(
        timezone.utc
    ).isoformat(),
    "project_root": str(project_root),
    "cars_root": str(cars_root),
    "package_versions": package_versions,

    "torch_version_verified_in_subprocess": (
        gpu_probe["torch_version"]
    ),
    "torch_cuda_runtime": (
        gpu_probe["cuda_runtime"]
    ),
    "cuda_available": (
        gpu_probe["cuda_available"]
    ),
    "cuda_device_count": int(
        gpu_probe["cuda_device_count"]
    ),
    "selected_gpu_ids": SELECTED_GPU_IDS,

    "multi_gpu_strategy": (
        MULTI_GPU_STRATEGY
    ),
    "num_training_processes": (
        NUM_TRAINING_PROCESSES
    ),
    "num_selected_gpus": (
        NUM_SELECTED_GPUS
    ),

    "planned_mixed_precision": (
        PLANNED_MIXED_PRECISION_MODE
    ),
    "planned_mixed_precision_validation": (
        "Pending a tiny DistilBERT AMP "
        "training run"
    ),

    "dataparallel_smoke_test": {
        "script": str(smoke_test_script),
        "report": str(smoke_report_path),
        "log": str(smoke_log_path),
        "status": smoke_report["status"],
        "precision": SMOKE_TEST_PRECISION,
        "device_markers": device_markers,
        "checks": smoke_report["checks"],
    },

    "cpu_count": os.cpu_count(),
    "initialization_seed": (
        INITIALIZATION_SEED
    ),
    "torch_seed_policy": (
        "Set once inside "
        "train_sst2_distilbert.py using "
        "torch.manual_seed and "
        "torch.cuda.manual_seed_all"
    ),
    "parent_notebook_cuda_initialization": (
        "avoided"
    ),

    "source_split_bundle_sha256": (
        source_split_bundle_sha256
    ),
    "logistic_regression_bundle_sha256": (
        lr_experiment_bundle_sha256
    ),
    "results_directory": str(
        distilbert_results_directory
    ),
}

distilbert_environment_path = (
    distilbert_results_directory
    / "sst2_distilbert_environment.json"
)

distilbert_environment_path.write_text(
    json.dumps(
        distilbert_environment,
        indent=2,
    ),
    encoding="utf-8",
)

assert distilbert_environment_path.exists()


# -------------------------------------------------------------
# Display summaries.
# -------------------------------------------------------------
version_summary = pd.DataFrame(
    [
        {
            "package": package_name,
            "version": package_version,
        }
        for package_name, package_version
        in package_versions.items()
    ]
)

smoke_test_summary = pd.DataFrame(
    [
        {
            "check": check_name,
            "passed": bool(
                smoke_report[
                    "checks"
                ][check_name]
            ),
        }
        for check_name in required_smoke_checks
    ]
)

bundle_summary = pd.DataFrame(
    [
        {
            "artifact_bundle": (
                "Corrected SST-2 splits"
            ),
            "validation_status": "passed",
            "sha256": (
                source_split_bundle_sha256
            ),
        },
        {
            "artifact_bundle": (
                "SST-2 Logistic Regression "
                "experiment"
            ),
            "validation_status": "passed",
            "sha256": (
                lr_experiment_bundle_sha256
            ),
        },
    ]
)

directory_summary = pd.DataFrame(
    [
        {
            "directory_role": directory.name,
            "path": str(directory),
            "exists": directory.exists(),
        }
        for directory in distilbert_directories
    ]
)

display(version_summary)
display(hardware_summary)
display(multi_gpu_plan)
display(smoke_test_summary)
display(bundle_summary)
display(directory_summary)


# -------------------------------------------------------------
# Final status.
# -------------------------------------------------------------
print(
    "CUDA runtime:",
    gpu_probe["cuda_runtime"],
)

print(
    "CUDA GPUs detected:",
    gpu_probe["cuda_device_count"],
)

for record in gpu_probe["devices"]:
    memory_gb = (
        record["total_memory_bytes"]
        / (1024 ** 3)
    )

    print(
        f"GPU {record['device_index']}: "
        f"{record['device_name']} "
        f"({memory_gb:.2f} GB)"
    )

print(
    "Selected GPU IDs:",
    SELECTED_GPU_IDS,
)

print(
    "Training processes:",
    NUM_TRAINING_PROCESSES,
)

print(
    "Selected GPUs:",
    NUM_SELECTED_GPUS,
)

print(
    "Training strategy:",
    MULTI_GPU_STRATEGY,
)

print(
    "Smoke-test precision:",
    SMOKE_TEST_PRECISION,
)

print(
    "Planned training precision:",
    PLANNED_MIXED_PRECISION_MODE,
)

print(
    "DataParallel smoke-test report:\n"
    f"{smoke_report_path}"
)

print(
    "DistilBERT environment metadata "
    "saved to:\n"
    f"{distilbert_environment_path}"
)

print(
    "The single-process, two-GPU "
    "DataParallel environment was "
    "validated successfully."
)

print(
    "CUDA was not initialized in this process; "
    "training runs as a separate process."
)
