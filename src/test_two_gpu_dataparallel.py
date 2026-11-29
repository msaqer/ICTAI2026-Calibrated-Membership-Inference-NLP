"""Native Windows two-GPU DataParallel smoke test."""

import json
import os
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch import nn


class ProbeModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.classifier = nn.Linear(4, 2)

    def forward(
        self,
        inputs: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        device_index = inputs.device.index

        device_markers = torch.full(
            (inputs.shape[0],),
            int(device_index),
            dtype=torch.int64,
            device=inputs.device,
        )

        return self.classifier(inputs), device_markers


def flatten_parameters(model: nn.Module) -> torch.Tensor:
    return torch.cat(
        [
            parameter.detach().float().reshape(-1).cpu()
            for parameter in model.parameters()
        ]
    )


def flatten_gradients(model: nn.Module) -> torch.Tensor:
    gradients = []

    for parameter in model.parameters():
        if parameter.grad is None:
            raise RuntimeError("A model parameter has no gradient.")

        gradients.append(
            parameter.grad.detach().float().reshape(-1).cpu()
        )

    return torch.cat(gradients)


def main() -> None:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable.")

    if torch.cuda.device_count() < 2:
        raise RuntimeError(
            f"Expected two GPUs, found {torch.cuda.device_count()}."
        )

    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)

    primary_device = torch.device("cuda:0")

    inputs = torch.tensor(
        [
            [1.0, 0.0, 0.5, -0.5],
            [0.0, 1.0, -0.5, 0.5],
            [2.0, 0.0, 1.0, -1.0],
            [0.0, 2.0, -1.0, 1.0],
            [1.5, 0.5, 0.5, 0.5],
            [0.5, 1.5, -0.5, -0.5],
            [3.0, 1.0, 1.0, 0.0],
            [1.0, 3.0, 0.0, 1.0],
        ],
        dtype=torch.float32,
        device=primary_device,
    )

    targets = torch.tensor(
        [
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [1.0, 0.0],
            [0.0, 1.0],
        ],
        dtype=torch.float32,
        device=primary_device,
    )

    loss_function = nn.MSELoss()

    # Create identical reference and DataParallel models.
    base_model = ProbeModel().to(primary_device)
    initial_state = {
        name: value.detach().clone()
        for name, value in base_model.state_dict().items()
    }

    reference_model = ProbeModel().to(primary_device)
    reference_model.load_state_dict(initial_state)

    parallel_model_core = ProbeModel().to(primary_device)
    parallel_model_core.load_state_dict(initial_state)

    # Full-batch, single-GPU reference gradient.
    reference_output, _ = reference_model(inputs)
    reference_loss = loss_function(reference_output, targets)
    reference_loss.backward()
    reference_gradient = flatten_gradients(reference_model)

    # Single-process, two-GPU DataParallel execution.
    parallel_model = nn.DataParallel(
        parallel_model_core,
        device_ids=[0, 1],
        output_device=0,
    )

    optimizer = torch.optim.SGD(
        parallel_model.parameters(),
        lr=0.10,
    )

    initial_parameters = flatten_parameters(parallel_model_core)

    optimizer.zero_grad(set_to_none=True)

    parallel_output, device_markers = parallel_model(inputs)
    parallel_loss = loss_function(parallel_output, targets)
    parallel_loss.backward()

    parallel_gradient = flatten_gradients(parallel_model_core)

    optimizer.step()

    for device_index in (0, 1):
        torch.cuda.synchronize(device_index)

    updated_parameters = flatten_parameters(parallel_model_core)
    markers = device_markers.detach().cpu().tolist()

    checks = {
        "two_cuda_devices_available": torch.cuda.device_count() >= 2,
        "gpu_zero_executed_forward": 0 in markers,
        "gpu_one_executed_forward": 1 in markers,
        "both_gpus_received_samples": (
            markers.count(0) > 0 and markers.count(1) > 0
        ),
        "forward_output_shape_correct": (
            list(parallel_output.shape) == [8, 2]
        ),
        "backward_produced_gradients": (
            float(torch.linalg.vector_norm(parallel_gradient)) > 0.0
        ),
        "parallel_gradient_matches_full_batch_reference": torch.allclose(
            parallel_gradient,
            reference_gradient,
            rtol=1e-5,
            atol=1e-5,
        ),
        "optimizer_updated_parameters": not torch.allclose(
            initial_parameters,
            updated_parameters,
            rtol=1e-7,
            atol=1e-7,
        ),
    }

    passed = all(checks.values())

    report = {
        "test": "native_windows_two_gpu_dataparallel",
        "status": "passed" if passed else "failed",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "environment": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "torch_cuda_runtime": torch.version.cuda,
            "cuda_visible_devices": os.environ.get(
                "CUDA_VISIBLE_DEVICES"
            ),
            "gpu_count": torch.cuda.device_count(),
            "gpu_names": [
                torch.cuda.get_device_name(index)
                for index in range(torch.cuda.device_count())
            ],
            "parallelism": "torch.nn.DataParallel",
            "precision": "fp32",
        },
        "device_markers": markers,
        "reference_loss": float(reference_loss.detach().cpu()),
        "parallel_loss": float(parallel_loss.detach().cpu()),
        "reference_gradient": reference_gradient.tolist(),
        "parallel_gradient": parallel_gradient.tolist(),
        "initial_parameters": initial_parameters.tolist(),
        "updated_parameters": updated_parameters.tolist(),
        "checks": checks,
    }

    report_path = (
        Path(__file__).resolve().parents[1]
        / "results"
        / "two_gpu_dataparallel_smoke_test.json"
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)

    with report_path.open("w", encoding="utf-8") as report_file:
        json.dump(report, report_file, indent=2)

    print(f"Device markers: {markers}")
    print(f"Reference loss: {report['reference_loss']:.6f}")
    print(f"DataParallel loss: {report['parallel_loss']:.6f}")
    print("\nValidation checks:")

    for name, result in checks.items():
        print(f"  {name}: {result}")

    print(f"\nDataParallel status: {report['status'].upper()}")
    print(f"JSON report: {report_path}")

    if not passed:
        raise RuntimeError(
            "Two-GPU DataParallel smoke test failed."
        )


if __name__ == "__main__":
    main()
