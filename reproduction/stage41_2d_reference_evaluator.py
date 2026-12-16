# -*- coding: utf-8 -*-
"""
Stage 24.4A fixed-20k standardized evaluation.

Evaluates:
- Legacy No-CGR, seeds 100/300, at 20k
- Legacy CGR-All, seeds 100/300, at 20k
- New unified Soft-CGR Hard, seeds 100/300, at 20k
- Constant-Soft alpha=0.75, seeds 100/300, at 20k
- Short-Linear alpha=0.50->1.00 over 0-5k, seeds 100/300, at 20k

Metric protocol:
- RGB uint8 output after clamp and round
- MATLAB-style RGB PSNR
- MATLAB-style RGB SSIM
- 100 matched LOLv2-real images
- fixed checkpoint: net_g_20000.pth

This is a diagnostic/screening audit. It does not select a post-hoc best
checkpoint; every method is evaluated at the pre-fixed 20k endpoint.
"""

from __future__ import annotations

import argparse
import copy
import csv
import gc
import json
import math
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import yaml


ROOT = Path(r"D:\Project\Retinexformer")
PLAN_ROOT = ROOT / "paper_extension" / "CGR_IANS_Q3_20260729"
DEFAULT_OUTPUT = PLAN_ROOT / "stage24_4A_fixed20k_evaluation"

SEEDS = (100, 300)
METHOD_ORDER = (
    "Legacy-No-CGR",
    "Legacy-CGR-All",
    "Hard-CGR",
    "Constant-Soft-075",
    "Short-Linear-050to100",
)
NEW_METHODS = (
    "Hard-CGR",
    "Constant-Soft-075",
    "Short-Linear-050to100",
)
CANDIDATE_METHODS = (
    "Constant-Soft-075",
    "Short-Linear-050to100",
)
ITERATION = 20000
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff"}

# Frozen Stage 24.2 values under the same standardized protocol.
EXPECTED_LEGACY_20K = {
    ("Legacy-No-CGR", 100): (20.288927083196786, 0.8212941798795538),
    ("Legacy-No-CGR", 300): (20.40856626004926, 0.8199131459171329),
    ("Legacy-CGR-All", 100): (20.32963072365664, 0.8243115603539413),
    ("Legacy-CGR-All", 300): (20.49324641650104, 0.8210852403363864),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Stage 24.4A fixed-20k standardized evaluation."
    )
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--window-size",
        type=int,
        default=0,
        help="0 reads val.window_size from YAML; fallback is 4.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=0,
        help="0 evaluates all matched images. Do not use for final audit.",
    )
    parser.add_argument(
        "--no-resume",
        action="store_true",
        help="Ignore existing result CSVs and recompute every model.",
    )
    parser.add_argument("--psnr-tolerance", type=float, default=0.02)
    parser.add_argument("--ssim-tolerance", type=float, default=0.002)
    return parser.parse_args()


def read_yaml(path: Path) -> dict:
    with path.open("r", encoding="utf-8-sig") as handle:
        value = yaml.safe_load(handle)
    if not isinstance(value, dict):
        raise TypeError("Invalid YAML root: {}".format(path))
    return value


def existing_path(value: object, root: Path) -> Optional[Path]:
    if value in (None, "", "~"):
        return None
    path = Path(str(value).strip())
    if not path.is_absolute():
        path = (root / path).resolve()
    return path if path.exists() else None


def image_files(root: Path) -> List[Path]:
    return sorted(
        path
        for path in root.rglob("*")
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES
    )


def normalize_stem(path_or_name: object) -> str:
    stem = Path(str(path_or_name)).stem.lower().strip()
    suffixes = (
        "_output",
        "_result",
        "_restored",
        "_enhanced",
        "_prediction",
        "_pred",
        "_out",
    )
    changed = True
    while changed:
        changed = False
        for suffix in suffixes:
            if stem.endswith(suffix):
                stem = stem[: -len(suffix)]
                changed = True
    return re.sub(r"[^a-z0-9]+", "", stem)


def build_image_map(root: Path, label: str) -> Dict[str, Path]:
    files = image_files(root)
    if not files:
        raise FileNotFoundError("No images found for {}: {}".format(label, root))

    mapping: Dict[str, Path] = {}
    duplicates: Dict[str, List[Path]] = defaultdict(list)

    for path in files:
        key = normalize_stem(path)
        if key in mapping:
            duplicates[key].extend([mapping[key], path])
        else:
            mapping[key] = path

    if duplicates:
        lines = ["Duplicate normalized names in {}: {}".format(label, root)]
        for key, paths in sorted(duplicates.items()):
            lines.append("  {}: {}".format(key, sorted(set(map(str, paths)))))
        raise RuntimeError("\n".join(lines))

    return mapping


def find_dataset_roots(
    config: Mapping[str, object],
    root: Path,
) -> Tuple[Path, Path, str]:
    candidates: List[Tuple[int, Path, Path, str]] = []
    datasets = config.get("datasets", {})

    if not isinstance(datasets, dict):
        raise KeyError("datasets missing or invalid in reference config")

    for split_name, split in datasets.items():
        if not isinstance(split, dict):
            continue

        lq = existing_path(split.get("dataroot_lq"), root)
        gt = existing_path(split.get("dataroot_gt"), root)
        if lq is None or gt is None:
            continue

        priority = 0
        lowered = str(split_name).lower()
        if "test" in lowered:
            priority += 100
        if "val" in lowered:
            priority += 80
        if "train" in lowered:
            priority -= 100

        lq_count = len(image_files(lq))
        gt_count = len(image_files(gt))

        if lq_count == 100 and gt_count == 100:
            priority += 1000
        elif lq_count == gt_count and lq_count > 0:
            priority += 100

        candidates.append((priority, lq, gt, str(split_name)))

    if not candidates:
        raise RuntimeError("Could not resolve input/GT roots from YAML.")

    candidates.sort(key=lambda item: (-item[0], item[3]))
    _, lq_root, gt_root, split_name = candidates[0]
    return lq_root, gt_root, split_name


def method_spec(root: Path, method: str, seed: int) -> dict:
    if method == "Legacy-No-CGR":
        config_name = (
            "RetinexFormer_LOLv2_real_IANS_v2_seed{}_p128_45k.yml"
            .format(seed)
        )
        experiment_name = (
            "RetinexFormer_LOLv2_real_IANS_v2_seed{}_p128_45k"
            .format(seed)
        )
        config_dir = root / "Options" / "LOLv2_real_fixed45k"
        expected_type = "RetinexFormer_IANS_v2"

    elif method == "Legacy-CGR-All":
        config_name = (
            "RetinexFormer_LOLv2_real_IANS_v3_GI_seed{}_p128_45k.yml"
            .format(seed)
        )
        experiment_name = (
            "RetinexFormer_LOLv2_real_IANS_v3_GI_seed{}_p128_45k"
            .format(seed)
        )
        config_dir = root / "Options" / "LOLv2_real_fixed45k"
        expected_type = "RetinexFormer_IANS_v3_GI"

    elif method == "Hard-CGR":
        config_name = (
            "RetinexFormer_LOLv2_real_IANS_SoftCGR_"
            "Hard_seed{}_p128_20k.yml"
            .format(seed)
        )
        experiment_name = (
            "RetinexFormer_LOLv2_real_IANS_SoftCGR_"
            "Hard_seed{}_p128_20k"
            .format(seed)
        )
        config_dir = root / "Options" / "LOLv2_real_softcgr_stage24"
        expected_type = "RetinexFormer_IANS_SoftCGR"

    elif method == "Constant-Soft-075":
        config_name = (
            "RetinexFormer_LOLv2_real_IANS_SoftCGR_"
            "Const075_seed{}_p128_20k.yml"
            .format(seed)
        )
        experiment_name = (
            "RetinexFormer_LOLv2_real_IANS_SoftCGR_"
            "Const075_seed{}_p128_20k"
            .format(seed)
        )
        config_dir = root / "Options" / "LOLv2_real_softcgr_stage24"
        expected_type = "RetinexFormer_IANS_SoftCGR"

    elif method == "Short-Linear-050to100":
        config_name = (
            "RetinexFormer_LOLv2_real_IANS_SoftCGR_"
            "ShortLinear050to100_seed{}_p128_20k.yml"
            .format(seed)
        )
        experiment_name = (
            "RetinexFormer_LOLv2_real_IANS_SoftCGR_"
            "ShortLinear050to100_seed{}_p128_20k"
            .format(seed)
        )
        config_dir = root / "Options" / "LOLv2_real_softcgr_stage24"
        expected_type = "RetinexFormer_IANS_SoftCGR"

    else:
        raise ValueError("Unsupported method: {}".format(method))

    experiment = root / "experiments" / experiment_name

    return {
        "method": method,
        "seed": seed,
        "config": config_dir / config_name,
        "experiment": experiment,
        "checkpoint": experiment / "models" / "net_g_20000.pth",
        "expected_type": expected_type,
    }


def extract_state_dict(
    checkpoint_path: Path,
) -> Tuple[Dict[str, torch.Tensor], str]:
    checkpoint = torch.load(str(checkpoint_path), map_location="cpu")

    if not isinstance(checkpoint, dict):
        raise TypeError("Unsupported checkpoint object: {}".format(checkpoint_path))

    if isinstance(checkpoint.get("params_ema"), dict):
        state = checkpoint["params_ema"]
        state_key = "params_ema"
    elif isinstance(checkpoint.get("params"), dict):
        state = checkpoint["params"]
        state_key = "params"
    else:
        state = checkpoint
        state_key = "root"

    normalized = {}
    for key, value in state.items():
        if not torch.is_tensor(value):
            continue
        normalized[key[7:] if key.startswith("module.") else key] = value

    if not normalized:
        raise RuntimeError("No tensor state found in {}".format(checkpoint_path))

    return normalized, state_key


def build_network_from_config(root: Path, config_path: Path):
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))

    from basicsr.models.archs import define_network

    config = read_yaml(config_path)
    network_opt = copy.deepcopy(config.get("network_g"))

    if not isinstance(network_opt, dict):
        raise KeyError("network_g missing from {}".format(config_path))

    network_type = str(network_opt.get("type", ""))
    network = define_network(network_opt)
    return network, network_type, config


def read_rgb(path: Path) -> np.ndarray:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError("Failed to read image: {}".format(path))
    return cv2.cvtColor(image, cv2.COLOR_BGR2RGB)


def calculate_psnr(first: np.ndarray, second: np.ndarray) -> float:
    diff = first.astype(np.float64) - second.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return float("inf")
    return 20.0 * math.log10(255.0 / math.sqrt(mse))


def matlab_ssim_single(first: np.ndarray, second: np.ndarray) -> float:
    first = first.astype(np.float64)
    second = second.astype(np.float64)

    c1 = (0.01 * 255.0) ** 2
    c2 = (0.03 * 255.0) ** 2

    kernel = cv2.getGaussianKernel(11, 1.5)
    window = np.outer(kernel, kernel.transpose())

    mu1 = cv2.filter2D(first, -1, window)[5:-5, 5:-5]
    mu2 = cv2.filter2D(second, -1, window)[5:-5, 5:-5]

    mu1_sq = mu1 * mu1
    mu2_sq = mu2 * mu2
    mu1_mu2 = mu1 * mu2

    sigma1_sq = (
        cv2.filter2D(first * first, -1, window)[5:-5, 5:-5]
        - mu1_sq
    )
    sigma2_sq = (
        cv2.filter2D(second * second, -1, window)[5:-5, 5:-5]
        - mu2_sq
    )
    sigma12 = (
        cv2.filter2D(first * second, -1, window)[5:-5, 5:-5]
        - mu1_mu2
    )

    numerator = (2 * mu1_mu2 + c1) * (2 * sigma12 + c2)
    denominator = (
        (mu1_sq + mu2_sq + c1)
        * (sigma1_sq + sigma2_sq + c2)
    )

    return float(np.mean(numerator / denominator))


def calculate_ssim_rgb(first: np.ndarray, second: np.ndarray) -> float:
    if first.shape != second.shape:
        raise ValueError(
            "SSIM shape mismatch: {} vs {}".format(first.shape, second.shape)
        )
    if first.ndim != 3 or first.shape[2] != 3:
        raise ValueError("Expected RGB image, got {}".format(first.shape))

    return float(
        np.mean(
            [
                matlab_ssim_single(first[..., channel], second[..., channel])
                for channel in range(3)
            ]
        )
    )


def tensor_from_rgb(
    image: np.ndarray,
    device: torch.device,
) -> torch.Tensor:
    array = np.ascontiguousarray(
        image.transpose(2, 0, 1)
    ).astype(np.float32)
    tensor = torch.from_numpy(array).unsqueeze(0).div_(255.0)
    return tensor.to(device=device, non_blocking=True)


def output_to_uint8_rgb(
    output: torch.Tensor,
    height: int,
    width: int,
) -> np.ndarray:
    tensor = (
        output[..., :height, :width]
        .detach()
        .float()
        .clamp_(0.0, 1.0)
    )
    array = tensor[0].permute(1, 2, 0).cpu().numpy()
    return np.rint(array * 255.0).clip(0, 255).astype(np.uint8)


def forward_with_window(
    network: torch.nn.Module,
    input_tensor: torch.Tensor,
    window_size: int,
) -> torch.Tensor:
    height, width = input_tensor.shape[-2:]

    pad_h = (window_size - height % window_size) % window_size
    pad_w = (window_size - width % window_size) % window_size

    padded = input_tensor
    if pad_h or pad_w:
        padded = F.pad(
            padded,
            (0, pad_w, 0, pad_h),
            mode="reflect",
        )

    output = network(padded)

    if isinstance(output, (list, tuple)):
        tensors = [value for value in output if torch.is_tensor(value)]
        if not tensors:
            raise TypeError("List/tuple output contains no tensor.")
        output = tensors[0]

    elif isinstance(output, dict):
        tensors = [value for value in output.values() if torch.is_tensor(value)]
        if not tensors:
            raise TypeError("Dict output contains no tensor.")
        output = tensors[0]

    if not torch.is_tensor(output):
        raise TypeError("Unsupported output type: {}".format(type(output)))

    return output[..., :height, :width]


def resolve_window_size(
    config: Mapping[str, object],
    requested: int,
) -> int:
    if int(requested) > 0:
        return int(requested)

    val = config.get("val", {})
    if isinstance(val, dict):
        value = val.get("window_size")
        try:
            if value is not None and int(value) > 0:
                return int(value)
        except Exception:
            pass

    return 4


def write_csv_atomic(
    path: Path,
    rows: Sequence[Mapping[str, object]],
    fieldnames: Sequence[str],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")

    with temporary.open(
        "w",
        encoding="utf-8-sig",
        newline="",
    ) as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fieldnames))
        writer.writeheader()
        for row in rows:
            writer.writerow({name: row.get(name) for name in fieldnames})

    os.replace(str(temporary), str(path))


def read_existing_csv(path: Path) -> List[dict]:
    if not path.is_file():
        return []
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


RAW_FIELDS = [
    "method",
    "seed",
    "iteration",
    "image_count",
    "mean_psnr",
    "mean_ssim",
    "std_image_psnr_ddof0",
    "std_image_ssim_ddof0",
    "median_image_psnr",
    "median_image_ssim",
    "checkpoint_path",
    "checkpoint_state_key",
    "network_type",
    "window_size",
    "elapsed_seconds",
]

PER_IMAGE_FIELDS = [
    "method",
    "seed",
    "iteration",
    "image_key",
    "image_name",
    "psnr",
    "ssim",
]

PAIRED_VS_HARD_FIELDS = [
    "candidate_method",
    "seed",
    "hard_psnr",
    "candidate_psnr",
    "delta_psnr",
    "hard_ssim",
    "candidate_ssim",
    "delta_ssim",
]

PER_IMAGE_PAIRED_VS_HARD_FIELDS = [
    "candidate_method",
    "seed",
    "image_key",
    "image_name",
    "hard_psnr",
    "candidate_psnr",
    "delta_psnr",
    "hard_ssim",
    "candidate_ssim",
    "delta_ssim",
]

AGGREGATE_FIELDS = [
    "method",
    "seed_count",
    "mean_psnr",
    "seed_std_psnr_ddof0",
    "min_seed_psnr",
    "max_seed_psnr",
    "mean_ssim",
    "seed_std_ssim_ddof0",
    "min_seed_ssim",
    "max_seed_ssim",
]

CANDIDATE_SUMMARY_FIELDS = [
    "candidate_method",
    "seed_count",
    "mean_delta_psnr_vs_hard",
    "std_delta_psnr_ddof0",
    "min_delta_psnr",
    "max_delta_psnr",
    "positive_seed_count_psnr",
    "mean_delta_ssim_vs_hard",
    "std_delta_ssim_ddof0",
    "min_delta_ssim",
    "max_delta_ssim",
    "positive_seed_count_ssim",
    "both_metrics_positive_seed_count",
    "mean_positive_image_fraction_psnr",
    "mean_median_image_delta_psnr",
]

HARD_REPRO_FIELDS = [
    "seed",
    "legacy_cgr_all_psnr",
    "new_hard_psnr",
    "delta_psnr",
    "legacy_cgr_all_ssim",
    "new_hard_ssim",
    "delta_ssim",
]


def evaluate_checkpoint(
    network: torch.nn.Module,
    checkpoint: Path,
    dataset: Sequence[Mapping[str, object]],
    device: torch.device,
    window_size: int,
) -> Tuple[dict, List[dict], str]:
    state, state_key = extract_state_dict(checkpoint)
    network.load_state_dict(state, strict=True)
    network.eval()

    psnr_values: List[float] = []
    ssim_values: List[float] = []
    image_rows: List[dict] = []

    start = time.perf_counter()

    with torch.inference_mode():
        for item in dataset:
            input_tensor = tensor_from_rgb(item["input_rgb"], device)
            output = forward_with_window(network, input_tensor, window_size)

            output_rgb = output_to_uint8_rgb(
                output,
                int(item["gt_rgb"].shape[0]),
                int(item["gt_rgb"].shape[1]),
            )
            gt_rgb = item["gt_rgb"]

            psnr = calculate_psnr(output_rgb, gt_rgb)
            ssim = calculate_ssim_rgb(output_rgb, gt_rgb)

            psnr_values.append(psnr)
            ssim_values.append(ssim)

            image_rows.append(
                {
                    "image_key": item["image_key"],
                    "image_name": item["image_name"],
                    "psnr": psnr,
                    "ssim": ssim,
                }
            )

            del input_tensor, output

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start

    psnr_array = np.asarray(psnr_values, dtype=np.float64)
    ssim_array = np.asarray(ssim_values, dtype=np.float64)

    summary = {
        "image_count": int(len(image_rows)),
        "mean_psnr": float(np.mean(psnr_array)),
        "mean_ssim": float(np.mean(ssim_array)),
        "std_image_psnr_ddof0": float(np.std(psnr_array, ddof=0)),
        "std_image_ssim_ddof0": float(np.std(ssim_array, ddof=0)),
        "median_image_psnr": float(np.median(psnr_array)),
        "median_image_ssim": float(np.median(ssim_array)),
        "elapsed_seconds": float(elapsed),
    }

    return summary, image_rows, state_key


def build_paired_vs_hard(raw_rows: Sequence[Mapping[str, object]]) -> List[dict]:
    index = {
        (str(row["method"]), int(row["seed"])): row
        for row in raw_rows
    }

    rows = []
    for candidate in CANDIDATE_METHODS:
        for seed in SEEDS:
            hard = index[("Hard-CGR", seed)]
            value = index[(candidate, seed)]

            hard_psnr = float(hard["mean_psnr"])
            candidate_psnr = float(value["mean_psnr"])
            hard_ssim = float(hard["mean_ssim"])
            candidate_ssim = float(value["mean_ssim"])

            rows.append(
                {
                    "candidate_method": candidate,
                    "seed": seed,
                    "hard_psnr": hard_psnr,
                    "candidate_psnr": candidate_psnr,
                    "delta_psnr": candidate_psnr - hard_psnr,
                    "hard_ssim": hard_ssim,
                    "candidate_ssim": candidate_ssim,
                    "delta_ssim": candidate_ssim - hard_ssim,
                }
            )

    return rows


def build_per_image_paired_vs_hard(
    per_image_rows: Sequence[Mapping[str, object]],
) -> List[dict]:
    index = {
        (
            str(row["method"]),
            int(row["seed"]),
            str(row["image_key"]),
        ): row
        for row in per_image_rows
    }

    image_keys = sorted(
        {
            str(row["image_key"])
            for row in per_image_rows
            if str(row["method"]) == "Hard-CGR"
        }
    )

    rows = []

    for candidate in CANDIDATE_METHODS:
        for seed in SEEDS:
            for image_key in image_keys:
                hard = index[("Hard-CGR", seed, image_key)]
                value = index[(candidate, seed, image_key)]

                hard_psnr = float(hard["psnr"])
                candidate_psnr = float(value["psnr"])
                hard_ssim = float(hard["ssim"])
                candidate_ssim = float(value["ssim"])

                rows.append(
                    {
                        "candidate_method": candidate,
                        "seed": seed,
                        "image_key": image_key,
                        "image_name": value["image_name"],
                        "hard_psnr": hard_psnr,
                        "candidate_psnr": candidate_psnr,
                        "delta_psnr": candidate_psnr - hard_psnr,
                        "hard_ssim": hard_ssim,
                        "candidate_ssim": candidate_ssim,
                        "delta_ssim": candidate_ssim - hard_ssim,
                    }
                )

    return rows


def build_aggregate(raw_rows: Sequence[Mapping[str, object]]) -> List[dict]:
    rows = []

    for method in METHOD_ORDER:
        selected = [
            row for row in raw_rows
            if str(row["method"]) == method
        ]
        psnr = np.asarray(
            [float(row["mean_psnr"]) for row in selected],
            dtype=np.float64,
        )
        ssim = np.asarray(
            [float(row["mean_ssim"]) for row in selected],
            dtype=np.float64,
        )

        rows.append(
            {
                "method": method,
                "seed_count": int(len(selected)),
                "mean_psnr": float(np.mean(psnr)),
                "seed_std_psnr_ddof0": float(np.std(psnr, ddof=0)),
                "min_seed_psnr": float(np.min(psnr)),
                "max_seed_psnr": float(np.max(psnr)),
                "mean_ssim": float(np.mean(ssim)),
                "seed_std_ssim_ddof0": float(np.std(ssim, ddof=0)),
                "min_seed_ssim": float(np.min(ssim)),
                "max_seed_ssim": float(np.max(ssim)),
            }
        )

    return rows


def build_candidate_summary(
    paired_rows: Sequence[Mapping[str, object]],
    per_image_paired_rows: Sequence[Mapping[str, object]],
) -> List[dict]:
    rows = []

    for candidate in CANDIDATE_METHODS:
        selected = [
            row for row in paired_rows
            if str(row["candidate_method"]) == candidate
        ]

        delta_psnr = np.asarray(
            [float(row["delta_psnr"]) for row in selected],
            dtype=np.float64,
        )
        delta_ssim = np.asarray(
            [float(row["delta_ssim"]) for row in selected],
            dtype=np.float64,
        )

        positive_fractions = []
        image_medians = []

        for seed in SEEDS:
            image_selected = [
                row for row in per_image_paired_rows
                if (
                    str(row["candidate_method"]) == candidate
                    and int(row["seed"]) == seed
                )
            ]
            image_delta = np.asarray(
                [float(row["delta_psnr"]) for row in image_selected],
                dtype=np.float64,
            )
            positive_fractions.append(float(np.mean(image_delta > 0.0)))
            image_medians.append(float(np.median(image_delta)))

        rows.append(
            {
                "candidate_method": candidate,
                "seed_count": int(len(selected)),
                "mean_delta_psnr_vs_hard": float(np.mean(delta_psnr)),
                "std_delta_psnr_ddof0": float(np.std(delta_psnr, ddof=0)),
                "min_delta_psnr": float(np.min(delta_psnr)),
                "max_delta_psnr": float(np.max(delta_psnr)),
                "positive_seed_count_psnr": int(np.sum(delta_psnr > 0.0)),
                "mean_delta_ssim_vs_hard": float(np.mean(delta_ssim)),
                "std_delta_ssim_ddof0": float(np.std(delta_ssim, ddof=0)),
                "min_delta_ssim": float(np.min(delta_ssim)),
                "max_delta_ssim": float(np.max(delta_ssim)),
                "positive_seed_count_ssim": int(np.sum(delta_ssim > 0.0)),
                "both_metrics_positive_seed_count": int(
                    np.sum((delta_psnr > 0.0) & (delta_ssim > 0.0))
                ),
                "mean_positive_image_fraction_psnr": float(
                    np.mean(np.asarray(positive_fractions))
                ),
                "mean_median_image_delta_psnr": float(
                    np.mean(np.asarray(image_medians))
                ),
            }
        )

    rows.sort(
        key=lambda row: (
            -float(row["mean_delta_psnr_vs_hard"]),
            -float(row["mean_delta_ssim_vs_hard"]),
        )
    )
    return rows


def build_hard_reproduction(
    raw_rows: Sequence[Mapping[str, object]],
) -> List[dict]:
    index = {
        (str(row["method"]), int(row["seed"])): row
        for row in raw_rows
    }

    rows = []
    for seed in SEEDS:
        legacy = index[("Legacy-CGR-All", seed)]
        hard = index[("Hard-CGR", seed)]

        legacy_psnr = float(legacy["mean_psnr"])
        hard_psnr = float(hard["mean_psnr"])
        legacy_ssim = float(legacy["mean_ssim"])
        hard_ssim = float(hard["mean_ssim"])

        rows.append(
            {
                "seed": seed,
                "legacy_cgr_all_psnr": legacy_psnr,
                "new_hard_psnr": hard_psnr,
                "delta_psnr": hard_psnr - legacy_psnr,
                "legacy_cgr_all_ssim": legacy_ssim,
                "new_hard_ssim": hard_ssim,
                "delta_ssim": hard_ssim - legacy_ssim,
            }
        )

    return rows


def main() -> None:
    args = parse_args()
    root = args.root.resolve()
    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    raw_csv = output_dir / "STAGE24_4A_FIXED20K_RAW.csv"
    per_image_csv = output_dir / "STAGE24_4A_FIXED20K_PER_IMAGE.csv"
    paired_csv = output_dir / "STAGE24_4A_PAIRED_VS_HARD.csv"
    per_image_paired_csv = (
        output_dir / "STAGE24_4A_PER_IMAGE_PAIRED_VS_HARD.csv"
    )
    aggregate_csv = output_dir / "STAGE24_4A_AGGREGATE.csv"
    candidate_csv = output_dir / "STAGE24_4A_CANDIDATE_SUMMARY.csv"
    hard_repro_csv = output_dir / "STAGE24_4A_HARD_REPRODUCTION.csv"
    analysis_json = output_dir / "STAGE24_4A_FIXED20K_ANALYSIS.json"
    report_md = output_dir / "STAGE24_4A_FIXED20K_REPORT.md"

    specs = [
        method_spec(root, method, seed)
        for method in METHOD_ORDER
        for seed in SEEDS
    ]

    for spec in specs:
        for key in ("config", "checkpoint"):
            path = Path(spec[key])
            print("exists={} {}={}".format(path.is_file(), key, path))
            if not path.is_file():
                raise FileNotFoundError(path)

    reference_config = read_yaml(Path(specs[0]["config"]))
    lq_root, gt_root, split_name = find_dataset_roots(reference_config, root)

    lq_map = build_image_map(lq_root, "LQ")
    gt_map = build_image_map(gt_root, "GT")
    common_keys = sorted(set(lq_map) & set(gt_map))

    if not common_keys:
        raise RuntimeError("No matched LQ/GT images.")

    if args.max_images > 0:
        common_keys = common_keys[: int(args.max_images)]

    if args.max_images == 0 and len(common_keys) != 100:
        raise RuntimeError(
            "Expected 100 matched images, found {}.".format(len(common_keys))
        )

    print()
    print("Selected split = {}".format(split_name))
    print("LQ root = {}".format(lq_root))
    print("GT root = {}".format(gt_root))
    print("Matched images = {}".format(len(common_keys)))

    dataset = []
    for key in common_keys:
        dataset.append(
            {
                "image_key": key,
                "image_name": lq_map[key].name,
                "input_rgb": read_rgb(lq_map[key]),
                "gt_rgb": read_rgb(gt_map[key]),
            }
        )

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available.")

    device = torch.device("cuda:0")
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

    print("Device = {}".format(torch.cuda.get_device_name(0)))

    raw_rows: List[dict] = []
    per_image_rows: List[dict] = []

    if not args.no_resume:
        raw_rows = read_existing_csv(raw_csv)
        per_image_rows = read_existing_csv(per_image_csv)

    complete_keys = {
        (str(row["method"]), int(row["seed"]))
        for row in raw_rows
        if int(row.get("image_count", 0)) == len(dataset)
    }

    per_image_counts = defaultdict(int)
    for row in per_image_rows:
        per_image_counts[
            (str(row["method"]), int(row["seed"]))
        ] += 1

    for spec in specs:
        key = (str(spec["method"]), int(spec["seed"]))

        if (
            key in complete_keys
            and per_image_counts[key] == len(dataset)
        ):
            print("SKIP completed evaluation: method={} seed={}".format(*key))
            continue

        print()
        print("=" * 116)
        print(
            "Evaluating method={} seed={} checkpoint={}".format(
                spec["method"],
                spec["seed"],
                spec["checkpoint"],
            )
        )
        print("=" * 116)

        network, network_type, config = build_network_from_config(
            root,
            Path(spec["config"]),
        )

        if network_type != spec["expected_type"]:
            raise RuntimeError(
                "Network type mismatch for {} seed {}: expected {}, got {}"
                .format(
                    spec["method"],
                    spec["seed"],
                    spec["expected_type"],
                    network_type,
                )
            )

        network = network.to(device)
        window_size = resolve_window_size(config, args.window_size)

        summary, image_values, state_key = evaluate_checkpoint(
            network=network,
            checkpoint=Path(spec["checkpoint"]),
            dataset=dataset,
            device=device,
            window_size=window_size,
        )

        raw_rows = [
            row for row in raw_rows
            if not (
                str(row["method"]) == str(spec["method"])
                and int(row["seed"]) == int(spec["seed"])
            )
        ]
        per_image_rows = [
            row for row in per_image_rows
            if not (
                str(row["method"]) == str(spec["method"])
                and int(row["seed"]) == int(spec["seed"])
            )
        ]

        raw_row = {
            "method": spec["method"],
            "seed": spec["seed"],
            "iteration": ITERATION,
            **summary,
            "checkpoint_path": str(spec["checkpoint"]),
            "checkpoint_state_key": state_key,
            "network_type": network_type,
            "window_size": window_size,
        }
        raw_rows.append(raw_row)

        for image_row in image_values:
            per_image_rows.append(
                {
                    "method": spec["method"],
                    "seed": spec["seed"],
                    "iteration": ITERATION,
                    **image_row,
                }
            )

        raw_rows.sort(
            key=lambda row: (
                METHOD_ORDER.index(str(row["method"])),
                int(row["seed"]),
            )
        )
        per_image_rows.sort(
            key=lambda row: (
                METHOD_ORDER.index(str(row["method"])),
                int(row["seed"]),
                str(row["image_key"]),
            )
        )

        write_csv_atomic(raw_csv, raw_rows, RAW_FIELDS)
        write_csv_atomic(
            per_image_csv,
            per_image_rows,
            PER_IMAGE_FIELDS,
        )

        print(
            "mean PSNR={:.12f}, mean SSIM={:.12f}, images={}, elapsed={:.2f}s"
            .format(
                summary["mean_psnr"],
                summary["mean_ssim"],
                summary["image_count"],
                summary["elapsed_seconds"],
            )
        )

        del network
        gc.collect()
        torch.cuda.empty_cache()

    expected_raw_count = len(METHOD_ORDER) * len(SEEDS)
    expected_per_image_count = expected_raw_count * len(dataset)

    if len(raw_rows) != expected_raw_count:
        raise RuntimeError(
            "Raw row count mismatch: {} vs {}".format(
                len(raw_rows),
                expected_raw_count,
            )
        )
    if len(per_image_rows) != expected_per_image_count:
        raise RuntimeError(
            "Per-image row count mismatch: {} vs {}".format(
                len(per_image_rows),
                expected_per_image_count,
            )
        )

    index = {
        (str(row["method"]), int(row["seed"])): row
        for row in raw_rows
    }

    legacy_validation_rows = []
    legacy_reproduction_ok = True

    for key, expected in EXPECTED_LEGACY_20K.items():
        row = index[key]
        measured_psnr = float(row["mean_psnr"])
        measured_ssim = float(row["mean_ssim"])
        expected_psnr, expected_ssim = expected

        psnr_error = abs(measured_psnr - expected_psnr)
        ssim_error = abs(measured_ssim - expected_ssim)
        row_ok = (
            psnr_error <= args.psnr_tolerance
            and ssim_error <= args.ssim_tolerance
        )
        legacy_reproduction_ok = legacy_reproduction_ok and row_ok

        legacy_validation_rows.append(
            {
                "method": key[0],
                "seed": key[1],
                "expected_psnr": expected_psnr,
                "measured_psnr": measured_psnr,
                "psnr_abs_error": psnr_error,
                "expected_ssim": expected_ssim,
                "measured_ssim": measured_ssim,
                "ssim_abs_error": ssim_error,
                "ok": row_ok,
            }
        )

    paired_rows = build_paired_vs_hard(raw_rows)
    per_image_paired_rows = build_per_image_paired_vs_hard(per_image_rows)
    aggregate_rows = build_aggregate(raw_rows)
    candidate_rows = build_candidate_summary(
        paired_rows,
        per_image_paired_rows,
    )
    hard_repro_rows = build_hard_reproduction(raw_rows)

    write_csv_atomic(
        paired_csv,
        paired_rows,
        PAIRED_VS_HARD_FIELDS,
    )
    write_csv_atomic(
        per_image_paired_csv,
        per_image_paired_rows,
        PER_IMAGE_PAIRED_VS_HARD_FIELDS,
    )
    write_csv_atomic(
        aggregate_csv,
        aggregate_rows,
        AGGREGATE_FIELDS,
    )
    write_csv_atomic(
        candidate_csv,
        candidate_rows,
        CANDIDATE_SUMMARY_FIELDS,
    )
    write_csv_atomic(
        hard_repro_csv,
        hard_repro_rows,
        HARD_REPRO_FIELDS,
    )

    audit_ok = bool(
        len(raw_rows) == expected_raw_count
        and len(per_image_rows) == expected_per_image_count
        and len(paired_rows) == len(CANDIDATE_METHODS) * len(SEEDS)
        and len(per_image_paired_rows)
        == len(CANDIDATE_METHODS) * len(SEEDS) * len(dataset)
        and legacy_reproduction_ok
    )

    analysis = {
        "protocol": {
            "dataset_split": split_name,
            "lq_root": str(lq_root),
            "gt_root": str(gt_root),
            "image_count": len(dataset),
            "iteration": ITERATION,
            "metric": "RGB MATLAB-style PSNR/SSIM on uint8 rounded output",
            "checkpoint_selection": "fixed net_g_20000.pth for every method",
        },
        "counts": {
            "raw_rows": len(raw_rows),
            "expected_raw_rows": expected_raw_count,
            "per_image_rows": len(per_image_rows),
            "expected_per_image_rows": expected_per_image_count,
            "paired_vs_hard_rows": len(paired_rows),
            "per_image_paired_vs_hard_rows": len(per_image_paired_rows),
        },
        "legacy_20k_validation": {
            "rows": legacy_validation_rows,
            "ok": legacy_reproduction_ok,
            "psnr_tolerance": args.psnr_tolerance,
            "ssim_tolerance": args.ssim_tolerance,
        },
        "aggregate": aggregate_rows,
        "candidate_summary": candidate_rows,
        "hard_training_reproduction": hard_repro_rows,
        "audit_ok": audit_ok,
    }

    analysis_json.write_text(
        json.dumps(analysis, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    report = [
        "# Stage 24.4A fixed-20k evaluation",
        "",
        "## Audit",
        "",
        "- Models evaluated: `{}/{}`".format(
            len(raw_rows),
            expected_raw_count,
        ),
        "- Per-image rows: `{}/{}`".format(
            len(per_image_rows),
            expected_per_image_count,
        ),
        "- Legacy 20k protocol reproduction: `{}`".format(
            legacy_reproduction_ok
        ),
        "- Fixed checkpoint: `net_g_20000.pth`.",
        "- Metric: RGB MATLAB-style PSNR/SSIM on rounded uint8 output.",
        "",
        "## New-method aggregate",
        "",
        "| Method | Mean PSNR | Seed std | Mean SSIM | Seed std |",
        "|---|---:|---:|---:|---:|",
    ]

    aggregate_index = {
        row["method"]: row
        for row in aggregate_rows
    }

    for method in NEW_METHODS:
        row = aggregate_index[method]
        report.append(
            "| {} | {:.6f} | {:.6f} | {:.6f} | {:.6f} |"
            .format(
                method,
                row["mean_psnr"],
                row["seed_std_psnr_ddof0"],
                row["mean_ssim"],
                row["seed_std_ssim_ddof0"],
            )
        )

    report.extend(
        [
            "",
            "## Candidate deltas relative to new Hard-CGR",
            "",
            (
                "| Candidate | Mean ΔPSNR | PSNR wins | Mean ΔSSIM | "
                "SSIM wins | Both-metric wins |"
            ),
            "|---|---:|---:|---:|---:|---:|",
        ]
    )

    for row in candidate_rows:
        report.append(
            "| {} | {:+.6f} | {}/2 | {:+.6f} | {}/2 | {}/2 |"
            .format(
                row["candidate_method"],
                row["mean_delta_psnr_vs_hard"],
                row["positive_seed_count_psnr"],
                row["mean_delta_ssim_vs_hard"],
                row["positive_seed_count_ssim"],
                row["both_metrics_positive_seed_count"],
            )
        )

    report.extend(
        [
            "",
            "## Interpretation discipline",
            "",
            (
                "This two-seed 20k experiment is a screening diagnostic. "
                "It is not sufficient for significance claims or final "
                "paper conclusions."
            ),
            (
                "The LOLv2-real configuration resolves to the official Test "
                "directory. Do not report a post-hoc best checkpoint or keep "
                "searching many alpha values on these same images."
            ),
            "",
            "## Final control",
            "",
            "- `STAGE24_4A_FIXED20K_EVALUATION_OK = {}`".format(audit_ok),
        ]
    )

    report_md.write_text(
        "\n".join(report) + "\n",
        encoding="utf-8",
    )

    print()
    print("=" * 116)
    print("STAGE 24.4A FIXED-20K FINAL CONTROL")
    print("=" * 116)
    print(
        "RAW_ROWS = {}/{}".format(
            len(raw_rows),
            expected_raw_count,
        )
    )
    print(
        "PER_IMAGE_ROWS = {}/{}".format(
            len(per_image_rows),
            expected_per_image_count,
        )
    )
    print(
        "PAIRED_VS_HARD_ROWS = {}/{}".format(
            len(paired_rows),
            len(CANDIDATE_METHODS) * len(SEEDS),
        )
    )
    print(
        "PER_IMAGE_PAIRED_ROWS = {}/{}".format(
            len(per_image_paired_rows),
            len(CANDIDATE_METHODS) * len(SEEDS) * len(dataset),
        )
    )
    print(
        "LEGACY_20K_PROTOCOL_REPRODUCTION_OK = {}".format(
            legacy_reproduction_ok
        )
    )

    print()
    print("Candidate summary relative to new Hard-CGR:")
    for row in candidate_rows:
        print(
            "  {}: mean_delta_psnr={:+.6f}, psnr_wins={}/2, "
            "mean_delta_ssim={:+.6f}, ssim_wins={}/2, "
            "both_wins={}/2".format(
                row["candidate_method"],
                row["mean_delta_psnr_vs_hard"],
                row["positive_seed_count_psnr"],
                row["mean_delta_ssim_vs_hard"],
                row["positive_seed_count_ssim"],
                row["both_metrics_positive_seed_count"],
            )
        )

    print()
    print(
        "STAGE24_4A_FIXED20K_EVALUATION_OK = {}".format(audit_ok)
    )
    print("Output directory = {}".format(output_dir))

    if not audit_ok:
        raise RuntimeError("Stage24.4A fixed-20k evaluation failed.")


if __name__ == "__main__":
    main()
