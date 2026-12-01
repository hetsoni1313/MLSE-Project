#!/usr/bin/env python3
"""Measure empirical host memory bandwidth using a NumPy STREAM-style test.

Saves JSON output under `results/hardware_bandwidth_<ts>.json` and updates
`results/hardware_bandwidth_latest.json`.

Note on theory vs measurement:
    Theoretical peak DRAM bandwidth (e.g., 120 GB/s on Apple M4) assumes all
    memory channels saturated simultaneously by native C/Metal kernels. A single
    NumPy process in Python/ARM64 observes lower bandwidth due to single-process
    dispatch, page allocation, and write-allocate cache behavior.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import yaml

_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(_ROOT))

from llmops_governance.hardware import build_result_envelope, collect_hardware_info  # noqa: E402

_BYTES_PER_MB = 1024 * 1024
_BYTES_PER_GB_DECIMAL = 1e9


def run_stream_benchmark(
    array_mb: int = 128,
    repeats: int = 7,
    warmup: int = 2,
) -> dict[str, object]:
    """Run STREAM-style Copy and Triad tests on float64 NumPy arrays."""
    n_bytes = array_mb * _BYTES_PER_MB
    n_elems = n_bytes // 8  # float64 = 8 bytes
    rng = np.random.default_rng(42)

    src = rng.random(n_elems, dtype=np.float64)
    dst = np.empty(n_elems, dtype=np.float64)
    c_arr = rng.random(n_elems, dtype=np.float64)
    scalar = 3.0

    # Warmup passes to page-in memory before timing
    for _ in range(warmup):
        np.copyto(dst, src)
        np.multiply(scalar, c_arr, out=dst)
        np.add(src, dst, out=dst)

    copy_speeds: list[float] = []
    triad_speeds: list[float] = []

    for _ in range(repeats):
        t0 = time.perf_counter()
        np.copyto(dst, src)
        dt_copy = time.perf_counter() - t0
        # Copy transfers 2 * n_bytes (read src + write dst)
        copy_gbps = (2.0 * n_bytes) / max(dt_copy, 1e-9) / _BYTES_PER_GB_DECIMAL
        copy_speeds.append(copy_gbps)

        t1 = time.perf_counter()
        np.multiply(scalar, c_arr, out=dst)
        np.add(src, dst, out=dst)
        dt_triad = time.perf_counter() - t1
        # Two vectorized passes over dst/src/c_arr -> minimum 3 * n_bytes traffic
        triad_gbps = (3.0 * n_bytes) / max(dt_triad, 1e-9) / _BYTES_PER_GB_DECIMAL
        triad_speeds.append(triad_gbps)

    return {
        "array_size_mb": array_mb,
        "repeats": repeats,
        "warmup": warmup,
        "copy_bandwidth_gbps": round(float(np.median(copy_speeds)), 3),
        "copy_max_gbps": round(float(np.max(copy_speeds)), 3),
        "copy_samples_gbps": [round(x, 3) for x in copy_speeds],
        "triad_bandwidth_gbps": round(float(np.median(triad_speeds)), 3),
        "triad_max_gbps": round(float(np.max(triad_speeds)), 3),
        "best_bandwidth_gbps": round(float(max(np.max(copy_speeds), np.max(triad_speeds))), 3),
        "notes": (
            "NumPy single-process STREAM Copy (2x array bytes) / Triad (3x array bytes). "
            "Typically lower than multi-channel Metal/GPU theoretical peak (120 GB/s on M4)."
        ),
    }


def _update_hardware_yaml(measured_gbps: float, config_path: Path) -> None:
    if not config_path.exists():
        return
    with config_path.open() as fh:
        data = yaml.safe_load(fh) or {}
    hw = data.setdefault("hardware", {})
    hw["measured_stream_bandwidth_gbps"] = round(measured_gbps, 3)
    header = (
        "# Hardware & Memory Bandwidth Configuration\n"
        "# Used for Memory Bandwidth Utilization (MBU) and roofline calculations.\n"
        "#\n"
        "# `bandwidth_source` selects the denominator for MBU:\n"
        '#   - "configured_peak": theoretical DRAM peak (120.0 GB/s on Apple M4)\n'
        '#   - "measured_stream": empirical STREAM copy bandwidth (measure_bandwidth.py)\n\n'
    )
    with config_path.open("w") as fh:
        fh.write(header)
        yaml.safe_dump(data, fh, sort_keys=False)


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure host memory bandwidth via NumPy STREAM")
    parser.add_argument("--array-mb", type=int, default=128, help="Array size in MB (default: 128)")
    parser.add_argument("--repeats", type=int, default=7, help="Measured iterations (default: 7)")
    parser.add_argument("--warmup", type=int, default=2, help="Warmup iterations (default: 2)")
    parser.add_argument("--out", type=str, default="", help="Optional output JSON path")
    parser.add_argument(
        "--update-config",
        action="store_true",
        help="Write measured_stream_bandwidth_gbps into configs/hardware.yaml",
    )
    args = parser.parse_args()

    stream_res = run_stream_benchmark(
        array_mb=args.array_mb,
        repeats=args.repeats,
        warmup=args.warmup,
    )
    hw_info = collect_hardware_info()
    hw_info["measured_stream_bandwidth_gbps"] = stream_res["copy_bandwidth_gbps"]
    envelope = build_result_envelope(
        benchmark="hardware_stream_bandwidth",
        model_file=None,
        results=stream_res,
        is_dry_run=False,
        hardware=hw_info,
    )

    results_dir = _ROOT / "results"
    results_dir.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(UTC).strftime("%Y%m%d_%H%M%S")
    out_path = Path(args.out) if args.out else results_dir / f"hardware_bandwidth_{ts}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w") as fh:
        json.dump(envelope, fh, indent=2)

    latest_path = results_dir / "hardware_bandwidth_latest.json"
    with latest_path.open("w") as fh:
        json.dump(envelope, fh, indent=2)

    if args.update_config:
        _update_hardware_yaml(
            float(stream_res["copy_bandwidth_gbps"]),  # type: ignore[arg-type]
            _ROOT / "configs" / "hardware.yaml",
        )

    sys.stdout.write(
        f"Host CPU: {envelope['hardware']['cpu']} | "
        f"Configured Peak: {envelope['hardware']['configured_peak_bandwidth_gbps']} GB/s\n"
        f"STREAM Copy Median: {stream_res['copy_bandwidth_gbps']} GB/s "
        f"(max {stream_res['copy_max_gbps']} GB/s)\n"
        f"STREAM Triad Median: {stream_res['triad_bandwidth_gbps']} GB/s\n"
        f"Saved: {out_path}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
