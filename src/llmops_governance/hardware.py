"""Hardware inspection, GGUF metadata reading, and MBU calculation utilities.

Provides the theoretical & empirical foundations for memory-bandwidth-bound
decode modeling:
    - Model byte footprint (`get_model_bytes`)
    - GGUF binary header metadata & KV-cache per-token size estimation
    - Configured peak vs empirical STREAM bandwidth selection
    - Memory Bandwidth Utilization (MBU) and achieved bandwidth calculations
    - Standardized hardware metadata collection for every `results/` artifact
"""

from __future__ import annotations

import json
import math
import os
import platform
import shutil
import struct
import subprocess
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, BinaryIO

import yaml

from llmops_governance.logging.setup import get_logger

logger = get_logger(__name__)

_PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_HARDWARE_CONFIG = _PROJECT_ROOT / "configs" / "hardware.yaml"
_LATEST_STREAM_RESULT = _PROJECT_ROOT / "results" / "hardware_bandwidth_latest.json"

_BYTES_PER_GB_DECIMAL = 1e9
_BYTES_PER_GIB = float(1024**3)
_MS_PER_SECOND = 0.001
_DEFAULT_PEAK_BANDWIDTH_GBPS = 120.0
_DEFAULT_MIN_OUTPUT_TOKENS_FOR_MBU = 16
_GGUF_MAGIC_LE = b"GGUF"
_GGUF_SKIP_ARRAY_LEN = 512
_GGUF_MAX_ARRAY_DEPTH = 2

# GGUF scalar value type codes -> (struct format, byte width)
_GGUF_SCALAR_FORMATS: dict[int, tuple[str, int]] = {
    0: ("B", 1),  # UINT8
    1: ("b", 1),  # INT8
    2: ("H", 2),  # UINT16
    3: ("h", 2),  # INT16
    4: ("I", 4),  # UINT32
    5: ("i", 4),  # INT32
    6: ("f", 4),  # FLOAT32
    7: ("?", 1),  # BOOL
    10: ("Q", 8),  # UINT64
    11: ("q", 8),  # INT64
    12: ("d", 8),  # FLOAT64
}
_GGUF_TYPE_STRING = 8
_GGUF_TYPE_ARRAY = 9


def get_model_bytes(path: str | Path) -> int:
    """Return the exact size in bytes of a GGUF model file.

    Note:
        For dense autoregressive transformer models at batch size 1, decoding
        each output token streams virtually all quantized model weights from
        memory once. Therefore, GGUF file size closely approximates the model
        weight bytes read per generated token (excluding KV cache reads).
    """
    model_path = Path(path).expanduser()
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    if not model_path.is_file():
        raise IsADirectoryError(f"Expected a model file, got directory: {model_path}")
    return model_path.stat().st_size


def _read_gguf_string(fh: BinaryIO, endian: str) -> str:
    length = struct.unpack(f"{endian}Q", fh.read(8))[0]
    raw = fh.read(length)
    return raw.decode("utf-8", errors="replace")


def _skip_or_read_gguf_value(fh: BinaryIO, val_type: int, endian: str, depth: int = 0) -> Any:
    if val_type in _GGUF_SCALAR_FORMATS:
        fmt, width = _GGUF_SCALAR_FORMATS[val_type]
        return struct.unpack(f"{endian}{fmt}", fh.read(width))[0]
    if val_type == _GGUF_TYPE_STRING:
        return _read_gguf_string(fh, endian)
    if val_type == _GGUF_TYPE_ARRAY:
        elem_type, arr_len = struct.unpack(f"{endian}IQ", fh.read(12))
        if arr_len > _GGUF_SKIP_ARRAY_LEN or depth > _GGUF_MAX_ARRAY_DEPTH:
            # Skip large tokenizer/vocab arrays without allocating Python objects
            if elem_type in _GGUF_SCALAR_FORMATS:
                _, width = _GGUF_SCALAR_FORMATS[elem_type]
                fh.seek(arr_len * width, os.SEEK_CUR)
            else:
                for _ in range(arr_len):
                    _skip_or_read_gguf_value(fh, elem_type, endian, depth + 1)
            return f"<skipped array len={arr_len}>"
        return [_skip_or_read_gguf_value(fh, elem_type, endian, depth + 1) for _ in range(arr_len)]
    raise ValueError(f"Unsupported GGUF metadata type id: {val_type}")


def parse_gguf_metadata(path: str | Path) -> dict[str, Any]:
    """Parse key architectural metadata from a GGUF v2/v3 header in pure Python."""
    model_path = Path(path).expanduser()
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    with model_path.open("rb") as fh:
        magic = fh.read(4)
        if magic != _GGUF_MAGIC_LE:
            raise ValueError(f"Not a valid GGUF file (magic={magic!r}): {model_path}")

        version = struct.unpack("<I", fh.read(4))[0]
        # Heuristic endianness check: versions > 65535 indicate big-endian GGUF
        endian = ">" if version > 65535 else "<"  # noqa: PLR2004
        if endian == ">":
            version = struct.unpack(">I", struct.pack("<I", version))[0]

        if version < 2:  # noqa: PLR2004
            raise ValueError(f"Unsupported GGUF version {version} (requires >= 2)")

        tensor_count, kv_count = struct.unpack(f"{endian}QQ", fh.read(16))
        raw_kv: dict[str, Any] = {}
        for _ in range(kv_count):
            key = _read_gguf_string(fh, endian)
            val_type = struct.unpack(f"{endian}I", fh.read(4))[0]
            raw_kv[key] = _skip_or_read_gguf_value(fh, val_type, endian)

    arch = str(raw_kv.get("general.architecture", ""))
    n_layers = raw_kv.get(f"{arch}.block_count") if arch else None
    n_heads = raw_kv.get(f"{arch}.attention.head_count") if arch else None
    n_kv_heads = raw_kv.get(f"{arch}.attention.head_count_kv", n_heads) if arch else None
    embedding_len = raw_kv.get(f"{arch}.embedding_length") if arch else None
    key_len = raw_kv.get(f"{arch}.attention.key_length") if arch else None
    context_len = raw_kv.get(f"{arch}.context_length") if arch else None

    head_dim: int | None = int(key_len) if key_len is not None else None
    if head_dim is None and embedding_len is not None and n_heads:
        head_dim = int(embedding_len) // int(n_heads)

    return {
        "gguf_version": version,
        "tensor_count": tensor_count,
        "architecture": arch,
        "name": raw_kv.get("general.name", model_path.stem),
        "file_type": raw_kv.get("general.file_type"),
        "n_layers": int(n_layers) if n_layers is not None else None,
        "n_heads": int(n_heads) if n_heads is not None else None,
        "n_kv_heads": int(n_kv_heads) if n_kv_heads is not None else None,
        "embedding_length": int(embedding_len) if embedding_len is not None else None,
        "head_dim": head_dim,
        "context_length": int(context_len) if context_len is not None else None,
        "file_bytes": model_path.stat().st_size,
    }


def estimate_kv_bytes_per_token(
    n_layers: int,
    n_kv_heads: int,
    head_dim: int,
    bytes_per_elem: int = 2,
) -> int:
    """Estimate KV cache bytes read/stored per context token.

    Formula: `2 * n_layers * n_kv_heads * head_dim * bytes_per_elem`,
    where `2` accounts for separate Key and Value projections per layer
    and `bytes_per_elem` defaults to 2 (FP16 KV cache).
    """
    if n_layers <= 0 or n_kv_heads <= 0 or head_dim <= 0 or bytes_per_elem <= 0:
        raise ValueError("All KV architecture dimensions must be positive integers")
    return 2 * n_layers * n_kv_heads * head_dim * bytes_per_elem


def estimate_kv_bytes_from_gguf(
    path: str | Path,
    bytes_per_elem: int = 2,
) -> dict[str, Any]:
    """Parse GGUF architecture metadata and compute KV cache bytes per token."""
    meta = parse_gguf_metadata(path)
    n_layers = meta.get("n_layers")
    n_kv_heads = meta.get("n_kv_heads")
    head_dim = meta.get("head_dim")
    if not (n_layers and n_kv_heads and head_dim):
        raise ValueError(
            f"GGUF metadata incomplete for KV estimation in {path}: "
            f"n_layers={n_layers}, n_kv_heads={n_kv_heads}, head_dim={head_dim}"
        )
    kv_bpt = estimate_kv_bytes_per_token(n_layers, n_kv_heads, head_dim, bytes_per_elem)
    return {
        **meta,
        "bytes_per_elem": bytes_per_elem,
        "kv_bytes_per_token": kv_bpt,
    }


def load_hardware_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load hardware config from `configs/hardware.yaml` with env overrides."""
    path = Path(config_path) if config_path is not None else _DEFAULT_HARDWARE_CONFIG
    raw: dict[str, Any] = {}
    if path.exists():
        with path.open() as fh:
            loaded = yaml.safe_load(fh) or {}
            raw = loaded.get("hardware", loaded)

    cfg: dict[str, Any] = {
        "profile": raw.get("profile", "apple_m4_16gb"),
        "peak_bandwidth_gbps": float(raw.get("peak_bandwidth_gbps", _DEFAULT_PEAK_BANDWIDTH_GBPS)),
        "measured_stream_bandwidth_gbps": raw.get("measured_stream_bandwidth_gbps"),
        "bandwidth_source": str(raw.get("bandwidth_source", "configured_peak")),
        "min_output_tokens_for_mbu": int(
            raw.get("min_output_tokens_for_mbu", _DEFAULT_MIN_OUTPUT_TOKENS_FOR_MBU)
        ),
        "default_threads": int(raw.get("default_threads", 4)),
        "default_n_gpu_layers": int(raw.get("default_n_gpu_layers", 0)),
    }

    env_source = os.getenv("HARDWARE_BANDWIDTH_SOURCE")
    if env_source:
        cfg["bandwidth_source"] = env_source.strip()

    env_peak = os.getenv("PEAK_BANDWIDTH_GBPS")
    if env_peak:
        cfg["peak_bandwidth_gbps"] = float(env_peak)

    env_min_tokens = os.getenv("MIN_OUTPUT_TOKENS_FOR_MBU")
    if env_min_tokens:
        cfg["min_output_tokens_for_mbu"] = int(env_min_tokens)

    return cfg


def _load_latest_stream_gbps(stream_result_path: Path | None = None) -> float | None:
    path = stream_result_path or _LATEST_STREAM_RESULT
    if not path.exists():
        return None
    try:
        with path.open() as fh:
            data = json.load(fh)
        val = data.get("copy_bandwidth_gbps") or data.get("best_bandwidth_gbps")
        if val is not None and float(val) > 0:
            return float(val)
    except Exception:
        return None
    return None


def get_peak_bandwidth_gbps(
    source: str | None = None,
    config_path: str | Path | None = None,
    override_gbps: float | None = None,
    stream_result_path: Path | None = None,
) -> float:
    """Return memory bandwidth in GB/s from config, measured STREAM, or override.

    Theoretical peak bandwidth (`configured_peak`, e.g. 120 GB/s on Apple M4)
    differs from empirical `measured_stream` measured in NumPy because single-
    process Python/CPU vector loops rarely saturate every DRAM channel simultaneously.
    """
    if override_gbps is not None and override_gbps > 0:
        return float(override_gbps)

    cfg = load_hardware_config(config_path)
    chosen_source = (source or cfg["bandwidth_source"] or "configured_peak").strip()

    if chosen_source == "measured_stream":
        cfg_measured = cfg.get("measured_stream_bandwidth_gbps")
        if cfg_measured is not None and float(cfg_measured) > 0:
            return float(cfg_measured)
        latest = _load_latest_stream_gbps(stream_result_path)
        if latest is not None:
            return latest
        logger.warning(
            "measured_stream_unavailable_falling_back_to_peak",
            fallback_gbps=cfg["peak_bandwidth_gbps"],
        )

    return float(cfg["peak_bandwidth_gbps"])


def compute_mbu(
    model_bytes: int | float | None,
    tpot_ms: float | None,
    bandwidth_gbps: float | None,
) -> float | None:
    """Compute Memory Bandwidth Utilization (MBU).

    Formula:
        `MBU = model_bytes / (tpot_ms * 0.001 * bandwidth_gbps * 1e9)`

    Returns `None` (never `0` or `inf`/`NaN`) when `tpot_ms`, `model_bytes`,
    or `bandwidth_gbps` is missing, non-positive, or non-finite.
    """
    if model_bytes is None or tpot_ms is None or bandwidth_gbps is None:
        return None
    try:
        m_bytes = float(model_bytes)
        t_ms = float(tpot_ms)
        bw_gbps = float(bandwidth_gbps)
    except (TypeError, ValueError):
        return None

    if not (math.isfinite(m_bytes) and math.isfinite(t_ms) and math.isfinite(bw_gbps)):
        return None
    if m_bytes <= 0.0 or t_ms <= 0.0 or bw_gbps <= 0.0:
        return None

    denom = t_ms * _MS_PER_SECOND * bw_gbps * _BYTES_PER_GB_DECIMAL
    if denom <= 0.0 or not math.isfinite(denom):
        return None
    mbu = m_bytes / denom
    return mbu if math.isfinite(mbu) else None


def compute_achieved_bandwidth_gbps(
    model_bytes: int | float | None,
    tpot_ms: float | None,
) -> float | None:
    """Compute achieved decode memory bandwidth in GB/s from model_bytes and TPOT."""
    if model_bytes is None or tpot_ms is None:
        return None
    m_bytes = float(model_bytes)
    t_ms = float(tpot_ms)
    if not (math.isfinite(m_bytes) and math.isfinite(t_ms)) or m_bytes <= 0.0 or t_ms <= 0.0:
        return None
    bw = (m_bytes / (t_ms * _MS_PER_SECOND)) / _BYTES_PER_GB_DECIMAL
    return bw if math.isfinite(bw) else None


def compute_predicted_tpot_ms(
    model_bytes: int | float | None,
    bandwidth_gbps: float | None,
    kv_bytes: int | float = 0.0,
) -> float | None:
    """Predict ideal memory-bandwidth-bound TPOT (ms) = (model + kv) / bandwidth."""
    if model_bytes is None or bandwidth_gbps is None:
        return None
    m_bytes = float(model_bytes) + float(kv_bytes)
    bw_gbps = float(bandwidth_gbps)
    if not (math.isfinite(m_bytes) and math.isfinite(bw_gbps)) or m_bytes <= 0.0 or bw_gbps <= 0.0:
        return None
    tpot = (m_bytes / (bw_gbps * _BYTES_PER_GB_DECIMAL)) / _MS_PER_SECOND
    return tpot if math.isfinite(tpot) else None


def get_git_sha() -> str:
    """Return short git commit SHA, or `'unknown'` if unavailable."""
    try:
        proc = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            timeout=5,
            check=False,
        )
        return proc.stdout.strip() if proc.returncode == 0 else "unknown"
    except Exception:
        return "unknown"


def _run_cmd_text(cmd: list[str], timeout: int = 5) -> str | None:
    try:
        proc = subprocess.run(  # noqa: S603
            cmd, capture_output=True, text=True, timeout=timeout, check=False
        )
    except Exception:
        return None
    else:
        out = (proc.stdout or proc.stderr or "").strip()
        return out if proc.returncode == 0 and out else None


def detect_llama_cpp_version() -> str:
    """Detect installed `llama-server` / `llama-cli` version string if present."""
    for binary in ("llama-server", "llama-cli"):
        resolved = shutil.which(binary)
        if resolved:
            ver = _run_cmd_text([resolved, "--version"])
            return ver.splitlines()[0] if ver else f"{binary} (version unknown)"
    return "not_installed"


def _detect_cpu_ram_gpu() -> dict[str, Any]:
    system = platform.system()
    machine = platform.machine()
    cpu_brand = platform.processor() or machine
    ram_bytes: int | None = None
    gpu_desc = "none / unknown"

    if system == "Darwin":
        sysctl_bin = shutil.which("sysctl") or "/usr/sbin/sysctl"
        brand = _run_cmd_text([sysctl_bin, "-n", "machdep.cpu.brand_string"])
        if brand:
            cpu_brand = brand
        mem_str = _run_cmd_text([sysctl_bin, "-n", "hw.memsize"])
        if mem_str and mem_str.isdigit():
            ram_bytes = int(mem_str)
        if machine == "arm64":
            gpu_desc = f"{cpu_brand} Integrated Metal GPU (Unified Memory)"
    else:
        meminfo = Path("/proc/meminfo")
        if meminfo.exists():
            for line in meminfo.read_text().splitlines():
                if line.startswith("MemTotal:"):
                    parts = line.split()
                    if len(parts) >= 2 and parts[1].isdigit():  # noqa: PLR2004
                        ram_bytes = int(parts[1]) * 1024
                    break
        nvidia_smi = shutil.which("nvidia-smi")
        if nvidia_smi:
            nv_out = _run_cmd_text(
                [nvidia_smi, "--query-gpu=name,memory.total", "--format=csv,noheader"]
            )
            if nv_out:
                gpu_desc = nv_out.splitlines()[0]

    return {
        "cpu": cpu_brand,
        "cpu_cores_logical": os.cpu_count() or 0,
        "gpu": gpu_desc,
        "ram_bytes": ram_bytes,
        "ram_gb": round(ram_bytes / _BYTES_PER_GIB, 2) if ram_bytes else None,
        "os": f"{system} {platform.release()}",
        "arch": machine,
        "python_version": platform.python_version(),
    }


def collect_hardware_info(
    *,
    threads: int | None = None,
    n_gpu_layers: int | None = None,
    bandwidth_source: str | None = None,
    bandwidth_gbps: float | None = None,
    config_path: str | Path | None = None,
) -> dict[str, Any]:
    """Capture host CPU/GPU, RAM, OS, llama.cpp version, and runtime settings."""
    cfg = load_hardware_config(config_path)
    chosen_source = bandwidth_source or cfg["bandwidth_source"]
    effective_bw = get_peak_bandwidth_gbps(
        source=chosen_source,
        config_path=config_path,
        override_gbps=bandwidth_gbps,
    )
    host = _detect_cpu_ram_gpu()
    return {
        **host,
        "profile": cfg["profile"],
        "llama_cpp_version": detect_llama_cpp_version(),
        "threads": threads if threads is not None else cfg["default_threads"],
        "n_gpu_layers": n_gpu_layers if n_gpu_layers is not None else cfg["default_n_gpu_layers"],
        "bandwidth_source": chosen_source,
        "configured_peak_bandwidth_gbps": cfg["peak_bandwidth_gbps"],
        "measured_stream_bandwidth_gbps": (
            cfg.get("measured_stream_bandwidth_gbps") or _load_latest_stream_gbps()
        ),
        "effective_bandwidth_gbps": effective_bw,
    }


def build_result_envelope(
    *,
    benchmark: str,
    model_file: str | list[str] | None,
    results: dict[str, Any],
    is_dry_run: bool = False,
    hardware: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Wrap benchmark output with standard provenance fields required in `results/`."""
    return {
        "benchmark": benchmark,
        "timestamp": datetime.now(UTC).isoformat(),
        "git_sha": get_git_sha(),
        "model_file": model_file,
        "is_dry_run": is_dry_run,
        "hardware": hardware or collect_hardware_info(),
        **results,
    }
