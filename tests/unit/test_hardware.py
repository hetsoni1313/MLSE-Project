"""Unit tests for hardware inspection, GGUF metadata parsing, and MBU math."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import pytest

from llmops_governance.hardware import (
    build_result_envelope,
    collect_hardware_info,
    compute_achieved_bandwidth_gbps,
    compute_mbu,
    compute_predicted_tpot_ms,
    estimate_kv_bytes_from_gguf,
    estimate_kv_bytes_per_token,
    get_model_bytes,
    get_peak_bandwidth_gbps,
    parse_gguf_metadata,
)


def _pack_gguf_str(text: str) -> bytes:
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _write_synthetic_gguf(path: Path) -> Path:
    """Create a minimal valid GGUF v3 header matching Qwen2.5-1.5B dimensions."""
    kv_entries: list[tuple[str, int, bytes]] = [
        ("general.architecture", 8, _pack_gguf_str("qwen2")),
        ("general.name", 8, _pack_gguf_str("Qwen2.5-1.5B-Test")),
        ("qwen2.block_count", 4, struct.pack("<I", 28)),
        ("qwen2.attention.head_count", 4, struct.pack("<I", 12)),
        ("qwen2.attention.head_count_kv", 4, struct.pack("<I", 2)),
        ("qwen2.embedding_length", 4, struct.pack("<I", 1536)),
        ("qwen2.context_length", 4, struct.pack("<I", 32768)),
    ]
    buf = bytearray()
    buf.extend(b"GGUF")
    buf.extend(struct.pack("<I", 3))  # version 3
    buf.extend(struct.pack("<QQ", 0, len(kv_entries)))
    for key, val_type, payload in kv_entries:
        buf.extend(_pack_gguf_str(key))
        buf.extend(struct.pack("<I", val_type))
        buf.extend(payload)
    # Pad extra bytes so file size is non-trivial
    buf.extend(b"\x00" * 64)
    path.write_bytes(bytes(buf))
    return path


class TestMbuMath:
    def test_compute_mbu_nominal(self) -> None:
        # 1 GB model read in 10 ms at 120 GB/s -> achieved 100 GB/s -> MBU = 100/120
        mbu = compute_mbu(1_000_000_000, 10.0, 120.0)
        assert mbu is not None
        assert math.isclose(mbu, 1.0 / 1.2, rel_tol=1e-6)

    @pytest.mark.parametrize(
        ("model_bytes", "tpot_ms", "bw_gbps"),
        [
            (1_000_000, None, 120.0),
            (1_000_000, 0.0, 120.0),
            (1_000_000, -1.0, 120.0),
            (1_000_000, float("nan"), 120.0),
            (1_000_000, float("inf"), 120.0),
            (None, 10.0, 120.0),
            (0, 10.0, 120.0),
            (1_000_000, 10.0, None),
            (1_000_000, 10.0, 0.0),
        ],
    )
    def test_compute_mbu_invalid_returns_none(
        self,
        model_bytes: float | None,
        tpot_ms: float | None,
        bw_gbps: float | None,
    ) -> None:
        assert compute_mbu(model_bytes, tpot_ms, bw_gbps) is None

    def test_achieved_and_predicted_tpot(self) -> None:
        pred = compute_predicted_tpot_ms(1_200_000_000, 120.0)
        assert pred is not None
        assert math.isclose(pred, 10.0, rel_tol=1e-6)
        bw = compute_achieved_bandwidth_gbps(1_200_000_000, 10.0)
        assert bw is not None
        assert math.isclose(bw, 120.0, rel_tol=1e-6)


class TestModelAndGguf:
    def test_get_model_bytes(self, tmp_path: Path) -> None:
        model_file = tmp_path / "dummy.gguf"
        model_file.write_bytes(b"abc123")
        assert get_model_bytes(model_file) == 6

    def test_get_model_bytes_missing(self, tmp_path: Path) -> None:
        with pytest.raises(FileNotFoundError):
            get_model_bytes(tmp_path / "missing.gguf")

    def test_gguf_metadata_and_kv_estimate(self, tmp_path: Path) -> None:
        gguf = _write_synthetic_gguf(tmp_path / "qwen_test.gguf")
        meta = parse_gguf_metadata(gguf)
        assert meta["architecture"] == "qwen2"
        assert meta["n_layers"] == 28
        assert meta["n_kv_heads"] == 2
        assert meta["head_dim"] == 128

        kv = estimate_kv_bytes_from_gguf(gguf)
        assert kv["kv_bytes_per_token"] == estimate_kv_bytes_per_token(28, 2, 128, 2)
        assert kv["kv_bytes_per_token"] == 28_672


class TestHardwareConfigAndInfo:
    def test_bandwidth_selection(self, tmp_path: Path) -> None:
        cfg = tmp_path / "hardware.yaml"
        cfg.write_text(
            "hardware:\n"
            "  peak_bandwidth_gbps: 120.0\n"
            "  measured_stream_bandwidth_gbps: 68.5\n"
            "  bandwidth_source: configured_peak\n"
        )
        assert get_peak_bandwidth_gbps(config_path=cfg) == 120.0
        assert get_peak_bandwidth_gbps(source="measured_stream", config_path=cfg) == 68.5
        assert get_peak_bandwidth_gbps(override_gbps=100.0, config_path=cfg) == 100.0

    def test_collect_hardware_info_and_envelope(self) -> None:
        info = collect_hardware_info(threads=4, n_gpu_layers=0)
        assert info["threads"] == 4
        assert info["effective_bandwidth_gbps"] > 0
        env = build_result_envelope(
            benchmark="unit_test",
            model_file="test.gguf",
            results={"metric": 1.0},
            is_dry_run=True,
            hardware=info,
        )
        assert "timestamp" in env
        assert "git_sha" in env
        assert env["model_file"] == "test.gguf"
        assert env["is_dry_run"] is True
