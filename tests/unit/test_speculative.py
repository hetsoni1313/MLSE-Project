"""Unit tests for Task 3 speculative decoding (Mode A) & cascade/verify (Mode B)."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml

from llmops_governance.config.settings import Settings
from llmops_governance.llama_client import LlamaStreamClient, MockLlamaTransport
from llmops_governance.speculative import (
    CascadeVerifyRunner,
    LocalSpeculativeRunner,
    build_theory_vs_measured_table,
    expected_accepted_tokens,
    make_mock_json_api_transport,
)
from llmops_governance.speculative import (
    theoretical_speculative_speedup as calc_speedup,
)


class TestSpeculativeTheory:
    def test_expected_accepted_tokens_formula(self) -> None:
        assert math.isclose(expected_accepted_tokens(0.0, 4), 1.0, rel_tol=1e-9)
        assert math.isclose(expected_accepted_tokens(1.0, 4), 5.0, rel_tol=1e-9)
        # (1 - 0.8^5) / (1 - 0.8) = (1 - 0.32768) / 0.2 = 3.3616
        assert math.isclose(expected_accepted_tokens(0.8, 4), 3.3616, rel_tol=1e-6)
        assert calc_speedup(0.8, 4, 0.2) == pytest.approx(3.3616 / 1.8)

        with pytest.raises(ValueError, match="alpha"):
            expected_accepted_tokens(1.2, 4)
        with pytest.raises(ValueError, match="draft_tokens_k"):
            expected_accepted_tokens(0.8, -1)


class TestSpeculativeRunners:
    @pytest.mark.asyncio
    async def test_mode_a_local_speculative_with_mocked_transports(self) -> None:
        dataset = [
            {"text": "How do I change my PIN?", "label": "change_pin"},
            {"text": "My card was stolen", "label": "lost_or_stolen_card"},
            {"text": "Why is my transfer pending?", "label": "pending_transfer"},
        ]
        lookup = {d["text"]: d["label"] for d in dataset}

        def _factory(body: dict[str, Any], _path: str) -> tuple[list[str], int]:
            msg = body["messages"][-1]["content"].split(": ", 1)[1]
            lbl = lookup[msg]
            return [lbl[:5], lbl[5:]], 30

        base_client = LlamaStreamClient(
            transport=MockLlamaTransport(
                response_factory=_factory, ttft_delay_s=0.006, tpot_delay_s=0.012
            )
        )
        spec_client = LlamaStreamClient(
            transport=MockLlamaTransport(
                response_factory=_factory,
                ttft_delay_s=0.006,
                tpot_delay_s=0.004,
                extra_timings={"draft_accepted_n": 16, "draft_n": 20},
            )
        )
        runner = LocalSpeculativeRunner(
            baseline_client=base_client,
            speculative_client=spec_client,
            draft_tokens_k=4,
        )
        res = await runner.evaluate(dataset)
        await base_client.close()
        await spec_client.close()

        assert res.status == "completed"
        assert res.pattern_type == "true_token_level_speculative"
        assert res.acceptance_rate == pytest.approx(0.8)
        assert res.expected_tokens_per_step == pytest.approx(3.3616, rel=1e-4)
        assert res.theoretical_speedup == pytest.approx(3.3616 / 1.8, rel=1e-4)
        assert res.accuracy_with_mode == 1.0
        assert res.tokens_per_sec_with is not None
        assert res.tokens_per_sec_without is not None
        assert res.tokens_per_sec_with > res.tokens_per_sec_without
        assert res.measured_speedup is not None
        assert res.measured_speedup > 1.0

    @pytest.mark.asyncio
    async def test_mode_b_cascade_verify_and_graceful_disable(self) -> None:
        dataset = [
            {"text": "Change PIN", "label": "change_pin"},
            {"text": "Stolen card", "label": "lost_or_stolen_card"},
        ]
        # Disabled cleanly when API key is missing and no injected transport
        draft_client = LlamaStreamClient(
            transport=MockLlamaTransport(response_factory=lambda _b, _p: (["change_pin"], 20))
        )
        disabled_runner = CascadeVerifyRunner(draft_client=draft_client, api_key="")
        disabled_res = await disabled_runner.evaluate(dataset)
        assert disabled_res.status == "disabled"
        assert disabled_res.disabled_reason is not None

        # Active with mocked draft (gets 1 right, 1 wrong) + verifier overrides wrong draft
        def _draft_factory(body: dict[str, Any], _path: str) -> tuple[list[str], int]:
            txt = body["messages"][-1]["content"]
            return (["change_", "pin"] if "PIN" in txt else ["activate_", "my_card"]), 20

        class _OracleVerifierTransport(httpx.AsyncBaseTransport):
            async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
                body = json.loads(request.content.decode())
                user_msg = body["messages"][-1]["content"]
                if "Draft label:" in user_msg:
                    reply = "CONFIRM" if "Change PIN" in user_msg else "lost_or_stolen_card"
                    return httpx.Response(
                        200,
                        json={
                            "choices": [
                                {
                                    "message": {"content": reply},
                                    "logprobs": {"content": [{"logprob": -0.02}]},
                                }
                            ],
                            "usage": {"prompt_tokens": 50, "completion_tokens": 2},
                        },
                    )
                ans = "change_pin" if "PIN" in user_msg else "lost_or_stolen_card"
                return httpx.Response(
                    200,
                    json={
                        "choices": [{"message": {"content": ans}}],
                        "usage": {"prompt_tokens": 400, "completion_tokens": 4},
                    },
                )

        draft_client2 = LlamaStreamClient(
            transport=MockLlamaTransport(
                response_factory=_draft_factory, ttft_delay_s=0.002, tpot_delay_s=0.001
            )
        )
        runner = CascadeVerifyRunner(
            draft_client=draft_client2,
            api_key="sk-test",
            api_transport=_OracleVerifierTransport(),
        )
        res_b = await runner.evaluate(dataset)
        await draft_client.close()
        await draft_client2.close()

        assert res_b.status == "completed"
        assert res_b.pattern_type == "cascade_verify_approximation"
        assert res_b.acceptance_rate == 0.5  # 1 confirmed, 1 overridden
        assert res_b.accuracy_verifier_only == 1.0
        assert res_b.accuracy_with_mode == 1.0
        assert res_b.api_tokens_saved_pct is not None
        assert res_b.api_tokens_saved_pct > 70.0
        assert res_b.cost_per_1k_requests_with > 0

        table = build_theory_vs_measured_table([res_b, disabled_res])
        assert "cascade_verify_approximation" in table
        assert "DISABLED" in table


class TestSpeculativeConfigAndScript:
    def test_model_yaml_has_speculative_section(self) -> None:
        raw = yaml.safe_load(Path("configs/model.yaml").read_text())
        assert "speculative" in raw
        assert raw["speculative"]["enabled"] is False
        assert raw["speculative"]["draft_tokens_k"] == 4
        assert raw["speculative"]["verifier"] in ("local", "api")

        settings = Settings.from_yaml()
        assert settings.model.speculative.enabled is False
        assert settings.model.speculative.draft_tokens_k == 4

    def test_benchmark_speculative_dry_run_and_disabled(self, tmp_path: Path) -> None:
        from scripts.benchmark_speculative import run_speculative_benchmark

        out_dry = tmp_path / "spec_dry.json"
        args = argparse.Namespace(
            mode="both",
            target="Q4_K_M",
            draft="qwen2.5-0.5b-instruct-q4_k_m.gguf",
            model_dir=str(tmp_path),
            dataset="tests/fixtures/golden_sample.json",
            limit=4,
            draft_tokens_k=4,
            server_url="http://127.0.0.1:8081",
            spec_server_url="http://127.0.0.1:8082",
            draft_server_url="http://127.0.0.1:8083",
            out=str(out_dry),
            dry_run=True,
        )
        rc = asyncio.run(run_speculative_benchmark(args))
        assert rc == 0
        payload = json.loads(out_dry.read_text())
        assert payload["is_dry_run"] is True
        assert len(payload["modes"]) == 2
        assert payload["modes"][0]["status"] == "completed"
        assert payload["modes"][1]["status"] == "completed"

        # Without --dry-run and without models/API keys, modes degrade gracefully to disabled
        out_real = tmp_path / "spec_real.json"
        args.dry_run = False
        args.out = str(out_real)
        rc2 = asyncio.run(run_speculative_benchmark(args))
        assert rc2 == 0
        payload2 = json.loads(out_real.read_text())
        assert all(m["status"] == "disabled" for m in payload2["modes"])
        assert callable(make_mock_json_api_transport)
