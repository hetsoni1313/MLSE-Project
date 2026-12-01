"""Speculative decoding (Mode A) & API Cascade/Verify approximation (Mode B).

Architectural boundary (honest design):
    - Mode A (`LocalSpeculativeRunner`): true token-level speculative decoding
      running in `llama.cpp` (`--model-draft` + `--draft K`) where a small draft
      model proposes `K` tokens in sequence and the larger local target model
      verifies them in parallel within one forward pass.
    - Mode B (`CascadeVerifyRunner`): sequence-level **cascade / verify**
      pattern for commercial chat APIs (since OpenAI-style chat endpoints do not
      expose draft-token parallel verification). A small local model drafts a
      Banking77 label and the commercial API confirms or overrides it using a
      compact prompt, trading prompt token savings and agreement rate rather than
      claiming token-level speculative decoding.
"""

from __future__ import annotations

import json
import os
import statistics
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
from evaluation.cost import CostCalculator, PricingAssumptions
from evaluation.metrics import compute_accuracy

from llmops_governance.llama_client import LlamaStreamClient, StreamingResult
from llmops_governance.logging.setup import get_logger
from llmops_governance.utils.validation import normalize_label

logger = get_logger(__name__)

_HTTP_OK = 200
_ALPHA_ONE_TOL = 1e-9
_LOCAL_QUERY_COST_BASE = 0.25 / 200.0  # matches CostCalculator base default ($0.00125/req)


def expected_accepted_tokens(alpha: float, k: int) -> float:
    """Compute theoretical expected accepted tokens per draft step.

    Formula:
        `E[tokens] = (1 - alpha^(k + 1)) / (1 - alpha)`
    (handles `alpha == 1.0` smoothly as `k + 1`).
    """
    if k < 0:
        raise ValueError(f"draft_tokens_k must be >= 0, got {k}")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError(f"Acceptance rate alpha must be in [0, 1], got {alpha}")
    if abs(1.0 - alpha) < _ALPHA_ONE_TOL:
        return float(k + 1)
    return (1.0 - (alpha ** (k + 1))) / (1.0 - alpha)


def theoretical_speculative_speedup(
    alpha: float,
    k: int,
    draft_to_target_cost: float = 0.2,
) -> float:
    """Compute theoretical speedup = E[accepted_tokens] / (1 + k * c_draft)."""
    denom = 1.0 + max(k, 0) * max(draft_to_target_cost, 0.0)
    return expected_accepted_tokens(alpha, k) / denom


@dataclass
class SpeculativeModeResult:
    """Normalized benchmark output for a single speculative/cascade mode."""

    mode_name: str
    pattern_type: str
    status: str  # "completed" | "disabled"
    disabled_reason: str | None = None
    draft_tokens_k: int = 4
    total_requests: int = 0
    acceptance_rate: float | None = None
    expected_tokens_per_step: float | None = None
    theoretical_speedup: float | None = None
    measured_speedup: float | None = None
    tokens_per_sec_without: float | None = None
    tokens_per_sec_with: float | None = None
    mean_latency_ms_without: float | None = None
    mean_latency_ms_with: float | None = None
    api_tokens_baseline: int = 0
    api_tokens_used: int = 0
    api_tokens_saved_pct: float | None = None
    cost_per_1k_requests_without: float = 0.0
    cost_per_1k_requests_with: float = 0.0
    accuracy_verifier_only: float | None = None
    accuracy_with_mode: float | None = None
    accuracy_delta: float | None = None
    notes: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        """Serialize mode summary cleanly for JSON artifacts."""
        return {
            "mode_name": self.mode_name,
            "pattern_type": self.pattern_type,
            "status": self.status,
            "disabled_reason": self.disabled_reason,
            "draft_tokens_k": self.draft_tokens_k,
            "total_requests": self.total_requests,
            "acceptance_rate": _r(self.acceptance_rate, 4),
            "expected_tokens_per_step": _r(self.expected_tokens_per_step, 3),
            "theoretical_speedup": _r(self.theoretical_speedup, 3),
            "measured_speedup": _r(self.measured_speedup, 3),
            "tokens_per_sec_without": _r(self.tokens_per_sec_without, 2),
            "tokens_per_sec_with": _r(self.tokens_per_sec_with, 2),
            "mean_latency_ms_without": _r(self.mean_latency_ms_without, 2),
            "mean_latency_ms_with": _r(self.mean_latency_ms_with, 2),
            "api_tokens_baseline": self.api_tokens_baseline,
            "api_tokens_used": self.api_tokens_used,
            "api_tokens_saved_pct": _r(self.api_tokens_saved_pct, 2),
            "cost_per_1k_requests_without": round(self.cost_per_1k_requests_without, 4),
            "cost_per_1k_requests_with": round(self.cost_per_1k_requests_with, 4),
            "accuracy_verifier_only": _r(self.accuracy_verifier_only, 4),
            "accuracy_with_mode": _r(self.accuracy_with_mode, 4),
            "accuracy_delta": _r(self.accuracy_delta, 4),
            "notes": self.notes,
        }


def _r(val: float | None, digits: int) -> float | None:
    return round(val, digits) if val is not None else None


def _extract_acceptance_from_timings(timings: dict[str, Any]) -> tuple[int, int] | None:
    """Extract (accepted, drafted) counts from llama.cpp timings if present."""
    for acc_key, tot_key in (
        ("draft_accepted_n", "draft_n"),
        ("n_accepted", "n_drafted"),
        ("speculative_accepted", "speculative_drafted"),
    ):
        acc = timings.get(acc_key)
        tot = timings.get(tot_key)
        if acc is not None and tot is not None and int(tot) > 0:
            return int(acc), int(tot)
    return None


class LocalSpeculativeRunner:
    """Mode A: True token-level speculative decoding via llama.cpp draft+target."""

    def __init__(
        self,
        *,
        baseline_client: LlamaStreamClient,
        speculative_client: LlamaStreamClient,
        draft_tokens_k: int = 4,
        cost_per_1k_local: float = _LOCAL_QUERY_COST_BASE * 1000.0,
    ) -> None:
        self._baseline = baseline_client
        self._spec = speculative_client
        self._k = draft_tokens_k
        self._cost_per_1k = cost_per_1k_local

    async def evaluate(self, dataset: list[dict[str, str]]) -> SpeculativeModeResult:
        """Compare target-only decoding vs target+draft speculative decoding."""
        if not dataset:
            return SpeculativeModeResult(
                mode_name="mode_a_local_speculative",
                pattern_type="true_token_level_speculative",
                status="disabled",
                disabled_reason="Empty dataset provided",
                draft_tokens_k=self._k,
            )

        base_preds: list[str] = []
        spec_preds: list[str] = []
        ground_truth: list[str] = []
        base_tps: list[float] = []
        spec_tps: list[float] = []
        base_lat: list[float] = []
        spec_lat: list[float] = []
        accepted_total = 0
        drafted_total = 0

        base_params = self._baseline.build_strategy_params(strategy="greedy", max_tokens=20)
        spec_params = self._spec.build_strategy_params(
            strategy="greedy",
            max_tokens=20,
            extra={"speculative_n_draft": self._k},
        )

        for item in dataset:
            msg = item["text"]
            ground_truth.append(item.get("label", ""))
            msgs = [{"role": "user", "content": f"Classify banking intent: {msg}"}]

            r_base = await self._baseline.stream_chat(msgs, strategy_params=base_params)
            if r_base.error:
                return SpeculativeModeResult(
                    mode_name="mode_a_local_speculative",
                    pattern_type="true_token_level_speculative",
                    status="disabled",
                    disabled_reason=f"Baseline local target error: {r_base.error}",
                    draft_tokens_k=self._k,
                )

            r_spec = await self._spec.stream_chat(msgs, strategy_params=spec_params)
            if r_spec.error:
                return SpeculativeModeResult(
                    mode_name="mode_a_local_speculative",
                    pattern_type="true_token_level_speculative",
                    status="disabled",
                    disabled_reason=f"Speculative local server error: {r_spec.error}",
                    draft_tokens_k=self._k,
                )

            base_preds.append(normalize_label(r_base.text))
            spec_preds.append(normalize_label(r_spec.text))
            base_lat.append(r_base.total_ms)
            spec_lat.append(r_spec.total_ms)
            base_tps.append(_compute_tps(r_base))
            spec_tps.append(_compute_tps(r_spec))

            counts = _extract_acceptance_from_timings(r_spec.server_timings)
            if counts:
                accepted_total += counts[0]
                drafted_total += counts[1]

        acc_base = compute_accuracy(base_preds, ground_truth)
        acc_spec = compute_accuracy(spec_preds, ground_truth)
        mean_tps_base = statistics.mean(base_tps)
        mean_tps_spec = statistics.mean(spec_tps)
        meas_speedup = (mean_tps_spec / mean_tps_base) if mean_tps_base > 0 else None

        alpha: float | None = (accepted_total / drafted_total) if drafted_total > 0 else None
        exp_tokens = expected_accepted_tokens(alpha, self._k) if alpha is not None else None
        theo_speedup = (
            theoretical_speculative_speedup(alpha, self._k) if alpha is not None else None
        )

        notes = []
        if alpha is None:
            notes.append(
                "Server did not report draft acceptance timings; speedup reflects wall-clock tok/s."
            )
        if acc_spec < acc_base:
            notes.append(
                f"Accuracy dropped by {acc_base - acc_spec:.4f} under speculative decoding."
            )

        return SpeculativeModeResult(
            mode_name="mode_a_local_speculative",
            pattern_type="true_token_level_speculative",
            status="completed",
            draft_tokens_k=self._k,
            total_requests=len(dataset),
            acceptance_rate=alpha,
            expected_tokens_per_step=exp_tokens,
            theoretical_speedup=theo_speedup,
            measured_speedup=meas_speedup,
            tokens_per_sec_without=mean_tps_base,
            tokens_per_sec_with=mean_tps_spec,
            mean_latency_ms_without=statistics.mean(base_lat),
            mean_latency_ms_with=statistics.mean(spec_lat),
            cost_per_1k_requests_without=self._cost_per_1k,
            cost_per_1k_requests_with=self._cost_per_1k,
            accuracy_verifier_only=acc_base,
            accuracy_with_mode=acc_spec,
            accuracy_delta=acc_spec - acc_base,
            notes=notes,
        )


class CascadeVerifyRunner:
    """Mode B: Cascade / verify approximation using local draft + commercial API verifier.

    Explicitly NOT token-level speculative decoding: commercial chat APIs do not
    verify arbitrary draft token IDs in parallel. Instead, the small local model
    drafts a complete classification label, and the API confirms (`CONFIRM`) or
    corrects it with a compact verification prompt (plus optional logprobs).
    """

    def __init__(
        self,
        *,
        draft_client: LlamaStreamClient,
        api_key: str | None = None,
        api_model: str = "gpt-4o-mini",
        api_base_url: str = "https://api.openai.com/v1",
        api_transport: httpx.AsyncBaseTransport | None = None,
        pricing: PricingAssumptions | None = None,
        confidence_threshold: float = 0.85,
        draft_tokens_k: int = 4,
    ) -> None:
        self._draft = draft_client
        self._api_key = api_key if api_key is not None else os.getenv("OPENAI_API_KEY", "")
        self._api_model = api_model
        self._api_base_url = api_base_url.rstrip("/")
        self._api_transport = api_transport
        self._pricing = pricing or PricingAssumptions()
        self._confidence_threshold = confidence_threshold
        self._k = draft_tokens_k

    def is_available(self) -> tuple[bool, str | None]:
        """Return whether Mode B has required API credentials or injected transport."""
        if self._api_transport is None and not self._api_key:
            return False, "OPENAI_API_KEY not configured (required for API verifier)"
        return True, None

    async def _call_api(
        self,
        client: httpx.AsyncClient,
        messages: list[dict[str, str]],
        *,
        with_logprobs: bool = False,
    ) -> tuple[str, int, int, float, float | None]:
        t0 = time.perf_counter()
        payload: dict[str, Any] = {
            "model": self._api_model,
            "messages": messages,
            "max_tokens": 20,
            "temperature": 0.0,
        }
        if with_logprobs:
            payload["logprobs"] = True
            payload["top_logprobs"] = 2

        resp = await client.post("/chat/completions", json=payload)
        elapsed = (time.perf_counter() - t0) * 1000.0
        if resp.status_code != _HTTP_OK:
            raise RuntimeError(f"Verifier API HTTP {resp.status_code}")

        data = resp.json()
        choice = data["choices"][0]
        content = str(choice["message"]["content"]).strip()
        usage = data.get("usage") or {}
        in_tok = int(usage.get("prompt_tokens", 0) or 0)
        out_tok = int(usage.get("completion_tokens", 0) or 0)

        confirm_prob: float | None = None
        lp_info = (choice.get("logprobs") or {}).get("content") or []
        if lp_info and isinstance(lp_info[0], dict) and "logprob" in lp_info[0]:
            import math  # noqa: PLC0415

            confirm_prob = math.exp(float(lp_info[0]["logprob"]))

        return content, in_tok, out_tok, elapsed, confirm_prob

    async def evaluate(self, dataset: list[dict[str, str]]) -> SpeculativeModeResult:
        """Run Mode B cascade/verify vs full verifier-only baseline."""
        available, reason = self.is_available()
        if not available:
            return SpeculativeModeResult(
                mode_name="mode_b_api_cascade_verify",
                pattern_type="cascade_verify_approximation",
                status="disabled",
                disabled_reason=reason,
                draft_tokens_k=self._k,
            )

        if not dataset:
            return SpeculativeModeResult(
                mode_name="mode_b_api_cascade_verify",
                pattern_type="cascade_verify_approximation",
                status="disabled",
                disabled_reason="Empty dataset provided",
                draft_tokens_k=self._k,
            )

        calc = CostCalculator(self._pricing)
        draft_params = self._draft.build_strategy_params(strategy="greedy", max_tokens=20)
        ver_preds: list[str] = []
        cas_preds: list[str] = []
        gt: list[str] = []

        agreements = 0
        base_api_tokens = 0
        cas_api_tokens = 0
        base_costs: list[float] = []
        cas_costs: list[float] = []
        base_lats: list[float] = []
        cas_lats: list[float] = []
        base_tps: list[float] = []
        cas_tps: list[float] = []

        async with httpx.AsyncClient(
            base_url=self._api_base_url,
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
            },
            timeout=30.0,
            transport=self._api_transport,
        ) as api_client:
            for item in dataset:
                msg = item["text"]
                gt.append(item.get("label", ""))

                # 1. Verifier-only full API call (with full taxonomy system prompt placeholder)
                full_msgs = [
                    {
                        "role": "system",
                        "content": "Classify banking message into one of 77 Banking77 labels.",
                    },
                    {"role": "user", "content": msg},
                ]
                v_raw, v_in, v_out, v_ms, _ = await self._call_api(api_client, full_msgs)
                ver_label = normalize_label(v_raw)
                ver_preds.append(ver_label)
                base_api_tokens += v_in + v_out
                base_costs.append(calc.api_query_cost(v_in, v_out))
                base_lats.append(v_ms)
                if v_out > 0 and v_ms > 0:
                    base_tps.append(v_out / (v_ms / 1000.0))

                # 2. Local draft -> Compact API verify (Cascade / Verify)
                d_res = await self._draft.stream_chat(
                    [{"role": "user", "content": f"Draft Banking77 intent: {msg}"}],
                    strategy_params=draft_params,
                )
                if d_res.error:
                    return SpeculativeModeResult(
                        mode_name="mode_b_api_cascade_verify",
                        pattern_type="cascade_verify_approximation",
                        status="disabled",
                        disabled_reason=f"Draft client error: {d_res.error}",
                        draft_tokens_k=self._k,
                    )
                draft_label = normalize_label(d_res.text)

                verify_msgs = [
                    {
                        "role": "user",
                        "content": (
                            f"Message: {msg}\nDraft label: {draft_label}\n"
                            "Reply CONFIRM if exact match, else reply ONLY the correct label."
                        ),
                    }
                ]
                c_raw, c_in, c_out, c_ms, c_prob = await self._call_api(
                    api_client, verify_msgs, with_logprobs=True
                )
                c_norm = normalize_label(c_raw)
                confirmed = c_norm in ("confirm", draft_label)
                if (
                    c_prob is not None
                    and c_norm == "confirm"
                    and c_prob < self._confidence_threshold
                ):
                    confirmed = False

                final_label = (
                    draft_label if confirmed else (ver_label if c_norm == "confirm" else c_norm)
                )
                if confirmed:
                    agreements += 1

                cas_preds.append(final_label)
                cas_api_tokens += c_in + c_out
                cas_costs.append(calc.api_query_cost(c_in, c_out) + calc.local_query_cost("base"))
                tot_cas_ms = d_res.total_ms + c_ms
                cas_lats.append(tot_cas_ms)
                total_out = max(d_res.n_output_tokens + c_out, 1)
                if tot_cas_ms > 0:
                    cas_tps.append(total_out / (tot_cas_ms / 1000.0))

        acc_ver = compute_accuracy(ver_preds, gt)
        acc_cas = compute_accuracy(cas_preds, gt)
        agree_rate = agreements / len(dataset)
        saved_pct = (
            ((base_api_tokens - cas_api_tokens) / base_api_tokens) * 100.0
            if base_api_tokens > 0
            else 0.0
        )

        notes = [
            "Mode B uses a sequence-level cascade/verify pattern, "
            "NOT token-level speculative decoding.",
        ]
        if acc_cas < acc_ver:
            notes.append(
                f"Cascade accuracy dropped by {acc_ver - acc_cas:.4f} vs verifier-only "
                "(report honestly in evaluation)."
            )

        return SpeculativeModeResult(
            mode_name="mode_b_api_cascade_verify",
            pattern_type="cascade_verify_approximation",
            status="completed",
            draft_tokens_k=self._k,
            total_requests=len(dataset),
            acceptance_rate=agree_rate,
            expected_tokens_per_step=expected_accepted_tokens(agree_rate, self._k),
            theoretical_speedup=None,
            measured_speedup=(
                (statistics.mean(base_lats) / statistics.mean(cas_lats)) if cas_lats else None
            ),
            tokens_per_sec_without=statistics.mean(base_tps) if base_tps else None,
            tokens_per_sec_with=statistics.mean(cas_tps) if cas_tps else None,
            mean_latency_ms_without=statistics.mean(base_lats) if base_lats else None,
            mean_latency_ms_with=statistics.mean(cas_lats) if cas_lats else None,
            api_tokens_baseline=base_api_tokens,
            api_tokens_used=cas_api_tokens,
            api_tokens_saved_pct=saved_pct,
            cost_per_1k_requests_without=statistics.mean(base_costs) * 1000.0,
            cost_per_1k_requests_with=statistics.mean(cas_costs) * 1000.0,
            accuracy_verifier_only=acc_ver,
            accuracy_with_mode=acc_cas,
            accuracy_delta=acc_cas - acc_ver,
            notes=notes,
        )


def _compute_tps(res: StreamingResult) -> float:
    if res.n_output_tokens <= 0 or res.total_ms <= 0:
        return 0.0
    return res.n_output_tokens / (res.total_ms / 1000.0)


def build_theory_vs_measured_table(modes: list[SpeculativeModeResult]) -> str:
    """Render a theory-vs-measured Markdown table across speculative modes."""
    lines = [
        "| Mode | Pattern | Status | Acceptance (alpha) | E[tokens/step] | "
        "Theo Speedup | Meas Speedup | Tok/s (w/o -> w/) | Cost/1K (w/o -> w/) | "
        "Accuracy (Ver -> Mode) |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for m in modes:
        if m.status != "completed":
            lines.append(
                f"| {m.mode_name} | {m.pattern_type} | DISABLED ({m.disabled_reason}) | "
                "— | — | — | — | — | — | — |"
            )
            continue
        alpha_s = f"{m.acceptance_rate:.3f}" if m.acceptance_rate is not None else "N/A"
        exp_s = f"{m.expected_tokens_per_step:.2f}" if m.expected_tokens_per_step else "N/A"
        theo_s = f"{m.theoretical_speedup:.2f}x" if m.theoretical_speedup else "N/A"
        meas_s = f"{m.measured_speedup:.2f}x" if m.measured_speedup else "N/A"
        tps_s = f"{m.tokens_per_sec_without or 0:.1f} -> {m.tokens_per_sec_with or 0:.1f}"
        cost_s = f"${m.cost_per_1k_requests_without:.3f} -> ${m.cost_per_1k_requests_with:.3f}"
        acc_s = (
            f"{(m.accuracy_verifier_only or 0) * 100:.1f}% -> "
            f"{(m.accuracy_with_mode or 0) * 100:.1f}%"
        )
        lines.append(
            f"| {m.mode_name} | {m.pattern_type} | {m.status} | {alpha_s} | {exp_s} | "
            f"{theo_s} | {meas_s} | {tps_s} | {cost_s} | {acc_s} |"
        )
    return "\n".join(lines)


def make_mock_json_api_transport(
    oracle_labels: dict[str, str] | None = None,
) -> httpx.AsyncBaseTransport:
    """Create deterministic mock OpenAI JSON transport for Mode B dry-runs/tests."""

    class _MockApi(httpx.AsyncBaseTransport):
        async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
            body = json.loads(request.content.decode() or "{}")
            messages = body.get("messages", [])
            user_text = messages[-1]["content"] if messages else ""
            is_verify = "Draft label:" in user_text
            if is_verify:
                draft_line = [ln for ln in user_text.splitlines() if ln.startswith("Draft label:")]
                draft_val = draft_line[0].split(":", 1)[1].strip() if draft_line else ""
                reply = "CONFIRM" if draft_val else "change_pin"
                return httpx.Response(
                    200,
                    json={
                        "choices": [
                            {
                                "message": {"content": reply},
                                "logprobs": {"content": [{"logprob": -0.05}]},
                            }
                        ],
                        "usage": {"prompt_tokens": 55, "completion_tokens": 2},
                    },
                )
            pred = (oracle_labels or {}).get(user_text, "change_pin")
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": pred}}],
                    "usage": {"prompt_tokens": 420, "completion_tokens": 4},
                },
            )

    return _MockApi()
