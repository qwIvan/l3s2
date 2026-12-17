"""Structured data models and verdict rules for 「三长两短」."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class AuditConfig:
    base_url: str
    api_key: str
    protocol: str = "auto"  # auto | anthropic | openai
    models: list[str] = field(default_factory=list)
    all_models: bool = False
    rounds: int = 1
    history_pairs: int = 3
    seed: int | None = None
    effort: str = "high"  # OpenAI Responses reasoning effort
    max_tokens: int = 4096
    timeout: float = 180.0
    max_workers: int = 3
    force_longctx: bool = False
    skip_calibration: bool = False
    dry_run: bool = False
    lang: str = "auto"  # auto | en | zh


@dataclass
class AuditEvent:
    """Real-time progress event emitted by AuditEngine (Web SSE / CLI compatible)."""

    stage: str  # discovery | calibration | longctx | model_done | done
    message: str
    model: str | None = None
    round_index: int | None = None
    sample_index: int | None = None
    status: str = "info"  # info | ok | warn | fail
    data: dict[str, Any] = field(default_factory=dict)


@dataclass
class CalibrationResult:
    """Result of the 2-short calibration requests (baseline + fixed probe)."""

    ok: bool = False
    http_status_base: int = 0
    http_status_probe: int = 0
    response_model: str | None = None
    model_mapped: bool = False
    overhead_tokens: int | None = None
    probe_tokens: int | None = None
    delta_tokens: int | None = None
    expected_delta: int = 0
    multiplier: float | None = None
    self_identifies_cc: bool = False
    cc_restricted: bool = False
    insufficient_balance: bool = False
    upstream_error: str | None = None
    flags: list[str] = field(default_factory=list)


@dataclass
class LongCtxSample:
    challenge: int
    expected_count: int
    http_status: int
    elapsed_seconds: float
    response_model: str | None = None
    input_tokens: int | None = None
    cache_creation_tokens: int | None = None
    cache_read_tokens: int | None = None
    cached_tokens: int | None = None
    output_tokens: int | None = None
    reasoning_tokens: int | None = None
    text_len: int = 0
    error_type: str | None = None
    error_detail: str | None = None


@dataclass
class LongCtxRoundResult:
    """Result of one 3-long 25K+ multimodal round."""

    round_index: int
    seed: int
    prefix_sha256_12: str
    samples: list[LongCtxSample] = field(default_factory=list)
    prediction: str | None = None
    probability: float | None = None
    top3: list[dict[str, Any]] = field(default_factory=list)
    cache_hit_pct_avg: float | None = None
    model_match: bool | None = None
    error: str | None = None


@dataclass
class ModelAuditResult:
    model: str
    protocol: str
    calibration: CalibrationResult | None = None
    longctx_rounds: list[LongCtxRoundResult] = field(default_factory=list)
    skipped_longctx_reason: str | None = None
    verdict: str = "PASS"  # PASS | WARN | FAIL
    flags: list[str] = field(default_factory=list)


@dataclass
class AuditReport:
    tool: str
    version: str
    created_at: str
    base_url: str
    protocol: str
    listed_models_count: int
    tested_models: list[str]
    rounds_configured: int
    verdict: str  # PASS | WARN | FAIL
    flags: list[str] = field(default_factory=list)
    models: list[ModelAuditResult] = field(default_factory=list)
    skipped_models: list[dict[str, str]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


_DATE_SUFFIX_RE = re.compile(r"([.-])(20\d{6}|20\d{2}[.-]\d{2}[.-]\d{2})$")


def normalize_model_name(name: str) -> str:
    """Normalize model IDs so claude-opus-5-5 matches claude-opus-5.5 and gpt-6.1-sol matches gpt-6-astra/6.1-sol."""
    s = (name or "").strip().lower()
    return s.replace("-", ".")


def strip_model_date_suffix(normalized_name: str) -> str:
    """Strip trailing date suffix like .20260206 or .2025.05.14 from a normalized model ID."""
    return _DATE_SUFFIX_RE.sub("", normalized_name)


def is_model_match(requested: str, predicted: str | None) -> bool:
    if not predicted:
        return False
    req = normalize_model_name(requested)
    req_base = strip_model_date_suffix(req)
    pred = normalize_model_name(predicted)
    if req == pred or req_base == pred:
        return True
    if "/" in pred:
        parts = [p.strip() for p in pred.split("/")]
        if req in parts or req_base in parts:
            return True
    # Dubias clusters gpt-6.1-sol with gpt-6-astra
    if req_base == "gpt.6.1.sol" and ("gpt.6.astra" in pred or "6.1.sol" in pred):
        return True
    return False
