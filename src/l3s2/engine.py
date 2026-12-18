"""Core AuditEngine for 「三长两短」— decoupled from CLI for future Web UI integration."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from typing import Callable

from .models import (
    AuditConfig,
    AuditEvent,
    AuditReport,
    CalibrationResult,
    ModelAuditResult,
    is_model_match,
    normalize_model_name,
)
from .probes.calibration import fetch_models_list, infer_protocol, plan_target_models, run_calibration
from .probes.common import normalize_api_root, offline_score_dubias
from .probes.longctx import run_longctx_round

TOOL_NAME = "l3s2 (三长两短)"
TOOL_VERSION = "1.0.0"

SHORT_CIRCUIT_CALIBRATION_FLAGS = {"UPSTREAM_ERROR"}


def _evaluate_model_verdict(res: ModelAuditResult) -> None:
    flags = list(res.flags)
    cal = res.calibration
    if cal:
        for f in cal.flags:
            if f not in flags:
                flags.append(f)

    matches: list[bool] = []
    any_http_fail = False
    low_cache = False

    for rd in res.longctx_rounds:
        if any(s.http_status != 200 for s in rd.samples):
            any_http_fail = True

        # Transparent remapping: if response.model differs from requested model AND fingerprint matches response.model,
        # record MODEL_MAPPED (WARN) rather than MODEL_SUBSTITUTION (FAIL).
        resp_model = (cal.response_model if cal and cal.response_model else None) or next(
            (s.response_model for s in rd.samples if s.response_model), None
        )
        effective_match = rd.model_match
        if rd.model_match is False and resp_model and rd.prediction and is_model_match(resp_model, rd.prediction):
            effective_match = True
            if normalize_model_name(resp_model) != normalize_model_name(res.model):
                if not normalize_model_name(resp_model).startswith(normalize_model_name(res.model)):
                    if "MODEL_MAPPED" not in flags:
                        flags.append("MODEL_MAPPED")

        if effective_match is False:
            if "MODEL_SUBSTITUTION" not in flags:
                flags.append("MODEL_SUBSTITUTION")
        if effective_match is not None:
            matches.append(effective_match)
        if rd.cache_hit_pct_avg is not None and rd.cache_hit_pct_avg < 50.0:
            low_cache = True

    if any(matches) and not all(matches) and "MIXED_POOL" not in flags:
        flags.append("MIXED_POOL")
    if low_cache and "CACHE_MISS" not in flags:
        flags.append("CACHE_MISS")
    if any_http_fail and "PARTIAL_OR_FULL_HTTP_ERROR" not in flags:
        flags.append("PARTIAL_OR_FULL_HTTP_ERROR")

    res.flags = flags

    # FAIL is strictly reserved for confirmed tampering / fraud signals.
    fail_triggers = {
        "MODEL_SUBSTITUTION",
        "MIXED_POOL",
        "TOKEN_INFLATION",
        "PROMPT_INJECTION",
    }
    if any(f in fail_triggers for f in flags):
        res.verdict = "FAIL"
    elif flags:
        res.verdict = "WARN"
    else:
        res.verdict = "PASS"


class AuditEngine:
    """Stateless orchestrator usable from both CLI and future Web API backends."""

    def __init__(self, scorer: Callable[[list[dict]], dict] = offline_score_dubias):
        self.scorer = scorer

    def run(
        self,
        config: AuditConfig,
        on_event: Callable[[AuditEvent], None] | None = None,
    ) -> AuditReport:
        def emit(ev: AuditEvent) -> None:
            if on_event:
                on_event(ev)

        api_root = normalize_api_root(config.base_url)
        discovery_protocol = infer_protocol([], config.models, config.protocol)
        listed_models = [] if config.dry_run else fetch_models_list(api_root, config.api_key, protocol=discovery_protocol)
        target_plan, skipped_models, overall_protocol = plan_target_models(
            listed_models=listed_models,
            requested_models=config.models,
            configured_protocol=config.protocol,
            all_models=config.all_models,
        )
        target_models = [m for m, _ in target_plan]

        target_summary = [f"{m}({p})" for m, p in target_plan] if overall_protocol == "mixed" else target_models
        emit(
            AuditEvent(
                stage="discovery",
                status="ok" if target_plan else "warn",
                message=(
                    f"protocol={overall_protocol}, listed={len(listed_models)}, "
                    f"targets={target_summary}, skipped={len(skipped_models)}"
                ),
                data={
                    "protocol": overall_protocol,
                    "listed_count": len(listed_models),
                    "targets": target_models,
                    "target_protocols": {m: p for m, p in target_plan},
                    "skipped": skipped_models,
                },
            )
        )

        if config.dry_run:
            report = AuditReport(
                tool=TOOL_NAME,
                version=TOOL_VERSION,
                created_at=datetime.now(timezone.utc).isoformat(),
                base_url=config.base_url.rstrip("/"),
                protocol=overall_protocol,
                listed_models_count=len(listed_models),
                tested_models=target_models,
                rounds_configured=config.rounds,
                verdict="PASS",
                flags=["DRY_RUN"],
                models=[ModelAuditResult(model=m, protocol=p, verdict="PASS", flags=["DRY_RUN"]) for m, p in target_plan],
                skipped_models=skipped_models,
            )
            emit(AuditEvent(stage="done", status="ok", message="dry-run complete"))
            return report

        if not target_plan:
            report = AuditReport(
                tool=TOOL_NAME,
                version=TOOL_VERSION,
                created_at=datetime.now(timezone.utc).isoformat(),
                base_url=config.base_url.rstrip("/"),
                protocol=overall_protocol,
                listed_models_count=len(listed_models),
                tested_models=[],
                rounds_configured=config.rounds,
                verdict="WARN",
                flags=["NO_SUPPORTED_MODELS"],
                models=[],
                skipped_models=skipped_models,
            )
            emit(AuditEvent(stage="done", status="warn", message="no supported models to audit"))
            return report

        results_map: dict[str, ModelAuditResult] = {}
        workers = max(1, min(config.max_workers, len(target_plan)))

        with ThreadPoolExecutor(max_workers=workers) as ex:
            futs = {
                ex.submit(self._audit_one_model, api_root, proto, m, config, emit): m
                for m, proto in target_plan
            }
            for fut in as_completed(futs):
                m = futs[fut]
                results_map[m] = fut.result()

        ordered_results = [results_map[m] for m in target_models]
        all_flags: list[str] = []
        for mr in ordered_results:
            for f in mr.flags:
                if f not in all_flags:
                    all_flags.append(f)

        if any(mr.verdict == "FAIL" for mr in ordered_results):
            overall = "FAIL"
        elif any(mr.verdict == "WARN" for mr in ordered_results):
            overall = "WARN"
        else:
            overall = "PASS"

        report = AuditReport(
            tool=TOOL_NAME,
            version=TOOL_VERSION,
            created_at=datetime.now(timezone.utc).isoformat(),
            base_url=config.base_url.rstrip("/"),
            protocol=overall_protocol,
            listed_models_count=len(listed_models),
            tested_models=target_models,
            rounds_configured=config.rounds,
            verdict=overall,
            flags=all_flags,
            models=ordered_results,
            skipped_models=skipped_models,
        )
        emit(AuditEvent(stage="done", status="ok" if overall == "PASS" else "warn", message=f"verdict={overall}"))
        return report

    def _audit_one_model(
        self,
        api_root: str,
        protocol: str,
        model: str,
        config: AuditConfig,
        emit: Callable[[AuditEvent], None],
    ) -> ModelAuditResult:
        res = ModelAuditResult(model=model, protocol=protocol)

        # Phase 1: 2-short calibration
        if not config.skip_calibration:
            emit(AuditEvent(stage="calibration", model=model, message="running 2-short calibration"))
            cal: CalibrationResult = run_calibration(
                api_root=api_root,
                api_key=config.api_key,
                protocol=protocol,
                model=model,
                timeout=min(45.0, config.timeout),
            )
            res.calibration = cal
            emit(
                AuditEvent(
                    stage="calibration",
                    model=model,
                    status="ok" if cal.ok and not cal.flags else "warn",
                    message=(
                        f"base={cal.overhead_tokens} probe={cal.probe_tokens} "
                        f"mult={cal.multiplier}x rm={cal.response_model} flags={cal.flags}"
                    ),
                )
            )
            # Circuit-breaker: skip expensive 3-long if upstream errored or severe >=1.8x inflation (unless --force)
            severe_inflation = cal.multiplier is not None and cal.multiplier >= 1.8
            if not config.force_longctx and (any(f in SHORT_CIRCUIT_CALIBRATION_FLAGS for f in cal.flags) or severe_inflation):
                reason = cal.upstream_error or f"severe_token_inflation_{cal.multiplier}x"
                res.skipped_longctx_reason = reason
                _evaluate_model_verdict(res)
                emit(
                    AuditEvent(
                        stage="model_done",
                        model=model,
                        status="warn" if res.verdict == "WARN" else "fail",
                        message=f"short-circuited: {reason}",
                    )
                )
                return res

        # Phase 2: 3-long 25K+ multimodal rounds
        for r_idx in range(1, max(1, config.rounds) + 1):
            round_seed = (config.seed + r_idx - 1) if config.seed is not None else None
            emit(AuditEvent(stage="longctx", model=model, round_index=r_idx, message=f"round {r_idx}/{config.rounds} starting"))

            def _on_sample(s) -> None:
                emit(
                    AuditEvent(
                        stage="longctx",
                        model=model,
                        round_index=r_idx,
                        sample_index=s.challenge,
                        status="ok" if s.http_status == 200 else "fail",
                        message=(
                            f"ch{s.challenge}/3 HTTP {s.http_status} {s.elapsed_seconds}s "
                            f"in={s.input_tokens} cc={s.cache_creation_tokens} cr={s.cache_read_tokens} "
                            f"c={s.cached_tokens} out={s.output_tokens} err={s.error_type or '-'}"
                        ),
                    )
                )

            rd = run_longctx_round(
                api_root=api_root,
                api_key=config.api_key,
                protocol=protocol,
                model=model,
                round_index=r_idx,
                history_pairs=config.history_pairs,
                seed=round_seed,
                effort=config.effort,
                max_tokens=config.max_tokens,
                timeout=config.timeout,
                on_sample=_on_sample,
                scorer=self.scorer,
            )
            res.longctx_rounds.append(rd)

        _evaluate_model_verdict(res)
        emit(
            AuditEvent(
                stage="model_done",
                model=model,
                status="ok" if res.verdict == "PASS" else ("warn" if res.verdict == "WARN" else "fail"),
                message=f"verdict={res.verdict} flags={res.flags}",
            )
        )
        return res
