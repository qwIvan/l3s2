"""Terminal table, 0600 JSON, and vendor-safe objective Markdown reporters for 「三长两短」."""

from __future__ import annotations

import json
from pathlib import Path

from .models import AuditReport, ModelAuditResult
from .probes.common import write_secure_file


def _fmt_cal(mr: ModelAuditResult) -> str:
    cal = mr.calibration
    if not cal:
        return "skipped"
    if not cal.ok:
        return cal.upstream_error or f"HTTP {cal.http_status_base}"
    mult = f"{cal.multiplier:.2f}x" if cal.multiplier is not None else "-"
    rm = f" rm={cal.response_model}" if cal.model_mapped else ""
    return f"base={cal.overhead_tokens}, mult={mult}{rm}"


def _fmt_longctx(mr: ModelAuditResult) -> tuple[str, str, str]:
    if mr.skipped_longctx_reason:
        return f"skipped ({mr.skipped_longctx_reason})", "-", "-"
    if not mr.longctx_rounds:
        return "-", "-", "-"

    preds = []
    caches = []
    latencies = []
    ok_cnt, tot_cnt = 0, 0
    for rd in mr.longctx_rounds:
        for s in rd.samples:
            tot_cnt += 1
            if s.http_status == 200:
                ok_cnt += 1
                latencies.append(s.elapsed_seconds)
        if rd.prediction:
            prob_s = f"{rd.probability:.1%}" if isinstance(rd.probability, (int, float)) else "-"
            preds.append(f"{rd.prediction} ({prob_s})")
        elif rd.error:
            preds.append(f"ERR:{rd.error}")
        if rd.cache_hit_pct_avg is not None:
            caches.append(f"{rd.cache_hit_pct_avg:.1f}%")

    pred_str = " / ".join(preds) if preds else "-"
    cache_str = " / ".join(caches) if caches else "-"
    lat_str = f"{ok_cnt}/{tot_cnt} ({min(latencies):.1f}-{max(latencies):.1f}s)" if latencies else f"{ok_cnt}/{tot_cnt}"
    return pred_str, cache_str, lat_str


def render_terminal_summary(report: AuditReport, lang: str = "zh") -> str:
    proto_label = "mixed (anthropic+openai)" if report.protocol == "mixed" else report.protocol
    is_en = lang == "en"
    if is_en:
        lines = [
            "",
            f"=== l3s2 v{report.version} Audit Report ===",
            f"Target: {report.base_url}  |  Protocol: {proto_label}  |  Verdict: [{report.verdict}]",
            f"Listed: {report.listed_models_count}  |  Tested: {len(report.tested_models)}  |  Skipped: {len(report.skipped_models)}  |  Rounds: {report.rounds_configured}  |  Flags: {', '.join(report.flags) or 'none'}",
            "-" * 116,
            f"{'Model':<24} {'Status':<6} {'2-Short Calib (base/mult)':<26} {'3-Long Fingerprint':<32} {'Cache Hit':<10} {'OK / Latency'}",
            "-" * 116,
        ]
    else:
        lines = [
            "",
            f"=== {report.tool} v{report.version} 验货报告 ===",
            f"目标渠道: {report.base_url}  |  协议: {proto_label}  |  总判定: [{report.verdict}]",
            f"模型列表数: {report.listed_models_count}  |  实测模型: {len(report.tested_models)}  |  跳过: {len(report.skipped_models)}  |  实测轮次: {report.rounds_configured}  |  汇总标签: {', '.join(report.flags) or '无异常'}",
            "-" * 116,
            f"{'模型':<24} {'判定':<6} {'两短校准 (基线/倍率)':<26} {'三长指纹结果':<32} {'缓存命中':<10} {'成功率/耗时'}",
            "-" * 116,
        ]
    for mr in report.models:
        cal_s = _fmt_cal(mr)[:25]
        pred_s, cache_s, lat_s = _fmt_longctx(mr)
        model_label = f"{mr.model}" if report.protocol != "mixed" else f"{mr.model} [{mr.protocol[0].upper()}]"
        lines.append(
            f"{model_label:<24} {mr.verdict:<6} {cal_s:<26} {pred_s[:31]:<32} {cache_s:<10} {lat_s}"
        )
        if mr.flags:
            tag_prefix = "  └─ Flags: " if is_en else "  └─ 标签: "
            lines.append(f"{tag_prefix}{', '.join(mr.flags)}")
    lines.append("-" * 116)
    if report.skipped_models:
        skipped_s = ", ".join(f"{x['model']}({x['reason']})" for x in report.skipped_models[:12])
        if len(report.skipped_models) > 12:
            skipped_s += f" ... ({len(report.skipped_models)} total)" if is_en else f" ... 等共 {len(report.skipped_models)} 个"
        lines.append(f"Skipped models: {skipped_s}" if is_en else f"已跳过模型: {skipped_s}")
    return "\n".join(lines)


def render_vendor_safe_markdown(report: AuditReport, lang: str = "zh") -> str:
    """Render an objective, confidential markdown report safe to screenshot for channel vendors.

    Strictly omits tool names (Dubias / lmfpd) and probe prompt texts.
    """
    is_en = lang == "en"
    if report.protocol == "mixed":
        endpoint_desc = "/v1/messages (SSE) + /v1/responses (SSE)"
    elif report.protocol == "anthropic":
        endpoint_desc = "/v1/messages (SSE)"
    else:
        endpoint_desc = "/v1/responses (SSE)"

    if is_en:
        lines = [
            f"# API Channel Audit Summary ({report.base_url})",
            "",
            "## Test Conditions",
            f"- Timestamp (UTC): `{report.created_at}`",
            f"- Endpoints: `{endpoint_desc}`",
            "- Method: Fixed short-input baseline & delta token check + seeded multi-turn multimodal long-context test (3 shared history turns + 1 PNG image prefix, 3 sequential requests per round)",
            f"- Rounds per model: `{report.rounds_configured}`",
            "",
            "## Observed Results",
            "",
            "| Requested Model | Response Model | Empty Baseline (tokens) | Billing Multiplier | Long-Ctx OK & Latency | Prefix Cache Hit (Turns 2-3) | Long-Ctx Identity | Objective Observations |",
            "|---|---|---|---|---|---|---|---|",
        ]
    else:
        lines = [
            f"# 渠道接口测试记录（{report.base_url}）",
            "",
            "## 测试条件",
            f"- 测试时间（UTC）：`{report.created_at}`",
            f"- 测试接口：`{endpoint_desc}`",
            "- 测试方法：固定短输入基线与增量计数校验 + 按随机种子动态生成的带图片多轮长上下文指纹测试（每轮共享 3 组多轮上下文与 1 张 PNG 图片前缀，串行 3 次请求）",
            f"- 实测轮次：`{report.rounds_configured}` 轮 / 模型",
            "",
            "## 实测数据汇总",
            "",
            "| 请求模型 | 响应模型 | 空输入基线 (tokens) | 计费倍率估算 | 长上下文成功率与耗时 | 前缀缓存命中率 (第2-3次) | 长上下文指纹匹配 | 客观异常观测 |",
            "|---|---|---|---|---|---|---|---|",
        ]
    for mr in report.models:
        cal = mr.calibration
        rm = (cal.response_model if cal and cal.response_model else "-")
        base_s = str(cal.overhead_tokens) if cal and cal.overhead_tokens is not None else "-"
        mult_s = f"{cal.multiplier:.2f}x" if cal and cal.multiplier is not None else "-"
        pred_s, cache_s, lat_s = _fmt_longctx(mr)

        notes = []
        if cal and cal.upstream_error:
            notes.append(cal.upstream_error)
        if "PROMPT_INJECTION" in mr.flags:
            notes.append(f"High empty baseline ({base_s})" if is_en else f"空输入基线偏高({base_s})")
        if "TOKEN_INFLATION" in mr.flags:
            notes.append(f"Abnormal token delta multiplier ({mult_s})" if is_en else f"增量计数倍率异常({mult_s})")
        if "MODEL_MAPPED" in mr.flags:
            notes.append(f"Response model remapped ({rm})" if is_en else f"响应模型名变更({rm})")
        if "MODEL_SUBSTITUTION" in mr.flags:
            notes.append("Long-context output diverges from requested model" if is_en else "长上下文指纹与请求模型不一致")
        if "MIXED_POOL" in mr.flags:
            notes.append("Inconsistent behavior across rounds" if is_en else "多轮指纹结果不一致")
        if "CACHE_MISS" in mr.flags:
            notes.append("Low or 0% prefix cache hit rate" if is_en else "同前缀缓存命中率偏低或为 0%")
        if "PARTIAL_OR_FULL_HTTP_ERROR" in mr.flags:
            notes.append("Non-200 responses during long-context test" if is_en else "长上下文请求存在非 200 响应")
        note_s = ("; " if is_en else "；").join(notes) if notes else ("None" if is_en else "无异常")

        lines.append(f"| `{mr.model}` | `{rm}` | {base_s} | {mult_s} | {lat_s} | {cache_s} | {pred_s} | {note_s} |")

    lines.append("")
    return "\n".join(lines)


def save_json_report(report: AuditReport, path: Path, api_key: str) -> None:
    raw = json.dumps(report.to_dict(), ensure_ascii=False, indent=2) + "\n"
    write_secure_file(path, raw, secret=api_key, overwrite=True)


def save_vendor_markdown(report: AuditReport, path: Path, api_key: str, lang: str = "zh") -> None:
    md = render_vendor_safe_markdown(report, lang=lang)
    write_secure_file(path, md, secret=api_key, overwrite=True)
