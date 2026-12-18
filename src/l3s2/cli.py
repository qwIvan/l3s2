"""Command-line interface for 「三长两短」API 渠道质检工具."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from .engine import AuditEngine, TOOL_NAME, TOOL_VERSION
from .models import AuditConfig, AuditEvent
from .reporter import render_terminal_summary, save_json_report, save_vendor_markdown


def _resolve_lang(lang: str) -> str:
    if lang in ("en", "zh"):
        return lang
    loc = (os.environ.get("LC_ALL") or os.environ.get("LC_MESSAGES") or os.environ.get("LANG") or "").lower()
    return "zh" if loc.startswith("zh") else "en"


def _read_api_key(args: argparse.Namespace, lang: str) -> str:
    if args.dry_run:
        return (args.api_key or "").strip() or "dry-run-key"
    if args.api_key:
        key = args.api_key.strip()
    elif args.key_stdin:
        key = sys.stdin.read().strip()
    else:
        key = (os.environ.get(args.key_env) or "").strip()
    if not key or any(ch.isspace() for ch in key):
        if lang == "zh":
            raise SystemExit(f"错误: 未提供有效 API Key（请传入 -k/--api-key、设置环境变量 {args.key_env} 或使用 --key-stdin）")
        raise SystemExit(f"Error: missing valid API key (pass -k/--api-key, set env {args.key_env}, or use --key-stdin)")
    return key


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="l3s2",
        description=f"{TOOL_NAME} v{TOOL_VERSION} — 2-short calibration + 3-long multimodal probe per model / 每模型 2 短校准 + 3 长带图验货",
    )
    p.add_argument("base_url", help="Channel Base URL (with or without /v1, e.g. https://api.example.com)")
    p.add_argument("--protocol", choices=("auto", "anthropic", "openai"), default="auto", help="Wire protocol (default: auto per-model Anthropic/OpenAI routing)")
    p.add_argument("--models", default="", help="Comma-separated model IDs (empty = auto-test all supported models from /v1/models)")
    p.add_argument("--all-models", action="store_true", help="Also include chat models from /v1/models not in the fingerprint reference bank")
    p.add_argument("--rounds", type=int, default=1, help="Long-context repeat rounds (default: 1; >1 catches mixed pools)")
    p.add_argument("--history-pairs", type=int, default=3, help="Multi-turn history pairs (default: 3 ≈ 25K–35K tokens)")
    p.add_argument("--seed", type=int, default=None, help="Reproducible RNG seed (default: random)")
    p.add_argument("--effort", default="low", help="OpenAI Responses reasoning.effort for long probes (default: low; pass 'none' to omit)")
    p.add_argument("--max-tokens", type=int, default=4096, help="Anthropic max_tokens (default: 4096)")
    p.add_argument("--timeout", type=float, default=180.0, help="Per-request timeout in seconds (default: 180)")
    p.add_argument("--workers", type=int, default=3, help="Concurrent model workers (default: 3)")
    p.add_argument("--force", action="store_true", help="Force 3-long phase even if calibration hits fatal/severe-inflation flags")
    p.add_argument("--skip-calibration", action="store_true", help="Skip 2-short calibration and run 3-long directly")
    p.add_argument("-k", "--api-key", default="", help="API key (takes precedence over --key-stdin and env)")
    p.add_argument("--key-env", default="API_KEY", help="Env var name for API key (default: API_KEY)")
    p.add_argument("--key-stdin", action="store_true", help="Read API key from stdin (keeps key out of argv/history)")
    p.add_argument("--lang", choices=("auto", "en", "zh"), default="auto", help="Output language: auto | en | zh (default: auto from locale)")
    p.add_argument("-o", "--output", type=Path, default=None, help="Write 0600 redacted JSON report to path")
    p.add_argument("--vendor-md", type=Path, default=None, help="Write 0600 vendor-safe objective Markdown report to path")
    p.add_argument("--dry-run", action="store_true", help="Plan targets only without sending network requests")
    p.add_argument("-q", "--quiet", action="store_true", help="Quiet mode (print final summary table only)")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    lang = _resolve_lang(args.lang)

    api_key = _read_api_key(args, lang)
    models = [m.strip() for m in args.models.split(",") if m.strip()]

    config = AuditConfig(
        base_url=args.base_url,
        api_key=api_key,
        protocol=args.protocol,
        models=models,
        all_models=args.all_models,
        rounds=max(1, args.rounds),
        history_pairs=max(0, args.history_pairs),
        seed=args.seed,
        effort=args.effort,
        max_tokens=args.max_tokens,
        timeout=args.timeout,
        max_workers=max(1, args.workers),
        force_longctx=args.force,
        skip_calibration=args.skip_calibration,
        dry_run=args.dry_run,
        lang=lang,
    )

    def on_event(ev: AuditEvent) -> None:
        if args.quiet:
            return
        prefix = f"[{ev.stage}"
        if ev.model:
            prefix += f" | {ev.model}"
        if ev.round_index is not None:
            prefix += f" r{ev.round_index}"
        prefix += "]"
        print(f"{prefix} {ev.message}", flush=True)

    engine = AuditEngine()
    report = engine.run(config, on_event=on_event)
    print(render_terminal_summary(report, lang=lang), flush=True)

    if args.output:
        save_json_report(report, args.output, api_key)
        msg = f"已写入 0600 脱敏 JSON 报告: {args.output}" if lang == "zh" else f"Saved 0600 redacted JSON report: {args.output}"
        print(msg, flush=True)
    if args.vendor_md:
        save_vendor_markdown(report, args.vendor_md, api_key, lang=lang)
        msg = f"已写入 0600 渠道商保密报告: {args.vendor_md}" if lang == "zh" else f"Saved 0600 vendor-safe Markdown report: {args.vendor_md}"
        print(msg, flush=True)

    return 0 if report.verdict == "PASS" else (2 if report.verdict == "WARN" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
