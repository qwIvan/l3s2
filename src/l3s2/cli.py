"""Command-line interface for 「三长两短」API 渠道质检工具."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from .engine import AuditEngine, TOOL_NAME, TOOL_VERSION
from .models import AuditConfig, AuditEvent
from .reporter import render_terminal_summary, save_json_report, save_vendor_markdown


def _read_api_key(args: argparse.Namespace) -> str:
    if args.dry_run:
        return (args.api_key or "").strip() or "dry-run-key"
    if args.api_key:
        key = args.api_key.strip()
    elif args.key_stdin:
        key = sys.stdin.read().strip()
    else:
        key = (os.environ.get(args.key_env) or "").strip()
    if not key or any(ch.isspace() for ch in key):
        raise SystemExit(f"错误: 未提供有效 API Key（请传入 -k/--api-key、设置环境变量 {args.key_env} 或使用 --key-stdin）")
    return key


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="l3s2",
        description=f"{TOOL_NAME} v{TOOL_VERSION} — 每模型 2 短校准 + 3 长带图，零冗余验货",
    )
    p.add_argument("base_url", help="渠道 Base URL（带或不带 /v1 均可，如 https://api.example.com）")
    p.add_argument("--protocol", choices=("auto", "anthropic", "openai"), default="auto", help="协议类型（默认 auto 按模型自动分流 Anthropic/OpenAI）")
    p.add_argument("--models", default="", help="逗号分隔的目标模型列表（留空则自动检测 /v1/models 中全部支持指纹验证的 Claude/OpenAI 模型）")
    p.add_argument("--all-models", action="store_true", help="同时包含 /v1/models 中未在参考指纹库内的对话模型")
    p.add_argument("--rounds", type=int, default=1, help="长上下文重复轮次（默认 1；>1 可防真假混池）")
    p.add_argument("--history-pairs", type=int, default=3, help="长上下文历史轮数（默认 3 ≈ 25K–35K tokens）")
    p.add_argument("--seed", type=int, default=None, help="可复现随机种子（默认随机生成）")
    p.add_argument("--effort", default="high", help="OpenAI Responses reasoning.effort（默认 high，传 none 省略）")
    p.add_argument("--max-tokens", type=int, default=4096, help="Anthropic max_tokens（默认 4096）")
    p.add_argument("--timeout", type=float, default=180.0, help="单次请求超时秒数（默认 180）")
    p.add_argument("--workers", type=int, default=3, help="多模型并发数（默认 3）")
    p.add_argument("--force", action="store_true", help="校准阶段遇严重虚标/异常时仍强制跑三长请求")
    p.add_argument("--skip-calibration", action="store_true", help="跳过两短校准，直接跑三长请求")
    p.add_argument("-k", "--api-key", default="", help="直接传入 API Key（优先级高于 --key-stdin 与环境变量）")
    p.add_argument("--key-env", default="API_KEY", help="存放 API Key 的环境变量名（默认 API_KEY）")
    p.add_argument("--key-stdin", action="store_true", help="从标准输入读取 API Key（避免进入进程命令行）")
    p.add_argument("-o", "--output", type=Path, default=None, help="保存 0600 脱敏 JSON 报告路径")
    p.add_argument("--vendor-md", type=Path, default=None, help="保存渠道商可截图保密 Markdown 报告路径")
    p.add_argument("--dry-run", action="store_true", help="仅验证参数与目标规划，不发送网络请求")
    p.add_argument("-q", "--quiet", action="store_true", help="静默模式（仅输出最终汇总表）")
    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    api_key = _read_api_key(args)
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
    print(render_terminal_summary(report), flush=True)

    if args.output:
        save_json_report(report, args.output, api_key)
        print(f"已写入 0600 脱敏 JSON 报告: {args.output}", flush=True)
    if args.vendor_md:
        save_vendor_markdown(report, args.vendor_md, api_key)
        print(f"已写入 0600 渠道商保密报告: {args.vendor_md}", flush=True)

    return 0 if report.verdict == "PASS" else (2 if report.verdict == "WARN" else 1)


if __name__ == "__main__":
    raise SystemExit(main())
