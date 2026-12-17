"""Discovery (GET /v1/models) and 2-short calibration requests (overhead + billing multiplier)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request

from ..models import CalibrationResult, normalize_model_name
from .common import (
    CALIBRATION_PROBE_TEXT,
    DEFAULT_CLAUDE_MODELS,
    DEFAULT_OPENAI_MODELS,
    EXPECTED_DELTA_ANTHROPIC,
    EXPECTED_DELTA_OPENAI,
    is_fpd_supported_model,
)

NON_CHAT_KEYWORDS = ("image", "dall-e", "whisper", "tts", "embedding", "moderation", "audio", "sora")


def _is_chat_model(model_id: str) -> bool:
    low = model_id.lower()
    return not any(k in low for k in NON_CHAT_KEYWORDS)


def fetch_models_list(api_root: str, api_key: str, timeout: float = 15.0) -> list[str]:
    req = urllib.request.Request(
        f"{api_root}/models",
        headers={
            "Authorization": f"Bearer {api_key}",
            "x-api-key": api_key,
            "User-Agent": "l3s2/1.0",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8", errors="replace"))
            return [x["id"] for x in (data.get("data") or []) if isinstance(x, dict) and x.get("id")]
    except Exception:
        return []


def infer_model_protocol(model_id: str) -> str | None:
    """Infer wire protocol for a single model ID (anthropic | openai | None if unsupported)."""
    low = (model_id or "").strip().lower()
    if "claude" in low:
        return "anthropic"
    if any(k in low for k in ("gpt-", "gpt.", "codex")) or low.startswith(("o1", "o3", "o4")):
        return "openai"
    return None


def infer_protocol(listed_models: list[str], requested_models: list[str], configured: str) -> str:
    if configured in ("anthropic", "openai"):
        return configured
    sample = requested_models or listed_models
    claude_cnt = sum(1 for m in sample if infer_model_protocol(m) == "anthropic")
    openai_cnt = sum(1 for m in sample if infer_model_protocol(m) == "openai")
    if claude_cnt > 0 and openai_cnt > 0:
        return "mixed"
    if claude_cnt > openai_cnt:
        return "anthropic"
    return "openai"


def plan_target_models(
    listed_models: list[str],
    requested_models: list[str],
    configured_protocol: str,
    all_models: bool = False,
    fpd_bank: set[str] | None = None,
) -> tuple[list[tuple[str, str]], list[dict[str, str]], str]:
    """Plan (model, protocol) targets and skipped models from /v1/models + lmfpd bank.

    Default behavior (when --models is not given and /v1/models is non-empty):
      - Test ALL models listed in /v1/models that have a supported protocol (Anthropic / OpenAI)
        and exist in lmfpd's reference fingerprint bank.
      - When configured_protocol == 'auto', route each model to its native protocol (Claude -> anthropic,
        GPT/Codex -> openai).
      - When all_models=True, also include supported-protocol chat models not in lmfpd's bank.
    """
    targets: list[tuple[str, str]] = []
    skipped: list[dict[str, str]] = []

    if requested_models:
        seen: set[str] = set()
        for m in requested_models:
            if m in seen:
                continue
            seen.add(m)
            proto = configured_protocol if configured_protocol in ("anthropic", "openai") else (infer_model_protocol(m) or "openai")
            targets.append((m, proto))
    elif listed_models:
        seen = set()
        for m in listed_models:
            if m in seen:
                continue
            seen.add(m)
            if not _is_chat_model(m):
                skipped.append({"model": m, "reason": "non_chat"})
                continue
            proto = infer_model_protocol(m)
            if proto is None:
                skipped.append({"model": m, "reason": "unsupported_protocol"})
                continue
            if configured_protocol in ("anthropic", "openai") and proto != configured_protocol:
                skipped.append({"model": m, "reason": f"protocol_filtered({proto})"})
                continue
            if not all_models and not is_fpd_supported_model(m, bank=fpd_bank):
                skipped.append({"model": m, "reason": "not_in_fpd_bank"})
                continue
            targets.append((m, proto))
    else:
        if configured_protocol == "anthropic":
            targets = [(m, "anthropic") for m in DEFAULT_CLAUDE_MODELS]
        elif configured_protocol == "openai":
            targets = [(m, "openai") for m in DEFAULT_OPENAI_MODELS]
        else:
            targets = [(m, "anthropic") for m in DEFAULT_CLAUDE_MODELS] + [(m, "openai") for m in DEFAULT_OPENAI_MODELS]

    protos = {p for _, p in targets}
    if len(protos) > 1:
        overall_protocol = "mixed"
    elif len(protos) == 1:
        overall_protocol = next(iter(protos))
    else:
        overall_protocol = infer_protocol(listed_models, requested_models, configured_protocol)

    return targets, skipped, overall_protocol


def select_target_models(
    listed_models: list[str],
    requested_models: list[str],
    protocol: str,
    all_models: bool,
) -> list[str]:
    targets, _, _ = plan_target_models(listed_models, requested_models, protocol, all_models)
    return [m for m, _ in targets]


def _send_short_request(
    api_root: str,
    api_key: str,
    protocol: str,
    model: str,
    text: str,
    timeout: float,
) -> tuple[int, dict, str]:
    if protocol == "anthropic":
        endpoint = f"{api_root}/messages"
        payload = {
            "model": model,
            "max_tokens": 16,
            "stream": False,
            "messages": [{"role": "user", "content": text}],
        }
        headers = {
            "Content-Type": "application/json",
            "x-api-key": api_key,
            "Authorization": f"Bearer {api_key}",
            "anthropic-version": "2023-06-01",
            "User-Agent": "anthropic-sdk-python/0.49.0",
        }
    else:
        endpoint = f"{api_root}/responses"
        payload = {
            "model": model,
            "input": text,
            "stream": False,
        }
        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "User-Agent": "openai-python/1.0",
        }

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
            try:
                return resp.status, json.loads(raw), raw
            except json.JSONDecodeError:
                return resp.status, {}, raw[:500]
    except urllib.error.HTTPError as e:
        raw = ""
        try:
            raw = e.read().decode("utf-8", errors="replace")
        except Exception:
            raw = str(e)
        finally:
            e.close()
        return e.code, {}, raw[:500]
    except Exception as e:
        return 0, {}, str(e)[:400]


def _extract_usage_and_meta(protocol: str, body: dict) -> tuple[int | None, str | None, str]:
    if not isinstance(body, dict):
        return None, None, ""
    usage = body.get("usage") or {}
    in_tok = usage.get("input_tokens")
    if in_tok is not None and protocol == "anthropic":
        in_tok = (
            int(in_tok)
            + int(usage.get("cache_creation_input_tokens") or 0)
            + int(usage.get("cache_read_input_tokens") or 0)
        )
    resp_model = body.get("model")
    reply_text = ""
    if protocol == "anthropic":
        for blk in body.get("content") or []:
            if isinstance(blk, dict) and blk.get("type") == "text":
                reply_text += blk.get("text") or ""
    else:
        for item in body.get("output") or []:
            if isinstance(item, dict):
                for c in item.get("content") or []:
                    if isinstance(c, dict) and c.get("text"):
                        reply_text += c.get("text") or ""
    return (int(in_tok) if isinstance(in_tok, (int, float)) else None), resp_model, reply_text


def _classify_error(status: int, raw: str, res: CalibrationResult) -> None:
    low = (raw or "").lower()
    if status == 400 and ("claude code" in low or "客户端存在异常" in raw):
        res.cc_restricted = True
        res.flags.append("CC_RESTRICTED")
        res.upstream_error = "HTTP 400: 服务端要求标准 Claude Code 客户端"
        return
    if status in (402, 403) and any(k in low for k in ("balance", "insufficient", "quota", "余额")):
        res.insufficient_balance = True
        res.flags.append("INSUFFICIENT_BALANCE")
        res.upstream_error = f"HTTP {status}: 余额不足"
        return
    res.flags.append("UPSTREAM_ERROR")
    snippet = raw.strip().replace("\n", " ")[:180]
    res.upstream_error = f"HTTP {status}: {snippet}" if status else f"Network error: {snippet}"


def run_calibration(
    api_root: str,
    api_key: str,
    protocol: str,
    model: str,
    timeout: float = 30.0,
) -> CalibrationResult:
    """Run the 2-short calibration requests: (1) empty baseline, (2) fixed multi-script probe."""
    expected_delta = EXPECTED_DELTA_ANTHROPIC if protocol == "anthropic" else EXPECTED_DELTA_OPENAI
    res = CalibrationResult(expected_delta=expected_delta)

    # Short 1: empty baseline (fallback to "." only if gateway rejects empty string with non-CC 400)
    st1, body1, raw1 = _send_short_request(api_root, api_key, protocol, model, "", timeout)
    if st1 == 400 and "claude code" not in raw1.lower() and "客户端存在异常" not in raw1:
        st1, body1, raw1 = _send_short_request(api_root, api_key, protocol, model, ".", timeout)
    res.http_status_base = st1

    if st1 != 200:
        _classify_error(st1, raw1, res)
        return res

    tok1, rm1, reply1 = _extract_usage_and_meta(protocol, body1)
    res.overhead_tokens = tok1
    res.response_model = rm1
    if "claude code" in reply1.lower():
        res.self_identifies_cc = True
        res.flags.append("HIDDEN_CC_PROMPT")

    # Short 2: fixed calibration sentence
    st2, body2, raw2 = _send_short_request(api_root, api_key, protocol, model, CALIBRATION_PROBE_TEXT, timeout)
    res.http_status_probe = st2
    if st2 != 200:
        _classify_error(st2, raw2, res)
        return res

    tok2, rm2, _ = _extract_usage_and_meta(protocol, body2)
    res.probe_tokens = tok2
    if rm2 and not res.response_model:
        res.response_model = rm2

    if res.response_model and normalize_model_name(res.response_model) != normalize_model_name(model):
        # Ignore date suffix mismatch like claude-opus-4-6 vs claude-opus-4-6-20260206
        if not normalize_model_name(res.response_model).startswith(normalize_model_name(model)):
            res.model_mapped = True
            res.flags.append("MODEL_MAPPED")

    if tok1 is not None and tok2 is not None:
        delta = tok2 - tok1
        res.delta_tokens = delta
        if expected_delta > 0:
            mult = round(delta / expected_delta, 2)
            res.multiplier = mult
            if mult >= 1.25 or mult <= 0.75:
                res.flags.append("TOKEN_INFLATION")

    # Baseline injection threshold: normal Claude is 15-24, normal OpenAI Responses is 13-24
    if tok1 is not None and tok1 > 100:
        res.flags.append("PROMPT_INJECTION")

    res.ok = True
    return res
