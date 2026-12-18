"""Discovery (GET /v1/models) and 2-short calibration requests (overhead + billing multiplier)."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
import uuid

from ..models import CalibrationResult, normalize_model_name
from .common import (
    DEFAULT_CLAUDE_MODELS,
    DEFAULT_OPENAI_MODELS,
    CLAUDE_CODE_SYSTEM,
    CODEX_INSTRUCTIONS,
    build_anthropic_metadata,
    build_calibration_probe,
    build_client_headers,
    is_fpd_supported_model,
)

NON_CHAT_KEYWORDS = ("image", "dall-e", "whisper", "tts", "embedding", "moderation", "audio", "sora")


def _is_chat_model(model_id: str) -> bool:
    low = model_id.lower()
    return not any(k in low for k in NON_CHAT_KEYWORDS)


def fetch_models_list(api_root: str, api_key: str, timeout: float = 15.0, protocol: str = "openai") -> list[str]:
    headers = build_client_headers(protocol, api_key)
    # Mixed gateways may use either authentication header for model discovery.
    headers["x-api-key"] = api_key
    req = urllib.request.Request(
        f"{api_root}/models",
        headers=headers,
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
    session_id: str,
) -> tuple[int, dict, str]:
    headers = build_client_headers(protocol, api_key, stream=protocol == "openai", session_id=session_id)
    if protocol == "anthropic":
        endpoint = f"{api_root}/messages"
        payload = {
            "model": model,
            "max_tokens": 16,
            "stream": False,
            "system": [{"type": "text", "text": CLAUDE_CODE_SYSTEM}],
            "metadata": build_anthropic_metadata(session_id),
            "messages": [{"role": "user", "content": text}],
        }
    else:
        endpoint = f"{api_root}/responses"
        payload = {
            "model": model,
            "input": [{"role": "user", "content": [{"type": "input_text", "text": text}]}],
            "instructions": CODEX_INSTRUCTIONS,
            "stream": True,
            "store": False,
            "parallel_tool_calls": True,
            "include": ["reasoning.encrypted_content"],
            "reasoning": {"effort": "low"},
            "prompt_cache_key": session_id,
        }

    req = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers=headers,
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.headers.get_content_type() == "text/event-stream":
                # Codex requires streaming even for the short calibration probes.
                for raw_line in resp:
                    line = raw_line.decode("utf-8", errors="replace").strip()
                    if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                        continue
                    ev = json.loads(line[5:])
                    if ev.get("type") == "response.completed":
                        body = ev["response"]
                        return resp.status, body, json.dumps(body, ensure_ascii=False)
                    if ev.get("type") in ("response.failed", "response.incomplete", "error"):
                        return resp.status, {"error": ev}, line[5:]
                return resp.status, {"error": "incomplete_stream"}, "SSE ended without response.completed"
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
    """Run the 2-short calibration requests: (1) empty baseline, (2) dynamic SVO probe."""
    probe_text, expected_delta = build_calibration_probe(protocol, model=model)
    session_id = str(uuid.uuid4())
    res = CalibrationResult(expected_delta=expected_delta)

    # Short 1: empty baseline (fallback to "." if gateway rejects empty string with 400)
    st1, body1, raw1 = _send_short_request(api_root, api_key, protocol, model, "", timeout, session_id)
    if st1 == 400:
        st1, body1, raw1 = _send_short_request(api_root, api_key, protocol, model, ".", timeout, session_id)
    res.http_status_base = st1

    if st1 != 200 or body1.get("error"):
        _classify_error(st1, raw1, res)
        return res

    tok1, rm1, _ = _extract_usage_and_meta(protocol, body1)
    res.overhead_tokens = tok1
    res.response_model = rm1

    # Short 2: dynamic English SVO calibration probe
    st2, body2, raw2 = _send_short_request(api_root, api_key, protocol, model, probe_text, timeout, session_id)
    res.http_status_probe = st2
    if st2 != 200 or body2.get("error"):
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

    # Includes the minimal client identity prompt; keep it well below this threshold.
    if tok1 is not None and tok1 > 100:
        res.flags.append("PROMPT_INJECTION")

    res.ok = True
    return res
