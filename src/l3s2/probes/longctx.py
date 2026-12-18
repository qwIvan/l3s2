"""3-long 25K+ multimodal long-context Dubias + prefix cache probe (pure stdlib SSE)."""

from __future__ import annotations

import hashlib
import json
import random
import secrets
import time
from typing import Callable
import urllib.error
import urllib.request
import uuid

from ..models import LongCtxRoundResult, LongCtxSample, is_model_match
from .common import (
    build_turn_texts,
    make_png_base64,
    offline_score_dubias,
    pick_user_agent,
    sample_challenges,
)


def build_anthropic_history(history_pairs: int, seed: int) -> list[dict]:
    if history_pairs <= 0:
        return []
    rng = random.Random(seed)
    img_turn = min(3, history_pairs)
    img_b64 = make_png_base64(256, 256, rng)
    history: list[dict] = []
    for i in range(1, history_pairs + 1):
        has_img = i == img_turn
        u_txt, a_txt, caption = build_turn_texts(i, rng, has_img)
        u_blocks: list[dict] = [{"type": "text", "text": u_txt}]
        if has_img:
            u_blocks.append({"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": img_b64}})
            if caption:
                u_blocks.append({"type": "text", "text": caption})
        history.append({"role": "user", "content": u_blocks})
        history.append({"role": "assistant", "content": [{"type": "text", "text": a_txt}]})
    if history:
        history[-1]["content"][-1]["cache_control"] = {"type": "ephemeral"}
    return history


def build_openai_history(history_pairs: int, seed: int) -> list[dict]:
    if history_pairs <= 0:
        return []
    rng = random.Random(seed)
    img_turn = min(3, history_pairs)
    img_url = "data:image/png;base64," + make_png_base64(256, 256, rng)
    history: list[dict] = []
    for i in range(1, history_pairs + 1):
        has_img = i == img_turn
        u_txt, a_txt, caption = build_turn_texts(i, rng, has_img)
        u_blocks: list[dict] = [{"type": "input_text", "text": u_txt}]
        if has_img:
            u_blocks.append({"type": "input_image", "image_url": img_url})
            if caption:
                u_blocks.append({"type": "input_text", "text": caption})
        history.append({"role": "user", "content": u_blocks})
        history.append({"role": "assistant", "content": [{"type": "output_text", "text": a_txt}]})
    return history


def _stream_anthropic(
    api_root: str,
    api_key: str,
    payload: dict,
    timeout: float,
    user_agent: str | None = None,
) -> tuple[LongCtxSample, str]:
    req = urllib.request.Request(
        f"{api_root}/messages",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
            "x-api-key": api_key,
            "Authorization": f"Bearer {api_key}",
            "anthropic-version": "2023-06-01",
            "User-Agent": user_agent or pick_user_agent("anthropic"),
        },
    )
    t0 = time.monotonic()
    http_status = 0
    resp_model = None
    usage: dict = {}
    parts: list[str] = []
    err_type, err_detail = None, None

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            http_status = resp.status
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                et = ev.get("type")
                if et == "message_start":
                    msg = ev.get("message") or {}
                    resp_model = msg.get("model") or resp_model
                    usage.update(msg.get("usage") or {})
                elif et == "content_block_delta":
                    delta = ev.get("delta") or {}
                    if delta.get("type") == "text_delta" and delta.get("text"):
                        parts.append(delta["text"])
                elif et == "message_delta":
                    usage.update(ev.get("usage") or {})
                elif et == "error":
                    err_type = "sse_error"
                    err_detail = json.dumps(ev.get("error") or ev, ensure_ascii=False)[:300]
    except urllib.error.HTTPError as e:
        http_status = e.code
        err_type = f"http_{e.code}"
        try:
            err_detail = e.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            err_detail = str(e)
        finally:
            e.close()
    except Exception as e:
        err_type = type(e).__name__
        err_detail = str(e)[:300]

    text = "".join(parts)
    sample = LongCtxSample(
        challenge=0,
        expected_count=0,
        http_status=http_status,
        elapsed_seconds=round(time.monotonic() - t0, 2),
        response_model=resp_model,
        input_tokens=usage.get("input_tokens"),
        cache_creation_tokens=usage.get("cache_creation_input_tokens"),
        cache_read_tokens=usage.get("cache_read_input_tokens"),
        output_tokens=usage.get("output_tokens"),
        text_len=len(text),
        error_type=err_type,
        error_detail=err_detail,
    )
    return sample, text


def _stream_openai(
    api_root: str,
    api_key: str,
    payload: dict,
    timeout: float,
    session_id: str | None = None,
    user_agent: str | None = None,
) -> tuple[LongCtxSample, str]:
    headers = {
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "Authorization": f"Bearer {api_key}",
        "User-Agent": user_agent or pick_user_agent("openai"),
    }
    if session_id:
        headers["session_id"] = session_id
        headers["conversation_id"] = session_id
    req = urllib.request.Request(
        f"{api_root}/responses",
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers=headers,
    )
    t0 = time.monotonic()
    http_status = 0
    resp_model = None
    usage: dict = {}
    parts: list[str] = []
    err_type, err_detail = None, None

    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            http_status = resp.status
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if not data_str or data_str == "[DONE]":
                    continue
                try:
                    ev = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                et = ev.get("type")
                if et == "response.output_text.delta" and ev.get("delta"):
                    parts.append(ev["delta"])
                elif et in ("response.completed", "response.done"):
                    r_obj = ev.get("response") or {}
                    resp_model = r_obj.get("model") or resp_model
                    usage.update(r_obj.get("usage") or {})
                    if not parts:
                        for item in r_obj.get("output") or []:
                            if isinstance(item, dict):
                                for c in item.get("content") or []:
                                    if isinstance(c, dict) and c.get("text"):
                                        parts.append(c["text"])
                elif et in ("response.failed", "error"):
                    err_type = et
                    err_detail = json.dumps(ev.get("error") or ev, ensure_ascii=False)[:300]
    except urllib.error.HTTPError as e:
        http_status = e.code
        err_type = f"http_{e.code}"
        try:
            err_detail = e.read().decode("utf-8", errors="replace")[:300]
        except Exception:
            err_detail = str(e)
        finally:
            e.close()
    except Exception as e:
        err_type = type(e).__name__
        err_detail = str(e)[:300]

    text = "".join(parts)
    in_details = usage.get("input_tokens_details") or {}
    out_details = usage.get("output_tokens_details") or {}
    sample = LongCtxSample(
        challenge=0,
        expected_count=0,
        http_status=http_status,
        elapsed_seconds=round(time.monotonic() - t0, 2),
        response_model=resp_model,
        input_tokens=usage.get("input_tokens"),
        cached_tokens=in_details.get("cached_tokens"),
        output_tokens=usage.get("output_tokens"),
        reasoning_tokens=out_details.get("reasoning_tokens"),
        text_len=len(text),
        error_type=err_type,
        error_detail=err_detail,
    )
    return sample, text


def _compute_cache_hit_avg(protocol: str, samples: list[LongCtxSample]) -> float | None:
    rates: list[float] = []
    for s in samples[1:]:  # Turns 2 & 3 verify cache read
        if s.http_status != 200:
            continue
        if protocol == "anthropic":
            tot = (s.input_tokens or 0) + (s.cache_creation_tokens or 0) + (s.cache_read_tokens or 0)
            if tot > 0 and s.cache_read_tokens is not None:
                rates.append(s.cache_read_tokens / tot * 100.0)
        else:
            if s.input_tokens and s.input_tokens > 0 and s.cached_tokens is not None:
                rates.append(s.cached_tokens / s.input_tokens * 100.0)
    if not rates:
        return None
    return round(sum(rates) / len(rates), 2)


def run_longctx_round(
    api_root: str,
    api_key: str,
    protocol: str,
    model: str,
    round_index: int,
    history_pairs: int = 3,
    seed: int | None = None,
    effort: str = "high",
    max_tokens: int = 4096,
    timeout: float = 180.0,
    on_sample: Callable[[LongCtxSample], None] | None = None,
    scorer: Callable[[list[dict]], dict] = offline_score_dubias,
) -> LongCtxRoundResult:
    """Run one 3-long round sharing a 25K+ multimodal prefix and score offline via Dubias."""
    actual_seed = seed if seed is not None else secrets.randbits(32)
    session_id = str(uuid.uuid4())
    user_hash = hashlib.sha256(f"l3s2:{actual_seed}:{model}".encode("utf-8")).hexdigest()
    anthropic_user_id = f"user_{user_hash}_account__session_{session_id}"
    ua = pick_user_agent(protocol)

    if protocol == "anthropic":
        history = build_anthropic_history(history_pairs, actual_seed)
    else:
        history = build_openai_history(history_pairs, actual_seed)
    prefix_sha = hashlib.sha256(json.dumps(history, ensure_ascii=False).encode("utf-8")).hexdigest()[:12]

    result = LongCtxRoundResult(
        round_index=round_index,
        seed=actual_seed,
        prefix_sha256_12=prefix_sha,
        session_id=session_id,
    )
    dubias_inputs: list[dict] = []
    challenges = sample_challenges(actual_seed, k=3)

    for idx, ch in enumerate(challenges, start=1):
        if protocol == "anthropic":
            payload = {
                "model": model,
                "max_tokens": max_tokens,
                "stream": True,
                "metadata": {"user_id": anthropic_user_id},
                "messages": list(history) + [{"role": "user", "content": [{"type": "text", "text": ch["prompt"]}]}],
            }
            sample, text = _stream_anthropic(api_root, api_key, payload, timeout, user_agent=ua)
        else:
            payload = {
                "model": model,
                "stream": True,
                "prompt_cache_key": session_id,
                "input": list(history) + [{"role": "user", "content": [{"type": "input_text", "text": ch["prompt"]}]}],
            }
            if effort and effort.lower() != "none":
                payload["reasoning"] = {"effort": effort}
            sample, text = _stream_openai(api_root, api_key, payload, timeout, session_id=session_id, user_agent=ua)

        sample.challenge = idx
        sample.expected_count = ch["expected_count"]
        result.samples.append(sample)
        if on_sample:
            on_sample(sample)
        if sample.http_status == 200 and text.strip():
            dubias_inputs.append({"text": text, "expected_count": ch["expected_count"]})

    result.cache_hit_pct_avg = _compute_cache_hit_avg(protocol, result.samples)

    if dubias_inputs:
        scored = scorer(dubias_inputs)
        if scored.get("error"):
            result.error = str(scored["error"])
        else:
            an = scored.get("analysis") or ((scored.get("rounds") or [{}])[0].get("analysis") if scored.get("rounds") else {}) or {}
            result.top3 = [
                {
                    "display_name": r.get("display_name"),
                    "score": round(float(r.get("score") or 0.0), 3),
                    "probability": round(float(r.get("probability")), 4) if isinstance(r.get("probability"), (int, float)) else None,
                }
                for r in (an.get("results") or [])[:3]
            ]
            top_display = result.top3[0]["display_name"] if result.top3 and result.top3[0].get("display_name") else None
            result.prediction = top_display or an.get("prediction")
            result.probability = an.get("probability")
            if result.prediction:
                result.model_match = is_model_match(model, result.prediction)
    else:
        result.error = "no_valid_samples"

    return result
