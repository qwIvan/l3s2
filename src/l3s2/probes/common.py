"""Shared utilities: URL normalization, PNG generator, multi-turn builder, offline Dubias scoring, 0600 writer."""

from __future__ import annotations

import base64
import glob
import json
import os
from pathlib import Path
import random
import struct
import subprocess
import tempfile
import uuid
import zlib

from ..models import normalize_model_name, strip_model_date_suffix

# Dynamic Short-2 calibration vocabulary (short high-frequency root English words = 1 token in both Claude & OpenAI o200k)
_CAL_LEADS = ("The", "This", "Each", "One", "That")
_CAL_SUBJECTS = (
    "node", "host", "user", "team", "code", "tool", "task", "core",
    "port", "disk", "file", "list", "page", "link", "plan", "rule",
    "test", "step", "mode", "line", "pool", "tree", "gate", "lock",
    "bank", "cell", "site", "room", "desk", "unit",
)
_CAL_VERBS = (
    "read", "sent", "kept", "made", "held", "left", "took", "gave",
    "used", "gets", "sets", "adds", "cuts", "puts", "sees", "runs",
    "asks", "pays", "fits", "ends", "lost", "paid", "said", "told",
    "went", "came", "felt", "knew", "drew", "grew",
)
_CAL_DETS = ("the", "each", "this", "one", "that")
_CAL_OBJECTS = (
    "file", "list", "page", "link", "plan", "rule", "test", "step",
    "mode", "line", "data", "time", "date", "name", "path", "size",
    "rate", "load", "form", "view", "note", "text", "word", "part",
    "item", "unit", "type", "kind", "mark", "sign",
)
_CAL_PREPS = ("after", "before", "under", "near", "from", "with", "into", "over")
_CAL_EVENTS = (
    "work", "test", "call", "read", "save", "send", "move", "open",
    "stop", "load", "show", "plan", "list", "view", "form", "play",
    "turn", "pass", "drop", "push", "pull", "wait", "exit", "help",
)

# Client identities mirror sub2api's built-in defaults. Keep each version in one place.
CODEX_VERSION = "0.146.0"
CLAUDE_CODE_VERSION = "2.1.321"
CLAUDE_CODE_SYSTEM = "You are Claude Code, Anthropic's official CLI for Claude."
CODEX_INSTRUCTIONS = "You are Codex, a coding agent running on the user's computer."
_CLAUDE_DEVICE_ID = uuid.uuid4().hex + uuid.uuid4().hex
_CLAUDE_CODE_BETAS = ",".join((
    "claude-code-20250219",
    "oauth-2025-04-20",
    "interleaved-thinking-2025-05-14",
    "prompt-caching-scope-2026-01-05",
    "effort-2025-11-24",
    "context-management-2025-06-27",
    "thinking-binding-controls-2026-08-01",
    "mid-conversation-output-config-2026-07-01",
    "extended-cache-ttl-2025-04-11",
))


def build_client_headers(
    protocol: str,
    api_key: str,
    *,
    stream: bool = False,
    session_id: str | None = None,
) -> dict[str, str]:
    """Build a consistent Codex CLI or Claude Code identity for each HTTP request."""
    headers = {
        "Content-Type": "application/json",
        "Authorization": f"Bearer {api_key}",
    }
    if protocol == "anthropic":
        headers.update({
            "User-Agent": f"claude-cli/{CLAUDE_CODE_VERSION} (external, cli)",
            "Accept": "application/json",  # Claude Code uses JSON Accept even for SSE.
            "x-api-key": api_key,
            "anthropic-version": "2023-06-01",
            "anthropic-beta": _CLAUDE_CODE_BETAS,
            "x-app": "cli",
            "x-stainless-lang": "js",
            "x-stainless-package-version": "0.94.0",
            "x-stainless-os": "Linux",
            "x-stainless-arch": "arm64",
            "x-stainless-runtime": "node",
            "x-stainless-runtime-version": "v24.3.0",
            "x-stainless-retry-count": "0",
            "x-stainless-timeout": "600",
            "anthropic-dangerous-direct-browser-access": "true",
            "x-client-request-id": str(uuid.uuid4()),
        })
        if stream:
            headers["x-stainless-helper-method"] = "stream"
    else:
        headers.update({
            "User-Agent": f"codex_cli_rs/{CODEX_VERSION} (Ubuntu 22.4.0; x86_64) xterm-256color",
            "Accept": "text/event-stream" if stream else "application/json",
            "originator": "codex_cli_rs",
            "version": CODEX_VERSION,
            "OpenAI-Beta": "responses=experimental",
            "x-codex-window-id": session_id or str(uuid.uuid4()),
        })
        if session_id:
            headers["session_id"] = session_id
            headers["conversation_id"] = session_id
    return headers


def build_anthropic_metadata(session_id: str) -> dict[str, str]:
    """Claude Code >= 2.1.78 sends user_id as a JSON string."""
    return {"user_id": json.dumps({
        "device_id": _CLAUDE_DEVICE_ID,
        "account_uuid": "",
        "session_id": session_id,
    }, separators=(",", ":"))}


def build_calibration_probe(
    protocol: str,
    model: str = "",
    rng: random.Random | None = None,
) -> tuple[str, int]:
    """Generate a dynamic realistic English SVO probe and return (text, expected_native_delta).

    Empirically calibrated against native tokenizers:
      - OpenAI o200k_base:      8 * lines - 1 (exact; `.\\n` merges into 1 token)
      - Anthropic Claude 4.5/4.6: 9 * lines - 2 (`.` and `\\n` stay separate)
      - Anthropic Claude 4.7+/5.x: ~10.4 * lines (newer Claude tokenizer)
    """
    r = rng or random.SystemRandom()
    num_lines = r.randint(6, 9)
    lines = [
        f"{r.choice(_CAL_LEADS)} {r.choice(_CAL_SUBJECTS)} {r.choice(_CAL_VERBS)} "
        f"{r.choice(_CAL_DETS)} {r.choice(_CAL_OBJECTS)} {r.choice(_CAL_PREPS)} {r.choice(_CAL_EVENTS)}."
        for _ in range(num_lines)
    ]
    text = "\n".join(lines)
    if protocol == "anthropic":
        norm = normalize_model_name(model)
        if any(ver in norm for ver in ("4.5", "4.6")):
            expected_delta = num_lines * 9 - 2
        else:
            expected_delta = round(num_lines * 10.4)
    else:
        expected_delta = num_lines * 8 - 1
    return text, expected_delta

DEFAULT_CLAUDE_MODELS = ["claude-opus-5-5", "claude-fable-5-2", "claude-sonnet-5-5"]
DEFAULT_OPENAI_MODELS = ["gpt-6.3-astra", "gpt-6.2-sol", "gpt-6.1-terra"]

# Built-in fallback set of lmfpd-supported Claude/OpenAI models (used only if unified_bank.json is not cached locally)
_FALLBACK_FPD_MODELS = {
    "claude.haiku.4.5",
    "claude.haiku.5.5",
    "claude.sonnet.4.6",
    "claude.sonnet.5",
    "claude.sonnet.5.5",
    "claude.opus.4.6",
    "claude.opus.4.7",
    "claude.opus.4.8",
    "claude.opus.5",
    "claude.opus.5.5",
    "claude.fable.5",
    "claude.fable.5.1",
    "claude.fable.5.2",
    "gpt.4o",
    "gpt.5.4",
    "gpt.5.5",
    "gpt.5.6.sol",
    "gpt.5.6.terra",
    "gpt.5.6.luna",
    "gpt.6.luna",
    "gpt.6.sol",
    "gpt.6.astra",
    "gpt.6.1.sol",
    "gpt.6.1.terra",
    "gpt.6.2.sol",
    "gpt.6.2.astra",
    "gpt.6.3.astra",
}
_KNOWN_FPD_CLUSTER_ALIASES = {"gpt.6.1.sol"}

CHALLENGES_BANK_PATH = Path(__file__).resolve().parent / "challenges_bank.json"
_CHALLENGES_BANK_CACHE: dict | None = None
_FPD_BANK_CACHE: set[str] | None = None


def load_challenges_bank() -> dict:
    global _CHALLENGES_BANK_CACHE
    if _CHALLENGES_BANK_CACHE is None:
        _CHALLENGES_BANK_CACHE = json.loads(CHALLENGES_BANK_PATH.read_text(encoding="utf-8"))
    return _CHALLENGES_BANK_CACHE


def sample_challenges(seed: int, k: int = 3) -> list[dict]:
    """Deterministically pick k distinct languages and random template variants matching lmfpd."""
    bank = load_challenges_bank()
    rng = random.Random(seed ^ 0x5F3759DF)
    lang_codes = sorted(bank.keys())
    picked_langs = rng.sample(lang_codes, k=min(k, len(lang_codes)))
    lengths = rng.sample(range(300, 341), k=len(picked_langs))
    out = []
    for idx, (lang, cnt) in enumerate(zip(picked_langs, lengths), start=1):
        spec = bank[lang]
        action = rng.choice(spec["actions"])
        prompt = spec["space"].join(
            [
                rng.choice(spec["openings"]),
                spec["request_template"].format(action=action, count=cnt),
                spec["rules"],
                rng.choice(spec["endings"]),
                rng.choice(spec["separators"]),
                spec["start"],
            ]
        )
        out.append({"id": f"probe-{idx}-{lang}", "lang": lang, "expected_count": cnt, "prompt": prompt})
    return out


def normalize_api_root(base_url: str) -> str:
    u = base_url.strip().rstrip("/")
    if not u.startswith(("http://", "https://")):
        raise ValueError(f"base_url must start with http:// or https://: {base_url}")
    if not u.endswith("/v1"):
        u += "/v1"
    return u


def make_png_base64(width: int, height: int, rng: random.Random) -> str:
    c1, c2, c3 = rng.randint(1, 251), rng.randint(1, 251), rng.randint(1, 251)
    p1, p2, p3 = rng.randint(1, 17), rng.randint(1, 17), rng.randint(1, 17)
    rows = []
    for y in range(height):
        row = bytearray([0])
        for x in range(width):
            row.extend(((x * p1 + y + c1) % 256, (y * p2 + x + c2) % 256, ((x ^ y) * p3 + c3) % 256))
        rows.append(bytes(row))
    raw = b"".join(rows)

    def chunk(tag: bytes, data: bytes) -> bytes:
        crc = zlib.crc32(tag + data) & 0xFFFFFFFF
        return struct.pack(">I", len(data)) + tag + data + struct.pack(">I", crc)

    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(raw, level=6)) + chunk(b"IEND", b"")
    return base64.b64encode(png).decode("ascii")


def build_turn_texts(idx: int, rng: random.Random, has_image: bool) -> tuple[str, str, str | None]:
    """Procedurally generate realistic English backend code, runtime logs, and brief notes with zero fixed templates."""
    prefixes = [
        "ledger", "limiter", "ingest", "cache", "scheduler", "index", "gateway",
        "billing", "wal", "rollup", "router", "broker", "worker", "syncer", "archiver",
    ]
    langs = ["Go", "Rust", "Python", "TypeScript", "Java", "C++"]
    stores = ["PostgreSQL", "Redis", "Kafka", "Memcached", "Etcd", "ClickHouse", "NVMe", "Parquet"]
    verbs = ["validate", "acquire", "flush", "compact", "rebalance", "verify", "dispatch", "commit"]
    actions = ["checksum", "partition_lease", "watermark", "batch_offset", "snapshot", "quorum_ack"]
    issues = [
        "lock contention", "retry storms", "hot shard skew", "tail latency spikes",
        "duplicate commits", "queue backlog", "connection pool exhaustion", "stale leases",
    ]
    openers = [
        "Check these code paths and logs",
        "Review this service trace and implementation",
        "Inspect the following handler and metrics",
        "Look over this module and runtime output",
        "Analyze these worker logs and routines",
    ]
    closers = [
        "List the top root causes and rollout checks.",
        "Rank likely bottlenecks and telemetry gaps.",
        "Summarize failure modes and canary steps.",
        "Outline mitigation steps and alert thresholds.",
    ]
    img_notes = [
        "Attached is the dashboard snapshot for this window.",
        "See the attached latency chart for context.",
        "Included the monitoring graph from the same interval.",
    ]
    note_actions = [
        "decouple lease renewal from batch flush",
        "add jittered exponential backoff",
        "bound inflight concurrency per partition",
        "shed non-critical background compaction",
        "split read and write connection pools",
        "emit per-shard queue wait histograms",
    ]

    token_id = f"{rng.randrange(16**6):06x}"
    module = f"{rng.choice(prefixes)}_{token_id}_r{idx:02d}"
    lang, store = rng.choice(langs), rng.choice(stores)

    code_lines = [
        f"func {rng.choice(verbs)}_{module}_s{k:02d}(ctx context.Context, shard int, reqID string, attempt int) "
        f"(Stat_{token_id}_{k:02d}, error) {{ // {rng.choice(verbs)} {rng.choice(actions)} on {store} "
        f"shard={rng.randint(5, 63)} span={token_id}_{idx:02d}_{k:02d} off={rng.randint(10000, 999999)} }}"
        for k in range(1, 55)
    ]
    log_lines = [
        f"2026-12-{rng.randint(10,28):02d}T{rng.randint(0,23):02d}:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}Z "
        f"level=INFO svc={module} lang={lang} store={store} p50_ms={rng.randint(5,60)} p99_ms={rng.randint(70,480)} "
        f"queue_depth={rng.randint(1,320)} inflight={rng.randint(1,128)} seg=seg_{token_id}_{idx:02d}_{k:02d}"
        for k in range(1, 35)
    ]
    picked_issues = ", ".join(rng.sample(issues, 3))
    user_text = (
        f"{rng.choice(openers)} for `{module}` ({lang} / {store}, focus: {picked_issues}):\n\n"
        f"```go\n" + "\n".join(code_lines) + "\n```\n\n"
        f"```log\n" + "\n".join(log_lines) + "\n```\n\n"
        f"{rng.choice(closers)}"
    )
    img_caption = rng.choice(img_notes) if has_image else None

    assistant_bullets = [
        f"- `{module}` item {s} ({rng.choice(issues)} on {store}): when `p99_ms > {rng.randint(100,350)}` "
        f"and `queue_depth > {rng.randint(60,220)}`, {rng.choice(note_actions)} "
        f"(base={rng.randint(20,200)}ms, cap={rng.randint(1500,5000)}ms, span={token_id}_{idx:02d}_{s:02d}); "
        f"canary at {rng.choice([2, 5, 10])}% for {rng.choice([15, 20, 30])}m."
        for s in range(1, 16)
    ]
    assistant_text = "\n".join(assistant_bullets) + f"\n\nPriority: mitigate {picked_issues} on `{store}`."
    return user_text, assistant_text, img_caption


def find_fpd_cmd() -> list[str]:
    cached = sorted(glob.glob(os.path.expanduser("~/.npm/_npx/*/node_modules/.bin/fpd")))
    if cached and os.path.exists(cached[-1]):
        return [cached[-1]]
    return ["npx", "-y", "lmfpd@latest"]


def load_fpd_supported_models() -> set[str]:
    """Load normalized model IDs from local lmfpd unified_bank.json (with built-in fallback)."""
    global _FPD_BANK_CACHE
    if _FPD_BANK_CACHE is not None:
        return _FPD_BANK_CACHE

    supported: set[str] = set(_KNOWN_FPD_CLUSTER_ALIASES)
    bank_paths = sorted(glob.glob(os.path.expanduser("~/.npm/_npx/*/node_modules/lmfpd/data/unified_bank.json")))
    loaded = False
    if bank_paths and os.path.exists(bank_paths[-1]):
        try:
            data = json.loads(Path(bank_paths[-1]).read_text(encoding="utf-8"))
            for item in data.get("models") or []:
                if not isinstance(item, dict):
                    continue
                for key in ("id", "display_name"):
                    val = item.get(key)
                    if not isinstance(val, str) or not val.strip():
                        continue
                    norm = normalize_model_name(val)
                    supported.add(norm)
                    if "/" in norm:
                        for part in norm.split("/"):
                            if part.strip():
                                supported.add(part.strip())
            loaded = True
        except Exception:
            loaded = False

    if not loaded:
        supported.update(_FALLBACK_FPD_MODELS)

    _FPD_BANK_CACHE = supported
    return _FPD_BANK_CACHE


def is_fpd_supported_model(model_id: str, bank: set[str] | None = None) -> bool:
    """Return True if model_id matches a reference fingerprint in lmfpd's bank."""
    ref = bank if bank is not None else load_fpd_supported_models()
    norm = normalize_model_name(model_id)
    base = strip_model_date_suffix(norm)
    return norm in ref or base in ref


def offline_score_dubias(samples: list[dict]) -> dict:
    if not samples:
        return {}
    with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
        json.dump(samples, tf, ensure_ascii=False)
        tmp_path = tf.name
    try:
        cmd = find_fpd_cmd() + ["--input", tmp_path, "--no-update-check", "--json"]
        env = dict(os.environ, FPD_NO_UPDATE_CHECK="1")
        proc = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            return {"error": f"lmfpd_exit_{proc.returncode}", "stderr": proc.stderr.strip()[:400]}
        return json.loads(proc.stdout)
    except Exception as e:
        return {"error": f"lmfpd_exception: {e}"}
    finally:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass


def redact_secrets(text: str, secret: str) -> str:
    if not secret:
        return text
    return text.replace(secret, "[REDACTED]")


def write_secure_file(path: Path, content: str, secret: str = "", overwrite: bool = True) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    safe = redact_secrets(content, secret)
    flags = os.O_WRONLY | os.O_CREAT | (os.O_TRUNC if overwrite else os.O_EXCL)
    fd = os.open(path, flags, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(safe)
    os.chmod(path, 0o600)
