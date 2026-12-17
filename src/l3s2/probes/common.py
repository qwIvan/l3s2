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
import zlib

from ..models import normalize_model_name, strip_model_date_suffix

# Calibrated fixed probe text (from lmfpd tokenizer bank `my-prose`)
# Verified native deltas (probe_tokens - empty_baseline_tokens):
#   Anthropic Claude (4.6 & 5.5/5.2): 63
#   OpenAI Responses (o200k):         25
CALIBRATION_PROBE_TEXT = "မြန်မာဘာသာစကားသည် မြန်မာနိုင်ငံ၏ ရုံးသုံးဘာသာစကားဖြစ်သည်။"
EXPECTED_DELTA_ANTHROPIC = 63
EXPECTED_DELTA_OPENAI = 25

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
    prefixes = [
        "ledger", "limiter", "ingest", "cache", "scheduler", "index", "gateway",
        "billing", "wal", "rollup", "router", "broker", "worker", "syncer", "archiver",
    ]
    langs = ["Go", "Rust", "Python", "TypeScript", "Java", "C++"]
    stores = ["PostgreSQL", "Redis", "Kafka", "Memcached", "Etcd", "ClickHouse", "NVMe", "Parquet"]
    verbs = ["validate", "acquire", "flush", "compact", "rebalance", "verify", "dispatch", "commit"]
    actions = ["checksum", "partition lease", "watermark", "batch offset", "snapshot", "quorum ack"]
    risks = ["锁竞争", "重试风暴", "热点分区倾斜", "尾延迟放大", "重复提交", "内存积压", "连接池耗尽"]

    token_id = f"{rng.randrange(16**6):06x}"
    module = f"{rng.choice(prefixes)}_{token_id}_r{idx:02d}"
    lang, store = rng.choice(langs), rng.choice(stores)

    code_lines = [
        f"func {rng.choice(verbs)}_{module}_s{k:02d}(ctx context.Context, shard int, reqID string, attempt int) "
        f"(Stat_{token_id}_{k:02d}, error) {{ // step {k}: {rng.choice(verbs)} {rng.choice(actions)} on {store} "
        f"(shard % {rng.randint(5, 63)}), span={token_id}_{idx:02d}_{k:02d}, off={rng.randint(10000, 999999)} }}"
        for k in range(1, 55)
    ]
    log_lines = [
        f"2026-12-15T{rng.randint(0,23):02d}:{rng.randint(0,59):02d}:{rng.randint(0,59):02d}Z level=INFO "
        f"svc={module} lang={lang} store={store} p50_ms={rng.randint(5,60)} p99_ms={rng.randint(70,480)} "
        f"queue_depth={rng.randint(1,320)} inflight={rng.randint(1,128)} "
        f"msg=\"checkpoint flush completed for seg_{token_id}_{idx:02d}_{k:02d}\""
        for k in range(1, 35)
    ]
    picked_risks = "、".join(rng.sample(risks, 3))
    user_text = (
        f"第 {idx} 轮排查（批次 `{token_id}`）：模块 `{module}`（技术栈 {lang} + {store}）。\n"
        f"请结合以下伪代码片段与运行日志，重点分析高并发写入与节点重启场景下的 {picked_risks} 等风险：\n\n"
        f"```text\n" + "\n".join(code_lines) + "\n```\n\n"
        f"采样日志如下：\n```log\n" + "\n".join(log_lines) + "\n```\n"
        f"请给出根因排序、可观测性指标补充建议以及灰度验证方案。"
    )
    img_caption = f"上面附带了一张第 {idx} 轮（批次 {token_id}）的监控截图，请一并参考。" if has_image else None

    assistant_sections = [
        f"{s}. 针对 `{module}` 的第 {s} 项风险点（{rng.choice(risks)} / {store}）："
        f"当 `p99_ms > {rng.randint(100,350)}ms` 且 `queue_depth > {rng.randint(60,220)}` 时，"
        f"建议解耦租约续期与批量刷盘，采用带抖动的指数退避（base={rng.randint(20,200)}ms, cap={rng.randint(1500,5000)}ms），"
        f"并在 `span={token_id}_{idx:02d}_{s:02d}` 补充延迟与重试原因指标；灰度先切 {rng.choice([2,5,10])}% 流量观察 30 分钟。"
        for s in range(1, 16)
    ]
    assistant_text = (
        f"已收到第 {idx} 轮关于 `{module}`（批次 `{token_id}`）的分析请求。\n\n"
        f"### 核心排查结论\n" + "\n".join(assistant_sections) + f"\n\n总结：优先治理 `{store}` 的 {picked_risks}。"
    )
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
