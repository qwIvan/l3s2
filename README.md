# l3s2 (3-Long 2-Short / 三长两短)

**English** | [简体中文](README.zh-CN.md)

A standalone, self-contained, zero-dependency Python 3.10+ CLI auditor for external LLM API channels (supporting **Anthropic `/v1/messages`** and **OpenAI `/v1/responses`**).

Uses the **3-Long 2-Short (`l3s2`)** method — only **5 requests per model**:
1. **2-Short calibration (~2s, near-zero cost)**:
   - **Short 1 (empty baseline)**: detects hidden system prompt injection (`overhead`), and immediately short-circuits on upstream HTTP/network errors while preserving the raw error detail.
   - **Short 2 (dynamic English SVO probe)**: generates a fresh multi-line English technical probe each run (zero fixed strings) and computes the exact billing multiplier `(tok_2 - tok_1) / native_delta` to catch 2×/4× token inflation, while checking `response.model` remapping.
2. **3-Long multimodal probes (~1 min)**:
   - Shares a dynamically seeded 25K–35K token procedural English code/log + 256×256 PNG image prefix (zero fixed templates; with `cache_control: ephemeral` + per-round `metadata.user_id` on Anthropic, and `prompt_cache_key` + `session_id`/`conversation_id` headers on OpenAI for sticky-session routing), randomly samples 3 distinct languages from an 11-language prompt bank sequentially, and scores the collected replies offline via `lmfpd --input`.
   - Verifies in one pass: **model authenticity**, **long-context bait-and-switch routing**, **multimodal image compatibility**, **prefix cache hit rate**, and **latency / error rate**.

---

## Features

- **Zero third-party Python dependencies** (Python 3.10+ standard library only; invokes local `lmfpd` / `npx lmfpd@latest` strictly offline via `--input`).
- **Smart `/v1/models` auto-discovery**: fetches `GET /v1/models`, matches against `lmfpd`'s reference fingerprint bank (including date suffixes and known cluster aliases), and automatically skips non-chat / unbanked / unsupported-protocol models with clear reasons.
- **Per-model protocol routing**: on mixed relay endpoints (`--protocol auto`), `claude-*` models automatically route to `/v1/messages` and `gpt-*`/`codex` models route to `/v1/responses`.
- **Client request emulation**: following `sub2api`, GPT requests use a Codex CLI identity (`codex_cli_rs/0.146.0`), and Claude requests use a Claude Code identity (`claude-cli/2.1.321`). Both short and long probes carry the corresponding headers, minimal identity prompt, and session metadata. GPT short probes also use streaming Responses with `store: false`; Claude uses JSON-string `metadata.user_id` and a fresh `x-client-request-id` per request. Each calibration pair and each long-probe round shares its own session.
- **Bilingual CLI & reports**: auto-detects locale (`--lang auto | en | zh`) for both terminal tables and vendor-safe Markdown reports.
- **Safe reporting**: writes redacted `0600` JSON reports (`-o`) and vendor-safe objective Markdown summaries (`--vendor-md`).

---

## Quick Start

### Run directly
```bash
# 1. Simplest usage: auto-discover & audit all supported Claude/OpenAI models from /v1/models
./bin/l3s2 https://api.example.com -k "sk-xxx"

# 2. Pass API key via environment variable (recommended for scripts/CI)
API_KEY="sk-xxx" ./bin/l3s2 https://api.example.com

# 3. Audit specific models + 2 rounds (catch mixed pools) + export 0600 reports in English
API_KEY="sk-xxx" ./bin/l3s2 https://api.example.com \
  --models claude-opus-5-5,claude-sonnet-5-5 \
  --rounds 2 \
  --lang en \
  -o /tmp/audit-report.json \
  --vendor-md /tmp/vendor-summary.md

# 4. Pass API key via stdin (keeps key out of shell history & argv)
printf '%s' "sk-xxx" | ./bin/l3s2 https://api.example.com --key-stdin

# 5. Also include chat models from /v1/models that are not in the fingerprint bank
API_KEY="sk-xxx" ./bin/l3s2 https://api.example.com --all-models
```

### Install as an editable Python package
```bash
pip install -e .
l3s2 https://api.example.com -k "sk-xxx"
```

---

## Verdicts & Flags

`FAIL` is strictly reserved for confirmed tampering / fraud signals; operational, routing, and cache anomalies are reported as `WARN`:

| Verdict | Flag | Meaning |
|---|---|---|
| **FAIL** | `MODEL_SUBSTITUTION` | Fingerprint matches neither the requested model nor the disclosed `response.model` |
| **FAIL** | `MIXED_POOL` | Inconsistent model identity across rounds |
| **FAIL** | `TOKEN_INFLATION` | Abnormal billing multiplier (`>= 1.25x` or `<= 0.75x`) |
| **FAIL** | `PROMPT_INJECTION` | Empty-input baseline `> 100` tokens (hidden system prompt injection) |
| **WARN** | `MODEL_MAPPED` | `response.model` differs from requested model, and fingerprint confirms `response.model` |
| **WARN** | `CACHE_MISS` | Average prefix cache hit rate `< 50%` on turns 2–3 |
| **WARN** | `UPSTREAM_ERROR` | Non-200 HTTP or network error during 2-short calibration (raw error preserved) |
| **WARN** | `PARTIAL_OR_FULL_HTTP_ERROR` | Non-200 responses during 3-long probes |

GPT short calibration probes always use `reasoning.effort: low`, and long probes also default to `low` to reduce reasoning latency. Use `--effort` to override the setting for long probes.

The empty-input baseline includes the minimal client identity prompt and retains the `> 100` token threshold. Both short probes use the same identity prompt, so the billing multiplier still uses the token delta. In-stream errors or unfinished streams during GPT calibration produce `UPSTREAM_ERROR` and skip the long probes by default.

---

## Python SDK & Web UI Integration

`AuditEngine` is completely decoupled from the CLI and emits structured `AuditEvent` updates for SSE/WebSocket backends:

```python
from l3s2 import AuditConfig, AuditEngine, AuditEvent

engine = AuditEngine()
config = AuditConfig(base_url="https://api.example.com", api_key="sk-xxx", lang="en")

def push_sse(ev: AuditEvent):
    print(ev.stage, ev.model, ev.message)

report = engine.run(config, on_event=push_sse)
data = report.to_dict()  # JSON-serializable dict
```

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```

## License

[MIT](LICENSE)
