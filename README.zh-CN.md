# l3s2（三长两短）

[English](README.md) | **简体中文**

独立、自包含、零第三方 Python 依赖的外部 LLM API 渠道质检工具（支持 **Anthropic `/v1/messages`** 与 **OpenAI `/v1/responses`**）。

采用 **「三长两短（l3s2）」测试法**——每个模型仅发 **5 次推理请求**：
1. **两短（~2 秒，几乎免费）**：
   - **短 1（空输入基线）**：测隐藏提示词注入量（`overhead`），并在上游报错时秒停省费、保留原始报错信息；
   - **短 2（动态英文主谓宾校准句）**：每次运行随机生成多行英文技术短句（零固定字符串），用 `(tok_2 - tok_1) / 原生增量` 算出精确计费倍率（抓 2×/4× 短请求虚标），并核对 `response.model` 映射情况。
2. **三长（~1 分钟）**：
   - 共享 25K–35K 程序化生成的英文代码/日志 + 1 张动态 256×256 PNG 图片前缀（零固定中文模板；Anthropic 附带 `cache_control: ephemeral` 与同轮固定 `metadata.user_id`；OpenAI 附带同轮固定 `prompt_cache_key` 及 `session_id`/`conversation_id` 请求头以支持多号池粘性会话），从 11 种语种题库中随机抽取 3 种不同语言串行提问，收齐后调用本地 `lmfpd --input` 离线打分；
   - 一次测完：**模型真假、防“短真长假”动态切池、带图兼容性、前缀缓存命中率、延迟与超时率**。

---

## 核心特性

- **零第三方 Python 依赖**：仅使用 Python 3.10+ 标准库；本地 `lmfpd` / `npx lmfpd@latest` 仅用于 `--input` 离线打分。
- **`/v1/models` 智能全量发现**：默认先拉取 `GET /v1/models`，自动对照 `lmfpd` 指纹参考库（兼容日期后缀与集群别名），把全部支持检测的 Claude/OpenAI 模型筛出来全检一遍，并清晰列出跳过的模型及原因。
- **混合中转站逐模型自动分流**：默认 `--protocol auto` 下，`claude-*` 自动走 `/v1/messages`，`gpt-*`/`codex` 自动走 `/v1/responses`。
- **客户端请求模拟**：参考 `sub2api`，GPT 请求统一使用 Codex CLI 身份（`codex_cli_rs/0.146.0`），Claude 请求统一使用 Claude Code 身份（`claude-cli/2.1.321`）。两短与三长均携带对应的请求头、精简身份提示词和会话信息；GPT 两短也使用流式 Responses，并设置 `store: false`；Claude 使用 JSON 字符串格式的 `metadata.user_id`，每次请求生成新的 `x-client-request-id`。同一组两短、同一轮三长分别共享会话。
- **中英双语输出**：支持 `--lang auto | zh | en`（默认跟随系统 locale），终端表格与渠道商客观报告均支持双语。
- **安全报告输出**：自动脱敏 API Key 并以 `0600` 权限写入 JSON（`-o`）与渠道商可截图客观 Markdown 报告（`--vendor-md`）。

---

## 快速上手

### 直接运行
```bash
# 1. 最简用法：先拉取 /v1/models，自动筛选全部支持指纹验证的 Claude/OpenAI 模型并按模型自动分流协议全测
./bin/l3s2 https://api.example.com -k "sk-xxx"

# 2. 使用环境变量传入 API Key（推荐用于脚本/自动化）
API_KEY="sk-xxx" ./bin/l3s2 https://api.example.com

# 3. 仅测试指定模型 + 多轮防混池（--rounds 2）+ 导出脱敏 JSON 与渠道商客观报告
API_KEY="sk-xxx" ./bin/l3s2 https://api.example.com \
  --models claude-opus-5-5,claude-sonnet-5-5 \
  --rounds 2 \
  --lang zh \
  -o /tmp/audit-report.json \
  --vendor-md /tmp/vendor-summary.md

# 4. 从 stdin 安全传入 API Key（不进命令行历史）
printf '%s' "sk-xxx" | ./bin/l3s2 https://api.example.com --key-stdin

# 5. 同时包含 /v1/models 中未在参考指纹库内的对话模型（仅测两短校准与缓存）
API_KEY="sk-xxx" ./bin/l3s2 https://api.example.com --all-models
```

### 本地安装为可编辑 Python 包
```bash
pip install -e .
l3s2 https://api.example.com -k "sk-xxx"
```

---

## 判定规则与标签说明

`FAIL` 仅用于实锤作假/做猫腻的情况；运行报错、明牌映射与缓存波动均归为 `WARN`：

| 判定 | 标签 | 含义 |
|---|---|---|
| **FAIL** | `MODEL_SUBSTITUTION` | 指纹识别的底层模型既不匹配请求模型，也不匹配 `response.model` |
| **FAIL** | `MIXED_POOL` | 多轮测试同一模型时真时假（掺假混池） |
| **FAIL** | `TOKEN_INFLATION` | 两短校准计费倍率异常（`>= 1.25x` 或 `<= 0.75x`） |
| **FAIL** | `PROMPT_INJECTION` | 空输入基线 `> 100` tokens（暗中注入长提示词） |
| **WARN** | `MODEL_MAPPED` | `response.model` 与请求不同，且指纹证实底层确为 `response.model`（明牌映射） |
| **WARN** | `CACHE_MISS` | 三长后两次请求的平均前缀缓存命中率 `< 50%` |
| **WARN** | `UPSTREAM_ERROR` | 两短校准阶段上游 HTTP/网络报错（报告保留原始错误摘要） |
| **WARN** | `PARTIAL_OR_FULL_HTTP_ERROR` | 三长阶段部分或全部请求非 200 |

GPT 两短校准固定使用 `reasoning.effort: low`，三长探测也默认使用 `low`，以减少推理耗时；`--effort` 可覆盖三长探测的设置。

空输入基线包含客户端模拟所需的精简身份提示词开销，仍按 `> 100` tokens 判断异常；两短使用相同身份提示词，计费倍率继续按 token 差值计算。GPT 两短的流内错误或未完成的流会记为 `UPSTREAM_ERROR`，并按默认策略跳过三长请求。

---

## Python SDK 与 Web 面板扩展

核心引擎 `AuditEngine` 与 CLI 完全解耦，可直接嵌入 FastAPI / Web UI 后端：

```python
from l3s2 import AuditConfig, AuditEngine, AuditEvent

engine = AuditEngine()
config = AuditConfig(base_url="https://api.example.com", api_key="sk-xxx", lang="zh")

def push_sse(ev: AuditEvent):
    # 直接推送给前端 SSE / WebSocket 渲染实时进度
    print(ev.stage, ev.model, ev.message)

report = engine.run(config, on_event=push_sse)
data = report.to_dict()  # 结构化 JSON
```

---

## 运行单元测试

```bash
python3 -m unittest discover -s tests -v
```

## 开源协议

[MIT](LICENSE)
