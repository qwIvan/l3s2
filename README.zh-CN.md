# l3s2（三长两短）

[English](README.md) | **简体中文**

独立、自包含、零第三方 Python 依赖的外部 LLM API 渠道质检工具（支持 **Anthropic `/v1/messages`** 与 **OpenAI `/v1/responses`**）。

采用 **「三长两短（l3s2）」测试法**——每个模型仅发 **5 次推理请求**：
1. **两短（~2 秒，几乎免费）**：
   - **短 1（空输入基线）**：测隐藏提示词注入量（`overhead`），同时秒拦 403 欠费、502 不可用、400 客户端限制；
   - **短 2（固定校准句）**：用 `(tok_2 - tok_1) / 原生增量` 算出精确计费倍率（抓 2×/4× 短请求虚标），并核对 `responseModel` 静默映射。
2. **三长（~1 分钟）**：
   - 共享 25K–35K 多轮代码/日志 + 1 张动态 256×256 PNG 图片前缀（Claude 自动附带 `cache_control: ephemeral`），从 11 种语种题库中随机抽取 3 种不同语言串行提问，收齐后调用本地 `lmfpd --input` 离线打分；
   - 一次测完：**模型真假、防“短真长假”动态切池、带图兼容性、前缀缓存命中率、延迟与超时率**。

---

## 核心特性

- **零第三方 Python 依赖**：仅使用 Python 3.10+ 标准库；本地 `lmfpd` / `npx lmfpd@latest` 仅用于 `--input` 离线打分。
- **`/v1/models` 智能全量发现**：默认先拉取 `GET /v1/models`，自动对照 `lmfpd` 指纹参考库（兼容日期后缀与集群别名），把全部支持检测的 Claude/OpenAI 模型筛出来全检一遍，并清晰列出跳过的模型及原因。
- **混合中转站逐模型自动分流**：默认 `--protocol auto` 下，`claude-*` 自动走 `/v1/messages`，`gpt-*`/`codex` 自动走 `/v1/responses`。
- **中英双语输出**：支持 `--lang auto | zh | en`（默认跟随系统 locale），终端表格与渠道商客观报告均支持双语。
- **安全报告输出**：自动脱敏 API Key 并以 `0600` 权限写入 JSON（`-o`）与渠道商可截图客观 Markdown 报告（`--vendor-md`）。

---

## 安装与快速上手

### 方式 A：无需安装直接运行 / 软链接到 `~/.local/bin`（推荐）
```bash
# 可选：软链接为全局命令 l3s2，不污染系统 Python 环境
mkdir -p ~/.local/bin && ln -sf "$(pwd)/bin/l3s2" ~/.local/bin/l3s2

# 1. 最简用法：先拉取 /v1/models，自动筛选全部支持指纹验证的 Claude/OpenAI 模型并按模型自动分流协议全测
l3s2 https://api.example.com -k "sk-xxx"

# 2. 使用环境变量传入 API Key（推荐用于脚本/自动化）
API_KEY="sk-xxx" l3s2 https://api.example.com

# 3. 仅测试指定模型 + 多轮防混池（--rounds 2）+ 导出脱敏 JSON 与渠道商客观报告
API_KEY="sk-xxx" l3s2 https://api.example.com \
  --models claude-opus-5-5,claude-sonnet-5-5 \
  --rounds 2 \
  --lang zh \
  -o /tmp/audit-report.json \
  --vendor-md /tmp/vendor-summary.md

# 4. 从 stdin 安全传入 API Key（不进命令行历史）
printf '%s' "sk-xxx" | l3s2 https://api.example.com --key-stdin

# 5. 同时包含 /v1/models 中未在参考指纹库内的对话模型（仅测两短校准与缓存）
API_KEY="sk-xxx" l3s2 https://api.example.com --all-models
```

### 方式 B：本地安装为可编辑 Python 包
```bash
pip install -e .
l3s2 https://api.example.com -k "sk-xxx"
```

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
