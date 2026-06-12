---
name: "cli-anything-log"
description: CLI harness for DongMonitor 日志检索 — 通过 tianmeng_search 接口跨机器流式 grep 应用日志，支持系统/应用/分组/IP/路径过滤，自动管理服务端 sessionId
version: 0.1.0
entrypoint: cli-anything-log
---

## Overview

`cli-anything-log` 是面向 JD DongMonitor（dongmonitor.jd.com）日志检索（logbook）功能的命令行封装，让 AI agent / 终端用户通过命令行执行跨机器、跨日志文件的关键字 grep。

底层使用 tianmeng_search v1 接口：
- `POST /v1/log/session/new` — 创建 stateful sessionId（必须）
- `POST /v1/log/grep` — 用 sessionId 拉取增量扫描结果，自动轮询直到 `finished=true`

**重要**：服务端 sessionId 必须由 `/log/session/new` 创建，client 自造无效。本 CLI 已内置自动创建。

## Prerequisites

- Python ≥ 3.9
- 必填：`$LOG_JD_COOKIE`（或回退 `$DONGMONITOR_COOKIE` / `$DC_JD_COOKIE`），需包含登录态 + `logbook_u`
- 可选：`$LOG_ERP`（覆盖 cookie 解析出的 erp）

## Installation

```bash
pip install -e ./log/agent-harness
# 或
pip install git+coding.jd.com:cli_anything/dc_agent_cli.git#subdirectory=log/agent-harness
```

## Authentication（Cookie 创建 / 保存 / 生效 / 失效）

> ⚠️ **常见疑问：能不能只填 ERP 就自动获取 Cookie？**
> **不能。** DongMonitor 走 JD SSO 登录态，Cookie 里的 `logbook_u`、`thor`、`sso_token`、`pin` 等字段必须由**浏览器完成 SSO 登录**才会下发，服务端没有「凭 ERP 换 Cookie」的接口，任何 CLI/脚本都无法绕过。
> 好消息：**Cookie 一次抓取可复用数小时到数天**（取决于 SSO 续签），本 CLI 会从 Cookie 里的 `logbook_u` **自动解析 ERP**，所以你**只需要配置一次 Cookie**，之后无需再填 ERP。

### 第 1 步：创建（抓取）Cookie

1. 浏览器打开并登录 https://dongmonitor.jd.com/logbook/query/history
2. F12 打开 DevTools → 切到 **Network** 面板
3. 在页面上随便点一次查询，让它发起一个 XHR 请求（例如 `/v1/log/grep` 或 `/v1/log/session/new`）
4. 点中那条请求 → **Request Headers** → 找到 `Cookie:` → **复制整行 value**（很长，通常 2~5 KB）

关键字段自检（缺一不可）：`pin=...`、`logbook_u=...`、`thor=...`、`sso_token=...`（具体名字偶尔会变，复制整段即可）。

### 第 2 步：保存 Cookie（让它持久生效）

**推荐**：写到 `~/.dc_env` 并在 shell 配置里 source，这样新开终端自动生效：

```bash
# 一次性写入（注意用单引号包裹，避免 $ / ; 被 shell 解释）
cat >> ~/.dc_env <<'EOF'
export LOG_JD_COOKIE='粘贴你抓到的完整 cookie 字符串'
EOF
chmod 600 ~/.dc_env

# 让 zsh/bash 每次启动都加载（只需执行一次）
grep -q 'source ~/.dc_env' ~/.zshrc || echo '[ -f ~/.dc_env ] && source ~/.dc_env' >> ~/.zshrc

# 当前窗口立即生效
source ~/.dc_env
```

**备选方案**：
- 只想临时用一次：`export LOG_JD_COOKIE='...'` 然后直接跑命令
- 不想写环境变量：每次用 `--cookie '...'` 传参覆盖
- 和 dc / xingyun skill 复用同一份 Cookie：设 `DC_JD_COOKIE` 或 `DONGMONITOR_COOKIE`，本 CLI 会自动回退读取

Cookie 变量优先级：`--cookie` 参数 > `LOG_JD_COOKIE` > `DONGMONITOR_COOKIE` > `DC_JD_COOKIE`。

### 第 3 步：验证 Cookie 是否生效

```bash
cli-anything-log auth
```

就绪时应看到：
- `cookie_present: ✅ True`
- `logbook_u_in_cookie: ✅ True`   ← 缺这一项说明你复制的 Cookie 不完整
- `erp: <你的 ERP>`                 ← 已从 cookie 自动解析，无需再手动设

随后任跑一条查询确认端到端链路：
```bash
cli-anything-log query --system vrp-brain --app urban-realtime-dispatch -k "ERROR" --minutes 5
```

### 第 4 步：Cookie 失效怎么办

出现以下症状通常就是 Cookie 过期，**重新执行第 1~2 步**即可：
- `auth` 显示 `logbook_u_in_cookie: ❌`
- 请求返回 401 / 403 / "未登录" / 跳转到 SSO 登录页
- 查询一直 `finished=false` 且 `scannedLines=0`

> 💡 **覆盖式更新**：直接编辑 `~/.dc_env` 里那行 `LOG_JD_COOKIE=...` 替换成新值，然后 `source ~/.dc_env` 即可；不要叠加多行。

### （可选）ERP 覆盖

99% 的情况不需要设。仅当你拿别人的 Cookie 调试、或 `logbook_u` 解析异常时才手动覆盖：
```bash
export LOG_ERP=your.erp
# 或单次命令传参
cli-anything-log query --erp your.erp --system ... --app ... -k "..."
```
ERP 解析优先级：`--erp` 参数 > `LOG_ERP` > `DC_ERP` > Cookie 中的 `logbook_u` > `$USER`。

## Global Flags

| Flag | Description |
|------|-------------|
| `--json` | 以 JSON 格式输出（agent 调用首选） |
| `--cookie <str>` | 临时覆盖 `$LOG_JD_COOKIE` |

## Commands

### `auth` — 检查就绪状态

```bash
cli-anything-log auth
cli-anything-log --json auth
```

### `query` — 搜索日志

```bash
# 最近 30 分钟搜 ERROR
cli-anything-log query --system vrp-brain --app urban-realtime-dispatch -k "ERROR"

# 最近 15 分钟，IP 过滤，输出 JSON
cli-anything-log --json query --system vrp-brain --app urban-realtime-dispatch \
    -k "timeout" --minutes 15 --ip 11.22.33.44

# 指定时间窗
cli-anything-log query --system vrp-brain --app urban-realtime-dispatch \
    -k "OOM" --start "2026-05-11 14:00:00" --end "2026-05-11 14:30:00"

# 正则匹配 + 多分组过滤
cli-anything-log query --system vrp-brain --app urban-realtime-dispatch \
    -k "Exception.*caused by" --regex -g group-a -g group-b
```

**关键参数**：
- `--system / --app`（必填）：systemName / appName
- `-k / --keyword`（必填）：关键字，支持中文 UTF-8
- `--regex/--no-regex`：正则模式
- `-g / --ip / -p`：分组 / IP / 日志路径过滤，可重复
- `--start / --end`：时间窗（毫秒/秒/`YYYY-MM-DD HH:MM:SS`）
- `--minutes`：未给 `--start` 时取最近 N 分钟（默认 30）
- `--max-lines`：单轮返回上限（服务端硬上限 500，超过自动 clamp）
- `--max-polls / --poll-interval`：轮询次数 / 间隔秒
- `--limit`：rich 模式最多展示行数（默认 50）

**输出（JSON 模式）**：
```json
{
  "sessionId": "2053770411279123261",
  "percentage": 1.0,
  "finished": true,
  "scannedLines": 4399185,
  "totalLines": 4399185,
  "hits": [
    {"labels": {"ip": "...", "group": "...", "logicFile": "..."},
     "line_num": 12345, "content": "..."}
  ]
}
```

### `count` — 只统计命中行数

```bash
cli-anything-log count --system vrp-brain --app urban-realtime-dispatch \
    -k "ERROR" --minutes 15
```

输出：`keyword='ERROR' hits=26 scanned=4399185/4399185 finished=True percentage=1.0`

## Notes

- 服务端 maxLines 上限约 500，CLI 已自动 clamp。
- 时间窗越大扫描越久；建议先 `--minutes 15` 试探。
- 中文 keyword 自动按 UTF-8 编码（避免 requests 默认 latin-1 报错）。
- `count` 内部使用 `stop_on_found=False` + 默认 30 轮轮询，尽量扫完整时间窗。
- 服务端会按 sessionId 复用上下文；同一关键字短时间多次查询建议复用 sessionId（高级用法，目前 CLI 每次都重建）。