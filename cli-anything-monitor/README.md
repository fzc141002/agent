# cli-anything-monitor

`cli-anything-log` 独立项目仓库 —— 基于 JD DongMonitor `tianmeng_search` 接口的跨机器日志 grep CLI，
原属 `dc_agent_cli` 的 `log/agent-harness`，现已拆分为独立可发布、可被 AI agent skill 调用的项目。

## 功能

- `cli-anything-log auth` — 检查 cookie / erp 就绪状态
- `cli-anything-log query` — 创建 sessionId，自动轮询拉日志命中行
- `cli-anything-log count` — 仅统计命中行数

详细的 cookie 配置、参数说明与 skill 调用方式见根目录 [`SKILL.md`](SKILL.md)。

## 安装

```bash
# 推荐：在独立 venv 中安装
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
```

安装完毕后将注册命令 `cli-anything-log`：

```bash
cli-anything-log --help
```

## 快速验证

```bash
# 1. 配置 cookie（一次性）
export LOG_JD_COOKIE='浏览器抓取的完整 cookie 字符串'

# 2. 检查认证状态
cli-anything-log auth

# 3. 跑一条查询
cli-anything-log query \
    --system vrp-brain \
    --app urban-realtime-dispatch \
    -k "算法发送tms系统的笼车任务数为" \
    --minutes 30
```

## 目录结构

```
cli-anything-monitor/
├── setup.py                     # 独立项目打包配置
├── SKILL.md                     # 顶层 skill 描述（供 agent 发现）
├── README.md
└── cli_anything/
    └── log/
        ├── __init__.py
        ├── __main__.py          # python -m cli_anything.log
        ├── cli.py               # Click 命令入口（auth / query / count）
        ├── client.py            # tianmeng_search HTTP 客户端
        └── skills/
            └── SKILL.md         # 与顶层 SKILL.md 内容一致，便于打包随源码分发
```

## 环境变量

| 变量 | 说明 |
|------|------|
| `LOG_JD_COOKIE` | DongMonitor 登录态 cookie（必填，回退 `DONGMONITOR_COOKIE` / `DC_JD_COOKIE`） |
| `LOG_ERP` | 覆盖 cookie 中解析出的 erp（可选） |

## 许可

Internal use only.