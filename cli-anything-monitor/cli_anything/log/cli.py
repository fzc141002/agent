"""DongMonitor 日志检索 CLI

使用：
    cli-anything-log query --system vrp-brain --app urban-realtime-dispatch -k "ERROR"
    cli-anything-log count --system vrp-brain --app urban-realtime-dispatch -k "timeout"
    cli-anything-log auth                 # 检查 cookie/erp 是否就绪
"""
import json
import os
import sys
from datetime import datetime

import click

from cli_anything.log.client import LogClient


# ---------------- helpers ----------------
def _parse_ts(value, default_offset_min=None, *, end=False):
    """解析时间参数，返回毫秒时间戳。
    - None / 空 -> 现在 (end=True) 或 现在 - default_offset_min 分钟 (end=False)
    - 整数(秒/毫秒) -> 直接用
    - YYYY-MM-DD HH:MM:SS / YYYY-MM-DDTHH:MM:SS / YYYY-MM-DD
    """
    import time as _t
    if value in (None, ""):
        now_ms = int(_t.time() * 1000)
        if end:
            return now_ms
        if default_offset_min:
            return now_ms - default_offset_min * 60 * 1000
        return now_ms
    s = str(value).strip()
    if s.lstrip("-").isdigit():
        n = int(s)
        return n * 1000 if n < 10**12 else n
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%dT%H:%M:%S", "%Y-%m-%d"):
        try:
            return int(datetime.strptime(s, fmt).timestamp() * 1000)
        except ValueError:
            continue
    raise click.BadParameter(f"无法解析时间: {value}")


class State:
    def __init__(self):
        self.json_output = False
        self.client = None


pass_state = click.make_pass_decorator(State, ensure=True)


# ---------------- root ----------------
@click.group(invoke_without_command=True)
@click.option("--json", "json_output", is_flag=True, help="JSON 格式输出")
@click.option("--cookie", default=None, help="覆盖 $LOG_JD_COOKIE")
@click.pass_context
def cli(ctx, json_output, cookie):
    """DongMonitor 日志检索 CLI（独立 skill）

    Cookie：默认读 $LOG_JD_COOKIE（兼容回退 $DONGMONITOR_COOKIE / $DC_JD_COOKIE）。
    ERP：$LOG_ERP > $DC_ERP > cookie 中的 logbook_u > $USER。
    """
    ctx.ensure_object(State)
    ctx.obj.json_output = json_output
    ctx.obj.client = LogClient(cookie=cookie)

    if ctx.invoked_subcommand is None:
        click.echo(cli.get_help(ctx))


# ---------------- auth ----------------
@cli.command("auth")
@pass_state
def auth(state):
    """检查 cookie / erp 是否就绪"""
    client = state.client
    cookie = client._get_cookie()
    erp = client._resolve_erp()
    has_logbook_u = "logbook_u=" in (cookie or "")

    info = {
        "cookie_present": bool(cookie),
        "cookie_length": len(cookie) if cookie else 0,
        "cookie_source": (
            "LOG_JD_COOKIE" if os.environ.get("LOG_JD_COOKIE")
            else "DONGMONITOR_COOKIE" if os.environ.get("DONGMONITOR_COOKIE")
            else "DC_JD_COOKIE" if os.environ.get("DC_JD_COOKIE")
            else "(none)"
        ),
        "logbook_u_in_cookie": has_logbook_u,
        "erp": erp,
    }
    if state.json_output:
        click.echo(json.dumps(info, ensure_ascii=False, indent=2))
        return
    from rich.console import Console
    from rich.table import Table
    console = Console()
    t = Table(title="日志 CLI 认证状态", show_header=False)
    t.add_column("项", style="cyan")
    t.add_column("值")
    for k, v in info.items():
        mark = "✅" if v else "❌"
        t.add_row(k, f"{mark} {v}")
    console.print(t)
    if not info["cookie_present"]:
        console.print(
            "[yellow]提示：未检测到 Cookie。请 `export LOG_JD_COOKIE='...'` "
            "或 `export DC_JD_COOKIE='...'` 后重试。[/yellow]"
        )


# ---------------- query ----------------
@cli.command("query")
@click.option("--system", "system_name", required=True, help="系统名 (systemName)")
@click.option("--app", "app_name", required=True, help="应用名 (appName)")
@click.option("-k", "--keyword", required=True, help="搜索关键字（空字符串='')，可中文")
@click.option("--regex/--no-regex", default=False, help="是否正则匹配")
@click.option("-g", "--group", "groups", multiple=True, help="分组过滤，可多次")
@click.option("--ip", "ips", multiple=True, help="IP 过滤，可多次")
@click.option("-p", "--path", "paths", multiple=True, help="日志路径过滤，可多次")
@click.option("--start", "start_ts", default=None, help="起始时间 (毫秒/秒/YYYY-MM-DD HH:MM:SS)")
@click.option("--end", "end_ts", default=None, help="结束时间 (默认现在)")
@click.option("--minutes", default=30, type=int, show_default=True, help="若未给 --start 则取最近 N 分钟")
@click.option("--max-lines", default=100, show_default=True, help="单轮最大返回行数（服务端上限 500）")
@click.option("--exclude", "excluded_words", multiple=True, help="排除关键字，可多次")
@click.option("--erp", default=None, help="ERP 账号 (默认从 cookie/$LOG_ERP/$USER 解析)")
@click.option("--show-plain/--no-show-plain", default=False, help="是否返回明文")
@click.option("--scroll/--no-scroll", default=True, help="是否流式滚动")
@click.option("--stop-on-found/--no-stop-on-found", default=True, help="找到即停")
@click.option("--max-polls", default=20, show_default=True, help="最大轮询次数")
@click.option("--poll-interval", default=0.6, show_default=True, help="轮询间隔(秒)")
@click.option("--limit", default=50, show_default=True, help="rich 模式最多展示行数")
@pass_state
def query(state, system_name, app_name, keyword, regex, groups, ips, paths,
          start_ts, end_ts, minutes, max_lines, excluded_words, erp,
          show_plain, scroll, stop_on_found, max_polls, poll_interval, limit):
    """搜索日志（自动创建 sessionId 并轮询拉结果）"""
    start_ms = _parse_ts(start_ts, default_offset_min=minutes, end=False)
    end_ms = _parse_ts(end_ts, end=True)

    progress_lines = []

    def _on_progress(info):
        progress_lines.append(info)

    result = state.client.query(
        system_name, app_name, keyword,
        regex=regex,
        groups=list(groups),
        ips=list(ips),
        paths=list(paths),
        start_ts=start_ms,
        end_ts=end_ms,
        max_lines=max_lines,
        excluded_words=list(excluded_words),
        erp=erp,
        show_plain=show_plain,
        scroll=scroll,
        stop_on_found=stop_on_found,
        max_polls=max_polls,
        poll_interval=poll_interval,
        progress_cb=_on_progress,
    )

    if state.json_output:
        click.echo(json.dumps(result, ensure_ascii=False, indent=2))
        return

    from rich.console import Console
    from rich.table import Table
    from rich.panel import Panel

    console = Console()
    hits = result.get("hits") or []
    summary = (
        f"系统={system_name} 应用={app_name} 关键字={keyword!r} "
        f"区间={datetime.fromtimestamp(start_ms/1000):%Y-%m-%d %H:%M:%S} ~ "
        f"{datetime.fromtimestamp(end_ms/1000):%H:%M:%S}\n"
        f"finished={result.get('finished')} percentage={result.get('percentage')} "
        f"scanned={result.get('scannedLines')} total={result.get('totalLines')} "
        f"hits={len(hits)}"
    )
    console.print(Panel(summary, title="日志检索", expand=False))

    if not hits:
        console.print("[yellow]未命中任何日志[/yellow]")
        return

    table = Table(show_lines=False, header_style="bold cyan")
    table.add_column("IP/分组", style="cyan", no_wrap=False)
    table.add_column("文件", style="green", no_wrap=False)
    table.add_column("行", style="yellow", justify="right")
    table.add_column("内容", style="white", overflow="fold")

    for h in hits[:limit]:
        labels = h.get("labels") or {}
        ip = labels.get("ip", "")
        grp = labels.get("group", "")
        logic_file = labels.get("logicFile") or labels.get("file") or ""
        line_num = h.get("line_num", "")
        content = (h.get("content") or "").rstrip()
        if len(content) > 400:
            content = content[:400] + " …"
        table.add_row(f"{ip}\n[dim]{grp}[/dim]", logic_file, str(line_num), content)

    console.print(table)
    if len(hits) > limit:
        console.print(f"[dim]显示前 {limit} 行，共 {len(hits)} 行命中[/dim]")


# ---------------- count ----------------
@cli.command("count")
@click.option("--system", "system_name", required=True)
@click.option("--app", "app_name", required=True)
@click.option("-k", "--keyword", required=True)
@click.option("--regex/--no-regex", default=False)
@click.option("--minutes", default=30, type=int, show_default=True)
@click.option("--max-lines", default=500, show_default=True,
              help="单次最大返回行数（服务端上限 500）")
@click.option("--max-polls", default=30, show_default=True)
@click.option("--erp", default=None)
@pass_state
def count(state, system_name, app_name, keyword, regex,
          minutes, max_lines, max_polls, erp):
    """只统计命中行数"""
    end_ms = int(datetime.now().timestamp() * 1000)
    start_ms = end_ms - minutes * 60 * 1000

    result = state.client.query(
        system_name, app_name, keyword,
        regex=regex,
        start_ts=start_ms,
        end_ts=end_ms,
        max_lines=max_lines,
        stop_on_found=False,
        max_polls=max_polls,
        erp=erp,
    )
    out = {
        "hits": len(result.get("hits") or []),
        "finished": result.get("finished"),
        "percentage": result.get("percentage"),
        "scannedLines": result.get("scannedLines"),
        "totalLines": result.get("totalLines"),
    }
    if state.json_output:
        click.echo(json.dumps(out, ensure_ascii=False, indent=2))
    else:
        click.echo(
            f"keyword={keyword!r} hits={out['hits']} "
            f"scanned={out['scannedLines']}/{out['totalLines']} "
            f"finished={out['finished']} percentage={out['percentage']}"
        )


if __name__ == "__main__":
    cli()