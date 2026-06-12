"""DongMonitor 日志检索客户端 (tianmeng_search)
独立 skill - 仅读 $LOG_JD_COOKIE，与 dc/xingyun 完全解耦。
"""
import json
import os
import time
import urllib.parse

import requests


class LogClient:
    """DongMonitor logbook (tianmeng_search) 客户端

    Cookie 来源：
        $LOG_JD_COOKIE   (主)
        $DONGMONITOR_COOKIE / $DC_JD_COOKIE  (兼容回退，可选)
    ERP 来源：
        参数 explicit > $LOG_ERP > $DC_ERP > cookie 中的 logbook_u > $USER
    """

    LOGBOOK_URL = "https://dongmonitor.jd.com/api/tianweiApi/tianmeng_search/v1/log/grep"
    LOGBOOK_SESSION_NEW_URL = (
        "https://dongmonitor.jd.com/api/tianweiApi/tianmeng_search/v1/log/session/new"
    )
    LOGBOOK_PROXY_OPTS = (
        '{"target":"http://tianwei-gateway.jd.local/",'
        '"pathRewrite":{"^/api/tianweiApi":""}}'
    )

    # 服务端 maxLines 上限（500 通过、1000 报 400 "参数不合法"）
    MAX_LINES_LIMIT = 500

    def __init__(self, cookie=None):
        self.session = requests.Session()
        self._cookie_override = cookie

    # ---------------- cookie / erp ----------------
    def _get_cookie(self):
        if self._cookie_override:
            return self._cookie_override
        for env_key in ("LOG_JD_COOKIE", "DONGMONITOR_COOKIE", "DC_JD_COOKIE"):
            val = os.environ.get(env_key)
            if val:
                return val
        return ""

    def _resolve_erp(self, explicit=None):
        if explicit:
            return explicit
        for env_key in ("LOG_ERP", "DC_ERP"):
            val = os.environ.get(env_key)
            if val:
                return val
        cookie = self._get_cookie()
        if cookie:
            for kv in cookie.split(";"):
                kv = kv.strip()
                if kv.startswith("logbook_u="):
                    val = kv.split("=", 1)[1].strip()
                    if val:
                        try:
                            return urllib.parse.unquote(val)
                        except Exception:
                            return val
        return os.environ.get("USER", "")

    def _logbook_headers(self, erp):
        return {
            "Content-Type": "application/json;charset=UTF-8",
            "Accept": "application/json, text/plain, */*",
            "Origin": "https://dongmonitor.jd.com",
            "Referer": "https://dongmonitor.jd.com/logbook/query/history",
            "pin": erp,
            "tenant": "JDD",
            "token": "token-origin",
            "x-proxy-opts": self.LOGBOOK_PROXY_OPTS,
            "Cookie": self._get_cookie(),
        }

    # ---------------- core APIs ----------------
    def _build_body(self, system_name, app_name, keyword, *, regex, groups, ips, paths,
                    start_ts, end_ts, timeout_ms, max_lines, excluded_words, erp_val,
                    show_plain, scroll, stop_on_found, session_id=None):
        if max_lines > self.MAX_LINES_LIMIT:
            max_lines = self.MAX_LINES_LIMIT
        body = {
            "systemName": system_name,
            "appName": app_name,
            "keyword": keyword,
            "regex": bool(regex),
            "groups": list(groups or []),
            "ips": list(ips or []),
            "paths": list(paths or []),
            "startTimestamp": int(start_ts),
            "endTimestamp": int(end_ts),
            "timeout": int(timeout_ms),
            "maxLines": int(max_lines),
            "excludedWords": list(excluded_words or []),
            "erp": erp_val,
            "showPlain": bool(show_plain),
            "scroll": bool(scroll),
            "stopOnFound": bool(stop_on_found),
        }
        if session_id:
            body["sessionId"] = session_id
        return body

    def create_session(self, system_name, app_name, keyword, *,
                       regex=False, groups=None, ips=None, paths=None,
                       start_ts=None, end_ts=None, timeout_ms=20000,
                       max_lines=100, excluded_words=None, erp=None,
                       show_plain=False, scroll=True, stop_on_found=True):
        """调用 /log/session/new 让服务端创建 session 并返回 sessionId。
        重要：服务端 sessionId 是 stateful 的，必须由该接口创建，client 自造无效。
        """
        now_ms = int(time.time() * 1000)
        if end_ts is None:
            end_ts = now_ms
        if start_ts is None:
            start_ts = end_ts - 30 * 60 * 1000

        erp_val = self._resolve_erp(erp)
        body = self._build_body(
            system_name, app_name, keyword,
            regex=regex, groups=groups, ips=ips, paths=paths,
            start_ts=start_ts, end_ts=end_ts, timeout_ms=timeout_ms,
            max_lines=max_lines, excluded_words=excluded_words, erp_val=erp_val,
            show_plain=show_plain, scroll=scroll, stop_on_found=stop_on_found,
        )
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        resp = self.session.post(
            self.LOGBOOK_SESSION_NEW_URL,
            data=data,
            headers=self._logbook_headers(erp_val),
            timeout=30,
        )
        resp.raise_for_status()
        payload = resp.json()
        sid = None
        d = payload.get("data") if isinstance(payload, dict) else None
        if isinstance(d, dict):
            sid = d.get("sessionId") or d.get("id")
        elif isinstance(d, str):
            sid = d
        if not sid and isinstance(payload, dict):
            sid = payload.get("sessionId")
        if not sid:
            raise RuntimeError(f"创建 logbook session 失败，响应: {payload}")
        return sid, body, payload

    def query_once(self, system_name, app_name, keyword, *,
                   session_id, regex=False, groups=None, ips=None, paths=None,
                   start_ts=None, end_ts=None, timeout_ms=20000,
                   max_lines=100, excluded_words=None, erp=None,
                   show_plain=False, scroll=True, stop_on_found=True):
        """单次调用 /log/grep。session_id 必须由 create_session 返回。"""
        if not session_id:
            raise ValueError("query_once 必须传入 session_id，请先调用 create_session")
        now_ms = int(time.time() * 1000)
        if end_ts is None:
            end_ts = now_ms
        if start_ts is None:
            start_ts = end_ts - 30 * 60 * 1000

        erp_val = self._resolve_erp(erp)
        body = self._build_body(
            system_name, app_name, keyword,
            regex=regex, groups=groups, ips=ips, paths=paths,
            start_ts=start_ts, end_ts=end_ts, timeout_ms=timeout_ms,
            max_lines=max_lines, excluded_words=excluded_words, erp_val=erp_val,
            show_plain=show_plain, scroll=scroll, stop_on_found=stop_on_found,
            session_id=session_id,
        )
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        resp = self.session.post(
            self.LOGBOOK_URL,
            data=data,
            headers=self._logbook_headers(erp_val),
            timeout=60,
        )
        resp.raise_for_status()
        return resp.json(), session_id

    def query(self, system_name, app_name, keyword, *,
              max_polls=20, poll_interval=0.6, progress_cb=None, **kwargs):
        """流式扫描 + 自动轮询。先调 /log/session/new 创建 sessionId，再轮询 /log/grep。

        返回扁平化结构:
          {sessionId, percentage, finished, scannedLines, totalLines, hits:[{labels,line_num,content}]}
        """
        session_id = kwargs.pop("session_id", None)
        if not session_id:
            session_id, _, _ = self.create_session(
                system_name, app_name, keyword, **kwargs,
            )
        seen = set()
        hits = []
        last = None
        for i in range(max_polls):
            payload, _ = self.query_once(
                system_name, app_name, keyword,
                session_id=session_id, **kwargs,
            )
            data = (payload or {}).get("data") or {}
            last = data
            for grp in data.get("results") or []:
                labels = grp.get("labels") or {}
                for line in grp.get("logs") or []:
                    key = (
                       labels.get("ip"), labels.get("logicFile"),
                        line.get("lineNum"), line.get("content"),
                    )
                    if key in seen:
                        continue
                    seen.add(key)
                    hits.append({
                        "labels": labels,
                        "line_num": line.get("lineNum"),
                        "content": line.get("content"),
                    })
            if progress_cb:
                progress_cb({
                    "round": i + 1,
                    "percentage": data.get("percentage"),
                    "scanned": data.get("scannedLines"),
                    "total": data.get("totalLines"),
                    "hits": len(hits),
                    "finished": bool(data.get("finished")),
                })
            if data.get("finished"):
                break
            time.sleep(poll_interval)

        return {
            "sessionId": session_id,
            "percentage": (last or {}).get("percentage"),
            "finished": bool((last or {}).get("finished")),
            "scannedLines": (last or {}).get("scannedLines"),
            "totalLines": (last or {}).get("totalLines"),
            "hits": hits,
        }