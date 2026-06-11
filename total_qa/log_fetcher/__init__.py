"""
日志获取器 — 从 DongMonitor 获取日志作为模板查询的前置步骤

流程:
1. 用户提供: carrier_team (车队), date (日期), question (问题)
2. 系统使用 cli-anything-log 从 DongMonitor 获取日志（两阶段查询）
3. 保存日志到本地文件
4. 然后调用模板查询引擎处理问题
"""
from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional

# 加载 .env 文件（确保 LOG_JD_COOKIE 可用）
from dotenv import load_dotenv
load_dotenv()

logger = logging.getLogger(__name__)


@dataclass
class LogFetchResult:
    """日志获取结果"""
    success: bool
    log_path: Optional[str] = None
    lines_count: int = 0
    error: Optional[str] = None
    raw_output: Optional[dict] = None
    log_code: Optional[str] = None  # 提取的日志编码


class DongMonitorLogFetcher:
    """
    DongMonitor 日志获取器

    使用 cli-anything-log 工具从 DongMonitor 获取指定车队和日期的日志

    支持两阶段查询：
    1. 用关键词获取日志编码
    2. 用日志编码精确查询详细数据
    """

    # 系统和应用配置（DongMonitor 中的标识）
    DEFAULT_SYSTEM = "vrp-brain"
    DEFAULT_APP = "urban-realtime-dispatch"

    # 日志保存根目录
    LOG_ROOT = "total_qa/data/logs"

    def __init__(
        self,
        system: str = DEFAULT_SYSTEM,
        app: str = DEFAULT_APP,
        cookie: Optional[str] = None,
    ):
        """
        初始化日志获取器

        Args:
            system: DongMonitor 系统名
            app: DongMonitor 应用名
            cookie: 可选的 cookie 覆盖
        """
        self.system = system
        self.app = app
        self.cookie = cookie
        self._has_cookie = False

        # 检查 cli-anything-log 是否可用
        self._check_cli_available()

    def _check_cli_available(self) -> bool:
        """检查 cli-anything-log 命令是否可用"""
        try:
            result = subprocess.run(
                ["cli-anything-log", "auth"],
                capture_output=True,
                text=True,
                timeout=10,
            )
            # 检查是否有 cookie
            output = result.stdout + result.stderr
            has_cookie = "cookie_present" in output and "✅" in output.split("cookie_present")[1].split("\n")[0]

            if not has_cookie:
                logger.warning("cli-anything-log 未配置 Cookie，将无法从 DongMonitor 获取日志")
                logger.warning("请设置环境变量: export LOG_JD_COOKIE='...'")
                self._has_cookie = False
            else:
                self._has_cookie = True

            return True
        except FileNotFoundError:
            logger.error("cli-anything-log 命令未找到，请确保已安装")
            self._has_cookie = False
            return False
        except subprocess.TimeoutExpired:
            logger.error("cli-anything-log auth 超时")
            self._has_cookie = False
            return False

    def fetch_logs(
        self,
        carrier_team: str,
        date: str,
        keywords: Optional[list[str]] = None,
        time_start: Optional[str] = None,
        time_end: Optional[str] = None,
        max_lines: int = 500,
        use_two_phase: bool = True,
    ) -> LogFetchResult:
        """
        获取指定车队和日期的日志

        Args:
            carrier_team: 车队编码 (如 010L052)
            date: 日期 (YYYY-MM-DD)
            keywords: 搜索关键词列表（第二阶段查询时使用）
            time_start: 开始时间 (HH:MM:SS)，默认 00:00:00
            time_end: 结束时间 (HH:MM:SS)，默认 23:59:59
            max_lines: 最大获取行数
            use_two_phase: 是否使用两阶段查询

        Returns:
            LogFetchResult 包含获取结果
        """
        # 检查是否有 cookie
        if not self._has_cookie and not self.cookie:
            return LogFetchResult(
                success=False,
                error="未配置 LOG_JD_COOKIE，无法从 DongMonitor 获取日志。请设置环境变量后重试。",
            )

        # 构建时间范围
        if not time_start:
            time_start = "00:00:00"
        if not time_end:
            time_end = "23:59:59"

        start_datetime = f"{date} {time_start}"
        end_datetime = f"{date} {time_end}"

        # 两阶段查询
        if use_two_phase:
            return self._fetch_logs_two_phase(
                carrier_team, date, start_datetime, end_datetime, keywords, max_lines
            )
        else:
            return self._fetch_logs_single_phase(
                carrier_team, date, start_datetime, end_datetime, keywords, max_lines
            )

    def _fetch_logs_two_phase(
        self,
        carrier_team: str,
        date: str,
        start_datetime: str,
        end_datetime: str,
        keywords: Optional[list[str]],
        max_lines: int,
    ) -> LogFetchResult:
        """
        两阶段查询日志

        第一步：用关键词获取日志编码
        第二步：用日志编码精确查询详细数据
        """
        # 第一阶段：尝试多种关键词模式获取日志编码
        phase1_keywords = [
            f"DriverDTO.*driverName.*{carrier_team}",  # 包含完整司机信息的日志
            f"排班.*{carrier_team}",  # 排班相关日志
        ]

        all_log_codes = []
        for phase1_keyword in phase1_keywords:
            logger.info(f"第一阶段查询: {phase1_keyword}")

            cmd = [
                "cli-anything-log",
                "--json",
                "query",
                "--system", self.system,
                "--app", self.app,
                "--start", start_datetime,
                "--end", end_datetime,
                "--max-lines", str(max_lines),
                "--regex",
                "-k", phase1_keyword,
            ]

            if self.cookie:
                cmd.extend(["--cookie", self.cookie])

            result = self._run_query_command(cmd)
            if result.success:
                log_codes = self._extract_log_codes(result.raw_output)
                all_log_codes.extend(log_codes)
                logger.info(f"找到 {len(log_codes)} 个日志编码")

        # 去重，但保留顺序（优先使用 driverName 相关的编码）
        all_log_codes = list(dict.fromkeys(all_log_codes))

        if not all_log_codes:
            logger.warning("未找到日志编码，尝试单阶段查询")
            return self._fetch_logs_single_phase(
                carrier_team, date, start_datetime, end_datetime, keywords, max_lines
            )

        # 选择日志编码：优先选择来自 driverName 查询的编码
        # 第一个编码通常来自 DriverDTO.*driverName 查询
        log_code = all_log_codes[0]
        logger.info(f"使用日志编码: {log_code}，共 {len(all_log_codes)} 个")

        # 第二阶段：用日志编码精确查询
        phase2_keyword = f"{log_code}.*"
        logger.info(f"第二阶段查询: {phase2_keyword}")

        cmd = [
            "cli-anything-log",
            "--json",
            "query",
            "--system", self.system,
            "--app", self.app,
            "--start", start_datetime,
            "--end", end_datetime,
            "--max-lines", str(max_lines),
            "--regex",
            "-k", phase2_keyword,
        ]

        if self.cookie:
            cmd.extend(["--cookie", self.cookie])

        result = self._run_query_command(cmd)

        if result.success:
            result.log_code = log_code
            if result.lines_count > 0:
                log_path = self._save_logs(carrier_team, date, result.raw_output.get("hits", []))
                result.log_path = log_path

        return result

    def _fetch_logs_single_phase(
        self,
        carrier_team: str,
        date: str,
        start_datetime: str,
        end_datetime: str,
        keywords: Optional[list[str]],
        max_lines: int,
    ) -> LogFetchResult:
        """单阶段查询日志"""
        # 默认关键词为车队编码
        if not keywords:
            keywords = [carrier_team]

        # 构建命令
        cmd = [
            "cli-anything-log",
            "--json",
            "query",
            "--system", self.system,
            "--app", self.app,
            "--start", start_datetime,
            "--end", end_datetime,
            "--max-lines", str(max_lines),
        ]

        # 添加 cookie
        if self.cookie:
            cmd.extend(["--cookie", self.cookie])

        # 添加关键词
        for kw in keywords:
            if re.match(r'^[A-Z0-9]+$', kw) and len(kw) >= 6:
                cmd.extend(["-k", f"{kw}.*", "--regex"])
            else:
                cmd.extend(["-k", kw])

        result = self._run_query_command(cmd)
        if result.success and result.lines_count > 0:
            log_path = self._save_logs(carrier_team, date, result.raw_output.get("hits", []))
            result.log_path = log_path

        return result

    def _run_query_command(self, cmd: list) -> LogFetchResult:
        """执行查询命令并返回结果"""
        logger.info(f"执行命令: {' '.join(cmd)}")

        try:
            result = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=180,  # 3分钟超时
            )

            if result.returncode != 0:
                error_msg = result.stderr or result.stdout
                logger.error(f"日志获取失败: {error_msg}")
                return LogFetchResult(
                    success=False,
                    error=error_msg,
                )

            # 解析 JSON 输出
            output = json.loads(result.stdout)

            if not output.get("finished"):
                logger.warning(f"日志扫描未完成: {output.get('percentage', 0) * 100:.1f}%")

            hits = output.get("hits", [])

            return LogFetchResult(
                success=True,
                lines_count=len(hits),
                raw_output=output,
            )

        except json.JSONDecodeError as e:
            logger.error(f"JSON 解析失败: {e}")
            return LogFetchResult(
                success=False,
                error=f"JSON 解析失败: {e}",
            )
        except subprocess.TimeoutExpired:
            logger.error("日志获取超时")
            return LogFetchResult(
                success=False,
                error="日志获取超时",
            )
        except Exception as e:
            logger.error(f"日志获取异常: {e}")
            return LogFetchResult(
                success=False,
                error=str(e),
            )

    def _extract_log_codes(self, output: Optional[dict]) -> list[str]:
        """
        从查询结果中提取日志编码

        日志格式: 2026-06-02 07:00:34.806|INFO|V2|4944822.60509.17803548311962800||...
        提取 |V2| 后面的编码

        Args:
            output: 查询结果

        Returns:
            日志编码列表，按时间排序
        """
        if not output:
            return []

        hits = output.get("hits", [])
        codes_with_time = []

        # 正则匹配: |V2|编码|
        pattern = r'\|V2\|([\d.]+)\|'

        for hit in hits:
            content = hit.get("content", "")

            # 提取时间戳
            time_match = re.search(r'(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2})', content)
            timestamp = time_match.group(1) if time_match else ""

            # 提取日志编码
            code_match = re.search(pattern, content)
            if code_match:
                log_code = code_match.group(1)
                codes_with_time.append((timestamp, log_code))

        # 按时间排序（升序，最早的在前）
        codes_with_time.sort(key=lambda x: x[0])

        # 返回编码列表
        return [code for _, code in codes_with_time]

    def fetch_logs_with_context(
        self,
        carrier_team: str,
        date: str,
        question: str,
        max_lines: int = 500,
    ) -> LogFetchResult:
        """
        根据问题智能获取日志

        Args:
            carrier_team: 车队编码
            date: 日期
            question: 用户问题
            max_lines: 最大获取行数

        Returns:
            LogFetchResult 包含获取结果
        """
        keywords = self._extract_keywords(question, carrier_team)

        return self.fetch_logs(
            carrier_team=carrier_team,
            date=date,
            keywords=keywords,
            max_lines=max_lines,
        )

    def _extract_keywords(self, question: str, carrier_team: str) -> list[str]:
        """从问题中提取搜索关键词"""
        keywords = []

        # 提取司机姓名（中文）
        chinese_names = re.findall(r'[一-龥]{2,3}', question)
        keywords.extend(chinese_names)

        # 提取英文编码
        english_codes = re.findall(r'\b([a-z]+\d+)\b', question.lower())
        keywords.extend(english_codes)

        # 去重
        keywords = list(dict.fromkeys(keywords))

        logger.info(f"提取的关键词: {keywords}")
        return keywords

    def _save_logs(self, carrier_team: str, date: str, hits: list[dict]) -> str:
        """保存日志到本地文件"""
        log_dir = os.path.join(self.LOG_ROOT, carrier_team)
        os.makedirs(log_dir, exist_ok=True)

        log_path = os.path.join(log_dir, f"{date}.log")

        with open(log_path, "w", encoding="utf-8") as f:
            for hit in hits:
                content = hit.get("content", "")
                labels = hit.get("labels", {})

                ip = labels.get("ip", "")
                group = labels.get("group", "")

                timestamp_match = re.search(r'(\d{4}-\d{2}-\d{2}[\sT]\d{2}:\d{2}:\d{2})', content)
                timestamp = timestamp_match.group(1) if timestamp_match else ""

                log_line = f"[{timestamp}] [{ip}] [{group}] {content}\n"
                f.write(log_line)

        logger.info(f"日志已保存到: {log_path} ({len(hits)} 行)")
        return log_path

    def check_local_logs(self, carrier_team: str, date: str) -> Optional[str]:
        """检查本地是否已有日志文件"""
        log_path = os.path.join(self.LOG_ROOT, carrier_team, f"{date}.log")
        if os.path.exists(log_path):
            return log_path
        return None


def ensure_logs_available(
    carrier_team: str,
    date: str,
    fetcher: Optional[DongMonitorLogFetcher] = None,
    force_refresh: bool = False,
) -> tuple[bool, Optional[str]]:
    """
    确保日志可用（优先使用本地缓存，否则从 DongMonitor 获取）
    """
    if fetcher is None:
        fetcher = DongMonitorLogFetcher()

    # 检查本地是否已有
    if not force_refresh:
        local_path = fetcher.check_local_logs(carrier_team, date)
        if local_path:
            logger.info(f"使用本地日志: {local_path}")
            return True, local_path

    # 检查是否有 cookie
    if not fetcher._has_cookie:
        log_dir = os.path.join(fetcher.LOG_ROOT, carrier_team)
        if os.path.exists(log_dir):
            log_files = [f for f in os.listdir(log_dir) if f.endswith('.log')]
            if log_files:
                logger.warning(f"未配置 DongMonitor Cookie，使用本地可用日志")
                log_files.sort(reverse=True)
                local_path = os.path.join(log_dir, log_files[0])
                logger.info(f"使用本地日志: {local_path}")
                return True, local_path

        return False, None

    # 从 DongMonitor 获取
    logger.info(f"从 DongMonitor 获取日志: {carrier_team} / {date}")
    result = fetcher.fetch_logs(carrier_team, date)

    if result.success:
        return True, result.log_path
    else:
        logger.error(f"日志获取失败: {result.error}")
        return False, None
