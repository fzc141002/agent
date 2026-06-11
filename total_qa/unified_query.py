"""
统一查询入口 — 整合日志获取和模板查询

用户输入: 车队, 日期, 问题
系统流程:
  1. 从 DongMonitor 获取日志（如果本地没有）
  2. 解析并索引日志
  3. 匹配模板并执行查询
  4. 返回答案

用法:
    # 单次查询
    python -m total_qa.unified_query --carrier-team 010L052 --date 2026-05-28 --question "张士成今天排什么班？"

    # 交互模式
    python -m total_qa.unified_query --carrier-team 010L052 --date 2026-05-28 --interactive

    # 强制刷新日志
    python -m total_qa.unified_query --carrier-team 010L052 --date 2026-05-28 --question "..." --refresh-logs
"""
from __future__ import annotations

import argparse
import json
import logging
import os

from total_qa.log_fetcher import DongMonitorLogFetcher, ensure_logs_available
from total_qa.log_processor.indexer import LogIndexer
from total_qa.models.template import ThoughtTemplate
from total_qa.tools import ToolExecutor
from total_qa.llm_client import LLMClient
from total_qa.config import ProjectConfig
from total_qa.scripts.badcase_handler import BadcaseManager

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
)
logger = logging.getLogger(__name__)


class UnifiedQueryEngine:
    """
    统一查询引擎

    整合日志获取和模板查询，提供一站式查询体验
    """

    def __init__(
        self,
        carrier_team: str,
        date: str,
        use_llm: bool = False,
        force_refresh_logs: bool = False,
        system: str = "vrp-brain",
        app: str = "urban-realtime-dispatch",
        badcase_record: bool = True,
    ):
        """
        初始化统一查询引擎

        Args:
            carrier_team: 车队编码 (如 010L052)
            date: 日期 (YYYY-MM-DD)
            use_llm: 是否使用 LLM
            force_refresh_logs: 是否强制刷新日志
            system: DongMonitor 系统名
            app: DongMonitor 应用名
            badcase_record: 是否记录 badcase（默认 True，只记录不自动处理）
        """
        self.carrier_team = carrier_team
        self.date = date
        self.use_llm = use_llm
        self.force_refresh_logs = force_refresh_logs

        # 组件
        self.log_fetcher = DongMonitorLogFetcher(system=system, app=app)
        self.indexer = LogIndexer()
        self.tool_executor: ToolExecutor | None = None
        self.llm = None
        self.templates: list[ThoughtTemplate] = []

        # Badcase 记录（只记录，不自动处理）
        self.badcase_record = badcase_record
        self.badcase_manager = BadcaseManager(use_llm=False)  # 不启用 LLM 自动处理

        # 状态
        self.log_path: str | None = None
        self._initialized = False

    def initialize(self) -> bool:
        """
        初始化引擎（获取日志、加载模板等）

        Returns:
            是否初始化成功
        """
        if self._initialized:
            return True

        # 1. 确保日志可用
        success, log_path = ensure_logs_available(
            self.carrier_team,
            self.date,
            self.log_fetcher,
            self.force_refresh_logs,
        )

        if not success:
            logger.error("无法获取日志")
            return False

        self.log_path = log_path

        # 2. 加载并索引日志
        logger.info(f"加载日志: {self.log_path}")
        self.indexer.build_index(self.log_path)

        # 3. 初始化工具执行器
        self.tool_executor = ToolExecutor(self.indexer)

        # 4. 初始化 LLM（如果启用）
        if self.use_llm:
            config = ProjectConfig()
            self.llm = LLMClient(config.llm)

        # 5. 加载模板
        self._load_templates()

        self._initialized = True

        # 显示统计
        stats = self.indexer.get_stats()
        print(f"\n数据加载完成:")
        for etype, info in stats.items():
            print(f"  - {etype}: {info['total_entities']} 条")

        return True

    def _load_templates(self):
        """加载模板"""
        template_dir = "total_qa/data/templates"

        # 加载新格式模板（优先）
        v2_filepath = os.path.join(template_dir, "v2_tool_based_templates.json")
        if os.path.exists(v2_filepath):
            with open(v2_filepath, "r", encoding="utf-8") as f:
                data = json.load(f)
                for t in data:
                    self.templates.append(ThoughtTemplate.from_dict(t))

        # 加载旧格式模板（兼容）
        for filename in ["single_step_templates.json", "multi_step_templates.json"]:
            filepath = os.path.join(template_dir, filename)
            if os.path.exists(filepath):
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for t in data:
                        self.templates.append(ThoughtTemplate.from_dict(t))

        logger.info(f"加载 {len(self.templates)} 个模板")

    def query(self, question: str) -> dict:
        """
        执行查询

        Args:
            question: 用户问题

        Returns:
            查询结果
        """
        if not self._initialized:
            if not self.initialize():
                return {"error": "初始化失败"}

        # 问题改写（如果启用 LLM）
        original_question = question
        if self.llm:
            question = self._rewrite_question(question)
            logger.info(f"问题改写: '{original_question}' -> '{question}'")

        # 选择模板
        templates, variables = self._select_template(question)
        if not templates:
            # 记录 badcase（只记录，不自动处理）
            if self.badcase_record:
                self.badcase_manager.record_only(
                    question=original_question,
                    carrier_team=self.carrier_team,
                    date=self.date,
                    error="无法匹配模板"
                )
            return {
                "error": "无法匹配模板",
                "question": original_question,
                "badcase_recorded": self.badcase_record,
            }

        # 保存原始问题
        variables["_original_question"] = original_question

        # 执行模板
        all_results = []
        merged_result = {
            "success": True,
            "data": {},
            "raw_answer": None,
            "query_steps": [],
            "entities": [],
            "variables": variables,
            "tool_results": {},
            "templates": [],
            "template_ids": [],
        }

        for template in templates:
            logger.info(f"执行模板: {template.template_id}")

            if template.uses_new_format():
                result = self.tool_executor.execute_template(
                    template, variables.copy(), original_question, self.date
                )
            else:
                result = self._execute_template_legacy(template, variables)

            # 合并结果
            merged_result["templates"].append(template.template_name)
            merged_result["template_ids"].append(template.template_id)
            merged_result["query_steps"].extend(result.get("query_steps", []))
            merged_result["entities"].extend(result.get("entities", []))
            merged_result["tool_results"].update(result.get("tool_results", {}))

            if result.get("data"):
                merged_result["data"][template.template_id] = result["data"]

            if result.get("variables"):
                variables.update(result["variables"])

            all_results.append({
                "template_id": template.template_id,
                "template_name": template.template_name,
                "success": result.get("success", False),
                "data": result.get("data"),
                "raw_answer": result.get("raw_answer"),
            })

            if not result.get("success"):
                merged_result["success"] = False

        merged_result["question"] = original_question
        merged_result["all_template_results"] = all_results

        # 生成答案
        if self.llm:
            merged_result["answer"] = self._generate_answer(original_question, merged_result)
        else:
            # 没有 LLM 时，从 data 中生成简单答案
            raw_answers = [r.get("raw_answer") for r in all_results if r.get("raw_answer")]
            if raw_answers:
                merged_result["answer"] = "; ".join(str(a) for a in raw_answers)
            else:
                # 尝试从 data 中生成答案
                merged_result["answer"] = self._generate_simple_answer(merged_result)

        return merged_result

    def _rewrite_question(self, question: str) -> str:
        """使用 LLM 改写问题"""
        system_prompt = """你是一个问题标准化助手。将用户的口语化问题改写为标准查询格式。

规则：
- 保留核心意图，补充缺失的时间（默认"今天"）
- 修正错别字
- 统一表述方式
- 提取关键实体（司机编码、司机姓名、任务块ID等）
- 如果问题已经很标准，直接返回原问题
- 只返回改写后的问题，不要其他内容"""

        user_prompt = f"用户问题：{question}\n\n标准问题："

        try:
            rewritten = self.llm.chat(system_prompt, user_prompt)
            rewritten = rewritten.strip().strip('"').strip('。')
            return rewritten if rewritten else question
        except Exception as e:
            logger.error(f"问题改写失败: {e}")
            return question

    def _select_template(self, question: str) -> tuple[list | None, dict]:
        """选择模板"""
        if self.use_llm and self.llm:
            return self._select_template_by_llm(question)
        else:
            return self._select_template_by_rule(question)

    def _select_template_by_rule(self, question: str) -> tuple[list | None, dict]:
        """基于规则匹配模板"""
        import re
        variables = {}

        # 匹配批量查询：休息司机
        if "休息" in question and ("多少" in question or "有谁" in question or "哪些" in question or "列出" in question):
            variables["filter"] = "rest"
            for t in self.templates:
                if "司机排班统计" in t.template_name:
                    return [t], variables

        # 匹配批量查询：在岗司机及其上下班时间
        if ("上班" in question or "在岗" in question) and ("多少" in question or "有谁" in question or "哪些" in question or "列出" in question or "时间" in question):
            variables["filter"] = "working"
            for t in self.templates:
                if "司机排班统计" in t.template_name:
                    return [t], variables

        # 匹配批量查询：所有司机
        if "所有司机" in question or "全部司机" in question or "车队.*司机" in question:
            variables["filter"] = ""
            for t in self.templates:
                if "司机排班统计" in t.template_name:
                    return [t], variables

        # 匹配司机姓名 + 班次查询
        match = re.match(r"(.+?)(今天)?排什么班", question)
        if match:
            # 使用 driver 作为变量名（与模板 input_vars 对应）
            variables["driver"] = match.group(1)
            for t in self.templates:
                if "班次" in t.template_name:
                    return [t], variables

        # 匹配司机姓名 + 上班时间
        match = re.match(r"(.+?)(今天)?几点上班", question)
        if match:
            variables["driver"] = match.group(1)
            for t in self.templates:
                if "上班时间" in t.template_name:
                    return [t], variables

        # 匹配司机姓名 + 下班时间
        match = re.match(r"(.+?)(今天)?几点下班", question)
        if match:
            variables["driver"] = match.group(1)
            for t in self.templates:
                if "下班时间" in t.template_name:
                    return [t], variables

        # 匹配司机姓名 + 出勤状态
        match = re.match(r"(.+?)(今天)?有没有上班", question)
        if match:
            variables["driver"] = match.group(1)
            for t in self.templates:
                if "出勤" in t.template_name:
                    return [t], variables

        # 匹配司机姓名 + 是否休息
        match = re.match(r"(.+?)(今天)?是不是?休息", question)
        if match:
            variables["driver"] = match.group(1)
            for t in self.templates:
                if "休息" in t.template_name or "出勤" in t.template_name:
                    return [t], variables

        return None, variables

    def _select_template_by_llm(self, question: str) -> tuple[list | None, dict]:
        """使用 LLM 选择模板"""
        import re

        template_list = [
            {
                "template_id": t.template_id,
                "template_name": t.template_name,
                "description": t.description,
                "input_vars": t.input_vars,
            }
            for t in self.templates
        ]

        system_prompt = """你是一个问题分类助手。根据用户问题，选择最相关的模板并提取变量。

只返回 JSON，不要其他内容"""

        user_prompt = f"""用户问题: {question}

可用模板:
{json.dumps(template_list, ensure_ascii=False, indent=2)}

请返回 JSON 格式:
{{
    "template_ids": ["模板ID1"],
    "variables": {{
        "driver": "司机姓名或编码（如有）"
    }}
}}"""

        response = self.llm.chat(system_prompt, user_prompt)
        try:
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                result = json.loads(json_match.group())
                template_ids = result.get("template_ids", [])

                templates = []
                for tid in template_ids:
                    t = self._get_template_by_id(tid)
                    if t:
                        templates.append(t)

                if templates:
                    return templates, result.get("variables", {})
        except Exception as e:
            logger.error(f"LLM 响应解析失败: {e}")

        return None, {}

    def _get_template_by_id(self, template_id: str) -> ThoughtTemplate | None:
        """根据 ID 获取模板"""
        for t in self.templates:
            if t.template_id == template_id:
                return t
        return None

    def _execute_template_legacy(self, template: ThoughtTemplate, variables: dict) -> dict:
        """执行旧格式模板"""
        # 简化实现，返回基本结果
        return {
            "success": True,
            "data": None,
            "raw_answer": None,
            "query_steps": [],
            "entities": [],
        }

    def _generate_answer(self, question: str, result: dict) -> str:
        """使用 LLM 生成答案"""
        context_parts = []

        if result.get("query_steps"):
            context_parts.append("查询步骤:")
            for i, step in enumerate(result["query_steps"], 1):
                summary = step.get("summary", step.get("result", ""))
                context_parts.append(f"  {i}. {step.get('description', step.get('tool_id', ''))}: {summary}")

        for template_id, data in result.get("data", {}).items():
            context_parts.append(f"\n【{template_id} 数据】")
            if isinstance(data, dict):
                key_fields = ["driver_code", "driver_name", "group_name", "is_rest",
                              "start_time", "end_time", "schedule_date", "cross_day",
                              "driverCode", "driverName", "groupName", "scheduleDate"]
                for k in key_fields:
                    if k in data:
                        context_parts.append(f"  - {k}: {data[k]}")

        context = "\n".join(context_parts) if context_parts else "未查询到数据"

        system_prompt = """你是一个数据分析助手。根据查询结果回答用户问题。
回答要简洁明了，直接回答用户的问题。"""

        user_prompt = f"用户问题: {question}\n\n查询结果:\n{context}\n\n请回答:"

        try:
            return self.llm.chat(system_prompt, user_prompt)
        except Exception as e:
            logger.error(f"LLM 生成答案失败: {e}")
            return str(result.get("data"))

    def _generate_simple_answer(self, result: dict) -> str | None:
        """没有 LLM 时，从查询结果生成简单答案"""
        data = result.get("data", {})
        if not data:
            return None

        # 获取第一个模板的数据
        for template_id, template_data in data.items():
            if isinstance(template_data, dict):
                # 批量司机排班信息
                if "drivers" in template_data and isinstance(template_data["drivers"], list):
                    drivers = template_data["drivers"]
                    rest_count = template_data.get("rest_count", 0)
                    working_count = template_data.get("working_count", 0)

                    lines = [f"共 {len(drivers)} 名司机（休息 {rest_count} 名，在岗 {working_count} 名）"]

                    # 休息司机
                    rest_drivers = [d for d in drivers if d.get("is_rest")]
                    if rest_drivers:
                        lines.append(f"\n休息司机 ({len(rest_drivers)} 名):")
                        for d in rest_drivers:
                            lines.append(f"  - {d['driver_code']}")

                    # 在岗司机
                    working_drivers = [d for d in drivers if not d.get("is_rest")]
                    if working_drivers:
                        lines.append(f"\n在岗司机 ({len(working_drivers)} 名):")
                        for d in working_drivers:
                            time_info = ""
                            if d.get("start_time"):
                                time_info = f" {d['start_time']}"
                                if d.get("end_time"):
                                    end = f"次日{d['end_time']}" if d.get("cross_day") else d['end_time']
                                    time_info += f" - {end}"
                            lines.append(f"  - {d['driver_code']}: {d.get('group_name', '未知')}{time_info}")

                    return "\n".join(lines)

                # 单个司机排班信息
                if "group_name" in template_data:
                    parts = [f"排班: {template_data['group_name']}"]
                    if template_data.get("start_time"):
                        parts.append(f"上班时间: {template_data['start_time']}")
                    if template_data.get("end_time"):
                        cross_day = template_data.get("cross_day", False)
                        end_time = f"次日{template_data['end_time']}" if cross_day else template_data['end_time']
                        parts.append(f"下班时间: {end_time}")
                    return "，".join(parts)

                # 司机信息
                if "driverCode" in template_data or "driver_code" in template_data:
                    driver_name = template_data.get("driverName") or template_data.get("driver_name")
                    driver_code = template_data.get("driverCode") or template_data.get("driver_code")
                    if driver_name and driver_code:
                        return f"{driver_name} ({driver_code})"
                    elif driver_code:
                        return driver_code

                # 其他信息
                if template_data:
                    return str(template_data)

        return None


def run_single_query(engine: UnifiedQueryEngine, question: str) -> None:
    """执行单次查询"""
    print(f"\n{'='*60}")
    print(f"车队: {engine.carrier_team}  日期: {engine.date}")
    print(f"问题: {question}")
    print(f"{'='*60}\n")

    result = engine.query(question)

    if result.get("error"):
        if result.get("badcase_recorded"):
            print(f"错误: {result['error']}")
            print(f"问题已记录到 badcase，后续可通过 log_query 手动处理")
        else:
            print(f"错误: {result['error']}")
        return

    print(f"匹配模板: {result.get('templates', [])}")
    print(f"\n答案: {result.get('answer', '无结果')}")

    if result.get("query_steps"):
        print(f"\n查询步骤:")
        for i, step in enumerate(result["query_steps"], 1):
            print(f"  {i}. {step.get('description', step.get('tool_id', ''))}")


def run_interactive(engine: UnifiedQueryEngine) -> None:
    """交互模式"""
    print(f"\n=== 统一查询 (交互模式) ===")
    print(f"车队: {engine.carrier_team}  日期: {engine.date}")
    print("输入问题，输入 q 退出\n")

    while True:
        try:
            question = input("问题> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n退出。")
            break

        if not question or question.lower() in ("q", "quit", "exit"):
            print("退出。")
            break

        run_single_query(engine, question)
        print()


def main():
    parser = argparse.ArgumentParser(description="统一查询入口")
    parser.add_argument(
        "--carrier-team", "-t", type=str, required=True,
        help="车队编码 (如 010L052)"
    )
    parser.add_argument(
        "--date", "-d", type=str, required=True,
        help="日期 YYYY-MM-DD"
    )
    parser.add_argument(
        "--question", "-q", type=str, default=None,
        help="查询问题"
    )
    parser.add_argument(
        "--interactive", "-i", action="store_true",
        help="交互模式"
    )
    parser.add_argument(
        "--use-llm", action="store_true",
        help="使用 LLM 进行模板选择"
    )
    parser.add_argument(
        "--refresh-logs", action="store_true",
        help="强制刷新日志（从 DongMonitor 重新获取）"
    )
    parser.add_argument(
        "--system", type=str, default="vrp-brain",
        help="DongMonitor 系统名"
    )
    parser.add_argument(
        "--app", type=str, default="urban-realtime-dispatch",
        help="DongMonitor 应用名"
    )
    parser.add_argument(
        "--verbose", "-v", action="store_true",
        help="详细日志"
    )
    parser.add_argument(
        "--no-badcase-record", action="store_true",
        help="禁用 badcase 记录"
    )
    args = parser.parse_args()

    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    engine = UnifiedQueryEngine(
        args.carrier_team,
        args.date,
        use_llm=args.use_llm,
        force_refresh_logs=args.refresh_logs,
        system=args.system,
        app=args.app,
        badcase_record=not args.no_badcase_record,
    )

    if args.interactive:
        run_interactive(engine)
    elif args.question:
        run_single_query(engine, args.question)
    else:
        print("请提供 --question 或使用 --interactive 模式")
        print(f"示例: python -m total_qa.unified_query -t 010L052 -d 2026-05-28 -q '张士成今天排什么班？'")
        print(f"      python -m total_qa.unified_query -t 010L052 -d 2026-05-28 -i")


if __name__ == "__main__":
    main()
