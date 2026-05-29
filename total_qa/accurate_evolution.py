"""
准确的模板进化器 - 真正使用日志查询工具

核心改进：
1. 使用 LogIndexer.query() 和 LogIndexer.search() 进行真实查询
2. 正确分析司机的任务状态（区分"没有任务"和"任务被过滤"）
3. 基于查询结果生成准确的问题和答案
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from total_qa.config import ProjectConfig
from total_qa.llm_client import LLMClient
from total_qa.models.template import ThoughtTemplate
from total_qa.question_generator import GeneratedQuestion
from total_qa.log_processor.indexer import LogIndexer

logger = logging.getLogger(__name__)


@dataclass
class DriverTaskStatus:
    """司机任务状态（真实分析结果）"""
    code: str
    name: str = ""
    is_scheduled: bool = False  # 是否有排班
    schedule_date: str = ""
    work_time_start: str = ""
    work_time_end: str = ""
    vehicle: str = ""

    # 任务相关
    has_task_chains: bool = False  # 是否有任务链
    task_chain_ids: list[str] = field(default_factory=list)
    assigned_tasks: list[str] = field(default_factory=list)  # 最终分配的任务

    # 过滤原因
    filtered_reasons: list[str] = field(default_factory=list)  # 任务被过滤的原因

    # 异常
    has_route_issue: bool = False  # 方案缺少线路编码

    @property
    def has_final_tasks(self) -> bool:
        """是否最终有任务分配"""
        return len(self.assigned_tasks) > 0

    @property
    def status_summary(self) -> str:
        """状态摘要"""
        if not self.is_scheduled:
            return "无排班"
        if not self.has_task_chains:
            return "有排班但无任务链"
        if self.filtered_reasons and not self.has_final_tasks:
            return f"任务被过滤: {', '.join(self.filtered_reasons[:2])}"
        if self.has_final_tasks:
            return f"已分配 {len(self.assigned_tasks)} 个任务"
        return "状态未知"


@dataclass
class AccurateEvolutionResult:
    """准确进化结果"""
    run_id: str
    questions: list[GeneratedQuestion] = field(default_factory=list)
    driver_statuses: dict[str, DriverTaskStatus] = field(default_factory=dict)
    steps_chains: list[dict] = field(default_factory=list)
    templates: list[ThoughtTemplate] = field(default_factory=list)
    statistics: dict = field(default_factory=dict)


class AccurateTemplateEvolution:
    """
    准确的模板进化器

    使用 LogIndexer 进行真实查询，准确分析司机状态
    """

    def __init__(
        self,
        llm: LLMClient | None = None,
        config: ProjectConfig | None = None,
    ):
        self.llm = llm or LLMClient()
        self.config = config or ProjectConfig()
        self.log_indexer: LogIndexer | None = None
        self.raw_log_content: str = ""
        self.driver_statuses: dict[str, DriverTaskStatus] = {}  # 添加初始化
        self.evolution_dir = os.path.join(
            os.path.dirname(__file__), "data", "accurate_evolution"
        )
        os.makedirs(self.evolution_dir, exist_ok=True)

    def load_log(self, log_path: str) -> None:
        """加载日志并构建索引"""
        logger.info(f"加载日志: {log_path}")

        # 使用 LogIndexer 构建索引
        self.log_indexer = LogIndexer()
        self.log_indexer.build_index(log_path)

        # 同时保留原始内容用于正则搜索
        with open(log_path, "r", encoding="utf-8") as f:
            self.raw_log_content = f.read()

        logger.info(f"索引构建完成: {self.log_indexer.get_stats()}")

    def analyze_driver_status(self, driver_code: str) -> DriverTaskStatus:
        """
        使用真实查询分析司机状态

        这是核心方法，通过 LogIndexer 查询准确分析
        """
        status = DriverTaskStatus(code=driver_code)

        if not self.log_indexer:
            return status

        # 1. 查询司机排班信息
        driver_entities = self.log_indexer.query(
            entity_type="driver",
            entity_id=driver_code,
        )

        if driver_entities:
            status.is_scheduled = True
            for entity in driver_entities:
                fields = entity.get("fields", {})
                status.name = fields.get("driverName", status.name)
                status.schedule_date = fields.get("scheduleDate", status.schedule_date)
                # 解析车辆
                vehicles = fields.get("vehicleNumberList", "")
                if vehicles and vehicles != "null":
                    status.vehicle = vehicles

        # 2. 在原始日志中搜索任务分配信息
        # 查找 "分配到的任务块ID列表"
        assign_pattern = re.compile(
            rf"司机 {re.escape(driver_code)} 分配到的任务块ID列表: \[([^\]]+)\]"
        )
        assign_match = assign_pattern.search(self.raw_log_content)
        if assign_match:
            status.assigned_tasks = [t.strip() for t in assign_match.group(1).split(",")]

        # 3. 查找任务链（可能被过滤）
        chain_pattern = re.compile(
            rf"司机 {re.escape(driver_code)} 任务链 ([a-f0-9-]+) ([^\n]+)"
        )
        for match in chain_pattern.finditer(self.raw_log_content):
            status.has_task_chains = True
            chain_id = match.group(1)
            status.task_chain_ids.append(chain_id)

            # 检查过滤原因
            reason_text = match.group(2)
            if "不符合" in reason_text or "过滤" in reason_text:
                # 提取具体原因
                if "时间范围不符合" in reason_text:
                    status.filtered_reasons.append("时间范围不符合")
                elif "车辆要求" in reason_text:
                    status.filtered_reasons.append("不符合车辆要求")

        # 4. 检查方案问题
        route_issue_pattern = re.compile(
            rf"司机 {re.escape(driver_code)} 的方案缺少线路编码"
        )
        if route_issue_pattern.search(self.raw_log_content):
            status.has_route_issue = True

        return status

    def generate_questions_from_analysis(
        self,
        driver_codes: list[str] | None = None,
    ) -> list[GeneratedQuestion]:
        """
        基于真实分析生成问题

        Args:
            driver_codes: 要分析的司机列表，None 则分析所有
        """
        if not self.log_indexer:
            return []

        # 获取所有司机
        if driver_codes is None:
            driver_entities = self.log_indexer.query(entity_type="driver")
            driver_codes = list(set(
                e.get("entity_id") for e in driver_entities if e.get("entity_id")
            ))

        questions = []

        for code in driver_codes:
            # 分析司机状态
            status = self.analyze_driver_status(code)
            self.driver_statuses[code] = status

            # 根据真实状态生成问题
            q = self._generate_question_for_status(status)
            if q:
                questions.append(q)

        return questions

    def _generate_question_for_status(self, status: DriverTaskStatus) -> GeneratedQuestion | None:
        """根据真实状态生成问题"""
        code = status.code

        # 情况1：无排班
        if not status.is_scheduled:
            return GeneratedQuestion(
                question=f"为什么 {code} 没有排班？",
                category="排班问题",
                entities={"driver": code, "driver_name": status.name},
                answer_hint=f"该司机在排班系统中没有记录",
                priority=5,
            )

        # 情况2：有排班但没有任务链
        if not status.has_task_chains and not status.has_final_tasks:
            return GeneratedQuestion(
                question=f"为什么没有给 {code} 分配任务？",
                category="任务分配",
                entities={"driver": code, "driver_name": status.name, "vehicle": status.vehicle},
                answer_hint=f"司机有排班但没有任务链，可能原因：无匹配任务、技能不匹配、无绑定车辆",
                priority=5,
            )

        # 情况3：有任务链但被过滤（关键修正！）
        if status.has_task_chains and not status.has_final_tasks:
            reasons = "、".join(status.filtered_reasons[:2]) if status.filtered_reasons else "未知原因"
            return GeneratedQuestion(
                question=f"为什么 {code} 的任务链被过滤掉了？",
                category="任务过滤",
                entities={"driver": code, "driver_name": status.name, "reasons": reasons},
                answer_hint=f"司机有 {len(status.task_chain_ids)} 个任务链，但被过滤，原因：{reasons}",
                priority=5,
            )

        # 情况4：已分配任务（可以问分配逻辑）
        if status.has_final_tasks:
            return GeneratedQuestion(
                question=f"为什么给 {code} 分配了 {len(status.assigned_tasks)} 个任务？",
                category="任务分配",
                entities={"driver": code, "task_count": len(status.assigned_tasks)},
                answer_hint=f"司机正常分配了任务",
                priority=3,
            )

        return None

    def evolve(
        self,
        log_path: str,
        driver_codes: list[str] | None = None,
    ) -> AccurateEvolutionResult:
        """执行准确的模板进化"""
        # 加载日志
        self.load_log(log_path)

        # 创建运行目录
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(self.evolution_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)

        result = AccurateEvolutionResult(run_id=run_id)

        logger.info(f"开始准确进化: {run_id}")

        # 1. 分析司机状态并生成问题
        logger.info("Step 1: 分析司机状态并生成问题...")
        questions = self.generate_questions_from_analysis(driver_codes)
        result.questions = questions
        result.driver_statuses = self.driver_statuses

        self._save_json(run_dir, "00_questions.json", {
            "questions": [q.to_dict() for q in questions],
            "driver_statuses": {k: {
                "code": v.code,
                "name": v.name,
                "is_scheduled": v.is_scheduled,
                "has_task_chains": v.has_task_chains,
                "has_final_tasks": v.has_final_tasks,
                "assigned_tasks": v.assigned_tasks,
                "filtered_reasons": v.filtered_reasons,
                "status_summary": v.status_summary,
            } for k, v in self.driver_statuses.items()},
        })

        # 2. 使用 LogIndexer 进行真实查询，推导步骤链
        logger.info("Step 2: 使用真实查询推导步骤链...")
        steps_chains = self._derive_steps_with_real_queries(questions)
        result.steps_chains = steps_chains
        self._save_json(run_dir, "01_steps_chains.json", {"chains": steps_chains})

        # 3. 生成模板
        logger.info("Step 3: 生成模板...")
        templates = self._generate_templates(questions, steps_chains)
        result.templates = templates
        self._save_templates(run_dir, "02_templates.json", templates)

        # 4. 统计
        result.statistics = {
            "total_drivers": len(self.driver_statuses),
            "total_questions": len(questions),
            "status_distribution": self._get_status_distribution(),
        }
        self._save_json(run_dir, "03_statistics.json", result.statistics)

        logger.info(f"进化完成: {run_id}")
        return result

    def _derive_steps_with_real_queries(
        self,
        questions: list[GeneratedQuestion],
    ) -> list[dict]:
        """使用真实查询推导步骤链"""
        chains = []

        for q in questions:
            driver = q.entities.get("driver", "")

            # 使用 LogIndexer 查询
            query_results = []
            if driver and self.log_indexer:
                # 查询司机信息
                driver_info = self.log_indexer.query(
                    entity_type="driver",
                    entity_id=driver,
                )
                if driver_info:
                    query_results.append({
                        "source": "driver表",
                        "result": f"找到司机 {driver} 的排班信息",
                    })

                # 搜索任务相关
                task_info = self.log_indexer.search(driver, entity_type="task")
                if task_info:
                    query_results.append({
                        "source": "task表",
                        "result": f"找到 {len(task_info)} 条任务记录",
                    })

            # 构建步骤链
            chain = {
                "question": q.question,
                "query_results": query_results,
                "steps": self._build_steps_from_query(q, query_results),
            }
            chains.append(chain)

        return chains

    def _build_steps_from_query(
        self,
        question: GeneratedQuestion,
        query_results: list[dict],
    ) -> list[dict]:
        """根据查询结果构建步骤"""
        steps = []
        driver = question.entities.get("driver", "")

        # Step 1: 查询司机排班
        steps.append({
            "sub_query": f"查询司机 {driver} 的排班信息",
            "target_source": "driver_schedule",
            "action": "query",
            "result": "找到" if any(r["source"] == "driver表" for r in query_results) else "未找到",
        })

        # Step 2: 查询任务分配
        steps.append({
            "sub_query": f"查询司机 {driver} 的任务链",
            "target_source": "task_assignment",
            "action": "query",
            "result": "找到" if any(r["source"] == "task表" for r in query_results) else "未找到",
        })

        # Step 3: 分析结果
        steps.append({
            "sub_query": "分析任务分配/过滤原因",
            "target_source": "dispatch_log",
            "action": "analyze",
            "result": question.answer_hint,
        })

        return steps

    def _generate_templates(
        self,
        questions: list[GeneratedQuestion],
        steps_chains: list[dict],
    ) -> list[ThoughtTemplate]:
        """生成模板"""
        templates = []

        for i, q in enumerate(questions):
            chain = steps_chains[i] if i < len(steps_chains) else {}
            steps = chain.get("steps", [])

            if not steps:
                continue

            # 构建模板
            template = ThoughtTemplate(
                template_name=f"{q.category}分析模板",
                description=f"用于分析: {q.question[:30]}",
                target_source=steps[0].get("target_source", "") if steps else "",
                reason_flow=[s.get("sub_query", "") for s in steps],
                input_vars=["driver_code"],
                output_var="analysis_result",
                example={
                    "example_problem": q.question,
                    "solution_steps": "\n".join([s.get("sub_query", "") for s in steps]),
                    "final_answer": q.answer_hint,
                },
                hit_count=len(chain.get("query_results", [])),
            )
            templates.append(template)

        return templates

    def _get_status_distribution(self) -> dict[str, int]:
        """获取状态分布"""
        distribution = {}
        for status in self.driver_statuses.values():
            summary = status.status_summary
            # 简化分类
            if "已分配" in summary:
                key = "已分配任务"
            elif "被过滤" in summary:
                key = "任务被过滤"
            elif "无任务链" in summary:
                key = "无任务链"
            elif "无排班" in summary:
                key = "无排班"
            else:
                key = "其他"

            distribution[key] = distribution.get(key, 0) + 1

        return distribution

    def _save_json(self, dir_path: str, filename: str, data: Any) -> None:
        filepath = os.path.join(dir_path, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _save_templates(
        self, dir_path: str, filename: str, templates: list[ThoughtTemplate]
    ) -> None:
        data = [t.to_dict() for t in templates]
        self._save_json(dir_path, filename, data)


def accurate_evolve(
    log_path: str,
    driver_codes: list[str] | None = None,
) -> AccurateEvolutionResult:
    """便捷函数：准确的模板进化"""
    manager = AccurateTemplateEvolution()
    return manager.evolve(log_path=log_path, driver_codes=driver_codes)
