"""
日志查询引擎 — 根据模板执行查询，返回答案

核心流程:
  1. 输入问题 → 匹配最相关的模板
  2. 解析模板的 reason_flow，生成具体查询步骤
  3. 在日志索引中执行查询
  4. 汇总结果，生成答案
"""
from __future__ import annotations

import json
import logging
import os
import re
from dataclasses import dataclass
from typing import Any

from total_qa.llm_client import LLMClient
from total_qa.log_processor.indexer import LogIndexer
from total_qa.models.template import ThoughtTemplate

logger = logging.getLogger(__name__)


@dataclass
class QueryStep:
    """单个查询步骤"""
    step_num: int
    description: str
    entity_type: str
    field_name: str | None
    field_value: str | None
    result: list[dict] | None = None


@dataclass
class QueryResult:
    """查询结果"""
    question: str
    template_used: ThoughtTemplate | None
    steps: list[QueryStep]
    final_answer: str
    raw_results: dict[str, Any]


class LogQueryEngine:
    """
    日志查询引擎

    根据模板执行结构化查询，返回答案
    """

    def __init__(
        self,
        llm: LLMClient,
        indexer: LogIndexer,
        templates: list[ThoughtTemplate] | None = None,
    ):
        self.llm = llm
        self.indexer = indexer
        self.templates = templates or []
        # 构建姓名索引
        self._build_name_index()
        # 检测日期范围
        self._detect_dates()

    def _build_name_index(self):
        """建立 driverName -> driverCode 映射"""
        self.name_to_code: dict[str, str] = {}
        if "driver" in self.indexer._indexes:
            drivers = self.indexer.query("driver")
            for d in drivers:
                fields = d.get('fields', {})
                name = fields.get('driverName', '')
                code = d.get('entity_id', '')
                if name and code and name not in self.name_to_code:
                    self.name_to_code[name] = code
        logger.info(f"建立姓名索引: {len(self.name_to_code)} 个")

    def _detect_dates(self):
        """从索引中检测日期范围"""
        self.dates: list[str] = []
        if "driver" in self.indexer._indexes:
            drivers = self.indexer.query("driver")
            date_set = set()
            for d in drivers:
                fields = d.get('fields', {})
                date = fields.get('scheduleDate', '')
                if date:
                    date_set.add(date)
            self.dates = sorted(date_set)
        self.latest_date = self.dates[-1] if self.dates else None
        logger.info(f"检测到日期: {self.dates}")

    def load_templates(self, template_dir: str) -> int:
        """从目录加载模板"""
        count = 0
        for filename in os.listdir(template_dir):
            if filename.endswith(".json"):
                filepath = os.path.join(template_dir, filename)
                try:
                    with open(filepath, "r", encoding="utf-8") as f:
                        data = json.load(f)
                    template = ThoughtTemplate.from_dict(data)
                    self.templates.append(template)
                    count += 1
                except Exception as e:
                    logger.warning(f"加载模板失败 {filepath}: {e}")
        logger.info(f"加载了 {count} 个模板")
        return count

    def query(self, question: str) -> QueryResult:
        """
        执行查询

        Args:
            question: 用户问题

        Returns:
            QueryResult 包含答案和执行步骤
        """
        # Step 1: 匹配模板
        template = self._match_template(question)

        # Step 2: 提取查询参数
        params = self._extract_params(question)

        # Step 3: 根据模板执行查询步骤
        steps = self._execute_template(template, params)

        # Step 4: 生成答案
        answer = self._generate_answer(question, template, steps)

        return QueryResult(
            question=question,
            template_used=template,
            steps=steps,
            final_answer=answer,
            raw_results={s.description: s.result for s in steps if s.result},
        )

    def _match_template(self, question: str) -> ThoughtTemplate | None:
        """
        匹配最相关的模板

        TODO: 可以用向量相似度或 LLM 来匹配
        当前使用简单的关键词匹配
        """
        if not self.templates:
            return None

        question_lower = question.lower()

        # 关键词匹配
        best_match = None
        best_score = 0

        for template in self.templates:
            score = 0
            template_text = f"{template.template_name} {template.description} {' '.join(template.reason_flow)}".lower()

            # 检查关键词
            keywords = self._extract_keywords(question)
            for kw in keywords:
                if kw in template_text:
                    score += 1

            # 检查示例
            if template.example:
                example_text = str(template.example).lower()
                for kw in keywords:
                    if kw in example_text:
                        score += 0.5

            if score > best_score:
                best_score = score
                best_match = template

        logger.info(f"模板匹配: {best_match.template_name if best_match else 'None'} (score={best_score})")
        return best_match

    def _extract_keywords(self, text: str) -> list[str]:
        """提取关键词"""
        # 简单的分词和过滤
        words = re.findall(r"[\w一-鿿]+", text.lower())
        # 过滤停用词
        stop_words = {"的", "是", "在", "有", "和", "了", "给", "这", "那", "什么", "为什么", "怎么", "如何"}
        return [w for w in words if w not in stop_words and len(w) > 1]

    def _extract_params(self, question: str) -> dict[str, str]:
        """
        从问题中提取参数

        支持:
        1. 英文司机编码: liguang185
        2. 中文姓名: 张士成 → zhangshicheng
        3. 显式日期: 2026-05-28
        4. 相对日期: 今天、昨天
        """
        params = {}
        question_lower = question.lower()

        # 1. 提取英文司机编码 (字母+可选数字)
        driver_match = re.search(r'\b([a-z]+\d*)\b', question_lower)
        if driver_match:
            params["driverCode"] = driver_match.group(1)

        # 2. 中文姓名匹配
        for name, code in self.name_to_code.items():
            if name in question:
                params["driverCode"] = code
                params["driverName"] = name
                break

        # 3. 如果还没匹配，尝试拼音转换
        if "driverCode" not in params:
            params = self._extract_by_pinyin(question, params)

        # 4. 提取显式日期
        date_match = re.search(r"(\d{4}-\d{2}-\d{2})", question)
        if date_match:
            params["scheduleDate"] = date_match.group(1)

        # 5. 相对日期 (动态从索引获取)
        if "scheduleDate" not in params:
            if "今天" in question or "有没有上班" in question:
                params["scheduleDate"] = self.latest_date
            elif "昨天" in question:
                idx = self.dates.index(self.latest_date) if self.latest_date in self.dates else 0
                if idx > 0:
                    params["scheduleDate"] = self.dates[idx - 1]

        # 6. 提取站点名称
        node_patterns = [r"([一-龥]+站)", r"([一-龥]+中心)"]
        for pattern in node_patterns:
            node_match = re.search(pattern, question)
            if node_match:
                params["nodeName"] = node_match.group(1)
                break

        logger.info(f"提取参数: {params}")
        return params

    def _extract_by_pinyin(self, question: str, params: dict[str, str]) -> dict[str, str]:
        """通过拼音转换提取司机编码"""
        try:
            from pypinyin import pinyin, Style
        except ImportError:
            logger.warning("pypinyin 未安装，跳过拼音匹配")
            return params

        # 提取可能的中文姓名 (2-3个连续汉字)
        chinese_names = re.findall(r'[一-龥]{2,3}', question)
        for cn_name in chinese_names:
            # 转拼音
            pinyin_parts = pinyin(cn_name, style=Style.NORMAL)
            name_pinyin = ''.join([p[0] for p in pinyin_parts])

            # 在索引中模糊匹配 (前缀匹配)
            for code in self.name_to_code.values():
                if code.startswith(name_pinyin):
                    params["driverCode"] = code
                    params["driverName"] = cn_name
                    logger.info(f"拼音匹配: {cn_name} → {name_pinyin} → {code}")
                    return params

        return params

    def _execute_template(
        self,
        template: ThoughtTemplate | None,
        params: dict[str, str],
    ) -> list[QueryStep]:
        """根据模板执行查询步骤"""
        steps = []

        if template is None:
            # 没有匹配的模板，使用默认策略
            return self._default_query(params)

        # 检查模板是否有 target_source
        target_source = template.target_source or ""

        # 根据 target_source 确定主要实体类型
        primary_entity_type = None
        if "driver" in target_source.lower() or "司机" in target_source:
            primary_entity_type = "driver"
        elif "task" in target_source.lower() or "任务" in target_source:
            primary_entity_type = "task"
        elif "resource" in target_source.lower() or "资源" in target_source:
            primary_entity_type = "resource"

        # 如果模板指定了 input_vars，从中提取参数
        input_vars = template.input_vars or []
        for var in input_vars:
            if var in ["driverCode", "assignee_id", "resource_id"] and params.get("driverCode"):
                # 已经从问题中提取了 driverCode
                pass

        # 执行主要查询
        if primary_entity_type and primary_entity_type in self.indexer._indexes:
            # 优先使用参数查询
            if params.get("driverCode"):
                # 如果有指定日期，精确查询
                if params.get("scheduleDate"):
                    result = self.indexer.query(
                        primary_entity_type,
                        entity_id=params["driverCode"],
                        schedule_date=params["scheduleDate"]
                    )
                else:
                    result = self.indexer.query(primary_entity_type, "driverCode", params["driverCode"])
            else:
                result = self.indexer.query(primary_entity_type)

            steps.append(QueryStep(
                step_num=1,
                description=f"查询 {primary_entity_type} 信息",
                entity_type=primary_entity_type,
                field_name="driverCode" if params.get("driverCode") else None,
                field_value=params.get("driverCode"),
                result=result,
            ))

        # 根据 reason_flow 添加额外查询步骤
        for i, flow_step in enumerate(template.reason_flow, 2):
            entity_type, field_name, field_value = self._parse_flow_step(flow_step, params)

            if entity_type and entity_type in self.indexer._indexes:
                if field_name and field_value:
                    result = self.indexer.query(entity_type, field_name, field_value)
                elif params.get("driverCode") and entity_type == "driver":
                    continue  # 已查询过
                else:
                    result = []
            else:
                result = []

            steps.append(QueryStep(
                step_num=i,
                description=flow_step,
                entity_type=entity_type or "unknown",
                field_name=field_name,
                field_value=field_value,
                result=result if result else None,
            ))

        return steps

    def _parse_flow_step(
        self,
        flow_step: str,
        params: dict[str, str],
    ) -> tuple[str | None, str | None, str | None]:
        """
        解析 reason_flow 步骤，确定查询参数

        Returns:
            (entity_type, field_name, field_value)
        """
        # 实体类型映射
        entity_keywords = {
            "司机": "driver",
            "排班": "driver",
            "任务": "task",
            "资源": "resource",
            "站点": "node",
            "班次": "work_group",
        }

        entity_type = None
        for kw, etype in entity_keywords.items():
            if kw in flow_step:
                entity_type = etype
                break

        # 字段名映射
        field_keywords = {
            "排班状态": "groupName",
            "班次": "groupName",
            "休息": "groupName",
            "日期": "scheduleDate",
            "司机编码": "driverCode",
            "任务编码": "proposalCode",
        }

        field_name = None
        field_value = None
        for kw, fname in field_keywords.items():
            if kw in flow_step:
                field_name = fname
                # 如果有对应的参数，使用参数值
                if fname in params:
                    field_value = params[fname]
                elif kw == "休息":
                    field_value = "休息"
                break

        return entity_type, field_name, field_value

    def _default_query(self, params: dict[str, str]) -> list[QueryStep]:
        """默认查询策略"""
        steps = []

        # 如果有司机编码，查询司机信息
        if params.get("driverCode"):
            # 如果有指定日期，精确查询
            if params.get("scheduleDate"):
                result = self.indexer.query(
                    "driver",
                    entity_id=params["driverCode"],
                    schedule_date=params["scheduleDate"]
                )
            else:
                result = self.indexer.query("driver", "driverCode", params["driverCode"])
            steps.append(QueryStep(
                step_num=1,
                description="查询司机信息",
                entity_type="driver",
                field_name="driverCode",
                field_value=params["driverCode"],
                result=result,
            ))

        return steps

    def _generate_answer(
        self,
        question: str,
        template: ThoughtTemplate | None,
        steps: list[QueryStep],
    ) -> str:
        """根据查询结果生成答案"""
        # 从问题中提取参数
        params = self._extract_params(question)
        target_schedule_date = params.get("scheduleDate")

        # 收集关键信息
        findings = []
        rest_findings = []  # 单独收集休息相关的结论

        for step in steps:
            if step.result:
                for entity in step.result:
                    fields = entity.get("fields", {})

                    # 提取关键字段
                    if step.entity_type == "driver":
                        driver_name = fields.get("driverName", "")
                        group_name = fields.get("groupName", "")
                        schedule_date = fields.get("scheduleDate", "")

                        # 如果问题指定了日期，只关注该日期的记录
                        if target_schedule_date and schedule_date != target_schedule_date:
                            continue

                        if group_name:
                            findings.append(f"司机 {entity.get('entity_id')} ({driver_name}) 在 {schedule_date} 的班次是【{group_name}】")

                            # 检查是否休息
                            if group_name == "休息":
                                rest_findings.append(f"该司机在 {schedule_date} 休息，因此不安排任务")

                    elif step.entity_type == "task":
                        findings.append(f"任务 {entity.get('entity_id')}: {fields}")

        if not findings:
            return "未找到相关信息"

        # 如果有休息相关的结论，优先返回
        if rest_findings:
            return "\n".join(findings + [""] + rest_findings)

        return "\n".join(findings)

    def format_result(self, result: QueryResult) -> str:
        """格式化输出结果"""
        lines = [
            f"问题: {result.question}",
            "",
        ]

        if result.template_used:
            lines.append(f"使用模板: {result.template_used.template_name}")
            lines.append("")

        lines.append("执行步骤:")
        for step in result.steps:
            status = "✓" if step.result else "○"
            lines.append(f"  {status} Step {step.step_num}: {step.description}")
            if step.result:
                # 简化显示
                for entity in step.result[:3]:
                    entity_id = entity.get("entity_id", "?")
                    key_fields = entity.get("fields", {})
                    # 只显示关键字段
                    key_info = {k: v for k, v in key_fields.items()
                               if k in ["driverName", "groupName", "scheduleDate", "nodeName"]}
                    lines.append(f"      → {entity_id}: {key_info}")
                if len(step.result) > 3:
                    lines.append(f"      ... 共 {len(step.result)} 条结果")

        lines.append("")
        lines.append(f"答案:")
        lines.append(f"  {result.final_answer}")

        return "\n".join(lines)
