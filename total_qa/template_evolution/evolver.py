"""
模板进化器 - 整合版

将增量操作、验证模块整合为完整的进化流程。

流程:
1. 记录失败案例
2. 分析错误原因
3. 生成增量操作（而非整个模板）
4. 应用操作生成新模板
5. 三重验证
6. 验证通过则保存，否则回滚
"""
from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from total_qa.config import ProjectConfig
from total_qa.llm_client import LLMClient
from total_qa.models.template import ThoughtTemplate
from total_qa.log_processor.indexer import LogIndexer
from total_qa.tools import ToolExecutor, ToolRegistry
from total_qa.template_evolution.operations import (
    TemplateOperation,
    TemplateOperationType,
    OperationGenerator,
)
from total_qa.template_evolution.applier import OperationApplier, ApplyResult
from total_qa.template_evolution.validator import (
    TemplateValidator,
    ValidationResult,
    TestCase,
)

logger = logging.getLogger(__name__)

EVOLUTION_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "template_evolution")


@dataclass
class FailedCase:
    """失败案例"""
    question: str
    wrong_answer: str
    correct_answer: str
    template_id: str
    carrier_team: str
    date: str
    query_steps: list[dict] = field(default_factory=list)
    tool_results: dict[str, Any] = field(default_factory=dict)


@dataclass
class EvolutionResult:
    """进化结果"""
    run_id: str
    failed_case: FailedCase
    error_analysis: str = ""
    operations: list[TemplateOperation] = field(default_factory=list)
    apply_result: ApplyResult | None = None
    validation_result: ValidationResult | None = None
    decision: str = "KEEP"  # KEEP, FIX, ADD, DISCARD
    success: bool = False
    message: str = ""


class TemplateEvolver:
    """
    模板进化器

    整合增量操作和验证模块，实现可控的模板进化。
    """

    def __init__(self, llm: LLMClient | None = None):
        self.llm = llm
        if llm is None:
            try:
                config = ProjectConfig()
                self.llm = LLMClient(config.llm)
            except Exception as e:
                logger.warning(f"无法初始化 LLM: {e}")

        self.operation_generator = OperationGenerator(self.llm)
        self.applier = OperationApplier()
        self.validator: TemplateValidator | None = None

        os.makedirs(EVOLUTION_DIR, exist_ok=True)

    def evolve_from_badcase(
        self,
        question: str,
        wrong_answer: str,
        correct_answer: str,
        template_id: str,
        carrier_team: str,
        date: str,
        apply: bool = True,
    ) -> EvolutionResult:
        """
        从 badcase 执行进化

        Args:
            question: 问题
            wrong_answer: 错误答案
            correct_answer: 正确答案
            template_id: 使用的模板ID
            carrier_team: 车队
            date: 日期
            apply: 是否应用到模板文件

        Returns:
            EvolutionResult: 进化结果
        """
        # 创建运行目录
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(EVOLUTION_DIR, run_id)
        os.makedirs(run_dir, exist_ok=True)

        # 构建失败案例
        failed_case = FailedCase(
            question=question,
            wrong_answer=wrong_answer,
            correct_answer=correct_answer,
            template_id=template_id,
            carrier_team=carrier_team,
            date=date,
        )

        result = EvolutionResult(
            run_id=run_id,
            failed_case=failed_case,
        )

        # 保存输入
        self._save_json(run_dir, "00_input.json", {
            "question": question,
            "wrong_answer": wrong_answer,
            "correct_answer": correct_answer,
            "template_id": template_id,
            "carrier_team": carrier_team,
            "date": date,
        })

        # 1. 加载原始模板
        original_template = self._load_template(template_id)
        if not original_template:
            logger.error(f"未找到模板: {template_id}")
            result.decision = "KEEP"
            result.message = f"未找到模板: {template_id}"
            return result

        # 2. 重现查询过程（可选，用于分析）
        query_steps, tool_results = self._replay_query(
            original_template, question, carrier_team, date
        )
        failed_case.query_steps = query_steps
        failed_case.tool_results = tool_results

        self._save_json(run_dir, "01_query_replay.json", {
            "query_steps": query_steps,
            "tool_results": {k: str(v)[:500] for k, v in tool_results.items()},
        })

        # 3. 分析错误原因
        error_analysis = self._analyze_error(failed_case, original_template)
        result.error_analysis = error_analysis

        self._save_json(run_dir, "02_error_analysis.json", {
            "error_analysis": error_analysis,
        })

        # 4. 生成增量操作（核心改进）
        operations = self._generate_operations(
            original_template, error_analysis, correct_answer, question, wrong_answer
        )
        result.operations = operations

        self._save_json(run_dir, "03_operations.json", {
            "operations": [op.to_dict() for op in operations],
        })

        # 5. 决策：是否有有效的操作
        if not operations:
            result.decision = "KEEP"
            result.message = "无需修改"
            self._save_result(run_dir, result)
            return result

        # 根据操作类型确定决策
        has_add = any(op.action in (TemplateOperationType.ADD_TOOL, TemplateOperationType.ADD_CONDITION)
                      for op in operations)
        result.decision = "ADD" if has_add else "FIX"

        # 6. 应用操作
        apply_result = self.applier.apply(original_template.to_dict(), operations)
        result.apply_result = apply_result

        if not apply_result.success:
            result.decision = "KEEP"
            result.message = f"应用操作失败: {apply_result.error}"
            self._save_result(run_dir, result)
            return result

        self._save_json(run_dir, "04_new_template.json", apply_result.template)

        # 7. 三重验证（核心改进）
        validation_result = self._validate_template(
            apply_result.template,
            question,
            correct_answer,
            carrier_team,
            date,
        )
        result.validation_result = validation_result

        self._save_json(run_dir, "05_validation.json", {
            "success": validation_result.success,
            "stage": validation_result.stage,
            "error": validation_result.error,
            "similarity_score": validation_result.similarity_score,
        })

        # 8. 根据验证结果决定是否保存
        if validation_result.success:
            result.success = True
            result.message = "验证通过"

            if apply:
                self._save_template_to_file(apply_result.template)
                logger.info(f"已保存新模板: {template_id}")
        else:
            result.success = False
            result.message = f"验证失败: {validation_result.error} (阶段: {validation_result.stage})"
            # 可以选择回滚或尝试其他方案

        self._save_result(run_dir, result)
        logger.info(f"进化完成: {run_id}, 成功: {result.success}, 决策: {result.decision}")

        return result

    def _load_template(self, template_id: str) -> ThoughtTemplate | None:
        """加载模板"""
        template_dir = os.path.join(os.path.dirname(__file__), "..", "data", "templates")

        for filename in ["v2_tool_based_templates.json", "multi_step_templates.json", "single_step_templates.json"]:
            filepath = os.path.join(template_dir, filename)
            if os.path.exists(filepath):
                with open(filepath, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    for t in data:
                        if t.get("template_id") == template_id:
                            return ThoughtTemplate.from_dict(t)
        return None

    def _replay_query(
        self,
        template: ThoughtTemplate,
        question: str,
        carrier_team: str,
        date: str,
    ) -> tuple[list[dict], dict[str, Any]]:
        """重现查询过程"""
        log_path = f"total_qa/data/logs/{carrier_team}/{date}.log"
        if not os.path.exists(log_path):
            return [], {}

        try:
            indexer = LogIndexer()
            indexer.build_index(log_path)

            executor = ToolExecutor(indexer)

            # 提取变量
            variables = self._extract_variables(question, template)

            # 执行模板
            result = executor.execute_template(template, variables, question, date)

            # 初始化验证器（复用执行器）
            if self.validator is None:
                self.validator = TemplateValidator(executor, self.llm)
            else:
                self.validator.execution_validator.tool_executor = executor

            return result.get("query_steps", []), result.get("tool_results", {})
        except Exception as e:
            logger.error(f"重现查询失败: {e}")
            return [], {}

    def _extract_variables(self, question: str, template: ThoughtTemplate) -> dict:
        """从问题中提取变量"""
        import re
        variables = {}

        for var in template.input_vars:
            if var == "driverCode" or var == "driver":
                # 匹配英文编码或中文姓名
                match = re.search(r'\b([a-z]+\d*)\b', question, re.IGNORECASE)
                if match:
                    variables["driver"] = match.group(1).lower()
                else:
                    # 匹配中文姓名
                    match = re.search(r'[一-鿿]{2,4}', question)
                    if match:
                        variables["driver"] = match.group(0)
            elif var == "driverName":
                match = re.search(r'[一-鿿]{2,4}', question)
                if match:
                    variables["driverName"] = match.group(0)

        return variables

    def _analyze_error(
        self,
        failed_case: FailedCase,
        template: ThoughtTemplate,
    ) -> str:
        """分析错误原因"""
        prompt = f"""分析以下问题回答错误的原因。

问题: {failed_case.question}

错误答案: {failed_case.wrong_answer[:500]}

正确答案: {failed_case.correct_answer}

使用的模板: {template.template_name}
模板工具调用:
{json.dumps([{"tool_id": tc.tool_id, "description": tc.description} for tc in template.tool_calls], ensure_ascii=False, indent=2)}

查询步骤结果:
{json.dumps(failed_case.query_steps, ensure_ascii=False, indent=2)}

请分析:
1. 模板哪里出了问题？
2. 缺少了什么关键步骤？
3. 应该如何修正？

只输出分析结果，不要其他内容。"""

        try:
            analysis = self.llm.chat(
                "你是一个模板分析专家，擅长分析推理模板的错误。",
                prompt,
                temperature=0.3
            )
            return analysis
        except Exception as e:
            logger.error(f"错误分析失败: {e}")
            return f"分析失败: {e}"

    def _generate_operations(
        self,
        template: ThoughtTemplate,
        error_analysis: str,
        correct_answer: str,
        question: str,
        wrong_answer: str,
    ) -> list[TemplateOperation]:
        """生成增量操作"""
        return self.operation_generator.generate_operations(
            template=template.to_dict(),
            error_analysis=error_analysis,
            correct_answer=correct_answer,
            question=question,
            wrong_answer=wrong_answer,
        )

    def _validate_template(
        self,
        template: dict,
        question: str,
        correct_answer: str,
        carrier_team: str,
        date: str,
    ) -> ValidationResult:
        """验证新模板"""
        # 如果验证器未初始化，只做结构验证
        if self.validator is None:
            from total_qa.template_evolution.validator import StructureValidator
            structure_validator = StructureValidator()
            return structure_validator.validate(template)

        # 构建测试用例
        test_case = TestCase(
            question=question,
            correct_answer=correct_answer,
            carrier_team=carrier_team,
            date=date,
            variables=self._extract_variables(question, ThoughtTemplate.from_dict(template)),
        )

        return self.validator.validate(template, test_case)

    def _save_template_to_file(self, template: dict) -> None:
        """保存模板到文件"""
        template_dir = os.path.join(os.path.dirname(__file__), "..", "data", "templates")
        v2_file = os.path.join(template_dir, "v2_tool_based_templates.json")

        # 加载现有模板
        with open(v2_file, "r", encoding="utf-8") as f:
            templates = json.load(f)

        # 替换或追加
        template_id = template.get("template_id")
        for i, t in enumerate(templates):
            if t.get("template_id") == template_id:
                templates[i] = template
                break
        else:
            templates.append(template)

        # 保存
        with open(v2_file, "w", encoding="utf-8") as f:
            json.dump(templates, f, ensure_ascii=False, indent=2)

        logger.info(f"已保存模板到: {v2_file}")

    def _save_json(self, dir_path: str, filename: str, data: Any) -> None:
        filepath = os.path.join(dir_path, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _save_result(self, dir_path: str, result: EvolutionResult) -> None:
        self._save_json(dir_path, "06_result.json", {
            "run_id": result.run_id,
            "success": result.success,
            "decision": result.decision,
            "message": result.message,
            "operations_count": len(result.operations),
        })


def evolve_template_from_badcase(
    question: str,
    wrong_answer: str,
    correct_answer: str,
    template_id: str,
    carrier_team: str,
    date: str,
    apply: bool = True,
) -> EvolutionResult:
    """
    从 badcase 进化模板的便捷函数

    Args:
        question: 问题
        wrong_answer: 错误答案
        correct_answer: 正确答案
        template_id: 模板ID
        carrier_team: 车队
        date: 日期
        apply: 是否应用到模板文件

    Returns:
        EvolutionResult
    """
    evolver = TemplateEvolver()
    return evolver.evolve_from_badcase(
        question=question,
        wrong_answer=wrong_answer,
        correct_answer=correct_answer,
        template_id=template_id,
        carrier_team=carrier_team,
        date=date,
        apply=apply,
    )
