"""
模板验证器

对进化后的模板进行三重验证：
1. 结构验证：tool_id 存在、参数正确、结构完整
2. 执行验证：能正常执行、无报错
3. 结果验证：输出与正确答案一致
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ValidationResult:
    """验证结果"""
    success: bool
    stage: str = ""              # 验证阶段: structure, execution, result
    error: str = ""              # 错误信息
    details: dict = field(default_factory=dict)  # 详细信息

    # 执行验证的结果
    execution_output: Any = None
    execution_steps: list[dict] = field(default_factory=list)

    # 结果验证的相似度
    similarity_score: float = 0.0

    def __repr__(self) -> str:
        if self.success:
            return f"ValidationResult(success=True)"
        return f"ValidationResult(success=False, stage={self.stage}, error={self.error[:50]})"


@dataclass
class TestCase:
    """测试用例"""
    question: str
    correct_answer: str
    carrier_team: str
    date: str
    variables: dict = field(default_factory=dict)


class StructureValidator:
    """
    结构验证器

    验证模板结构是否正确：
    - 必需字段完整
    - tool_id 存在于工具注册表
    - 参数名与工具定义匹配
    """

    # 工具注册表（从 ToolRegistry 同步）
    VALID_TOOL_IDS = {
        "query_driver",
        "query_driver_by_name",
        "query_driver_by_code",
        "get_driver_schedule",
        "query_task_blocks_by_driver",
        "query_task_block_by_id",
        "query_task_by_proposal_code",
        "query_tasks_by_driver",
        "get_mileage_ranking",
        "get_driver_assignment",
        "extract_field",
        "count_records",
        "_condition_check",  # 特殊条件检查工具
    }

    # 工具必需参数
    TOOL_REQUIRED_PARAMS = {
        "query_driver": {"driver"},
        "query_driver_by_name": {"driverName"},
        "query_driver_by_code": {"driverCode"},
        "get_driver_schedule": {"driverCode"},
        "query_task_blocks_by_driver": {"driverCode"},
        "query_task_block_by_id": {"blockId"},
        "query_task_by_proposal_code": {"proposalCode"},
        "query_tasks_by_driver": {"driverCode"},
        "get_mileage_ranking": {"driverCode"},
        "get_driver_assignment": {"driverCode"},
        "extract_field": {"fieldPath"},
        "count_records": set(),
        "_condition_check": set(),
    }

    def validate(self, template: dict) -> ValidationResult:
        """验证模板结构"""
        # 1. 检查必需字段
        required_fields = ["template_id", "template_name", "tool_calls"]
        for field in required_fields:
            if field not in template:
                return ValidationResult(
                    success=False,
                    stage="structure",
                    error=f"缺少必需字段: {field}",
                )

        # 2. 检查 tool_calls
        tool_calls = template.get("tool_calls", [])
        if not isinstance(tool_calls, list):
            return ValidationResult(
                success=False,
                stage="structure",
                error="tool_calls 必须是数组",
            )

        if len(tool_calls) == 0:
            return ValidationResult(
                success=False,
                stage="structure",
                error="tool_calls 不能为空",
            )

        # 3. 验证每个工具调用
        for i, tc in enumerate(tool_calls):
            result = self._validate_tool_call(tc, i)
            if not result.success:
                return result

        logger.info(f"结构验证通过: {template.get('template_id')}")
        return ValidationResult(
            success=True,
            stage="structure",
            details={"tool_count": len(tool_calls)},
        )

    def _validate_tool_call(self, tool_call: dict, index: int) -> ValidationResult:
        """验证单个工具调用"""
        if not isinstance(tool_call, dict):
            return ValidationResult(
                success=False,
                stage="structure",
                error=f"工具调用 {index} 不是字典",
            )

        tool_id = tool_call.get("tool_id")
        if not tool_id:
            return ValidationResult(
                success=False,
                stage="structure",
                error=f"工具调用 {index} 缺少 tool_id",
            )

        # 检查 tool_id 是否有效
        if tool_id not in self.VALID_TOOL_IDS:
            return ValidationResult(
                success=False,
                stage="structure",
                error=f"工具调用 {index} 的 tool_id '{tool_id}' 不存在于工具注册表",
            )

        # 检查必需参数
        required_params = self.TOOL_REQUIRED_PARAMS.get(tool_id, set())
        params = tool_call.get("params", {})

        for param in required_params:
            if param not in params:
                return ValidationResult(
                    success=False,
                    stage="structure",
                    error=f"工具调用 {index} ({tool_id}) 缺少必需参数: {param}",
                )

        return ValidationResult(success=True, stage="structure")


class ExecutionValidator:
    """
    执行验证器

    验证模板能否正常执行：
    - 使用 ToolExecutor 模拟执行
    - 捕获执行错误
    - 检查返回数据有效性
    """

    def __init__(self, tool_executor: Any = None):
        """
        初始化

        Args:
            tool_executor: ToolExecutor 实例
        """
        self.tool_executor = tool_executor

    def validate(
        self,
        template: dict,
        test_case: TestCase,
    ) -> ValidationResult:
        """
        验证模板执行

        Args:
            template: 模板（dict 格式）
            test_case: 测试用例

        Returns:
            ValidationResult
        """
        if not self.tool_executor:
            return ValidationResult(
                success=False,
                stage="execution",
                error="ToolExecutor 未初始化",
            )

        # 导入 ThoughtTemplate
        from total_qa.models.template import ThoughtTemplate

        try:
            # 转换为 ThoughtTemplate
            thought_template = ThoughtTemplate.from_dict(template)

            # 准备变量
            variables = test_case.variables.copy()

            # 执行模板
            result = self.tool_executor.execute_template(
                thought_template,
                variables,
                test_case.question,
                test_case.date,
            )

            # 检查执行结果
            if result.get("success"):
                return ValidationResult(
                    success=True,
                    stage="execution",
                    execution_output=result.get("data"),
                    execution_steps=result.get("query_steps", []),
                    details={"variables": result.get("variables", {})},
                )
            else:
                # 检查是否是「预期失败」（如条件检查提前返回）
                steps = result.get("query_steps", [])
                last_step = steps[-1] if steps else {}

                if "_condition_check" in str(last_step):
                    # 条件检查触发了提前返回，这可能是预期行为
                    return ValidationResult(
                        success=True,
                        stage="execution",
                        execution_output=result.get("raw_answer"),
                        execution_steps=steps,
                        details={"condition_triggered": True},
                    )

                return ValidationResult(
                    success=False,
                    stage="execution",
                    error="执行返回失败状态",
                    execution_steps=steps,
                )

        except Exception as e:
            logger.error(f"执行验证失败: {e}")
            return ValidationResult(
                success=False,
                stage="execution",
                error=f"执行异常: {str(e)}",
            )


class ResultValidator:
    """
    结果验证器

    验证执行结果是否与正确答案匹配：
    - 精确匹配
    - 语义相似度匹配（需要 LLM）
    - 关键信息匹配
    """

    def __init__(self, llm_client: Any = None):
        """
        初始化

        Args:
            llm_client: LLM 客户端（可选，用于语义相似度判断）
        """
        self.llm = llm_client

    def validate(
        self,
        output: Any,
        correct_answer: str,
        threshold: float = 0.7,
    ) -> ValidationResult:
        """
        验证结果

        Args:
            output: 执行输出
            correct_answer: 正确答案
            threshold: 相似度阈值

        Returns:
            ValidationResult
        """
        if output is None:
            return ValidationResult(
                success=False,
                stage="result",
                error="输出为空",
            )

        # 转换输出为字符串
        if isinstance(output, dict):
            output_str = json.dumps(output, ensure_ascii=False)
        elif isinstance(output, list):
            output_str = json.dumps(output, ensure_ascii=False)
        else:
            output_str = str(output)

        # 1. 尝试精确匹配
        if self._exact_match(output_str, correct_answer):
            return ValidationResult(
                success=True,
                stage="result",
                similarity_score=1.0,
                details={"match_type": "exact"},
            )

        # 2. 关键信息匹配
        key_match_result = self._key_info_match(output_str, correct_answer)
        if key_match_result["match_ratio"] >= threshold:
            return ValidationResult(
                success=True,
                stage="result",
                similarity_score=key_match_result["match_ratio"],
                details={"match_type": "key_info", "matched": key_match_result["matched"]},
            )

        # 3. 使用 LLM 进行语义相似度判断
        if self.llm:
            similarity = self._llm_similarity(output_str, correct_answer)
            if similarity >= threshold:
                return ValidationResult(
                    success=True,
                    stage="result",
                    similarity_score=similarity,
                    details={"match_type": "llm"},
                )

        return ValidationResult(
            success=False,
            stage="result",
            error=f"输出与正确答案不匹配，相似度低于阈值 {threshold}",
            similarity_score=key_match_result["match_ratio"],
        )

    def _exact_match(self, output: str, correct_answer: str) -> bool:
        """精确匹配（忽略空白字符）"""
        output_clean = re.sub(r'\s+', '', output.lower())
        correct_clean = re.sub(r'\s+', '', correct_answer.lower())
        return output_clean == correct_clean or correct_clean in output_clean

    def _key_info_match(self, output: str, correct_answer: str) -> dict:
        """关键信息匹配"""
        # 提取关键信息（数字、姓名、状态等）
        patterns = [
            r'\d+',                    # 数字
            r'[一-鿿]{2,4}',          # 中文姓名
            r'[a-z]+\d*',              # 英文编码
            r'(休息|在岗|请假|白班|夜班)',  # 状态
        ]

        correct_keys = set()
        for pattern in patterns:
            correct_keys.update(re.findall(pattern, correct_answer.lower()))

        output_lower = output.lower()
        matched = []
        for key in correct_keys:
            if key in output_lower:
                matched.append(key)

        match_ratio = len(matched) / len(correct_keys) if correct_keys else 0.0

        return {
            "matched": matched,
            "total": len(correct_keys),
            "match_ratio": match_ratio,
        }

    def _llm_similarity(self, output: str, correct_answer: str) -> float:
        """使用 LLM 判断语义相似度"""
        prompt = f"""判断以下两个答案的语义相似度。

正确答案: {correct_answer}

实际输出: {output[:500]}

请只返回一个 0-1 之间的数字，表示相似度:
- 1.0: 完全一致
- 0.8-0.9: 核心信息一致，表述不同
- 0.5-0.7: 部分信息一致
- 0.0-0.4: 不一致

只返回数字，不要其他内容:"""

        try:
            response = self.llm.chat(
                "你是一个答案评估专家。",
                prompt,
                temperature=0.1
            )

            # 解析数字
            match = re.search(r'[\d.]+', response)
            if match:
                return float(match.group())
        except Exception as e:
            logger.error(f"LLM 相似度判断失败: {e}")

        return 0.0


class TemplateValidator:
    """
    模板验证器（整合三重验证）
    """

    def __init__(
        self,
        tool_executor: Any = None,
        llm_client: Any = None,
    ):
        """
        初始化

        Args:
            tool_executor: ToolExecutor 实例
            llm_client: LLM 客户端
        """
        self.structure_validator = StructureValidator()
        self.execution_validator = ExecutionValidator(tool_executor)
        self.result_validator = ResultValidator(llm_client)

    def validate(
        self,
        template: dict,
        test_case: TestCase,
        skip_result_validation: bool = False,
    ) -> ValidationResult:
        """
        执行三重验证

        Args:
            template: 待验证的模板
            test_case: 测试用例
            skip_result_validation: 是否跳过结果验证

        Returns:
            ValidationResult
        """
        # 1. 结构验证
        result = self.structure_validator.validate(template)
        if not result.success:
            return result

        # 2. 执行验证
        result = self.execution_validator.validate(template, test_case)
        if not result.success:
            return result

        # 3. 结果验证
        if skip_result_validation:
            return ValidationResult(
                success=True,
                stage="result",
                details={"skipped": True},
            )

        return self.result_validator.validate(
            result.execution_output,
            test_case.correct_answer,
        )

    def quick_validate(self, template: dict) -> ValidationResult:
        """快速验证（只验证结构）"""
        return self.structure_validator.validate(template)


def validate_template(
    template: dict,
    test_case: TestCase,
    tool_executor: Any = None,
    llm_client: Any = None,
) -> ValidationResult:
    """
    便捷函数：验证模板

    Args:
        template: 待验证的模板
        test_case: 测试用例
        tool_executor: ToolExecutor 实例
        llm_client: LLM 客户端

    Returns:
        ValidationResult
    """
    validator = TemplateValidator(tool_executor, llm_client)
    return validator.validate(template, test_case)
