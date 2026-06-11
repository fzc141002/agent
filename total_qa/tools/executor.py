"""
工具执行器

负责执行原子工具，支持工具链调用。
"""
from __future__ import annotations

import logging
import re
from typing import Any

from total_qa.tools.meta_tools import (
    MetaTool,
    ToolRegistry,
    ToolResult,
    ToolContext,
)
from total_qa.models.template import ToolCall, ThoughtTemplate

logger = logging.getLogger(__name__)


class ToolExecutor:
    """
    工具执行器

    职责:
    1. 执行单个工具调用
    2. 管理工具链执行（前一个工具的输出传递给下一个）
    3. 处理变量替换
    4. 记录执行过程
    """

    def __init__(self, indexer: Any):
        """
        初始化执行器

        Args:
            indexer: LogIndexer 实例，提供数据查询能力
        """
        self.indexer = indexer

    def execute_tool(
        self,
        tool_call: ToolCall,
        variables: dict,
        context: ToolContext,
    ) -> ToolResult:
        """
        执行单个工具调用

        Args:
            tool_call: 工具调用定义
            variables: 变量绑定
            context: 执行上下文

        Returns:
            ToolResult: 工具执行结果
        """
        # 获取工具
        tool = ToolRegistry.get(tool_call.tool_id)
        if not tool:
            return ToolResult(
                success=False,
                error=f"未找到工具: {tool_call.tool_id}",
            )

        # 解析参数（替换变量占位符）
        resolved_params = self._resolve_params(tool_call.params, variables, context)

        # 检查是否有缺失的必需变量
        missing_vars = resolved_params.pop('_missing_vars', [])
        if missing_vars:
            missing_str = "、".join(missing_vars)
            return ToolResult(
                success=False,
                error=f"缺少必需参数: {missing_str}",
                summary=f"缺少参数: {missing_str}",
            )

        logger.debug(f"执行工具: {tool_call.tool_id}, 参数: {resolved_params}")

        # 执行工具
        result = tool.execute(resolved_params, context)

        # 处理结果
        if result.success:
            # 保存结果到变量
            if tool_call.save_as:
                variables[tool_call.save_as] = result.data
                context.all_results[tool_call.save_as] = result

            # 提取字段到输出
            if tool_call.extract_to and result.data:
                extracted = self._extract_field(result.data, tool_call.extract_to)
                variables[tool_call.extract_to] = extracted
                # 也更新结果数据
                result.data = extracted

        # 更新 previous_result（无论成功与否）
        context.previous_result = result

        return result

    def execute_template(
        self,
        template: ThoughtTemplate,
        variables: dict,
        original_question: str = "",
        date: str = "",
    ) -> dict:
        """
        执行模板的工具调用序列

        Args:
            template: 思维模板
            variables: 初始变量绑定
            original_question: 原始问题
            date: 查询日期（用于获取指定日期的排班信息）

        Returns:
            执行结果字典，包含:
            - success: 是否成功
            - data: 最终数据
            - raw_answer: 原始答案（字段值）
            - query_steps: 执行步骤记录
            - entities: 相关实体
            - variables: 最终变量绑定
        """
        # 创建执行上下文
        context = ToolContext(
            indexer=self.indexer,
            original_question=original_question,
            variables=variables.copy(),
            all_results={},
            date=date,
        )

        result = {
            "success": False,
            "data": None,
            "raw_answer": None,
            "query_steps": [],
            "entities": [],
            "variables": variables,
            "tool_results": {},
        }

        # 检查模板格式
        if template.uses_new_format():
            # 新格式：执行 tool_calls
            return self._execute_tool_calls(template, variables, context)
        else:
            # 旧格式：执行 query_steps（兼容模式）
            return self._execute_query_steps(template, variables, context)

    def _execute_tool_calls(
        self,
        template: ThoughtTemplate,
        variables: dict,
        context: ToolContext,
    ) -> dict:
        """执行新格式的工具调用序列"""
        result = {
            "success": True,
            "data": None,
            "raw_answer": None,
            "query_steps": [],
            "entities": [],
            "variables": variables,
            "tool_results": {},
            "early_return": False,  # 是否提前返回
        }

        for i, tool_call in enumerate(template.tool_calls):
            # 对于非第一个工具，确保 previous_result 已设置
            if i > 0 and context.previous_result is None:
                # 尝试从 all_results 中获取上一个工具的结果
                prev_tool = template.tool_calls[i - 1]
                if prev_tool.save_as and prev_tool.save_as in context.all_results:
                    context.previous_result = context.all_results[prev_tool.save_as]

            # 检查是否是条件检查工具
            if tool_call.is_condition_check():
                condition_result = self._execute_condition_check(tool_call, variables, context)
                result["query_steps"].append(condition_result["step"])

                if condition_result["triggered"]:
                    # 条件触发，提前返回
                    result["early_return"] = True
                    result["raw_answer"] = condition_result["return_value"]
                    result["data"] = condition_result["return_value"]
                    result["success"] = True
                    logger.info(f"条件检查触发，提前返回: {condition_result['return_value'][:50]}...")
                    break
                continue

            # 执行工具
            tool_result = self.execute_tool(tool_call, variables, context)

            # 记录步骤
            result["query_steps"].append({
                "tool_id": tool_call.tool_id,
                "description": tool_call.description,
                "success": tool_result.success,
                "summary": tool_result.summary,
            })

            # 记录结果
            result["tool_results"][tool_call.tool_id] = tool_result

            # 更新上下文
            context.previous_result = tool_result

            if tool_result.success:
                result["data"] = tool_result.data

                # 记录实体
                if tool_result.metadata.get("entity_type"):
                    result["entities"].append({
                        "type": tool_result.metadata["entity_type"],
                        "data": tool_result.data,
                    })

                # 如果指定了提取字段，作为原始答案
                if tool_call.extract_to:
                    result["raw_answer"] = variables.get(tool_call.extract_to)
                # 如果是 extract_field 工具，将结果作为原始答案
                elif tool_call.tool_id == "extract_field" and tool_call.save_as:
                    result["raw_answer"] = variables.get(tool_call.save_as)
            else:
                # 工具执行失败，继续执行（不中断）
                logger.warning(f"工具 {tool_call.tool_id} 执行失败: {tool_result.error}")
                result["success"] = False

        return result

    def _execute_condition_check(
        self,
        tool_call: ToolCall,
        variables: dict,
        context: ToolContext,
    ) -> dict:
        """
        执行条件检查

        Args:
            tool_call: 包含条件的工具调用
            variables: 变量字典
            context: 执行上下文

        Returns:
            {
                "triggered": bool,  # 条件是否触发
                "return_value": str,  # 触发时的返回值
                "step": dict,  # 步骤记录
            }
        """
        condition = tool_call.condition
        triggered = False
        return_value = ""

        # 解析条件表达式
        # 格式: {variable.field} == value 或 {variable.field} != value
        import re

        # 匹配条件: {xxx} == yyy 或 {xxx} != yyy
        match_equal = re.match(r'\{([^}]+)\}\s*==\s*(.+)', condition)
        match_not_equal = re.match(r'\{([^}]+)\}\s*!=\s*(.+)', condition)

        if match_equal:
            var_path = match_equal.group(1)  # 如 "schedule_status.is_rest"
            expected_value = match_equal.group(2).strip().strip('"\'')

            # 获取变量值
            actual_value = self._resolve_variable_path(var_path, variables)

            # 比较（处理 true/false 字符串）
            if isinstance(actual_value, bool):
                expected_bool = expected_value.lower() == "true"
                triggered = actual_value == expected_bool
            else:
                triggered = str(actual_value).lower() == expected_value.lower()

        elif match_not_equal:
            var_path = match_not_equal.group(1)
            expected_value = match_not_equal.group(2).strip().strip('"\'')

            actual_value = self._resolve_variable_path(var_path, variables)

            if isinstance(actual_value, bool):
                expected_bool = expected_value.lower() == "true"
                triggered = actual_value != expected_bool
            else:
                triggered = str(actual_value).lower() != expected_value.lower()

        if triggered:
            return_value = tool_call.get_return_value(variables)

        step = {
            "tool_id": "_condition_check",
            "description": tool_call.description or "条件检查",
            "success": True,
            "summary": f"条件: {condition}, 触发: {triggered}",
        }

        return {
            "triggered": triggered,
            "return_value": return_value,
            "step": step,
        }

    def _resolve_variable_path(self, path: str, variables: dict) -> Any:
        """
        解析变量路径，获取变量值

        Args:
            path: 变量路径，如 "schedule_status.is_rest"
            variables: 变量字典

        Returns:
            变量值
        """
        parts = path.split(".")
        value = variables.get(parts[0])

        for part in parts[1:]:
            if isinstance(value, dict):
                value = value.get(part)
            else:
                return None

        return value

    def _execute_query_steps(
        self,
        template: ThoughtTemplate,
        variables: dict,
        context: ToolContext,
    ) -> dict:
        """执行旧格式的查询步骤（兼容模式）"""
        result = {
            "success": True,
            "data": None,
            "raw_answer": None,
            "query_steps": [],
            "entities": [],
            "variables": variables,
        }

        current_data = None

        for step in template.query_steps:
            step_result = self._execute_legacy_step(step, variables, current_data, context)
            result["query_steps"].append({
                "action": step.action,
                "description": step.description,
                "result": step_result.get("summary", ""),
            })

            if step_result.get("data"):
                current_data = step_result["data"]
                result["data"] = current_data

            if step_result.get("entity"):
                result["entities"].append(step_result["entity"])

            if step.action == "extract" and step_result.get("answer") is not None:
                result["raw_answer"] = step_result["answer"]

            if step.action == "query" and step_result.get("not_found"):
                result["success"] = False

        return result

    def _execute_legacy_step(
        self,
        step: Any,  # QueryStep
        variables: dict,
        current_data: dict | None,
        context: ToolContext,
    ) -> dict:
        """执行旧格式的单个步骤"""
        result = {"data": None, "entity": None, "summary": "", "answer": None, "not_found": False}

        if step.action == "query":
            entity_type = step.entity_type
            field_name = step.field_name
            field_value = step.field_value

            # 替换变量
            if field_value and field_value.startswith("{") and field_value.endswith("}"):
                var_name = field_value[1:-1]
                field_value = variables.get(var_name, "")

            if entity_type == "driver":
                if field_name == "driverName":
                    drivers = self.indexer.query("driver")
                    driver = next((d for d in drivers if d.get("fields", {}).get("driverName") == field_value), None)
                elif field_name == "driverCode":
                    drivers = self.indexer.query("driver", "driverCode", field_value)
                    driver = drivers[0] if drivers else None
                else:
                    drivers = self.indexer.query("driver", field_name, field_value)
                    driver = drivers[0] if drivers else None

                if driver:
                    fields = driver.get("fields", {})
                    result["data"] = fields
                    result["entity"] = {"type": "driver", "name": fields.get("driverName"), "code": fields.get("driverCode")}
                    result["summary"] = f"找到司机: {fields.get('driverName')} ({fields.get('driverCode')})"
                else:
                    result["summary"] = f"未找到司机: {field_value}"
                    result["not_found"] = True

            elif entity_type == "task_block":
                if field_name == "id":
                    blocks = self.indexer.query("task_block", "id", field_value)
                elif field_name == "carrierDriverCode":
                    blocks = self.indexer.query("task_block", "carrierDriverCode", field_value)
                else:
                    blocks = self.indexer.query("task_block", field_name, field_value)

                if blocks:
                    result["data"] = [b.get("fields", {}) for b in blocks]
                    result["entity"] = {"type": "task_block", "count": len(blocks)}
                    result["summary"] = f"找到 {len(blocks)} 个任务块"
                else:
                    result["summary"] = f"未找到任务块: {field_value}"
                    result["not_found"] = True

            elif entity_type == "task":
                tasks = self.indexer.query("task", field_name, field_value)
                if tasks:
                    result["data"] = [t.get("fields", {}) for t in tasks]
                    result["entity"] = {"type": "task", "count": len(tasks)}
                    result["summary"] = f"找到 {len(tasks)} 个任务"
                else:
                    result["summary"] = f"未找到任务: {field_value}"
                    result["not_found"] = True

        elif step.action == "extract":
            if current_data:
                field_name = step.field_name
                value = self._extract_field(current_data, field_name)
                result["data"] = current_data
                result["answer"] = value
                result["summary"] = f"提取 {field_name} = {value}"

        elif step.action == "count":
            if current_data:
                if isinstance(current_data, list):
                    count = len(current_data)
                else:
                    count = 1
                result["data"] = count
                result["answer"] = count
                result["summary"] = f"共 {count} 条记录"

        return result

    def _resolve_params(self, params: dict[str, str], variables: dict, context: ToolContext) -> dict:
        """
        解析参数，替换变量占位符

        支持格式:
        - {variable_name}: 从 variables 中替换
        - $previous: 上一步结果
        - $previous.field: 上一步结果的字段

        Returns:
            解析后的参数字典。如果必需变量缺失，返回的字典会包含 '_missing_vars' 键。
        """
        resolved = {}
        missing_vars = []

        for key, value in params.items():
            if isinstance(value, str):
                # 变量占位符 {xxx}
                match = re.match(r'\{(\w+)\}', value)
                if match:
                    var_name = match.group(1)
                    if var_name in variables and variables[var_name] is not None:
                        resolved[key] = variables[var_name]
                    else:
                        # 变量缺失，记录并保留占位符
                        missing_vars.append(var_name)
                        resolved[key] = None
                # 上一步结果引用
                elif value.startswith("$previous"):
                    if context.previous_result:
                        if value == "$previous":
                            resolved[key] = context.previous_result.data
                        elif value.startswith("$previous."):
                            field_path = value[10:]  # 去掉 "$previous."
                            resolved[key] = self._extract_field(context.previous_result.data, field_path)
                        else:
                            resolved[key] = value
                    else:
                        resolved[key] = value
                else:
                    resolved[key] = value
            else:
                resolved[key] = value

        # 标记缺失的变量
        if missing_vars:
            resolved['_missing_vars'] = missing_vars

        return resolved

    def _extract_field(self, data: Any, path: str) -> Any:
        """从数据中提取嵌套字段"""
        if not data or not path:
            return None

        parts = path.split(".")
        value = data

        for part in parts:
            if isinstance(value, dict):
                value = value.get(part)
            elif isinstance(value, list) and value:
                # 如果是列表，取第一个元素
                value = value[0].get(part) if isinstance(value[0], dict) else None
            else:
                return None

        return value
