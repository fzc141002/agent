"""
增量操作定义

定义模板的增量修改操作类型，以及 LLM 生成操作的 prompt 模板。

设计原则:
1. 操作类型有限且明确，LLM 只需选择操作类型和填写参数
2. 每个操作只影响模板的局部，不改变整体结构
3. 操作可追溯、可验证
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

logger = logging.getLogger(__name__)


class TemplateOperationType(Enum):
    """模板增量操作类型"""
    ADD_TOOL = "add_tool"           # 在指定位置添加工具调用
    REMOVE_TOOL = "remove_tool"     # 删除指定位置的工具调用
    MODIFY_TOOL = "modify_tool"     # 修改工具调用的参数
    ADD_CONDITION = "add_condition" # 添加条件分支（提前返回）
    UPDATE_THOUGHT = "update_thought"  # 更新思维模式描述


@dataclass
class TemplateOperation:
    """
    模板增量操作

    每个操作描述对模板的一个修改动作。
    """
    action: TemplateOperationType
    position: int = 0                    # 操作位置（tool_calls 中的索引）
    tool_call: dict | None = None        # 新增/修改的工具调用

    # 条件相关（用于 ADD_CONDITION）
    condition: str = ""                  # 条件表达式，如 "{schedule_status.is_rest} == true"
    on_condition_met: str = ""           # 条件满足时的行为: "return"
    return_value: str = ""               # 提前返回时的返回值模板

    # 思维模式更新（用于 UPDATE_THOUGHT）
    thought_updates: dict = field(default_factory=dict)

    # LLM 生成的说明
    reason: str = ""                     # 为什么需要这个操作

    def to_dict(self) -> dict:
        """序列化为字典"""
        result = {
            "action": self.action.value,
            "position": self.position,
            "reason": self.reason,
        }

        if self.tool_call:
            result["tool_call"] = self.tool_call

        if self.condition:
            result["condition"] = self.condition
            result["on_condition_met"] = self.on_condition_met
            result["return_value"] = self.return_value

        if self.thought_updates:
            result["thought_updates"] = self.thought_updates

        return result

    @classmethod
    def from_dict(cls, d: dict) -> TemplateOperation:
        """从字典反序列化"""
        action_str = d.get("action", "add_tool")
        try:
            action = TemplateOperationType(action_str)
        except ValueError:
            action = TemplateOperationType.ADD_TOOL

        return cls(
            action=action,
            position=d.get("position", 0),
            tool_call=d.get("tool_call"),
            condition=d.get("condition", ""),
            on_condition_met=d.get("on_condition_met", ""),
            return_value=d.get("return_value", ""),
            thought_updates=d.get("thought_updates", {}),
            reason=d.get("reason", ""),
        )

    def __repr__(self) -> str:
        if self.action == TemplateOperationType.ADD_CONDITION:
            return f"TemplateOperation({self.action.value}, pos={self.position}, condition='{self.condition[:30]}...')"
        elif self.tool_call:
            tool_id = self.tool_call.get("tool_id", "unknown")
            return f"TemplateOperation({self.action.value}, pos={self.position}, tool={tool_id})"
        return f"TemplateOperation({self.action.value}, pos={self.position})"


class OperationGenerator:
    """
    操作生成器

    调用 LLM 生成增量操作列表。
    """

    # 可用工具列表（从 ToolRegistry 获取，这里预定义用于 prompt）
    AVAILABLE_TOOLS = [
        {"tool_id": "query_driver", "description": "根据司机姓名或编码查询司机信息"},
        {"tool_id": "query_driver_by_code", "description": "根据司机编码查询司机信息"},
        {"tool_id": "query_driver_by_name", "description": "根据司机姓名查询司机信息"},
        {"tool_id": "get_driver_schedule", "description": "获取司机排班状态（白班/夜班/休息等）"},
        {"tool_id": "query_task_blocks_by_driver", "description": "查询司机的任务块列表"},
        {"tool_id": "query_task_block_by_id", "description": "根据ID查询任务块详情"},
        {"tool_id": "query_task_by_proposal_code", "description": "根据任务编码查询任务信息"},
        {"tool_id": "get_mileage_ranking", "description": "获取司机里程排名"},
        {"tool_id": "get_driver_assignment", "description": "获取司机任务分配信息"},
        {"tool_id": "extract_field", "description": "从上一步结果中提取字段值"},
        {"tool_id": "count_records", "description": "统计记录数量"},
    ]

    def __init__(self, llm_client: Any = None):
        """
        初始化

        Args:
            llm_client: LLM 客户端，需要有 chat(system, user) -> str 方法
        """
        self.llm = llm_client

    def generate_operations(
        self,
        template: dict,
        error_analysis: str,
        correct_answer: str,
        question: str,
        wrong_answer: str,
    ) -> list[TemplateOperation]:
        """
        生成增量操作列表

        Args:
            template: 当前模板（dict 格式）
            error_analysis: 错误分析结果
            correct_answer: 正确答案
            question: 原始问题
            wrong_answer: 错误答案

        Returns:
            操作列表
        """
        if not self.llm:
            logger.warning("LLM 客户端未初始化，无法生成操作")
            return []

        prompt = self._build_prompt(template, error_analysis, correct_answer, question, wrong_answer)

        try:
            response = self.llm.chat(
                "你是一个模板优化专家，擅长分析问题并生成精确的修改操作。",
                prompt,
                temperature=0.3
            )

            operations = self._parse_response(response)
            logger.info(f"生成了 {len(operations)} 个操作")
            return operations

        except Exception as e:
            logger.error(f"生成操作失败: {e}")
            return []

    def _build_prompt(
        self,
        template: dict,
        error_analysis: str,
        correct_answer: str,
        question: str,
        wrong_answer: str,
    ) -> str:
        """构建 LLM prompt"""

        # 简化模板显示，只显示关键字段
        template_summary = {
            "template_id": template.get("template_id"),
            "template_name": template.get("template_name"),
            "tool_calls": [
                {
                    "step": i,
                    "tool_id": tc.get("tool_id"),
                    "description": tc.get("description", ""),
                    "save_as": tc.get("save_as", ""),
                }
                for i, tc in enumerate(template.get("tool_calls", []))
            ],
        }

        return f"""## 任务
分析模板错误，生成修改操作（增量修改，而非重写整个模板）。

## 当前模板
{json.dumps(template_summary, ensure_ascii=False, indent=2)}

## 错误分析
{error_analysis}

## 示例
- 问题: {question}
- 错误答案: {wrong_answer[:300]}
- 正确答案: {correct_answer}

## 可用工具
{json.dumps(self.AVAILABLE_TOOLS, ensure_ascii=False, indent=2)}

## 操作类型说明
1. add_tool: 在指定位置插入工具调用
   - position: 插入位置（在哪个步骤之后，0表示第一个位置）
   - tool_call: 要插入的工具调用

2. remove_tool: 删除指定位置的工具调用
   - position: 要删除的工具位置

3. modify_tool: 修改工具调用的参数
   - position: 要修改的工具位置
   - tool_call: 修改后的工具调用（完整替换）

4. add_condition: 添加条件分支（提前返回）
   - position: 条件检查的位置
   - condition: 条件表达式，如 "{{variable.field}} == value"
   - on_condition_met: "return"
   - return_value: 条件满足时的返回值

5. update_thought: 更新思维模式描述
   - thought_updates: {{"reasoning_steps": [...], ...}}

## 输出格式
返回 JSON 数组，每个元素是一个操作：
```json
[
  {{
    "action": "add_condition",
    "position": 2,
    "condition": "{{schedule_status.is_rest}} == true",
    "on_condition_met": "return",
    "return_value": "司机当天休息，未安排任务",
    "reason": "需要在查询任务前检查排班状态"
  }}
]
```

## 重要规则
1. 只输出 JSON 数组，不要其他内容
2. 每个操作必须有 action 和 reason
3. 操作应尽量少，一次只解决一个问题
4. tool_id 必须是可用工具列表中的
5. condition 表达式使用 {{variable}} 格式引用变量

请生成修改操作:"""

    def _parse_response(self, response: str) -> list[TemplateOperation]:
        """解析 LLM 响应为操作列表"""
        try:
            # 提取 JSON 数组
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                operations = []
                for item in data:
                    op = TemplateOperation.from_dict(item)
                    operations.append(op)
                return operations
        except json.JSONDecodeError as e:
            logger.error(f"JSON 解析失败: {e}")

        return []


def create_operation_from_dict(d: dict) -> TemplateOperation:
    """便捷函数：从字典创建操作"""
    return TemplateOperation.from_dict(d)


# 预定义的常用操作模板
class CommonOperations:
    """常用操作模板"""

    @staticmethod
    def add_rest_check(position: int = 2) -> TemplateOperation:
        """添加休息状态检查"""
        return TemplateOperation(
            action=TemplateOperationType.ADD_CONDITION,
            position=position,
            condition="{schedule_status.is_rest} == true",
            on_condition_met="return",
            return_value="司机 {driver} 在当天排班是休息，所以没有安排任务。",
            reason="在继续查询前检查司机是否休息",
        )

    @staticmethod
    def add_schedule_query(position: int = 1) -> TemplateOperation:
        """添加排班查询"""
        return TemplateOperation(
            action=TemplateOperationType.ADD_TOOL,
            position=position,
            tool_call={
                "tool_id": "get_driver_schedule",
                "params": {"driverCode": "{driver}"},
                "description": "获取司机排班状态",
                "save_as": "schedule_status",
            },
            reason="需要获取司机排班状态以判断是否在岗",
        )

    @staticmethod
    def fix_driver_param(position: int) -> TemplateOperation:
        """修复 driver 参数（使用 {driver} 替代具体值）"""
        return TemplateOperation(
            action=TemplateOperationType.MODIFY_TOOL,
            position=position,
            tool_call={
                "tool_id": "query_driver",
                "params": {"driver": "{driver}"},
                "description": "根据司机姓名或编码查询",
                "save_as": "driver_info",
            },
            reason="修正参数，使用变量占位符",
        )
