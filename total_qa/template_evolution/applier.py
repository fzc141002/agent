"""
操作应用器

将增量操作应用到模板，生成新版本的模板。

核心功能:
1. 按顺序应用多个操作
2. 保持模板结构完整性
3. 支持回滚
"""
from __future__ import annotations

import copy
import logging
from dataclasses import dataclass, field
from typing import Any

from total_qa.template_evolution.operations import (
    TemplateOperation,
    TemplateOperationType,
)

logger = logging.getLogger(__name__)


@dataclass
class ApplyResult:
    """操作应用结果"""
    success: bool
    template: dict | None = None
    error: str = ""
    applied_operations: list[TemplateOperation] = field(default_factory=list)
    # 快照，用于回滚
    original_template: dict | None = None


class OperationApplier:
    """
    操作应用器

    将增量操作应用到模板，生成新模板。
    """

    def __init__(self):
        self._snapshots: list[dict] = []

    def apply(
        self,
        template: dict,
        operations: list[TemplateOperation],
    ) -> ApplyResult:
        """
        应用操作列表到模板

        Args:
            template: 原始模板（dict 格式）
            operations: 操作列表

        Returns:
            ApplyResult: 应用结果
        """
        # 深拷贝原始模板
        original_template = copy.deepcopy(template)
        new_template = copy.deepcopy(template)

        # 保存快照
        self._snapshots.append(copy.deepcopy(new_template))

        applied = []

        # 按位置排序（从后往前应用，避免位置偏移问题）
        # 但对于 ADD 操作，需要按位置正序插入
        sorted_ops = self._sort_operations(operations)

        for op in sorted_ops:
            try:
                new_template = self._apply_single(new_template, op)
                applied.append(op)
                # 保存快照
                self._snapshots.append(copy.deepcopy(new_template))
                logger.debug(f"应用操作成功: {op.action.value} at position {op.position}")
            except Exception as e:
                logger.error(f"应用操作失败: {op.action.value}, 错误: {e}")
                return ApplyResult(
                    success=False,
                    template=new_template,
                    error=f"操作应用失败: {e}",
                    applied_operations=applied,
                    original_template=original_template,
                )

        return ApplyResult(
            success=True,
            template=new_template,
            applied_operations=applied,
            original_template=original_template,
        )

    def _sort_operations(self, operations: list[TemplateOperation]) -> list[TemplateOperation]:
        """
        排序操作

        规则:
        - REMOVE 和 MODIFY: 从后往前执行（避免位置偏移）
        - ADD: 按位置正序执行
        - 先执行 REMOVE，再 MODIFY，最后 ADD
        """
        removes = []
        modifies = []
        adds = []
        others = []

        for op in operations:
            if op.action == TemplateOperationType.REMOVE_TOOL:
                removes.append(op)
            elif op.action == TemplateOperationType.MODIFY_TOOL:
                modifies.append(op)
            elif op.action in (TemplateOperationType.ADD_TOOL, TemplateOperationType.ADD_CONDITION):
                adds.append(op)
            else:
                others.append(op)

        # REMOVE 从大到小排序（先删后面的）
        removes.sort(key=lambda x: x.position, reverse=True)
        # MODIFY 从大到小排序
        modifies.sort(key=lambda x: x.position, reverse=True)
        # ADD 从小到大排序
        adds.sort(key=lambda x: x.position)

        return removes + modifies + adds + others

    def _apply_single(self, template: dict, op: TemplateOperation) -> dict:
        """应用单个操作"""
        if op.action == TemplateOperationType.ADD_TOOL:
            return self._apply_add_tool(template, op)
        elif op.action == TemplateOperationType.REMOVE_TOOL:
            return self._apply_remove_tool(template, op)
        elif op.action == TemplateOperationType.MODIFY_TOOL:
            return self._apply_modify_tool(template, op)
        elif op.action == TemplateOperationType.ADD_CONDITION:
            return self._apply_add_condition(template, op)
        elif op.action == TemplateOperationType.UPDATE_THOUGHT:
            return self._apply_update_thought(template, op)
        else:
            raise ValueError(f"未知操作类型: {op.action}")

    def _apply_add_tool(self, template: dict, op: TemplateOperation) -> dict:
        """应用 ADD_TOOL 操作"""
        if not op.tool_call:
            raise ValueError("ADD_TOOL 操作缺少 tool_call")

        tool_calls = template.get("tool_calls", [])
        if not isinstance(tool_calls, list):
            tool_calls = []

        # 验证 position
        if op.position < 0:
            op.position = 0
        elif op.position > len(tool_calls):
            op.position = len(tool_calls)

        # 插入工具调用
        tool_calls.insert(op.position, op.tool_call)
        template["tool_calls"] = tool_calls

        logger.info(f"在位置 {op.position} 插入工具: {op.tool_call.get('tool_id')}")
        return template

    def _apply_remove_tool(self, template: dict, op: TemplateOperation) -> dict:
        """应用 REMOVE_TOOL 操作"""
        tool_calls = template.get("tool_calls", [])
        if not isinstance(tool_calls, list):
            raise ValueError("模板没有 tool_calls 字段")

        if op.position < 0 or op.position >= len(tool_calls):
            raise ValueError(f"无效的 position: {op.position}, tool_calls 长度: {len(tool_calls)}")

        removed = tool_calls.pop(op.position)
        template["tool_calls"] = tool_calls

        logger.info(f"删除位置 {op.position} 的工具: {removed.get('tool_id')}")
        return template

    def _apply_modify_tool(self, template: dict, op: TemplateOperation) -> dict:
        """应用 MODIFY_TOOL 操作"""
        if not op.tool_call:
            raise ValueError("MODIFY_TOOL 操作缺少 tool_call")

        tool_calls = template.get("tool_calls", [])
        if not isinstance(tool_calls, list):
            raise ValueError("模板没有 tool_calls 字段")

        if op.position < 0 or op.position >= len(tool_calls):
            raise ValueError(f"无效的 position: {op.position}, tool_calls 长度: {len(tool_calls)}")

        old_tool = tool_calls[op.position]
        tool_calls[op.position] = op.tool_call
        template["tool_calls"] = tool_calls

        logger.info(f"修改位置 {op.position} 的工具: {old_tool.get('tool_id')} -> {op.tool_call.get('tool_id')}")
        return template

    def _apply_add_condition(self, template: dict, op: TemplateOperation) -> dict:
        """
        应用 ADD_CONDITION 操作

        在指定位置插入一个条件检查工具调用。
        条件检查工具是一个特殊的「虚拟工具」，由执行器识别并处理。
        """
        # 构建条件检查工具调用
        condition_tool = {
            "tool_id": "_condition_check",  # 特殊标记，执行器识别
            "description": op.reason or "条件检查",
            "condition": op.condition,
            "on_condition_met": op.on_condition_met,
            "return_value": op.return_value,
        }

        # 复用 ADD_TOOL 逻辑
        add_op = TemplateOperation(
            action=TemplateOperationType.ADD_TOOL,
            position=op.position,
            tool_call=condition_tool,
            reason=op.reason,
        )

        return self._apply_add_tool(template, add_op)

    def _apply_update_thought(self, template: dict, op: TemplateOperation) -> dict:
        """应用 UPDATE_THOUGHT 操作"""
        thought_pattern = template.get("thought_pattern", {})
        if not isinstance(thought_pattern, dict):
            thought_pattern = {}

        # 更新字段
        for key, value in op.thought_updates.items():
            thought_pattern[key] = value

        template["thought_pattern"] = thought_pattern

        logger.info(f"更新思维模式: {list(op.thought_updates.keys())}")
        return template

    def rollback(self, steps: int = 1) -> dict | None:
        """
        回滚到之前的快照

        Args:
            steps: 回滚步数

        Returns:
            回滚后的模板，如果无法回滚则返回 None
        """
        if len(self._snapshots) <= steps:
            logger.warning("快照不足，无法回滚")
            return None

        # 移除最近的快照
        for _ in range(steps):
            self._snapshots.pop()

        if self._snapshots:
            return self._snapshots[-1]

        return None


def apply_operations(
    template: dict,
    operations: list[TemplateOperation],
) -> ApplyResult:
    """
    便捷函数：应用操作列表到模板

    Args:
        template: 原始模板
        operations: 操作列表

    Returns:
        ApplyResult
    """
    applier = OperationApplier()
    return applier.apply(template, operations)


def apply_single_operation(
    template: dict,
    operation: TemplateOperation,
) -> ApplyResult:
    """
    便捷函数：应用单个操作到模板
    """
    return apply_operations(template, [operation])
