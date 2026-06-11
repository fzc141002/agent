"""
思维模板数据模型 — 新架构

模板结构:
  - template_id: 唯一标识
  - template_name: 模板名称 (LLM 选择依据)
  - description: 模板描述 (LLM 选择依据)
  - thought_pattern: 思维模式描述（"如何思考"）
  - tool_calls: 工具调用序列（引用原子工具）
  - input_vars: 输入变量
  - output_var: 输出字段
  - examples: 示例问题列表
  - score/hit_count/miss_count: 统计信息

新架构设计:
  1. 原子工具层 (Meta Tools): 独立的数据操作单元
  2. 思维模板层 (Thought Templates): 描述"如何思考"，引用工具
  3. 执行引擎: 按模板调用工具，组织结果
"""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class TemplateDecision(Enum):
    """模板更新决策"""
    KEEP = "KEEP"
    FIX = "FIX"
    ADD = "ADD"
    DISCARD = "DISCARD"


@dataclass
class ToolCall:
    """
    工具调用定义

    描述模板中需要调用的工具及其参数。
    支持条件执行，可以在特定条件下跳过或提前返回。
    """
    tool_id: str                          # 工具ID（引用原子工具）
    params: dict[str, str] = field(default_factory=dict)  # 参数映射（支持变量占位符）
    description: str = ""                  # 调用描述
    # 结果处理
    save_as: str = ""                      # 将结果保存为变量名
    extract_to: str = ""                   # 提取结果中的字段到输出

    # 条件执行（用于 _condition_check 或普通工具）
    condition: str = ""                    # 执行条件，如 "{schedule_status.is_rest} == true"
    on_condition_met: str = ""             # 条件满足时的行为: "skip" | "return"
    return_value: str = ""                 # 提前返回时的返回值模板

    def to_dict(self) -> dict:
        result = {
            "tool_id": self.tool_id,
            "params": self.params,
            "description": self.description,
            "save_as": self.save_as,
            "extract_to": self.extract_to,
        }
        # 只在有条件时添加条件字段
        if self.condition:
            result["condition"] = self.condition
            result["on_condition_met"] = self.on_condition_met
            result["return_value"] = self.return_value
        return result

    @classmethod
    def from_dict(cls, d: dict) -> ToolCall:
        return cls(
            tool_id=d.get("tool_id", ""),
            params=d.get("params", {}),
            description=d.get("description", ""),
            save_as=d.get("save_as", ""),
            extract_to=d.get("extract_to", ""),
            condition=d.get("condition", ""),
            on_condition_met=d.get("on_condition_met", ""),
            return_value=d.get("return_value", ""),
        )

    def is_condition_check(self) -> bool:
        """是否是条件检查工具"""
        return self.tool_id == "_condition_check" or bool(self.condition)

    def get_return_value(self, variables: dict) -> str:
        """
        获取返回值，替换变量占位符

        Args:
            variables: 变量字典

        Returns:
            替换后的返回值
        """
        result = self.return_value
        for key, value in variables.items():
            placeholder = "{" + key + "}"
            if placeholder in result:
                result = result.replace(placeholder, str(value) if value else "")
        return result


@dataclass
class ThoughtPattern:
    """
    思维模式 — 描述"如何思考"

    基于 ToTAL 论文，思维模板应该描述推理模式，
    而非具体的数据查询步骤。
    """
    scenario: str = ""          # 适用场景
    reasoning_steps: list[str] = field(default_factory=list)  # 推理步骤描述
    data_needs: list[str] = field(default_factory=list)       # 需要的数据
    expected_output: str = ""   # 期望输出

    def to_dict(self) -> dict:
        return {
            "scenario": self.scenario,
            "reasoning_steps": self.reasoning_steps,
            "data_needs": self.data_needs,
            "expected_output": self.expected_output,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ThoughtPattern:
        return cls(
            scenario=d.get("scenario", ""),
            reasoning_steps=d.get("reasoning_steps", []),
            data_needs=d.get("data_needs", []),
            expected_output=d.get("expected_output", ""),
        )


@dataclass
class ThoughtTemplate:
    """
    思维模板 — 新架构

    LLM 选择模板依据:
      - template_name: 简短名称
      - description: 详细描述
      - thought_pattern: 思维模式（如何思考这个问题）
      - examples: 示例问题

    执行查询依据:
      - tool_calls: 工具调用序列（引用原子工具）
      - input_vars: 需要的输入变量
      - output_var: 输出字段
    """
    template_id: str = field(default_factory=lambda: f"TID_{uuid.uuid4().hex[:6]}")
    template_name: str = ""              # 模板名称 (LLM选择)
    description: str = ""                # 模板描述 (LLM选择)

    # 思维模式
    thought_pattern: ThoughtPattern = field(default_factory=ThoughtPattern)

    # 工具调用序列（替代原来的 query_steps）
    tool_calls: list[ToolCall] = field(default_factory=list)

    # 输入输出
    input_vars: list[str] = field(default_factory=list)         # 输入变量
    output_var: str = ""                 # 输出字段

    # 示例
    examples: list[str] = field(default_factory=list)           # 示例问题

    # ---- 统计信息 ----
    score: float = 0.0                   # score = hit_count - miss_count
    hit_count: int = 0                   # 命中次数
    miss_count: int = 0                  # 失误次数

    # ---- 来源信息 (用于追踪) ----
    source_question: str = ""            # 来源问题
    source_answer: str = ""              # 来源答案
    created_at: str = ""                 # 创建时间

    # ---- 运行时状态 ----
    decision: TemplateDecision | None = None
    feedback: str = ""

    # ---- 兼容旧格式 ----
    # 以下字段用于向后兼容，新代码不应使用
    target_source: str = ""              # 查询目标实体类型（旧格式）
    query_steps: list[QueryStep] = field(default_factory=list)  # 旧格式查询步骤

    # ---- 序列化 ----

    def to_dict(self) -> dict:
        """序列化为可持久化的字典"""
        result = {
            "template_id": self.template_id,
            "template_name": self.template_name,
            "description": self.description,
            "input_vars": self.input_vars,
            "output_var": self.output_var,
            "examples": self.examples,
            "score": self.score,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
        }

        # 新格式
        if self.tool_calls:
            result["tool_calls"] = [tc.to_dict() for tc in self.tool_calls]
            result["thought_pattern"] = self.thought_pattern.to_dict()

        # 兼容旧格式
        if self.query_steps:
            result["query_steps"] = [s.to_dict() for s in self.query_steps]
            result["target_source"] = self.target_source

        return result

    @classmethod
    def from_dict(cls, d: dict) -> ThoughtTemplate:
        """从字典反序列化"""
        # 解析工具调用（新格式）
        tool_calls = [ToolCall.from_dict(tc) for tc in d.get("tool_calls", [])]

        # 解析思维模式（新格式）
        thought_pattern = ThoughtPattern.from_dict(d.get("thought_pattern", {}))

        # 解析查询步骤（旧格式兼容）
        query_steps = [QueryStep.from_dict(s) for s in d.get("query_steps", [])]
        if not query_steps and "reason_flow" in d:
            query_steps = cls._convert_reason_flow(d["reason_flow"])

        return cls(
            template_id=d.get("template_id", f"TID_{uuid.uuid4().hex[:6]}"),
            template_name=d.get("template_name", ""),
            description=d.get("description", ""),
            thought_pattern=thought_pattern,
            tool_calls=tool_calls,
            query_steps=query_steps,
            input_vars=d.get("input_vars", []),
            output_var=d.get("output_var", ""),
            examples=d.get("examples", d.get("example", {}).get("questions", [])),
            source_question=d.get("source_question", ""),
            source_answer=d.get("source_answer", ""),
            created_at=d.get("created_at", ""),
            score=d.get("score", 0.0),
            hit_count=d.get("hit_count", 0),
            miss_count=d.get("miss_count", 0),
            target_source=d.get("target_source", ""),
        )

    @staticmethod
    def _convert_reason_flow(reason_flow: list[str]) -> list[QueryStep]:
        """将旧的 reason_flow 格式转换为 query_steps"""
        steps = []
        for rf in reason_flow:
            if "查询" in rf:
                steps.append(QueryStep(action="query", description=rf))
            elif "获取" in rf or "提取" in rf:
                steps.append(QueryStep(action="extract", description=rf))
            else:
                steps.append(QueryStep(action="other", description=rf))
        return steps

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=2)

    @classmethod
    def from_json(cls, s: str) -> ThoughtTemplate:
        return cls.from_dict(json.loads(s))

    @property
    def score_rate(self) -> float:
        """命中率 = hit / (hit + miss)"""
        total = self.hit_count + self.miss_count
        return self.hit_count / total if total > 0 else 0.0

    def __repr__(self) -> str:
        return (
            f"ThoughtTemplate(id={self.template_id}, name={self.template_name}, "
            f"score={self.score:.3f}, hit/miss={self.hit_count}/{self.miss_count})"
        )

    def uses_new_format(self) -> bool:
        """是否使用新格式（tool_calls）"""
        return len(self.tool_calls) > 0

    def migrate_to_new_format(self) -> None:
        """
        将旧格式（query_steps）迁移到新格式（tool_calls）

        这是一个有损转换，因为旧格式信息不如新格式丰富
        """
        if self.tool_calls:
            return  # 已经是新格式

        for step in self.query_steps:
            tool_call = self._convert_step_to_tool_call(step)
            if tool_call:
                self.tool_calls.append(tool_call)

        # 设置思维模式
        self.thought_pattern = ThoughtPattern(
            scenario=self.description,
            reasoning_steps=[s.description for s in self.query_steps],
            data_needs=[s.entity_type for s in self.query_steps if s.entity_type],
        )

    def _convert_step_to_tool_call(self, step: QueryStep) -> ToolCall | None:
        """将旧的 QueryStep 转换为 ToolCall"""
        if step.action == "query":
            # 根据实体类型和字段名推断工具
            if step.entity_type == "driver":
                if step.field_name == "driverName":
                    return ToolCall(
                        tool_id="query_driver_by_name",
                        params={"driverName": step.field_value},
                        description=step.description,
                    )
                elif step.field_name == "driverCode":
                    return ToolCall(
                        tool_id="query_driver_by_code",
                        params={"driverCode": step.field_value},
                        description=step.description,
                    )
            elif step.entity_type == "task_block":
                if step.field_name == "carrierDriverCode":
                    return ToolCall(
                        tool_id="query_task_blocks_by_driver",
                        params={"driverCode": step.field_value},
                        description=step.description,
                    )
                elif step.field_name == "id":
                    return ToolCall(
                        tool_id="query_task_block_by_id",
                        params={"blockId": step.field_value},
                        description=step.description,
                    )
            elif step.entity_type == "task":
                return ToolCall(
                    tool_id="query_tasks_by_driver",
                    params={"driverCode": step.field_value},
                    description=step.description,
                )

        elif step.action == "extract":
            return ToolCall(
                tool_id="extract_field",
                params={"fieldPath": step.field_name},
                description=step.description,
                extract_to=self.output_var,
            )

        elif step.action == "count":
            return ToolCall(
                tool_id="count_records",
                params={},
                description=step.description,
            )

        return None


@dataclass
class QueryStep:
    """
    查询步骤 — 旧格式，保留用于兼容

    新代码应使用 ToolCall
    """
    action: str                    # 动作类型: query, extract, aggregate
    entity_type: str = ""          # 实体类型
    field_name: str = ""           # 字段名
    field_value: str = ""          # 字段值 (变量占位符，如 {driverName})
    description: str = ""          # 步骤描述

    def to_dict(self) -> dict:
        return {
            "action": self.action,
            "entity_type": self.entity_type,
            "field_name": self.field_name,
            "field_value": self.field_value,
            "description": self.description,
        }

    @classmethod
    def from_dict(cls, d: dict) -> QueryStep:
        return cls(
            action=d.get("action", ""),
            entity_type=d.get("entity_type", ""),
            field_name=d.get("field_name", ""),
            field_value=d.get("field_value", ""),
            description=d.get("description", ""),
        )
