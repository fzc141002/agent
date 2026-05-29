"""
思维模板数据模型 — 论文格式

模板结构:
  - template_id: 唯一标识
  - template_name: 模板名称 (LLM 选择依据)
  - description: 模板描述 (LLM 选择依据)
  - target_source: 查询目标实体类型
  - query_steps: 查询步骤 (抽象的步骤模板)
  - input_vars: 输入变量
  - output_var: 输出字段
  - examples: 示例问题列表
  - score/hit_count/miss_count: 统计信息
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
class QueryStep:
    """查询步骤"""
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


@dataclass
class ThoughtTemplate:
    """
    思维模板 — 论文格式

    LLM 选择模板依据:
      - template_name: 简短名称
      - description: 详细描述
      - examples: 示例问题

    执行查询依据:
      - query_steps: 抽象的查询步骤列表
      - input_vars: 需要的输入变量
      - output_var: 输出字段
    """
    template_id: str = field(default_factory=lambda: f"TID_{uuid.uuid4().hex[:6]}")
    template_name: str = ""              # 模板名称 (LLM选择)
    description: str = ""                # 模板描述 (LLM选择)
    target_source: str = ""              # 查询目标实体类型
    query_steps: list[QueryStep] = field(default_factory=list)  # 查询步骤 (抽象)
    input_vars: list[str] = field(default_factory=list)         # 输入变量
    output_var: str = ""                 # 输出字段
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

    # ---- 序列化 ----

    def to_dict(self) -> dict:
        """序列化为可持久化的字典"""
        return {
            "template_id": self.template_id,
            "template_name": self.template_name,
            "description": self.description,
            "target_source": self.target_source,
            "query_steps": [s.to_dict() for s in self.query_steps],
            "input_vars": self.input_vars,
            "output_var": self.output_var,
            "examples": self.examples,
            "score": self.score,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ThoughtTemplate:
        """从字典反序列化"""
        query_steps = [QueryStep.from_dict(s) for s in d.get("query_steps", [])]
        # 兼容旧格式 reason_flow
        if not query_steps and "reason_flow" in d:
            query_steps = cls._convert_reason_flow(d["reason_flow"])

        return cls(
            template_id=d.get("template_id", f"TID_{uuid.uuid4().hex[:6]}"),
            template_name=d.get("template_name", ""),
            description=d.get("description", ""),
            target_source=d.get("target_source", ""),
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
        )

    @staticmethod
    def _convert_reason_flow(reason_flow: list[str]) -> list[QueryStep]:
        """将旧的 reason_flow 格式转换为 query_steps"""
        steps = []
        for rf in reason_flow:
            # 简单转换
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