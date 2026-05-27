"""
思维模板数据模型 — 扩展版 (含 target_source / input_vars / output_var)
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
class ThoughtTemplate:
    """
    思维模板 — 论文模板结构的扩展版

    相比论文原始结构，增加了:
      - target_source: 指定查询目标文本分区
      - input_vars: 依赖的上游输出变量
      - output_var: 本模板产出的中间变量
    """
    template_id: str = field(default_factory=lambda: f"TID_{uuid.uuid4().hex[:6]}")
    template_name: str = ""
    description: str = ""
    target_source: str = ""          # 查询目标分区
    reason_flow: list[str] = field(default_factory=list)
    input_vars: list[str] = field(default_factory=list)
    output_var: str = ""
    example: dict[str, Any] = field(default_factory=dict)

    # ---- 来源信息 (用于追踪) ----
    source_question: str = ""        # 来源问题
    source_answer: str = ""          # 来源答案
    created_at: str = ""             # 创建时间

    # ---- 运行时状态 (非持久化) ----
    score: float = 0.0               # F(t_i) 聚合分数
    hit_count: int = 0               # 命中次数
    miss_count: int = 0              # 失误次数
    decision: TemplateDecision | None = None  # 当前更新决策
    feedback: str = ""               # 文本梯度反馈

    # ---- 序列化 ----

    def to_dict(self) -> dict:
        """序列化为可持久化的字典 (排除运行时状态)"""
        return {
            "template_id": self.template_id,
            "template_name": self.template_name,
            "description": self.description,
            "target_source": self.target_source,
            "reason_flow": self.reason_flow,
            "input_vars": self.input_vars,
            "output_var": self.output_var,
            "example": self.example,
            "score": self.score,
            "hit_count": self.hit_count,
            "miss_count": self.miss_count,
        }

    @classmethod
    def from_dict(cls, d: dict) -> ThoughtTemplate:
        """从字典反序列化"""
        return cls(
            template_id=d.get("template_id", f"TID_{uuid.uuid4().hex[:6]}"),
            template_name=d.get("template_name", ""),
            description=d.get("description", ""),
            target_source=d.get("target_source", ""),
            reason_flow=d.get("reason_flow", []),
            input_vars=d.get("input_vars", []),
            output_var=d.get("output_var", ""),
            example=d.get("example", {}),
            source_question=d.get("source_question", ""),
            source_answer=d.get("source_answer", ""),
            created_at=d.get("created_at", ""),
            score=d.get("score", 0.0),
            hit_count=d.get("hit_count", 0),
            miss_count=d.get("miss_count", 0),
        )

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