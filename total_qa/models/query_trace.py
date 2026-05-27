"""
查询轨迹数据模型 — 记录人工链路和 Agent 自动探索的查询过程
"""
from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any


@dataclass
class TraceStep:
    """
    查询轨迹的单步记录

    对应 Agent 或人工在文本库中查询一步的结果。
    """
    step: int = 0                          # 步骤序号 (从 1 开始)
    sub_query: str = ""                    # 当前步的子查询
    target_source: str = ""                # 查询目标分区
    retrieved_chunk_ids: list[str] = field(default_factory=list)  # 检索到的 chunk ID
    evidence: str = ""                     # 从文档中提取的证据文本
    intermediate_answer: str = ""          # 中间答案
    output_var: str = ""                   # 产出变量名
    input_vars: list[str] = field(default_factory=list)  # 依赖的输入变量

    def to_dict(self) -> dict:
        return {
            "step": self.step,
            "sub_query": self.sub_query,
            "target_source": self.target_source,
            "retrieved_chunk_ids": self.retrieved_chunk_ids,
            "evidence": self.evidence,
            "intermediate_answer": self.intermediate_answer,
            "output_var": self.output_var,
            "input_vars": self.input_vars,
        }

    @classmethod
    def from_dict(cls, d: dict) -> TraceStep:
        return cls(
            step=d.get("step", 0),
            sub_query=d.get("sub_query", ""),
            target_source=d.get("target_source", ""),
            retrieved_chunk_ids=d.get("retrieved_chunk_ids", []),
            evidence=d.get("evidence", ""),
            intermediate_answer=d.get("intermediate_answer", ""),
            output_var=d.get("output_var", ""),
            input_vars=d.get("input_vars", []),
        )


@dataclass
class QueryTrace:
    """
    完整的查询轨迹

    记录一次多跳查询的全部步骤，包含：
    - 原始问题
    - 分步查询轨迹
    - 最终答案
    - 来源 (人工 / Agent)
    """
    trace_id: str = field(default_factory=lambda: f"TRACE_{uuid.uuid4().hex[:8]}")
    query: str = ""                        # 原始问题
    steps: list[TraceStep] = field(default_factory=list)
    final_answer: str = ""                 # 最终答案
    source: str = "human"                  # "human" 或 "agent"
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "query": self.query,
            "steps": [s.to_dict() for s in self.steps],
            "final_answer": self.final_answer,
            "source": self.source,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, d: dict) -> QueryTrace:
        return cls(
            trace_id=d.get("trace_id", f"TRACE_{uuid.uuid4().hex[:8]}"),
            query=d.get("query", ""),
            steps=[TraceStep.from_dict(s) for s in d.get("steps", [])],
            final_answer=d.get("final_answer", ""),
            source=d.get("source", "human"),
            metadata=d.get("metadata", {}),
        )


@dataclass
class HumanChain:
    """
    人工问题链路 — 领域专家提供的 "问题 → 步骤链 → 答案" 三元组

    这是最原始的输入，用于冷启动模板构建。
    """
    chain_id: str = field(default_factory=lambda: f"HC_{uuid.uuid4().hex[:6]}")
    query: str = ""                        # 问题
    steps: list[dict[str, str]] = field(default_factory=list)
    # 每个步骤: {"sub_query": str, "target_source": str, "action": str}
    answer: str = ""                       # 答案

    def to_trace(self) -> QueryTrace:
        """将人工链路转换为标准 QueryTrace 格式"""
        trace_steps = []
        for i, s in enumerate(self.steps, 1):
            trace_steps.append(TraceStep(
                step=i,
                sub_query=s.get("sub_query", ""),
                target_source=s.get("target_source", ""),
                evidence="",
                intermediate_answer="",
                output_var=s.get("output_var", f"var_{i}"),
                input_vars=s.get("input_vars", []),
            ))
        return QueryTrace(
            query=self.query,
            steps=trace_steps,
            final_answer=self.answer,
            source="human",
        )

    def to_dict(self) -> dict:
        return {
            "chain_id": self.chain_id,
            "query": self.query,
            "steps": self.steps,
            "answer": self.answer,
        }

    @classmethod
    def from_dict(cls, d: dict) -> HumanChain:
        return cls(
            chain_id=d.get("chain_id", f"HC_{uuid.uuid4().hex[:6]}"),
            query=d.get("query", ""),
            steps=d.get("steps", []),
            answer=d.get("answer", ""),
        )