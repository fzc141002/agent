"""
Agent 自动探索 → 模板构建

让 Agent 自动在文本库中探索：
1. 从文本中抽取实体/关系
2. 基于实体关系生成多跳问题
3. 分步查询文本库，记录轨迹
4. 轨迹 → Template Construction → 扩展模板
"""
from __future__ import annotations

import json
import logging
from typing import Any

from total_qa.config import AgentExplorerConfig, TemplateConfig
from total_qa.indexer.retriever import Retriever
from total_qa.llm_client import LLMClient
from total_qa.models.document import Document
from total_qa.models.query_trace import QueryTrace, TraceStep
from total_qa.models.template import ThoughtTemplate
from total_qa.template_builder.human_chain import (
    SYSTEM_PROMPT_CONSTRUCT,
    USER_PROMPT_TEMPLATE,
)

logger = logging.getLogger(__name__)

# ── 实体关系抽取 Prompt ──────────────────────────────────────────────

SYSTEM_PROMPT_EXTRACT = """You are a knowledge extraction expert. Given a text passage, extract entities and their relationships.

Return a JSON object with:
- "entities": list of {"name": str, "type": str}
- "relations": list of {"head": str, "relation": str, "tail": str}

Only extract explicit, factual relationships. Respond only in JSON."""

# ── 多跳问题生成 Prompt ──────────────────────────────────────────────

SYSTEM_PROMPT_GENERATE_Q = """You are an expert at creating complex multi-hop questions. Given entities and their relationships, generate a multi-hop question that requires chaining 2-3 relationships to answer.

Return JSON:
{
  "question": "the multi-hop question",
  "reasoning_steps": [
    {"step": 1, "sub_query": "first sub-question", "relation_used": "relation name"},
    {"step": 2, "sub_query": "second sub-question", "relation_used": "relation name"}
  ],
  "answer": "the final answer"
}

The question should require finding intermediate information before reaching the final answer.
Respond only in JSON."""

# ── Agent 单步推理 Prompt ─────────────────────────────────────────────

SYSTEM_PROMPT_STEP = """You are a reasoning agent. Given a question, the current step to solve, and retrieved evidence, extract the answer for this step.

Return JSON:
{
  "intermediate_answer": "the answer to this step",
  "reasoning": "brief explanation of how you arrived at this answer"
}

Respond only in JSON."""


class AgentExplorer:
    """
    Agent 自动探索器

    流程:
    1. 从文本中抽取实体和关系
    2. 基于实体关系链生成多跳问题
    3. 分步查询文本库，获取证据并记录轨迹
    4. 将轨迹转为模板
    """

    def __init__(
        self,
        llm: LLMClient,
        retriever: Retriever,
        config: AgentExplorerConfig | None = None,
        template_config: TemplateConfig | None = None,
    ):
        self.llm = llm
        self.retriever = retriever
        self.config = config or AgentExplorerConfig()
        self.template_config = template_config or TemplateConfig()

    def explore(
        self, documents: list[Document] | None = None, num_rounds: int | None = None
    ) -> list[ThoughtTemplate]:
        """
        执行自动探索，生成扩展模板

        Args:
            documents: 要探索的文档列表 (None 则使用索引器中的全部文档)
            num_rounds: 探索轮数

        Returns:
            生成的 ThoughtTemplate 列表
        """
        num_rounds = num_rounds or self.config.max_exploration_rounds

        # 获取文档内容
        if documents is None:
            indexer = self.retriever.indexer
            documents = list(indexer.documents.values())

        if not documents:
            logger.warning("没有文档可供探索")
            return []

        all_templates: list[ThoughtTemplate] = []

        for round_idx in range(num_rounds):
            # 选择一个文档作为探索起点
            doc = documents[round_idx % len(documents)]

            # Step 1: 抽取实体关系
            entities, relations = self._extract_knowledge(doc.content)
            if not entities or not relations:
                continue

            # Step 2: 生成多跳问题
            qa = self._generate_question(entities, relations)
            if not qa:
                continue

            # Step 3: 分步查询，记录轨迹
            trace = self._trace_query(qa)
            if not trace or not trace.steps:
                continue

            # Step 4: 轨迹 → 模板
            templates = self._trace_to_templates(trace)
            all_templates.extend(templates)

            if (round_idx + 1) % 10 == 0:
                logger.info(
                    f"探索进度: {round_idx + 1}/{num_rounds}, "
                    f"已生成 {len(all_templates)} 个模板"
                )

        logger.info(
            f"探索完成: {num_rounds} 轮, 生成 {len(all_templates)} 个扩展模板"
        )
        return all_templates

    def _extract_knowledge(
        self, text: str
    ) -> tuple[list[dict], list[dict]]:
        """从文本中抽取实体和关系"""
        # 截取前 2000 字符避免超出 token 限制
        truncated = text[:2000]

        try:
            result = self.llm.chat_json(
                SYSTEM_PROMPT_EXTRACT,
                f"Extract entities and relations from:\n\"\"\"{truncated}\"\"\"",
                temperature=0.1,
            )
        except Exception as e:
            logger.warning(f"实体抽取失败: {e}")
            return [], []

        if isinstance(result, dict):
            return result.get("entities", []), result.get("relations", [])
        return [], []

    def _generate_question(self, entities: list[dict], relations: list[dict]) -> dict | None:
        """基于实体关系生成多跳问题"""
        # 选取有链式关系的实体对
        entities_str = json.dumps(entities[:20], ensure_ascii=False)
        relations_str = json.dumps(relations[:30], ensure_ascii=False)

        try:
            result = self.llm.chat_json(
                SYSTEM_PROMPT_GENERATE_Q,
                f"Entities:\n{entities_str}\n\nRelations:\n{relations_str}",
                temperature=0.5,
            )
        except Exception as e:
            logger.warning(f"问题生成失败: {e}")
            return None

        if isinstance(result, dict) and "question" in result:
            return result
        return None

    def _trace_query(self, qa: dict) -> QueryTrace | None:
        """分步查询文本库，记录轨迹"""
        question = qa.get("question", "")
        reasoning_steps = qa.get("reasoning_steps", [])
        final_answer = qa.get("answer", "")

        if not question or not reasoning_steps:
            return None

        trace_steps: list[TraceStep] = []
        blackboard: dict[str, str] = {}

        for step_info in reasoning_steps:
            step_num = step_info.get("step", len(trace_steps) + 1)
            sub_query = step_info.get("sub_query", "")

            # 用黑板变量替换子查询中的占位符
            for var_name, var_value in blackboard.items():
                sub_query = sub_query.replace(f"{{{var_name}}}", var_value)

            # 检索证据
            try:
                results = self.retriever.retrieve(sub_query, top_k=3)
            except Exception:
                results = []

            evidence_parts = []
            retrieved_ids = []
            for chunk, score in results:
                evidence_parts.append(chunk.content[:300])
                retrieved_ids.append(chunk.chunk_id)
            evidence = "\n---\n".join(evidence_parts)

            # 用 LLM 提取中间答案
            intermediate_answer = ""
            if evidence:
                try:
                    step_result = self.llm.chat_json(
                        SYSTEM_PROMPT_STEP,
                        f"Question: {question}\nCurrent step: {sub_query}\n"
                        f"Evidence:\n{evidence[:1500]}",
                        temperature=0.1,
                    )
                    if isinstance(step_result, dict):
                        intermediate_answer = step_result.get("intermediate_answer", "")
                except Exception:
                    intermediate_answer = ""

            # 更新黑板
            output_var = f"var_{step_num}"
            if intermediate_answer:
                blackboard[output_var] = intermediate_answer

            trace_steps.append(TraceStep(
                step=step_num,
                sub_query=sub_query,
                evidence=evidence[:500],
                intermediate_answer=intermediate_answer,
                output_var=output_var,
                retrieved_chunk_ids=retrieved_ids,
            ))

        return QueryTrace(
            query=question,
            steps=trace_steps,
            final_answer=final_answer,
            source="agent",
        )

    def _trace_to_templates(self, trace: QueryTrace) -> list[ThoughtTemplate]:
        """将查询轨迹转为模板"""
        solution = self._format_trace_solution(trace)

        user_prompt = USER_PROMPT_TEMPLATE.format(
            problem=trace.query,
            solution=solution,
            answer=trace.final_answer,
        )

        try:
            result = self.llm.chat_json(
                SYSTEM_PROMPT_CONSTRUCT, user_prompt, temperature=0.2
            )
        except Exception as e:
            logger.warning(f"轨迹转模板失败: {e}")
            return []

        templates = []
        items = []
        if isinstance(result, list):
            items = result
        elif isinstance(result, dict):
            if "sub_templates" in result:
                items = result["sub_templates"]
            else:
                items = [result]

        for item in items:
            if not isinstance(item, dict):
                continue
            template = ThoughtTemplate(
                template_name=item.get("template_name", ""),
                description=item.get("description", ""),
                target_source="",
                reason_flow=item.get("reason_flow", []),
                input_vars=item.get("input_vars", []),
                output_var=item.get("output_var", ""),
                example=item.get("example", {}),
            )
            templates.append(template)

        return templates[: self.template_config.max_sub_templates_per_chain]

    @staticmethod
    def _format_trace_solution(trace: QueryTrace) -> str:
        """格式化轨迹为 solution 文本"""
        parts = []
        for step in trace.steps:
            parts.append(
                f"Step {step.step}: {step.sub_query}\n"
                f"  Evidence: {step.evidence[:200]}\n"
                f"  Intermediate Answer: {step.intermediate_answer}"
            )
        return "\n".join(parts)