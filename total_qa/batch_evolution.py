"""
批量模板进化器 — 支持批量问题处理和模板合并

核心功能：
1. 批量处理多个问题，生成模板
2. 自动合并相似模板
3. 支持无答案问题的模板进化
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
from total_qa.models.document import Document
from total_qa.models.query_trace import HumanChain, QueryTrace, TraceStep
from total_qa.models.template import ThoughtTemplate
from total_qa.indexer import PartitionIndexer, Retriever
from total_qa.template_builder import HumanChainBuilder, TemplateMerger
from total_qa.template_updater import TemplateScorer, TextGradientFeedback, TemplateUpdater
from total_qa.question_generator import GeneratedQuestion

logger = logging.getLogger(__name__)


@dataclass
class BatchEvolutionResult:
    """批量进化结果"""
    run_id: str
    questions: list[GeneratedQuestion]
    steps_chains: list[dict] = field(default_factory=list)
    seed_templates: list[ThoughtTemplate] = field(default_factory=list)
    merged_templates: list[ThoughtTemplate] = field(default_factory=list)
    final_templates: list[ThoughtTemplate] = field(default_factory=list)
    statistics: dict = field(default_factory=dict)


class BatchTemplateEvolution:
    """
    批量模板进化器

    支持批量处理多个问题，生成并合并模板
    """

    def __init__(
        self,
        llm: LLMClient | None = None,
        config: ProjectConfig | None = None,
    ):
        self.llm = llm or LLMClient()
        self.config = config or ProjectConfig()
        self.evolution_dir = os.path.join(
            os.path.dirname(__file__), "data", "batch_evolution"
        )
        os.makedirs(self.evolution_dir, exist_ok=True)

    def evolve_batch(
        self,
        questions: list[GeneratedQuestion],
        documents: list[Document] | None = None,
        partition_name: str = "default",
        merge_similar: bool = True,
        similarity_threshold: float = 0.85,
    ) -> BatchEvolutionResult:
        """
        批量进化模板

        Args:
            questions: 问题列表
            documents: 可选的文档列表
            partition_name: 分区名称
            merge_similar: 是否合并相似模板
            similarity_threshold: 相似度阈值

        Returns:
            BatchEvolutionResult 包含完整的进化结果
        """
        # 创建运行 ID
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(self.evolution_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)

        result = BatchEvolutionResult(
            run_id=run_id,
            questions=questions,
        )

        logger.info(f"开始批量进化: {run_id}, 问题数: {len(questions)}")

        # 1. 保存输入
        self._save_json(run_dir, "00_questions.json", {
            "questions": [q.to_dict() for q in questions],
            "partition_name": partition_name,
            "created_at": datetime.now().isoformat(),
        })

        # 2. 批量推导步骤链
        logger.info("Step 1: 批量推导步骤链...")
        steps_chains = self._batch_derive_steps_chains(questions)
        result.steps_chains = steps_chains
        self._save_json(run_dir, "01_steps_chains.json", {
            "chains": steps_chains,
        })

        # 3. 批量生成种子模板
        logger.info("Step 2: 批量生成种子模板...")
        seed_templates = self._batch_generate_seed_templates(questions, steps_chains)
        result.seed_templates = seed_templates
        self._save_templates(run_dir, "02_seed_templates.json", seed_templates)

        # 4. 合并相似模板
        if merge_similar:
            logger.info("Step 3: 合并相似模板...")
            merged_templates = self._merge_similar_templates(
                seed_templates,
                similarity_threshold=similarity_threshold,
            )
            result.merged_templates = merged_templates
            self._save_templates(run_dir, "03_merged_templates.json", merged_templates)
        else:
            result.merged_templates = seed_templates

        # 5. 统计信息
        result.statistics = {
            "total_questions": len(questions),
            "total_steps_chains": len([c for c in steps_chains if c]),
            "total_seed_templates": len(seed_templates),
            "merged_templates": len(result.merged_templates),
            "merge_ratio": len(seed_templates) / max(len(result.merged_templates), 1),
        }
        self._save_json(run_dir, "04_statistics.json", result.statistics)

        result.final_templates = result.merged_templates

        logger.info(f"批量进化完成: {run_id}, 最终模板数: {len(result.final_templates)}")
        return result

    def _batch_derive_steps_chains(
        self,
        questions: list[GeneratedQuestion],
    ) -> list[dict]:
        """批量推导步骤链"""
        chains = []

        # 构建批量 prompt
        questions_text = "\n".join([
            f"{i+1}. [{q.category}] {q.question}"
            for i, q in enumerate(questions)
        ])

        prompt = f"""请为以下问题分别推导查询步骤链。每个问题需要分析：
1. 需要查询什么数据
2. 从哪个数据源查询
3. 需要什么条件

问题列表：
{questions_text}

请返回 JSON 格式：
{{
  "chains": [
    {{
      "question_index": 0,
      "steps": [
        {{
          "sub_query": "子问题",
          "target_source": "数据源",
          "action": "执行动作"
        }}
      ]
    }}
  ]
}}"""

        try:
            result = self.llm.chat_json(
                "你是调度系统领域专家，擅长分析问题解决的步骤链。",
                prompt,
                temperature=0.3
            )
            chains = result.get("chains", [])
        except Exception as e:
            logger.error(f"批量推导步骤链失败: {e}")
            # 降级为逐个推导
            for i, q in enumerate(questions):
                chain = self._derive_single_chain(q)
                chains.append({"question_index": i, "steps": chain})

        return chains

    def _derive_single_chain(self, question: GeneratedQuestion) -> list[dict]:
        """单个问题推导步骤链"""
        prompt = f"""请为以下问题推导查询步骤链。

问题: {question.question}
类别: {question.category}
涉及实体: {json.dumps(question.entities, ensure_ascii=False)}

请返回 JSON 格式：
{{
  "steps": [
    {{"sub_query": "子问题", "target_source": "数据源", "action": "动作"}}
  ]
}}"""

        try:
            result = self.llm.chat_json(
                "你是调度系统领域专家。",
                prompt,
                temperature=0.3
            )
            return result.get("steps", [])
        except Exception as e:
            logger.error(f"推导步骤链失败: {e}")
            return []

    def _batch_generate_seed_templates(
        self,
        questions: list[GeneratedQuestion],
        steps_chains: list[dict],
    ) -> list[ThoughtTemplate]:
        """批量生成种子模板"""
        all_templates = []

        # 构建人工链路
        human_chains = []
        for i, q in enumerate(questions):
            chain_data = steps_chains[i] if i < len(steps_chains) else {}
            steps = chain_data.get("steps", [])

            if steps:
                human_chains.append(HumanChain(
                    query=q.question,
                    steps=steps,
                    answer=q.answer_hint or "",  # 可能没有答案
                ))

        # 批量生成模板
        builder = HumanChainBuilder(self.llm, self.config.template)
        all_templates = builder.build_from_chains(human_chains)

        return all_templates

    def _merge_similar_templates(
        self,
        templates: list[ThoughtTemplate],
        similarity_threshold: float = 0.85,
    ) -> list[ThoughtTemplate]:
        """合并相似模板"""
        if not templates:
            return []

        # 尝试使用向量相似度合并
        try:
            merged = self._vector_merge(templates, similarity_threshold)
            if merged is not None:
                return merged
        except Exception as e:
            logger.info(f"向量合并失败 ({e})，降级为名称合并")

        # 降级为名称合并
        return self._name_merge(templates)

    def _vector_merge(
        self,
        templates: list[ThoughtTemplate],
        threshold: float,
    ) -> list[ThoughtTemplate] | None:
        """向量相似度合并"""
        try:
            from sentence_transformers import SentenceTransformer
            from total_qa.config import IndexerConfig
            import numpy as np

            config = IndexerConfig()
            embedder = SentenceTransformer(config.embedding_model)

            # 生成向量
            texts = [f"{t.template_name} {t.description}" for t in templates]
            embeddings = embedder.encode(texts, show_progress_bar=False)
            embeddings = np.array(embeddings)

            # 归一化
            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            normed = embeddings / norms

            # 计算相似度
            sim_matrix = normed @ normed.T

            # 贪心合并
            kept: list[ThoughtTemplate] = []
            kept_indices: list[int] = []

            for i, t in enumerate(templates):
                is_similar = False
                for j in kept_indices:
                    if sim_matrix[i][j] > threshold:
                        is_similar = True
                        # 合并模板（保留更详细的描述）
                        if len(t.description) > len(kept[-1].description):
                            kept[-1] = t
                        break
                if not is_similar:
                    kept.append(t)
                    kept_indices.append(i)

            return kept
        except ImportError:
            return None

    def _name_merge(self, templates: list[ThoughtTemplate]) -> list[ThoughtTemplate]:
        """基于名称的合并"""
        seen_names: dict[str, ThoughtTemplate] = {}

        for t in templates:
            name_key = t.template_name.strip().lower()
            if name_key:
                if name_key not in seen_names:
                    seen_names[name_key] = t
                else:
                    # 合并，保留更详细的
                    if len(t.description) > len(seen_names[name_key].description):
                        seen_names[name_key] = t
            else:
                seen_names[f"template_{len(seen_names)}"] = t

        return list(seen_names.values())

    def _save_json(self, dir_path: str, filename: str, data: Any) -> None:
        """保存 JSON 文件"""
        filepath = os.path.join(dir_path, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)

    def _save_templates(
        self, dir_path: str, filename: str, templates: list[ThoughtTemplate]
    ) -> None:
        """保存模板列表"""
        data = [t.to_dict() for t in templates]
        self._save_json(dir_path, filename, data)


def evolve_batch(
    questions: list[GeneratedQuestion],
    documents: list[Document] | None = None,
    partition_name: str = "default",
    merge_similar: bool = True,
) -> BatchEvolutionResult:
    """
    便捷函数：批量进化模板

    Args:
        questions: 问题列表
        documents: 可选的文档列表
        partition_name: 分区名称
        merge_similar: 是否合并相似模板

    Returns:
        BatchEvolutionResult 进化结果
    """
    manager = BatchTemplateEvolution()
    return manager.evolve_batch(
        questions=questions,
        documents=documents,
        partition_name=partition_name,
        merge_similar=merge_similar,
    )
