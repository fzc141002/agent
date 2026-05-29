"""
异步批量模板进化器 - 支持并行处理

核心特性：
1. 使用 asyncio 实现真正的异步并行
2. 支持 LLM 并发调用（受 rate_limit 限制）
3. 可配置并发数
"""
from __future__ import annotations

import asyncio
import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from total_qa.config import ProjectConfig
from total_qa.llm_client import LLMClient
from total_qa.models.template import ThoughtTemplate
from total_qa.question_generator import GeneratedQuestion

logger = logging.getLogger(__name__)


@dataclass
class AsyncBatchEvolutionResult:
    """异步批量进化结果"""
    run_id: str
    questions: list[GeneratedQuestion]
    steps_chains: list[dict] = field(default_factory=list)
    seed_templates: list[ThoughtTemplate] = field(default_factory=list)
    merged_templates: list[ThoughtTemplate] = field(default_factory=list)
    final_templates: list[ThoughtTemplate] = field(default_factory=list)
    statistics: dict = field(default_factory=dict)


class AsyncBatchTemplateEvolution:
    """
    异步批量模板进化器

    支持并行处理多个问题的模板进化
    """

    def __init__(
        self,
        llm: LLMClient | None = None,
        config: ProjectConfig | None = None,
        max_concurrent: int = 5,  # 最大并发数
    ):
        self.llm = llm or LLMClient()
        self.config = config or ProjectConfig()
        self.max_concurrent = max_concurrent
        self.evolution_dir = os.path.join(
            os.path.dirname(__file__), "data", "async_batch_evolution"
        )
        os.makedirs(self.evolution_dir, exist_ok=True)

    async def evolve_batch(
        self,
        questions: list[GeneratedQuestion],
        merge_similar: bool = True,
        similarity_threshold: float = 0.85,
        batch_size: int = 10,  # 每批处理的问题数
    ) -> AsyncBatchEvolutionResult:
        """
        异步批量进化模板

        Args:
            questions: 问题列表
            merge_similar: 是否合并相似模板
            similarity_threshold: 相似度阈值
            batch_size: 每批处理的问题数（用于 LLM 批量调用）

        Returns:
            AsyncBatchEvolutionResult
        """
        run_id = datetime.now().strftime("%Y%m%d_%H%M%S")
        run_dir = os.path.join(self.evolution_dir, run_id)
        os.makedirs(run_dir, exist_ok=True)

        result = AsyncBatchEvolutionResult(
            run_id=run_id,
            questions=questions,
        )

        logger.info(f"开始异步批量进化: {run_id}, 问题数: {len(questions)}, 并发数: {self.max_concurrent}")

        # 保存输入
        await self._save_json_async(run_dir, "00_questions.json", {
            "questions": [q.to_dict() for q in questions],
            "max_concurrent": self.max_concurrent,
            "batch_size": batch_size,
            "created_at": datetime.now().isoformat(),
        })

        # 1. 并行推导步骤链
        logger.info("Step 1: 并行推导步骤链...")
        steps_chains = await self._parallel_derive_steps_chains(questions, batch_size)
        result.steps_chains = steps_chains
        await self._save_json_async(run_dir, "01_steps_chains.json", {"chains": steps_chains})

        # 2. 并行生成种子模板
        logger.info("Step 2: 并行生成种子模板...")
        seed_templates = await self._parallel_generate_templates(questions, steps_chains)
        result.seed_templates = seed_templates
        await self._save_templates_async(run_dir, "02_seed_templates.json", seed_templates)

        # 3. 合并相似模板
        if merge_similar:
            logger.info("Step 3: 合并相似模板...")
            merged_templates = await self._async_merge_templates(seed_templates, similarity_threshold)
            result.merged_templates = merged_templates
            await self._save_templates_async(run_dir, "03_merged_templates.json", merged_templates)
        else:
            result.merged_templates = seed_templates

        # 4. 统计
        result.statistics = {
            "total_questions": len(questions),
            "total_steps_chains": len([c for c in steps_chains if c]),
            "total_seed_templates": len(seed_templates),
            "merged_templates": len(result.merged_templates),
            "merge_ratio": len(seed_templates) / max(len(result.merged_templates), 1),
            "max_concurrent": self.max_concurrent,
        }
        await self._save_json_async(run_dir, "04_statistics.json", result.statistics)

        result.final_templates = result.merged_templates
        logger.info(f"异步批量进化完成: {run_id}, 最终模板数: {len(result.final_templates)}")
        return result

    async def _parallel_derive_steps_chains(
        self,
        questions: list[GeneratedQuestion],
        batch_size: int,
    ) -> list[dict]:
        """并行推导步骤链"""
        semaphore = asyncio.Semaphore(self.max_concurrent)

        async def derive_single(idx: int, question: GeneratedQuestion) -> tuple[int, dict]:
            async with semaphore:
                try:
                    # 在线程池中执行同步 LLM 调用
                    chain = await asyncio.get_event_loop().run_in_executor(
                        None,
                        self._derive_single_chain_sync,
                        question
                    )
                    return (idx, {"question_index": idx, "steps": chain})
                except Exception as e:
                    logger.error(f"推导步骤链失败 [{idx}]: {e}")
                    return (idx, {"question_index": idx, "steps": [], "error": str(e)})

        # 创建所有任务
        tasks = [derive_single(i, q) for i, q in enumerate(questions)]

        # 并行执行
        results = await asyncio.gather(*tasks)

        # 按索引排序
        results.sort(key=lambda x: x[0])
        return [r[1] for r in results]

    def _derive_single_chain_sync(self, question: GeneratedQuestion) -> list[dict]:
        """同步推导单个问题的步骤链"""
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
                "你是调度系统领域专家，擅长分析问题解决的步骤链。",
                prompt,
                temperature=0.3
            )
            return result.get("steps", [])
        except Exception as e:
            logger.error(f"LLM 调用失败: {e}")
            return []

    async def _parallel_generate_templates(
        self,
        questions: list[GeneratedQuestion],
        steps_chains: list[dict],
    ) -> list[ThoughtTemplate]:
        """并行生成种子模板"""
        from total_qa.template_builder import HumanChainBuilder
        from total_qa.models.query_trace import HumanChain

        semaphore = asyncio.Semaphore(self.max_concurrent)
        builder = HumanChainBuilder(self.llm, self.config.template)

        async def generate_single(idx: int, question: GeneratedQuestion, chain_data: dict) -> tuple[int, list]:
            async with semaphore:
                try:
                    steps = chain_data.get("steps", [])
                    if not steps:
                        return (idx, [])

                    human_chain = HumanChain(
                        query=question.question,
                        steps=steps,
                        answer=question.answer_hint or "",
                    )

                    # 在线程池中执行同步模板构建
                    templates = await asyncio.get_event_loop().run_in_executor(
                        None,
                        builder.build_from_chains,
                        [human_chain]
                    )
                    return (idx, templates)
                except Exception as e:
                    logger.error(f"生成模板失败 [{idx}]: {e}")
                    return (idx, [])

        # 创建所有任务
        tasks = [
            generate_single(i, q, steps_chains[i] if i < len(steps_chains) else {})
            for i, q in enumerate(questions)
        ]

        # 并行执行
        results = await asyncio.gather(*tasks)

        # 合并所有模板
        all_templates = []
        for idx, templates in sorted(results, key=lambda x: x[0]):
            all_templates.extend(templates)

        return all_templates

    async def _async_merge_templates(
        self,
        templates: list[ThoughtTemplate],
        threshold: float,
    ) -> list[ThoughtTemplate]:
        """异步合并相似模板"""
        # 向量计算可以在线程池中执行
        return await asyncio.get_event_loop().run_in_executor(
            None,
            self._merge_templates_sync,
            templates,
            threshold
        )

    def _merge_templates_sync(
        self,
        templates: list[ThoughtTemplate],
        threshold: float,
    ) -> list[ThoughtTemplate]:
        """同步合并模板"""
        if not templates:
            return []

        try:
            return self._vector_merge(templates, threshold)
        except Exception as e:
            logger.info(f"向量合并失败 ({e})，降级为名称合并")
            return self._name_merge(templates)

    def _vector_merge(
        self,
        templates: list[ThoughtTemplate],
        threshold: float,
    ) -> list[ThoughtTemplate]:
        """向量相似度合并"""
        try:
            from sentence_transformers import SentenceTransformer
            from total_qa.config import IndexerConfig
            import numpy as np

            config = IndexerConfig()
            embedder = SentenceTransformer(config.embedding_model)

            texts = [f"{t.template_name} {t.description}" for t in templates]
            embeddings = embedder.encode(texts, show_progress_bar=False)
            embeddings = np.array(embeddings)

            norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
            norms = np.where(norms == 0, 1, norms)
            normed = embeddings / norms

            sim_matrix = normed @ normed.T

            kept: list[ThoughtTemplate] = []
            kept_indices: list[int] = []

            for i, t in enumerate(templates):
                is_similar = False
                for j in kept_indices:
                    if sim_matrix[i][j] > threshold:
                        is_similar = True
                        if len(t.description) > len(kept[-1].description):
                            kept[-1] = t
                        break
                if not is_similar:
                    kept.append(t)
                    kept_indices.append(i)

            return kept
        except ImportError:
            raise RuntimeError("sentence_transformers 未安装")

    def _name_merge(self, templates: list[ThoughtTemplate]) -> list[ThoughtTemplate]:
        """基于名称合并"""
        seen_names: dict[str, ThoughtTemplate] = {}

        for t in templates:
            name_key = t.template_name.strip().lower()
            if name_key:
                if name_key not in seen_names:
                    seen_names[name_key] = t
                elif len(t.description) > len(seen_names[name_key].description):
                    seen_names[name_key] = t
            else:
                seen_names[f"template_{len(seen_names)}"] = t

        return list(seen_names.values())

    async def _save_json_async(self, dir_path: str, filename: str, data: Any) -> None:
        """异步保存 JSON"""
        filepath = os.path.join(dir_path, filename)
        loop = asyncio.get_event_loop()
        await loop.run_in_executor(
            None,
            lambda: json.dump(data, open(filepath, "w", encoding="utf-8"), ensure_ascii=False, indent=2)
        )

    async def _save_templates_async(
        self, dir_path: str, filename: str, templates: list[ThoughtTemplate]
    ) -> None:
        """异步保存模板"""
        data = [t.to_dict() for t in templates]
        await self._save_json_async(dir_path, filename, data)


async def async_evolve_batch(
    questions: list[GeneratedQuestion],
    max_concurrent: int = 5,
    merge_similar: bool = True,
) -> AsyncBatchEvolutionResult:
    """
    便捷函数：异步批量进化

    Args:
        questions: 问题列表
        max_concurrent: 最大并发数
        merge_similar: 是否合并相似模板

    Returns:
        AsyncBatchEvolutionResult
    """
    manager = AsyncBatchTemplateEvolution(max_concurrent=max_concurrent)
    return await manager.evolve_batch(questions=questions, merge_similar=merge_similar)
