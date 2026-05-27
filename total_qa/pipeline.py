"""
TOTAL-QA Pipeline — 阶段1 + 阶段2 完整流水线

阶段 1: 冷启动模板构建
  1.1 人工提供链路 → 种子模板
  1.2 文本分区索引构建
  1.3 Agent 自动探索 → 扩展模板
  1.4 合并去重

阶段 2: 模板迭代更新
  2.1 评估模板性能
  2.2 文本梯度反馈
  2.3 执行更新 (KEEP/FIX/ADD/DISCARD)
  2.4 迭代 2-3 轮
"""
from __future__ import annotations

import json
import logging
import os
from typing import Any

from total_qa.config import ProjectConfig
from total_qa.indexer import PartitionIndexer, Retriever
from total_qa.llm_client import LLMClient
from total_qa.models.document import Document
from total_qa.models.query_trace import HumanChain, QueryTrace
from total_qa.models.template import ThoughtTemplate
from total_qa.template_builder import HumanChainBuilder, AgentExplorer, TemplateMerger
from total_qa.template_updater import TemplateScorer, TextGradientFeedback, TemplateUpdater

logger = logging.getLogger(__name__)


class TotalQAPipeline:
    """
    TOTAL-QA 完整流水线

    用法:
        pipeline = TotalQAPipeline(config)
        pipeline.setup_index(documents, partitions, human_chains)
        templates = pipeline.run_phase1()
        updated_templates = pipeline.run_phase2(templates, eval_traces)
    """

    def __init__(self, config: ProjectConfig | None = None):
        self.config = config or ProjectConfig()
        self.llm = LLMClient(self.config.llm)
        self.indexer = PartitionIndexer(self.config.indexer)
        self.retriever: Retriever | None = None

    # ── 阶段 1: 冷启动模板构建 ────────────────────────────────────────

    def setup_index(
        self,
        documents: list[Document],
        partition_names: list[str] | None = None,
    ) -> None:
        """
        阶段 1.2: 构建文本分区索引

        Args:
            documents: 文档列表 (每个文档应指定 partition_id 或通过 partition_names 映射)
            partition_names: 分区名称列表 (自动创建分区)
        """
        # 创建分区
        if partition_names:
            for name in partition_names:
                self.indexer.add_partition_by_name(name)

        # 添加文档
        for doc in documents:
            # 如果文档指定了分区名称而非 ID，做转换
            if doc.partition_id:
                # 检查是否是分区名称
                partition = self.indexer.get_partition_by_name(doc.partition_id)
                if partition:
                    doc.partition_id = partition.partition_id
            self.indexer.add_document(doc)

        # 构建向量索引
        self.indexer.build_index()

        # 创建检索器
        self.retriever = Retriever(self.indexer, self.config.indexer)

        logger.info(
            f"索引构建完成: {len(self.indexer.partitions)} 个分区, "
            f"{len(self.indexer.documents)} 个文档, "
            f"{len(self.indexer.chunks)} 个分块"
        )

    def build_seed_templates(
        self, human_chains: list[HumanChain]
    ) -> list[ThoughtTemplate]:
        """
        阶段 1.1: 人工链路 → 种子模板
        """
        logger.info(f"=== 阶段 1.1: 人工链路 → 种子模板 ({len(human_chains)} 条链路) ===")

        builder = HumanChainBuilder(self.llm, self.config.template)
        seed_templates = builder.build_from_chains(human_chains)

        logger.info(f"生成种子模板: {len(seed_templates)} 个")
        return seed_templates

    def build_expanded_templates(
        self, num_rounds: int | None = None
    ) -> list[ThoughtTemplate]:
        """
        阶段 1.3: Agent 自动探索 → 扩展模板
        """
        logger.info("=== 阶段 1.3: Agent 自动探索 ===")

        if self.retriever is None:
            logger.error("请先调用 setup_index() 构建索引")
            return []

        explorer = AgentExplorer(
            self.llm, self.retriever, self.config.agent, self.config.template
        )
        expanded_templates = explorer.explore(num_rounds=num_rounds)

        logger.info(f"生成扩展模板: {len(expanded_templates)} 个")
        return expanded_templates

    def merge_templates(
        self,
        seed_templates: list[ThoughtTemplate],
        expanded_templates: list[ThoughtTemplate],
    ) -> list[ThoughtTemplate]:
        """
        阶段 1.4: 合并去重
        """
        logger.info("=== 阶段 1.4: 合并去重 ===")

        merger = TemplateMerger(self.llm, self.config.template)
        merged = merger.merge(seed_templates, expanded_templates)

        # 保存模板
        os.makedirs(self.config.template_dir, exist_ok=True)
        TemplateMerger.save_templates(
            merged, os.path.join(self.config.template_dir, "templates_phase1.json")
        )

        logger.info(f"合并去重后: {len(merged)} 个模板")
        return merged

    def run_phase1(
        self,
        human_chains: list[HumanChain],
        documents: list[Document],
        partition_names: list[str] | None = None,
        agent_rounds: int = 10,
    ) -> list[ThoughtTemplate]:
        """
        执行完整的阶段1

        Args:
            human_chains: 人工链路列表
            documents: 文档列表
            partition_names: 分区名称列表
            agent_rounds: Agent 探索轮数

        Returns:
            初始模板池 T_init
        """
        logger.info("=" * 60)
        logger.info("TOTAL-QA Pipeline — 阶段 1: 冷启动模板构建")
        logger.info("=" * 60)

        # 1.2 构建索引
        self.setup_index(documents, partition_names)

        # 1.1 人工链路 → 种子模板
        seed_templates = self.build_seed_templates(human_chains)

        # 1.3 Agent 探索 → 扩展模板
        expanded_templates = self.build_expanded_templates(num_rounds=agent_rounds)

        # 1.4 合并去重
        merged = self.merge_templates(seed_templates, expanded_templates)

        logger.info(f"\n阶段1 完成! 初始模板池: {len(merged)} 个模板")
        return merged

    # ── 阶段 2: 模板迭代更新 ────────────────────────────────────────

    def run_phase2(
        self,
        templates: list[ThoughtTemplate],
        eval_traces: list[QueryTrace],
        max_iterations: int | None = None,
    ) -> list[ThoughtTemplate]:
        """
        执行完整的阶段2

        Args:
            templates: 阶段1产出的模板池
            eval_traces: 评估用查询轨迹 (含金标答案)
            max_iterations: 最大迭代轮数

        Returns:
            优化后的模板池 T*
        """
        max_iterations = max_iterations or self.config.template.max_update_iterations

        logger.info("=" * 60)
        logger.info("TOTAL-QA Pipeline — 阶段 2: 模板迭代更新")
        logger.info("=" * 60)

        if self.retriever is None:
            logger.error("请先调用 setup_index() 或 run_phase1()")
            return templates

        scorer = TemplateScorer(self.llm, self.retriever, self.config.template)
        feedback_gen = TextGradientFeedback(self.llm, self.retriever, self.config.template)
        updater = TemplateUpdater(self.llm, self.config.template)

        current_templates = list(templates)

        for iteration in range(max_iterations):
            logger.info(f"\n--- 迭代 {iteration + 1}/{max_iterations} ---")
            logger.info(f"当前模板数: {len(current_templates)}")

            # 2.1 评估模板性能
            logger.info("步骤 2.1: 评估模板性能...")
            current_templates = scorer.score_templates(current_templates, eval_traces)

            # 统计
            avg_score = sum(t.score for t in current_templates) / max(len(current_templates), 1)
            logger.info(f"平均模板分数: {avg_score:.3f}")

            # 2.1b 获取低效模板
            low_performing = scorer.get_low_performing(current_templates)
            logger.info(f"低效模板 (score < {self.config.template.score_threshold}): {len(low_performing)}")

            if not low_performing:
                logger.info("无低效模板，迭代结束")
                break

            # 2.2 文本梯度反馈
            logger.info("步骤 2.2: 生成文本梯度反馈...")
            low_performing = feedback_gen.generate_feedback(low_performing, eval_traces)

            # 2.3 执行更新
            logger.info("步骤 2.3: 执行模板更新...")
            # 将反馈结果合并回当前模板
            for lp in low_performing:
                for i, t in enumerate(current_templates):
                    if t.template_id == lp.template_id:
                        current_templates[i] = lp
                        break

            current_templates = updater.update(current_templates)

            # 保存本轮结果
            os.makedirs(self.config.template_dir, exist_ok=True)
            TemplateMerger.save_templates(
                current_templates,
                os.path.join(self.config.template_dir, f"templates_iter{iteration + 1}.json")
            )

        # 保存最终模板
        TemplateMerger.save_templates(
            current_templates,
            os.path.join(self.config.template_dir, "templates_final.json")
        )

        # 打印 LLM 用量统计
        stats = self.llm.get_usage_stats()
        logger.info(f"\nLLM 用量: {stats}")

        logger.info(f"\n阶段2 完成! 最终模板池: {len(current_templates)} 个模板")
        return current_templates