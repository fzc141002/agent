"""
模板合并去重

将人工链路的种子模板和 Agent 的扩展模板合并，
并通过语义相似度去重。
"""
from __future__ import annotations

import json
import logging

from total_qa.config import TemplateConfig
from total_qa.llm_client import LLMClient
from total_qa.models.template import ThoughtTemplate

logger = logging.getLogger(__name__)


class TemplateMerger:
    """模板合并去重器"""

    def __init__(self, llm: LLMClient | None = None, config: TemplateConfig | None = None):
        self.llm = llm
        self.config = config or TemplateConfig()
        self._embedder = None

    def merge(
        self,
        seed_templates: list[ThoughtTemplate],
        expanded_templates: list[ThoughtTemplate],
    ) -> list[ThoughtTemplate]:
        """
        合并种子模板和扩展模板，并去重

        Args:
            seed_templates: 人工链路产生的种子模板 (优先级高)
            expanded_templates: Agent 产生的扩展模板

        Returns:
            去重后的模板列表
        """
        all_templates = list(seed_templates) + list(expanded_templates)
        logger.info(f"合并前: {len(seed_templates)} 种子 + {len(expanded_templates)} 扩展 = {len(all_templates)}")

        # 去重
        deduped = self._deduplicate(all_templates)
        logger.info(f"去重后: {len(deduped)} 个模板 (阈值={self.config.dedup_similarity_threshold})")

        return deduped

    def _deduplicate(self, templates: list[ThoughtTemplate]) -> list[ThoughtTemplate]:
        """
        语义去重

        策略:
        1. 优先使用向量相似度 (如果 embedding 模型可用)
        2. 否则用 LLM 判断语义相似度
        3. 最后用名称精确匹配兜底
        """
        if not templates:
            return []

        # 尝试向量去重
        try:
            deduped = self._vector_dedup(templates)
            if deduped is not None:
                return deduped
        except Exception as e:
            logger.info(f"向量去重不可用 ({e})，降级为名称去重")

        # 降级为名称去重
        return self._name_dedup(templates)

    def _vector_dedup(self, templates: list[ThoughtTemplate]) -> list[ThoughtTemplate] | None:
        """向量相似度去重"""
        embedder = self._get_embedder()
        if embedder is None:
            return None

        import numpy as np

        # 为每个模板生成向量 (用 name + description)
        texts = [f"{t.template_name} {t.description}" for t in templates]
        embeddings = embedder.encode(texts, show_progress_bar=False)
        embeddings = np.array(embeddings)

        # 归一化
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        normed = embeddings / norms

        # 计算相似度矩阵
        sim_matrix = normed @ normed.T
        threshold = self.config.dedup_similarity_threshold

        # 贪心去重: 按出现顺序，跳过与已保留模板过于相似的
        kept: list[ThoughtTemplate] = []
        kept_indices: list[int] = []

        for i, t in enumerate(templates):
            is_duplicate = False
            for j in kept_indices:
                if sim_matrix[i][j] > threshold:
                    is_duplicate = True
                    # 保留种子模板 (如果其中一个是种子)
                    if templates[j].score == 0 and t.score == 0:
                        # 都没有评分，保留先出现的
                        pass
                    break
            if not is_duplicate:
                kept.append(t)
                kept_indices.append(i)

        return kept

    def _name_dedup(self, templates: list[ThoughtTemplate]) -> list[ThoughtTemplate]:
        """基于名称的精确/模糊去重"""
        seen_names: set[str] = set()
        kept: list[ThoughtTemplate] = []

        for t in templates:
            # 归一化名称
            name_key = t.template_name.strip().lower()
            if not name_key:
                kept.append(t)
                continue
            if name_key not in seen_names:
                seen_names.add(name_key)
                kept.append(t)

        return kept

    def _get_embedder(self):
        """懒加载 embedding 模型"""
        if self._embedder is None:
            try:
                from sentence_transformers import SentenceTransformer
                from total_qa.config import IndexerConfig
                config = IndexerConfig()
                self._embedder = SentenceTransformer(config.embedding_model)
            except (ImportError, Exception):
                self._embedder = None
        return self._embedder

    @staticmethod
    def save_templates(templates: list[ThoughtTemplate], filepath: str) -> None:
        """保存模板列表到 JSON 文件"""
        import os
        os.makedirs(os.path.dirname(filepath) or ".", exist_ok=True)
        data = [t.to_dict() for t in templates]
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        logger.info(f"已保存 {len(templates)} 个模板到 {filepath}")

    @staticmethod
    def load_templates(filepath: str) -> list[ThoughtTemplate]:
        """从 JSON 文件加载模板列表"""
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
        templates = [ThoughtTemplate.from_dict(d) for d in data]
        logger.info(f"从 {filepath} 加载了 {len(templates)} 个模板")
        return templates