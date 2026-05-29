"""
检索器 — 按分区检索，支持向量检索 + 关键词 fallback
"""
from __future__ import annotations

import logging
import math
from collections import Counter

import numpy as np

from total_qa.config import IndexerConfig
from total_qa.indexer.partition import PartitionIndexer
from total_qa.models.document import DocumentChunk

logger = logging.getLogger(__name__)


class Retriever:
    """
    分区检索器

    支持两种检索模式:
    1. 向量检索 (需要 sentence-transformers + 已构建的向量索引)
    2. 关键词检索 (BM25-style TF-IDF fallback)
    """

    def __init__(self, indexer: PartitionIndexer, config: IndexerConfig | None = None):
        self.indexer = indexer
        self.config = config or indexer.config

    def retrieve(
        self,
        query: str,
        partition_name: str | None = None,
        top_k: int | None = None,
    ) -> list[tuple[DocumentChunk, float]]:
        """
        检索与 query 相关的文档分块

        Args:
            query: 查询文本
            partition_name: 目标分区名称 (None 则搜索全部分区)
            top_k: 返回前 k 个结果

        Returns:
            [(DocumentChunk, score), ...] 按相似度降序
        """
        top_k = top_k or self.config.top_k

        if partition_name:
            partition = self.indexer.get_partition_by_name(partition_name)
            if partition is None:
                logger.warning(f"分区 '{partition_name}' 不存在")
                return []
            pids = [partition.partition_id]
        else:
            pids = list(self.indexer.partitions.keys())

        # 先尝试提取实体 ID 进行精确匹配
        entity_ids = self._extract_entity_ids(query)

        all_results: list[tuple[DocumentChunk, float]] = []
        for pid in pids:
            # 如果有实体 ID，先进行精确匹配
            if entity_ids:
                exact_matches = self._exact_match_entities(pid, entity_ids)
                if exact_matches:
                    all_results.extend(exact_matches)
                    # 如果精确匹配足够，减少语义检索的数量
                    remaining = top_k - len(exact_matches)
                    if remaining > 0:
                        semantic_results = self._retrieve_in_partition(query, pid, remaining + top_k)
                        # 过滤掉已匹配的结果
                        matched_ids = {c.chunk_id for c, _ in exact_matches}
                        for r in semantic_results:
                            if r[0].chunk_id not in matched_ids:
                                all_results.append(r)
                else:
                    all_results.extend(self._retrieve_in_partition(query, pid, top_k))
            else:
                all_results.extend(self._retrieve_in_partition(query, pid, top_k))

        # 合并排序
        all_results.sort(key=lambda x: x[1], reverse=True)
        return all_results[:top_k]

    def _extract_entity_ids(self, query: str) -> list[str]:
        """从查询中提取可能的实体 ID（字母+数字组合）"""
        import re
        # 匹配类似 liguang185, zhangkun11 这样的 ID
        pattern = r'\b([a-z]+[a-z0-9]*\d+[a-z0-9]*|[a-z]{3,}\d+)\b'
        matches = re.findall(pattern, query.lower())
        return list(set(matches))

    def _exact_match_entities(
        self, partition_id: str, entity_ids: list[str]
    ) -> list[tuple[DocumentChunk, float]]:
        """精确匹配实体 ID"""
        chunk_ids = self.indexer.partition_chunks.get(partition_id, [])
        results = []

        for cid in chunk_ids:
            chunk = self.indexer.chunks.get(cid)
            if not chunk:
                continue
            content_lower = chunk.content.lower()
            for eid in entity_ids:
                # 检查实体 ID 是否在分块开头（实体标题格式: [driver] liguang185）
                if f'] {eid}' in content_lower or f': {eid}' in content_lower:
                    # 给精确匹配一个高分
                    results.append((chunk, 0.9))
                    break

        return results

    def _retrieve_in_partition(
        self, query: str, partition_id: str, top_k: int
    ) -> list[tuple[DocumentChunk, float]]:
        """在单个分区内检索"""
        embeddings = self.indexer.partition_embeddings.get(partition_id)
        chunk_ids = self.indexer.partition_chunks.get(partition_id, [])

        if not chunk_ids:
            return []

        # 优先向量检索
        if embeddings is not None and embeddings.size > 0:
            return self._vector_search(query, partition_id, chunk_ids, embeddings, top_k)
        else:
            return self._keyword_search(query, partition_id, chunk_ids, top_k)

    def _vector_search(
        self,
        query: str,
        partition_id: str,
        chunk_ids: list[str],
        embeddings: np.ndarray,
        top_k: int,
    ) -> list[tuple[DocumentChunk, float]]:
        """向量检索 (cosine similarity)"""
        embedder = self.indexer._get_embedder()
        if embedder is None:
            return self._keyword_search(query, partition_id, chunk_ids, top_k)

        query_emb = embedder.encode([query], show_progress_bar=False)
        query_vec = np.array(query_emb[0])

        # cosine similarity
        norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
        norms = np.where(norms == 0, 1, norms)
        normed = embeddings / norms
        query_norm = np.linalg.norm(query_vec)
        if query_norm == 0:
            return []
        query_normed = query_vec / query_norm

        scores = normed @ query_normed
        top_indices = np.argsort(scores)[::-1][:top_k]

        results = []
        for idx in top_indices:
            if idx < len(chunk_ids):
                cid = chunk_ids[idx]
                chunk = self.indexer.chunks.get(cid)
                if chunk:
                    results.append((chunk, float(scores[idx])))
        return results

    def _keyword_search(
        self,
        query: str,
        partition_id: str,
        chunk_ids: list[str],
        top_k: int,
    ) -> list[tuple[DocumentChunk, float]]:
        """关键词检索 (BM25-style TF-IDF fallback)"""
        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scored: list[tuple[str, float]] = []
        for cid in chunk_ids:
            chunk = self.indexer.chunks.get(cid)
            if not chunk:
                continue
            doc_tokens = self._tokenize(chunk.content)
            score = self._bm25_score(query_tokens, doc_tokens, len(chunk_ids))
            if score > 0:
                scored.append((cid, score))

        scored.sort(key=lambda x: x[1], reverse=True)
        results = []
        for cid, score in scored[:top_k]:
            chunk = self.indexer.chunks.get(cid)
            if chunk:
                results.append((chunk, score))
        return results

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        """简单分词 (英文空格 + 中文单字 + bigram)"""
        tokens = []
        chinese_buffer = ""
        for ch in text:
            if '一' <= ch <= '鿿':
                chinese_buffer += ch
            else:
                # 先处理之前积累的中文字符
                if chinese_buffer:
                    # 添加单字
                    for c in chinese_buffer:
                        tokens.append(c)
                    # 添加双字组合 (bigram)
                    for i in range(len(chinese_buffer) - 1):
                        tokens.append(chinese_buffer[i:i+2])
                    chinese_buffer = ""
                if ch.isalnum():
                    tokens.append(ch.lower())
        # 处理末尾中文字符
        if chinese_buffer:
            for c in chinese_buffer:
                tokens.append(c)
            for i in range(len(chinese_buffer) - 1):
                tokens.append(chinese_buffer[i:i+2])
        return tokens

    @staticmethod
    def _bm25_score(
        query_tokens: list[str],
        doc_tokens: list[str],
        n_docs: int,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> float:
        """简化版 BM25 评分"""
        doc_len = len(doc_tokens)
        avg_len = 100  # 简化假设
        doc_counter = Counter(doc_tokens)

        score = 0.0
        for qt in query_tokens:
            tf = doc_counter.get(qt, 0)
            if tf == 0:
                continue
            # 修正 IDF 计算，确保非负
            # 使用标准的 BM25 IDF: log((N - n + 0.5) / (n + 0.5) + 1)
            # 其中 n 是包含该词的文档数，这里简化为 tf（因为只有一个文档）
            idf = math.log(n_docs / (tf / max(doc_len, 1) * n_docs + 0.5) + 1)
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * doc_len / avg_len)
            score += max(0, idf) * numerator / denominator
        return score
