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

        all_results: list[tuple[DocumentChunk, float]] = []
        for pid in pids:
            results = self._retrieve_in_partition(query, pid, top_k)
            all_results.extend(results)

        # 合并排序
        all_results.sort(key=lambda x: x[1], reverse=True)
        return all_results[:top_k]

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
        """简单分词 (英文空格 + 中文单字)"""
        tokens = []
        for ch in text:
            if '\u4e00' <= ch <= '\u9fff':
                tokens.append(ch)
            elif ch.isalnum():
                tokens.append(ch.lower())
            else:
                tokens.append(' ')
        return [t for t in ''.join(tokens).split() if len(t) > 0]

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
            idf = math.log((n_docs - tf + 0.5) / (tf + 0.5) + 1)
            numerator = tf * (k1 + 1)
            denominator = tf + k1 * (1 - b + b * doc_len / avg_len)
            score += idf * numerator / denominator
        return score